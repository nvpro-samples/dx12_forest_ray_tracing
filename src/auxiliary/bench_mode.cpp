/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// BenchMode: see bench_mode.hpp.

#include "bench_mode.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <tlhelp32.h>
#endif

#include "nvutils/camera_manipulator.hpp"
#include "nvutils/file_operations.hpp"
#include "nvutils/logger.hpp"
#include "nvutils/profiler.hpp"

#include "app_config.hpp"
#include "app_ui.hpp"
#include "forest_element.hpp"
#include "renderer.hpp"

extern std::shared_ptr<nvutils::CameraManipulator> g_cameraManip;

namespace {

// The profiler resolves a frame's GPU timers MAX_FRAME_DELAY frames after it
// ends, and the snapshot read at the top of a frame describes the frame that
// ended before the previous one: data read at measured frame t is frame t - kLag.
// The forest counters come from the readback of the latest completed frame, a
// few frames after the timers' frame.
constexpr uint32_t kLag = nvutils::ProfilerTimeline::MAX_FRAME_DELAY + 1;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// {"a.b": 1} -> {"a": {"b": 1}}, recursively, so variants can name nested keys either way.
nlohmann::json expandDottedKeys(const nlohmann::json& in)
{
  if(!in.is_object())
    return in;
  nlohmann::json out = nlohmann::json::object();
  for(const auto& item : in.items())
  {
    nlohmann::json patch = expandDottedKeys(item.value());
    std::string    key   = item.key();
    for(size_t dot = key.rfind('.'); dot != std::string::npos; dot = key.rfind('.'))
    {
      patch = nlohmann::json{{key.substr(dot + 1), patch}};
      key   = key.substr(0, dot);
    }
    out.merge_patch(nlohmann::json{{key, patch}});
  }
  return out;
}

bool containsDottedPath(const nlohmann::json& tree, const std::string& dottedPath)
{
  const nlohmann::json* node = &tree;
  std::stringstream     ss(dottedPath);
  for(std::string key; std::getline(ss, key, '.');)
  {
    if(!node->is_object() || !node->contains(key))
      return false;
    node = &node->at(key);
  }
  return true;
}

bool readUint(const nlohmann::json& spec,
              const char*           key,
              uint32_t&             out,
              uint32_t              minValue,
              uint32_t              maxValue = std::numeric_limits<uint32_t>::max())
{
  if(!spec.contains(key))
    return true;
  if(!spec[key].is_number_unsigned() || spec[key].get<uint64_t>() < minValue || spec[key].get<uint64_t>() > maxValue)
  {
    LOGE("Bench spec: '%s' must be an integer in [%u, %u]\n", key, minValue, maxValue);
    return false;
  }
  out = spec[key].get<uint32_t>();
  return true;
}

// Other processes that usually compete for the GPU while benchmarking (the
// forest samples, Unreal Editor). Informational: the numbers are still written.
std::vector<std::string> findCompetingGpuProcesses()
{
  std::vector<std::string> found;
#ifdef _WIN32
  HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
  if(snapshot == INVALID_HANDLE_VALUE)
    return found;
  PROCESSENTRY32W entry{};
  entry.dwSize     = sizeof(entry);
  const DWORD self = GetCurrentProcessId();
  for(BOOL ok = Process32FirstW(snapshot, &entry); ok; ok = Process32NextW(snapshot, &entry))
  {
    if(entry.th32ProcessID == self)
      continue;
    std::wstring name(entry.szExeFile);
    std::transform(name.begin(), name.end(), name.begin(), ::towlower);
    for(const wchar_t* pattern : {L"forest", L"unrealeditor"})
    {
      if(name.find(pattern) != std::wstring::npos)
      {
        found.push_back(nvutils::utf8FromPath(std::filesystem::path(entry.szExeFile)) + " (pid "
                        + std::to_string(entry.th32ProcessID) + ")");
        break;
      }
    }
  }
  CloseHandle(snapshot);
#endif
  return found;
}

// Lowest of three nvidia-smi utilization samples, or -1 when unavailable.
// Sampled before this process creates its device, so it measures the others.
int32_t sampleIdleGpuUtilization()
{
#ifdef _WIN32
  int32_t lowest = -1;
  for(int32_t i = 0; i < 3; ++i)
  {
    FILE* pipe = _popen("nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>nul", "r");
    if(pipe == nullptr)
      return -1;
    int32_t value = -1;
    if(fscanf(pipe, "%d", &value) != 1)
      value = -1;
    _pclose(pipe);
    if(value < 0)
      return -1;
    lowest = lowest < 0 ? value : std::min(lowest, value);
    Sleep(200);
  }
  return lowest;
#else
  return -1;
#endif
}

void noteContention(std::vector<std::string>& log, const std::string& when)
{
  const std::vector<std::string> others = findCompetingGpuProcesses();
  if(others.empty())
    return;
  std::string list;
  for(const std::string& o : others)
    list += (list.empty() ? "" : ", ") + o;
  LOGW("Bench: other GPU processes running (%s): %s\n", when.c_str(), list.c_str());
  log.push_back(when + ": " + list);
}

struct Stats
{
  double median = kNaN;
  double p10    = kNaN;
  double p90    = kNaN;
};

double percentile(const std::vector<double>& sorted, double p)
{
  if(sorted.empty())
    return kNaN;
  const double pos  = p * double(sorted.size() - 1);
  const size_t lo   = size_t(pos);
  const size_t hi   = std::min(lo + 1, sorted.size() - 1);
  const double frac = pos - double(lo);
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

Stats computeStats(std::vector<double> values)
{
  std::sort(values.begin(), values.end());
  return {percentile(values, 0.5), percentile(values, 0.1), percentile(values, 0.9)};
}

std::string formatValue(double v, const char* fmt = "%.3f")
{
  if(std::isnan(v))
    return {};
  char buf[64];
  snprintf(buf, sizeof(buf), fmt, v);
  return buf;
}

std::string csvQuote(const std::string& s)
{
  if(s.find_first_of(",\"\r\n") == std::string::npos)
    return s;
  std::string out = "\"";
  for(char c : s)
    out += (c == '"') ? std::string("\"\"") : std::string(1, c);
  return out + "\"";
}

bool ensureParentDirectory(const std::filesystem::path& path)
{
  std::error_code ec;
  if(path.has_parent_path())
    std::filesystem::create_directories(path.parent_path(), ec);
  return !ec;
}

// The two summary files next to the per-frame CSV.
std::filesystem::path summaryPath(const std::filesystem::path& outputPath, const char* suffix)
{
  std::filesystem::path path = outputPath;
  path.replace_extension();
  path += suffix;
  return path;
}

// Creates the folder and opens the file for appending (nothing is truncated),
// so an unusable output fails before the run instead of after it.
bool canWriteOutput(const std::filesystem::path& path)
{
  if(!ensureParentDirectory(path))
    return false;
  std::ofstream probe(path, std::ios::binary | std::ios::app);
  return bool(probe);
}

}  // namespace

std::unique_ptr<BenchMode> BenchMode::load(const std::filesystem::path& specPath, const std::filesystem::path& outputOverride)
{
  std::ifstream in(specPath);
  if(!in)
  {
    LOGE("Bench spec '%s' cannot be opened\n", nvutils::utf8FromPath(specPath).c_str());
    return nullptr;
  }
  nlohmann::json spec;
  try
  {
    spec = nlohmann::json::parse(in, nullptr, true, true);
  }
  catch(const std::exception& e)
  {
    LOGE("Bench spec '%s' is not valid JSON: %s\n", nvutils::utf8FromPath(specPath).c_str(), e.what());
    return nullptr;
  }

  if(!spec.is_object())
  {
    LOGE("Bench spec: root must be an object\n");
    return nullptr;
  }
  // A misspelled key would silently keep its default: "setting" instead of
  // "settings" measures the baseline twice.
  const auto onlyKnownKeys = [](const nlohmann::json& object, std::initializer_list<const char*> known, const std::string& where) {
    for(const auto& item : object.items())
    {
      if(std::none_of(known.begin(), known.end(), [&](const char* k) { return item.key() == k; }))
      {
        std::string list;
        for(const char* k : known)
          list += (list.empty() ? "" : ", ") + std::string(k);
        LOGE("Bench spec: unknown key '%s' in %s (expected %s)\n", item.key().c_str(), where.c_str(), list.c_str());
        return false;
      }
    }
    return true;
  };
  if(!onlyKnownKeys(spec, {"warmupFrames", "frames", "rounds", "fps", "order", "output", "settings", "views", "variants"}, "the root"))
    return nullptr;

  auto bench                          = std::make_unique<BenchMode>();
  bench->m_specPath                   = std::filesystem::absolute(specPath);
  const std::filesystem::path baseDir = bench->m_specPath.parent_path();
  auto                        resolve = [&](const std::string& value) {
    std::filesystem::path p = nvutils::pathFromUtf8(value);
    return p.is_relative() ? baseDir / p : p;
  };

  // Phase counters include the profiler delay and one warmup completion frame.
  if(!readUint(spec, "warmupFrames", bench->m_warmupFrames, 0, std::numeric_limits<uint32_t>::max() - 1)
     || !readUint(spec, "frames", bench->m_frames, 1, std::numeric_limits<uint32_t>::max() - kLag)
     || !readUint(spec, "rounds", bench->m_rounds, 1))
    return nullptr;
  if(spec.contains("fps"))
  {
    if(!spec["fps"].is_number() || spec["fps"].get<double>() <= 0.0 || !std::isfinite(spec["fps"].get<double>())
       || !std::isfinite(1000.0 / spec["fps"].get<double>()))
    {
      LOGE("Bench spec: 'fps' must give a positive, finite frame interval\n");
      return nullptr;
    }
    bench->m_fps = spec["fps"].get<double>();
  }

  if(spec.contains("output") && !spec["output"].is_string())
  {
    LOGE("Bench spec: 'output' must be a path string\n");
    return nullptr;
  }
  if(!outputOverride.empty())
    bench->m_outputPath = std::filesystem::absolute(outputOverride);
  else if(spec.contains("output"))
    bench->m_outputPath = resolve(spec["output"].get<std::string>());
  else
    bench->m_outputPath = std::filesystem::path(bench->m_specPath).replace_extension(".csv");

  if(!spec.contains("views") || !spec["views"].is_array() || spec["views"].empty())
  {
    LOGE("Bench spec: 'views' must be a non-empty array\n");
    return nullptr;
  }
  std::string order;
  try
  {
    for(const nlohmann::json& v : spec["views"])
    {
      if(!v.is_object())
      {
        LOGE("Bench spec: every view must be an object\n");
        return nullptr;
      }
      View view;
      view.name = v.value("name", "view" + std::to_string(bench->m_views.size()));
      if(!onlyKnownKeys(v, {"name", "recording", "camera", "time"}, "view '" + view.name + "'"))
        return nullptr;
      if(v.contains("recording") && v["recording"].is_string())
      {
        CameraRecording recording;
        if(!recording.load(nvutils::utf8FromPath(resolve(v["recording"].get<std::string>()))) || recording.m_frames.empty())
        {
          LOGE("Bench spec: view '%s' has no usable recording\n", view.name.c_str());
          return nullptr;
        }
        view.frames = std::move(recording.m_frames);
      }
      else if(v.contains("camera") && v["camera"].is_object())
      {
        view.fixedCamera = true;
        view.cameraSpec  = v["camera"];
        view.timeMs      = v.value("time", 1000.0);
        if(!std::isfinite(view.timeMs))
        {
          LOGE("Bench spec: view '%s' has a non-finite time\n", view.name.c_str());
          return nullptr;
        }
        // A misspelled key would silently keep the startup camera value.
        for(const auto& item : view.cameraSpec.items())
        {
          const std::string& key = item.key();
          if(key != "eye" && key != "ctr" && key != "up" && key != "fov")
          {
            LOGE("Bench spec: view '%s' camera key '%s' is not eye, ctr, up or fov\n", view.name.c_str(), key.c_str());
            return nullptr;
          }
        }
        for(const char* key : {"eye", "ctr", "up"})
        {
          if(!view.cameraSpec.contains(key))
            continue;
          const nlohmann::json& coordinates = view.cameraSpec[key];
          if(!coordinates.is_array() || coordinates.size() != 3)
          {
            LOGE("Bench spec: view '%s' camera '%s' must contain three numbers\n", view.name.c_str(), key);
            return nullptr;
          }
          for(size_t i = 0; i < coordinates.size(); ++i)
            if(!std::isfinite(coordinates[i].get<double>()))
            {
              LOGE("Bench spec: view '%s' camera '%s' contains a non-finite value\n", view.name.c_str(), key);
              return nullptr;
            }
        }
        // Explicit values are checked here, before the scene loads; start()
        // checks the values taken from the startup camera.
        const double fov = view.cameraSpec.value("fov", 60.0);
        if(!std::isfinite(fov) || fov < nvutils::CameraConstants::MIN_FOV || fov > nvutils::CameraConstants::MAX_FOV)
        {
          LOGE("Bench spec: view '%s' camera 'fov' must be in [%g, %g] degrees\n", view.name.c_str(),
               nvutils::CameraConstants::MIN_FOV, nvutils::CameraConstants::MAX_FOV);
          return nullptr;
        }
        const auto specVec = [&](const char* key) {
          const nlohmann::json& c = view.cameraSpec[key];
          return glm::dvec3(c[0].get<double>(), c[1].get<double>(), c[2].get<double>());
        };
        if(view.cameraSpec.contains("up") && glm::length(specVec("up")) <= nvutils::CameraConstants::EPSILON)
        {
          LOGE("Bench spec: view '%s' camera 'up' must be nonzero\n", view.name.c_str());
          return nullptr;
        }
        if(view.cameraSpec.contains("eye") && view.cameraSpec.contains("ctr")
           && glm::distance(specVec("eye"), specVec("ctr")) < nvutils::CameraConstants::MIN_DISTANCE)
        {
          LOGE("Bench spec: view '%s' camera 'eye' and 'ctr' must be apart\n", view.name.c_str());
          return nullptr;
        }
      }
      else
      {
        LOGE("Bench spec: view '%s' needs a 'recording' path or a 'camera' object\n", view.name.c_str());
        return nullptr;
      }
      bench->m_views.push_back(std::move(view));
    }

    nlohmann::json common = spec.value("settings", nlohmann::json::object());
    if(!common.is_object())
    {
      LOGE("Bench spec: 'settings' must be an object\n");
      return nullptr;
    }
    common = expandDottedKeys(common);
    if(!spec.contains("variants") || !spec["variants"].is_array() || spec["variants"].empty())
    {
      LOGE("Bench spec: 'variants' must be a non-empty array\n");
      return nullptr;
    }
    for(const nlohmann::json& v : spec["variants"])
    {
      if(!v.is_object())
      {
        LOGE("Bench spec: every variant must be an object\n");
        return nullptr;
      }
      Variant variant;
      variant.name = v.value("name", "variant" + std::to_string(bench->m_variants.size()));
      if(!onlyKnownKeys(v, {"name", "settings"}, "variant '" + variant.name + "'"))
        return nullptr;
      variant.overrides             = common;
      const nlohmann::json settings = v.value("settings", nlohmann::json::object());
      if(!settings.is_object())
      {
        LOGE("Bench spec: variant '%s' settings must be an object\n", variant.name.c_str());
        return nullptr;
      }
      variant.overrides.merge_patch(expandDottedKeys(settings));
      bench->m_variants.push_back(std::move(variant));
    }

    // "rotate" (default) starts each round one variant later, so a variant's
    // position within a view does not bias it; "fixed" keeps A B A B.
    order = spec.value("order", "rotate");
    if(order != "rotate" && order != "fixed")
    {
      LOGE("Bench spec: 'order' must be \"rotate\" or \"fixed\"\n");
      return nullptr;
    }
  }
  catch(const nlohmann::json::exception& e)
  {
    LOGE("Bench spec '%s' has an invalid value: %s\n", nvutils::utf8FromPath(specPath).c_str(), e.what());
    return nullptr;
  }
  const size_t maxCells = std::numeric_limits<uint32_t>::max();
  if(bench->m_views.size() > maxCells / bench->m_rounds
     || bench->m_variants.size() > maxCells / (bench->m_rounds * bench->m_views.size()))
  {
    LOGE("Bench spec: too many round, view and variant combinations\n");
    return nullptr;
  }
  const uint32_t variantCount = uint32_t(bench->m_variants.size());
  for(uint32_t round = 0; round < bench->m_rounds; ++round)
    for(uint32_t view = 0; view < uint32_t(bench->m_views.size()); ++view)
      for(uint32_t k = 0; k < variantCount; ++k)
        bench->m_cells.push_back({round, view, order == "rotate" ? (k + round) % variantCount : k});

  const int32_t idle = sampleIdleGpuUtilization();
  if(idle >= 10)
  {
    LOGW("Bench: GPU utilization is %d%% before this process started rendering\n", idle);
    bench->m_contention.push_back("GPU utilization before start: " + std::to_string(idle) + "%");
  }
  noteContention(bench->m_contention, "at launch");

  for(const std::filesystem::path& path : {bench->m_outputPath, summaryPath(bench->m_outputPath, "_summary.csv"),
                                           summaryPath(bench->m_outputPath, "_summary.txt")})
  {
    if(!canWriteOutput(path))
    {
      LOGE("Bench: cannot write '%s'\n", nvutils::utf8FromPath(path).c_str());
      return nullptr;
    }
  }

  LOGI("Bench: %zu view(s) x %u variant(s) x %u round(s), %u warmup + %u measured frames per cell -> %s\n",
       bench->m_views.size(), variantCount, bench->m_rounds, bench->m_warmupFrames, bench->m_frames,
       nvutils::utf8FromPath(bench->m_outputPath).c_str());
  return bench;
}

bool BenchMode::start(ForestElement& element)
{
  Renderer&          renderer = element.m_renderer;
  appconfig::Config& config   = *renderer.m_config;

  for(View& view : m_views)
  {
    if(!view.fixedCamera)
      continue;
    nvutils::CameraManipulator::Camera camera  = g_cameraManip->getCamera();
    auto                               readVec = [&](const char* key, glm::dvec3& out) {
      const nlohmann::json& j = view.cameraSpec;
      if(j.contains(key) && j[key].is_array() && j[key].size() == 3)
        out = {j[key][0].get<double>(), j[key][1].get<double>(), j[key][2].get<double>()};
    };
    readVec("eye", camera.eye);
    readVec("ctr", camera.ctr);
    readVec("up", camera.up);
    camera.fov = view.cameraSpec.value("fov", camera.fov);
    // CameraManipulator::setCamera refuses anything else and keeps the previous
    // view, so the cell would measure the wrong view under this name.
    if(camera.fov < nvutils::CameraConstants::MIN_FOV || camera.fov > nvutils::CameraConstants::MAX_FOV
       || glm::length(camera.up) <= nvutils::CameraConstants::EPSILON
       || glm::distance(camera.eye, camera.ctr) < nvutils::CameraConstants::MIN_DISTANCE)
    {
      LOGE("Bench spec: view '%s' camera needs a fov in [%g, %g] degrees, a nonzero up and eye apart from ctr\n",
           view.name.c_str(), nvutils::CameraConstants::MIN_FOV, nvutils::CameraConstants::MAX_FOV);
      return false;
    }
    for(uint32_t i = 0; i < m_frames + kLag; ++i)
      view.frames.push_back({camera, view.timeMs + double(i) * fixedDeltaTimeMs()});
  }

  // Every cell starts from the startup snapshot, so state a variant changes
  // (or that drifts while rendering) never carries into the next cell.
  for(Variant& variant : m_variants)
  {
    variant.tree = config.initialSnapshot();
    variant.tree.merge_patch(variant.overrides);
  }

  // Try each variant once before anything is measured: a misspelled key would
  // otherwise make two identical variants. The beauty mode is put back because
  // these applies skip the pipeline recompile a mode change needs.
  const Dlss::Mode         startupBeautyMode = renderer.dlssBeautyMode();
  std::vector<std::string> unknown;
  for(const Variant& variant : m_variants)
  {
    for(const std::string& path : config.applyOverrides(variant.tree, element))
      if(containsDottedPath(variant.overrides, path))
        unknown.push_back(variant.name + ": " + path);
    // The config's camera section only sets the Home view; views[].camera
    // places the bench camera.
    if(containsDottedPath(variant.overrides, "camera"))
      unknown.push_back(variant.name + ": camera (use views[].camera)");
  }
  config.applyOverrides(config.initialSnapshot(), element);
  renderer.setDlssBeautyMode(startupBeautyMode);
  if(!unknown.empty())
  {
    for(const std::string& u : unknown)
      LOGE("Bench spec: no runtime setting reads '%s'\n", u.c_str());
    return false;
  }

  renderer.m_pinnedDeltaTimeMs = fixedDeltaTimeMs();
  m_startTime                  = std::chrono::steady_clock::now();
  return true;
}

void BenchMode::beginCell(ForestElement& element)
{
  Renderer&      renderer = element.m_renderer;
  const Cell&    cell     = m_cells[m_cell];
  const Variant& variant  = m_variants[cell.variant];

  renderer.m_recording.m_frames       = m_views[cell.view].frames;
  renderer.m_recording.m_currentFrame = 0;

  UiVariant ctx = element.makeUiVariant();
  // Also restarts the history (frameIndex 0).
  app_ui::sections::applyConfigChange(ctx, [&] { renderer.m_config->applyOverrides(variant.tree, element); });

  if(m_cell > 0 && cell.round != m_cells[m_cell - 1].round)
    noteContention(m_contention, "round " + std::to_string(cell.round));

  LOGI("Bench: round %u/%u, view '%s', variant '%s'\n", cell.round + 1, m_rounds, m_views[cell.view].name.c_str(),
       variant.name.c_str());
  m_phase        = Phase::eWarmup;
  m_frameInPhase = 0;
}

uint32_t BenchMode::columnIndex(const std::string& name, bool isCount)
{
  auto it = m_columnByName.find(name);
  if(it != m_columnByName.end())
    return it->second;
  const uint32_t index = uint32_t(m_columns.size());
  m_columns.push_back({name, isCount});
  m_columnByName[name] = index;
  return index;
}

void BenchMode::recordRow(ForestElement& element, uint32_t frame)
{
  Renderer& renderer = element.m_renderer;
  Row       row{m_cell, frame, {}};
  auto      set = [&](const std::string& name, bool isCount, double value) {
    const uint32_t index = columnIndex(name, isCount);
    if(row.values.size() <= index)
      row.values.resize(index + 1, kNaN);
    row.values[index] = value;
  };

  nvutils::ProfilerTimeline::Snapshot snapshot;
  renderer.m_profilerTimeline->getFrameSnapshot(snapshot);
  for(size_t i = 0; i < snapshot.timerNames.size(); ++i)
    if(snapshot.timerInfos[i].numAveraged > 0)
      set(snapshot.timerNames[i], false, snapshot.timerInfos[i].gpu.last);

  if(const forest_shaderio::ForestShaderOutput* readback = renderer.m_forestDx12.m_readback)
  {
    set("Update instance", true, double(readback->updateInstanceCount));
    set("Write instance", true, double(readback->writeInstanceCount));
    set("Instances in PTLAS", true, double(readback->instanceCountInPtlas));
    set("Canceled allocations", true, double(readback->canceledAllocations));
    set("Item occupancy permille", true, double(std::round(1000.f * renderer.m_forestDx12.getItemOccupancy())));
    set("LOD budget throttle permille", true, double(std::round(1000.f * renderer.m_forestDx12.getLodBudgetThrottle())));
  }
  m_rows.push_back(std::move(row));
}

void BenchMode::tick(ForestElement& element)
{
  if(m_phase == Phase::eDone)
    return;
  Renderer& renderer = element.m_renderer;

  if(m_phase == Phase::eStart)
  {
    if(!start(element))
    {
      m_phase = Phase::eDone;
      renderer.requestExit(1, "benchmark specification rejected");
      return;
    }
    m_cell = 0;
    beginCell(element);
    return;
  }

  if(m_phase == Phase::eWarmup)
  {
    // Frames spent waiting for a recompile are not warmup.
    if(element.m_pendingRecompile.any() || ++m_frameInPhase <= m_warmupFrames)
    {
      renderer.m_recording.m_currentFrame = 0;
      return;
    }
    m_phase        = Phase::eMeasure;
    m_frameInPhase = 0;
  }

  if(m_frameInPhase >= kLag)
  {
    recordRow(element, m_frameInPhase - kLag);
    if(m_frameInPhase - kLag + 1 == m_frames)
    {
      if(++m_cell == m_cells.size())
        finish(element);
      else
        beginCell(element);
      return;
    }
  }
  const std::vector<CameraRecording::Frame>& frames = renderer.m_recording.m_frames;
  renderer.m_recording.m_currentFrame               = m_frameInPhase % frames.size();
  ++m_frameInPhase;
}

bool BenchMode::writeFrames(const std::filesystem::path& path) const
{
  if(!ensureParentDirectory(path))
    return false;
  std::ofstream out(path, std::ios::binary);
  if(!out)
    return false;
  out << "round,view,variant,frame";
  for(const Column& column : m_columns)
    out << ',' << csvQuote(column.name);
  out << '\n';
  for(const Row& row : m_rows)
  {
    const Cell& cell = m_cells[row.cell];
    out << cell.round << ',' << csvQuote(m_views[cell.view].name) << ',' << csvQuote(m_variants[cell.variant].name)
        << ',' << row.frame;
    for(size_t c = 0; c < m_columns.size(); ++c)
    {
      const double v = c < row.values.size() ? row.values[c] : kNaN;
      out << ',' << formatValue(v, m_columns[c].isCount ? "%.0f" : "%.3f");
    }
    out << '\n';
  }
  out.close();
  return bool(out);
}

bool BenchMode::writeSummary(const std::filesystem::path& csvPath, const std::filesystem::path& textPath) const
{
  const uint32_t viewCount    = uint32_t(m_views.size());
  const uint32_t variantCount = uint32_t(m_variants.size());
  const uint32_t columnCount  = uint32_t(m_columns.size());

  // values[view][variant][round][column]
  std::vector<std::vector<std::vector<std::vector<std::vector<double>>>>> values(
      viewCount,
      std::vector<std::vector<std::vector<std::vector<double>>>>(
          variantCount, std::vector<std::vector<std::vector<double>>>(m_rounds, std::vector<std::vector<double>>(columnCount))));
  for(const Row& row : m_rows)
  {
    const Cell& cell = m_cells[row.cell];
    for(uint32_t c = 0; c < columnCount && c < row.values.size(); ++c)
      if(!std::isnan(row.values[c]))
        values[cell.view][cell.variant][cell.round][c].push_back(row.values[c]);
  }

  struct CellSummary
  {
    Stats               all;
    std::vector<double> roundMedians;
  };
  auto summarize = [&](uint32_t view, uint32_t variant, uint32_t column) {
    CellSummary         s;
    std::vector<double> merged;
    for(uint32_t r = 0; r < m_rounds; ++r)
    {
      const std::vector<double>& v = values[view][variant][r][column];
      merged.insert(merged.end(), v.begin(), v.end());
      s.roundMedians.push_back(computeStats(v).median);
    }
    s.all = computeStats(std::move(merged));
    return s;
  };

  // `s` against `base`: median delta, per-round deltas, and the spread of `s`'s round medians.
  struct Comparison
  {
    double delta    = kNaN;
    double percent  = kNaN;
    double roundMin = kNaN;
    double roundMax = kNaN;
    double spread   = kNaN;
  };
  auto compare = [&](const CellSummary& base, const CellSummary& s) {
    Comparison d;
    d.delta        = s.all.median - base.all.median;
    d.percent      = base.all.median != 0.0 ? 100.0 * d.delta / base.all.median : kNaN;
    double minimum = kNaN;
    double maximum = kNaN;
    for(uint32_t r = 0; r < m_rounds; ++r)
    {
      const double median = s.roundMedians[r];
      if(!std::isnan(median))
      {
        minimum = std::isnan(minimum) ? median : std::min(minimum, median);
        maximum = std::isnan(maximum) ? median : std::max(maximum, median);
      }
      const double rd = median - base.roundMedians[r];
      d.roundMin      = std::isnan(d.roundMin) ? rd : std::min(d.roundMin, rd);
      d.roundMax      = std::isnan(d.roundMax) ? rd : std::max(d.roundMax, rd);
    }
    d.spread = maximum - minimum;
    return d;
  };

  if(!ensureParentDirectory(csvPath))
    return false;
  std::ofstream csv(csvPath, std::ios::binary);
  std::ofstream text(textPath, std::ios::binary);
  if(!csv || !text)
    return false;

  csv << "view,variant,timer,unit,median,p10,p90,delta,delta_pct,round_delta_min,round_delta_max,round_spread\n";
  std::string  report;
  char         line[512];
  const double wallSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - m_startTime).count();
  snprintf(line, sizeof(line), "Bench %s: %u round(s) x %u measured frames per cell, %u warmup, %.0f s\n",
           nvutils::utf8FromPath(m_specPath.filename()).c_str(), m_rounds, m_frames, m_warmupFrames, wallSeconds);
  report += line;
  report += "Per pass: median [p10 p90] in us; for later variants, delta vs '" + m_variants[0].name
            + "' (percent) and the per-round deltas (min..max) as a noise estimate.\n";
  report += m_contention.empty() ? "Contention: none detected\n" : "Contention:\n";
  for(const std::string& c : m_contention)
    report += "  " + c + "\n";

  for(uint32_t view = 0; view < viewCount; ++view)
  {
    std::vector<std::vector<CellSummary>> cells(variantCount);
    for(uint32_t k = 0; k < variantCount; ++k)
      for(uint32_t c = 0; c < columnCount; ++c)
        cells[k].push_back(summarize(view, k, c));

    std::vector<uint32_t> shown;
    for(uint32_t c = 0; c < columnCount; ++c)
    {
      for(uint32_t k = 0; k < variantCount; ++k)
      {
        const CellSummary& s = cells[k][c];
        const Comparison   d = compare(cells[0][c], s);
        csv << csvQuote(m_views[view].name) << ',' << csvQuote(m_variants[k].name) << ',' << csvQuote(m_columns[c].name) << ','
            << (m_columns[c].isCount ? "count" : "us") << ',' << formatValue(s.all.median) << ',' << formatValue(s.all.p10)
            << ',' << formatValue(s.all.p90) << ',' << formatValue(d.delta) << ',' << formatValue(d.percent) << ','
            << formatValue(d.roundMin) << ',' << formatValue(d.roundMax) << ',' << formatValue(d.spread) << '\n';
      }
      // The readable table keeps the frame totals and the passes that matter.
      double largest = 0.0;
      for(uint32_t k = 0; k < variantCount; ++k)
        if(!std::isnan(cells[k][c].all.median))
          largest = std::max(largest, cells[k][c].all.median);
      if(!m_columns[c].isCount && (largest >= 50.0 || m_columns[c].name == "Frame" || m_columns[c].name == "Render"))
        shown.push_back(c);
    }
    // Passes missing from the baseline follow the measured baseline passes.
    std::stable_sort(shown.begin(), shown.end(), [&](uint32_t a, uint32_t b) {
      const double lhs = cells[0][a].all.median;
      const double rhs = cells[0][b].all.median;
      return !std::isnan(lhs) && (std::isnan(rhs) || lhs > rhs);
    });

    report += "\nView '" + m_views[view].name + "'\n";
    snprintf(line, sizeof(line), "  %-30s", "pass");
    report += line;
    for(uint32_t k = 0; k < variantCount; ++k)
    {
      snprintf(line, sizeof(line), k == 0 ? "  %-26s" : "  %-61s", m_variants[k].name.c_str());
      report += line;
    }
    report += "\n";
    for(uint32_t c : shown)
    {
      snprintf(line, sizeof(line), "  %-30s", m_columns[c].name.c_str());
      report += line;
      for(uint32_t k = 0; k < variantCount; ++k)
      {
        const CellSummary& s = cells[k][c];
        // A pass that did not run in a variant shows "-" and gets no delta.
        if(std::isnan(s.all.median))
          snprintf(line, sizeof(line), k == 0 ? "  %-26s" : "  %-61s", "-");
        else
          snprintf(line, sizeof(line), "  %8.1f [%7.1f %7.1f]", s.all.median, s.all.p10, s.all.p90);
        report += line;
        if(k == 0 || std::isnan(s.all.median) || std::isnan(cells[0][c].all.median))
        {
          if(k > 0 && !std::isnan(s.all.median))
            report += std::string(35, ' ');
          continue;
        }
        const Comparison  d          = compare(cells[0][c], s);
        const std::string percent    = std::isnan(d.percent) ? "n/a" : formatValue(d.percent, "%+5.1f") + "%";
        const std::string roundRange = std::isnan(d.roundMin) || std::isnan(d.roundMax) ?
                                           "n/a" :
                                           formatValue(d.roundMin, "%+7.1f") + ".." + formatValue(d.roundMax, "%+7.1f");
        snprintf(line, sizeof(line), " %+8.1f (%6s) %16s", d.delta, percent.c_str(), roundRange.c_str());
        report += line;
      }
      report += "\n";
    }
  }

  text << report;
  LOGI("\n%s\n", report.c_str());
  csv.close();
  text.close();
  return bool(csv) && bool(text);
}

void BenchMode::finish(ForestElement& element)
{
  m_phase = Phase::eDone;
  noteContention(m_contention, "at the end");

  const std::filesystem::path summaryCsv  = summaryPath(m_outputPath, "_summary.csv");
  const std::filesystem::path summaryText = summaryPath(m_outputPath, "_summary.txt");

  const bool ok = writeFrames(m_outputPath) && writeSummary(summaryCsv, summaryText);
  if(!ok)
  {
    LOGE("Bench: cannot write the results next to '%s'\n", nvutils::utf8FromPath(m_outputPath).c_str());
    element.m_renderer.requestExit(1, "benchmark results could not be written");
    return;
  }
  LOGI("Bench: per-frame timers in %s, summary in %s\n", nvutils::utf8FromPath(m_outputPath).c_str(),
       nvutils::utf8FromPath(summaryText).c_str());
  element.m_renderer.requestExit(0, "benchmark finished");
}
