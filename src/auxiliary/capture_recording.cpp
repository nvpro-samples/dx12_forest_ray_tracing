/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// CameraRecording — load/save, streamed recording and frame-by-frame playback
// of a captured camera path. Format and rationale: see capture_recording.hpp.

#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>

#include "capture_recording.hpp"
#include "renderer.hpp"

#include "nvutils/profiler.hpp"

#include "nvutils/camera_manipulator.hpp"
#include "nvutils/file_operations.hpp"
extern std::shared_ptr<nvutils::CameraManipulator> g_cameraManip;

// A .rec file stores Frame records raw: eye, ctr, up (dvec3), fov (double),
// nearFar, orthMag (dvec2), projectionType (int32, 4 bytes padding), time
// (double). A layout change of nvutils' Camera needs a format_version bump.
static_assert(sizeof(CameraRecording::Frame) == 128, "camera recording frame layout changed");
static_assert(offsetof(CameraRecording::Frame, camera.projectionType) == 112, "camera recording frame layout changed");
static_assert(offsetof(CameraRecording::Frame, time) == 120, "camera recording frame layout changed");

static bool ensureOutputDirectory(const std::filesystem::path& path)
{
  if(!path.has_parent_path())
    return true;

  std::error_code ec;
  std::filesystem::create_directories(path.parent_path(), ec);
  if(ec)
  {
    LOGE("Failed to create recording output directory '%s': %s\n", nvutils::utf8FromPath(path.parent_path()).c_str(),
         ec.message().c_str());
    return false;
  }
  return true;
}

CameraRecording::~CameraRecording()
{
  endRecording();
}

bool CameraRecording::load(const std::string& filename)
{
  m_frames.clear();
  m_currentFrame = 0;

  std::ifstream in(nvutils::pathFromUtf8(filename), std::ios::binary | std::ios::ate);
  if(!in)
  {
    LOGE("Failed to open camera recording '%s' for reading\n", filename.c_str());
    return false;
  }

  const std::streamoff size = in.tellg();
  if(size < std::streamoff(sizeof(Header)) || (size - sizeof(Header)) % sizeof(Frame) != 0)
  {
    LOGE("Camera recording '%s' is truncated or corrupt (%lld bytes)\n", filename.c_str(), static_cast<long long>(size));
    return false;
  }
  in.seekg(0);
  Header header;
  if(!in.read(reinterpret_cast<char*>(&header), sizeof(header)) || header.version != Header::format_version)
  {
    LOGE("Camera recording '%s' has an unsupported format version\n", filename.c_str());
    return false;
  }

  const size_t count = size_t((size - sizeof(Header)) / sizeof(Frame));
  if(count == 0)
  {
    LOGE("Camera recording '%s' contains no frames\n", filename.c_str());
    return false;
  }
  try
  {
    m_frames.resize(count);
  }
  catch(const std::exception& e)
  {
    LOGE("Cannot allocate %zu camera recording frames from '%s': %s\n", count, filename.c_str(), e.what());
    return false;
  }
  if(!in.read(reinterpret_cast<char*>(m_frames.data()), std::streamsize(count * sizeof(Frame))))
  {
    LOGE("Camera recording '%s' ended early while reading %zu frames\n", filename.c_str(), count);
    m_frames.clear();
    return false;
  }

  for(size_t i = 0; i < m_frames.size(); ++i)
  {
    const Frame& frame  = m_frames[i];
    const auto&  camera = frame.camera;
    bool         valid  = std::isfinite(frame.time) && std::isfinite(camera.fov);
    for(int component = 0; component < 3; ++component)
      valid = valid && std::isfinite(camera.eye[component]) && std::isfinite(camera.ctr[component])
              && std::isfinite(camera.up[component]);
    for(int component = 0; component < 2; ++component)
      valid = valid && std::isfinite(camera.nearFar[component]) && std::isfinite(camera.orthMag[component]);
    valid = valid && camera.nearFar.x > 0.0 && camera.nearFar.y > camera.nearFar.x;
    // CameraManipulator::setCamera refuses these and keeps the previous view.
    valid = valid && camera.fov >= nvutils::CameraConstants::MIN_FOV && camera.fov <= nvutils::CameraConstants::MAX_FOV
            && glm::length(camera.up) > nvutils::CameraConstants::EPSILON
            && glm::distance(camera.eye, camera.ctr) >= nvutils::CameraConstants::MIN_DISTANCE;
    if(!valid)
    {
      LOGE("Camera recording '%s' has invalid camera values (fov, up, eye on ctr), clipping planes, or time at frame %zu\n",
           filename.c_str(), i);
      m_frames.clear();
      return false;
    }
  }

  LOGI("Number of frames in recording: %zu\n", count);
  return true;
}

bool CameraRecording::beginRecording(const std::string& filename)
{
  endRecording();

  m_frames.clear();
  m_currentFrame                   = 0;
  m_recordingWriteFailed           = false;
  m_recordedFrames                 = 0;
  m_recordingFilename              = filename;
  const std::filesystem::path path = nvutils::pathFromUtf8(filename);
  if(!ensureOutputDirectory(path))
    return false;

  if(_wfopen_s(&m_recordingOut, path.c_str(), L"wb") != 0 || m_recordingOut == nullptr)
  {
    LOGE("Failed to open camera recording output file '%s'\n", filename.c_str());
    m_recordingOut = nullptr;
    return false;
  }

  Header header;
  if(fwrite(&header, sizeof(Header), 1, m_recordingOut) != 1 || fflush(m_recordingOut) != 0)
  {
    LOGE("Failed to write camera recording header to '%s'\n", filename.c_str());
    fclose(m_recordingOut);
    m_recordingOut = nullptr;
    return false;
  }
  LOGI("Streaming camera recording to '%s'\n", filename.c_str());
  return true;
}

void CameraRecording::endRecording()
{
  if(m_recordingOut == nullptr)
    return;

  const bool flushFailed = fflush(m_recordingOut) != 0;
  const bool closeFailed = fclose(m_recordingOut) != 0;
  m_recordingOut         = nullptr;
  if(flushFailed || closeFailed)
  {
    m_recordingWriteFailed = true;
    LOGE("Failed to finish camera recording '%s'\n", m_recordingFilename.c_str());
    return;
  }
  LOGI("Closed streaming camera recording '%s' (%llu frames)\n", m_recordingFilename.c_str(),
       static_cast<unsigned long long>(m_recordedFrames));
}

void CameraRecording::recordFrame(double time)
{
  // Zeroed first so the padding written to the file is deterministic.
  Frame frame;
  memset(&frame, 0, sizeof(frame));
  frame.camera = g_cameraManip->getCamera();
  frame.time   = time;

  if(m_recordingOut == nullptr || m_recordingWriteFailed)
    return;

  if(fwrite(&frame, sizeof(Frame), 1, m_recordingOut) != 1 || fflush(m_recordingOut) != 0)
  {
    LOGE("Failed to append camera recording frame to '%s'\n", m_recordingFilename.c_str());
    m_recordingWriteFailed = true;
    fclose(m_recordingOut);
    m_recordingOut = nullptr;
    return;
  }
  ++m_recordedFrames;
}

bool CameraRecording::playNextFrame()
{
  if(m_currentFrame >= m_frames.size())
    return false;
  g_cameraManip->setCamera(m_frames[m_currentFrame].camera, true);
  ++m_currentFrame;
  return m_currentFrame < m_frames.size();
}

void CameraRecording::recordStats()
{
  StatsFrame stats;

  // Forest readback counters (live every frame, see forest_dx12.cpp) go into the
  // stats CSV next to the profiler timers, which are running averages from the
  // profiler's latest completed frame (a few frames behind the counters).
  // m_readback is null until the forest is initialized.
  if(const forest_shaderio::ForestShaderOutput* readback = m_renderer->m_forestDx12.m_readback)
  {
    stats.statMap["Update instance"]    = {"Count", double(readback->updateInstanceCount)};
    stats.statMap["Write instance"]     = {"Count", double(readback->writeInstanceCount)};
    stats.statMap["Instances in PTLAS"] = {"Count", double(readback->instanceCountInPtlas)};
  }

  nvutils::ProfilerTimeline::Snapshot snapShot;
  m_renderer->m_profilerTimeline->getFrameSnapshot(snapShot);
  for(size_t i = 0; i < snapShot.timerNames.size(); i++)
    stats.statMap[snapShot.timerNames[i]] = {"us", double(snapShot.timerInfos[i].gpu.average)};

  m_statsFrames.push_back(stats);
}
