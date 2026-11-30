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

#include "camera_path.hpp"

#include "app_ui.hpp"

#include <nvgui/camera.hpp>
#include <nvgui/IconsMaterialSymbols.h>
#include <nvgui/property_editor.hpp>
#include <nvgui/tooltip.hpp>
#include <nvutils/logger.hpp>

#include <fmt/format.h>
#include <tinygltf/json.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace PE = nvgui::PropertyEditor;

std::shared_ptr<CameraPathPlugin> g_cameraPathPlugin = std::make_shared<CameraPathPlugin>();

namespace {

constexpr ImVec4 s_nvidiaGreen   = ImVec4(0.46f, 0.72f, 0.0f, 1.0f);
constexpr float  s_buttonSpacing = 4.0f;

// Calls PropertyEditor::begin() and sets the second column to auto-stretch.
bool PeBeginAutostretch(const char* label)
{
  if(!PE::begin(label, ImGuiTableFlags_SizingFixedFit))
    return false;
  ImGui::TableSetupColumn("Property");
  ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch);
  return true;
}

// Catmull-Rom spline evaluation for a dvec3
glm::dvec3 catmullRom(const glm::dvec3& p0, const glm::dvec3& p1, const glm::dvec3& p2, const glm::dvec3& p3, double t)
{
  double t2 = t * t;
  double t3 = t2 * t;
  return 0.5 * ((2.0 * p1) + (-p0 + p2) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
}

// Returns the effective transition time for a path (per-path override or global fallback)
double getEffectiveTransitionTime(const CameraPathPlugin::CameraPath& path, const nvutils::CameraManipulator& cameraManip)
{
  return (path.transitionTime >= 0.0f) ? static_cast<double>(path.transitionTime) : cameraManip.getAnimationDuration();
}

// True when every waypoint names an existing preset, i.e. the path can play.
// A waypoint added in the UI stays unassigned (-1) until a preset is picked,
// and indices read back from the camera file (<exe>.json) may outlive the
// presets they named.
bool allWaypointsAssigned(const CameraPathPlugin::CameraPath& path)
{
  const int presetCount = static_cast<int>(nvgui::GetCameras().size());
  for(const CameraPathPlugin::PathWaypoint& wp : path.waypoints)
  {
    if(wp.presetIndex < 0 || wp.presetIndex >= presetCount)
      return false;
  }
  return true;
}

template <class T>
void getJsonValue(const nlohmann::json& j, const std::string& key, T& output)
{
  const auto it = j.find(key);
  if(it != j.end())
  {
    output = it->get<T>();
  }
}

}  // namespace

// Stepped playback: animate segment-by-segment, pausing at each waypoint
void CameraPathPlugin::updatePathStepped(nvutils::CameraManipulator& cameraManip, const CameraPath& path)
{
  // The stepped playback mode makes use of cameraManip's built-in
  // interpolation; every time the animation finishes, we advance to the
  // next waypoint.
  if(cameraManip.isAnimated())
  {
    return;
  }

  if(m_pathCurrentWaypoint < static_cast<int>(path.waypoints.size()))
  {
    if(path.waypoints[m_pathCurrentWaypoint].presetIndex >= 0)
    {
      // The manipulator reads its duration on every animation frame, so a per-path
      // override stays in place until onUpdateAnim restores it after the transition.
      if(path.transitionTime >= 0.0f)
      {
        if(m_savedAnimationDuration < 0.0)
          m_savedAnimationDuration = cameraManip.getAnimationDuration();
        cameraManip.setAnimationDuration(static_cast<double>(path.transitionTime));
      }

      cameraManip.setCamera(nvgui::GetCameras()[path.waypoints[m_pathCurrentWaypoint].presetIndex], false);
    }
    // The camera now travels from the previous target to this waypoint.
    m_pathSegmentFrom = m_pathSegmentTo;
    m_pathSegmentTo   = m_pathCurrentWaypoint;
    m_pathCurrentWaypoint++;
  }
  else if(path.loop && !path.waypoints.empty())
  {
    m_pathCurrentWaypoint = 0;
  }
  else
  {
    m_pathPlaying = false;
  }
}

// Smooth playback: continuous Catmull-Rom motion through all waypoints
void CameraPathPlugin::updatePathSmooth(nvutils::CameraManipulator& cameraManip, const CameraPath& path)
{
  const int n = static_cast<int>(path.waypoints.size());
  if(path.waypoints.size() < 2)
  {
    m_pathPlaying = false;
    return;
  }

  // onUpdateAnim has already rejected paths with an unassigned waypoint.
  const std::vector<nvutils::CameraManipulator::Camera>& presets = nvgui::GetCameras();
  auto getCamera = [&](int waypointIndex) -> const nvutils::CameraManipulator::Camera& {
    return presets[path.waypoints[waypointIndex].presetIndex];
  };

  // When looping, add an extra segment from last back to first
  int    numSegments   = path.loop ? n : (n - 1);
  double segDuration   = std::max(0.01, getEffectiveTransitionTime(path, cameraManip));
  double totalDuration = numSegments * segDuration;

  // Compute elapsed time: fixed timestep when targetFps > 0, wall clock otherwise
  const double timeMs = cameraManip.getTimeMs();
  double       elapsed;
  bool         fixedFps = (path.targetFps > 0.0f);
  if(fixedFps)
  {
    elapsed = static_cast<double>(m_pathFrameCount) / static_cast<double>(path.targetFps);
    m_pathFrameCount++;
  }
  else
  {
    elapsed = (timeMs - m_pathStartTime) * 1e-3;
  }

  if(elapsed >= totalDuration)
  {
    if(path.loop)
    {
      if(fixedFps)
        m_pathFrameCount = 1;  // this frame is frame 0 of the next lap
      else
        m_pathStartTime = timeMs;
      elapsed = 0.0;
    }
    else
    {
      cameraManip.setCamera(getCamera(n - 1));
      m_pathPlaying = false;
      return;
    }
  }

  // Apply smootherstep (Perlin) to global time for gentle acceleration/deceleration
  double globalT = std::min(elapsed / totalDuration, 1.0);
  if(!path.loop)
    globalT = globalT * globalT * globalT * (globalT * (globalT * 6.0 - 15.0) + 10.0);

  // Map eased global time to segment index + local t in [0,1]
  double scaledT = globalT * numSegments;
  int    seg     = std::min(static_cast<int>(scaledT), numSegments - 1);
  double localT  = scaledT - seg;
  // The waypoint table highlights the two ends of this segment (the looping
  // return segment ends on the first waypoint).
  m_pathSegmentFrom = seg;
  m_pathSegmentTo   = (seg + 1) % n;

  // Get the four Catmull-Rom control points.
  // Always use clamped indices for segments 0..N-2 so the trajectory is
  // identical whether looping or not.  The return segment (last->first,
  // loop only) gets its own clamped neighbors.
  int i0, i1, i2, i3;
  if(path.loop && seg == n - 1)
  {
    // Return segment: last -> first, with clamped tangent neighbors
    i0 = std::max(n - 2, 0);
    i1 = n - 1;
    i2 = 0;
    i3 = std::min(1, n - 1);
  }
  else
  {
    // Regular segment (same for loop and non-loop)
    i0 = std::max(seg - 1, 0);
    i1 = seg;
    i2 = seg + 1;
    i3 = std::min(seg + 2, n - 1);
  }

  const auto& c0 = getCamera(i0);
  const auto& c1 = getCamera(i1);
  const auto& c2 = getCamera(i2);
  const auto& c3 = getCamera(i3);

  nvutils::CameraManipulator::Camera interpolated = c1;
  interpolated.eye                                = catmullRom(c0.eye, c1.eye, c2.eye, c3.eye, localT);
  interpolated.ctr                                = catmullRom(c0.ctr, c1.ctr, c2.ctr, c3.ctr, localT);
  interpolated.up                                 = glm::normalize(catmullRom(c0.up, c1.up, c2.up, c3.up, localT));
  interpolated.fov                                = glm::mix(c1.fov, c2.fov, localT);
  interpolated.nearFar                            = glm::mix(c1.nearFar, c2.nearFar, localT);
  interpolated.orthMag                            = glm::mix(c1.orthMag, c2.orthMag, localT);

  cameraManip.setCamera(interpolated, true);
}

void CameraPathPlugin::onUpdateAnim(nvutils::CameraManipulator& cameraManip)
{
  // Restore the global animation duration once a per-path transition has
  // finished, or when playback stopped or was interrupted.
  if(m_savedAnimationDuration >= 0.0 && (!cameraManip.isAnimated() || !m_pathPlaying))
  {
    cameraManip.setAnimationDuration(m_savedAnimationDuration);
    m_savedAnimationDuration = -1.0;
  }

  // Advance camera path playback
  if(m_pathPlaying && m_playingPathIndex >= 0 && m_playingPathIndex < static_cast<int>(m_paths.size()))
  {
    const CameraPath& path = m_paths[m_playingPathIndex];

    // The path can be edited while it plays, and preset indices come from
    // <exe>.json, which is shared across scenes; stop rather than index a
    // preset that is not there.
    if(!allWaypointsAssigned(path))
    {
      LOGW("Camera path '%s' has an unassigned waypoint or a missing camera preset; playback stopped\n", path.name.c_str());
      m_pathPlaying = false;
      return;
    }

    if(path.smooth)
      updatePathSmooth(cameraManip, path);
    else
      updatePathStepped(cameraManip, path);
  }
}

// Draws the UI for a single camera path (action bar + waypoint table + add button).
// Returns true if the path was changed.
bool CameraPathPlugin::cameraPathUI(const int pathIndex, const nvutils::CameraManipulator& cameraM, bool& wasDeleted)
{
  CameraPath& path = m_paths[pathIndex];

  const std::vector<nvutils::CameraManipulator::Camera>& presetCameras = nvgui::GetCameras();
  const int                                              presetCount   = static_cast<int>(presetCameras.size());
  const bool                                             isPlaying = m_pathPlaying && m_playingPathIndex == pathIndex;
  wasDeleted                                                       = false;
  bool changed                                                     = false;

  std::string header =
      path.name.empty() ? fmt::format("Path {}###CamPath", pathIndex + 1) : fmt::format("{}###CamPath", path.name);
  ImGui::PushID(pathIndex);
  bool treeOpen = ImGui::TreeNodeEx(header.c_str(), ImGuiTreeNodeFlags_AllowOverlap);

  // --- Play & Loop buttons on the header line (always visible) ---
  ImGui::SameLine(0, s_buttonSpacing * 2);
  ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyle().Colors[ImGuiCol_ChildBg]);

  // Play / Pause
  if(isPlaying)
  {
    ImGui::PushStyleColor(ImGuiCol_Button, app_ui::uiColor(s_nvidiaGreen.x, s_nvidiaGreen.y, s_nvidiaGreen.z, 0.7f));
    if(ImGui::SmallButton(ICON_MS_PAUSE))
      m_pathPlaying = false;
    ImGui::PopStyleColor();
    nvgui::tooltip("Stop playback (Play restarts from the first waypoint)");
  }
  else
  {
    ImGui::BeginDisabled(!allWaypointsAssigned(path));
    if(ImGui::SmallButton(ICON_MS_PLAY_ARROW))
    {
      m_pathPlaying         = true;
      m_playingPathIndex    = pathIndex;
      m_pathCurrentWaypoint = 0;
      m_pathSegmentFrom     = -1;
      m_pathSegmentTo       = -1;
      m_pathStartTime       = cameraM.getTimeMs();
      m_pathFrameCount      = 0;
    }
    nvgui::tooltip("Play this path");
    ImGui::EndDisabled();
  }

  // Loop toggle
  ImGui::SameLine(0, s_buttonSpacing);
  bool loopBefore = path.loop;
  if(loopBefore)
    ImGui::PushStyleColor(ImGuiCol_Button, app_ui::uiColor(s_nvidiaGreen.x, s_nvidiaGreen.y, s_nvidiaGreen.z, 0.7f));
  if(ImGui::SmallButton(ICON_MS_REPEAT))
  {
    path.loop = !path.loop;
    changed   = true;
  }
  if(loopBefore)
    ImGui::PopStyleColor();
  nvgui::tooltip(path.loop ? "Loop: ON" : "Loop: OFF");

  ImGui::PopStyleColor();

  if(!treeOpen)
  {
    ImGui::PopID();
    return changed;
  }

  // --- Expanded action bar (smooth, clear, delete) ---
  ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyle().Colors[ImGuiCol_ChildBg]);

  // Smooth toggle
  bool smoothBefore = path.smooth;
  if(smoothBefore)
    ImGui::PushStyleColor(ImGuiCol_Button, app_ui::uiColor(s_nvidiaGreen.x, s_nvidiaGreen.y, s_nvidiaGreen.z, 0.7f));
  if(ImGui::Button(ICON_MS_LOOP))
  {
    path.smooth = !path.smooth;
    changed     = true;
  }
  if(smoothBefore)
    ImGui::PopStyleColor();
  nvgui::tooltip(path.smooth ? "Smooth: ON (continuous motion)" : "Smooth: OFF (stop at each waypoint)");

  // Clear waypoints
  ImGui::SameLine(0, s_buttonSpacing);
  ImGui::BeginDisabled(path.waypoints.empty());
  if(ImGui::Button(ICON_MS_CLEAR_ALL))
  {
    path.waypoints.clear();
    if(isPlaying)
      m_pathPlaying = false;
    changed = true;
  }
  nvgui::tooltip("Clear all waypoints");
  ImGui::EndDisabled();

  // Delete path
  ImGui::SameLine(0, s_buttonSpacing);
  if(ImGui::Button(ICON_MS_DELETE))
  {
    wasDeleted = true;
    if(isPlaying)
      m_pathPlaying = false;
  }
  nvgui::tooltip("Delete this path");

  ImGui::PopStyleColor();

  // --- Name & transition time ---
  if(!wasDeleted)
  {
    if(PeBeginAutostretch("##PathSettings"))
    {
      // Editable path name
      char              nameBuf[128] = {};
      const std::string placeholder  = fmt::format("Path {}", pathIndex + 1);
      snprintf(nameBuf, sizeof(nameBuf), "%s", path.name.c_str());
      PE::entry("Name", [&] {
        ImGui::SetNextItemWidth(-1);
        if(ImGui::InputTextWithHint("##PathName", placeholder.c_str(), nameBuf, sizeof(nameBuf)))
        {
          path.name = nameBuf;
          changed   = true;
        }
        return false;
      });

      // Per-path transition time
      bool useCustom = (path.transitionTime >= 0.0f);
      PE::entry("Transition", [&] {
        if(ImGui::Checkbox("##UseCustomTransition", &useCustom))
        {
          path.transitionTime = useCustom ? static_cast<float>(cameraM.getAnimationDuration()) : -1.0f;
          changed             = true;
        }
        nvgui::tooltip("Override global transition time for this path");
        if(useCustom)
        {
          ImGui::SameLine();
          ImGui::SetNextItemWidth(-1);
          if(ImGui::SliderFloat("##PathTransition", &path.transitionTime, 0.0f, 10.0f, "%.2fs", ImGuiSliderFlags_AlwaysClamp))
          {
            changed = true;
          }
          nvgui::tooltip("Transition duration per segment (seconds)");
        }
        else
        {
          ImGui::SameLine();
          ImGui::TextDisabled("(global: %.2fs)", static_cast<float>(cameraM.getAnimationDuration()));
        }
        return false;
      });

      // Fixed FPS (smooth mode only)
      ImGui::BeginDisabled(!path.smooth);
      bool useFixedFps = (path.targetFps > 0.0f);
      PE::entry("Target FPS", [&] {
        if(ImGui::Checkbox("##UseFixedFps", &useFixedFps))
        {
          path.targetFps = useFixedFps ? 60.0f : 0.0f;
          changed        = true;
        }
        nvgui::tooltip("Fixed timestep for deterministic video generation (smooth mode only)");
        if(useFixedFps)
        {
          int fps = static_cast<int>(std::clamp(path.targetFps, 1.0f, 240.0f));
          ImGui::SameLine();
          ImGui::SetNextItemWidth(-1);
          if(ImGui::SliderInt("##TargetFps", &fps, 1, 240, "%d fps", ImGuiSliderFlags_AlwaysClamp))
          {
            path.targetFps = static_cast<float>(fps);
            changed        = true;
          }
          nvgui::tooltip("Each frame advances camera by 1/FPS seconds, regardless of render speed");
        }
        else
        {
          ImGui::SameLine();
          ImGui::TextDisabled("(real-time)");
        }
        return false;
      });
      ImGui::EndDisabled();

      PE::end();
    }
  }

  // --- Waypoint table ---
  if(!wasDeleted)
  {
    int deleteRow = -1;

    if(!path.waypoints.empty()
       && ImGui::BeginTable("##PathTable", 3, ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_NoHostExtendX))
    {
      ImGui::TableSetupColumn("##Idx", ImGuiTableColumnFlags_WidthFixed, 20.0f);
      ImGui::TableSetupColumn("##Preset", ImGuiTableColumnFlags_WidthStretch);
      ImGui::TableSetupColumn("##Del", ImGuiTableColumnFlags_WidthFixed, 0.0f);

      for(int row = 0; row < static_cast<int>(path.waypoints.size()); row++)
      {
        ImGui::PushID(row);
        auto& wp = path.waypoints[row];

        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        bool isCurrent = isPlaying && (row == m_pathSegmentFrom || row == m_pathSegmentTo);
        if(isCurrent)
          ImGui::TextColored(app_ui::uiColor(s_nvidiaGreen.x, s_nvidiaGreen.y, s_nvidiaGreen.z, 1.0f), "%d", row + 1);
        else
          ImGui::Text("%d", row + 1);

        ImGui::TableNextColumn();
        if(presetCount <= 1)
        {
          ImGui::TextDisabled("No presets");
        }
        else
        {
          float windowVisibleX2 = ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x;
          for(int p = 1; p < presetCount; p++)
          {
            ImGui::PushID(p);
            std::string label = fmt::format("#{}", p);

            bool isSelected = (wp.presetIndex == p);
            if(isSelected)
              ImGui::PushStyleColor(ImGuiCol_Button, app_ui::uiColor(s_nvidiaGreen.x, s_nvidiaGreen.y, s_nvidiaGreen.z, 0.7f));

            if(ImGui::SmallButton(label.c_str()))
            {
              wp.presetIndex = p;
              changed        = true;
            }

            if(isSelected)
              ImGui::PopStyleColor();

            const auto& cam = presetCameras[p];
            std::string tip = fmt::format("Camera #{}\n({:.1f}, {:.1f}, {:.1f})", p, cam.eye.x, cam.eye.y, cam.eye.z);
            nvgui::tooltip(tip.c_str());

            if(p + 1 < presetCount)
            {
              float       lastX2    = ImGui::GetItemRectMax().x;
              std::string nextLabel = fmt::format("#{}", p + 1);
              float       nextX2    = lastX2 + s_buttonSpacing + ImGui::CalcTextSize(nextLabel.c_str()).x
                                      + ImGui::GetStyle().FramePadding.x * 2.f;
              if(nextX2 < windowVisibleX2)
                ImGui::SameLine(0, s_buttonSpacing);
            }

            ImGui::PopID();
          }
        }

        ImGui::TableNextColumn();
        if(ImGui::SmallButton(ICON_MS_CLOSE))
          deleteRow = row;
        nvgui::tooltip("Remove waypoint");

        ImGui::PopID();
      }

      ImGui::EndTable();
    }
    else if(path.waypoints.empty())
    {
      ImGui::TextDisabled(" - No waypoints");
    }

    if(deleteRow >= 0)
    {
      path.waypoints.erase(path.waypoints.begin() + deleteRow);
      if(isPlaying)
      {
        if(m_pathCurrentWaypoint > deleteRow)
          m_pathCurrentWaypoint = std::max(0, m_pathCurrentWaypoint - 1);
        m_pathSegmentFrom = -1;  // the next waypoint or frame sets the highlight again
        m_pathSegmentTo   = -1;
      }
      changed = true;
    }

    // Add waypoint
    ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyle().Colors[ImGuiCol_ChildBg]);
    if(ImGui::Button(ICON_MS_ADD))
    {
      path.waypoints.push_back({});
      changed = true;
    }
    nvgui::tooltip("Add waypoint");
    ImGui::PopStyleColor();
  }

  ImGui::TreePop();
  ImGui::PopID();
  return changed;
}

// Top-level camera paths section: lists all paths with add/delete
bool CameraPathPlugin::onUIRender(nvutils::CameraManipulator& cameraM)
{
  bool changed = false;

  if(!ImGui::TreeNodeEx("Camera paths", ImGuiTreeNodeFlags_None))
    return changed;

  // Draw each path
  int deletedPath = -1;
  for(int i = 0; i < static_cast<int>(m_paths.size()); i++)
  {
    bool deleted = false;
    changed |= cameraPathUI(i, cameraM, deleted);
    if(deleted)
    {
      deletedPath = i;
    }
  }

  // Deferred path deletion
  if(deletedPath >= 0)
  {
    m_paths.erase(m_paths.begin() + deletedPath);
    if(m_playingPathIndex == deletedPath)
    {
      m_pathPlaying = false;
    }
    else if(m_playingPathIndex > deletedPath)
    {
      m_playingPathIndex--;
    }
    changed = true;
  }

  // Add path button
  ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyle().Colors[ImGuiCol_ChildBg]);
  if(ImGui::Button(ICON_MS_ADD " Add path"))
  {
    m_paths.push_back({});
    changed = true;
  }
  nvgui::tooltip("Add a new camera path");
  ImGui::PopStyleColor();

  if(m_paths.empty())
  {
    ImGui::TextDisabled(" - No paths");
  }

  ImGui::TreePop();
  return changed;
}

void CameraPathPlugin::onPresetRemove(size_t removedIndex)
{
  // Invalidate or adjust waypoint preset indices across all paths. Compared as
  // int so an unassigned waypoint (-1) is left alone instead of being promoted
  // to SIZE_MAX and decremented.
  const int removedInt = static_cast<int>(removedIndex);
  for(auto& path : m_paths)
  {
    for(auto& wp : path.waypoints)
    {
      if(wp.presetIndex == removedInt)
        wp.presetIndex = -1;
      else if(wp.presetIndex > removedInt)
        wp.presetIndex--;
    }
  }
}

std::string CameraPathPlugin::onSerialize()
{
  using json = nlohmann::json;

  // Save camera paths
  json pp = json::array();
  for(auto& path : m_paths)
  {
    json pj               = json::object();
    pj["name"]            = path.name;
    pj["transition_time"] = path.transitionTime;
    pj["target_fps"]      = path.targetFps;
    pj["loop"]            = path.loop;
    pj["smooth"]          = path.smooth;
    json wps              = json::array();
    for(auto& wp : path.waypoints)
    {
      json wj      = json::object();
      wj["preset"] = wp.presetIndex;
      wps.push_back(wj);
    }
    pj["waypoints"] = wps;
    pp.push_back(pj);
  }

  return pp.dump();
}

void CameraPathPlugin::onDeserialize(const std::string& serialized)
{
  using json = nlohmann::json;

  m_paths.clear();
  m_pathPlaying         = false;
  m_playingPathIndex    = -1;
  m_pathCurrentWaypoint = 0;
  m_pathSegmentFrom     = -1;
  m_pathSegmentTo       = -1;

  // The string comes from the camera file (<exe>.json), which the user can edit
  // by hand: a malformed entry drops the saved paths instead of aborting startup.
  try
  {
    const json pathsJson = json::parse(serialized);
    if(!pathsJson.is_array())
      return;

    for(auto& pj : pathsJson)
    {
      if(!pj.is_object())
        throw std::runtime_error("each camera path must be an object");
      CameraPath path;
      getJsonValue(pj, "loop", path.loop);
      getJsonValue(pj, "smooth", path.smooth);
      getJsonValue(pj, "name", path.name);
      double transitionTime = path.transitionTime;
      double targetFps      = path.targetFps;
      getJsonValue(pj, "transition_time", transitionTime);
      getJsonValue(pj, "target_fps", targetFps);
      const double maxFloat = std::numeric_limits<float>::max();
      if(!std::isfinite(transitionTime) || transitionTime < -maxFloat || transitionTime > maxFloat
         || !std::isfinite(targetFps) || targetFps > maxFloat)
        throw std::runtime_error("camera path timing must fit finite floats");
      if(targetFps < 0.0)
      {
        LOGW("Camera path '%s': negative target_fps read as 0 (real-time playback)\n", path.name.c_str());
        targetFps = 0.0;
      }
      else if(targetFps > 0.0 && (targetFps < 1.0 || targetFps > 240.0))
      {
        // The panel's Target FPS range.
        LOGW("Camera path '%s': target_fps %g clamped to 1..240\n", path.name.c_str(), targetFps);
        targetFps = std::clamp(targetFps, 1.0, 240.0);
      }
      path.transitionTime = float(transitionTime);
      path.targetFps      = float(targetFps);

      const auto waypoints = pj.find("waypoints");
      if(waypoints != pj.end())
      {
        if(!waypoints->is_array())
          throw std::runtime_error("camera path waypoints must be an array");
        for(auto& wj : *waypoints)
        {
          if(!wj.is_object())
            throw std::runtime_error("each camera path waypoint must be an object");
          PathWaypoint wp;
          const auto   preset = wj.find("preset");
          if(preset != wj.end())
          {
            if(!preset->is_number_integer() || preset->get<double>() < -1.0
               || preset->get<double>() > double(std::numeric_limits<int>::max()))
              throw std::runtime_error("camera preset index must be an integer in [-1, INT_MAX]");
            wp.presetIndex = preset->get<int>();
          }
          path.waypoints.push_back(std::move(wp));
        }
      }
      m_paths.push_back(std::move(path));
    }
  }
  catch(const std::exception& e)
  {
    LOGW("Ignoring saved camera paths: %s\n", e.what());
    m_paths.clear();
  }
}
