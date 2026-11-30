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

#pragma once

#include <nvutils/camera_manipulator.hpp>

#include <memory>
#include <string>
#include <vector>

// nvutils::CameraPlugin that plays ordered sequences of camera presets, either
// stepped (the manipulator's own transition per waypoint) or as a continuous
// Catmull-Rom spline. Paths persist through the manipulator's plugin
// serialization alongside the presets they reference.
struct CameraPathPlugin : public nvutils::CameraPlugin
{
  const char* getName() override { return "CameraPath"; }
  void        onUpdateAnim(nvutils::CameraManipulator& cameraManip) override;
  void        onUserInterrupt() override { m_pathPlaying = false; }
  bool        onUIRender(nvutils::CameraManipulator& cameraManip) override;
  void        onPresetRemove(size_t removedIndex) override;
  std::string onSerialize() override;
  void        onDeserialize(const std::string& serialized) override;

  bool isPlaying() const { return m_pathPlaying; }

  struct PathWaypoint
  {
    int presetIndex{-1};  // which preset this uses (-1 = unassigned)
  };

  struct CameraPath
  {
    std::vector<PathWaypoint> waypoints;
    std::string               name;
    float                     transitionTime{-1.f};  // per-path override; <0 means use global
    float                     targetFps{0.f};        // fixed-timestep FPS (smooth only); 0 = real-time
    bool                      loop{false};
    bool                      smooth{false};
  };

private:
  // Camera paths
  std::vector<CameraPath> m_paths;

  // Playback state (only one path plays at a time)
  int    m_playingPathIndex{-1};
  int    m_pathCurrentWaypoint{0};
  // Waypoint table rows of the segment being traveled (-1 = none).
  int    m_pathSegmentFrom{-1};
  int    m_pathSegmentTo{-1};
  bool   m_pathPlaying{false};
  double m_pathStartTime{0};
  int    m_pathFrameCount{0};  // frame counter for fixed-FPS smooth playback
  // Global animation duration while a per-path transition time is applied; <0 when none is.
  double m_savedAnimationDuration{-1.0};

  void updatePathStepped(nvutils::CameraManipulator& cameraManip, const CameraPath& path);
  void updatePathSmooth(nvutils::CameraManipulator& cameraManip, const CameraPath& path);
  bool cameraPathUI(const int pathIndex, const nvutils::CameraManipulator& cameraM, bool& wasDeleted);
};

extern std::shared_ptr<CameraPathPlugin> g_cameraPathPlugin;
