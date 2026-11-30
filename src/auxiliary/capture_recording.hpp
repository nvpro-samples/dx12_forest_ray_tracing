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

// Camera-path recording for benchmarks and reproducible captures.
//
// `CameraRecording` snapshots the global `g_cameraManip` once per render
// frame (`recordFrame`) and, separately, a per-frame stats map built from
// the nvutils profiler timeline and the forest readback counters
// (`recordStats`). The on-disk format is a minimal binary blob: a
// `Header { version }` followed by an array of 128-byte `Frame` records
// (little-endian; field layout and the 4 padding bytes after projectionType:
// see capture_recording.cpp), so external tools can produce recordings
// without linking the renderer. `load()` rejects a version mismatch at runtime instead of
// producing garbage camera paths. Stats frames are not serialized; the
// playback stats writer (Renderer::runPlaybackBookkeeping) turns them into stats.csv.

#include <map>
#include <memory>
#include <cstdio>
#include <string>
#include <vector>

#include "nvutils/camera_manipulator.hpp"

class Renderer;


struct CameraRecording
{
  // Bumped whenever the on-disk Frame layout changes; load() rejects mismatches.
  struct Header
  {
    static const uint32_t format_version = 3;
    uint32_t              version        = format_version;
  };

  struct StatsEntry
  {
    std::string unit;
    double      value;
  };

  struct StatsFrame
  {
    std::map<std::string, StatsEntry> statMap;
  };

  struct Frame
  {
    nvutils::CameraManipulator::Camera camera;
    double                             time;  // animation clock, milliseconds
  };

  std::vector<StatsFrame> m_statsFrames;
  std::vector<Frame>      m_frames;
  size_t                  m_currentFrame = 0;

  ~CameraRecording();

  // Returns false and leaves the recording empty if the file is missing,
  // empty, truncated, has nonfinite values, invalid clipping planes, a fov
  // outside the camera limits, a zero up vector or the eye on ctr, or uses a
  // different format version. Callers must not enter playback unless this returned true.
  bool load(const std::string& filename);  // `filename` is UTF-8

  bool beginRecording(const std::string& filename);  // `filename` is UTF-8

  void endRecording();

  void recordFrame(double time);

  bool playNextFrame();

  void recordStats();

  Renderer* m_renderer = nullptr;

  FILE*       m_recordingOut = nullptr;
  std::string m_recordingFilename;
  bool        m_recordingWriteFailed = false;
  uint64_t    m_recordedFrames       = 0;  // frames written to the streaming recording
};
