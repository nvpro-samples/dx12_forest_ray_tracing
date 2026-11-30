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

#pragma once

// In-process A/B benchmark (--bench spec.json). The scene loads once; then, for
// each round, every view is rendered under every setting variant, and the GPU
// timers of each measured frame are written to a per-frame CSV plus a summary.
// A variant is a partial config tree applied on top of the startup snapshot, so
// any runtime config key can be compared. Spec format: docs/REFERENCE.md.

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <tinygltf/json.hpp>

#include "capture_recording.hpp"

class ForestElement;

class BenchMode
{
public:
  // Parses the spec and loads its recordings; logs and returns null when the
  // spec is unusable. A non-empty `outputOverride` replaces the spec's output.
  static std::unique_ptr<BenchMode> load(const std::filesystem::path& specPath, const std::filesystem::path& outputOverride);

  // Advances the benchmark by one frame. Call from onUIRender, before the
  // panels, once the scene is loaded and the startup snapshot exists.
  void tick(ForestElement& element);

  double fixedDeltaTimeMs() const { return 1000.0 / m_fps; }

private:
  struct View
  {
    std::string                         name;
    std::vector<CameraRecording::Frame> frames;
    // Fixed camera views are expanded into `frames` once the scene's camera exists.
    bool           fixedCamera = false;
    nlohmann::json cameraSpec;
    double         timeMs = 1000.0;
  };
  struct Variant
  {
    std::string    name;
    nlohmann::json overrides;  // common settings merged with the variant's own
    nlohmann::json tree;       // startup snapshot merged with `overrides`
  };
  struct Cell
  {
    uint32_t round   = 0;
    uint32_t view    = 0;
    uint32_t variant = 0;
  };
  struct Row
  {
    uint32_t            cell  = 0;
    uint32_t            frame = 0;
    std::vector<double> values;  // by column; NaN when the timer did not report
  };
  struct Column
  {
    std::string name;
    bool        isCount = false;
  };

  enum class Phase
  {
    eStart,
    eWarmup,
    eMeasure,
    eDone,
  };

  bool     start(ForestElement& element);
  void     beginCell(ForestElement& element);
  void     recordRow(ForestElement& element, uint32_t frame);
  void     finish(ForestElement& element);
  uint32_t columnIndex(const std::string& name, bool isCount);
  bool     writeFrames(const std::filesystem::path& path) const;
  bool     writeSummary(const std::filesystem::path& csvPath, const std::filesystem::path& textPath) const;

  std::filesystem::path m_specPath;
  std::filesystem::path m_outputPath;
  std::vector<View>     m_views;
  std::vector<Variant>  m_variants;
  std::vector<Cell>     m_cells;
  uint32_t              m_warmupFrames = 60;
  uint32_t              m_frames       = 120;
  uint32_t              m_rounds       = 3;
  double                m_fps          = 60.0;

  Phase    m_phase        = Phase::eStart;
  uint32_t m_cell         = 0;
  uint32_t m_frameInPhase = 0;

  std::vector<Column>             m_columns;
  std::map<std::string, uint32_t> m_columnByName;
  std::vector<Row>                m_rows;
  std::vector<std::string>        m_contention;

  std::chrono::steady_clock::time_point m_startTime;
};
