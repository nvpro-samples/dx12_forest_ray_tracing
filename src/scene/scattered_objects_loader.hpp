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

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "shaders/terrain/terrain_type_defs.h"

// Material variant a model is restricted to, within its terrain type(s).
// `eAny` is the folder-scan default and the manifest's "default" list: it
// applies to every variant that has no dedicated list, which is what lets a
// folder-authored scene ignore variants entirely.
enum class ScatterVariant : uint32_t
{
  eAny = 0,
  eWet,
  eDamaged,
  eDirty,
};

// The named (non-default) variants with their manifest spelling, in the order
// TerrainDx12::TerrainVariantIndices lists them (wet, damaged, dirty).  Serves
// both the manifest parser (name -> enum) and ScatteredObjectsDx12 (enum ->
// material-variant slot, log name), so the two cannot disagree.
struct ScatterVariantName
{
  const char*    name;
  ScatterVariant variant;
};
inline constexpr ScatterVariantName kScatterNamedVariants[] = {
    {"wet", ScatterVariant::eWet},
    {"damaged", ScatterVariant::eDamaged},
    {"dirty", ScatterVariant::eDirty},
};
inline constexpr uint32_t kScatterNamedVariantCount =
    uint32_t(sizeof(kScatterNamedVariants) / sizeof(kScatterNamedVariants[0]));

struct ScatteredModelInfo
{
  std::filesystem::path path;
  uint32_t              terrainTypeMask;  // bitmask: bit N set = valid for TerrainType N.  ~0u = any.
  ScatterVariant        variant   = ScatterVariant::eAny;
  bool                  isFoliage = false;
  // Lodged in cliff faces instead of resting on walkable ground; see
  // SCATTERED_MODEL_FLAG_CLIFF.  Manifest key "cliff".
  bool isCliff = false;
  // Uniform size multiplier, manifest key "scale".  Deduplication is by PATH,
  // so a model used at two different scales resolves to the larger of them --
  // give a differently-scaled variant its own file if that matters.
  float modelScale = 1.0f;
  // Selection weight, normalized to sum 1 within its folder collection
  // (scatter_probabilities.json) or its manifest (type, variant) list.
  float probability = 1.0f;
};

// Filesystem scanner that drives `ScatteredObjectsDx12` initialization.
// Discovers GLTF/GLB files under a root folder, tagging each model with
// the terrain types it should be scattered on.  Subfolders whose names
// match a terrain type (rock, ground, highVegetation, …), at any depth,
// restrict their contents to that type; everything else is tagged for all types.
// Nonsemantic directories remain owned by their nearest semantic ancestor, so
// one `scatter_probabilities.json` lists direct and recursively nested models.
// Folders named for a terrain type or `foliage` start a new semantic owner.
// Directory names containing "ignore" prune their entire subtree. Invoked once
// on scene load.
// If `scatter_manifest.json` exists at the root, it takes precedence over the
// folder layout: it maps terrain type -> variant -> weighted model list, so one
// asset can serve many terrain types without being physically duplicated.
// Models not mentioned by the manifest still come from the folder scan, so
// dropping a new file into `rock/` keeps working without editing JSON.
class ScatteredObjectsLoader
{
public:
  bool loadFromFolder(const std::filesystem::path& rootFolder);
  void clear() { m_models.clear(); }

  static constexpr const char* kManifestFileName = "scatter_manifest.json";

  const std::vector<ScatteredModelInfo>& getModels() const { return m_models; }

  // Per-terrain-type density multiplier: a manifest `densityMultiplier`, else
  // scatter_probabilities.json (deepest folder wins).  Default is 1.0 (no change).
  const float* getDensityMultipliers() const { return m_densityMultiplier; }

private:
  // Fills in the `foliage` flag a manifest entry forgot, from its siblings in
  // the same folder. Walk-mode collision reads this flag, so a missed entry
  // would become an invisible wall; see the implementation.
  void propagateFoliageWithinFolders();

  std::vector<ScatteredModelInfo> m_models;
  float                           m_densityMultiplier[TERRAIN_TYPE_COUNT] = {};
};
