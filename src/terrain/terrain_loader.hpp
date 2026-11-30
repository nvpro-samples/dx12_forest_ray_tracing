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

// Public facade for the two heavy terrain loaders. The implementations live
// in terrain_loader_laz.cpp (LAZ point cloud -> heightmap) and
// terrain_loader_maps.cpp (image-based heightmap + classification). Both
// return true on success and populate `terrain.samples`, `terrain.size` and
// `terrain.maxHeight`.
//
// The inline helpers below are the grid primitives shared by the two loaders
// and the runtime map builder (terrain_dx12_maps.cpp): per-row parallel
// dispatch, the 5x5 median, the 8-neighbor slope and the rock/vegetation
// buffer pass. Their output is cached under TERRAIN_ASSET_CACHE_VERSION, so a
// change to their arithmetic requires a version bump.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include "terrain_generator.hpp"
#include "nvutils/parallel_work.hpp"
#include "worker_threads.hpp"

namespace terraingen {

// Diagonal-step distance multiplier on a square heightmap grid: a diagonal
// neighbor is sqrt(2) cells away on the horizontal plane. Shared by the
// 8-neighbor slope and Chamfer-distance passes of both loaders.
// Deliberately 1.414 rather than std::numbers::sqrt2_v<float>: changing the
// value changes every generated terrain, which requires a
// TERRAIN_ASSET_CACHE_VERSION bump.
inline constexpr float kDiagonalCellFactor = 1.414f;

// Empirical slope ceiling, the tangent of 60 degrees (= sqrt(3)). Both loaders
// reclassify a cell whose 8-neighbor max slope exceeds it to eRock, and the
// LAZ loader also uses it as the cap of its gradient clamp pass. std::tan is
// not constexpr, hence the literal.
inline constexpr float kRockSlopeTangent = 1.7320508f;

// Vegetation predicate shared by the rock/vegetation buffer passes of both
// loaders (addRockToVegetationBuffer, enforceWaterAndBufferRules).
inline bool isVegetationType(TerrainType type)
{
  return type == eLowVegetation || type == eMediumVegetation || type == eHighVegetation;
}

// Runs fn(y) for every row in [0, rowCount) on the nvutils pool, one row per task. Rows write only
// their own row or distinct scratch, so the result is schedule-independent. Pooled (not par_unseq)
// because bodies allocate and use atomics; the pool drops task exceptions, so the first is rethrown here.
template <class Fn>
inline void forEachRowParallel(uint32_t rowCount, uint32_t numThreads, Fn&& fn)
{
  scene::WorkerExceptions errors;
  nvutils::parallel_batches_pooled<1>(
      rowCount,
      [&](uint64_t y, uint32_t) {
        if(!errors.failed())
          errors.run([&] { fn(uint32_t(y)); });
      },
      numThreads);
  errors.rethrowFirst();
}

// Copies a full-grid scratch height array back into terrain.samples. The
// per-row passes write their result to scratch first so neighbor reads keep
// seeing the pre-pass heights.
inline void commitHeights(Terrain& terrain, const std::vector<float>& heights)
{
  TerrainSample* samples = terrain.samples.data();
  for(size_t i = 0; i < heights.size(); ++i)
    samples[i].height = heights[i];
}

// 5x5 median of `src` into `dst` (both width*height floats). Boundary pixels
// clamp-extend (no toroidal wrap). Per-row parallel.
inline void medianFilter5x5(uint32_t width, uint32_t height, const float* src, float* dst, uint32_t numThreads)
{
  forEachRowParallel(height, numThreads, [&](uint32_t y) {
    float neighborhood[25];
    for(uint32_t x = 0; x < width; ++x)
    {
      int32_t count = 0;
      for(int32_t dy = -2; dy <= 2; ++dy)
      {
        for(int32_t dx = -2; dx <= 2; ++dx)
        {
          int32_t nx            = static_cast<int32_t>(x) + dx;
          int32_t ny            = static_cast<int32_t>(y) + dy;
          nx                    = std::max(0, std::min(static_cast<int32_t>(width) - 1, nx));
          ny                    = std::max(0, std::min(static_cast<int32_t>(height) - 1, ny));
          neighborhood[count++] = src[nx + ny * width];
        }
      }

      const int32_t medianIndex = count / 2;
      std::nth_element(neighborhood, neighborhood + medianIndex, neighborhood + count);
      dst[x + y * width] = neighborhood[medianIndex];
    }
  });
}

// Steepest slope (rise over run) from cell (x, y) to any of its 8 neighbors.
// Heights are normalized, so `heightScale` (= terrain.maxHeight) converts them
// to meters; `cellSize` is the horizontal cell size in meters and diagonal
// neighbors are kDiagonalCellFactor cells away.
inline float maxNeighborSlope(const Terrain& terrain, uint32_t x, uint32_t y, float cellSize, float heightScale)
{
  const uint32_t width         = terrain.samples.sizeX;
  const uint32_t height        = terrain.samples.sizeY;
  const float    currentHeight = terrain.samples.get(x, y).height * heightScale;
  float          maxSlope      = 0.0f;

  for(int32_t dy = -1; dy <= 1; ++dy)
  {
    for(int32_t dx = -1; dx <= 1; ++dx)
    {
      if(dx == 0 && dy == 0)
        continue;

      int32_t nx = static_cast<int32_t>(x) + dx;
      int32_t ny = static_cast<int32_t>(y) + dy;
      if(nx < 0 || nx >= static_cast<int32_t>(width) || ny < 0 || ny >= static_cast<int32_t>(height))
        continue;

      float neighborHeight = terrain.samples.get(static_cast<uint32_t>(nx), static_cast<uint32_t>(ny)).height * heightScale;
      float heightDiff     = std::abs(currentHeight - neighborHeight);
      float horizontalDist = (dx != 0 && dy != 0) ? cellSize * kDiagonalCellFactor : cellSize;
      maxSlope             = std::max(maxSlope, heightDiff / horizontalDist);
    }
  }
  return maxSlope;
}

// One-cell bare-ground margin between rock and vegetation: any rock-or-
// vegetation cell with BOTH a rock and a vegetation 8-neighbor becomes
// eGroundWithoutVegetation, so trees do not spawn directly against cliffs.
// Reads the pre-pass types through a scratch copy so the result is a single
// dilation step, not a cascade.
inline void addRockToVegetationBuffer(Terrain& terrain)
{
  const uint32_t width  = terrain.samples.sizeX;
  const uint32_t height = terrain.samples.sizeY;

  std::vector<uint8_t> nextTypes(size_t(width) * height);
  for(uint32_t y = 0; y < height; ++y)
  {
    for(uint32_t x = 0; x < width; ++x)
    {
      TerrainType curType = terrain.samples.get(x, y).terrainType;
      bool        hasRock = false;
      bool        hasVeg  = false;

      for(int32_t dy = -1; dy <= 1; ++dy)
      {
        for(int32_t dx = -1; dx <= 1; ++dx)
        {
          if(dx == 0 && dy == 0)
            continue;
          int32_t nx = static_cast<int32_t>(x) + dx;
          int32_t ny = static_cast<int32_t>(y) + dy;
          if(nx < 0 || ny < 0 || nx >= static_cast<int32_t>(width) || ny >= static_cast<int32_t>(height))
            continue;
          TerrainType nType = terrain.samples.get(static_cast<uint32_t>(nx), static_cast<uint32_t>(ny)).terrainType;
          hasRock           = hasRock || nType == eRock;
          hasVeg            = hasVeg || isVegetationType(nType);
        }
      }

      if((curType == eRock || isVegetationType(curType)) && hasRock && hasVeg)
        nextTypes[x + y * width] = static_cast<uint8_t>(eGroundWithoutVegetation);
      else
        nextTypes[x + y * width] = static_cast<uint8_t>(curType);
    }
  }

  TerrainSample* samples = terrain.samples.data();
  for(size_t i = 0; i < nextTypes.size(); ++i)
    samples[i].terrainType = static_cast<TerrainType>(nextTypes[i]);
}

// An 8- or 16-bit image decoded by stb_image with a fixed channel count. The
// payload is channel-interleaved; exactly one of data8 / data16 is filled.
struct ImageData
{
  uint32_t              width    = 0;
  uint32_t              height   = 0;
  uint32_t              channels = 0;
  bool                  is16     = false;
  std::vector<uint8_t>  data8;
  std::vector<uint16_t> data16;

  // Sample `idx` (a linear index into the interleaved payload) as [0,1].
  float channelAsFloat(size_t idx) const
  {
    if(is16)
    {
      constexpr float invMax = 1.0f / 65535.0f;
      return static_cast<float>(data16[idx]) * invMax;
    }
    constexpr float invMax = 1.0f / 255.0f;
    return static_cast<float>(data8[idx]) * invMax;
  }
};

// Decodes `path` with `channels` components per pixel. A 16-bit file is kept
// at 16 bits when `allow16Bit` is set, otherwise stb_image converts it to
// 8 bits. Returns false on a decode failure without logging; the caller
// reports it (stbi_failure_reason() is still valid). Defined in
// terrain_loader_maps.cpp.
bool loadImage(const std::string& path, uint32_t channels, bool allow16Bit, ImageData& out);

// Loads every .laz file directly inside `folderPath` (subfolders are not
// searched), projects the points onto a
// regular grid sized from info.targetSizeOverride / targetSampleDensity, then
// runs a multi-stage clean-up pass (spike removal, gap fill, water level,
// smoothing) before returning. Coordinate-system assumptions are documented
// at the top of terrain_loader_laz.cpp. unreadTiles counts the tiles that
// could not be read; the terrain then lacks their points.
bool loadLazTerrain(const TerrainCreateInfo& info, const std::string& folderPath, Terrain& terrain, uint32_t& unreadTiles);

// Loads info.mapSpec.heightMap (and the optional albedo / attribute /
// vegetation density maps) and turns them into a Terrain. Coordinate-system
// assumptions and the classification heuristics are documented at the top of
// terrain_loader_maps.cpp.
bool loadMapTerrain(const TerrainCreateInfo& info, Terrain& terrain);
}  // namespace terraingen
