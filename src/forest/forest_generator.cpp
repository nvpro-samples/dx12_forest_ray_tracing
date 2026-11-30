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

// forest_generator.cpp --- CPU-side forest assembly orchestrator.
//
// createForest is the single entry point: it loads plant assets (SpeedTree XML
// via forest_loader.cpp), feeds them into the in-repo LOD baker (src/forest/plant_lod/)
// to produce per-plant LOD geometry / skeletons / OMM proxies, and finally scatters
// instances over the terrain.  The output Forest is what ForestDx12::init then turns
// into GPU resources.
//
// createForest runs four steps (the LOD bake phases are documented at
// createInstancesLods in plant_lod_bake.cpp):
//   1. loadOrBuildForestAssets             : asset cache hit, or loadPlants (SpeedTree XML) +
//                                            plant_lod::computeBoneAnimationParams + plant_lod::bakePlantLods
//                                            (LOD skeletons, geometries, OMM proxies) + cache save.
//   2. computeForestSizeAndGroupResolution : forest extent and plant-group grid.
//   3. scatterPlantsOnTerrain              : layout cache hit, or importance-sampled scatter +
//                                            sortPlantsByGroup + cache save.
//   4. bakeGroupOmms                       : every run; plant_lod::createGroupOmmGeometry merges the
//                                            per-plant AABB proxies of a group (no OMM data is baked, so the
//                                            OMM data cache does not depend on the layout).
// A warm start therefore skips the loader, the LOD bake and the scatter.
// The plant_lod API boundary is described in forest_generator.hpp.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numeric>
#include <thread>
#include <vector>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include "forest_generator.hpp"
#include "forest_loader.hpp"
#include "loading_screen.hpp"  // cold-cache notice on the splash
#include "forest_lod_config.h"
#include "worker_threads.hpp"
#include "shaders/forest/forest_shaderio.h"
#include "stb_image.h"
#include "nvutils/timers.hpp"
#include "nvutils/logger.hpp"

namespace forestgen {

// Plants the standing-water test rejected, counted across the whole scatter
// for the scatter log.
static std::atomic<uint64_t> g_waterRejectedPlants{0};

namespace {

bool isFiniteFloat(float value)
{
  return std::isfinite(value);
}

bool isFiniteVec3(const glm::vec3& value)
{
  return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

bool isFiniteQuat(const glm::quat& value)
{
  return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z) && std::isfinite(value.w);
}

bool isFiniteMat3(const glm::mat3& value)
{
  for(int32_t c = 0; c < 3; ++c)
  {
    if(!isFiniteVec3(value[c]))
      return false;
  }
  return true;
}

bool isValidScatterTransform(const glm::vec3& position, const glm::quat& rotation, float scaleFactor)
{
  if(!isFiniteVec3(position) || !isFiniteQuat(rotation) || !isFiniteFloat(scaleFactor))
    return false;
  if(scaleFactor <= 1.0e-4f)
    return false;

  const glm::mat3 rot = glm::mat3_cast(rotation);
  if(!isFiniteMat3(rot))
    return false;

  const glm::vec3 xAxis = rot[0] * scaleFactor;
  const glm::vec3 yAxis = rot[1] * scaleFactor;
  const glm::vec3 zAxis = rot[2] * scaleFactor;
  const float     det   = glm::dot(xAxis, glm::cross(yAxis, zAxis));
  if(!std::isfinite(det) || std::abs(det) < 1.0e-8f)
    return false;

  return true;
}

// ---- Vegetation density maps used for importance-sampled scatter --------
//
// Per-vegetation-level density maps modulate the per-cell weight when
// building the importance-sampling CDFs in scatterPlantsOnTerrain.  Loaded
// once per forest layout generation; sampled with nearest-cell lookup.
struct VegDensityMap
{
  std::vector<float> data;
  uint32_t           width  = 0;
  uint32_t           height = 0;
  bool               loaded = false;
  // The file exists but could not be read (locked, partly read): the layout is
  // not cached, like a forest with an unreadable plant file.
  bool unreadable = false;
};

void loadVegetationDensityMap(const std::string& path, VegDensityMap& out, const char* label)
{
  if(path.empty())
    return;
  if(!std::filesystem::exists(path))
  {
    LOGW("Vegetation density map not found (%s): %s\n", label, path.c_str());
    return;
  }
  // Read first, then decode: an open or read failure is not a property of the
  // file, a decode failure is.
  std::error_code   sizeError;
  const uintmax_t   fileSize = std::filesystem::file_size(path, sizeError);
  std::ifstream     file(std::filesystem::path(path), std::ios::binary);
  std::vector<char> bytes;
  if(file)
    bytes.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
  if(!file.is_open() || sizeError || bytes.size() != fileSize || bytes.empty())
  {
    LOGE("Vegetation density map (%s) cannot be read: %s\n", label, path.c_str());
    out.unreadable = true;
    return;
  }
  int32_t  w = 0, h = 0, channels = 0;
  stbi_uc* raw = stbi_load_from_memory(reinterpret_cast<const stbi_uc*>(bytes.data()), int(bytes.size()), &w, &h, &channels, 1);
  if(!raw)
  {
    LOGE("Failed to load vegetation density map (%s): %s\n", label, stbi_failure_reason());
    return;
  }
  out.width  = uint32_t(w);
  out.height = uint32_t(h);
  out.data.resize(out.width * out.height);
  constexpr float inv = 1.0f / 255.0f;
  for(uint32_t i = 0; i < out.width * out.height; ++i)
    out.data[i] = float(raw[i]) * inv;
  stbi_image_free(raw);
  out.loaded = true;
  LOGI("Loaded vegetation density map (%s): %s (%ux%u)\n", label, path.c_str(), out.width, out.height);
}

float sampleVegDensity(const VegDensityMap& map, float u, float v)
{
  if(!map.loaded)
    return 1.0f;  // default: full density when map not provided
  u          = std::clamp(u, 0.0f, 1.0f);
  v          = std::clamp(v, 0.0f, 1.0f);
  uint32_t x = std::min(uint32_t(u * float(map.width)), map.width - 1);
  uint32_t y = std::min(uint32_t(v * float(map.height)), map.height - 1);
  return map.data[x + y * map.width];
}

float getPlantTypeDensity(PlantType type, const VegDensityMap& low, const VegDensityMap& med, const VegDensityMap& high, float u, float v)
{
  float sampledHigh = sampleVegDensity(high, u, v);
  float sampledMed  = sampleVegDensity(med, u, v);
  float sampledLow  = sampleVegDensity(low, u, v);

  switch(type)
  {
    case eLarge:
      return sampledHigh;
    case eMedium:
      return std::max(sampledHigh, sampledMed);
    case eSmall:
    case eGroundCover:
      return std::max({sampledHigh, sampledMed, sampledLow});
  }
  return 1.0f;
}

bool isLargeOrMedium(PlantType type)
{
  return type == eLarge || type == eMedium;
}

float allowedOverlapRatio(PlantType a, PlantType b)
{
  if(a == eLarge && b == eLarge)
    return 0.12f;
  if((a == eLarge && b == eMedium) || (a == eMedium && b == eLarge))
    return 0.18f;
  return 0.25f;
}

void computePlantAabbXZ(const Plant& plant, const glm::mat4& world, glm::vec2& outMin, glm::vec2& outMax)
{
  glm::vec3 localCenter = 0.5f * (plant.aabbMin + plant.aabbMax);
  glm::vec3 localHalf   = 0.5f * (plant.aabbMax - plant.aabbMin);

  glm::mat3 world3 = glm::mat3(world);
  glm::mat3 absWorld3;
  absWorld3[0] = glm::abs(world3[0]);
  absWorld3[1] = glm::abs(world3[1]);
  absWorld3[2] = glm::abs(world3[2]);

  glm::vec3 worldCenter = glm::vec3(world * glm::vec4(localCenter, 1.f));
  glm::vec3 worldHalf   = absWorld3 * localHalf;

  outMin = glm::vec2(worldCenter.x - worldHalf.x, worldCenter.z - worldHalf.z);
  outMax = glm::vec2(worldCenter.x + worldHalf.x, worldCenter.z + worldHalf.z);
}

// ---- Spatial grid for fast overlap queries (large/medium trees only) ----
// Stores precomputed world-space AABBs so overlap checks are float comparisons.
// Cell size is based on the smallest plant extent for fine granularity; the
// dynamic query radius covers the full extent of the largest plants.
struct OverlapGridEntry
{
  glm::vec2 aabbMin;
  glm::vec2 aabbMax;
  float     area;
  PlantType type;
};

struct OverlapGrid
{
  float                                      cellSize = 1.0f;
  int32_t                                    gridW = 0, gridH = 0;
  float                                      originX = 0.f, originZ = 0.f;
  int32_t                                    queryRadius = 1;
  std::vector<std::vector<OverlapGridEntry>> cells;

  void init(float terrainW, float terrainH, float minExtent, float maxExtent)
  {
    cellSize    = std::max(minExtent * 2.0f, 1.0f);
    gridW       = int32_t(ceilf(terrainW / cellSize)) + 2;
    gridH       = int32_t(ceilf(terrainH / cellSize)) + 2;
    originX     = -terrainW * 0.5f - cellSize;
    originZ     = -terrainH * 0.5f - cellSize;
    queryRadius = std::max(1, int32_t(ceilf(maxExtent / cellSize)));
    cells.resize(gridW * gridH);
  }

  int32_t cellIndex(float wx, float wz) const
  {
    int32_t cx = std::clamp(int32_t((wx - originX) / cellSize), 0, gridW - 1);
    int32_t cz = std::clamp(int32_t((wz - originZ) / cellSize), 0, gridH - 1);
    return cx + cz * gridW;
  }

  void insert(const OverlapGridEntry& entry, float wx, float wz) { cells[cellIndex(wx, wz)].push_back(entry); }
};

// Per-candidate AABB overlap test, opt-in via DXFOREST_ENABLE_OVERLAP_LIMIT
// (e.g. /D DXFOREST_ENABLE_OVERLAP_LIMIT on the compiler command line).  The
// grid query scales poorly on dense forests, so by default plants may overlap
// freely and this returns false (no rejection) at zero runtime cost.  When
// enabled, it performs the grid lookup + AABB-vs-AABB area-ratio test against
// `allowedOverlapRatio(candidateType, existing.type)`.
bool exceedsOverlapLimit(const OverlapGrid& overlapGrid, PlantType candidateType, const Plant& candidatePlant, const glm::mat4& candidateWorld)
{
#ifndef DXFOREST_ENABLE_OVERLAP_LIMIT
  (void)overlapGrid;
  (void)candidateType;
  (void)candidatePlant;
  (void)candidateWorld;
  return false;
#else
  if(!isLargeOrMedium(candidateType))
    return false;

  glm::vec2 candMin;
  glm::vec2 candMax;
  computePlantAabbXZ(candidatePlant, candidateWorld, candMin, candMax);

  glm::vec2 candSize = candMax - candMin;
  float     candArea = glm::max(0.f, candSize.x) * glm::max(0.f, candSize.y);
  if(candArea <= 1.0e-4f)
    return false;

  float   cx = (candMin.x + candMax.x) * 0.5f;
  float   cz = (candMin.y + candMax.y) * 0.5f;
  int32_t gi = int32_t((cx - overlapGrid.originX) / overlapGrid.cellSize);
  int32_t gj = int32_t((cz - overlapGrid.originZ) / overlapGrid.cellSize);
  int32_t qr = overlapGrid.queryRadius;

  for(int32_t dj = -qr; dj <= qr; dj++)
  {
    for(int32_t di = -qr; di <= qr; di++)
    {
      int32_t ni = gi + di, nj = gj + dj;
      if(ni < 0 || nj < 0 || ni >= overlapGrid.gridW || nj >= overlapGrid.gridH)
        continue;
      for(const OverlapGridEntry& existing : overlapGrid.cells[ni + nj * overlapGrid.gridW])
      {
        float minArea = glm::min(candArea, existing.area);
        if(minArea <= 1.0e-4f)
          continue;

        glm::vec2 overlap = glm::min(candMax, existing.aabbMax) - glm::max(candMin, existing.aabbMin);
        overlap           = glm::max(overlap, glm::vec2(0.f));
        float overlapArea = overlap.x * overlap.y;
        float ratio       = overlapArea / minArea;
        if(ratio > allowedOverlapRatio(candidateType, existing.type))
          return true;
      }
    }
  }
  return false;
#endif
}

// ---- Step 1: load asset cache, or run loader + LOD bake ----------------
//
// On asset-cache hit the only fix-up is restoring this run's createInfo (the
// terrain pointer is not serialized).  Otherwise we run the SpeedTree loader,
// compute per-bone animation amplitudes, bake the PLANT_LODS skeletons / LOD
// geometries / OMM proxies, and save the asset cache. Returns false, with the
// forest left empty except for createInfo, when the loaded assets exceed what
// the GPU plant record can address.
bool loadOrBuildForestAssets(const ForestCreateInfo& info, Forest* forest, nvutils::PerformanceTimer& sw)
{
  // The cache key fingerprints the categorization file, so it must exist first.
  ensurePlantCategorizationFile(info.plantFilenames);

  if(info.enableCaching && loadForestAssetCache(info, forest))
  {
    // The cached createInfo is the one the bake ran with; everything in the
    // cache key matches, but knobs outside it (terrainLodTextureResolution,
    // the terrain pointer) must come from this run.
    forest->createInfo = info;

    // The OMM bake inputs live in a side-car (see ForestBakeInputs): they are
    // most of the bake output but are only read when the runtime opacity
    // micromap bake actually runs, which it does not when the OMM data cache is
    // present.  Pull them in only for the case that needs them; without them
    // the bake cannot run, so the assets are rebuilt.
    if(hasForestOmmDataCache(info) || loadForestAssetBakeInputs(info, forest))
      return true;
    LOGW("Rebuilding the forest assets because the OMM bake inputs are unavailable.\n");
  }

  // Cache miss: everything below is the bake the cache exists to skip, and it
  // dominates the startup time. Tell the splash so the user knows why.
  if(info.enableCaching)
  {
    LoadingScreen::instance().noteCacheRebuild();
    // A failed or partial cache load leaves the forest half-filled.
    *forest            = Forest{};
    forest->createInfo = info;
  }

  forest->maxHeight = info.maxHeight;

  forest->cacheable = loadPlants(*forest);

  // forest_shaderio::Plant keeps the unique-plant index in 8 bits; reject before the LOD bake.
  constexpr size_t kMaxGpuUniquePlants = forest_shaderio::MAX_UNIQUE_PLANTS;
  if(forest->uniquePlants.size() > kMaxGpuUniquePlants)
  {
    LOGE("%zu unique plants exceed the %zu the GPU plant record can address\n", forest->uniquePlants.size(), kMaxGpuUniquePlants);
    // The renderer still reads the terrain and group grid from createInfo.
    *forest            = Forest{};
    forest->createInfo = info;
    return false;
  }

  // Mirror the shader-side constants into a plant_lod::BakerConfig so the baker
  // itself stays free of shader-side includes (it lives in src/forest/plant_lod/
  // and must remain decoupled from the GPU IO headers).
  plant_lod::BakerConfig bakerConfig;
  bakerConfig.animationProperties.resize(ePlantTypeCount);
  for(uint32_t t = 0; t < ePlantTypeCount; ++t)
  {
    const forest_shaderio::AnimationProperties src    = forest_shaderio::getAnimationProperties(t);
    bakerConfig.animationProperties[t].leafRigidity   = src.leafRigidity;
    bakerConfig.animationProperties[t].branchRigidity = src.branchRigidity;
  }
  bakerConfig.defaultWindInfluence = forest_shaderio::getDefaultWindInfluence();
  bakerConfig.ommSparseBlockSize   = sizeof(scene_shaderio::OmmSparseBlock);
  bakerConfig.ommMetadataSize      = sizeof(scene_shaderio::OmmMetadata);

  // computeBoneAnimationParams is a pure function: build an Input view, take the
  // returned per-plant amplitudes, and splice them back onto plant.skeletons[0].bones
  // ourselves.  Keeping the splice on the consumer side means the baker never has
  // to know about the Forest hierarchy --- it only sees a flat plants vector.
  {
    plant_lod::ComputeBoneAnimationParamsInput boneIn{};
    boneIn.plants                         = forest->uniquePlants;
    boneIn.animationPropertiesByPlantType = bakerConfig.animationProperties;

    plant_lod::ComputeBoneAnimationParamsOutput boneOut = plant_lod::computeBoneAnimationParams(boneIn);
    for(size_t ti = 0; ti < forest->uniquePlants.size(); ++ti)
    {
      Plant&                                        plant = forest->uniquePlants[ti];
      const std::vector<plant_lod::BoneAmplitudes>& amps  = boneOut.perPlantBoneAmplitudes[ti];
      const size_t                                  n     = std::min(amps.size(), plant.skeletons[0].bones.size());
      for(size_t bi = 0; bi < n; ++bi)
      {
        Bone& bone               = plant.skeletons[0].bones[bi];
        bone.leanAngleAmplitude  = amps[bi].leanAngleAmplitude;
        bone.swayAngleAmplitudeA = amps[bi].swayAngleAmplitudeA;
        bone.swayAngleAmplitudeB = amps[bi].swayAngleAmplitudeB;
      }
    }
  }

  {
    nvutils::ScopedTimer timer("Building LODs");

    // bakePlantLods is the heavy lift: per family of plants it produces PLANT_LODS
    // skeletons + LOD geometries + simplified OMM proxies (plant_lod_bake.cpp),
    // written straight into `forest` through targetForest.
    plant_lod::BakePlantLodsInput bakeIn{};
    bakeIn.config                          = bakerConfig;
    bakeIn.targetForest                    = forest;
    const plant_lod::BakePlantLodsOutput bakeOut = plant_lod::bakePlantLods(bakeIn);
    const auto                           toMiB   = [](size_t bytes) { return double(bytes) / (1024.0 * 1024.0); };
    LOGI("Plant LOD memory estimate: %.1f MB geometry, %.1f MB CLAS, %.1f MB OMM, %.1f MB instances\n",
         toMiB(bakeOut.memoryEstimate.lodAssetBytes), toMiB(bakeOut.memoryEstimate.lodClasBytes),
         toMiB(bakeOut.memoryEstimate.ommBytes), toMiB(bakeOut.memoryEstimate.instanceBytes));
  }

  LOGI("Plant asset creation: %.1f ms\n", float(sw.getMilliseconds()));
  sw.reset();

  if(info.enableCaching)
  {
    if(forest->cacheable)
      saveForestAssetCache(forest);
    else
      LOGW("Forest caches not written: a plant file could not be read (see above); the next start loads it again\n");
  }
  return true;
}

// ---- Step 2: derive forest extent + group resolution ------------------
void computeForestSizeAndGroupResolution(const ForestCreateInfo& info, Forest* forest)
{
  if(info.terrain)
  {
    forest->size = info.terrain->size;
  }
  else
  {
    forest->size = info.overrideTerrainSize;
    assert(forest->size.x > 0.f && forest->size.y > 0.f);
  }

  // One layer is reserved for medium/large plants. Keep at least one separate
  // layer for small plants even for tiny procedural test terrains.
  // max(1, ...): log2f of a zero size (no terrain, no override) has no integer value.
  forest->groupSizeLayerCount = std::max(2, int32_t(ceilf(log2f(std::max(1.0f, glm::length(forest->size))))));
}

// ---- Step 3 helpers ---------------------------------------------------
//
// Pre-scatter setup: target plant counts per type from terrain area + density,
// vegetation density maps, importance-sampling CDFs, and the group-AABB grid.

void computeTargetPlantCounts(const ForestCreateInfo& info, std::array<uint32_t, ePlantTypeCount>& targetPlantCountPerType, uint32_t& totalPlantCount)
{
  std::array<float, terraingen::eTerrainTypeCount> terrainTypeArea = {};

  float terrainTexelSize =
      float(info.terrain->size.x * info.terrain->size.y) / float(info.terrain->samples.sizeX * info.terrain->samples.sizeY);
  for(uint32_t y = 0; y < info.terrain->samples.sizeY; y++)
  {
    for(uint32_t x = 0; x < info.terrain->samples.sizeX; x++)
    {
      terrainTypeArea[info.terrain->samples.get(x, y).terrainType] += terrainTexelSize;
    }
  }

  for(uint32_t plantType = 0; plantType < forestgen::ePlantTypeCount; plantType++)
  {
    float plantTypeArea = 0.f;
    for(uint32_t terrainType = 0; terrainType < static_cast<uint32_t>(terraingen::eTerrainTypeCount); terrainType++)
    {
      if(canGrow(static_cast<forestgen::PlantType>(plantType), static_cast<terraingen::TerrainType>(terrainType)))
      {
        plantTypeArea += terrainTypeArea[terrainType];
      }
    }

    // Clamped to the largest float below 2^32 so the conversion is defined; the total is checked below.
    constexpr float kMaxPlantsPerType = 4294967040.f;
    const float     plantTypeDensity  = info.maxPlantsPerHectare[plantType] / 10000.f;
    const float     targetCount       = plantTypeDensity * plantTypeArea;
    if(targetCount > kMaxPlantsPerType)
      LOGW("Plant type %u: %.0f plants requested, capped at %.0f\n", plantType, targetCount, kMaxPlantsPerType);
    targetPlantCountPerType[plantType] = uint32_t(std::min(targetCount, kMaxPlantsPerType));
    if(targetPlantCountPerType[plantType] == 0 && info.maxPlantsPerHectare[plantType] != 0)
    {
      targetPlantCountPerType[plantType] = 1;
    }
  }

  uint64_t total = 0;
  for(uint32_t c : targetPlantCountPerType)
  {
    total += c;
  }
  // Plant indices are 32-bit: an oversized request scales every type down to fit.
  if(total > UINT32_MAX - ePlantTypeCount)
  {
    LOGW("%llu plants requested, scaled down to fit 32-bit plant indices\n", static_cast<unsigned long long>(total));
    const double scale = double(UINT32_MAX - ePlantTypeCount) / double(total);
    total              = 0;
    for(uint32_t& c : targetPlantCountPerType)
    {
      c = (c == 0) ? 0u : std::max(1u, uint32_t(double(c) * scale));
      total += c;
    }
  }
  totalPlantCount = uint32_t(total);
}

void loadVegetationDensityMaps(const ForestCreateInfo& info,
                               VegDensityMap&          vegDensityLow,
                               VegDensityMap&          vegDensityMed,
                               VegDensityMap&          vegDensityHigh,
                               bool&                   hasVegDensityMaps)
{
  hasVegDensityMaps = false;
  if(!(info.terrain && info.terrain->createInfo.useMapSpec && info.terrain->createInfo.mapSpec.hasSeparateVegetationDensityMaps()))
  {
    return;
  }

  const auto& mapSpec = info.terrain->createInfo.mapSpec;
  loadVegetationDensityMap(mapSpec.lowVegetationDensityMap, vegDensityLow, "low");
  loadVegetationDensityMap(mapSpec.mediumVegetationDensityMap, vegDensityMed, "medium");
  loadVegetationDensityMap(mapSpec.highVegetationDensityMap, vegDensityHigh, "high");

  hasVegDensityMaps = vegDensityLow.loaded || vegDensityMed.loaded || vegDensityHigh.loaded;
  if(hasVegDensityMaps)
    LOGI("Using separate vegetation density maps for forest scattering\n");
}

// For each plant type, compute a weight per coarse cell based on what fraction
// of sub-samples pass canGrow(), modulated by the density map value, and build
// a prefix-sum CDF so positions can be drawn proportional to those weights in
// O(log N).
void buildPlantTypeImportanceCdfs(const ForestCreateInfo&                          info,
                                  glm::uvec2                                       densityResolution,
                                  bool                                             hasVegDensityMaps,
                                  const VegDensityMap&                             vegDensityLow,
                                  const VegDensityMap&                             vegDensityMed,
                                  const VegDensityMap&                             vegDensityHigh,
                                  std::array<std::vector<float>, ePlantTypeCount>& plantCdf)
{
  const uint32_t coarseCellCount = densityResolution.x * densityResolution.y;
  const uint32_t subSamples      = 4;  // sub-samples per axis within each coarse cell
  for(uint32_t t = 0; t < ePlantTypeCount; t++)
  {
    plantCdf[t].resize(coarseCellCount);
    float runningSum = 0.0f;
    for(uint32_t cj = 0; cj < densityResolution.y; cj++)
    {
      for(uint32_t ci = 0; ci < densityResolution.x; ci++)
      {
        float cellWeight = 0.0f;
        for(uint32_t sy = 0; sy < subSamples; sy++)
        {
          for(uint32_t sx = 0; sx < subSamples; sx++)
          {
            float u = (float(ci) + (float(sx) + 0.5f) / float(subSamples)) / float(densityResolution.x);
            float v = (float(cj) + (float(sy) + 0.5f) / float(subSamples)) / float(densityResolution.y);

            float terrainX = u * float(info.terrain->samples.sizeX);
            float terrainY = v * float(info.terrain->samples.sizeY);

            terraingen::TerrainSample s = info.terrain->get(terrainX, terrainY);

            if(canGrow(PlantType(t), s.terrainType))
            {
              float w = 1.0f;
              if(hasVegDensityMaps)
              {
                w = getPlantTypeDensity(PlantType(t), vegDensityLow, vegDensityMed, vegDensityHigh, u, v);
              }
              cellWeight += w;
            }
          }
        }
        cellWeight /= float(subSamples * subSamples);
        runningSum += cellWeight;
        plantCdf[t][ci + cj * densityResolution.x] = runningSum;
      }
    }
  }
  LOGI("Built importance-sampling CDFs for plant placement (coarse grid %ux%u)\n", densityResolution.x,
       densityResolution.y);
}

// Returns false when the grid needs more groups than PlantInstance::groupId can
// address (kUngroupedPlantGroup is the reserved sentinel above the last id);
// forest_2 also packs the group index into the low 16 bits of a group op.
bool initializeGroupAabbs(const Forest* forest, glm::uvec2 groupGridResolution, std::vector<Group>& groups)
{
  const uint64_t groupCount = uint64_t(groupGridResolution.x) * groupGridResolution.y * forest->groupSizeLayerCount;
  if(groupCount > kUngroupedPlantGroup)
  {
    LOGE(
        "Forest needs %llu plant groups (%ux%u grid, %u size bins) but the 16-bit group id addresses at most %u; "
        "use a smaller terrain.\n",
        static_cast<unsigned long long>(groupCount), groupGridResolution.x, groupGridResolution.y,
        forest->groupSizeLayerCount, uint32_t(kUngroupedPlantGroup));
    return false;
  }
  groups.resize(size_t(groupCount));

  for(int32_t i = 0; i < int32_t(groups.size()); ++i)
  {
    const int32_t gridIdxX = (i / forest->groupSizeLayerCount) % groupGridResolution.x;
    const int32_t gridIdxY = (i / forest->groupSizeLayerCount) / groupGridResolution.x;

    const float x0 = (float(gridIdxX) / float(groupGridResolution.x) - 0.5f) * float(forest->size.x);
    const float z0 = (float(gridIdxY) / float(groupGridResolution.y) - 0.5f) * float(forest->size.y);

    const float x1 = (float(gridIdxX + 1) / float(groupGridResolution.x) - 0.5f) * float(forest->size.x);
    const float z1 = (float(gridIdxY + 1) / float(groupGridResolution.y) - 0.5f) * float(forest->size.y);

    groups[i].aabbMin.x = x0;
    groups[i].aabbMin.y = -kUnboundedGroupHalfHeight;
    groups[i].aabbMin.z = z0;

    groups[i].aabbMax.x = x1;
    groups[i].aabbMax.y = +kUnboundedGroupHalfHeight;
    groups[i].aabbMax.z = z1;
  }
  return true;
}

// ---- Step 3 helpers: scatter loop building blocks ----------------------

// Log-scale range of small-plant group transition distances, used to bin
// small plants into group size layers.
struct GroupSizeBinRange
{
  float minTransitionDistance = 0.f;
  float maxTransitionDistance = 0.f;
  float logMin                = 0.f;
  float inverseLogRange       = 0.f;
};

float getBaseGroupTransitionDistance(const Plant& plant)
{
  const glm::vec3 transformedExtent = plant.transform * glm::vec4(plant.aabbMax - plant.aabbMin, 0.f);
  const float     extentScale       = glm::length(transformedExtent);

  // Stamping distance is derived from transformed plant height and is the
  // relevant layer metric in Stamp/BakeAndStamp modes. Bake-only mode stores
  // infinity there, so retain the final individual-LOD transition as fallback.
  const float stampDistance = plant.stampStartDistance * extentScale;
  if(std::isfinite(stampDistance))
    return stampDistance;

  return plant.lods[PLANT_LODS - 1].endDistance * extentScale;
}

GroupSizeBinRange computeGroupSizeBinRange(const std::vector<Plant>& uniquePlants, std::vector<float>& baseTransitionDistances)
{
  GroupSizeBinRange range{};
  range.minTransitionDistance = FLT_MAX;
  baseTransitionDistances.resize(uniquePlants.size());

  for(size_t plantIndex = 0; plantIndex < uniquePlants.size(); ++plantIndex)
  {
    const Plant& plant                  = uniquePlants[plantIndex];
    baseTransitionDistances[plantIndex] = getBaseGroupTransitionDistance(plant);

    if(plant.type >= eMedium)
      continue;

    const float baseDistance = baseTransitionDistances[plantIndex];
    if(!std::isfinite(baseDistance) || baseDistance <= 0.f)
      continue;

    range.minTransitionDistance = std::min(range.minTransitionDistance, baseDistance * PLANT_INSTANCE_SCALE_MIN);
    range.maxTransitionDistance = std::max(range.maxTransitionDistance, baseDistance * PLANT_INSTANCE_SCALE_MAX);
  }

  if(range.minTransitionDistance == FLT_MAX)
  {
    range.minTransitionDistance = 1.f;
    range.maxTransitionDistance = 1.f;
    return range;
  }

  range.logMin         = std::log(range.minTransitionDistance);
  const float logRange = std::log(range.maxTransitionDistance) - range.logMin;
  if(logRange > 1.0e-6f)
    range.inverseLogRange = 1.f / logRange;

  return range;
}

uint32_t getSmallPlantGroupSizeBin(float transitionDistance, const GroupSizeBinRange& range, uint32_t smallBinCount)
{
  if(smallBinCount <= 1u || range.inverseLogRange == 0.f || !std::isfinite(transitionDistance) || transitionDistance <= 0.f)
    return 0u;

  const float normalized = glm::clamp((std::log(transitionDistance) - range.logMin) * range.inverseLogRange, 0.f, 1.f);
  return std::min(uint32_t(normalized * float(smallBinCount)), smallBinCount - 1u);
}

// Per-instance scatter RNG, seeded from (randomSeed, instanceIndex) so every
// placement attempt is independent and the ground cover and small plants (most
// of a forest's instances) can be placed in parallel.  The layout stays fully determined by
// ForestCreateInfo::randomSeed.
struct ScatterRng
{
  uint64_t state;

  ScatterRng(uint32_t seed, uint32_t instanceIndex)
  {
    // splitmix64 finalizer over the (seed, index) pair, so neighboring indices
    // do not start from correlated states.
    uint64_t z = (uint64_t(seed) << 32) ^ (uint64_t(instanceIndex) * 0x9E3779B97F4A7C15ull);
    z += 0x9E3779B97F4A7C15ull;
    z     = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z     = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    state = z ^ (z >> 31);
    if(state == 0)
      state = 0x9E3779B97F4A7C15ull;  // xorshift64* is degenerate at zero
  }

  uint32_t nextUint()
  {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return uint32_t((state * 0x2545F4914F6CDD1Dull) >> 32);
  }

  // Uniform in [0, 1) with 24-bit resolution.
  float nextFloat() { return float(nextUint() >> 8) * (1.0f / 16777216.0f); }
};

// Splits [0, itemCount) into contiguous ranges and runs them across worker
// threads.  Ranges rather than individual items because the scatter body is a
// few hundred nanoseconds and per-item atomics would dominate. The first
// exception a range throws is rethrown after every worker has joined.
template <typename Function>
static void parallelForRange(size_t itemCount, size_t requestedThreads, Function&& function)
{
  const size_t threadCount = std::max<size_t>(1, std::min(itemCount, requestedThreads));
  if(threadCount == 1)
  {
    if(itemCount > 0)
      function(size_t(0), itemCount);
    return;
  }

  // More chunks than threads so a range that hits mostly-rejecting terrain does
  // not stall the whole pass.
  const size_t        chunkCount = threadCount * 8;
  const size_t        chunkSize  = (itemCount + chunkCount - 1) / chunkCount;
  std::atomic<size_t>     nextChunk{0};
  scene::WorkerExceptions errors;

  auto processChunks = [&]() {
    errors.run([&]() {
      while(!errors.failed())
      {
        const size_t chunkIndex = nextChunk.fetch_add(1, std::memory_order_relaxed);
        const size_t begin      = chunkIndex * chunkSize;
        if(begin >= itemCount)
          break;
        function(begin, std::min(itemCount, begin + chunkSize));
      }
    });
  };

  std::vector<std::thread> workers;
  workers.reserve(threadCount - 1);
  {
    scene::JoinThreadsOnExit joinGuard(workers);
    for(size_t t = 1; t < threadCount; ++t)
      workers.emplace_back(processChunks);
    processChunks();
  }
  errors.rethrowFirst();
}

// Mostly-immutable values plus the mutable overlap grid that every
// per-iteration helper of the scatter loop needs.  Lifetime is bounded by
// scatterPlantsOnTerrain, whose locals (plantCdf, info, forest) it references.
struct ScatterContext
{
  Forest&                                                forest;
  const ForestCreateInfo&                                info;
  glm::uvec2                                             densityResolution;
  uint32_t                                               coarseCellCount;
  const std::array<std::vector<float>, ePlantTypeCount>& plantCdf;
  glm::uvec2                                             groupGridResolution;
  OverlapGrid                                            overlapGrid;
  std::array<std::vector<uint32_t>, ePlantTypeCount>     uniquePlantsPerType;
  std::array<uint32_t, ePlantTypeCount>                  startIndexPerType;
  GroupSizeBinRange                                      groupSizeBinRange;
  std::vector<float>                                     baseGroupTransitionDistances;
  std::vector<uint64_t>                                  groupSizeBinCounts;
};

// One CDF/random sample of a placement position in world space, plus the
// matching terrain probe (height + classified type).  Filled by sampleCdfPosition.
struct PlacementPositionSample
{
  glm::vec3                 position{};
  terraingen::TerrainSample terrainSample{};
  float                     terrainX = 0.f;
  float                     terrainY = 0.f;
};

// Result of one successful tryPlaceOneInstance call: the chosen unique plant
// (or ~0u if no plant of this type exists) and the world transform to apply.
struct PlacementCandidate
{
  uint32_t  uniquePlantIndex = ~0u;
  glm::mat4 transform        = glm::mat4(1.f);
};

void logScatterTargets(const std::array<uint32_t, ePlantTypeCount>& targets, uint32_t total)
{
  LOGI("Trying to scatter %u plants:\n", total);
  LOGI("\tLarge plants: %u\n", targets[eLarge]);
  LOGI("\tMedium plants: %u\n", targets[eMedium]);
  LOGI("\tSmall plants: %u\n", targets[eSmall]);
  LOGI("\tGround cover: %u\n", targets[eGroundCover]);
}

void logScatterStats(const Forest&                                forest,
                     const std::array<uint32_t, ePlantTypeCount>& planted,
                     const std::array<uint32_t, ePlantTypeCount>& targets,
                     double                                       elapsedMs)
{
  LOGI("Planted %zu plants in %f ms:\n", forest.plants.size(), float(elapsedMs));
  LOGI("\tLarge plants: %u / %u\n", planted[eLarge], targets[eLarge]);
  LOGI("\tMedium plants: %u / %u\n", planted[eMedium], targets[eMedium]);
  LOGI("\tSmall plants: %u / %u\n", planted[eSmall], targets[eSmall]);
  LOGI("\tGround cover: %u / %u\n", planted[eGroundCover], targets[eGroundCover]);
}

void logScatterProgress(uint32_t i, uint32_t totalPlantCount, const Forest& forest, PlantType plantType)
{
  if(i == 0 || (i % 1000000) != 0)
    return;
  LOGI("Scattering progress: %uK / %uK (planted %u, type: %s)\n", i / 1000, totalPlantCount / 1000,
       uint32_t(forest.plants.size()), toString(plantType));
}

// Loads the (optional) low/med/high vegetation density maps and builds the
// per-plant-type importance-sampling CDFs.  The CDFs fold in the density
// values, so the maps are not read after this call.
void buildScatterDistributions(const ForestCreateInfo&                          info,
                               glm::uvec2                                       densityResolution,
                               VegDensityMap&                                   vegLow,
                               VegDensityMap&                                   vegMed,
                               VegDensityMap&                                   vegHigh,
                               std::array<std::vector<float>, ePlantTypeCount>& plantCdf)
{
  bool hasVegDensityMaps = false;
  loadVegetationDensityMaps(info, vegLow, vegMed, vegHigh, hasVegDensityMaps);
  buildPlantTypeImportanceCdfs(info, densityResolution, hasVegDensityMaps, vegLow, vegMed, vegHigh, plantCdf);
}

#ifdef DXFOREST_ENABLE_OVERLAP_LIMIT
// World-space XZ extent across all unique large/medium plants, accounting
// for each plant's own transform (which may include scale).  Used to size
// the overlap grid.  outMin defaults to 1.0f if no large/medium plants exist.
void computeUniquePlantExtentRangeXZ(const std::vector<Plant>& uniquePlants, float& outMin, float& outMax)
{
  outMin = FLT_MAX;
  outMax = 1.0f;
  for(const Plant& plant : uniquePlants)
  {
    if(!isLargeOrMedium(plant.type))
      continue;
    glm::vec2 plantMin, plantMax;
    computePlantAabbXZ(plant, plant.transform, plantMin, plantMax);
    const float extentX = plantMax.x - plantMin.x;
    const float extentZ = plantMax.y - plantMin.y;
    const float extent  = std::max(extentX, extentZ);
    outMin              = std::min(outMin, extent);
    outMax              = std::max(outMax, extent);
  }
  if(outMin == FLT_MAX)
    outMin = 1.0f;
}

void initializeScatterOverlapGrid(const Forest& forest, OverlapGrid& outGrid)
{
  float minPlantExtent = FLT_MAX;
  float maxPlantExtent = 1.0f;
  computeUniquePlantExtentRangeXZ(forest.uniquePlants, minPlantExtent, maxPlantExtent);
  outGrid.init(forest.size.x, forest.size.y, minPlantExtent, maxPlantExtent);
  LOGI("Overlap grid: cell size %.2f m, %dx%d cells (%d total), query radius %d, plant extents [%.2f, %.2f] m\n",
       outGrid.cellSize, outGrid.gridW, outGrid.gridH, outGrid.gridW * outGrid.gridH, outGrid.queryRadius,
       minPlantExtent, maxPlantExtent);
}
#endif

void bucketUniquePlantsByType(const std::vector<Plant>& uniquePlants, std::array<std::vector<uint32_t>, ePlantTypeCount>& out)
{
  for(size_t i = 0; i < uniquePlants.size(); ++i)
    out[uniquePlants[i].type].push_back(uint32_t(i));
}

void computePlantTypeStartIndices(const std::array<uint32_t, ePlantTypeCount>& counts, std::array<uint32_t, ePlantTypeCount>& out)
{
  out[0] = 0;
  for(size_t i = 1; i < ePlantTypeCount; ++i)
    out[i] = out[i - 1] + counts[i - 1];
}

// Maps a global iteration index `i` to the matching PlantType bucket using
// the prefix-sum start indices.  The default (last bucket) handles the
// implicit `i >= startIndexPerType[ePlantTypeCount-1]` case.
PlantType pickPlantTypeForIteration(uint32_t i, const std::array<uint32_t, ePlantTypeCount>& starts)
{
  PlantType plantType = PlantType(ePlantTypeCount - 1);
  for(size_t typeIndex = 0; typeIndex < ePlantTypeCount - 1; ++typeIndex)
  {
    if(i < starts[typeIndex + 1])
    {
      plantType = PlantType(typeIndex);
      break;
    }
  }
  return plantType;
}

// CDF importance-sampling of one candidate position.  Returns false when the
// fine-cell terrain type or the standing-water depth rejects the candidate
// (the caller retries); the no-terrain / zero-CDF branch always succeeds.
bool sampleCdfPosition(const ForestCreateInfo&   info,
                       const Forest&             forest,
                       PlantType                 plantType,
                       const std::vector<float>& cdf,
                       glm::uvec2                densityResolution,
                       uint32_t                  coarseCellCount,
                       float                     totalCdfWeight,
                       ScatterRng&               rng,
                       PlacementPositionSample&  out)
{
  if(info.terrain && totalCdfWeight > 0.0f)
  {
    const float r       = rng.nextFloat() * totalCdfWeight;
    auto        it      = std::lower_bound(cdf.begin(), cdf.end(), r);
    uint32_t    cellIdx = uint32_t(it - cdf.begin());
    cellIdx             = std::min(cellIdx, coarseCellCount - 1);

    const uint32_t ci = cellIdx % densityResolution.x;
    const uint32_t cj = cellIdx / densityResolution.x;

    const float u = (float(ci) + rng.nextFloat()) / float(densityResolution.x);
    const float v = (float(cj) + rng.nextFloat()) / float(densityResolution.y);

    out.terrainX      = glm::clamp(u * float(info.terrain->samples.sizeX), 0.f, float(info.terrain->samples.sizeX - 1));
    out.terrainY      = glm::clamp(v * float(info.terrain->samples.sizeY), 0.f, float(info.terrain->samples.sizeY - 1));
    out.terrainSample = info.terrain->get(out.terrainX, out.terrainY);

    // Coarse CDF cells span vegetation boundaries; verify against the fine cell.
    if(!canGrow(plantType, out.terrainSample.terrainType))
      return false;

    // Standing water.  The terrain type says nothing about this -- ponds are a
    // shading-time field over ordinary vegetated ground, not a terrain type --
    // so without this test the forest grows straight through every pool.
    // Rejecting here rather than relocating keeps placement deterministic: the
    // RNG is seeded per instance index, so a rejected plant simply does not
    // appear and no other plant moves.
    if(info.terrain->water.valid() && info.terrain->water.depthAtUv(u, v) > maxStandingWaterDepth(plantType))
    {
      g_waterRejectedPlants.fetch_add(1, std::memory_order_relaxed);
      return false;
    }

    out.position = glm::vec3(forest.size.x * (u - 0.5f), 0.f, forest.size.y * (v - 0.5f));
    return true;
  }

  const float u                 = rng.nextFloat();
  const float v                 = rng.nextFloat();
  out.position                  = glm::vec3(forest.size.x * (u - 0.5f), 0.f, forest.size.y * (v - 0.5f));
  out.terrainSample.terrainType = terraingen::TerrainType::eHighVegetation;
  out.terrainSample.height      = 0.0f;
  return true;
}

// Random yaw + (ground-cover only) tilt aligned with terrain slope using a
// finite-difference height probe at +epsilon along X / Z.
glm::quat sampleRotationForPlant(const ForestCreateInfo&          info,
                                 PlantType                        plantType,
                                 const terraingen::TerrainSample& sample,
                                 float                            terrainX,
                                 float                            terrainY,
                                 ScatterRng&                      rng)
{
  glm::quat rotation = glm::angleAxis(glm::two_pi<float>() * rng.nextFloat(), glm::vec3(0, 1, 0));

  if(plantType == eGroundCover && info.terrain)
  {
    const float epsilon  = 0.5f;
    const float h_center = sample.height;
    const float h_x      = info.terrain->get(terrainX + epsilon, terrainY).height;
    const float h_z      = info.terrain->get(terrainX, terrainY + epsilon).height;

    const float dx_height = (h_x - h_center) * info.terrain->maxHeight;
    const float dz_height = (h_z - h_center) * info.terrain->maxHeight;
    const float dx_world  = epsilon * info.terrain->size.x / info.terrain->samples.sizeX;
    const float dz_world  = epsilon * info.terrain->size.y / info.terrain->samples.sizeY;

    const float     slopeX           = atan2(dx_height, dx_world);
    const float     slopeZ           = atan2(dz_height, dz_world);
    const glm::quat terrainRotationX = glm::angleAxis(-slopeZ, glm::vec3(1, 0, 0));
    const glm::quat terrainRotationZ = glm::angleAxis(slopeX, glm::vec3(0, 0, 1));
    rotation                         = terrainRotationZ * terrainRotationX * rotation;
  }
  return rotation;
}

// Computes the world-space Y for a plant placed on the terrain.  Returns false
// (and does not write outY) when terrain is missing or any input is non-finite,
// signaling that the caller should skip this attempt.
bool computeTerrainYForPlant(const ForestCreateInfo&          info,
                             const Plant&                     uniquePlant,
                             float                            scaleFactor,
                             const terraingen::TerrainSample& sample,
                             float&                           outY)
{
  if(!info.terrain)
    return false;
  if(!isFiniteFloat(sample.height) || !isFiniteFloat(info.terrain->maxHeight))
    return false;
  const float h = sample.height * info.terrain->maxHeight;
  if(!isFiniteFloat(h))
    return false;

  outY = getPlantGroundAnchorY(uniquePlant, scaleFactor, h);
  return true;
}

// Up to 20 tries to sample a position + rotation + scale for one plant
// instance; returns true with `out` populated on success.  randomPlantIndex is
// fixed by the caller per-iteration (not per-attempt) so all attempts within
// one iteration target the same unique plant slot in `uniquePlantsPerType`.
bool tryPlaceOneInstance(const ScatterContext& ctx,
                         PlantType             plantType,
                         float                 totalCdfWeight,
                         uint32_t              randomPlantIndex,
                         ScatterRng&           rng,
                         PlacementCandidate&   out)
{
  const uint32_t maxAttempts = 20u;
  for(uint32_t attempt = 0; attempt < maxAttempts; ++attempt)
  {
    PlacementPositionSample posSample;
    if(!sampleCdfPosition(ctx.info, ctx.forest, plantType, ctx.plantCdf[plantType], ctx.densityResolution,
                          ctx.coarseCellCount, totalCdfWeight, rng, posSample))
      continue;

    const std::vector<uint32_t>& bucket                = ctx.uniquePlantsPerType[plantType];
    const uint32_t finalUniquePlantIndex = bucket.empty() ? ~0u : bucket[randomPlantIndex % bucket.size()];

    const float scaleFactor = PLANT_INSTANCE_SCALE_MIN + PLANT_INSTANCE_SCALE_RANGE * rng.nextFloat();
    glm::quat   rotation =
        sampleRotationForPlant(ctx.info, plantType, posSample.terrainSample, posSample.terrainX, posSample.terrainY, rng);

    if(!isFiniteQuat(rotation))
      continue;
    const float rotationLength = glm::length(rotation);
    if(!std::isfinite(rotationLength) || rotationLength < 1.0e-4f)
      continue;
    rotation = glm::normalize(rotation);

    glm::vec3 position = posSample.position;
    if(finalUniquePlantIndex != ~0u)
    {
      const Plant& uniquePlant = ctx.forest.uniquePlants[finalUniquePlantIndex];
      float        y           = 0.f;
      if(!computeTerrainYForPlant(ctx.info, uniquePlant, scaleFactor, posSample.terrainSample, y))
        continue;
      position.y = y;
    }

    if(!isValidScatterTransform(position, rotation, scaleFactor))
      continue;

    glm::mat4 transform(1.f);
    transform = glm::translate(transform, position);
    transform = transform * glm::mat4_cast(rotation);
    transform = glm::scale(transform, {scaleFactor, scaleFactor, scaleFactor});

    if(finalUniquePlantIndex != ~0u)
    {
      const Plant& uniquePlant = ctx.forest.uniquePlants[finalUniquePlantIndex];
      if(exceedsOverlapLimit(ctx.overlapGrid, plantType, uniquePlant, transform * uniquePlant.transform))
        continue;
    }

    out.uniquePlantIndex = finalUniquePlantIndex;
    out.transform        = transform;
    return true;
  }
  return false;
}

// Appends a placed plant to forest.plants and -- when grouping is enabled --
// assigns it to its size/cell-indexed group bin.  Only the unique plant index
// and the world XZ are needed (see PlantInstance).  commitPlantInstance adds the
// overlap-grid insert, the one step that needs the full transform.
void commitPlantInstanceXZ(ScatterContext&                        ctx,
                           PlantType                              plantType,
                           uint32_t                               uniquePlantIndex,
                           glm::vec2                              candidateXZ,
                           std::array<uint32_t, ePlantTypeCount>& plantedCounts)
{
  const uint32_t plantIdx = uint32_t(ctx.forest.plants.size());
  PlantInstance& plant    = ctx.forest.plants.emplace_back();
  plantedCounts[plantType]++;
  plant.uniquePlantIndex = uint16_t(uniquePlantIndex);
  plant.groupId          = kUngroupedPlantGroup;
  plant.localCoordX      = 0u;
  plant.localCoordZ      = 0u;

  if(ctx.info.groupMode != ForestCreateInfo::eGroupMode_None)
  {
    const Plant&   uniquePlant   = ctx.forest.uniquePlants[uniquePlantIndex];
    const uint32_t smallBinCount = std::max(ctx.forest.groupSizeLayerCount - 1u, 1u);
    uint32_t       sizeIdx       = 0u;

    if(uniquePlant.type >= eMedium)
      sizeIdx = ctx.forest.groupSizeLayerCount - 1;
    else
    {
      // A draw from the scale hash of the scatter index.  sortPlantsByGroup
      // renumbers the plant afterwards, so this is a jitter on the bin rather
      // than the scale the plant is rendered at, which the bin cannot know yet.
      const float transitionDistance = ctx.baseGroupTransitionDistances[uniquePlantIndex] * getPlantHashScale(plantIdx)
                                       * getPlantGroupTransitionJitter(plantIdx);
      sizeIdx = getSmallPlantGroupSizeBin(transitionDistance, ctx.groupSizeBinRange, smallBinCount);
    }

    ++ctx.groupSizeBinCounts[sizeIdx];

    const int32_t gridIdxX = std::clamp(int32_t(((candidateXZ.x / ctx.forest.size.x) + 0.5f) * ctx.groupGridResolution.x),
                                        0, int32_t(ctx.groupGridResolution.x) - 1);
    const int32_t gridIdxY = std::clamp(int32_t(((candidateXZ.y / ctx.forest.size.y) + 0.5f) * ctx.groupGridResolution.y),
                                        0, int32_t(ctx.groupGridResolution.y) - 1);
    const int32_t groupIdx = sizeIdx + (ctx.groupGridResolution.x * gridIdxY + gridIdxX) * ctx.forest.groupSizeLayerCount;

    // initializeGroupAabbs rejected grids with more groups than the uint16_t
    // groupId field can address.
    assert(groupIdx >= 0 && groupIdx < int32_t(kUngroupedPlantGroup));

    ctx.forest.groups[groupIdx].plants.push_back(plantIdx);
    plant.groupId = uint16_t(groupIdx);
    setPlantLocalCoordsXZ(plant, candidateXZ, ctx.forest.groups[groupIdx]);
  }
  else
  {
    // No grouping: encode XZ against the scene-level Forest::size AABB so the
    // 8-byte compact record can still recover an absolute world XZ on load.
    setPlantLocalCoordsXZ(plant, candidateXZ, ctx.forest);
  }
}

// Appends a successfully-placed candidate to forest.plants and, for large /
// medium plants, records its footprint in the overlap grid that later
// large/medium candidates are tested against.
void commitPlantInstance(ScatterContext&                        ctx,
                         PlantType                              plantType,
                         const PlacementCandidate&              candidate,
                         std::array<uint32_t, ePlantTypeCount>& plantedCounts)
{
  if(candidate.uniquePlantIndex == ~0u)
    return;

  const glm::vec2 candidateXZ{candidate.transform[3].x, candidate.transform[3].z};
  commitPlantInstanceXZ(ctx, plantType, candidate.uniquePlantIndex, candidateXZ, plantedCounts);

#ifdef DXFOREST_ENABLE_OVERLAP_LIMIT
  if(isLargeOrMedium(ctx.forest.uniquePlants[candidate.uniquePlantIndex].type))
  {
    const Plant& ut = ctx.forest.uniquePlants[candidate.uniquePlantIndex];
    glm::vec2    entryMin, entryMax;
    computePlantAabbXZ(ut, candidate.transform * ut.transform, entryMin, entryMax);
    const glm::vec2 entrySize = entryMax - entryMin;
    const float     entryArea = glm::max(0.f, entrySize.x) * glm::max(0.f, entrySize.y);
    ctx.overlapGrid.insert({entryMin, entryMax, entryArea, ut.type}, candidateXZ.x, candidateXZ.y);
  }
#endif
}

// Renumbers the plants into group order, ungrouped last, keeping scatter order
// within a group.  The GPU addresses a group as one contiguous run of plants and
// hashes each plant's yaw / scale from its index, so every host reconstruction
// (group proxies, bounds, stamps, collisions) must see the same numbering.
void sortPlantsByGroup(Forest& forest)
{
  std::vector<uint32_t> order(forest.plants.size());
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(),
                   [&](uint32_t a, uint32_t b) { return forest.plants[a].groupId < forest.plants[b].groupId; });

  std::vector<PlantInstance> sorted;
  sorted.reserve(forest.plants.size());
  for(uint32_t i : order)
    sorted.push_back(forest.plants[i]);
  forest.plants = std::move(sorted);

  for(Group& group : forest.groups)
    group.plants.clear();
  for(uint32_t i = 0; i < uint32_t(forest.plants.size()); ++i)
    if(!isUngrouped(forest.plants[i]))
      forest.groups[forest.plants[i].groupId].plants.push_back(i);
}

// Drives the per-iteration scatter loop.  Owns the RNG and the per-type
// planted counters; returns the latter so the orchestrator can log them.
std::array<uint32_t, ePlantTypeCount> runScatterLoop(ScatterContext& ctx, uint32_t totalPlantCount)
{
  std::array<uint32_t, ePlantTypeCount> plantedCounts = {};

  // The schedule runs the plant types in enum order: ground cover, small, then
  // medium and large.  Only medium/large use the overlap grid (with
  // DXFOREST_ENABLE_OVERLAP_LIMIT, each commit feeds the next one's query), so
  // that tail stays sequential in every build (the option rejects overlapping
  // candidates and changes the layout; the layout cache key does not include
  // it), while the ground cover and small plants ahead of it (most of a
  // forest's instances) are mutually independent and can be placed in parallel.
  const uint32_t parallelEnd = std::min(totalPlantCount, ctx.startIndexPerType[eMedium]);

  // Placement result carried from the parallel pass to the sequential commit.
  // Small on purpose: committing ground cover and small plants only needs the unique
  // plant index and the world XZ, not a full transform.
  struct ParallelPlacement
  {
    uint32_t  uniquePlantIndex = ~0u;
    glm::vec2 xz{};
    bool      placed = false;
  };

  // Chunked so the scratch stays bounded.  Committing a chunk in index order
  // before starting the next keeps forest.plants -- and therefore every plant
  // index the group binning hashes -- in exactly the order the loop visits.
  constexpr uint32_t kScatterChunkSize = 1u << 21;
  const size_t       threadCount       = std::max<size_t>(1, std::thread::hardware_concurrency());

  std::vector<ParallelPlacement> chunk;
  if(parallelEnd > 0)
    chunk.resize(std::min<uint32_t>(kScatterChunkSize, parallelEnd));

  // One placement attempt sequence for instance `i`.  Reads only immutable
  // scatter state, so it is safe to run concurrently for distinct `i`.
  auto placeOne = [&ctx](uint32_t i, PlantType plantType, PlacementCandidate& candidate) -> bool {
    ScatterRng     rng(ctx.info.randomSeed, i);
    const uint32_t randomPlantIndex = rng.nextUint();
    const float    totalCdfWeight   = ctx.plantCdf[plantType].empty() ? 0.0f : ctx.plantCdf[plantType].back();
    if(totalCdfWeight <= 0.0f)
      return false;
    return tryPlaceOneInstance(ctx, plantType, totalCdfWeight, randomPlantIndex, rng, candidate);
  };

  // Chunks are sized from the remaining count: chunkStart + kScatterChunkSize wraps near 2^32.
  for(uint32_t chunkStart = 0, chunkEnd = 0; chunkStart < parallelEnd; chunkStart = chunkEnd)
  {
    chunkEnd = chunkStart + std::min(kScatterChunkSize, parallelEnd - chunkStart);

    parallelForRange(chunkEnd - chunkStart, threadCount, [&](size_t begin, size_t end) {
      for(size_t local = begin; local < end; ++local)
      {
        const uint32_t     i         = chunkStart + uint32_t(local);
        const PlantType    plantType = pickPlantTypeForIteration(i, ctx.startIndexPerType);
        PlacementCandidate candidate;

        ParallelPlacement& out = chunk[local];
        out.placed             = false;
        if(!placeOne(i, plantType, candidate) || candidate.uniquePlantIndex == ~0u)
          continue;

        out.uniquePlantIndex = candidate.uniquePlantIndex;
        out.xz               = {candidate.transform[3].x, candidate.transform[3].z};
        out.placed           = true;
      }
    });

    for(uint32_t i = chunkStart; i < chunkEnd; ++i)
    {
      const PlantType plantType = pickPlantTypeForIteration(i, ctx.startIndexPerType);
      logScatterProgress(i, totalPlantCount, ctx.forest, plantType);

      const ParallelPlacement& placement = chunk[i - chunkStart];
      if(!placement.placed)
        continue;
      commitPlantInstanceXZ(ctx, plantType, placement.uniquePlantIndex, placement.xz, plantedCounts);
    }
  }

  // Sequential tail: medium and large plants, whose overlap-grid queries depend
  // on everything committed before them.
  for(uint32_t i = parallelEnd; i < totalPlantCount; ++i)
  {
    const PlantType plantType = pickPlantTypeForIteration(i, ctx.startIndexPerType);
    logScatterProgress(i, totalPlantCount, ctx.forest, plantType);

    PlacementCandidate candidate;
    if(!placeOne(i, plantType, candidate))
      continue;
    commitPlantInstance(ctx, plantType, candidate, plantedCounts);
  }

  return plantedCounts;
}

// ---- Step 3: layout cache miss / procedural scatter -------------------
//
// Returns false on a generation failure (no terrain, no loaded plant asset, too
// many unique plants, a group grid too large to address); true for a
// layout-cache hit or a finished scatter, including one that placed no plant
// (createForest then skips the group OMM bake).
bool scatterPlantsOnTerrain(const ForestCreateInfo& info, Forest* forest, nvutils::PerformanceTimer& sw)
{
  if(info.enableCaching && loadForestLayoutCache(info, forest))
    return true;

  // Same reasoning as loadOrBuildForestAssets: a layout-cache miss means the
  // full scatter runs, a long part of a cold start.
  if(info.enableCaching)
    LoadingScreen::instance().noteCacheRebuild();

  // Scattering samples the terrain's vegetation types and heights.
  if(!info.terrain)
  {
    LOGE("Cannot scatter plants without a terrain\n");
    return false;
  }
  // PlantInstance::uniquePlantIndex is 16-bit.
  if(forest->uniquePlants.size() > size_t(UINT16_MAX) + 1)
  {
    LOGE("%zu unique plants exceed the 16-bit plant index of PlantInstance\n", forest->uniquePlants.size());
    return false;
  }
  if(forest->uniquePlants.empty())
  {
    LOGW("No plant assets were loaded; the forest is empty\n");
    return false;
  }

  std::array<uint32_t, ePlantTypeCount> targetPlantCountPerType = {};
  uint32_t                              totalPlantCount         = 0;
  computeTargetPlantCounts(info, targetPlantCountPerType, totalPlantCount);
  logScatterTargets(targetPlantCountPerType, totalPlantCount);
  forest->plants.reserve(totalPlantCount);

  // Importance-sampling CDF cell size in meters; each cell averages 4 x 4
  // terrain and density-map samples.
  const float      kDensityMapCellSize = 30.f;
  const glm::uvec2 densityResolution   = {std::max(1.f, info.terrain->size.x / kDensityMapCellSize),
                                          std::max(1.f, info.terrain->size.y / kDensityMapCellSize)};
  VegDensityMap                                   vegDensityLow{}, vegDensityMed{}, vegDensityHigh{};
  std::array<std::vector<float>, ePlantTypeCount> plantCdf;
  buildScatterDistributions(info, densityResolution, vegDensityLow, vegDensityMed, vegDensityHigh, plantCdf);

  glm::uvec2 groupGridResolution = info.plantGroupsPerAxis;
  if(info.groupMode != ForestCreateInfo::eGroupMode_None)
  {
    if(!initializeGroupAabbs(forest, groupGridResolution, forest->groups))
      return false;
  }

  ScatterContext ctx{.forest              = *forest,
                     .info                = info,
                     .densityResolution   = densityResolution,
                     .coarseCellCount     = densityResolution.x * densityResolution.y,
                     .plantCdf            = plantCdf,
                     .groupGridResolution = groupGridResolution};
#ifdef DXFOREST_ENABLE_OVERLAP_LIMIT
  initializeScatterOverlapGrid(*forest, ctx.overlapGrid);
#endif
  bucketUniquePlantsByType(forest->uniquePlants, ctx.uniquePlantsPerType);
  computePlantTypeStartIndices(targetPlantCountPerType, ctx.startIndexPerType);
  ctx.groupSizeBinRange = computeGroupSizeBinRange(forest->uniquePlants, ctx.baseGroupTransitionDistances);
  ctx.groupSizeBinCounts.assign(forest->groupSizeLayerCount, 0u);

  g_waterRejectedPlants.store(0, std::memory_order_relaxed);
  const std::array<uint32_t, ePlantTypeCount> plantedCounts = runScatterLoop(ctx, totalPlantCount);
  LOGI("Forest scatter: water field %s, %llu placement(s) rejected for standing water\n",
       ctx.info.terrain && ctx.info.terrain->water.valid() ? "present" : "ABSENT",
       (unsigned long long)g_waterRejectedPlants.load(std::memory_order_relaxed));

  if(info.groupMode != ForestCreateInfo::eGroupMode_None)
  {
    LOGI(
        "Small-plant group layers use normalized log transition range [%.3f, %.3f] over %u bins "
        "with +/-0.75-octave deterministic jitter:\n",
        ctx.groupSizeBinRange.minTransitionDistance, ctx.groupSizeBinRange.maxTransitionDistance,
        forest->groupSizeLayerCount - 1u);
    const uint32_t smallBinCount = forest->groupSizeLayerCount - 1u;
    const float logRange = ctx.groupSizeBinRange.inverseLogRange > 0.f ? 1.f / ctx.groupSizeBinRange.inverseLogRange : 0.f;
    for(uint32_t bin = 0; bin < smallBinCount; ++bin)
    {
      const float lower = std::exp(ctx.groupSizeBinRange.logMin + logRange * (float(bin) / float(smallBinCount)));
      const float upper = std::exp(ctx.groupSizeBinRange.logMin + logRange * (float(bin + 1u) / float(smallBinCount)));
      LOGI("\tLayer %u: %llu plants, [%.3f, %.3f)\n", bin, static_cast<unsigned long long>(ctx.groupSizeBinCounts[bin]), lower, upper);
    }
    LOGI("\tLayer %u: %llu plants (medium/large)\n", smallBinCount,
         static_cast<unsigned long long>(ctx.groupSizeBinCounts[smallBinCount]));
  }

  if(forest->plants.empty())
  {
    LOGW(
        "No plant placed: no terrain cell accepts a requested plant type, the requested types have no plant asset "
        "or zero density, or standing water rejected every candidate\n");
    return true;  // an empty forest, not a failure
  }

  logScatterStats(*forest, plantedCounts, targetPlantCountPerType, sw.getMilliseconds());

  sortPlantsByGroup(*forest);

  // A terrain createTerrain did not cache (fallback or missing tiles) does not
  // key its layout either: the fixed source would load this layout.  Neither
  // does a forest with an unreadable plant file (Forest::cacheable) or an
  // unreadable density map.
  const bool densityMapsRead = !vegDensityLow.unreadable && !vegDensityMed.unreadable && !vegDensityHigh.unreadable;
  if(!densityMapsRead)
    LOGW("Forest layout not cached: a vegetation density map could not be read\n");
  if(info.enableCaching && info.terrain->cacheable && forest->cacheable && densityMapsRead)
    saveForestLayoutCache(forest);

  return true;
}

// ---- Step 4: bake group OMM proxies -----------------------------------
//
// Walks every populated group cell and, for eGroupMode_Bake* with at least one
// medium/large plant in the group, bakes a merged OMM proxy geometry/element
// and wires it to the group.  Plant-to-group membership (PlantInstance::groupId,
// Group::plants) is already set by the scatter.  No-op for eGroupMode_None.
void bakeGroupOmms(const ForestCreateInfo& info, Forest* forest, nvutils::PerformanceTimer& sw)
{
  if(info.groupMode == ForestCreateInfo::eGroupMode_None)
    return;

  LOGI("Create plant groups\n");
  sw.reset();

  uint32_t groupCount = 0;
  for(uint32_t i = 0; i < forest->groups.size(); i++)
    groupCount += forest->groups[i].plants.empty() ? 0u : 1u;

  if(info.groupMode != ForestCreateInfo::eGroupMode_BakeAndStamp && info.groupMode != ForestCreateInfo::eGroupMode_Bake)
  {
    LOGI("Created %u plant groups in %f ms\n", groupCount, float(sw.getMilliseconds()));
    return;
  }

  // The bakes only read the forest (plant LOD elements and geometries, which the
  // appends below never touch), so the groups bake in parallel and their outputs
  // are appended in group order, as a sequential bake would.
  std::vector<plant_lod::GroupOmmBakeOutput> bakeOuts(forest->groups.size());
  parallelForRange(forest->groups.size(), std::max<size_t>(1, std::thread::hardware_concurrency()), [&](size_t begin, size_t end) {
    for(size_t i = begin; i < end; i++)
    {
      bool anyMediumOrLarge = false;
      for(uint32_t plantIndex : forest->groups[i].plants)
        if(forest->uniquePlants[forest->plants[plantIndex].uniquePlantIndex].type >= eMedium)
          anyMediumOrLarge = true;
      if(!anyMediumOrLarge)
        continue;

      // Adapter between forestgen::Forest and the pure-function plant_lod baker.
      // The baker reads via non-owning spans (Input) and returns the produced
      // geometry/element by value (Output).
      plant_lod::GroupOmmBakeInput bakeIn{};
      bakeIn.groupPlantIndices               = forest->groups[i].plants;
      bakeIn.plants                          = forest->plants;
      bakeIn.uniquePlants                    = forest->uniquePlants;
      bakeIn.groups                          = forest->groups;
      bakeIn.elements                        = forest->elements;
      bakeIn.geometries                      = forest->geometries;
      bakeIn.terrain                         = info.terrain;
      bakeIn.positionBitReductionBakedGroups = forest->createInfo.positionBitReductionBakedGroups;
      bakeOuts[i]                            = plant_lod::createGroupOmmGeometry(bakeIn);
    }
  });

  // Append the produced proxies and wire each group's elementIndex so later
  // passes (terrain stamping, BLAS build) know the group has an OMM proxy.
  for(size_t i = 0; i < bakeOuts.size(); i++)
  {
    plant_lod::GroupOmmBakeOutput& bakeOut = bakeOuts[i];
    if(!bakeOut.produced)
      continue;
    bakeOut.newElement.geometryIndex[0] = uint32_t(forest->geometries.size());
    forest->geometries.push_back(std::move(bakeOut.newGeometry));
    forest->groups[i].elementIndex = uint32_t(forest->elements.size());
    forest->elements.push_back(std::move(bakeOut.newElement));
  }

  LOGI("Created %u plant groups in %f ms\n", groupCount, float(sw.getMilliseconds()));
}

}  // namespace

// ---- Compact PlantInstance reconstruction helpers ------------------------
//
// Forest-aware variants of the inline helpers in forest_generator.hpp: they
// handle the kUngroupedPlantGroup case by falling back to a scene-level
// XZ encoding. The grouped case delegates to the (Group&) overloads.
glm::vec2 getPlantWorldPositionXZ(const PlantInstance& plant, const Forest& forest)
{
  if(isUngrouped(plant))
  {
    const float fx = dequantizeLocalCoord(plant.localCoordX);
    const float fz = dequantizeLocalCoord(plant.localCoordZ);
    return glm::vec2((fx - 0.5f) * forest.size.x, (fz - 0.5f) * forest.size.y);
  }
  return getPlantWorldPositionXZ(plant, forest.groups[plant.groupId]);
}

void setPlantLocalCoordsXZ(PlantInstance& plant, const glm::vec2& worldXZ, const Forest& forest)
{
  if(isUngrouped(plant))
  {
    plant.localCoordX = quantizeLocalCoord(worldXZ.x / forest.size.x + 0.5f);
    plant.localCoordZ = quantizeLocalCoord(worldXZ.y / forest.size.y + 0.5f);
    return;
  }
  setPlantLocalCoordsXZ(plant, worldXZ, forest.groups[plant.groupId]);
}

// Full per-instance world transform.  Used by the OMM proxy bake to feed
// hash-derived yaw / scale (matching the GPU renderer) and a freshly-sampled
// terrain Y (matching the scatter's per-plant ground placement) back into the
// merged-group stamping vertex transform.  Mirrors getPlantTransform() in
// shaders/forest/forest_shaderio.h, except the terrain-slope alignment the GPU
// applies to ground cover (UNIQUE_PLANT_FLAG_ALIGN_TO_TERRAIN).
glm::mat4 reconstructPlantTransform(const PlantInstance&       plant,
                                    uint32_t                   plantIndex,
                                    std::span<const Group>     groups,
                                    glm::vec2                  sceneSize,
                                    const Plant&               uniquePlant,
                                    const terraingen::Terrain* terrain)
{
  glm::vec2 xz;
  if(isUngrouped(plant))
  {
    const float fx = dequantizeLocalCoord(plant.localCoordX);
    const float fz = dequantizeLocalCoord(plant.localCoordZ);
    xz             = glm::vec2((fx - 0.5f) * sceneSize.x, (fz - 0.5f) * sceneSize.y);
  }
  else
  {
    xz = getPlantWorldPositionXZ(plant, groups[plant.groupId]);
  }
  const float scaleFactor = getPlantHashScale(plantIndex);
  const float yaw         = getPlantHashYaw(plantIndex);

  // Same ground-anchor rule as computeTerrainYForPlant in the scatter (see
  // getPlantGroundAnchorY). The accessor does the world -> texel conversion
  // and the maxHeight scaling.
  float y = 0.f;
  if(terrain)
  {
    const auto sample = terrain->getFromAbsoluteCoordinatesCornerAligned(xz.x, xz.y);
    // sample.height is already scaled by maxHeight.
    y = getPlantGroundAnchorY(uniquePlant, scaleFactor, sample.height);
  }

  const glm::quat rotation = glm::angleAxis(yaw, glm::vec3(0, 1, 0));

  glm::mat4 transform(1.f);
  transform = glm::translate(transform, glm::vec3(xz.x, y, xz.y));
  transform = transform * glm::mat4_cast(rotation);
  transform = glm::scale(transform, {scaleFactor, scaleFactor, scaleFactor});
  return transform;
}

glm::mat4 reconstructPlantTransform(const PlantInstance& plant, uint32_t plantIndex, const Forest& forest, const terraingen::Terrain* terrain)
{
  return reconstructPlantTransform(plant, plantIndex, forest.groups, forest.size,
                                   forest.uniquePlants[plant.uniquePlantIndex], terrain);
}

const char* toString(PlantType plantType)
{
  switch(plantType)
  {
    case forestgen::eGroundCover:
      return "groundCover";
    case forestgen::eSmall:
      return "small";
    case forestgen::eMedium:
      return "medium";
    case forestgen::eLarge:
      return "large";
    default:
      return "";
  }
}

// How much standing water a plant of this size tolerates, in meters.  Not a
// hard cull at the waterline: grading it by plant size is what produces a
// believable margin -- ground cover stops at the water's edge, shrubs wade a
// little way in, and a few trees stand in the shallowest water, which is what a
// real seasonal pool looks like.  The eLarge limit stays well below the
// deepest baked water, so trees thin out rather than ignore it.
float maxStandingWaterDepth(forestgen::PlantType plant)
{
  switch(plant)
  {
    case forestgen::eLarge:
      return 0.03f;
    case forestgen::eMedium:
      return 0.02f;
    case forestgen::eSmall:
      return 0.015f;
    case forestgen::eGroundCover:
      return 0.005f;
  }
  return 0.0f;
}

bool canGrow(forestgen::PlantType plant, terraingen::TerrainType terrain)
{
  switch(plant)
  {
    case forestgen::eLarge:
      return terrain == terraingen::eHighVegetation;
    case forestgen::eMedium:
      return terrain == terraingen::eHighVegetation || terrain == terraingen::eMediumVegetation;
    case forestgen::eSmall:
    case forestgen::eGroundCover:
      return terrain == terraingen::eHighVegetation || terrain == terraingen::eMediumVegetation || terrain == terraingen::eLowVegetation;
  }
  return false;
}

// Top-level orchestrator: runs the four steps listed at the top of the file in
// order and returns early if the assets or the scatter failed or placed nothing.
bool createForest(const ForestCreateInfo& info, Forest* forest)
{
  nvutils::PerformanceTimer sw;
  forest->createInfo = info;

  if(!loadOrBuildForestAssets(info, forest, sw))
    return false;
  computeForestSizeAndGroupResolution(info, forest);
  if(!scatterPlantsOnTerrain(info, forest, sw))
    return false;
  if(forest->plants.empty())
    return true;
  bakeGroupOmms(info, forest, sw);
  return true;
}


void destroyForest(Forest* forest)
{
  *forest = {};
}

}  // namespace forestgen
