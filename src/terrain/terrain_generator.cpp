/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// Top-level terrain generator orchestration. createTerrain() is the only
// real entry point; it either loads the Terrain from the asset cache or builds
// it with one of three generators (map-spec heightmap, LAZ point cloud, flat
// debug plane) and serializes the result to the cache so future runs skip the
// expensive paths. The flat path lives here because it is small; the
// heightmap/LAZ paths live in terrain_loader_maps.cpp / terrain_loader_laz.cpp.

#include "terrain_generator.hpp"

#include "terrain_loader.hpp"
#include "cache_stream.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <thread>
#include <cereal/archives/binary.hpp>
#include "nvutils/file_operations.hpp"
#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"


namespace terraingen {

namespace {
std::filesystem::path g_terrainAssetCachePath;
bool                  g_terrainAssetCachePathSet = false;
}  // namespace

void setTerrainAssetCachePath(const std::filesystem::path& path)
{
  if(path.empty())
    return;

  g_terrainAssetCachePath    = path;
  g_terrainAssetCachePathSet = true;

  std::error_code ec;
  std::filesystem::create_directories(g_terrainAssetCachePath, ec);
  if(ec)
  {
    LOGE("Failed to create terrain cache directory %s: %s\n", nvutils::utf8FromPath(g_terrainAssetCachePath).c_str(),
         ec.message().c_str());
  }
}

// Flat debug terrain: every sample sits at normalized height 0, so the ground
// is an exact plane at y=0. This is the fallback used when no LAZ folder and no
// map-spec heightmap are configured, or when either loader fails. Returns
// false when the plane has no size to take, since a flat terrain cannot infer
// its extent from any source data.
static bool generateFlatTerrain(const TerrainCreateInfo& info, Terrain& terrain)
{
  if(info.targetSizeOverride.x <= 0.f || info.targetSizeOverride.y <= 0.f)
  {
    LOGE("TerrainCreateInfo.targetSizeOverride must be set to valid size values for flat terrain generation.\n");
    return false;
  }

  if(!terrainResolutionFits(info.targetSizeOverride, info.targetSampleDensity))
  {
    LOGE("Flat terrain %g x %g m at %g samples/m exceeds %g samples per axis\n", info.targetSizeOverride.x,
         info.targetSizeOverride.y, info.targetSampleDensity, kMaxTerrainSamplesPerAxis);
    return false;
  }
  const glm::uvec2 resolution = tileAlignedResolution(info.targetSizeOverride, info.targetSampleDensity);

  terrain.samples.init(resolution.x, resolution.y);
  terrain.size = info.targetSizeOverride;

  // eHighVegetation is the type the forest scatterer places plants on;
  // classifying the plane as anything else leaves the debug scene bare.
  const TerrainSample flat{0.f, eHighVegetation};
  for(uint32_t i = 0; i < resolution.x; ++i)
  {
    for(uint32_t j = 0; j < resolution.y; ++j)
    {
      terrain.samples.set(i, j, flat);
    }
  }

  // Sample heights are normalized against maxHeight everywhere downstream, so
  // it has to stay positive even though the ground contributes no relief; the
  // whole range is headroom that keeps plant geometry inside the terrain's
  // bounding volume.
  terrain.maxHeight = info.maxTreeHeight > 0.f ? info.maxTreeHeight : 1.f;
  return true;
}

// Top-level dispatcher. Order:
//   1. Try the on-disk asset cache (keyed by hash of TerrainCreateInfo).
//   2. If a map-spec heightmap is set, run the map loader.
//   3. Else if a LAZ folder is set, run the point-cloud loader.
//   4. If neither applies, or the loader failed, the flat debug terrain.
// The result is finalized (per-type sample count) and persisted to disk so
// the next run hits step 1 directly. A flat plane that replaces a failed
// loader, or a LAZ terrain with unreadable tiles, is not cached (nor is the
// forest layout scattered on it), so fixing the source takes effect on the next run.
// Returns false, and caches nothing, when no path could produce a terrain.
bool createTerrain(const TerrainCreateInfo& info, Terrain& terrain)
{
  terrain.cacheable = true;
  if(loadTerrainAssetCache(info, &terrain))
  {
    // A cached terrain without its water field looks exactly like a map with no
    // standing water (dry ponds, plants growing in the lakes), so log the
    // field's state explicitly.
    LOGI("Terrain water field: %ux%u from cache, %zu levels, %s\n", terrain.water.width, terrain.water.height,
         terrain.water.surface.size(), terrain.water.valid() ? "valid" : "none (no wet cells)");
    return true;
  }
  terrain.createInfo      = info;
  bool       loaded       = false;
  uint32_t   unreadTiles  = 0;
  const bool hasMapSource = info.useMapSpec && info.mapSpec.hasHeightMap();
  const bool hasLazSource = !hasMapSource && !info.lazFolder.empty();
  if(hasMapSource)
  {
    loaded = loadMapTerrain(info, terrain);
    if(!loaded)
      LOGE("Failed to load terrain height map '%s', falling back to flat terrain.\n", info.mapSpec.heightMap.c_str());
  }
  else if(hasLazSource)
  {
    loaded = loadLazTerrain(info, info.lazFolder, terrain, unreadTiles);
    if(!loaded)
      LOGE("Failed to load LAZ terrain from '%s', falling back to flat terrain.\n", info.lazFolder.c_str());
  }
  if(!loaded && !generateFlatTerrain(info, terrain))
    return false;

  // Every consumer (shaders included) divides by maxHeight to normalize
  // heights, so a degenerate source -- a point cloud whose highest point sits
  // at or below zero, a NaN range -- must not reach the GPU as a zero scale.
  if(!(terrain.maxHeight > 0.f) || !std::isfinite(terrain.maxHeight))
  {
    LOGW("Terrain height scale is %g; clamping to 1 m so heights stay finite.\n", terrain.maxHeight);
    terrain.maxHeight = 1.f;
  }
  terrain.finalize();

  // Snap heights onto the 16-bit grid the cache stores them on, so a freshly
  // generated terrain is bit-identical to the same terrain reloaded from cache.
  // Plant Y, the per-group AABBs and the LOD distances derive from these
  // heights and feed the hash that keys the heightmap stamp cache
  // (terrain_texture_baker.cpp); without this the first warm run re-bakes it.
  for(TerrainSample& sample : terrain.samples.storage)
    sample.height = dequantizeTerrainHeight(quantizeTerrainHeight(sample.height));

  // After the quantization above, never before: the shading compares this field
  // against the heightmap the GPU actually reads, and that one is quantized.
  bakeTerrainWaterField(terrain, std::thread::hardware_concurrency());

  const bool fellBackToFlat = !loaded && (hasMapSource || hasLazSource);
  terrain.cacheable         = !fellBackToFlat && unreadTiles == 0;
  if(loaded && unreadTiles > 0)
    LOGW("Terrain not cached: %u LAZ tiles could not be read\n", unreadTiles);
  else if(terrain.cacheable)
    saveTerrainAssetCache(&terrain);
  return true;
}

glm::uvec2 computeTerrainTileCount(const Terrain& terrain, uint32_t stride)
{
  return glm::uvec2((((terrain.samples.sizeX + stride - 1) / stride) + TILE_SIZE - 1) / TILE_SIZE,
                    (((terrain.samples.sizeY + stride - 1) / stride) + TILE_SIZE - 1) / TILE_SIZE);
}

// Builds a deterministic cache key from every input that can affect the
// terrain layout (paths, thresholds, sizes, seed, attribute maps, ...), plus a
// size fingerprint of the files behind each path (scene::cacheInputFingerprint)
// so replacing a map or point cloud in place also invalidates it. If you add a
// new field to TerrainCreateInfo / TerrainMapSpec that influences the cached
// Terrain, mix it in here; the key is part of the file name, so old caches are
// not reused.  Bump TERRAIN_ASSET_CACHE_VERSION when the serialized layout
// changes or when a loader or bake change alters the terrain built from the
// same inputs.
std::string getTerrainAssetCacheFileName(const TerrainCreateInfo& info)
{
  std::string fileName = "";

  // Path and on-disk fingerprint of one input file or folder.
  auto hashInput = [](const std::string& path) { return scene::hashPath(path) + scene::cacheInputFingerprint(path); };

  fileName += hashInput(info.lazFolder);
  fileName += scene::toHexString(info.useMapSpec);
  fileName += hashInput(info.mapSpec.albedoMap);
  fileName += hashInput(info.mapSpec.heightMap);
  fileName += scene::toHexString(info.mapSpec.heightFormat);
  fileName += hashInput(info.mapSpec.normalMap);
  fileName += scene::toHexString(info.mapSpec.normalSpace);
  fileName += scene::toHexString(info.mapSpec.vegetationDensityThreshold);
  fileName += scene::toHexString(info.mapSpec.vegetationDensityScale);
  fileName += scene::toHexString(info.mapSpec.vegetationHighLumaThreshold);
  fileName += scene::toHexString(info.mapSpec.vegetationMediumLumaThreshold);
  for(const auto& attribute : info.mapSpec.attributeMaps)
  {
    fileName += hashInput(attribute.path);
    fileName += attribute.channelOrder;
    fileName += scene::toHexString(attribute.threshold);
    for(const auto& channel : attribute.channelMeaning)
    {
      fileName += channel;
    }
  }
  fileName += hashInput(info.mapSpec.lowVegetationDensityMap);
  fileName += hashInput(info.mapSpec.mediumVegetationDensityMap);
  fileName += hashInput(info.mapSpec.highVegetationDensityMap);
  fileName += scene::toHexString(info.targetSampleDensity);
  fileName += scene::toHexString(info.maxTreeHeight);
  fileName += scene::toHexString(info.maxHeightOverride);
  fileName += scene::toHexString(info.enableSpikeRemoval);
  fileName += scene::toHexString(info.spikeHeightThreshold);
  fileName += scene::toHexString(info.spikeNeighborhoodRadius);
  fileName += scene::toHexString(info.spikeMinNeighbors);
  fileName += scene::toHexString(info.randomSeed);
  fileName += scene::toHexString(info.targetSizeOverride);
  fileName += scene::toHexString(TILE_SIZE);
  fileName += scene::toHexString(terrainWaterBakeParameterHash());

  fileName = scene::computeHash(fileName);

  std::filesystem::path cacheFileName = "terrain_cache_" + fileName + std::to_string(TERRAIN_ASSET_CACHE_VERSION) + ".bin";
  if(g_terrainAssetCachePathSet)
  {
    cacheFileName = g_terrainAssetCachePath / cacheFileName;
  }
  return cacheFileName.string();
}

void saveTerrainAssetCache(const Terrain* terrain)
{
  std::string cacheFileName = getTerrainAssetCacheFileName(terrain->createInfo);

  if(scene::writeCacheFile(cacheFileName, "terrain asset cache", [&](std::ofstream& ofs) {
       scene::CompressedCacheWriter writer(ofs);
       {
         cereal::BinaryOutputArchive oarchive(writer.stream());
         oarchive(*terrain);
       }
       writer.finish();
     }))
    LOGI("Saved terrain asset cache in %s\n", cacheFileName.c_str());
}


bool loadTerrainAssetCache(const TerrainCreateInfo& info, Terrain* terrain)
{
  std::string cacheFileName = getTerrainAssetCacheFileName(info);


  std::ifstream ifs(scene::extendedLengthPath(cacheFileName), std::ios::binary);
  if(!ifs.is_open())
  {
    LOGI("No terrain asset cache file available.\n");
    return false;
  }

  nvutils::ScopedTimer timer("Loading terrain asset cache %s", cacheFileName.c_str());

  // A truncated / corrupt cache still opens and still matches the hashed name;
  // cereal reports that by throwing.  Unhandled, that terminates the process
  // during startup with nothing logged.  Treat it as a miss and regenerate.
  try
  {
    scene::CompressedCacheReader reader(ifs);
    if(!reader.valid())
    {
      LOGW("Terrain asset cache '%s' is unusable (%s); regenerating.\n", cacheFileName.c_str(), reader.error());
      return false;
    }
    cereal::BinaryInputArchive iarchive(reader.stream());
    iarchive(*terrain);
  }
  catch(const std::exception& e)
  {
    LOGW("Terrain asset cache '%s' could not be read (%s); regenerating.\n", cacheFileName.c_str(), e.what());
    *terrain = Terrain{};
    return false;
  }

  // The payload hash rules out damage; these checks keep a cache whose contents
  // disagree with themselves from indexing past the arrays.
  bool consistent = terrain->samples.sizeX > 0 && terrain->samples.sizeY > 0
                    && terrain->samples.storage.size() == size_t(terrain->samples.sizeX) * terrain->samples.sizeY
                    && terrain->size.x > 0.f && terrain->size.y > 0.f && std::isfinite(terrain->maxHeight)
                    && (terrain->water.surface.empty() || terrain->water.valid());
  for(size_t i = 0; consistent && i < terrain->samples.storage.size(); ++i)
    consistent = uint32_t(terrain->samples.storage[i].terrainType) < eTerrainTypeCount;
  if(!consistent)
  {
    LOGW("Terrain asset cache '%s' holds inconsistent data; regenerating.\n", cacheFileName.c_str());
    *terrain = Terrain{};
    return false;
  }

  ifs.close();
  return true;
}

}  // namespace terraingen