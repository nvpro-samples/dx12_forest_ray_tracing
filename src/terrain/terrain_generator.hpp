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

// CPU-side terrain representation: a 2D grid of TerrainSample (height +
// terrain type + attribute flags) plus the parameters used to build it
// (TerrainCreateInfo / TerrainMapSpec). Lives independently of any GPU
// state - TerrainDx12 reads from this to populate the height and material
// textures. The TERRAIN_ASSET_CACHE_VERSION must be bumped whenever the
// serialized layout below changes or the loaders produce a different terrain
// from the same inputs, otherwise stale `.bin` caches are loaded.

#pragma once

#include <glm/glm.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <type_traits>
#include <vector>
#include <cereal/archives/binary.hpp>
#include <cereal/types/array.hpp>
#include <cereal/types/string.hpp>
#include <cereal/types/vector.hpp>
#include "scene.hpp"
#include "nvpro/dh_scn_desc.h"
#include "shaders/terrain/terrain_type_defs.h"

namespace terraingen {

static const uint32_t TILE_SIZE = 8;

// Sample-grid resolution for a terrain of `sizeMeters` at `density` samples
// per meter: rounded up to a multiple of TILE_SIZE so the GPU coarse grid
// partition lines up with the terrain texels, +1 so the last row/column of
// vertices in the seam tile has a sample to interpolate from. Shared by the
// flat and the LAZ path (the map path takes the image resolution as is).
inline glm::uvec2 tileAlignedResolution(glm::vec2 sizeMeters, float density)
{
  return glm::uvec2(1)
         + ((glm::uvec2(sizeMeters * density) + glm::uvec2(TILE_SIZE - 1)) / glm::uvec2(TILE_SIZE)) * glm::uvec2(TILE_SIZE);
}

// Largest sample grid axis the loaders build: the height, material and normal
// maps are single 2D images (D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION is 16384).
inline constexpr double kMaxTerrainSamplesPerAxis = 16384.0;

// True when tileAlignedResolution(sizeMeters, density) stays within
// kMaxTerrainSamplesPerAxis; checked before the CPU grid is allocated.
inline bool terrainResolutionFits(glm::vec2 sizeMeters, float density)
{
  return double(sizeMeters.x) * density < kMaxTerrainSamplesPerAxis - TILE_SIZE
         && double(sizeMeters.y) * density < kMaxTerrainSamplesPerAxis - TILE_SIZE;
}

// Bump every time anything changes in TerrainSample, Terrain, TerrainCreateInfo,
// TerrainMapSpec, or any nested serialize() layout, or when the loaders / water
// bake produce different output for the same inputs: the cache file blindly
// reads the layout that was written, and the cache key covers only the inputs.
#define TERRAIN_ASSET_CACHE_VERSION 26

enum class HeightMapFormat : uint32_t
{
  eNormalized = 0,
  eExrRaw     = 1
};

enum class NormalMapSpace : uint32_t
{
  eOpenGL  = 0,
  eDirectX = 1
};

struct TerrainAttributeMapSpec
{
  std::string path;
  // Maps source-image channels to the four logical channels expected by
  // channelMeaning[0..3]. e.g. "bgra" reads channel 0 from the image's blue.
  std::string                channelOrder   = "rgba";
  float                      threshold      = 0.0f;  // label-altering channels trigger when value > threshold
  std::array<std::string, 4> channelMeaning = {};

  // Paths are cached in pack-relative form; see scene::toPortableAssetPath.
  template <class Archive>
  void save(Archive& ar) const
  {
    const std::string portablePath = scene::toPortableAssetPath(path);
    ar(portablePath, channelOrder, threshold, channelMeaning);
  }
  template <class Archive>
  void load(Archive& ar)
  {
    ar(path, channelOrder, threshold, channelMeaning);
    path = scene::fromPortableAssetPath(path);
  }
};

struct TerrainMapSpec
{
  std::string                          albedoMap;
  std::string                          heightMap;
  HeightMapFormat                      heightFormat = HeightMapFormat::eNormalized;
  std::string                          normalMap;
  NormalMapSpace                       normalSpace                   = NormalMapSpace::eOpenGL;
  float                                vegetationDensityThreshold    = 0.008f;
  float                                vegetationDensityScale        = 0.7f;
  float                                vegetationHighLumaThreshold   = 0.55f;
  float                                vegetationMediumLumaThreshold = 0.7f;
  std::vector<TerrainAttributeMapSpec> attributeMaps;

  // Optional per-vegetation-level density maps (grayscale images, 0=no vegetation, 1=full density).
  // When any of these are provided they override the threshold/luma-based classification from the
  // single vegetation attribute channel.
  std::string lowVegetationDensityMap;
  std::string mediumVegetationDensityMap;
  std::string highVegetationDensityMap;

  bool hasHeightMap() const { return !heightMap.empty(); }
  bool hasSeparateVegetationDensityMaps() const
  {
    return !lowVegetationDensityMap.empty() || !mediumVegetationDensityMap.empty() || !highVegetationDensityMap.empty();
  }

  // Paths are cached in pack-relative form; see scene::toPortableAssetPath.
  template <class Archive>
  void save(Archive& ar) const
  {
    const std::string albedo  = scene::toPortableAssetPath(albedoMap);
    const std::string height  = scene::toPortableAssetPath(heightMap);
    const std::string normal  = scene::toPortableAssetPath(normalMap);
    const std::string lowVeg  = scene::toPortableAssetPath(lowVegetationDensityMap);
    const std::string medVeg  = scene::toPortableAssetPath(mediumVegetationDensityMap);
    const std::string highVeg = scene::toPortableAssetPath(highVegetationDensityMap);
    ar(albedo, height, heightFormat, normal, normalSpace, vegetationDensityThreshold, vegetationDensityScale,
       vegetationHighLumaThreshold, vegetationMediumLumaThreshold, attributeMaps, lowVeg, medVeg, highVeg);
  }
  template <class Archive>
  void load(Archive& ar)
  {
    ar(albedoMap, heightMap, heightFormat, normalMap, normalSpace, vegetationDensityThreshold, vegetationDensityScale,
       vegetationHighLumaThreshold, vegetationMediumLumaThreshold, attributeMaps, lowVegetationDensityMap,
       mediumVegetationDensityMap, highVegetationDensityMap);
    albedoMap                  = scene::fromPortableAssetPath(albedoMap);
    heightMap                  = scene::fromPortableAssetPath(heightMap);
    normalMap                  = scene::fromPortableAssetPath(normalMap);
    lowVegetationDensityMap    = scene::fromPortableAssetPath(lowVegetationDensityMap);
    mediumVegetationDensityMap = scene::fromPortableAssetPath(mediumVegetationDensityMap);
    highVegetationDensityMap   = scene::fromPortableAssetPath(highVegetationDensityMap);
  }
};

struct TerrainCreateInfo
{
  glm::vec2 targetSizeOverride = {-1.f, -1.f};
  // Number of samples per m along an axis
  float          targetSampleDensity = 0.f;
  float          maxTreeHeight       = 100.0f;
  float          maxHeightOverride   = -1.f;  // > 0: height range in m (set from code only, no config key)
  uint32_t       randomSeed          = 0;
  std::string    lazFolder;
  bool           useMapSpec = false;
  TerrainMapSpec mapSpec;

  // Spike removal parameters for LAZ data (see terrain_loader_laz.cpp).
  bool    enableSpikeRemoval      = true;  // Enable/disable thin spike removal
  float   spikeHeightThreshold    = 5.0f;  // Height difference threshold for spike detection (meters)
  int32_t spikeNeighborhoodRadius = 3;     // Radius to check for spike isolation (grid cells)
  int32_t spikeMinNeighbors       = 5;     // Minimum neighbors required for spike detection

  // lazFolder is cached in pack-relative form; see scene::toPortableAssetPath.
  // maxTreeHeight is part of the cache key and read at runtime (the stamp-bake
  // ray length and the stamp-height fallback), so it is serialized with the rest.
  template <class Archive>
  void save(Archive& ar) const
  {
    const std::string laz = scene::toPortableAssetPath(lazFolder);
    ar(targetSizeOverride, targetSampleDensity, maxTreeHeight, maxHeightOverride, randomSeed, laz, enableSpikeRemoval,
       spikeHeightThreshold, spikeNeighborhoodRadius, spikeMinNeighbors, useMapSpec, mapSpec);
  }
  template <class Archive>
  void load(Archive& ar)
  {
    ar(targetSizeOverride, targetSampleDensity, maxTreeHeight, maxHeightOverride, randomSeed, lazFolder,
       enableSpikeRemoval, spikeHeightThreshold, spikeNeighborhoodRadius, spikeMinNeighbors, useMapSpec, mapSpec);
    lazFolder = scene::fromPortableAssetPath(lazFolder);
  }
};

enum TerrainType : uint32_t
{
  eWater                   = TERRAIN_TYPE_WATER,
  eGroundWithoutVegetation = TERRAIN_TYPE_GROUND,
  eLowVegetation           = TERRAIN_TYPE_LOW_VEGETATION,
  eMediumVegetation        = TERRAIN_TYPE_MED_VEGETATION,
  eHighVegetation          = TERRAIN_TYPE_HIGH_VEGETATION,
  eRoad                    = TERRAIN_TYPE_ROAD,
  eSnow                    = TERRAIN_TYPE_SNOW,
  eShore                   = TERRAIN_TYPE_SHORE,
  eRock                    = TERRAIN_TYPE_ROCK,
  eTerrainTypeCount
};
static_assert(eTerrainTypeCount == TERRAIN_TYPE_COUNT, "TerrainType enum and TERRAIN_TYPE_COUNT are out of sync");

// Per-cell attribute flags (set by the terrain loader from attribute maps)
constexpr uint8_t TERRAIN_ATTR_NONE    = 0;
constexpr uint8_t TERRAIN_ATTR_WET     = 1 << 0;
constexpr uint8_t TERRAIN_ATTR_DAMAGED = 1 << 1;
constexpr uint8_t TERRAIN_ATTR_DIRTY   = 1 << 2;

struct TerrainSample
{
  // Height in [0,1] (multiply by Terrain::maxHeight to get meters).
  float       height      = 0.f;
  TerrainType terrainType = eWater;  // value 0, what value-initialization gives
  uint8_t     attributes  = TERRAIN_ATTR_NONE;
  // Flat material id (type + variant), resolved at load by
  // TerrainDx12::resolvePerCellMaterialIds. Not serialized, so cache files
  // survive material reordering.
  uint8_t materialId = 0;
  template <class Archive>
  void serialize(Archive& ar)
  {
    ar(height, terrainType, attributes);
  }
};

// On-disk form of a TerrainSample: 4 B instead of the 9 B cereal writes for the
// in-memory struct (float height + 4-byte enum + 1 byte attributes).  At the
// 8k x 8k sample counts this project runs, that array *is* the terrain cache.
//
// The 16-bit height resolves about 1.5 cm on a 1 km-tall map, finer than the
// displacement detail the shaders layer on top of it, and it compresses far
// better than float32 mantissa noise.
struct PackedTerrainSample
{
  uint16_t height;
  uint8_t  terrainType;
  uint8_t  attributes;
};
static_assert(sizeof(PackedTerrainSample) == 4, "PackedTerrainSample must stay 4 bytes on disk");

inline uint16_t quantizeTerrainHeight(float height01)
{
  const float clamped = height01 <= 0.f ? 0.f : (height01 >= 1.f ? 1.f : height01);
  return uint16_t(clamped * 65535.f + 0.5f);
}

inline float dequantizeTerrainHeight(uint16_t packed)
{
  return float(packed) * (1.f / 65535.f);
}

template <typename T>
struct Array2D
{
  // Every cell starts out value-initialized, whatever the array held before.
  inline void init(uint32_t sizeX_, uint32_t sizeY_)
  {
    sizeX = sizeX_;
    sizeY = sizeY_;
    storage.assign(size_t(sizeX) * sizeY, T{});
  }

  inline void deinit()
  {
    storage.clear();
    sizeX = 0;
    sizeY = 0;
  }

  inline const T& get(uint32_t x, uint32_t y) const { return storage[x + y * sizeX]; }


  inline void set(uint32_t x, uint32_t y, const T& v) { storage[x + y * sizeX] = v; }

  inline T*       data() { return storage.data(); }
  inline const T* data() const { return storage.data(); }

  uint32_t sizeX = 0;
  uint32_t sizeY = 0;


  std::vector<T> storage;

  // Split into save/load (rather than a symmetric serialize) so the terrain
  // sample array can go through PackedTerrainSample; every other element type
  // keeps the element-wise cereal path.  The packed path writes one contiguous
  // block per chunk instead of three cereal calls per sample; the per-sample
  // calls would otherwise dominate the cache load time.
  static constexpr bool kPacksTerrainSamples = std::is_same_v<T, TerrainSample>;
  // Chunked so neither direction needs a second copy of the whole array.
  static constexpr size_t kPackChunkSamples = 1u << 20;

  template <class Archive>
  void save(Archive& ar) const
  {
    ar(sizeX, sizeY);
    if constexpr(kPacksTerrainSamples)
    {
      const uint64_t count = uint64_t(storage.size());
      ar(count);

      std::vector<PackedTerrainSample> chunk;
      for(uint64_t base = 0; base < count; base += kPackChunkSamples)
      {
        const size_t chunkCount = size_t(std::min<uint64_t>(kPackChunkSamples, count - base));
        chunk.resize(chunkCount);
        for(size_t i = 0; i < chunkCount; ++i)
        {
          const TerrainSample& s = storage[size_t(base) + i];
          chunk[i].height        = quantizeTerrainHeight(s.height);
          chunk[i].terrainType   = uint8_t(s.terrainType);
          chunk[i].attributes    = s.attributes;
        }
        ar(cereal::binary_data(chunk.data(), chunkCount * sizeof(PackedTerrainSample)));
      }
    }
    else
    {
      ar(storage);
    }
  }

  template <class Archive>
  void load(Archive& ar)
  {
    ar(sizeX, sizeY);
    if constexpr(kPacksTerrainSamples)
    {
      uint64_t count = 0;
      ar(count);
      storage.resize(size_t(count));

      std::vector<PackedTerrainSample> chunk;
      for(uint64_t base = 0; base < count; base += kPackChunkSamples)
      {
        const size_t chunkCount = size_t(std::min<uint64_t>(kPackChunkSamples, count - base));
        chunk.resize(chunkCount);
        ar(cereal::binary_data(chunk.data(), chunkCount * sizeof(PackedTerrainSample)));
        for(size_t i = 0; i < chunkCount; ++i)
        {
          TerrainSample& s = storage[size_t(base) + i];
          s.height         = dequantizeTerrainHeight(chunk[i].height);
          s.terrainType    = TerrainType(chunk[i].terrainType);
          s.attributes     = chunk[i].attributes;
          s.materialId     = 0;  // resolved at load, never cached
        }
      }
    }
    else
    {
      ar(storage);
    }
  }
};


// The baked standing-water field, at half the heightmap resolution.  Produced
// by bakeTerrainWaterField() as the last step of createTerrain and serialized
// with the rest of the Terrain, so it is built once per asset rather than on
// every load.
//
// `surface` is the absolute world-space water level and is what the shading
// samples; `depth` is the standing depth derived from it, which is what the
// CPU-side consumers (plant culling, footstep audio) actually want.
struct TerrainWaterField
{
  std::vector<float> surface;  // absolute world-space water level
  std::vector<float> depth;    // meters of standing water; 0 where dry
  uint32_t           width  = 0;
  uint32_t           height = 0;

  bool valid() const
  {
    return width > 0 && height > 0 && depth.size() == size_t(width) * height && surface.size() == depth.size();
  }

  template <class Archive>
  void serialize(Archive& ar)
  {
    ar(surface, depth, width, height);
  }

  // Bilinear lookup in [0,1]^2, matching how the shader samples the same field.
  float sampleAtUv(const std::vector<float>& field, float u, float v) const
  {
    const float   fx  = std::clamp(u, 0.0f, 1.0f) * float(width) - 0.5f;
    const float   fy  = std::clamp(v, 0.0f, 1.0f) * float(height) - 0.5f;
    const int32_t x0  = std::clamp(int32_t(std::floor(fx)), 0, int32_t(width) - 1);
    const int32_t y0  = std::clamp(int32_t(std::floor(fy)), 0, int32_t(height) - 1);
    const int32_t x1  = std::min(x0 + 1, int32_t(width) - 1);
    const int32_t y1  = std::min(y0 + 1, int32_t(height) - 1);
    const float   tx  = std::clamp(fx - float(x0), 0.0f, 1.0f);
    const float   ty  = std::clamp(fy - float(y0), 0.0f, 1.0f);
    const float   d00 = field[size_t(y0) * width + x0];
    const float   d10 = field[size_t(y0) * width + x1];
    const float   d01 = field[size_t(y1) * width + x0];
    const float   d11 = field[size_t(y1) * width + x1];
    return (d00 * (1.0f - tx) + d10 * tx) * (1.0f - ty) + (d01 * (1.0f - tx) + d11 * tx) * ty;
  }

  float depthAtUv(float u, float v) const { return valid() ? sampleAtUv(depth, u, v) : 0.0f; }
};

struct Terrain
{
  Array2D<TerrainSample>                  samples;
  glm::vec2                               size      = {0.f, 0.f};
  float                                   maxHeight = 0.f;
  TerrainCreateInfo                       createInfo;
  std::array<uint32_t, eTerrainTypeCount> samplesPerType = {0};
  TerrainWaterField                       water;
  // Transient (not serialized): false when createTerrain skipped the terrain
  // cache; the forest layout cache then skips its write too.
  bool cacheable = true;

  template <class Archive>
  void serialize(Archive& ar)
  {
    ar(samples, size, maxHeight, createInfo, samplesPerType, water);
  }

  void finalize()
  {
    for(size_t i = 0; i < samples.storage.size(); ++i)
      samplesPerType[samples.storage[i].terrainType]++;
  }

  inline TerrainSample get(float x, float y) const
  {
    x                         = std::max(0.f, std::min(x, float(samples.sizeX - 1)));
    y                         = std::max(0.f, std::min(y, float(samples.sizeY - 1)));
    const TerrainSample& base = samples.data()[uint32_t(x) + uint32_t(y) * samples.sizeX];
    const TerrainSample& baseX1 = samples.data()[std::min(uint32_t(x) + 1, samples.sizeX - 1) + uint32_t(y) * samples.sizeX];
    const TerrainSample& baseY1 = samples.data()[uint32_t(x) + std::min(uint32_t(y) + 1, samples.sizeY - 1) * samples.sizeX];
    const TerrainSample& baseXY1 = samples.data()[std::min(uint32_t(x) + 1, samples.sizeX - 1)
                                                  + std::min(uint32_t(y) + 1, samples.sizeY - 1) * samples.sizeX];
    float                dx      = x - uint32_t(x);
    float                dy      = y - uint32_t(y);
    float h = glm::mix(glm::mix(base.height, baseX1.height, dx), glm::mix(baseY1.height, baseXY1.height, dx), dy);
    return {h, base.terrainType};
  }


  // Meters of standing water at a world XZ, 0 where dry.
  //
  // Ponds are a baked field over ordinary ground, not a terrain type, so
  // anything that wants to know whether it is in water has to ask here rather
  // than look at TerrainSample::terrainType. Same [0,1] UV convention as
  // getFromAbsoluteCoordinates.
  inline float standingWaterDepthAt(float x, float z) const
  {
    if(!water.valid())
      return 0.0f;
    return water.depthAtUv(0.5f + x / size.x, 0.5f + z / size.y);
  }

  // Absolute world-space height of the standing-water surface at a world XZ.
  //
  // Defined everywhere, not only in ponds: the bake fills depressions to a
  // per-basin level, and on dry ground that level sits at or below the terrain.
  // So a caller wanting "the height of the world you cannot pass through" can
  // simply take max(terrainHeight, this) without first testing for water, which
  // is what the fly camera and the aircraft's terrain backstop both do.
  //
  // Returns a large negative number when the terrain has no baked surface
  // field, so that same max() degrades to the terrain height alone.
  inline float standingWaterSurfaceAt(float x, float z) const
  {
    if(!water.valid())
      return -1.0e30f;
    return water.sampleAtUv(water.surface, 0.5f + x / size.x, 0.5f + z / size.y);
  }

  inline TerrainSample getFromAbsoluteCoordinates(float x, float y) const
  {
    float posX = glm::clamp(0.5f + x / size.x, 0.f, 1.f);
    float posZ = glm::clamp(0.5f + y / size.y, 0.f, 1.f);

    // Samples sit at texel centers, as the GPU heightmap fetch and
    // TerrainWaterField::sampleAtUv assume, hence the half-sample shift.
    float terrainX = glm::clamp(posX * float(samples.sizeX) - 0.5f, 0.f, float(samples.sizeX - 1));
    float terrainY = glm::clamp(posZ * float(samples.sizeY) - 0.5f, 0.f, float(samples.sizeY - 1));

    TerrainSample sample = get(terrainX, terrainY);

    sample.height = sample.height * maxHeight;
    return sample;
  }

  // Variant without the half-sample shift: samples at uv * size, so the near
  // edge maps onto the first sample and the far edge is clamped to the last.
  // Plant placement uses it, so plant heights, group bounds and LOD distances
  // stay tied to this mapping.
  inline TerrainSample getFromAbsoluteCoordinatesCornerAligned(float x, float y) const
  {
    float posX = glm::clamp(0.5f + x / size.x, 0.f, 1.f);
    float posZ = glm::clamp(0.5f + y / size.y, 0.f, 1.f);

    float terrainX = glm::clamp(posX * float(samples.sizeX), 0.f, float(samples.sizeX - 1));
    float terrainY = glm::clamp(posZ * float(samples.sizeY), 0.f, float(samples.sizeY - 1));

    TerrainSample sample = get(terrainX, terrainY);

    sample.height = sample.height * maxHeight;
    return sample;
  }
};

// Top-level entry: builds a Terrain from `info`. Picks one of three paths
// (flat debug plane, LAZ point cloud, map-spec heightmap) based on what is set
// in TerrainCreateInfo. Returns false if none of them could produce a terrain.
bool createTerrain(const TerrainCreateInfo& info, Terrain& terrain);


inline void destroyTerrain(Terrain& terrain)
{
  terrain = {};
}

// Number of TILE_SIZE-cell coarse tiles needed to cover `terrain` when its
// sample grid is subsampled by `stride`.  The runtime terrain triangles come
// from the tessellation-table templates, so no tile mesh is built on the host.
glm::uvec2 computeTerrainTileCount(const Terrain& terrain, uint32_t stride);

std::string getTerrainAssetCacheFileName(const TerrainCreateInfo& info);
// Bakes terrain.water from the sample heights and their TERRAIN_ATTR_WET bit.
// Called by createTerrain after the heights are quantized and before the cache
// is written; see the long comment in terrain_water_bake.cpp.
void bakeTerrainWaterField(Terrain& terrain, uint32_t numThreads);
// Hash of the bake's tuning constants, mixed into the asset cache key so that
// changing one invalidates the cached field.
uint64_t terrainWaterBakeParameterHash();
bool     loadTerrainAssetCache(const TerrainCreateInfo& info, Terrain* terrain);
void     saveTerrainAssetCache(const Terrain* terrain);
void     setTerrainAssetCachePath(const std::filesystem::path& path);

}  // namespace terraingen