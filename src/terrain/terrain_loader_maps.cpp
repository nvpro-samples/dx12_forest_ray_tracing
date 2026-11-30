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

// Image-based heightmap loader. Reads the heightmap path declared in
// TerrainCreateInfo::mapSpec and turns it into a Terrain.
//
// Coordinate-system assumptions:
//   - Source image: pixel (0,0) is top-left in image space and is copied
//     row-for-row into terrain.samples (image row 0 -> sample row 0); no flip
//     is applied here. The origin is centered (offset -size/2) by the runtime,
//     not here.
//   - Heights: HeightMapFormat::eNormalized takes the decoded values as [0,1]
//     heights over a 1 m range (maxHeightOverride, settable from code only,
//     replaces it); an EXR height map in meters (format "exr") gives real relief.
//     eExrRaw treats the EXR values as meters, min/max-normalizes them and
//     stores the range in terrain.maxHeight (unless maxHeightOverride is set).
//   - Albedo, attribute and vegetation density maps are read in the same image
//     space and nearest-neighbor resampled to the heightmap resolution.
//   - The normal map (mapSpec.normalMap / normalSpace) is not read here; the
//     runtime terrain textures consume it directly (terrain_dx12_maps.cpp).

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <limits>
#include <queue>
#include <string>
#include <thread>
#include <vector>

#include "terrain_loader.hpp"
#include "nvutils/file_operations.hpp"
#include "nvutils/logger.hpp"

#include <stb_image.h>
#include "tinyexr.h"

namespace terraingen {

bool loadImage(const std::string& path, uint32_t channels, bool allow16Bit, ImageData& out)
{
  int32_t w            = 0;
  int32_t h            = 0;
  int32_t fileChannels = 0;

  out          = {};
  out.channels = channels;

  if(allow16Bit && stbi_is_16_bit(path.c_str()))
  {
    uint16_t* data = stbi_load_16(path.c_str(), &w, &h, &fileChannels, static_cast<int32_t>(channels));
    if(!data)
      return false;
    out.width  = static_cast<uint32_t>(w);
    out.height = static_cast<uint32_t>(h);
    out.is16   = true;
    out.data16.assign(data, data + size_t(out.width) * out.height * channels);
    stbi_image_free(data);
    return true;
  }

  stbi_uc* data = stbi_load(path.c_str(), &w, &h, &fileChannels, static_cast<int32_t>(channels));
  if(!data)
    return false;
  out.width  = static_cast<uint32_t>(w);
  out.height = static_cast<uint32_t>(h);
  out.is16   = false;
  out.data8.assign(data, data + size_t(out.width) * out.height * channels);
  stbi_image_free(data);
  return true;
}

// Lower-case with all whitespace removed: the form the attribute-map meaning
// and channel-order strings are matched in.
static std::string normalizeMeaning(std::string value)
{
  value = scene::toLowerCopy(value);
  value.erase(std::remove_if(value.begin(), value.end(), [](unsigned char c) { return std::isspace(c) != 0; }), value.end());
  return value;
}

static bool isExrFile(const std::string& path)
{
  std::filesystem::path p(path);
  return scene::toLowerCopy(p.extension().string()) == ".exr";
}

// Loads an EXR heightmap. tinyexr requires the layer name up front, so when
// the file uses non-default layers we first probe with EXRLayers, then re-read
// picking the first layer. minHeight / maxHeight come back as raw image values
// in meters; the caller is responsible for re-normalizing into Terrain space.
static bool loadExrHeightMap(const std::string& path, std::vector<float>& outHeights, uint32_t& width, uint32_t& height, float& minHeight, float& maxHeight)
{
  float*      rgba              = nullptr;
  int32_t     w                 = 0;
  int32_t     h                 = 0;
  const char* err               = nullptr;
  int32_t     requestedChannels = 0;
  // tinyexr opens files by UTF-8 name on Windows; map paths are native narrow strings.
  const std::string exrPath = nvutils::utf8FromPath(std::filesystem::path(path));
  int32_t           ret     = LoadEXRWithLayer(&rgba, &w, &h, exrPath.c_str(), nullptr, &err, &requestedChannels);

  if(ret == TINYEXR_ERROR_LAYER_NOT_FOUND)
  {
    if(err)
    {
      LOGW("EXR height map requires layer name: %s\n", err);
      FreeEXRErrorMessage(err);
      err = nullptr;
    }

    const char** layerNames = nullptr;
    int32_t      layerCount = 0;
    const char*  layerErr   = nullptr;
    int32_t      layerRet   = EXRLayers(exrPath.c_str(), &layerNames, &layerCount, &layerErr);

    if(layerRet == TINYEXR_SUCCESS && layerCount > 0)
    {
      const char* selectedLayer = layerNames[0];
      LOGI("Using EXR layer '%s' for height map '%s'\n", selectedLayer, path.c_str());
      ret = LoadEXRWithLayer(&rgba, &w, &h, exrPath.c_str(), selectedLayer, &err, &requestedChannels);
    }
    else if(layerErr)
    {
      LOGE("Failed to query EXR layers for '%s': %s\n", path.c_str(), layerErr);
      FreeEXRErrorMessage(layerErr);
    }

    if(layerNames)
    {
      for(int32_t i = 0; i < layerCount; ++i)
      {
        free(const_cast<char*>(layerNames[i]));
      }
      free(layerNames);
    }
  }

  if(ret != TINYEXR_SUCCESS)
  {
    if(err)
    {
      LOGE("Failed to load EXR height map '%s': %s\n", path.c_str(), err);
      FreeEXRErrorMessage(err);
    }
    else
    {
      LOGE("Failed to load EXR height map '%s'\n", path.c_str());
    }
    return false;
  }

  width  = static_cast<uint32_t>(w);
  height = static_cast<uint32_t>(h);
  const size_t pixelCount = size_t(width) * size_t(height);
  outHeights.resize(pixelCount);

  minHeight = std::numeric_limits<float>::max();
  maxHeight = std::numeric_limits<float>::lowest();

  // Non-finite (no-data) pixels take the lowest finite height and stay out of the
  // range, so they neither dig pits nor stretch the normalization.
  for(size_t i = 0; i < pixelCount; ++i)
  {
    const float value = rgba[i * 4 + 0];
    if(std::isfinite(value))
    {
      minHeight = std::min(minHeight, value);
      maxHeight = std::max(maxHeight, value);
    }
  }
  if(minHeight > maxHeight)
  {
    minHeight = 0.0f;
    maxHeight = 0.0f;
  }
  for(size_t i = 0; i < pixelCount; ++i)
  {
    const float value = rgba[i * 4 + 0];
    outHeights[i]     = std::isfinite(value) ? value : minHeight;
  }

  free(rgba);
  return true;
}

// Grayscale 8- or 16-bit image as [0,1] floats (heightmaps, density maps).
static bool loadGrayscaleHeightMap(const std::string& path, std::vector<float>& outHeights, uint32_t& width, uint32_t& height)
{
  ImageData image;
  if(!loadImage(path, 1, /*allow16Bit=*/true, image))
  {
    LOGE("Failed to load height map '%s': %s\n", path.c_str(), stbi_failure_reason());
    return false;
  }

  width  = image.width;
  height = image.height;
  const size_t pixelCount = size_t(width) * size_t(height);
  outHeights.resize(pixelCount);
  for(size_t i = 0; i < pixelCount; ++i)
  {
    outHeights[i] = image.channelAsFloat(i);
  }

  return true;
}

// RGBA attribute map plus the source-channel permutation from the spec's
// channelOrder string.
struct AttributeMapData : ImageData
{
  std::array<uint32_t, 4> channelMap = {0, 1, 2, 3};
};

static std::array<uint32_t, 4> makeChannelMap(std::string order)
{
  order = normalizeMeaning(order);

  if(order == "bgra" || order == "bgr")
  {
    return {2, 1, 0, 3};
  }
  if(order == "argb")
  {
    return {1, 2, 3, 0};
  }
  if(order == "abgr")
  {
    return {3, 2, 1, 0};
  }
  if(!order.empty() && order != "rgba" && order != "rgb")
    LOGW("Terrain maps: unknown channel order '%s', reading the map as rgba\n", order.c_str());

  return {0, 1, 2, 3};
}

static bool loadAttributeMap(const std::string& path, const std::string& channelOrder, AttributeMapData& outData)
{
  if(!loadImage(path, 4, /*allow16Bit=*/true, outData))
  {
    LOGE("Failed to load attribute map '%s': %s\n", path.c_str(), stbi_failure_reason());
    return false;
  }

  if(outData.width == 0 || outData.height == 0)
  {
    LOGE("Invalid attribute map size for '%s'\n", path.c_str());
    return false;
  }

  outData.channelMap = makeChannelMap(channelOrder);
  return true;
}

static float readAttributeChannel(const AttributeMapData& map, uint32_t x, uint32_t y, uint32_t channel)
{
  uint32_t mappedChannel = map.channelMap[std::min(channel, 3u)];
  x                      = std::min(x, map.width - 1);
  y                      = std::min(y, map.height - 1);
  size_t idx             = (size_t(y) * map.width + x) * 4 + mappedChannel;
  return map.channelAsFloat(idx);
}

// RGB albedo map, 8 or 16 bit.
static bool loadAlbedoMap(const std::string& path, ImageData& outData)
{
  if(!loadImage(path, 3, /*allow16Bit=*/true, outData))
  {
    LOGE("Failed to load albedo map '%s': %s\n", path.c_str(), stbi_failure_reason());
    return false;
  }

  if(outData.width == 0 || outData.height == 0)
  {
    LOGE("Invalid albedo map size for '%s'\n", path.c_str());
    return false;
  }

  return true;
}

static std::array<float, 3> readAlbedoColor(const ImageData& map, uint32_t x, uint32_t y)
{
  x            = std::min(x, map.width - 1);
  y            = std::min(y, map.height - 1);
  size_t idx   = (size_t(y) * map.width + x) * 3;
  return {map.channelAsFloat(idx + 0), map.channelAsFloat(idx + 1), map.channelAsFloat(idx + 2)};
}

namespace {

// Semantic role for a single attribute-map channel. Drives both the
// classification pass (water / trail / rock / snow override the existing
// terrain type when above threshold) and the per-cell attribute flags
// (wet / damaged / dirty are OR'd into TerrainSample::attributes).
enum class ChannelKind : uint8_t
{
  eNone,
  eWater,
  eTrail,
  eVegetation,
  eRock,
  eSnow,
  eWet,
  eDamaged,
  eDirty,
  eCount
};

// Per-attribute-map view used by the classification passes. `map` aliases an
// AttributeMapData owned by applyAttributeMaps, so an AttributeMapInfo must not
// outlive the `maps` vector it was built from.
struct AttributeMapInfo
{
  const AttributeMapData* map = nullptr;
  std::array<ChannelKind, 4> channelKinds = {ChannelKind::eNone, ChannelKind::eNone, ChannelKind::eNone, ChannelKind::eNone};
  float    threshold = 0.0f;
  uint32_t width     = 0;
  uint32_t height    = 0;
  bool     valid     = false;
};

// Resampled grayscale density map (one per vegetation level: low, medium,
// high). `loaded` is false when no path was provided or the image failed
// to decode; sampleDensityMap returns 0 in that case.
struct DensityMapData
{
  std::vector<float> values;
  uint32_t           width  = 0;
  uint32_t           height = 0;
  bool               loaded = false;
};

// State threaded through every loadMapTerrain phase. Holds references to
// the input/output objects plus the per-cell water mask and the cell-size
// scale that downstream phases need. Members get filled in incrementally
// as phases complete.
struct MapLoadContext
{
  const TerrainCreateInfo& info;
  Terrain&                 terrain;
  uint32_t                 width  = 0;
  uint32_t                 height = 0;
  // Worker count for the per-row parallel passes.
  uint32_t numThreads = 1;
  // Per-cell raw water-attribute value (0 when no water info is present).
  // Zero-filled by loadMapTerrain, refreshed by applyAttributeMaps, then read
  // by flattenWaterBodies to decide which cells participate in a water-body
  // component.
  std::vector<float> waterValues;
  // Largest threshold among any water-tagged channel across all attribute
  // maps; cells with waterValues <= this do not flatten.
  float effectiveWaterThreshold = 0.0f;
  // World-space cell size in meters, derived from terrain.size and
  // (width, height) once the heightmap has been loaded.
  float cellSize = 1.0f;
};

// Inputs for classifyAttributeMapsRow. All container references must
// outlive every worker thread that consumes this context. Only `terrain`
// and `waterValues` are written to; everything else is read-only.
struct AttributeClassifyContext
{
  const TerrainCreateInfo&             info;
  Terrain&                             terrain;
  uint32_t                             width;
  uint32_t                             height;
  const std::vector<AttributeMapInfo>& mapInfos;
  const ImageData&                     albedoMap;
  bool                                 hasAlbedoMap;
  float                                maxVegDensity;
  std::vector<float>&                  waterValues;
};

// Inputs for applySeparateDensityMapsRow. Only `terrain.samples` is
// written to.
struct DensityClassifyContext
{
  Terrain&              terrain;
  uint32_t              width;
  uint32_t              height;
  const DensityMapData& low;
  const DensityMapData& medium;
  const DensityMapData& high;
};

// Maps a free-form attribute meaning string ("water", "Vegetation Density",
// "trail" ...) onto its ChannelKind. Returns eNone for anything we don't
// recognize (those channels are silently ignored during classification).
static ChannelKind classifyMeaning(const std::string& raw)
{
  if(raw.empty())
    return ChannelKind::eNone;
  std::string meaning = normalizeMeaning(raw);
  if(meaning == "water")
    return ChannelKind::eWater;
  if(meaning == "trail" || meaning == "trails" || meaning == "road" || meaning == "roads")
    return ChannelKind::eTrail;
  if(meaning == "vegetation" || meaning == "vegetationdensity" || meaning == "veg" || meaning == "vegdensity")
    return ChannelKind::eVegetation;
  if(meaning == "rock" || meaning == "rocks" || meaning == "rocky" || meaning == "stone")
    return ChannelKind::eRock;
  if(meaning == "snow" || meaning == "snowy" || meaning == "ice" || meaning == "icy" || meaning == "frost")
    return ChannelKind::eSnow;
  if(meaning == "wet" || meaning == "wetness" || meaning == "moisture")
    return ChannelKind::eWet;
  if(meaning == "damaged" || meaning == "damage")
    return ChannelKind::eDamaged;
  if(meaning == "dirty" || meaning == "dirt" || meaning == "mud" || meaning == "muddy")
    return ChannelKind::eDirty;
  return ChannelKind::eNone;
}

// Human-readable name for a ChannelKind, used by the diagnostic logging in
// buildAttributeMapInfos.
static const char* channelKindName(ChannelKind kind)
{
  switch(kind)
  {
    case ChannelKind::eWater:
      return "water";
    case ChannelKind::eTrail:
      return "trail";
    case ChannelKind::eVegetation:
      return "vegetation";
    case ChannelKind::eRock:
      return "rock";
    case ChannelKind::eSnow:
      return "snow";
    case ChannelKind::eWet:
      return "wet";
    case ChannelKind::eDamaged:
      return "damaged";
    case ChannelKind::eDirty:
      return "dirty";
    default:
      return "none";
  }
}

// Loads a grayscale density map from `path` into `out`. No-op when `path`
// is empty; logs an error and leaves `out.loaded` == false when the file
// is missing or fails to decode.
static void loadDensityMap(const std::string& path, DensityMapData& out)
{
  if(path.empty())
    return;
  if(!std::filesystem::exists(path))
  {
    LOGE("Vegetation density map file does not exist: %s\n", path.c_str());
    return;
  }
  out.loaded = loadGrayscaleHeightMap(path, out.values, out.width, out.height);
  if(out.loaded)
    LOGI("Loaded vegetation density map: %s (%ux%u)\n", path.c_str(), out.width, out.height);
}

// Nearest-neighbor sample of a density map at terrain-grid coordinates.
// Returns 0 for a non-loaded map (the cell receives no contribution).
static float sampleDensityMap(const DensityMapData& map, uint32_t x, uint32_t y, uint32_t terrainW, uint32_t terrainH)
{
  if(!map.loaded)
    return 0.0f;
  uint32_t sx = x * map.width / terrainW;
  uint32_t sy = y * map.height / terrainH;
  sx          = std::min(sx, map.width - 1);
  sy          = std::min(sy, map.height - 1);
  return map.values[sx + sy * map.width];
}

// Pre-pass that computes the maximum vegetation channel value across the
// whole heightmap. The classification pass divides each cell's vegetation
// value by this so densities normalize to [0,1]. Which channels count as
// vegetation comes from the AttributeMapInfo built by buildAttributeMapInfos.
static float computeMaxVegetationDensity(const std::vector<AttributeMapInfo>& mapInfos, uint32_t width, uint32_t height)
{
  float maxVegDensity = 0.0f;
  for(uint32_t y = 0; y < height; ++y)
  {
    for(uint32_t x = 0; x < width; ++x)
    {
      float vegValue = 0.0f;

      for(const AttributeMapInfo& mapInfo : mapInfos)
      {
        if(!mapInfo.valid)
          continue;

        uint32_t sampleX = x * mapInfo.width / width;
        uint32_t sampleY = y * mapInfo.height / height;

        for(uint32_t channel = 0; channel < 4; ++channel)
        {
          if(mapInfo.channelKinds[channel] != ChannelKind::eVegetation)
            continue;

          float value = readAttributeChannel(*mapInfo.map, sampleX, sampleY, channel);
          vegValue    = std::max(vegValue, value);
        }
      }

      maxVegDensity = std::max(maxVegDensity, vegValue);
    }
  }
  return maxVegDensity;
}

// Builds the per-map AttributeMapInfo lookup used by the classification
// passes. Each entry's `map` pointer aliases the corresponding entry in
// `maps`, so the returned vector must not outlive `maps`. When a map has no
// explicit channel meanings its green channel is treated as vegetation. Also
// logs the channel mapping for every loaded map so users can spot
// misconfigurations.
static std::vector<AttributeMapInfo> buildAttributeMapInfos(const TerrainCreateInfo& info, const std::vector<AttributeMapData>& maps)
{
  std::vector<AttributeMapInfo> mapInfos;
  mapInfos.reserve(maps.size());

  for(size_t mapIndex = 0; mapIndex < info.mapSpec.attributeMaps.size(); ++mapIndex)
  {
    const TerrainAttributeMapSpec& spec = info.mapSpec.attributeMaps[mapIndex];
    const AttributeMapData&        map  = maps[mapIndex];

    AttributeMapInfo infoEntry{};
    infoEntry.map       = &map;
    infoEntry.width     = map.width;
    infoEntry.height    = map.height;
    infoEntry.valid     = map.width > 0 && map.height > 0;
    infoEntry.threshold = spec.threshold;

    std::array<std::string, 4> meanings = spec.channelMeaning;
    bool                       allEmpty = true;
    for(const std::string& meaning : meanings)
    {
      if(!meaning.empty())
      {
        allEmpty = false;
        break;
      }
    }
    if(allEmpty)
    {
      meanings[1] = "vegetation";
    }

    for(uint32_t channel = 0; channel < 4; ++channel)
    {
      infoEntry.channelKinds[channel] = classifyMeaning(meanings[channel]);
    }

    if(infoEntry.valid)
    {
      const char* channelNames[] = {"R", "G", "B", "A"};
      LOGI("Attribute map %zu: '%s' (%ux%u)\n", mapIndex, spec.path.c_str(), map.width, map.height);
      for(uint32_t ch = 0; ch < 4; ++ch)
      {
        if(infoEntry.channelKinds[ch] != ChannelKind::eNone)
        {
          LOGI("  Channel %s -> %s\n", channelNames[ch], channelKindName(infoEntry.channelKinds[ch]));
        }
      }
    }

    mapInfos.push_back(infoEntry);
  }

  return mapInfos;
}

// Parallel attribute-map classification for one row.
// Reads the existing TerrainSample at each cell, evaluates every attribute
// map's channels at that cell, then writes back the updated sample plus
// the per-cell raw water value. The override priority is
// water > trail > rock > snow > vegetation; cells that none of those
// override fall through to the density / luma-based vegetation classifier.
static void classifyAttributeMapsRow(const AttributeClassifyContext& ctx, uint32_t y)
{
  for(uint32_t x = 0; x < ctx.width; ++x)
  {
    // Per-ChannelKind maximum over every map channel tagged with that kind.
    std::array<float, size_t(ChannelKind::eCount)> channelMax{};
    std::array<float, 3>                           albedoColor = {1.0f, 1.0f, 1.0f};
    float                                          threshold   = 0.0f;

    for(const AttributeMapInfo& mapInfo : ctx.mapInfos)
    {
      if(!mapInfo.valid)
        continue;

      const AttributeMapData& map     = *mapInfo.map;
      uint32_t                sampleX = x * mapInfo.width / ctx.width;
      uint32_t                sampleY = y * mapInfo.height / ctx.height;

      for(uint32_t channel = 0; channel < 4; ++channel)
      {
        ChannelKind kind = mapInfo.channelKinds[channel];
        if(kind == ChannelKind::eNone)
          continue;

        float  value    = readAttributeChannel(map, sampleX, sampleY, channel);
        float& maxValue = channelMax[size_t(kind)];
        maxValue        = std::max(maxValue, value);

        // Only the label-altering kinds carry the map's threshold.
        if(kind == ChannelKind::eWater || kind == ChannelKind::eTrail || kind == ChannelKind::eRock || kind == ChannelKind::eSnow)
          threshold = std::max(threshold, mapInfo.threshold);
      }
    }

    const float waterValue   = channelMax[size_t(ChannelKind::eWater)];
    const float vegValue     = channelMax[size_t(ChannelKind::eVegetation)];
    const float trailValue   = channelMax[size_t(ChannelKind::eTrail)];
    const float rockValue    = channelMax[size_t(ChannelKind::eRock)];
    const float snowValue    = channelMax[size_t(ChannelKind::eSnow)];
    const float wetValue     = channelMax[size_t(ChannelKind::eWet)];
    const float damagedValue = channelMax[size_t(ChannelKind::eDamaged)];
    const float dirtyValue   = channelMax[size_t(ChannelKind::eDirty)];

    // Every cell arrives here as eHighVegetation (populateInitialSamples);
    // the branches below are the only classification it receives.
    TerrainSample sample = ctx.terrain.samples.get(x, y);
    if(ctx.hasAlbedoMap)
    {
      uint32_t albedoX = x * ctx.albedoMap.width / ctx.width;
      uint32_t albedoY = y * ctx.albedoMap.height / ctx.height;
      albedoColor      = readAlbedoColor(ctx.albedoMap, albedoX, albedoY);
    }
    float albedoLuma    = 0.2126f * albedoColor[0] + 0.7152f * albedoColor[1] + 0.0722f * albedoColor[2];
    float normalizedVeg = ctx.maxVegDensity > 0.0f ? (vegValue / ctx.maxVegDensity) : 0.0f;
    if(waterValue > threshold)
    {
      sample.terrainType = eWater;
    }
    else if(trailValue > threshold)
    {
      sample.terrainType = eRoad;
    }
    else if(rockValue > threshold)
    {
      sample.terrainType = eRock;
    }
    else if(snowValue > threshold)
    {
      sample.terrainType = eSnow;
    }
    else
    {
      float densityScaled = normalizedVeg * ctx.info.mapSpec.vegetationDensityScale;
      if(densityScaled > ctx.info.mapSpec.vegetationDensityThreshold)
      {
        // The channel decreases with plant height: its highest values are bare
        // ground and its lowest high vegetation.
        if(normalizedVeg > 0.9f)
          sample.terrainType = eGroundWithoutVegetation;
        else if(normalizedVeg > 0.7f)
          sample.terrainType = eLowVegetation;
        else if(normalizedVeg > 0.3f)
          sample.terrainType = eMediumVegetation;
        else
          sample.terrainType = eHighVegetation;
        // Refine the density-based class by albedo luminance only when an
        // albedo map is present. Without this guard a missing albedo map
        // leaves albedoLuma constant and collapses every vegetated cell to a
        // single class; the density classification above (including the >0.9
        // bare-ground rule) is authoritative in that case.
        if(ctx.hasAlbedoMap)
        {
          float highLumaThreshold =
              std::min(ctx.info.mapSpec.vegetationHighLumaThreshold, ctx.info.mapSpec.vegetationMediumLumaThreshold);
          float mediumLumaThreshold =
              std::max(ctx.info.mapSpec.vegetationHighLumaThreshold, ctx.info.mapSpec.vegetationMediumLumaThreshold);

          if(albedoLuma < highLumaThreshold)
            sample.terrainType = eHighVegetation;
          else if(albedoLuma < mediumLumaThreshold)
            sample.terrainType = eMediumVegetation;
          else
            sample.terrainType = eLowVegetation;
        }
      }
    }
    sample.attributes = TERRAIN_ATTR_NONE;
    if(wetValue > 0.5f)
      sample.attributes |= TERRAIN_ATTR_WET;
    if(damagedValue > 0.5f)
      sample.attributes |= TERRAIN_ATTR_DAMAGED;
    if(dirtyValue > 0.5f)
      sample.attributes |= TERRAIN_ATTR_DIRTY;
    ctx.terrain.samples.set(x, y, sample);
    ctx.waterValues[x + y * ctx.width] = waterValue;
  }
}

// Parallel separate-vegetation-density override for one row. Skips cells
// whose terrain type is one of {eWater, eSnow, eRock, eRoad}; those are
// considered fixed by upstream attribute maps. When all three density values
// at a cell are zero the existing terrain type is left untouched. Priority
// is high > medium > low.
static void applySeparateDensityMapsRow(const DensityClassifyContext& ctx, uint32_t y)
{
  for(uint32_t x = 0; x < ctx.width; ++x)
  {
    TerrainType curType = ctx.terrain.samples.get(x, y).terrainType;
    if(curType == eWater || curType == eSnow || curType == eRock || curType == eRoad)
      continue;

    float lowVal  = sampleDensityMap(ctx.low, x, y, ctx.width, ctx.height);
    float medVal  = sampleDensityMap(ctx.medium, x, y, ctx.width, ctx.height);
    float highVal = sampleDensityMap(ctx.high, x, y, ctx.width, ctx.height);

    TerrainType newType;
    if(highVal > 0.0f)
      newType = eHighVegetation;
    else if(medVal > 0.0f)
      newType = eMediumVegetation;
    else if(lowVal > 0.0f)
      newType = eLowVegetation;
    else
      continue;

    TerrainSample sample = ctx.terrain.samples.get(x, y);
    sample.terrainType   = newType;
    ctx.terrain.samples.set(x, y, sample);
  }
}

// --- Step 1: load + normalize the heightmap ---
// Decodes the heightmap from disk (PNG/JPG via stb_image, EXR via tinyexr),
// validates it, sets terrain.samples extents / terrain.size /
// terrain.maxHeight, and renormalizes EXR values into [0,1] when needed.
// Also derives ctx.cellSize. Returns the normalized [0,1] heights via
// `outNormalizedHeights`. Returns false on any decode/validation failure.
static bool loadAndNormalizeHeightMap(MapLoadContext& ctx, std::vector<float>& outNormalizedHeights)
{
  const TerrainCreateInfo& info       = ctx.info;
  const std::string&       heightPath = info.mapSpec.heightMap;

  if(!std::filesystem::exists(heightPath))
  {
    LOGE("Height map file does not exist: %s\n", heightPath.c_str());
    return false;
  }

  uint32_t width     = 0;
  uint32_t height    = 0;
  float    minHeight = 0.0f;
  float    maxHeight = 1.0f;

  const bool isExr = isExrFile(heightPath);
  if(info.mapSpec.heightFormat == HeightMapFormat::eExrRaw && !isExr)
  {
    LOGE("Height map format set to EXR but file is not .exr: %s\n", heightPath.c_str());
    return false;
  }

  if(isExr)
  {
    if(!loadExrHeightMap(heightPath, outNormalizedHeights, width, height, minHeight, maxHeight))
      return false;
  }
  else
  {
    if(!loadGrayscaleHeightMap(heightPath, outNormalizedHeights, width, height))
      return false;
    minHeight = 0.0f;
    maxHeight = 1.0f;
  }

  if(width == 0 || height == 0)
  {
    LOGE("Invalid height map size for '%s'\n", heightPath.c_str());
    return false;
  }
  if(float(width) > kMaxTerrainSamplesPerAxis || float(height) > kMaxTerrainSamplesPerAxis)
  {
    LOGE("Height map '%s' is %ux%u; at most %g samples per axis are supported, downscale the map\n", heightPath.c_str(),
         width, height, kMaxTerrainSamplesPerAxis);
    return false;
  }

  float heightRange = maxHeight - minHeight;
  if(heightRange <= 0.0f || !std::isfinite(heightRange))
    heightRange = 1.0f;

  const bool normalizeExr = info.mapSpec.heightFormat == HeightMapFormat::eExrRaw;

  ctx.terrain.samples.init(width, height);

  glm::vec2 targetSize = info.targetSizeOverride;
  if(targetSize.x <= 0.f || targetSize.y <= 0.f)
  {
    targetSize = glm::vec2(float(width), float(height));
  }
  ctx.terrain.size = targetSize;

  if(info.maxHeightOverride > 0.f)
  {
    ctx.terrain.maxHeight = info.maxHeightOverride;
  }
  else
  {
    if(!normalizeExr)
      LOGW("Normalized height map: the relief spans 1 m; use an EXR height map in meters for real relief\n");
    ctx.terrain.maxHeight = normalizeExr ? heightRange : 1.0f;
  }

  if(normalizeExr)
  {
    for(uint32_t y = 0; y < height; ++y)
    {
      for(uint32_t x = 0; x < width; ++x)
      {
        uint32_t idx              = x + y * width;
        float    value            = outNormalizedHeights[idx];
        float    normalized       = ((value - minHeight) / heightRange);
        outNormalizedHeights[idx] = std::clamp(normalized, 0.0f, 1.0f);
      }
    }
  }

  ctx.width  = width;
  ctx.height = height;

  float cellSize = std::max(ctx.terrain.size.x / float(width), ctx.terrain.size.y / float(height));
  if(cellSize <= 0.0f || !std::isfinite(cellSize))
    cellSize = 1.0f;
  ctx.cellSize = cellSize;

  return true;
}

// --- Step 2: 5x5 median filter (parallel) ---
// Smooths spike noise out of the raw heights so downstream slope-based
// classification doesn't see one-pixel cliffs.
static void applyMedianFilterPass(MapLoadContext& ctx, const std::vector<float>& src, std::vector<float>& dst)
{
  LOGI("Applying 5x5 median filter to height map with %u thread(s)\n", ctx.numThreads);
  medianFilter5x5(ctx.width, ctx.height, src.data(), dst.data(), ctx.numThreads);
}

// --- Step 3: write filtered heights into terrain.samples ---
// Every cell starts as high vegetation; the attribute-map pass below refines
// the classification per cell.
static void populateInitialSamples(MapLoadContext& ctx, const std::vector<float>& filteredHeights)
{
  for(uint32_t y = 0; y < ctx.height; ++y)
  {
    for(uint32_t x = 0; x < ctx.width; ++x)
    {
      uint32_t idx        = x + y * ctx.width;
      float    normalized = filteredHeights[idx];
      ctx.terrain.samples.set(x, y, {normalized, eHighVegetation});
    }
  }
}

// --- Step 4: attribute-map driven classification ---
// Loads the optional albedo map and every attribute map declared in the
// spec, derives the AttributeMapInfo lookup, then runs
// classifyAttributeMapsRow in parallel. Also computes
// ctx.effectiveWaterThreshold for use by the water flattening phase.
static void applyAttributeMaps(MapLoadContext& ctx)
{
  const TerrainCreateInfo& info = ctx.info;

  ImageData  albedoMap{};
  const bool hasAlbedoMap = !info.mapSpec.albedoMap.empty() && loadAlbedoMap(info.mapSpec.albedoMap, albedoMap);

  std::vector<AttributeMapData> maps(info.mapSpec.attributeMaps.size());
  for(size_t i = 0; i < info.mapSpec.attributeMaps.size(); ++i)
  {
    const TerrainAttributeMapSpec& spec = info.mapSpec.attributeMaps[i];
    if(!spec.path.empty())
    {
      loadAttributeMap(spec.path, spec.channelOrder, maps[i]);
    }
  }

  const std::vector<AttributeMapInfo> mapInfos      = buildAttributeMapInfos(info, maps);
  const float                         maxVegDensity = computeMaxVegetationDensity(mapInfos, ctx.width, ctx.height);

  for(const AttributeMapInfo& mi : mapInfos)
  {
    if(!mi.valid)
      continue;
    for(uint32_t ch = 0; ch < 4; ++ch)
    {
      if(mi.channelKinds[ch] == ChannelKind::eWater)
        ctx.effectiveWaterThreshold = std::max(ctx.effectiveWaterThreshold, mi.threshold);
    }
  }

  LOGI("Attribute map pass using %u thread(s)\n", ctx.numThreads);

  AttributeClassifyContext rowCtx{info,      ctx.terrain,  ctx.width,     ctx.height,     mapInfos,
                                  albedoMap, hasAlbedoMap, maxVegDensity, ctx.waterValues};

  forEachRowParallel(ctx.height, ctx.numThreads, [&rowCtx](uint32_t y) { classifyAttributeMapsRow(rowCtx, y); });
}

// --- Step 5: separate per-vegetation-level density maps ---
// Optional override path: when the spec provides explicit low/medium/high
// vegetation density maps, they win over the threshold/luma classification
// from step 4. Skips classified-fixed cells (water/snow/rock/road).
static void applySeparateVegetationDensityMaps(MapLoadContext& ctx)
{
  const TerrainMapSpec& spec = ctx.info.mapSpec;

  DensityMapData lowDensity, medDensity, highDensity;
  loadDensityMap(spec.lowVegetationDensityMap, lowDensity);
  loadDensityMap(spec.mediumVegetationDensityMap, medDensity);
  loadDensityMap(spec.highVegetationDensityMap, highDensity);

  if(!lowDensity.loaded && !medDensity.loaded && !highDensity.loaded)
    return;

  LOGI("Separate vegetation density map pass using %u thread(s)\n", ctx.numThreads);

  DensityClassifyContext rowCtx{ctx.terrain, ctx.width, ctx.height, lowDensity, medDensity, highDensity};

  forEachRowParallel(ctx.height, ctx.numThreads, [&rowCtx](uint32_t y) { applySeparateDensityMapsRow(rowCtx, y); });
}

// --- Step 6: rockify steep cells, then drop tiny rock clusters ---
// Marks any non-water cell whose 8-neighbor slope exceeds 60 degrees as
// rock, except cells already classified as ground / snow / road, which are
// authored channels that must survive. Then runs a connected-component sweep
// and reverts rock clusters smaller than ~4 m^2 back to their pre-rockification
// type so we don't end up with isolated rock pixels in flat regions.
static void rockifySteepCells(MapLoadContext& ctx)
{
  const uint32_t width    = ctx.width;
  const uint32_t height   = ctx.height;
  const float    cellSize = ctx.cellSize;

  Terrain& terrain      = ctx.terrain;
  float    heightScale  = std::max(terrain.maxHeight, 0.0f);
  float    slopeTangent = kRockSlopeTangent;
  uint32_t rockified    = 0;

  std::vector<TerrainType> preRockTypes(width * height);
  for(uint32_t y = 0; y < height; ++y)
  {
    for(uint32_t x = 0; x < width; ++x)
    {
      preRockTypes[x + y * width] = terrain.samples.get(x, y).terrainType;
    }
  }

  for(uint32_t y = 0; y < height; ++y)
  {
    for(uint32_t x = 0; x < width; ++x)
    {
      TerrainSample sample = terrain.samples.get(x, y);
      if(sample.terrainType == eWater)
        continue;

      const float maxSlope = maxNeighborSlope(terrain, x, y, cellSize, heightScale);

      if(maxSlope > slopeTangent && sample.terrainType != eGroundWithoutVegetation && sample.terrainType != eSnow
         && sample.terrainType != eRoad)
      {
        sample.terrainType = eRock;
        terrain.samples.set(x, y, sample);
        rockified++;
      }
    }
  }

  const float minRockClusterAreaMeters = 4.0f;
  uint32_t    minRockClusterCells = static_cast<uint32_t>(std::ceil(minRockClusterAreaMeters / (cellSize * cellSize)));
  minRockClusterCells             = std::max(4u, minRockClusterCells);

  std::vector<uint8_t>  visited(width * height, 0);
  std::vector<uint32_t> cluster;
  cluster.reserve(minRockClusterCells * 2);
  uint32_t removedRocks = 0;

  // BFS frontier helper: enqueue (nx, ny) if it is an unvisited rock cell.
  auto pushIfRock = [&](int32_t nx, int32_t ny, std::queue<uint32_t>& q) {
    if(nx < 0 || ny < 0 || nx >= static_cast<int32_t>(width) || ny >= static_cast<int32_t>(height))
      return;
    uint32_t nidx = static_cast<uint32_t>(nx) + static_cast<uint32_t>(ny) * width;
    if(visited[nidx] != 0)
      return;
    if(terrain.samples.get(static_cast<uint32_t>(nx), static_cast<uint32_t>(ny)).terrainType != eRock)
      return;
    visited[nidx] = 1;
    q.push(nidx);
  };

  for(uint32_t y = 0; y < height; ++y)
  {
    for(uint32_t x = 0; x < width; ++x)
    {
      uint32_t idx = x + y * width;
      if(visited[idx] != 0)
        continue;
      if(terrain.samples.get(x, y).terrainType != eRock)
        continue;

      std::queue<uint32_t> q;
      visited[idx] = 1;
      q.push(idx);
      cluster.clear();

      while(!q.empty())
      {
        uint32_t cur = q.front();
        q.pop();
        cluster.push_back(cur);

        int32_t cx = static_cast<int32_t>(cur % width);
        int32_t cy = static_cast<int32_t>(cur / width);
        for(int32_t dy = -1; dy <= 1; ++dy)
        {
          for(int32_t dx = -1; dx <= 1; ++dx)
          {
            if(dx == 0 && dy == 0)
              continue;
            pushIfRock(cx + dx, cy + dy, q);
          }
        }
      }

      if(cluster.size() < minRockClusterCells)
      {
        for(uint32_t cidx : cluster)
        {
          uint32_t      cx     = cidx % width;
          uint32_t      cy     = cidx / width;
          TerrainSample sample = terrain.samples.get(cx, cy);
          sample.terrainType   = preRockTypes[cidx];
          terrain.samples.set(cx, cy, sample);
          removedRocks++;
        }
      }
    }
  }

  if(rockified > 0)
  {
    if(removedRocks > 0)
      LOGI("Marked %u steep cells as rock (%u removed as tiny clusters)\n", rockified, removedRocks);
    else
      LOGI("Marked %u steep cells as rock\n", rockified);
  }
}

// Discovers connected components of eWater cells whose per-cell water
// value exceeds ctx.effectiveWaterThreshold (8-connectivity BFS). Writes
// the per-cell component id (-1 = not in any component) into
// `componentId` and returns one robust water level per component (25th
// percentile of the component's original heights). The returned vector is
// indexed by component id.
static std::vector<float> findWaterBodyComponents(const MapLoadContext&     ctx,
                                                  const std::vector<float>& originalHeights,
                                                  std::vector<int32_t>&     componentId)
{
  const uint32_t width   = ctx.width;
  const uint32_t height  = ctx.height;
  const Terrain& terrain = ctx.terrain;

  std::vector<float> waterLevels;
  int32_t            numComponents = 0;

  for(uint32_t wy = 0; wy < height; ++wy)
  {
    for(uint32_t wx = 0; wx < width; ++wx)
    {
      uint32_t idx = wx + wy * width;
      if(componentId[idx] >= 0)
        continue;
      if(terrain.samples.get(wx, wy).terrainType != eWater)
        continue;
      if(ctx.waterValues[idx] <= ctx.effectiveWaterThreshold)
        continue;

      int32_t              compId = numComponents++;
      std::vector<float>   componentHeights;
      std::queue<uint32_t> bfs;
      componentId[idx] = compId;
      bfs.push(idx);

      while(!bfs.empty())
      {
        uint32_t cur = bfs.front();
        bfs.pop();
        componentHeights.push_back(originalHeights[cur]);

        uint32_t cx = cur % width;
        uint32_t cy = cur / width;
        for(int32_t bdy = -1; bdy <= 1; ++bdy)
        {
          for(int32_t bdx = -1; bdx <= 1; ++bdx)
          {
            if(bdx == 0 && bdy == 0)
              continue;
            int32_t nx = static_cast<int32_t>(cx) + bdx;
            int32_t ny = static_cast<int32_t>(cy) + bdy;
            if(nx < 0 || ny < 0 || nx >= static_cast<int32_t>(width) || ny >= static_cast<int32_t>(height))
              continue;
            uint32_t nidx = static_cast<uint32_t>(nx) + static_cast<uint32_t>(ny) * width;
            if(componentId[nidx] >= 0)
              continue;
            if(terrain.samples.get(static_cast<uint32_t>(nx), static_cast<uint32_t>(ny)).terrainType != eWater)
              continue;
            if(ctx.waterValues[nidx] <= ctx.effectiveWaterThreshold)
              continue;
            componentId[nidx] = compId;
            bfs.push(nidx);
          }
        }
      }

      size_t quarter = componentHeights.size() / 4;
      size_t pctIdx  = (quarter > 0) ? (quarter - 1) : 0;
      std::nth_element(componentHeights.begin(), componentHeights.begin() + pctIdx, componentHeights.end());
      waterLevels.push_back(componentHeights[pctIdx]);
    }
  }

  return waterLevels;
}

// 2-pass (forward + backward raster scan) Chamfer distance transform.
// Seeds at every cell where dist[i] is already 0 (the water cells, set up
// by the caller) and propagates `nearestWaterH` along with the distance,
// so each cell ends up knowing both its approximate Euclidean distance to
// the nearest seed and the water level of that seed.
static void propagateChamferTransform(uint32_t width, uint32_t height, std::vector<float>& dist, std::vector<float>& nearestWaterH)
{
  // Relax dst from src: take the shorter distance and carry its water level.
  auto tryUpdate = [&](uint32_t dst, uint32_t src, float step) {
    float nd = dist[src] + step;
    if(nd < dist[dst])
    {
      dist[dst]          = nd;
      nearestWaterH[dst] = nearestWaterH[src];
    }
  };

  // Forward pass (top-left -> bottom-right)
  for(uint32_t fy = 0; fy < height; ++fy)
  {
    for(uint32_t fx = 0; fx < width; ++fx)
    {
      uint32_t idx = fx + fy * width;
      if(fx > 0)
        tryUpdate(idx, idx - 1, 1.0f);
      if(fy > 0)
        tryUpdate(idx, idx - width, 1.0f);
      if(fx > 0 && fy > 0)
        tryUpdate(idx, idx - width - 1, kDiagonalCellFactor);
      if(fx < width - 1 && fy > 0)
        tryUpdate(idx, idx - width + 1, kDiagonalCellFactor);
    }
  }

  // Backward pass (bottom-right -> top-left)
  for(int32_t by = static_cast<int32_t>(height) - 1; by >= 0; --by)
  {
    for(int32_t bx = static_cast<int32_t>(width) - 1; bx >= 0; --bx)
    {
      uint32_t idx = static_cast<uint32_t>(bx) + static_cast<uint32_t>(by) * width;
      if(bx < static_cast<int32_t>(width) - 1)
        tryUpdate(idx, idx + 1, 1.0f);
      if(by < static_cast<int32_t>(height) - 1)
        tryUpdate(idx, idx + width, 1.0f);
      if(bx < static_cast<int32_t>(width) - 1 && by < static_cast<int32_t>(height) - 1)
        tryUpdate(idx, idx + width + 1, kDiagonalCellFactor);
      if(bx > 0 && by < static_cast<int32_t>(height) - 1)
        tryUpdate(idx, idx + width - 1, kDiagonalCellFactor);
    }
  }
}

// --- Step 8: flatten water bodies + smooth surrounding terrain ---
// Finds connected components of eWater cells whose attribute value
// exceeds ctx.effectiveWaterThreshold, computes a robust water level (25th
// percentile of component heights) per component, flattens that
// component's heights to the level, then runs a 2-pass Chamfer distance
// transform so cells within `transitionMeters` of any water cell smoothly
// blend toward the original height via a smoothstep curve. Cells within
// 1.5 cells of water also get TERRAIN_ATTR_WET.
static void flattenWaterBodies(MapLoadContext& ctx)
{
  const uint32_t width      = ctx.width;
  const uint32_t height     = ctx.height;
  const float    cellSize   = ctx.cellSize;
  Terrain&       terrain    = ctx.terrain;
  const uint32_t totalCells = width * height;

  std::vector<float> originalHeights(totalCells);
  for(uint32_t i = 0; i < totalCells; ++i)
  {
    originalHeights[i] = terrain.samples.get(i % width, i / width).height;
  }

  std::vector<int32_t> componentId(totalCells, -1);
  std::vector<float>   waterLevels = findWaterBodyComponents(ctx, originalHeights, componentId);

  if(waterLevels.empty())
    return;

  const int32_t numComponents = static_cast<int32_t>(waterLevels.size());
  LOGI("Found %d water body component(s); flattening heights\n", numComponents);

  for(uint32_t i = 0; i < totalCells; ++i)
  {
    if(componentId[i] < 0)
      continue;
    uint32_t      px     = i % width;
    uint32_t      py     = i / width;
    TerrainSample sample = terrain.samples.get(px, py);
    sample.height        = waterLevels[componentId[i]];
    terrain.samples.set(px, py, sample);
  }

  // Chamfer distance transform from water cells into surrounding terrain.
  // Two raster passes give O(n) approximate Euclidean distances and also
  // propagate the water level of the nearest component.
  const float    transitionMeters = 5.0f;
  const uint32_t transitionRadius = std::max(2u, static_cast<uint32_t>(std::ceil(transitionMeters / cellSize)));

  // Farther than any cell can be from a seed, so the transform's first
  // relaxation always wins.
  const float        kInfiniteDistance = static_cast<float>(width + height);
  std::vector<float> dist(totalCells, kInfiniteDistance);
  std::vector<float> nearestWaterH(totalCells, 0.0f);

  for(uint32_t i = 0; i < totalCells; ++i)
  {
    if(componentId[i] >= 0)
    {
      dist[i]          = 0.0f;
      nearestWaterH[i] = waterLevels[componentId[i]];
    }
  }

  propagateChamferTransform(width, height, dist, nearestWaterH);

  uint32_t transitionCells = 0;
  uint32_t wetCells        = 0;
  for(uint32_t i = 0; i < totalCells; ++i)
  {
    if(componentId[i] >= 0)
      continue;
    if(dist[i] > static_cast<float>(transitionRadius))
      continue;

    float t = dist[i] / static_cast<float>(transitionRadius);
    t       = t * t * (3.0f - 2.0f * t);

    uint32_t      px     = i % width;
    uint32_t      py     = i / width;
    TerrainSample sample = terrain.samples.get(px, py);
    sample.height        = nearestWaterH[i] + (originalHeights[i] - nearestWaterH[i]) * t;
    if(dist[i] <= 1.5f)
    {
      sample.attributes |= TERRAIN_ATTR_WET;
      ++wetCells;
    }
    terrain.samples.set(px, py, sample);
    ++transitionCells;
  }

  LOGI("Water flattening: %d component(s), %u transition cells adjusted (radius %u cells), %u wet cells\n",
       numComponents, transitionCells, transitionRadius, wetCells);
}

}  // namespace

// Public entry point. Each step is a static helper above, in this order:
//   1. loadAndNormalizeHeightMap  -- decode PNG/JPG ([0,1]) or EXR (meters),
//                                    size terrain.samples, set size/maxHeight.
//   2. applyMedianFilterPass      -- 5x5 median over the raw heights.
//   3. populateInitialSamples     -- write heights; every cell starts as
//                                    eHighVegetation. The per-cell water mask
//                                    starts at zero.
//   4. applyAttributeMaps         -- albedo + attribute-map classification:
//                                    water/trail/rock/snow overrides, density
//                                    and luma based vegetation classes, and
//                                    the wet/damaged/dirty attribute flags.
//                                    The same image may carry several
//                                    semantics in different channels.
//   5. applySeparateVegetationDensityMaps -- optional explicit low/medium/high
//                                    density maps override step 4's classes.
//   6. rockifySteepCells          -- slope > 60 degrees becomes eRock; tiny
//                                    rock clusters are reverted.
//   7. addRockToVegetationBuffer  -- one-cell bare-ground margin (shared with
//                                    the LAZ loader, terrain_loader.hpp).
//   8. flattenWaterBodies         -- flatten water components, blend shores.
bool loadMapTerrain(const TerrainCreateInfo& info, Terrain& terrain)
{
  if(!info.useMapSpec || info.mapSpec.heightMap.empty())
  {
    LOGE("No height map specified for terrain map import.\n");
    return false;
  }

  MapLoadContext ctx{info, terrain};
  {
    const uint32_t hwThreads = std::thread::hardware_concurrency();
    ctx.numThreads           = hwThreads == 0 ? 4u : hwThreads;
  }

  std::vector<float> normalizedHeights;
  if(!loadAndNormalizeHeightMap(ctx, normalizedHeights))
    return false;

  std::vector<float> filteredHeights(ctx.width * ctx.height);
  applyMedianFilterPass(ctx, normalizedHeights, filteredHeights);

  populateInitialSamples(ctx, filteredHeights);
  // No cell is water before the attribute maps run, so the mask starts empty;
  // applyAttributeMaps fills in the per-cell water-channel value.
  ctx.waterValues.assign(ctx.width * ctx.height, 0.0f);

  if(!info.mapSpec.attributeMaps.empty())
    applyAttributeMaps(ctx);

  if(info.mapSpec.hasSeparateVegetationDensityMaps())
    applySeparateVegetationDensityMaps(ctx);

  rockifySteepCells(ctx);
  addRockToVegetationBuffer(terrain);
  flattenWaterBodies(ctx);

  return true;
}

}  // namespace terraingen
