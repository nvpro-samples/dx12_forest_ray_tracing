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

// forest_generator_cache.cpp --- on-disk caching of baked Forest assets and layouts.
//
// Three cache files, all placed in the directory set by setForestAssetCachePath:
//   - Asset cache        : the heavy bake output (uniquePlants, geometries, OMM
//                          descriptors), zstd-compressed through cache_stream.hpp.
//                          Versioned by FOREST_ASSET_CACHE_VERSION; bump that
//                          macro when any baker output struct changes (otherwise
//                          stale caches will deserialize garbage).
//   - `_bake_inputs_`    : side-car of the asset cache holding the inputs only the
//                          runtime OMM bake reads (ForestBakeInputs), compressed
//                          the same way; skipped when the `_omm_data_` cache that
//                          ForestDx12::readOmmData / writeOmmData keep is present.
//   - Layout cache       : the per-instance scattering result (plants, groups),
//                          a flat uncompressed POD file versioned by
//                          FOREST_LAYOUT_CACHE_VERSION.
//
// File names are derived from a hex digest of the ForestCreateInfo knobs that
// influence the bake, the plant file paths, a name + size fingerprint of each
// plant folder and the bytes of plant_categorization.json (see
// getForestAssetCacheFileName / getLodSettingsHashString).  The plant files'
// contents are not hashed, so an asset edited in place without changing its
// size still needs the cache folder cleared; a cached texture that no longer
// exists is caught on load and triggers a rebuild.

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <set>
#include <cereal/archives/binary.hpp>

#include "forest_generator.hpp"
#include "forest_loader.hpp"
#include "scene.hpp"
#include "cache_stream.hpp"
#include "nvutils/timers.hpp"
#include "nvutils/logger.hpp"
#include "nvutils/file_operations.hpp"
#include "terrain_generator.hpp"

namespace forestgen {

// Directory every cache file below is placed in, set once at startup by
// setForestAssetCachePath; until then the names are relative to the CWD.
static std::filesystem::path g_forestAssetCachePath;
static bool                  g_forestAssetCachePathSet = false;

void setForestAssetCachePath(const std::filesystem::path& path)
{
  if(path.empty())
    return;

  g_forestAssetCachePath    = path;
  g_forestAssetCachePathSet = true;

  std::error_code ec;
  std::filesystem::create_directories(g_forestAssetCachePath, ec);
  if(ec)
  {
    LOGE("Failed to create forest cache directory %s: %s\n", nvutils::utf8FromPath(g_forestAssetCachePath).c_str(),
         ec.message().c_str());
  }
}


std::string getForestAssetCacheFileName(const ForestCreateInfo& info)
{
  std::string fileName;

  fileName += scene::toHexString(info.maxHeight);
  fileName += scene::toHexString(info.randomSeed);
  fileName += scene::toHexString(info.groupMode);
  fileName += scene::toHexString(info.enableMergedOmmBaking);
  fileName += scene::toHexString(info.useLodClusters);
  fileName += scene::toHexString(info.lodOmmSubdivisionLevel);
  fileName += scene::toHexString(info.lodOmmScaleFactor);
  fileName += scene::toHexString(info.lodGeoErrorInPixels);
  fileName += scene::toHexString(info.lodAnimationErrorInPixels);
  fileName += scene::toHexString(info.lodAnimationSkipErrorInPixels);
  fileName += scene::toHexString(info.terrainStampingTexelErrorInPixels);
  fileName += scene::toHexString(info.terrainStampingDisplacementErrorInPixels);
  fileName += scene::toHexString(info.terrainStampingTextureDensity);
  fileName += scene::toHexString(info.referenceViewportHeightInPixels);
  fileName += scene::toHexString(info.plantDensityFactor);
  // The LOD solver weighs plant types by these densities.
  for(uint32_t i = 0; i < ePlantTypeCount; i++)
  {
    fileName += scene::toHexString(info.maxPlantsPerHectare[i]);
  }
  fileName += scene::toHexString(info.plantFilenames.size());
  std::set<std::string> plantFolders;
  for(size_t i = 0; i < info.plantFilenames.size(); i++)
  {
    fileName += scene::hashPath(info.plantFilenames[i]);
    plantFolders.insert(std::filesystem::path(info.plantFilenames[i]).parent_path().string());
  }
  // The files next to the plant XMLs (textures found by the loader's fuzzy
  // search, sibling meshes) and the categorization the loader reads.
  for(const std::string& folder : plantFolders)
  {
    fileName += scene::cacheInputFingerprint(folder);
  }
  if(!info.plantFilenames.empty())
  {
    fileName += scene::cacheInputContentFingerprint(getPlantCategorizationFilePath(info.plantFilenames));
  }
  fileName += scene::toHexString(info.shareMeshesBetweenAssets);
  fileName = scene::computeHash(fileName);

  std::filesystem::path cacheFileName = "forest_asset_cache_" + fileName + std::to_string(FOREST_ASSET_CACHE_VERSION) + ".bin";
  if(g_forestAssetCachePathSet)
  {
    cacheFileName = g_forestAssetCachePath / cacheFileName;
  }
  return cacheFileName.string();
}

std::string getLodSettingsHashString(const ForestCreateInfo& info)
{
  std::string s;
  s += scene::toHexString(info.referenceViewportHeightInPixels);
  s += scene::toHexString(info.terrainStampingTextureDensity);
  s += scene::toHexString(info.terrainStampingTexelErrorInPixels);
  s += scene::toHexString(info.terrainStampingDisplacementErrorInPixels);
  s += scene::toHexString(info.lodGeoErrorInPixels);
  s += scene::toHexString(info.lodAnimationErrorInPixels);
  s += scene::toHexString(info.lodAnimationSkipErrorInPixels);
  return scene::computeHash(s);
}

// The side-car names insert their tag before the extension of the asset cache
// name ("<base>_omm_data_<hash>.bin"), like the terrain's `_stamp_data_` file.
std::string getForestAssetBakeInputsFileName(const ForestCreateInfo& info)
{
  return scene::appendFileSuffix(getForestAssetCacheFileName(info), "_bake_inputs_" + getLodSettingsHashString(info));
}

std::string getForestOmmDataCacheFileName(const ForestCreateInfo& info)
{
  return scene::appendFileSuffix(getForestAssetCacheFileName(info), "_omm_data_" + getLodSettingsHashString(info));
}

// Validate the OMM cache before deciding whether to load bake inputs.
// An unusable cache must take the bake path with its source geometry available.
bool hasForestOmmDataCache(const ForestCreateInfo& info)
{
  const std::string filename = getForestOmmDataCacheFileName(info);

  std::ifstream file(scene::extendedLengthPath(filename), std::ios::binary);
  if(!file.is_open())
    return false;

  // Header, length and hash first (cache_stream.hpp), so bit-rot inside a
  // well-formed record chain also reads as absent.
  const char* error = "";
  if(!scene::verifyCacheHeader(file, scene::kRawCacheMagic, &error))
  {
    LOGW("OMM data cache '%s': %s; the OMMs will be re-baked.\n", filename.c_str(), error);
    return false;
  }

  file.seekg(0, std::ios::end);
  const std::streamoff fileSize = file.tellg();
  file.seekg(std::streamoff(sizeof(scene::CacheStreamHeader)), std::ios::beg);

  // One {size_t byteCount, payload} record per buffer ForestDx12::getOmmBuffers()
  // lists; walk the chain and require it to land exactly on the end of the file.
  std::streamoff offset = std::streamoff(sizeof(scene::CacheStreamHeader));
  for(size_t i = 0; i < kForestOmmDataCacheRecordCount; ++i)
  {
    size_t byteCount = 0;
    file.read(reinterpret_cast<char*>(&byteCount), sizeof(size_t));
    if(file.fail())
      return false;
    offset += std::streamoff(sizeof(size_t));

    const std::streamoff remaining = fileSize - offset;
    if(byteCount == 0 || remaining < 0 || byteCount > uint64_t(remaining))
      return false;

    offset += std::streamoff(byteCount);
    file.seekg(offset, std::ios::beg);
    if(file.fail())
      return false;
  }

  return offset == fileSize;
}

ForestBakeInputs detachForestBakeInputs(Forest* forest)
{
  ForestBakeInputs inputs;
  if(forest == nullptr)
    return inputs;

  inputs.micromapGeometries.resize(forest->micromapGeometries.size());
  for(size_t i = 0; i < forest->micromapGeometries.size(); ++i)
  {
    PlantOpacityMicroMapGeometry&             src = forest->micromapGeometries[i];
    ForestBakeInputs::MicromapGeometryInputs& dst = inputs.micromapGeometries[i];
    dst.sourceGeometryIndices                     = std::move(src.sourceGeometryIndices);
    dst.sourceGeometryTransforms                  = std::move(src.sourceGeometryTransforms);
    dst.perSourceTriangleMaterialIndex            = std::move(src.perSourceTriangleMaterialIndex);
    dst.groups                                    = std::move(src.groups);
    dst.perGeometryGroupOffset                    = std::move(src.perGeometryGroupOffset);
    // A moved-from vector is valid but unspecified; make the emptiness explicit
    // so a run without the side-car sees consistent state.
    src.sourceGeometryIndices.clear();
    src.sourceGeometryTransforms.clear();
    src.perSourceTriangleMaterialIndex.clear();
    src.groups.clear();
    src.perGeometryGroupOffset.clear();
  }

  for(size_t i = 0; i < forest->geometries.size(); ++i)
  {
    PlantElementGeometry& geometry = forest->geometries[i];
    if(geometry.geometryKind != eGeometryTemporary)
      continue;

    ForestBakeInputs::TemporaryGeometryInputs& dst = inputs.temporaryGeometries.emplace_back();
    dst.geometryIndex                              = uint32_t(i);
    dst.vertices                                   = std::move(geometry.vertices);
    dst.triangles                                  = std::move(geometry.triangles);
    dst.ommIndices                                 = std::move(geometry.ommIndices);
    dst.perTriangleMaterialId                      = std::move(geometry.perTriangleMaterialId);
    geometry.vertices.clear();
    geometry.triangles.clear();
    geometry.ommIndices.clear();
    geometry.perTriangleMaterialId.clear();
  }

  return inputs;
}

bool attachForestBakeInputs(Forest* forest, ForestBakeInputs&& inputs)
{
  if(forest == nullptr)
    return false;

  // A side-car that does not match the forest belongs to another bake: reject
  // it whole rather than attach part of it.
  if(inputs.micromapGeometries.size() != forest->micromapGeometries.size())
  {
    LOGE("Forest OMM bake inputs hold %zu micromap geometries, the forest %zu; ignoring them\n",
         inputs.micromapGeometries.size(), forest->micromapGeometries.size());
    return false;
  }
  for(const ForestBakeInputs::TemporaryGeometryInputs& src : inputs.temporaryGeometries)
  {
    if(src.geometryIndex >= forest->geometries.size() || forest->geometries[src.geometryIndex].geometryKind != eGeometryTemporary)
    {
      LOGE("Forest OMM bake inputs reference geometry %u, which is not a temporary geometry; ignoring them\n", src.geometryIndex);
      return false;
    }
  }

  for(size_t i = 0; i < inputs.micromapGeometries.size(); ++i)
  {
    PlantOpacityMicroMapGeometry&             dst = forest->micromapGeometries[i];
    ForestBakeInputs::MicromapGeometryInputs& src = inputs.micromapGeometries[i];
    dst.sourceGeometryIndices                     = std::move(src.sourceGeometryIndices);
    dst.sourceGeometryTransforms                  = std::move(src.sourceGeometryTransforms);
    dst.perSourceTriangleMaterialIndex            = std::move(src.perSourceTriangleMaterialIndex);
    dst.groups                                    = std::move(src.groups);
    dst.perGeometryGroupOffset                    = std::move(src.perGeometryGroupOffset);
  }

  for(ForestBakeInputs::TemporaryGeometryInputs& src : inputs.temporaryGeometries)
  {
    PlantElementGeometry& dst = forest->geometries[src.geometryIndex];
    dst.vertices              = std::move(src.vertices);
    dst.triangles             = std::move(src.triangles);
    dst.ommIndices            = std::move(src.ommIndices);
    dst.perTriangleMaterialId = std::move(src.perTriangleMaterialId);
  }
  return true;
}

void saveForestAssetCache(Forest* forest)
{
  const std::string cacheFileName      = getForestAssetCacheFileName(forest->createInfo);
  const std::string bakeInputsFileName = getForestAssetBakeInputsFileName(forest->createInfo);

  // A forest with no unique plants means asset generation failed upstream.
  // Persisting it turns a one-off failure into a permanent one: the file is
  // keyed only by the create-info hash, so every later run with the same
  // configuration reloads the empty result instead of retrying, and scattering
  // then plants nothing at all. Bail before the side-car too, so a warm run
  // does not find bake inputs with no cache to go with them.
  if(forest->uniquePlants.empty())
  {
    LOGW("Not caching forest assets: no unique plants were generated (%s)\n", cacheFileName.c_str());
    return;
  }

  // Detach first so the main cache carries only what a warm run actually reads.
  // The bake still needs them afterwards on this run, so they are re-attached
  // below; detach/attach move the vectors, they never copy them.
  ForestBakeInputs bakeInputs = detachForestBakeInputs(forest);

  if(scene::writeCacheFile(bakeInputsFileName, "forest bake-inputs cache", [&](std::ofstream& ofs) {
       scene::CompressedCacheWriter writer(ofs);
       {
         cereal::BinaryOutputArchive oarchive(writer.stream());
         oarchive(bakeInputs);
       }
       writer.finish();
     }))
    LOGI("Saved forest OMM bake inputs in %s\n", bakeInputsFileName.c_str());

  if(scene::writeCacheFile(cacheFileName, "forest asset cache", [&](std::ofstream& ofs) {
       scene::CompressedCacheWriter writer(ofs);
       {
         cereal::BinaryOutputArchive oarchive(writer.stream());
         oarchive(*forest);
       }
       writer.finish();
     }))
    LOGI("Saved forest asset cache in %s\n", cacheFileName.c_str());

  // Detached from this forest above, so the side-car always matches.
  attachForestBakeInputs(forest, std::move(bakeInputs));
}


bool loadForestAssetCache(const ForestCreateInfo& info, Forest* forest)
{
  std::string cacheFileName = getForestAssetCacheFileName(info);


  std::ifstream ifs(scene::extendedLengthPath(cacheFileName), std::ios::binary);
  if(!ifs.is_open())
  {
    LOGI("No forest asset cache file available.\n");
    return false;
  }

  nvutils::ScopedTimer timer("Loading forest asset cache %s", cacheFileName.c_str());

  // Treat decompression or deserialization failure as a cache miss.
  // The caller rebuilds from source after partial data is discarded.
  try
  {
    scene::CompressedCacheReader reader(ifs);
    if(!reader.valid())
    {
      LOGW("Forest asset cache '%s' is unusable (%s); rebuilding from source.\n", cacheFileName.c_str(), reader.error());
      return false;
    }
    cereal::BinaryInputArchive iarchive(reader.stream());
    iarchive(*forest);
  }
  catch(const std::exception& e)
  {
    LOGW("Forest asset cache '%s' could not be read (%s); rebuilding from source.\n", cacheFileName.c_str(), e.what());
    *forest            = Forest{};
    forest->createInfo = info;
    return false;
  }

  ifs.close();

  // Empty payloads are cache misses, matching saveForestAssetCache.
  if(forest->uniquePlants.empty())
  {
    LOGW("Ignoring empty forest asset cache %s; regenerating.\n", cacheFileName.c_str());
    *forest            = Forest{};
    forest->createInfo = info;
    return false;
  }

  // Cached texture paths must still exist; otherwise rerun the loader to resolve them.
  for(const std::string& texture : forest->materialTextures)
  {
    std::error_code ec;
    if(!texture.empty() && !std::filesystem::is_regular_file(std::filesystem::path(texture), ec))
    {
      LOGW("Forest asset cache %s references missing texture '%s'; rebuilding from source.\n", cacheFileName.c_str(),
           texture.c_str());
      *forest            = Forest{};
      forest->createInfo = info;
      return false;
    }
  }

  return true;
}

bool loadForestAssetBakeInputs(const ForestCreateInfo& info, Forest* forest)
{
  const std::string cacheFileName = getForestAssetBakeInputsFileName(info);

  std::ifstream ifs(scene::extendedLengthPath(cacheFileName), std::ios::binary);
  if(!ifs.is_open())
  {
    LOGW("No forest OMM bake-inputs cache available (%s).\n", cacheFileName.c_str());
    return false;
  }

  nvutils::ScopedTimer timer("Loading forest OMM bake inputs %s", cacheFileName.c_str());

  ForestBakeInputs bakeInputs;
  try
  {
    scene::CompressedCacheReader reader(ifs);
    if(!reader.valid())
    {
      LOGW("Forest OMM bake-inputs cache '%s' is unusable (%s).\n", cacheFileName.c_str(), reader.error());
      return false;
    }
    cereal::BinaryInputArchive iarchive(reader.stream());
    iarchive(bakeInputs);
  }
  catch(const std::exception& e)
  {
    // Same reasoning as loadForestAssetCache(): a damaged side-car must not be
    // fatal.  The caller treats a false return as an asset-cache miss.
    LOGW("Forest OMM bake-inputs cache '%s' could not be read (%s).\n", cacheFileName.c_str(), e.what());
    return false;
  }
  ifs.close();

  return attachForestBakeInputs(forest, std::move(bakeInputs));
}

// The cache-file getters return a path under the cache directory, which is itself
// absolute. Only the file name carries the digest; folding in the directory would
// drag the install location into a key built to be independent of it.
static std::string cacheDigestOf(const std::string& cacheFilePath)
{
  return std::filesystem::path(cacheFilePath).filename().string();
}

std::string getForestLayoutCacheFileName(const ForestCreateInfo& info)
{
  std::string fileName;

  // Include the forest asset hash so layout invalidates when plant models change
  fileName += cacheDigestOf(getForestAssetCacheFileName(info));

  // Include terrain parameters via the terrain cache hash
  if(info.terrain)
  {
    fileName += cacheDigestOf(terraingen::getTerrainAssetCacheFileName(info.terrain->createInfo));
  }

  // Layout-specific parameters not covered by the asset or terrain hashes
  for(uint32_t i = 0; i < ePlantTypeCount; i++)
  {
    fileName += scene::toHexString(info.maxPlantsPerHectare[i]);
  }
  fileName += scene::toHexString(info.plantGroupsPerAxis);
  fileName += scene::toHexString(info.overrideTerrainSize);

  fileName = scene::computeHash(fileName);

  std::filesystem::path cacheFileName = "forest_layout_cache_" + fileName + std::to_string(FOREST_LAYOUT_CACHE_VERSION) + ".bin";
  if(g_forestAssetCachePathSet)
  {
    cacheFileName = g_forestAssetCachePath / cacheFileName;
  }
  return cacheFileName.string();
}

// ---- Flat-POD layout cache file format -----------------------------------
//
// The layout cache is the dominant disk footprint of forest generation, so it
// is a hand-rolled flat binary file: a small fixed header followed by a POD
// groups[] array and a POD plants[] array, each written / read with a single
// call.
//
//   Header              : kLayoutCacheMagic + version + sizeof checks + counts.
//   GroupRecord[]       : elementIndex (always ~0u: written before the group
//                         bake) + aabbMin + aabbMax (Group::plants is
//                         transient, rebuilt on load from PlantInstance::groupId).
//   PlantInstance[]     : 8 B compact record (groupId, uniquePlantIndex,
//                         localCoord{X,Z}) -- see forest_generator.hpp.
//
// No runtime data is lost: yaw/scale are reconstructed from
// wangHash(plantIndex), Y from the terrain, and Group::plants from
// PlantInstance::groupId.
namespace {
constexpr uint32_t kLayoutCacheMagic = 0x4C595446u;  // "FTYL" as little-endian bytes

struct LayoutCacheHeader
{
  uint32_t magic;              // kLayoutCacheMagic
  uint32_t version;            // FOREST_LAYOUT_CACHE_VERSION
  uint32_t plantInstanceSize;  // sizeof(PlantInstance)
  uint32_t groupRecordSize;    // sizeof(GroupRecord)
  uint64_t plantCount;
  uint64_t groupCount;
};

// glm::vec3 is 12 bytes on every supported toolchain; the explicit padding
// makes the layout obvious and the size deterministic regardless of glm's
// implicit alignment.
struct GroupRecord
{
  uint32_t  elementIndex;  // 0
  uint32_t  _pad0;         // 4
  glm::vec3 aabbMin;       // 8
  float     _pad1;         // 20
  glm::vec3 aabbMax;       // 24
  float     _pad2;         // 36
                           // total: 40 bytes
};
static_assert(sizeof(GroupRecord) == 40, "GroupRecord on-disk layout must stay stable");
}  // namespace

void saveForestLayoutCache(const Forest* forest)
{
  std::string cacheFileName = getForestLayoutCacheFileName(forest->createInfo);
  nvutils::ScopedTimer st("Saving forest layout cache (%zu plants) in %s\n", forest->plants.size(), cacheFileName.c_str());

  LayoutCacheHeader header{};
  header.magic             = kLayoutCacheMagic;
  header.version           = FOREST_LAYOUT_CACHE_VERSION;
  header.plantInstanceSize = uint32_t(sizeof(PlantInstance));
  header.groupRecordSize   = uint32_t(sizeof(GroupRecord));
  header.plantCount        = forest->plants.size();
  header.groupCount        = forest->groups.size();

  // Groups (POD copy, dropping the transient `plants` vector).
  std::vector<GroupRecord> groupRecords(forest->groups.size());
  for(size_t i = 0; i < forest->groups.size(); ++i)
  {
    groupRecords[i].elementIndex = forest->groups[i].elementIndex;
    groupRecords[i].aabbMin      = forest->groups[i].aabbMin;
    groupRecords[i].aabbMax      = forest->groups[i].aabbMax;
  }

  // Deliberately NOT compressed, unlike the asset and terrain caches: the
  // records are 8 B of near-random group/plant indices and 16-bit local
  // coordinates, so zstd gains little and the decompression pass costs more
  // load time than the smaller read saves.
  scene::writeCacheFile(cacheFileName, "forest layout cache", [&](std::ofstream& out) {
    out.write(reinterpret_cast<const char*>(&header), sizeof(header));
    if(!groupRecords.empty())
      out.write(reinterpret_cast<const char*>(groupRecords.data()), std::streamsize(groupRecords.size() * sizeof(GroupRecord)));
    // Plants: PlantInstance is a tightly-packed 8-byte POD, written as a single block.
    if(!forest->plants.empty())
      out.write(reinterpret_cast<const char*>(forest->plants.data()),
                std::streamsize(forest->plants.size() * sizeof(PlantInstance)));
  });
}


bool loadForestLayoutCache(const ForestCreateInfo& info, Forest* forest)
{
  std::string cacheFileName = getForestLayoutCacheFileName(info);

  std::ifstream ifs(scene::extendedLengthPath(cacheFileName), std::ios::binary);
  if(!ifs.is_open())
  {
    LOGI("No forest layout cache file available.\n");
    return false;
  }

  nvutils::ScopedTimer timer("Loading forest layout cache %s", cacheFileName.c_str());

  // Uncompressed; see saveForestLayoutCache for why.
  std::istream& in = ifs;

  LayoutCacheHeader header{};
  in.read(reinterpret_cast<char*>(&header), sizeof(header));
  if(in.gcount() != sizeof(header) || header.magic != kLayoutCacheMagic || header.version != FOREST_LAYOUT_CACHE_VERSION
     || header.plantInstanceSize != sizeof(PlantInstance) || header.groupRecordSize != sizeof(GroupRecord))
  {
    LOGW("Forest layout cache header mismatch (file '%s'); will regenerate.\n", cacheFileName.c_str());
    return false;
  }

  // Counts must account for the full payload before either becomes an allocation size.
  std::error_code fsError;
  const uint64_t  fileBytes = std::filesystem::file_size(scene::extendedLengthPath(cacheFileName), fsError);
  const uint64_t  payload   = (fsError || fileBytes < sizeof(header)) ? 0 : fileBytes - sizeof(header);
  if(fsError || fileBytes < sizeof(header) || header.groupCount > payload / sizeof(GroupRecord)
     || (payload - header.groupCount * sizeof(GroupRecord)) % sizeof(PlantInstance) != 0
     || header.plantCount != (payload - header.groupCount * sizeof(GroupRecord)) / sizeof(PlantInstance))
  {
    LOGW("Forest layout cache '%s' is truncated or corrupt (%llu groups, %llu plants in %llu bytes); will regenerate.\n",
         cacheFileName.c_str(), static_cast<unsigned long long>(header.groupCount),
         static_cast<unsigned long long>(header.plantCount), static_cast<unsigned long long>(fileBytes));
    return false;
  }

  std::vector<GroupRecord> groupRecords(header.groupCount);
  if(header.groupCount)
  {
    const std::streamsize groupBytes = std::streamsize(header.groupCount * sizeof(GroupRecord));
    in.read(reinterpret_cast<char*>(groupRecords.data()), groupBytes);
    if(in.gcount() != groupBytes)
    {
      LOGW("Forest layout cache truncated (groups); will regenerate.\n");
      return false;
    }
  }

  forest->groups.assign(header.groupCount, Group{});
  for(size_t i = 0; i < header.groupCount; ++i)
  {
    forest->groups[i].elementIndex = groupRecords[i].elementIndex;
    forest->groups[i].aabbMin      = groupRecords[i].aabbMin;
    forest->groups[i].aabbMax      = groupRecords[i].aabbMax;
  }

  forest->plants.assign(header.plantCount, PlantInstance{});
  if(header.plantCount)
  {
    const std::streamsize plantBytes = std::streamsize(header.plantCount * sizeof(PlantInstance));
    in.read(reinterpret_cast<char*>(forest->plants.data()), plantBytes);
    if(in.gcount() != plantBytes)
    {
      LOGW("Forest layout cache truncated (plants); will regenerate.\n");
      forest->plants.clear();
      forest->groups.clear();
      return false;
    }
  }

  // The records index the unique plants and elements loaded this run; the
  // file carries no checksum, so a stale or damaged record is caught here
  // rather than in the GPU upload that indexes through it.
  // The cache is written before bakeGroupOmms, so a valid record has no group element.
  for(const Group& group : forest->groups)
  {
    if(group.elementIndex != ~0u)
    {
      LOGW("Forest layout cache '%s' has a group element (%u); will regenerate.\n", cacheFileName.c_str(), group.elementIndex);
      forest->plants.clear();
      forest->groups.clear();
      return false;
    }
  }
  for(const PlantInstance& plant : forest->plants)
  {
    if(plant.uniquePlantIndex >= forest->uniquePlants.size() || (!isUngrouped(plant) && plant.groupId >= forest->groups.size()))
    {
      LOGW("Forest layout cache '%s' references plant %u of %zu / group %u of %zu; will regenerate.\n", cacheFileName.c_str(),
           uint32_t(plant.uniquePlantIndex), forest->uniquePlants.size(), uint32_t(plant.groupId), forest->groups.size());
      forest->plants.clear();
      forest->groups.clear();
      return false;
    }
  }

  // ForestDx12 addresses each group's plants as one contiguous run (the generator
  // sorts them by group, ungrouped last).
  if(!std::is_sorted(forest->plants.begin(), forest->plants.end(),
                     [](const PlantInstance& a, const PlantInstance& b) { return a.groupId < b.groupId; }))
  {
    LOGW("Forest layout cache '%s' is not in group order; will regenerate.\n", cacheFileName.c_str());
    forest->plants.clear();
    forest->groups.clear();
    return false;
  }

  // Rebuild the transient Group::plants lists from PlantInstance::groupId.
  for(uint32_t i = 0; i < forest->plants.size(); ++i)
  {
    const PlantInstance& plant = forest->plants[i];
    if(!isUngrouped(plant))
      forest->groups[plant.groupId].plants.push_back(i);
  }

  LOGI(" (%zu plants, %zu groups)\n", forest->plants.size(), forest->groups.size());
  return true;
}


ForestVirtualCounts computeForestVirtualCounts(const Forest* forest)
{
  // The inner walk depends only on the *unique* plant, so evaluate it once per
  // unique plant (tens) rather than once per instance (tens of millions): walking
  // elements -> geometries per instance would be ~10^10 cache-missing loads for a
  // number only the UI reads. Each LOD0 element becomes one ray tracing instance.
  std::vector<uint64_t> trianglesPerUniquePlant(forest->uniquePlants.size(), 0ull);
  std::vector<uint64_t> elementsPerUniquePlant(forest->uniquePlants.size(), 0ull);
  for(size_t i = 0; i < forest->uniquePlants.size(); ++i)
  {
    uint64_t triangles = 0ull;
    for(uint32_t ei : forest->uniquePlants[i].lods[0].elementIndices)
    {
      const PlantElement&         element  = forest->elements[ei];
      const PlantElementGeometry& geometry = forest->geometries[element.geometryIndex[0]];
      triangles += static_cast<uint64_t>(geometry.triangles.size());
    }
    trianglesPerUniquePlant[i] = triangles;
    elementsPerUniquePlant[i]  = static_cast<uint64_t>(forest->uniquePlants[i].lods[0].elementIndices.size());
  }

  // One flat pass over the instance array, then combine.
  std::vector<uint64_t> instancesPerUniquePlant(forest->uniquePlants.size(), 0ull);
  for(const PlantInstance& plant : forest->plants)
  {
    if(plant.uniquePlantIndex < instancesPerUniquePlant.size())
      ++instancesPerUniquePlant[plant.uniquePlantIndex];
  }

  ForestVirtualCounts counts;
  for(size_t i = 0; i < instancesPerUniquePlant.size(); ++i)
  {
    counts.triangles += instancesPerUniquePlant[i] * trianglesPerUniquePlant[i];
    counts.instances += instancesPerUniquePlant[i] * elementsPerUniquePlant[i];
  }

  return counts;
}

}  // namespace forestgen
