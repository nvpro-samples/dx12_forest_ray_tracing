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

#include "scattered_objects_loader.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <fstream>
#include <string>
#include <tuple>
#include <system_error>
#include <unordered_map>
#include <unordered_set>

#include <tinygltf/json.hpp>

#include "scene.hpp"       // scene::toLowerCopy
#include "app_common.hpp"  // kTerrainTypeNames
#include "shaders/terrain/terrain_type_defs.h"
#include "nvutils/file_operations.hpp"
#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"

namespace {

namespace fs = std::filesystem;
using json   = nlohmann::json;
using scene::toLowerCopy;

constexpr const char* kProbabilityFileName  = "scatter_probabilities.json";
constexpr const char* kDensityMultiplierKey = "densityMultiplier";

// GltfLoader and the texture loader take narrow paths: a name outside the
// system code page throws from path::string(), so such entries are skipped.
bool hasNarrowPath(const fs::path& path)
{
  try
  {
    (void)path.string();
    return true;
  }
  catch(const std::system_error&)
  {
    return false;
  }
}

bool isGltfFile(const fs::path& path)
{
  if(!path.has_extension())
    return false;

  const std::string ext = toLowerCopy(path.extension().string());
  return ext == ".gltf" || ext == ".glb";
}

const std::unordered_map<std::string, uint32_t>& terrainTypeByName()
{
  // Keys are the config spellings lower-cased; lookups lower-case their input.
  static const std::unordered_map<std::string, uint32_t> table = [] {
    std::unordered_map<std::string, uint32_t> names;
    for(const app_common::TerrainTypeName& entry : app_common::kTerrainTypeNames)
      names.emplace(toLowerCopy(entry.jsonName), 1u << uint32_t(entry.type));
    return names;
  }();
  return table;
}

// Invalid or out-of-range numbers use the default; negative densities and weights disable placement.
float readNonnegativeFloat(const json& value, float fallback)
{
  if(!value.is_number())
    return fallback;
  const double number = value.get<double>();
  if(!std::isfinite(number) || number > double(std::numeric_limits<float>::max()))
    return fallback;
  return float(std::max(0.0, number));
}

struct ProbabilityJsonResult
{
  std::unordered_map<std::string, float> probMap;
  float                                  densityMultiplier = 1.0f;
};

// Reads `scatter_probabilities.json` for a single folder, or writes a default one
// (every model at weight 1.0) when the file does not exist. An existing file is never
// rewritten: missing or invalid entries default in memory and keys without a model are
// ignored. Probabilities here are *raw*; the caller normalizes them by hierarchy position.
ProbabilityJsonResult loadOrCreateProbabilityJson(const fs::path& dir, const std::vector<std::string>& allRelKeys)
{
  ProbabilityJsonResult out;

  fs::path   jsonPath = dir / kProbabilityFileName;
  json       j;
  const bool fileExists = fs::exists(jsonPath);

  if(fileExists)
  {
    std::ifstream ifs(jsonPath);
    if(!ifs.good())
    {
      LOGW("ScatteredObjectsLoader: Cannot open '%s'; using default weights\n", jsonPath.string().c_str());
    }
    else
    {
      try
      {
        ifs >> j;
      }
      catch(const json::exception& e)
      {
        LOGE("ScatteredObjectsLoader: Failed to parse '%s': %s; using default weights. Fix or delete the file.\n",
             jsonPath.string().c_str(), e.what());
        j = json::object();
      }
    }
  }

  if(!j.is_object())
  {
    j = json::object();
  }

  // densityMultiplier scales the per-cell instance count for this
  // folder's terrain type; absence means 1.0 (no scaling).
  if(j.contains(kDensityMultiplierKey) && j[kDensityMultiplierKey].is_number())
  {
    out.densityMultiplier = readNonnegativeFloat(j[kDensityMultiplierKey], 1.0f);
  }
  else
  {
    j[kDensityMultiplierKey] = 1.0;
  }

  // Repair weights in memory; an existing probability file is never rewritten.
  for(const auto& key : allRelKeys)
  {
    const float weight = j.contains(key) ? readNonnegativeFloat(j[key], 1.0f) : 1.0f;
    j[key]             = weight;
    out.probMap[key]   = weight;
  }

  if(!fileExists)
  {
    std::ofstream ofs(jsonPath);
    if(ofs.good())
    {
      // replace: a file name outside UTF-8 must not abort the scatter load.
      ofs << j.dump(2, ' ', false, json::error_handler_t::replace) << std::endl;
    }
    if(ofs.good())
    {
      LOGI("ScatteredObjectsLoader: Wrote '%s'\n", jsonPath.string().c_str());
    }
    else
    {
      LOGW("ScatteredObjectsLoader: Failed to write '%s'\n", jsonPath.string().c_str());
    }
  }

  return out;
}

struct SemanticCollection
{
  fs::path dir;
  uint32_t terrainTypeMask = ~0u;
  bool     isFoliage       = false;
  bool     isTerrainType   = false;
  bool     isRoot          = false;
};

struct OwnedFile
{
  fs::path    path;
  std::string key;
};

// Scale model probabilities so they sum to targetSum.
void scaleModelProbabilities(std::vector<ScatteredModelInfo>& models, float targetSum)
{
  float sum = 0.0f;
  for(const auto& m : models)
    sum += m.probability;

  if(sum <= 0.0f || targetSum <= 0.0f)
  {
    for(auto& m : models)
      m.probability = 0.0f;
    return;
  }

  const float scale = targetSum / sum;
  if(std::isfinite(sum) && std::isfinite(scale))
  {
    for(auto& m : models)
      m.probability *= scale;
    return;
  }

  // Preserve float rounding for ordinary weights; use double only when the sum or scale overflows.
  double wideSum = 0.0;
  for(const auto& m : models)
    wideSum += m.probability;
  const double wideScale = double(targetSum) / wideSum;
  for(auto& m : models)
    m.probability = float(double(m.probability) * wideScale);
}

bool isIgnoredDirectory(const fs::path& path)
{
  return toLowerCopy(path.filename().string()).find("ignore") != std::string::npos;
}

// Collect files owned by `owner`. Nonsemantic directories are transparent:
// their models retain paths relative to owner and therefore live in owner's
// scatter_probabilities.json. A recognized terrain/foliage directory starts a
// new collection and is not traversed as part of its parent.
void scanOwnedSubtree(const fs::path&                                  current,
                      const SemanticCollection&                        owner,
                      std::vector<OwnedFile>&                          files,
                      std::vector<SemanticCollection>&                 children,
                      const std::unordered_map<std::string, uint32_t>& nameTable)
{
  std::vector<fs::directory_entry> entries;
  std::error_code                  ec;
  for(const auto& entry : fs::directory_iterator(current, fs::directory_options::skip_permission_denied, ec))
    entries.push_back(entry);
  if(ec)
    LOGW("ScatteredObjectsLoader: cannot list '%s': %s\n", current.string().c_str(), ec.message().c_str());
  std::sort(entries.begin(), entries.end(), [](const fs::directory_entry& a, const fs::directory_entry& b) {
    return a.path().generic_u8string() < b.path().generic_u8string();
  });

  for(const auto& entry : entries)
  {
    if(!hasNarrowPath(entry.path()))
    {
      LOGW("ScatteredObjectsLoader: skipping '%s': the name is outside the system code page\n",
           nvutils::utf8FromPath(entry.path()).c_str());
      continue;
    }
    if(entry.is_regular_file())
    {
      if(isGltfFile(entry.path()))
      {
        // UTF-8 key with '/' separators, matching the scatter_probabilities.json text.
        const std::filesystem::path relative = entry.path().lexically_relative(owner.dir);
        files.push_back({entry.path(), nvutils::utf8FromPath(relative.generic_wstring())});
      }
      continue;
    }
    if(!entry.is_directory() || isIgnoredDirectory(entry.path()))
      continue;

    const std::string folderName = toLowerCopy(entry.path().filename().string());
    const auto        terrainIt  = nameTable.find(folderName);
    if(folderName == "foliage" || terrainIt != nameTable.end())
    {
      SemanticCollection child;
      child.dir             = entry.path();
      child.terrainTypeMask = (terrainIt != nameTable.end()) ? terrainIt->second : owner.terrainTypeMask;
      child.isFoliage       = owner.isFoliage || folderName == "foliage";
      child.isTerrainType   = terrainIt != nameTable.end();
      children.push_back(std::move(child));
      continue;
    }

    scanOwnedSubtree(entry.path(), owner, files, children, nameTable);
  }
}

void applyDensityMultiplier(float* multipliers, uint32_t terrainTypeMask, float value)
{
  for(uint32_t t = 0; t < TERRAIN_TYPE_COUNT; ++t)
  {
    if(terrainTypeMask & (1u << t))
      multipliers[t] = value;
  }
}

// `manifestAuthoritative` = a scatter_manifest.json owns terrain assignment,
// weights and densities.  In that mode the folder scan degrades to pure
// discovery: it neither reads nor writes scatter_probabilities.json, and it does
// not touch density multipliers.  Otherwise a stray root-level probability file
// would keep re-applying its densityMultiplier to *every* terrain type and
// silently override the manifest.
void processSemanticCollection(const SemanticCollection&                        collection,
                               std::vector<ScatteredModelInfo>&                 models,
                               float*                                           densityMultipliers,
                               const std::unordered_map<std::string, uint32_t>& nameTable,
                               bool                                             manifestAuthoritative)
{
  std::vector<OwnedFile>          files;
  std::vector<SemanticCollection> children;
  scanOwnedSubtree(collection.dir, collection, files, children, nameTable);

  std::vector<std::string> keys;
  keys.reserve(files.size());
  for(const OwnedFile& file : files)
    keys.push_back(file.key);

  const ProbabilityJsonResult jsonResult =
      manifestAuthoritative ? ProbabilityJsonResult{} : loadOrCreateProbabilityJson(collection.dir, keys);
  std::vector<ScatteredModelInfo> collectionModels;
  collectionModels.reserve(files.size());
  for(const OwnedFile& file : files)
  {
    const auto         it          = jsonResult.probMap.find(file.key);
    const float        probability = (it != jsonResult.probMap.end()) ? it->second : 1.0f;
    ScatteredModelInfo info{};
    info.path            = file.path;
    info.terrainTypeMask = collection.terrainTypeMask;
    info.variant         = ScatterVariant::eAny;  // folder scan is variant-agnostic
    info.isFoliage       = collection.isFoliage;
    info.probability     = probability;
    collectionModels.push_back(info);
  }
  scaleModelProbabilities(collectionModels, 1.0f);
  models.insert(models.end(), collectionModels.begin(), collectionModels.end());

  // The runtime has one density multiplier per terrain type. Root establishes
  // the global baseline; terrain-semantic folders override their bit. Foliage
  // collections keep independent model weights but cannot express a separate
  // density multiplier without changing the GPU interface.
  if(!manifestAuthoritative)
  {
    if(collection.isRoot)
      applyDensityMultiplier(densityMultipliers, ~0u, jsonResult.densityMultiplier);
    else if(collection.isTerrainType)
      applyDensityMultiplier(densityMultipliers, collection.terrainTypeMask, jsonResult.densityMultiplier);
  }

  for(const SemanticCollection& child : children)
    processSemanticCollection(child, models, densityMultipliers, nameTable, manifestAuthoritative);
}

ScatterVariant variantFromName(const std::string& name)
{
  const std::string n = toLowerCopy(name);
  for(const ScatterVariantName& named : kScatterNamedVariants)
  {
    if(n == named.name)
      return named.variant;
  }
  return ScatterVariant::eAny;  // "default" (the caller rejects other names)
}

// Parses `scatter_manifest.json`:
//
//   { "rock": { "densityMultiplier": 0.16,
//               "variants": { "default": [ {"path": ..., "weight": ..., "foliage": true} ],
//                             "wet":     [ ... ] } } }
//
// Variant keys: "default" or a named variant (wet, damaged, dirty); any other
// key is ignored with a warning.
// Weights are normalized per (type, variant) list, matching how the folder
// scanner normalizes per folder.  Returns false when no manifest is present so
// the caller can fall back to the pure folder scan.
bool loadManifest(const fs::path&                                  rootFolder,
                  std::vector<ScatteredModelInfo>&                 models,
                  float*                                           densityMultipliers,
                  uint32_t&                                        densitySetMask,
                  std::unordered_set<std::string>&                 claimedFileNames,
                  const std::unordered_map<std::string, uint32_t>& nameTable)
{
  const fs::path manifestPath = rootFolder / ScatteredObjectsLoader::kManifestFileName;
  if(!fs::is_regular_file(manifestPath))
    return false;

  std::ifstream  in(manifestPath);
  nlohmann::json root;
  try
  {
    in >> root;
  }
  catch(const std::exception& e)
  {
    LOGE("ScatteredObjectsLoader: Failed to parse '%s': %s\n", manifestPath.string().c_str(), e.what());
    return false;
  }
  if(!root.is_object())
  {
    LOGE("ScatteredObjectsLoader: '%s' root must be a JSON object\n", manifestPath.string().c_str());
    return false;
  }

  // Parse into locals and commit only once every entry is read, so a malformed
  // entry leaves no partial models, densities or claims behind.
  std::vector<ScatteredModelInfo>           parsedModels;
  float                                     parsedDensity[TERRAIN_TYPE_COUNT] = {};
  uint32_t                                  parsedDensityMask                 = 0;
  std::unordered_set<std::string>           parsedClaims;
  try
  {
    for(auto typeIt = root.begin(); typeIt != root.end(); ++typeIt)
    {
      const auto nameIt = nameTable.find(toLowerCopy(typeIt.key()));
      if(nameIt == nameTable.end())
      {
        LOGW("ScatteredObjectsLoader: Unknown terrain type '%s' in manifest; ignored\n", typeIt.key().c_str());
        continue;
      }
      const uint32_t typeMask = nameIt->second;
      const auto&    typeNode = typeIt.value();
      if(!typeNode.is_object())
        continue;

      if(typeNode.contains(kDensityMultiplierKey))
      {
        const float d = readNonnegativeFloat(typeNode[kDensityMultiplierKey], 1.0f);
        for(uint32_t t = 0; t < TERRAIN_TYPE_COUNT; ++t)
          if(typeMask & (1u << t))
          {
            parsedDensity[t] = d;
            parsedDensityMask |= (1u << t);
          }
      }

      const auto variantsIt = typeNode.find("variants");
      if(variantsIt == typeNode.end() || !variantsIt->is_object())
        continue;

      for(auto varIt = variantsIt->begin(); varIt != variantsIt->end(); ++varIt)
      {
        const ScatterVariant variant = variantFromName(varIt.key());
        if(variant == ScatterVariant::eAny && toLowerCopy(varIt.key()) != "default")
        {
          LOGW("ScatteredObjectsLoader: Unknown variant '%s' under '%s' (default, wet, damaged or dirty); ignored\n",
               varIt.key().c_str(), typeIt.key().c_str());
          continue;
        }
        if(!varIt.value().is_array())
          continue;

        std::vector<ScatteredModelInfo> listModels;
        for(const auto& entry : varIt.value())
        {
          if(!entry.is_object() || !entry.contains("path"))
            continue;
          const std::string rel      = entry["path"].get<std::string>();
          const fs::path    fullPath = rootFolder / nvutils::pathFromUtf8(rel);
          if(!fs::is_regular_file(fullPath))
          {
            LOGW("ScatteredObjectsLoader: Manifest references missing model '%s'\n", nvutils::utf8FromPath(fullPath).c_str());
            continue;
          }
          if(!hasNarrowPath(fullPath))
          {
            LOGW("ScatteredObjectsLoader: skipping manifest model '%s': the name is outside the system code page\n",
                 nvutils::utf8FromPath(fullPath).c_str());
            continue;
          }
          ScatteredModelInfo info{};
          info.path            = fullPath;
          info.terrainTypeMask = typeMask;
          info.variant         = variant;
          info.isFoliage       = entry.value("foliage", false);
          info.isCliff         = entry.value("cliff", false);
          info.modelScale      = entry.contains("scale") ? readNonnegativeFloat(entry["scale"], 1.0f) : 1.0f;
          info.probability     = entry.contains("weight") ? readNonnegativeFloat(entry["weight"], 1.0f) : 1.0f;
          if(info.modelScale == 0.0f)
          {
            LOGW("ScatteredObjectsLoader: Manifest scale must be positive for '%s'; entry ignored\n", rel.c_str());
            continue;
          }
          listModels.push_back(info);
          // Claim the file *name*, not the path: a pack that also keeps physical
          // copies of this asset in per-terrain folders must not have those
          // copies scattered a second time by the folder scan.
          parsedClaims.insert(toLowerCopy(fullPath.filename().string()));
        }
        scaleModelProbabilities(listModels, 1.0f);
        parsedModels.insert(parsedModels.end(), listModels.begin(), listModels.end());
      }
    }
  }
  catch(const std::exception& e)
  {
    // Malformed paths or flags discard the manifest; the folder scan starts with no partial state.
    LOGE("ScatteredObjectsLoader: '%s' has a malformed entry: %s\n", manifestPath.string().c_str(), e.what());
    models.clear();
    densitySetMask = 0;
    claimedFileNames.clear();
    return false;
  }

  models.insert(models.end(), parsedModels.begin(), parsedModels.end());
  for(uint32_t t = 0; t < TERRAIN_TYPE_COUNT; ++t)
    if(parsedDensityMask & (1u << t))
      densityMultipliers[t] = parsedDensity[t];
  densitySetMask |= parsedDensityMask;
  claimedFileNames.insert(parsedClaims.begin(), parsedClaims.end());

  LOGI(" Manifest '%s': %zu entries\n", ScatteredObjectsLoader::kManifestFileName, parsedModels.size());
  return true;
}

}  // namespace

// A model folder is one kind of thing: if any asset in it is foliage, they all
// are. `foliage` defaults to false and is set per manifest entry, so the only
// failure mode is a missed flag, and walk-mode collision turns an unflagged
// grass patch into a chest-high invisible wall. Any flagged sibling therefore
// promotes the folder (the packs in use keep foliage and props apart); the
// promotions are logged by name so a mixed folder would be visible.
void ScatteredObjectsLoader::propagateFoliageWithinFolders()
{
  std::unordered_map<std::string, bool> folderHasFoliage;
  for(const ScatteredModelInfo& m : m_models)
    folderHasFoliage[m.path.parent_path().generic_string()] |= m.isFoliage;

  uint32_t promoted = 0;
  for(ScatteredModelInfo& m : m_models)
  {
    if(m.isFoliage)
      continue;
    const auto it = folderHasFoliage.find(m.path.parent_path().generic_string());
    if(it == folderHasFoliage.end() || !it->second)
      continue;

    m.isFoliage = true;
    if(promoted < 32)  // enough to diagnose a pack without flooding the log
      LOGW(
          "ScatteredObjectsLoader: '%s' is missing \"foliage\": true but a sibling has it; treating as foliage "
          "(pass-through for player collision)\n",
          m.path.filename().string().c_str());
    ++promoted;
  }

  if(promoted != 0)
    LOGW("ScatteredObjectsLoader: promoted %u model(s) to foliage from their folder\n", promoted);
}

// Recursive semantic hierarchy: root/nonsemantic descendants are global;
// terrain-type and foliage directories own their recursive nonsemantic files;
// nested semantic directories start a new collection; and any directory whose
// name contains "ignore" is pruned together with its descendants.
bool ScatteredObjectsLoader::loadFromFolder(const fs::path& rootFolder)
{
  nvutils::ScopedTimer timer("Loading scattered objects");

  m_models.clear();
  for(uint32_t t = 0; t < TERRAIN_TYPE_COUNT; ++t)
    m_densityMultiplier[t] = 1.0f;

  if(rootFolder.empty())
    return false;

  if(fs::is_regular_file(rootFolder))
  {
    if(isGltfFile(rootFolder))
    {
      ScatteredModelInfo single{};
      single.path            = rootFolder;
      single.terrainTypeMask = ~0u;
      m_models.push_back(single);
      return true;
    }
    return false;
  }

  if(!fs::exists(rootFolder) || !fs::is_directory(rootFolder))
  {
    LOGW("ScatteredObjectsLoader: Invalid folder '%s'\n", rootFolder.string().c_str());
    return false;
  }

  const auto& nameTable = terrainTypeByName();

  // A manifest is authoritative for whatever it lists.  The folder scan still
  // runs afterwards so unlisted models keep working by drop-in, but anything the
  // manifest already claimed (by file name, so physical duplicates of a listed
  // asset in other folders are caught too) is filtered out of the scan results.
  std::unordered_set<std::string> claimedFileNames;
  // Densities are collected into a side buffer and applied after the folder
  // scan, NOT written straight into m_densityMultiplier: processSemanticCollection
  // *assigns* multipliers (applyDensityMultiplier overwrites rather than scales)
  // and the root collection's multiplier covers every terrain type, so values
  // written before the scan could be reset to 1.0 by it.
  float    manifestDensity[TERRAIN_TYPE_COUNT] = {};
  uint32_t manifestDensityMask                 = 0;
  const bool hasManifest = loadManifest(rootFolder, m_models, manifestDensity, manifestDensityMask, claimedFileNames, nameTable);

  std::vector<ScatteredModelInfo> scanned;
  SemanticCollection              rootCollection;
  rootCollection.dir             = rootFolder;
  rootCollection.terrainTypeMask = ~0u;
  rootCollection.isRoot          = true;
  processSemanticCollection(rootCollection, scanned, m_densityMultiplier, nameTable, hasManifest);

  uint32_t supersededByManifest = 0;
  for(ScatteredModelInfo& info : scanned)
  {
    if(hasManifest)
    {
      if(claimedFileNames.count(toLowerCopy(info.path.filename().string())) != 0)
      {
        supersededByManifest++;
        continue;
      }
    }
    m_models.push_back(info);
  }
  if(supersededByManifest != 0)
    LOGI(" Manifest superseded %u folder-scanned model(s)\n", supersededByManifest);

  // Manifest density wins over anything the folder scan just assigned.
  for(uint32_t t = 0; t < TERRAIN_TYPE_COUNT; ++t)
  {
    if(manifestDensityMask & (1u << t))
      m_densityMultiplier[t] = manifestDensity[t];
  }
  if(hasManifest)
  {
    LOGI(" Scatter density multipliers: water=%.2f ground=%.2f lowVeg=%.2f medVeg=%.2f highVeg=%.2f road=%.2f snow=%.2f shore=%.2f rock=%.2f\n",
         m_densityMultiplier[TERRAIN_TYPE_WATER], m_densityMultiplier[TERRAIN_TYPE_GROUND],
         m_densityMultiplier[TERRAIN_TYPE_LOW_VEGETATION], m_densityMultiplier[TERRAIN_TYPE_MED_VEGETATION],
         m_densityMultiplier[TERRAIN_TYPE_HIGH_VEGETATION], m_densityMultiplier[TERRAIN_TYPE_ROAD],
         m_densityMultiplier[TERRAIN_TYPE_SNOW], m_densityMultiplier[TERRAIN_TYPE_SHORE], m_densityMultiplier[TERRAIN_TYPE_ROCK]);
  }

  // Deduplicate on (path, terrain type, variant), NOT on path alone: sharing one
  // asset across several terrain types is the entire point of the manifest, so
  // the same path legitimately appears more than once with different masks and
  // weights.  ScatteredObjectsDx12 still loads each distinct path only once.
  auto key = [](const ScatteredModelInfo& m) { return std::tie(m.path, m.terrainTypeMask, m.variant); };
  std::sort(m_models.begin(), m_models.end(),
            [&](const ScatteredModelInfo& a, const ScatteredModelInfo& b) { return key(a) < key(b); });
  m_models.erase(std::unique(m_models.begin(), m_models.end(),
                             [&](const ScatteredModelInfo& a, const ScatteredModelInfo& b) { return key(a) == key(b); }),
                 m_models.end());

  if(m_models.empty())
  {
    LOGW("ScatteredObjectsLoader: No GLTF/GLB files found under '%s'\n", rootFolder.string().c_str());
    return false;
  }

  propagateFoliageWithinFolders();

  uint32_t anyCount = 0, typedCount = 0, foliageCount = 0;
  for(const auto& m : m_models)
  {
    if(m.terrainTypeMask == ~0u)
      anyCount++;
    else
      typedCount++;
    if(m.isFoliage)
      foliageCount++;
  }
  LOGI(" Found %zu models (%u global, %u terrain-typed, %u foliage)\n", m_models.size(), anyCount, typedCount, foliageCount);
  return true;
}
