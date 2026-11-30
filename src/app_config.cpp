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

#include "app_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <type_traits>
#include <set>
#include <string>
#include <unordered_map>

#include <tinygltf/json.hpp>
#include <glm/gtc/constants.hpp>

#include "nvutils/file_operations.hpp"
#include "nvutils/logger.hpp"

#include "app_common.hpp"
#include "forest_element.hpp"
#include "app_ui.hpp"
#include "scene.hpp"
#include "cache_stream.hpp"

// appconfig::Config implementation. Two big jobs:
//   * loadFromFile parses the JSON into the strongly-typed ConfigValues
//     struct. JSON paths (terrain maps, biome folder, materials, etc.) are
//     resolved relative to the config file, not CWD, so a user can pass
//     a config file from anywhere.
//   * applyUiParameters / saveAllParameters move runtime UI state in and
//     out of the JSON. saveAllParameters re-parses the *original* JSON
//     and overlays known keys on top so unknown / forward-compatible
//     keys survive a round-trip.
//
// A few load-time keys also accept snake_case or all-lowercase aliases
// (scatterradius, sl_project_id, the terrain map keys); saveAll emits
// camelCase only.
//
// Every key lookup is recorded (ConsumedKeys below) so that, once a file has
// been read end to end, the keys nobody asked for can be reported: a typo
// such as "windStrenght" is otherwise silently ignored.

namespace appconfig {

namespace {

// `value` is UTF-8 (JSON text); the result is a native path.
std::filesystem::path resolveConfigValuePath(const std::filesystem::path& basePath, const std::string& value)
{
  std::filesystem::path resolved = nvutils::pathFromUtf8(value);
  if(resolved.is_relative())
    resolved = basePath / resolved;
  return resolved;
}

// The native narrow form of a resolved config path (the asset loaders open
// files by narrow name); "" with an error naming `key` when the path has no
// narrow form (a character outside the system code page).
std::string narrowConfigPath(const std::filesystem::path& path, const char* key)
{
  try
  {
    return path.string();
  }
  catch(const std::system_error&)
  {
    LOGE("Config: '%s' names a path outside the system code page; ignored: %s\n", key, nvutils::utf8FromPath(path).c_str());
    return {};
  }
}

// Inverse of resolveConfigValuePath for saving: relative to the config file
// when possible, so a saved config stays valid when its folder moves. `value`
// is a native-encoded path string; the result is UTF-8 for the JSON file.
std::string configRelativePath(const std::filesystem::path& basePath, const std::string& value)
{
  if(value.empty())
    return value;
  // A command-line path is relative to the working directory, not to the file.
  std::error_code       ec;
  std::filesystem::path path = std::filesystem::absolute(std::filesystem::path(value), ec);
  if(ec)
    path = std::filesystem::path(value);
  const std::filesystem::path relative = basePath.empty() ? std::filesystem::path() : path.lexically_relative(basePath);
  return relative.empty() ? nvutils::utf8FromPath(path) : nvutils::utf8FromPath(relative.generic_wstring());
}

// ----------------------------------------------------------------------------
// Unknown-key detection.
//
// Every helper that looks a key up on a JSON object records the (object, key)
// pair, present or not. Once the file has been read end to end -- load-time
// keys in loadFromFile, UI state in the first applyUiParameters after it --
// reportUnknownKeys warns about every key of an inspected object that no reader
// asked for. A warning only: saveAllParameters preserves unknown keys on
// purpose. The two passes parse the same text into two trees, so each pass
// folds its node pointers into path strings ("rendering.fog.color") before the
// tree goes away. Objects no reader inspected are skipped (a loader that does
// not use these helpers, or free-form data), except the root, whose children
// are always checked. File-static: one Config, loaded from one thread.
// ----------------------------------------------------------------------------

struct ConsumedKeys
{
  // Current pass, per object node. Folded into the path sets below at the end
  // of the pass, when the tree it points into goes away.
  std::unordered_map<const nlohmann::json*, std::set<std::string>> byNode;
  // All passes so far: paths of inspected objects, and "<object path>.<key>"
  // for every lookup made on them.
  std::set<std::string> objects;
  std::set<std::string> keys;
  // Set by loadFromFile, cleared by the report at the end of the first
  // applyUiParameters that follows it.
  bool reportPending = false;
};
ConsumedKeys s_consumedKeys;

void noteKey(const nlohmann::json& node, const char* key)
{
  s_consumedKeys.byNode[&node].insert(key);
}

// node.contains(key) that also records the lookup. Every key access in the
// parsers goes through this (or through noteKey) so the report sees it.
bool jHas(const nlohmann::json& node, const char* key)
{
  noteKey(node, key);
  return node.contains(key);
}

std::string jChildPath(const std::string& parent, const std::string& key)
{
  return parent.empty() ? key : parent + "." + key;
}

std::string jElementPath(const std::string& parent, size_t index)
{
  return parent + "[" + std::to_string(index) + "]";
}

void foldConsumedKeysRec(const nlohmann::json& node, const std::string& path)
{
  if(node.is_array())
  {
    for(size_t i = 0; i < node.size(); ++i)
      foldConsumedKeysRec(node[i], jElementPath(path, i));
    return;
  }
  if(!node.is_object())
    return;

  const auto it = s_consumedKeys.byNode.find(&node);
  if(it != s_consumedKeys.byNode.end())
  {
    s_consumedKeys.objects.insert(path);
    for(const std::string& key : it->second)
      s_consumedKeys.keys.insert(jChildPath(path, key));
  }
  for(const auto& item : node.items())
    foldConsumedKeysRec(item.value(), jChildPath(path, item.key()));
}

// Turn the current pass's per-node records into path strings and drop the
// node pointers, which are about to dangle.
void foldConsumedKeys(const nlohmann::json& root)
{
  foldConsumedKeysRec(root, {});
  s_consumedKeys.byNode.clear();
}

void reportUnknownKeysRec(const nlohmann::json& node, const std::string& path)
{
  if(node.is_array())
  {
    for(size_t i = 0; i < node.size(); ++i)
      reportUnknownKeysRec(node[i], jElementPath(path, i));
    return;
  }
  if(!node.is_object())
    return;

  const bool inspected = path.empty() || s_consumedKeys.objects.count(path) != 0;
  for(const auto& item : node.items())
  {
    if(inspected && s_consumedKeys.keys.count(jChildPath(path, item.key())) == 0)
      LOGW("Config: unknown key '%s' in %s (ignored)\n", item.key().c_str(), path.empty() ? "<root>" : path.c_str());
    reportUnknownKeysRec(item.value(), jChildPath(path, item.key()));
  }
}

// Warn once per key that no pass recorded, then forget everything: the next
// load starts from a clean record.
void reportUnknownKeys(const nlohmann::json& root)
{
  reportUnknownKeysRec(root, {});
  s_consumedKeys = ConsumedKeys{};
}

// Invalid types or numbers leave the current value unchanged.
template <typename T>
void jLoad(const nlohmann::json& j, const char* key, T& target)
{
  if(!jHas(j, key))
    return;
  try
  {
    const auto& value = j.at(key);
    if constexpr(std::is_integral_v<T> && !std::is_same_v<T, bool>)
    {
      bool inRange = false;
      if(value.is_number_unsigned())
        inRange = value.get<uint64_t>() <= uint64_t(std::numeric_limits<T>::max());
      else if(value.is_number_integer())
      {
        const int64_t number = value.get<int64_t>();
        inRange              = number >= int64_t(std::numeric_limits<T>::lowest())
                  && (number < 0 || uint64_t(number) <= uint64_t(std::numeric_limits<T>::max()));
      }
      if(!inRange)
      {
        LOGE("Invalid JSON field '%s': expected an integer within the destination range\n", key);
        return;
      }
    }
    else if constexpr(std::is_floating_point_v<T>)
    {
      const double number = value.get<double>();
      if(!std::isfinite(number) || number < double(std::numeric_limits<T>::lowest())
         || number > double(std::numeric_limits<T>::max()))
      {
        LOGE("Invalid JSON field '%s': expected a finite number within the destination range\n", key);
        return;
      }
    }
    target = value.get<T>();
  }
  catch(const std::exception& e)
  {
    LOGE("Invalid JSON field '%s': %s\n", key, e.what());
  }
}

void applyJsonBool(const nlohmann::json& json, const char* key, bool& target)
{
  jLoad(json, key, target);
}

void applyJsonFloat(const nlohmann::json& json, const char* key, float& target)
{
  jLoad(json, key, target);
}

void applyJsonUint32(const nlohmann::json& json, const char* key, uint32_t& target)
{
  jLoad(json, key, target);
}

void applyJsonString(const nlohmann::json& json, const char* key, std::string& target, const std::filesystem::path& basePath)
{
  if(!jHas(json, key))
    return;
  try
  {
    std::string value = json.at(key).get<std::string>();
    if(!value.empty())
    {
      target = narrowConfigPath(resolveConfigValuePath(basePath, value), key);
    }
  }
  catch(const std::exception& e)
  {
    LOGE("Invalid JSON field '%s': %s\n", key, e.what());
  }
}

void applyJsonPlainString(const nlohmann::json& json, const char* key, std::string& target)
{
  jLoad(json, key, target);
}

// Alias-list overloads.  Every listed spelling is read, in order, so a file
// carrying two of them behaves exactly like two single-key calls: both are
// recorded as known keys and the last one present wins.
void applyJsonFloat(const nlohmann::json& json, std::initializer_list<const char*> keys, float& target)
{
  for(const char* key : keys)
    applyJsonFloat(json, key, target);
}

void applyJsonUint32(const nlohmann::json& json, std::initializer_list<const char*> keys, uint32_t& target)
{
  for(const char* key : keys)
    applyJsonUint32(json, key, target);
}

void applyJsonString(const nlohmann::json& json, std::initializer_list<const char*> keys, std::string& target, const std::filesystem::path& basePath)
{
  for(const char* key : keys)
    applyJsonString(json, key, target, basePath);
}

void applyJsonPlainString(const nlohmann::json& json, std::initializer_list<const char*> keys, std::string& target)
{
  for(const char* key : keys)
    applyJsonPlainString(json, key, target);
}

terraingen::HeightMapFormat parseHeightFormat(const std::string& value)
{
  const std::string lowered = scene::toLowerCopy(value);
  if(lowered == "exr" || lowered == "raw" || lowered == "float" || lowered == "float32")
  {
    return terraingen::HeightMapFormat::eExrRaw;
  }
  if(lowered != "normalized")
    LOGW("Config: unknown height map format '%s', reading the map as normalized\n", value.c_str());
  return terraingen::HeightMapFormat::eNormalized;
}

terraingen::NormalMapSpace parseNormalSpace(const std::string& value)
{
  const std::string lowered = scene::toLowerCopy(value);
  if(lowered == "dx" || lowered == "directx")
  {
    return terraingen::NormalMapSpace::eDirectX;
  }
  if(lowered != "opengl" && lowered != "gl")
    LOGW("Config: unknown normal map space '%s', reading the map as OpenGL\n", value.c_str());
  return terraingen::NormalMapSpace::eOpenGL;
}

// ----------------------------------------------------------------------------
// Terrain-spec helpers.  Free functions with explicit parameters (no implicit
// captured state) so each step of parseTerrainSpec is readable on its own.
// ----------------------------------------------------------------------------

// Parse maps.height (string or { file, format } object); may set heightFormatSet.
void parseHeightMapNode(const nlohmann::json& node, const std::filesystem::path& basePath, terraingen::TerrainMapSpec& mapSpec, bool& heightFormatSet)
{
  if(node.is_string())
  {
    try
    {
      mapSpec.heightMap =
          narrowConfigPath(resolveConfigValuePath(basePath, node.get<std::string>()), "terrain.geometry.maps.heightMap");
    }
    catch(const std::exception& e)
    {
      LOGE("Invalid JSON field 'terrain.geometry.maps.height': %s\n", e.what());
    }
    return;
  }
  if(!node.is_object())
  {
    LOGE("Invalid JSON field 'terrain.geometry.maps.height': expected string or object\n");
    return;
  }
  applyJsonString(node, "file", mapSpec.heightMap, basePath);
  if(jHas(node, "format"))
  {
    if(node.at("format").is_string())
    {
      mapSpec.heightFormat = parseHeightFormat(node.at("format").get<std::string>());
      heightFormatSet      = true;
    }
    else
    {
      LOGE("Invalid JSON field 'terrain.geometry.maps.height.format': expected string\n");
    }
  }
}

// Parse maps.normal (string or { file, space } object).
void parseNormalMapNode(const nlohmann::json& node, const std::filesystem::path& basePath, terraingen::TerrainMapSpec& mapSpec)
{
  if(node.is_string())
  {
    try
    {
      mapSpec.normalMap =
          narrowConfigPath(resolveConfigValuePath(basePath, node.get<std::string>()), "terrain.geometry.maps.normalMap");
    }
    catch(const std::exception& e)
    {
      LOGE("Invalid JSON field 'terrain.geometry.maps.normal': %s\n", e.what());
    }
    return;
  }
  if(!node.is_object())
  {
    LOGE("Invalid JSON field 'terrain.geometry.maps.normal': expected string or object\n");
    return;
  }
  applyJsonString(node, "file", mapSpec.normalMap, basePath);
  if(jHas(node, "space"))
  {
    if(node.at("space").is_string())
      mapSpec.normalSpace = parseNormalSpace(node.at("space").get<std::string>());
    else
      LOGE("Invalid JSON field 'terrain.geometry.maps.normal.space': expected string\n");
  }
}

// Parse maps.attributes (array of attribute-map specs).
void parseAttributeMaps(const nlohmann::json& node, const std::filesystem::path& basePath, terraingen::TerrainMapSpec& mapSpec)
{
  if(!node.is_array())
  {
    LOGE("Invalid JSON field 'terrain.geometry.maps.attributes': expected array\n");
    return;
  }
  mapSpec.attributeMaps.clear();
  for(const auto& entry : node)
  {
    if(!entry.is_object())
      continue;
    terraingen::TerrainAttributeMapSpec spec{};
    applyJsonString(entry, "file", spec.path, basePath);
    applyJsonPlainString(entry, {"channelOrder", "channel_order"}, spec.channelOrder);
    applyJsonFloat(entry, {"threshold", "waterThreshold", "water_threshold"}, spec.threshold);
    if(jHas(entry, "channels") && entry.at("channels").is_object())
    {
      const auto& channels = entry.at("channels");
      if(jHas(channels, "r") && channels.at("r").is_string())
        spec.channelMeaning[0] = channels.at("r").get<std::string>();
      if(jHas(channels, "g") && channels.at("g").is_string())
        spec.channelMeaning[1] = channels.at("g").get<std::string>();
      if(jHas(channels, "b") && channels.at("b").is_string())
        spec.channelMeaning[2] = channels.at("b").get<std::string>();
      if(jHas(channels, "a") && channels.at("a").is_string())
        spec.channelMeaning[3] = channels.at("a").get<std::string>();
    }
    if(!spec.path.empty())
      mapSpec.attributeMaps.push_back(std::move(spec));
  }
}

// Resolve the first matching string-valued key under node into a path.
void applyTexturePath(const nlohmann::json& node, std::initializer_list<const char*> keys, std::string& target, const std::filesystem::path& basePath)
{
  for(const char* key : keys)
  {
    if(!jHas(node, key))
      continue;
    if(node.at(key).is_string())
    {
      std::string value = node.at(key).get<std::string>();
      if(!value.empty())
      {
        target = narrowConfigPath(resolveConfigValuePath(basePath, value), key);
      }
      return;
    }
    LOGE("Invalid JSON field '%s': expected string\n", key);
    return;
  }
}

// Fill a TerrainMaterialTextureSet from a JSON object.
void parseMaterialTextureSet(const nlohmann::json& node, TerrainMaterialTextureSet& target, const std::filesystem::path& basePath)
{
  if(!node.is_object())
  {
    LOGE("Invalid JSON field 'terrain.materials.*': expected object\n");
    return;
  }
  applyTexturePath(node, {"basecolor", "baseColor", "baseColorMap", "basecolorMap"}, target.baseColor, basePath);
  applyTexturePath(node, {"normal", "normalMap"}, target.normal, basePath);
  applyTexturePath(node, {"metallicRoughness", "metallicRoughnessMap", "metallic_roughness"}, target.metallicRoughness, basePath);
  applyTexturePath(node, {"metallic", "metallicMap"}, target.metallic, basePath);
  applyTexturePath(node, {"roughness", "roughnessMap"}, target.roughness, basePath);
  applyTexturePath(node, {"opacity", "opacityMap", "alpha", "alphaMap", "transparency"}, target.opacity, basePath);
  applyTexturePath(node, {"displacement", "displacementMap"}, target.displacement, basePath);
  applyTexturePath(node, {"occlusion", "occlusionMap", "ao", "ambientOcclusion"}, target.occlusion, basePath);
}

// Return true if any path in the texture set is non-empty.
bool hasAnyTexture(const TerrainMaterialTextureSet& set)
{
  return !set.baseColor.empty() || !set.normal.empty() || !set.metallicRoughness.empty() || !set.metallic.empty()
         || !set.roughness.empty() || !set.opacity.empty() || !set.displacement.empty() || !set.occlusion.empty();
}

// Parse a materials.* node (bare string folder, or { folder, variants } object).
// The folder resolves against the config file's folder, as every other path key.
void parseMaterialTypeNode(const nlohmann::json& node, TerrainMaterialType& target, const std::filesystem::path& basePath)
{
  target.variants.clear();
  target.folder.clear();
  if(node.is_string())
  {
    if(!node.get<std::string>().empty())
      target.folder = narrowConfigPath(resolveConfigValuePath(basePath, node.get<std::string>()), "terrain.materials");
    return;
  }
  if(!node.is_object())
  {
    LOGE("Invalid JSON field 'terrain.materials.*': expected object\n");
    return;
  }

  if(jHas(node, "folder") && node.at("folder").is_string() && !node.at("folder").get<std::string>().empty())
    target.folder = narrowConfigPath(resolveConfigValuePath(basePath, node.at("folder").get<std::string>()), "terrain.materials.folder");

  if(jHas(node, "variants") && node.at("variants").is_object())
  {
    const auto& variantsNode = node.at("variants");
    for(auto it = variantsNode.begin(); it != variantsNode.end(); ++it)
    {
      // Variant names are free-form, so every one of them is a known key.
      noteKey(variantsNode, it.key().c_str());
      if(!it.value().is_object())
      {
        LOGE("Invalid JSON field 'terrain.materials.*.variants.%s': expected object\n", it.key().c_str());
        continue;
      }
      TerrainMaterialVariant variant{};
      variant.name = it.key();
      parseMaterialTextureSet(it.value(), variant.textures, basePath);
      if(hasAnyTexture(variant.textures))
        target.variants.push_back(std::move(variant));
    }
  }
  else
  {
    TerrainMaterialVariant variant{};
    variant.name = "default";
    parseMaterialTextureSet(node, variant.textures, basePath);
    if(hasAnyTexture(variant.textures))
      target.variants.push_back(std::move(variant));
  }
}

void parseTerrainSpec(const nlohmann::json& json, const std::filesystem::path& basePath, TerrainSettings& terrain)
{
  const nlohmann::json* terrainNode = nullptr;
  if(jHas(json, "terrain"))
    terrainNode = &json.at("terrain");

  if(terrainNode == nullptr)
    return;

  const auto& terrainRoot = *terrainNode;
  if(!terrainRoot.is_object())
  {
    LOGE("Invalid JSON field 'terrain': expected object\n");
    return;
  }

  const nlohmann::json* geometryNode = nullptr;
  if(jHas(terrainRoot, "geometry"))
    geometryNode = &terrainRoot.at("geometry");

  const nlohmann::json* mapsNode = nullptr;
  if(geometryNode == nullptr)
  {
    LOGE("Missing required JSON field 'terrain.geometry'\n");
  }
  else
  {
    const auto& geometry = *geometryNode;
    if(!geometry.is_object())
    {
      LOGE("Invalid JSON field 'terrain.geometry': expected object\n");
      return;
    }

    applyJsonFloat(geometry, "terrainsizex", terrain.sizeOverride.x);
    applyJsonFloat(geometry, "terrainsizey", terrain.sizeOverride.y);
    applyTexturePath(geometry, {"laz"}, terrain.sourceTerrainFolder, basePath);

    if(jHas(geometry, "maps"))
      mapsNode = &geometry.at("maps");
  }

  if(mapsNode != nullptr)
  {
    const auto& maps = *mapsNode;
    if(!maps.is_object())
    {
      LOGE("Invalid JSON field 'terrain.geometry.maps': expected object\n");
      return;
    }

    terrain.useMapSpec = true;

    applyJsonString(maps, {"albedo", "albedoMap"}, terrain.mapSpec.albedoMap, basePath);

    bool heightFormatSet = false;
    if(jHas(maps, "height"))
      parseHeightMapNode(maps.at("height"), basePath, terrain.mapSpec, heightFormatSet);
    if(jHas(maps, "heightMap"))
      parseHeightMapNode(maps.at("heightMap"), basePath, terrain.mapSpec, heightFormatSet);
    if(!heightFormatSet && !terrain.mapSpec.heightMap.empty())
    {
      std::filesystem::path extPath(terrain.mapSpec.heightMap);
      if(nvutils::extensionMatches(extPath, ".exr"))
      {
        terrain.mapSpec.heightFormat = terraingen::HeightMapFormat::eExrRaw;
      }
    }

    if(jHas(maps, "normal"))
      parseNormalMapNode(maps.at("normal"), basePath, terrain.mapSpec);
    if(jHas(maps, "normalMap"))
      parseNormalMapNode(maps.at("normalMap"), basePath, terrain.mapSpec);

    applyJsonFloat(maps, {"vegetationDensityThreshold", "vegetation_density_threshold"}, terrain.mapSpec.vegetationDensityThreshold);
    applyJsonFloat(maps, {"vegetationDensityScale", "vegetation_density_scale"}, terrain.mapSpec.vegetationDensityScale);
    applyJsonFloat(maps, {"vegetationHighLumaThreshold", "vegetation_high_luma_threshold"}, terrain.mapSpec.vegetationHighLumaThreshold);
    applyJsonFloat(maps, {"vegetationMediumLumaThreshold", "vegetation_medium_luma_threshold"},
                   terrain.mapSpec.vegetationMediumLumaThreshold);

    // Per-vegetation-level density maps (optional, override attribute-based classification)
    applyJsonString(maps, {"lowVegetationDensityMap", "low_vegetation_density_map"}, terrain.mapSpec.lowVegetationDensityMap, basePath);
    applyJsonString(maps, {"mediumVegetationDensityMap", "medium_vegetation_density_map"},
                    terrain.mapSpec.mediumVegetationDensityMap, basePath);
    applyJsonString(maps, {"highVegetationDensityMap", "high_vegetation_density_map"},
                    terrain.mapSpec.highVegetationDensityMap, basePath);

    if(jHas(maps, "attributes"))
      parseAttributeMaps(maps.at("attributes"), basePath, terrain.mapSpec);
    if(jHas(maps, "attributeMaps"))
      parseAttributeMaps(maps.at("attributeMaps"), basePath, terrain.mapSpec);
  }

  if(jHas(terrainRoot, "materials") && terrainRoot.at("materials").is_object())
  {
    const auto& materialsNode = terrainRoot.at("materials");
    for(const app_common::TerrainTypeName& tt : app_common::kTerrainTypeNames)
    {
      if(jHas(materialsNode, tt.jsonName))
        parseMaterialTypeNode(materialsNode.at(tt.jsonName), terrain.materialTextures.byType(tt.type), basePath);
    }
  }
}

// ── audio ──────────────────────────────────────────────────────────────────
// The scene's sound, parsed out of the top-level `audio` object.
//
// Paths resolve against `audio.folder` when that key is present, and against
// the config file's own directory otherwise. The folder indirection exists so
// a scene can say `"folder": "audio"` once and then name clips as
// `footsteps/step_grass.mp3` -- the alternative is repeating `audio\\` on
// forty lines, which is exactly the kind of thing that goes stale when the
// tree is reorganized.
//
// A ClipSet accepts either shorthand or longhand:
//   "jump": ["player/voice/jump_grunt_01.mp3", "..."]         -- files only
//   "jump": {"files": [...], "volume": 0.8, "pitchJitter": 0}  -- with knobs
// The array form covers most of the file and keeps it readable; the object
// form exists for the handful of sets that need a level trim.

std::string audioClipPath(const std::filesystem::path& audioRoot, const std::string& value)
{
  const std::filesystem::path p = nvutils::pathFromUtf8(value);
  return narrowConfigPath(p.is_absolute() ? p : (audioRoot / p).lexically_normal(), "audio clip");
}

void parseClipSet(const nlohmann::json& parent, const char* key, const std::filesystem::path& audioRoot, audio::ClipSet& target)
{
  if(!jHas(parent, key))
    return;
  const nlohmann::json& node = parent.at(key);

  const nlohmann::json* filesNode = nullptr;
  if(node.is_array())
  {
    filesNode = &node;
  }
  else if(node.is_object())
  {
    applyJsonFloat(node, "volume", target.volume);
    applyJsonFloat(node, "pitchJitter", target.pitchJitter);
    applyJsonFloat(node, "sliceSeconds", target.sliceSeconds);
    applyJsonFloat(node, "fadeSeconds", target.fadeSeconds);
    applyJsonFloat(node, "fadeFraction", target.fadeFraction);
    applyJsonBool(node, "onsetAligned", target.onsetAligned);
    applyJsonBool(node, "onsetStrongest", target.onsetStrongest);
    applyJsonFloat(node, "normalizePeak", target.normalizePeak);
    applyJsonFloat(node, "minDistance", target.minDistance);
    applyJsonFloat(node, "maxDistance", target.maxDistance);
    // Times and distances become sample counts and ranges: no negative values.
    // The inverse distance model divides by minDistance, so it keeps 1 cm.
    target.sliceSeconds = std::max(0.f, target.sliceSeconds);
    target.fadeSeconds  = std::max(0.f, target.fadeSeconds);
    target.minDistance  = std::max(0.01f, target.minDistance);
    // The attenuation ends no closer than it starts (miniaudio applies none
    // when max <= min).
    target.maxDistance = std::max(target.minDistance, target.maxDistance);
    // The slider's range: a jitter of 1 or more draws pitches <= 0.
    target.pitchJitter = std::clamp(target.pitchJitter, 0.f, 0.5f);
    if(jHas(node, "files") && node.at("files").is_array())
      filesNode = &node.at("files");
  }
  // A clip path outside the system code page comes back empty (logged): skip it.
  const auto addClip = [&](const std::string& value) {
    std::string path = audioClipPath(audioRoot, value);
    if(!path.empty())
      target.files.push_back(std::move(path));
  };
  if(node.is_string())
  {
    // A single clip needs no brackets.
    addClip(node.get<std::string>());
    return;
  }

  if(filesNode == nullptr)
    return;
  for(const auto& entry : *filesNode)
  {
    if(entry.is_string())
      addClip(entry.get<std::string>());
  }
}

// Footstep sets are keyed by terrain-type NAME rather than by index, so the
// config stays readable and survives any future reordering of the
// terraingen::TerrainType enum. The names are app_common::kTerrainTypeNames --
// the same spellings the terrain materials section uses
// (`terrain.materials.<type>`), so a scene author only has to learn them once.
void parseFootsteps(const nlohmann::json& parent, const std::filesystem::path& audioRoot, audio::FootstepSettings& target)
{
  if(!jHas(parent, "footsteps") || !parent.at("footsteps").is_object())
    return;
  const nlohmann::json& node = parent.at("footsteps");

  applyJsonFloat(node, "crouchGain", target.crouchGain);
  applyJsonFloat(node, "crouchPitch", target.crouchPitch);
  target.crouchPitch = std::clamp(target.crouchPitch, 0.6f, 1.2f);  // the slider's range
  parseClipSet(node, "default", audioRoot, target.defaultSteps);

  // Standing water, keyed on the baked depth rather than on a terrain type;
  // `water` below is the material map's authored water cells.
  parseClipSet(node, "waterShallow", audioRoot, target.waterShallow);
  parseClipSet(node, "waterDeep", audioRoot, target.waterDeep);
  applyJsonFloat(node, "waterOnsetDepth", target.waterOnsetDepth);
  applyJsonFloat(node, "waterDeepDepth", target.waterDeepDepth);
  // Dry ground has depth 0: a negative onset would make every step a water step.
  target.waterOnsetDepth = std::max(0.0f, target.waterOnsetDepth);
  target.waterDeepDepth  = std::max(target.waterOnsetDepth, target.waterDeepDepth);

  for(const app_common::TerrainTypeName& tt : app_common::kTerrainTypeNames)
    parseClipSet(node, tt.jsonName, audioRoot, target.byTerrainType[tt.type]);
}

void parseAudioSpec(const nlohmann::json& root, const std::filesystem::path& basePath, audio::Settings& target)
{
  if(!jHas(root, "audio") || !root.at("audio").is_object())
    return;
  const nlohmann::json& node = root.at("audio");

  applyJsonBool(node, "enabled", target.enabled);
  applyJsonFloat(node, "masterVolume", target.masterVolume);
  applyJsonFloat(node, "dopplerFactor", target.dopplerFactor);
  target.dopplerFactor = std::max(0.0f, target.dopplerFactor);  // miniaudio applies doppler only above 0

  std::filesystem::path audioRoot = basePath;
  if(jHas(node, "folder") && node.at("folder").is_string())
  {
    const std::string folder = node.at("folder").get<std::string>();
    audioRoot                = resolveConfigValuePath(basePath, folder);
  }

  if(jHas(node, "volumes") && node.at("volumes").is_object())
  {
    const nlohmann::json& vol = node.at("volumes");
    applyJsonFloat(vol, "ambience", target.busVolume[audio::eBusAmbience]);
    applyJsonFloat(vol, "footsteps", target.busVolume[audio::eBusFootsteps]);
    applyJsonFloat(vol, "player", target.busVolume[audio::eBusPlayer]);
    applyJsonFloat(vol, "aircraft", target.busVolume[audio::eBusAircraft]);
    applyJsonFloat(vol, "spell", target.busVolume[audio::eBusSpell]);
  }

  parseFootsteps(node, audioRoot, target.footsteps);

  if(jHas(node, "ambience") && node.at("ambience").is_object())
  {
    const nlohmann::json& amb = node.at("ambience");
    parseClipSet(amb, "wind", audioRoot, target.ambience.windBed);
    parseClipSet(amb, "canopy", audioRoot, target.ambience.canopyFar);
    parseClipSet(amb, "leaves", audioRoot, target.ambience.leavesNear);
    parseClipSet(amb, "birds", audioRoot, target.ambience.birds);
    applyJsonFloat(amb, "birdMinInterval", target.ambience.birdMinInterval);
    applyJsonFloat(amb, "birdMaxInterval", target.ambience.birdMaxInterval);
    applyJsonFloat(amb, "birdMinRadius", target.ambience.birdMinRadius);
    applyJsonFloat(amb, "birdMaxRadius", target.ambience.birdMaxRadius);
    applyJsonFloat(amb, "birdMinHeight", target.ambience.birdMinHeight);
    applyJsonFloat(amb, "birdMaxHeight", target.ambience.birdMaxHeight);
    applyJsonFloat(amb, "birdDawnHour", target.ambience.birdDawnHour);
    applyJsonFloat(amb, "birdDuskHour", target.ambience.birdDuskHour);
    applyJsonFloat(amb, "birdFullHeight", target.ambience.birdFullHeight);
    applyJsonFloat(amb, "birdSilentHeight", target.ambience.birdSilentHeight);
    applyJsonFloat(amb, "windAltitudeReference", target.ambience.windAltitudeReference);
    applyJsonFloat(amb, "windAltitudeBoost", target.ambience.windAltitudeBoost);
    applyJsonFloat(amb, "windFloor", target.ambience.windFloor);
    applyJsonFloat(amb, "windMinGain", target.ambience.windMinGain);
    applyJsonFloat(amb, "canopySampleRadius", target.ambience.canopySampleRadius);
    applyJsonFloat(amb, "canopyCenterWeight", target.ambience.canopyCenterWeight);
    applyJsonFloat(amb, "canopySmoothTime", target.ambience.canopySmoothTime);
    applyJsonFloat(amb, "windAltitudeBase", target.ambience.windAltitudeBase);
    applyJsonFloat(amb, "windGroundGain", target.ambience.windGroundGain);
    applyJsonFloat(amb, "bedFadeSeconds", target.ambience.bedFadeSeconds);
    applyJsonFloat(amb, "bedStartFadeSeconds", target.ambience.bedStartFadeSeconds);
    applyJsonBool(amb, "bedRandomStart", target.ambience.bedRandomStart);
    applyJsonFloat(amb, "gustDepth", target.ambience.gustDepth);
    applyJsonFloat(amb, "gustRateScale", target.ambience.gustRateScale);
    applyJsonFloat(amb, "downwashWindGain", target.ambience.downwashWindGain);
    applyJsonFloat(amb, "downwashWindRadius", target.ambience.downwashWindRadius);
  }

  if(jHas(node, "player") && node.at("player").is_object())
  {
    const nlohmann::json& pl = node.at("player");
    parseClipSet(pl, "jump", audioRoot, target.player.jump);
    parseClipSet(pl, "land", audioRoot, target.player.land);
    parseClipSet(pl, "landHeavy", audioRoot, target.player.landHeavy);
    parseClipSet(pl, "climb", audioRoot, target.player.climb);
    parseClipSet(pl, "landGrunt", audioRoot, target.player.landGrunt);
    applyJsonFloat(pl, "gruntFallHeight", target.player.gruntFallHeight);
    applyJsonFloat(pl, "heavyLandingSpeed", target.player.heavyLandingSpeed);
  }

  if(jHas(node, "spell") && node.at("spell").is_object())
  {
    const nlohmann::json& sp = node.at("spell");
    parseClipSet(sp, "cast", audioRoot, target.spell.cast);
    parseClipSet(sp, "impact", audioRoot, target.spell.impact);
    applyJsonUint32(sp, "maxRushVoices", target.spell.maxRushVoices);
    applyJsonFloat(sp, "rushSpeedReference", target.spell.rushSpeedReference);
    applyJsonFloat(sp, "rushIdleGain", target.spell.rushIdleGain);
    applyJsonFloat(sp, "rushVolume", target.spell.rushVolume);
    applyJsonFloat(sp, "rushMinDistance", target.spell.rushMinDistance);
    applyJsonFloat(sp, "rushFalloffPower", target.spell.rushFalloffPower);
    // A negative power would make the rush louder with distance.
    target.spell.rushFalloffPower = std::max(0.0f, target.spell.rushFalloffPower);
    applyJsonFloat(sp, "rushLowCutIdleHz", target.spell.rushLowCutIdleHz);
    applyJsonFloat(sp, "rushHighCutIdleHz", target.spell.rushHighCutIdleHz);
    applyJsonFloat(sp, "rushLowCutFullHz", target.spell.rushLowCutFullHz);
    applyJsonFloat(sp, "rushHighCutFullHz", target.spell.rushHighCutFullHz);
    applyJsonFloat(sp, "rushResponse", target.spell.rushResponse);
    applyJsonFloat(sp, "rushFadeStart", target.spell.rushFadeStart);
    applyJsonFloat(sp, "rushFadeEnd", target.spell.rushFadeEnd);
    applyJsonFloat(sp, "rushMaxAge", target.spell.rushMaxAge);
    applyJsonFloat(sp, "rushAgeFade", target.spell.rushAgeFade);
    applyJsonFloat(sp, "impactReferenceSpeed", target.spell.impactReferenceSpeed);
    parseClipSet(sp, "aircraftCast", audioRoot, target.spell.aircraftCast);
    applyJsonFloat(sp, "aircraftCastGain", target.spell.aircraftCastGain);
    applyJsonFloat(sp, "aircraftCastMinDistance", target.spell.aircraftCastMinDistance);
    applyJsonFloat(sp, "aircraftCastMaxDistance", target.spell.aircraftCastMaxDistance);
    // As for the clip sets: the attenuation starts above 0 and ends no closer
    // than it starts.
    target.spell.aircraftCastMinDistance = std::max(0.01f, target.spell.aircraftCastMinDistance);
    target.spell.aircraftCastMaxDistance = std::max(target.spell.aircraftCastMinDistance, target.spell.aircraftCastMaxDistance);
  }

  if(jHas(node, "slide") && node.at("slide").is_object())
  {
    const nlohmann::json& sl = node.at("slide");
    applyJsonBool(sl, "enabled", target.slide.enabled);
    parseClipSet(sl, "default", audioRoot, target.slide.defaultClips);
    for(const app_common::TerrainTypeName& tt : app_common::kTerrainTypeNames)
      parseClipSet(sl, tt.jsonName, audioRoot, target.slide.byTerrainType[tt.type]);
    applyJsonFloat(sl, "grainRateIdle", target.slide.grainRateIdle);
    applyJsonFloat(sl, "grainRateFull", target.slide.grainRateFull);
    applyJsonFloat(sl, "idleGain", target.slide.idleGain);
    applyJsonFloat(sl, "fullGain", target.slide.fullGain);
    applyJsonFloat(sl, "speedReference", target.slide.speedReference);
  }

  if(jHas(node, "ionDrive") && node.at("ionDrive").is_object())
  {
    const nlohmann::json& ion = node.at("ionDrive");
    applyJsonBool(ion, "enabled", target.ionDrive.enabled);
    applyJsonUint32(ion, "driveCount", target.ionDrive.driveCount);
    applyJsonFloat(ion, "detune", target.ionDrive.detune);
    applyJsonFloat(ion, "idleLowCutHz", target.ionDrive.idleLowCutHz);
    applyJsonFloat(ion, "idleHighCutHz", target.ionDrive.idleHighCutHz);
    applyJsonFloat(ion, "fullLowCutHz", target.ionDrive.fullLowCutHz);
    applyJsonFloat(ion, "fullHighCutHz", target.ionDrive.fullHighCutHz);
    applyJsonFloat(ion, "idleGain", target.ionDrive.idleGain);
    applyJsonFloat(ion, "fullGain", target.ionDrive.fullGain);
    applyJsonFloat(ion, "pulseDepth", target.ionDrive.pulseDepth);
    applyJsonFloat(ion, "gustDepth", target.ionDrive.gustDepth);
    applyJsonFloat(ion, "gustRateHz", target.ionDrive.gustRateHz);
    applyJsonFloat(ion, "responseTime", target.ionDrive.responseTime);
    applyJsonFloat(ion, "minDistance", target.ionDrive.minDistance);
    applyJsonFloat(ion, "maxDistance", target.ionDrive.maxDistance);
    // As for the clip sets: the inverse distance model divides by minDistance,
    // and the attenuation ends no closer than it starts.
    target.ionDrive.minDistance = std::max(0.01f, target.ionDrive.minDistance);
    target.ionDrive.maxDistance = std::max(target.ionDrive.minDistance, target.ionDrive.maxDistance);
  }
}

}  // namespace

void Config::resetDefaults()
{
  m_values = ConfigValues{};
  m_loaded = false;
  m_basePath.clear();
  m_rawJsonContent.clear();
}

bool hasForestConfigExtension(const std::filesystem::path& path)
{
  return nvutils::extensionMatches(path, kForestConfigExtension);
}

bool Config::loadFromFile(const std::filesystem::path& path)
{
  resetDefaults();
  // Fresh file, fresh record: nothing from the previous tree may carry over.
  s_consumedKeys = ConsumedKeys{};

  if(path.empty())
    return false;

  std::filesystem::path resolvedPath = path;
  if(resolvedPath.is_relative())
    resolvedPath = std::filesystem::current_path() / resolvedPath;

  // Every route into the app -- the --forest CLI flag and the startup file
  // dialog alike -- funnels through here, so this is the one place that has
  // to police the extension.
  if(!hasForestConfigExtension(resolvedPath))
  {
    LOGE("Forest configurations must be %s files, but '%s' is not. Rename it to %s.\n", kForestConfigExtension,
         nvutils::utf8FromPath(resolvedPath).c_str(), kForestConfigExtension);
    return false;
  }

  std::string jsonContent = nvutils::loadFile(resolvedPath);
  if(jsonContent.empty())
  {
    LOGE("Failed to read forest configuration file: %s\n", nvutils::utf8FromPath(resolvedPath).c_str());
    return false;
  }

  m_rawJsonContent = jsonContent;

  // Named in the log because the file can come from four places -- --forest,
  // a bare path off a file association, the config bundled under the
  // executable's assets folder, or the startup dialog -- and every later "why
  // does the scene look like that" question starts with knowing which one won.
  LOGI("Loading forest configuration: %s\n", nvutils::utf8FromPath(resolvedPath).c_str());

  try
  {
    nlohmann::json configJson = nlohmann::json::parse(jsonContent);
    if(!configJson.is_object())
    {
      LOGE("Forest configuration '%s' must contain a JSON object\n", nvutils::utf8FromPath(resolvedPath).c_str());
      return false;
    }
    m_basePath = resolvedPath.has_parent_path() ? resolvedPath.parent_path() : std::filesystem::current_path();
    m_filePath = resolvedPath;
    // Every relative path of the scene resolves against this folder, and the
    // asset loaders open files by narrow name.
    try
    {
      (void)m_basePath.string();
    }
    catch(const std::system_error&)
    {
      LOGE(
          "'%s' is in a folder whose name is outside the system code page; the asset loaders open files by narrow "
          "name. Move the scene to a folder named in that code page.\n",
          nvutils::utf8FromPath(resolvedPath).c_str());
      return false;
    }

    applyJsonBool(configJson, "vsync", m_values.vSync);
    applyJsonBool(configJson, "hdr", m_values.hdrOutput);
    applyJsonBool(configJson, "hdrCompositing", m_values.hdrCompositing);
    applyJsonFloat(configJson, "hdrPaperWhite", m_values.hdrPaperWhite);
    applyJsonFloat(configJson, "hdrPeakNits", m_values.hdrPeakNits);
    applyJsonString(configJson, "play", m_values.paths.play, m_basePath);
    applyJsonString(configJson, "biome", m_values.paths.biome, m_basePath);
    if(jHas(configJson, "aircraft") && configJson["aircraft"].is_string())
      applyJsonString(configJson, "aircraft", m_values.paths.aircraft, m_basePath);
    else if(jHas(configJson, "aircraft") && configJson["aircraft"].is_object() && jHas(configJson["aircraft"], "model"))
      applyJsonString(configJson["aircraft"], "model", m_values.paths.aircraft, m_basePath);
    applyJsonString(configJson, "scatter", m_values.paths.scatter, m_basePath);
    applyJsonString(configJson, "cachePath", m_values.paths.cachePath, m_basePath);
    // Audio lives with the scene, so its clip paths resolve here alongside
    // the biome, scatter and terrain maps rather than in an apply helper --
    // AudioSystem must never see a path it has to resolve itself.
    parseAudioSpec(configJson, m_basePath, m_values.audio);
    applyJsonFloat(configJson, "forestPtlasMaxInstanceCountPercentage", m_values.forestPtlasMaxInstanceCountPercentage);
    m_values.forestPtlasMaxInstanceCountPercentage = std::clamp(m_values.forestPtlasMaxInstanceCountPercentage, 0.f, 100.f);
    applyJsonFloat(configJson, "maxPlantsPerHectareLarge", m_values.forest.large);
    applyJsonFloat(configJson, "maxPlantsPerHectareMedium", m_values.forest.medium);
    applyJsonFloat(configJson, "maxPlantsPerHectareSmall", m_values.forest.smallPlants);
    applyJsonFloat(configJson, "maxPlantsPerHectareGroundCover", m_values.forest.groundCover);
    // The generator converts density x area to a uint32 plant count: no negative densities.
    for(float* density :
        {&m_values.forest.large, &m_values.forest.medium, &m_values.forest.smallPlants, &m_values.forest.groundCover})
    {
      if(*density < 0.f)
      {
        LOGW("Config: negative maxPlantsPerHectare value %g, using 0\n", *density);
        *density = 0.f;
      }
    }
    applyJsonFloat(configJson, {"scatterRadius", "scatterradius"}, m_values.scatter.radius);
    applyJsonFloat(configJson, {"scatterCellSize", "scattercellsize"}, m_values.scatter.cellSize);
    applyJsonFloat(configJson, {"scatterDensity", "scatterdensity"}, m_values.scatter.density);
    applyJsonFloat(configJson, {"scatterMinPixels", "scatterminpixels"}, m_values.scatter.minPixelSize);
    applyJsonFloat(configJson, {"scatterScaleVariance", "scatterscalevariance"}, m_values.scatter.scaleVariance);
    applyJsonUint32(configJson, {"scatterSeed", "scatterseed"}, m_values.scatter.seed);
    applyJsonFloat(configJson, {"scatterFrustumOverscan", "scatterfrustumoverscan"}, m_values.scatter.frustumOverscan);

    if(jHas(configJson, "assetLodding") && configJson.at("assetLodding").is_object())
    {
      const auto& lod = configJson.at("assetLodding");
      applyJsonFloat(lod, "ommSubdivisionLevel", m_values.assetLodding.lodOmmSubdivisionLevel);
      applyJsonFloat(lod, "ommScaleFactor", m_values.assetLodding.lodOmmScaleFactor);
      applyJsonFloat(lod, "geometricErrorInPixels", m_values.assetLodding.lodGeoErrorInPixels);
      applyJsonFloat(lod, "animationErrorInPixels", m_values.assetLodding.lodAnimationErrorInPixels);
      applyJsonFloat(lod, "animationSkipErrorInPixels", m_values.assetLodding.lodAnimationSkipErrorInPixels);
      applyJsonFloat(lod, "terrainStampingTexelErrorInPixels", m_values.assetLodding.terrainStampingTexelErrorInPixels);
      applyJsonFloat(lod, "terrainStampingDisplacementErrorInPixels", m_values.assetLodding.terrainStampingDisplacementErrorInPixels);
      applyJsonFloat(lod, "terrainStampingTextureDensity", m_values.assetLodding.terrainStampingTextureDensity);
      applyJsonFloat(lod, "referenceViewportHeightInPixels", m_values.assetLodding.referenceViewportHeightInPixels);
      applyJsonFloat(lod, "plantDensityFactor", m_values.assetLodding.plantDensityFactor);

      // The LOD solver divides by the error thresholds and sizes counts and
      // textures from the rest: out-of-range values fall back to the default.
      AssetLodSettings&      settings = m_values.assetLodding;
      const AssetLodSettings defaults{};
      const auto             require = [](float& value, bool valid, float fallback, const char* key) {
        if(!valid)
        {
          LOGW("Config: assetLodding.%s = %g is out of range; using %g\n", key, value, fallback);
          value = fallback;
        }
      };
      require(settings.lodOmmSubdivisionLevel, settings.lodOmmSubdivisionLevel >= 0.f && settings.lodOmmSubdivisionLevel <= 12.f,
              defaults.lodOmmSubdivisionLevel, "ommSubdivisionLevel");
      require(settings.lodOmmScaleFactor, settings.lodOmmScaleFactor > 0.f, defaults.lodOmmScaleFactor, "ommScaleFactor");
      require(settings.lodGeoErrorInPixels, settings.lodGeoErrorInPixels > 0.f, defaults.lodGeoErrorInPixels, "geometricErrorInPixels");
      require(settings.lodAnimationErrorInPixels, settings.lodAnimationErrorInPixels > 0.f,
              defaults.lodAnimationErrorInPixels, "animationErrorInPixels");
      require(settings.lodAnimationSkipErrorInPixels, settings.lodAnimationSkipErrorInPixels >= 0.f,
              defaults.lodAnimationSkipErrorInPixels, "animationSkipErrorInPixels");
      require(settings.terrainStampingTexelErrorInPixels, settings.terrainStampingTexelErrorInPixels > 0.f,
              defaults.terrainStampingTexelErrorInPixels, "terrainStampingTexelErrorInPixels");
      require(settings.terrainStampingDisplacementErrorInPixels, settings.terrainStampingDisplacementErrorInPixels > 0.f,
              defaults.terrainStampingDisplacementErrorInPixels, "terrainStampingDisplacementErrorInPixels");
      // Texels per meter of the stamp map; the renderer turns it into an image size.
      require(settings.terrainStampingTextureDensity,
              settings.terrainStampingTextureDensity > 0.f && settings.terrainStampingTextureDensity <= 64.f,
              defaults.terrainStampingTextureDensity, "terrainStampingTextureDensity");
      require(settings.referenceViewportHeightInPixels, settings.referenceViewportHeightInPixels >= 1.f,
              defaults.referenceViewportHeightInPixels, "referenceViewportHeightInPixels");
      require(settings.plantDensityFactor, settings.plantDensityFactor >= 0.f, defaults.plantDensityFactor, "plantDensityFactor");
    }
    applyJsonPlainString(configJson, {"slProjectId", "sl_project_id"}, m_values.streamline.projectId);
    applyJsonUint32(configJson, {"slApplicationId", "sl_application_id"}, m_values.streamline.applicationId);
    if(jHas(configJson, "streamline") && configJson.at("streamline").is_object())
    {
      const auto& slNode = configJson.at("streamline");
      applyJsonPlainString(slNode, {"projectId", "project_id"}, m_values.streamline.projectId);
      applyJsonUint32(slNode, {"applicationId", "application_id"}, m_values.streamline.applicationId);
    }

    parseTerrainSpec(configJson, m_basePath, m_values.terrain);

    // Half the file has been read. The UI half is read by the first
    // applyUiParameters, which then runs the unknown-key report over both.
    foldConsumedKeys(configJson);
    s_consumedKeys.reportPending = true;
  }
  catch(const std::exception& e)
  {
    // "JSON" stays in this message: a .nvforest file is JSON inside, and
    // the user needs to know that to act on a syntax error.
    LOGE("Failed to parse JSON forest configuration '%s': %s\n", nvutils::utf8FromPath(resolvedPath).c_str(), e.what());
    return false;
  }

  m_loaded = true;
  return true;
}

namespace {

// The section helpers below read scalars through jLoad (defined with the other
// typed readers at the top of the file) and these two shape-specific variants.
void jLoadBoolAsUint(const nlohmann::json& j, const char* key, uint32_t& target)
{
  if(!jHas(j, key))
    return;
  try
  {
    target = j.at(key).get<bool>() ? 1u : 0u;
  }
  catch(const std::exception& e)
  {
    LOGE("Invalid JSON field '%s': %s\n", key, e.what());
  }
}

void jLoadVec3(const nlohmann::json& j, const char* key, glm::vec3& target)
{
  if(!jHas(j, key) || !j.at(key).is_array())
    return;
  const auto& arr = j.at(key);
  if(arr.size() >= 3)
  {
    try
    {
      glm::vec3 parsed;
      for(int i = 0; i < 3; ++i)
      {
        const double number = arr[i].get<double>();
        if(!std::isfinite(number) || std::abs(number) > double(std::numeric_limits<float>::max()))
        {
          LOGE("Invalid JSON field '%s': expected three finite floats\n", key);
          return;
        }
        parsed[i] = float(number);
      }
      target = parsed;
    }
    catch(const std::exception& e)
    {
      LOGE("Invalid JSON field '%s': %s\n", key, e.what());
    }
  }
}

nlohmann::json jVec3(const glm::vec3& v)
{
  return nlohmann::json::array({v.x, v.y, v.z});
}

const nlohmann::json* jSub(const nlohmann::json& j, const char* key)
{
  if(jHas(j, key) && j.at(key).is_object())
    return &j.at(key);
  return nullptr;
}

}  // namespace

// ----------------------------------------------------------------------------
// Section helpers used by applyUiParameters / saveAllParameters.
//
// Each pair (applyXxxSection / saveXxxSection) is responsible for one
// top-level JSON object and is kept physically adjacent so the load/save
// mirror is obvious at a glance: if you find yourself adding a key to one
// half, the other half is one screen away.
//
// applyTopLevelSection only covers the half of saveTopLevelSection that is live
// runtime state (vsync and the HDR compositing knobs). The rest --
// forestPtlasMaxInstanceCountPercentage, hdr, and assetLodding.* -- is consumed
// once, during swapchain creation, asset baking and PTLAS sizing, so it cannot
// be re-applied to a running scene and stays save-only.
// ----------------------------------------------------------------------------

// ── topLevel (vsync / hdr / forestPtlas / assetLodding) ──
void Config::applyTopLevelSection(const nlohmann::json& root, ForestElement& element) const
{
  Renderer& renderer = element.m_renderer;

  if(element.m_app != nullptr)
  {
    bool vsync = element.m_app->isVsync();
    jLoad(root, "vsync", vsync);
    element.m_app->setVsync(vsync);
  }

  jLoad(root, "hdrCompositing", renderer.m_hdrCompositing);
  jLoad(root, "hdrPaperWhite", renderer.m_hdrPaperWhite);
  jLoad(root, "hdrPeakNits", renderer.m_hdrPeakNits);

  // Match the UI slider ranges so a hand-edited config can't push these
  // somewhere the panel can never bring them back from.
  renderer.m_hdrPaperWhite =
      std::clamp(renderer.m_hdrPaperWhite, app_common::kHdrPaperWhiteMinNits, app_common::kHdrPaperWhiteMaxNits);
  renderer.m_hdrPeakNits = std::clamp(renderer.m_hdrPeakNits, app_common::kHdrPeakMinNits, app_common::kHdrPeakMaxNits);
}

void Config::saveTopLevelSection(nlohmann::json& root, const ForestElement& element) const
{
  const Renderer&                        renderer = element.m_renderer;
  const Renderer::HdrCompositingSnapshot hdr      = renderer.hdrCompositingSnapshot();

  // Live vsync, not m_values.vSync: the toolbar toggle and the DLSS-G
  // vsync-off override both change it behind the config's back, and saving the
  // stale parsed value would quietly undo them.
  root["vsync"]          = (element.m_app != nullptr) ? element.m_app->isVsync() : m_values.vSync;
  root["hdr"]            = m_values.hdrOutput;
  root["hdrCompositing"] = hdr.compositing;
  root["hdrPaperWhite"]  = hdr.paperWhite;
  root["hdrPeakNits"]    = hdr.peakNits;
  root["forestPtlasMaxInstanceCountPercentage"] = m_values.forestPtlasMaxInstanceCountPercentage;

  root["assetLodding"] = {
      {"ommSubdivisionLevel", m_values.assetLodding.lodOmmSubdivisionLevel},
      {"ommScaleFactor", m_values.assetLodding.lodOmmScaleFactor},
      {"geometricErrorInPixels", m_values.assetLodding.lodGeoErrorInPixels},
      {"animationErrorInPixels", m_values.assetLodding.lodAnimationErrorInPixels},
      {"animationSkipErrorInPixels", m_values.assetLodding.lodAnimationSkipErrorInPixels},
      {"terrainStampingTexelErrorInPixels", m_values.assetLodding.terrainStampingTexelErrorInPixels},
      {"terrainStampingDisplacementErrorInPixels", m_values.assetLodding.terrainStampingDisplacementErrorInPixels},
      {"terrainStampingTextureDensity", m_values.assetLodding.terrainStampingTextureDensity},
      {"referenceViewportHeightInPixels", m_values.assetLodding.referenceViewportHeightInPixels},
      {"plantDensityFactor", m_values.assetLodding.plantDensityFactor},
  };
}

// ── renderMode ──
void Config::applyRenderModeSection(const nlohmann::json& root, ForestElement& element) const
{
  Renderer& renderer = element.m_renderer;

  int32_t mode = renderer.renderMode();
  jLoad(root, "renderMode", mode);
  if(!app_ui::sections::isUserSelectableRenderMode(mode))
  {
    LOGW("Config: renderMode %d is not a selectable render mode, keeping %d\n", mode, renderer.renderMode());
    mode = renderer.renderMode();
  }
  renderer.setRenderMode(mode);
}

void Config::saveRenderModeSection(nlohmann::json& root, const ForestElement& element) const
{
  const Renderer& renderer = element.m_renderer;
  root["renderMode"]       = renderer.renderMode();
}

// ── environment ──
void Config::applyEnvironmentSection(const nlohmann::json& root, ForestElement& element) const
{
  const nlohmann::json* env = jSub(root, "environment");
  if(env == nullptr)
    return;

  Renderer& renderer = element.m_renderer;
  jLoad(*env, "timeOfDay", renderer.settings().timeOfDay);
  // Hours wrap into [0, 24): the sun's morning / afternoon side and the bird
  // window assume that range.
  renderer.settings().timeOfDay = std::fmod(std::fmod(renderer.settings().timeOfDay, 24.0f) + 24.0f, 24.0f);
  jLoad(*env, "dayOfYear", renderer.settings().dayOfYear);
  jLoad(*env, "timeOfDayCycleDuration", element.m_timeOfDayCycleDuration);
  jLoad(*env, "cloudCover", renderer.m_pushConst.cloudCoverDensity);
  jLoadBoolAsUint(*env, "useSkylight", renderer.m_pushConst.useSkylight);
  jLoad(*env, "skyBrightness", renderer.settings().skyBrightness);
  renderer.updateSunFromTimeAndSeason();
}

void Config::saveEnvironmentSection(nlohmann::json& root, const ForestElement& element) const
{
  const Renderer& renderer = element.m_renderer;
  root["environment"]      = {
      {"timeOfDay", renderer.settings().timeOfDay},
      {"dayOfYear", renderer.settings().dayOfYear},
      {"timeOfDayCycleDuration", element.m_timeOfDayCycleDuration},
      {"cloudCover", renderer.m_pushConst.cloudCoverDensity},
      {"useSkylight", renderer.m_pushConst.useSkylight != 0},
      {"skyBrightness", renderer.settings().skyBrightness},
  };
}

// ── lights (with inline flashlight / spells sub-objects) ──
void Config::applyLightsSection(const nlohmann::json& root, ForestElement& element) const
{
  const nlohmann::json* lt = jSub(root, "lights");
  if(lt == nullptr)
    return;

  Renderer& renderer = element.m_renderer;
  jLoad(*lt, "enabled", renderer.settings().enableLights);
  jLoad(*lt, "animation", renderer.settings().enableLightAnimation);
  jLoad(*lt, "torches", renderer.settings().enableTorches);
  jLoad(*lt, "magicStones", renderer.settings().enableMagicStones);
  jLoad(*lt, "fireflies", renderer.settings().enableFireflies);
  jLoad(*lt, "density", renderer.settings().lightDensity);
  jLoad(*lt, "torchIntensity", renderer.settings().torchIntensity);
  jLoad(*lt, "magicStoneIntensity", renderer.settings().magicStoneIntensity);
  jLoad(*lt, "fireflyIntensity", renderer.settings().fireflyIntensity);
  jLoad(*lt, "torchProportion", renderer.settings().torchProportion);
  jLoad(*lt, "magicStoneProportion", renderer.settings().magicStoneProportion);
  jLoad(*lt, "fireflyProportion", renderer.settings().fireflyProportion);
  jLoad(*lt, "torchHeight", renderer.settings().torchHeight);
  jLoad(*lt, "torchSize", renderer.settings().torchSize);
  jLoadVec3(*lt, "torchColorCool", renderer.settings().torchColorCool);
  jLoadVec3(*lt, "torchColorHot", renderer.settings().torchColorHot);
  jLoad(*lt, "magicStoneSize", renderer.settings().magicStoneSize);
  jLoadVec3(*lt, "magicStoneColor1", renderer.settings().magicStoneColor1);
  jLoadVec3(*lt, "magicStoneColor2", renderer.settings().magicStoneColor2);
  jLoadVec3(*lt, "magicStoneColor3", renderer.settings().magicStoneColor3);
  jLoad(*lt, "fireflySize", renderer.settings().fireflySize);
  jLoad(*lt, "fireflySpeedKmh", renderer.settings().fireflySpeedKmh);
  jLoadVec3(*lt, "fireflyColor", renderer.settings().fireflyColor);
  jLoad(*lt, "showGeometry", renderer.m_showLightGeometry);
  // Signed read: get<uint32_t>() would wrap -1 to a 4-billion-iteration shadow loop.
  int64_t srb = renderer.settings().shadowRayBudget;
  jLoad(*lt, "shadowRayBudget", srb);
  renderer.settings().shadowRayBudget =
      uint32_t(std::clamp<int64_t>(srb, app_common::kShadowRayBudgetMin, app_common::kShadowRayBudgetMax));
  jLoad(*lt, "primaryOnlyNoShadows", renderer.settings().primaryOnlyNoShadows);
  jLoad(*lt, "starBrightness", renderer.settings().starBrightness);
  jLoad(*lt, "giDistanceCutoff", renderer.settings().giDistanceCutoff);
  jLoad(*lt, "fireflyClampLuminance", renderer.settings().fireflyClampLuminance);
  renderer.settings().giDistanceCutoff = std::clamp(renderer.settings().giDistanceCutoff, app_common::kGiDistanceCutoffMinMeters,
                                                    app_common::kGiDistanceCutoffMaxMeters);
  // Not clamped to the slider's lower bound of 1: the shader's own floor of
  // 0.01 is what matters, and a hand-edited config is allowed to go below the
  // range the panel offers.
  renderer.settings().fireflyClampLuminance = std::max(renderer.settings().fireflyClampLuminance, 0.01f);

  if(const nlohmann::json* fl = jSub(*lt, "flashlight"))
  {
    jLoad(*fl, "enabled", renderer.settings().flashlightEnabled);
    jLoad(*fl, "intensity", renderer.settings().flashlightIntensity);
    jLoad(*fl, "range", renderer.settings().flashlightRange);
    jLoad(*fl, "coneAngle", renderer.settings().flashlightConeAngle);
    jLoadVec3(*fl, "color", renderer.settings().flashlightColor);
    jLoad(*fl, "bobbing", renderer.settings().torchBobbing);
    jLoad(*fl, "bobbingAmplitude", renderer.settings().torchBobbingAmplitude);
    jLoad(*fl, "bobbingSpeed", renderer.settings().torchBobbingSpeed);
  }
  if(const nlohmann::json* sp = jSub(*lt, "spells"))
  {
    jLoad(*sp, "intensity", renderer.settings().spellIntensity);
    jLoad(*sp, "speed", renderer.settings().spellSpeed);
    jLoad(*sp, "duration", renderer.settings().spellDuration);
    jLoadVec3(*sp, "color", renderer.settings().spellColor);
  }
}

void Config::saveLightsSection(nlohmann::json& root, const ForestElement& element) const
{
  const Renderer& renderer = element.m_renderer;
  root["lights"]           = {
      {"enabled", renderer.settings().enableLights},
      {"animation", renderer.settings().enableLightAnimation},
      {"density", renderer.settings().lightDensity},
      {"torchIntensity", renderer.settings().torchIntensity},
      {"magicStoneIntensity", renderer.settings().magicStoneIntensity},
      {"fireflyIntensity", renderer.settings().fireflyIntensity},
      {"torchProportion", renderer.settings().torchProportion},
      {"magicStoneProportion", renderer.settings().magicStoneProportion},
      {"fireflyProportion", renderer.settings().fireflyProportion},
      {"torchHeight", renderer.settings().torchHeight},
      {"torchSize", renderer.settings().torchSize},
      {"torchColorCool", jVec3(renderer.settings().torchColorCool)},
      {"torchColorHot", jVec3(renderer.settings().torchColorHot)},
      {"magicStoneSize", renderer.settings().magicStoneSize},
      {"magicStoneColor1", jVec3(renderer.settings().magicStoneColor1)},
      {"magicStoneColor2", jVec3(renderer.settings().magicStoneColor2)},
      {"magicStoneColor3", jVec3(renderer.settings().magicStoneColor3)},
      {"fireflySize", renderer.settings().fireflySize},
      {"fireflySpeedKmh", renderer.settings().fireflySpeedKmh},
      {"fireflyColor", jVec3(renderer.settings().fireflyColor)},
      {"showGeometry", renderer.m_showLightGeometry},
      {"shadowRayBudget", renderer.settings().shadowRayBudget},
      {"primaryOnlyNoShadows", renderer.settings().primaryOnlyNoShadows},
      {"starBrightness", renderer.settings().starBrightness},
      {"giDistanceCutoff", renderer.settings().giDistanceCutoff},
      {"fireflyClampLuminance", renderer.settings().fireflyClampLuminance},
      {"flashlight",
       {
           {"enabled", renderer.settings().flashlightEnabled},
           {"intensity", renderer.settings().flashlightIntensity},
           {"range", renderer.settings().flashlightRange},
           {"coneAngle", renderer.settings().flashlightConeAngle},
           {"color", jVec3(renderer.settings().flashlightColor)},
           {"bobbing", renderer.settings().torchBobbing},
           {"bobbingAmplitude", renderer.settings().torchBobbingAmplitude},
           {"bobbingSpeed", renderer.settings().torchBobbingSpeed},
       }},
      {"spells",
       {
           {"intensity", renderer.settings().spellIntensity},
           {"speed", renderer.settings().spellSpeed},
           {"duration", renderer.settings().spellDuration},
           {"color", jVec3(renderer.settings().spellColor)},
       }},
  };
  root["lights"]["torches"]     = renderer.settings().enableTorches;
  root["lights"]["magicStones"] = renderer.settings().enableMagicStones;
  root["lights"]["fireflies"]   = renderer.settings().enableFireflies;
}

// ── lodControl (with inline lods[] array) ──
void Config::applyLodControlSection(const nlohmann::json& root, ForestElement& element) const
{
  const nlohmann::json* lc = jSub(root, "lodControl");
  if(lc == nullptr)
    return;

  Renderer& renderer = element.m_renderer;
  jLoad(*lc, "lodSwitchDistanceFactor", renderer.m_lodSwitchDistanceFactor);
  jLoad(*lc, "outOfFrustumDistanceMultiplier", renderer.m_forestInstanceWriteInfo.outOfFrustumDistanceMultiplier);
  jLoad(*lc, "useMinLodOverride", renderer.m_forestInstanceWriteInfo.useMinLodOverride);
  jLoad(*lc, "minLodOverride", renderer.m_forestInstanceWriteInfo.minLodOverride);
  jLoad(*lc, "useMaxLodOverride", renderer.m_forestInstanceWriteInfo.useMaxLodOverride);
  jLoad(*lc, "maxLodOverride", renderer.m_forestInstanceWriteInfo.maxLodOverride);
  // Same ranges as the UI sliders; the forest shaders index per-LOD arrays with these.
  {
    auto&         info    = renderer.m_forestInstanceWriteInfo;
    const int32_t lastLod = static_cast<int32_t>(forest_shaderio::RENDER_PLANT_LOD_COUNT) - 1;
    info.minLodOverride   = std::clamp(info.minLodOverride, 0, lastLod);
    info.maxLodOverride   = std::clamp(info.maxLodOverride, info.minLodOverride, lastLod);
  }
  jLoad(*lc, "windLodInfluence", renderer.m_forestInstanceWriteInfo.windLodInfluence);
  jLoad(*lc, "windLodMaxReduction", renderer.m_forestInstanceWriteInfo.windLodMaxReduction);
  // Same ranges as the UI sliders: forest_2 / forest_3 divide by the switch
  // factor, and a negative wind reduction would push plants past the last LOD.
  {
    auto& info                          = renderer.m_forestInstanceWriteInfo;
    renderer.m_lodSwitchDistanceFactor  = std::clamp(renderer.m_lodSwitchDistanceFactor, 0.01f, 10.f);
    info.outOfFrustumDistanceMultiplier = std::clamp(info.outOfFrustumDistanceMultiplier, 1.f, 64.f);
    info.windLodInfluence               = std::clamp(info.windLodInfluence, 0.f, 0.5f);
    info.windLodMaxReduction            = std::clamp(info.windLodMaxReduction, 0.f, 4.f);
  }
  if(const nlohmann::json* ab = jSub(*lc, "adaptiveBudget"))
  {
    auto& info = renderer.m_forestInstanceWriteInfo;
    jLoad(*ab, "enabled", info.adaptiveLodBudget);
    jLoad(*ab, "highOccupancy", info.adaptiveLodBudgetHighOccupancy);
    jLoad(*ab, "lowOccupancy", info.adaptiveLodBudgetLowOccupancy);
    jLoad(*ab, "minFactor", info.adaptiveLodBudgetMinFactor);
    // Same ranges as the UI sliders.
    info.adaptiveLodBudgetHighOccupancy = std::clamp(info.adaptiveLodBudgetHighOccupancy, 0.5f, 0.99f);
    info.adaptiveLodBudgetLowOccupancy = std::clamp(info.adaptiveLodBudgetLowOccupancy, 0.f, info.adaptiveLodBudgetHighOccupancy);
    info.adaptiveLodBudgetMinFactor = std::clamp(info.adaptiveLodBudgetMinFactor, 0.1f, 1.f);
  }

  if(!jHas(*lc, "lods") || !lc->at("lods").is_array())
    return;

  const auto& arr = lc->at("lods");
  for(size_t i = 0; i < arr.size() && i < forest_shaderio::RENDER_LOD_COUNT; i++)
  {
    if(!arr[i].is_object())
      continue;
    auto& lod = renderer.m_forestInstanceWriteInfo.lodWriteInfos[i];
    jLoad(arr[i], "globalPartition", lod.globalPartition);
    uint32_t mc = lod.minimalScreenCoverage;
    jLoad(arr[i], "minimalScreenCoverage", mc);
    lod.minimalScreenCoverage = mc;
    uint32_t amc              = lod.animMinimalScreenCoverage;
    jLoad(arr[i], "animMinimalScreenCoverage", amc);
    lod.animMinimalScreenCoverage = amc;
  }
}

void Config::saveLodControlSection(nlohmann::json& root, const ForestElement& element) const
{
  const Renderer& renderer = element.m_renderer;

  nlohmann::json lodArray = nlohmann::json::array();
  for(size_t i = 0; i < forest_shaderio::RENDER_LOD_COUNT; i++)
  {
    const auto& lod = renderer.m_forestInstanceWriteInfo.lodWriteInfos[i];
    lodArray.push_back({
        {"globalPartition", lod.globalPartition},
        {"minimalScreenCoverage", lod.minimalScreenCoverage},
        {"animMinimalScreenCoverage", lod.animMinimalScreenCoverage},
    });
  }

  root["lodControl"] = {
      {"lodSwitchDistanceFactor", renderer.m_lodSwitchDistanceFactor},
      {"outOfFrustumDistanceMultiplier", renderer.m_forestInstanceWriteInfo.outOfFrustumDistanceMultiplier},
      {"useMinLodOverride", renderer.m_forestInstanceWriteInfo.useMinLodOverride},
      {"minLodOverride", renderer.m_forestInstanceWriteInfo.minLodOverride},
      {"useMaxLodOverride", renderer.m_forestInstanceWriteInfo.useMaxLodOverride},
      {"maxLodOverride", renderer.m_forestInstanceWriteInfo.maxLodOverride},
      {"windLodInfluence", renderer.m_forestInstanceWriteInfo.windLodInfluence},
      {"windLodMaxReduction", renderer.m_forestInstanceWriteInfo.windLodMaxReduction},
      {"adaptiveBudget",
       {
           {"enabled", renderer.m_forestInstanceWriteInfo.adaptiveLodBudget},
           {"highOccupancy", renderer.m_forestInstanceWriteInfo.adaptiveLodBudgetHighOccupancy},
           {"lowOccupancy", renderer.m_forestInstanceWriteInfo.adaptiveLodBudgetLowOccupancy},
           {"minFactor", renderer.m_forestInstanceWriteInfo.adaptiveLodBudgetMinFactor},
       }},
      {"lods", lodArray},
  };
}

// ── rendering (with inline clouds / toneMapping / bloom / fog / dust / froxel) ──
void Config::applyRenderingSection(const nlohmann::json& root, ForestElement& element) const
{
  const nlohmann::json* rn = jSub(root, "rendering");
  if(rn == nullptr)
    return;

  Renderer& renderer = element.m_renderer;
  jLoad(*rn, "maxDepth", renderer.m_pushConst.maxDepth);
  renderer.m_pushConst.maxDepth = std::clamp(renderer.m_pushConst.maxDepth, 0, app_common::kGiMaxDepthMax);
  jLoad(*rn, "visualAdaptationSpeed", renderer.m_visualAdaptationSpeed);
  jLoad(*rn, "leafSpecularity", renderer.m_pushConst.leafSpecularity);
  jLoad(*rn, "leafSubsurfaceStrength", renderer.m_pushConst.leafSubsurfaceStrength);
  jLoad(*rn, "plantBaseBlendHeight", renderer.m_pushConst.plantBaseBlendHeight);
  jLoadBoolAsUint(*rn, "useTextures", renderer.m_pushConst.useTextures);
  jLoad(*rn, "stratifiedEnvironmentSampling", renderer.settings().stratifiedEnvironmentSampling);
  jLoad(*rn, "checkerboardEnvironmentSampling", renderer.settings().checkerboardEnvironmentSampling);
  jLoad(*rn, "groupEnvironmentDirections2x2", renderer.settings().groupEnvironmentDirections2x2);
  jLoad(*rn, "useSkyAliasSampling", renderer.settings().useSkyAliasSampling);
  jLoad(*rn, "deferRussianRouletteFirstBounce", renderer.settings().deferRussianRouletteFirstBounce);
  jLoad(*rn, "giCompensationStrength", renderer.settings().giCompensationStrength);
  jLoad(*rn, "exposure", renderer.m_exposure);
  jLoad(*rn, "heatmapScale", renderer.m_heatMapScaling);
  // Both looked up before the test, so a lone width or height is recorded as
  // a known key rather than reported as unknown.
  const bool hasSkyWidth  = jHas(*rn, "skyEnvMapWidth");
  const bool hasSkyHeight = jHas(*rn, "skyEnvMapHeight");
  if(hasSkyWidth && hasSkyHeight)
  {
    SkyEnvMap& sky         = renderer.skyEnvMap();
    glm::uvec2 currentSize = sky.size();
    uint32_t   w           = currentSize.x;
    uint32_t   h           = currentSize.y;
    jLoad(*rn, "skyEnvMapWidth", w);
    jLoad(*rn, "skyEnvMapHeight", h);
    if(!app_common::isSupportedSkyEnvMapSize({w, h}))
    {
      LOGW("Config: sky env-map size %ux%u is not one the panel offers, keeping %ux%u\n", w, h, currentSize.x,
           currentSize.y);
      w = currentSize.x;
      h = currentSize.y;
    }
    if(w != currentSize.x || h != currentSize.y)
    {
      // resize() reallocates the image when the map is already initialized
      // (e.g. a runtime "reset to defaults"); before init() it just records the
      // extent. Refresh RT bindings since a reallocation re-acquires heap slots
      // (populateRtBindings is a no-op before the bindings buffer exists).
      if(!sky.resize(renderer.m_res, {w, h}))
        LOGE("SkyEnvMap resize failed while applying config (%ux%u)\n", w, h);
      sky.markDirty();
      renderer.populateRtBindings();
    }
  }

  if(const nlohmann::json* cl = jSub(*rn, "clouds"))
  {
    jLoad(*cl, "height", renderer.m_pushConst.cloudHeight);
    jLoad(*cl, "thickness", renderer.m_pushConst.cloudThickness);
    jLoad(*cl, "opacity", renderer.m_pushConst.cloudOpacity);
    jLoad(*cl, "scattering", renderer.m_pushConst.cloudScattering);
    jLoad(*cl, "absorption", renderer.m_pushConst.cloudAbsorption);
    jLoad(*cl, "noiseRatio", renderer.settings().cloudNoiseRatio);
    jLoad(*cl, "decorrelateShadowSamples", renderer.settings().decorrelateCloudShadowSamples);
    jLoad(*cl, "atmosphericHaze", renderer.m_pushConst.rayleighScatteringStrength);
  }

  if(const nlohmann::json* tm = jSub(*rn, "toneMapping"))
  {
    jLoad(*tm, "curve", renderer.m_tmCurve);
    jLoad(*tm, "exposure", renderer.m_tmExposure);
    jLoad(*tm, "temperature", renderer.m_tmTemperature);
    jLoad(*tm, "tint", renderer.m_tmTint);
    jLoad(*tm, "saturation", renderer.m_tmSaturation);
    jLoad(*tm, "vibrance", renderer.m_tmVibrance);
    jLoad(*tm, "shadows", renderer.m_tmShadows);
    jLoad(*tm, "midtones", renderer.m_tmMidtones);
    jLoad(*tm, "highlights", renderer.m_tmHighlights);
    jLoad(*tm, "coolR", renderer.m_tmCoolR);
    jLoad(*tm, "coolG", renderer.m_tmCoolG);
    jLoad(*tm, "coolB", renderer.m_tmCoolB);
    jLoad(*tm, "warmR", renderer.m_tmWarmR);
    jLoad(*tm, "warmG", renderer.m_tmWarmG);
    jLoad(*tm, "warmB", renderer.m_tmWarmB);
    jLoad(*tm, "balance", renderer.m_tmBalance);
    jLoad(*tm, "whitePoint", renderer.m_tmWhitePoint);
    jLoad(*tm, "uchiP", renderer.m_tmUchiP);
    jLoad(*tm, "uchiA", renderer.m_tmUchiA);
    jLoad(*tm, "uchiM", renderer.m_tmUchiM);
    jLoad(*tm, "uchiL", renderer.m_tmUchiL);
    jLoad(*tm, "uchiC", renderer.m_tmUchiC);
    jLoad(*tm, "uchiB", renderer.m_tmUchiB);
    jLoad(*tm, "bandContrast", renderer.m_tmBandContrast);
    jLoad(*tm, "bandPivot", renderer.m_tmBandPivot);
    jLoad(*tm, "bandWidth", renderer.m_tmBandWidth);
    jLoad(*tm, "localEnabled", renderer.m_localTonemappingEnabled);
    jLoad(*tm, "localAdaptStrength", renderer.m_localAdaptStrength);
    jLoad(*tm, "localAdaptRadiusLog2", renderer.m_localAdaptRadiusLog2);
    // Same ranges as the sliders: compositing.comp.hlsl divides by the white
    // point squared and takes exp2 of the exposure and the local adaptation.
    renderer.m_tmWhitePoint       = std::clamp(renderer.m_tmWhitePoint, 1.0f, 20.0f);
    renderer.m_tmExposure         = std::clamp(renderer.m_tmExposure, -2.0f, 4.0f);
    renderer.m_tmTemperature      = std::clamp(renderer.m_tmTemperature, 2000.0f, 12000.0f);
    renderer.m_localAdaptStrength = std::clamp(renderer.m_localAdaptStrength, 0.0f, 1.0f);
  }

  if(const nlohmann::json* bl = jSub(*rn, "bloom"))
  {
    jLoad(*bl, "intensity", renderer.m_bloomIntensity);
    jLoad(*bl, "threshold", renderer.m_bloomThreshold);
    // Same range as the slider: the extract's smoothstep(threshold, 2 * threshold)
    // needs a positive threshold.
    renderer.m_bloomThreshold = std::clamp(renderer.m_bloomThreshold, 0.5f, 4.0f);
    jLoad(*bl, "radius", renderer.m_bloomRadius);
    jLoad(*bl, "maxLuminance", renderer.m_bloomMaxLuminance);
  }

  if(const nlohmann::json* fg = jSub(*rn, "fog"))
  {
    jLoad(*fg, "enabled", renderer.m_fogEnabled);
    jLoad(*fg, "strength", renderer.m_fogStrength);
    renderer.m_fogStrength = std::max(renderer.m_fogStrength, 0.0f);
    jLoad(*fg, "density", renderer.m_fogDensity);
    jLoad(*fg, "scattering", renderer.m_fogScattering);
    jLoad(*fg, "absorption", renderer.m_fogAbsorption);
    // A negative coefficient makes the transmittance grow along the ray.
    renderer.m_fogDensity    = std::max(renderer.m_fogDensity, 0.0f);
    renderer.m_fogScattering = std::max(renderer.m_fogScattering, 0.0f);
    renderer.m_fogAbsorption = std::max(renderer.m_fogAbsorption, 0.0f);
    jLoad(*fg, "anisotropy", renderer.m_fogAnisotropy);
    renderer.m_fogAnisotropy = std::clamp(renderer.m_fogAnisotropy, -app_common::kFogAnisotropyMax, app_common::kFogAnisotropyMax);
    jLoad(*fg, "maxDistance", renderer.m_fogMaxDistance);
    // The froxel slices are spaced logarithmically from the 0.1 m near plane.
    renderer.m_fogMaxDistance = std::max(renderer.m_fogMaxDistance, 1.0f);
    jLoadVec3(*fg, "color", renderer.m_fogColor);
    renderer.m_fogColor = glm::clamp(renderer.m_fogColor, 0.0f, 1.0f);  // an albedo
    jLoad(*fg, "heightDensity", renderer.m_heightFogDensity);
    renderer.m_heightFogDensity = std::max(renderer.m_heightFogDensity, 0.0f);
    jLoad(*fg, "heightFalloff", renderer.m_heightFogFalloff);
    jLoad(*fg, "heightOffset", renderer.m_heightFogOffset);
    jLoad(*fg, "maxHeight", renderer.m_maxFogHeight);
    jLoad(*fg, "noiseScale", renderer.m_fogNoiseScale);
    jLoad(*fg, "noiseStrength", renderer.m_fogNoiseStrength);
    jLoad(*fg, "temporalBlend", renderer.m_fogTemporalBlend);
    renderer.m_fogTemporalBlend = std::clamp(renderer.m_fogTemporalBlend, 0.0f, 0.99f);
    jLoad(*fg, "blur", renderer.m_fogBlur);
    jLoad(*fg, "veilStability", renderer.m_fogVeilStability);
    renderer.m_fogVeilStability = std::clamp(renderer.m_fogVeilStability, 0.0f, 0.99f);
    jLoad(*fg, "primaryRaymarchSteps", renderer.m_primaryRaymarchSteps);
    // Same range as the slider; fog_raymarch.comp.hlsl caps the march at 96 steps.
    renderer.m_primaryRaymarchSteps = std::clamp(renderer.m_primaryRaymarchSteps, app_common::kPrimaryRaymarchStepsMin,
                                                 app_common::kPrimaryRaymarchStepsMax);
  }

  if(const nlohmann::json* ds = jSub(*rn, "dust"))
  {
    jLoad(*ds, "density", renderer.m_dustDensity);
    renderer.m_dustDensity = std::max(renderer.m_dustDensity, 0.0f);
    jLoad(*ds, "height", renderer.m_dustHeight);
    jLoadVec3(*ds, "color", renderer.m_dustColor);
    renderer.m_dustColor = glm::clamp(renderer.m_dustColor, 0.0f, 1.0f);  // an albedo
  }

  if(const nlohmann::json* fr = jSub(*rn, "froxel"))
  {
    jLoad(*fr, "tileSize", renderer.m_froxelTileSize);
    jLoad(*fr, "depthSlices", renderer.m_froxelSlices);
    // Tile size 0 would divide by zero when the grid is sized.
    renderer.m_froxelTileSize = std::clamp(renderer.m_froxelTileSize, Renderer::kFroxelTileSizeMin, Renderer::kFroxelTileSizeMax);
    renderer.m_froxelSlices = std::clamp(renderer.m_froxelSlices, Renderer::kFroxelSlicesMin, Renderer::kFroxelSlicesMax);
  }
}

void Config::saveRenderingSection(nlohmann::json& root, const ForestElement& element) const
{
  const Renderer& renderer = element.m_renderer;
  root["rendering"]        = {
      {"maxDepth", renderer.m_pushConst.maxDepth},
      {"visualAdaptationSpeed", renderer.m_visualAdaptationSpeed},
      {"leafSpecularity", renderer.m_pushConst.leafSpecularity},
      {"leafSubsurfaceStrength", renderer.m_pushConst.leafSubsurfaceStrength},
      {"plantBaseBlendHeight", renderer.m_pushConst.plantBaseBlendHeight},
      {"useTextures", renderer.m_pushConst.useTextures != 0},
      {"stratifiedEnvironmentSampling", renderer.settings().stratifiedEnvironmentSampling},
      {"checkerboardEnvironmentSampling", renderer.settings().checkerboardEnvironmentSampling},
      {"groupEnvironmentDirections2x2", renderer.settings().groupEnvironmentDirections2x2},
      {"useSkyAliasSampling", renderer.settings().useSkyAliasSampling},
      {"deferRussianRouletteFirstBounce", renderer.settings().deferRussianRouletteFirstBounce},
      {"giCompensationStrength", renderer.settings().giCompensationStrength},
      {"exposure", renderer.m_exposure},
      {"heatmapScale", renderer.m_heatMapScaling},
      {"skyEnvMapWidth", renderer.skyEnvMap().size().x},
      {"skyEnvMapHeight", renderer.skyEnvMap().size().y},
      {"clouds",
       {
           {"height", renderer.m_pushConst.cloudHeight},
           {"thickness", renderer.m_pushConst.cloudThickness},
           {"opacity", renderer.m_pushConst.cloudOpacity},
           {"scattering", renderer.m_pushConst.cloudScattering},
           {"absorption", renderer.m_pushConst.cloudAbsorption},
           {"noiseRatio", renderer.settings().cloudNoiseRatio},
           {"decorrelateShadowSamples", renderer.settings().decorrelateCloudShadowSamples},
           {"atmosphericHaze", renderer.m_pushConst.rayleighScatteringStrength},
       }},
      {"toneMapping",
       {
           {"curve", renderer.m_tmCurve},
           {"exposure", renderer.m_tmExposure},
           {"temperature", renderer.m_tmTemperature},
           {"tint", renderer.m_tmTint},
           {"saturation", renderer.m_tmSaturation},
           {"vibrance", renderer.m_tmVibrance},
           {"shadows", renderer.m_tmShadows},
           {"midtones", renderer.m_tmMidtones},
           {"highlights", renderer.m_tmHighlights},
           {"coolR", renderer.m_tmCoolR},
           {"coolG", renderer.m_tmCoolG},
           {"coolB", renderer.m_tmCoolB},
           {"warmR", renderer.m_tmWarmR},
           {"warmG", renderer.m_tmWarmG},
           {"warmB", renderer.m_tmWarmB},
           {"balance", renderer.m_tmBalance},
           {"whitePoint", renderer.m_tmWhitePoint},
           {"uchiP", renderer.m_tmUchiP},
           {"uchiA", renderer.m_tmUchiA},
           {"uchiM", renderer.m_tmUchiM},
           {"uchiL", renderer.m_tmUchiL},
           {"uchiC", renderer.m_tmUchiC},
           {"uchiB", renderer.m_tmUchiB},
           {"bandContrast", renderer.m_tmBandContrast},
           {"bandPivot", renderer.m_tmBandPivot},
           {"bandWidth", renderer.m_tmBandWidth},
           {"localEnabled", renderer.m_localTonemappingEnabled},
           {"localAdaptStrength", renderer.m_localAdaptStrength},
           {"localAdaptRadiusLog2", renderer.m_localAdaptRadiusLog2},
       }},
      {"bloom",
       {
           {"intensity", renderer.m_bloomIntensity},
           {"threshold", renderer.m_bloomThreshold},
           {"radius", renderer.m_bloomRadius},
           {"maxLuminance", renderer.m_bloomMaxLuminance},
       }},
      {"fog",
       {
           {"enabled", renderer.m_fogEnabled},
           {"strength", renderer.m_fogStrength},
           {"density", renderer.m_fogDensity},
           {"scattering", renderer.m_fogScattering},
           {"absorption", renderer.m_fogAbsorption},
           {"anisotropy", renderer.m_fogAnisotropy},
           {"maxDistance", renderer.m_fogMaxDistance},
           {"color", jVec3(renderer.m_fogColor)},
           {"heightDensity", renderer.m_heightFogDensity},
           {"heightFalloff", renderer.m_heightFogFalloff},
           {"heightOffset", renderer.m_heightFogOffset},
           {"maxHeight", renderer.m_maxFogHeight},
           {"noiseScale", renderer.m_fogNoiseScale},
           {"noiseStrength", renderer.m_fogNoiseStrength},
           {"temporalBlend", renderer.m_fogTemporalBlend},
           {"veilStability", renderer.m_fogVeilStability},
           {"blur", renderer.m_fogBlur},
           {"primaryRaymarchSteps", renderer.m_primaryRaymarchSteps},
       }},
      {"dust",
       {
           {"density", renderer.m_dustDensity},
           {"height", renderer.m_dustHeight},
           {"color", jVec3(renderer.m_dustColor)},
       }},
      {"froxel",
       {
           {"tileSize", renderer.m_froxelTileSize},
           {"depthSlices", renderer.m_froxelSlices},
       }},
  };
}

// ── animation ──
void Config::applyAnimationSection(const nlohmann::json& root, ForestElement& element) const
{
  const nlohmann::json* an = jSub(root, "animation");
  if(an == nullptr)
    return;

  Renderer& renderer = element.m_renderer;
  jLoad(*an, "windStrength", renderer.m_windStrength);
  renderer.m_windStrength = std::clamp(renderer.m_windStrength, 0.f, Renderer::kMaxWindStrength);
  jLoad(*an, "animate", renderer.m_animate);
  jLoad(*an, "animationStopDistance", renderer.m_animationStopDistance);

  // Player wake. Grouped under animation because that is what it is: foliage
  // deformation driven by the player rather than by the wind field.
  if(const nlohmann::json* wake = jSub(*an, "playerWake"))
  {
    PlayerWakeTracker& w = renderer.m_playerWake;

    // `enabled` deliberately yields to DXFOREST_WAKE_OFF, which exists so a
    // headless run can switch the feature off without reaching the UI. Loading
    // it here would let a saved `true` silently defeat that, since
    // seedOverridableDefaults runs at construction and the config lands after.
    if(getenv("DXFOREST_WAKE_OFF") == nullptr)
      jLoad(*wake, "enabled", w.enabled);
    else
      noteKey(*wake, "enabled");  // still a known key, just not honored

    jLoad(*wake, "strength", w.strength);
    jLoad(*wake, "radius", w.radius);
    jLoad(*wake, "halfHeight", w.halfHeight);
    jLoad(*wake, "eyeToBodyCenter", w.eyeToBodyCenter);
    jLoad(*wake, "lifetime", w.lifetime);
    jLoad(*wake, "recoveryFrequency", w.recoveryFrequency);
    jLoad(*wake, "recoveryDamping", w.recoveryDamping);
    jLoad(*wake, "overshoot", w.overshoot);
    jLoad(*wake, "staticPush", w.staticPush);
    jLoad(*wake, "maxPushAngle", w.maxPushAngle);
    jLoad(*wake, "depthExponent", w.depthExponent);
    // pow(0, exponent) at the trunk base must stay 0.
    w.depthExponent = std::max(w.depthExponent, 0.01f);
    jLoad(*wake, "referenceSpeed", w.referenceSpeed);
    jLoad(*wake, "groundCoverScale", w.groundCoverScale);
    jLoad(*wake, "groundCoverRadiusScale", w.groundCoverRadiusScale);
    jLoad(*wake, "groundCoverMaxFootprint", w.groundCoverMaxFootprint);
  }

  // Wind heading on the XZ plane, persisted as degrees (0 = +X, 90 = +Z).
  // Stored alongside windStrength so direction also survives restarts.
  if(jHas(*an, "windDirectionDeg"))
  {
    glm::vec2& direction = renderer.m_windDx12.getWindParams().globalWindDirection;
    float      deg       = std::atan2(direction.y, direction.x) * (180.0f / glm::pi<float>());
    jLoad(*an, "windDirectionDeg", deg);  // keeps the current value on a non-finite number
    const float rad = deg * (glm::pi<float>() / 180.0f);
    direction       = {std::cos(rad), std::sin(rad)};
  }
}

void Config::saveAnimationSection(nlohmann::json& root, const ForestElement& element) const
{
  const Renderer&          renderer = element.m_renderer;
  const glm::vec2          windDir  = renderer.m_windDx12.getWindParams().globalWindDirection;
  const float              windDeg  = std::atan2(windDir.y, windDir.x) * (180.0f / glm::pi<float>());
  const PlayerWakeTracker& wake     = renderer.m_playerWake;

  root["animation"] = {
      {"windStrength", renderer.m_windStrength},
      {"windDirectionDeg", windDeg},
      {"animate", renderer.m_animate},
      {"animationStopDistance", renderer.m_animationStopDistance},
      {"playerWake",
       {
           {"enabled", wake.enabled},
           {"strength", wake.strength},
           {"radius", wake.radius},
           {"halfHeight", wake.halfHeight},
           {"eyeToBodyCenter", wake.eyeToBodyCenter},
           {"lifetime", wake.lifetime},
           {"recoveryFrequency", wake.recoveryFrequency},
           {"recoveryDamping", wake.recoveryDamping},
           {"overshoot", wake.overshoot},
           {"staticPush", wake.staticPush},
           {"maxPushAngle", wake.maxPushAngle},
           {"depthExponent", wake.depthExponent},
           {"referenceSpeed", wake.referenceSpeed},
           {"groundCoverScale", wake.groundCoverScale},
           {"groundCoverRadiusScale", wake.groundCoverRadiusScale},
           {"groundCoverMaxFootprint", wake.groundCoverMaxFootprint},
       }},
  };
}

// ── wind ──
void Config::applyWindSection(const nlohmann::json& root, ForestElement& element) const
{
  const nlohmann::json* wn = jSub(root, "wind");
  if(wn == nullptr)
    return;

  Renderer& renderer = element.m_renderer;
  int32_t   mode     = static_cast<int32_t>(renderer.m_windMode);
  jLoad(*wn, "mode", mode);
  if(mode != ForestDx12::eRandomBreeze && mode != ForestDx12::eCustomWind)
  {
    LOGW("Config: wind.mode %d is not a wind mode, keeping %d\n", mode, static_cast<int32_t>(renderer.m_windMode));
    mode = static_cast<int32_t>(renderer.m_windMode);
  }
  renderer.m_windMode = static_cast<ForestDx12::WindMode>(mode);
  jLoad(*wn, "speedOverlay", renderer.m_windSpeedOverlay);
  jLoad(*wn, "enableFan", renderer.m_fanEnabled);
  jLoad(*wn, "fanStrength", renderer.settings().fanStrength);
  jLoad(*wn, "fanRadius", renderer.settings().fanRadius);
}

void Config::saveWindSection(nlohmann::json& root, const ForestElement& element) const
{
  const Renderer& renderer = element.m_renderer;
  root["wind"]             = {
      {"mode", static_cast<int32_t>(renderer.m_windMode)},
      {"speedOverlay", renderer.m_windSpeedOverlay},
      {"enableFan", renderer.m_fanEnabled},
      {"fanStrength", renderer.settings().fanStrength},
      {"fanRadius", renderer.settings().fanRadius},
  };
}

// ── visibility ──
void Config::applyVisibilitySection(const nlohmann::json& root, ForestElement& element) const
{
  const nlohmann::json* vi = jSub(root, "visibility");
  if(vi == nullptr)
    return;

  Renderer& renderer = element.m_renderer;
  jLoad(*vi, "showTerrain", renderer.m_showTerrain);
  jLoad(*vi, "showVegetation", renderer.m_showVegetation);
  jLoad(*vi, "scatteredObjectsEnabled", renderer.m_scatteredObjectsEnabled);
  jLoad(*vi, "terrainInGlobalPartition", renderer.m_terrainInGlobalPartition);
  jLoad(*vi, "useVisibilityBasedUpdate", renderer.m_useVisibilityBasedUpdate);
}

void Config::saveVisibilitySection(nlohmann::json& root, const ForestElement& element) const
{
  const Renderer& renderer = element.m_renderer;
  root["visibility"]       = {
      {"showTerrain", renderer.m_showTerrain},
      {"showVegetation", renderer.m_showVegetation},
      {"scatteredObjectsEnabled", renderer.m_scatteredObjectsEnabled},
      {"terrainInGlobalPartition", renderer.m_terrainInGlobalPartition},
      {"useVisibilityBasedUpdate", renderer.m_useVisibilityBasedUpdate},
  };
}

// ── scatteredObjects ──
void Config::applyScatteredObjectsSection(const nlohmann::json& root, ForestElement& element) const
{
  const nlohmann::json* so = jSub(root, "scatteredObjects");
  if(so == nullptr)
    return;

  Renderer& renderer          = element.m_renderer;
  float     radius            = renderer.m_scatteredDx12.getDesiredRadius();
  float     density           = renderer.m_scatteredDx12.getTargetDensity();
  float     clumpSize         = renderer.m_scatteredDx12.getFoliageClumpSize();
  float     clumpStrength     = renderer.m_scatteredDx12.getFoliageClumpStrength();
  float     propClumpSize     = renderer.m_scatteredDx12.getPropClumpSize();
  float     propClumpStrength = renderer.m_scatteredDx12.getPropClumpStrength();
  jLoad(*so, "maxDistance", radius);
  jLoad(*so, "targetDensity", density);
  jLoad(*so, "foliageClumpSize", clumpSize);
  jLoad(*so, "foliageClumpStrength", clumpStrength);
  jLoad(*so, "propClumpSize", propClumpSize);
  jLoad(*so, "propClumpStrength", propClumpStrength);
  renderer.m_scatteredDx12.setDesiredRadius(radius);
  renderer.m_scatteredDx12.setTargetDensity(density);
  renderer.m_scatteredDx12.setFoliageClumpSize(clumpSize);
  renderer.m_scatteredDx12.setFoliageClumpStrength(clumpStrength);
  renderer.m_scatteredDx12.setPropClumpSize(propClumpSize);
  renderer.m_scatteredDx12.setPropClumpStrength(propClumpStrength);
}

void Config::saveScatteredObjectsSection(nlohmann::json& root, const ForestElement& element) const
{
  const Renderer& renderer = element.m_renderer;
  root["scatteredObjects"] = {
      {"maxDistance", renderer.m_scatteredDx12.getDesiredRadius()},
      {"targetDensity", renderer.m_scatteredDx12.getTargetDensity()},
      {"foliageClumpSize", renderer.m_scatteredDx12.getFoliageClumpSize()},
      {"foliageClumpStrength", renderer.m_scatteredDx12.getFoliageClumpStrength()},
      {"propClumpSize", renderer.m_scatteredDx12.getPropClumpSize()},
      {"propClumpStrength", renderer.m_scatteredDx12.getPropClumpStrength()},
  };
}

// ── accelerationStructure ──
void Config::applyAccelerationStructureSection(const nlohmann::json& root, ForestElement& element) const
{
  const nlohmann::json* as = jSub(root, "accelerationStructure");
  if(as == nullptr)
    return;

  Renderer&               renderer        = element.m_renderer;
  AccelerationStructures& accel           = renderer.accelerationStructures();
  bool                    useRegularTlas  = accel.useRegularTlas();
  bool                    preferFastTrace = accel.preferFastTrace();
  jLoad(*as, "useRegularTlas", useRegularTlas);
  jLoad(*as, "preferFastTrace", preferFastTrace);
  accel.setUseRegularTlas(useRegularTlas);
  accel.setPreferFastTrace(preferFastTrace);
}

void Config::saveAccelerationStructureSection(nlohmann::json& root, const ForestElement& element) const
{
  const Renderer& renderer      = element.m_renderer;
  root["accelerationStructure"] = {
      {"useRegularTlas", renderer.accelerationStructures().useRegularTlas()},
      {"preferFastTrace", renderer.accelerationStructures().preferFastTrace()},
  };
}

// ── resolution ──
void Config::applyResolutionSection(const nlohmann::json& root, ForestElement& element) const
{
  const nlohmann::json* rs = jSub(root, "resolution");
  if(rs == nullptr)
    return;

  Renderer& renderer = element.m_renderer;
  jLoad(*rs, "forceFinalResolution", renderer.m_forceFinalResolution);
  const bool hasForcedWidth  = jHas(*rs, "forcedWidth");
  const bool hasForcedHeight = jHas(*rs, "forcedHeight");
  if(hasForcedWidth && hasForcedHeight)
  {
    uint32_t w = renderer.m_forcedFinalResolution.x;
    uint32_t h = renderer.m_forcedFinalResolution.y;
    jLoad(*rs, "forcedWidth", w);
    jLoad(*rs, "forcedHeight", h);
    // Same bounds as the UI (16384 is its ceiling, not a device limit).
    renderer.m_forcedFinalResolution = {std::clamp(w, 1u, 16384u), std::clamp(h, 1u, 16384u)};
  }
  const bool matchesPreset =
      app_common::findResolutionPreset(renderer.kSupportedForcedResolutions, renderer.m_forcedFinalResolution).has_value();
  // Derived rather than persisted, so it has to be cleared as well as set;
  // left latched, a reset back to a preset would leave the combo reading
  // "Custom" while the dimensions underneath are a preset.
  renderer.m_useCustomResolution = !matchesPreset;
  if(!matchesPreset)
  {
    renderer.m_customForcedResolution = renderer.m_forcedFinalResolution;
  }
  jLoad(*rs, "useLinearUpscaling", renderer.m_useLinearUpscaling);
  jLoad(*rs, "linearUpscalingFactor", renderer.m_linearUpscalingFactor);
}

void Config::saveResolutionSection(nlohmann::json& root, const ForestElement& element) const
{
  const Renderer& renderer = element.m_renderer;
  root["resolution"]       = {
      {"forceFinalResolution", renderer.m_forceFinalResolution},
      {"forcedWidth", renderer.m_forcedFinalResolution.x},
      {"forcedHeight", renderer.m_forcedFinalResolution.y},
      {"useLinearUpscaling", renderer.m_useLinearUpscaling},
      {"linearUpscalingFactor", renderer.m_linearUpscalingFactor},
  };
}

// ── dlss ──
void Config::applyDlssSection(const nlohmann::json& root, ForestElement& element) const
{
  const nlohmann::json* dl = jSub(root, "dlss");
  if(dl == nullptr)
    return;

  Renderer&     renderer  = element.m_renderer;
  const int32_t priorMode = static_cast<int32_t>(renderer.dlssBeautyMode());
  int32_t       mode      = priorMode;
  jLoad(*dl, "mode", mode);
  // Range-check before the cast: values outside eOff..eAA are not modes the
  // pipelines, onResize or the panels handle. An *unsupported* mode is harmless
  // (see below).
  if(mode < static_cast<int32_t>(Dlss::eOff) || mode > static_cast<int32_t>(Dlss::eAA))
  {
    LOGW("Invalid JSON field 'dlss.mode': %d is outside the supported range %d..%d; keeping %d\n", mode,
         static_cast<int32_t>(Dlss::eOff), static_cast<int32_t>(Dlss::eAA), priorMode);
    mode = priorMode;
  }
  // At startup this runs before the renderer's init stages, where
  // dlssSupported() is still false for every adapter: Renderer::initDlssStack()
  // demotes an unsupported mode later. A later apply (Reset, bench variants)
  // must not select DLSS on a device without it: onResize would use the
  // missing NGX context.
  if(renderer.isInitialized() && !renderer.dlssSupported() && mode != static_cast<int32_t>(Dlss::eOff)
     && mode != static_cast<int32_t>(Dlss::eOffAccumulation))
  {
    LOGW("'dlss.mode' %d needs DLSS, which this device does not support; using Off\n", mode);
    mode = static_cast<int32_t>(Dlss::eOff);
  }
  renderer.setDlssBeautyMode(static_cast<Dlss::Mode>(mode));
  jLoad(*dl, "useRR", renderer.dlssRayReconstruction().m_useRR);
  jLoad(*dl, "jitterSequence", renderer.settings().dlssJitterSequence);
  jLoad(*dl, "useHwDepth", renderer.settings().dlssUseHwDepth);
  jLoad(*dl, "diffuseAlbedoMultiplier", renderer.settings().dlssDiffuseAlbedoMultiplier);
  jLoad(*dl, "flattenAlbedoGuide", renderer.settings().dlssFlattenAlbedoGuide);
  jLoad(*dl, "diffuseTexturesTimesPi", renderer.settings().diffuseTexturesTimesPi);
  jLoad(*dl, "diffuseTextureSrgbTransform", renderer.settings().diffuseTextureSrgbTransform);
  if(renderer.settings().dlssJitterSequence >= render_shaderio::JITTER_SEQUENCE_COUNT)
    renderer.settings().dlssJitterSequence = render_shaderio::JITTER_SEQUENCE_HALTON_UNCLIPPED;
  if(renderer.settings().diffuseTextureSrgbTransform >= render_shaderio::DIFFUSE_SRGB_TRANSFORM_COUNT)
    renderer.settings().diffuseTextureSrgbTransform = render_shaderio::DIFFUSE_SRGB_TRANSFORM_NONE;

  // An unsupported value from a hand-edited config falls back to Default
  // rather than reaching NGX.
  int32_t rrPreset = static_cast<int32_t>(renderer.dlssRayReconstruction().m_preset);
  jLoad(*dl, "rrPreset", rrPreset);
  const auto loadedPreset = static_cast<NVSDK_NGX_RayReconstruction_Hint_Render_Preset>(rrPreset);
  renderer.dlssRayReconstruction().m_preset =
      app_common::isSupportedRrPreset(loadedPreset) ? loadedPreset : NVSDK_NGX_RayReconstruction_Hint_Render_Preset_Default;

  jLoad(*dl, "guideVizMode", renderer.postprocessCompositing().guideVizMode);
  renderer.postprocessCompositing().guideVizMode =
      std::clamp(renderer.postprocessCompositing().guideVizMode, int32_t(GUIDE_VIZ_OFF), int32_t(GUIDE_VIZ_SPECULAR_ALBEDO));

  if(const nlohmann::json* gc = jSub(*dl, "guideCleanup"))
  {
    GuideCleanup& g = renderer.postprocessGuide();
    jLoad(*gc, "enabled", g.enabled);
    jLoad(*gc, "depthQuantize", g.depthQuantize);
    jLoad(*gc, "depthQuantSteps", g.depthQuantSteps);
    jLoad(*gc, "normalMedian", g.normalMedian);
    jLoad(*gc, "normalStrength", g.normalStrength);
    jLoad(*gc, "depthEdgeThreshold", g.depthEdgeThreshold);
    jLoad(*gc, "mvDilation", g.mvDilation);
    jLoad(*gc, "roughnessClamp", g.roughnessClamp);
    jLoad(*gc, "roughnessMin", g.roughnessMin);
    jLoad(*gc, "roughnessMax", g.roughnessMax);
    jLoad(*gc, "specularClamp", g.specularClamp);
    jLoad(*gc, "specularAlbedoMax", g.specularAlbedoMax);

    g.depthQuantSteps = std::clamp(g.depthQuantSteps, app_common::kGuideDepthQuantStepsMin, app_common::kGuideDepthQuantStepsMax);
    g.normalStrength = std::clamp(g.normalStrength, app_common::kGuideNormalStrengthMin, app_common::kGuideNormalStrengthMax);
    g.depthEdgeThreshold =
        std::clamp(g.depthEdgeThreshold, app_common::kGuideDepthEdgeThresholdMin, app_common::kGuideDepthEdgeThresholdMax);
    g.roughnessMin = std::clamp(g.roughnessMin, app_common::kGuideRoughnessMin, app_common::kGuideRoughnessMax);
    g.roughnessMax = std::clamp(g.roughnessMax, g.roughnessMin, app_common::kGuideRoughnessMax);
    g.specularAlbedoMax = std::clamp(g.specularAlbedoMax, app_common::kGuideSpecularAlbedoMin, app_common::kGuideSpecularAlbedoMax);
  }
}

void Config::saveDlssSection(nlohmann::json& root, const ForestElement& element) const
{
  const Renderer&     renderer = element.m_renderer;
  const GuideCleanup& g        = renderer.postprocessGuide();
  root["dlss"]                 = {
      {"mode", static_cast<int32_t>(renderer.dlssBeautyMode())},
      {"useRR", renderer.dlssRayReconstruction().m_useRR},
      {"rrPreset", static_cast<int32_t>(renderer.dlssRayReconstruction().m_preset)},
      {"jitterSequence", renderer.settings().dlssJitterSequence},
      {"useHwDepth", renderer.settings().dlssUseHwDepth},
      {"diffuseAlbedoMultiplier", renderer.settings().dlssDiffuseAlbedoMultiplier},
      {"flattenAlbedoGuide", renderer.settings().dlssFlattenAlbedoGuide},
      {"diffuseTexturesTimesPi", renderer.settings().diffuseTexturesTimesPi},
      {"diffuseTextureSrgbTransform", renderer.settings().diffuseTextureSrgbTransform},
      {"guideVizMode", renderer.postprocessCompositing().guideVizMode},
      {"guideCleanup",
       {
           {"enabled", g.enabled},
           {"depthQuantize", g.depthQuantize},
           {"depthQuantSteps", g.depthQuantSteps},
           {"normalMedian", g.normalMedian},
           {"normalStrength", g.normalStrength},
           {"depthEdgeThreshold", g.depthEdgeThreshold},
           {"mvDilation", g.mvDilation},
           {"roughnessClamp", g.roughnessClamp},
           {"roughnessMin", g.roughnessMin},
           {"roughnessMax", g.roughnessMax},
           {"specularClamp", g.specularClamp},
           {"specularAlbedoMax", g.specularAlbedoMax},
       }},
  };
}

// ── streamline (DLSS Frame Generation + Reflex) ──
//
// The whole section compiles away without USE_STREAMLINE_FG, since the
// accessors it needs only exist in that build.
void Config::applyStreamlineSection(const nlohmann::json& root, ForestElement& element) const
{
#ifdef USE_STREAMLINE_FG
  const nlohmann::json* sl = jSub(root, "streamline");
  if(sl == nullptr)
    return;

  Renderer&              renderer   = element.m_renderer;
  StreamlineIntegration& streamline = renderer.dlssStreamline();

  bool fgEnabled = streamline.isFrameGenerationEnabled();
  jLoad(*sl, "frameGeneration", fgEnabled);
  // Asking for FG on an adapter that cannot do it puts Streamline into a
  // permanently failing state, so honor the request only when supported. DLSS-G
  // does not support the scRGB (FP16) swapchain either; at startup the swapchain
  // format is not known yet and onAttach turns Frame Generation off on scRGB.
  // Not dlssFgSupported(): the startup apply runs before initDlssStack sets it.
  streamline.setFrameGenerationEnabled(fgEnabled && streamline.isFrameGenerationSupported() && !renderer.m_hdrLinearOutput);

  uint32_t numFrames = streamline.getNumFramesToGenerate();
  jLoad(*sl, "numFramesToGenerate", numFrames);
  streamline.setNumFramesToGenerate(std::max(1u, numFrames));

  int32_t queueMode = static_cast<int32_t>(streamline.getQueueParallelismMode());
  jLoad(*sl, "queueParallelismMode", queueMode);
  streamline.setQueueParallelismMode(static_cast<sl::DLSSGQueueParallelismMode>(std::clamp(queueMode, 0, 1)));

  bool flag = streamline.getFlagRetainResourcesWhenOff();
  jLoad(*sl, "retainResourcesWhenOff", flag);
  streamline.setFlagRetainResourcesWhenOff(flag);

  flag = streamline.getFlagRequestVRAMEstimate();
  jLoad(*sl, "requestVramEstimate", flag);
  streamline.setFlagRequestVRAMEstimate(flag);

  flag = streamline.getFlagShowOnlyInterpolatedFrame();
  jLoad(*sl, "showOnlyInterpolatedFrame", flag);
  streamline.setFlagShowOnlyInterpolatedFrame(flag);

  flag = streamline.getFlagFullscreenMenuDetection();
  jLoad(*sl, "fullscreenMenuDetection", flag);
  streamline.setFlagFullscreenMenuDetection(flag);

  bool dynRes = streamline.getFlagDynamicResolutionEnabled();
  jLoad(*sl, "dynamicResolution", dynRes);
  streamline.setFlagDynamicResolutionEnabled(dynRes);

  uint32_t dynW = streamline.getDynamicResolutionWidth();
  uint32_t dynH = streamline.getDynamicResolutionHeight();
  jLoad(*sl, "dynamicResolutionWidth", dynW);
  jLoad(*sl, "dynamicResolutionHeight", dynH);
  streamline.setDynamicResolutionSize(std::max(app_common::kDynamicResolutionMinPx, dynW),
                                      std::max(app_common::kDynamicResolutionMinPx, dynH));

  int32_t reflexMode = static_cast<int32_t>(streamline.getReflexMode());
  jLoad(*sl, "reflexMode", reflexMode);
  streamline.setReflexMode(static_cast<sl::ReflexMode>(std::clamp(reflexMode, 0, 2)));

  uint32_t frameLimitUs = streamline.getReflexFrameLimitUs();
  jLoad(*sl, "reflexFrameLimitUs", frameLimitUs);
  streamline.setReflexFrameLimitUs(std::min(frameLimitUs, app_common::kReflexFrameLimitMaxUs));

  // FG takes ownership of the present mode, so re-assert the vsync state the
  // rest of the config asked for -- the same sequence the FG checkbox runs.
  if(element.m_app != nullptr)
  {
    element.m_app->setVsync(element.m_app->isVsync());
    if(streamline.isFrameGenerationEnabled())
      element.m_app->setVsync(false);
  }
#else
  // Not compiled in, but the keys are still legitimate: a config saved by a
  // frame-generation build must not trip the unknown-key check here.  Every
  // key of the section is accepted, since this build cannot tell a valid one
  // from a typo.
  if(const nlohmann::json* sl = jSub(root, "streamline"))
  {
    for(const auto& item : sl->items())
      noteKey(*sl, item.key().c_str());
  }
  (void)element;
#endif
}

void Config::saveStreamlineSection(nlohmann::json& root, const ForestElement& element) const
{
#ifdef USE_STREAMLINE_FG
  const StreamlineIntegration& streamline = element.m_renderer.dlssStreamline();
  root["streamline"]                      = {
      {"frameGeneration", streamline.isFrameGenerationEnabled()},
      {"numFramesToGenerate", streamline.getNumFramesToGenerate()},
      {"queueParallelismMode", static_cast<int32_t>(streamline.getQueueParallelismMode())},
      {"retainResourcesWhenOff", streamline.getFlagRetainResourcesWhenOff()},
      {"requestVramEstimate", streamline.getFlagRequestVRAMEstimate()},
      {"showOnlyInterpolatedFrame", streamline.getFlagShowOnlyInterpolatedFrame()},
      {"fullscreenMenuDetection", streamline.getFlagFullscreenMenuDetection()},
      {"dynamicResolution", streamline.getFlagDynamicResolutionEnabled()},
      {"dynamicResolutionWidth", streamline.getDynamicResolutionWidth()},
      {"dynamicResolutionHeight", streamline.getDynamicResolutionHeight()},
      {"reflexMode", static_cast<int32_t>(streamline.getReflexMode())},
      {"reflexFrameLimitUs", streamline.getReflexFrameLimitUs()},
  };
#else
  (void)root;
  (void)element;
#endif
}

// ── aircraftFleet ──
void Config::applyAircraftFleetSection(const nlohmann::json& root, ForestElement& element) const
{
  const nlohmann::json* hf = jSub(root, "aircraftFleet");
  if(hf == nullptr)
    return;

  Renderer& renderer = element.m_renderer;
  jLoad(*hf, "enabled", renderer.m_enableAircraftFleet);
  jLoad(*hf, "searchlights", renderer.m_aircraftFleetSearchlights);
  uint32_t count = renderer.m_aircraftFleetCount;
  jLoad(*hf, "count", count);
  renderer.m_aircraftFleetCount = std::min(count, renderer.m_aircraftFleetMax);
  jLoad(*hf, "viewLead", renderer.m_fleetViewLead);
  jLoad(*hf, "spread", renderer.m_fleetSpread);
  int32_t camMode = static_cast<int32_t>(renderer.m_fleetCameraMode);
  jLoad(*hf, "cameraMode", camMode);
  if(camMode < 0 || camMode > static_cast<int32_t>(Renderer::FleetCameraMode::FirstPerson))
  {
    LOGW("Config: aircraftFleet.cameraMode %d is out of range, keeping %d\n", camMode,
         static_cast<int32_t>(renderer.m_fleetCameraMode));
    camMode = static_cast<int32_t>(renderer.m_fleetCameraMode);
  }
  renderer.m_fleetCameraMode = static_cast<Renderer::FleetCameraMode>(camMode);
  jLoad(*hf, "attachCamera", renderer.m_attachCameraToFleetAircraft);
  uint32_t camIndex = renderer.m_fleetCameraIndex;
  jLoad(*hf, "cameraIndex", camIndex);
  // The fleet can shrink between save and load, so an index saved from a larger
  // fleet would otherwise address an aircraft outside the current one.
  renderer.m_fleetCameraIndex = renderer.m_aircraftFleetCount > 0 ? std::min(camIndex, renderer.m_aircraftFleetCount - 1) : 0u;
}

void Config::saveAircraftFleetSection(nlohmann::json& root, const ForestElement& element) const
{
  const Renderer& renderer = element.m_renderer;
  root["aircraftFleet"]    = {
      {"enabled", renderer.m_enableAircraftFleet},
      {"searchlights", renderer.m_aircraftFleetSearchlights},
      {"count", renderer.m_aircraftFleetCount},
      {"viewLead", renderer.m_fleetViewLead},
      {"spread", renderer.m_fleetSpread},
      {"cameraMode", static_cast<int32_t>(renderer.m_fleetCameraMode)},
      {"attachCamera", renderer.m_attachCameraToFleetAircraft},
      {"cameraIndex", renderer.m_fleetCameraIndex},
  };
}

// ── gamepad ──
void Config::applyGamepadSection(const nlohmann::json& root, ForestElement& element) const
{
  const nlohmann::json* gp = jSub(root, "gamepad");
  if(gp == nullptr)
    return;

  jLoad(*gp, "lookSensitivity", element.m_input.gamepad.config.lookSensitivity);
  jLoad(*gp, "moveSensitivity", element.m_input.gamepad.config.moveSensitivity);
  jLoad(*gp, "deadZone", element.m_input.gamepad.config.deadZone);
  jLoad(*gp, "responseExponent", element.m_input.gamepad.config.responseExponent);
  // Slider range for the dead zone; processStick divides by (1 - deadZone) and by the stick magnitude.
  element.m_input.gamepad.config.deadZone =
      std::clamp(element.m_input.gamepad.config.deadZone, GamepadController::kDeadZoneMin, GamepadController::kDeadZoneMax);
  // The Response curve slider's range.
  element.m_input.gamepad.config.responseExponent = std::clamp(element.m_input.gamepad.config.responseExponent, 1.0f, 3.0f);
  jLoad(*gp, "triggerDeltaThreshold", element.m_input.gamepad.config.triggerDeltaThreshold);
  jLoad(*gp, "speedChangePerTravel", element.m_input.gamepad.config.speedChangePerTravel);
  jLoad(*gp, "invertPitch", element.m_input.gamepad.config.invertPitch);
}

void Config::saveGamepadSection(nlohmann::json& root, const ForestElement& element) const
{
  root["gamepad"] = {
      {"lookSensitivity", element.m_input.gamepad.config.lookSensitivity},
      {"moveSensitivity", element.m_input.gamepad.config.moveSensitivity},
      {"deadZone", element.m_input.gamepad.config.deadZone},
      {"responseExponent", element.m_input.gamepad.config.responseExponent},
      {"triggerDeltaThreshold", element.m_input.gamepad.config.triggerDeltaThreshold},
      {"speedChangePerTravel", element.m_input.gamepad.config.speedChangePerTravel},
      {"invertPitch", element.m_input.gamepad.config.invertPitch},
  };
}

// ── camera ──
// Startup viewpoint. Keys and value layout match nvutils::CameraManipulator::Camera
// and what nvgui::camera writes, so a camera copied out of the UI pastes straight in.
//
// Writes m_startupCamera rather than touching g_cameraManip: this runs before the
// manipulator exists on the -f path, and createScene would overwrite it afterwards
// in any case.  finalizePushConstantsAndLightGrid applies it.
//
// Read as doubles, not via jLoadVec3: these world coordinates carry six significant
// figures before the point, and rounding to float shifts the eye by centimeters.
void Config::applyCameraSection(const nlohmann::json& root, ForestElement& element) const
{
  const nlohmann::json* cm = jSub(root, "camera");
  if(cm == nullptr)
    return;

  auto loadDVec = [](const nlohmann::json& j, const char* key, double* out, size_t n) {
    if(!jHas(j, key) || !j.at(key).is_array() || j.at(key).size() < n)
      return;
    const nlohmann::json& arr = j.at(key);
    for(size_t i = 0; i < n; ++i)
      if(!arr.at(i).is_number())
        return;
    for(size_t i = 0; i < n; ++i)
      out[i] = arr.at(i).get<double>();
  };

  nvutils::CameraManipulator::Camera&      cam      = element.m_renderer.m_startupCamera;
  const nvutils::CameraManipulator::Camera previous = cam;
  loadDVec(*cm, "eye", &cam.eye.x, 3);
  loadDVec(*cm, "ctr", &cam.ctr.x, 3);
  loadDVec(*cm, "up", &cam.up.x, 3);
  glm::dvec2 clip = cam.nearFar;
  loadDVec(*cm, "clip", &clip.x, 2);
  if(std::isfinite(clip.x) && std::isfinite(clip.y) && clip.x > 0.0 && clip.y > clip.x)
    cam.nearFar = clip;
  else
    LOGW("Config: camera.clip must contain finite planes with 0 < near < far; keeping the previous planes\n");
  loadDVec(*cm, "orthMag", &cam.orthMag.x, 2);
  jLoad(*cm, "fov", cam.fov);
  // CameraManipulator::setCamera rejects the whole camera for one bad value.
  const auto finite3 = [](const glm::dvec3& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); };
  const bool finite = finite3(cam.eye) && finite3(cam.ctr) && finite3(cam.up);
  if(!finite || !std::isfinite(cam.fov) || cam.fov < nvutils::CameraConstants::MIN_FOV
     || cam.fov > nvutils::CameraConstants::MAX_FOV || glm::length(cam.up) <= nvutils::CameraConstants::EPSILON
     || glm::distance(cam.eye, cam.ctr) < nvutils::CameraConstants::MIN_DISTANCE)
  {
    LOGW("Config: camera needs finite values, a fov in [%g, %g] degrees, a nonzero up and eye apart from ctr; keeping the previous camera\n",
         nvutils::CameraConstants::MIN_FOV, nvutils::CameraConstants::MAX_FOV);
    cam.eye = previous.eye;
    cam.ctr = previous.ctr;
    cam.up  = previous.up;
    cam.fov = previous.fov;
  }
  int32_t projection = static_cast<int32_t>(cam.projectionType);
  jLoad(*cm, "projectionType", projection);
  if(projection != static_cast<int32_t>(nvutils::CameraManipulator::Perspective)
     && projection != static_cast<int32_t>(nvutils::CameraManipulator::Orthographic))
  {
    LOGW("Config: camera.projectionType %d is out of range, keeping %d\n", projection, static_cast<int32_t>(cam.projectionType));
    projection = static_cast<int32_t>(cam.projectionType);
  }
  cam.projectionType = static_cast<nvutils::CameraManipulator::ProjectionType>(projection);
}

// ── player ──
void Config::applyPlayerSection(const nlohmann::json& root, ForestElement& element) const
{
  const nlohmann::json* pl = jSub(root, "player");
  if(pl == nullptr)
    return;

  int32_t mode = static_cast<int32_t>(element.m_input.player.getMode());
  jLoad(*pl, "mode", mode);
  // The UI indexes kPlayerModeNames with the mode.
  if(mode < 0 || mode > static_cast<int32_t>(PlayerMode::Aircraft))
  {
    LOGW("Config: player.mode %d is out of range, keeping %d\n", mode, static_cast<int32_t>(element.m_input.player.getMode()));
    mode = static_cast<int32_t>(element.m_input.player.getMode());
  }
  element.m_input.player.setMode(static_cast<PlayerMode>(mode));
  float inertia = static_cast<float>(element.m_input.player.getCameraInertia());
  jLoad(*pl, "cameraInertia", inertia);
  element.m_input.player.setCameraInertia(inertia);
  bool preventBelowGround = element.m_input.player.getPreventBelowGround();
  jLoad(*pl, "preventBelowGround", preventBelowGround);
  element.m_input.player.setPreventBelowGround(preventBelowGround);
  bool restrictToTerrainBounds = element.m_input.player.getRestrictToTerrainBounds();
  jLoad(*pl, "restrictToTerrainBounds", restrictToTerrainBounds);
  element.m_input.player.setRestrictToTerrainBounds(restrictToTerrainBounds);
}

void Config::savePlayerSection(nlohmann::json& root, const ForestElement& element) const
{
  root["player"] = {
      {"mode", static_cast<int32_t>(element.m_input.player.getMode())},
      {"cameraInertia", static_cast<float>(element.m_input.player.getCameraInertia())},
      {"preventBelowGround", element.m_input.player.getPreventBelowGround()},
      {"restrictToTerrainBounds", element.m_input.player.getRestrictToTerrainBounds()},
  };
}

// ── aircraft ──
// applyAircraftSection only consumes UI-mediated knobs (minAltitude /
// downwashSpeed). saveAircraftSection additionally emits the model path, which
// saveAllParameters makes relative to the saved file; the path is loaded by
// loadFromFile() and never touched by the UI, so apply has no counterpart for it.
//
// `position` / `yaw` are apply-only: an authored pose is kept on save, but the
// live aircraft pose is never written, which would pin the aircraft on every
// later load of a user-saved config.
void Config::applyAircraftSection(const nlohmann::json& root, ForestElement& element) const
{
  const nlohmann::json* hc = jSub(root, "aircraft");
  if(hc == nullptr || !hc->is_object())
    return;

  Aircraft& ac     = element.m_input.player.getAircraft();
  float     minAlt = static_cast<float>(ac.config.minAltitude);
  jLoad(*hc, "minAltitude", minAlt);
  // The UI range: a negative value would lower the terrain backstop below the ground.
  ac.config.minAltitude = std::clamp(minAlt, 0.f, 10.f);
  float downwash        = static_cast<float>(ac.config.downwashSpeed);
  jLoad(*hc, "downwashSpeed", downwash);
  ac.config.downwashSpeed = downwash;

  noteKey(*hc, "yaw");  // only read alongside position, but a known key either way
  if(jHas(*hc, "position"))
  {
    glm::vec3 pos(0.0f);
    jLoadVec3(*hc, "position", pos);
    float yaw = 0.0f;
    jLoad(*hc, "yaw", yaw);
    // Routed through Player rather than straight at the Aircraft because
    // Player::init applies `player.mode` first, and setMode(Aircraft) would
    // overwrite the position we just set.
    element.m_input.player.setStartupAircraftPose(glm::dvec3(pos), double(yaw));
  }
}

void Config::saveAircraftSection(nlohmann::json& root, const ForestElement& element) const
{
  const Renderer& renderer = element.m_renderer;
  const Aircraft& ac       = element.m_input.player.getAircraft();

  // Overlay rather than replace, so authored keys such as position / yaw
  // survive. A bare-path form becomes an object: it has to carry the knobs.
  nlohmann::json& node = root["aircraft"];
  if(!node.is_object())
    node = nlohmann::json::object();
  node["model"]         = nvutils::utf8FromPath(renderer.m_aircraftModelPath);
  node["minAltitude"]   = static_cast<float>(ac.config.minAltitude);
  node["downwashSpeed"] = static_cast<float>(ac.config.downwashSpeed);
}

#if DXFOREST_ENABLE_AUDIO
// ── audio ──
// Volumes only, in both directions. The clip lists are scene content, parsed
// once by loadFromFile into resolved absolute paths and handed to
// AudioSystem::init: re-applying them to a running system would mean tearing
// down the device and re-decoding every clip mid-frame, and emitting them on
// save would let a nudged slider overwrite the scene's sound design. So the
// round-trip covers exactly the six numbers the Quick controls panel can move;
// saveAllParameters preserves the rest of the section because it overlays onto
// the original JSON rather than rebuilding it.
void Config::applyAudioSection(const nlohmann::json& root, ForestElement& element) const
{
  const nlohmann::json* au = jSub(root, "audio");
  if(au == nullptr)
    return;

  audio::Settings& live = element.m_audio.settings();
  jLoad(*au, "masterVolume", live.masterVolume);
  if(const nlohmann::json* vol = jSub(*au, "volumes"))
  {
    jLoad(*vol, "ambience", live.busVolume[audio::eBusAmbience]);
    jLoad(*vol, "footsteps", live.busVolume[audio::eBusFootsteps]);
    jLoad(*vol, "player", live.busVolume[audio::eBusPlayer]);
    jLoad(*vol, "aircraft", live.busVolume[audio::eBusAircraft]);
    jLoad(*vol, "spell", live.busVolume[audio::eBusSpell]);
  }
  element.m_audio.applyVolumes();
}

void Config::saveAudioSection(nlohmann::json& root, const ForestElement& element) const
{
  const audio::Settings& live = element.m_audio.settings();
  // Overlay, not replace: root["audio"] already holds the scene's clip lists
  // when the config was loaded from a file, and they must survive.
  nlohmann::json& node = root["audio"];
  node["masterVolume"] = live.masterVolume;
  node["volumes"]      = {
      {"ambience", live.busVolume[audio::eBusAmbience]}, {"footsteps", live.busVolume[audio::eBusFootsteps]},
      {"player", live.busVolume[audio::eBusPlayer]},     {"aircraft", live.busVolume[audio::eBusAircraft]},
      {"spell", live.busVolume[audio::eBusSpell]},
  };
}

#endif  // DXFOREST_ENABLE_AUDIO

// ── videoCapture ──
void Config::applyVideoCaptureSection(const nlohmann::json& root, ForestElement& element) const
{
  const nlohmann::json* vc = jSub(root, "videoCapture");
  if(vc == nullptr)
    return;

  jLoad(*vc, "fps", element.m_videoCaptureSystem.fps);
  jLoad(*vc, "codecIndex", element.m_videoCaptureSystem.codecIndex);
  jLoad(*vc, "bitrateMbps", element.m_videoCaptureSystem.bitrateMbps);

  // ImGui sliders never write back a clamp, so an out-of-range value from JSON
  // would survive untouched and be reported as the recording bitrate even though
  // the encoder silently caps it.
  element.m_videoCaptureSystem.fps =
      std::clamp(element.m_videoCaptureSystem.fps, app_common::kVideoCaptureFpsMin, app_common::kVideoCaptureFpsMax);
  element.m_videoCaptureSystem.bitrateMbps = VideoCaptureSystem::clampBitrateMbps(element.m_videoCaptureSystem.bitrateMbps);
  // 0 = H.264, 1 = H.265, the two entries of the Codec combo.
  element.m_videoCaptureSystem.codecIndex = std::clamp(element.m_videoCaptureSystem.codecIndex, 0, 1);
}

void Config::saveVideoCaptureSection(nlohmann::json& root, const ForestElement& element) const
{
  root["videoCapture"] = {
      {"fps", element.m_videoCaptureSystem.fps},
      {"codecIndex", element.m_videoCaptureSystem.codecIndex},
      {"bitrateMbps", element.m_videoCaptureSystem.bitrateMbps},
  };
}

// ── fullscreen ──
void Config::applyFullscreenSection(const nlohmann::json& root, ForestElement& element) const
{
  // Both directions, not just entering: this runs on Reset as well as at
  // startup, and a reset taken while fullscreen has to be able to put the
  // window back the way the snapshot found it.
  if(jHas(root, "fullscreen") && root["fullscreen"].is_boolean())
  {
    element.m_pendingFullscreenTarget = root["fullscreen"].get<bool>();
    element.m_pendingFullscreen       = true;
  }
  jLoad(root, "hideControlsInFullscreen", element.m_hideControlsInFullscreen);
}

void Config::saveFullscreenSection(nlohmann::json& root, const ForestElement& element) const
{
  // A request still pending (the startup snapshot runs before it is applied) is the state to keep.
  root["fullscreen"] = element.m_pendingFullscreen ? element.m_pendingFullscreenTarget : element.m_isFullscreen;
  root["hideControlsInFullscreen"] = element.m_hideControlsInFullscreen;
}

// applyUiParameters re-parses the raw JSON we loaded earlier (rather than
// mutating ConfigValues) so values not represented in the strongly-typed
// struct (UI-only knobs, optional keys, etc.) can still
// find their way into Renderer / ForestElement state.  Each helper called
// below mirrors one top-level JSON object; (apply, save) pairs are kept
// side-by-side above so any new key can be added to both halves in one
// edit.
void Config::applyUiParameters(ForestElement& element) const
{
  if(m_rawJsonContent.empty())
    return;

  nlohmann::json root;
  try
  {
    root = nlohmann::json::parse(m_rawJsonContent);
  }
  catch(const std::exception& e)
  {
    LOGE("Failed to parse JSON for UI parameters: %s\n", e.what());
    return;
  }

  applyAllSections(root, element);

  // First apply after a load: the file has now been read end to end, so this
  // is the one moment the record of what was asked for is complete. Later
  // re-applies from the UI record too, but nothing reads those records.
  if(s_consumedKeys.reportPending)
  {
    foldConsumedKeys(root);
    reportUnknownKeys(root);
  }
  else
  {
    s_consumedKeys.byNode.clear();
  }
}

void Config::applyPostInitSections(ForestElement& element) const
{
  if(m_rawJsonContent.empty())
    return;

  nlohmann::json root;
  try
  {
    root = nlohmann::json::parse(m_rawJsonContent);
  }
  catch(const std::exception&)
  {
    return;  // applyUiParameters already reported the parse error
  }
  applyScatteredObjectsSection(root, element);
  s_consumedKeys.byNode.clear();  // the unknown-key report has already run
}

void Config::applyAllSections(const nlohmann::json& root, ForestElement& element) const
{
  applyTopLevelSection(root, element);
  applyRenderModeSection(root, element);
  applyEnvironmentSection(root, element);
  applyLightsSection(root, element);
  applyLodControlSection(root, element);
  applyRenderingSection(root, element);
  applyAnimationSection(root, element);
  applyWindSection(root, element);
  applyVisibilitySection(root, element);
  applyScatteredObjectsSection(root, element);
  applyAccelerationStructureSection(root, element);
  applyResolutionSection(root, element);
  applyDlssSection(root, element);
  applyStreamlineSection(root, element);
  applyAircraftFleetSection(root, element);
  applyGamepadSection(root, element);
  applyPlayerSection(root, element);
  applyCameraSection(root, element);
  applyAircraftSection(root, element);
#if DXFOREST_ENABLE_AUDIO
  applyAudioSection(root, element);
#endif  // DXFOREST_ENABLE_AUDIO
  applyVideoCaptureSection(root, element);
  applyFullscreenSection(root, element);
}

void Config::saveAllSections(nlohmann::json& root, const ForestElement& element) const
{
  saveTopLevelSection(root, element);
  saveRenderModeSection(root, element);
  saveEnvironmentSection(root, element);
  saveLightsSection(root, element);
  saveLodControlSection(root, element);
  saveRenderingSection(root, element);
  saveAnimationSection(root, element);
  saveWindSection(root, element);
  saveVisibilitySection(root, element);
  saveScatteredObjectsSection(root, element);
  saveAccelerationStructureSection(root, element);
  saveResolutionSection(root, element);
  saveDlssSection(root, element);
  saveStreamlineSection(root, element);
  saveAircraftFleetSection(root, element);
  saveGamepadSection(root, element);
  savePlayerSection(root, element);
  saveAircraftSection(root, element);
#if DXFOREST_ENABLE_AUDIO
  saveAudioSection(root, element);
#endif  // DXFOREST_ENABLE_AUDIO
  saveVideoCaptureSection(root, element);
  saveFullscreenSection(root, element);
}

void Config::captureInitialSnapshot(const ForestElement& element)
{
  // Mirror saveAllParameters but to an in-memory json object instead
  // of a file -- we want the sibling apply helpers (which re-parse
  // the same key shape) to see exactly the keys the save helpers
  // emit, so the round-trip is byte-stable.  Starting from the
  // already-parsed user JSON (when any) means manual / forward-compat
  // keys the UI doesn't know about are also preserved across a Reset.
  m_initialSnapshot = nlohmann::json{};
  if(!m_rawJsonContent.empty())
  {
    try
    {
      m_initialSnapshot = nlohmann::json::parse(m_rawJsonContent);
    }
    catch(const std::exception&)
    {
      m_initialSnapshot = nlohmann::json{};
    }
  }

  saveAllSections(m_initialSnapshot, element);
}

void Config::resetToInitial(ForestElement& element) const
{
  if(!hasInitialSnapshot())
    return;
  applyAllSections(m_initialSnapshot, element);
  s_consumedKeys.byNode.clear();  // the snapshot is not the file; nothing to report
}

namespace {
void collectUnconsumedKeys(const nlohmann::json& node, const std::string& path, std::vector<std::string>& unknown)
{
  if(!node.is_object())
    return;
  const auto                   it       = s_consumedKeys.byNode.find(&node);
  const std::set<std::string>* consumed = it != s_consumedKeys.byNode.end() ? &it->second : nullptr;
  // Same rule as reportUnknownKeys: objects no reader inspected are free-form, except the root.
  if(consumed == nullptr && !path.empty())
    return;
  for(const auto& item : node.items())
  {
    const std::string childPath = jChildPath(path, item.key());
    if(consumed == nullptr || consumed->count(item.key()) == 0)
      unknown.push_back(childPath);
    else
      collectUnconsumedKeys(item.value(), childPath, unknown);
  }
}
}  // namespace

std::vector<std::string> Config::applyOverrides(const nlohmann::json& overrides, ForestElement& element) const
{
  s_consumedKeys.byNode.clear();
  applyAllSections(overrides, element);
  std::vector<std::string> unknown;
  collectUnconsumedKeys(overrides, {}, unknown);
  s_consumedKeys.byNode.clear();
  return unknown;
}

// saveAllParameters serializes the live UI state back into JSON.  We start
// from a re-parsed copy of the originally-loaded JSON so any key the user
// authored manually but the UI doesn't know about (forward-compatible
// config knobs, comments-as-keys, ...) is preserved across a load/save
// round-trip.  saveTopLevelSection also emits the load-time-only keys (hdr /
// forestPtlasMaxInstanceCountPercentage / assetLodding) that
// applyTopLevelSection does not restore; saveAllSections runs the save
// sections in the same order as the apply sections in applyAllSections.
bool Config::saveAllParameters(const ForestElement& element, const std::filesystem::path& path) const
{
  nlohmann::json root;
  if(!m_rawJsonContent.empty())
  {
    try
    {
      root = nlohmann::json::parse(m_rawJsonContent);
    }
    catch(const std::exception&)
    {
    }
  }

  saveAllSections(root, element);

  // The aircraft model is rewritten relative to the saved file; the other
  // relative scene paths are kept from the original config and resolve against
  // the saved file's folder, so saving elsewhere is flagged.
  const std::filesystem::path destDir = std::filesystem::absolute(path).parent_path();
  if(root.contains("aircraft") && root["aircraft"].is_object())
    root["aircraft"]["model"] = configRelativePath(destDir, element.m_renderer.m_aircraftModelPath);
  if(!m_basePath.empty() && destDir.lexically_normal() != m_basePath.lexically_normal())
    LOGW("Parameters saved outside %s: relative scene paths kept from the original config (biome, terrain, scatter, play, audio, cachePath) now resolve against %s\n",
         nvutils::utf8FromPath(m_basePath).c_str(), nvutils::utf8FromPath(destDir).c_str());

  // Through a temporary file, so a failed write never truncates the config being overwritten.
  // replace: a path outside UTF-8 must not abort the save.
  const bool written = scene::writeCacheFile(path, "parameters", [&](std::ostream& os) {
    os << root.dump(2, ' ', false, nlohmann::json::error_handler_t::replace) << '\n';
  });
  if(written)
    LOGI("Parameters saved to: %s\n", nvutils::utf8FromPath(path).c_str());
  return written;
}

}  // namespace appconfig
