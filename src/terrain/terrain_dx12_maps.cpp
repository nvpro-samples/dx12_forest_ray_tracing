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

// CPU side of the terrain GPU map and material preparation.
//
// initMaps() takes the host-side Terrain (CPU samples, the baked water field
// and the optional map-spec albedo / normal images) to the GPU images TerrainDx12
// binds at runtime: heightMap, materialMap, albedoMap, normalMap and
// waterSurfaceHeight. The plant stamp map that displaces the terrain on top of
// this heightmap is baked separately by TextureBaker (terrain_texture_baker.cpp)
// and read by the tessellation shaders through TerrainBuilding::stampMap.
//
// initMaterials() registers one GltfShadeMaterial per (terrain type, variant),
// uploads the material layout buffer and writes the resolved flat material id
// into every TerrainSample.
//
// Both are thin orchestrators over named phase helpers (private members of
// TerrainDx12, declared in terrain_dx12.hpp). Cross-phase scratch lives on
// `TerrainDx12::MapInitContext` and `TerrainDx12::MaterialInitContext`, defined in
// this file; the remaining helpers are anonymous-namespace free functions.

#include <cstdlib>
#include <glm/gtc/packing.hpp>
#include <filesystem>
#include <algorithm>
#include <array>
#include <cstring>
#include <thread>
#include <vector>

#include "terrain_dx12.hpp"
#include "resources.hpp"
#include "scene_dx12.hpp"
#include "terrain_generator.hpp"
#include "terrain_loader.hpp"  // forEachRowParallel, ImageData / loadImage.
#include "app_config.hpp"
#include "stb_image.h"
#include "nvutils/logger.hpp"
#include "nvutils/file_operations.hpp"
#include "nvutils/parallel_work.hpp"

namespace {

// -----------------------------------------------------------------------------
// Map-building helpers (used by initMaps and its phase helpers).
// -----------------------------------------------------------------------------

// Compute one row j of the gradient-derived terrain normal map. Uses an
// extended 5x5 Sobel-like kernel (weights {1,2,4,2,1}) to estimate dHeight/dX
// and dHeight/dZ from the host heightmap (Terrain::get's clamped bilinear
// sample, scaled to meters by `heightScale`), then writes the (X,Z) normal
// components of pixel (i,j) packed as fp16 into `normalMap`. The Y component
// is recovered at sample time as sqrt(1 - X*X - Z*Z) to keep the on-disk and
// in-memory normal-map storage compact (BC5-friendly two-channel layout).
static void computeGradientNormalMapRow(uint32_t                   j,
                                        uint32_t                   normalMapWidth,
                                        float                      heightToNormalScaleX,
                                        float                      heightToNormalScaleY,
                                        float                      scaleX,
                                        float                      scaleY,
                                        const terraingen::Terrain& terrain,
                                        float                      heightScale,
                                        std::vector<uint16_t>&     normalMap)
{
  const float weights[5] = {1.0f, 2.0f, 4.0f, 2.0f, 1.0f};
  // Kernel normalizer: the row weights sum to 10 and the off-center column
  // weights to 6, so a linear ramp yields its exact per-sample slope.
  const float kKernelNormalizer = 60.0f;

  for(uint32_t i = 0; i < normalMapWidth; i++)
  {
    float heightX = float(i) * heightToNormalScaleX;
    float heightY = float(j) * heightToNormalScaleY;

    float dx = 0.0f;
    float dz = 0.0f;

    for(int32_t row = -2; row <= 2; row++)
    {
      float rowWeight = weights[row + 2];
      for(int32_t col = -2; col <= 2; col++)
      {
        if(col == 0)
          continue;
        float colWeight = weights[abs(col) + 2];
        float sign      = (col > 0) ? 1.0f : -1.0f;
        float h         = terrain.get(heightX + float(col), heightY + float(row)).height * heightScale;
        dx += sign * h * rowWeight * colWeight / float(abs(col));
      }
    }

    for(int32_t col = -2; col <= 2; col++)
    {
      float colWeight = weights[col + 2];
      for(int32_t row = -2; row <= 2; row++)
      {
        if(row == 0)
          continue;
        float rowWeight = weights[abs(row) + 2];
        float sign      = (row > 0) ? 1.0f : -1.0f;
        float h         = terrain.get(heightX + float(col), heightY + float(row)).height * heightScale;
        dz += sign * h * colWeight * rowWeight / float(abs(row));
      }
    }

    dx = dx / (kKernelNormalizer * scaleX);
    dz = dz / (kKernelNormalizer * scaleY);

    // tangentX = (1, dx, 0), tangentZ = (0, dz, 1) -> normal = (-dx, 1, -dz).
    glm::vec3 normal = glm::normalize(glm::vec3(-dx, 1.0f, -dz));

    uint32_t pixelIndex           = j * normalMapWidth + i;
    normalMap[pixelIndex * 2 + 0] = glm::packHalf1x16(normal.x);
    normalMap[pixelIndex * 2 + 1] = glm::packHalf1x16(normal.z);
  }
}

// -----------------------------------------------------------------------------
// Material-building helpers (used by initMaterials and its phase helpers).
// -----------------------------------------------------------------------------

// True if any one of the eight texture-set slots is non-empty.
static bool hasAnyTexture(const appconfig::TerrainMaterialTextureSet& set)
{
  return !set.baseColor.empty() || !set.normal.empty() || !set.metallicRoughness.empty() || !set.metallic.empty()
         || !set.roughness.empty() || !set.opacity.empty() || !set.displacement.empty() || !set.occlusion.empty();
}

// True if `stemLower` ends with `suffix` (suffix is expected to be lower-case).
static bool stemHasSuffix(const std::string& stemLower, const std::string& suffix)
{
  return stemLower.size() > suffix.size() && stemLower.compare(stemLower.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// True if `path` has one of the recognized texture-image extensions.
static bool isImageExtension(const std::filesystem::path& path)
{
  const std::string ext = scene::toLowerCopy(nvutils::utf8FromPath(path.extension()));
  return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".tga" || ext == ".bmp" || ext == ".exr"
         || ext == ".dds" || ext == ".ktx" || ext == ".ktx2";
}

// Murmur3-style mix of three 32-bit words into one; deterministically picks a
// per-cell material variant from world-space coordinates. This is not the
// xxHash variant the shaders use (nvpro/random.h) and does not have
// to match it: the GPU reads the chosen variant back from the material map.
static uint32_t murmurMix32(uint32_t a, uint32_t b, uint32_t c)
{
  uint32_t h = a + 0x9e3779b9u;
  h ^= b;
  h = (h << 13) | (h >> 19);
  h = h * 5u + 0xe6546b64u;
  h ^= c;
  h = (h << 13) | (h >> 19);
  h = h * 5u + 0xe6546b64u;
  h ^= h >> 16;
  h *= 0x85ebca6bu;
  h ^= h >> 13;
  h *= 0xc2b2ae35u;
  h ^= h >> 16;
  return h;
}

// Find the variant whose name (case-insensitive) matches `name`. Returns the
// result via `outIndex`; the bool tells the caller whether anything matched.
static bool findMaterialIndexByName(const std::vector<appconfig::TerrainMaterialVariant>& mats, const char* name, uint32_t& outIndex)
{
  const std::string needle = scene::toLowerCopy(name);
  for(uint32_t i = 0; i < mats.size(); ++i)
  {
    if(scene::toLowerCopy(mats[i].name) == needle)
    {
      outIndex = i;
      return true;
    }
  }
  return false;
}

// Resolve `path` against the configured material search paths. Returns an
// empty path if `path` is empty or no match was found on disk.
static std::filesystem::path resolveTexturePath(const std::string& path, const std::vector<std::filesystem::path>& searchPaths)
{
  if(path.empty())
    return {};
  return nvutils::findFile(path, searchPaths, false);
}

// Resolve `folder` against the configured material search paths. Falls back
// to the bare path if `folder` is absolute or already exists. Returns an
// empty path on miss.
static std::filesystem::path resolveFolderPath(const std::string& folder, const std::vector<std::filesystem::path>& searchPaths)
{
  if(folder.empty())
    return {};
  std::filesystem::path folderPath(folder);
  std::error_code       ec;
  if(std::filesystem::exists(folderPath, ec))
    return folderPath;
  for(const std::filesystem::path& base : searchPaths)
  {
    std::filesystem::path candidate = base / folderPath;
    if(std::filesystem::exists(candidate, ec))
      return candidate;
  }
  return {};
}

// Load `path` (resolved against the material search paths) as an 8-bit image
// with `channels` components into `out`; a 16-bit source is converted to 8 bits
// by stb_image. Logs and returns false on failure.
static bool loadImage8(const std::string&                        path,
                       const std::vector<std::filesystem::path>& searchPaths,
                       uint32_t                                  channels,
                       std::vector<uint8_t>&                     out,
                       int32_t&                                  w,
                       int32_t&                                  h)
{
  const std::filesystem::path filePath = resolveTexturePath(path, searchPaths);
  if(filePath.empty())
  {
    LOGW("Terrain texture not found: '%s'\n", path.c_str());
    return false;
  }
  terraingen::ImageData image;
  if(!terraingen::loadImage(filePath.string(), channels, /*allow16Bit=*/false, image))
  {
    LOGW("Failed to load terrain texture '%s': %s\n", path.c_str(), stbi_failure_reason());
    return false;
  }
  w   = int32_t(image.width);
  h   = int32_t(image.height);
  out = std::move(image.data8);
  return true;
}

// Thin wrappers around SceneDx12::loadTexture / loadDisplacementTextureNormalized
// that map an empty path to "no texture" (-1) without invoking the loader.
static int32_t loadTextureOrInvalid(Resources& res, SceneDx12& scene, const TerrainDx12::InitInfo& info, const std::string& path, bool srgb = false)
{
  if(path.empty())
    return -1;
  return scene.loadTexture(res, path.c_str(), /*useCompression=*/true, srgb, /*alphaWeightedColorMips=*/false, info.materialSearchPaths);
}

static int32_t loadDisplacementOrInvalid(Resources& res, SceneDx12& scene, const TerrainDx12::InitInfo& info, const std::string& path)
{
  if(path.empty())
    return -1;
  return scene.loadDisplacementTextureNormalized(res, path.c_str(), info.materialSearchPaths);
}

// Substance-painter naming convention: a texture role is encoded as a
// lowercase suffix on the file's stem (e.g. `oak_base_color.png` -> baseColor
// slot of the "oak" material). This table is the single source of truth used
// by the substance-style discovery pass (buildSubstanceTextureSet).
//
// Order matters: when two suffixes share a slot (e.g. _base_color and
// _basecolor both feed baseColor), the first match wins because the
// per-slot assignment is gated on `slot.empty()`.
struct SubstanceSuffixSlot
{
  const char* suffix;
  std::string appconfig::TerrainMaterialTextureSet::* slot;
};
static const SubstanceSuffixSlot kSubstanceSuffixSlots[] = {
    {"_base_color", &appconfig::TerrainMaterialTextureSet::baseColor},
    {"_basecolor", &appconfig::TerrainMaterialTextureSet::baseColor},
    {"_albedo", &appconfig::TerrainMaterialTextureSet::baseColor},
    {"_normal", &appconfig::TerrainMaterialTextureSet::normal},
    {"_height", &appconfig::TerrainMaterialTextureSet::displacement},
    {"_displacement", &appconfig::TerrainMaterialTextureSet::displacement},
    {"_metallic", &appconfig::TerrainMaterialTextureSet::metallic},
    {"_roughness", &appconfig::TerrainMaterialTextureSet::roughness},
    {"_ambient_occlusion", &appconfig::TerrainMaterialTextureSet::occlusion},
    {"_ambientocclusion", &appconfig::TerrainMaterialTextureSet::occlusion},
    {"_ao", &appconfig::TerrainMaterialTextureSet::occlusion},
    {"_opacity", &appconfig::TerrainMaterialTextureSet::opacity},
    {"_alpha", &appconfig::TerrainMaterialTextureSet::opacity},
};

// Discover a single substance-painter style material in `folder`: tries to
// find files of the form `<prefix>_<role>.<ext>` (e.g. `oak_base_color.png`)
// where `<prefix>` is shared across all role files. Returns true if at least
// one role slot got filled. Each `outSet` field is only assigned the first
// match (i.e. the first prefix wins; subsequent prefixes are ignored).
static bool buildSubstanceTextureSet(const std::filesystem::path& folder, appconfig::TerrainMaterialTextureSet& outSet)
{
  // error_code overloads: an unreadable folder or entry is skipped, not an exception.
  std::error_code ec;
  if(!std::filesystem::is_directory(folder, ec))
    return false;

  std::string prefix;
  for(std::filesystem::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec))
  {
    const std::filesystem::directory_entry& entry = *it;
    std::error_code                         entryError;
    if(!entry.is_regular_file(entryError) || !isImageExtension(entry.path()))
      continue;

    // Image paths stay native narrow strings; path::string() throws for a name
    // outside the ANSI code page.
    std::string stem;
    std::string pathString;
    try
    {
      stem       = entry.path().stem().string();
      pathString = entry.path().string();
    }
    catch(const std::system_error&)
    {
      LOGW("Skipping terrain texture with a name outside the ANSI code page: %s\n", nvutils::utf8FromPath(entry.path()).c_str());
      continue;
    }
    std::string stemLower = scene::toLowerCopy(stem);

    for(const SubstanceSuffixSlot& suffixSlot : kSubstanceSuffixSlots)
    {
      std::string& slot = outSet.*suffixSlot.slot;
      if(!slot.empty() || !stemHasSuffix(stemLower, suffixSlot.suffix))
        continue;
      // Lock onto the first prefix encountered; require all subsequent
      // matches to share that prefix so we don't accidentally pull in
      // textures from a co-located but unrelated material.
      std::string candidate = stemLower.substr(0, stemLower.size() - strlen(suffixSlot.suffix));
      if(prefix.empty())
        prefix = candidate;
      if(prefix != candidate)
        continue;
      slot = pathString;
    }
  }

  return hasAnyTexture(outSet);
}

// Pack the alpha channel of `baseColorPath` with the contents of `opacityPath`
// and upload as a single sRGB+alpha texture. Falls back to plain
// loadTextureOrInvalid on the base-color path on any size mismatch or load
// failure.
static int32_t loadPackedBaseColor(Resources&                   res,
                                   SceneDx12&                   scene,
                                   const TerrainDx12::InitInfo& info,
                                   const std::string&           baseColorPath,
                                   const std::string&           opacityPath)
{
  if(opacityPath.empty())
    return loadTextureOrInvalid(res, scene, info, baseColorPath, true);

  int32_t              w = 0, h = 0;
  std::vector<uint8_t> opacity;
  if(!loadImage8(opacityPath, info.materialSearchPaths, 1, opacity, w, h))
    return loadTextureOrInvalid(res, scene, info, baseColorPath, true);

  std::vector<uint8_t> baseColor;
  int32_t              bw = 0, bh = 0;
  if(!baseColorPath.empty() && !loadImage8(baseColorPath, info.materialSearchPaths, 4, baseColor, bw, bh))
    return loadTextureOrInvalid(res, scene, info, baseColorPath, true);

  if(baseColor.empty())
  {
    baseColor.resize(size_t(w) * size_t(h) * 4, 255);
    bw = w;
    bh = h;
  }

  if(bw != w || bh != h)
  {
    LOGW("Opacity texture size mismatch for '%s' (expected %dx%d, got %dx%d)\n", baseColorPath.c_str(), bw, bh, w, h);
    return loadTextureOrInvalid(res, scene, info, baseColorPath, true);
  }

  for(size_t i = 0; i < size_t(w) * size_t(h); ++i)
  {
    uint8_t alpha        = opacity[i];
    uint8_t baseA        = baseColor[i * 4 + 3];
    baseColor[i * 4 + 3] = uint8_t((uint32_t(baseA) * uint32_t(alpha)) / 255u);
  }

  std::string name = std::string("packed_basecolor_opacity:") + baseColorPath + "|" + opacityPath;
  return scene.loadTextureFromMemory(res, name, baseColor.data(), w, h, 4, /*useCompression=*/true, /*srgb=*/true);
}

// Pack a separate metallic and/or roughness map into the standard
// glTF metallic-roughness layout (G=roughness, B=metallic). If neither
// channel was supplied, falls back to loading the combined `combinedPath`.
static int32_t loadPackedMetallicRoughness(Resources&                   res,
                                           SceneDx12&                   scene,
                                           const TerrainDx12::InitInfo& info,
                                           const std::string&           combinedPath,
                                           const std::string&           metallicPath,
                                           const std::string&           roughnessPath)
{
  if(metallicPath.empty() && roughnessPath.empty())
    return loadTextureOrInvalid(res, scene, info, combinedPath);

  int32_t              w = 0, h = 0;
  std::vector<uint8_t> metallic;
  std::vector<uint8_t> roughness;

  if(!metallicPath.empty() && !loadImage8(metallicPath, info.materialSearchPaths, 1, metallic, w, h))
    return loadTextureOrInvalid(res, scene, info, combinedPath);

  int32_t rw = 0, rh = 0;
  if(!roughnessPath.empty() && !loadImage8(roughnessPath, info.materialSearchPaths, 1, roughness, rw, rh))
    return loadTextureOrInvalid(res, scene, info, combinedPath);

  if(!metallic.empty() && !roughness.empty() && (w != rw || h != rh))
  {
    LOGW("Metallic/Roughness size mismatch for '%s' and '%s'\n", metallicPath.c_str(), roughnessPath.c_str());
    return loadTextureOrInvalid(res, scene, info, combinedPath);
  }

  // At least one map loaded (an empty pair returned above, a failed load
  // returned too), so the missing one takes the other's size.
  if(metallic.empty())
  {
    w = rw;
    h = rh;
    metallic.assign(size_t(w * h), 0);
  }
  if(roughness.empty())
    roughness.assign(size_t(w * h), 255);

  std::vector<uint8_t> packed(size_t(w * h * 4), 255);
  for(size_t i = 0; i < size_t(w * h); ++i)
  {
    packed[i * 4 + 0] = 255;
    packed[i * 4 + 1] = roughness[i];
    packed[i * 4 + 2] = metallic[i];
    packed[i * 4 + 3] = 255;
  }

  std::string name = std::string("packed_metallic_roughness:") + metallicPath + "|" + roughnessPath;
  return scene.loadTextureFromMemory(res, name, packed.data(), w, h, 4, /*useCompression=*/true, /*srgb=*/false);
}

// Rock repeats this many times less often than the other terrain types; see the
// rationale in buildTerrainMaterial.
static constexpr float kTerrainRockUvScaleFactor = 1.0f / 3.0f;

// Build one terrain GltfShadeMaterial from a texture set. The per-type `switch` patches in what the texture set alone does not carry: the
// optional occlusion map for the ground families, and a dielectric bed for
// water, whose surface is procedural (applyTerrainWater).
static nvpro_shaders::GltfShadeMaterial buildTerrainMaterial(Resources&                                  res,
                                                             SceneDx12&                                  scene,
                                                             const TerrainDx12::InitInfo&                info,
                                                             terraingen::TerrainType                     type,
                                                             const appconfig::TerrainMaterialTextureSet& set,
                                                             const glm::mat2x3&                          uvTransform,
                                                             float terrainNormalBoost)
{
  nvpro_shaders::GltfShadeMaterial material = nvpro_shaders::defaultGltfMaterial();
  material.pbrBaseColorFactor               = {1.f, 1.f, 1.f, 1.0f};
  material.pbrMetallicFactor                = 0.0f;
  material.pbrRoughnessFactor               = 1.f;

  material.pbrBaseColorTexture.index = loadPackedBaseColor(res, scene, info, set.baseColor, set.opacity);
  material.normalTexture.index       = loadTextureOrInvalid(res, scene, info, set.normal);
  material.normalTextureScale        = terrainNormalBoost;
  material.pbrMetallicRoughnessTexture.index =
      loadPackedMetallicRoughness(res, scene, info, set.metallicRoughness, set.metallic, set.roughness);

  // In the full glTF material build rock tiles coarser than everything else so its
  // large-scale variation survives minification on tall cliff faces. The shipped
  // USE_SIMPLE_GLTF_MATERIAL build has no uvTransform, so neither scale applies there.
  // Displacement is not tiled with the surface textures (identity transform below).
  glm::mat2x3 surfaceUvTransform = uvTransform;
  if(type == terraingen::TerrainType::eRock)
  {
    surfaceUvTransform[0][0] *= kTerrainRockUvScaleFactor;
    surfaceUvTransform[1][1] *= kTerrainRockUvScaleFactor;
  }

#ifndef USE_SIMPLE_GLTF_MATERIAL
  // Every surface texture shares one tiling.  Occlusion picks the
  // same transform up in the switch below; displacement is deliberately left on
  // the identity transform because terrainSampleTriplanarDisplacementMultiScale
  // pre-scales worldPos itself.
  material.pbrBaseColorTexture.uvTransform         = surfaceUvTransform;
  material.normalTexture.uvTransform               = surfaceUvTransform;
  material.pbrMetallicRoughnessTexture.uvTransform = surfaceUvTransform;
#endif

  // glTF multiplies the texture's B channel by pbrMetallicFactor, so the 0.0
  // default above would discard any bound metallic map (rock ships a
  // non-trivial one). Open the gate only when a map is bound: with no texture
  // the factor *is* the metallic value, and most terrain folders ship no
  // metallic/roughness map at all, so an unconditional 1.0 would turn ground,
  // shore, snow and foliage into metal.
  if(material.pbrMetallicRoughnessTexture.index >= 0)
    material.pbrMetallicFactor = 1.0f;
  material.displacementTexture.index = loadDisplacementOrInvalid(res, scene, info, set.displacement);

  switch(type)
  {
    case terraingen::eWater:
      // Only ever seen as the bed under the procedural surface, or through a
      // stochastic pick at a shoreline: a plain dielectric, never a mirror.
      material.pbrMetallicFactor = 0.f;
      break;
    case terraingen::eShore:
    case terraingen::eHighVegetation:
    case terraingen::eMediumVegetation:
    case terraingen::eLowVegetation:
    case terraingen::eGroundWithoutVegetation:
    case terraingen::eRock:
    case terraingen::eRoad:
    case terraingen::eSnow:
#ifndef USE_SIMPLE_GLTF_MATERIAL
      // Occlusion is optional; if the configured material set does not provide
      // an occlusion map, the slot stays unbound (index < 0) and the shader
      // falls through to the default 1.0 contribution.
      material.occlusionTexture.index       = loadTextureOrInvalid(res, scene, info, set.occlusion);
      material.occlusionTexture.uvTransform = surfaceUvTransform;
#endif
      break;
    default:
      break;
  }

  return material;
}

// Resolve the variant list for one terrain type: variants supplied via
// JSON win, otherwise discover them on disk under `folder`, otherwise
// return a single "default" entry so addTypeMaterials still has something
// to push.
static std::vector<appconfig::TerrainMaterialVariant> resolveTypeVariants(const appconfig::TerrainMaterialType& type,
                                                                          const std::vector<std::filesystem::path>& searchPaths,
                                                                          const std::vector<appconfig::TerrainMaterialVariant>& defaultMaterials)
{
  if(!type.variants.empty())
    return type.variants;

  if(!type.folder.empty())
  {
    std::vector<appconfig::TerrainMaterialVariant> mats;
    const std::filesystem::path                    root = resolveFolderPath(type.folder, searchPaths);
    if(root.empty())
      return defaultMaterials;

    const std::array<std::string, 4> names = {"dry", "wet", "dirty", "damaged"};
    for(const std::string& name : names)
    {
      std::filesystem::path                sub = root / name;
      appconfig::TerrainMaterialTextureSet set{};
      if(buildSubstanceTextureSet(sub, set))
      {
        mats.push_back({name, std::move(set)});
      }
    }

    if(mats.empty())
    {
      appconfig::TerrainMaterialTextureSet set{};
      if(buildSubstanceTextureSet(root, set))
        mats.push_back({"default", std::move(set)});
    }

    if(!mats.empty())
      return mats;
  }
  return defaultMaterials;
}

// Lower 4 bits of a flat material ID = terrain type; upper bits = index of
// the variant within that type. Used by both the material-table builder and
// the per-cell ID resolver, so it lives here as a constant.
constexpr uint32_t kMaterialIdShift = 4u;
static_assert((1u << kMaterialIdShift) - 1u == terrain_shaderio::TERRAIN_MATERIAL_TYPE_MASK,
              "the type nibble of a flat material id must match the shader-side TERRAIN_MATERIAL_TYPE_MASK");
// Variants a type can address in the bits above the type nibble of the 8-bit
// flat id.
constexpr uint32_t kMaxVariantsPerType = 1u << kMaterialIdShift;
// A flat material id that does not exist (the type declares no variant of
// that name).
constexpr uint32_t kInvalidFlatId = 0xFFFFFFFFu;

// Boost factor multiplied into the glTF normal-texture scale of terrain materials.
constexpr float kTerrainNormalBoost = 2.0f;

}  // namespace

// =============================================================================
// initMaps
// =============================================================================

// Cross-phase scratch used by initMaps and its phase helpers.  The orchestrator
// constructs one on the stack; phase helpers fill / consume specific fields.
struct TerrainDx12::MapInitContext
{
  // Dimensions and parallel-batch fan-out.
  uint32_t heightMapWidth  = 0;
  uint32_t heightMapHeight = 0;
  uint32_t normalMapWidth  = 0;
  uint32_t normalMapHeight = 0;
  uint32_t numThreads      = 1;

  // World-space scale of one heightmap texel and the height-to-normal map
  // resampling factors (computed in buildBaseHeightAndMaterialMaps).
  float scaleX               = 0.f;
  float scaleY               = 0.f;
  float heightScale          = 0.f;
  float heightToNormalScaleX = 0.f;
  float heightToNormalScaleY = 0.f;

  std::vector<float>    heightMap;
  std::vector<uint8_t>  materialMap;
  std::vector<uint16_t> normalMap;  // packed fp16 X,Z
  bool                  normalMapLoaded = false;

  uint32_t              albedoMapWidth  = 1;
  uint32_t              albedoMapHeight = 1;
  bool                  albedoMapIs16   = false;
  std::vector<uint8_t>  albedoMap8;
  std::vector<uint16_t> albedoMap16;

  // Mip 0 RGBA8 view of the normal map, fed to gpuCompressBC5WithMipmaps in
  // compressAndUploadNormalMap.
  std::vector<std::vector<uint8_t>> normalRgbaMips;
};

// Builds the heightmap, material map, normal map, albedo map and water
// surface height image from m_terrain. Optional pre-baked albedo / normal
// textures are loaded from disk; without them the albedo falls back to a 1x1
// white texel and the normal map is derived from the heightmap gradient.
void TerrainDx12::initMaps(Resources& res, const InitInfo& info, SceneDx12& scene)
{
  MapInitContext ctx;
  ctx.heightMapWidth  = m_terrain->samples.sizeX;
  ctx.heightMapHeight = m_terrain->samples.sizeY;
  // At least 2x2: the height-to-normal resampling divides by (size - 1).
  ctx.normalMapWidth  = std::max(2u, uint32_t(float(ctx.heightMapWidth) * info.normalMapScale));
  ctx.normalMapHeight = std::max(2u, uint32_t(float(ctx.heightMapHeight) * info.normalMapScale));
  ctx.numThreads      = (std::thread::hardware_concurrency() + 1) / 2;
  ctx.heightMap.resize(size_t(ctx.heightMapWidth) * ctx.heightMapHeight);
  ctx.materialMap.resize(size_t(ctx.heightMapWidth) * ctx.heightMapHeight);
  ctx.normalMap.resize(size_t(ctx.normalMapWidth) * ctx.normalMapHeight * 2);
  ctx.albedoMap8.assign(4, 255);

  // -------- Step 1: Load the optional albedo map --------
  loadAlbedoMap(ctx);

  // -------- Step 2: First-pass full-resolution heightmap + material map --------
  buildBaseHeightAndMaterialMaps(ctx);

  // -------- Step 3: Normal map (load from disk if provided, else gradient estimate) --------
  buildNormalMap(ctx);

  // -------- Step 4: Pack normal-map mip0 + upload all fixed-size maps to GPU --------
  uploadFixedSizeMaps(res, ctx);

  // -------- Step 5: BC compression + upload for albedo + normal maps --------
  compressAndUploadAlbedoMap(res, scene, ctx);
  compressAndUploadNormalMap(res, scene, ctx);

  res.uploader->releaseCompletedAllocations();
}

// Step 1: decode the optional 8- or 16-bit albedo map referenced by the
// terrain MapSpec into ctx.albedoMap8 / ctx.albedoMap16. On any failure
// (missing file, decode error, larger than a texture can be) leaves the
// default 1x1 white in place.
void TerrainDx12::loadAlbedoMap(MapInitContext& ctx)
{
  if(!m_terrain->createInfo.useMapSpec || m_terrain->createInfo.mapSpec.albedoMap.empty())
    return;

  const std::filesystem::path albedoPath = m_terrain->createInfo.mapSpec.albedoMap;
  if(!std::filesystem::exists(albedoPath))
  {
    LOGW("Albedo map file does not exist: %s\n", albedoPath.string().c_str());
    return;
  }

  const std::string     albedoPathStr = albedoPath.string();
  terraingen::ImageData image;
  if(!terraingen::loadImage(albedoPathStr, 3, /*allow16Bit=*/true, image))
  {
    LOGW("Failed to load albedo map '%s': %s\n", albedoPathStr.c_str(), stbi_failure_reason());
    return;
  }
  if(image.width > D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION || image.height > D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION)
  {
    LOGW("Albedo map '%s' is %ux%u, larger than the %u texel texture limit; using a white albedo\n",
         albedoPathStr.c_str(), image.width, image.height, uint32_t(D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION));
    return;
  }

  ctx.albedoMapWidth  = image.width;
  ctx.albedoMapHeight = image.height;
  ctx.albedoMapIs16   = image.is16;

  // Expand the RGB source to RGBA (opaque alpha) for the BC compressor.
  const auto expandRgbToRgba = [&](const auto& src, auto& dst) {
    nvutils::parallel_batches(
        ctx.albedoMapWidth * ctx.albedoMapHeight,
        [&](uint64_t i) {
          dst[i * 4 + 0] = src[i * 3 + 0];
          dst[i * 4 + 1] = src[i * 3 + 1];
          dst[i * 4 + 2] = src[i * 3 + 2];
        },
        ctx.numThreads);
  };
  if(image.is16)
  {
    ctx.albedoMap16.resize(size_t(ctx.albedoMapWidth) * ctx.albedoMapHeight * 4, 65535);
    expandRgbToRgba(image.data16, ctx.albedoMap16);
  }
  else
  {
    ctx.albedoMap8.assign(size_t(ctx.albedoMapWidth) * ctx.albedoMapHeight * 4, 255);
    expandRgbToRgba(image.data8, ctx.albedoMap8);
  }
}

// Step 2: convert the host-side terrain samples into the runtime heightmap
// and 8-bit material map, and compute the (texel size, world size) scale
// constants that subsequent steps reuse.
void TerrainDx12::buildBaseHeightAndMaterialMaps(MapInitContext& ctx)
{
  ctx.scaleX               = float(double(m_terrain->size.x) / double(ctx.heightMapWidth));
  ctx.scaleY               = float(double(m_terrain->size.y) / double(ctx.heightMapHeight));
  ctx.heightScale          = m_terrain->maxHeight;
  ctx.heightToNormalScaleX = float(ctx.heightMapWidth - 1) / float(ctx.normalMapWidth - 1);
  ctx.heightToNormalScaleY = float(ctx.heightMapHeight - 1) / float(ctx.normalMapHeight - 1);

  const uint32_t hw = ctx.heightMapWidth;

  nvutils::parallel_batches(
      size_t(ctx.heightMapWidth) * ctx.heightMapHeight,
      [&](uint64_t i) {
        uint32_t                  x      = uint32_t(i) % hw;
        uint32_t                  y      = uint32_t(i) / hw;
        terraingen::TerrainSample sample = m_terrain->samples.get(x, y);
        ctx.heightMap[size_t(y) * hw + x]   = sample.height;
        ctx.materialMap[size_t(y) * hw + x] = sample.materialId;
      },
      ctx.numThreads);
}

// Water-surface height of the 1x1 fallback image uploaded when the terrain
// carries no baked water field (uploadFixedSizeMaps): a level far below any
// terrain, which every consumer reads as dry.
static constexpr float kWaterSurfaceDry = -1e9f;

// Step 3: produce ctx.normalMap (packed fp16 X,Z).  If the user supplied a
// pre-baked normal map, resample it to the configured resolution; otherwise
// derive it from the heightmap via computeGradientNormalMapRow.
void TerrainDx12::buildNormalMap(MapInitContext& ctx)
{
  if(m_terrain->createInfo.useMapSpec && !m_terrain->createInfo.mapSpec.normalMap.empty())
  {
    const std::filesystem::path normalPath = m_terrain->createInfo.mapSpec.normalMap;
    if(std::filesystem::exists(normalPath))
    {
      const std::string  normalPathStr = normalPath.string();
      const bool         isDX = (m_terrain->createInfo.mapSpec.normalSpace == terraingen::NormalMapSpace::eDirectX);
      uint32_t           srcW = 0, srcH = 0;
      std::vector<float> srcNormals;

      terraingen::ImageData image;
      if(terraingen::loadImage(normalPathStr, 3, /*allow16Bit=*/true, image))
      {
        srcW = image.width;
        srcH = image.height;
        srcNormals.resize(size_t(srcW) * srcH * 3);
        for(size_t i = 0; i < srcNormals.size(); ++i)
          srcNormals[i] = image.channelAsFloat(i);
      }

      if(!srcNormals.empty())
      {
        auto readSrcPixel = [&](int32_t x, int32_t y) -> glm::vec3 {
          size_t idx = (size_t(y) * srcW + x) * 3;
          return {srcNormals[idx], srcNormals[idx + 1], srcNormals[idx + 2]};
        };

        auto sampleSrcNormal = [&](float u, float v) -> glm::vec3 {
          u          = std::clamp(u, 0.0f, float(srcW - 1));
          v          = std::clamp(v, 0.0f, float(srcH - 1));
          int32_t x0 = int32_t(u), y0 = int32_t(v);
          int32_t x1 = std::min(x0 + 1, int32_t(srcW - 1));
          int32_t y1 = std::min(y0 + 1, int32_t(srcH - 1));
          float   fx = u - float(x0), fy = v - float(y0);
          return glm::mix(glm::mix(readSrcPixel(x0, y0), readSrcPixel(x1, y0), fx),
                          glm::mix(readSrcPixel(x0, y1), readSrcPixel(x1, y1), fx), fy);
        };

        const float srcScaleX = float(srcW - 1) / float(std::max(1u, ctx.normalMapWidth - 1));
        const float srcScaleY = float(srcH - 1) / float(std::max(1u, ctx.normalMapHeight - 1));

        terraingen::forEachRowParallel(ctx.normalMapHeight, ctx.numThreads, [&](uint32_t j) {
          for(uint32_t i = 0; i < ctx.normalMapWidth; ++i)
          {
            glm::vec3 rgb = sampleSrcNormal(float(i) * srcScaleX, float(j) * srcScaleY);

            // Tangent-space terrain normal map: R -> world X, G -> world Z, B -> world Y (up).
            // DirectX convention flips the green channel (V tangent direction).
            float nx = rgb.x * 2.0f - 1.0f;
            float nz = rgb.y * 2.0f - 1.0f;
            float ny = rgb.z * 2.0f - 1.0f;

            if(isDX)
              nz = -nz;

            glm::vec3 normal = glm::normalize(glm::vec3(nx, ny, nz));

            uint32_t pixelIndex               = j * ctx.normalMapWidth + i;
            ctx.normalMap[pixelIndex * 2 + 0] = glm::packHalf1x16(normal.x);
            ctx.normalMap[pixelIndex * 2 + 1] = glm::packHalf1x16(normal.z);
          }
        });

        ctx.normalMapLoaded = true;
      }
      else
      {
        LOGW("Failed to load normal map '%s', falling back to gradient estimation\n", normalPathStr.c_str());
      }
    }
    else
    {
      LOGW("Normal map file does not exist: %s, falling back to gradient estimation\n", normalPath.string().c_str());
    }
  }

  if(!ctx.normalMapLoaded)
  {
    terraingen::forEachRowParallel(ctx.normalMapHeight, ctx.numThreads, [&](uint32_t j) {
      computeGradientNormalMapRow(j, ctx.normalMapWidth, ctx.heightToNormalScaleX, ctx.heightToNormalScaleY, ctx.scaleX,
                                  ctx.scaleY, *m_terrain, ctx.heightScale, ctx.normalMap);
    });
  }
}

// Step 4: pack normal-map mip0 into RGBA8 (BC5-friendly), allocate the
// height / material / water-surface images (a 1x1 dry texel without a baked
// water field) on the device, and stage
// the upload.  Mips for the normal map are generated GPU-side later, in
// compressAndUploadNormalMap.
void TerrainDx12::uploadFixedSizeMaps(Resources& res, MapInitContext& ctx)
{
  // Convert fp16 XZ normal components to RGBA8 with [-1,1] -> [0,1] remapping
  // for BC5 compression. The other mips are generated GPU-side by the
  // downsample kernel (SceneDx12::gpuCompressBC5WithMipmaps).
  ctx.normalRgbaMips.assign(1, std::vector<uint8_t>{});
  const size_t pixelCount = size_t(ctx.normalMapWidth) * ctx.normalMapHeight;
  ctx.normalRgbaMips[0].resize(pixelCount * 4);
  for(size_t i = 0; i < pixelCount; ++i)
  {
    float nx                         = glm::unpackHalf1x16(ctx.normalMap[i * 2 + 0]);
    float nz                         = glm::unpackHalf1x16(ctx.normalMap[i * 2 + 1]);
    ctx.normalRgbaMips[0][i * 4 + 0] = uint8_t(std::clamp(nx * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f + 0.5f);
    ctx.normalRgbaMips[0][i * 4 + 1] = uint8_t(std::clamp(nz * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f + 0.5f);
    ctx.normalRgbaMips[0][i * 4 + 2] = 0;
    ctx.normalRgbaMips[0][i * 4 + 3] = 255;
  }

  D3D12_RESOURCE_DESC1 imageDesc = DEFAULT_D3D12_RESOURCE_DESC1;
  imageDesc.Width                = ctx.heightMapWidth;
  imageDesc.Height               = ctx.heightMapHeight;
  imageDesc.Format               = DXGI_FORMAT_R32_FLOAT;

  NVDX12_CHECK(res.allocator->createImage(m_heightMap, imageDesc));
  dx12::setDebugName(m_heightMap.image.Get(), "Terrain height map");
  NVDX12_CHECK(res.uploader->appendImage(m_heightMap, res.memoryTracker.getVectorSize(ctx.heightMap),
                                         ctx.heightMap.data(), D3D12_BARRIER_LAYOUT_SHADER_RESOURCE));

  res.memoryTracker.addResource("Terrain maps", {MemoryTracker::eDeviceImage, res.memoryTracker.getVectorSize(ctx.heightMap)});

  // Register the heightmap in the resource heap.  Slot index is stable
  // for the lifetime of TerrainDx12 and is published through
  // getHeightMapSlot(); consumers (lights_update, scattered_objects,
  // fog, froxels, RT, terrain) sample it through that SRV. Only the upload
  // writes the image, so it stays in SHADER_RESOURCE.
  if(res.resourceHeap != nullptr)
  {
    m_heightMapSlot = res.resourceHeap->acquireSlots();
    if(m_heightMapSlot != dx12::kInvalidSlot)
    {
      NVDX12_CHECK(res.resourceHeap->writeSampledImageDescriptor(m_heightMapSlot, m_heightMap));
    }
  }

  imageDesc.Format = DXGI_FORMAT_R8_UINT;

  NVDX12_CHECK(res.allocator->createImage(m_materialMap, imageDesc));
  dx12::setDebugName(m_materialMap.image.Get(), "Terrain material map");
  NVDX12_CHECK(res.uploader->appendImage(m_materialMap, res.memoryTracker.getVectorSize(ctx.materialMap),
                                         ctx.materialMap.data(), D3D12_BARRIER_LAYOUT_SHADER_RESOURCE));
  res.memoryTracker.addResource("Terrain maps", {MemoryTracker::eDeviceImage, res.memoryTracker.getVectorSize(ctx.materialMap)});

  // Heap entry for the material map.  Layout stays SHADER_RESOURCE for the
  // lifetime of the image (only the CPU upload writes to it; no GPU baker
  // rewrites it), so the heap descriptor is correct from the moment it lands.
  if(res.resourceHeap != nullptr)
  {
    m_materialMapSlot = res.resourceHeap->acquireSlots();
    if(m_materialMapSlot != dx12::kInvalidSlot)
    {
      NVDX12_CHECK(res.resourceHeap->writeSampledImageDescriptor(m_materialMapSlot, m_materialMap));
    }
  }

  // Water reference height, baked with the terrain and carried in its cache --
  // see bakeTerrainWaterField.  Falls back to a 1x1 texel reading as dry when
  // the bake produced nothing, so consumers need no null check.
  const std::vector<float>& waterSurface    = m_terrain->water.surface;
  const bool                hasWaterSurface = m_terrain->water.valid();
  const float               dryWater        = kWaterSurfaceDry;
  imageDesc.Width                           = hasWaterSurface ? uint32_t(m_terrain->water.width) : 1u;
  imageDesc.Height                          = hasWaterSurface ? uint32_t(m_terrain->water.height) : 1u;
  imageDesc.Format                          = DXGI_FORMAT_R32_FLOAT;
  NVDX12_CHECK(res.allocator->createImage(m_waterSurfaceHeight, imageDesc));
  dx12::setDebugName(m_waterSurfaceHeight.image.Get(), "Terrain water surface");
  NVDX12_CHECK(res.uploader->appendImage(
      m_waterSurfaceHeight, hasWaterSurface ? waterSurface.size() * sizeof(float) : sizeof(float),
      hasWaterSurface ? static_cast<const void*>(waterSurface.data()) : static_cast<const void*>(&dryWater),
      D3D12_BARRIER_LAYOUT_SHADER_RESOURCE));
  if(hasWaterSurface)
  {
    res.memoryTracker.addResource("Terrain maps", {MemoryTracker::eDeviceImage, res.memoryTracker.getVectorSize(waterSurface)});
  }

  // Heap entry for the water-surface height texture.  Same SHADER_RESOURCE
  // layout as the material map.
  if(res.resourceHeap != nullptr)
  {
    m_waterSurfaceSlot = res.resourceHeap->acquireSlots();
    if(m_waterSurfaceSlot != dx12::kInvalidSlot)
    {
      NVDX12_CHECK(res.resourceHeap->writeSampledImageDescriptor(m_waterSurfaceSlot, m_waterSurfaceHeight));
    }
  }

  res.finishUploads();
}

// Step 5a: BC-compress and upload the (optional) albedo map. A 16-bit source
// is reduced to its high byte; its values are gamma-encoded like an 8-bit one,
// so both upload as sRGB.
void TerrainDx12::compressAndUploadAlbedoMap(Resources& res, SceneDx12& scene, MapInitContext& ctx)
{
  const uint8_t*       albedoPtr = ctx.albedoMap8.data();
  std::vector<uint8_t> albedoConverted;
  if(ctx.albedoMapIs16)
  {
    albedoConverted.resize(size_t(ctx.albedoMapWidth) * ctx.albedoMapHeight * 4);
    for(size_t i = 0; i < albedoConverted.size(); ++i)
      albedoConverted[i] = uint8_t(ctx.albedoMap16[i] >> 8);
    albedoPtr = albedoConverted.data();
  }
  const uint32_t originalComp = 3;  // RGB source: BC1 on the GPU path
  m_albedoMap = scene.gpuCompressBC1or3WithMipmaps(res, albedoPtr, ctx.albedoMapWidth, ctx.albedoMapHeight, originalComp, true);
  dx12::setDebugName(m_albedoMap.image.Get(), "Terrain albedo map");

  // The CPU fallback produces a single-mip BC3 image, so the memory estimate
  // follows the image that was actually created.
  const bool isBc1 = m_albedoMap.format == DXGI_FORMAT_BC1_UNORM_SRGB || m_albedoMap.format == DXGI_FORMAT_BC1_UNORM;
  const uint32_t bytesPerBlock = isBc1 ? 8u : 16u;

  const uint32_t mipLevels       = std::max(1u, m_albedoMap.mipLevels);
  size_t   compressedBytes = 0;
  for(uint32_t mip = 0; mip < mipLevels; mip++)
  {
    uint32_t blocksX = (std::max(1u, ctx.albedoMapWidth >> mip) + 3) / 4;
    uint32_t blocksY = (std::max(1u, ctx.albedoMapHeight >> mip) + 3) / 4;
    compressedBytes += size_t(blocksX) * blocksY * bytesPerBlock;
  }
  res.memoryTracker.addResource("Terrain maps", {MemoryTracker::eDeviceImage, compressedBytes});

  // Heap entry exposing the BC-compressed albedo map's full mip pyramid
  // (the forest shading also reads its last mip as the average albedo).
  if(res.resourceHeap != nullptr)
  {
    m_albedoMapSlot = res.resourceHeap->acquireSlots();
    if(m_albedoMapSlot != dx12::kInvalidSlot)
    {
      NVDX12_CHECK(res.resourceHeap->writeSampledImageDescriptor(m_albedoMapSlot, m_albedoMap));
    }
  }
}

// Step 5b: BC5-compress and upload the normal map mip chain.
void TerrainDx12::compressAndUploadNormalMap(Resources& res, SceneDx12& scene, MapInitContext& ctx)
{
  m_normalMap = scene.gpuCompressBC5WithMipmaps(res, ctx.normalMapWidth, ctx.normalMapHeight, ctx.normalRgbaMips);
  dx12::setDebugName(m_normalMap.image.Get(), "Terrain normal map");

  if(!m_normalMap)
    return;  // GPU BC5 compression unavailable, already logged

  const uint32_t mipLevels       = std::max(1u, m_normalMap.mipLevels);
  size_t         compressedBytes = 0;
  for(uint32_t mip = 0; mip < mipLevels; mip++)
  {
    uint32_t blocksX = (std::max(1u, ctx.normalMapWidth >> mip) + 3) / 4;
    uint32_t blocksY = (std::max(1u, ctx.normalMapHeight >> mip) + 3) / 4;
    compressedBytes += size_t(blocksX) * blocksY * 16;  // BC5: 16 bytes per 4x4 block
  }
  res.memoryTracker.addResource("Terrain maps", {MemoryTracker::eDeviceImage, compressedBytes});

  // Heap entry for the BC5 normal map's mip pyramid.
  if(res.resourceHeap != nullptr)
  {
    m_normalMapSlot = res.resourceHeap->acquireSlots();
    if(m_normalMapSlot != dx12::kInvalidSlot)
    {
      NVDX12_CHECK(res.resourceHeap->writeSampledImageDescriptor(m_normalMapSlot, m_normalMap));
    }
  }
}

// =============================================================================
// initMaterials
// =============================================================================

// Cross-phase scratch used by initMaterials and its phase helpers.
struct TerrainDx12::MaterialInitContext
{
  // Per-terrain-type bookkeeping so the per-cell resolver can map (terrainType,
  // attributes) -> flat 8-bit material ID.
  struct TypeInfo
  {
    uint32_t materialCount = 0;
    uint32_t defaultId     = 0;
    uint32_t wetId         = kInvalidFlatId;
    uint32_t damagedId     = kInvalidFlatId;
    uint32_t dirtyId       = kInvalidFlatId;
    uint32_t strataId      = kInvalidFlatId;
  };
  std::array<TypeInfo, terraingen::eTerrainTypeCount> typeInfos = {};

  // We allocate the full 8-bit ID range up-front (256 entries) and only fill
  // the slots that correspond to a (type, variant) pair that actually exists.
  std::vector<terrain_shaderio::TerrainMaterialEntry> materialEntries;

  // UV transform applied to the surface textures of terrain materials
  // (base color, normal, metallic-roughness, occlusion).  Set once by
  // initMaterials.  NOT applied to displacement, which runs its own
  // world-space multi-scale sampling (TERRAIN_DISP_MS_SCALE*).
  glm::mat2x3 uvTransform{};

  // Default 1-element variant list returned when no variants and no folder
  // were supplied for a type.
  std::vector<appconfig::TerrainMaterialVariant> defaultMaterials;

  // The configured texture set (or the all-empty default if none provided).
  // Stored by pointer because it lives on the caller stack.
  const appconfig::TerrainMaterialTextures* terrainTextures = nullptr;
};

void TerrainDx12::initMaterials(Resources& res, const InitInfo& info, SceneDx12& scene)
{
  const appconfig::TerrainMaterialTextures defaultTextures{};

  MaterialInitContext ctx;
  ctx.terrainTextures = info.materialTextures ? info.materialTextures : &defaultTextures;
  // Tiling of the terrain surface textures in the full glTF material build: uv =
  // XZ * scale, so 0.3 repeats the map every 1/0.3 = 3.33 m, on every surface map
  // (base color / normal / metallic-roughness / occlusion) so they stay in
  // register. The shipped USE_SIMPLE_GLTF_MATERIAL build has no uvTransform: the
  // maps repeat every 1 m (see TERRAIN_MATERIAL_UV_SCALE).
  const float kTerrainMaterialUvScale = terrain_shaderio::TERRAIN_MATERIAL_UV_SCALE;

  ctx.uvTransform       = glm::mat2x3(1);
  ctx.uvTransform[0][0] = kTerrainMaterialUvScale;
  ctx.uvTransform[1][1] = kTerrainMaterialUvScale;
  ctx.defaultMaterials  = {appconfig::TerrainMaterialVariant{"default", {}}};
  ctx.materialEntries.resize(256, terrain_shaderio::TerrainMaterialEntry{0, 0});

  m_materialBaseIndex = uint32_t(scene.materials.size());

  // -------- Step 1: Register one materials block per terrain type --------
  registerAllTerrainTypeMaterials(res, info, scene, ctx);

  // -------- Step 2: Build & upload the GPU material-layout buffer --------
  finalizeAndUploadMaterialLayout(res, scene, ctx);

  // -------- Step 3: Resolve per-cell material IDs in m_terrain->samples --------
  resolvePerCellMaterialIds(ctx);
}

// Walk the nine terraingen terrain types in dependency order, registering
// each one via addTypeMaterials.  Order matters for material indices: the
// first call's materials get the lowest indices in scene.materials.
void TerrainDx12::registerAllTerrainTypeMaterials(Resources& res, const InitInfo& info, SceneDx12& scene, MaterialInitContext& ctx)
{
  const appconfig::TerrainMaterialTextures& terrainTextures = *ctx.terrainTextures;
  addTypeMaterials(res, info, scene, ctx, terraingen::eWater, terrainTextures.water);
  addTypeMaterials(res, info, scene, ctx, terraingen::eShore, terrainTextures.shore);
  addTypeMaterials(res, info, scene, ctx, terraingen::eHighVegetation, terrainTextures.highVegetation);
  addTypeMaterials(res, info, scene, ctx, terraingen::eMediumVegetation, terrainTextures.mediumVegetation);
  addTypeMaterials(res, info, scene, ctx, terraingen::eLowVegetation, terrainTextures.lowVegetation);
  addTypeMaterials(res, info, scene, ctx, terraingen::eGroundWithoutVegetation, terrainTextures.ground);
  addTypeMaterials(res, info, scene, ctx, terraingen::eRock, terrainTextures.rock);
  addTypeMaterials(res, info, scene, ctx, terraingen::eRoad, terrainTextures.road);
  addTypeMaterials(res, info, scene, ctx, terraingen::eSnow, terrainTextures.snow);
}

// Register all materials for one terrain type.  Each variant of the type
// produces:
//   - one entry in scene.materials / scene.materialMetadata
//   - one slot in ctx.materialEntries indexed by the flat 8-bit material ID
void TerrainDx12::addTypeMaterials(Resources&                            res,
                                   const InitInfo&                       info,
                                   SceneDx12&                            scene,
                                   MaterialInitContext&                  ctx,
                                   terraingen::TerrainType               type,
                                   const appconfig::TerrainMaterialType& typeConfig)
{
  std::vector<appconfig::TerrainMaterialVariant> materials =
      resolveTypeVariants(typeConfig, info.materialSearchPaths, ctx.defaultMaterials);
  uint32_t materialCount = std::min(static_cast<uint32_t>(materials.size()), kMaxVariantsPerType);
  if(materials.size() > kMaxVariantsPerType)
  {
    LOGW("Terrain type '%s' has %zu material variants; only the first %u are used\n",
         app_common::kTerrainTypeNames[type].jsonName, materials.size(), kMaxVariantsPerType);
  }

  ctx.typeInfos[type].materialCount = materialCount;
  ctx.typeInfos[type].defaultId     = uint32_t(type);  // flat ID for index-0 material of this type

  // Flat id of the variant called `name`, or kInvalidFlatId when the type has
  // none of that name among its registered variants.
  auto lookupNamedMaterial = [&](const char* name) -> uint32_t {
    uint32_t idx = 0;
    if(!findMaterialIndexByName(materials, name, idx) || idx >= materialCount)
      return kInvalidFlatId;
    return static_cast<uint32_t>((idx << kMaterialIdShift) | uint32_t(type));
  };

  ctx.typeInfos[type].wetId     = lookupNamedMaterial("wet");
  ctx.typeInfos[type].damagedId = lookupNamedMaterial("damaged");
  ctx.typeInfos[type].dirtyId   = lookupNamedMaterial("dirty");
  ctx.typeInfos[type].strataId  = lookupNamedMaterial("strata");

  // Publish the variant layout for consumers outside this translation unit
  // (ScatteredObjectsDx12).  The *Id values are flat material ids, so the variant
  // index the material map carries is the high nibble.
  auto variantOf = [](uint32_t flatId) {
    return (flatId == kInvalidFlatId) ? TerrainDx12::kInvalidVariant : (flatId >> kMaterialIdShift);
  };
  TerrainVariantIndices& vi = m_variantIndices[type];
  vi.variantCount           = materialCount;
  vi.defaultIndex           = ctx.typeInfos[type].defaultId >> kMaterialIdShift;
  vi.wetIndex               = variantOf(ctx.typeInfos[type].wetId);
  vi.damagedIndex           = variantOf(ctx.typeInfos[type].damagedId);
  vi.dirtyIndex             = variantOf(ctx.typeInfos[type].dirtyId);

  for(uint32_t mi = 0; mi < materialCount; ++mi)
  {
    const appconfig::TerrainMaterialVariant& mat = materials[mi];

    nvpro_shaders::GltfShadeMaterial material =
        buildTerrainMaterial(res, scene, info, type, mat.textures, ctx.uvTransform, kTerrainNormalBoost);
    uint32_t materialIndex = static_cast<uint32_t>(scene.materials.size());
    scene.materials.push_back(material);
    scene.materialMetadata.push_back(scene_shaderio::MATERIAL_FLAG_NONE);

    uint8_t flatId = static_cast<uint8_t>((mi << kMaterialIdShift) | uint32_t(type));

    terrain_shaderio::TerrainMaterialEntry entry{};
    entry.materialIndex         = materialIndex;
    entry.terrainType           = static_cast<uint32_t>(type);
    ctx.materialEntries[flatId] = entry;
  }
}

// Pack the layout header that the shader reads from `s.terrainMaterialLayout` and
// push it (along with the material entry array) to SceneDx12.
void TerrainDx12::finalizeAndUploadMaterialLayout(Resources& res, SceneDx12& scene, MaterialInitContext& ctx)
{
  // Steep faces of any type shade as rock with the texel's variant index
  // (terrainHitMaterialId, raytrace_forest_utils.h): rock slots past rock's own
  // variants read as its default rather than as an empty entry.
  const uint32_t rockDefaultId = ctx.typeInfos[terraingen::eRock].defaultId;
  if(rockDefaultId < ctx.materialEntries.size() && ctx.materialEntries[rockDefaultId].terrainType == terraingen::eRock)
  {
    for(size_t slot = terraingen::eRock; slot < ctx.materialEntries.size(); slot += kMaxVariantsPerType)
    {
      if(ctx.materialEntries[slot].terrainType != terraingen::eRock)
        ctx.materialEntries[slot] = ctx.materialEntries[rockDefaultId];
    }
  }

  terrain_shaderio::TerrainMaterialLayout layoutHeader{};
  layoutHeader.materialEntries = 0;
  layoutHeader.materialCount   = static_cast<uint32_t>(ctx.materialEntries.size());
  for(uint32_t i = 0; i < terraingen::eTerrainTypeCount; ++i)
  {
    layoutHeader.defaultMaterialIds[i] = ctx.typeInfos[i].defaultId;
    layoutHeader.strataMaterialIds[i]  = ctx.typeInfos[i].strataId;
  }

  scene.setTerrainMaterialLayout(res, layoutHeader, ctx.materialEntries);
}

// Final phase: write the resolved 8-bit flat material ID directly back into
// each TerrainSample.  initMaps later just reads sample.materialId without
// needing any extra storage.  We use a deterministic spatial hash to pick the
// per-cell variant within each type, then patch in wet/damaged/dirty IDs from
// the per-sample attribute bits.
void TerrainDx12::resolvePerCellMaterialIds(const MaterialInitContext& ctx)
{
  const float cellSizeX    = m_terrain->size.x / float(m_terrain->samples.sizeX);
  const float cellSizeY    = m_terrain->size.y / float(m_terrain->samples.sizeY);
  const float halfTerrainX = m_terrain->size.x * 0.5f;
  const float halfTerrainY = m_terrain->size.y * 0.5f;

  for(uint32_t y = 0; y < m_terrain->samples.sizeY; ++y)
  {
    for(uint32_t x = 0; x < m_terrain->samples.sizeX; ++x)
    {
      terraingen::TerrainSample            sample = m_terrain->samples.get(x, y);
      uint8_t                              type   = static_cast<uint8_t>(sample.terrainType);
      const MaterialInitContext::TypeInfo& ti     = ctx.typeInfos[type];

      uint8_t flatId = static_cast<uint8_t>(type);
      if(ti.materialCount > 1)
      {
        float    worldX = (float(x) + 0.5f) * cellSizeX - halfTerrainX;
        float    worldZ = (float(y) + 0.5f) * cellSizeY - halfTerrainY;
        uint32_t ux, uz;  // reinterpret float bits via memcpy (no strict-aliasing UB)
        std::memcpy(&ux, &worldX, sizeof(ux));
        std::memcpy(&uz, &worldZ, sizeof(uz));
        uint32_t seed = murmurMix32(ux, uz, type * 1664525u + 1013904223u);
        // The "strata" variant is a distinct rock the bedding field places at
        // shading time, so it must not also appear as random per-cell blotches.
        // Draw from the remaining variants and skip over its index.
        const uint32_t strataMi = (ti.strataId != kInvalidFlatId) ? (ti.strataId >> kMaterialIdShift) : TerrainDx12::kInvalidVariant;
        const uint32_t pickable = (strataMi < ti.materialCount) ? (ti.materialCount - 1) : ti.materialCount;
        uint32_t       mi       = (pickable > 0) ? (seed % pickable) : 0;
        if(mi >= strataMi)
          ++mi;
        flatId = static_cast<uint8_t>((mi << kMaterialIdShift) | type);
      }

      if((sample.attributes & terraingen::TERRAIN_ATTR_DIRTY) != 0 && ti.dirtyId != kInvalidFlatId)
        flatId = static_cast<uint8_t>(ti.dirtyId);
      if((sample.attributes & terraingen::TERRAIN_ATTR_DAMAGED) != 0 && ti.damagedId != kInvalidFlatId)
        flatId = static_cast<uint8_t>(ti.damagedId);
      if((sample.attributes & terraingen::TERRAIN_ATTR_WET) != 0 && ti.wetId != kInvalidFlatId)
        flatId = static_cast<uint8_t>(ti.wetId);

      sample.materialId = flatId;
      m_terrain->samples.set(x, y, sample);
    }
  }
}
