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

// =========================================================================
// forest_generator.hpp -- CPU-side forest module public API (namespace forestgen).
//
// Declares the host-side data model the renderer consumes (Plant, PlantInstance,
// Material, Group, Forest, ForestCreateInfo) plus createForest / destroyForest,
// asset/layout cache I/O, and the plant_lod baker API at the bottom. Plant
// geometry / LOD types are owned by plant_lod/plant_lod_types.hpp; the aliases
// at the top re-export them into forestgen::. Consumed by ForestDx12
// (GPU side), the scene loader and the asset baker. Bump FOREST_*_CACHE_VERSION
// on any serialized layout change; stale caches mismatch silently otherwise.
// =========================================================================

#include <filesystem>
#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <cereal/archives/binary.hpp>
#include <cereal/types/vector.hpp>
#include <cereal/types/string.hpp>
#include <cereal/types/array.hpp>
#include <vector>
#include <string>
#include "nvpro/dh_scn_desc.h"
#include "shaders/forest/plant_instance_scale.h"
#include "terrain_generator.hpp"
#include "scene.hpp"
#include "plant_lod/plant_lod_types.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
namespace forestgen {

// Bump on any change to the serialized Forest layout or to the baked content it
// carries (geometry, normals, OMM bake inputs, material fields, path encoding),
// and on any change to the GPU OMM bake output or the `_omm_data_` record layout
// (forest_dx12_accel.cpp, libs/ommlod shaders): stale caches load silently. The
// `_bake_inputs_`, `_omm_data_` and `_stamp_data_` names derive from this name.
#define FOREST_ASSET_CACHE_VERSION 53

// Bump on any change to the scattering / layout algorithm, to the PlantInstance
// or GroupRecord encoding, or to a terrain input that placement is culled
// against (e.g. the standing-water field): a stale layout otherwise puts plants
// where the current rules would not.
#define FOREST_LAYOUT_CACHE_VERSION 10

// ---- plant_lod re-exports ------------------------------------------------
//
// The baker-owned types (geometry, bone skeletons, OMM descriptors, per-LOD
// metadata, and the associated enums / size macros) live in namespace plant_lod
// (see plant_lod/plant_lod_types.hpp).  The aliases below expose them as
// forestgen:: types to the rest of the forest module.
using PlantElementType             = plant_lod::PlantElementType;
using GeometryKind                 = plant_lod::GeometryKind;
using PlantElementGeometry         = plant_lod::PlantElementGeometry;
using PlantOpacityMicroMapMaterial = plant_lod::PlantOpacityMicroMapMaterial;
using PlantOpacityMicroMap         = plant_lod::PlantOpacityMicroMap;
using PlantOpacityMicroMapGeometry = plant_lod::PlantOpacityMicroMapGeometry;
using Bone                         = plant_lod::Bone;
using Skeleton                     = plant_lod::Skeleton;
using PlantElement                 = plant_lod::PlantElement;
using PlantLod                     = plant_lod::PlantLod;

// Re-expose unscoped enumerators (eBranch / eLeafTwig / ..., eGeometryHero /
// eGeometryTemporary / ...) at forestgen scope.
using enum plant_lod::PlantElementType;
using enum plant_lod::GeometryKind;


enum PlantType
{
  eGroundCover,
  eSmall,
  eMedium,
  eLarge,
  ePlantTypeCount
};

const char* toString(PlantType plantType);


struct Plant
{
  glm::mat4                        transform = {};
  PlantType                        type      = eLarge;
  std::array<PlantLod, PLANT_LODS> lods;

  Skeleton skeletons[PLANT_LODS];

  glm::vec3 aabbMin = {};
  glm::vec3 aabbMax = {};

  float animationEndDistance = {};
  float stampStartDistance   = {};

  template <class Archive>
  void serialize(Archive& ar)
  {
    ar(transform, type, lods, skeletons, aabbMin, aabbMax, animationEndDistance, stampStartDistance);
  }
};

/** Memory estimate for the optimal LOD solution from createInstancesLods. */
struct CreateInstancesLodsMemoryEstimate
{
  size_t lodAssetBytes = 0;  ///< LOD geometry (CBLAS/BLAS, triangles, vertices); excludes CLAS when using clusters
  size_t lodClasBytes  = 0;  ///< CLAS memory when using clusters; 0 otherwise
  size_t ommBytes      = 0;  ///< OMM arrays and micromap data
  size_t instanceBytes = 0;  ///< Instance descriptors / element data
};

// ---- Compact per-plant layout record (8 B) -------------------------------
//
// Mirrors the runtime GPU encoding (forest_shaderio::Plant): the world XZ
// position is stored as a 16-bit fraction inside the owning group's AABB,
// the world Y is reconstructed from the terrain heightmap, and the yaw +
// uniform scale are derived from wangHash(plantIndex) -- identical formulas
// to the GPU's getPlantTransform() / getPlantScaleFactor() in
// shaders/forest/forest_shaderio.h, so no per-plant rotation/scale is stored.
//
// `groupId == kUngroupedPlantGroup` flags a plant that has no parent group.
//
// 8 B per plant.
struct PlantInstance
{
  uint16_t groupId          = 0xFFFFu;  // index into Forest::groups; 0xFFFFu = ungrouped
  uint16_t uniquePlantIndex = 0u;       // index into Forest::uniquePlants
  uint16_t localCoordX      = 0u;       // 16-bit fraction along group AABB X
  uint16_t localCoordZ      = 0u;       // 16-bit fraction along group AABB Z

  // The asset cache stores Forest::plants through cereal, but it is saved
  // before the scatter, so that vector is always empty there. The layout cache
  // writes the records as one flat POD block (see forest_generator_cache.cpp).
  template <class Archive>
  void serialize(Archive& ar)
  {
    ar(groupId, uniquePlantIndex, localCoordX, localCoordZ);
  }
};
static_assert(sizeof(PlantInstance) == 8, "PlantInstance must stay 8 bytes on disk");

constexpr uint16_t kUngroupedPlantGroup = 0xFFFFu;
inline bool        isUngrouped(const PlantInstance& p)
{
  return p.groupId == kUngroupedPlantGroup;
}

// 16-bit fraction <-> [0,1] helpers used by the compact layout encoding.
// Quantize uses round-to-nearest and clamps to the valid range.
inline uint16_t quantizeLocalCoord(float fraction01)
{
  if(!(fraction01 > 0.f))
    return 0u;
  if(fraction01 >= 1.f)
    return 0xFFFFu;
  return static_cast<uint16_t>(fraction01 * 65535.f + 0.5f);
}
inline float dequantizeLocalCoord(uint16_t quantized)
{
  return float(quantized) / 65535.f;
}

enum MaterialType
{
  eMaterialGeneral,
  eMaterialBark,
  eMaterialLeaf,
  eMaterialNeedle,
  eMaterialTypeCount
};

struct Material
{
  nvpro_shaders::GltfShadeMaterial material                = nvpro_shaders::defaultGltfMaterial();
  MaterialType                     type                    = eMaterialGeneral;
  float                            averageTextureUvDensity = 0.f;

  template <class Archive>
  void serialize(Archive& ar)
  {
    ar(material, type, averageTextureUvDensity);
  }
};

struct ForestCreateInfo
{
  // maxHeight is the scene height bound the renderer falls back to when no
  // terrain is attached (copied to Forest::maxHeight); the terrain's own
  // maxHeight wins otherwise.
  glm::vec2                  overrideTerrainSize                  = {};
  float                      maxHeight                            = 0.f;
  glm::uvec2                 plantGroupsPerAxis                   = {};
  uint32_t                   terrainLodTextureResolution          = 0;
  uint32_t                   randomSeed                           = 0;
  uint32_t                   positionBitReductionBakedGroups      = 16;
  float                      maxPlantsPerHectare[ePlantTypeCount] = {};
  const terraingen::Terrain* terrain                              = nullptr;
  std::vector<std::string>   plantFilenames;
  // Only the default eGroupMode_BakeAndStamp is supported. eGroupMode_None
  // leaves plants ungrouped, and the GPU decodes their position through
  // groups[0xFFFF], which does not exist.
  enum
  {
    eGroupMode_None = 0,
    eGroupMode_Stamp,
    eGroupMode_Bake,
    eGroupMode_BakeAndStamp,
  } groupMode = eGroupMode_BakeAndStamp;
  // Enable evaluation of OMM baking for merged geometries.
  bool enableMergedOmmBaking = false;
  // Enable clustering for LOD geometry sharing.
  bool useLodClusters = true;
  // If true, the forest generator loads a cache file if present, and saves one after generation
  bool enableCaching = true;
  // If true, the loader will instantiate meshes with the same name between assets belonging to the same folder
  bool shareMeshesBetweenAssets = true;
  // Asset LOD settings; the renderer sets them from the app config (AssetLodSettings).
  float lodOmmSubdivisionLevel                   = 4.f;
  float lodOmmScaleFactor                        = 5.f;
  float lodGeoErrorInPixels                      = 1.f;
  float lodAnimationErrorInPixels                = 4.5f;
  float lodAnimationSkipErrorInPixels            = 2.5f;
  float terrainStampingTexelErrorInPixels        = 4.f;
  float terrainStampingDisplacementErrorInPixels = 4.f;
  float terrainStampingTextureDensity            = 0.4f;
  float referenceViewportHeightInPixels          = 1080.f;
  float plantDensityFactor                       = 0.33f;
  // Part of the asset cache; the loader replaces the loaded copy with this run's
  // createInfo.  plantFilenames are cached in pack-relative form; see
  // scene::toPortableAssetPath.
  template <class Archive>
  void save(Archive& ar) const
  {
    const std::vector<std::string> portablePlantFilenames = scene::toPortableAssetPaths(plantFilenames);
    ar(overrideTerrainSize, maxHeight, terrainLodTextureResolution, randomSeed, portablePlantFilenames, groupMode,
       enableMergedOmmBaking, useLodClusters, enableCaching, shareMeshesBetweenAssets, lodOmmSubdivisionLevel,
       lodOmmScaleFactor, lodGeoErrorInPixels, lodAnimationErrorInPixels, lodAnimationSkipErrorInPixels,
       terrainStampingTexelErrorInPixels, terrainStampingDisplacementErrorInPixels, terrainStampingTextureDensity,
       referenceViewportHeightInPixels, plantDensityFactor);
  }
  template <class Archive>
  void load(Archive& ar)
  {
    ar(overrideTerrainSize, maxHeight, terrainLodTextureResolution, randomSeed, plantFilenames, groupMode,
       enableMergedOmmBaking, useLodClusters, enableCaching, shareMeshesBetweenAssets, lodOmmSubdivisionLevel,
       lodOmmScaleFactor, lodGeoErrorInPixels, lodAnimationErrorInPixels, lodAnimationSkipErrorInPixels,
       terrainStampingTexelErrorInPixels, terrainStampingDisplacementErrorInPixels, terrainStampingTextureDensity,
       referenceViewportHeightInPixels, plantDensityFactor);
    scene::resolvePortableAssetPaths(plantFilenames);
  }
};

// Placeholder Y half-extent of a group AABB before the plants' real Y range is
// known (initializeGroupAabbs), and of the ungrouped-plants group, which never
// gets one (ForestDx12::finalizeGroupsAndPlants).
constexpr float kUnboundedGroupHalfHeight = 10000.f;

struct Group
{
  uint32_t elementIndex = ~0u;
  // Transient: rebuilt at runtime (by the scatter or by loadForestLayoutCache)
  // and intentionally NOT serialized; the same data lives in PlantInstance::groupId.
  std::vector<uint32_t> plants;

  glm::vec3 aabbMin = {+FLT_MAX, +FLT_MAX, +FLT_MAX};
  glm::vec3 aabbMax = {-FLT_MAX, -FLT_MAX, -FLT_MAX};

  template <class Archive>
  void serialize(Archive& ar)
  {
    ar(elementIndex, aabbMin, aabbMax);
  }
};

// ---- Compact plant reconstruction helpers --------------------------------
//
// Host counterparts to the shader helpers in shaders/forest/forest_shaderio.h; the hashes and the
// 8-bit position decode match the GPU bit for bit. Plants are numbered in group order, as on the GPU.
//
// The wangHash body is inlined here rather than #included from
// "shaders/misc_utils.h": render_shaderio.h pulls that shader header in inside
// namespace render_shaderio, and its include guard then hides the definition
// from any TU that sees render_shaderio.h first, leaving ::wangHash unresolved.
inline uint32_t plantWangHash(uint32_t seed)
{
  seed = (seed ^ 61u) ^ (seed >> 16u);
  seed *= 9u;
  seed = seed ^ (seed >> 4u);
  seed *= 0x27d4eb2du;
  seed = seed ^ (seed >> 15u);
  return seed;
}
inline float getPlantHashYaw(uint32_t plantIndex)
{
  const uint32_t hash = plantWangHash(plantIndex);
  return float(hash & 0xFFFFu) / 65536.f * glm::two_pi<float>();
}
// Per-instance uniform scale; the host side of getPlantScaleFactor in
// shaders/forest/forest_shaderio.h.
static_assert(PLANT_INSTANCE_SCALE_MIN + PLANT_INSTANCE_SCALE_RANGE == PLANT_INSTANCE_SCALE_MAX);

// Feeds layout binning too: bump FOREST_LAYOUT_CACHE_VERSION when changing it.
inline float getPlantHashScale(uint32_t plantIndex)
{
  const uint32_t hash = plantWangHash(plantIndex);
  return PLANT_INSTANCE_SCALE_MIN + PLANT_INSTANCE_SCALE_RANGE * float((hash >> 8u) & 0xFFFFu) / 65536.f;
}
// Randomize small-plant transition distance by up to 0.75 octave in either
// direction. A separate hash avoids correlating the jitter with instance scale.
// Feeds layout binning: bump FOREST_LAYOUT_CACHE_VERSION when changing it.
inline float getPlantGroupTransitionJitter(uint32_t plantIndex)
{
  const uint32_t hash          = plantWangHash(plantIndex ^ 0xA511E9B3u);
  const float    uniform       = float(hash & 0x00FFFFFFu) / 16777216.f;
  const float    signedOctaves = (uniform * 2.f - 1.f) * 0.75f;
  return std::exp2(signedOctaves);
}
// The GPU keeps only the top byte of each 16-bit local coordinate (Plant::groupLocalCoordinates);
// host decodes of grouped plants go through these to match it.
inline uint8_t getPlantGpuLocalCoord(uint16_t localCoord)
{
  return uint8_t(localCoord >> 8);
}
inline float getPlantLocalFraction(uint16_t localCoord)
{
  return float(getPlantGpuLocalCoord(localCoord)) / 255.f;
}
// Same arithmetic as getWorldspacePlantPosition in forest_shaderio.h,
// min + (max - min) * t written out rather than mix / lerp, so both apps and
// their shaders place a plant at the same position.
inline glm::vec2 getPlantWorldPositionXZ(const PlantInstance& plant, const Group& group)
{
  const float fx = getPlantLocalFraction(plant.localCoordX);
  const float fz = getPlantLocalFraction(plant.localCoordZ);
  return glm::vec2(group.aabbMin.x + (group.aabbMax.x - group.aabbMin.x) * fx,
                   group.aabbMin.z + (group.aabbMax.z - group.aabbMin.z) * fz);
}

// Encode a world-space XZ position into the compact PlantInstance, against the
// owning group's AABB. Matches the GPU shader's interpretation (16-bit on disk,
// the GPU keeps an 8-bit copy; see finalizeGroupsAndPlants in forest_dx12_init.cpp).
inline void setPlantLocalCoordsXZ(PlantInstance& plant, const glm::vec2& worldXZ, const Group& group)
{
  const float aabbSizeX = group.aabbMax.x - group.aabbMin.x;
  const float aabbSizeZ = group.aabbMax.z - group.aabbMin.z;
  plant.localCoordX     = quantizeLocalCoord(aabbSizeX > 0.f ? (worldXZ.x - group.aabbMin.x) / aabbSizeX : 0.f);
  plant.localCoordZ     = quantizeLocalCoord(aabbSizeZ > 0.f ? (worldXZ.y - group.aabbMin.z) / aabbSizeZ : 0.f);
}

// Ground-anchor rule shared by the scatter (computeTerrainYForPlant), the host
// transform reconstruction (reconstructPlantTransform) and the GPU height
// offset (ForestDx12::fillUniquePlantsState): a plant stands on the terrain at its
// local origin, sunk by kPlantGroundSinkFraction of its height so the roots are
// embedded.  The stamp cache is keyed on the resulting Y, so every call site must
// evaluate this exact expression; the GPU offset is the terrainHeight = 0,
// scaleFactor = 1 evaluation and the shader multiplies by the instance scale.
constexpr float kPlantGroundSinkFraction = 0.02f;

inline float getPlantGroundAnchorY(const Plant& uniquePlant, float scaleFactor, float terrainHeight)
{
  const float scaledTreeHeight = (uniquePlant.aabbMax.z - uniquePlant.aabbMin.z) * scaleFactor;
  return terrainHeight - scaledTreeHeight * kPlantGroundSinkFraction;
}

struct Forest;  // forward decl for the Forest-aware helpers below

// Forest-aware variants: also handle the (rare) ungrouped case by encoding /
// decoding XZ against the scene-level Forest::size AABB. Used wherever the
// plant.groupId may be the kUngroupedPlantGroup sentinel.
glm::vec2 getPlantWorldPositionXZ(const PlantInstance& plant, const Forest& forest);
void      setPlantLocalCoordsXZ(PlantInstance& plant, const glm::vec2& worldXZ, const Forest& forest);

// Full per-instance world transform reconstruction.
// Mirrors getPlantTransform() in shaders/forest/forest_shaderio.h: yaw and uniform
// scale from wangHash(plantIndex), world XZ from the group AABB, world Y from
// terrain + the ground-anchor offset (see getPlantGroundAnchorY and computeTerrainYForPlant).
// The terrain-slope alignment the GPU applies to ground cover
// (UNIQUE_PLANT_FLAG_ALIGN_TO_TERRAIN) is not reproduced.
// Implemented in forest_generator.cpp because it pulls terrain helpers from there.
// The span-based overload is the one the LOD baker (plant_lod_omm_proxy.cpp)
// calls; the Forest& overload is a thin wrapper for app-side callers.
glm::mat4 reconstructPlantTransform(const PlantInstance&       plant,
                                    uint32_t                   plantIndex,
                                    std::span<const Group>     groups,
                                    glm::vec2                  sceneSize,
                                    const Plant&               uniquePlant,
                                    const terraingen::Terrain* terrain);
glm::mat4 reconstructPlantTransform(const PlantInstance& plant, uint32_t plantIndex, const Forest& forest, const terraingen::Terrain* terrain);

struct Forest
{
  std::vector<Material>    materials;
  std::vector<std::string> materialTextures;

  glm::vec2                                 size      = {};
  float                                     maxHeight = {};
  std::vector<PlantOpacityMicroMapGeometry> micromapGeometries;
  std::vector<PlantOpacityMicroMapMaterial> micromapMaterials;
  std::vector<PlantOpacityMicroMap>         micromap;
  std::vector<PlantElementGeometry>         geometries;
  std::vector<PlantElement>                 elements;
  std::vector<PlantInstance>                plants;
  std::vector<Plant>                        uniquePlants;
  std::vector<Group>                        groups;

  uint32_t estimatedMaxInstanceCount = 0;

  uint32_t groupSizeLayerCount = {};

  ForestCreateInfo createInfo = {};

  // False when a plant file could not be read (e.g. locked by another tool):
  // the cache keys cannot tell this forest from a complete one, so none of its
  // caches (asset, layout, OMM data, stamp) is written.  Not serialized.
  bool cacheable = true;

  // The asset cache is saved before the scatter: plants, groups, size and
  // groupSizeLayerCount are always empty or zero there and recomputed on load,
  // and createInfo is replaced by this run's.  materialTextures are cached in
  // pack-relative form; see scene::toPortableAssetPath.
  template <class Archive>
  void save(Archive& ar) const
  {
    const std::vector<std::string> portableMaterialTextures = scene::toPortableAssetPaths(materialTextures);
    ar(materials, portableMaterialTextures, size, maxHeight, micromapGeometries, micromapMaterials, micromap,
       geometries, elements, plants, uniquePlants, groups, groupSizeLayerCount, createInfo);
  }
  template <class Archive>
  void load(Archive& ar)
  {
    ar(materials, materialTextures, size, maxHeight, micromapGeometries, micromapMaterials, micromap, geometries,
       elements, plants, uniquePlants, groups, groupSizeLayerCount, createInfo);
    scene::resolvePortableAssetPaths(materialTextures);
  }
};

bool  canGrow(forestgen::PlantType plant, terraingen::TerrainType terrain);
float maxStandingWaterDepth(forestgen::PlantType plant);

// Returns false when generation failed (the forest is then empty); an empty
// forest the configuration asks for (no terrain cell accepts a plant type) is
// a success.
bool createForest(const ForestCreateInfo& info, Forest* forest);
void destroyForest(Forest* forest);

// ---- OMM bake inputs (asset-cache side-car) ------------------------------
//
// Most of the asset cache is input to the runtime opacity-micromap bake
// and nothing else: the per-source-triangle group / material arrays on every
// PlantOpacityMicroMapGeometry, and the vertex + index data of every
// eGeometryTemporary geometry.  A run that finds the `_omm_data_` cache never
// executes that bake (see ForestDx12::runOpacityMicromapBaking), so it never
// reads any of it.
//
// These fields therefore live in their own file next to the asset cache, in the
// same style as the `_omm_data_` / `_stamp_data_` side-cars, and are only
// loaded when the OMM data cache is missing.  Detaching moves the vectors
// out (no copy) and leaves the owning structures in place so every index into
// Forest::geometries / micromapGeometries stays valid.
struct ForestBakeInputs
{
  struct MicromapGeometryInputs
  {
    std::vector<uint32_t>  sourceGeometryIndices;
    std::vector<glm::mat4> sourceGeometryTransforms;
    std::vector<uint32_t>  perSourceTriangleMaterialIndex;
    std::vector<uint32_t>  groups;
    std::vector<uint32_t>  perGeometryGroupOffset;

    template <class Archive>
    void serialize(Archive& ar)
    {
      ar(sourceGeometryIndices, sourceGeometryTransforms, perSourceTriangleMaterialIndex, groups, perGeometryGroupOffset);
    }
  };

  struct TemporaryGeometryInputs
  {
    uint32_t                       geometryIndex = ~0u;
    std::vector<plant_lod::Vertex> vertices;
    std::vector<glm::uvec3>        triangles;
    std::vector<uint32_t>          ommIndices;
    std::vector<uint32_t>          perTriangleMaterialId;

    template <class Archive>
    void serialize(Archive& ar)
    {
      ar(geometryIndex, vertices, triangles, ommIndices, perTriangleMaterialId);
    }
  };

  // Parallel to Forest::micromapGeometries.
  std::vector<MicromapGeometryInputs> micromapGeometries;
  // Only the eGeometryTemporary entries of Forest::geometries, each tagged with
  // its index so attach can put it back in the right slot.
  std::vector<TemporaryGeometryInputs> temporaryGeometries;

  template <class Archive>
  void serialize(Archive& ar)
  {
    ar(micromapGeometries, temporaryGeometries);
  }
};

ForestBakeInputs detachForestBakeInputs(Forest* forest);
// Returns false, attaching nothing, when the inputs do not match the forest.
bool attachForestBakeInputs(Forest* forest, ForestBakeInputs&& inputs);

void saveForestAssetCache(Forest* forest);
bool loadForestAssetCache(const ForestCreateInfo& info, Forest* forest);

// Number of {size_t byteCount, payload} records in the `_omm_data_` cache, one
// per buffer of ForestDx12::getOmmBuffers() (sparse blocks, sparse data, OMM data).
constexpr size_t kForestOmmDataCacheRecordCount = 3;

// True when the `_omm_data_` cache exists, i.e. the runtime OMM bake will be
// skipped and the bake-input side-car is not needed.
bool        hasForestOmmDataCache(const ForestCreateInfo& info);
bool        loadForestAssetBakeInputs(const ForestCreateInfo& info, Forest* forest);
std::string getForestAssetBakeInputsFileName(const ForestCreateInfo& info);
// The `_omm_data_` side-car ForestDx12::readOmmData / writeOmmData read and write.
std::string getForestOmmDataCacheFileName(const ForestCreateInfo& info);

std::string getForestAssetCacheFileName(const ForestCreateInfo& info);
std::string getLodSettingsHashString(const ForestCreateInfo& info);
void        setForestAssetCachePath(const std::filesystem::path& path);

void        saveForestLayoutCache(const Forest* forest);
bool        loadForestLayoutCache(const ForestCreateInfo& info, Forest* forest);
std::string getForestLayoutCacheFileName(const ForestCreateInfo& info);

// Triangle and instance counts if all plants were at LOD0 (UI purposes only)
struct ForestVirtualCounts
{
  uint64_t triangles = 0;
  uint64_t instances = 0;
};
ForestVirtualCounts computeForestVirtualCounts(const Forest* forest);

}  // namespace forestgen

// ---- plant_lod public API (implemented in src/forest/plant_lod/) ----------
//
// The LOD baker lives in its own namespace (plant_lod) to keep the boundary
// with the app (namespace forestgen) explicit; ideally the baker has no idea
// what a forestgen::Forest is.  Each entry point uses the Input/Output adapter
// pattern: callers build an Input view (non-owning spans into Forest's arrays),
// get back an Output by value, and apply the produced geometry/element back to
// Forest themselves.
//
//   - createGroupOmmGeometry      : pure (Input -> Output).
//   - computeBoneAnimationParams  : pure (returns per-plant bone amplitudes).
//   - bakePlantLods               : NOT pure --- mutates Forest in place via
//                                   BakePlantLodsInput::targetForest, because it
//                                   produces far too much new geometry/element/OMM
//                                   data to return by value.  Treat targetForest
//                                   as a sink.
//
// bakePlantLods takes a BakerConfig (plant_lod_types.hpp) carrying the
// shader-side constants the baker needs (animation tuning, default wind
// influence, OMM struct sizes); the app fills it in loadOrBuildForestAssets.
namespace plant_lod {

// Input view for createGroupOmmGeometry.  All spans are non-owning and must
// remain valid for the duration of the call.
struct GroupOmmBakeInput
{
  // Indices into `plants` that belong to the group being baked (= Group::plants).
  std::span<const uint32_t> groupPlantIndices;
  // Forest-wide instance / element / geometry arrays (read-only).
  std::span<const forestgen::PlantInstance> plants;
  std::span<const forestgen::Plant>         uniquePlants;
  std::span<const forestgen::Group>         groups;
  std::span<const PlantElement>             elements;
  std::span<const PlantElementGeometry>     geometries;
  // Terrain, to re-derive per-plant world Y when reconstructing the per-instance
  // transform inside the baker.
  const terraingen::Terrain* terrain = nullptr;
  // Config: lower bits to zero out from baked-group vertex positions.
  uint32_t positionBitReductionBakedGroups = 0u;
};

// Output from createGroupOmmGeometry.  Returned by value; the caller is
// responsible for appending newGeometry / newElement into its own storage and
// wiring the group's element index.
struct GroupOmmBakeOutput
{
  // False if the group produced no geometry (empty or degenerate plants).
  bool produced = false;
  // Valid iff produced: the merged proxy geometry to append.
  PlantElementGeometry newGeometry;
  // Valid iff produced: the composite element referencing newGeometry. The
  // caller sets geometryIndex[0] to the index it appends newGeometry at.
  PlantElement newElement;
};

// ---- computeBoneAnimationParams: pure adapter ---------------------------
//
// Reads the list of unique plants (LOD-0 skeletons) and produces per-bone
// sway / lean amplitudes.  The caller applies the output back onto
// plant.skeletons[0].bones.
struct ComputeBoneAnimationParamsInput
{
  // Non-owning view of the unique plants; only plant.type and
  // plant.skeletons[0] are read.
  std::span<const forestgen::Plant> plants;
  // Per-plant-type animation tuning, indexed by integer plant type id
  // (= forestgen::PlantType).
  std::span<const AnimationProperties> animationPropertiesByPlantType;
};

struct ComputeBoneAnimationParamsOutput
{
  // Outer index: plant (matches input.plants order).
  // Inner index: bone index in plant.skeletons[0].bones.
  std::vector<std::vector<BoneAmplitudes>> perPlantBoneAmplitudes;
};

// ---- bakePlantLods -------------------------------------------------------
struct BakePlantLodsInput
{
  BakerConfig config;
  // Written in place (see the API overview above); the one place the baker depends on forestgen::Forest.
  forestgen::Forest* targetForest = nullptr;
};

struct BakePlantLodsOutput
{
  // Aggregated memory estimate across all plant families, summed from
  // per-family CreateInstancesLodsMemoryEstimate; the caller logs it.
  forestgen::CreateInstancesLodsMemoryEstimate memoryEstimate = {};
};

ComputeBoneAnimationParamsOutput computeBoneAnimationParams(const ComputeBoneAnimationParamsInput& in);
BakePlantLodsOutput              bakePlantLods(const BakePlantLodsInput& in);
GroupOmmBakeOutput               createGroupOmmGeometry(const GroupOmmBakeInput& in);

}  // namespace plant_lod
