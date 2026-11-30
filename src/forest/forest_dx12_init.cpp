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

// ForestDx12::init -- the one-shot setup that turns a host-side
// forestgen::Forest plus the user-provided InitInfo into all of the
// GPU-resident state ForestDx12 needs to run.  It walks the forest
// hierarchy (groups, plants, plant nodes, geometries, skeletons),
// uploads everything through Resources::uploader, allocates BLAS / cluster BLAS / OMM
// data, builds acceleration structures (forest_dx12_accel.cpp +
// forest_dx12_clusters.cpp do the heavy lifting), and lays out the
// runtime working buffers (m_groups, m_plants, m_plantStates, etc.)
// that ForestDx12::writeInstances later drives every frame.
//
// The init body is a thin orchestrator that calls the named phase helpers
// in order; they are declared as private member methods on `ForestDx12` in
// forest_dx12.hpp.  Cross-phase scratch (intermediate vectors, compaction
// query, baseMaterialIndex, ...) lives on the file-local
// `ForestDx12::ForestInitContext` struct defined below; member-state writes
// go through the regular `ForestDx12::m_*` fields.
//
// TU-local helpers:
//   * ForestMaterialTextureLoader : routes material texture slots through
//                                   SceneDx12::loadTexture.
//   * transformAABB               : 8-corner AABB transform; derives per-plant
//                                   world-space bounds.
//   * packAverageTextureUvDensity,
//     materialToPackedMetadata    : forestgen::Material type plus UV density ->
//                                   packed scene material metadata.
//   * processGroupChunkRange      : per-thread work loop of computeGroupAabbs.
//   * computeBoneObjectPositions,
//     computeBoneShaftEnds        : object-space bone ends (BoneData::objectStart /
//                                   objectEnd).
//
// Cross-TU helpers: convertGeometryAOStoSOA (forest_dx12.cpp),
// buildGeometryTriangleClusters / buildGeometryClusterBlas
// (forest_dx12_clusters.cpp), and the ForestDx12 BLAS / OMM member helpers
// (forest_dx12_accel.cpp).

#include <algorithm>
#include <cmath>
#include <thread>

#include <glm/glm.hpp>
#include <glm/gtc/packing.hpp>

#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"

#include "forest_lod_config.h"
#include "forest_dx12.hpp"
#include "accel_compaction.hpp"
#include "loading_screen.hpp"  // cold-cache notice on the splash
#include "terrain/stamp_utils.h"
#include "worker_threads.hpp"

#ifdef DXFOREST_ENABLE_BLAS_SIZE_REGRESSION_LOG
#include <Eigen/Dense>
#endif

// Routes a glTF texture-info slot through SceneDx12::loadTexture and rewrites
// the slot's index to the SceneDx12-side texture handle.  Bound once per
// material-upload pass.
struct ForestMaterialTextureLoader
{
  SceneDx12&                      scene;
  Resources&                      res;
  const std::vector<std::string>& materialTextures;

  void load(nvpro_shaders::GltfTextureInfo& slot, bool srgb = false, bool alphaWeightedColorMips = false) const
  {
    if(slot.index >= 0)
      slot.index = scene.loadTexture(res, materialTextures[slot.index].c_str(), /*useCompression=*/true, srgb, alphaWeightedColorMips,
                                     SceneDx12::kDefaultTextureSearchPaths, SceneDx12::kMaxAssetTextureSize);
  }
};

static void transformAABB(const glm::vec3& aabbMin, const glm::vec3& aabbMax, const glm::mat4& transform, glm::vec3& outMin, glm::vec3& outMax)
{
  glm::vec3 newMin(std::numeric_limits<float>::max());
  glm::vec3 newMax(std::numeric_limits<float>::lowest());

  // Generate all 8 corners of the AABB
  glm::vec3 corners[8] = {glm::vec3(aabbMin.x, aabbMin.y, aabbMin.z), glm::vec3(aabbMax.x, aabbMin.y, aabbMin.z),
                          glm::vec3(aabbMin.x, aabbMax.y, aabbMin.z), glm::vec3(aabbMax.x, aabbMax.y, aabbMin.z),
                          glm::vec3(aabbMin.x, aabbMin.y, aabbMax.z), glm::vec3(aabbMax.x, aabbMin.y, aabbMax.z),
                          glm::vec3(aabbMin.x, aabbMax.y, aabbMax.z), glm::vec3(aabbMax.x, aabbMax.y, aabbMax.z)};

  // Transform each corner and compute new AABB bounds
  for(int32_t i = 0; i < 8; i++)
  {
    glm::vec4 transformedCorner = transform * glm::vec4(corners[i], 1.0f);
    glm::vec3 p                 = glm::vec3(transformedCorner);

    newMin = glm::min(newMin, p);
    newMax = glm::max(newMax, p);
  }

  outMin = newMin;
  outMax = newMax;
}


static uint32_t packAverageTextureUvDensity(float averageTextureUvDensity)
{
  if(!std::isfinite(averageTextureUvDensity) || averageTextureUvDensity <= 0.f)
    return 0u;

  constexpr float kMaxFiniteHalf = 65504.f;
  return uint32_t(glm::packHalf1x16(std::min(averageTextureUvDensity, kMaxFiniteHalf)));
}

static uint32_t materialToPackedMetadata(const forestgen::Material& material)
{
  uint32_t flags = scene_shaderio::MATERIAL_FLAG_NONE;
  switch(material.type)
  {
    case forestgen::eMaterialBark:
      flags |= scene_shaderio::MATERIAL_FLAG_BARK;
      break;
    case forestgen::eMaterialLeaf:
      flags |= scene_shaderio::MATERIAL_FLAG_LEAF;
      break;
    case forestgen::eMaterialNeedle:
      flags |= scene_shaderio::MATERIAL_FLAG_NEEDLE;
      break;
    default:
      break;
  }

  return (flags & scene_shaderio::MATERIAL_FLAGS_MASK)
         | (packAverageTextureUvDensity(material.averageTextureUvDensity) << scene_shaderio::MATERIAL_TEXTURE_UV_DENSITY_SHIFT);
}

// ForestDx12::ForestInitContext owns every cross-phase scratch value used by
// init() but not retained on ForestDx12 itself. It holds host data plus the
// compaction query (destroyed by finalizeBlasCompaction or on failure); the
// orchestrator constructs one on the stack and lets it die when init returns.
// Each helper documents which fields it reads / writes.
struct ForestDx12::ForestInitContext
{
  // Set in initEarlySetupAndMaterialUpload(); read by every later phase that
  // needs to translate a forestgen material index into a SceneDx12 one.
  uint32_t baseMaterialIndex   = 0;
  uint32_t mergedMaterialIndex = 0;

  // Set in uploadGeometriesAndCreateReferenceBlases(); used by
  // finalizeBlasCompaction() which both consumes the query and destroys
  // its buffers. elementAccel (BLAS GPU virtual addresses) is filled in
  // finalizeBlasCompaction() from the (reserved) capacity prepared in
  // uploadGeometriesAndCreateReferenceBlases().
  CompactionQuery                        compactionQuery;
  std::vector<D3D12_GPU_VIRTUAL_ADDRESS> elementAccel;
  std::vector<uint32_t>                  bakedGeometryIndices;
  std::vector<uint32_t>                  referenceGeometryIndices;

  // Set in runOpacityMicromapBaking(): false when the OMM cache was hit so
  // the pass-1 sampling step + cache write must be skipped.
  bool bakeOpacityMap = true;

  // Plant / group / element intermediate vectors built up across phases 8-12
  // and finally pushed to GPU in uploadRuntimeBuffers().
  std::vector<forest_shaderio::UniquePlant> uniquePlants;
  std::vector<forest_shaderio::Plant>       plants;
  std::vector<uint32_t>                     plantStates;
  std::vector<forest_shaderio::PlantNode>   nodes;

  // Sum of LOD-0 instance counts across all plants. The final init() return
  // value is min(this, info.maxInstanceBudget). Computed in fillPlantsState().
  uint32_t totalInstanceCount = 0;
};

namespace {

// Inner work loop of computeGroupAabbs(): processes group chunks
// [chunkBegin, chunkEnd) with `groupStep` groups per chunk. Reads the host
// forest, writes per-group fields on `groups[i]`, accumulates the per-thread
// max BLAS size into localMaxBlasSize.
static void processGroupChunkRange(size_t                                           chunkBegin,
                                   size_t                                           chunkEnd,
                                   size_t                                           groupStep,
                                   float                                            heightMapStartDistance,
                                   const forestgen::Forest&                         forest,
                                   const terraingen::Terrain*                       terrain,
                                   const std::vector<CompactableAccel>&             elementAccelerationStructures,
                                   const std::vector<forest_shaderio::UniquePlant>& uniquePlants,
                                   const std::vector<forest_shaderio::Plant>&       plants,
                                   std::vector<forest_shaderio::Group>&             groups,
                                   uint64_t&                                        localMaxBlasSize)
{
  for(size_t c = chunkBegin; c < chunkEnd; c++)
  {
    size_t j = c * groupStep;

    glm::vec3 groupAabbMin = {+FLT_MAX, +FLT_MAX, +FLT_MAX};
    glm::vec3 groupAabbMax = {-FLT_MAX, -FLT_MAX, -FLT_MAX};

    float endDistance = heightMapStartDistance;

    for(size_t i = j; i < j + groupStep; i++)
    {
      const auto& group = forest.groups[i];

      groups[i].aabbMin.x = group.aabbMin.x;
      groups[i].aabbMin.z = group.aabbMin.z;

      groups[i].aabbMax.x = group.aabbMax.x;
      groups[i].aabbMax.z = group.aabbMax.z;

      groups[i].firstPlant = 0;
      groups[i].numPlants  = 0;
      groups[i].flags      = 0;

      if(!group.plants.empty())
      {
        if(group.elementIndex != ~0u)
        {
          const uint32_t geometryIndex = forest.elements[group.elementIndex].geometryIndex[0];
          const uint64_t groupBlasSize = elementAccelerationStructures[geometryIndex].current().buffer.bufferSize;
          localMaxBlasSize             = std::max(localMaxBlasSize, groupBlasSize);
        }

        groups[i].nodeIndex     = group.elementIndex;
        groups[i].startDistance = 0.f;

        for(uint32_t ti : group.plants)
        {
          const uint32_t uniquePlantIndex = forest_shaderio::getPlantUniqueIndex(plants[ti]);

          glm::vec3 uniquePlantAabbMin = forest.uniquePlants[uniquePlantIndex].aabbMin;
          glm::vec3 uniquePlantAabbMax = forest.uniquePlants[uniquePlantIndex].aabbMax;

          // Per-instance world transform reconstructed from the compact
          // PlantInstance; yaw / scale come from wangHash(plantIndex), matching
          // the GPU renderer.
          const glm::mat4 instanceTransform = forestgen::reconstructPlantTransform(forest.plants[ti], ti, forest, terrain);
          glm::mat4 transform = instanceTransform * forest.uniquePlants[uniquePlantIndex].transform;

          // World-space AABB of this instance
          glm::vec3 plantAabbMin;
          glm::vec3 plantAabbMax;
          transformAABB(uniquePlantAabbMin, uniquePlantAabbMax, transform, plantAabbMin, plantAabbMax);

          groupAabbMin = glm::min(groupAabbMin, plantAabbMin);
          groupAabbMax = glm::max(groupAabbMax, plantAabbMax);

          float scale = glm::length(plantAabbMax - plantAabbMin);

          // The group starts where the plant's lowest LOD ends.
          float lodEndDistance = uniquePlants[uniquePlantIndex].lods[forest_shaderio::RENDER_PLANT_LOD_COUNT - 1].endDistance;
          float       stampStartDistance = forest.uniquePlants[uniquePlantIndex].stampStartDistance * scale;
          const float transitionJitter   = forest.uniquePlants[uniquePlantIndex].type < forestgen::eMedium ?
                                               forestgen::getPlantGroupTransitionJitter(ti) :
                                               1.f;

          groups[i].startDistance = std::max(groups[i].startDistance, lodEndDistance * scale * transitionJitter);
          // Group ends when stamping begins
          endDistance = std::max(endDistance, stampStartDistance * transitionJitter);
        }

        // Groups have progressively increasing end distances by construction
        groups[i].endDistance = endDistance;
      }
    }

    for(size_t i = j; i < j + groupStep; i++)
    {
      if(!forest.groups[i].plants.empty())
      {
        groups[i].aabbMin.y = groupAabbMin.y;
        groups[i].aabbMax.y = groupAabbMax.y;
      }
    }
  }
}

}  // anonymous namespace

// Thin orchestrator. Each phase helper carries its own ~5-line docstring
// explaining what it reads / writes; see forest_dx12.hpp for the declarations.
// The grouping into A/B/C is purely a reading aid -- the orchestrator
// otherwise calls every helper exactly once, in dependency order.
uint32_t ForestDx12::init(Resources& res, const InitInfo& info, SceneDx12& scene)
{
  ForestInitContext ctx;

  if(!initEarlySetupAndMaterialUpload(res, info, scene, ctx))
    return 0;
  res.context->checkpoint("ForestDx12::init after initEarlySetupAndMaterialUpload");

  // -------- Phase A: BLAS scaffolding + OMM bake + compaction --------
  // The compaction query buffers normally go in finalizeBlasCompaction().
  const auto failInit = [&]() -> uint32_t {
    ctx.compactionQuery.deinit(res);
    return 0;
  };
  if(!uploadGeometriesAndCreateReferenceBlases(res, scene, ctx))
    return failInit();
  res.context->checkpoint("ForestDx12::init after uploadGeometriesAndCreateReferenceBlases");
  publishGeometryAddressesAndUploadScene(res, scene);
  res.context->checkpoint("ForestDx12::init after publishGeometryAddressesAndUploadScene");
  if(!runOpacityMicromapBaking(res, scene, ctx))
    return failInit();
  res.context->checkpoint("ForestDx12::init after runOpacityMicromapBaking");
  finalizeBlasCompaction(res, ctx);
  res.context->checkpoint("ForestDx12::init after finalizeBlasCompaction");

  // -------- Phase B: Plant / group / skeleton intermediate state --------
  computeAllocBuckets();
  res.context->checkpoint("ForestDx12::init after computeAllocBuckets");
  buildAndUploadSkeletons(res);
  res.context->checkpoint("ForestDx12::init after buildAndUploadSkeletons");
  fillUniquePlantsState(ctx);
  res.context->checkpoint("ForestDx12::init after fillUniquePlantsState");
  fillPlantsState(ctx);
  res.context->checkpoint("ForestDx12::init after fillPlantsState");
  computeGroupAabbs(ctx);
  res.context->checkpoint("ForestDx12::init after computeGroupAabbs");
  finalizeGroupsAndPlants(ctx);
  res.context->checkpoint("ForestDx12::init after finalizeGroupsAndPlants");
  buildPlantNodesArray(scene, ctx);
  res.context->checkpoint("ForestDx12::init after buildPlantNodesArray");

  // -------- Phase C: runtime upload + cleanup --------
  uploadRuntimeBuffers(res, ctx);
  res.context->checkpoint("ForestDx12::init after uploadRuntimeBuffers");
  initReadbackAndPtlasState(res, info);
  res.context->checkpoint("ForestDx12::init after initReadbackAndPtlasState");
  initTextureBaker(res);
  res.context->checkpoint("ForestDx12::init after initTextureBaker");

  return std::min(ctx.totalInstanceCount, info.maxInstanceBudget);
}

// ----------------- ForestDx12::init() phase helpers -----------------------------
//
// Each helper is one logical phase of the init pipeline. They are defined in
// the same order in which the orchestrator calls them. State that crosses
// phase boundaries lives on `ForestDx12::ForestInitContext` (defined above) or
// on the regular `ForestDx12::m_*` member fields.

// Step 1: validate `info`, init the compute pipelines, allocate the
// per-frame uniform buffer, then upload all forestgen materials +
// textures and append the synthetic merged-cluster material.  Returns
// false on a fatal early-fail; the caller propagates that as init() == 0.
// Reads info; writes m_forest, m_virtualTriangleCount, m_virtualInstanceCount,
// m_uniformBuffer, m_baseInstanceIndex, scene.materials/materialMetadata,
// ctx.baseMaterialIndex, ctx.mergedMaterialIndex.
bool ForestDx12::initEarlySetupAndMaterialUpload(Resources& res, const InitInfo& info, SceneDx12& scene, ForestInitContext& ctx)
{
  m_forest = info.forest;

  if(m_forest->plants.empty())
  {
    return false;
  }

  // forest_shaderio::Plant keeps the unique-plant index in 8 bits (getPlantUniqueIndex).
  if(m_forest->uniquePlants.size() > forest_shaderio::MAX_UNIQUE_PLANTS)
  {
    LOGE("Forest has %zu unique plants; the GPU plant record can address at most %u\n", m_forest->uniquePlants.size(),
         forest_shaderio::MAX_UNIQUE_PLANTS);
    return false;
  }

  // Shaders index a buffer with a 32-bit byte offset from its shader address,
  // so the plant records (the largest per-plant buffer) must fit in 4 GiB.
  if(uint64_t(m_forest->plants.size()) * sizeof(forest_shaderio::Plant) > UINT32_MAX)
  {
    LOGE("Forest has %zu plants; the D3D12 plant buffer can address at most %llu\n", m_forest->plants.size(),
         static_cast<unsigned long long>(UINT32_MAX / sizeof(forest_shaderio::Plant)));
    return false;
  }

  const forestgen::ForestVirtualCounts virtualCounts = forestgen::computeForestVirtualCounts(m_forest);
  m_virtualTriangleCount                             = virtualCounts.triangles;
  m_virtualInstanceCount                             = virtualCounts.instances;

  if(info.maxInstanceBudget < 1)
  {
    LOGE("Invalid maxInstanceBudget == 0\n");
    return false;
  }

  // Instance indices live in 24-bit fields (Plant::singleInstanceIndex,
  // InstanceID, InstanceID() & 0x00FFFFFF in the hit shaders).
  constexpr uint64_t kMaxInstanceIndexCount = uint64_t(1) << 24;
  if(uint64_t(info.baseInstanceIndex) + info.maxInstanceBudget > kMaxInstanceIndexCount)
  {
    LOGE("Forest instance range %u + %u exceeds the 24-bit instance index limit %llu\n", info.baseInstanceIndex,
         info.maxInstanceBudget, (unsigned long long)kMaxInstanceIndexCount);
    return false;
  }
  scene.reserveInstanceIds(info.maxInstanceBudget);

  if(!initPipelines(res))
  {
    LOGE("Could not initialize pipelines\n");
    return false;
  }

  // Read by every forest kernel through the shader address in ShaderIO::params.
  NVDX12_CHECK(res.allocator->createBuffer(m_uniformBuffer, sizeof(forest_shaderio::ShaderParameters)));
  dx12::setDebugName(m_uniformBuffer.buffer.Get(), "Forest uniform buffer");
  res.memoryTracker.addResource("Forest uniform buffer", {MemoryTracker::eDeviceBuffer, sizeof(forest_shaderio::ShaderParameters)});

  m_baseInstanceIndex   = info.baseInstanceIndex;
  ctx.baseMaterialIndex = uint32_t(scene.materials.size());
  {
    nvutils::ScopedTimer st("Uploading textures");


    const ForestMaterialTextureLoader loader{scene, res, info.forest->materialTextures};

    for(size_t m = 0; m < info.forest->materials.size(); m++)
    {
      forestgen::Material material = info.forest->materials[m];

      loader.load(material.material.normalTexture);
      loader.load(material.material.pbrBaseColorTexture, /*srgb=*/true, /*alphaWeightedColorMips=*/true);
      loader.load(material.material.pbrMetallicRoughnessTexture);
      loader.load(material.material.emissiveTexture, /*srgb=*/true);
      loader.load(material.material.occlusionTexture);

#ifndef USE_SIMPLE_GLTF_MATERIAL
      loader.load(material.material.anisotropyTexture);
      loader.load(material.material.clearcoatNormalTexture);
      loader.load(material.material.clearcoatRoughnessTexture);
      loader.load(material.material.clearcoatTexture);
      loader.load(material.material.diffuseTransmissionColorTexture, /*srgb=*/true);
      loader.load(material.material.diffuseTransmissionTexture);
      loader.load(material.material.iridescenceTexture);
      loader.load(material.material.iridescenceThicknessTexture);

      loader.load(material.material.pbrDiffuseTexture, /*srgb=*/true);

      loader.load(material.material.pbrSpecularGlossinessTexture, /*srgb=*/true);
      loader.load(material.material.sheenColorTexture, /*srgb=*/true);
      loader.load(material.material.specularTexture);
      loader.load(material.material.thicknessTexture);
      loader.load(material.material.transmissionTexture);
#endif
      if(material.material.backsideMaterialIndex != -1)
        material.material.backsideMaterialIndex += ctx.baseMaterialIndex;

      scene.materials.push_back(material.material);
      scene.materialMetadata.push_back(materialToPackedMetadata(material));
    }
  }

  nvpro_shaders::GltfShadeMaterial mergedMaterial = nvpro_shaders::defaultGltfMaterial();

  ctx.mergedMaterialIndex = uint32_t(scene.materials.size());
  scene.materials.push_back(mergedMaterial);
  scene.materialMetadata.push_back(scene_shaderio::MATERIAL_FLAG_NONE);

  return true;
}

// Step 2: create the BLAS-compaction size query, upload OMM descriptors and
// element geometry buffers, partition geometries into baked vs
// reference sets, and build the reference-only BLASes (the OMM-baked ones
// are deferred to runOpacityMicromapBaking()). Reads ctx.baseMaterialIndex;
// writes ctx.compactionQuery, ctx.elementAccel (reserved capacity only),
// ctx.bakedGeometryIndices, ctx.referenceGeometryIndices,
// m_elementAccelerationStructures.
bool ForestDx12::uploadGeometriesAndCreateReferenceBlases(Resources& res, SceneDx12& scene, ForestInitContext& ctx)
{
  if(!ctx.compactionQuery.init(res, uint32_t(m_forest->geometries.size())))
  {
    LOGE("Could not create the BLAS compacted-size query; the plant element BLASes stay uncompacted\n");
  }

  ctx.elementAccel.reserve(m_forest->geometries.size());

  {
    nvutils::ScopedTimer st("Uploading Opacity data");
    if(!uploadOpacityMicromapDesc(res, ctx.baseMaterialIndex))
      return false;
    res.finishUploads();
  }

  {
    nvutils::ScopedTimer st("Uploading plant element geometries");
    uploadElementGeometries(res, ctx.baseMaterialIndex);
    res.finishUploads();
  }

  // OMM baking uses the lod-0 meshes as reference.
  // We build the regular meshes before baking the OMMs and the OMM meshes after.
  for(size_t i = 0; i < m_forest->geometries.size(); i++)
  {
    // Same skip as uploadElementGeometries: a geometry it did not upload has no
    // vertex/index buffers, so building a BLAS from it would hand null GPU
    // addresses to BuildRaytracingAccelerationStructure. It already reported the
    // unexpected-empty case.
    if(!isElementGeometryUploadable(m_forest->geometries[i], i, /*logUnexpectedEmpty=*/false))
      continue;

    if(m_forest->geometries[i].ommIndices.empty())
    {
      ctx.referenceGeometryIndices.push_back((uint32_t)i);
    }
    else
    {
      ctx.bakedGeometryIndices.push_back((uint32_t)i);
    }
  }

  size_t geometryCount = m_forest->geometries.size();
  m_elementAccelerationStructures.resize(geometryCount, {});  // All BLAS

  allocateElementScratch(res, ctx.bakedGeometryIndices, ctx.referenceGeometryIndices);

  {
    nvutils::ScopedTimer   st("Building plant element BLASes");
    dx12::ScopeCommandList cmd(*res.context);
    createElementAccelerationStructures(cmd, res, ctx.referenceGeometryIndices);
    res.uploader->releaseCompletedAllocations();  // staging of the finished uploads above
  }
  return true;
}

// Step 3: publish per-element scene_shaderio::Geometry rows into
// `scene.geometryAddresses` and trigger the GPU-side scene descriptor upload.
// Reads m_elementGeometries; writes m_firstGeometryIndex,
// scene.geometryAddresses (and triggers scene.upload()).
void ForestDx12::publishGeometryAddressesAndUploadScene(Resources& res, SceneDx12& scene)
{
  m_firstGeometryIndex = uint32_t(scene.geometryAddresses.size());
  for(size_t i = 0; i < m_elementGeometries.size(); i++)
  {
    scene_shaderio::Geometry addresses = {};

    const GeometryBuffers& geometry    = m_elementGeometries[i];
    addresses.triangleCount            = geometry.triangleCount;
    addresses.triangles                = geometry.triangles.address;
    addresses.vertexCount              = geometry.vertexCount;
    addresses.positions                = geometry.positions.address;
    addresses.texcoordNormals          = geometry.texcoordNormals.address;
    addresses.perTriangleMaterialIndex = geometry.perTriangleMaterialIndex.address;
    addresses.numNonOMMVertices        = geometry.numNonOMMVertices;

    scene.geometryAddresses.push_back(addresses);
  }

  scene.upload(res, {});
}

// Step 4: read OMM cache or run pass-0 ray sample, build the OMM buffer,
// build cluster geometries + cluster BLASes, build OMM-baked element BLASes,
// run pass 1 + cache write on a cache miss, wire scene.omms, and free the
// now-redundant OMM bake scratch buffers (m_ommScratchBuffer / m_ommData /
// m_ommDescs). Reads ctx.bakedGeometryIndices; sets ctx.bakeOpacityMap;
// writes m_micromapInfo, m_ommArray, m_ommSparse*, scene.omms.
bool ForestDx12::runOpacityMicromapBaking(Resources& res, SceneDx12& scene, ForestInitContext& ctx)
{
  // Without micromap geometry there is nothing to bake, and writeOmmData leaves
  // no cache file to read back.
  ctx.bakeOpacityMap = !m_forest->micromapGeometries.empty() && !readOmmData(res);
  if(ctx.bakeOpacityMap)
  {
    // An asset-cache hit skips the bake inputs while an OMM cache file exists
    // (see forestgen::ForestBakeInputs); if readOmmData then rejected that file,
    // the bake has no source triangles to read.
    for(size_t i = 0; i < m_forest->micromapGeometries.size(); i++)
    {
      if(m_forest->micromapGeometries[i].sourceGeometryIndices.empty())
      {
        LOGE("OMM data cache '%s' was rejected and the forest bake inputs were not loaded; delete the cache folder to rebuild it. The forest is disabled\n",
             forestgen::getForestOmmDataCacheFileName(m_forest->createInfo).c_str());
        return false;
      }
    }

    // No OMM cache: the two bake passes below run in full. Let the splash say
    // so -- this is one of the stretches that makes a cold start long.
    LoadingScreen::instance().noteCacheRebuild();

    // Pass 0 writes packed opacity and counts sparse blocks. After building the
    // shared OMM array and linked BLASes, pass 1 writes sparse shading records
    // into m_ommSparseDataBuffer, sized from the pass-0 count.
    nvutils::ScopedTimer st("Generate Opacity data");
    if(!generateOpacityMicromapData(res, scene, ctx.baseMaterialIndex, /*opacity data sampling pass*/ 0))
    {
      LOGE("Opacity micromap bake (pass 0) failed; the forest is disabled\n");
      return false;
    }
  }

  {
    nvutils::ScopedTimer   st("Building Opacity Micromap");
    dx12::ScopeCommandList cmd(*res.context);
    createOpacityMicromapBuffer(cmd, res);
    res.uploader->releaseCompletedAllocations();
  }

  {
    std::vector<std::vector<uint64_t>> outClusterAddresses;
    buildGeometryTriangleClusters(res, *this, scene.geometryAddresses, outClusterAddresses, ctx.baseMaterialIndex);

    // Build one BLAS per merged cluster geometry using the collected cluster addresses
    buildGeometryClusterBlas(res, *this, outClusterAddresses);
  }

  {
    nvutils::ScopedTimer   st("Building near plant element BLASes with OMM");
    dx12::ScopeCommandList cmd(*res.context);
    createElementAccelerationStructures(cmd, res, ctx.bakedGeometryIndices);
    res.uploader->releaseCompletedAllocations();
  }
  // Every element BLAS is built (the scope above waited for it): the build
  // scratch is no longer needed.
  res.memoryTracker.removeResource("Plant element BLAS scratch", m_elementScratchBuffer.bufferSize);
  res.allocator->destroyBuffer(m_elementScratchBuffer);

  if(ctx.bakeOpacityMap)
  {
    {
      nvutils::ScopedTimer st("Bake Sparse Opacity Data");
      if(!generateOpacityMicromapData(res, scene, ctx.baseMaterialIndex, /*sparse opacity data sampling pass*/ 1))
      {
        LOGE("Opacity micromap bake (pass 1) failed; the forest is disabled\n");
        return false;
      }
    }

    // Save the generated data in a cache file (not for a forest with an
    // unreadable plant file, see Forest::cacheable).
    if(m_forest->cacheable && !writeOmmData(res))
    {
      LOGW("Failed to write the OMM data cache %s; the opacity micromap bake will run again on the next start\n",
           forestgen::getForestOmmDataCacheFileName(m_forest->createInfo).c_str());
    }
  }

  // The terrain stamp packs its material as a 16-bit stampMaterialId
  // (packStampEntry in shaders/terrain/stamp_utils.h); bake_heightmap_delta
  // leaves texels of OMM materials past that range unstamped.
  {
    const size_t ommMaterialCount = m_forest->micromapMaterials.size();
    // Stamp IDs STAMP_MATERIAL_ID_FIRST .. 0xFFFF, one per OMM material.
    const size_t stampCeiling = 0xFFFFu - STAMP_MATERIAL_ID_FIRST + 1u;
    LOGI("OMM materials: %zu (terrain stamp can address %zu)\n", ommMaterialCount, stampCeiling);
    if(ommMaterialCount > stampCeiling)
    {
      LOGW("%zu of %zu OMM materials are unreachable from the terrain stamp; those plants leave no stamp.\n",
           ommMaterialCount - stampCeiling, ommMaterialCount);
    }
  }

  // Initialize the opacity micromap material references
  for(size_t i = 0; i < m_forest->micromapMaterials.size(); i++)
  {
    const MicromapWriteInfo&     microMapInfo = m_micromapInfo[m_forest->micromapMaterials[i].microMapIndex];
    scene_shaderio::OmmMetadata& omm          = scene.omms.emplace_back();

    omm.baseMaterialIndex = m_forest->micromapMaterials[i].baseMaterialIndex + ctx.baseMaterialIndex;
    omm.sparseBlockIndex  = microMapInfo.sparseBlockIndex;
    omm.subdivisionLevel  = microMapInfo.subdivisionLevel;
  }

  destroyOmmBakeBuffers(res);

  // Calibration-only path: prints the per-OMM and per-micro-triangle average
  // byte costs reported in the paper. Triggers an extra scene upload for the
  // metric query; do NOT enable in shipping builds. Define
  // DXFOREST_ENABLE_OMM_CALIBRATION_LOG (e.g. /D DXFOREST_ENABLE_OMM_CALIBRATION_LOG)
  // to opt in.
#ifdef DXFOREST_ENABLE_OMM_CALIBRATION_LOG
  {
    scene.upload(res, {});

    size_t totalShadingMicroTriangles = 0;
    size_t totalMicroTriangles        = 0;
    size_t totalOmms                  = m_micromapInfo.size();
    for(auto desc : m_micromapInfo)
    {
      totalShadingMicroTriangles += 1llu << (2 * desc.subdivisionLevel);
    }
    for(auto desc : m_opacityMicromapDescs)
    {
      totalMicroTriangles += 1llu << (2 * desc.SubdivisionLevel);
    }
    size_t utriDataSize = 0;
    utriDataSize += m_ommArray.size;
    utriDataSize += m_ommSparseBlocks.bufferSize;
    utriDataSize += m_ommSparseDataBuffer.bufferSize;

    size_t ommDataSize = scene.ommBuffer.bufferSize;


    LOGI("OMM Statistics:\n");
    LOGI("  Total OMMs:                          %llu\n", (uint64_t)totalOmms);
    LOGI("  Total micro triangles (all OMMs):    %llu\n", (uint64_t)totalMicroTriangles);
    LOGI("  Avr bytes per shading micro triangle: %f\n", (double)utriDataSize / (double)totalShadingMicroTriangles);
    LOGI("  Avr bytes per opacity micro triangle: %f\n", (double)utriDataSize / (double)totalMicroTriangles);
    LOGI("  Avr bytes per micromap:               %f\n", (double)(ommDataSize) / (double)m_opacityMicromapDescs.size());
  }
#endif
  return true;
}

void ForestDx12::destroyOmmBakeBuffers(Resources& res)
{
  res.allocator->destroyBuffer(m_ommScratchBuffer);
  res.memoryTracker.removeResource("OMM scratch buffer");
  // m_ommData is tracked as "OMM data buffer" (uploadOpacityMicromapDesc), or as
  // "OMM data" when readOmmData had to create it.
  res.allocator->destroyBuffer(m_ommData);
  res.memoryTracker.removeResource("OMM data buffer");
  res.memoryTracker.removeResource("OMM data");
  res.allocator->destroyBuffer(m_ommDescs);
  res.memoryTracker.removeResource("OMM descriptors");
}

// Step 5: drop per-vertex baking inputs that are not needed at runtime,
// query/compact every reference + baked BLAS, and destroy the size query.
// Reads ctx.compactionQuery + m_elementAccelerationStructures; writes
// ctx.elementAccel, m_blasCount, m_totalBlasSizeCompacted; clears ctx.compactionQuery.
void ForestDx12::finalizeBlasCompaction(Resources& res, ForestInitContext& ctx)
{
  // Destroy geometry data that was only used for baking.
  discardBakingGeometry(res);
  trackGeometryMemory(res);

  {
    nvutils::ScopedTimer   st("Write BLAS properties");
    dx12::ScopeCommandList cmd(*res.context);

    // Cluster BLASes live inside m_clusterBlasData and carry an address only;
    // they have no storage of their own to compact.
    for(size_t i = 0; i < m_forest->geometries.size(); i++)
    {
      if(m_elementAccelerationStructures[i].original)
      {
        ctx.elementAccel.push_back(m_elementAccelerationStructures[i].original.gpuAddress);
      }
    }

    m_blasCount = uint32_t(ctx.elementAccel.size());

    if(ctx.compactionQuery.count != 0)
    {
      ctx.compactionQuery.cmdWriteCompactedSizes(cmd, ctx.elementAccel, 0);
    }
    res.uploader->releaseCompletedAllocations();
  }
  // BLAS compaction
  {
    const uint64_t size_elements = compactAccelerationStructures(res, m_elementAccelerationStructures,
                                                                 ctx.elementAccel.size(), ctx.compactionQuery, 0, true);


    m_totalBlasSizeCompacted = size_elements;
  }

  // Calibration-only path: fits the buffer-size regression that produces the
  // per-element cost coefficients in the paper. Pulls in <Eigen/Dense> at
  // compile time; do NOT enable in shipping builds. Define
  // DXFOREST_ENABLE_BLAS_SIZE_REGRESSION_LOG (e.g.
  // /D DXFOREST_ENABLE_BLAS_SIZE_REGRESSION_LOG) to opt in.
#ifdef DXFOREST_ENABLE_BLAS_SIZE_REGRESSION_LOG
  // Collect all (regularTriCount, ommTriCount, nonOmmVertexCount, ommVertexCount, bufferSize) tuples
  std::vector<Eigen::Matrix<double, 5, 1>> X_rows;
  std::vector<double>                      Y_vec;
  for(size_t i = 0; i < m_forest->geometries.size(); i++)
  {

    if(m_forest->geometries[i].geometryKind == forestgen::eGeometryTriangle
       || m_forest->geometries[i].geometryKind == forestgen::eGeometryHero)
    {

      size_t bufferSize = 0;
      if(m_elementAccelerationStructures[i].compacted)
      {
        bufferSize = m_elementAccelerationStructures[i].compacted.buffer.bufferSize;
      }
      else if(m_elementAccelerationStructures[i].original)
      {
        bufferSize = m_elementAccelerationStructures[i].original.buffer.bufferSize;
      }
      else
      {
        continue;
      }

      bufferSize += m_elementGeometries[i].texcoordNormals.bufferSize;
      bufferSize += m_elementGeometries[i].perTriangleMaterialIndex.bufferSize;
      bufferSize += m_elementGeometries[i].triangles.bufferSize;

      if(bufferSize)
      {
        double ommTriCount = 0;
        for(auto idx : m_forest->geometries[i].ommIndices)
          if(idx != uint32_t(D3D12_RAYTRACING_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_OPAQUE))
            ommTriCount++;

        double regularTriCount = static_cast<double>(m_forest->geometries[i].triangles.size()) - ommTriCount;
        // Vertex counts: non-OMM from geometry; OMM derived from total - non-OMM
        const double nonOmmVertexCount = static_cast<double>(m_forest->geometries[i].numNonOMMVertices);
        const double ommVertexCount = static_cast<double>(m_forest->geometries[i].vertices.size()) - nonOmmVertexCount;

        Eigen::Matrix<double, 5, 1> row;
        row << regularTriCount, ommTriCount, nonOmmVertexCount, ommVertexCount, 1.0;
        X_rows.emplace_back(row);
        Y_vec.push_back(static_cast<double>(bufferSize));
      }
    }
  }

  // Linear regression to solve for coefficients in:
  // (c0 * regularTriCount + c1 * ommTriCount + c2 * nonOmmVertexCount + c3 * ommVertexCount + c4) = bufferSize
  // Using Eigen least-squares: (X^T X) c = X^T Y

  if(!X_rows.empty())
  {
    size_t          N = X_rows.size();
    Eigen::MatrixXd X(N, 5);
    Eigen::VectorXd Y(N);
    for(size_t k = 0; k < N; ++k)
    {
      X.row(k) = X_rows[k];
      Y[k]     = Y_vec[k];
    }

    // Minimizes ||Xc - Y||^2
    Eigen::VectorXd c = X.colPivHouseholderQr().solve(Y);

    double c0 = c(0);
    double c1 = c(1);
    double c2 = c(2);
    double c3 = c(3);
    double c4 = c(4);

    LOGD("Buffer size regression: bufferSize = %.2f * regularTriCount + %.2f * ommTriCount + %.2f * nonOmmVertexCount + %.2f * ommVertexCount + %.2f\n",
         c0, c1, c2, c3, c4);
  }
#endif

  ctx.compactionQuery.deinit(res);
}

// Step 6: choose at most MAX_ALLOC_BUCKET_COUNT representative slot sizes
// from the distinct LOD node counts seen across all unique plants. The
// chosen sizes drive the per-bucket alloc-request lists of the allocation
// pass (forest_5_allocate_plants.comp.hlsl), on the PTLAS and TLAS paths
// alike. Reads m_forest->uniquePlants; writes m_allocBucketCount,
// m_allocBucketSlotSizes.
void ForestDx12::computeAllocBuckets()
{
  std::vector<uint32_t> distinctNodeCounts;
  distinctNodeCounts.push_back(1);
  for(uint32_t lod = 0; lod < forest_shaderio::RENDER_PLANT_LOD_COUNT; lod++)
  {
    for(size_t i = 0; i < m_forest->uniquePlants.size(); i++)
    {
      uint32_t nc = uint32_t(m_forest->uniquePlants[i].lods[lod].elementIndices.size());
      if(nc > 0)
        distinctNodeCounts.push_back(nc);
    }
  }
  std::sort(distinctNodeCounts.begin(), distinctNodeCounts.end());
  distinctNodeCounts.erase(std::unique(distinctNodeCounts.begin(), distinctNodeCounts.end()), distinctNodeCounts.end());

  if(distinctNodeCounts.size() <= forest_shaderio::MAX_ALLOC_BUCKET_COUNT)
  {
    m_allocBucketCount = uint32_t(distinctNodeCounts.size());
    for(uint32_t i = 0; i < m_allocBucketCount; i++)
      m_allocBucketSlotSizes[i] = distinctNodeCounts[i];
  }
  else
  {
    m_allocBucketCount = forest_shaderio::MAX_ALLOC_BUCKET_COUNT;
    float step         = float(distinctNodeCounts.size()) / float(m_allocBucketCount);
    for(uint32_t i = 0; i < m_allocBucketCount; i++)
    {
      uint32_t idx              = std::min(uint32_t((i + 1) * step) - 1, uint32_t(distinctNodeCounts.size() - 1));
      m_allocBucketSlotSizes[i] = distinctNodeCounts[idx];
    }
    m_allocBucketSlotSizes[m_allocBucketCount - 1] = distinctNodeCounts.back();
  }
}

namespace {

// Object-space joint position of every bone in `skeleton`.
//
// forestgen::Bone::transform is local to the parent -- the shader composes the
// chain the same way in computeNodeBoneTransform3x4 -- so the object-space
// pose of a bone is the product of every local transform from the root down to
// it. We walk up per bone rather than requiring parents to precede children in
// the array, because nothing in the skeleton format guarantees that ordering.
std::vector<glm::vec3> computeBoneObjectPositions(const forestgen::Skeleton& skeleton)
{
  const size_t           boneCount = skeleton.bones.size();
  std::vector<glm::vec3> positions(boneCount, glm::vec3(0.f));

  for(size_t j = 0; j < boneCount; j++)
  {
    glm::mat4 accumulated = skeleton.bones[j].transform;

    uint32_t parent = skeleton.bones[j].parentIndex;
    // Same guard as the shader's walk: a malformed skeleton must not hang the
    // load.
    uint32_t safety = 0;
    while(parent != ~0u && parent < boneCount && safety < 100)
    {
      accumulated = skeleton.bones[parent].transform * accumulated;
      parent      = skeleton.bones[parent].parentIndex;
      safety++;
    }

    positions[j] = glm::vec3(accumulated[3]);
  }

  return positions;
}

// Far end of each bone's shaft, in object space.
//
// A bone's own joint is only one end of the thing you can brush against; a
// two-meter branch needs the other end or a proximity test at its origin will
// fire while you are standing halfway down its length. Interior bones take the
// mean of their children's joints. Leaves -- which is most of what the player
// actually touches -- have no child to point at, so the shaft direction is
// extrapolated from the parent, preserving the bone's own length.
std::vector<glm::vec3> computeBoneShaftEnds(const forestgen::Skeleton& skeleton, const std::vector<glm::vec3>& origins)
{
  const size_t           boneCount = skeleton.bones.size();
  std::vector<glm::vec3> ends      = origins;

  for(size_t j = 0; j < boneCount; j++)
  {
    const forestgen::Bone& bone = skeleton.bones[j];

    if(!bone.childrenIndices.empty())
    {
      glm::vec3 mean  = glm::vec3(0.f);
      uint32_t  count = 0;
      for(uint32_t child : bone.childrenIndices)
      {
        if(child < boneCount)
        {
          mean += origins[child];
          count++;
        }
      }
      if(count != 0)
      {
        ends[j] = mean / float(count);
        continue;
      }
    }

    // Leaf (or a bone whose children are all out of range): continue the
    // direction it already points, by its own length.
    const uint32_t parent = bone.parentIndex;
    if(parent != ~0u && parent < boneCount)
    {
      ends[j] = origins[j] + (origins[j] - origins[parent]);
    }
  }

  return ends;
}

}  // namespace

// Step 7: build the per-(uniquePlant, LOD) BoneTransform / BoneData arrays and
// create + upload one buffer per (uniquePlant, LOD) pair. The CPU-side bone
// arrays are scratch and die with this helper. Reads m_forest->uniquePlants;
// writes m_uniqueSkeletonTransforms[], m_uniqueSkeletonData[].
void ForestDx12::buildAndUploadSkeletons(Resources& res)
{
  std::vector<std::vector<forest_shaderio::BoneTransform>> boneTransforms(m_forest->uniquePlants.size()
                                                                          * forest_shaderio::RENDER_PLANT_LOD_COUNT);
  std::vector<std::vector<forest_shaderio::BoneData>> boneData(m_forest->uniquePlants.size() * forest_shaderio::RENDER_PLANT_LOD_COUNT);
  m_uniqueSkeletonTransforms.resize(boneTransforms.size());
  m_uniqueSkeletonData.resize(boneData.size());

  for(uint32_t i = 0; i < m_forest->uniquePlants.size(); i++)
  {
    for(uint32_t lod = 0; lod < forest_shaderio::RENDER_PLANT_LOD_COUNT; lod++)
    {
      const int32_t              plantLodIdx  = i * forest_shaderio::RENDER_PLANT_LOD_COUNT + lod;
      const forestgen::Skeleton& origSkeleton = m_forest->uniquePlants[i].skeletons[0];

      // Deepest bone of the LOD 0 skeleton; bone depths are relative to it.
      uint32_t origMaxDepth = 0;
      for(const forestgen::Bone& b : origSkeleton.bones)
        origMaxDepth = std::max(origMaxDepth, b.depth);

      const size_t boneCount = m_forest->uniquePlants[i].skeletons[lod].bones.size();

      std::vector<forest_shaderio::BoneTransform>& localBoneTransforms = boneTransforms[plantLodIdx];
      localBoneTransforms.resize(boneCount);

      std::vector<forest_shaderio::BoneData>& localBoneData = boneData[plantLodIdx];
      localBoneData.resize(boneCount);

      // Per-LOD: each LOD has its own fitted skeleton, so the object-space
      // positions must be recomputed rather than shared with LOD 0.
      const forestgen::Skeleton&   lodSkeleton   = m_forest->uniquePlants[i].skeletons[lod];
      const std::vector<glm::vec3> boneOrigins   = computeBoneObjectPositions(lodSkeleton);
      const std::vector<glm::vec3> boneShaftEnds = computeBoneShaftEnds(lodSkeleton, boneOrigins);


      for(size_t j = 0; j < boneCount; j++)
      {
        localBoneTransforms[j].transform = glm::transpose(m_forest->uniquePlants[i].skeletons[lod].bones[j].transform);
        const forestgen::Bone& lodBone   = m_forest->uniquePlants[i].skeletons[lod].bones[j];
        const uint32_t         origBoneIdx = lodBone.originalIndex;
        assert(origBoneIdx <= 0xFFFFu);
        localBoneData[j].originalBoneSeed = static_cast<uint16_t>(origBoneIdx);
        const uint32_t parentGpu          = lodBone.parentIndex;
        assert(parentGpu < 0x10000u || parentGpu == ~0u);
        localBoneData[j].parentIndex =
            (parentGpu == ~0u) ? forest_shaderio::BONE_DATA_INDEX_INVALID : static_cast<uint16_t>(parentGpu);
        // Depth, max depth and leaf-ness all come from the LOD-0 skeleton, so
        // that a bone keeps the same wind flexibility across LOD transitions
        // and matches the amplitudes baked by computeBoneAnimationParams.
        const forestgen::Bone& origBone = origSkeleton.bones[origBoneIdx];
        localBoneData[j].depth          = static_cast<uint16_t>(origBone.depth);
        localBoneData[j].maxDepth       = static_cast<uint16_t>(std::min(origMaxDepth, uint32_t(0xFFFFu)));
        localBoneData[j].flags          = origBone.childrenIndices.empty() ? uint16_t(BONE_FLAG_LEAF) : uint16_t(0);

        localBoneData[j].objectStart = boneOrigins[j];
        localBoneData[j].objectEnd   = boneShaftEnds[j];

        localBoneData[j].leanAngleAmplitude = m_forest->uniquePlants[i].skeletons[lod].bones[j].leanAngleAmplitude;
        localBoneData[j].swayAngleAmplitude = m_forest->uniquePlants[i].skeletons[lod].bones[j].swayAngleAmplitudeA
                                              + m_forest->uniquePlants[i].skeletons[lod].bones[j].swayAngleAmplitudeB;

        localBoneData[j].mergeTargetIndex = forest_shaderio::BONE_DATA_INDEX_INVALID;
        if(lod + 1 < forest_shaderio::RENDER_PLANT_LOD_COUNT)
        {
          const uint32_t             mt       = lodBone.mergeTargetIndex;
          const forestgen::Skeleton& nextSkel = m_forest->uniquePlants[i].skeletons[lod + 1];
          if(mt != ~0u && mt < nextSkel.bones.size() && nextSkel.bones[mt].originalIndex == origBoneIdx && mt < 0x10000u)
          {
            localBoneData[j].mergeTargetIndex = static_cast<uint16_t>(mt);
          }
        }
      }
    }
  }
  {
    for(size_t i = 0; i < m_forest->uniquePlants.size(); i++)
    {
      for(uint32_t lod = 0; lod < forest_shaderio::RENDER_PLANT_LOD_COUNT; lod++)
      {
        const int32_t j = int32_t(i * forest_shaderio::RENDER_PLANT_LOD_COUNT + lod);

        NVDX12_CHECK(res.allocator->createBuffer(m_uniqueSkeletonTransforms[j], std::span(boneTransforms[j]).size_bytes()));
        dx12::setDebugName(m_uniqueSkeletonTransforms[j].buffer.Get(), "Plant unique skeleton transforms");
        NVDX12_CHECK(res.uploader->appendBuffer(m_uniqueSkeletonTransforms[j], 0,
                                                std::span<const forest_shaderio::BoneTransform>(boneTransforms[j])));
        res.memoryTracker.addResource("Plant unique skeleton",
                                      {MemoryTracker::eDeviceBuffer, res.memoryTracker.getVectorSize(boneTransforms[j])});


        NVDX12_CHECK(res.allocator->createBuffer(m_uniqueSkeletonData[j], std::span(boneData[j]).size_bytes()));
        dx12::setDebugName(m_uniqueSkeletonData[j].buffer.Get(), "Plant unique skeleton data");
        NVDX12_CHECK(res.uploader->appendBuffer(m_uniqueSkeletonData[j], 0,
                                                std::span<const forest_shaderio::BoneData>(boneData[j])));
        res.memoryTracker.addResource("Plant unique skeleton",
                                      {MemoryTracker::eDeviceBuffer, res.memoryTracker.getVectorSize(boneData[j])});
      }
    }
    res.finishUploads();
  }
}

// Step 8: size the cross-step plant/group vectors on ctx (and the member
// `m_groupMetadata` array), then fill ctx.uniquePlants[] with per-plant aabbs, height
// offset, flags, per-LOD root-node info, bone-buffer shader addresses, and
// the animation cutoff distance.  Sizing is colocated here because this is
// the first step that writes any of the plant/group vectors. Reads
// m_forest->uniquePlants, m_uniqueSkeletonTransforms/Data; writes
// ctx.uniquePlants/plants/plantStates and `m_groupMetadata`.
void ForestDx12::fillUniquePlantsState(ForestInitContext& ctx)
{
  ctx.uniquePlants.assign(m_forest->uniquePlants.size(), forest_shaderio::UniquePlant{});
  ctx.plants.assign(m_forest->plants.size(), forest_shaderio::Plant{});
  ctx.plantStates.assign(m_forest->plants.size(), 0u);

  m_groupMetadata.resize(m_forest->groups.size(), forest_shaderio::Group{});

  for(size_t i = 0; i < m_forest->uniquePlants.size(); i++)
  {
    ctx.uniquePlants[i].aabbMin = m_forest->uniquePlants[i].aabbMin;
    ctx.uniquePlants[i].aabbMax = m_forest->uniquePlants[i].aabbMax;

    {
      const auto& uniquePlant = m_forest->uniquePlants[i];

      ctx.uniquePlants[i].flags =
          (uniquePlant.type == forestgen::eGroundCover) ? forest_shaderio::UNIQUE_PLANT_FLAG_ALIGN_TO_TERRAIN : 0u;
      // Same rule as plant_lod_bake.cpp: type >= eMedium gets an infinite
      // stampStartDistance and therefore never stamps. The stamp bake
      // reads this to keep those plants out of the TLAS it traces.
      if(std::isfinite(uniquePlant.stampStartDistance))
        ctx.uniquePlants[i].flags |= forest_shaderio::UNIQUE_PLANT_FLAG_STAMPS;

      // Ground-anchor offset at unit scale and zero terrain height; the shader
      // multiplies it by the instance scale (see getPlantGroundAnchorY).
      ctx.uniquePlants[i].heightOffset = forestgen::getPlantGroundAnchorY(uniquePlant, 1.f, 0.f);
    }

    for(uint32_t lod = 0; lod < forest_shaderio::RENDER_PLANT_LOD_COUNT; lod++)
    {
      if(m_forest->uniquePlants[i].lods[lod].elementIndices.empty())
      {
        continue;
      }
      const int32_t j                             = int32_t(i * forest_shaderio::RENDER_PLANT_LOD_COUNT + lod);
      ctx.uniquePlants[i].lods[lod].rootNodeIndex = m_forest->uniquePlants[i].lods[lod].elementIndices[0];
      ctx.uniquePlants[i].lods[lod].nodeCount     = uint32_t(m_forest->uniquePlants[i].lods[lod].elementIndices.size());
      ctx.uniquePlants[i].lods[lod].boneTransforms = m_uniqueSkeletonTransforms[j].address;
      ctx.uniquePlants[i].lods[lod].boneData       = m_uniqueSkeletonData[j].address;
      ctx.uniquePlants[i].lods[lod].boneCount      = (uint32_t)m_forest->uniquePlants[i].skeletons[lod].bones.size();
      ctx.uniquePlants[i].lods[lod].endDistance    = m_forest->uniquePlants[i].lods[lod].endDistance;
    }

    // animation cutoff distance
    ctx.uniquePlants[i].animationEndDistance = m_forest->uniquePlants[i].animationEndDistance;
  }
}

// setPlantType stores the forestgen::PlantType enumerator; the shaders read it
// back as the PLANT_TYPE_* size classes (forest_shaderio.h).
static_assert(forest_shaderio::PLANT_TYPE_GROUND_COVER == uint32_t(forestgen::eGroundCover));
static_assert(forest_shaderio::PLANT_TYPE_SMALL == uint32_t(forestgen::eSmall));
static_assert(forest_shaderio::PLANT_TYPE_MEDIUM == uint32_t(forestgen::eMedium));
static_assert(forest_shaderio::PLANT_TYPE_LARGE == uint32_t(forestgen::eLarge));

// Step 9: build ctx.plants / ctx.plantStates from the host-side forestgen
// plants. Accumulates the LOD-0 instance count into ctx.totalInstanceCount
// (clamped against info.maxInstanceBudget on return from init()).
// Reads m_forest->plants/uniquePlants, ctx.uniquePlants; writes ctx.plants,
// ctx.plantStates, ctx.totalInstanceCount.  No per-plant transform is stored:
// the per-instance translation comes from the group AABB + the 8-bit local
// coordinates set up in finalizeGroupsAndPlants().
void ForestDx12::fillPlantsState(ForestInitContext& ctx)
{
  ctx.totalInstanceCount = 0;

  for(size_t i = 0; i < m_forest->plants.size(); i++)
  {
    const uint32_t plantUniqueIndex = m_forest->plants[i].uniquePlantIndex;

    forest_shaderio::setPlantCurrentRenderLod(ctx.plantStates[i], forest_shaderio::RENDER_LOD_NONE);

    setPlantUniqueIndex(ctx.plants[i], plantUniqueIndex);
    forest_shaderio::setGroupId(ctx.plants[i].groupId, m_forest->plants[i].groupId);

    forest_shaderio::setPlantType(ctx.plantStates[i], m_forest->uniquePlants[plantUniqueIndex].type);

    // Accumulate the total instance count for all plants at finest level - that will be the maximum instance count we may ever need
    ctx.totalInstanceCount += ctx.uniquePlants[plantUniqueIndex].lods[0].nodeCount;
  }
}

// Step 10: parallel computation of per-group AABB Y range, start/end LOD
// distances, and the running m_maxGroupBlasSize. The per-thread localMaxBlasSizes
// vector is read after std::thread::join() acts as the barrier between worker
// writes and the host post-pass. Reads ctx.uniquePlants, ctx.plants,
// m_forest->groups/elements/geometries/plants/uniquePlants, m_terrain,
// m_elementAccelerationStructures; writes m_groupMetadata[], m_maxGroupBlasSize,
// m_maxStampHeight.
void ForestDx12::computeGroupAabbs(ForestInitContext& ctx)
{
  nvutils::ScopedTimer st("Computing group AABBs");
  const float texelWorldSize = std::max(m_terrain->size.x, m_terrain->size.y) / (float)m_forest->createInfo.terrainLodTextureResolution;

  // Heightmap texel size in screen space should not exceed the pixel threshold
  const float heightMapStartDistance = texelWorldSize
                                       * getLodDistanceFactor(m_forest->createInfo.terrainStampingTexelErrorInPixels,
                                                              m_forest->createInfo.referenceViewportHeightInPixels);

  // Tallest stampable asset in world space; the stamp entry's height field is scaled from it below.
  {
    float tallest          = 0.f;
    float tallestStampable = 0.f;
    for(size_t i = 0; i < m_forest->uniquePlants.size(); i++)
    {
      const forestgen::Plant& up = m_forest->uniquePlants[i];
      glm::vec3               lo, hi;
      transformAABB(up.aabbMin, up.aabbMax, up.transform, lo, hi);
      const float h = hi.y - lo.y;
      tallest       = std::max(tallest, h);
      if(std::isfinite(up.stampStartDistance))
        tallestStampable = std::max(tallestStampable, h);
    }
    LOGI("Plant heights: tallest %.2f m (tallest stampable %.2f m)\n", tallest, tallestStampable);

    // Full-scale value of the stamp entry's 5-bit height field: 2x the tallest
    // stampable asset, because a vertical bake ray also catches canopy
    // overhanging from upslope (about 1.5x the asset height in practice);
    // bake_heightmap_delta clamps before quantizing, so taller saturates.  Falls
    // back to maxTreeHeight when nothing stamps so the decode never divides by 0.
    m_maxStampHeight = (tallestStampable > 0.f) ? 2.0f * tallestStampable : m_terrain->createInfo.maxTreeHeight;
    LOGI("Stamp height scale: %.2f m (tallest stampable asset %.2f m, quantum %.3f m)\n", m_maxStampHeight,
         tallestStampable, m_maxStampHeight / float(STAMP_HEIGHT_MAX_VALUE));
  }

  const size_t groupCount = m_forest->groups.size();
  const size_t groupStep  = m_forest->groupSizeLayerCount;
  const size_t numChunks  = groupCount / groupStep;

  const size_t numThreads = std::max(size_t(1), std::min(numChunks, size_t(std::thread::hardware_concurrency())));

  std::vector<uint64_t>    localMaxBlasSizes(numThreads, 0);
  std::vector<std::thread> threads;
  threads.reserve(numThreads - 1);
  scene::WorkerExceptions errors;

  const size_t chunksPerThread = numChunks / numThreads;
  const size_t remainder       = numChunks % numThreads;
  size_t       chunkOffset     = 0;

  {
    scene::JoinThreadsOnExit joinGuard(threads);
    for(size_t t = 0; t < numThreads; t++)
    {
      size_t chunkBegin = chunkOffset;
      size_t chunkEnd   = chunkOffset + chunksPerThread + (t < remainder ? 1 : 0);
      chunkOffset       = chunkEnd;

      auto processChunks = [&, chunkBegin, chunkEnd, t]() {
        errors.run([&]() {
          processGroupChunkRange(chunkBegin, chunkEnd, groupStep, heightMapStartDistance, *m_forest, m_terrain,
                                 m_elementAccelerationStructures, ctx.uniquePlants, ctx.plants, m_groupMetadata,
                                 localMaxBlasSizes[t]);
        });
      };
      if(t < numThreads - 1)
        threads.emplace_back(processChunks);
      else
        processChunks();
    }
  }
  errors.rethrowFirst();

  for(uint64_t s : localMaxBlasSizes)
    m_maxGroupBlasSize = std::max(m_maxGroupBlasSize, s);
}

// Step 11: convert each plant's 16-bit group-local coords (from the compact
// host PlantInstance) into the 8-bit groupLocalCoordinates the GPU consumes,
// assign each group's firstPlant/numPlants (plants arrive in group order), then drop
// empty groups (compacting m_groupMetadata[] in place and re-mapping plant
// groupIds), then append the special "ungrouped plants" group at the end.
// Writes ctx.plants, m_groupMetadata, m_forest->groups, m_forest->plants[].groupId,
// m_numActiveGroups.
void ForestDx12::finalizeGroupsAndPlants(ForestInitContext& ctx)
{
  for(size_t i = 0; i < m_forest->plants.size(); i++)
  {
    if(!forest_shaderio::isValidGroup(ctx.plants[i].groupId))
      continue;

    // Host consumers decode positions from the same byte (forestgen::getPlantWorldPositionXZ).
    ctx.plants[i].groupLocalCoordinates[0] = forestgen::getPlantGpuLocalCoord(m_forest->plants[i].localCoordX);
    ctx.plants[i].groupLocalCoordinates[1] = forestgen::getPlantGpuLocalCoord(m_forest->plants[i].localCoordZ);
  }

  // The generator stores the plants in group order (see sortPlantsByGroup in
  // forest_generator.cpp), so each group's plants already occupy one contiguous
  // run the GPU addresses as [firstPlant, firstPlant+numPlants), and the GPU
  // hashes yaw / scale from the same index as every host reconstruction.
  assert(std::is_sorted(ctx.plants.begin(), ctx.plants.end(), [](const forest_shaderio::Plant& a, const forest_shaderio::Plant& b) {
    return forest_shaderio::getGroupIndex(a.groupId) < forest_shaderio::getGroupIndex(b.groupId);
  }));

  for(int32_t i = (int32_t)m_forest->plants.size() - 1; i >= 0; --i)
  {
    if(!forest_shaderio::isValidGroup(ctx.plants[i].groupId))
      continue;

    int32_t j                     = forest_shaderio::getGroupIndex(ctx.plants[i].groupId);
    m_groupMetadata[j].firstPlant = i;
    m_groupMetadata[j].numPlants++;
  }

  // Compact the group arrays.
  {
    int32_t              j = 0;
    std::vector<int32_t> remap(m_groupMetadata.size(), -1);

    for(int32_t i = 0; i < m_groupMetadata.size(); ++i)
    {
      while(i < m_groupMetadata.size() && m_groupMetadata[i].numPlants == 0)
        ++i;
      if(i >= m_groupMetadata.size())
        break;
      if(j != i)
      {
        m_groupMetadata[j]  = m_groupMetadata[i];
        m_forest->groups[j] = m_forest->groups[i];
      }
      remap[i] = j;
      ++j;
    }
    m_numActiveGroups = j;
    m_groupMetadata.resize(m_numActiveGroups);
    m_forest->groups.resize(m_numActiveGroups);

    // Each array carries its own copy of the group id, so both are remapped.
    for(forest_shaderio::Plant& plant : ctx.plants)
    {
      if(!forest_shaderio::isValidGroup(plant.groupId))
        continue;
      const int32_t mapped = remap[forest_shaderio::getGroupIndex(plant.groupId)];
      assert(mapped != -1 && mapped < int32_t(forestgen::kUngroupedPlantGroup));
      forest_shaderio::setGroupId(plant.groupId, mapped);
    }

    for(forestgen::PlantInstance& plant : m_forest->plants)
    {
      if(forestgen::isUngrouped(plant) || plant.groupId >= remap.size())
        continue;
      const int32_t mapped = remap[plant.groupId];
      assert(mapped != -1 && mapped < int32_t(forestgen::kUngroupedPlantGroup));
      plant.groupId = uint16_t(mapped);
    }
  }

  // Create one special group to contain the ungrouped plants.
  for(int32_t i = 0; i < m_forest->plants.size(); ++i)
  {
    if(!forest_shaderio::isValidGroup(ctx.plants[i].groupId))
    {
      m_groupMetadata.emplace_back();
      m_groupMetadata.back().firstPlant = i;
      m_groupMetadata.back().numPlants  = (uint32_t)m_forest->plants.size() - i;
      m_groupMetadata.back().nodeIndex  = ~0u;
      m_groupMetadata.back().aabbMin = {-m_forest->size.x * 0.5f, -forestgen::kUnboundedGroupHalfHeight, -m_forest->size.y * 0.5f};
      m_groupMetadata.back().aabbMax = {+m_forest->size.x * 0.5f, +forestgen::kUnboundedGroupHalfHeight, +m_forest->size.y * 0.5f};
      m_groupMetadata.back().startDistance = FLT_MAX;
      m_groupMetadata.back().endDistance   = FLT_MAX;
      m_groupMetadata.back().flags         = forest_shaderio::GROUP_FLAG_DISABLE_HEIGHTMAP;
      ++m_numActiveGroups;
      break;
    }
  }

  uint32_t maxGroupPlants          = 0;
  uint32_t disabledHeightmapGroups = 0;
  for(uint32_t groupIndex = 0; groupIndex < m_groupMetadata.size(); ++groupIndex)
  {
    forest_shaderio::Group& group = m_groupMetadata[groupIndex];
    maxGroupPlants                = std::max(maxGroupPlants, group.numPlants);
    if(group.numPlants > forest_shaderio::MAX_HEIGHTMAP_BAKE_GROUP_PLANTS)
    {
      group.flags |= forest_shaderio::GROUP_FLAG_DISABLE_HEIGHTMAP;
      ++disabledHeightmapGroups;
      LOGW("Forest group %u has %u plants; disabling heightmap bake (safe limit=%u) to avoid a TDR.\n", groupIndex,
           group.numPlants, forest_shaderio::MAX_HEIGHTMAP_BAKE_GROUP_PLANTS);
    }
  }
  LOGI("Forest groups: active=%u maxPlants=%u heightmapDisabled=%u\n", uint32_t(m_groupMetadata.size()), maxGroupPlants,
       disabledHeightmapGroups);
}

// Step 12: build ctx.nodes[] (one PlantNode per element) including
// bone-weight packing, per-version BLAS GPU virtual addresses, and the
// matching scene.instances row.
// Reads m_forest->elements/geometries, m_elementAccelerationStructures,
// ctx.baseMaterialIndex, m_firstGeometryIndex; writes ctx.nodes,
// scene.instances.
void ForestDx12::buildPlantNodesArray(SceneDx12& scene, ForestInitContext& ctx)
{
  ctx.nodes.assign(m_forest->elements.size(), forest_shaderio::PlantNode{});

  for(size_t i = 0; i < m_forest->elements.size(); i++)
  {
    glm::mat4 localTransform = m_forest->elements[i].transform;


    ctx.nodes[i].transform = glm::transpose(localTransform);


    if(m_forest->elements[i].boneWeights.size() > MAX_BONES_PER_PLANT_NODE)
    {
      // The loop below keeps the first MAX_BONES_PER_PLANT_NODE bones. Warn once
      // so a single over-weighted element cannot flood the log at load.
      static bool warnedBoneTruncation = false;
      if(!warnedBoneTruncation)
      {
        LOGW("Too many bones per plant node, truncating to %d\n", MAX_BONES_PER_PLANT_NODE);
        warnedBoneTruncation = true;
      }
    }

    for(size_t j = 0; j < MAX_BONES_PER_PLANT_NODE; j++)
    {
      if(j >= m_forest->elements[i].boneWeights.size())
      {
        ctx.nodes[i].boneWeights[j].boneIndexAndWeight = 0x00FFFFFFu;
      }
      else
      {
        assert(m_forest->elements[i].boneWeights[j].weight >= 0.0f);
        assert(m_forest->elements[i].boneWeights[j].weight <= 1.0f);
        uint8_t unormWeight = (uint8_t)(m_forest->elements[i].boneWeights[j].weight * 255.0f);
        assert(m_forest->elements[i].boneWeights[j].boneIndex == ~0u || m_forest->elements[i].boneWeights[j].boneIndex < (1 << 24));
        if(m_forest->elements[i].boneWeights[j].boneIndex == ~0u)
          ctx.nodes[i].boneWeights[j].boneIndexAndWeight = 0x00FFFFFFu | (unormWeight << 24);
        else
          ctx.nodes[i].boneWeights[j].boneIndexAndWeight = m_forest->elements[i].boneWeights[j].boneIndex | (unormWeight << 24);
      }
    }

    // GPU virtual address: the instance writer copies it into the instance
    // records without dereferencing it.
    ctx.nodes[i].accelerationStructure =
        m_elementAccelerationStructures[m_forest->elements[i].geometryIndex[0]].current().gpuAddress;

    ctx.nodes[i].depth  = m_forest->elements[i].branchLevel;
    ctx.nodes[i].parent = m_forest->elements[i].parentIndex;
    ctx.nodes[i].isLeaf =
        (m_forest->elements[i].type == forestgen::eBranch || m_forest->elements[i].type == forestgen::eComposite) ? 0 : 1;
    ctx.nodes[i].uniqueInstanceIndex = (uint32_t)scene.instances.size();
    ctx.nodes[i].triangleCount = uint32_t(m_forest->geometries[m_forest->elements[i].geometryIndex[0]].triangles.size());
    ctx.nodes[i].mergeTargetIndex = m_forest->elements[i].mergeTargetIndex;

    scene.instances.push_back({m_forest->elements[i].geometryIndex[0] + m_firstGeometryIndex,
                               m_forest->elements[i].materialIndex + ctx.baseMaterialIndex});
  }
}

// Step 13: create + upload the runtime-loop buffers (m_uniquePlants, m_plants,
// m_plantStates, m_plantNodes, m_groups, m_groupStates, m_groupOpsBuffer,
// m_groupOpsDispatchBuffer). The group-side buffers are skipped when
// m_groupMetadata is empty. Reads ctx.uniquePlants/plants/plantStates/nodes
// and m_groupMetadata; writes the m_* buffers above.
void ForestDx12::uploadRuntimeBuffers(Resources& res, ForestInitContext& ctx)
{
  NVDX12_CHECK(res.allocator->createBuffer(m_uniquePlants, std::span(ctx.uniquePlants).size_bytes()));
  dx12::setDebugName(m_uniquePlants.buffer.Get(), "UniquePlants");
  NVDX12_CHECK(res.uploader->appendBuffer(m_uniquePlants, 0, std::span<const forest_shaderio::UniquePlant>(ctx.uniquePlants)));
  res.memoryTracker.addResource("UniquePlants", {MemoryTracker::eDeviceBuffer, res.memoryTracker.getVectorSize(ctx.uniquePlants)});

  NVDX12_CHECK(res.allocator->createBuffer(m_plants, std::span(ctx.plants).size_bytes()));
  dx12::setDebugName(m_plants.buffer.Get(), "Plants");
  NVDX12_CHECK(res.uploader->appendBuffer(m_plants, 0, std::span<const forest_shaderio::Plant>(ctx.plants)));
  res.memoryTracker.addResource("Plants", {MemoryTracker::eDeviceBuffer, res.memoryTracker.getVectorSize(ctx.plants)});

  NVDX12_CHECK(res.allocator->createBuffer(m_plantStates, std::span(ctx.plantStates).size_bytes()));
  dx12::setDebugName(m_plantStates.buffer.Get(), "Plant states");
  NVDX12_CHECK(res.uploader->appendBuffer(m_plantStates, 0, std::span<const uint32_t>(ctx.plantStates)));
  res.memoryTracker.addResource("Plant states", {MemoryTracker::eDeviceBuffer, res.memoryTracker.getVectorSize(ctx.plantStates)});


  NVDX12_CHECK(res.allocator->createBuffer(m_plantNodes, std::span(ctx.nodes).size_bytes()));
  dx12::setDebugName(m_plantNodes.buffer.Get(), "Plant nodes");
  NVDX12_CHECK(res.uploader->appendBuffer(m_plantNodes, 0, std::span<const forest_shaderio::PlantNode>(ctx.nodes)));
  res.memoryTracker.addResource("Plant nodes", {MemoryTracker::eDeviceBuffer, res.memoryTracker.getVectorSize(ctx.nodes)});

  if(!m_groupMetadata.empty())
  {
    NVDX12_CHECK(res.allocator->createBuffer(m_groups, std::span(m_groupMetadata).size_bytes()));
    dx12::setDebugName(m_groups.buffer.Get(), "Groups");
    NVDX12_CHECK(res.uploader->appendBuffer(m_groups, 0, std::span<const forest_shaderio::Group>(m_groupMetadata)));
    res.memoryTracker.addResource("Groups", {MemoryTracker::eDeviceBuffer, res.memoryTracker.getVectorSize(m_groupMetadata)});

    // One state per active group, including the ungrouped-plants group;
    // forest_2 indexes it up to m_numActiveGroups - 1.
    const std::vector<uint32_t> groupStates(m_numActiveGroups, 0u);
    NVDX12_CHECK(res.allocator->createBuffer(m_groupStates, std::span(groupStates).size_bytes()));
    dx12::setDebugName(m_groupStates.buffer.Get(), "Group states");
    NVDX12_CHECK(res.uploader->appendBuffer(m_groupStates, 0, std::span<const uint32_t>(groupStates)));
    res.memoryTracker.addResource("Group states", {MemoryTracker::eDeviceBuffer, res.memoryTracker.getVectorSize(groupStates)});

    NVDX12_CHECK(res.allocator->createBuffer(m_groupOpsBuffer, m_groupMetadata.size() * 4));
    dx12::setDebugName(m_groupOpsBuffer.buffer.Get(), "Group Ops");
    res.memoryTracker.addResource("Group Ops", {MemoryTracker::eDeviceBuffer, m_groupMetadata.size() * 4});

    // D3D12_DISPATCH_ARGUMENTS consumed by the pass-3 indirect dispatch.
    NVDX12_CHECK(res.allocator->createBuffer(m_groupOpsDispatchBuffer, sizeof(D3D12_DISPATCH_ARGUMENTS)));
    dx12::setDebugName(m_groupOpsDispatchBuffer.buffer.Get(), "Group operation count");
    res.memoryTracker.addResource("Group operation count", {MemoryTracker::eDeviceBuffer, sizeof(D3D12_DISPATCH_ARGUMENTS),
                                                            MemoryTracker::eCategoryInstanceData});
  }

  res.finishUploads();
}

// Step 14: zero-init the host-mapped readback buffer, build the PTLAS items
// list + per-bucket alloc-request buffers, and fill the device-side
// ForestShaderOutput descriptor that the shaders expect on the first
// dispatch. Reads info.maxInstanceBudget, m_baseInstanceIndex,
// m_numActiveGroups, m_allocBucketCount; writes m_readbackBufferHost,
// m_readback, m_freeItemsIndexList, m_itemsList, m_allocRequests[],
// m_readbackBufferDevice, m_itemCount.
void ForestDx12::initReadbackAndPtlasState(Resources& res, const InitInfo& info)
{
  // Readback heap: mapped for its lifetime, refreshed by the copy at the end of writeInstances().
  NVDX12_CHECK(res.allocator->createBuffer(m_readbackBufferHost, sizeof(forest_shaderio::ForestShaderOutput),
                                           D3D12_RESOURCE_FLAG_NONE, dx12::MemoryUsage::eHostReadback));
  dx12::setDebugName(m_readbackBufferHost.buffer.Get(), "Plant instance write output (host)");

  res.memoryTracker.addResource("Plant instance write output (host)",
                                {MemoryTracker::eHostBuffer, sizeof(forest_shaderio::ForestShaderOutput)});

  // Initialize the readback buffer to zeros to avoid showing uninitialized values before the first readback.
  *((forest_shaderio::ForestShaderOutput*)m_readbackBufferHost.mapping) = {};
  m_readback = (const forest_shaderio::ForestShaderOutput*)m_readbackBufferHost.mapping;

  {
    m_itemCount = info.maxInstanceBudget;

    // The adaptive LOD budget restarts from the full LOD distances for a new pool.
    m_lodBudgetThrottle            = 1.f;
    m_lodBudgetThrottleMin         = 1.f;
    m_lodBudgetStaleReadbackFrames = 0u;
    m_lodBudgetThrottling          = false;

    std::vector<uint32_t> freeItemsIndexList(m_itemCount);
    for(uint32_t i = 0; i < m_itemCount; i++)
    {
      freeItemsIndexList[i] = i;
    }

    NVDX12_CHECK(res.allocator->createBuffer(m_freeItemsIndexList, std::span(freeItemsIndexList).size_bytes()));
    dx12::setDebugName(m_freeItemsIndexList.buffer.Get(), "Free items list");
    NVDX12_CHECK(res.uploader->appendBuffer(m_freeItemsIndexList, 0, std::span<const uint32_t>(freeItemsIndexList)));
    res.memoryTracker.addResource("Free items list", {MemoryTracker::eDeviceBuffer, res.memoryTracker.getVectorSize(freeItemsIndexList),
                                                      MemoryTracker::eCategoryInstanceData});

    std::vector<forest_shaderio::PtlasItem> itemsList(freeItemsIndexList.size());

    for(uint32_t i = 0; i < itemsList.size(); i++)
    {
      itemsList[i].flags            = forest_shaderio::PTLAS_ITEM_FLAG_NONE;
      itemsList[i].instanceIndex    = m_baseInstanceIndex + i;
      itemsList[i].nodeIndexInPlant = ~0u;
      itemsList[i].plantIndex       = ~0u;
    }
    NVDX12_CHECK(res.allocator->createBuffer(m_itemsList, std::span(itemsList).size_bytes()));
    dx12::setDebugName(m_itemsList.buffer.Get(), "Items list");
    NVDX12_CHECK(res.uploader->appendBuffer(m_itemsList, 0, std::span<const forest_shaderio::PtlasItem>(itemsList)));
    res.memoryTracker.addResource("Items list", {MemoryTracker::eDeviceBuffer, res.memoryTracker.getVectorSize(itemsList),
                                                 MemoryTracker::eCategoryInstanceData});

    // One request per instance slot plus one per group covers any frame that fills
    // the budget from empty. A frame can ask for more than that (a mass LOD
    // transition queues a request per plant, and there are far more plants than
    // slots), so the shaders bound-check against this capacity and cancel the
    // excess. Sizing for the plant count instead would cost gigabytes, since every
    // one of the 16 buckets needs its own list.
    uint32_t maxAllocRequestsPerBucket = info.maxInstanceBudget + m_numActiveGroups;
    m_maxAllocRequestsPerBucket        = maxAllocRequestsPerBucket;
    for(uint32_t i = 0; i < m_allocBucketCount; i++)
    {
      NVDX12_CHECK(res.allocator->createBuffer(m_allocRequests[i], sizeof(uint32_t) * maxAllocRequestsPerBucket));
      dx12::setDebugName(m_allocRequests[i].buffer.Get(), "Alloc bucket requests");
      res.memoryTracker.addResource("Alloc bucket requests", {MemoryTracker::eDeviceBuffer, sizeof(uint32_t) * maxAllocRequestsPerBucket,
                                                              MemoryTracker::eCategoryInstanceData});
    }

    forest_shaderio::ForestShaderOutput shaderOutput{0, 0, 0};

    for(uint32_t i = 0; i < m_allocBucketCount; i++)
    {
      shaderOutput.allocBucketInfo[i].allocKernelGroupCount    = {0, 1, 1};
      shaderOutput.allocBucketInfo[i].currentAllocRequestCount = 0;
      shaderOutput.allocBucketInfo[i].allocRequests            = m_allocRequests[i].address;
    }
    shaderOutput.freeItemsCount    = uint32_t(itemsList.size());
    shaderOutput.freeItemIndexList = m_freeItemsIndexList.address;
    shaderOutput.itemsList         = m_itemsList.address;
    shaderOutput.freeItemsBegin    = 0;


    // Written by the shaders through its shader address and read as indirect
    // dispatch arguments by pass 5.
    NVDX12_CHECK(res.allocator->createBuffer(m_readbackBufferDevice, sizeof(forest_shaderio::ForestShaderOutput)));
    dx12::setDebugName(m_readbackBufferDevice.buffer.Get(), "Plant instance write output");
    NVDX12_CHECK(res.uploader->appendBuffer(m_readbackBufferDevice, 0,
                                            std::span<const forest_shaderio::ForestShaderOutput>(&shaderOutput, 1)));

    res.memoryTracker.addResource("Plant instance write output",
                                  {MemoryTracker::eDeviceBuffer, sizeof(forest_shaderio::ForestShaderOutput),
                                   MemoryTracker::eCategoryInstanceData});

    res.finishUploads();
  }
}

// Step 15: init the texture baker that owns the heightmap-bake compute
// pipelines. Reads m_terrainHeightMap; writes m_textureBakerInfo,
// m_textureBaker.
//
// The buffers the bake consumes are freed by freeBakingResiduals(), which runs
// after bakeHeightMaps().
void ForestDx12::initTextureBaker(Resources& res)
{
  // Set the pointers in textureBakerInfo so they can be accessed before bakeHeightMaps() is called
  m_textureBakerInfo.terrainHeightMap = m_terrainHeightMap;

  // Initialize texture baker pipelines
  m_textureBaker.init(res);
}

// Post-bake cleanup: drop the per-vertex positions, the triangle indices of
// OMM-only geometry, and the per-triangle OMM index buffers.  Nothing reads
// them once the heightmap bake is done, unless the hit shaders read the vertex
// positions (no position fetch: no Shader Model 6.10, or DXFOREST_NO_TRIFETCH).
//
// ORDERING CONTRACT -- this must run *after* bakeHeightMaps().  The shader
// addresses of these buffers are published into scene.geometryAddresses by
// publishGeometryAddressesAndUploadScene() and never re-published, so freeing
// them earlier leaves bake_heightmap_delta.comp.hlsl dereferencing a released
// heap slot (it reads Geometry::triangles for the vertex indices and
// Geometry::positions for the triangle corners): silent corruption of every
// stamp built from OMM imposter geometry, or a device fault once the slot is
// reused.
void ForestDx12::freeBakingResiduals(Resources& res)
{
  // Mirrors USE_TRIFETCH in raytrace_forest_utils.h.
  const bool positionFetch = res.context->features().shaderModel610 && !forestNoTrifetchEnv();
  // m_elementGeometries stays empty when init stopped before the upload.
  const size_t geometryCount = std::min(m_forest->geometries.size(), m_elementGeometries.size());
  for(size_t p_idx = 0; p_idx < geometryCount; ++p_idx)
  {
    // The hit shaders fetch vertex positions from the BLAS (USE_TRIFETCH,
    // built with ALLOW_DATA_ACCESS), so the position buffers are dead.
    if(positionFetch)
    {
      res.memoryTracker.removeResource(m_elementGeometries[p_idx].name + " vertex positions",
                                       m_elementGeometries[p_idx].positions.bufferSize);
      res.allocator->destroyBuffer(m_elementGeometries[p_idx].positions);
    }
    // Without position fetch the hit shaders read Geometry::positions through
    // the published shader address for the whole session; deinit() frees it.

    // If the geometry exclusively has OMMs, the triangle indices are not needed
    // either, unless the hit shaders read the position buffers through them.
    if(m_forest->geometries[p_idx].numNonOMMVertices == 0 && positionFetch)
    {
      if(m_elementGeometries[p_idx].triangles)
      {
        res.memoryTracker.removeResource(m_elementGeometries[p_idx].name + " triangles",
                                         m_elementGeometries[p_idx].triangles.bufferSize);
        res.allocator->destroyBuffer(m_elementGeometries[p_idx].triangles);
        m_elementGeometries[p_idx].triangles = {};
      }
    }

    if(m_elementGeometries[p_idx].perTriangleOmmIndex)
    {
      res.memoryTracker.removeResource(m_elementGeometries[p_idx].name + " per triangle OMM index",
                                       m_elementGeometries[p_idx].perTriangleOmmIndex.bufferSize);
      res.allocator->destroyBuffer(m_elementGeometries[p_idx].perTriangleOmmIndex);
      m_elementGeometries[p_idx].perTriangleOmmIndex = {};
    }
  }
}
