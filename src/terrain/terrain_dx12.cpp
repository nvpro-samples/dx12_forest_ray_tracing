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

// TerrainDx12 drives the GPU side of the terrain pipeline: a coarse->fine quad
// (and optional triangle-split) tessellator that produces CLAS clusters,
// merges them into BLASes, and writes one TLAS / PTLAS instance record per
// BLAS every frame. All decisions live in compute shaders under shaders/terrain/* and
// communicate through the buffers declared in terrain_shaderio.h.
//
// All terrain compute pipelines run on the global root signature. Every
// per-dispatch input flows through the TerrainShaderIO push data: six buffer
// addresses (frameInfo, tessTable, readback, geometries, terrain-building and
// the bindless slot table of the material textures) plus heap slots for the
// three images (heightmap, material map, water surface) and two samplers. The
// bindless texture slot address is shared with the RT pipeline
// (Renderer::m_rtBindlessTextureSlotsBuffer); the renderer copies the
// address + count into InstanceUpdateInfo before calling writeInstances().
//
// Cluster acceleration structures need device support. Without it the terrain keeps
// its maps, materials and geometry (other systems sample the heightmap) but
// reserves no TLAS instances and records no cluster passes.

#include <fmt/format.h>
#include <thread>
#include <algorithm>
#include <cstdlib>

#include "nvutils/timers.hpp"

#include "app_common.hpp"
#include "terrain_dx12.hpp"
#include "dx12/dx12_accel.hpp"
#include "shaders/terrain/terrain_shaderio.h"
#include "shaders/scene/scene_shaderio.h"

#include "shader_hit_groups.hpp"
#include "worker_threads.hpp"

static_assert(terraingen::TILE_SIZE == TESS_TILE_SIZE, "Terrain tile size mismatch");

namespace {
// Push the TerrainShaderIO struct for the next dispatch. Used by
// prePassFillsAndBind (once per writeInstances) and by the dispatch helpers
// that refresh the buildSetup selector before running terrain_build_setup.
void pushTerrainShaderIO(dx12::Context& ctx, dx12::CommandList cmd, const terrain_shaderio::TerrainShaderIO& io)
{
  ctx.cmdPushData(cmd, &io, uint32_t(sizeof(io)));
}

// GPU virtual address of the sub-range of `buffer` whose shader address is
// `shaderAddress`; both address kinds share the byte offset inside the buffer.
D3D12_GPU_VIRTUAL_ADDRESS gpuVaOf(const dx12::Buffer& buffer, uint64_t shaderAddress)
{
  return buffer.gpuAddress + (shaderAddress - buffer.address);
}

}  // namespace


// Allocates samplers, compute pipelines, the tessellation table, the
// heightmap/material/normal/albedo textures and all per-frame
// build buffers. Returns the number of TLAS instance slots the terrain will
// occupy: 0 on failure (isInitialized() stays false and Renderer::initTerrainDx12
// exits), and also without cluster builds (no cluster support, DXFOREST_NO_TERRAIN).
uint32_t TerrainDx12::init(Resources& res, const InitInfo& info, SceneDx12& scene)
{
  m_info                         = info;
  m_terrain                      = info.terrain;
  m_context                      = res.context;
  m_info.targetGeneratedVertices = std::min(m_info.maxGeneratedVertices, m_info.targetGeneratedVertices);
  m_pixelsPerSegmentBeforeOverflow = 0.0f;
  m_poolOverflowAtInit             = false;
  m_poolOverflowAtCoarsest         = false;
  m_coarsestOverflowFrames         = 0;

  // The height, material and normal maps are single 2D textures of the sample
  // grid; a grid past the device limit cannot be uploaded.
  {
    const uint32_t maxDim      = D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION;
    const uint32_t normalSizeX = std::max(2u, uint32_t(float(m_terrain->samples.sizeX) * info.normalMapScale));
    const uint32_t normalSizeY = std::max(2u, uint32_t(float(m_terrain->samples.sizeY) * info.normalMapScale));
    if(std::max({m_terrain->samples.sizeX, m_terrain->samples.sizeY, normalSizeX, normalSizeY}) > maxDim)
    {
      LOGE("Terrain grid %ux%u (normal map %ux%u) exceeds the %u texel texture limit; use a smaller height map or lower the terrain sample density\n",
           m_terrain->samples.sizeX, m_terrain->samples.sizeY, normalSizeX, normalSizeY, maxDim);
      return 0;
    }
  }

  m_clusterOps.init(res.context);

  initSamplers(res);

  initMaterials(res, m_info, scene);

  if(!initPipelines(res))
  {
    // initSamplers() acquired up to four heap sampler slots; release them here.
    // releaseSamplerSlots() resets the handles, so the deinit() that
    // Renderer::destroyResources runs at shutdown does not release them again.
    releaseSamplerSlots(res);
    return 0;
  }

  // DXFOREST_NO_TERRAIN=1 runs without the terrain (diagnostic).
  static const bool noTerrainEnv = app_common::envFlagSet("DXFOREST_NO_TERRAIN");
  const bool        clusters     = res.context->hasClustersAndPtlas() && !noTerrainEnv;
  m_clusters                     = clusters;
  if(!clusters)
  {
    LOGW("terrain disabled: %s\n", noTerrainEnv ? "DXFOREST_NO_TERRAIN set" : "cluster acceleration structures unavailable");
  }

  if(clusters)
  {
    // Instantiation bounding box of the cluster templates: [0.5, 2.0)
    // (0x3fffffff is the largest float below 2.0). With useQuantizedBox the
    // instantiate shaders map the terrain into [0.5, 1.0), one exponent bin, so
    // the builder's position truncation is uniform, and clamp to that range.
    glm::vec3 bbox[2];
    bbox[0] = glm::vec3(0.5f);
    bbox[1] = glm::vec3(glm::uintBitsToFloat(0x3fffffff));

    m_tessTable.init(res, m_info.useTriangleSplitting, true, m_info.minPositionTruncateBitCount,
                     m_info.useQuantizedBox ? bbox : nullptr);

    LOGI("Terrain quad size %u B\n", m_tessTable.m_maxQuadClusterSize);
    LOGI("Terrain tri  size %u B\n", m_tessTable.m_maxTriangleClusterSize);
  }

  initMaps(res, m_info, scene);
  initGeometry(res, m_info, scene);

  m_maxTotalClusters = m_info.maxGeneratedClusters;

  // Every coarse tile emits at least one cluster whatever the tessellation rate,
  // so past this floor the cluster pool overflows (holes) at any rate.
  if(clusters && m_geometryShaderio.coarseTileCount > m_info.maxGeneratedClusters)
  {
    LOGW("Terrain has %u coarse tiles but the cluster pool holds %u; parts of the terrain will have holes\n",
         m_geometryShaderio.coarseTileCount, m_info.maxGeneratedClusters);
    m_poolOverflowAtInit = true;
  }

  if(clusters)
  {
    initGeneratedBlas(m_info);
    initGeneratedClas(m_info);
  }

  // Scratch + per-frame + persistent + CLAS pool buffers
  initBuildingBuffers(res, info, uint32_t(dx12::kScratchAlignment), uint32_t(dx12::kClusterBlasAlignment));

  // Publish the terrain-geometries address in SceneData (the RT pipeline reads
  // it through scene.sceneData).
  initSceneAddresses(scene);

  m_initialized = true;
  return m_buildingShaderio.numInstances;
}

// Acquire the heap sampler slots for the terrain maps. All use CLAMP
// addressing and differ in filter/mipmap mode:
//   - heightmap, water-surface height: linear+mip (default)
//   - material map: nearest+mip; D3D12 reads the R8_UINT map with Load
//     (heapUTexSample2D) and never dereferences this slot, which keeps the push
//     layouts identical to VK, where this sampler keeps the IDs discrete
//   - albedo, normal: linear+mip (the heap dedups identical descs, so
//     both slots resolve to the same sampler until one of them is tuned)
void TerrainDx12::initSamplers(Resources& res)
{
  if(res.samplerPool == nullptr)
    return;

  // The pool deduplicates on D3D12_SAMPLER_DESC: identical descriptions share
  // one reference-counted slot.  Bind sites (lights_update, scattered_objects,
  // etc.) read this slot through push data.
  const D3D12_SAMPLER_DESC linearClamp = dx12::makeSamplerDesc(D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_CLAMP);
  NVDX12_CHECK(res.samplerPool->acquireSampler(m_heightMapSamplerSlot, linearClamp));

  // Heap sampler slot for the R8_UINT material map (terrain passes, scattered_objects, RT).
  const D3D12_SAMPLER_DESC nearestClamp = dx12::makeSamplerDesc(D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_TEXTURE_ADDRESS_MODE_CLAMP);
  NVDX12_CHECK(res.samplerPool->acquireSampler(m_materialMapSamplerSlot, nearestClamp));

  // Heap sampler slot for the RT pipeline; the heap dedups, so two
  // consumers requesting the same config share the slot.
  NVDX12_CHECK(res.samplerPool->acquireSampler(m_albedoMapSamplerSlot, linearClamp));

  // Normal map: same config as albedo; kept as its own slot so anisotropy /
  // LOD bias can diverge later.
  NVDX12_CHECK(res.samplerPool->acquireSampler(m_normalMapSamplerSlot, linearClamp));
}

// Allocate the GPU-side buffers used by the per-frame terrain dispatch:
//   - m_buildingBuffer: TerrainBuilding, refilled every frame; also the
//     indirect dispatch arguments and the GPU argument counts of the cluster
//     builds. Created without cluster support as well (writeInstances still uploads it).
//   - m_scratchBuffer: shared CLAS-instantiate / BLAS-build scratch (aligned
//     m_scratchSize; the full barrier between the two passes serializes them).
//   - m_blasDataBuffer: acceleration-structure memory the implicit-mode BLAS
//     build sub-allocates from; the driver is its only writer.
//   - m_dataBuffer: persistent per-renderer ranges (cluster pointer table,
//     fine tiles, BLAS build infos / addresses / sizes) and the
//     per-frame intermediates (genVertices, tempInstantiations,
//     tempClusterAddresses, tempInstanceIDs) the shaders write.
//   - m_clasDataBuffer: hard-capped CLAS storage pool (`maxGeneratedClasMiB`).
//   - m_splitBuffer (optional): triangle-split work stack.
// `scratchAlignment` and `blasAlignment` are the D3D12 acceleration structure
// alignments.
void TerrainDx12::initBuildingBuffers(Resources& res, const InitInfo& info, uint32_t scratchAlignment, uint32_t blasAlignment)
{
  const bool clusters = m_clusters;

  m_buildingShaderio = {};

  // Without cluster support the terrain reserves no TLAS instances.
  m_buildingShaderio.numInstances =
      clusters ? uint32_t(m_geometryShaderio.instanceCount.x * m_geometryShaderio.instanceCount.y) : 0u;

  // The building buffer doubles as the indirect-dispatch and cluster-build count
  // buffer; the kernels reach it by shader address.
  NVDX12_CHECK(res.allocator->createBuffer(m_buildingBuffer, sizeof(m_buildingShaderio)));
  dx12::setDebugName(m_buildingBuffer.buffer.Get(), "Terrain building");
  res.memoryTracker.addResource("Terrain generated", {MemoryTracker::eDeviceBuffer, m_buildingBuffer.bufferSize});

  if(!clusters)
    return;

  {
    // One scratch serves both the CLAS-instantiate and the BLAS-build pass:
    // dispatchClasAndBlasSetup ends with a full memory barrier, so the BLAS
    // build never overlaps the instantiation that used the same range.
    m_scratchSize                          = nvutils::align_up(m_scratchSize, uint64_t(scratchAlignment));
    const uint64_t scratchBufferActualSize = m_scratchSize;

    NVDX12_CHECK(res.allocator->createBuffer(m_scratchBuffer, scratchBufferActualSize));
    dx12::setDebugName(m_scratchBuffer.buffer.Get(), "Terrain scratch");
    res.memoryTracker.addResource("Terrain generated", {MemoryTracker::eDeviceBuffer, scratchBufferActualSize});
  }

  // BLAS storage: acceleration-structure memory, written only by the
  // implicit-mode cluster BLAS build.
  {
    const uint64_t blasBufferSize = nvutils::align_up(std::max<uint64_t>(m_blasDataSize, blasAlignment), blasAlignment);
    NVDX12_CHECK(res.allocator->createBuffer(m_blasDataBuffer, blasBufferSize,
                                             D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                                                 | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE));
    dx12::setDebugName(m_blasDataBuffer.buffer.Get(), "Terrain BLAS data");
    res.memoryTracker.addResource("Terrain generated", {MemoryTracker::eDeviceBuffer, m_blasDataBuffer.bufferSize});
  }

  LOGI("Terrain BLAS size %u KiB\n", uint32_t(m_blasDataSize / 1024));

  // Persistent scene-side ranges (cluster pointer table, fine tiles,
  // BLAS build infos) followed by the per-frame intermediates. All live in one
  // raw UAV buffer the shaders and the cluster builds share.
  BufferRanges rangesScene;
  m_buildingShaderio.blasClusterAddresses = rangesScene.append(sizeof(uint64_t) * m_maxTotalClusters, 8);
  m_buildingShaderio.fineTiles = rangesScene.append(sizeof(terrain_shaderio::TerrainFineTile) * m_info.maxFineTiles, 4);
  m_buildingShaderio.blasBuildInfos =
      rangesScene.append(sizeof(terrain_shaderio::BlasBuildInfo) * m_buildingShaderio.numInstances, 16);
  m_buildingShaderio.blasBuildAddresses = rangesScene.append(sizeof(uint64_t) * m_buildingShaderio.numInstances, 8);
  m_buildingShaderio.blasBuildSizes     = rangesScene.append(sizeof(uint64_t) * m_buildingShaderio.numInstances, 8);
  m_buildingShaderio.genVertices = rangesScene.append(sizeof(glm::vec3) * uint32_t(info.maxGeneratedVertices), 16);
  m_buildingShaderio.tempInstantiations =
      rangesScene.append(sizeof(terrain_shaderio::TemplateInstantiateInfo) * info.maxGeneratedClusters, 16);
  m_buildingShaderio.tempClusterAddresses = rangesScene.append(sizeof(uint64_t) * info.maxGeneratedClusters, 8);
  m_buildingShaderio.tempInstanceIDs      = rangesScene.append(sizeof(uint32_t) * info.maxGeneratedClusters, 4);

  NVDX12_CHECK(res.allocator->createBuffer(m_dataBuffer, rangesScene.tempOffset));
  dx12::setDebugName(m_dataBuffer.buffer.Get(), "Terrain data");
  res.memoryTracker.addResource("Terrain generated", {MemoryTracker::eDeviceBuffer, m_dataBuffer.bufferSize});

  // The cluster builds read / write genVertices and blasClusterAddresses
  // through GPU virtual addresses, the shaders through shader addresses.
  m_buildingShaderio.genVerticesGpuVa          = m_dataBuffer.gpuAddress + m_buildingShaderio.genVertices;
  m_buildingShaderio.blasClusterAddressesGpuVa = m_dataBuffer.gpuAddress + m_buildingShaderio.blasClusterAddresses;

  m_buildingShaderio.blasClusterAddresses += m_dataBuffer.address;
  m_buildingShaderio.fineTiles += m_dataBuffer.address;
  m_buildingShaderio.blasBuildInfos += m_dataBuffer.address;
  m_buildingShaderio.blasBuildSizes += m_dataBuffer.address;
  m_buildingShaderio.blasBuildAddresses += m_dataBuffer.address;
  m_buildingShaderio.genVertices += m_dataBuffer.address;
  m_buildingShaderio.tempInstantiations += m_dataBuffer.address;
  m_buildingShaderio.tempClusterAddresses += m_dataBuffer.address;
  m_buildingShaderio.tempInstanceIDs += m_dataBuffer.address;

  // CLAS storage pool. The per-frame cluster suballocator (in shaders) bumps offsets
  // out of this and the size cap (`maxGeneratedClasMiB`) is the actual hard memory
  // budget for terrain CLAS data. The shaders hand out GPU virtual addresses
  // inside it as explicit CLAS destinations.
  {
    NVDX12_CHECK(res.allocator->createBuffer(m_clasDataBuffer, size_t(info.maxGeneratedClasMiB) * 1024 * 1024,
                                             D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                                                 | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE));
    dx12::setDebugName(m_clasDataBuffer.buffer.Get(), "Terrain CLAS data");
  }

  res.memoryTracker.addResource("Terrain generated", {MemoryTracker::eDeviceBuffer, m_clasDataBuffer.bufferSize});

  m_buildingShaderio.genClusterData = m_clasDataBuffer.gpuAddress;

  if(m_info.useTriangleSplitting)
  {
    // Stack of pending sub-triangles, written by terrain_triangle_split.comp.hlsl
    // and consumed by terrain_triangle_instantiate.comp.hlsl in the same frame.
    NVDX12_CHECK(res.allocator->createBuffer(m_splitBuffer, sizeof(terrain_shaderio::TerrainTriangleCluster) * info.maxSplitTriangles));
    dx12::setDebugName(m_splitBuffer.buffer.Get(), "Terrain split triangles");
    res.memoryTracker.addResource("Terrain generated", {MemoryTracker::eDeviceBuffer, m_splitBuffer.bufferSize});

    m_buildingShaderio.splitTriangles = m_splitBuffer.address;
  }
}

// Publish the terrain-geometries address in SceneData; SceneDx12::upload,
// which runs later in createScene, uploads it with the rest of the scene.
void TerrainDx12::initSceneAddresses(SceneDx12& scene)
{
  scene.sceneData.terrainGeometries = m_geometryBuffer.address;
}

void TerrainDx12::deinit(Resources& res)
{
  m_initialized     = false;
  m_buildSkippedLastFrame = false;
  m_blasBuilt             = false;
  // Order: buffers and images first, then the heap image slots, then the heap
  // sampler slots (the heap manager only recycles the slot index; it does
  // not touch the resource).
  m_tessTable.deinit(res);
  res.allocator->destroyBuffer(m_blasDataBuffer);
  res.allocator->destroyBuffer(m_clasDataBuffer);
  res.allocator->destroyBuffer(m_dataBuffer);
  res.allocator->destroyBuffer(m_splitBuffer);
  res.allocator->destroyBuffer(m_geometryBuffer);
  res.allocator->destroyBuffer(m_buildingBuffer);
  res.allocator->destroyBuffer(m_scratchBuffer);
  res.allocator->destroyImage(m_heightMap);
  res.allocator->destroyImage(m_materialMap);
  res.allocator->destroyImage(m_albedoMap);
  res.allocator->destroyImage(m_waterSurfaceHeight);
  res.allocator->destroyImage(m_normalMap);

  // Release the heap image slots acquired by initMaps / compressAndUploadAlbedoMap /
  // compressAndUploadNormalMap; dx12::kInvalidSlot marks a slot that was never
  // acquired (heap absent or optional texture missing).
  if(res.resourceHeap != nullptr)
  {
    auto release = [&](uint32_t& slot) {
      if(slot != dx12::kInvalidSlot)
      {
        res.resourceHeap->releaseSlots(slot);
        slot = dx12::kInvalidSlot;
      }
    };
    release(m_heightMapSlot);
    release(m_materialMapSlot);
    release(m_waterSurfaceSlot);
    release(m_albedoMapSlot);
    release(m_normalMapSlot);
  }
  releaseSamplerSlots(res);
  deinitPipelines(res);
  m_clusterOps.deinit();
}

// Releases the four heap sampler slots acquired by initSamplers() and resets
// them to the sentinel, so a second call (the init() failure path followed by
// the deinit() at shutdown) is a no-op. Without a sampler pool the slots never
// left the sentinel and there is nothing to release.
void TerrainDx12::releaseSamplerSlots(Resources& res)
{
  if(res.samplerPool == nullptr)
    return;

  auto releaseSampler = [&](uint32_t& slot) {
    if(slot != dx12::kInvalidSlot)
    {
      res.samplerPool->releaseSampler(slot);
      slot = dx12::kInvalidSlot;
    }
  };
  releaseSampler(m_heightMapSamplerSlot);
  releaseSampler(m_materialMapSamplerSlot);
  releaseSampler(m_albedoMapSamplerSlot);
  releaseSampler(m_normalMapSamplerSlot);
}

// Per-frame terrain dispatch. All compute kernels live in shaders/terrain/.
// The step numbers match the comments on the helpers below; steps 4-9 are
// gated by `doBuild` (skipped while the terrain is hidden, and while
// tessellation is frozen with "Skip build on freeze" after the first build):
//
//   1. applyTessellationRateAdaptation: tune `tessRate` so the generated
//      vertex count stays close to its target
//   2. updatePerFrameShaderio
//   3. prePassFillsAndBind: upload TerrainBuilding, clear the build ranges
//   4. terrain_coarse_lod.comp.hlsl       coarse tile -> per-cell LOD pick
//      terrain_build_setup.comp.hlsl     (BUILD_SETUP_FINE_LOD)
//   5. terrain_fine_lod.comp.hlsl         per-fine-tile LOD + cluster slot reservation
//      terrain_build_setup.comp.hlsl     (BUILD_SETUP_QUAD_INSTANTIATE)
//   6. terrain_triangle_split.comp.hlsl   recursive tri split (optional)
//      terrain_quad_instantiate.comp.hlsl resolves quad instantiations
//      terrain_build_setup.comp.hlsl     (BUILD_SETUP_TRIANGLE_INSTANTIATE, with the split)
//      terrain_triangle_instantiate.comp.hlsl  (with the split)
//   7. cluster operation INSTANTIATE_CLUSTER_TEMPLATES
//      -> CLAS instantiation from the tessellation-table templates
//      terrain_blas_setup_insertion.comp.hlsl   BLAS slot setup
//   8. terrain_blas_clusters_insert.comp.hlsl   pack CLAS pointers per BLAS
//      terrain_build_setup.comp.hlsl    (BUILD_SETUP_STATS, no-split path only)
//   9. cluster operation BUILD_BLAS_FROM_CLAS    BLAS build
//   10. terrain_write_instances.comp.hlsl   write the instance records to the TLAS
//
// Without cluster support only steps 1-3 run.
void TerrainDx12::writeInstances(dx12::CommandList cmd, Resources& res, const InstanceUpdateInfo& info, dx12::ProfilerGpuTimer& profiler)
{
  // init() failed or returned early: there are no pipelines to bind.
  if(!m_initialized)
    return;

  // -------- Step 1: Tessellation rate adaptation --------
  applyTessellationRateAdaptation(info);

  // A hidden terrain only writes its instance removals (step 10). Freezing
  // takes effect once a build exists, so the instances never reference
  // BLASes that were never built.
  const bool clusters = m_clusters;
  const bool frozen       = m_freezeTessellation && m_blasBuilt;
  const bool doBuild      = clusters && info.enabled && (!frozen || !m_freezeDoesSkip);
  m_buildSkippedLastFrame = !doBuild;

  // DXFOREST_TERRAIN_STAGES=N (diagnostic) records only the first N of the
  // seven GPU stages below (steps 4-10); later stages are skipped.
  static const int stageLimit = [] {
    const char* value = std::getenv("DXFOREST_TERRAIN_STAGES");
    if(value == nullptr || value[0] == '\0')
      return 99;
    const int limit = std::atoi(value);
    LOGW("DXFOREST_TERRAIN_STAGES=%d: later terrain stages are skipped\n", limit);
    return limit;
  }();
  const auto stage = [&](int index) { return doBuild && index <= stageLimit; };

  if(doBuild && m_pixelsPerSegmentManual >= 1.0f)
  {
    m_pixelsPerSegment          = m_pixelsPerSegmentManual;
    m_buildingShaderio.tessRate = info.viewport.y / std::max(1.0f, m_pixelsPerSegmentManual);
  }
  // -------- Step 2: Per-frame shaderio update --------
  updatePerFrameShaderio(info);

  const uint32_t instanceCount = m_buildingShaderio.numInstances;

  // -------- Step 3: Pre-pass buffer fills + heap bind + push --------
  prePassFillsAndBind(cmd, res, info, doBuild, instanceCount);

  // -------- Steps 4-9: LOD, cluster instantiation, CLAS, BLAS clusters insert, BLAS build --------
  if(stage(1))
    dispatchCoarseLodPass(cmd, profiler);
  if(stage(2))
    dispatchFineLodPass(cmd, profiler);
  if(stage(3))
    dispatchClusterInstantiation(cmd, profiler);
  if(stage(4))
    dispatchClasAndBlasSetup(cmd, profiler);
  if(stage(5))
    dispatchBlasClustersInsert(cmd, profiler);
  if(stage(6))
  {
    dispatchBlasBuild(cmd, profiler, instanceCount);
    m_blasBuilt = true;
  }

  // -------- Step 10: TLAS instance writes --------
  if(clusters && 7 <= stageLimit)
  {
    dispatchTlasInstanceWrites(cmd, profiler, instanceCount);
  }

  dx12::cmdMemoryBarrier(cmd);
}

// Step 1: per-frame tessellation rate controller. Uses the previous frame's readback to keep
// fine_lod's vertex usage near targetGeneratedVertices: once usage leaves 60-90%, steps of at most
// 1% bring it back to 70-80%; x1.3 above 95% usage or on a fine-tile / cluster / split-stack / CLAS
// pool overflow. An overflow that persists at the coarsest rate
// is ignored until it stops. Skipped, camera included, while tessellation is frozen (after
// the first build).
void TerrainDx12::applyTessellationRateAdaptation(const InstanceUpdateInfo& info)
{
  if(m_freezeTessellation && m_blasBuilt)
    return;

  m_buildingShaderio.viewPos        = info.eyePosition;
  m_buildingShaderio.viewProjMatrix = info.viewProjMatrix;

  // A hidden or frozen terrain skips the build, so the readback that follows
  // holds no build counters: keep the rate for that frame.
  if(m_buildSkippedLastFrame)
  {
    const float pixelsPerSegment = m_pixelsPerSegmentManual >= 1.0f ? m_pixelsPerSegmentManual : m_pixelsPerSegment;
    m_buildingShaderio.tessRate  = info.viewport.y / std::max(1.0f, pixelsPerSegment);
    return;
  }

  render_shaderio::TerrainShaderOutput* rb = (render_shaderio::TerrainShaderOutput*)m_info.readbackHostBuffer.mapping;
  const float                           vertexUsage = float(rb->numGenVertices) / float(m_info.targetGeneratedVertices);
  // Fine tiles, clusters, split triangles and CLAS data past their pools are
  // dropped as holes in the terrain, so an overflow of any of them also
  // triggers the emergency step.
  const float fineTileUsage = float(rb->numFineTiles) / float(std::max(m_info.maxFineTiles, 1u));
  const float clusterUsage  = float(rb->numGenClusters) / float(std::max(m_info.maxGeneratedClusters, 1u));
  const float clasDataUsage = float(rb->numGenClasData) / (float(std::max(m_info.maxGeneratedClasMiB, 1u)) * 1048576.f);
  const float splitUsage =
      m_info.useTriangleSplitting ? float(rb->numSplitTriangles) / float(std::max(m_info.maxSplitTriangles, 1u)) : 0.f;
  const bool  poolOverflow  = std::max({fineTileUsage, clusterUsage, clasDataUsage, splitUsage}) > 1.0f;
  const bool  overflowStep  = poolOverflow && !m_poolOverflowAtInit && !m_poolOverflowAtCoarsest;
  if(!poolOverflow)
  {
    m_pixelsPerSegmentBeforeOverflow = 0.f;
    m_poolOverflowAtCoarsest         = false;
    m_coarsestOverflowFrames         = 0;
  }

  if(m_pixelsPerSegmentManual >= 1.0f)
  {
    m_pixelsPerSegment          = m_pixelsPerSegmentManual;
    m_buildingShaderio.tessRate = info.viewport.y / std::max(1.0f, m_pixelsPerSegmentManual);
  }
  else
  {
    // m_pixelsPerSegment sets how coarse the tessellation is (higher = coarser);
    // tessRate = viewport.y / m_pixelsPerSegment. Small additive steps keep fine_lod
    // vertex usage near the target without the geometry popping a large
    // multiplicative correction would cause.
    if(overflowStep && m_pixelsPerSegment >= 256.f)
    {
      // Still overflowing at the coarsest rate: restore the rate from before the
      // overflow and leave the remaining holes to the pool sizes. Two readbacks in
      // a row confirm it.
      if(++m_coarsestOverflowFrames >= 2)
      {
        LOGW("Terrain cluster pools overflow even at the coarsest tessellation; parts of the terrain have holes\n");
        m_poolOverflowAtCoarsest = true;
        if(m_pixelsPerSegmentBeforeOverflow > 0.f)
          m_pixelsPerSegment = m_pixelsPerSegmentBeforeOverflow;
      }
    }
    else if(vertexUsage > 0.95f || overflowStep)
    {
      if(overflowStep && m_pixelsPerSegmentBeforeOverflow == 0.f)
        m_pixelsPerSegmentBeforeOverflow = m_pixelsPerSegment;
      // Emergency reduction: proportional, but mild enough to avoid a one-frame
      // collapse of triangle density; capped like the additive step.
      m_pixelsPerSegment = std::min(m_pixelsPerSegment * 1.3f, 256.f);
    }
    else if(m_rateSettling || vertexUsage > 0.9f || vertexUsage < 0.6f)
    {
      // Every rate change re-tessellates the whole terrain, so the rate holds while usage
      // drifts within 60-90% and, once it leaves that band, settles back to 70-80% in a few
      // dozen frames: usage scales as 1 / pixelsPerSegment^2, at most 1% per frame.
      m_rateSettling = vertexUsage > 0.8f || vertexUsage < 0.7f;
      if(m_rateSettling)
        m_pixelsPerSegment = std::clamp(m_pixelsPerSegment * std::clamp(std::sqrt(vertexUsage / 0.75f), 0.99f, 1.01f), 1.f, 256.f);
    }

    m_buildingShaderio.tessRate = info.viewport.y / std::max(1.0f, m_pixelsPerSegment);
  }
}

// Step 2: copy every per-frame field of the InstanceUpdateInfo into the
// terrain shaderio struct that's about to be uploaded into the
// m_buildingBuffer. Touches no GPU state.
void TerrainDx12::updatePerFrameShaderio(const InstanceUpdateInfo& info)
{
  m_buildingShaderio.tlasInstanceDescriptors  = info.tlasInstanceDescriptors;
  m_buildingShaderio.useRegularTlas           = info.useRegularTlas ? 1 : 0;
  m_buildingShaderio.timeMs                       = info.timeMs;
  m_buildingShaderio.windEmitters             = info.windEmitters;
  m_buildingShaderio.windEmitterCount         = info.windEmitterCount;
  m_buildingShaderio.windVelocity             = info.windVelocity;
  m_buildingShaderio.windResolution           = info.windResolution;
  m_buildingShaderio.windGridSize                 = info.windGridSize;
  m_buildingShaderio.minEdgeLength            = m_minEdgeLength;
  m_buildingShaderio.writeInstances           = info.instanceWrites;
  m_buildingShaderio.writeInstancesCounterAddress = info.instanceWriteCountAddress;
  m_buildingShaderio.baseInstanceIndex        = m_info.baseInstanceIndex;
  m_buildingShaderio.hitGroupIndex            = shader_hit_groups::eClosestHitTerrain - shader_hit_groups::eClosestHit;
  m_buildingShaderio.uniqueInstanceIndex      = m_uniqueInstanceIndex;
  m_buildingShaderio.scene                    = info.scene->sceneBuffer.address;
  m_buildingShaderio.enabled                  = info.enabled ? 1 : 0;
  m_buildingShaderio.useGlobalPartition       = info.useGlobalPartition ? 1 : 0;
  m_buildingShaderio.stampMap                 = info.stampMap;
  m_buildingShaderio.stampMapSize             = info.stampMapSize;
  m_buildingShaderio.maxStampHeight           = info.maxStampHeight;
  m_buildingShaderio.terrainHeightScale       = info.terrain->maxHeight;
}

// Step 3: upload the freshly-updated building shaderio, clear the split-
// triangle stack + the per-instance BLAS-build-info ranges (only when a
// build is actually going to run this frame), bind the resource heaps,
// and push the initial TerrainShaderIO with buildSetup == 0.  The
// general memory barrier afterwards lets the next phase's compute shader
// observe the buffer fills.
//
// All per-dispatch state flows through `m_pushIO`: six buffer addresses,
// heap slots for the three images and two samplers, plus the
// buildSetup selector. The fills are dispatches that rebind the heaps and
// leave their own PSO bound, so the heap bind comes after them.
void TerrainDx12::prePassFillsAndBind(dx12::CommandList cmd, Resources& res, const InstanceUpdateInfo& info, bool doBuild, uint32_t instanceCount)
{
  dx12::cmdUpdateBuffer(cmd, *res.context, m_buildingBuffer, 0, sizeof(m_buildingShaderio), &m_buildingShaderio);
  if(doBuild)
  {
    if(m_info.useTriangleSplitting)
    {
      dx12::cmdFillBuffer(cmd, *res.context, m_splitBuffer, 0, m_splitBuffer.bufferSize, ~0u);
    }
    dx12::cmdFillBuffer(cmd, *res.context, m_dataBuffer, m_buildingShaderio.blasBuildInfos - m_dataBuffer.address,
                        sizeof(terrain_shaderio::BlasBuildInfo) * instanceCount, 0);
  }
  dx12::cmdMemoryBarrier(cmd);

  // Build the push struct. The buffer addresses are stable for the
  // lifetime of TerrainDx12 so they could be cached at init() time; rebuilding
  // every frame is cheap and keeps the shared bindless texture slot address fresh
  // when the scene grows; the cost is one struct copy.
  m_pushIO                             = {};
  m_pushIO.frameInfoAddress            = m_info.frameInfoBuffer.address;
  m_pushIO.tessTableAddress            = m_tessTable.m_ubo.address;
  m_pushIO.readbackAddress             = m_info.readbackDeviceBuffer.address;
  m_pushIO.geometriesAddress           = m_geometryBuffer.address;
  m_pushIO.buildingAddress             = m_buildingBuffer.address;
  m_pushIO.bindlessTextureSlotsAddress = info.bindlessTextureSlotsAddress;
  m_pushIO.bindlessTextureCount        = info.bindlessTextureCount;
  m_pushIO.heightMapTexSlot            = m_heightMapSlot;
  m_pushIO.heightMapSamplerSlot        = m_heightMapSamplerSlot;
  m_pushIO.materialMapTexSlot          = m_materialMapSlot;
  m_pushIO.materialMapSamplerSlot      = m_materialMapSamplerSlot;
  m_pushIO.waterSurfaceTexSlot         = m_waterSurfaceSlot;
  m_pushIO.buildSetup                  = 0;

  // Earlier passes may have changed the command-list descriptor state.
  // Re-bind the heaps before pushing TerrainShaderIO.
  if(res.resourceHeap != nullptr)
  {
    res.resourceHeap->cmdBind(cmd);
  }

  pushTerrainShaderIO(*res.context, cmd, m_pushIO);
}

// Step 4: coarse LOD per coarse-tile (terrain_coarse_lod.comp.hlsl), then
// the BUILD_SETUP_FINE_LOD setup pass which writes the indirect dispatch
// the next step consumes.
void TerrainDx12::dispatchCoarseLodPass(dx12::CommandList cmd, dx12::ProfilerGpuTimer& profiler)
{
  // FrameSection is a scope-guard RAII type that closes the GPU
  // profiler section in its destructor; the variable is intentionally
  // unused after construction.
  dx12::ProfilerGpuTimer::FrameSection timerSection = profiler.cmdFrameSection(cmd, "Coarse Lod");

  cmd->SetPipelineState(m_pipelines.computeCoarseLod.Get());

  cmd->Dispatch((m_geometryShaderio.coarseTileCount + terrain_shaderio::COARSE_BATCH_SIZE - 1) / terrain_shaderio::COARSE_BATCH_SIZE,
                1, 1);

  dx12::cmdMemoryBarrier(cmd);

  cmd->SetPipelineState(m_pipelines.computeBuildSetup.Get());

  m_pushIO.buildSetup = terrain_shaderio::BUILD_SETUP_FINE_LOD;
  pushTerrainShaderIO(*m_context, cmd, m_pushIO);
  cmd->Dispatch(1, 1, 1);

  dx12::cmdMemoryBarrier(cmd);
}

// Step 5: fine LOD pass (indirect dispatch over the per-fine-tile
// workitems written by BUILD_SETUP_FINE_LOD), then the
// BUILD_SETUP_QUAD_INSTANTIATE setup pass that emits the next indirect
// dispatch.
void TerrainDx12::dispatchFineLodPass(dx12::CommandList cmd, dx12::ProfilerGpuTimer& profiler)
{
  dx12::ProfilerGpuTimer::FrameSection timerSection = profiler.cmdFrameSection(cmd, "Fine Lod");

  cmd->SetPipelineState(m_pipelines.computeFineLod.Get());

  dx12::cmdDispatchIndirect(cmd, *m_context, m_buildingBuffer, offsetof(terrain_shaderio::TerrainBuilding, dispatchFineLod));

  dx12::cmdMemoryBarrier(cmd);

  cmd->SetPipelineState(m_pipelines.computeBuildSetup.Get());

  m_pushIO.buildSetup = terrain_shaderio::BUILD_SETUP_QUAD_INSTANTIATE;
  pushTerrainShaderIO(*m_context, cmd, m_pushIO);
  cmd->Dispatch(1, 1, 1);

  dx12::cmdMemoryBarrier(cmd);
}

// Step 6: cluster instantiation. Optionally runs the recursive triangle
// split first (terrain_triangle_split.comp.hlsl), always runs quad
// instantiate (indirect, written by step 5). When splitting is enabled,
// also runs BUILD_SETUP_TRIANGLE_INSTANTIATE + the triangle-instantiate
// dispatch so the next phase sees both quad and tri clusters.
void TerrainDx12::dispatchClusterInstantiation(dx12::CommandList cmd, dx12::ProfilerGpuTimer& profiler)
{
  {
    dx12::ProfilerGpuTimer::FrameSection timerSection =
        profiler.cmdFrameSection(cmd, m_info.useTriangleSplitting ? "Prep Quad Instantiate & Split" : "Prep Quad Instantiate");

    if(m_info.useTriangleSplitting)
    {
      cmd->SetPipelineState(m_pipelines.computeTriangleSplit.Get());

      cmd->Dispatch((std::max(m_persistentThreads, terrain_shaderio::TRIANGLE_SPLIT_WORKGROUP) + terrain_shaderio::TRIANGLE_SPLIT_WORKGROUP - 1)
                        / terrain_shaderio::TRIANGLE_SPLIT_WORKGROUP,
                    1, 1);
    }

    // No barrier after the split kernel: the split clusters take the indices from
    // quadClusterCount on, which quad instantiate does not touch.
    cmd->SetPipelineState(m_pipelines.computeQuadInstantiate.Get());

    dx12::cmdDispatchIndirect(cmd, *m_context, m_buildingBuffer, offsetof(terrain_shaderio::TerrainBuilding, dispatchQuadInstantiate));

    dx12::cmdMemoryBarrier(cmd);
  }

  if(m_info.useTriangleSplitting)
  {
    dx12::ProfilerGpuTimer::FrameSection timerSection = profiler.cmdFrameSection(cmd, "Prep Tri Instantiate");

    cmd->SetPipelineState(m_pipelines.computeBuildSetup.Get());

    m_pushIO.buildSetup = terrain_shaderio::BUILD_SETUP_TRIANGLE_INSTANTIATE;
    pushTerrainShaderIO(*m_context, cmd, m_pushIO);
    cmd->Dispatch(1, 1, 1);

    dx12::cmdMemoryBarrier(cmd);

    cmd->SetPipelineState(m_pipelines.computeTriangleInstantiate.Get());
    dx12::cmdDispatchIndirect(cmd, *m_context, m_buildingBuffer,
                              offsetof(terrain_shaderio::TerrainBuilding, dispatchTriangleInstantiate));

    dx12::cmdMemoryBarrier(cmd);
  }
}

// Step 7: CLAS instantiation through the INSTANTIATE_CLUSTER_TEMPLATES
// cluster operation (templates -> CLAS at the explicit destinations the
// shaders chose), then run terrain_blas_setup_insertion.comp.hlsl to
// allocate per-BLAS slots from those clusters.
void TerrainDx12::dispatchClasAndBlasSetup(dx12::CommandList cmd, dx12::ProfilerGpuTimer& profiler)
{
  dx12::ProfilerGpuTimer::FrameSection timerSection = profiler.cmdFrameSection(cmd, "Clas Instantiate / Build");

  // setup instantiation inputs
  dx12::ClusterOpInputs inputs = m_clusterTriangleInput;
  inputs.type                  = dx12::ClusterOpType::eInstantiateTemplates;
  inputs.mode                  = dx12::ClusterOpMode::eExplicitDestinations;
  inputs.maxArgCount           = m_info.maxGeneratedClusters;

  // The destination of every CLAS is the address the shaders wrote into
  // tempClusterAddresses; the argument count is the GPU cluster counter.
  dx12::ClusterOpBatch batch{};
  batch.resultAddresses     = gpuVaOf(m_dataBuffer, m_buildingShaderio.tempClusterAddresses);
  batch.resultAddressStride = sizeof(uint64_t);
  batch.args                = gpuVaOf(m_dataBuffer, m_buildingShaderio.tempInstantiations);
  batch.argStride           = sizeof(dx12::ClusterInstantiateArgs);
  batch.argCount     = m_buildingBuffer.gpuAddress + offsetof(terrain_shaderio::TerrainBuilding, genClusterCounter);
  batch.batchScratch = m_scratchBuffer.gpuAddress;

  m_clusterOps.cmdBuild(cmd, inputs, batch);

  cmd->SetPipelineState(m_pipelines.computeBlasSetup.Get());

  cmd->Dispatch(uint32_t(m_buildingShaderio.numInstances + terrain_shaderio::BLAS_BUILD_SETUP_WORKGROUP - 1)
                    / terrain_shaderio::BLAS_BUILD_SETUP_WORKGROUP,
                1, 1);

  dx12::cmdMemoryBarrier(cmd);
}

// Step 8: pack the per-cluster CLAS pointers into per-BLAS slots
// (terrain_blas_clusters_insert.comp.hlsl). On the no-split path the
// BUILD_SETUP_STATS pass runs here; on the split path
// BUILD_SETUP_TRIANGLE_INSTANTIATE wrote the same statistics in step 6.
void TerrainDx12::dispatchBlasClustersInsert(dx12::CommandList cmd, dx12::ProfilerGpuTimer& profiler)
{
  dx12::ProfilerGpuTimer::FrameSection timerSection = profiler.cmdFrameSection(cmd, "Insert");

  cmd->SetPipelineState(m_pipelines.computeBlasClustersInsert.Get());
  dx12::cmdDispatchIndirect(cmd, *m_context, m_buildingBuffer, offsetof(terrain_shaderio::TerrainBuilding, dispatchBlasTempInsert));

  if(!m_info.useTriangleSplitting)
  {
    cmd->SetPipelineState(m_pipelines.computeBuildSetup.Get());
    m_pushIO.buildSetup = terrain_shaderio::BUILD_SETUP_STATS;
    pushTerrainShaderIO(*m_context, cmd, m_pushIO);
    cmd->Dispatch(1, 1, 1);
  }

  dx12::cmdMemoryBarrier(cmd);
}

// Step 9: implicit-mode BLAS build over the packed per-instance cluster
// arrays. Outputs the BLAS addresses, consumed by the TLAS instance writer in
// step 10, and their sizes.
void TerrainDx12::dispatchBlasBuild(dx12::CommandList cmd, dx12::ProfilerGpuTimer& profiler, uint32_t instanceCount)
{
  dx12::ProfilerGpuTimer::FrameSection timerSection = profiler.cmdFrameSection(cmd, "Blas Build");

  // setup blas inputs
  dx12::ClusterOpInputs inputs = m_clusterBlasInput;
  inputs.type                  = dx12::ClusterOpType::eBuildBlasFromClas;
  inputs.mode                  = dx12::ClusterOpMode::eImplicitDestinations;
  inputs.maxArgCount           = instanceCount;
  inputs.flags                 = D3D12_RTAS_OPERATION_FLAG_NONE;

  dx12::ClusterOpBatch batch{};
  // we feed the generated blas addresses directly into the ray instances
  batch.resultAddresses     = gpuVaOf(m_dataBuffer, m_buildingShaderio.blasBuildAddresses);
  batch.resultAddressStride = sizeof(uint64_t);
  batch.resultSizes         = gpuVaOf(m_dataBuffer, m_buildingShaderio.blasBuildSizes);
  batch.resultSizeStride    = sizeof(uint64_t);
  batch.args                = gpuVaOf(m_dataBuffer, m_buildingShaderio.blasBuildInfos);
  batch.argStride           = sizeof(dx12::ClusterBlasArgs);

  // The argument count is the number of BLAS build records, i.e. numInstances.
  // `blasClusterCounter` tracks the total number of cluster references allocated
  // across all BLASes (for address offsets), not the number of BLAS records;
  // using it here can drive out-of-bounds argument reads.
  batch.argCount = m_buildingBuffer.gpuAddress + offsetof(terrain_shaderio::TerrainBuilding, numInstances);

  // in implicit mode we provide one big chunk from which outputs are sub-allocated
  batch.batchResult  = m_blasDataBuffer.gpuAddress;
  batch.batchScratch = m_scratchBuffer.gpuAddress;

  m_clusterOps.cmdBuild(cmd, inputs, batch);

  dx12::cmdMemoryBarrier(cmd);
}

// Step 10: TLAS / PTLAS instance writer, one instance per terrain BLAS. Always
// runs even when build is frozen so the TLAS rebuild path can pick up updated
// per-frame state.
void TerrainDx12::dispatchTlasInstanceWrites(dx12::CommandList cmd, dx12::ProfilerGpuTimer& profiler, uint32_t instanceCount)
{
  dx12::ProfilerGpuTimer::FrameSection timerSection = profiler.cmdFrameSection(cmd, "Instance writes");

  cmd->SetPipelineState(m_pipelines.computeWriteInstances.Get());
  cmd->Dispatch((instanceCount + terrain_shaderio::TERRAIN_INSTANCES_WORKGROUP - 1) / terrain_shaderio::TERRAIN_INSTANCES_WORKGROUP,
                1, 1);
}

void TerrainDx12::onUIRender()
{
  if(ImGui::CollapsingHeader("Terrain"))
  {
    if(!m_clusters)
    {
      ImGui::TextUnformatted("Terrain clusters are unavailable (no device support, or DXFOREST_NO_TERRAIN).");
      return;
    }
    render_shaderio::TerrainShaderOutput* rb = (render_shaderio::TerrainShaderOutput*)m_info.readbackHostBuffer.mapping;
    ImGui::Checkbox("Skip build on freeze", &m_freezeDoesSkip);
    ImGui::SetItemTooltip("With \"Freeze terrain LOD\" on, skip the terrain rebuild\n(off: rebuild every frame from the frozen camera, for timing)");
    ImGui::Text("Fine tiles %.1f%% - %u/%u", 100.f * float(rb->numFineTiles) / float(m_info.maxFineTiles),
                rb->numFineTiles, m_info.maxFineTiles);
    if(m_info.useTriangleSplitting)
    {
      ImGui::Text("Split triangles %.1f%% - %u/%u", 100.f * float(rb->numSplitTriangles) / float(m_info.maxSplitTriangles),
                  rb->numSplitTriangles, m_info.maxSplitTriangles);
    }
    ImGui::Text("Quad clusters %u", rb->numActualClusters - rb->numTriangleClusters);
    ImGui::Text("Triangle clusters %u", rb->numTriangleClusters);
    ImGui::Text("Generated vertices %.1f%% (target) %.1f%% (max) - %u/%u",
                100.f * float(rb->numGenVertices) / float(m_info.targetGeneratedVertices),
                100.f * float(rb->numGenVertices) / float(m_info.maxGeneratedVertices), rb->numGenVertices,
                m_info.maxGeneratedVertices);
    ImGui::Text("Generated clusters %.1f%% - %u/%u", 100.f * float(rb->numGenClusters) / float(m_info.maxGeneratedClusters),
                rb->numGenClusters, m_info.maxGeneratedClusters);
    ImGui::Text("CLAS data %.1f%% - %u / %u MiB",
                100.f * float(rb->numGenClasData) / (float(1024 * 1024) * float(m_info.maxGeneratedClasMiB)),
                uint32_t(rb->numGenClasData / (1024 * 1024)), m_info.maxGeneratedClasMiB);

    ImGui::Separator();

    ImGui::Text("Pixels per segment: %.2f (higher is coarser)", m_pixelsPerSegment);
    float minEdgeCm = m_minEdgeLength * 100.0f;
    if(ImGui::SliderFloat("Min edge (cm)", &minEdgeCm, 1.0f, 50.0f, "%.1f"))
      m_minEdgeLength = minEdgeCm * 0.01f;
    ImGui::SliderFloat("Pixels per segment override (< 1 = auto)", &m_pixelsPerSegmentManual, 0.0f, 64.0f, "%.1f");

    ImGui::SliderInt("Target vertices", (int32_t*)&m_info.targetGeneratedVertices, std::min(1u << 16, m_info.maxGeneratedVertices),
                     m_info.maxGeneratedVertices, "%d vertices", ImGuiSliderFlags_AlwaysClamp);

    if(m_info.useTriangleSplitting)
    {
      // Clamped so the split dispatch stays within the guaranteed 65535 thread groups.
      const int32_t maxThreads = int32_t(65535u * terrain_shaderio::TRIANGLE_SPLIT_WORKGROUP);
      int32_t       value      = int32_t(m_persistentThreads);
      if(ImGui::InputInt("Split persistent threads", &value, 256, 512, 0)
         && (ImGui::IsItemDeactivatedAfterEdit() || ImGui::IsItemClicked()))
      {
        m_persistentThreads = uint32_t(std::clamp(value, int32_t(terrain_shaderio::TRIANGLE_SPLIT_WORKGROUP), maxThreads));
      }
      ImGui::SetItemTooltip("Threads of the persistent triangle-split kernel");
    }
  }
}

bool TerrainDx12::initPipelines(Resources& res)
{
  nvutils::ScopedTimer st("Compiling terrain pipelines");

  const std::vector<dx12::ShaderDefine> defines = {
      {"TESS_USE_TRIANGLE_SPLITTING", fmt::format("{}", m_info.useTriangleSplitting ? 1 : 0)},
      {"TESS_QUANTIZED_BOX", fmt::format("{}", m_info.useQuantizedBox ? 1 : 0)},
      {"MAX_SPLIT_TRIANGLES", fmt::format("{}", m_info.maxSplitTriangles)},
      {"MAX_FINE_TILES", fmt::format("{}", m_info.maxFineTiles)},
      {"MAX_GENERATED_CLUSTER_DATA", fmt::format("{}", m_info.maxGeneratedClasMiB * 1024 * 1024)},
      {"MAX_GENERATED_CLUSTERS", fmt::format("{}", m_info.maxGeneratedClusters)},
      {"MAX_GENERATED_VERTICES", fmt::format("{}", m_info.maxGeneratedVertices)},
  };

  // One row per terrain kernel: source file, compiled blob, pipeline
  // and the name used in error messages. The two triangle kernels are only
  // built when splitting is enabled. The table drives both the parallel
  // compile and the pipeline creation below, in this order.
  struct PipelineEntry
  {
    const char*                        path;
    dx12::ShaderBlob&                  module;
    dx12::ComPtr<ID3D12PipelineState>& pipeline;
    const char*                        name;
    bool                               enabled;
  };
  const bool          split     = m_info.useTriangleSplitting;
  const PipelineEntry entries[] = {
      {"terrain/terrain_blas_clusters_insert.comp.hlsl", m_shaders.computeBlasClustersInsert,
       m_pipelines.computeBlasClustersInsert, "blas clusters insert", true},
      {"terrain/terrain_blas_setup_insertion.comp.hlsl", m_shaders.computeBlasSetup, m_pipelines.computeBlasSetup, "blas setup", true},
      {"terrain/terrain_build_setup.comp.hlsl", m_shaders.computeBuildSetup, m_pipelines.computeBuildSetup, "build setup", true},
      {"terrain/terrain_fine_lod.comp.hlsl", m_shaders.computeFineLod, m_pipelines.computeFineLod, "fine lod", true},
      {"terrain/terrain_coarse_lod.comp.hlsl", m_shaders.computeCoarseLod, m_pipelines.computeCoarseLod, "coarse lod", true},
      {"terrain/terrain_quad_instantiate.comp.hlsl", m_shaders.computeQuadInstantiate,
       m_pipelines.computeQuadInstantiate, "quad instantiate", true},
      {"terrain/terrain_triangle_instantiate.comp.hlsl", m_shaders.computeTriangleInstantiate,
       m_pipelines.computeTriangleInstantiate, "triangle instantiate", split},
      {"terrain/terrain_triangle_split.comp.hlsl", m_shaders.computeTriangleSplit, m_pipelines.computeTriangleSplit,
       "triangle split", split},
      {"terrain/terrain_write_instances.comp.hlsl", m_shaders.computeWriteInstances, m_pipelines.computeWriteInstances,
       "write instances", true},
  };

  {
    std::vector<std::thread> compileThreads;
    scene::WorkerExceptions  errors;
    {
      scene::JoinThreadsOnExit joinGuard(compileThreads);
      for(const PipelineEntry& entry : entries)
      {
        if(!entry.enabled)
          continue;
        compileThreads.emplace_back([&res, &defines, &entry, &errors] {
          errors.run([&]() { entry.module = res.compileShader(entry.path, "cs_6_6", "main", defines); });
        });
      }
    }
    errors.rethrowFirst();
  }

  if(!res.verifyShaders(m_shaders))
  {
    LOGE("Terrain shader compilation failed; see the compiler output above.\n");
    return false;
  }

  // Compute pipelines on the global root signature: state arrives through
  // the descriptor heaps and the push data.
  bool ok = true;
  for(const PipelineEntry& entry : entries)
  {
    if(!entry.enabled)
      continue;
    entry.pipeline = res.createComputePipeline(entry.module, entry.name);
    if(entry.pipeline == nullptr)
    {
      LOGE("Terrain pipeline '%s' could not be created\n", entry.name);
      ok = false;
    }
  }

  return ok;
}

void TerrainDx12::deinitPipelines(Resources& res)
{
  res.destroyPipelines(m_pipelines);
}

bool TerrainDx12::reinitPipelines(Resources& res)
{
  // Build the new set first: a shader edit that fails to compile keeps the
  // previous pipelines bound instead of leaving null handles for the next frame.
  Pipelines previous = m_pipelines;
  m_pipelines        = {};
  if(!initPipelines(res))
  {
    res.destroyPipelines(m_pipelines);
    m_pipelines = previous;
    return false;
  }
  // The previous set may still be executing.
  res.context->waitIdle();
  res.destroyPipelines(previous);
  return true;
}

void TerrainDx12::initGeneratedClas(const InitInfo& info)
{
  m_clusterTriangleInput             = {};
  m_clusterTriangleInput.type        = dx12::ClusterOpType::eInstantiateTemplates;
  m_clusterTriangleInput.mode        = dx12::ClusterOpMode::eImplicitDestinations;
  m_clusterTriangleInput.maxArgCount = info.maxGeneratedClusters;
  m_clusterTriangleInput.flags       = kTerrainInstantiateFlags;
  m_clusterTriangleInput.limits.MaxUniqueGeometryIndexAndFlagsCountPerCluster = 1;
  m_clusterTriangleInput.limits.MaxGeometryIndexValue                         = 0;
  m_clusterTriangleInput.minPositionTruncateBitCount                          = info.minPositionTruncateBitCount;
  m_clusterTriangleInput.vertexFormat                                         = D3D12_VERTEX_FORMAT_FLOAT32_3;
  m_clusterTriangleInput.limits.MaxTriangleCountPerCluster                    = m_tessTable.m_maxTriangles;
  m_clusterTriangleInput.limits.MaxUniqueVertexIndexCountPerCluster           = m_tessTable.m_maxVertices;
  m_clusterTriangleInput.limits.MaxSumOfUniqueVertexIndexCounts               = info.maxGeneratedVertices;
  m_clusterTriangleInput.limits.MaxTotalTriangleCount = m_maxTotalClusters * m_clusterTriangleInput.limits.MaxTriangleCountPerCluster;

  // Templated instantiation: clusters built from the tessellation table templates,
  // sized large enough to fit any visible terrain cluster.  dispatchClasAndBlasSetup
  // instantiates at explicit destinations, the only CLAS operation that uses
  // m_scratchBuffer.
  {
    dx12::ClusterOpInputs inputs     = m_clusterTriangleInput;
    inputs.type                      = dx12::ClusterOpType::eInstantiateTemplates;
    inputs.mode                      = dx12::ClusterOpMode::eExplicitDestinations;
    const dx12::ClusterOpSizes sizes = m_clusterOps.getBuildSizes(inputs);
    m_scratchSize                    = std::max<uint64_t>(m_scratchSize, sizes.scratchSize);
  }
}

void TerrainDx12::initGeneratedBlas(const InitInfo& info)
{
  uint32_t numInstances = m_geometryShaderio.instanceCount.x * m_geometryShaderio.instanceCount.y;

  m_clusterBlasInput                    = {};
  m_clusterBlasInput.type               = dx12::ClusterOpType::eBuildBlasFromClas;
  m_clusterBlasInput.mode               = dx12::ClusterOpMode::eImplicitDestinations;
  m_clusterBlasInput.maxArgCount        = numInstances;
  m_clusterBlasInput.maxClasCountPerArg = m_info.maxGeneratedClusters;
  m_clusterBlasInput.maxTotalClasCount  = m_maxTotalClusters;

  const dx12::ClusterOpSizes sizes = m_clusterOps.getBuildSizes(m_clusterBlasInput);
  m_scratchSize                    = std::max<uint64_t>(m_scratchSize, sizes.scratchSize);

  m_blasDataSize = sizes.resultSize;
}

// Computes the static, per-terrain shader I/O header (`TerrainGeometry`):
// tile counts, world<->grid<->texture transforms, and the BLAS instance grid.
// Also reserves the TLAS slots for terrain instances on the scene side when
// cluster acceleration structures are available.
void TerrainDx12::initGeometry(Resources& res, const InitInfo& info, SceneDx12& scene)
{
  m_geometryShaderio = {};

  m_geometryShaderio.tileCount = terraingen::computeTerrainTileCount(*m_terrain, info.coarseTileStride);

  uint32_t coarseCount               = m_geometryShaderio.tileCount.x * m_geometryShaderio.tileCount.y;
  m_geometryShaderio.coarseTileCount = coarseCount;

  m_geometryShaderio.instanceStride = glm::uvec2(m_info.blasStride, m_info.blasStride);
  m_geometryShaderio.instanceCount = (m_geometryShaderio.tileCount + m_info.blasStride - 1u) / m_geometryShaderio.instanceStride;

  m_geometryShaderio.instanceOffset = glm::vec2(-m_terrain->size.x * 0.5f, -m_terrain->size.y * 0.5f);

  m_geometryShaderio.gridResolution = (m_geometryShaderio.tileCount * terraingen::TILE_SIZE);

  m_geometryShaderio.gridToPhysical =
      glm::vec2(float(double(m_terrain->size.x) / double(m_geometryShaderio.gridResolution.x)),
                float(double(m_terrain->size.y) / double(m_geometryShaderio.gridResolution.y)));

  m_geometryShaderio.gridToTexture = glm::vec2(float(double(1) / double(m_geometryShaderio.gridResolution.x)),
                                               float(double(1) / double(m_geometryShaderio.gridResolution.y)));

  m_geometryShaderio.physicalToTexture =
      glm::vec2(float(double(1) / double(m_terrain->size.x)), float(double(1) / double(m_terrain->size.y)));
  m_geometryShaderio.heightScale       = m_terrain->maxHeight;
  m_geometryShaderio.materialBaseIndex = m_materialBaseIndex;

  m_geometryShaderio.boxScale = glm::vec3(m_terrain->size.x, m_terrain->maxHeight, m_terrain->size.y) * 2.0f;
  m_geometryShaderio.invBoxScale = glm::vec3(0.5f) / glm::vec3(m_terrain->size.x, m_terrain->maxHeight, m_terrain->size.y);

  // The terrain compute pipelines reach this buffer through the address in
  // their push data (TerrainShaderIO::geometriesAddress) and the RT pipeline
  // through sceneData.terrainGeometries.
  NVDX12_CHECK(res.allocator->createBuffer(m_geometryBuffer, sizeof(terrain_shaderio::TerrainGeometry)));
  dx12::setDebugName(m_geometryBuffer.buffer.Get(), "Terrain geometry");

  res.memoryTracker.addResource("Terrain static", {MemoryTracker::eDeviceBuffer, m_geometryBuffer.bufferSize});

  res.simpleUploadBuffer(m_geometryBuffer, &m_geometryShaderio);

  m_uniqueInstanceIndex = 0;
  if(m_clusters)
  {
    uint32_t instanceCount = m_geometryShaderio.instanceCount.x * m_geometryShaderio.instanceCount.y;
    // add instances
    m_uniqueInstanceIndex = scene.reserveInstanceIds(instanceCount);
    for(uint32_t i = 0; i < instanceCount; i++)
    {
      scene.instances.push_back({0, m_materialBaseIndex});
    }
  }
}
