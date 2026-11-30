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

// forest_dx12_accel.cpp --- BLAS / OMM array construction and OMM bake
// orchestration for ForestDx12.  Every ommlod_* call of the OMM bake lives in
// this TU, except the bake-context create / destroy in forest_dx12_pipelines.cpp.
//
// Helpers defined here (all members of ForestDx12 unless noted):
//   - allocateElementScratch          : one shared scratch buffer, sized for the largest build
//   - fillAccelerationStructureBuildData / createElementAccelerationStructures
//   - createOpacityMicromapBuffer     : OMM array build (DXR 1.2)
//   - buildOmmDescsForGeometry        : ommlod_OmmDesc construction (static)
//   - generateOpacityMicromapData     : thin orchestrator over the OMM bake
//                                       phase helpers below
//   - prepareOmmAllocatorBuffers, appendMicromapGeometryBakeInputs,
//     buildOmmBakeTlas, uploadOmmBakeParams, dispatchOmmBakePasses,
//     finalizeOmmBakeAndReadback     : phase helpers driving one bake call
//   - uploadOpacityMicromapDesc / uploadElementGeometries
//   - readOmmData / writeOmmData      : disk cache
//   - trackGeometryMemory / discardBakingGeometry
//
// Cross-TU helpers this file relies on:
//   - convertGeometryAOStoSOA                   : forest_dx12.cpp
//   - buildGeometryTriangleClusters / buildGeometryClusterBlas :
//                                              forest_dx12_clusters.cpp
//   - ForestDx12::init orchestration            : forest_dx12_init.cpp
//
// Invariants:
//   - Every ommlod_* call that can fail is checked; failures propagate by
//     returning false (caller logs and aborts forest init).
//   - On a bake, m_ommSparseDataBuffer is only sized after a non-zero readback from
//     ommDataAllocator; a zero readback is treated as an allocator failure
//     (a 0-byte buffer would crash downstream shader-address dereferences
//     without a recoverable error).
//   - buildOmmDescsForGeometry is the only place that builds ommlod_OmmDesc.
//   - Per-geometry modelRadius comes from ommlod_computeBakeInstances and is
//     threaded into ommlod_fillOmmBakeParams; never hard-coded.
//   - Addresses handed to the D3D12 API (BLAS inputs, OMM array inputs, TLAS
//     instance records) are GPU virtual addresses; addresses the bake kernel
//     dereferences are shader addresses (docs/DX12_PORTING_GUIDE.md section 2).

#include <cstring>
#include "forest_dx12.hpp"
#include "forest_lod_config.h"
#include "accel_buildinfo.hpp"
#include "resources.hpp"
#include "scene_dx12.hpp"
#include "forest_generator.hpp"
#include "shaders/forest/forest_shaderio.h"
#include "shaders/terrain/stamp_utils.h"
#include "scene.hpp"
#include "cache_stream.hpp"
#include <ommlod.h>
#include <ommlod_gpu_types.h>
#include <ommlod_dx12.h>
#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"
#include <cassert>
#include <fstream>
#include <filesystem>
#include "shaders/scene/scene_shaderio.h"

// The HLSL readers of the sparse OMM records (shaders/scene/scene_shaderio.h)
// mirror the bake shader's packing constants; keep the two in lock step.
static_assert(scene_shaderio::OMM_SPARSE_NORMAL_BITS == OMMLOD_SPARSE_NORMAL_BITS);
static_assert(scene_shaderio::OMM_SPARSE_NORMAL_MASK == OMMLOD_SPARSE_NORMAL_MASK);
static_assert(scene_shaderio::OMM_SPARSE_MATERIAL_SHIFT == OMMLOD_SPARSE_MATERIAL_SHIFT);
static_assert(scene_shaderio::OMM_SPARSE_UV_MASK == OMMLOD_SPARSE_UV_MASK);
static_assert(scene_shaderio::OMM_SPARSE_UV_V_SHIFT == OMMLOD_SPARSE_UV_V_SHIFT);
static_assert(scene_shaderio::OMM_SPARSE_AO_MASK == OMMLOD_SPARSE_AO_MASK);
static_assert(scene_shaderio::OMM_SPARSE_AO_SHIFT == OMMLOD_SPARSE_AO_SHIFT);
static_assert(scene_shaderio::OMM_SPARSE_AO_SCALE == OMMLOD_SPARSE_AO_SCALE);
// stamp_utils.h decodes plant materials (materialIndex <= -STAMP_MATERIAL_ID_FIRST)
// from the boundary ommlod encodes micromap materials down from.
static_assert(OMMLOD_OMM_MATERIAL_MICROMAP_BASE == uint32_t(-int32_t(STAMP_MATERIAL_ID_FIRST)));
// Kept triangles carry ommlod's opaque index straight into the D3D12 index
// buffer, and the HLSL sparse readers index the buffers ommlod sizes.
static_assert(OMMLOD_OMM_INDEX_FULLY_OPAQUE == uint32_t(D3D12_RAYTRACING_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_OPAQUE));
static_assert(sizeof(scene_shaderio::OmmSparseData) == sizeof(ommlod_GpuOmmSparseData));
static_assert(sizeof(scene_shaderio::OmmSparseBlock) == sizeof(ommlod_GpuOmmSparseBlock));

// Histogram size for the OMM array build: one bucket per subdivision level the
// OC1 2-state opacity micromap format allows, 0 .. 12. Distinct from
// OMMLOD_BAKE_HISTOGRAM_SIZE (14), the bake library's own array bound.
static constexpr uint32_t kMaxOmm2StateSubdivisionLevel = D3D12_RAYTRACING_OPACITY_MICROMAP_OC1_MAX_SUBDIVISION_LEVEL;
static_assert(OMMLOD_MAX_SUBDIVISION_LEVEL <= kMaxOmm2StateSubdivisionLevel);

// ommlod bakes a front and a back target (and params entry) per OMM, interleaved.
static constexpr size_t kOmmBakeFaceCount = 2;
// Bake-space offset between consecutive micromap geometries in the bake TLAS;
// ommlod requires at least 1 + 2 * modelRadius (5 for its radius of 2).
static constexpr float    kOmmBakeInstanceSpacing       = 8.f;
static constexpr uint32_t kOmmSubdivisionLevelCount     = kMaxOmm2StateSubdivisionLevel + 1u;

static D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY makeOmmHistogramEntry(uint32_t subdivisionLevel)
{
  D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY entry{};
  entry.Count            = 0;
  entry.SubdivisionLevel = subdivisionLevel;
  entry.Format           = D3D12_RAYTRACING_OPACITY_MICROMAP_FORMAT_OC1_2_STATE;
  return entry;
}

void ForestDx12::allocateElementScratch(Resources&                   res,
                                        const std::vector<uint32_t>& ommGeometryIndices,
                                        const std::vector<uint32_t>& regularGeometryIndices)
{
  if(ommGeometryIndices.empty() && regularGeometryIndices.empty())
  {
    return;
  }
  size_t maxScratchSize = 0;

  {
    AccelerationStructureBuildData blasBuildData;
    fillAccelerationStructureBuildData(res, blasBuildData, ommGeometryIndices);
    maxScratchSize = std::max(maxScratchSize, size_t(blasBuildData.maxScratchSize));
  }

  {
    AccelerationStructureBuildData blasBuildData;
    fillAccelerationStructureBuildData(res, blasBuildData, regularGeometryIndices);
    maxScratchSize = std::max(maxScratchSize, size_t(blasBuildData.maxScratchSize));
  }

  NVDX12_CHECK(res.allocator->createBuffer(m_elementScratchBuffer, maxScratchSize));
  dx12::setDebugName(m_elementScratchBuffer.buffer.Get(), "Forest element BLAS scratch");
  // Released once the last element BLAS is built (runOpacityMicromapBaking).
  res.memoryTracker.addResource("Plant element BLAS scratch", {MemoryTracker::eDeviceBuffer, maxScratchSize});
}

void ForestDx12::fillAccelerationStructureBuildData(Resources&                      res,
                                                    AccelerationStructureBuildData& blasBuildData,
                                                    const std::vector<uint32_t>&    geometryIndices)
{
  size_t geometryCount = geometryIndices.size();

  // BLAS - Storing each primitive in a geometry
  blasBuildData.blasBuildData.reserve(geometryCount);

  // Get the build information for all the BLAS
  uint64_t maxScratchSize = 0;
  for(uint32_t p_idx : geometryIndices)
  {
    dx12::AccelerationStructureBuildData& data = blasBuildData.blasBuildData.emplace_back();
    data.asType                                = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;

    const D3D12_RAYTRACING_GEOMETRY_DESC geometry =
        primitiveToGeometry(m_forest->geometries[p_idx], m_elementGeometries[p_idx].positions.gpuAddress,
                            m_elementGeometries[p_idx].triangles.gpuAddress);

    MicromapUsageRange ommRange = m_geometryOpacityMicromapUsageRanges[p_idx];
    if(ommRange.count)
    {
      // OMM_TRIANGLES geometry: the per-triangle uint32 OMM indices (special
      // indices included) select entries of the shared OMM array.  addOmmGeometry
      // keeps its own copy of the linkage.
      const D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC micromapInfo =
          dx12::makeOmmLinkage(m_ommArray.gpuAddress, m_elementGeometries[p_idx].perTriangleOmmIndex.gpuAddress,
                               sizeof(uint32_t), DXGI_FORMAT_R32_UINT);
      data.addOmmGeometry(geometry.Triangles, micromapInfo, geometry.Flags);
    }
    else
    {
      data.addGeometry(geometry);
    }

    // With Shader Model 6.10 the hit shaders fetch vertex positions from the BLAS
    // (USE_TRIFETCH), which needs ALLOW_DATA_ACCESS; otherwise they read the
    // position buffers, which then stay alive (freeBakingResiduals).
    const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS flags =
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_MINIMIZE_MEMORY | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION
        | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE
        | (res.context->features().shaderModel610 ? D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_DATA_ACCESS :
                                                 D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE);

    const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO& sizeInfo = data.finalizeGeometry(res.context->device(), flags);
    maxScratchSize = std::max(maxScratchSize, sizeInfo.ScratchDataSizeInBytes);
  }

  blasBuildData.maxScratchSize = maxScratchSize;
}

void ForestDx12::createElementAccelerationStructures(dx12::CommandList cmd, Resources& res, const std::vector<uint32_t>& geometryIndices)
{
  AccelerationStructureBuildData blasBuildData;
  fillAccelerationStructureBuildData(res, blasBuildData, geometryIndices);

  // Create the acceleration structures
  {
    for(uint32_t gi = 0; gi < geometryIndices.size(); ++gi)
    {
      dx12::AccelerationStructureBuildData& data  = blasBuildData.blasBuildData[gi];
      uint32_t                              p_idx = geometryIndices[gi];

      CompactableAccel& accel = m_elementAccelerationStructures[p_idx];
      NVDX12_CHECK(res.allocator->createAcceleration(accel.original, data.makeCreateInfo()));
      dx12::setDebugName(accel.original.buffer.buffer.Get(), "Plant element BLAS");
      data.cmdBuildAccelerationStructure(cmd, accel.original.gpuAddress, m_elementScratchBuffer.gpuAddress);

      if(m_forest->geometries[p_idx].geometryKind == forestgen::eGeometryTriangle
         || m_forest->geometries[p_idx].geometryKind == forestgen::eGeometryHero)
      {
        accel.memTrackerName = std::format("Plant element BLAS LOD {}/Geo LOD {}", m_forest->geometries[p_idx].lod,
                                           m_forest->geometries[p_idx].geometryLod);
        accel.resourceCategory =
            (m_forest->geometries[p_idx].lod == 0) ? MemoryTracker::eCategoryLod0 : MemoryTracker::eCategoryLod1AndAbove;
      }
      // The builds share m_elementScratchBuffer.
      dx12::cmdMemoryBarrier(cmd);
    }
  }
}

void ForestDx12::createOpacityMicromapBuffer(dx12::CommandList cmd, Resources& res)
{
  if(!m_opacityMicromapDescs.empty())
  {
    // One histogram entry per subdivision level in use.
    std::vector<D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY> usage(kOmmSubdivisionLevelCount);
    for(uint32_t subdivisionLevel = 0; subdivisionLevel < kOmmSubdivisionLevelCount; subdivisionLevel++)
      usage[subdivisionLevel] = makeOmmHistogramEntry(subdivisionLevel);
    for(const D3D12_RAYTRACING_OPACITY_MICROMAP_DESC& desc : m_opacityMicromapDescs)
    {
      usage[desc.SubdivisionLevel].Count++;
    }

    dx12::OpacityMicromapBuildData buildData;
    for(const D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY& entry : usage)
    {
      if(entry.Count)
        buildData.histogram.push_back(entry);
    }
    buildData.setInputs(m_ommData.gpuAddress, m_ommDescs.gpuAddress, sizeof(D3D12_RAYTRACING_OPACITY_MICROMAP_DESC));

    const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO& sizeInfo =
        buildData.finalize(res.context->device(), D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE);

    // Create the scratch buffer
    NVDX12_CHECK(res.allocator->createBuffer(m_ommScratchBuffer, sizeInfo.ScratchDataSizeInBytes));
    dx12::setDebugName(m_ommScratchBuffer.buffer.Get(), "OMM scratch buffer");
    res.memoryTracker.addResource("OMM scratch buffer", {MemoryTracker::eDeviceBuffer, sizeInfo.ScratchDataSizeInBytes,
                                                         MemoryTracker::eCategoryOmm});

    // Create the OMM array storage
    NVDX12_CHECK(res.allocator->createAcceleration(m_ommArray, {.type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_ARRAY,
                                                                .size = sizeInfo.ResultDataMaxSizeInBytes}));
    dx12::setDebugName(m_ommArray.buffer.buffer.Get(), "OMM storage");
    res.memoryTracker.addResource("OMM storage", {MemoryTracker::eDeviceBuffer, sizeInfo.ResultDataMaxSizeInBytes,
                                                  MemoryTracker::eCategoryOmm});

    buildData.cmdBuild(cmd, m_ommArray.gpuAddress, m_ommScratchBuffer.gpuAddress);
    dx12::cmdMemoryBarrier(cmd);

  }
}

// Fill ommlod_OmmDesc[] from the app's micromap geometry; shared by the
// bake-TLAS setup (appendMicromapGeometryBakeInputs) and uploadOmmBakeParams.
static void buildOmmDescsForGeometry(std::vector<ommlod_OmmDesc>&                               out,
                                     const forestgen::PlantOpacityMicroMapGeometry&             micromapGeometry,
                                     const std::vector<forestgen::PlantOpacityMicroMap>&        micromap,
                                     const std::vector<ForestDx12::MicromapWriteInfo>&          microMapInfo,
                                     const std::vector<D3D12_RAYTRACING_OPACITY_MICROMAP_DESC>& opacityMicromapDescs,
                                     uint32_t                                                   baseMaterialIndex)
{
  size_t numMicromaps = micromapGeometry.micromaps.size();
  out.resize(numMicromaps);
  for(size_t si = 0; si < numMicromaps; ++si)
  {
    uint32_t                                      microMapIndex = micromapGeometry.micromaps[si];
    const forestgen::PlantOpacityMicroMap&        ommSrc        = micromap[microMapIndex];
    const ForestDx12::MicromapWriteInfo&          ommInfo       = microMapInfo[microMapIndex];
    const D3D12_RAYTRACING_OPACITY_MICROMAP_DESC& ommDesc       = opacityMicromapDescs[microMapIndex];

    out[si].subdivisionLevel         = ommInfo.subdivisionLevel;
    out[si].micromapSubdivisionLevel = ommDesc.SubdivisionLevel;
    out[si].groupIndex               = ommInfo.group;
    out[si].baseMaterialIndex        = ommInfo.baseMaterialIndex - baseMaterialIndex;
    out[si].geometryTriangleIndex    = ommSrc.geometryTriangleIndex;
    out[si].minDistance              = ommInfo.distanceRange.x;
    out[si].maxDistance              = ommInfo.distanceRange.y;
  }
}


// Cross-phase scratch state for generateOpacityMicromapData(); lives only for
// the duration of one bake call. Carries the buffers and
// CPU-side arrays accumulated across the per-geometry input loop, the
// bake TLAS that the dispatch phase binds, and the per-OMM parameter
// array + histogram driven into ommlod_dx12_recordBake.
struct ForestDx12::OmmBakeContext
{
  // -------- phase 1: allocator counter --------
  dx12::Buffer ommDataAllocator;
  dx12::Buffer ommDataAllocatorReadback;
  // Initial value for the sparse-data allocator counter and the readback
  // landing site once pass 0 finishes.
  std::vector<uint32_t> allocator{0u};

  // -------- phase 2: per-geometry scratch (filled across the loop) --------
  std::vector<dx12::Buffer> groupData;
  std::vector<dx12::Buffer> groupOffsetsData;
  std::vector<dx12::Buffer> perSourceTriangleMaterialBuffer;
  // Per-micromap-geometry first D3D12_RAYTRACING_INSTANCE_DESC slot in
  // the cross-geometry instances[] array; consumed by phase 4 when packing
  // bake params.
  std::vector<uint32_t> firstInstanceIndex;
  // Per-geometry model radius observed by ommlod_computeBakeInstances and
  // threaded through to ommlod_fillOmmBakeParams (defaults to 2.f for
  // geometries we never enter the loop for).
  std::vector<float>                          modelRadii;
  std::vector<D3D12_RAYTRACING_INSTANCE_DESC> instances;
  std::vector<ommlod_GpuOmmTarget>            targets;
  std::vector<uint32_t>                       perMicromapGeometryGroupOffsets;
  std::vector<uint32_t>                       perMicromapGeometryGroupOffsetStart;
  // Running bake-space offset: ommlod_computeBakeInstances advances it by
  // kOmmBakeInstanceSpacing per micromap geometry, one bake-grid cell each.
  float instanceOffset = 0.f;

  // -------- phase 3: bake-TLAS device buffers --------
  dx12::Buffer ommBakingInstancesBuffer;
  dx12::Buffer ommBakingTargetBuffer;
  dx12::Buffer ommPerMicromapGeometryGroupOffsetsBuffer;
  dx12::Buffer ommPerMicromapGeometryGroupOffsetStartBuffer;
  // Traceable TLAS: the bake kernel reaches it through shaderHandle().
  dx12::AccelerationStructure          ommBakingTlas;
  dx12::Buffer                         ommBakingTlasScratch;
  dx12::AccelerationStructureBuildData ommBakingTlasBuildData;

  // -------- phase 4: bake parameters --------
  std::vector<ommlod_GpuOmmBakeParams> ommParams;
  uint32_t                             histogram[OMMLOD_BAKE_HISTOGRAM_SIZE] = {};
  dx12::Buffer                         ommParamsBuffer;
};

void ForestDx12::prepareOmmAllocatorBuffers(Resources& res, OmmBakeContext& ctx)
{
  NVDX12_CHECK(res.allocator->createBuffer(ctx.ommDataAllocator, std::span(ctx.allocator).size_bytes()));
  dx12::setDebugName(ctx.ommDataAllocator.buffer.Get(), "OMM sparse allocator");
  NVDX12_CHECK(res.uploader->appendBuffer(ctx.ommDataAllocator, 0, std::span<const uint32_t>(ctx.allocator)));

  NVDX12_CHECK(res.allocator->createBuffer(ctx.ommDataAllocatorReadback, sizeof(uint32_t), D3D12_RESOURCE_FLAG_NONE,
                                           dx12::MemoryUsage::eHostReadback));
  dx12::setDebugName(ctx.ommDataAllocatorReadback.buffer.Get(), "OMM sparse allocator readback");
}

// Frees everything the bake dispatch itself consumed (TLAS, instance / target /
// group buffers).  The allocator counter buffers are kept: finalizeOmmBakeAndReadback
// still reads them back after the pass.
void ForestDx12::destroyOmmBakeDispatchBuffers(Resources& res, OmmBakeContext& ctx)
{
  res.allocator->destroyAcceleration(ctx.ommBakingTlas);
  res.allocator->destroyBuffer(ctx.ommBakingTlasScratch);
  res.allocator->destroyBuffer(ctx.ommBakingInstancesBuffer);
  res.allocator->destroyBuffer(ctx.ommBakingTargetBuffer);
  res.allocator->destroyBuffer(ctx.ommPerMicromapGeometryGroupOffsetsBuffer);
  res.allocator->destroyBuffer(ctx.ommPerMicromapGeometryGroupOffsetStartBuffer);
  res.allocator->destroyBuffer(ctx.ommParamsBuffer);

  for(dx12::Buffer& buf : ctx.groupData)
    res.allocator->destroyBuffer(buf);
  for(dx12::Buffer& buf : ctx.groupOffsetsData)
    res.allocator->destroyBuffer(buf);
  for(dx12::Buffer& buf : ctx.perSourceTriangleMaterialBuffer)
    res.allocator->destroyBuffer(buf);
}

void ForestDx12::destroyOmmBakeContext(Resources& res, OmmBakeContext& ctx)
{
  destroyOmmBakeDispatchBuffers(res, ctx);
  res.allocator->destroyBuffer(ctx.ommDataAllocator);
  res.allocator->destroyBuffer(ctx.ommDataAllocatorReadback);
}

bool ForestDx12::appendMicromapGeometryBakeInputs(Resources& res, OmmBakeContext& ctx, uint32_t mi, uint32_t baseMaterialIndex)
{
  const forestgen::PlantOpacityMicroMapGeometry& micromapGeometry = m_forest->micromapGeometries[mi];
  const forestgen::PlantElementGeometry&         geometry = m_forest->geometries[micromapGeometry.geometryIndex];

  ctx.firstInstanceIndex[mi] = (uint32_t)ctx.instances.size();

  dx12::Buffer& ommBakingGroupBuffer = ctx.groupData.emplace_back();
  NVDX12_CHECK(res.allocator->createBuffer(ommBakingGroupBuffer, std::span(micromapGeometry.groups).size_bytes()));
  dx12::setDebugName(ommBakingGroupBuffer.buffer.Get(), "OMM bake groups");
  NVDX12_CHECK(res.uploader->appendBuffer(ommBakingGroupBuffer, 0, std::span<const uint32_t>(micromapGeometry.groups)));

  dx12::Buffer& ommBakingGroupOffsetsBuffer = ctx.groupOffsetsData.emplace_back();
  NVDX12_CHECK(res.allocator->createBuffer(ommBakingGroupOffsetsBuffer,
                                           std::span(micromapGeometry.perGeometryGroupOffset).size_bytes()));
  dx12::setDebugName(ommBakingGroupOffsetsBuffer.buffer.Get(), "OMM bake group offsets");
  NVDX12_CHECK(res.uploader->appendBuffer(ommBakingGroupOffsetsBuffer, 0,
                                          std::span<const uint32_t>(micromapGeometry.perGeometryGroupOffset)));

  dx12::Buffer& ommBakingPerSourceTriangleMaterialBuffer = ctx.perSourceTriangleMaterialBuffer.emplace_back();
  NVDX12_CHECK(res.allocator->createBuffer(ommBakingPerSourceTriangleMaterialBuffer,
                                           std::span(micromapGeometry.perSourceTriangleMaterialIndex).size_bytes()));
  dx12::setDebugName(ommBakingPerSourceTriangleMaterialBuffer.buffer.Get(), "OMM bake source triangle materials");
  NVDX12_CHECK(res.uploader->appendBuffer(ommBakingPerSourceTriangleMaterialBuffer, 0,
                                          std::span<const uint32_t>(micromapGeometry.perSourceTriangleMaterialIndex)));

  size_t                srcCount = micromapGeometry.sourceGeometryIndices.size();
  std::vector<float>    srcAabbMin(srcCount * 3);
  std::vector<float>    srcAabbMax(srcCount * 3);
  std::vector<float>    srcTransforms(srcCount * 16);
  std::vector<uint32_t> srcGeoIndices(srcCount);

  for(size_t s = 0; s < srcCount; s++)
  {
    uint32_t                               sgi    = micromapGeometry.sourceGeometryIndices[s];
    const forestgen::PlantElementGeometry& srcGeo = m_forest->geometries[sgi];
    memcpy(&srcAabbMin[s * 3], &srcGeo.aabbMin, 3 * sizeof(float));
    memcpy(&srcAabbMax[s * 3], &srcGeo.aabbMax, 3 * sizeof(float));
    memcpy(&srcTransforms[s * 16], &micromapGeometry.sourceGeometryTransforms[s], 16 * sizeof(float));
    srcGeoIndices[s] = sgi;
  }

  float                            bakeTransform[12];
  float                            bakeScale   = 1.f;
  float                            modelRadius = 2.f;
  std::vector<ommlod_BakeInstance> bakeInsts(srcCount + 1);
  // Build the source-mesh BLAS instance set + 1 OMM-proxy instance and recover the per-geometry model radius
  // used to scale bake rays.  modelRadius is a constant in normalized bake space; it is threaded out of
  // ommlod_computeBakeInstances rather than hard-coded here so the library owns how it is derived.
  size_t instanceCount =
      ommlod_computeBakeInstances(bakeInsts.data(), bakeTransform, &bakeScale, &modelRadius, srcAabbMin.data(),
                                  srcAabbMax.data(), srcTransforms.data(), srcGeoIndices.data(), srcCount,
                                  &ctx.instanceOffset, kOmmBakeInstanceSpacing, m_firstGeometryIndex);
  // Mismatch means ommlod could not lay out the bake TLAS (e.g. degenerate AABBs); abort the bake.
  if(instanceCount != srcCount + 1)
  {
    LOGE("ommlod_computeBakeInstances returned %zu, expected %zu for micromap geometry %u\n", instanceCount, srcCount + 1, mi);
    return false;
  }
  ctx.modelRadii[mi] = modelRadius;

  for(size_t bi = 0; bi < bakeInsts.size(); bi++)
  {
    const ommlod_BakeInstance& bakeInst = bakeInsts[bi];

    // Row-major 3x4 transform, as the instance record expects.
    D3D12_RAYTRACING_INSTANCE_DESC inst{};
    memcpy(inst.Transform, bakeInst.transform, sizeof(float) * 12);
    inst.InstanceMask = bakeInst.mask;
    inst.InstanceID   = bakeInst.customIndex;

    uint32_t geoIdx;
    if(bakeInst.sourceIndex != ~0u)
      geoIdx = micromapGeometry.sourceGeometryIndices[bakeInst.sourceIndex];
    else
      geoIdx = micromapGeometry.geometryIndex;

    // Pass 0 runs before the OMM-baked BLASes exist: the target instance has a
    // null reference (inactive) until pass 1. A cluster-kind target
    // (enableMergedOmmBaking with useLodClusters) never gets a per-geometry
    // BLAS, so its pass-1 imposter AO rays hit nothing.
    const CompactableAccel& accel = m_elementAccelerationStructures[geoIdx];
    inst.AccelerationStructure    = accel.current().gpuAddress;
    ctx.instances.push_back(inst);
  }

  size_t                      numMicromaps = micromapGeometry.micromaps.size();
  std::vector<ommlod_OmmDesc> ommDescs;
  // Per-OMM bake target metadata (uploadOmmBakeParams rebuilds the same descs).
  buildOmmDescsForGeometry(ommDescs, micromapGeometry, m_forest->micromap, m_micromapInfo, m_opacityMicromapDescs, baseMaterialIndex);

  // Feed ommlod directly from the interleaved proxy vertex buffer via stride; copying into a flat float[] would
  // duplicate megabytes of vertex data.  ommlod requires the position field at offset 0 of the vertex struct.
  static_assert(offsetof(scene::Vertex, position) == 0, "ommlod_fillOmmBakeTargets needs position at offset 0");

  std::vector<ommlod_GpuOmmTarget> localTargets(numMicromaps * kOmmBakeFaceCount);
  const size_t                     targetCount =
      ommlod_fillOmmBakeTargets(localTargets.data(), reinterpret_cast<const float*>(geometry.vertices.data()),
                                sizeof(scene::Vertex), (const uint32_t*)geometry.triangles.data(), ommDescs.data(),
                                numMicromaps, bakeTransform, bakeScale, /*frontAndBack=*/1);
  // 0 means invalid arguments (ommCount == 0 is the one legitimate case).
  if(numMicromaps != 0 && targetCount != localTargets.size())
  {
    LOGE("ommlod_fillOmmBakeTargets returned %zu, expected %zu for micromap geometry %u\n", targetCount, localTargets.size(), mi);
    return false;
  }

  // First call is a size query (offsets=nullptr); second call writes the offsets in place.
  size_t groupOffsetsCount = ommlod_sortTargetsByGroup(localTargets.data(), localTargets.size(), nullptr);
  if(groupOffsetsCount == 0 && !localTargets.empty())
  {
    LOGE("ommlod_sortTargetsByGroup rejected the bake targets of micromap geometry %u\n", mi);
    return false;
  }

  ctx.perMicromapGeometryGroupOffsetStart.push_back(uint32_t(ctx.perMicromapGeometryGroupOffsets.size()));

  if(!localTargets.empty())
  {
    size_t offsetStart = ctx.perMicromapGeometryGroupOffsets.size();
    ctx.perMicromapGeometryGroupOffsets.resize(offsetStart + groupOffsetsCount, ~0u);
    ommlod_sortTargetsByGroup(localTargets.data(), localTargets.size(), &ctx.perMicromapGeometryGroupOffsets[offsetStart]);
    ctx.targets.insert(ctx.targets.end(), localTargets.begin(), localTargets.end());
  }

  return true;
}

void ForestDx12::buildOmmBakeTlas(Resources& res, OmmBakeContext& ctx, dx12::CommandList cmd)
{
  NVDX12_CHECK(res.allocator->createBuffer(ctx.ommBakingInstancesBuffer, std::span(ctx.instances).size_bytes()));
  dx12::setDebugName(ctx.ommBakingInstancesBuffer.buffer.Get(), "OMM bake TLAS instances");
  NVDX12_CHECK(res.uploader->appendBuffer(ctx.ommBakingInstancesBuffer, 0,
                                          std::span<const D3D12_RAYTRACING_INSTANCE_DESC>(ctx.instances)));
  NVDX12_CHECK(res.allocator->createBuffer(ctx.ommBakingTargetBuffer, std::span(ctx.targets).size_bytes()));
  dx12::setDebugName(ctx.ommBakingTargetBuffer.buffer.Get(), "OMM bake targets");
  NVDX12_CHECK(res.uploader->appendBuffer(ctx.ommBakingTargetBuffer, 0, std::span<const ommlod_GpuOmmTarget>(ctx.targets)));

  NVDX12_CHECK(res.allocator->createBuffer(ctx.ommPerMicromapGeometryGroupOffsetsBuffer,
                                           std::span(ctx.perMicromapGeometryGroupOffsets).size_bytes()));
  dx12::setDebugName(ctx.ommPerMicromapGeometryGroupOffsetsBuffer.buffer.Get(), "OMM bake group offsets");
  NVDX12_CHECK(res.uploader->appendBuffer(ctx.ommPerMicromapGeometryGroupOffsetsBuffer, 0,
                                          std::span<const uint32_t>(ctx.perMicromapGeometryGroupOffsets)));

  NVDX12_CHECK(res.allocator->createBuffer(ctx.ommPerMicromapGeometryGroupOffsetStartBuffer,
                                           std::span(ctx.perMicromapGeometryGroupOffsetStart).size_bytes()));
  dx12::setDebugName(ctx.ommPerMicromapGeometryGroupOffsetStartBuffer.buffer.Get(), "OMM bake group offset starts");
  NVDX12_CHECK(res.uploader->appendBuffer(ctx.ommPerMicromapGeometryGroupOffsetStartBuffer, 0,
                                          std::span<const uint32_t>(ctx.perMicromapGeometryGroupOffsetStart)));

  res.flushUploads();
  dx12::cmdMemoryBarrier(cmd);

  // Traceable TLAS over the instance records: the bake kernel reaches it
  // through the SRV slot behind shaderHandle().
  ctx.ommBakingTlasBuildData.asType = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
  ctx.ommBakingTlasBuildData.setInstances(ctx.ommBakingInstancesBuffer.gpuAddress, (uint32_t)ctx.instances.size());
  const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO& sizeInfo =
      ctx.ommBakingTlasBuildData.finalizeGeometry(res.context->device(),
                                                  D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE);

  NVDX12_CHECK(res.allocator->createAcceleration(ctx.ommBakingTlas, {.type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                                                                     .size = sizeInfo.ResultDataMaxSizeInBytes}));
  dx12::setDebugName(ctx.ommBakingTlas.buffer.buffer.Get(), "OMM bake TLAS");
  NVDX12_CHECK(res.allocator->createBuffer(ctx.ommBakingTlasScratch, sizeInfo.ScratchDataSizeInBytes));
  dx12::setDebugName(ctx.ommBakingTlasScratch.buffer.Get(), "OMM bake TLAS scratch");

  ctx.ommBakingTlasBuildData.cmdBuildAccelerationStructure(cmd, ctx.ommBakingTlas.gpuAddress, ctx.ommBakingTlasScratch.gpuAddress);
  dx12::cmdMemoryBarrier(cmd);
}

bool ForestDx12::uploadOmmBakeParams(Resources& res, OmmBakeContext& ctx, uint32_t baseMaterialIndex)
{
  for(uint32_t mi = 0, targetOffset = 0; mi < m_forest->micromapGeometries.size(); mi++)
  {
    const forestgen::PlantOpacityMicroMapGeometry& micromapGeometry = m_forest->micromapGeometries[mi];
    size_t                                         numMicromaps     = micromapGeometry.micromaps.size();

    std::vector<ommlod_OmmDesc> ommDescs;
    buildOmmDescsForGeometry(ommDescs, micromapGeometry, m_forest->micromap, m_micromapInfo, m_opacityMicromapDescs, baseMaterialIndex);

    // Shader addresses: the bake kernel dereferences both through the heap.
    std::vector<ommlod_OmmBakePerOmm> perOmm(numMicromaps);
    for(size_t si = 0; si < numMicromaps; si++)
    {
      uint32_t                                      microMapIndex = micromapGeometry.micromaps[si];
      const D3D12_RAYTRACING_OPACITY_MICROMAP_DESC& ommDesc       = m_opacityMicromapDescs[microMapIndex];
      const ForestDx12::MicromapWriteInfo&          ommInfo       = m_micromapInfo[microMapIndex];

      perOmm[si].opacityDataAddress = m_ommData.address + ommDesc.ByteOffset;
      perOmm[si].sparseBlockBaseAddress = m_ommSparseBlocks.address + ommInfo.sparseBlockIndex * sizeof(ommlod_GpuOmmSparseBlock);
    }

    ommlod_OmmBakeAddresses addresses{};
    addresses.targets                        = ctx.ommBakingTargetBuffer.address;
    addresses.sparseData                     = m_ommSparseDataBuffer.address;
    addresses.sparseAllocator                = ctx.ommDataAllocator.address;
    addresses.perMicromapGeoGroupOffsets     = ctx.ommPerMicromapGeometryGroupOffsetsBuffer.address;
    addresses.perMicromapGeoGroupOffsetStart = ctx.ommPerMicromapGeometryGroupOffsetStartBuffer.address;
    addresses.sourceTriangleGroup            = ctx.groupData[mi].address;
    addresses.groupInstanceOffsets           = ctx.groupOffsetsData[mi].address;
    addresses.materialIndex                  = ctx.perSourceTriangleMaterialBuffer[mi].address;

    size_t paramsCount = numMicromaps * kOmmBakeFaceCount;
    size_t prevSize    = ctx.ommParams.size();
    ctx.ommParams.resize(prevSize + paramsCount);

    // Pack the GPU-side bake parameters.  modelRadii[mi] is the normalized-bake-space radius
    // ommlod_computeBakeInstances returned for this geometry; the library owns how it is derived.
    const size_t written = ommlod_fillOmmBakeParams(&ctx.ommParams[prevSize], ommDescs.data(), numMicromaps, perOmm.data(),
                                                    &addresses, ctx.firstInstanceIndex[mi], mi, ctx.modelRadii[mi], targetOffset,
                                                    micromapGeometry.ommsPerProjection * uint32_t(kOmmBakeFaceCount),
                                                    /*frontAndBack=*/1);
    // 0 means invalid arguments (ommCount == 0 is the one legitimate case).
    if(numMicromaps != 0 && written != paramsCount)
    {
      LOGE("ommlod_fillOmmBakeParams returned %zu, expected %zu for micromap geometry %u\n", written, paramsCount, mi);
      return false;
    }

    targetOffset += (uint32_t)paramsCount;
  }

  // Sort by subdivision level so each dispatch has a uniform per-thread workload.
  std::sort(ctx.ommParams.begin(), ctx.ommParams.end(), [](const ommlod_GpuOmmBakeParams& a, const ommlod_GpuOmmBakeParams& b) {
    return a.subdivisionLevel < b.subdivisionLevel;
  });

  // Histogram lets us issue one dispatch per subdivision level (workgroup sizing depends on it).
  ommlod_computeOmmBakeHistogram(ctx.histogram, ctx.ommParams.data(), ctx.ommParams.size());

  NVDX12_CHECK(res.allocator->createBuffer(ctx.ommParamsBuffer, std::span(ctx.ommParams).size_bytes()));
  dx12::setDebugName(ctx.ommParamsBuffer.buffer.Get(), "OMM bake params");
  NVDX12_CHECK(res.uploader->appendBuffer(ctx.ommParamsBuffer, 0, std::span<const ommlod_GpuOmmBakeParams>(ctx.ommParams)));
  res.finishUploads();
  return true;
}

bool ForestDx12::dispatchOmmBakePasses(Resources& res, SceneDx12& scene, OmmBakeContext& ctx, uint32_t pass)
{
  dx12::ScopeCommandList cmd(*res.context);

  // The bake kernel reaches every buffer through the shader-visible heap and
  // the bake TLAS through the SRV slot carried in `constants.tlasAddress`, so
  // the heaps are bound once before the dispatch loop.
  assert(res.resourceHeap != nullptr && "OMM bake requires the descriptor heap.");
  res.resourceHeap->cmdBind(cmd);
  const uint64_t bakeTlasHandle = ctx.ommBakingTlas.shaderHandle();
  dx12::cmdMemoryBarrier(cmd);

  uint32_t baseIndex = 0;
  for(uint32_t subdivLevel = 0; subdivLevel < OMMLOD_BAKE_HISTOGRAM_SIZE; baseIndex += ctx.histogram[subdivLevel++])
  {
    if(ctx.histogram[subdivLevel] == 0)
      continue;

    ommlod_GpuOmmBakeConstants constants{};
    constants.paramsBufferAddress         = ctx.ommParamsBuffer.address + baseIndex * sizeof(ommlod_GpuOmmBakeParams);
    constants.sceneAddress                = scene.sceneBuffer.address;
    constants.tlasAddress                 = bakeTlasHandle;
    constants.subdivisionLevel            = subdivLevel;
    constants.superSampleSubdivisionLevel = lodOmmOpacitySuperSampleSubdivisionLevel;
    constants.passIndex                   = pass;
    constants.ommCount                    = ctx.histogram[subdivLevel];

    const int32_t result = ommlod_dx12_recordBake(m_ommBakeCtx, cmd.get(), &constants);
    if(result != 0)
    {
      LOGE("ommlod_dx12_recordBake failed (%d) for subdivision level %u, pass %u\n", result, subdivLevel, pass);
      return false;
    }
    dx12::cmdMemoryBarrier(cmd);
  }
  return true;
}

bool ForestDx12::finalizeOmmBakeAndReadback(Resources& res, OmmBakeContext& ctx, uint32_t pass)
{
  destroyOmmBakeDispatchBuffers(res, ctx);

  if(pass == 0)
  {
    {
      dx12::ScopeCommandList cmd(*res.context);
      dx12::cmdCopyBuffer(cmd, ctx.ommDataAllocator, 0, ctx.ommDataAllocatorReadback, 0, sizeof(uint32_t));
      dx12::cmdMemoryBarrier(cmd);
    }
    const uint32_t* allocatorReadback = (const uint32_t*)ctx.ommDataAllocatorReadback.mapping;
    memcpy(ctx.allocator.data(), allocatorReadback, sizeof(uint32_t));

    const uint64_t sparseDataSizeInBytes = kOmmBakeFaceCount * uint64_t(ctx.allocator[0]) * sizeof(ommlod_GpuOmmSparseData);

    // A zero readback means the sparse allocator never observed a single OMM block --- typically
    // because pass 0 dispatched without a valid TLAS or with invalid OmmDesc/instances.
    // Returning false here aborts forest init cleanly instead of binding a 0-byte buffer to pass 1.
    if(sparseDataSizeInBytes == 0)
    {
      LOGE("Failed to allocate sparse OMM data, allocator output size is 0.\n");
      res.allocator->destroyBuffer(ctx.ommDataAllocator);
      res.allocator->destroyBuffer(ctx.ommDataAllocatorReadback);
      return false;
    }
    // The hit shaders read the records through 32-bit offsets from the buffer's address.
    if(sparseDataSizeInBytes > UINT32_MAX)
    {
      LOGE("Sparse OMM data (%llu bytes) exceeds the 4 GiB a shader address reaches\n", (unsigned long long)sparseDataSizeInBytes);
      res.allocator->destroyBuffer(ctx.ommDataAllocator);
      res.allocator->destroyBuffer(ctx.ommDataAllocatorReadback);
      return false;
    }

    NVDX12_CHECK(res.allocator->createBuffer(m_ommSparseDataBuffer, sparseDataSizeInBytes));
    dx12::setDebugName(m_ommSparseDataBuffer.buffer.Get(), "OMM sparse data");
    res.memoryTracker.addResource("OMM sparse data",
                                  {MemoryTracker::eDeviceBuffer, sparseDataSizeInBytes, MemoryTracker::eCategoryOmm});
  }

  res.allocator->destroyBuffer(ctx.ommDataAllocator);
  res.allocator->destroyBuffer(ctx.ommDataAllocatorReadback);

  return true;
}

bool ForestDx12::generateOpacityMicromapData(Resources& res, SceneDx12& scene, uint32_t baseMaterialIndex, uint32_t pass)
{
  if(m_forest->micromapGeometries.empty())
    return true;

  OmmBakeContext ctx;
  ctx.firstInstanceIndex.resize(m_forest->micromapGeometries.size());
  ctx.modelRadii.assign(m_forest->micromapGeometries.size(), 2.f);

  {
    dx12::ScopeCommandList cmd(*res.context);
    prepareOmmAllocatorBuffers(res, ctx);
    for(uint32_t mi = 0; mi < m_forest->micromapGeometries.size(); mi++)
    {
      if(!appendMicromapGeometryBakeInputs(res, ctx, mi, baseMaterialIndex))
      {
        // The appended copies target buffers about to be destroyed: they complete first.
        res.finishUploads();
        destroyOmmBakeContext(res, ctx);
        return false;
      }
    }
    buildOmmBakeTlas(res, ctx, cmd);
  }

  // A rejected level leaves micromaps unbaked: fail instead of building OMMs from partial data.
  if(!uploadOmmBakeParams(res, ctx, baseMaterialIndex) || !dispatchOmmBakePasses(res, scene, ctx, pass))
  {
    destroyOmmBakeContext(res, ctx);
    return false;
  }
  return finalizeOmmBakeAndReadback(res, ctx, pass);
}


void ForestDx12::trackGeometryMemory(Resources& res)
{
  for(size_t i = 0; i < m_forest->geometries.size(); i++)
  {
    if(m_forest->geometries[i].geometryKind != forestgen::eGeometryTemporary)
    {
      MemoryTracker::ResourceCategory geometryCategory =
          (m_forest->geometries[i].lod == 0) ? MemoryTracker::eCategoryLod0 : MemoryTracker::eCategoryLod1AndAbove;
      trackGeometryBufferMemory(res, m_elementGeometries[i], geometryCategory);
    }
  }
}

void ForestDx12::discardBakingGeometry(Resources& res)
{
  for(size_t i = 0; i < m_forest->geometries.size(); i++)
  {
    if(m_forest->geometries[i].geometryKind == forestgen::eGeometryTemporary)
    {
      // Runs before compaction, so the bake-only BLAS is still the original.
      res.allocator->destroyAcceleration(m_elementAccelerationStructures[i].original);
      res.allocator->destroyAcceleration(m_elementAccelerationStructures[i].compacted);

      res.allocator->destroyBuffer(m_elementGeometries[i].positions);
      res.allocator->destroyBuffer(m_elementGeometries[i].texcoordNormals);
      res.allocator->destroyBuffer(m_elementGeometries[i].triangles);
      res.allocator->destroyBuffer(m_elementGeometries[i].perTriangleOmmIndex);
      res.allocator->destroyBuffer(m_elementGeometries[i].clusters);
      res.allocator->destroyBuffer(m_elementGeometries[i].perTriangleMaterialIndex);
    }
  }
}


bool ForestDx12::uploadOpacityMicromapDesc(Resources& res, uint32_t baseMaterialIndex)
{
  m_opacityMicromapDescs.clear();
  m_micromapInfo.clear();
  // 64-bit so an overflow is detected: D3D12_RAYTRACING_OPACITY_MICROMAP_DESC::ByteOffset is 32-bit.
  uint64_t numOmmDataBytes = 0;
  uint32_t numSparseBlocks = 0;

  for(const auto& elements : m_forest->micromap)
  {
    uint32_t subdivisionLevel = elements.micromapSubdivisionLevel;

    MicromapWriteInfo& meta = m_micromapInfo.emplace_back();
    // Fragment (shading) subdivision level; the OMM itself is super-sampled
    // lodOmmOpacitySuperSampleSubdivisionLevel levels finer.
    meta.subdivisionLevel  = elements.subdivisionLevel;
    meta.baseMaterialIndex = elements.baseMaterialIndex + baseMaterialIndex;
    meta.sparseBlockIndex  = numSparseBlocks;
    meta.group             = elements.groupIndex;
    meta.distanceRange.x   = elements.minDistance;
    meta.distanceRange.y   = elements.maxDistance;

    D3D12_RAYTRACING_OPACITY_MICROMAP_DESC& omm = m_opacityMicromapDescs.emplace_back();
    omm                                         = {};
    omm.SubdivisionLevel                        = subdivisionLevel;
    omm.Format                                  = D3D12_RAYTRACING_OPACITY_MICROMAP_FORMAT_OC1_2_STATE;
    omm.ByteOffset                              = uint32_t(numOmmDataBytes);
    if(subdivisionLevel >= kOmmSubdivisionLevelCount)
    {
      LOGE("Opacity micromap subdivision level %u exceeds the supported %u levels\n", subdivisionLevel, kOmmSubdivisionLevelCount);
      return false;
    }

    uint32_t bytes        = 1u << std::max(0, (2 * (int32_t)subdivisionLevel - 3));
    uint32_t numFragments = 1u << (2 * (int32_t)meta.subdivisionLevel);

    numSparseBlocks += (numFragments + 31) / 32;
    numOmmDataBytes += bytes;
    numOmmDataBytes = (numOmmDataBytes + 3) & ~uint64_t(3);  // 4-byte align for atomicOr
    if(numOmmDataBytes > UINT32_MAX)
    {
      LOGE("Opacity micromap data exceeds the 4 GiB addressable by D3D12_RAYTRACING_OPACITY_MICROMAP_DESC::ByteOffset\n");
      return false;
    }
  }

  if(!m_opacityMicromapDescs.empty())
  {
    NVDX12_CHECK(res.allocator->createBuffer(m_ommDescs, std::span(m_opacityMicromapDescs).size_bytes()));
    dx12::setDebugName(m_ommDescs.buffer.Get(), "OMM descriptors");
    NVDX12_CHECK(res.uploader->appendBuffer(m_ommDescs, 0, std::span<const D3D12_RAYTRACING_OPACITY_MICROMAP_DESC>(m_opacityMicromapDescs)));
    res.memoryTracker.addResource("OMM descriptors",
                                  {MemoryTracker::eDeviceBuffer, m_ommDescs.bufferSize, MemoryTracker::eCategoryOmm});

    std::vector<uint8_t> ommData(numOmmDataBytes, 0);
    NVDX12_CHECK(res.allocator->createBuffer(m_ommData, std::span(ommData).size_bytes()));
    dx12::setDebugName(m_ommData.buffer.Get(), "OMM data buffer");
    NVDX12_CHECK(res.uploader->appendBuffer(m_ommData, 0, std::span<const uint8_t>(ommData)));
    res.memoryTracker.addResource("OMM data buffer",
                                  {MemoryTracker::eDeviceBuffer, m_ommData.bufferSize, MemoryTracker::eCategoryOmm});

    size_t sparseBlockSizeInBytes = numSparseBlocks * sizeof(ommlod_GpuOmmSparseBlock);
    NVDX12_CHECK(res.allocator->createBuffer(m_ommSparseBlocks, uint64_t(sparseBlockSizeInBytes)));
    dx12::setDebugName(m_ommSparseBlocks.buffer.Get(), "OMM sparse blocks");
    res.memoryTracker.addResource("OMM sparse blocks",
                                  {MemoryTracker::eDeviceBuffer, sparseBlockSizeInBytes, MemoryTracker::eCategoryOmm});
  }
  return true;
}

void ForestDx12::uploadElementGeometries(Resources& res, uint32_t baseMaterialIndex)
{
  m_geometryOpacityMicromapUsageRanges.clear();

  m_elementGeometries.resize(m_forest->geometries.size(), {});
  m_geometryOpacityMicromapUsageRanges.resize(m_forest->geometries.size(), {});
  // Allocate those buffers which will be destroyed before the first frame contiguously, so that
  // the pool-based allocator can free them effectively.
  for(size_t i = 0; i < m_forest->geometries.size(); i++)
  {
    if(!isElementGeometryUploadable(m_forest->geometries[i], i, /*logUnexpectedEmpty=*/true))
      continue;

    m_elementGeometries[i].numNonOMMVertices = m_forest->geometries[i].numNonOMMVertices;

    m_elementGeometries[i].triangleCount = (uint32_t)m_forest->geometries[i].triangles.size();
    NVDX12_CHECK(res.allocator->createBuffer(m_elementGeometries[i].triangles,
                                             std::span(m_forest->geometries[i].triangles).size_bytes()));
    dx12::setDebugName(m_elementGeometries[i].triangles.buffer.Get(), "Plant element triangles");
    NVDX12_CHECK(res.uploader->appendBuffer(m_elementGeometries[i].triangles, 0,
                                            std::span<const glm::uvec3>(m_forest->geometries[i].triangles)));

    m_elementGeometries[i].vertexCount = (uint32_t)m_forest->geometries[i].vertices.size();

    MicromapUsageRange usageRange = {};
    if(!m_forest->geometries[i].ommIndices.empty())
    {
      std::array<D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY, kOmmSubdivisionLevelCount> usages;
      for(uint32_t subdivisionLevel = 0; subdivisionLevel < kOmmSubdivisionLevelCount; subdivisionLevel++)
        usages[subdivisionLevel] = makeOmmHistogramEntry(subdivisionLevel);
      for(uint32_t ommIdx : m_forest->geometries[i].ommIndices)
      {
        if((int32_t)ommIdx >= 0)
          usages[m_opacityMicromapDescs[ommIdx].SubdivisionLevel].Count++;
      }
      for(const D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY& usage : usages)
      {
        if(usage.Count)
          usageRange.count++;
      }
      NVDX12_CHECK(res.allocator->createBuffer(m_elementGeometries[i].perTriangleOmmIndex,
                                               std::span(m_forest->geometries[i].ommIndices).size_bytes()));
      dx12::setDebugName(m_elementGeometries[i].perTriangleOmmIndex.buffer.Get(), "Plant element OMM indices");
      NVDX12_CHECK(res.uploader->appendBuffer(m_elementGeometries[i].perTriangleOmmIndex, 0,
                                              std::span<const uint32_t>(m_forest->geometries[i].ommIndices)));
    }

    m_geometryOpacityMicromapUsageRanges[i] = usageRange;

    {
      // This loop only uploads the (transient) positions buffer; the other
      // stream stays empty.
      std::vector<scene_shaderio::VertexPosition>       positions;
      std::vector<scene_shaderio::VertexTexcoordNormal> texcoordNormals;
      convertGeometryAOStoSOA(m_forest->geometries[i].vertices, positions, texcoordNormals,
                              m_forest->geometries[i].numNonOMMVertices, /*computePositions=*/true,
                              /*computeTexcoordNormals=*/false);

      NVDX12_CHECK(res.allocator->createBuffer(m_elementGeometries[i].positions, std::span(positions).size_bytes()));
      dx12::setDebugName(m_elementGeometries[i].positions.buffer.Get(), "Plant element positions");
      NVDX12_CHECK(res.uploader->appendBuffer(m_elementGeometries[i].positions, 0,
                                              std::span<const scene_shaderio::VertexPosition>(positions)));
    }
  }

  for(size_t i = 0; i < m_forest->geometries.size(); i++)
  {
    if(!isElementGeometryUploadable(m_forest->geometries[i], i, /*logUnexpectedEmpty=*/false))
      continue;

    {
      // This loop only uploads the (persistent) texcoordNormals buffer; the other
      // stream stays empty.
      std::vector<scene_shaderio::VertexPosition>       positions;
      std::vector<scene_shaderio::VertexTexcoordNormal> texcoordNormals;
      convertGeometryAOStoSOA(m_forest->geometries[i].vertices, positions, texcoordNormals,
                              m_forest->geometries[i].numNonOMMVertices, /*computePositions=*/false,
                              /*computeTexcoordNormals=*/true);

      if(m_forest->geometries[i].numNonOMMVertices > 0)
      {
        NVDX12_CHECK(res.allocator->createBuffer(m_elementGeometries[i].texcoordNormals,
                                                 m_forest->geometries[i].numNonOMMVertices
                                                     * sizeof(scene_shaderio::VertexTexcoordNormal)));
        dx12::setDebugName(m_elementGeometries[i].texcoordNormals.buffer.Get(), "Plant element tex coord and normals");
        NVDX12_CHECK(res.uploader->appendBuffer(m_elementGeometries[i].texcoordNormals, 0,
                                                std::span<const scene_shaderio::VertexTexcoordNormal>(
                                                    texcoordNormals.data(), m_forest->geometries[i].numNonOMMVertices)));
      }
      else
        m_elementGeometries[i].texcoordNormals.address = 0;
    }

    if(!m_forest->geometries[i].perTriangleMaterialId.empty())
    {
      std::vector<uint32_t> perTriangleMaterialIndex(m_forest->geometries[i].perTriangleMaterialId.size());
      for(size_t t = 0; t < perTriangleMaterialIndex.size(); t++)
      {
        int32_t materialIndex = m_forest->geometries[i].perTriangleMaterialId[t];
        if(materialIndex >= 0)
          materialIndex += baseMaterialIndex;
        perTriangleMaterialIndex[t] = materialIndex;
      }

      NVDX12_CHECK(res.allocator->createBuffer(m_elementGeometries[i].perTriangleMaterialIndex,
                                               std::span(perTriangleMaterialIndex).size_bytes()));
      dx12::setDebugName(m_elementGeometries[i].perTriangleMaterialIndex.buffer.Get(), "Plant element per triangle material index");
      NVDX12_CHECK(res.uploader->appendBuffer(m_elementGeometries[i].perTriangleMaterialIndex, 0,
                                              std::span<const uint32_t>(perTriangleMaterialIndex)));
    }

    m_elementGeometries[i].name =
        std::format("Plant LOD {}/Geo LOD {} {}", m_forest->geometries[i].lod, m_forest->geometries[i].geometryLod,
                    m_forest->geometries[i].ommIndices.empty() ? "" : "(OMM)");
  }
}

std::array<std::pair<dx12::Buffer*, std::string>, forestgen::kForestOmmDataCacheRecordCount> ForestDx12::getOmmBuffers()
{
  return {{{&m_ommSparseBlocks, "OMM sparse blocks"}, {&m_ommSparseDataBuffer, "OMM sparse data"}, {&m_ommData, "OMM data"}}};
}

uint64_t ForestDx12::getOmmSparseBlocksAddress() const
{
  return m_ommSparseBlocks.bufferSize ? m_ommSparseBlocks.address : 0;
}
uint64_t ForestDx12::getOmmSparseDataAddress() const
{
  return m_ommSparseDataBuffer.bufferSize ? m_ommSparseDataBuffer.address : 0;
}
uint32_t ForestDx12::getOmmSparseBlockCount() const
{
  return m_ommSparseBlocks.bufferSize ? uint32_t(m_ommSparseBlocks.bufferSize / sizeof(ommlod_GpuOmmSparseBlock)) : 0;
}
uint32_t ForestDx12::getOmmSparseDataCount() const
{
  return m_ommSparseDataBuffer.bufferSize ? uint32_t(m_ommSparseDataBuffer.bufferSize / sizeof(ommlod_GpuOmmSparseData)) : 0;
}

bool ForestDx12::readOmmData(Resources& res)
{
  const std::string filename = forestgen::getForestOmmDataCacheFileName(m_forest->createInfo);
  std::ifstream     file(scene::extendedLengthPath(filename), std::ios::binary);
  if(!file.is_open())
  {
    return false;
  }

  LOGI("Reading OMM data from cache file %s\n", filename.c_str());

  // The header's length and hash check runs before any record is trusted; the
  // bytes go straight into GPU buffers, so damage has to be caught here.
  const char* error = "";
  if(!scene::verifyCacheHeader(file, scene::kRawCacheMagic, &error))
  {
    LOGW("OMM data cache '%s': %s, re-baking.\n", filename.c_str(), error);
    return false;
  }

  const auto targetBuffers = getOmmBuffers();

  // There is no independently-known size for these payloads -- the sparse pool
  // counts are derived from whatever the buffers end up being -- so the file
  // length is the bound we have.  Read and validate every payload before
  // creating a single buffer, so sizing an allocation from a bad record is a
  // cache miss instead of a std::length_error.
  file.seekg(0, std::ios::end);
  const std::streamoff fileSize = file.tellg();
  file.seekg(std::streamoff(sizeof(scene::CacheStreamHeader)), std::ios::beg);

  std::vector<std::vector<uint8_t>> payloads(targetBuffers.size());

  for(size_t i = 0; i < targetBuffers.size(); i++)
  {
    size_t byteCount = 0;
    file.read(reinterpret_cast<char*>(&byteCount), sizeof(size_t));
    if(file.fail())
    {
      LOGW("OMM data cache '%s': truncated header for '%s', re-baking.\n", filename.c_str(), targetBuffers[i].second.c_str());
      return false;
    }

    const std::streamoff remaining = fileSize - file.tellg();
    if(byteCount > size_t(std::max<std::streamoff>(0, remaining)))
    {
      LOGW("OMM data cache '%s': '%s' claims %zu bytes but only %lld remain, re-baking.\n", filename.c_str(),
           targetBuffers[i].second.c_str(), byteCount, (long long)remaining);
      return false;
    }
    if(byteCount == 0 || byteCount > UINT32_MAX)
    {
      // A bake never produces an empty record or one past the 4 GiB a shader
      // address reaches, and a zero-sized buffer cannot be created.
      LOGW("OMM data cache '%s': '%s' has %zu bytes, re-baking.\n", filename.c_str(), targetBuffers[i].second.c_str(), byteCount);
      return false;
    }

    // m_ommData and m_ommSparseBlocks already exist, sized from the current
    // micromap layout; a stale record of another size would overflow the upload.
    const dx12::Buffer& existing = *targetBuffers[i].first;
    if(existing && byteCount != existing.bufferSize)
    {
      LOGW("OMM data cache '%s': '%s' has %zu bytes, expected %llu, re-baking.\n", filename.c_str(),
           targetBuffers[i].second.c_str(), byteCount, (unsigned long long)existing.bufferSize);
      return false;
    }

    payloads[i].resize(byteCount);
    file.read(reinterpret_cast<char*>(payloads[i].data()), byteCount);
    if(file.fail() || size_t(file.gcount()) != byteCount)
    {
      LOGW("OMM data cache '%s': '%s' payload is short, re-baking.\n", filename.c_str(), targetBuffers[i].second.c_str());
      return false;
    }
  }

  // Everything validated; commit.  Nothing above this point has touched the GPU,
  // so a rejected cache leaves the bake path a clean slate.
  for(size_t i = 0; i < targetBuffers.size(); i++)
  {
    if(!*targetBuffers[i].first)
    {
      NVDX12_CHECK(res.allocator->createBuffer(*targetBuffers[i].first, uint64_t(payloads[i].size())));
      dx12::setDebugName(targetBuffers[i].first->buffer.Get(), targetBuffers[i].second);
      res.memoryTracker.addResource(targetBuffers[i].second,
                                    {MemoryTracker::eDeviceBuffer, payloads[i].size(), MemoryTracker::eCategoryOmm});
    }

    NVDX12_CHECK(res.uploader->appendBuffer(*targetBuffers[i].first, 0, std::span<const uint8_t>(payloads[i])));
  }

  res.finishUploads();

  return true;
}


bool ForestDx12::writeOmmData(Resources& res)
{
  // Only called after a bake, which needs micromap geometry (runOpacityMicromapBaking).
  assert(!m_forest->micromapGeometries.empty());

  const auto                sourceBuffers = getOmmBuffers();
  std::vector<dx12::Buffer> hostBuffers(sourceBuffers.size());

  {
    dx12::ScopeCommandList cmd(*res.context);
    for(size_t i = 0; i < sourceBuffers.size(); i++)
    {
      // A failed readback buffer has no mapping; the check below then skips the cache.
      if(FAILED(NVDX12_FAIL_REPORT(res.allocator->createBuffer(hostBuffers[i], sourceBuffers[i].first->bufferSize,
                                                               D3D12_RESOURCE_FLAG_NONE, dx12::MemoryUsage::eHostReadback))))
        continue;
      dx12::setDebugName(hostBuffers[i].buffer.Get(), "OMM cache readback");
      dx12::cmdCopyBuffer(cmd, *sourceBuffers[i].first, 0, hostBuffers[i], 0, sourceBuffers[i].first->bufferSize);
    }
  }

  const auto destroyHostBuffers = [&]() {
    for(dx12::Buffer& hostBuffer : hostBuffers)
      res.allocator->destroyBuffer(hostBuffer);
  };

  // Checked before the file is opened, so a failure leaves no partial cache file behind.
  for(size_t i = 0; i < hostBuffers.size(); i++)
  {
    if(hostBuffers[i].mapping == nullptr)
    {
      LOGE("OMM cache: readback buffer %zu is not host-mapped; the cache is not written\n", i);
      destroyHostBuffers();
      return false;
    }
  }

  const std::string filename = forestgen::getForestOmmDataCacheFileName(m_forest->createInfo);
  LOGI("Writing OMM data to cache file %s\n", filename.c_str());

  // Container header first (see cache_stream.hpp), then one {byte count,
  // payload} record per buffer, all folded into the header's hash.
  const bool written = scene::writeCacheFile(filename, "OMM data cache", [&](std::ofstream& file) {
    scene::RawCacheWriter writer(file);
    for(const dx12::Buffer& hostBuffer : hostBuffers)
    {
      const size_t byteCount = size_t(hostBuffer.bufferSize);
      writer.write(&byteCount, sizeof(byteCount));
      writer.write(hostBuffer.mapping, byteCount);
    }
    writer.finish();
  });
  destroyHostBuffers();
  return written;
}
