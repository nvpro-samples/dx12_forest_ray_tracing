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

// AccelerationStructures implementation.
//
// The PTLAS path packs every per-frame "what does the TLAS look like now?"
// instruction (instance writes, partition translations, operation counts)
// into device buffers that the driver consumes. Sizing those buffers is
// done up-front in allocatePtlasBuffers() based on the worst-case instance
// budget reported by every scene-level manager (forest / terrain / lights /
// aircraft / scattered). The regular TLAS path is intentionally simpler:
// one big linear instance-descriptor buffer, sized to the same total.
//
// OMM wiring: forest plant geometry that supports opacity micromaps has
// per-geometry OMM descriptors attached at BLAS build time, see
// buildOmmDescsForGeometry() in src/forest/forest_dx12_accel.cpp. The PTLAS
// itself does not see OMMs directly — instances reference BLASes that have
// already been bound to their OMMs.

#include "acceleration_structures.hpp"

#include <algorithm>

#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"

#include "resources.hpp"
#include "scene_dx12.hpp"
// forest_dx12.hpp is deliberately not included (see create() in the header);
// the forest's global-partition budget arrives as a plain uint32_t.
#include "terrain_dx12.hpp"
#include "light_dx12.hpp"
#include "aircraft_dx12.hpp"
#include "scattered_objects_dx12.hpp"

namespace {

// Memory-tracker names of the PTLAS buffer set. allocatePtlasBuffers registers
// under these and destroyPtlasBuffers removes by them, so keep both in sync.
constexpr const char* kTrackerPtlas              = "PTLAS";
constexpr const char* kTrackerPtlasPrevious      = "PTLAS previous";
constexpr const char* kTrackerBuildScratch       = "PTLAS scratch";
constexpr const char* kTrackerOperationsInfo     = "PTLAS operation info";
constexpr const char* kTrackerOperationsCount    = "PTLAS operation count";
constexpr const char* kTrackerInstanceWriteInfo  = "PTLAS instance write info";
constexpr const char* kTrackerPartitionWriteInfo = "PTLAS partition write info";
#if FOREST_PTLAS_UPDATE_PATH
constexpr const char* kTrackerUpdateScratch      = "PTLAS update scratch";
constexpr const char* kTrackerInstanceUpdateInfo = "PTLAS instance update info";
#endif

}  // namespace


AccelerationStructures::InstanceBudget AccelerationStructures::computeInstanceBudget(Resources& res, uint32_t maxInstancesPerZone)
{
  InstanceBudget budget{};

  // Instance budget comes from SceneDx12's monotonic allocator. It already
  // includes every reserved ID range (forest/terrain/lights/aircraft/scatter),
  // so do not add scattered capacity again here.
  budget.maxInstanceCount = res.sceneDx12->uniqueInstanceCount;

  // Per-partition budget: max of the app-level zone budget and the terrain's
  // global-partition count (terrain can land in either partition type).
  budget.maxInstancesPerPartition = std::max(maxInstancesPerZone, res.terrainDx12->getMaxInstancesInGlobalPartition());

  budget.partitionCount = res.sceneDx12->getPartitionCount();
  return budget;
}

void AccelerationStructures::allocateForCurrentMode(Resources& res, const InstanceBudget& budget, uint32_t forestMaxInstancesInGlobalPartition)
{
  if(m_useRegularTlas)
  {
    allocateRegularTlasBuffers(res, budget.maxInstanceCount);
  }
  else
  {
    allocatePtlasBuffers(res, budget.maxInstanceCount, budget.maxInstancesPerPartition, budget.partitionCount,
                         forestMaxInstancesInGlobalPartition);
  }
}

void AccelerationStructures::applyDeviceCapabilities(Resources& res)
{
  m_ptlasAvailable = res.context->hasClustersAndPtlas();
  if(!m_ptlasAvailable && !m_useRegularTlas)
  {
    LOGW("Partitioned TLAS unavailable (not supported by this device / driver): using the regular TLAS\n");
    m_useRegularTlas = true;
  }
}

void AccelerationStructures::create(Resources& res, uint32_t maxInstancesPerZone, uint32_t forestMaxInstancesInGlobalPartition)
{
  SCOPED_TIMER(__FUNCTION__);

  m_partitionedAS.init(res.context);
  m_topLevelAS.init(res.context);
  applyDeviceCapabilities(res);

  const InstanceBudget budget = computeInstanceBudget(res, maxInstancesPerZone);
  LOGI("Max inst count: %u\n", budget.maxInstanceCount);
  LOGI("Max inst per partition: %u\n", budget.maxInstancesPerPartition);
  LOGI("Partition count: %u\n", budget.partitionCount);

  if(m_useRegularTlas)
    LOGI("Allocating regular TLAS buffers\n");
  else
    LOGI("Allocating PTLAS buffers\n");
  allocateForCurrentMode(res, budget, forestMaxInstancesInGlobalPartition);

  // The regular TLAS starts from zeroed instance descriptors. The PTLAS needs
  // nothing here: every frame rewrites its operation list
  // (Renderer::resetPtlasOpsIfNeeded) before the first build.
  if(m_useRegularTlas)
  {
    dx12::ScopeCommandList cmd(*res.context);
    dx12::cmdFillBuffer(cmd, *res.context, m_instanceDescriptors, 0, ~0ull, 0);
  }

  // The buffers match the current mode; drop requests made by the config before create().
  m_needRebuild = false;
}

void AccelerationStructures::deinit(Resources& res)
{
  releaseBuffers(res);
  m_partitionedAS.deinit();
  // TopLevelAccelerationStructure has no device-side state of its own; its
  // wrapper just caches the context pointer and the last build inputs.
  m_topLevelAS.deinit();
}

void AccelerationStructures::releaseBuffers(Resources& res)
{
  destroyPtlasBuffers(res);
  destroyRegularTlasBuffers(res);
}

void AccelerationStructures::rebuild(Resources& res, dx12::CommandList cmd, uint32_t maxInstancesPerZone, uint32_t forestMaxInstancesInGlobalPartition)
{
  SCOPED_TIMER(__FUNCTION__);

  applyDeviceCapabilities(res);
  releaseBuffers(res);
  allocateForCurrentMode(res, computeInstanceBudget(res, maxInstancesPerZone), forestMaxInstancesInGlobalPartition);

  if(m_useRegularTlas)
  {
    dx12::cmdFillBuffer(cmd, *res.context, m_instanceDescriptors, 0, ~0ull, 0);
  }
  else
  {
    // Per-partition translation is disabled (allocatePtlasBuffers); upload
    // with the default-empty partitions argument.
    m_partitionedAS.uploadPtlasData(res.uploader, cmd, {});
    // uploadPtlasData only *appends* the operation descriptors to the
    // uploader; they must be flushed before the build consumes
    // operationsInfo, otherwise the PTLAS build reads stale data. Renderer::render
    // frees the staging once the batch completes.
    res.flushUploads();
    dx12::cmdMemoryBarrier(cmd);
    m_partitionedAS.cmdBuild(cmd);
  }
}

void AccelerationStructures::allocatePtlasBuffers(Resources& res,
                                                  uint32_t   maxInstanceCount,
                                                  uint32_t   maxInstancesPerPartition,
                                                  uint32_t   partitionCount,
                                                  uint32_t   forestMaxInstancesInGlobalPartition)
{
  SCOPED_TIMER(__FUNCTION__);

  PartitionedAccelerationStructure::BuildSizeQuery sizeQuery{};
  sizeQuery.instanceCount             = maxInstanceCount;
  sizeQuery.partitionCount            = partitionCount;
  sizeQuery.maxInstancesPerPartition  = maxInstancesPerPartition;
  sizeQuery.allowPartitionTranslation = false;
  // Operation slots (see Renderer::resetPtlasOpsIfNeeded): 0 = the per-frame
  // WRITE_INSTANCE op, 1 = the UPDATE_INSTANCE op of the compiled-out update
  // path (FOREST_PTLAS_UPDATE_PATH), 2 = headroom for the
  // TRANSLATE_PARTITION op uploadPtlasData emits once partition translation
  // is enabled. Kept at 3 in both configurations so the operation buffer
  // layout does not depend on the switch.
  sizeQuery.maxOperations         = 3;
  sizeQuery.maxInstanceWriteCount = maxInstanceCount + res.scatteredDx12->getMaxInstancesInGlobalPartition();
#if FOREST_PTLAS_UPDATE_PATH
  sizeQuery.maxInstanceUpdateCount = maxInstanceCount;
#endif

  sizeQuery.maxInstancesInGlobalPartition = std::max(maxInstancesPerPartition, forestMaxInstancesInGlobalPartition);
  sizeQuery.maxInstancesInGlobalPartition += res.terrainDx12->getMaxInstancesInGlobalPartition();
  sizeQuery.maxInstancesInGlobalPartition += res.lightsDx12->getMaxLightCount();
  sizeQuery.maxInstancesInGlobalPartition += res.aircraftDx12->getMaxInstancesInGlobalPartition();
  sizeQuery.maxInstancesInGlobalPartition += res.scatteredDx12->getMaxInstancesInGlobalPartition();
#if FOREST_PTLAS_UPDATE_PATH
  sizeQuery.allowInstanceUpdate = true;
#endif
  sizeQuery.buildFlags = m_preferFastTrace ? D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE :
                                             D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD;

  // Scattered-object headroom: the same count is added a second time to
  // leave slack for in-flight registration copies. Reducing this can
  // overflow the global partition in heavy scattered-object scenes; only
  // tighten after measuring with the scattered population maxed out.
  sizeQuery.maxInstancesInGlobalPartition += res.scatteredDx12->getMaxInstancesInGlobalPartition();

  PartitionedAccelerationStructure::BuildSizeInfo sizeInfo = m_partitionedAS.getBuildSizes(sizeQuery);

  m_stats.ptlasBuildScratchSize          = sizeInfo.buildScratchSize;
  m_stats.ptlasAccelerationStructureSize = sizeInfo.accelerationStructureSize;

  m_stats.tlasAccelerationStructureSize = 0;
  m_stats.tlasBuildScratchSize          = 0;

  PartitionedAccelerationStructure::Buffers buffers;

  // Buffer + debug name + memory-tracker entry, mirrored by destroyTracked in
  // destroyPtlasBuffers. The acceleration structures themselves are created
  // separately below.
  const auto createTracked = [&](dx12::Buffer& buffer, uint64_t size, const char* name, MemoryTracker::ResourceCategory category) {
    NVDX12_CHECK(res.allocator->createBuffer(buffer, size));
    dx12::setDebugName(buffer.buffer.Get(), name);
    res.memoryTracker.addResource(name, {MemoryTracker::eDeviceBuffer, size, category});
  };
  // Traceable storage: the SRV slot behind shaderHandle() is allocated here.
  const auto createTrackedAccel = [&](dx12::AccelerationStructure& accel, uint64_t size, const char* name) {
    if(size > res.allocator->getMaxMemoryAllocationSize())
    {
      LOGW("%s needs %llu bytes, above the device's single-allocation limit of %llu\n", name, (unsigned long long)size,
           (unsigned long long)res.allocator->getMaxMemoryAllocationSize());
    }
    NVDX12_CHECK(res.allocator->createAcceleration(accel, {.type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                                                           .size = size}));
    dx12::setDebugName(accel.buffer.buffer.Get(), name);
    res.memoryTracker.addResource(name, {MemoryTracker::eDeviceBuffer, size, MemoryTracker::eCategoryPtlasData});
  };

  createTrackedAccel(buffers.accelerationStructure, sizeInfo.accelerationStructureSize, kTrackerPtlas);
#if DXFOREST_ENABLE_PTLAS_PING_PONG
  createTrackedAccel(buffers.accelerationStructurePrevious, sizeInfo.accelerationStructureSize, kTrackerPtlasPrevious);
#endif

  createTracked(buffers.buildScratch, sizeInfo.buildScratchSize, kTrackerBuildScratch, MemoryTracker::eCategoryPtlasData);

#if FOREST_PTLAS_UPDATE_PATH
  if(sizeInfo.updateScratchSize != 0)
  {
    createTracked(buffers.updateScratch, sizeInfo.updateScratchSize, kTrackerUpdateScratch, MemoryTracker::eCategoryPtlasData);
  }
#endif

  // The indirect-build inputs: written by cmdUpdateBuffer / the instance
  // writer compute passes, read by ExecuteIndirectRTASOperations.
  createTracked(buffers.operationsInfo, sizeInfo.operationInfoSize, kTrackerOperationsInfo, MemoryTracker::eCategoryPtlasData);
  createTracked(buffers.operationsCount, sizeInfo.operationCountSize, kTrackerOperationsCount, MemoryTracker::eCategoryPtlasData);
  createTracked(buffers.instanceWriteInfo, sizeInfo.instanceWriteInfoSize, kTrackerInstanceWriteInfo,
                MemoryTracker::eCategoryInstanceData);

#if FOREST_PTLAS_UPDATE_PATH
  if(sizeInfo.instanceUpdateInfoSize > 0)
  {
    createTracked(buffers.instanceUpdateInfo, sizeInfo.instanceUpdateInfoSize, kTrackerInstanceUpdateInfo,
                  MemoryTracker::eCategoryInstanceData);
  }
#endif

  if(sizeInfo.partitionWriteInfoSize > 0)
  {
    createTracked(buffers.partitionWriteInfo, sizeInfo.partitionWriteInfoSize, kTrackerPartitionWriteInfo,
                  MemoryTracker::eCategoryPtlasData);
  }

  m_partitionedAS.setBuffers(buffers);
}

void AccelerationStructures::destroyPtlasBuffers(Resources& res)
{
  PartitionedAccelerationStructure::Buffers ptlas = m_partitionedAS.getBuffers();

  // Mirror of createTracked / createTrackedAccel in allocatePtlasBuffers;
  // no-op for a buffer that was never created.
  const auto destroyTracked = [&](dx12::Buffer& buffer, const char* name) {
    if(!buffer)
      return;
    res.memoryTracker.removeResource(name);
    res.allocator->destroyBuffer(buffer);
  };
  const auto destroyTrackedAccel = [&](dx12::AccelerationStructure& accel, const char* name) {
    if(!accel)
      return;
    res.memoryTracker.removeResource(name);
    res.allocator->destroyAcceleration(accel);
  };

  destroyTrackedAccel(ptlas.accelerationStructure, kTrackerPtlas);
#if DXFOREST_ENABLE_PTLAS_PING_PONG
  destroyTrackedAccel(ptlas.accelerationStructurePrevious, kTrackerPtlasPrevious);
#endif
  destroyTracked(ptlas.buildScratch, kTrackerBuildScratch);
  destroyTracked(ptlas.operationsInfo, kTrackerOperationsInfo);
  destroyTracked(ptlas.operationsCount, kTrackerOperationsCount);
  destroyTracked(ptlas.instanceWriteInfo, kTrackerInstanceWriteInfo);
  destroyTracked(ptlas.partitionWriteInfo, kTrackerPartitionWriteInfo);
#if FOREST_PTLAS_UPDATE_PATH
  destroyTracked(ptlas.updateScratch, kTrackerUpdateScratch);
  destroyTracked(ptlas.instanceUpdateInfo, kTrackerInstanceUpdateInfo);
#endif

  PartitionedAccelerationStructure::Buffers empty{};
  m_partitionedAS.setBuffers(empty);
}

void AccelerationStructures::allocateRegularTlasBuffers(Resources& res, uint32_t maxInstanceCount)
{
  SCOPED_TIMER(__FUNCTION__);

  // One D3D12_RAYTRACING_INSTANCE_DESC per instance, written by the
  // instance-writing compute passes (rtas_shaderio::TlasInstanceDesc).
  m_instanceCount                       = maxInstanceCount;
  const uint64_t instanceDescriptorSize = uint64_t(maxInstanceCount) * sizeof(D3D12_RAYTRACING_INSTANCE_DESC);
  NVDX12_CHECK(res.allocator->createBuffer(m_instanceDescriptors, instanceDescriptorSize));
  dx12::setDebugName(m_instanceDescriptors.buffer.Get(), "TLAS Instance Descriptors");
  res.memoryTracker.addResource("TLAS Instance Descriptors",
                                {MemoryTracker::eDeviceBuffer, instanceDescriptorSize, MemoryTracker::eCategoryInstanceData});

  const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS tlasBuildFlags =
      m_preferFastTrace ? D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE :
                          D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD;
  TopLevelAccelerationStructure::BuildSizeQuery tlasSizeQuery{};
  tlasSizeQuery.instanceCount = maxInstanceCount;
  tlasSizeQuery.buildFlags    = tlasBuildFlags;

  TopLevelAccelerationStructure::BuildSizeInfo tlasSizeInfo = m_topLevelAS.getBuildSizes(tlasSizeQuery);
  m_topLevelAS.setBuildFlags(tlasBuildFlags);

  m_stats.tlasAccelerationStructureSize = tlasSizeInfo.accelerationStructureSize;
  m_stats.tlasBuildScratchSize          = tlasSizeInfo.buildScratchSize;

  m_stats.ptlasAccelerationStructureSize = 0;
  m_stats.ptlasBuildScratchSize          = 0;

  TopLevelAccelerationStructure::Buffers tlasBuffers;

  NVDX12_CHECK(res.allocator->createAcceleration(tlasBuffers.accelerationStructure,
                                                 {.type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                                                  .size = tlasSizeInfo.accelerationStructureSize}));
  dx12::setDebugName(tlasBuffers.accelerationStructure.buffer.buffer.Get(), "Regular TLAS");
  res.memoryTracker.addResource("Regular TLAS", {MemoryTracker::eDeviceBuffer, tlasSizeInfo.accelerationStructureSize,
                                                 MemoryTracker::eCategoryPtlasData});

  NVDX12_CHECK(res.allocator->createBuffer(tlasBuffers.buildScratch, tlasSizeInfo.buildScratchSize));
  dx12::setDebugName(tlasBuffers.buildScratch.buffer.Get(), "Regular TLAS scratch");
  res.memoryTracker.addResource("Regular TLAS scratch", {MemoryTracker::eDeviceBuffer, tlasSizeInfo.buildScratchSize,
                                                         MemoryTracker::eCategoryPtlasData});

  m_topLevelAS.setBuffers(tlasBuffers);
}

void AccelerationStructures::destroyRegularTlasBuffers(Resources& res)
{
  if(m_instanceDescriptors)
  {
    res.memoryTracker.removeResource("TLAS Instance Descriptors");
    res.allocator->destroyBuffer(m_instanceDescriptors);
    m_instanceDescriptors = {};
  }

  if(m_topLevelAS.m_buffers.accelerationStructure)
  {
    res.memoryTracker.removeResource("Regular TLAS");
    res.allocator->destroyAcceleration(m_topLevelAS.m_buffers.accelerationStructure);
    m_topLevelAS.m_buffers.accelerationStructure = {};
  }

  if(m_topLevelAS.m_buffers.buildScratch)
  {
    res.memoryTracker.removeResource("Regular TLAS scratch");
    res.allocator->destroyBuffer(m_topLevelAS.m_buffers.buildScratch);
    m_topLevelAS.m_buffers.buildScratch = {};
  }
}
