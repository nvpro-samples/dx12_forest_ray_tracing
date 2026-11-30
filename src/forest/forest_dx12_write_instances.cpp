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

// ForestDx12::writeInstances -- the per-frame compute-dispatch
// chain that advances every active plant one frame forward.  This TU
// owns its 9 stages, which run every frame once the scene is resident:
//
//   1. Cleanup partitions (every frame; resets the zone counters)
//   2. Update groups                  (skipped without groups)
//   3. Register plants                (skipped without groups)
//   3.z1  Propagate zone occupancy (optional PTLAS path)
//   3.z2  Allocate partitions         (optional PTLAS path)
//   3.z3  Finalize partitions         (optional PTLAS path)
//   4. Cleanup items
//   5. Allocate near plants (indirect)
//   6. Write instances
//
// writeInstances() is the orchestrator: it owns the pass-selection logic,
// the timer-section nesting, the cross-pass `dx12::cmdMemoryBarrier(cmd)`
// calls, and the initial readback-counter reset / final readback copy. Each
// numbered stage above is a private dispatch helper on ForestDx12 (declared
// in forest_dx12.hpp) that contains only the pipeline binding,
// push-data upload, dispatch, and any intra-pass barriers required by its
// internal loops.
//
// The per-frame heap binding is established once at the top of
// writeInstances(); every dispatch helper delivers its
// forest_shaderio::ShaderIO payload through Resources::cmdPushData.

#include "forest_dx12.hpp"

void ForestDx12::resetReadbackCounters(dx12::CommandList cmd, Resources& res, const InstanceWriteInfo& info)
{
  const uint32_t zero         = 0;
  const auto     resetCounter = [&](uint64_t byteOffset) {
    dx12::cmdUpdateBuffer(cmd, *res.context, m_readbackBufferDevice, byteOffset, sizeof(uint32_t), &zero);
  };

  resetCounter(offsetof(forest_shaderio::ForestShaderOutput, instanceCountInPtlas));
  resetCounter(offsetof(forest_shaderio::ForestShaderOutput, writeInstanceCount));
  resetCounter(offsetof(forest_shaderio::ForestShaderOutput, updateInstanceCount));
  resetCounter(offsetof(forest_shaderio::ForestShaderOutput, updatedZones));
  resetCounter(offsetof(forest_shaderio::ForestShaderOutput, playerWakePushedBones));
  // Reset here, before any dispatch and behind the barrier that follows, so the
  // value read back corresponds to one frame's cancellations: forest_2 is the
  // first pass to increment it, and a reset from inside a later pass would both
  // wipe that count and race its own workgroups.
  resetCounter(offsetof(forest_shaderio::ForestShaderOutput, canceledAllocations));

  if(info.resetPtlas)
  {
    resetCounter(offsetof(forest_shaderio::ForestShaderOutput, numGroupsActiveAsGeometry));
    resetCounter(offsetof(forest_shaderio::ForestShaderOutput, numGroupsActiveAsHeightmap));
  }

  for(uint32_t i = 0; i < m_allocBucketCount; i++)
  {
    resetCounter(offsetof(forest_shaderio::ForestShaderOutput, allocBucketInfo[i].currentAllocRequestCount));
    resetCounter(offsetof(forest_shaderio::ForestShaderOutput, allocBucketInfo[i].allocKernelGroupCount.x));
  }
  for(uint32_t i = 0; i < forest_shaderio::RENDER_LOD_COUNT; i++)
  {
    if(info.resetPtlas)
    {
      resetCounter(offsetof(forest_shaderio::ForestShaderOutput, lodInfo[i].usedSlots));
    }
  }


  const uint32_t invalidIndex = ~0u;
  dx12::cmdUpdateBuffer(cmd, *res.context, m_readbackBufferDevice,
                        offsetof(forest_shaderio::ForestShaderOutput, pickResultNodeIndex), sizeof(uint32_t), &invalidIndex);

  const uint32_t invalidLodDiagnostics[8] = {0, ~0u, ~0u, ~0u, 0, 0, 0, 0};
  dx12::cmdUpdateBuffer(cmd, *res.context, m_readbackBufferDevice, offsetof(forest_shaderio::ForestShaderOutput, invalidLodCount),
                        sizeof(invalidLodDiagnostics), invalidLodDiagnostics);
}

// Setup: adaptive LOD budget. Runs before the passes read lodSwitchDistanceFactor,
// on the readback of the previous frame.
// - Occupancy u above the high threshold shrinks the throttle by up to 2% per
//   frame, in proportion to how far u is into the remaining headroom.
// - Canceled allocations (plants missing this frame) add a 3% step, at most once
//   per readback round trip so the step does not repeat on readbacks that
//   predate the previous one.
// - Below the low threshold the throttle recovers by 0.2% per frame up to 1.
// LOD switches have no cross-fade, so the per-frame steps stay within what a
// walking camera already moves the LOD boundaries by.
void ForestDx12::updateLodBudgetThrottle(const InstanceWriteInfo& info)
{
  constexpr float    kMaxProportionalStep   = 0.02f;
  constexpr float    kEmergencyStep         = 0.03f;
  constexpr float    kRecoveryStep          = 0.002f;
  constexpr uint32_t kReadbackLatencyFrames = 2;
  constexpr uint32_t kLogPeriodFrames       = 120;

  if(m_lodBudgetFramesSinceLog != ~0u)
    ++m_lodBudgetFramesSinceLog;
  if(m_lodBudgetFramesSinceEmergency != ~0u)
    ++m_lodBudgetFramesSinceEmergency;

  if(!info.adaptiveLodBudget)
  {
    m_lodBudgetThrottle = 1.f;
  }
  else if(info.resetPtlas)
  {
    // The reset frame frees every item and the next one reallocates them, so the
    // readbacks around it do not describe the steady state: hold the throttle.
    m_lodBudgetStaleReadbackFrames = kReadbackLatencyFrames + 1;
  }
  else if(m_lodBudgetStaleReadbackFrames > 0)
  {
    --m_lodBudgetStaleReadbackFrames;
  }
  // Frozen or hidden vegetation does not respond to the factor, and the max LOD
  // override can demand more than any factor saves.
  else if(m_readback != nullptr && m_itemCount != 0 && info.enabled && !info.freezeLod && !info.useMaxLodOverride)
  {
    const float high      = std::clamp(info.adaptiveLodBudgetHighOccupancy, 0.f, 0.999f);
    const float low       = std::min(info.adaptiveLodBudgetLowOccupancy, high);
    const float minFactor = std::clamp(info.adaptiveLodBudgetMinFactor, 0.01f, 1.f);
    const float occupancy = getItemOccupancy();

    float throttle = m_lodBudgetThrottle;
    if(occupancy > high)
      throttle *= 1.f - kMaxProportionalStep * std::min(1.f, (occupancy - high) / (1.f - high));
    if(m_readback->canceledAllocations != 0 && m_lodBudgetFramesSinceEmergency >= kReadbackLatencyFrames)
    {
      throttle *= 1.f - kEmergencyStep;
      m_lodBudgetFramesSinceEmergency = 0;
    }
    if(occupancy < low)
      throttle = std::min(1.f, throttle + kRecoveryStep);
    m_lodBudgetThrottle = std::clamp(throttle, minFactor, 1.f);
  }

  m_lodBudgetThrottleMin = std::min(m_lodBudgetThrottleMin, m_lodBudgetThrottle);

  const bool throttling = m_lodBudgetThrottle < 1.f;
  if(throttling != m_lodBudgetThrottling && m_lodBudgetFramesSinceLog >= kLogPeriodFrames)
  {
    if(throttling)
      LOGI("Forest LOD budget: item pool %.1f%% full, pulling LOD distances in\n", 100.f * getItemOccupancy());
    else
      LOGI("Forest LOD budget: LOD distances restored (lowest factor %.3f)\n", m_lodBudgetThrottleMin);
    m_lodBudgetThrottling     = throttling;
    m_lodBudgetFramesSinceLog = 0;
    if(!throttling)
      m_lodBudgetThrottleMin = 1.f;
  }
}

void ForestDx12::buildShaderParameters(const InstanceWriteInfo& info, forest_shaderio::ShaderParameters& shaderParams) const
{
  shaderParams.activeGroups = m_numActiveGroups;

  shaderParams.groups                       = m_groups.address;
  shaderParams.groupStates                  = m_groupStates.address;
  shaderParams.plants                       = m_plants.address;
  shaderParams.uniquePlants                 = m_uniquePlants.address;
  shaderParams.plantStates                  = m_plantStates.address;
  shaderParams.plantNodes                   = m_plantNodes.address;
  shaderParams.writeInstances               = info.instanceWrites;
  shaderParams.writeInstancesCounterAddress = info.instanceWriteCountAddress;
#if FOREST_PTLAS_UPDATE_PATH
  shaderParams.updateInstances               = info.instanceUpdates;
  shaderParams.updateInstancesCounterAddress = info.instanceUpdateCountAddress;
#endif
  shaderParams.tlasInstanceDescriptors = info.tlasInstanceDescriptors;
  shaderParams.useRegularTlas          = info.useRegularTlas ? 1 : 0;

  shaderParams.eyePosition       = info.eyePosition;
  shaderParams.baseInstanceIndex = m_baseInstanceIndex;
  shaderParams.frameIndex        = info.frameIndex;

  for(uint32_t i = 0; i < forest_shaderio::RENDER_LOD_COUNT; i++)
  {
    shaderParams.lodSpecs[i].flags = forest_shaderio::LOD_FLAG_NONE;
  }
  shaderParams.allocBucketCount          = m_allocBucketCount;
  shaderParams.maxAllocRequestsPerBucket = m_maxAllocRequestsPerBucket;
  for(uint32_t i = 0; i < m_allocBucketCount; i++)
    shaderParams.allocBucketSlotSizes[i] = m_allocBucketSlotSizes[i];

  shaderParams.selectedPlantIndex       = info.selectedPlantIndex;
  shaderParams.selectedNodeIndexInPlant = info.selectedNodeIndexInPlant;
  shaderParams.pickQueryInstanceIndex   = info.pickQueryInstanceIndex;
  shaderParams.touchedPartitionsWritten = info.touchedPartitionsWritten;
  shaderParams.touchedPartitionsUpdated = info.touchedPartitionsUpdated;
  shaderParams.partitionCount           = info.partitionCount;

  shaderParams.sceneSizeX      = uint32_t(m_forest->size.x);
  shaderParams.sceneSizeZ      = uint32_t(m_forest->size.y);
  shaderParams.scene           = info.scene->sceneBuffer.address;
  shaderParams.windMode        = info.windMode;
  shaderParams.windStrength    = info.windStrength;
  shaderParams.windResolutionX = info.windResolution.x;
  shaderParams.windResolutionZ = info.windResolution.y;
  shaderParams.playerWake      = info.playerWake;

  shaderParams.terrainPhysicalToTexture =
      glm::vec2(float(double(1) / double(m_terrain->size.x)), float(double(1) / double(m_terrain->size.y)));
  shaderParams.terrainHeightScale    = m_terrain->maxHeight;
  shaderParams.terrainInstanceOffset = glm::vec2(-m_terrain->size.x * 0.5f, -m_terrain->size.y * 0.5f);

  // make sure the lod counts match between generator and rendering
  static_assert(forest_shaderio::RENDER_LOD_COUNT - 1 == PLANT_LODS);

  for(uint32_t i = 0; i < forest_shaderio::RENDER_LOD_COUNT; i++)
  {
    const LodWriteInfo& lodInfo = info.lodWriteInfos[i];

    forest_shaderio::LodSpec& lodSpec = shaderParams.lodSpecs[i];

    lodSpec.minimalScreenCoverage     = lodInfo.minimalScreenCoverage;
    lodSpec.animMinimalScreenCoverage = lodInfo.animMinimalScreenCoverage;

    if(info.enabled && lodInfo.enabled)
    {
      lodSpec.flags |= forest_shaderio::LOD_FLAG_ENABLED;
    }

    if(lodInfo.globalPartition)
    {
      lodSpec.flags |= forest_shaderio::LOD_FLAG_GLOBAL_PARTITION;
    }
  }


  shaderParams.freezeLod = info.freezeLod ? 1 : 0;


  shaderParams.animationStopDistance = info.animationStopDistance;

  shaderParams.viewProjection = info.viewProjection;


  shaderParams.useVisibilityBasedUpdate = info.useVisibilityBasedUpdate;

  shaderParams.resetPtlas      = info.resetPtlas;
  shaderParams.timeMs          = info.timeMs;
  shaderParams.itemsListsCount = m_itemCount;

  shaderParams.minLodOverride                 = info.useMinLodOverride ? uint32_t(info.minLodOverride) : ~0u;
  shaderParams.maxLodOverride                 = info.useMaxLodOverride ? uint32_t(info.maxLodOverride) : ~0u;
  shaderParams.lodSwitchDistanceFactor        = info.lodSwitchDistanceFactor * m_lodBudgetThrottle;
  shaderParams.outOfFrustumDistanceMultiplier = info.outOfFrustumDistanceMultiplier;

  // Wind-based LOD influence parameters
  shaderParams.windLodInfluence    = info.windLodInfluence;
  shaderParams.windLodMaxReduction = info.windLodMaxReduction;

  shaderParams.groupOps            = m_groupOpsBuffer.address;
  shaderParams.groupOpCountAddress = m_groupOpsDispatchBuffer.address;  // D3D12_DISPATCH_ARGUMENTS::ThreadGroupCountX

  shaderParams.textureSize         = m_textureBakerInfo.textureSize;
  shaderParams.groupHeightMaps     = m_textureBaker.groupHeightMapBuffer.address;
  shaderParams.groupStampDeltas    = m_textureBaker.groupStampDeltaBuffer.address;
  shaderParams.heightMap           = m_textureBaker.accumulatedHeightMapBuffer.address;
  shaderParams.stampMap            = m_textureBaker.accumulatedStampMapBuffer.address;
}

// Pass 1 (forest_1_cleanup_partitions): zero the per-zone instance counters
// before forest_2 / forest_3 repopulate them; on frame 0 also reset the
// zone->partition table.  Dispatched on the TLAS and PTLAS paths alike.
void ForestDx12::dispatchCleanupPartitions(dx12::CommandList                cmd,
                                           Resources&                       res,
                                           const InstanceWriteInfo&         info,
                                           const forest_shaderio::ShaderIO& shaderIO)
{
  cmd->SetPipelineState(m_pipelines[e1CleanupPartitions].Get());
  res.cmdPushData(cmd, shaderIO);

  uint32_t threadCount = std::max(scene_shaderio::getTotalZoneCount(), info.partitionCount);

  uint32_t groupCount = uint32_t((threadCount + forest_shaderio::workgroupSize - 1) / forest_shaderio::workgroupSize);

  cmd->Dispatch(groupCount, 1, 1);
}

// Pass 2 (forest_2_update_groups): advance each group's INDIVIDUAL / GEOMETRY /
// HEIGHTMAP state against the camera; emits group ops into m_groupOpsBuffer and
// the indirect dispatch count that drives forest_3_register_plants.
void ForestDx12::dispatchUpdateGroups(dx12::CommandList cmd, Resources& res, const forest_shaderio::ShaderIO& shaderIO)
{
  {
    D3D12_DISPATCH_ARGUMENTS dispatchCommand = {};
    dispatchCommand.ThreadGroupCountX        = 0;
    dispatchCommand.ThreadGroupCountY        = 1;
    dispatchCommand.ThreadGroupCountZ        = 1;
    dx12::cmdUpdateBuffer(cmd, *res.context, m_groupOpsDispatchBuffer, 0, sizeof(dispatchCommand), &dispatchCommand);
    dx12::cmdMemoryBarrier(cmd);
  }

  cmd->SetPipelineState(m_pipelines[e2UpdateGroups].Get());
  res.cmdPushData(cmd, shaderIO);
  uint32_t groupCount = uint32_t((m_numActiveGroups + forest_shaderio::workgroupSize - 1) / forest_shaderio::workgroupSize);

  cmd->Dispatch(groupCount, 1, 1);
}

// Pass 3 (forest_3_register_plants): consume the group ops produced by pass 2 and
// drive per-plant near/far transitions (alloc / dealloc / appear / disappear, see header).
// Indirect dispatch picks up the group-op count written by pass 2.
void ForestDx12::dispatchRegisterPlants(dx12::CommandList cmd, Resources& res, const forest_shaderio::ShaderIO& shaderIO)
{
  cmd->SetPipelineState(m_pipelines[e3RegisterPlants].Get());
  res.cmdPushData(cmd, shaderIO);
  dx12::cmdDispatchIndirect(cmd, *res.context, m_groupOpsDispatchBuffer, 0);
}

// Pass 3.z1 / 3.z2 / 3.z3 (forest_3_z1_propagate / z2_allocate / z3_finalize_partitions):
// PTLAS-only.  Build the zone occupancy mip chain, allocate partitions for occupied zones,
// and finalize the partition layout that pass 6 will write into.  Skipped in regular-TLAS mode.
void ForestDx12::dispatchPtlasPartitionPasses(dx12::CommandList cmd, Resources& res, const InstanceWriteInfo& info, forest_shaderio::ShaderIO& shaderIO)
{
  {
    dx12::ProfilerGpuTimer::FrameSection timerSection = info.profiler->cmdFrameSection(cmd, "Propagate zone occupancy");
    cmd->SetPipelineState(m_pipelines[e3Z1PropagateZoneOccupancy].Get());

    for(uint32_t i = 1; i < scene_shaderio::ZONES_MIP_LEVELS; i++)
    {
      shaderIO.passId = i;
      res.cmdPushData(cmd, shaderIO);
      uint32_t groupCount =
          uint32_t((scene_shaderio::getZoneCountAtLevel(i) + forest_shaderio::workgroupSize - 1) / forest_shaderio::workgroupSize);

      cmd->Dispatch(groupCount, 1, 1);
      dx12::cmdMemoryBarrier(cmd);
    }
  }
  {
    dx12::ProfilerGpuTimer::FrameSection timerSection = info.profiler->cmdFrameSection(cmd, "Allocate partitions");
    cmd->SetPipelineState(m_pipelines[e3Z2AllocatePartitions].Get());
    res.cmdPushData(cmd, shaderIO);
    uint32_t groupCount =
        uint32_t((scene_shaderio::getTotalZoneCount() + forest_shaderio::workgroupSize - 1) / forest_shaderio::workgroupSize);

    cmd->Dispatch(groupCount, 1, 1);
    dx12::cmdMemoryBarrier(cmd);
  }
  {
    dx12::ProfilerGpuTimer::FrameSection timerSection = info.profiler->cmdFrameSection(cmd, "Finalize partitions");
    cmd->SetPipelineState(m_pipelines[e3Z3FinalizePartitions].Get());
    res.cmdPushData(cmd, shaderIO);
    uint32_t groupCount =
        uint32_t((scene_shaderio::getLeafZoneCount() + forest_shaderio::workgroupSize - 1) / forest_shaderio::workgroupSize);

    cmd->Dispatch(groupCount, 1, 1);
    dx12::cmdMemoryBarrier(cmd);
  }
}

// Pass 4 (forest_4_cleanup_items): reclaim items flagged for deallocation by passes 2
// and 3 back into the free ring, leaving holes that pass 5 will fill.
void ForestDx12::dispatchCleanupItems(dx12::CommandList cmd, Resources& res, const forest_shaderio::ShaderIO& shaderIO)
{
  cmd->SetPipelineState(m_pipelines[e4CleanupItems].Get());
  res.cmdPushData(cmd, shaderIO);
  uint32_t groupCount = uint32_t((m_itemCount + forest_shaderio::workgroupSize - 1) / forest_shaderio::workgroupSize);

  cmd->Dispatch(groupCount, 1, 1);
}

// Pass 5 (forest_5_allocate_plants): pull free items from the ring and assign them
// to plants requiring allocation.  Dispatched per bucket (node-count slot sizes, see
// computeAllocBuckets); each dispatch is indirect against the alloc kernel group count
// the earlier passes accumulate atomically.
// Buckets may overlap: they share only the free-ring counters, through atomics, and
// write disjoint items and plants. The barrier after the loop is the pass's trailing one.
void ForestDx12::dispatchAllocateNearPlants(dx12::CommandList cmd, Resources& res, forest_shaderio::ShaderIO& shaderIO)
{
  cmd->SetPipelineState(m_pipelines[e5AllocateNearPlants].Get());
  for(uint32_t i = 0; i < m_allocBucketCount; i++)
  {
    shaderIO.passId = i;
    res.cmdPushData(cmd, shaderIO);

    dx12::cmdDispatchIndirect(cmd, *res.context, m_readbackBufferDevice,
                              offsetof(forest_shaderio::ForestShaderOutput, allocBucketInfo[i].allocKernelGroupCount.x));
  }
  dx12::cmdMemoryBarrier(cmd);
}

// Pass 6 (forest_6_write_instances): emit the final TlasInstanceDesc records
// (regular TLAS) / PtlasWriteInstance records (PTLAS) for every item that changed, and
// the removal records.  Output of this pass is what the renderer's TLAS build / PTLAS
// update consumes.
void ForestDx12::dispatchWriteInstancesPass(dx12::CommandList cmd, Resources& res, const forest_shaderio::ShaderIO& shaderIO)
{
  cmd->SetPipelineState(m_pipelines[e6WriteInstances].Get());
  res.cmdPushData(cmd, shaderIO);

  uint32_t groupCount = uint32_t((m_itemCount + forest_shaderio::workgroupSize - 1) / forest_shaderio::workgroupSize);

  cmd->Dispatch(groupCount, 1, 1);
}

void ForestDx12::writeInstances(dx12::CommandList cmd, Resources& res, const InstanceWriteInfo& info)
{
  if(m_forest->plants.empty())
  {
    return;
  }

  // Every forest dispatch below runs on the global root signature with the
  // process-wide descriptor heaps bound; cmdBind re-establishes both in case an
  // earlier pass (ImGui, NGX) changed the bound heaps.
  assert(res.resourceHeap != nullptr && "ForestDx12::writeInstances requires the descriptor heap.");
  res.resourceHeap->cmdBind(cmd);

  if(m_readback != nullptr)
    m_maxInstanceCountInPtlas = std::max(m_maxInstanceCountInPtlas, m_readback->instanceCountInPtlas);

  // The warnings below repeat at most once per this many frames.
  static constexpr uint32_t kWarningLogPeriodFrames = 120;

  if(m_readback != nullptr && m_readback->invalidLodCount != 0)
  {
    if(m_invalidLodLogCountdown == 0)
    {
      // frameIndex is the frame *consuming* the readback; the counters were
      // produced by the previous frame.
      LOGW("Forest invalid LOD: frame=%u count=%u firstPass=%u item=%u plant=%u lod=%u flags=0x%08x state=0x%08x\n",
           info.frameIndex, m_readback->invalidLodCount, m_readback->firstInvalidLodPass,
           m_readback->firstInvalidLodItemIndex, m_readback->firstInvalidLodPlantIndex, m_readback->firstInvalidLod,
           m_readback->firstInvalidLodItemFlags, m_readback->firstInvalidLodPlantState);
      m_invalidLodLogCountdown = kWarningLogPeriodFrames;
    }
    else
    {
      --m_invalidLodLogCountdown;
    }
  }

  // Rate-limited because a sustained overflow fires every frame. Which of the
  // two limits is hit tells them apart: freeItemsCount at or below zero is the
  // item pool, otherwise it is a per-bucket request list. Both mean the frame
  // asked for more plant instances than the budget estimated at load time, and
  // the max-LOD override is the fastest way to provoke it.
  if(m_readback != nullptr && m_readback->canceledAllocations != 0)
  {
    if(m_allocOverflowLogCountdown == 0)
    {
      LOGW("Forest allocation overflow: canceled=%u freeItems=%d itemsListsCount=%u maxAllocRequestsPerBucket=%u\n",
           m_readback->canceledAllocations, m_readback->freeItemsCount, m_itemCount, m_maxAllocRequestsPerBucket);
      m_allocOverflowLogCountdown = kWarningLogPeriodFrames;
    }
    else
    {
      --m_allocOverflowLogCountdown;
    }
  }

  // Outline: forest_2 moves each group between INDIVIDUAL, GEOMETRY and
  // HEIGHTMAP and records the changes as group ops; forest_3 re-selects the LOD
  // of every plant in those groups and, on a change, queues an allocation
  // request in the plant's slot-size bucket. forest_4 returns the items of
  // plants whose render mode changed to the free-item ring, forest_5 binds
  // queued requests to free items, and forest_6 writes the instance descriptors.

  updateLodBudgetThrottle(info);

  resetReadbackCounters(cmd, res, info);

  dx12::cmdMemoryBarrier(cmd);

  forest_shaderio::ShaderParameters shaderParams{};
  buildShaderParameters(info, shaderParams);

  // Zero-init: tlasAddress, bindlessTextureSlotsAddress and bindlessTextureCount
  // are only used by the terrain texture baker, which shares this push block.
  // The forest kernels never trace or sample through them and leave them zero.
  forest_shaderio::ShaderIO shaderIO{};
  shaderIO.params   = m_uniformBuffer.address;
  shaderIO.readback = m_readbackBufferDevice.address;
  // Forest reads the terrain height map through the descriptor heap.
  // Slots are owned by TerrainDx12 and wired into ForestDx12 by the
  // renderer's createScene path; they are stable across the per-frame
  // writeInstances call.
  shaderIO.terrainHeightMapTexSlot     = m_terrainHeightMapTexSlot;
  shaderIO.terrainHeightMapSamplerSlot = m_terrainHeightMapSamplerSlot;

  {
    dx12::cmdUpdateBuffer(cmd, *res.context, m_uniformBuffer, 0, sizeof(forest_shaderio::ShaderParameters), &shaderParams);
    dx12::cmdMemoryBarrier(cmd);
  }

  {
    dx12::ProfilerGpuTimer::FrameSection timerSection = info.profiler->cmdFrameSection(cmd, "Cleanup partitions");
    dispatchCleanupPartitions(cmd, res, info, shaderIO);
    dx12::cmdMemoryBarrier(cmd);
  }

  // The group-op buffers only exist when there are groups (uploadRuntimeBuffers),
  // and pass 3 consumes what pass 2 writes, so both are skipped together.
  if(m_numActiveGroups != 0)
  {
    dx12::ProfilerGpuTimer::FrameSection timerSection = info.profiler->cmdFrameSection(cmd, "Update groups");
    dispatchUpdateGroups(cmd, res, shaderIO);
    dx12::cmdMemoryBarrier(cmd);
  }

  if(m_numActiveGroups != 0)
  {
    dx12::ProfilerGpuTimer::FrameSection timerSection = info.profiler->cmdFrameSection(cmd, "Register plants");
    dispatchRegisterPlants(cmd, res, shaderIO);
    dx12::cmdMemoryBarrier(cmd);
  }

  if(!info.useRegularTlas)
  {
    dispatchPtlasPartitionPasses(cmd, res, info, shaderIO);
  }

  {
    dx12::ProfilerGpuTimer::FrameSection timerSection = info.profiler->cmdFrameSection(cmd, "Cleanup");
    dispatchCleanupItems(cmd, res, shaderIO);
    dx12::cmdMemoryBarrier(cmd);
  }

  {
    dx12::ProfilerGpuTimer::FrameSection timerSection = info.profiler->cmdFrameSection(cmd, "Element allocation");
    dispatchAllocateNearPlants(cmd, res, shaderIO);
  }

  {
    dx12::ProfilerGpuTimer::FrameSection timerSection = info.profiler->cmdFrameSection(cmd, "Instance writes");
    dispatchWriteInstancesPass(cmd, res, shaderIO);
    dx12::cmdMemoryBarrier(cmd);
  }

  // Stage the per-frame counters back to host memory for the CPU-side statistics,
  // warnings and the adaptive LOD budget (instanceCountInPtlas, canceledAllocations, etc).
  dx12::cmdCopyBuffer(cmd, m_readbackBufferDevice, 0, m_readbackBufferHost, 0, sizeof(forest_shaderio::ForestShaderOutput));
}
