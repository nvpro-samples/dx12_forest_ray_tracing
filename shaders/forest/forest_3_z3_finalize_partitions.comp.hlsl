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

// forest_3_z3: finalize partition assignments for leaf zones
// ==========================================================
//
// Last z-pass after z1 (propagate) and z2 (allocate). For every leaf
// zone that doesn't own its partition, walk up the quadtree to the
// closest ancestor that does, and inherit its partition index. If no
// ancestor owns a partition (the root's instances fit in one zone, so no
// zone below it needs its own), fall back to the global partition
// (PTLAS_PARTITION_INDEX_GLOBAL).
//
// Zones whose effective partitionIndex changed get isUpdated = 1, which
// makes forest_6 rewrite the instances in that zone instead of skipping
// them.
//
// Dispatch shape: 1D, workgroupSize = 96, one thread per leaf zone.
//
// Reads:  scene.zonePartitionInfo (entries written by z2 and any
//         ancestors that own partitions).
// Writes: scene.zonePartitionInfo (leaf zone partitionIndex + isUpdated),
//         readback updatedZones.
// Consumed by: forest_6_write_instances. After this pass, every leaf zone
// has a resolved partitionIndex (own, ancestor-inherited, or global).

#define FOREST_IMPLEMENTATION
#include "forest/forest_shaderio.h"

COMPUTE_ENTRY(main, FOREST_WORKGROUP_SIZE, 1, 1)
{
  uint32_t zoneIndex = gl_GlobalInvocationID.x;
  if(zoneIndex >= getLeafZoneCount())
  {
    return;
  }

  Scene scene = GET_SCENE();

  ZonePartitionInfo partitionInfo = SHIO_LOAD(ZonePartitionInfoBuffer, scene.zonePartitionInfo, zoneIndex);

  if(partitionInfo.ownsPartition != uint16_t(0))
    return;

  uint32_t currentZoneIndex = zoneIndex;

  [unroll] for(uint32_t i = 1; i < ZONES_MIP_LEVELS; i++)
  {
    currentZoneIndex = getParentZoneIndex(currentZoneIndex);

    ZonePartitionInfo currentPartitionInfo = SHIO_LOAD(ZonePartitionInfoBuffer, scene.zonePartitionInfo, currentZoneIndex);

    if(currentPartitionInfo.ownsPartition != uint16_t(0))
    {
      if(partitionInfo.partitionIndex != currentPartitionInfo.partitionIndex)
      {
        addrAtomicAdd(SHADER_OUTPUT_ADDR, FOREST_OUTPUT_UPDATED_ZONES_OFFSET, 1u);
        partitionInfo.isUpdated      = uint16_t(1);
        partitionInfo.partitionIndex = currentPartitionInfo.partitionIndex;
        SHIO_STORE(ZonePartitionInfoBuffer, scene.zonePartitionInfo, zoneIndex, partitionInfo);
      }
      return;
    }
  }

  // No owning ancestor: the global partition.
  if(partitionInfo.partitionIndex != PTLAS_PARTITION_INDEX_GLOBAL)
  {
    addrAtomicAdd(SHADER_OUTPUT_ADDR, FOREST_OUTPUT_UPDATED_ZONES_OFFSET, 1u);
    partitionInfo.isUpdated      = uint16_t(1);
    partitionInfo.partitionIndex = PTLAS_PARTITION_INDEX_GLOBAL;
    SHIO_STORE(ZonePartitionInfoBuffer, scene.zonePartitionInfo, zoneIndex, partitionInfo);
  }
}
