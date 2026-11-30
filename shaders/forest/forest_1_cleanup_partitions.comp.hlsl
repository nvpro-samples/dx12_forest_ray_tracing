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

// forest_1: cleanup zone partitions
// =================================
//
// First pass of the forest update pipeline. Resets per-zone instance
// counters every frame; when frameIndex == 0 (a full renderer reset, which
// also sets resetPtlas; camera motion restarts accumulation without it), also
// initializes the zone-to-partition hash
// table (zonePerPartition) and per-zone partition info (ownsPartition /
// isUpdated / partitionIndex) so the rest of the pipeline starts from a
// clean "unowned" state.
//
// Dispatch shape: 1D, workgroupSize = 96; threads cover
// max(partitionCount, getTotalZoneCount()). Threads outside the larger
// range early-out.
//
// Reads:  ShaderParameters.partitionCount, frameIndex, scene.
// Writes: scene.zonePerPartition and readback totalUsedPartitions (frame 0),
//         scene.zonePartitionInfo (frame 0), scene.instanceZoneCounters (every
//         frame, reset to 0), readback freeItemsBegin (reduced modulo the ring).
// Consumed by: forest_2 and forest_3, which add this frame's instances, and
// forest_3_z1, which sums them up the quadtree for forest_3_z2.
//
// -------------------------------------------------------------------------
//   FOREST UPDATE PIPELINE -- full chain: 1 -> 2 -> 3 (+ z1, z2, z3) -> 4 -> 5 -> 6
// -------------------------------------------------------------------------
//   1   cleanup_partitions              this file. Zeroes the per-zone
//                                       instance counters every frame and,
//                                       on frame 0, initializes the zone ->
//                                       partition tables to "unowned".
//   2   update_groups                   per-group LOD/state transitions
//                                       (heightmap <-> geometry <->
//                                       individual). Emits the group ops
//                                       forest_3 consumes and the group
//                                       proxies' alloc requests.
//   3   register_plants (+ z1, z2, z3)  per-plant LOD selection, frustum
//                                       culling, partition tagging, and
//                                       partition-occupancy bookkeeping
//                                       (z1 propagate, z2 allocate
//                                       partitions, z3 finalize).
//   4   cleanup_items                   reclaims item slots whose plant has
//                                       moved off the active set (or
//                                       changed render mode), pushing them
//                                       onto the free list and queuing
//                                       PTLAS removal writes.
//   5   allocate_plants                 atomically claims item-list slots
//                                       for plants entering the active set
//                                       this frame (one dispatch per
//                                       node-count bucket).
//   6   write_instances                 emits a PTLAS write (or TLAS
//                                       descriptor) for each item whose
//                                       LOD, animation or zone partition
//                                       changed, and a removal record for
//                                       each freed item; unchanged items
//                                       emit nothing.
//   Only forest_6 evaluates the wind-driven bone transforms
//   (computeNodeBoneTransform3x4); plants are animated as rigid per-node
//   instance transforms, so no earlier pass needs them.
// -------------------------------------------------------------------------

#define FOREST_IMPLEMENTATION
#include "forest/forest_shaderio.h"

COMPUTE_ENTRY(main, FOREST_WORKGROUP_SIZE, 1, 1)
{
  Scene scene = GET_SCENE();

  // The free-item ring head only grows; reducing it before forest_4/5 read it
  // leaves every slot they compute unchanged and keeps the 32-bit counter from
  // wrapping, which would jump the head because the ring size is not a power of 2.
  if(gl_GlobalInvocationID.x == 0 && GET_PARAMS().itemsListsCount != 0)
  {
    SHADER_OUTPUT_STORE(uint32_t, FOREST_OUTPUT_FREE_ITEMS_BEGIN_OFFSET,
                        SHADER_OUTPUT_LOAD(uint32_t, FOREST_OUTPUT_FREE_ITEMS_BEGIN_OFFSET) % GET_PARAMS().itemsListsCount);
  }

  if(gl_GlobalInvocationID.x < GET_PARAMS().partitionCount && GET_PARAMS().frameIndex == 0)
  {
    SHIO_STORE(U32Buffer, scene.zonePerPartition, gl_GlobalInvocationID.x, ~0u);

    if(gl_GlobalInvocationID.x == 0)
    {
      SHADER_OUTPUT_STORE(uint32_t, FOREST_OUTPUT_TOTAL_USED_PARTITIONS_OFFSET, 0u);
    }
  }

  uint32_t zoneIndex = gl_GlobalInvocationID.x;
  if(zoneIndex >= getTotalZoneCount())
  {
    return;
  }

  if(GET_PARAMS().frameIndex == 0)
  {
    SHIO_STORE(ZonePartitionInfoBuffer, scene.zonePartitionInfo, zoneIndex, makeUnownedZonePartitionInfo());
  }

  SHIO_STORE(U32Buffer, scene.instanceZoneCounters, zoneIndex, 0u);
}
