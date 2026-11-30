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

// forest_3_z2: allocate PTLAS partitions for zones
// ================================================
//
// Side-pass that turns the per-zone instance counts (post-z1
// propagation) into a stable mapping from zone -> PTLAS partition index
// using a lock-free open-addressing hash table.
//
// Allocation rule: a zone needs its own partition iff its instance count
// is non-zero and either fits into ZONES_MAX_INSTANCES or it's a leaf
// (leaf zones are allowed to overflow if the parent overflows too), AND
// its parent zone overflows. Zones whose state changed (allocated this
// frame, freed this frame) take the slow path; the rest just clear the
// per-frame isUpdated flag.
//
// The hash table is `scene.zonePerPartition`. A compare-exchange claims an
// empty slot (~0u -> zoneIndex) on alloc, or releases a held slot
// (zoneIndex -> ~0u) on free. Linear probing with a wangHash rehash
// every 32 probes handles collisions; after 1024 probes the zone falls
// back to PTLAS_PARTITION_INDEX_GLOBAL.
// Partition 0 also receives the terrain (unless terrainInGlobalPartition) and
// every removal record (forest_6, lights, scatter), so the zone that hashes to
// it is rebuilt with them each frame.
//
// Dispatch shape: 1D, workgroupSize = 96, one thread per zone in the
// quadtree. The 1x1 root has no parent: its thread only pins it to the
// unowned state.
//
// Reads:  scene.instanceZoneCounters (filled by forest_3 + z1),
//         scene.zonePartitionInfo (previous frame).
// Writes: scene.zonePerPartition (hash table), scene.zonePartitionInfo
//         (ownsPartition / partitionIndex / isUpdated), readback
//         updatedZones + totalUsedPartitions.
// Consumed by: forest_3_z3_finalize_partitions (which propagates
// partitionIndex to descendant zones) and forest_6 PTLAS write/update.
//
// Sharp edge: allocation and release happen in the same dispatch, so a
// frame in which many zones flip their owns/needs state probes a denser
// hash table than a free-first, allocate-second split would.

#define FOREST_IMPLEMENTATION
#include "forest/forest_shaderio.h"

// Open-addressing probe schedule of the zone -> partition hash table: linear
// probing, rehashed every PARTITION_PROBE_REHASH_INTERVAL probes, and a fall
// back to the global partition after PARTITION_PROBE_LIMIT probes.
static const uint32_t PARTITION_PROBE_REHASH_INTERVAL = 32;
static const uint32_t PARTITION_PROBE_LIMIT           = 1024;

COMPUTE_ENTRY(main, FOREST_WORKGROUP_SIZE, 1, 1)
{
  uint32_t zoneIndex = gl_GlobalInvocationID.x;

  Scene scene = GET_SCENE();

  if(zoneIndex == getTotalZoneCount() - 1)
  {
    SHIO_STORE(ZonePartitionInfoBuffer, scene.zonePartitionInfo, zoneIndex, makeUnownedZonePartitionInfo());
  }

  // The root (last 1x1 level) has no parent and is excluded from the rest.
  if(zoneIndex >= getTotalZoneCount() - 1)
  {
    return;
  }

  uint32_t instanceCount       = SHIO_LOAD(U32Buffer, scene.instanceZoneCounters, zoneIndex);
  uint32_t parentZoneIndex     = getParentZoneIndex(zoneIndex);
  uint32_t parentInstanceCount = SHIO_LOAD(U32Buffer, scene.instanceZoneCounters, parentZoneIndex);

  bool isLeafZone = zoneIndex < getLeafZoneCount();
  // Leaf zones are allowed to overflow if the parent also overflows
  bool needPartition = (instanceCount > 0) && (instanceCount <= ZONES_MAX_INSTANCES || isLeafZone)
                       && (parentInstanceCount > ZONES_MAX_INSTANCES);

  ZonePartitionInfo prev          = SHIO_LOAD(ZonePartitionInfoBuffer, scene.zonePartitionInfo, zoneIndex);
  bool              ownsPartition = (prev.ownsPartition != uint16_t(0));
  bool              stateChanged  = (ownsPartition != needPartition);

  ZonePartitionInfo info = prev;
  if(stateChanged)
  {
    uint32_t compare = needPartition ? ~0u : zoneIndex;
    uint32_t data    = needPartition ? zoneIndex : ~0u;

    uint32_t h = wangHash(zoneIndex) % GET_PARAMS().partitionCount;

    // A zone holding the GLOBAL fallback has no table entry to release.
    const bool releasesGlobal = !needPartition && prev.partitionIndex == PTLAS_PARTITION_INDEX_GLOBAL;
    if(releasesGlobal)
      h = PTLAS_PARTITION_INDEX_GLOBAL;

    uint32_t i = 0;
    while(!releasesGlobal)
    {
      uint32_t storedZoneIndex;

      storedZoneIndex = addrAtomicCompSwap(scene.zonePerPartition, U32_BYTE_OFFSET(h), compare, data);
      if(storedZoneIndex == compare)
      {
        break;
      }

      if(i % PARTITION_PROBE_REHASH_INTERVAL == PARTITION_PROBE_REHASH_INTERVAL - 1)
      {
        h = wangHash(h + i);
      }
      else
      {
        h++;
      }
      h = h % GET_PARAMS().partitionCount;

      if(i++ >= PARTITION_PROBE_LIMIT)
      {
        h = PTLAS_PARTITION_INDEX_GLOBAL;
        break;
      }
    }

    if(needPartition)
    {
      info.ownsPartition  = uint16_t(1);
      info.partitionIndex = h;
      info.isUpdated      = uint16_t(1);
      addrAtomicAdd(SHADER_OUTPUT_ADDR, FOREST_OUTPUT_UPDATED_ZONES_OFFSET, 1u);
      // The GLOBAL fallback after a failed probe holds no slot of the pool.
      if(h != PTLAS_PARTITION_INDEX_GLOBAL)
        addrAtomicAdd(SHADER_OUTPUT_ADDR, FOREST_OUTPUT_TOTAL_USED_PARTITIONS_OFFSET, 1u);
    }
    else
    {
      info.ownsPartition = uint16_t(0);
      // Keep previous partitionIndex for finalize (detect effective partition change on leaf)
      info.isUpdated = uint16_t(0);
      if(prev.partitionIndex != PTLAS_PARTITION_INDEX_GLOBAL)
        addrAtomicAdd(SHADER_OUTPUT_ADDR, FOREST_OUTPUT_TOTAL_USED_PARTITIONS_OFFSET, int(-1));
    }

    SHIO_STORE(ZonePartitionInfoBuffer, scene.zonePartitionInfo, zoneIndex, info);
  }
  else if(info.isUpdated != 0)
  {
    // Reset update flag set in the last frame.
    info.isUpdated = uint16_t(0);
    SHIO_STORE(ZonePartitionInfoBuffer, scene.zonePartitionInfo, zoneIndex, info);
  }
}
