/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// terrain_triangle_split: persistent-thread recursive triangle splitter
// =====================================================================
//
// Optional terrain pass between fine_lod and triangle_instantiate. When
// terrain_fine_lod sees a cell whose tessellation factor is too high to
// fit in a single CLAS, it appends a TerrainTriangleCluster to
// build.splitTriangles; this kernel then recursively splits those
// triangles until no edge needs more than TESSTABLE_TRI_SIZE segments, the
// largest triangle template.
//
// Persistent-thread producer/consumer queue:
//   * build.splitTriangles      - the queue (linear array)
//   * build.splitWriteCounter   - producer offset
//   * build.splitReadCounter    - consumer offset
//   * build.splitTriangleCounter- in-flight count; the kernel exits
//                                 when it reaches zero
//
// Each task can produce a variable number of children. The bit-search
// distribution mode (SPLIT_DISTRIBUTION_BIT_SEARCH, default) packs
// children tightly across the wave so a (4,2,1)-children triple
// runs as 7 packed lanes instead of 4 imbalanced loop iterations.
//
// Children that still need to split go back on splitTriangles through a
// record store followed by a device memory barrier, so a reader on the
// consumer side sees a coherent record; children that fit get a
// TemplateInstantiateInfo entry in build.tempInstantiations for the CLAS
// template instantiation pass.
//
// Dispatch shape: 1D, TRIANGLE_SPLIT_WORKGROUP = 64 threads. Run as
// persistent kernel with the producer/consumer loop above; "dispatch
// size" is whatever the host launches to keep the GPU busy until the
// counter drains.
//
// Reads:  build.splitTriangles, TERRAIN_GEOMETRY, terrainHeightMap
//         (via terrainWorldPosition), triTable.templateInstantiationSizes.
// Writes: build.splitTriangles (re-enqueue), build.tempInstantiations,
//         build.tempInstanceIDs, build.tempClusterAddresses,
//         build.blasBuildInfos[i].clasAddressCount.
// Consumed by: terrain_triangle_instantiate (CLAS templates) and
// terrain_blas_setup_insertion (per-instance cluster reference counts).
//
// Note (sharp edge): the queue records are read and written as whole
// structs with DeviceMemoryBarrier() between the write and the reader's
// load. The consumer spins on records and counters other thread groups
// write, so every raw buffer access here is globallycoherent
// (ADDR_GLOBALLY_COHERENT); a torn read shows up as the cleared sentinel
// and is retried.
//
// LOD/cluster pipeline order: see terrain_coarse_lod.comp.hlsl.

#define ADDR_GLOBALLY_COHERENT
#include "renderer/render_shaderio.h"
// Heap-only pipeline.  See terrain_shaderio.h for the central
// definitions.
#define TERRAIN_HEAP_PIPELINE
#include "terrain/terrain_shaderio.h"

#define TESSELLATION_IMPLEMENTATION

#include "terrain/terrain_tessellation.h"
#include "terrain/terrain_triangle_cluster.h"

// Mask of the lanes at or below the current one.
uint32_t waveLeMask()
{
  uint lane = WaveGetLaneIndex();
  return lane >= 31u ? 0xFFFFFFFFu : ((2u << lane) - 1u);
}

void terrainSplitProcessSubTask(TerrainTriangleCluster subgroupTasks, uint32_t taskID, uint32_t taskSubID, bool isValid)
{
  // This function handles the primary split work operating on a single child (sub-triangle) of the
  // parent input item (also sub-triangle).
  //
  // It will test if the new child requires further splitting or can be rendered as is.
  //
  // Each thread is a child (`taskSubID`) of an incoming split task (`taskID`).
  // All tasks are stored in registers across the wave within `subgroupTasks`.
  // we access what we need via shuffle.
  //
  // The last `taskSubID` may be repeated when `isValid == false`, to allow safe memory access
  // for reads.

  // pull required data from subgroupTasks
  TerrainTriangleCluster tessInfo;
  tessInfo.subPos[0]  = subgroupShuffle(subgroupTasks.subPos[0], taskID);
  tessInfo.subPos[1]  = subgroupShuffle(subgroupTasks.subPos[1], taskID);
  tessInfo.subPos[2]  = subgroupShuffle(subgroupTasks.subPos[2], taskID);
  tessInfo.edgeConfig = subgroupShuffle(subgroupTasks.edgeConfig, taskID);
  tessInfo.gridPos    = subgroupShuffle(subgroupTasks.gridPos, taskID);

  uint32_t cfg = tessInfo.edgeConfig;

  // compute tessellation factor
  uvec4 factors = uvec4(0, 0, 0, 0);

  uint32_t        geometryID = 0;
  TerrainGeometry geometry   = TERRAIN_GEOMETRY(geometryID);

  if(isValid)
  {
    // do relative positioning of triangles using fixed point math

    uvec3 vertexIndices = terrainTessConfigTriangleVertices(cfg, taskSubID);

    u16vec2 subPositions[3];
    [unroll] for(uint32_t v = 0; v < 3; v++)
    {
      subPositions[v] = unpack16(tessInfo.subPos[v]);
    }

    uvec2 cellGridPosition = uvec2(unpack16(tessInfo.gridPos)) << TESSTABLE_COORD_SHIFT;
    vec3  worldPositions[3];
    [unroll] for(uint32_t v = 0; v < 3; v++)
    {
      uvec3 bary = terrainTessConfigVertexBarycentricsFixed(cfg, vertexIndices[v]);
      uvec2 weighted = bary.x * uvec2(subPositions[0]) + bary.y * uvec2(subPositions[1]) + bary.z * uvec2(subPositions[2]);
      uvec2 rebased      = weighted >> TESSTABLE_COORD_SHIFT;
      tessInfo.subPos[v] = pack32(u16vec2(rebased));

      rebased += cellGridPosition;
      vec2 gridPosition = vec2(rebased) * (1.0f / float(TESSTABLE_COORD_MAX));

      worldPositions[v] = terrainWorldPosition(gridPosition, geometry);
    }

    factors.xyz = terrainTriangleTessFactors(worldPositions);
    factors.w   = max(max(factors.x, factors.y), factors.z);
  }

  // throw into appropriate list (per-thread only one can be true)

  bool requiresSplit   = isValid && factors.w > TESSTABLE_TRI_SIZE;
  bool requiresCluster = isValid && factors.w <= TESSTABLE_TRI_SIZE;

  uvec4    splitVote    = subgroupBallot(requiresSplit);
  uvec4    clusterVote  = subgroupBallot(requiresCluster);
  uint32_t splitCount   = subgroupBallotBitCount(splitVote);
  uint32_t clusterCount = subgroupBallotBitCount(clusterVote);

  uint32_t vertexCount     = 0;
  uint32_t clusterDataSize = 0;

  if(requiresSplit)
  {
    factors.xyz = clamp((factors.xyz + TESSTABLE_TRI_SIZE - 1) / TESSTABLE_TRI_SIZE, uvec3(1, 1, 1), uvec3(8, 8, 8));
  }

  if(requiresCluster || requiresSplit)
  {
    cfg                 = terrainTessConfig(factors.xyz, tessInfo.subPos);
    tessInfo.edgeConfig = cfg;
  }

  if(requiresCluster)
  {
    vertexCount     = terrainTessConfigVertexCount(cfg);
    clusterDataSize = SHIO_REF_LOAD(uint32_t, TERRAIN_TRI_TABLE.templateInstantiationSizes, terrainTessConfigIndex(cfg));
  }

  uint32_t vertexOffset      = subgroupExclusiveAdd(vertexCount);
  uint32_t clusterDataOffset = subgroupExclusiveAdd(clusterDataSize);

  uint32_t splitBase       = 0;
  uint32_t vertexBase      = 0;
  uint32_t clusterBase     = 0;
  uint32_t clusterDataBase = 0;

  // check for template space

  if(gl_SubgroupInvocationID == SUBGROUP_SIZE - 1)
  {
    splitBase = TERRAIN_BUILD_ATOMIC_ADD(SPLIT_WRITE_COUNTER, splitCount);
    TERRAIN_BUILD_ATOMIC_ADD(SPLIT_TRIANGLE_COUNTER, int32_t(splitCount));

    clusterBase     = TERRAIN_BUILD_ATOMIC_ADD(GEN_CLUSTER_COUNTER, clusterCount);
    vertexBase      = TERRAIN_BUILD_ATOMIC_ADD(GEN_VERTEX_COUNTER, vertexOffset + vertexCount);
    clusterDataBase = TERRAIN_BUILD_ATOMIC_ADD(GEN_CLUSTER_DATA_COUNTER, clusterDataOffset + clusterDataSize);

    if((clusterBase + clusterCount) > MAX_GENERATED_CLUSTERS || (vertexBase + vertexOffset + vertexCount) > MAX_GENERATED_VERTICES
       || (clusterDataBase + clusterDataOffset + clusterDataSize) > MAX_GENERATED_CLUSTER_DATA)
    {
      clusterBase = MAX_GENERATED_CLUSTERS;
    }
    else
    {
      clusterBase = TERRAIN_BUILD_ATOMIC_ADD(ACTUAL_CLUSTER_COUNTER, clusterCount);
    }
  }
  DeviceMemoryBarrier();

  uint32_t splitIndex = subgroupShuffle(splitBase, SUBGROUP_SIZE - 1);
  splitIndex += subgroupBallotExclusiveBitCount(splitVote);

  uint32_t clusterIndex = subgroupShuffle(clusterBase, SUBGROUP_SIZE - 1);
  clusterIndex += subgroupBallotExclusiveBitCount(clusterVote);

  vertexOffset += subgroupShuffle(vertexBase, SUBGROUP_SIZE - 1);
  clusterDataOffset += subgroupShuffle(clusterDataBase, SUBGROUP_SIZE - 1);

  if(requiresSplit && splitIndex < MAX_SPLIT_TRIANGLES)
  {
    // need to split again
    SHIO_REF_STORE(TerrainTriangleCluster, TERRAIN_BUILD.splitTriangles, splitIndex, tessInfo);
    DeviceMemoryBarrier();
  }
  else if(requiresCluster && clusterIndex < MAX_GENERATED_CLUSTERS)
  {
    // compute instanceID from grid position
    ivec2    tilePos     = ivec2(tessInfo.gridPos & 0xFFFFu, tessInfo.gridPos >> 16) / TESS_TILE_SIZE;
    uvec2    instancePos = uvec2(tilePos) / geometry.instanceStride;
    uint32_t instanceID  = instancePos.x + instancePos.y * geometry.instanceCount.x;

    TERRAIN_BLAS_INFO_ATOMIC_ADD_COUNT(instanceID, 1u);

    TemplateInstantiateInfo temp;
    terrainTriangleClusterPack(tessInfo, terrainGenVerticesGpuVa(vertexOffset), temp);
    SHIO_REF_STORE(TemplateInstantiateInfo, TERRAIN_BUILD.tempInstantiations, clusterIndex, temp);
    SHIO_REF_STORE(uint32_t, TERRAIN_BUILD.tempInstanceIDs, clusterIndex, instanceID);
    SHIO_REF_STORE(uint64_t, TERRAIN_BUILD.tempClusterAddresses, clusterIndex,
                   SHIO_ADDR_OFFSET(TERRAIN_BUILD.genClusterData, clusterDataOffset));
  }
}

// Slow path:
// process split tasks one at a time, easier code to read
#define SPLIT_DISTRIBUTION_SIMPLE 0
// otherwise distribute multiple tasks across
// the wave iterating over virtual threads
#define SPLIT_DISTRIBUTION_BIT_SEARCH 1

#define SPLIT_DISTRIBUTION SPLIT_DISTRIBUTION_BIT_SEARCH

struct TerrainSplitTask
{
  uint32_t taskID;
};

groupshared TerrainSplitTask s_tasks[TRIANGLE_SPLIT_WORKGROUP];

void terrainSplitProcessAllSubTasks(inout TerrainTriangleCluster tessInfo, bool splitValid, int32_t subCount)
{
  // Distribute new work across the wave.
  // Each task may have a variable number of threads to be run.
  // We pack them tightly over a minimum amount of wave iterations.

  // distribute new splits work across the wave
  int32_t endOffset    = subgroupInclusiveAdd(subCount);
  int32_t startOffset  = endOffset - subCount;
  int32_t totalThreads = subgroupShuffle(endOffset, SUBGROUP_SIZE - 1);
  int32_t totalRuns    = (totalThreads + SUBGROUP_SIZE - 1) / SUBGROUP_SIZE;

  const uint32_t subgroupOffset = gl_SubgroupID * gl_SubgroupSize;

  bool     hasTask    = subCount > 0;
  uvec4    taskVote   = subgroupBallot(hasTask);
  uint32_t taskCount  = subgroupBallotBitCount(taskVote);
  uint32_t taskOffset = subgroupBallotExclusiveBitCount(taskVote);

  if(hasTask)
  {
    s_tasks[subgroupOffset + taskOffset].taskID = gl_SubgroupInvocationID;
  }

  // Lanes below read entries other lanes of the wave wrote. HLSL has no wave
  // execution barrier and the waves of a group loop independently (no group
  // sync possible), so this relies on the wave running the wave-uniform code
  // here in lockstep, as every wave intrinsic of this kernel does.
  GroupMemoryBarrier();

  // two techniques, both iterate over all thread's tasks.
  // Each task can spawn a variable amount of children work threads.

#if SPLIT_DISTRIBUTION == SPLIT_DISTRIBUTION_SIMPLE
  // simple technique: do one thread's task at a time

  for(uint32_t task = 0; task < taskCount; task++)
  {
    uint32_t taskID       = s_tasks[subgroupOffset + task].taskID;
    uint32_t taskSubCount = subgroupShuffle(subCount, taskID);

    uint32_t tRuns = (taskSubCount + SUBGROUP_SIZE - 1) / SUBGROUP_SIZE;
    for(uint32_t tRun = 0; tRun < tRuns; tRun++)
    {
      uint32_t t         = gl_SubgroupInvocationID + tRun * SUBGROUP_SIZE;
      bool     taskValid = t < taskSubCount;
      uint32_t taskSubID = t;

      terrainSplitProcessSubTask(tessInfo, taskID, taskSubID, taskValid);
    }
  }

#elif SPLIT_DISTRIBUTION == SPLIT_DISTRIBUTION_BIT_SEARCH

  // Process all children of the wave's tasks packed across its lanes
  // (tasks with 4,2,1 children run as A0 A1 A2 A3 B0 B1 C0) instead of one
  // per-thread loop each. Each run finds a lane's task from the bitmask of task
  // start offsets; the offset from that start is the child index (taskSubID).

  int32_t taskBase = -1;
  for(int32_t r = 0; r < totalRuns; r++)
  {
    int32_t tFirst = r * SUBGROUP_SIZE;
    int32_t t      = tFirst + int32_t(gl_SubgroupInvocationID);

    int32_t relStart = startOffset - tFirst;
    // set bit where task starts if within current run
    uint32_t startBits = subgroupOr(splitValid && relStart >= 0 && relStart < SUBGROUP_SIZE ? (1u << uint32_t(relStart)) : 0u);

    int32_t  task   = bitCount(startBits & waveLeMask()) + taskBase;
    uint32_t taskID = s_tasks[subgroupOffset + task].taskID;

    uint32_t taskSubID    = t - subgroupShuffle(startOffset, taskID);
    uint32_t taskSubCount = subgroupShuffle(subCount, taskID);
    taskBase              = subgroupShuffle(task, SUBGROUP_SIZE - 1);  // for next iteration

    bool taskValid = taskSubID < taskSubCount;

    // do work
    terrainSplitProcessSubTask(tessInfo, taskID, taskSubID, taskValid);
  }

#endif
}

COMPUTE_ENTRY(main, TRIANGLE_SPLIT_WORKGROUP, 1, 1)
{
  // This implements a persistent kernel that implements
  // a producer/consumer loop.
  //
  // special thanks to Robert Toth for the core setup.

  // the read index for the global array of `build.splitTriangles`
  uint32_t threadReadIndex = ~0u;

  [loop] for(uint32_t pass = 0;; pass++)
  {
    // try to consume

    // if entire wave has no work, acquire new work

    if(subgroupAll(threadReadIndex == ~0u))
    {
      // pull new work
      if(subgroupElect())
      {
        threadReadIndex = TERRAIN_BUILD_ATOMIC_ADD(SPLIT_READ_COUNTER, uint32_t(SUBGROUP_SIZE));
      }
      threadReadIndex = subgroupBroadcastFirst(threadReadIndex) + gl_SubgroupInvocationID;
      threadReadIndex = threadReadIndex >= MAX_SPLIT_TRIANGLES ? ~0u : threadReadIndex;

      // if all read offsets are out of bounds, we are done for sure

      if(subgroupAll(threadReadIndex == ~0u))
      {
        break;
      }
    }

    // let's attempt to fetch some valid work from the current state of `threadReadIndex`

    bool                   threadRunnable = false;
    TerrainTriangleCluster tessInfo       = (TerrainTriangleCluster)0;

    [loop] while(true)
    {
      if(threadReadIndex != ~0u)
      {
        DeviceMemoryBarrier();
        // get split info
        tessInfo = SHIO_REF_LOAD(TerrainTriangleCluster, TERRAIN_BUILD.splitTriangles, threadReadIndex);

        // reading is ahead of writing, might not have finished writing and value is still the cleared value
        threadRunnable = terrainTriangleClusterIsValid(tessInfo);
      }

      if(subgroupAny(threadRunnable))
        break;

      // Entire wave saw no valid work.
      // We always race ahead with reads compared to writes, but we may also
      // simply have no actual tasks left.

      DeviceMemoryBarrier();
      bool isEmpty = TERRAIN_BUILD_LOAD(int32_t, SPLIT_TRIANGLE_COUNTER) == 0;

      if(subgroupAny(isEmpty))
      {
        return;
      }
    }

    // some threads have data ready to consume

    if(subgroupAny(threadRunnable))
    {
      // each thread sets up a task with a variable number of children:
      // the sub-triangles of its subdivision pattern, processed in
      // terrainSplitProcessSubTask

      int32_t threadSubCount = 0;

      if(threadRunnable)
      {
        threadSubCount = int32_t(terrainTessConfigTriangleCount(tessInfo.edgeConfig));
      }

      // Now process all tasks, we do this in a packed fashion, so that
      // we attempt to fill the wave densely. This results in processing over work
      // in multiple iterations within the wave. As a result tasks may
      // straddle the wave.

      terrainSplitProcessAllSubTasks(tessInfo, threadRunnable, threadSubCount);

      // All processed items need to decrement the global split task counter
      // and reset their complete state.

      uint32_t numRunnable = WaveActiveCountBits(threadRunnable);

      if(subgroupElect())
      {
        TERRAIN_BUILD_ATOMIC_ADD(SPLIT_TRIANGLE_COUNTER, -int32_t(numRunnable));
      }

      if(threadRunnable)
      {
        // reset read index to invalid
        threadReadIndex = ~0u;
      }
    }
  }
}
