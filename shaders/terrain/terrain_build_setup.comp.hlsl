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

// terrain_build_setup: clamp counters and prime indirect dispatches
// =================================================================
//
// Tiny housekeeping shader (one group with one thread). The
// host launches one dispatch per BUILD_SETUP_* value (FINE_LOD,
// QUAD_INSTANTIATE, TRIANGLE_INSTANTIATE, STATS) between the major
// passes to:
//
//   * clamp the atomic counters of the previous pass (e.g. fineTileCounter,
//     splitWriteCounter) to their pool sizes and reset genClusterCounter to
//     the accepted cluster count,
//   * mirror the clamped counts into the dispatchIndirect commands
//     consumed by terrain_fine_lod / terrain_*_instantiate /
//     terrain_blas_clusters_insert, and
//   * copy the final counts into the readback for the host.
//
// Dispatch shape: 1D, group size 1, gridX = 1; the actual operation
// is selected with the push data pc.terrain.buildSetup (BUILD_SETUP_*).
//
// Reads:  build.* atomic counters from previous passes.
// Writes: build.dispatch* indirect commands, readback counters.
// Consumed by: the indirect dispatches of terrain_fine_lod,
// terrain_{quad,triangle}_instantiate and terrain_blas_clusters_insert;
// terrain_triangle_split is a direct persistent dispatch that reads the
// split counters.
//
// LOD/cluster pipeline order: see terrain_coarse_lod.comp.hlsl.

#include "renderer/render_shaderio.h"
// TERRAIN_HEAP_PIPELINE activates the heap interface block in
// terrain_shaderio.h.  All bindings are sourced from the push data
// `pc.terrain.*` fields the header sets up; the buffer aliases
// (`TERRAIN_BUILD`, `TERRAIN_BUILD_STORE`, `TERRAIN_READBACK_STORE`) and
// the push selector `pc.terrain.buildSetup` are provided centrally.
#define TERRAIN_HEAP_PIPELINE
#include "terrain/terrain_shaderio.h"

DispatchIndirectCommand terrainDispatch1D(uint32_t groupCountX)
{
  DispatchIndirectCommand cmd;
  cmd.gridX = groupCountX;
  cmd.gridY = 1;
  cmd.gridZ = 1;
  return cmd;
}

COMPUTE_ENTRY(main, 1, 1, 1)
{
  if(pc.terrain.buildSetup == BUILD_SETUP_FINE_LOD)
  {
    uint32_t fineTileCount = TERRAIN_BUILD.fineTileCounter;
    TERRAIN_READBACK_STORE(uint32_t, NUM_FINE_TILES, fineTileCount);
    fineTileCount = min(fineTileCount, MAX_FINE_TILES);

    TERRAIN_BUILD_STORE(DispatchIndirectCommand, DISPATCH_FINE_LOD, terrainDispatch1D(fineTileCount));

    TERRAIN_BUILD_STORE(uint32_t, FINE_TILE_COUNTER, fineTileCount);
  }
  else if(pc.terrain.buildSetup == BUILD_SETUP_QUAD_INSTANTIATE)
  {
    TERRAIN_READBACK_STORE(uint32_t, NUM_GEN_CLUSTERS, TERRAIN_BUILD.genClusterCounter);
    uint32_t clusterCount = TERRAIN_BUILD.actualClusterCounter;
    TERRAIN_READBACK_STORE(uint32_t, NUM_ACTUAL_CLUSTERS, clusterCount);

#if TESS_USE_TRIANGLE_SPLITTING
    uint32_t splitRequests = TERRAIN_BUILD.splitWriteCounter;
    uint32_t splitCount    = min(splitRequests, MAX_SPLIT_TRIANGLES);
    // The fine LOD requests dropped past the split stack; the triangle setup
    // adds the stack's final count, so an overflow reaches the readback.
    TERRAIN_READBACK_STORE(uint32_t, NUM_SPLIT_TRIANGLES, splitRequests - splitCount);

    // prepare triangle splitting
    TERRAIN_BUILD_STORE(int32_t, SPLIT_TRIANGLE_COUNTER, int32_t(splitCount));
    TERRAIN_BUILD_STORE(uint32_t, SPLIT_WRITE_COUNTER, splitCount);
    TERRAIN_BUILD_STORE(uint32_t, SPLIT_READ_COUNTER, 0u);
#else
    // clas insertion
    TERRAIN_BUILD_STORE(DispatchIndirectCommand, DISPATCH_BLAS_TEMP_INSERT,
                        terrainDispatch1D((clusterCount + CLUSTER_BLAS_INSERT_WORKGROUP - 1) / CLUSTER_BLAS_INSERT_WORKGROUP));
#endif

    // quad cluster generation
    TERRAIN_BUILD_STORE(DispatchIndirectCommand, DISPATCH_QUAD_INSTANTIATE,
                        terrainDispatch1D((clusterCount + QUAD_INSTANTIATE_BATCHSIZE - 1) / QUAD_INSTANTIATE_BATCHSIZE));

    TERRAIN_BUILD_STORE(uint32_t, GEN_CLUSTER_COUNTER, clusterCount);
    TERRAIN_BUILD_STORE(uint32_t, QUAD_CLUSTER_COUNT, clusterCount);
  }
  else if(pc.terrain.buildSetup == BUILD_SETUP_TRIANGLE_INSTANTIATE)
  {
    // The quad setup reset genClusterCounter to the accepted quad clusters: add
    // only the split requests to the quad requests it read back, so clusters the
    // pool rejected still count toward the overflow check.
    TERRAIN_READBACK_ATOMIC_ADD(NUM_GEN_CLUSTERS, TERRAIN_BUILD.genClusterCounter - TERRAIN_BUILD.quadClusterCount);
    uint32_t clusterCount = TERRAIN_BUILD.actualClusterCounter;
    TERRAIN_READBACK_STORE(uint32_t, NUM_ACTUAL_CLUSTERS, clusterCount);

    uint32_t triangleClusterCount = clusterCount - TERRAIN_BUILD.quadClusterCount;
    TERRAIN_BUILD_STORE(uint32_t, TRIANGLE_CLUSTER_COUNT, triangleClusterCount);

    // triangle cluster generation
    TERRAIN_BUILD_STORE(DispatchIndirectCommand, DISPATCH_TRIANGLE_INSTANTIATE,
                        terrainDispatch1D((triangleClusterCount + TRIANGLE_INSTANTIATE_BATCHSIZE - 1) / TRIANGLE_INSTANTIATE_BATCHSIZE));

    TERRAIN_BUILD_STORE(DispatchIndirectCommand, DISPATCH_BLAS_TEMP_INSERT,
                        terrainDispatch1D((clusterCount + CLUSTER_BLAS_INSERT_WORKGROUP - 1) / CLUSTER_BLAS_INSERT_WORKGROUP));

    TERRAIN_BUILD_STORE(uint32_t, GEN_CLUSTER_COUNTER, clusterCount);

    TERRAIN_READBACK_STORE(uint32_t, NUM_GEN_VERTICES, TERRAIN_BUILD.genVertexCounter);
    TERRAIN_READBACK_STORE(uint32_t, NUM_GEN_CLAS_DATA, TERRAIN_BUILD.genClusterDataCounter);
    TERRAIN_READBACK_STORE(uint32_t, NUM_TRIANGLE_CLUSTERS, triangleClusterCount);
    TERRAIN_READBACK_ATOMIC_ADD(NUM_SPLIT_TRIANGLES, TERRAIN_BUILD.splitWriteCounter);
  }
  else if(pc.terrain.buildSetup == BUILD_SETUP_STATS)
  {
    TERRAIN_READBACK_STORE(uint32_t, NUM_GEN_VERTICES, TERRAIN_BUILD.genVertexCounter);
    TERRAIN_READBACK_STORE(uint32_t, NUM_GEN_CLAS_DATA, TERRAIN_BUILD.genClusterDataCounter);
  }
}
