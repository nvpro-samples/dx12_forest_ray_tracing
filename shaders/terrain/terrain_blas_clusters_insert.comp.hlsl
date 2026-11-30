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

// terrain_blas_clusters_insert: fill per-BLAS cluster reference lists
// ===================================================================
//
// Runs after terrain_blas_setup_insertion has handed each BLAS a slice
// of a single contiguous reference pool (atomicAdd). Each thread
// represents one CLAS template instantiation; it looks up which BLAS
// instance it belongs to (via build.tempInstanceIDs), atomically takes
// the next slot inside that BLAS's slice (re-using the
// clasAddressCount counter that setup_insertion zeroed), and
// writes its CLAS address into the slot.
//
// Dispatch shape: 1D, CLUSTER_BLAS_INSERT_WORKGROUP = 64 threads, one
// thread per CLAS instantiation (count is build.genClusterCounter, which
// terrain_build_setup sets to actualClusterCounter, the clusters the append
// passes accepted).
//
// Reads:  build.tempInstanceIDs, build.tempClusterAddresses,
//         build.blasBuildInfos[i].clasAddressArray (slice base).
// Writes: blasClusterAddresses (the slice this CLAS lands in),
//         blasBuildInfos[i].clasAddressCount (incremented to its
//         final value, ready for the BLAS build).
// Consumed by: the BUILD_BLAS_FROM_CLAS cluster operation ->
// terrain_write_instances.
//
// LOD/cluster pipeline order: see terrain_coarse_lod.comp.hlsl.

#include "renderer/render_shaderio.h"
// Heap-only pipeline.  See terrain_shaderio.h for the central
// definitions.
#define TERRAIN_HEAP_PIPELINE
#include "terrain/terrain_shaderio.h"

COMPUTE_ENTRY(main, CLUSTER_BLAS_INSERT_WORKGROUP, 1, 1)
{
  uint32_t rtclusterID = gl_GlobalInvocationID.x;

  // genClusterCounter holds actualClusterCounter, copied by terrain_build_setup
  // (BUILD_SETUP_*_INSTANTIATE); the append passes only count clusters that fit
  // the pools, so it is within bounds.
  uint32_t count = TERRAIN_BUILD.genClusterCounter;

  if(rtclusterID < count)
  {
    uint32_t instanceID     = SHIO_REF_LOAD(uint32_t, TERRAIN_BUILD.tempInstanceIDs, rtclusterID);
    uint64_t clusterAddress = SHIO_REF_LOAD(uint64_t, TERRAIN_BUILD.tempClusterAddresses, rtclusterID);

    uint32_t idx = TERRAIN_BLAS_INFO_ATOMIC_ADD_COUNT(instanceID, 1u);
    // The record holds the slice as a GPU virtual address; write through the shader address.
    uint64_t sliceGpuVa = SHIO_REF_LOAD(BlasBuildInfo, TERRAIN_BUILD.blasBuildInfos, instanceID).clasAddressArray;
    SHIO_STORE(uint64s_inout, terrainBlasClusterAddressesShaderAddress(sliceGpuVa), idx, clusterAddress);
  }
}
