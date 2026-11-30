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

// terrain_blas_setup_insertion: per-BLAS slice of cluster slots
// ==============================================================
//
// Bridge between CLAS template instantiation and the per-instance BLAS
// build. The tessellation passes (the LOD tilings and
// terrain_triangle_split) atomically incremented
// blasBuildInfos[i].clasAddressCount as they emitted clusters. This
// kernel gives each BLAS a contiguous slice of the shared
// blasClusterAddresses pool with one atomic add of its count, and resets
// the per-BLAS counter to zero so terrain_blas_clusters_insert can
// re-increment it as it fills the slice with CLAS addresses.
//
// Dispatch shape: 1D, BLAS_BUILD_SETUP_WORKGROUP = 64 threads, one
// thread per BLAS instance.
//
// Reads:  build.blasBuildInfos[i].clasAddressCount.
// Writes: build.blasBuildInfos[i].clasAddressArray (GPU virtual address
//         of the slice), resets clasAddressCount to 0.
// Consumed by: terrain_blas_clusters_insert (which fills the slices)
// and the indirect BLAS build (which uses the slice address + filled
// count).
//
// LOD/cluster pipeline order: see terrain_coarse_lod.comp.hlsl.

#include "renderer/render_shaderio.h"
// Heap-only pipeline.  See terrain_shaderio.h for the central
// definitions.
#define TERRAIN_HEAP_PIPELINE
#include "terrain/terrain_shaderio.h"

COMPUTE_ENTRY(main, BLAS_BUILD_SETUP_WORKGROUP, 1, 1)
{
  uint32_t instanceID = gl_GlobalInvocationID.x;

  if(instanceID < TERRAIN_BUILD.numInstances)
  {
    BlasBuildInfo blasInfo         = SHIO_REF_LOAD(BlasBuildInfo, TERRAIN_BUILD.blasBuildInfos, instanceID);
    uint32_t      referencesCount  = blasInfo.clasAddressCount;
    uint32_t      referencesOffset = TERRAIN_BUILD_ATOMIC_ADD(BLAS_CLUSTER_COUNTER, referencesCount);
    // reset count for insertion pass
    blasInfo.clasAddressCount  = 0;
    blasInfo.clasAddressStride = 8;
    blasInfo.clasAddressArray  = terrainBlasClusterAddressesGpuVa(referencesOffset);
    SHIO_REF_STORE(BlasBuildInfo, TERRAIN_BUILD.blasBuildInfos, instanceID, blasInfo);
  }
}
