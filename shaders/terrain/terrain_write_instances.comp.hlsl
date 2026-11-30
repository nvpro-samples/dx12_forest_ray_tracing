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

// terrain_write_instances: emit terrain TLAS / PTLAS instances
// ============================================================
//
// Final terrain pass. For each terrain instance built this frame
// (one per instanceStride block of coarse tiles), writes either a
// PtlasWriteInstance record (PTLAS path) or a TlasInstanceDesc
// (regular TLAS path) pointing at the BLAS just built by
// terrain_blas_clusters_insert + the cluster BLAS build.
//
// When the terrain is disabled (build.enabled != 1), the shader writes a
// zeroed transform with mask = 0 so the instance is effectively hidden
// without removing it from the instance pool.
//
// Dispatch shape: 1D, TERRAIN_INSTANCES_WORKGROUP = 64 threads, one
// thread per terrain instance.
//
// Reads:  build.blasBuildAddresses (BLAS GPU virtual address per
//         instance), TERRAIN_GEOMETRY(0) (instance offset / box
//         scale), build.{tlasInstanceDescriptors,writeInstances}
//         depending on useRegularTlas.
// Writes: writeInstances + writeInstancesCounterAddress (PTLAS) OR
//         tlasInstanceDescriptors (regular TLAS),
//         scene.perInstanceIndexMetadata for the renderer.
// Consumed by: PTLAS / TLAS build downstream.
//
// LOD/cluster pipeline order: see terrain_coarse_lod.comp.hlsl.

// Heap-only pipeline.  See terrain_shaderio.h for the central definitions
// of `TERRAIN_BUILD` (TerrainBuilding load) and `TERRAIN_GEOMETRY`.
#define TERRAIN_HEAP_PIPELINE
#include "terrain/terrain_shaderio.h"
#include "scene/instance_records.h"

// No any-hit shader runs on the terrain, so both record kinds force opaque and
// draw both faces.
static const uint32_t kTerrainTlasInstanceFlags  = TLAS_INSTANCE_FLAG_FORCE_OPAQUE | TLAS_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE;
static const uint32_t kTerrainPtlasInstanceFlags = PTLAS_INSTANCE_FLAG_FORCE_OPAQUE | PTLAS_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE;

void terrainWriteMergedInstance(uint32_t threadID, bool enabled)
{
  TerrainGeometry geometry  = TERRAIN_GEOMETRY(0);
  mat3x4          transform = mat3x4Cols(vec4(1, 0, 0, 0), vec4(0, 1, 0, 0), vec4(0, 0, 1, 0));
#if TESS_QUANTIZED_BOX
  transform.c[0].x = geometry.boxScale.x;
  transform.c[1].y = geometry.boxScale.y;
  transform.c[2].z = geometry.boxScale.z;

  transform.c[0].w = geometry.instanceOffset.x - geometry.boxScale.x * 0.5;
  transform.c[1].w = -geometry.boxScale.y * 0.5;
  transform.c[2].w = geometry.instanceOffset.y - geometry.boxScale.z * 0.5;
#else
  transform.c[0].w = geometry.instanceOffset.x;
  transform.c[2].w = geometry.instanceOffset.y;
#endif

  // 0xFF: the terrain keeps RT_INSTANCE_VISIBILITY_SELECTED_BIT, so the RT
  // filter views show the isolated plant on its ground.
  uint32_t instanceMask   = enabled ? 0xFFu : 0x0u;
  uint64_t accelStructure = enabled ? SHIO_REF_LOAD(uint64_t, TERRAIN_BUILD.blasBuildAddresses, threadID) : uint64_t(0);

  if(!enabled)
  {
    transform = zeroTransform3x4();
  }


  uint32_t instanceID    = TERRAIN_BUILD.baseInstanceIndex + threadID;
  uint32_t instanceIndex = TERRAIN_BUILD.uniqueInstanceIndex + threadID;

  PerInstanceIndexMetadata metadata          = (PerInstanceIndexMetadata)0;
  metadata.instanceForestPlantIndex_updated = 0x7FFFFFFF;
  metadata.packedPixelCounters              = 0u;
  metadata.previousTransform                = transform;

  if(TERRAIN_BUILD.useRegularTlas != 0)
  {
    // Regular TLAS: Write instance descriptor directly
    TlasInstanceDesc instanceDesc =
        makeTlasInstanceDesc(transform, instanceID, instanceMask, TERRAIN_BUILD.hitGroupIndex, kTerrainTlasInstanceFlags, accelStructure);

    addrStore(TERRAIN_BUILD.tlasInstanceDescriptors, instanceIndex, instanceDesc);

    metadata.partitionIndex_flags   = 0 | (INSTANCE_FLAG_NONE << 24);
    metadata.instanceWriteIndex_lod = 0 | (INSTANCE_LOD_TERRAIN_OR_LIGHT << 24);
  }
  else
  {
    uint32_t instanceWriteIndex = addrAtomicAdd(TERRAIN_BUILD.writeInstancesCounterAddress, 0u, 1u);

    const uint32_t     partitionIndex = TERRAIN_BUILD.useGlobalPartition == 1 ? PTLAS_PARTITION_INDEX_GLOBAL : 0u;
    PtlasWriteInstance instanceData   = makePtlasWriteInstance(transform, instanceID, instanceMask, TERRAIN_BUILD.hitGroupIndex,
                                                               kTerrainPtlasInstanceFlags, instanceIndex, partitionIndex, accelStructure);

    addrStore(TERRAIN_BUILD.writeInstances, instanceWriteIndex, instanceData);

    metadata.partitionIndex_flags   = (instanceData.partitionIndex & 0x00FFFFFFu) | (INSTANCE_FLAG_NONE << 24);
    metadata.instanceWriteIndex_lod = instanceWriteIndex | (INSTANCE_LOD_TERRAIN_OR_LIGHT << 24);
  }

  addrStore(addrLoad<Scene>(TERRAIN_BUILD.scene).perInstanceIndexMetadata, instanceIndex, metadata);
}


COMPUTE_ENTRY(main, TERRAIN_INSTANCES_WORKGROUP, 1, 1)
{
  uint32_t threadID = gl_GlobalInvocationID.x;
  if(threadID >= TERRAIN_BUILD.numInstances)
  {
    return;
  }

  terrainWriteMergedInstance(threadID, TERRAIN_BUILD.enabled == 1);
}
