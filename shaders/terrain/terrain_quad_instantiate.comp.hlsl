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

// terrain_quad_instantiate: CLAS template instantiation for quad clusters
// =======================================================================
//
// Runs after terrain_coarse_lod / terrain_fine_lod for the quad-cluster
// path (TerrainQuadCluster, one cluster per cell, or up to 16 per coarse tile).
// Unpacks each TerrainQuadCluster that terrain_coarse_lod / terrain_fine_lod
// packed into build.tempInstantiations, writes its displaced vertices to
// build.genVertices and replaces the record with the CLAS template
// instantiation arguments (TemplateInstantiateInfo), so the
// INSTANTIATE_CLUSTER_TEMPLATES operation can build the CLAS without a gather
// pass.
//
// QUAD_INSTANTIATE_BATCHSIZE > 1 lets one group handle multiple
// low-tessellated quads at once; this matters because low-tess clusters
// otherwise leave most lanes idle.
//
// Dispatch shape: 1D, indirect via build.dispatchQuadInstantiate.
// Reads:  build.tempInstantiations (TerrainQuadClusters packed by
//         terrain_coarse_lod / terrain_fine_lod) and the tessTable
//         pre-built CLAS templates.
// Writes: build.tempInstantiations (instantiation arguments) and the
//         displaced vertex positions in build.genVertices.
// Consumed by: the cluster template instantiation (CLAS build) followed
// by terrain_blas_setup_insertion -> terrain_blas_clusters_insert ->
// BLAS build -> terrain_write_instances.
//
// LOD/cluster pipeline order: see terrain_coarse_lod.comp.hlsl.

#include "renderer/render_shaderio.h"
// Heap-only pipeline.  See terrain_shaderio.h for the central definitions.
#define TERRAIN_HEAP_PIPELINE
#include "terrain/terrain_shaderio.h"

#if QUAD_INSTANTIATE_BATCHSIZE > 1

#define QUAD_INSTANTIATE_GROUP_SIZE (QUAD_INSTANTIATE_BATCHSIZE * SUBGROUP_SIZE)
#define SUBGROUP_COUNT (QUAD_INSTANTIATE_BATCHSIZE)
#define VERTEX_LOOP_STRIDE SUBGROUP_SIZE

#else

#define QUAD_INSTANTIATE_WORKGROUP 64
#define QUAD_INSTANTIATE_GROUP_SIZE QUAD_INSTANTIATE_WORKGROUP
#define VERTEX_LOOP_STRIDE QUAD_INSTANTIATE_WORKGROUP

#endif

#define TESSELLATION_IMPLEMENTATION
// MAT_EVAL_TEXTURE(idx) comes from terrain_shaderio.h's TERRAIN_HEAP_PIPELINE
// block.

#include "terrain/terrain_tessellation.h"
#include "terrain/terrain_quad_cluster.h"

COMPUTE_ENTRY(main, QUAD_INSTANTIATE_GROUP_SIZE, 1, 1)
{
  uint32_t geometryID = 0;
#if QUAD_INSTANTIATE_BATCHSIZE > 1
  uint32_t laneID    = gl_SubgroupInvocationID;
  uint32_t clusterID = gl_WorkGroupID.x * SUBGROUP_COUNT + gl_SubgroupID;
  // The last group's trailing subgroups have no cluster; they still reach the group barrier below.
  const bool clusterValid = clusterID < TERRAIN_BUILD.quadClusterCount;
#else
  uint32_t   laneID       = gl_LocalInvocationID.x;
  uint32_t   clusterID    = gl_WorkGroupID.x;
  const bool clusterValid = true;
#endif

  TerrainGeometry         geometry = TERRAIN_GEOMETRY(geometryID);
  TemplateInstantiateInfo tempInfo = (TemplateInstantiateInfo)0;
  if(clusterValid)
  {
    tempInfo = SHIO_REF_LOAD(TemplateInstantiateInfo, TERRAIN_BUILD.tempInstantiations, clusterID);
  }

  // Every invocation of the cluster reads the packed cluster before lane 0
  // overwrites it with the instantiation arguments. HLSL has no wave-scope
  // barrier, so the whole group synchronizes.
  DeviceMemoryBarrierWithGroupSync();
  if(!clusterValid)
  {
    return;
  }

  TerrainQuadCluster cluster     = terrainQuadClusterUnpack(tempInfo);
  uint32_t           vertexCount = terrainQuadClusterVertexCount(cluster);

  if(laneID == 0)
  {
    uint32_t hash = terrainMurmurHash(64684, pack32(cluster.gridPos));
    hash          = terrainMurmurHash(hash, pack32(cluster.quadOffset));

    tempInfo.clusterIdOffset = hash;

    tempInfo.geometryIndexOffset = 0;
    tempInfo.vertexBufferStride  = 12;
    tempInfo.clusterTemplate =
        SHIO_REF_LOAD(uint64_t, TERRAIN_TESS_TABLE.templateAddresses, terrainTessTemplateIndex(cluster.clusterSize));
    SHIO_REF_STORE(TemplateInstantiateInfo, TERRAIN_BUILD.tempInstantiations, clusterID, tempInfo);
  }

  vec3 cellPos  = vec3(cluster.gridPos.x, 0, cluster.gridPos.y);
  vec3 cellSize = vec3(cluster.gridSize.x, 0, cluster.gridSize.y);

  // The record carries the GPU virtual address of the vertex range; write it through the shader address.
  uint64_t vertexAddress = terrainGenVerticesShaderAddress(tempInfo.vertexBuffer);

  for(uint16_t vertexID = uint16_t(laneID); vertexID < vertexCount; vertexID += uint16_t(VERTEX_LOOP_STRIDE))
  {
    u16vec2 vertexIdx = terrainQuadClusterLinearToIndex2D(cluster, vertexID) + cluster.quadOffset;

    // uv is within tile
    vec2 uv = gridSamplerUV(cluster.edgeSegments, vertexIdx, CLUSTER_PATTERN_REGULAR);
    vec3 oPos = (cellPos + vec3(uv.x, 0, uv.y) * cellSize) * vec3(geometry.gridToPhysical.x, 0, geometry.gridToPhysical.y);

    oPos.y = terrainSampleHeightMap(oPos.xz, geometry.physicalToTexture, geometry.heightScale);

    // Water XZ from the UNDISPLACED position.
    //
    // oPos is about to be moved along the surface normal by the bed's
    // displacement, and that normal has a horizontal component which varies
    // at the displacement's own centimeter scale. Feeding that XZ to the wave
    // jitters its phase at bed-detail frequency, so the water surface picks up
    // the bed's high-frequency structure and shatters into facets -- worst
    // close to the camera, which is where the fine displacement path is live.
    // The wave belongs to the water plane and must be evaluated where that
    // plane is, not where the ground under it ended up.
    vec2 waterXZ = oPos.xz + geometry.instanceOffset;

    // Displace along the heightmap normal, at every distance.
    {
      vec3 normal = terrainNormalFromHeightAtWorldPos(oPos.xz, geometry.physicalToTexture, geometry.heightScale);
      float disp = terrainSampleTriplanarDisplacementMultiForGeometry(oPos, normal, geometry.physicalToTexture, geometryID);
      oPos += normal * disp;
    }

    // Standing water is a plane; clip the finished surface to it.
    oPos.y = terrainWaterClamp(oPos.y, oPos.xz * geometry.physicalToTexture, waterXZ, TERRAIN_BUILD.timeMs,
                               TERRAIN_BUILD.windEmitters, TERRAIN_BUILD.windEmitterCount, TERRAIN_BUILD.viewPos.xz,
                               TERRAIN_BUILD.windVelocity, TERRAIN_BUILD.windResolution, TERRAIN_BUILD.windGridSize);

#if TESS_QUANTIZED_BOX
    oPos = clamp(oPos * geometry.invBoxScale + 0.5f, vec3(0.5f, 0.5f, 0.5f),
                 vec3(uintBitsToFloat(0x3f7fffff), uintBitsToFloat(0x3f7fffff), uintBitsToFloat(0x3f7fffff)));
#endif

    SHIO_STORE(vec3s_inout, vertexAddress, uint32_t(vertexID), oPos);
  }
}
