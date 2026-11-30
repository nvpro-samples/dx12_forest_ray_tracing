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

#ifndef TERRAIN_TRI_CLUSTER_H
#define TERRAIN_TRI_CLUSTER_H

// Shader helpers for the TerrainTriangleCluster path. Used by
// terrain_fine_lod, terrain_triangle_split and
// terrain_triangle_instantiate. Provides:
//
//   * grid-position decoding from the packed uvec3 subPos / uint32_t
//     gridPos representation in TerrainTriangleCluster (terrain
//     coordinates are quantized to TESSTABLE_COORD_MAX),
//   * per-config sub-triangle vertex / barycentric / triangle-count
//     queries used by the recursive splitter to enumerate children,
//   * murmur-hash based cluster identity, which terrain_triangle_instantiate
//     uses as the CLAS cluster ID.
//
// The "all-fields == ~0u" sentinel is the queue-cleared state used by
// terrain_triangle_split's persistent producer/consumer queue (linear, no wraparound); valid
// clusters are stored whole, and terrainTriangleClusterIsValid rejects a record
// any of whose fields still holds the cleared value.

void terrainTriangleClusterGridPositions(TerrainTriangleCluster cluster, out vec2 positions[3])
{
  uvec2 cell   = uvec2(unpack16(cluster.gridPos)) << TESSTABLE_COORD_SHIFT;
  positions[0] = vec2(cell + uvec2(unpack16(cluster.subPos[0]))) * (1.0f / float(TESSTABLE_COORD_MAX));
  positions[1] = vec2(cell + uvec2(unpack16(cluster.subPos[1]))) * (1.0f / float(TESSTABLE_COORD_MAX));
  positions[2] = vec2(cell + uvec2(unpack16(cluster.subPos[2]))) * (1.0f / float(TESSTABLE_COORD_MAX));
}

bool terrainTriangleClusterIsValid(TerrainTriangleCluster cluster)
{
  return cluster.subPos[0] != ~0u && cluster.subPos[1] != ~0u && cluster.subPos[2] != ~0u && cluster.edgeConfig != ~0u
         && cluster.gridPos != ~0u;
}

uint32_t terrainTriangleClusterHash(TerrainTriangleCluster cluster)
{
  uint32_t hash = terrainMurmurHash(64684, cluster.gridPos);
  hash          = terrainMurmurHash(hash, cluster.subPos.x);
  hash          = terrainMurmurHash(hash, cluster.subPos.y);
  hash          = terrainMurmurHash(hash, cluster.subPos.z);
  return hash;
}

vec3 terrainTessDecodeBarycentrics(uint32_t vtx)
{
  uvec2 uv;
  uv.x = vtx & 0xFFFF;
  uv.y = vtx >> 16;
  vec3 wuv;
  wuv.y = float(uv.x) / float(TESSTABLE_COORD_MAX);
  wuv.z = float(uv.y) / float(TESSTABLE_COORD_MAX);
  wuv.x = 1.0 - wuv.y - wuv.z;
  return wuv;
}

uint32_t terrainTessConfigIndex(uint32_t cfg)
{
  return cfg & (~(1u << 15));
}

uint32_t terrainTessConfig(uvec3 intFactors, inout uvec3 vertexPositions)
{
  // sort largest first
  uint32_t maxFactor = max(max(intFactors.x, intFactors.y), intFactors.z);

  if(maxFactor == intFactors.y)
  {
    intFactors      = intFactors.yzx;
    vertexPositions = vertexPositions.yzx;
  }
  else if(maxFactor == intFactors.z)
  {
    intFactors      = intFactors.zxy;
    vertexPositions = vertexPositions.zxy;
  }

  uint32_t idx = intFactors.x + intFactors.y * TESSTABLE_TRI_LOOKUP_SIZE + intFactors.z * TESSTABLE_TRI_LOOKUP_SIZE * TESSTABLE_TRI_LOOKUP_SIZE
                 - (1 + TESSTABLE_TRI_LOOKUP_SIZE + TESSTABLE_TRI_LOOKUP_SIZE * TESSTABLE_TRI_LOOKUP_SIZE);

  if(intFactors.z > intFactors.y)
  {
    idx |= 1u << 15;
  }

  return idx;
}

bool terrainTessIsFlipped(uint32_t cfg)
{
  return (cfg & (1u << 15)) != 0;
}

vec2 terrainTessInterpolate(vec2 base[3], vec3 wuv)
{
  precise vec2 res = base[0] * wuv.x + base[1] * wuv.y + base[2] * wuv.z;
  return res;
}

uint32_t terrainTessConfigTriangleCount(uint32_t cfg)
{
  TessTableEntry entry = SHIO_REF_LOAD(TessTableEntry, TERRAIN_TRI_TABLE.entries, terrainTessConfigIndex(cfg));

  return uint32_t(entry.numTriangles);
}

uint32_t terrainTessConfigVertexCount(uint32_t cfg)
{
  TessTableEntry entry = SHIO_REF_LOAD(TessTableEntry, TERRAIN_TRI_TABLE.entries, terrainTessConfigIndex(cfg));

  return uint32_t(entry.numVertices);
}

uvec3 terrainTessConfigTriangleVertices(uint32_t cfg, uint32_t tri)
{
  TessTableEntry entry = SHIO_REF_LOAD(TessTableEntry, TERRAIN_TRI_TABLE.entries, terrainTessConfigIndex(cfg));

  uint32_t triPacked  = SHIO_REF_LOAD(uint32_t, TERRAIN_TRI_TABLE.triangles, entry.firstTriangle + tri);
  uvec4    triIndices = unpack8(triPacked);
  uvec3    indices    = triIndices.xyz;
  if(terrainTessIsFlipped(cfg))
    indices = indices.xzy;

  return indices;
}

uvec3 terrainTessConfigVertexBarycentricsFixed(uint32_t cfg, uint32_t vert)
{
  TessTableEntry entry        = SHIO_REF_LOAD(TessTableEntry, TERRAIN_TRI_TABLE.entries, terrainTessConfigIndex(cfg));
  uint32_t       vertexPacked = SHIO_REF_LOAD(uint32_t, TERRAIN_TRI_TABLE.vertices, entry.firstVertex + vert);

  uvec3 wuv;
  wuv.yz = uvec2(unpack16(vertexPacked));
  wuv.x  = TESSTABLE_COORD_MAX - wuv.y - wuv.z;

  if(terrainTessIsFlipped(cfg))
    wuv = wuv.yxz;

  return wuv;
}

vec3 terrainTessConfigVertexBarycentrics(uint32_t cfg, uint32_t vert)
{
  TessTableEntry entry        = SHIO_REF_LOAD(TessTableEntry, TERRAIN_TRI_TABLE.entries, terrainTessConfigIndex(cfg));
  uint32_t       vertexPacked = SHIO_REF_LOAD(uint32_t, TERRAIN_TRI_TABLE.vertices, entry.firstVertex + vert);

  vec3 wuv = terrainTessDecodeBarycentrics(vertexPacked);
  if(terrainTessIsFlipped(cfg))
    wuv = wuv.yxz;

  return wuv;
}

#endif
