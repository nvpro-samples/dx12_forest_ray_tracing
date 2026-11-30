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

#ifndef TERRAIN_TILINGS_H
#define TERRAIN_TILINGS_H

// Tile / cluster coordinate-system helpers shared by terrain_coarse_lod
// and terrain_fine_lod. ClusterTiling pairs a tiling size (number of
// tiles in x/y) with a per-tile cluster size (quads in x/y), so each
// tile is clusterSize x clusterSize quads with an extra row+column of
// vertices on the trailing edge for seamless joins. The helpers turn
// row-major cluster/vertex indices into 2D coordinates and back, and
// also provide the terrainSubgroupAppendQuadClusters /
// terrainSubgroupAppendMixedClusters routines used by both coarse and fine
// LOD passes to append their cells' clusters in a divergence-friendly way.

struct ClusterTiling
{
  u16vec2 tilingSize;   // number of tiles in x and y direction
  u16vec2 clusterSize;  // number of quads in x and y direction inside tile
};

uint32_t clusterTilingClusterCount(ClusterTiling tiling)
{
  return uint32_t(tiling.tilingSize.x) * uint32_t(tiling.tilingSize.y);
}

uint32_t clusterTilingClusterVertexCount(ClusterTiling tiling)
{
  return (uint32_t(tiling.clusterSize.x) + 1u) * (uint32_t(tiling.clusterSize.y) + 1u);
}

u16vec2 clusterTilingClusterIndex2D(ClusterTiling tiling, uint32_t rowMajorIndex)
{
  return u16vec2(uint16_t(rowMajorIndex % tiling.tilingSize.x), uint16_t(rowMajorIndex / tiling.tilingSize.x));
}

u16vec2 clusterTilingQuadOffset2D(ClusterTiling tiling, uint32_t rowMajorIndex)
{
  return clusterTilingClusterIndex2D(tiling, rowMajorIndex) * u16vec2(tiling.clusterSize.x, tiling.clusterSize.y);
}

#define SURFACE_TILING_REGULAR 0
#define SURFACE_TILING_RIGHT 1
#define SURFACE_TILING_TOP 2
#define SURFACE_TILING_CORNER 3
#define SURFACE_TILING_N_SUB_TILINGS 4

#define CELL_N_LANES 4

#if CELL_N_LANES != SURFACE_TILING_N_SUB_TILINGS
#error "illegal configuration"
#endif

struct SurfaceTiling
{
  ClusterTiling subTilings[SURFACE_TILING_N_SUB_TILINGS];
  u16vec2       quadOffsets[SURFACE_TILING_N_SUB_TILINGS];  // quad offset of the tiling in x and y direction
};

u16vec2 surfaceTilingClusterOffset(SurfaceTiling tiling, uint32_t tilingIndex, uint32_t iCluster)
{
  return u16vec2(tiling.quadOffsets[tilingIndex] + clusterTilingQuadOffset2D(tiling.subTilings[tilingIndex], iCluster));
}


void surfaceTilingInit(out SurfaceTiling ret, uint16_t surfaceSizeX, uint16_t surfaceSizeY)
{
  u16vec2  surfaceSize        = u16vec2(surfaceSizeX, surfaceSizeY);
  uint16_t targetEdgeSegments = uint16_t(8u);

  u16vec2 regularGridSize;
  u16vec2 modCluster;
  {
    u16vec2 divClusters = u16vec2(uint16_t(surfaceSize.x / targetEdgeSegments), uint16_t(surfaceSize.y / targetEdgeSegments));
    modCluster = u16vec2(uint16_t(surfaceSize.x % targetEdgeSegments), uint16_t(surfaceSize.y % targetEdgeSegments));

    uint32_t maxEdgeSegments = uint32_t(TESSTABLE_QUAD_SIZE);
    if(divClusters.x > 0u && modCluster.x + targetEdgeSegments <= uint16_t(maxEdgeSegments))
    {
      divClusters.x -= uint16_t(1u);
      modCluster.x += targetEdgeSegments;
    }
    if(divClusters.y > 0u && modCluster.y + targetEdgeSegments <= uint16_t(maxEdgeSegments))
    {
      divClusters.y -= uint16_t(1u);
      modCluster.y += targetEdgeSegments;
    }
    regularGridSize = divClusters;
  }

  ret.subTilings[SURFACE_TILING_REGULAR].tilingSize  = regularGridSize;
  ret.subTilings[SURFACE_TILING_REGULAR].clusterSize = u16vec2(targetEdgeSegments, targetEdgeSegments);
  ret.quadOffsets[SURFACE_TILING_REGULAR]            = u16vec2(uint16_t(0u), uint16_t(0u));

  ret.subTilings[SURFACE_TILING_RIGHT].tilingSize  = u16vec2(uint16_t(1u), regularGridSize.y);
  ret.subTilings[SURFACE_TILING_RIGHT].clusterSize = u16vec2(modCluster.x, targetEdgeSegments);
  ret.quadOffsets[SURFACE_TILING_RIGHT]            = u16vec2(uint16_t(regularGridSize.x * targetEdgeSegments), uint16_t(0u));

  ret.subTilings[SURFACE_TILING_TOP].tilingSize  = u16vec2(regularGridSize.x, uint16_t(1u));
  ret.subTilings[SURFACE_TILING_TOP].clusterSize = u16vec2(targetEdgeSegments, modCluster.y);
  ret.quadOffsets[SURFACE_TILING_TOP]            = u16vec2(uint16_t(0u), uint16_t(regularGridSize.y * targetEdgeSegments));

  ret.subTilings[SURFACE_TILING_CORNER].tilingSize  = u16vec2(uint16_t(1u), uint16_t(1u));
  ret.subTilings[SURFACE_TILING_CORNER].clusterSize = modCluster;
  ret.quadOffsets[SURFACE_TILING_CORNER] =
      u16vec2(uint16_t(regularGridSize.x * targetEdgeSegments), uint16_t(regularGridSize.y * targetEdgeSegments));
}

// Publishes one quad cluster: packed cluster record, CLAS destination address
// and owning instance, at slot `clusterIndex`.
void terrainWriteQuadCluster(TerrainQuadCluster quadCluster, uint32_t clusterIndex, uint32_t vertexOffset, uint32_t clusterDataOffset, uint32_t instanceID)
{
  TemplateInstantiateInfo temp;
  terrainQuadClusterPack(quadCluster, terrainGenVerticesGpuVa(vertexOffset), temp);
  SHIO_REF_STORE(TemplateInstantiateInfo, TERRAIN_BUILD.tempInstantiations, clusterIndex, temp);
  SHIO_REF_STORE(uint64_t, TERRAIN_BUILD.tempClusterAddresses, clusterIndex,
                 SHIO_ADDR_OFFSET(TERRAIN_BUILD.genClusterData, clusterDataOffset));
  SHIO_REF_STORE(uint32_t, TERRAIN_BUILD.tempInstanceIDs, clusterIndex, instanceID);
}


void terrainSubgroupAppendQuadClusters(uint32_t laneID,
                                       uint32_t cellLaneID,
                                       uint32_t lastLaneID,
                                       u16vec4  edgeSegments,
                                       uint32_t cellIndex,
                                       u16vec2  gridPos,
                                       u16vec2  gridSize,
                                       uint32_t instanceID)
{
  SurfaceTiling tiling;
  surfaceTilingInit(tiling, max(edgeSegments.x, edgeSegments.z), max(edgeSegments.y, edgeSegments.w));

  uint32_t clusterCount    = 0;
  uint32_t vertexCount     = 0;
  uint32_t clusterDataSize = 0;
  uint32_t templateIndex   = 0;

  clusterCount    = clusterTilingClusterCount(tiling.subTilings[cellLaneID]);
  vertexCount     = clusterTilingClusterVertexCount(tiling.subTilings[cellLaneID]);
  templateIndex   = terrainTessTemplateIndex(tiling.subTilings[cellLaneID].clusterSize);
  clusterDataSize = SHIO_REF_LOAD(uint32_t, TERRAIN_TESS_TABLE.templateInstantiationSizes, templateIndex);

  uint32_t clusterIndex      = subgroupExclusiveAdd(clusterCount);
  uint32_t vertexOffset      = subgroupExclusiveAdd(vertexCount * clusterCount);
  uint32_t clusterDataOffset = subgroupExclusiveAdd(clusterDataSize * clusterCount);

  uint32_t clusterBase     = 0;
  uint32_t vertexBase      = 0;
  uint32_t clusterDataBase = 0;

  if(laneID == lastLaneID)
  {
    clusterBase = TERRAIN_BUILD_ATOMIC_ADD(GEN_CLUSTER_COUNTER, clusterIndex + clusterCount);
    vertexBase  = TERRAIN_BUILD_ATOMIC_ADD(GEN_VERTEX_COUNTER, vertexOffset + vertexCount * clusterCount);
    clusterDataBase = TERRAIN_BUILD_ATOMIC_ADD(GEN_CLUSTER_DATA_COUNTER, clusterDataOffset + clusterDataSize * clusterCount);

    if((clusterBase + clusterIndex + clusterCount) > MAX_GENERATED_CLUSTERS
       || (vertexBase + vertexOffset + vertexCount * clusterCount) > MAX_GENERATED_VERTICES
       || (clusterDataBase + clusterDataOffset + clusterDataSize * clusterCount) > MAX_GENERATED_CLUSTER_DATA)
    {
      clusterBase = MAX_GENERATED_CLUSTERS;
    }
    else
    {
      // these must be valid
      TERRAIN_BLAS_INFO_ATOMIC_ADD_COUNT(instanceID, clusterIndex + clusterCount);
      clusterBase = TERRAIN_BUILD_ATOMIC_ADD(ACTUAL_CLUSTER_COUNTER, clusterIndex + clusterCount);
    }
  }

  clusterIndex += subgroupShuffle(clusterBase, lastLaneID);
  vertexOffset += subgroupShuffle(vertexBase, lastLaneID);
  clusterDataOffset += subgroupShuffle(clusterDataBase, lastLaneID);

  if(clusterIndex < MAX_GENERATED_CLUSTERS)
  {
    for(uint32_t i = 0; i < clusterCount; i++)
    {
      TerrainQuadCluster quadCluster;
      quadCluster.gridPos      = gridPos;
      quadCluster.quadOffset   = surfaceTilingClusterOffset(tiling, cellLaneID, i);
      quadCluster.clusterSize  = tiling.subTilings[cellLaneID].clusterSize;
      quadCluster.gridSize     = gridSize;
      quadCluster.edgeSegments = edgeSegments;
      quadCluster.cellIndex    = cellIndex;

      terrainWriteQuadCluster(quadCluster, clusterIndex, vertexOffset, clusterDataOffset, instanceID);

      clusterIndex++;
      clusterDataOffset += clusterDataSize;
      vertexOffset += vertexCount;
    }
  }
}

#if TESS_USE_TRIANGLE_SPLITTING && defined(TERRAIN_TRI_CLUSTER_H)

void terrainSubgroupAppendMixedClusters(uint32_t laneID,
                                        uint32_t cellLaneID,
                                        uint32_t lastLaneID,
                                        u16vec4  edgeSegments,
                                        uint32_t diagonalSplit,
                                        uint32_t cellIndex,
                                        u16vec2  gridPos,
                                        u16vec2  gridSize,
                                        uint32_t instanceID)
{
  uint32_t vertexCount     = 0;
  uint32_t clusterDataSize = 0;

  ClusterTiling tiling;
  tiling.tilingSize  = u16vec2(uint16_t(1u), uint16_t(1u));
  tiling.clusterSize = u16vec2(max(edgeSegments.x, edgeSegments.z), max(edgeSegments.y, edgeSegments.w));

  bool usesTriangles = diagonalSplit != 0 && cellLaneID < 2;
  bool usesQuads     = diagonalSplit == 0 && cellLaneID == 0;

  uvec4 voteTriangles = subgroupBallot(usesTriangles);
  uvec4 voteQuads     = subgroupBallot(usesQuads);

  uint32_t splitSum   = subgroupBallotBitCount(voteTriangles);
  uint32_t clusterSum = subgroupBallotBitCount(voteQuads);

  if(usesQuads)
  {
    uint32_t templateIndex = 0;
    vertexCount            = clusterTilingClusterVertexCount(tiling);
    templateIndex          = terrainTessTemplateIndex(tiling.clusterSize);
    clusterDataSize        = SHIO_REF_LOAD(uint32_t, TERRAIN_TESS_TABLE.templateInstantiationSizes, templateIndex);
  }

  uint32_t splitIndex        = subgroupBallotExclusiveBitCount(voteTriangles);
  uint32_t clusterIndex      = subgroupBallotExclusiveBitCount(voteQuads);
  uint32_t vertexOffset      = subgroupExclusiveAdd(vertexCount);
  uint32_t clusterDataOffset = subgroupExclusiveAdd(clusterDataSize);

  uint32_t splitBase       = 0;
  uint32_t clusterBase     = 0;
  uint32_t vertexBase      = 0;
  uint32_t clusterDataBase = 0;

  if(laneID == lastLaneID)
  {
    splitBase       = TERRAIN_BUILD_ATOMIC_ADD(SPLIT_WRITE_COUNTER, splitSum);
    clusterBase     = TERRAIN_BUILD_ATOMIC_ADD(GEN_CLUSTER_COUNTER, clusterSum);
    vertexBase      = TERRAIN_BUILD_ATOMIC_ADD(GEN_VERTEX_COUNTER, vertexOffset + vertexCount);
    clusterDataBase = TERRAIN_BUILD_ATOMIC_ADD(GEN_CLUSTER_DATA_COUNTER, clusterDataOffset + clusterDataSize);

    if((clusterBase + clusterSum) > MAX_GENERATED_CLUSTERS || (vertexBase + vertexOffset + vertexCount) > MAX_GENERATED_VERTICES
       || (clusterDataBase + clusterDataOffset + clusterDataSize) > MAX_GENERATED_CLUSTER_DATA)
    {
      clusterBase = MAX_GENERATED_CLUSTERS;
    }
    else
    {
      // these must be valid
      TERRAIN_BLAS_INFO_ATOMIC_ADD_COUNT(instanceID, clusterSum);
      clusterBase = TERRAIN_BUILD_ATOMIC_ADD(ACTUAL_CLUSTER_COUNTER, clusterSum);
    }
  }

  splitIndex += subgroupShuffle(splitBase, lastLaneID);
  clusterIndex += subgroupShuffle(clusterBase, lastLaneID);
  vertexOffset += subgroupShuffle(vertexBase, lastLaneID);
  clusterDataOffset += subgroupShuffle(clusterDataBase, lastLaneID);

  if(usesQuads && clusterIndex < MAX_GENERATED_CLUSTERS)
  {
    TerrainQuadCluster quadCluster;
    quadCluster.gridPos      = gridPos;
    quadCluster.quadOffset   = u16vec2(uint16_t(0u), uint16_t(0u));
    quadCluster.clusterSize  = tiling.clusterSize;
    quadCluster.gridSize     = gridSize;
    quadCluster.edgeSegments = edgeSegments;
    quadCluster.cellIndex    = cellIndex;

    terrainWriteQuadCluster(quadCluster, clusterIndex, vertexOffset, clusterDataOffset, instanceID);
  }
  else if(usesTriangles && splitIndex < MAX_SPLIT_TRIANGLES)
  {
    TerrainTriangleCluster triCluster;

    uint32_t diag = ((gridPos.x & 1) == (gridPos.y & 1)) ? 0 : 1;
    uint16_t one  = uint16_t(TESSTABLE_COORD_MAX);

    // cellLaneID == 0 lower triangle, cellLaneID == 1 upper triangle
    // lower triangle: (0,0), (1,0), (1 - diag,1) in cell-local units
    // upper triangle: (1,1), (0,1), (diag,0) in cell-local units
    u16vec2 sub0 = u16vec2(uint16_t(cellLaneID), uint16_t(cellLaneID)) * one;
    u16vec2 sub1 = u16vec2(uint16_t(cellLaneID ^ 1), uint16_t(cellLaneID)) * one;
    u16vec2 sub2 = u16vec2(uint16_t((1 - diag) ^ cellLaneID), uint16_t(cellLaneID ^ 1)) * one;

    triCluster.subPos[0] = pack32(sub0);
    triCluster.subPos[1] = pack32(sub1);
    triCluster.subPos[2] = pack32(sub2);

    uvec3 factors =
        cellLaneID == 0 ?
            uvec3(edgeSegments.x, diag == 0 ? edgeSegments.y : diagonalSplit, diag == 0 ? diagonalSplit : edgeSegments.w) :
            uvec3(edgeSegments.z, diag == 0 ? edgeSegments.w : diagonalSplit, diag == 0 ? diagonalSplit : edgeSegments.y);
    uvec3 splitFactors = clamp((factors + TESSTABLE_TRI_SIZE - 1) / TESSTABLE_TRI_SIZE, uvec3(1, 1, 1), uvec3(8, 8, 8));

    uint32_t config       = terrainTessConfig(splitFactors, triCluster.subPos);
    triCluster.gridPos    = (uint32_t(gridPos.x) & 0xFFFFu) | (uint32_t(gridPos.y) << 16);
    triCluster.edgeConfig = config;

    SHIO_REF_STORE(TerrainTriangleCluster, TERRAIN_BUILD.splitTriangles, splitIndex, triCluster);
  }
}
#endif

#endif  // TERRAIN_TILINGS_H
