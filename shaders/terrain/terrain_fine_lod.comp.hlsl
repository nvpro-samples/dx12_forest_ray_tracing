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

// terrain_fine_lod: fine-cell tessellation factor selection
// =========================================================
//
// Second terrain pass. Runs only on the fine tiles emitted by
// terrain_coarse_lod into TerrainBuilding.fineTiles. For every cell of
// the 8x8 coarse tile (TESS_TILE_CELLS = 64), four lanes co-operate to
// compute the per-edge tessellation factor (clamped against the
// inherited minEdgeSegments to keep T-junctions sealed against the
// neighboring coarse cell), then either:
//
//   * appends a quad cluster (TESS_USE_TRIANGLE_SPLITTING == 0), or
//   * goes through terrainSubgroupAppendMixedClusters which forwards heavily
//     subdivided cells (any edge > 8) to terrain_triangle_split with
//     a diagonal-split hint.
//
// Dispatch shape: 1D, FINE_WORKGROUP = 128 threads, one group per
// fine tile. The 128 threads cover all TESS_TILE_VERTICES = 81 once
// for the shared world-pos cache, then iterate the 64 cells in
// TESS_CELL_RUNS chunks of 32 cells (= 128 threads / 4 lanes-per-cell).
//
// Reads:  TerrainGeometry, fine tiles list, terrainHeightMap,
//         tessTable / triTable.
// Writes: the quad-cluster instantiation records (via terrainSubgroupAppend*Clusters),
//         splitTriangles list when triangle splitting is enabled.
// Consumed by: terrain_triangle_split (split work, which feeds
// triangle_instantiate) and quad_instantiate (direct quad clusters).
//
// LOD/cluster pipeline order: see terrain_coarse_lod.comp.hlsl header.

#include "renderer/render_shaderio.h"
// Heap-only pipeline.  See terrain_shaderio.h for the central
// definitions; the TerrainTessTableUbo struct picks up `triTable` because
// TESS_USE_TRIANGLE_SPLITTING is set by the host (see terrain_dx12.cpp's
// shader-compile options).
#define TERRAIN_HEAP_PIPELINE
#include "terrain/terrain_shaderio.h"

#define TESSELLATION_IMPLEMENTATION

#include "terrain/terrain_tessellation.h"
#if TESS_USE_TRIANGLE_SPLITTING
#include "terrain/terrain_triangle_cluster.h"
#endif
#include "terrain/terrain_tilings.h"

static const uint32_t TESS_TILE_VERTICES       = (TESS_TILE_SIZE + 1) * (TESS_TILE_SIZE + 1);
static const uint32_t TESS_CELLS_PER_WORKGROUP = FINE_WORKGROUP / 4;
static const uint32_t TESS_CELL_RUNS           = TESS_TILE_CELLS / TESS_CELLS_PER_WORKGROUP;

groupshared vec3  s_worldPos[TESS_TILE_VERTICES];
groupshared float s_viewDistance[TESS_TILE_VERTICES];
groupshared float s_frustumFactor[TESS_TILE_VERTICES];

// Corner of the cell each of the 4 lanes starts its edge from.
static const ivec2 basePos[4] = {ivec2(0, 0), ivec2(1, 0), ivec2(1, 1), ivec2(0, 1)};

COMPUTE_ENTRY(main, FINE_WORKGROUP, 1, 1)
{
  uint32_t laneID     = gl_SubgroupInvocationID;
  uint32_t fineID     = gl_WorkGroupID.x;
  uint32_t geometryID = 0;

  TerrainGeometry geometry = TERRAIN_GEOMETRY(geometryID);
  TerrainFineTile fineTile = SHIO_REF_LOAD(TerrainFineTile, TERRAIN_BUILD.fineTiles, fineID);

  uint32_t coarseID    = fineTile.coarseTileIndex;
  ivec2    tilePos     = ivec2(coarseID % geometry.tileCount.x, coarseID / geometry.tileCount.x);
  ivec2    gridBasePos = tilePos * TESS_TILE_SIZE;

  uvec2    instancePos = uvec2(tilePos) / geometry.instanceStride;
  uint32_t instanceID  = instancePos.x + instancePos.y * geometry.instanceCount.x;

  // generate vertex grid
  for(uint32_t vertexID = gl_LocalInvocationID.x; vertexID < TESS_TILE_VERTICES; vertexID += FINE_WORKGROUP)
  {
    ivec2 vertexPos = ivec2(vertexID % (TESS_TILE_SIZE + 1), vertexID / (TESS_TILE_SIZE + 1));
    vec2  gridPos   = vec2(gridBasePos + vertexPos);

    vec3 worldPos = terrainWorldPosition(gridPos, geometry);

    s_worldPos[vertexID]      = worldPos;
    s_viewDistance[vertexID]  = terrainViewDistance(worldPos);
    s_frustumFactor[vertexID] = terrainFrustumFactor(worldPos);
  }

  GroupMemoryBarrierWithGroupSync();

  // iterate over all fine cells in the tile, each using 4 lanes
  [unroll]
  for(uint32_t cellRuns = 0; cellRuns < TESS_CELL_RUNS; cellRuns++)
  {
    uint32_t cellID          = gl_LocalInvocationID.x / CELL_N_LANES + cellRuns * TESS_CELLS_PER_WORKGROUP;
    uint32_t cellLaneID      = laneID % CELL_N_LANES;
    uint32_t cellFirstLaneID = (laneID / CELL_N_LANES) * CELL_N_LANES;

    ivec2 cellPos = ivec2(cellID % TESS_TILE_SIZE, cellID / TESS_TILE_SIZE);

    ivec2 vertexPosA = cellPos + basePos[cellLaneID];

    // load base vertex for cellPos
    uint32_t vertexA        = vertexPosA.y * (TESS_TILE_SIZE + 1) + vertexPosA.x;
    vec3     worldPosA      = s_worldPos[vertexA];
    float    viewDistanceA  = s_viewDistance[vertexA];
    float    frustumFactorA = s_frustumFactor[vertexA];

    ivec2 vertexPosB = cellPos + basePos[(cellLaneID + 1) & 3];

    // load next vertex for cell
    uint32_t vertexB        = vertexPosB.y * (TESS_TILE_SIZE + 1) + vertexPosB.x;
    vec3     worldPosB      = s_worldPos[vertexB];
    float    viewDistanceB  = s_viewDistance[vertexB];
    float    frustumFactorB = s_frustumFactor[vertexB];

    float edgeLength = length(worldPosA - worldPosB);

    // if edge is on the outer perimeter of the tile, we need to correct the tessellation factor
    // set the minimum to the value provided in the fine tile
    uint32_t offset        = 4;
    float    minEdgeFactor = 1.0;
    if(cellLaneID == 0 && vertexPosA.y == 0)
    {
      offset = 0;
    }
    else if(cellLaneID == 1 && vertexPosA.x == TESS_TILE_SIZE)
    {
      offset = 1;
    }
    else if(cellLaneID == 2 && vertexPosA.y == TESS_TILE_SIZE)
    {
      offset = 2;
    }
    else if(cellLaneID == 3 && vertexPosA.x == 0)
    {
      offset = 3;
    }

    if(offset < 4)
    {
      minEdgeFactor = float(terrainFineTileMinEdgeSegments(fineTile, offset));
    }

    // compute tessellation factor
    float tessFactor = terrainTessFactor(edgeLength, min(viewDistanceA, viewDistanceB),
                                         max(frustumFactorA, frustumFactorB), minEdgeFactor, false);

    // 0..255
    uint32_t tessFactorUI = min(256u, uint32_t(tessFactor)) - 1;
    tessFactorUI          = waveClusteredOr4(tessFactorUI << (8 * cellLaneID));
    u16vec4 edgeSegments  = u16vec4(unpack8(tessFactorUI) + uvec4(1, 1, 1, 1));

#if TESS_USE_TRIANGLE_SPLITTING
    uint32_t diagonalSplit = uint32_t(0);
    if(any(uvec4(edgeSegments) > uvec4(TESSTABLE_QUAD_SIZE, TESSTABLE_QUAD_SIZE, TESSTABLE_QUAD_SIZE, TESSTABLE_QUAD_SIZE)))
    {
      // the diagonal: this lane's corner against the opposite corner of the cell
      vec3  worldPosC      = subgroupShuffle(worldPosA, cellFirstLaneID + ((cellLaneID + 2) & 3));
      float viewDistanceC  = subgroupShuffle(viewDistanceA, cellFirstLaneID + ((cellLaneID + 2) & 3));
      float frustumFactorC = subgroupShuffle(frustumFactorA, cellFirstLaneID + ((cellLaneID + 2) & 3));

      float diagonalLength = length(worldPosA - worldPosC);

      tessFactor = terrainTessFactor(diagonalLength, min(viewDistanceA, viewDistanceC), max(frustumFactorA, frustumFactorC), 1.0, false);
      // compute diagonal split
      uint32_t diag = ((cellPos.x & 1) == (cellPos.y & 1)) ? 0 : 1;
      diagonalSplit = uint32_t(subgroupShuffle(uint32_t(tessFactor), cellFirstLaneID + diag));
    }

    terrainSubgroupAppendMixedClusters(laneID, cellLaneID, SUBGROUP_SIZE - 1, edgeSegments, diagonalSplit,
                                       coarseID * TESS_TILE_CELLS + cellID, u16vec2(gridBasePos + cellPos),
                                       u16vec2(1, 1), instanceID);
#else
    terrainSubgroupAppendQuadClusters(laneID, cellLaneID, SUBGROUP_SIZE - 1, edgeSegments, coarseID * TESS_TILE_CELLS + cellID,
                                      u16vec2(gridBasePos + cellPos), u16vec2(1, 1), instanceID);
#endif
  }
}
