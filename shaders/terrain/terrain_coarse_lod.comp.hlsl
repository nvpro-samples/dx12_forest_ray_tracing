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

// terrain_coarse_lod: coarse-tile tessellation factor selection
// =============================================================
//
// First terrain pipeline pass. Walks every coarse tile (8x8 grid cells) and
// decides whether it can be drawn on the coarse-fast path (all edges at most
// TESS_FINE_CELL_FINE_FACTOR: one quad grid over the whole tile, split into
// up to 16 clusters), or whether it needs to be promoted to a fine tile for
// further work in terrain_fine_lod.
//
// Per coarse tile, distributes the 4 edges (8 vertices each) across the
// 32 lanes of one wave, computes the tessellation factor for every
// adjacent vertex pair, and reduces them per-edge with a clustered add.
// Edges whose every segment is at most the fine-cell factor get snapped to the next
// power-of-two count and tagged with bit 31 (the "snapped" sentinel), so a
// tile promoted to fine inherits the snapped counts as minEdgeSegments.
//
// Dispatch shape: 1D, group size = SUBGROUP_SIZE * COARSE_BATCH_SIZE;
// one wave per coarse tile, COARSE_BATCH_SIZE waves per
// group. Waves with coarseID >= geometry.coarseTileCount early-out; the
// per-edge sums are exchanged with wave intrinsics only, so no group barrier
// depends on the other waves of the group.
//
// Reads:  TerrainGeometry (tileCount, instance grid), terrainHeightMap
//         (via terrainWorldPosition), build.viewPos / viewProjMatrix
//         (distance and frustum factors).
// Writes: the quad-cluster instantiation records (tempInstantiations etc.)
//         via terrainSubgroupAppendQuadClusters (for the coarse-only path),
//         TerrainBuilding.fineTiles + fineTileCounter for tiles that
//         need fine LOD work.
// Consumed by: terrain_fine_lod (operates on the fineTiles list) and
// the quad/triangle CLAS instantiation that follows.
//
// LOD/cluster pipeline order (terrain side):
//   coarse_lod -> fine_lod -> [triangle_split] -> {quad,triangle}_instantiate ->
//   blas_setup_insertion -> blas_clusters_insert -> BLAS build ->
//   write_instances. See terrain_triangle_split / terrain_blas_* shader
//   headers for the LOD-driven split / cluster-insert / BLAS-rebuild
//   handoff.

#include "renderer/render_shaderio.h"
// Heap-only pipeline.  See terrain_shaderio.h for the central
// definitions of `TERRAIN_VIEW`, `TERRAIN_READBACK_*`, `TERRAIN_GEOMETRY`,
// `TERRAIN_BUILD`, `TERRAIN_BUILD_*`, `TERRAIN_TESS_TABLE`,
// the terrain map heap slots and `MAT_EVAL_TEXTURE(idx)`.
#define TERRAIN_HEAP_PIPELINE
#include "terrain/terrain_shaderio.h"

#define TESSELLATION_IMPLEMENTATION

#include "terrain/terrain_tessellation.h"
#include "terrain/terrain_tilings.h"

static const uint32_t SUBGROUP_COUNT = COARSE_BATCH_SIZE;

// Sum over clusters of 8 lanes (8k..8k+7).
float waveClusteredAdd8(float v)
{
  uint lane = WaveGetLaneIndex();
  v += WaveReadLaneAt(v, lane ^ 1u);
  v += WaveReadLaneAt(v, lane ^ 2u);
  v += WaveReadLaneAt(v, lane ^ 4u);
  return v;
}

// The four edges of the tile, each walked from basePos in steps of baseShift.
static const ivec2 basePos[4]   = {ivec2(0, 0), ivec2(8, 0), ivec2(8, 8), ivec2(0, 8)};
static const ivec2 baseShift[4] = {ivec2(1, 0), ivec2(0, 1), ivec2(-1, 0), ivec2(0, -1)};

COMPUTE_ENTRY(main, SUBGROUP_SIZE * COARSE_BATCH_SIZE, 1, 1)
{
  uint32_t        laneID     = gl_SubgroupInvocationID;
  uint32_t        coarseID   = gl_WorkGroupID.x * SUBGROUP_COUNT + gl_SubgroupID;
  uint32_t        geometryID = 0;
  TerrainGeometry geometry   = TERRAIN_GEOMETRY(geometryID);

  // Walk-mode ground probe: the CPU walk physics only has the smooth heightmap, while
  // the player stands on the displaced tessellated surface. One lane re-runs the
  // terrain_quad_instantiate vertex math at the camera's XZ into the readback.
  if(gl_GlobalInvocationID.x == 0)
  {
    // terrainWorldPosition adds instanceOffset on the way out, so undo it to
    // get back to the physical space the heightmap and material map are in.
    vec2 probeXZ  = TERRAIN_BUILD.viewPos.xz - geometry.instanceOffset;
    vec3 probePos = vec3(probeXZ.x, 0.0, probeXZ.y);
    probePos.y    = terrainSampleHeightMap(probeXZ, geometry.physicalToTexture, geometry.heightScale);

    vec3  probeNormal = terrainNormalFromHeightAtWorldPos(probeXZ, geometry.physicalToTexture, geometry.heightScale);
    float probeDisp =
        terrainSampleTriplanarDisplacementMultiForGeometry(probePos, probeNormal, geometry.physicalToTexture, geometryID);

    // The vertex path displaces along the normal (oPos += normal * disp), so
    // only the vertical component of that raises the surface under the feet.
    // Deliberately NOT clamped to the water level. This probe is what the player
    // stands on, and someone wading through a pond stands on its bed -- clamping
    // it here would put them on the surface instead. The clamp belongs to the
    // rendered geometry, not to the collision height.
    TERRAIN_READBACK_STORE(float, PROBE_GROUND_Y, probePos.y + probeNormal.y * probeDisp);
    TERRAIN_READBACK_STORE(vec2, PROBE_XZ, TERRAIN_BUILD.viewPos.xz);
    TERRAIN_READBACK_STORE(uint32_t, PROBE_GROUND_VALID, 1u);
  }

  if(coarseID >= geometry.coarseTileCount)
    return;

  // convert coarse ID to tile coordinates.
  ivec2 tilePos     = ivec2(coarseID % geometry.tileCount.x, coarseID / geometry.tileCount.x);
  ivec2 gridBasePos = tilePos * TESS_TILE_SIZE;

  uvec2    instancePos = uvec2(tilePos) / geometry.instanceStride;
  uint32_t instanceID  = instancePos.x + instancePos.y * geometry.instanceCount.x;

  // distribute 4 edges each with 8 vertices of the tile across the warp.
  uint32_t edgeID   = laneID / 8;
  int32_t  vertexID = int32_t(laneID) % 8;
  ivec2    edgePos  = (basePos[edgeID] + baseShift[edgeID] * vertexID);

  vec2 gridPos   = vec2(gridBasePos + edgePos);
  vec3 worldPosA = terrainWorldPosition(gridPos, geometry);

  float viewDistanceA  = terrainViewDistance(worldPosA);
  float frustumFactorA = terrainFrustumFactor(worldPosA);

  // compute distance between consecutive vertices on the perimeter of the tile, with wrap around to first vertex of warp
  vec3  worldPosB      = subgroupShuffle(worldPosA, (laneID + 1) % SUBGROUP_SIZE);
  float viewDistanceB  = subgroupShuffle(viewDistanceA, (laneID + 1) % SUBGROUP_SIZE);
  float frustumFactorB = subgroupShuffle(frustumFactorA, (laneID + 1) % SUBGROUP_SIZE);

  float edgeLength = length(worldPosA - worldPosB);

  // compute tessellation factor
  float tessFactor =
      terrainTessFactor(edgeLength, min(viewDistanceA, viewDistanceB), max(frustumFactorA, frustumFactorB), 1.0, true);
  tessFactor = floor(tessFactor);

  uvec4 voteBelowFineFactor = subgroupBallot(tessFactor <= TESS_FINE_CELL_FINE_FACTOR);

  // Only the first lane of each 8-lane edge (laneID 0, 8, 16, 24) holds a
  // meaningful edgeSumUI; the shuffles below read exactly those lanes.
  float    edgeSum = waveClusteredAdd8(tessFactor);
  uint32_t edgeSumUI;
  // check if all 8 bits starting at laneID are set in voteBelowFineFactor
  if(((voteBelowFineFactor.x >> laneID) & 0xFF) == 0xFF)
  {
    // snap edgeSum up to the next power of two
    edgeSumUI = uint32_t(pow(2.0, ceil(log2(edgeSum)))) | (1u << 31);
  }
  else
  {
    edgeSumUI = uint32_t(edgeSum);
  }
  bool coarseTessellation = subgroupBallotBitCount(voteBelowFineFactor) == SUBGROUP_SIZE;

  uvec4   edgeSegments32 = uvec4(subgroupShuffle(edgeSumUI, 0u), subgroupShuffle(edgeSumUI, 8u),
                                 subgroupShuffle(edgeSumUI, 16u), subgroupShuffle(edgeSumUI, 24u));
  u16vec4 edgeSegments   = u16vec4(edgeSegments32 & 0x7FFFFFFFu);

  if(coarseTessellation)
  {
    if(laneID < CELL_N_LANES)
    {
      terrainSubgroupAppendQuadClusters(laneID, laneID, CELL_N_LANES - 1, edgeSegments, coarseID * TESS_TILE_CELLS,
                                        u16vec2(gridBasePos), u16vec2(TESS_TILE_SIZE, TESS_TILE_SIZE), instanceID);
    }
  }
  else
  {
    if(laneID == 0)
    {
      uint32_t fineTileIndex = TERRAIN_BUILD_ATOMIC_ADD(FINE_TILE_COUNTER, 1u);
      if(fineTileIndex < MAX_FINE_TILES)
      {
        TerrainFineTile fineTile;
        uvec4           edgeSegmentSnapped = edgeSegments32 >> 31;
        uvec4           minEdgeSegments    = max(uvec4(1, 1, 1, 1), (uvec4(edgeSegments) * edgeSegmentSnapped) / 8);
        fineTile.minEdgeSegments           = pack8(minEdgeSegments);
        fineTile.coarseTileIndex           = coarseID;
        SHIO_REF_STORE(TerrainFineTile, TERRAIN_BUILD.fineTiles, fineTileIndex, fineTile);
      }
    }
  }
}
