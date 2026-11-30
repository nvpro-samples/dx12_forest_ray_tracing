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
#ifndef TERRAIN_QUAD_CLUSTER_H
#define TERRAIN_QUAD_CLUSTER_H

// Shader-only helpers used by terrain_quad_instantiate to lay out vertices
// inside a TerrainQuadCluster. The gridSampler* helpers turn the
// per-edge segment counts (u16vec4 edgeSegments: x the v = 0 edge, y the
// u = 1 edge, z the v = 1 edge, w the u = 0 edge) into per-vertex UV
// positions, snapping each cell so adjacent
// clusters with different edge segments still match T-junctions.

#define CLUSTER_PATTERN_REGULAR 0
#define CLUSTER_PATTERN_SLANTED 1


uint16_t gridSamplerGridSizeX(u16vec4 edgeSegments)
{
  return max(edgeSegments.x, edgeSegments.z);
}

uint16_t gridSamplerGridSizeY(u16vec4 edgeSegments)
{
  return max(edgeSegments.y, edgeSegments.w);
}

float gridSamplerUV0(u16vec4 edgeSegments, uint16_t u_index)
{
  return round(float(edgeSegments.x) / float(gridSamplerGridSizeX(edgeSegments)) * float(u_index)) / float(edgeSegments.x);
}

float gridSamplerUV1(u16vec4 edgeSegments, uint16_t u_index)
{
  return round(float(edgeSegments.z) / float(gridSamplerGridSizeX(edgeSegments)) * float(u_index)) / float(edgeSegments.z);
}

float gridSamplerU1V(u16vec4 edgeSegments, uint16_t v_index)
{
  return round(float(edgeSegments.y) / float(gridSamplerGridSizeY(edgeSegments)) * float(v_index)) / float(edgeSegments.y);
}

float gridSamplerU0V(u16vec4 edgeSegments, uint16_t v_index)
{
  return round(float(edgeSegments.w) / float(gridSamplerGridSizeY(edgeSegments)) * float(v_index)) / float(edgeSegments.w);
}

vec2 gridSamplerRegularInteriorUV(u16vec4 edgeSegments, uint16_t i, uint16_t j)
{
  float clusterU = float(i) / float(gridSamplerGridSizeX(edgeSegments));
  float clusterV = float(j) / float(gridSamplerGridSizeY(edgeSegments));
  return vec2(clusterU, clusterV);
}

vec2 gridSamplerSlantedInteriorUV(u16vec4 edgeSegments, uint16_t i, uint16_t j)
{
  float Du       = gridSamplerUV1(edgeSegments, i) - gridSamplerUV0(edgeSegments, i);
  float Dv       = gridSamplerU1V(edgeSegments, j) - gridSamplerU0V(edgeSegments, j);
  float clusterU = (gridSamplerUV0(edgeSegments, i) + gridSamplerU0V(edgeSegments, j) * Du) / (1.0 - Du * Dv);
  float clusterV = (gridSamplerU0V(edgeSegments, j) + gridSamplerUV0(edgeSegments, i) * Dv) / (1.0 - Du * Dv);
  return vec2(clusterU, clusterV);
}

vec2 gridSamplerBoundaryUV(u16vec4 edgeSegments, uint16_t i, uint16_t j)
{
  if(j == 0u)
    return vec2(gridSamplerUV0(edgeSegments, i), 0.0);
  if(j == gridSamplerGridSizeY(edgeSegments))
    return vec2(gridSamplerUV1(edgeSegments, i), 1.0);

  if(i == 0u)
    return vec2(0.0, gridSamplerU0V(edgeSegments, j));
  if(i == gridSamplerGridSizeX(edgeSegments))
    return vec2(1.0, gridSamplerU1V(edgeSegments, j));

  return vec2(0.0, 0.0);
}

// pattern: CLUSTER_PATTERN_REGULAR or CLUSTER_PATTERN_SLANTED
vec2 gridSamplerUV(u16vec4 edgeSegments, u16vec2 uvIndex, int32_t pattern)
{
  uint16_t i = uvIndex.x;
  uint16_t j = uvIndex.y;
  if(i > 0u && i < gridSamplerGridSizeX(edgeSegments) && j > 0u && j < gridSamplerGridSizeY(edgeSegments))
  {
    if(pattern == CLUSTER_PATTERN_SLANTED)
      return gridSamplerSlantedInteriorUV(edgeSegments, i, j);
    else
      return gridSamplerRegularInteriorUV(edgeSegments, i, j);
  }
  else
    return gridSamplerBoundaryUV(edgeSegments, i, j);
}

uint32_t terrainQuadClusterVertexCount(TerrainQuadCluster cluster)
{
  return (uint32_t(cluster.clusterSize.x) + 1u) * (uint32_t(cluster.clusterSize.y) + 1u);
}

u16vec2 terrainQuadClusterLinearToIndex2D(TerrainQuadCluster cluster, uint16_t indexLinear)
{
  const uint16_t vertices_u = uint16_t(cluster.clusterSize.x + 1);
  return u16vec2(uint16_t(indexLinear % vertices_u), uint16_t(indexLinear / vertices_u));
}

#endif
