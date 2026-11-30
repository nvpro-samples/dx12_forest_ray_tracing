/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// Update cadence: ONE dispatch per frame after lights_update.comp.hlsl,
// before the RT passes that depend on the grid.
// Dispatcher: SceneDx12::updateLightGrid (src/scene/scene_dx12.cpp).
// Purpose: rebuild the spatial light grid (LightGridRenderData) from the
//   current LightRenderData buffer, registering each light into the cells
//   it overlaps. Read by light_sampling.h::sampleGridLightsWithBudget() in
//   the RT integrator and by froxel_sampling.h::sampleDirectLightContribution()
//   in the fog march.  Every side maps positions to cells through
//   light_shaderio.h::getLightGridCell().

#include "renderer/render_shaderio.h"
#include "scene/light_shaderio.h"
#include "shaderio_core.h"

// Heap-only pipeline: the LightGridRenderData block travels through the
// address in the push block, the same address the RT pipeline reaches
// LightGridRenderData through (see RtLightGridConfigBuf in raytrace_common.h).
PUSH_DATA(LightGridPush, pc);

#define GRID_CONFIG addrLoad<LightGridRenderData>(pc.gridConfigAddress)

void registerLightToCell(uint32_t lightIdx, uvec2 cell)
{
  if(cell.x >= GRID_CONFIG.gridResolution.x || cell.y >= GRID_CONFIG.gridResolution.y)
    return;

  uint32_t cellIdx = cell.y * GRID_CONFIG.gridResolution.x + cell.x;

  uint32_t slotInCell = addrAtomicAdd(pc.cellCounters, cellIdx * 4u, 1u);

  if(slotInCell < pc.maxLightsPerCell)
  {
    uint32_t cellOffset = SHIO_LOAD(U32Buffer, GRID_CONFIG.cellOffsets, cellIdx);
    SHIO_STORE(U32Buffer, GRID_CONFIG.indices, cellOffset + slotInCell, lightIdx);
  }
  else
  {
    // Capacity reached for this cell: roll back our reservation. Each rollback
    // undoes an add made while the counter was at or above maxLightsPerCell, so
    // it never drops below that value again: exactly the first maxLightsPerCell
    // adds get a slot, and the counter ends at maxLightsPerCell whatever the
    // interleaving. Consumers (light_sampling.h,
    // froxel_sampling.h) use this counter as an iteration
    // bound; an unclamped value would read past the per-cell index range --
    // into the next cell, or past the buffer for the last cell.
    addrAtomicAdd(pc.cellCounters, cellIdx * 4u, 0xFFFFFFFFu);  // -1 (unsigned wrap)
  }
}

// Azimuth cone cull for the extended registration loop: true when
// the cell at `cellOffset` lies further from the XZ spot axis `spotDir2D` than
// the cone's half angle (`cosThreshold`). `cullByCone` is false for point lights
// and near-vertical spots, which register every cell in range.
bool cellOutsideSpotCone(ivec2 cellOffset, bool cullByCone, vec2 spotDir2D, float cosThreshold)
{
  if(!cullByCone)
    return false;
  return dot(normalize(vec2(cellOffset)), spotDir2D) < cosThreshold;
}

COMPUTE_ENTRY(main, LIGHT_GRID_WORKGROUP_SIZE, 1, 1)
{
  uint32_t lightIdx = gl_GlobalInvocationID.x;

  if(lightIdx >= pc.lightCount)
    return;

  LightRenderData light = SHIO_LOAD(LightRenderDataBuffer, pc.lights, lightIdx);

  uvec2 homeCell = getLightGridCell(getLightPosition(light).xz, GRID_CONFIG.terrainSize, GRID_CONFIG.gridResolution);

  registerLightToCell(lightIdx, homeCell);

  float spotAngle     = getLightSpotAngle(light);
  bool  isSpotlight   = (spotAngle > 0.0);
  vec3  spotDirection = vec3(0.0, 0.0, 0.0);
  vec2  spotDir2D     = vec2(0.0, 0.0);

  // Half angle of the spot cone; a point light gets M_PI, which never culls.
  float coneHalfAngle = isSpotlight ? (spotAngle * 0.5) : M_PI;

  // Near-vertical spots skip the azimuth cone test: for a unit axis length(xz)
  // is the sine of its tilt from vertical, and once that is below sin(half
  // angle) the cone contains the vertical, so its ground footprint surrounds the
  // foot point in every azimuth (and the normalized XZ axis degenerates anyway).
  bool isVerticalSpotlight = false;

  if(isSpotlight)
  {
    spotDirection  = getLightDirection(light);
    float xzLength = length(spotDirection.xz);

    if(xzLength < sin(coneHalfAngle))
    {
      isVerticalSpotlight = true;
      spotDir2D           = vec2(1.0, 0.0);  // Placeholder: cellOutsideSpotCone() ignores it while cullByCone is false
    }
    else
    {
      spotDir2D = spotDirection.xz / xzLength;
    }
  }

  // Cone-test inputs for the extended registration loop; the 0.9 factor widens
  // the accepted cone a little so cells straddling its edge stay registered.
  bool  cullByCone       = isSpotlight && !isVerticalSpotlight;
  float coneCosThreshold = cos(coneHalfAngle) * 0.9;

  float effectiveRange = lightEffectiveRange(light);

  int32_t cellRadius = int32_t(ceil(effectiveRange / GRID_CONFIG.cellSize));

  const int32_t maxCellRadius = 100;
  cellRadius                  = min(cellRadius, maxCellRadius);

  // Register to immediate neighbors only. Cells are ~100 m (initLightGrid) and
  // every static light's effective range is well under that, so a point within
  // a light's reach is AT MOST one cell from the light's home cell -- radius 1
  // therefore guarantees the light appears in that point's own cell list, which
  // is all the consumers scan (light_sampling.h / froxel_sampling.h both use a
  // single cell). Radius 2 would put every light in 25 lists instead of 9, i.e.
  // ~2.8x longer lists for no added coverage. Lights that genuinely reach
  // further (e.g. the 1000x aircraft searchlight) still get the extended
  // registration below, which is driven by their real cellRadius.
  int32_t minRegistrationRadius = 1;
  cellRadius                    = max(cellRadius, minRegistrationRadius);

  // Register to ALL immediate neighbor cells unconditionally
  // No directional culling for minimum radius - this ensures stability
  // when spotlight direction changes
  for(int32_t dy = -minRegistrationRadius; dy <= minRegistrationRadius; dy++)
  {
    for(int32_t dx = -minRegistrationRadius; dx <= minRegistrationRadius; dx++)
    {
      if(dx == 0 && dy == 0)
        continue;

      ivec2 targetCell = ivec2(homeCell) + ivec2(dx, dy);
      if(targetCell.x >= 0 && targetCell.y >= 0 && targetCell.x < int32_t(GRID_CONFIG.gridResolution.x)
         && targetCell.y < int32_t(GRID_CONFIG.gridResolution.y))
      {
        registerLightToCell(lightIdx, uvec2(targetCell));
      }
    }
  }

  if(cellRadius <= minRegistrationRadius)
    return;

  // Extended range: every cell of the (2r+1)^2 square outside the 3x3 core
  // registered above, clipped to the grid, each exactly once (light_sampling.h
  // weights a cell's entries by their count, so a duplicate would add energy),
  // culled by the spot cone. A disc would drop corner cells the light reaches.
  ivec2   home    = ivec2(homeCell);
  ivec2   gridMax = ivec2(GRID_CONFIG.gridResolution) - ivec2(1, 1);
  int32_t minDx   = max(-cellRadius, -home.x);
  int32_t maxDx   = min(cellRadius, gridMax.x - home.x);
  int32_t minDy   = max(-cellRadius, -home.y);
  int32_t maxDy   = min(cellRadius, gridMax.y - home.y);
  for(int32_t dy = minDy; dy <= maxDy; dy++)
  {
    for(int32_t dx = minDx; dx <= maxDx; dx++)
    {
      if(abs(dx) <= minRegistrationRadius && abs(dy) <= minRegistrationRadius)
        continue;

      if(cellOutsideSpotCone(ivec2(dx, dy), cullByCone, spotDir2D, coneCosThreshold))
        continue;

      registerLightToCell(lightIdx, uvec2(home + ivec2(dx, dy)));
    }
  }
}
