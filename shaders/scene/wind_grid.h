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

// Wind-grid cell addressing, shared by the simulation (wind_update.comp.hlsl
// through wind_shaderio.h) and by most readers of its output buffers: the
// forest passes (forest/forest_shaderio.h), the scattered-object writer
// (scene/scattered_objects_write_instances.comp.hlsl) and the ray-traced water
// shading (forest/raytrace_forest_utils.h); the water swell
// (terrain/terrain_shaderio.h terrainWaterWindSpeed) and the froxels
// (renderer/froxel_shaderio.h windGridFootprint) compute the same cells
// themselves.  The readers cannot include
// wind_shaderio.h itself -- it declares the solver's ShaderParameters /
// ShaderIO / workgroupSize, names the forest header also uses -- so the one
// rule lives here.  Shader only.
#ifndef WIND_GRID_H
#define WIND_GRID_H

#include "glsl_compat.h"

// Linear index of a wind-grid cell, clamped to the grid (0 .. res-1 on both
// axes), the rule the simulation itself applies (getCellIndex in
// wind_shaderio.h).  The grid is exactly res.x * res.y cells and every solver
// pass (wind_update.comp.hlsl) writes all of them, borders included, so no
// reader needs to stay a cell in from the edge.
uint32_t windGridCellIndex(ivec2 cell, uvec2 resolution)
{
  int32_t x = clamp(cell.x, 0, int32_t(resolution.x) - 1);
  int32_t y = clamp(cell.y, 0, int32_t(resolution.y) - 1);
  return uint32_t(x + y * int32_t(resolution.x));
}

#endif  // WIND_GRID_H
