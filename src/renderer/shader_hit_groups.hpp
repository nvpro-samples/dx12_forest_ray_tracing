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

#pragma once

#include <cstdint>

// Shader binding table layout shared between RayTracingPipeline (which owns
// the SBT) and the per-domain instance writers that compute hit-group offsets
// for the instances they emit. Kept in its own small header so domain-side
// TUs (terrain_dx12.cpp, scene/light_dx12.cpp, ...) can compute the offset
// without including the renderer headers.
//
// Used in tandem with shaders/renderer/raytrace_cull_mask.h on the shader
// side. Adding a new closest-hit kind requires a new entry here AND matching
// cases in renderer/ray_tracing_pipeline.cpp (getShaderFile, getExportName and
// the hit-group names); the cull-mask bit lives separately.

namespace shader_hit_groups {

// Group index inside one RT pipeline's SBT, in the order the SBT is
// populated. The hit-group offset that each domain writes into its
// D3D12_RAYTRACING_INSTANCE_DESC InstanceContributionToHitGroupIndex (or
// PTLAS write-instance record) is the closest-hit value for that domain
// MINUS eClosestHit -- so generic = 0, terrain = 1, lights = 2.
enum Stage : uint32_t
{
  eRaygen            = 0,
  eMiss              = 1,
  eClosestHit        = 2,  // forest / scattered / aircraft / generic
  eClosestHitTerrain = 3,
  eClosestHitLights  = 4,
  eShaderGroupCount  = 5,
};

}  // namespace shader_hit_groups
