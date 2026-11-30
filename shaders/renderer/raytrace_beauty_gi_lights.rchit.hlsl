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

// RT pass:    beauty / global illumination (RayTracingPipeline::eBeautyGlobalIllumination).
// Payload:    HitPayload (HitState only, see payload.h).
// SBT routing: hit-group 2 (eClosestHitLights) of the eBeautyGlobalIllumination SBT,
//             bound for emissive-light sphere instances written by
//             shaders/scene/light_geometry_write_instances.comp.hlsl
//             (instanceMask 0x01, see raytrace_cull_mask.h).
//
// Builds an emissive HitState whose normal faces the camera so the rgen
// integrator can treat the sphere as an area light. The material index is
// looked up from the global light grid based on the per-light type
// (torch / magic stone / firefly / projectile).

#include "renderer/raytrace_common.h"
#include "renderer/light_hit.h"

[shader("closesthit")] void ClosestHitLights(inout HitPayload payload, BuiltInTriangleIntersectionAttributes attr)
{
  payload.hitState = makeLightSphereHitState(InstanceIndex() & 0x00FFFFFF);
}
