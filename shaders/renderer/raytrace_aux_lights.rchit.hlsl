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

// RT pass:    auxiliary debug visualization (RayTracingPipeline::eAuxBuffers).
// Payload:    HitPayload + FOREST_AUX_SHADER (see payload.h).
// SBT routing: hit-group 2 (eClosestHitLights) of the eAuxBuffers SBT, bound
//             for emissive-light sphere instances (instanceMask 0x01,
//             see raytrace_cull_mask.h).
//
// Builds the same camera-facing emissive HitState as the beauty/GI variant
// so the rgen debug visualizations (instance ID, geometry ID, etc.)
// produce coherent colors for the lights.

#ifndef FOREST_AUX_SHADER
#define FOREST_AUX_SHADER
#endif
#include "renderer/raytrace_common.h"
#include "renderer/light_hit.h"

[shader("closesthit")] void ClosestHitLights(inout HitPayload payload, BuiltInTriangleIntersectionAttributes attr)
{
  payload.hitState = makeLightSphereHitState(InstanceIndex() & 0x00FFFFFF);
}
