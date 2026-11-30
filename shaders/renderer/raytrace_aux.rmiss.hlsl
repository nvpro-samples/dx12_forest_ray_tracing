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
// Payload:    HitPayload + FOREST_AUX_SHADER (color / primary / primaryHitId
//             present, see payload.h).
// SBT routing: missIndex = 0 of the eAuxBuffers SBT, paired with
//             raytrace_aux.rgen.hlsl.
//
// On miss: write a wireframe-mode-aware background color (light blue for
// wireframe, black otherwise) and tag the hit as a miss for the rgen's debug
// visualizations and its pick readback.

#ifndef FOREST_AUX_SHADER
#define FOREST_AUX_SHADER
#endif
#include "renderer/raytrace_common.h"


[shader("miss")] void Miss(inout HitPayload payload)
{
  payload.color.xyz    = FRAME_INFO.modeFlags == MODE_WIREFRAME ? vec3(0.5, 0.5, 1.0) : vec3(0, 0, 0);
  payload.primary.xyz  = vec3(0.f, 0.f, 0.f);
  payload.primaryHitId = 0;
  payload.hitState.ao  = float16_t(FRAME_INFO.modeFlags == MODE_WIREFRAME ? 1 : 0);

  payload.hitState.instanceId = MISS_INSTANCE_ID;
}
