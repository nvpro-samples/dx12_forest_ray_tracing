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

// RT pass:    minimal (RayTracingPipeline::eMinimal).
// Payload:    MinimalHitPayload (see payload.h).
// SBT routing: missIndex = 0 of the eMinimal SBT, paired with
//             raytrace_minimal.rgen.hlsl. On miss, write barycentrics = (0,0),
//             which the rgen shows red, like a hit at a triangle's first vertex.

#include "renderer/render_shaderio.h"
#include "renderer/payload.h"


[shader("miss")] void Miss(inout MinimalHitPayload payload)
{
  payload.barycentrics = vec2(0.f, 0.f);
}
