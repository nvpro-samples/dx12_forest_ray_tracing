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

// RT pass:    minimal (RayTracingPipeline::eMinimal in
//             src/renderer/ray_tracing_pipeline.cpp).
// Payload:    MinimalHitPayload (barycentrics only, see payload.h).
// SBT routing: this shader is StageIndices::eRaygen of the eMinimal SBT. All
//             three hit groups (generic geometry, terrain, light spheres) are
//             bound to raytrace_minimal.rchit.hlsl, which only reports
//             barycentrics; misses go to raytrace_minimal.rmiss.hlsl.
//
// Purpose: cheap diagnostic pass — N x N sub-pixel samples that just write
// barycentric coordinates of the first hit to the output image, the minimum
// work that exercises the RT pipeline path; the heavyweight equivalents are
// raytrace_beauty_gi.rgen.hlsl (path tracing + GI) and
// raytrace_aux.rgen.hlsl (debug visualization).

#include "renderer/raytrace_common.h"

static MinimalHitPayload payload;


[shader("raygeneration")] void RayGen()
{
  // Sub-pixel samples per axis.
  uint32_t samplesPerAxis = max(pc.spp, 1u);
  vec3     result         = vec3(0.f, 0.f, 0.f);

  const uvec3 launchID   = DispatchRaysIndex();
  const uvec3 launchSize = DispatchRaysDimensions();

  for(uint32_t y = 0; y < samplesPerAxis; y++)
  {
    for(uint32_t x = 0; x < samplesPerAxis; x++)
    {
      vec2 delta = vec2(float(x + 1) / float(samplesPerAxis + 1), float(y + 1) / float(samplesPerAxis + 1));

      const vec2 inUV = (vec2(launchID.xy) + delta) / vec2(launchSize.xy);

      const vec2      d   = inUV * 2.0 - 1.0;
      const CameraRay ray = makeCameraRay(d);

      const uint32_t rayFlags = 0;

      RayDesc rayDesc;
      rayDesc.Origin    = ray.origin;
      rayDesc.Direction = ray.direction;
      rayDesc.TMin      = ray.tMin;
      rayDesc.TMax      = ray.tMax;

      TraceRay(ADDR_TLAS(RTB.tlasAddress),  // acceleration structure
               rayFlags,                    // rayFlags
               rtCullMaskPrimary(),         // cullMask
               0,                           // sbtRecordOffset
               0,                           // sbtRecordStride
               0,                           // missIndex
               rayDesc,                     // ray
               payload                      // payload
      );

      result += vec3(1.0 - payload.barycentrics.x - payload.barycentrics.y, payload.barycentrics.x, payload.barycentrics.y);
    }
  }
  result /= float(samplesPerAxis * samplesPerAxis);


  HEAP_IMG_STORE_RW(HEAP_RT_GBUFFER_RW, RT_IMAGE, ivec2(launchID.xy), vec4(result, 0.f));
}
