/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// Smoke test of the shared HLSL headers in a ray-tracing library: raygen,
// closest hit and miss in one DXIL library. dx12_backend_test compiles it and
// traces 4x4 rays (hitT checked); validate_shaders compiles it too.
//   dxc -T lib_6_9 -HV 2021 -enable-16bit-types -disable-payload-qualifiers -I shaders -I nvpro_core2 -DFOREST_HAS_SM_6_10=0 tests/shaders/compat_smoke.rgen.hlsl

#include "glsl_compat.h"
#include "forest_compat.h"
#include "shaderio_core.h"
#include "heap_resources.h"
#include "rtas_shaderio.h"

struct SmokeRtPushData
{
  uint64_t tlas;    // shader handle
  uint64_t output;  // shader address of a vec4 array
  uint32_t width;
  uint32_t imageSlot;
};

PUSH_DATA(SmokeRtPushData, pc);

// A plain struct, as the application's payloads: every library compiles with
// -disable-payload-qualifiers (nvdx12::ShaderCompiler, validate_shaders).
struct SmokePayload
{
  vec3  color;
  float hitT;
  uint  clusterId;
};

[shader("raygeneration")] void smokeRaygen()
{
  uvec3 launchId   = DispatchRaysIndex();
  uvec3 launchSize = DispatchRaysDimensions();

  RayDesc ray;
  ray.Origin    = vec3(launchId.xy, 0.0) / vec3(launchSize.xy, 1.0);
  ray.Direction = vec3(0.0, 0.0, 1.0);
  ray.TMin      = 0.001;
  ray.TMax      = 1e30;

  SmokePayload payload;
  payload.color     = vec3(0.0, 0.0, 0.0);
  payload.hitT      = -1.0;
  payload.clusterId = CLUSTER_ID_INVALID;
  TraceRay(ADDR_TLAS(pc.tlas), gl_RayFlagsOpaqueEXT | gl_RayFlagsForceOpacityMicromap2StateEXT, 0xFF, 0, 0, 0, ray, payload);

  uint idx = launchId.y * pc.width + launchId.x;
  addrStore(pc.output, idx, vec4(payload.color, payload.hitT));
  HEAP_IMG_STORE_WO(pc.imageSlot, ivec2(launchId.xy), vec4(payload.color, float(payload.clusterId)));
}

[shader("closesthit")] void smokeClosestHit(inout SmokePayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
  vec3   bary          = vec3(1.0 - attr.barycentrics.x - attr.barycentrics.y, attr.barycentrics.x, attr.barycentrics.y);
  mat4x3 objectToWorld = mat4x3FromObjectToWorld();
  vec3   worldPos      = mulMV(objectToWorld, vec4(bary, 1.0));
  payload.color        = worldPos + float(InstanceID() + PrimitiveIndex() + GeometryIndex() + InstanceIndex());
  payload.hitT         = RayTCurrent() + RayTMin();
  payload.clusterId    = forestClusterID();
  if(HitKind() == HIT_KIND_TRIANGLE_FRONT_FACE)
    payload.color += WorldRayDirection() + WorldRayOrigin();
}

[shader("miss")] void smokeMiss(inout SmokePayload payload)
{
  payload.color = vec3(0.2, 0.4, 0.8);
  payload.hitT  = -1.0;
}
