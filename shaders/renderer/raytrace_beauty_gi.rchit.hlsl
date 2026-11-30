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
// SBT routing: hit-group 0 (eClosestHit) of the eBeautyGlobalIllumination SBT.
//             Bound for generic geometry: forest plants, scattered objects,
//             aircraft. Terrain and light spheres go through the
//             *_terrain.rchit.hlsl / *_lights.rchit.hlsl variants.
//
// Resolves the hit's InstanceMetadata (getHitMetadata: from the cluster ID
// under Shader Model 6.10, else from InstanceID()) and writes a HitState (world-space
// position, fp16 normals, material and instance IDs, AO) for the rgen
// integrator.

#include "renderer/raytrace_common.h"

// Cluster hits carry the geometry index in forestClusterID() (ClusterID()
// with Shader Model 6.10); the state object must allow cluster
// acceleration structures for it to be valid.

#define FOREST_CLOSEST_HIT
#include "forest/raytrace_forest_utils.h"


[shader("closesthit")] void ClosestHit(inout HitPayload payload, BuiltInTriangleIntersectionAttributes attr)
{
  const vec2 attribs = attr.barycentrics;

  // Barycentric coordinate on the triangle
  const vec3 barycentrics = vec3(1.0 - attribs.x - attribs.y, attribs.x, attribs.y);

  uint32_t instanceID = InstanceIndex() & 0x00FFFFFF;

  InstanceMetadata iInfo = getHitMetadata();

  int32_t meshId = int32_t(iInfo.geometryIndex);
  HitState hit = getHitState(meshId, barycentrics, instanceID, payload.hitState.instanceId == IS_PRIMARY_RAY_INSTANCE_ID);

  if(hit.materialIndex == ~0u)
  {
    hit.materialIndex = iInfo.materialIndex;
  }

  hit.instanceId   = instanceID;
  payload.hitState = hit;
}
