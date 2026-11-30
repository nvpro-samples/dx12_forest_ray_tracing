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
// SBT routing: hit-group 1 (eClosestHitTerrain) of the eAuxBuffers SBT.
//             Selected via instanceContributionToHitGroupIndex set in
//             src/terrain/terrain_dx12.cpp.
//
// Debug counterpart of raytrace_beauty_gi_terrain.rchit (no foliage-stamp
// promotion): writes the cluster ID color into payload.color and, in
// MODE_PARTITION_HEATMAP, the zone instance count into materialIndex; the other
// modes are shaded by shadePrimaryAuxData() in the rgen.

#ifndef FOREST_AUX_SHADER
#define FOREST_AUX_SHADER
#endif
#include "forest_compat.h"
#include "renderer/raytrace_common.h"
#include "renderer/raytrace_utils.h"

#include "terrain/raytrace_terrain_utils.h"

[shader("closesthit")] void ClosestHitTerrain(inout HitPayload payload, BuiltInTriangleIntersectionAttributes attr)
{
  const vec2 attribs = attr.barycentrics;

  // Barycentric coordinate on the triangle
  const vec3 barycentrics = vec3(1.0 - attribs.x - attribs.y, attribs.x, attribs.y);

  uint32_t instanceID = InstanceIndex() & 0x00FFFFFF;
  Scene    scene      = SHIO_FIELD_LOAD(SceneBuffer, pc.scene);

  uint32_t geometryID = InstanceID();

  // Retrieve the Instance buffer information
  InstanceMetadata iInfo = SHIO_LOAD(InstanceMetadataBuffer, scene.instances, geometryID);

  int32_t meshId = int32_t(iInfo.geometryIndex);

  HitState hit = getHitState(meshId, barycentrics, instanceID, false);

  // get cluster ID
  uint32_t clusterID = forestClusterID();

  if(FRAME_INFO.modeFlags == MODE_PARTITION_HEATMAP)
  {
    hit.materialIndex = partitionHeatmapInstanceCount(scene, hit.pos);
  }

  hit.instanceId = instanceID;

  hit.surfaceFlags = uint16_t(HIT_FLAG_TERRAIN);
  hit.ao           = float16_t(min(min(barycentrics.x, barycentrics.y), barycentrics.z));
  payload.hitState = hit;
  payload.color    = uintToColor(clusterID);
}
