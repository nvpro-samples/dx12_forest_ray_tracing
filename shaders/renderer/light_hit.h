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

// Emissive light-sphere hit state shared by the closest-hit shaders bound to
// light instances (raytrace_beauty_gi_lights, raytrace_aux_lights).  The
// sphere is shaded as a camera-facing emitter whose material comes from the
// light grid's per-type base material index; getHitMaterial() then derives the
// actual emissive color from the light buffer.
//
// Include after renderer/raytrace_common.h (needs HitState, LIGHT_GRID_CONFIG,
// pc.scene and the light_shaderio helpers).
#ifndef LIGHT_HIT_H
#define LIGHT_HIT_H

HitState makeLightSphereHitState(uint32_t instanceID)
{
  HitState hit;
  hit.pos          = WorldRayOrigin() + WorldRayDirection() * RayTCurrent();
  hit.hitT         = RayTCurrent();
  hit.shadowOffset = f16vec3(0.0, 0.0, 0.0);

  // Normal facing the camera so the rgen integrator can treat the sphere as an area light.
  hit.nrm    = f16vec3(-WorldRayDirection());
  hit.geonrm = hit.nrm;
  hit.tan    = f16vec3(0.0, 0.0, 0.0);

  hit.texCoord         = vec2(0.0, 0.0);
  hit.ao               = float16_t(1.0);
  hit.texGrad          = float16_t(0.0);
  hit.instanceId       = instanceID;
  hit.worldspaceMotion = vec3(0, 0, 0);

  uint32_t lightType = TERRAIN_LIGHT_TORCH;
  if(LIGHT_GRID_CONFIG.lights != 0 && LIGHT_GRID_CONFIG.lightCount != 0)
  {
    Scene                    scene    = SHIO_FIELD_LOAD(SceneBuffer, pc.scene);
    PerInstanceIndexMetadata metadata = SHIO_LOAD(PerInstanceIndexMetadataBuffer, scene.perInstanceIndexMetadata, instanceID);
    uint32_t lightIndex = metadata.partitionIndex_flags & 0x00FFFFFFu;
    if(lightIndex < LIGHT_GRID_CONFIG.lightCount)
    {
      LightRenderData light = SHIO_LOAD(LightRenderDataBuffer, LIGHT_GRID_CONFIG.lights, lightIndex);
      lightType             = getLightFlags(light) & TERRAIN_LIGHT_TYPE_MASK;
      // The sphere moves rigidly, so the hit point moved as its center did.
      vec3 previousCenter =
          vec3(metadata.previousTransform.c[0].w, metadata.previousTransform.c[1].w, metadata.previousTransform.c[2].w);
      hit.worldspaceMotion = getLightPosition(light) - previousCenter;
    }
  }

  hit.materialIndex = LIGHT_GRID_CONFIG.lightBaseMaterialIndex + lightType;
  hit.surfaceFlags  = uint16_t(HIT_FLAG_EMISSIVE_LIGHT);
  return hit;
}

#endif  // LIGHT_HIT_H
