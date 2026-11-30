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

// Compile-only check of the ray-tracing prelude and the headers that need its
// globals (RTB, FRAME_INFO, SKY_INFO, LIGHT_GRID_CONFIG, pc): raygen, light
// closest hit and miss in one library, one symbol per header touched.
//   dxc -T lib_6_9 -HV 2021 -enable-16bit-types -disable-payload-qualifiers -I shaders -I nvpro_core2 -DFOREST_HAS_SM_6_10=0 tests/shaders/headers_raytrace.rgen.hlsl

#include "renderer/raytrace_common.h"
#include "renderer/raytrace_utils.h"
#include "renderer/sky_env_map.h"
#include "renderer/cloud_density.h"
#include "renderer/light_hit.h"
#include "renderer/shadow_terminator.h"

// light_sampling.h expects the raygen's shadow-ray helper in scope.
bool shadowRayVisibleSurface(vec3 P, vec3 N, uint32_t surfaceFlags, vec3 dir, float dist)
{
  return true;
}
#include "scene/light_sampling.h"

[shader("raygeneration")] void RayGen()
{
  uvec2 launchId = DispatchRaysIndex().xy;
  vec2  ndc      = (vec2(launchId) + 0.5) / vec2(DispatchRaysDimensions().xy) * 2.0 - 1.0;
  CameraRay cam  = makeCameraRay(ndc);

  RayDesc ray;
  ray.Origin    = cam.origin;
  ray.Direction = cam.direction;
  ray.TMin      = cam.tMin;
  ray.TMax      = cam.tMax;

  HitPayload payload = initPayload();
  TraceRay(ADDR_TLAS(RTB.tlasAddress), gl_RayFlagsNoneEXT, rtCullMaskPrimary(), 0, 0, 0, ray, payload);
  updatePixelCounter(payload.hitState.instanceId);
  publishTouchedPartitionCounts();

  // Material + BSDF through the bindless slot table.
  Scene             scene = SHIO_FIELD_LOAD(SceneBuffer, pc.scene);
  GltfShadeMaterial gltf  = SHIO_LOAD(MaterialBuffer, scene.materials, safeSceneMaterialIndex(scene, payload.hitState.materialIndex));
  MeshState         mesh;
  mesh.N     = payload.hitState.nrm;
  mesh.T     = payload.hitState.tan;
  mesh.B     = f16vec3(cross(vec3(mesh.N), vec3(mesh.T)));
  mesh.Ng    = payload.hitState.geonrm;
  mesh.tc[0] = payload.hitState.texCoord;
  PbrMaterial mat = evaluateMaterial(gltf, mesh, vec4(0, 0, 0, 0));
  float pdf;
  vec3  bsdf = evaluateBsdf(-cam.direction, SKY_INFO.sunDirection, mat, pdf);

  uint32_t seed = xxhash32(uvec3(launchId, pc.frameIndex));
  vec3     local = vec3(0, 0, 0);
  sampleGridLightsWithBudget(payload.hitState.pos, vec3(mesh.Ng), payload.hitState.surfaceFlags, -cam.direction, mat, seed, local,
                             pc.shadowRayBudget, true, vec3(1, 1, 1), 0.5);

  // Sky, clouds, haze.
  vec3  sky   = rtSampleSkyEnv(cam.direction) + sampleSkyEnvironmentMap(SKY_ENV_MAP, cam.direction);
  float resT  = -1.0;
  vec4  cloud = renderVolumetricClouds(cam.origin, cam.direction, cam.tMin, cam.tMax, resT, sky);
  float cloudT;
  vec4  cloudOcclusion = approxCloudOcclusion(cam.origin, cam.direction, payload.hitState.hitT, cloudT);
  vec3  shaded = applyAtmosphericScatteringBehindCloud(bsdf + local, cam.origin, cam.direction, payload.hitState.hitT,
                                                       SKY_INFO.sunDirection, sky, cloudOcclusion);
  shaded *= cloudAtmosphericAttenuationFast(payload.hitState.pos, SKY_INFO.sunDirection, 10000.0);
  shaded += uintToColor(payload.hitState.instanceId) * float(isMousePixel());

  // Terrain / sky slot pairs through the pair accessors.
  vec2 uv = payload.hitState.pos.xz * pc.terrainPhysicalToTexture;
  shaded += HEAP_PAIR_TEX_SAMPLE_2D(TERRAIN_HEIGHT_MAP, uv).xxx * pc.terrainHeightScale;
  shaded += HEAP_PAIR_TEX_GATHER_2D(TERRAIN_HEIGHT_MAP, uv).xyz + HEAP_PAIR_TEX_SAMPLE_LOD_2D(TERRAIN_ALBEDO_MAP, uv, 0.0).rgb
            + HEAP_PAIR_TEX_SAMPLE_2D(TERRAIN_NORMAL_MAP, uv).rgb + HEAP_PAIR_TEX_SAMPLE_2D(WATER_SURFACE_HEIGHT_MAP, uv).rgb;
  ivec2 matSize = HEAP_PAIR_UTEX_SIZE_2D(TERRAIN_MATERIAL_MAP);
  uint  matRaw  = HEAP_PAIR_UTEX_FETCH_2D(TERRAIN_MATERIAL_MAP, ivec2(uv * vec2(matSize))).r;
  shaded += float(matRaw + HEAP_PAIR_TEX_LEVELS_2D(TERRAIN_ALBEDO_MAP) + HEAP_PAIR_TEX_SIZE_2D(TERRAIN_HEIGHT_MAP, 0).x);
  shaded += safeOffsetRay(payload.hitState.pos, vec3(payload.hitState.geonrm)) * float(skyImportanceCellIndex(cam.direction));

  // G-buffer writes through the RT image slots.
  HEAP_IMG_STORE_WO(RT_IMAGE, ivec2(launchId), vec4(shaded + cloud.rgb, encodeAtmosphereDistance(resT)));
  HEAP_IMG_STORE_WO(RT_IMAGE_AO, ivec2(launchId), vec4(shaded, 1.0));
  heapImageStore2D_r(RT_IMAGE_DEPTH, ivec2(launchId), payload.hitState.hitT);
  HEAP_IMG_STORE_WO(RT_IMAGE_NORMAL_ROUGHNESS, ivec2(launchId), vec4(vec3(mat.N), float(mat.roughness.x)));
  HEAP_IMG_STORE_WO(RT_IMAGE_MOTION_VECTOR, ivec2(launchId), vec4(payload.hitState.worldspaceMotion.xy, 0, 0));

  MinimalHitPayload minimal;
  minimal.barycentrics = vec2(0, 0);
  TraceRay(ADDR_TLAS(RTB.tlasAddress), gl_RayFlagsTerminateOnFirstHitEXT, rtCullMaskShadow(), 0, 0, 0, ray, minimal);
  SHIO_MEMBER_STORE(float, pc.readback, TERRAIN_SHADER_OUTPUT_DEBUG_F_OFFSET, minimal.barycentrics.x);
}

[shader("closesthit")] void ClosestHitLights(inout HitPayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
  payload.hitState = makeLightSphereHitState(InstanceID());
}

[shader("miss")] void Miss(inout HitPayload payload)
{
  payload.hitState.instanceId = MISS_INSTANCE_ID;
  payload.hitState.hitT       = FLT_MAX;
}
