/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#ifndef PAYLOAD_H
#define PAYLOAD_H

// Ray-tracing payload definitions shared by all RT pipelines.
//
// Two payload structs travel between rgen/rmiss/rchit:
//   - HitPayload         used by raytrace_beauty_gi.* (path tracing) and
//                        raytrace_aux.*   (debug visualization, FOREST_AUX_SHADER
//                        adds color/primary/primaryHitId).
//   - MinimalHitPayload  used only by raytrace_minimal.* — the barycentrics-only
//                        payload of the eMinimal debug pass (MODE_MINIMAL).
//
// HitState is the per-hit interaction record produced by the rchit shaders and
// consumed by rgen integration (lighting + GI) and aux visualization.
//
// Sentinel instance IDs below are written into HitState.instanceId to mark
// non-geometric outcomes (miss, ray-type tagging) without burning extra
// payload bytes.

#ifdef __cplusplus
#include <glm/glm.hpp>
using namespace glm;

using f16vec3 = uint16_t[3];

#else
#include "glsl_compat.h"
#endif  // __cplusplus

#define MISS_INSTANCE_ID ~0u
#define IS_PRIMARY_RAY_INSTANCE_ID (~0u - 2)
#define IS_SECONDARY_RAY_INSTANCE_ID (~0u - 3)

#define HIT_FLAG_TERRAIN_TRIPLANAR (1u << 0)
#define HIT_FLAG_TERRAIN_WATER (1u << 1)
#define HIT_FLAG_TERRAIN (1u << 2)
#define HIT_FLAG_EMISSIVE_LIGHT (1u << 4)
// The hit triangle's UV shell is mirrored (negative UV determinant), so its
// bitangent sits on the opposite side of the tangent. computeBasis() always
// produces a right-handed frame, so consumers must flip B when this is set, or
// the normal map is inverted on every mirrored triangle.
#define HIT_FLAG_MIRRORED_UV (1u << 5)
// Set on a terrain hit that the stamp map promoted to foliage
// (raytrace_beauty_gi_terrain.rchit). The hit carries a plant material and a
// quantized proxy normal, but its instance metadata is still the terrain
// instance's, so the per-instance LOD byte reads as the terrain sentinel 0xFE.
// Consumers that key off the plant LOD must test this flag to recognize the hit
// as coarse foliage.
#define HIT_FLAG_STAMPED_PLANT (1u << 6)
// Set on a terrain hit the baked water field covers: a pond or puddle, shaded
// by applyTerrainWater on top of the ground material. The path tracer treats
// it like authored water when drawing its bounce, so the reflection is sampled
// every pixel; nothing else keys off it.
#define HIT_FLAG_TERRAIN_STANDING_WATER (1u << 7)

struct HitState
{
  vec3 pos;  // World-space hit position; sky radiance on a beauty miss
  // Shadow-corrected position for terminator mitigation, stored as an offset
  // from pos. The offset is bias-scale (millimeters to ~a meter on huge
  // terrain triangles), so fp16 keeps the payload 6 bytes slimmer at
  // precision orders of magnitude below the bias itself.
  f16vec3 shadowOffset;
  f16vec3 nrm;     // Shading normal (from normal maps, heightmap gradient, etc.)
  f16vec3 tan;     // Surface tangent
  f16vec3 geonrm;  // Geometric normal (from triangle geometry)
  // Texture coordinates; physical XZ on terrain hits. On a beauty miss: x = far
  // plane (sky depth), y = cloud entry distance (raytrace_beauty_gi.rmiss.hlsl).
  vec2 texCoord;
  // Ambient occlusion, except: tessellation coarseness (0 near, 1 at the base
  // grid) on terrain hits, minimum barycentric in the aux pass.
  float16_t ao;
  float16_t texGrad;  // Isotropic texture gradient (pixel footprint for MIP selection)
  uint32_t  materialIndex;
  uint16_t  surfaceFlags;
  uint32_t  instanceId;
  vec3      worldspaceMotion;  // world motion since last frame, primary rays only
  float     hitT;              // hit distance; cloud opacity on a beauty primary miss
};

struct HitPayload
{
#ifdef FOREST_AUX_SHADER
  vec3     color;
  vec3     primary;
  uint32_t primaryHitId;
#endif
  HitState hitState;
};

HitPayload initPayload()
{
  HitPayload p;
#ifdef FOREST_AUX_SHADER
  p.color        = vec3(0, 0, 0);
  p.primary      = vec3(0, 0, 0);
  p.primaryHitId = ~0u;
#endif
  return p;
}

struct MinimalHitPayload
{
  vec2 barycentrics;
};

#endif  // PAYLOAD_H
