/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// Pre-pass that bakes the physical sky into a latitude-longitude HDR
// environment map. Run once per sky-parameter change (sun direction,
// turbidity, time of day) by src/renderer/sky_env_map.cpp; the RT rgens
// then sample the result through a heap slot index in
// RtBindings::skyEnvMapTexSlot instead of evaluating the physical sky
// per ray.
//
// Heap-only pipeline: the output storage image is reached through its heap
// slot (`pc.outImageSlot`) and the sky-parameter buffer by address
// (`pc.skyParamAddress`).  See shaders/heap_resources.h and
// src/renderer/sky_env_map.cpp for the matching host plumbing.
#include "nvpro/dh_sky.h"
#include "renderer/sky_env_map.h"  // SkyEnvMapPush + SKY_ENV_MAP_WORKGROUP_SIZE.
#include "heap_resources.h"        // HEAP_IMG_*.

PUSH_DATA(SkyEnvMapPush, pc);

// Convert latitude-longitude coordinates to a direction vector
// Must match directionToLatLong() in dh_sky.h for consistent sampling
vec3 latLongToDirection(vec2 uv)
{
  // UV coordinates are in [0,1]
  // U maps to azimuth [-PI, PI] centered at +Z
  // V maps to elevation [-PI/2, PI/2]

  // Map [0,1] back to [-PI, PI] for azimuth (inverse of directionToLatLong)
  float phi   = (uv.x - 0.5) * 2.0 * M_PI;  // Azimuth: -PI to PI
  float theta = (uv.y - 0.5) * M_PI;        // Elevation: -PI/2 to PI/2

  // Convert spherical to Cartesian
  // Must match directionToLatLong: phi = atan(x, z), so x = sin(phi)*cos(theta), z = cos(phi)*cos(theta)
  float cosTheta = cos(theta);
  float sinTheta = sin(theta);
  float cosPhi   = cos(phi);
  float sinPhi   = sin(phi);

  return normalize(vec3(sinPhi * cosTheta, sinTheta, cosPhi * cosTheta));
}

COMPUTE_ENTRY(main, SKY_ENV_MAP_WORKGROUP_SIZE, SKY_ENV_MAP_WORKGROUP_SIZE, 1)
{
  const uint outSlot = pc.outImageSlot;

  ivec2 imageSizeXY = HEAP_IMG_SIZE_WO(outSlot);
  ivec2 pixelCoord  = ivec2(gl_GlobalInvocationID.xy);

  if(pixelCoord.x >= imageSizeXY.x || pixelCoord.y >= imageSizeXY.y)
    return;

  vec2 uv        = (vec2(pixelCoord) + vec2(0.5, 0.5)) / vec2(imageSizeXY);
  vec3 direction = latLongToDirection(uv);

  // The sky-parameter buffer, read through its pushed address; the same buffer
  // serves the downstream RT pipeline.
  PhysicalSkyParameters skyInfo = addrLoad<PhysicalSkyParameters>(pc.skyParamAddress);

  // The sun disc and glow stay out of the map: texture filtering would smear
  // the disc past the cone the sun sampler covers. rtSampleSkyEnv evaluates
  // that region analytically.
  skyInfo.sunDiskIntensity = 0.0f;

  vec3 color = evalPhysicalSky(skyInfo, direction);

  HEAP_IMG_STORE_WO(outSlot, pixelCoord, vec4(color, 1.0));
}
