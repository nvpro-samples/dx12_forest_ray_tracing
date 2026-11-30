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

// Update cadence: ONE-SHOT bake when the noise volume is created; not part of
// the per-frame pipeline.
// Dispatcher: src/scene/noise_texture.cpp.
// Output: a 3D r16f texture of hashed lattice values in [-1, 1] (the software
// noise's dot-product hash, so values repeat along (4, 1, -3)). Reconstruction and the FBM octaves are applied at sample
// sites (shaders/renderer/texture_noise.h) rather than baked here, so a single
// volume drives clouds, fog and dust.

// Heap-only pipeline: the host pushes the destination heap slot + seed + size
// as a BakeNoisePush (shaders/scene/noise_texture_shaderio.h, shared with
// NoiseTexture).

#include "heap_resources.h"
#include "scene/noise_texture_shaderio.h"

PUSH_DATA(BakeNoisePush, pc);

uint32_t pcg(uint32_t v)
{
  uint32_t state = v * 747796405u + 2891336453u;
  uint32_t word  = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

// One hash of 19x + 593y + 223z (+ seed) per texel, in [-1, 1], as the
// software noise; since 19*4 + 593*1 - 223*3 = 0, values repeat along
// (4, 1, -3). All smoothing happens at the fetch (optimizedNoise3D in
// shaders/renderer/texture_noise.h).
float texelNoise3D(ivec3 coord)
{
  const vec3 PRIME_VEC = vec3(19.0, 593.0, 223.0);
  float      n         = dot(vec3(coord), PRIME_VEC) + float(pc.seed);
  float      hash      = float(pcg(floatBitsToUint(n))) / 4294967296.0;
  return hash * 2.0 - 1.0;  // Map [0,1] to [-1,1]
}

COMPUTE_ENTRY(main, BAKE_NOISE_WORKGROUP_SIZE, BAKE_NOISE_WORKGROUP_SIZE, BAKE_NOISE_WORKGROUP_SIZE)
{
  ivec3 coord = ivec3(gl_GlobalInvocationID.xyz);
  // `textureSize` is the cubic dimension on every axis; the bake is the only
  // writer, so it stays in sync with the underlying image.
  ivec3 size = ivec3(pc.textureSize, pc.textureSize, pc.textureSize);

  if(coord.x >= size.x || coord.y >= size.y || coord.z >= size.z)
    return;

  // Base noise only; the FBM octaves are applied at runtime.
  float noiseValue = texelNoise3D(coord);
  HEAP_IMG_STORE_WO_3D(pc.outImageSlot, coord, vec4(noiseValue, 0.0, 0.0, 0.0));
}
