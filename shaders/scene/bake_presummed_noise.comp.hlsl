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

// One-shot bake of level 0 of the pre-summed octave volume read by the cloud
// FBM (presummedFBM, shaders/renderer/cloud_density.h). Dispatcher:
// src/scene/noise_texture.cpp, which copies the noise volume into level 1.
//
// With n(x) the smoothstep reconstruction of the noise volume
// (texture_noise.h), level 0 holds n(x) + 0.65 n(2x). Its texel j sits at
// x = j / 2 + 0.25, on the lattice of the finer octave, which therefore reads
// back exactly. The coarser octave's lattice falls between level-0 texels, so
// its texels are a least-squares fit of n(x) under the same reconstruction.
// The fit is separable: per axis, even texel 2m weights the lattice values
// m-3..m+2 by kFitTaps, odd texel 2m+1 weights m-2..m+3 by the taps in
// reverse order.

#include "heap_resources.h"
#include "scene/noise_texture_shaderio.h"

PUSH_DATA(BakePresummedNoisePush, pc);

static const float kFitTaps[6]  = {0.00011, 0.0035, 0.12362, 0.89301, -0.0196, -0.00063};
static const float kPersistence = 0.65;  // the FBM persistence (texture_noise.h)

// Lattice value k of the noise volume, wrapped like its WRAP sampler.
float latticeValue(ivec3 k)
{
  int   mask    = int(pc.textureSize) - 1;
  ivec3 wrapped = k & ivec3(mask, mask, mask);
  return HEAP_TEX_FETCH_3D(pc.noiseTexSlot, wrapped, 0).r;
}

float fitTap(int i, bool mirrored)
{
  return kFitTaps[mirrored ? 5 - i : i];
}

COMPUTE_ENTRY(main, BAKE_NOISE_WORKGROUP_SIZE, BAKE_NOISE_WORKGROUP_SIZE, BAKE_NOISE_WORKGROUP_SIZE)
{
  ivec3 coord = ivec3(gl_GlobalInvocationID.xyz);
  int   size  = 2 * int(pc.textureSize);
  if(coord.x >= size || coord.y >= size || coord.z >= size)
    return;

  ivec3 odd      = coord & 1;
  ivec3 first    = (coord >> 1) - 3 + odd;
  bvec3 mirrored = odd != ivec3(0, 0, 0);

  float coarse = 0.0;
  for(int z = 0; z < 6; ++z)
  {
    float wz = fitTap(z, mirrored.z);
    for(int y = 0; y < 6; ++y)
    {
      float wyz = wz * fitTap(y, mirrored.y);
      for(int x = 0; x < 6; ++x)
        coarse += wyz * fitTap(x, mirrored.x) * latticeValue(first + ivec3(x, y, z));
    }
  }

  float value = coarse + kPersistence * latticeValue(coord);
  HEAP_IMG_STORE_WO_3D(pc.outImageSlot, coord, vec4(value, 0.0, 0.0, 0.0));
}
