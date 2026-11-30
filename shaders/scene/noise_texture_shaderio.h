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

// Shader I/O of the one-shot 3D noise bake (shaders/scene/bake_noise_texture.comp.hlsl).
//
// CPU producer / dispatcher: src/scene/noise_texture.cpp (NoiseTexture::bakeNoiseTexture).
// Heap-only pipeline: the destination volume is a 3D storage image reached
// through the heap slot in the push block.
#ifndef NOISE_TEXTURE_SHADERIO_H
#define NOISE_TEXTURE_SHADERIO_H

#ifndef __cplusplus
#include "shaderio_core.h"
#else
#include <cstdint>
namespace noise_texture_shaderio {
#endif

// Cubic workgroup; the host dispatches ceil(textureSize / 4) groups per axis.
static const uint32_t BAKE_NOISE_WORKGROUP_SIZE = 4u;

struct BakeNoisePush
{
  uint32_t outImageSlot;  // heap image slot of the 3D R16F volume (UAV at slot + 1)
  uint32_t textureSize;   // cubic, isotropic: one axis is enough
  uint32_t seed;
  uint32_t _pad;  // keeps the struct a multiple of 16 bytes
};

// Pre-summed octave volume bake (shaders/scene/bake_presummed_noise.comp.hlsl):
// level 0 of the 2 * textureSize volume, read back from the noise volume.
struct BakePresummedNoisePush
{
  uint32_t outImageSlot;  // heap image slot of the pre-summed volume (UAV of level 0 at slot + 1)
  uint32_t noiseTexSlot;  // heap image slot of the noise volume (SRV)
  uint32_t textureSize;   // noise volume edge; level 0 is twice that
  uint32_t _pad;
};

#ifdef __cplusplus
}  // namespace noise_texture_shaderio
#endif

#endif  // NOISE_TEXTURE_SHADERIO_H
