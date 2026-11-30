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

#ifndef TEXTURE_NOISE_H
#define TEXTURE_NOISE_H

// =============================================================================
// texture_noise.h -- reconstruction + FBM over the baked 3D noise volume.
// =============================================================================
//
// The volume (shaders/scene/bake_noise_texture.comp.hlsl, owned by
// src/scene/noise_texture.cpp) is read by:
//   - cloud_density.h  (clouds, in the RT raygen / miss shaders).
//   - fog_common.h     (fog and dust density, in fog_raymarch.comp.hlsl and
//                       froxel_volumetrics.comp.hlsl).
// It holds one hashed lattice value per texel (bake_noise_texture.comp.hlsl;
// the hash repeats along (4, 1, -3)), so the smoothing applied at the fetch IS
// the look of the noise; this header is the one place it happens, so clouds and fog cannot
// read the same texels through two different filters.
//
// The header owns no resource binding. The including shader defines
// TEXTURE_NOISE_SAMPLE(_uvw) as the HEAP_TEX_SAMPLE_3D fetch of its own 3D
// noise slot pair before including it:
//   cloud_density.h:              the slots cloudLoadNoiseSlots read from RtBindings
//   fog_raymarch.comp.hlsl:       the noise slots of its push data
//   froxel_volumetrics.comp.hlsl: the noise slots of its push data
// A macro rather than slot parameters, so each includer picks its own slot
// source. The default keeps the header compilable on its own.
#ifndef TEXTURE_NOISE_SAMPLE
#define TEXTURE_NOISE_SAMPLE(_uvw) vec4(0.0, 0.0, 0.0, 0.0)
#endif

// =============================================================================
// Noise from the baked volume
// =============================================================================

// Edge length of the baked noise volume (NOISE_VOLUME_SIZE, render_shaderio.h,
// shared with the host that sizes the texture), i.e. one texel per unit of `x`.
static const float kNoiseVolumeSize = float(NOISE_VOLUME_SIZE);

// The baked volume holds one hashed value per texel, unsmoothed (it repeats
// along (4, 1, -3)), so all of the smoothing happens at the fetch. Trilinear filtering alone is only C0: the
// gradient jumps at every cell wall, and with coarsest cloud FBM cells spanning
// 150-2000 m those walls show as angular, faceted cloud silhouettes. Warping the
// sub-texel fraction through smoothstep before the fetch makes the hardware's
// linear weights follow that curve, so the reconstruction is C1 for one texture
// fetch.
//
// Smoothstep, not the quintic: the sampler's sub-texel weight is fixed-point
// (the sampler's sub-texel precision bits), and the quintic is so flat
// near the lattice that its warped weight rounds to one value over ~20% of each
// cell, trading facets for plateaus; smoothstep's toe stays within one LSB for
// ~4% of a cell.
vec4 optimizedNoise3D(vec3 x)
{
  // Tiles every kNoiseVolumeSize units of `x`. The sampler is WRAP
  // (src/scene/noise_texture.cpp) so the wrap needs no explicit fract();
  // dropping it also keeps precision on large `x`. Texel k is centered at
  // uvw = (k + 0.5) / kNoiseVolumeSize, so the cell walls the filter
  // blends across sit at `x - 0.5`; taking floor/fract there leaves the sample
  // lattice exactly where it was and changes only the blend between corners.
  vec3 texelCoord = x - 0.5;
  vec3 cell       = floor(texelCoord);
  vec3 f          = texelCoord - cell;
  f               = f * f * (3.0 - 2.0 * f);

  vec3  uvw   = (cell + f + 0.5) * (1.0 / kNoiseVolumeSize);
  float noise = TEXTURE_NOISE_SAMPLE(uvw).r;
  return vec4(noise, 0.0, 0.0, 0.0);
}

// =============================================================================
// OCTAVE BAND-LIMITING
// =============================================================================
//
// `footprint` is the width of one render pixel at the sample point, in the units
// of `x`. One texel of an octave spans 1/frequency, so an octave whose cell has
// shrunk towards a pixel carries only aliasing; the octaves are mean-zero, so
// fading one out is the prefiltered answer and needs no renormalization. This
// is the only band-limiting the cloud FBM gets: the volume has no mips
// (src/scene/noise_texture.cpp), and the clouds' pre-summed volume uses its
// level 1 only to apply these weights (cloud_density.h: presummedOctavePair).
//
// OCTAVE_FADE_PIXELS: an octave keeps full weight while its cell is wider than
// 1.5x this many pixels and is gone by 0.5x. Deliberately not 1-2 px: a cloud
// march step integrates tens of meters of the field and DLSS-RR must separate
// that Monte-Carlo noise from structure; octaves surviving to a couple of pixels
// come back as denoiser blotches, and 8 px is what removes them. A footprint of
// 0 disables the fade (the shadow / occlusion taps and the fog density model).
static const float OCTAVE_FADE_PIXELS = 8.0;

float octaveBandLimit(float frequency, float footprint)
{
  if(footprint <= 0.0)
    return 1.0;
  float cellSize = 1.0 / frequency;
  return clamp(cellSize / (OCTAVE_FADE_PIXELS * footprint) - 0.5, 0.0, 1.0);
}

// Fixed two-octave FBM: avoids the general loop below when only two octaves are
// needed (reduces i-cache pressure).
vec4 fbm2(vec3 x, float footprint)
{
  const float lacunarity  = 2.0;
  const float persistence = 0.65;
  float       value       = 0.5 * octaveBandLimit(1.0, footprint) * optimizedNoise3D(x).x;
  value += 0.5 * persistence * octaveBandLimit(lacunarity, footprint) * optimizedNoise3D(x * lacunarity).x;
  return vec4(value, 0.0, 0.0, 0.0);
}

vec4 adaptiveFBM(vec3 x, int32_t octaves, float footprint)
{
  if(octaves <= 2)
    return fbm2(x, footprint);

  const float lacunarity  = 2.0;
  const float persistence = 0.65;

  float amplitude = 0.5;
  float frequency = 1.0;
  float value     = 0.0;

  for(int32_t i = 0; i < octaves; i++)
  {
    // frequency only grows, so once one octave has been band-limited away every
    // finer one has too. Breaking here makes distant clouds *cheaper*: the
    // band-limiting removes taps rather than adding them.
    float weight = octaveBandLimit(frequency, footprint);
    if(weight <= 0.0)
      break;

    value += amplitude * weight * optimizedNoise3D(x * frequency).x;

    amplitude *= persistence;
    frequency *= lacunarity;
  }

  return vec4(value, 0.0, 0.0, 0.0);
}

// Footprint-less overload: the unfiltered field, with every octave at full
// weight. The fog density model (fog_common.h) uses it for all of its taps.
vec4 adaptiveFBM(vec3 x, int32_t octaves)
{
  return adaptiveFBM(x, octaves, 0.0);
}

#endif  // TEXTURE_NOISE_H
