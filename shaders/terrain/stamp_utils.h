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

#ifndef STAMP_UTILS_H
#define STAMP_UTILS_H

// Plant-material / OMM-stamp helpers, shared between CPU and GPU.
//
// The negative-material-index convention is the load-bearing trick:
//   * Per-triangle materialIndex >= 0 -> regular GLTF material lookup.
//   * Per-triangle materialIndex <= -STAMP_MATERIAL_ID_FIRST -> plant
//     material rendered via OMM imposter; -materialIndex is the
//     stampMaterialId stored in stampMap, and
//     materialIndexToOmmIndex(materialIndex) is the OmmMetadata array
//     index. The OMM material range maps to the C-side
//     `OMMLOD_OMM_MATERIAL_MICROMAP_BASE` block (see
//     `libs/ommlod/include/ommlod.h` and
//     `libs/ommlod/src/ommlod_omm.cpp`).
//
// CPU consumers: `src/forest/forest_dx12_*.cpp` and
// `src/terrain/terrain_texture_baker.cpp`. GPU consumers:
// `shaders/forest/raytrace_forest_utils.h`,
// `shaders/forest/omm_sparse_data_utils.h`,
// `shaders/renderer/raytrace_beauty_gi_terrain.rchit.hlsl` (stamp
// promotion), the tessellator (stamp heights) and
// `bake_heightmap_delta.comp.hlsl`, which writes the entries.

#ifdef __cplusplus
#include <cstdint>
#endif

// Stamp materialId values stored in the stampMap.
// 0 = empty texel (no plant), valid plant materials start at STAMP_MATERIAL_ID_FIRST.
static const uint32_t STAMP_MATERIAL_ID_FIRST = 2u;

// Per-triangle material indices use a sign convention to distinguish plant
// materials from regular ones: plant materials are stored as negative values
// (-STAMP_MATERIAL_ID_FIRST, -3, -4, ...).  The stamp materialId is the
// negated (positive) form of that index.

#ifdef __cplusplus
inline
#endif
    bool isPlantMaterialIndex(int32_t materialIndex)
{
  return materialIndex <= -int32_t(STAMP_MATERIAL_ID_FIRST);
}

#ifdef __cplusplus
inline
#endif
    uint32_t materialIndexToStampMaterialId(int32_t materialIndex)
{
  return uint32_t(-materialIndex);
}

#ifdef __cplusplus
inline
#endif
    int32_t stampMaterialIdToMaterialIndex(uint32_t stampMaterialId)
{
  return -int32_t(stampMaterialId);
}

#ifdef __cplusplus
inline
#endif
    bool isValidStampMaterialId(uint32_t stampMaterialId)
{
  return stampMaterialId >= STAMP_MATERIAL_ID_FIRST;
}

// Convert a per-triangle materialIndex to an index into the OmmMetadata array.
#ifdef __cplusplus
inline
#endif
    uint32_t materialIndexToOmmIndex(int32_t materialIndex)
{
  return uint32_t(-materialIndex - int32_t(STAMP_MATERIAL_ID_FIRST));
}

// Full-scale values of the packed height and sky-occlusion fields (see the
// entry layout below).
static const uint32_t STAMP_HEIGHT_MAX_VALUE    = 31u;  // (1 << 5) - 1
static const uint32_t STAMP_OCCLUSION_MAX_VALUE = 7u;   // (1 << 3) - 1

// Workgroup edge of bake_heightmap_delta.comp.hlsl: 2D, one thread per stamp
// texel. terrain_texture_baker.cpp sizes its dispatch with the same value.
static const uint32_t STAMP_BAKE_WORKGROUP_SIZE = 8u;

// Packed stamp entry layout in the stampMap (32 bits):
//   [0:15]  stampMaterialId  (16 bits)
//   [16:18] barycentric U    (3 bits, quantized to [0, 7])
//   [19:21] barycentric V    (3 bits, quantized to [0, 7])
//   [22:23] proxy frame      (2 bits: up plus three horizontal axes)
//   [24:26] sky visibility   (3 bits, 0..7: 7 = open sky; the bake stores at least 1)
//   [27:31] height           (5 bits, quantized to [0, 31])
//
// Sky visibility is stored per texel because nothing at runtime can recover
// it: a stamp is a flat sheet at the canopy envelope with nothing above it,
// so every shadow ray it casts escapes and it renders fully sunlit. The real
// groundcover it stands in for shadows its neighbors and the ground between
// them, and that inter-plant shading is most of the dark range in a real
// stand. The geometry that casts it is exactly what the stamp removes, so it
// is measured in the bake, while that geometry still exists.
//
// Coverage is not stored: the runtime does not read it, and the bake keeps it
// for cross-group compositing in its own bake-only accumulator. The five
// height bits span maxStampHeight, which ForestDx12 sets to twice the tallest
// stampable plant.

// Pure-integer field extractors, shared with the CPU side (the stamp
// statistics in terrain_texture_baker.cpp) so both decode one layout.

#ifdef __cplusplus
inline
#endif
    uint32_t stampEntryMaterialId(uint32_t packed)
{
  return packed & 0xFFFFu;
}

#ifdef __cplusplus
inline
#endif
    uint32_t stampEntryProxyFrame(uint32_t packed)
{
  return (packed >> 22) & 3u;
}

#ifdef __cplusplus
inline
#endif
    uint32_t stampEntryOcclusionRaw(uint32_t packed)
{
  return (packed >> 24) & 7u;
}

#ifdef __cplusplus
inline
#endif
    uint32_t stampEntryHeightRaw(uint32_t packed)
{
  return (packed >> 27) & 31u;
}

#ifndef __cplusplus

uvec2 quantizeStampBaryCoords(vec2 baryCoords)
{
  baryCoords    = max(baryCoords, vec2(0.0, 0.0));
  float barySum = baryCoords.x + baryCoords.y;
  if(barySum > 1.0)
    baryCoords /= barySum;

  vec2  scaled    = baryCoords * 7.0;
  uvec2 quantized = uvec2(scaled + 0.5);

  // Independent rounding can otherwise produce U + V == 8, yielding a
  // negative third coordinate and a different OMM micro-triangle at runtime.
  if(quantized.x + quantized.y > 7u)
  {
    vec2 roundingError = vec2(quantized) - scaled;
    if(roundingError.x > roundingError.y)
      --quantized.x;
    else
      --quantized.y;
  }
  return quantized;
}

vec2 stampQuantizedBaryCoords(vec2 baryCoords)
{
  return vec2(quantizeStampBaryCoords(baryCoords)) / 7.0;
}

uint32_t stampProxyFrameHash(uvec2 texel)
{
  uint32_t hash = texel.x * 0x9e3779b9u ^ texel.y * 0x85ebca6bu ^ 0xc2b2ae35u;
  hash ^= hash >> 16;
  hash *= 0x7feb352du;
  hash ^= hash >> 15;
  return hash;
}

vec3 stampProxyFrameNormal(uint32_t proxyFrame, uvec2 texel)
{
  if(proxyFrame == 0u)
    return vec3(0.0, 1.0, 0.0);

  // Randomizing the codebook phase prevents a world-aligned lighting pattern.
  // The three unoriented horizontal axes are 60 degrees apart, so an arbitrary
  // vertical proxy plane is represented with at most 30 degrees of error.
  float phase = float(stampProxyFrameHash(texel) & 0xFFFFu) * (1.0471975511965976 / 65536.0);
  float angle = phase + float(proxyFrame - 1u) * 1.0471975511965976;
  return vec3(cos(angle), 0.0, sin(angle));
}

uint32_t quantizeStampProxyFrame(vec3 worldGeoNormal, uvec2 texel)
{
  uint32_t bestFrame     = 0u;
  float    bestAlignment = abs(worldGeoNormal.y);
  for(uint32_t frame = 1u; frame < 4u; ++frame)
  {
    float alignment = abs(dot(worldGeoNormal, stampProxyFrameNormal(frame, texel)));
    if(alignment > bestAlignment)
    {
      bestAlignment = alignment;
      bestFrame     = frame;
    }
  }
  return bestFrame;
}

// Quantize a [0,1] coverage to 2 bits ({0, 1/3, 2/3, 1}). The bake uses the
// result only to decide whether a texel carries any vegetation at all: level
// 0 leaves it unstamped.
//
// Round-to-nearest is wrong here: every texel below 1/6 coverage would
// collapse to "no vegetation" and everything from 1/6 to 1/2 would be
// promoted to 1/3. Groundcover -- which is what stamps early and is mostly a
// few percent of coverage per texel -- would therefore either vanish or be
// inflated several-fold, and the stamp would not match the geometry it stands
// in for.
//
// `dither` in [0,1) makes the rounding stochastic instead, so the *expected*
// quantized coverage equals `alpha` exactly. Callers pass a per-texel hash, so
// the error is texel-level noise around the right mean; the runtime lookup
// jitter in raytrace_beauty_gi_terrain.rchit is floored at half a texel so
// that this per-texel variance survives instead of being averaged away.
// A dither value that is fixed per texel also keeps the quantizer monotonic in
// `alpha`, which the multi-group compositing in bake_heightmap_delta relies on.
uint32_t quantizeStampAlpha(float alpha, float dither)
{
  return uint32_t(clamp(floor(clamp(alpha, 0.0, 1.0) * 3.0 + clamp(dither, 0.0, 0.99999)), 0.0, 3.0));
}

uint32_t packStampEntry(uint32_t stampMaterialId, vec2 baryCoords, uint32_t proxyFrame, uint32_t quantizedOcclusion, uint32_t heightFixed5)
{
  uvec2 quantizedBary = quantizeStampBaryCoords(baryCoords);
  return (stampMaterialId & 0xFFFFu) | (quantizedBary.x << 16) | (quantizedBary.y << 19) | ((proxyFrame & 3u) << 22)
         | ((quantizedOcclusion & 7u) << 24) | ((heightFixed5 & 31u) << 27);
}

vec2 stampEntryBaryCoords(uint32_t packed)
{
  return vec2(float((packed >> 16) & 7u) / 7.0, float((packed >> 19) & 7u) / 7.0);
}

// Fraction of the sky the texel's real vegetation could see, measured in the
// bake against the actual plants. 1 = fully open, and the quantizer never
// stores 0, so a stamp is never fully black.
float stampEntrySkyVisibility(uint32_t packed)
{
  return float(stampEntryOcclusionRaw(packed)) / float(STAMP_OCCLUSION_MAX_VALUE);
}

// Height as a [0,1] fraction of maxStampHeight (terrainExtractStampHeight in
// terrain_tessellation.h applies the scaling).
float stampEntryHeightNormalized(uint32_t packed)
{
  return float(stampEntryHeightRaw(packed)) / float(STAMP_HEIGHT_MAX_VALUE);
}

#endif  // __cplusplus

#endif  // STAMP_UTILS_H
