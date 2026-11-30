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

// Polyglot header (C++ / HLSL): constants and push-data layout shared between
// the sky environment-map bake shaders and their host dispatcher:
//   - shaders/renderer/sky_envmap.comp.hlsl         (bake: group size, push read)
//   - shaders/renderer/sky_env_importance.comp.hlsl (importance tree + alias tables)
//   - src/renderer/sky_env_map.cpp                  (host: dispatch dims, push write)
// Both sides must agree on the tile size and the push struct, so this file is
// the single source of truth they both read.
//
// The bake pipelines run purely off the descriptor heap: the output storage
// image is reached through its heap slot (`outImageSlot`, heap_resources.h)
// and the sky-parameter buffer by address (`skyParamAddress`).

#ifndef SKY_ENV_MAP_H
#define SKY_ENV_MAP_H 1

#include "shaderio_core.h"  // uint32_t / uint64_t polyglot.

// 2D tile size of the sky envmap bake. 16x16 = 256 invocations/workgroup is a
// safe sweet spot across GPUs for a memory-bound write-only kernel like this.
#define SKY_ENV_MAP_WORKGROUP_SIZE 16
#define SKY_IMPORTANCE_PHI_CELLS 64
#define SKY_IMPORTANCE_Y_CELLS 32
#define SKY_IMPORTANCE_LEAF_COUNT (SKY_IMPORTANCE_PHI_CELLS * SKY_IMPORTANCE_Y_CELLS)
#define SKY_IMPORTANCE_TREE_SIZE (SKY_IMPORTANCE_LEAF_COUNT * 2 - 1)
#define SKY_IMPORTANCE_HEMISPHERE_CELL_COUNT (SKY_IMPORTANCE_LEAF_COUNT / 2)
// Importance buffer layout: the equal-solid-angle sum tree (used for PDF
// evaluation and by the tree-walk sampler), followed by two Vose alias tables
// (one per equal-area hemisphere) as parallel threshold and alias-index arrays
// for the O(1) sampler (LIGHTING_FLAG_SKY_ALIAS_SAMPLING). Cell indices are
// stored as floats and are exact below 2048.
#define SKY_IMPORTANCE_ALIAS_THRESHOLD_OFFSET SKY_IMPORTANCE_TREE_SIZE
#define SKY_IMPORTANCE_ALIAS_INDEX_OFFSET (SKY_IMPORTANCE_ALIAS_THRESHOLD_OFFSET + SKY_IMPORTANCE_LEAF_COUNT)
// Then the sky probes: rtSampleSkyEnv radiance (rgb) toward the zenith, the
// mean over skyAmbientProbeDirection(0..2), and toward the sun center. They are
// per-bake constants, so the raygen reads them instead of sampling the sky.
#define SKY_PROBE_OFFSET (SKY_IMPORTANCE_ALIAS_INDEX_OFFSET + SKY_IMPORTANCE_LEAF_COUNT)
#define SKY_PROBE_ZENITH 0
#define SKY_PROBE_AMBIENT 3
#define SKY_PROBE_SUN 6
#define SKY_PROBE_FLOAT_COUNT 9
#define SKY_IMPORTANCE_BUFFER_FLOAT_COUNT (SKY_PROBE_OFFSET + SKY_PROBE_FLOAT_COUNT)

#ifdef __cplusplus
namespace shaderio {
#endif

// Push-data block consumed by sky_envmap.comp.hlsl and
// sky_env_importance.comp.hlsl, written by SkyEnvMap::update().  Layout:
// 4-byte slot index, 4-byte pad so the addresses stay 8-byte aligned.
struct SkyEnvMapPush
{
  // Heap slot of the bake's output storage image (RGBA32F, UAV at slot + 1).
  uint32_t outImageSlot;
  uint32_t _pad;
  // Shader address of the sky-parameter buffer (PhysicalSkyParameters), the
  // same layout the RT pipeline reads it with (RtBindings::skyParamAddress),
  // so one buffer serves both consumers.
  uint64_t skyParamAddress;
  // Address of a float[SKY_IMPORTANCE_BUFFER_FLOAT_COUNT] block. The second
  // compute pass fills an equal-solid-angle sum tree followed by two exact
  // hemisphere alias tables used for O(1) importance sampling.
  uint64_t importanceTreeAddress;
  uint32_t envMapTexSlot;
  uint32_t envMapSamplerSlot;
};

#ifdef __cplusplus
}  // namespace shaderio
#endif

#ifndef __cplusplus
#include "misc_utils.h"  // M_PI

// Cosine of the cone around the sun that the baked map leaves out (disc and
// glow); rtSampleSkyEnv evaluates the physical sky analytically inside it.
float skyEnvGlowCosine(float sunDiskScale)
{
  const float glowRadius = 1.05f * 10.0f * 0.00465f * sunDiskScale;
  return cos(glowRadius);
}

// Coarse upper-hemisphere directions averaged into SKY_PROBE_AMBIENT.
vec3 skyAmbientProbeDirection(uint i)
{
  return i == 0u ? vec3(0.0f, 1.0f, 0.0f) :     // zenith
         i == 1u ? vec3(0.866f, 0.5f, 0.0f) :   // 60deg off zenith, +x
                   vec3(-0.433f, 0.5f, 0.75f);  // 60deg off zenith, mixed
}

// Equal-area cell layout of the sky importance table: SKY_IMPORTANCE_PHI_CELLS
// azimuth columns over [-pi, pi) by SKY_IMPORTANCE_Y_CELLS rows uniform in
// direction.y over [-1, 1]. The two functions below are the only mapping
// between a cell index and a direction; the tree builder
// (sky_env_importance.comp.hlsl) and the sampler / PDF evaluation in
// raytrace_beauty_gi.rgen.hlsl must agree on it exactly.

// Direction at fractional position `xi` (each component in [0, 1)) inside
// `cell`; xi = 0.5 gives the cell center.
vec3 skyImportanceCellDirection(uint cell, vec2 xi)
{
  uint  cx  = cell % SKY_IMPORTANCE_PHI_CELLS;
  uint  cy  = cell / SKY_IMPORTANCE_PHI_CELLS;
  float phi = (float(cx) + xi.x) * (2.0f * M_PI / float(SKY_IMPORTANCE_PHI_CELLS)) - M_PI;
  float sy  = -1.0f + 2.0f * (float(cy) + xi.y) / float(SKY_IMPORTANCE_Y_CELLS);
  float r   = sqrt(max(0.0f, 1.0f - sy * sy));
  return vec3(sin(phi) * r, sy, cos(phi) * r);
}

// Inverse of the above: the cell that contains `direction`.
uint skyImportanceCellIndex(vec3 direction)
{
  vec3  d     = normalize(direction);
  float phi01 = fract(atan(d.x, d.z) * (0.5f / M_PI) + 0.5f);
  uint  x     = min(uint(phi01 * float(SKY_IMPORTANCE_PHI_CELLS)), uint(SKY_IMPORTANCE_PHI_CELLS - 1));
  uint y = min(uint(clamp(d.y * 0.5f + 0.5f, 0.0f, 0.999999f) * float(SKY_IMPORTANCE_Y_CELLS)), uint(SKY_IMPORTANCE_Y_CELLS - 1));
  return y * SKY_IMPORTANCE_PHI_CELLS + x;
}
#endif  // !__cplusplus

#endif  // SKY_ENV_MAP_H
