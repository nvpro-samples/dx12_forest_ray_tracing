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

// Froxel volumetrics data structures, shared between CPU (C++) and GPU (HLSL).
//
// Froxels are frustum-aligned voxels covering the view frustum in a 3D grid
// (screen tiles in X/Y, logarithmic depth slices in Z). The volume stores the
// pre-integrated transmittance from the camera to each froxel in alpha; the RGB
// in-scatter channels are written as zero (fog color comes from the
// fog_raymarch pass).
//
// Producers / consumers:
//   - src/renderer/: allocates the FroxelConfig buffer and the 3D images, and
//     dispatches froxel_volumetrics.comp.hlsl (extinction, then ray-march
//     integration) before the RT passes in frames where fog contributes
//     extinction.
//   - shaders/postprocess/fog_raymarch.comp.hlsl (through froxel_sampling.h
//     and fog_common.h) reads FroxelConfig; compositing.comp.hlsl samples the
//     volume to size the visibility blur.
#ifndef FROXEL_SHADERIO_H
#define FROXEL_SHADERIO_H

#ifndef __cplusplus
#include "scene/scene_shaderio.h"
#include "shaderio_core.h"
#include "misc_utils.h"  // M_PI
#define INLINE
#else
#include <glm/glm.hpp>
using namespace glm;
#define INLINE inline
namespace froxel_shaderio {
#endif

// Froxel grid constants. X and Y follow the screen resolution divided by
// FroxelConfig::froxelTileSize; Z uses a logarithmic depth distribution.
#define FROXEL_DEPTH_SLICES 256      // Upper bound on the number of depth slices
#define FROXEL_COMPUTE_GROUP_SIZE 8  // Compute shader workgroup size

// Configuration for froxel volume.
//
// Loaded with addrLoad<FroxelConfig> from its pushed address (natural
// layout), so the only alignment rule is the 8-byte one on the uint64_t
// addresses; the field order keeps each of them on an 8-byte offset with no
// implicit padding ahead of it, and the _pad members only round the rows out.
struct FroxelConfig
{
  uvec3 gridResolution;  // Number of froxels in X, Y, Z

  float nearPlane;      // Near plane distance
  float farPlane;       // Far plane distance (maximum fog range)
  float fogDensity;     // Global fog density coefficient (0 = no fog, higher = denser)
  float fogScattering;  // Scattering coefficient (controls how much light scatters)

  float fogAbsorption;  // Absorption coefficient (controls how much light is absorbed)
  float fogAnisotropy;  // Henyey-Greenstein phase function parameter (|g| < 1; the UI and config clamp to +-0.99)
  float temporalBlend;  // History weight of the froxel volume, same froxel (0 = no blend, 1 = full history)

  vec2     screenSize;       // Screen dimensions in pixels
  float    timeSec;          // animation clock, seconds
  uint32_t depthIsHardware;  // The depth guide holds clip z / w (dlssUseHwDepth), not a view distance

  mat4 invViewMatrix;  // Inverse view matrix (for world space reconstruction)
  mat4 invProjMatrix;  // Inverse projection matrix

  // Address suffix keeps the field distinct from the shader-side
  // LIGHT_GRID_CONFIG macro used by the RT path.
  uint64_t lightGridConfigAddress;  // Address of light grid config for light sampling

  float heightFogDensity;  // Additional fog density based on height
  float heightFogFalloff;  // Exponential scale: height fog falls by 1/e per this many meters above heightFogOffset
  float heightFogOffset;   // Base height for height-based fog
  float noiseScale;        // Scale of noise for fog variation
  float noiseStrength;     // Strength of noise-based density variation

  float    maxFogHeight;    // Fog height scale: density exp(-3y / maxFogHeight), marched up to 4x
  uint32_t froxelTileSize;  // Screen tile size in pixels (e.g., 2 = 2x2 pixels per froxel XY)
  uint32_t fogEnabled;      // Master toggle for volumetric fog (0 = disabled, non-zero = enabled)
  float    dustDensity;     // Wind-driven dust density (0 = no dust, higher = more dust when windy)
  float    dustHeight;      // Dust height cap before noise (thin dust stays lower; noise moves the top +-40%)

  uint64_t tlasAddress;  // Acceleration structure address for ray queries (light visibility)

  vec2  windGridSize;        // Size of the wind grid in world units
  vec2  terrainSize;         // Terrain size in world units (for heightmap sampling)
  float terrainHeightScale;  // Maximum terrain height for heightmap scaling
  float _pad7;

  vec3  fogColor;  // Albedo/tint for fog scattering (e.g., light gray for mist)
  float _pad8;
  vec3  dustColor;  // Albedo/tint for dust scattering (e.g., tan/brown for desert dust)
  float _pad9;

  uint64_t sceneBuffer;     // Scene buffer address for accessing wind data same way as trees
  uvec2    windResolution;  // Resolution of the wind velocity grid (from scene)

  uint32_t windSpeedOverlay;      // If non-zero, render wind speed as false color
  float    windOverlayHeight;     // Height of wind overlay fog layer above terrain (meters)
  uint32_t primaryRaymarchSteps;  // Minimum ray march steps for primary fog rays (at most 96 are used)
};

#ifdef __cplusplus
// The HLSL side reads it through addrLoad; tests/shaders/headers_shared.comp.hlsl asserts the same size.
static_assert(sizeof(FroxelConfig) == 328, "froxel_shaderio::FroxelConfig size");
}  // namespace froxel_shaderio
#endif

#ifndef __cplusplus

INLINE vec2 getSliceDepthBounds(uint32_t slice, float nearPlane, float farPlane, uint32_t numSlices)
{
  float logNear = log(nearPlane);
  float logFar  = log(farPlane);
  float tNear   = float(slice) / float(numSlices);
  float tFar    = float(slice + 1) / float(numSlices);
  return vec2(exp(logNear + tNear * (logFar - logNear)), exp(logNear + tFar * (logFar - logNear)));
}

// Henyey-Greenstein phase function for anisotropic scattering
// g parameter: -1 = strong back-scattering, 0 = isotropic, 1 = strong forward-scattering
INLINE float henyeyGreenstein(float cosTheta, float g)
{
  float g2    = g * g;
  float denom = 1.0 + g2 - 2.0 * g * cosTheta;
  return (1.0 - g2) / (4.0 * M_PI * pow(denom, 1.5));
}


// Bilinear footprint of a world XZ position on the wind simulation grid: the
// four cell indices (x0y0, x0y1, x1y0, x1y1) and the interpolation weights.
// With `zeroOutside` a position outside the grid returns false; otherwise it
// is clamped to the border cells.
INLINE bool windGridFootprint(vec2 worldPosXZ, vec2 gridSize, uvec2 resolution, bool zeroOutside, out uvec4 cellIndex, out vec2 frac)
{
  vec2 planePosition = (worldPosXZ + gridSize * 0.5) / max(gridSize, vec2(1.0, 1.0));
  if(zeroOutside && (planePosition.x < 0.0 || planePosition.x > 1.0 || planePosition.y < 0.0 || planePosition.y > 1.0))
    return false;

  vec2 planeLocation = clamp(planePosition * vec2(resolution), vec2(0, 0), vec2(resolution) - vec2(1, 1));

  ivec2 cell00 = ivec2(floor(planeLocation));
  frac         = planeLocation - vec2(cell00);

  ivec2 maxCell = ivec2(resolution) - 1;
  ivec2 cell01  = clamp(cell00 + ivec2(0, 1), ivec2(0, 0), maxCell);
  ivec2 cell10  = clamp(cell00 + ivec2(1, 0), ivec2(0, 0), maxCell);
  ivec2 cell11  = clamp(cell00 + ivec2(1, 1), ivec2(0, 0), maxCell);
  cell00        = clamp(cell00, ivec2(0, 0), maxCell);

  uint32_t stride = resolution.x;
  uint32_t maxIdx = resolution.x * resolution.y;
  cellIndex       = uvec4(min(uint32_t(cell00.y) * stride + uint32_t(cell00.x), maxIdx - 1u),
                          min(uint32_t(cell01.y) * stride + uint32_t(cell01.x), maxIdx - 1u),
                          min(uint32_t(cell10.y) * stride + uint32_t(cell10.x), maxIdx - 1u),
                          min(uint32_t(cell11.y) * stride + uint32_t(cell11.x), maxIdx - 1u));
  return true;
}

// Horizontal (XZ) wind velocity at a windGridFootprint(), read from the
// vec4-strided air velocity buffer (vx, vy, vz, unused).
INLINE vec2 windGridSampleVelocityXZ(uint64_t velocityAddress, uvec4 idx, vec2 frac)
{
  vec2 v00 = vec2(SHIO_LOAD(F32Buffer, velocityAddress, 4u * idx.x),
                  SHIO_LOAD(F32Buffer, velocityAddress, 4u * idx.x + 2u));
  vec2 v01 = vec2(SHIO_LOAD(F32Buffer, velocityAddress, 4u * idx.y),
                  SHIO_LOAD(F32Buffer, velocityAddress, 4u * idx.y + 2u));
  vec2 v10 = vec2(SHIO_LOAD(F32Buffer, velocityAddress, 4u * idx.z),
                  SHIO_LOAD(F32Buffer, velocityAddress, 4u * idx.z + 2u));
  vec2 v11 = vec2(SHIO_LOAD(F32Buffer, velocityAddress, 4u * idx.w),
                  SHIO_LOAD(F32Buffer, velocityAddress, 4u * idx.w + 2u));
  return mix(mix(v00, v10, frac.x), mix(v01, v11, frac.x), frac.y);
}

// Scalar per-cell field (e.g. dust density) at a windGridFootprint().
INLINE float windGridSampleScalar(uint64_t address, uvec4 idx, vec2 frac)
{
  float d00 = SHIO_LOAD(F32Buffer, address, idx.x);
  float d01 = SHIO_LOAD(F32Buffer, address, idx.y);
  float d10 = SHIO_LOAD(F32Buffer, address, idx.z);
  float d11 = SHIO_LOAD(F32Buffer, address, idx.w);
  return mix(mix(d00, d10, frac.x), mix(d01, d11, frac.x), frac.y);
}

#endif  // !__cplusplus

#endif  // FROXEL_SHADERIO_H
