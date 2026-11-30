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

// Light-related data structures and utilities, shared between CPU (C++)
// and GPU (HLSL).
//
// CPU producer / dispatcher: src/scene/light_dx12.cpp.
//   - Allocates the LightsShaderIO buffer; the LightRenderData /
//     LightMetadata buffers belong to SceneDx12 (SceneDx12::uploadLightRenderData).
//   - Dispatches lights_update.comp.hlsl every frame, then
//     light_geometry_write_instances.comp.hlsl for the PTLAS / TLAS.
//   - The matching light grid is built by scene_update_light_grid.comp.hlsl,
//     dispatched from src/scene/scene_dx12.cpp (SceneDx12::updateLightGrid).
//
// GPU consumers:
//   - shaders/scene/light_sampling.h (NEE in raytrace_beauty_gi.rgen.hlsl).
//   - shaders/renderer/froxel_sampling.h (local-light halos in the fog march;
//     shares the range window and spot cone below with light_sampling.h).
//   - shaders/renderer/light_hit.h (emissive HitState of the beauty and aux
//     light hit shaders).
#ifndef LIGHT_SHADERIO_H
#define LIGHT_SHADERIO_H

#ifndef __cplusplus
#include "scene/scene_shaderio.h"
#include "shaderio_core.h"
#include "misc_utils.h"  // M_PI, luminance601
#define INLINE
#else
#include <glm/glm.hpp>
#include <glm/detail/type_half.hpp>
using namespace glm;
#define INLINE inline
using float16_t = glm::detail::hdata;
namespace light_shaderio {
#endif

// Light type flags (packed into flags field)
#define TERRAIN_LIGHT_TYPE_MASK 0x000000FFu  // Bits 0-7: light type
#define TERRAIN_LIGHT_TORCH 0u
#define TERRAIN_LIGHT_MAGIC_STONE 1u
#define TERRAIN_LIGHT_FIREFLY 2u
#define TERRAIN_LIGHT_PROJECTILE 3u
// Number of light types above; LightsDx12 creates one emissive material per type.
#define TERRAIN_LIGHT_TYPE_COUNT 4u

#define TERRAIN_LIGHT_IS_SPARK 0x00000100u      // Bit 8: projectile impact flash / shrapnel
#define TERRAIN_LIGHT_IS_SPOTLIGHT 0x00000200u  // Bit 9: is spotlight

// Workgroup widths of the light compute passes.  The host divides its dispatch
// counts by these; the shaders size their thread groups from them.
static const uint32_t LIGHTS_WORKGROUP_SIZE     = 256;  // lights_update, light_geometry_write_instances
static const uint32_t LIGHT_GRID_WORKGROUP_SIZE = 256;  // scene_update_light_grid

// Directions are packed with compress_unit_vec / decompress_unit_vec from
// scene_shaderio.h.
#ifndef __cplusplus

// Spot angle is packed into a uint8 covering 0-π.
float unpackSpotAngle(uint8_t packed)
{
  return (float(packed) / 255.0) * M_PI;  // 0-255 -> 0-π
}

#endif

// Light structure for rendering
#ifdef __cplusplus
struct LightRenderData
{
  vec3      position;    // World position (animated) - 12 bytes
  float16_t radius;      // Light influence radius (meters) - 2 bytes
  float16_t sphereSize;  // Drawn sphere diameter (m); the local-light sampling uses its silhouette - 2 bytes

  uint8_t  colorR;           // Normalized color (0-255) - 1 byte
  uint8_t  colorG;           // 1 byte
  uint8_t  colorB;           // 1 byte
  uint8_t  spotAnglePacked;  // Spotlight angle packed (0-255 -> 0-π) - 1 byte
  float    intensity;        // Pre-computed intensity - 4 bytes
  uint32_t directionPacked;  // Encoded direction (octahedral) - 4 bytes
  uint32_t flags;            // Light type and flags - 4 bytes
};
// The HLSL side reads the same 32 bytes as one vec4 + one uvec4 (below).
static_assert(sizeof(LightRenderData) == 32, "LightRenderData must be 32 bytes to match the HLSL vec4 + uvec4 view");
#else
struct LightRenderData
{
  vec4  v0;  // position.xyz, radius (float16), sphere size (float16)
  uvec4 v1;  // color.r, color.g, color.b, spot (8 bit), intensity (float), direction (packed uint32), flags (uint32)
};

vec3 getLightPosition(LightRenderData light)
{
  return light.v0.xyz;
}
void setLightPosition(inout LightRenderData light, vec3 pos)
{
  light.v0.xyz = pos;
}

float getLightRadius(LightRenderData light)
{
  return unpackHalf2x16(floatBitsToUint(light.v0.w)).x;
}
float getLightSphereSize(LightRenderData light)
{
  return unpackHalf2x16(floatBitsToUint(light.v0.w)).y;
}

vec3 getLightColor(LightRenderData light)
{
  return vec3(float(light.v1.x & 0xFF) / 255.0, float((light.v1.x >> 8) & 0xFF) / 255.0, float((light.v1.x >> 16) & 0xFF) / 255.0);
}
float getLightSpotAngle(LightRenderData light)
{
  return unpackSpotAngle(uint8_t(light.v1.x >> 24));
}

float getLightIntensity(LightRenderData light)
{
  return uintBitsToFloat(light.v1.y);
}
vec3 getLightDirection(LightRenderData light)
{
  return decompress_unit_vec(light.v1.z);
}
uint32_t getLightFlags(LightRenderData light)
{
  return light.v1.w;
}

// Projectile lights that are not spotlights reuse directionPacked to carry a
// 0..1 visual fade; every consumer of the packed direction gates on
// TERRAIN_LIGHT_IS_SPOTLIGHT or on a spot angle above 0, which only spotlights
// have. Written by packProjectileFade() on the CPU side
// (renderer_scene.cpp). Meaningless for spotlights (flashlights, aircraft
// searchlights) and every other light type.
float getLightProjectileFade(LightRenderData light)
{
  return float(light.v1.z & 0xFFFFu) * (1.0 / 65535.0);
}

// Radius beyond which the light's inverse-square contribution is negligible.
// Single source of truth shared by the light-grid culling (which cells a light
// is registered to) and the shading-side range window, so the two agree and the
// illumination can fade smoothly to zero exactly where the grid stops the light.
// = sqrt(luminance * intensity / visibilityThreshold), floored by the light's
// own radius; spotlights use their radius instead.
float lightEffectiveRange(LightRenderData light)
{
  float       colorLuminance      = luminance601(getLightColor(light));
  float       totalIntensity      = colorLuminance * getLightIntensity(light);
  const float visibilityThreshold = 0.01;
  float       effectiveRange      = sqrt(totalIntensity / visibilityThreshold);
  effectiveRange                  = max(effectiveRange, getLightRadius(light));
  // Spotlights honor their radius as the authoritative reach, DECOUPLED from
  // brightness -- a bright flashlight should still be short-range. The radius
  // is scaled by the square root of the intensity multiplier at creation
  // (appendFlashlightLikeLight), so the handheld stays at its flashlightRange
  // while the 1000x searchlight reaches about 32x as far. Point lights
  // (torches/stones/fireflies, spotAngle 0) keep the intensity reach.
  if(getLightSpotAngle(light) > 0.0)
    effectiveRange = getLightRadius(light);
  return effectiveRange;
}

// Range window on top of the inverse-square falloff, saturate(1 - (d/range)^4)^2
// (UE4/Frostbite): ~1 near the light and exactly 0 at `range`, so the light
// fades out where the grid stops it instead of ending on the hard-edged disc the
// raw term (still ~visibilityThreshold there) would leave.  One definition for
// the surface path (light_sampling.h) and the fog halos (froxel_sampling.h).
// `distSq` is the squared distance to the light.
float lightRangeWindow(float distSq, float range)
{
  float rangeSq  = max(range * range, 1e-6);
  float distNorm = distSq / rangeSq;  // (d / range)^2
  float rangeWin = clamp(1.0 - distNorm * distNorm, 0.0, 1.0);
  return rangeWin * rangeWin;
}

// Spot-cone falloff: 1 inside 70% of the cone's half angle, smoothstepped to 0
// at 105% of it; 1 for point lights. `lightDir` is the unit direction from the
// shaded (or fog-sampled) point TOWARD the light. Shared for the same reason as
// lightRangeWindow: one cone edge for the surface and for the fog.
float lightSpotConeFalloff(LightRenderData light, vec3 lightDir)
{
  if((getLightFlags(light) & TERRAIN_LIGHT_IS_SPOTLIGHT) == 0u)
    return 1.0;

  float spotAngle = getLightSpotAngle(light);
  vec3  spotDir   = getLightDirection(light);

  float cosAngle      = dot(spotDir, -lightDir);
  float coneHalfAngle = spotAngle * 0.5;

  // A zero spot angle collapses both edges; smoothstep needs outer < inner.
  float cosInnerAngle = cos(coneHalfAngle * 0.7);
  float cosOuterAngle = min(cos(coneHalfAngle * 1.05), cosInnerAngle - 1e-4);

  return smoothstep(cosOuterAngle, cosInnerAngle, cosAngle);
}

// Buffer reference declaration for LightRenderData
BUFFER_REF_DECL(LightRenderData);

#endif

// Light metadata for animation and physics (CPU/compute-side only, not used in rendering)
// Separated from render data to minimize memory bandwidth during ray tracing
struct LightMetadata
{
  vec3  basePosition;  // Base world position (before animation)
  float animPhase;     // Random phase offset (0-2π)

  float animSpeed;  // Animation speed multiplier
  // Position at the previous frame, for the light-sphere motion vectors: set by
  // the CPU for the lights it moves, by lights_update for the animated ones.
  vec3 previousPosition;
};

#ifdef __cplusplus
static_assert(sizeof(LightMetadata) == 32, "LightMetadata must be 32 bytes to match its HLSL layout");
#else
BUFFER_REF_DECL(LightMetadata);
#endif

// Light grid render data - ONLY data needed for ray tracing shaders (hot path!)
// This is what gets bound to shaders for light sampling during rendering
struct LightGridRenderData
{
  vec2  terrainSize;     // Terrain size in meters (for cell coordinate calculation)
  uvec2 gridResolution;  // Grid resolution (number of cells in X and Y)

  uint64_t cellOffsets;  // Address to cell offset buffer
  uint64_t indices;      // Address to light index buffer

  uint64_t lights;        // Address to the unified light render buffer
  uint64_t cellCounters;  // Address to per-cell light counts (for proper sampling)

  uint32_t lightCount;  // Total number of lights in the buffer
  float    cellSize;    // Size of each cell in meters
  uint32_t lightBaseMaterialIndex;  // Base material index for emissive light materials (per-type: +0=torch, +1=magic stone, +2=firefly, +3=projectile)
  uint32_t _pad1;
};
#ifndef __cplusplus
BUFFER_REF_DECL(LightGridRenderData);

// Grid cell of a world XZ position.  The one definition shared by the grid
// build (scene_update_light_grid.comp.hlsl) and every consumer that looks a
// point up (light_sampling.h, froxel_sampling.h), so registration and lookup
// can never disagree.
uvec2 getLightGridCell(vec2 worldPosXZ, vec2 terrainSize, uvec2 gridResolution)
{
  vec2  offset     = worldPosXZ + terrainSize * 0.5;
  vec2  normalized = offset / terrainSize;
  uvec2 cell       = uvec2(clamp(normalized * vec2(gridResolution), vec2(0.0, 0.0), vec2(gridResolution) - vec2(1.0, 1.0)));
  return cell;
}
#endif

// Push-data block of scene_update_light_grid.comp.hlsl (heap-only pipeline,
// dispatched by SceneDx12::updateLightGrid).  Natural layout: two 4-byte counts,
// then three 8-byte addresses.
struct LightGridPush
{
  uint32_t lightCount;
  uint32_t maxLightsPerCell;   // SceneDx12's kMaxLightsPerCell
  uint64_t lights;             // LightRenderData buffer address
  uint64_t cellCounters;       // per-cell atomic insertion counters
  uint64_t gridConfigAddress;  // LightGridRenderData buffer address
};

// Unified shader I/O for lights
// Both light update and geometry writing kernels use this structure.
// Loaded on the GPU from a raw buffer (natural layout), so every uint64_t has
// to sit on an 8-byte offset on both sides: the pad members make that
// alignment padding explicit rather than relying on the two compilers agreeing.
struct LightsShaderIO
{
  float currentTime;   // Animation clock in MILLISECONDS (lights_update.comp.hlsl converts to seconds)
  float previousTime;  // The same clock at the previous frame, for the light motion vectors

  uint64_t writeInstances;
  uint64_t writeInstancesCounterAddress;

  // Regular TLAS support
  uint64_t tlasInstanceDescriptors;
  uint32_t useRegularTlas;

  uint32_t baseInstanceIndex;
  uint32_t hitGroupIndex;
  uint32_t uniqueInstanceIndex;
  uint32_t lightCount;  // Total number of lights (all types)
  uint32_t pad1;

  uint64_t blasAddress;  // Single BLAS address (reused for all light instances)
  uint64_t lights;       // Address to the unified light render buffer (LightRenderData)

  uint64_t lightMetadata;       // Address to light metadata buffer (LightMetadata - for animation)
  uint32_t previousLightCount;  // For handling removals
  uint32_t maxLightCount;       // Max count for handling removals

  uint64_t perInstanceIndexMetadata;  // PerInstanceIndexMetadata buffer (the kernels do not load the Scene block)

  // Terrain parameters for height sampling
  vec2     terrainSize;         // Terrain size in meters (XZ)
  uint32_t geometryEnabled;     // 1 = write geometry, 0 = skip geometry writing
  float    terrainHeightScale;  // Heightmap value to meters

  float terrainHeightOffset;  // Firefly height above the terrain, meters

  uint32_t torchBobbingEnabled;    // 1 = torch bobbing animation active
  float    torchBobbingAmplitude;  // Vertical amplitude in meters
  float    torchBobbingSpeed;      // Bobbing angular frequency, rad/s
};

// Push-data block consumed by both lights_update.comp.hlsl and
// light_geometry_write_instances.comp.hlsl.  Both pipelines run heap-only,
// so the per-frame LightsShaderIO address and the terrain heightmap heap-slot
// pair travel as push data.
// Two shaders, ONE struct: write_instances ignores the heightmap fields, so
// it pays 8 bytes to keep the host bookkeeping trivial.
//
// Natural layout:
//   - 8-byte address first (already 8-aligned),
//   - then two 4-byte slot indices.
struct LightsPush
{
  // Address of the LightsShaderIO buffer, read with addrLoad.
  uint64_t ioAddress;
  // Heap SRV slot of the terrain heightmap.  Only read by lights_update; the
  // write_instances pipeline declares the same push block but never indexes
  // the heap with it.
  uint32_t heightMapTexSlot;
  // Heap slot of the terrain heightmap's sampler.
  uint32_t heightMapSamplerSlot;
};

#ifdef __cplusplus
// The HLSL side reads these through addrLoad; tests/shaders/headers_shared.comp.hlsl asserts the same sizes.
static_assert(sizeof(LightGridRenderData) == 64, "light_shaderio::LightGridRenderData size");
static_assert(offsetof(LightsShaderIO, writeInstances) == 8, "light_shaderio::LightsShaderIO::writeInstances offset");
static_assert(offsetof(LightsShaderIO, blasAddress) == 56, "light_shaderio::LightsShaderIO::blasAddress offset");
static_assert(offsetof(LightsShaderIO, perInstanceIndexMetadata) == 88, "light_shaderio::LightsShaderIO::perInstanceIndexMetadata offset");
static_assert(sizeof(LightsShaderIO) == 128, "light_shaderio::LightsShaderIO size");
}  // namespace light_shaderio
#endif

#endif  // LIGHT_SHADERIO_H
