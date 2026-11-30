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

// Shared HLSL prelude for every ray-tracing shader (rgen, rchit, rmiss).
//
// RT resource binding contract: constant-buffer-style structures are reached from
// the pushed RtBindings address, while sampled images, storage images,
// and samplers are heap slot indices.  render_shaderio.h owns the
// `RtBindings` layout; the macros below keep shader call sites terse.
//
// Author notes for new RT shaders:
//   * Reach buffer / image / sampler resources through the macros below;
//     do not add per-shader resource declarations.
//   * The TLAS is `ADDR_TLAS(RTB.tlasAddress)`.
//   * RTB / FRAME_INFO / SKY_INFO / LIGHT_GRID_CONFIG are buffer loads at each
//     use; the compiler fetches only the fields a site reads.
//   * TERRAIN_HEIGHT_MAP, SKY_ENV_MAP, ... expand to a `(texSlot, samSlot)`
//     pair.  Sample them through the HEAP_PAIR_* accessors of misc_utils.h,
//     e.g. `HEAP_PAIR_TEX_SAMPLE_2D(TERRAIN_HEIGHT_MAP, uv)`, or hand the pair
//     to a helper taking `(uint texSlot, uint samSlot)`.
//   * `MAT_EVAL_TEXTURE(idx)` is the slot pair of bindless texture `idx`,
//     resolved from the slot buffer reached through `pc.bindlessTextureSlots`.
//   * RT_IMAGE* are the G-buffer storage-image slots; write them with
//     `HEAP_IMG_STORE_RW(HEAP_RT_GBUFFER_RW, RT_IMAGE_AO, coord, value)`
//     (the R32F RT_IMAGE_DEPTH through heapImageStore2D_r).
#ifndef RAYTRACE_COMMON_H
#define RAYTRACE_COMMON_H


#ifndef __cplusplus

#include "renderer/render_shaderio.h"
#include "scene/light_shaderio.h"
#include "renderer/payload.h"
#include "nvpro/random.h"
#include "nvpro/constants.h"
#include "shaderio_core.h"
#include "scene/scene_shaderio.h"
#include "renderer/froxel_shaderio.h"
#include "heap_resources.h"
#include "misc_utils.h"
#include "renderer/sky_env_map.h"
// dh_sky.h is included up-front because the RtSkyInfoBuf declaration below
// needs the PhysicalSkyParameters struct in scope.
#include "nvpro/dh_sky.h"

// 1 = two triplanar normal scales instead of three (a third, stretched copy
// adds tilt rather than canceling it).
#define TERRAIN_TRIPLANAR_TWO_SCALE 1
// 1 = derive the terrain geometric normal from the fully displaced height field
// (material displacement shows in the lighting; heavier to compile), 0 = from
// the terrain normal map / heightmap gradients only.
#define TERRAIN_RT_DISP_NORMALS 1
// Use faster stochastic triplanar sampling (1 tap/cell).
// NOTE: 1 = nearest simplex vertex only (seams at cell edges).
//       0 = blend of the three simplex vertices (smooth, 3x the texture taps).
#define TERRAIN_TRIPLANAR_FAST_STOCHASTIC 0
// Faster displaced-normal sampling: the four corner materials are looked up once and
// their bilinear weights, taken at the center, serve all four taps.
#define TERRAIN_RT_FAST_DISP_NORMALS 1
// Snap triplanar anchor in world space (meters) on displaced vertices.
#define TERRAIN_TRIPLANAR_SNAP_SCALE 0.0001
// Pixel-footprint range (world-space meters per pixel) of the terrain LOD
// signal, which ramps 0→1 via smoothstep between NEAR and FAR. In
// forest/raytrace_forest_utils.h it drives only smooth far-field blends (the
// macro-albedo strength and the vegetation-green reduction), never a switch.
#define TERRAIN_LOD_FOOTPRINT_NEAR 0.02
#define TERRAIN_LOD_FOOTPRINT_FAR 0.15


// ---------------------------------------------------------------------------
// Push data.
// ---------------------------------------------------------------------------
// The shader receives PushConstant through the root push-data buffer.  A
// shader that declares its own push struct defines
// RAYTRACE_COMMON_OVERRIDE_PUSH_CONSTANT ahead of this include; its struct
// must still carry `rtBindings` and `scene`.
//
// `pc` is a load at each use rather than a static const copy: a copy made at
// shader entry stays live across every TraceRay / Invoke and is saved and
// restored with the reordered thread, which costs more than the reload.
#ifndef RAYTRACE_COMMON_OVERRIDE_PUSH_CONSTANT
#define pc g_pushData.Load<PushConstant>(0)
#endif


// ---------------------------------------------------------------------------
// Addressed constant accessors.  See render_shaderio.h::RtBindings for the
// field semantics — every field on RTB either points at a buffer or
// indexes into the descriptor heap (heap_resources.h).
// ---------------------------------------------------------------------------
SHIO_BUFFER_REF_DECLARE(RtBindingsBuf, RtBindings, , 8);
SHIO_BUFFER_REF_DECLARE(RtFrameInfoBuf, FrameInfo, , 8);
SHIO_BUFFER_REF_DECLARE(RtSkyInfoBuf, PhysicalSkyParameters, , 8);
SHIO_BUFFER_REF_DECLARE(RtLightGridConfigBuf, LightGridRenderData, , 8);

// Bindless texture slot array.  Each entry is a BindlessTextureSlot
// (imageSlot, samplerSlot) into the descriptor heap, read as one uvec2 so a
// lookup is a single load; MAT_EVAL_TEXTURE below resolves one entry.
SHIO_BUFFER_REF_DECLARE_ARRAY(RtBindlessTextureSlotsBuf, uvec2, , 8);

// Constant blocks reached through the RtBindings addresses, loaded at each use
// (the compiler keeps the fields a site reads). Names and fields match the host
// C++ structs so shader code can use e.g. `FRAME_INFO.field`.
#define RTB SHIO_FIELD_LOAD(RtBindingsBuf, pc.rtBindings)
#define FRAME_INFO SHIO_FIELD_LOAD(RtFrameInfoBuf, RTB.frameInfoAddress)
#define SKY_INFO SHIO_FIELD_LOAD(RtSkyInfoBuf, RTB.skyParamAddress)
#define LIGHT_GRID_CONFIG SHIO_FIELD_LOAD(RtLightGridConfigBuf, RTB.lightGridConfigAddress)


// ---------------------------------------------------------------------------
// Primary camera ray construction, shared by every raygen so the clip planes
// are honored identically in all of them.
//
// `ndc` is the pixel in [-1,1]. Both clip planes are unprojected rather than
// just the far one, because tMin/tMax are measured between the two world-space
// crossings: nearPlane and farPlane are view-space Z, and a ray toward a
// frustum corner travels 1/cos(angle) further than that before it crosses the
// plane.
// ---------------------------------------------------------------------------
struct CameraRay
{
  vec3  origin;
  vec3  direction;
  float tMin;
  float tMax;
};

CameraRay makeCameraRay(vec2 ndc)
{
  const vec4 nearH    = mulMV(FRAME_INFO.projInv, vec4(ndc, 0.0f, 1.0f));
  const vec4 farH     = mulMV(FRAME_INFO.projInv, vec4(ndc, 1.0f, 1.0f));
  const vec3 nearView = nearH.xyz / nearH.w;
  const vec3 farView  = farH.xyz / farH.w;

  CameraRay ray;
  ray.direction = normalize(mulMV(FRAME_INFO.viewInv, vec4(farView - nearView, 0.0f)).xyz);
  ray.origin    = FRAME_INFO.viewPos;
  // Lengths in view space: world-space positions round away a tiny near/far
  // gap, and a trace needs tMin <= tMax.
  ray.tMin = length(nearView);
  ray.tMax = max(length(farView), ray.tMin);
  return ray;
}


// ---------------------------------------------------------------------------
// Heap sampler pairs.  Each macro expands to `texSlot, samSlot` and is consumed
// by the HEAP_PAIR_* accessors of misc_utils.h at the point of use, e.g.
// `HEAP_PAIR_TEX_SAMPLE_2D(TERRAIN_HEIGHT_MAP, uv)` or
// `HEAP_PAIR_TEX_SIZE_2D(TERRAIN_HEIGHT_MAP, 0)`.  A pair cannot be passed to
// the two-slot HEAP_TEX_* macros directly (the preprocessor counts arguments
// before expanding them); helpers take `(uint texSlot, uint samSlot)` instead
// of a sampler.
// ---------------------------------------------------------------------------
#define TERRAIN_HEIGHT_MAP RTB.terrainHeightMapTexSlot, RTB.terrainHeightMapSamplerSlot

// Integer material map: HEAP_PAIR_UTEX_FETCH_2D / HEAP_PAIR_UTEX_SIZE_2D.
#define TERRAIN_MATERIAL_MAP RTB.terrainMaterialMapTexSlot, RTB.terrainMaterialMapSamplerSlot

#define TERRAIN_NORMAL_MAP RTB.terrainNormalMapTexSlot, RTB.terrainNormalMapSamplerSlot

#define WATER_SURFACE_HEIGHT_MAP RTB.waterSurfaceTexSlot, RTB.waterSurfaceSamplerSlot

#define TERRAIN_ALBEDO_MAP RTB.terrainAlbedoMapTexSlot, RTB.terrainAlbedoMapSamplerSlot

// 3D noise volume (pbr_mat_eval.h through MAT_EVAL_NOISE_TEXTURE_3D). The
// clouds read it and its pre-summed octave pairs through slots resolved once
// per march (cloud_density.h: cloudLoadNoiseSlots).
#define NOISE_TEXTURE_3D RTB.noiseTexture3DTexSlot, RTB.noiseTexture3DSamplerSlot

// Lat-long sky environment map.  Use `HEAP_PAIR_TEX_SAMPLE_2D(SKY_ENV_MAP, uv)`
// directly, or rtSampleSkyEnv() below when a direction is at hand.
#define SKY_ENV_MAP RTB.skyEnvMapTexSlot, RTB.skyEnvMapSamplerSlot


// ---------------------------------------------------------------------------
// Storage image slots of the RT G-buffer outputs.  The UAV format comes from
// the descriptor (OUTPUT_IMAGE_RGBA32F selects the DLSS-off accumulation
// images on the host), so one slot alias serves both formats.  Write with
// `HEAP_IMG_STORE_RW(HEAP_RT_GBUFFER_RW, RT_IMAGE, coord, value)`; the R32F
// depth target goes through heapImageStore2D_r.
// ---------------------------------------------------------------------------
// Array-selector argument of the HEAP_IMG_*_RW macros; the UAV format comes
// from the descriptor, so the macros ignore it.
#define HEAP_RT_GBUFFER_RW heapStorageImages2D_rgba16f

#define RT_IMAGE RTB.outImageSlot
#define RT_IMAGE_AO RTB.aoImageSlot
#define RT_IMAGE_DEPTH RTB.depthImageSlot
#define RT_IMAGE_DIFFUSE_ALBEDO RTB.diffuseAlbedoSlot
#define RT_IMAGE_SPECULAR_ALBEDO RTB.specularAlbedoSlot
#define RT_IMAGE_NORMAL_ROUGHNESS RTB.normalRoughnessSlot
#define RT_IMAGE_MOTION_VECTOR RTB.motionVectorSlot
#define RT_IMAGE_SPECULAR_MOTION_VECTOR RTB.specularMotionVectorSlot


// ---------------------------------------------------------------------------
// Bindless material textures.  pbr_mat_eval.h reaches textures through
// MAT_EVAL_TEXTURE(idx), defined here to resolve the (imageSlot, samplerSlot)
// pair of that texture index from the bindless slot buffer.
//
// Defense around the bindless texture lookup:
//
//   1. Index clamp via MAT_EVAL_SAFE_IDX: a caller that skips the
//      isTexturePresent(tinfo) guard would otherwise issue a stray load off
//      pc.bindlessTextureSlots[] and trap the SM.  idx is coerced to
//      [0, bindlessTextureCount-1] via uint min(); slot 0 is always populated.
//      This also tolerates the -1 of defaultGltfTextureInfo, which
//      signed-to-unsigned coercion would otherwise turn into a huge index.
//
//   2. Base-address NULL guard inside _matEvalTextureSlot: until the host has
//      allocated m_rtBindlessTextureSlotsBuffer, pc.bindlessTextureSlots is 0 and an
//      unguarded load would trap.  The dereference sits inside an if() so the
//      compiler emits a real control-flow branch (not a speculative
//      load+select) and falls back to heap slot 0, nvdx12's reserved null
//      raw-buffer UAV: the fallback keeps the load safe, not the sample.
// ---------------------------------------------------------------------------
#define MAT_EVAL_SAFE_IDX(_i) min(uint(_i), max(pc.bindlessTextureCount, 1u) - 1u)

static const uint RT_INVALID_HEAP_SLOT = 0xffffffffu;

uvec2 _matEvalLoadSlotPair(uint idx)
{
  return SHIO_LOAD(RtBindlessTextureSlotsBuf, pc.bindlessTextureSlots, idx);
}

bool _matEvalTexturePresent(int textureIndex)
{
  if(textureIndex < 0 || pc.bindlessTextureSlots == uint64_t(0) || pc.bindlessTextureCount == 0u)
  {
    return false;
  }

  const uint idx = uint(textureIndex);
  if(idx >= pc.bindlessTextureCount)
  {
    return false;
  }

  const uvec2 slot = _matEvalLoadSlotPair(idx);
  return slot.x != RT_INVALID_HEAP_SLOT && slot.y != RT_INVALID_HEAP_SLOT;
}

// (imageSlot, samplerSlot), or (0, 0) for a missing table or an invalid entry.
uvec2 _matEvalTextureSlot(uint idx)
{
  if(pc.bindlessTextureSlots == uint64_t(0) || pc.bindlessTextureCount == 0u)
  {
    return uvec2(0u, 0u);
  }

  const uvec2 candidate = _matEvalLoadSlotPair(MAT_EVAL_SAFE_IDX(idx));
  if(candidate.x == RT_INVALID_HEAP_SLOT || candidate.y == RT_INVALID_HEAP_SLOT)
  {
    return uvec2(0u, 0u);
  }

  return candidate;
}

#define MAT_EVAL_TEXTURE_PRESENT(_tinfo) _matEvalTexturePresent((_tinfo).index)

uint _matEvalImageSlot(uint idx)
{
  return _matEvalTextureSlot(idx).x;
}

uint _matEvalSamplerSlot(uint idx)
{
  return _matEvalTextureSlot(idx).y;
}

// (imageSlot, samplerSlot) pair of bindless texture `idx`, for the HEAP_PAIR_*
// accessors: `HEAP_PAIR_TEX_SAMPLE_LOD_2D(MAT_EVAL_TEXTURE(idx), uv, lod)`.
#define MAT_EVAL_TEXTURE(idx) _matEvalImageSlot(uint(idx)), _matEvalSamplerSlot(uint(idx))
// Same pair from a slot pair resolved once with _matEvalTextureSlot, for
// callers that fetch one texture several times.
#define MAT_EVAL_TEXTURE_FROM_SLOTS(_slots) (_slots).x, (_slots).y
#define MAT_EVAL_NOISE_TEXTURE_3D NOISE_TEXTURE_3D
#define STOCHASTIC_HASH_USE_NOISE_TEXTURE 0
#include "nvpro/pbr_mat_struct.h"
#include "nvpro/dh_scn_desc.h"
#include "nvpro/pbr_mat_eval.h"
#include "nvpro/bsdf_structs.h"
#include "nvpro/bsdf_functions.h"

// ---------------------------------------------------------------------------
// Sky sampling from a direction.
//
// The map is baked without the sun disc and glow (sky_envmap.comp.hlsl), so
// filtering cannot smear the disc past the cone the sun sampler covers. The
// glow radius around the sun is evaluated analytically instead.
// ---------------------------------------------------------------------------
vec3 rtSampleSkyEnv(vec3 direction)
{
  if(dot(direction, SKY_INFO.sunDirection) > skyEnvGlowCosine(SKY_INFO.sunDiskScale))
    return evalPhysicalSky(SKY_INFO, direction);
  vec2 uv = directionToLatLong(direction);
  return HEAP_PAIR_TEX_SAMPLE_2D(SKY_ENV_MAP, uv).rgb;
}

#include "renderer/raytrace_cull_mask.h"

// Evaluates the whole lobe mixture for a fixed direction pair and returns its
// sampling density in `pdf`. bsdfEvaluate() instead picks one lobe with the
// mixture weights as probabilities: unbiased, but every NEE sample carries the
// variance of that pick, and on the metallic leaf model it alternates between
// the glossy and the diffuse lobe, so foliage grains even under a fixed light.
// The lobes come back multiplied by N.L (the MDL/nvpro "bsdf = BRDF*cos"
// convention), so NEE consumers must not multiply by N.L again.
vec3 evaluateBsdf(vec3 V, vec3 L, PbrMaterial mat, out float pdf)
{
#ifndef USE_SIMPLE_GLTF_MATERIAL
#error "evaluateBsdf sums the lobes of the simple glTF material model"
#endif
  vec3        tint   = mat.baseColor;
  LobeWeights weight = computeLobeWeights(mat, dot(V, mat.N), tint);

  BsdfEvaluateData lobe;
  lobe.k1 = V;
  lobe.k2 = L;
  lobe.xi = vec3(0.0f, 0.0f, 0.0f);

  vec3 bsdf = vec3(0.0f, 0.0f, 0.0f);
  pdf       = 0.0f;
  if(weight.w[LOBE_DIFFUSE_REFLECTION] > 0.0f)
  {
    lobe.bsdf_diffuse = vec3(0.0f, 0.0f, 0.0f);
    lobe.pdf          = 0.0f;
    brdf_diffuse_eval(lobe, mat, tint);
    bsdf += weight.w[LOBE_DIFFUSE_REFLECTION] * lobe.bsdf_diffuse;
    pdf += weight.w[LOBE_DIFFUSE_REFLECTION] * lobe.pdf;
  }
  // The two GGX lobes share the normal and roughness, so they share a density;
  // the dielectric one reflects white, the metal one the base color.
  float glossyWeight = weight.w[LOBE_SPECULAR_REFLECTION] + weight.w[LOBE_METAL_REFLECTION];
  if(glossyWeight > 0.0f)
  {
    lobe.bsdf_glossy = vec3(0.0f, 0.0f, 0.0f);
    lobe.pdf         = 0.0f;
    brdf_ggx_smith_eval(lobe, mat, LOBE_SPECULAR_REFLECTION, vec3(1.0f, 1.0f, 1.0f));
    bsdf += (weight.w[LOBE_SPECULAR_REFLECTION] + weight.w[LOBE_METAL_REFLECTION] * mat.baseColor) * lobe.bsdf_glossy;
    pdf += glossyWeight * lobe.pdf;
  }
  return bsdf * float(mat.occlusion);
}

#endif  // !__cplusplus

#endif  // RAYTRACE_COMMON_H
