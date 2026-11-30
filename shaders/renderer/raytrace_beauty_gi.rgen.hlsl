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

// RT pass:    beauty / global illumination (RayTracingPipeline::eBeautyGlobalIllumination
//             in src/renderer/ray_tracing_pipeline.cpp). The main path-traced
//             output of the renderer.
// Payload:    HitPayload (HitState only — FOREST_AUX_SHADER is NOT defined,
//             so color/primary/primaryHitId are absent — see payload.h).
// SBT routing: this shader is StageIndices::eRaygen of the eBeautyGlobalIllumination SBT.
//             Hit-group selection on the TLAS instance:
//               0 = generic geometry (forest, scattered, aircraft)
//                                     -> raytrace_beauty_gi.rchit.hlsl
//               1 = terrain           -> raytrace_beauty_gi_terrain.rchit.hlsl
//               2 = light spheres     -> raytrace_beauty_gi_lights.rchit.hlsl
//             Misses (sky / clouds)
//               -> raytrace_beauty_gi.rmiss.hlsl (missIndex = 0).
//
// Companion rgens:
//   - raytrace_minimal.rgen.hlsl : barycentrics-only fast path.
//   - raytrace_aux.rgen.hlsl     : debug visualization (IDs, partition occupancy,
//                                  wireframe, LODs, animated instances).
// All three share the same TLAS but use independent SBT/pipeline objects.
//
// This rgen also writes the DLSS-RR guide G-buffers (depth, diffuse,
// specular, normal/roughness, motion vectors) through the RtBindings image
// slots; dlss_guide_cleanup.comp.hlsl filters them downstream.
#include "renderer/raytrace_common.h"
#include "renderer/sky_env_map.h"

// Trace sites copy the payload through a local: HitObject::TraceRay / Invoke
// reject a static payload.
static HitPayload payload;

// Primary-ray state shared between tracePath() (cloud occlusion at its end) and
// RayGen(), which encodes the endpoint. Set by tracePath() before returning.
static float g_primaryHitDistance = 0.0;
// Visible atmosphere endpoint, independent of geometric depth.
static float g_primaryAtmosphereDistance = 0.0;
// Primary cloud transmittance, stored in specular-albedo alpha.
static float g_primaryCloudTransmittance = 1.0;
// Half precision on purpose. This value is set at the primary hit and only
// consumed after the sample loop, so it stays live across every trace call of
// the path. The main DispatchRays is L2-throughput bound and live state kept
// around HitObject::Invoke costs long-scoreboard stalls, so 6 bytes
// instead of 12 matter. The target image is R16G16B16A16_FLOAT, so nothing
// is lost.
static f16vec3 g_primarySpecularAlbedo = f16vec3(0.0, 0.0, 0.0);
// Where the pixel's reflection was last frame, in pixels, for DLSS-RR.  On
// water it follows the swell's turn and the camera, so the reflection's
// history travels with the surface instead of fading between what the
// surface showed.  Elsewhere it is the surface's own motion.
static vec2 g_specularMotionVector = vec2(0.0, 0.0);
// 0 = miss, 1 = opaque / emissive, material opacity otherwise.
// Used by the compositing pass for transparent backgrounds.
static float g_primaryHitAlpha = 1.0;
// True when the primary hit's PTLAS partition was updated this frame; drives
// the MODE_UPDATED_PARTITIONS visualization in RayGen().
static bool g_primaryPartitionUpdated = true;

// Per-path cache of the fast cloud sun-shadow attenuation (< 0 = not yet
// computed; reset in tracePath). The cloud shadow field varies over hundreds
// of meters while bounce positions along one path stay within a few, so one
// evaluation per path is indistinguishable from one per bounce.
static float g_pathCloudSunAttenuation = -1.0f;

// Fraction of the NEE sky shadow rays traced at the most recent shaded hit
// that reached the environment (< 0 = none traced, estimate unavailable).
// Written by computeDirectLighting, read by the Russian-roulette control
// variate a few lines later in the same loop iteration. These rays are already
// paid for, so reusing their outcome as a local openness measurement costs
// nothing; see the escape-factor comment in the roulette block for why a
// measurement beats the analytic ramp, and what it costs in noise.
static float g_lastSkyVisibility = -1.0f;

// Outgoing radiance of the most recently shaded hit (NEE result, clamped).
// The roulette control variate uses it as a stand-in for the radiance of
// whatever geometry the bounce ray would have struck: neighboring surfaces
// in a forest are lit much like this one, and unlike the sky term it does not
// vanish at night. Reset in tracePath.
static vec3 g_lastSurfaceRadiance = vec3(0.0f, 0.0f, 0.0f);

// Current sub-pixel sample, set by RayGen(). Random dimensions are derived
// from (pixel, frame sample, bounce, event) instead of being consumed from
// one branch-dependent RNG chain. This keeps BSDF, light-technique, sky,
// and roulette samples stable when an earlier branch changes.
static uint32_t g_pathSampleIndex = 0u;

static const uint32_t SAMPLE_DIM_DIRECT_TECHNIQUE_BASE = 0u;
static const uint32_t SAMPLE_DIM_SKY_DIRECTION_BASE    = 32u;
static const uint32_t SAMPLE_DIM_BSDF_DIRECTION_BASE   = 1024u;
static const uint32_t SAMPLE_DIM_RUSSIAN_ROULETTE      = 1027u;

static const uint32_t SAMPLE_STREAM_LOCAL_LIGHT = 96u;

// Deals the 64 strata of an 8x8 tile to its pixels with a keyed bijection: a
// four-round Feistel network over the two 3-bit pixel coordinates. Every tile
// holds each stratum exactly once, and the arrangement is white inside the
// tile and independent between tiles, so no tile pattern repeats across the
// screen to read as blocks at 1 spp.
uint32_t tileStratum(uvec2 pixel, uint32_t key)
{
  uint32_t l = pixel.x & 7u;
  uint32_t r = pixel.y & 7u;
  for(uint32_t i = 0u; i < 4u; ++i)
  {
    uint32_t f = (((key & 0xFFu) << 3u) | r) * 0x9E3779B9u;
    f ^= f >> 16u;
    f *= 0x85EBCA6Bu;
    uint32_t next = l ^ (f >> 29u);
    l             = r;
    r             = next;
    key >>= 8u;
  }
  return (l << 3u) | r;
}

// Environment dimensions use screen-space stratified Cranley-Patterson
// rotations: each 8x8 tile gets all 64 strata, dealt by tileStratum with a
// per-tile, per-frame key. Other path decisions keep independent per-pixel
// rotations so the stratification cannot alter BSDF or Russian-roulette
// sampling behavior.
float samplePathDimension(uint32_t bounce, uint32_t dimension)
{
  uint32_t spp         = max(pc.spp, 1u);
  uint32_t sampleIndex = pc.frameIndex * spp + g_pathSampleIndex;
  uint32_t dimensionId = bounce * 257u + dimension;

  const float uintToUnit = 1.0f / 4294967296.0f;
  uint32_t    scramble   = xxhash32(uvec3(DispatchRaysIndex().xy, dimensionId));
  float       rotation   = float(scramble) * uintToUnit;
  float       spatial    = 0.0f;
  if((pc.lightingFlags & LIGHTING_FLAG_STRATIFIED_ENVIRONMENT) != 0u && dimension >= SAMPLE_DIM_SKY_DIRECTION_BASE
     && dimension < SAMPLE_DIM_BSDF_DIRECTION_BASE)
  {
    // The tile rotation has to advance with the sample index.  Keyed on the tile
    // and dimension alone it would be CONSTANT over time: every pixel in an 8x8
    // tile shares this rotation, and the only temporal motion -- the stride
    // sequence below -- is added equally to all of them, so the tile would
    // move as a rigid block and neighboring tiles never decorrelate.  On
    // high-frequency contact shadowing (leaf on leaf) that reads as fixed 8x8
    // blocks crawling instead of averaging away.  sampleQuadSharedEnvironmentDimension
    // folds its temporal stream into the equivalent hash the same way.
    uint32_t tileTemporal = xxhash32(uvec3(dimensionId, sampleIndex, 0x68bc21ebu));
    uint32_t tileHash     = xxhash32(uvec3(DispatchRaysIndex().xy >> 3u, tileTemporal));
    uint32_t layoutKey    = xxhash32(uvec3(tileHash, dimensionId, 0x7f4a7c15u));
    rotation              = float(tileHash) * uintToUnit;
    spatial               = (float(tileStratum(DispatchRaysIndex().xy, layoutKey)) + 0.5f) * (1.0f / 64.0f);
  }
  // Fixed-point golden-ratio sequences: the integer multiply wraps modulo
  // 2^32, so the fractional part is exact for any sample index. A float
  // product loses its fraction past ~2^17 frames and the samples collapse.
  uint32_t lane   = dimensionId & 3u;
  uint32_t stride = lane == 0u ? 0x9E3779B9u :  // 0.6180339887
                    lane == 1u ? 0xC13FA9A9u :  // 0.7548776662
                    lane == 2u ? 0x91E10DA5u :  // 0.5698402910
                                 0x6A09E667u;   // 0.4142135624
  float temporal = float(sampleIndex * stride + (stride >> 1u)) * uintToUnit;
  return fract(rotation + spatial + temporal);
}

// A distinct stateless stream shared by a 2x2 pixel quad. It intentionally
// does not reuse the top-left pixel's regular sample: the shared coarse bin
// and each pixel's within-bin jitter must remain independent for the marginal
// proposal to stay exactly uniform.
float sampleQuadSharedEnvironmentDimension(uint32_t bounce, uint32_t dimension)
{
  uint32_t spp            = max(pc.spp, 1u);
  uint32_t sampleIndex    = pc.frameIndex * spp + g_pathSampleIndex;
  uint32_t dimensionId    = bounce * 257u + dimension;
  uint32_t streamId       = xxhash32(uvec3(dimensionId, 0x51ed270bu, 0x9e3779b9u));
  uint32_t temporalStream = xxhash32(uvec3(streamId, sampleIndex, 0x68bc21ebu));
  uvec2    quad           = DispatchRaysIndex().xy >> 1u;

  const float uintToUnit = 1.0f / 4294967296.0f;
  uint32_t    scramble   = xxhash32(uvec3(quad, temporalStream));
  float       rotation   = float(scramble) * uintToUnit;
  float       spatial    = 0.0f;
  if((pc.lightingFlags & LIGHTING_FLAG_STRATIFIED_ENVIRONMENT) != 0u)
  {
    uint32_t tileHash  = xxhash32(uvec3(quad >> 3u, temporalStream));
    uint32_t layoutKey = xxhash32(uvec3(tileHash, streamId, 0x7f4a7c15u));
    rotation           = float(tileHash) * uintToUnit;
    spatial            = (float(tileStratum(quad, layoutKey)) + 0.5f) * (1.0f / 64.0f);
  }
  return fract(rotation + spatial);
}

bool tiledEnvironmentAnchor()
{
  // An 8x4 tile contains 32 pixels, matching the common RT subgroup width.
  // DXR does not guarantee a lane-to-pixel mapping, but this coarse pattern
  // is substantially more coherent than alternating every adjacent pixel.
  uvec2 tile = uvec2(DispatchRaysIndex().x >> 3u, DispatchRaysIndex().y >> 2u);
  return ((tile.x + tile.y + pc.frameIndex) & 1u) == 0u;
}

// Shared material/light helpers still take a mutable PCG state. Give every
// invocation its own named stream so variable work in one helper cannot
// shift later sampling events.
uint32_t makePathEventSeed(uint32_t bounce, uint32_t stream, uint32_t invocation)
{
  uint32_t spp         = max(pc.spp, 1u);
  uint32_t sampleIndex = pc.frameIndex * spp + g_pathSampleIndex;
  uint32_t streamId    = bounce * 257u + stream + invocation * 65537u;
  uint32_t pixelHash   = xxhash32(uvec3(DispatchRaysIndex().xy, streamId));
  return xxhash32(uvec3(pixelHash, sampleIndex, streamId));
}

float baseSkyProposalPdf(vec3 direction, vec3 surfaceNormal)
{
  float sunProbability = physicalSkySunProbability(SKY_INFO, surfaceNormal);
  float pdf            = dot(direction, surfaceNormal) > 0.0f ? (1.0f - sunProbability) / (2.0f * M_PIf) : 0.0f;

  float sunAngularRadius    = 1.5f * 0.00465f * SKY_INFO.sunDiskScale;
  float sunSampleSolidAngle = sunAngularRadius < 0.001f ? M_PIf * sunAngularRadius * sunAngularRadius :
                                                          2.0f * M_PIf * (1.0f - cos(sunAngularRadius));
  bool  insideSun           = dot(direction, normalize(SKY_INFO.sunDirection)) >= cos(sunAngularRadius);
  if(insideSun && sunProbability > 0.0f)
    pdf += sunProbability / max(sunSampleSolidAngle, 1e-12f);
  return pdf;
}

// The float block behind RTB.skyImportanceTreeAddress (sky_env_importance.comp.hlsl).
float skyImportanceValue(uint index)
{
  return addrLoad<float>(RTB.skyImportanceTreeAddress, index);
}

static const float kSkyImportanceMix = 0.25f;

// Per-bake sky radiance probe (SKY_PROBE_* in sky_env_map.h).
vec3 skyProbe(uint32_t probe)
{
  uint32_t base = SKY_PROBE_OFFSET + probe;
  return vec3(skyImportanceValue(base), skyImportanceValue(base + 1u), skyImportanceValue(base + 2u));
}

bool useUpperSkyImportanceDomain(vec3 surfaceNormal)
{
  return dot(normalize(surfaceNormal), vec3(0.0f, 1.0f, 0.0f)) > 0.9999f;
}

float skyImportanceTotal(vec3 surfaceNormal)
{
  if(RTB.skyImportanceTreeAddress == 0)
    return 0.0f;
  return useUpperSkyImportanceDomain(surfaceNormal) ? skyImportanceValue(2) : skyImportanceValue(0);
}

float skyImportancePdf(vec3 direction, vec3 surfaceNormal)
{
  if(RTB.skyImportanceTreeAddress == 0)
    return 0.0f;
  bool upperOnly = useUpperSkyImportanceDomain(surfaceNormal);
  if(upperOnly && direction.y <= 0.0f)
    return 0.0f;
  // Leaves are ordered by increasing equal-area y band, so the root's right
  // child contains exactly the upper hemisphere.
  float total = upperOnly ? skyImportanceValue(2) : skyImportanceValue(0);
  if(!(total > 1e-8f))
    return 0.0f;
  float       leafWeight     = skyImportanceValue(SKY_IMPORTANCE_LEAF_COUNT - 1u + skyImportanceCellIndex(direction));
  const float cellSolidAngle = (4.0f * M_PIf) / float(SKY_IMPORTANCE_LEAF_COUNT);
  return max(leafWeight, 0.0f) / (total * cellSolidAngle);
}

uint sampleSkyImportanceAlias(bool upperOnly, float u)
{
  const uint           hemisphereCells = uint(SKY_IMPORTANCE_HEMISPHERE_CELL_COUNT);

  uint  firstCell = upperOnly ? hemisphereCells : 0u;
  float aliasXi   = clamp(u, 0.0f, 0.99999994f);
  if(!upperOnly)
  {
    float lowerTotal = max(skyImportanceValue(1), 0.0f);
    float upperTotal = max(skyImportanceValue(2), 0.0f);
    float total      = lowerTotal + upperTotal;
    float lowerShare = total > 0.0f ? clamp(lowerTotal / total, 0.0f, 1.0f) : 0.5f;

    if(aliasXi < lowerShare && lowerShare > 0.0f)
    {
      aliasXi /= lowerShare;
    }
    else
    {
      firstCell = hemisphereCells;
      aliasXi   = (aliasXi - lowerShare) / max(1.0f - lowerShare, 1e-8f);
    }
  }

  float      scaled        = min(aliasXi, 0.99999994f) * float(hemisphereCells);
  uint       column        = min(uint(scaled), hemisphereCells - 1u);
  float      coin          = fract(scaled);
  uint       cell          = firstCell + column;
  const uint thresholdBase = uint(SKY_IMPORTANCE_ALIAS_THRESHOLD_OFFSET);
  const uint aliasBase     = uint(SKY_IMPORTANCE_ALIAS_INDEX_OFFSET);
  float      threshold     = clamp(skyImportanceValue(thresholdBase + cell), 0.0f, 1.0f);
  uint       aliasCell     = min(uint(max(skyImportanceValue(aliasBase + cell), 0.0f)), uint(SKY_IMPORTANCE_LEAF_COUNT - 1));
  return coin < threshold ? cell : aliasCell;
}

// Variant taking a precomputed baseSkyProposalPdf so callers that already
// need the base pdf (e.g. for the support test in the NEE loop) don't pay
// for physicalSkySunProbability twice.
float radianceEnvironmentProposalPdfFromBase(vec3 surfaceNormal, vec3 direction, float basePdf)
{
  if(!(skyImportanceTotal(surfaceNormal) > 1e-8f))
    return basePdf;
  float importancePdf = skyImportancePdf(direction, surfaceNormal);
  return (1.0f - kSkyImportanceMix) * basePdf + kSkyImportanceMix * importancePdf;
}

float radianceEnvironmentProposalPdf(vec3 surfaceNormal, vec3 direction)
{
  return radianceEnvironmentProposalPdfFromBase(surfaceNormal, direction, baseSkyProposalPdf(direction, surfaceNormal));
}

SkySamplingResult sampleEnvironmentProposal(vec3 surfaceNormal, uint32_t depth, uint32_t sampleIndex, out float baseProposalPdf)
{
  uint32_t dim          = SAMPLE_DIM_SKY_DIRECTION_BASE + sampleIndex * 4u;
  bool     groupPrimary = depth == 0u && (pc.lightingFlags & LIGHTING_FLAG_GROUP_ENVIRONMENT_2X2) != 0u;
  float mixtureXi = groupPrimary ? sampleQuadSharedEnvironmentDimension(depth, dim + 0u) : samplePathDimension(depth, dim + 0u);
  // These remain local even when grouping is enabled: they independently
  // jitter each pixel inside either the shared importance cell or coarse bin.
  vec2 withinXi = vec2(samplePathDimension(depth, dim + 2u), samplePathDimension(depth, dim + 3u));

  SkySamplingResult result;
  bool              upperOnly       = useUpperSkyImportanceDomain(surfaceNormal);
  float             importanceTotal = skyImportanceTotal(surfaceNormal);
  if(importanceTotal > 1e-8f && mixtureXi < kSkyImportanceMix)
  {
    // The cell-selection dimension is only needed on this 25% branch. Keeping
    // it lazy avoids one hash for the more common physical-sky proposal.
    float cellXi = groupPrimary ? sampleQuadSharedEnvironmentDimension(depth, dim + 1u) : samplePathDimension(depth, dim + 1u);
    uint cell;
    if((pc.lightingFlags & LIGHTING_FLAG_SKY_ALIAS_SAMPLING) != 0u)
    {
      cell = sampleSkyImportanceAlias(upperOnly, cellXi);
    }
    else
    {
      float                target = cellXi * importanceTotal;
      uint                 node   = upperOnly ? 2u : 0u;
      uint                 levels = upperOnly ? 10u : 11u;
      for(uint level = 0u; level < levels; ++level)
      {
        uint  left       = node * 2u + 1u;
        float leftWeight = skyImportanceValue(left);
        if(target < leftWeight)
          node = left;
        else
        {
          target -= leftWeight;
          node = left + 1u;
        }
      }
      cell = node - (SKY_IMPORTANCE_LEAF_COUNT - 1u);
    }
    result.direction = skyImportanceCellDirection(cell, withinXi);
  }
  else
  {
    vec2 skyXi = withinXi;
    if(groupPrimary)
    {
      // The shared 4x8 stratum picks a coarse physical-sky bin; the local xi
      // jitters inside it. This transformation keeps skyXi uniform in [0,1)^2.
      const vec2 strata = vec2(4.0f, 8.0f);
      vec2       coarseXi =
          vec2(sampleQuadSharedEnvironmentDimension(depth, dim + 2u), sampleQuadSharedEnvironmentDimension(depth, dim + 3u));
      skyXi = (floor(coarseXi * strata) + withinXi) / strata;
    }
    result = samplePhysicalSky(SKY_INFO, skyXi, surfaceNormal);
  }
  result.direction = normalize(result.direction);
  baseProposalPdf  = baseSkyProposalPdf(result.direction, surfaceNormal);
  result.pdf       = radianceEnvironmentProposalPdfFromBase(surfaceNormal, result.direction, baseProposalPdf);
  result.radiance  = rtSampleSkyEnv(result.direction);
  return result;
}

static const float kMinClipWForMv = 1e-6f;

bool safeClipToNdc(vec4 clipPos, out vec2 ndc)
{
  if(clipPos.w <= kMinClipWForMv || isnan(clipPos.w) || isinf(clipPos.w))
  {
    ndc = vec2(0.0f, 0.0f);
    return false;
  }

  ndc = clipPos.xy / clipPos.w;
  if(any(isnan(ndc)) || any(isinf(ndc)))
  {
    ndc = vec2(0.0f, 0.0f);
    return false;
  }

  return true;
}

// The motion-vector guides are rg16f: clamp to its finite range so a huge
// vector stores as a large value, not as Inf.
vec2 clampMotionVectorToHalf(vec2 motionVector)
{
  return clamp(motionVector, vec2(-65504.0f, -65504.0f), vec2(65504.0f, 65504.0f));
}

#define COHERENCE_BIT_COUNT 3

#include "renderer/raytrace_utils.h"
#include "forest/raytrace_forest_utils.h"
#include "renderer/shadow_terminator.h"
#include "renderer/cloud_density.h"
#include "renderer/haze_guide.h"  // encodeAtmosphereDistance


// Power heuristic f^2 / (f^2 + g^2), written as a ratio so large pdfs cannot
// square to Inf/Inf; an overflowing ratio still yields the correct weight of 0.
float powerHeuristicMIS(float fPdf, float gPdf)
{
  if(!(fPdf > 0.0f))
    return 0.0f;
  float ratio = gPdf / fPdf;
  return 1.0f / (1.0f + ratio * ratio);
}

// NEE samples whose unshadowed contribution falls below this luminance skip
// their shadow ray entirely: the BSDF/MIS evaluation is pure ALU while the
// visibility ray is a full traversal, and a contribution this small is far
// below one display quantization step at any sane exposure.
static const float kMinShadowRayContributionLuminance = 1e-4f;

// Stated in display terms, i.e. post-exposure. pc.exposure is fixed at 1
// (compositing applies exposure), so this is effectively pre-exposure.
float minShadowRayContributionLuminance()
{
  return kMinShadowRayContributionLuminance / max(pc.exposure, 1e-4f);
}

struct ShadowRayDesc
{
  vec3     origin;
  vec3     geometricNormal;
  uint32_t surfaceFlags;
  vec3     direction;
  float    maxDistance;
};

// Shadow visibility query (the single shadow-ray trace site)
bool shadowRayVisible(ShadowRayDesc desc)
{
  const uint32_t rayFlags = gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT;

  // Terrain hits arrive with the closest hit's shadow offset already folded
  // into the origin (HitState::shadowOffset); terrain rays add the bias below.
  vec3 offsetDir = dot(desc.direction, desc.geometricNormal) > 0.0f ? desc.geometricNormal : -desc.geometricNormal;
  vec3 rayOrigin = safeOffsetRay(desc.origin, offsetDir);
  if((desc.surfaceFlags & HIT_FLAG_TERRAIN) != 0u)
  {
    // grazing is 1 - |cos(light, normal)|: the bias is 2 mm with the light along
    // the normal and 0.2 mm once grazing passes 0.2 (about 37 degrees off it).
    float grazing = 1.0f - abs(dot(desc.direction, desc.geometricNormal));
    float bias    = mix(2e-4f, 2e-3f, 1.0f - smoothstep(0.0f, 0.2f, grazing));
    rayOrigin += offsetDir * bias;
  }

  RayDesc ray;
  ray.Origin    = rayOrigin;
  ray.Direction = desc.direction;
  ray.TMin      = 0.0f;
  ray.TMax      = desc.maxDistance;

  // Hit-object TraceRay rather than an inline RayQuery: on the preview Agility SDK
  // runtime a RayQuery (declared with RAYQUERY_FLAG_ALLOW_OPACITY_MICROMAPS)
  // does not report the OMM-linked leaf triangles, so shadow rays would pass
  // through every canopy. No shader runs for this ray; the payload copy is
  // never written.
  HitPayload    unusedPayload = payload;
  dx::HitObject hitObj = dx::HitObject::TraceRay(ADDR_TLAS(RTB.tlasAddress), rayFlags | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER,
                                                 rtCullMaskShadow(), 0, 0, 0, ray, unusedPayload);
  return !hitObj.IsHit();
}

bool shadowRayVisibleSurface(vec3 origin, vec3 geometricNormal, uint32_t surfaceFlags, vec3 direction, float maxDistance)
{
  ShadowRayDesc desc;
  desc.origin          = origin;
  desc.geometricNormal = geometricNormal;
  desc.surfaceFlags    = surfaceFlags;
  desc.direction       = direction;
  desc.maxDistance     = maxDistance;
  return shadowRayVisible(desc);
}

#include "scene/light_sampling.h"

bool isTwoSidedFoliageMaterial(uint32_t materialIndex)
{
#ifdef USE_SIMPLE_GLTF_MATERIAL
  if(materialIndex != ~0u && pc.leafSubsurfaceStrength > 0.0f)
  {
    Scene    scene         = SHIO_FIELD_LOAD(SceneBuffer, pc.scene);
    uint32_t materialFlags = loadSceneMaterialFlagsSafe(scene, materialIndex);
    return (materialFlags & (MATERIAL_FLAG_LEAF | MATERIAL_FLAG_NEEDLE)) != 0u;
  }
#endif
  return false;
}

// Computes direct lighting using next event estimation (NEE).
// Returns combined sky + local light contribution (cloud attenuation and skylight flag applied internally).
vec3 computeDirectLighting(HitState hit, PbrMaterial mat, vec3 rayDirection, vec3 surfacePos, uint32_t depth, bool isPrimaryHit)
{
  const vec3 P  = ((hit.surfaceFlags & HIT_FLAG_TERRAIN) != 0u) ? hit.pos + vec3(hit.shadowOffset) : hit.pos;
  const vec3 V  = -normalize(rayDirection);
  vec3       N  = vec3(hit.geonrm);
  vec3       Ns = vec3(mat.N);
  bool       twoSidedFoliage = isTwoSidedFoliageMaterial(hit.materialIndex);

  // Foliage backlight state: packed into vec4(tint.rgb, strength), with strength==0 meaning disabled
#ifdef USE_SIMPLE_GLTF_MATERIAL
  vec4 foliageBacklightPacked = vec4(1.0f, 1.0f, 1.0f, 0.0f);
  if(hit.materialIndex != ~0u)
  {
    Scene    scene         = SHIO_FIELD_LOAD(SceneBuffer, pc.scene);
    uint32_t materialFlags = loadSceneMaterialFlagsSafe(scene, hit.materialIndex);
    if((materialFlags & (MATERIAL_FLAG_LEAF | MATERIAL_FLAG_NEEDLE)) != 0u)
    {
      float strength  = pc.leafSubsurfaceStrength * ((materialFlags & MATERIAL_FLAG_NEEDLE) != 0u ? 0.58f : 1.0f);
      float thickness = clamp(float(mat.opacity), 0.0, 1.0);
      strength *= mix(1.5, 0.3, thickness * thickness);
      foliageBacklightPacked = vec4(0.85f, 1.35f, 0.45f, strength);
    }
  }
#define FOLIAGE_BACKLIGHT (foliageBacklightPacked.w > 0.0f)
#define FOLIAGE_BACKLIGHT_TINT (foliageBacklightPacked.xyz)
#define FOLIAGE_BACKLIGHT_STRENGTH (foliageBacklightPacked.w)
#endif

  // Primary-only no-shadows debug path: deterministic single sample at the
  // sun center, no shadow ray, no local light sampling, no MIS. Follows the
  // regular MC sky-sampling estimator (bsdf * radiance / pdf) so the output
  // brightness stays in the same range as the normal path -- without the
  // pdf division the HDR sun radiance from the env map (thousands) would
  // saturate the trailing radiance clamp at the bottom of tracePath() and
  // wipe out all angular shading variation.
  if((pc.lightingFlags & LIGHTING_FLAG_PRIMARY_ONLY_NO_SHADOWS) != 0u)
  {
    // OMM relative AO (reference occlusion / imposter occlusion) exists to
    // correct proxy self-shadowing toward the source mesh. This path has no
    // shadow rays, so there is nothing to compensate — leave lighting unscaled.
    mat.occlusion = float16_t(1.0f);

    vec3 skyNormal = twoSidedFoliage                               ? vec3(0.0f, 1.0f, 0.0f) :
                     ((hit.surfaceFlags & HIT_FLAG_TERRAIN) != 0u) ? normalize(Ns) :
                                                                     N;

    SkySamplingResult lightSample;
    lightSample.direction = normalize(SKY_INFO.sunDirection);
    // PDF the regular sky importance sampler would have produced for the
    // sun center.
    lightSample.pdf      = max(samplePhysicalSkyPDF(SKY_INFO, lightSample.direction, true, skyNormal), 1e-8f);
    lightSample.radiance = skyProbe(SKY_PROBE_SUN);

    vec3  L                = lightSample.direction;
    float NdotL_shading    = dot(L, Ns);
    float normalCorrection = 1.0f;
    if((hit.surfaceFlags & HIT_FLAG_TERRAIN) != 0u && NdotL_shading > 0.0f)
    {
      normalCorrection = clamp((max(dot(L, skyNormal), 0.0f) + 1e-4f) / max(NdotL_shading, 1e-4f), 0.0f, 1.0f);
    }

    vec3 result = vec3(0.0f, 0.0f, 0.0f);
    if(NdotL_shading > 0.0f)
    {
      float bsdfPdf;
      vec3  bsdfValue    = evaluateBsdf(V, L, mat, bsdfPdf);
      vec3  contribution = bsdfValue * lightSample.radiance / lightSample.pdf;
      contribution *= normalCorrection;
      result = suppressFireflies(contribution, 15.0f);
    }

    // Ambient term: average sky color over a few coarse upper-hemisphere
    // probes (no shadow rays, no env-map prefilter / mip chain). For a
    // Lambertian BRDF the cos-weighted hemisphere integral of a uniform sky
    // radiance L_avg evaluates to baseColor * L_avg, which is what we add
    // here so surfaces facing away from the sun don't go pitch black.
    result += vec3(mat.baseColor) * skyProbe(SKY_PROBE_AMBIENT);

    return result;
  }

  // Secondary bounces get fewer shadow rays than a primary hit -- indirect
  // light is low-frequency and does not need the same sample count -- but the
  // count scales with the budget so that raising "Shadow ray budget" also
  // reduces the noise of surfaces lit by bounce light.
  uint32_t totalBudget = isPrimaryHit ? pc.shadowRayBudget : max(1u, pc.shadowRayBudget / 2u);
  uint32_t skyRays     = 0;
  uint32_t lightRays   = 0;
  float    skyProb     = 1.0f;
  float    localProb   = 0.0f;

  if((pc.lightingFlags & LIGHTING_FLAG_ENABLE_LIGHTS) == 0u)
  {
    skyRays = totalBudget;
  }
  else
  {
    bool hasAnyLights = (LIGHT_GRID_CONFIG.lightCount > 0 && LIGHT_GRID_CONFIG.lights != 0);

    if(hasAnyLights)
    {
      vec3  upVector     = (SKY_INFO.yIsUp != 0) ? vec3(0.0f, 1.0f, 0.0f) : vec3(0.0f, 0.0f, 1.0f);
      float sunElevation = dot(normalize(SKY_INFO.sunDirection), upVector);
      skyProb   = (pc.useSkylight != 0u) ? mix(0.2f, 0.85f, clamp((sunElevation + 0.1f) / 0.2f, 0.0f, 1.0f)) : 0.0f;
      localProb = 1.0f - skyProb;

      for(uint32_t rayIdx = 0; rayIdx < totalBudget; rayIdx++)
      {
        if(samplePathDimension(depth, SAMPLE_DIM_DIRECT_TECHNIQUE_BASE + rayIdx) < skyProb)
          skyRays++;
        else
          lightRays++;
      }
    }
    else
    {
      skyRays = totalBudget;
    }
  }

  // Concentrate the same expected number of primary environment queries into
  // stronger two-sample anchors for the denoiser. The estimator's existing
  // skyRays/totalBudget factor below supplies the required 2x tile weight.
  // Local-light sampling is deliberately left untouched.
  if(isPrimaryHit && (pc.lightingFlags & LIGHTING_FLAG_CHECKERBOARD_ENVIRONMENT) != 0u)
    skyRays = tiledEnvironmentAnchor() ? skyRays * 2u : 0u;

  // Sky sampling
  vec3 skyLight = vec3(0.0f, 0.0f, 0.0f);
  {
    // The explicit foliage transmission approximation is two-sided, so its
    // environment domain is the world-up sky rather than either side of an
    // arbitrarily oriented leaf card.
    vec3 skyNormal = twoSidedFoliage ? vec3(0.0f, 1.0f, 0.0f) : N;
    if(!twoSidedFoliage && (hit.surfaceFlags & HIT_FLAG_TERRAIN) != 0u)
      skyNormal = normalize(Ns);

    // Active redistribution tiles receive a 2x normalization below. Halving
    // the pre-normalization firefly limit keeps the effective 15-luminance
    // clamp identical to the one-ray baseline instead of admitting 2x peaks.
    float skySampleMaxLuminance = (isPrimaryHit && (pc.lightingFlags & LIGHTING_FLAG_CHECKERBOARD_ENVIRONMENT) != 0u) ? 7.5f : 15.0f;

    // Openness tally for the roulette control variate: how much environment
    // light arrives here. The denominator is every attempted sample: a sample
    // skipped by the `continue`s below (back-facing or too dim) delivers no
    // environment light, like an occluded one, and dim correlates with shadow,
    // so scoring only traced rays would rate the darkest pixels fully open.
    uint32_t skyRaysVisible = 0u;

    for(uint32_t i = 0; i < skyRays; i++)
    {
      float             baseProposalPdf;
      SkySamplingResult lightSample = sampleEnvironmentProposal(skyNormal, depth, i, baseProposalPdf);

      vec3  L                = lightSample.direction;
      float NdotL_shading    = dot(L, Ns);
      bool  inBaseSkySupport = baseProposalPdf > 1e-8f;
      float normalCorrection = 1.0f;
      if((hit.surfaceFlags & HIT_FLAG_TERRAIN) != 0u && NdotL_shading > 0.0f)
      {
        normalCorrection = clamp((max(dot(L, skyNormal), 0.0f) + 1e-4f) / max(NdotL_shading, 1e-4f), 0.0f, 1.0f);
      }

      bool useBacklight = false;
#ifdef USE_SIMPLE_GLTF_MATERIAL
      useBacklight = (inBaseSkySupport && NdotL_shading <= 0.0f && FOLIAGE_BACKLIGHT);
#endif

      bool canContribute = inBaseSkySupport && (NdotL_shading > 0.0f || useBacklight);
      if(!canContribute)
        continue;

      // Evaluate the unshadowed contribution first: it is pure ALU and fully
      // determines whether the (far more expensive) shadow ray can matter.
      // The BSDF seed is stateless per (depth, stream, i), so evaluating it
      // ahead of the visibility test cannot shift any other sampling stream.
      vec3 contribution = vec3(0.0f, 0.0f, 0.0f);
#ifdef USE_SIMPLE_GLTF_MATERIAL
      if(useBacklight)
      {
        float NdotL_back       = max(dot(L, -vec3(mat.N)), 0.0);
        float scatter          = mix(0.25, 1.0, pow(NdotL_back, 1.5));
        vec3  transmittedColor = vec3(mat.baseColor) * FOLIAGE_BACKLIGHT_TINT;
        // Occluded like the light evaluateBsdf returns: a terrain stamp relies on
        // mat.occlusion for the canopy it replaces, and glows when backlit without it.
        vec3 unshadowed = transmittedColor * scatter * lightSample.radiance * FOLIAGE_BACKLIGHT_STRENGTH
                          * float(mat.occlusion) / max(lightSample.pdf, 1e-8f);
        contribution = suppressFireflies(unshadowed / float(skyRays), skySampleMaxLuminance);
      }
      else
#endif
      {
        float bsdfPdf;
        vec3  bsdfValue = evaluateBsdf(V, L, mat, bsdfPdf);

        if(lightSample.pdf > 1e-8f && bsdfPdf > 1e-8f)
        {
          float misWeight  = powerHeuristicMIS(lightSample.pdf, bsdfPdf);
          vec3  unshadowed = bsdfValue * lightSample.radiance * misWeight / lightSample.pdf;
          unshadowed *= normalCorrection;
          contribution = suppressFireflies(unshadowed / float(skyRays), skySampleMaxLuminance);
        }
      }

      // Skip the shadow ray when the sample cannot contribute visibly.
      if(luminance601(contribution) < minShadowRayContributionLuminance())
        continue;

      if(shadowRayVisibleSurface(P, N, hit.surfaceFlags, L, 1e34f))
      {
        skyLight += contribution;
        skyRaysVisible++;
      }
    }

    // -1 only when there were no samples at all to judge from (off-tile under
    // checkerboard redistribution, lights-only frames); that is the one case
    // with genuinely no information, and the roulette block falls back to
    // baked AO for it.
    g_lastSkyVisibility = skyRays > 0u ? float(skyRaysVisible) / float(skyRays) : -1.0f;
  }

  // Apply cloud shadow to sky lighting. Attenuating zero is a no-op, so the
  // 3-tap cloud march is skipped for fully shadowed pixels and for inactive
  // checkerboard tiles; the scalar is cached across the bounces of one path.
  if(pc.cloudCoverDensity >= 0.05f && any(greaterThan(skyLight, vec3(0.0f, 0.0f, 0.0f))))
  {
    if(g_pathCloudSunAttenuation < 0.0f)
      g_pathCloudSunAttenuation = cloudAtmosphericAttenuationFast(surfacePos, normalize(SKY_INFO.sunDirection), 1e30f);
    skyLight *= g_pathCloudSunAttenuation;
  }

  if(pc.useSkylight == 0)
    skyLight = vec3(0.0f, 0.0f, 0.0f);

  // skyLight is an average of skyRays samples. Account for both the
  // per-frame sample count and the probability of choosing the sky proposal.
  // Without this factor the one-ray estimator evaluates p*Lsky or
  // (1-p)*Llocal instead of Lsky+Llocal.
  if(skyRays > 0u && skyProb > 0.0f)
    skyLight *= float(skyRays) / (float(totalBudget) * skyProb);

  // Not occluded: evaluateBsdf() already applies mat.occlusion.

  // Local light sampling: the lightRays picks the technique split assigned to
  // local lights above, each with its own shadow ray.
  vec3 localLight = vec3(0.0f, 0.0f, 0.0f);
  if(lightRays > 0)
  {
    uint32_t localSeed = makePathEventSeed(depth, SAMPLE_STREAM_LOCAL_LIGHT, 0u);
    sampleGridLightsWithBudget(P, N, hit.surfaceFlags, V, mat, localSeed, localLight, lightRays
#ifdef USE_SIMPLE_GLTF_MATERIAL
                               ,
                               FOLIAGE_BACKLIGHT, FOLIAGE_BACKLIGHT_TINT, FOLIAGE_BACKLIGHT_STRENGTH
#endif
    );

    // sampleGridLightsWithBudget returns a SUM over its lightRays picks, unlike
    // the averaged sky path, so only the overall mixture denominator (the
    // expected number of picks, E[lightRays] = totalBudget * localProb) belongs
    // here.
    localLight *= 1.0f / (float(totalBudget) * max(localProb, 1e-6f));
    localLight = suppressFireflies(localLight, 20.0f);
  }

#ifdef USE_SIMPLE_GLTF_MATERIAL
#undef FOLIAGE_BACKLIGHT
#undef FOLIAGE_BACKLIGHT_TINT
#undef FOLIAGE_BACKLIGHT_STRENGTH
#endif

  return skyLight + localLight;
}

void writeMissDlssData(vec3 rayOrigin, vec3 rayDirection, float skyDepth, float motionDepth, vec3 diffuseAlbedo, vec3 specularAlbedo, vec4 normalRoughness)
{
  vec4 skyWorldPos = vec4(rayOrigin + rayDirection * skyDepth, 1.0);
  vec4 skyClipPos  = mulMV(FRAME_INFO.projView, skyWorldPos);

  // The depth guide stays pinned to the far plane (see the miss shader) to keep
  // it stable for DLSS-G, but the motion vector must not be: reprojecting a
  // cloud as though it sat at 100 km throws away all of its translation
  // parallax, so its history trails behind whenever the camera moves. The
  // motion vector therefore gets its own distance here. Clear sky keeps the far
  // plane, where the parallax it drops is genuinely sub-pixel and the
  // reprojection is rotation-only, as it should be.
  vec4 motionWorldPos = vec4(rayOrigin + rayDirection * motionDepth, 1.0);
  vec4 motionClipPos  = mulMV(FRAME_INFO.projView, motionWorldPos);

  vec4 previousSky = mulMV(FRAME_INFO.previousProjView, motionWorldPos);

  vec2 motionVector = vec2(0.0, 0.0);
  vec2 currentNdc   = vec2(0.0, 0.0);
  vec2 previousNdc  = vec2(0.0, 0.0);
  if(safeClipToNdc(motionClipPos, currentNdc) && safeClipToNdc(previousSky, previousNdc))
    motionVector = (previousNdc - currentNdc) * vec2(DispatchRaysDimensions().xy) * 0.5f;

  // No magnitude clamp beyond the fp16 range: forward camera motion produces radial MVs that grow
  // with distance from the principal point and routinely exceed 100px at the
  // screen edges. Capping them feeds DLSS-G a wrong reprojection target and
  // tears the screen periphery on forward motion. NaN/Inf protection only.
  motionVector = select(isinf(motionVector), vec2(0.0, 0.0), motionVector);
  motionVector = select(isnan(motionVector), vec2(0.0, 0.0), motionVector);
  motionVector = clampMotionVectorToHalf(motionVector);

  bool  useLinearDepth = (pc.lightingFlags & LIGHTING_FLAG_DLSS_LINEAR_DEPTH) != 0u;
  float depthGuide     = useLinearDepth ? skyClipPos.w : (skyClipPos.z / max(skyClipPos.w, 1e-6));
  HEAP_IMG_STORE_RW(HEAP_RT_GBUFFER_RW, RT_IMAGE_MOTION_VECTOR, ivec2(DispatchRaysIndex().xy), vec4(motionVector, 0.0, 0.0));
  heapImageStore2D_r(RT_IMAGE_DEPTH, ivec2(DispatchRaysIndex().xy), depthGuide);
  // Diffuse-albedo guide alpha = SKY MASK: 0 here, 1 on every primary hit (the
  // depth-0 guide writes in tracePath). RR consumes this guide as RGB only and fog_apply
  // copies the rgb10_a2 alpha through verbatim when it fogs the guides, so the
  // alpha is free to carry one bit.
  // hazeCoverageRamp (fog_apply and compositing's sampleFogRayDistance) reads it
  // to tell "clear sky / thin cloud, fade the haze out" from "terrain with no
  // cloud in front of it, keep the aerial perspective". Both cases read
  // `1 - specularAlbedo.a == 0` and they need opposite treatment.
  HEAP_IMG_STORE_RW(HEAP_RT_GBUFFER_RW, RT_IMAGE_DIFFUSE_ALBEDO, ivec2(DispatchRaysIndex().xy), vec4(diffuseAlbedo, 0.0));
  g_primarySpecularAlbedo = f16vec3(specularAlbedo);
  HEAP_IMG_STORE_RW(HEAP_RT_GBUFFER_RW, RT_IMAGE_NORMAL_ROUGHNESS, ivec2(DispatchRaysIndex().xy), normalRoughness);
  // RayGen() stores the specular motion vector once the path is done.
  g_specularMotionVector = motionVector;
}

vec3 tracePrimaryRay(vec3  rayOrigin,     // ray origin
                     float tMin,          // ray min range
                     vec3  rayDirection,  // ray direction
                     float tMax)          // ray max range
{
  payload.hitState.instanceId = IS_PRIMARY_RAY_INSTANCE_ID;

  {
    RayDesc ray;
    ray.Origin    = rayOrigin;
    ray.Direction = rayDirection;
    ray.TMin      = tMin;
    ray.TMax      = tMax;

    HitPayload    localPayload = payload;
    dx::HitObject hitObj       = dx::HitObject::TraceRay(ADDR_TLAS(RTB.tlasAddress),  // acceleration structure
                                                         0,                            // rayFlags
                                                         rtCullMaskPrimary(),          // cullMask
                                                         0,                            // sbtRecordOffset
                                                         0,                            // sbtRecordStride
                                                         0,                            // missIndex
                                                         ray,                          // ray
                                                         localPayload                  // payload
    );
    {
      uint32_t coherenceHint = 0;
      // Primary SER runs before direct lighting and would otherwise mix the
      // active and inactive redistribution tiles back into the same lanes.
      if((pc.lightingFlags & LIGHTING_FLAG_CHECKERBOARD_ENVIRONMENT) != 0u)
        coherenceHint = tiledEnvironmentAnchor() ? 1u : 0u;
      dx::MaybeReorderThread(hitObj, coherenceHint, COHERENCE_BIT_COUNT);
    }
    dx::HitObject::Invoke(hitObj, localPayload);
    payload = localPayload;
  }

  if(payload.hitState.instanceId == MISS_INSTANCE_ID)
  {
    g_primaryHitAlpha           = 0.0;
    g_primaryAtmosphereDistance = payload.hitState.texCoord.y;

    // The miss shader pins the sky depth to the camera far plane.
    float skyDepth = payload.hitState.texCoord.x;

    // texCoord.y is the cloud entry distance (only set once the cloud is past
    // 10 m and 1% opacity) and the miss shader returns the cloud's opacity in
    // the otherwise-unused miss hitT. Blend the reprojection anchor between sky
    // and cloud in INVERSE depth: parallax goes as 1/distance, so weighting the
    // reciprocals by opacity makes the resulting motion the opacity-weighted
    // average of the two layers' parallax, which is what a pixel that is part
    // sky and part cloud actually moves at. Switching outright would snap the
    // anchor from 100 km to a couple of km the moment a wisp crossed the gate --
    // the same per-pixel flicker the depth guide is pinned to avoid.
    float cloudOpacity = clamp(payload.hitState.hitT, 0.0, 1.0);
    float motionDepth  = skyDepth;
    if(g_primaryAtmosphereDistance > 0.0 && cloudOpacity > 0.0)
      motionDepth = 1.0 / mix(1.0 / skyDepth, 1.0 / g_primaryAtmosphereDistance, cloudOpacity);

    // Write DLSS data for miss rays inline
    writeMissDlssData(rayOrigin, rayDirection, skyDepth, motionDepth, vec3(1, 1, 1), vec3(0, 0, 0), vec4(0, 1, 0, 1));

    return payload.hitState.pos;
  }
  return vec3(0.f, 0.f, 0.f);
}

// [Ray Tracing Gems, Chapter 32]
vec3 EnvBRDFApprox(vec3 specularColor, float alpha, float NoV)
{
  NoV = abs(NoV);
  vec4 X;
  X.x = 1.f;
  X.y = NoV;
  X.z = NoV * NoV;
  X.w = NoV * X.z;

  vec4 Y;
  Y.x = 1.f;
  Y.y = alpha;
  Y.z = alpha * alpha;
  Y.w = alpha * Y.z;

  mat2 M1 = mat2Cols(vec2(0.99044f, -1.28514f), vec2(1.29678f, -0.755907f));
  mat3 M2 = mat3Cols(vec3(1.f, 2.92338f, 59.4188f), vec3(20.3225f, -27.0302f, 222.592f), vec3(121.563f, 626.13f, 316.627f));

  mat2 M3 = mat2Cols(vec2(0.0365463f, 3.32707), vec2(9.0632f, -9.04756));
  mat3 M4 = mat3Cols(vec3(1.f, 3.59685f, -1.36772f), vec3(9.04401f, -16.3174f, 9.22949f), vec3(5.56589f, 19.7886f, -20.2123f));

  float bias  = dot(mulMV(M1, X.xy), Y.xy) / (dot(mulMV(M2, X.xyw), Y.xyw));
  float scale = dot(mulMV(M3, X.xy), Y.xy) / (dot(mulMV(M4, X.xzw), Y.xyw));

  return (specularColor * max(0.f, scale) + max(0.f, bias));
}

vec3 updatePathWeight(vec3 currentWeight, vec3 bsdfOverPdf)
{
  vec3 newWeight = currentWeight * bsdfOverPdf;

  // Firefly prevention: clamp excessive weights. The threshold is a setting
  // because a low fixed value visibly cuts energy out of bright specular paths
  // (wet leaves, water), which is indistinguishable from GI being too dark.
  float weightLum = dot(newWeight, vec3(0.333f, 0.333f, 0.333f));
  float maxLum    = max(pc.fireflyClampLuminance, 0.01f);
  if(weightLum > maxLum)
  {
    newWeight *= maxLum / weightLum;
  }

  return newWeight;
}

// Sky along the mirror direction for a water bounce that could not be traced:
// an absorbed sample, or one below the surface at the last bounce.  Skipped at
// the primary hit when the mirror direction is blocked.  From the baked map
// only: inside the glow cone rtSampleSkyEnv evaluates the sun disc itself, and
// a lost sample must not paint that across the water.
vec3 waterReflectionFallback(vec3 nrm, vec3 rayDir)
{
  vec3  waterN   = normalize(nrm);
  vec3  reflDir  = reflect(rayDir, waterN);
  vec3  envRefl  = HEAP_PAIR_TEX_SAMPLE_2D(SKY_ENV_MAP, directionToLatLong(reflDir)).rgb;
  float cosTheta = dot(-normalize(rayDir), waterN);
  if(cosTheta <= 0.0)
    return vec3(0.0, 0.0, 0.0);  // the surface faces away: nothing was reflected
  float fresnelW = 0.02 + 0.98 * pow(1.0 - cosTheta, 5.0);
  return envRefl * fresnelW;
}

// Water draws its mirror lobe with a fixed probability rather than its Fresnel
// weight. That weight is a few percent over most of a lake, so drawing by
// weight leaves most pixels without a reflection sample and the denoiser smears
// the few into a haze; this way every pixel carries one. Returns the density the
// direction was drawn from: the caller divides the mixture BSDF by it and keeps
// the mixture pdf for MIS, so the estimate stays unbiased.
static const float WATER_REFLECTION_DRAW_PROBABILITY = 0.9f;

float sampleWaterBounce(inout BsdfSampleData data, PbrMaterial mat)
{
  const float q    = WATER_REFLECTION_DRAW_PROBABILITY;
  vec3        tint = mat.baseColor;
  if(data.xi.z < q)
    brdf_ggx_smith_sample(data, mat, LOBE_SPECULAR_REFLECTION, vec3(1.0f, 1.0f, 1.0f));
  else
    brdf_diffuse_sample(data, mat, tint);
  if(data.event_type == BSDF_EVENT_ABSORB)
    return 0.0f;

  BsdfEvaluateData lobe;
  lobe.k1           = data.k1;
  lobe.k2           = data.k2;
  lobe.xi           = vec3(0.0f, 0.0f, 0.0f);
  lobe.bsdf_diffuse = vec3(0.0f, 0.0f, 0.0f);
  lobe.bsdf_glossy  = vec3(0.0f, 0.0f, 0.0f);
  lobe.pdf          = 0.0f;
  brdf_ggx_smith_eval(lobe, mat, LOBE_SPECULAR_REFLECTION, vec3(1.0f, 1.0f, 1.0f));
  float pdfMirror = lobe.pdf;
  lobe.pdf        = 0.0f;
  brdf_diffuse_eval(lobe, mat, tint);
  return q * pdfMirror + (1.0f - q) * lobe.pdf;
}

// Environment lighting with MIS weighting.
// `bounceDir` is the direction of the BSDF-sampled bounce that just hit the
// sky; it must be the same unit vector that was passed to traceRay, NOT the
// environment color stored in payload.hitState.pos (normalizing that would
// produce a meaningless "direction" for the PDF).
vec3 handleEnvironmentHit(vec3 envRadiance, vec3 bounceDir, vec3 pathWeight, float bsdfPdf, vec3 proposalNormal)
{
  if(pc.useSkylight == 0)
  {
    return vec3(0.0f, 0.0f, 0.0f);
  }

  float lightPdf = radianceEnvironmentProposalPdf(proposalNormal, normalize(bounceDir));

  if(bsdfPdf <= 1e-8f)
    return vec3(0.0f, 0.0f, 0.0f);

  // If the light proposal has no support for this direction, the BSDF is the
  // sole sampling technique and therefore owns the sample with weight one.
  float misWeight    = lightPdf > 1e-8f ? powerHeuristicMIS(bsdfPdf, lightPdf) : 1.0f;
  vec3  contribution = pathWeight * misWeight * envRadiance;
  return suppressFireflies(contribution, 8.0f);
}

// Distance from a surface along a reflected direction to what it hits, tMax for
// the sky.  Traversal only: no closest-hit shader runs and the payload is left
// alone.  A hit-object trace, unlike the Vulkan app's ray query: on the preview
// runtime an inline RayQuery misses the OMM-linked leaf triangles (see the
// shadow rays), and the water would show the sky fallback for every tree.
// The pipeline has no any-hit shaders, so the opaque flag accepts the same hits.
float traceReflectionDistance(vec3 pos, vec3 geoNrm, vec3 dir, float tMax)
{
  RayDesc ray;
  ray.Origin    = safeOffsetRay(pos, geoNrm);
  ray.Direction = dir;
  ray.TMin      = 0.0f;
  ray.TMax      = tMax;

  // No shader is invoked, so this payload copy is never written.
  HitPayload    unusedPayload = payload;
  dx::HitObject hitObj = dx::HitObject::TraceRay(ADDR_TLAS(RTB.tlasAddress), RAY_FLAG_FORCE_OPAQUE, rtCullMaskPrimary(), 0,
                                                 0, 0, ray, unusedPayload);
  return hitObj.IsHit() ? hitObj.GetRayTCurrent() : tMax;
}

// Where a water pixel's reflection was last frame, in pixels.  What the pixel
// shows is the virtual image of the point the mirror ray struck, mirrored
// through the surface.  The vector follows the large wave train alone: the
// image is mirrored through that train's plane now and one frame ago and
// projected with each frame's camera, so the swell and the camera carry the
// reflection's history while the fine ripple is left to RR as texture.
// Falls back to g_specularMotionVector, which still holds the surface's own
// motion when this runs.
vec2 waterReflectionMotion(vec3 viewDir, vec3 mirrorDir, float hitT)
{
  float h        = min(hitT, 1.0e5f);
  vec3  surface  = viewDir * g_primaryHitDistance;
  vec3  struck   = surface + mirrorDir * h;
  vec3  toStruck = struck - surface;
  vec3  posCur   = struck - 2.0f * dot(toStruck, g_waterSwellN) * g_waterSwellN;
  vec3  posPrev  = struck - 2.0f * dot(toStruck, g_waterSwellPrevN) * g_waterSwellPrevN;
  vec4  clip     = matrixMultiplyFma(FRAME_INFO.cameraToClip, vec4(posCur, 1.0));
  vec4  prevClip = matrixMultiplyFma(FRAME_INFO.cameraToPrevClip, vec4(posPrev, 1.0));
  vec2  curNdc;
  vec2  prevNdc;
  if(!safeClipToNdc(clip, curNdc) || !safeClipToNdc(prevClip, prevNdc))
    return g_specularMotionVector;
  return (prevNdc - curNdc) * vec2(DispatchRaysDimensions().xy) * 0.5f;
}

// Values live across the bounce traces are saved to the RT stack around every
// hit-shader call, so the loop keeps few of them: per-frame sky values are
// re-read from the probes, and the proposal normal for the miss case stays at
// half precision (exact: it comes from the half-precision HitState normals).
// The camera ray stays live: rebuilding it from ndc after the loop, as the
// Vulkan app does, reloads the camera constants, which costs more in D3D12.
vec3 tracePath(vec2 ndc)
{
  CameraRay   camera       = makeCameraRay(ndc);
  const vec3  rayOrigin    = camera.origin;
  const vec3  rayDirection = camera.direction;
  const float tMin         = camera.tMin;
  const float tMax         = camera.tMax;

  g_primaryCloudTransmittance = 1.0;
  g_pathCloudSunAttenuation   = -1.0f;
  g_lastSkyVisibility         = -1.0f;
  g_lastSurfaceRadiance       = vec3(0.0f, 0.0f, 0.0f);
  vec3 missColor              = tracePrimaryRay(rayOrigin, tMin, rayDirection, tMax);

  writeMousePick(payload.hitState);

  if(payload.hitState.instanceId == MISS_INSTANCE_ID)
  {
    g_primaryCloudTransmittance = clamp(1.0 - payload.hitState.hitT, 0.0, 1.0);
    g_primaryHitDistance        = tMax;
    // Keep miss-path radiance in roughly the same numerical range that the
    // hit-path clamps to (vec3(0, 12) below). The sun disk in the env map
    // can reach values in the thousands; left unbounded those pixels skew
    // the global eye-adaptation accumulator (compositing.comp.hlsl) and
    // can produce numerically unstable highlights downstream. We use a
    // larger cap than the hit clamp to preserve sun bloom headroom.
    vec3 skyRadiance = min(missColor, vec3(50.0f, 50.0f, 50.0f));
    // Without the post-DLSS haze, clouds get their aerial perspective here, from
    // the same coverage-weighted guide that compositing decodes.
    if((pc.lightingFlags & LIGHTING_FLAG_POST_DLSS_HAZE) == 0u && pc.rayleighScatteringStrength > 0.0f
       && g_primaryAtmosphereDistance > 0.0f && g_primaryAtmosphereDistance < FRAME_INFO.farPlane * 0.999f)
    {
      float coverage = hazeCoverageRamp(1.0f - g_primaryCloudTransmittance, 1.0f);
      float guide    = hazeGuideFromDistance(rayOrigin, rayDirection, g_primaryAtmosphereDistance, coverage);
      skyRadiance =
          rayleighHazeComposite(skyRadiance, rayDirection, hazeDistanceFromGuide(rayOrigin, rayDirection, guide, 1.0f),
                                normalize(SKY_INFO.sunDirection), skyProbe(SKY_PROBE_ZENITH),
                                hazeTransmittanceFromGuide(guide), pc.cloudCoverDensity, pc.rayleighScatteringStrength);
    }
    return skyRadiance;
  }

  updatePixelCounter(payload.hitState.instanceId);

  vec3 radiance      = vec3(0.0f, 0.0f, 0.0f);
  vec3 pathWeight    = vec3(1.0f, 1.0f, 1.0f);
  vec3 currentPos    = payload.hitState.pos;
  vec3 rayDir        = rayDirection;
  vec3 segmentOrigin = rayOrigin;
#define RT_SCENE SHIO_FIELD_LOAD(SceneBuffer, pc.scene)
#define SUN_DIRECTION (normalize(SKY_INFO.sunDirection))

  // Store primary hit distance for volumetric fog (global variable). The
  // atmosphere endpoint starts there too; it is set after the loop.
  g_primaryHitDistance = payload.hitState.hitT;

  if(FRAME_INFO.modeFlags == MODE_UPDATED_PARTITIONS && pc.touchedPartitionsWritten != 0 && pc.touchedPartitionsUpdated != 0)
  {
    PerInstanceIndexMetadata partitionMeta =
        SHIO_LOAD(PerInstanceIndexMetadataBuffer, RT_SCENE.perInstanceIndexMetadata, payload.hitState.instanceId);
    uint32_t partitionIndex = instanceMetadataPartitionIndex(partitionMeta.partitionIndex_flags, partitionMeta.instanceWriteIndex_lod);
    // Light spheres store a light index in this field; the bound keeps their
    // lookups inside the partitionCount + 2 touched-partition buffers.
    if(partitionIndex != INSTANCE_PARTITION_GLOBAL && partitionIndex < pc.partitionCount + 2u)
    {
      uint32_t timestampWritten = SHIO_LOAD(U32Buffer, pc.touchedPartitionsWritten, partitionIndex);
      uint32_t timestampUpdated = SHIO_LOAD(U32Buffer, pc.touchedPartitionsUpdated, partitionIndex);
      g_primaryPartitionUpdated = (timestampWritten == pc.frameIndex) || (timestampUpdated == pc.frameIndex);
    }
  }

  // The primary material is evaluated once, inside the depth-0 iteration of
  // the path loop below, and the DLSS guides are written there too; a separate
  // getHitMaterial evaluation here would double the (for terrain: entire
  // triplanar/macro-albedo) material cost per pixel. A primary hit on an
  // emissive light returns from there as well, so the material code has one
  // call site.

  uint32_t maxDepth = uint32_t(max(pc.maxDepth, 0));

  // Beyond this distance the path stops at the primary hit, so distant geometry
  // gets direct light and ambient only; exposed as a setting because a fixed
  // short cutoff makes the far half of the scene look flat and dark with no
  // control that fixes it. Non-positive disables the cutoff and lets bounces
  // run at any distance.
  if(pc.giDistanceCutoff > 0.f && g_primaryHitDistance > pc.giDistanceCutoff)
  {
    maxDepth = 0u;
  }

  // Primary-only no-shadows: only shade the primary hit, never bounce.
  const bool primaryOnlyNoShadows = (pc.lightingFlags & LIGHTING_FLAG_PRIMARY_ONLY_NO_SHADOWS) != 0u;
  if(primaryOnlyNoShadows)
  {
    maxDepth = 0u;
  }

  // Main path tracing loop
  [loop]
  for(uint32_t depth = 0u; depth <= maxDepth; ++depth)
  {
    const HitState hit = payload.hitState;

    // Primary aerial perspective is deferred until after DLSS, but secondary
    // path segments are not recoverable in screen space. Apply their medium
    // transmittance and in-scattering here so reflected/refracted scenery
    // (for example a distant mountain in a lake) retains atmospheric depth.
    // Faded at night like the primary haze (rayleighNightFade).
    const float hazeStrength = depth > 0u ? pc.rayleighScatteringStrength * rayleighNightFade(SUN_DIRECTION) : 0.0f;
    if(hazeStrength > 0.0f && hit.hitT >= 10.0f)
    {
      vec3 transmittance = hazeTransmittance(segmentOrigin, rayDir, hit.hitT);
      vec3 segmentInscattering = rayleighInscatter(rayDir, hit.hitT, SUN_DIRECTION, skyProbe(SKY_PROBE_ZENITH),
                                                   transmittance, pc.cloudCoverDensity)
                                 * hazeStrength;

      radiance += pathWeight * segmentInscattering;
      pathWeight *= mix(vec3(1.0f, 1.0f, 1.0f), transmittance, hazeStrength);
    }

    // Emissive lights terminate the path (sampled via NEE instead); seen
    // directly, they are the pixel's whole radiance.
    bool emissiveHit = (hit.surfaceFlags & HIT_FLAG_EMISSIVE_LIGHT) != 0u;
    if(emissiveHit && depth > 0u)
    {
      break;
    }

    // Get material properties
    PerInstanceIndexMetadata instanceInfo =
        SHIO_LOAD(PerInstanceIndexMetadataBuffer, RT_SCENE.perInstanceIndexMetadata, hit.instanceId);
    PbrMaterial material = getHitMaterial(rayDir, hit, instanceInfo, depth);

    // A mirror always gets its reflection traced, even past giDistanceCutoff
    // (which zeroes maxDepth): water's whole appearance is that bounce, and the
    // analytic roulette fallback holds no reflected detail. The loop re-reads
    // maxDepth, so raising it here works. Water is a mirror by its flags; other
    // terrain needs specular > 0.2 (the dielectric weight is half at normal
    // incidence) and near-zero roughness. primaryOnlyNoShadows is left alone.
    bool waterHit      = (hit.surfaceFlags & (HIT_FLAG_TERRAIN_WATER | HIT_FLAG_TERRAIN_STANDING_WATER)) != 0u;
    bool mirrorPrimary = depth == 0u && (hit.surfaceFlags & HIT_FLAG_TERRAIN) != 0u && !primaryOnlyNoShadows
                         && (waterHit || (float(material.specular) > 0.2f && float(material.roughness.x) < 0.02f));
    if(mirrorPrimary && maxDepth == 0u)
      maxDepth = 1u;

#ifndef USE_SIMPLE_GLTF_MATERIAL
    if((hit.surfaceFlags & HIT_FLAG_TERRAIN_WATER) == 0u)
    {
      material.ior1 = 1.0f;
      material.ior2 = 1.0f;
    }
#endif

    // Primary hit: write the DLSS-RR guide buffers from this material — the
    // same evaluation the depth-0 shading uses (rayDir == rayDirection and
    // hit == the primary HitState here).
    if(depth == 0u)
    {
      g_primaryHitAlpha = float(material.opacity);

      vec3 posCamera    = rayDir * g_primaryHitDistance;
      vec3 motionCamera = hit.worldspaceMotion;
      vec4 clip         = matrixMultiplyFma(FRAME_INFO.cameraToClip, vec4(posCamera, 1.0));
      vec4 prevClip     = matrixMultiplyFma(FRAME_INFO.cameraToPrevClip, vec4(posCamera - motionCamera, 1.0));
      vec2 currentNdc   = vec2(0.0f, 0.0f);
      vec2 previousNdc  = vec2(0.0f, 0.0f);
      vec2 motionVector = vec2(0.0f, 0.0f);
      if(safeClipToNdc(clip, currentNdc) && safeClipToNdc(prevClip, previousNdc))
        motionVector = clampMotionVectorToHalf((previousNdc - currentNdc) * vec2(DispatchRaysDimensions().xy) * 0.5f);
      g_specularMotionVector = motionVector;

      vec3 baseColor;
      baseColor.x = clamp(float(material.baseColor.x), 0.f, 1.f);
      baseColor.y = clamp(float(material.baseColor.y), 0.f, 1.f);
      baseColor.z = clamp(float(material.baseColor.z), 0.f, 1.f);

      baseColor *= diffuseAlbedoMultiplierFromFlags(pc.lightingFlags);
      // The diffuse albedo guide omits the (1 - metallic) weight that
      // computeLobeWeights() gives the diffuse lobe: leaves and needles use
      // metallic = 0.7 for cuticle specularity, and the factor would cut their guide to 30%.
      baseColor.x = clamp(float(baseColor.x), 0.f, 1.f);
      baseColor.y = clamp(float(baseColor.y), 0.f, 1.f);
      baseColor.z = clamp(float(baseColor.z), 0.f, 1.f);

      bool  useLinearDepth = (pc.lightingFlags & LIGHTING_FLAG_DLSS_LINEAR_DEPTH) != 0u;
      float depthGuide     = useLinearDepth ? clip.w : (clip.z / max(clip.w, 1e-6));
      HEAP_IMG_STORE_RW(HEAP_RT_GBUFFER_RW, RT_IMAGE_MOTION_VECTOR, ivec2(DispatchRaysIndex().xy), vec4(motionVector, 0.f, 0.f));
      heapImageStore2D_r(RT_IMAGE_DEPTH, ivec2(DispatchRaysIndex().xy), depthGuide);
      // Fade the guide toward neutral once one pixel covers more than a leaf.
      // RR divides the beauty by this guide, filters, and multiplies back, which
      // assumes a stable per-pixel description. Sub-pixel foliage lands on a
      // different leaf, twig or gap every frame, so the divisor is white noise in
      // time and RR answers with soft blotches tens of pixels across (the crawl
      // in shaded canopy). Ramped, not global: what the guide stops carrying RR
      // must filter itself, costing canopy micro-contrast, so pixels that resolve
      // the foliage keep the honest guide. Toward gray rather than a common
      // luminance so the divisor's chroma stops flickering too.
      float guidePixelWorld = g_primaryHitDistance * rtPixelAngle();
      float guideFlatten = FRAME_INFO.dlssGuideFlattenMax * smoothstep(0.02f, 0.15f, guidePixelWorld);
      // Alpha 1.0 = "this pixel is geometry"; the miss path writes 0. See the
      // sky-mask note in writeMissDlssData.
      HEAP_IMG_STORE_RW(HEAP_RT_GBUFFER_RW, RT_IMAGE_DIFFUSE_ALBEDO, ivec2(DispatchRaysIndex().xy), vec4(mix(vec3(baseColor), vec3(0.5f, 0.5f, 0.5f), guideFlatten), 1.f));
      // NoV from the shading normal, not the geometric one: a leveled puddle on
      // a slope has a shading normal tens of degrees from hit.nrm, and
      // RT_IMAGE_NORMAL_ROUGHNESS below publishes material.N, so taking the
      // grazing term from hit.nrm would describe a different surface than the
      // one in the beauty buffer.
      //
      // F0 the standard way: baseColor for a metal, a white dielectric F0 scaled
      // by the specular layer weight otherwise.  Without the dielectric term RR
      // is told a water surface has no specular signal at all and denoises a
      // mirror reflection as though it were diffuse.  Reduces to
      // baseColor * metallic for every material that leaves specular at 0.
      vec3 guideF0 = mix(vec3(SIMPLE_DIELECTRIC_F0, SIMPLE_DIELECTRIC_F0, SIMPLE_DIELECTRIC_F0) * float(material.specular), baseColor, float(material.metallic));
      g_primarySpecularAlbedo = f16vec3(EnvBRDFApprox(guideF0, float(material.roughness.x) * float(material.roughness.x),
                                                      dot(normalize(vec3(material.N)), -rayDir)));
      HEAP_IMG_STORE_RW(HEAP_RT_GBUFFER_RW, RT_IMAGE_NORMAL_ROUGHNESS, ivec2(DispatchRaysIndex().xy), vec4(vec3(material.N), float(material.roughness.x)));
    }

    // A light seen directly is the pixel's whole radiance; its guides are
    // written above like any other primary hit.
    if(emissiveHit)
    {
      g_primaryHitAlpha           = 1.0;
      g_primaryAtmosphereDistance = g_primaryHitDistance;
      return material.emissive;
    }

    // The guides above describe the water, not what it reflects: RR demodulates
    // by them and filters spatially, so each guide must be a deterministic function
    // of the pixel. Reflected-surface guides would depend on the path sample (a
    // depth-1 write that sky-bound bounces never reach) and turn into per-pixel noise.

    // Add emissive contribution from the surface material
    radiance += pathWeight * material.emissive;

    // Add direct lighting contribution (NEE)
    {
      vec3 directLight = computeDirectLighting(hit, material, rayDir, currentPos, uint32_t(depth), depth == 0);
      radiance += suppressFireflies(pathWeight * directLight, 10.0f * dot(pathWeight, vec3(0.333f, 0.333f, 0.333f)));

      // Outgoing radiance of this surface, kept for the roulette control
      // variate below as its stand-in for what neighboring geometry is
      // emitting. Clamped hard: near a torch the direct term spikes, and this
      // value is about to be multiplied across every path that terminates.
      g_lastSurfaceRadiance = suppressFireflies(directLight, 4.0f);
    }

    // Primary-only no-shadows: stop after the first direct-lighting eval, no
    // BSDF sample, no bounce trace. Done here (not before the loop) so the
    // primary hit still gets emissive + direct light.
    if(primaryOnlyNoShadows)
    {
      break;
    }

    // Sample BSDF for bouncing (second BSDF evaluation)
    BsdfSampleData bsdfSampleData;
    uint32_t       sampleDepth = uint32_t(depth);
    bsdfSampleData.k1          = -rayDir;
    bsdfSampleData.xi          = vec3(samplePathDimension(sampleDepth, SAMPLE_DIM_BSDF_DIRECTION_BASE + 0u),
                                      samplePathDimension(sampleDepth, SAMPLE_DIM_BSDF_DIRECTION_BASE + 1u),
                                      samplePathDimension(sampleDepth, SAMPLE_DIM_BSDF_DIRECTION_BASE + 2u));
    float drawPdf              = 0.0f;
    if(waterHit)
      drawPdf = sampleWaterBounce(bsdfSampleData, material);
    else
      bsdfSample(bsdfSampleData, material);

    // The reflection vector needs the mirror ray's hit at every water pixel
    // whatever lobe this sample drew; a guide that follows the draw flickers.
    // The bounce below supplies it when it is that ray, otherwise the mirror
    // direction is traversed for its distance alone.
    bool mirrorTraced = false;
    // Whether the sky fallback below may stand in for the reflection.  Only the
    // primary hit knows: there the mirror direction is traversed anyway, and
    // where it meets geometry the sky is not what the water would show.
    bool mirrorOpen = true;
    if(depth == 0 && waterHit)
    {
      mirrorTraced = (bsdfSampleData.event_type & BSDF_EVENT_GLOSSY) != 0 && dot(bsdfSampleData.k2, vec3(hit.nrm)) >= 0.0f;
      if(!mirrorTraced)
      {
        vec3  mirrorDir        = reflect(rayDir, vec3(material.N));
        float mirrorT          = traceReflectionDistance(currentPos, vec3(hit.nrm), mirrorDir, tMax);
        mirrorOpen             = mirrorT >= tMax;
        g_specularMotionVector = waterReflectionMotion(rayDir, mirrorDir, mirrorT);
      }
    }

    // Check for absorption
    if(bsdfSampleData.event_type == BSDF_EVENT_ABSORB)
    {
      if(waterHit && mirrorOpen)
        radiance += suppressFireflies(pathWeight * waterReflectionFallback(vec3(material.N), rayDir), 10.0f);
      break;
    }

    // Handle below-surface samples
    if(dot(bsdfSampleData.k2, vec3(hit.nrm)) < 0.0f)
    {
      if(!waterHit)
      {
        bsdfSampleData.k2 = reflect(rayDir, vec3(hit.nrm));
      }
      else if(depth + 1 >= maxDepth)
      {
        if(mirrorOpen)
          radiance += suppressFireflies(pathWeight * waterReflectionFallback(vec3(material.N), rayDir), 10.0f);
        break;
      }
    }

    // bsdfSample() weights its direction by the lobe it drew; re-weight by the
    // whole mixture so this side of the MIS pair uses the same density that
    // evaluateBsdf() reports for the light samples. Water was drawn from its own
    // density, which is what the estimate divides by; the mixture pdf still
    // describes the MIS side, so the pair stays consistent.
    {
      float mixturePdf;
      vec3  mixtureBsdf = evaluateBsdf(-rayDir, bsdfSampleData.k2, material, mixturePdf);
      float sampledPdf  = waterHit ? drawPdf : mixturePdf;
      if(mixturePdf > 1e-8f && sampledPdf > 1e-8f)
      {
        bsdfSampleData.bsdf_over_pdf = mixtureBsdf / sampledPdf;
        bsdfSampleData.pdf           = mixturePdf;
      }
    }

    // Update path weight
    pathWeight = updatePathWeight(pathWeight, bsdfSampleData.bsdf_over_pdf);

    // Roulette with an analytic control variate A:
    //   contribution = W*A + (survived ? W/p * (traced - A) : 0),
    // unbiased for any A. Plain roulette leaves a sparse, spiky signal that
    // DLSS-RR clamps away; A is directional (sky along the bounce times an
    // escape estimate) so RR sees a dense signal, and it undershoots on purpose
    // because RR cannot preserve a negative residual. Survival is capped at 1.0.
    bool rouletteThisBounce = depth > 0u || (pc.lightingFlags & LIGHTING_FLAG_RR_DEFER_FIRST_BOUNCE) == 0u;
    // Never gamble away the one bounce that carries a mirror's whole
    // appearance: it saves a ray and costs the reflection.
    if(mirrorPrimary && depth == 0u)
      rouletteThisBounce = false;
    if(rouletteThisBounce)
    {
      float maxComp      = max(pathWeight.r, max(pathWeight.g, pathWeight.b));
      float survivalProb = clamp(maxComp, 0.05f, 1.0f);

      // Not gated on maxDepth: a survivor always traces one more ray, and the
      // first-bounce sky miss it accumulates is the indirect signal, including
      // past giDistanceCutoff where maxDepth is 0.
      vec3 controlVariate = vec3(0.0f, 0.0f, 0.0f);
      // Diffuse bounces only.  The estimate stands in for the radiance of
      // neighboring foliage or open sky; a glossy bounce's payoff is the mirror
      // image of one direction, and read from the sky map that direction can
      // hold the sun -- added to every path, and the survivors' correction is
      // then clipped away below zero.
      if(FRAME_INFO.giCompensationStrength > 0.0f && survivalProb < 1.0f && bsdfSampleData.event_type == BSDF_EVENT_DIFFUSE_REFLECTION)
      {
        // Escape estimate: openness times an upward-ness ramp (upward bounces
        // clear the canopy). Openness is the visible fraction of this hit's NEE
        // sky shadow rays, a free per-pixel measurement that follows canopy
        // structure; baked AO is the fallback when no sky ray was traced. It is
        // used raw: blending toward baked AO (~1 without an occlusion map)
        // would floor the openness of dark understory.
        float openness = g_lastSkyVisibility >= 0.0f ? g_lastSkyVisibility : float(material.occlusion);

        float escape = openness * smoothstep(-0.1f, 0.7f, bsdfSampleData.k2.y);

        // What the bounce would find: sky if it escapes, otherwise a neighbor
        // lit like this surface (so torch-lit nights keep their compensation).
        // The neighbor term is this surface's outgoing radiance times its base
        // color: albedo^2 * irradiance, the order of a two-surface path, since
        // the occluding foliage sits deeper in shade than the visible surface.
        vec3 neighborRadiance = g_lastSurfaceRadiance * vec3(material.baseColor);

        // Baked map only (no sun disc, see rtSampleSkyEnv): a diffuse bounce into
        // the glow cone would otherwise add disc radiance to every path.
        vec3 skyEstimate = HEAP_PAIR_TEX_SAMPLE_2D(SKY_ENV_MAP, directionToLatLong(bsdfSampleData.k2)).rgb;
        vec3 arriving    = mix(neighborRadiance, skyEstimate, escape);

        controlVariate = arriving * FRAME_INFO.giCompensationStrength;
        radiance += pathWeight * controlVariate;
      }

      if(samplePathDimension(sampleDepth, SAMPLE_DIM_RUSSIAN_ROULETTE) > survivalProb)
        break;  // Terminate path

      // Boost surviving paths to keep estimator unbiased
      pathWeight /= survivalProb;

      // Survivors trace the full bounce radiance, so remove the estimate they
      // were already credited with. The boosted weight is the right scale:
      // together the two lines leave (W/p)*(traced - A).
      radiance -= pathWeight * controlVariate;
    }

    // Extract bounce state before trace so BsdfSampleData and HitState can die.
    // The shading frame is stored in half precision, so the sampled direction
    // is unit only to about 1e-3, while the sky's sun-glow cone test (1 - cos
    // of its radius is about 1e-3) and hitT as a distance need it unit.
    vec3    bounceDir       = normalize(bsdfSampleData.k2);
    float   bouncePdf       = bsdfSampleData.pdf;
    vec3    newRayOrigin    = safeOffsetRay(currentPos, vec3(hit.nrm));
    bool    twoSidedFoliage = isTwoSidedFoliageMaterial(hit.materialIndex);
    f16vec3 proposalNormal  = twoSidedFoliage                               ? f16vec3(0.0f, 1.0f, 0.0f) :
                              ((hit.surfaceFlags & HIT_FLAG_TERRAIN) != 0u) ? hit.nrm :
                                                                              hit.geonrm;

    // Trace next ray
    payload.hitState.instanceId = IS_SECONDARY_RAY_INSTANCE_ID;

    RayDesc bounceRay;
    bounceRay.Origin    = newRayOrigin;
    bounceRay.Direction = bounceDir;
    bounceRay.TMin      = 0.0f;
    bounceRay.TMax      = tMax;

    HitPayload    localPayload = payload;
    dx::HitObject hitObj = dx::HitObject::TraceRay(ADDR_TLAS(RTB.tlasAddress), 0, rtCullMaskPrimary(), 0, 0, 0, bounceRay, localPayload);
    {
      uint32_t coherenceHint = depth;
      dx::MaybeReorderThread(hitObj, coherenceHint, COHERENCE_BIT_COUNT);
    }
    dx::HitObject::Invoke(hitObj, localPayload);
    payload = localPayload;

    if(payload.hitState.instanceId == MISS_INSTANCE_ID)
    {
      if(depth == 0 && mirrorTraced)
        g_specularMotionVector = waterReflectionMotion(rayDir, bounceDir, tMax);
      radiance += handleEnvironmentHit(payload.hitState.pos, bounceDir, pathWeight, bouncePdf, normalize(vec3(proposalNormal)));
      break;
    }

    if(depth == 0)
    {
      if(mirrorTraced)
        g_specularMotionVector = waterReflectionMotion(rayDir, bounceDir, payload.hitState.hitT);
      updatePixelCounter(payload.hitState.instanceId);
    }

    currentPos    = payload.hitState.pos;
    rayDir        = bounceDir;
    segmentOrigin = newRayOrigin;
  }

  // Cloud occlusion over the primary segment (primary hit distance, not the
  // last bounce). With LIGHTING_FLAG_POST_DLSS_HAZE the Rayleigh haze is left
  // to compositing, after DLSS, which reconstructs detail better without the
  // low-contrast veil; otherwise the haze is applied here, behind the cloud.
  float primaryHitDistance    = g_primaryHitDistance;
  g_primaryAtmosphereDistance = primaryHitDistance;
  float cloudDistance;
  vec4  cloudResult = approxCloudOcclusion(rayOrigin, rayDirection, primaryHitDistance, cloudDistance);
  g_primaryCloudTransmittance = clamp(1.0 - cloudResult.a, 0.0, 1.0);
  if((pc.lightingFlags & LIGHTING_FLAG_POST_DLSS_HAZE) != 0u)
  {
    radiance = radiance * (1.0 - cloudResult.a) + cloudResult.rgb;

    // Blend the atmosphere endpoint between surface and cloud depth.
    if(cloudDistance > 10.0)
      g_primaryAtmosphereDistance =
          mix(primaryHitDistance, min(primaryHitDistance, cloudDistance), clamp(cloudResult.a, 0.0, 1.0));
  }
  else
  {
    radiance = applyAtmosphericScatteringBehindCloud(radiance, rayOrigin, rayDirection, primaryHitDistance, SUN_DIRECTION,
                                                     skyProbe(SKY_PROBE_ZENITH), cloudResult);
  }
  return clamp(radiance, vec3(0.0f, 0.0f, 0.0f), vec3(12.0f, 12.0f, 12.0f));
#undef SUN_DIRECTION
#undef RT_SCENE
}

vec2 importanceSampleTentFilter(vec2 u)
{
  return (1.0 - sqrt(abs(u))) * sign(u);
}

[shader("raygeneration")] void RayGen()
{
  publishTouchedPartitionCounts();

  // Initialize ray generation parameters
  payload = initPayload();

  vec3  result                    = vec3(0, 0, 0);
  float primaryCloudTransmittance = 0.0;
  for(uint32_t i = 0; i < pc.spp; ++i)
  {
    g_pathSampleIndex = i;
    // Hashed inside the loop so it is not kept alive across the path's traces.
    uint32_t seed        = xxhash32(uvec3(DispatchRaysIndex().xy, pc.frameIndex));
    vec2     pixelOffset = (pc.useAccumulation == 0) ? sampleDelta(pc.frameIndex, jitterSequenceFromFlags(pc.lightingFlags)) :
                                                       importanceSampleTentFilter(sampleDelta(seed) * 2.0) * 1.1;

    // Generate camera ray with jitter
    const vec2 pixelCenter   = vec2(DispatchRaysIndex().xy) + 0.5f;
    const vec2 jitteredPixel = pixelCenter + pixelOffset;
    const vec2 uv            = jitteredPixel / vec2(DispatchRaysDimensions().xy);
    const vec2 ndc           = uv * 2.0f - 1.0f;

    result += tracePath(ndc);
    primaryCloudTransmittance += g_primaryCloudTransmittance;
  }
  result /= float(pc.spp);
  primaryCloudTransmittance /= float(pc.spp);

  // Preserve cloud transmittance in the unused guide alpha.
  HEAP_IMG_STORE_RW(HEAP_RT_GBUFFER_RW, RT_IMAGE_SPECULAR_ALBEDO, ivec2(DispatchRaysIndex().xy),
             vec4(vec3(g_primarySpecularAlbedo), clamp(primaryCloudTransmittance, 0.0, 1.0)));
  HEAP_IMG_STORE_RW(HEAP_RT_GBUFFER_RW, RT_IMAGE_SPECULAR_MOTION_VECTOR, ivec2(DispatchRaysIndex().xy),
                    vec4(clampMotionVectorToHalf(g_specularMotionVector), 0.0, 0.0));

  // Fog, firefly filtering and progressive accumulation are done by the fog
  // passes (fog_raymarch / fog_apply, dispatched between RT and DLSS). This
  // shader writes the pre-fog color plus the encoded primary-ray endpoint
  // those passes read.

  if(FRAME_INFO.modeFlags == MODE_UPDATED_PARTITIONS)
  {
    float luma = luminance601(result);
    if(g_primaryPartitionUpdated)
    {
      vec3 chroma = result - vec3(luma, luma, luma);
      result      = vec3(luma, luma, luma) + chroma * 2.5f;
    }
    else
    {
      result = vec3(luma, luma, luma);
    }
  }
#ifdef OUTPUT_RENDER_ALPHA
  // Debug output: the primary-hit alpha goes to the output alpha channel; the
  // host turns volumetric fog off and fog_apply passes it through (render_shaderio.h).
  float alpha = g_primaryHitAlpha;
#else
  // Primary-ray atmosphere endpoint, encoded for fp16 storage
  // (encodeAtmosphereDistance in haze_guide.h); fog_raymarch / fog_apply decode
  // it to bound the fog march. Every distance > 0 is encoded: a floor (say
  // 10 m) would zero the endpoint for nearer hits, so the fog would snap on
  // along a fixed-distance line across the near ground. Clear sky has distance
  // 0 and stays 0 ("no endpoint"); the upper bound drops endpoints at the far
  // plane.
  float alpha = 0.0f;
  if(g_primaryAtmosphereDistance > 0.0f && g_primaryAtmosphereDistance < FRAME_INFO.farPlane * 0.999f)
    alpha = encodeAtmosphereDistance(g_primaryAtmosphereDistance);
#endif

  HEAP_IMG_STORE_RW(HEAP_RT_GBUFFER_RW, RT_IMAGE_AO, ivec2(DispatchRaysIndex().xy), vec4(result, alpha));
}
