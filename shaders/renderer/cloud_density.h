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

#ifndef CLOUD_DENSITY_H
#define CLOUD_DENSITY_H

// Cloud density evaluation + atmospheric attenuation, shared by:
//   - raytrace_beauty_gi.rmiss.hlsl  (sky/atmosphere ray-marching).
//   - raytrace_beauty_gi.rgen.hlsl   (sun shadow attenuation, surface cloud
//                                     occlusion, Rayleigh haze).
// The noise reconstruction and FBM live in renderer/texture_noise.h, shared
// with the fog (fog_common.h); this header binds them to the RT shaders'
// noise sampler and reads most cloud octaves in pairs from the pre-summed
// volume (presummedFBM). Everything else here relies on RT globals (pc, SKY_INFO,
// SKY_ENV_MAP, DispatchRaysIndex), which is why compute cannot include it.
//
// Primary misses march the full cloud field; the sun-shadow and
// surface-occlusion taps use the SHADOW_* budget; bounce rays see the baked
// sky only.

#define CLOUD_HEIGHT pc.cloudHeight
#define CLOUD_THICKNESS pc.cloudThickness
#define CLOUD_OPACITY pc.cloudOpacity
static const float CLOUD_MIN_DENSITY = 0.001;

// Performance constants - balanced for quality vs performance
static const int32_t PRIMARY_RAY_STEPS  = 64;  // Grazing-ray cap; randomized steps
static const int32_t SHADOW_RAY_STEPS   = 3;   // Minimal for shadow rays
static const int32_t MAX_FBM_OCTAVES    = 8;   // Full detail for primary rays
static const int32_t SHADOW_FBM_OCTAVES = 2;   // Minimal for shadow rays

// =============================================================================
// NOISE
// =============================================================================

// Texture-noise reconstruction + FBM (optimizedNoise3D, fbm2, adaptiveFBM and
// their octave band-limiting), shared with the fog through
// renderer/texture_noise.h. Bound here to the RT shaders' noise volume
// (raytrace_common.h).
//
// The heap slots of both volumes are read from RtBindings once per march
// (cloudLoadNoiseSlots) rather than at every fetch: x, y = noise texture and
// sampler, z, w = pre-summed texture and sampler.
static uvec4 g_cloudNoiseSlots;

void cloudLoadNoiseSlots()
{
  g_cloudNoiseSlots = uvec4(RTB.noiseTexture3DTexSlot, RTB.noiseTexture3DSamplerSlot, RTB.presummedNoiseTexSlot,
                            RTB.presummedNoiseSamplerSlot);
}

#define TEXTURE_NOISE_SAMPLE(_uvw) HEAP_TEX_SAMPLE_3D(g_cloudNoiseSlots.x, g_cloudNoiseSlots.y, _uvw)
#include "renderer/texture_noise.h"
#include "renderer/raytrace_utils.h"  // rtPixelAngle

// Octaves a n(x) + 0.65 a n(2x) with band-limit weights (wa, wb), in one fetch
// of the pre-summed volume (src/scene/noise_texture.cpp): level 0 holds
// n(x) + 0.65 n(2x) on the finer octave's lattice, level 1 n(x) alone, so the
// LOD fades the finer octave out and min(wa + wb, 1) scales what is left. The
// smoothstep warp follows the finer level's grid while it contributes.
float presummedOctavePair(vec3 x, float wa, float wb)
{
  float weight = wa + wb;
  float lod    = clamp(2.0 - weight, 0.0, 1.0);
  float grid   = lod < 1.0 ? 2.0 * kNoiseVolumeSize : kNoiseVolumeSize;

  vec3 texelCoord = x * (grid / kNoiseVolumeSize) - 0.5;
  vec3 cell       = floor(texelCoord);
  vec3 f          = texelCoord - cell;
  f               = f * f * (3.0 - 2.0 * f);
  vec3 uvw        = (cell + f + 0.5) / grid;

  return HEAP_TEX_SAMPLE_LOD_3D(g_cloudNoiseSlots.z, g_cloudNoiseSlots.w, uvw, lod).r * min(weight, 1.0);
}

// adaptiveFBM (texture_noise.h) with the octaves read in pairs.
float presummedFBM(vec3 x, int32_t octaves, float footprint)
{
  float value     = 0.0;
  float amplitude = 0.5;
  float frequency = 1.0;
  for(int32_t i = 0; i < octaves; i += 2)
  {
    float wa = octaveBandLimit(frequency, footprint);
    if(wa <= 0.0)
      break;
    float wb = (i + 1 < octaves) ? octaveBandLimit(2.0 * frequency, footprint) : 0.0;
    value += amplitude * presummedOctavePair(x * frequency, wa, wb);
    amplitude *= 0.65 * 0.65;
    frequency *= 4.0;
  }
  return value;
}

// =============================================================================
// CLOUD DENSITY EVALUATION
// =============================================================================

float optimizedCloudsNoise(vec3 pos, int32_t octaves, float footprint)
{
  float cloudCoverage = pc.cloudCoverDensity;

  // Cloud advection offset, in noise units, integrated on the host from the
  // wind direction and strength (see Renderer::traceRays). Sampling noise at
  // `pos - offset` makes the visible noise features travel along the wind,
  // matching trees leaning in the same direction. Stored as three scalars to
  // fit into the push constant's alignment padding (see render_shaderio.h).
  vec3 cloudOffset = vec3(pc.cloudOffsetX, pc.cloudOffsetY, pc.cloudOffsetZ);

  // The footprint is scaled into the same units as the sample position.
  float noise = presummedFBM(pos * (1.0 / 1000.0) - cloudOffset, octaves, footprint * (1.0 / 1000.0));

  // Optimized cloud coverage interpolation
  float coverageBias = mix(0.5, -1.0, cloudCoverage);
  noise += coverageBias;

  // Clamp to [-1, 0]: 0 is clear sky, more negative is deeper inside cloud.
  noise = clamp(noise, -1.0, 0.0);

  return noise;
}

// Cloud density at `position`, with early exits outside the layer and in clear
// areas. localCloudBase reports the height-varied cloud base at this position so
// callers (the lighting term in renderVolumetricClouds) can reuse it instead
// of re-evaluating the same FBM.
float optimizedCloudsMap(vec3 position, int32_t octaves, float footprint, out float rawSdfValue, out float distanceToReachCloudLayer, out float localCloudBase)
{
  const float maxDistToSceneCenter = 4.f * pc.worldSize;
  float       distToSceneCenter    = length(position.xz);

  distanceToReachCloudLayer = 0.0;
  rawSdfValue               = 0.0;
  localCloudBase            = CLOUD_HEIGHT;

  if(distToSceneCenter >= maxDistToSceneCenter)
  {
    return 0.f;
  }

  // Add large-scale height variation to break up flat cloud layer appearance
  // Different cloud patches sit at different elevations
  vec3  heightSamplePos = vec3(position.x, 0.0, position.z) * (1.0 / 2500.0);
  vec4  heightVariation = adaptiveFBM(heightSamplePos, 2, footprint * (1.0 / 2500.0));  // Large scale variation
  float heightOffset    = heightVariation.x * CLOUD_THICKNESS * 0.7;                    // +/- 70% height variation

  // The layer thickness is constant; only its base height varies.
  float localThickness = CLOUD_THICKNESS;
  localCloudBase       = CLOUD_HEIGHT + heightOffset;

  // Use soft falloff instead of hard bounds for natural transitions
  // Calculate distance from local cloud layer
  float distFromBottom = position.y - localCloudBase;
  float distFromTop    = (localCloudBase + localThickness) - position.y;

  // Very soft fade at boundaries - no hard cutoff or visible lines
  float boundaryFade = 1.0;
  float fadeRange    = localThickness * 0.4;  // Large 40% fade zone for smooth transitions

  if(distFromBottom < fadeRange)
    boundaryFade *= smoothstep(0.0, fadeRange, distFromBottom);

  if(distFromTop < fadeRange)
    boundaryFade *= smoothstep(0.0, fadeRange, distFromTop);

  // Far outside the layer - early exit for performance
  if(distFromBottom < -fadeRange * 1.5 || distFromTop < -fadeRange * 1.5)
  {
    float heightDiff          = abs(position.y - (localCloudBase + localThickness * 0.5));
    distanceToReachCloudLayer = -heightDiff;
    return 0.0;
  }

  // Generate optimized noise with specified octave count
  float cloudNoise = optimizedCloudsNoise(position, octaves, footprint);

  // SDF-based cloud boundary computation
  float sdfValue = CLOUD_THICKNESS * (cloudNoise + 0.5);

  // Early exit: Outside cloud boundary
  // Return 0 in clear areas to create spatially varying shadows
  // More permissive threshold to allow varied cloud formations
  float cloudThreshold = mix(-0.6, -0.2, pc.cloudCoverDensity);
  if(cloudNoise > cloudThreshold)
  {
    distanceToReachCloudLayer = -sdfValue;
    return 0.0;
  }

  // Inside cloud: compute base density
  rawSdfValue       = -sdfValue;
  float baseDensity = -sdfValue / CLOUD_THICKNESS;

  // Multi-scale FBM for realistic cloud structure with high variation
  // Base shape at large scale
  float baseShape = presummedFBM(position * (1.0 / 2000.0), min(octaves, 4), footprint * (1.0 / 2000.0));

  // Medium detail for internal structure
  float mediumDetail = presummedFBM(position * (1.0 / 600.0), min(octaves, 3), footprint * (1.0 / 600.0));

  // Fine detail for edges and variation (only for high quality)
  float fineDetail = 0.0;
  if(octaves >= MAX_FBM_OCTAVES)
  {
    fineDetail = presummedFBM(position * (1.0 / 150.0), 2, footprint * (1.0 / 150.0));
  }

  // Combine scales with aggressive erosion for internal variation
  // Even dense clouds should have pockets and variation
  float shapedDensity = baseDensity;

  // Base shape modulation - creates large-scale form
  shapedDensity *= 0.4 + 0.6 * (baseShape * 0.5 + 0.5);

  // Medium erosion - creates internal structure and pockets
  // This works even on dense areas to prevent solid look
  float mediumErosion = 1.0 - (mediumDetail * 0.5 + 0.5);
  shapedDensity -= 0.4 * mediumErosion * mediumErosion;  // Quadratic for sharper pockets

  // Fine detail erosion - creates wispy edges and texture (primary rays only)
  if(octaves >= MAX_FBM_OCTAVES)
  {
    float fineErosion = 1.0 - (fineDetail * 0.5 + 0.5);
    shapedDensity -= 0.25 * fineErosion;
  }

  // Remap and apply curve for soft edges but preserve contrast
  float density = clamp(shapedDensity, 0.0, 1.0);
  density       = pow(density, 1.2);  // Softer curve to maintain variation

  float actualCloudWeight = 1.f - smoothstep(pc.worldSize * 1.f, maxDistToSceneCenter, distToSceneCenter);
  density                 = actualCloudWeight * density;

  // Vertical structure with smooth gradients using local cloud layer height
  float heightFactor = (position.y - localCloudBase) / localThickness;

  // Smooth bottom fade
  density *= smoothstep(0.0, 0.15, heightFactor);

  // Soft top structure - avoids harsh transitions
  float anvilFactor = clamp(CLOUD_OPACITY / 15.0, 0.0, 1.0);  // Softer anvil onset

  // Gradual top fade with optional anvil shaping
  float topDensity = 1.0;
  if(heightFactor > 0.65)
  {
    // Soft wispy default top (simplified for performance - no fine detail)
    float softTop = 1.0 - smoothstep(0.65, 1.0, heightFactor);

    // Gentle anvil shape (only for very high opacity)
    float anvilShape = 1.0 - smoothstep(0.8, 1.0, heightFactor);
    anvilShape       = mix(anvilShape, anvilShape * anvilShape, 0.5);  // Softer curve

    // Blend softly between wispy and anvil
    topDensity = mix(softTop, anvilShape, anvilFactor * 0.7);  // Reduced anvil influence
  }

  density *= topDensity;

  // Apply boundary fade for soft transitions
  density *= boundaryFade;

  return density;
}

// Footprint-less overload: the shadow and occlusion taps are coarse samples
// with no pixel footprint to speak of, so they pass 0 and get the unfiltered
// field.
float optimizedCloudsMap(vec3 position, int32_t octaves, out float rawSdfValue, out float distanceToReachCloudLayer)
{
  float unusedLocalCloudBase;
  return optimizedCloudsMap(position, octaves, 0.0, rawSdfValue, distanceToReachCloudLayer, unusedLocalCloudBase);
}

// =============================================================================
// ATMOSPHERIC ATTENUATION FUNCTIONS
// =============================================================================

// Simplified cloud attenuation for performance-critical paths (shadow/GI rays).
// Returns the scalar attenuation factor (1.0 = unoccluded) so callers can
// cache it and skip the march when there is nothing to attenuate.
float cloudAtmosphericAttenuationFast(vec3 rayOrigin, vec3 rayDirection, float rayDistance)
{
  cloudLoadNoiseSlots();
  // Early out if cloud cover is very low
  if(pc.cloudCoverDensity < 0.05)
    return 1.0;

  // Quick check if ray intersects cloud layer at all
  vec3  rayEnd = rayOrigin + rayDirection * rayDistance;
  float minY   = min(rayOrigin.y, rayEnd.y);
  float maxY   = max(rayOrigin.y, rayEnd.y);

  // No intersection with cloud layer
  if(maxY < CLOUD_HEIGHT || minY > CLOUD_HEIGHT + CLOUD_THICKNESS)
    return 1.0;

  // Calculate intersection with cloud layer for better sampling
  float safeRayY = (abs(rayDirection.y) < 0.0001) ? ((rayDirection.y >= 0.0) ? 0.0001 : -0.0001) : rayDirection.y;
  float t1       = (CLOUD_HEIGHT - rayOrigin.y) / safeRayY;
  float t2       = (CLOUD_HEIGHT + CLOUD_THICKNESS - rayOrigin.y) / safeRayY;

  float tEntry = max(0.0, min(t1, t2));
  float tExit  = min(rayDistance, max(t1, t2));

  if(tEntry >= tExit)
    return 1.0;  // No intersection

  // Multiple samples for accurate shadow computation. The default path uses a
  // stable world-space dither so cloud shadows do not sparkle, at the price of a
  // structured residual in the lighting. LIGHTING_FLAG_DECORRELATE_CLOUD_SHADOWS
  // keeps the same sample count and switches only the sample placement to
  // per-pixel/per-frame stratified jitter, which DLSS-RR resolves better.
  const bool decorrelateShadowSamples = (pc.lightingFlags & LIGHTING_FLAG_DECORRELATE_CLOUD_SHADOWS) != 0u;
  float      stableDither             = fract(sin(dot(rayOrigin.xz, vec2(12.9898, 78.233))) * 43758.5453);
  uint32_t   shadowSeed               = xxhash32(uvec3(DispatchRaysIndex().xy, pc.frameIndex ^ 0x7f4a7c15u));
  shadowSeed ^= xxhash32(uvec3(floatBitsToUint(rayOrigin.x), floatBitsToUint(rayOrigin.z),
                               floatBitsToUint(rayDirection.x) ^ floatBitsToUint(rayDirection.z)));

  float totalDensity = 0.0;
  for(int32_t i = 0; i < SHADOW_RAY_STEPS; i++)
  {
    float jitter = stableDither;
    if(decorrelateShadowSamples)
      jitter = rand(shadowSeed);
    float offset    = (float(i) + jitter) / float(SHADOW_RAY_STEPS);
    float t         = mix(tEntry, tExit, offset);
    vec3  samplePos = rayOrigin + rayDirection * t;

    float rawSdfValue, distanceToCloudLayer;
    float density = optimizedCloudsMap(samplePos, SHADOW_FBM_OCTAVES, rawSdfValue, distanceToCloudLayer);
    totalDensity += density;
  }

  totalDensity *= (tExit - tEntry) / float(SHADOW_RAY_STEPS);

  // Very permissive threshold for cloud shadows
  if(totalDensity < CLOUD_MIN_DENSITY * 5.0)
    return 1.0;

  float shadowSharpness = 0.1f * (0.5 + CLOUD_OPACITY * 0.1);
  return exp(-totalDensity * CLOUD_OPACITY * shadowSharpness * pc.cloudAbsorption);
}

// Full volumetric cloud march over [tmin, tmax] for the primary miss shader.
// Returns premultiplied color + opacity. A negative resT on entry receives the
// distance of the first occupied sample; it stays negative when the ray meets
// no cloud.
vec4 renderVolumetricClouds(vec3 rayOrigin, vec3 rayDirection, float tmin, float tmax, inout float resT, vec3 skyColor)
{
  cloudLoadNoiseSlots();
  if(pc.cloudCoverDensity == 0.f)
    return vec4(0.0, 0.0, 0.0, 0.0);


  // =======================================================================================
  // STEP 1: RAY-CLOUD LAYER INTERSECTION
  // =======================================================================================

  // The cloud base varies by up to 70% of the configured thickness.  March
  // the conservative envelope so displaced clouds are not clipped, but do
  // not extend sky misses beyond the slab: that would spread the fixed sample
  // budget over as much as 100 km and produce horizon bands.
  const float cloudHeightMargin = CLOUD_THICKNESS * 0.7;
  const float cloudBottom       = CLOUD_HEIGHT - cloudHeightMargin;
  const float cloudTop          = CLOUD_HEIGHT + CLOUD_THICKNESS + cloudHeightMargin;
  const float rayStart          = max(tmin, 0.0);
  const float maxRayDistance    = pc.worldSize * 4.0;

  vec3  safeRayDir   = rayDirection;
  bool  isHorizontal = abs(rayDirection.y) < 0.001;
  float tEnter;
  float tExit;

  if(isHorizontal)
  {
    if(rayOrigin.y < cloudBottom || rayOrigin.y > cloudTop)
      return vec4(0.0, 0.0, 0.0, 0.0);

    tEnter = rayStart;
    tExit  = min(tmax, rayStart + maxRayDistance);
  }
  else
  {
    float t1 = (cloudBottom - rayOrigin.y) / rayDirection.y;
    float t2 = (cloudTop - rayOrigin.y) / rayDirection.y;
    tEnter   = max(min(t1, t2), rayStart);
    tExit    = min(max(t1, t2), min(tmax, rayStart + maxRayDistance));
  }

  // No valid intersection
  if(tEnter >= tExit || tExit <= 0.0)
    return vec4(0.0, 0.0, 0.0, 0.0);

  // =======================================================================================
  // STEP 2: SETUP MARCHING PARAMETERS WITH RANDOMIZED STEPS FOR DLSS
  // =======================================================================================

  float marchDistance = tExit - tEnter;

  // Spend the full budget only on long grazing rays.  Shorter paths target
  // eight samples per configured cloud thickness: the per-frame step jitter and
  // DLSS-RR integrate the detail field between samples.
  float   targetStepSize = max(CLOUD_THICKNESS * (1.0 / 8.0), 1.0);
  int32_t stepCount      = clamp(int32_t(ceil(marchDistance / targetStepSize)), 8, PRIMARY_RAY_STEPS);
  int32_t octaves        = MAX_FBM_OCTAVES;

  // Base step size for marching
  float baseStepSize = marchDistance / float(stepCount);

  // Per-pixel temporal seed for DLSS denoising
  // Strong temporal variation is KEY for DLSS to work well

  uint32_t pixelSeed = xxhash32(uvec3(DispatchRaysIndex().xy, pc.frameIndex));
  float    dither    = rand(pixelSeed) * baseStepSize * 0.5f;

  // Lighting setup
  vec3 sunDirection = normalize(SKY_INFO.sunDirection + vec3(0.0, 0.001, 0.0));

  // Analytic cloud sun color (calcSunColor + calcPhysicalScale + horizon
  // fade) is a pure function of the sky parameters: computed once per frame
  // in Renderer::updateFrameInfo instead of per pixel. See
  // render_shaderio.h::FrameInfo::cloudSunColor for the exact formula.
  vec3 sunColor = FRAME_INFO.cloudSunColor;

  // =======================================================================================
  // STEP 3: RAY MARCHING WITH RANDOMIZED STEPS
  // =======================================================================================

  vec4  accumulatedColor        = vec4(0.0, 0.0, 0.0, 0.0);
  float accumulatedOpticalDepth = 0.0;
  float shadowFactor            = 1.0;

  uint32_t occupiedSteps = 0u;  // the shadow factor refreshes on every other one

  float t = tEnter + dither;

  // Loop-invariant step / lighting scalars: they depend only on pc.lightingFlags,
  // sunDirection, safeRayDir and CLOUD_OPACITY (all constant along the ray), so
  // compute them once here rather than inside the per-step density conditional,
  // where the compiler cannot hoist them.
  const float noiseRatio     = cloudNoiseRatioFromFlags(pc.lightingFlags);
  const float sunScatter     = max(0.0, dot(sunDirection, safeRayDir));
  const float forwardScatter = pow(sunScatter, 4.0);
  const float contrastFactor = clamp(CLOUD_OPACITY / 12.0, 0.0, 1.0);
  const float opacityDamping = 1.0 / max(1.0, CLOUD_OPACITY * 0.2);
  const float basePhase      = (0.01 + 0.04 * forwardScatter + 0.005 * sunScatter) * opacityDamping;

  // Angular size of one render pixel, so each march step can band-limit the
  // FBM to what it can actually resolve at that distance. Same construction
  // the terrain and foliage hits use for MIP selection
  // (rtPixelAngle, renderer/raytrace_utils.h).
  const float pixelAngle = rtPixelAngle();

  for(int32_t stepIndex = 0; stepIndex < stepCount; stepIndex++)
  {
    if(t >= tExit)
      break;

    vec3 samplePos = rayOrigin + t * safeRayDir;

    // Randomized step size per pixel per step for DLSS denoising.
    // The ratio is driven from UI through packed lightingFlags bits.
    float stepNoise      = rand(pixelSeed);
    float randomizedStep = baseStepSize * ((1.f - noiseRatio) + noiseRatio * (0.5 + stepNoise));

    // Sample cloud density at actual ray position, band-limited to the pixel
    // footprint at this distance along the ray.
    float dummy1, dummy2, localBase;
    float density = optimizedCloudsMap(samplePos, octaves, t * pixelAngle, dummy1, dummy2, localBase);

    // Lower threshold to capture subtle internal variations
    if(density > CLOUD_MIN_DENSITY * 0.5)
    {
      // Record first hit for depth
      if(resT < 0.0)
        resT = t;

      // Shadow sampling, refreshed on every other occupied step (the first
      // one included), so no sample is lit by a stale or default factor.
      if((occupiedSteps++ & 1u) == 0u)
      {
        vec3  shadowPos     = samplePos + sunDirection * CLOUD_THICKNESS * 0.3;
        float shadowDensity = optimizedCloudsMap(shadowPos, SHADOW_FBM_OCTAVES, dummy1, dummy2);

        // Smooth shadow gradation with mid-tones
        float shadowStrength = 1.2 + CLOUD_OPACITY * 0.5;
        float minLight       = mix(0.25, 0.05, clamp(CLOUD_OPACITY / 15.0, 0.0, 1.0));

        // Smooth falloff for gradual transitions
        float shadowAmount = shadowDensity * shadowStrength;
        shadowFactor       = clamp(1.0 - shadowAmount, minLight, 1.0);

        // Add variation to prevent solid flat shading
        shadowFactor = mix(shadowFactor, 1.0, 0.15);  // Lift shadows slightly
      }

      // Gradual height-based lighting with local height variation. The local
      // cloud base comes straight from the density evaluation above —
      // recomputing the same height FBM here would cost two extra noise taps
      // per occupied march step for bit-identical values.
      float heightInCloud = (samplePos.y - localBase) / CLOUD_THICKNESS;
      float topBrightness = smoothstep(0.3, 1.0, heightInCloud);  // Gradual, not sharp

      // Cloud lighting with smooth gradients.
      float heightBoost = 1.0 + topBrightness * 0.25 * contrastFactor;

      vec3 directLight  = sunColor * basePhase * shadowFactor * heightBoost;
      vec3 ambientLight = skyColor * mix(0.03, 0.01, contrastFactor) * opacityDamping;

      // At night sunColor -> 0, so directLight vanishes and only this flat
      // ambient remains, which would make clouds read as evenly-gray,
      // star-blocking blobs. Fade the ambient down as the sun sets so night
      // clouds become dark, natural silhouettes (they keep their opacity, so
      // they still softly occlude stars). dayFactor matches the host
      // cloudSunColor fade (renderer.cpp: smoothstep(-0.1, 0.05, sunDirection.y)).
      float dayFactor = smoothstep(-0.1, 0.05, SKY_INFO.sunDirection.y);
      ambientLight *= mix(0.15, 1.0, dayFactor);

      vec3 lighting = (directLight + ambientLight) * pc.cloudScattering;

      float stepOpticalDepth  = density * CLOUD_OPACITY * randomizedStep * 0.08 * pc.cloudAbsorption;
      float stepTransmittance = exp(-stepOpticalDepth);
      float stepAlpha         = 1.0 - stepTransmittance;

      // Accumulate lighting (front-to-back compositing)
      vec4 stepColor = vec4(lighting * stepAlpha, stepAlpha);
      accumulatedColor += stepColor * (1.0 - accumulatedColor.a);
      accumulatedOpticalDepth += stepOpticalDepth;

      // Early exit when mostly opaque
      if(accumulatedColor.a > 0.95)
        break;
    }

    t += randomizedStep;
  }

  // =======================================================================================
  // STEP 4: MINIMAL SUN GLOW
  // =======================================================================================

  if(accumulatedColor.a > 0.02)
  {
    // Extremely subtle sun glow - clouds should not brighten the scene
    float sunGlow = pow(sunScatter, 20.0);  // Very tight glow

    // Subtle edge brightening
    float edgeFactor   = (1.0 - accumulatedColor.a * accumulatedColor.a);
    float glowStrength = exp(-accumulatedOpticalDepth * 0.6) * sunGlow * (0.008 + edgeFactor * 0.012 * contrastFactor);

    accumulatedColor.rgb += sunColor * glowStrength * max(accumulatedColor.a, 0.6) * pc.cloudScattering;
  }

  return accumulatedColor;
}

// =============================================================================
// RAYLEIGH SCATTERING - Realistic atmospheric scattering for distant views
// =============================================================================

#include "renderer/haze_guide.h"  // hazeTransmittance, rayleighHazeComposite

// Aerial perspective over a ray to a surface hit.
vec3 applyRayleighScattering(vec3  surfaceColor,   // Original surface color
                             vec3  rayOrigin,      // Ray start position
                             vec3  rayDirection,   // Ray direction (normalized)
                             float rayDistance,    // Distance to surface
                             vec3  sunDirection,   // Direction to sun (normalized)
                             vec3  zenithSkyColor  // Sky color at zenith (straight up) - consistent atmospheric color
)
{
  if(pc.rayleighScatteringStrength <= 0.0)
    return surfaceColor;

  if(rayDistance < 10.0)
    return surfaceColor;

  vec3 transmittance = hazeTransmittance(rayOrigin, rayDirection, rayDistance);
  return rayleighHazeComposite(surfaceColor, rayDirection, rayDistance, sunDirection, zenithSkyColor, transmittance,
                               pc.cloudCoverDensity, pc.rayleighScatteringStrength);
}

// Four-sample surface occlusion; full cloud integration remains miss-only.
// cloudDistance is the first occupied sample.
vec4 approxCloudOcclusion(vec3 rayOrigin, vec3 rayDirection, float tmax, out float cloudDistance)
{
  cloudLoadNoiseSlots();
  cloudDistance = -1.0;
  if(pc.cloudCoverDensity == 0.0)
    return vec4(0.0, 0.0, 0.0, 0.0);

  const float cloudBottom = CLOUD_HEIGHT;
  const float cloudTop    = CLOUD_HEIGHT + CLOUD_THICKNESS;

  vec3 safeDir = rayDirection;
  if(abs(safeDir.y) < 0.001)
    safeDir.y = safeDir.y >= 0.0 ? 0.001 : -0.001;

  float t1     = (cloudBottom - rayOrigin.y) / safeDir.y;
  float t2     = (cloudTop - rayOrigin.y) / safeDir.y;
  float tEnter = max(min(t1, t2), 0.0);
  float tExit  = min(max(t1, t2), tmax);

  if(tEnter >= tExit || tExit <= 0.0)
    return vec4(0.0, 0.0, 0.0, 0.0);

  const int32_t sampleCount   = 4;
  float         marchDistance = tExit - tEnter;
  float         stepSize      = marchDistance / float(sampleCount);
  float         totalDensity  = 0.0;

  for(int32_t i = 0; i < sampleCount; ++i)
  {
    float t   = tEnter + stepSize * (float(i) + 0.5);
    vec3  pos = rayOrigin + safeDir * t;
    float unusedSdf, unusedDistance;
    float density = optimizedCloudsMap(pos, SHADOW_FBM_OCTAVES, unusedSdf, unusedDistance);
    totalDensity += density;
    if(cloudDistance < 0.0 && density > CLOUD_MIN_DENSITY * 0.5)
      cloudDistance = t;
  }

  float averageDensity = totalDensity / float(sampleCount);
  float opticalDepth   = averageDensity * CLOUD_OPACITY * marchDistance * 0.08 * pc.cloudAbsorption;
  float alpha          = 1.0 - exp(-opticalDepth);

  vec3 skyColor = rtSampleSkyEnv(rayDirection);
  return vec4(skyColor * alpha * 0.5 * pc.cloudScattering, alpha);
}

// Rayleigh haze in front of a surface, composited behind the cloud occlusion
// approxCloudOcclusion returned for the same ray.
vec3 applyAtmosphericScatteringBehindCloud(vec3 surfaceColor, vec3 rayOrigin, vec3 rayDirection, float rayDistance, vec3 sunDirection, vec3 zenithSkyColor, vec4 cloudResult)
{
  float effectiveDistance = rayDistance;
  if(cloudResult.a > 0.01)
    effectiveDistance = rayDistance * (1.0 - cloudResult.a * 0.5);

  vec3 atmosphericColor =
      applyRayleighScattering(surfaceColor, rayOrigin, rayDirection, effectiveDistance, sunDirection, zenithSkyColor);

  return atmosphericColor * (1.0 - cloudResult.a) + cloudResult.rgb;
}

#endif  // CLOUD_DENSITY_H
