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

// ===========================================================================
// fog_common.h -- the single fog / volumetric integrator.
//
// One density model (fogMediumDensity: uniform + height fog + exponential
// altitude fade + noise modulation + dust column), one extinction (Beer's law),
// one inscatter model (sky-ambient scaled by real sky brightness + physical sun
// with shadow + localized local-light halos + HG phase), one front-to-back
// composite, shared by every fog consumer so they cannot drift apart. The
// density model is also what the froxel extinction volume
// (froxel_volumetrics.comp.hlsl) evaluates, so the volume that sizes the
// post-DLSS visibility blur holds the same fog the march renders.
//
// This header references the following, which must therefore be in scope at
// the include site (fog_raymarch.comp.hlsl provides all of them):
//   - FROXEL_CONFIG                            (the FroxelConfig block)
//   - TEXTURE_NOISE_SAMPLE(uvw)                (3D noise fetch macro, texture_noise.h)
//   - sampleDustDensityFromSim                 (froxel_sampling.h)
// and, for fogIntegrate only:
//   - SKY_INFO                                 (the PhysicalSkyParameters block)
//   - sampleTerrainHeightForDust, sampleWindVelocityForDust,
//     sampleDirectLightContribution            (froxel_sampling.h)
//   - shadowRayVisibleVolume(pos, dir, tMax)   (ray-query sun visibility)
//   - henyeyGreenstein                         (froxel_shaderio.h)
//   - xxhash32                                 (random.h)
// A consumer without the integrator's context that wants the density model
// alone defines FOG_COMMON_DENSITY_ONLY before including this header
// (froxel_volumetrics.comp.hlsl).
// ===========================================================================

#ifndef FOG_COMMON_H
#define FOG_COMMON_H

// Noise reconstruction + FBM shared with the clouds (texture_noise.h), so fog
// and sky read the noise volume through the same filter. The including shader
// binds TEXTURE_NOISE_SAMPLE to its own sampler first.
#include "renderer/texture_noise.h"

float fogDensityNoiseModulation(vec3 worldPos, float noiseScale, float noiseStrength, float time)
{
  if(noiseStrength <= 0.0)
    return 1.0;

  const vec3  windDirection = vec3(1.0, 0.0, 0.5);
  const float fbmWeightSum  = 0.5 + 0.5 * 0.65;
  vec3        noisePos      = worldPos * noiseScale + windDirection * (time * 0.00005) * 3.0;

  // The baked volume is SIGNED (bake_noise_texture.comp.hlsl stores noise*2-1),
  // so the two-octave FBM lies in [-fbmWeightSum, fbmWeightSum] with mean 0 and
  // a plain divide normalizes it; the unsigned mapping `* 2/sum - 1` would bias
  // it to -0.74 and pin half the volume at the clamp floor below.
  float signedNoise = clamp(adaptiveFBM(noisePos, 2).x / fbmWeightSum, -1.0, 1.0);

  // Avoid empty cells that expose a hard fog boundary.
  return clamp(1.0 + signedNoise * noiseStrength * 0.75, 0.25, 1.75);
}

// ---------------------------------------------------------------------------
// THE fog / dust density model: uniform fog + height fog + exponential altitude
// fade + texture-noise modulation, plus the wind-simulation dust column, at one
// world position. Returns the total density and, in `dustFrac`, the share of it
// that is dust (for the fog-color / dust-color mix).
//
// Evaluated by fogIntegrate below and by the cheap checkerboard path of
// fog_raymarch.comp.hlsl (what the fog LOOKS like), and by the froxel
// extinction volume, froxel_volumetrics.comp.hlsl (what sizes the post-DLSS
// visibility blur). Every constant lives here so those cannot disagree.
//
//   terrainH     : terrain height under worldPos.xz from
//                  sampleTerrainHeightForDust (froxel_sampling.h). Its
//                  out-of-bounds sentinel yields 0: neither fog nor dust exists
//                  off the terrain, and neither below it.
//   dustJitterXZ : offset, in meters, applied to the dust-simulation lookup
//                  only. The march dithers it per pixel / frame / step to hide
//                  the wind grid's cell structure; a caller that evaluates one
//                  fixed sample per cell (the froxel volume) passes vec2(0.0, 0.0).
// ---------------------------------------------------------------------------
float fogMediumDensity(vec3 worldPos, float terrainH, vec2 dustJitterXZ, out float dustFrac)
{
  dustFrac = 0.0;

  float hAboveTerrain = (terrainH > -1e8) ? (worldPos.y - terrainH) : -1.0;
  if(hAboveTerrain < 0.0)
    return 0.0;

  float density = 0.0;

  // Fog density (absolute height)
  bool hasFog = FROXEL_CONFIG.fogDensity > 0.0001 || FROXEL_CONFIG.heightFogDensity > 0.0001;
  if(hasFog)
  {
    density = FROXEL_CONFIG.fogDensity;

    // Full height-fog density below the base, so a base above the valley floor
    // does not cut a horizontal edge into the fog.
    float heightAboveBase = max(worldPos.y - FROXEL_CONFIG.heightFogOffset, 0.0);
    if(FROXEL_CONFIG.heightFogDensity > 0.0001)
    {
      float heightFogContrib = FROXEL_CONFIG.heightFogDensity * exp(-heightAboveBase / max(1.0, FROXEL_CONFIG.heightFogFalloff));
      density += heightFogContrib;
    }

    // Atmospheric density follows a monotonic exponential profile. It
    // retains an optically thin tail instead of exposing an iso-surface.
    // Keep altitude independent of noise. Even gentle displacement becomes
    // a mound-shaped surface when viewed at a grazing angle.
    float heightRatio = max(worldPos.y, 0.0) / max(FROXEL_CONFIG.maxFogHeight, 1.0);
    float heightFade  = exp(-heightRatio * 3.0);
    density *= heightFade;

    density *= fogDensityNoiseModulation(worldPos, FROXEL_CONFIG.noiseScale, FROXEL_CONFIG.noiseStrength, FROXEL_CONFIG.timeSec);
  }

  // Dust from simulation (terrain-relative)
  if(FROXEL_CONFIG.dustDensity > 0.0001)
  {
    float simDust = sampleDustDensityFromSim(worldPos.xz + dustJitterXZ, FROXEL_CONFIG);
    if(simDust > 0.01)
    {
      vec3 dustNoisePos = worldPos * 0.005 + vec3(FROXEL_CONFIG.timeSec * 0.0002, 0.0, FROXEL_CONFIG.timeSec * 0.00015);
      float dustBoundaryNoise = adaptiveFBM(dustNoisePos, 2).x;
      float dustMaxH          = min(simDust * 6.0, FROXEL_CONFIG.dustHeight) * (1.0 + dustBoundaryNoise * 0.5);

      if(hAboveTerrain <= dustMaxH)
      {
        float hRatio   = hAboveTerrain / max(dustMaxH, 0.1);
        float hFac     = 1.0 - smoothstep(0.3, 1.0, hRatio);
        float dustDens = sqrt(simDust) * FROXEL_CONFIG.dustDensity * hFac;

        vec3 dustDensityPos = worldPos * 0.01 + vec3(FROXEL_CONFIG.timeSec * 0.0003, 0.0, FROXEL_CONFIG.timeSec * 0.0002);
        float dustDensityNoise = adaptiveFBM(dustDensityPos, 2).x;
        dustDens *= max(0.0, 1.0 + dustDensityNoise * 0.5);

        dustFrac = dustDens / max(density + dustDens, 0.0001);
        density += dustDens;
      }
    }
  }

  return density;
}

// ---------------------------------------------------------------------------
// The integrator. Needs the ray-query / sky / local-light context listed in the
// header comment, which only the fog march has; a consumer of the density model
// alone defines FOG_COMMON_DENSITY_ONLY before including this header.
// ---------------------------------------------------------------------------
#ifndef FOG_COMMON_DENSITY_ONLY

// Integrate fog inscatter + transmittance along [marchStart, marchEnd].
// Returns vec4(inscatter.rgb, transmittance). Caller composites as
// color = color * result.a + result.rgb.
//
//   skyAmbient  : mean sky-env radiance -> the ambient glow scales with it and
//                 fades to ~0 at true dark (no flat night wash).
//   sunRadiance : physical sun radiance already faded by sun elevation (0 at night).
//   pixel/frameIndex/pixelSeed : per-pixel jitter + dust hash (temporal for DLSS).
//
//   traversedDistance (out) : how much of [marchStart, marchEnd] the loop
//     actually covered. It is NOT fogMarchDist whenever the march terminated
//     early on saturation (transmittance < 1e-3), and the caller needs the
//     difference: it divides the accumulated optical depth by the fog column
//     mass over this distance (fogColumnMass) to get the medium's mean
//     extinction, and dividing a saturated optical depth by the
//     full segment reports a nearly transparent medium instead (about 90x too
//     thin for a day-fog sky ray). See the veil publish in
//     fog_raymarch.comp.hlsl.
vec4 fogIntegrate(vec3      rayOrigin,
                  vec3      rayDirection,
                  float     marchStart,
                  float     marchEnd,
                  float     fogMarchDist,
                  int32_t   numSteps,
                  vec3      skyAmbient,
                  vec3      sunRadiance,
                  bool      hasWindOverlay,
                  ivec2     pixel,
                  uint32_t  frameIndex,
                  uint32_t  pixelSeed,
                  out float traversedDistance)
{
  vec3  inscatter     = vec3(0.0, 0.0, 0.0);
  float transmittance = 1.0;
  // Advanced by every step the loop enters, including the ones that `continue`
  // on zero density -- the mean extinction is over what was WALKED, and a
  // fog-free stretch of the ray genuinely lowers that mean.
  float traversedEnd = marchStart;

  // Sun-shadow and local-light visibility are cached and refreshed on two
  // intervals. The sun shadow (a TLAS ray query, most of this pass's cost) has
  // a budget of kSunShadowSamples queries per ray, so its interval rounds up.
  // Local-light visibility refreshes every numSteps / 12 steps (rounded down):
  // a stale value leaks a light's glow forward along the ray.
  float         cachedSunShadow       = 1.0;
  float         cachedLocalVisibility = -1.0;  // < 0: no trace yet (froxel_sampling.h)
  const int32_t kSunShadowSamples     = 12;
  int32_t       shadowUpdateInterval  = max((numSteps + kSunShadowSamples - 1) / kSunShadowSamples, 1);
  int32_t       localVisInterval      = max(numSteps / 12, 1);
  bool          lightingValid        = false;
  bool          localVisValid        = false;
  // Unsigned modulo: % with mixed-sign operands is undefined in HLSL.
  int32_t lightingOffset = int32_t(pixelSeed % uint32_t(shadowUpdateInterval));
  int32_t localVisOffset = int32_t(pixelSeed % uint32_t(localVisInterval));

  // Step jitter: interleaved-gradient noise per pixel plus a golden-ratio offset
  // per frame (R1 sequence). Over successive frames each pixel's jitter
  // equidistributes in [0,1), so the temporal average converges far faster and
  // looks steadier than an independent white-noise draw every frame.
  float pixelJitter = fract(fract(dot(vec2(pixel), vec2(0.06711056, 0.00583715))) * 52.9829189 + float(frameIndex & 1023u) * 0.61803398875);

  // Exponentially-distributed samples instead of uniform ones. A ray's fog
  // contribution is concentrated near the camera -- density falls off with
  // height and transmittance decays along the ray -- so uniform steps spend most
  // of their budget on the far, near-empty tail while under-sampling the dense
  // near field. Sky/miss rays are the worst case: they hit the step cap and
  // spread ~96 samples over kilometers, so each step straddles a large density
  // change and the jittered start turns that into per-pixel noise (the grain is
  // worst exactly there, and scales with inscatter, hence thick fog showing it
  // most). Warping the sample positions puts the samples where the integrand
  // actually is, cutting variance at the source rather than filtering it after.
  //
  // u is stratified (one jittered sample per equal-probability stratum), then
  // warped by (e^{k u} - 1)/(e^k - 1): monotonic, spans [0,1] exactly, and the
  // step size grows geometrically with distance.
  const float kFogStepWarp    = 3.0;
  const float expWarpMinusOne = exp(kFogStepWarp) - 1.0;
  float       invNumSteps     = 1.0 / float(numSteps);

  for(int32_t i = 0; i < numSteps && transmittance > 0.001; i++)
  {
    float u0 = (float(i) + pixelJitter) * invNumSteps;
    float u1 = (float(i) + pixelJitter + 1.0) * invNumSteps;
    float w0 = (exp(kFogStepWarp * u0) - 1.0) / expWarpMinusOne;
    float w1 = (exp(kFogStepWarp * min(u1, 1.0)) - 1.0) / expWarpMinusOne;

    float t = marchStart + fogMarchDist * w0;
    if(t >= marchEnd)
      continue;

    // Segment length this sample represents. Clamped so the last (widest) step
    // cannot overshoot the march end and over-count optical depth.
    //
    // The lattice SLIDES with the jitter (a randomly shifted lattice is a
    // low-variance quadrature for the smooth part of the medium), but the FIRST
    // interval is extended back to marchStart so the union of intervals covers
    // the whole segment. Otherwise [marchStart, marchStart + jitter*firstStep]
    // is integrated by nothing, and the local-light term peaks exactly there
    // (1/d^2, spotlight at the camera or on the aircraft): the lit fog's
    // brightness would be set by one random number per pixel per frame.
    float tA              = (i == 0) ? marchStart : t;
    float tB              = min(t + max(fogMarchDist * (w1 - w0), 0.0), marchEnd);
    float currentStepSize = max(tB - tA, 0.0);
    traversedEnd          = max(traversedEnd, tB);

    vec3 samplePos = rayOrigin + rayDirection * t;

    float density          = 0.0;
    float dustFrac         = 0.0;
    vec3  overrideColor    = vec3(0.0, 0.0, 0.0);
    bool  useOverrideColor = false;

    float terrainH      = sampleTerrainHeightForDust(samplePos.xz, FROXEL_CONFIG);
    float hAboveTerrain = (terrainH > -1e8) ? (samplePos.y - terrainH) : -1.0;

    // Wind speed overlay mode
    if(hasWindOverlay && terrainH > -1e8 && hAboveTerrain >= 0.0 && hAboveTerrain < FROXEL_CONFIG.windOverlayHeight)
    {
      vec2  windVel   = sampleWindVelocityForDust(samplePos.xz, FROXEL_CONFIG);
      float windSpeed = length(windVel);

      float normalizedSpeed = clamp(windSpeed / 20.0, 0.0, 1.0);
      vec3  windColor;
      if(normalizedSpeed < 0.5)
      {
        windColor = mix(vec3(0.0, 0.0, 1.0), vec3(0.0, 1.0, 0.0), normalizedSpeed * 2.0);
      }
      else
      {
        windColor = mix(vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0), (normalizedSpeed - 0.5) * 2.0);
      }

      float heightFade = 1.0 - smoothstep(FROXEL_CONFIG.windOverlayHeight * 0.7, FROXEL_CONFIG.windOverlayHeight, hAboveTerrain);

      density          = 0.5 * heightFade;
      overrideColor    = windColor;
      useOverrideColor = true;
    }

    // Fog + dust from the shared density model. The dust-simulation lookup is
    // dithered per pixel / frame / step (+-2.5 m) so the wind grid's cell
    // structure does not print through the dust as a lattice.
    if(!useOverrideColor)
    {
      vec2 dustJitter = vec2(0.0, 0.0);
      if(FROXEL_CONFIG.dustDensity > 0.0001)
      {
        uint32_t dustJitterHash = xxhash32(uvec3(uvec2(pixel), frameIndex + uint32_t(i) * 7919u));
        dustJitter = (vec2(float(dustJitterHash & 0xFFFFu), float(dustJitterHash >> 16u)) / 65535.0 - 0.5) * 5.0;
      }
      density = fogMediumDensity(samplePos, terrainH, dustJitter, dustFrac);
    }

    // Cull only when this sample's optical-depth contribution is truly
    // negligible. A raw density cutoff (1e-4) discards visible energy on long
    // steps and shows up as a terraced fog surface.
    if(density <= 0.0 || density * currentStepSize < 1e-7)
      continue;

    // Sun shadow is a ray query (expensive) -> keep it cached across steps for
    // the god-ray look. Local lights are evaluated per step below (cheap grid
    // lookup); caching them here would leak the flashlight glow forward.
    bool updateShadow   = !lightingValid || ((i + lightingOffset) % shadowUpdateInterval) == 0;
    bool updateLocalVis = !localVisValid || ((i + localVisOffset) % localVisInterval) == 0;
    localVisValid       = true;
    if(!useOverrideColor && updateShadow)
    {
      float sampledSunShadow = 1.0;
      if(SKY_INFO.sunDirection.y > -0.05)
        sampledSunShadow = shadowRayVisibleVolume(samplePos, SKY_INFO.sunDirection, 10000.0) ? 1.0 : 0.0;

      // Low-pass binary visibility along the ray. Multiple scattering in
      // dense fog also prevents a single blocker from producing a fully
      // black, sharply bounded shaft.
      cachedSunShadow = lightingValid ? mix(cachedSunShadow, sampledSunShadow, 0.35) : sampledSunShadow;
      lightingValid   = true;
    }

    vec3  matColor = useOverrideColor ? overrideColor : mix(FROXEL_CONFIG.fogColor, FROXEL_CONFIG.dustColor, dustFrac);
    float sigmaS   = density * FROXEL_CONFIG.fogScattering;
    float sigmaT   = density * (FROXEL_CONFIG.fogScattering + FROXEL_CONFIG.fogAbsorption);

    if(useOverrideColor)
    {
      sigmaS = density * 0.8;
      sigmaT = density * 1.0;
    }

    float stepTrans = exp(-sigmaT * currentStepSize);

    vec3 stepInscatter;
    if(useOverrideColor)
    {
      float albedo  = sigmaS / max(sigmaT, 0.0001);
      stepInscatter = albedo * matColor * (1.0 - stepTrans) * 2.0;
    }
    else
    {
      // Scattering angle between the sunlight's travel direction and the ray toward
      // the camera, so a positive anisotropy peaks when looking toward the sun
      // (same convention as the local lights in froxel_sampling.h).
      float cosTheta_step = dot(rayDirection, SKY_INFO.sunDirection);
      float phase_step    = henyeyGreenstein(cosTheta_step, FROXEL_CONFIG.fogAnisotropy);
      float sunVisibility = mix(0.2, 1.0, cachedSunShadow);
      vec3  sunContrib    = sunRadiance * phase_step * sunVisibility;

      float albedo = sigmaS / max(sigmaT, 0.0001);

      // Ambient depends on the sun: in shadow, it's dimmer.
      float ambientShadow = mix(1.0, cachedSunShadow, 0.35);
      // Local lights (flashlight, magic stones) evaluated EVERY step (not cached)
      // so the glow stops exactly at each light's bounded reach instead of a
      // stale near-value leaking forward along the ray (the "infinite range"
      // look). Steps past a light's reach cull immediately, so the added cost
      // stays local to where lights actually are.
      // The step's extent is handed over so the light's 1/d^2 falloff is
      // INTEGRATED across it instead of read at the jittered sample point --
      // see inverseSquareOverStep in froxel_sampling.h.
      vec3 localLights = sampleDirectLightContribution(samplePos, rayDirection, FROXEL_CONFIG, cachedLocalVisibility,
                                                       updateLocalVis, vec2(tA - t, tB - t));
      // Fog ambient in-scatter = the sky light the fog physically scatters
      // (thick bright fog by day). At night this sky term -> 0 and there is no
      // faked floor: night fog shows only where real lights (flashlight,
      // stones) scatter in it, plus extinction of whatever is lit.
      //
      // SINGLE-SCATTER only: a multi-scatter boost over-brightens every
      // inscatter term, so a bright light's near-fog glow veils the dark
      // distance behind it and the sky term washes distant unlit objects gray.
      // Brighter halos come from brighter lights or denser fog.
      vec3 stepLight = skyAmbient * ambientShadow + sunContrib + localLights;

      stepInscatter = albedo * stepLight * matColor * (1.0 - stepTrans);
    }
    inscatter += transmittance * stepInscatter;
    transmittance *= stepTrans;
  }

  traversedDistance = max(traversedEnd - marchStart, 0.0);
  return vec4(inscatter, transmittance);
}

#endif  // FOG_COMMON_DENSITY_ONLY

#endif  // FOG_COMMON_H
