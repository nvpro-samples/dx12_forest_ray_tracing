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

#ifndef HAZE_GUIDE_H
#define HAZE_GUIDE_H 1

#include "misc_utils.h"  // M_PI

// ---------------------------------------------------------------------------
// The aerial-perspective guide: one scalar per pixel carried through the DLSS
// resolve in the color alpha. fog_apply.comp.hlsl encodes it at render
// resolution from the primary-ray endpoint; compositing.comp.hlsl decodes it
// after the resolve.
//
// It stores a TRANSMITTANCE, not a distance:
//
//     guide = 1 - T_green,   T_green = exp(-sigma_green * density * coverage * d)
//
// DLSS AlphaUpscaling outputs an accumulated AVERAGE of the render-resolution
// values that land on a pixel, and the haze composites as surface*T +
// inscatter*(1-T), linear in T: a pixel that is part leaf and part sky wants
// exactly the coverage-weighted mean of the two transmittances. Storing T also
// lets the cloud-coverage ramp and the atmosphere density be folded in at
// render resolution, from the exact endpoint and masks.
//
// Polarity 0 = no haze. The rgen's clear-sky sentinel (distance 0) and a zero
// coverage both encode to 0, and a zero optical depth makes the composite the
// identity, so "no guide" and "skip this pixel" agree. sigma_green (~2.0e-4/m)
// spends the fp16 range like the 1/5000 pre-fog distance encoding below.
// ---------------------------------------------------------------------------

// Per-meter Rayleigh extinction at sea level (rgb, scaled for the scene) and its
// green reference channel, the one the guide stores.
#define HAZE_SIGMA0 (vec3(0.0058, 0.0135, 0.0331) * 0.015)
#define HAZE_SIGMA0_REF (0.0135 * 0.015)
#define HAZE_SCALE_HEIGHT 8000.0

// ---------------------------------------------------------------------------
// Pre-fog primary-ray endpoint
// ---------------------------------------------------------------------------
// Before the fog apply pass replaces it with the guide above, the color alpha
// carries the primary ray's atmosphere endpoint, encoded for fp16 storage as
// 1 - exp(-d / 5000). raytrace_beauty_gi.rgen.hlsl encodes it; fog_raymarch and
// fog_apply decode it to bound the fog march. Clear sky has distance 0 and
// stays 0 ("no endpoint"); the decoder maps that back to 0.
float encodeAtmosphereDistance(float distance)
{
  return 1.0f - exp(-distance / 5000.0f);
}

float decodeAtmosphereDistance(float encodedDistance)
{
  encodedDistance = clamp(encodedDistance, 0.0, 0.9999);
  return encodedDistance > 0.0 ? -5000.0 * log(max(1.0 - encodedDistance, 1e-4)) : 0.0;
}

// ---------------------------------------------------------------------------
// Cloud-coverage ramp
// ---------------------------------------------------------------------------
// The miss shader publishes the cloud endpoint through a hard gate (cloud alpha
// > kHazeCoverageGate, raytrace_beauty_gi.rmiss.hlsl). Unweighted, the haze
// would step from nothing to the full cloud-distance haze along an iso-line of
// the cloud FBM: a hard, faceted cloud outline, worst on distant cloud. The
// ramp scales the OPTICAL DEPTH by coverage so a 5% cloud gets a fraction of
// the haze and the gate has nothing left to step to.
//  * GATE is the rmiss threshold itself (the miss shader reads it from here),
//    so the step at the gate is zero by construction.
//  * FULL is where the haze reaches full strength; 0.25 spreads the contrast
//    over the coverage range the eye sees.
//  * SHAPE < 1 keeps thin wisps visible: sqrt retains 56% of the haze at 10%
//    coverage and 27% at 5%, still reaching zero at the gate.
//
// Applied at render resolution, before encoding. Its inputs -- the sky mask in
// the diffuse-albedo guide alpha and the cloud transmittance in the
// specular-albedo guide alpha -- are jittered, unreconstructed render-resolution
// buffers, and the sky mask is binary; read after the resolve they would flip
// the haze on every tree silhouette each frame. Read here, each mask is exact
// for its own pixel and the weighting rides through DLSS inside T.
static const float kHazeCoverageGate  = 0.01;
static const float kHazeCoverageFull  = 0.25;
static const float kHazeCoverageShape = 0.5;

// coverage: 1 - cloud transmittance along the primary ray (specularAlbedo.a).
// skyness:  1 on a sky/miss pixel, 0 on a primary hit (diffuseAlbedo.a; the
//           miss path writes 0, a hit 1, fog_apply preserves it).
// The sky test is not optional: on a surface hit `1 - specularAlbedo.a` is the
// cloud occlusion between camera and surface, exactly 0 for terrain under the
// cloud base, and ramping by it would switch the aerial perspective off there.
float hazeCoverageRamp(float coverage, float skyness)
{
  float ramp = pow(smoothstep(kHazeCoverageGate, kHazeCoverageFull, clamp(coverage, 0.0, 1.0)), kHazeCoverageShape);
  return mix(1.0, ramp, clamp(skyness, 0.0, 1.0));
}

// Density of the exponential atmosphere over the ray, taken at the midpoint
// height of [origin, origin + dir*distance]: a single-sample model, shared by
// the encode and decode sides so the pair is self-consistent.
float hazeColumnDensity(vec3 rayOrigin, vec3 rayDir, float distance)
{
  float endHeight = rayOrigin.y + rayDir.y * distance;
  return exp(-max(0.0, 0.5 * (rayOrigin.y + endHeight)) / HAZE_SCALE_HEIGHT);
}

// Rayleigh transmittance of the atmosphere over a ray, per channel.
vec3 hazeTransmittance(vec3 rayOrigin, vec3 rayDir, float distance)
{
  return exp(-HAZE_SIGMA0 * hazeColumnDensity(rayOrigin, rayDir, distance) * distance);
}

// Encode (render resolution, where the exact primary-ray distance and the exact
// coverage masks are known). A distance of 0 -- the rgen's "no endpoint"
// sentinel for a clear-sky ray -- maps to 0, i.e. no haze, and so does a
// coverage scale of 0. Both of those are exact: an optical depth of 0 makes the
// haze composite the identity, so a zero guide and "skip this pixel" agree.
float hazeGuideFromDistance(vec3 rayOrigin, vec3 rayDir, float distance, float coverageScale)
{
  if(!(distance > 0.0) || !(coverageScale > 0.0))
    return 0.0;
  float opticalDepth = HAZE_SIGMA0_REF * hazeColumnDensity(rayOrigin, rayDir, distance) * distance;
  return 1.0 - exp(-min(opticalDepth * coverageScale, 40.0));
}

// Decode, post-DLSS. The three channels share one optical depth scaled by
// HAZE_SIGMA0, so T_rgb = T_ref^(sigma_rgb/sigma_ref) recovers all three
// exactly from the one stored value.
vec3 hazeTransmittanceFromGuide(float guide)
{
  float tRef = clamp(1.0 - guide, 1e-6, 1.0);
  return pow(vec3(tRef, tRef, tRef), HAZE_SIGMA0 / HAZE_SIGMA0_REF);
}

// Invert for the terms that want meters. `guide` gives coverageScale *
// density(d) * d; d follows by fixed-point iteration since density varies slowly
// along the ray, and three steps converge well below the 8 km the callers' ramps
// care about. Clamped: an upward ray thins the atmosphere faster than the
// iteration contracts, and a fully hazed ray has no finite distance to recover.
// `coverageScale` divides back out what the encoder folded in; a caller without
// the render-resolution masks passes 1.0 and gets the coverage-shortened
// effective distance (see the call sites in compositing.comp.hlsl).
float hazeDistanceFromGuide(vec3 rayOrigin, vec3 rayDir, float guide, float coverageScale)
{
  float tRef = clamp(1.0 - guide, 1e-6, 1.0);
  if(tRef >= 1.0 || !(coverageScale > 0.0))
    return 0.0;

  float column   = -log(tRef) / (HAZE_SIGMA0_REF * coverageScale);  // == density(d) * d
  float distance = column;                                          // density <= 1, so this is a lower bound
  for(int i = 0; i < 3; ++i)
    distance = clamp(column / hazeColumnDensity(rayOrigin, rayDir, distance), 0.0, 1.0e5);

  return distance;
}

// Sun elevation (y) over which the night sky fades in and the haze fades out.
static const float kNightFadeSunElevationStart = -0.05;
static const float kNightFadeSunElevationEnd   = -0.15;

// ---------------------------------------------------------------------------
// Rayleigh aerial-perspective composite
// ---------------------------------------------------------------------------
// Rayleigh phase function: (3/16pi)(1 + cos^2 theta).
float rayleighPhase(float cosTheta)
{
  return (3.0 / (16.0 * M_PI)) * (1.0 + cosTheta * cosTheta);
}

// Sunlit-atmosphere inscatter over a ray of the given transmittance: the
// phase-weighted zenith sky with a distance boost, attenuated by cloud cover
// and blended 0.3 with a simplified distance fog. Shared by the composite below
// and the secondary-segment haze in raytrace_beauty_gi.rgen.hlsl.
vec3 rayleighInscatter(vec3  rayDirection,  // normalized
                       float rayDistance,   // meters along the ray
                       vec3  sunDirection,  // normalized
                       vec3  zenithSkyColor,
                       vec3  transmittance,
                       float cloudCoverDensity)
{
  float phase = rayleighPhase(dot(rayDirection, sunDirection));

  // Inscatter boost: moderate near, stronger at far distances.
  float distanceFactor = clamp(rayDistance / 5000.0, 0.0, 1.0);
  distanceFactor       = distanceFactor * distanceFactor;
  float boost          = mix(12.0, 36.0, distanceFactor);

  // Clouds block sunlight, reducing atmospheric scattering.
  float cloudAttenuation = 1.0 - cloudCoverDensity * 0.85;

  vec3 inscattering = zenithSkyColor * (1.0 - transmittance) * phase * boost * cloudAttenuation;
  vec3 simplified   = zenithSkyColor * (1.0 - transmittance) * phase * boost * 0.5;
  return mix(inscattering, simplified, 0.3);
}

// Aerial perspective is sunlit air: the inscatter is the zenith sky times a
// 12-36x boost with no sun dependence, so at night it would paint every cloud
// and distant hill blue along the coverage ramp. This fades it with the ramp
// that fades the stars in (raytrace_beauty_gi.rmiss.hlsl): untouched until the
// sun is 3 degrees below the horizon, gone at 8.6.
float rayleighNightFade(vec3 sunDirection)
{
  return smoothstep(kNightFadeSunElevationEnd, kNightFadeSunElevationStart, sunDirection.y);
}

// Shared by the in-trace haze (cloud_density.h::applyRayleighScattering, whose
// transmittance is the ray's own Rayleigh optical depth) and the post-DLSS haze
// (compositing.comp.hlsl, whose transmittance is decoded from the guide): adds
// rayleighInscatter over the attenuated surface, corrects the far-distance red
// shift, then blends the result over `surfaceColor` by `strength`.
vec3 rayleighHazeComposite(vec3  surfaceColor,
                           vec3  rayDirection,  // normalized
                           float rayDistance,   // meters along the ray
                           vec3  sunDirection,  // normalized
                           vec3  zenithSkyColor,
                           vec3  transmittance,
                           float cloudCoverDensity,
                           float strength)
{
  strength *= rayleighNightFade(sunDirection);
  if(strength <= 0.0)
    return surfaceColor;

  vec3 inscatter = rayleighInscatter(rayDirection, rayDistance, sunDirection, zenithSkyColor, transmittance, cloudCoverDensity);
  vec3 finalColor = max(vec3(0.0, 0.0, 0.0), surfaceColor * transmittance + inscatter);

  // Correct excessive red shift at far distances caused by wavelength-dependent extinction
  float colorLuminance = dot(finalColor, vec3(0.333, 0.333, 0.333));
  if(colorLuminance > 0.01 && rayDistance > 3000.0)
  {
    float blueRatio = finalColor.b / max(0.001, colorLuminance);
    float redRatio  = finalColor.r / max(0.001, colorLuminance);
    if(redRatio > blueRatio * 1.15)
    {
      float fixAmount = min(1.0, (rayDistance - 3000.0) / 5000.0);
      fixAmount *= clamp(redRatio - blueRatio, 0.0, 1.0);
      finalColor = mix(finalColor, zenithSkyColor * colorLuminance, fixAmount * 0.15);
    }
  }

  return mix(surfaceColor, finalColor, strength);
}

#endif  // HAZE_GUIDE_H
