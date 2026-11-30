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

// RT pass:    beauty / global illumination (RayTracingPipeline::eBeautyGlobalIllumination).
// Payload:    HitPayload (HitState only — no FOREST_AUX_SHADER, see payload.h).
// SBT routing: missIndex = 0 of the eBeautyGlobalIllumination SBT, paired
//             with raytrace_beauty_gi.rgen.hlsl.
//
// Evaluates the sky when a ray escapes the scene. The rgen encodes the ray
// type in payload.hitState.instanceId: primary misses get the physical sky,
// sun disk, stars and volumetric clouds; secondary misses sample only the sky
// environment map.
// Shadow rays are hit-object traces that are never invoked, so they never reach
// this shader; fog and dust over the sky are applied downstream by the fog pass.
#include "renderer/raytrace_common.h"

#include "renderer/cloud_density.h"
#include "renderer/haze_guide.h"  // kHazeCoverageGate, rayleighPhase


[shader("miss")] void Miss(inout HitPayload payload)
{
  // The raygen tags primary rays in instanceId; read it before the miss marker
  // overwrites it.
  uint32_t savedInstanceId    = payload.hitState.instanceId;
  payload.hitState.instanceId = MISS_INSTANCE_ID;

  vec3 rayOrigin    = WorldRayOrigin();
  vec3 rayDirection = WorldRayDirection();

  bool isPrimaryMiss = (savedInstanceId == IS_PRIMARY_RAY_INSTANCE_ID);

  // Secondary bounce miss: just sample the sky env map and return.
  // Skip stars and clouds — negligible visual impact on indirect lighting,
  // and saves significant instruction cache for bounced rays.
  if(!isPrimaryMiss)
  {
    // Scaled like the visible sky so BSDF-sampled bounces into the sky follow
    // the slider; NEE sky samples (sampleEnvironmentProposal) are not scaled.
    vec3 skyColor = rtSampleSkyEnv(rayDirection) * pc.skyBrightness;
    if(pc.useSkylight == 0)
      skyColor = vec3(0.0f, 0.0f, 0.0f);
    payload.hitState.pos = skyColor;
    return;
  }

  float skyBrightness = pc.skyBrightness;
  vec3  skyColor      = rtSampleSkyEnv(rayDirection) * skyBrightness;

  vec3 finalColor = skyColor;
  // Night-sky terms kept apart until the cloud composite: the point stars are
  // faded out under cloud differently from the smooth glow (see below).
  vec3  starLight          = vec3(0.0f, 0.0f, 0.0f);
  vec3  skyGlow            = vec3(0.0f, 0.0f, 0.0f);
  float cloudDistance      = -1.0;
  float cloudOpacity       = 0.0;
  float atmosphereDistance = 0.0;

  // Stars and Milky Way for the night sky (sun below the horizon)
  float sunElevation = SKY_INFO.sunDirection.y;
  if(sunElevation < kNightFadeSunElevationStart && rayDirection.y > 0.0f)  // Night sky, looking up
  {
    // Fade based on sun elevation, shared by the stars and the Milky Way glow.
    float starVisibility = 1.0f - smoothstep(kNightFadeSunElevationEnd, kNightFadeSunElevationStart, sunElevation);

    // === MILKY WAY DENSITY FIELD ===
    vec3 starDir = normalize(rayDirection);

    // Band-limited FBM over the shared noise volume (renderer/texture_noise.h),
    // evaluated on the view direction. A lattice hash sampled at a continuous
    // direction is white noise per pixel with moire rings, and the glow built on
    // it sits two orders of magnitude above the rest of the night sky, so
    // DLSS-RR would see a speckle field in which the clouds are the only smooth
    // thing and posterize them. 20 cycles per radian gives ~3 degree features;
    // the pixel footprint fades out the octaves the frame cannot resolve.
    const float kMilkyWayNoiseScale = 20.0f;
    float       pixelAngle          = rtPixelAngle();
    cloudLoadNoiseSlots();
    vec4        milkyWayFbm         = adaptiveFBM(starDir * kMilkyWayNoiseScale, 4, pixelAngle * kMilkyWayNoiseScale);
    // The FBM spreads ~0.19 rms about zero; offsetting to a mean of 0.5 without
    // stretching keeps the glow from saturating into flat-topped blobs.
    float densityNoise = clamp(0.5f + milkyWayFbm.x, 0.0f, 1.0f);

    // Create a broad Milky Way band
    vec3  milkyWayAxis = normalize(vec3(1.0f, 0.2f, 0.5f));
    float milkyWayDist = abs(dot(starDir, milkyWayAxis));
    float milkyWayBand = 1.0f - smoothstep(0.2f, 0.8f, milkyWayDist);

    // Combine band with high-frequency noise
    float milkyWayDensity = milkyWayBand * (0.3f + densityNoise * 0.7f);

    // === STARS ===
    // Use lower frequency grid to make stars multi-pixel sized
    vec3 p        = starDir * 80.0f;
    vec3 cellId   = floor(p);
    vec3 localPos = fract(p);

    // Hash the cell to decide if it contains a star
    float cellHash = fract(sin(dot(cellId, vec3(12.9898, 78.233, 45.164))) * 43758.5453);

    // Variable density based on local density field
    // Higher density means lower threshold (more stars appear)
    float baseDensity   = 0.995f;  // Base coverage
    float densityRange  = 0.012f;  // Subtle density increase in the Milky Way band
    float starThreshold = baseDensity - (milkyWayDensity * densityRange);

    if(cellHash > starThreshold)
    {
      // Star position within cell (3D offset for proper distance calculation)
      vec3 starOffset = vec3(fract(sin(dot(cellId.xy, vec2(39.346, 11.135))) * 43758.5453),
                             fract(sin(dot(cellId.yz, vec2(73.156, 51.723))) * 43758.5453),
                             fract(sin(dot(cellId.xz, vec2(91.342, 63.127))) * 43758.5453))
                            * 0.6f
                        + 0.2f;

      // 3D distance from star center (prevents streaking from 2D projection)
      vec3  toStar     = localPos - starOffset;
      float distToStar = length(toStar);

      // Variable star size based on brightness (larger for 3D distance)
      float sizeMod    = 0.7f + cellHash * 0.6f;  // 0.7 to 1.3
      float starRadius = 0.20f * sizeMod;         // Sized for the 3D distance test

      // Sharp but not too aggressive falloff
      float starCore    = 1.0f - smoothstep(starRadius * 0.30f, starRadius * 0.50f, distToStar);
      float starGlow    = (1.0f - smoothstep(starRadius * 0.50f, starRadius * 0.80f, distToStar)) * 0.25f;
      float starFalloff = starCore + starGlow;

      // Star brightness varies independently (not correlated with size)
      float brightnessHash = fract(sin(dot(cellId.zxy, vec3(51.234, 83.145, 27.923))) * 43758.5453);
      float starBrightness = (0.25f + brightnessHash * 0.55f);  // 0.25 to 0.80

      // Marginally brighter in denser regions (Milky Way)
      starBrightness *= mix(1.0f, 1.1f, milkyWayDensity);

      // Subtle twinkle
      float twinkle = sin(pc.timeMs * 0.001f * 0.5f + cellHash * 100.0f) * 0.15f + 0.85f;

      // Add star
      float starIntensity = starFalloff * starBrightness * twinkle * starVisibility;
      starLight += vec3(1.0f, 1.0f, 1.0f) * starIntensity * pc.starBrightness;
    }

    // === TINY BACKGROUND STARS ===
    // Dense layer of faint stars (larger than 1 pixel for DLSS stability)
    vec3 pTiny        = starDir * 120.0f;  // Lower frequency = larger stars
    vec3 cellIdTiny   = floor(pTiny);
    vec3 localPosTiny = fract(pTiny);

    float cellHashTiny = fract(sin(dot(cellIdTiny, vec3(91.342, 63.127, 42.891))) * 43758.5453);

    // Much denser coverage - about 5% of cells, more in Milky Way
    float tinyStarThreshold = 0.950f - (milkyWayDensity * 0.020f);
    if(cellHashTiny > tinyStarThreshold)
    {
      // 3D star position
      vec3 starOffsetTiny = vec3(fract(sin(dot(cellIdTiny.xy, vec2(11.234, 92.145))) * 43758.5453),
                                 fract(sin(dot(cellIdTiny.yz, vec2(73.923, 34.567))) * 43758.5453),
                                 fract(sin(dot(cellIdTiny.xz, vec2(51.234, 83.145))) * 43758.5453))
                                * 0.8f
                            + 0.1f;

      // 3D distance from star center
      vec3  toStarTiny     = localPosTiny - starOffsetTiny;
      float distToStarTiny = length(toStarTiny);

      // Larger stars for DLSS stability and 3D distance
      float starRadiusTiny = 0.18f;  // Sized for the 3D distance test

      // Sharp but visible falloff
      float starCoreTiny = 1.0f - smoothstep(starRadiusTiny * 0.25f, starRadiusTiny * 0.45f, distToStarTiny);
      float starGlowTiny = (1.0f - smoothstep(starRadiusTiny * 0.45f, starRadiusTiny * 0.70f, distToStarTiny)) * 0.20f;
      float starFalloffTiny = starCoreTiny + starGlowTiny;

      // Dimmer, with variation
      float starBrightnessTiny = (0.08f + cellHashTiny * 0.14f);

      float starIntensityTiny = starFalloffTiny * starBrightnessTiny * starVisibility;
      starLight += vec3(1.0f, 1.0f, 1.0f) * starIntensityTiny * pc.starBrightness * 0.8f;
    }

    // === MILKY WAY GLOW ===
    // Diffuse glow from unresolved stars with color variation
    float milkyWayGlow = pow(milkyWayDensity, 2.5f) * 0.012f;

    // Color varies across the Milky Way - orange/brown in dense core, blue at edges
    vec3 milkyWayColor = mix(vec3(0.6f, 0.7f, 0.9f),  // Blue at edges
                             vec3(1.0f, 0.8f, 0.6f),  // Warm orange/brown in center
                             pow(milkyWayDensity, 2.0f));

    skyGlow += milkyWayColor * milkyWayGlow * starVisibility * pc.starBrightness;
  }

  finalColor += skyGlow + starLight;

  bool shouldRenderClouds = (pc.cloudCoverDensity != 0.f);

  if(shouldRenderClouds)
  {
    // Render clouds with shared volumetric function
    vec4 cloudContribution =
        renderVolumetricClouds(rayOrigin, rayDirection, 0.0, 1e30, cloudDistance, skyColor);
    cloudOpacity = clamp(cloudContribution.a, 0.0, 1.0);

    // The cloud endpoint, as a DISTANCE. Every consumer reads this channel as
    // meters: fog_raymarch / fog_apply bound the fog march with it, and
    // fog_apply folds it (with the coverage ramp of haze_guide.h) into the
    // aerial-perspective guide. Scaling it by the cloud's coverage would turn it
    // into a haze weight in a distance's units and, across a cloud silhouette
    // where coverage ramps 0 -> 1 over a few pixels, drag the fog endpoint into a
    // thin band tracing the outline: nearly transparent fog there, saturated on
    // both sides, a hard bright rim crawling with the cloud's coverage noise
    // whenever the camera is inside the fog layer. The barely-covered pixel's
    // full-distance haze this costs is small and smooth; the coverage ramp keeps
    // haze off clear sky.
    if(cloudDistance > 10.0 && cloudContribution.a > kHazeCoverageGate)
      atmosphereDistance = cloudDistance;

    cloudContribution.rgb *= skyBrightness;

    // Composite the clouds over the sky. Sky and Milky Way glow are attenuated
    // by the cloud transmittance like any background; the point stars fade out
    // over the first half of the coverage as well, because the march stops at
    // 95% opacity and a star of radiance ~15 leaking through the last 5% of an
    // "opaque" cloud is a bright dot in a black cloud. A hard switch at the gate
    // would draw every 1%-coverage iso-line of the cloud field as a contour.
    float cloudTransmittance = 1.0 - cloudContribution.a;
    float starFade           = 1.0 - smoothstep(0.0, 0.5, cloudContribution.a);
    finalColor               = (skyColor + skyGlow + starLight * starFade) * cloudTransmittance + cloudContribution.rgb;
  }

  // Apply subtle Rayleigh scattering effect to the sky itself for atmospheric perspective
  // This enhances the depth perception and creates more realistic distant atmosphere
  if(cloudDistance < 0.0)
  {
    // For pure sky (no clouds), apply enhanced atmospheric scattering based on view angle
    vec3  sunDirection = normalize(SKY_INFO.sunDirection);
    float cosTheta     = dot(rayDirection, sunDirection);

    // Rayleigh phase function modulates the tint with the sun angle.
    float phase = rayleighPhase(cosTheta);

    // Add subtle blue shift for distant atmosphere (increases with horizon proximity)
    float horizonFactor   = 1.0 - abs(rayDirection.y);  // More effect near horizon
    vec3  atmosphericTint = vec3(0.85, 0.92, 1.0);      // Subtle blue tint
    finalColor            = mix(finalColor, finalColor * atmosphericTint, horizonFactor * 0.15 * phase);
  }

  // === FOG/DUST VOLUMETRICS ===
  // Fog/dust over sky & clouds is applied downstream by the unified fog pass
  // (fog_raymarch.comp.hlsl), which marches sky/miss pixels too -- to the far
  // plane, or to the cloud endpoint carried in texCoord.y below. The miss shader
  // therefore returns the *un-fogged* sky+cloud color here; marching fog in
  // both places would double-fog cloud pixels.

  // Apply skylight flag - disable all sky/environment lighting if turned off
  if(pc.useSkylight == 0)
  {
    finalColor = vec3(0.0f, 0.0f, 0.0f);
  }

  // Primary-miss outputs for the rgen. Sky depth is pinned to the camera far
  // plane: a 1e30 / cloud-distance mix is numerically unstable for DLSS-G
  // (massive depth gradient at silhouettes plus per-pixel flicker as the cloud
  // branch toggles), and clouds are only a color effect for the FG inputs.
  payload.hitState.texCoord.x = FRAME_INFO.farPlane;
  // Cloud entry distance, 0 when no cloud passed the gate above.
  payload.hitState.texCoord.y = atmosphereDistance;
  // Cloud opacity through the otherwise-unused miss hitT.
  payload.hitState.hitT = cloudOpacity;
  payload.hitState.pos  = finalColor;
}
