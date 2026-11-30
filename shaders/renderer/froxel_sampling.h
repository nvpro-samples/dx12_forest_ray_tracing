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

// Volumetric sampling helpers for the fog march (fog_raymarch.comp.hlsl and the
// fog_common.h integrator it includes) and froxel_volumetrics.comp.hlsl:
// terrain height, wind and dust lookups and local-light inscatter.
#ifndef FROXEL_SAMPLING_H
#define FROXEL_SAMPLING_H

#include "renderer/froxel_shaderio.h"
#include "scene/light_shaderio.h"  // light grid, LightRenderData and the shared range / cone falloffs

// Visibility of a local light from a fog sample. Defaults to "fully visible" so
// the header compiles without a ray query in scope; the fog pass overrides it
// with a real shadow ray query.
#ifndef FROXEL_LOCAL_LIGHT_VISIBLE
#define FROXEL_LOCAL_LIGHT_VISIBLE(_pos, _dir, _tmax) true
#endif

// Heightmap access for sampleTerrainHeightForDust(). The including shader
// supplies a macro that expands to the HEAP_TEX_SAMPLE_2D fetch of its own
// heightmap slot pair (fog_raymarch.comp.hlsl). The default keeps the header
// compilable on its own.
#ifndef FROXEL_SAMPLE_HEIGHTMAP_FOR_DUST
#define FROXEL_SAMPLE_HEIGHTMAP_FOR_DUST(_uv) vec4(0.0, 0.0, 0.0, 0.0)
#endif

// Sample terrain height at a world XZ position
// Returns a very negative value if out of bounds
float sampleTerrainHeightForDust(vec2 worldPosXZ, FroxelConfig config)
{
  const float OUT_OF_BOUNDS = -1e9;

  if(config.terrainSize.x <= 0.0)
    return OUT_OF_BOUNDS;

  // Convert world position to terrain UV [0,1]
  vec2 terrainUV = (worldPosXZ + config.terrainSize * 0.5) / config.terrainSize;

  // Check bounds
  if(terrainUV.x < 0.0 || terrainUV.x > 1.0 || terrainUV.y < 0.0 || terrainUV.y > 1.0)
    return OUT_OF_BOUNDS;

  // Sample heightmap and scale by terrain height scale
  float normalizedHeight = FROXEL_SAMPLE_HEIGHTMAP_FOR_DUST(terrainUV).r;
  return normalizedHeight * config.terrainHeightScale;
}

// Sample wind velocity at a world XZ position from the air velocity buffer.
vec2 sampleWindVelocityForDust(vec2 worldPosXZ, FroxelConfig config)
{
  if(config.sceneBuffer == 0 || config.windResolution.x == 0u || config.windResolution.y == 0u)
    return vec2(0.0, 0.0);

  Scene scene = SHIO_FIELD_LOAD(SceneBuffer, config.sceneBuffer);
  if(scene.airVelocity == 0)
    return vec2(0.0, 0.0);

  uvec4 idx;
  vec2  frac;
  windGridFootprint(worldPosXZ, config.windGridSize, config.windResolution, false, idx, frac);
  return windGridSampleVelocityXZ(scene.airVelocity, idx, frac);
}

// Sample simulated dust density (kicked up by wind, advects, settles).
float sampleDustDensityFromSim(vec2 worldPosXZ, FroxelConfig config)
{
  if(config.sceneBuffer == 0 || config.windResolution.x == 0u || config.windResolution.y == 0u)
    return 0.0;

  Scene scene = SHIO_FIELD_LOAD(SceneBuffer, config.sceneBuffer);
  if(scene.airDustDensity == 0)
    return 0.0;

  uvec4 idx;
  vec2  frac;
  windGridFootprint(worldPosXZ, config.windGridSize, config.windResolution, false, idx, frac);
  return windGridSampleScalar(scene.airDustDensity, idx, frac);
}

// =============================================================================
// Direct light sampling for primary ray volumetrics (no froxel banding)
// =============================================================================

// Mean of a light's inverse-square falloff over the stretch of the view ray that
// one march step stands for, in closed form.
//
// `stepBounds` is [a, b] in meters along `rayDir`, measured RELATIVE to worldPos,
// so the step covers worldPos + rayDir*t for t in [a, b] with a <= 0 <= b. A
// degenerate (zero-length) interval returns the point value 1 / d^2.
//
//   |worldPos + rayDir*t - lightPos|^2 = (t - tc)^2 + h^2
// with tc the light's projection onto the ray and h its perpendicular distance,
// so the mean over the step is closed form:
//   (1/(b-a)) * INTEGRAL_a^b dt / ((t - tc)^2 + h^2)
//     = [atan((b - tc)/h) - atan((a - tc)/h)] / (h * (b - a)).
//
// WHY this is not a micro-optimization. The march's steps are METERS long right
// where the light is, and 1/d^2 varies by orders of magnitude across such a step.
// Point-sampling it lets one jittered sample decide the whole step; the steps are
// geometric, so their contributions decay as 1/t and the INNERMOST step dominates
// the entire ray; and the jitter is re-rolled per pixel per frame. Net effect: a
// single random number per pixel sets the brightness of the whole lit fog volume,
// every frame. That is the heavy grain a bright spotlight's fog shows at night,
// and it is precisely what DLSS-RR stops hiding the moment the camera or the
// light moves and its history is reprojected or rejected. It is a property of the
// LIGHT's falloff, not of the density noise or of the visibility ray.
//
// h is floored at minDist, the bound the point form puts on the full distance,
// because a ray passing exactly through a light would otherwise integrate to
// infinity.
float inverseSquareOverStep(vec3 toLight, vec3 rayDir, vec2 stepBounds, float minDist)
{
  float tc   = dot(toLight, rayDir);
  float h2   = max(dot(toLight, toLight) - tc * tc, 0.0);
  float h    = sqrt(max(h2, minDist * minDist));
  float invH = 1.0 / h;

  float len = stepBounds.y - stepBounds.x;
  if(len < 1e-4)
    return 1.0 / (tc * tc + h * h);

  return invH * (atan((stepBounds.y - tc) * invH) - atan((stepBounds.x - tc) * invH)) / len;
}

// Inscattered radiance at worldPos from the local lights registered in the
// light-grid cell that contains it (halos, god rays).
//
// `stepBounds` gives the extent of the march step this call stands for, along
// `viewDir` and relative to `worldPos` (see inverseSquareOverStep). Callers that
// want a point evaluation pass vec2(0.0, 0.0) via the shorter overload.
vec3 sampleDirectLightContribution(vec3 worldPos, vec3 viewDir, FroxelConfig config, inout float cachedVisibility, bool updateVisibility, vec2 stepBounds)
{
  vec3 totalContrib     = vec3(0.0, 0.0, 0.0);
  bool visibilityTraced = false;

  if(config.lightGridConfigAddress == 0)
    return totalContrib;

  // Read light grid config
  LightGridRenderData lgc = SHIO_LOAD(LightGridRenderDataBuffer, config.lightGridConfigAddress, 0u);

  if(lgc.lightCount == 0u)
    return totalContrib;

  if(lgc.lights == 0 || lgc.cellOffsets == 0 || lgc.cellCounters == 0 || lgc.indices == 0)
    return totalContrib;

  // The cell for this world position, through the one mapping the grid build
  // and the surface path use (light_shaderio.h), so a light the build registers
  // at the terrain's edge is found from the same fog samples the surface sees it
  // from: a position off the terrain clamps to the border cell, as everywhere
  // else, instead of being skipped.
  //
  // Scan ONLY this cell -- same reason as the surface path (light_sampling.h):
  // the grid registers every light into at least the 3x3 block around its home
  // cell, and further along its reach when that exceeds one cell, so this cell
  // already lists every light that can matter. Visiting neighbors would re-find
  // the SAME light and add its inscatter once per cell it is registered in.
  uvec2 cell = getLightGridCell(worldPos.xz, lgc.terrainSize, lgc.gridResolution);

  uint32_t cellIdx   = cell.y * lgc.gridResolution.x + cell.x;
  uint32_t startIdx  = SHIO_LOAD(uint32_tBuffer, lgc.cellOffsets, cellIdx);
  uint32_t numLights = SHIO_LOAD(uint32_tBuffer, lgc.cellCounters, cellIdx);

  if(numLights == 0u)
    return totalContrib;

  // Evaluate EVERY light in the cell, deterministically. Picking one at
  // random and multiplying by numLights would be unbiased in expectation
  // but a 1-in-N spike train per pixel per frame, which reads as heavy
  // salt-and-pepper in the fog. A deterministic sum is exact (zero
  // variance) and cheap: the reach cull below rejects out-of-range lights
  // after one distance test, and with the single-cell scan the list is
  // short. Bounded so a pathological cluster cannot stall the march.
  const uint32_t kMaxFogLightsPerCell = 32u;
  uint32_t       lightCountToVisit    = min(numLights, kMaxFogLightsPerCell);
  for(uint32_t li = 0u; li < lightCountToVisit; li++)
  {
    uint32_t        lightIdx = SHIO_LOAD(uint32_tBuffer, lgc.indices, startIdx + li);
    LightRenderData light    = SHIO_LOAD(LightRenderDataBuffer, lgc.lights, lightIdx);

    vec3  lightPos   = getLightPosition(light);
    vec3  lightColor = getLightColor(light);
    float intensity  = getLightIntensity(light);
    float sphereSize = getLightSphereSize(light);

    // Fog-halo reach = the light's PHYSICAL reach, identical to the surface
    // path (lightEffectiveRange). An inflated reach (say 80 m, to force a
    // visible halo) lets a near-camera light veil the distance: the player
    // flashlight and nearby stones sit next to the eye, so a long reach
    // deposits their glow along the near segment of EVERY view ray --
    // including rays toward pitch-black distant hills -- and since that glow
    // is generated near the camera its brightness does not fall off with
    // the hill's distance. Fog scattering may only carry light that
    // physically reaches that parcel of air, so the glow is a local pool at
    // the light and contributes ~0 far away.
    // Culled on the step's CLOSEST APPROACH, not on one point inside it: a
    // step that passes through the light's reach must not be dropped because
    // the jitter happened to put its sample at the far end.
    float minDist         = max(0.5 * sphereSize, 0.5);  // sphereSize is the drawn ball's diameter
    float effectiveRadius = lightEffectiveRange(light);
    float tcStep          = dot(lightPos - worldPos, viewDir);
    float tClosest        = clamp(tcStep, stepBounds.x, stepBounds.y);
    float closestDist     = length(lightPos - (worldPos + viewDir * tClosest));
    if(closestDist > effectiveRadius)
      continue;

    // Sub-step a step that passes close to the light: the spot cone and phase
    // lobe turn with the direction to the light, and a single jittered sample
    // in a long step near a mounted spotlight decides the whole ray's
    // inscatter, which shows as heavy grain. Fixed (unjittered) sub-positions,
    // two per closest-approach distance of step length, capped at 12 for cost;
    // steps short relative to their distance to the light keep one sample.
    float   stepLen  = max(stepBounds.y - stepBounds.x, 0.0);
    int32_t subSteps = 1;
    if(stepLen > 0.0)
      subSteps = int32_t(clamp(ceil(stepLen / max(0.5 * closestDist, minDist)), 1.0, 12.0));
    float invSub = 1.0 / float(subSteps);

    for(int32_t sub = 0; sub < subSteps; sub++)
    {
      float subA    = mix(stepBounds.x, stepBounds.y, float(sub) * invSub);
      float subB    = mix(stepBounds.x, stepBounds.y, float(sub + 1) * invSub);
      vec3  evalPos = worldPos + viewDir * (0.5 * (subA + subB));

      vec3  toLight   = lightPos - evalPos;
      float lightDist = length(toLight);
      vec3  lightDir  = toLight / max(lightDist, 0.001);

      if(lightDist > effectiveRadius)
        continue;

      // Inverse-square falloff, INTEGRATED across the sub-interval rather than
      // read at a point inside it (see inverseSquareOverStep), then weighted by
      // the sub-interval's share of the step so the sum is the step's mean.
      float attenuation = inverseSquareOverStep(lightPos - worldPos, viewDir, vec2(subA, subB), minDist) * invSub;

      // Windowed falloff -- the same smooth cutoff the surface path uses
      // (lightRangeWindow, light_shaderio.h: (1 - (d/R)^4)^2), so the fog glow
      // and the lit surface agree and both reach exactly 0 at R instead of
      // ending on a hard edge. A smoothstep(0.5R, R) window would hold the
      // glow at full brightness out to half the radius and broaden the
      // near-camera pool.
      attenuation *= lightRangeWindow(lightDist * lightDist, effectiveRadius);

      // Fog attenuation: light traveling through fog gets attenuated
      // Use approximate fog density along light path
      float fogExtinction = config.fogDensity * (config.fogScattering + config.fogAbsorption);
      float fogAttenuation = exp(-fogExtinction * lightDist * 0.5);  // Half because light doesn't travel full distance in dense fog
      attenuation *= fogAttenuation;

      vec3 radiance = lightColor * intensity * attenuation;

      // Spotlight cone -- the surface path's edge (lightSpotConeFalloff,
      // light_shaderio.h), so the beam's glow ends where the lit surface does.
      float coneFalloff = lightSpotConeFalloff(light, lightDir);
      if(coneFalloff < 0.001)
        continue;

      radiance *= coneFalloff;

      // Phase function -- dual-lobe Henyey-Greenstein. Fog/mist is strongly
      // FORWARD-scattering (Mie, g ~ 0.75), so placed lights (stones/torches)
      // glow forward when you look toward them through the fog. But a real
      // flashlight/headlight beam is visible precisely via BACK-scatter: the
      // handheld light is camera-colocated, so a fog sample in its beam has the
      // light behind it and cosTheta = dot(viewDir, lightDir) ~ -1. A single
      // forward lobe gives HG(-1, 0.75) ~ 0.0065 and the beam vanishes
      // entirely. The weaker back lobe raises HG(-1) to ~0.058 -- still below
      // a near-isotropic veil (~0.08 at g = 0.05), so it cannot wash the
      // forward view -- while the forward lobe stays dominant (HG(+1) ~ 1.68)
      // for stone halos.
      const float kFogForwardAnisotropy = 0.75;
      const float kFogBackAnisotropy    = 0.3;
      const float kFogBackWeight        = 0.25;
      float       cosTheta              = dot(viewDir, lightDir);
      float       phase                 = (1.0 - kFogBackWeight) * henyeyGreenstein(cosTheta, kFogForwardAnisotropy)
                                          + kFogBackWeight * henyeyGreenstein(cosTheta, -kFogBackAnisotropy);

      // Shadowed inscatter. Without it the light glows EVERY parcel of fog
      // inside its radius, including fog behind trunks, foliage and terrain
      // that it physically cannot reach, inflating the glow ball far past the
      // volume that is really lit (and that oversized ball is what veils the
      // distance). Visibility is traced like the sun term's, but re-traced
      // only every Nth march step and low-passed (the same amortization the
      // sun shafts use), and at most ONCE per call: the deterministic loop
      // above can visit many lights, and a ray query per light per step would
      // be ruinous. Between updates the cached fraction is reused, while the
      // light's attenuation/reach is still evaluated per step, so the glow
      // cannot leak past its bounded reach. A negative cache has no trace yet:
      // it is traced now and seeded with the first sample, as the sun's is.
      if((updateVisibility || cachedVisibility < 0.0) && !visibilityTraced)
      {
        // Traced from evalPos, the same point the direction and distance above
        // were measured at -- an origin and a direction taken from two different
        // points of the step do not describe any ray to the light.
        float sampledVis = FROXEL_LOCAL_LIGHT_VISIBLE(evalPos, lightDir, max(lightDist - 0.1, 0.01)) ? 1.0 : 0.0;
        cachedVisibility = cachedVisibility < 0.0 ? sampledVis : mix(cachedVisibility, sampledVis, 0.5);
        visibilityTraced = true;
      }

      // No 1/pdf reweight: this is an exact sum over the cell's lights.
      totalContrib += radiance * phase * cachedVisibility;
    }  // sub-interval
  }  // light

  // Sum over the cell's lights, clamped to suppress fireflies.
  return min(totalContrib, vec3(50.0, 50.0, 50.0));
}

// Unshadowed point-evaluation overload: no visibility cache to thread through,
// and no step extent, so the falloff degenerates to 1/d^2.
vec3 sampleDirectLightContribution(vec3 worldPos, vec3 viewDir, FroxelConfig config)
{
  float fullyVisible = 1.0;
  return sampleDirectLightContribution(worldPos, viewDir, config, fullyVisible, false, vec2(0.0, 0.0));
}

#endif  // FROXEL_SAMPLING_H
