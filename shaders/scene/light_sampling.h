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

// Light sampling utilities using a spatial grid.
//
// Consumed by raytrace_beauty_gi.rgen.hlsl (next-event estimation of the
// local lights); the fog march has its own consumer of the same grid in
// renderer/froxel_sampling.h. The spatial grid is rebuilt every frame by
// shaders/scene/scene_update_light_grid.comp.hlsl; every side looks cells up
// through light_shaderio.h::getLightGridCell().
#ifndef LIGHT_SAMPLING_H
#define LIGHT_SAMPLING_H

#include "renderer/render_shaderio.h"
#include "scene/light_shaderio.h"
#include "shaderio_core.h"
#include "nvpro/random.h"
#include "nvpro/pbr_mat_struct.h"

vec3 sampleVisibleDisk(vec3 rayOrigin, vec3 sphereCenter, float radius, inout uint32_t seed)
{
  vec3  toCenter = sphereCenter - rayOrigin;
  float dist2    = dot(toCenter, toCenter);
  float invDist  = inversesqrt(dist2);
  vec3  dir      = toCenter * invDist;

  // The sphere's silhouette as seen from rayOrigin: a disk of radius R cos(theta)
  // centered R sin(theta) in front of the center, with sin(theta) = R / d.
  float sinTheta = radius * invDist;
  // Inside (or on) the sphere there is no silhouette: light from its center.
  if(sinTheta >= 1.0)
    return sphereCenter;
  float cosTheta   = sqrt(max(0.0, 1.0 - sinTheta * sinTheta));
  float diskRadius = radius * cosTheta;

  // Orthonormal basis
  vec3 tangent   = normalize(abs(dir.x) > 0.99 ? vec3(0, 1, 0) : cross(dir, vec3(1, 0, 0)));
  vec3 bitangent = cross(dir, tangent);

  // Uniform disk sample
  float u      = rand(seed);
  float v      = rand(seed);
  float r      = diskRadius * sqrt(u);
  float phi    = 2.0 * M_PI * v;
  vec3  offset = r * (cos(phi) * tangent + sin(phi) * bitangent);

  // Uniform point on the silhouette disk
  return sphereCenter - radius * dir * sinTheta + offset;
}

// Next-event estimation of the local lights: `sampleCount` independent picks in
// the point's own grid cell, each with its own disk point and shadow ray,
// weighted by 1/p of the uniform pick and SUMMED into `lightContribution`. The
// caller divides by the expected number of picks (its shadow-ray budget times
// the local-light technique probability), so every pick must count: one that is
// back-facing, outside the cone, negligible or shadowed adds zero and is not
// retried, or the estimate would be biased toward lit directions.
void sampleGridLightsWithBudget(vec3           P,
                                vec3           N,
                                uint32_t       surfaceFlags,
                                vec3           V,
                                PbrMaterial    mat,
                                inout uint32_t seed,
                                inout vec3     lightContribution,
                                uint32_t       sampleCount
#ifdef USE_SIMPLE_GLTF_MATERIAL
                                ,
                                bool  allowBacklight,
                                vec3  backlightTint,
                                float backlightStrength
#endif
)
{
  if(LIGHT_GRID_CONFIG.lightCount == 0u || LIGHT_GRID_CONFIG.cellOffsets == 0 || LIGHT_GRID_CONFIG.lights == 0 || sampleCount == 0u)
    return;

  // Only the point's own cell is scanned. The grid build registers every light
  // into the 3x3 block around its home cell (scene_update_light_grid.comp.hlsl
  // minRegistrationRadius) and cells are 100 m while no static light reaches
  // past ~30 m, so every light that can contribute here is already in THIS
  // cell's list -- scanning neighbors would only find the SAME light again.
  // That would be energy from nothing: the 1/p weight below is only unbiased
  // when a light appears in exactly one visited cell.
  uvec2    cellCoord       = getLightGridCell(P.xz, LIGHT_GRID_CONFIG.terrainSize, LIGHT_GRID_CONFIG.gridResolution);
  uint32_t cellIdx         = cellCoord.y * LIGHT_GRID_CONFIG.gridResolution.x + cellCoord.x;
  uint32_t startIdx        = SHIO_LOAD(uint32_tBuffer, LIGHT_GRID_CONFIG.cellOffsets, cellIdx);
  uint32_t numLightsInCell = SHIO_LOAD(uint32_tBuffer, LIGHT_GRID_CONFIG.cellCounters, cellIdx);
  if(numLightsInCell == 0u)
    return;

  // Monte Carlo weight of a uniform pick among the cell's lights (1 / p).
  const float mcWeight = float(numLightsInCell);

  for(uint32_t sampleIdx = 0u; sampleIdx < sampleCount; sampleIdx++)
  {
    uint32_t idx      = startIdx + min(uint32_t(rand(seed) * float(numLightsInCell)), numLightsInCell - 1u);
    uint32_t lightIdx = SHIO_LOAD(uint32_tBuffer, LIGHT_GRID_CONFIG.indices, idx);

    LightRenderData light = SHIO_LOAD(LightRenderDataBuffer, LIGHT_GRID_CONFIG.lights, lightIdx);

    vec3 lightPos = getLightPosition(light);
    // sphereSize is the drawn ball's diameter (light_geometry_write_instances
    // scales a 0.5 m-radius ball by it).
    float lightSphereRadius = 0.5 * getLightSphereSize(light);

    lightPos = sampleVisibleDisk(P, lightPos, lightSphereRadius, seed);

    vec3  lightColor = getLightColor(light);
    float intensity  = getLightIntensity(light);

    vec3  toLight   = lightPos - P;
    float lightDist = length(toLight);

    // Inverse-square attenuation, smoothly windowed to zero at the light's
    // effective range (the same range the light grid uses to decide which
    // cells the light reaches) by lightRangeWindow (light_shaderio.h, shared
    // with the fog halos). Near the light the window is ~1, so the core
    // brightness is unchanged.
    float distSq      = max(lightDist * lightDist, lightSphereRadius * lightSphereRadius);
    float attenuation = lightRangeWindow(distSq, lightEffectiveRange(light)) / distSq;

    // No coarse pre-cull: a fixed intensity*attenuation threshold would clip the
    // windowed falloff while still bright. The contribution gate below (luminance
    // >= 1e-4, which also skips the shadow ray) lets the light fade smoothly to black.

    vec3  lightDir     = toLight / lightDist;
    float NdotL        = dot(lightDir, N);
    bool  useBacklight = false;
    if(NdotL <= 0.0f)
    {
#ifdef USE_SIMPLE_GLTF_MATERIAL
      if(allowBacklight)
      {
        float backNdotL = dot(lightDir, -N);
        if(backNdotL > 0.0f)
        {
          NdotL        = backNdotL;
          useBacklight = true;
        }
        else
        {
          continue;
        }
      }
      else
#endif
      {
        continue;
      }
    }

    // Spotlight cone (1 for point lights), shared with the fog halos.
    float coneFalloff = lightSpotConeFalloff(light, lightDir);
    if(coneFalloff < 0.001f)
      continue;

    intensity *= coneFalloff;

    vec3 lightRadiance = lightColor * intensity * attenuation;

    // Evaluate the unshadowed contribution before the shadow ray: the BSDF
    // is pure ALU while the visibility ray is a full traversal, so samples
    // whose contribution is negligible skip the ray entirely.
    vec3 currentLightContribution;
#ifdef USE_SIMPLE_GLTF_MATERIAL
    if(useBacklight)
    {
      float NdotL_back         = max(dot(lightDir, -vec3(mat.N)), 0.0);
      float scatter            = mix(0.25, 1.0, pow(NdotL_back, 1.5));
      vec3  transmittedColor   = vec3(mat.baseColor) * backlightTint;
      // Occluded like the BSDF branch below (evaluateBsdf applies mat.occlusion).
      currentLightContribution = transmittedColor * scatter * lightRadiance * backlightStrength * float(mat.occlusion) * mcWeight;
    }
    else
#endif
    {
      float bsdfPdf;
      vec3  bsdfValue = evaluateBsdf(V, lightDir, mat, bsdfPdf);
      // evaluateBsdf already includes the N.L cosine; multiplying by NdotL
      // again would double-count it (worst at grazing angles). NdotL above
      // only serves as the hemisphere gate.
      currentLightContribution = bsdfValue * lightRadiance * mcWeight;
    }

    if(luminance601(currentLightContribution) >= 1e-4 && shadowRayVisibleSurface(P, N, surfaceFlags, lightDir, lightDist))
    {
      lightContribution += currentLightContribution;
    }
  }
}

#endif  // LIGHT_SAMPLING_H
