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

/*
 * Froxel volumetrics compute shader: a fog/dust density -> transmittance field
 * over the view frustum, sampled by compositing.comp.hlsl to size the post-DLSS
 * visibility blur.
 *
 * Two-pass dispatch (selected by push-constant passId) before the RT passes,
 * in frames where fog contributes extinction:
 *
 *   passId == 0  Extinction: for each froxel, evaluate the fog + dust density
 *                (fog_common.h::fogMediumDensity, the same model the fog march
 *                renders; or the wind-speed overlay layer) and store the
 *                extinction coefficient sigmaT in alpha. RGB is written as
 *                zero: fog COLOR comes from the fog_raymarch pass
 *                (fog_common.h::fogIntegrate), not from this volume.
 *
 *   passId == 1  Integration: integrate transmittance front-to-back along each
 *                froxel column, with optional temporal blending against the
 *                previous frame's volume.
 *
 * Output 3D texture (rgba16f):
 *   RGB = 0 (unused).
 *   A   = transmittance from the camera to the froxel.
 */
#include "renderer/render_shaderio.h"
#include "shaderio_core.h"
#include "renderer/froxel_shaderio.h"
#include "heap_resources.h"

// Heap-only pipeline: every resource (froxel-config buffer, 3D noise / terrain
// heightmap textures, froxel-data + depth storage, previous froxel data) is
// reached through an address or a heap slot carried by FroxelComputePushConstant
// (shaders/renderer/render_shaderio.h).
PUSH_DATA(FroxelComputePushConstant, pc);

// The froxel config, loaded from its pushed address at each use (the compiler
// fetches only the fields a site reads).
#define FROXEL_CONFIG addrLoad<FroxelConfig>(pc.froxelConfigAddress)

// The fog / dust density model and the terrain / dust-simulation lookups it
// rests on are the fog march's own (fog_common.h, froxel_sampling.h), and its
// noise reconstruction is the clouds' (texture_noise.h), so this volume's
// extinction cannot drift from the fog the image shows. The headers read their
// textures through macros bound here to this kernel's heap slots.
// The kernel has no sky, ray-query or light-halo context, so it takes the
// density model alone (FOG_COMMON_DENSITY_ONLY skips the integrator).
#define FROXEL_SAMPLE_HEIGHTMAP_FOR_DUST(_uv) HEAP_TEX_SAMPLE_2D(pc.heightMapTexSlot, pc.heightMapSamplerSlot, _uv)
#define TEXTURE_NOISE_SAMPLE(_uvw) HEAP_TEX_SAMPLE_3D(pc.noiseTextureTexSlot, pc.noiseTextureSamplerSlot, _uvw)
#define FOG_COMMON_DENSITY_ONLY
#include "renderer/froxel_sampling.h"
#include "renderer/fog_common.h"

// Pass 0: extinction. For each froxel, evaluate the fog / dust density (or the
// wind-overlay layer) and store the extinction coefficient sigmaT.
void extinctionPass(uvec3 froxelIdx)
{
  if(any(froxelIdx >= FROXEL_CONFIG.gridResolution))
    return;

  // Early-out if fog is disabled or no density (but NOT if wind overlay is enabled)
  bool noFogDensity =
      FROXEL_CONFIG.fogEnabled == 0u
      || (FROXEL_CONFIG.fogDensity < 0.0001 && FROXEL_CONFIG.heightFogDensity < 0.0001 && FROXEL_CONFIG.dustDensity < 0.0001);
  if(noFogDensity && FROXEL_CONFIG.windSpeedOverlay == 0u)
  {
    HEAP_IMG_STORE_RW_3D(heapStorageImages3D_rgba16f, pc.froxelDataImageSlot, ivec3(froxelIdx), vec4(0.0, 0.0, 0.0, 0.0));
    return;
  }

  // Screen position at froxel center (no jitter to reduce flickering)
  vec2 screenPosBase = (vec2(froxelIdx.xy) + 0.5) * float(FROXEL_CONFIG.froxelTileSize);
  vec2 uv            = screenPosBase / FROXEL_CONFIG.screenSize;
  vec2 ndc           = uv * 2.0 - 1.0;
  vec4 clipSpace     = mulMV(FROXEL_CONFIG.invProjMatrix, vec4(ndc, 1.0, 1.0));
  vec3 viewSpace     = clipSpace.xyz / clipSpace.w;
  vec3 cameraPos     = FROXEL_CONFIG.invViewMatrix.c[3].xyz;
  vec3 rayDir        = normalize(mulMV(FROXEL_CONFIG.invViewMatrix, vec4(viewSpace, 0.0)).xyz);

  // Depth at slice center
  vec2 sliceBounds =
      getSliceDepthBounds(froxelIdx.z, FROXEL_CONFIG.nearPlane, FROXEL_CONFIG.farPlane, FROXEL_CONFIG.gridResolution.z);
  float depth = mix(sliceBounds.x, sliceBounds.y, 0.5);

  vec3 worldPos = cameraPos + rayDir * depth;

  float density = 0.0;
  if(FROXEL_CONFIG.windSpeedOverlay == 0u)
  {
    // Fog + dust from the shared density model, one fixed sample per froxel
    // (no dust-lookup dither: froxel sample positions are deliberately
    // unjittered, see screenPosBase above).
    float terrainH = sampleTerrainHeightForDust(worldPos.xz, FROXEL_CONFIG);
    float dustFrac;
    density = fogMediumDensity(worldPos, terrainH, vec2(0.0, 0.0), dustFrac);
  }
  else
  {
    // === Wind Speed Overlay Mode ===
    // The overlay layer's density stands in for the fog / dust (its false color
    // is produced by fog_common.h). Use the MINIMUM depth within the froxel tile
    // to find the closest surface (handles slopes correctly).
    ivec2 depthSize = HEAP_IMG_SIZE_RW(heapStorageImages2D_r32f, pc.depthImageSlot);
    float tileSize  = float(FROXEL_CONFIG.froxelTileSize);
    vec2  tileBase  = vec2(froxelIdx.xy) * tileSize;

    // Find minimum depth within the froxel tile using 4x4 grid samples
    // More samples = more accurate but more flickering; fewer = more stable but less accurate
    float minSceneDepth   = FROXEL_CONFIG.farPlane;
    bool  foundValidDepth = false;

    // Sample 4x4 grid within the tile (16 samples, good balance)
    for(int32_t sy = 0; sy < 4; sy++)
    {
      for(int32_t sx = 0; sx < 4; sx++)
      {
        vec2  samplePos  = tileBase + (vec2(float(sx), float(sy)) + 0.5) * tileSize * 0.25;
        ivec2 depthCoord = clamp(ivec2(samplePos), ivec2(0, 0), depthSize - ivec2(1, 1));

        float sampleDepth = heapImageLoad2D_r(pc.depthImageSlot, depthCoord);
        // The hardware guide holds clip z / w: turn it into the distance along
        // the ray the slice bounds are measured in (a miss lands past farPlane).
        if(FROXEL_CONFIG.depthIsHardware != 0u)
        {
          vec2 sampleNdc  = (vec2(depthCoord) + 0.5) / vec2(depthSize) * 2.0 - 1.0;
          vec4 viewPoint  = mulMV(FROXEL_CONFIG.invProjMatrix, vec4(sampleNdc, sampleDepth, 1.0));
          sampleDepth     = (viewPoint.w > 0.0) ? length(viewPoint.xyz / viewPoint.w) : FROXEL_CONFIG.farPlane;
        }

        if(sampleDepth > 0.0 && sampleDepth < FROXEL_CONFIG.farPlane * 0.99)
        {
          minSceneDepth   = min(minSceneDepth, sampleDepth);
          foundValidDepth = true;
        }
      }
    }

    if(!foundValidDepth)
    {
      density = 0.0;
    }
    else
    {
      // Fog layer extends from surface to surface + thickness (in depth)
      float layerThickness = FROXEL_CONFIG.windOverlayHeight;
      float fogNear        = minSceneDepth;                   // Fog starts at surface
      float fogFar         = minSceneDepth + layerThickness;  // Fog ends at surface + thickness

      // Froxel slice bounds
      float sliceNear = sliceBounds.x;
      float sliceFar  = sliceBounds.y;

      // Compute overlap between fog layer and froxel slice
      float overlapNear = max(fogNear, sliceNear);
      float overlapFar  = min(fogFar, sliceFar);
      float overlap     = max(0.0, overlapFar - overlapNear);

      // Density = fraction of the slice inside the fog layer; coverage under
      // 0.4% counts as none.
      float sliceThickness = sliceFar - sliceNear;
      float coverage       = overlap / sliceThickness;
      density              = (coverage > 0.004) ? coverage : 0.0;
    }
  }

  // Extinction coefficient sigmaT. For the wind overlay the coefficients are
  // floored so the layer stays visible whatever the fog settings.
  float overlayScattering =
      (FROXEL_CONFIG.windSpeedOverlay != 0u) ? max(FROXEL_CONFIG.fogScattering, 0.5) : FROXEL_CONFIG.fogScattering;
  float overlayAbsorption =
      (FROXEL_CONFIG.windSpeedOverlay != 0u) ? max(FROXEL_CONFIG.fogAbsorption, 0.1) : FROXEL_CONFIG.fogAbsorption;
  float sigmaT = density * (overlayScattering + overlayAbsorption);

  // Store per-froxel data for the integration pass: RGB = 0 (unused --
  // compositing reads only the integrated .a to size the visibility blur, and
  // fog color comes from fog_raymarch), A = extinction coefficient sigmaT.
  HEAP_IMG_STORE_RW_3D(heapStorageImages3D_rgba16f, pc.froxelDataImageSlot, ivec3(froxelIdx), vec4(0.0, 0.0, 0.0, sigmaT));
}

// Pass 1: integrate transmittance front-to-back along each froxel column.
void integrationPass(uvec3 froxelIdx)
{
  // Only process X/Y coordinates, we'll iterate through Z
  if(froxelIdx.x >= FROXEL_CONFIG.gridResolution.x || froxelIdx.y >= FROXEL_CONFIG.gridResolution.y)
    return;

  // Early-out if fog is disabled AND wind overlay is disabled - write identity (no fog effect)
  if(FROXEL_CONFIG.fogEnabled == 0u && FROXEL_CONFIG.windSpeedOverlay == 0u)
  {
    for(uint32_t z = 0; z < FROXEL_CONFIG.gridResolution.z; z++)
    {
      HEAP_IMG_STORE_RW_3D(heapStorageImages3D_rgba16f, pc.froxelDataImageSlot, ivec3(froxelIdx.x, froxelIdx.y, z),
                        vec4(0.0, 0.0, 0.0, 1.0));
    }
    return;
  }

  // Each column invocation owns every Z slice of froxel (x,y). Within the
  // integration loop below, iteration z reads and writes only slice z of the
  // current image (temporal history comes from a *separate* prev-frame
  // sampler), and the loop runs strictly front-to-back, so no slice is ever
  // re-read after being written. That lets us load each slice's injected data
  // inline instead of pre-staging every slice into a dynamically-indexed local
  // array, which the compiler would spill to local memory and hurt occupancy.
  uint32_t numSlices = min(FROXEL_CONFIG.gridResolution.z, uint32_t(FROXEL_DEPTH_SLICES));

  // Pre-compute UV coordinates for temporal sampling
  vec2  froxelUV      = (vec2(froxelIdx.xy) + 0.5) / vec2(FROXEL_CONFIG.gridResolution.xy);
  float invGridZ      = 1.0 / float(FROXEL_CONFIG.gridResolution.z);
  float temporalBlend = FROXEL_CONFIG.temporalBlend;

  // The extinction pass writes RGB = 0, so only transmittance accumulates.
  float accumulatedTransmittance = 1.0;

  for(uint32_t z = 0; z < numSlices; z++)
  {
    float extinction =
        HEAP_IMG_LOAD_RW_3D(heapStorageImages3D_rgba16f, pc.froxelDataImageSlot, ivec3(froxelIdx.x, froxelIdx.y, z)).a;

    vec2 sliceBounds =
        getSliceDepthBounds(z, FROXEL_CONFIG.nearPlane, FROXEL_CONFIG.farPlane, FROXEL_CONFIG.gridResolution.z);
    float sliceThickness = sliceBounds.y - sliceBounds.x;

    // Beer's law transmittance
    accumulatedTransmittance *= exp(-extinction * sliceThickness);

    vec4 currentData = vec4(0.0, 0.0, 0.0, accumulatedTransmittance);

    // Temporal blending with strict validation
    if(temporalBlend > 0.001 && pc.frameIndex > 0u)
    {
      // Texel centers, so the lookup stays inside the volume.
      vec3 sampleUV = vec3(froxelUV, (float(z) + 0.5) * invGridZ);

      vec4 historyData = HEAP_TEX_SAMPLE_3D(pc.froxelDataPrevTexSlot, pc.froxelDataPrevSamplerSlot, sampleUV);

      // Reject NaN / Inf and transmittance outside [0, 1] (RGB is always 0).
      bool validHistory = !any(isnan(historyData)) && !any(isinf(historyData)) && historyData.a >= 0.0
                          && historyData.a <= 1.0;

      if(validHistory)
      {
        float diff  = abs(currentData.a - historyData.a);
        float blend = temporalBlend * (1.0 - smoothstep(0.02, 0.2, diff));
        currentData = mix(currentData, historyData, blend);
      }
    }

    HEAP_IMG_STORE_RW_3D(heapStorageImages3D_rgba16f, pc.froxelDataImageSlot, ivec3(froxelIdx.x, froxelIdx.y, z), currentData);
  }
}

COMPUTE_ENTRY(main, FROXEL_COMPUTE_GROUP_SIZE, FROXEL_COMPUTE_GROUP_SIZE, 1)
{
  uvec3 gid = gl_GlobalInvocationID;

  if(pc.passId == 0)
  {
    // Extinction pass - each thread handles one froxel column (all Z slices)
    for(uint32_t z = 0; z < FROXEL_CONFIG.gridResolution.z; z++)
    {
      extinctionPass(uvec3(gid.xy, z));
    }
  }
  else if(pc.passId == 1)
  {
    // Integration pass - dispatch over 2D grid (X,Y), integrate along Z
    integrationPass(gid);
  }
}
