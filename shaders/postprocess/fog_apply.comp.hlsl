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
 * Post chain position: FIRST post pass after the RT rgen, stage 2 of 2.
 *   RENDER resolution. Runs BEFORE dlss_guide_cleanup and BEFORE DLSS-RR.
 *
 * Consumes the subsampled veil produced by fog_raymarch.comp.hlsl
 * (rgb = mean scattered radiance J, a = mean extinction per meter of fog column
 * mass, at render resolution / pc.veilDivisor per axis) and does everything that
 * has to happen once per RENDER pixel:
 *
 *   (a) tent upsample of the veil,
 *   (b) EVALUATION of the fog at this pixel's own depth:
 *         T = exp(-sigma * thisPixelsSegmentColumnMass),  I = J * (1 - T),
 *   (c) in-place composite   imageAO.rgb = imageAO.rgb * T + I,
 *   (d) fogging of the DLSS-RR albedo guides by the SAME per-pixel T,
 *   (e) firefly clamp + the progressive-accumulation blend.
 *
 * (b) is the point of the split. The veil is subsampled, so it cannot carry the
 * depth discontinuity at a foliage silhouette; storing the medium rather than an
 * integral to some endpoint lets that discontinuity be applied here, at full
 * resolution, from each pixel's own primary-hit distance.
 *
 * (c) and (d) are inseparable: the color RR sees and the albedo RR demodulates
 * it by must be fogged in lock-step. See the comment at the guide block below.
 *
 * This is deliberately a separate shader, not a passId inside
 * fog_raymarch.comp.hlsl: the march carries the ray-query + light-grid register
 * footprint, and folding a cheap render-resolution pass into that pipeline
 * would run 4x as many threads at the march's occupancy.
 *
 * Dispatched from src/postprocess/fog_ray_march.cpp via FogRayMarch::dispatchApply.
 */

#include "renderer/render_shaderio.h"
#include "shaderio_core.h"
#include "renderer/froxel_shaderio.h"
#include "heap_resources.h"
#include "misc_utils.h"  // suppressFireflies

// Heap-only pipeline. Shares FogComputePushConstant with the march so the host
// fills one struct.
PUSH_DATA(FogComputePushConstant, pc);

#define FROXEL_CONFIG addrLoad<FroxelConfig>(pc.froxelConfigAddress)
// Needed to rebuild this pixel's primary ray: the veil stores the medium's mean
// extinction per meter of fog column mass, and turning that into a
// transmittance takes the COLUMN MASS of the segment this particular pixel's
// ray spends in the fog.
#define FRAME_INFO addrLoad<FrameInfo>(pc.frameInfoAddress)

// Which stretch of a primary ray carries integrable fog, and how much fog that
// stretch holds — the same two rules the march used, from the same header, so
// the mass multiplied by the veil's extinction below is the measure that
// extinction was averaged over.
#include "renderer/fog_march_segment.h"

// The encode side of the aerial-perspective guide this pass republishes in the
// color alpha. See the header for why it stores a transmittance.
#include "renderer/haze_guide.h"

// ---------------------------------------------------------------------------
// Veil upsample: a plain interpolating tent. The veil stores the MEDIUM (rgb =
// mean scattered radiance J, a = mean extinction per meter of fog column mass),
// and both are continuous across a silhouette -- two rays 2 px apart pass
// through the same fog whatever their hit distances -- so there is no
// discontinuity to protect the filter from; the depth discontinuity is applied
// afterwards, per render pixel, as exp(-sigma * thisPixel's own segment mass).
// Weighting taps by march length instead would tie the reconstruction to the
// rotating Bayer lattice and flip a leaf pixel to the sky's veil frame to frame.
//
// INTERPOLATING: width = divisor, measured from this pixel to each tap's
// representative render pixel (tap*div + the per-frame Bayer sub-offset), so a
// tap's own representative pixel reconstructs from one fetch and at most the
// two nearest taps per axis carry weight.
// ---------------------------------------------------------------------------
vec4 upsampleVeil(ivec2 pixel, ivec2 renderSize)
{
  ivec2   veilSize = HEAP_IMG_SIZE_RW(0, pc.veilImageSlot);
  int32_t div      = int32_t(pc.veilDivisor);

  // The marched sub-pixel rotates per frame (2x2 Bayer, see
  // FogComputePushConstant::veilSubOffset*), so a veil texel's representative
  // render pixel is tap*div + sub, NOT tap*div. Blocks are still div-aligned, so
  // the containing texel is pixel/div; only the representative moves inside it.
  ivec2 veilSub   = ivec2(pc.veilSubOffsetX, pc.veilSubOffsetY);
  ivec2 center    = clamp(pixel / div, ivec2(0, 0), veilSize - ivec2(1, 1));
  ivec2 centerRep = min(center * div + veilSub, renderSize - ivec2(1, 1));
  // Signed (the representative can sit either side of this pixel).
  ivec2 offset = pixel - centerRep;

  // This pixel is the one its veil texel marched (always true at divisor 1, and
  // for a quarter of pixels at divisor 2): no other tap can carry weight.
  if(all(offset == ivec2(0, 0)))
    return HEAP_IMG_LOAD_RW(0, pc.veilImageSlot, center);

  // The neighbor we lean toward on each axis is the side this pixel sits on
  // relative to the center texel's representative. An axis with offset 0 is
  // already exact there; +1 keeps the 2x2 pair well-formed and that tap gets
  // zero spatial weight anyway.
  ivec2 tapStep = ivec2(offset.x < 0 ? -1 : 1, offset.y < 0 ? -1 : 1);

  vec4  sum       = vec4(0.0, 0.0, 0.0, 0.0);
  float weightSum = 0.0;
  for(int32_t y = 0; y < 2; y++)
  {
    for(int32_t x = 0; x < 2; x++)
    {
      ivec2 tap      = clamp(center + ivec2(x, y) * tapStep, ivec2(0, 0), veilSize - ivec2(1, 1));
      ivec2 rep      = min(tap * div + veilSub, renderSize - ivec2(1, 1));
      vec2  delta    = abs(vec2(pixel - rep));
      float spatialW = max(0.0, 1.0 - delta.x / float(div)) * max(0.0, 1.0 - delta.y / float(div));
      if(spatialW <= 0.0)
        continue;

      sum += HEAP_IMG_LOAD_RW(0, pc.veilImageSlot, tap) * spatialW;
      weightSum += spatialW;
    }
  }

  // weightSum cannot reach zero: `offset` is non-zero on at least one axis and
  // the tap the pixel leans toward on that axis always has positive weight.
  return sum / max(weightSum, 1e-6);
}

COMPUTE_ENTRY(main, FOG_COMPUTE_GROUP_SIZE, FOG_COMPUTE_GROUP_SIZE, 1)
{
  ivec2 pixel      = ivec2(gl_GlobalInvocationID.xy);
  ivec2 renderSize = HEAP_IMG_SIZE_RW(0, pc.aoImageSlot);

  if(pixel.x >= renderSize.x || pixel.y >= renderSize.y)
    return;

  vec4  preFogData      = HEAP_IMG_LOAD_RW(0, pc.aoImageSlot, pixel);
  vec3  result          = preFogData.rgb;
  float atmosphereGuide = preFogData.a;

  // This pixel's primary ray, at function scope: both the fog composite below
  // and the haze guide republished at the end of this pass need it, and that
  // republish is not conditional on fog being enabled.
  vec2 uv           = (vec2(pixel) + 0.5) / vec2(renderSize);
  vec4 clipSpace    = mulMV(FRAME_INFO.projInv, vec4(uv * 2.0 - 1.0, 1.0, 1.0));
  vec3 rayOrigin    = FRAME_INFO.viewPos;
  vec3 rayDirection = normalize(mulMV(FRAME_INFO.viewInv, vec4(clipSpace.xyz / clipSpace.w, 0.0)).xyz);

  // Coverage ramp for the haze, computed HERE because its two inputs are
  // render-resolution guide alphas that nothing reconstructs (haze_guide.h).
  // Plain per-pixel loads: each mask is exact for its own pixel.
  float hazeCoverage = 1.0;
  if(pc.diffuseAlbedoSlot != 0xFFFFFFFFu && pc.specularAlbedoSlot != 0xFFFFFFFFu)
  {
    float cloudCoverage = 1.0 - HEAP_IMG_LOAD_RW(0, pc.specularAlbedoSlot, pixel).a;
    float skyness       = 1.0 - HEAP_IMG_LOAD_RW(0, pc.diffuseAlbedoSlot, pixel).a;
    hazeCoverage        = hazeCoverageRamp(cloudCoverage, skyness);
  }

  // The rgen wrote the primary-ray endpoint here as a distance, which is what
  // the fog march and the composite below want. It is NOT what may cross the
  // DLSS resolve, so this pass is also where the channel changes meaning: the
  // distance is consumed here for the last time, and the alpha stored at the
  // end of main() is the aerial-perspective guide instead (renderer/haze_guide.h).
  float decodedDist = decodeAtmosphereDistance(atmosphereGuide);
#ifdef OUTPUT_RENDER_ALPHA
  // The alpha holds the render coverage (render_shaderio.h): publish it as it is.
  float hazeGuide = atmosphereGuide;
#else
  float hazeGuide = hazeGuideFromDistance(rayOrigin, rayDirection, decodedDist, hazeCoverage);
#endif

  float transmittance = 1.0;

  // When fog is disabled the host skips the march dispatch entirely and the
  // veil holds stale data; transmittance stays 1, no composite, and the albedo
  // guides are already correct as the RT pipeline wrote them.
  if(pc.applyFog != 0u)
  {
    // The veil carries the MEDIUM (rgb = mean scattered radiance J,
    // a = mean extinction per meter of column mass); the depth discontinuity is
    // applied here, at full resolution, from THIS pixel's own guide. See the
    // publish comment at the end of fog_raymarch.comp.hlsl for why that split is
    // what makes the reconstruction stable on high-frequency geometry.
    vec4  veil  = upsampleVeil(pixel, renderSize);
    float sigma = max(veil.a, 0.0);

    // The stretch of this pixel's primary ray that holds fog, by the same rule
    // and the same code the march bounded itself with.
    float fogHitDistance = fogHitDistanceFromGuide(decodedDist);
    vec2  segment = fogMarchSegment(rayOrigin, rayDirection, fogHitDistance, FROXEL_CONFIG.windSpeedOverlay != 0u);
    // How much fog this pixel's own segment holds, in the same measure the veil's
    // extinction was averaged over. NOT its length: the fog thins exponentially
    // with altitude, so optical-depth-per-meter is a function of where the ray
    // stopped, and the veil is subsampled -- interpolating a quantity that jumps
    // sharply across a silhouette would put a bright rim on it.
    // See fogColumnMass in renderer/fog_march_segment.h.
    float pathMass = fogColumnMass(rayOrigin, rayDirection, segment.x, segment.y);

    // Beer's law over this pixel's own path, then I = J*(1-T). For the pixel the
    // veil texel actually marched this reproduces the march's own transmittance
    // exactly (sigma is its optical depth divided by the same mass); every other
    // pixel is interpolated between neighbors that each reproduce theirs.
    transmittance = exp(-min(sigma * pathMass, 40.0));

    // In-place composite. DLSS-RR then upscales and denoises the ALREADY-FOGGED
    // image, which is what kills the fog shimmer -- a post-RR composite would
    // hand RR a fog-free beauty and then paste an undenoised veil on top of it.
    // Feeding fog to RR is only safe because the albedo guides are fogged by
    // the same transmittance just below.
    result = result * transmittance + max(veil.rgb, vec3(0.0, 0.0, 0.0)) * (1.0 - transmittance);
  }

  // ---- Fog the DLSS-RR albedo guides with the SAME per-pixel transmittance ----
  //
  // RR demodulates C = A*lighting*T + I by the albedo guide A; against a bare
  // surface albedo the inscatter term I/A wears the surface texture and blows
  // up on dark albedo. With A' = mix(fogScatterAlbedo, A, T):
  //   clear     (T -> 1): A' -> A                 => L -> lighting
  //   thick fog (T -> 0): A' -> fogScatterAlbedo  => L -> I / fogScatterAlbedo,
  //                       texture-free and bounded (I scales with it).
  // The specular guide is scaled by T alone (fog adds no specular lobe).
  // fogScatterAlbedo is a reflectance (fog tint * sigma_s / sigma_t, the factor
  // fog_common.h applies to inscatter), and T must be the same upsampled
  // transmittance as the color composite above.
  if(pc.fogAlbedoGuides != 0u && transmittance < 0.999 && pc.diffuseAlbedoSlot != 0xFFFFFFFFu && pc.specularAlbedoSlot != 0xFFFFFFFFu)
  {
    float sigmaT = FROXEL_CONFIG.fogScattering + FROXEL_CONFIG.fogAbsorption;
    // Floor at one rgb10_a2 quantum: costs nothing in precision (the guide is
    // stored at that resolution anyway) and keeps RR's divide off exact zero.
    vec3 fogScatterAlbedo = clamp(FROXEL_CONFIG.fogColor * (FROXEL_CONFIG.fogScattering / max(sigmaT, 0.0001)),
                                  vec3(1.0 / 1023.0, 1.0 / 1023.0, 1.0 / 1023.0), vec3(1.0, 1.0, 1.0));

    vec4 diffuseGuide = HEAP_IMG_LOAD_RW(0, pc.diffuseAlbedoSlot, pixel);
    HEAP_IMG_STORE_RW(0, pc.diffuseAlbedoSlot, pixel,
                      vec4(mix(fogScatterAlbedo, diffuseGuide.rgb, transmittance), diffuseGuide.a));

    // Alpha carries the primary cloud transmittance (raytrace_beauty_gi.rgen)
    // and must survive verbatim.
    vec4 specularGuide = HEAP_IMG_LOAD_RW(0, pc.specularAlbedoSlot, pixel);
    HEAP_IMG_STORE_RW(0, pc.specularAlbedoSlot, pixel, vec4(specularGuide.rgb * transmittance, specularGuide.a));
  }

  // Firefly filtering
  result = select(isinf(result), vec3(0.0, 0.0, 0.0), result);
  result = select(isnan(result), vec3(0.0, 0.0, 0.0), result);
  result = suppressFireflies(result, 15.0);

  // Progressive accumulation (uses image/outImage as history buffer)
  if(pc.useAccumulation != 0 && pc.progressiveRenderIndex > 0)
  {
    vec4 previousData = HEAP_IMG_LOAD_RW(0, pc.outImageSlot, pixel);
    // History holds the mean of progressiveRenderIndex-1 samples; index 1 restarts it, which also discards the
    // history after a UI reset (the renderer increments a zeroed index before tracing).
    result    = (previousData.rgb * float(pc.progressiveRenderIndex - 1) + result) / float(pc.progressiveRenderIndex);
    hazeGuide = (previousData.a * float(pc.progressiveRenderIndex - 1) + hazeGuide) / float(pc.progressiveRenderIndex);
  }

  // Publish the aerial-perspective guide for DLSS and compositing. Averaging is
  // the only thing that happens to this channel from here on -- across the
  // accumulation blend above, and across DLSS's alpha reconstruction -- and a
  // transmittance is the form that survives it.
  HEAP_IMG_STORE_RW(0, pc.aoImageSlot, pixel, vec4(result, hazeGuide));
  if(pc.useAccumulation != 0)
    HEAP_IMG_STORE_RW(0, pc.outImageSlot, pixel, vec4(result, hazeGuide));
}
