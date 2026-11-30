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
 * Post chain position: FIRST post pass after the RT rgen, stage 1 of 2.
 *   Runs BEFORE dlss_guide_cleanup and BEFORE DLSS-RR.
 *
 * THE MARCH. Dispatched at VEIL resolution — render resolution divided by
 * pc.veilDivisor per axis — so the expensive part of the fog (a ray march with
 * ray-query sun shadows and per-step light-grid lookups) costs 1/divisor^2 of a
 * per-render-pixel march. Veil texel v marches the ray of render pixel
 * v*divisor (+ a per-frame Bayer sub-offset) and bounds that march with THAT
 * pixel's atmosphere-distance guide: the guide is a primary-hit distance, and an
 * interpolated distance across a silhouette is meaningless, so a subsampled
 * texel must adopt one render pixel's value verbatim.
 *
 * Inputs:  imageAO alpha (primary hit distance guide, written by
 *                   raytrace_beauty_gi.rgen.hlsl), the froxel config,
 *                   noise / sky / terrain heightmap, light grid.
 * Output:  veilImage, veil resolution — the MEDIUM along the ray, not the
 *          integral to its endpoint: rgb = mean scattered radiance J,
 *          a = mean extinction per meter of fog column mass. See the long
 *          comment where it is published, at the bottom of main().
 *
 * The evaluation at each render pixel's own depth, the composite into imageAO
 * and the DLSS-RR albedo-guide fogging happen in stage 2, fog_apply.comp.hlsl,
 * which upsamples this veil back to render resolution. This stage never touches
 * imageAO.rgb, so it is a pure producer and the two dispatches only need a
 * plain memory barrier between them.
 *
 * Dispatched from src/postprocess/fog_ray_march.cpp via FogRayMarch::dispatch
 * (called from Renderer::runFogCompute in src/renderer/renderer.cpp, "Fog
 * Compute" profiler section).
 *
 * Runs as its own compute pass to keep fog instructions out of the RT
 * pipeline's i-cache. Includes ray-query shadow tests for god rays and
 * light-grid sampling for local light halos.
 */

#include "renderer/render_shaderio.h"
#include "shaderio_core.h"
#include "renderer/froxel_shaderio.h"
#include "scene/light_shaderio.h"
#include "nvpro/random.h"
#include "nvpro/dh_sky.h"
#include "heap_resources.h"  // heap slots + sample / load / store macros.
#include "misc_utils.h"      // M_PI

// Heap-only pipeline: the host pushes the addresses + heap slots through
// FogComputePushConstant (see shaders/renderer/render_shaderio.h).
PUSH_DATA(FogComputePushConstant, pc);

#define FRAME_INFO addrLoad<FrameInfo>(pc.frameInfoAddress)
#define SKY_INFO addrLoad<PhysicalSkyParameters>(pc.skyParamAddress)
#define FROXEL_CONFIG addrLoad<FroxelConfig>(pc.froxelConfigAddress)

#include "renderer/raytrace_cull_mask.h"

// Sampled textures reached through the pushed heap slots.
#define HEAP_FOG_NOISE_SAMPLE(_uvw) HEAP_TEX_SAMPLE_3D(pc.noiseTextureTexSlot, pc.noiseTextureSamplerSlot, _uvw)
#define HEAP_FOG_SKY_SAMPLE(_uv) HEAP_TEX_SAMPLE_2D(pc.skyEnvMapTexSlot, pc.skyEnvMapSamplerSlot, _uv)
#define HEAP_FOG_HEIGHTMAP_SAMPLE(_uv) HEAP_TEX_SAMPLE_2D(pc.heightMapTexSlot, pc.heightMapSamplerSlot, _uv)

// froxel_sampling.h's shared sampleTerrainHeightForDust() reads the heightmap
// through the first macro, and the noise reconstruction fog_common.h shares
// with the clouds (texture_noise.h) reads the 3D noise through the second, so
// the fog, froxel and cloud passes cannot drift apart.
#define FROXEL_SAMPLE_HEIGHTMAP_FOR_DUST(_uv) HEAP_FOG_HEIGHTMAP_SAMPLE(_uv)
#define TEXTURE_NOISE_SAMPLE(_uvw) HEAP_FOG_NOISE_SAMPLE(_uvw)

// Route the fog's local-light visibility through the ray query defined below
// (forward-declared so the macro expands inside froxel_sampling.h, which is
// included before the definition).
bool shadowRayVisibleVolume(vec3 samplePos, vec3 direction, float maxDistance);
#define FROXEL_LOCAL_LIGHT_VISIBLE(_pos, _dir, _tmax) shadowRayVisibleVolume(_pos, _dir, _tmax)

#include "renderer/froxel_sampling.h"
// Which stretch of the ray carries integrable fog. Shared with
// fog_apply.comp.hlsl, which needs the identical rule to rebuild a render
// pixel's transmittance from the veil's mean extinction.
#include "renderer/fog_march_segment.h"

// ---------- Shadow ray via ray query ----------

bool shadowRayVisibleVolume(vec3 samplePos, vec3 direction, float maxDistance)
{
  // The first 2 m are skipped to avoid self-shadowing from nearby geometry, so
  // a target closer than that has nothing to test (and TMin may not exceed TMax).
  const float kSkipNear = 2.0;
  if(maxDistance <= kSkipNear)
    return true;
  RayDesc ray;
  ray.Origin    = samplePos;
  ray.TMin      = kSkipNear;
  ray.Direction = direction;
  ray.TMax      = maxDistance;

  RayQuery<RAY_FLAG_NONE> rayQuery;
  rayQuery.TraceRayInline(ADDR_TLAS(FROXEL_CONFIG.tlasAddress),
                          RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE, rtCullMaskShadow(), ray);
  while(rayQuery.Proceed())
  {
    if(rayQuery.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
      rayQuery.CommitNonOpaqueTriangleHit();
  }
  return rayQuery.CommittedStatus() == COMMITTED_NOTHING;
}

// decodeAtmosphereDistance: the distance guide the rgen stores in color alpha,
// shared with fog_apply and the rgen's encoder.
#include "renderer/haze_guide.h"

// The single shared fog density model + integrator. Included here (not earlier)
// so it sees shadowRayVisibleVolume and froxel_sampling.h in scope.
#include "renderer/fog_common.h"

// ---------- Main ----------

COMPUTE_ENTRY(main, FOG_COMPUTE_GROUP_SIZE, FOG_COMPUTE_GROUP_SIZE, 1)
{
  ivec2 veilCoord = ivec2(gl_GlobalInvocationID.xy);
  ivec2 veilSize  = HEAP_IMG_SIZE_RW(0, pc.veilImageSlot);

  if(veilCoord.x >= veilSize.x || veilCoord.y >= veilSize.y)
    return;

  // The render pixel this veil texel stands for (the identity at divisor 1).
  ivec2 imageSize = HEAP_IMG_SIZE_RW(0, pc.aoImageSlot);
  // + the per-frame Bayer sub-offset, so the sampling lattice rotates instead of
  // being pinned to sub-pixel (0,0) forever. Still ONE render pixel's guide,
  // adopted verbatim -- an interpolated primary-hit distance is meaningless.
  ivec2 veilSub = ivec2(pc.veilSubOffsetX, pc.veilSubOffsetY);
  ivec2 pixel   = min(veilCoord * int32_t(pc.veilDivisor) + veilSub, imageSize - ivec2(1, 1));

  // Only the ALPHA of the color buffer is read here (the encoded primary-ray
  // distance). The color itself is composited in fog_apply.comp.hlsl, so this
  // pass never has to load or store imageAO.rgb.
  float atmosphereGuide = HEAP_IMG_LOAD_RW(0, pc.aoImageSlot, pixel).a;

  // Reconstruct ray from the representative render pixel's coordinates
  vec2 pixelCenter  = vec2(pixel) + 0.5;
  vec2 uv           = pixelCenter / vec2(imageSize);
  vec2 ndc          = uv * 2.0 - 1.0;
  vec4 clipSpace    = mulMV(FRAME_INFO.projInv, vec4(ndc, 1.0, 1.0));
  vec3 viewSpace    = clipSpace.xyz / clipSpace.w;
  vec3 rayOrigin    = FRAME_INFO.viewPos;
  vec3 rayDirection = normalize(mulMV(FRAME_INFO.viewInv, vec4(viewSpace, 0.0)).xyz);

  // Fog ray march
  bool hasWindOverlay = FROXEL_CONFIG.windSpeedOverlay != 0u;
  // Sky/miss pixels carry atmosphere distance 0 (no geometry hit). March them to
  // the far plane so the fog slab in front of the sky is integrated here too
  // (the miss shader returns un-fogged sky); the fog-ceiling clip below bounds
  // the work for upward rays. Cloud pixels carry the cloud endpoint. The guide
  // must be a GENUINE distance: a coverage-weighted one would collapse this
  // march into a bright, shimmering one-pixel band along every cloud silhouette
  // (see raytrace_beauty_gi.rmiss.hlsl).
  float decodedFogDist = decodeAtmosphereDistance(atmosphereGuide);
  float fogHitDistance = fogHitDistanceFromGuide(decodedFogDist);
  // Function scope: the height/density fall-throughs below skip the march
  // entirely and must still publish the neutral veil (0, 0).
  vec3  inscatter     = vec3(0.0, 0.0, 0.0);
  float transmittance = 1.0;
  // Distance the march actually walked (< the segment length when it saturated
  // and broke early), and that stretch's fog column mass -- the measure the
  // veil's extinction is normalized by. See fogColumnMass in
  // renderer/fog_march_segment.h for why it is not the raw distance.
  float traversed = 0.0;
  float marchMass = 0.0;

  float fogRayMinY = min(rayOrigin.y, rayOrigin.y + rayDirection.y * fogHitDistance);
  // Whole-ray skip: the LOWEST altitude this ray ever reaches is already above
  // every medium, so there is nothing anywhere along it. Uses the same ceiling
  // as the segment clip (fogMediaCeiling, renderer/fog_march_segment.h) so the
  // two cannot drift apart.
  bool fogHeightSkip = fogRayMinY > fogMediaCeiling(hasWindOverlay);
  if(!fogHeightSkip
     && (hasWindOverlay
         || (FROXEL_CONFIG.fogEnabled != 0u
             && (FROXEL_CONFIG.fogDensity >= 0.0001 || FROXEL_CONFIG.heightFogDensity >= 0.0001 || FROXEL_CONFIG.dustDensity >= 0.0001))))
  {
    // Clip to the conservative upper end of the soft fog tail. This still
    // avoids marching empty sky without slicing through visible density.
    // fog_apply.comp.hlsl calls the SAME function on each render pixel's own hit
    // distance, so the segment whose column mass it multiplies this veil's
    // extinction by is built by the same rule as the one this march integrated
    // over. A private copy here would silently rescale the fog by the ratio of
    // the two.
    vec2  segment      = fogMarchSegment(rayOrigin, rayDirection, fogHitDistance, hasWindOverlay);
    float marchStart   = segment.x;
    float marchEnd     = segment.y;
    float fogMarchDist = marchEnd - marchStart;

    vec3 skyAmbient = (HEAP_FOG_SKY_SAMPLE(vec2(0.5, 0.1)).rgb + HEAP_FOG_SKY_SAMPLE(vec2(0.25, 0.3)).rgb
                       + HEAP_FOG_SKY_SAMPLE(vec2(0.75, 0.3)).rgb)
                      * (1.0 / 3.0);

    // The two fog estimators differ too much to feed their alternating
    // checkerboard into a temporal upscaler: the pattern flips every frame
    // and newer DLSS models reconstruct it as stippled bands and ghosted
    // silhouettes. Keep that optimization only on the native path.
    // Checkerboard on the VEIL grid, not the render grid: at divisor 2 the
    // representative pixel's coordinates are both even, so `pixel.x + pixel.y`
    // has fixed parity and the whole screen would flip estimator together every
    // frame instead of alternating spatially.
    bool fullQualityFog = pc.forceFullQuality != 0u || hasWindOverlay || ((veilCoord.x + veilCoord.y + pc.frameIndex) & 1u) == 0u;

    if(fullQualityFog)
    {
      uint32_t pixelSeed = xxhash32(uvec3(pixel, pc.frameIndex));

      int32_t numSteps = max(int32_t(FROXEL_CONFIG.primaryRaymarchSteps), int32_t(ceil(fogMarchDist / 30.0)));
      numSteps         = min(numSteps, 96);

      vec3 sunDirZUp = normalize(vec3(SKY_INFO.sunDirection.x, SKY_INFO.sunDirection.z, max(SKY_INFO.sunDirection.y, 0.001)));
      vec3 sunAtmColor = calcSunColor(sunDirZUp, max(2.0, 2.0 + SKY_INFO.haze));
      vec2 sunScales   = calcPhysicalScale(SKY_INFO.sunDiskScale, SKY_INFO.sunGlowIntensity, SKY_INFO.sunDiskIntensity);
      vec3 sunRadiance = sunAtmColor * SKY_INFO.rgbUnitConversion * SKY_INFO.multiplier * 100.0 * sunScales.x / (M_PI * 200.0);
      float sunFade = smoothstep(-0.1, 0.05, SKY_INFO.sunDirection.y);
      sunRadiance *= sunFade;

      vec4 fogResult = fogIntegrate(rayOrigin, rayDirection, marchStart, marchEnd, fogMarchDist, numSteps, skyAmbient,
                                    sunRadiance, hasWindOverlay, pixel, pc.frameIndex, pixelSeed, traversed);
      inscatter      = fogResult.rgb;
      transmittance  = fogResult.a;

    }  // fullQualityFog
    else
    {
      // Cheap coarse ray march (8-32 steps) for checkerboard low-quality pixels
      float sigmaT_coeff  = FROXEL_CONFIG.fogScattering + FROXEL_CONFIG.fogAbsorption;
      float albedo_approx = FROXEL_CONFIG.fogScattering / max(sigmaT_coeff, 0.0001);

      int32_t cheapSteps     = max(8, int32_t(ceil(fogMarchDist / 50.0)));
      cheapSteps             = min(cheapSteps, 32);
      float    cheapStepSize = fogMarchDist / float(cheapSteps);
      uint32_t cheapSeed     = xxhash32(uvec3(pixel, pc.frameIndex));
      float    cheapJitter   = float(cheapSeed) / 4294967295.0;

      for(int32_t i = 0; i < cheapSteps && transmittance > 0.001; i++)
      {
        float t        = marchStart + cheapStepSize * (float(i) + cheapJitter);
        traversed      = max(traversed, min(t + cheapStepSize, marchEnd) - marchStart);
        vec3 samplePos = rayOrigin + rayDirection * t;

        // The full path's density model (fogMediumDensity, fog_common.h), minus
        // its per-step dust-lookup dither: one plain sample per step.
        float terrainH = sampleTerrainHeightForDust(samplePos.xz, FROXEL_CONFIG);
        float dustFrac;
        float density = fogMediumDensity(samplePos, terrainH, vec2(0.0, 0.0), dustFrac);

        if(density < 0.0001)
          continue;

        float sigmaT    = density * sigmaT_coeff;
        float stepTrans = exp(-sigmaT * cheapStepSize);

        vec3 matColor = mix(FROXEL_CONFIG.fogColor, FROXEL_CONFIG.dustColor, dustFrac);
        // Sky-scatter + the same local-light inscatter the full path uses. With
        // sky-scatter alone this branch would contribute nothing at night
        // (skyAmbient -> 0) and leave ~half the native-res checkerboard pixels
        // without the flashlight beam / stone halo (stippled fog). Under DLSS
        // forceFullQuality makes every pixel full, so this branch is not taken.
        vec3 cheapLocal    = sampleDirectLightContribution(samplePos, rayDirection, FROXEL_CONFIG);
        vec3 cheapLight    = skyAmbient + cheapLocal;  // single-scatter only, as in fogIntegrate
        vec3 stepInscatter = albedo_approx * cheapLight * matColor * (1.0 - stepTrans);
        inscatter += transmittance * stepInscatter;
        transmittance *= stepTrans;
      }
    }

    // How much fog the stretch the march actually walked holds. This -- not the
    // meters it walked -- is what the optical depth below is divided by.
    marchMass = fogColumnMass(rayOrigin, rayDirection, marchStart, marchStart + traversed);
  }

  // -------------------------------------------------------------------------
  // Publish the veil: the MEDIUM along this ray, not the integral to one
  // endpoint.
  //
  //   rgb = J     -- transmittance-weighted mean scattered radiance along the
  //                  ray, inscatter / (1 - transmittance).
  //   a   = sigma -- mean extinction per meter of COLUMN MASS over the stretch
  //                  the march actually walked (fogColumnMass).
  //
  // A premultiplied (inscatter, transmittance) pair depends on where the ray
  // stopped, which flips between a leaf and the sky at a silhouette as the
  // sub-pixel rotates. (J, sigma) belong to the ray and the medium, so
  // fog_apply evaluates T = exp(-sigma * ownSegmentMass), I = J*(1-T) per pixel.
  // sigma is per column mass, not per meter: the march stops early at
  // T < 1e-3 and the fog thins with altitude (see fogColumnMass).
  // The neutral veil (0, 0) is written on every fall-through, and NaN/Inf are
  // guarded here because one poisoned texel spreads over its upsample footprint.
  // -------------------------------------------------------------------------
  float opticalDepth = -log(clamp(transmittance, 1e-6, 1.0));
  // The mass floor only guards a degenerate (zero-length) segment; fogColumnMass
  // clamps its own profile so a long ray can never integrate to zero mass. The
  // upper clamp is fp16 headroom for the remaining pathological case -- a
  // sub-meter segment that still saturated -- where the reconstruction is
  // saturated either way.
  float sigma = (marchMass > 1e-6) ? min(opticalDepth / marchMass, 60000.0) : 0.0;

  // Exact here: inscatter and transmittance are both fp32 at this point, and
  // I <= J*(1-T) bounds the quotient by the source radiance however small
  // (1 - T) gets. The floor only fires where the ray integrated nothing, and
  // there the numerator is zero too. The clamp is fp16 storage headroom.
  vec3 sourceRadiance = clamp(inscatter / max(1.0 - transmittance, 1e-6), vec3(0.0, 0.0, 0.0), vec3(10000.0, 10000.0, 10000.0));

  if(any(isnan(sourceRadiance)) || any(isinf(sourceRadiance)) || isnan(sigma) || isinf(sigma))
  {
    sourceRadiance = vec3(0.0, 0.0, 0.0);
    sigma          = 0.0;
  }
  vec4 veilOut = vec4(sourceRadiance, max(sigma, 0.0));

  // Temporal stabilization. The march above is Monte Carlo (jittered steps,
  // dithered dust lookups, cached shadow offsets, the checkerboard estimators),
  // which in dense fog / dust shows up as frame-to-frame noise. The veil is a
  // property of the RAY (a medium, not an integral to a depth), so last frame's
  // veil can be fetched at the reprojected ray and blended in.
  if(pc.veilHistoryWeight > 0.0)
  {
    // Reference distance = where this ray's fog actually is: the transmittance-
    // weighted mean distance. Uniform medium: traversed/2 when thin, and
    // ~0.69*traversed/opticalDepth once thick (the ray is opaque by then). A
    // fixed distance made fog nearer/farther than it swim under translation.
    float refDist = clamp(traversed * min(0.5, 0.69 / max(opticalDepth, 1e-3)), 1.0, 5000.0);
    vec3 refPoint  = rayOrigin + rayDirection * refDist;
    vec4 prevClip  = mulMV(FRAME_INFO.previousProjView, vec4(refPoint, 1.0));
    if(prevClip.w > 1e-4)
    {
      vec2 prevUV = (prevClip.xy / prevClip.w) * 0.5 + 0.5;
      if(all(prevUV >= vec2(0.0, 0.0)) && all(prevUV <= vec2(1.0, 1.0)))
      {
        // Bilinear fetch in veil texel space (texel centers at +0.5).
        vec2  f   = prevUV * vec2(imageSize) / float(pc.veilDivisor) - 0.5;
        ivec2 i0  = ivec2(floor(f));
        vec2  fr  = f - vec2(i0);
        ivec2 lim = veilSize - ivec2(1, 1);
        vec4  h00 = HEAP_IMG_LOAD_RW(0, pc.veilHistorySlot, clamp(i0, ivec2(0, 0), lim));
        vec4  h10 = HEAP_IMG_LOAD_RW(0, pc.veilHistorySlot, clamp(i0 + ivec2(1, 0), ivec2(0, 0), lim));
        vec4  h01 = HEAP_IMG_LOAD_RW(0, pc.veilHistorySlot, clamp(i0 + ivec2(0, 1), ivec2(0, 0), lim));
        vec4  h11 = HEAP_IMG_LOAD_RW(0, pc.veilHistorySlot, clamp(i0 + ivec2(1, 1), ivec2(0, 0), lim));
        vec4  history = mix(mix(h00, h10, fr.x), mix(h01, h11, fr.x), fr.y);

        if(!any(isnan(history)) && !any(isinf(history)))
        {
          // Keep the history within a factor of two of this frame's estimate. The
          // march noise stays well inside that band, while a light that has moved
          // on (a spark lighting the dust) would otherwise leave its lit fog behind
          // for dozens of frames, a beaded trail along its path.
          float currentLum = dot(veilOut.rgb, vec3(0.2126, 0.7152, 0.0722));
          float historyLum = dot(history.rgb, vec3(0.2126, 0.7152, 0.0722));
          float boundedLum = clamp(historyLum, 0.5 * currentLum, 2.0 * currentLum);
          history.rgb *= boundedLum / max(historyLum, 1e-12);

          // Trust the history less the further it moved on screen (in veil
          // texels): large motion means the reprojection is the least reliable.
          float moved = length((prevUV - uv) * vec2(imageSize) / float(pc.veilDivisor));
          float w     = pc.veilHistoryWeight * (1.0 - 0.75 * saturate(moved / 8.0));
          veilOut     = mix(veilOut, max(history, vec4(0.0, 0.0, 0.0, 0.0)), w);
        }
      }
    }
  }

  HEAP_IMG_STORE_RW(0, pc.veilImageSlot, veilCoord, veilOut);
}
