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
 * Final display-resolution compute stage after DLSS-RR and fog. passId selects
 * local-exposure preparation, bloom extraction/filtering, final tone mapping,
 * or the eye-adaptation update. The result feeds presentation, capture, and
 * optional frame generation.
 */

#include "renderer/render_shaderio.h"
#include "nvpro/dh_tonemap.h"
#include "heap_resources.h"
#include "renderer/haze_guide.h"
#include "misc_utils.h"

// Heap slots and the parameter-buffer address are supplied as push data.
PUSH_DATA(CompositingShaderIO, io);

// One (sum, max) partial per wave of the PASS_ADAPTATION reduction group,
// sized for wave widths down to 4 lanes.
groupshared vec2 s_lumaPartials[(COMPOSITING_BLOCK_SIZE_X * COMPOSITING_BLOCK_SIZE_Y) / 4];

#define COMPOSITING_CONSTANTS addrLoad<CompositingShaderData>(io.paramsAddress)
#define COMPOSITING_FRAME_INFO addrLoad<FrameInfo>(io.frameInfoAddress)

// Eye-adaptation statistics live in TerrainShaderOutput behind
// COMPOSITING_CONSTANTS.readback and are addressed by byte offset through the
// TERRAIN_SHADER_OUTPUT_*_OFFSET constants of render_shaderio.h.
#define READBACK_LOAD(_offset) addrLoadAt<float>(COMPOSITING_CONSTANTS.readback, _offset)
#define READBACK_STORE(_offset, _value) addrStoreAt<float>(COMPOSITING_CONSTANTS.readback, _offset, _value)

static const float eyeAdaptationMin = 0.001f;
static const float eyeAdaptationMax = 20.0f;
// Start of the tone curve's shoulder, in exposed luminance.
static const float toneCurveKnee = 1.0f;

// Image aliases keep the body of main() compact. The UAV format comes from the
// descriptor, so one load / store family serves every attachment.
#define COMPOSITING_IMAGE_LOAD(_slot, _coord) HEAP_IMG_LOAD_RW(0, _slot, _coord)
#define COMPOSITING_IMAGE_STORE(_slot, _coord, _value) HEAP_IMG_STORE_RW(0, _slot, _coord, _value)

// Sampled guide textures. All guide samplers share `io.guideSamplerSlot`
// because they all use the same linear / clamp-to-edge sampler.
#define GUIDE_SAMPLE(_texSlot, _uv) HEAP_TEX_SAMPLE_2D(_texSlot, io.guideSamplerSlot, _uv)

// Sample the 1/8-resolution exposure base in texel space.
float sampleLocalBase(uint32_t slot, vec2 activeCoord, ivec2 activeSize)
{
  activeCoord = clamp(activeCoord, vec2(0.5, 0.5), vec2(activeSize) - 0.5);
  vec2 uv     = activeCoord / vec2(activeSize);
  return HEAP_TEX_SAMPLE_LOD_2D(slot, io.guideSamplerSlot, uv, 0.0).r;
}

// Build this pixel's primary ray direction from its output-resolution coord.
// Both consumers of the haze guide need it: the guide is a transmittance, and
// turning one back into meters needs the ray it was measured along.
vec3 primaryRayDirection(vec2 uv)
{
  vec2 ndc       = uv * 2.0 - 1.0;
  vec4 viewPoint = mulMV(COMPOSITING_FRAME_INFO.projInv, vec4(ndc, 1.0, 1.0));
  return normalize(mulMV(COMPOSITING_FRAME_INFO.viewInv, vec4(viewPoint.xyz / viewPoint.w, 0.0)).xyz);
}

// The cloud-coverage ramp is applied at render resolution in fog_apply.comp.hlsl
// and folded into the guide's optical depth. Its two inputs are jittered
// render-resolution masks that nothing reconstructs, so reading them here at
// output resolution after the resolve would put a per-frame flip on every
// silhouette. See renderer/haze_guide.h.
vec3 applyPostDlssAtmosphericHaze(vec3 surfaceColor, ivec2 outputCoord, ivec2 outputSize, float hazeGuide)
{
  float strength = COMPOSITING_CONSTANTS.atmosphericHaze;
  if(strength <= 0.0)
    return surfaceColor;

  // AlphaUpscaling reconstructs the color input's alpha at full resolution.
  // It therefore has the same temporal coverage as the DLSS-RR beauty image,
  // unlike a nearest sample from the jittered render-resolution g-buffer.
  if(!(hazeGuide > 0.0))
    return surfaceColor;

  vec2 uv        = (vec2(outputCoord) + 0.5) / vec2(outputSize);
  vec3 rayDir    = primaryRayDirection(uv);
  vec3 rayOrigin = COMPOSITING_FRAME_INFO.viewPos;

  // The guide is a transmittance measured at render resolution and averaged by
  // DLSS, which is the right reconstruction for a composite linear in T
  // (haze_guide.h).
  vec3 transmittance = hazeTransmittanceFromGuide(hazeGuide);

  // Meters for the two distance ramps below. coverageScale = 1: recovering the
  // true endpoint would mean re-reading the coverage masks at output resolution,
  // the silhouette flip the fold into the guide removes, so the ramps run on the
  // coverage-shortened effective distance (see hazeDistanceFromGuide).
  float rayDistance = hazeDistanceFromGuide(rayOrigin, rayDir, hazeGuide, 1.0);

  vec3 sunDirection = normalize(vec3(COMPOSITING_CONSTANTS.sunDirectionX, COMPOSITING_CONSTANTS.sunDirectionY,
                                     COMPOSITING_CONSTANTS.sunDirectionZ));
  vec3 zenithSky    = HEAP_TEX_SAMPLE_2D(io.skyEnvMapTexSlot, io.skyEnvMapSamplerSlot, vec2(0.5, 1.0)).rgb;

  // Same composite as the in-trace haze (cloud_density.h), see haze_guide.h.
  return rayleighHazeComposite(surfaceColor, rayDir, rayDistance, sunDirection, zenithSky, transmittance,
                               COMPOSITING_CONSTANTS.cloudCoverDensity, strength);
}

vec3 adjustSaturation(vec3 color, float sat)
{
  float y = luminance709(color);
  return mix(vec3(y, y, y), color, sat);
}

vec3 adjustVibrance(vec3 c, float v)
{
  float maxc = max(c.r, max(c.g, c.b));
  float minc = min(c.r, min(c.g, c.b));
  float sat  = maxc - minc;
  float amt  = saturate(1.0 - sat);
  return mix(c, adjustSaturation(c, 1.0 + v), amt);
}

vec3 whiteBalanceRGB(float kelvin)
{
  float t = kelvin / 100.0;
  float r, g, b;

  if(t <= 66.0)
  {
    r = 1.0;
    g = saturate(0.3900815788 * log(t) - 0.6318414438);
    b = (t <= 19.0) ? 0.0 : saturate(0.5432067891 * log(t - 10.0) - 1.1962540891);
  }
  else
  {
    r = saturate(1.2929361861 * pow(t - 60.0, -0.1332047592));
    g = saturate(1.1298908609 * pow(t - 60.0, -0.0755148492));
    b = 1.0;
  }

  return vec3(r, g, b);
}

vec3 smhAdjust(vec3 c, float s, float m, float h)
{
  float l = luminance601(c);

  float shadow    = smoothstep(0.0, 0.5, 1.0 - l);
  float highlight = smoothstep(0.0, 0.7, l);
  float mid       = 1.0 - shadow - highlight;

  return c * (1.0 + shadow * s + mid * m + highlight * h);
}

vec3 splitToning(vec3 c, vec3 cool, vec3 warm, float bal)
{
  float l = luminance709(c);
  float t = smoothstep(0.0, 1.0, l + bal);
  return mix(c * cool, c * warm, t);
}

// Narkowicz's fitted ACES curve applied per channel between Stephen Hill's
// sRGB -> RRT_SAT and ODT_SAT -> sRGB matrices (BakingLab ACES.hlsl;
// tonemapACES in dh_tonemap.h has the same matrices with Hill's own fit).
vec3 ACESFilmRaw(vec3 x)
{
  const mat3 ACESInputMat =
      mat3Cols(vec3(0.59719, 0.07600, 0.02840), vec3(0.35458, 0.90834, 0.13383), vec3(0.04823, 0.01566, 0.83777));

  const mat3 ACESOutputMat =
      mat3Cols(vec3(1.60475, -0.10208, -0.00327), vec3(-0.53108, 1.10813, -0.07276), vec3(-0.07367, -0.00605, 1.07602));

  x = mulMV(ACESInputMat, x);

  const float a = 2.51;
  const float b = 0.03;
  const float c = 2.43;
  const float d = 0.59;
  const float e = 0.14;

  x = saturate((x * (a * x + b)) / (x * (c * x + d) + e));

  return mulMV(ACESOutputMat, x);
}

// ACES with mild chromaticity preservation at high input luminance.
// Per-channel ACES desaturates highlights toward white because each channel
// crosses its own shoulder independently — a deep-blue sky pixel ends up
// pure white once its blue channel saturates. This blends a small amount of
// luminance-preserving ACES (where the color is rescaled to match the
// per-channel ACES output luminance) for inputs above a threshold, so the
// sky stays *blue* rather than bleaching to white at the very top.
//
// Trade-off: the chromaticity-preserving branch can produce per-channel
// values >1 for very saturated inputs; we uniformly scale them down to keep
// the chromaticity stable rather than letting saturate() peg one channel
// and shift the hue. The blend strength is intentionally mild so the
// classic ACES character dominates everywhere except the extreme top.
vec3 ACESFilm(vec3 x)
{
  vec3  perCh = ACESFilmRaw(x);
  float Lin   = max(luminance709(x), 1e-5);
  float Lout  = luminance709(perCh);

  vec3  lumPreserving = x * (Lout / Lin);
  float maxC          = max(lumPreserving.r, max(lumPreserving.g, lumPreserving.b));
  if(maxC > 1.0)
    lumPreserving *= 1.0 / maxC;

  // Strength ramps in from 0 at L=0.5 (pure ACES) to 0.4 by L=4.0.
  float t        = smoothstep(0.5, 4.0, Lin);
  float strength = 0.4;
  return mix(perCh, lumPreserving, t * strength);
}

// Extended Reinhard tone mapping - gentler highlight rolloff than ACES,
// preserves relative brightness differences in very bright areas (sky, clouds)
vec3 reinhardExtended(vec3 x, float whitePoint)
{
  float wp2 = whitePoint * whitePoint;
  return (x * (1.0 + x / wp2)) / (1.0 + x);
}

// Uchimura (Gran Turismo) tone mapper — parametric filmic curve with
// explicit control over shoulder shape, linear section, and toe.
// Reference: Hajime Uchimura, "HDR Theory and Practice" (CEDEC 2017)
//   P = max brightness, a = contrast (linear slope), m = linear section start,
//   l = linear section length, c = black tightness (toe power), b = black offset
float uchimuraChannel(float x, float P, float a, float m, float l, float c, float b)
{
  float l0 = ((P - m) * l) / a;
  float S0 = m + l0;
  float S1 = m + a * l0;
  float C2 = (a * P) / (P - S1);
  float CP = -C2 / P;

  float w0 = 1.0 - smoothstep(0.0, m, x);
  float w2 = step(m + l0, x);
  float w1 = 1.0 - w0 - w2;

  // The toe and the shoulder are evaluated only where their weight is non-zero:
  // past S0's other side a steep shoulder overflows exp() (as a large x does the
  // toe's pow()), and inf * 0 would be NaN.
  float T = (x < m) ? m * pow(max(x / m, 0.0), c) + b : 0.0;
  float S = (x >= S0) ? P - (P - S1) * exp(CP * (x - S0)) : 0.0;
  float L = m + a * (x - m);

  return T * w0 + L * w1 + S * w2;
}

vec3 uchimura(vec3 x, float P, float a, float m, float l, float c, float b)
{
  return vec3(uchimuraChannel(x.r, P, a, m, l, c, b), uchimuraChannel(x.g, P, a, m, l, c, b),
              uchimuraChannel(x.b, P, a, m, l, c, b));
}

vec3 applyToneCurve(vec3 color)
{
  if(COMPOSITING_CONSTANTS.tmCurve == TM_CURVE_UCHIMURA)
    return uchimura(color, COMPOSITING_CONSTANTS.tmUchiP, COMPOSITING_CONSTANTS.tmUchiA, COMPOSITING_CONSTANTS.tmUchiM,
                    COMPOSITING_CONSTANTS.tmUchiL, COMPOSITING_CONSTANTS.tmUchiC, COMPOSITING_CONSTANTS.tmUchiB);
  else if(COMPOSITING_CONSTANTS.tmCurve == TM_CURVE_REINHARD)
    return reinhardExtended(color, COMPOSITING_CONSTANTS.tmWhitePoint);
  else
    return ACESFilm(color);
}

// ---------------------------------------------------------------------------
// Band-limited local contrast
// ---------------------------------------------------------------------------
// A clear sky away from the sun spans well under one EV, so even with a tone
// curve near unity slope it maps to a few dozen output codes stretched over
// many pixels, which reads as banding. The dither below hides the contours;
// this stage adds codes to that luminance band in the first place.
//
// The lever is a slope boost confined to the luminance band the sky occupies.
// It is expressed as the difference of two logistics in log2 luminance:
//
//   gain(u) = strength * ( sigmoid(u / width) - sigmoid(u / (width*RELIEF)) )
//
// with u = log2(L / pivot). The narrow term adds `strength` EV of output
// range across the band; the wide term takes exactly the same amount back on
// either side, so the gain returns to 1 away from the pivot and content
// outside the band is untouched — this is a local contrast operator, not a
// global contrast or exposure change. It is deliberately not free: the range
// added inside the band is paid for by a shallow dip below it and a matching
// lift above it, both bounded by ~0.25 * strength EV.
//
// Three properties worth keeping:
//  * gain(pivot) is exactly 0, so the sky's *level* does not move — only its
//    spread about that level; the sky mean moves by about 0.3 codes.
//  * The gain is driven by luminance and applied to all three channels
//    equally, so hue and saturation are unchanged. Doing it per channel would
//    move the sky's color.
//  * The slope stays positive while strength < ~26 * width: the relief term
//    takes back up to ~0.038 * strength / width just outside the band. The
//    host caps strength at 25 * width (fillCompositingShaderData).
//
// The defaults center the band on a typical clear-sky post-curve luminance
// (pivot 0.118) and size the logistic's 10-90% transition (4.4 * width) to a
// sky spread of about 0.5 EV (width 0.12).
vec3 applyBandContrast(vec3 color, float strength, float pivot, float width)
{
  if(strength <= 0.0 || width <= 0.0)
    return color;

  // Give the range back over RELIEF times the boost width. Tighter is
  // cheaper: it confines the compensation to the immediate neighborhood of
  // the band instead of spreading it across the whole midtone range.
  const float RELIEF = 3.33;

  float u    = log2(max(luminance709(color), 1e-6) / max(pivot, 1e-6));
  float gain = strength * (1.0 / (1.0 + exp(-u / width)) - 1.0 / (1.0 + exp(-u / (width * RELIEF))));
  return color * exp2(gain);
}

// Extended sRGB OETF: toSrgb's curve, mirrored for negative values (sign and
// magnitude), so the whole extended range of scRGB HDR output is encoded.
vec3 toSrgbExtended(vec3 rgb)
{
  vec3 absRgb = abs(rgb);
  vec3 low    = absRgb * 12.92f;
  vec3 high   = mad(pow(absRgb, vec3(1.0F / 2.4F, 1.0F / 2.4F, 1.0F / 2.4F)), vec3(1.055F, 1.055F, 1.055F),
                    vec3(-0.055F, -0.055F, -0.055F));
  vec3 result = select(greaterThan(absRgb, vec3(0.0031308F, 0.0031308F, 0.0031308F)), high, low);
  return result * sign(rgb);
}

// ---------------------------------------------------------------------------
// Output dither
// ---------------------------------------------------------------------------
// Everything upstream of here is float: the RT output, the fog veil, DLSS-RR
// and this tone-mapping pass all carry the sky/cloud gradient smoothly. The
// image is only ever quantized once, at the very end, when the rgba16f result
// of this pass is converted to the 8-bit swap chain / capture surface.
//
// A shallow gradient plus a hard quantizer is exactly the recipe for false
// contours: a clear-sky ramp that spans one output code over ~100-160 px
// renders as ~100-160 px of one *flat* color, then a visible edge. DLSS-RR
// makes this worse, not better -- it removes the sampling noise that would
// otherwise have acted as an accidental dither.
//
// Adding sub-code noise before the quantizer trades those contours for noise
// below the visible threshold. Three deliberate choices:
//
//  * Triangular PDF spanning +/-1 code (the difference of two uniforms), not
//    a rectangular +/-0.5. Both remove the mean error, but a rectangular
//    dither leaves the error variance correlated with the signal, so contours
//    survive as rings of rougher noise; TPDF error is independent of the signal
//    at the cost of slightly more total noise.
//
//  * The amplitude tapers to zero within one code of either rail. A full TPDF
//    lifts an exactly-black pixel to code 1 with probability 1/8, which would
//    speckle the night sky and any clipped highlight. Nothing within one code
//    of a rail has a gradient to dither, so the taper costs nothing.
//
//  * The pattern is screen-static (no frameIndex term). A per-frame dither
//    would crawl, and it would hand DLSS-G and the video encoder an input
//    that changes where nothing moved. At 0.4 code rms a fixed pattern is
//    invisible, and it keeps captures reproducible.
uint32_t ditherHash(uvec3 v)
{
  uint32_t h = v.x * 0x9E3779B9u ^ v.y * 0x85EBCA6Bu ^ v.z * 0xC2B2AE35u;
  h ^= h >> 15;
  h *= 0x2545F491u;
  h ^= h >> 13;
  h *= 0x9E3779B1u;
  h ^= h >> 16;
  return h;
}

vec3 ditherNoise3(uvec2 pixel, uint32_t set)
{
  return vec3(float(ditherHash(uvec3(pixel, set * 3u + 0u))), float(ditherHash(uvec3(pixel, set * 3u + 1u))),
              float(ditherHash(uvec3(pixel, set * 3u + 2u))))
         * (1.0 / 4294967296.0);
}

// Triangular noise on [-1, 1] per channel, in units of one output code,
// faded out within one code of 0.0 and 1.0.
vec3 outputDither(uvec2 pixel, vec3 displayColor)
{
  vec3 tri  = ditherNoise3(pixel, 0u) - ditherNoise3(pixel, 1u);
  vec3 rail = clamp(min(displayColor, 1.0 - displayColor) * 255.0, 0.0, 1.0);
  return tri * rail;
}

// Extract bright pixels for bloom with soft knee
vec3 bloomExtract(vec3 color, float threshold)
{
  float luma = luminance709(color);

  float knee          = 0.8;
  float softThreshold = threshold * (1.0 - knee);

  float brightness = max(0.0, luma - softThreshold);
  float curve      = brightness * brightness / (4.0 * knee * threshold + 1e-4);

  float linearPart   = max(0.0, luma - threshold);
  float contribution = mix(curve, linearPart + curve * 0.5, smoothstep(threshold, threshold * 2.0, luma));

  return color * max(contribution / (luma + 1e-4), 0.0);
}

// 9-tap blur kernel - samples center, cardinals, and diagonals
// Breaks up the grid pattern that 4-tap Kawase creates
vec3 blur9Tap(ivec2 coord, ivec2 imgSize, float offset, bool readFromA)
{
  // Center sample (weight 4)
  ivec2 c = clamp(coord, ivec2(0, 0), imgSize - 1);

  // Cardinal samples (weight 2 each)
  ivec2 n = clamp(coord + ivec2(0, int32_t(-offset)), ivec2(0, 0), imgSize - 1);
  ivec2 s = clamp(coord + ivec2(0, int32_t(offset)), ivec2(0, 0), imgSize - 1);
  ivec2 e = clamp(coord + ivec2(int32_t(offset), 0), ivec2(0, 0), imgSize - 1);
  ivec2 w = clamp(coord + ivec2(int32_t(-offset), 0), ivec2(0, 0), imgSize - 1);

  // Diagonal samples (weight 1 each)
  ivec2 nw = clamp(coord + ivec2(int32_t(-offset), int32_t(-offset)), ivec2(0, 0), imgSize - 1);
  ivec2 ne = clamp(coord + ivec2(int32_t(offset), int32_t(-offset)), ivec2(0, 0), imgSize - 1);
  ivec2 sw = clamp(coord + ivec2(int32_t(-offset), int32_t(offset)), ivec2(0, 0), imgSize - 1);
  ivec2 se = clamp(coord + ivec2(int32_t(offset), int32_t(offset)), ivec2(0, 0), imgSize - 1);

  uint32_t slot = readFromA ? io.bloomASlot : io.bloomBSlot;

  vec3 result = COMPOSITING_IMAGE_LOAD(slot, c).rgb * 4.0 + COMPOSITING_IMAGE_LOAD(slot, n).rgb * 2.0
                + COMPOSITING_IMAGE_LOAD(slot, s).rgb * 2.0 + COMPOSITING_IMAGE_LOAD(slot, e).rgb * 2.0
                + COMPOSITING_IMAGE_LOAD(slot, w).rgb * 2.0 + COMPOSITING_IMAGE_LOAD(slot, nw).rgb
                + COMPOSITING_IMAGE_LOAD(slot, ne).rgb + COMPOSITING_IMAGE_LOAD(slot, sw).rgb
                + COMPOSITING_IMAGE_LOAD(slot, se).rgb;

  return result / 16.0;  // Total weight = 4 + 4*2 + 4*1 = 16
}

// Primary-ray distance recovered from the haze guide in the pre-DLSS color
// alpha: a linear world-space distance whatever depth mode DLSS runs in, and not
// quantized by the guide cleanup. The coverage ramp is divided back out from the
// same render-resolution masks fog_apply folded it in from; re-reading them here
// is safe because the result only sizes a blur radius, never draws an edge.
float sampleFogRayDistance(ivec2 outputCoord, ivec2 outputSize, ivec2 renderSize)
{
  vec2  uv          = (vec2(outputCoord) + 0.5) / vec2(outputSize);
  ivec2 renderCoord = ivec2(uv * vec2(renderSize));
  renderCoord       = clamp(renderCoord, ivec2(0, 0), renderSize - 1);
  float hazeGuide   = COMPOSITING_IMAGE_LOAD(io.inAtmosphereDistanceSlot, renderCoord).a;

  float cloudCoverage = 1.0 - clamp(COMPOSITING_IMAGE_LOAD(io.inSpecularAlbedoSlot, renderCoord).a, 0.0, 1.0);
  float skyness       = 1.0 - clamp(COMPOSITING_IMAGE_LOAD(io.inDiffuseAlbedoSlot, renderCoord).a, 0.0, 1.0);

  return hazeDistanceFromGuide(COMPOSITING_FRAME_INFO.viewPos, primaryRayDirection(uv), hazeGuide,
                               hazeCoverageRamp(cloudCoverage, skyness));
}

// Sample froxel data to get transmittance at a given depth
// Returns transmittance (0 = fully opaque fog, 1 = clear)
float sampleFroxelTransmittance(vec2 screenPos, float linearDepth, float nearPlane, float farPlane, uvec3 gridRes, uint32_t tileSize)
{
  // Froxel XY is allocated at render resolution. screenPos must therefore
  // also be in render-resolution pixels, not post-DLSS output pixels.
  vec2 froxelExtent = vec2(gridRes.xy) * float(tileSize);
  vec3 froxelUV;
  froxelUV.xy = clamp(screenPos / max(froxelExtent, vec2(1.0, 1.0)), vec2(0.0, 0.0), vec2(1.0, 1.0));

  // Z uses the same logarithmic distribution as froxel_volumetrics.comp.hlsl.
  float logNear  = log(max(nearPlane, 0.1));
  float logFar   = log(max(farPlane, 1.0));
  float logDepth = log(max(linearDepth, nearPlane));
  froxelUV.z     = clamp((logDepth - logNear) / (logFar - logNear), 0.0, 1.0);

  // Sample froxel data - alpha channel contains transmittance
  vec4 froxelData = HEAP_TEX_SAMPLE_3D(io.froxelDataTexSlot, io.froxelDataSamplerSlot, froxelUV);
  return clamp(froxelData.a, 0.001, 1.0);
}


// Global eye-adaptation factor from the previous frame's luminance statistics,
// keeping the highlight statistic below the knee after the user exposure bias.
float globalAdaptationFactor()
{
  float prevRadiance       = 1.0;
  float highlightLuminance = 1.0;
  if(COMPOSITING_CONSTANTS.hdrOutput == 0 && COMPOSITING_CONSTANTS.frameIndex != 0)
  {
    prevRadiance = clamp(exp(READBACK_LOAD(TERRAIN_SHADER_OUTPUT_PREVIOUS_AVERAGE_RADIANCE_OFFSET)), eyeAdaptationMin, eyeAdaptationMax);
    highlightLuminance = exp(READBACK_LOAD(TERRAIN_SHADER_OUTPUT_PREVIOUS_HIGHLIGHT_LOG_LUMINANCE_OFFSET));
  }
  float adaptationFactor = clamp(COMPOSITING_CONSTANTS.exposure / prevRadiance, 1.0 / 256.0, 256.0);
  float safeMax          = toneCurveKnee / max(highlightLuminance * exp2(COMPOSITING_CONSTANTS.tmExposure), 1e-3);
  return max(min(adaptationFactor, safeMax), 1.0 / 256.0);
}

// Fixed-cost blur driven by combined fog, dust, and cloud optical depth.
vec3 applyVisibilityBlur(ivec2 coord, ivec2 imgSize, ivec2 renderSize, float blurStrength, float nearPlane, float farPlane, uvec3 gridRes, uint32_t tileSize)
{
  // Read center pixel from the PRE-COPIED buffer (not the output buffer)
  vec3 centerColor = COMPOSITING_IMAGE_LOAD(io.fogBlurSlot, coord).rgb;

  // Validate center color
  if(any(isnan(centerColor)) || any(isinf(centerColor)))
    return vec3(0.0, 0.0, 0.0);

  vec2  outputUV    = (vec2(coord) + 0.5) / vec2(imgSize);
  ivec2 renderCoord = clamp(ivec2(outputUV * vec2(renderSize)), ivec2(0, 0), renderSize - 1);
  float cloudTransmittance = clamp(COMPOSITING_IMAGE_LOAD(io.inSpecularAlbedoSlot, renderCoord).a, 0.001, 1.0);

  float rayDistance = sampleFogRayDistance(coord, imgSize, renderSize);
  if(isnan(rayDistance) || isinf(rayDistance) || rayDistance <= nearPlane)
  {
    // Clouded sky rays without an endpoint use the full view interval.
    if(cloudTransmittance >= 0.999)
      return centerColor;
    rayDistance = farPlane * 0.999;
  }

  // Cloud endpoints and geometry past the fog range stay inside the froxel
  // grid's far plane.
  rayDistance = min(rayDistance, farPlane * 0.999);

  vec2  renderScreenPos  = outputUV * vec2(renderSize);
  float fogTransmittance = 1.0;
  if(COMPOSITING_CONSTANTS.fogBlurHasFroxel != 0u)
    fogTransmittance = sampleFroxelTransmittance(renderScreenPos, rayDistance, nearPlane, farPlane, gridRes, tileSize);

  // Alpha carries primary-ray cloud transmittance.
  float transmittance = max(fogTransmittance * cloudTransmittance, 0.001);

  // Accumulated forward scattering grows with optical depth. Map it to a
  // visible pixel radius and fade continuously to zero in clear air. The
  // coefficient is calibrated so the default 0.5 setting is a clearly
  // visible medium blur rather than a sub-pixel effect in typical fog.
  float opticalDepth = -log(max(transmittance, 0.001));
  float blurRadius   = clamp(opticalDepth * blurStrength * 12.0, 0.0, 6.0);
  if(blurRadius < 0.02)
    return centerColor;

  // Tap spacing controls the radius of this fixed nine-tap tent filter.
  int32_t tapOffset = max(1, int32_t(round(blurRadius)));
  ivec2   lo        = ivec2(0, 0);
  ivec2   hi        = imgSize - 1;

  // Edge taps (weight 2) first, then the corners (weight 1).
  const ivec2 kTapDirs[8] = {ivec2(0, -1), ivec2(0, 1),   ivec2(1, 0), ivec2(-1, 0),
                             ivec2(1, -1), ivec2(-1, -1), ivec2(1, 1), ivec2(-1, 1)};
  const vec3  kLum        = vec3(0.2126, 0.7152, 0.0722);
  float       centerLum   = dot(centerColor, kLum);
  vec3        taps[8];
  float       tapLums[8];
  float       maxLum    = centerLum;  // brightest of the nine taps
  float       secondLum = 0.0;        // second brightest
  for(int i = 0; i < 8; ++i)
  {
    taps[i]    = COMPOSITING_IMAGE_LOAD(io.fogBlurSlot, clamp(coord + kTapDirs[i] * tapOffset, lo, hi)).rgb;
    tapLums[i] = dot(taps[i], kLum);
    secondLum  = max(secondLum, min(maxLum, tapLums[i]));
    maxLum     = max(maxLum, tapLums[i]);
  }

  // A neighbor tap is no brighter than the brightest other tap, so a lone spark
  // leaves no dots, nor than the tone curve's knee unless the center is, so the
  // sun keeps its round shape instead of spreading into a lobed blob.
  float whiteLum = max(centerLum, toneCurveKnee / (globalAdaptationFactor() * exp2(COMPOSITING_CONSTANTS.tmExposure)));
  vec3  filtered = centerColor * 4.0;
  for(int i = 0; i < 8; ++i)
  {
    float limit = min(tapLums[i] >= maxLum ? secondLum : maxLum, whiteLum);
    filtered += (tapLums[i] > limit ? taps[i] * (limit / tapLums[i]) : taps[i]) * (i < 4 ? 2.0 : 1.0);
  }
  filtered *= 1.0 / 16.0;
  if(any(isnan(filtered)) || any(isinf(filtered)))
    filtered = centerColor;

  return mix(centerColor, filtered, smoothstep(0.02, 1.0, blurRadius));
}

vec3 toneMapAndGrade(vec3  hdrColor,
                     float exposureEV,
                     float temperatureK,
                     float tint,
                     float saturation,
                     float vibrance,
                     float shadowBias,
                     float midBias,
                     float highlightBias,
                     vec3  coolColor,
                     vec3  warmColor,
                     float balance)
{
  vec3 color = hdrColor * exp2(exposureEV);

  vec3 wb = whiteBalanceRGB(temperatureK);
  wb.g *= (1.0 - tint * 0.1);
  wb.b *= (1.0 + tint * 0.1);
  color *= wb;

  color = saturate(applyToneCurve(color));
  color = saturate(applyBandContrast(color, COMPOSITING_CONSTANTS.tmBandContrast, COMPOSITING_CONSTANTS.tmBandPivot,
                                     COMPOSITING_CONSTANTS.tmBandWidth));

  color = adjustSaturation(color, saturation);
  color = adjustVibrance(color, vibrance);

  color = smhAdjust(color, shadowBias, midBias, highlightBias);

  color = splitToning(color, coolColor, warmColor, balance);

  return saturate(color);
}

// 2D workgroup for better cache locality
COMPUTE_ENTRY(main, COMPOSITING_BLOCK_SIZE_X, COMPOSITING_BLOCK_SIZE_Y, 1)
{
  ivec2    coord          = ivec2(gl_GlobalInvocationID.xy);
  uint32_t passId         = COMPOSITING_CONSTANTS.passId;
  uint32_t modeFlags      = COMPOSITING_CONSTANTS.modeFlags;
  float    bloomIntensity = COMPOSITING_CONSTANTS.bloomIntensity;

  // Extract bloom and downsample by BLOOM_DOWNSCALE per axis -> write to bloomA
  if(passId == PASS_BLOOM_EXTRACT)
  {
    ivec2 bloomSize = ivec2(COMPOSITING_CONSTANTS.bloomWidth, COMPOSITING_CONSTANTS.bloomHeight);
    if(coord.x >= bloomSize.x || coord.y >= bloomSize.y)
      return;

    if((modeFlags == MODE_BEAUTY_GI || modeFlags == MODE_UPDATED_PARTITIONS) && bloomIntensity > 0.0)
    {
      // Box-filter the BLOOM_DOWNSCALE x BLOOM_DOWNSCALE full-res block
      ivec2 fullResCoord = coord * BLOOM_DOWNSCALE;
      vec3  sum          = vec3(0.0, 0.0, 0.0);

      float prevRadiance;
      if(COMPOSITING_CONSTANTS.hdrOutput != 0)
      {
        prevRadiance = 1.0;
      }
      else
      {
        prevRadiance = exp(READBACK_LOAD(TERRAIN_SHADER_OUTPUT_PREVIOUS_AVERAGE_RADIANCE_OFFSET));
        prevRadiance = clamp(prevRadiance, eyeAdaptationMin, eyeAdaptationMax);
        if(COMPOSITING_CONSTANTS.frameIndex == 0)
          prevRadiance = 1.0;
      }

      float adaptationFactor = COMPOSITING_CONSTANTS.exposure / prevRadiance;
      adaptationFactor       = clamp(adaptationFactor, 1.0 / 256.0, 256.0);
      float adaptedExposure  = log2(adaptationFactor);

      for(int32_t dy = 0; dy < BLOOM_DOWNSCALE; dy++)
      {
        for(int32_t dx = 0; dx < BLOOM_DOWNSCALE; dx++)
        {
          ivec2 srcCoord = fullResCoord + ivec2(dx, dy);
          srcCoord = min(srcCoord, ivec2(COMPOSITING_CONSTANTS.fullResWidth - 1, COMPOSITING_CONSTANTS.fullResHeight - 1));
          vec4 pixel     = COMPOSITING_IMAGE_LOAD(io.aoImageSlot, srcCoord);
          vec3 hdrColor  = pixel.rgb * exp2(adaptedExposure);
          vec3 extracted = bloomExtract(hdrColor, COMPOSITING_CONSTANTS.bloomThreshold);

          // Per-pixel cap, scaled to preserve hue. See bloomMaxLuminance in
          // render_shaderio.h for why this and not the star brightness.
          float maxLuma = COMPOSITING_CONSTANTS.bloomMaxLuminance;
          if(maxLuma > 0.0)
          {
            float extractedLuma = luminance709(extracted);
            if(extractedLuma > maxLuma)
              extracted *= maxLuma / extractedLuma;
          }

          sum += extracted;
        }
      }

      vec3 avgBloom = sum / float(BLOOM_DOWNSCALE * BLOOM_DOWNSCALE);
      COMPOSITING_IMAGE_STORE(io.bloomASlot, coord, vec4(avgBloom, 1.0));
    }
    return;
  }

  // Kawase blur iterations (ping-pong between bloomA and bloomB)
  // Each iteration increases the blur radius progressively
  if(passId >= PASS_KAWASE_BLUR_FIRST && passId <= PASS_KAWASE_BLUR_LAST)
  {
    ivec2 bloomSize = ivec2(COMPOSITING_CONSTANTS.bloomWidth, COMPOSITING_CONSTANTS.bloomHeight);
    if(coord.x >= bloomSize.x || coord.y >= bloomSize.y)
      return;

    if((modeFlags == MODE_BEAUTY_GI || modeFlags == MODE_UPDATED_PARTITIONS) && bloomIntensity > 0.0)
    {
      // Blur offset increases with each iteration for progressive blur
      // bloomRadius controls the overall spread
      float offset = (float(COMPOSITING_CONSTANTS.kawaseIteration) + 1.0) * COMPOSITING_CONSTANTS.bloomRadius;

      // Ping-pong: even iterations read A (the bloom extract writes A) and write
      // B, odd iterations read B and write A.
      bool readFromA = (COMPOSITING_CONSTANTS.kawaseIteration & 1u) == 0u;
      vec3 blurred   = blur9Tap(coord, bloomSize, offset, readFromA);

      if(readFromA)
        COMPOSITING_IMAGE_STORE(io.bloomBSlot, coord, vec4(blurred, 1.0));
      else
        COMPOSITING_IMAGE_STORE(io.bloomASlot, coord, vec4(blurred, 1.0));
    }
    return;
  }

  // Tone mapping pass: fog blur, atmospheric haze, eye-adaptation metering, bloom
  // upsample & composite, tone curve and grading.
  //
  // Fog itself is not composited here: fog_apply.comp.hlsl composites it in place
  // BEFORE DLSS-RR and fogs the RR albedo guides by the same per-pixel
  // transmittance, so RR denoises the fog and the inscatter never picks up
  // surface albedo.
  if(passId == PASS_TONEMAPPING)
  {
    uint32_t fullResX = COMPOSITING_CONSTANTS.fullResWidth;
    uint32_t fullResY = COMPOSITING_CONSTANTS.fullResHeight;

    if(coord.x >= int32_t(fullResX) || coord.y >= int32_t(fullResY))
      return;

    // Guide buffer visualization (texture fetch handles render->output resolution mismatch)
    uint guideVizMode     = COMPOSITING_CONSTANTS.guideVizMode & GUIDE_VIZ_MODE_MASK;
    bool depthIsLinearViz = (COMPOSITING_CONSTANTS.guideVizMode & GUIDE_VIZ_DEPTH_IS_LINEAR) != 0u;
    if(guideVizMode != GUIDE_VIZ_OFF)
    {
      vec2 uv       = (vec2(coord) + 0.5) / vec2(fullResX, fullResY);
      vec3 vizColor = vec3(0.0, 0.0, 0.0);

      if(guideVizMode == GUIDE_VIZ_DEPTH)
      {
        float depth = GUIDE_SAMPLE(io.inDepthSlot, uv).r;
        if(depthIsLinearViz)
        {
          float farPlane = max(COMPOSITING_CONSTANTS.fogFarPlane, 100.0);
          float linearD  = clamp(depth / farPlane, 0.0, 1.0);
          // Linear mode: white near, black far.
          vizColor = vec3(1.0 - linearD, 1.0 - linearD, 1.0 - linearD);
        }
        else
        {
          float hwDepth = clamp(depth, 0.0, 1.0);
          // HW depth mode is highly non-linear; expand contrast near the camera.
          float viz = 1.0 - pow(hwDepth, 32.0);
          vizColor  = vec3(viz, viz, viz);
        }
      }
      else if(guideVizMode == GUIDE_VIZ_NORMALS)
      {
        vec3 normal = GUIDE_SAMPLE(io.inNormalRoughnessSlot, uv).rgb;
        vizColor    = normal * 0.5 + 0.5;
      }
      else if(guideVizMode == GUIDE_VIZ_ROUGHNESS)
      {
        float roughness = GUIDE_SAMPLE(io.inNormalRoughnessSlot, uv).a;
        vizColor        = vec3(roughness, roughness, roughness);
      }
      else if(guideVizMode == GUIDE_VIZ_MOTION_VECTORS)
      {
        vec2  mv    = GUIDE_SAMPLE(io.inMotionVectorSlot, uv).rg;
        float mvLen = length(mv);
        vizColor    = vec3(abs(mv.x), abs(mv.y), mvLen) * 50.0;
        vizColor    = clamp(vizColor, 0.0, 1.0);
      }
      else if(guideVizMode == GUIDE_VIZ_DIFFUSE_ALBEDO)
      {
        vizColor = GUIDE_SAMPLE(io.inDiffuseAlbedoSlot, uv).rgb;
      }
      else if(guideVizMode == GUIDE_VIZ_SPECULAR_ALBEDO)
      {
        vizColor = GUIDE_SAMPLE(io.inSpecularAlbedoSlot, uv).rgb;
      }

      // With accumulation on, the out image is the HDR history: the view goes to
      // the displayed AO image, as in the tonemap branches.
      if(COMPOSITING_CONSTANTS.useAccumulation != 0u)
        COMPOSITING_IMAGE_STORE(io.aoImageSlot, coord, vec4(vizColor, 1.0));
      else
        COMPOSITING_IMAGE_STORE(io.outImageSlot, coord, vec4(vizColor, 1.0));
      return;
    }

    if(modeFlags == MODE_BEAUTY_GI || modeFlags == MODE_UPDATED_PARTITIONS)
    {
      // Post-DLSS depth-dependent fog blur. Neighbors are read from the
      // pre-copied buffer so the in-place write below cannot race with them.
      vec4 aoPixel = COMPOSITING_IMAGE_LOAD(io.aoImageSlot, coord);
      vec3 blurredColor;
      if(COMPOSITING_CONSTANTS.fogBlurEnabled != 0 && COMPOSITING_CONSTANTS.fogBlur > 0.0)
      {
        ivec2 outputSize = ivec2(fullResX, fullResY);
        ivec2 renderSize = ivec2(COMPOSITING_CONSTANTS.renderWidth, COMPOSITING_CONSTANTS.renderHeight);
        uvec3 gridRes =
            uvec3(COMPOSITING_CONSTANTS.froxelGridX, COMPOSITING_CONSTANTS.froxelGridY, COMPOSITING_CONSTANTS.froxelGridZ);
        blurredColor = applyVisibilityBlur(coord, outputSize, renderSize, COMPOSITING_CONSTANTS.fogBlur,
                                           COMPOSITING_CONSTANTS.fogNearPlane, COMPOSITING_CONSTANTS.fogFarPlane,
                                           gridRes, COMPOSITING_CONSTANTS.froxelTileSize);
      }
      else
      {
        blurredColor = aoPixel.rgb;
      }

      blurredColor = applyPostDlssAtmosphericHaze(blurredColor, coord, ivec2(fullResX, fullResY), aoPixel.a);

      vec4 imagePixel = vec4(blurredColor, aoPixel.a);

      if(COMPOSITING_CONSTANTS.hdrOutput == 0)
      {
        // Eye adaptation (SDR only): every wave writes its luminance sum and
        // maximum to its own slot of the partials buffer; PASS_ADAPTATION
        // reduces them. A float atomic on one shared address per wave would be a
        // compare-exchange loop on D3D12 and serialize the whole pass.
        float pixelLuminance = log(1e-4 + luminance709(imagePixel.xyz));
        bool  countPixel     = !isnan(pixelLuminance) && COMPOSITING_CONSTANTS.frameIndex != 0;
        float lumaSum        = countPixel ? min(10.0, pixelLuminance) : 0.0;
        float lumaMax        = countPixel ? lumaSum : -1e30;
        float waveSum        = subgroupAdd(lumaSum);
        float waveMax        = subgroupMax(lumaMax);
        // subgroupElect: lane 0 may be outside this branch, and its partial would be lost.
        // The wave maximum is weighted by the wave size so the adaptation pass
        // averages it per pixel whatever wave size the dispatch ran with.
        if(subgroupElect() && gl_SubgroupID < io.lumaPartialsPerGroup)
        {
          uint32_t groupsX = (fullResX + COMPOSITING_BLOCK_SIZE_X - 1u) / COMPOSITING_BLOCK_SIZE_X;
          uint32_t entry   = (gl_WorkGroupID.y * groupsX + gl_WorkGroupID.x) * io.lumaPartialsPerGroup + gl_SubgroupID;
          addrStore<vec2>(io.lumaPartialsAddress, entry, vec2(waveSum, waveMax > -1e29 ? waveMax * float(gl_SubgroupSize) : 0.0));
        }
      }

      float adaptedExposure = log2(globalAdaptationFactor());

      // Local exposure is derived exclusively from the low-frequency luminance
      // base. Fine detail remains in the post-DLSS color and is not reintroduced
      // by the tone-mapping pass.
      if(COMPOSITING_CONSTANTS.localAdaptStrength > 0.0)
      {
        vec2  localAdaptUv = (vec2(coord) + 0.5) / vec2(fullResX, fullResY);
        ivec2 baseSize = (ivec2(fullResX, fullResY) + ivec2(LOCAL_EXPOSURE_DOWNSCALE - 1, LOCAL_EXPOSURE_DOWNSCALE - 1))
                         / LOCAL_EXPOSURE_DOWNSCALE;
        vec2     baseCoord    = localAdaptUv * vec2(baseSize);
        uint32_t historySlot  = (COMPOSITING_CONSTANTS.localAdaptFrameIndex & 1u) == 0u ? io.localBaseHistoryASlot :
                                                                                          io.localBaseHistoryBSlot;
        float    localLogLuma = sampleLocalBase(historySlot, baseCoord, baseSize);

        float localRadiance = exp(localLogLuma);
        localRadiance       = clamp(localRadiance, eyeAdaptationMin, eyeAdaptationMax);

        float localFactor   = COMPOSITING_CONSTANTS.exposure / localRadiance;
        localFactor         = clamp(localFactor, 1.0 / 256.0, 256.0);
        float localExposure = log2(localFactor);

        // Softly bound the local/global difference. A hard EV clamp creates
        // flat plateaus whose borders become visible as exposure bands; tanh
        // has the same finite range but keeps the field and its derivative
        // continuous everywhere.
        const float maxAdaptEV     = 2.0;
        float       localDeltaEV   = localExposure - adaptedExposure;
        float       limitedDeltaEV = maxAdaptEV * tanh(localDeltaEV / maxAdaptEV);
        adaptedExposure += limitedDeltaEV * COMPOSITING_CONSTANTS.localAdaptStrength;
      }

      vec3 hdrColor = imagePixel.xyz * exp2(adaptedExposure);

      // Add upsampled bloom with smooth bicubic-like filtering
      if(bloomIntensity > 0.0)
      {
        // Calculate UV for bloom buffer sampling
        vec2 bloomUV    = (vec2(coord) + 0.5) / vec2(fullResX, fullResY);
        vec2 bloomCoord = bloomUV * vec2(COMPOSITING_CONSTANTS.bloomWidth, COMPOSITING_CONSTANTS.bloomHeight) - 0.5;

        ivec2 bloomSize = ivec2(COMPOSITING_CONSTANTS.bloomWidth, COMPOSITING_CONSTANTS.bloomHeight);
        ivec2 baseCoord = ivec2(floor(bloomCoord));
        vec2  f         = bloomCoord - vec2(baseCoord);

        // Smooth Hermite interpolation weights for better quality
        vec2 w = f * f * (3.0 - 2.0 * f);

        // Sample 4 points for bilinear with smoothstep weights
        ivec2 c00 = clamp(baseCoord, ivec2(0, 0), bloomSize - 1);
        ivec2 c10 = clamp(baseCoord + ivec2(1, 0), ivec2(0, 0), bloomSize - 1);
        ivec2 c01 = clamp(baseCoord + ivec2(0, 1), ivec2(0, 0), bloomSize - 1);
        ivec2 c11 = clamp(baseCoord + ivec2(1, 1), ivec2(0, 0), bloomSize - 1);

        // Read from final bloom buffer (depends on iteration count parity)
        uint32_t bloomSlot = ((COMPOSITING_CONSTANTS.kawaseIterationCount & 1u) == 1u) ? io.bloomBSlot : io.bloomASlot;
        vec3     s00       = COMPOSITING_IMAGE_LOAD(bloomSlot, c00).rgb;
        vec3     s10       = COMPOSITING_IMAGE_LOAD(bloomSlot, c10).rgb;
        vec3     s01       = COMPOSITING_IMAGE_LOAD(bloomSlot, c01).rgb;
        vec3     s11       = COMPOSITING_IMAGE_LOAD(bloomSlot, c11).rgb;

        // Smooth interpolation reduces blocky artifacts
        vec3 bloomValue = mix(mix(s00, s10, w.x), mix(s01, s11, w.x), w.y);
        hdrColor += bloomValue * bloomIntensity;
      }

      // Tone mapping parameters from the parameter buffer
      vec3 tmCool = vec3(COMPOSITING_CONSTANTS.tmCoolR, COMPOSITING_CONSTANTS.tmCoolG, COMPOSITING_CONSTANTS.tmCoolB);
      vec3 tmWarm = vec3(COMPOSITING_CONSTANTS.tmWarmR, COMPOSITING_CONSTANTS.tmWarmG, COMPOSITING_CONSTANTS.tmWarmB);

      if(COMPOSITING_CONSTANTS.hdrOutput != 0)
      {
        // HDR path: scRGB output for HDR displays / HDR capture.
        // hdrOutput == 1: linear scRGB (no transfer function)
        // hdrOutput == 2: nonlinear scRGB (sRGB OETF applied)
        // In scRGB, 1.0 linear = 80 cd/m².
        float paperWhiteScale = max(COMPOSITING_CONSTANTS.hdrPaperWhite, 1.0) / 80.0;
        // Peak at or below paper white would leave the shoulder with no range.
        float peakScale = max(COMPOSITING_CONSTANTS.hdrPeakNits / 80.0, paperWhiteScale * 1.01);

        vec3 color = hdrColor * exp2(COMPOSITING_CONSTANTS.tmExposure);

        vec3 wb = whiteBalanceRGB(COMPOSITING_CONSTANTS.tmTemperature);
        wb.g *= (1.0 - COMPOSITING_CONSTANTS.tmTint * 0.1);
        wb.b *= (1.0 + COMPOSITING_CONSTANTS.tmTint * 0.1);
        color *= wb;

        color = smhAdjust(color, COMPOSITING_CONSTANTS.tmShadows, COMPOSITING_CONSTANTS.tmMidtones,
                          COMPOSITING_CONSTANTS.tmHighlights);
        color = splitToning(color, tmCool, tmWarm, COMPOSITING_CONSTANTS.tmBalance);

        // Scale to scRGB units: scene value 1.0 -> paperWhiteScale
        color *= paperWhiteScale;

        // Toe curve: push shadows darker to increase perceived contrast.
        float L           = luminance709(color);
        float normalizedL = L / paperWhiteScale;
        if(normalizedL > 0.0 && normalizedL < 1.0)
        {
          float contrastGamma = 1.15;
          float adjustedNorm  = pow(normalizedL, contrastGamma);
          color *= adjustedNorm / normalizedL;
        }

        // Shoulder-only highlight compression (luminance-based).
        L = luminance709(color);
        if(L > paperWhiteScale)
        {
          float over  = L - paperWhiteScale;
          float range = peakScale - paperWhiteScale;
          float Lout  = paperWhiteScale + range * over / (over + range);
          color *= Lout / L;
        }

        // Gently desaturate highlights approaching peak brightness
        float highlightLuma = luminance709(color);
        float desatAmount   = smoothstep(paperWhiteScale, peakScale, highlightLuma);
        color               = mix(color, vec3(highlightLuma, highlightLuma, highlightLuma), desatAmount * 0.5);

        color = adjustSaturation(color, COMPOSITING_CONSTANTS.tmSaturation);
        color = adjustVibrance(color, COMPOSITING_CONSTANTS.tmVibrance);

        color = max(color, vec3(0.0, 0.0, 0.0));

        if(COMPOSITING_CONSTANTS.hdrOutput == 2)
          color = toSrgbExtended(color);  // nonlinear scRGB: apply sRGB OETF

        imagePixel.xyz = color;
        // When accumulation is on, write to imageAO so image (eOutImage) is preserved as HDR history for fog
        if(COMPOSITING_CONSTANTS.useAccumulation != 0u)
          COMPOSITING_IMAGE_STORE(io.aoImageSlot, coord, imagePixel);
        else
          COMPOSITING_IMAGE_STORE(io.outImageSlot, coord, imagePixel);
      }
      else
      {
        // SDR path
        imagePixel.xyz = toneMapAndGrade(hdrColor, COMPOSITING_CONSTANTS.tmExposure, COMPOSITING_CONSTANTS.tmTemperature,
                                         COMPOSITING_CONSTANTS.tmTint, COMPOSITING_CONSTANTS.tmSaturation,
                                         COMPOSITING_CONSTANTS.tmVibrance, COMPOSITING_CONSTANTS.tmShadows,
                                         COMPOSITING_CONSTANTS.tmMidtones, COMPOSITING_CONSTANTS.tmHighlights, tmCool,
                                         tmWarm, COMPOSITING_CONSTANTS.tmBalance);

        imagePixel.xyz = toSrgb(imagePixel.xyz);
        // Dither in the display-encoded space, i.e. the space the 8-bit
        // conversion actually quantizes. Doing it before toSrgb would put a
        // uniform perturbation through a non-uniform curve and give the
        // shadows several codes of noise while leaving the highlights
        // undithered. The HDR branch above is deliberately left alone: its
        // output code size depends on the HDR swap-chain format, which is not
        // visible from here, and at 10 bits or fp16 there is nothing to fix.
        imagePixel.xyz = clamp(imagePixel.xyz + outputDither(gl_GlobalInvocationID.xy, imagePixel.xyz) * (1.0 / 255.0), 0.0, 1.0);
        if(COMPOSITING_CONSTANTS.useAccumulation != 0u)
          COMPOSITING_IMAGE_STORE(io.aoImageSlot, coord, imagePixel);
        else
          COMPOSITING_IMAGE_STORE(io.outImageSlot, coord, imagePixel);
      }
      return;
    }
    else if(modeFlags == MODE_WIREFRAME)
    {
      vec4 imagePixel = COMPOSITING_IMAGE_LOAD(io.outImageSlot, coord);

      vec3 finalColor = imagePixel.xyz * step(1. / 32., imagePixel.a);

      COMPOSITING_IMAGE_STORE(io.outImageSlot, coord, vec4(finalColor, 1.0));
    }
    // Every other mode (the aux and minimal views): the raygen already wrote
    // the final display color, so the image is left as-is.

    return;
  }

  // Eye adaptation pass (one workgroup, SDR only — HDR bypasses adaptation)
  if(passId == PASS_ADAPTATION && COMPOSITING_CONSTANTS.hdrOutput == 0)
  {
    // Reduce the per-wave partials of PASS_TONEMAPPING over the whole group.
    const uint32_t fullResX = COMPOSITING_CONSTANTS.fullResWidth;
    const uint32_t fullResY = COMPOSITING_CONSTANTS.fullResHeight;
    const uint32_t groupsX  = (fullResX + COMPOSITING_BLOCK_SIZE_X - 1u) / COMPOSITING_BLOCK_SIZE_X;
    const uint32_t groupsY  = (fullResY + COMPOSITING_BLOCK_SIZE_Y - 1u) / COMPOSITING_BLOCK_SIZE_Y;
    const uint32_t entries  = groupsX * groupsY * io.lumaPartialsPerGroup;

    // One workgroup reads every partial, so the loop is load-latency bound:
    // independent accumulators keep kLoadsInFlight loads in flight per thread.
    static const uint32_t kLoadsInFlight = 8u;
    const uint32_t        stride         = COMPOSITING_BLOCK_SIZE_X * COMPOSITING_BLOCK_SIZE_Y;
    vec2                  partial[kLoadsInFlight];
    [unroll] for(uint32_t k = 0u; k < kLoadsInFlight; k++)
      partial[k] = vec2(0.0, 0.0);
    uint32_t i = gl_LocalInvocationIndex;
    for(; i + (kLoadsInFlight - 1u) * stride < entries; i += kLoadsInFlight * stride)
    {
      [unroll] for(uint32_t k = 0u; k < kLoadsInFlight; k++)
        partial[k] += addrLoad<vec2>(io.lumaPartialsAddress, i + k * stride);
    }
    for(; i < entries; i += stride)
      partial[0] += addrLoad<vec2>(io.lumaPartialsAddress, i);
    vec2 total = vec2(0.0, 0.0);
    [unroll] for(uint32_t k = 0u; k < kLoadsInFlight; k++)
      total += partial[k];
    total = vec2(subgroupAdd(total.x), subgroupAdd(total.y));
    if(gl_SubgroupInvocationID == 0)
      s_lumaPartials[gl_SubgroupID] = total;
    GroupMemoryBarrierWithGroupSync();

    if(gl_LocalInvocationIndex == 0)
    {
      total = vec2(0.0, 0.0);
      for(uint32_t i = 0; i < gl_NumSubgroups; i++)
        total += s_lumaPartials[i];
      const float pixelCount          = float(fullResX * fullResY);
      const float currLog             = total.x / max(pixelCount, 1.0);
      const float currentHighlightLog = total.y / max(pixelCount, 1.0);
      if(COMPOSITING_CONSTANTS.frameIndex == 0)
      {
        READBACK_STORE(TERRAIN_SHADER_OUTPUT_PREVIOUS_AVERAGE_RADIANCE_OFFSET, 0.0);
        READBACK_STORE(TERRAIN_SHADER_OUTPUT_CURRENT_AVERAGE_RADIANCE_OFFSET, 0.0);
        READBACK_STORE(TERRAIN_SHADER_OUTPUT_PREVIOUS_HIGHLIGHT_LOG_LUMINANCE_OFFSET, 0.0);
        READBACK_STORE(TERRAIN_SHADER_OUTPUT_CURRENT_HIGHLIGHT_LOG_LUMINANCE_OFFSET, 0.0);
        return;
      }

      float prevLog = READBACK_LOAD(TERRAIN_SHADER_OUTPUT_PREVIOUS_AVERAGE_RADIANCE_OFFSET);

      // Eye adaptation rates (light adaptation faster than dark)
      float realisticAdaptationRate;
      if(currLog > prevLog)
      {
        realisticAdaptationRate = 0.018;
      }
      else
      {
        realisticAdaptationRate = 0.006;
      }

      // Map the normalized UI control continuously to the light/dark response.
      // Zero freezes adaptation; one selects the fastest smoothed response.
      float normalizedSpeed     = clamp(COMPOSITING_CONSTANTS.visualAdaptationSpeed, 0.0, 1.0);
      float speedFactor         = normalizedSpeed * normalizedSpeed * 6.25;
      float finalAdaptationRate = clamp(realisticAdaptationRate * speedFactor, 0.0, 1.0);

      float adaptedLog = prevLog * max(0.0, (1.0 - finalAdaptationRate)) + currLog * min(1.0, finalAdaptationRate);
      adaptedLog       = clamp(adaptedLog, -10.0, 10.0);

      READBACK_STORE(TERRAIN_SHADER_OUTPUT_PREVIOUS_AVERAGE_RADIANCE_OFFSET, adaptedLog);
      READBACK_STORE(TERRAIN_SHADER_OUTPUT_CURRENT_AVERAGE_RADIANCE_OFFSET, 0.0);

      float previousHighlightLog = READBACK_LOAD(TERRAIN_SHADER_OUTPUT_PREVIOUS_HIGHLIGHT_LOG_LUMINANCE_OFFSET);
      float adaptedHighlightLog  = mix(previousHighlightLog, currentHighlightLog, finalAdaptationRate);

      READBACK_STORE(TERRAIN_SHADER_OUTPUT_PREVIOUS_HIGHLIGHT_LOG_LUMINANCE_OFFSET, clamp(adaptedHighlightLog, -10.0, 10.0));
      READBACK_STORE(TERRAIN_SHADER_OUTPUT_CURRENT_HIGHLIGHT_LOG_LUMINANCE_OFFSET, 0.0);
    }
  }

  // Local adaptation: store post-DLSS log luminance.
  if(passId == PASS_LUMA_WRITE)
  {
    uint32_t fullResX = COMPOSITING_CONSTANTS.fullResWidth;
    uint32_t fullResY = COMPOSITING_CONSTANTS.fullResHeight;
    if(coord.x >= int32_t(fullResX) || coord.y >= int32_t(fullResY))
      return;

    // Meter the reconstructed HDR image before display-referred grading.
    // Atmospheric haze is composited later and does not drive the local base.
    vec3  hdrColor = COMPOSITING_IMAGE_LOAD(io.aoImageSlot, coord).rgb;
    float logLuma  = log(max(1e-4, luminance709(hdrColor)));
    heapImageStore2D_r(io.localLumaWriteSlot, coord, logLuma);
    return;
  }

  // Downsample the post-DLSS log-luminance field to 1/8 resolution. Mip 2 has
  // already integrated a 4x4 footprint; the 4x4 taps below provide a stable
  // low-frequency base for the separable filter.
  if(passId == PASS_LOCAL_BASE_DOWNSAMPLE)
  {
    ivec2 allocationSize = ivec2(COMPOSITING_CONSTANTS.fullResWidth, COMPOSITING_CONSTANTS.fullResHeight);
    ivec2 baseSize = (allocationSize + ivec2(LOCAL_EXPOSURE_DOWNSCALE - 1, LOCAL_EXPOSURE_DOWNSCALE - 1)) / LOCAL_EXPOSURE_DOWNSCALE;
    if(any(greaterThanEqual(coord, baseSize)))
      return;

    int32_t sourceLod   = min(2, max(HEAP_TEX_LEVELS_2D(io.localLumaSampledSlot) - 1, 0));
    vec2    sourceTexel = 1.0 / vec2(HEAP_TEX_SIZE_2D(io.localLumaSampledSlot, sourceLod));
    vec2    sourceUv    = (vec2(coord) + 0.5) / vec2(baseSize);
    float   baseLogLuma = 0.0;
    for(int32_t y = -2; y <= 1; y++)
      for(int32_t x = -2; x <= 1; x++)
        baseLogLuma += HEAP_TEX_SAMPLE_LOD_2D(io.localLumaSampledSlot, io.localLumaSamplerSlot,
                                              sourceUv + sourceTexel * (vec2(x, y) + 0.5), float(sourceLod))
                           .r;
    baseLogLuma *= 1.0 / 16.0;
    heapImageStore2D_r(io.localBaseScratchASlot, coord, baseLogLuma);
    return;
  }

  // Dense separable Gaussian filter. The kernel radius is expressed in full-
  // resolution pixels by the UI and converted to the 1/8-resolution base here.
  if(passId == PASS_LOCAL_BASE_BLUR_H || passId == PASS_LOCAL_BASE_BLUR_V)
  {
    ivec2 outputSize = ivec2(COMPOSITING_CONSTANTS.fullResWidth, COMPOSITING_CONSTANTS.fullResHeight);
    ivec2 baseSize = (outputSize + ivec2(LOCAL_EXPOSURE_DOWNSCALE - 1, LOCAL_EXPOSURE_DOWNSCALE - 1)) / LOCAL_EXPOSURE_DOWNSCALE;
    if(any(greaterThanEqual(coord, baseSize)))
      return;

    bool     horizontal = passId == PASS_LOCAL_BASE_BLUR_H;
    uint32_t readSlot   = horizontal ? io.localBaseScratchASlot : io.localBaseScratchBSlot;
    uint32_t writeSlot  = horizontal ? io.localBaseScratchBSlot : io.localBaseScratchASlot;
    vec2     direction  = horizontal ? vec2(1.0, 0.0) : vec2(0.0, 1.0);

    // The control expresses the approximately three-sigma radius in
    // full-resolution powers of two. The low-resolution kernel is bounded to
    // 64 texels (512 full-resolution pixels).
    float radiusFullRes =
        exp2(clamp(COMPOSITING_CONSTANTS.localAdaptRadiusLog2, LOCAL_EXPOSURE_MIN_RADIUS_LOG2, LOCAL_EXPOSURE_MAX_RADIUS_LOG2));
    float   radiusBase   = max(radiusFullRes / float(LOCAL_EXPOSURE_DOWNSCALE), 1.0);
    float   sigmaBase    = max(radiusBase / 3.0, 0.75);
    int32_t kernelRadius = clamp(int32_t(ceil(3.0 * sigmaBase)), 1, 64);

    float filteredLuma = 0.0;
    float weightSum    = 0.0;
    for(int32_t tap = -kernelRadius; tap <= kernelRadius; tap++)
    {
      float normalizedDistance = float(tap) / sigmaBase;
      float spatialWeight      = exp(-0.5 * normalizedDistance * normalizedDistance);
      vec2  activeCoord        = vec2(coord) + 0.5 + direction * float(tap);
      filteredLuma += spatialWeight * sampleLocalBase(readSlot, activeCoord, baseSize);
      weightSum += spatialWeight;
    }

    heapImageStore2D_r(writeSlot, coord, filteredLuma / max(weightSum, 1e-5));
    return;
  }

  // Stabilize the broad exposure base in screen space. This is a camera-metering
  // signal rather than a surface attribute, so it is not motion-reprojected. A
  // current-frame neighborhood clamp limits history after view changes.
  if(passId == PASS_LOCAL_BASE_TEMPORAL)
  {
    ivec2 outputSize = ivec2(COMPOSITING_CONSTANTS.fullResWidth, COMPOSITING_CONSTANTS.fullResHeight);
    ivec2 baseSize = (outputSize + ivec2(LOCAL_EXPOSURE_DOWNSCALE - 1, LOCAL_EXPOSURE_DOWNSCALE - 1)) / LOCAL_EXPOSURE_DOWNSCALE;
    if(any(greaterThanEqual(coord, baseSize)))
      return;

    float currentBase       = sampleLocalBase(io.localBaseScratchASlot, vec2(coord) + 0.5, baseSize);
    float neighborhoodMin   = currentBase;
    float neighborhoodMax   = currentBase;
    float neighborhoodSum   = 0.0;
    float neighborhoodSumSq = 0.0;
    for(int32_t y = -1; y <= 1; y++)
    {
      for(int32_t x = -1; x <= 1; x++)
      {
        float value     = sampleLocalBase(io.localBaseScratchASlot, vec2(coord + ivec2(x, y)) + 0.5, baseSize);
        neighborhoodMin = min(neighborhoodMin, value);
        neighborhoodMax = max(neighborhoodMax, value);
        neighborhoodSum += value;
        neighborhoodSumSq += value * value;
      }
    }

    uint32_t currentHistorySlot =
        (COMPOSITING_CONSTANTS.localAdaptFrameIndex & 1u) == 0u ? io.localBaseHistoryASlot : io.localBaseHistoryBSlot;
    uint32_t previousHistorySlot =
        (COMPOSITING_CONSTANTS.localAdaptFrameIndex & 1u) == 0u ? io.localBaseHistoryBSlot : io.localBaseHistoryASlot;

    vec2 currentUv    = (vec2(coord) + 0.5) / vec2(baseSize);
    bool validHistory = COMPOSITING_CONSTANTS.localAdaptFrameIndex > 0u;

    float stabilizedBase = currentBase;
    if(validHistory)
    {
      float previousBase = sampleLocalBase(previousHistorySlot, currentUv * vec2(baseSize), baseSize);

      float       mean       = neighborhoodSum / 9.0;
      float       variance   = max(neighborhoodSumSq / 9.0 - mean * mean, 0.0);
      float       sigma      = sqrt(variance);
      const float clipFloor  = 0.015;  // log-luminance; prevents quantization lock-up in flat regions.
      float       clipRadius = max(1.5 * sigma, clipFloor);
      float       clipMin    = max(neighborhoodMin, mean - clipRadius);
      float       clipMax    = min(neighborhoodMax, mean + clipRadius);
      previousBase           = clamp(previousBase, clipMin, clipMax);

      float agreement     = exp(-3.0 * abs(previousBase - currentBase));
      float historyWeight = 0.98 * mix(0.85, 1.0, agreement);
      stabilizedBase      = mix(currentBase, previousBase, historyWeight);
    }

    heapImageStore2D_r(currentHistorySlot, coord, stabilizedBase);
    return;
  }
}
