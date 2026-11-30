/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */


#ifndef DH_TONEMAP_H
#define DH_TONEMAP_H 1

/* @DOC_START
> Contains implementations for several local tone mappers.
@DOC_END */

#ifdef __cplusplus
namespace nvpro_shaders {
using mat3 = glm::mat3;
using uint = uint32_t;
using vec2 = glm::vec2;
using vec3 = glm::vec3;
#define INLINE inline
#else
#include "glsl_compat.h"
#include "misc_utils.h"  // fma
#define INLINE
#endif

// Column-major 3x3 constant, matrix * vector and a per-component select (GLSL's
// mix with a bool vector), spelled once for both languages.
#ifdef __cplusplus
#define TONEMAP_MAT3(c0, c1, c2) mat3(c0, c1, c2)
#define TONEMAP_MUL(m, v) ((m) * (v))
#define TONEMAP_SELECT(cond, a, b) mix(b, a, cond)
#else
#define TONEMAP_MAT3(c0, c1, c2) mat3Cols(c0, c1, c2)
#define TONEMAP_MUL(m, v) mulMV((m), (v))
#define TONEMAP_SELECT(cond, a, b) select(cond, a, b)
#endif


static const int eTonemapFilmic     = 0;
static const int eTonemapUncharted2 = 1;
static const int eTonemapClip       = 2;
static const int eTonemapACES       = 3;
static const int eTonemapAgX        = 4;
static const int eTonemapKhronosPBR = 5;


/* @DOC_START
# Struct `Tonemapper`
> Tonemapper settings.
@DOC_END */
struct Tonemapper
{
  int   method;  // One of the `eTonemap` values above.
  int   isActive;
  float exposure;
  float brightness;
  float contrast;
  float saturation;
  float vignette;
};

/* @DOC_START
# Struct `defaultTonemapper`
> Returns default tonemapper settings: filmic tone mapping, no additional color
> correction.
@DOC_END */
INLINE Tonemapper defaultTonemapper()
{
  Tonemapper t;
  t.method     = 0;
  t.isActive   = 1;
  t.exposure   = 1.0F;
  t.brightness = 1.0F;
  t.contrast   = 1.0F;
  t.saturation = 1.0F;
  t.vignette   = 0.0F;
  return t;
}

// Bindings
static const int eTonemapperInput  = 0;
static const int eTonemapperOutput = 1;

/** @DOC_START
# Function `toSrgb`
> Converts a color from linear RGB to sRGB.
@DOC_END */
INLINE vec3 toSrgb(vec3 rgb)
{
  vec3 low  = rgb * 12.92f;
  vec3 high = fma(pow(rgb, vec3(1.0F / 2.4F, 1.0F / 2.4F, 1.0F / 2.4F)), vec3(1.055F, 1.055F, 1.055F),
                  vec3(-0.055F, -0.055F, -0.055F));
  return TONEMAP_SELECT(greaterThan(rgb, vec3(0.0031308F, 0.0031308F, 0.0031308F)), high, low);
}

/** @DOC_START
# Function `toLinear`
> Converts a color from sRGB to linear RGB.
@DOC_END */
INLINE vec3 toLinear(vec3 srgb)
{
  vec3 low  = srgb / 12.92F;
  vec3 high = pow((srgb + 0.055F) / 1.055F, vec3(2.4F, 2.4F, 2.4F));
  return TONEMAP_SELECT(greaterThan(srgb, vec3(0.04045F, 0.04045F, 0.04045F)), high, low);
}

/** @DOC_START
# Function `tonemapFilmic`
> Filmic tonemapping operator by Jim Hejl and Richard Burgess-Dawson,
> approximating the Digital Fusion Cineon mode, but more saturated and with
> darker midtones. sRGB correction is built in.

http://filmicworlds.com/blog/filmic-tonemapping-operators/
@DOC_END */
INLINE vec3 tonemapFilmic(vec3 color)
{
  vec3 temp   = max(vec3(0.0F, 0.0F, 0.0F), color - 0.004F);
  vec3 result = (temp * (6.2F * temp + 0.5F)) / (temp * (6.2F * temp + 1.7F) + 0.06F);
  return result;
}

/** @DOC_START
# Function `tonemapUncharted`
> Tone mapping operator from Uncharted 2 by John Hable. sRGB correction is built in.

See: http://filmicworlds.com/blog/filmic-tonemapping-operators/
@DOC_END */

INLINE vec3 tonemapUncharted2Impl(vec3 color)
{
  const float a = 0.15F;
  const float b = 0.50F;
  const float c = 0.10F;
  const float d = 0.20F;
  const float e = 0.02F;
  const float f = 0.30F;
  return ((color * (a * color + c * b) + d * e) / (color * (a * color + b) + d * f)) - e / f;
}

INLINE vec3 tonemapUncharted2(vec3 color)
{
  const float W             = 11.2F;
  const float exposure_bias = 2.0F;
  color                     = tonemapUncharted2Impl(color * exposure_bias);
  vec3 white_scale          = vec3(1.0F, 1.0F, 1.0F) / tonemapUncharted2Impl(vec3(W, W, W));
  // We apply pow() here instead of calling toSrgb to match the
  // original implementation.
  return pow(color * white_scale, vec3(1.0F / 2.2F, 1.0F / 2.2F, 1.0F / 2.2F));
}

/** @DOC_START
# Function `tonemapACES`
> An approximation by Stephen Hill to the Academy Color Encoding System's
> filmic curve for displaying HDR images on LDR output devices.

From https://github.com/TheRealMJP/BakingLab/blob/master/BakingLab/ACES.hlsl,
via https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/
@DOC_END */
INLINE vec3 tonemapACES(vec3 color)
{
  // Input transform
  const mat3 ACESInputMat = TONEMAP_MAT3(vec3(0.59719F, 0.07600F, 0.02840F),   // Column 1
                                         vec3(0.35458F, 0.90834F, 0.13383F),   // Column 2
                                         vec3(0.04823F, 0.01566F, 0.83777F));  // Column 3
  color                   = TONEMAP_MUL(ACESInputMat, color);
  // RRT and ODT fit
  vec3 a = color * (color + 0.0245786F) - 0.000090537F;
  vec3 b = color * (0.983729F * color + 0.4329510F) + 0.238081F;
  color  = a / b;  // Always OK because of the large constant term in b's polynomial
  // Output transform
  const mat3 ACESOutputMat = TONEMAP_MAT3(vec3(1.60475F, -0.10208F, -0.00327F),  //
                                          vec3(-0.53108F, 1.10813F, -0.07276F),  //
                                          vec3(-0.07367F, -0.00605F, 1.07602F));
  color                    = TONEMAP_MUL(ACESOutputMat, color);
  return toSrgb(color);
}

/** @DOC_START
# Function `tonemapAgX`
> Benjamin Wrensch's approximation to the AgX tone mapping curve by Troy Sobotka.

From https://iolite-engine.com/blog_posts/minimal_agx_implementation
@DOC_END */
INLINE vec3 tonemapAgX(vec3 color)
{
  // Input transform
  const mat3 agx_mat = TONEMAP_MAT3(vec3(0.842479062253094F, 0.0423282422610123F, 0.0423756549057051F),  //
                                    vec3(0.0784335999999992F, 0.878468636469772F, 0.0784336F),           //
                                    vec3(0.0792237451477643F, 0.0791661274605434F, 0.879142973793104F));
  color              = TONEMAP_MUL(agx_mat, color);

  // Log2 space encoding
  const float min_ev = -12.47393f;
  const float max_ev = 4.026069f;
  color              = clamp(log2(color), min_ev, max_ev);
  color              = (color - min_ev) / (max_ev - min_ev);

  // Apply 6th-order sigmoid function approximation
  vec3 v = fma(vec3(15.5F, 15.5F, 15.5F), color, vec3(-40.14F, -40.14F, -40.14F));
  v      = fma(color, v, vec3(31.96F, 31.96F, 31.96F));
  v      = fma(color, v, vec3(-6.868F, -6.868F, -6.868F));
  v      = fma(color, v, vec3(0.4298F, 0.4298F, 0.4298F));
  v      = fma(color, v, vec3(0.1191F, 0.1191F, 0.1191F));
  v      = fma(color, v, vec3(-0.0023F, -0.0023F, -0.0023F));

  // Output transform
  const mat3 agx_mat_inv = TONEMAP_MAT3(vec3(1.19687900512017F, -0.0528968517574562F, -0.0529716355144438F),  //
                                        vec3(-0.0980208811401368F, 1.15190312990417F, -0.0980434501171241F),  //
                                        vec3(-0.0990297440797205F, -0.0989611768448433F, 1.15107367264116F));
  v                      = TONEMAP_MUL(agx_mat_inv, v);

  // Skip the pow(..., vec3(2.2)), because we want sRGB output here.
  return v;
}

/** @DOC_START
# Function `tonemapKhronosPBR`
> The Khronos PBR neutral tone mapper.

Adapted from https://github.com/KhronosGroup/ToneMapping/blob/main/PBR_Neutral/pbrNeutral.glsl
@DOC_END */
INLINE vec3 tonemapKhronosPBR(vec3 color)
{
  const float startCompression = 0.8F - 0.04F;
  const float desaturation     = 0.15F;

#ifdef __cplusplus
  float x    = glm::min(color.x, glm::min(color.y, color.z));
  float peak = glm::max(color.x, glm::max(color.y, color.z));
#else
  float x    = min(color.x, min(color.y, color.z));
  float peak = max(color.x, max(color.y, color.z));
#endif

  float offset = x < 0.08F ? x * (-6.25F * x + 1.F) : 0.04F;
  color -= offset;

  if(peak >= startCompression)
  {
    const float d       = 1.F - startCompression;
    float       newPeak = 1.F - d * d / (peak + d - startCompression);
    color *= newPeak / peak;

    float g = 1.F - 1.F / (desaturation * (peak - newPeak) + 1.F);
    color   = mix(color, vec3(newPeak, newPeak, newPeak), g);
  }
  return toSrgb(color);
}

/* @DOC_START
> Applies the given tone mapper and color grading settings to a given color.

Requires the UV coordinate so that it can apply vignetting.
@DOC_END */
INLINE vec3 applyTonemap(Tonemapper tm, vec3 color, vec2 uv)
{
  // Exposure
  color *= tm.exposure;
  vec3 c = color;
  // Tonemap
  switch(tm.method)
  {
    case eTonemapFilmic:
      c = tonemapFilmic(color);
      break;
    case eTonemapUncharted2:
      c = tonemapUncharted2(color);
      break;
    case eTonemapClip:
      c = toSrgb(color);
      break;
    case eTonemapACES:
      c = tonemapACES(color);
      break;
    case eTonemapAgX:
      c = tonemapAgX(color);
      break;
    case eTonemapKhronosPBR:
      c = tonemapKhronosPBR(color);
      break;
  }
  // contrast and clamp
  c = clamp(mix(vec3(0.5F, 0.5F, 0.5F), c, tm.contrast), 0.F, 1.F);
  // brightness
  float invBrightness = 1.0F / tm.brightness;
  c                   = pow(c, vec3(invBrightness, invBrightness, invBrightness));
  // saturation
  float lum = dot(c, vec3(0.299F, 0.587F, 0.114F));
  vec3  i   = vec3(lum, lum, lum);
  c         = mix(i, c, tm.saturation);
  // vignette
  vec2 center_uv = (uv - vec2(0.5F, 0.5F)) * 2.0F;
  c *= 1.0F - dot(center_uv, center_uv) * tm.vignette;

  return c;
}

#undef TONEMAP_MAT3
#undef TONEMAP_MUL
#undef TONEMAP_SELECT

#ifdef __cplusplus
}  // namespace nvpro_shaders
#endif

#endif  // DH_TONEMAP_H
