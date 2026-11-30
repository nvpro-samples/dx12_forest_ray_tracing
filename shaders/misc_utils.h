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

// shaders/ root utility header.
//
// Lives at shaders/ root (not in a module subfolder) because the helpers it
// holds are cross-cutting one-offs with no obvious single owner.
//
// Include semantics: the build adds `-I${shaders}` to both the C++ compiler
// and the runtime dxc compiler, so any module shader (or host C++ unit) can
// pull this in by bare name:
//     #include "misc_utils.h"
// Subfolder-prefixed includes are reserved for module headers.
//
// Contents:
//   - wangHash: a small integer hash. Wrapped in INLINE / not gated by
//     __cplusplus on purpose so the host can call it too -
//     render_shaderio.h::sampleDeltaWangHash uses it, which is the only reason this
//     header has to be C++-friendly at all.
//   - fma / roundEven: GLSL builtins HLSL lacks for 32-bit floats (HLSL only).
//   - HEAP_PAIR_*: forward a `(texSlot, samSlot)` pair macro to the HEAP_TEX_*
//     accessors of heap_resources.h (HLSL only).
//   - HsbToRgb: HSV -> RGB conversion (HLSL only).
//   - rotationMatrix3x4 / multiplyAs4x4: mat3x4 helpers used by the bone
//     animation; the column-major / row-major dance lives in the matrix
//     constructor (HLSL only).
//   - computeBasis: orthonormal tangent frame from a normal (HLSL only).
//   - dotProductFma / matrixMultiplyFma: bit-exact transforms shared by the
//     shaders that must agree on a transformed position (HLSL only).
//   - M_PI (unless an earlier header defined it), luminance709 / luminance601:
//     the two luminance conventions every shader shares (HLSL only; C++ uses glm).
//   - suppressFireflies: the Rec. 601 luminance clamp shared by the beauty
//     rgen and the fog apply pass (HLSL only).

#ifndef MISC_UTILS_H
#define MISC_UTILS_H

#ifndef INLINE
#define INLINE
#endif

INLINE uint32_t wangHash(uint32_t seed)
{
  seed = (seed ^ 61) ^ (seed >> 16);
  seed *= 9;
  seed = seed ^ (seed >> 4);
  seed *= 0x27d4eb2d;
  seed = seed ^ (seed >> 15);
  return seed;
}

#ifndef __cplusplus

#include "glsl_compat.h"
#include "heap_resources.h"

#ifndef M_PI
#define M_PI 3.14159265358979f
#endif

// GLSL fma on 32-bit floats; HLSL's fma is double only. mad lowers to one
// DXIL op, so shaders that must agree bit-exactly still compute it alike.
float fma(float a, float b, float c)
{
  return mad(a, b, c);
}
vec2 fma(vec2 a, vec2 b, vec2 c)
{
  return mad(a, b, c);
}
vec3 fma(vec3 a, vec3 b, vec3 c)
{
  return mad(a, b, c);
}
vec4 fma(vec4 a, vec4 b, vec4 c)
{
  return mad(a, b, c);
}

// HLSL round() is round-half-to-even (DXIL Round_ne), i.e. GLSL roundEven.
float roundEven(float x)
{
  return round(x);
}
vec2 roundEven(vec2 x)
{
  return round(x);
}
vec3 roundEven(vec3 x)
{
  return round(x);
}

// A slot pair macro such as `#define TERRAIN_HEIGHT_MAP RTB.texSlot, RTB.samSlot`
// cannot be handed to HEAP_TEX_SAMPLE_2D directly: the preprocessor counts
// macro arguments before expanding them. These wrappers take the pair as one
// argument and re-expand it into the two slots the HEAP_TEX_* macros want:
//   HEAP_PAIR_TEX_SAMPLE_2D(PAIR, uv)               filtered sample, mip 0
//   HEAP_PAIR_TEX_SAMPLE_LOD_2D(PAIR, uv, lod)      explicit mip
//   HEAP_PAIR_TEX_SAMPLE_GRAD_2D(PAIR, uv, dx, dy)  explicit gradients
//   HEAP_PAIR_TEX_FETCH_2D(PAIR, coord, lod)        one texel
//   HEAP_PAIR_TEX_SIZE_2D(PAIR, lod) / _LEVELS_2D   dimensions / mip count
//   HEAP_PAIR_TEX_GATHER_2D(PAIR, uv)               red channel of the 2x2 footprint
// and the integer-texture (UTEX) and 3D forms below.
#define HEAP_PAIR_TEX_SAMPLE_2D(_pair, _uv) HEAP_TEX_SAMPLE_2D(_pair, _uv)
#define HEAP_PAIR_TEX_SAMPLE_LOD_2D(_pair, _uv, _lod) HEAP_TEX_SAMPLE_LOD_2D(_pair, _uv, _lod)
#define HEAP_PAIR_TEX_SAMPLE_GRAD_2D(_pair, _uv, _dx, _dy) HEAP_TEX_SAMPLE_GRAD_2D(_pair, _uv, _dx, _dy)
#define HEAP_PAIR_TEX_GATHER_2D(_pair, _uv) HEAP_TEX_GATHER_2D(_pair, _uv)
#define HEAP_PAIR_TEX_FETCH_2D(_pair, _coord, _lod) heapPairTexFetch2D_(_pair, _coord, _lod)
#define heapPairTexFetch2D_(_texSlot, _samSlot, _coord, _lod) HEAP_TEX_FETCH_2D(_texSlot, _coord, _lod)
#define HEAP_PAIR_TEX_SIZE_2D(_pair, _lod) heapPairTexSize2D_(_pair, _lod)
#define heapPairTexSize2D_(_texSlot, _samSlot, _lod) HEAP_TEX_SIZE_2D(_texSlot, _lod)
#define HEAP_PAIR_TEX_LEVELS_2D(_pair) heapPairTexLevels2D_(_pair)
#define heapPairTexLevels2D_(_texSlot, _samSlot) HEAP_TEX_LEVELS_2D(_texSlot)
#define HEAP_PAIR_UTEX_SAMPLE_2D(_pair, _uv) HEAP_UTEX_SAMPLE_2D(_pair, _uv)
#define HEAP_PAIR_UTEX_FETCH_2D(_pair, _coord) heapPairUTexFetch2D_(_pair, _coord)
#define heapPairUTexFetch2D_(_texSlot, _samSlot, _coord) HEAP_UTEX_FETCH_2D(_texSlot, _coord)
#define HEAP_PAIR_UTEX_SIZE_2D(_pair) HEAP_UTEX_SIZE_2D(_pair)
#define HEAP_PAIR_TEX_SAMPLE_3D(_pair, _uvw) HEAP_TEX_SAMPLE_3D(_pair, _uvw)
#define HEAP_PAIR_TEX_SAMPLE_LOD_3D(_pair, _uvw, _lod) HEAP_TEX_SAMPLE_LOD_3D(_pair, _uvw, _lod)

// Red channel of the four texels of the bilinear footprint, in
// (-,+),(+,+),(+,-),(-,-) order.
#define HEAP_TEX_GATHER_2D(_texSlot, _samSlot, _uv) heapTexGather2D((_texSlot), (_samSlot), (_uv))
float4 heapTexGather2D(uint texSlot, uint samSlot, float2 uv)
{
  Texture2D<float4> tex = HEAP_SRV(texSlot);
  SamplerState      sam = HEAP_SAMPLER(samSlot);
  return tex.Gather(sam, uv);
}

// Luminance of a linear RGB color. Rec. 709 is the right weighting for
// anything derived from the rendered image; Rec. 601 stays only where a tone
// curve was tuned against it.
float luminance709(vec3 c)
{
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

float luminance601(vec3 c)
{
  return dot(c, vec3(0.299, 0.587, 0.114));
}

// Firefly suppression: scales `contribution` down so its (Rec. 601) luminance
// does not exceed `maxLuminance`, preserving hue.
vec3 suppressFireflies(vec3 contribution, float maxLuminance)
{
  float lum = luminance601(contribution);
  return lum > maxLuminance ? contribution * (maxLuminance / lum) : contribution;
}

vec3 HsbToRgb(vec3 hsbColor)
{
  vec3 rgb = clamp(abs(mod((hsbColor.x * 6.0) + vec3(0.0, 4.0, 2.0), 6.0) - 3.0) - 1.0, 0.0, 1.0);
  rgb      = (rgb * rgb * (3.0 - (2.0 * rgb)));
  return (hsbColor.z * mix(vec3(1.0, 1.0, 1.0), rgb, hsbColor.y));
}

mat3x4 rotationMatrix3x4(vec3 axis, float angle)
{
  axis    = normalize(axis);
  float c = cos(angle);
  float s = sin(angle);
  float t = 1.0 - c;

  float x = axis.x;
  float y = axis.y;
  float z = axis.z;

  return mat3x4Cols(vec4(t * x * x + c, t * x * y + s * z, t * x * z - s * y, 0.f),
                    vec4(t * x * y - s * z, t * y * y + c, t * y * z + s * x, 0.f),
                    vec4(t * x * z + s * y, t * y * z - s * x, t * z * z + c, 0.f));
}

mat3x4 multiplyAs4x4(mat3x4 A, mat3x4 B)
{
  mat3x4 result;
  [unroll]
  for(int32_t i = 0; i < 3; ++i)
  {
    for(int32_t j = 0; j < 4; ++j)
    {
      result.c[i][j] = A.c[i][0] * B.c[0][j] + A.c[i][1] * B.c[1][j] + A.c[i][2] * B.c[2][j] + A.c[i][3] * ((j == 3) ? 1.f : 0.f);
    }
  }

  return result;
}

// Orthonormal basis from a normal and a (not necessarily orthogonal) tangent.
void computeBasis(const vec3 normal, inout vec3 tangent, out vec3 bitangent)
{
  bitangent = normalize(cross(normal, tangent));
  tangent   = normalize(cross(bitangent, normal));
}

// FMA-based dot product / matrix multiply: bit-exact across the shaders that
// must agree on a transformed position (e.g. plant instance transforms).
float dotProductFma(vec4 a, vec4 b)
{
  return fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, fma(a.w, b.w, 0.0))));
}

vec4 matrixMultiplyFma(mat4 m, vec4 v)
{
  mat4 mt = transpose(m);
  return vec4(dotProductFma(mt.c[0], v), dotProductFma(mt.c[1], v), dotProductFma(mt.c[2], v), dotProductFma(mt.c[3], v));
}

vec3 matrixMultiplyFma(mat4x3 m, vec4 v)
{
  // Rows of the 4x3 matrix, each dotted with v.
  vec4 r0 = vec4(m.c[0].x, m.c[1].x, m.c[2].x, m.c[3].x);
  vec4 r1 = vec4(m.c[0].y, m.c[1].y, m.c[2].y, m.c[3].y);
  vec4 r2 = vec4(m.c[0].z, m.c[1].z, m.c[2].z, m.c[3].z);
  return vec3(dotProductFma(r0, v), dotProductFma(r1, v), dotProductFma(r2, v));
}

vec3 matrixMultiplyFma(mat3x4 m, vec4 v)
{
  // mat3x4 stores 3 vec4 columns; vec4 * mat3x4 is a vec3 whose components
  // are dot(v, column_i).
  return vec3(dotProductFma(v, m.c[0]), dotProductFma(v, m.c[1]), dotProductFma(v, m.c[2]));
}

#endif  // !__cplusplus

#endif  // MISC_UTILS_H
