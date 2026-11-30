/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// GLSL vocabulary for HLSL. The shaders and the shader headers shared with
// C++ are written in GLSL names, as in the Vulkan version of this sample
// (vk_forest_ray_tracing), so both versions read the same. Every shader
// includes it first; the shared headers include it on their HLSL side. It
// includes the nvdx12 shader contract, <nvdx12/shaders/bindless.h>
// (descriptor heap, push constants, push data and shader addresses).
//
// Contents:
// - GLSL scalar and vector type names, the matrix structs (`mat3`, `mat4`,
//   `mat3x4`, `mat4x3` as columns, memory-compatible with glm) and their
//   helpers (`mulMV`, `mulVM`, `mulMM`, `transpose`, `inverse`), and the GLSL
//   builtins HLSL names differently (`mix`, `fract`, `mod`, `bitfieldExtract`,
//   `packHalf2x16`, the relational vector functions, ...).
// - `COMPUTE_ENTRY(name, X, Y, Z)`: the compute entry point filling the
//   `gl_*` invocation ids, and the `subgroup*` names over the `Wave*`
//   intrinsics (`SUBGROUP_SIZE`, default 32, is the required wave size).
// - The `gl_RayFlags*EXT` names and the object/world transforms of a hit as
//   `mat4x3`.
//
// The compiler needs `-HV 2021 -enable-16bit-types` and Shader Model 6.6 or
// newer.

#ifndef GLSL_COMPAT_H
#define GLSL_COMPAT_H

#ifndef __cplusplus

#include <nvdx12/shaders/bindless.h>

// ---------------------------------------------------------------------------
// Scalar and vector types
// ---------------------------------------------------------------------------
typedef float2  vec2;
typedef float3  vec3;
typedef float4  vec4;
typedef int2    ivec2;
typedef int3    ivec3;
typedef int4    ivec4;
typedef uint2   uvec2;
typedef uint3   uvec3;
typedef uint4   uvec4;
typedef bool2   bvec2;
typedef bool3   bvec3;
typedef bool4   bvec4;
typedef double2 dvec2;
typedef double3 dvec3;
typedef double4 dvec4;

typedef uint uint32_t;
typedef int  int32_t;
// uint64_t / int64_t / uint16_t / int16_t / float16_t are HLSL types.
typedef float16_t2 f16vec2;
typedef float16_t3 f16vec3;
typedef float16_t4 f16vec4;
typedef uint16_t2  u16vec2;
typedef uint16_t3  u16vec3;
typedef uint16_t4  u16vec4;
typedef int16_t2   i16vec2;
typedef int16_t3   i16vec3;
typedef int16_t4   i16vec4;
// HLSL has no 8-bit scalars: an 8-bit field is a uint holding one byte. A
// shared struct packing four of them declares one uint on the HLSL side.
typedef uint uint8_t;
typedef int  int8_t;

// Shared headers mark functions compiled on both sides with INLINE.
#ifndef INLINE
#define INLINE
#endif

// ---------------------------------------------------------------------------
// Matrices: structs of column vectors, memory-compatible with glm
// ---------------------------------------------------------------------------
struct mat2
{
  vec2 c[2];
};
struct mat3
{
  vec3 c[3];
};
struct mat4
{
  vec4 c[4];
};
// GLSL matCxR: C columns of R-component vectors.
struct mat3x4
{
  vec4 c[3];
};
struct mat4x3
{
  vec3 c[4];
};

mat2 mat2Cols(vec2 c0, vec2 c1)
{
  mat2 m;
  m.c[0] = c0;
  m.c[1] = c1;
  return m;
}
mat3 mat3Cols(vec3 c0, vec3 c1, vec3 c2)
{
  mat3 m;
  m.c[0] = c0;
  m.c[1] = c1;
  m.c[2] = c2;
  return m;
}
mat4 mat4Cols(vec4 c0, vec4 c1, vec4 c2, vec4 c3)
{
  mat4 m;
  m.c[0] = c0;
  m.c[1] = c1;
  m.c[2] = c2;
  m.c[3] = c3;
  return m;
}
mat3x4 mat3x4Cols(vec4 c0, vec4 c1, vec4 c2)
{
  mat3x4 m;
  m.c[0] = c0;
  m.c[1] = c1;
  m.c[2] = c2;
  return m;
}
mat4x3 mat4x3Cols(vec3 c0, vec3 c1, vec3 c2, vec3 c3)
{
  mat4x3 m;
  m.c[0] = c0;
  m.c[1] = c1;
  m.c[2] = c2;
  m.c[3] = c3;
  return m;
}
mat3 mat3Identity()
{
  return mat3Cols(vec3(1, 0, 0), vec3(0, 1, 0), vec3(0, 0, 1));
}
mat4 mat4Identity()
{
  return mat4Cols(vec4(1, 0, 0, 0), vec4(0, 1, 0, 0), vec4(0, 0, 1, 0), vec4(0, 0, 0, 1));
}
mat3 mat3FromMat4(mat4 m)
{
  return mat3Cols(m.c[0].xyz, m.c[1].xyz, m.c[2].xyz);
}
// A mat3x4 instance transform holds the row-major 3x4 affine matrix of the
// API: column c of the struct is row c of the matrix.
mat3x4 mat3x4FromMat4(mat4 m)
{
  mat3x4 r;
  r.c[0] = vec4(m.c[0].x, m.c[1].x, m.c[2].x, m.c[3].x);
  r.c[1] = vec4(m.c[0].y, m.c[1].y, m.c[2].y, m.c[3].y);
  r.c[2] = vec4(m.c[0].z, m.c[1].z, m.c[2].z, m.c[3].z);
  return r;
}
mat4 mat4FromMat3x4(mat3x4 r)
{
  return mat4Cols(vec4(r.c[0].x, r.c[1].x, r.c[2].x, 0), vec4(r.c[0].y, r.c[1].y, r.c[2].y, 0),
                  vec4(r.c[0].z, r.c[1].z, r.c[2].z, 0), vec4(r.c[0].w, r.c[1].w, r.c[2].w, 1));
}
// Applies a row-major 3x4 affine transform (API instance layout) to a point.
vec3 transformPoint3x4(mat3x4 r, vec3 p)
{
  return vec3(dot(r.c[0], vec4(p, 1)), dot(r.c[1], vec4(p, 1)), dot(r.c[2], vec4(p, 1)));
}

// M * v
vec2 mulMV(mat2 m, vec2 v)
{
  return m.c[0] * v.x + m.c[1] * v.y;
}
vec3 mulMV(mat3 m, vec3 v)
{
  return m.c[0] * v.x + m.c[1] * v.y + m.c[2] * v.z;
}
vec4 mulMV(mat4 m, vec4 v)
{
  return m.c[0] * v.x + m.c[1] * v.y + m.c[2] * v.z + m.c[3] * v.w;
}
vec3 mulMV(mat4x3 m, vec4 v)
{
  return m.c[0] * v.x + m.c[1] * v.y + m.c[2] * v.z + m.c[3] * v.w;
}
vec4 mulMV(mat3x4 m, vec3 v)
{
  return m.c[0] * v.x + m.c[1] * v.y + m.c[2] * v.z;
}
// v * M
vec2 mulVM(vec2 v, mat2 m)
{
  return vec2(dot(v, m.c[0]), dot(v, m.c[1]));
}
vec3 mulVM(vec3 v, mat3 m)
{
  return vec3(dot(v, m.c[0]), dot(v, m.c[1]), dot(v, m.c[2]));
}
vec4 mulVM(vec4 v, mat4 m)
{
  return vec4(dot(v, m.c[0]), dot(v, m.c[1]), dot(v, m.c[2]), dot(v, m.c[3]));
}
// A * B
mat3 mulMM(mat3 a, mat3 b)
{
  return mat3Cols(mulMV(a, b.c[0]), mulMV(a, b.c[1]), mulMV(a, b.c[2]));
}
mat4 mulMM(mat4 a, mat4 b)
{
  return mat4Cols(mulMV(a, b.c[0]), mulMV(a, b.c[1]), mulMV(a, b.c[2]), mulMV(a, b.c[3]));
}
mat3 transpose(mat3 m)
{
  return mat3Cols(vec3(m.c[0].x, m.c[1].x, m.c[2].x), vec3(m.c[0].y, m.c[1].y, m.c[2].y),
                  vec3(m.c[0].z, m.c[1].z, m.c[2].z));
}
mat4 transpose(mat4 m)
{
  return mat4Cols(vec4(m.c[0].x, m.c[1].x, m.c[2].x, m.c[3].x), vec4(m.c[0].y, m.c[1].y, m.c[2].y, m.c[3].y),
                  vec4(m.c[0].z, m.c[1].z, m.c[2].z, m.c[3].z), vec4(m.c[0].w, m.c[1].w, m.c[2].w, m.c[3].w));
}
float determinant(mat3 m)
{
  return dot(m.c[0], cross(m.c[1], m.c[2]));
}
mat3 inverse(mat3 m)
{
  vec3  r0  = cross(m.c[1], m.c[2]);
  vec3  r1  = cross(m.c[2], m.c[0]);
  vec3  r2  = cross(m.c[0], m.c[1]);
  float det = dot(m.c[0], r0);
  // r0 r1 r2 / det are the rows of the inverse.
  return transpose(mat3Cols(r0 / det, r1 / det, r2 / det));
}
mat4 inverse(mat4 m)
{
  // Cofactor expansion on the mathematical matrix a[row][col] = m.c[col][row].
  float a00 = m.c[0].x, a01 = m.c[1].x, a02 = m.c[2].x, a03 = m.c[3].x;
  float a10 = m.c[0].y, a11 = m.c[1].y, a12 = m.c[2].y, a13 = m.c[3].y;
  float a20 = m.c[0].z, a21 = m.c[1].z, a22 = m.c[2].z, a23 = m.c[3].z;
  float a30 = m.c[0].w, a31 = m.c[1].w, a32 = m.c[2].w, a33 = m.c[3].w;
  float b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
  float b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
  float b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
  float b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
  float det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  float id  = 1.0 / det;
  // inv[col][row]: the columns of the inverse.
  vec4 inv[4];
  inv[0][0] = (a11 * b11 - a12 * b10 + a13 * b09) * id;
  inv[1][0] = (a02 * b10 - a01 * b11 - a03 * b09) * id;
  inv[2][0] = (a31 * b05 - a32 * b04 + a33 * b03) * id;
  inv[3][0] = (a22 * b04 - a21 * b05 - a23 * b03) * id;
  inv[0][1] = (a12 * b08 - a10 * b11 - a13 * b07) * id;
  inv[1][1] = (a00 * b11 - a02 * b08 + a03 * b07) * id;
  inv[2][1] = (a32 * b02 - a30 * b05 - a33 * b01) * id;
  inv[3][1] = (a20 * b05 - a22 * b02 + a23 * b01) * id;
  inv[0][2] = (a10 * b10 - a11 * b08 + a13 * b06) * id;
  inv[1][2] = (a01 * b08 - a00 * b10 - a03 * b06) * id;
  inv[2][2] = (a30 * b04 - a31 * b02 + a33 * b00) * id;
  inv[3][2] = (a21 * b02 - a20 * b04 - a23 * b00) * id;
  inv[0][3] = (a11 * b07 - a10 * b09 - a12 * b06) * id;
  inv[1][3] = (a00 * b09 - a01 * b07 + a02 * b06) * id;
  inv[2][3] = (a31 * b01 - a30 * b03 - a32 * b00) * id;
  inv[3][3] = (a20 * b03 - a21 * b01 + a22 * b00) * id;
  return mat4Cols(inv[0], inv[1], inv[2], inv[3]);
}

// ---------------------------------------------------------------------------
// GLSL builtins with other names in HLSL
// ---------------------------------------------------------------------------
// GLSL's mix(x, y, bvecN) selects per component; lerp blends, so write that
// form as select(b, y, x).
#define mix lerp
#define fract frac
#define inversesqrt rsqrt
// Pixel shaders, and compute shaders on SM 6.6+ (2x2 quads); not ray tracing.
#define dFdx ddx
#define dFdy ddy

float mod(float x, float y)
{
  return x - y * floor(x / y);
}
vec2 mod(vec2 x, float y)
{
  return x - y * floor(x / y);
}
vec3 mod(vec3 x, float y)
{
  return x - y * floor(x / y);
}
vec2 mod(vec2 x, vec2 y)
{
  return x - y * floor(x / y);
}
vec3 mod(vec3 x, vec3 y)
{
  return x - y * floor(x / y);
}
vec4 mod(vec4 x, vec4 y)
{
  return x - y * floor(x / y);
}
// GLSL atan(y, x) is HLSL atan2; the single-argument atan is the same.
float atan(float y, float x)
{
  return atan2(y, x);
}

uint floatBitsToUint(float v)
{
  return asuint(v);
}
uint2 floatBitsToUint(vec2 v)
{
  return asuint(v);
}
uint3 floatBitsToUint(vec3 v)
{
  return asuint(v);
}
uint4 floatBitsToUint(vec4 v)
{
  return asuint(v);
}
int floatBitsToInt(float v)
{
  return asint(v);
}
float uintBitsToFloat(uint v)
{
  return asfloat(v);
}
vec2 uintBitsToFloat(uint2 v)
{
  return asfloat(v);
}
vec3 uintBitsToFloat(uint3 v)
{
  return asfloat(v);
}
vec4 uintBitsToFloat(uint4 v)
{
  return asfloat(v);
}
float intBitsToFloat(int v)
{
  return asfloat(v);
}

uint packHalf2x16(vec2 v)
{
  return f32tof16(v.x) | (f32tof16(v.y) << 16);
}
vec2 unpackHalf2x16(uint v)
{
  return vec2(f16tof32(v & 0xFFFFu), f16tof32(v >> 16));
}
uint packUnorm4x8(vec4 v)
{
  uint4 b = uint4(round(saturate(v) * 255.0));
  return b.x | (b.y << 8) | (b.z << 16) | (b.w << 24);
}
vec4 unpackUnorm4x8(uint p)
{
  return vec4(p & 0xFFu, (p >> 8) & 0xFFu, (p >> 16) & 0xFFu, p >> 24) / 255.0;
}
uint packSnorm4x8(vec4 v)
{
  int4 b = int4(round(clamp(v, -1.0, 1.0) * 127.0));
  return (uint(b.x) & 0xFFu) | ((uint(b.y) & 0xFFu) << 8) | ((uint(b.z) & 0xFFu) << 16) | ((uint(b.w) & 0xFFu) << 24);
}
vec4 unpackSnorm4x8(uint p)
{
  int4 b = int4(int(p << 24) >> 24, int(p << 16) >> 24, int(p << 8) >> 24, int(p) >> 24);
  return clamp(vec4(b) / 127.0, -1.0, 1.0);
}
uint packUnorm2x16(vec2 v)
{
  uint2 b = uint2(round(saturate(v) * 65535.0));
  return b.x | (b.y << 16);
}
vec2 unpackUnorm2x16(uint p)
{
  return vec2(p & 0xFFFFu, p >> 16) / 65535.0;
}

// HLSL takes shift amounts modulo 32: the masks special-case bits == 32 and
// bits == 0 extracts 0, as in GLSL.
uint bitfieldMask(int bits)
{
  return bits >= 32 ? 0xFFFFFFFFu : ((1u << uint(bits)) - 1u);
}
uint bitfieldExtract(uint value, int offset, int bits)
{
  if(bits <= 0)
    return 0u;
  return (value >> uint(offset)) & bitfieldMask(bits);
}
int bitfieldExtract(int value, int offset, int bits)
{
  if(bits <= 0)
    return 0;
  return (value << (32 - offset - bits)) >> (32 - bits);
}
uint bitfieldInsert(uint base, uint insert, int offset, int bits)
{
  if(bits <= 0)
    return base;
  uint mask = bitfieldMask(bits) << uint(offset);
  return (base & ~mask) | ((insert << uint(offset)) & mask);
}
uint bitfieldReverse(uint v)
{
  return reversebits(v);
}
int bitCount(uint v)
{
  return int(countbits(v));
}
int bitCount(int v)
{
  return int(countbits(uint(v)));
}
int findLSB(uint v)
{
  return v == 0u ? -1 : int(firstbitlow(v));
}
int findLSB(int v)
{
  return findLSB(uint(v));
}
int findMSB(uint v)
{
  return v == 0u ? -1 : int(firstbithigh(v));
}
int findMSB(int v)
{
  return v == 0 || v == -1 ? -1 : int(firstbithigh(v));
}

bvec2 greaterThan(vec2 a, vec2 b)
{
  return a > b;
}
bvec3 greaterThan(vec3 a, vec3 b)
{
  return a > b;
}
bvec4 greaterThan(vec4 a, vec4 b)
{
  return a > b;
}
bvec2 greaterThan(ivec2 a, ivec2 b)
{
  return a > b;
}
bvec3 greaterThan(ivec3 a, ivec3 b)
{
  return a > b;
}
bvec2 greaterThan(uvec2 a, uvec2 b)
{
  return a > b;
}
bvec2 greaterThanEqual(vec2 a, vec2 b)
{
  return a >= b;
}
bvec3 greaterThanEqual(vec3 a, vec3 b)
{
  return a >= b;
}
bvec2 greaterThanEqual(ivec2 a, ivec2 b)
{
  return a >= b;
}
bvec2 greaterThanEqual(uvec2 a, uvec2 b)
{
  return a >= b;
}
bvec2 lessThan(vec2 a, vec2 b)
{
  return a < b;
}
bvec3 lessThan(vec3 a, vec3 b)
{
  return a < b;
}
bvec4 lessThan(vec4 a, vec4 b)
{
  return a < b;
}
bvec2 lessThan(ivec2 a, ivec2 b)
{
  return a < b;
}
bvec3 lessThan(ivec3 a, ivec3 b)
{
  return a < b;
}
bvec2 lessThan(uvec2 a, uvec2 b)
{
  return a < b;
}
bvec2 lessThanEqual(vec2 a, vec2 b)
{
  return a <= b;
}
bvec3 lessThanEqual(vec3 a, vec3 b)
{
  return a <= b;
}
bvec2 lessThanEqual(ivec2 a, ivec2 b)
{
  return a <= b;
}
bvec2 equal(vec2 a, vec2 b)
{
  return a == b;
}
bvec3 equal(vec3 a, vec3 b)
{
  return a == b;
}
bvec2 equal(ivec2 a, ivec2 b)
{
  return a == b;
}
bvec2 equal(uvec2 a, uvec2 b)
{
  return a == b;
}
bvec2 notEqual(vec2 a, vec2 b)
{
  return a != b;
}
bvec3 notEqual(vec3 a, vec3 b)
{
  return a != b;
}
bvec2 notEqual(uvec2 a, uvec2 b)
{
  return a != b;
}
bvec2 not(bvec2 a)
{
  return !a;
}
bvec3 not(bvec3 a)
{
  return !a;
}
bvec4 not(bvec4 a)
{
  return !a;
}

// GLSL `uint(bool)` style casts exist in HLSL. Single-scalar splat
// constructors do not: `vec3(1.0)` is an error, write `vec3(1.0, 1.0, 1.0)`
// or `(1.0).xxx`.

// ---------------------------------------------------------------------------
// Compute entry point and GLSL built-in variables
// ---------------------------------------------------------------------------
static uint3 gl_GlobalInvocationID;
static uint3 gl_LocalInvocationID;
static uint3 gl_WorkGroupID;
static uint  gl_LocalInvocationIndex;
static uint  gl_SubgroupInvocationID;
static uint  gl_SubgroupID;
static uint  gl_SubgroupSize;
static uint  gl_NumSubgroups;
static uint3 gl_WorkGroupSize;

// Required wave size of every compute entry point.
#ifndef SUBGROUP_SIZE
#define SUBGROUP_SIZE 32
#endif

// Declares the entry point `name` with group size X*Y*Z and wave size
// SUBGROUP_SIZE; the body that follows the macro becomes `name##_body()`.
#define COMPUTE_ENTRY(name, X, Y, Z)                                                                                        \
  void name##_body();                                                                                                       \
  [numthreads(X, Y, Z)][WaveSize(SUBGROUP_SIZE)] void name(uint3 dtid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, \
                                                           uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {             \
    gl_GlobalInvocationID   = dtid;                                                                                         \
    gl_LocalInvocationID    = gtid;                                                                                         \
    gl_WorkGroupID          = gid;                                                                                          \
    gl_LocalInvocationIndex = gidx;                                                                                         \
    gl_WorkGroupSize        = uint3(X, Y, Z);                                                                               \
    gl_SubgroupSize         = WaveGetLaneCount();                                                                           \
    gl_SubgroupInvocationID = WaveGetLaneIndex();                                                                           \
    gl_SubgroupID           = WaveReadLaneFirst(gidx) / WaveGetLaneCount();                                                 \
    gl_NumSubgroups         = ((X) * (Y) * (Z) + WaveGetLaneCount() - 1) / WaveGetLaneCount();                              \
    name##_body();                                                                                                          \
  } void name##_body()

// ---------------------------------------------------------------------------
// Wave helpers (GL_KHR_shader_subgroup_*)
// ---------------------------------------------------------------------------
// Ballots are uint4 on both sides. ballotBitCount counts all four words; the
// lane-indexed helpers (exclusive/inclusive count, LSB/MSB, bit extract) read
// .x and .y only and cover waves of up to 64 lanes (SUBGROUP_SIZE 32).
uint ballotBitCount(uint4 ballot)
{
  return countbits(ballot.x) + countbits(ballot.y) + countbits(ballot.z) + countbits(ballot.w);
}
// Bits below this lane (subgroupBallotExclusiveBitCount).
uint ballotExclusiveBitCount(uint4 ballot)
{
  uint lane  = WaveGetLaneIndex();
  uint mask  = lane >= 32u ? 0xFFFFFFFFu : ((1u << lane) - 1u);
  uint count = countbits(ballot.x & mask);
  if(lane >= 32u)
    count += countbits(ballot.y & ((1u << (lane - 32u)) - 1u));
  return count;
}
// Bits at or below this lane (subgroupBallotInclusiveBitCount).
uint ballotInclusiveBitCount(uint4 ballot)
{
  uint lane  = WaveGetLaneIndex();
  uint mask  = lane >= 31u ? 0xFFFFFFFFu : ((2u << lane) - 1u);
  uint count = countbits(ballot.x & mask);
  if(lane >= 32u)
    count += countbits(ballot.y & (lane >= 63u ? 0xFFFFFFFFu : ((2u << (lane - 32u)) - 1u)));
  return count;
}
int ballotFindLSB(uint4 ballot)
{
  if(ballot.x != 0u)
    return int(firstbitlow(ballot.x));
  if(ballot.y != 0u)
    return 32 + int(firstbitlow(ballot.y));
  return -1;
}
int ballotFindMSB(uint4 ballot)
{
  if(ballot.y != 0u)
    return 32 + int(firstbithigh(ballot.y));
  if(ballot.x != 0u)
    return int(firstbithigh(ballot.x));
  return -1;
}
bool ballotBitExtract(uint4 ballot, uint lane)
{
  return lane < 32u ? ((ballot.x >> lane) & 1u) != 0u : ((ballot.y >> (lane - 32u)) & 1u) != 0u;
}
// subgroupClusteredAdd / Or with cluster size 4 (lanes 4k..4k+3).
uint waveClusteredAdd4(uint v)
{
  uint lane = WaveGetLaneIndex();
  v += WaveReadLaneAt(v, lane ^ 1u);
  v += WaveReadLaneAt(v, lane ^ 2u);
  return v;
}
float waveClusteredAdd4(float v)
{
  uint lane = WaveGetLaneIndex();
  v += WaveReadLaneAt(v, lane ^ 1u);
  v += WaveReadLaneAt(v, lane ^ 2u);
  return v;
}
uint waveClusteredOr4(uint v)
{
  uint lane = WaveGetLaneIndex();
  v |= WaveReadLaneAt(v, lane ^ 1u);
  v |= WaveReadLaneAt(v, lane ^ 2u);
  return v;
}
#define subgroupShuffleXor(v, m) WaveReadLaneAt((v), WaveGetLaneIndex() ^ (m))
#define subgroupShuffle(v, lane) WaveReadLaneAt((v), (lane))
#define subgroupBroadcastFirst(v) WaveReadLaneFirst(v)
#define subgroupBroadcast(v, lane) WaveReadLaneAt((v), (lane))
#define subgroupElect() WaveIsFirstLane()
#define subgroupAny(b) WaveActiveAnyTrue(b)
#define subgroupAll(b) WaveActiveAllTrue(b)
#define subgroupAdd(v) WaveActiveSum(v)
#define subgroupMin(v) WaveActiveMin(v)
#define subgroupMax(v) WaveActiveMax(v)
#define subgroupOr(v) WaveActiveBitOr(v)
#define subgroupAnd(v) WaveActiveBitAnd(v)
#define subgroupXor(v) WaveActiveBitXor(v)
#define subgroupExclusiveAdd(v) WavePrefixSum(v)
// A function rather than a macro, so that `v` is evaluated once.
template <typename T>
T subgroupInclusiveAdd(T v)
{
  return WavePrefixSum(v) + v;
}
#define subgroupBallot(b) WaveActiveBallot(b)
#define subgroupBallotBitCount(ballot) ballotBitCount(ballot)
#define subgroupBallotExclusiveBitCount(ballot) ballotExclusiveBitCount(ballot)
#define subgroupBallotInclusiveBitCount(ballot) ballotInclusiveBitCount(ballot)
// GLSL returns uint, undefined for an empty ballot; ballotFindLSB / ballotFindMSB return -1 for it.
#define subgroupBallotFindLSB(ballot) uint(ballotFindLSB(ballot))
#define subgroupBallotFindMSB(ballot) uint(ballotFindMSB(ballot))
#define subgroupBallotBitExtract(ballot, lane) ballotBitExtract((ballot), (lane))
#define subgroupMemoryBarrierBuffer() DeviceMemoryBarrier()
#define memoryBarrierBuffer() DeviceMemoryBarrier()
#define memoryBarrier() AllMemoryBarrier()
#define barrier() GroupMemoryBarrierWithGroupSync()
// GLSL's groupMemoryBarrier orders buffer and image accesses as well; HLSL
// has no group-scoped barrier for them, so it takes the device-scoped one.
#define groupMemoryBarrier() AllMemoryBarrier()
#define memoryBarrierShared() GroupMemoryBarrier()

// ---------------------------------------------------------------------------
// Ray tracing vocabulary
// ---------------------------------------------------------------------------
#define gl_RayFlagsNoneEXT RAY_FLAG_NONE
#define gl_RayFlagsOpaqueEXT RAY_FLAG_FORCE_OPAQUE
#define gl_RayFlagsNoOpaqueEXT RAY_FLAG_FORCE_NON_OPAQUE
#define gl_RayFlagsTerminateOnFirstHitEXT RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH
#define gl_RayFlagsSkipClosestHitShaderEXT RAY_FLAG_SKIP_CLOSEST_HIT_SHADER
#define gl_RayFlagsCullBackFacingTrianglesEXT RAY_FLAG_CULL_BACK_FACING_TRIANGLES
#define gl_RayFlagsCullFrontFacingTrianglesEXT RAY_FLAG_CULL_FRONT_FACING_TRIANGLES
#define gl_RayFlagsCullOpaqueEXT RAY_FLAG_CULL_OPAQUE
#define gl_RayFlagsCullNoOpaqueEXT RAY_FLAG_CULL_NON_OPAQUE
#define gl_RayFlagsSkipTrianglesEXT RAY_FLAG_SKIP_TRIANGLES
#define gl_RayFlagsForceOpacityMicromap2StateEXT RAY_FLAG_FORCE_OMM_2_STATE

// A row-major 3x4 hit transform as a mat4x3 (4 columns of 3).
mat4x3 mat4x3FromRowMajor3x4(float3x4 m)
{
  return mat4x3Cols(vec3(m[0][0], m[1][0], m[2][0]), vec3(m[0][1], m[1][1], m[2][1]), vec3(m[0][2], m[1][2], m[2][2]),
                    vec3(m[0][3], m[1][3], m[2][3]));
}
#define mat4x3FromObjectToWorld() mat4x3FromRowMajor3x4(ObjectToWorld3x4())
#define mat4x3FromWorldToObject() mat4x3FromRowMajor3x4(WorldToObject3x4())

#endif  // !__cplusplus
#endif  // GLSL_COMPAT_H
