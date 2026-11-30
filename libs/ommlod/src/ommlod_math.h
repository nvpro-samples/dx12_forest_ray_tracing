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

/*
 * PRIVATE HEADER for the library's .cpp files, not on the public include path
 * of the CMake build (see ommlod_internal.h); consumers MUST NOT `#include
 * "ommlod_math.h"`.
 *
 * Tiny, header-only vec3 / Mat3 / Mat4 helpers shared by the library's
 * .cpp files (`ommlod_omm_bake.cpp`, `ommlod_omm_bake_cpu.cpp`,
 * `ommlod_skeleton.cpp`, `ommlod_omm.cpp`; the two latter alias `Vec3` to
 * `vec3`).
 *
 * Intentionally simple (no templates, no third-party math library) so
 * that the library's public surface stays free of any third-party math
 * dependency; Eigen is the only external math dependency and it is a
 * PRIVATE include of `ommlod_omm.cpp` (eigen-decomposition of the OBB
 * covariance).
 *
 * Contents:
 *   - `vec3` plus dot/cross/length/lengthSq/normalize/min/max and the
 *     arithmetic operators (including unary minus).
 *   - `loadVec3` / `storeVec3` for `float[3]`-style storage (matches
 *     the GPU `ommlod_vec3` layout).
 *   - `Mat3` (three column vectors) with `mul`, `transpose`,
 *     `mat3FromCols`.
 *   - `Mat4` (column-major `m[col*4 + row]`, glm / OpenGL layout) with
 *     `mat4Identity`, `mat4FromFloats`, `mat4FromMat3AndTranslation`,
 *     `mul`, `transformPoint`, `translation` and a general cofactor
 *     `inverse` with an identity fallback on near-singular input.
 *   - `transformPoint3x4` for points-by-row-major-3x4.
 *   - `addTransformedAABB` to expand an AABB by another AABB's 8
 *     corners after a 4x4 column-major transform.  Used to derive a
 *     combined source AABB across many instances.
 *   - `mat4x4Mul` for column-major 4x4 * 4x4 multiply on raw floats.
 *   - `mat4ColMajorTo3x4RowMajor` to convert a 4x4 column-major matrix
 *     (host convention) into the 3x4 row-major shape that VK / DX12
 *     instance descriptors expect.  The conversion only ever copies the
 *     upper 3 rows; the homogeneous row is implicit.
 */

#ifndef OMMLOD_MATH_H_
#define OMMLOD_MATH_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace ommlod {
namespace math {

struct vec3
{
  float x, y, z;
};

// 3x3 matrix stored as three column vectors.
struct Mat3
{
  vec3 col[3];
};

// 4x4 matrix, column-major: m[col*4 + row] (matches glm and OpenGL).
struct Mat4
{
  float m[16];
};

inline vec3 makeVec3(float x, float y, float z)
{
  return {x, y, z};
}
inline vec3 operator+(vec3 a, vec3 b)
{
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}
inline vec3 operator-(vec3 a, vec3 b)
{
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}
inline vec3 operator*(float s, vec3 v)
{
  return {s * v.x, s * v.y, s * v.z};
}
inline vec3 operator*(vec3 v, float s)
{
  return {v.x * s, v.y * s, v.z * s};
}
inline vec3 operator-(vec3 v)
{
  return {-v.x, -v.y, -v.z};
}
inline float dot(vec3 a, vec3 b)
{
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline vec3 cross(vec3 a, vec3 b)
{
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float lengthSq(vec3 v)
{
  return dot(v, v);
}
inline float length(vec3 v)
{
  return std::sqrt(dot(v, v));
}
inline vec3 normalize(vec3 v)
{
  float l = length(v);
  return l > 0.f ? (1.f / l) * v : makeVec3(0, 0, 0);
}
inline vec3 vmin(vec3 a, vec3 b)
{
  return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}
inline vec3 vmax(vec3 a, vec3 b)
{
  return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}

inline vec3 loadVec3(const float* p)
{
  return {p[0], p[1], p[2]};
}

inline void storeVec3(float* dst, vec3 v)
{
  dst[0] = v.x;
  dst[1] = v.y;
  dst[2] = v.z;
}

/* ---- Mat3 ---------------------------------------------------------------- */

inline vec3 mul(const Mat3& m, vec3 v)
{
  return m.col[0] * v.x + m.col[1] * v.y + m.col[2] * v.z;
}

inline Mat3 transpose(const Mat3& m)
{
  Mat3 r;
  r.col[0] = {m.col[0].x, m.col[1].x, m.col[2].x};
  r.col[1] = {m.col[0].y, m.col[1].y, m.col[2].y};
  r.col[2] = {m.col[0].z, m.col[1].z, m.col[2].z};
  return r;
}

inline Mat3 mat3FromCols(vec3 c0, vec3 c1, vec3 c2)
{
  Mat3 r;
  r.col[0] = c0;
  r.col[1] = c1;
  r.col[2] = c2;
  return r;
}

/* ---- Mat4 ---------------------------------------------------------------- */

inline Mat4 mat4Identity()
{
  Mat4 r  = {};
  r.m[0]  = 1.f;
  r.m[5]  = 1.f;
  r.m[10] = 1.f;
  r.m[15] = 1.f;
  return r;
}

// Load 16 consecutive column-major floats (the `float[16]` layout of the
// public ommlod_BoneDesc / ommlod_ElementAttachment / ommlod_OmmSourceEntry
// transforms).
inline Mat4 mat4FromFloats(const float* f)
{
  Mat4 r;
  std::memcpy(r.m, f, 16 * sizeof(float));
  return r;
}

inline Mat4 mat4FromMat3AndTranslation(const Mat3& rot, vec3 t)
{
  Mat4 r  = {};
  r.m[0]  = rot.col[0].x;
  r.m[1]  = rot.col[0].y;
  r.m[2]  = rot.col[0].z;
  r.m[4]  = rot.col[1].x;
  r.m[5]  = rot.col[1].y;
  r.m[6]  = rot.col[1].z;
  r.m[8]  = rot.col[2].x;
  r.m[9]  = rot.col[2].y;
  r.m[10] = rot.col[2].z;
  r.m[12] = t.x;
  r.m[13] = t.y;
  r.m[14] = t.z;
  r.m[15] = 1.f;
  return r;
}

// out = a * b.
inline Mat4 mul(const Mat4& a, const Mat4& b)
{
  Mat4 r = {};
  for(int32_t col = 0; col < 4; ++col)
  {
    for(int32_t row = 0; row < 4; ++row)
    {
      float sum = 0.0f;
      for(int32_t k = 0; k < 4; ++k)
        sum += a.m[k * 4 + row] * b.m[col * 4 + k];
      r.m[col * 4 + row] = sum;
    }
  }
  return r;
}

inline vec3 transformPoint(const Mat4& m, vec3 p)
{
  return {m.m[0] * p.x + m.m[4] * p.y + m.m[8] * p.z + m.m[12], m.m[1] * p.x + m.m[5] * p.y + m.m[9] * p.z + m.m[13],
          m.m[2] * p.x + m.m[6] * p.y + m.m[10] * p.z + m.m[14]};
}

inline vec3 translation(const Mat4& m)
{
  return {m.m[12], m.m[13], m.m[14]};
}

// Cofactor inverse. Near-singular input yields identity rather than NaN: the
// only caller (bone merge schedule) projects pivots into element space, where
// a wrong-but-finite frame biases one arc estimate while NaN would poison the
// whole schedule. Keep the fallback; do not make it an error.
inline Mat4 inverse(const Mat4& m)
{
  const float* s = m.m;
  float        inv[16];

  inv[0] = s[5] * s[10] * s[15] - s[5] * s[11] * s[14] - s[9] * s[6] * s[15] + s[9] * s[7] * s[14]
           + s[13] * s[6] * s[11] - s[13] * s[7] * s[10];
  inv[4] = -s[4] * s[10] * s[15] + s[4] * s[11] * s[14] + s[8] * s[6] * s[15] - s[8] * s[7] * s[14]
           - s[12] * s[6] * s[11] + s[12] * s[7] * s[10];
  inv[8] = s[4] * s[9] * s[15] - s[4] * s[11] * s[13] - s[8] * s[5] * s[15] + s[8] * s[7] * s[13] + s[12] * s[5] * s[11]
           - s[12] * s[7] * s[9];
  inv[12] = -s[4] * s[9] * s[14] + s[4] * s[10] * s[13] + s[8] * s[5] * s[14] - s[8] * s[6] * s[13]
            - s[12] * s[5] * s[10] + s[12] * s[6] * s[9];

  inv[1]  = -s[1] * s[10] * s[15] + s[1] * s[11] * s[14] + s[9] * s[2] * s[15] - s[9] * s[3] * s[14]
            - s[13] * s[2] * s[11] + s[13] * s[3] * s[10];
  inv[5]  = s[0] * s[10] * s[15] - s[0] * s[11] * s[14] - s[8] * s[2] * s[15] + s[8] * s[3] * s[14]
            + s[12] * s[2] * s[11] - s[12] * s[3] * s[10];
  inv[9]  = -s[0] * s[9] * s[15] + s[0] * s[11] * s[13] + s[8] * s[1] * s[15] - s[8] * s[3] * s[13]
            - s[12] * s[1] * s[11] + s[12] * s[3] * s[9];
  inv[13] = s[0] * s[9] * s[14] - s[0] * s[10] * s[13] - s[8] * s[1] * s[14] + s[8] * s[2] * s[13]
            + s[12] * s[1] * s[10] - s[12] * s[2] * s[9];

  inv[2]  = s[1] * s[6] * s[15] - s[1] * s[7] * s[14] - s[5] * s[2] * s[15] + s[5] * s[3] * s[14] + s[13] * s[2] * s[7]
            - s[13] * s[3] * s[6];
  inv[6]  = -s[0] * s[6] * s[15] + s[0] * s[7] * s[14] + s[4] * s[2] * s[15] - s[4] * s[3] * s[14] - s[12] * s[2] * s[7]
            + s[12] * s[3] * s[6];
  inv[10] = s[0] * s[5] * s[15] - s[0] * s[7] * s[13] - s[4] * s[1] * s[15] + s[4] * s[3] * s[13] + s[12] * s[1] * s[7]
            - s[12] * s[3] * s[5];
  inv[14] = -s[0] * s[5] * s[14] + s[0] * s[6] * s[13] + s[4] * s[1] * s[14] - s[4] * s[2] * s[13] - s[12] * s[1] * s[6]
            + s[12] * s[2] * s[5];

  inv[3]  = -s[1] * s[6] * s[11] + s[1] * s[7] * s[10] + s[5] * s[2] * s[11] - s[5] * s[3] * s[10] - s[9] * s[2] * s[7]
            + s[9] * s[3] * s[6];
  inv[7]  = s[0] * s[6] * s[11] - s[0] * s[7] * s[10] - s[4] * s[2] * s[11] + s[4] * s[3] * s[10] + s[8] * s[2] * s[7]
            - s[8] * s[3] * s[6];
  inv[11] = -s[0] * s[5] * s[11] + s[0] * s[7] * s[9] + s[4] * s[1] * s[11] - s[4] * s[3] * s[9] - s[8] * s[1] * s[7]
            + s[8] * s[3] * s[5];
  inv[15] = s[0] * s[5] * s[10] - s[0] * s[6] * s[9] - s[4] * s[1] * s[10] + s[4] * s[2] * s[9] + s[8] * s[1] * s[6]
            - s[8] * s[2] * s[5];

  float det = s[0] * inv[0] + s[1] * inv[4] + s[2] * inv[8] + s[3] * inv[12];
  if(std::abs(det) < 1e-30f)
    return mat4Identity();

  float invDet = 1.0f / det;
  Mat4  result;
  for(int32_t i = 0; i < 16; ++i)
    result.m[i] = inv[i] * invDet;
  return result;
}

/* ---- Raw-float helpers used by the bake setup ----------------------------- */

// Transform a point by a 3x4 row-major matrix: [r00 r01 r02 tx; r10 r11 r12 ty; r20 r21 r22 tz]
inline vec3 transformPoint3x4(const float* m, vec3 p)
{
  return {m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3], m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
          m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]};
}

// Expand an AABB by the 8 corners of another AABB transformed by a 4x4 column-major matrix.
inline void addTransformedAABB(vec3& lo, vec3& hi, const float* aabbMin, const float* aabbMax, const float* xform4x4)
{
  vec3 corners[8] = {{aabbMin[0], aabbMin[1], aabbMin[2]}, {aabbMax[0], aabbMin[1], aabbMin[2]},
                     {aabbMin[0], aabbMax[1], aabbMin[2]}, {aabbMax[0], aabbMax[1], aabbMin[2]},
                     {aabbMin[0], aabbMin[1], aabbMax[2]}, {aabbMax[0], aabbMin[1], aabbMax[2]},
                     {aabbMin[0], aabbMax[1], aabbMax[2]}, {aabbMax[0], aabbMax[1], aabbMax[2]}};

  for(int32_t i = 0; i < 8; i++)
  {
    vec3 c = corners[i];
    // 4x4 column-major: col0=[0..3], col1=[4..7], col2=[8..11], col3=[12..15]
    vec3 t = {xform4x4[0] * c.x + xform4x4[4] * c.y + xform4x4[8] * c.z + xform4x4[12],
              xform4x4[1] * c.x + xform4x4[5] * c.y + xform4x4[9] * c.z + xform4x4[13],
              xform4x4[2] * c.x + xform4x4[6] * c.y + xform4x4[10] * c.z + xform4x4[14]};
    lo     = vmin(lo, t);
    hi     = vmax(hi, t);
  }
}

// out = A * B on raw column-major floats; the `float[16]` form of `mul`.
inline void mat4x4Mul(float* out, const float* A, const float* B)
{
  std::memcpy(out, mul(mat4FromFloats(A), mat4FromFloats(B)).m, 16 * sizeof(float));
}

// Convert 4x4 column-major to 3x4 row-major (transpose upper 3 rows)
inline void mat4ColMajorTo3x4RowMajor(float* out3x4, const float* m4x4)
{
  out3x4[0]  = m4x4[0];
  out3x4[1]  = m4x4[4];
  out3x4[2]  = m4x4[8];
  out3x4[3]  = m4x4[12];
  out3x4[4]  = m4x4[1];
  out3x4[5]  = m4x4[5];
  out3x4[6]  = m4x4[9];
  out3x4[7]  = m4x4[13];
  out3x4[8]  = m4x4[2];
  out3x4[9]  = m4x4[6];
  out3x4[10] = m4x4[10];
  out3x4[11] = m4x4[14];
}

}  // namespace math
}  // namespace ommlod

#endif /* OMMLOD_MATH_H_ */
