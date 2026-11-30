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
 * OMM proxy generation: build a small set of enclosing proxy triangles
 * to stand in for the source geometry during opacity-micromap baking.
 *
 * Four entry points (declared in `ommlod.h`):
 *
 *   - `ommlod_createOmmProxies` runs the full OBB-tree pipeline:
 *        1. Concatenate source meshes into a flat vertex/triangle buffer.
 *        2. Build an OBB tree by recursively splitting on the principal
 *           axis (PCA via Eigen's SelfAdjointEigenSolver).  Splits use
 *           a SAH-like cost with bounded volumes.
 *        3. For each leaf, decide bake-vs-flatten by comparing
 *           `estimateOmmBytesForLeaf` (proxy + opacity-micromap data
 *           cost) against `estimateSourceTrianglesBytes` (keep source
 *           triangles cost).
 *        4. Phase 1 (flatten): emit the leaf's source triangles
 *           verbatim, marking them with `OMMLOD_OMM_INDEX_FULLY_OPAQUE`.
 *        5. Phase 2 (bake): emit 3 enclosing proxy triangles per leaf
 *           (or 6 for quads), one per principal-plane projection. With
 *           `ommlod_OmmFlagFitLeafPlanes`, fit 3 local planes instead; all
 *           three fitted planes share the leaf group so the baker can split
 *           coverage across them by fit quality;
 *           per-triangle material is tagged with the
 *           `OMMLOD_OMM_MATERIAL_MICROMAP_BASE - micromapIdx` sentinel
 *           so the consumer's hit shaders can identify proxy triangles
 *           versus regular geometry.
 *
 *   - `ommlod_createOmmFromAABB` is the cheap fallback for the "no
 *     source mesh" case: build exactly 3 enclosing equilateral proxy
 *     triangles directly from an AABB.
 *
 *   - `ommlod_buildOmmCostTree` and the estimate helpers expose steps 2 and
 *     3 to cost models without emitting anything.
 *
 *   - `ommlod_destroyOmmResult` is the matching destroy that frees every
 *     pointer field and zeroes the struct.
 *
 * Vector / matrix algebra comes from the private `ommlod_math.h` (vec3 with
 * operator overloads, the 3x3 orientation matrix `Mat3`, column-major
 * `Mat4`); `Vec3` below is an alias onto it.  Eigen is used only for the
 * self-adjoint eigen-decomposition of the OBB covariance.
 */

#include "ommlod_internal.h"
#include "ommlod_math.h"

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

/* ======================================================================== */
/* Math types (see ommlod_math.h)                                           */
/* ======================================================================== */

using Vec3 = ommlod::math::vec3;
using ommlod::math::cross;
using ommlod::math::dot;
using ommlod::math::length;
using ommlod::math::lengthSq;
using ommlod::math::makeVec3;
using ommlod::math::Mat3;
using ommlod::math::mat3FromCols;
using ommlod::math::Mat4;
using ommlod::math::mat4FromMat3AndTranslation;
using ommlod::math::mat4Identity;
using ommlod::math::mul;
using ommlod::math::normalize;
using ommlod::math::transformPoint;
using ommlod::math::transpose;
using ommlod::math::vmax;
using ommlod::math::vmin;

inline float vec3At(Vec3 v, int32_t i)
{
  return (&v.x)[i];
}

/* ======================================================================== */
/* Internal data structures                                                 */
/* ======================================================================== */

struct Triangle
{
  uint32_t i0, i1, i2;
  float    area;
};

struct OBBNode
{
  Vec3    center;
  Vec3    halfSizes;
  Mat3    orientation;
  int32_t startIdx;
  int32_t endIdx;
};

struct FittedPlane
{
  Vec3  center;
  Vec3  normal;
  Vec3  tangent;
  Vec3  bitangent;
  float minU;
  float maxU;
  float minV;
  float maxV;
  bool  hasTriangles;
};

/* ======================================================================== */
/* Geometry helpers                                                          */
/* ======================================================================== */

inline float computeTriangleAreaFromPos(Vec3 v0, Vec3 v1, Vec3 v2)
{
  return 0.5f * length(cross(v1 - v0, v2 - v0));
}

inline float computeTriangleArea(const std::vector<Vec3>& vertices, const Triangle& tri)
{
  return computeTriangleAreaFromPos(vertices[tri.i0], vertices[tri.i1], vertices[tri.i2]);
}

inline float computeOBBVolume(Vec3 halfSizes)
{
  return 8.f * halfSizes.x * halfSizes.y * halfSizes.z;
}

inline Vec3 computeCentroid(const std::vector<Vec3>& vertices, const Triangle& tri)
{
  return (1.f / 3.f) * (vertices[tri.i0] + vertices[tri.i1] + vertices[tri.i2]);
}

inline Vec3 computeTriangleNormalOrFallback(const std::vector<Vec3>& vertices, const Triangle& tri, Vec3 fallback)
{
  Vec3  n   = cross(vertices[tri.i1] - vertices[tri.i0], vertices[tri.i2] - vertices[tri.i0]);
  float len = length(n);
  return len > 1e-20f ? (1.f / len) * n : fallback;
}

inline float distancePointToPlane(Vec3 point, Vec3 planeCenter, Vec3 planeNormal)
{
  return dot(point - planeCenter, planeNormal);
}

/* ======================================================================== */
/* Area estimation (bake-vs-flatten decision)                               */
/*                                                                          */
/* For each OBB leaf the algorithm compares two sizing estimates:           */
/*   - "bake": cost of producing 3 (or 6) enclosing proxy triangles plus    */
/*     the opacity-micromap bits/data they entail (`estimateOmmBytesFor     */
/*     Leaf`).                                                              */
/*   - "flatten": cost of keeping the source triangles unchanged            */
/*     (`estimateSourceTrianglesBytes`).                                    */
/* If bake is cheaper the leaf is replaced by proxies; otherwise the leaf   */
/* survives intact in the proxy mesh.                                       */
/* ======================================================================== */

// Orient (xaxis, hsX) as the major extent so an enclosing equilateral
// triangle is always built with hsX >= hsY.
inline void sortEquilateralAxes(Vec3& xaxis, Vec3& yaxis, float& hsX, float& hsY)
{
  if(hsY > hsX)
  {
    Vec3 tmp = xaxis;
    xaxis    = yaxis;
    yaxis    = tmp;
    float t  = hsX;
    hsX      = hsY;
    hsY      = t;
  }
}

// Half base width `w` and apex height `h` of the equilateral-shaped triangle
// enclosing a rectangle of half sizes (hsX, hsY), hsX >= hsY: the base spans
// [-w, w] at v = -hsY and the apex sits at v = h.
inline void computeEquilateralEnclosingExtents(float hsX, float hsY, float& w, float& h)
{
  w = 2.f * hsY / std::sqrt(3.f) + hsX;
  h = hsY + std::sqrt(3.f) * hsX;
}

// Corners of the enclosing equilateral triangle of a rectangle with half sizes
// (hsX, hsY) centered at `c` in the (xaxis, yaxis) plane.
inline void buildEquilateralEnclosingTriangle(Vec3 c, Vec3 xaxis, Vec3 yaxis, float hsX, float hsY, Vec3 pos[3])
{
  sortEquilateralAxes(xaxis, yaxis, hsX, hsY);
  float w, h;
  computeEquilateralEnclosingExtents(hsX, hsY, w, h);
  pos[0] = c - w * xaxis - hsY * yaxis;
  pos[1] = c + w * xaxis - hsY * yaxis;
  pos[2] = c + h * yaxis;
}

inline float computeEquilateralEnclosingArea(float a, float b)
{
  float x = std::max(a, b);
  float y = std::min(a, b);
  float w, h;
  computeEquilateralEnclosingExtents(x, y, w, h);
  return w * (h + y);
}

inline float computeRectangleArea(float a, float b)
{
  return 4.f * a * b;
}

inline float computeEnclosingSquareArea(float a, float b)
{
  float r = std::max(a, b);
  return 4.f * r * r;
}

// Ideal micro-triangle count -> OMM subdivision level (log4, rounded), clamped to
// [0, OMMLOD_MAX_SUBDIVISION_LEVEL]; the count is clamped first so the float-to-int cast is defined.
inline uint32_t subdivisionLevelFromContinuous(float continuousMicroTri)
{
  if(!(continuousMicroTri > 0.f))
    return 0u;
  const float maxMicroTri = static_cast<float>(1u << (2 * OMMLOD_MAX_SUBDIVISION_LEVEL));
  uint32_t    microTri    = (uint32_t)std::min(std::max(1.0f, continuousMicroTri), maxMicroTri);
  uint32_t    level       = (uint32_t)(std::log2(static_cast<float>(microTri)) / 2.0f + 0.5f);
  return std::min<uint32_t>(level, OMMLOD_MAX_SUBDIVISION_LEVEL);
}

// Fragment level F of a card: clamped so the micromap level F + S stays within OMMLOD_MAX_SUBDIVISION_LEVEL.
inline uint32_t fragmentSubdivisionLevelFromContinuous(float continuousMicroTri, uint32_t superSampleSubdivisionLevel)
{
  return std::min(subdivisionLevelFromContinuous(continuousMicroTri),
                  uint32_t(OMMLOD_MAX_SUBDIVISION_LEVEL) - superSampleSubdivisionLevel);
}

// Fragment count 4^F of a card, at the clamped level F the card is emitted with.
inline uint64_t realizedFragmentsFromContinuous(float continuousMicroTri, uint32_t superSampleSubdivisionLevel)
{
  if(continuousMicroTri <= 0.f)
    return 0u;
  uint32_t L = fragmentSubdivisionLevelFromContinuous(continuousMicroTri, superSampleSubdivisionLevel);
  return uint64_t(1) << (2 * L);
}

// Cost of a card plane that must never be baked (zero area), and the cap of every byte estimate:
// half the size_t range, so a leaf at the cap stays flattened.
constexpr size_t kProhibitiveBytes = ~size_t(0) / 2 + 1;

// A non-negative estimate in bytes as size_t, capped; NaN maps to the cap.
inline size_t bytesFromEstimate(double bytes)
{
  if(!(bytes < double(kProhibitiveBytes)))
    return kProhibitiveBytes;
  return bytes > 0.0 ? size_t(bytes) : 0u;
}

inline size_t multiplyBytesSaturated(size_t count, size_t bytes)
{
  return count != 0 && bytes > kProhibitiveBytes / count ? kProhibitiveBytes : count * bytes;
}

inline size_t addBytesSaturated(size_t a, size_t b)
{
  return a > ~size_t(0) - b ? ~size_t(0) : a + b;
}

inline size_t computeInnerOuterBytes(float areaEnclosing, float areaInner, float microTrianglesPerArea, float bitsInner, float bitsOuter, uint32_t superSampleSubdivisionLevel)
{
  if(areaEnclosing == 0.f || std::isnan(areaEnclosing))
    return kProhibitiveBytes;
  float realizedCount = (float)realizedFragmentsFromContinuous(areaEnclosing * microTrianglesPerArea, superSampleSubdivisionLevel);
  float realizedInner = realizedCount * (areaInner / areaEnclosing);
  float realizedOuter = realizedCount - realizedInner;
  return bytesFromEstimate(std::ceil((realizedInner * bitsInner + realizedOuter * bitsOuter) / 8.0));
}

inline size_t estimateOmmBytesForLeaf(Vec3 halfSizes, float microTrianglesPerArea, const ommlod_OmmOptions& opts)
{
  const bool useQuads = (opts.flags & ommlod_OmmFlagQuad) != 0;

  float (*enclosingArea)(float, float) = useQuads ? &computeEnclosingSquareArea : &computeEquilateralEnclosingArea;
  float  areaEnclXY                    = enclosingArea(halfSizes.x, halfSizes.y);
  float  areaEnclXZ                    = enclosingArea(halfSizes.x, halfSizes.z);
  float  areaEnclYZ                    = enclosingArea(halfSizes.y, halfSizes.z);
  float  areaInnerXY                   = computeRectangleArea(halfSizes.x, halfSizes.y);
  float  areaInnerXZ                   = computeRectangleArea(halfSizes.x, halfSizes.z);
  float  areaInnerYZ                   = computeRectangleArea(halfSizes.y, halfSizes.z);
  const uint32_t S                             = opts.superSampleSubdivisionLevel;
  size_t bytes = computeInnerOuterBytes(areaEnclXY, areaInnerXY, microTrianglesPerArea, opts.bitsPerMicrotriInner,
                                        opts.bitsPerMicrotriOuter, S);
  bytes        = addBytesSaturated(bytes, computeInnerOuterBytes(areaEnclXZ, areaInnerXZ, microTrianglesPerArea,
                                                                 opts.bitsPerMicrotriInner, opts.bitsPerMicrotriOuter, S));
  bytes        = addBytesSaturated(bytes, computeInnerOuterBytes(areaEnclYZ, areaInnerYZ, microTrianglesPerArea,
                                                                 opts.bitsPerMicrotriInner, opts.bitsPerMicrotriOuter, S));
  uint32_t numProxyTris = useQuads ? 6u : 3u;
  return addBytesSaturated(bytes, multiplyBytesSaturated(numProxyTris, bytesFromEstimate(opts.bytesPerTriangleOmm)));
}

inline size_t estimateSourceTrianglesBytes(int32_t numTriangles, const ommlod_OmmOptions& opts)
{
  if(numTriangles <= 0)
    return 0u;
  return multiplyBytesSaturated(static_cast<size_t>(numTriangles), bytesFromEstimate(opts.bytesPerTriangleSource));
}

/* ======================================================================== */
/* PCA / covariance / eigen decomposition                                   */
/* ======================================================================== */

Mat3 computeCovarianceMatrix(const std::vector<Vec3>&     vertices,
                             const std::vector<Triangle>& triangles,
                             const std::vector<int32_t>&  indices,
                             int32_t                      startIdx,
                             int32_t                      endIdx)
{
  const int32_t numTriangles = endIdx - startIdx;

  Vec3 sumV = {0, 0, 0};
  for(int32_t i = startIdx; i < endIdx; ++i)
  {
    const Triangle& t = triangles[indices[i]];
    sumV              = sumV + vertices[t.i0] + vertices[t.i1] + vertices[t.i2];
  }

  float denomV   = static_cast<float>(int64_t(3) * std::max(0, numTriangles));
  Vec3  centroid = denomV > 0.f ? (1.f / denomV) * sumV : makeVec3(0, 0, 0);

  float s00 = 0, s01 = 0, s02 = 0;
  float s10 = 0, s11 = 0, s12 = 0;
  float s20 = 0, s21 = 0, s22 = 0;

  for(int32_t i = startIdx; i < endIdx; ++i)
  {
    const Triangle& tri      = triangles[indices[i]];
    Vec3            verts[3] = {vertices[tri.i0], vertices[tri.i1], vertices[tri.i2]};
    for(int32_t k = 0; k < 3; ++k)
    {
      Vec3 c = verts[k] - centroid;
      s00 += c.x * c.x;
      s01 += c.x * c.y;
      s02 += c.x * c.z;
      s10 += c.y * c.x;
      s11 += c.y * c.y;
      s12 += c.y * c.z;
      s20 += c.z * c.x;
      s21 += c.z * c.y;
      s22 += c.z * c.z;
    }
  }

  float covDenom = static_cast<float>(int64_t(numTriangles) * 3 - 1);
  Mat3  cov      = {};
  if(covDenom > 0.f)
  {
    float sc   = 1.f / covDenom;
    cov.col[0] = {s00 * sc, s01 * sc, s02 * sc};
    cov.col[1] = {s10 * sc, s11 * sc, s12 * sc};
    cov.col[2] = {s20 * sc, s21 * sc, s22 * sc};
  }
  return cov;
}

void eigenDecompose(const Mat3& covariance, Mat3& eigenvectors, Vec3& eigenvalues)
{
  Eigen::Matrix3f eigenCov;
  eigenCov << covariance.col[0].x, covariance.col[0].y, covariance.col[0].z, covariance.col[1].x, covariance.col[1].y,
      covariance.col[1].z, covariance.col[2].x, covariance.col[2].y, covariance.col[2].z;

  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver(eigenCov);
  Eigen::Vector3f                                eigenVals = solver.eigenvalues();
  Eigen::Matrix3f                                eigenVecs = solver.eigenvectors();

  eigenvalues         = {eigenVals[2], eigenVals[1], eigenVals[0]};
  eigenvectors.col[0] = {eigenVecs(0, 2), eigenVecs(1, 2), eigenVecs(2, 2)};
  eigenvectors.col[1] = {eigenVecs(0, 1), eigenVecs(1, 1), eigenVecs(2, 1)};
  eigenvectors.col[2] = {eigenVecs(0, 0), eigenVecs(1, 0), eigenVecs(2, 0)};
}

Mat3 orthonormalize(const Mat3& m)
{
  Vec3 u = normalize(m.col[0]);
  Vec3 v = normalize(m.col[1] - dot(m.col[1], u) * u);
  Vec3 w = normalize(m.col[2] - dot(m.col[2], u) * u - dot(m.col[2], v) * v);
  return mat3FromCols(u, v, w);
}

/* ======================================================================== */
/* Fitted leaf planes                                                       */
/*                                                                          */
/* Approximate a leaf OBB with three planes. Seed from large, mutually      */
/* non-parallel triangles, then iterate assign-and-refit (k-means style)    */
/* so each triangle lands on the plane it fits best.                        */
/* ======================================================================== */

// OBB axis used when a plane has no usable triangle normal.
Vec3 fallbackLeafNormal(const OBBNode& obb, int32_t planeIndex)
{
  switch(planeIndex)
  {
    case 0:
      return normalize(obb.orientation.col[2]);
    case 1:
      return normalize(obb.orientation.col[1]);
    default:
      return normalize(obb.orientation.col[0]);
  }
}

// Squared leaf size so angular mismatch in trianglePlaneFitCost is in the
// same units as squared point-to-plane distance.
float leafScaleSq(const OBBNode& obb)
{
  const float maxHalf = std::max(std::max(obb.halfSizes.x, obb.halfSizes.y), obb.halfSizes.z);
  return std::max(maxHalf * maxHalf, 1e-12f);
}

// Orthonormal tangent/bitangent for the plane, used to measure UV extents.
void buildPlaneBasis(FittedPlane& plane)
{
  plane.normal = normalize(plane.normal);
  if(lengthSq(plane.normal) <= 1e-20f)
    plane.normal = makeVec3(0, 0, 1);

  Vec3 helper   = (std::fabs(plane.normal.z) < 0.9f) ? makeVec3(0, 0, 1) : makeVec3(0, 1, 0);
  plane.tangent = normalize(cross(helper, plane.normal));
  if(lengthSq(plane.tangent) <= 1e-20f)
    plane.tangent = makeVec3(1, 0, 0);
  plane.bitangent = normalize(cross(plane.normal, plane.tangent));
  plane.tangent   = normalize(cross(plane.bitangent, plane.normal));
}

// Weight of the normal-misalignment term against the mean squared distance in
// trianglePlaneFitCost; both are in squared leaf units.
constexpr float kPlaneFitAngleWeight = 0.05f;

// Upper bound on the assign / refit rounds of fitLeafPlanes; the loop stops
// earlier once no triangle changes plane.
constexpr int32_t kPlaneFitMaxIterations = 8;

// How poorly a triangle sits on a plane: mean squared vertex distance plus a
// small penalty when the triangle normal is not aligned with the plane.
float trianglePlaneFitCost(const std::vector<Vec3>& vertices, const Triangle& tri, const FittedPlane& plane, float scaleSq)
{
  float d0 = distancePointToPlane(vertices[tri.i0], plane.center, plane.normal);
  float d1 = distancePointToPlane(vertices[tri.i1], plane.center, plane.normal);
  float d2 = distancePointToPlane(vertices[tri.i2], plane.center, plane.normal);

  const float distanceCost = (d0 * d0 + d1 * d1 + d2 * d2) * (1.f / 3.f);
  const Vec3  triNormal    = computeTriangleNormalOrFallback(vertices, tri, plane.normal);
  const float alignment    = std::min(1.f, std::fabs(dot(triNormal, plane.normal)));
  const float angleCost    = (1.f - alignment) * scaleSq;
  return distanceCost + kPlaneFitAngleWeight * angleCost;
}

// Seed the three planes before assignment. Start from the OBB axes, then
// greedily pick one triangle per plane: large area, and a normal that is not
// parallel to planes already chosen. Center and normal come from that triangle.
void initializeFittedLeafPlanes(const std::vector<Vec3>&     vertices,
                                const std::vector<Triangle>& triangles,
                                const std::vector<int32_t>&  indices,
                                const OBBNode&               obb,
                                FittedPlane                  planes[3])
{
  for(int32_t pi = 0; pi < 3; ++pi)
  {
    planes[pi]              = {};
    planes[pi].center       = obb.center;
    planes[pi].normal       = fallbackLeafNormal(obb, pi);
    planes[pi].minU         = FLT_MAX;
    planes[pi].maxU         = -FLT_MAX;
    planes[pi].minV         = FLT_MAX;
    planes[pi].maxV         = -FLT_MAX;
    planes[pi].hasTriangles = false;
    buildPlaneBasis(planes[pi]);
  }

  for(int32_t pi = 0; pi < 3; ++pi)
  {
    float   bestScore = -FLT_MAX;
    int32_t bestTri   = -1;
    Vec3    bestN     = planes[pi].normal;

    for(int32_t si = obb.startIdx; si < obb.endIdx; ++si)
    {
      const Triangle& tri = triangles[indices[si]];
      if(tri.area <= 0.f)
        continue;

      Vec3  n          = computeTriangleNormalOrFallback(vertices, tri, planes[pi].normal);
      float separation = 1.f;
      for(int32_t prev = 0; prev < pi; ++prev)
        separation = std::min(separation, 1.f - std::fabs(dot(n, planes[prev].normal)));

      const float score = tri.area * std::max(0.001f, separation);
      if(score > bestScore)
      {
        bestScore = score;
        bestTri   = indices[si];
        bestN     = n;
      }
    }

    if(bestTri >= 0)
    {
      planes[pi].center = computeCentroid(vertices, triangles[bestTri]);
      planes[pi].normal = bestN;
      buildPlaneBasis(planes[pi]);
    }
  }
}

// Least-squares plane through the triangles currently assigned to this plane:
// area-weighted centroid, then the covariance eigenvector of smallest variance
// as the normal. Sign is kept consistent with the previous normal.
bool refitFittedLeafPlane(const std::vector<Vec3>&     vertices,
                          const std::vector<Triangle>& triangles,
                          const std::vector<int32_t>&  indices,
                          const OBBNode&               obb,
                          const std::vector<uint32_t>& assignment,
                          uint32_t                     planeIndex,
                          FittedPlane&                 plane)
{
  double weightSum = 0.0;
  double sx = 0.0, sy = 0.0, sz = 0.0;

  for(int32_t si = obb.startIdx; si < obb.endIdx; ++si)
  {
    if(assignment[si - obb.startIdx] != planeIndex)
      continue;

    const Triangle& tri = triangles[indices[si]];
    if(tri.area <= 0.f)
      continue;

    Vec3 centroid = computeCentroid(vertices, tri);
    weightSum += double(tri.area);
    sx += double(tri.area) * double(centroid.x);
    sy += double(tri.area) * double(centroid.y);
    sz += double(tri.area) * double(centroid.z);
  }

  if(weightSum <= 0.0)
    return false;

  Vec3 center = makeVec3(float(sx / weightSum), float(sy / weightSum), float(sz / weightSum));

  double c00 = 0.0, c01 = 0.0, c02 = 0.0;
  double c10 = 0.0, c11 = 0.0, c12 = 0.0;
  double c20 = 0.0, c21 = 0.0, c22 = 0.0;

  for(int32_t si = obb.startIdx; si < obb.endIdx; ++si)
  {
    if(assignment[si - obb.startIdx] != planeIndex)
      continue;

    const Triangle& tri = triangles[indices[si]];
    if(tri.area <= 0.f)
      continue;

    Vec3  verts[3] = {vertices[tri.i0], vertices[tri.i1], vertices[tri.i2]};
    float w        = tri.area * (1.f / 3.f);
    for(int32_t vi = 0; vi < 3; ++vi)
    {
      Vec3 d = verts[vi] - center;
      c00 += double(w) * double(d.x) * double(d.x);
      c01 += double(w) * double(d.x) * double(d.y);
      c02 += double(w) * double(d.x) * double(d.z);
      c10 += double(w) * double(d.y) * double(d.x);
      c11 += double(w) * double(d.y) * double(d.y);
      c12 += double(w) * double(d.y) * double(d.z);
      c20 += double(w) * double(d.z) * double(d.x);
      c21 += double(w) * double(d.z) * double(d.y);
      c22 += double(w) * double(d.z) * double(d.z);
    }
  }

  Mat3 cov;
  cov.col[0] = {float(c00), float(c01), float(c02)};
  cov.col[1] = {float(c10), float(c11), float(c12)};
  cov.col[2] = {float(c20), float(c21), float(c22)};

  Vec3 eigenvalues;
  Mat3 eigenvectors;
  eigenDecompose(cov, eigenvectors, eigenvalues);

  Vec3 normal = normalize(eigenvectors.col[2]);
  if(lengthSq(normal) <= 1e-20f)
    normal = fallbackLeafNormal(obb, int32_t(planeIndex));
  if(dot(normal, plane.normal) < 0.f)
    normal = -normal;

  plane.center = center;
  plane.normal = normal;
  buildPlaneBasis(plane);
  return true;
}

// Revive a plane that received no triangles: steal the worst-fitting triangle
// (highest area-weighted cost) from the other planes and reseat this plane on it.
void reinitializeEmptyFittedPlane(const std::vector<Vec3>&     vertices,
                                  const std::vector<Triangle>& triangles,
                                  const std::vector<int32_t>&  indices,
                                  const OBBNode&               obb,
                                  const std::vector<uint32_t>& assignment,
                                  FittedPlane                  planes[3],
                                  uint32_t                     planeIndex,
                                  float                        scaleSq)
{
  float   worstCost = -FLT_MAX;
  int32_t worstTri  = -1;

  for(int32_t si = obb.startIdx; si < obb.endIdx; ++si)
  {
    const uint32_t  assignedPlane = assignment[si - obb.startIdx];
    const Triangle& tri           = triangles[indices[si]];
    const float     cost          = tri.area * trianglePlaneFitCost(vertices, tri, planes[assignedPlane], scaleSq);
    if(cost > worstCost)
    {
      worstCost = cost;
      worstTri  = indices[si];
    }
  }

  if(worstTri >= 0)
  {
    const Triangle& tri       = triangles[worstTri];
    planes[planeIndex].center = computeCentroid(vertices, tri);
    planes[planeIndex].normal = computeTriangleNormalOrFallback(vertices, tri, fallbackLeafNormal(obb, int32_t(planeIndex)));
  }
  else
  {
    planes[planeIndex].center = obb.center;
    planes[planeIndex].normal = fallbackLeafNormal(obb, int32_t(planeIndex));
  }
  buildPlaneBasis(planes[planeIndex]);
}

// UV AABB of every leaf vertex projected onto each plane, padded so empty or
// needle-thin planes still have a usable rectangle.
void computeFittedPlaneExtents(const std::vector<Vec3>&     vertices,
                               const std::vector<Triangle>& triangles,
                               const std::vector<int32_t>&  indices,
                               const OBBNode&               obb,
                               FittedPlane                  planes[3])
{
  const float maxHalf = std::max(std::max(obb.halfSizes.x, obb.halfSizes.y), obb.halfSizes.z);
  const float minHalf = std::max(maxHalf * 1e-4f, 1e-6f);
  const float pad     = std::max(maxHalf * 1e-4f, 1e-6f);

  for(int32_t pi = 0; pi < 3; ++pi)
  {
    planes[pi].minU         = FLT_MAX;
    planes[pi].maxU         = -FLT_MAX;
    planes[pi].minV         = FLT_MAX;
    planes[pi].maxV         = -FLT_MAX;
    planes[pi].hasTriangles = false;
    buildPlaneBasis(planes[pi]);
  }

  for(int32_t si = obb.startIdx; si < obb.endIdx; ++si)
  {
    const Triangle& tri = triangles[indices[si]];
    if(tri.area <= 0.f)
      continue;

    Vec3 verts[3] = {vertices[tri.i0], vertices[tri.i1], vertices[tri.i2]};

    for(uint32_t planeIndex = 0u; planeIndex < 3u; ++planeIndex)
    {
      FittedPlane& plane = planes[planeIndex];
      for(int32_t vi = 0; vi < 3; ++vi)
      {
        Vec3  rel          = verts[vi] - plane.center;
        float u            = dot(rel, plane.tangent);
        float v            = dot(rel, plane.bitangent);
        plane.minU         = std::min(plane.minU, u);
        plane.maxU         = std::max(plane.maxU, u);
        plane.minV         = std::min(plane.minV, v);
        plane.maxV         = std::max(plane.maxV, v);
        plane.hasTriangles = true;
      }
    }
  }

  for(int32_t pi = 0; pi < 3; ++pi)
  {
    FittedPlane& plane = planes[pi];
    if(!plane.hasTriangles)
    {
      plane.minU = -minHalf;
      plane.maxU = minHalf;
      plane.minV = -minHalf;
      plane.maxV = minHalf;
      continue;
    }

    plane.minU -= pad;
    plane.maxU += pad;
    plane.minV -= pad;
    plane.maxV += pad;

    float centerU = 0.5f * (plane.minU + plane.maxU);
    float centerV = 0.5f * (plane.minV + plane.maxV);
    float halfU   = std::max(0.5f * (plane.maxU - plane.minU), minHalf);
    float halfV   = std::max(0.5f * (plane.maxV - plane.minV), minHalf);
    plane.minU    = centerU - halfU;
    plane.maxU    = centerU + halfU;
    plane.minV    = centerV - halfV;
    plane.maxV    = centerV + halfV;
  }
}

// Index of the plane the triangle fits best (lowest trianglePlaneFitCost).
uint32_t bestFittingPlane(const std::vector<Vec3>& vertices, const Triangle& tri, const FittedPlane planes[3], float scaleSq)
{
  uint32_t best     = 0u;
  float    bestCost = trianglePlaneFitCost(vertices, tri, planes[0], scaleSq);
  for(uint32_t pi = 1; pi < 3; ++pi)
  {
    const float cost = trianglePlaneFitCost(vertices, tri, planes[pi], scaleSq);
    if(cost < bestCost)
    {
      bestCost = cost;
      best     = pi;
    }
  }
  return best;
}

// Fit three planes to a leaf: seed, then a few assign/refit iterations
// (re-seed any empty plane), then a final assignment and UV extents.
void fitLeafPlanes(const std::vector<Vec3>&     vertices,
                   const std::vector<Triangle>& triangles,
                   const std::vector<int32_t>&  indices,
                   const OBBNode&               obb,
                   FittedPlane                  planes[3],
                   std::vector<uint32_t>&       assignment)
{
  const int32_t localTriCount = obb.endIdx - obb.startIdx;
  assignment.assign(std::max(0, localTriCount), 0u);
  initializeFittedLeafPlanes(vertices, triangles, indices, obb, planes);

  if(localTriCount <= 0)
  {
    computeFittedPlaneExtents(vertices, triangles, indices, obb, planes);
    return;
  }

  const float scaleSq = leafScaleSq(obb);
  for(int32_t iteration = 0; iteration < kPlaneFitMaxIterations; ++iteration)
  {
    bool     changed   = false;
    uint32_t counts[3] = {0u, 0u, 0u};

    for(int32_t si = obb.startIdx; si < obb.endIdx; ++si)
    {
      const uint32_t best = bestFittingPlane(vertices, triangles[indices[si]], planes, scaleSq);

      uint32_t& dst = assignment[si - obb.startIdx];
      changed |= (dst != best);
      dst = best;
      counts[best]++;
    }

    for(uint32_t pi = 0; pi < 3; ++pi)
    {
      if(counts[pi] == 0)
        reinitializeEmptyFittedPlane(vertices, triangles, indices, obb, assignment, planes, pi, scaleSq);
      else
        refitFittedLeafPlane(vertices, triangles, indices, obb, assignment, pi, planes[pi]);
    }

    if(!changed && iteration > 0)
      break;
  }

  for(int32_t si = obb.startIdx; si < obb.endIdx; ++si)
    assignment[si - obb.startIdx] = bestFittingPlane(vertices, triangles[indices[si]], planes, scaleSq);

  computeFittedPlaneExtents(vertices, triangles, indices, obb, planes);
}

/* ======================================================================== */
/* OBB computation                                                          */
/* ======================================================================== */

void computeOBB(const std::vector<Vec3>&     vertices,
                const std::vector<Triangle>& triangles,
                const std::vector<int32_t>&  indices,
                int32_t                      startIdx,
                int32_t                      endIdx,
                Vec3&                        center,
                Vec3&                        halfSizes,
                Mat3&                        orientation)
{
  Mat3 covariance = computeCovarianceMatrix(vertices, triangles, indices, startIdx, endIdx);

  Vec3 eigenvalues;
  Mat3 eigenvectors;
  eigenDecompose(covariance, eigenvectors, eigenvalues);

  orientation = orthonormalize(eigenvectors);
  Mat3 Rt     = transpose(orientation);

  Vec3 mn = {FLT_MAX, FLT_MAX, FLT_MAX};
  Vec3 mx = {-FLT_MAX, -FLT_MAX, -FLT_MAX};

  for(int32_t i = startIdx; i < endIdx; ++i)
  {
    const Triangle& tri      = triangles[indices[i]];
    Vec3            verts[3] = {vertices[tri.i0], vertices[tri.i1], vertices[tri.i2]};
    for(int32_t k = 0; k < 3; ++k)
    {
      Vec3 p = mul(Rt, verts[k]);
      mn     = vmin(mn, p);
      mx     = vmax(mx, p);
    }
  }

  center    = 0.5f * (mn + mx);
  halfSizes = 0.5f * (mx - mn);
  center    = mul(orientation, center);
}

/* ======================================================================== */
/* Triangle splitting along principal axis                                  */
/*                                                                          */
/* SAH-style split: project each centroid onto the axis, sort, then run a   */
/* O(n) "left/right accumulating bounds" scan to pick the split index that  */
/* minimizes `volume(left) * area(left) + volume(right) * area(right)`.     */
/* ======================================================================== */

/* Per-node scratch for splitTriangles.  Owned by buildOBBTree and reused for
 * every node: the split runs once per internal node of every OBB tree, and a
 * LOD solver builds many trees per bake, often in parallel, so per-node
 * allocations would contend on the allocator. */
struct CentroidProjection
{
  float   dist;
  int32_t triIdx;
};

struct Bounds3
{
  Vec3  minV, maxV;
  float area;
};

struct OBBSplitScratch
{
  std::vector<CentroidProjection> centroidProjections;
  std::vector<Bounds3>            triBounds;
  std::vector<Bounds3>            leftAccum;
  std::vector<Bounds3>            rightAccumRev;
};

void splitTriangles(const std::vector<Vec3>&     vertices,
                    const std::vector<Triangle>& triangles,
                    std::vector<int32_t>&        indices,
                    int32_t                      startIdx,
                    int32_t                      endIdx,
                    Vec3                         axis,
                    OBBSplitScratch&             scratch,
                    int32_t&                     midIdx)
{
  const int32_t numTriangles = endIdx - startIdx;

  if(numTriangles <= 1)
  {
    midIdx = startIdx + std::max(0, numTriangles - 1);
    return;
  }

  std::vector<CentroidProjection>& centroidProjections = scratch.centroidProjections;
  centroidProjections.resize(numTriangles);
  for(int32_t i = 0; i < numTriangles; ++i)
  {
    int32_t triIdx                = indices[startIdx + i];
    Vec3    centroid              = computeCentroid(vertices, triangles[triIdx]);
    centroidProjections[i].dist   = dot(centroid, axis);
    centroidProjections[i].triIdx = triIdx;
  }

  std::sort(centroidProjections.begin(), centroidProjections.begin() + numTriangles,
            [](const CentroidProjection& a, const CentroidProjection& b) {
              return a.dist < b.dist || (a.dist == b.dist && a.triIdx < b.triIdx);
            });

  std::vector<Bounds3>& triBounds = scratch.triBounds;
  triBounds.resize(numTriangles);
  for(int32_t i = 0; i < numTriangles; ++i)
  {
    const Triangle& t  = triangles[centroidProjections[i].triIdx];
    Vec3            v0 = vertices[t.i0], v1 = vertices[t.i1], v2 = vertices[t.i2];
    triBounds[i] = {vmin(vmin(v0, v1), v2), vmax(vmax(v0, v1), v2), t.area};
  }

  std::vector<Bounds3>& leftAccum = scratch.leftAccum;
  leftAccum.resize(numTriangles);
  leftAccum[0] = triBounds[0];
  for(int32_t i = 1; i < numTriangles; ++i)
  {
    leftAccum[i] = {vmin(leftAccum[i - 1].minV, triBounds[i].minV), vmax(leftAccum[i - 1].maxV, triBounds[i].maxV),
                    leftAccum[i - 1].area + triBounds[i].area};
  }

  std::vector<Bounds3>& rightAccumRev = scratch.rightAccumRev;
  rightAccumRev.resize(numTriangles);
  rightAccumRev[0] = triBounds[numTriangles - 1];
  for(int32_t i = 1; i < numTriangles; ++i)
  {
    int32_t j = numTriangles - 1 - i;
    rightAccumRev[i] = {vmin(rightAccumRev[i - 1].minV, triBounds[j].minV),
                        vmax(rightAccumRev[i - 1].maxV, triBounds[j].maxV), rightAccumRev[i - 1].area + triBounds[j].area};
  }

  float   bestCost = FLT_MAX;
  int32_t bestIdx  = 0;
  for(int32_t i = 0; i < numTriangles - 1; ++i)
  {
    const Bounds3& lb = leftAccum[i];
    const Bounds3& rb = rightAccumRev[numTriangles - 2 - i];

    Vec3  leftHalf    = 0.5f * (lb.maxV - lb.minV);
    Vec3  rightHalf   = 0.5f * (rb.maxV - rb.minV);
    float leftVolume  = computeOBBVolume(leftHalf);
    float rightVolume = computeOBBVolume(rightHalf);
    float cost        = leftVolume * lb.area + rightVolume * rb.area;

    if(cost < bestCost)
    {
      bestCost = cost;
      bestIdx  = i;
    }
  }

  midIdx = startIdx + bestIdx + 1;

  for(int32_t i = 0; i < numTriangles; ++i)
    indices[startIdx + i] = centroidProjections[i].triIdx;
}

/* ======================================================================== */
/* OBB tree construction                                                    */
/* ======================================================================== */

struct OBBStackEntry
{
  int32_t startIdx;
  int32_t endIdx;
};

std::vector<OBBNode> buildOBBTree(const std::vector<Vec3>&     vertices,
                                  const std::vector<Triangle>& triangles,
                                  std::vector<int32_t>&        indices,
                                  int32_t                      startIdx,
                                  int32_t                      endIdx,
                                  float                        ommExtentThreshold,
                                  int32_t                      leafTriangleThreshold)
{
  std::vector<OBBNode>       leaves;
  std::vector<OBBStackEntry> stack;
  OBBSplitScratch            splitScratch;
  OBBStackEntry              first = {startIdx, endIdx};
  stack.push_back(first);

  while(!stack.empty())
  {
    OBBStackEntry cur = stack.back();
    stack.pop_back();

    if(cur.startIdx >= cur.endIdx)
      continue;

    Vec3 center, halfSizes;
    Mat3 orientation;
    computeOBB(vertices, triangles, indices, cur.startIdx, cur.endIdx, center, halfSizes, orientation);

    float maxHalf      = std::max(std::max(halfSizes.x, halfSizes.y), halfSizes.z);
    bool  splitByCount = (cur.endIdx - cur.startIdx > leafTriangleThreshold);
    bool  splitBySize  = 2.f * maxHalf > ommExtentThreshold;

    if(splitByCount && splitBySize)
    {
      int32_t midIdx;
      splitTriangles(vertices, triangles, indices, cur.startIdx, cur.endIdx, orientation.col[0], splitScratch, midIdx);
      OBBStackEntry left  = {cur.startIdx, midIdx};
      OBBStackEntry right = {midIdx, cur.endIdx};
      stack.push_back(right);
      stack.push_back(left);
    }
    else
    {
      OBBNode node;
      node.startIdx    = cur.startIdx;
      node.endIdx      = cur.endIdx;
      node.center      = center;
      node.halfSizes   = halfSizes;
      node.orientation = orientation;
      leaves.push_back(node);
    }
  }

  return leaves;
}

/* ======================================================================== */
/* Strided vertex access                                                    */
/* ======================================================================== */

inline Vec3 readPosition(const float* positions, size_t stride, size_t index)
{
  const float* p = reinterpret_cast<const float*>(reinterpret_cast<const char*>(positions) + index * stride);
  return {p[0], p[1], p[2]};
}

inline uint32_t readU32(const uint32_t* arr, size_t stride, size_t index)
{
  return *reinterpret_cast<const uint32_t*>(reinterpret_cast<const char*>(arr) + index * stride);
}

inline void readVec2(const float* arr, size_t stride, size_t index, float& x, float& y)
{
  const float* p = reinterpret_cast<const float*>(reinterpret_cast<const char*>(arr) + index * stride);
  x              = p[0];
  y              = p[1];
}

/* ======================================================================== */
/* Allocator copy helper                                                    */
/* ======================================================================== */

template <typename T>
T* copyToAllocator(const std::vector<T>& vec)
{
  if(vec.empty())
    return nullptr;
  T* ptr = ommlod::allocArray<T>(vec.size());
  if(ptr == nullptr)
    return nullptr;
  std::memcpy(ptr, vec.data(), vec.size() * sizeof(T));
  return ptr;
}

/* Hand the accumulated proxy geometry to the caller-visible result as
   library-allocated copies.  Shared by both entry points; the source-side
   tables (perSource*, sourceTriangleCount, sourceEntryCount) and the scalar
   fields differ per entry point and are filled by the caller. */
void copyGeometryToResult(ommlod_OmmResult*                  result,
                          const std::vector<float>&          positions,
                          const std::vector<uint32_t>&       normals,
                          const std::vector<float>&          texCoords,
                          const std::vector<uint32_t>&       indices,
                          const std::vector<uint32_t>&       ommIndices,
                          const std::vector<uint32_t>&       perTriMaterial,
                          const std::vector<ommlod_OmmDesc>& ommDescs)
{
  result->vertexPositions = copyToAllocator(positions);
  result->vertexNormals   = copyToAllocator(normals);
  result->vertexTexCoords = copyToAllocator(texCoords);
  result->vertexCount     = positions.size() / 3;

  result->indices       = copyToAllocator(indices);
  result->triangleCount = indices.size() / 3;

  result->ommIndices          = copyToAllocator(ommIndices);
  result->perTriangleMaterial = copyToAllocator(perTriMaterial);

  result->ommDescs = copyToAllocator(ommDescs);
  result->ommCount = ommDescs.size();
}

/* False when an allocation failed: a non-zero count with a NULL array. */
bool resultIsComplete(const ommlod_OmmResult& r)
{
  if(r.vertexCount > 0 && (!r.vertexPositions || !r.vertexNormals || !r.vertexTexCoords))
    return false;
  if(r.triangleCount > 0 && (!r.indices || !r.ommIndices || !r.perTriangleMaterial))
    return false;
  if(r.ommCount > 0 && !r.ommDescs)
    return false;
  if(r.sourceTriangleCount > 0 && (!r.perSourceTriangleGroup || !r.perSourceTriangleMaterial))
    return false;
  if(r.sourceEntryCount > 0 && !r.perSourceGeometryOffset)
    return false;
  return true;
}

/* ======================================================================== */
/* OMM proxy output context                                                 */
/* ======================================================================== */

struct OmmOutput
{
  std::vector<float>*          positions;
  std::vector<uint32_t>*       normals;
  std::vector<float>*          texCoords; /* 2 floats per vertex; (0,0) for OMM-wrap verts */
  std::vector<uint32_t>*       indices;
  std::vector<uint32_t>*       ommIndices;
  std::vector<uint32_t>*       perTriMaterial;
  std::vector<ommlod_OmmDesc>* ommDescs;
  uint32_t                     superSampleSubdivisionLevel;
};

/* Emit proxy triangles from local-space positions transformed by 'transform'
   into the output buffers.  Computes normals (octant-packed, shared
   across all three vertices of a face since they are coplanar by
   construction), distance bounds (min/max signed distance from any
   source vertex to the proxy plane - used by the bake shader to limit
   ray length), and one `ommlod_OmmDesc` per emitted triangle.

   The per-triangle material slot is set to
   `OMMLOD_OMM_MATERIAL_MICROMAP_BASE - micromapIdx` (see the sentinel
   block in `ommlod.h`); the consumer's hit shaders decode it. */
void emitOmmProxy(OmmOutput*                   out,
                  const Mat4&                  transform,
                  const OBBNode&               obb,
                  const std::vector<Vec3>&     flatVertices,
                  const std::vector<Triangle>& triangles,
                  const int32_t*               triIndices,
                  float                        microTrianglesPerArea,
                  uint32_t                     group,
                  uint32_t                     baseMaterialIndex,
                  const Vec3*                  localPos,
                  size_t                       posCount,
                  const uint32_t*              localTri,
                  size_t                       triCount)
{
  uint32_t baseIdx = (uint32_t)(out->positions->size() / 3);

  Vec3 worldPos[8];
  assert(posCount <= 8);
  for(size_t k = 0; k < posCount; ++k)
  {
    worldPos[k] = transformPoint(transform, localPos[k]);
    out->positions->push_back(worldPos[k].x);
    out->positions->push_back(worldPos[k].y);
    out->positions->push_back(worldPos[k].z);
    out->normals->push_back(0u);
    // Proxy vertex: texCoords are unused at hit time (sparse OMM data is
    // sampled instead); (0,0) keeps the per-vertex arrays aligned.
    out->texCoords->push_back(0.f);
    out->texCoords->push_back(0.f);
  }

  for(size_t ti = 0; ti < triCount; ++ti)
  {
    uint32_t ti0 = localTri[ti * 3 + 0];
    uint32_t ti1 = localTri[ti * 3 + 1];
    uint32_t ti2 = localTri[ti * 3 + 2];

    Vec3  v0 = worldPos[ti0], v1 = worldPos[ti1], v2 = worldPos[ti2];
    Vec3  normal = normalize(cross(v1 - v0, v2 - v0));
    float area   = computeTriangleAreaFromPos(v0, v1, v2);
    // A zero-area proxy (collinear leaf) has no plane. Carry the up vector so
    // the packed normal is finite; the card gets level 0, its bake rays find
    // no coverage, and the renderer cannot hit a zero-area triangle.
    if(lengthSq(normal) <= 0.f)
      normal = makeVec3(0.f, 1.f, 0.f);

    uint32_t packedN               = ommlod::compressUnitVec(normal.x, normal.y, normal.z);
    (*out->normals)[baseIdx + ti0] = packedN;
    (*out->normals)[baseIdx + ti1] = packedN;
    (*out->normals)[baseIdx + ti2] = packedN;

    float distHi = 0.f, distLo = 0.f;
    bool  haveDistances = false;
    for(int32_t si = obb.startIdx; si < obb.endIdx; ++si)
    {
      int32_t         tidx = triIndices[si];
      const Triangle& st   = triangles[tidx];
      Vec3            sv0  = flatVertices[st.i0];
      Vec3            sv1  = flatVertices[st.i1];
      Vec3            sv2  = flatVertices[st.i2];

      float d0 = distancePointToPlane(sv0, obb.center, normal);
      float d1 = distancePointToPlane(sv1, obb.center, normal);
      float d2 = distancePointToPlane(sv2, obb.center, normal);

      if(!haveDistances)
      {
        distHi        = std::max(std::max(d0, d1), d2);
        distLo        = std::min(std::min(d0, d1), d2);
        haveDistances = true;
      }
      else
      {
        if(d0 > distHi)
          distHi = d0;
        if(d1 > distHi)
          distHi = d1;
        if(d2 > distHi)
          distHi = d2;
        if(d0 < distLo)
          distLo = d0;
        if(d1 < distLo)
          distLo = d1;
        if(d2 < distLo)
          distLo = d2;
      }
    }

    uint32_t subdivLevel = fragmentSubdivisionLevelFromContinuous(area * microTrianglesPerArea, out->superSampleSubdivisionLevel);

    out->indices->push_back(baseIdx + ti0);
    out->indices->push_back(baseIdx + ti1);
    out->indices->push_back(baseIdx + ti2);

    uint32_t micromapIdx = (uint32_t)out->ommDescs->size();
    out->ommIndices->push_back(micromapIdx);
    // Sentinel encoding: micromap-bearing proxy triangles store
    // `BASE - m` so they can be distinguished from regular material IDs
    // at hit time; see the sentinel paragraph in include/ommlod.h.
    out->perTriMaterial->push_back(OMMLOD_OMM_MATERIAL_MICROMAP_BASE - micromapIdx);

    ommlod_OmmDesc desc           = {};
    desc.subdivisionLevel         = subdivLevel;
    desc.micromapSubdivisionLevel = subdivLevel + out->superSampleSubdivisionLevel;
    desc.groupIndex               = group;
    desc.baseMaterialIndex        = baseMaterialIndex;
    desc.geometryTriangleIndex    = (uint32_t)(out->indices->size() / 3 - 1);
    desc.minDistance              = distLo;
    desc.maxDistance              = distHi;
    out->ommDescs->push_back(desc);
  }
}

void emitEnclosingEquilateral(OmmOutput*                   out,
                              const Mat4&                  transform,
                              const OBBNode&               obb,
                              const std::vector<Vec3>&     flatVertices,
                              const std::vector<Triangle>& triangles,
                              const int32_t*               triIndices,
                              float                        microTrianglesPerArea,
                              uint32_t                     group,
                              uint32_t                     baseMaterialIndex,
                              Vec3                         xaxis,
                              Vec3                         yaxis,
                              float                        hsX,
                              float                        hsY)
{
  sortEquilateralAxes(xaxis, yaxis, hsX, hsY);
  float w, h;
  computeEquilateralEnclosingExtents(hsX, hsY, w, h);

  // Built around the local origin (the OBB transform carries the center), so
  // this is not buildEquilateralEnclosingTriangle with c = 0: `-w * xaxis` and
  // `0 - w * xaxis` differ in the sign of zero components, which would change
  // the emitted vertex bits.
  Vec3     pos[3] = {-w * xaxis - hsY * yaxis, w * xaxis - hsY * yaxis, h * yaxis};
  uint32_t tri[3] = {0, 1, 2};
  emitOmmProxy(out, transform, obb, flatVertices, triangles, triIndices, microTrianglesPerArea, group,
               baseMaterialIndex, pos, 3, tri, 1);
}

void emitEnclosingSquare(OmmOutput*                   out,
                         const Mat4&                  transform,
                         const OBBNode&               obb,
                         const std::vector<Vec3>&     flatVertices,
                         const std::vector<Triangle>& triangles,
                         const int32_t*               triIndices,
                         float                        microTrianglesPerArea,
                         uint32_t                     group,
                         uint32_t                     baseMaterialIndex,
                         Vec3                         xaxis,
                         Vec3                         yaxis,
                         float                        hsX,
                         float                        hsY)
{
  float    r      = std::max(hsX, hsY);
  Vec3     pos[4] = {r * (-xaxis - yaxis), r * (xaxis - yaxis), r * (xaxis + yaxis), r * (-xaxis + yaxis)};
  uint32_t tri[6] = {0, 1, 2, 0, 2, 3};
  emitOmmProxy(out, transform, obb, flatVertices, triangles, triIndices, microTrianglesPerArea, group,
               baseMaterialIndex, pos, 4, tri, 2);
}

void emitFittedEquilateral(OmmOutput*                   out,
                           const FittedPlane&           plane,
                           const std::vector<Vec3>&     flatVertices,
                           const std::vector<Triangle>& triangles,
                           const std::vector<int32_t>&  sourceTriIndices,
                           float                        microTrianglesPerArea,
                           uint32_t                     group,
                           uint32_t                     baseMaterialIndex)
{
  Vec3  xaxis = plane.tangent;
  Vec3  yaxis = plane.bitangent;
  float minX  = plane.minU;
  float maxX  = plane.maxU;
  float minY  = plane.minV;
  float maxY  = plane.maxV;

  float hsX = 0.5f * (maxX - minX);
  float hsY = 0.5f * (maxY - minY);
  Vec3  c   = plane.center + (0.5f * (minX + maxX)) * xaxis + (0.5f * (minY + maxY)) * yaxis;

  Vec3 pos[3];
  buildEquilateralEnclosingTriangle(c, xaxis, yaxis, hsX, hsY, pos);
  uint32_t tri[3] = {0, 1, 2};

  OBBNode distanceRangeNode  = {};
  distanceRangeNode.center   = c;
  distanceRangeNode.startIdx = 0;
  distanceRangeNode.endIdx   = static_cast<int32_t>(sourceTriIndices.size());

  emitOmmProxy(out, mat4Identity(), distanceRangeNode, flatVertices, triangles, sourceTriIndices.data(),
               microTrianglesPerArea, group, baseMaterialIndex, pos, 3, tri, 1);
}

/* ======================================================================== */
/* Source validation and flattening                                         */
/* ======================================================================== */

/* Input contract of ommlod_createOmmProxies (see ommlod.h), shared with
   ommlod_buildOmmCostTree.  Writes the total triangle and vertex counts. */
bool sourcesAreValid(const ommlod_MeshDesc*       meshes,
                     size_t                       meshCount,
                     const ommlod_OmmSourceEntry* sources,
                     size_t                       sourceCount,
                     bool                         partitionByMaterial,
                     size_t&                      totalTriangleCount,
                     size_t&                      totalVertexCount)
{
  if(!meshes || !sources || sourceCount == 0)
    return false;

  // Triangles are indexed with int32_t and vertices with uint32_t.
  totalTriangleCount = 0;
  totalVertexCount   = 0;
  for(size_t s = 0; s < sourceCount; ++s)
  {
    if(sources[s].meshIndex >= meshCount)
      return false;
    const ommlod_MeshDesc& mesh = meshes[sources[s].meshIndex];
    // Per-mesh pointer and stride contract; the read loops index these arrays unchecked.
    if(mesh.vertexCount > 0 && (!mesh.vertexPositions || mesh.vertexPositionsStride < 3 * sizeof(float)))
      return false;
    if(mesh.triangleCount > 0 && !mesh.indices)
      return false;
    for(size_t i = 0; i < mesh.triangleCount * 3; ++i)
    {
      if(mesh.indices[i] >= mesh.vertexCount)
        return false;
    }
    totalTriangleCount += mesh.triangleCount;
    totalVertexCount += mesh.vertexCount;
  }
  if(totalTriangleCount > size_t(INT32_MAX) || totalVertexCount > size_t(UINT32_MAX))
    return false;

  // Positions must be finite once transformed, as flattenSources computes them:
  // a NaN or infinity would break the OBB split order and the cost estimates.
  for(size_t s = 0; s < sourceCount; ++s)
  {
    const ommlod_MeshDesc& mesh  = meshes[sources[s].meshIndex];
    Mat4                   xform = {};
    if(sources[s].transform)
      std::memcpy(xform.m, sources[s].transform, sizeof(float) * 16);
    for(size_t v = 0; v < mesh.vertexCount; ++v)
    {
      Vec3 pos = readPosition(mesh.vertexPositions, mesh.vertexPositionsStride, v);
      if(sources[s].transform)
        pos = transformPoint(xform, pos);
      if(!std::isfinite(pos.x) || !std::isfinite(pos.y) || !std::isfinite(pos.z))
        return false;
    }
  }

  // Material ids up to 0x7FFFFFFE so the sign bit stays free for card
  // sentinels; without partitioning, at most 16 consecutive ids because the
  // bake stores a 4-bit offset from the smallest.
  uint32_t lo = ~0u, hi = 0u;
  for(size_t s = 0; s < sourceCount; ++s)
  {
    const ommlod_MeshDesc& mesh = meshes[sources[s].meshIndex];
    for(size_t t = 0; t < mesh.triangleCount; ++t)
    {
      const uint32_t matId = mesh.materialIds ? mesh.materialIds[t] : sources[s].materialIndex;
      if(matId == ~0u)
        continue;
      if(matId > 0x7FFFFFFEu)
        return false;
      lo = std::min(lo, matId);
      hi = std::max(hi, matId);
    }
  }
  return partitionByMaterial || lo == ~0u || hi - lo <= 15u;
}

/* Every source entry concatenated in object space, in source order: the
   triangle index space of perSourceTriangleGroup / perSourceTriangleMaterial. */
struct FlatSources
{
  std::vector<Vec3>     vertices;
  std::vector<uint32_t> normals;   /* octant-encoded, parallel to vertices (attributes only) */
  std::vector<float>    texCoords; /* 2 floats per vertex, parallel to vertices (attributes only) */
  std::vector<Triangle> triangles;
  std::vector<int32_t>  indices;         /* triangle order, permuted by the OBB split */
  std::vector<uint32_t> materials;       /* per triangle; never ~0u */
  std::vector<uint32_t> geometryOffsets; /* per source entry: first triangle */
  uint32_t              minMaterialIndex = 0;
};

/* Flatten validated sources.  `withAttributes` also carries normals and
   texCoords, which only the emitted hero vertices need. */
void flattenSources(const ommlod_MeshDesc*       meshes,
                    const ommlod_OmmSourceEntry* sources,
                    size_t                       sourceCount,
                    size_t                       totalTriangleCount,
                    size_t                       totalVertexCount,
                    bool                         withAttributes,
                    FlatSources&                 flat)
{
  flat.vertices.reserve(totalVertexCount);
  if(withAttributes)
  {
    flat.normals.reserve(totalVertexCount);
    flat.texCoords.reserve(totalVertexCount * 2);
  }
  flat.triangles.reserve(totalTriangleCount);
  flat.indices.reserve(totalTriangleCount);
  flat.materials.reserve(totalTriangleCount);
  flat.geometryOffsets.reserve(sourceCount);

  uint32_t minMaterialIndex = ~0u;

  // Default normal (UP) for sources that omit vertexNormals; sources without
  // vertexTexCoords get (0,0).
  const uint32_t kDefaultNormal = ommlod::compressUnitVec(0.f, 1.f, 0.f);

  for(size_t s = 0; s < sourceCount; ++s)
  {
    flat.geometryOffsets.push_back(static_cast<uint32_t>(flat.indices.size()));

    const ommlod_OmmSourceEntry& src  = sources[s];
    const ommlod_MeshDesc&       mesh = meshes[src.meshIndex];

    const uint32_t baseVertex = static_cast<uint32_t>(flat.vertices.size());

    Mat4 xform        = {};
    bool hasTransform = (src.transform != nullptr);
    if(hasTransform)
      std::memcpy(xform.m, src.transform, sizeof(float) * 16);

    const bool hasSrcNormals   = (mesh.vertexNormals != nullptr) && (mesh.vertexNormalsStride >= sizeof(uint32_t));
    const bool hasSrcTexCoords = (mesh.vertexTexCoords != nullptr) && (mesh.vertexTexCoordsStride >= 2 * sizeof(float));

    for(size_t v = 0; v < mesh.vertexCount; ++v)
    {
      Vec3 pos = readPosition(mesh.vertexPositions, mesh.vertexPositionsStride, v);
      if(hasTransform)
        pos = transformPoint(xform, pos);
      flat.vertices.push_back(pos);

      if(!withAttributes)
        continue;

      // Normals: decode, transform with the source's rotation (w=0 gives an
      // approximate normal transform - exact only for orthonormal transforms;
      // close enough for the foliage-style transforms ommlod is used with),
      // re-normalize and re-encode.
      uint32_t packedN = kDefaultNormal;
      if(hasSrcNormals)
      {
        uint32_t srcPacked = readU32(mesh.vertexNormals, mesh.vertexNormalsStride, v);
        float    nx, ny, nz;
        ommlod::decompressUnitVec(srcPacked, nx, ny, nz);
        if(hasTransform)
        {
          float tx     = xform.m[0] * nx + xform.m[4] * ny + xform.m[8] * nz;
          float ty     = xform.m[1] * nx + xform.m[5] * ny + xform.m[9] * nz;
          float tz     = xform.m[2] * nx + xform.m[6] * ny + xform.m[10] * nz;
          float invLen = 1.f / std::sqrt(tx * tx + ty * ty + tz * tz);
          nx           = tx * invLen;
          ny           = ty * invLen;
          nz           = tz * invLen;
        }
        packedN = ommlod::compressUnitVec(nx, ny, nz);
      }
      flat.normals.push_back(packedN);

      // Texcoords: pure pass-through (no transform).
      float tcU = 0.f, tcV = 0.f;
      if(hasSrcTexCoords)
        readVec2(mesh.vertexTexCoords, mesh.vertexTexCoordsStride, v, tcU, tcV);
      flat.texCoords.push_back(tcU);
      flat.texCoords.push_back(tcV);
    }

    for(size_t t = 0; t < mesh.triangleCount; ++t)
    {
      uint32_t matId = src.materialIndex;
      if(mesh.materialIds)
        matId = mesh.materialIds[t];

      flat.materials.push_back(matId);

      if(matId != ~0u)
        minMaterialIndex = std::min(minMaterialIndex, matId);

      const uint32_t* idx3 = mesh.indices + t * 3;
      Triangle        tri;
      tri.i0   = baseVertex + idx3[0];
      tri.i1   = baseVertex + idx3[1];
      tri.i2   = baseVertex + idx3[2];
      tri.area = computeTriangleArea(flat.vertices, tri);

      flat.triangles.push_back(tri);
      flat.indices.push_back(static_cast<int32_t>(flat.indices.size()));
    }
  }

  // No source triangle carried a real material id: default to 0.  Triangles
  // without a material take the smallest id, so neither `baseMaterialIndex`
  // nor `perSourceTriangleMaterial` (nor the flattened `perTriangleMaterial`)
  // ever holds ~0u.
  if(minMaterialIndex == ~0u)
    minMaterialIndex = 0;
  for(uint32_t& matId : flat.materials)
  {
    if(matId == ~0u)
      matId = minMaterialIndex;
  }
  flat.minMaterialIndex = minMaterialIndex;
}

/* ======================================================================== */
/* Material partitioning                                                    */
/* ======================================================================== */

struct TriangleRange
{
  int32_t  startIdx;
  int32_t  endIdx;
  uint32_t material; /* baseMaterialIndex of the range's cards */
};

/* The ranges of `indices` that get an OBB tree each: all triangles with the
   call's smallest material, or with `byMaterial` one range per material id
   after a stable sort by material. */
std::vector<TriangleRange> partitionTriangles(std::vector<int32_t>& indices, const std::vector<uint32_t>& materials, bool byMaterial, uint32_t minMaterialIndex)
{
  const int32_t              count = static_cast<int32_t>(indices.size());
  std::vector<TriangleRange> ranges;
  if(!byMaterial)
  {
    ranges.push_back({0, count, minMaterialIndex});
    return ranges;
  }

  std::stable_sort(indices.begin(), indices.end(), [&](int32_t a, int32_t b) { return materials[a] < materials[b]; });
  for(int32_t start = 0; start < count;)
  {
    const uint32_t material = materials[indices[start]];
    int32_t        end      = start + 1;
    while(end < count && materials[indices[end]] == material)
      ++end;
    ranges.push_back({start, end, material});
    start = end;
  }
  return ranges;
}

/* ======================================================================== */
/* Cost tree                                                                */
/* ======================================================================== */

/* The OBB decomposition of one non-empty range as a tree, in the order and
   with the split rule of buildOBBTree, appended to `nodes` depth-first, left
   child first.  Returns the root's index. */
int32_t buildOBBCostTree(const std::vector<Vec3>&         vertices,
                         const std::vector<Triangle>&     triangles,
                         std::vector<int32_t>&            indices,
                         const TriangleRange&             range,
                         float                            ommExtentThreshold,
                         int32_t                          leafTriangleThreshold,
                         std::vector<ommlod_OmmCostNode>& nodes)
{
  struct CostStackEntry
  {
    int32_t startIdx;
    int32_t endIdx;
    int32_t parent;
    bool    secondChild;
  };

  const int32_t               root = static_cast<int32_t>(nodes.size());
  std::vector<CostStackEntry> stack;
  OBBSplitScratch             splitScratch;
  stack.push_back({range.startIdx, range.endIdx, -1, false});

  while(!stack.empty())
  {
    CostStackEntry cur = stack.back();
    stack.pop_back();

    Vec3 center, halfSizes;
    Mat3 orientation;
    computeOBB(vertices, triangles, indices, cur.startIdx, cur.endIdx, center, halfSizes, orientation);

    const int32_t      nodeIndex = static_cast<int32_t>(nodes.size());
    ommlod_OmmCostNode node      = {};
    node.halfSizes[0]            = halfSizes.x;
    node.halfSizes[1]            = halfSizes.y;
    node.halfSizes[2]            = halfSizes.z;
    node.triangleCount           = static_cast<uint32_t>(cur.endIdx - cur.startIdx);
    node.materialIndex           = range.material;
    node.child0                  = -1;
    node.child1                  = -1;
    nodes.push_back(node);
    if(cur.parent >= 0)
      (cur.secondChild ? nodes[cur.parent].child1 : nodes[cur.parent].child0) = nodeIndex;

    float maxHalf      = std::max(std::max(halfSizes.x, halfSizes.y), halfSizes.z);
    bool  splitByCount = (cur.endIdx - cur.startIdx > leafTriangleThreshold);
    bool  splitBySize  = 2.f * maxHalf > ommExtentThreshold;

    if(splitByCount && splitBySize)
    {
      int32_t midIdx;
      splitTriangles(vertices, triangles, indices, cur.startIdx, cur.endIdx, orientation.col[0], splitScratch, midIdx);
      stack.push_back({midIdx, cur.endIdx, nodeIndex, true});
      stack.push_back({cur.startIdx, midIdx, nodeIndex, false});
    }
  }
  return root;
}

}  // anonymous namespace

/* Options contract (see ommlod.h): a non-negative error (infinity allowed),
   otherwise finite fields with non-negative cost estimates and a positive
   scale.  Byte estimates beyond half the size_t range saturate there. */
static bool ommOptionsAreValid(const ommlod_OmmOptions& opts)
{
  return opts.targetError >= 0.f && std::isfinite(opts.targetOmmSubdivisionLevel) && std::isfinite(opts.targetOmmScale)
         && opts.targetOmmScale > 0.f && std::isfinite(opts.bitsPerMicrotriInner) && opts.bitsPerMicrotriInner >= 0.f
         && std::isfinite(opts.bitsPerMicrotriOuter) && opts.bitsPerMicrotriOuter >= 0.f
         && std::isfinite(opts.bytesPerTriangleOmm) && opts.bytesPerTriangleOmm >= 0.0
         && std::isfinite(opts.bytesPerTriangleSource) && opts.bytesPerTriangleSource >= 0.0
         && opts.superSampleSubdivisionLevel <= OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL
         && (opts.forceBakeMaterialIds != nullptr || opts.forceBakeMaterialCount == 0);
}

/* A leaf splits while it holds more triangles than this: one more than the
   card triangles it would be baked into (3, or 6 for quads). */
static int32_t leafTriangleThreshold(const ommlod_OmmOptions& opts)
{
  return ((opts.flags & ommlod_OmmFlagQuad) != 0 ? 6 : 3) + 1;
}

/* ======================================================================== */
/* C API                                                                    */
/* ======================================================================== */

extern "C" {

OMMLOD_API ommlod_OmmOptions ommlod_getDefaultOmmOptions(void)
{
  ommlod_OmmOptions opts           = {};
  opts.targetError                 = 0.04f;
  opts.targetOmmSubdivisionLevel   = 7.0f;
  opts.targetOmmScale              = 10.0f;
  opts.bitsPerMicrotriInner        = 64.0f;
  opts.bitsPerMicrotriOuter        = 16.0f;
  opts.bytesPerTriangleOmm         = 64.0;
  opts.bytesPerTriangleSource      = 42.0;
  opts.flags                       = ommlod_OmmFlagTriangle | ommlod_OmmFlagEnableNodeFlattening;
  opts.superSampleSubdivisionLevel = 2;
  opts.forceBakeMaterialIds        = nullptr;
  opts.forceBakeMaterialCount      = 0;
  return opts;
}

/* ------------------------------------------------------------------------ */

/* Body of ommlod_createOmmProxies; `result` is non-NULL and zeroed.  May throw
   std::bad_alloc, which the entry point turns into -1. */
static int32_t createOmmProxiesUnchecked(ommlod_OmmResult*            result,
                                         const ommlod_MeshDesc*       meshes,
                                         size_t                       meshCount,
                                         const ommlod_OmmSourceEntry* sources,
                                         size_t                       sourceCount,
                                         const ommlod_OmmOptions*     options)
{
  ommlod_OmmOptions opts = options ? *options : ommlod_getDefaultOmmOptions();
  if(!ommOptionsAreValid(opts))
    return -1;

  const bool partitionByMaterial = (opts.flags & ommlod_OmmFlagPartitionByMaterial) != 0;
  size_t     totalTriangleCount  = 0;
  size_t     totalVertexCount    = 0;
  if(!sourcesAreValid(meshes, meshCount, sources, sourceCount, partitionByMaterial, totalTriangleCount, totalVertexCount))
    return -1;

  const bool useQuads            = (opts.flags & ommlod_OmmFlagQuad) != 0;
  const bool useFittedLeafPlanes = ((opts.flags & ommlod_OmmFlagFitLeafPlanes) != 0) && !useQuads;

  /* ---- Build flat vertex / triangle buffers --------------------------- */

  FlatSources flat;
  flattenSources(meshes, sources, sourceCount, totalTriangleCount, totalVertexCount, true, flat);

  const std::vector<Vec3>&     flatVertices         = flat.vertices;
  const std::vector<uint32_t>& flatNormals          = flat.normals;
  const std::vector<float>&    flatTexCoords        = flat.texCoords;
  const std::vector<Triangle>& triangles            = flat.triangles;
  std::vector<int32_t>&        indices              = flat.indices;
  const std::vector<uint32_t>& perSourceTriMaterial = flat.materials;

  /* ---- Build OBB trees ------------------------------------------------ */

  const float targetOmmSize         = opts.targetError * opts.targetOmmScale;
  const float targetOmmArea         = targetOmmSize * targetOmmSize / 2.f;
  const float microTrianglesPerArea = std::exp2(2.f * opts.targetOmmSubdivisionLevel) / targetOmmArea;

  std::vector<OBBNode>  cutNodes;
  std::vector<uint32_t> leafMaterial; /* baseMaterialIndex of each leaf's cards */
  for(const TriangleRange& range : partitionTriangles(indices, perSourceTriMaterial, partitionByMaterial, flat.minMaterialIndex))
  {
    std::vector<OBBNode> leaves = buildOBBTree(flatVertices, triangles, indices, range.startIdx, range.endIdx,
                                               targetOmmSize, leafTriangleThreshold(opts));
    cutNodes.insert(cutNodes.end(), leaves.begin(), leaves.end());
    leafMaterial.insert(leafMaterial.end(), leaves.size(), range.material);
  }

  /* ---- Per-source-triangle OMM group ---------------------------------- */

  std::vector<uint32_t> perSourceTriGroup(triangles.size(), ~0u);

  /* ---- Bake vs. flatten decision per leaf ----------------------------- */

  std::vector<uint32_t> forceBakeIds(opts.forceBakeMaterialIds, opts.forceBakeMaterialIds + opts.forceBakeMaterialCount);
  std::sort(forceBakeIds.begin(), forceBakeIds.end());
  auto holdsForceBakedMaterial = [&](const OBBNode& obb) {
    for(int32_t i = obb.startIdx; i < obb.endIdx; ++i)
    {
      if(std::binary_search(forceBakeIds.begin(), forceBakeIds.end(), perSourceTriMaterial[indices[i]]))
        return true;
    }
    return false;
  };

  std::vector<bool> nodeShouldBake(cutNodes.size());
  for(size_t i = 0; i < cutNodes.size(); ++i)
  {
    const OBBNode& obb = cutNodes[i];
    if(!forceBakeIds.empty() && holdsForceBakedMaterial(obb))
    {
      nodeShouldBake[i] = true;
    }
    else if((opts.flags & ommlod_OmmFlagForceNodeFlattening) != 0u)
    {
      nodeShouldBake[i] = false;
    }
    else if((opts.flags & ommlod_OmmFlagEnableNodeFlattening) == 0u)
    {
      nodeShouldBake[i] = true;
    }
    else
    {
      int32_t numTri      = obb.endIdx - obb.startIdx;
      size_t  ommBytes    = estimateOmmBytesForLeaf(obb.halfSizes, microTrianglesPerArea, opts);
      size_t  sourceBytes = estimateSourceTrianglesBytes(numTri, opts);
      nodeShouldBake[i]   = (ommBytes < sourceBytes);
    }
  }

  /* ---- Output accumulation vectors ------------------------------------ */

  std::vector<float>          outPositions;
  std::vector<uint32_t>       outNormals;
  std::vector<float>          outTexCoords; /* 2 floats per vertex, parallel to outPositions */
  std::vector<uint32_t>       outIndices;
  std::vector<uint32_t>       outOmmIndices;
  std::vector<uint32_t>       outPerTriMaterial;
  std::vector<ommlod_OmmDesc> outOmmDescs;

  size_t nonOmmVertexCount = 0;

  /* ---- Phase 1: flatten non-baked leaves ------------------------------ */
  {
    std::vector<int32_t> smallNodeTriIndices;
    for(size_t i = 0; i < cutNodes.size(); ++i)
    {
      if(!nodeShouldBake[i])
      {
        const OBBNode& obb = cutNodes[i];
        for(int32_t j = obb.startIdx; j < obb.endIdx; ++j)
          smallNodeTriIndices.push_back(indices[j]);
      }
    }

    if(!smallNodeTriIndices.empty())
    {
      const uint32_t numFlatVerts = static_cast<uint32_t>(flatVertices.size());
      const uint32_t baseIdx      = static_cast<uint32_t>(outPositions.size() / 3);

      std::vector<uint8_t> usedVertex(numFlatVerts, 0);
      for(int32_t triIdx : smallNodeTriIndices)
      {
        const Triangle& tri = triangles[triIdx];
        usedVertex[tri.i0]  = 1;
        usedVertex[tri.i1]  = 1;
        usedVertex[tri.i2]  = 1;
      }

      std::vector<uint32_t> newIndex(numFlatVerts + 1u, 0u);
      for(uint32_t i = 0; i < numFlatVerts; ++i)
        newIndex[i + 1] = newIndex[i] + usedVertex[i];

      // Hero vertices keep the shading attributes of their source mesh
      // (flattened and transformed above); without them the flattened
      // triangles would render with texCoord (0,0) and a default UP normal.
      for(uint32_t i = 0; i < numFlatVerts; ++i)
      {
        if(usedVertex[i])
        {
          const Vec3& v = flatVertices[i];
          outPositions.push_back(v.x);
          outPositions.push_back(v.y);
          outPositions.push_back(v.z);
          outNormals.push_back(flatNormals[i]);
          outTexCoords.push_back(flatTexCoords[i * 2 + 0]);
          outTexCoords.push_back(flatTexCoords[i * 2 + 1]);
        }
      }

      for(int32_t triIdx : smallNodeTriIndices)
      {
        const Triangle& tri = triangles[triIdx];
        outIndices.push_back(baseIdx + newIndex[tri.i0]);
        outIndices.push_back(baseIdx + newIndex[tri.i1]);
        outIndices.push_back(baseIdx + newIndex[tri.i2]);
        outPerTriMaterial.push_back(perSourceTriMaterial[triIdx]);
        outOmmIndices.push_back(OMMLOD_OMM_INDEX_FULLY_OPAQUE);
      }

      nonOmmVertexCount = outPositions.size() / 3;
    }
  }

  /* ---- Phase 2: bake OBB leaves --------------------------------------- */

  OmmOutput out;
  out.positions                   = &outPositions;
  out.normals                     = &outNormals;
  out.texCoords                   = &outTexCoords;
  out.indices                     = &outIndices;
  out.ommIndices                  = &outOmmIndices;
  out.perTriMaterial              = &outPerTriMaterial;
  out.ommDescs                    = &outOmmDescs;
  out.superSampleSubdivisionLevel = opts.superSampleSubdivisionLevel;

  Vec3 lx = makeVec3(1, 0, 0), ly = makeVec3(0, 1, 0), lz = makeVec3(0, 0, 1);

  // Scratch for the fitted-planes path, reused across leaves.
  std::vector<uint32_t> fittedAssignment;
  std::vector<int32_t>  fittedTriIndices;

  uint32_t group = 0;
  for(size_t ni = 0; ni < cutNodes.size(); ++ni)
  {
    if(!nodeShouldBake[ni])
      continue;

    const OBBNode& obb               = cutNodes[ni];
    const uint32_t baseMaterialIndex = leafMaterial[ni];

    if(useFittedLeafPlanes)
    {
      FittedPlane fittedPlanes[3];

      fitLeafPlanes(flatVertices, triangles, indices, obb, fittedPlanes, fittedAssignment);

      fittedTriIndices.clear();
      fittedTriIndices.reserve(obb.endIdx - obb.startIdx);
      for(int32_t i = obb.startIdx; i < obb.endIdx; ++i)
      {
        perSourceTriGroup[indices[i]] = group;
        fittedTriIndices.push_back(indices[i]);
      }

      for(uint32_t pi = 0; pi < 3; ++pi)
      {
        emitFittedEquilateral(&out, fittedPlanes[pi], flatVertices, triangles, fittedTriIndices, microTrianglesPerArea,
                              group, baseMaterialIndex);
      }

      ++group;
      continue;
    }

    for(int32_t i = obb.startIdx; i < obb.endIdx; ++i)
      perSourceTriGroup[indices[i]] = group;

    const Mat4 transform = mat4FromMat3AndTranslation(obb.orientation, obb.center);

    if(useQuads)
    {
      emitEnclosingSquare(&out, transform, obb, flatVertices, triangles, indices.data(), microTrianglesPerArea, group,
                          baseMaterialIndex, lx, ly, obb.halfSizes.x, obb.halfSizes.y);
      emitEnclosingSquare(&out, transform, obb, flatVertices, triangles, indices.data(), microTrianglesPerArea, group,
                          baseMaterialIndex, lx, lz, obb.halfSizes.x, obb.halfSizes.z);
      emitEnclosingSquare(&out, transform, obb, flatVertices, triangles, indices.data(), microTrianglesPerArea, group,
                          baseMaterialIndex, ly, lz, obb.halfSizes.y, obb.halfSizes.z);
    }
    else
    {
      emitEnclosingEquilateral(&out, transform, obb, flatVertices, triangles, indices.data(), microTrianglesPerArea,
                               group, baseMaterialIndex, lx, ly, obb.halfSizes.x, obb.halfSizes.y);
      emitEnclosingEquilateral(&out, transform, obb, flatVertices, triangles, indices.data(), microTrianglesPerArea,
                               group, baseMaterialIndex, lx, lz, obb.halfSizes.x, obb.halfSizes.z);
      emitEnclosingEquilateral(&out, transform, obb, flatVertices, triangles, indices.data(), microTrianglesPerArea,
                               group, baseMaterialIndex, ly, lz, obb.halfSizes.y, obb.halfSizes.z);
    }

    ++group;
  }

  /* ---- Copy results to library-allocated memory ----------------------- */

  // Every output vertex must have exactly one (u,v) pair next to its position.
  assert(outTexCoords.size() == (outPositions.size() / 3) * 2);

  copyGeometryToResult(result, outPositions, outNormals, outTexCoords, outIndices, outOmmIndices, outPerTriMaterial, outOmmDescs);

  result->perSourceTriangleGroup    = copyToAllocator(perSourceTriGroup);
  result->perSourceTriangleMaterial = copyToAllocator(perSourceTriMaterial);
  result->sourceTriangleCount       = triangles.size();

  result->perSourceGeometryOffset = copyToAllocator(flat.geometryOffsets);
  result->sourceEntryCount        = sourceCount;

  result->nonOmmVertexCount = nonOmmVertexCount;
  result->ommError          = opts.targetError;

  return resultIsComplete(*result) ? 0 : -1;
}

OMMLOD_API int32_t ommlod_createOmmProxies(ommlod_OmmResult*            result,
                                           const ommlod_MeshDesc*       meshes,
                                           size_t                       meshCount,
                                           const ommlod_OmmSourceEntry* sources,
                                           size_t                       sourceCount,
                                           const ommlod_OmmOptions*     options)
{
  if(!result)
    return -1;
  std::memset(result, 0, sizeof(*result));

  int32_t status = -1;
  try
  {
    status = createOmmProxiesUnchecked(result, meshes, meshCount, sources, sourceCount, options);
  }
  catch(...)
  {
    status = -1;
  }
  if(status != 0)
    ommlod_destroyOmmResult(result);
  return status;
}

/* ------------------------------------------------------------------------ */

/* Body of ommlod_createOmmFromAABB; arguments are validated and `result` is
   zeroed.  May throw std::bad_alloc, which the entry point turns into -1. */
static int32_t createOmmFromAABBUnchecked(ommlod_OmmResult*        result,
                                          const float*             aabbMin,
                                          const float*             aabbMax,
                                          uint32_t                 baseMaterialIndex,
                                          const ommlod_OmmOptions* options)
{
  ommlod_OmmOptions opts = options ? *options : ommlod_getDefaultOmmOptions();
  if(!ommOptionsAreValid(opts))
    return -1;

  Vec3 minCorner = {aabbMin[0], aabbMin[1], aabbMin[2]};
  Vec3 maxCorner = {aabbMax[0], aabbMax[1], aabbMax[2]};
  Vec3 center    = 0.5f * (minCorner + maxCorner);
  Vec3 halfSizes = 0.5f * (maxCorner - minCorner);

  const float targetOmmSize         = 2.f * std::max(std::max(halfSizes.x, halfSizes.y), halfSizes.z);
  const float targetOmmArea         = targetOmmSize * targetOmmSize / 2.f;
  const float microTrianglesPerArea = std::exp2(2.f * opts.targetOmmSubdivisionLevel) / targetOmmArea;

  struct OmmProxy
  {
    Vec3  v0, v1, v2;
    Vec3  normal;
    float area;
    float distHi, distLo;
  };

  // Build 3 enclosing equilateral proxy triangles, one per pair of axes
  OmmProxy omms[3];
  int32_t  ommCount = 0;

  struct EquilateralParams
  {
    Vec3  xaxis, yaxis;
    float hsX, hsY;
    Vec3  offset;
  };
  // The XY card sits halfway between the AABB center and its +Z face; the
  // other two cards pass through the center.
  const float kXYCardOffsetFraction = 0.5f;

  EquilateralParams params[3] = {
      {makeVec3(1, 0, 0), makeVec3(0, 1, 0), halfSizes.x, halfSizes.y, kXYCardOffsetFraction * halfSizes.z * makeVec3(0, 0, 1)},
      {makeVec3(1, 0, 0), makeVec3(0, 0, 1), halfSizes.x, halfSizes.z, makeVec3(0, 0, 0)},
      {makeVec3(0, 1, 0), makeVec3(0, 0, 1), halfSizes.y, halfSizes.z, makeVec3(0, 0, 0)},
  };

  for(int32_t pi = 0; pi < 3; ++pi)
  {
    Vec3 p[3];
    buildEquilateralEnclosingTriangle(params[pi].offset, params[pi].xaxis, params[pi].yaxis, params[pi].hsX, params[pi].hsY, p);

    Vec3 wv0 = p[0] + center;
    Vec3 wv1 = p[1] + center;
    Vec3 wv2 = p[2] + center;

    OmmProxy& omm = omms[ommCount++];
    omm.v0        = wv0;
    omm.v1        = wv1;
    omm.v2        = wv2;
    omm.normal    = normalize(cross(wv1 - wv0, wv2 - wv0));
    omm.area      = computeTriangleAreaFromPos(wv0, wv1, wv2);
    // Degenerate AABB (two zero extents): same up-vector fallback as
    // emitOmmProxy so the packed normal stays finite.
    if(lengthSq(omm.normal) <= 0.f)
      omm.normal = makeVec3(0.f, 1.f, 0.f);

    omm.distHi = 0.f;
    omm.distLo = 0.f;
    for(int32_t ai = 0; ai < 3; ++ai)
    {
      float dist0 = (vec3At(maxCorner, ai) - vec3At(omm.v0, ai)) * vec3At(omm.normal, ai);
      float dist1 = (vec3At(minCorner, ai) - vec3At(omm.v0, ai)) * vec3At(omm.normal, ai);
      if(dist0 > dist1)
      {
        omm.distHi += dist0;
        omm.distLo += dist1;
      }
      else
      {
        omm.distHi += dist1;
        omm.distLo += dist0;
      }
    }
  }

  /* ---- Build output --------------------------------------------------- */

  const size_t vertexCount   = (size_t)ommCount * 3;
  const size_t triangleCount = (size_t)ommCount;

  std::vector<float>          outPositions;
  std::vector<uint32_t>       outNormals;
  std::vector<uint32_t>       outIndices;
  std::vector<uint32_t>       outOmmIndices;
  std::vector<uint32_t>       outPerTriMaterial;
  std::vector<ommlod_OmmDesc> outOmmDescs;

  outPositions.reserve(vertexCount * 3);
  outNormals.reserve(vertexCount);
  outIndices.reserve(triangleCount * 3);
  outOmmIndices.reserve(triangleCount);
  outPerTriMaterial.reserve(triangleCount);
  outOmmDescs.reserve(triangleCount);

  for(int32_t i = 0; i < ommCount; ++i)
  {
    const OmmProxy& omm = omms[i];

    uint32_t subdivLevel =
        fragmentSubdivisionLevelFromContinuous(omm.area * microTrianglesPerArea, opts.superSampleSubdivisionLevel);

    uint32_t packedN = ommlod::compressUnitVec(omm.normal.x, omm.normal.y, omm.normal.z);

    uint32_t baseIdx = static_cast<uint32_t>(outPositions.size() / 3);

    outIndices.push_back(baseIdx + 0);
    outIndices.push_back(baseIdx + 1);
    outIndices.push_back(baseIdx + 2);

    uint32_t micromapIdx = static_cast<uint32_t>(outOmmDescs.size());
    outOmmIndices.push_back(micromapIdx);
    // Same sentinel encoding as emitOmmProxy in the OBB-tree path.
    outPerTriMaterial.push_back(OMMLOD_OMM_MATERIAL_MICROMAP_BASE - micromapIdx);

    ommlod_OmmDesc desc           = {};
    desc.subdivisionLevel         = subdivLevel;
    desc.micromapSubdivisionLevel = subdivLevel + opts.superSampleSubdivisionLevel;
    desc.groupIndex               = 0u;
    desc.baseMaterialIndex        = baseMaterialIndex;
    desc.geometryTriangleIndex    = static_cast<uint32_t>(outIndices.size() / 3 - 1);
    desc.minDistance              = omm.distLo;
    desc.maxDistance              = omm.distHi;
    outOmmDescs.push_back(desc);

    outPositions.push_back(omm.v0.x);
    outPositions.push_back(omm.v0.y);
    outPositions.push_back(omm.v0.z);
    outPositions.push_back(omm.v1.x);
    outPositions.push_back(omm.v1.y);
    outPositions.push_back(omm.v1.z);
    outPositions.push_back(omm.v2.x);
    outPositions.push_back(omm.v2.y);
    outPositions.push_back(omm.v2.z);

    outNormals.push_back(packedN);
    outNormals.push_back(packedN);
    outNormals.push_back(packedN);
  }

  /* ---- Copy results to library-allocated memory ----------------------- */

  // AABB path emits only OMM-wrapping triangles (no flatten / hero); their
  // per-vertex texCoords are unused at hit time but we still emit a parallel
  // (0,0)-filled array so the result schema matches the proxies path.
  std::vector<float> outTexCoords(vertexCount * 2, 0.f);

  copyGeometryToResult(result, outPositions, outNormals, outTexCoords, outIndices, outOmmIndices, outPerTriMaterial, outOmmDescs);

  result->perSourceTriangleGroup    = nullptr;
  result->perSourceTriangleMaterial = nullptr;
  result->sourceTriangleCount       = 0;

  result->perSourceGeometryOffset = nullptr;
  result->sourceEntryCount        = 0;

  result->nonOmmVertexCount = 0;
  result->ommError          = targetOmmSize / opts.targetOmmScale;

  return resultIsComplete(*result) ? 0 : -1;
}

OMMLOD_API int32_t ommlod_createOmmFromAABB(ommlod_OmmResult*        result,
                                            const float*             aabbMin,
                                            const float*             aabbMax,
                                            uint32_t                 baseMaterialIndex,
                                            const ommlod_OmmOptions* options)
{
  if(!result)
    return -1;
  std::memset(result, 0, sizeof(*result));
  if(!aabbMin || !aabbMax)
    return -1;

  int32_t status = -1;
  try
  {
    status = createOmmFromAABBUnchecked(result, aabbMin, aabbMax, baseMaterialIndex, options);
  }
  catch(...)
  {
    status = -1;
  }
  if(status != 0)
    ommlod_destroyOmmResult(result);
  return status;
}

/* ------------------------------------------------------------------------ */

OMMLOD_API void ommlod_destroyOmmResult(ommlod_OmmResult* result)
{
  if(!result)
    return;

  ommlod::freeArray(result->vertexPositions);
  ommlod::freeArray(result->vertexNormals);
  ommlod::freeArray(result->vertexTexCoords);
  ommlod::freeArray(result->indices);
  ommlod::freeArray(result->ommIndices);
  ommlod::freeArray(result->perTriangleMaterial);
  ommlod::freeArray(result->ommDescs);
  ommlod::freeArray(result->perSourceTriangleGroup);
  ommlod::freeArray(result->perSourceTriangleMaterial);
  ommlod::freeArray(result->perSourceGeometryOffset);

  std::memset(result, 0, sizeof(*result));
}

/* ------------------------------------------------------------------------ */

/* Body of ommlod_buildOmmCostTree.  May throw std::bad_alloc. */
static int32_t buildOmmCostTreeUnchecked(const ommlod_MeshDesc*           meshes,
                                         size_t                           meshCount,
                                         const ommlod_OmmSourceEntry*     sources,
                                         size_t                           sourceCount,
                                         const ommlod_OmmOptions*         options,
                                         float                            minExtentThreshold,
                                         std::vector<ommlod_OmmCostNode>& nodes,
                                         std::vector<int32_t>&            roots)
{
  const ommlod_OmmOptions opts = options ? *options : ommlod_getDefaultOmmOptions();
  if(!ommOptionsAreValid(opts))
    return -1;

  const bool partitionByMaterial = (opts.flags & ommlod_OmmFlagPartitionByMaterial) != 0;
  size_t     totalTriangleCount  = 0;
  size_t     totalVertexCount    = 0;
  if(!sourcesAreValid(meshes, meshCount, sources, sourceCount, partitionByMaterial, totalTriangleCount, totalVertexCount))
    return -1;

  FlatSources flat;
  flattenSources(meshes, sources, sourceCount, totalTriangleCount, totalVertexCount, false, flat);

  for(const TriangleRange& range : partitionTriangles(flat.indices, flat.materials, partitionByMaterial, flat.minMaterialIndex))
  {
    if(range.startIdx < range.endIdx)
      roots.push_back(buildOBBCostTree(flat.vertices, flat.triangles, flat.indices, range, minExtentThreshold,
                                       leafTriangleThreshold(opts), nodes));
  }
  return 0;
}

OMMLOD_API int32_t ommlod_buildOmmCostTree(const ommlod_MeshDesc*       meshes,
                                           size_t                       meshCount,
                                           const ommlod_OmmSourceEntry* sources,
                                           size_t                       sourceCount,
                                           const ommlod_OmmOptions*     options,
                                           float                        minExtentThreshold,
                                           ommlod_OmmCostNode*          outNodes,
                                           size_t                       maxNodes,
                                           int32_t*                     outRoots,
                                           size_t                       maxRoots,
                                           size_t*                      outNodeCount,
                                           size_t*                      outRootCount)
{
  if(!outNodeCount || !outRootCount)
    return -1;
  *outNodeCount = 0;
  *outRootCount = 0;

  std::vector<ommlod_OmmCostNode> nodes;
  std::vector<int32_t>            roots;
  try
  {
    if(buildOmmCostTreeUnchecked(meshes, meshCount, sources, sourceCount, options, minExtentThreshold, nodes, roots) != 0)
      return -1;
  }
  catch(...)
  {
    return -1;
  }

  *outNodeCount = nodes.size();
  *outRootCount = roots.size();
  if(nodes.empty())
    return 0;
  if(!outNodes || !outRoots || maxNodes < nodes.size() || maxRoots < roots.size())
    return 1;
  std::memcpy(outNodes, nodes.data(), nodes.size() * sizeof(ommlod_OmmCostNode));
  std::memcpy(outRoots, roots.data(), roots.size() * sizeof(int32_t));
  return 0;
}

OMMLOD_API float ommlod_ommMicroTrianglesPerArea(const ommlod_OmmOptions* options, float ommExtentThreshold)
{
  const ommlod_OmmOptions opts = options ? *options : ommlod_getDefaultOmmOptions();
  if(!ommOptionsAreValid(opts))
    return 0.f;
  // Same expression as ommlod_createOmmProxies.
  const float targetOmmSize = ommExtentThreshold > 0.f ? ommExtentThreshold : opts.targetError * opts.targetOmmScale;
  const float targetOmmArea = targetOmmSize * targetOmmSize / 2.f;
  if(!(targetOmmArea > 0.f))
    return 0.f;
  return std::exp2(2.f * opts.targetOmmSubdivisionLevel) / targetOmmArea;
}

OMMLOD_API size_t ommlod_estimateOmmLeafBytes(const float halfSizes[3], float microTrianglesPerArea, const ommlod_OmmOptions* options)
{
  const ommlod_OmmOptions opts = options ? *options : ommlod_getDefaultOmmOptions();
  if(!halfSizes || !ommOptionsAreValid(opts))
    return 0;
  return estimateOmmBytesForLeaf(makeVec3(halfSizes[0], halfSizes[1], halfSizes[2]), microTrianglesPerArea, opts);
}

OMMLOD_API uint32_t ommlod_ommLeafSubdivisionLevels(const float              halfSizes[3],
                                                    float                    microTrianglesPerArea,
                                                    const ommlod_OmmOptions* options,
                                                    uint32_t                 outLevels[6])
{
  const ommlod_OmmOptions opts = options ? *options : ommlod_getDefaultOmmOptions();
  if(!halfSizes || !outLevels || !ommOptionsAreValid(opts))
    return 0;

  // Card planes in emission order: XY, XZ, YZ of the leaf's OBB.
  const bool  useQuads     = (opts.flags & ommlod_OmmFlagQuad) != 0;
  const float planes[3][2] = {{halfSizes[0], halfSizes[1]}, {halfSizes[0], halfSizes[2]}, {halfSizes[1], halfSizes[2]}};
  const uint32_t S         = opts.superSampleSubdivisionLevel;
  uint32_t       count     = 0;
  for(const float* plane : planes)
  {
    if(useQuads)
    {
      // Each of the square's two triangles covers half of its (2r)^2 area.
      const float    r     = std::max(plane[0], plane[1]);
      const uint32_t level = fragmentSubdivisionLevelFromContinuous(2.f * r * r * microTrianglesPerArea, S);
      outLevels[count++]   = level;
      outLevels[count++]   = level;
    }
    else
    {
      outLevels[count++] =
          fragmentSubdivisionLevelFromContinuous(computeEquilateralEnclosingArea(plane[0], plane[1]) * microTrianglesPerArea, S);
    }
  }
  return count;
}

} /* extern "C" */
