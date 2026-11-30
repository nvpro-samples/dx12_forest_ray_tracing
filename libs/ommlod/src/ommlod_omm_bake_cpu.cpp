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
 * CPU OMM bake (declared in ommlod_cpu_bake.h): a host port of
 * shaders/ommlod_omm_bake.slang.  The kernel's two passes collapse into one
 * walk over each OMM's 32-fragment blocks, which are the kernel's waves:
 * coverage and opacity bits (pass 0), then the block allocation and the
 * sparse records (pass 1).  Each step below names the kernel code it
 * mirrors; keep them in sync.
 *
 * The back target of the GPU bake traces the same segment as the front one
 * in the opposite direction, so its nearest hit is the front ray's farthest
 * hit; one enumeration serves both sides.
 */

#include "ommlod_cpu_bake.h"
#include "ommlod_internal.h"
#include "ommlod_math.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <new>
#include <utility>
#include <vector>

/* Source triangles flattened as ommlod_createOmmProxies flattens them. */
struct ommlod_CpuSourceGeometry
{
  std::vector<float> positions;    /* 3 per vertex, object space                       */
  std::vector<float> normals;      /* 3 per vertex, inverse-transpose transformed, not */
                                   /* normalized (the kernel normalizes after the      */
                                   /* interpolation)                                   */
  std::vector<float>    texCoords; /* 2 per vertex                                     */
  std::vector<uint32_t> indices;   /* 3 per triangle                                   */
};

namespace {

using ommlod::math::cross;
using ommlod::math::dot;
using ommlod::math::length;
using ommlod::math::makeVec3;
using ommlod::math::normalize;
using ommlod::math::vec3;

/* ======================================================================== */
/* Kernel constants and helpers (ommlod_omm_bake.slang)                     */
/* ======================================================================== */

constexpr uint32_t kDefaultAoSamples               = 32;
constexpr float    kAoOriginOffsetScale            = 0.000001f;
constexpr uint32_t kSparseStoreOpacityDivisor      = 4;
constexpr float    kMinImposterAttenuationFraction = 0.1f;
constexpr float    kCoverageSoftmaxBeta            = 24.0f;
constexpr int32_t  kMaxCoverageTargets             = 8;

// Bake-space values of the kernel: modelRadius (ommlod_computeBakeInstances)
// and the floor of the ray epsilon.
constexpr float kBakeModelRadius    = 2.f;
constexpr float kBakeRayEpsilonMin  = 1e-3f;
constexpr float kRayEpsilonFraction = 0.05f;

inline uint32_t popcount32(uint32_t x)
{
  x = x - ((x >> 1) & 0x55555555u);
  x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
  x = (x + (x >> 4)) & 0x0f0f0f0fu;
  return (x * 0x01010101u) >> 24;
}

inline uint32_t wangHash(uint32_t seed)
{
  seed = (seed ^ 61u) ^ (seed >> 16);
  seed *= 9u;
  seed = seed ^ (seed >> 4);
  seed *= 0x27d4eb2du;
  seed = seed ^ (seed >> 15);
  return seed;
}

inline uint32_t pcg(uint32_t& state)
{
  uint32_t prev = state * 747796405u + 2891336453u;
  uint32_t word = ((prev >> ((prev >> 28u) + 4u)) ^ prev) * 277803737u;
  state         = prev;
  return (word >> 22u) ^ word;
}

inline float stochastic1D(uint32_t index, uint32_t base)
{
  uint32_t seed = wangHash(index + wangHash(base));
  return float(pcg(seed)) * (1.0f / float(0xffffffffu));
}

inline vec3 sampleHemisphere(float ux, float uy)
{
  const float phi      = 2.0f * 3.14159265358979323846f * ux;
  const float cosTheta = 1.0f - uy;
  const float sinTheta = std::sqrt(std::max(0.0f, 1.0f - cosTheta * cosTheta));
  return makeVec3(sinTheta * std::cos(phi), sinTheta * std::sin(phi), cosTheta);
}

inline void computeBasis(vec3 normal, vec3& tangent, vec3& bitangent)
{
  bitangent = normalize(cross(normal, tangent));
  tangent   = normalize(cross(bitangent, normal));
}

/* compressUnitVecBits; a zero or non-finite vector maps to the sentinel. */
inline uint32_t compressUnitVecBits(vec3 nv, int32_t bitsPerComponent)
{
  const int32_t  b        = bitsPerComponent;
  const uint32_t sentinel = (~0u) >> (32u - 2u * uint32_t(b));
  const float    sum      = std::abs(nv.x) + std::abs(nv.y) + std::abs(nv.z);
  if(!(sum > 0.f) || !std::isfinite(sum))
    return sentinel;

  const uint32_t mask = (b == 32) ? ~0u : ((1u << b) - 1u);
  const int32_t  maxQ = int32_t(mask >> 1);
  const float    d2   = float(maxQ) / sum;
  int32_t        x    = int32_t(std::round(nv.x * d2));
  int32_t        y    = int32_t(std::round(nv.y * d2));
  if(nv.z < 0.0f)
  {
    int32_t maskx = x >> 31;
    int32_t masky = y >> 31;
    int32_t tmp   = maxQ + maskx + masky;
    int32_t tmpx  = x;
    x             = (tmp - (y ^ masky)) ^ maskx;
    y             = (tmp - (tmpx ^ maskx)) ^ masky;
  }
  const uint32_t packed = ((uint32_t(y + maxQ) & mask) << b) | (uint32_t(x + maxQ) & mask);
  return packed == sentinel ? sentinel - 1u : packed;
}

/* The kernel's saturate; NaN maps to 0, which keeps the integer conversions
   below defined. */
inline float saturate(float x)
{
  return x >= 0.f ? std::min(x, 1.f) : 0.f;
}

/* encodeOmmSparseData. */
inline ommlod_GpuOmmSparseData encodeOmmSparseData(float u, float v, vec3 normal, float relativeAo, uint32_t materialOffset)
{
  u                 = saturate(u);
  v                 = saturate(v);
  const uint32_t n  = compressUnitVecBits(normal, OMMLOD_SPARSE_NORMAL_BITS);
  const uint32_t uv = uint32_t(u * OMMLOD_SPARSE_UV_MASK) | (uint32_t(v * OMMLOD_SPARSE_UV_MASK) << OMMLOD_SPARSE_UV_V_SHIFT);
  const uint32_t ao = uint32_t(saturate(relativeAo / OMMLOD_SPARSE_AO_SCALE) * OMMLOD_SPARSE_AO_MASK);

  ommlod_GpuOmmSparseData data;
  data.nrmMtrl = n | (materialOffset << OMMLOD_SPARSE_MATERIAL_SHIFT);
  data.uvAo    = uv | (ao << OMMLOD_SPARSE_AO_SHIFT);
  return data;
}

/* ======================================================================== */
/* Micro-triangle indexing (ommlod_omm_utils.slang)                         */
/* ======================================================================== */

inline uint32_t prefixEor(uint32_t x)
{
  x ^= x >> 1;
  x ^= x >> 2;
  x ^= x >> 4;
  x ^= x >> 8;
  return x;
}

inline uint32_t extractEvenBits(uint32_t x)
{
  x &= 0x55555555u;
  x = (x | (x >> 1)) & 0x33333333u;
  x = (x | (x >> 2)) & 0x0f0f0f0fu;
  x = (x | (x >> 4)) & 0x00ff00ffu;
  x = (x | (x >> 8)) & 0x0000ffffu;
  return x;
}

inline void index2dbary(uint32_t index, uint32_t& u, uint32_t& v, uint32_t& w)
{
  uint32_t b0 = extractEvenBits(index);
  uint32_t b1 = extractEvenBits(index >> 1);
  uint32_t fx = prefixEor(b0);
  uint32_t fy = prefixEor(b0 & ~b1);
  uint32_t t  = fy ^ b1;
  u           = (fx & ~t) | (b0 & ~t) | (~b0 & ~fx & t);
  v           = fy ^ b0;
  w           = (~fx & ~t) | (b0 & ~t) | (~b0 & fx & t);
}

/* micro2bary: the three barycentric (b1, b2) corners of micro-triangle `index`. */
inline void micro2bary(uint32_t index, uint32_t subdivisionLevel, float bary[3][2])
{
  if(subdivisionLevel == 0)
  {
    bary[0][0] = 0.f, bary[0][1] = 0.f;
    bary[1][0] = 1.f, bary[1][1] = 0.f;
    bary[2][0] = 0.f, bary[2][1] = 1.f;
    return;
  }

  uint32_t iu, iv, iw;
  index2dbary(index, iu, iv, iw);
  const uint32_t levelMask = (1u << subdivisionLevel) - 1u;
  iu &= levelMask;
  iv &= levelMask;
  iw &= levelMask;

  const uint32_t yFlipped = (iu & 1u) ^ (iv & 1u) ^ (iw & 1u) ^ 1u;
  const uint64_t literal  = (0x8888888888888888ull ^ 0xf000f000f000f000ull ^ 0xffff000000000000ull);
  uint32_t       xFlipped = uint32_t(literal >> (index & 63u)) & 1u;
  xFlipped ^= uint32_t(literal >> ((index >> 6) & 63u)) & 1u;

  const float levelScale = std::ldexp(1.0f, -int32_t(subdivisionLevel));
  const float u          = float(iu) * levelScale;
  const float v          = float(iv) * levelScale;
  bary[0][0]             = u + float(xFlipped) * levelScale;
  bary[0][1]             = v + float(yFlipped) * levelScale;
  bary[1][0]             = u + float(1u - xFlipped) * levelScale;
  bary[1][1]             = v + float(yFlipped) * levelScale;
  bary[2][0]             = u + float(yFlipped) * levelScale;
  bary[2][1]             = v + float(1u - yFlipped) * levelScale;
}

/* ======================================================================== */
/* Bake state                                                               */
/* ======================================================================== */

inline vec3 loadPoint(const std::vector<float>& values, uint32_t index)
{
  return makeVec3(values[size_t(index) * 3 + 0], values[size_t(index) * 3 + 1], values[size_t(index) * 3 + 2]);
}

/* One bake target: a card triangle in ommlod_fillOmmBakeTargets' frame. */
struct Target
{
  vec3     v0, v1, v2;
  vec3     n, t, b;
  float    d; /* dot(v0, n) */
  float    scaleSq;
  float    distanceRangeMin, distanceRangeMax;
  uint32_t group;
  uint32_t baseMaterialIndex;
  uint32_t subdivisionLevel; /* micromap level */
  uint32_t superSample;      /* S */
  uint32_t planeOffset;      /* index of the first coverage plane in BakeInputs::planes */
  uint32_t planeCount;       /* coverage planes of the group, at most kMaxCoverageTargets */
  uint32_t planeOfTarget;    /* this target's entry among them (the kernel's `tt`) */
};

struct BakeInputs
{
  const ommlod_OmmResult*         omm;
  const ommlod_CpuSourceGeometry* source;
  const ommlod_CpuTracer*         tracer;
  std::vector<Target>             targets;
  std::vector<uint32_t>           planes; /* target indices */
  float                           modelRadius;
  float                           rayEpsilon;
  float                           aoOriginOffset;
  float                           coverageScale;
  uint32_t                        numAoSamples;
  bool                            frontAndBack;
};

/* The nearest in-group hit a fragment shades from, per side. */
struct Sample
{
  bool    valid = false;
  int32_t primitiveId;
  float   baryU, baryV;
  vec3    hitPoint;
  vec3    ommPoint;
};

/* (primitiveId, coverage) of the hits of one ray. */
using CoverageHits = std::vector<std::pair<uint32_t, float>>;

/* Candidate state of one coverage ray.  The result does not depend on the
   order the tracer reports the hits in: at equal distances the lowest
   primitiveId wins, and coverage is summed in primitiveId order. */
struct CoverageRay
{
  const BakeInputs* in;
  const Target*     target;
  vec3              origin;
  vec3              direction;
  CoverageHits*     hits;
  bool              outOfMemory;
  float             nearT; /* front side: nearest hit, starts at `length` */
  float             farT;  /* back side: farthest hit, starts at 0 */
  Sample            front;
  Sample            back;
};

/* Coverage one in-group source triangle adds to the target: the kernel's
   plane-fit softmax with water-filling across the group's projection planes. */
float candidateCoverage(const BakeInputs& in, const Target& target, uint32_t primitiveId)
{
  if(target.planeCount == 1)
    return 1.0f;

  const uint32_t* tri       = &in.source->indices[size_t(primitiveId) * 3];
  const vec3      pos0      = loadPoint(in.source->positions, tri[0]);
  const vec3      pos1      = loadPoint(in.source->positions, tri[1]);
  const vec3      pos2      = loadPoint(in.source->positions, tri[2]);
  const vec3      geoNormal = normalize(cross(pos1 - pos0, pos2 - pos0));

  float projArea[kMaxCoverageTargets];
  float fitCost[kMaxCoverageTargets];
  float weight[kMaxCoverageTargets];
  float bestFitCost = FLT_MAX;
  for(uint32_t pi = 0; pi < target.planeCount; ++pi)
  {
    const Target& plane                = in.targets[in.planes[target.planeOffset + pi]];
    const float   p                    = std::min(std::max(std::abs(dot(geoNormal, plane.n)), 0.0f), 1.0f);
    const float   d0                   = dot(pos0, plane.n) - plane.d;
    const float   d1                   = dot(pos1, plane.n) - plane.d;
    const float   d2                   = dot(pos2, plane.n) - plane.d;
    const float   normalizedDistanceSq = (d0 * d0 + d1 * d1 + d2 * d2) / (3.0f * plane.scaleSq);
    projArea[pi]                       = p;
    fitCost[pi]                        = (1.0f - p) + 4.0f * normalizedDistanceSq;
    bestFitCost                        = std::min(bestFitCost, fitCost[pi]);
  }

  for(uint32_t wi = 0; wi < target.planeCount; ++wi)
    weight[wi] = std::exp(-kCoverageSoftmaxBeta * std::max(0.0f, fitCost[wi] - bestFitCost));

  // Water-filling; a saturated weight is marked -1 and keeps that value.
  float T = 1.0f;
  for(uint32_t itr = 0; itr < target.planeCount; ++itr)
  {
    float denom = 0.0f;
    for(uint32_t wi = 0; wi < target.planeCount; ++wi)
    {
      if(weight[wi] != -1.0f)
        denom += projArea[wi] * weight[wi];
    }
    if(denom <= 0.0f)
      break;

    const float k      = T / denom;
    bool        anySat = false;
    for(uint32_t wi = 0; wi < target.planeCount; ++wi)
    {
      if(weight[wi] == -1.0f)
        continue;
      float wVal = k * weight[wi];
      if(wVal > 1.0f)
      {
        wVal = -1.0f;
        T -= projArea[wi];
        anySat = true;
      }
      weight[wi] = wVal;
    }
    if(!anySat)
      break;
  }
  return std::abs(weight[target.planeOfTarget]);
}

/* The kernel's candidate loop body, for every triangle the tracer reports. */
void emitCoverageHit(void* emitUser, const ommlod_CpuRayHit* hit)
{
  CoverageRay&      ray = *static_cast<CoverageRay*>(emitUser);
  const BakeInputs& in  = *ray.in;
  if(hit->primitiveId >= in.omm->sourceTriangleCount || in.omm->perSourceTriangleGroup[hit->primitiveId] != ray.target->group)
    return;

  const vec3    hitPoint = ray.origin + hit->t * ray.direction;
  const int32_t primId   = int32_t(hit->primitiveId);
  if(hit->t < ray.nearT || (hit->t == ray.nearT && ray.front.valid && primId < ray.front.primitiveId))
  {
    ray.nearT = hit->t;
    ray.front = {true, primId, hit->baryU, hit->baryV, hitPoint, makeVec3(0, 0, 0)};
  }
  if(hit->t > ray.farT || (hit->t == ray.farT && ray.back.valid && primId < ray.back.primitiveId))
  {
    ray.farT = hit->t;
    ray.back = {true, primId, hit->baryU, hit->baryV, hitPoint, makeVec3(0, 0, 0)};
  }

  // The tracer may be C code, so no exception may unwind through it.
  try
  {
    ray.hits->emplace_back(hit->primitiveId, candidateCoverage(in, *ray.target, hit->primitiveId));
  }
  catch(...)
  {
    ray.outOfMemory = true;
  }
}

/* The ray's coverage once the tracer has reported every hit. */
float totalCoverage(const CoverageRay& ray)
{
  if(ray.outOfMemory)
    throw std::bad_alloc();
  CoverageHits& hits = *ray.hits;
  std::sort(hits.begin(), hits.end());
  float coverage = 0.f;
  for(const std::pair<uint32_t, float>& hit : hits)
    coverage += hit.second;
  return coverage;
}

/* Pass 0 for one fragment: the opacity mask of its 4^S micro-triangles, and
   the samples latched before the first opaque one.  `hits` is scratch space
   for one ray at a time. */
uint32_t bakeFragmentCoverage(const BakeInputs& in, const Target& target, uint32_t fragmentIndex, Sample& front, Sample& back, CoverageHits& hits)
{
  const uint32_t numSamples = 1u << (2u * target.superSample);
  const float    rayMin     = target.distanceRangeMin - in.rayEpsilon;
  const float    rayMax     = target.distanceRangeMax + in.rayEpsilon;
  const float    rayLength  = std::max(rayMax - rayMin, in.rayEpsilon);

  uint32_t opaqueMask = 0;
  for(uint32_t i = 0; i < numSamples; ++i)
  {
    const uint32_t microTriangleIndex = fragmentIndex * numSamples + i;

    float corners[3][2];
    micro2bary(microTriangleIndex, target.subdivisionLevel, corners);

    const float sqrtU = std::sqrt(stochastic1D(microTriangleIndex, 2));
    const float sy    = stochastic1D(microTriangleIndex, 3);
    const float w1    = 1.0f - sqrtU;
    const float w2    = sqrtU * (1.0f - sy);
    const float w3    = sqrtU * sy;
    const float bu    = w1 * corners[0][0] + w2 * corners[1][0] + w3 * corners[2][0];
    const float bv    = w1 * corners[0][1] + w2 * corners[1][1] + w3 * corners[2][1];
    const vec3  pos   = (1.f - bu - bv) * target.v0 + bu * target.v1 + bv * target.v2;

    hits.clear();
    CoverageRay ray;
    ray.in          = &in;
    ray.target      = &target;
    ray.origin      = pos + rayMax * target.n;
    ray.direction   = -target.n;
    ray.hits        = &hits;
    ray.outOfMemory = false;
    ray.nearT       = rayLength;
    ray.farT        = 0.f;

    const float origin[3]    = {ray.origin.x, ray.origin.y, ray.origin.z};
    const float direction[3] = {ray.direction.x, ray.direction.y, ray.direction.z};
    in.tracer->enumerate(in.tracer->user, origin, direction, 0.f, rayLength, OMMLOD_BAKE_MASK_SOURCE, &emitCoverageHit, &ray);

    // The kernel records the hit of each sub-sample until one is opaque.
    if(opaqueMask == 0)
    {
      if(ray.front.valid)
      {
        front          = ray.front;
        front.ommPoint = pos;
      }
      if(ray.back.valid)
      {
        back          = ray.back;
        back.ommPoint = pos;
      }
    }

    // Dithering reduces the area of a triangle projected on several planes.
    const float coverage = totalCoverage(ray) * in.coverageScale;
    if(coverage >= 1.0f || stochastic1D(microTriangleIndex, 11) < coverage)
      opaqueMask |= 1u << i;
  }
  return opaqueMask;
}

/* Pass 1 for one fragment and side: the AO ratio and the encoded record.
   `side` is +1 for the front target and -1 for the back one, whose frame is
   negated (ommlod_fillOmmBakeTargets). */
ommlod_GpuOmmSparseData bakeFragmentRecord(const BakeInputs& in, const Target& target, uint32_t fragmentIndex, const Sample& sample, float side)
{
  const vec3 planeNormal    = side * target.n;
  const vec3 planeTangent   = side * target.t;
  const vec3 planeBitangent = side * target.b;
  const vec3 direction      = -planeNormal;

  // A hit exactly at the ray's end adds coverage without a sample: the
  // kernel then normalizes a zero normal, which encodes to the sentinel.
  if(!sample.valid)
    return encodeOmmSparseData(0.f, 0.f, makeVec3(0, 0, 0), 1.f, 0u);

  const ommlod_CpuSourceGeometry& source = *in.source;
  const uint32_t*                 tri    = &source.indices[size_t(sample.primitiveId) * 3];

  uint32_t materialOffset = 0;
  if(in.omm->perSourceTriangleMaterial)
    materialOffset = in.omm->perSourceTriangleMaterial[sample.primitiveId] - target.baseMaterialIndex;

  const float b0       = 1.f - sample.baryU - sample.baryV;
  const float tc[3][2] = {{source.texCoords[size_t(tri[0]) * 2], source.texCoords[size_t(tri[0]) * 2 + 1]},
                          {source.texCoords[size_t(tri[1]) * 2], source.texCoords[size_t(tri[1]) * 2 + 1]},
                          {source.texCoords[size_t(tri[2]) * 2], source.texCoords[size_t(tri[2]) * 2 + 1]}};
  float       texU     = b0 * tc[0][0] + sample.baryU * tc[1][0] + sample.baryV * tc[2][0];
  float       texV     = b0 * tc[0][1] + sample.baryU * tc[1][1] + sample.baryV * tc[2][1];

  const vec3 p0    = loadPoint(source.positions, tri[0]);
  const vec3 edge1 = loadPoint(source.positions, tri[1]) - p0;
  const vec3 edge2 = loadPoint(source.positions, tri[2]) - p0;

  const float deltaUV1[2] = {tc[1][0] - tc[0][0], tc[1][1] - tc[0][1]};
  const float deltaUV2[2] = {tc[2][0] - tc[0][0], tc[2][1] - tc[0][1]};

  vec3 geoNormal = normalize(cross(edge1, edge2));

  // A zero-area UV triangle has no UV tangent; fall back to any tangent
  // orthogonal to the normal so the AO basis stays finite.
  const float uvDet     = deltaUV1[0] * deltaUV2[1] - deltaUV2[0] * deltaUV1[1];
  const vec3  uvTangent = deltaUV2[1] * edge1 - deltaUV1[1] * edge2;
  vec3        geoTangent;
  if(std::abs(uvDet) > 1e-20f && dot(uvTangent, uvTangent) > 1e-20f)
    geoTangent = normalize(uvTangent) * (uvDet < 0.f ? -1.f : 1.f);
  else
    geoTangent = normalize(cross(geoNormal, std::abs(geoNormal.x) < 0.9f ? makeVec3(1, 0, 0) : makeVec3(0, 1, 0)));

  vec3 nrm = normalize(b0 * loadPoint(source.normals, tri[0]) + sample.baryU * loadPoint(source.normals, tri[1])
                       + sample.baryV * loadPoint(source.normals, tri[2]));
  if(dot(planeNormal, nrm) < 0)
    nrm = -nrm;

  // Shading normal in the target's edge frame, which the renderer rebuilds.
  const vec3 shadingNormal = normalize(makeVec3(dot(nrm, planeTangent), dot(nrm, planeBitangent), dot(nrm, planeNormal)));

  if(dot(geoNormal, direction) > 0)
  {
    geoNormal  = -geoNormal;
    geoTangent = -geoTangent;
  }
  vec3 geoBitangent;
  computeBasis(geoNormal, geoTangent, geoBitangent);

  // AO: occlusion of the proxy (imposter) against occlusion of the source
  // (reference) over the same hemisphere directions.
  const float aoLength           = 2.f * in.modelRadius;
  uint32_t    imposterOcclusion  = 0;
  uint32_t    referenceOcclusion = 0;
  for(uint32_t j = 0; j < in.numAoSamples; ++j)
  {
    const uint32_t seed        = j + fragmentIndex * in.numAoSamples;
    const vec3     hemi        = sampleHemisphere(stochastic1D(seed, 5), stochastic1D(seed, 7));
    const vec3     aoDirection = normalize(hemi.x * geoTangent + hemi.y * geoBitangent + hemi.z * geoNormal);
    const float    dir[3]      = {aoDirection.x, aoDirection.y, aoDirection.z};

    const vec3 imposterOrigin =
        sample.ommPoint + (dot(aoDirection, planeNormal) >= 0 ? in.aoOriginOffset : -in.aoOriginOffset) * planeNormal;
    const float io[3] = {imposterOrigin.x, imposterOrigin.y, imposterOrigin.z};
    if(in.tracer->occluded(in.tracer->user, io, dir, 0.f, aoLength, OMMLOD_BAKE_MASK_TARGET))
      imposterOcclusion++;

    const vec3  referenceOrigin = sample.hitPoint + in.aoOriginOffset * geoNormal;
    const float ro[3]           = {referenceOrigin.x, referenceOrigin.y, referenceOrigin.z};
    if(in.tracer->occluded(in.tracer->user, ro, dir, 0.f, aoLength, OMMLOD_BAKE_MASK_SOURCE))
      referenceOcclusion++;
  }

  const float referenceAttenuation = 1.f - float(referenceOcclusion) / float(in.numAoSamples);
  const float imposterAttenuation  = 1.f - float(imposterOcclusion) / float(in.numAoSamples);
  // The 1e-6 floor keeps a fully occluded sample (both estimates 0) at 0 instead of 0/0.
  const float ao = referenceAttenuation
                   / std::max(std::max(kMinImposterAttenuationFraction * referenceAttenuation, imposterAttenuation), 1e-6f);

  texU -= std::floor(texU);
  texV -= std::floor(texV);
  return encodeOmmSparseData(texU, texV, shadingNormal, ao, materialOffset);
}

/* One OMM's sparse output, copied into the result afterwards; the opacity
   words go straight into the result. */
struct CpuOmmOutput
{
  std::vector<ommlod_GpuOmmSparseBlock> blocks;
  std::vector<ommlod_GpuOmmSparseData>  data;
};

/* Words of opacity bits of an OMM. */
inline size_t opacityWordCount(const Target& target)
{
  return ((size_t(1) << (2u * target.subdivisionLevel)) + 31u) / 32u;
}

/* `opacity` holds the OMM's opacityWordCount words, zeroed. */
void bakeOmm(const BakeInputs& in, const Target& target, uint32_t* opacity, CpuOmmOutput& out)
{
  const uint32_t numSamples    = 1u << (2u * target.superSample);
  const uint32_t fragmentCount = 1u << (2u * (target.subdivisionLevel - target.superSample));

  CoverageHits hits;
  uint32_t     allocator = 0;
  for(uint32_t blockStart = 0; blockStart < fragmentCount; blockStart += 32u)
  {
    // One block is one 32-lane wave of the kernel.
    const uint32_t laneCount = std::min(32u, fragmentCount - blockStart);
    uint32_t       opaqueMasks[32];
    Sample         front[32];
    Sample         back[32];
    uint32_t       anyOpaque = 0;
    for(uint32_t lane = 0; lane < laneCount; ++lane)
    {
      const uint32_t fragmentIndex = blockStart + lane;
      opaqueMasks[lane]            = bakeFragmentCoverage(in, target, fragmentIndex, front[lane], back[lane], hits);
      if(opaqueMasks[lane] == 0)
        continue;
      anyOpaque++;
      const uint32_t baseMicroTriangle = fragmentIndex * numSamples;
      opacity[baseMicroTriangle / 32u] |= opaqueMasks[lane] << (baseMicroTriangle % 32u);
    }

    // Lower the store threshold until some lane qualifies, so every block
    // with an opaque fragment stores at least one record.
    uint32_t bitmask = 0;
    if(anyOpaque > 0)
    {
      for(uint32_t threshold = std::max(1u, numSamples / kSparseStoreOpacityDivisor); bitmask == 0; threshold /= 2)
      {
        for(uint32_t lane = 0; lane < laneCount; ++lane)
        {
          if(popcount32(opaqueMasks[lane]) >= threshold)
            bitmask |= 1u << lane;
        }
      }
    }

    ommlod_GpuOmmSparseBlock block;
    block.bitmask   = bitmask;
    block.baseIndex = allocator;
    out.blocks.push_back(block);
    allocator += popcount32(bitmask);

    out.data.resize(size_t(allocator) * 2u, ommlod_GpuOmmSparseData{0u, 0u});
    for(uint32_t lane = 0; lane < laneCount; ++lane)
    {
      const uint32_t mask = 1u << lane;
      if((bitmask & mask) == 0)
        continue;
      const size_t dataIndex = size_t(block.baseIndex + popcount32(bitmask & (mask - 1u))) * 2u;
      out.data[dataIndex]    = bakeFragmentRecord(in, target, blockStart + lane, front[lane], 1.f);
      if(in.frontAndBack)
        out.data[dataIndex + 1] = bakeFragmentRecord(in, target, blockStart + lane, back[lane], -1.f);
    }
  }
}

inline vec3 makeTargetVertex(const ommlod_OmmResult& omm, uint32_t index)
{
  const float* p = &omm.vertexPositions[size_t(index) * 3];
  return makeVec3(p[0], p[1], p[2]);
}

/* The OMM's card triangle as ommlod_fillOmmBakeTargets frames it. */
Target makeTarget(const ommlod_OmmResult& omm, const ommlod_OmmDesc& desc)
{
  const uint32_t* tri = &omm.indices[size_t(desc.geometryTriangleIndex) * 3];
  Target          target;
  target.v0 = makeTargetVertex(omm, tri[0]);
  target.v1 = makeTargetVertex(omm, tri[1]);
  target.v2 = makeTargetVertex(omm, tri[2]);

  const vec3 e1 = target.v1 - target.v0;
  const vec3 e2 = target.v2 - target.v0;
  target.n      = normalize(cross(e1, e2));
  target.t      = normalize(e1);
  target.b      = normalize(cross(target.n, target.t));
  if(dot(target.n, target.n) <= 0.f)
  {
    target.n = makeVec3(0.f, 1.f, 0.f);
    target.t = makeVec3(1.f, 0.f, 0.f);
    target.b = makeVec3(0.f, 0.f, 1.f);
  }
  target.d = dot(target.v0, target.n);

  const vec3 pe2           = target.v2 - target.v1;
  target.scaleSq           = std::max(std::max(std::max(dot(e1, e1), dot(e2, e2)), dot(pe2, pe2)), 1e-8f);
  target.distanceRangeMin  = desc.minDistance;
  target.distanceRangeMax  = desc.maxDistance;
  target.group             = desc.groupIndex;
  target.baseMaterialIndex = desc.baseMaterialIndex;
  target.subdivisionLevel  = desc.micromapSubdivisionLevel;
  target.superSample       = desc.micromapSubdivisionLevel - desc.subdivisionLevel;
  return target;
}

/* Allocate a library-owned array, NULL when empty; false on allocation failure. */
template <typename T>
bool allocOut(T*& dst, size_t count)
{
  dst = ommlod::allocArray<T>(count);
  return count == 0 || dst != nullptr;
}

inline bool isFinite(vec3 v)
{
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

/* Records store a source triangle's material as a 4-bit offset from the
   baseMaterialIndex of every card of its group. */
bool materialOffsetsFit(const ommlod_OmmResult& omm)
{
  if(!omm.perSourceTriangleMaterial)
    return true;
  const ommlod_OmmDesc* descs    = omm.ommDescs;
  const ommlod_OmmDesc* descsEnd = omm.ommDescs + omm.ommCount;
  for(size_t t = 0; t < omm.sourceTriangleCount; ++t)
  {
    const uint32_t        group = omm.perSourceTriangleGroup[t];
    const ommlod_OmmDesc* first =
        std::lower_bound(descs, descsEnd, group, [](const ommlod_OmmDesc& d, uint32_t g) { return d.groupIndex < g; });
    for(const ommlod_OmmDesc* d = first; d != descsEnd && d->groupIndex == group; ++d)
    {
      if(omm.perSourceTriangleMaterial[t] - d->baseMaterialIndex > 15u)
        return false;
    }
  }
  return true;
}

int32_t bakeOmmCpuUnchecked(const ommlod_OmmResult&         omm,
                            const ommlod_CpuSourceGeometry& source,
                            const ommlod_CpuTracer&         tracer,
                            const ommlod_CpuOmmBakeParams&  params,
                            ommlod_CpuOmmBakeResult&        result)
{
  const size_t ommCount = omm.ommCount;
  for(size_t i = 0; i < ommCount; ++i)
  {
    const ommlod_OmmDesc& desc = omm.ommDescs[i];
    if(desc.geometryTriangleIndex >= omm.triangleCount || (i > 0 && desc.groupIndex < omm.ommDescs[i - 1].groupIndex))
      return -1;
    for(size_t k = 0; k < 3; ++k)
    {
      const uint32_t vertex = omm.indices[size_t(desc.geometryTriangleIndex) * 3 + k];
      if(vertex >= omm.vertexCount || !isFinite(makeTargetVertex(omm, vertex)))
        return -1;
    }
    if(!std::isfinite(desc.minDistance) || !std::isfinite(desc.maxDistance))
      return -1;
    if(desc.micromapSubdivisionLevel < desc.subdivisionLevel)
      return -2;
    if(desc.micromapSubdivisionLevel > OMMLOD_MAX_SUBDIVISION_LEVEL)
      return -3;
    if(desc.micromapSubdivisionLevel - desc.subdivisionLevel > OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL)
      return -4;
  }
  if(!materialOffsetsFit(omm))
    return -1;

  BakeInputs in;
  in.omm           = &omm;
  in.source        = &source;
  in.tracer        = &tracer;
  in.numAoSamples  = params.numAoSamples ? params.numAoSamples : kDefaultAoSamples;
  in.coverageScale = params.coverageScale > 0.f ? params.coverageScale : 1.f;
  in.frontAndBack  = params.frontAndBack != 0;

  // One bake unit is the source AABB diagonal (ommlod_computeBakeInstances).
  vec3 lo = makeVec3(FLT_MAX, FLT_MAX, FLT_MAX);
  vec3 hi = makeVec3(-FLT_MAX, -FLT_MAX, -FLT_MAX);
  for(size_t v = 0; v < source.positions.size() / 3; ++v)
  {
    const vec3 p = loadPoint(source.positions, uint32_t(v));
    lo           = ommlod::math::vmin(lo, p);
    hi           = ommlod::math::vmax(hi, p);
  }
  float bakeUnit = source.positions.empty() ? 0.f : length(hi - lo);
  if(!(bakeUnit > 0.f) || !std::isfinite(bakeUnit))
    bakeUnit = 1.f;
  in.modelRadius    = params.modelRadius > 0.f ? params.modelRadius : kBakeModelRadius * bakeUnit;
  in.rayEpsilon     = std::max(kRayEpsilonFraction * in.modelRadius, kBakeRayEpsilonMin * bakeUnit);
  in.aoOriginOffset = kAoOriginOffsetScale * in.modelRadius;

  // Coverage planes: the kernel visits a group's targets from its first one
  // in steps of ommsPerPlane, at most kMaxCoverageTargets of them, and finds
  // its own plane at the plane-aligned index (entry 0 when it is not visited).
  const uint32_t ommsPerPlane = params.ommsPerPlane ? params.ommsPerPlane : 1u;
  in.targets.resize(ommCount);
  for(size_t i = 0; i < ommCount; ++i)
    in.targets[i] = makeTarget(omm, omm.ommDescs[i]);
  size_t groupStart = 0;
  for(size_t i = 0; i < ommCount; ++i)
  {
    if(omm.ommDescs[i].groupIndex != omm.ommDescs[groupStart].groupIndex)
      groupStart = i;
    Target&      target    = in.targets[i];
    const size_t planeBase = i - i % ommsPerPlane;
    target.planeOffset     = uint32_t(in.planes.size());
    target.planeCount      = 0;
    target.planeOfTarget   = 0;
    for(size_t ti = groupStart; ti < ommCount && target.planeCount < uint32_t(kMaxCoverageTargets); ti += ommsPerPlane)
    {
      if(in.targets[ti].group != target.group)
        break;
      if(ti == planeBase)
        target.planeOfTarget = target.planeCount;
      in.planes.push_back(uint32_t(ti));
      target.planeCount++;
    }
  }

  // The opacity words of every OMM, each starting on a word.
  result.ommCount = ommCount;
  if(!allocOut(result.ommOpacityOffset, ommCount) || !allocOut(result.ommOpacityBits, ommCount))
    return -1;
  size_t opacityWords = 0;
  for(size_t i = 0; i < ommCount; ++i)
  {
    result.ommOpacityOffset[i] = opacityWords * sizeof(uint32_t);
    result.ommOpacityBits[i]   = size_t(1) << (2u * in.targets[i].subdivisionLevel);
    opacityWords += opacityWordCount(in.targets[i]);
  }
  result.opacityByteCount = opacityWords * sizeof(uint32_t);
  if(!allocOut(result.opacity, result.opacityByteCount))
    return -1;
  std::memset(result.opacity, 0, result.opacityByteCount);

  // Per-OMM work is independent; a failure in a parallel body is reported
  // through the flag since the bodies must not throw.
  std::vector<CpuOmmOutput> outputs(ommCount);
  std::atomic<bool>         failed{false};
  struct Job
  {
    const BakeInputs*          in;
    ommlod_CpuOmmBakeResult*   result;
    std::vector<CpuOmmOutput>* outputs;
    std::atomic<bool>*         failed;
  } job{&in, &result, &outputs, &failed};
  const ommlod_CpuOmmBakeBodyFn body = [](void* bodyUser, size_t index) {
    const Job& j = *static_cast<const Job*>(bodyUser);
    try
    {
      uint32_t* opacity = reinterpret_cast<uint32_t*>(j.result->opacity + j.result->ommOpacityOffset[index]);
      bakeOmm(*j.in, j.in->targets[index], opacity, (*j.outputs)[index]);
    }
    catch(...)
    {
      j.failed->store(true);
    }
  };
  if(params.parallelFor)
    params.parallelFor(params.parallelForUser, ommCount, body, &job);
  else
  {
    for(size_t i = 0; i < ommCount; ++i)
      body(&job, i);
  }
  if(failed.load())
    return -1;

  // Concatenate the sparse output, releasing each OMM's copy as it goes.
  if(!allocOut(result.ommSparseBlockOffset, ommCount) || !allocOut(result.ommSparseBlockCount, ommCount)
     || !allocOut(result.ommSparseDataOffset, ommCount) || !allocOut(result.ommSparseDataCount, ommCount))
    return -1;
  for(size_t i = 0; i < ommCount; ++i)
  {
    result.ommSparseBlockOffset[i] = result.sparseBlockCount;
    result.ommSparseBlockCount[i]  = outputs[i].blocks.size();
    result.ommSparseDataOffset[i]  = result.sparseDataCount;
    result.ommSparseDataCount[i]   = outputs[i].data.size();
    result.sparseBlockCount += outputs[i].blocks.size();
    result.sparseDataCount += outputs[i].data.size();
  }
  if(!allocOut(result.sparseBlocks, result.sparseBlockCount) || !allocOut(result.sparseData, result.sparseDataCount))
    return -1;
  for(size_t i = 0; i < ommCount; ++i)
  {
    CpuOmmOutput& o = outputs[i];
    if(!o.blocks.empty())
      std::memcpy(result.sparseBlocks + result.ommSparseBlockOffset[i], o.blocks.data(), o.blocks.size() * sizeof(o.blocks[0]));
    if(!o.data.empty())
      std::memcpy(result.sparseData + result.ommSparseDataOffset[i], o.data.data(), o.data.size() * sizeof(o.data[0]));
    o = CpuOmmOutput();
  }
  return 0;
}

}  // namespace

/* ======================================================================== */
/* C API                                                                    */
/* ======================================================================== */

extern "C" {

OMMLOD_API ommlod_CpuSourceGeometry* ommlod_createCpuSourceGeometry(const ommlod_MeshDesc*       meshes,
                                                                    size_t                       meshCount,
                                                                    const ommlod_OmmSourceEntry* sources,
                                                                    size_t                       sourceCount)
{
  if(!meshes || !sources || sourceCount == 0)
    return nullptr;

  size_t vertexCount = 0;
  for(size_t s = 0; s < sourceCount; ++s)
  {
    if(sources[s].meshIndex >= meshCount)
      return nullptr;
    const ommlod_MeshDesc& mesh = meshes[sources[s].meshIndex];
    if(mesh.vertexCount > 0 && (!mesh.vertexPositions || mesh.vertexPositionsStride < 3 * sizeof(float)))
      return nullptr;
    if(mesh.triangleCount > 0 && !mesh.indices)
      return nullptr;
    for(size_t i = 0; i < mesh.triangleCount * 3; ++i)
    {
      if(mesh.indices[i] >= mesh.vertexCount)
        return nullptr;
    }
    vertexCount += mesh.vertexCount;
  }
  if(vertexCount > size_t(UINT32_MAX))
    return nullptr;

  ommlod_CpuSourceGeometry* geometry = nullptr;
  try
  {
    geometry = new ommlod_CpuSourceGeometry();
    for(size_t s = 0; s < sourceCount; ++s)
    {
      const ommlod_OmmSourceEntry& src        = sources[s];
      const ommlod_MeshDesc&       mesh       = meshes[src.meshIndex];
      const uint32_t               baseVertex = uint32_t(geometry->positions.size() / 3);
      const float*                 m          = src.transform;

      // Normals transform with the cofactor matrix over the determinant, the
      // kernel's inverse transpose of the instance's upper 3x3.
      vec3 normalRows[3] = {makeVec3(1, 0, 0), makeVec3(0, 1, 0), makeVec3(0, 0, 1)};
      if(m)
      {
        const vec3  c0  = makeVec3(m[0], m[1], m[2]);
        const vec3  c1  = makeVec3(m[4], m[5], m[6]);
        const vec3  c2  = makeVec3(m[8], m[9], m[10]);
        const vec3  r0  = cross(c1, c2);
        const vec3  r1  = cross(c2, c0);
        const vec3  r2  = cross(c0, c1);
        const float det = dot(c0, r0);
        const float inv = det != 0.f ? 1.f / det : 1.f;
        // Columns of the inverse transpose are r0, r1, r2; store its rows.
        normalRows[0] = inv * makeVec3(r0.x, r1.x, r2.x);
        normalRows[1] = inv * makeVec3(r0.y, r1.y, r2.y);
        normalRows[2] = inv * makeVec3(r0.z, r1.z, r2.z);
      }

      const bool hasNormals   = mesh.vertexNormals != nullptr && mesh.vertexNormalsStride >= sizeof(uint32_t);
      const bool hasTexCoords = mesh.vertexTexCoords != nullptr && mesh.vertexTexCoordsStride >= 2 * sizeof(float);
      for(size_t v = 0; v < mesh.vertexCount; ++v)
      {
        const float* p =
            reinterpret_cast<const float*>(reinterpret_cast<const char*>(mesh.vertexPositions) + v * mesh.vertexPositionsStride);
        vec3 pos = makeVec3(p[0], p[1], p[2]);
        if(m)
          pos = makeVec3(m[0] * pos.x + m[4] * pos.y + m[8] * pos.z + m[12], m[1] * pos.x + m[5] * pos.y + m[9] * pos.z + m[13],
                         m[2] * pos.x + m[6] * pos.y + m[10] * pos.z + m[14]);
        if(!isFinite(pos))
        {
          delete geometry;
          return nullptr;
        }
        geometry->positions.insert(geometry->positions.end(), {pos.x, pos.y, pos.z});

        // Sources without normals get the up vector, as in ommlod_createOmmProxies.
        float nx = 0.f, ny = 1.f, nz = 0.f;
        if(hasNormals)
          ommlod::decompressUnitVec(*reinterpret_cast<const uint32_t*>(reinterpret_cast<const char*>(mesh.vertexNormals)
                                                                       + v * mesh.vertexNormalsStride),
                                    nx, ny, nz);
        const vec3 n = makeVec3(nx, ny, nz);
        geometry->normals.insert(geometry->normals.end(), {dot(normalRows[0], n), dot(normalRows[1], n), dot(normalRows[2], n)});

        float u = 0.f, w = 0.f;
        if(hasTexCoords)
        {
          const float* t =
              reinterpret_cast<const float*>(reinterpret_cast<const char*>(mesh.vertexTexCoords) + v * mesh.vertexTexCoordsStride);
          u = t[0];
          w = t[1];
        }
        geometry->texCoords.insert(geometry->texCoords.end(), {u, w});
      }
      for(size_t i = 0; i < mesh.triangleCount * 3; ++i)
        geometry->indices.push_back(baseVertex + mesh.indices[i]);
    }
  }
  catch(...)
  {
    delete geometry;
    return nullptr;
  }
  return geometry;
}

OMMLOD_API void ommlod_destroyCpuSourceGeometry(ommlod_CpuSourceGeometry* geometry)
{
  delete geometry;
}

OMMLOD_API const float* ommlod_getCpuSourcePositions(const ommlod_CpuSourceGeometry* geometry, size_t* outVertexCount)
{
  if(!geometry)
    return nullptr;
  if(outVertexCount)
    *outVertexCount = geometry->positions.size() / 3;
  return geometry->positions.data();
}

OMMLOD_API const uint32_t* ommlod_getCpuSourceIndices(const ommlod_CpuSourceGeometry* geometry, size_t* outTriangleCount)
{
  if(!geometry)
    return nullptr;
  if(outTriangleCount)
    *outTriangleCount = geometry->indices.size() / 3;
  return geometry->indices.data();
}

OMMLOD_API int32_t ommlod_bakeOmmCpu(const ommlod_OmmResult*         omm,
                                     const ommlod_CpuSourceGeometry* sourceGeom,
                                     const ommlod_CpuTracer*         tracer,
                                     const ommlod_CpuOmmBakeParams*  params,
                                     ommlod_CpuOmmBakeResult*        outResult)
{
  if(!outResult)
    return -1;
  std::memset(outResult, 0, sizeof(*outResult));
  if(!omm || !sourceGeom || !tracer || !tracer->enumerate || !tracer->occluded)
    return -1;
  if(!omm->ommDescs || omm->ommCount == 0 || !omm->vertexPositions || !omm->indices || !omm->perSourceTriangleGroup
     || omm->sourceTriangleCount != sourceGeom->indices.size() / 3)
    return -1;

  const ommlod_CpuOmmBakeParams defaults = {};
  int32_t                       status   = -1;
  try
  {
    status = bakeOmmCpuUnchecked(*omm, *sourceGeom, *tracer, params ? *params : defaults, *outResult);
  }
  catch(...)
  {
    status = -1;
  }
  if(status != 0)
    ommlod_destroyCpuOmmBakeResult(outResult);
  return status;
}

OMMLOD_API void ommlod_destroyCpuOmmBakeResult(ommlod_CpuOmmBakeResult* result)
{
  if(!result)
    return;
  ommlod::freeArray(result->opacity);
  ommlod::freeArray(result->ommOpacityOffset);
  ommlod::freeArray(result->ommOpacityBits);
  ommlod::freeArray(result->sparseBlocks);
  ommlod::freeArray(result->sparseData);
  ommlod::freeArray(result->ommSparseBlockOffset);
  ommlod::freeArray(result->ommSparseBlockCount);
  ommlod::freeArray(result->ommSparseDataOffset);
  ommlod::freeArray(result->ommSparseDataCount);
  std::memset(result, 0, sizeof(*result));
}

}  // extern "C"
