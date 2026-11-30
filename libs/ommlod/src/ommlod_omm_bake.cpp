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
 * Host-side helpers that prepare the buffers consumed by the GPU bake
 * shader `shaders/ommlod_omm_bake.slang`.  Each function here is the
 * implementation of one of the `compute*` / `fill*` / `sort*` entry
 * points declared in `ommlod.h`:
 *
 *   - `ommlod_computeBakeInstances`     bake-space transform + TLAS
 *                                        instance layout for one
 *                                        micromap geometry.
 *   - `ommlod_computeOmmBakeSetup`      buffer sizes (only sizes; the
 *                                        caller allocates).  The level
 *                                        consistency guard (micromap
 *                                        level == fragment level + S)
 *                                        lives here and returns -2.
 *   - `ommlod_fillOmmBakeTargets`        per-triangle target descriptors
 *                                        in bake space.
 *   - `ommlod_sortTargetsByGroup`        group-order check + group-offset
 *                                        lookup table.
 *   - `ommlod_fillOmmBakeParams`         per-OMM parameter slots.
 *   - `ommlod_computeOmmBakeHistogram`   subdivision-level histogram.
 *   - `ommlod_fillOmmBakeSourceData`     typed memcpy helper.
 *
 * The `using` declarations below pull in the math helpers from
 * `ommlod_math.h` so the rest of the file can read like host pseudo-
 * code without `ommlod::math::` qualifiers everywhere.
 *
 * The dispatch shape that consumes these buffers is recorded by
 * `ommlod_vk_recordBake` / `ommlod_dx12_recordBake` (see ommlod_vk.h /
 * ommlod_dx12.h); it is documented next to OMMLOD_BAKE_GROUP_SIZE in
 * ommlod_gpu_types.h.
 */

#include "ommlod_internal.h"
#include "ommlod_math.h"
#include "ommlod_gpu_types.h"
#include <cstring>
#include <algorithm>
#include <cfloat>
#include <cstdint>

using ommlod::math::addTransformedAABB;
using ommlod::math::cross;
using ommlod::math::dot;
using ommlod::math::length;
using ommlod::math::loadVec3;
using ommlod::math::mat4ColMajorTo3x4RowMajor;
using ommlod::math::mat4x4Mul;
using ommlod::math::normalize;
using ommlod::math::storeVec3;
using ommlod::math::transformPoint3x4;
using ommlod::math::vec3;
using ommlod::math::vmax;
using ommlod::math::vmin;

extern "C" {

/* ======================================================================== */
/* ommlod_computeBakeInstances                                            */
/* ======================================================================== */

OMMLOD_API size_t ommlod_computeBakeInstances(ommlod_BakeInstance* instances,
                                              float                outBakeTransform[12],
                                              float*               outBakeScale,
                                              float*               outModelRadius,
                                              const float*         sourceAabbMin,
                                              const float*         sourceAabbMax,
                                              const float*         sourceTransforms,
                                              const uint32_t*      sourceGeometryIndices,
                                              size_t               sourceCount,
                                              float*               ioInstanceOffset,
                                              float                instanceSpacing,
                                              uint32_t             firstGeometryIndex)
{
  static const float identity4x4[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

  if(!sourceAabbMin || !sourceAabbMax || sourceCount == 0 || (instances && !sourceGeometryIndices))
    return 0;

  // Aggregate every source's transformed AABB into a single combined
  // AABB; the bake then runs in a "unit-extent" frame derived from this
  // combined volume.  Using `length(extent)` as the scale denominator
  // (rather than `max(extent.x, .y, .z)`) keeps tall-and-thin geometries
  // from blowing up the proxy plane size in the dominant axis.
  vec3 lo = {FLT_MAX, FLT_MAX, FLT_MAX};
  vec3 hi = {-FLT_MAX, -FLT_MAX, -FLT_MAX};

  for(size_t s = 0; s < sourceCount; s++)
  {
    const float* xform = sourceTransforms ? &sourceTransforms[s * 16] : identity4x4;
    addTransformedAABB(lo, hi, &sourceAabbMin[s * 3], &sourceAabbMax[s * 3], xform);
  }

  vec3        extent       = hi - lo;
  const float extentLength = length(extent);
  // An empty (single point) or non-finite combined AABB has no bake space.
  if(!(extentLength > 0.f) || !std::isfinite(extentLength))
    return 0;
  float scale = 1.f / extentLength;

  // The running offset numbers the geometry's cell in a kBakeGridSide^2 grid
  // of columns rather than along one diagonal, so bake-space coordinates stay
  // small: float rounding of the bake rays then stays far below the
  // micro-triangle size for every geometry, not only the first ones.
  const float    instanceOffset = ioInstanceOffset ? *ioInstanceOffset : 0.f;
  const uint32_t kBakeGridSide  = 16u;
  const uint32_t cell = instanceSpacing > 0.f ? uint32_t(std::max(instanceOffset / instanceSpacing, 0.f) + 0.5f) : 0u;
  const vec3 cellOrigin = {float(cell % kBakeGridSide) * instanceSpacing, float(cell / kBakeGridSide % kBakeGridSide) * instanceSpacing,
                           float(cell / (kBakeGridSide * kBakeGridSide)) * instanceSpacing};

  // Build the 4x4 column-major base transform: uniform scale + translation.
  float base4x4[16] = {};
  base4x4[0]        = scale;
  base4x4[5]        = scale;
  base4x4[10]       = scale;
  base4x4[15]       = 1.f;
  base4x4[12]       = cellOrigin.x - lo.x * scale;
  base4x4[13]       = cellOrigin.y - lo.y * scale;
  base4x4[14]       = cellOrigin.z - lo.z * scale;

  // Output bakeTransform as 3x4 row-major
  if(outBakeTransform)
    mat4ColMajorTo3x4RowMajor(outBakeTransform, base4x4);
  if(outBakeScale)
    *outBakeScale = scale;
  // Constant in normalized bake space; see ommlod.h.
  if(outModelRadius)
    *outModelRadius = 2.f;

  if(instances)
  {
    // Source instances
    for(size_t s = 0; s < sourceCount; s++)
    {
      const float* srcXform = sourceTransforms ? &sourceTransforms[s * 16] : identity4x4;
      float        combined[16];
      mat4x4Mul(combined, base4x4, srcXform);

      ommlod_BakeInstance& inst = instances[s];
      mat4ColMajorTo3x4RowMajor(inst.transform, combined);
      inst.customIndex = sourceGeometryIndices[s] + firstGeometryIndex;
      inst.mask        = OMMLOD_BAKE_MASK_SOURCE;
      inst.sourceIndex = (uint32_t)s;
      inst.pad         = 0;
    }

    // Target instance (base transform only)
    ommlod_BakeInstance& tgt = instances[sourceCount];
    mat4ColMajorTo3x4RowMajor(tgt.transform, base4x4);
    tgt.customIndex = 0;
    tgt.mask        = OMMLOD_BAKE_MASK_TARGET;
    tgt.sourceIndex = ~0u;
    tgt.pad         = 0;
  }

  if(ioInstanceOffset)
    *ioInstanceOffset = instanceOffset + instanceSpacing;

  return sourceCount + 1;
}

/* ======================================================================== */
/* ommlod_computeOmmBakeSetup                                             */
/* ======================================================================== */

OMMLOD_API int32_t ommlod_computeOmmBakeSetup(ommlod_OmmBakeSetup*  setup,
                                              const ommlod_OmmDesc* ommDescs,
                                              size_t                ommCount,
                                              uint32_t              superSampleSubdivisionLevel,
                                              int32_t               frontAndBack)
{
  if(!setup || !ommDescs)
    return -1;
  memset(setup, 0, sizeof(*setup));

  // Contract: every micromap level is its fragment level plus S, so it is at
  // least S.  Otherwise the shader's `fragment level = micromap level - S`
  // would underflow in unsigned arithmetic and cause enormous dispatches /
  // buffer allocations.  recordBake guards the underflow too (-2) so a
  // pre-flight call to this function lets the app refuse early.
  for(size_t i = 0; i < ommCount; i++)
  {
    if(ommDescs[i].micromapSubdivisionLevel < superSampleSubdivisionLevel
       || ommDescs[i].micromapSubdivisionLevel - superSampleSubdivisionLevel != ommDescs[i].subdivisionLevel)
      return -2;
    // Keeps every shift below on the level defined and the micromap buildable.
    if(ommDescs[i].micromapSubdivisionLevel > OMMLOD_MAX_SUBDIVISION_LEVEL)
      return -3;
  }
  // The shader keeps a fragment's 4^S sub-sample bits in one 32-bit mask.
  if(superSampleSubdivisionLevel > OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL)
    return -4;

  uint32_t multiplier = frontAndBack ? 2u : 1u;

  setup->targetCount = (uint32_t)(ommCount * multiplier);
  setup->paramsCount = (uint32_t)(ommCount * multiplier);

  setup->targetBufferSize = setup->targetCount * sizeof(ommlod_GpuOmmTarget);
  setup->paramsBufferSize = setup->paramsCount * sizeof(ommlod_GpuOmmBakeParams);

  size_t totalOmmDataBytes = 0;
  size_t totalBlocks       = 0;
  for(size_t i = 0; i < ommCount; i++)
  {
    // One opacity bit per micro-triangle, 4^subdiv micro-triangles, at least one byte.
    uint32_t subdiv       = ommDescs[i].micromapSubdivisionLevel;
    uint32_t ommDataBytes = 1u << (uint32_t)std::max(0, 2 * (int32_t)subdiv - 3);
    totalOmmDataBytes += ommDataBytes;
    totalOmmDataBytes = (totalOmmDataBytes + 3) & ~(size_t)3;

    uint32_t fragSubdiv    = subdiv - superSampleSubdivisionLevel;
    uint32_t fragmentCount = 1u << (2u * fragSubdiv);
    totalBlocks += (fragmentCount + 31) / 32;
  }

  setup->opacityBufferSize = totalOmmDataBytes;
  if(setup->opacityBufferSize == 0 && ommCount > 0)
    setup->opacityBufferSize = sizeof(uint32_t);

  setup->sparseBlockBufferSize = totalBlocks * sizeof(ommlod_GpuOmmSparseBlock);
  if(setup->sparseBlockBufferSize == 0)
    setup->sparseBlockBufferSize = sizeof(ommlod_GpuOmmSparseBlock);

  // Upper bound before the pass-0 readback: one record per fragment, for
  // each of the two interleaved faces.
  size_t totalFragments = 0;
  for(size_t i = 0; i < ommCount; i++)
    totalFragments += (size_t)1 << (2u * ommDescs[i].subdivisionLevel);

  setup->sparseDataBufferSize = totalFragments * 2 * sizeof(ommlod_GpuOmmSparseData);
  if(setup->sparseDataBufferSize == 0)
    setup->sparseDataBufferSize = sizeof(ommlod_GpuOmmSparseData);

  setup->sparseAllocatorSize = sizeof(uint32_t);

  return 0;
}

/* ======================================================================== */
/* ommlod_fillOmmBakeTargets                                              */
/* ======================================================================== */

OMMLOD_API size_t ommlod_fillOmmBakeTargets(ommlod_GpuOmmTarget*  targets,
                                            const float*          vertexPositions,
                                            size_t                vertexPositionsStride,
                                            const uint32_t*       indices,
                                            const ommlod_OmmDesc* ommDescs,
                                            size_t                ommCount,
                                            const float*          bakeTransform,
                                            float                 bakeScale,
                                            int32_t               frontAndBack)
{
  if(!targets || !vertexPositions || !indices || !ommDescs || ommCount == 0)
    return 0;

  // Vertex-stride contract (mirrors the public-header doc):
  //   - 0 is rewritten to 12 (tightly-packed float[3]).
  //   - any non-zero stride must be at least 12 bytes.
  // Accepting `sizeof(YourVertex)` lets callers feed interleaved vertex
  // buffers directly, without repacking positions.
  if(vertexPositionsStride == 0)
    vertexPositionsStride = 3 * sizeof(float);
  if(vertexPositionsStride < 3 * sizeof(float))
    return 0;

  const uint8_t* vtxBytes = reinterpret_cast<const uint8_t*>(vertexPositions);

  auto loadVert = [vtxBytes, vertexPositionsStride](uint32_t idx) {
    const float* p = reinterpret_cast<const float*>(vtxBytes + size_t(idx) * vertexPositionsStride);
    return loadVec3(p);
  };

  size_t out = 0;
  for(size_t i = 0; i < ommCount; i++)
  {
    const ommlod_OmmDesc& desc = ommDescs[i];
    const size_t          tri  = desc.geometryTriangleIndex;

    uint32_t i0 = indices[tri * 3 + 0];
    uint32_t i1 = indices[tri * 3 + 1];
    uint32_t i2 = indices[tri * 3 + 2];

    vec3 p0 = loadVert(i0);
    vec3 p1 = loadVert(i1);
    vec3 p2 = loadVert(i2);

    // Transform vertices to bake space
    vec3 wv0, wv1, wv2;
    if(bakeTransform)
    {
      wv0 = transformPoint3x4(bakeTransform, p0);
      wv1 = transformPoint3x4(bakeTransform, p1);
      wv2 = transformPoint3x4(bakeTransform, p2);
    }
    else
    {
      wv0 = p0;
      wv1 = p1;
      wv2 = p2;
    }

    // Requires the renderer to see the same three vertices in the same order;
    // see the ommlod_GpuOmmTarget comment in ommlod_gpu_types.h.
    // `e1` is perpendicular to `n` by construction, so no orthogonalization is
    // needed.
    vec3 e1 = wv1 - wv0;
    vec3 e2 = wv2 - wv0;
    vec3 n  = normalize(cross(e1, e2));
    vec3 t  = normalize(e1);
    vec3 b  = normalize(cross(n, t));
    // A zero-area target has no frame; give the shader a finite one so its
    // rays have a direction (they find no coverage on a degenerate card).
    if(dot(n, n) <= 0.f)
    {
      n = {0.f, 1.f, 0.f};
      t = {1.f, 0.f, 0.f};
      b = {0.f, 0.f, 1.f};
    }

    float distMin = desc.minDistance * bakeScale;
    float distMax = desc.maxDistance * bakeScale;

    int32_t numFaces = frontAndBack ? 2 : 1;
    for(int32_t fi = 0; fi < numFaces; fi++)
    {
      ommlod_GpuOmmTarget& tgt = targets[out++];
      memset(&tgt, 0, sizeof(tgt));

      tgt.backside = (fi == 1) ? 1 : 0;
      tgt.group    = desc.groupIndex;

      storeVec3(tgt.v0, wv0);
      storeVec3(tgt.v1, wv1);
      storeVec3(tgt.v2, wv2);

      // Back face: negate the whole frame and mirror the distance range across
      // zero, so the bake shader's ray marching covers the same physical
      // interval but starts from the opposite side of the proxy plane.
      //
      // Negating all three axes leaves a left-handed frame (b != cross(n, t)).
      // This must match how the renderer reconstructs the omm frame.
      vec3 faceNormal    = (fi == 1) ? -1.f * n : n;
      vec3 faceTangent   = (fi == 1) ? -1.f * t : t;
      vec3 faceBitangent = (fi == 1) ? -1.f * b : b;

      tgt.d = dot(wv0, faceNormal);
      storeVec3(tgt.n, faceNormal);
      storeVec3(tgt.t, faceTangent);
      storeVec3(tgt.b, faceBitangent);

      tgt.distanceRangeMin = (fi == 1) ? -distMax : distMin;
      tgt.distanceRangeMax = (fi == 1) ? -distMin : distMax;
    }
  }

  return out;
}

/* ======================================================================== */
/* ommlod_sortTargetsByGroup                                              */
/* ======================================================================== */

OMMLOD_API size_t ommlod_sortTargetsByGroup(const ommlod_GpuOmmTarget* targets, size_t targetCount, uint32_t* groupOffsets)
{
  if(targetCount == 0 || !targets)
    return 0;

  // ~0u is the "no target" marker written into groupOffsets, and as a group
  // id it would also ask for 2^32 offset entries.
  for(size_t t = 0; t < targetCount; t++)
  {
    if(targets[t].group == ~0u)
      return 0;
  }

  // fillOmmBakeParams stores each target's position in this order, so the
  // targets must already be grouped; reordering them would break that link.
  for(size_t t = 1; t < targetCount; t++)
  {
    if(targets[t].group < targets[t - 1].group)
      return 0;
  }

  size_t requiredCount = (size_t)targets[targetCount - 1].group + 1;

  if(groupOffsets)
  {
    for(size_t g = 0; g < requiredCount; g++)
      groupOffsets[g] = ~0u;

    uint32_t lastGroup = ~0u;
    for(size_t t = 0; t < targetCount; t++)
    {
      if(targets[t].group != lastGroup)
      {
        groupOffsets[targets[t].group] = (uint32_t)t;
        lastGroup                      = targets[t].group;
      }
    }
  }

  return requiredCount;
}

/* ======================================================================== */
/* ommlod_fillOmmBakeParams                                               */
/* ======================================================================== */

OMMLOD_API size_t ommlod_fillOmmBakeParams(ommlod_GpuOmmBakeParams*       params,
                                           const ommlod_OmmDesc*          ommDescs,
                                           size_t                         ommCount,
                                           const ommlod_OmmBakePerOmm*    perOmm,
                                           const ommlod_OmmBakeAddresses* addresses,
                                           uint32_t                       firstInstanceIndex,
                                           uint32_t                       micromapGeometryIndex,
                                           float                          modelRadius,
                                           uint32_t                       targetBaseIndex,
                                           uint32_t                       targetsPerPlane,
                                           int32_t                        frontAndBack)
{
  // targetsPerPlane is the bake's stride and modulus over the targets.
  if(!params || !ommDescs || !perOmm || !addresses || ommCount == 0 || targetsPerPlane == 0)
    return 0;
  // thisTarget is the target's position in ommDescs order, which matches the
  // group-ordered targets only for non-decreasing groups.
  for(size_t i = 1; i < ommCount; i++)
  {
    if(ommDescs[i].groupIndex < ommDescs[i - 1].groupIndex)
      return 0;
  }

  uint32_t multiplier  = frontAndBack ? 2u : 1u;
  uint32_t totalParams = (uint32_t)(ommCount * multiplier);
  uint32_t thisTarget  = targetBaseIndex;

  for(size_t i = 0; i < ommCount; i++)
  {
    const ommlod_OmmDesc&       desc  = ommDescs[i];
    const ommlod_OmmBakePerOmm& extra = perOmm[i];

    ommlod_GpuOmmBakeParams base;
    memset(&base, 0, sizeof(base));

    base.firstTarget        = targetBaseIndex;
    base.lastTarget         = targetBaseIndex + totalParams - 1;
    base.targetsPerPlane    = targetsPerPlane;
    base.micromapGeometry   = micromapGeometryIndex;
    base.firstInstanceIndex = firstInstanceIndex;
    base.group              = desc.groupIndex;
    base.baseMaterialIndex  = desc.baseMaterialIndex;
    base.subdivisionLevel   = desc.micromapSubdivisionLevel;
    base.modelRadius        = modelRadius;

    base.opacityDataAddress       = extra.opacityDataAddress;
    base.sparseBlockBufferAddress = extra.sparseBlockBaseAddress;
    base.sparseDataBufferAddress  = addresses->sparseData;

    base.targetsAddress                             = addresses->targets;
    base.sparseDataAllocatorAddress                 = addresses->sparseAllocator;
    base.materialIndexAddress                       = addresses->materialIndex;
    base.perMicromapGeometryGroupOffsetsAddress     = addresses->perMicromapGeoGroupOffsets;
    base.perMicromapGeometryGroupOffsetStartAddress = addresses->perMicromapGeoGroupOffsetStart;
    base.sourceTriangleGroupAddress                 = addresses->sourceTriangleGroup;
    base.groupInstanceOffsetsAddress                = addresses->groupInstanceOffsets;

    for(uint32_t fi = 0; fi < multiplier; fi++)
    {
      base.thisTarget = thisTarget++;
      *params++       = base;
    }
  }

  return (size_t)totalParams;
}

/* ======================================================================== */
/* ommlod_computeOmmBakeHistogram                                         */
/* ======================================================================== */

OMMLOD_API void ommlod_computeOmmBakeHistogram(uint32_t                       histogram[OMMLOD_BAKE_HISTOGRAM_SIZE],
                                               const ommlod_GpuOmmBakeParams* params,
                                               size_t                         paramsCount)
{
  if(!histogram)
    return;
  memset(histogram, 0, OMMLOD_BAKE_HISTOGRAM_SIZE * sizeof(uint32_t));
  if(!params)
    return;

  for(size_t i = 0; i < paramsCount; i++)
  {
    uint32_t level = params[i].subdivisionLevel;
    if(level < OMMLOD_BAKE_HISTOGRAM_SIZE)
      histogram[level]++;
  }
}

/* ======================================================================== */
/* ommlod_fillOmmBakeSourceData                                           */
/* ======================================================================== */

OMMLOD_API void ommlod_fillOmmBakeSourceData(uint32_t*       sourceTriangleGroupsOut,
                                             uint32_t*       materialIndicesOut,
                                             const uint32_t* sourceTriangleGroups,
                                             const uint32_t* sourceMaterialIndices,
                                             size_t          sourceTriangleCount)
{
  if(sourceTriangleGroupsOut && sourceTriangleGroups)
    memcpy(sourceTriangleGroupsOut, sourceTriangleGroups, sourceTriangleCount * sizeof(uint32_t));

  if(materialIndicesOut && sourceMaterialIndices)
    memcpy(materialIndicesOut, sourceMaterialIndices, sourceTriangleCount * sizeof(uint32_t));
}

}  // extern "C"
