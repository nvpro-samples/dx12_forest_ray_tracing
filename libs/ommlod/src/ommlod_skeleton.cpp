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
 * Bone-merge schedule for wind-animated skeletons (driven by the public
 * functions `ommlod_createBoneMergeSchedule` / `getBoneMergeSteps` /
 * `getBoneMergeFrozenArc` declared in `ommlod.h`).
 *
 * The output is a sequence of "merge a child bone into its parent"
 * decisions, sorted by increasing motion arc.  Greedy algorithm:
 *   1. Compute world transforms by walking the hierarchy from the roots.
 *   2. For each bone, compute its `pendingArc`: the largest
 *      "linearized motion arc" any of its already-merged-in children
 *      would still trace, given the current parent.  A bone without
 *      elements has pendingArc = FLT_MAX and is never picked, so only
 *      element-bearing bones are merged.
 *   3. Repeatedly pick the cheapest still-merge-able bone, transfer its
 *      element-bone list to its merge target, reparent its children and
 *      recompute their `pendingArc`s.
 *
 * The arc itself is `sum_b max_corner_distance(b, child_elements) *
 * b.maxAngle` summed over the chain from the child to the merge
 * target - that is, the bone's furthest swing radius weighted by its
 * configured max angle.
 *
 * `frozenArc` reported back to the caller is the root bone's pendingArc
 * after the full merge: the arc at which the entire skeleton collapses
 * into a single rigid body.
 *
 * Vector / matrix algebra comes from the private `ommlod_math.h`
 * (column-major `Mat4`, general cofactor `inverse` with an identity
 * fallback on near-singular input -- see the note there before changing
 * that fallback).
 */

#include "ommlod_internal.h"
#include "ommlod_math.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

using Vec3 = ommlod::math::vec3;
using ommlod::math::inverse;
using ommlod::math::length;
using ommlod::math::Mat4;
using ommlod::math::mat4FromFloats;
using ommlod::math::mat4Identity;
using ommlod::math::mul;
using ommlod::math::transformPoint;
using ommlod::math::translation;

/* ---- Per-bone working data for the merge algorithm ----------------------
 *
 * `originalParentIndex` is captured once at startup so the merge loop
 * can walk the original hierarchy independently from the live
 * `mergeTargetIndex`, which evolves as bones are merged together.
 * `mergedOriginalBones` accumulates the original bones that have been
 * folded into this slot so that re-evaluating `pendingArc` after a
 * merge can iterate over each original bone's elements rather than
 * re-walking the (now stale) parent chain.
 * `pendingArc = FLT_MAX` for empty bones is what makes the greedy
 * algorithm prefer to merge element-bearing bones first: an empty bone's
 * cost is infinite until at least one element-bearing bone gets folded
 * into it.
 */
struct BoneMergeInfo
{
  uint32_t originalParentIndex = ~0u;
  uint32_t mergeTargetIndex    = ~0u;
  Mat4     worldTransform;
  float    maxAngle   = 0.0f;
  float    pendingArc = FLT_MAX;

  std::vector<uint32_t> elements;      // attachment indices
  std::vector<Mat4>     elementWorld;  // element world transform
  std::vector<Mat4>     invElementWorld;

  bool                  hasAnyElements = false;
  std::vector<uint32_t> mergedOriginalBones;
};

/* ---- Arc computation ---------------------------------------------------- */

// Shape-aware linearized motion arc from childBoneIndex to ancestorBoneIndex.
// Sums over the chain: for each intermediate bone b on the path from child to
// ancestor, find the max distance from b's pivot to any AABB corner of the
// child's elements, and multiply by b's maxAngle.
static float computeLinearizedBoneArc(uint32_t                          childBoneIndex,
                                      uint32_t                          ancestorBoneIndex,
                                      const std::vector<BoneMergeInfo>& bones,
                                      const ommlod_ElementAttachment*   attachments)
{
  if(childBoneIndex >= bones.size())
    return FLT_MAX;

  float totalArc = 0.0f;

  for(uint32_t b = childBoneIndex; b != ancestorBoneIndex; b = bones[b].originalParentIndex)
  {
    Vec3 ancestorPivotWorld = translation(bones[b].worldTransform);

    float maxDistanceForThisBone = 0.0f;

    for(size_t ei = 0; ei < bones[childBoneIndex].elements.size(); ++ei)
    {
      const uint32_t                  attIdx       = bones[childBoneIndex].elements[ei];
      const ommlod_ElementAttachment& att          = attachments[attIdx];
      const Mat4&                     elemWorld    = bones[childBoneIndex].elementWorld[ei];
      const Mat4&                     invElemWorld = bones[childBoneIndex].invElementWorld[ei];

      // Transform ancestor pivot into element local space
      Vec3 pivotElem = transformPoint(invElemWorld, ancestorPivotWorld);

      // Furthest AABB corner (per-axis selection)
      Vec3 furthestElem;
      furthestElem.x = (std::abs(pivotElem.x - att.aabbMin[0]) > std::abs(pivotElem.x - att.aabbMax[0])) ? att.aabbMin[0] :
                                                                                                           att.aabbMax[0];
      furthestElem.y = (std::abs(pivotElem.y - att.aabbMin[1]) > std::abs(pivotElem.y - att.aabbMax[1])) ? att.aabbMin[1] :
                                                                                                           att.aabbMax[1];
      furthestElem.z = (std::abs(pivotElem.z - att.aabbMin[2]) > std::abs(pivotElem.z - att.aabbMax[2])) ? att.aabbMin[2] :
                                                                                                           att.aabbMax[2];

      Vec3  furthestWorld = transformPoint(elemWorld, furthestElem);
      float distance      = length(furthestWorld - ancestorPivotWorld);
      if(distance > maxDistanceForThisBone)
        maxDistanceForThisBone = distance;
    }

    totalArc += maxDistanceForThisBone * bones[b].maxAngle;
  }

  return totalArc;
}

// Pending arc: max arc over all original bones merged into boneIndex toward its merge target.
static void computePendingArcToTarget(uint32_t boneIndex, std::vector<BoneMergeInfo>& bones, const ommlod_ElementAttachment* attachments)
{
  const uint32_t targetIndex = bones[boneIndex].mergeTargetIndex;

  float maxArc;
  if(!bones[boneIndex].hasAnyElements)
  {
    maxArc = FLT_MAX;
  }
  else
  {
    maxArc = 0.0f;
    for(uint32_t originalBone : bones[boneIndex].mergedOriginalBones)
    {
      if(!bones[originalBone].elements.empty())
      {
        maxArc = std::max(maxArc, computeLinearizedBoneArc(originalBone, targetIndex, bones, attachments));
      }
    }
  }

  bones[boneIndex].pendingArc = maxArc;
}

}  // namespace

/* ---- Opaque handle ------------------------------------------------------ */

struct ommlod_BoneMergeSchedule
{
  std::vector<ommlod_BoneMergeStep> steps;
  uint32_t                          initialElementBoneCount;
  float                             frozenArc;
};

/* ---- API implementation ------------------------------------------------- */

extern "C" {

/* Body of ommlod_createBoneMergeSchedule; may throw std::bad_alloc, which the
   entry point turns into a NULL return. */
static struct ommlod_BoneMergeSchedule* createBoneMergeScheduleUnchecked(const struct ommlod_SkeletonDesc* skeleton,
                                                                         const struct ommlod_ElementAttachment* attachments,
                                                                         size_t attachmentCount,
                                                                         float  windInfluence)
{
  // Bone indices are uint32_t, and ~0u marks a root.
  if(!skeleton || !skeleton->bones || skeleton->boneCount == 0 || skeleton->boneCount >= UINT32_MAX)
    return nullptr;
  if(!attachments && attachmentCount > 0)
    return nullptr;

  const uint32_t boneCount = static_cast<uint32_t>(skeleton->boneCount);
  if(skeleton->rootIndex >= boneCount)
    return nullptr;

  // Every chain must reach a root (~0u) through valid bones within boneCount steps; the arc walk below indexes it unchecked.
  for(uint32_t bi = 0; bi < boneCount; ++bi)
  {
    uint32_t cur   = bi;
    uint32_t steps = 0;
    while(cur != ~0u)
    {
      if(cur >= boneCount || ++steps > boneCount)
        return nullptr;
      cur = skeleton->bones[cur].parentIndex;
    }
  }

  // 1) Build per-bone info: collect element attachments.
  std::vector<BoneMergeInfo> bones(boneCount);

  for(size_t ai = 0; ai < attachmentCount; ++ai)
  {
    uint32_t bi = attachments[ai].boneIndex;
    // An invalid boneIndex returns NULL; clamping it would give wrong
    // motion-aware LODs the caller cannot detect.
    if(bi >= boneCount)
      return nullptr;
    bones[bi].elements.push_back(static_cast<uint32_t>(ai));
  }

  // 2) Initialize hierarchy and merge targets
  for(uint32_t bi = 0; bi < boneCount; ++bi)
  {
    bones[bi].hasAnyElements      = !bones[bi].elements.empty();
    bones[bi].originalParentIndex = skeleton->bones[bi].parentIndex;
    bones[bi].mergeTargetIndex    = skeleton->bones[bi].parentIndex;
    bones[bi].mergedOriginalBones.clear();
    bones[bi].mergedOriginalBones.push_back(bi);
  }

  // 3) Compute world transforms by walking the hierarchy from roots.
  for(uint32_t bi = 0; bi < boneCount; ++bi)
    bones[bi].worldTransform = mat4Identity();

  // Stack-based DFS; the inner `for(child)` loop is a linear search, so
  // this is O(N^2) overall, which is fine for the tens-to-hundreds of
  // bones a plant skeleton has.
  std::vector<uint32_t> stack;
  stack.reserve(boneCount);
  for(uint32_t bi = 0; bi < boneCount; ++bi)
  {
    if(skeleton->bones[bi].parentIndex == ~0u)
    {
      bones[bi].worldTransform = mat4FromFloats(skeleton->bones[bi].transform);
      stack.push_back(bi);
    }
  }

  while(!stack.empty())
  {
    uint32_t b = stack.back();
    stack.pop_back();
    for(uint32_t child = 0; child < boneCount; ++child)
    {
      if(skeleton->bones[child].parentIndex == b)
      {
        bones[child].worldTransform = mul(bones[b].worldTransform, mat4FromFloats(skeleton->bones[child].transform));
        stack.push_back(child);
      }
    }
  }

  // 4) Combine per-bone wind amplitudes into a single max-angle value
  // used by the arc estimator.  swayAmplitudeB is intentionally NOT
  // weighted by `windInfluence`: it captures motion that survives even
  // at very low wind (e.g. residual oscillation), so it should still
  // contribute the same amount when the wind goes to zero.
  for(uint32_t bi = 0; bi < boneCount; ++bi)
  {
    const ommlod_BoneDesc& bd = skeleton->bones[bi];
    bones[bi].maxAngle = bd.leanAmplitude * windInfluence + bd.swayAmplitudeA * windInfluence + bd.swayAmplitudeB;
  }

  // 5) Precompute per-element world and inverse-world transforms
  for(uint32_t bi = 0; bi < boneCount; ++bi)
  {
    const size_t numElems = bones[bi].elements.size();
    bones[bi].elementWorld.resize(numElems);
    bones[bi].invElementWorld.resize(numElems);
    for(size_t ei = 0; ei < numElems; ++ei)
    {
      const uint32_t attIdx         = bones[bi].elements[ei];
      Mat4           elemW          = mat4FromFloats(attachments[attIdx].transform);
      bones[bi].elementWorld[ei]    = elemW;
      bones[bi].invElementWorld[ei] = inverse(elemW);
    }
  }

  // 6) Initialize pending merge cost per bone
  for(uint32_t bi = 0; bi < boneCount; ++bi)
  {
    computePendingArcToTarget(bi, bones, attachments);
  }

  // Count bones with elements
  uint32_t elementBoneCount = 0;
  for(uint32_t bi = 0; bi < boneCount; ++bi)
  {
    if(!bones[bi].elements.empty())
      elementBoneCount++;
  }

  // 7) Greedy merge loop.  At most `boneCount - 1` merges are possible
  // (everything ultimately collapses into the root bone).  Each
  // iteration picks the cheapest still-merge-able bone, transfers its
  // element list to its merge target, then reparents children of the
  // merged bone to that same target so subsequent iterations see a
  // fresh hierarchy without the merged node.
  std::vector<ommlod_BoneMergeStep> steps;
  const uint32_t                    initialElementBoneCount = elementBoneCount;

  for(uint32_t iter = 0; iter < boneCount - 1; ++iter)
  {
    float    smallestArc = FLT_MAX;
    uint32_t toMerge     = ~0u;
    uint32_t replacement = ~0u;

    for(uint32_t bi = 0; bi < boneCount; ++bi)
    {
      const uint32_t pi = bones[bi].mergeTargetIndex;
      if(pi != ~0u)
      {
        const float candidate = bones[bi].pendingArc;
        if(candidate < smallestArc)
        {
          smallestArc = candidate;
          toMerge     = bi;
          replacement = pi;
        }
      }
    }

    if(toMerge == ~0u)
      break;

    // Update merged element count
    if(bones[toMerge].hasAnyElements && bones[replacement].hasAnyElements)
      elementBoneCount--;

    // Detach the merged bone
    bones[toMerge].mergeTargetIndex = ~0u;

    // Transfer merged-original list to the replacement
    bones[replacement].hasAnyElements |= bones[toMerge].hasAnyElements;
    {
      auto&       dst = bones[replacement].mergedOriginalBones;
      const auto& src = bones[toMerge].mergedOriginalBones;
      dst.insert(dst.end(), src.begin(), src.end());
    }

    // Recompute pending arc for replacement
    computePendingArcToTarget(replacement, bones, attachments);

    // Reparent children of merged bone to replacement
    for(uint32_t bi = 0; bi < boneCount; ++bi)
    {
      if(bones[bi].mergeTargetIndex == toMerge)
      {
        bones[bi].mergeTargetIndex = replacement;
        computePendingArcToTarget(bi, bones, attachments);
      }
    }

    ommlod_BoneMergeStep step;
    step.arcLength        = smallestArc;
    step.mergedBone       = toMerge;
    step.elementBoneCount = elementBoneCount;
    steps.push_back(step);
  }

  // Build result
  ommlod_BoneMergeSchedule* schedule = new ommlod_BoneMergeSchedule();
  schedule->steps                    = std::move(steps);
  schedule->initialElementBoneCount  = initialElementBoneCount;
  schedule->frozenArc                = bones[skeleton->rootIndex].pendingArc;

  return schedule;
}

OMMLOD_API struct ommlod_BoneMergeSchedule* ommlod_createBoneMergeSchedule(const struct ommlod_SkeletonDesc* skeleton,
                                                                           const struct ommlod_ElementAttachment* attachments,
                                                                           size_t attachmentCount,
                                                                           float  windInfluence)
{
  try
  {
    return createBoneMergeScheduleUnchecked(skeleton, attachments, attachmentCount, windInfluence);
  }
  catch(...)
  {
    return nullptr;
  }
}

OMMLOD_API void ommlod_destroyBoneMergeSchedule(struct ommlod_BoneMergeSchedule* schedule)
{
  delete schedule;
}

OMMLOD_API size_t ommlod_getBoneMergeStepCount(const struct ommlod_BoneMergeSchedule* schedule)
{
  if(!schedule)
    return 0;
  return schedule->steps.size();
}

OMMLOD_API size_t ommlod_getBoneMergeSteps(const struct ommlod_BoneMergeSchedule* schedule, struct ommlod_BoneMergeStep* steps, size_t count)
{
  if(!schedule || !steps || count == 0)
    return 0;
  const size_t toWrite = std::min(count, schedule->steps.size());
  std::memcpy(steps, schedule->steps.data(), toWrite * sizeof(ommlod_BoneMergeStep));
  return toWrite;
}

OMMLOD_API uint32_t ommlod_getBoneMergeInitialElementBoneCount(const struct ommlod_BoneMergeSchedule* schedule)
{
  if(!schedule)
    return 0;
  return schedule->initialElementBoneCount;
}

OMMLOD_API float ommlod_getBoneMergeFrozenArc(const struct ommlod_BoneMergeSchedule* schedule)
{
  if(!schedule)
    return 0.0f;
  return schedule->frozenArc;
}

}  // extern "C"
