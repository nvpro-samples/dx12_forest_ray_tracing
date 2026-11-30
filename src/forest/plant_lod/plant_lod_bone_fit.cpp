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

// plant_lod/plant_lod_bone_fit.cpp --- bone animation fitting for plant
// LOD skeletons.  In-repo baker TU.
//
// Responsibilities:
//   - computeBoneAnimationParams : initialize swayA/swayB/lean amplitudes
//     from the LOD-0 skeleton topology (bone depth, leaf bones) and the plant
//     type's rigidity (called once during createForest, before
//     bakePlantLods).  Output amplitudes feed both the LOD-0 wind shader and
//     the per-LOD fits below.
//   - fitLodBoneAnimationFromElements : per-LOD least-squares fit of the
//     simplified-skeleton wind response parameters so the degraded skeleton
//     matches LOD-0 motion.  Solved via non-negative least squares (NNLS)
//     using a Lawson-Hanson active-set method.
//
// All heavy linear algebra uses Eigen. Independent per-plant work is
// distributed across explicit std::thread workers.

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <limits>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <Eigen/Core>
#include <Eigen/QR>
#include "../forest_generator.hpp"
#include "plant_lod_internal.hpp"

namespace plant_lod {

// Reads plants via the non-owning span in `in` and returns per-plant per-bone
// amplitudes by value.  The caller (forest_generator.cpp) applies them back
// onto plant.skeletons[0].bones.  The output for a bone depends only on its
// depth / leaf-ness in skeletons[0] and on the plant type's rigidity, so a
// single pass suffices.
ComputeBoneAnimationParamsOutput computeBoneAnimationParams(const ComputeBoneAnimationParamsInput& in)
{
  ComputeBoneAnimationParamsOutput out;
  out.perPlantBoneAmplitudes.resize(in.plants.size());

  parallelForDynamic(in.plants.size(), static_cast<size_t>(std::thread::hardware_concurrency()), [&](size_t ti) {
    const forestgen::Plant&    plant = in.plants[ti];
    const AnimationProperties& props = in.animationPropertiesByPlantType[plant.type];

    const Skeleton& baseSkel  = plant.skeletons[0];
    const uint32_t  baseCount = uint32_t(baseSkel.bones.size());
    auto&           outPlant  = out.perPlantBoneAmplitudes[ti];
    outPlant.assign(baseCount, BoneAmplitudes{});

    // Depth of every bone, plus the depth of the deepest one. Flexibility is
    // driven by depth / maxDepth so shallow skeletons span the same stiff-to-
    // flexible range as deep ones.
    std::vector<uint32_t> boneDepths(baseCount, 0u);
    uint32_t              plantMaxDepth = 0;
    for(uint32_t bi = 0; bi < baseCount; ++bi)
    {
      uint32_t parentIndex = baseSkel.bones[bi].parentIndex;
      while(parentIndex != ~0u)
      {
        boneDepths[bi]++;
        parentIndex = baseSkel.bones[parentIndex].parentIndex;
      }
      plantMaxDepth = std::max(plantMaxDepth, boneDepths[bi]);
    }

    for(uint32_t bi = 0; bi < baseCount; ++bi)
    {
      const Bone& bone = baseSkel.bones[bi];

      const uint32_t depth = boneDepths[bi];
      // 0 at the trunk, 1 at the deepest bone of this plant.
      const float relDepth = (plantMaxDepth == 0) ? 1.f : float(depth) / float(plantMaxDepth);

      const bool isLeaf = bone.childrenIndices.empty();

      float maxAmplitude = 0;
      if(depth == 0)
      {
        // TRUNK: Very slow
        maxAmplitude = 0.04f;  // Max trunk sway
      }
      else if(isLeaf)
      {
        // LEAVES: Faster
        maxAmplitude = 0.15f;  // Max leaf sway
      }
      else
      {
        // BRANCHES: Scale with relative depth
        maxAmplitude = 0.06f + relDepth * 0.04f;
      }

      // Apply rigidity (reduces amplitude)
      const float rigidity = isLeaf ? props.leafRigidity : props.branchRigidity;
      maxAmplitude *= (1.0f - rigidity * 0.5f);

      // Base amplitude B: the LOD bake counts it as wind-independent motion; the
      // renderer adds it to A and scales both by the wind.
      float baseAmplitude = 0.f;
      if(isLeaf)
        baseAmplitude = maxAmplitude * 0.15f;  // Leaves always have ~15% of max amplitude
      else if(depth > 0)
        baseAmplitude = maxAmplitude * 0.05f;  // Small branches have ~5%
      // Trunk has no base movement

      BoneAmplitudes& amp     = outPlant[bi];
      amp.swayAngleAmplitudeB = baseAmplitude;
      amp.swayAngleAmplitudeA = (maxAmplitude - baseAmplitude);

      // Lean angle based on wind strength
      if(depth == 0)
        amp.leanAngleAmplitude = 0.04f;
      else if(isLeaf)
        amp.leanAngleAmplitude = 0.12f;
      else
      {
        amp.leanAngleAmplitude = (0.05f + relDepth * 0.04f);
      }
    }
  });

  return out;
}

// Non-negative least squares: min ||A x - b||_2 subject to x >= 0, by the
// Lawson-Hanson active-set method (same class as SciPy/NETLIB nnls).  Finds the
// global optimum of the convex problem and stays reliable when columns of A are
// nearly collinear, which is common for skeleton chains.
static Eigen::VectorXd solveNnlsLawsonHansonActiveSet(const Eigen::MatrixXd& A, const Eigen::VectorXd& b)
{
  const int32_t m = static_cast<int32_t>(A.rows());
  const int32_t n = static_cast<int32_t>(A.cols());
  if(n == 0)
    return Eigen::VectorXd();
  if(m == 0)
    return Eigen::VectorXd::Zero(n);

  Eigen::VectorXd x = Eigen::VectorXd::Zero(n);

  // Optimality tolerance on the dual w_i = A_i^T (b - A x): its rounding error
  // scales with |A_i| |b| (lsqnonneg-style, per column so that columns of very
  // different scale are judged alike).  Primal feasibility is a plain sign test.
  const Eigen::VectorXd tolW =
      (10.0 * std::numeric_limits<double>::epsilon() * double(std::max(m, n)) * b.norm()) * A.colwise().norm().transpose();

  // Passive set: indices currently allowed to be nonzero (subset of columns).
  std::vector<int32_t> passive;
  std::vector<char>    inPassive(n, 0);

  const int32_t maxOuter = 3 * n + 64;
  for(int32_t outer = 0; outer < maxOuter; ++outer)
  {
    const Eigen::VectorXd residual = b - A * x;
    const Eigen::VectorXd w        = A.transpose() * residual;

    int32_t bestIdx = -1;
    double  bestW   = 0.0;
    for(int32_t i = 0; i < n; ++i)
    {
      // KKT on lower bound x>=0: only indices at the bound can have positive dual (want to enter).
      if(!inPassive[i] && w[i] > tolW[i] && w[i] > bestW)
      {
        bestW   = w[i];
        bestIdx = i;
      }
    }
    if(bestIdx < 0)
      break;

    passive.push_back(bestIdx);
    inPassive[bestIdx] = 1;

    const int32_t maxInner = 3 * n + 64;
    for(int32_t inner = 0; inner < maxInner; ++inner)
    {
      if(passive.empty())
        break;

      const int32_t   p = static_cast<int32_t>(passive.size());
      Eigen::MatrixXd Ap(m, p);
      for(int32_t c = 0; c < p; ++c)
        Ap.col(c) = A.col(passive[c]);

      Eigen::VectorXd zP = Ap.colPivHouseholderQr().solve(b);

      bool feasible = true;
      for(int32_t c = 0; c < p; ++c)
      {
        if(zP[c] < 0.0)
        {
          feasible = false;
          break;
        }
      }

      if(feasible)
      {
        for(int32_t c = 0; c < p; ++c)
          x[passive[c]] = zP[c];
        // Drop exact zeros from the passive set so the next outer iteration can read their dual w.
        std::vector<int32_t> newPassive;
        for(int32_t j : passive)
        {
          if(x[j] > 0.0)
            newPassive.push_back(j);
          else
          {
            x[j]         = 0.0;
            inPassive[j] = 0;
          }
        }
        passive.swap(newPassive);
        break;
      }

      // Largest step in [0,1] from x toward zP that keeps x + alpha(zP-x) >= 0 on
      // passive coords; the coordinate that limits the step lands exactly on zero.
      double  alpha    = 1.0;
      int32_t limitIdx = -1;
      for(int32_t c = 0; c < p; ++c)
      {
        const int32_t j  = passive[c];
        const double  zj = zP[c];
        const double  xj = x[j];
        if(zj < 0.0)
        {
          const double t = xj / (xj - zj);
          if(t < alpha)
          {
            alpha    = t;
            limitIdx = j;
          }
        }
      }

      for(int32_t c = 0; c < p; ++c)
      {
        const int32_t j = passive[c];
        x[j] += alpha * (zP[c] - x[j]);
      }
      if(limitIdx >= 0)
        x[limitIdx] = 0.0;

      // Drop passive indices that hit zero (move back to active set at bound).
      std::vector<int32_t> newPassive;
      newPassive.reserve(passive.size());
      for(int32_t j : passive)
      {
        if(x[j] <= 0.0)
        {
          x[j]         = 0.0;
          inPassive[j] = 0;
        }
        else
          newPassive.push_back(j);
      }
      passive.swap(newPassive);
    }
  }

  x = x.cwiseMax(0.0);
  for(int32_t i = 0; i < n; ++i)
  {
    if(!(x[i] == x[i]))
      x[i] = 0.0;
  }
  return x;
}

namespace {

// Pivot of every bone in skeleton space (the translation column of its world
// transform, w = 1), obtained by composing the local transforms from the
// roots down.
std::vector<glm::vec4> computeBoneWorldPositions(const forestgen::Skeleton& skeleton)
{
  const uint32_t         boneCount = (uint32_t)skeleton.bones.size();
  std::vector<glm::mat4> worldTransforms(boneCount, glm::mat4(1.f));

  std::vector<uint32_t> roots;
  roots.reserve(boneCount);
  for(uint32_t bi = 0; bi < boneCount; ++bi)
  {
    if(skeleton.bones[bi].parentIndex == ~0u)
      roots.push_back(bi);
  }

  std::vector<uint32_t> stack;
  stack.reserve(boneCount);
  for(uint32_t r : roots)
  {
    worldTransforms[r] = skeleton.bones[r].transform;
    stack.push_back(r);
    while(!stack.empty())
    {
      uint32_t b = stack.back();
      stack.pop_back();
      for(uint32_t child : skeleton.bones[b].childrenIndices)
      {
        worldTransforms[child] = worldTransforms[b] * skeleton.bones[child].transform;
        stack.push_back(child);
      }
    }
  }

  std::vector<glm::vec4> positions(boneCount);
  for(uint32_t bi = 0; bi < boneCount; ++bi)
    positions[bi] = worldTransforms[bi][3];
  return positions;
}

// Per-element NNLS equation row used by fitLodBoneAnimationFromElements.
struct ElementEquationData
{
  uint32_t originalBone;
  uint32_t lodBone;
  double   triangleAreaWeight;  // total triangle area in plant space
  std::unordered_map<uint32_t, double> maxDistanceToBone;  // precomputed max distances from element to each ancestor bone pivot (key: original bone index)
};

// Per-element NNLS solve used by fitLodBoneAnimationFromElements: one row per kept element,
// rows weighted by sqrt(triangle area) so the least-squares fit is area-proportional.
// Distances to every relevant ancestor bone pivot are precomputed in `elementData` so the
// inner loop is hash-lookup-only (no per-vertex distance recompute).
template <class GetBoneAngleFn>
Eigen::VectorXd solveAnglesForExponentPerLodElements(bool                                    correlated,
                                                     GetBoneAngleFn                          getBoneAngleFunc,
                                                     uint32_t                                lodCount,
                                                     const Skeleton&                         lodSkel,
                                                     const Skeleton&                         baseSkel,
                                                     const std::vector<ElementEquationData>& elementData)
{
  const uint32_t equationCount = uint32_t(elementData.size());

  Eigen::MatrixXd A = Eigen::MatrixXd::Zero(equationCount, lodCount);
  Eigen::VectorXd b = Eigen::VectorXd::Zero(equationCount);

  // correlated motion fits STD, uncorrelated motion fits VAR.
  const float exponent = correlated ? 1.f : 2.f;

  // Generate equation for each element
  for(uint32_t eq = 0; eq < equationCount; ++eq)
  {
    const ElementEquationData& data = elementData[eq];
    const double weight = std::sqrt(data.triangleAreaWeight);  // Apply sqrt for proper weighting in least squares

    // Compute motion arc in original skeleton
    // Sum over all ancestors in original skeleton: maxDistance * angle
    // Use precomputed maximum distances
    double originalArc = 0.0;
    for(uint32_t curB = data.originalBone; curB != ~0u; curB = baseSkel.bones[curB].parentIndex)
    {
      // Look up precomputed distance
      auto it = data.maxDistanceToBone.find(curB);
      assert(it != data.maxDistanceToBone.end());  // Should always exist since we precomputed all ancestors
      const double dist = it->second;

      float maxAngle = getBoneAngleFunc(curB);
      originalArc += pow(dist * maxAngle, exponent);
    }

    // Set RHS: original arc, weighted
    b(int32_t(eq)) = originalArc * weight;

    // Compute motion arc in LOD skeleton
    // Sum over all ancestors in LOD skeleton: maxDistance * angle (to be solved)
    // We need to trace from the element's original bone up through the LOD skeleton hierarchy

    // The LOD bone that represents this element's original bone
    uint32_t lodBone = data.lodBone;

    // Add contributions from LOD skeleton ancestors
    // For each LOD ancestor, we accumulate distance * angle
    for(uint32_t curLod = lodBone; curLod != ~0u; curLod = lodSkel.bones[curLod].parentIndex)
    {
      // Use the representative original bone index for this LOD bone
      const uint32_t repOriginal = lodSkel.bones[curLod].originalIndex;

      // Look up precomputed distance to the representative original bone's pivot
      auto it = data.maxDistanceToBone.find(repOriginal);
      assert(it != data.maxDistanceToBone.end());  // Should always exist since repOriginal is an ancestor in the original skeleton
      const double dist = it->second;

      // Coefficient for this LOD bone's angle
      A(int32_t(eq), int32_t(curLod)) = pow(dist, exponent) * weight;
    }
  }

  // Solve NNLS (Lawson-Hanson active set).
  Eigen::VectorXd x = solveNnlsLawsonHansonActiveSet(A, b);

  Eigen::VectorXd angles(lodCount);
  for(uint32_t i = 0; i < lodCount; ++i)
  {
    double angle = x(int32_t(i));
    // `!(angle >= 0.0)` already rejects NaN; +inf passes it, hence the isinf.
    if(!(angle >= 0.0) || std::isinf(angle))
      angle = 0.0;
    else
      angle = pow(angle, 1.0 / exponent);
    angles(int32_t(i)) = angle;
  }
  return angles;
}

}  // namespace

void fitLodBoneAnimationFromElements(uint32_t lod, forestgen::Plant& plant, forestgen::Forest& forest, size_t threadCount)
{
  assert(lod < PLANT_LODS);

  Skeleton&      lodSkel  = plant.skeletons[lod];
  const uint32_t lodCount = uint32_t(lodSkel.bones.size());
  if(lodCount == 0)
    return;

  const Skeleton& baseSkel  = plant.skeletons[0];
  const uint32_t  baseCount = uint32_t(baseSkel.bones.size());

  // Map original bones (lod 0) to the bone that represents them in this LOD
  std::vector<uint32_t> originalToLod(baseCount, ~0u);
  for(uint32_t bi = 0; bi < lodCount; ++bi)
  {
    for(uint32_t obi : lodSkel.bones[bi].mergedOriginalIndices)
    {
      originalToLod[obi] = bi;
    }
  }

  // Base skeleton bone pivots, brought into plant space
  const std::vector<glm::vec4> basePivots = computeBoneWorldPositions(baseSkel);

  std::vector<glm::vec3> basePos(baseCount, glm::vec3(0.f));
  for(uint32_t i = 0; i < baseCount; ++i)
  {
    basePos[i] = glm::vec3(plant.transform * basePivots[i]);
  }

  std::vector<ElementEquationData> elementData;
  double                           totalArea = 0.0;

  // Gather data for each element.
  //
  // Every element is independent here, and the per-element cost is dominated by
  // the vertex-to-bone-pivot distance sweep, so the gather runs in parallel over
  // a pre-sized slot array.  The compaction below then walks the slots in source
  // order, which keeps both `elementData`'s order and the `totalArea` summation
  // order deterministic.
  {
    PLANT_LOD_PROF_SCOPE(pplFitGather);
    const std::vector<uint32_t>&     sourceElements = plant.lods[0].elementIndices;
    std::vector<ElementEquationData> elementSlots(sourceElements.size());
    std::vector<uint8_t>             elementKept(sourceElements.size(), 0);

    parallelForDynamic(sourceElements.size(), threadCount, [&](size_t slot) {
      const uint32_t      ei      = sourceElements[slot];
      const PlantElement& element = forest.elements[ei];
      if(element.geometryIndex[0] == ~0u || element.boneWeights.empty())
        return;

      const uint32_t originalBone = element.boneWeights[0].boneIndex;
      if(originalBone >= baseCount)
        return;

      const uint32_t lodBone = originalToLod[originalBone];
      if(lodBone == ~0u || lodBone >= lodCount)
        return;

      const PlantElementGeometry& geometry     = forest.geometries[element.geometryIndex[0]];
      const glm::mat4             elementWorld = plant.transform * element.transform;

      // Transform all vertices to world space
      std::vector<glm::vec3> vertexWorldPos(geometry.vertices.size());
      for(size_t vi = 0; vi < geometry.vertices.size(); ++vi)
      {
        vertexWorldPos[vi] = glm::vec3(elementWorld * glm::vec4(geometry.vertices[vi].position, 1.0f));
      }

      // Compute total triangle area in plant space
      double elementArea = 0.0;
      for(const glm::uvec3& tri : geometry.triangles)
      {
        const glm::vec3& v0 = vertexWorldPos[tri.x];
        const glm::vec3& v1 = vertexWorldPos[tri.y];
        const glm::vec3& v2 = vertexWorldPos[tri.z];

        const glm::vec3 edge1   = v1 - v0;
        const glm::vec3 edge2   = v2 - v0;
        const double    triArea = 0.5 * double(glm::length(glm::cross(edge1, edge2)));
        elementArea += triArea;
      }

      // Precompute maximum distances from element vertices to bone pivots we'll need:
      // 1. All ancestors of the element's original bone (for original skeleton arc)
      // 2. All representative original bones of LOD ancestors (for LOD skeleton arc)
      std::unordered_map<uint32_t, double> maxDistanceToBone;

      // Collect all bone indices we need distances to
      std::unordered_set<uint32_t> bonesToCompute;

      // Add all ancestors of original bone
      for(uint32_t curB = originalBone; curB != ~0u; curB = baseSkel.bones[curB].parentIndex)
      {
        bonesToCompute.insert(curB);
      }

      // Add all representative original bones of LOD ancestors
      for(uint32_t curLod = lodBone; curLod != ~0u; curLod = lodSkel.bones[curLod].parentIndex)
      {
        bonesToCompute.insert(lodSkel.bones[curLod].originalIndex);
      }

      // Compute max distances for all collected bones
      for(uint32_t boneIdx : bonesToCompute)
      {
        const glm::vec3 bonePivot = basePos[boneIdx];
        double          maxDist   = 0.0;
        for(const glm::vec3& worldVertex : vertexWorldPos)
        {
          const double dist = double(glm::length(worldVertex - bonePivot));
          maxDist           = std::max(maxDist, dist);
        }
        maxDistanceToBone[boneIdx] = maxDist;
      }

      // Check if element has meaningful geometry (using distance to its own bone)
      const double maxDistance = maxDistanceToBone[originalBone];
      if(elementArea < 1e-10 || maxDistance < 1e-6)
        return;

      ElementEquationData& data = elementSlots[slot];
      data.originalBone         = originalBone;
      data.lodBone              = lodBone;
      data.triangleAreaWeight   = elementArea;
      data.maxDistanceToBone    = std::move(maxDistanceToBone);
      elementKept[slot]         = 1;
    });

    elementData.reserve(sourceElements.size());
    for(size_t slot = 0; slot < elementSlots.size(); ++slot)
    {
      if(!elementKept[slot])
        continue;
      totalArea += elementSlots[slot].triangleAreaWeight;
      elementData.push_back(std::move(elementSlots[slot]));
    }
  }

  if(elementData.empty())
    return;

  // Normalize weights by total area for numerical stability
  for(auto& data : elementData)
  {
    data.triangleAreaWeight /= totalArea;
  }

  PLANT_LOD_PROF_SCOPE(pplFitSolve);

  // Solve for each motion type.  The three fits share only read-only inputs, and
  // each is a dense NNLS over an (elements x lodBones) system, so run them
  // concurrently rather than back to back.
  Eigen::VectorXd maxLeanAngle, maxSwayAngleA, maxSwayAngleB;

  parallelForDynamic(3, std::min<size_t>(3, std::max<size_t>(1, threadCount)), [&](size_t motion) {
    switch(motion)
    {
      case 0:
        maxLeanAngle = solveAnglesForExponentPerLodElements(
            /*correlated=*/true, [&](uint32_t bi) { return baseSkel.bones[bi].leanAngleAmplitude; }, lodCount, lodSkel,
            baseSkel, elementData);
        break;
      case 1:
        maxSwayAngleA = solveAnglesForExponentPerLodElements(
            /*correlated=*/false, [&](uint32_t bi) { return baseSkel.bones[bi].swayAngleAmplitudeA; }, lodCount,
            lodSkel, baseSkel, elementData);
        break;
      default:
        maxSwayAngleB = solveAnglesForExponentPerLodElements(
            /*correlated=*/false, [&](uint32_t bi) { return baseSkel.bones[bi].swayAngleAmplitudeB; }, lodCount,
            lodSkel, baseSkel, elementData);
        break;
    }
  });

  // Convert angles to bone parameters
  for(uint32_t i = 0; i < lodCount; ++i)
  {
    lodSkel.bones[i].leanAngleAmplitude  = (float)maxLeanAngle(i);
    lodSkel.bones[i].swayAngleAmplitudeA = (float)maxSwayAngleA(i);
    lodSkel.bones[i].swayAngleAmplitudeB = (float)maxSwayAngleB(i);
  }
}

}  // namespace plant_lod
