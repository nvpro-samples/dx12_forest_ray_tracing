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

// plant_lod/plant_lod_bake.cpp --- per-plant LOD instance creation and the
// forest-wide LOD baking orchestrator.  In-repo baker component, called from
// forest_generator.cpp.
//
// Responsibilities:
//   - LOD error conversions (geometricErrorToDistance,
//     motionErrorToGeometricError, motionErrorToDistance,
//     motionSkipErrorToDistance): pixel-space -> object-space conversions
//     wired on forest_lod_config.h.  These set the per-LOD activation
//     distances used by the runtime LOD selection in
//     forest_2_update_groups / forest_3_register_plants.
//   - populateMergeTargetIndices: propagate a bone's mergeTargetIndex to
//     every already-merged source bone, so bone attachment stays valid across
//     LODs (a bone that was merged in LOD-N must remap to whatever target the
//     parent eventually merges into in LOD-(N+1), transitively).
//   - createInstancesLods: the per-family orchestrator --- a thin driver
//     over a LodBakeContext that fans out across seven phase helpers
//     (initPerPlantContext, searchOptimalSmallWorldError, writeMemoryEstimate,
//     commitSimplifiedOmmGeometries, buildOmmGeometriesAndAssignLod1,
//     buildPerPlantLods, destroySimplifiers).  The cost model lives in
//     LodSolver::solve; phase 2 bisects the small-world error space with it
//     and keeps the candidate with the lowest estimated memory footprint.
//     plant_lod_omm_proxy.cpp and plant_lod_bone_fit.cpp provide the shared
//     OMM / animation helpers.
//   - bakePlantLods: partition the forest into plant families via DSU on
//     shared geometry, then call createInstancesLods on each family in
//     parallel.  Public API called from loadOrBuildForestAssets
//     (forest_generator.cpp).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#include <ommlod.h>

#include "../forest_generator.hpp"
#include "../forest_lod_config.h"
#include "nvutils/logger.hpp"
#include "plant_lod_internal.hpp"

namespace plant_lod {

#if PLANT_LOD_PROFILE
BakeProfileCounters g_bakeProfile;
#endif

// `using namespace forestgen;` is intentionally absent: every Forest / Plant /
// ForestCreateInfo / PlantType reference is qualified so the read/write
// boundary between baker (plant_lod) and app (forestgen) stays grep-able.

static float geometricErrorToDistance(float ommError, float simplificationError, float plantScale, const forestgen::ForestCreateInfo& info)
{
  const float factor = getLodDistanceFactor(info.lodGeoErrorInPixels, info.referenceViewportHeightInPixels);
  return std::max(ommError, simplificationError) * plantScale * factor;
}

static float motionErrorToGeometricError(float arcLength, const forestgen::ForestCreateInfo& info)
{
  const float geoFactor  = getLodDistanceFactor(info.lodGeoErrorInPixels, info.referenceViewportHeightInPixels);
  const float animFactor = getLodDistanceFactor(info.lodAnimationErrorInPixels, info.referenceViewportHeightInPixels);
  return arcLength * animFactor / geoFactor;
}

static float motionErrorToDistance(float arcLength, float plantScale, const forestgen::ForestCreateInfo& info)
{
  const float factor = getLodDistanceFactor(info.lodAnimationErrorInPixels, info.referenceViewportHeightInPixels);
  return arcLength * plantScale * factor;
}

static float motionSkipErrorToDistance(float arcLength, float plantScale, const forestgen::ForestCreateInfo& info)
{
  const float factor = getLodDistanceFactor(info.lodAnimationSkipErrorInPixels, info.referenceViewportHeightInPixels);
  return arcLength * plantScale * factor;
}

// Elements without a bone weight and out-of-range bones use bone 0.
static uint32_t elementBoneIndex(const PlantElement& element, size_t boneCount)
{
  const uint32_t boneIndex = element.boneWeights.empty() ? 0u : element.boneWeights[0].boneIndex;
  return boneIndex < boneCount ? boneIndex : 0u;
}

static void populateMergeTargetIndices(uint32_t lod, uint32_t index, forestgen::Forest& forest)
{
  assert(lod < PLANT_LODS - 1);

  forestgen::Plant& plant = forest.uniquePlants[index];

  // init mapping from the original bones to the next LOD bones
  std::vector<uint32_t> boneMap(plant.skeletons[0].bones.size(), ~0u);
  for(uint32_t bi = 0; bi < plant.skeletons[lod + 1].bones.size(); bi++)
  {
    for(auto obi : plant.skeletons[lod + 1].bones[bi].mergedOriginalIndices)
    {
      boneMap[obi] = bi;
    }
  }

  // setup the merge target index for the bones in this LOD to the next LOD
  for(uint32_t bi = 0; bi < plant.skeletons[lod].bones.size(); bi++)
  {
    auto& bone = plant.skeletons[lod].bones[bi];

    uint32_t obi = bi;
    if(!bone.mergedOriginalIndices.empty())
      obi = bone.mergedOriginalIndices.front();

    bone.mergeTargetIndex = boneMap[obi];
  }

  // Init the bone merge target index for the elements in this LOD to the next LOD
  for(uint32_t ei : plant.lods[lod].elementIndices)
  {
    const uint32_t bi                    = elementBoneIndex(forest.elements[ei], plant.skeletons[lod].bones.size());
    forest.elements[ei].mergeTargetIndex = plant.skeletons[lod].bones[bi].mergeTargetIndex;
  }
}

namespace {

// === Per-family baker scratch ===

// initPerPlantContext brackets the ommlod bone-merge schedule with synthetic
// records: two leading ones (the hero plant with every element, then the
// initial element-bearing bone count) and one trailing frozen-skeleton record
// carrying the frozen arc.  Consumers skip the leading ones when walking the
// merges and drop the trailing one when sizing the DP.
static constexpr size_t kLeadingSyntheticMergeRecords  = 2;
static constexpr size_t kTrailingSyntheticMergeRecords = 1;

// Per-plant baker scratch.  mergeRecords is built once in initPerPlantContext
// (phase 1) from the ommlod bone-merge schedule and is consumed by both
// LodSolver during the bracket search and by buildPerPlantLods (phase 6).
// `lodMergeRecords` is filled in by LodSolver::commitBestIfBetter when a candidate run
// wins; buildPerPlantLods reads it to drive per-LOD skeleton merges.
struct PlantInfo
{
  std::vector<BoneMergeRecord> mergeRecords;
  uint32_t                     finalLodGeometryIndex = ~0u;

  float plantDensity = 0.f;

  std::vector<uint32_t> lodMergeRecords;  // merge-record index at which each LOD starts
};

// Per-source-geometry baker scratch.  The ommlod_Simplifier is created lazily
// in phase 1 (creation is the expensive part) and reused for every candidate
// LOD level the optimizer tries.  referenceCount and maxElementTransformScale
// are pre-computed cost-model inputs.  The omm* fields are written by
// LodSolver::commitBestIfBetter when a small-world-error run wins so the
// later commit phases see only the winning solution.
struct GeometryInfo
{
  ommlod_Simplifier     simplifier = nullptr;
  std::vector<uint32_t> elements;

  // Element material -> LOD1 geometry slot.  Ordered on purpose: begin() decides
  // which material the OMM proxy is baked with (chooseOmmVsTriangles,
  // buildOmmGeometriesAndAssignLod1), so the choice must not depend on a hash.
  std::map<uint32_t, uint32_t> materials;

  uint32_t referenceCount           = 0;
  float    maxElementTransformScale = 0;

  // Committed LOD solution (written when a LodSolver::solve run is best).
  std::vector<PlantOpacityMicroMap> micromaps;
  PlantElementGeometry              ommGeometry;
  PlantElementGeometry              ommBakingGeometry;  // simplified mesh OMM was baked from
  PlantOpacityMicroMapGeometry      micromapGeometry;
};

// Thread budget for the per-geometry loop nested inside the per-family loop.
// A fixed hardware/familyCount split wastes most of the machine on the tail:
// families differ by more than an order of magnitude in cost, so once the
// cheap ones retire the survivors would still be pinned to their original
// slice.  Sizing the inner loop from the number of families still in flight
// lets them expand into the freed cores instead.  chooseOmmVsTriangles is
// re-entered once per bracket-search step, so the budget is re-read often
// enough to track the tail closely.
struct GeometryThreadBudget
{
  size_t                     hardwareThreadCount = 1;
  const std::atomic<size_t>* activeFamilies      = nullptr;

  size_t get() const
  {
    const size_t active = activeFamilies ? std::max<size_t>(1, activeFamilies->load(std::memory_order_relaxed)) : 1;
    return std::max<size_t>(1, hardwareThreadCount / active);
  }
};

// Cross-phase shared state for createInstancesLods.  Each phase helper takes
// a `LodBakeContext&`.  Inputs are forwarded from the orchestrator's
// parameters; the rest is filled in by initPerPlantContext (phase 1) and
// mutated by later phases.  LodSolver writes back into bestRun*Bytes /
// plantInfos[*].lodMergeRecords / geometrySimplifiers[*].omm* on each accepted run; the
// final commit phases read those.
struct LodBakeContext
{
  bool                                          useClusters;
  forestgen::Forest&                            forest;
  const std::vector<float>&                     plantDensities;
  const BakerConfig&                            config;
  GeometryThreadBudget                          geometryThreadCount;
  forestgen::CreateInstancesLodsMemoryEstimate* outEstimate;

  // Element geometry LOD (index into PlantElement::geometryIndex) used as the
  // merge input when assembling the per-LOD merged bone geometries.
  int32_t sourceElementLod = 1;

  // Best LOD-solution memory accumulators.  Written by
  // LodSolver::commitBestIfBetter; read by writeMemoryEstimate.
  size_t bestRunLodAssetBytes = 0;
  size_t bestRunLodClasBytes  = 0;
  size_t bestRunOmmBytes      = 0;
  size_t bestRunInstanceBytes = 0;

  std::vector<PlantInfo>           plantInfos;
  std::map<uint32_t, GeometryInfo> geometrySimplifiers;
};

// === Cost estimators ===
//
// Cost-model helpers shared by LodSolver (per-plant DP) and buildPerPlantLods so
// the OMM-vs-triangle break-even logic exists once.

static double estimateOmmApproxCount(const forestgen::Forest& forest, glm::vec3 aabbMin, glm::vec3 aabbMax, float targetError)
{
  glm::vec3 extent         = (aabbMax - aabbMin) * (1.f / (targetError * forest.createInfo.lodOmmScaleFactor));
  double    approxOmmCount = 3 * fmaxf(1, ceilf(extent.x)) * fmaxf(1, ceilf(extent.y)) * fmaxf(1, ceilf(extent.z));
  return approxOmmCount;
}

// Bytes of OMM array data for `ommCount` OMMs totaling `microTriangleCount`
// shading micro-triangles.  Callers pass integer counts as doubles; every
// operand is an integer far below 2^53, so the result is exact whatever the
// caller's own count types.
static double estimateOmmArraySizeInBytes(double ommCount, double microTriangleCount)
{
  return ommCount * ommHeaderSizeInBytes + microTriangleCount * (double)averageShadingMicroTriangleSizeInBytes;
}

// CLAS count is driven purely by triangle counts.
static double estimateClasCount(double triangleCount, double ommTriangleCount)
{
  return ((ommTriangleCount + triangleCount + averageTrianglesPerClas - 1) / (double)averageTrianglesPerClas);
}

static double estimateGeometryAccelSizeInBytes(bool useClusters, double vertexCount, double triangleCount, double ommVertexCount, double ommTriangleCount)
{
  if(useClusters)
    return (double)averageClasOmmTriangleSizeInBytes * ommTriangleCount + (double)averageClasTriangleSizeInBytes * triangleCount
           + (double)averageClasOmmVertexSizeInBytes * ommVertexCount + (double)averageClasVertexSizeInBytes * vertexCount;
  else
    return (double)averageBlasOmmTriangleSizeInBytes * ommTriangleCount + (double)averageBlasTriangleSizeInBytes * triangleCount
           + (double)averageBlasOmmVertexSizeInBytes * ommVertexCount + (double)averageBlasVertexSizeInBytes * vertexCount;
}

static double estimateGeometryAccelAndHeaderSizeInBytes(bool useClusters, double vertexCount, double triangleCount, double ommVertexCount, double ommTriangleCount)
{
  double headerSizeInBytes = useClusters ? 0 : (double)averageBlasHeaderSizeInBytes;
  return estimateGeometryAccelSizeInBytes(useClusters, vertexCount, triangleCount, ommVertexCount, ommTriangleCount) + headerSizeInBytes;
}

static double estimateCBlasAccelSizeInBytes(double triangleCount, double ommTriangleCount)
{
  return estimateClasCount(triangleCount, ommTriangleCount) * (double)averageClasPrimitiveSizeInBytes;
}

// The LOD solver models visible instances in concentric distance bands. The
// bands are not clipped to the forest footprint, so a plant's LOD plan depends
// only on its own geometry and density and stays comparable across terrain
// sizes.  A non-finite cutoff distance (zero-error source geometry) stands in
// as this radius so the resulting area, while astronomical, keeps the solver's
// byte sums finite and its comparisons deterministic.
static constexpr double unboundedCutoffRadiusInMeters = 1.0e9;

static double circleArea(float radius)
{
  const double r = std::isfinite(radius) ? std::max(0.0, double(radius)) : unboundedCutoffRadiusInMeters;
  return r * r * glm::pi<double>();
}

static double annulusArea(float innerRadius, float outerRadius)
{
  return std::max(0.0, circleArea(outerRadius) - circleArea(innerRadius));
}

// Recompute area-weighted smooth vertex normals over the bark triangles of a
// geometry, in place. Simplification only rewrites the index buffer, so the
// surviving vertices keep normals of collapsed faces, and the OMM sparse bake
// stores exactly these normals. Bark only: leaf and needle cards carry
// deliberately splayed normals that fake volume on a flat quad.
static void recomputeBarkVertexNormals(const forestgen::Forest& forest, forestgen::PlantElementGeometry& geometry)
{
  if(geometry.perTriangleMaterialId.empty() || geometry.vertices.empty() || geometry.triangles.empty())
    return;

  auto isBarkMaterial = [&forest](uint32_t materialId) {
    return materialId < forest.materials.size() && forest.materials[materialId].type == forestgen::eMaterialBark;
  };

  std::vector<glm::vec3> accumulated(geometry.vertices.size(), glm::vec3(0.f));
  bool                   anyBark = false;

  const size_t triangleCount = std::min(geometry.triangles.size(), geometry.perTriangleMaterialId.size());
  for(size_t t = 0; t < triangleCount; ++t)
  {
    if(!isBarkMaterial(geometry.perTriangleMaterialId[t]))
      continue;

    const glm::uvec3& tri = geometry.triangles[t];
    if(tri.x >= geometry.vertices.size() || tri.y >= geometry.vertices.size() || tri.z >= geometry.vertices.size())
      continue;

    const glm::vec3& p0 = geometry.vertices[tri.x].position;
    const glm::vec3& p1 = geometry.vertices[tri.y].position;
    const glm::vec3& p2 = geometry.vertices[tri.z].position;

    // Unnormalized cross product: its length is twice the triangle area, which
    // is the weighting we want -- large surviving faces should dominate.
    const glm::vec3 faceNormal = glm::cross(p1 - p0, p2 - p0);
    if(!std::isfinite(faceNormal.x) || !std::isfinite(faceNormal.y) || !std::isfinite(faceNormal.z))
      continue;

    accumulated[tri.x] += faceNormal;
    accumulated[tri.y] += faceNormal;
    accumulated[tri.z] += faceNormal;
    anyBark = true;
  }

  if(!anyBark)
    return;

  for(size_t v = 0; v < geometry.vertices.size(); ++v)
  {
    const float lengthSq = glm::dot(accumulated[v], accumulated[v]);
    // Untouched vertices (non-bark, or bark whose faces canceled out) keep the
    // normal they came in with.
    if(lengthSq <= 1e-20f)
      continue;

    glm::vec3 recomputed = accumulated[v] / std::sqrt(lengthSq);
    // Preserve the source orientation: the simplifier can flip winding, and a
    // trunk lit from the inside is a worse artifact than the one being fixed.
    if(glm::dot(recomputed, scene::decompress_unit_vec(geometry.vertices[v].octantNormal)) < 0.f)
      recomputed = -recomputed;

    geometry.vertices[v].octantNormal = scene::compress_unit_vec(recomputed);
  }
}

// === LodSolver ===
//
// The "small-world error" is the object-space simplification / proxy error in
// units of the unscaled source mesh, one value per plant family; an element
// divides it by its transform scale to get its local target. The bracket search
// keeps the value with the smallest estimated memory.
//
// One instance per createInstancesLods call.  solve(smallWorldError) tries a
// single small-world error and returns true iff it improved the running best
// solution.  The bracket search in searchOptimalSmallWorldError calls this
// repeatedly to bisect the optimum.  Internal best state persists across
// solve() invocations; per-solve scratch is reset at the top of solve().

// One DP cell of the per-plant LOD-plan optimizer.  `memory` is the total
// estimated bytes for placing this LOD at merge-record `k` plus all the
// remaining LODs `n` that follow; the per-bucket fields explain how that
// total is composed so the winning leaf can be re-accumulated by phase C.
// nextLod chains LOD-`n` back to the merge index it transitions to next so
// the optimal plan can be reconstructed by walking forward from `dpCache[0]`.
struct DpCacheEntry
{
  double   memory        = DBL_MAX;
  uint32_t nextLod       = ~0u;
  double   lodAssetBytes = 0, lodClasBytes = 0, ommBytes = 0, instanceBytes = 0;
};

// Aggregated AABB + OMM/non-OMM triangle and vertex counts for the merged
// contents of one bone in a candidate LOD plan.  Used inside
// LodSolver::computeLodTreeMemSizesForPlant only.
struct BoneGeometryStats
{
  glm::vec3 aabbMin = {FLT_MAX, FLT_MAX, FLT_MAX};
  glm::vec3 aabbMax = {-FLT_MAX, -FLT_MAX, -FLT_MAX};

  size_t ommVertexCount      = 0;
  size_t ommTriangleCount    = 0;
  size_t nonOmmVertexCount   = 0;
  size_t nonOmmTriangleCount = 0;
};

// Everything phase A.2 needs about one LOD-0 element that does NOT change as
// the merge schedule is walked.  Keeping it here keeps the per-merge-record
// loop free of std::map lookups; that loop runs (merge records x elements)
// times, which reaches billions of iterations for a large plant family.
struct ElementSolveInfo
{
  glm::vec3 aabbMin = {FLT_MAX, FLT_MAX, FLT_MAX};
  glm::vec3 aabbMax = {-FLT_MAX, -FLT_MAX, -FLT_MAX};

  // Simplification schedule of the element's source geometry, plus the
  // reciprocal element scale so the per-record target error is one multiply.
  ommlod_Simplifier simplifier        = nullptr;
  float             transformScale    = 1.f;
  float             invTransformScale = 1.f;
  uint32_t          geometryIndex     = ~0u;

  // Set when the current run staged an OMM proxy for this element's source
  // geometry; then the counts below are fixed and no simplification lookup is
  // needed at all.
  bool     hasOmm              = false;
  uint32_t ommTriangleCount    = 0;
  uint32_t nonOmmTriangleCount = 0;
  uint32_t ommVertexCount      = 0;
  uint32_t nonOmmVertexCount   = 0;
};

// Per-merge-record byte estimate produced by phase A and consumed by phase B
// of evaluateRunCost.  geometrySizeInBytes covers BLAS or CLAS payload (depending
// on useClusters); ommArraySizeInBytes is the OMM data store; cblasSizeInBytes
// is tracked separately because every LOD pays it once for clusters.
struct LodTreeMemSizes
{
  double geometrySizeInBytes = 0;
  double ommArraySizeInBytes = 0;
  double cblasSizeInBytes    = 0;
};

class LodSolver
{
public:
  explicit LodSolver(LodBakeContext& ctx)
      : m_ctx(ctx)
  {
  }

  bool solve(float smallWorldError);

private:
  // Pending data for a single solve() invocation; lifetime is the call only.
  // When the run wins, commitBestIfBetter swaps m_runPendingOmm into
  // m_ctx.geometrySimplifiers (the omm* fields) and copies m_runPendingLods
  // into m_ctx.plantInfos[*].lodMergeRecords.
  struct RunPendingOmm
  {
    forestgen::PlantElementGeometry              ommGeometry;
    forestgen::PlantElementGeometry              ommBakingGeometry;
    std::vector<forestgen::PlantOpacityMicroMap> micromaps;
    forestgen::PlantOpacityMicroMapGeometry      micromapGeometry;
    size_t                                       ommArraySizeInBytes = 0;
    bool                                         selected            = false;
  };

  // Per-plant scratch threaded between the three evaluateRunCost phases.
  // Lifetime is one iteration of the per-plant loop in evaluateRunCost.
  // Phase A populates element*/lodOmmError/lodTreeMemSizes; phase B reads
  // those, fills dpCache, and seeds plantTransformScale + finalEndDistance
  // for phase C; phase C accumulates m_run* / m_totalLodSizeInBytes from the
  // winning DP leaf.
  struct RunCostPlantState
  {
    uint32_t          plantIndex = 0;
    forestgen::Plant* plant      = nullptr;
    PlantInfo*        info       = nullptr;
    size_t            numRecords = 0;

    // Phase A products.  elementInfos / elementToBoneMapping point into the
    // solver-owned per-plant cache (see m_elementSolveCache): everything in
    // them except the OMM overlay is the same for every small-world error
    // probed, so it is built once instead of on every bracket-search step.
    std::vector<ElementSolveInfo>* elementInfos         = nullptr;
    const std::vector<uint32_t>*   elementToBoneMapping = nullptr;
    float                          lodOmmError          = 0.f;
    std::vector<LodTreeMemSizes>   lodTreeMemSizes;

    // Phase B products consumed by phase C.
    std::vector<std::array<DpCacheEntry, PLANT_LODS - 1>> dpCache;
    float                                                 plantTransformScale = 0.f;
    float                                                 finalEndDistance    = 0.f;
  };

  void chooseOmmVsTriangles(float smallWorldError);
  void evaluateRunCost();
  void computeLodTreeMemSizesForPlant(RunCostPlantState& s);
  void runBackwardDpForPlant(RunCostPlantState& s);
  void collectPlantOptimumAndAccumulate(RunCostPlantState& s);
  bool commitBestIfBetter();

  // Per-plant element data that does not depend on the small-world error being
  // probed: element AABBs (a full vertex transform pass over the plant),
  // reciprocal element scales and simplifier handles.  Built on the first
  // solve() that needs a plant and reused by every later one; only the OMM
  // overlay is refreshed per run.
  struct PlantElementSolveCache
  {
    bool                          built = false;
    std::vector<ElementSolveInfo> infos;
    std::vector<uint32_t>         bones;
  };
  std::vector<PlantElementSolveCache> m_elementSolveCache;

  LodBakeContext& m_ctx;

  // Persists across solve() invocations (the bracket search picks the smallest).
  double m_bestLodSizeInBytes = DBL_MAX;

  // Per-solve scratch (reset at top of solve()).
  std::map<uint32_t, RunPendingOmm>  m_runPendingOmm;
  std::vector<std::vector<uint32_t>> m_runPendingLods;
  double                             m_totalLodSizeInBytes = 0.0;
  double                             m_runLodAssetBytes    = 0.0;
  double                             m_runLodClasBytes     = 0.0;
  double                             m_runOmmBytes         = 0.0;
  double                             m_runInstanceBytes    = 0.0;
};

// Phase helper forward declarations (definitions follow createInstancesLods).
static void initPerPlantContext(LodBakeContext& ctx);
static void searchOptimalSmallWorldError(LodBakeContext& ctx);
static void writeMemoryEstimate(LodBakeContext& ctx);
static void commitSimplifiedOmmGeometries(LodBakeContext& ctx);
static void buildOmmGeometriesAndAssignLod1(LodBakeContext& ctx);
static void buildPerPlantLods(LodBakeContext& ctx);
static void destroySimplifiers(LodBakeContext& ctx);

}  // namespace

// === Per-family LOD baker orchestrator ===
//
// LodBakeContext (above) carries the cross-phase state.  Each phase helper
// takes the context by reference so the per-phase reads/writes are explicit.
// The seven phases run in the order listed; their definitions follow
// createInstancesLods.
//
// Step 1: per-plant init (simplifiers, bone-merge schedule, final-LOD geom).
// Step 2: bracket-search the optimal small-world error via LodSolver.
// Step 3: surface the chosen run's memory estimate (diagnostic only).
// Step 4: commit OMM reference geometries from the winning run.
// Step 5: build the new OMM geometries + assign per-element LOD1 references.
// Step 6: build the per-plant LOD skeletons and merged geometries.
// Step 7: destroy the ommlod simplifiers (paired with step 1's create).
static void createInstancesLods(bool                                          useClusters,
                                forestgen::Forest&                            forest,
                                const std::vector<float>&                     plantDensities,
                                const BakerConfig&                            config,
                                GeometryThreadBudget                          geometryThreadCount,
                                forestgen::CreateInstancesLodsMemoryEstimate* outEstimate = nullptr)
{
  LodBakeContext ctx{useClusters, forest, plantDensities, config, geometryThreadCount, outEstimate};
  // Releases the simplifiers when a phase throws; step 7 releases them otherwise.
  struct SimplifierGuard
  {
    LodBakeContext& ctx;
    ~SimplifierGuard() { destroySimplifiers(ctx); }
  } simplifierGuard{ctx};

  {
    PLANT_LOD_PROF_SCOPE(initTotal);
    initPerPlantContext(ctx);
  }
  {
    PLANT_LOD_PROF_SCOPE(searchTotal);
    searchOptimalSmallWorldError(ctx);
  }
  writeMemoryEstimate(ctx);
  {
    PLANT_LOD_PROF_SCOPE(commitSimplifiedOmmTotal);
    commitSimplifiedOmmGeometries(ctx);
  }
  {
    PLANT_LOD_PROF_SCOPE(buildOmmLod1Total);
    buildOmmGeometriesAndAssignLod1(ctx);
  }
  {
    PLANT_LOD_PROF_SCOPE(perPlantLodsTotal);
    buildPerPlantLods(ctx);
  }
  {
    PLANT_LOD_PROF_SCOPE(destroyTotal);
    destroySimplifiers(ctx);
  }
}

namespace {

// Step 1: Per-plant context initialization.  For every unique plant, register
// its LOD-0 source geometries with ctx.geometrySimplifiers (creating one
// ommlod_Simplifier per source geometry, lazily, since creation is the
// expensive part), run the bone-merge schedule via
// ommlod_createBoneMergeSchedule for the motion-arc LOD model, and seed
// plantInfo.finalLodGeometryIndex with the AABB OMM geometry for the coarsest
// LOD.  The bone-merge schedule may legitimately fail (degenerate skeleton);
// downstream phases treat an empty mergeRecords list as "no LOD solve for
// this plant" rather than asserting.
//
// Reads:  ctx.forest, ctx.plantDensities, ctx.config.
// Writes: ctx.plantInfos[*], ctx.geometrySimplifiers.
static void initPerPlantContext(LodBakeContext& ctx)
{
  forestgen::Forest&        forest         = ctx.forest;
  const BakerConfig&        config         = ctx.config;
  const std::vector<float>& plantDensities = ctx.plantDensities;

  ctx.plantInfos.assign(forest.uniquePlants.size(), PlantInfo{});

  for(int32_t ti = 0; ti < forest.uniquePlants.size(); ++ti)
  {
    uint32_t          index     = ti;
    forestgen::Plant& plant     = forest.uniquePlants[index];
    PlantInfo&        plantInfo = ctx.plantInfos[ti];
    for(int32_t i = 0; i < plant.lods[0].elementIndices.size(); ++i)
    {
      const int32_t       elementIndex = plant.lods[0].elementIndices[i];
      const PlantElement& element      = forest.elements[elementIndex];

      const PlantElementGeometry& geometry0 = forest.geometries[element.geometryIndex[0]];

      auto [geomIt, inserted] = ctx.geometrySimplifiers.emplace(element.geometryIndex[0], GeometryInfo{});
      GeometryInfo& geoInfo   = geomIt->second;
      geoInfo.elements.push_back(elementIndex);
      if(inserted)
      {
        // One simplifier per source geometry, reused across every LOD level evaluated below
        // (creating it is the expensive part).  A null return means the geometry was
        // degenerate (typically zero triangles or all vertices collapsed by upstream merging);
        // we keep the entry but later LOD passes must skip it via the explicit null check.
        PLANT_LOD_PROF_SCOPE(initCreateSimplifier);
        geoInfo.simplifier =
            ommlod_createSimplifier((const uint32_t*)geometry0.triangles.data(), geometry0.triangles.size() * 3,
                                    &geometry0.vertices.data()->position.x, geometry0.vertices.size(), sizeof(scene::Vertex));
        if(!geoInfo.simplifier)
        {
          LOGW("ommlod_createSimplifier failed for geometry %u (triangles=%zu, vertices=%zu); LOD estimation will skip this geometry\n",
               element.geometryIndex[0], geometry0.triangles.size(), geometry0.vertices.size());
        }
      }

      const glm::mat4& transform = element.transform;
      float scale = fmaxf(fmaxf(glm::length(transform[0]), glm::length(transform[1])), glm::length(transform[2]));
      geoInfo.maxElementTransformScale = glm::max(geoInfo.maxElementTransformScale, scale);
      geoInfo.referenceCount++;

      geoInfo.materials.insert({element.materialIndex, ~0u});
    }

    // First order motion arc approximation around default plant pose.
    {
      PLANT_LOD_PROF_SCOPE(initBoneSchedule);
      const float     windInfluence = config.defaultWindInfluence;
      const Skeleton& skel          = plant.skeletons[0];

      std::vector<ommlod_BoneDesc> boneDescs(skel.bones.size());
      for(size_t bi = 0; bi < skel.bones.size(); bi++)
      {
        const Bone&      bone = skel.bones[bi];
        ommlod_BoneDesc& bd   = boneDescs[bi];
        std::memcpy(bd.transform, &bone.transform[0][0], sizeof(float) * 16);
        bd.parentIndex    = bone.parentIndex;
        bd.swayAmplitudeA = bone.swayAngleAmplitudeA;
        bd.swayAmplitudeB = bone.swayAngleAmplitudeB;
        bd.leanAmplitude  = bone.leanAngleAmplitude;
      }

      ommlod_SkeletonDesc skelDesc = {};
      skelDesc.bones               = boneDescs.data();
      skelDesc.boneCount           = boneDescs.size();
      skelDesc.rootIndex           = skel.rootIndex;

      std::vector<ommlod_ElementAttachment> attachments;
      for(int32_t elemIdx : plant.lods[0].elementIndices)
      {
        const PlantElement&         elem = forest.elements[elemIdx];
        const PlantElementGeometry& geo  = forest.geometries[elem.geometryIndex[0]];
        ommlod_ElementAttachment    att  = {};
        att.boneIndex                    = elem.boneWeights.empty() ? 0u : elem.boneWeights[0].boneIndex;
        std::memcpy(att.transform, &elem.transform[0][0], sizeof(float) * 16);
        att.aabbMin[0] = geo.aabbMin.x;
        att.aabbMin[1] = geo.aabbMin.y;
        att.aabbMin[2] = geo.aabbMin.z;
        att.aabbMax[0] = geo.aabbMax.x;
        att.aabbMax[1] = geo.aabbMax.y;
        att.aabbMax[2] = geo.aabbMax.z;
        attachments.push_back(att);
      }

      ommlod_BoneMergeSchedule* schedule =
          ommlod_createBoneMergeSchedule(&skelDesc, attachments.data(), attachments.size(), windInfluence);

      if(schedule)
      {
        size_t                            stepCount = ommlod_getBoneMergeStepCount(schedule);
        std::vector<ommlod_BoneMergeStep> steps(stepCount);
        stepCount = ommlod_getBoneMergeSteps(schedule, steps.data(), stepCount);
        steps.resize(stepCount);

        uint32_t initialElementBoneCount = ommlod_getBoneMergeInitialElementBoneCount(schedule);
        float    frozenArc               = ommlod_getBoneMergeFrozenArc(schedule);

        plantInfo.mergeRecords.reserve(stepCount + kLeadingSyntheticMergeRecords + kTrailingSyntheticMergeRecords);
        plantInfo.mergeRecords.push_back({0.f, ~0u, (uint32_t)plant.lods[0].elementIndices.size()});
        plantInfo.mergeRecords.push_back({0.f, ~0u, initialElementBoneCount});
        for(size_t si = 0; si < stepCount; si++)
          plantInfo.mergeRecords.push_back({steps[si].arcLength, steps[si].mergedBone, steps[si].elementBoneCount});
        plantInfo.mergeRecords.push_back({frozenArc, skel.rootIndex, 0});

        ommlod_destroyBoneMergeSchedule(schedule);
      }
      else
      {
        LOGW("ommlod_createBoneMergeSchedule failed for plant %u (bones=%zu, attachments=%zu); skipping motion-aware LOD schedule\n",
             index, skel.bones.size(), attachments.size());
      }
    }

    // OMM cross approximation
    {
      PLANT_LOD_PROF_SCOPE(initFullPlantAabb);
      plantInfo.finalLodGeometryIndex = createFullPlantAabbOmmGeometry(index, &forest);
    }
    // Without the final LOD geometry the plant keeps LOD 0 only, the same path
    // as a failed bone-merge schedule.
    if(plantInfo.finalLodGeometryIndex == ~0u)
      plantInfo.mergeRecords.clear();

    // use plant density
    plantInfo.plantDensity = plantDensities[ti];
  }
}

// Step 2: bracket-search the small-world error space via LodSolver to find the
// cheapest LOD plan.  Upper bound is the worst lodOmmError / lodNonOmmError
// across plants; lower bound is found by halving until the solver stops
// accepting; bisection then refines for kBisectionRefinementSteps iterations.
// The solver keeps the running best across calls, so this step only drives the
// search; reading back the winner is the next step's job.
//
// Reads:  ctx.forest, ctx.plantInfos[*].mergeRecords / finalLodGeometryIndex.
// Writes: through LodSolver -> ctx.bestRun*Bytes, ctx.plantInfos[*].lodMergeRecords,
//         ctx.geometrySimplifiers[*].omm*.
static void searchOptimalSmallWorldError(LodBakeContext& ctx)
{
  forestgen::Forest& forest = ctx.forest;
  LodSolver          solver(ctx);

  // Find an upper bound for the simplification error
  float hiWorldError = 0.f;
  for(const PlantInfo& plantInfo : ctx.plantInfos)
  {
    // A plant without a bone-merge schedule or final LOD geometry is not
    // solved (see evaluateRunCost), so it does not bound the error either.
    if(plantInfo.mergeRecords.empty())
      continue;
    const PlantElementGeometry& finalGeometry = forest.geometries[plantInfo.finalLodGeometryIndex];
    hiWorldError = std::max(hiWorldError, std::max(finalGeometry.lodOmmError, finalGeometry.lodNonOmmError));
  }

  float miWorldError = hiWorldError / 2;
  float loWorldError = miWorldError / 2;

  solver.solve(hiWorldError);
  solver.solve(miWorldError);

  // Find a lower bound
  while(solver.solve(loWorldError))
  {
    hiWorldError = miWorldError;
    miWorldError = loWorldError;
    loWorldError /= 2;
  }

  // Bisection refining.  Every refinement step costs one or two full solve()
  // calls, and a solve re-bakes every OMM proxy in the family plus re-runs the
  // whole per-plant DP, so this count is the single biggest multiplier on bake
  // time.  The objective is an estimated byte count over a plan that is itself
  // quantized to discrete merge records, so refining the bracket past ~1% of
  // its width does not change the plan that gets committed.
  constexpr uint32_t kBisectionRefinementSteps = 6;
  for(uint32_t n = 0; n < kBisectionRefinementSteps; n++)
  {
    // Try 1/4th
    float leftWorldError = (miWorldError + loWorldError) / 2;
    if(solver.solve(leftWorldError))
    {
      // Optimum in [lo,mid]
      hiWorldError = miWorldError;
      miWorldError = leftWorldError;
    }
    else
    {
      // Optimum in [(lo + mid)/2,hi]
      float rightWorldError = (miWorldError + hiWorldError) / 2;
      if(solver.solve(rightWorldError))
      {
        // Optimum in [mid,hi]
        loWorldError = miWorldError;
        miWorldError = rightWorldError;
      }
      else
      {
        // Optimum in [(lo + mid)/2,(hi + mid)/2]
        loWorldError = leftWorldError;
        hiWorldError = rightWorldError;
      }
    }
  }
}

// Step 3: surface the chosen run's memory estimate to the orchestrator's
// out-parameter.  bakePlantLods aggregates it into
// BakePlantLodsOutput::memoryEstimate, which the caller logs.
//
// Reads:  ctx.bestRun*Bytes.
// Writes: *ctx.outEstimate (when non-null).
static void writeMemoryEstimate(LodBakeContext& ctx)
{
  if(ctx.outEstimate)
  {
    ctx.outEstimate->lodAssetBytes = ctx.bestRunLodAssetBytes;
    ctx.outEstimate->lodClasBytes  = ctx.bestRunLodClasBytes;
    ctx.outEstimate->ommBytes      = ctx.bestRunOmmBytes;
    ctx.outEstimate->instanceBytes = ctx.bestRunInstanceBytes;
  }
}

// Step 4: commit the simplified OMM reference geometries from the winning
// run.  When LodSolver baked an OMM proxy from a simplified mesh (rather
// than the source geometry), the simplified mesh has to land in
// forest.geometries so the OMM data can reference it.  Skip entries with
// no OMM geometry and entries whose sourceGeometryIndices was already
// populated by the solver.
//
// Reads:  ctx.geometrySimplifiers (omm* fields).
// Writes: ctx.forest.geometries, ctx.geometrySimplifiers[*].micromapGeometry.sourceGeometryIndices.
static void commitSimplifiedOmmGeometries(LodBakeContext& ctx)
{
  forestgen::Forest& forest = ctx.forest;

  for(auto& itr : ctx.geometrySimplifiers)
  {
    GeometryInfo& info = itr.second;

    if(!info.ommGeometry.triangles.empty())
    {
      PlantOpacityMicroMapGeometry& micromapGeometry = info.micromapGeometry;

      // If the source geometry is not specified, it should bake against the pending geometry
      if(micromapGeometry.sourceGeometryIndices.empty())
      {
        // Commit the simplified mesh we baked OMM from as reference geometry; OMM data references this
        forest.geometries.push_back(info.ommBakingGeometry);
        micromapGeometry.sourceGeometryIndices = {(uint32_t)forest.geometries.size() - 1u};
      }
    }
  }
}

// Step 5: build the new OMM geometries (one per source geometry whose
// LodSolver run produced a winning OMM proxy) and assign per-element LOD1
// references.  Per-triangle material ids of OMM triangles use the sentinel
// encoding of encodeMicromapMaterial (OMMLOD_OMM_MATERIAL_MICROMAP_BASE -
// micromapMaterialIdx), which the shader side decodes.  Per-element LOD1
// falls back to LOD0 when no OMM geometry was baked for that material.
//
// Reads:  ctx.geometrySimplifiers (omm*, materials, elements).
// Writes: ctx.forest.geometries, ctx.forest.elements (geometryIndex[1]),
//         ctx.forest.micromap, ctx.forest.micromapMaterials,
//         ctx.forest.micromapGeometries.
static void buildOmmGeometriesAndAssignLod1(LodBakeContext& ctx)
{
  forestgen::Forest&                           forest            = ctx.forest;
  uint32_t                                     baseGeometryIndex = (uint32_t)forest.geometries.size();
  std::vector<forestgen::PlantElementGeometry> lodGeometries;

  for(auto& itr : ctx.geometrySimplifiers)
  {
    uint32_t              sourceGeometryIndex = itr.first;
    PlantElementGeometry& sourceGeometry      = forest.geometries[sourceGeometryIndex];
    GeometryInfo&         info                = itr.second;

    if(!info.ommGeometry.triangles.empty())
    {
      std::vector<PlantOpacityMicroMap>& micromaps        = info.micromaps;
      PlantElementGeometry&              ommGeometry      = info.ommGeometry;
      PlantOpacityMicroMapGeometry&      micromapGeometry = info.micromapGeometry;

      micromapGeometry.geometryIndex = (uint32_t)(lodGeometries.size() + baseGeometryIndex);
      ommGeometry.lod                = 0u;
      ommGeometry.geometryLod        = 1;
      ommGeometry.geometryKind       = forestgen::eGeometryTemporary;

      registerMicromaps(forest, micromaps, ommGeometry, micromapGeometry, PlantOpacityMicroMap::eMicroMapType_SingleGeometry);

      forest.micromapGeometries.push_back(micromapGeometry);
      lodGeometries.push_back(ommGeometry);

      uint32_t lodGeometryIndex = uint32_t(lodGeometries.size() - 1);
      auto     itr2             = itr.second.materials.begin();
      itr2->second              = lodGeometryIndex;

      for(++itr2; itr2 != itr.second.materials.end(); ++itr2)
      {
        if(!sourceGeometry.perTriangleMaterialId.empty())
        {
          // re-use the lod geometry as is
          itr2->second = lodGeometryIndex;
        }
        else
        {
          // duplicate the geometry, but re-use the OMMs
          forestgen::PlantElementGeometry copyGeometry = ommGeometry;

          // generate new omm references using the new element material
          for(uint32_t& id : copyGeometry.perTriangleMaterialId)
          {
            if(isMicromapMaterial(id))
            {
              uint32_t newMicromapMaterialIdx = (uint32_t)forest.micromapMaterials.size();

              forestgen::PlantOpacityMicroMapMaterial micromapMaterial = forest.micromapMaterials[decodeMicromapMaterial(id)];
              micromapMaterial.baseMaterialIndex = itr2->first;
              forest.micromapMaterials.push_back(micromapMaterial);

              id = encodeMicromapMaterial(newMicromapMaterialIdx);
            }
          }

          itr2->second = (uint32_t)lodGeometries.size();
          lodGeometries.push_back(copyGeometry);
        }
      }
    }
  }

  for(auto& itr : ctx.geometrySimplifiers)
  {
    GeometryInfo& info = itr.second;

    // assign the LOD1 geometries
    for(uint32_t ei : info.elements)
    {
      PlantElement& element = forest.elements[ei];

      // Default: re-use LOD0 for LOD1
      element.geometryIndex[1] = element.geometryIndex[0];

      auto     matIt         = info.materials.find(element.materialIndex);
      uint32_t geometryIndex = (matIt != info.materials.end()) ? matIt->second : ~0u;
      if(geometryIndex != ~0u)
        element.geometryIndex[1] = geometryIndex + baseGeometryIndex;
    }
  }

  // Add all the new geometries
  forest.geometries.insert(forest.geometries.end(), lodGeometries.begin(), lodGeometries.end());
}

// Per-plant scratch threaded between the buildPerPlantLods phase helpers.
// Lifetime is one iteration of the outer per-plant loop in buildPerPlantLods.
// Inputs (bake / plantIndex / plant / info) are snapshotted on construction;
// the rest is filled in by initPerPlantLodState (constants for this plant)
// and then mutated as each LOD level is built.
struct PerPlantLodContext
{
  LodBakeContext&   bake;
  uint32_t          plantIndex;
  forestgen::Plant& plant;
  PlantInfo&        info;

  // Computed once in initPerPlantLodState, read by later phases.
  glm::vec3 extent              = {};
  float     extentScale         = 0.f;
  float     plantHeight         = 0.f;
  float     plantTransformScale = 0.f;

  // Mutated by applySkeletonMergesUpToLod and the per-bone geometry builders.
  Skeleton                          simplifiedSkeleton;
  std::vector<std::vector<int32_t>> srcBoneElements;
  // lodBoneElements starts as a copy of srcBoneElements; tryRebakeMergedBoneOmm
  // mutates it to swap merged sources for their merged-instance OMM proxy so the
  // next LOD merges this bone as one OMM element instead of N source elements.
  std::vector<std::vector<int32_t>> lodBoneElements;
  // For useClusters: cluster geometry index per original bone index, written
  // at LOD-1 and read by emitMergedClusterElementForLod at later LODs.
  std::vector<uint32_t> clusterGeometryIndices;

  // Cursor + accumulators that persist across LOD iterations.  mergeRecordCursor
  // starts past the synthetic records (hero plant + initial element count) that
  // initPerPlantContext prepends to the bone-merge schedule.
  size_t mergeRecordCursor = kLeadingSyntheticMergeRecords;
  float  largestArc        = 0.f;
};

// Step 6 helper forward declarations.  Definitions follow buildPerPlantLods
// to keep the orchestrator readable up front; one helper per logical sub-step.
static void initPerPlantLodState(PerPlantLodContext& pctx);
static void applySkeletonMergesUpToLod(PerPlantLodContext& pctx, uint32_t lod);
static void buildLodFinalOmmElement(PerPlantLodContext& pctx, uint32_t lod);
static void buildLodMergedBoneGeometries(PerPlantLodContext& pctx, uint32_t lod);
static bool buildMergedTriangleGeometryForBone(PerPlantLodContext& pctx, uint32_t lod, size_t boneIdx, PlantElementGeometry& outMerged);
static bool tryRebakeMergedBoneOmm(PerPlantLodContext& pctx, size_t boneIdx, uint32_t elementIndex, PlantElementGeometry& outMerged);
static void emitMergedClusterElementForLod(PerPlantLodContext& pctx, uint32_t lod, size_t boneIdx);
static void finalizeLodTransitionDistances(PerPlantLodContext& pctx, uint32_t lod);
static void finalizePerPlantLodTransitions(PerPlantLodContext& pctx);

// Step 6: build the per-plant LOD skeletons and merged geometries.  This
// is the heaviest phase: for each unique plant, simplify its skeleton level
// by level (each LOD applies the bone merges up to info.lodMergeRecords[lod],
// usually several), build merged or clustered geometry per
// surviving bone, optionally rebake merged-instance OMMs when the bake-vs-
// triangles trade favors OMM, and emit the LOD-N PlantElement instances.
// The final LOD references plantInfo.finalLodGeometryIndex (one AABB-OMM proxy
// element) when the plant was solved; a plant without a bone-merge schedule or
// AABB proxy keeps its LOD-0 elements at every level.  The work is split into per-plant phase helpers
// (initPerPlantLodState, applySkeletonMergesUpToLod, build*, finalize*) that
// share state via PerPlantLodContext.
//
// Reads:  ctx.useClusters, ctx.config, ctx.sourceElementLod,
//         ctx.plantInfos, ctx.geometrySimplifiers.
// Writes: ctx.forest.elements, ctx.forest.geometries, ctx.forest.micromap,
//         ctx.forest.micromapMaterials, ctx.forest.micromapGeometries,
//         ctx.forest.uniquePlants[*].lods / .skeletons / .stampStartDistance / .animationEndDistance.
static void buildPerPlantLods(LodBakeContext& ctx)
{
  forestgen::Forest& forest = ctx.forest;

  // -------- Step 6a: per-plant LOD construction (skeleton simplification + merged-geom build) --------

  for(uint32_t ti = 0; ti < forest.uniquePlants.size(); ++ti)
  {
    PerPlantLodContext pctx{ctx, ti, forest.uniquePlants[ti], ctx.plantInfos[ti]};
    initPerPlantLodState(pctx);

    for(uint32_t lod = 1; lod <= PLANT_LODS - 1; ++lod)
    {
      if(lod >= pctx.info.lodMergeRecords.size())
      {
        // Unused LOD: re-use the previous level's element list and the current
        // simplified skeleton state (no further merges scheduled for this LOD).
        pctx.plant.lods[lod]      = pctx.plant.lods[lod - 1];
        pctx.plant.skeletons[lod] = pctx.simplifiedSkeleton;
      }
      else
      {
        applySkeletonMergesUpToLod(pctx, lod);

        pctx.plant.lods[lod].elementIndices.clear();
        assert(lod > 0);
        assert(lod < PLANT_LODS);
        pctx.plant.skeletons[lod] = pctx.simplifiedSkeleton;

        // Refit the bone animation parameters to match the original plant.
        // Fitting per element (rather than per merged bone) also captures the
        // internal motion within merged elements, which reduces the visual
        // error from merging and allows larger screen-space error thresholds.
        // Large merged elements still lose all internal motion.
        {
          PLANT_LOD_PROF_SCOPE(pplFitAnim);
          fitLodBoneAnimationFromElements(lod, pctx.plant, forest, ctx.geometryThreadCount.get());
        }

        // add merge targets to bones and elements of the previous lod for blending
        {
          PLANT_LOD_PROF_SCOPE(pplMergeTargets);
          populateMergeTargetIndices(lod - 1, ti, forest);
        }

        if(lod + 1 == pctx.info.lodMergeRecords.size())
        {
          // Last lod is the AABB aligned 3-OMM lod.
          PLANT_LOD_PROF_SCOPE(pplFinalOmm);
          buildLodFinalOmmElement(pctx, lod);
        }
        else
        {
          PLANT_LOD_PROF_SCOPE(pplMergedBoneGeom);
          buildLodMergedBoneGeometries(pctx, lod);
        }
      }

      finalizeLodTransitionDistances(pctx, lod);
    }

    finalizePerPlantLodTransitions(pctx);
  }
}

// Step 6.1: snapshot per-plant constants and initialize per-plant scratch.
// Tags every base bone with originalIndex / mergedOriginalIndices = {self}
// (the merge tracking invariant that downstream phases rely on), copies the
// LOD-0 skeleton as the working simplified skeleton, groups source elements
// by their single bone weight, and seeds lodBoneElements / clusterGeometryIndices.
static void initPerPlantLodState(PerPlantLodContext& pctx)
{
  forestgen::Forest& forest = pctx.bake.forest;
  forestgen::Plant&  plant  = pctx.plant;

  pctx.extent              = plant.transform * glm::vec4((plant.aabbMax - plant.aabbMin), 0);
  pctx.extentScale         = glm::length(pctx.extent);
  pctx.plantHeight         = pctx.extent.y;
  pctx.plantTransformScale = glm::length(plant.transform[0]);

  for(uint32_t i = 0; i < plant.skeletons[0].bones.size(); ++i)
  {
    plant.skeletons[0].bones[i].originalIndex = uint32_t(i);
    plant.skeletons[0].bones[i].mergedOriginalIndices.push_back(uint32_t(i));
  }

  // Skeleton simplification baseline.
  pctx.simplifiedSkeleton = plant.skeletons[0];

  // Group instances by bone association.
  pctx.srcBoneElements.assign(plant.skeletons[0].bones.size(), {});
  uint32_t multiWeightElementCount = 0;
  for(int32_t i = 0; i < plant.lods[0].elementIndices.size(); ++i)
  {
    const int32_t e = plant.lods[0].elementIndices[i];
    if(forest.elements[e].boneWeights.size() != 1)
      ++multiWeightElementCount;
    const uint32_t boneIndex = elementBoneIndex(forest.elements[e], pctx.srcBoneElements.size());
    if(!forest.elements[e].boneWeights.empty() && forest.elements[e].boneWeights[0].boneIndex != boneIndex)
      LOGW("Invalid bone index %d for element %d in plant %d\n", forest.elements[e].boneWeights[0].boneIndex, e, pctx.plantIndex);
    pctx.srcBoneElements[boneIndex].push_back(e);
  }
  if(multiWeightElementCount > 0)
  {
    LOGW("Plant %u: %u element(s) do not have exactly one bone weight; using the first (or the root)\n",
         pctx.plantIndex, multiWeightElementCount);
  }

  pctx.lodBoneElements = pctx.srcBoneElements;
  pctx.clusterGeometryIndices.assign(pctx.srcBoneElements.size(), ~0u);
}

// Step 6.2: walk the bone-merge schedule up to info.lodMergeRecords[lod], mutating
// simplifiedSkeleton in place.  Each merge: bones merged into their parent
// lose their slot, child bones get reparented (with the merged bone's
// transform composed into theirs so they remain correct relative to the
// new parent), every downstream merge-record is decremented to keep
// referring to the same physical bone, and largestArc tracks the largest
// arc-length consumed (used by the LOD-transition distance computation).
static void applySkeletonMergesUpToLod(PerPlantLodContext& pctx, uint32_t lod)
{
  PlantInfo& info = pctx.info;
  for(; pctx.mergeRecordCursor <= info.lodMergeRecords[lod]; pctx.mergeRecordCursor++)
  {
    const size_t k  = pctx.mergeRecordCursor;
    pctx.largestArc = info.mergeRecords[k].arcLength;

    uint32_t toMerge = info.mergeRecords[k].toMerge;
    assert(toMerge != ~0u);
    uint32_t replacement = pctx.simplifiedSkeleton.bones[toMerge].parentIndex;
    assert(replacement != toMerge);

    pctx.simplifiedSkeleton.bones[replacement].mergedOriginalIndices.insert(
        pctx.simplifiedSkeleton.bones[replacement].mergedOriginalIndices.end(),
        pctx.simplifiedSkeleton.bones[toMerge].mergedOriginalIndices.begin(),
        pctx.simplifiedSkeleton.bones[toMerge].mergedOriginalIndices.end());

    const std::vector<uint32_t> children = pctx.simplifiedSkeleton.bones[toMerge].childrenIndices;

    // When reparenting children from toMerge to replacement, compose the merged bone's
    // transform into each child's transform so they remain correct relative to new parent.
    const glm::mat4 mergedBoneTransform = pctx.simplifiedSkeleton.bones[toMerge].transform;
    for(uint32_t childIdx : children)
    {
      pctx.simplifiedSkeleton.bones[childIdx].transform = mergedBoneTransform * pctx.simplifiedSkeleton.bones[childIdx].transform;
    }

    pctx.simplifiedSkeleton.bones.erase(pctx.simplifiedSkeleton.bones.begin() + toMerge);

    for(size_t j = k + 1; j < info.mergeRecords.size(); j++)
    {
      if(info.mergeRecords[j].toMerge > toMerge)
        info.mergeRecords[j].toMerge--;
    }

    if(replacement > toMerge)
      --replacement;

    for(uint32_t i = 0; i < pctx.simplifiedSkeleton.bones.size(); ++i)
    {
      Bone& b = pctx.simplifiedSkeleton.bones[i];
      if(b.parentIndex != ~0u && b.parentIndex > toMerge)
        --b.parentIndex;
      else if(b.parentIndex == toMerge)
        b.parentIndex = replacement;
      for(size_t j = 0; j < b.childrenIndices.size(); ++j)
      {
        assert(b.childrenIndices[j] != ~0u);
        if(b.childrenIndices[j] > toMerge)
          --b.childrenIndices[j];
        else if(b.childrenIndices[j] == toMerge)
        {
          assert(i == replacement);
          b.childrenIndices.erase(b.childrenIndices.begin() + j);
          --j;
          b.childrenIndices.insert(b.childrenIndices.end(), children.begin(), children.end());
        }
      }
    }
  }
}

// Step 6.3 (terminal-LOD branch): emit a single composite element for this
// LOD that references the precomputed full-plant 3-OMM AABB geometry; the
// runtime shows this level until the plant's group proxy (Bake modes) or
// terrain stamping takes over, or the plant is culled.
static void buildLodFinalOmmElement(PerPlantLodContext& pctx, uint32_t lod)
{
  forestgen::Forest& forest = pctx.bake.forest;
  forestgen::Plant&  plant  = pctx.plant;

  uint32_t      bakedElementIndex = uint32_t(forest.elements.size());
  PlantElement& bakedElement      = forest.elements.emplace_back();
  bakedElement.type               = eComposite;
  bakedElement.transform          = glm::mat4(1.f);
  bakedElement.geometryIndex[0]   = pctx.info.finalLodGeometryIndex;
  bakedElement.geometryIndex[1]   = ~0u;
  bakedElement.branchLevel        = 0;
  bakedElement.lod                = lod;
  bakedElement.uniquePlantIndex   = pctx.plantIndex;
  bakedElement.boneWeights        = {{0, 1.f}};

  plant.lods[lod].elementIndices.push_back(bakedElementIndex);
}

// Step 6.4 (non-terminal LOD): for each surviving bone of the simplified
// skeleton, build the merged geometry (triangles, possibly rebaked as a
// merged-instance OMM proxy), append it to forest.geometries, then emit
// the LOD-N PlantElement.  When useClusters, LOD-1 records the geometry
// as a shared cluster (without emitting an element) and every LOD also
// emits a CBLAS composite element referencing those clusters.
static void buildLodMergedBoneGeometries(PerPlantLodContext& pctx, uint32_t lod)
{
  forestgen::Forest& forest      = pctx.bake.forest;
  const bool         useClusters = pctx.bake.useClusters;
  forestgen::Plant&  plant       = pctx.plant;

  for(size_t i = 0; i < pctx.simplifiedSkeleton.bones.size(); ++i)
  {
    // Captured before any push so it stays in lockstep with the cluster
    // path's later emit (forest.elements is only appended-to, exactly once
    // per surviving bone in this loop iteration).
    uint32_t elementIndex = uint32_t(forest.elements.size());

    if(pctx.simplifiedSkeleton.bones[i].mergedOriginalIndices.empty())
      continue;

    // clusters are only created for the first lod
    if(lod == 1 || !useClusters)
    {
      PlantElementGeometry mergedGeometry;
      {
        PLANT_LOD_PROF_SCOPE(pplBuildMergedTri);
        if(!buildMergedTriangleGeometryForBone(pctx, lod, i, mergedGeometry))
          continue;
      }

      // Consider merged-instance OMM baking.  Expensive: it bakes from the
      // full-detail source geometry rather than from the LOD geometry.
      if(forest.createInfo.enableMergedOmmBaking)
      {
        PLANT_LOD_PROF_SCOPE(pplRebakeOmm);
        tryRebakeMergedBoneOmm(pctx, i, elementIndex, mergedGeometry);
      }

      // add new geometry
      uint32_t geometryIndex = uint32_t(forest.geometries.size());
      forest.geometries.push_back(std::move(mergedGeometry));

      if(useClusters)
      {
        // clusters are re-used by all LODs of the plant; assign to any one of the original merged bones.
        uint32_t originalBoneIndex                     = pctx.simplifiedSkeleton.bones[i].mergedOriginalIndices.front();
        pctx.clusterGeometryIndices[originalBoneIndex] = geometryIndex;
      }
      else
      {
        // add element to current lod plant
        PlantElement mergedElement;

        mergedElement.type             = eComposite;
        mergedElement.transform        = glm::mat4(1.0f);
        mergedElement.parentIndex      = ~0u;
        mergedElement.branchLevel      = 0;
        mergedElement.materialIndex    = ~0u;
        mergedElement.lod              = lod;
        mergedElement.uniquePlantIndex = pctx.plantIndex;

        mergedElement.boneWeights.push_back({(uint32_t)i, 1.0f});

        mergedElement.geometryIndex[0] = geometryIndex;
        mergedElement.geometryIndex[1] = geometryIndex;

        plant.lods[lod].elementIndices.push_back(elementIndex);
        forest.elements.push_back(mergedElement);
      }
    }

    if(useClusters)
    {
      emitMergedClusterElementForLod(pctx, lod, i);
    }
  }
}

// Step 6.4a: gather every source element associated with `boneIdx` of the
// simplified skeleton (via lodBoneElements -> mergedOriginalIndices),
// possibly simplify each per-element triangle mesh to the per-LOD target
// error, then concatenate the result into `outMerged` (vertices baked
// into world / plant-relative position, normals re-encoded, OMM indices
// preserved or filled with FULLY_OPAQUE for non-OMM source).  Calls
// processMergedGeometry at the end to drop unreferenced vertices and
// recompute the AABB.  Returns false (and leaves outMerged effectively
// empty) when no triangles ended up in the merge.
static bool buildMergedTriangleGeometryForBone(PerPlantLodContext& pctx, uint32_t lod, size_t boneIdx, PlantElementGeometry& outMerged)
{
  forestgen::Forest&                forest              = pctx.bake.forest;
  const bool                        useClusters         = pctx.bake.useClusters;
  const int32_t                     sourceElementLod    = pctx.bake.sourceElementLod;
  std::map<uint32_t, GeometryInfo>& geometrySimplifiers = pctx.bake.geometrySimplifiers;

  outMerged.lod           = lod;
  outMerged.geometryLod   = 0;
  outMerged.skeletonIndex = pctx.plantIndex;
  outMerged.geometryKind  = useClusters ? eGeometryCluster : eGeometryTriangle;
  outMerged.aabbMin       = glm::vec3(FLT_MAX);
  outMerged.aabbMax       = glm::vec3(-FLT_MAX);

  // merge all geometries
  for(int32_t j = 0; j < pctx.simplifiedSkeleton.bones[boneIdx].mergedOriginalIndices.size(); ++j)
  {
    const uint32_t originalBoneIndex = pctx.simplifiedSkeleton.bones[boneIdx].mergedOriginalIndices[j];

    for(uint32_t srcElementIndex : pctx.lodBoneElements[originalBoneIndex])
    {
      const PlantElement&         element   = forest.elements[srcElementIndex];
      const PlantElementGeometry& geometry  = forest.geometries[element.geometryIndex[sourceElementLod]];
      const glm::mat4             transform = element.transform;

      // scale error from source geometry to merged geometry object space, assuming uniform scale.
      float elementTransformScale = glm::length(transform[0]);

      // Simplify to the target resolution if there's no OMMs in the geometry
      const bool simplify = geometry.ommIndices.empty();

      // Simplify triangle geometry
      PlantElementGeometry triGeometry;
      if(simplify)
      {
        uint32_t geometryIndex = element.geometryIndex[0];

        auto itr = geometrySimplifiers.find(geometryIndex);
        assert(itr != geometrySimplifiers.end());

        // Simplify the LOD-0 source geometry
        const PlantElementGeometry& originalGeometry = forest.geometries[geometryIndex];

        // Target error in object space
        const float targetError = motionErrorToGeometricError(pctx.largestArc, forest.createInfo) / elementTransformScale;
        {
          const uint32_t* matIds =
              originalGeometry.perTriangleMaterialId.empty() ? nullptr : originalGeometry.perTriangleMaterialId.data();
          triGeometry.triangles.resize(originalGeometry.triangles.size());
          if(matIds)
            triGeometry.perTriangleMaterialId.resize(originalGeometry.triangles.size());
          size_t simplifiedTriCount =
              ommlod_simplify((uint32_t*)triGeometry.triangles.data(), matIds ? triGeometry.perTriangleMaterialId.data() : nullptr,
                              itr->second.simplifier, (const uint32_t*)originalGeometry.triangles.data(),
                              originalGeometry.triangles.size() * 3, matIds, targetError);
          triGeometry.triangles.resize(simplifiedTriCount);
          if(matIds)
            triGeometry.perTriangleMaterialId.resize(simplifiedTriCount);
        }
        triGeometry.vertices = originalGeometry.vertices;  // reuse vertex buffer

        // The reused vertex buffer still carries the pre-simplification normals.
        recomputeBarkVertexNormals(forest, triGeometry);

        // Compact vertices and recompute AABB
        processMergedGeometry(triGeometry);

        // Set LOD metadata and error (store absolute object-space error for non-OMM path)
        triGeometry.lod               = 0u;
        triGeometry.geometryLod       = 1;
        triGeometry.geometryKind      = forestgen::eGeometryTemporary;
        triGeometry.lodOmmError       = 0.0f;
        triGeometry.lodNonOmmError    = targetError;
        triGeometry.numNonOMMVertices = uint32_t(triGeometry.vertices.size());
      }

      const PlantElementGeometry& sourceGeometry = simplify ? triGeometry : geometry;

      if(sourceGeometry.triangles.empty())
        continue;

      outMerged.lodOmmError = glm::max(sourceGeometry.lodOmmError * elementTransformScale, outMerged.lodOmmError);
      outMerged.lodNonOmmError = glm::max(sourceGeometry.lodNonOmmError * elementTransformScale, outMerged.lodNonOmmError);

      for(size_t vertexIndex = 0; vertexIndex < sourceGeometry.vertices.size(); vertexIndex++)
      {
        scene::Vertex vertex = sourceGeometry.vertices[vertexIndex];
        vertex.position      = glm::vec3(transform * glm::vec4(vertex.position, 1.f));

        vertex.octantNormal = scene::compress_unit_vec(
            glm::normalize(glm::vec3(transform * glm::vec4(scene::decompress_unit_vec(vertex.octantNormal), 0.f))));

        outMerged.vertices.push_back(vertex);
      }

      if(!sourceGeometry.ommIndices.empty())
      {
        outMerged.ommIndices.resize(outMerged.triangles.size(), OMMLOD_OMM_INDEX_FULLY_OPAQUE);
        outMerged.ommIndices.insert(outMerged.ommIndices.end(), sourceGeometry.ommIndices.begin(),
                                    sourceGeometry.ommIndices.end());
      }
      else
      {
        outMerged.ommIndices.resize(outMerged.ommIndices.size() + sourceGeometry.triangles.size(), OMMLOD_OMM_INDEX_FULLY_OPAQUE);
      }

      for(size_t triangleIndex = 0; triangleIndex < sourceGeometry.triangles.size(); triangleIndex++)
      {
        glm::uvec3 triangle = sourceGeometry.triangles[triangleIndex];
        triangle[0] += uint32_t(outMerged.vertices.size() - sourceGeometry.vertices.size());
        triangle[1] += uint32_t(outMerged.vertices.size() - sourceGeometry.vertices.size());
        triangle[2] += uint32_t(outMerged.vertices.size() - sourceGeometry.vertices.size());
        outMerged.triangles.push_back(triangle);
        uint32_t perTriangleMaterialId;
        if(sourceGeometry.perTriangleMaterialId.empty())
          perTriangleMaterialId = element.materialIndex;
        else
          perTriangleMaterialId = sourceGeometry.perTriangleMaterialId[triangleIndex];
        outMerged.perTriangleMaterialId.push_back(perTriangleMaterialId);
      }
    }
  }

  // Compact vertices and recompute the AABB
  processMergedGeometry(outMerged);

  return !outMerged.triangles.empty();
}

// Step 6.4b: bake-vs-triangles trade for the merged geometry of one bone.
// Two-stage cost check: the cheaper estimateOmm* approximation gates the
// expensive ommlod_createOmmProxies call, then the actual OMM size is
// compared against the merged-triangles size; only when both checks favor
// OMM do we replace `outMerged` with the freshly baked OMM proxy and
// commit the new micromaps / micromap materials / micromap geometries.
// On success, lodBoneElements is rewired so the next LOD merges this bone
// as a single OMM proxy element instead of N source elements.  Returns
// true iff a rebake actually happened.
static bool tryRebakeMergedBoneOmm(PerPlantLodContext& pctx, size_t boneIdx, uint32_t elementIndex, PlantElementGeometry& outMerged)
{
  forestgen::Forest& forest      = pctx.bake.forest;
  const bool         useClusters = pctx.bake.useClusters;

  const float targetError = motionErrorToGeometricError(pctx.largestArc, forest.createInfo);

  double approxOmmCount  = estimateOmmApproxCount(forest, outMerged.aabbMin, outMerged.aabbMax, targetError);
  double approxUtriCount = powf(2.f, 2.f * forest.createInfo.lodOmmSubdivisionLevel) * approxOmmCount;
  double approxOmmSizeInBytes = estimateGeometryAccelAndHeaderSizeInBytes(useClusters, 0, 0, 3 * approxOmmCount, approxOmmCount)
                                + estimateOmmArraySizeInBytes(approxOmmCount, approxUtriCount);

  size_t ommTriangleCount = 0;
  for(auto ommIndex : outMerged.ommIndices)
    if(hasOmm(ommIndex))
      ommTriangleCount++;
  size_t nonOmmTriangleCount = outMerged.triangles.size() - ommTriangleCount;
  size_t ommVertexCount      = outMerged.vertices.size() - outMerged.numNonOMMVertices;
  size_t triSizeInBytes =
      (size_t)estimateGeometryAccelAndHeaderSizeInBytes(useClusters, (double)outMerged.numNonOMMVertices, (double)nonOmmTriangleCount,
                                                        (double)ommVertexCount, (double)ommTriangleCount);

  // Cheap estimate gate: if even the optimistic OMM proxy size loses, skip the bake.
  if(approxOmmSizeInBytes >= (double)triSizeInBytes)
    return false;

  std::vector<uint32_t>  sourceGeometryIndices;
  std::vector<glm::mat4> sourceTransforms;
  std::vector<uint32_t>  sourceMaterialIndices;

  for(int32_t j = 0; j < pctx.simplifiedSkeleton.bones[boneIdx].mergedOriginalIndices.size(); ++j)
  {
    const uint32_t originalBoneIndex = pctx.simplifiedSkeleton.bones[boneIdx].mergedOriginalIndices[j];

    for(uint32_t srcElementIndex : pctx.srcBoneElements[originalBoneIndex])
    {
      const PlantElement& element = forest.elements[srcElementIndex];
      sourceGeometryIndices.push_back(element.geometryIndex[0]);
      sourceTransforms.push_back(element.transform);
      sourceMaterialIndices.push_back(element.materialIndex);
    }
  }
  forestgen::PlantOpacityMicroMapGeometry micromapGeometry = {};
  micromapGeometry.sourceGeometryIndices                   = sourceGeometryIndices;
  micromapGeometry.sourceGeometryTransforms                = sourceTransforms;

  // Library defaults plus the app tuning; node flattening is off, so every OBB leaf is baked.
  ommlod_OmmOptions options           = ommlod_getDefaultOmmOptions();
  options.targetError                 = targetError;
  options.targetOmmSubdivisionLevel   = forest.createInfo.lodOmmSubdivisionLevel;
  options.targetOmmScale              = forest.createInfo.lodOmmScaleFactor;
  options.flags                       = ommlod_OmmFlagTriangle | ommlod_OmmFlagFitLeafPlanes;
  options.superSampleSubdivisionLevel = lodOmmOpacitySuperSampleSubdivisionLevel;
  micromapGeometry.ommsPerProjection  = 1;

  std::vector<forestgen::PlantOpacityMicroMap> micromaps;
  forestgen::PlantElementGeometry ommGeometry = bakeOmmProxies(forest.geometries, sourceGeometryIndices, sourceTransforms,
                                                               sourceMaterialIndices, options, micromaps, micromapGeometry);
  // A failed bake returns an empty geometry; keep the bone's own geometry.
  if(ommGeometry.triangles.empty())
    return false;

  // Re-compute OMM size estimate from the actual bake.
  size_t ommCount   = ommGeometry.triangles.size();
  size_t utrisCount = 0;
  for(const auto& desc : micromaps)
  {
    utrisCount += 1llu << (2 * desc.subdivisionLevel);
  }

  const double ommSizeInBytes = estimateGeometryAccelAndHeaderSizeInBytes(useClusters, 0, 0, (double)ommCount * 3, (double)ommCount)
                                + estimateOmmArraySizeInBytes((double)ommCount, (double)utrisCount);

  // Real estimate gate: if the actual bake doesn't beat triangles, drop it.
  if(ommSizeInBytes >= (double)triSizeInBytes)
    return false;

  micromapGeometry.geometryIndex = (uint32_t)(forest.geometries.size());
  ommGeometry.lod                = 0u;
  ommGeometry.geometryLod        = 1;
  ommGeometry.geometryKind       = useClusters ? eGeometryCluster : eGeometryTriangle;

  registerMicromaps(forest, micromaps, ommGeometry, micromapGeometry, PlantOpacityMicroMap::eMicroMapType_MergedGeometry);

  forest.micromapGeometries.push_back(std::move(micromapGeometry));

  outMerged = std::move(ommGeometry);

  // Lower LOD bones merge this bone through its merged OMM element, not through
  // the source elements.
  for(int32_t originalBoneIndex : pctx.simplifiedSkeleton.bones[boneIdx].mergedOriginalIndices)
    pctx.lodBoneElements[originalBoneIndex].clear();
  assert(pctx.lodBoneElements[pctx.simplifiedSkeleton.bones[boneIdx].originalIndex].empty());
  pctx.lodBoneElements[pctx.simplifiedSkeleton.bones[boneIdx].originalIndex].push_back(elementIndex);
  return true;
}

// Step 6.4c (cluster path): build a CBLAS geometry referencing the shared
// per-bone clusters created at LOD-1 (clusterGeometryIndices), accumulate
// the AABB / lod errors across them, then push one composite element so
// the runtime can hand the CBLAS to the cluster acceleration path.  No-op
// (no element appended) when no cluster geometry exists for any of this
// bone's mergedOriginalIndices.
static void emitMergedClusterElementForLod(PerPlantLodContext& pctx, uint32_t lod, size_t boneIdx)
{
  forestgen::Forest& forest = pctx.bake.forest;
  forestgen::Plant&  plant  = pctx.plant;

  // create a cblas geometry and element for this lod, referencing the shared clusters
  PlantElementGeometry mergedGeometry;

  mergedGeometry.lod           = lod;
  mergedGeometry.geometryLod   = 0;
  mergedGeometry.skeletonIndex = pctx.plantIndex;
  mergedGeometry.geometryKind  = eGeometryMergedCluster;
  mergedGeometry.aabbMin       = glm::vec3(FLT_MAX);
  mergedGeometry.aabbMax       = glm::vec3(-FLT_MAX);

  for(int32_t j = 0; j < pctx.simplifiedSkeleton.bones[boneIdx].mergedOriginalIndices.size(); ++j)
  {
    const uint32_t originalBoneIndex = pctx.simplifiedSkeleton.bones[boneIdx].mergedOriginalIndices[j];

    uint32_t clusterGeometryIndex = pctx.clusterGeometryIndices[originalBoneIndex];

    if(clusterGeometryIndex == ~0u)
      continue;

    // Track the largest error among all merged clusters.  Clusters are already
    // in plant space, so their errors need no rescaling.
    const PlantElementGeometry& geometry = forest.geometries[clusterGeometryIndex];

    mergedGeometry.lodOmmError    = glm::max(geometry.lodOmmError, mergedGeometry.lodOmmError);
    mergedGeometry.lodNonOmmError = glm::max(geometry.lodNonOmmError, mergedGeometry.lodNonOmmError);

    // add merged bone cluster geometry
    mergedGeometry.clusters.push_back(clusterGeometryIndex);

    mergedGeometry.aabbMin = glm::min(mergedGeometry.aabbMin, geometry.aabbMin);
    mergedGeometry.aabbMax = glm::max(mergedGeometry.aabbMax, geometry.aabbMax);
  }

  if(mergedGeometry.clusters.empty())
    return;

  PlantElement mergedElement;

  mergedElement.type             = eComposite;
  mergedElement.transform        = glm::mat4(1.0f);
  mergedElement.parentIndex      = ~0u;
  mergedElement.branchLevel      = 0;
  mergedElement.materialIndex    = ~0u;
  mergedElement.lod              = lod;
  mergedElement.uniquePlantIndex = pctx.plantIndex;

  mergedElement.boneWeights.push_back({(uint32_t)boneIdx, 1.0f});

  uint32_t geometryIndex = uint32_t(forest.geometries.size());
  forest.geometries.push_back(std::move(mergedGeometry));

  mergedElement.geometryIndex[0] = geometryIndex;
  mergedElement.geometryIndex[1] = geometryIndex;

  // Same value as the elementIndex captured at the top of the bone iteration in
  // buildLodMergedBoneGeometries: forest.elements is not appended to between that
  // capture and this push (only geometries / micromap containers grow).
  uint32_t elementIndex = uint32_t(forest.elements.size());
  plant.lods[lod].elementIndices.push_back(elementIndex);
  forest.elements.push_back(mergedElement);
}

// Step 6.5: compute the per-LOD-N start distance (max of geometry-error and
// motion-error driven cutoffs) and fold it back into plant.lods[lod-1].endDistance,
// monotonically clamped against the previous LOD's end distance so the
// runtime LOD selector never sees decreasing transition distances.
static void finalizeLodTransitionDistances(PerPlantLodContext& pctx, uint32_t lod)
{
  const forestgen::Forest& forest = pctx.bake.forest;
  forestgen::Plant&        plant  = pctx.plant;

  // Geo-based distance cutoff depends on world-space error.
  float geoStartDistance = 0.f;
  for(uint32_t ei : plant.lods[lod].elementIndices)
  {
    const PlantElement&         element  = forest.elements[ei];
    const PlantElementGeometry& geometry = forest.geometries[element.geometryIndex[0]];

    const glm::mat4& transform = plant.transform * element.transform;
    float            scale     = glm::length(transform[0]);

    float startDistance = geometricErrorToDistance(geometry.lodOmmError, geometry.lodNonOmmError, scale, forest.createInfo);
    geoStartDistance = std::max(geoStartDistance, startDistance);
  }

  // Motion arc based cutoff.  The animation fitting error is deliberately left
  // out: slightly different animation magnitudes due to skeleton simplification
  // are far less visible than merged geometry, and animation blending hides the
  // transitions.  Accounting for it properly would mean including it in the
  // error metric of the greedy instance merging, recomputing the fitting error
  // of all merge candidates after each accepted merge, and selecting LODs on the
  // combined merging + animation error.
  float animStartDistance = motionErrorToDistance(pctx.largestArc, pctx.plantTransformScale, forest.createInfo);

  // Back out scale. The final end distances are adjusted for instanced scale.
  plant.lods[lod - 1].scale       = pctx.extentScale;
  plant.lods[lod - 1].endDistance = glm::max(geoStartDistance, animStartDistance) / pctx.extentScale;
  // Make sure LOD distances are non-decreasing.
  if(lod > 1)
  {
    plant.lods[lod - 1].endDistance = glm::max(plant.lods[lod - 1].endDistance, plant.lods[lod - 2].endDistance);
  }
}

// Step 6.6: post-LOD-loop assignments for the plant: the animation-skip
// distance (last LOD's grouping cutoff), the stamping fallback distance, and
// the per-plant stampStartDistance / animationEndDistance accessors that the
// runtime needs.  Stamping is forced off (infinite distance) for medium-or-
// larger plants and for the bake-only group mode.
static void finalizePerPlantLodTransitions(PerPlantLodContext& pctx)
{
  const forestgen::Forest& forest = pctx.bake.forest;
  forestgen::Plant&        plant  = pctx.plant;
  PlantInfo&               info   = pctx.info;

  // The animation cutoff distance. mergeRecords is empty when the bone-merge
  // schedule could not be built (see initPerPlantContext).
  const float skipArc = info.mergeRecords.empty() ? 0.f : info.mergeRecords.back().arcLength;
  float skipAnimationDistance = motionSkipErrorToDistance(skipArc, pctx.plantTransformScale, forest.createInfo) / pctx.extentScale;
  float stampingDistance = pctx.plantHeight
                           * getLodDistanceFactor(forest.createInfo.terrainStampingDisplacementErrorInPixels,
                                                  forest.createInfo.referenceViewportHeightInPixels)
                           / pctx.extentScale;

  // The end distance of the last lod indicates when grouping may start
  plant.lods[PLANT_LODS - 1].scale       = pctx.extentScale;
  plant.lods[PLANT_LODS - 1].endDistance = glm::max(plant.lods[PLANT_LODS - 2].endDistance, skipAnimationDistance);

  // Stamp-only mode has no group geometry, so individual plants remain active
  // until stamping begins. BakeAndStamp must retain the earlier LOD/group
  // transition; forcing it to stampingDistance makes the group interval empty.
  if(forest.createInfo.groupMode == forestgen::ForestCreateInfo::eGroupMode_Stamp)
    plant.lods[PLANT_LODS - 1].endDistance = glm::max(plant.lods[PLANT_LODS - 1].endDistance, stampingDistance);

  plant.animationEndDistance = skipAnimationDistance;
  // For stamping, the lodding is based purely on plant height. Bake-only mode uses infinite distance so stamping never activates.
  plant.stampStartDistance = (forest.createInfo.groupMode == forestgen::ForestCreateInfo::eGroupMode_Bake) ?
                                 std::numeric_limits<float>::infinity() :
                                 stampingDistance;

  if(plant.type >= forestgen::eMedium)
    plant.stampStartDistance = std::numeric_limits<float>::infinity();
}

// Step 7: destroy the ommlod simplifiers built in step 1.  Pair: simplifier
// is created in initPerPlantContext, destroyed here.  Null entries (build
// failed in phase 1) are explicitly skipped.
//
// Reads/Writes: ctx.geometrySimplifiers[*].simplifier.
static void destroySimplifiers(LodBakeContext& ctx)
{
  for(auto& itr : ctx.geometrySimplifiers)
  {
    if(itr.second.simplifier)
      ommlod_destroySimplifier(itr.second.simplifier);
    itr.second.simplifier = nullptr;
  }
}

// LodSolver::solve --- evaluate one small-world error candidate and commit
// if it improves on the running best.  Per-call scratch (m_run*) is reset
// at the top; persistent best (m_best*) lives across calls.  Returns true
// iff this run won.
bool LodSolver::solve(float smallWorldError)
{
  // Reset per-solve scratch.  Committed state stays in m_ctx.  Note that
  // m_elementSolveCache is deliberately NOT reset: its contents are the same
  // for every small-world error, which is the point of caching it.
  m_runPendingOmm.clear();
  m_runPendingLods.assign(m_ctx.forest.uniquePlants.size(), {});
  if(m_elementSolveCache.size() != m_ctx.forest.uniquePlants.size())
    m_elementSolveCache.resize(m_ctx.forest.uniquePlants.size());
  m_totalLodSizeInBytes = 0.0;
  m_runLodAssetBytes    = 0.0;
  m_runLodClasBytes     = 0.0;
  m_runOmmBytes         = 0.0;
  m_runInstanceBytes    = 0.0;

  PLANT_LOD_PROF_COUNT(solveCount, 1);

  // -------- Step 1: pick OMM-vs-triangles per source geometry --------
  {
    PLANT_LOD_PROF_SCOPE(chooseTotal);
    chooseOmmVsTriangles(smallWorldError);
  }

  // -------- Step 2: per-plant DP cost model --------
  {
    PLANT_LOD_PROF_SCOPE(evalTotal);
    evaluateRunCost();
  }

  // -------- Step 3: commit if better than running best --------
  PLANT_LOD_PROF_SCOPE(commitBestTotal);
  return commitBestIfBetter();
}

// LodSolver::chooseOmmVsTriangles --- for every source geometry whose
// simplifier survived phase 1, decide whether OMM proxies or simplified
// triangles win at this smallWorldError.  Winning OMM proxies are staged
// into m_runPendingOmm so commitBestIfBetter can swap them into
// ctx.geometrySimplifiers when this run beats the running best.
void LodSolver::chooseOmmVsTriangles(float smallWorldError)
{
  forestgen::Forest&                forest              = m_ctx.forest;
  const bool                        useClusters         = m_ctx.useClusters;
  const BakerConfig&                config              = m_ctx.config;
  std::map<uint32_t, GeometryInfo>& geometrySimplifiers = m_ctx.geometrySimplifiers;

  using GeometryEntry = std::pair<const uint32_t, GeometryInfo>;
  std::vector<GeometryEntry*> geometryEntries;
  geometryEntries.reserve(geometrySimplifiers.size());
  for(auto& entry : geometrySimplifiers)
    geometryEntries.push_back(&entry);

  // Each source geometry is independent.  Workers produce indexed scratch; the
  // serial fold below accumulates in std::map traversal order so the cost sums
  // and pending-map commits are deterministic.
  std::vector<RunPendingOmm> pendingOmms(geometryEntries.size());
  parallelForDynamic(geometryEntries.size(), m_ctx.geometryThreadCount.get(), [&](size_t workIndex) {
    GeometryEntry& it                  = *geometryEntries[workIndex];
    uint32_t       sourceGeometryIndex = it.first;
    GeometryInfo&  info                = it.second;

    if(!info.simplifier)
      return;  // Build failed earlier (see warning); can't estimate without a schedule.

    const float                targetError    = smallWorldError / info.maxElementTransformScale;
    ommlod_SimplificationLevel simplification = ommlod_getSimplificationAtError(info.simplifier, targetError);
    if(simplification.triangleCount == 0)
      return;  // Nothing to simplify; avoid division by zero below.

    // Acceleration-structure size of the simplified triangle mesh at this error;
    // used for the per-triangle source cost passed to ommlod below.
    double geometrySizeInBytes = estimateGeometryAccelSizeInBytes(useClusters, (double)simplification.vertexCount,
                                                                  (double)simplification.triangleCount, 0, 0);

    // Generate OMM from simplified geometry (same LOD as triangle path) for consistent baking source
    auto     itr2          = info.materials.begin();
    uint32_t materialIndex = itr2->first;

    const PlantElementGeometry& originalGeometry = forest.geometries[sourceGeometryIndex];

    const std::vector<forestgen::PlantElementGeometry>* bakingGeometriesPtr = nullptr;
    std::vector<forestgen::PlantElementGeometry>        bakingGeometries;
    std::vector<uint32_t>                               bakingGeometryIndices;
    size_t                                              bakingTriangleCount;

    forestgen::PlantOpacityMicroMapGeometry micromapGeometry = {};
    micromapGeometry.sourceGeometryTransforms                = {glm::mat4(1.0f)};

    ommlod_OmmOptions options           = ommlod_getDefaultOmmOptions();
    options.targetError                 = targetError;
    options.targetOmmSubdivisionLevel   = forest.createInfo.lodOmmSubdivisionLevel;
    options.targetOmmScale              = forest.createInfo.lodOmmScaleFactor;
    options.superSampleSubdivisionLevel = lodOmmOpacitySuperSampleSubdivisionLevel;

    if(lodOmmBakeFromSource)
    {
      bakingGeometriesPtr                    = &forest.geometries;
      bakingGeometryIndices                  = {sourceGeometryIndex};
      micromapGeometry.sourceGeometryIndices = {sourceGeometryIndex};
      bakingTriangleCount                    = originalGeometry.triangles.size();
      if(bakingTriangleCount == 0)
        return;
    }
    else
    {
      bakingGeometries.resize(1);
      forestgen::PlantElementGeometry& geometryForOmm = bakingGeometries.back();
      const uint32_t*                  perTriangleMaterialId =
          originalGeometry.perTriangleMaterialId.empty() ? nullptr : originalGeometry.perTriangleMaterialId.data();
      geometryForOmm.triangles.resize(originalGeometry.triangles.size());
      if(perTriangleMaterialId)
        geometryForOmm.perTriangleMaterialId.resize(originalGeometry.triangles.size());
      // Reduce triangle count first, then bake OMM proxies on the simplified mesh.
      // The simplifier preserves topology so per-triangle material ids are remapped
      // 1:1 (kept in geometryForOmm.perTriangleMaterialId).
      size_t simplifiedTriCount;
      {
        PLANT_LOD_PROF_SCOPE(chooseSimplify);
        simplifiedTriCount = ommlod_simplify((uint32_t*)geometryForOmm.triangles.data(),
                                             perTriangleMaterialId ? geometryForOmm.perTriangleMaterialId.data() : nullptr,
                                             info.simplifier, (const uint32_t*)originalGeometry.triangles.data(),
                                             originalGeometry.triangles.size() * 3, perTriangleMaterialId, targetError);
      }
      geometryForOmm.triangles.resize(simplifiedTriCount);
      if(perTriangleMaterialId)
        geometryForOmm.perTriangleMaterialId.resize(simplifiedTriCount);
      geometryForOmm.vertices = originalGeometry.vertices;
      // The OMM sparse samples are baked from this mesh, so its normals shade
      // trunks at trace time; recompute them for the simplified surface.
      recomputeBarkVertexNormals(forest, geometryForOmm);
      {
        PLANT_LOD_PROF_SCOPE(chooseProcessMerged);
        processMergedGeometry(geometryForOmm);
      }
      geometryForOmm.geometryKind      = forestgen::eGeometryTemporary;  // OMM baking reference only, not for rendering
      geometryForOmm.numNonOMMVertices = (uint32_t)geometryForOmm.vertices.size();  // pure triangle mesh, no OMMs
      geometryForOmm.aabbMin           = originalGeometry.aabbMin;
      geometryForOmm.aabbMax           = originalGeometry.aabbMax;
      bakingGeometriesPtr              = &bakingGeometries;
      bakingGeometryIndices            = {0u};
      bakingTriangleCount              = geometryForOmm.triangles.size();

      // Leave source geometry indices empty to indicate that the pending simplified geometry is the baking source
    }

    // One sparse block (ommSparseBlockSize bytes) per 32 samples, 1 bit per subsample
    options.bitsPerMicrotriOuter =
        float(config.ommSparseBlockSize * 8) / 32.f + float(1 << (2 * lodOmmOpacitySuperSampleSubdivisionLevel));
    options.bitsPerMicrotriInner = averageShadingMicroTriangleSizeInBytes * 8;
    options.bytesPerTriangleOmm =
        estimateGeometryAccelSizeInBytes(useClusters, 0, 0, 3, 1) * info.referenceCount + config.ommMetadataSize;
    options.bytesPerTriangleSource = (geometrySizeInBytes / simplification.triangleCount) * info.referenceCount;

    if(useClusters)
    {
      options.bytesPerTriangleSource +=
          (estimateCBlasAccelSizeInBytes((double)simplification.triangleCount, 0) / simplification.triangleCount) * info.referenceCount;
    }

    // With ommlod_OmmFlagEnableNodeFlattening the library decides per OBB node whether baking
    // or flattening is cheaper from the bit / byte estimates above (small nodes flatten cheaper).
    options.flags = ommlod_OmmFlagTriangle | ommlod_OmmFlagEnableNodeFlattening | ommlod_OmmFlagFitLeafPlanes;
    micromapGeometry.ommsPerProjection = 1;

    // Bake an OMM proxy for this source geometry in its own space; every element
    // that references it shares the result.  A library failure
    // leaves ommGeometry empty so the bake-vs-simplified comparison below falls
    // through to the simplified path.
    std::vector<forestgen::PlantOpacityMicroMap> micromaps;
    const std::vector<uint32_t>                  bakingMaterialIndices(bakingGeometryIndices.size(), materialIndex);
    forestgen::PlantElementGeometry              ommGeometry =
        bakeOmmProxies(*bakingGeometriesPtr, bakingGeometryIndices, micromapGeometry.sourceGeometryTransforms,
                       bakingMaterialIndices, options, micromaps, micromapGeometry,
                       {PLANT_LOD_PROF_SINK(chooseOmmProxies), PLANT_LOD_PROF_SINK(chooseOmmToGeom)});

    // Only use the OMM geometry when it's smaller than the simplified geometry.
    if(!ommGeometry.triangles.empty() && ommGeometry.triangles.size() < bakingTriangleCount)
    {
      // Omm buffer and data memory
      size_t ommCount  = micromaps.size();
      size_t utriCount = 0;
      for(forestgen::PlantOpacityMicroMap& micromap : micromaps)
        utriCount += 1llu << (2 * micromap.subdivisionLevel);
      size_t ommArraySizeInBytes = size_t(estimateOmmArraySizeInBytes((double)ommCount, (double)utriCount));

      RunPendingOmm& runPending = pendingOmms[workIndex];
      std::swap(runPending.ommGeometry, ommGeometry);
      if(!lodOmmBakeFromSource)
        std::swap(runPending.ommBakingGeometry, bakingGeometries[0]);
      std::swap(runPending.micromaps, micromaps);
      std::swap(runPending.micromapGeometry, micromapGeometry);
      runPending.ommArraySizeInBytes = ommArraySizeInBytes;
      runPending.selected            = true;
    }
  });

  for(size_t workIndex = 0; workIndex < geometryEntries.size(); ++workIndex)
  {
    RunPendingOmm& pending = pendingOmms[workIndex];
    if(!pending.selected)
      continue;

    const size_t ommArraySizeInBytes = pending.ommArraySizeInBytes;
    m_runPendingOmm.emplace(geometryEntries[workIndex]->first, std::move(pending));
    m_totalLodSizeInBytes += ommArraySizeInBytes;
    m_runOmmBytes += ommArraySizeInBytes;
  }
}

// LodSolver::evaluateRunCost --- per-plant DP cost model.  For each unique
// plant, walk the bone-merge schedule, build per-bone AABBs / OMM-vs-tri
// triangle counts, then DP backward across the merge records to find the
// cheapest LOD plan with up to PLANT_LODS-1 levels.  Accumulate the chosen
// plan's bytes into m_run* counters; stage the picked LOD indices into
// m_runPendingLods for commitBestIfBetter.  The actual work is decomposed
// into three private phase helpers; this orchestrator just iterates plants
// and routes each through phases A -> B -> C using a per-plant scratch
// struct (RunCostPlantState).
void LodSolver::evaluateRunCost()
{
  forestgen::Forest&      forest     = m_ctx.forest;
  std::vector<PlantInfo>& plantInfos = m_ctx.plantInfos;

  for(int32_t ti = 0; ti < forest.uniquePlants.size(); ++ti)
  {
    PlantInfo& info = plantInfos[ti];

    // If the bone-merge schedule could not be built (see warning logged earlier),
    // mergeRecords is empty; treat that as a 0-record plant (no LOD solve)
    // rather than underflowing in numRecords.
    if(info.mergeRecords.empty())
      continue;

    RunCostPlantState s{};
    s.plantIndex = (uint32_t)ti;
    s.plant      = &forest.uniquePlants[ti];
    s.info       = &info;
    // Ignore the trailing frozen-animation record of the schedule.
    s.numRecords = info.mergeRecords.size() - kTrailingSyntheticMergeRecords;

    {
      PLANT_LOD_PROF_SCOPE(evalPhaseA);
      computeLodTreeMemSizesForPlant(s);
    }
    {
      PLANT_LOD_PROF_SCOPE(evalDp);
      runBackwardDpForPlant(s);
    }
    {
      PLANT_LOD_PROF_SCOPE(evalCollect);
      collectPlantOptimumAndAccumulate(s);
    }
  }
}

// Phase A of evaluateRunCost: build a per-merge-record memory estimate
// (lodTreeMemSizes) using the OMM-vs-triangles choices already staged into
// m_runPendingOmm.  Walks the bone-merge schedule forward, propagating each
// merge through parentMapping / elementToBoneMapping, and accumulates per-bone
// AABBs + OMM/non-OMM triangle and vertex counts.  Each bone's break-even
// (OMM proxy vs reference triangles) is decided locally based on the same
// approxOmm/triangle estimators used elsewhere in the baker.
void LodSolver::computeLodTreeMemSizesForPlant(RunCostPlantState& s)
{
  forestgen::Forest&                forest              = m_ctx.forest;
  const bool                        useClusters         = m_ctx.useClusters;
  std::map<uint32_t, GeometryInfo>& geometrySimplifiers = m_ctx.geometrySimplifiers;
  forestgen::Plant&                 plant               = *s.plant;
  PlantInfo&                        info                = *s.info;
  const size_t                      numRecords          = s.numRecords;

  // -------- Phase A.1: per-element AABB + per-plant OMM error --------
  //
  // Phase A.2 runs (merge records x elements) times, so everything it would
  // otherwise re-derive per record lives here instead: the simplifier handle,
  // the reciprocal element scale and the staged OMM triangle/vertex counts.
  //
  // Only the OMM overlay depends on the small-world error being probed.  The
  // AABB pass - which transforms every vertex of every element in the plant -
  // does not, so it is built once per plant and reused by every later
  // bracket-search step.
  const size_t            elementCount = plant.lods[0].elementIndices.size();
  PlantElementSolveCache& cache        = m_elementSolveCache[s.plantIndex];
  if(!cache.built)
  {
    PLANT_LOD_PROF_SCOPE(evalPhaseA1);
    cache.infos.assign(elementCount, ElementSolveInfo{});
    cache.bones.resize(elementCount);

    parallelForDynamic(elementCount, m_ctx.geometryThreadCount.get(), [&](size_t ei) {
      uint32_t            elementIndex = plant.lods[0].elementIndices[ei];
      const PlantElement& element      = forest.elements[elementIndex];
      const glm::mat4     transform    = element.transform;
      const float         scale        = glm::length(transform[0]);
      ElementSolveInfo&   elementInfo  = cache.infos[ei];

      cache.bones[ei]               = elementBoneIndex(element, plant.skeletons[0].bones.size());
      elementInfo.transformScale    = scale;
      elementInfo.invTransformScale = (scale != 0.f) ? 1.f / scale : 0.f;
      elementInfo.geometryIndex     = element.geometryIndex[0];

      for(const auto& vertex : forest.geometries[element.geometryIndex[0]].vertices)
      {
        glm::vec3 position  = glm::vec3(transform * glm::vec4(vertex.position, 1.f));
        elementInfo.aabbMax = glm::max(elementInfo.aabbMax, position);
        elementInfo.aabbMin = glm::min(elementInfo.aabbMin, position);
      }

      auto itr = geometrySimplifiers.find(element.geometryIndex[0]);
      assert(itr != geometrySimplifiers.end());
      elementInfo.simplifier = (itr != geometrySimplifiers.end()) ? itr->second.simplifier : nullptr;
    });

    cache.built = true;
  }

  s.elementInfos         = &cache.infos;
  s.elementToBoneMapping = &cache.bones;

  // Per-run OMM overlay: which source geometries the current run staged an OMM
  // proxy for, and the counts that go with them.
  for(size_t ei = 0; ei < elementCount; ei++)
  {
    ElementSolveInfo& elementInfo = cache.infos[ei];
    elementInfo.hasOmm            = false;

    auto itOmm = m_runPendingOmm.find(elementInfo.geometryIndex);
    if(itOmm != m_runPendingOmm.end() && !itOmm->second.ommGeometry.triangles.empty())
    {
      const PlantElementGeometry& ommGeometry = itOmm->second.ommGeometry;
      // Track the largest OMM error across all merged elements (drives geoStartDistance in phase B).
      s.lodOmmError = glm::max(elementInfo.transformScale * ommGeometry.lodOmmError, s.lodOmmError);

      elementInfo.hasOmm              = true;
      elementInfo.ommTriangleCount    = (uint32_t)itOmm->second.micromaps.size();
      elementInfo.nonOmmTriangleCount = (uint32_t)ommGeometry.triangles.size() - elementInfo.ommTriangleCount;
      elementInfo.ommVertexCount      = (uint32_t)ommGeometry.vertices.size() - ommGeometry.numNonOMMVertices;
      elementInfo.nonOmmVertexCount   = ommGeometry.numNonOMMVertices;
    }
  }

  s.lodTreeMemSizes.assign(numRecords, LodTreeMemSizes{});

  const size_t boneCount = plant.skeletons[0].bones.size();

  // Resolve the whole merge schedule up front, so that "which bone owns element
  // e at record r" is a lookup instead of a replay of the schedule.  Each bone
  // records the target it merges into and the record at which that happens (a
  // union-find over the parent chain, since a bone's effective parent is its
  // nearest not-yet-merged ancestor).  Because a bone always merges into one
  // that is still live, the per-element chain of merge records is strictly
  // increasing, so a record range can be processed with a forward cursor --
  // which is what lets the tally below run in parallel.
  std::vector<uint32_t> mergeTargetOf(boneCount, ~0u);
  std::vector<uint32_t> mergeRecordOf(boneCount, ~0u);
  {
    PLANT_LOD_PROF_SCOPE(evalPhaseAResolve);
    std::vector<uint32_t> parentMapping(boneCount);
    std::vector<uint8_t>  merged(boneCount, 0);
    for(size_t bi = 0; bi < boneCount; bi++)
      parentMapping[bi] = plant.skeletons[0].bones[bi].parentIndex;

    for(size_t mergeIdx = 0; mergeIdx < numRecords; ++mergeIdx)
    {
      const uint32_t toMerge = info.mergeRecords[mergeIdx].toMerge;
      if(toMerge == ~0u || toMerge >= boneCount || merged[toMerge])
        continue;

      uint32_t mergeTo = parentMapping[toMerge];
      while(mergeTo != ~0u && merged[mergeTo])
        mergeTo = parentMapping[mergeTo];

      // A bone whose whole ancestor chain is gone has nowhere to move its
      // elements; leave it in place rather than scattering them to ~0u.
      if(mergeTo == ~0u)
        continue;

      mergeTargetOf[toMerge] = mergeTo;
      mergeRecordOf[toMerge] = (uint32_t)mergeIdx;
      parentMapping[toMerge] = mergeTo;
      merged[toMerge]        = 1;
    }
  }

  // -------- Phase A.2: tally per-record sizes --------
  //
  // Records are independent, so hand contiguous ranges to workers: each one
  // seeds its element->bone cursor by chasing the merge chains up to the start
  // of its range and then advances incrementally.  This tally is the dominant
  // cost of the bracket search on a large plant family, and the family loop
  // leaves most of the machine idle once the cheap families retire.
  const size_t recordThreadCount = std::max<size_t>(1, std::min(m_ctx.geometryThreadCount.get(), numRecords));
  const size_t recordChunkCount =
      (recordThreadCount == 1) ? 1 : std::min(numRecords, std::max<size_t>(recordThreadCount, recordThreadCount * 4));
  const size_t recordsPerChunk = (numRecords + recordChunkCount - 1) / recordChunkCount;

  PLANT_LOD_PROF_SCOPE(evalPhaseAParallel);
  parallelForDynamic(recordChunkCount, recordThreadCount, [&](size_t chunkIndex) {
    const size_t firstRecord = chunkIndex * recordsPerChunk;
    if(firstRecord >= numRecords)
      return;
    const size_t lastRecord = std::min(numRecords, firstRecord + recordsPerChunk);

    // Per-worker scratch.  `touchedBones` lists the bones that actually received
    // an element in the current record, so both the reset and the size
    // aggregation stay proportional to live bones instead of to the bone count.
    std::vector<BoneGeometryStats> boneInfos(boneCount, BoneGeometryStats{});
    std::vector<uint8_t>           boneTouched(boneCount, 0);
    std::vector<uint32_t>          touchedBones;
    touchedBones.reserve(boneCount);

    // Seed the cursor at firstRecord by chasing each element's merge chain.
    std::vector<uint32_t> elementBone(elementCount);
    for(size_t ei = 0; ei < elementCount; ei++)
    {
      uint32_t bone = (*s.elementToBoneMapping)[ei];
      while(mergeRecordOf[bone] < firstRecord)
        bone = mergeTargetOf[bone];
      elementBone[ei] = bone;
    }

    for(size_t mergeIdx = firstRecord; mergeIdx < lastRecord; ++mergeIdx)
    {
      float arcError             = info.mergeRecords[mergeIdx].arcLength;
      float mergeSmallWorldError = motionErrorToGeometricError(arcError, forest.createInfo);

      {
        PLANT_LOD_PROF_SCOPE(evalPhaseAInner);
        PLANT_LOD_PROF_COUNT(simplificationAtErrorCalls, elementCount);
        for(uint32_t boneIndex : touchedBones)
        {
          boneInfos[boneIndex]   = BoneGeometryStats{};
          boneTouched[boneIndex] = 0;
        }
        touchedBones.clear();

        for(size_t ei = 0; ei < elementCount; ei++)
        {
          // Advance this element's cursor past every bone that has merged by
          // now; amortized O(1) because the chain is walked once per chunk.
          uint32_t boneIndex = elementBone[ei];
          while(mergeRecordOf[boneIndex] <= mergeIdx)
            boneIndex = mergeTargetOf[boneIndex];
          elementBone[ei] = boneIndex;

          const ElementSolveInfo& elementInfo = (*s.elementInfos)[ei];

          BoneGeometryStats& boneInfo = boneInfos[boneIndex];
          if(!boneTouched[boneIndex])
          {
            boneTouched[boneIndex] = 1;
            touchedBones.push_back(boneIndex);
          }

          boneInfo.aabbMax = glm::max(boneInfo.aabbMax, elementInfo.aabbMax);
          boneInfo.aabbMin = glm::min(boneInfo.aabbMin, elementInfo.aabbMin);

          if(elementInfo.hasOmm)
          {
            boneInfo.ommTriangleCount += elementInfo.ommTriangleCount;
            boneInfo.nonOmmTriangleCount += elementInfo.nonOmmTriangleCount;
            boneInfo.ommVertexCount += elementInfo.ommVertexCount;
            boneInfo.nonOmmVertexCount += elementInfo.nonOmmVertexCount;
          }
          else
          {
            float geometricError = mergeSmallWorldError * elementInfo.invTransformScale;
            ommlod_SimplificationLevel simplification = ommlod_getSimplificationAtError(elementInfo.simplifier, geometricError);
            boneInfo.nonOmmTriangleCount += simplification.triangleCount;
            boneInfo.nonOmmVertexCount += simplification.vertexCount;
          }
        }
      }

      LodTreeMemSizes sizes = {};

      // Compute aggregate plant size
      {
        PLANT_LOD_PROF_SCOPE(evalPhaseABoneAgg);
        for(uint32_t bi : touchedBones)
        {
          const BoneGeometryStats& boneInfoEntry = boneInfos[bi];

          // skip empty bones
          if(boneInfoEntry.ommTriangleCount + boneInfoEntry.nonOmmTriangleCount == 0)
            continue;

          // Estimate omm count based on error target; multiplied by 2 to add a safety margin
          // (target error is an upper bound, so the true OMM count can be larger).
          double approxOmmCount = estimateOmmApproxCount(forest, boneInfoEntry.aabbMin, boneInfoEntry.aabbMax, mergeSmallWorldError);
          approxOmmCount *= 2.f;

          double approxUtriCount           = powf(2.f, 2.f * forest.createInfo.lodOmmSubdivisionLevel) * approxOmmCount;
          double approxOmmArraySizeInBytes = estimateOmmArraySizeInBytes(approxOmmCount, approxUtriCount);
          double approxOmmSizeInBytes =
              estimateGeometryAccelAndHeaderSizeInBytes(useClusters, 0, 0, approxOmmCount * 3, approxOmmCount);
          double referenceTriAccelSizeInBytes = estimateGeometryAccelAndHeaderSizeInBytes(
              useClusters, (double)boneInfoEntry.nonOmmVertexCount, (double)boneInfoEntry.nonOmmTriangleCount,
              (double)boneInfoEntry.ommVertexCount, (double)boneInfoEntry.ommTriangleCount);

          // Consider baking the merged instance into OMMs
          if(forest.createInfo.enableMergedOmmBaking && mergeSmallWorldError > 0
             && (approxOmmSizeInBytes + approxOmmArraySizeInBytes < referenceTriAccelSizeInBytes))
          {
            // add OMM array memory + OMM triangle memory
            sizes.geometrySizeInBytes += approxOmmSizeInBytes;
            sizes.ommArraySizeInBytes += approxOmmArraySizeInBytes;

            if(useClusters)
            {
              sizes.cblasSizeInBytes +=
                  estimateClasCount(0, approxOmmCount) * averageClasPrimitiveSizeInBytes + averageCblasHeaderSizeInBytes;
            }
          }
          else
          {
            sizes.geometrySizeInBytes += (size_t)referenceTriAccelSizeInBytes;

            if(useClusters)
            {
              sizes.cblasSizeInBytes +=
                  (size_t)estimateClasCount((double)boneInfoEntry.nonOmmTriangleCount, (double)boneInfoEntry.ommTriangleCount) * averageClasPrimitiveSizeInBytes
                  + averageCblasHeaderSizeInBytes;
            }
          }
        }
      }

      s.lodTreeMemSizes[mergeIdx] = sizes;
    }
  });
}

// Phase B of evaluateRunCost: backward DP across merge records.  For each
// (k, n) (k = current merge record, n = remaining LOD levels to place),
// dpCache[k][n] picks the cheapest forward LOD-transition target, building
// the optimal LOD plan with at most PLANT_LODS-1 plant-level LODs.  Hero
// plant (k==0) is free, so its DP entry only pays for instance / OMM /
// CLAS bytes within its own annulus.  finalEndDistance and plantTransformScale
// are exposed on `s` because phase C reuses them when accumulating the run
// counters.
void LodSolver::runBackwardDpForPlant(RunCostPlantState& s)
{
  forestgen::Forest& forest      = m_ctx.forest;
  const bool         useClusters = m_ctx.useClusters;
  forestgen::Plant&  plant       = *s.plant;
  PlantInfo&         info        = *s.info;
  const size_t       numRecords  = s.numRecords;

  // optimal solution grid; second dimension denotes LODs remaining to be generated to the left (bookkeeping)
  s.dpCache.resize(numRecords);

  s.plantTransformScale = glm::length(plant.transform[0]);

  // Geo-based distance cutoff depends on world-space OMM error. The triangle
  // meshes are adjusted to the target error level so they don't add a separate
  // start distance.
  const float geoStartDistance = geometricErrorToDistance(s.lodOmmError, 0, s.plantTransformScale, forest.createInfo);

  const PlantElementGeometry& finalGeometry = forest.geometries[info.finalLodGeometryIndex];
  const float geoEndDistance = geometricErrorToDistance(finalGeometry.lodOmmError, finalGeometry.lodNonOmmError,
                                                        s.plantTransformScale, forest.createInfo);
  // The distance at which the whole plant is approximated by a single instance.
  const float motionEndDistance =
      motionErrorToDistance(info.mergeRecords[numRecords - 1].arcLength, s.plantTransformScale, forest.createInfo);
  // The distance at which the whole plant is approximated by a single 3-OMM element.
  s.finalEndDistance = std::max(geoEndDistance, motionEndDistance);

  // The DP body is O(records^2 * PLANT_LODS).  The transition radius and the
  // annulus area only depend on the record index, and the annulus is a
  // difference of two disc areas, so precompute the per-record discs once and
  // turn the inner loop into a subtraction.
  std::vector<double> recordCircleArea(numRecords);  // disc area at the record's clamped transition radius
  for(size_t l = 0; l < numRecords; l++)
  {
    const float r = std::max(motionErrorToDistance(info.mergeRecords[l].arcLength, s.plantTransformScale, forest.createInfo),
                             geoStartDistance);
    recordCircleArea[l] = circleArea(r);
  }
  // Record 0 (hero) is the one case that is not clamped to geoStartDistance.
  const double heroCircleArea =
      circleArea(motionErrorToDistance(info.mergeRecords[0].arcLength, s.plantTransformScale, forest.createInfo));
  const double finalCircleArea = circleArea(std::max(s.finalEndDistance, geoStartDistance));

  // work from last to first
  for(size_t k = numRecords - 1; k < numRecords; k--)
  {
    // hero plant is free
    LodTreeMemSizes sizes = (k != 0) ? s.lodTreeMemSizes[k] : LodTreeMemSizes{};

    const double r0CircleArea  = k ? recordCircleArea[k] : heroCircleArea;
    const double kElementCount = (double)info.mergeRecords[k].elementCount;

    // for each plant amount
    for(size_t n = 0; n < PLANT_LODS - 1; n++)
    {
      // find optimal solution
      DpCacheEntry best;
      best.memory = best.instanceBytes = best.lodAssetBytes = best.lodClasBytes = best.ommBytes = FLT_MAX;
      best.nextLod                                                                              = ~0u;

      if(n == 0)
      {
        double area          = std::max(0.0, finalCircleArea - r0CircleArea);
        double instanceCount = (double)(area * info.plantDensity) * kElementCount;

        best.instanceBytes = instanceCount * averageElementSizeInBytes;
        if(useClusters)
        {
          best.lodClasBytes  = sizes.geometrySizeInBytes;
          best.lodAssetBytes = sizes.cblasSizeInBytes;
        }
        else
        {
          best.lodClasBytes  = 0;
          best.lodAssetBytes = sizes.geometrySizeInBytes;
        }
        best.ommBytes = sizes.ommArraySizeInBytes;
        best.memory   = best.instanceBytes + best.lodAssetBytes + best.lodClasBytes + best.ommBytes;

        best.nextLod = ~0u;
      }
      else
      {
        for(size_t l = k + 1; l < numRecords; l++)
        {
          double area          = std::max(0.0, recordCircleArea[l] - r0CircleArea);
          double instanceCount = (double)(area * info.plantDensity) * kElementCount;

          DpCacheEntry solution = {};

          solution.instanceBytes = s.dpCache[l][n - 1].instanceBytes + instanceCount * averageElementSizeInBytes;

          if(useClusters && k > 0)
          {
            // For clusters, only the first LOD pays for the CLAS, but each LOD re-uses the same clusters in the lod CBLAS.
            // Here we only account for the CLAS memory increase between this LOD and the next.
            // Hero plant doesn't use the clusters.

            LodTreeMemSizes lastLodSizes = s.lodTreeMemSizes[l];

            // Delta CBLAS memory
            solution.lodAssetBytes =
                s.dpCache[l][n - 1].lodAssetBytes + ((n + 1) * sizes.cblasSizeInBytes - n * lastLodSizes.cblasSizeInBytes);
            // Delta CLAS memory
            solution.lodClasBytes =
                s.dpCache[l][n - 1].lodClasBytes + (sizes.geometrySizeInBytes - lastLodSizes.geometrySizeInBytes);
            // Delta OMM Array memory
            solution.ommBytes = s.dpCache[l][n - 1].ommBytes + (sizes.ommArraySizeInBytes - lastLodSizes.ommArraySizeInBytes);
          }
          else
          {
            // BLAS memory + OMM array memory
            solution.lodAssetBytes = s.dpCache[l][n - 1].lodAssetBytes + sizes.geometrySizeInBytes;
            solution.lodClasBytes  = s.dpCache[l][n - 1].lodClasBytes;  // 0 when !useClusters
            solution.ommBytes      = s.dpCache[l][n - 1].ommBytes + sizes.ommArraySizeInBytes;
          }

          solution.memory = solution.instanceBytes + solution.lodAssetBytes + solution.lodClasBytes + solution.ommBytes;
          solution.nextLod = (uint32_t)l;

          if(solution.memory < best.memory)
            best = solution;
        }
      }

      s.dpCache[k][n] = best;
    }
  }
}

// Phase C of evaluateRunCost: pick the optimal LOD count (bestN) for this
// plant from dpCache[0], reconstruct the LOD plan by chasing nextLod, then
// fold the per-plant bytes into the run-wide accumulators (m_run* and
// m_totalLodSizeInBytes).  Adds the actual full-AABB final-LOD geometry +
// OMM array bytes (the DP only modeled an approximate final LOD) and, for
// stamping group modes, the instance bytes between final and stamping
// distances.
void LodSolver::collectPlantOptimumAndAccumulate(RunCostPlantState& s)
{
  forestgen::Forest& forest     = m_ctx.forest;
  forestgen::Plant&  plant      = *s.plant;
  PlantInfo&         info       = *s.info;
  const size_t       numRecords = s.numRecords;

  // find global optimum, starting with hero plant
  uint32_t bestN = 0;
  for(uint32_t n = 1; n < PLANT_LODS - 1; n++)
  {
    if(s.dpCache[0][n].memory < s.dpCache[0][bestN].memory)
      bestN = n;
  }

  // collect optimal lods
  std::vector<uint32_t> lods;
  uint32_t              r = 0;
  for(uint32_t n = bestN; n <= bestN; n--)
  {
    lods.push_back(r);
    r = s.dpCache[r][n].nextLod;
  }
  lods.push_back((uint32_t)numRecords - 1);  // final OMM lod

  assert(lods.size() >= 2 && lods.size() <= PLANT_LODS);  // at least hero and OMM cross, at most PLANT_LODS

  m_runPendingLods[s.plantIndex] = std::move(lods);

  {
    // Full AABB plant (final LOD) memory from actual geometry + micromaps; add to running estimates (correct for DP's approximate final LOD)
    const PlantElementGeometry& fullAabbGeometry = forest.geometries[info.finalLodGeometryIndex];
    uint32_t                    ommTriCount      = (uint32_t)fullAabbGeometry.triangles.size();
    uint32_t        ommVertCount  = (uint32_t)fullAabbGeometry.vertices.size() - fullAabbGeometry.numNonOMMVertices;
    LodTreeMemSizes fullAabbSizes = {};
    fullAabbSizes.geometrySizeInBytes =
        estimateGeometryAccelAndHeaderSizeInBytes(false, 0., 0., (double)ommVertCount, (double)ommTriCount);
    double approxUtriCount            = powf(2.f, 2.f * forest.createInfo.lodOmmSubdivisionLevel) * (double)ommTriCount;
    fullAabbSizes.ommArraySizeInBytes = estimateOmmArraySizeInBytes((double)ommTriCount, approxUtriCount);
    m_runLodAssetBytes += fullAabbSizes.geometrySizeInBytes;
    m_runOmmBytes += fullAabbSizes.ommArraySizeInBytes;
    m_totalLodSizeInBytes += fullAabbSizes.geometrySizeInBytes + fullAabbSizes.ommArraySizeInBytes;
  }

  if((forest.createInfo.groupMode == forestgen::ForestCreateInfo::eGroupMode_Stamp
      || forest.createInfo.groupMode == forestgen::ForestCreateInfo::eGroupMode_BakeAndStamp)
     && plant.type < forestgen::eMedium)
  {
    // Account for instance memory between final and stamping distances in estimate.
    glm::vec3 stampExtent = plant.transform * glm::vec4((plant.aabbMax - plant.aabbMin), 0);
    float     plantHeight      = stampExtent.y;
    float     stampingDistance = (plantHeight
                              * getLodDistanceFactor(forest.createInfo.terrainStampingDisplacementErrorInPixels,
                                                         forest.createInfo.referenceViewportHeightInPixels)
                              * s.plantTransformScale);

    double instanceBytes = annulusArea(s.finalEndDistance, std::max(stampingDistance, s.finalEndDistance))
                           * (double)info.plantDensity * (double)averageElementSizeInBytes;

    m_runInstanceBytes += instanceBytes;
    m_totalLodSizeInBytes += instanceBytes;
  }

  m_totalLodSizeInBytes += s.dpCache[0][bestN].memory;
  m_runLodAssetBytes += s.dpCache[0][bestN].lodAssetBytes;
  m_runLodClasBytes += s.dpCache[0][bestN].lodClasBytes;
  m_runOmmBytes += s.dpCache[0][bestN].ommBytes;
  m_runInstanceBytes += s.dpCache[0][bestN].instanceBytes;
}

// LodSolver::commitBestIfBetter --- compare this run's total cost against
// the running best.  When this run wins, swap the per-source-geometry OMM
// pending state into ctx.geometrySimplifiers and copy the per-plant LOD
// indices into ctx.plantInfos[*].lodMergeRecords.  Bytes counters are also stored on
// the context for the diagnostic memory estimate.
bool LodSolver::commitBestIfBetter()
{
  if(m_totalLodSizeInBytes < m_bestLodSizeInBytes)
  {
    m_bestLodSizeInBytes       = m_totalLodSizeInBytes;
    m_ctx.bestRunLodAssetBytes = (size_t)m_runLodAssetBytes;
    m_ctx.bestRunLodClasBytes  = (size_t)m_runLodClasBytes;
    m_ctx.bestRunOmmBytes      = (size_t)m_runOmmBytes;
    m_ctx.bestRunInstanceBytes = (size_t)m_runInstanceBytes;

    for(int32_t ti = 0; ti < m_ctx.forest.uniquePlants.size(); ++ti)
    {
      PlantInfo& info = m_ctx.plantInfos[ti];
      info.lodMergeRecords = m_runPendingLods[ti];
    }

    for(auto& itr : m_ctx.geometrySimplifiers)
    {
      uint32_t      geomIndex = itr.first;
      GeometryInfo& info      = itr.second;
      auto          itOmm     = m_runPendingOmm.find(geomIndex);
      if(itOmm != m_runPendingOmm.end())
      {
        std::swap(info.ommGeometry, itOmm->second.ommGeometry);
        std::swap(info.ommBakingGeometry, itOmm->second.ommBakingGeometry);
        std::swap(info.micromaps, itOmm->second.micromaps);
        std::swap(info.micromapGeometry, itOmm->second.micromapGeometry);
      }
      else
      {
        info.ommGeometry       = {};
        info.ommBakingGeometry = {};
        info.micromaps.clear();
        info.micromapGeometry = {};
      }
    }

    return true;
  }

  return false;
}

}  // namespace

namespace {

// Per-call shared state for processFamily.  Each parallel invocation writes
// only to its own slot of `familiesForests` / `familyMemoryEstimates` and to
// disjoint DSU-grouped indices of plantMap / elementMap / geometryMap (a tree,
// element, or geometry can only ever map to a single family by construction
// of `families`), so the only synchronized access is the progress bar block.
struct ProcessFamilyContext
{
  const std::vector<std::vector<uint32_t>>&                  families;
  std::vector<forestgen::Forest>&                            familiesForests;
  forestgen::Forest&                                         forest;
  const std::vector<float>&                                  plantDensities;
  std::vector<std::pair<size_t, size_t>>&                    plantMap;
  std::vector<std::pair<size_t, size_t>>&                    elementMap;
  std::vector<std::pair<size_t, size_t>>&                    geometryMap;
  std::vector<forestgen::CreateInstancesLodsMemoryEstimate>& familyMemoryEstimates;
  const BakerConfig&                                         config;
  GeometryThreadBudget                                       geometryThreadCount;
  std::atomic<size_t>&                                       activeFamilies;

  // Progress-bar state below is shared and must be touched only under progressMutex.
  std::mutex& progressMutex;
  size_t&     totalProcessed;
  size_t      totalPlants;
  size_t      barWidth;
  size_t&     lastBarPos;
};

void processFamily(std::size_t familyIndex, ProcessFamilyContext& ctx)
{
  // Retiring this family frees its share of the geometry-thread budget for the
  // families still running (see GeometryThreadBudget); do it on every exit path.
  struct ActiveFamilyGuard
  {
    std::atomic<size_t>& counter;
    ~ActiveFamilyGuard() { counter.fetch_sub(1, std::memory_order_relaxed); }
  } activeFamilyGuard{ctx.activeFamilies};

  const std::vector<uint32_t>& fam = ctx.families[familyIndex];
  assert(!fam.empty());  // groupPlantsBySharedGeometry drops the empty buckets

  forestgen::Forest& familyForest = ctx.familiesForests[familyIndex];
  familyForest.createInfo         = ctx.forest.createInfo;
  familyForest.size               = ctx.forest.size;
  familyForest.maxHeight          = ctx.forest.maxHeight;

  std::vector<float> familyPlantDensities;
  familyPlantDensities.reserve(fam.size());
  for(uint32_t plantIndex : fam)
    familyPlantDensities.push_back(ctx.plantDensities[plantIndex] * ctx.forest.createInfo.plantDensityFactor);

  for(uint32_t plantIndex : fam)
  {
    // assign plant to family forest and get the local index
    ctx.plantMap[plantIndex] = {familyIndex, familyForest.plants.size()};
    forestgen::Plant& plant = ctx.forest.uniquePlants[plantIndex];
    for(int32_t lod = 0; lod < PLANT_LODS; ++lod)
    {
      for(uint32_t& elementIndex : plant.lods[lod].elementIndices)
      {
        if(ctx.elementMap[elementIndex].first == ~0u)
        {
          // assign element to family forest and get the local index
          ctx.elementMap[elementIndex] = {familyIndex, familyForest.elements.size()};

          PlantElement& element    = ctx.forest.elements[elementIndex];
          element.uniquePlantIndex = (uint32_t)familyForest.uniquePlants.size();
          if(element.geometryIndex[0] != ~0u)
          {
            if(ctx.geometryMap[element.geometryIndex[0]].first == ~0u)
            {
              // assign geometry to family forest and get the local index
              ctx.geometryMap[element.geometryIndex[0]] = {familyIndex, familyForest.geometries.size()};
              familyForest.geometries.push_back(std::move(ctx.forest.geometries[element.geometryIndex[0]]));
            }
            element.geometryIndex[0] = (uint32_t)ctx.geometryMap[element.geometryIndex[0]].second;
          }
          if(element.geometryIndex[1] != ~0u)
          {
            if(ctx.geometryMap[element.geometryIndex[1]].first == ~0u)
            {
              // assign geometry to family forest and get the local index
              ctx.geometryMap[element.geometryIndex[1]] = {familyIndex, familyForest.geometries.size()};
              familyForest.geometries.push_back(std::move(ctx.forest.geometries[element.geometryIndex[1]]));
            }
            element.geometryIndex[1] = (uint32_t)ctx.geometryMap[element.geometryIndex[1]].second;
          }
          familyForest.elements.push_back(std::move(element));
        }
        elementIndex = (uint32_t)ctx.elementMap[elementIndex].second;
      }
    }
    familyForest.uniquePlants.push_back(std::move(plant));
  }

  createInstancesLods(ctx.forest.createInfo.useLodClusters, familyForest, familyPlantDensities, ctx.config,
                      ctx.geometryThreadCount, &ctx.familyMemoryEstimates[familyIndex]);

  // Print carriage return and bar (only when length changes), under lock
  {
    std::lock_guard<std::mutex> lock(ctx.progressMutex);

    ctx.totalProcessed += fam.size();

    // Draw progress bar
    float  progress = static_cast<float>(ctx.totalProcessed) / static_cast<float>(ctx.totalPlants);
    size_t pos      = static_cast<size_t>(ctx.barWidth * progress);

    if(pos != ctx.lastBarPos)
    {
      ctx.lastBarPos = pos;
      printf("\r[");
      for(size_t i = 0; i < ctx.barWidth; ++i)
        printf("%c", (i < pos) ? '=' : (i == pos) ? '>' : ' ');
      printf("] %zu/%zu (%.1f%%)", ctx.totalProcessed, ctx.totalPlants, progress * 100.0f);
      fflush(stdout);
    }
  }
}

// Per-call read/write views for scatterFamilyIntoMergedForest.  Each parallel
// invocation moves out of its source family forest (`familiesForests[fi]`) into
// pre-sized merged containers at `base*` offsets that are guaranteed to be
// disjoint across families (computed by exclusive prefix sum upstream).
struct ScatterMergeContext
{
  std::vector<forestgen::Forest>&            familiesForests;
  const std::vector<std::vector<uint32_t>>&  families;
  const std::vector<uint32_t>&               basePlant;
  const std::vector<uint32_t>&               baseElement;
  const std::vector<uint32_t>&               baseGeometry;
  const std::vector<uint32_t>&               baseMicromap;
  const std::vector<uint32_t>&               baseMicromapMaterial;
  const std::vector<uint32_t>&               baseMicromapGeometry;
  std::vector<forestgen::Plant>&             mergedPlants;
  std::vector<PlantElement>&                 mergedElements;
  std::vector<PlantElementGeometry>&         mergedGeometries;
  std::vector<PlantOpacityMicroMap>&         mergedMicromaps;
  std::vector<PlantOpacityMicroMapMaterial>& mergedMicromapMaterials;
  std::vector<PlantOpacityMicroMapGeometry>& mergedMicromapGeometries;
};

void scatterFamilyIntoMergedForest(std::size_t fi, const ScatterMergeContext& ctx)
{
  // Moved, not copied: the family forests are dropped after the merge, and a
  // copy would hold every baked geometry twice at the bake's memory peak.
  forestgen::Forest& src = ctx.familiesForests[fi];

  const uint32_t bt  = ctx.basePlant[fi];
  const uint32_t be  = ctx.baseElement[fi];
  const uint32_t bg  = ctx.baseGeometry[fi];
  const uint32_t bm  = ctx.baseMicromap[fi];
  const uint32_t bmm = ctx.baseMicromapMaterial[fi];
  const uint32_t bmg = ctx.baseMicromapGeometry[fi];

  // Trees: patch LOD element indices
  for(uint32_t i = 0; i < src.uniquePlants.size(); ++i)
  {
    forestgen::Plant t = std::move(src.uniquePlants[i]);
    for(int32_t lod = 0; lod < PLANT_LODS; ++lod)
    {
      for(uint32_t& ei : t.lods[lod].elementIndices)
        ei += be;
    }
    ctx.mergedPlants[ctx.families[fi][i]] = std::move(t);
  }

  // Elements: patch plant and geometry references
  for(uint32_t i = 0; i < src.elements.size(); ++i)
  {
    PlantElement e = std::move(src.elements[i]);
    if(e.geometryIndex[0] != ~0u)
      e.geometryIndex[0] += bg;
    if(e.geometryIndex[1] != ~0u)
      e.geometryIndex[1] += bg;
    e.uniquePlantIndex         = ctx.families[fi][e.uniquePlantIndex];
    ctx.mergedElements[be + i] = std::move(e);
  }

  // Geometries: patch OMM indices, micromap materials (negative ids), per-plant and skeleton indices, cluster refs
  for(uint32_t i = 0; i < src.geometries.size(); ++i)
  {
    PlantElementGeometry g = std::move(src.geometries[i]);

    // Patch per-triangle OMM index to global micromap indices
    if(!g.ommIndices.empty())
    {
      for(uint32_t& ommIdx : g.ommIndices)
      {
        if(hasOmm(ommIdx))
          ommIdx += bm;
      }
    }

    // Patch per-triangle material id for micromap materials (sentinel-encoded)
    if(!g.perTriangleMaterialId.empty())
    {
      for(uint32_t& uid : g.perTriangleMaterialId)
      {
        if(isMicromapMaterial(uid))
          uid = encodeMicromapMaterial(decodeMicromapMaterial(uid) + bmm);
      }
    }

    // Patch the skeleton index
    if(g.skeletonIndex != ~0u)
      g.skeletonIndex += bt;

    // Patch cluster geometry references
    for(uint32_t& cgi : g.clusters)
      cgi += bg;

    ctx.mergedGeometries[bg + i] = std::move(g);
  }

  // Micromaps
  for(uint32_t i = 0; i < src.micromap.size(); ++i)
  {
    ctx.mergedMicromaps[bm + i] = std::move(src.micromap[i]);
  }

  // Micromap materials: patch microMapIndex
  for(uint32_t i = 0; i < src.micromapMaterials.size(); ++i)
  {
    PlantOpacityMicroMapMaterial m = std::move(src.micromapMaterials[i]);
    m.microMapIndex += bm;
    ctx.mergedMicromapMaterials[bmm + i] = std::move(m);
  }

  // Micromap geometries: patch geometry and micromap indices and source geometry refs
  for(uint32_t i = 0; i < src.micromapGeometries.size(); ++i)
  {
    PlantOpacityMicroMapGeometry mg = std::move(src.micromapGeometries[i]);
    mg.geometryIndex += bg;
    for(uint32_t& idx : mg.micromaps)
      idx += bm;
    for(uint32_t& sgi : mg.sourceGeometryIndices)
      sgi += bg;
    ctx.mergedMicromapGeometries[bmg + i] = std::move(mg);
  }
}

// Union-Find (DSU) helpers used by groupPlantsBySharedGeometry below.
// `parent` is the parent-pointer array (root-of-self at the roots);
// `rankv` is the union-by-rank counter array. dsuFindRoot does path
// compression on every lookup. dsuUnite is union-by-rank.
static uint32_t dsuFindRoot(std::vector<uint32_t>& parent, uint32_t x)
{
  uint32_t r = x;
  while(r != parent[r])
    r = parent[r];
  // path compression
  while(x != r)
  {
    uint32_t p = parent[x];
    parent[x]  = r;
    x          = p;
  }
  return r;
}

static void dsuUnite(std::vector<uint32_t>& parent, std::vector<uint32_t>& rankv, uint32_t a, uint32_t b)
{
  a = dsuFindRoot(parent, a);
  b = dsuFindRoot(parent, b);
  if(a == b)
    return;
  if(rankv[a] < rankv[b])
    parent[a] = b;
  else if(rankv[a] > rankv[b])
    parent[b] = a;
  else
  {
    parent[b] = a;
    rankv[a]++;
  }
}

// Group unique plants into baking families by shared geometry.  Two plants
// must end up in the same family if any element of either references the
// same geometry index (at any geometry LOD), because a merge applied to
// that geometry by createInstancesLods is visible to every plant that uses
// it.  Implemented as Union-Find over the plantCount nodes; the resulting
// non-empty roots become families, returned from largest to smallest plant
// count (runFamilyLodBakingInParallel refines that order by element count
// before scheduling).
static std::vector<std::vector<uint32_t>> groupPlantsBySharedGeometry(const forestgen::Forest& forest, uint32_t plantCount)
{
  // Build mapping: geometry -> unique plant indices that reference it
  // (via any element, any geometry LOD).
  std::vector<std::vector<uint32_t>> geometryToPlants(forest.geometries.size());
  for(uint32_t e = 0; e < forest.elements.size(); ++e)
  {
    const PlantElement& element    = forest.elements[e];
    const uint32_t      plantIndex = element.uniquePlantIndex;
    if(plantIndex >= plantCount)
      continue;

    for(int32_t gl = 0; gl < PLANT_GEOMETRY_LODS; ++gl)
    {
      const uint32_t g = element.geometryIndex[gl];
      if(g < geometryToPlants.size())
        geometryToPlants[g].push_back(plantIndex);
    }
  }

  // Union-Find (DSU) state. dsuFindRoot / dsuUnite (free helpers above) own
  // the algorithmic primitives; this loop stitches the per-geometry
  // adjacency into the disjoint-set forest.
  std::vector<uint32_t> parent(plantCount);
  std::vector<uint32_t> rankv(plantCount, 0u);
  for(uint32_t i = 0; i < plantCount; ++i)
    parent[i] = i;

  // For each geometry, connect all trees that reference it.
  for(auto& plantsForGeom : geometryToPlants)
  {
    if(plantsForGeom.empty())
      continue;
    std::sort(plantsForGeom.begin(), plantsForGeom.end());
    plantsForGeom.erase(std::unique(plantsForGeom.begin(), plantsForGeom.end()), plantsForGeom.end());
    for(size_t i = 1; i < plantsForGeom.size(); ++i)
      dsuUnite(parent, rankv, plantsForGeom[0], plantsForGeom[i]);
  }

  // Collect plants by family root; the empty buckets are dropped below.
  std::vector<std::vector<uint32_t>> families(plantCount);
  for(uint32_t i = 0; i < plantCount; ++i)
  {
    const uint32_t r = dsuFindRoot(parent, i);
    families[r].push_back(i);
  }

  // Largest families first, then drop the empty buckets.
  std::sort(families.begin(), families.end(),
            [](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) { return a.size() > b.size(); });
  families.erase(std::remove_if(families.begin(), families.end(),
                                [](const std::vector<uint32_t>& family) { return family.empty(); }),
                 families.end());

  return families;
}

// Per-plant uniform density (plants/m^2) derived from the per-type
// maxPlantsPerHectare budget split equally across the unique plants of
// that type.  LOD builder expects plants/m^2; createInfo is per hectare,
// so divide by 1 ha = 10000 m^2.
static std::vector<float> computeUniformPlantDensities(const forestgen::Forest& forest, uint32_t plantCount)
{
  const float hectareToSquareMeter                                = 10000.f;
  uint32_t    uniquePlantCountPerType[forestgen::ePlantTypeCount] = {};
  for(const forestgen::Plant& plant : forest.uniquePlants)
    uniquePlantCountPerType[plant.type]++;

  std::vector<float> plantDensities;
  plantDensities.reserve(forest.uniquePlants.size());
  for(uint32_t i = 0; i < plantCount; ++i)
  {
    const forestgen::Plant& plant            = forest.uniquePlants[i];
    uint32_t                n                = uniquePlantCountPerType[plant.type];
    float                   plantTypeDensity = forest.createInfo.maxPlantsPerHectare[plant.type] / hectareToSquareMeter;
    float                   density          = (n > 0u) ? (plantTypeDensity / float(n)) : 0.f;
    plantDensities.push_back(density);
  }
  return plantDensities;
}

// Splits `forest` into per-family forests, runs createInstancesLods on each
// in parallel via processFamily, and writes the per-family results back into
// `familiesForests` / `familyMemoryEstimates`.  Each family's processFamily
// invocation reads disjoint slots (DSU-grouped trees, elements, geometries)
// of plantMap / elementMap / geometryMap, so the only shared state is the
// progress-bar block (locked under progressMutex).
static void runFamilyLodBakingInParallel(forestgen::Forest&                        forest,
                                         const std::vector<std::vector<uint32_t>>& families,
                                         const std::vector<float>&                 plantDensities,
                                         const BakerConfig&                        config,
                                         std::vector<forestgen::Forest>&           familiesForests,
                                         std::vector<forestgen::CreateInstancesLodsMemoryEstimate>& familyMemoryEstimates)
{
  const uint32_t                         plantCount    = (uint32_t)forest.uniquePlants.size();
  const uint32_t                         elementCount  = (uint32_t)forest.elements.size();
  const uint32_t                         geometryCount = (uint32_t)forest.geometries.size();
  std::vector<std::pair<size_t, size_t>> plantMap(plantCount, {~0u, ~0u});
  std::vector<std::pair<size_t, size_t>> elementMap(elementCount, {~0u, ~0u});
  std::vector<std::pair<size_t, size_t>> geometryMap(geometryCount, {~0u, ~0u});

  // Progress bar synchronization.
  std::mutex   progressMutex;
  size_t       totalProcessed = 0;
  const size_t totalPlants    = plantCount;
  const size_t barWidth       = 40;
  size_t       lastBarPos     = 0;

  const size_t hardwareThreadCount = std::max(size_t(1), static_cast<size_t>(std::thread::hardware_concurrency()));
  const size_t familyThreadCount   = std::max(size_t(1), std::min(families.size(), hardwareThreadCount));

  // Family costs are unbalanced, so the geometry-thread budget follows the
  // families still running rather than being fixed up front (GeometryThreadBudget).
  std::atomic<size_t>        activeFamilies{families.size()};
  const GeometryThreadBudget geometryThreadCount{hardwareThreadCount, &activeFamilies};

  ProcessFamilyContext processFamilyCtx{families,       familiesForests,     forest,         plantDensities,
                                        plantMap,       elementMap,          geometryMap,    familyMemoryEstimates,
                                        config,         geometryThreadCount, activeFamilies, progressMutex,
                                        totalProcessed, totalPlants,         barWidth,       lastBarPos};

  // Largest families first: the long pole must start immediately, and with the
  // adaptive budget above it also gets the cores freed by the ones that finish.
  std::vector<size_t> familyOrder(families.size());
  for(size_t i = 0; i < families.size(); ++i)
    familyOrder[i] = i;
  std::vector<uint64_t> familyWork(families.size(), 0);
  for(size_t i = 0; i < families.size(); ++i)
    for(uint32_t plantIndex : families[i])
      familyWork[i] += forest.uniquePlants[plantIndex].lods[0].elementIndices.size();
  std::stable_sort(familyOrder.begin(), familyOrder.end(),
                   [&](size_t a, size_t b) { return familyWork[a] > familyWork[b]; });

  parallelForDynamic(families.size(), familyThreadCount,
                     [&](size_t orderIndex) { processFamily(familyOrder[orderIndex], processFamilyCtx); });

  printf("\n");
}

// Concatenate per-family forests back into a single forest, fixing up
// every cross-reference (element->geometry, micromap material indices,
// per-tree / skeleton indices, cluster references) using prefix-sum bases
// computed from the per-family sizes.  scatterFamilyIntoMergedForest does
// the actual rewrite per family in parallel into pre-sized merged
// containers, then we move-assign those containers back into `forest`.
static void mergeFamiliesIntoForest(forestgen::Forest&                        forest,
                                    const std::vector<std::vector<uint32_t>>& families,
                                    std::vector<forestgen::Forest>&           familiesForests)
{
  const size_t familyCount = familiesForests.size();

  // Prefix sums for base indices (one slot per family).
  std::vector<uint32_t> basePlant(familyCount, 0u);
  std::vector<uint32_t> baseElement(familyCount, 0u);
  std::vector<uint32_t> baseGeometry(familyCount, 0u);
  std::vector<uint32_t> baseMicromap(familyCount, 0u);
  std::vector<uint32_t> baseMicromapMaterial(familyCount, 0u);
  std::vector<uint32_t> baseMicromapGeometry(familyCount, 0u);

  uint32_t totalPlantsOut             = 0u;
  uint32_t totalElementsOut           = 0u;
  uint32_t totalGeometriesOut         = 0u;
  uint32_t totalMicromapsOut          = 0u;
  uint32_t totalMicromapMaterialsOut  = 0u;
  uint32_t totalMicromapGeometriesOut = 0u;

  for(size_t i = 0; i < familyCount; ++i)
  {
    const forestgen::Forest& f = familiesForests[i];

    basePlant[i]            = totalPlantsOut;
    baseElement[i]          = totalElementsOut;
    baseGeometry[i]         = totalGeometriesOut;
    baseMicromap[i]         = totalMicromapsOut;
    baseMicromapMaterial[i] = totalMicromapMaterialsOut;
    baseMicromapGeometry[i] = totalMicromapGeometriesOut;

    totalPlantsOut += (uint32_t)f.uniquePlants.size();
    totalElementsOut += (uint32_t)f.elements.size();
    totalGeometriesOut += (uint32_t)f.geometries.size();
    totalMicromapsOut += (uint32_t)f.micromap.size();
    totalMicromapMaterialsOut += (uint32_t)f.micromapMaterials.size();
    totalMicromapGeometriesOut += (uint32_t)f.micromapGeometries.size();
  }

  // Prepare destination containers.
  std::vector<forestgen::Plant>             mergedPlants(totalPlantsOut);
  std::vector<PlantElement>                 mergedElements(totalElementsOut);
  std::vector<PlantElementGeometry>         mergedGeometries(totalGeometriesOut);
  std::vector<PlantOpacityMicroMap>         mergedMicromaps(totalMicromapsOut);
  std::vector<PlantOpacityMicroMapMaterial> mergedMicromapMaterials(totalMicromapMaterialsOut);
  std::vector<PlantOpacityMicroMapGeometry> mergedMicromapGeometries(totalMicromapGeometriesOut);

  // Scatter per-family data into the merged containers, patching indices.
  const ScatterMergeContext scatterCtx{familiesForests,
                                       families,
                                       basePlant,
                                       baseElement,
                                       baseGeometry,
                                       baseMicromap,
                                       baseMicromapMaterial,
                                       baseMicromapGeometry,
                                       mergedPlants,
                                       mergedElements,
                                       mergedGeometries,
                                       mergedMicromaps,
                                       mergedMicromapMaterials,
                                       mergedMicromapGeometries};
  const size_t              threadCount = std::max(size_t(1), static_cast<size_t>(std::thread::hardware_concurrency()));
  parallelForDynamic(familyCount, threadCount, [&](size_t fi) { scatterFamilyIntoMergedForest(fi, scatterCtx); });

  // Everything was moved out; release the emptied family forests before the caller continues.
  familiesForests.clear();
  familiesForests.shrink_to_fit();

  // Install merged results back into the forest.
  forest.uniquePlants       = std::move(mergedPlants);
  forest.elements           = std::move(mergedElements);
  forest.geometries         = std::move(mergedGeometries);
  forest.micromap           = std::move(mergedMicromaps);
  forest.micromapMaterials  = std::move(mergedMicromapMaterials);
  forest.micromapGeometries = std::move(mergedMicromapGeometries);
}

// Aggregate per-family memory estimates and log diagnostic stats:
//   1. LOD memory estimate (sum of per-family CreateInstancesLodsMemoryEstimate),
//      returned through BakePlantLodsOutput; forest_generator.cpp logs it in MB.
//   2. OMM totals (count, total micro-triangles, per-mapType breakdown), log-only.
//   3. Temporary-geometry OMM coverage percentage, log-only.
static forestgen::CreateInstancesLodsMemoryEstimate logBakeStats(const forestgen::Forest& forest,
                                                                 const std::vector<forestgen::CreateInstancesLodsMemoryEstimate>& familyMemoryEstimates)
{
  // 1) LOD memory estimate aggregate.
  forestgen::CreateInstancesLodsMemoryEstimate total = {};
  for(const forestgen::CreateInstancesLodsMemoryEstimate& e : familyMemoryEstimates)
  {
    total.lodAssetBytes += e.lodAssetBytes;
    total.lodClasBytes += e.lodClasBytes;
    total.ommBytes += e.ommBytes;
    total.instanceBytes += e.instanceBytes;
  }

  // 2) OMM count + per-type breakdown.  Subdivision level s -> 4^s micro-tris.
  const uint64_t totalOmms           = static_cast<uint64_t>(forest.micromap.size());
  uint64_t       totalMicroTriangles = 0ull;
  uint64_t       countSingleGeometry = 0ull;
  uint64_t       countMergedGeometry = 0ull;
  uint64_t       countFullPlant      = 0ull;
  for(const PlantOpacityMicroMap& omm : forest.micromap)
  {
    const uint32_t s = omm.subdivisionLevel;
    totalMicroTriangles += (1ull << (2u * s));

    switch(omm.mapType)
    {
      case PlantOpacityMicroMap::eMicroMapType_SingleGeometry:
        countSingleGeometry++;
        break;
      case PlantOpacityMicroMap::eMicroMapType_MergedGeometry:
        countMergedGeometry++;
        break;
      case PlantOpacityMicroMap::eMicroMapType_FullPlant:
        countFullPlant++;
        break;
      default:
        break;
    }
  }

  // 3) Temporary-geometry OMM coverage percentage.
  uint64_t tempTotalTriangles   = 0ull;
  uint64_t tempTrianglesWithOmm = 0ull;
  for(const PlantElementGeometry& geom : forest.geometries)
  {
    if(geom.geometryKind != eGeometryTemporary)
      continue;
    const size_t nTri = geom.triangles.size();
    tempTotalTriangles += nTri;
    if(!geom.ommIndices.empty() && geom.ommIndices.size() >= nTri)
    {
      for(size_t i = 0; i < nTri; ++i)
      {
        if(hasOmm(geom.ommIndices[i]))
          tempTrianglesWithOmm++;
      }
    }
  }

  LOGI("OMM Statistics:\n");
  LOGI("  Total OMMs:                         %llu\n", (uint64_t)totalOmms);
  LOGI("  Total micro triangles (all OMMs):   %llu\n", (uint64_t)totalMicroTriangles);
  LOGI("  OMMs per type:\n");
  LOGI("    Single geometry:                  %llu\n", (uint64_t)countSingleGeometry);
  LOGI("    Merged instance:                  %llu\n", (uint64_t)countMergedGeometry);
  LOGI("    Full plant:                        %llu\n", (uint64_t)countFullPlant);
  if(tempTotalTriangles > 0ull)
  {
    const double pct = 100.0 * static_cast<double>(tempTrianglesWithOmm) / static_cast<double>(tempTotalTriangles);
    LOGI("  Temporary geometries: triangles with OMM  %llu / %llu (%.2f%%)\n", (uint64_t)tempTrianglesWithOmm,
         (uint64_t)tempTotalTriangles, pct);
  }

  return total;
}

}  // namespace

// Public entry: split the forest's unique plants into families that share
// any geometry, run createInstancesLods on each family in parallel, then
// merge the per-family outputs back into the input forest.  Each step is a
// free function in the anonymous namespace; this orchestrator is just the
// call graph plus the empty-forest short-circuit.  The baker writes back into
// in.targetForest in place; out.memoryEstimate is the sum of the per-family
// CreateInstancesLodsMemoryEstimate values, logged by the caller.
BakePlantLodsOutput bakePlantLods(const BakePlantLodsInput& in)
{
  BakePlantLodsOutput out;
  if(in.targetForest == nullptr)
    return out;

  forestgen::Forest& forest = *in.targetForest;
  const BakerConfig& config = in.config;

  const uint32_t plantCount = uint32_t(forest.uniquePlants.size());
  if(plantCount == 0)
    return out;

  std::vector<std::vector<uint32_t>> families       = groupPlantsBySharedGeometry(forest, plantCount);
  std::vector<float>                 plantDensities = computeUniformPlantDensities(forest, plantCount);

  std::vector<forestgen::Forest>                            familiesForests(families.size());
  std::vector<forestgen::CreateInstancesLodsMemoryEstimate> familyMemoryEstimates(families.size());

  const auto bakeStart = std::chrono::steady_clock::now();
  runFamilyLodBakingInParallel(forest, families, plantDensities, config, familiesForests, familyMemoryEstimates);

  // logBakeStats reads the pre-merge familyMemoryEstimates; OMM stats are
  // computed from the merged forest, so call it after mergeFamiliesIntoForest.
  {
    PLANT_LOD_PROF_SCOPE(mergeFamiliesTotal);
    mergeFamiliesIntoForest(forest, families, familiesForests);
  }
  PLANT_LOD_PROF_COUNT(
      bakeTotal,
      (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - bakeStart).count());

#if PLANT_LOD_PROFILE
  {
    const BakeProfileCounters& p  = g_bakeProfile;
    auto                       ms = [](const std::atomic<uint64_t>& v) { return double(v.load()) / 1.0e6; };
    LOGI("\n=== plant_lod bake profile (CPU-thread ms, summed across %zu families / wall %.0f ms) ===\n",
         families.size(), ms(p.bakeTotal));
    LOGI("  init                        %10.0f  (createSimplifier %.0f, boneSchedule %.0f, fullPlantAabbOmm %.0f)\n",
         ms(p.initTotal), ms(p.initCreateSimplifier), ms(p.initBoneSchedule), ms(p.initFullPlantAabb));
    LOGI("  searchOptimalSmallWorldError%10.0f  (%llu solve() calls)\n", ms(p.searchTotal),
         (unsigned long long)p.solveCount.load());
    LOGI("    chooseOmmVsTriangles      %10.0f  (simplify %.0f, processMerged %.0f, createOmmProxies %.0f, ommToGeom %.0f)\n",
         ms(p.chooseTotal), ms(p.chooseSimplify), ms(p.chooseProcessMerged), ms(p.chooseOmmProxies), ms(p.chooseOmmToGeom));
    LOGI("    evaluateRunCost           %10.0f  (phaseA %.0f [inner elem loop %.0f, %llu getSimplificationAtError], dp %.0f, collect %.0f)\n",
         ms(p.evalTotal), ms(p.evalPhaseA), ms(p.evalPhaseAInner),
         (unsigned long long)p.simplificationAtErrorCalls.load(), ms(p.evalDp), ms(p.evalCollect));
    LOGI("      phaseA split            A1 %.0f, resolve %.0f, parallel %.0f (inner %.0f, boneAgg %.0f)\n", ms(p.evalPhaseA1),
         ms(p.evalPhaseAResolve), ms(p.evalPhaseAParallel), ms(p.evalPhaseAInner), ms(p.evalPhaseABoneAgg));
    LOGI("    commitBestIfBetter        %10.0f\n", ms(p.commitBestTotal));
    LOGI("  commitSimplifiedOmm         %10.0f\n", ms(p.commitSimplifiedOmmTotal));
    LOGI("  buildOmmGeometriesLod1      %10.0f\n", ms(p.buildOmmLod1Total));
    LOGI("  buildPerPlantLods           %10.0f  (fitAnim %.0f [gather %.0f, nnls %.0f], mergeTargets %.0f, mergedBoneGeom %.0f [buildMergedTri %.0f, rebakeOmm %.0f], finalOmm %.0f)\n",
         ms(p.perPlantLodsTotal), ms(p.pplFitAnim), ms(p.pplFitGather), ms(p.pplFitSolve), ms(p.pplMergeTargets),
         ms(p.pplMergedBoneGeom), ms(p.pplBuildMergedTri), ms(p.pplRebakeOmm), ms(p.pplFinalOmm));
    LOGI("  destroySimplifiers          %10.0f\n", ms(p.destroyTotal));
    LOGI("  mergeFamiliesIntoForest     %10.0f\n", ms(p.mergeFamiliesTotal));
  }
#endif

  out.memoryEstimate = logBakeStats(forest, familyMemoryEstimates);
  return out;
}

}  // namespace plant_lod
