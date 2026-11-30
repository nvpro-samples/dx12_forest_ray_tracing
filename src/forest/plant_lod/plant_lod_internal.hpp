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

#pragma once

// plant_lod/plant_lod_internal.hpp --- symbols shared across the baker
// translation units under src/forest/plant_lod/ (plant_lod_bone_fit.cpp,
// plant_lod_omm_proxy.cpp, plant_lod_bake.cpp).  These are NOT part of
// the public API declared in forest_generator.hpp.
//
// All symbols live in namespace plant_lod.  Baker-owned geometry /
// micromap / element types are plant_lod::X.  App-owned Forest / Plant
// types (forestgen::Forest, forestgen::Plant) cross this boundary by
// fully-qualified name; baker TUs do not pull in `using namespace
// forestgen;` so cross-namespace references are visible at the call
// site.

#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <cfloat>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

#include <ommlod.h>

#include "../forest_generator.hpp"
#include "worker_threads.hpp"

namespace plant_lod {

// --- Cold-cache bake profiler -----------------------------------------
//
// Set to 1 to have bakePlantLods print a per-phase breakdown of the cold-cache
// bake (thread-milliseconds per phase, solve() count, plus the sub-timers for
// the OMM proxy bake, the LOD cost solver and the animation fit).  Off by
// default: the counters are atomics on hot paths, and the whole block compiles
// away when this is 0.  Turn it on before tuning anything in this directory:
// aggregate wall time alone does not say which phase to attack.
#define PLANT_LOD_PROFILE 0

#if PLANT_LOD_PROFILE
struct BakeProfileCounters
{
  std::atomic<uint64_t> initTotal{0}, initCreateSimplifier{0}, initBoneSchedule{0}, initFullPlantAabb{0};
  std::atomic<uint64_t> searchTotal{0}, solveCount{0};
  std::atomic<uint64_t> chooseTotal{0}, chooseSimplify{0}, chooseProcessMerged{0}, chooseOmmProxies{0}, chooseOmmToGeom{0};
  std::atomic<uint64_t> evalTotal{0}, evalPhaseA{0}, evalPhaseA1{0}, evalPhaseAResolve{0}, evalPhaseAParallel{0},
      evalPhaseAInner{0}, evalPhaseABoneAgg{0}, evalDp{0}, evalCollect{0};
  std::atomic<uint64_t> simplificationAtErrorCalls{0};
  std::atomic<uint64_t> commitBestTotal{0}, commitSimplifiedOmmTotal{0}, buildOmmLod1Total{0};
  std::atomic<uint64_t> perPlantLodsTotal{0}, pplFitAnim{0}, pplFitGather{0}, pplFitSolve{0}, pplMergeTargets{0},
      pplMergedBoneGeom{0}, pplBuildMergedTri{0}, pplRebakeOmm{0}, pplFinalOmm{0};
  std::atomic<uint64_t> destroyTotal{0}, mergeFamiliesTotal{0}, bakeTotal{0};
};
extern BakeProfileCounters g_bakeProfile;

struct ScopedProfile
{
  std::atomic<uint64_t>&                sink;
  std::chrono::steady_clock::time_point t0;
  explicit ScopedProfile(std::atomic<uint64_t>& s)
      : sink(s)
      , t0(std::chrono::steady_clock::now())
  {
  }
  ~ScopedProfile()
  {
    sink.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(),
                   std::memory_order_relaxed);
  }
};
// Same as ScopedProfile for a counter passed by pointer; a null sink records
// nothing.  Lets a shared helper account its phases to whichever counters its
// caller hands it (see OmmBakeProfileSinks).
struct ScopedProfileSink
{
  std::atomic<uint64_t>*                sink;
  std::chrono::steady_clock::time_point t0;
  explicit ScopedProfileSink(std::atomic<uint64_t>* s)
      : sink(s)
      , t0(std::chrono::steady_clock::now())
  {
  }
  ~ScopedProfileSink()
  {
    if(sink)
      sink->fetch_add(
          (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(),
          std::memory_order_relaxed);
  }
};
#define PLANT_LOD_PROF_CONCAT2(a, b) a##b
#define PLANT_LOD_PROF_CONCAT(a, b) PLANT_LOD_PROF_CONCAT2(a, b)
#define PLANT_LOD_PROF_SCOPE(field)                                                                                    \
  plant_lod::ScopedProfile PLANT_LOD_PROF_CONCAT(profScope_, __LINE__)(plant_lod::g_bakeProfile.field)
#define PLANT_LOD_PROF_SCOPE_SINK(sinkPtr)                                                                             \
  plant_lod::ScopedProfileSink PLANT_LOD_PROF_CONCAT(profScope_, __LINE__)(sinkPtr)
#define PLANT_LOD_PROF_SINK(field) (&plant_lod::g_bakeProfile.field)
#define PLANT_LOD_PROF_COUNT(field, n) plant_lod::g_bakeProfile.field.fetch_add((n), std::memory_order_relaxed)
#else
#define PLANT_LOD_PROF_SCOPE(field)
#define PLANT_LOD_PROF_SCOPE_SINK(sinkPtr)
#define PLANT_LOD_PROF_SINK(field) nullptr
#define PLANT_LOD_PROF_COUNT(field, n)
#endif

// Optional profile counters for bakeOmmProxies; only ever non-null when
// PLANT_LOD_PROFILE is on (pass PLANT_LOD_PROF_SINK(field) for each).
struct OmmBakeProfileSinks
{
  std::atomic<uint64_t>* createOmmProxies    = nullptr;
  std::atomic<uint64_t>* ommResultToGeometry = nullptr;
};

// Dynamic std::thread work distribution used by the cold-cache baker.  The
// calling thread participates as one of the workers. The first exception any
// worker throws is rethrown here after every worker has joined.
template <typename Function>
inline void parallelForDynamic(size_t itemCount, size_t requestedThreads, Function&& function)
{
  const size_t threadCount = std::max(size_t(1), std::min(itemCount, requestedThreads));
  if(threadCount == 1)
  {
    for(size_t itemIndex = 0; itemIndex < itemCount; ++itemIndex)
      function(itemIndex);
    return;
  }

  std::atomic<size_t>      nextItem{0};
  scene::WorkerExceptions  errors;
  std::vector<std::thread> workers;
  workers.reserve(threadCount - 1);

  auto processItems = [&]() {
    errors.run([&]() {
      while(!errors.failed())
      {
        const size_t itemIndex = nextItem.fetch_add(1, std::memory_order_relaxed);
        if(itemIndex >= itemCount)
          break;
        function(itemIndex);
      }
    });
  };

  {
    scene::JoinThreadsOnExit joinGuard(workers);
    for(size_t threadIndex = 1; threadIndex < threadCount; ++threadIndex)
      workers.emplace_back(processItems);
    processItems();
  }
  errors.rethrowFirst();
}

// One step of a skeleton simplification: at `arcLength` of swept motion
// error, bone `toMerge` merges into its parent, leaving `elementCount`
// element-bearing bones. Built by initPerPlantContext (plant_lod_bake.cpp)
// from the ommlod bone-merge schedule plus synthetic leading/trailing records.
struct BoneMergeRecord
{
  float    arcLength;
  uint32_t toMerge;
  uint32_t elementCount;
};

// --- OMM sentinel helpers -----------------------------------------------
//
// `perTriangleMaterialId` of an OMM proxy triangle carries its micromap
// material index encoded downward from OMMLOD_OMM_MATERIAL_MICROMAP_BASE
// (see the sentinel block in ommlod.h); regular material ids are small
// non-negative values, so the sign bit tells the two apart.  `ommIndices`
// carry either a micromap index or OMMLOD_OMM_INDEX_FULLY_OPAQUE for
// triangles without a micromap.
inline uint32_t encodeMicromapMaterial(uint32_t micromapMaterialIndex)
{
  return OMMLOD_OMM_MATERIAL_MICROMAP_BASE - micromapMaterialIndex;
}
inline uint32_t decodeMicromapMaterial(uint32_t perTriangleMaterialId)
{
  return OMMLOD_OMM_MATERIAL_MICROMAP_BASE - perTriangleMaterialId;
}
inline bool isMicromapMaterial(uint32_t perTriangleMaterialId)
{
  return (int32_t)perTriangleMaterialId < 0;
}
inline bool hasOmm(uint32_t ommIndex)
{
  return ommIndex != OMMLOD_OMM_INDEX_FULLY_OPAQUE;
}

// --- Small geometry helpers ---------------------------------------------

// Axis-aligned bounds of a vertex array (FLT_MAX / -FLT_MAX when empty).
inline void computeVertexAabb(const std::vector<Vertex>& vertices, glm::vec3& outMin, glm::vec3& outMax)
{
  outMin = glm::vec3(FLT_MAX);
  outMax = glm::vec3(-FLT_MAX);
  for(const Vertex& v : vertices)
  {
    outMin = glm::min(outMin, v.position);
    outMax = glm::max(outMax, v.position);
  }
}

// Clear the `bits` least significant mantissa bits of every component (a
// no-op for bits == 0) so identical positions hash and compress alike.
inline void truncatePositionMantissa(glm::vec3& position, uint32_t bits)
{
  uint32_t ux = std::bit_cast<uint32_t>(position.x);
  uint32_t uy = std::bit_cast<uint32_t>(position.y);
  uint32_t uz = std::bit_cast<uint32_t>(position.z);
  ux &= ~((1U << bits) - 1U);
  uy &= ~((1U << bits) - 1U);
  uz &= ~((1U << bits) - 1U);
  position.x = std::bit_cast<float>(ux);
  position.y = std::bit_cast<float>(uy);
  position.z = std::bit_cast<float>(uz);
}

// --- ommlod glue + geometry clean-up
//     (implemented in plant_lod_omm_proxy.cpp) -------------------------
//
// toMeshDesc : thin converter between the repo-local PlantElementGeometry type
// and the ommlod C API.
// ommResultToGeometry : ingest an ommlod_OmmResult into a PlantElementGeometry
// and append the produced micromap descriptors to `outMicromaps`.
ommlod_MeshDesc      toMeshDesc(const PlantElementGeometry& geo);
PlantElementGeometry ommResultToGeometry(const ommlod_OmmResult&            result,
                                         std::vector<PlantOpacityMicroMap>& outMicromaps,
                                         std::vector<uint32_t>&             outPerGeometryGroupOffset,
                                         std::vector<uint32_t>&             outPerTriangleOmmGroup,
                                         std::vector<uint32_t>&             outPerTriangleMaterial);

// Bake OMM proxies for the source geometries `sourceGeometryIndices` (indices
// into `geometries`), placed by `sourceTransforms[si]` with fallback material
// `sourceMaterialIndices[si]`.  Only the referenced geometries are described to
// ommlod.  Returns the proxy geometry (empty when the library call failed),
// appends the produced micromap descriptors to `outMicromaps` and fills the
// per-source-triangle tables of `micromapGeometry`.
PlantElementGeometry bakeOmmProxies(const std::vector<PlantElementGeometry>& geometries,
                                    const std::vector<uint32_t>&             sourceGeometryIndices,
                                    const std::vector<glm::mat4>&            sourceTransforms,
                                    const std::vector<uint32_t>&             sourceMaterialIndices,
                                    const ommlod_OmmOptions&                 options,
                                    std::vector<PlantOpacityMicroMap>&       outMicromaps,
                                    PlantOpacityMicroMapGeometry&            micromapGeometry,
                                    OmmBakeProfileSinks                      profile = {});

// Register freshly baked micromaps with the forest: tag them `mapType`,
// append them to forest.micromap, push one PlantOpacityMicroMapMaterial per
// micromap, record the forest-global micromap indices in
// `micromapGeometry.micromaps`, and rebase the geometry's library-local
// ommIndices / micromap-material sentinels to forest-global indices.
void registerMicromaps(forestgen::Forest&                 forest,
                       std::vector<PlantOpacityMicroMap>& micromaps,
                       PlantElementGeometry&              geometry,
                       PlantOpacityMicroMapGeometry&      micromapGeometry,
                       PlantOpacityMicroMap::MapType      mapType);

// Puts non-OMM triangles before OMM ones, drops unreferenced vertices, recomputes the AABB and sorts vertices by OMM use.
void processMergedGeometry(PlantElementGeometry& mergedGeometry);
void sortVerticesByOmmUse(PlantElementGeometry& geometry);

// Plant-AABB OMM baker.  Internal companion to the public
// createGroupOmmGeometry API; used by createInstancesLods
// (plant_lod_bake.cpp) to produce the coarsest LOD geometry of a unique
// plant.  Returns the newly appended geometry index in forest->geometries,
// or ~0u (nothing appended) when the AABB proxy bake fails.
uint32_t createFullPlantAabbOmmGeometry(uint32_t index, forestgen::Forest* forest);

// --- Bone animation (implemented in plant_lod_bone_fit.cpp) ---
//
// Fit the sway / lean wind-response parameters of plant `plant` for LOD
// level `lod` so its simplified skeleton animates as close as possible to
// the LOD-0 reference, by projecting the element geometry onto the bones.
// `threadCount` bounds the internal fan-out over source elements; the caller
// passes its own share of the machine so nested family/plant parallelism does
// not oversubscribe.
void fitLodBoneAnimationFromElements(uint32_t lod, forestgen::Plant& plant, forestgen::Forest& forest, size_t threadCount);

}  // namespace plant_lod
