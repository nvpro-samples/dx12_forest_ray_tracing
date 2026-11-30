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

// ommlod unit tests: simplifier size contract and seams, bake-helper error codes, createOmmProxies
// levels and flags, the cost tree, the CPU bake, and the public headers compiled as C. Prints
// PASS/FAIL per check; exits nonzero on failure.

#include <ommlod.h>
#include <ommlod_gpu_types.h>
#include <meshoptimizer.h>

#include "ommlod_internal.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// Defined in ommlod_c_header_test.c, compiled as C.
extern "C" int ommlod_cHeaderCheck(void);

namespace {

int g_failures = 0;

void check(bool ok, const char* what)
{
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
  if(!ok)
    g_failures++;
}

struct Mesh
{
  std::vector<float>    positions;  // xyz per vertex
  std::vector<uint32_t> indices;
  size_t                vertexCount() const { return positions.size() / 3; }
};

// Regular grid in the XZ plane, mildly perturbed in Y so collapses have
// distinct errors.  (n+1)^2 vertices, 2 n^2 triangles.
Mesh makeGrid(uint32_t n, float bump)
{
  Mesh mesh;
  for(uint32_t z = 0; z <= n; ++z)
  {
    for(uint32_t x = 0; x <= n; ++x)
    {
      mesh.positions.push_back(float(x));
      mesh.positions.push_back(bump * std::sin(0.7f * x + 1.3f * z));
      mesh.positions.push_back(float(z));
    }
  }
  for(uint32_t z = 0; z < n; ++z)
  {
    for(uint32_t x = 0; x < n; ++x)
    {
      uint32_t v00 = z * (n + 1) + x;
      uint32_t v10 = v00 + 1;
      uint32_t v01 = v00 + (n + 1);
      uint32_t v11 = v01 + 1;
      mesh.indices.insert(mesh.indices.end(), {v00, v01, v10, v10, v01, v11});
    }
  }
  return mesh;
}

// UV sphere: closed mesh with a very different collapse structure.
Mesh makeSphere(uint32_t rings, uint32_t segments)
{
  Mesh mesh;
  for(uint32_t r = 0; r <= rings; ++r)
  {
    float theta = 3.14159265f * float(r) / float(rings);
    for(uint32_t s = 0; s <= segments; ++s)
    {
      float phi = 2.f * 3.14159265f * float(s) / float(segments);
      mesh.positions.push_back(std::sin(theta) * std::cos(phi));
      mesh.positions.push_back(std::cos(theta));
      mesh.positions.push_back(std::sin(theta) * std::sin(phi));
    }
  }
  for(uint32_t r = 0; r < rings; ++r)
  {
    for(uint32_t s = 0; s < segments; ++s)
    {
      uint32_t a = r * (segments + 1) + s;
      uint32_t b = a + segments + 1;
      mesh.indices.insert(mesh.indices.end(), {a, b, a + 1, a + 1, b, b + 1});
    }
  }
  return mesh;
}

// Runs ommlod_simplify at `targetError` into a buffer sized exactly as the
// documentation prescribes, with a guard region behind it.  Returns false if
// the written count exceeds the promise or the guard was touched.
bool simplifyWithinPromise(ommlod_Simplifier simplifier, const Mesh& mesh, float targetError, size_t* written, size_t* promised)
{
  const ommlod_SimplificationLevel level = ommlod_getSimplificationAtError(simplifier, targetError);
  const size_t                     guard = 64;
  const uint32_t                   fill  = 0xDEADBEEFu;
  std::vector<uint32_t>            destination(level.triangleCount * 3 + guard, fill);
  std::vector<uint32_t>            materials(level.triangleCount + guard, fill);
  std::vector<uint32_t>            materialIds(mesh.indices.size() / 3, 7u);

  const size_t count = ommlod_simplify(destination.data(), materials.data(), simplifier, mesh.indices.data(),
                                       mesh.indices.size(), materialIds.data(), targetError);
  *written           = count;
  *promised          = level.triangleCount;

  bool ok = count <= level.triangleCount;
  for(size_t i = level.triangleCount * 3; i < destination.size(); ++i)
    ok = ok && destination[i] == fill;
  for(size_t i = level.triangleCount; i < materials.size(); ++i)
    ok = ok && materials[i] == fill;
  for(size_t i = 0; i < count * 3; ++i)
    ok = ok && destination[i] < mesh.vertexCount();
  for(size_t i = 0; i < count; ++i)
    ok = ok && materials[i] == 7u;
  return ok;
}

void testMesh(const char* name, const Mesh& mesh)
{
  std::printf("-- %s: %zu vertices, %zu triangles\n", name, mesh.vertexCount(), mesh.indices.size() / 3);

  ommlod_Simplifier simplifier = ommlod_createSimplifier(mesh.indices.data(), mesh.indices.size(),
                                                         mesh.positions.data(), mesh.vertexCount(), 3 * sizeof(float));
  check(simplifier != nullptr, "createSimplifier succeeds");
  if(!simplifier)
    return;

  const size_t                            levelCount = ommlod_getSimplificationLevelCount(simplifier);
  std::vector<ommlod_SimplificationLevel> levels(levelCount);
  const size_t levelsWritten = ommlod_getSimplificationSchedule(simplifier, levels.data(), levels.size());
  check(levelsWritten == levelCount, "schedule returns every level");
  check(levelCount >= 2, "schedule has at least one collapse level");
  if(levelsWritten < 2)
  {
    ommlod_destroySimplifier(simplifier);
    return;
  }

  bool monotonic = levels[0].error == 0.f && levels[0].triangleCount == mesh.indices.size() / 3;
  for(size_t i = 1; i < levelsWritten; ++i)
  {
    monotonic = monotonic && levels[i].error >= levels[i - 1].error;
    monotonic = monotonic && levels[i].triangleCount + 1 == levels[i - 1].triangleCount;
    monotonic = monotonic && levels[i].vertexCount <= levels[i - 1].vertexCount;
  }
  check(monotonic, "schedule errors ascend and each level removes one triangle");

  // The query must agree with the schedule at each level's own error.
  bool queryMatchesSchedule = true;
  for(size_t i = 0; i < levelsWritten; ++i)
  {
    const ommlod_SimplificationLevel at = ommlod_getSimplificationAtError(simplifier, levels[i].error);
    // Equal errors share one level: the query reports the last of them.
    size_t last = i;
    while(last + 1 < levelsWritten && levels[last + 1].error == levels[i].error)
      ++last;
    queryMatchesSchedule = queryMatchesSchedule && at.triangleCount == levels[last].triangleCount;
  }
  check(queryMatchesSchedule, "getSimplificationAtError agrees with the schedule at each level error");

  // Probe each schedule error and one ulp either side; the promise is an upper bound.
  size_t written = 0, promised = 0;
  bool   boundariesHold = true;
  size_t belowPromise   = 0;
  for(size_t i = 1; i < levelsWritten; ++i)
  {
    const float e         = levels[i].error;
    const float probes[3] = {std::nextafter(e, 0.f), e, std::nextafter(e, FLT_MAX)};
    for(float probe : probes)
    {
      const bool ok  = simplifyWithinPromise(simplifier, mesh, probe, &written, &promised);
      boundariesHold = boundariesHold && ok;
      if(written < promised)
        belowPromise++;
      if(!ok)
        std::printf("      error %.9g: wrote %zu triangles, promised %zu\n", probe, written, promised);
    }
  }
  check(boundariesHold, "simplify never exceeds the promised size at schedule boundaries");
  std::printf("      %zu of %zu boundary probes wrote fewer triangles than promised\n", belowPromise, 3 * (levelsWritten - 1));

  // Extremes.  Below every schedule error nothing collapses; at error 0 both
  // sides apply the zero-error (coplanar) collapses; FLT_MAX reaches the end.
  check(simplifyWithinPromise(simplifier, mesh, std::nextafter(0.f, -1.f), &written, &promised)
            && written == mesh.indices.size() / 3 && promised == written,
        "negative error keeps the full mesh");
  check(simplifyWithinPromise(simplifier, mesh, 0.f, &written, &promised) && written == promised,
        "error 0 matches the query's zero-error level");
  check(simplifyWithinPromise(simplifier, mesh, FLT_MAX, &written, &promised) && written == levels.back().triangleCount,
        "error FLT_MAX reaches the last schedule level");

  // Documented precondition sentinels.
  std::vector<uint32_t> destination(mesh.indices.size());
  check(ommlod_simplify(nullptr, nullptr, simplifier, mesh.indices.data(), mesh.indices.size(), nullptr, 1.f) == 0,
        "null destination returns 0");
  check(ommlod_simplify(destination.data(), nullptr, nullptr, mesh.indices.data(), mesh.indices.size(), nullptr, 1.f) == 0,
        "null simplifier returns 0");
  check(ommlod_simplify(destination.data(), nullptr, simplifier, mesh.indices.data(), mesh.indices.size() - 1, nullptr, 1.f) == 0,
        "index count not a multiple of 3 returns 0");
  check(ommlod_simplify(destination.data(), nullptr, simplifier, mesh.indices.data(), mesh.indices.size() - 3, nullptr, 1.f) == 0,
        "triangle count mismatch returns 0");

  ommlod_destroySimplifier(simplifier);
}

void setLevels(ommlod_OmmDesc& desc, uint32_t fragmentLevel, uint32_t superSample)
{
  desc.subdivisionLevel         = fragmentLevel;
  desc.micromapSubdivisionLevel = fragmentLevel + superSample;
}

void testBakeSetup()
{
  std::printf("-- ommlod_computeOmmBakeSetup\n");

  ommlod_OmmDesc descs[2] = {};
  setLevels(descs[0], 2, 2);
  setLevels(descs[1], 4, 2);

  ommlod_OmmBakeSetup setup{};
  check(ommlod_computeOmmBakeSetup(&setup, descs, 2, 2, 1) == 0, "valid levels return 0");
  check(setup.targetCount == 4 && setup.paramsCount == 4, "frontAndBack doubles target and params counts");
  // Opacity: 4^4 / 8 = 32 bytes and 4^6 / 8 = 512 bytes.  Sparse blocks:
  // 4^2 fragments -> 1 block and 4^4 fragments -> 8 blocks.
  check(setup.opacityBufferSize == 544, "opacity buffer holds one bit per micro-triangle");
  check(setup.sparseBlockBufferSize == 9 * sizeof(ommlod_GpuOmmSparseBlock), "one sparse block per 32 fragments");
  // 4^2 + 4^4 fragments, one record per fragment and face.
  check(setup.sparseDataBufferSize == 272 * 2 * sizeof(ommlod_GpuOmmSparseData), "one sparse record per fragment and face");

  ommlod_OmmDesc highS[1] = {};
  setLevels(highS[0], 2, OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL + 1);
  check(ommlod_computeOmmBakeSetup(&setup, highS, 1, OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL + 1, 0) == -4,
        "super-sample level above the maximum returns -4");

  check(ommlod_computeOmmBakeSetup(&setup, descs, 2, 5, 0) == -2, "micromap level below the super-sample level returns -2");
  check(ommlod_computeOmmBakeSetup(&setup, descs, 2, 1, 0) == -2, "micromap level other than fragment level + S returns -2");
  setLevels(descs[1], OMMLOD_MAX_SUBDIVISION_LEVEL - 1, 2);
  check(ommlod_computeOmmBakeSetup(&setup, descs, 2, 2, 0) == -3, "micromap level above the maximum returns -3");
  check(ommlod_computeOmmBakeSetup(nullptr, descs, 2, 2, 0) == -1, "null setup returns -1");
  check(ommlod_computeOmmBakeSetup(&setup, nullptr, 2, 2, 0) == -1, "null descriptors return -1");
}

void testSortTargetsByGroup()
{
  std::printf("-- ommlod_sortTargetsByGroup\n");

  ommlod_GpuOmmTarget targets[5] = {};
  const uint32_t      groups[5]  = {0, 0, 1, 3, 3};
  for(int i = 0; i < 5; ++i)
  {
    targets[i].group = groups[i];
    targets[i].d     = float(i);  // tags the original position
  }

  const size_t count = ommlod_sortTargetsByGroup(targets, 5, nullptr);
  check(count == 4, "required offset count is maxGroup + 1");

  std::vector<uint32_t> offsets(count, 0xDEADBEEFu);
  check(ommlod_sortTargetsByGroup(targets, 5, offsets.data()) == count, "second call returns the same count");

  bool unchanged = true;
  for(int i = 0; i < 5; ++i)
    unchanged = unchanged && targets[i].group == groups[i] && targets[i].d == float(i);
  check(unchanged, "ordered targets are left in place");
  check(offsets[0] == 0 && offsets[1] == 2 && offsets[2] == ~0u && offsets[3] == 3,
        "offsets point at each group's first target, ~0u when empty");

  targets[1].group = 2;
  check(ommlod_sortTargetsByGroup(targets, 5, nullptr) == 0, "a decreasing group sequence returns 0");
  targets[1].group = 0;

  targets[2].group = ~0u;
  check(ommlod_sortTargetsByGroup(targets, 5, nullptr) == 0, "a target with group ~0u returns 0");
  check(ommlod_sortTargetsByGroup(nullptr, 5, nullptr) == 0, "null targets return 0");
  check(ommlod_sortTargetsByGroup(targets, 0, nullptr) == 0, "zero targets return 0");
}

void testFillOmmBakeParams()
{
  std::printf("-- ommlod_fillOmmBakeParams\n");

  ommlod_OmmDesc descs[3] = {};
  descs[0].groupIndex     = 0;
  descs[1].groupIndex     = 0;
  descs[2].groupIndex     = 1;
  for(ommlod_OmmDesc& desc : descs)
    setLevels(desc, 4, 2);
  ommlod_OmmBakePerOmm    perOmm[3] = {};
  ommlod_OmmBakeAddresses addresses = {};
  ommlod_GpuOmmBakeParams params[6] = {};

  check(ommlod_fillOmmBakeParams(params, descs, 3, perOmm, &addresses, 0, 0, 2.f, 10, 2, 1) == 6,
        "frontAndBack writes two params per OMM");
  bool targetsInOrder = true;
  for(uint32_t i = 0; i < 6; ++i)
    targetsInOrder = targetsInOrder && params[i].thisTarget == 10 + i && params[i].lastTarget == 15;
  check(targetsInOrder, "params address the targets in descriptor order");
  check(params[0].subdivisionLevel == 6, "params carry the micromap level");

  check(ommlod_fillOmmBakeParams(params, descs, 3, perOmm, &addresses, 0, 0, 2.f, 10, 0, 1) == 0, "targetsPerPlane 0 returns 0");
  descs[2].groupIndex = 0;
  descs[1].groupIndex = 1;
  check(ommlod_fillOmmBakeParams(params, descs, 3, perOmm, &addresses, 0, 0, 2.f, 10, 2, 1) == 0, "a decreasing group sequence returns 0");
}

// Two unit quads far apart, one in the XY plane and one in the YZ plane.
void testCreateOmmProxies()
{
  std::printf("-- ommlod_createOmmProxies\n");

  const float    positions[8 * 3] = {0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0,  //
                                     5, 0, 0, 5, 1, 0, 5, 1, 1, 5, 0, 1};
  const uint32_t indices[4 * 3]   = {0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7};

  ommlod_MeshDesc mesh       = {};
  mesh.vertexPositions       = positions;
  mesh.vertexCount           = 8;
  mesh.vertexPositionsStride = 3 * sizeof(float);
  mesh.indices               = indices;
  mesh.triangleCount         = 4;

  ommlod_OmmSourceEntry source = {};
  source.materialIndex         = 3;

  // Without node flattening every OBB leaf is baked into cards.
  ommlod_OmmOptions options = ommlod_getDefaultOmmOptions();
  options.flags             = ommlod_OmmFlagTriangle;

  ommlod_OmmResult result = {};
  check(ommlod_createOmmProxies(&result, &mesh, 1, &source, 1, &options) == 0, "createOmmProxies succeeds on two quads");
  check(result.ommCount > 0 && result.ommCount % 3 == 0, "every baked leaf emits three cards");

  bool nonDecreasing = true;
  for(size_t i = 1; i < result.ommCount; ++i)
    nonDecreasing = nonDecreasing && result.ommDescs[i].groupIndex >= result.ommDescs[i - 1].groupIndex;
  check(nonDecreasing, "OMM descriptors come out in non-decreasing groupIndex order");

  bool levelsConsistent = true;
  for(size_t i = 0; i < result.ommCount; ++i)
    levelsConsistent = levelsConsistent && result.ommDescs[i].micromapSubdivisionLevel == result.ommDescs[i].subdivisionLevel + 2;
  check(levelsConsistent, "micromap level is the fragment level plus the default super-sample level 2");
  ommlod_OmmBakeSetup setup{};
  check(ommlod_computeOmmBakeSetup(&setup, result.ommDescs, result.ommCount, options.superSampleSubdivisionLevel, 1) == 0,
        "computeOmmBakeSetup accepts the proxy descriptors");

  // The bake helpers accept the descriptors as emitted.
  std::vector<ommlod_GpuOmmTarget> targets(result.ommCount * 2);
  check(ommlod_fillOmmBakeTargets(targets.data(), result.vertexPositions, 0, result.indices, result.ommDescs,
                                  result.ommCount, nullptr, 1.f, 1)
            == targets.size(),
        "fillOmmBakeTargets accepts the proxy descriptors");
  check(ommlod_sortTargetsByGroup(targets.data(), targets.size(), nullptr) > 0, "sortTargetsByGroup accepts the targets");

  ommlod_destroyOmmResult(&result);
  check(result.ommDescs == nullptr && result.ommCount == 0, "destroyOmmResult zeroes the result");

  options.targetOmmScale = 0.f;
  check(ommlod_createOmmProxies(&result, &mesh, 1, &source, 1, &options) == -1, "invalid options return -1");
  ommlod_destroyOmmResult(&result);
}

void testNonFinitePositions()
{
  std::printf("-- non-finite source positions\n");

  float          positions[4 * 3] = {0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0};
  const uint32_t indices[2 * 3]   = {0, 1, 2, 0, 2, 3};

  ommlod_MeshDesc mesh       = {};
  mesh.vertexPositions       = positions;
  mesh.vertexCount           = 4;
  mesh.vertexPositionsStride = 3 * sizeof(float);
  mesh.indices               = indices;
  mesh.triangleCount         = 2;

  ommlod_OmmSourceEntry   source    = {};
  const ommlod_OmmOptions options   = ommlod_getDefaultOmmOptions();
  ommlod_OmmResult        result    = {};
  size_t                  nodeCount = 0, rootCount = 0;

  check(ommlod_createOmmProxies(&result, &mesh, 1, &source, 1, &options) == 0, "a finite quad is accepted");
  ommlod_destroyOmmResult(&result);

  positions[4] = NAN;
  check(ommlod_createOmmProxies(&result, &mesh, 1, &source, 1, &options) == -1, "a NaN position returns -1");
  check(result.vertexPositions == nullptr && result.ommCount == 0, "the rejected result stays zeroed");
  check(ommlod_buildOmmCostTree(&mesh, 1, &source, 1, &options, 0.f, nullptr, 0, nullptr, 0, &nodeCount, &rootCount) == -1,
        "the cost tree rejects a NaN position");

  positions[4] = INFINITY;
  check(ommlod_createOmmProxies(&result, &mesh, 1, &source, 1, &options) == -1, "an infinite position returns -1");

  // Finite input that the transform takes out of range.
  positions[4]          = 1.f;
  const float scale[16] = {3e38f, 0, 0, 0, 0, 3e38f, 0, 0, 0, 0, 3e38f, 0, 0, 0, 0, 1};
  source.transform      = scale;
  positions[0]          = 2.f;
  check(ommlod_createOmmProxies(&result, &mesh, 1, &source, 1, &options) == -1, "a position the transform overflows returns -1");
  ommlod_destroyOmmResult(&result);
}

void testLeafByteEstimates()
{
  std::printf("-- leaf byte estimates\n");

  // One byte per fragment and free cards: the estimate counts the fragments of
  // the three cards, each at its emitted (clamped) level.
  ommlod_OmmOptions options    = ommlod_getDefaultOmmOptions();
  options.bitsPerMicrotriInner = 8.f;
  options.bitsPerMicrotriOuter = 8.f;
  options.bytesPerTriangleOmm  = 0.0;
  const float    halfSizes[3]  = {1000.f, 1000.f, 1000.f};
  const float    perArea       = ommlod_ommMicroTrianglesPerArea(&options, 0.f);
  uint32_t       levels[6]     = {};
  const uint32_t count         = ommlod_ommLeafSubdivisionLevels(halfSizes, perArea, &options, levels);
  size_t         expected      = 0;
  for(uint32_t i = 0; i < count; ++i)
    expected += size_t(1) << (2 * levels[i]);
  check(count == 3 && levels[0] == OMMLOD_MAX_SUBDIVISION_LEVEL - options.superSampleSubdivisionLevel,
        "a large leaf's cards clamp at the maximum level minus S");
  check(ommlod_estimateOmmLeafBytes(halfSizes, perArea, &options) == expected, "the byte estimate prices the clamped levels");

  // Estimates past the size_t range saturate instead of overflowing.
  const size_t cap             = SIZE_MAX / 2 + 1;
  options.bitsPerMicrotriInner = 3e38f;
  check(ommlod_estimateOmmLeafBytes(halfSizes, perArea, &options) >= cap, "a huge bit estimate saturates");
  options.bitsPerMicrotriInner = 8.f;
  options.bytesPerTriangleOmm  = 1e300;
  check(ommlod_estimateOmmLeafBytes(halfSizes, perArea, &options) >= cap, "a huge card estimate saturates");
}

void testCyclicCollapseChains()
{
  std::printf("-- collapse chain walk\n");

  using ommlod::VertexCollapseRemap;
  using ommlod::VertexInfo;

  // 0 -> 1 -> 2 (root), 3 -> 2, 4 (root).
  const VertexCollapseRemap chains[5] = {{0.1f, 1}, {0.2f, 2}, {0.f, 2}, {0.3f, 2}, {0.f, 4}};
  VertexInfo                info[5];
  check(ommlod::resolveCollapseChains(chains, 5, info), "an acyclic collapse forest resolves");
  check(info[0].depth == 2 && info[1].depth == 1 && info[2].depth == 0 && info[3].depth == 1 && info[4].depth == 0
            && info[0].root == 2 && info[3].root == 2 && info[4].root == 4,
        "depths and roots follow the chains");

  // 4 -> 0 -> 1 -> 2 -> 0: the walk from 4 enters a cycle.
  const VertexCollapseRemap cycle[5] = {{0.f, 1}, {0.f, 2}, {0.f, 0}, {0.f, 3}, {0.f, 0}};
  check(!ommlod::resolveCollapseChains(cycle, 5, info), "a cyclic collapse chain is rejected");
  const VertexCollapseRemap pair[2] = {{0.f, 1}, {0.f, 0}};
  check(!ommlod::resolveCollapseChains(pair, 2, info), "a two-vertex cycle is rejected");
}

// Appends a copy of each vertex in column `column` of a makeGrid(n) grid at vertex offset 0;
// returns the original -> copy map, ~0u for vertices without a copy.
std::vector<uint32_t> duplicateGridColumn(Mesh& mesh, uint32_t n, uint32_t column)
{
  std::vector<uint32_t> copyOf(mesh.vertexCount(), ~0u);
  for(uint32_t z = 0; z <= n; ++z)
  {
    const uint32_t v = z * (n + 1) + column;
    copyOf[v]        = uint32_t(mesh.vertexCount());
    mesh.positions.insert(mesh.positions.end(), {mesh.positions[v * 3 + 0], mesh.positions[v * 3 + 1], mesh.positions[v * 3 + 2]});
  }
  return copyOf;
}

// meshopt_simplifyWithRecord records each vertex at most once, so the
// vertexCount-sized record buffer of ommlod_createSimplifier never truncates.
// Disjoint grids exercise the prune records, a duplicated column the seam ones.
void testCollapseRecordCapacity()
{
  const uint32_t n = 3;
  Mesh           mesh;
  for(uint32_t g = 0; g < 10; ++g)
  {
    const Mesh     grid = makeGrid(n, 0.1f);
    const uint32_t base = uint32_t(mesh.vertexCount());
    for(size_t i = 0; i < grid.positions.size(); i += 3)
      mesh.positions.insert(mesh.positions.end(),
                            {grid.positions[i] + 10.f * float(g), grid.positions[i + 1], grid.positions[i + 2]});
    for(uint32_t idx : grid.indices)
      mesh.indices.push_back(base + idx);
  }
  // UV seam on the first grid: the quads left of column x = 1 use copies of it.
  const std::vector<uint32_t> copyOf = duplicateGridColumn(mesh, n, 1);
  for(uint32_t z = 0; z < n; ++z)
  {
    for(size_t k = 0; k < 6; ++k)
    {
      uint32_t& idx = mesh.indices[size_t(z * n) * 6 + k];
      if(copyOf[idx] != ~0u)
        idx = copyOf[idx];
    }
  }

  const size_t                            vertexCount = mesh.vertexCount();
  std::vector<meshopt_EdgeCollapseRecord> records(2 * vertexCount);
  std::vector<uint32_t>                   destination(mesh.indices.size());
  size_t                                  recordCount = 0;
  meshopt_simplifyWithRecord(destination.data(), mesh.indices.data(), mesh.indices.size(), mesh.positions.data(), vertexCount,
                             3 * sizeof(float), 0, FLT_MAX, meshopt_SimplifyErrorAbsolute | meshopt_SimplifyPrune,
                             nullptr, records.data(), records.size(), &recordCount);
  check(recordCount > 0 && recordCount <= vertexCount, "collapse records fit a vertexCount-sized buffer");

  std::vector<bool> seen(vertexCount, false);
  bool              unique = true;
  for(size_t i = 0; i < recordCount; ++i)
  {
    const uint32_t v = records[i].v0;
    if(v >= vertexCount || seen[v])
      unique = false;
    else
      seen[v] = true;
  }
  check(unique, "each vertex is the source of at most one collapse record");
}

// A UV seam down the middle column of a bumpy grid: the quads right of it use
// copies of the column's vertices.  At every level each triangle must keep the
// copies of its own side, so per-vertex attributes stay valid.
void testSeamKeepsWedges()
{
  const uint32_t              n      = 16;
  const uint32_t              mid    = n / 2;
  Mesh                        mesh   = makeGrid(n, 0.3f);
  const std::vector<uint32_t> copyOf = duplicateGridColumn(mesh, n, mid);

  const size_t originalVertexCount = copyOf.size();
  for(size_t t = 0; t < mesh.indices.size(); t += 3)
  {
    const uint32_t* tri = &mesh.indices[t];
    const float     cx  = (mesh.positions[tri[0] * 3] + mesh.positions[tri[1] * 3] + mesh.positions[tri[2] * 3]) / 3.f;
    if(cx > float(mid))
      for(size_t k = 0; k < 3; ++k)
        if(copyOf[mesh.indices[t + k]] != ~0u)
          mesh.indices[t + k] = copyOf[mesh.indices[t + k]];
  }

  ommlod_Simplifier simplifier = ommlod_createSimplifier(mesh.indices.data(), mesh.indices.size(),
                                                         mesh.positions.data(), mesh.vertexCount(), 3 * sizeof(float));
  check(simplifier != nullptr, "createSimplifier succeeds on a seamed grid");
  if(!simplifier)
    return;

  bool                  sidesKept = true;
  std::vector<uint32_t> destination(mesh.indices.size());
  for(float error : {0.f, 0.01f, 0.05f, 0.2f, 1.f, FLT_MAX})
  {
    const size_t triangles =
        ommlod_simplify(destination.data(), nullptr, simplifier, mesh.indices.data(), mesh.indices.size(), nullptr, error);
    for(size_t t = 0; t < triangles; ++t)
    {
      const uint32_t* tri = &destination[t * 3];
      const float     cx = (mesh.positions[tri[0] * 3] + mesh.positions[tri[1] * 3] + mesh.positions[tri[2] * 3]) / 3.f;
      for(size_t k = 0; k < 3; ++k)
      {
        const bool rightCopy = tri[k] >= originalVertexCount;
        const bool leftCopy  = tri[k] < originalVertexCount && copyOf[tri[k]] != ~0u;
        if((cx > float(mid) && leftCopy) || (cx < float(mid) && rightCopy))
          sidesKept = false;
      }
    }
  }
  check(sidesKept, "every simplified triangle keeps its own side of a seam");
  ommlod_destroySimplifier(simplifier);
}

// Deterministic foliage stand-in: `count` small quads at random positions and
// orientations in a 4-unit box, material ids cycling through `materials`.
struct CardSoup
{
  std::vector<float>    positions;
  std::vector<uint32_t> indices;
  std::vector<uint32_t> materialIds;
};

CardSoup makeCardSoup(uint32_t count, const std::vector<uint32_t>& materials)
{
  uint32_t state = 12345u;
  auto     next  = [&state]() {
    state = state * 1664525u + 1013904223u;
    return float(state >> 8) / float(1u << 24);
  };
  CardSoup soup;
  for(uint32_t q = 0; q < count; ++q)
  {
    const float c[3] = {4.f * next(), 4.f * next(), 4.f * next()};
    float       a[3] = {next() - 0.5f, next() - 0.5f, next() - 0.5f};
    float       b[3] = {next() - 0.5f, next() - 0.5f, next() - 0.5f};
    // Gram-Schmidt so the quad is a rectangle.
    const float la = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    for(float& v : a)
      v /= la;
    const float ab = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    for(int k = 0; k < 3; ++k)
      b[k] -= ab * a[k];
    const float lb   = std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
    const float size = 0.1f + 0.2f * next();
    for(float& v : b)
      v *= size / lb;
    for(float& v : a)
      v *= size;

    const uint32_t base = uint32_t(soup.positions.size() / 3);
    for(int corner = 0; corner < 4; ++corner)
    {
      const float sa = (corner == 1 || corner == 2) ? 1.f : -1.f;
      const float sb = (corner >= 2) ? 1.f : -1.f;
      for(int k = 0; k < 3; ++k)
        soup.positions.push_back(c[k] + sa * a[k] + sb * b[k]);
    }
    soup.indices.insert(soup.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    soup.materialIds.push_back(materials[q % materials.size()]);
    soup.materialIds.push_back(materials[q % materials.size()]);
  }
  return soup;
}

ommlod_MeshDesc meshOf(const CardSoup& soup)
{
  ommlod_MeshDesc mesh       = {};
  mesh.vertexPositions       = soup.positions.data();
  mesh.vertexCount           = soup.positions.size() / 3;
  mesh.vertexPositionsStride = 3 * sizeof(float);
  mesh.indices               = soup.indices.data();
  mesh.triangleCount         = soup.indices.size() / 3;
  mesh.materialIds           = soup.materialIds.data();
  return mesh;
}

template <typename T>
bool sameArray(const T* a, const T* b, size_t count)
{
  return count == 0 || (a && b && std::memcmp(a, b, count * sizeof(T)) == 0);
}

bool sameResult(const ommlod_OmmResult& a, const ommlod_OmmResult& b)
{
  return a.vertexCount == b.vertexCount && a.triangleCount == b.triangleCount && a.ommCount == b.ommCount
         && a.sourceTriangleCount == b.sourceTriangleCount && a.nonOmmVertexCount == b.nonOmmVertexCount
         && sameArray(a.vertexPositions, b.vertexPositions, a.vertexCount * 3)
         && sameArray(a.vertexNormals, b.vertexNormals, a.vertexCount)
         && sameArray(a.indices, b.indices, a.triangleCount * 3) && sameArray(a.ommIndices, b.ommIndices, a.triangleCount)
         && sameArray(a.perTriangleMaterial, b.perTriangleMaterial, a.triangleCount)
         && sameArray(a.ommDescs, b.ommDescs, a.ommCount)
         && sameArray(a.perSourceTriangleGroup, b.perSourceTriangleGroup, a.sourceTriangleCount)
         && sameArray(a.perSourceTriangleMaterial, b.perSourceTriangleMaterial, a.sourceTriangleCount);
}

// The fragment level is clamped to OMMLOD_MAX_SUBDIVISION_LEVEL - S and the
// micromap level is always the fragment level plus S.
void testSuperSampleClamp()
{
  std::printf("-- super-sample level\n");

  const CardSoup              soup   = makeCardSoup(40, {0});
  const ommlod_MeshDesc       mesh   = meshOf(soup);
  const ommlod_OmmSourceEntry source = {};

  ommlod_OmmOptions options         = ommlod_getDefaultOmmOptions();
  options.flags                     = ommlod_OmmFlagTriangle;
  options.targetOmmSubdivisionLevel = 11.5f;  // pushes large cards past the clamp

  std::vector<uint32_t> unclamped;
  bool                  clampHolds = true;
  for(uint32_t s = 0; s <= OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL; ++s)
  {
    options.superSampleSubdivisionLevel = s;
    ommlod_OmmResult result             = {};
    if(ommlod_createOmmProxies(&result, &mesh, 1, &source, 1, &options) != 0)
    {
      clampHolds = false;
      continue;
    }
    for(size_t i = 0; i < result.ommCount; ++i)
    {
      const ommlod_OmmDesc& desc = result.ommDescs[i];
      if(s == 0)
        unclamped.push_back(desc.subdivisionLevel);
      else
        clampHolds = clampHolds && i < unclamped.size()
                     && desc.subdivisionLevel == std::min(unclamped[i], uint32_t(OMMLOD_MAX_SUBDIVISION_LEVEL) - s);
      clampHolds = clampHolds && desc.micromapSubdivisionLevel == desc.subdivisionLevel + s
                   && desc.micromapSubdivisionLevel <= OMMLOD_MAX_SUBDIVISION_LEVEL;
    }
    ommlod_destroyOmmResult(&result);
  }
  check(clampHolds, "fragment level is min(level, 12 - S) and the micromap level adds S");
  check(std::find(unclamped.begin(), unclamped.end(), uint32_t(OMMLOD_MAX_SUBDIVISION_LEVEL)) != unclamped.end(),
        "the clamp test reaches the maximum level at S = 0");

  const float      aabbMin[3] = {0, 0, 0}, aabbMax[3] = {1, 2, 3};
  ommlod_OmmResult aabb               = {};
  options.superSampleSubdivisionLevel = 2;
  options.targetOmmSubdivisionLevel   = 12.f;
  check(ommlod_createOmmFromAABB(&aabb, aabbMin, aabbMax, 0, &options) == 0 && aabb.ommCount == 3
            && aabb.ommDescs[0].subdivisionLevel <= 10
            && aabb.ommDescs[0].micromapSubdivisionLevel == aabb.ommDescs[0].subdivisionLevel + 2,
        "createOmmFromAABB applies the same clamp");
  ommlod_destroyOmmResult(&aabb);

  options.superSampleSubdivisionLevel = OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL + 1;
  ommlod_OmmResult result             = {};
  check(ommlod_createOmmProxies(&result, &mesh, 1, &source, 1, &options) == -1, "super-sample level above the maximum returns -1");
  check(ommlod_createOmmFromAABB(&result, aabbMin, aabbMax, 0, &options) == -1, "createOmmFromAABB rejects it too");
}

void testProxyFlags()
{
  std::printf("-- ForceNodeFlattening, forceBakeMaterialIds, PartitionByMaterial\n");

  const ommlod_OmmSourceEntry source = {};

  // Partitioning one material changes nothing, with and without node flattening.
  {
    const CardSoup        soup      = makeCardSoup(60, {4});
    const ommlod_MeshDesc mesh      = meshOf(soup);
    bool                  identical = true;
    for(uint32_t flags : {uint32_t(ommlod_OmmFlagTriangle), uint32_t(ommlod_OmmFlagEnableNodeFlattening)})
    {
      ommlod_OmmOptions options = ommlod_getDefaultOmmOptions();
      options.flags             = flags;
      ommlod_OmmResult plain    = {};
      ommlod_OmmResult parted   = {};
      identical                 = identical && ommlod_createOmmProxies(&plain, &mesh, 1, &source, 1, &options) == 0;
      options.flags |= ommlod_OmmFlagPartitionByMaterial;
      identical = identical && ommlod_createOmmProxies(&parted, &mesh, 1, &source, 1, &options) == 0
                  && (flags != ommlod_OmmFlagTriangle || plain.ommCount > 0) && sameResult(plain, parted);
      ommlod_destroyOmmResult(&plain);
      ommlod_destroyOmmResult(&parted);
    }
    check(identical, "PartitionByMaterial over a single material gives the unpartitioned result");
  }

  const CardSoup        soup = makeCardSoup(60, {3, 40});
  const ommlod_MeshDesc mesh = meshOf(soup);

  ommlod_OmmOptions options = ommlod_getDefaultOmmOptions();
  options.flags             = ommlod_OmmFlagTriangle;
  ommlod_OmmResult result   = {};
  check(ommlod_createOmmProxies(&result, &mesh, 1, &source, 1, &options) == -1,
        "material ids spanning more than 16 values return -1 without partitioning");

  options.flags = ommlod_OmmFlagTriangle | ommlod_OmmFlagPartitionByMaterial;
  check(ommlod_createOmmProxies(&result, &mesh, 1, &source, 1, &options) == 0 && result.ommCount > 0, "PartitionByMaterial accepts them");
  bool leafMaterial = true;
  for(size_t t = 0; t < result.sourceTriangleCount; ++t)
  {
    const uint32_t group = result.perSourceTriangleGroup[t];
    for(size_t i = 0; i < result.ommCount && group != ~0u; ++i)
    {
      if(result.ommDescs[i].groupIndex == group)
        leafMaterial = leafMaterial && result.ommDescs[i].baseMaterialIndex == result.perSourceTriangleMaterial[t];
    }
  }
  check(leafMaterial, "every card carries its leaf's own material (offset 0)");
  ommlod_destroyOmmResult(&result);

  options.flags = ommlod_OmmFlagEnableNodeFlattening | ommlod_OmmFlagForceNodeFlattening | ommlod_OmmFlagPartitionByMaterial;
  check(ommlod_createOmmProxies(&result, &mesh, 1, &source, 1, &options) == 0 && result.ommCount == 0
            && result.triangleCount == mesh.triangleCount,
        "ForceNodeFlattening keeps every source triangle");
  ommlod_destroyOmmResult(&result);

  const uint32_t forced          = 40;
  options.forceBakeMaterialIds   = &forced;
  options.forceBakeMaterialCount = 1;
  for(uint32_t partition : {0u, uint32_t(ommlod_OmmFlagPartitionByMaterial)})
  {
    options.flags = ommlod_OmmFlagEnableNodeFlattening | ommlod_OmmFlagForceNodeFlattening | partition;
    // Without partitioning the ids must fit the 16-value window.
    std::vector<uint32_t> materials = soup.materialIds;
    if(!partition)
      for(uint32_t& m : materials)
        m = m == 40 ? 40 : 30;
    ommlod_MeshDesc windowed = mesh;
    windowed.materialIds     = materials.data();

    bool forcedBaked = ommlod_createOmmProxies(&result, &windowed, 1, &source, 1, &options) == 0 && result.ommCount > 0;
    bool othersKept  = forcedBaked;
    for(size_t t = 0; t < result.sourceTriangleCount; ++t)
    {
      const bool baked = result.perSourceTriangleGroup[t] != ~0u;
      if(materials[t] == forced)
        forcedBaked = forcedBaked && baked;
      else
        othersKept = othersKept && !baked;
    }
    check(forcedBaked, partition ? "forced material leaves bake under ForceNodeFlattening (partitioned)" :
                                   "forced material leaves bake under ForceNodeFlattening");
    if(partition)
      check(othersKept, "the other material stays source geometry when partitioned");
    ommlod_destroyOmmResult(&result);
  }

  options.forceBakeMaterialIds = nullptr;
  check(ommlod_createOmmProxies(&result, &mesh, 1, &source, 1, &options) == -1, "NULL forceBakeMaterialIds with a count returns -1");
}

// Leaves of a cost tree at `size`: descend while the node is larger than it.
void collectCostLeaves(const std::vector<ommlod_OmmCostNode>& nodes, int32_t node, float size, std::vector<int32_t>& leaves)
{
  const ommlod_OmmCostNode& n       = nodes[size_t(node)];
  const float               maxHalf = std::max(std::max(n.halfSizes[0], n.halfSizes[1]), n.halfSizes[2]);
  if(n.child0 < 0 || !(2.f * maxHalf > size))
  {
    leaves.push_back(node);
    return;
  }
  collectCostLeaves(nodes, n.child0, size, leaves);
  collectCostLeaves(nodes, n.child1, size, leaves);
}

void testCostTree()
{
  std::printf("-- ommlod_buildOmmCostTree\n");

  const CardSoup              soup   = makeCardSoup(300, {0, 1, 2});
  const ommlod_MeshDesc       mesh   = meshOf(soup);
  const ommlod_OmmSourceEntry source = {};

  ommlod_OmmOptions options = ommlod_getDefaultOmmOptions();
  options.flags             = ommlod_OmmFlagTriangle;
  options.targetError       = 0.03f;
  const float fineSize      = options.targetError * options.targetOmmScale;

  size_t nodeCount = 0, rootCount = 0;
  check(ommlod_buildOmmCostTree(&mesh, 1, &source, 1, &options, fineSize, nullptr, 0, nullptr, 0, &nodeCount, &rootCount) == 1
            && nodeCount > 1 && rootCount == 1,
        "a sizing call reports the counts and returns 1");
  std::vector<ommlod_OmmCostNode> nodes(nodeCount);
  std::vector<int32_t>            roots(rootCount);
  check(ommlod_buildOmmCostTree(&mesh, 1, &source, 1, &options, fineSize, nodes.data(), nodes.size(), roots.data(),
                                roots.size(), &nodeCount, &rootCount)
            == 0,
        "the second call fills the tree");

  // At the fine size and at coarser ones the leaves are createOmmProxies' leaves.
  bool leavesMatch = true;
  bool levelsMatch = true;
  for(float scale : {1.f, 2.f, 4.f})
  {
    options.targetError = 0.03f * scale;
    std::vector<int32_t> leaves;
    collectCostLeaves(nodes, roots[0], fineSize * scale, leaves);

    ommlod_OmmResult result = {};
    leavesMatch             = leavesMatch && ommlod_createOmmProxies(&result, &mesh, 1, &source, 1, &options) == 0
                  && result.ommCount == leaves.size() * 3;
    const float microTrianglesPerArea = ommlod_ommMicroTrianglesPerArea(&options, 0.f);
    for(size_t l = 0; l < leaves.size() && leavesMatch; ++l)
    {
      uint32_t levels[6];
      levelsMatch =
          levelsMatch
          && ommlod_ommLeafSubdivisionLevels(nodes[size_t(leaves[l])].halfSizes, microTrianglesPerArea, &options, levels) == 3;
      for(uint32_t k = 0; k < 3; ++k)
        levelsMatch = levelsMatch && levels[k] == result.ommDescs[l * 3 + k].subdivisionLevel;
    }
    ommlod_destroyOmmResult(&result);
  }
  check(leavesMatch, "the leaves recovered at each size are the leaves createOmmProxies bakes");
  check(levelsMatch, "ommLeafSubdivisionLevels predicts the emitted fragment levels");

  // With node flattening the bake decision is estimateOmmLeafBytes against the source cost.
  options.targetError = 0.03f;
  options.flags       = ommlod_OmmFlagTriangle | ommlod_OmmFlagEnableNodeFlattening;
  std::vector<int32_t> leaves;
  collectCostLeaves(nodes, roots[0], fineSize, leaves);
  const float microTrianglesPerArea = ommlod_ommMicroTrianglesPerArea(&options, fineSize);
  size_t      bakedLeaves           = 0;
  for(int32_t leaf : leaves)
  {
    const ommlod_OmmCostNode& node = nodes[size_t(leaf)];
    if(ommlod_estimateOmmLeafBytes(node.halfSizes, microTrianglesPerArea, &options)
       < size_t(node.triangleCount) * size_t(options.bytesPerTriangleSource))
      bakedLeaves++;
  }
  ommlod_OmmResult result = {};
  check(ommlod_createOmmProxies(&result, &mesh, 1, &source, 1, &options) == 0 && result.ommCount == bakedLeaves * 3,
        "estimateOmmLeafBytes reproduces the flattening decision");
  ommlod_destroyOmmResult(&result);

  options.flags |= ommlod_OmmFlagPartitionByMaterial;
  check(ommlod_buildOmmCostTree(&mesh, 1, &source, 1, &options, fineSize, nullptr, 0, nullptr, 0, &nodeCount, &rootCount) == 1
            && rootCount == 3,
        "PartitionByMaterial gives one root per material");
  check(ommlod_buildOmmCostTree(&mesh, 1, &source, 1, &options, fineSize, nullptr, 0, nullptr, 0, nullptr, &rootCount) == -1,
        "a NULL count pointer returns -1");
  options.targetOmmScale = 0.f;
  check(ommlod_buildOmmCostTree(&mesh, 1, &source, 1, &options, fineSize, nullptr, 0, nullptr, 0, &nodeCount, &rootCount) == -1
            && ommlod_ommMicroTrianglesPerArea(&options, 1.f) == 0.f,
        "invalid options return -1 and 0");
}

void testBakeInstanceGrid()
{
  std::printf("-- ommlod_computeBakeInstances\n");
  const float    aabbMin[3]     = {-1.f, 0.f, -1.f};
  const float    aabbMax[3]     = {1.f, 4.f, 1.f};
  const uint32_t geometryIndex  = 0;
  const float    spacing        = 8.f;
  float          offset         = 0.f;
  float          maxTranslation = 0.f;
  bool           separated      = true;
  float          previous[3]    = {-1.f, -1.f, -1.f};
  for(uint32_t g = 0; g < 4096; g++)
  {
    ommlod_BakeInstance instances[2];
    float               transform[12];
    if(ommlod_computeBakeInstances(instances, transform, nullptr, nullptr, aabbMin, aabbMax, nullptr, &geometryIndex, 1,
                                   &offset, spacing, 0)
       != 2)
    {
      separated = false;
      break;
    }
    const float translation[3] = {transform[3], transform[7], transform[11]};
    // Same source AABB every time, so two geometries overlap only if their
    // translations are closer than the spacing on every axis.
    if(g > 0 && std::fabs(translation[0] - previous[0]) < spacing && std::fabs(translation[1] - previous[1]) < spacing
       && std::fabs(translation[2] - previous[2]) < spacing)
      separated = false;
    for(int axis = 0; axis < 3; axis++)
    {
      maxTranslation = std::max(maxTranslation, std::fabs(translation[axis]));
      previous[axis] = translation[axis];
    }
  }
  check(separated, "consecutive geometries get disjoint bake-space cells");
  check(maxTranslation < 16.f * spacing, "4096 geometries stay within 16 cells per axis");
}

void testAllocArrayGuard()
{
  std::printf("-- ommlod::allocArray\n");
  check(ommlod::allocArray<uint64_t>(SIZE_MAX / sizeof(uint64_t) + 1) == nullptr, "a byte size past SIZE_MAX returns nullptr");
  check(ommlod::allocArray<uint32_t>(0) == nullptr, "a zero count returns nullptr");
  uint32_t* small = ommlod::allocArray<uint32_t>(4);
  check(small != nullptr, "a small count allocates");
  ommlod::freeArray(small);
}

}  // namespace

#if OMMLOD_TEST_CPU_BAKE
// Defined in ommlod_cpu_bake_test.cpp; returns the number of failed checks.
int ommlod_cpuBakeTests();
#endif

int main()
{
  testMesh("flat 4x4 grid", makeGrid(4, 0.f));
  testMesh("bumpy 8x8 grid", makeGrid(8, 0.05f));
  testMesh("bumpy 16x16 grid", makeGrid(16, 0.2f));
  testMesh("sphere 12x16", makeSphere(12, 16));

  check(ommlod_createSimplifier(nullptr, 3, nullptr, 1, 12) == nullptr, "createSimplifier rejects null inputs");
  check(ommlod_getSimplificationLevelCount(nullptr) == 0, "level count of a null simplifier is 0");
  check(ommlod_getSimplificationAtError(nullptr, 1.f).triangleCount == 0, "query on a null simplifier is zeroed");
  ommlod_destroySimplifier(nullptr);

  const uint32_t badIndices[3] = {0, 1, 7};
  const float    positions[9]  = {0, 0, 0, 1, 0, 0, 0, 1, 0};
  check(ommlod_createSimplifier(badIndices, 3, positions, 3, 12) == nullptr, "createSimplifier rejects an out-of-range index");

  testBakeSetup();
  testSortTargetsByGroup();
  testFillOmmBakeParams();
  testCreateOmmProxies();
  testNonFinitePositions();
  testLeafByteEstimates();
  testCyclicCollapseChains();
  testCollapseRecordCapacity();
  testSeamKeepsWedges();
  testSuperSampleClamp();
  testProxyFlags();
  testCostTree();
  testBakeInstanceGrid();
  testAllocArrayGuard();
#if OMMLOD_TEST_CPU_BAKE
  g_failures += ommlod_cpuBakeTests();
#endif
  check(ommlod_cHeaderCheck() == 0, "public headers compile as C with the C++ struct layouts");

  std::printf("%d failure(s)\n", g_failures);
  return g_failures ? 1 : 0;
}
