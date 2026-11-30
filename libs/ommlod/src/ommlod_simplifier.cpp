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
 * Mesh simplifier wrapper around meshoptimizer's
 * `meshopt_simplifyWithRecord`.  Implements the public API declared in
 * `ommlod.h`:
 *
 *   - `ommlod_createSimplifier` runs simplification once and stores
 *     the resulting per-vertex collapse remap plus a sorted "schedule"
 *     of (error, remaining-vertex-count) pairs in an opaque handle.
 *   - `ommlod_getSimplificationLevelCount` /
 *     `ommlod_getSimplificationSchedule` /
 *     `ommlod_getSimplificationAtError` query that handle.
 *   - `ommlod_simplify` rebuilds an index buffer at a target error
 *     level by walking the collapse chains up to that error.  This is
 *     the only function that touches the *original* index buffer
 *     again, so the API contract requires the same triangle count as
 *     was passed at create time (otherwise the chains would be applied
 *     to the wrong indices and produce silently corrupt output).
 *
 * Failure modes (all return 0 / nullptr; release builds strip asserts,
 * so bad inputs surface through the documented sentinel instead):
 *   - any required pointer null,
 *   - indexCount not a multiple of 3, or an index >= vertexCount,
 *   - allocation failure,
 *   - vertexPositionsStride outside [12, 256] or not a multiple of 4,
 *   - triangle count mismatch between create and simplify calls,
 *   - vertexCount or indexCount == 0,
 *   - more than UINT32_MAX vertices or triangles,
 *   - collapse records that form a cycle (a meshoptimizer defect),
 *   - NaN targetError.
 */

#include "ommlod_internal.h"
#include <meshoptimizer.h>

// The seam handling below needs one collapse record per wedge, which upstream
// meshoptimizer and earlier versions of the NVIDIA patch do not produce.
#if !defined(MESHOPT_NVIDIA_RECORD_VERSION) || MESHOPT_NVIDIA_RECORD_VERSION < 2
#error "ommlod needs the NVIDIA-patched meshoptimizer (MESHOPT_NVIDIA_RECORD_VERSION >= 2)"
#endif

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <vector>

/* ---- Collapse chains (declared in ommlod_internal.h) -------------------- */

namespace ommlod {

bool resolveCollapseChains(const VertexCollapseRemap* vertexRemap, size_t vertexCount, VertexInfo* vertexInfo)
{
  for(size_t v = 0; v < vertexCount; ++v)
  {
    vertexInfo[v].root  = ~0u;
    vertexInfo[v].depth = ~0u;
  }

  // An explicit stack instead of recursion: a chain can be as long as the
  // mesh has vertices.  The vertices on it are distinct unless the targets
  // form a cycle, so the stack never needs more than vertexCount entries.
  std::vector<uint32_t> stack(vertexCount);
  for(size_t v = 0; v < vertexCount; ++v)
  {
    // Walk to the root, pushing the unresolved vertices.
    size_t   stackSize = 0;
    uint32_t cur       = uint32_t(v);
    while(vertexInfo[cur].depth == ~0u)
    {
      const uint32_t next = vertexRemap[cur].target;
      if(next == cur)
      {
        vertexInfo[cur].depth = 0;
        vertexInfo[cur].root  = cur;
        break;
      }
      if(stackSize == vertexCount)
        return false;
      stack[stackSize++] = cur;
      cur                = next;
    }

    // Propagate the depth back down the chain.
    for(size_t i = stackSize; i > 0; --i)
    {
      const uint32_t s    = stack[i - 1];
      const uint32_t t    = vertexRemap[s].target;
      vertexInfo[s].depth = vertexInfo[t].depth + 1;
      vertexInfo[s].root  = vertexInfo[t].root;
    }
  }
  return true;
}

}  // namespace ommlod

/* ---- Internal types ---------------------------------------------------- */

namespace {

using ommlod::VertexCollapseRemap;
using ommlod::VertexInfo;

struct ScheduleEntry
{
  float    error;
  uint32_t vertexCount;
};

struct SimulationResult
{
  bool  degenerate;
  float error;
};

/* Degenerate once two corners share a position, whichever seam copies they are;
   `weld` maps each vertex to the first vertex at its position. */
bool isDegenerate(uint32_t a, uint32_t b, uint32_t c, const uint32_t* weld)
{
  a = weld[a];
  b = weld[b];
  c = weld[c];
  return a == b || a == c || b == c;
}

/* Simulate triangle simplification: walk all three vertices down their
   collapse chains in lockstep until the triangle degenerates (two or
   more corners reach the same position) or all collapses are exhausted.  Returns
   whether the triangle degenerates and the error at which it does.
   Used twice: first to estimate per-terminal-vertex decimation error,
   then again post-pruning to harvest the actual error levels at which
   triangles vanish - the schedule. */
SimulationResult simulateTriangle(uint32_t                   i0,
                                  uint32_t                   i1,
                                  uint32_t                   i2,
                                  const VertexInfo*          vertexInfo,
                                  const VertexCollapseRemap* vertexRemap,
                                  const uint32_t*            weld)
{
  uint32_t depth = vertexInfo[i0].depth;
  if(vertexInfo[i1].depth > depth)
    depth = vertexInfo[i1].depth;
  if(vertexInfo[i2].depth > depth)
    depth = vertexInfo[i2].depth;

  float e0 = 0, e1 = 0, e2 = 0;

  while(depth && !isDegenerate(i0, i1, i2, weld))
  {
    if(vertexInfo[i0].depth == depth)
    {
      if(vertexRemap[i0].error > e0)
        e0 = vertexRemap[i0].error;
      i0 = vertexRemap[i0].target;
    }
    if(vertexInfo[i1].depth == depth)
    {
      if(vertexRemap[i1].error > e1)
        e1 = vertexRemap[i1].error;
      i1 = vertexRemap[i1].target;
    }
    if(vertexInfo[i2].depth == depth)
    {
      if(vertexRemap[i2].error > e2)
        e2 = vertexRemap[i2].error;
      i2 = vertexRemap[i2].target;
    }
    depth--;
  }

  SimulationResult result;

  if(isDegenerate(i0, i1, i2, weld))
  {
    const uint32_t w0         = weld[i0];
    const uint32_t w1         = weld[i1];
    const uint32_t w2         = weld[i2];
    float          degenError = FLT_MAX;
    if(w0 == w1)
      degenError = std::min(degenError, std::max(e0, e1));
    if(w0 == w2)
      degenError = std::min(degenError, std::max(e0, e2));
    if(w1 == w2)
      degenError = std::min(degenError, std::max(e1, e2));
    result.degenerate = true;
    result.error      = degenError;
  }
  else
  {
    result.degenerate = false;
    result.error      = vertexRemap[i0].error;
  }

  return result;
}

}  // namespace

/* ---- Opaque handle ----------------------------------------------------- */

struct ommlod_Simplifier_s
{
  std::vector<VertexCollapseRemap> vertexRemap;
  std::vector<uint32_t>            weld;  // first vertex at each vertex's position
  std::vector<ScheduleEntry>       schedule;
  uint32_t                         numTriangles = 0;
};

/* ---- API implementation ------------------------------------------------ */

extern "C" {

/* Body of ommlod_createSimplifier once the arguments are validated; may throw
   std::bad_alloc, which the entry point turns into a NULL return. */
static ommlod_Simplifier createSimplifierUnchecked(const uint32_t* indices,
                                                   size_t          indexCount,
                                                   const float*    vertexPositions,
                                                   size_t          vertexCount,
                                                   size_t          vertexPositionsStride);

/* Body of ommlod_simplify once the arguments are validated; may throw
   std::bad_alloc, which the entry point turns into a 0 return. */
static size_t simplifyUnchecked(uint32_t*                               destination,
                                uint32_t*                               destinationMaterials,
                                const std::vector<VertexCollapseRemap>& vertexRemap,
                                const std::vector<uint32_t>&            weld,
                                const uint32_t*                         indices,
                                size_t                                  numTriangles,
                                const uint32_t*                         materialIds,
                                float                                   targetError);

OMMLOD_API ommlod_Simplifier ommlod_createSimplifier(const uint32_t* indices,
                                                     size_t          indexCount,
                                                     const float*    vertexPositions,
                                                     size_t          vertexCount,
                                                     size_t          vertexPositionsStride)
{
  if(!indices || !vertexPositions || indexCount == 0 || vertexCount == 0)
    return nullptr;
  if(indexCount % 3 != 0)
    return nullptr;
  // Vertex and triangle counts are stored and iterated as uint32_t.
  if(vertexCount > UINT32_MAX || indexCount / 3 > UINT32_MAX)
    return nullptr;
  // meshoptimizer's stride contract; release builds strip its asserts.
  if(vertexPositionsStride < 3 * sizeof(float) || vertexPositionsStride > 256 || vertexPositionsStride % sizeof(float) != 0)
    return nullptr;
  // meshoptimizer only asserts the index range.
  for(size_t i = 0; i < indexCount; ++i)
  {
    if(indices[i] >= vertexCount)
      return nullptr;
  }

  try
  {
    return createSimplifierUnchecked(indices, indexCount, vertexPositions, vertexCount, vertexPositionsStride);
  }
  catch(...)
  {
    return nullptr;
  }
}

static ommlod_Simplifier createSimplifierUnchecked(const uint32_t* indices,
                                                   size_t          indexCount,
                                                   const float*    vertexPositions,
                                                   size_t          vertexCount,
                                                   size_t          vertexPositionsStride)
{
  const size_t numTriangles = indexCount / 3;
  // Only collapses within this fraction of their root's decimation error are
  // kept; larger ones are undone so the schedule tracks the fine collapses.
  const float    relativeDecimationError = 0.03f;
  const uint32_t invalid                 = ~0u;

  // Run meshopt simplification with record to obtain edge-collapse
  // records.  We never use the simplified index buffer it produces
  // (`unusedIndices`) - we only want the per-edge collapse history so
  // we can rebuild any LOD on demand inside `ommlod_simplify`.
  // Target indexCount=0 / target_error=FLT_MAX asks meshopt to
  // simplify as far as it can.
  std::vector<uint32_t>                   unusedIndices(indexCount);
  std::vector<meshopt_EdgeCollapseRecord> records(vertexCount);
  size_t                                  outRecordsCount = 0;

  meshopt_simplifyWithRecord(unusedIndices.data(), indices, indexCount, vertexPositions, vertexCount,
                             vertexPositionsStride, 0, FLT_MAX, meshopt_SimplifyErrorAbsolute | meshopt_SimplifyPrune,
                             nullptr, records.data(), records.size(), &outRecordsCount);

  records.resize(outRecordsCount);

  std::vector<uint32_t> weld(vertexCount);
  meshopt_generatePositionRemap(weld.data(), vertexPositions, vertexCount, vertexPositionsStride);

  // Initialize vertex remap to identity
  std::vector<VertexCollapseRemap> vertexRemap(vertexCount);
  for(uint32_t vi = 0; vi < vertexCount; ++vi)
  {
    vertexRemap[vi].target = vi;
    vertexRemap[vi].error  = 0;
  }

  // Apply collapse records
  for(size_t i = 0; i < outRecordsCount; ++i)
  {
    const meshopt_EdgeCollapseRecord& cr   = records[i];
    uint32_t                          from = cr.v0;
    uint32_t                          to   = (cr.v1 == invalid ? from : cr.v1);

    vertexRemap[from].target = to;
    vertexRemap[from].error  = cr.error;
  }

  // Find the terminal vertex and the depth to the terminal vertex for each vertex
  std::vector<VertexInfo> vertexInfo(vertexCount);
  if(!ommlod::resolveCollapseChains(vertexRemap.data(), vertexCount, vertexInfo.data()))
    return nullptr;

  // Decimation error per welded root position, starting from the roots' own (prune) errors, so every
  // wedge of a seam takes the same pruning decision; per-copy decisions would crack the seam.
  std::vector<float> decimationError(vertexCount, 0.f);
  for(uint32_t v = 0; v < (uint32_t)vertexCount; ++v)
  {
    if(vertexInfo[v].depth == 0)
      decimationError[weld[v]] = std::max(decimationError[weld[v]], vertexRemap[v].error);
  }
  for(size_t ti = 0; ti < numTriangles; ti++)
  {
    uint32_t i0 = indices[ti * 3 + 0];
    uint32_t i1 = indices[ti * 3 + 1];
    uint32_t i2 = indices[ti * 3 + 2];

    uint32_t r0 = weld[vertexInfo[i0].root];
    uint32_t r1 = weld[vertexInfo[i1].root];
    uint32_t r2 = weld[vertexInfo[i2].root];

    SimulationResult sim = simulateTriangle(i0, i1, i2, vertexInfo.data(), vertexRemap.data(), weld.data());

    decimationError[r0] = std::max(decimationError[r0], sim.error);
    decimationError[r1] = std::max(decimationError[r1], sim.error);
    decimationError[r2] = std::max(decimationError[r2], sim.error);
  }

  // Prune contractions near the decimation threshold
  for(uint32_t v = 0; v < (uint32_t)vertexCount; ++v)
  {
    if(vertexRemap[v].error > decimationError[weld[vertexInfo[v].root]] * relativeDecimationError)
      vertexRemap[v].target = v;
  }

  // Find the errors at which triangles vanish (post-pruning)
  std::vector<float> scheduleErrors;
  for(size_t ti = 0; ti < numTriangles; ti++)
  {
    uint32_t i0 = indices[ti * 3 + 0];
    uint32_t i1 = indices[ti * 3 + 1];
    uint32_t i2 = indices[ti * 3 + 2];

    SimulationResult sim = simulateTriangle(i0, i1, i2, vertexInfo.data(), vertexRemap.data(), weld.data());

    if(sim.degenerate)
      scheduleErrors.push_back(sim.error);
  }

  std::sort(scheduleErrors.begin(), scheduleErrors.end());

  // Build sorted list of vertex remap errors for collapsing vertices
  std::vector<float> remapErrors;
  remapErrors.reserve(vertexCount);
  for(uint32_t v = 0; v < (uint32_t)vertexCount; ++v)
  {
    if(vertexRemap[v].target != v)
      remapErrors.push_back(vertexRemap[v].error);
  }
  std::sort(remapErrors.begin(), remapErrors.end());

  // Single pass to compute remaining live vertex count per schedule level
  std::vector<ScheduleEntry> schedule;
  schedule.reserve(scheduleErrors.size());
  size_t remapIdx = 0;
  for(size_t si = 0; si < scheduleErrors.size(); ++si)
  {
    float errorLevel = scheduleErrors[si];
    while(remapIdx < remapErrors.size() && remapErrors[remapIdx] <= errorLevel)
      ++remapIdx;

    ScheduleEntry entry;
    entry.error       = errorLevel;
    entry.vertexCount = (uint32_t)(vertexCount - remapIdx);
    schedule.push_back(entry);
  }

  // Allocate and populate the opaque simplifier handle
  ommlod_Simplifier simplifier = new ommlod_Simplifier_s();
  simplifier->numTriangles     = static_cast<uint32_t>(numTriangles);
  simplifier->vertexRemap      = std::move(vertexRemap);
  simplifier->weld             = std::move(weld);
  simplifier->schedule         = std::move(schedule);

  return simplifier;
}

OMMLOD_API void ommlod_destroySimplifier(ommlod_Simplifier simplifier)
{
  delete simplifier;
}

OMMLOD_API size_t ommlod_getSimplificationLevelCount(ommlod_Simplifier simplifier)
{
  if(!simplifier)
    return 0;
  return simplifier->schedule.size() + 1;
}

OMMLOD_API size_t ommlod_getSimplificationSchedule(ommlod_Simplifier simplifier, struct ommlod_SimplificationLevel* levels, size_t count)
{
  if(!simplifier || !levels || count == 0)
    return 0;

  const uint32_t numTriangles  = simplifier->numTriangles;
  const size_t   numVertices   = simplifier->vertexRemap.size();
  const size_t   scheduleCount = simplifier->schedule.size() + 1;
  const size_t   toWrite       = std::min(count, scheduleCount);

  size_t written = 0;

  // Base level: full mesh
  if(written < toWrite)
  {
    levels[written].error         = 0;
    levels[written].triangleCount = numTriangles;
    levels[written].vertexCount   = numVertices;
    written++;
  }

  // Schedule entries: each removes one triangle
  uint32_t triCount = numTriangles;
  for(size_t i = 0; i < simplifier->schedule.size() && written < toWrite; ++i)
  {
    --triCount;
    levels[written].error         = simplifier->schedule[i].error;
    levels[written].triangleCount = triCount;
    levels[written].vertexCount   = simplifier->schedule[i].vertexCount;
    written++;
  }

  return written;
}

OMMLOD_API struct ommlod_SimplificationLevel ommlod_getSimplificationAtError(ommlod_Simplifier simplifier, float targetError)
{
  ommlod_SimplificationLevel result = {};
  // NaN matches no schedule entry; reject it as ommlod_simplify does.
  if(!simplifier || std::isnan(targetError))
    return result;

  const std::vector<ScheduleEntry>& sched        = simplifier->schedule;
  uint32_t                          numTriangles = simplifier->numTriangles;
  size_t                            numVertices  = simplifier->vertexRemap.size();

  // Find how many schedule entries have error <= targetError.  `schedule` is
  // sorted by error (see ommlod_createSimplifier), so a binary search finds the
  // count; the LOD solver calls this once per (element, merge-record) pair.
  const size_t idx = size_t(std::upper_bound(sched.begin(), sched.end(), targetError,
                                             [](float value, const ScheduleEntry& entry) { return value < entry.error; })
                            - sched.begin());

  result.error         = targetError;
  result.triangleCount = numTriangles - (uint32_t)idx;
  result.vertexCount   = (idx == 0) ? numVertices : sched[idx - 1].vertexCount;

  return result;
}

OMMLOD_API size_t ommlod_simplify(uint32_t*         destination,
                                  uint32_t*         destinationMaterials,
                                  ommlod_Simplifier simplifier,
                                  const uint32_t*   indices,
                                  size_t            indexCount,
                                  const uint32_t*   materialIds,
                                  float             targetError)
{
  if(!destination || !simplifier || !indices || indexCount == 0)
    return 0;
  if(indexCount % 3 != 0)
    return 0;
  if(destinationMaterials && !materialIds)
    return 0;
  if(std::isnan(targetError))
    return 0;

  const size_t numTriangles = indexCount / 3;
  // The simplifier was built on a specific input mesh; the collapse
  // chains only make sense relative to that mesh.  A mismatch here
  // would silently produce indices into the wrong vertex space, so
  // fail loudly instead.
  if(numTriangles != simplifier->numTriangles)
    return 0;

  const std::vector<VertexCollapseRemap>& vertexRemap = simplifier->vertexRemap;
  const size_t                            numVertices = vertexRemap.size();
  for(size_t i = 0; i < indexCount; ++i)
  {
    if(indices[i] >= numVertices)
      return 0;
  }

  try
  {
    return simplifyUnchecked(destination, destinationMaterials, vertexRemap, simplifier->weld, indices, numTriangles,
                             materialIds, targetError);
  }
  catch(...)
  {
    return 0;
  }
}

static size_t simplifyUnchecked(uint32_t*                               destination,
                                uint32_t*                               destinationMaterials,
                                const std::vector<VertexCollapseRemap>& vertexRemap,
                                const std::vector<uint32_t>&            weld,
                                const uint32_t*                         indices,
                                size_t                                  numTriangles,
                                const uint32_t*                         materialIds,
                                float                                   targetError)
{
  const size_t numVertices = vertexRemap.size();

  // Build the runtime remap by walking collapse chains up to targetError, inclusive like
  // ommlod_getSimplificationAtError so the output never exceeds the triangle count it reported.
  std::vector<uint32_t> remap(numVertices, ~0u);
  std::vector<uint32_t> stack;

  for(uint32_t vi = 0; vi < static_cast<uint32_t>(numVertices); vi++)
  {
    if(remap[vi] != ~0u)
      continue;

    remap[vi] = vi;

    uint32_t ti = vi;
    while(ti != vertexRemap[ti].target && vertexRemap[ti].error <= targetError)
    {
      stack.push_back(ti);
      ti = vertexRemap[ti].target;
    }

    for(size_t si = 0; si < stack.size(); ++si)
      remap[stack[si]] = ti;
    stack.clear();
  }

  // Emit non-degenerate triangles.  Copies of a position count as merged from
  // error 0, where the schedule drops the triangles they make zero-area; below
  // that the input comes back unchanged.
  const bool welded      = targetError >= 0.f;
  size_t     outTriCount = 0;
  for(size_t tri = 0; tri < numTriangles; ++tri)
  {
    uint32_t i0 = remap[indices[tri * 3 + 0]];
    uint32_t i1 = remap[indices[tri * 3 + 1]];
    uint32_t i2 = remap[indices[tri * 3 + 2]];

    const bool degenerate = welded ? isDegenerate(i0, i1, i2, weld.data()) : (i0 == i1 || i0 == i2 || i1 == i2);
    if(!degenerate)
    {
      destination[outTriCount * 3 + 0] = i0;
      destination[outTriCount * 3 + 1] = i1;
      destination[outTriCount * 3 + 2] = i2;

      if(destinationMaterials)
        destinationMaterials[outTriCount] = materialIds[tri];

      outTriCount++;
    }
  }

  return outTriCount;
}

}  // extern "C"
