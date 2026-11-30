/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// forest_loader.cpp --- top-level loadPlants dispatcher + post-load helpers.
// The actual asset parsing lives in forest_loader_speedtree_xml.cpp.
//
// After parsing, this TU runs:
//   - computeMaterialAssetStats  : per-material average texture UV density, packed
//                                  into the material metadata so OMM-proxy hits can
//                                  derive a texture gradient (omm_sparse_data_utils.h).
//   - mergeGeometryCoOccurrences : detect element-geometries that always co-occur
//                                  with the same (plant, bone) pairs and fuse them
//                                  into one merged geometry; cuts BLAS / element
//                                  count without altering the visual.
// Output of loadPlants: forest.uniquePlants populated with skeletons, elements, and
// LOD-0 geometries.  The LOD baker (plant_lod_bake.cpp) takes over from here.

#include "forest_loader.hpp"

#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"


#include <cmath>
#include <filesystem>
#include <map>

namespace {

// (uniquePlantIndex, boneIndex) -- identifies "where" a geometry shows up in the forest.
using PlantBonePair = std::pair<uint32_t, uint32_t>;

// One <plant, bone, element> tuple for a single geometry occurrence.
struct CoOccurrenceTuple
{
  uint32_t uniquePlantIndex;
  uint32_t boneIndex;
  uint32_t elementIndex;
};

// One geometry's contribution to a co-occurrence group: the geometry index and
// the per-occurrence element indices, ordered by the group's sorted plant-bone signature.
struct GeometryInGroup
{
  uint32_t              geometryIndex;
  std::vector<uint32_t> elementIndices;
};

// Geometries grouped by their full sorted set of plant-bone occurrences.
// The map key is the signature; the value is the list of geometries with that signature.
using CoOccurrenceGroupMap = std::map<std::vector<PlantBonePair>, std::vector<GeometryInGroup>>;

// Mutable cross-phase state for one mergeGeometryCoOccurrences call.
// initialGeometryCount snapshots the geometry count before any merged geometry
// is appended. Merges rewrite the reference elements in place and append no
// element, so initialElementCount stays the element count. The "was merged"
// arrays are indexed by original (pre-merge) indices.
struct MergeCoOccurrenceContext
{
  forestgen::Forest&   forest;
  uint32_t             initialGeometryCount = 0u;
  uint32_t             initialElementCount  = 0u;
  std::vector<uint8_t> geometryWasMerged;
  std::vector<uint8_t> elementWasMerged;
  uint32_t             numGeometriesRemoved = 0u;
  uint32_t             numElementsRemoved   = 0u;
};

// Progressive material-merge state tracked while a cluster grows.
//
// Two acceptance rules are supported simultaneously and we accept the candidate
// if EITHER rule still holds with it included:
//   Rule 1 (per-pair): no member geometry has per-triangle materials, AND for
//           every occurrence index every member's element shares the same material
//           as the reference element at that occurrence (perPairMat is fixed by
//           the reference and never widened). The merged element's materialIndex
//           is then perPairMat[ei] -> no per-triangle storage needed.
//   Rule 2 (uniform): every non-per-tri member is internally uniform across
//           occurrences. Per-triangle materials must be emitted because the
//           members may disagree with each other; for non-per-tri members we
//           splat their (single) material across all triangles.
struct MaterialMergeState
{
  bool                  curHasPerTri = false;
  std::vector<uint32_t> perPairMat;                       // Rule 1: target material per occurrence
  bool                  perPairValid             = true;  // Rule 1 still satisfied
  bool                  allNonPerTriUniformValid = true;  // Rule 2 still satisfied
};

// Result of scanning candidates against a reference: indices INTO geoms (0 is
// always present and refers to the reference itself) plus the final progressive
// material state used by the emit phase.
struct ClusterMatch
{
  std::vector<size_t> matchedIndices;
  MaterialMergeState  finalState;
};

// Compare two 4x4 matrices with an absolute + relative tolerance per component.
bool matAlmostEqual(const glm::mat4& a, const glm::mat4& b, float absEps, float relEps)
{
  for(int32_t r = 0; r < 4; ++r)
  {
    for(int32_t c = 0; c < 4; ++c)
    {
      const float va   = a[r][c];
      const float vb   = b[r][c];
      const float diff = fabsf(va - vb);
      const float tol  = absEps + relEps * fmaxf(fabsf(va), fabsf(vb));
      // Written so that a NaN component compares unequal.
      if(!(diff <= tol))
        return false;
    }
  }
  return true;
}

// True if all referenced elements share the same materialIndex (or the list is empty).
bool isUniformAcrossOccurrences(const forestgen::Forest& f, const std::vector<uint32_t>& elemIndices)
{
  if(elemIndices.empty())
    return true;
  const uint32_t base = f.elements[elemIndices[0]].materialIndex;
  for(size_t ei = 1; ei < elemIndices.size(); ++ei)
  {
    if(f.elements[elemIndices[ei]].materialIndex != base)
      return false;
  }
  return true;
}

// Step 1: For every geometry index, list the <plant, bone, element> triples
// that reference it via geometryIndex[0] of an element.
// Elements without bone weights or with invalid geometry indices are skipped.
std::vector<std::vector<CoOccurrenceTuple>> buildCoOccurrenceIndex(const forestgen::Forest& f)
{
  std::vector<std::vector<CoOccurrenceTuple>> tuplesByGeometry(f.geometries.size());
  for(size_t ei = 0; ei < f.elements.size(); ++ei)
  {
    const forestgen::PlantElement& e = f.elements[ei];
    if(e.boneWeights.empty())
      continue;
    const uint32_t gi = e.geometryIndex[0];
    if(gi == ~0u || gi >= f.geometries.size())
      continue;
    const uint32_t boneIndex = e.boneWeights[0].boneIndex;
    tuplesByGeometry[gi].push_back({e.uniquePlantIndex, boneIndex, static_cast<uint32_t>(ei)});
  }
  return tuplesByGeometry;
}

// Step 2: Group geometries by their sorted unique <plant,bone> set.
// Geometries that hit the same <plant,bone> twice (same bone gets multiple
// elements of the same geometry) are excluded -- they cannot be merged because
// the per-occurrence correspondence is not 1:1.
// Mutates input: sorts each per-geometry tuple list in place.
CoOccurrenceGroupMap groupGeometriesBySignature(std::vector<std::vector<CoOccurrenceTuple>>& tuplesByGeometry)
{
  CoOccurrenceGroupMap groups;
  for(uint32_t gi = 0; gi < tuplesByGeometry.size(); ++gi)
  {
    std::vector<CoOccurrenceTuple>& tuples = tuplesByGeometry[gi];
    if(tuples.empty())
      continue;

    std::sort(tuples.begin(), tuples.end(), [](const CoOccurrenceTuple& a, const CoOccurrenceTuple& b) {
      if(a.uniquePlantIndex != b.uniquePlantIndex)
        return a.uniquePlantIndex < b.uniquePlantIndex;
      if(a.boneIndex != b.boneIndex)
        return a.boneIndex < b.boneIndex;
      return a.elementIndex < b.elementIndex;
    });

    std::vector<PlantBonePair> pairs;
    pairs.reserve(tuples.size());
    std::vector<uint32_t> elements;
    elements.reserve(tuples.size());
    for(const CoOccurrenceTuple& t : tuples)
    {
      pairs.emplace_back(t.uniquePlantIndex, t.boneIndex);
      elements.push_back(t.elementIndex);
    }

    bool hasConsecutiveDuplicate = false;
    for(size_t i = 1; i < pairs.size(); ++i)
    {
      if(pairs[i] == pairs[i - 1])
      {
        hasConsecutiveDuplicate = true;
        break;
      }
    }
    if(hasConsecutiveDuplicate)
      continue;

    groups[std::move(pairs)].push_back({gi, std::move(elements)});
  }
  return groups;
}

// Step 3: Count groups containing at least 2 geometries (the only ones that can be merged).
size_t countMergeableGroups(const CoOccurrenceGroupMap& groups)
{
  size_t count = 0;
  for(const std::pair<const std::vector<PlantBonePair>, std::vector<GeometryInGroup>>& kv : groups)
  {
    if(kv.second.size() >= 2)
      ++count;
  }
  return count;
}

// Step 4: Pick geoms.front() as reference and scan geoms[1..] for candidates whose
// per-occurrence relative transform to the reference is constant across all occurrences
// AND whose materials still satisfy Rule 1 or Rule 2 of MaterialMergeState.
// Returns the matched indices into geoms (always includes 0 = reference) plus the
// final progressive material state used by the emit phase.
ClusterMatch findMatchingCluster(const forestgen::Forest& f, const std::vector<GeometryInGroup>& geoms)
{
  ClusterMatch out;
  out.matchedIndices.push_back(0);  // reference itself

  const uint32_t                    refGeomIndex   = geoms.front().geometryIndex;
  const std::vector<uint32_t>&      refElemIndices = geoms.front().elementIndices;
  const forestgen::PlantElementType elementType    = f.elements[refElemIndices.front()].type;
  const size_t                      numOccurrences = refElemIndices.size();

  out.finalState.curHasPerTri = !f.geometries[refGeomIndex].perTriangleMaterialId.empty();
  out.finalState.perPairMat.assign(numOccurrences, ~0u);
  for(size_t ei = 0; ei < numOccurrences; ++ei)
    out.finalState.perPairMat[ei] = f.elements[refElemIndices[ei]].materialIndex;
  out.finalState.perPairValid             = true;
  out.finalState.allNonPerTriUniformValid = true;
  if(!out.finalState.curHasPerTri)
    out.finalState.allNonPerTriUniformValid = isUniformAcrossOccurrences(f, refElemIndices);

  for(size_t ci = 1; ci < geoms.size(); ++ci)
  {
    const uint32_t               candGeomIndex   = geoms[ci].geometryIndex;
    const std::vector<uint32_t>& candElemIndices = geoms[ci].elementIndices;

    if(candElemIndices.size() != refElemIndices.size())
      continue;
    if(f.elements[candElemIndices.front()].type != elementType)
      continue;

    // Geometric consistency: every per-occurrence rel transform must match.
    bool        consistent = true;
    glm::mat4   baseRel    = glm::mat4(1.0f);
    bool        baseInit   = false;
    const float absEps     = 1.0e-3f;
    const float relEps     = 1.0e-3f;
    for(size_t ei = 0; ei < refElemIndices.size(); ++ei)
    {
      const forestgen::PlantElement& refElem  = f.elements[refElemIndices[ei]];
      const forestgen::PlantElement& candElem = f.elements[candElemIndices[ei]];
      const glm::mat4                rel      = glm::inverse(refElem.transform) * candElem.transform;
      if(!baseInit)
      {
        baseRel  = rel;
        baseInit = true;
      }
      else if(!matAlmostEqual(rel, baseRel, absEps, relEps))
      {
        consistent = false;
        break;
      }
    }
    if(!consistent)
      continue;

    // Material constraints (progressive)
    const bool candHasPerTri = !f.geometries[candGeomIndex].perTriangleMaterialId.empty();
    bool       candUniform   = true;
    if(!candHasPerTri)
      candUniform = isUniformAcrossOccurrences(f, candElemIndices);

    const bool newHasPerTri = out.finalState.curHasPerTri || candHasPerTri;

    bool newPerPairValid = out.finalState.perPairValid;
    if(!newHasPerTri && newPerPairValid)
    {
      for(size_t ei = 0; ei < numOccurrences; ++ei)
      {
        const uint32_t matCand = f.elements[candElemIndices[ei]].materialIndex;
        if(matCand != out.finalState.perPairMat[ei])
        {
          newPerPairValid = false;
          break;
        }
      }
    }

    const bool newAllNonPerTriUniformValid = out.finalState.allNonPerTriUniformValid && (candHasPerTri || candUniform);

    if((!newHasPerTri && newPerPairValid) || newAllNonPerTriUniformValid)
    {
      out.matchedIndices.push_back(ci);
      out.finalState.curHasPerTri             = newHasPerTri;
      out.finalState.perPairValid             = newPerPairValid;
      out.finalState.allNonPerTriUniformValid = newAllNonPerTriUniformValid;
    }
  }

  return out;
}

// Build one merged PlantElementGeometry from a matched cluster.
// `relTransforms[mi]` is the transform that takes geoms[matched[mi]] vertices
// into the reference's local space; `producePerTri` selects whether the merged
// geometry carries per-triangle materials (Rule 2 path).
forestgen::PlantElementGeometry buildMergedGeometry(const forestgen::Forest&            f,
                                                    const std::vector<GeometryInGroup>& geoms,
                                                    const std::vector<size_t>&          matchedIndices,
                                                    const std::vector<glm::mat4>&       relTransforms,
                                                    bool                                producePerTri,
                                                    const std::vector<uint32_t>&        uniformMatPerGeom)
{
  forestgen::PlantElementGeometry merged = {};
  merged.geometryLod                     = 0u;
  merged.lod                             = 0u;
  merged.skeletonIndex                   = ~0u;
  // At load time, error metrics are zero by definition.
  merged.lodOmmError    = 0.f;
  merged.lodNonOmmError = 0.f;

  for(size_t mi = 0; mi < matchedIndices.size(); ++mi)
  {
    const uint32_t                         gi      = geoms[matchedIndices[mi]].geometryIndex;
    const glm::mat4                        rel     = relTransforms[mi];
    const forestgen::PlantElementGeometry& srcGeom = f.geometries[gi];
    merged.skeletonIndex                           = srcGeom.skeletonIndex;

    const size_t    baseVertex = merged.vertices.size();
    const glm::mat3 normalMat  = glm::mat3(glm::transpose(glm::inverse(rel)));
    for(size_t vi = 0; vi < srcGeom.vertices.size(); ++vi)
    {
      scene::Vertex v   = srcGeom.vertices[vi];
      v.position        = glm::vec3(rel * glm::vec4(v.position, 1.f));
      const glm::vec3 n = scene::decompress_unit_vec(v.octantNormal);
      v.octantNormal    = scene::compress_unit_vec(glm::normalize(normalMat * n));
      merged.vertices.push_back(v);
    }

    for(size_t ti = 0; ti < srcGeom.triangles.size(); ++ti)
    {
      glm::uvec3 t = srcGeom.triangles[ti];
      t[0] += static_cast<uint32_t>(baseVertex);
      t[1] += static_cast<uint32_t>(baseVertex);
      t[2] += static_cast<uint32_t>(baseVertex);
      merged.triangles.push_back(t);

      if(producePerTri)
      {
        uint32_t perTriMat;
        if(!srcGeom.perTriangleMaterialId.empty())
          perTriMat = srcGeom.perTriangleMaterialId[ti];
        else
          // Splat the geometry's single material across its triangles when others in the
          // cluster carry per-triangle data (Rule 2 fallback).
          perTriMat = uniformMatPerGeom[mi];
        merged.perTriangleMaterialId.push_back(perTriMat);
      }
    }

    // OMM data is produced by the baker, never present at load time.
    assert(srcGeom.ommIndices.empty());
  }

  glm::vec3 aabbMin = glm::vec3(FLT_MAX);
  glm::vec3 aabbMax = glm::vec3(-FLT_MAX);
  for(const scene::Vertex& v : merged.vertices)
  {
    aabbMin = glm::min(aabbMin, v.position);
    aabbMax = glm::max(aabbMax, v.position);
  }
  merged.aabbMin           = aabbMin;
  merged.aabbMax           = aabbMax;
  merged.numNonOMMVertices = static_cast<uint32_t>(merged.vertices.size());
  return merged;
}

// Replace each reference element in place with a "merged element" pointing at
// mergedGeometryIndex. Reusing the slot keeps per-plant element runs contiguous;
// elementWasMerged for the reference is cleared so the compaction pass keeps it.
void replaceReferenceElementsWithMerged(forestgen::Forest&           f,
                                        const std::vector<uint32_t>& refElemIndices,
                                        uint32_t                     mergedGeometryIndex,
                                        forestgen::PlantElementType  elementType,
                                        bool                         producePerTri,
                                        const std::vector<uint32_t>& perPairMat,
                                        std::vector<uint8_t>&        elementWasMerged)
{
  for(size_t ei = 0; ei < refElemIndices.size(); ++ei)
  {
    const uint32_t           refElemIndex = refElemIndices[ei];
    forestgen::PlantElement& refElem      = f.elements[refElemIndex];

    forestgen::PlantElement mergedElem = {};
    // Both LOD slots get the merged geometry; the LOD baker may overwrite later.
    for(size_t li = 0; li < PLANT_GEOMETRY_LODS; ++li)
      mergedElem.geometryIndex[li] = mergedGeometryIndex;
    mergedElem.type        = elementType;
    mergedElem.transform   = refElem.transform;
    mergedElem.parentIndex = refElem.parentIndex;
    mergedElem.branchLevel = refElem.branchLevel;
    // Rule 1: pick per-pair material; Rule 2: keep ref's (per-tri data overrides).
    mergedElem.materialIndex    = (!producePerTri) ? perPairMat[ei] : refElem.materialIndex;
    mergedElem.lod              = refElem.lod;
    mergedElem.boneWeights      = refElem.boneWeights;
    mergedElem.uniquePlantIndex = refElem.uniquePlantIndex;
    mergedElem.mergeTargetIndex = 0u;

    refElem                        = mergedElem;
    elementWasMerged[refElemIndex] = 0u;
  }
}

// Step 5: emit one merged geometry from a matched cluster, append it to the forest,
// and rewrite the reference elements to point at it. Mark consumed sources as merged
// and accumulate removal counts. Does NOT modify `geoms`; the caller erases entries.
void emitMergedCluster(MergeCoOccurrenceContext& ctx, const std::vector<GeometryInGroup>& geoms, const ClusterMatch& cluster)
{
  forestgen::Forest&                f              = ctx.forest;
  const std::vector<size_t>&        matchedIndices = cluster.matchedIndices;
  const std::vector<uint32_t>&      refElemIndices = geoms.front().elementIndices;
  const forestgen::PlantElementType elementType    = f.elements[refElemIndices.front()].type;
  const bool                        producePerTri = cluster.finalState.curHasPerTri || !cluster.finalState.perPairValid;

  // Per-geometry uniform material precompute (Rule 2 fallback for non-per-tri members).
  std::vector<uint32_t> uniformMatPerGeom;
  if(producePerTri)
  {
    uniformMatPerGeom.resize(matchedIndices.size(), ~0u);
    for(size_t mi = 0; mi < matchedIndices.size(); ++mi)
    {
      const uint32_t                         gi      = geoms[matchedIndices[mi]].geometryIndex;
      const forestgen::PlantElementGeometry& srcGeom = f.geometries[gi];
      if(srcGeom.perTriangleMaterialId.empty())
      {
        const std::vector<uint32_t>& elemList = geoms[matchedIndices[mi]].elementIndices;
        uniformMatPerGeom[mi]                 = f.elements[elemList[0]].materialIndex;
      }
    }
  }

  // Mark consumed sources as merged. Sources are originals (gi < initialGeometryCount);
  // the merged geometries appended this run are never marked, so compaction keeps them.
  for(size_t mi = 0; mi < matchedIndices.size(); ++mi)
  {
    const uint32_t gi = geoms[matchedIndices[mi]].geometryIndex;
    if(gi < ctx.initialGeometryCount)
      ctx.geometryWasMerged[gi] = 1u;
    const std::vector<uint32_t>& elemList = geoms[matchedIndices[mi]].elementIndices;
    for(uint32_t ei : elemList)
      ctx.elementWasMerged[ei] = 1u;
  }
  ctx.numElementsRemoved += static_cast<uint32_t>((matchedIndices.size() - 1u) * refElemIndices.size());
  ctx.numGeometriesRemoved += static_cast<uint32_t>(matchedIndices.size() - 1u);

  // Per-cluster-member relative transform from the reference's first occurrence to
  // each member's first occurrence (the cluster guarantees this is constant across
  // all occurrences, so picking the first one is exact within the matAlmostEqual tol).
  std::vector<glm::mat4>         relTransforms(matchedIndices.size(), glm::mat4(1.0f));
  const uint32_t                 firstRefElemIndex = refElemIndices[0];
  const forestgen::PlantElement& firstRefElem      = f.elements[firstRefElemIndex];
  for(size_t mi = 0; mi < matchedIndices.size(); ++mi)
  {
    const std::vector<uint32_t>& elemList = geoms[matchedIndices[mi]].elementIndices;
    if(elemList.empty())
      continue;
    const uint32_t                 firstCandElemIndex = elemList[0];
    const forestgen::PlantElement& firstCandElem      = f.elements[firstCandElemIndex];
    relTransforms[mi]                                 = glm::inverse(firstRefElem.transform) * firstCandElem.transform;
  }

  forestgen::PlantElementGeometry mergedGeometry =
      buildMergedGeometry(f, geoms, matchedIndices, relTransforms, producePerTri, uniformMatPerGeom);
  const uint32_t mergedGeometryIndex = static_cast<uint32_t>(f.geometries.size());
  f.geometries.push_back(std::move(mergedGeometry));

  replaceReferenceElementsWithMerged(f, refElemIndices, mergedGeometryIndex, elementType, producePerTri,
                                     cluster.finalState.perPairMat, ctx.elementWasMerged);
}

// Drive findMatchingCluster + emitMergedCluster over one group's geoms list until empty.
// Each iteration either emits a cluster and erases its members, or drops the reference
// alone when no candidates matched it.
void mergeOneGroup(MergeCoOccurrenceContext& ctx, std::vector<GeometryInGroup>& geoms)
{
  while(!geoms.empty())
  {
    const ClusterMatch cluster = findMatchingCluster(ctx.forest, geoms);
    if(cluster.matchedIndices.size() > 1)
    {
      emitMergedCluster(ctx, geoms, cluster);
      // matchedIndices is built in increasing order; erase in reverse to keep earlier
      // indices valid. Members include 0 (the reference) so the front is always erased.
      for(size_t ri = cluster.matchedIndices.size(); ri-- > 0;)
        geoms.erase(geoms.begin() + cluster.matchedIndices[ri]);
    }
    else
    {
      // Reference matched only itself; drop it and try the next reference.
      geoms.erase(geoms.begin());
    }
  }
}

// Step 6: print before/after stats. percent is 0 when the initial count is 0.
void logMergeStats(const MergeCoOccurrenceContext& ctx)
{
  {
    const float percent =
        (ctx.initialGeometryCount > 0) ? (100.0f * float(ctx.numGeometriesRemoved) / float(ctx.initialGeometryCount)) : 0.0f;
    LOGI("Geometries merged: removed %u of %u (%.1f%%), remaining %u\n", ctx.numGeometriesRemoved,
         ctx.initialGeometryCount, percent, static_cast<uint32_t>(ctx.forest.geometries.size()));
  }
  {
    const float percent =
        (ctx.initialElementCount > 0) ? (100.0f * float(ctx.numElementsRemoved) / float(ctx.initialElementCount)) : 0.0f;
    LOGI("Elements merged: removed %u of %u (%.1f%%), remaining %u\n", ctx.numElementsRemoved, ctx.initialElementCount,
         percent, static_cast<uint32_t>(ctx.forest.elements.size()));
  }
}

// Step 7: drop originals that were fully merged from f.geometries and patch every
// element's geometryIndex[lod] to the compacted indices. Only originals (gi <
// initialGeometryCount) can be removed; newly emitted merged geometries always survive.
void compactGeometries(MergeCoOccurrenceContext& ctx)
{
  forestgen::Forest&                           f            = ctx.forest;
  const size_t                                 oldGeomCount = f.geometries.size();
  std::vector<uint32_t>                        geomRemap(oldGeomCount, ~0u);
  std::vector<forestgen::PlantElementGeometry> newGeometries;
  newGeometries.reserve(oldGeomCount);

  for(uint32_t gi = 0; gi < oldGeomCount; ++gi)
  {
    const bool remove = (gi < ctx.initialGeometryCount) && (ctx.geometryWasMerged[gi] != 0u);
    if(remove)
      continue;
    geomRemap[gi] = static_cast<uint32_t>(newGeometries.size());
    newGeometries.push_back(std::move(f.geometries[gi]));
  }
  f.geometries.swap(newGeometries);

  for(forestgen::PlantElement& e : f.elements)
  {
    for(size_t li = 0; li < PLANT_GEOMETRY_LODS; ++li)
    {
      const uint32_t gi = e.geometryIndex[li];
      if(gi != ~0u)
        e.geometryIndex[li] = geomRemap[gi];
    }
  }
}

// Step 8: drop originals that were merged into composites from f.elements.
// Returns the old->new element index remap (~0u for dropped originals). Merges
// append no element: the reference elements were rewritten in place and are kept.
std::vector<uint32_t> compactElements(MergeCoOccurrenceContext& ctx)
{
  forestgen::Forest&                   f            = ctx.forest;
  const size_t                         oldElemCount = f.elements.size();
  std::vector<uint32_t>                elemRemap(oldElemCount, ~0u);
  std::vector<forestgen::PlantElement> newElements;
  newElements.reserve(oldElemCount);

  for(uint32_t ei = 0; ei < oldElemCount; ++ei)
  {
    const bool isOriginal = (ei < ctx.initialElementCount);
    const bool keep       = (!isOriginal) || (ctx.elementWasMerged[ei] == 0u);
    if(!keep)
      continue;
    elemRemap[ei] = static_cast<uint32_t>(newElements.size());
    newElements.push_back(f.elements[ei]);
  }
  f.elements.swap(newElements);
  return elemRemap;
}

// Step 9: rebuild each plant's per-LOD elementIndices using the elemRemap from
// compactElements. Removed-original entries (~0u) and merged-out entries are dropped.
void rebuildPlantLodElementLists(MergeCoOccurrenceContext& ctx, const std::vector<uint32_t>& elemRemap)
{
  forestgen::Forest& f = ctx.forest;
  for(size_t ti = 0; ti < f.uniquePlants.size(); ++ti)
  {
    forestgen::Plant& plant = f.uniquePlants[ti];
    for(size_t lod = 0; lod < PLANT_LODS; ++lod)
    {
      forestgen::PlantLod&  tl = plant.lods[lod];
      std::vector<uint32_t> newList;
      newList.reserve(tl.elementIndices.size());
      for(uint32_t ei : tl.elementIndices)
      {
        // ~0u marks an element compactElements dropped.
        const uint32_t newEi = elemRemap[ei];
        if(newEi != ~0u)
          newList.push_back(newEi);
      }
      tl.elementIndices.swap(newList);
    }
  }
}

}  // namespace

static void mergeGeometryCoOccurrences(forestgen::Forest& f)
{
  std::vector<std::vector<CoOccurrenceTuple>> tuplesByGeometry = buildCoOccurrenceIndex(f);
  CoOccurrenceGroupMap                        groups           = groupGeometriesBySignature(tuplesByGeometry);
  const size_t                                grouped          = countMergeableGroups(groups);

  if(grouped == 0)
  {
    LOGI("No geometry co-occurrence groups found.\n");
    return;
  }
  LOGI("Geometry co-occurrence: %zu groups with identical <plant,bone> sets\n", grouped);

  MergeCoOccurrenceContext ctx{f};
  ctx.initialGeometryCount = static_cast<uint32_t>(f.geometries.size());
  ctx.initialElementCount  = static_cast<uint32_t>(f.elements.size());
  ctx.geometryWasMerged.assign(ctx.initialGeometryCount, 0u);
  ctx.elementWasMerged.assign(ctx.initialElementCount, 0u);

  for(std::pair<const std::vector<PlantBonePair>, std::vector<GeometryInGroup>>& kv : groups)
  {
    std::vector<GeometryInGroup>& geoms = kv.second;
    if(geoms.size() < 2)
      continue;
    mergeOneGroup(ctx, geoms);
  }

  compactGeometries(ctx);
  const std::vector<uint32_t> elemRemap = compactElements(ctx);
  rebuildPlantLodElementLists(ctx, elemRemap);
  // Log after compaction so "remaining" is the true post-merge count.
  logMergeStats(ctx);
}

// Compute the material-average UV density used to approximate OMM texture
// gradients. Material indices are global within Forest, so shared materials
// naturally aggregate samples from every loaded plant and element that uses
// them; repeated element references contribute once per reference.
static void computeMaterialAssetStats(forestgen::Forest& forest)
{
  struct Accum
  {
    double uvDensityArea        = 0.0;
    double weightedLogUvDensity = 0.0;
  };

  std::vector<Accum> accum(forest.materials.size());

  for(const forestgen::Plant& plant : forest.uniquePlants)
  {
    for(uint32_t elementIndex : plant.lods[0].elementIndices)
    {
      if(elementIndex >= forest.elements.size())
        continue;

      const forestgen::PlantElement& element       = forest.elements[elementIndex];
      const uint32_t                 geometryIndex = element.geometryIndex[0];
      if(geometryIndex >= forest.geometries.size())
        continue;

      const forestgen::PlantElementGeometry& geometry = forest.geometries[geometryIndex];
      if(geometry.vertices.empty() || geometry.triangles.empty())
        continue;

      // Plant::transform is the loaders' Z-up-to-Y-up conversion. The element
      // transform is still in asset space, so this composition puts positions
      // in the same Y-up orientation used at runtime.
      const glm::mat4 world = plant.transform * element.transform;

      for(size_t triangleIndex = 0; triangleIndex < geometry.triangles.size(); ++triangleIndex)
      {
        uint32_t materialIndex = element.materialIndex;
        if(triangleIndex < geometry.perTriangleMaterialId.size())
          materialIndex = geometry.perTriangleMaterialId[triangleIndex];
        if(materialIndex >= accum.size())
          continue;

        const glm::uvec3& tri = geometry.triangles[triangleIndex];
        if(tri.x >= geometry.vertices.size() || tri.y >= geometry.vertices.size() || tri.z >= geometry.vertices.size())
          continue;

        const scene::Vertex& v0 = geometry.vertices[tri.x];
        const scene::Vertex& v1 = geometry.vertices[tri.y];
        const scene::Vertex& v2 = geometry.vertices[tri.z];

        const glm::vec3 p0                 = glm::vec3(world * glm::vec4(v0.position, 1.f));
        const glm::vec3 p1                 = glm::vec3(world * glm::vec4(v1.position, 1.f));
        const glm::vec3 p2                 = glm::vec3(world * glm::vec4(v2.position, 1.f));
        const glm::vec3 crossEdges         = glm::cross(p1 - p0, p2 - p0);
        const float     crossLengthSquared = glm::dot(crossEdges, crossEdges);
        if(!std::isfinite(crossLengthSquared) || crossLengthSquared <= 1e-20f)
          continue;

        const double worldAreaParallelogram = double(std::sqrt(crossLengthSquared));
        const double area                   = 0.5 * worldAreaParallelogram;
        if(!(area > 0.0) || !std::isfinite(area))
          continue;

        const glm::vec2 duv1                = v1.texCoord - v0.texCoord;
        const glm::vec2 duv2                = v2.texCoord - v0.texCoord;
        const double    uvAreaParallelogram = double(std::abs(duv1.x * duv2.y - duv1.y * duv2.x));
        if(uvAreaParallelogram > 1e-20 && std::isfinite(uvAreaParallelogram))
        {
          const double uvDensity = std::sqrt(uvAreaParallelogram / worldAreaParallelogram);
          if(uvDensity > 0.0 && std::isfinite(uvDensity))
          {
            accum[materialIndex].uvDensityArea += area;
            accum[materialIndex].weightedLogUvDensity += area * std::log(uvDensity);
          }
        }
      }
    }
  }

  uint32_t materialUvDensitySamples = 0u;
  for(size_t materialIndex = 0; materialIndex < forest.materials.size(); ++materialIndex)
  {
    forestgen::Material& material = forest.materials[materialIndex];
    const Accum&         sample   = accum[materialIndex];

    float averageUvDensity = 0.f;
    if(sample.uvDensityArea > 0.0)
    {
      const double density = std::exp(sample.weightedLogUvDensity / sample.uvDensityArea);
      if(density > 0.0 && std::isfinite(density))
        averageUvDensity = static_cast<float>(density);
    }
    material.averageTextureUvDensity = averageUvDensity;
    if(averageUvDensity > 0.f)
      ++materialUvDensitySamples;
  }

  LOGI("Computed source material stats: %u / %zu materials have average texture UV density.\n",
       materialUvDensitySamples, forest.materials.size());
}

bool loadPlants(forestgen::Forest& forest)
{
  const forestgen::ForestCreateInfo& info = forest.createInfo;
  std::vector<std::string>           xmlPlants;
  bool                               allRead = true;

  for(size_t n = 0; n < info.plantFilenames.size(); ++n)
  {
    const std::string& filename = info.plantFilenames[n];
    if(filename.empty())
      continue;
    const std::string extension = scene::toLowerCopy(std::filesystem::path(filename).extension().string());
    if(extension == ".xml")
    {
      xmlPlants.push_back(filename);
    }
    else
    {
      // Skipped the same way on every run, so the forest stays cacheable.
      LOGE("Unsupported plant file format: %s\n", filename.c_str());
    }
  }

  if(!xmlPlants.empty())
  {
    nvutils::ScopedTimer timer("Loading XML plants");
    allRead = loadSpeedTreeXmlPlants(xmlPlants, forest);
  }

  // Measure UV density on the imported source geometry, before merging and
  // before the LOD baker derives any geometry.
  computeMaterialAssetStats(forest);

  // Merge geometries that always appear together per bone across trees to reduce the number of geometries.
  mergeGeometryCoOccurrences(forest);

  for(size_t i = 0; i < forest.geometries.size(); ++i)
    forest.geometries[i].numNonOMMVertices = uint32_t(forest.geometries[i].vertices.size());
  return allRead;
}
