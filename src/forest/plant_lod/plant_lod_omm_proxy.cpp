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

// plant_lod/plant_lod_omm_proxy.cpp --- plant-geometry OMM baking and
// geometry clean-up.  In-repo baker TU.
//
// Responsibilities:
//   - ommlod -> PlantElementGeometry glue (toMeshDesc / ommResultToGeometry):
//     the single conversion site between the repo-local baker types
//     (PlantElementGeometry, scene::Vertex) and the ommlod C API.  The bake
//     options are the library's own ommlod_OmmOptions, filled by the callers.
//     Shared with plant_lod_bake.cpp via plant_lod_internal.hpp.
//   - Geometry clean-up (processMergedGeometry, sortVerticesByOmmUse).
//     sortVerticesByOmmUse stages vertices so the [0, numNonOMMVertices)
//     range holds shading-relevant verts and the rest are OMM-proxy-only
//     (matters for the SOA upload in convertGeometryAOStoSOA).
//   - createGroupOmmGeometry: assemble the merged coarsest-LOD OMM proxy
//     geometry of an entire baked group of plants (public API; called via
//     the GroupOmmBake Input/Output adapter from forest_generator.cpp).
//   - createFullPlantAabbOmmGeometry: bake a 3-face axis-aligned OMM proxy
//     for a single plant using the plant AABB (internal, called by
//     createInstancesLods in plant_lod_bake.cpp to produce the coarsest
//     LOD geometry of a unique plant).
//
// ommlod consumer rules:
//   - All ommlod_* return values must be checked --- a null Simplifier or a
//     zero-triangle OmmResult means the input was degenerate and the call
//     site must fall back, not push degenerate output downstream.

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <vector>

#include <glm/gtc/matrix_transform.hpp>

#include <ommlod.h>

#include "../forest_generator.hpp"
#include "../forest_lod_config.h"
#include "nvutils/logger.hpp"
#include "plant_lod_internal.hpp"

namespace plant_lod {

// `using namespace forestgen;` is intentionally absent; every reference to
// app-owned types (Forest, Plant, PlantInstance) is qualified so the baker /
// app boundary stays grep-able.

/* ---- ommlod type conversion helpers ---------------------------------- */

ommlod_MeshDesc toMeshDesc(const PlantElementGeometry& geo)
{
  // scene::Vertex is { vec3 position; uint32 octantNormal; vec2 texCoord; }.
  // Pin the offsets so a future field reorder fails the build instead of
  // silently feeding ommlod garbage attributes.
  static_assert(offsetof(scene::Vertex, position) == 0, "ommlod reads positions from offset 0 of the vertex stride");
  static_assert(offsetof(scene::Vertex, octantNormal) == 12, "scene::Vertex octantNormal must be at offset 12");
  static_assert(offsetof(scene::Vertex, texCoord) == 16, "scene::Vertex texCoord must be at offset 16");

  ommlod_MeshDesc md       = {};
  md.vertexPositions       = &geo.vertices[0].position.x;
  md.vertexCount           = geo.vertices.size();
  md.vertexPositionsStride = sizeof(scene::Vertex);
  // Plumb shading attribs through the flatten phase so hero (non-baked) source
  // triangles in the OMM proxy keep their original normal + texCoord. Without
  // this, ommlod would default these to (UP, (0,0)) -> uniform-color, badly-
  // shaded LOD1 surfaces.
  md.vertexNormals         = &geo.vertices[0].octantNormal;
  md.vertexNormalsStride   = sizeof(scene::Vertex);
  md.vertexTexCoords       = &geo.vertices[0].texCoord.x;
  md.vertexTexCoordsStride = sizeof(scene::Vertex);
  md.indices               = (const uint32_t*)geo.triangles.data();
  md.triangleCount         = geo.triangles.size();
  md.materialIds           = geo.perTriangleMaterialId.empty() ? nullptr : geo.perTriangleMaterialId.data();
  return md;
}

PlantElementGeometry ommResultToGeometry(const ommlod_OmmResult&            result,
                                         std::vector<PlantOpacityMicroMap>& outMicromaps,
                                         std::vector<uint32_t>&             outPerGeometryGroupOffset,
                                         std::vector<uint32_t>&             outPerTriangleOmmGroup,
                                         std::vector<uint32_t>&             outPerTriangleMaterial)
{
  PlantElementGeometry geo;

  geo.vertices.resize(result.vertexCount);
  const bool hasTexCoords = (result.vertexTexCoords != nullptr);
  for(size_t i = 0; i < result.vertexCount; i++)
  {
    scene::Vertex& v = geo.vertices[i];
    v.position.x     = result.vertexPositions[i * 3 + 0];
    v.position.y     = result.vertexPositions[i * 3 + 1];
    v.position.z     = result.vertexPositions[i * 3 + 2];
    v.octantNormal   = result.vertexNormals[i];
    // Hero verts (i < nonOmmVertexCount) get the source texCoord plumbed
    // through the flatten phase; OMM-wrap verts get (0,0) (unused at hit
    // time).
    if(hasTexCoords)
      v.texCoord = glm::vec2(result.vertexTexCoords[i * 2 + 0], result.vertexTexCoords[i * 2 + 1]);
    else
      v.texCoord = glm::vec2(0, 0);
  }

  geo.triangles.resize(result.triangleCount);
  for(size_t i = 0; i < result.triangleCount; i++)
    geo.triangles[i] = glm::uvec3(result.indices[i * 3 + 0], result.indices[i * 3 + 1], result.indices[i * 3 + 2]);

  geo.ommIndices.assign(result.ommIndices, result.ommIndices + result.triangleCount);
  geo.perTriangleMaterialId.assign(result.perTriangleMaterial, result.perTriangleMaterial + result.triangleCount);
  geo.numNonOMMVertices = (uint32_t)result.nonOmmVertexCount;
  geo.lodOmmError       = result.ommError;

  computeVertexAabb(geo.vertices, geo.aabbMin, geo.aabbMax);

  const size_t baseOmmIdx = outMicromaps.size();
  outMicromaps.resize(baseOmmIdx + result.ommCount);
  for(size_t i = 0; i < result.ommCount; i++)
  {
    const ommlod_OmmDesc& desc   = result.ommDescs[i];
    auto&                 omm    = outMicromaps[baseOmmIdx + i];
    omm.subdivisionLevel         = desc.subdivisionLevel;
    omm.micromapSubdivisionLevel = desc.micromapSubdivisionLevel;
    omm.groupIndex               = desc.groupIndex;
    omm.baseMaterialIndex        = desc.baseMaterialIndex;
    omm.geometryTriangleIndex    = desc.geometryTriangleIndex;
    omm.minDistance              = desc.minDistance;
    omm.maxDistance              = desc.maxDistance;
  }

  outPerTriangleOmmGroup.assign(result.perSourceTriangleGroup, result.perSourceTriangleGroup + result.sourceTriangleCount);
  outPerTriangleMaterial.assign(result.perSourceTriangleMaterial, result.perSourceTriangleMaterial + result.sourceTriangleCount);
  outPerGeometryGroupOffset.assign(result.perSourceGeometryOffset, result.perSourceGeometryOffset + result.sourceEntryCount);

  return geo;
}

PlantElementGeometry bakeOmmProxies(const std::vector<PlantElementGeometry>& geometries,
                                    const std::vector<uint32_t>&             sourceGeometryIndices,
                                    const std::vector<glm::mat4>&            sourceTransforms,
                                    const std::vector<uint32_t>&             sourceMaterialIndices,
                                    const ommlod_OmmOptions&                 options,
                                    std::vector<PlantOpacityMicroMap>&       outMicromaps,
                                    PlantOpacityMicroMapGeometry&            micromapGeometry,
                                    OmmBakeProfileSinks                      profile)
{
  PlantElementGeometry ommGeometry;

  std::map<uint32_t, size_t>   compactIndex;
  std::vector<ommlod_MeshDesc> meshDescs;
  meshDescs.reserve(sourceGeometryIndices.size());
  for(uint32_t gi : sourceGeometryIndices)
  {
    if(compactIndex.find(gi) == compactIndex.end())
    {
      compactIndex[gi] = meshDescs.size();
      meshDescs.push_back(geometries[gi].vertices.empty() ? ommlod_MeshDesc{} : toMeshDesc(geometries[gi]));
    }
  }

  std::vector<ommlod_OmmSourceEntry> sources(sourceGeometryIndices.size());
  for(size_t si = 0; si < sourceGeometryIndices.size(); si++)
  {
    sources[si].meshIndex     = compactIndex[sourceGeometryIndices[si]];
    sources[si].transform     = sourceTransforms.empty() ? nullptr : &sourceTransforms[si][0][0];
    sources[si].materialIndex = sourceMaterialIndices[si];
  }

  ommlod_OmmResult ommResult = {};
  // Non-zero return means degenerate input, out-of-memory, or a source material
  // index span the library cannot encode (16 or more); the empty geometry lets
  // the caller fall through to its triangle path.
  int32_t ommStatus;
  {
    PLANT_LOD_PROF_SCOPE_SINK(profile.createOmmProxies);
    ommStatus = ommlod_createOmmProxies(&ommResult, meshDescs.data(), meshDescs.size(), sources.data(), sources.size(), &options);
  }
  if(ommStatus == 0)
  {
    PLANT_LOD_PROF_SCOPE_SINK(profile.ommResultToGeometry);
    ommGeometry = ommResultToGeometry(ommResult, outMicromaps, micromapGeometry.perGeometryGroupOffset,
                                      micromapGeometry.groups, micromapGeometry.perSourceTriangleMaterialIndex);
  }
  else
  {
    LOGW("ommlod_createOmmProxies failed (%d) for %zu source geometries; keeping triangle geometry\n", ommStatus,
         sources.size());
  }
  ommlod_destroyOmmResult(&ommResult);

  return ommGeometry;
}

void registerMicromaps(forestgen::Forest&                 forest,
                       std::vector<PlantOpacityMicroMap>& micromaps,
                       PlantElementGeometry&              geometry,
                       PlantOpacityMicroMapGeometry&      micromapGeometry,
                       PlantOpacityMicroMap::MapType      mapType)
{
  const uint32_t baseMicromapIdx         = (uint32_t)forest.micromap.size();
  const uint32_t baseMicromapMaterialIdx = (uint32_t)forest.micromapMaterials.size();

  for(PlantOpacityMicroMap& micromap : micromaps)
    micromap.mapType = mapType;
  forest.micromap.insert(forest.micromap.end(), micromaps.begin(), micromaps.end());

  // One micromap material per micromap
  micromapGeometry.micromaps.reserve(micromapGeometry.micromaps.size() + micromaps.size());
  for(uint32_t midx = 0; midx < micromaps.size(); ++midx)
  {
    const uint32_t micromapIdx = baseMicromapIdx + midx;
    micromapGeometry.micromaps.push_back(micromapIdx);

    forestgen::PlantOpacityMicroMapMaterial micromapMaterial = {};
    micromapMaterial.baseMaterialIndex                       = forest.micromap[micromapIdx].baseMaterialIndex;
    micromapMaterial.microMapIndex                           = micromapIdx;
    forest.micromapMaterials.push_back(micromapMaterial);
  }

  // Patch per-triangle OMM index and material sentinel to forest-global indices
  for(uint32_t tidx = 0; tidx < geometry.triangles.size(); ++tidx)
  {
    if(isMicromapMaterial(geometry.perTriangleMaterialId[tidx]))
    {
      geometry.perTriangleMaterialId[tidx] -= baseMicromapMaterialIdx;
      geometry.ommIndices[tidx] += baseMicromapIdx;
    }
    else
    {
      assert(!hasOmm(geometry.ommIndices[tidx]));
    }
  }
}

void processMergedGeometry(PlantElementGeometry& mergedGeometry)
{
  if(mergedGeometry.ommIndices.empty())
  {
    // Pure triangle mesh: the OMM/non-OMM partition below would move every
    // triangle to the same side and cost two full copies of the mesh.
    if(!mergedGeometry.perTriangleMaterialId.empty())
      mergedGeometry.perTriangleMaterialId.resize(mergedGeometry.triangles.size());
  }
  else
  {
    PlantElementGeometry ommGeometry, nonOmmGeometry;

    {
      assert(mergedGeometry.triangles.size() == mergedGeometry.ommIndices.size());
      assert(mergedGeometry.perTriangleMaterialId.empty()
             || mergedGeometry.perTriangleMaterialId.size() == mergedGeometry.triangles.size());

      for(size_t i = 0; i < mergedGeometry.triangles.size(); ++i)
      {
        PlantElementGeometry* g = (mergedGeometry.ommIndices[i] == OMMLOD_OMM_INDEX_FULLY_OPAQUE) ? &nonOmmGeometry : &ommGeometry;
        g->triangles.push_back(mergedGeometry.triangles[i]);
        g->ommIndices.push_back(mergedGeometry.ommIndices[i]);

        if(!mergedGeometry.perTriangleMaterialId.empty())
          g->perTriangleMaterialId.push_back(mergedGeometry.perTriangleMaterialId[i]);
      }
    }

    mergedGeometry.triangles             = std::move(nonOmmGeometry.triangles);
    mergedGeometry.ommIndices            = std::move(nonOmmGeometry.ommIndices);
    mergedGeometry.perTriangleMaterialId = std::move(nonOmmGeometry.perTriangleMaterialId);

    std::copy(ommGeometry.triangles.begin(), ommGeometry.triangles.end(), std::back_inserter(mergedGeometry.triangles));
    std::copy(ommGeometry.ommIndices.begin(), ommGeometry.ommIndices.end(), std::back_inserter(mergedGeometry.ommIndices));
    std::copy(ommGeometry.perTriangleMaterialId.begin(), ommGeometry.perTriangleMaterialId.end(),
              std::back_inserter(mergedGeometry.perTriangleMaterialId));
  }

  {
    std::vector<int32_t> c(mergedGeometry.vertices.size(), 0);
    for(const auto& t : mergedGeometry.triangles)
    {
      c[t.x]++;
      c[t.y]++;
      c[t.z]++;
    }
    std::vector<int32_t> remap(mergedGeometry.vertices.size(), -1);
    size_t               j = 0;
    for(size_t i = 0; i < mergedGeometry.vertices.size(); ++i)
    {
      if(c[i] > 0)
      {
        remap[i]                     = int32_t(j);
        mergedGeometry.vertices[j++] = mergedGeometry.vertices[i];
      }
    }
    mergedGeometry.vertices.resize(j);
    for(auto& t : mergedGeometry.triangles)
    {
      t.x = remap[t.x];
      t.y = remap[t.y];
      t.z = remap[t.z];
      assert(t.x < mergedGeometry.vertices.size());
      assert(t.y < mergedGeometry.vertices.size());
      assert(t.z < mergedGeometry.vertices.size());
    }
  }

  computeVertexAabb(mergedGeometry.vertices, mergedGeometry.aabbMin, mergedGeometry.aabbMax);

  sortVerticesByOmmUse(mergedGeometry);
}

void sortVerticesByOmmUse(PlantElementGeometry& geometry)
{
  if(geometry.ommIndices.empty())
  {
    geometry.numNonOMMVertices = (uint32_t)geometry.vertices.size();
    return;
  }

  std::vector<std::pair<bool, uint32_t>> vs(geometry.vertices.size());
  for(uint32_t i = 0; i < geometry.vertices.size(); ++i)
  {
    vs[i] = {false, i};
  }
  for(uint32_t i = 0; i < geometry.triangles.size(); ++i)
  {
    if((int32_t)geometry.ommIndices[i] >= 0)
    {
      vs[geometry.triangles[i].x].first = true;
      vs[geometry.triangles[i].y].first = true;
      vs[geometry.triangles[i].z].first = true;
    }
  }
  std::sort(vs.begin(), vs.end(), [](const auto& a, const auto& b) -> bool { return a.first < b.first; });
  std::vector<uint32_t>      remap(geometry.vertices.size());
  std::vector<scene::Vertex> reorderedVertices(vs.size());
  geometry.numNonOMMVertices = 0;
  for(uint32_t i = 0; i < vs.size(); ++i)
  {
    remap[vs[i].second]  = i;
    reorderedVertices[i] = geometry.vertices[vs[i].second];
    if(!vs[i].first)
      geometry.numNonOMMVertices = i + 1;
  }
  for(uint32_t i = 0; i < geometry.triangles.size(); ++i)
  {
    geometry.triangles[i].x = remap[geometry.triangles[i].x];
    geometry.triangles[i].y = remap[geometry.triangles[i].y];
    geometry.triangles[i].z = remap[geometry.triangles[i].z];
  }
  geometry.vertices = reorderedVertices;
}

// Pure adapter: reads Forest state via non-owning views in `in`, returns the
// produced geometry/element in `out` (or out.produced=false if the group had
// no usable geometry --- happens for groups of small/empty plants).  The caller
// (see forest_generator.cpp) appends out.newGeometry / out.newElement to Forest.
//
// Algorithm: collect every plant's coarsest LOD geometry (PLANT_LODS - 1, the
// 3-OMM AABB proxies) into a single mesh in group space, shift and scale it
// (see below) with positionBitReductionBakedGroups mantissa truncation, then
// stage the vertices with sortVerticesByOmmUse.
GroupOmmBakeOutput createGroupOmmGeometry(const GroupOmmBakeInput& in)
{
  GroupOmmBakeOutput out;

  PlantElementGeometry lodGeometry = {};
  lodGeometry.geometryLod          = 0;
  lodGeometry.lod                  = PLANT_LODS;

  // Cached scene size for the (rare) kUngroupedPlantGroup branch in
  // reconstructPlantTransform.  When grouping is disabled the merged-group
  // bake is not reached anyway, but the helper accepts it.
  const glm::vec2 sceneSize = in.terrain ? in.terrain->size : glm::vec2{0.f, 0.f};

  for(auto plantIndex : in.groupPlantIndices)
  {
    const forestgen::PlantInstance& plant       = in.plants[plantIndex];
    const forestgen::Plant&         uniquePlant = in.uniquePlants[plant.uniquePlantIndex];
    const PlantLod&                 lod         = uniquePlant.lods[PLANT_LODS - 1];

    // Rebuild the per-instance transform from the compact PlantInstance using
    // wangHash(plantIndex) for yaw / uniform scale -- bit-identical to the
    // GPU's getPlantTransform(), so the OMM proxy matches the rendered tree
    // orientation.  See reconstructPlantTransform() in forest_generator.cpp.
    const glm::mat4 instanceTransform =
        forestgen::reconstructPlantTransform(plant, plantIndex, in.groups, sceneSize, uniquePlant, in.terrain);

    for(auto elementIndex : lod.elementIndices)
    {
      const PlantElement&         element  = in.elements[elementIndex];
      const PlantElementGeometry& geometry = in.geometries[element.geometryIndex[0]];

      // Only the 3-triangle full-plant AABB proxy (createFullPlantAabbOmmGeometry)
      // goes into the group proxy.  A plant left out of the LOD solve keeps its
      // LOD 0 elements at the last level; its hero geometry does not belong here.
      if(geometry.lod != PLANT_LODS - 1 || geometry.triangles.size() != 3)
        continue;

      // Merge the geometry into lodGeometry, transforming all vertices by the instance transform
      const glm::mat4 transform = instanceTransform * uniquePlant.transform * element.transform;
      const glm::mat3 normalMat = glm::mat3(glm::transpose(glm::inverse(transform)));

      const size_t baseVertex = lodGeometry.vertices.size();

      for(size_t i = 0; i < geometry.vertices.size(); i++)
      {
        scene::Vertex vertex = geometry.vertices[i];
        vertex.position      = glm::vec3(transform * glm::vec4(vertex.position, 1.f));
        const glm::vec3 n    = scene::decompress_unit_vec(vertex.octantNormal);
        vertex.octantNormal  = scene::compress_unit_vec(glm::normalize(normalMat * n));
        lodGeometry.vertices.push_back(vertex);
      }

      if(!geometry.ommIndices.empty())
      {
        lodGeometry.ommIndices.resize(lodGeometry.triangles.size(), OMMLOD_OMM_INDEX_FULLY_OPAQUE);
        lodGeometry.ommIndices.insert(lodGeometry.ommIndices.end(), geometry.ommIndices.begin(), geometry.ommIndices.end());
      }
      else
      {
        if(!lodGeometry.ommIndices.empty())
        {
          lodGeometry.ommIndices.resize(lodGeometry.triangles.size() + geometry.triangles.size(), OMMLOD_OMM_INDEX_FULLY_OPAQUE);
        }
      }

      assert(geometry.triangles.size() == 3);

      for(size_t i = 0; i < geometry.triangles.size(); i++)
      {
        glm::uvec3 triangle = geometry.triangles[i];
        triangle.x += uint32_t(baseVertex);
        triangle.y += uint32_t(baseVertex);
        triangle.z += uint32_t(baseVertex);
        lodGeometry.triangles.push_back(triangle);

        uint32_t perTriangleMaterialId =
            geometry.perTriangleMaterialId.empty() ? element.materialIndex : geometry.perTriangleMaterialId[i];
        lodGeometry.perTriangleMaterialId.push_back(perTriangleMaterialId);
      }
    }
  }

  if(lodGeometry.vertices.empty() || lodGeometry.triangles.empty())
    return out;

  glm::vec3 aabbMin, aabbMax;
  computeVertexAabb(lodGeometry.vertices, aabbMin, aabbMax);

  // Shift the AABB minimum to 1 and divide by the largest extent;
  // groupElement.transform undoes both.
  glm::vec3 offset = 1.f - aabbMin;
  glm::vec3 scale3 = (aabbMax - aabbMin);
  float     scale  = glm::max(glm::max(scale3.x, scale3.y), scale3.z);

  const uint32_t positionBitReductionBakedGroups = in.positionBitReductionBakedGroups;
  for(auto& v : lodGeometry.vertices)
  {
    v.position += offset;
    v.position /= scale;

    truncatePositionMantissa(v.position, positionBitReductionBakedGroups);
  }

  lodGeometry.aabbMax = (aabbMax + offset) / scale;
  lodGeometry.aabbMin = (aabbMin + offset) / scale;

  sortVerticesByOmmUse(lodGeometry);

  PlantElement groupElement;
  groupElement.type             = eComposite;
  groupElement.transform        = glm::scale(glm::translate(glm::mat4(1.f), -offset), glm::vec3(scale));
  groupElement.parentIndex      = ~0u;
  groupElement.branchLevel      = 0;
  groupElement.materialIndex    = ~0u;
  groupElement.lod              = PLANT_LODS - 1;
  groupElement.uniquePlantIndex = 0u;
  groupElement.mergeTargetIndex = 0u;
  groupElement.geometryIndex[0] = ~0u;  // set by the caller when it appends newGeometry
  groupElement.geometryIndex[1] = ~0u;

  out.produced    = true;
  out.newGeometry = std::move(lodGeometry);
  out.newElement  = groupElement;
  return out;
}

uint32_t createFullPlantAabbOmmGeometry(uint32_t index, forestgen::Forest* forest)
{
  forestgen::Plant* plant = &forest->uniquePlants[index];

  // Choose a base material index representative for the plant (min of referenced materials in LOD0 elements)
  uint32_t baseMaterialIndex = std::numeric_limits<uint32_t>::max();
  for(uint32_t ei : plant->lods[0].elementIndices)
  {
    const PlantElement& el = forest->elements[ei];

    const uint32_t geometryIndex = el.geometryIndex[0];
    if(geometryIndex != ~0u)
    {
      const PlantElementGeometry& geometry = forest->geometries[geometryIndex];
      if(!geometry.perTriangleMaterialId.empty())
      {
        for(uint32_t id : geometry.perTriangleMaterialId)
          baseMaterialIndex = std::min(baseMaterialIndex, id);
        continue;
      }
    }

    if(el.materialIndex != ~0u)
      baseMaterialIndex = std::min(baseMaterialIndex, el.materialIndex);
  }
  if(baseMaterialIndex == std::numeric_limits<uint32_t>::max())
    baseMaterialIndex = 0u;

  // Create the micromap geometry referencing all plant source geometries (LOD0) and their transforms.
  // The AABB approximation references ALL elements of the plant at source LOD 0: collect the source
  // geometry indices and transforms, and fill the per-triangle material indices and group mapping.
  forestgen::PlantOpacityMicroMapGeometry micromapGeometry = {};

  for(uint32_t ei : plant->lods[0].elementIndices)
  {
    const PlantElement&         element  = forest->elements[ei];
    const PlantElementGeometry& geometry = forest->geometries[element.geometryIndex[0]];  // use high-detail source
    const uint32_t              triCount = (uint32_t)geometry.triangles.size();

    micromapGeometry.sourceGeometryIndices.push_back(element.geometryIndex[0]);
    micromapGeometry.sourceGeometryTransforms.push_back(element.transform);

    // Record offset into per-triangle arrays for this geometry
    micromapGeometry.perGeometryGroupOffset.push_back((uint32_t)micromapGeometry.groups.size());

    // Fill per-triangle group (single AABB group = 0) and material indices
    micromapGeometry.groups.resize(micromapGeometry.groups.size() + triCount, 0u);

    if(geometry.perTriangleMaterialId.empty())
    {
      // No per-triangle material, use element material index for all triangles
      for(uint32_t t = 0; t < triCount; ++t)
        micromapGeometry.perSourceTriangleMaterialIndex.push_back(element.materialIndex);
    }
    else
    {
      micromapGeometry.perSourceTriangleMaterialIndex.insert(micromapGeometry.perSourceTriangleMaterialIndex.end(),
                                                             geometry.perTriangleMaterialId.begin(),
                                                             geometry.perTriangleMaterialId.end());
    }
  }

  // Geometry index for the soon-to-be-added OMM LOD geometry
  uint32_t geometryIndexForMicromap = (uint32_t)forest->geometries.size();
  micromapGeometry.geometryIndex    = geometryIndexForMicromap;

  // Bake 3 OMMs covering the AABB
  ommlod_OmmOptions options           = ommlod_getDefaultOmmOptions();
  options.targetOmmSubdivisionLevel   = forest->createInfo.lodOmmSubdivisionLevel;
  options.superSampleSubdivisionLevel = lodOmmOpacitySuperSampleSubdivisionLevel;

  // This geometry is also the input of group baking, so minimizing its triangle count is essential.
  options.flags                      = ommlod_OmmFlagTriangle;
  micromapGeometry.ommsPerProjection = 1;

  options.targetOmmScale = forest->createInfo.lodOmmScaleFactor;

  // The library leaves the box to the caller (finite, min <= max); without one
  // the plant keeps no AABB proxy.
  bool aabbValid = true;
  for(int32_t c = 0; c < 3; ++c)
  {
    aabbValid = aabbValid && std::isfinite(plant->aabbMin[c]) && std::isfinite(plant->aabbMax[c])
                && plant->aabbMin[c] <= plant->aabbMax[c];
  }
  if(!aabbValid)
  {
    LOGW("Plant %u has no valid bounding box; no AABB OMM geometry will be created\n", index);
    return ~0u;
  }

  ommlod_OmmResult ommResult = {};
  // Bake 3 axis-aligned OMM proxy triangles spanning the plant AABB; this is the
  // coarsest LOD geometry of one unique plant. A non-zero return (out of memory
  // in the library) falls through to the caller without appending anything to
  // forest->geometries.
  if(ommlod_createOmmFromAABB(&ommResult, &plant->aabbMin.x, &plant->aabbMax.x, baseMaterialIndex, &options) != 0)
  {
    LOGW("ommlod_createOmmFromAABB failed for plant %u; no AABB OMM geometry will be created\n", index);
    ommlod_destroyOmmResult(&ommResult);  // NULL-safe on a failed result
    return ~0u;
  }
  std::vector<uint32_t>             dummyGroupOffset, dummyGroup, dummyMaterial;
  std::vector<PlantOpacityMicroMap> micromaps;
  forestgen::PlantElementGeometry   lodGeometry =
      ommResultToGeometry(ommResult, micromaps, dummyGroupOffset, dummyGroup, dummyMaterial);
  ommlod_destroyOmmResult(&ommResult);

  lodGeometry.lod         = PLANT_LODS - 1;
  lodGeometry.geometryLod = 0;

  // Append the 3 micromaps to the forest (one micromap material each) and
  // rebase the library-local ommIndices / material sentinels so subsequent
  // passes can index forest->micromap / micromapMaterials directly.
  registerMicromaps(*forest, micromaps, lodGeometry, micromapGeometry, PlantOpacityMicroMap::eMicroMapType_FullPlant);

  lodGeometry.skeletonIndex = index;
  lodGeometry.geometryKind  = eGeometryTriangle;

  // Register micromap geometry
  forest->micromapGeometries.push_back(std::move(micromapGeometry));

  // Register geometry at the index recorded in micromapGeometry.geometryIndex above
  assert(geometryIndexForMicromap == uint32_t(forest->geometries.size()));
  forest->geometries.push_back(std::move(lodGeometry));

  return geometryIndexForMicromap;
}

}  // namespace plant_lod
