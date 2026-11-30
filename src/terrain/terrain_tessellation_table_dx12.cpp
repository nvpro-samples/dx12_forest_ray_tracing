/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// Tessellation table baker. Three things happen here:
//
//   1. Build the quad table: for every (xEdges, yEdges) in [1..TESSTABLE_QUAD_SIZE],
//      generate a packed mesh of an axis-aligned quad subdivided into
//      xEdges*yEdges*2 triangles. Vertices are 16:16 UV (TESSTABLE_COORD_MAX
//      maps to 1.0); indices are 8-bit per cluster. We pack the three 8-bit
//      indices of one triangle into a single uint32_t so the GPU can fetch a
//      whole triangle in one load.
//
//   2. Build the triangle table: same idea but seeded from a precomputed
//      tessellation table. Each config also exists mirrored (y and z edges
//      swapped); the (x, z, y) lookup slot uses it, so the shader only rotates the
//      largest edge factor first (bit 15 in terrainTessConfig).
//
//   3. For both tables, run a 3-pass CLAS template build through
//      dx12::ClusterOperations:
//        - GET_SIZES with BUILD_CLUSTER_TEMPLATES_FROM_TRIANGLES
//                                                   -> per-template size
//        - EXPLICIT_DESTINATIONS with the same type and the
//          pre-computed addresses                   -> fill templateData
//        - GET_SIZES with INSTANTIATE_CLUSTER_TEMPLATES
//                                                   -> per-template
//                                                      worst-case
//                                                      instantiation size
//      The instantiation sizes feed the GPU CLAS suballocator at run time.


#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <limits>
#include <vector>

#include "terrain_tessellation_table_dx12.hpp"
#include "terrain_tessellation_table_raw.hpp"
#include "shaders/terrain/terrain_shaderio.h"

// The generated triangle table (terrain_tessellation_table_raw.hpp) is
// consumed through ConfigEntry casts and indexed with the shader-side
// TESSTABLE_TRI_SIZE, so the two sides have to agree.
static_assert(tessellation_table::max_edge_segments == TESSTABLE_TRI_SIZE,
              "terrain_tessellation_table_raw.hpp was generated for a different TESSTABLE_TRI_SIZE");
static_assert(sizeof(TessellationTableDx12::ConfigEntry) == 4 * sizeof(uint16_t),
              "ConfigEntry must be four packed uint16_t to alias tessellation_table::configs");
static_assert(sizeof(tessellation_table::configs) == tessellation_table::max_configs * sizeof(TessellationTableDx12::ConfigEntry),
              "tessellation_table::configs must hold max_configs ConfigEntry records");
static_assert(sizeof(tessellation_table::vertices) == tessellation_table::max_vertices * sizeof(uint32_t),
              "tessellation_table::vertices must hold max_vertices entries");
static_assert(sizeof(tessellation_table::triangles) == tessellation_table::max_triangles * sizeof(uint32_t),
              "tessellation_table::triangles must hold max_triangles entries");


struct TemplateGridDesc
{
  uint32_t xEdges       = 0;
  uint32_t yEdges       = 0;
  uint32_t indexOffset  = 0;
  uint32_t vertexOffset = 0;

  uint32_t getXVerts() const { return xEdges + 1; }
  uint32_t getYVerts() const { return yEdges + 1; }
  uint32_t getNumTriangles() const { return xEdges * yEdges * 2; }
  uint32_t getNumVerts() const { return getXVerts() * getYVerts(); }
};

// Pack quad UV in [0,1] into a 16:16 uint. The resulting layout is identical
// to the barycentric packing used by the triangle table so a single shader
// path can decode either kind of vertex.
static uint32_t packQuadVertex(float x, float y)
{
  auto u = static_cast<uint32_t>(std::min(x * float(TESSTABLE_COORD_MAX), float(0xFFFF)));
  auto v = static_cast<uint32_t>(std::min(y * float(TESSTABLE_COORD_MAX), float(0xFFFF)));
  return (u & 0xFFFFu) | (v << 16);
}

struct TemplateGrids
{
  typedef uint8_t IndexType;

  std::vector<TemplateGridDesc> descs;
  std::vector<uint32_t>         packedVertices;
  std::vector<uint32_t>         packedIndices;

  uint32_t maxVertices    = 0;
  uint32_t maxTriangles   = 0;
  uint32_t totalVertices  = 0;
  uint32_t totalTriangles = 0;
};

// Computes the three vertex indices of one of the two triangles formed in
// the (x, y) cell of `gridDesc`'s subdivided quad. `s` selects which of
// the two triangles (0 = first, 1 = second). The diagonal direction
// alternates based on the parity of (x ^ y) so adjacent quads share an
// edge and the strip avoids long thin triangles along a single diagonal.
//
// Example output for (xEdges = 3, yEdges = 1, x = {0..3}, y = 0)
//      4_____5_____6_____7
//      |    /|\    |    /|
//      | a / | \ d | e / |
//      |  /  |  \  |  /  |
//      | / b | c \ | / f |
//      |/____|____\|/____|
//      0     1     2     3
//
//    (x,y,s)
// a  (0,0,0) diag03 = (0, 5, 4)
// b  (0,0,1) diag03 = (0, 1, 5)
// c  (1,0,0)        = (1, 2, 5)
// d  (1,0,1)        = (2, 6, 5)
// e  (2,0,0) diag03 = (2, 7, 6)
// f  (2,0,1) diag03 = (2, 3, 7)
static std::array<uint32_t, 3> templateGridTriIndices(const TemplateGridDesc& gridDesc, uint32_t x, uint32_t y, uint32_t s)
{
  uint32_t vs     = gridDesc.getXVerts();
  uint32_t vid    = y * vs + x;
  bool     diag03 = ((x & 1) == (y & 1));

  assert(vid + vs + 1 < std::numeric_limits<TemplateGrids::IndexType>::max());

  if(diag03)
  {
    if(s == 0)
      return {vid, vid + 1 + vs, vid + vs};
    else
      return {vid, vid + 1, vid + 1 + vs};
  }
  else
  {
    if(s == 0)
      return {vid, vid + 1, vid + vs};
    else
      return {vid + 1u, vid + 1 + vs, vid + vs};
  }
}

static TemplateGrids generateTemplateGrids()
{
  constexpr uint32_t kMaxClusterEdgeSegments = TESSTABLE_QUAD_SIZE;
  constexpr uint32_t kNumTemplates           = kMaxClusterEdgeSegments * kMaxClusterEdgeSegments;
  constexpr uint32_t kClusterMaxTriangles    = kMaxClusterEdgeSegments * kMaxClusterEdgeSegments * 2;
  constexpr uint32_t kClusterMaxVertices     = (kMaxClusterEdgeSegments + 1) * (kMaxClusterEdgeSegments + 1);

  TemplateGrids result;

  result.descs.resize(kNumTemplates);
  result.packedIndices.reserve(kNumTemplates * kClusterMaxTriangles);
  result.packedVertices.reserve(kNumTemplates * kClusterMaxVertices);

  // One config per (xEdges, yEdges) pair in [1..kMaxClusterEdgeSegments]^2.
  // Index linearization: i = (yEdges-1) * kMaxClusterEdgeSegments + (xEdges-1)
  // i.e. row-major over xEdges. terrainTessTemplateIndex
  // (terrain_tessellation.h) computes the same index from the cluster size.
  for(uint32_t i = 0; i < kNumTemplates; i++)
  {
    assert(i % kMaxClusterEdgeSegments < std::numeric_limits<TemplateGrids::IndexType>::max());
    assert(i / kMaxClusterEdgeSegments < std::numeric_limits<TemplateGrids::IndexType>::max());

    TemplateGridDesc& gridDesc = result.descs[i];
    gridDesc                   = {.xEdges       = i % kMaxClusterEdgeSegments + 1,
                                  .yEdges       = i / kMaxClusterEdgeSegments + 1,
                                  .indexOffset  = static_cast<uint32_t>(result.packedIndices.size() * sizeof(uint32_t)),
                                  .vertexOffset = static_cast<uint32_t>(result.packedVertices.size() * sizeof(uint32_t))};

    float xScale = 1.0f / gridDesc.xEdges;
    float yScale = 1.0f / gridDesc.yEdges;

    uint32_t xVerts = gridDesc.getXVerts();
    uint32_t yVerts = gridDesc.getYVerts();

    for(uint32_t y = 0; y < yVerts; y++)
    {
      for(uint32_t x = 0; x < xVerts; x++)
      {
        // One uint32_t per triangle: a | (b << 8) | (c << 16) (the high byte
        // is unused; this lets the GPU read three 8-bit indices in one load).
        if(x < gridDesc.xEdges && y < gridDesc.yEdges)
        {
          for(uint32_t s = 0; s < 2; s++)
          {
            std::array<uint32_t, 3> triIndices = templateGridTriIndices(gridDesc, x, y, s);
            assert(triIndices[0] < 256 && triIndices[1] < 256 && triIndices[2] < 256);
            result.packedIndices.push_back(triIndices[0] | (triIndices[1] << 8) | (triIndices[2] << 16));
          }
        }

        result.packedVertices.push_back(packQuadVertex(x * xScale, y * yScale));
      }
    }

    result.maxTriangles = std::max(result.maxTriangles, gridDesc.getNumTriangles());
    result.totalTriangles += gridDesc.getNumTriangles();

    result.maxVertices = std::max(result.maxVertices, gridDesc.getNumVerts());
    result.totalVertices += gridDesc.getNumVerts();
  }

  assert(result.maxVertices == kClusterMaxVertices);
  assert(result.maxTriangles == kClusterMaxTriangles);

  return result;
}

// Triangle table lookup: indexed by the three edge subdivision counts
// (1..max_edge_segments). The -(1 + N + N^2) bias collapses the
// 1-based (x,y,z) coordinates onto a 0-based array.
static uint32_t getLookupIndex(uint32_t x, uint32_t y, uint32_t z)
{
  return x + y * TESSTABLE_TRI_LOOKUP_SIZE + z * (TESSTABLE_TRI_LOOKUP_SIZE * TESSTABLE_TRI_LOOKUP_SIZE)
         - (1 + TESSTABLE_TRI_LOOKUP_SIZE + TESSTABLE_TRI_LOOKUP_SIZE * TESSTABLE_TRI_LOOKUP_SIZE);
}

namespace {

// Walks the raw triangle table in its build order: one config per sorted
// edge-count triple z <= y <= x, x up to max_edge_segments. Calls
// fn(x, y, z, configIdx) with the running config index.
template <class Fn>
static void forEachTriConfig(Fn&& fn)
{
  uint32_t configIdx = 0;
  for(uint32_t x = 1; x <= tessellation_table::max_edge_segments; x++)
  {
    for(uint32_t y = 1; y <= x; y++)
    {
      for(uint32_t z = 1; z <= y; z++, configIdx++)
      {
        assert(configIdx < tessellation_table::max_configs);
        fn(x, y, z, configIdx);
      }
    }
  }
  assert(configIdx == tessellation_table::max_configs);
}

// Host-visible, persistently mapped upload buffer for the one-shot inputs of
// the template build (mesh data, bbox limit, argument records, lookup-table
// staging). Written once from the CPU and read by the build or a copy
// through its GPU virtual address.
static dx12::Buffer createHostMappedBuildInput(Resources& res, uint64_t size, const char* name)
{
  dx12::Buffer buffer;
  NVDX12_CHECK(res.allocator->createBuffer(buffer, size, D3D12_RESOURCE_FLAG_NONE, dx12::MemoryUsage::eHostUpload));
  dx12::setDebugName(buffer.buffer.Get(), name);
  return buffer;
}

// Copies `count` instantiation sizes (uint32_t) and template addresses
// (uint64_t) from the build results into the persistent lookup tables the
// runtime indexes.
static void copyTemplateLookupTables(Resources&          res,
                                     const dx12::Buffer& srcSizes,
                                     const dx12::Buffer& srcAddresses,
                                     dx12::Buffer&       dstSizes,
                                     dx12::Buffer&       dstAddresses,
                                     uint32_t            count)
{
  dx12::ScopeCommandList cmd(*res.context);
  dx12::cmdCopyBuffer(cmd, srcSizes, 0, dstSizes, 0, sizeof(uint32_t) * count);
  dx12::cmdCopyBuffer(cmd, srcAddresses, 0, dstAddresses, 0, sizeof(uint64_t) * count);
}

// Bundles the scratch buffers that drive the 3-pass CLAS template build
// pipeline, allocated by allocateClasTemplateBuildScratch(). The argument
// records and addresses are host-mapped upload buffers the driver reads; the
// sizes are device memory the driver writes and the host reads back.
struct ClasTemplateBuildScratchBuffers
{
  // Per-template instantiate arguments (filled after pass 2 with the
  // template address). Read by pass 3 (INSTANTIATE get-sizes).
  dx12::Buffer templateInstInfos;
  // Per-template build arguments. Filled by the caller; read by pass 1
  // and pass 2 (BUILD_CLUSTER_TEMPLATES).
  dx12::Buffer templateInfos;
  // Per-template size output: build sizes after pass 1, instantiation
  // sizes after pass 3.
  dx12::Buffer templateSizes;
  // Per-template GPU virtual addresses. Suballocated by the host after pass
  // 1; read by pass 2 and copied into the runtime lookup table.
  dx12::Buffer templateAddresses;

  // Host copies of the results, in BUILD order.
  std::vector<uint64_t> addresses;
  std::vector<uint32_t> instantiationSizes;
};

// Inputs to runClasTemplateBuildPasses.
//
// Caller responsibilities (must hold before calling):
//   - scratch.templateInfos.mapping is fully populated with one
//     dx12::ClusterTemplateArgs per template (per-template vertexBuffer /
//     indexBuffer GPU virtual addresses and the optional bbox address).
//   - All scratch buffers have storage for `numTemplates` entries each.
//
// On return:
//   - outTemplateData has been allocated at the summed per-template build
//     size and now backs every template at the addresses in
//     scratch.addresses / scratch.templateAddresses (still in BUILD order).
//   - scratch.instantiationSizes holds one instantiation size (in bytes)
//     per template.
//   - The helper allocates and destroys its own scratch buffer internally.
struct ClasTemplateBuildPassesIO
{
  uint32_t                         numTemplates;
  uint32_t                         maxClusterTriangleCount;
  uint32_t                         maxClusterVertexCount;
  uint32_t                         positionTruncateBitCount;
  ClasTemplateBuildScratchBuffers& scratch;
  dx12::Buffer&                    outTemplateData;
};

// Allocates the scratch buffers used by the 3-pass CLAS template build,
// sized for `numTemplates` entries each.
static void allocateClasTemplateBuildScratch(Resources& res, uint32_t numTemplates, ClasTemplateBuildScratchBuffers& outScratch)
{
  outScratch.templateInstInfos = createHostMappedBuildInput(res, sizeof(dx12::ClusterInstantiateArgs) * numTemplates,
                                                            "Terrain template instantiate args");
  outScratch.templateInfos =
      createHostMappedBuildInput(res, sizeof(dx12::ClusterTemplateArgs) * numTemplates, "Terrain template build args");
  NVDX12_CHECK(res.allocator->createBuffer(outScratch.templateSizes, sizeof(uint64_t) * numTemplates));
  dx12::setDebugName(outScratch.templateSizes.buffer.Get(), "Terrain template sizes");
  outScratch.templateAddresses = createHostMappedBuildInput(res, sizeof(uint64_t) * numTemplates, "Terrain template addresses");
  outScratch.addresses.assign(numTemplates, 0);
  outScratch.instantiationSizes.assign(numTemplates, 0);
}

// Companion to allocateClasTemplateBuildScratch().
static void destroyClasTemplateBuildScratch(Resources& res, ClasTemplateBuildScratchBuffers& scratch)
{
  res.allocator->destroyBuffer(scratch.templateInstInfos);
  res.allocator->destroyBuffer(scratch.templateInfos);
  res.allocator->destroyBuffer(scratch.templateSizes);
  res.allocator->destroyBuffer(scratch.templateAddresses);
}

// Writes the optional [min, max] pair into the host-mapped bbox buffer
// when `bbox` is non-null. No-op otherwise.
static void writeBboxBuffer(dx12::Buffer& bboxBuffer, const glm::vec3* bbox)
{
  if(!bbox)
    return;
  glm::vec3* minmax = reinterpret_cast<glm::vec3*>(bboxBuffer.mapping);
  minmax[0]         = bbox[0];
  minmax[1]         = bbox[1];
}

// Unpacks the 16:16 packedVertices and 8:8:8 packedIndices arrays from
// `grids` into the host-mapped vertex/index buffers consumed by the CLAS
// template build. Vertex coords are decoded back to floats in [0,1];
// indices are split into 3 individual uint8_t per triangle.
static void fillQuadTemplateMeshData(const TemplateGrids& grids, dx12::Buffer& vertexBuffer, dx12::Buffer& indexBuffer)
{
  glm::vec3* vertices = reinterpret_cast<glm::vec3*>(vertexBuffer.mapping);
  for(uint32_t tv = 0; tv < grids.totalVertices; tv++)
  {
    uint32_t p   = grids.packedVertices[tv];
    float    u   = float(p & 0xFFFFu) / float(TESSTABLE_COORD_MAX);
    float    v   = float(p >> 16) / float(TESSTABLE_COORD_MAX);
    vertices[tv] = glm::vec3(u, v, 0.0f);
  }

  uint8_t* indices = indexBuffer.mapping;
  for(uint32_t t = 0; t < grids.totalTriangles; t++)
  {
    uint32_t p         = grids.packedIndices[t];
    indices[t * 3 + 0] = static_cast<uint8_t>(p & 0xFF);
    indices[t * 3 + 1] = static_cast<uint8_t>((p >> 8) & 0xFF);
    indices[t * 3 + 2] = static_cast<uint8_t>((p >> 16) & 0xFF);
  }
}

// Unpacks the static tessellation_table::vertices / triangles arrays into
// the host-mapped vertex/index buffers, with the mirrored copy appended at
// offset max_vertices / max_triangles. Mapping x to 1 - x - y swaps the roles
// of the y and z edges and keeps every vertex inside the canonical triangle,
// but reverses the orientation; swapping b and c restores it, so the mirrored
// templates face the same way as the originals.
static void fillTriTemplateMeshData(dx12::Buffer& vertexBuffer, dx12::Buffer& indexBuffer)
{
  glm::vec3* vertices = reinterpret_cast<glm::vec3*>(vertexBuffer.mapping);
  for(uint32_t v = 0; v < tessellation_table::max_vertices; v++)
  {
    uint32_t  vtx = tessellation_table::vertices[v];
    glm::vec3 barycentric =
        glm::vec3(float(vtx & 0xFFFF) / float(TESSTABLE_COORD_MAX), float(vtx >> 16) / float(TESSTABLE_COORD_MAX), 0.0f);
    vertices[v] = barycentric;

    barycentric.x                                  = 1.0f - barycentric.x - barycentric.y;
    vertices[v + tessellation_table::max_vertices] = barycentric;
  }

  uint8_t* indices = indexBuffer.mapping;
  uint32_t tOffset = tessellation_table::max_triangles;

  for(uint32_t t = 0; t < tessellation_table::max_triangles; t++)
  {
    // Three 8-bit indices packed little-endian into one uint32_t.
    const uint32_t raw           = tessellation_table::triangles[t];
    const uint8_t  triIndices[3] = {uint8_t(raw & 0xFFu), uint8_t((raw >> 8) & 0xFFu), uint8_t((raw >> 16) & 0xFFu)};

    indices[t * 3 + 0] = triIndices[0];
    indices[t * 3 + 1] = triIndices[1];
    indices[t * 3 + 2] = triIndices[2];

    indices[(t + tOffset) * 3 + 0] = triIndices[0];
    indices[(t + tOffset) * 3 + 1] = triIndices[2];
    indices[(t + tOffset) * 3 + 2] = triIndices[1];
  }
}

// Fills one template build record: opaque single-geometry cluster, 8-bit
// indices, float3 positions, optional instantiation bbox limit.
static void fillTemplateArgs(dx12::ClusterTemplateArgs& templateInfo,
                             uint32_t                   numVertices,
                             uint32_t                   numTriangles,
                             D3D12_GPU_VIRTUAL_ADDRESS  vertexAddress,
                             D3D12_GPU_VIRTUAL_ADDRESS  indexAddress,
                             D3D12_GPU_VIRTUAL_ADDRESS  instantiationBboxAddress,
                             uint32_t                   positionTruncateBitCount)
{
  templateInfo                                         = {};
  templateInfo.TrianglesArgs.UniqueVertexIndexCount    = static_cast<UINT16>(numVertices);
  templateInfo.TrianglesArgs.TriangleCount             = static_cast<UINT16>(numTriangles);
  templateInfo.TrianglesArgs.BaseGeometryIndexAndFlags = D3D12_RTAS_CLUSTERED_GEOMETRY_FLAG_OPAQUE;
  templateInfo.TrianglesArgs.IndexBuffer               = indexAddress;
  templateInfo.TrianglesArgs.IndexBufferStride         = 1;
  templateInfo.TrianglesArgs.VertexBuffer              = vertexAddress;
  templateInfo.TrianglesArgs.VertexBufferStride        = static_cast<UINT16>(sizeof(glm::vec3));
  templateInfo.TrianglesArgs.PositionTruncateBitCount  = static_cast<UINT16>(positionTruncateBitCount);
  templateInfo.InstantiationBoundingBoxLimit           = instantiationBboxAddress;
}

// Fills the per-template build descriptors for the quad table. Each entry
// points into the per-config slice of the shared vertex/index buffers and
// records the optional per-instantiation bbox limit address. Pass 0 for
// `instantiationBboxAddress` to disable the bbox limit.
static void fillQuadTemplateInfos(const TemplateGrids&       grids,
                                  D3D12_GPU_VIRTUAL_ADDRESS  vertexBufferAddress,
                                  D3D12_GPU_VIRTUAL_ADDRESS  indexBufferAddress,
                                  D3D12_GPU_VIRTUAL_ADDRESS  instantiationBboxAddress,
                                  uint32_t                   positionTruncateBitCount,
                                  dx12::ClusterTemplateArgs* templateInfos)
{
  for(uint32_t configIdx = 0; configIdx < grids.descs.size(); configIdx++)
  {
    const TemplateGridDesc& d             = grids.descs[configIdx];
    uint32_t                firstVertex   = d.vertexOffset / sizeof(uint32_t);
    uint32_t                firstTriangle = d.indexOffset / sizeof(uint32_t);

    fillTemplateArgs(templateInfos[configIdx], d.getNumVerts(), d.getNumTriangles(),
                     vertexBufferAddress + sizeof(glm::vec3) * firstVertex, indexBufferAddress + firstTriangle * 3,
                     instantiationBboxAddress, positionTruncateBitCount);
  }
}

// Fills the per-template build descriptors for the triangle table. The
// first half (index range [0, max_configs)) describes the original
// table configs; the second half (index range
// [max_configs, 2 * max_configs)) duplicates them with offset vertex /
// index buffer addresses so the mirrored mesh is consumed instead.
// Pass 0 for `instantiationBboxAddress` to disable the bbox limit.
static void fillTriTemplateInfos(D3D12_GPU_VIRTUAL_ADDRESS  vertexBufferAddress,
                                 D3D12_GPU_VIRTUAL_ADDRESS  indexBufferAddress,
                                 D3D12_GPU_VIRTUAL_ADDRESS  instantiationBboxAddress,
                                 uint32_t                   positionTruncateBitCount,
                                 dx12::ClusterTemplateArgs* templateInfos)
{
  const TessellationTableDx12::ConfigEntry* origEntries =
      reinterpret_cast<const TessellationTableDx12::ConfigEntry*>(tessellation_table::configs);
  const uint32_t configOffset = tessellation_table::max_configs;

  for(uint32_t configIdx = 0; configIdx < tessellation_table::max_configs; configIdx++)
  {
    const TessellationTableDx12::ConfigEntry& entry = origEntries[configIdx];

    fillTemplateArgs(templateInfos[configIdx], entry.numVertices, entry.numTriangles,
                     vertexBufferAddress + sizeof(glm::vec3) * entry.firstVertex,
                     indexBufferAddress + entry.firstTriangle * 3, instantiationBboxAddress, positionTruncateBitCount);

    templateInfos[configIdx + configOffset] = templateInfos[configIdx];
    templateInfos[configIdx + configOffset].TrianglesArgs.VertexBuffer += sizeof(float) * 3 * tessellation_table::max_vertices;
    templateInfos[configIdx + configOffset].TrianglesArgs.IndexBuffer += sizeof(uint8_t) * 3 * tessellation_table::max_triangles;
  }
}

// Reads the per-template sizes the driver wrote into `sizes` (device memory)
// back into `out`.
static void readTemplateSizes(Resources& res, const dx12::Buffer& sizes, std::vector<uint32_t>& out)
{
  // The driver writes UINT64 sizes; the lookup tables keep 32-bit entries.
  const std::vector<uint8_t> raw = res.readBufferToHost(sizes);
  std::fill(out.begin(), out.end(), 0u);
  const size_t count = std::min(out.size(), raw.size() / sizeof(uint64_t));
  for(size_t i = 0; i < count; i++)
  {
    uint64_t value = 0;
    std::memcpy(&value, raw.data() + i * sizeof(uint64_t), sizeof(uint64_t));
    out[i] = uint32_t(value);
  }
}

// Runs the shared 3-pass CLAS template build pipeline; see the docstring
// on ClasTemplateBuildPassesIO for the contract.
static void runClasTemplateBuildPasses(Resources& res, dx12::ClusterOperations& ops, const ClasTemplateBuildPassesIO& io)
{
  // Single-geometry builds, so the limits below are tighter than the
  // runtime CLAS limits we use for terrain tiles. minPositionTruncateBitCount
  // must match the runtime value or instantiated CLAS positions will not
  // line up with the template positions.
  dx12::ClusterOpInputs buildInputs{};
  buildInputs.type                                                 = dx12::ClusterOpType::eBuildTemplates;
  buildInputs.mode                                                 = dx12::ClusterOpMode::eExplicitDestinations;
  buildInputs.flags = D3D12_RTAS_OPERATION_FLAGS(D3D12_RTAS_OPERATION_FLAG_FAST_TRACE | kTerrainInstantiateFlags);
  buildInputs.maxArgCount                                          = io.numTemplates;
  buildInputs.limits.MaxUniqueGeometryIndexAndFlagsCountPerCluster = 1;
  buildInputs.limits.MaxTriangleCountPerCluster                    = io.maxClusterTriangleCount;
  buildInputs.limits.MaxUniqueVertexIndexCountPerCluster           = io.maxClusterVertexCount;
  buildInputs.limits.MaxTotalTriangleCount                         = io.maxClusterTriangleCount * io.numTemplates;
  buildInputs.limits.MaxSumOfUniqueVertexIndexCounts               = io.maxClusterVertexCount * io.numTemplates;
  buildInputs.vertexFormat                                         = D3D12_VERTEX_FORMAT_FLOAT32_3;
  buildInputs.vertexInstantiationFormat                            = D3D12_VERTEX_FORMAT_FLOAT32_3;
  buildInputs.indexFormat                                          = D3D12_INDEX_FORMAT_UINT8;
  buildInputs.minPositionTruncateBitCount                          = io.positionTruncateBitCount;

  dx12::ClusterOpInputs buildSizeInputs = buildInputs;
  buildSizeInputs.mode                  = dx12::ClusterOpMode::eGetSizes;

  dx12::ClusterOpInputs instantiateSizeInputs = buildInputs;
  instantiateSizeInputs.type                  = dx12::ClusterOpType::eInstantiateTemplates;
  instantiateSizeInputs.mode                  = dx12::ClusterOpMode::eGetSizes;
  instantiateSizeInputs.flags                 = kTerrainInstantiateFlags;

  // One scratch buffer serves the three passes.
  uint64_t scratchSize = ops.getBuildSizes(buildInputs).scratchSize;
  scratchSize          = std::max(scratchSize, ops.getBuildSizes(buildSizeInputs).scratchSize);
  scratchSize          = std::max(scratchSize, ops.getBuildSizes(instantiateSizeInputs).scratchSize);

  dx12::Buffer scratchBuffer;
  NVDX12_CHECK(res.allocator->createBuffer(scratchBuffer, std::max<uint64_t>(scratchSize, 4096)));
  dx12::setDebugName(scratchBuffer.buffer.Get(), "Terrain template scratch");

  // argCount stays 0: every one of the maxArgCount records is built.
  dx12::ClusterOpBatch batch{};
  batch.batchScratch     = scratchBuffer.gpuAddress;
  batch.args             = io.scratch.templateInfos.gpuAddress;
  batch.argStride        = sizeof(dx12::ClusterTemplateArgs);
  batch.resultSizes      = io.scratch.templateSizes.gpuAddress;
  batch.resultSizeStride = sizeof(uint64_t);

  // Pass 1: ask the driver to write the per-template build size to
  // io.scratch.templateSizes. We don't have storage for the templates yet.
  {
    dx12::ScopeCommandList cmd(*res.context);
    ops.cmdBuild(cmd, buildSizeInputs, batch);
  }

  // Sum the per-template sizes -> single backing allocation; suballocate
  // by writing each template's start address into io.scratch.templateAddresses.
  std::vector<uint32_t> templateBuildSizes(io.numTemplates, 0);
  readTemplateSizes(res, io.scratch.templateSizes, templateBuildSizes);

  uint64_t templateDataSize = 0;
  for(uint32_t t = 0; t < io.numTemplates; t++)
  {
    templateDataSize += nvutils::align_up(uint64_t(templateBuildSizes[t]), dx12::kClusterTemplateAlignment);
  }
  NVDX12_CHECK(res.allocator->createBuffer(
      io.outTemplateData, std::max<uint64_t>(templateDataSize, dx12::kClusterTemplateAlignment),
      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE));
  dx12::setDebugName(io.outTemplateData.buffer.Get(), "Terrain template data");

  templateDataSize = 0;
  for(uint32_t t = 0; t < io.numTemplates; t++)
  {
    io.scratch.addresses[t] = io.outTemplateData.gpuAddress + templateDataSize;
    templateDataSize += nvutils::align_up(uint64_t(templateBuildSizes[t]), dx12::kClusterTemplateAlignment);
  }
  std::memcpy(io.scratch.templateAddresses.mapping, io.scratch.addresses.data(), sizeof(uint64_t) * io.numTemplates);

  // Pass 2: actually build each template at its assigned address.
  batch.resultAddresses     = io.scratch.templateAddresses.gpuAddress;
  batch.resultAddressStride = sizeof(uint64_t);

  {
    dx12::ScopeCommandList cmd(*res.context);
    ops.cmdBuild(cmd, buildInputs, batch);
  }

  // Pass 3: ask the driver for the worst-case INSTANTIATE size per
  // template. This is what the runtime CLAS suballocator uses to reserve
  // space for each instantiated cluster, so we feed it directly from the
  // numbers the driver returns rather than guessing.
  {
    dx12::ClusterInstantiateArgs* templateInstInfos =
        reinterpret_cast<dx12::ClusterInstantiateArgs*>(io.scratch.templateInstInfos.mapping);
    for(uint32_t t = 0; t < io.numTemplates; t++)
    {
      templateInstInfos[t]                 = {};
      templateInstInfos[t].ClusterTemplate = io.scratch.addresses[t];
    }
  }

  batch.args                = io.scratch.templateInstInfos.gpuAddress;
  batch.argStride           = sizeof(dx12::ClusterInstantiateArgs);
  batch.resultAddresses     = 0;
  batch.resultAddressStride = 0;

  {
    dx12::ScopeCommandList cmd(*res.context);
    ops.cmdBuild(cmd, instantiateSizeInputs, batch);
  }

  readTemplateSizes(res, io.scratch.templateSizes, io.scratch.instantiationSizes);

  res.allocator->destroyBuffer(scratchBuffer);
}

// Reorders the per-config (BUILD-order) template addresses and
// instantiation sizes from the explicit-destinations dispatch into per-
// (x,y,z)-lookup-indexed staging buffers, ready to be uploaded to the
// final lookup tables. Configs whose sorted edge counts satisfy z != y
// (and x > 1) produce two lookup-table entries: the original (x, y, z)
// slot drawing from the original half of the build buffers, and the
// mirrored (x, z, y) slot drawing from the flipped half. The build order
// follows tessellation_table's z<=y<=x triple-nested loop; the flipped
// slot for config configIdx lives at configIdx + max_configs in the
// build buffers.
//
// `srcAddresses` / `srcSizes` must contain at least 2 * max_configs
// entries; `dstAddresses` / `dstSizes` must contain at least
// numLookupConfigs entries (and be pre-zeroed; this helper only writes
// non-empty slots). Returns the maximum instantiation size seen across
// every reordered entry.
static uint32_t reorderTriTemplateLookupTables(uint32_t        numLookupConfigs,
                                               const uint64_t* srcAddresses,
                                               const uint32_t* srcSizes,
                                               uint64_t*       dstAddresses,
                                               uint32_t*       dstSizes)
{
  const uint32_t configOffset      = tessellation_table::max_configs;
  uint32_t       maxClusterSizeOut = 0;

  forEachTriConfig([&](uint32_t x, uint32_t y, uint32_t z, uint32_t configIdx) {
    {
      uint32_t lookUpIdx = getLookupIndex(x, y, z);
      assert(lookUpIdx < numLookupConfigs);
      dstAddresses[lookUpIdx] = srcAddresses[configIdx];

      uint32_t maxClusterSize = srcSizes[configIdx];
      dstSizes[lookUpIdx]     = maxClusterSize;
      maxClusterSizeOut       = std::max(maxClusterSizeOut, maxClusterSize);
    }

    if(z != y && x > 1)
    {
      uint32_t lookUpIdx = getLookupIndex(x, z, y);
      assert(lookUpIdx < numLookupConfigs);
      dstAddresses[lookUpIdx] = srcAddresses[configIdx + configOffset];

      uint32_t maxClusterSize = srcSizes[configIdx + configOffset];
      dstSizes[lookUpIdx]     = maxClusterSize;
      maxClusterSizeOut       = std::max(maxClusterSizeOut, maxClusterSize);
    }
  });

  return maxClusterSizeOut;
}

}  // namespace

void TessellationTableDx12::init(Resources&       res,
                                 bool             withTriangles,
                                 bool             withTemplates,
                                 uint32_t         templatePositionTruncateBitCount,
                                 const glm::vec3* bbox)
{
  m_clusterOps.init(res.context);
  TemplateGrids grids = generateTemplateGrids();

  // The terrain compute pipelines reach this buffer through the address in
  // TerrainShaderIO::tessTableAddress (see shaders/terrain/terrain_shaderio.h).
  NVDX12_CHECK(res.allocator->createBuffer(m_ubo, sizeof(terrain_shaderio::TessellationTable) * (withTriangles ? 2 : 1)));
  dx12::setDebugName(m_ubo.buffer.Get(), "Terrain tessellation table");

  {
    uint32_t numConfigs       = uint32_t(grids.descs.size());
    size_t   vertexBufferSize = grids.packedVertices.size() * sizeof(uint32_t);
    size_t   indexBufferSize  = grids.packedIndices.size() * sizeof(uint32_t);
    assert(numConfigs == TESSTABLE_QUAD_SIZE * TESSTABLE_QUAD_SIZE);

    NVDX12_CHECK(res.allocator->createBuffer(m_quads.vertices, vertexBufferSize));
    dx12::setDebugName(m_quads.vertices.buffer.Get(), "Terrain quad vertices");
    NVDX12_CHECK(res.allocator->createBuffer(m_quads.indices, indexBufferSize));
    dx12::setDebugName(m_quads.indices.buffer.Get(), "Terrain quad indices");
    NVDX12_CHECK(res.allocator->createBuffer(m_quads.configs, sizeof(ConfigEntry) * numConfigs));
    dx12::setDebugName(m_quads.configs.buffer.Get(), "Terrain quad configs");

    std::vector<ConfigEntry> configEntries(numConfigs);
    for(size_t i = 0; i < grids.descs.size(); i++)
    {
      const TemplateGridDesc& d = grids.descs[i];
      ConfigEntry&            e = configEntries[i];
      e.firstVertex             = static_cast<uint16_t>(d.vertexOffset / sizeof(uint32_t));
      e.firstTriangle           = static_cast<uint16_t>(d.indexOffset / sizeof(uint32_t));
      e.numVertices             = static_cast<uint16_t>(d.getNumVerts());
      e.numTriangles            = static_cast<uint16_t>(d.getNumTriangles());
      m_maxTriangles            = std::max(m_maxTriangles, uint32_t(e.numTriangles));
      m_maxVertices             = std::max(m_maxVertices, uint32_t(e.numVertices));
    }

    NVDX12_CHECK(res.uploader->appendBuffer(m_quads.vertices, 0, vertexBufferSize, grids.packedVertices.data()));
    NVDX12_CHECK(res.uploader->appendBuffer(m_quads.indices, 0, indexBufferSize, grids.packedIndices.data()));
    NVDX12_CHECK(res.uploader->appendBuffer(m_quads.configs, 0, sizeof(ConfigEntry) * numConfigs, configEntries.data()));
    res.finishUploads();
  }


  if(withTriangles)
  {
    uint32_t numConfigs = TESSTABLE_TRI_LOOKUP_SIZE * TESSTABLE_TRI_LOOKUP_SIZE * TESSTABLE_TRI_LOOKUP_SIZE;

    NVDX12_CHECK(res.allocator->createBuffer(m_tris.vertices, sizeof(uint32_t) * tessellation_table::max_vertices));
    dx12::setDebugName(m_tris.vertices.buffer.Get(), "Terrain tri vertices");
    NVDX12_CHECK(res.allocator->createBuffer(m_tris.indices, sizeof(uint32_t) * tessellation_table::max_triangles));
    dx12::setDebugName(m_tris.indices.buffer.Get(), "Terrain tri indices");
    NVDX12_CHECK(res.allocator->createBuffer(m_tris.configs, sizeof(ConfigEntry) * numConfigs));
    dx12::setDebugName(m_tris.configs.buffer.Get(), "Terrain tri configs");

    std::vector<ConfigEntry> lookupEntries(numConfigs);
    const ConfigEntry*       origEntries = reinterpret_cast<const ConfigEntry*>(tessellation_table::configs);

    // The raw table only stores configs with x >= y >= z (the
    // sorted edge counts). We mirror them into the (x, z, y) slot too so
    // the lookup table can be indexed directly without sorting at runtime.
    forEachTriConfig([&](uint32_t x, uint32_t y, uint32_t z, uint32_t configIdx) {
      {
        uint32_t lookUpIdx = getLookupIndex(x, y, z);
        assert(lookUpIdx < numConfigs);
        lookupEntries[lookUpIdx] = origEntries[configIdx];
      }

      if(z != y && x > 1)
      {
        uint32_t lookUpIdx = getLookupIndex(x, z, y);
        assert(lookUpIdx < numConfigs);
        lookupEntries[lookUpIdx] = origEntries[configIdx];
      }

      m_maxTriangles = std::max(m_maxTriangles, uint32_t(origEntries[configIdx].numTriangles));
      m_maxVertices  = std::max(m_maxVertices, uint32_t(origEntries[configIdx].numVertices));
    });


    NVDX12_CHECK(res.uploader->appendBuffer(m_tris.vertices, 0, m_tris.vertices.bufferSize, tessellation_table::vertices));
    NVDX12_CHECK(res.uploader->appendBuffer(m_tris.indices, 0, m_tris.indices.bufferSize, tessellation_table::triangles));
    NVDX12_CHECK(res.uploader->appendBuffer(m_tris.configs, 0, m_tris.configs.bufferSize, lookupEntries.data()));
    res.finishUploads();
  }

  if(withTemplates)
  {
    initQuadTemplates(res, templatePositionTruncateBitCount, grids, bbox);
    if(withTriangles)
    {
      initTriTemplates(res, templatePositionTruncateBitCount, bbox);
    }
  }

  {
    terrain_shaderio::TessellationTable shaderData{};

    shaderData.entries                    = m_quads.configs.address;
    shaderData.vertices                   = m_quads.vertices.address;
    shaderData.triangles                  = m_quads.indices.address;
    shaderData.templateAddresses          = m_quads.templateAddresses.address;
    shaderData.templateInstantiationSizes = m_quads.templateInstantiationSizes.address;
    NVDX12_CHECK(res.uploader->appendBuffer(m_ubo, 0, sizeof(terrain_shaderio::TessellationTable), &shaderData));

    if(withTriangles)
    {
      shaderData.entries                    = m_tris.configs.address;
      shaderData.vertices                   = m_tris.vertices.address;
      shaderData.triangles                  = m_tris.indices.address;
      shaderData.templateAddresses          = m_tris.templateAddresses.address;
      shaderData.templateInstantiationSizes = m_tris.templateInstantiationSizes.address;
      NVDX12_CHECK(res.uploader->appendBuffer(m_ubo, sizeof(terrain_shaderio::TessellationTable),
                                              sizeof(terrain_shaderio::TessellationTable), &shaderData));
    }

    res.finishUploads();
  }
}

void TessellationTableDx12::initQuadTemplates(Resources&           res,
                                              uint32_t             positionTruncateBitCount,
                                              const TemplateGrids& grids,
                                              const glm::vec3*     bbox)
{
  const uint32_t totalVerts = grids.totalVertices;
  const uint32_t totalTris  = grids.totalTriangles;
  const uint32_t numConfigs = uint32_t(grids.descs.size());

  // Mesh-input buffers consumed by the CLAS template build.
  dx12::Buffer vertexBuffer = createHostMappedBuildInput(res, sizeof(glm::vec3) * totalVerts, "Terrain quad template vertices");
  dx12::Buffer indexBuffer = createHostMappedBuildInput(res, sizeof(uint8_t) * totalTris * 3, "Terrain quad template indices");
  dx12::Buffer bboxBuffer = createHostMappedBuildInput(res, sizeof(float) * 6, "Terrain quad template bbox");

  writeBboxBuffer(bboxBuffer, bbox);
  fillQuadTemplateMeshData(grids, vertexBuffer, indexBuffer);

  // Persistent result buffers (live on the class).
  NVDX12_CHECK(res.allocator->createBuffer(m_quads.templateInstantiationSizes, sizeof(uint32_t) * numConfigs));
  dx12::setDebugName(m_quads.templateInstantiationSizes.buffer.Get(), "Terrain quad template sizes");
  NVDX12_CHECK(res.allocator->createBuffer(m_quads.templateAddresses, sizeof(uint64_t) * numConfigs));
  dx12::setDebugName(m_quads.templateAddresses.buffer.Get(), "Terrain quad template addresses");

  ClasTemplateBuildScratchBuffers scratch;
  allocateClasTemplateBuildScratch(res, numConfigs, scratch);

  fillQuadTemplateInfos(grids, vertexBuffer.gpuAddress, indexBuffer.gpuAddress, bbox ? bboxBuffer.gpuAddress : 0,
                        positionTruncateBitCount, reinterpret_cast<dx12::ClusterTemplateArgs*>(scratch.templateInfos.mapping));

  ClasTemplateBuildPassesIO io{
      numConfigs, TESSTABLE_QUAD_MAX_TRIANGLES, TESSTABLE_QUAD_MAX_VERTICES, positionTruncateBitCount,
      scratch,    m_quads.templateData};
  runClasTemplateBuildPasses(res, m_clusterOps, io);


  // Track the largest instantiation size (logged at init).
  for(uint32_t t = 0; t < numConfigs; t++)
  {
    m_maxQuadClusterSize = std::max(m_maxQuadClusterSize, scratch.instantiationSizes[t]);
  }

  // Copy scratch results into the persistent class buffers. The sizes go
  // through the 32-bit host copy: the device array holds UINT64 entries.
  dx12::Buffer quadSizesStageBuffer =
      createHostMappedBuildInput(res, sizeof(uint32_t) * numConfigs, "Terrain quad template sizes staging");
  std::memcpy(quadSizesStageBuffer.mapping, scratch.instantiationSizes.data(), sizeof(uint32_t) * numConfigs);
  copyTemplateLookupTables(res, quadSizesStageBuffer, scratch.templateAddresses, m_quads.templateInstantiationSizes,
                           m_quads.templateAddresses, numConfigs);
  res.allocator->destroyBuffer(quadSizesStageBuffer);

  destroyClasTemplateBuildScratch(res, scratch);
  res.allocator->destroyBuffer(vertexBuffer);
  res.allocator->destroyBuffer(indexBuffer);
  res.allocator->destroyBuffer(bboxBuffer);
}

// Triangle templates: same 3-pass build as initQuadTemplates(), but each
// table config is built twice - original and mirrored. The mirrored copy
// backs the (x, z, y) lookup slot, which the shader marks with bit 15
// (terrainTessIsFlipped); its swapped b and c keep those CLASes facing outward.
void TessellationTableDx12::initTriTemplates(Resources& res, uint32_t positionTruncateBitCount, const glm::vec3* bbox)
{
  const uint32_t numLookupConfigs = TESSTABLE_TRI_LOOKUP_SIZE * TESSTABLE_TRI_LOOKUP_SIZE * TESSTABLE_TRI_LOOKUP_SIZE;
  const uint32_t numTemplates     = tessellation_table::max_configs * 2;  // x2 for the mirrored copy

  // Mesh-input buffers (sized x2 for the mirrored copy).
  dx12::Buffer vertexBuffer = createHostMappedBuildInput(res, sizeof(glm::vec3) * tessellation_table::max_vertices * 2,
                                                         "Terrain tri template vertices");
  dx12::Buffer indexBuffer = createHostMappedBuildInput(res, sizeof(uint8_t) * tessellation_table::max_triangles * 3 * 2,
                                                        "Terrain tri template indices");
  dx12::Buffer bboxBuffer = createHostMappedBuildInput(res, sizeof(float) * 6, "Terrain tri template bbox");

  writeBboxBuffer(bboxBuffer, bbox);
  fillTriTemplateMeshData(vertexBuffer, indexBuffer);

  // Persistent result buffers (live on the class). Sized for the per-
  // (x,y,z)-lookup-indexed runtime layout, NOT the BUILD-order temp buffers.
  NVDX12_CHECK(res.allocator->createBuffer(m_tris.templateInstantiationSizes, sizeof(uint32_t) * numLookupConfigs));
  dx12::setDebugName(m_tris.templateInstantiationSizes.buffer.Get(), "Terrain tri template sizes");
  NVDX12_CHECK(res.allocator->createBuffer(m_tris.templateAddresses, sizeof(uint64_t) * numLookupConfigs));
  dx12::setDebugName(m_tris.templateAddresses.buffer.Get(), "Terrain tri template addresses");

  // Lookup-indexed staging buffers: the build runs in BUILD-order
  // (configIdx, configIdx + max_configs), but the runtime indexes by
  // (x, y, z) edge subdivision counts. We rearrange into these staging
  // buffers via reorderTriTemplateLookupTables(), then copy them into
  // the persistent m_tris buffers.
  dx12::Buffer templateSizesStageBuffer =
      createHostMappedBuildInput(res, sizeof(uint32_t) * numLookupConfigs, "Terrain tri template sizes staging");
  dx12::Buffer templateAddressesStageBuffer =
      createHostMappedBuildInput(res, sizeof(uint64_t) * numLookupConfigs, "Terrain tri template addresses staging");

  ClasTemplateBuildScratchBuffers scratch;
  allocateClasTemplateBuildScratch(res, numTemplates, scratch);

  fillTriTemplateInfos(vertexBuffer.gpuAddress, indexBuffer.gpuAddress, bbox ? bboxBuffer.gpuAddress : 0,
                       positionTruncateBitCount, reinterpret_cast<dx12::ClusterTemplateArgs*>(scratch.templateInfos.mapping));

  ClasTemplateBuildPassesIO io{
      numTemplates, TESSTABLE_TRI_MAX_TRIANGLES, TESSTABLE_TRI_MAX_VERTICES, positionTruncateBitCount,
      scratch,      m_tris.templateData};
  runClasTemplateBuildPasses(res, m_clusterOps, io);

  std::memset(templateAddressesStageBuffer.mapping, 0, sizeof(uint64_t) * numLookupConfigs);
  std::memset(templateSizesStageBuffer.mapping, 0, sizeof(uint32_t) * numLookupConfigs);

  m_maxTriangleClusterSize =
      std::max(m_maxTriangleClusterSize,
               reorderTriTemplateLookupTables(numLookupConfigs, scratch.addresses.data(), scratch.instantiationSizes.data(),
                                              reinterpret_cast<uint64_t*>(templateAddressesStageBuffer.mapping),
                                              reinterpret_cast<uint32_t*>(templateSizesStageBuffer.mapping)));

  copyTemplateLookupTables(res, templateSizesStageBuffer, templateAddressesStageBuffer,
                           m_tris.templateInstantiationSizes, m_tris.templateAddresses, numLookupConfigs);


  destroyClasTemplateBuildScratch(res, scratch);
  res.allocator->destroyBuffer(vertexBuffer);
  res.allocator->destroyBuffer(indexBuffer);
  res.allocator->destroyBuffer(templateSizesStageBuffer);
  res.allocator->destroyBuffer(templateAddressesStageBuffer);
  res.allocator->destroyBuffer(bboxBuffer);
}

void TessellationTableDx12::deinit(Resources& res)
{
  res.allocator->destroyBuffer(m_ubo);
  res.allocator->destroyBuffer(m_quads.configs);
  res.allocator->destroyBuffer(m_quads.vertices);
  res.allocator->destroyBuffer(m_quads.indices);
  res.allocator->destroyBuffer(m_quads.templateData);
  res.allocator->destroyBuffer(m_quads.templateAddresses);
  res.allocator->destroyBuffer(m_quads.templateInstantiationSizes);
  res.allocator->destroyBuffer(m_tris.configs);
  res.allocator->destroyBuffer(m_tris.vertices);
  res.allocator->destroyBuffer(m_tris.indices);
  res.allocator->destroyBuffer(m_tris.templateData);
  res.allocator->destroyBuffer(m_tris.templateAddresses);
  res.allocator->destroyBuffer(m_tris.templateInstantiationSizes);
  m_clusterOps.deinit();
}
