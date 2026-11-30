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

// Cluster acceleration-structure builders for ForestDx12.
// Two free functions, declared in forest_dx12.hpp, that turn the host-side
// plant geometries into cluster acceleration structures through
// dx12::ClusterOperations:
//
//   * buildGeometryTriangleClusters
//       Splits each cluster geometry into meshlets via meshoptimizer
//       (meshopt_buildMeshletsSpatial), uploads compacted per-cluster
//       vertex/index buffers, fills dx12::ClusterOpInputs + the per-cluster
//       BUILD_CLAS_FROM_TRIANGLES args, queries per-cluster sizes with a
//       GET_SIZES pass, allocates storage, builds the clusters at explicit
//       destinations, and records the CLAS addresses of every cluster per
//       geometry into outClusterAddresses.
//
//   * buildGeometryClusterBlas
//       For every merged-cluster geometry, gathers the CLAS addresses
//       produced by the previous step and builds one cluster BLAS (CBLAS)
//       per merged geometry, all in a single BUILD_BLAS_FROM_CLAS operation.
//
// Together they form the geometry-level cluster path that ForestDx12::init
// uses for cluster plant elements (hero elements use the regular BLAS path in
// forest_dx12_accel.cpp).  Both are free functions with no file-scope state;
// they write their results into ForestDx12 (m_elementGeometries,
// m_elementAccelerationStructures, m_clusterBlasData) and the caller's Geometry rows.
//
// Without cluster / PTLAS support (Context::hasClustersAndPtlas() false) both entry points record nothing:
// no cluster geometry gets a CLAS, the merged-cluster BLASes stay at address
// 0 and their instances are inactive, so the forest renders its regular BLAS
// geometries only.
//
// Both entry points are decomposed into a slim orchestrator plus a sequence
// of phase helpers (anonymous namespaces below) that thread state through a
// build context: TriangleClusterBuildContext for the per-geometry triangle-
// cluster build, ClusterBlasBuildContext for the batched cluster-BLAS build.
// See the docstrings on each helper for its read/write contract.
//
// Addresses: the args records, the CLAS reference lists and the explicit
// destinations are GPU virtual addresses consumed by the driver; the
// scene_shaderio::Geometry rows published for shading hold shader addresses
// (docs/DX12_PORTING_GUIDE.md section 2).

#include <glm/gtc/packing.hpp>
#include <meshoptimizer.h>

#include "nvutils/alignment.hpp"
#include "nvutils/logger.hpp"

#include "app_common.hpp"
#include "forest_dx12.hpp"
#include "dx12/dx12_rtas.hpp"
#include "shaders/terrain/stamp_utils.h"

#if defined(DXFOREST_ENABLE_TRIANGLE_CLUSTER_REGRESSION_LOG) || defined(DXFOREST_ENABLE_CLUSTER_BLAS_SIZE_REGRESSION_LOG)
#include <Eigen/Dense>
#endif

namespace {

// Triangle-key lookup primitives. The key is the sorted triple of vertex
// indices so that any winding/permutation of the same triangle hashes to
// the same bucket. Used for both the OMM-index resolve and the
// per-triangle-material resolve in the cluster CPU build phase.
struct TriKey
{
  uint32_t a, b, c;
  bool     operator==(const TriKey& o) const { return a == o.a && b == o.b && c == o.c; }
};

struct TriKeyHash
{
  size_t operator()(const TriKey& k) const
  {
    // simple mix
    uint64_t h = (uint64_t)k.a * 0x9E3779B185EBCA87ull ^ (uint64_t)k.b + 0xC2B2AE3D27D4EB4Full ^ (uint64_t)k.c * 0x165667B19E3779F9ull;
    return (size_t)(h ^ (h >> 32));
  }
};

// Sort the three vertex indices in ascending order so any triangle
// permutation maps to the same TriKey.
TriKey makeTriKey(uint32_t i0, uint32_t i1, uint32_t i2)
{
  if(i0 > i1)
    std::swap(i0, i1);
  if(i1 > i2)
    std::swap(i1, i2);
  if(i0 > i1)
    std::swap(i0, i1);
  return TriKey{i0, i1, i2};
}

// Per-geometry calibration sample for the optional element-buffer memory
// regression, consumed by logTriangleClusterRegression() (compiled only under
// the DXFOREST_ENABLE_TRIANGLE_CLUSTER_REGRESSION_LOG build define).
struct RegressionSample
{
  double ommTriangles;
  double nonOmmTriangles;
  double nonOmmVertices;
  double ommVertices;
  double totalElementBytes;
};

// Host-written buffer the driver reads (args records, explicit destination
// addresses): upload heap, no UAV, persistently mapped.
void createHostArgsBuffer(Resources& res, dx12::Buffer& buffer, uint64_t size, const char* name)
{
  NVDX12_CHECK(res.allocator->createBuffer(buffer, size, D3D12_RESOURCE_FLAG_NONE, dx12::MemoryUsage::eHostUpload));
  dx12::setDebugName(buffer.buffer.Get(), name);
}

// Storage of cluster acceleration structures: default heap with the
// acceleration-structure layout.
void createClusterStorageBuffer(Resources& res, dx12::Buffer& buffer, uint64_t size, const char* name)
{
  NVDX12_CHECK(res.allocator->createBuffer(
      buffer, size, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE));
  dx12::setDebugName(buffer.buffer.Get(), name);
}

// Cross-phase scratch state for buildGeometryTriangleClusters' per-geometry
// pass; lives for one geometry iteration.
struct TriangleClusterBuildContext
{
  // ---- input (non-owning) ----
  const forestgen::PlantElementGeometry* geom = nullptr;

  // ---- meshlet decomposition (CPU) ----
  std::unordered_map<TriKey, uint32_t, TriKeyHash> triToIndex;
  std::vector<glm::vec3>                           positions;
  std::vector<uint32_t>                            meshlet_vertices;
  std::vector<uint8_t>                             meshlet_triangles;
  std::vector<meshopt_Meshlet>                     meshlets;
  size_t                                           meshlet_count = 0;

  // ---- per-cluster CPU-side compacted arrays ----
  std::vector<scene_shaderio::VertexPosition>       clusterPositions;
  std::vector<scene_shaderio::VertexTexcoordNormal> clusterTexcoordNormals;  // non-OMM vertices only
  std::vector<uint8_t>                              clusterIndices;
  std::vector<uint32_t>                             clusterOmmIndicesConcat;
  std::vector<uint32_t>                             clusterPerTriMatConcat;
  std::vector<uint32_t>                             clusterVertexOffsets;
  std::vector<uint32_t>                             clusterTexcoordOffsets;
  std::vector<uint32_t>                             clusterIndexOffsets;
  std::vector<uint32_t>                             clusterOmmIndexOffsets;
  std::vector<uint32_t>                             clusterPerTriMatOffsets;
  std::vector<uint32_t>                             clusterVertexCounts;
  std::vector<uint32_t>                             clusterNonOmmVertexCounts;
  std::vector<uint32_t>                             clusterTriangleCounts;

  // ---- per-geometry aggregates ----
  uint32_t maxClusterVertexCount   = 0;
  uint32_t maxClusterTriangleCount = 0;
  uint64_t totalVertexCount        = 0;
  uint64_t totalTriangleCount      = 0;

  // ---- GPU buffers (some are persisted into ForestDx12, others freed at end) ----
  dx12::BufferTyped<scene_shaderio::VertexPosition>       positionBuffer;
  dx12::BufferTyped<scene_shaderio::VertexTexcoordNormal> texcoordNormalBuffer;
  dx12::BufferTyped<uint8_t>                              indexBuffer;
  dx12::BufferTyped<uint32_t>                             ommIndexBuffer;
  dx12::BufferTyped<uint32_t>                             perTriMatBuffer;
  bool                                                    hasPerTriMat = false;
  dx12::BufferTyped<dx12::ClusterTriangleArgs> buildArgsHost;       // one BUILD_CLAS_FROM_TRIANGLES record per cluster
  dx12::BufferTyped<uint64_t>                  buildSizesDevice;    // GET_SIZES output (UINT64 per cluster)
  dx12::BufferTyped<uint64_t>                  buildSizesReadback;  // host copy of buildSizesDevice
  dx12::BufferTyped<uint64_t>                  buildAddressesHost;  // explicit CLAS destinations
  dx12::Buffer                                 scratchTemp;
  dx12::Buffer                                 clustersBuffer;

  // Shared by the GET_SIZES and the EXPLICIT_DESTINATIONS pass; the former
  // copies `inputs` with the mode switched.
  dx12::ClusterOperations ops;
  dx12::ClusterOpInputs   inputs{};
};

// Build the (sorted-vertex-triple) -> triangle-index lookup once per geometry.
// Used downstream to map a meshlet triangle back to its source triangle for
// OMM-index and per-triangle-material resolution.
void buildTriToIndex(const forestgen::PlantElementGeometry& geom, std::unordered_map<TriKey, uint32_t, TriKeyHash>& out)
{
  out.clear();
  out.reserve(geom.triangles.size() * 2);
  for(uint32_t ti = 0; ti < geom.triangles.size(); ++ti)
  {
    const glm::uvec3& t = geom.triangles[ti];
    out.emplace(makeTriKey(t.x, t.y, t.z), ti);
  }
}

// Run meshopt_buildMeshletsSpatial on the geometry and trim auxiliary arrays
// to actual sizes. Returns false if the meshlet builder produced 0 clusters
// (in which case the per-geometry iteration should be skipped).
bool generateMeshlets(TriangleClusterBuildContext& ctx)
{
  const forestgen::PlantElementGeometry& geom = *ctx.geom;

  ctx.positions.resize(geom.vertices.size());
  for(size_t v = 0; v < geom.vertices.size(); ++v)
    ctx.positions[v] = geom.vertices[v].position;

  std::vector<uint32_t> indices;
  indices.reserve(geom.triangles.size() * 3);
  for(const glm::uvec3& t : geom.triangles)
  {
    indices.push_back(t.x);
    indices.push_back(t.y);
    indices.push_back(t.z);
  }

  const size_t max_vertices  = 128u;
  const size_t min_triangles = std::min(size_t(32), geom.triangles.size());
  const size_t max_triangles = 256u;
  const float  fill_weight   = 0.5f;  // balance fill vs SAH

  const size_t max_meshlets = meshopt_buildMeshletsBound(indices.size(), max_vertices, min_triangles);

  ctx.meshlets.assign(max_meshlets, meshopt_Meshlet{});
  ctx.meshlet_vertices.assign(indices.size(), 0u);
  ctx.meshlet_triangles.assign(indices.size(), uint8_t(0));

  ctx.meshlet_count =
      meshopt_buildMeshletsSpatial(ctx.meshlets.data(), ctx.meshlet_vertices.data(), ctx.meshlet_triangles.data(),
                                   indices.data(), indices.size(), &ctx.positions[0].x, ctx.positions.size(),
                                   sizeof(glm::vec3), max_vertices, min_triangles, max_triangles, fill_weight);

  if(ctx.meshlet_count)
  {
    const meshopt_Meshlet& last = ctx.meshlets[ctx.meshlet_count - 1];
    ctx.meshlet_vertices.resize(last.vertex_offset + last.vertex_count);
    ctx.meshlet_triangles.resize(last.triangle_offset + last.triangle_count * 3);
  }
  ctx.meshlets.resize(ctx.meshlet_count);

  return ctx.meshlet_count != 0;
}

// Emit the per-cluster CPU arrays for a single meshlet: partition vertices
// into non-OMM-then-OMM ordering, emit positions + (non-OMM only) texcoord/
// normals, then walk triangles to emit 8-bit indices and (optional) OMM
// indices and per-triangle material indices. Mutates ctx.meshlet_vertices
// in place to match the new vertex ordering.
void emitOneCluster(TriangleClusterBuildContext& ctx, uint32_t baseMaterialIndex, size_t mi)
{
  const meshopt_Meshlet&                 m    = ctx.meshlets[mi];
  const forestgen::PlantElementGeometry& geom = *ctx.geom;

  ctx.clusterVertexOffsets[mi]    = uint32_t(ctx.clusterPositions.size());
  ctx.clusterTexcoordOffsets[mi]  = uint32_t(ctx.clusterTexcoordNormals.size());
  ctx.clusterIndexOffsets[mi]     = uint32_t(ctx.clusterIndices.size());
  ctx.clusterOmmIndexOffsets[mi]  = uint32_t(ctx.clusterOmmIndicesConcat.size());
  ctx.clusterPerTriMatOffsets[mi] = uint32_t(ctx.clusterPerTriMatConcat.size());
  ctx.clusterVertexCounts[mi]     = m.vertex_count;
  ctx.clusterTriangleCounts[mi]   = m.triangle_count;

  ctx.maxClusterVertexCount   = std::max(ctx.maxClusterVertexCount, uint32_t(m.vertex_count));
  ctx.maxClusterTriangleCount = std::max(ctx.maxClusterTriangleCount, uint32_t(m.triangle_count));
  ctx.totalVertexCount += m.vertex_count;
  ctx.totalTriangleCount += m.triangle_count;

  // Partition vertices: non-OMM first (orig < geom.numNonOMMVertices), OMM last
  std::vector<uint8_t>  localIndexMap(m.vertex_count);  // oldLocal -> newLocal
  uint32_t              numOmmVertices    = 0;
  uint32_t              numNonOmmVertices = 0;
  std::vector<uint32_t> localVertices(m.vertex_count);  // newLocal -> orig
  for(uint32_t v = 0; v < m.vertex_count; ++v)
  {
    uint32_t orig = ctx.meshlet_vertices[m.vertex_offset + v];
    if(orig < geom.numNonOMMVertices)
      localIndexMap[v] = numNonOmmVertices++;
    else
      localIndexMap[v] = m.vertex_count - (++numOmmVertices);
    localVertices[localIndexMap[v]] = orig;
  }
  for(uint32_t v = 0; v < m.vertex_count; ++v)
    ctx.meshlet_vertices[m.vertex_offset + v] = localVertices[v];

  for(uint32_t v = 0; v < m.vertex_count; ++v)
  {
    uint32_t                       orig = ctx.meshlet_vertices[m.vertex_offset + v];
    scene_shaderio::VertexPosition vp{};
    vp.position = ctx.positions[orig];
    ctx.clusterPositions.push_back(vp);
    if(orig < geom.numNonOMMVertices)
    {
      scene_shaderio::VertexTexcoordNormal vtn{};
      vtn.octantNormal = geom.vertices[orig].octantNormal;
      // Same half2 packing as convertGeometryAOStoSOA and the glTF path.
      vtn.texCoords = glm::packHalf2x16(geom.vertices[orig].texCoord);
      ctx.clusterTexcoordNormals.push_back(vtn);
    }
  }
  ctx.clusterNonOmmVertexCounts[mi] = numNonOmmVertices;

  const bool     needsSourceTriangle = !geom.ommIndices.empty() || !geom.perTriangleMaterialId.empty();
  const uint8_t* triBegin            = &ctx.meshlet_triangles[m.triangle_offset];
  const size_t   triCount            = size_t(m.triangle_count);
  for(size_t t = 0; t < triCount; ++t)
  {
    uint8_t a = localIndexMap[triBegin[t * 3 + 0]];
    uint8_t b = localIndexMap[triBegin[t * 3 + 1]];
    uint8_t c = localIndexMap[triBegin[t * 3 + 2]];
    ctx.clusterIndices.push_back(a);
    ctx.clusterIndices.push_back(b);
    ctx.clusterIndices.push_back(c);

    // Source triangle of this meshlet triangle (~0u when the lookup fails); it
    // resolves the OMM index and the per-triangle material.
    uint32_t sourceTriIndex = ~0u;
    if(needsSourceTriangle)
    {
      uint32_t oa = ctx.meshlet_vertices[m.vertex_offset + a];
      uint32_t ob = ctx.meshlet_vertices[m.vertex_offset + b];
      uint32_t oc = ctx.meshlet_vertices[m.vertex_offset + c];
      auto     it = ctx.triToIndex.find(makeTriKey(oa, ob, oc));
      if(it != ctx.triToIndex.end())
        sourceTriIndex = it->second;
    }

    if(!geom.ommIndices.empty())
    {
      uint32_t ommIdx = ~0u;
      if(sourceTriIndex < geom.ommIndices.size())
        ommIdx = geom.ommIndices[sourceTriIndex];
      ctx.clusterOmmIndicesConcat.push_back(ommIdx);
    }

    if(!geom.perTriangleMaterialId.empty())
    {
      uint32_t matIdxU32 = ~0u;
      if(sourceTriIndex < geom.perTriangleMaterialId.size())
      {
        int32_t materialIndex = int32_t(geom.perTriangleMaterialId[sourceTriIndex]);
        if(materialIndex >= 0)
          materialIndex += int32_t(baseMaterialIndex);
        matIdxU32 = uint32_t(materialIndex);
      }
      ctx.clusterPerTriMatConcat.push_back(matIdxU32);
    }
  }
}

// Pre-size all per-cluster CPU arrays then emit each cluster's payload.
// After this returns, ctx.cluster*/totals are fully populated and ready
// for upload.
void buildClusterCpuArrays(TriangleClusterBuildContext& ctx, uint32_t baseMaterialIndex)
{
  const size_t triReserve = ctx.geom->triangles.size() * 3;
  ctx.clusterPositions.reserve(triReserve);
  ctx.clusterTexcoordNormals.reserve(triReserve);
  ctx.clusterIndices.reserve(triReserve);
  ctx.clusterOmmIndicesConcat.reserve(triReserve);

  ctx.clusterVertexOffsets.assign(ctx.meshlet_count, 0u);
  ctx.clusterTexcoordOffsets.assign(ctx.meshlet_count, 0u);
  ctx.clusterIndexOffsets.assign(ctx.meshlet_count, 0u);
  ctx.clusterOmmIndexOffsets.assign(ctx.meshlet_count, 0u);
  ctx.clusterPerTriMatOffsets.assign(ctx.meshlet_count, 0u);
  ctx.clusterVertexCounts.assign(ctx.meshlet_count, 0u);
  ctx.clusterNonOmmVertexCounts.assign(ctx.meshlet_count, 0u);
  ctx.clusterTriangleCounts.assign(ctx.meshlet_count, 0u);

  for(size_t mi = 0; mi < ctx.meshlet_count; ++mi)
    emitOneCluster(ctx, baseMaterialIndex, mi);
}

// Allocate the device buffers backing the compacted per-cluster CPU arrays
// and upload them in one batch. Sets ctx.hasPerTriMat for downstream
// Geometry-row publishing.
void uploadClusterBuffers(Resources& res, TriangleClusterBuildContext& ctx)
{
  NVDX12_CHECK(res.allocator->createBuffer(ctx.positionBuffer,
                                           sizeof(scene_shaderio::VertexPosition) * ctx.clusterPositions.size()));
  dx12::setDebugName(ctx.positionBuffer.buffer.Get(), "Plant LOD CLAS positions");

  if(!ctx.clusterTexcoordNormals.empty())
  {
    NVDX12_CHECK(res.allocator->createBuffer(ctx.texcoordNormalBuffer, sizeof(scene_shaderio::VertexTexcoordNormal)
                                                                           * ctx.clusterTexcoordNormals.size()));
    dx12::setDebugName(ctx.texcoordNormalBuffer.buffer.Get(), "Plant LOD CLAS tex coord and normals");
  }

  NVDX12_CHECK(res.allocator->createBuffer(ctx.indexBuffer, sizeof(uint8_t) * ctx.clusterIndices.size()));
  dx12::setDebugName(ctx.indexBuffer.buffer.Get(), "Plant LOD CLAS triangles");

  if(!ctx.clusterOmmIndicesConcat.empty())
  {
    NVDX12_CHECK(res.allocator->createBuffer(ctx.ommIndexBuffer, sizeof(uint32_t) * ctx.clusterOmmIndicesConcat.size()));
    dx12::setDebugName(ctx.ommIndexBuffer.buffer.Get(), "Plant LOD CLAS per triangle OMM index");
  }

  ctx.hasPerTriMat = !ctx.clusterPerTriMatConcat.empty();
  if(ctx.hasPerTriMat)
  {
    NVDX12_CHECK(res.allocator->createBuffer(ctx.perTriMatBuffer, sizeof(uint32_t) * ctx.clusterPerTriMatConcat.size()));
    dx12::setDebugName(ctx.perTriMatBuffer.buffer.Get(), "Plant LOD CLAS per triangle material index");
  }

  NVDX12_CHECK(res.uploader->appendBuffer(ctx.positionBuffer, 0, std::span<const scene_shaderio::VertexPosition>(ctx.clusterPositions)));
  if(ctx.texcoordNormalBuffer)
    NVDX12_CHECK(res.uploader->appendBuffer(ctx.texcoordNormalBuffer, 0,
                                            std::span<const scene_shaderio::VertexTexcoordNormal>(ctx.clusterTexcoordNormals)));
  NVDX12_CHECK(res.uploader->appendBuffer(ctx.indexBuffer, 0, std::span<const uint8_t>(ctx.clusterIndices)));
  if(ctx.ommIndexBuffer)
    NVDX12_CHECK(res.uploader->appendBuffer(ctx.ommIndexBuffer, 0, std::span<const uint32_t>(ctx.clusterOmmIndicesConcat)));
  if(ctx.perTriMatBuffer)
    NVDX12_CHECK(res.uploader->appendBuffer(ctx.perTriMatBuffer, 0, std::span<const uint32_t>(ctx.clusterPerTriMatConcat)));
  res.finishUploads();
}

// Allocate the host-mapped per-cluster args buffer and fill its rows.
// `firstClusterId` is the global cluster ID at which this geometry's clusters
// start (i.e. outGeometryAddresses.size() before any push from this geometry);
// each cluster gets ClusterID = firstClusterId + c.
void fillTriangleClusterBuildInfos(Resources& res, TriangleClusterBuildContext& ctx, const ForestDx12& forestDx12, uint32_t firstClusterId)
{
  createHostArgsBuffer(res, ctx.buildArgsHost, ctx.buildArgsHost.value_size * ctx.meshlet_count, "Plant LOD CLAS build args");

  dx12::ClusterTriangleArgs* args = ctx.buildArgsHost.data();
  for(uint32_t c = 0; c < ctx.meshlet_count; ++c)
  {
    dx12::ClusterTriangleArgs& info = args[c];
    info                            = {};

    // Geometry index 0, opaque.
    info.BaseGeometryIndexAndFlags = D3D12_RTAS_CLUSTERED_GEOMETRY_FLAG_OPAQUE;
    info.ClusterID                 = firstClusterId + c;
    info.ClusterFlags              = D3D12_RTAS_CLUSTER_OPERATION_CLAS_FLAG_NONE;
    info.TriangleCount             = uint16_t(ctx.clusterTriangleCounts[c]);
    info.UniqueVertexIndexCount    = uint16_t(ctx.clusterVertexCounts[c]);
    info.IndexBufferStride         = 1;
    info.IndexBuffer               = ctx.indexBuffer.gpuAddressAt(ctx.clusterIndexOffsets[c]);
    info.VertexBufferStride        = uint16_t(sizeof(scene_shaderio::VertexPosition));
    info.VertexBuffer              = ctx.positionBuffer.gpuAddressAt(ctx.clusterVertexOffsets[c]);
    info.PositionTruncateBitCount  = 0;

    if(ctx.clusterNonOmmVertexCounts[c] < ctx.clusterVertexCounts[c])
    {
      assert(ctx.ommIndexBuffer && forestDx12.m_ommArray);

      info.OpacityMicromapIndexBufferStride = uint16_t(sizeof(uint32_t));
      info.OpacityMicromapIndexBuffer       = ctx.ommIndexBuffer.gpuAddressAt(ctx.clusterOmmIndexOffsets[c]);
      info.OpacityMicromapArray             = forestDx12.m_ommArray.gpuAddress;
    }
  }
}

// Populate ctx.inputs and allocate the scratch buffer plus the sizes /
// destination-address buffers used by the GET_SIZES and the
// EXPLICIT_DESTINATIONS dispatches.
void prepareInputInfoAndScratch(Resources& res, TriangleClusterBuildContext& ctx)
{
  const bool hasOmm = ctx.ommIndexBuffer.buffer != nullptr;

  ctx.ops.init(res.context);

  ctx.inputs      = {};
  ctx.inputs.type = dx12::ClusterOpType::eBuildClasFromTriangles;
  ctx.inputs.mode = dx12::ClusterOpMode::eExplicitDestinations;
  // ALLOW_DATA_ACCESS: the hit shaders read vertex positions from the CLAS
  // (TriangleObjectPositions), which the spec only permits when the operation
  // that built the CLAS set this flag.
  ctx.inputs.flags =
      D3D12_RTAS_OPERATION_FLAGS(D3D12_RTAS_OPERATION_FLAG_FAST_TRACE | D3D12_RTAS_OPERATION_FLAG_ALLOW_DATA_ACCESS
                                 | (hasOmm ? D3D12_RTAS_OPERATION_FLAG_ALLOW_OMM : D3D12_RTAS_OPERATION_FLAG_NONE));
  ctx.inputs.maxArgCount = uint32_t(ctx.meshlet_count);

  ctx.inputs.limits.MaxGeometryIndexValue                         = 0;
  ctx.inputs.limits.MaxUniqueGeometryIndexAndFlagsCountPerCluster = 1;
  ctx.inputs.limits.MaxTriangleCountPerCluster                    = ctx.maxClusterTriangleCount;
  ctx.inputs.limits.MaxUniqueVertexIndexCountPerCluster           = ctx.maxClusterVertexCount;
  ctx.inputs.limits.MaxTotalTriangleCount                         = uint32_t(ctx.totalTriangleCount);
  ctx.inputs.limits.MaxSumOfUniqueVertexIndexCounts               = uint32_t(ctx.totalVertexCount);
  ctx.inputs.limits.MaxOpacityMicromapIndicesPerCluster           = hasOmm ? ctx.maxClusterTriangleCount : 0;

  ctx.inputs.vertexFormat                = D3D12_VERTEX_FORMAT_FLOAT32_3;
  ctx.inputs.indexFormat                 = D3D12_INDEX_FORMAT_UINT8;
  ctx.inputs.opacityMicromapIndexFormat  = hasOmm ? D3D12_INDEX_FORMAT_UINT32 : D3D12_INDEX_FORMAT_NONE;
  ctx.inputs.minPositionTruncateBitCount = 0;

  // One scratch buffer serves both passes.
  dx12::ClusterOpInputs sizesInputs = ctx.inputs;
  sizesInputs.mode                  = dx12::ClusterOpMode::eGetSizes;
  const uint64_t scratchSize =
      std::max(ctx.ops.getBuildSizes(ctx.inputs).scratchSize, ctx.ops.getBuildSizes(sizesInputs).scratchSize);

  NVDX12_CHECK(res.allocator->createBuffer(ctx.scratchTemp, std::max<uint64_t>(scratchSize, 4096)));
  dx12::setDebugName(ctx.scratchTemp.buffer.Get(), "Plant LOD CLAS scratch");

  NVDX12_CHECK(res.allocator->createBuffer(ctx.buildSizesDevice, sizeof(uint64_t) * ctx.meshlet_count));
  dx12::setDebugName(ctx.buildSizesDevice.buffer.Get(), "Plant LOD CLAS sizes");
  NVDX12_CHECK(res.allocator->createBuffer(ctx.buildSizesReadback, sizeof(uint64_t) * ctx.meshlet_count,
                                           D3D12_RESOURCE_FLAG_NONE, dx12::MemoryUsage::eHostReadback));
  dx12::setDebugName(ctx.buildSizesReadback.buffer.Get(), "Plant LOD CLAS sizes readback");

  createHostArgsBuffer(res, ctx.buildAddressesHost, sizeof(uint64_t) * ctx.meshlet_count, "Plant LOD CLAS destinations");
}

// Issue the GET_SIZES dispatch and copy the result to the readback buffer.
// Fills ctx.buildSizesReadback.data()[c] with the exact per-cluster CLAS size
// required by the EXPLICIT_DESTINATIONS pass.
void runComputeSizesPass(Resources& res, TriangleClusterBuildContext& ctx)
{
  dx12::ClusterOpInputs sizesInputs = ctx.inputs;
  sizesInputs.mode                  = dx12::ClusterOpMode::eGetSizes;

  dx12::ClusterOpBatch batch{};
  batch.batchScratch     = ctx.scratchTemp.gpuAddress;
  batch.resultSizes      = ctx.buildSizesDevice.gpuAddress;
  batch.resultSizeStride = sizeof(uint64_t);
  batch.args             = ctx.buildArgsHost.gpuAddress;
  batch.argStride        = sizeof(dx12::ClusterTriangleArgs);

  dx12::ScopeCommandList cmd(*res.context);
  ctx.ops.cmdBuild(cmd, sizesInputs, batch);
  dx12::cmdMemoryBarrier(cmd);
  dx12::cmdCopyBuffer(cmd, ctx.buildSizesDevice, 0, ctx.buildSizesReadback, 0, ctx.buildSizesDevice.bufferSize);
}

// Append one scene_shaderio::Geometry row per cluster into outGeometryAddresses.
// Reads the per-cluster offsets/counts from ctx and the shader addresses for
// positions/texcoords/indices/perTriMat.
void publishGeometryAddresses(const TriangleClusterBuildContext& ctx, std::vector<scene_shaderio::Geometry>& outGeometryAddresses)
{
  for(uint32_t c = 0; c < ctx.meshlet_count; ++c)
  {
    scene_shaderio::Geometry addresses{};
    addresses.triangleCount     = ctx.clusterTriangleCounts[c];
    addresses.vertexCount       = ctx.clusterVertexCounts[c];
    addresses.numNonOMMVertices = ctx.clusterNonOmmVertexCounts[c];
    addresses.positions         = ctx.positionBuffer.addressAt(ctx.clusterVertexOffsets[c]);
    addresses.texcoordNormals =
        ctx.clusterNonOmmVertexCounts[c] ? ctx.texcoordNormalBuffer.addressAt(ctx.clusterTexcoordOffsets[c]) : 0;
    // Cluster geometries keep their 8-bit triangle indices; the hit shaders read
    // Geometry::triangles as uint8 when ClusterID() identifies a cluster hit.
    addresses.triangles = ctx.indexBuffer.addressAt(ctx.clusterIndexOffsets[c]);
    addresses.perTriangleMaterialIndex = ctx.hasPerTriMat ? ctx.perTriMatBuffer.addressAt(ctx.clusterPerTriMatOffsets[c]) : 0;

    outGeometryAddresses.push_back(addresses);
  }
}

// Sum the per-cluster sizes returned by GET_SIZES, allocate the persistent
// cluster output buffer, and fill ctx.buildAddressesHost with the per-cluster
// destination addresses (offsets within clustersBuffer, CLAS-aligned).
void allocateClusterOutputAndFillDestinations(Resources& res, TriangleClusterBuildContext& ctx)
{
  uint64_t sumClasSizes = 0;
  for(uint32_t c = 0; c < ctx.meshlet_count; ++c)
  {
    const uint64_t sz = ctx.buildSizesReadback.data()[c];
    assert(sz != 0);
    sumClasSizes += nvutils::align_up(uint64_t(sz), dx12::kClasAlignment);
  }

  createClusterStorageBuffer(res, ctx.clustersBuffer, sumClasSizes, "Plant LOD CLAS");

  uint64_t* dstAddrs = ctx.buildAddressesHost.data();
  uint64_t  offset   = 0;
  for(uint32_t c = 0; c < ctx.meshlet_count; ++c)
  {
    dstAddrs[c] = ctx.clustersBuffer.gpuAddress + offset;
    offset += nvutils::align_up(uint64_t(ctx.buildSizesReadback.data()[c]), dx12::kClasAlignment);
  }
}

// Issue the EXPLICIT_DESTINATIONS build dispatch. After this returns the
// cluster CLASes live at the addresses staged in ctx.buildAddressesHost.
void runExplicitDestinationsBuild(Resources& res, TriangleClusterBuildContext& ctx)
{
  dx12::ClusterOpBatch batch{};
  batch.batchScratch        = ctx.scratchTemp.gpuAddress;
  batch.resultAddresses     = ctx.buildAddressesHost.gpuAddress;
  batch.resultAddressStride = sizeof(uint64_t);
  batch.args                = ctx.buildArgsHost.gpuAddress;
  batch.argStride           = sizeof(dx12::ClusterTriangleArgs);

  dx12::ScopeCommandList cmd(*res.context);
  ctx.ops.cmdBuild(cmd, ctx.inputs, batch);
  // No trailing barrier: the ScopeCommandList submits and waits in its
  // destructor, so the build is complete before any later list is recorded.
}

// Hand the per-geometry buffers (texcoord/normal, OMM index, per-tri material,
// 8-bit triangles, and the persistent CLAS storage) over to
// forestDx12.m_elementGeometries[gi], which owns them from here on: the
// BufferTyped members are sliced into the plain dx12::Buffer fields of the
// GeometryBuffers row, and destroyTransientBuffers leaves them alone.
// Without position fetch (DXFOREST_NO_TRIFETCH) the hit shaders read
// Geometry::positions, so the position buffer is handed over as well.
void persistGeometryElement(ForestDx12& forestDx12, size_t gi, const TriangleClusterBuildContext& ctx)
{
  GeometryBuffers& element         = forestDx12.m_elementGeometries[gi];
  element.texcoordNormals          = ctx.texcoordNormalBuffer;
  element.perTriangleMaterialIndex = ctx.perTriMatBuffer;
  element.perTriangleOmmIndex      = ctx.ommIndexBuffer;
  element.triangles                = ctx.indexBuffer;
  element.clusters                 = ctx.clustersBuffer;
  if(forestNoTrifetchEnv())
    element.positions = ctx.positionBuffer;
  element.name = "Plant LOD CLAS";
}

// Append a calibration sample to `samples` if the geometry has any OMM
// triangles. Skipped for non-OMM-only geometries since the regression
// targets OMM cost. Reads the persisted element so that buffer sizes line
// up with how downstream code measures memory.
void collectRegressionSample(const forestgen::PlantElementGeometry& geom, const GeometryBuffers& element, std::vector<RegressionSample>& samples)
{
  uint64_t   ommTriCount   = 0;
  const bool hasOmmIndices = !geom.ommIndices.empty();
  if(hasOmmIndices)
  {
    for(uint32_t ommIdx : geom.ommIndices)
    {
      if(ommIdx != uint32_t(D3D12_RAYTRACING_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_OPAQUE))
        ++ommTriCount;
    }
  }
  const uint64_t triCount          = geom.triangles.size();
  const uint64_t nonOmmTriCount    = triCount - ommTriCount;
  const uint64_t nonOmmVertexCount = geom.numNonOMMVertices;
  const uint64_t ommVertexCount = geom.vertices.size() > nonOmmVertexCount ? (geom.vertices.size() - nonOmmVertexCount) : 0;

  const uint64_t totalBytes = element.triangles.bufferSize + element.texcoordNormals.bufferSize
                              + element.perTriangleOmmIndex.bufferSize + element.perTriangleMaterialIndex.bufferSize
                              + element.clusters.bufferSize;

  if(ommTriCount != 0)
  {
    samples.push_back(RegressionSample{
        double(ommTriCount),
        double(nonOmmTriCount),
        double(nonOmmVertexCount),
        double(ommVertexCount),
        double(totalBytes),
    });
  }
}

// Free temporary buffers that were not handed off to ForestDx12's element row.
// With position fetch, positionBuffer is also freed here: it only backs the
// build, and the hit shaders fetch positions from the CLAS instead of the
// published Geometry::positions address.
void destroyTransientBuffers(Resources& res, TriangleClusterBuildContext& ctx)
{
  res.allocator->destroyBuffer(ctx.scratchTemp);
  res.allocator->destroyBuffer(ctx.buildArgsHost);
  res.allocator->destroyBuffer(ctx.buildSizesDevice);
  res.allocator->destroyBuffer(ctx.buildSizesReadback);
  res.allocator->destroyBuffer(ctx.buildAddressesHost);
  if(!forestNoTrifetchEnv())
    res.allocator->destroyBuffer(ctx.positionBuffer);
}

// Calibration-only logger: prints the average triangles per cluster and
// fits a linear-regression model of total element bytes against per-OMM
// /non-OMM triangle/vertex counts. Compiled out by default; define
// DXFOREST_ENABLE_TRIANGLE_CLUSTER_REGRESSION_LOG (see docs/REFERENCE.md) to enable.
// Used to derive the per-cluster memory-cost coefficients reported in the
// paper. Not part of the build/runtime path.
void logTriangleClusterRegression([[maybe_unused]] uint64_t                             totalClustersAll,
                                  [[maybe_unused]] uint64_t                             totalTrianglesAllClusters,
                                  [[maybe_unused]] const std::vector<RegressionSample>& regressionSamples)
{
#ifdef DXFOREST_ENABLE_TRIANGLE_CLUSTER_REGRESSION_LOG
  if(totalClustersAll > 0)
  {
    const double avgTrianglesPerCluster = double(totalTrianglesAllClusters) / double(totalClustersAll);
    LOGI("Average triangles per cluster: %.6f (clusters=%llu, triangles=%llu)\n", avgTrianglesPerCluster,
         (uint64_t)totalClustersAll, (uint64_t)totalTrianglesAllClusters);
  }

  // totalElementBytes ~ a * ommTriangles + b * nonOmmTriangles + c * nonOmmVertices + d * ommVertices + e
  if(regressionSamples.size() >= 3)
  {
    const int32_t   N = int32_t(regressionSamples.size());
    Eigen::MatrixXd X(N, 5);
    Eigen::VectorXd y(N);
    for(int32_t i = 0; i < N; ++i)
    {
      const RegressionSample& s = regressionSamples[size_t(i)];
      X(i, 0)                   = s.ommTriangles;
      X(i, 1)                   = s.nonOmmTriangles;
      X(i, 2)                   = s.nonOmmVertices;
      X(i, 3)                   = s.ommVertices;
      X(i, 4)                   = 1.0;
      y(i)                      = s.totalElementBytes;
    }

    const Eigen::VectorXd beta = X.colPivHouseholderQr().solve(y);
    const double          a    = beta[0];
    const double          b    = beta[1];
    const double          c    = beta[2];
    const double          d    = beta[3];
    const double          e    = beta[4];

    const Eigen::VectorXd yhat  = X * beta;
    const double          yMean = y.mean();
    const double          ssTot = (y.array() - yMean).matrix().squaredNorm();
    const double          ssRes = (y - yhat).squaredNorm();
    const double          r2    = ssTot > 0.0 ? (1.0 - ssRes / ssTot) : 1.0;

    LOGI(
        "Cluster Element buffer memory regression (bytes): y = a*ommTris + b*nonOmmTris + c*nonOmmVerts + d*ommVerts + e\n"
        "  a = %.6f, b = %.6f, c = %.6f, d = %.6f, e = %.6f, R^2 = %.6f, N = %u\n",
        a, b, c, d, e, r2, (uint32_t)regressionSamples.size());
  }
#endif  // DXFOREST_ENABLE_TRIANGLE_CLUSTER_REGRESSION_LOG
}

// Process one geometry end-to-end: skip-check, set up context, run every
// triangle-cluster build phase in order, and fold the per-geometry totals
// back into the running accumulators / regression samples.
// Returns true iff the geometry produced clusters (false on skip / 0 meshlets).
bool buildClustersForGeometry(Resources&                             res,
                              ForestDx12&                            forestDx12,
                              size_t                                 gi,
                              uint32_t                               baseMaterialIndex,
                              std::vector<scene_shaderio::Geometry>& outGeometryAddresses,
                              std::vector<uint64_t>&                 outClusterAddrs,
                              uint64_t&                              totalClustersAll,
                              uint64_t&                              totalTrianglesAllClusters,
                              std::vector<RegressionSample>&         regressionSamples)
{
  const forestgen::PlantElementGeometry& geom = forestDx12.m_forest->geometries[gi];

  if(geom.geometryKind != forestgen::eGeometryCluster)
    return false;
  if(geom.triangles.empty() || geom.vertices.empty())
    return false;

  TriangleClusterBuildContext ctx{};
  ctx.geom = &geom;

  buildTriToIndex(geom, ctx.triToIndex);
  if(!generateMeshlets(ctx))
    return false;

  totalClustersAll += ctx.meshlet_count;
  for(size_t mi = 0; mi < ctx.meshlet_count; ++mi)
    totalTrianglesAllClusters += uint64_t(ctx.meshlets[mi].triangle_count);

  buildClusterCpuArrays(ctx, baseMaterialIndex);
  uploadClusterBuffers(res, ctx);

  const uint32_t firstClusterId = uint32_t(outGeometryAddresses.size());
  fillTriangleClusterBuildInfos(res, ctx, forestDx12, firstClusterId);
  prepareInputInfoAndScratch(res, ctx);
  runComputeSizesPass(res, ctx);

  publishGeometryAddresses(ctx, outGeometryAddresses);

  allocateClusterOutputAndFillDestinations(res, ctx);
  runExplicitDestinationsBuild(res, ctx);
  // The per-cluster CLAS destination addresses are host-authored in
  // ctx.buildAddressesHost and only *consumed* by the EXPLICIT_DESTINATIONS
  // build (it writes CLAS data at those addresses but never changes the address
  // values), so read them straight from the host buffer instead of
  // round-tripping a device copy back over the bus with a blocking submit+wait.
  outClusterAddrs.assign(ctx.buildAddressesHost.data(), ctx.buildAddressesHost.data() + ctx.meshlet_count);

  persistGeometryElement(forestDx12, gi, ctx);
  collectRegressionSample(geom, forestDx12.m_elementGeometries[gi], regressionSamples);

  destroyTransientBuffers(res, ctx);
  return true;
}

}  // anonymous namespace

void buildGeometryTriangleClusters(Resources&                             res,
                                   ForestDx12&                            forestDx12,
                                   std::vector<scene_shaderio::Geometry>& outGeometryAddresses,
                                   std::vector<std::vector<uint64_t>>&    outClusterAddresses,
                                   uint32_t                               baseMaterialIndex)
{
  forestgen::Forest& forest = *forestDx12.m_forest;

  outClusterAddresses.clear();
  outClusterAddresses.resize(forest.geometries.size());

  // DXFOREST_NO_CLUSTERS=1 keeps the cluster geometries out of the build (diagnostic).
  static const bool noClustersEnv = app_common::envFlagSet("DXFOREST_NO_CLUSTERS");
  if(!res.context->hasClustersAndPtlas() || noClustersEnv)
  {
    size_t clusterGeometryCount = 0;
    for(const forestgen::PlantElementGeometry& geom : forest.geometries)
    {
      if(geom.geometryKind == forestgen::eGeometryCluster || geom.geometryKind == forestgen::eGeometryMergedCluster)
        ++clusterGeometryCount;
    }
    if(clusterGeometryCount != 0)
    {
      LOGW("%s: skipping %zu cluster / merged-cluster geometries; their instances stay inactive and the forest renders its regular BLAS geometries only\n",
           noClustersEnv ? "DXFOREST_NO_CLUSTERS set" : "cluster acceleration structures unavailable", clusterGeometryCount);
    }
    return;
  }

  // The CLAS build runs one geometry at a time, with three submit-and-waits per
  // geometry (uploads, size pass, explicit-destination build).

  // Running sums to compute average triangles per cluster (meshlet)
  uint64_t totalTrianglesAllClusters = 0;
  uint64_t totalClustersAll          = 0;

  std::vector<RegressionSample> regressionSamples;
  regressionSamples.reserve(forest.geometries.size());

  for(size_t gi = 0; gi < forest.geometries.size(); ++gi)
  {
    buildClustersForGeometry(res, forestDx12, gi, baseMaterialIndex, outGeometryAddresses, outClusterAddresses[gi],
                             totalClustersAll, totalTrianglesAllClusters, regressionSamples);
  }

  logTriangleClusterRegression(totalClustersAll, totalTrianglesAllClusters, regressionSamples);
}

namespace {

// Per-BLAS preparation record: maps a merged-cluster geometry to its slice
// within the concatenated cluster-reference array.
struct BlasPrep
{
  uint32_t geometryIndex;
  uint32_t refCount;
  uint32_t refsOffset;  // offset in concatenated references array (in elements, not bytes)
};

// Cross-phase scratch state for buildGeometryClusterBlas; lives for one
// batched cluster-BLAS build.
struct ClusterBlasBuildContext
{
  // ---- collected inputs ----
  std::vector<BlasPrep> blasList;
  std::vector<uint64_t> allReferences;  // concatenated per-BLAS references
  uint32_t              maxRefsPerBlas = 0;
  uint32_t              sumRefsAll     = 0;
  uint32_t              blasCount      = 0;

  // ---- device / host-mapped buffers ----
  dx12::Buffer                             allRefsDevice;
  dx12::BufferTyped<dx12::ClusterBlasArgs> buildArgsHost;  // one BUILD_BLAS_FROM_CLAS record per merged geometry
  dx12::Buffer                             scratchTemp;
  dx12::BufferTyped<uint64_t>              sizesDevice;       // GET_SIZES output (UINT64 per BLAS)
  dx12::BufferTyped<uint64_t>              sizesReadback;     // host copy of sizesDevice
  dx12::BufferTyped<uint64_t>              dstAddressesHost;  // explicit CBLAS destinations

  // Shared by the GET_SIZES and the EXPLICIT_DESTINATIONS pass.
  dx12::ClusterOperations ops;
  dx12::ClusterOpInputs   inputs{};
};

// Scan forest.geometries for merged-cluster geometries, concatenate their
// cluster-reference addresses into ctx.allReferences, and record each as a
// BlasPrep. Returns true iff at least one BLAS will be built.
bool gatherClusterBlasInputs(const forestgen::Forest&                  forest,
                             const std::vector<std::vector<uint64_t>>& clusterAddressesPerGeometry,
                             ClusterBlasBuildContext&                  ctx)
{
  ctx.blasList.reserve(forest.geometries.size());
  ctx.allReferences.reserve(1 << 20);

  for(uint32_t gi = 0; gi < forest.geometries.size(); ++gi)
  {
    const forestgen::PlantElementGeometry& geom = forest.geometries[gi];
    if(geom.geometryKind != forestgen::eGeometryMergedCluster)
      continue;

    std::vector<uint64_t> references;
    for(uint32_t clusterGeomIndex : geom.clusters)
    {
      if(clusterGeomIndex >= clusterAddressesPerGeometry.size())
        continue;
      const std::vector<uint64_t>& addrs = clusterAddressesPerGeometry[clusterGeomIndex];
      references.insert(references.end(), addrs.begin(), addrs.end());
    }

    if(references.empty())
      continue;

    BlasPrep prep{};
    prep.geometryIndex = gi;
    prep.refCount      = uint32_t(references.size());
    prep.refsOffset    = uint32_t(ctx.allReferences.size());
    ctx.allReferences.insert(ctx.allReferences.end(), references.begin(), references.end());

    ctx.maxRefsPerBlas = std::max(ctx.maxRefsPerBlas, prep.refCount);
    ctx.sumRefsAll += prep.refCount;

    ctx.blasList.push_back(prep);
  }

  ctx.blasCount = uint32_t(ctx.blasList.size());
  return ctx.blasCount != 0;
}

// Upload the concatenated cluster-reference addresses into a single device
// buffer (ctx.allRefsDevice). No-op if the reference list happens to be empty
// (defensive -- gatherClusterBlasInputs guarantees non-empty when blasCount>0).
void uploadClusterBlasReferences(Resources& res, ClusterBlasBuildContext& ctx)
{
  if(ctx.allReferences.empty())
    return;

  NVDX12_CHECK(res.allocator->createBuffer(ctx.allRefsDevice, sizeof(uint64_t) * ctx.allReferences.size()));
  dx12::setDebugName(ctx.allRefsDevice.buffer.Get(), "Forest cluster BLAS references");
  NVDX12_CHECK(res.uploader->appendBuffer(ctx.allRefsDevice, 0, std::span<const uint64_t>(ctx.allReferences)));
  res.finishUploads();
}

// Allocate the host-mapped per-BLAS args buffer and fill its rows.
// Each row points at its slice within ctx.allRefsDevice.
void fillClusterBlasBuildInfos(Resources& res, ClusterBlasBuildContext& ctx)
{
  createHostArgsBuffer(res, ctx.buildArgsHost, sizeof(dx12::ClusterBlasArgs) * ctx.blasCount, "Forest cluster BLAS build args");

  dx12::ClusterBlasArgs* infos = ctx.buildArgsHost.data();
  for(uint32_t i = 0; i < ctx.blasCount; ++i)
  {
    infos[i]                   = {};
    infos[i].ClasAddressCount  = ctx.blasList[i].refCount;
    infos[i].ClasAddressStride = sizeof(uint64_t);
    infos[i].ClasAddressArray  = ctx.allRefsDevice.gpuAddress + sizeof(uint64_t) * ctx.blasList[i].refsOffset;
  }
}

// Populate ctx.inputs and allocate the scratch buffer used by both the
// GET_SIZES and EXPLICIT_DESTINATIONS dispatches.
void prepareClusterBlasInputs(Resources& res, ClusterBlasBuildContext& ctx)
{
  ctx.ops.init(res.context);

  ctx.inputs                    = {};
  ctx.inputs.type               = dx12::ClusterOpType::eBuildBlasFromClas;
  ctx.inputs.mode               = dx12::ClusterOpMode::eExplicitDestinations;
  ctx.inputs.flags              = D3D12_RTAS_OPERATION_FLAG_FAST_TRACE;
  ctx.inputs.maxArgCount        = ctx.blasCount;
  ctx.inputs.maxTotalClasCount  = ctx.sumRefsAll;
  ctx.inputs.maxClasCountPerArg = ctx.maxRefsPerBlas;

  // One scratch buffer serves both passes.
  dx12::ClusterOpInputs sizesInputs = ctx.inputs;
  sizesInputs.mode                  = dx12::ClusterOpMode::eGetSizes;
  const uint64_t scratchSize =
      std::max(ctx.ops.getBuildSizes(ctx.inputs).scratchSize, ctx.ops.getBuildSizes(sizesInputs).scratchSize);

  NVDX12_CHECK(res.allocator->createBuffer(ctx.scratchTemp, std::max<uint64_t>(scratchSize, 4096)));
  dx12::setDebugName(ctx.scratchTemp.buffer.Get(), "Forest cluster BLAS scratch");
}

// Allocate ctx.sizesDevice / ctx.sizesReadback and issue the GET_SIZES
// dispatch. Fills ctx.sizesReadback.data()[i] with the exact per-BLAS CBLAS
// size required by the EXPLICIT_DESTINATIONS pass.
void runClusterBlasComputeSizesPass(Resources& res, ClusterBlasBuildContext& ctx)
{
  NVDX12_CHECK(res.allocator->createBuffer(ctx.sizesDevice, sizeof(uint64_t) * ctx.blasCount));
  dx12::setDebugName(ctx.sizesDevice.buffer.Get(), "Forest cluster BLAS sizes");
  NVDX12_CHECK(res.allocator->createBuffer(ctx.sizesReadback, sizeof(uint64_t) * ctx.blasCount,
                                           D3D12_RESOURCE_FLAG_NONE, dx12::MemoryUsage::eHostReadback));
  dx12::setDebugName(ctx.sizesReadback.buffer.Get(), "Forest cluster BLAS sizes readback");

  dx12::ClusterOpInputs sizesInputs = ctx.inputs;
  sizesInputs.mode                  = dx12::ClusterOpMode::eGetSizes;

  dx12::ClusterOpBatch batch{};
  batch.batchScratch     = ctx.scratchTemp.gpuAddress;
  batch.resultSizes      = ctx.sizesDevice.gpuAddress;
  batch.resultSizeStride = sizeof(uint64_t);
  batch.args             = ctx.buildArgsHost.gpuAddress;
  batch.argStride        = sizeof(dx12::ClusterBlasArgs);

  dx12::ScopeCommandList cmd(*res.context);
  ctx.ops.cmdBuild(cmd, sizesInputs, batch);
  dx12::cmdMemoryBarrier(cmd);
  dx12::cmdCopyBuffer(cmd, ctx.sizesDevice, 0, ctx.sizesReadback, 0, ctx.sizesDevice.bufferSize);
}

// Sum the per-BLAS sizes returned by GET_SIZES, release any previous
// cluster-BLAS buffer, and (re)allocate forestDx12.m_clusterBlasData. The new
// buffer is tracked in res.memoryTracker.
void allocateClusterBlasOutput(Resources& res, ForestDx12& forestDx12, ClusterBlasBuildContext& ctx)
{
  uint64_t totalSize = 0;
  for(uint32_t i = 0; i < ctx.blasCount; ++i)
  {
    const uint64_t sz = ctx.sizesReadback.data()[i];
    assert(sz != 0);
    totalSize += nvutils::align_up(uint64_t(sz), dx12::kClusterBlasAlignment);
  }

  if(forestDx12.m_clusterBlasData)
  {
    res.memoryTracker.removeResource("Forest cluster BLAS data");
    res.allocator->destroyBuffer(forestDx12.m_clusterBlasData);
    forestDx12.m_clusterBlasData = {};
  }

  createClusterStorageBuffer(res, forestDx12.m_clusterBlasData, totalSize, "Forest cluster BLAS data");
  res.memoryTracker.addResource("Forest cluster BLAS data", {MemoryTracker::eDeviceBuffer, totalSize});
}

// Allocate ctx.dstAddressesHost and fill it with per-BLAS destination
// addresses inside forestDx12.m_clusterBlasData.
void fillClusterBlasDestinations(Resources& res, const ForestDx12& forestDx12, ClusterBlasBuildContext& ctx)
{
  createHostArgsBuffer(res, ctx.dstAddressesHost, sizeof(uint64_t) * ctx.blasCount, "Forest cluster BLAS destinations");

  uint64_t offset = 0;
  for(uint32_t i = 0; i < ctx.blasCount; ++i)
  {
    ctx.dstAddressesHost.data()[i] = forestDx12.m_clusterBlasData.gpuAddress + offset;
    offset += nvutils::align_up(uint64_t(ctx.sizesReadback.data()[i]), dx12::kClusterBlasAlignment);
  }
}

// Issue the EXPLICIT_DESTINATIONS build dispatch.
void runClusterBlasExplicitDestinationsBuild(Resources& res, ClusterBlasBuildContext& ctx)
{
  dx12::ClusterOpBatch batch{};
  batch.batchScratch        = ctx.scratchTemp.gpuAddress;
  batch.resultAddresses     = ctx.dstAddressesHost.gpuAddress;
  batch.resultAddressStride = sizeof(uint64_t);
  batch.args                = ctx.buildArgsHost.gpuAddress;
  batch.argStride           = sizeof(dx12::ClusterBlasArgs);

  dx12::ScopeCommandList cmd(*res.context);
  ctx.ops.cmdBuild(cmd, ctx.inputs, batch);
  // No trailing barrier: the ScopeCommandList submits and waits in its
  // destructor, so the build is complete before any later list is recorded.
}

// Publish the per-geometry CBLAS addresses into forestDx12.m_elementAccelerationStructures.
// The single m_clusterBlasData buffer owns the storage for all CBLASes; the
// entries carry the GPU virtual address only, so compaction and teardown skip them.
void publishClusterBlasAddresses(ForestDx12& forestDx12, const ClusterBlasBuildContext& ctx)
{
  for(uint32_t i = 0; i < ctx.blasCount; ++i)
  {
    const uint32_t gi                                                   = ctx.blasList[i].geometryIndex;
    const uint64_t da                                                   = ctx.dstAddressesHost.data()[i];
    forestDx12.m_elementAccelerationStructures[gi].original.gpuAddress  = da;
    forestDx12.m_elementAccelerationStructures[gi].compacted.gpuAddress = da;
  }
}

// Calibration-only logger: fits a linear-regression model of CBLAS size
// against cluster count. Compiled out by default; define
// DXFOREST_ENABLE_CLUSTER_BLAS_SIZE_REGRESSION_LOG (see docs/REFERENCE.md) to enable.
// Used to reproduce the per-cluster CBLAS-cost numbers in the paper. Not
// part of the build/runtime path.
void logClusterBlasSizeRegression([[maybe_unused]] const ClusterBlasBuildContext& ctx)
{
#ifdef DXFOREST_ENABLE_CLUSTER_BLAS_SIZE_REGRESSION_LOG
  // blas_size = c0 * cluster_count + c1
  if(ctx.blasCount >= 1)
  {
    Eigen::MatrixXd X(ctx.blasCount, 2);
    Eigen::VectorXd y(ctx.blasCount);
    for(uint32_t i = 0; i < ctx.blasCount; ++i)
    {
      X(i, 0) = double(ctx.blasList[i].refCount);
      X(i, 1) = 1.0;
      y(i)    = double(ctx.sizesReadback.data()[i]);
    }

    const Eigen::Vector2d beta = X.colPivHouseholderQr().solve(y);
    const double          c0   = beta[0];
    const double          c1   = beta[1];

    LOGI("Cluster BLAS size regression: CBLAS size = %.6f * Cluster count + %.6f\n", c0, c1);
  }
#endif  // DXFOREST_ENABLE_CLUSTER_BLAS_SIZE_REGRESSION_LOG
}

// Free all temporary buffers allocated for the batched build. The persistent
// forestDx12.m_clusterBlasData is intentionally *not* freed here.
void destroyClusterBlasTransients(Resources& res, ClusterBlasBuildContext& ctx)
{
  res.allocator->destroyBuffer(ctx.allRefsDevice);
  res.allocator->destroyBuffer(ctx.dstAddressesHost);
  res.allocator->destroyBuffer(ctx.sizesDevice);
  res.allocator->destroyBuffer(ctx.sizesReadback);
  res.allocator->destroyBuffer(ctx.buildArgsHost);
  res.allocator->destroyBuffer(ctx.scratchTemp);
}

}  // anonymous namespace

void buildGeometryClusterBlas(Resources& res, ForestDx12& forestDx12, const std::vector<std::vector<uint64_t>>& clusterAddressesPerGeometry)
{
  // Build all CBLAS for all merged-cluster geometries in one indirect call:
  // 1) Gather per-BLAS cluster references into a single concatenated array.
  // 2) GET_SIZES to get exact per-BLAS sizes.
  // 3) Allocate one big output buffer and fill the destination address array.
  // 4) EXPLICIT_DESTINATIONS to produce all BLAS into the single buffer.

  // Without cluster support no CLAS was built, so there is nothing to reference.
  if(!res.context->hasClustersAndPtlas())
    return;

  ClusterBlasBuildContext ctx{};
  if(!gatherClusterBlasInputs(*forestDx12.m_forest, clusterAddressesPerGeometry, ctx))
    return;

  uploadClusterBlasReferences(res, ctx);
  fillClusterBlasBuildInfos(res, ctx);
  prepareClusterBlasInputs(res, ctx);
  runClusterBlasComputeSizesPass(res, ctx);
  allocateClusterBlasOutput(res, forestDx12, ctx);
  fillClusterBlasDestinations(res, forestDx12, ctx);
  runClusterBlasExplicitDestinationsBuild(res, ctx);
  publishClusterBlasAddresses(forestDx12, ctx);
  logClusterBlasSizeRegression(ctx);

  destroyClusterBlasTransients(res, ctx);
}
