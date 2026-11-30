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

// nvdx12::AccelerationStructureBuilder / AccelerationStructureHelper:
// - the builder builds kBlasCount BLAS (one not compactable) with a scratch
//   buffer of about two BLAS and a small size budget, so cmdCreateBlas needs
//   several calls and each call several scratch sub-batches; every batch is
//   compacted and the sizes are checked;
// - the helper builds a TLAS over them, refits it with moved instances and
//   rebuilds it with fewer instances;
// - the helper builds its own compacted BLAS set with tiny budgets and a TLAS.
// After every TLAS step an inline RayQuery compute shader traces two rays per
// instance slot (one through the triangle grid of the instance, one through
// the gap next to it) and the reported instance IDs are checked.

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <nvdx12/acceleration_structures.hpp>
#include <nvdx12/frame_uploader.hpp>

#include "dx12/dx12_commands.hpp"
#include "dx12/dx12_pipelines.hpp"
#include "dx12/dx12_shaders.hpp"
#include "dx12_backend_test_ports.hpp"

namespace {

// Two rays per instance slot i, from z = 0 along +z: ray 2i at
// x = 2i + 0.5 and ray 2i + 1 at x = 2i + 1.5, both at y = 0.5. Each writes
// the hit instance ID + 1, or 0 on a miss.
const char* kRayQueryShader = R"hlsl(
#include <nvdx12/shaders/bindless.h>
struct RayQueryArgs
{
  uint64_t tlas;
  uint64_t outAddress;
  uint     count;
  uint     pad;
};
PUSH_DATA(RayQueryArgs, args);
[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  if(dtid.x >= args.count)
    return;
  RayDesc ray;
  ray.Origin    = float3(float(dtid.x / 2u) * 2.0 + ((dtid.x & 1u) != 0u ? 1.5 : 0.5), 0.5, 0.0);
  ray.Direction = float3(0.0, 0.0, 1.0);
  ray.TMin      = 0.0;
  ray.TMax      = 10.0;
  RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
  query.TraceRayInline(ADDR_TLAS(args.tlas), RAY_FLAG_NONE, 0xFF, ray);
  query.Proceed();
  uint result = 0u;
  if(query.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    result = query.CommittedInstanceID() + 1u;
  addrStore<uint>(args.outAddress, dtid.x, result);
}
)hlsl";

struct RayQueryArgs
{
  uint64_t tlas;
  uint64_t outAddress;
  uint32_t count;
  uint32_t pad;
};

constexpr uint32_t kBlasCount      = 8;
constexpr uint32_t kRayCount       = 2 * kBlasCount;
constexpr uint32_t kNotCompactable = 3;  // BLAS built without ALLOW_COMPACTION

// Grid of g x g cells (two triangles each) over the unit square at z = 0, g = 4 (i + 1).
uint32_t gridCells(uint32_t blas)
{
  return 4 * (blas + 1);
}

uint32_t gridVertexCount(uint32_t blas)
{
  return gridCells(blas) * gridCells(blas) * 6;
}

void writeGrid(uint32_t blas, float* out)
{
  const uint32_t g = gridCells(blas);
  const float    s = 1.0f / float(g);
  for(uint32_t y = 0; y < g; y++)
  {
    for(uint32_t x = 0; x < g; x++)
    {
      const float x0 = x * s, x1 = (x + 1) * s, y0 = y * s, y1 = (y + 1) * s;
      const float tri[18] = {x0, y0, 0, x1, y0, 0, x1, y1, 0, x0, y0, 0, x1, y1, 0, x0, y1, 0};
      memcpy(out, tri, sizeof(tri));
      out += 18;
    }
  }
}

// Instance `id` of `blas`, translated to x = 2 * slot + shiftX, z = 1.
D3D12_RAYTRACING_INSTANCE_DESC makeInstance(uint32_t id, uint32_t slot, float shiftX, D3D12_GPU_VIRTUAL_ADDRESS blas)
{
  D3D12_RAYTRACING_INSTANCE_DESC instance{};
  glm::mat4                      transform(1.0f);
  transform[3] = glm::vec4(2.0f * float(slot) + shiftX, 0.0f, 1.0f, 1.0f);
  nvdx12::toTransformMatrix(transform, instance.Transform);
  instance.InstanceID            = id;
  instance.InstanceMask          = 0xFF;
  instance.AccelerationStructure = blas;
  return instance;
}

struct Tracer
{
  const PortTestEnv&                env;
  dx12::ComPtr<ID3D12PipelineState> pso;
  dx12::Buffer                      out, readback;

  // Traces the kRayCount rays against `tlas` and returns the results.
  std::vector<uint32_t> trace(const nvdx12::AccelerationStructure& tlas)
  {
    {
      dx12::ScopeCommandList cmd(env.ctx);
      env.heap.cmdBind(cmd);
      cmd.get()->SetPipelineState(pso.Get());
      const RayQueryArgs args{tlas.shaderHandle(), out.address, kRayCount, 0};
      env.ctx.cmdPushData(cmd, &args, sizeof(args));
      cmd.get()->Dispatch(1, 1, 1);
      dx12::cmdMemoryBarrier(cmd);
      dx12::cmdCopyBuffer(cmd, out, 0, readback, 0, kRayCount * sizeof(uint32_t));
    }
    std::vector<uint32_t> results(kRayCount);
    memcpy(results.data(), readback.mapping, kRayCount * sizeof(uint32_t));
    return results;
  }

  // `expected[r]` is the instance ID + 1 ray r must hit, 0 for a miss.
  bool traceMatches(const nvdx12::AccelerationStructure& tlas, const std::vector<uint32_t>& expected, const char* what)
  {
    const std::vector<uint32_t> results = trace(tlas);
    if(results == expected)
      return true;
    printf("  %s: ray results", what);
    for(uint32_t r = 0; r < kRayCount; r++)
      printf(" %u(%u)", results[r], expected[r]);
    printf("  [got(expected)]\n");
    return false;
  }
};

// Expected results with instances for slots [0, count) of instance ID = slot,
// shifted by 0 (even rays hit) or 1 (odd rays hit).
std::vector<uint32_t> expectedHits(uint32_t count, bool shifted)
{
  std::vector<uint32_t> expected(kRayCount, 0);
  for(uint32_t slot = 0; slot < count; slot++)
    expected[2 * slot + (shifted ? 1 : 0)] = slot + 1;
  return expected;
}

}  // namespace

void runAccelerationStructureBuilderTests(const PortTestEnv& env)
{
  dx12::Context&           ctx   = env.ctx;
  dx12::ResourceAllocator& alloc = env.alloc;
  auto                     check = env.check;

  // ---- Inline RayQuery pipeline and result buffers -------------------------------
  Tracer tracer{env};
  {
    dx12::ShaderCompiler compiler;
    if(SUCCEEDED(compiler.init()))
    {
      compiler.addSearchPath(DXFOREST_NVPRO_CORE2_DIR);  // <nvdx12/shaders/bindless.h>
      dx12::ShaderBlob blob = compiler.compileSource(kRayQueryShader, "accel_builder_rayquery.hlsl", "cs_6_6", "main");
      if(!blob.valid())
        printf("%s\n", blob.errors.c_str());
      if(blob.valid())
        tracer.pso = dx12::createComputePipeline(ctx, blob, "accel builder ray query");
      compiler.deinit();
    }
  }
  check(tracer.pso != nullptr, "AccelerationStructureBuilder: ray query compute pipeline");
  if(!tracer.pso)
    return;
  check(SUCCEEDED(alloc.createBuffer(tracer.out, kRayCount * sizeof(uint32_t))) && tracer.out.address != 0,
        "AccelerationStructureBuilder: ray results buffer");
  check(SUCCEEDED(alloc.createBuffer(tracer.readback, kRayCount * sizeof(uint32_t), D3D12_RESOURCE_FLAG_NONE,
                                     dx12::MemoryUsage::eHostReadback)),
        "AccelerationStructureBuilder: ray results readback");

  // ---- Geometry: one grid per BLAS in a host-visible vertex buffer ---------------
  std::vector<uint64_t> vertexOffsets(kBlasCount);
  uint64_t              vertexBytes = 0;
  for(uint32_t i = 0; i < kBlasCount; i++)
  {
    vertexOffsets[i] = vertexBytes;
    vertexBytes += uint64_t(gridVertexCount(i)) * 3 * sizeof(float);
  }
  dx12::Buffer vertices;
  check(SUCCEEDED(alloc.createBuffer(vertices, vertexBytes, D3D12_RESOURCE_FLAG_NONE, dx12::MemoryUsage::eHostUpload)),
        "AccelerationStructureBuilder: vertex buffer");
  std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> geometries(kBlasCount);
  for(uint32_t i = 0; i < kBlasCount; i++)
  {
    writeGrid(i, reinterpret_cast<float*>(vertices.mapping + vertexOffsets[i]));
    geometries[i] = nvdx12::makeTriangleGeometry(vertices.gpuAddressAt(vertexOffsets[i]), 3 * sizeof(float), gridVertexCount(i),
                                                 0, DXGI_FORMAT_UNKNOWN, 0, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE);
  }

  constexpr D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS kCompactFlags =
      D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE
      | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION;

  nvdx12::QueueInfo queueInfo{.familyIndex = D3D12_COMMAND_LIST_TYPE_DIRECT, .queueIndex = 0, .queue = ctx.queue()};
  // The helper records its instance uploads into its own command lists and
  // waits for them; the staging is released after each helper section.
  nvdx12::FrameUploader uploader;
  check(SUCCEEDED(uploader.init({.allocator = &alloc, .debugName = "accel builder test uploads"})), "FrameUploader::init");

  // ---- AccelerationStructureBuilder: batched builds and compaction ---------------
  std::vector<nvdx12::AccelerationStructureBuildData> buildData(kBlasCount);
  std::vector<uint64_t>                               originalSizes(kBlasCount);
  uint64_t                                            totalSize = 0;
  for(uint32_t i = 0; i < kBlasCount; i++)
  {
    buildData[i].addGeometry(geometries[i]);
    buildData[i].finalizeGeometry(ctx.device(), i == kNotCompactable ? D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE :
                                                                       kCompactFlags);
    originalSizes[i] = buildData[i].sizeInfo.ResultDataMaxSizeInBytes;
    totalSize += originalSizes[i];
  }
  std::vector<nvdx12::AccelerationStructure> blasAccel(kBlasCount);

  nvdx12::AccelerationStructureBuilder builder;
  builder.init(&alloc);
  check(builder.getScratchAlignment() == nvdx12::kScratchAlignment, "AccelerationStructureBuilder::getScratchAlignment");

  // A scratch budget of about two of the largest BLAS forces several sub-batches.
  uint64_t maxScratch = 0, sumScratch = 0;
  for(const auto& data : buildData)
  {
    const uint64_t aligned = (data.sizeInfo.ScratchDataSizeInBytes + nvdx12::kScratchAlignment - 1)
                             / nvdx12::kScratchAlignment * nvdx12::kScratchAlignment;
    maxScratch             = std::max(maxScratch, aligned);
    sumScratch += aligned;
  }
  check(builder.getScratchSize(~0ull, buildData) == sumScratch && builder.getScratchSize(1, buildData) == maxScratch
            && builder.getScratchSize(2 * maxScratch, buildData) == std::min(sumScratch, 2 * maxScratch),
        "AccelerationStructureBuilder::getScratchSize: total, largest, budget");
  const uint64_t scratchSize = builder.getScratchSize(2 * maxScratch, buildData);
  dx12::Buffer   scratch;
  check(SUCCEEDED(alloc.createBuffer(scratch, scratchSize, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, dx12::MemoryUsage::eDevice,
                                     D3D12MA::ALLOCATION_FLAG_NONE, builder.getScratchAlignment())),
        "AccelerationStructureBuilder: scratch buffer");

  // A size budget of a third of the total needs several cmdCreateBlas calls.
  {
    dx12::ComPtr<ID3D12CommandAllocator> pool = nvdx12::createTransientCommandPool(ctx.device(), D3D12_COMMAND_LIST_TYPE_DIRECT);
    std::span<nvdx12::AccelerationStructureBuildData> dataSpan  = buildData;
    std::span<nvdx12::AccelerationStructure>          accelSpan = blasAccel;
    HRESULT                                           result    = S_FALSE;
    uint32_t                                          calls     = 0;
    bool                                              ok        = true;
    while(result == S_FALSE && calls < 2 * kBlasCount)
    {
      calls++;
      dx12::ComPtr<ID3D12GraphicsCommandList7> cmd = nvdx12::createSingleTimeCommands(ctx.device(), pool.Get());
      result = builder.cmdCreateBlas(cmd.Get(), dataSpan, accelSpan, scratch.gpuAddress, scratch.bufferSize, totalSize / 3);
      ok = ok && SUCCEEDED(nvdx12::endSingleTimeCommands(cmd.Get(), ctx.device(), pool.Get(), ctx.queue()));

      cmd        = nvdx12::createSingleTimeCommands(ctx.device(), pool.Get());
      HRESULT cr = builder.cmdCompactBlas(cmd.Get(), dataSpan, accelSpan);
      ok         = ok && cr == S_OK;  // one batch per cmdCreateBlas call
      ok         = ok && SUCCEEDED(nvdx12::endSingleTimeCommands(cmd.Get(), ctx.device(), pool.Get(), ctx.queue()));
      builder.destroyNonCompactedBlas();
    }
    printf("  AccelerationStructureBuilder: %u cmdCreateBlas calls, scratch %llu bytes (largest %llu), %s\n", calls,
           (unsigned long long)scratchSize, (unsigned long long)maxScratch, builder.getStatistics().toString().c_str());
    check(result == S_OK && ok, "AccelerationStructureBuilder::cmdCreateBlas / cmdCompactBlas complete");
    check(calls >= 2, "AccelerationStructureBuilder::cmdCreateBlas: budget splits the builds over several calls (S_FALSE)");
  }
  {
    bool allBuilt = true, sizesOk = true;
    for(uint32_t i = 0; i < kBlasCount; i++)
    {
      allBuilt = allBuilt && blasAccel[i] && blasAccel[i].gpuAddress != 0;
      if(i == kNotCompactable)
        sizesOk = sizesOk && blasAccel[i].size == originalSizes[i]
                  && buildData[i].sizeInfo.ResultDataMaxSizeInBytes == originalSizes[i];
      else
        sizesOk = sizesOk && blasAccel[i].size >= buildData[i].sizeInfo.ResultDataMaxSizeInBytes
                  && buildData[i].sizeInfo.ResultDataMaxSizeInBytes <= originalSizes[i]
                  && buildData[i].sizeInfo.ResultDataMaxSizeInBytes > 0;
    }
    const nvdx12::AccelerationStructureBuilder::Stats stats = builder.getStatistics();
    check(allBuilt, "AccelerationStructureBuilder: every BLAS created");
    check(sizesOk, "AccelerationStructureBuilder: compacted sizes <= original, non-compactable BLAS untouched");
    check(stats.totalOriginalSize == totalSize - originalSizes[kNotCompactable] && stats.totalCompactSize > 0
              && stats.totalCompactSize <= stats.totalOriginalSize,
          "AccelerationStructureBuilder::getStatistics");
  }
  builder.deinit();
  alloc.destroyBuffer(scratch);

  // ---- AccelerationStructureHelper: TLAS build, refit, rebuild ------------------
  {
    nvdx12::AccelerationStructureHelper helper;
    helper.init(&alloc, &uploader, queueInfo);

    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> instances;
    for(uint32_t i = 0; i < kBlasCount; i++)
      instances.push_back(makeInstance(i, i, 0.0f, blasAccel[i].gpuAddress));
    helper.tlasSubmitBuildAndWait(instances, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE
                                                 | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE);
    check(helper.tlas && helper.tlas.srvSlot != dx12::kInvalidSlot && helper.tlasSize == kBlasCount,
          "AccelerationStructureHelper::tlasSubmitBuildAndWait");
    check(tracer.traceMatches(helper.tlas, expectedHits(kBlasCount, false), "TLAS over compacted BLAS"),
          "AccelerationStructureBuilder: ray queries hit the compacted BLAS through the TLAS");

    // Refit with every instance moved by +1 in x: the odd rays hit now.
    for(uint32_t i = 0; i < kBlasCount; i++)
      instances[i] = makeInstance(i, i, 1.0f, blasAccel[i].gpuAddress);
    const D3D12_GPU_VIRTUAL_ADDRESS tlasBefore = helper.tlas.gpuAddress;
    helper.tlasSubmitUpdateAndWait(instances);
    check(helper.tlas.gpuAddress == tlasBefore, "AccelerationStructureHelper::tlasSubmitUpdateAndWait refits in place");
    check(tracer.traceMatches(helper.tlas, expectedHits(kBlasCount, true), "refit TLAS"),
          "AccelerationStructureHelper: ray queries follow the refit instances");

    // Fewer instances: rebuild.
    instances.resize(kBlasCount / 2);
    helper.tlasSubmitUpdateAndWait(instances);
    check(helper.tlasSize == kBlasCount / 2 && helper.tlasBuildData.buildInfo.NumDescs == kBlasCount / 2,
          "AccelerationStructureHelper::tlasSubmitUpdateAndWait rebuilds on a count change");
    check(tracer.traceMatches(helper.tlas, expectedHits(kBlasCount / 2, true), "rebuilt TLAS"),
          "AccelerationStructureHelper: ray queries see only the remaining instances");

    // More instances than the first build: the instance buffer and the TLAS grow.
    instances.clear();
    for(uint32_t i = 0; i < kBlasCount; i++)
      instances.push_back(makeInstance(i, i, 0.0f, blasAccel[i].gpuAddress));
    instances.push_back(makeInstance(kBlasCount, kBlasCount + 4, 0.0f, blasAccel[0].gpuAddress));  // out of the rays' reach
    helper.tlasSubmitUpdateAndWait(instances);
    check(helper.tlasSize == kBlasCount + 1 && helper.tlasInstancesBuffer.bufferSize >= instances.size() * sizeof(instances[0]),
          "AccelerationStructureHelper::tlasSubmitUpdateAndWait grows the instance buffer");
    check(tracer.traceMatches(helper.tlas, expectedHits(kBlasCount, false), "grown TLAS"),
          "AccelerationStructureHelper: ray queries after growing the TLAS");

    uploader.releaseCompletedAllocations();
    helper.deinitAccelerationStructures();
    helper.deinit();
  }
  for(nvdx12::AccelerationStructure& blas : blasAccel)
    alloc.destroyAcceleration(blas);

  // ---- AccelerationStructureHelper: BLAS set with tiny budgets, then a TLAS ------
  {
    nvdx12::AccelerationStructureHelper helper;
    // Budgets below one BLAS: one BLAS per build iteration, scratch of the largest.
    helper.init(&alloc, &uploader, queueInfo, 1, 1);
    helper.blasSubmitBuildAndWait(geometries, kCompactFlags);
    bool blasOk = helper.blasSet.size() == kBlasCount;
    for(uint32_t i = 0; blasOk && i < kBlasCount; i++)
      blasOk = helper.blasSet[i] && (i == kNotCompactable || helper.blasSet[i].size <= originalSizes[i]);
    const auto& stats = helper.blasBuildStatistics;
    printf("  AccelerationStructureHelper: %s\n", stats.toString().c_str());
    check(blasOk && stats.totalCompactSize > 0 && stats.totalCompactSize <= stats.totalOriginalSize,
          "AccelerationStructureHelper::blasSubmitBuildAndWait builds and compacts the BLAS set");
    uint64_t largestScratch = 0;
    for(const auto& data : helper.blasBuildData)
      largestScratch = std::max(largestScratch, (data.sizeInfo.ScratchDataSizeInBytes + nvdx12::kScratchAlignment - 1)
                                                    / nvdx12::kScratchAlignment * nvdx12::kScratchAlignment);
    check(helper.blasScratchBuffer.bufferSize == largestScratch,
          "AccelerationStructureHelper: scratch of the largest BLAS for a tiny budget");

    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> instances;
    for(uint32_t i = 0; i < kBlasCount; i++)
      instances.push_back(makeInstance(i, i, 0.0f, helper.blasSet[i].gpuAddress));
    helper.tlasSubmitBuildAndWait(instances, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE);
    check(tracer.traceMatches(helper.tlas, expectedHits(kBlasCount, false), "helper BLAS set"),
          "AccelerationStructureHelper: ray queries hit the helper's BLAS set");

    uploader.releaseCompletedAllocations();
    helper.deinitAccelerationStructures();
    helper.deinit();
  }

  uploader.deinit();
  alloc.destroyBuffer(vertices);
  alloc.destroyBuffer(tracer.out);
  alloc.destroyBuffer(tracer.readback);
  tracer.pso.Reset();
}
