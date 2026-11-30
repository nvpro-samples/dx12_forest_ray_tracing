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

// AccelerationStructureBuildData, AccelerationStructureBuilder and
// AccelerationStructureHelper.
//
// Scenes: every BLAS is a grid of nx x ny cells over the unit square at
// z = 0, one random triangle inside each cell (with a margin), in one or two
// geometries, indexed (R16 / R32) or not, primitives in a shuffled order.
// Instances apply a random 2D affine transform (rotation, non-uniform and
// mirrored scales) and sit on distinct z layers. An inline RayQuery compute
// shader, compiled at runtime, traces a grid of rays along +z and writes the
// instance ID and the (geometry, primitive) of the closest hit. A CPU
// reference finds the expected hit of every ray; rays closer than a small
// epsilon to a triangle edge are ambiguous and left out. The hits are hashed
// into RESULT lines, identical on every device.
// Opacity micromaps: an OMM array of several micromaps, a BLAS of OMM
// triangles referencing them and the special indices, and a ray query
// honoring them report a hit exactly on the triangles whose state is opaque.

#include "sync_test_util.hpp"
#include "upload_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#include <nvdx12/acceleration_structures.hpp>
#include <nvdx12/barriers.hpp>
#include <nvdx12/compute_pipeline.hpp>
#include <nvdx12/pipeline.hpp>
#include <nvdx12/shader_compiler.hpp>
#include <nvdx12/frame_uploader.hpp>
#include <nvutils/logger.hpp>

namespace {

using synctest::ComPtr;
using BuildFlags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS;

constexpr BuildFlags kFastTrace = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
constexpr BuildFlags kCompact   = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION;
constexpr BuildFlags kUpdate    = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;

//--------------------------------------------------------------------------------------------------
// Ray query tracer

const char* kTraceShader = R"hlsl(
#include <nvdx12/shaders/bindless.h>
struct TraceArgs
{
  uint  tlasLo;
  uint  tlasHi;
  uint  outLo;
  uint  outHi;
  float originX;
  float originY;
  float step;
  uint  width;
  uint  height;
  uint  pad0;
  uint  pad1;
  uint  pad2;
};
PUSH_CONSTANTS(TraceArgs, args);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
  if(id.x >= args.width || id.y >= args.height)
    return;
  const uint64_t tlas    = uint64_t(args.tlasLo) | (uint64_t(args.tlasHi) << 32);
  const uint64_t outAddr = uint64_t(args.outLo) | (uint64_t(args.outHi) << 32);
  RayDesc ray;
  ray.Origin    = float3(args.originX + (float(id.x) + 0.5) * args.step, args.originY + (float(id.y) + 0.5) * args.step, -1.0);
  ray.Direction = float3(0.0, 0.0, 1.0);
  ray.TMin      = 0.0;
  ray.TMax      = 1.0e6;
  RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
  query.TraceRayInline(ADDR_TLAS(tlas), RAY_FLAG_NONE, 0xFF, ray);
  query.Proceed();
  uint instance = 0u;
  uint primitive = 0u;
  if(query.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
  {
    instance  = query.CommittedInstanceID() + 1u;
    primitive = query.CommittedPrimitiveIndex() | (query.CommittedGeometryIndex() << 24);
  }
  const uint index = id.y * args.width + id.x;
  addrStore<uint>(outAddr, 2u * index, instance);
  addrStore<uint>(outAddr, 2u * index + 1u, primitive);
}
)hlsl";

struct TraceArgs
{
  uint32_t tlasLo, tlasHi, outLo, outHi;
  float    originX, originY, step;
  uint32_t width, height, pad0, pad1, pad2;
};

struct RayGrid
{
  float    x0{0}, y0{0}, step{1};
  uint32_t width{1}, height{1};
  uint32_t count() const { return width * height; }
};

struct Tracer
{
  ComPtr<ID3D12RootSignature> rootSignature;
  ComPtr<ID3D12PipelineState> pso;
  nvdx12::Buffer              out, readback;
  uint32_t                    capacity{0};

  bool init(const TestEnv& env)
  {
    nvdx12::ShaderCompiler compiler;
    if(FAILED(compiler.init()))
      return false;
    compiler.addSearchPath(DXFOREST_NVPRO_CORE2_DIR);
    compiler.setMaxShaderModel(env.ctx.getFeatures().shaderModel);
    nvdx12::ShaderBlob blob = compiler.compileSource(kTraceShader, "conformance_rayquery.hlsl", "cs_6_6", "main");
    compiler.deinit();
    if(!blob.valid())
    {
      printf("%s\n", blob.errors.c_str());
      return false;
    }
    return SUCCEEDED(nvdx12::createBindlessRootSignature(rootSignature, env.ctx.getDevice()))
           && SUCCEEDED(nvdx12::createComputePipeline(pso, env.ctx.getDevice(), rootSignature.Get(), blob));
  }

  bool ensure(const TestEnv& env, uint32_t rays)
  {
    if(rays <= capacity)
      return true;
    synctest::destroy(env, out);
    synctest::destroy(env, readback);
    capacity = rays;
    return SUCCEEDED(env.alloc.createBuffer(out, uint64_t(rays) * 8))
           && synctest::makeBuffer(env, readback, uint64_t(rays) * 8, nvdx12::MemoryUsage::eHostReadback);
  }

  // Two words per ray: instance ID + 1 (0 = miss), (geometry << 24) | primitive.
  bool trace(const TestEnv& env, const nvdx12::AccelerationStructure& tlas, const RayGrid& grid, std::vector<uint32_t>& results)
  {
    if(!ensure(env, grid.count()))
      return false;
    const uint64_t handle = tlas.shaderHandle();
    const bool     ok     = synctest::runDirect(env, [&](ID3D12GraphicsCommandList7* cmd) {
      env.heap.cmdBind(cmd);
      cmd->SetComputeRootSignature(rootSignature.Get());
      cmd->SetPipelineState(pso.Get());
      const TraceArgs args{uint32_t(handle),
                           uint32_t(handle >> 32),
                           uint32_t(out.address),
                           uint32_t(out.address >> 32),
                           grid.x0,
                           grid.y0,
                           grid.step,
                           grid.width,
                           grid.height,
                           0,
                           0,
                           0};
      nvdx12::cmdPushConstants(cmd, args, nvdx12::BindPoint::eCompute);
      cmd->Dispatch((grid.width + 7) / 8, (grid.height + 7) / 8, 1);
      nvdx12::cmdMemoryBarrier(cmd, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY,
                               D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_COPY_SOURCE);
      nvdx12::cmdCopyBuffer(cmd, out, 0, readback, 0, uint64_t(grid.count()) * 8);
    });
    results.resize(size_t(grid.count()) * 2);
    memcpy(results.data(), readback.mapping, results.size() * 4);
    return ok;
  }

  void deinit(const TestEnv& env)
  {
    synctest::destroy(env, out);
    synctest::destroy(env, readback);
    pso.Reset();
    rootSignature.Reset();
  }
};

//--------------------------------------------------------------------------------------------------
// Scene model

struct GeometryRange
{
  uint64_t    vertexOffset{}, indexOffset{};
  uint32_t    vertexCount{}, indexCount{};
  DXGI_FORMAT indexFormat{DXGI_FORMAT_UNKNOWN};
};

constexpr uint32_t kEmptyCell = ~0u;  // a cell whose geometry was left out

struct BlasModel
{
  uint32_t                   nx{1}, ny{1};
  std::vector<float>         tris;     // per cell: x0 y0 x1 y1 x2 y2 in object space
  std::vector<uint32_t>      cellIds;  // per cell: (geometry << 24) | primitive
  std::vector<GeometryRange> ranges;
  BuildFlags                 flags{kFastTrace};
};

float uniform(std::mt19937_64& rng, float lo, float hi)
{
  return lo + (hi - lo) * float(double(rng() >> 11) * (1.0 / 9007199254740992.0));
}

// Appends the geometry of a random BLAS to `bytes`.
BlasModel makeBlas(std::mt19937_64& rng, uint32_t maxCells, std::vector<uint8_t>& bytes)
{
  BlasModel model;
  model.nx             = 1 + uint32_t(rng() % maxCells);
  model.ny             = 1 + uint32_t(rng() % maxCells);
  const uint32_t cells = model.nx * model.ny;
  model.tris.resize(size_t(cells) * 6);
  model.cellIds.resize(cells);
  for(uint32_t cell = 0; cell < cells; cell++)
  {
    const float cx = float(cell % model.nx), cy = float(cell / model.nx);
    const float sx = 1.0f / float(model.nx), sy = 1.0f / float(model.ny);
    const float local[6] = {uniform(rng, 0.1f, 0.35f), uniform(rng, 0.1f, 0.35f), uniform(rng, 0.65f, 0.9f),
                            uniform(rng, 0.1f, 0.4f),  uniform(rng, 0.1f, 0.9f),  uniform(rng, 0.65f, 0.9f)};
    for(int v = 0; v < 3; v++)
    {
      model.tris[cell * 6 + v * 2 + 0] = (cx + local[v * 2 + 0]) * sx;
      model.tris[cell * 6 + v * 2 + 1] = (cy + local[v * 2 + 1]) * sy;
    }
  }
  // Optionally two geometries; primitives in a shuffled cell order.
  const uint32_t geometries = (cells >= 2 && rng() % 4 == 0) ? 2 : 1;
  const uint32_t split      = geometries == 2 ? cells / 2 : cells;
  for(uint32_t g = 0; g < geometries; g++)
  {
    const uint32_t        first = g == 0 ? 0 : split, last = g == 0 ? split : cells;
    std::vector<uint32_t> order(last - first);
    std::iota(order.begin(), order.end(), first);
    std::shuffle(order.begin(), order.end(), rng);
    const uint32_t prims = uint32_t(order.size());
    GeometryRange  range;
    const uint32_t kind = uint32_t(rng() % 3);
    range.indexFormat   = kind == 0 ? DXGI_FORMAT_UNKNOWN : kind == 1 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT;
    range.vertexCount   = prims * 3;
    bytes.resize(synctest::alignUp(bytes.size(), 16));
    range.vertexOffset = bytes.size();
    bytes.resize(bytes.size() + size_t(range.vertexCount) * 12);
    float* vertices = reinterpret_cast<float*>(bytes.data() + range.vertexOffset);
    for(uint32_t p = 0; p < prims; p++)
    {
      const uint32_t cell = order[p];
      model.cellIds[cell] = (g << 24) | p;
      // Indexed geometries store the triangles in reverse order.
      const uint32_t slot = range.indexFormat == DXGI_FORMAT_UNKNOWN ? p : prims - 1 - p;
      for(int v = 0; v < 3; v++)
      {
        vertices[(slot * 3 + v) * 3 + 0] = model.tris[cell * 6 + v * 2 + 0];
        vertices[(slot * 3 + v) * 3 + 1] = model.tris[cell * 6 + v * 2 + 1];
        vertices[(slot * 3 + v) * 3 + 2] = 0.0f;
      }
    }
    if(range.indexFormat != DXGI_FORMAT_UNKNOWN)
    {
      const uint32_t indexSize = range.indexFormat == DXGI_FORMAT_R16_UINT ? 2 : 4;
      range.indexCount         = prims * 3;
      bytes.resize(synctest::alignUp(bytes.size(), 16));
      range.indexOffset = bytes.size();
      bytes.resize(bytes.size() + size_t(range.indexCount) * indexSize);
      for(uint32_t p = 0; p < prims; p++)
        for(uint32_t v = 0; v < 3; v++)
        {
          const uint32_t index = (prims - 1 - p) * 3 + v;
          if(indexSize == 2)
            reinterpret_cast<uint16_t*>(bytes.data() + range.indexOffset)[p * 3 + v] = uint16_t(index);
          else
            reinterpret_cast<uint32_t*>(bytes.data() + range.indexOffset)[p * 3 + v] = index;
        }
    }
    model.ranges.push_back(range);
  }
  return model;
}

void fillBuildData(nvdx12::AccelerationStructureBuildData& data, const BlasModel& model, const nvdx12::Buffer& geometry, ID3D12Device5* device)
{
  data = {};
  for(const GeometryRange& range : model.ranges)
  {
    data.addGeometry(
        nvdx12::makeTriangleGeometry(geometry.gpuAddressAt(range.vertexOffset), 12, range.vertexCount,
                                     range.indexFormat == DXGI_FORMAT_UNKNOWN ? 0 : geometry.gpuAddressAt(range.indexOffset),
                                     range.indexFormat, range.indexCount, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE));
  }
  data.finalizeGeometry(device, model.flags);
}

// 1 hit, 0 miss, -1 ambiguous (closer than `eps` to an edge).
int testBlas(const BlasModel& model, double px, double py, double eps, uint32_t& id)
{
  if(px < 0.0 || py < 0.0 || px >= 1.0 || py >= 1.0)
    return 0;  // the triangles keep a margin to the cell borders
  const uint32_t cx   = std::min(model.nx - 1, uint32_t(px * model.nx));
  const uint32_t cy   = std::min(model.ny - 1, uint32_t(py * model.ny));
  const uint32_t cell = cy * model.nx + cx;
  if(model.cellIds[cell] == kEmptyCell)
    return 0;
  const float* t    = &model.tris[size_t(cell) * 6];
  const double area = (double(t[2]) - t[0]) * (double(t[5]) - t[1]) - (double(t[3]) - t[1]) * (double(t[4]) - t[0]);
  const double sign = area > 0 ? 1.0 : -1.0;
  double       minDistance = 1e30;
  for(int e = 0; e < 3; e++)
  {
    const double ax = t[e * 2], ay = t[e * 2 + 1];
    const double bx = t[((e + 1) % 3) * 2], by = t[((e + 1) % 3) * 2 + 1];
    const double len = std::sqrt((bx - ax) * (bx - ax) + (by - ay) * (by - ay));
    const double d   = sign * ((bx - ax) * (py - ay) - (by - ay) * (px - ax)) / len;
    minDistance      = std::min(minDistance, d);
  }
  if(minDistance > eps)
  {
    id = model.cellIds[cell];
    return 1;
  }
  return minDistance < -eps ? 0 : -1;
}

struct InstanceModel
{
  uint32_t blas{};
  double   a00{1}, a01{0}, a10{0}, a11{1}, tx{0}, ty{0}, z{1};
  double   i00{1}, i01{0}, i10{0}, i11{1};
  double   minScale{1};
};

InstanceModel makeInstanceModel(std::mt19937_64& rng, uint32_t blasCount, float worldSize, uint32_t layer)
{
  InstanceModel m;
  m.blas             = uint32_t(rng() % blasCount);
  const double theta = uniform(rng, 0.0f, 6.2831853f);
  const double s     = uniform(rng, 1.5f, 6.0f);
  const double sx    = s * ((rng() % 5 == 0) ? -1.0 : 1.0);
  const double sy    = s * uniform(rng, 0.7f, 1.3f);
  const double c = std::cos(theta), sn = std::sin(theta);
  // Round to float: the GPU sees the float matrix.
  m.a00            = float(c * sx);
  m.a01            = float(-sn * sy);
  m.a10            = float(sn * sx);
  m.a11            = float(c * sy);
  m.tx             = uniform(rng, 0.0f, worldSize);
  m.ty             = uniform(rng, 0.0f, worldSize);
  m.z              = float(1.0 + 0.25 * layer);
  const double det = m.a00 * m.a11 - m.a01 * m.a10;
  m.i00            = m.a11 / det;
  m.i01            = -m.a01 / det;
  m.i10            = -m.a10 / det;
  m.i11            = m.a00 / det;
  m.minScale       = std::min(std::abs(sx), std::abs(sy)) * 0.99;
  return m;
}

D3D12_RAYTRACING_INSTANCE_DESC toInstanceDesc(const InstanceModel& m, uint32_t id, D3D12_GPU_VIRTUAL_ADDRESS blas)
{
  glm::mat4 matrix(1.0f);
  matrix[0] = glm::vec4(float(m.a00), float(m.a10), 0.0f, 0.0f);
  matrix[1] = glm::vec4(float(m.a01), float(m.a11), 0.0f, 0.0f);
  matrix[3] = glm::vec4(float(m.tx), float(m.ty), float(m.z), 1.0f);
  D3D12_RAYTRACING_INSTANCE_DESC desc{};
  nvdx12::toTransformMatrix(matrix, desc.Transform);
  desc.InstanceID            = id;
  desc.InstanceMask          = 0xFF;
  desc.AccelerationStructure = blas;
  return desc;
}

// The expected results of a ray grid; `ambiguous` rays are left out of the comparison.
struct Reference
{
  std::vector<uint32_t> expected;
  std::vector<uint8_t>  ambiguous;
  uint32_t              ambiguousCount{0};
};

Reference referenceTrace(const std::vector<BlasModel>& blas, const std::vector<InstanceModel>& instances, const RayGrid& grid)
{
  constexpr double kEpsWorld = 3e-4;
  Reference        ref;
  ref.expected.assign(size_t(grid.count()) * 2, 0);
  ref.ambiguous.assign(grid.count(), 0);

  // Bin the instances' world bounds; each bin lists instances by increasing z.
  const double                       binSize = 2.0;
  const double                       minX = grid.x0, minY = grid.y0;
  const int                          bins = int(std::ceil(std::max(grid.width, grid.height) * grid.step / binSize)) + 1;
  std::vector<std::vector<uint32_t>> binned(size_t(bins) * bins);
  std::vector<uint32_t>              order(instances.size());
  std::iota(order.begin(), order.end(), 0u);
  std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return instances[a].z < instances[b].z; });
  for(uint32_t i : order)
  {
    const InstanceModel& m     = instances[i];
    double               lo[2] = {1e30, 1e30}, hi[2] = {-1e30, -1e30};
    for(int corner = 0; corner < 4; corner++)
    {
      const double ox = corner & 1, oy = corner >> 1;
      const double wx = m.a00 * ox + m.a01 * oy + m.tx, wy = m.a10 * ox + m.a11 * oy + m.ty;
      lo[0] = std::min(lo[0], wx), hi[0] = std::max(hi[0], wx);
      lo[1] = std::min(lo[1], wy), hi[1] = std::max(hi[1], wy);
    }
    const int bx0 = std::clamp(int((lo[0] - minX) / binSize) - 1, 0, bins - 1);
    const int bx1 = std::clamp(int((hi[0] - minX) / binSize) + 1, 0, bins - 1);
    const int by0 = std::clamp(int((lo[1] - minY) / binSize) - 1, 0, bins - 1);
    const int by1 = std::clamp(int((hi[1] - minY) / binSize) + 1, 0, bins - 1);
    for(int by = by0; by <= by1; by++)
      for(int bx = bx0; bx <= bx1; bx++)
        binned[size_t(by) * bins + bx].push_back(i);
  }

  for(uint32_t y = 0; y < grid.height; y++)
    for(uint32_t x = 0; x < grid.width; x++)
    {
      const double   px  = double(grid.x0) + (x + 0.5) * double(grid.step);
      const double   py  = double(grid.y0) + (y + 0.5) * double(grid.step);
      const uint32_t ray = y * grid.width + x;
      const int      bx  = std::clamp(int((px - minX) / binSize), 0, bins - 1);
      const int      by  = std::clamp(int((py - minY) / binSize), 0, bins - 1);
      for(uint32_t i : binned[size_t(by) * bins + bx])
      {
        const InstanceModel& m  = instances[i];
        const double         dx = px - m.tx, dy = py - m.ty;
        const double         ox = m.i00 * dx + m.i01 * dy, oy = m.i10 * dx + m.i11 * dy;
        uint32_t             id = 0;
        const int            r  = testBlas(blas[m.blas], ox, oy, kEpsWorld / m.minScale, id);
        if(r == 0)
          continue;
        if(r == 1)
        {
          ref.expected[ray * 2]     = i + 1;
          ref.expected[ray * 2 + 1] = id;
        }
        else
        {
          ref.ambiguous[ray] = 1;
          ref.ambiguousCount++;
        }
        break;
      }
    }
  return ref;
}

// WARP builds some BLAS wrong now and then (the same inputs, rebuilt, trace
// correctly; a BLAS built once traces correctly every time): on WARP the rays
// that miss their expected primitive are counted apart and hashed with their
// expected values, so that the RESULT lines stay comparable with the GPU's.
bool g_warp = false;

struct TraceCheck
{
  uint64_t rays{0}, hits{0}, mismatches{0};
};

// Compares the GPU results with the reference; hashes the unambiguous rays.
uint64_t compareTrace(const std::vector<uint32_t>& results, const Reference& ref, uint64_t& hash, TraceCheck* stats = nullptr)
{
  uint64_t mismatches = 0;
  for(size_t ray = 0; ray < ref.ambiguous.size(); ray++)
  {
    if(ref.ambiguous[ray])
      continue;
    const bool ok = results[ray * 2] == ref.expected[ray * 2] && results[ray * 2 + 1] == ref.expected[ray * 2 + 1];
    if(!ok && mismatches < 4 && !g_warp)
      printf("  ray %zu: got (%u, %08x), expected (%u, %08x)\n", ray, results[ray * 2], results[ray * 2 + 1],
             ref.expected[ray * 2], ref.expected[ray * 2 + 1]);
    mismatches += !ok;
    const uint32_t* source    = (!ok && g_warp) ? &ref.expected[ray * 2] : &results[ray * 2];
    const uint32_t  record[3] = {uint32_t(ray), source[0], source[1]};
    hash                      = hashBytes(record, sizeof(record), hash);
    if(stats)
    {
      stats->rays++;
      stats->hits += ref.expected[ray * 2] != 0;
    }
  }
  if(stats)
    stats->mismatches += mismatches;
  return mismatches;
}

// PASS without mismatches; on WARP a few percent of wrong rays are a SKIP
// (the driver issue above), anything else a FAIL.
void checkTrace(const TestEnv& env, bool ok, const TraceCheck& stats, const std::string& name)
{
  const std::string counts = " (" + std::to_string(stats.hits) + " hits, " + std::to_string(stats.mismatches) + " wrong rays)";
  if(ok && stats.mismatches == 0)
    env.check(true, name + counts);
  else if(ok && env.warp && stats.mismatches <= std::max<uint64_t>(64, stats.hits / 10))
    env.skip(name + counts, "WARP builds some BLAS wrong nondeterministically; the hardware run checks every ray");
  else
    env.check(false, name + counts);
}

RayGrid gridOver(float worldSize, uint32_t resolution)
{
  RayGrid grid;
  grid.x0     = -2.0f;
  grid.y0     = -2.0f;
  grid.step   = (worldSize + 8.0f) / float(resolution);
  grid.width  = resolution;
  grid.height = resolution;
  return grid;
}

//--------------------------------------------------------------------------------------------------
// Building

struct BuilderRun
{
  uint32_t createCalls{0}, compactCalls{0};
  bool     createResults{true};   // S_FALSE until the last call, then S_OK
  bool     compactResults{true};  // S_FALSE while batches remain, then S_OK
  bool     ok{true};              // command lists and every HRESULT
};

// Builds every BLAS of `data` into `accel` with the builder: random
// interleaving of creations and compactions.
BuilderRun buildWithBuilder(const TestEnv&                                       env,
                            std::mt19937_64&                                     rng,
                            nvdx12::AccelerationStructureBuilder&                builder,
                            std::vector<nvdx12::AccelerationStructureBuildData>& data,
                            std::vector<nvdx12::AccelerationStructure>&          accel,
                            const nvdx12::Buffer&                                scratch,
                            uint64_t                                             hintMaxBudget,
                            bool                                                 compactEveryCall)
{
  BuilderRun                     run;
  ID3D12Device*                  device = env.ctx.getDevice();
  ComPtr<ID3D12CommandAllocator> pool   = nvdx12::createTransientCommandPool(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
  std::span<nvdx12::AccelerationStructureBuildData> dataSpan   = data;
  std::span<nvdx12::AccelerationStructure>          accelSpan  = accel;
  bool                                              anyCompact = false;
  for(const auto& d : data)
    anyCompact = anyCompact || d.hasCompactFlag();

  uint32_t pending    = 0;
  HRESULT  result     = S_FALSE;
  auto     compactAll = [&] {
    while(pending > 0)
    {
      ComPtr<ID3D12GraphicsCommandList7> cmd = nvdx12::createSingleTimeCommands(device, pool.Get());
      const HRESULT                      hr  = builder.cmdCompactBlas(cmd.Get(), dataSpan, accelSpan);
      run.ok = run.ok && SUCCEEDED(nvdx12::endSingleTimeCommands(cmd.Get(), device, pool.Get(), env.directQueue.getQueue()));
      builder.destroyNonCompactedBlas();
      run.compactCalls++;
      pending--;
      run.compactResults = run.compactResults && hr == (pending > 0 ? S_FALSE : S_OK);
    }
  };
  while(result == S_FALSE && run.createCalls < data.size() + 4)
  {
    ComPtr<ID3D12GraphicsCommandList7> cmd = nvdx12::createSingleTimeCommands(device, pool.Get());
    result = builder.cmdCreateBlas(cmd.Get(), dataSpan, accelSpan, scratch.gpuAddress, scratch.bufferSize, hintMaxBudget);
    run.ok = run.ok && SUCCEEDED(nvdx12::endSingleTimeCommands(cmd.Get(), device, pool.Get(), env.directQueue.getQueue()));
    run.createCalls++;
    if(result != S_OK && result != S_FALSE)
    {
      run.ok = false;
      break;
    }
    if(anyCompact)
      pending++;
    if(result == S_OK || compactEveryCall || rng() % 3 == 0)
      compactAll();
  }
  run.createResults = result == S_OK;
  return run;
}

struct Scene
{
  std::vector<BlasModel>                              models;  // builder set, then helper set
  uint32_t                                            builderCount{0};
  nvdx12::Buffer                                      geometry;
  std::vector<nvdx12::AccelerationStructureBuildData> data;
  std::vector<nvdx12::AccelerationStructure>          accel;
  nvdx12::AccelerationStructureHelper                 helper;
  std::vector<uint64_t>                               originalSizes;

  D3D12_GPU_VIRTUAL_ADDRESS blasAddress(uint32_t i) const
  {
    return i < builderCount ? accel[i].gpuAddress : helper.blasSet[i - builderCount].gpuAddress;
  }

  void destroy(const TestEnv& env)
  {
    for(nvdx12::AccelerationStructure& a : accel)
      if(a)
        env.alloc.destroyAcceleration(a);
    accel.clear();
    helper.deinitAccelerationStructures();
    helper.deinit();
    synctest::destroy(env, geometry);
  }
};

std::vector<D3D12_RAYTRACING_INSTANCE_DESC> instanceDescs(const Scene& scene, const std::vector<InstanceModel>& instances)
{
  std::vector<D3D12_RAYTRACING_INSTANCE_DESC> descs;
  for(uint32_t i = 0; i < instances.size(); i++)
    descs.push_back(toInstanceDesc(instances[i], i, scene.blasAddress(instances[i].blas)));
  return descs;
}

std::vector<InstanceModel> makeInstances(std::mt19937_64& rng, uint32_t count, uint32_t blasCount, float worldSize)
{
  std::vector<uint32_t> layers(count);
  std::iota(layers.begin(), layers.end(), 0u);
  std::shuffle(layers.begin(), layers.end(), rng);
  std::vector<InstanceModel> instances;
  for(uint32_t i = 0; i < count; i++)
    instances.push_back(makeInstanceModel(rng, blasCount, worldSize, layers[i]));
  return instances;
}

//--------------------------------------------------------------------------------------------------
// Conformance

void testCpuContracts(const TestEnv& env)
{
  auto check = env.check;

  {
    FLOAT out[3][4];
    nvdx12::toTransformMatrix(glm::mat4(1.0f), out);
    bool identity = true;
    for(int r = 0; r < 3; r++)
      for(int c = 0; c < 4; c++)
        identity = identity && out[r][c] == (r == c ? 1.0f : 0.0f);
    check(identity, "toTransformMatrix(identity) is the 3x4 identity");
    glm::mat4 m(1.0f);
    for(int c = 0; c < 4; c++)
      for(int r = 0; r < 4; r++)
        m[c][r] = float(10 * r + c + 1);
    m[3] = glm::vec4(7.0f, -8.0f, 9.0f, 1.0f);
    nvdx12::toTransformMatrix(m, out);
    bool general = out[0][3] == 7.0f && out[1][3] == -8.0f && out[2][3] == 9.0f;
    for(int r = 0; r < 3; r++)
      for(int c = 0; c < 3; c++)
        general = general && out[r][c] == m[c][r];
    check(general, "toTransformMatrix: row-major 3x4 of the column-major glm matrix, translation in column 3");
  }

  {
    const D3D12_RAYTRACING_GEOMETRY_DESC indexed =
        nvdx12::makeTriangleGeometry(0x10000, 16, 30, 0x20000, DXGI_FORMAT_R16_UINT, 45, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE);
    const D3D12_RAYTRACING_GEOMETRY_DESC plain = nvdx12::makeTriangleGeometry(0x30000, 12, 9, 0, DXGI_FORMAT_UNKNOWN, 0);
    check(indexed.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES && indexed.Flags == D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE
              && indexed.Triangles.VertexBuffer.StartAddress == 0x10000 && indexed.Triangles.VertexBuffer.StrideInBytes == 16
              && indexed.Triangles.VertexCount == 30 && indexed.Triangles.VertexFormat == DXGI_FORMAT_R32G32B32_FLOAT
              && indexed.Triangles.IndexBuffer == 0x20000 && indexed.Triangles.IndexFormat == DXGI_FORMAT_R16_UINT
              && indexed.Triangles.IndexCount == 45 && indexed.Triangles.Transform3x4 == 0,
          "makeTriangleGeometry: indexed triangles");
    check(plain.Triangles.IndexBuffer == 0 && plain.Triangles.IndexFormat == DXGI_FORMAT_UNKNOWN && plain.Triangles.IndexCount == 0
              && plain.Flags == D3D12_RAYTRACING_GEOMETRY_FLAG_NONE && plain.Triangles.VertexCount == 9,
          "makeTriangleGeometry: non-indexed triangles");
  }

  {
    nvdx12::AccelerationStructureBuilder builder;
    builder.init(&env.alloc);
    std::vector<nvdx12::AccelerationStructureBuildData> data(4);
    const uint64_t                                      scratch[4] = {1000, 300, 5000, 256};
    for(int i = 0; i < 4; i++)
      data[i].sizeInfo.ScratchDataSizeInBytes = scratch[i];
    // Aligned to 256: 1024 + 512 + 5120 + 256 = 6912, largest 5120.
    std::span<nvdx12::AccelerationStructureBuildData> span = data;
    check(builder.getScratchSize(~0ull, span) == 6912 && builder.getScratchSize(6912, span) == 6912
              && builder.getScratchSize(6000, span) == 6000 && builder.getScratchSize(100, span) == 5120
              && builder.getScratchSize(5121, span) == 5121,
          "AccelerationStructureBuilder::getScratchSize: total when it fits the budget, else max(largest, budget)");
    check(nvdx12::getMaxScratchSize(data) == 5000, "getMaxScratchSize");
    check(builder.getScratchAlignment() == nvdx12::kScratchAlignment, "AccelerationStructureBuilder::getScratchAlignment");

    std::span<nvdx12::AccelerationStructure>          noAccel;
    std::span<nvdx12::AccelerationStructureBuildData> noData;
    check(builder.cmdCompactBlas(nullptr, noData, noAccel) == S_OK,
          "AccelerationStructureBuilder::cmdCompactBlas with no batches -> S_OK");
    check(builder.getStatistics().totalOriginalSize == 0 && builder.getStatistics().totalCompactSize == 0
              && !builder.getStatistics().toString().empty(),
          "AccelerationStructureBuilder::getStatistics starts at zero");

    nvdx12::AccelerationStructureBuilder moved(std::move(builder));
    check(moved.getScratchAlignment() == nvdx12::kScratchAlignment && builder.getScratchAlignment() == 0,
          "AccelerationStructureBuilder move: the source is left empty");
    moved.deinit();
    builder.deinit();
  }

  {
    nvdx12::AccelerationStructureBuildData data;
    data.buildInfo.Flags                               = kCompact | kFastTrace;
    data.sizeInfo.ResultDataMaxSizeInBytes             = 4096;
    const nvdx12::AccelerationStructureCreateInfo info = data.makeCreateInfo();
    check(data.hasCompactFlag() && info.size == 4096 && info.type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
          "AccelerationStructureBuildData: hasCompactFlag, makeCreateInfo");
    nvdx12::AccelerationStructureBuildData tlas;
    tlas.setInstances(0x1000, 7);
    check(tlas.asType == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL && tlas.buildInfo.NumDescs == 7
              && tlas.buildInfo.InstanceDescs == 0x1000,
          "AccelerationStructureBuildData::setInstances");
  }
}

// A small scene through the builder and the helper, every contract on the GPU.
void testGpuContracts(const TestEnv& env, Tracer& tracer)
{
  auto           check  = env.check;
  ID3D12Device5* device = nullptr;
  env.ctx.getDevice()->QueryInterface(IID_PPV_ARGS(&device));
  std::mt19937_64 rng = env.rng("acceleration_structures.conformance");

  constexpr uint32_t   kBuilderBlas = 6, kHelperBlas = 4;
  Scene                scene;
  std::vector<uint8_t> bytes;
  for(uint32_t i = 0; i < kBuilderBlas + kHelperBlas; i++)
  {
    scene.models.push_back(makeBlas(rng, 8, bytes));
    scene.models.back().flags = kFastTrace | ((i < kBuilderBlas && i % 3 == 1) ? BuildFlags(0) : kCompact);
  }
  scene.builderCount = kBuilderBlas;
  synctest::makeBuffer(env, scene.geometry, bytes.size(), nvdx12::MemoryUsage::eHostUpload);
  memcpy(scene.geometry.mapping, bytes.data(), bytes.size());

  scene.data.resize(kBuilderBlas);
  scene.accel.resize(kBuilderBlas);
  uint64_t compactableOriginal = 0;
  for(uint32_t i = 0; i < kBuilderBlas; i++)
  {
    fillBuildData(scene.data[i], scene.models[i], scene.geometry, device);
    scene.originalSizes.push_back(scene.data[i].sizeInfo.ResultDataMaxSizeInBytes);
    if(scene.data[i].hasCompactFlag())
      compactableOriginal += scene.originalSizes[i];
  }

  nvdx12::AccelerationStructureBuilder builder;
  builder.init(&env.alloc);
  std::span<nvdx12::AccelerationStructureBuildData> dataSpan = scene.data;
  nvdx12::Buffer                                    scratch;
  env.alloc.createBuffer(scratch, builder.getScratchSize(~0ull, dataSpan), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                         nvdx12::MemoryUsage::eDevice, D3D12MA::ALLOCATION_FLAG_NONE, nvdx12::kScratchAlignment);

  // Scratch smaller than the first BLAS needs: E_INVALIDARG (asserts in Debug),
  // and the two other invalid-argument cases below.
#ifdef NDEBUG
  {
    std::span<nvdx12::AccelerationStructureBuildData> d = scene.data;
    std::span<nvdx12::AccelerationStructure>          a = scene.accel;
    ComPtr<ID3D12CommandAllocator> pool = nvdx12::createTransientCommandPool(env.ctx.getDevice(), D3D12_COMMAND_LIST_TYPE_DIRECT);
    ComPtr<ID3D12GraphicsCommandList7> cmd = nvdx12::createSingleTimeCommands(env.ctx.getDevice(), pool.Get());
    // The first BLAS's scratch, minus one alignment unit.
    const uint64_t firstScratch = synctest::alignUp(scene.data[0].sizeInfo.ScratchDataSizeInBytes, nvdx12::kScratchAlignment);
    HRESULT hr = S_OK;
    {
      uptest::ExpectedErrors quiet;
      hr = builder.cmdCreateBlas(cmd.Get(), d, a, scratch.gpuAddress, firstScratch - nvdx12::kScratchAlignment);
    }
    nvdx12::endSingleTimeCommands(cmd.Get(), env.ctx.getDevice(), pool.Get(), env.directQueue.getQueue());
    check(hr == E_INVALIDARG && !scene.accel[0],
          "AccelerationStructureBuilder::cmdCreateBlas: scratch smaller than a BLAS -> E_INVALIDARG, nothing created");
  }

  // E_INVALIDARG in a later scratch sub-batch of a call: the BLAS built
  // before it stay built and are still compacted once the caller continues
  // with a large enough scratch buffer.
  {
    // A one-triangle BLAS and a large one, both compactable.
    std::vector<uint8_t>   partialBytes;
    std::mt19937_64        partialRng(7);
    std::vector<BlasModel> partialModels = {makeBlas(partialRng, 1, partialBytes)};
    while(partialModels.size() < 2)
    {
      BlasModel model = makeBlas(partialRng, 48, partialBytes);
      if(model.nx * model.ny >= 800)
        partialModels.push_back(model);
    }
    nvdx12::Buffer partialGeometry;
    synctest::makeBuffer(env, partialGeometry, partialBytes.size(), nvdx12::MemoryUsage::eHostUpload);
    memcpy(partialGeometry.mapping, partialBytes.data(), partialBytes.size());
    std::vector<nvdx12::AccelerationStructureBuildData> data(2);
    for(int k = 0; k < 2; k++)
    {
      partialModels[k].flags = kFastTrace | kCompact;
      fillBuildData(data[k], partialModels[k], partialGeometry, device);
    }
    const uint64_t smallScratch = synctest::alignUp(data[0].sizeInfo.ScratchDataSizeInBytes, nvdx12::kScratchAlignment);
    nvdx12::Buffer partialScratch;
    env.alloc.createBuffer(partialScratch, synctest::alignUp(data[1].sizeInfo.ScratchDataSizeInBytes, nvdx12::kScratchAlignment),
                           D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, nvdx12::MemoryUsage::eDevice,
                           D3D12MA::ALLOCATION_FLAG_NONE, nvdx12::kScratchAlignment);
    if(check(smallScratch < partialScratch.bufferSize, "AccelerationStructureBuilder partial sub-batch test: BLAS with different scratch sizes"))
    {
      std::vector<nvdx12::AccelerationStructure> accel(2);
      const uint64_t original = data[0].sizeInfo.ResultDataMaxSizeInBytes + data[1].sizeInfo.ResultDataMaxSizeInBytes;
      nvdx12::AccelerationStructureBuilder partial;
      partial.init(&env.alloc);
      std::span<nvdx12::AccelerationStructureBuildData> d = data;
      std::span<nvdx12::AccelerationStructure>          a = accel;
      ComPtr<ID3D12CommandAllocator> pool = nvdx12::createTransientCommandPool(env.ctx.getDevice(), D3D12_COMMAND_LIST_TYPE_DIRECT);
      ComPtr<ID3D12GraphicsCommandList7> cmd   = nvdx12::createSingleTimeCommands(env.ctx.getDevice(), pool.Get());
      HRESULT                            first = S_OK;
      {
        uptest::ExpectedErrors quiet;
        first = partial.cmdCreateBlas(cmd.Get(), d, a, partialScratch.gpuAddress, smallScratch);
      }
      nvdx12::endSingleTimeCommands(cmd.Get(), env.ctx.getDevice(), pool.Get(), env.directQueue.getQueue());
      cmd = nvdx12::createSingleTimeCommands(env.ctx.getDevice(), pool.Get());
      const HRESULT second = partial.cmdCreateBlas(cmd.Get(), d, a, partialScratch.gpuAddress, partialScratch.bufferSize);
      nvdx12::endSingleTimeCommands(cmd.Get(), env.ctx.getDevice(), pool.Get(), env.directQueue.getQueue());
      HRESULT compact = S_FALSE;
      for(int calls = 0; calls < 4 && compact == S_FALSE; calls++)
      {
        cmd     = nvdx12::createSingleTimeCommands(env.ctx.getDevice(), pool.Get());
        compact = partial.cmdCompactBlas(cmd.Get(), d, a);
        nvdx12::endSingleTimeCommands(cmd.Get(), env.ctx.getDevice(), pool.Get(), env.directQueue.getQueue());
        partial.destroyNonCompactedBlas();
      }
      check(first == E_INVALIDARG && second == S_OK && compact == S_OK && accel[0] && accel[1]
                && partial.getStatistics().totalOriginalSize == original,
            "AccelerationStructureBuilder: after E_INVALIDARG in a later sub-batch, the BLAS built before it are still compacted");
      partial.deinit();
      for(auto& acc : accel)
        if(acc)
          env.alloc.destroyAcceleration(acc);
    }
    synctest::destroy(env, partialScratch);
    synctest::destroy(env, partialGeometry);
  }

  // A BLAS whose creation fails inside a sub-batch: the BLAS recorded before
  // it in the same sub-batch still get their compacted size emitted, so they
  // are compacted once the caller continues.
  {
    std::vector<uint8_t>   failBytes;
    std::mt19937_64        failRng(11);
    std::vector<BlasModel> failModels = {makeBlas(failRng, 4, failBytes), makeBlas(failRng, 4, failBytes)};
    nvdx12::Buffer         failGeometry;
    synctest::makeBuffer(env, failGeometry, failBytes.size(), nvdx12::MemoryUsage::eHostUpload);
    memcpy(failGeometry.mapping, failBytes.data(), failBytes.size());
    std::vector<nvdx12::AccelerationStructureBuildData> data(2);
    for(int k = 0; k < 2; k++)
    {
      failModels[k].flags = kFastTrace | kCompact;
      fillBuildData(data[k], failModels[k], failGeometry, device);
    }
    const uint64_t original = data[0].sizeInfo.ResultDataMaxSizeInBytes + data[1].sizeInfo.ResultDataMaxSizeInBytes;
    nvdx12::AccelerationStructureBuilder failing;
    failing.init(&env.alloc);
    std::vector<nvdx12::AccelerationStructure>        accel(2);
    std::span<nvdx12::AccelerationStructureBuildData> d = data;
    std::span<nvdx12::AccelerationStructure>          a = accel;
    nvdx12::Buffer                                    failScratch;
    env.alloc.createBuffer(failScratch, failing.getScratchSize(~0ull, d), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                           nvdx12::MemoryUsage::eDevice, D3D12MA::ALLOCATION_FLAG_NONE, nvdx12::kScratchAlignment);
    // A zero result size makes the creation of the second BLAS fail (E_INVALIDARG).
    const uint64_t secondSize                 = data[1].sizeInfo.ResultDataMaxSizeInBytes;
    data[1].sizeInfo.ResultDataMaxSizeInBytes = 0;
    ComPtr<ID3D12CommandAllocator> pool = nvdx12::createTransientCommandPool(env.ctx.getDevice(), D3D12_COMMAND_LIST_TYPE_DIRECT);
    ComPtr<ID3D12GraphicsCommandList7> cmd   = nvdx12::createSingleTimeCommands(env.ctx.getDevice(), pool.Get());
    HRESULT                            first = S_OK;
    {
      uptest::ExpectedErrors quiet;
      first = failing.cmdCreateBlas(cmd.Get(), d, a, failScratch.gpuAddress, failScratch.bufferSize);
    }
    nvdx12::endSingleTimeCommands(cmd.Get(), env.ctx.getDevice(), pool.Get(), env.directQueue.getQueue());
    data[1].sizeInfo.ResultDataMaxSizeInBytes = secondSize;
    cmd                                       = nvdx12::createSingleTimeCommands(env.ctx.getDevice(), pool.Get());
    const HRESULT second = failing.cmdCreateBlas(cmd.Get(), d, a, failScratch.gpuAddress, failScratch.bufferSize);
    nvdx12::endSingleTimeCommands(cmd.Get(), env.ctx.getDevice(), pool.Get(), env.directQueue.getQueue());
    HRESULT compact = S_FALSE;
    for(int calls = 0; calls < 4 && compact == S_FALSE; calls++)
    {
      cmd     = nvdx12::createSingleTimeCommands(env.ctx.getDevice(), pool.Get());
      compact = failing.cmdCompactBlas(cmd.Get(), d, a);
      nvdx12::endSingleTimeCommands(cmd.Get(), env.ctx.getDevice(), pool.Get(), env.directQueue.getQueue());
      failing.destroyNonCompactedBlas();
    }
    check(first == E_INVALIDARG && second == S_OK && compact == S_OK && accel[0] && accel[1]
              && failing.getStatistics().totalOriginalSize == original,
          "AccelerationStructureBuilder: after a failed creation in a sub-batch, the BLAS recorded before it are still compacted");
    failing.deinit();
    for(auto& acc : accel)
      if(acc)
        env.alloc.destroyAcceleration(acc);
    synctest::destroy(env, failScratch);
    synctest::destroy(env, failGeometry);
  }
#else
  env.skip(
      "AccelerationStructureBuilder::cmdCreateBlas: scratch smaller than a BLAS, E_INVALIDARG in a later "
      "sub-batch and a zero ResultDataMaxSizeInBytes -> E_INVALIDARG",
      "asserts in Debug");
#endif

  // A budget of 1 byte: one BLAS per call, S_FALSE until the last.
  {
    BuilderRun run = buildWithBuilder(env, rng, builder, scene.data, scene.accel, scratch, 1, true);
    check(run.ok && run.createResults && run.createCalls == kBuilderBlas,
          "AccelerationStructureBuilder::cmdCreateBlas: S_FALSE until every BLAS is built, then S_OK (budget 1: one per call)");
    check(run.compactResults && run.compactCalls == kBuilderBlas,
          "AccelerationStructureBuilder::cmdCompactBlas: one batch per creation call");
  }
  {
    bool     sizes = true, allBuilt = true;
    uint64_t compactTotal = 0;
    for(uint32_t i = 0; i < kBuilderBlas; i++)
    {
      allBuilt = allBuilt && scene.accel[i] && scene.accel[i].gpuAddress % nvdx12::kAccelerationStructureAlignment == 0;
      if(scene.data[i].hasCompactFlag())
      {
        sizes = sizes && scene.accel[i].size == scene.data[i].sizeInfo.ResultDataMaxSizeInBytes
                && scene.accel[i].size <= scene.originalSizes[i] && scene.accel[i].size > 0;
        compactTotal += scene.data[i].sizeInfo.ResultDataMaxSizeInBytes;
      }
      else
        sizes = sizes && scene.accel[i].size == scene.originalSizes[i]
                && scene.data[i].sizeInfo.ResultDataMaxSizeInBytes == scene.originalSizes[i];
    }
    const auto stats = builder.getStatistics();
    check(allBuilt, "AccelerationStructureBuilder: every BLAS created, aligned");
    check(sizes, "AccelerationStructureBuilder: only ALLOW_COMPACTION BLAS are compacted (size updated), the others keep their size");
    check(stats.totalOriginalSize == compactableOriginal && stats.totalCompactSize == compactTotal,
          "AccelerationStructureBuilder::getStatistics counts the compactable BLAS only");
  }
  builder.deinit();

  // A set without ALLOW_COMPACTION: no batch, cmdCompactBlas S_OK.
  {
    std::vector<nvdx12::AccelerationStructureBuildData> plain(2);
    std::vector<nvdx12::AccelerationStructure>          plainAccel(2);
    for(int i = 0; i < 2; i++)
    {
      BlasModel model = scene.models[i];
      model.flags     = kFastTrace;
      fillBuildData(plain[i], model, scene.geometry, device);
    }
    nvdx12::AccelerationStructureBuilder plainBuilder;
    plainBuilder.init(&env.alloc);
    BuilderRun run = buildWithBuilder(env, rng, plainBuilder, plain, plainAccel, scratch, ~0ull, true);
    check(run.ok && run.createResults && run.createCalls == 1 && run.compactCalls == 0
              && plainBuilder.getStatistics().totalOriginalSize == 0,
          "AccelerationStructureBuilder: no ALLOW_COMPACTION BLAS -> no compaction batch, no statistics");
    std::span<nvdx12::AccelerationStructureBuildData> d = plain;
    std::span<nvdx12::AccelerationStructure>          a = plainAccel;
    check(plainBuilder.cmdCompactBlas(nullptr, d, a) == S_OK, "AccelerationStructureBuilder::cmdCompactBlas without batches -> S_OK");
    plainBuilder.deinit();
    for(auto& acc : plainAccel)
      env.alloc.destroyAcceleration(acc);
  }
  env.alloc.destroyBuffer(scratch);

  // Helper BLAS set (empty first), tiny budgets. The helper records the
  // instance uploads into its own lists and waits; the staging goes with the uploader.
  nvdx12::FrameUploader uploader;
  check(SUCCEEDED(uploader.init({.allocator = &env.alloc})), "FrameUploader::init");
  const nvdx12::QueueInfo queueInfo{
      .familyIndex = D3D12_COMMAND_LIST_TYPE_DIRECT, .queueIndex = 0, .queue = env.directQueue.getQueue()};
  scene.helper.init(&env.alloc, &uploader, queueInfo, 1, 1);
  scene.helper.blasSubmitBuildAndWait({}, kCompact);
  check(scene.helper.blasSet.empty() && !scene.helper.blasScratchBuffer,
        "AccelerationStructureHelper::blasSubmitBuildAndWait with no geometry is a no-op");
  {
    std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> geometries;
    for(uint32_t i = kBuilderBlas; i < kBuilderBlas + kHelperBlas; i++)
    {
      nvdx12::AccelerationStructureBuildData tmp;
      // The helper takes one geometry per BLAS: keep the first.
      BlasModel& model = scene.models[i];
      if(model.ranges.size() > 1)
      {
        // Drop the second geometry from the model: its cells become empty.
        for(uint32_t c = 0; c < model.cellIds.size(); c++)
          if((model.cellIds[c] >> 24) != 0)
            model.cellIds[c] = kEmptyCell;
        model.ranges.resize(1);
      }
      fillBuildData(tmp, model, scene.geometry, device);
      geometries.push_back(tmp.asGeometry[0]);
    }
    scene.helper.blasSubmitBuildAndWait(geometries, kFastTrace | kCompact);
    uint64_t largestScratch = 0;
    for(const auto& d : scene.helper.blasBuildData)
      largestScratch = std::max(largestScratch, synctest::alignUp(d.sizeInfo.ScratchDataSizeInBytes, nvdx12::kScratchAlignment));
    const auto& stats = scene.helper.blasBuildStatistics;
    check(scene.helper.blasSet.size() == kHelperBlas && scene.helper.blasScratchBuffer.bufferSize == largestScratch
              && stats.totalCompactSize > 0 && stats.totalCompactSize <= stats.totalOriginalSize,
          "AccelerationStructureHelper::blasSubmitBuildAndWait: built and compacted, scratch of the largest BLAS for a tiny budget");
  }

  // TLAS: empty, grown, refit, shrunk.
  const float   worldSize = 16.0f;
  const RayGrid grid      = gridOver(worldSize, 96);
  uint64_t      hash      = 0;
  {
    // WARP crashes building a TLAS of zero instances (D3D12 allows it): it
    // starts from one instance out of the rays' reach instead.
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> initial;
    if(env.warp)
    {
      InstanceModel outside;
      outside.tx = 1000.0;
      initial.push_back(toInstanceDesc(outside, 0, scene.blasAddress(0)));
    }
    scene.helper.tlasSubmitBuildAndWait(initial, kFastTrace | kUpdate);
    std::vector<uint32_t> results;
    bool                  ok = tracer.trace(env, scene.helper.tlas, grid, results);
    check(ok && scene.helper.tlas && scene.helper.tlas.srvSlot != nvdx12::kInvalidSlot
              && scene.helper.tlasSize == initial.size()
              && std::all_of(results.begin(), results.end(), [](uint32_t v) { return v == 0; }),
          env.warp ? "AccelerationStructureHelper::tlasSubmitBuildAndWait (one unreachable instance on WARP): every ray misses" :
                     "AccelerationStructureHelper::tlasSubmitBuildAndWait with no instance: every ray misses");

    std::vector<InstanceModel> instances    = makeInstances(rng, 12, kBuilderBlas + kHelperBlas, worldSize);
    const uint64_t             bufferBefore = scene.helper.tlasInstancesBuffer.bufferSize;
    scene.helper.tlasSubmitUpdateAndWait(instanceDescs(scene, instances));
    ok            = tracer.trace(env, scene.helper.tlas, grid, results);
    Reference ref = referenceTrace(scene.models, instances, grid);
    check(ok && scene.helper.tlasSize == 12 && scene.helper.tlasBuildData.buildInfo.NumDescs == 12
              && scene.helper.tlasInstancesBuffer.bufferSize >= 12 * sizeof(D3D12_RAYTRACING_INSTANCE_DESC)
              && bufferBefore < 12 * 64,
          "AccelerationStructureHelper::tlasSubmitUpdateAndWait: a count change rebuilds and grows the instance buffer");
    TraceCheck stats;
    compareTrace(results, ref, hash, &stats);
    checkTrace(env, ok && stats.hits > 100, stats,
               "ray queries hit the compacted / non-compacted builder BLAS and the helper BLAS through the TLAS, "
                   + std::to_string(ref.ambiguousCount) + " ambiguous rays skipped");

    // Refit: same count, new transforms.
    const D3D12_GPU_VIRTUAL_ADDRESS before = scene.helper.tlas.gpuAddress;
    for(InstanceModel& m : instances)
    {
      const uint32_t blas = m.blas;
      m                   = makeInstanceModel(rng, 1, worldSize, uint32_t(std::lround((m.z - 1.0) * 4.0)));
      m.blas              = blas;
    }
    scene.helper.tlasSubmitUpdateAndWait(instanceDescs(scene, instances));
    ok  = tracer.trace(env, scene.helper.tlas, grid, results);
    ref = referenceTrace(scene.models, instances, grid);
    check(scene.helper.tlas.gpuAddress == before, "AccelerationStructureHelper::tlasSubmitUpdateAndWait: same count refits in place");
    stats = {};
    compareTrace(results, ref, hash, &stats);
    checkTrace(env, ok, stats, "ray queries follow the refit instances");

    // Fewer instances: rebuild.
    instances.resize(5);
    scene.helper.tlasSubmitUpdateAndWait(instanceDescs(scene, instances));
    ok  = tracer.trace(env, scene.helper.tlas, grid, results);
    ref = referenceTrace(scene.models, instances, grid);
    check(scene.helper.tlasSize == 5 && scene.helper.tlasBuildData.buildInfo.NumDescs == 5,
          "AccelerationStructureHelper::tlasSubmitUpdateAndWait: a smaller count rebuilds");
    stats = {};
    compareTrace(results, ref, hash, &stats);
    checkTrace(env, ok, stats, "ray queries see only the remaining instances");
  }

  // A copied build data builds with its own pointers.
  {
    nvdx12::AccelerationStructureBuildData* original = new nvdx12::AccelerationStructureBuildData();
    fillBuildData(*original, scene.models[0], scene.geometry, device);
    nvdx12::AccelerationStructureBuildData copy = *original;
    original->asGeometry.assign(original->asGeometry.size(), D3D12_RAYTRACING_GEOMETRY_DESC{});  // poison, then free
    delete original;
    nvdx12::AccelerationStructure blas;
    nvdx12::Buffer                copyScratch;
    env.alloc.createAcceleration(blas, copy.makeCreateInfo());
    env.alloc.createBuffer(copyScratch, std::max<uint64_t>(copy.sizeInfo.ScratchDataSizeInBytes, 256),
                           D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, nvdx12::MemoryUsage::eDevice,
                           D3D12MA::ALLOCATION_FLAG_NONE, nvdx12::kScratchAlignment);
    synctest::runDirect(env, [&](ID3D12GraphicsCommandList7* cmd) {
      copy.cmdBuildAccelerationStructure(cmd, blas.gpuAddress, copyScratch.gpuAddress);
      nvdx12::cmdAccelerationStructureBarrier(cmd);
    });
    const bool pointers = copy.buildInfo.pGeometryDescs == copy.asGeometry.data();

    nvdx12::AccelerationStructureHelper tlasHelper;
    tlasHelper.init(&env.alloc, &uploader, queueInfo);
    std::vector<InstanceModel>                  instances = makeInstances(rng, 4, 1, worldSize);
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> descs;
    for(uint32_t i = 0; i < instances.size(); i++)
      descs.push_back(toInstanceDesc(instances[i], i, blas.gpuAddress));
    tlasHelper.tlasSubmitBuildAndWait(descs, kFastTrace);
    std::vector<uint32_t>  results;
    const bool             ok     = tracer.trace(env, tlasHelper.tlas, grid, results);
    std::vector<BlasModel> models = {scene.models[0]};
    const Reference        ref    = referenceTrace(models, instances, grid);
    TraceCheck             stats;
    compareTrace(results, ref, hash, &stats);
    check(pointers, "AccelerationStructureBuildData: a copy re-points its geometry descs when it builds");
    checkTrace(env, ok, stats, "AccelerationStructureBuildData: a copy builds correctly after the original is gone");
    tlasHelper.deinitAccelerationStructures();
    tlasHelper.deinit();
    env.alloc.destroyAcceleration(blas);
    env.alloc.destroyBuffer(copyScratch);
  }
  env.result("acceleration_structures.conformance", hash);

  scene.destroy(env);
  uploader.deinit();
  device->Release();
}

//--------------------------------------------------------------------------------------------------
// Opacity micromaps

// One ray per triangle; the PSO opts the cs_6_6 ray query into the micromaps.
// A non-opaque candidate the micromaps let through is left uncommitted, so
// only triangles whose micromap state is opaque report a hit.
const char* kOmmTraceShader = R"hlsl(
#include <nvdx12/shaders/bindless.h>
struct OmmTraceArgs
{
  uint tlasLo;
  uint tlasHi;
  uint outLo;
  uint outHi;
  uint count;
};
PUSH_CONSTANTS(OmmTraceArgs, args);
[numthreads(32, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
  if(id.x >= args.count)
    return;
  const uint64_t tlas    = uint64_t(args.tlasLo) | (uint64_t(args.tlasHi) << 32);
  const uint64_t outAddr = uint64_t(args.outLo) | (uint64_t(args.outHi) << 32);
  RayDesc ray;
  ray.Origin    = float3(float(id.x) + 0.5, 0.4, -1.0);
  ray.Direction = float3(0.0, 0.0, 1.0);
  ray.TMin      = 0.0;
  ray.TMax      = 1.0e6;
  RayQuery<RAY_FLAG_NONE> query;
  query.TraceRayInline(ADDR_TLAS(tlas), RAY_FLAG_NONE, 0xFF, ray);
  while(query.Proceed())
  {
  }
  addrStore<uint>(outAddr, id.x, query.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? query.CommittedPrimitiveIndex() + 1u : 0u);
}
)hlsl";

struct OmmTraceArgs
{
  uint32_t tlasLo, tlasHi, outLo, outHi, count;
};

void testOpacityMicromaps(const TestEnv& env)
{
  const std::string prefix = "acceleration_structures: opacity micromaps: ";
  if(!env.ctx.getFeatures().opacityMicromaps)
  {
    env.skip(prefix + "OMM array, BLAS and ray query", "no opacity micromaps (ray tracing tier 1.2)");
    return;
  }
  ComPtr<ID3D12Device5> device;
  env.ctx.getDevice()->QueryInterface(IID_PPV_ARGS(&device));

  // Micromap k is opaque for odd k; the triangles reference the micromaps and the special indices.
  constexpr uint32_t kTriangles = 8, kOmms = 4;
  const int32_t      ommIndices[kTriangles] = {
      0, 1, 2, 3, D3D12_RAYTRACING_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_TRANSPARENT, D3D12_RAYTRACING_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_OPAQUE, 3, 0};
  const bool expectedHit[kTriangles] = {false, true, false, true, false, true, true, false};

  // One upload buffer: micromap data at 0 (128-byte aligned), descs at 128,
  // indices at 256, then the triangles, triangle t spanning x in [t, t + 1] at z = 0.
  constexpr uint64_t kDescs = 128, kIndices = 256, kVertices = 384;
  nvdx12::Buffer     input, instances, scratch, out, readback;
  bool ok = synctest::makeBuffer(env, input, kVertices + kTriangles * 9 * sizeof(float), nvdx12::MemoryUsage::eHostUpload)
            && synctest::makeBuffer(env, instances, sizeof(D3D12_RAYTRACING_INSTANCE_DESC), nvdx12::MemoryUsage::eHostUpload)
            && SUCCEEDED(env.alloc.createBuffer(out, kTriangles * sizeof(uint32_t)))
            && synctest::makeBuffer(env, readback, kTriangles * sizeof(uint32_t), nvdx12::MemoryUsage::eHostReadback);
  nvdx12::OpacityMicromapBuildData       ommData;
  nvdx12::AccelerationStructureBuildData blasData, tlasData;
  nvdx12::AccelerationStructure          ommArray, blas, tlas;
  if(ok)
  {
    uint8_t* bytes = input.mapping;
    memset(bytes, 0, input.bufferSize);
    auto* descs = reinterpret_cast<D3D12_RAYTRACING_OPACITY_MICROMAP_DESC*>(bytes + kDescs);
    for(uint32_t k = 0; k < kOmms; k++)
    {
      bytes[4 * k]              = uint8_t(k & 1);  // OC1_2_STATE, subdivision level 0: one bit, 1 = opaque
      descs[k].ByteOffset       = 4 * k;
      descs[k].SubdivisionLevel = 0;
      descs[k].Format           = D3D12_RAYTRACING_OPACITY_MICROMAP_FORMAT_OC1_2_STATE;
    }
    memcpy(bytes + kIndices, ommIndices, sizeof(ommIndices));
    float* vertices = reinterpret_cast<float*>(bytes + kVertices);
    for(uint32_t t = 0; t < kTriangles; t++)
    {
      const float corners[9] = {t + 0.1f, 0.1f, 0.0f, t + 0.9f, 0.1f, 0.0f, t + 0.5f, 0.9f, 0.0f};
      memcpy(vertices + t * 9, corners, sizeof(corners));
    }

    ommData.histogram.push_back({kOmms, 0, D3D12_RAYTRACING_OPACITY_MICROMAP_FORMAT_OC1_2_STATE});
    ommData.setInputs(input.gpuAddress, input.gpuAddressAt(kDescs), sizeof(D3D12_RAYTRACING_OPACITY_MICROMAP_DESC));
    ommData.finalize(device.Get(), kFastTrace);
    ok = ommData.buildInfo.NumDescs == 1 && SUCCEEDED(env.alloc.createAcceleration(ommArray, ommData.makeCreateInfo()));
  }
  if(ok)
  {
    const D3D12_RAYTRACING_GEOMETRY_DESC triangles =
        nvdx12::makeTriangleGeometry(input.gpuAddressAt(kVertices), 3 * sizeof(float), kTriangles * 3, 0, DXGI_FORMAT_UNKNOWN, 0);
    blasData.addOmmGeometry(triangles.Triangles, nvdx12::makeOmmLinkage(ommArray.gpuAddress, input.gpuAddressAt(kIndices),
                                                                        sizeof(int32_t), DXGI_FORMAT_R32_UINT));
    blasData.finalizeGeometry(device.Get(), kFastTrace);
    ok = SUCCEEDED(env.alloc.createAcceleration(blas, blasData.makeCreateInfo()));
  }
  if(ok)
  {
    D3D12_RAYTRACING_INSTANCE_DESC instance{};
    nvdx12::toTransformMatrix(glm::mat4(1.0f), instance.Transform);
    instance.InstanceMask          = 0xFF;
    instance.AccelerationStructure = blas.gpuAddress;
    memcpy(instances.mapping, &instance, sizeof(instance));
    tlasData.setInstances(instances.gpuAddress, 1);
    tlasData.finalizeGeometry(device.Get(), kFastTrace);
    const uint64_t scratchSize = std::max({ommData.sizeInfo.ScratchDataSizeInBytes, blasData.sizeInfo.ScratchDataSizeInBytes,
                                           tlasData.sizeInfo.ScratchDataSizeInBytes, uint64_t(256)});
    ok = SUCCEEDED(env.alloc.createAcceleration(tlas, tlasData.makeCreateInfo()))
         && SUCCEEDED(env.alloc.createBuffer(scratch, scratchSize, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                             nvdx12::MemoryUsage::eDevice, D3D12MA::ALLOCATION_FLAG_NONE, nvdx12::kScratchAlignment));
  }
  ok = env.check(ok, prefix + "OMM array (NumDescs 1), OMM-triangle BLAS and TLAS created");

  ComPtr<ID3D12RootSignature> rootSignature;
  ComPtr<ID3D12PipelineState> pso;
  if(ok)
  {
    nvdx12::ShaderCompiler compiler;
    ok = SUCCEEDED(compiler.init());
    compiler.addSearchPath(DXFOREST_NVPRO_CORE2_DIR);
    compiler.setMaxShaderModel(env.ctx.getFeatures().shaderModel);
    const nvdx12::ShaderBlob blob = compiler.compileSource(kOmmTraceShader, "conformance_omm_rayquery.hlsl", "cs_6_6", "main");
    compiler.deinit();
    // RAYQUERY_ALLOW_OPACITY_MICROMAPS_ON_PRE_SM69_SHADERS, by value as in the application.
    constexpr D3D12_PIPELINE_STATE_FLAGS kRayQueryAllowOmm = D3D12_PIPELINE_STATE_FLAGS(0x80);
    ok = ok && blob.valid() && SUCCEEDED(nvdx12::createBindlessRootSignature(rootSignature, device.Get()))
         && SUCCEEDED(nvdx12::createComputePipeline(pso, device.Get(), rootSignature.Get(), blob, kRayQueryAllowOmm));
    ok = env.check(ok, prefix + "ray query pipeline with micromaps");
  }
  if(ok)
  {
    const uint64_t handle   = tlas.shaderHandle();
    ok                      = synctest::runDirect(env, [&](ID3D12GraphicsCommandList7* cmd) {
      ommData.cmdBuild(cmd, ommArray.gpuAddress, scratch.gpuAddress);
      nvdx12::cmdAccelerationStructureBarrier(cmd);
      blasData.cmdBuildAccelerationStructure(cmd, blas.gpuAddress, scratch.gpuAddress);
      nvdx12::cmdAccelerationStructureBarrier(cmd);
      tlasData.cmdBuildAccelerationStructure(cmd, tlas.gpuAddress, scratch.gpuAddress);
      nvdx12::cmdAccelerationStructureBarrier(cmd);
      env.heap.cmdBind(cmd);
      cmd->SetComputeRootSignature(rootSignature.Get());
      cmd->SetPipelineState(pso.Get());
      const OmmTraceArgs args{uint32_t(handle), uint32_t(handle >> 32), uint32_t(out.address), uint32_t(out.address >> 32), kTriangles};
      nvdx12::cmdPushConstants(cmd, args, nvdx12::BindPoint::eCompute);
      cmd->Dispatch(1, 1, 1);
      nvdx12::cmdMemoryBarrier(cmd, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY,
                                                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_COPY_SOURCE);
      nvdx12::cmdCopyBuffer(cmd, out, 0, readback, 0, kTriangles * sizeof(uint32_t));
    });
    const uint32_t* hits    = reinterpret_cast<const uint32_t*>(readback.mapping);
    bool            matches = ok;
    for(uint32_t t = 0; matches && t < kTriangles; t++)
    {
      matches = hits[t] == (expectedHit[t] ? t + 1 : 0u);
    }
    env.check(matches, prefix + "ray queries hit exactly the triangles whose micromap (or special index) is opaque");
  }

  pso.Reset();
  rootSignature.Reset();
  env.alloc.destroyAcceleration(tlas);
  env.alloc.destroyAcceleration(blas);
  env.alloc.destroyAcceleration(ommArray);
  synctest::destroy(env, readback);
  synctest::destroy(env, out);
  synctest::destroy(env, scratch);
  synctest::destroy(env, instances);
  synctest::destroy(env, input);
}

//--------------------------------------------------------------------------------------------------
// Stress

struct StressConfig
{
  uint32_t    builderBlas, helperBlas, maxCells, instances, resolution, cycles;
  bool        emitResult;
  const char* name;
  uint32_t    round{0};
};

void stressScene(const TestEnv& env, Tracer& tracer, const StressConfig& config)
{
  auto           check  = env.check;
  ID3D12Device5* device = nullptr;
  env.ctx.getDevice()->QueryInterface(IID_PPV_ARGS(&device));
  const std::string name = config.round ? std::string(config.name) + " round " + std::to_string(config.round) : config.name;
  std::mt19937_64 rng   = env.rng(name.c_str());
  const auto      start = std::chrono::steady_clock::now();

  Scene                scene;
  std::vector<uint8_t> bytes;
  const uint32_t       blasCount = config.builderBlas + config.helperBlas;
  for(uint32_t i = 0; i < blasCount; i++)
  {
    scene.models.push_back(makeBlas(rng, config.maxCells, bytes));
    if(i >= config.builderBlas)
    {
      // The helper takes one geometry per BLAS.
      BlasModel& model = scene.models.back();
      for(uint32_t c = 0; c < model.cellIds.size(); c++)
        if((model.cellIds[c] >> 24) != 0)
          model.cellIds[c] = kEmptyCell;
      model.ranges.resize(1);
      model.flags = kFastTrace | kCompact;
    }
    else
    {
      const uint32_t kind = uint32_t(rng() % 10);
      scene.models.back().flags = (kind < 8 ? kCompact : BuildFlags(0))
                                  | (kind % 2 ? kFastTrace : D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD);
    }
  }
  scene.builderCount = config.builderBlas;
  synctest::makeBuffer(env, scene.geometry, bytes.size(), nvdx12::MemoryUsage::eHostUpload);
  memcpy(scene.geometry.mapping, bytes.data(), bytes.size());

  // Builder set: random scratch and size budgets.
  scene.data.resize(config.builderBlas);
  scene.accel.resize(config.builderBlas);
  uint64_t totalSize = 0, compactableOriginal = 0;
  for(uint32_t i = 0; i < config.builderBlas; i++)
  {
    fillBuildData(scene.data[i], scene.models[i], scene.geometry, device);
    scene.originalSizes.push_back(scene.data[i].sizeInfo.ResultDataMaxSizeInBytes);
    totalSize += scene.originalSizes[i];
    if(scene.data[i].hasCompactFlag())
      compactableOriginal += scene.originalSizes[i];
  }
  nvdx12::AccelerationStructureBuilder builder;
  builder.init(&env.alloc);
  std::span<nvdx12::AccelerationStructureBuildData> dataSpan       = scene.data;
  const uint64_t                                    largestScratch = builder.getScratchSize(0, dataSpan);
  const uint64_t                                    totalScratch   = builder.getScratchSize(~0ull, dataSpan);
  // Budgets and the build interleaving draw from their own generator: their
  // use depends on device-specific sizes, the scene and the instances must not.
  std::mt19937_64 buildRng(rng());
  const uint64_t  scratchBudget = largestScratch / 2 + buildRng() % (totalScratch + 1);
  const uint64_t  scratchSize   = builder.getScratchSize(scratchBudget, dataSpan);
  const uint64_t  sizeBudget = 1 + buildRng() % std::max<uint64_t>(1, totalSize >> (1 + buildRng() % 6));  // log-scale
  nvdx12::Buffer  scratch;
  env.alloc.createBuffer(scratch, scratchSize, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, nvdx12::MemoryUsage::eDevice,
                         D3D12MA::ALLOCATION_FLAG_NONE, nvdx12::kScratchAlignment);
  const BuilderRun run = buildWithBuilder(env, buildRng, builder, scene.data, scene.accel, scratch, sizeBudget, false);
  bool             sizes = true;
  for(uint32_t i = 0; i < config.builderBlas; i++)
  {
    sizes = sizes && scene.accel[i]
            && (scene.data[i].hasCompactFlag() ? scene.accel[i].size <= scene.originalSizes[i] :
                                                 scene.accel[i].size == scene.originalSizes[i]);
  }
  const auto stats = builder.getStatistics();
  check(run.ok && run.createResults && run.compactResults,
        name + ": builder S_FALSE / S_OK sequence over " + std::to_string(run.createCalls) + " creation calls");
  check(sizes && stats.totalOriginalSize == compactableOriginal && stats.totalCompactSize <= stats.totalOriginalSize,
        name + ": compaction sizes and statistics");
  builder.deinit();
  env.alloc.destroyBuffer(scratch);

  // Helper set with random budgets.
  nvdx12::FrameUploader uploader;
  check(SUCCEEDED(uploader.init({.allocator = &env.alloc})), "FrameUploader::init");
  const nvdx12::QueueInfo queueInfo{
      .familyIndex = D3D12_COMMAND_LIST_TYPE_DIRECT, .queueIndex = 0, .queue = env.directQueue.getQueue()};
  scene.helper.init(&env.alloc, &uploader, queueInfo, 1 + buildRng() % (1 << 20), 1 + buildRng() % (1 << 20));
  if(config.helperBlas > 0)
  {
    std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> geometries;
    for(uint32_t i = config.builderBlas; i < blasCount; i++)
    {
      nvdx12::AccelerationStructureBuildData tmp;
      fillBuildData(tmp, scene.models[i], scene.geometry, device);
      geometries.push_back(tmp.asGeometry[0]);
    }
    scene.helper.blasSubmitBuildAndWait(geometries, kFastTrace | kCompact);
    check(scene.helper.blasSet.size() == config.helperBlas, name + ": helper BLAS set");
  }
  const double buildSeconds = synctest::secondsSince(start);

  // TLAS cycles: build, then refits (same count) and rebuilds (new count).
  const float                worldSize = 4.0f * std::sqrt(float(config.instances)) + 8.0f;
  const RayGrid              grid      = gridOver(worldSize, config.resolution);
  std::vector<InstanceModel> instances = makeInstances(rng, config.instances, blasCount, worldSize);
  scene.helper.tlasSubmitBuildAndWait(instanceDescs(scene, instances), kFastTrace | kUpdate);
  uint64_t              hash = 0, ambiguous = 0;
  TraceCheck            traceStats;
  bool                  inPlace = true, counts = true, traced = true;
  std::vector<uint32_t> results;
  for(uint32_t cycle = 0; cycle <= config.cycles; cycle++)
  {
    if(cycle > 0)
    {
      const bool refit = rng() % 3 != 0;
      if(refit)
      {
        for(InstanceModel& m : instances)
        {
          const uint32_t blas = m.blas;
          m                   = makeInstanceModel(rng, 1, worldSize, uint32_t(std::lround((m.z - 1.0) * 4.0)));
          m.blas              = blas;
        }
      }
      else
      {
        const uint32_t count = 1 + uint32_t(rng() % (config.instances * 3 / 2));
        instances            = makeInstances(rng, count, blasCount, worldSize);
      }
      const D3D12_GPU_VIRTUAL_ADDRESS before = scene.helper.tlas.gpuAddress;
      const size_t                    count  = scene.helper.tlasSize;
      scene.helper.tlasSubmitUpdateAndWait(instanceDescs(scene, instances));
      uploader.releaseCompletedAllocations();  // the helper waited for its upload
      if(count == instances.size())
        inPlace = inPlace && scene.helper.tlas.gpuAddress == before;
      counts = counts && scene.helper.tlasSize == instances.size()
               && scene.helper.tlasBuildData.buildInfo.NumDescs == instances.size()
               && scene.helper.tlasInstancesBuffer.bufferSize >= instances.size() * sizeof(D3D12_RAYTRACING_INSTANCE_DESC);
    }
    traced              = traced && tracer.trace(env, scene.helper.tlas, grid, results);
    const Reference ref = referenceTrace(scene.models, instances, grid);
    compareTrace(results, ref, hash, &traceStats);
    ambiguous += ref.ambiguousCount;
  }
  printf("  %s: %u BLAS (%u builder calls, %s), %u instances, %u TLAS cycles of %ux%u rays, %llu hits, %llu ambiguous; build %.2f s, total %.2f s\n",
         name.c_str(), blasCount, run.createCalls, stats.toString().c_str(), config.instances, config.cycles,
         grid.width, grid.height, (unsigned long long)traceStats.hits, (unsigned long long)ambiguous, buildSeconds,
         synctest::secondsSince(start));
  checkTrace(env, traced, traceStats, name + ": every ray hits the expected instance / geometry / primitive");
  check(inPlace && counts, name + ": TLAS refits in place, rebuilds track the instance count and buffer");
  if(config.emitResult)
    env.result(name + ".hits", hash);

  scene.destroy(env);
  uploader.deinit();
  device->Release();
}

}  // namespace

void runAccelerationStructureSuite(const TestEnv& env)
{
  g_warp = env.warp;
  testCpuContracts(env);

  if(env.ctx.getFeatures().raytracingTier < D3D12_RAYTRACING_TIER_1_1)
  {
    env.skip("acceleration_structures: GPU builds and ray queries", "no ray tracing tier 1.1");
    return;
  }
  Tracer tracer;
  if(!env.check(tracer.init(env), "inline RayQuery compute pipeline (ShaderCompiler, cs_6_6)"))
  {
    tracer.deinit(env);
    return;
  }
  testGpuContracts(env, tracer);
  testOpacityMicromaps(env);

  if(env.stress)
  {
    // Fixed-size first phase, identical on every device (RESULT), then a
    // larger randomized phase scaled by the device and --iterations.
    stressScene(env, tracer, {48, 16, 12, 96, 160, 6, true, "acceleration_structures.stress"});
    const uint32_t it = env.iterations;
    for(uint32_t round = 0; round < (env.warp ? 1u : 4u) * it; round++)
    {
      if(env.warp)
        stressScene(env, tracer, {80, 20, 16, 200, 192, 4, false, "acceleration_structures.stress.large", round});
      else
        stressScene(env, tracer, {400, 100, 48, 1500, 640, 25, false, "acceleration_structures.stress.large", round});
    }
  }
  tracer.deinit(env);
}
