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

// GLSL vocabulary of shaders/glsl_compat.h, run on the device:
// - bitfieldExtract / bitfieldInsert at the edges HLSL's 5-bit shift masks
//   change (bits == 0, bits == 32), with GLSL results;
// - inverse(mat4) against the identity;
// - at wave size 32: subgroupBallotInclusiveBitCount / ExclusiveBitCount
//   count the bits at or below / below the lane, subgroupInclusiveAdd
//   evaluates its argument once, and gl_SubgroupID is wave-uniform with
//   SUBGROUP_SIZE invocations per subgroup;
// - ShaderCompiler calls the compile callback once per successful compilation.

#include "conformance.hpp"
#include "upload_test_util.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

#include <nvdx12/barriers.hpp>
#include <nvdx12/commands.hpp>
#include <nvdx12/compute_pipeline.hpp>
#include <nvdx12/pipeline.hpp>
#include <nvdx12/shader_compiler.hpp>

namespace {

using nvdx12::ComPtr;
using uptest::Direct;

constexpr std::string_view kCompatShaders = R"hlsl(
#include "glsl_compat.h"
struct CompatArgs
{
  uint dstSlot;  // raw UAV of the output buffer
  uint zero;     // 0, keeps the inputs out of constant folding
  uint pad0;
  uint pad1;
};
PUSH_CONSTANTS(CompatArgs, args);

[numthreads(1, 1, 1)]
void csScalar()
{
  RWByteAddressBuffer dst = ResourceDescriptorHeap[args.dstSlot];
  uint z = args.zero;
  uint o[9];
  o[0] = bitfieldExtract(0xDEADBEEFu ^ z, 0, 32);
  o[1] = bitfieldExtract(0xDEADBEEFu ^ z, 4, int(z));
  o[2] = bitfieldExtract(0xDEADBEEFu ^ z, 4, 8);
  o[3] = uint(bitfieldExtract(int(0xDEADBEEFu ^ z), 0, 32));
  o[4] = uint(bitfieldExtract(int(0xDEADBEEFu ^ z), 8, int(z)));
  o[5] = uint(bitfieldExtract(int(0x000000F0u ^ z), 4, 4));
  o[6] = bitfieldInsert(0x12345678u ^ z, 0xCAFEBABEu, 0, 32);
  o[7] = bitfieldInsert(0x12345678u ^ z, 0xFu, 8, int(z));
  o[8] = bitfieldInsert(0x12345678u ^ z, 0xAu, 8, 4);
  for(uint i = 0; i < 9; i++)
    dst.Store(4 * i, o[i]);

  float f = float(z);
  mat4  m = mat4Cols(vec4(2.0 + f, 1.0, 0.0, 0.5), vec4(0.0, 3.0, 1.0, 0.0), vec4(1.0, 0.0, 4.0, 0.0),
                     vec4(0.25, 0.0, 0.0, 1.0));
  mat4  inv = inverse(m);
  for(uint c = 0; c < 4; c++)
    dst.Store4(64 + 16 * c, asuint(inv.c[c]));
}

COMPUTE_ENTRY(csWave, 128, 1, 1)
{
  RWByteAddressBuffer dst    = ResourceDescriptorHeap[args.dstSlot];
  uint4               ballot = subgroupBallot(gl_SubgroupInvocationID % 3u == 0u);
  uint4               o;
  o.x = gl_SubgroupInvocationID | (gl_SubgroupSize << 16);
  o.y = subgroupBallotInclusiveBitCount(ballot) | (subgroupBallotExclusiveBitCount(ballot) << 16);
  o.z = gl_SubgroupID;
  // An argument with a side effect: subgroupInclusiveAdd evaluates it once.
  uint lane = gl_SubgroupInvocationID;
  uint sum  = subgroupInclusiveAdd(lane++);
  o.w       = (WaveActiveAllEqual(gl_SubgroupID) ? 1u : 0u) | (sum << 8) | ((lane - gl_SubgroupInvocationID) << 24);
  dst.Store4(16 * gl_LocalInvocationIndex, o);
}
)hlsl";

struct CompatArgs
{
  uint32_t dstSlot;
  uint32_t zero;
  uint32_t pad0;
  uint32_t pad1;
};

constexpr uint32_t kWaveThreads = 128;
constexpr uint32_t kWaveSize    = 32;  // SUBGROUP_SIZE of glsl_compat.h

// Runs `pso` once and reads `bytes` of its output back.
bool runKernel(const TestEnv&       env,
               Direct&              direct,
               ID3D12RootSignature* rootSignature,
               ID3D12PipelineState* pso,
               nvdx12::Buffer&      output,
               nvdx12::Buffer&      readback,
               uint32_t             groups,
               uint64_t             bytes)
{
  nvdx12::SemaphoreState      state;
  ID3D12GraphicsCommandList7* cmd = direct.begin(state);
  if(cmd == nullptr)
    return false;
  env.heap.cmdBind(cmd);
  cmd->SetComputeRootSignature(rootSignature);
  cmd->SetPipelineState(pso);
  nvdx12::cmdPushConstants(cmd, CompatArgs{output.uavSlot, 0, 0, 0}, nvdx12::BindPoint::eCompute);
  cmd->Dispatch(groups, 1, 1);
  nvdx12::cmdMemoryBarrier(cmd, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY,
                           D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_COPY_SOURCE);
  nvdx12::cmdCopyBuffer(cmd, output, 0, readback, 0, bytes);
  return direct.submit(cmd, state);
}

void testScalar(const TestEnv&       env,
                Direct&              direct,
                ID3D12RootSignature* rootSignature,
                ID3D12PipelineState* pso,
                nvdx12::Buffer&      output,
                nvdx12::Buffer&      readback)
{
  const auto check = env.check;
  if(!check(runKernel(env, direct, rootSignature, pso, output, readback, 1, 128), "glsl_compat: scalar kernel ran"))
    return;
  const uint32_t* u = reinterpret_cast<const uint32_t*>(readback.mapping);
  check(u[0] == 0xDEADBEEFu, "glsl_compat: uint bitfieldExtract(v, 0, 32) returns v");
  check(u[1] == 0u, "glsl_compat: uint bitfieldExtract with bits 0 returns 0");
  check(u[2] == 0xEEu, "glsl_compat: uint bitfieldExtract(v, 4, 8)");
  check(u[3] == 0xDEADBEEFu, "glsl_compat: int bitfieldExtract(v, 0, 32) returns v");
  check(u[4] == 0u, "glsl_compat: int bitfieldExtract with bits 0 returns 0");
  check(u[5] == 0xFFFFFFFFu, "glsl_compat: int bitfieldExtract sign-extends the field");
  check(u[6] == 0xCAFEBABEu, "glsl_compat: bitfieldInsert with bits 32 replaces the whole value");
  check(u[7] == 0x12345678u, "glsl_compat: bitfieldInsert with bits 0 returns base");
  check(u[8] == 0x12345A78u, "glsl_compat: bitfieldInsert(base, 0xA, 8, 4)");
  env.result("glsl_compat.bitfield_results", hashBytes(u, 9 * sizeof(uint32_t)));

  // m * inverse(m) == identity; m in columns, as the shader builds it.
  const float m[4][4] = {{2.0f, 1.0f, 0.0f, 0.5f}, {0.0f, 3.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 4.0f, 0.0f}, {0.25f, 0.0f, 0.0f, 1.0f}};
  float inv[4][4];
  std::memcpy(inv, static_cast<const uint8_t*>(readback.mapping) + 64, sizeof(inv));
  float maxError = 0.0f;
  for(int row = 0; row < 4; row++)
  {
    for(int col = 0; col < 4; col++)
    {
      float sum = 0.0f;
      for(int k = 0; k < 4; k++)
        sum += m[k][row] * inv[col][k];
      maxError = std::fmax(maxError, std::fabs(sum - (row == col ? 1.0f : 0.0f)));
    }
  }
  check(maxError < 1e-5f, "glsl_compat: m * inverse(m) is the identity");
}

void testWave(const TestEnv&       env,
              Direct&              direct,
              ID3D12RootSignature* rootSignature,
              ID3D12PipelineState* pso,
              nvdx12::Buffer&      output,
              nvdx12::Buffer&      readback)
{
  const auto check = env.check;
  if(!check(runKernel(env, direct, rootSignature, pso, output, readback, 1, kWaveThreads * 16), "glsl_compat: wave kernel ran"))
    return;
  const uint32_t* u          = reinterpret_cast<const uint32_t*>(readback.mapping);
  bool            countsOk   = true;
  bool            uniformOk  = true;
  bool            prefixOk   = true;
  uint32_t        perID[8]   = {};
  bool            idInRange  = true;
  bool            waveSizeOk = true;
  for(uint32_t i = 0; i < kWaveThreads; i++)
  {
    const uint32_t lane      = u[4 * i] & 0xFFFFu;
    const uint32_t waveSize  = u[4 * i] >> 16;
    const uint32_t inclusive = u[4 * i + 1] & 0xFFFFu;
    const uint32_t exclusive = u[4 * i + 1] >> 16;
    const uint32_t id        = u[4 * i + 2];
    waveSizeOk               = waveSizeOk && waveSize == kWaveSize;
    // Lanes 0, 3, 6, ... are set: lane / 3 + 1 at or below the lane, (lane + 2) / 3 below it.
    countsOk  = countsOk && inclusive == lane / 3 + 1 && exclusive == (lane + 2) / 3;
    uniformOk = uniformOk && (u[4 * i + 3] & 0xFFu) == 1u;
    // The inclusive sum of the lane indices up to this lane, the argument incremented once.
    prefixOk  = prefixOk && ((u[4 * i + 3] >> 8) & 0xFFFFu) == lane * (lane + 1) / 2 && (u[4 * i + 3] >> 24) == 1u;
    idInRange = idInRange && id < kWaveThreads / kWaveSize;
    if(id < 8)
      perID[id]++;
  }
  bool perIdOk = idInRange;
  for(uint32_t id = 0; id < kWaveThreads / kWaveSize; id++)
    perIdOk = perIdOk && perID[id] == kWaveSize;
  check(waveSizeOk, "glsl_compat: COMPUTE_ENTRY runs at SUBGROUP_SIZE");
  check(countsOk, "glsl_compat: subgroupBallotInclusiveBitCount / ExclusiveBitCount count the bits at or below / below the lane");
  check(uniformOk, "glsl_compat: gl_SubgroupID is wave-uniform");
  check(prefixOk, "glsl_compat: subgroupInclusiveAdd sums up to the lane and evaluates its argument once");
  check(perIdOk, "glsl_compat: each gl_SubgroupID in [0, gl_NumSubgroups) has SUBGROUP_SIZE invocations");
}

}  // namespace

void runGlslCompatSuite(const TestEnv& env)
{
  const auto check = env.check;

  nvdx12::ShaderCompiler compiler;
  if(!check(SUCCEEDED(compiler.init()), "glsl_compat: ShaderCompiler::init"))
    return;
  compiler.addSearchPath(DXFOREST_SHADER_DIR);
  compiler.addSearchPath(DXFOREST_NVPRO_CORE2_DIR);
  compiler.setMaxShaderModel(env.ctx.getFeatures().shaderModel);
  compiler.setCacheEnabled(false);
  std::atomic<uint32_t> callbacks{0};
  compiler.setCompileCallback([&callbacks](const std::filesystem::path&, const void* dxil, size_t dxilSize) {
    if(dxil != nullptr && dxilSize > 0)
      callbacks++;
  });

  ID3D12Device* device = env.ctx.getDevice();
  const nvdx12::ShaderBlob scalarBlob = compiler.compileSource(kCompatShaders, "conformance_glsl_compat.hlsl", "cs_6_6", "csScalar");
  const nvdx12::ShaderBlob waveBlob = compiler.compileSource(kCompatShaders, "conformance_glsl_compat.hlsl", "cs_6_6", "csWave");
  if(!scalarBlob.valid())
    printf("%s\n", scalarBlob.errors.c_str());
  if(!waveBlob.valid())
    printf("%s\n", waveBlob.errors.c_str());
  check(scalarBlob.valid() && waveBlob.valid() && callbacks.load() == 2,
        "glsl_compat: shaders compile, the compile callback runs once per compilation");
  compiler.setCompileCallback(nullptr);

  D3D12_FEATURE_DATA_D3D12_OPTIONS1 options1{};
  const bool wave32 = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &options1, sizeof(options1)))
                      && options1.WaveLaneCountMin <= kWaveSize && kWaveSize <= options1.WaveLaneCountMax;

  ComPtr<ID3D12RootSignature> rootSignature;
  ComPtr<ID3D12PipelineState> scalarPso, wavePso;
  Direct                      direct(env);
  nvdx12::Buffer              output, readback;
  constexpr uint64_t          kBytes = kWaveThreads * 16;
  if(check(scalarBlob.valid() && SUCCEEDED(nvdx12::createBindlessRootSignature(rootSignature, device))
               && SUCCEEDED(nvdx12::createComputePipeline(scalarPso, device, rootSignature.Get(), scalarBlob))
               && direct.init() && SUCCEEDED(env.alloc.createBuffer(output, kBytes)) && output.uavSlot != nvdx12::kInvalidSlot
               && SUCCEEDED(env.alloc.createBuffer(readback, kBytes, D3D12_RESOURCE_FLAG_NONE, nvdx12::MemoryUsage::eHostReadback)),
           "glsl_compat: pipeline and buffers"))
  {
    testScalar(env, direct, rootSignature.Get(), scalarPso.Get(), output, readback);
    if(!wave32)
    {
      env.skip("glsl_compat: wave helpers at SUBGROUP_SIZE", "the device has no 32-lane waves");
    }
    else if(check(waveBlob.valid() && SUCCEEDED(nvdx12::createComputePipeline(wavePso, device, rootSignature.Get(), waveBlob)),
                  "glsl_compat: wave pipeline"))
    {
      testWave(env, direct, rootSignature.Get(), wavePso.Get(), output, readback);
    }
  }
  direct.deinit();
  env.alloc.destroyBuffer(readback);
  env.alloc.destroyBuffer(output);
  wavePso.Reset();
  scalarPso.Reset();
  rootSignature.Reset();
  compiler.deinit();
}
