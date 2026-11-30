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

#include "allocator_test_util.hpp"

#include <cstdio>

#include <nvdx12/compute_pipeline.hpp>
#include <nvdx12/descriptor_heap.hpp>
#include <nvdx12/shader_compiler.hpp>

namespace alloctest {

namespace {

// patternWord must match allocator_test_util.hpp.
const char* kPatternShader = R"(
#ifdef USE_PUSH_DATA
ByteAddressBuffer g_push : register(t0, space0);
uint arg(uint i) { return g_push.Load(i * 4); }
#else
struct Args { uint addrLo; uint addrHi; uint count; uint seed; };
ConstantBuffer<Args> g_args : register(b0, space0);
uint arg(uint i) { return i == 0 ? g_args.addrLo : i == 1 ? g_args.addrHi : i == 2 ? g_args.count : g_args.seed; }
#endif

uint patternWord(uint seed, uint i)
{
  uint x = seed ^ (i * 0x9E3779B1u);
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
  const uint count = arg(2);
  if(tid.x >= count)
    return;
  RWByteAddressBuffer dst = ResourceDescriptorHeap[arg(1)];
  const uint seed = arg(3);
  uint value = patternWord(seed, tid.x);
#ifdef USE_PUSH_DATA
  if(seed == 0)
    value = arg(4 + tid.x);
#endif
  dst.Store(arg(0) + tid.x * 4, value);
}
)";

}  // namespace

bool CommandRing::init(const TestEnv& env, uint32_t count)
{
  m_env = &env;
  m_slots.resize(count);
  ID3D12Device* device = env.ctx.getDevice();
  for(Slot& slot : m_slots)
  {
    if(FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&slot.allocator))))
      return false;
    ComPtr<ID3D12Device4> device4;
    if(FAILED(device->QueryInterface(IID_PPV_ARGS(&device4))))
      return false;
    if(FAILED(device4->CreateCommandList1(0, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_FLAG_NONE, IID_PPV_ARGS(&slot.list))))
      return false;
  }
  return true;
}

void CommandRing::deinit()
{
  if(m_env)
  {
    for(Slot& slot : m_slots)
      m_env->directQueue.waitForValue(slot.fenceValue);
  }
  m_slots.clear();
  m_env = nullptr;
}

ID3D12GraphicsCommandList7* CommandRing::begin(uint32_t slotIndex)
{
  Slot& slot = m_slots[slotIndex];
  m_env->directQueue.waitForValue(slot.fenceValue);
  if(FAILED(slot.allocator->Reset()) || FAILED(slot.list->Reset(slot.allocator.Get(), nullptr)))
    return nullptr;
  m_env->heap.cmdBind(slot.list.Get());
  return slot.list.Get();
}

uint64_t CommandRing::submit(uint32_t slotIndex)
{
  Slot& slot      = m_slots[slotIndex];
  slot.fenceValue = SUCCEEDED(slot.list->Close()) ? m_env->directQueue.submit(slot.list.Get()) : 0;
  return slot.fenceValue;
}

bool runOnce(const TestEnv& env, const std::function<void(ID3D12GraphicsCommandList7*)>& record)
{
  CommandRing ring;
  if(!ring.init(env, 1))
    return false;
  ID3D12GraphicsCommandList7* cmd = ring.begin(0);
  if(!cmd)
    return false;
  record(cmd);
  const uint64_t value = ring.submit(0);
  const bool     ok    = value != 0 && SUCCEEDED(env.directQueue.waitForValue(value));
  ring.deinit();
  return ok;
}

bool PatternKernel::init(const TestEnv& env)
{
  m_env                = &env;
  ID3D12Device* device = env.ctx.getDevice();
  if(FAILED(nvdx12::createBindlessRootSignature(m_rootSignature, device)))
    return false;
  nvdx12::ShaderCompiler compiler;
  if(FAILED(compiler.init()))
  {
    printf("PatternKernel: ShaderCompiler::init failed\n");
    return false;
  }
  compiler.setCacheEnabled(false);
  nvdx12::ShaderBlob rc = compiler.compileSource(kPatternShader, "pattern_kernel.hlsl", "cs_6_6", "main");
  if(!rc.valid())
  {
    printf("PatternKernel: %s\n", rc.errors.c_str());
    return false;
  }
  const nvdx12::ShaderDefine define{"USE_PUSH_DATA", "1"};
  nvdx12::ShaderBlob pd = compiler.compileSource(kPatternShader, "pattern_kernel_push_data.hlsl", "cs_6_6", "main",
                                                 std::span<const nvdx12::ShaderDefine>(&define, 1));
  if(!pd.valid())
  {
    printf("PatternKernel: %s\n", pd.errors.c_str());
    return false;
  }
  if(FAILED(nvdx12::createComputePipeline(m_rootConstantsPso, device, m_rootSignature.Get(), rc)))
    return false;
  if(FAILED(nvdx12::createComputePipeline(m_pushDataPso, device, m_rootSignature.Get(), pd)))
    return false;
  compiler.deinit();
  return true;
}

void PatternKernel::deinit()
{
  m_rootConstantsPso.Reset();
  m_pushDataPso.Reset();
  m_rootSignature.Reset();
  m_env = nullptr;
}

void PatternKernel::cmdBind(ID3D12GraphicsCommandList7* cmd) const
{
  m_env->heap.cmdBind(cmd);
  cmd->SetComputeRootSignature(m_rootSignature.Get());
  cmd->SetPipelineState(m_rootConstantsPso.Get());
}

void PatternKernel::cmdFill(ID3D12GraphicsCommandList7* cmd, uint64_t address, uint32_t wordCount, uint32_t seed) const
{
  // at most 65535 groups of 64 words per dispatch
  constexpr uint32_t kMaxWords = 65535u * 64u;
  for(uint32_t first = 0; first < wordCount; first += kMaxWords)
  {
    const uint32_t count = std::min(kMaxWords, wordCount - first);
    const uint64_t at    = address + uint64_t(first) * 4;
    // the pattern restarts at word 0 for each chunk unless a single dispatch covers it
    const uint32_t args[4] = {uint32_t(at), uint32_t(at >> 32), count, seed};
    cmd->SetComputeRoot32BitConstants(nvdx12::kRootParamPushConstants, 4, args, 0);
    cmd->Dispatch((count + 63) / 64, 1, 1);
  }
}

void PatternKernel::cmdBindPushData(ID3D12GraphicsCommandList7* cmd) const
{
  m_env->heap.cmdBind(cmd);
  cmd->SetComputeRootSignature(m_rootSignature.Get());
  cmd->SetPipelineState(m_pushDataPso.Get());
}

void PatternKernel::cmdDispatchPushData(ID3D12GraphicsCommandList7* cmd, uint32_t wordCount) const
{
  cmd->Dispatch((wordCount + 63) / 64, 1, 1);
}

}  // namespace alloctest
