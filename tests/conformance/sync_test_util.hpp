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

// Small helpers shared by the conformance suites: one-shot command lists,
// buffers, patterns.

#pragma once

#include "conformance.hpp"

#include <chrono>
#include <cstring>
#include <functional>
#include <string>

#include <nvdx12/commands.hpp>
#include <nvdx12/queue.hpp>

namespace synctest {

using nvdx12::ComPtr;
using Record = std::function<void(ID3D12GraphicsCommandList7*)>;

// Records with `record` on a fresh list of `type`, executes it on `queue` and
// waits (createTransientCommandPool / beginSingleTimeCommands / endSingleTimeCommands).
inline bool runOnce(const TestEnv& env, ID3D12CommandQueue* queue, D3D12_COMMAND_LIST_TYPE type, const Record& record)
{
  ComPtr<ID3D12CommandAllocator> pool = nvdx12::createTransientCommandPool(env.ctx.getDevice(), type);
  if(!pool)
    return false;
  ComPtr<ID3D12GraphicsCommandList7> cmd;
  if(FAILED(nvdx12::beginSingleTimeCommands(cmd, env.ctx.getDevice(), pool.Get(), type)))
    return false;
  record(cmd.Get());
  return SUCCEEDED(nvdx12::endSingleTimeCommands(cmd.Get(), env.ctx.getDevice(), pool.Get(), queue));
}

inline bool runDirect(const TestEnv& env, const Record& record)
{
  return runOnce(env, env.directQueue.getQueue(), D3D12_COMMAND_LIST_TYPE_DIRECT, record);
}

// Same, but submitted through the environment's direct QueueTimeline (for
// helpers recycled by its signals, such as an UploadRing).
inline bool runOnTimeline(const TestEnv& env, nvdx12::QueueTimeline& queue, const Record& record)
{
  const D3D12_COMMAND_LIST_TYPE  type = D3D12_COMMAND_LIST_TYPE(queue.getQueueInfo().familyIndex);
  ComPtr<ID3D12CommandAllocator> pool = nvdx12::createTransientCommandPool(env.ctx.getDevice(), type);
  if(!pool)
    return false;
  ComPtr<ID3D12GraphicsCommandList7> cmd;
  if(FAILED(nvdx12::beginSingleTimeCommands(cmd, env.ctx.getDevice(), pool.Get(), type)))
    return false;
  record(cmd.Get());
  if(FAILED(cmd->Close()))
    return false;
  return SUCCEEDED(queue.waitForValue(queue.submit(cmd.Get())));
}

inline bool makeBuffer(const TestEnv& env, nvdx12::Buffer& buffer, uint64_t size, nvdx12::MemoryUsage usage, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE)
{
  return SUCCEEDED(env.alloc.createBuffer(buffer, size, flags, usage));
}

inline void destroy(const TestEnv& env, nvdx12::Buffer& buffer)
{
  if(buffer)
    env.alloc.destroyBuffer(buffer);
  buffer = {};
}

// Deterministic byte pattern.
inline uint8_t patternByte(uint64_t salt, uint64_t index)
{
  uint64_t x = (salt + 0x9E3779B97F4A7C15ull) ^ (index * 0xBF58476D1CE4E5B9ull);
  x ^= x >> 31;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 29;
  return uint8_t(x);
}

inline void fillPattern(void* dst, uint64_t size, uint64_t salt)
{
  uint8_t* bytes = static_cast<uint8_t*>(dst);
  for(uint64_t i = 0; i < size; i++)
    bytes[i] = patternByte(salt, i);
}

inline bool matchesPattern(const void* src, uint64_t size, uint64_t salt)
{
  const uint8_t* bytes = static_cast<const uint8_t*>(src);
  for(uint64_t i = 0; i < size; i++)
    if(bytes[i] != patternByte(salt, i))
      return false;
  return true;
}

inline uint64_t alignUp(uint64_t value, uint64_t alignment)
{
  return (value + alignment - 1) / alignment * alignment;
}

// A closed, empty command list of `type` (for submissions that only order fences).
struct EmptyList
{
  ComPtr<ID3D12CommandAllocator>    allocator;
  ComPtr<ID3D12GraphicsCommandList> list;

  bool init(ID3D12Device* device, D3D12_COMMAND_LIST_TYPE type)
  {
    return SUCCEEDED(device->CreateCommandAllocator(type, IID_PPV_ARGS(&allocator)))
           && SUCCEEDED(device->CreateCommandList(0, type, allocator.Get(), nullptr, IID_PPV_ARGS(&list)))
           && SUCCEEDED(list->Close());
  }
  ID3D12CommandList* get() const { return list.Get(); }
};

inline double secondsSince(std::chrono::steady_clock::time_point start)
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace synctest
