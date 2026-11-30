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

// ManagedCommandPools, BufferSubAllocator and BufferCircularAllocator on a
// queue of their own: allocator recycling gated by fence values, sub-ranges
// filled through mappings and GPU copies and read back, FIFO ring frees.

#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

#include <nvdx12/barriers.hpp>
#include <nvdx12/buffer_circular_allocator.hpp>
#include <nvdx12/buffer_suballocator.hpp>
#include <nvdx12/command_pools.hpp>
#include <nvdx12/queue.hpp>

#include "dx12_backend_test_ports.hpp"

namespace {

using nvdx12::ComPtr;

// The value of word `k` of test allocation `i` in upload round `round`.
uint32_t pattern(uint32_t round, uint32_t i, uint32_t k)
{
  return (round << 28) ^ (i << 16) ^ k ^ 0x5A5A0000u;
}

void fillPattern(uint8_t* mapping, uint64_t size, uint32_t round, uint32_t i)
{
  for(uint64_t k = 0; k < size / 4; k++)
  {
    const uint32_t word = pattern(round, i, uint32_t(k));
    memcpy(mapping + k * 4, &word, 4);
  }
}

bool checkPattern(const uint8_t* mapping, uint64_t size, uint32_t round, uint32_t i)
{
  for(uint64_t k = 0; k < size / 4; k++)
  {
    uint32_t word;
    memcpy(&word, mapping + k * 4, 4);
    if(word != pattern(round, i, uint32_t(k)))
    {
      return false;
    }
  }
  return true;
}

// Records `record` on a list from `pools`, submits it on `timeline` and waits.
template <typename Record>
bool submitAndWait(nvdx12::ManagedCommandPools& pools, nvdx12::QueueTimeline& timeline, Record&& record)
{
  nvdx12::SemaphoreState      state = timeline.createNextFixedSemaphoreState();
  ID3D12GraphicsCommandList7* cmd   = nullptr;
  if(pools.acquireCommandBuffer(state, cmd) != S_OK)
  {
    return false;
  }
  record(cmd);
  if(FAILED(cmd->Close()))
  {
    return false;
  }
  timeline.submit(cmd, state);
  return state.wait(~0ull) == S_OK;
}

//--------------------------------------------------------------------------------------------------
// ManagedCommandPools

void testCommandPools(const PortTestEnv& env, nvdx12::QueueTimeline& timeline)
{
  ID3D12Device*       device = env.ctx.device();
  ID3D12CommandQueue* queue  = timeline.getQueue();

  // Submissions wait on `gate` (set from the CPU), so their fence values
  // complete exactly when the test opens the gate for them.
  ComPtr<ID3D12Fence> gate;
  env.check(SUCCEEDED(nvdx12::createTimelineSemaphore(device, 0, gate)), "ManagedCommandPools: gate fence");
  if(!gate)
  {
    return;
  }

  {
    nvdx12::ManagedCommandPools pools;
    env.check(SUCCEEDED(pools.init(device, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                   nvdx12::ManagedCommandPools::Mode::SEMAPHORE_STATE, D3D12_COMMAND_LIST_FLAG_NONE, 3)),
              "ManagedCommandPools::init SEMAPHORE_STATE");

    // Three submissions in flight, each gated on its own gate value.
    ID3D12GraphicsCommandList7* lists[3]{};
    nvdx12::SemaphoreState      states[3];
    bool                        ok = true;
    for(uint32_t i = 0; i < 3; i++)
    {
      queue->Wait(gate.Get(), i + 1);
      states[i] = timeline.createNextFixedSemaphoreState();
      ok = ok && pools.acquireCommandBuffer(states[i], lists[i]) == S_OK && lists[i] && SUCCEEDED(lists[i]->Close());
      if(ok)
      {
        timeline.submit(lists[i], states[i]);
      }
    }
    env.check(ok && lists[0] != lists[1] && lists[1] != lists[2] && lists[0] != lists[2] && pools.getWaitCount() == 0,
              "ManagedCommandPools: in-flight submits get distinct allocators");
    env.check(!states[0].testSignaled() && !states[2].testSignaled(), "ManagedCommandPools: gated submits pending");

    // All allocators are in flight: a short wait for the oldest times out
    // and hands out nothing.
    {
      nvdx12::SemaphoreState      state = timeline.createNextFixedSemaphoreState();
      ID3D12GraphicsCommandList7* cmd   = nullptr;
      const HRESULT               hr    = pools.acquireCommandBuffer(state, cmd, 2'000'000);  // 2 ms
      env.check(hr == WAIT_TIMEOUT && cmd == nullptr && pools.getWaitCount() == 1,
                "ManagedCommandPools: wait for the oldest allocator times out while its fence is pending");
      env.check(pools.releaseCompleted() == S_OK && !states[0].testSignaled(),
                "ManagedCommandPools::releaseCompleted keeps pending allocators");
    }

    // Completing the first submission frees exactly its allocator.
    gate->Signal(1);
    states[0].wait(~0ull);
    {
      nvdx12::SemaphoreState      state = timeline.createNextFixedSemaphoreState();
      ID3D12GraphicsCommandList7* cmd   = nullptr;
      ok                                = pools.acquireCommandBuffer(state, cmd) == S_OK && SUCCEEDED(cmd->Close());
      env.check(ok && cmd == lists[0] && pools.getWaitCount() == 1 && !states[1].testSignaled(),
                "ManagedCommandPools: allocator reused once its fence completed (1st)");
      if(ok)
      {
        queue->Wait(gate.Get(), 4);
        timeline.submit(cmd, state);
      }
    }
    gate->Signal(2);
    states[1].wait(~0ull);
    {
      nvdx12::SemaphoreState      state = timeline.createNextFixedSemaphoreState();
      ID3D12GraphicsCommandList7* cmd   = nullptr;
      ok                                = pools.acquireCommandBuffer(state, cmd) == S_OK && SUCCEEDED(cmd->Close());
      env.check(ok && cmd == lists[1] && pools.getWaitCount() == 1 && !states[2].testSignaled(),
                "ManagedCommandPools: allocator reused once its fence completed (2nd)");
      if(ok)
      {
        queue->Wait(gate.Get(), 5);
        timeline.submit(cmd, state);
      }
    }

    // All three in flight again: a blocking acquisition waits for the
    // oldest (lists[2]), which another thread lets complete.
    {
      std::thread                 opener([&gate]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        gate->Signal(3);
      });
      nvdx12::SemaphoreState      state = timeline.createNextFixedSemaphoreState();
      ID3D12GraphicsCommandList7* cmd   = nullptr;
      ok                                = pools.acquireCommandBuffer(state, cmd) == S_OK;
      const bool oldestDone             = states[2].testSignaled();
      opener.join();
      ok = ok && SUCCEEDED(cmd->Close());
      env.check(ok && cmd == lists[2] && oldestDone && pools.getWaitCount() == 2,
                "ManagedCommandPools: blocking acquisition waits for the oldest allocator");
      if(ok)
      {
        timeline.submit(cmd, state);
      }
    }

    gate->Signal(~0ull >> 1);
    timeline.waitIdle();
    env.check(pools.releaseCompleted() == S_OK, "ManagedCommandPools::releaseCompleted");

    // Aborting a list that is still recording: it is dropped, and the
    // allocator hands out a new list next time.
    {
      nvdx12::SemaphoreState      state = timeline.createNextFixedSemaphoreState();
      ID3D12GraphicsCommandList7* cmd   = nullptr;
      ok                                = pools.acquireCommandBuffer(state, cmd) == S_OK;
      env.check(ok && pools.releaseCommandBuffer(cmd) == S_OK && pools.releaseCommandBuffer(cmd) == E_INVALIDARG,
                "ManagedCommandPools::releaseCommandBuffer of a recording list");
      ID3D12GraphicsCommandList7* again = nullptr;
      ok = pools.acquireCommandBuffer(state, again) == S_OK && again && SUCCEEDED(again->Close());
      if(ok)
      {
        timeline.submit(again, state);
        ok = state.wait(~0ull) == S_OK;
      }
      env.check(ok, "ManagedCommandPools: acquisition after an abort");
    }
    pools.deinit();
  }

  // Explicit ring indices.
  {
    nvdx12::ManagedCommandPools ring;
    env.check(SUCCEEDED(ring.init(device, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                  nvdx12::ManagedCommandPools::Mode::EXPLICIT_INDEX, D3D12_COMMAND_LIST_FLAG_NONE, 2)),
              "ManagedCommandPools::init EXPLICIT_INDEX");
    ID3D12GraphicsCommandList7 *a = nullptr, *b = nullptr, *a2 = nullptr;
    bool                        ok     = ring.acquireCommandBuffer(0, a) == S_OK && SUCCEEDED(a->Close());
    const uint64_t              valueA = ok ? timeline.submit(a) : 0;
    ok                                 = ok && ring.acquireCommandBuffer(1, b) == S_OK && SUCCEEDED(b->Close());
    if(ok)
    {
      timeline.submit(b);
    }
    timeline.waitForValue(valueA);
    ok = ok && ring.acquireCommandBuffer(0, a2) == S_OK && SUCCEEDED(a2->Close());
    if(ok)
    {
      timeline.submit(a2);
    }
    timeline.waitIdle();
    env.check(ok && a != b && a2 == a, "ManagedCommandPools: explicit indices reuse their allocator");
    ring.deinit();
  }
}

//--------------------------------------------------------------------------------------------------
// BufferSubAllocator

struct SubTestAllocation
{
  nvdx12::BufferSubAllocation device;
  nvdx12::BufferSubAllocation staging;
  nvdx12::BufferSubAllocation readback;
  uint64_t                    size{};
  uint32_t                    alignment{};
  uint32_t                    round{};  // pattern round of the data in `device`
};

// Checks the BufferRange of a device sub-allocation against its block.
bool checkDeviceRange(const nvdx12::BufferSubAllocator& allocator, const SubTestAllocation& a)
{
  const nvdx12::BufferRange range = allocator.subRange(a.device);
  const nvdx12::Buffer&     block = allocator.getBlockBuffer(a.device.getBlockIndex());
  return range.buffer == block.buffer.Get() && range.range == a.size && range.offset % a.alignment == 0
         && range.offset + range.range <= block.bufferSize && range.gpuAddress == block.gpuAddress + range.offset
         && block.address != 0 && range.address == block.address + range.offset
         && uint32_t(range.address >> 32) == block.uavSlot && uint32_t(range.address) == range.offset && range.mapping == nullptr;
}

// No two live device ranges of the same block overlap.
bool checkNoOverlap(const nvdx12::BufferSubAllocator& allocator, const std::vector<SubTestAllocation>& allocations)
{
  for(size_t i = 0; i < allocations.size(); i++)
  {
    for(size_t j = i + 1; j < allocations.size(); j++)
    {
      const nvdx12::BufferRange a = allocator.subRange(allocations[i].device);
      const nvdx12::BufferRange b = allocator.subRange(allocations[j].device);
      if(a.buffer == b.buffer && a.offset < b.offset + b.range && b.offset < a.offset + a.range)
      {
        return false;
      }
    }
  }
  return true;
}

void testBufferSubAllocator(const PortTestEnv& env, nvdx12::QueueTimeline& timeline, nvdx12::ManagedCommandPools& pools)
{
  constexpr uint64_t kBlock = 64 * 1024;

  nvdx12::BufferSubAllocator deviceAlloc, uploadAlloc, readbackAlloc;
  bool                       ok = SUCCEEDED(deviceAlloc.init({.resourceAllocator   = &env.alloc,
                                                              .debugName           = "test device",
                                                              .minAlignment        = 16,
                                                              .perBlockAllocations = 1024,
                                                              .blockSize           = kBlock,
                                                              .maxAllocatedSize    = kBlock * 16}));
  ok                            = ok
                                  && SUCCEEDED(uploadAlloc.init({.resourceAllocator   = &env.alloc,
                                                                 .debugName           = "test upload",
                                                                 .usageFlags          = D3D12_RESOURCE_FLAG_NONE,
                                                                 .memoryUsage         = nvdx12::MemoryUsage::eHostUpload,
                                                                 .perBlockAllocations = 1024,
                                                                 .blockSize           = 4 * kBlock}));
  ok                            = ok
                                  && SUCCEEDED(readbackAlloc.init({.resourceAllocator   = &env.alloc,
                                                                   .debugName           = "test readback",
                                                                   .usageFlags          = D3D12_RESOURCE_FLAG_NONE,
                                                                   .memoryUsage         = nvdx12::MemoryUsage::eHostReadback,
                                                                   .perBlockAllocations = 1024,
                                                                   .blockSize           = 4 * kBlock}));
  env.check(ok && deviceAlloc.getBlockCount() == 1 && deviceAlloc.isBlockValid(0), "BufferSubAllocator::init (one kept block)");

  constexpr uint64_t kSizes[]      = {1000, 4096, 6000, 1332, 12000, 256, 20000};
  constexpr uint32_t kAlignments[] = {16, 256, 48, 4, 1024, 64};

  std::vector<SubTestAllocation> allocations(24);
  uint64_t                       requested = 0;
  for(uint32_t i = 0; i < allocations.size(); i++)
  {
    SubTestAllocation& a = allocations[i];
    a.size               = kSizes[i % std::size(kSizes)];
    a.alignment          = kAlignments[i % std::size(kAlignments)];
    ok                   = ok && deviceAlloc.subAllocate(a.device, a.size, a.alignment) == S_OK;
    requested += a.size;
  }
  // A dedicated block for an allocation beyond the block size.
  {
    SubTestAllocation a;
    a.size      = kBlock + 36 * 1024;
    a.alignment = 16;
    ok          = ok && deviceAlloc.subAllocate(a.device, a.size, a.alignment) == S_OK;
    requested += a.size;
    allocations.push_back(a);
  }
  env.check(ok, "BufferSubAllocator::subAllocate device ranges");
  if(!ok)
  {
    deviceAlloc.deinit();
    uploadAlloc.deinit();
    readbackAlloc.deinit();
    return;
  }

  {
    bool                  rangesOk = true;
    std::vector<uint16_t> blocks;
    for(const SubTestAllocation& a : allocations)
    {
      rangesOk = rangesOk && checkDeviceRange(deviceAlloc, a);
      blocks.push_back(a.device.getBlockIndex());
    }
    std::sort(blocks.begin(), blocks.end());
    blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
    env.check(rangesOk, "BufferSubAllocator::subRange: alignment, offset and addresses match the block");
    env.check(checkNoOverlap(deviceAlloc, allocations), "BufferSubAllocator: ranges do not overlap");
    const nvdx12::Buffer& dedicated = deviceAlloc.getBlockBuffer(allocations.back().device.getBlockIndex());
    env.check(blocks.size() >= 4 && dedicated.bufferSize == allocations.back().size
                  && deviceAlloc.subRange(allocations.back().device).offset == 0,
              "BufferSubAllocator: allocations span several blocks and a dedicated one");
    const nvdx12::BufferSubAllocator::Report report = deviceAlloc.getReport();
    env.check(report.requestedSize == requested && report.reservedSize >= requested
                  && report.allocatedSize == (blocks.size() - 1) * kBlock + allocations.back().size,
              "BufferSubAllocator::getReport");
    nvdx12::BufferSubAllocation tooBig;
    env.check(deviceAlloc.subAllocate(tooBig, kBlock * 16, 16) == E_OUTOFMEMORY && !tooBig,
              "BufferSubAllocator: maxAllocatedSize is enforced");
    nvdx12::BufferSubAllocation none;
    const nvdx12::BufferRange   noneRange = deviceAlloc.subRange(none);
    deviceAlloc.subFree(none);
    env.check(noneRange.buffer == nullptr && noneRange.range == 0, "BufferSubAllocator: empty allocations are no-ops");
  }

  // Uploads `round` into the device ranges of `which` (mapped upload ranges +
  // copies), then reads every device range back through readback ranges and
  // compares with the pattern each one should hold.
  const auto uploadAndVerify = [&](const std::vector<uint32_t>& which, uint32_t round) -> bool {
    bool mapped = true;
    for(uint32_t i : which)
    {
      SubTestAllocation& a = allocations[i];
      uploadAlloc.subFree(a.staging);
      mapped = mapped && uploadAlloc.subAllocate(a.staging, a.size) == S_OK;
      if(mapped)
      {
        const nvdx12::BufferRange staging = uploadAlloc.subRange(a.staging);
        mapped                            = mapped && staging.mapping != nullptr && staging.address == 0;
        if(mapped)
        {
          fillPattern(staging.mapping, a.size, round, i);
          a.round = round;
        }
      }
    }
    for(SubTestAllocation& a : allocations)
    {
      if(!a.readback)
      {
        mapped = mapped && readbackAlloc.subAllocate(a.readback, a.size, 256) == S_OK;
      }
      if(mapped)
      {
        const nvdx12::BufferRange readback = readbackAlloc.subRange(a.readback);
        mapped                             = mapped && readback.mapping != nullptr;
        if(mapped)
        {
          memset(readback.mapping, 0, a.size);
        }
      }
    }
    if(!mapped)
    {
      return false;
    }
    const bool submitted = submitAndWait(pools, timeline, [&](ID3D12GraphicsCommandList7* cmd) {
      for(uint32_t i : which)
      {
        const nvdx12::BufferRange dst = deviceAlloc.subRange(allocations[i].device);
        const nvdx12::BufferRange src = uploadAlloc.subRange(allocations[i].staging);
        cmd->CopyBufferRegion(dst.buffer, dst.offset, src.buffer, src.offset, dst.range);
      }
      nvdx12::cmdMemoryBarrier(cmd, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST,
                               D3D12_BARRIER_ACCESS_COPY_SOURCE);
      for(const SubTestAllocation& a : allocations)
      {
        const nvdx12::BufferRange src = deviceAlloc.subRange(a.device);
        const nvdx12::BufferRange dst = readbackAlloc.subRange(a.readback);
        cmd->CopyBufferRegion(dst.buffer, dst.offset, src.buffer, src.offset, src.range);
      }
      // the next round writes the device ranges again
      nvdx12::cmdMemoryBarrier(cmd, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE,
                               D3D12_BARRIER_ACCESS_COPY_DEST);
    });
    bool       dataOk    = submitted;
    for(uint32_t i = 0; i < allocations.size() && dataOk; i++)
    {
      dataOk = checkPattern(readbackAlloc.subRange(allocations[i].readback).mapping, allocations[i].size, allocations[i].round, i);
    }
    return dataOk;
  };

  std::vector<uint32_t> all(allocations.size());
  for(uint32_t i = 0; i < all.size(); i++)
  {
    all[i] = i;
  }
  env.check(uploadAndVerify(all, 1), "BufferSubAllocator: data uploaded through mapped ranges reads back from every range");

  // Free every other allocation and fill the holes with new sizes: the
  // ranges kept must not be disturbed.
  {
    std::vector<uint32_t> odd;
    for(uint32_t i = 1; i < allocations.size(); i += 2)
    {
      SubTestAllocation& a = allocations[i];
      deviceAlloc.subFree(a.device);
      requested -= a.size;
      odd.push_back(i);
    }
    env.check(deviceAlloc.getReport().requestedSize == requested && !allocations[1].device,
              "BufferSubAllocator::subFree updates the report");
    bool reallocated = true;
    for(uint32_t i : odd)
    {
      SubTestAllocation& a = allocations[i];
      readbackAlloc.subFree(a.readback);
      a.size      = kSizes[(i + 3) % std::size(kSizes)] / 2 + 4;
      a.alignment = kAlignments[(i + 1) % std::size(kAlignments)];
      reallocated = reallocated && deviceAlloc.subAllocate(a.device, a.size, a.alignment) == S_OK
                    && checkDeviceRange(deviceAlloc, a);
      requested += a.size;
    }
    env.check(reallocated && checkNoOverlap(deviceAlloc, allocations) && deviceAlloc.getReport().requestedSize == requested,
              "BufferSubAllocator: re-allocation into freed space");
    env.check(reallocated && uploadAndVerify(odd, 2), "BufferSubAllocator: new ranges written, kept ranges intact");
  }

  // Free everything: only the kept block remains.
  for(SubTestAllocation& a : allocations)
  {
    deviceAlloc.subFree(a.device);
    uploadAlloc.subFree(a.staging);
    readbackAlloc.subFree(a.readback);
  }
  {
    uint32_t validBlocks = 0;
    for(uint32_t b = 0; b < deviceAlloc.getBlockCount(); b++)
    {
      validBlocks += deviceAlloc.isBlockValid(b) ? 1 : 0;
    }
    const nvdx12::BufferSubAllocator::Report report = deviceAlloc.getReport();
    env.check(validBlocks == 1 && report.requestedSize == 0 && report.allocatedSize == kBlock && report.freeSize == kBlock,
              "BufferSubAllocator: empty blocks released down to keepBlockCount");
  }

  deviceAlloc.deinit();
  uploadAlloc.deinit();
  readbackAlloc.deinit();
}

//--------------------------------------------------------------------------------------------------
// BufferCircularAllocator

void testBufferCircularAllocator(const PortTestEnv& env, nvdx12::QueueTimeline& timeline, nvdx12::ManagedCommandPools& pools)
{
  constexpr uint64_t kBlock = 4096;

  nvdx12::BufferCircularAllocator ring;
  bool                            ok = SUCCEEDED(ring.init({.resourceAllocator = &env.alloc,
                                                            .debugName         = "test ring",
                                                            .usageFlags        = D3D12_RESOURCE_FLAG_NONE,
                                                            .memoryUsage       = nvdx12::MemoryUsage::eHostUpload,
                                                            .blockSize         = kBlock,
                                                            .keepBlockCount    = 1}));
  env.check(ok && ring.getBlockCount() == 1 && ring.isBlockValid(0), "BufferCircularAllocator::init (one kept block)");
  if(!ok)
  {
    ring.deinit();
    return;
  }

  // Deterministic wrap-around.
  {
    nvdx12::BufferCircularAllocation a0, a1, a2, a3, a4, a5, a6, zero;
    ok = ring.subAllocate(a0, 1024) == S_OK && ring.subAllocate(a1, 1024) == S_OK && ring.subAllocate(a2, 1024) == S_OK;
    const uint32_t b0 = a0.getBlockIndex();
    env.check(ok && a1.getBlockIndex() == b0 && a2.getBlockIndex() == b0 && a0.getOffset() == 0
                  && a1.getOffset() == 1024 && a2.getOffset() == 2048,
              "BufferCircularAllocator: bump allocation in one block");
    {
      const nvdx12::BufferRange range = ring.subRange(a1);
      const nvdx12::Buffer&     block = ring.getBlockBuffer(b0);
      env.check(range.buffer == block.buffer.Get() && range.offset == 1024 && range.range == 1024
                    && range.mapping == block.mapping + 1024 && range.gpuAddress == block.gpuAddress + 1024 && range.address == 0,
                "BufferCircularAllocator::subRange");
    }
    ring.subFree(a0);
    ring.subFree(a1);
    // 2 KiB do not fit behind a2, which is still live: a new block.
    ok                = ring.subAllocate(a3, 2048) == S_OK;
    const uint32_t b1 = a3.getBlockIndex();
    env.check(ok && b1 != b0 && a3.getOffset() == 0, "BufferCircularAllocator: a full block continues in a new one");
    ring.subFree(a2);  // b0 drained, kept in reserve
    {
      const nvdx12::BufferCircularAllocator::Report report = ring.getReport();
      env.check(report.allocatedSize == 2 * kBlock && report.reservedSize == kBlock && report.freeSize == kBlock
                    && report.requestedSize == 2048,
                "BufferCircularAllocator::getReport: drained block in reserve");
    }
    // 3 KiB do not fit behind a3: the reserved block comes back.
    ok = ring.subAllocate(a4, 3072) == S_OK;
    env.check(ok && a4.getBlockIndex() == b0 && a4.getOffset() == 0, "BufferCircularAllocator: wrap-around reuses the drained block");
    ok = ring.subAllocate(a5, 100, 256) == S_OK;
    env.check(ok && a5.getBlockIndex() == b0 && a5.getOffset() % 256 == 0 && a5.getOffset() >= 3072 && a5.getSize() == 112,
              "BufferCircularAllocator: alignment and 16-byte size rounding");
    ring.subFree(a3);
    ring.subFree(a4);
    ring.subFree(a5);
    // The sole block drained: its cursors wrap in place.
    ok = ring.subAllocate(a6, 512) == S_OK;
    env.check(ok && a6.getBlockIndex() == b0 && a6.getOffset() == 0, "BufferCircularAllocator: drained sole block wraps in place");
    ring.subFree(a6);
    env.check(ring.subAllocate(zero, 0) == S_OK && !zero && ring.subRange(zero).buffer == nullptr,
              "BufferCircularAllocator: zero size yields an invalid allocation");
    const nvdx12::BufferCircularAllocator::Report report = ring.getReport();
    env.check(report.requestedSize == 0 && report.allocatedSize == 2 * kBlock, "BufferCircularAllocator: all freed");
  }

  // Frames in flight: each frame streams chunks through the ring, copies them
  // to its readback buffer and frees them, in order, once its fence completed.
  constexpr uint32_t kFramesInFlight = 3;
  constexpr uint32_t kFrames         = 12;
  constexpr uint32_t kChunks         = 5;
  constexpr uint64_t kChunkStride    = 2048;
  struct Frame
  {
    nvdx12::Buffer                                readback;
    std::vector<nvdx12::BufferCircularAllocation> allocations;
    std::vector<uint64_t>                         sizes;
    nvdx12::SemaphoreState                        state;
    uint32_t                                      round{};
  };
  Frame frames[kFramesInFlight];
  for(Frame& frame : frames)
  {
    ok = ok
         && SUCCEEDED(env.alloc.createBuffer(frame.readback, kChunks * kChunkStride, D3D12_RESOURCE_FLAG_NONE,
                                             nvdx12::MemoryUsage::eHostReadback));
  }
  bool     dataOk = ok, fifoOk = true, rangesOk = true;
  uint32_t maxBlocks = 0;
  // Verifies the frame's data, then frees its allocations in allocation order.
  const auto retire = [&](Frame& frame) {
    if(frame.allocations.empty())
    {
      return;
    }
    dataOk = dataOk && frame.state.wait(~0ull) == S_OK;
    for(uint32_t i = 0; i < frame.allocations.size() && dataOk; i++)
    {
      dataOk = checkPattern(frame.readback.mapping + i * kChunkStride, frame.sizes[i], frame.round, i);
    }
    for(nvdx12::BufferCircularAllocation& allocation : frame.allocations)
    {
      ring.subFree(allocation);
    }
    frame.allocations.clear();
    frame.sizes.clear();
  };
  for(uint32_t f = 0; f < kFrames && dataOk; f++)
  {
    Frame& frame = frames[f % kFramesInFlight];
    retire(frame);
    frame.round = f + 1;
    for(uint32_t i = 0; i < kChunks; i++)
    {
      const uint64_t                   size      = 400 + ((f * 7 + i * 13) % 9) * 100;
      const uint32_t                   alignment = (i & 1) ? 256 : 16;
      nvdx12::BufferCircularAllocation allocation;
      fifoOk = fifoOk && ring.subAllocate(allocation, size, alignment) == S_OK;
      if(!fifoOk)
      {
        break;
      }
      const nvdx12::BufferRange range = ring.subRange(allocation);
      rangesOk = rangesOk && range.mapping && range.offset % alignment == 0 && range.range >= size;
      fillPattern(range.mapping, size, frame.round, i);
      frame.allocations.push_back(allocation);
      frame.sizes.push_back(size);
    }
    maxBlocks = std::max(maxBlocks, ring.getBlockCount());

    frame.state                     = timeline.createNextFixedSemaphoreState();
    ID3D12GraphicsCommandList7* cmd = nullptr;
    dataOk                          = dataOk && pools.acquireCommandBuffer(frame.state, cmd) == S_OK;
    if(!dataOk)
    {
      break;
    }
    for(uint32_t i = 0; i < frame.allocations.size(); i++)
    {
      const nvdx12::BufferRange src = ring.subRange(frame.allocations[i]);
      cmd->CopyBufferRegion(frame.readback.buffer.Get(), i * kChunkStride, src.buffer, src.offset, frame.sizes[i]);
    }
    dataOk = SUCCEEDED(cmd->Close());
    timeline.submit(cmd, frame.state);
  }
  // Retire the frames still in flight, oldest first.
  for(uint32_t f = kFrames; f < kFrames + kFramesInFlight; f++)
  {
    retire(frames[f % kFramesInFlight]);
  }
  timeline.waitIdle();
  env.check(fifoOk && rangesOk, "BufferCircularAllocator: per-frame allocations with FIFO frees");
  env.check(dataOk, "BufferCircularAllocator: streamed data reads back on the GPU");
  env.check(maxBlocks >= 2 && maxBlocks <= 10, "BufferCircularAllocator: blocks recycled across frames");
  env.check(ring.getReport().requestedSize == 0, "BufferCircularAllocator: ring empty after the last frame");

  for(Frame& frame : frames)
  {
    env.alloc.destroyBuffer(frame.readback);
  }
  ring.deinit();
}

}  // namespace

void runAllocatorTests(const PortTestEnv& env)
{
  ID3D12Device* device = env.ctx.device();

  // A direct queue of our own: the gated submissions do not stall the
  // application's queue.
  ComPtr<ID3D12CommandQueue> queue;
  D3D12_COMMAND_QUEUE_DESC   queueDesc{};
  queueDesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  env.check(SUCCEEDED(device->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(&queue))), "allocator tests: command queue");
  if(!queue)
  {
    return;
  }
  queue->SetName(L"allocator tests");
  nvdx12::QueueTimeline timeline;
  if(FAILED(timeline.init(device, nvdx12::QueueInfo{D3D12_COMMAND_LIST_TYPE_DIRECT, 0, queue}, "allocator tests")))
  {
    env.check(false, "allocator tests: QueueTimeline::init");
    return;
  }

  testCommandPools(env, timeline);

  nvdx12::ManagedCommandPools pools;
  env.check(SUCCEEDED(pools.init(device, D3D12_COMMAND_LIST_TYPE_DIRECT, nvdx12::ManagedCommandPools::Mode::SEMAPHORE_STATE)),
            "allocator tests: ManagedCommandPools for the copies");
  testBufferSubAllocator(env, timeline, pools);
  testBufferCircularAllocator(env, timeline, pools);

  timeline.waitIdle();
  pools.deinit();
  timeline.deinit();
}
