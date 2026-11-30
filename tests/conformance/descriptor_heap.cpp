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

// DescriptorHeap slot and sampler bookkeeping, on private heaps (the
// environment's heap is left alone):
// - release checks: double releases, never-acquired slots, slot 0 and
//   ranges overlapping free slots are logged and ignored (release builds;
//   debug builds assert, so these checks are skipped there), and the free
//   list stays exact afterwards;
// - leak report: deinit warns with the counts of slots and samplers still
//   acquired;
// - write checks: slot 0 (the reserved null UAV) and slots past the heap
//   are rejected, raw buffer views start on 16 bytes;
// - thread safety: many threads acquire and release slot ranges, image
//   slots and deduplicated samplers while others swap the root signature and
//   bind the heap (cmdBind); a model checks that live slots are never handed out twice and
//   that a live sampler slot only ever serves one description.

#include "sync_test_util.hpp"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <nvdx12/descriptor_heap.hpp>
#include <nvdx12/pipeline.hpp>
#include <nvutils/logger.hpp>

namespace {

using nvdx12::kInvalidSlot;
using synctest::ComPtr;

D3D12_SAMPLER_DESC samplerDesc(uint32_t variant)
{
  D3D12_SAMPLER_DESC desc{};
  desc.Filter         = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
  desc.AddressU       = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
  desc.AddressV       = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
  desc.AddressW       = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
  desc.MipLODBias     = 0.25f * float(variant);
  desc.MaxAnisotropy  = 1;
  desc.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
  desc.MinLOD         = 0.0f;
  desc.MaxLOD         = D3D12_FLOAT32_MAX;
  return desc;
}

// Captures the messages of one log level containing `filter` while alive.
struct LogCapture
{
  nvutils::Logger::LogObserver observer{};
  std::mutex                   mutex;
  std::vector<std::string>     messages;

  LogCapture(nvutils::Logger::LogLevel level, std::string filter)
  {
    observer =
        nvutils::Logger::getInstance().addLogObserver([this, level, filter](nvutils::Logger::LogLevel l, const std::string& text) {
          if(l == level && text.find(filter) != std::string::npos)
          {
            std::lock_guard lock(mutex);
            messages.push_back(text);
          }
        });
  }
  ~LogCapture() { nvutils::Logger::getInstance().removeLogObserver(observer); }
  size_t count()
  {
    std::lock_guard lock(mutex);
    return messages.size();
  }
};

// Acquires every free single slot; true when they are distinct, in
// [1, capacity) and exactly `expected` of them. Releases them again.
bool drainIsExact(nvdx12::DescriptorHeap& heap, uint32_t expected)
{
  std::vector<uint32_t> slots;
  for(uint32_t i = 0; i < expected; i++)
  {
    slots.push_back(heap.acquireSlots(1));
  }
  std::set<uint32_t> unique(slots.begin(), slots.end());
  bool               ok = unique.size() == expected && !unique.contains(kInvalidSlot) && !unique.contains(0)
                          && heap.usedResourceDescriptors() == heap.maxResourceDescriptors();
  for(uint32_t slot : slots)
  {
    if(slot != kInvalidSlot)
      heap.releaseSlots(slot);
  }
  return ok && heap.usedResourceDescriptors() == 1;
}

void testReleaseChecks(const TestEnv& env)
{
  auto              check  = env.check;
  const std::string prefix = "DescriptorHeap release checks: ";
#ifndef NDEBUG
  env.skip(prefix + "double release, never-acquired slots, sampler double release", "debug build: the checks assert");
  return;
#else
  constexpr uint32_t     kCapacity = 64;
  nvdx12::DescriptorHeap heap;
  if(!check(SUCCEEDED(heap.init(env.ctx.getDevice(), kCapacity, 16)), prefix + "init"))
    return;

  LogCapture errors(nvutils::Logger::LogLevel::eERROR, "double release");

  // Double release of a range: logged once, ignored.
  const uint32_t a = heap.acquireSlots(3);
  const uint32_t b = heap.acquireSlots(2);  // keeps `a` off the high-water mark
  heap.releaseSlots(a, 3);
  env.expectLoggedErrors(1);
  heap.releaseSlots(a, 3);
  check(errors.count() == 1 && env.expectLoggedErrors(0) == 0 && heap.usedResourceDescriptors() == 3,
        prefix + "releasing a range twice is logged and ignored");

  // A range overlapping both free and live slots, partly beyond the end.
  env.expectLoggedErrors(3);
  heap.releaseSlots(a + 2, 2);          // a + 2 free, a + 3 = b live
  heap.releaseSlots(b + 1, 4);          // past the high-water mark
  heap.releaseSlots(kCapacity - 1, 1);  // never acquired
  check(errors.count() == 4 && env.expectLoggedErrors(0) == 0 && heap.usedResourceDescriptors() == 3,
        prefix + "ranges overlapping free slots or never acquired are logged and ignored");

  // The reserved null UAV.
  env.expectLoggedErrors(1);
  heap.releaseSlots(0);
  check(errors.count() == 5 && env.expectLoggedErrors(0) == 0 && heap.usedResourceDescriptors() == 3,
        prefix + "releasing slot 0 is logged and ignored");

  // The free list is untouched: re-acquiring `a` hands it out once, and
  // draining the heap yields every slot exactly once.
  const uint32_t again = heap.acquireSlots(3);
  check(again == a && heap.usedResourceDescriptors() == 6, prefix + "the released range is handed out again once");
  heap.releaseSlots(again, 3);
  heap.releaseSlots(b, 2);
  check(heap.usedResourceDescriptors() == 1 && drainIsExact(heap, kCapacity - 1),
        prefix + "after the ignored releases the free list hands out every slot exactly once");

  // Image slots go through the same check.
  const nvdx12::ImageSlot image = heap.acquireImageSlot();
  heap.releaseImageSlot(image);
  env.expectLoggedErrors(1);
  heap.releaseImageSlot(image);
  check(errors.count() == 6 && env.expectLoggedErrors(0) == 0 && heap.usedResourceDescriptors() == 1,
        prefix + "releasing an image slot twice is logged and ignored");

  // Samplers: a shared sampler takes one release per acquisition, then the
  // next release is detected.
  const uint32_t s0 = heap.acquireSamplerDescriptor(samplerDesc(0));
  const uint32_t s1 = heap.acquireSamplerDescriptor(samplerDesc(0));
  heap.releaseSamplerDescriptor(s0);
  heap.releaseSamplerDescriptor(s1);
  check(s0 == s1 && s0 != kInvalidSlot && errors.count() == 6 && heap.usedSamplerDescriptors() == 0,
        prefix + "a shared sampler is released once per acquisition");
  env.expectLoggedErrors(2);
  heap.releaseSamplerDescriptor(s0);
  heap.releaseSamplerDescriptor(7);  // never acquired
  check(errors.count() == 8 && env.expectLoggedErrors(0) == 0 && heap.usedSamplerDescriptors() == 0,
        prefix + "releasing a sampler not acquired is logged and ignored");
  std::set<uint32_t> samplerSlots;
  for(uint32_t i = 0; i < 16; i++)
  {
    samplerSlots.insert(heap.acquireSamplerDescriptor(samplerDesc(i)));
  }
  check(samplerSlots.size() == 16 && !samplerSlots.contains(kInvalidSlot) && *samplerSlots.rbegin() == 15,
        prefix + "after the ignored releases the sampler heap hands out its 16 slots exactly once");
  for(uint32_t slot : samplerSlots)
  {
    heap.releaseSamplerDescriptor(slot);
  }
  heap.deinit();
#endif
}

void testLeakReport(const TestEnv& env)
{
  auto              check  = env.check;
  const std::string prefix = "DescriptorHeap leak report: ";
  LogCapture        warnings(nvutils::Logger::LogLevel::eWARNING, "DescriptorHeap::deinit");

  {
    nvdx12::DescriptorHeap heap;
    if(!check(SUCCEEDED(heap.init(env.ctx.getDevice(), 64, 16)), prefix + "init"))
      return;
    const uint32_t slot = heap.acquireSlots(3);
    heap.releaseSlots(slot, 3);
    heap.releaseSamplerDescriptor(heap.acquireSamplerDescriptor(samplerDesc(1)));
    heap.deinit();
    check(warnings.count() == 0, prefix + "a heap with everything released deinits silently");
  }
  {
    nvdx12::DescriptorHeap heap;
    if(!check(SUCCEEDED(heap.init(env.ctx.getDevice(), 64, 16)), prefix + "init"))
      return;
    heap.acquireImageSlot();
    const uint32_t released = heap.acquireSlots(4);
    heap.acquireSlots(3);
    heap.releaseSlots(released, 4);
    heap.acquireSamplerDescriptor(samplerDesc(2));
    heap.acquireSamplerDescriptor(samplerDesc(2));  // shared: one sampler
    heap.acquireSamplerDescriptor(samplerDesc(3));
    const bool counts = heap.usedResourceDescriptors() == 6 && heap.usedSamplerDescriptors() == 2;
    heap.deinit();
    check(counts && warnings.count() == 1 && warnings.messages[0].find("5 resource slots and 2 samplers") != std::string::npos,
          prefix + "deinit warns with the leaked slot count (5) and live sampler count (2)");
    heap.deinit();  // a second deinit is a no-op
    check(warnings.count() == 1 && !heap.isInitialized(), prefix + "deinit twice reports once");
  }
}

void testWriteChecks(const TestEnv& env)
{
  auto                   check  = env.check;
  const std::string      prefix = "DescriptorHeap writes: ";
  nvdx12::DescriptorHeap heap;
  if(!check(SUCCEEDED(heap.init(env.ctx.getDevice(), 16, 16)), prefix + "init"))
    return;
  nvdx12::Buffer buffer;
  if(!check(SUCCEEDED(env.alloc.createBuffer(buffer, 4096)), prefix + "buffer"))
  {
    heap.deinit();
    return;
  }
  const uint32_t slot = heap.acquireSlots();
  check(heap.writeBufferDescriptor(0, buffer) == E_INVALIDARG && heap.writeBufferDescriptor(16, buffer) == E_INVALIDARG
            && heap.writeAccelerationStructureSrv(0, buffer.gpuAddress) == E_INVALIDARG,
        prefix + "slot 0 (the reserved null UAV) and slots past the heap are rejected");
  check(heap.writeBufferDescriptor(slot, buffer.buffer.Get(), 16, 64) == S_OK, prefix + "a raw view at a 16-byte offset");
  env.expectLoggedErrors(1);
  check(heap.writeBufferDescriptor(slot, buffer.buffer.Get(), 4, 64) == E_INVALIDARG && env.expectLoggedErrors(0) == 0,
        prefix + "a raw view at a 4-byte offset is rejected (D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT)");
  heap.releaseSlots(slot);
  env.alloc.destroyBuffer(buffer);
  heap.deinit();
}

// Model of the live slots, shared by the threads: every acquired slot is
// marked before use and unmarked before its release.
struct SlotModel
{
  std::vector<std::atomic<uint8_t>> live;
  std::vector<std::atomic<int32_t>> samplerDesc;     // description variant of a live sampler slot, -1 free
  std::vector<std::atomic<int32_t>> samplerHolders;  // model references per sampler slot
  std::atomic<uint32_t>             violations{0};

  SlotModel(uint32_t slots, uint32_t samplers)
      : live(slots)
      , samplerDesc(samplers)
      , samplerHolders(samplers)
  {
    for(auto& d : samplerDesc)
      d = -1;
  }

  void acquire(uint32_t first, uint32_t count)
  {
    for(uint32_t i = 0; i < count; i++)
    {
      if(first + i >= live.size() || live[first + i].exchange(1) != 0)
        violations++;
    }
  }
  void release(uint32_t first, uint32_t count)
  {
    for(uint32_t i = 0; i < count; i++)
    {
      if(live[first + i].exchange(0) != 1)
        violations++;
    }
  }
  void acquireSampler(uint32_t slot, int32_t variant)
  {
    if(slot >= samplerDesc.size())
    {
      violations++;
      return;
    }
    int32_t expected = -1;
    if(!samplerDesc[slot].compare_exchange_strong(expected, variant) && expected != variant)
      violations++;  // one live slot serving two descriptions
    samplerHolders[slot]++;
  }
  void releaseSampler(uint32_t slot)
  {
    if(--samplerHolders[slot] == 0)
      samplerDesc[slot] = -1;
  }
};

void testConcurrency(const TestEnv& env)
{
  auto               check     = env.check;
  const std::string  prefix    = "DescriptorHeap concurrency: ";
  constexpr uint32_t kCapacity = 1u << 14;
  constexpr uint32_t kSamplers = 64;
  constexpr uint32_t kVariants = 24;  // fewer than kSamplers: never full
  const uint32_t     threads   = 8;
  const uint32_t     rounds    = (env.stress ? 200000u : 20000u) * env.iterations;

  nvdx12::DescriptorHeap heap;
  if(!check(SUCCEEDED(heap.init(env.ctx.getDevice(), kCapacity, kSamplers)), prefix + "init"))
    return;
  ComPtr<ID3D12RootSignature> rootSignature;
  if(!check(SUCCEEDED(nvdx12::createBindlessRootSignature(rootSignature, env.ctx.getDevice())), prefix + "root signature"))
  {
    heap.deinit();
    return;
  }
  heap.setRootSignature(rootSignature.Get());

  SlotModel             model(kCapacity, kSamplers);
  std::atomic<uint32_t> failures{0};
  std::atomic<bool>     done{false};
  std::atomic<uint64_t> acquisitions{0};

  auto worker = [&](uint32_t threadIndex) {
    std::mt19937_64 rng(env.rng("descriptor_heap")() + threadIndex);
    struct Owned
    {
      uint32_t first;
      uint32_t count;
    };
    std::vector<Owned>                         owned;
    std::vector<std::pair<uint32_t, uint32_t>> samplers;  // slot, variant
    for(uint32_t r = 0; r < rounds; r++)
    {
      const uint32_t op = uint32_t(rng() % 8);
      if(op < 3 && owned.size() < 64)
      {
        const uint32_t count = 1 + uint32_t(rng() % 4);
        const uint32_t first = count == 2 && (rng() & 1) ? heap.acquireImageSlot().srv : heap.acquireSlots(count);
        if(first == kInvalidSlot)
        {
          failures++;
          continue;
        }
        model.acquire(first, count);
        owned.push_back({first, count});
        acquisitions++;
      }
      else if(op < 6 && !owned.empty())
      {
        const size_t index = size_t(rng() % owned.size());
        const Owned  range = owned[index];
        owned[index]       = owned.back();
        owned.pop_back();
        model.release(range.first, range.count);
        heap.releaseSlots(range.first, range.count);
      }
      else if(op == 6 && samplers.size() < 8)
      {
        const uint32_t variant = uint32_t(rng() % kVariants);
        const uint32_t slot    = heap.acquireSamplerDescriptor(samplerDesc(variant));
        if(slot == kInvalidSlot)
        {
          failures++;
          continue;
        }
        model.acquireSampler(slot, int32_t(variant));
        samplers.push_back({slot, variant});
      }
      else if(!samplers.empty())
      {
        const size_t index = size_t(rng() % samplers.size());
        const auto   entry = samplers[index];
        samplers[index]    = samplers.back();
        samplers.pop_back();
        model.releaseSampler(entry.first);
        heap.releaseSamplerDescriptor(entry.first);
      }
    }
    for(const Owned& range : owned)
    {
      model.release(range.first, range.count);
      heap.releaseSlots(range.first, range.count);
    }
    for(const auto& entry : samplers)
    {
      model.releaseSampler(entry.first);
      heap.releaseSamplerDescriptor(entry.first);
    }
  };

  // Root signature updates against cmdBind on an open list (never executed).
  auto binder = [&]() {
    bool bound = false;
    while(!done)
    {
      // Alternates clearing and setting the root signature.
      heap.setRootSignature(bound ? nullptr : rootSignature.Get());
      bound = !bound;
    }
  };
  ComPtr<ID3D12CommandAllocator>    allocator;
  ComPtr<ID3D12GraphicsCommandList> list;
  const bool                        listOk =
      SUCCEEDED(env.ctx.getDevice()->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)))
      && SUCCEEDED(env.ctx.getDevice()->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr,
                                                          IID_PPV_ARGS(&list)));
  std::atomic<uint32_t> binds{0};
  auto                  recorder = [&]() {
    while(!done && listOk && binds < 20000)
    {
      heap.cmdBind(list.Get());
      binds++;
    }
  };

  std::vector<std::thread> pool;
  for(uint32_t t = 0; t < threads; t++)
  {
    pool.emplace_back(worker, t);
  }
  std::thread binderThread(binder);
  std::thread recorderThread(recorder);
  for(std::thread& thread : pool)
  {
    thread.join();
  }
  // The recorder must have run while the binder changed the root signature.
  while(listOk && binds.load() == 0)
    std::this_thread::yield();
  done = true;
  binderThread.join();
  recorderThread.join();
  heap.setRootSignature(rootSignature.Get());

  check(failures == 0 && model.violations == 0 && acquisitions > 0,
        prefix + std::to_string(threads) + " threads x " + std::to_string(rounds)
            + " acquire / release rounds: live slots never handed out twice, a live sampler slot serves one description");
  check(heap.usedResourceDescriptors() == 1 && heap.usedSamplerDescriptors() == 0,
        prefix + "every slot and sampler is free once all threads released theirs");
  check(listOk && binds > 0 && SUCCEEDED(list->Close()), prefix + "cmdBind records while the root signature changes on another thread");
  check(drainIsExact(heap, kCapacity - 1), prefix + "the free list hands out every slot exactly once afterwards");

  // Sampler deduplication under contention: all threads acquire the same
  // few descriptions at once and must agree on one slot per description.
  std::vector<std::vector<uint32_t>> seen(threads);
  {
    std::atomic<uint32_t>    ready{0};
    std::vector<std::thread> dedup;
    for(uint32_t t = 0; t < threads; t++)
    {
      dedup.emplace_back([&, t]() {
        ready++;
        while(ready < threads)
        {
        }
        for(uint32_t v = 0; v < kVariants; v++)
          seen[t].push_back(heap.acquireSamplerDescriptor(samplerDesc((v + t) % kVariants)));
      });
    }
    for(std::thread& thread : dedup)
      thread.join();
  }
  bool agree = heap.usedSamplerDescriptors() == kVariants;
  for(uint32_t t = 0; t < threads; t++)
  {
    for(uint32_t v = 0; v < kVariants; v++)
    {
      agree = agree && seen[t][v] == seen[0][(v + t) % kVariants];
    }
  }
  std::set<uint32_t> distinct(seen[0].begin(), seen[0].end());
  check(agree && distinct.size() == kVariants, prefix + "concurrent acquisitions of equal descriptions share one slot per description");
  for(uint32_t t = 0; t < threads; t++)
  {
    for(uint32_t slot : seen[t])
      heap.releaseSamplerDescriptor(slot);
  }
  check(heap.usedSamplerDescriptors() == 0, prefix + "the shared samplers are freed after one release per acquisition");

  heap.deinit();
}

}  // namespace

void runDescriptorHeapSuite(const TestEnv& env)
{
  testReleaseChecks(env);
  testLeakReport(env);
  testWriteChecks(env);
  testConcurrency(env);
}
