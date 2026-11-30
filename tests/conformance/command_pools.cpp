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

// ManagedCommandPools in both modes, on the three queue types, and ScopeCommandList.
//
// The class is not thread-safe (no lock; nvvk's is not either): the stress
// gives every thread its own instance and shares the QueueTimelines, which
// are. Each thread runs thousands of acquire / record / submit / recycle
// cycles, checks that an allocator only comes back once the state of its
// previous submission is signaled, aborts some lists, and verifies the data
// its lists wrote against a CPU model periodically and at the end.

#include "sync_test_util.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <map>
#include <random>
#include <thread>
#include <vector>

#include <nvdx12/barriers.hpp>
#include <nvdx12/command_pools.hpp>
#include <nvdx12/commands.hpp>
#include <nvdx12/queue.hpp>

namespace {

using synctest::ComPtr;
using Mode = nvdx12::ManagedCommandPools::Mode;

// Exposes the protected state the contract talks about.
struct PoolsProbe : nvdx12::ManagedCommandPools
{
  PoolsProbe() = default;
  PoolsProbe(PoolsProbe&& other) noexcept
      : nvdx12::ManagedCommandPools(std::move(other))
  {
  }
  PoolsProbe& operator=(PoolsProbe&& other) noexcept
  {
    nvdx12::ManagedCommandPools::operator=(std::move(other));
    return *this;
  }
  size_t poolCount() const { return m_managedPools.size(); }
  bool   hasDevice() const { return m_device != nullptr; }
};

ID3D12GraphicsCommandList7* const kSentinel = reinterpret_cast<ID3D12GraphicsCommandList7*>(uintptr_t(0x1234));

const char* typeName(D3D12_COMMAND_LIST_TYPE type)
{
  switch(type)
  {
    case D3D12_COMMAND_LIST_TYPE_DIRECT:
      return "DIRECT";
    case D3D12_COMMAND_LIST_TYPE_COMPUTE:
      return "COMPUTE";
    default:
      return "COPY";
  }
}

// SEMAPHORE_STATE mode driven by CPU-signaled fence values: the lists are
// closed but never executed, the pools only look at the states.
void testSemaphoreStateMode(const TestEnv& env, D3D12_COMMAND_LIST_TYPE type)
{
  auto              check  = env.check;
  ID3D12Device*     device = env.ctx.getDevice();
  const std::string prefix = std::string("ManagedCommandPools SEMAPHORE_STATE ") + typeName(type) + ": ";

  ComPtr<ID3D12Fence> fence;
  nvdx12::createTimelineSemaphore(device, 0, fence);
  auto state = [&](uint64_t value) { return nvdx12::SemaphoreState::makeFixed(fence, value); };

  PoolsProbe pools;
  check(pools.init(device, type, Mode::SEMAPHORE_STATE, D3D12_COMMAND_LIST_FLAG_NONE, 3) == S_OK
            && pools.poolCount() == 0 && pools.getWaitCount() == 0,
        prefix + "init creates no allocator up front");

  ID3D12GraphicsCommandList7* lists[3]{};
  bool                        grow = true;
  for(uint32_t i = 0; i < 3; i++)
  {
    grow = grow && pools.acquireCommandBuffer(state(i + 1), lists[i]) == S_OK && lists[i] && pools.poolCount() == i + 1
           && lists[i]->GetType() == type && SUCCEEDED(lists[i]->Close());
  }
  check(grow && lists[0] != lists[1] && lists[1] != lists[2] && lists[0] != lists[2] && pools.getWaitCount() == 0,
        prefix + "grows lazily up to maxPoolCount with recording lists of the type");

  ID3D12GraphicsCommandList7* cmd = kSentinel;
  check(pools.acquireCommandBuffer(state(4), cmd, 0) == WAIT_TIMEOUT && cmd == kSentinel && pools.getWaitCount() == 1
            && pools.poolCount() == 3,
        prefix + "at maxPoolCount a timed-out wait (0 ns) returns WAIT_TIMEOUT, cmd untouched, getWaitCount + 1");
  check(pools.acquireCommandBuffer(state(4), cmd, 5'000'000) == WAIT_TIMEOUT && cmd == kSentinel && pools.getWaitCount() == 2,
        prefix + "a timed-out wait (5 ms) returns WAIT_TIMEOUT");

  fence->Signal(2);
  cmd = nullptr;
  check(pools.acquireCommandBuffer(state(4), cmd) == S_OK && cmd == lists[0] && pools.getWaitCount() == 2 && pools.poolCount() == 3,
        prefix + "a signaled allocator is recycled (same list object) without waiting");
  cmd->Close();
  check(pools.acquireCommandBuffer(state(5), cmd) == S_OK && cmd == lists[1] && pools.getWaitCount() == 2,
        prefix + "the next signaled allocator is recycled");
  cmd->Close();

  // In flight: lists[0] (4), lists[1] (5), lists[2] (3, the oldest acquisition).
  std::thread signaler([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    fence->Signal(3);
  });
  cmd              = nullptr;
  const HRESULT hr = pools.acquireCommandBuffer(state(6), cmd);
  signaler.join();
  // 3 waits, or still 2 if the signal came before the scan (a 30 ms window).
  const uint32_t waits = pools.getWaitCount();
  check(hr == S_OK && cmd == lists[2] && waits >= 2,
        prefix + "at maxPoolCount recycles the oldest acquisition, waiting while it is pending");

  // Abort a recording list.
  check(pools.releaseCommandBuffer(cmd) == S_OK, prefix + "releaseCommandBuffer on a recording list -> S_OK");
  ID3D12GraphicsCommandList7* again = nullptr;
  check(pools.acquireCommandBuffer(state(6), again) == S_OK && again && pools.poolCount() == 3
            && pools.getWaitCount() == waits && SUCCEEDED(again->Close()),
        prefix + "the next acquire after releaseCommandBuffer reuses the allocator with a working list");

  synctest::EmptyList foreign;
  foreign.init(device, type);
  ComPtr<ID3D12GraphicsCommandList7> foreign7;
  foreign.list.As(&foreign7);
  check(pools.releaseCommandBuffer(foreign7.Get()) == E_INVALIDARG && pools.releaseCommandBuffer(nullptr) == E_INVALIDARG,
        prefix + "releaseCommandBuffer of an unknown list -> E_INVALIDARG");

  fence->Signal(100);
  check(pools.releaseCompleted() == S_OK, prefix + "releaseCompleted");
  bool noGrowth = true;
  for(uint32_t i = 0; i < 3; i++)
  {
    ID3D12GraphicsCommandList7* list = nullptr;
    noGrowth = noGrowth && pools.acquireCommandBuffer(state(101 + i), list) == S_OK && SUCCEEDED(list->Close());
  }
  check(noGrowth && pools.poolCount() == 3 && pools.getWaitCount() == waits,
        prefix + "completed allocators are reused, no growth, no wait");
  fence->Signal(200);
  pools.deinit();
  check(!pools.hasDevice() && pools.poolCount() == 0, prefix + "deinit");

  // A signaled allocator is reused before a new one is created.
  PoolsProbe single;
  single.init(device, type, Mode::SEMAPHORE_STATE, D3D12_COMMAND_LIST_FLAG_NONE, 8);
  ID3D12GraphicsCommandList7* a = nullptr;
  ID3D12GraphicsCommandList7* b = nullptr;
  single.acquireCommandBuffer(state(201), a);
  a->Close();
  fence->Signal(201);
  single.acquireCommandBuffer(state(202), b);
  b->Close();
  check(a == b && single.poolCount() == 1, prefix + "a signaled allocator is reused before growing");
  fence->Signal(202);
  single.deinit();
}

// Lists recorded and executed for real, both modes, data checked.
void testExecution(const TestEnv& env)
{
  auto          check  = env.check;
  ID3D12Device* device = env.ctx.getDevice();

  constexpr uint64_t kBytes = 4096;
  nvdx12::Buffer     upload, middle, readback;
  synctest::makeBuffer(env, upload, kBytes, nvdx12::MemoryUsage::eHostUpload);
  synctest::makeBuffer(env, middle, kBytes, nvdx12::MemoryUsage::eDevice);
  synctest::makeBuffer(env, readback, kBytes, nvdx12::MemoryUsage::eHostReadback);
  auto record = [&](ID3D12GraphicsCommandList7* cmd, uint64_t salt) {
    synctest::fillPattern(upload.mapping, kBytes, salt);
    nvdx12::cmdCopyBuffer(cmd, upload, middle);
    nvdx12::cmdMemoryBarrier(cmd, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST,
                             D3D12_BARRIER_ACCESS_COPY_SOURCE);
    nvdx12::cmdCopyBuffer(cmd, middle, readback);
    cmd->Close();
  };
  nvdx12::QueueTimeline& queue = env.directQueue;

  // SEMAPHORE_STATE with dynamic and fixed states of a QueueTimeline.
  {
    PoolsProbe pools;
    pools.init(device, D3D12_COMMAND_LIST_TYPE_DIRECT, Mode::SEMAPHORE_STATE, D3D12_COMMAND_LIST_FLAG_NONE, 2);
    bool                        ok    = true;
    ID3D12GraphicsCommandList7* first = nullptr;
    for(uint32_t round = 0; round < 6; round++)
    {
      nvdx12::SemaphoreState state = (round & 1) ? queue.createDynamicSemaphoreState() : queue.createNextFixedSemaphoreState();
      ID3D12GraphicsCommandList7* cmd = nullptr;
      ok                              = ok && pools.acquireCommandBuffer(state, cmd) == S_OK;
      if(round == 0)
        first = cmd;
      record(cmd, 500 + round);
      queue.submit(cmd, state);
      ok = ok && state.wait(UINT64_MAX) == S_OK && synctest::matchesPattern(readback.mapping, kBytes, 500 + round);
    }
    check(ok && pools.poolCount() == 1 && pools.getWaitCount() == 0 && first,
          "ManagedCommandPools SEMAPHORE_STATE: executed lists with fixed / dynamic states, completed allocator recycled");
    pools.deinit();
  }

  // EXPLICIT_INDEX.
  {
    PoolsProbe pools;
    check(pools.init(device, D3D12_COMMAND_LIST_TYPE_DIRECT, Mode::EXPLICIT_INDEX, D3D12_COMMAND_LIST_FLAG_NONE, 3) == S_OK
              && pools.poolCount() == 3,
          "ManagedCommandPools EXPLICIT_INDEX: init creates maxPoolCount allocators up front");
    ID3D12GraphicsCommandList7* l0  = nullptr;
    ID3D12GraphicsCommandList7* l0b = nullptr;
    ID3D12GraphicsCommandList7* l1  = nullptr;
    bool                        ok  = pools.acquireCommandBuffer(0, l0) == S_OK && l0;
    record(l0, 600);
    queue.waitForValue(queue.submit(l0));
    ok = ok && synctest::matchesPattern(readback.mapping, kBytes, 600);
    ok = ok && pools.acquireCommandBuffer(0, l0b) == S_OK;
    check(ok && l0b == l0, "ManagedCommandPools EXPLICIT_INDEX: same index twice after completion -> same list object");
    record(l0b, 601);
    queue.waitForValue(queue.submit(l0b));
    check(synctest::matchesPattern(readback.mapping, kBytes, 601), "ManagedCommandPools EXPLICIT_INDEX: the recycled list executes");
    check(pools.acquireCommandBuffer(1, l1) == S_OK && l1 && l1 != l0, "ManagedCommandPools EXPLICIT_INDEX: another index, another list");
    check(pools.releaseIndexed(2) == S_OK, "ManagedCommandPools::releaseIndexed on an unused index -> S_OK");
    check(pools.releaseCommandBuffer(l1) == S_OK, "ManagedCommandPools EXPLICIT_INDEX: releaseCommandBuffer on a recording list -> S_OK");
    ID3D12GraphicsCommandList7* l1b = nullptr;
    ok                              = pools.acquireCommandBuffer(1, l1b) == S_OK && l1b;
    record(l1b, 602);
    queue.waitForValue(queue.submit(l1b));
    check(ok && synctest::matchesPattern(readback.mapping, kBytes, 602),
          "ManagedCommandPools EXPLICIT_INDEX: acquire after release works");
    check(pools.releaseIndexed(0) == S_OK && pools.releaseIndexed(1) == S_OK, "ManagedCommandPools::releaseIndexed on completed lists");
    pools.deinit();
  }

  // Moves.
  {
    PoolsProbe a;
    a.init(device, D3D12_COMMAND_LIST_TYPE_COMPUTE, Mode::EXPLICIT_INDEX, D3D12_COMMAND_LIST_FLAG_NONE, 2);
    ID3D12GraphicsCommandList7* list = nullptr;
    a.acquireCommandBuffer(1, list);
    PoolsProbe b(std::move(a));
    check(!a.hasDevice() && a.poolCount() == 0 && b.hasDevice() && b.poolCount() == 2,
          "ManagedCommandPools move constructor: the source has no device left");
    check(b.releaseCommandBuffer(list) == S_OK, "ManagedCommandPools move constructor: lists move with the pools");
    PoolsProbe c;
    c                                 = std::move(b);
    ID3D12GraphicsCommandList7* list2 = nullptr;
    check(!b.hasDevice() && c.hasDevice() && c.acquireCommandBuffer(0, list2) == S_OK && list2 && SUCCEEDED(list2->Close()),
          "ManagedCommandPools move assignment: the source has no device left, the target works");
    a.deinit();
    b.deinit();
    c.deinit();
  }

  synctest::destroy(env, upload);
  synctest::destroy(env, middle);
  synctest::destroy(env, readback);
}

// ScopeCommandList submits its list when it leaves the scope, unless the list fails to close.
void testScopeCommandList(const TestEnv& env)
{
  int        submitted     = 0;
  const auto submitAndWait = [&](ID3D12CommandList* list) {
    submitted++;
    env.directQueue.submitAndWait(list);
  };
  {
    nvdx12::ScopeCommandList cmd(env.ctx.getDevice(), submitAndWait, &env.heap);
  }
  const bool scopeSubmits = submitted == 1;
  {
    nvdx12::ScopeCommandList cmd(env.ctx.getDevice(), submitAndWait, &env.heap);
    cmd.get()->Close();  // the destructor's Close then fails
    env.expectLoggedErrors(1);
  }
  env.check(scopeSubmits && submitted == 1 && env.expectLoggedErrors(0) == 0,
            "ScopeCommandList: the list is submitted when the scope ends, not when it fails to close");
}

//--------------------------------------------------------------------------------------------------
// Stress

struct ThreadResult
{
  uint64_t cycles{}, aborts{}, timeouts{}, waits{}, gateErrors{}, dataErrors{}, poolOverflow{}, failures{};
  uint64_t snapshotHash{};
  bool     snapshotTaken{false};
};

// One thread: its own pools, its slots [slotBase, slotBase + slots) of `target`.
void stressThread(const TestEnv&         env,
                  nvdx12::QueueTimeline& queue,
                  uint32_t               threadIndex,
                  uint64_t               seed,
                  uint32_t               cycles,
                  uint32_t               snapshotCycle,
                  const nvdx12::Buffer&  tokens,
                  uint64_t               tokenBase,
                  const nvdx12::Buffer&  target,
                  const nvdx12::Buffer&  readback,
                  uint32_t               slotBase,
                  uint32_t               slots,
                  ThreadResult&          result)
{
  ID3D12Device*                 device = env.ctx.getDevice();
  const D3D12_COMMAND_LIST_TYPE type   = D3D12_COMMAND_LIST_TYPE(queue.getQueueInfo().familyIndex);
  std::mt19937_64               rng(seed);
  const bool                    explicitMode = threadIndex % 3 == 2;
  const uint32_t                maxPools     = 1 + uint32_t(rng() % 8);

  PoolsProbe pools;
  if(FAILED(pools.init(device, type, explicitMode ? Mode::EXPLICIT_INDEX : Mode::SEMAPHORE_STATE, D3D12_COMMAND_LIST_FLAG_NONE, maxPools)))
  {
    result.failures++;
    return;
  }
  std::vector<uint32_t>                                         model(slots, 0xFFFFFFFFu);  // token index per slot
  std::map<ID3D12GraphicsCommandList7*, nvdx12::SemaphoreState> lastState;
  std::vector<uint64_t>                                         ringValues(maxPools, 0);
  nvdx12::SemaphoreState                                        lastSubmit;

  auto verify = [&](bool snapshot) {
    lastSubmit.wait(UINT64_MAX);
    // Read the slots back through a list from the pools as well.
    nvdx12::SemaphoreState      state = queue.createDynamicSemaphoreState();
    ID3D12GraphicsCommandList7* cmd   = nullptr;
    const uint32_t              index = uint32_t(rng() % maxPools);
    if(explicitMode)
    {
      queue.waitForValue(ringValues[index]);
      if(pools.acquireCommandBuffer(index, cmd) != S_OK)
      {
        result.failures++;
        return;
      }
    }
    else if(pools.acquireCommandBuffer(state, cmd) != S_OK)
    {
      result.failures++;
      return;
    }
    nvdx12::cmdCopyBuffer(cmd, target, uint64_t(slotBase) * 4, readback, uint64_t(slotBase) * 4, uint64_t(slots) * 4);
    cmd->Close();
    queue.submit(cmd, state);
    if(explicitMode)
      ringValues[index] = state.getTimelineValue();
    else
      lastState[cmd] = state;
    state.wait(UINT64_MAX);
    lastSubmit                 = state;
    const uint32_t* data       = reinterpret_cast<const uint32_t*>(readback.mapping) + slotBase;
    const uint32_t* tokenWords = reinterpret_cast<const uint32_t*>(tokens.mapping) + tokenBase;
    for(uint32_t s = 0; s < slots; s++)
    {
      const uint32_t expected = model[s] == 0xFFFFFFFFu ? 0u : tokenWords[model[s]];
      result.dataErrors += data[s] != expected;
    }
    if(snapshot)
    {
      result.snapshotHash  = hashBytes(data, uint64_t(slots) * 4);
      result.snapshotTaken = true;
    }
  };

  for(uint32_t cycle = 0; cycle < cycles; cycle++)
  {
    if(cycle == snapshotCycle)
      verify(true);
    else if(cycle % 2000 == 0 && cycle > 0)
      verify(false);

    ID3D12GraphicsCommandList7* cmd = nullptr;
    nvdx12::SemaphoreState      state;
    uint32_t                    index = 0;
    if(explicitMode)
    {
      index = cycle % maxPools;
      // The caller gates the reuse in this mode.
      queue.waitForValue(ringValues[index]);
      if(pools.acquireCommandBuffer(index, cmd) != S_OK)
      {
        result.failures++;
        break;
      }
      state = queue.createDynamicSemaphoreState();
    }
    else
    {
      state                      = queue.createDynamicSemaphoreState();
      const bool poll            = rng() % 4 == 0;
      cmd                        = kSentinel;
      const uint32_t waitsBefore = pools.getWaitCount();
      HRESULT        hr          = pools.acquireCommandBuffer(state, cmd, poll ? 0 : ~0ull);
      if(hr == WAIT_TIMEOUT)
      {
        result.timeouts++;
        if(cmd != kSentinel || pools.getWaitCount() != waitsBefore + 1)
          result.failures++;
        hr = pools.acquireCommandBuffer(state, cmd);
      }
      if(hr != S_OK || cmd == kSentinel || !cmd)
      {
        result.failures++;
        break;
      }
      // Fence-gated reuse: the previous submission of this list completed.
      auto it = lastState.find(cmd);
      if(it != lastState.end() && !it->second.testSignaled())
        result.gateErrors++;
      if(pools.poolCount() > maxPools)
        result.poolOverflow++;
    }

    const uint32_t slot  = uint32_t(rng() % slots);
    const uint32_t slot2 = (rng() % 3 == 0) ? uint32_t(rng() % slots) : ~0u;
    const uint32_t token = cycle;
    nvdx12::cmdCopyBuffer(cmd, tokens, (tokenBase + token) * 4, target, uint64_t(slotBase + slot) * 4, 4);
    if(slot2 != ~0u)
      nvdx12::cmdCopyBuffer(cmd, tokens, (tokenBase + token) * 4, target, uint64_t(slotBase + slot2) * 4, 4);

    if(rng() % 25 == 0)
    {
      // Abort: the list never executes and the model is left as is.
      result.aborts++;
      if(pools.releaseCommandBuffer(cmd) != S_OK)
        result.failures++;
      lastState.erase(cmd);
      continue;
    }
    if(slot2 != ~0u)
      model[slot2] = token;
    model[slot] = token;
    cmd->Close();
    queue.submit(cmd, state);
    if(explicitMode)
      ringValues[index] = state.getTimelineValue();
    else
      lastState[cmd] = state;
    lastSubmit = state;
    result.cycles++;
  }
  verify(false);
  result.waits = pools.getWaitCount();
  if(result.waits < result.timeouts)
    result.failures++;
  lastSubmit.wait(UINT64_MAX);
  queue.waitForValue(queue.lastSignaledValue());
  pools.deinit();
}

}  // namespace

namespace {

void stressPools(const TestEnv& env, uint32_t threads, uint32_t cycles, uint32_t snapshotCycle)
{
  auto          check  = env.check;
  ID3D12Device* device = env.ctx.getDevice();

  nvdx12::QueueTimeline computeQueue, copyQueue;
  computeQueue.init(device, env.computeQueue, "pools stress compute");
  copyQueue.init(device, env.copyQueue, "pools stress copy");
  nvdx12::QueueTimeline* timelines[3] = {&env.directQueue, &computeQueue, &copyQueue};

  constexpr uint32_t kSlots = 512;
  nvdx12::Buffer     tokens, target, readback, zeros;
  synctest::makeBuffer(env, tokens, uint64_t(threads) * cycles * 4, nvdx12::MemoryUsage::eHostUpload);
  synctest::makeBuffer(env, target, uint64_t(threads) * kSlots * 4, nvdx12::MemoryUsage::eDevice);
  synctest::makeBuffer(env, readback, uint64_t(threads) * kSlots * 4, nvdx12::MemoryUsage::eHostReadback);
  synctest::makeBuffer(env, zeros, uint64_t(threads) * kSlots * 4, nvdx12::MemoryUsage::eHostUpload);
  memset(zeros.mapping, 0, zeros.bufferSize);
  synctest::runDirect(env, [&](ID3D12GraphicsCommandList7* cmd) { nvdx12::cmdCopyBuffer(cmd, zeros, target); });

  std::mt19937_64       rng = env.rng("command_pools.stress");
  std::vector<uint64_t> seeds(threads);
  for(uint32_t t = 0; t < threads; t++)
  {
    seeds[t] = rng();
    std::mt19937_64 data(seeds[t] ^ 0x70CE);
    uint32_t*       words = reinterpret_cast<uint32_t*>(tokens.mapping) + uint64_t(t) * cycles;
    for(uint32_t i = 0; i < cycles; i++)
      words[i] = uint32_t(data()) | 1u;  // never 0, the initial contents
  }

  std::vector<ThreadResult> results(threads);
  std::vector<std::thread>  workers;
  const auto                start = std::chrono::steady_clock::now();
  for(uint32_t t = 0; t < threads; t++)
  {
    workers.emplace_back([&, t] {
      stressThread(env, *timelines[t % 3], t, seeds[t], cycles, snapshotCycle, tokens, uint64_t(t) * cycles, target,
                   readback, t * kSlots, kSlots, results[t]);
    });
  }
  for(std::thread& worker : workers)
    worker.join();
  for(nvdx12::QueueTimeline* timeline : timelines)
    timeline->waitIdle();
  const double seconds = synctest::secondsSince(start);

  ThreadResult total;
  uint64_t     hash      = 0;
  bool         snapshots = true;
  for(const ThreadResult& r : results)
  {
    total.cycles += r.cycles;
    total.aborts += r.aborts;
    total.timeouts += r.timeouts;
    total.waits += r.waits;
    total.gateErrors += r.gateErrors;
    total.dataErrors += r.dataErrors;
    total.poolOverflow += r.poolOverflow;
    total.failures += r.failures;
    snapshots = snapshots && r.snapshotTaken;
    hash      = hashBytes(&r.snapshotHash, sizeof(r.snapshotHash), hash);
  }
  printf("  pools: %u threads, %llu submitted cycles, %llu aborts, %llu WAIT_TIMEOUT polls, %llu waits in %.2f s\n",
         threads, (unsigned long long)total.cycles, (unsigned long long)total.aborts,
         (unsigned long long)total.timeouts, (unsigned long long)total.waits, seconds);
  check(total.failures == 0, "stress ManagedCommandPools: every acquire / release / init succeeded, WAIT_TIMEOUT left cmd untouched");
  check(total.gateErrors == 0, "stress ManagedCommandPools: lists only recycled once their previous submission is signaled ("
                                   + std::to_string(total.gateErrors) + " violations)");
  check(total.poolOverflow == 0, "stress ManagedCommandPools: never more than maxPoolCount allocators");
  check(total.dataErrors == 0, "stress ManagedCommandPools: GPU data matches the model (periodic and final, "
                                   + std::to_string(total.dataErrors) + " bad slots)");
  check(snapshots, "stress ManagedCommandPools: snapshot verified on every thread");
  env.result("command_pools.stress", hash);

  computeQueue.deinit();
  copyQueue.deinit();
  synctest::destroy(env, tokens);
  synctest::destroy(env, target);
  synctest::destroy(env, readback);
  synctest::destroy(env, zeros);
}

}  // namespace

void runCommandPoolSuite(const TestEnv& env)
{
  for(D3D12_COMMAND_LIST_TYPE type : {D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY})
    testSemaphoreStateMode(env, type);
  testExecution(env);
  testScopeCommandList(env);

  if(env.stress)
  {
    // Every thread verifies and hashes its slots after `snapshotCycle` cycles, identically on every device.
    const uint32_t cycles = (env.warp ? 2000u : 10000u) * env.iterations;
    stressPools(env, 6, cycles, 1500);
  }
}
