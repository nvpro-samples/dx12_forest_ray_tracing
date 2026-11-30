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

// SemaphoreState, SemaphoreStateSignalCache, QueueTimeline (SubmitInfo across
// the DIRECT / COMPUTE / COPY queues, listeners, concurrent signals and
// submissions) and the free command helpers of nvdx12/commands.hpp.
//
// Stress: threads run chains of copies hopping randomly between the three
// queues, each step waiting on the previous one (SubmitInfo wait states,
// SemaphoreInfo waits, or a CPU wait before a span submit); a step
// copies the previous step's block, so a broken wait shows in the data. A
// second part copies random images (sizes, mips, layers, formats) with
// cmdCopyImage and checks every byte against the CPU model.

#include "sync_test_util.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>

#include <nvdx12/barriers.hpp>
#include <nvdx12/commands.hpp>
#include <nvdx12/formats.hpp>
#include <nvdx12/queue.hpp>
#include <nvdx12/semaphore.hpp>
#include <nvdx12/upload_ring.hpp>

namespace {

using synctest::ComPtr;
using synctest::runDirect;
using Clock            = std::chrono::steady_clock;
constexpr uint64_t kMs = 1'000'000ull;  // nanoseconds

std::span<ID3D12CommandList* const> noLists()
{
  return {};
}

//--------------------------------------------------------------------------------------------------
// SemaphoreState / SemaphoreStateSignalCache

void testSemaphoreState(const TestEnv& env)
{
  auto          check  = env.check;
  ID3D12Device* device = env.ctx.getDevice();

  ComPtr<ID3D12Fence> fence;
  check(SUCCEEDED(nvdx12::createTimelineSemaphore(device, 5, fence)) && fence && fence->GetCompletedValue() == 5,
        "createTimelineSemaphore: S_OK, initial value");
  if(!fence)
    return;

  {
    nvdx12::SemaphoreState        state;
    const nvdx12::SemaphoreState& cstate = state;
    check(!state.isValid() && !state.isFixed() && !state.isDynamic() && !cstate.canWait() && !cstate.testSignaled()
              && cstate.getTimelineValue() == 0 && cstate.wait(0) == E_FAIL && cstate.wait(UINT64_MAX) == E_FAIL,
          "SemaphoreState: a default state is invalid, cannot be waited on (E_FAIL) and is not signaled");
  }

  // Fixed states.
  {
    const nvdx12::SemaphoreState done    = nvdx12::SemaphoreState::makeFixed(fence, 5);
    const nvdx12::SemaphoreState earlier = nvdx12::SemaphoreState::makeFixed(fence, 2);
    const nvdx12::SemaphoreState pending = nvdx12::SemaphoreState::makeFixed(fence, 6);
    check(done.isValid() && done.isFixed() && !done.isDynamic() && done.getTimelineValue() == 5
              && done.getSemaphore() == fence.Get() && done.canWait(),
          "SemaphoreState::makeFixed: fence and value");
    check(done.testSignaled() && earlier.testSignaled() && done.wait(0) == S_OK && earlier.wait(0) == S_OK
              && done.wait(UINT64_MAX) == S_OK,
          "SemaphoreState: a fixed state whose fence completed value >= its value is signaled (wait S_OK)");
    check(!pending.testSignaled() && pending.wait(0) == WAIT_TIMEOUT, "SemaphoreState::wait(0) on a pending value -> WAIT_TIMEOUT");
    const auto    start   = Clock::now();
    const HRESULT timeout = pending.wait(30 * kMs);
    // A Windows wait may expire up to one clock tick (15.6 ms by default) early.
    check(timeout == WAIT_TIMEOUT && synctest::secondsSince(start) >= 0.01,
          "SemaphoreState::wait(30 ms) on a pending value times out after about the timeout");
    check(pending.wait(1) == WAIT_TIMEOUT, "SemaphoreState::wait(1 ns) rounds up to a real wait and times out");
    check(pending.getSemaphoreCounterValue() == 5, "SemaphoreState::getSemaphoreCounterValue");

    std::thread   signaler([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      fence->Signal(6);
    });
    const HRESULT infinite = pending.wait(UINT64_MAX);
    signaler.join();
    check(infinite == S_OK && pending.testSignaled(), "SemaphoreState::wait(infinite) returns S_OK once another thread signals");

    const nvdx12::SemaphoreState next = nvdx12::SemaphoreState::makeFixed(fence, 7);
    std::thread                  signaler2([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      fence->Signal(7);
    });
    const HRESULT                finite = next.wait(10'000 * kMs);
    signaler2.join();
    check(finite == S_OK && next.testSignaled(), "SemaphoreState::wait(10 s) returns S_OK when signaled before the timeout");
    check(next.wait(UINT64_MAX - 1) == S_OK, "SemaphoreState::wait(near UINT64_MAX) on a completed value");

    const nvdx12::SemaphoreInfo  info{fence, 9};
    const nvdx12::SemaphoreState fromInfo = nvdx12::SemaphoreState::makeFixed(info);
    const nvdx12::SemaphoreInfo  submit   = nvdx12::makeSemaphoreSubmitInfo(fromInfo);
    const nvdx12::SemaphoreInfo  submit2  = nvdx12::makeSemaphoreSubmitInfo(nvdx12::SemaphoreSubmitState{fromInfo});
    check(fromInfo.getSemaphore() == fence.Get() && fromInfo.getTimelineValue() == 9 && submit.semaphore.Get() == fence.Get()
              && submit.value == 9 && submit2.semaphore.Get() == fence.Get() && submit2.value == 9,
          "makeFixed(SemaphoreInfo) / makeSemaphoreSubmitInfo return the fence and the value");
  }

  // Dynamic states.
  {
    nvdx12::SemaphoreState       dynamic   = nvdx12::SemaphoreState::makeDynamic(fence);
    nvdx12::SemaphoreState       copy      = dynamic;
    const nvdx12::SemaphoreState constCopy = dynamic;
    check(dynamic.isValid() && dynamic.isDynamic() && !dynamic.isFixed() && dynamic.getTimelineValue() == 0
              && dynamic.getSemaphore() == fence.Get(),
          "SemaphoreState::makeDynamic: valid, dynamic, no value");
    check(!constCopy.canWait() && !copy.canWait() && !constCopy.testSignaled() && !copy.testSignaled()
              && constCopy.wait(0) == E_FAIL && copy.wait(UINT64_MAX) == E_FAIL && copy.isDynamic(),
          "SemaphoreState: a dynamic state without value: wait E_FAIL, testSignaled false, canWait false");

    const uint64_t value = fence->GetCompletedValue() + 2;
    dynamic.setDynamicValue(value);
    check(dynamic.isFixed() && dynamic.getTimelineValue() == value, "SemaphoreState::setDynamicValue fixates the state it is called on");
    check(copy.getTimelineValue() == value && constCopy.getTimelineValue() == value && constCopy.canWait() && copy.canWait(),
          "SemaphoreState::setDynamicValue is seen by every copy");
    check(!constCopy.testSignaled() && constCopy.wait(0) == WAIT_TIMEOUT && copy.wait(0) == WAIT_TIMEOUT,
          "SemaphoreState: copies of a dynamic state wait on the value set later");
    check(copy.isFixed() && !copy.isDynamic(), "SemaphoreState: the non-const wait fixates a copy whose value is known");
    nvdx12::SemaphoreState another = constCopy;
    check(another.getTimelineValueFixated() == value && another.isFixed(), "SemaphoreState::getTimelineValueFixated");
    fence->Signal(value);
    check(constCopy.testSignaled() && copy.testSignaled() && constCopy.wait(0) == S_OK,
          "SemaphoreState: dynamic copies are signaled once the fence reaches the value");
  }

  // SemaphoreStateSignalCache.
  {
    ComPtr<ID3D12Fence> other;
    nvdx12::createTimelineSemaphore(device, 0, other);
    const uint64_t                    completed = fence->GetCompletedValue();
    nvdx12::SemaphoreStateSignalCache cache;
    const nvdx12::SemaphoreState      s1 = nvdx12::SemaphoreState::makeFixed(fence, completed);
    const nvdx12::SemaphoreState      s2 = nvdx12::SemaphoreState::makeFixed(fence, completed + 1);
    check(cache.testSignaled(s1) && cache.semaphore.Get() == fence.Get() && cache.timelineValue == completed,
          "SemaphoreStateSignalCache: the first test queries the fence");
    fence->Signal(completed + 1);
    check(!cache.testSignaled(s2) && cache.timelineValue == completed,
          "SemaphoreStateSignalCache: a cached fence is queried once (a later completion is not seen)");
    const nvdx12::SemaphoreState pendingConst = nvdx12::SemaphoreState::makeDynamic(fence);
    nvdx12::SemaphoreState       pending      = nvdx12::SemaphoreState::makeDynamic(fence);
    check(!cache.testSignaled(pendingConst) && !cache.testSignaled(pending), "SemaphoreStateSignalCache: value 0 -> false");
    const nvdx12::SemaphoreState s3 = nvdx12::SemaphoreState::makeFixed(other, 1);
    check(!cache.testSignaled(s3) && cache.semaphore.Get() == other.Get() && cache.timelineValue == 0,
          "SemaphoreStateSignalCache: another fence is queried");
    check(cache.testSignaled(s2) && cache.timelineValue == completed + 1,
          "SemaphoreStateSignalCache: switching back re-queries the first fence");
    nvdx12::SemaphoreState dynamic = nvdx12::SemaphoreState::makeDynamic(fence);
    nvdx12::SemaphoreState dynCopy = dynamic;
    dynamic.setDynamicValue(completed + 1);
    check(cache.testSignaled(dynCopy) && dynCopy.isFixed(), "SemaphoreStateSignalCache: the non-const test fixates a dynamic state");
  }
}

//--------------------------------------------------------------------------------------------------
// QueueTimeline

void testQueueTimelineBasics(const TestEnv& env)
{
  auto          check  = env.check;
  ID3D12Device* device = env.ctx.getDevice();

  {
    nvdx12::QueueTimeline bad;
    check(bad.init(device, nvdx12::QueueInfo{}) == E_INVALIDARG && bad.init(nullptr, env.computeQueue) == E_INVALIDARG
              && !bad.getFence(),
          "QueueTimeline::init without a device or queue -> E_INVALIDARG");
  }

  nvdx12::QueueTimeline queue;
  if(!check(SUCCEEDED(queue.init(device, env.computeQueue, "conformance compute")), "QueueTimeline::init (COMPUTE)"))
    return;
  check(queue.getQueue() == env.computeQueue.queue.Get() && queue.getFence() != nullptr
            && queue.getQueueInfo().familyIndex == env.computeQueue.familyIndex && queue.getTimestampFrequency() > 0,
        "QueueTimeline: queue, fence, queue info, timestamp frequency");
  check(queue.lastSignaledValue() == 0 && queue.completedValue() == 0 && queue.waitForValue(0) == S_OK && queue.isComplete(0),
        "QueueTimeline: a new timeline is at 0; waitForValue(0) S_OK");

  const nvdx12::SemaphoreState next = queue.createNextFixedSemaphoreState();
  check(next.isFixed() && next.getTimelineValue() == 1 && next.getSemaphore() == queue.getFence(),
        "QueueTimeline::createNextFixedSemaphoreState: lastSignaledValue + 1 on the queue's fence");
  const uint64_t a = queue.signal();
  const uint64_t b = queue.signal();
  const uint64_t c = queue.submit(noLists());
  check(a == 1 && b == 2 && c == 3 && queue.lastSignaledValue() == 3, "QueueTimeline: signal / submit return values +1");
  check(queue.waitForValue(c) == S_OK && queue.isComplete(c) && queue.completedValue() >= c && next.testSignaled(),
        "QueueTimeline::waitForValue(v) then isComplete(v)");
  check(queue.createNextFixedSemaphoreState().getTimelineValue() == queue.lastSignaledValue() + 1,
        "QueueTimeline: createNextFixedSemaphoreState == lastSignaledValue + 1");

  nvdx12::SemaphoreState empty;
  uint64_t               v = queue.submit(noLists(), empty);
  check(empty.isFixed() && empty.getTimelineValue() == v && empty.getSemaphore() == queue.getFence(),
        "QueueTimeline::submit(lists, state): an empty state becomes fixed on the submission");
  nvdx12::SemaphoreState       dynamic = queue.createDynamicSemaphoreState();
  const nvdx12::SemaphoreState copy    = dynamic;
  const bool                   before  = copy.canWait();
  v                                    = queue.submit(noLists(), dynamic);
  check(!before && copy.getTimelineValue() == v && dynamic.getTimelineValue() == v && copy.getSemaphore() == queue.getFence(),
        "QueueTimeline::submit(lists, dynamicState) sets the value in every copy");
  nvdx12::SemaphoreState fixedNext = queue.createNextFixedSemaphoreState();
  v                                = queue.submit(noLists(), fixedNext);
  check(fixedNext.getTimelineValue() == v, "QueueTimeline::submit(lists, state): a fixed next state keeps its value");
  queue.waitIdle();
  check(queue.isComplete(queue.lastSignaledValue()) && fixedNext.testSignaled() && copy.testSignaled(), "QueueTimeline::waitIdle");

  // Listeners: once per signal, in order; submissions with their lists; not after removal.
  {
    synctest::EmptyList l0, l1;
    l0.init(device, D3D12_COMMAND_LIST_TYPE_COMPUTE);
    l1.init(device, D3D12_COMMAND_LIST_TYPE_COMPUTE);
    std::vector<std::pair<char, uint64_t>> events;
    std::vector<size_t>                    listCounts;
    std::vector<uint64_t>                  second;
    const auto hs  = queue.addSignalListener([&](uint64_t value) { events.push_back({'s', value}); });
    const auto hs2 = queue.addSignalListener([&](uint64_t value) { second.push_back(value); });
    const auto hb  = queue.addSubmitListener([&](std::span<ID3D12CommandList* const> lists, uint64_t value) {
      events.push_back({'b', value});
      listCounts.push_back(lists.size());
    });
    check(hs != hs2 && hs != hb && hs2 != hb, "QueueTimeline::add*Listener: distinct handles");

    ID3D12CommandList* lists[] = {l0.get(), l1.get()};
    const uint64_t     s1      = queue.signal();
    const uint64_t     b1      = queue.submit(std::span<ID3D12CommandList* const>(lists, 2));
    nvdx12::SubmitInfo info;
    info.append(l0.get());
    nvdx12::SemaphoreState                       infoState;
    const HRESULT                                hr       = queue.submit(info, infoState);
    const uint64_t                               b2       = infoState.getTimelineValue();
    const std::vector<std::pair<char, uint64_t>> expected = {{'s', s1}, {'s', b1}, {'b', b1}, {'s', b2}, {'b', b2}};
    check(SUCCEEDED(hr) && events == expected && listCounts == std::vector<size_t>{2, 1}
              && second == std::vector<uint64_t>{s1, b1, b2},
          "QueueTimeline listeners: called once per signal / submission, in order, with the lists");

    queue.removeSignalListener(hs);
    queue.removeSubmitListener(hb);
    queue.removeSignalListener(12345);  // unknown handle: no-op
    queue.signal();
    queue.submit(l0.get());
    check(events.size() == expected.size() && second.size() == 5, "QueueTimeline::remove*Listener: removed listeners are not called");
    queue.removeSignalListener(hs2);
    queue.waitIdle();
  }

  queue.deinit();
  check(!queue.getFence() && !queue.getQueue() && queue.lastSignaledValue() == 0, "QueueTimeline::deinit clears the timeline");
  check(SUCCEEDED(queue.init(device, env.computeQueue)) && queue.signal() == 1, "QueueTimeline: re-init after deinit restarts at 1");
  queue.waitIdle();
  queue.deinit();
}

// SubmitInfo across queues: a COPY submission waits on the next state of the
// DIRECT queue, whose submission waits on a CPU-signaled fence.
void testSubmitInfo(const TestEnv& env)
{
  auto          check  = env.check;
  ID3D12Device* device = env.ctx.getDevice();

  nvdx12::QueueTimeline copyQueue, computeQueue;
  if(!check(SUCCEEDED(copyQueue.init(device, env.copyQueue, "conformance copy"))
                && SUCCEEDED(computeQueue.init(device, env.computeQueue, "conformance compute")),
            "QueueTimeline::init (COPY, COMPUTE)"))
    return;

  constexpr uint64_t kBytes = 4096;
  nvdx12::Buffer     upload, middle, readback;
  synctest::makeBuffer(env, upload, kBytes, nvdx12::MemoryUsage::eHostUpload);
  synctest::makeBuffer(env, middle, kBytes, nvdx12::MemoryUsage::eDevice);
  synctest::makeBuffer(env, readback, kBytes, nvdx12::MemoryUsage::eHostReadback);
  synctest::fillPattern(upload.mapping, kBytes, 0x5157);
  memset(readback.mapping, 0, kBytes);

  ComPtr<ID3D12Fence> gate, signalA, signalB, signalC;
  nvdx12::createTimelineSemaphore(device, 0, gate);
  nvdx12::createTimelineSemaphore(device, 0, signalA);
  nvdx12::createTimelineSemaphore(device, 0, signalB);
  nvdx12::createTimelineSemaphore(device, 0, signalC);

  // List A (DIRECT): upload -> middle. List B (COPY): middle -> readback.
  ComPtr<ID3D12CommandAllocator> poolA = nvdx12::createTransientCommandPool(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
  ComPtr<ID3D12CommandAllocator> poolB = nvdx12::createTransientCommandPool(device, D3D12_COMMAND_LIST_TYPE_COPY);
  ComPtr<ID3D12GraphicsCommandList7> cmdA = nvdx12::createSingleTimeCommands(device, poolA.Get(), D3D12_COMMAND_LIST_TYPE_DIRECT);
  ComPtr<ID3D12GraphicsCommandList7> cmdB = nvdx12::createSingleTimeCommands(device, poolB.Get(), D3D12_COMMAND_LIST_TYPE_COPY);
  nvdx12::cmdCopyBuffer(cmdA.Get(), upload, middle);
  nvdx12::cmdCopyBuffer(cmdB.Get(), middle, readback);
  cmdA->Close();
  cmdB->Close();

  nvdx12::QueueTimeline& direct     = env.directQueue;
  nvdx12::SemaphoreState nextStateA = direct.createNextFixedSemaphoreState();

  nvdx12::SubmitInfo infoB;
  infoB.append(cmdB.Get());
  infoB.waitSemaphoreStates.push_back({nextStateA});
  infoB.signalSemaphores.push_back({signalA, 5});
  infoB.signalSemaphoreStates.push_back({nvdx12::SemaphoreState::makeFixed(signalB, 3)});
  nvdx12::SemaphoreState ownDynamic = copyQueue.createDynamicSemaphoreState();
  infoB.signalSemaphoreStates.push_back({ownDynamic});
  nvdx12::SemaphoreState submittedB;
  const HRESULT          hrB = copyQueue.submit(infoB, submittedB);
  check(hrB == S_OK && submittedB.isFixed() && submittedB.getSemaphore() == copyQueue.getFence()
            && submittedB.getTimelineValue() == copyQueue.lastSignaledValue(),
        "QueueTimeline::submit(SubmitInfo): S_OK, submitState is the submission on the queue's fence");
  check(ownDynamic.getTimelineValue() == submittedB.getTimelineValue(),
        "QueueTimeline::submit(SubmitInfo): a dynamic state of the queue's fence in signalSemaphoreStates gets the submission value");

  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  const bool bHeld = !submittedB.testSignaled() && signalA->GetCompletedValue() == 0;

  nvdx12::SubmitInfo infoA;
  infoA.append(cmdA.Get(), nextStateA);
  infoA.waitSemaphores.push_back({gate, 1});
  nvdx12::SemaphoreState submittedA;
  const HRESULT          hrA = direct.submit(infoA, submittedA);
  check(hrA == S_OK && submittedA.getTimelineValue() == nextStateA.getTimelineValue()
            && submittedA.getSemaphore() == direct.getFence(),
        "QueueTimeline::submit(SubmitInfo): the own-fence state in signalSemaphoreStates equals the returned submitState");

  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  const bool aHeld = !submittedA.testSignaled() && !submittedB.testSignaled();
  gate->Signal(1);
  // A rejected submit enqueued nothing; signal its value so B's wait ends.
  if(hrA != S_OK)
    direct.signal();
  const HRESULT waitB = submittedB.wait(UINT64_MAX);
  check(bHeld && aHeld, "QueueTimeline::submit(SubmitInfo): wait states and wait fences hold the queue until signaled");
  check(waitB == S_OK && nextStateA.testSignaled() && submittedA.testSignaled() && ownDynamic.testSignaled(),
        "QueueTimeline::submit(SubmitInfo): submissions complete once the waits are satisfied");
  check(signalA->GetCompletedValue() == 5 && signalB->GetCompletedValue() == 3,
        "QueueTimeline::submit(SubmitInfo): other fences (signalSemaphores, signalSemaphoreStates) are signaled");
  check(synctest::matchesPattern(readback.mapping, kBytes, 0x5157),
        "QueueTimeline::submit(SubmitInfo): the COPY list ran after the DIRECT list it waited on (data)");

  // CmdPreSubmitInfo through SubmitInfo::append, on the COMPUTE queue.
  {
    synctest::EmptyList list;
    list.init(device, D3D12_COMMAND_LIST_TYPE_COMPUTE);
    nvdx12::CmdPreSubmitInfo pre;
    pre.cmd              = list.get();
    pre.queueFamilyIndex = env.computeQueue.familyIndex;
    pre.semaphoreState   = computeQueue.createDynamicSemaphoreState();
    pre.waitSemaphores.push_back({nvdx12::SemaphoreState::makeFixed(signalA, 5)});
    pre.signalSemaphores.push_back({nvdx12::SemaphoreState::makeFixed(signalC, 7)});
    nvdx12::SubmitInfo info;
    info.append(pre);
    const bool appended =
        info.commandLists.size() == 1 && info.waitSemaphoreStates.size() == 1 && info.signalSemaphoreStates.size() == 2;
    nvdx12::SemaphoreState submitted;
    const HRESULT          hr = computeQueue.submit(info, submitted);
    check(appended && hr == S_OK && pre.semaphoreState.getTimelineValue() == submitted.getTimelineValue(),
          "SubmitInfo::append(CmdPreSubmitInfo): list, waits, signals and the submission state");
    submitted.wait(UINT64_MAX);
    check(signalC->GetCompletedValue() == 7, "SubmitInfo::append(CmdPreSubmitInfo): extra signal states are signaled");
    info.clear();
    check(info.commandLists.empty() && info.waitSemaphores.empty() && info.signalSemaphores.empty()
              && info.waitSemaphoreStates.empty() && info.signalSemaphoreStates.empty(),
          "SubmitInfo::clear");
  }

  // Empty (default) states request no signal; the lists still execute.
  {
    synctest::EmptyList listA, listB;
    listA.init(device, D3D12_COMMAND_LIST_TYPE_COMPUTE);
    listB.init(device, D3D12_COMMAND_LIST_TYPE_COMPUTE);
    nvdx12::CmdPreSubmitInfo pre;
    pre.cmd = listA.get();
    nvdx12::SubmitInfo info;
    info.append(pre);
    info.append(listB.get(), nvdx12::SemaphoreState{});
    const bool             appended = info.commandLists.size() == 2 && info.signalSemaphoreStates.empty();
    nvdx12::SemaphoreState submitted;
    const HRESULT          hr = computeQueue.submit(info, submitted);
    check(appended && hr == S_OK && submitted.wait(UINT64_MAX) == S_OK,
          "SubmitInfo::append: an empty semaphore state adds no signal, the lists execute");
  }

  // A fence or a timeline value missing: nothing is enqueued and submitState stays empty.
  {
    synctest::EmptyList list;
    list.init(device, D3D12_COMMAND_LIST_TYPE_COMPUTE);
    const uint64_t before   = computeQueue.lastSignaledValue();
    const auto     rejected = [&](nvdx12::SubmitInfo& info) {
      nvdx12::SemaphoreState submitted = nvdx12::SemaphoreState::makeFixed(signalC, 99);
      env.expectLoggedErrors(1);
      const HRESULT hr = computeQueue.submit(info, submitted);
      return hr == E_INVALIDARG && env.expectLoggedErrors(0) == 0 && !submitted.isValid()
             && computeQueue.lastSignaledValue() == before;
    };
    nvdx12::SubmitInfo pendingWait;
    pendingWait.append(list.get());
    pendingWait.waitSemaphoreStates.push_back({copyQueue.createDynamicSemaphoreState()});
    check(rejected(pendingWait),
          "QueueTimeline::submit(SubmitInfo): a pending dynamic wait state fails with E_INVALIDARG, nothing submitted");
    nvdx12::SubmitInfo pendingSignal;
    pendingSignal.append(list.get());
    pendingSignal.signalSemaphoreStates.push_back({nvdx12::SemaphoreState::makeDynamic(signalC)});
    check(rejected(pendingSignal),
          "QueueTimeline::submit(SubmitInfo): a signal state of another fence without value fails with E_INVALIDARG");
    nvdx12::SubmitInfo noFence;
    noFence.append(list.get());
    noFence.waitSemaphores.push_back({nullptr, 1});
    check(rejected(noFence), "QueueTimeline::submit(SubmitInfo): a wait without fence fails with E_INVALIDARG");
  }

  direct.waitIdle();
  copyQueue.waitIdle();
  computeQueue.waitIdle();
  copyQueue.deinit();
  computeQueue.deinit();
  synctest::destroy(env, upload);
  synctest::destroy(env, middle);
  synctest::destroy(env, readback);
}

// Concurrent signal() / submit() from several threads: unique values, +1 each,
// listener sees a gapless increasing sequence.
void testQueueConcurrency(const TestEnv& env, uint32_t threads, uint32_t perThread)
{
  auto                  check = env.check;
  nvdx12::QueueTimeline queue;
  if(!check(SUCCEEDED(queue.init(env.ctx.getDevice(), env.computeQueue, "conformance concurrent")), "QueueTimeline::init (concurrency)"))
    return;
  std::vector<uint64_t> listenerValues;
  std::vector<uint64_t> submitValues;
  const auto            hs = queue.addSignalListener([&](uint64_t value) { listenerValues.push_back(value); });
  const auto            hb =
      queue.addSubmitListener([&](std::span<ID3D12CommandList* const>, uint64_t value) { submitValues.push_back(value); });

  std::vector<std::vector<uint64_t>> perThreadValues(threads);
  std::atomic<uint32_t>              submits{0};
  std::atomic<bool>                  monotonic{true};
  std::vector<std::thread>           workers;
  for(uint32_t t = 0; t < threads; t++)
  {
    workers.emplace_back([&, t] {
      uint64_t last = 0;
      for(uint32_t i = 0; i < perThread; i++)
      {
        uint64_t value = 0;
        switch((i + t) % 4)
        {
          case 0:
            value = queue.signal();
            break;
          case 1:
            value = queue.submit(noLists());
            submits++;
            break;
          case 2: {
            nvdx12::SemaphoreState state = queue.createDynamicSemaphoreState();
            value                        = queue.submit(noLists(), state);
            submits++;
            if(state.getTimelineValue() != value)
              monotonic = false;
            break;
          }
          default: {
            nvdx12::SubmitInfo     info;
            nvdx12::SemaphoreState state;
            queue.submit(info, state);
            value = state.getTimelineValue();
            submits++;
            break;
          }
        }
        if(value <= last)
          monotonic = false;
        last = value;
        perThreadValues[t].push_back(value);
        if((i & 15) == 0)
          queue.waitForValue(value);
      }
    });
  }
  for(std::thread& worker : workers)
    worker.join();
  queue.waitIdle();

  std::vector<uint64_t> all;
  for(const auto& values : perThreadValues)
    all.insert(all.end(), values.begin(), values.end());
  std::sort(all.begin(), all.end());
  bool unique = all.size() == size_t(threads) * perThread;
  for(size_t i = 0; unique && i < all.size(); i++)
    unique = all[i] == i + 1;
  bool gapless = !listenerValues.empty();
  for(size_t i = 0; gapless && i < listenerValues.size(); i++)
    gapless = listenerValues[i] == i + 1;
  bool submitsOrdered = submitValues.size() == submits.load();
  for(size_t i = 1; submitsOrdered && i < submitValues.size(); i++)
    submitsOrdered = submitValues[i] > submitValues[i - 1];
  check(monotonic && unique, "QueueTimeline: concurrent signal/submit return unique values 1..N, increasing per thread ("
                                 + std::to_string(threads) + " threads x " + std::to_string(perThread) + ")");
  check(gapless && listenerValues.size() == all.size() + 1 && submitsOrdered,
        "QueueTimeline: under concurrency the signal listener sees every value once, in order");
  queue.removeSignalListener(hs);
  queue.removeSubmitListener(hb);
  queue.deinit();
}

//--------------------------------------------------------------------------------------------------
// Commands

struct ImageSpec
{
  D3D12_RESOURCE_DIMENSION dimension{D3D12_RESOURCE_DIMENSION_TEXTURE2D};
  DXGI_FORMAT              format{DXGI_FORMAT_R8G8B8A8_UNORM};
  uint32_t                 width{1}, height{1}, depthOrLayers{1}, mips{1};
};

bool createImage(const TestEnv& env, nvdx12::Image& image, const ImageSpec& spec)
{
  D3D12_RESOURCE_DESC1 desc{};
  desc.Dimension        = spec.dimension;
  desc.Width            = spec.width;
  desc.Height           = spec.height;
  desc.DepthOrArraySize = uint16_t(spec.depthOrLayers);
  desc.MipLevels        = uint16_t(spec.mips);
  desc.Format           = spec.format;
  desc.SampleDesc.Count = 1;
  desc.Layout           = D3D12_TEXTURE_LAYOUT_UNKNOWN;
  return SUCCEEDED(env.alloc.createImage(image, desc, D3D12_BARRIER_LAYOUT_UNDEFINED));
}

struct SubLayout
{
  uint32_t                     mip{}, layer{};
  nvdx12::SubresourceFootprint fp;
};

// Every subresource of `image` placed one after the other at 512-byte aligned offsets.
std::vector<SubLayout> layoutSubresources(const nvdx12::Image& image, uint64_t& totalBytes)
{
  std::vector<SubLayout> subs;
  uint64_t               offset = 0;
  for(uint32_t layer = 0; layer < image.arrayLayers; layer++)
  {
    for(uint32_t mip = 0; mip < image.mipLevels; mip++)
    {
      SubLayout sub{mip, layer, nvdx12::imageSubresourceFootprint(image, mip, layer, offset)};
      offset = synctest::alignUp(offset + sub.fp.totalBytes, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
      subs.push_back(sub);
    }
  }
  totalBytes = std::max<uint64_t>(offset, 512);
  return subs;
}

// Pattern of a texel byte, by coordinates: comparable between images of different sizes.
uint8_t texelByte(uint64_t salt, uint32_t mip, uint32_t layer, uint32_t z, uint32_t row, uint32_t byteX)
{
  return synctest::patternByte(salt ^ (uint64_t(mip) << 48) ^ (uint64_t(layer) << 56),
                               (uint64_t(z) << 40) | (uint64_t(row) << 20) | byteX);
}

void writeSubresources(uint8_t* mapping, const std::vector<SubLayout>& subs, uint64_t salt)
{
  for(const SubLayout& sub : subs)
  {
    const D3D12_SUBRESOURCE_FOOTPRINT& f = sub.fp.footprint.Footprint;
    for(uint32_t z = 0; z < f.Depth; z++)
      for(uint32_t row = 0; row < sub.fp.rowCount; row++)
      {
        uint8_t* dst = mapping + sub.fp.footprint.Offset + (uint64_t(z) * sub.fp.rowCount + row) * f.RowPitch;
        for(uint32_t x = 0; x < sub.fp.rowSizeInBytes; x++)
          dst[x] = texelByte(salt, sub.mip, sub.layer, z, row, x);
      }
  }
}

using ExpectedByte = std::function<uint8_t(const SubLayout&, uint32_t z, uint32_t row, uint32_t byteX)>;

// Compares every texel byte of the read back subresources; counts the mismatches.
uint64_t compareSubresources(const uint8_t* mapping, const std::vector<SubLayout>& subs, const ExpectedByte& expected, uint64_t* hash = nullptr)
{
  uint64_t mismatches = 0;
  for(const SubLayout& sub : subs)
  {
    const D3D12_SUBRESOURCE_FOOTPRINT& f = sub.fp.footprint.Footprint;
    for(uint32_t z = 0; z < f.Depth; z++)
      for(uint32_t row = 0; row < sub.fp.rowCount; row++)
      {
        const uint8_t* src = mapping + sub.fp.footprint.Offset + (uint64_t(z) * sub.fp.rowCount + row) * f.RowPitch;
        for(uint32_t x = 0; x < sub.fp.rowSizeInBytes; x++)
          mismatches += src[x] != expected(sub, z, row, x);
        if(hash)
          *hash = hashBytes(src, sub.fp.rowSizeInBytes, *hash);
      }
  }
  return mismatches;
}

// An image with an upload buffer and a readback buffer of all its subresources.
struct ImageUnderTest
{
  nvdx12::Image          image;
  nvdx12::Buffer         upload, readback;
  std::vector<SubLayout> subs;
  uint64_t               salt{};

  bool init(const TestEnv& env, const ImageSpec& spec, uint64_t salt_)
  {
    salt = salt_;
    if(!createImage(env, image, spec))
      return false;
    uint64_t total = 0;
    subs           = layoutSubresources(image, total);
    if(!synctest::makeBuffer(env, upload, total, nvdx12::MemoryUsage::eHostUpload)
       || !synctest::makeBuffer(env, readback, total, nvdx12::MemoryUsage::eHostReadback))
      return false;
    writeSubresources(upload.mapping, subs, salt);
    memset(readback.mapping, 0, total);
    return true;
  }
  void cmdUpload(ID3D12GraphicsCommandList7* cmd)
  {
    for(const SubLayout& sub : subs)
      nvdx12::cmdCopyBufferToImage(cmd, upload, sub.fp.footprint.Offset, image, sub.mip, sub.layer);
  }
  void cmdReadback(ID3D12GraphicsCommandList7* cmd)
  {
    for(const SubLayout& sub : subs)
      nvdx12::cmdCopyImageToBuffer(cmd, image, readback, sub.fp.footprint.Offset, sub.mip, sub.layer);
  }
  ExpectedByte own() const
  {
    const uint64_t s = salt;
    return [s](const SubLayout& sub, uint32_t z, uint32_t row, uint32_t x) {
      return texelByte(s, sub.mip, sub.layer, z, row, x);
    };
  }
  void deinit(const TestEnv& env)
  {
    if(image)
      env.alloc.destroyImage(image);
    image = {};
    synctest::destroy(env, upload);
    synctest::destroy(env, readback);
  }
};

uint32_t levelExtent(uint32_t size, uint32_t mip)
{
  return std::max(1u, size >> mip);
}

// cmdCopyImage(src, dst) model: the per-mip / per-layer overlap comes from
// `src`, the rest of `dst` keeps its own contents.
ExpectedByte copyImageModel(const ImageUnderTest& src, const ImageUnderTest& dst)
{
  const nvdx12::Image&   s   = src.image;
  const nvdx12::Image&   d   = dst.image;
  const uint32_t         bpp = nvdx12::formatBytesPerPixel(d.format);
  const uint64_t         ss = src.salt, ds = dst.salt;
  const uint32_t         mips   = std::min(s.mipLevels, d.mipLevels);
  const uint32_t         layers = std::min(s.arrayLayers, d.arrayLayers);
  const nvdx12::Extent3D se = s.extent, de = d.extent;
  return [=](const SubLayout& sub, uint32_t z, uint32_t row, uint32_t x) -> uint8_t {
    if(sub.mip < mips && sub.layer < layers)
    {
      const uint32_t w  = std::min(levelExtent(se.width, sub.mip), levelExtent(de.width, sub.mip));
      const uint32_t h  = std::min(levelExtent(se.height, sub.mip), levelExtent(de.height, sub.mip));
      const uint32_t dz = std::min(levelExtent(se.depth, sub.mip), levelExtent(de.depth, sub.mip));
      if(x / bpp < w && row < h && z < dz)
        return texelByte(ss, sub.mip, sub.layer, z, row, x);
    }
    return texelByte(ds, sub.mip, sub.layer, z, row, x);
  };
}

void testCommands(const TestEnv& env)
{
  auto          check  = env.check;
  ID3D12Device* device = env.ctx.getDevice();

  // ---- Single-time commands on every queue type --------------------------------------
  {
    constexpr uint64_t kBytes = 64 * 1024;
    nvdx12::Buffer     upload, middle, readback;
    synctest::makeBuffer(env, upload, kBytes, nvdx12::MemoryUsage::eHostUpload);
    synctest::makeBuffer(env, middle, kBytes, nvdx12::MemoryUsage::eDevice);
    synctest::makeBuffer(env, readback, kBytes, nvdx12::MemoryUsage::eHostReadback);

    const std::pair<D3D12_COMMAND_LIST_TYPE, ID3D12CommandQueue*> queues[] = {
        {D3D12_COMMAND_LIST_TYPE_DIRECT, env.directQueue.getQueue()},
        {D3D12_COMMAND_LIST_TYPE_COMPUTE, env.computeQueue.queue.Get()},
        {D3D12_COMMAND_LIST_TYPE_COPY, env.copyQueue.queue.Get()},
    };
    bool poolsOk = true, typesOk = true, dataOk = true, endOk = true;
    for(const auto& [type, queue] : queues)
    {
      ComPtr<ID3D12CommandAllocator> pool = nvdx12::createTransientCommandPool(device, type);
      poolsOk                             = poolsOk && pool;
      if(!pool)
        continue;
      // The allocator is reusable after endSingleTimeCommands; the data is there when it returns.
      for(uint32_t round = 0; round < 3; round++)
      {
        const uint64_t salt = (uint64_t(type) << 8) | round;
        synctest::fillPattern(upload.mapping, kBytes, salt);
        memset(readback.mapping, 0, kBytes);
        ComPtr<ID3D12GraphicsCommandList7> cmd = nvdx12::createSingleTimeCommands(device, pool.Get(), type);
        typesOk                                = typesOk && cmd && cmd->GetType() == type;
        if(!cmd)
          continue;
        nvdx12::cmdCopyBuffer(cmd.Get(), upload, 0, middle, 0, kBytes / 2);
        nvdx12::cmdCopyBuffer(cmd.Get(), upload, kBytes / 2, middle, kBytes / 2, kBytes / 2);
        nvdx12::cmdMemoryBarrier(cmd.Get(), D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_COPY,
                                 D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_COPY_SOURCE);
        nvdx12::cmdCopyBuffer(cmd.Get(), middle, readback);
        endOk  = endOk && nvdx12::endSingleTimeCommands(cmd.Get(), device, pool.Get(), queue) == S_OK;
        dataOk = dataOk && synctest::matchesPattern(readback.mapping, kBytes, salt);
      }
    }
    check(poolsOk, "createTransientCommandPool: DIRECT, COMPUTE, COPY");
    check(typesOk, "createSingleTimeCommands: recording list of the requested type");
    check(endOk && dataOk, "endSingleTimeCommands: S_OK, returns after completion, allocator reusable (3 rounds per queue type)");

    // Size-0 copies and updates are no-ops.
    nvdx12::UploadRing ring;
    const bool         ringOk = SUCCEEDED(ring.init(env.directQueue, nvdx12::UploadRing::MIN_SIZE));
    synctest::fillPattern(upload.mapping, kBytes, 77);
    runDirect(env, [&](ID3D12GraphicsCommandList7* cmd) { nvdx12::cmdCopyBuffer(cmd, upload, middle); });
    synctest::fillPattern(upload.mapping, kBytes, 78);
    uint64_t       usedBefore = 0, usedAfter = 0, usedUpdate = 0;
    const uint32_t header[4] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
    synctest::runOnTimeline(env, env.directQueue, [&](ID3D12GraphicsCommandList7* cmd) {
      usedBefore = ring.usedBytes();
      nvdx12::cmdCopyBuffer(cmd, upload, 0, middle, 0, 0);
      nvdx12::cmdCopyBuffer(cmd, upload, 16, middle, 16, 0);
      nvdx12::cmdUpdateBuffer(cmd, ring, middle, 0, 0, header);
      usedAfter = ring.usedBytes();
      nvdx12::cmdUpdateBuffer(cmd, ring, middle, 256, sizeof(header), header);
      usedUpdate = ring.usedBytes();
      nvdx12::cmdMemoryBarrier(cmd, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST,
                               D3D12_BARRIER_ACCESS_COPY_SOURCE);
      nvdx12::cmdCopyBuffer(cmd, middle, readback);
    });
    std::vector<uint8_t> expected(kBytes);
    synctest::fillPattern(expected.data(), kBytes, 77);
    memcpy(expected.data() + 256, header, sizeof(header));
    check(ringOk && usedAfter == usedBefore && memcmp(readback.mapping, expected.data(), kBytes) == 0,
          "cmdCopyBuffer / cmdUpdateBuffer with size 0 are no-ops");
    check(usedUpdate > usedAfter, "cmdUpdateBuffer: data lands through the upload ring");
    ring.deinit();

    synctest::destroy(env, upload);
    synctest::destroy(env, middle);
    synctest::destroy(env, readback);
  }

  // ---- Buffer -> image -> buffer round trips over mips and layers ---------------------
  {
    const ImageSpec specs[] = {
        {D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 37, 23, 3, 6},
        {D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_BC1_UNORM, 16, 16, 2, 5},
        {D3D12_RESOURCE_DIMENSION_TEXTURE3D, DXGI_FORMAT_R32_FLOAT, 9, 7, 5, 3},
        {D3D12_RESOURCE_DIMENSION_TEXTURE1D, DXGI_FORMAT_R16G16_UINT, 300, 1, 4, 4},
    };
    const char* names[] = {"RGBA8 2D array, 6 mips x 3 layers", "BC1 2D array, 5 mips (2x2, 1x1) x 2 layers",
                           "R32F 3D, 3 mips", "RG16 1D array, 4 mips x 4 layers"};
    for(size_t i = 0; i < std::size(specs); i++)
    {
      ImageUnderTest img;
      bool           ok = img.init(env, specs[i], 1000 + i);
      ok                = ok && runDirect(env, [&](ID3D12GraphicsCommandList7* cmd) {
             img.cmdUpload(cmd);
             img.cmdReadback(cmd);
                          });
      uint64_t hash     = 0;
      ok                = ok && img.image.layout == D3D12_BARRIER_LAYOUT_COPY_SOURCE
                          && compareSubresources(img.readback.mapping, img.subs, img.own(), &hash) == 0
                          && img.subs.size() == size_t(specs[i].mips) * img.image.arrayLayers;
      check(ok, std::string("cmdCopyBufferToImage / cmdCopyImageToBuffer round trip: ") + names[i]);
      env.result(std::string("queue_semaphore.roundtrip") + std::to_string(i), hash);
      img.deinit(env);
    }
  }

  // ---- cmdCopyImage: identical descriptions, larger -> smaller -------------------------
  {
    struct Case
    {
      ImageSpec   src, dst;
      const char* name;
    };
    const Case cases[] = {
        {{D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 64, 48, 3, 4},
         {D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 64, 48, 3, 4},
         "identical descriptions (CopyResource)"},
        {{D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 64, 48, 3, 4},
         {D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 40, 20, 2, 3},
         "larger -> smaller copies the per-mip / layer overlap"},
        {{D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 20, 50, 1, 2},
         {D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 33, 17, 4, 5},
         "smaller -> larger (mixed extents) copies the overlap only"},
        {{D3D12_RESOURCE_DIMENSION_TEXTURE3D, DXGI_FORMAT_R32_FLOAT, 16, 16, 8, 2},
         {D3D12_RESOURCE_DIMENSION_TEXTURE3D, DXGI_FORMAT_R32_FLOAT, 8, 16, 4, 3},
         "3D larger -> smaller"},
    };
    for(size_t i = 0; i < std::size(cases); i++)
    {
      ImageUnderTest src, dst;
      bool           ok   = src.init(env, cases[i].src, 2000 + i) && dst.init(env, cases[i].dst, 3000 + i);
      ok                  = ok && runDirect(env, [&](ID3D12GraphicsCommandList7* cmd) {
             src.cmdUpload(cmd);
             dst.cmdUpload(cmd);
             nvdx12::cmdCopyImage(cmd, src.image, dst.image);
             dst.cmdReadback(cmd);
                            });
      uint64_t       hash = 0;
      const uint64_t mismatches =
          ok ? compareSubresources(dst.readback.mapping, dst.subs, copyImageModel(src, dst), &hash) : ~0ull;
      check(ok && mismatches == 0 && src.image.layout == D3D12_BARRIER_LAYOUT_COPY_SOURCE,
            std::string("cmdCopyImage: ") + cases[i].name);
      env.result(std::string("queue_semaphore.copyimage") + std::to_string(i), hash);
      src.deinit(env);
      dst.deinit(env);
    }
  }

  // ---- cmdCopyImageRegion: sub-rectangle between mips ----------------------------------
  {
    ImageUnderTest src, dst;
    bool ok = src.init(env, {D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 32, 32, 1, 3}, 4000)
              && dst.init(env, {D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 24, 24, 1, 2}, 4001);
    const D3D12_BOX box{2, 3, 0, 10, 9, 1};  // src mip 1 (16x16)
    ok               = ok && runDirect(env, [&](ID3D12GraphicsCommandList7* cmd) {
           src.cmdUpload(cmd);
           dst.cmdUpload(cmd);
           nvdx12::cmdCopyImageRegion(cmd, src.image, 1, dst.image, 0, &box, 5, 4, 0);
           nvdx12::cmdCopyImageRegion(cmd, src.image, 2, dst.image, 1, nullptr, 2, 1, 0);  // whole 8x8 into 12x12
           dst.cmdReadback(cmd);
                       });
    const uint64_t s = src.salt, d = dst.salt;
    auto           model = [&](const SubLayout& sub, uint32_t z, uint32_t row, uint32_t xb) -> uint8_t {
      const uint32_t x = xb / 4, b = xb % 4;
      if(sub.mip == 0 && x >= 5 && x < 13 && row >= 4 && row < 10)
        return texelByte(s, 1, 0, z, row - 4 + 3, (x - 5 + 2) * 4 + b);
      if(sub.mip == 1 && x >= 2 && x < 10 && row >= 1 && row < 9)
        return texelByte(s, 2, 0, z, row - 1, (x - 2) * 4 + b);
      return texelByte(d, sub.mip, sub.layer, z, row, xb);
    };
    check(ok && compareSubresources(dst.readback.mapping, dst.subs, model) == 0,
          "cmdCopyImageRegion: box and destination offset, whole level with a null box");
    src.deinit(env);
    dst.deinit(env);
  }
}

//--------------------------------------------------------------------------------------------------
// Stress

struct ChainList
{
  ComPtr<ID3D12CommandAllocator>     allocator;
  ComPtr<ID3D12GraphicsCommandList7> list;
  nvdx12::SemaphoreState             state;  // of the last submission that used it
};

// `threads` chains of `steps` copies hopping between the three queues.
void stressQueueChains(const TestEnv& env, uint32_t threads, uint32_t steps, uint32_t resultSteps)
{
  auto          check  = env.check;
  ID3D12Device* device = env.ctx.getDevice();

  nvdx12::QueueTimeline computeQueue, copyQueue;
  computeQueue.init(device, env.computeQueue, "stress compute");
  copyQueue.init(device, env.copyQueue, "stress copy");
  nvdx12::QueueTimeline* timelines[3] = {&env.directQueue, &computeQueue, &copyQueue};

  std::vector<uint64_t>                 listenerLog[3];
  nvdx12::QueueTimeline::ListenerHandle handles[3];
  std::vector<uint64_t>                 startValue(3);
  for(int q = 0; q < 3; q++)
  {
    startValue[q] = timelines[q]->lastSignaledValue();
    handles[q]    = timelines[q]->addSignalListener([&log = listenerLog[q]](uint64_t value) { log.push_back(value); });
  }

  constexpr uint64_t kBlock = 16;
  const uint64_t     bytes  = uint64_t(threads) * steps * kBlock;
  nvdx12::Buffer     upload, init, chain, checkBuf, readback;
  synctest::makeBuffer(env, upload, bytes, nvdx12::MemoryUsage::eHostUpload);
  synctest::makeBuffer(env, init, bytes, nvdx12::MemoryUsage::eHostUpload);
  synctest::makeBuffer(env, chain, bytes, nvdx12::MemoryUsage::eDevice);
  synctest::makeBuffer(env, checkBuf, bytes, nvdx12::MemoryUsage::eDevice);
  synctest::makeBuffer(env, readback, 2 * bytes, nvdx12::MemoryUsage::eHostReadback);
  // Per-thread data and choices, independent of `steps`: the first steps match on every device.
  std::mt19937_64       rng = env.rng("queue_semaphore.chains");
  std::vector<uint64_t> threadSeeds(threads);
  for(uint64_t& seed : threadSeeds)
    seed = rng();
  for(uint32_t t = 0; t < threads; t++)
  {
    std::mt19937_64 data(threadSeeds[t] ^ 0xDA7A);
    for(uint64_t i = 0; i < uint64_t(steps) * kBlock; i += 8)
    {
      const uint64_t word = data();
      memcpy(upload.mapping + uint64_t(t) * steps * kBlock + i, &word, 8);
    }
  }
  memset(init.mapping, 0xCD, bytes);
  runDirect(env, [&](ID3D12GraphicsCommandList7* cmd) {
    nvdx12::cmdCopyBuffer(cmd, init, chain);
    nvdx12::cmdCopyBuffer(cmd, init, checkBuf);
  });
  std::atomic<bool>        ordered{true}, submitsOk{true};
  const auto               start = Clock::now();
  std::vector<std::thread> workers;
  for(uint32_t t = 0; t < threads; t++)
  {
    workers.emplace_back([&, t] {
      std::mt19937_64        local(threadSeeds[t]);
      constexpr uint32_t     kRing = 6;
      std::vector<ChainList> rings[3];
      for(int q = 0; q < 3; q++)
      {
        const auto type = D3D12_COMMAND_LIST_TYPE(timelines[q]->getQueueInfo().familyIndex);
        rings[q].resize(kRing);
        for(ChainList& entry : rings[q])
        {
          device->CreateCommandAllocator(type, IID_PPV_ARGS(&entry.allocator));
          ComPtr<ID3D12Device4> device4;
          device->QueryInterface(IID_PPV_ARGS(&device4));
          device4->CreateCommandList1(0, type, D3D12_COMMAND_LIST_FLAG_NONE, IID_PPV_ARGS(&entry.list));
        }
      }
      uint32_t               ringIndex[3] = {};
      nvdx12::SemaphoreState previous;
      uint64_t               lastValue[3] = {};
      for(uint32_t k = 0; k < steps; k++)
      {
        const int  q     = int(local() % 3);
        ChainList& entry = rings[q][ringIndex[q]++ % kRing];
        if(entry.state.isValid())
          entry.state.wait(UINT64_MAX);  // fence-gated reuse of the allocator
        entry.allocator->Reset();
        entry.list->Reset(entry.allocator.Get(), nullptr);
        const uint64_t block = (uint64_t(t) * steps + k) * kBlock;
        nvdx12::cmdCopyBuffer(entry.list.Get(), upload, block, chain, block, kBlock);
        if(k > 0)
          nvdx12::cmdCopyBuffer(entry.list.Get(), chain, block - kBlock, checkBuf, block, kBlock);
        entry.list->Close();

        nvdx12::QueueTimeline& timeline = *timelines[q];
        nvdx12::SemaphoreState submitted;
        const uint32_t         mode = uint32_t(local() % 3);
        if(mode == 0 || !previous.isValid())
        {
          // SubmitInfo with the previous step as wait state (also on the same queue).
          nvdx12::SubmitInfo info;
          info.append(entry.list.Get());
          if(previous.isValid())
            info.waitSemaphoreStates.push_back({previous});
          submitsOk = submitsOk && timeline.submit(info, submitted) == S_OK;
        }
        else if(mode == 1)
        {
          // SubmitInfo with a dynamic own-fence state and a SemaphoreInfo wait.
          nvdx12::SubmitInfo info;
          info.append(entry.list.Get(), timeline.createDynamicSemaphoreState());
          info.waitSemaphores.push_back(nvdx12::makeSemaphoreSubmitInfo(previous));
          nvdx12::SemaphoreState out;
          submitsOk = submitsOk && timeline.submit(info, out) == S_OK;
          submitted = info.signalSemaphoreStates[0].semaphoreState;
          submitsOk = submitsOk && submitted.getTimelineValue() == out.getTimelineValue();
        }
        else
        {
          // The previous step on the CPU, then a span submit with a dynamic state.
          previous.wait(UINT64_MAX);
          submitted               = timeline.createDynamicSemaphoreState();
          ID3D12CommandList* list = entry.list.Get();
          timeline.submit(std::span<ID3D12CommandList* const>(&list, 1), submitted);
        }
        if(submitted.getTimelineValue() <= lastValue[q])
          ordered = false;
        lastValue[q] = submitted.getTimelineValue();
        entry.state  = submitted;
        previous     = submitted;
        if(local() % 64 == 0)
          timelines[local() % 3]->signal();  // extra signals in between
      }
      previous.wait(UINT64_MAX);
      for(auto& ring : rings)
        for(ChainList& entry : ring)
          if(entry.state.isValid())
            entry.state.wait(UINT64_MAX);
    });
  }
  for(std::thread& worker : workers)
    worker.join();
  for(nvdx12::QueueTimeline* timeline : timelines)
    timeline->waitIdle();
  const double seconds = synctest::secondsSince(start);

  runDirect(env, [&](ID3D12GraphicsCommandList7* cmd) {
    nvdx12::cmdCopyBuffer(cmd, chain, 0, readback, 0, bytes);
    nvdx12::cmdCopyBuffer(cmd, checkBuf, 0, readback, bytes, bytes);
  });
  uint64_t chainErrors = 0, orderErrors = 0;
  for(uint32_t t = 0; t < threads; t++)
    for(uint32_t k = 0; k < steps; k++)
    {
      const uint64_t block = (uint64_t(t) * steps + k) * kBlock;
      chainErrors += memcmp(readback.mapping + block, upload.mapping + block, kBlock) != 0;
      if(k > 0)
        orderErrors += memcmp(readback.mapping + bytes + block, upload.mapping + block - kBlock, kBlock) != 0;
    }
  bool listenersOk = true;
  for(int q = 0; q < 3; q++)
  {
    timelines[q]->removeSignalListener(handles[q]);
    for(size_t i = 0; listenersOk && i < listenerLog[q].size(); i++)
      listenersOk = listenerLog[q][i] == startValue[q] + 1 + i;
    listenersOk = listenersOk && !listenerLog[q].empty() && listenerLog[q].back() == timelines[q]->lastSignaledValue();
  }
  printf("  queue chains: %u threads x %u steps over DIRECT/COMPUTE/COPY in %.2f s\n", threads, steps, seconds);
  check(submitsOk && ordered, "stress QueueTimeline: concurrent SubmitInfo submissions S_OK, values increase per queue");
  check(chainErrors == 0, "stress QueueTimeline: every step's copy landed (" + std::to_string(chainErrors) + " bad blocks)");
  check(orderErrors == 0, "stress QueueTimeline: every step ran after the previous one on another queue ("
                              + std::to_string(orderErrors) + " out-of-order blocks)");
  check(listenersOk, "stress QueueTimeline: signal listeners saw gapless increasing values on each queue");

  uint64_t hash = 0;
  for(uint32_t t = 0; t < threads; t++)
  {
    const uint64_t first = uint64_t(t) * steps * kBlock;
    hash                 = hashBytes(readback.mapping + first, resultSteps * kBlock, hash);
    hash                 = hashBytes(readback.mapping + bytes + first, resultSteps * kBlock, hash);
  }
  env.result("queue_semaphore.stress.chains", hash);

  computeQueue.deinit();
  copyQueue.deinit();
  synctest::destroy(env, upload);
  synctest::destroy(env, init);
  synctest::destroy(env, chain);
  synctest::destroy(env, checkBuf);
  synctest::destroy(env, readback);
}

// Random image pairs copied with cmdCopyImage, checked against the model.
void stressImageCopies(const TestEnv& env, uint32_t count, uint32_t resultCount)
{
  auto            check = env.check;
  std::mt19937_64 rng   = env.rng("queue_semaphore.images");
  const DXGI_FORMAT formats[] = {DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R16G16_UINT, DXGI_FORMAT_R8_UNORM};
  uint64_t   hash     = 0;
  uint32_t   failures = 0;
  const auto start    = Clock::now();
  for(uint32_t i = 0; i < count; i++)
  {
    const DXGI_FORMAT format = formats[rng() % std::size(formats)];
    const bool        is3D   = rng() % 4 == 0;
    auto              spec   = [&]() {
      ImageSpec s;
      s.dimension     = is3D ? D3D12_RESOURCE_DIMENSION_TEXTURE3D : D3D12_RESOURCE_DIMENSION_TEXTURE2D;
      s.format        = format;
      s.width         = 1 + uint32_t(rng() % 70);
      s.height        = 1 + uint32_t(rng() % 70);
      s.depthOrLayers = 1 + uint32_t(rng() % (is3D ? 9 : 4));
      s.mips          = 1 + uint32_t(rng() % nvdx12::mipLevels(s.width, s.height, is3D ? s.depthOrLayers : 1));
      return s;
    };
    const ImageSpec srcSpec = spec();
    const ImageSpec dstSpec = (rng() % 5 == 0) ? srcSpec : spec();
    ImageUnderTest  src, dst;
    bool            ok = src.init(env, srcSpec, rng()) && dst.init(env, dstSpec, rng());
    ok                 = ok && runDirect(env, [&](ID3D12GraphicsCommandList7* cmd) {
           src.cmdUpload(cmd);
           dst.cmdUpload(cmd);
           nvdx12::cmdCopyImage(cmd, src.image, dst.image);
           dst.cmdReadback(cmd);
                         });
    uint64_t imageHash = 0;
    if(!ok || compareSubresources(dst.readback.mapping, dst.subs, copyImageModel(src, dst), &imageHash) != 0)
    {
      if(failures++ < 4)
        printf("  image copy %u failed: %ux%ux%u/%u mips -> %ux%ux%u/%u mips, format %d\n", i, srcSpec.width,
               srcSpec.height, srcSpec.depthOrLayers, srcSpec.mips, dstSpec.width, dstSpec.height,
               dstSpec.depthOrLayers, dstSpec.mips, int(format));
    }
    if(i < resultCount)
      hash = hashBytes(&imageHash, sizeof(imageHash), hash);
    src.deinit(env);
    dst.deinit(env);
  }
  printf("  image copies: %u random pairs in %.2f s\n", count, synctest::secondsSince(start));
  check(failures == 0, "stress cmdCopyImage: random sizes, mips, layers, formats match the model ("
                           + std::to_string(failures) + " failures / " + std::to_string(count) + ")");
  env.result("queue_semaphore.stress.images", hash);
}

}  // namespace

void runQueueSemaphoreSuite(const TestEnv& env)
{
  testSemaphoreState(env);
  testQueueTimelineBasics(env);
  testSubmitInfo(env);
  testQueueConcurrency(env, 8, 500);
  testCommands(env);

  if(env.stress)
  {
    // The first `resultSteps` / `resultCount` run identically on every device.
    const uint32_t chainSteps = (env.warp ? 2000u : 8000u) * env.iterations;
    stressQueueChains(env, 6, chainSteps, 300);
    testQueueConcurrency(env, 16, 4000 * env.iterations);
    const uint32_t images = (env.warp ? 400u : 2000u) * env.iterations;
    stressImageCopies(env, images, 60);
  }
}
