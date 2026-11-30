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

// nvdx12::UploadRing, cmdUpdateBuffer and UploadRing::cmdPushData.

#include "conformance.hpp"
#include "allocator_test_util.hpp"
#include "sync_test_util.hpp"

#include <atomic>
#include <chrono>
#include <memory>
#include <thread>

#include <nvdx12/commands.hpp>
#include <nvdx12/upload_ring.hpp>

namespace {

using alloctest::Checker;
using nvdx12::MemoryUsage;
using nvdx12::UploadRing;
using nvdx12::UploadSpan;

constexpr uint64_t kKiB = 1024;
constexpr uint64_t kMiB = 1024 * 1024;

uint64_t roundUp(uint64_t v, uint64_t a)
{
  return (v + a - 1) & ~(a - 1);
}

// A fence the CPU signals: a queue Wait on it holds every later signal of the
// direct timeline back until release().
struct Gate
{
  nvdx12::ComPtr<ID3D12Fence> fence;
  bool                        init(const TestEnv& env)
  {
    return SUCCEEDED(env.ctx.getDevice()->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
  }
  void hold(const TestEnv& env) { env.directQueue.getQueue()->Wait(fence.Get(), 1); }
  void release() { fence->Signal(1); }
};

void conformance(const TestEnv& env, const Checker& check, const alloctest::PatternKernel* kernel)
{
  nvdx12::QueueTimeline& queue = env.directQueue;

  // ---- init ----------------------------------------------------------------------
  {
    nvdx12::QueueTimeline none;
    UploadRing            ring;
    check(ring.init(none, kMiB) == E_INVALIDARG, "init on a timeline without a queue -> E_INVALIDARG");
    ring.deinit();
    check(ring.init(queue, 0) == S_OK && ring.size() == UploadRing::MIN_SIZE && ring.usedBytes() == 0, "init raises the size to MIN_SIZE");
    ring.deinit();
    check(ring.init(queue, UploadRing::MIN_SIZE + 1) == S_OK && ring.size() == UploadRing::MIN_SIZE + 64 * kKiB,
          "init rounds the size up to a multiple of 64 KiB");
    ring.deinit();
    // A resource the device cannot create: the failure leaves the ring uninitialized.
    env.expectLoggedErrors(1);
    const HRESULT tooLarge = ring.init(queue, 1ull << 50);
    check(FAILED(tooLarge) && env.expectLoggedErrors(0) == 0 && ring.size() == 0,
          "a failed init logs the error once and leaves the ring uninitialized");
    check(ring.init(queue, kMiB) == S_OK && ring.size() == kMiB, "init after a failed init succeeds");
    ring.deinit();
  }

  // ---- allocation: alignment, spans, accounting --------------------------------------
  {
    UploadRing ring;
    ring.init(queue, kMiB);
    const UploadSpan zero = ring.allocate(0);
    check(!zero && zero.size == 0 && ring.usedBytes() == 0, "allocate(0) -> empty span, nothing used");

    std::vector<UploadSpan>  spans;
    alloctest::IntervalModel model;
    bool                     ok = true, disjoint = true;
    uint64_t                 sum = 0, slack = 0;
    for(uint64_t al = 1; al <= 64 * kKiB; al *= 2)
    {
      for(uint64_t size : {1ull, 5ull, 64ull, 300ull})
      {
        const UploadSpan s   = ring.allocate(size, al);
        const uint64_t   eff = std::max<uint64_t>(al, 4);
        ok = ok && s && s.resource && s.offset % eff == 0 && s.gpu % eff == 0 && s.size == roundUp(size, eff)
             && s.offset + s.size <= ring.size() && s.gpu == s.resource->GetGPUVirtualAddress() + s.offset;
        if(!spans.empty())
          ok = ok && s.cpu - s.offset == spans[0].cpu - spans[0].offset && s.resource == spans[0].resource;
        disjoint = disjoint && model.insert(0, s.offset, s.offset + s.size);
        sum += s.size;
        slack += eff;
        spans.push_back(s);
      }
    }
    check(ok, "spans: offsets and GPU addresses aligned to max(alignment, 4), sizes rounded, inside the ring");
    check(disjoint, "spans do not overlap");
    check(ring.usedBytes() >= sum && ring.usedBytes() <= sum + slack, "usedBytes counts the spans and their padding");

    // CPU writes land in the persistently mapped memory
    for(size_t i = 0; i < spans.size(); i++)
      alloctest::fillPattern(spans[i].cpu, spans[i].size, alloctest::seedOf(i, 5));
    bool intact = true;
    for(size_t i = 0; i < spans.size(); i++)
      intact = intact && alloctest::checkPattern(spans[i].cpu, spans[i].size, alloctest::seedOf(i, 5));
    check(intact, "span memory is writable and keeps its contents");

    // retirement: nothing is freed before the signal completed
    Gate gate;
    gate.init(env);
    gate.hold(env);
    const uint64_t used = ring.usedBytes();
    const uint64_t v    = queue.signal();
    ring.retire();
    check(ring.usedBytes() == used && !queue.isComplete(v), "retire keeps spans whose signal has not completed");
    gate.release();
    queue.waitForValue(v);
    ring.retire();
    check(ring.usedBytes() == 0, "retire frees spans once their signal completed");

    // a signal retires the completed earlier ones (the gate keeps the new one pending)
    ring.allocate(1000);
    queue.waitForValue(queue.signal());
    const UploadSpan y = ring.allocate(2000, 16);
    Gate             gate2;
    gate2.init(env);
    gate2.hold(env);
    queue.signal();
    check(ring.usedBytes() == y.size, "the next signal retires the spans of completed signals, keeps its own");
    gate2.release();
    queue.waitIdle();
    ring.retire();
    ring.deinit();
  }

  // ---- deferral: a list recorded while other lists are submitted on the queue --------------
  {
    ID3D12Device*       device = env.ctx.getDevice();
    synctest::EmptyList frame, temporary, other;
    const bool lists = frame.init(device, D3D12_COMMAND_LIST_TYPE_DIRECT) && temporary.init(device, D3D12_COMMAND_LIST_TYPE_DIRECT)
                       && other.init(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    UploadRing ring;
    ring.init(queue, kMiB);
    ring.allocate(1000);
    ring.beginDeferral(frame.get());
    const UploadSpan deferred = ring.allocate(2000, 16);
    queue.waitForValue(queue.submit(temporary.get()));  // a temporary list, submitted and waited for
    ring.retire();
    check(lists && deferred && ring.usedBytes() == deferred.size,
          "a submission while deferring retires what came before beginDeferral and keeps the deferred spans");

    // Another thread submits between the end of the frame's recording and its submission.
    std::thread([&] { queue.waitForValue(queue.submit(other.get())); }).join();
    ring.retire();
    check(ring.usedBytes() == deferred.size, "a submission from another thread before the deferred list keeps the deferred spans");

    // The deferred list's own submission marks the spans with its fence value.
    Gate gate;
    gate.init(env);
    gate.hold(env);
    const uint64_t frameValue = queue.submit(frame.get());
    ring.retire();
    const bool heldUntilFrame = ring.usedBytes() == deferred.size && !queue.isComplete(frameValue);
    gate.release();
    queue.waitForValue(frameValue);
    ring.retire();
    check(heldUntilFrame && ring.usedBytes() == 0, "the deferred list's submission retires the deferred spans once it completed");

    // A canceled deferral: the next signal marks its spans.
    ring.beginDeferral(frame.get());
    ring.allocate(500);
    ring.cancelDeferral();
    queue.waitForValue(queue.signal());
    ring.retire();
    check(ring.usedBytes() == 0, "after cancelDeferral the next signal retires the spans");
    ring.deinit();
  }

  // ---- wrap-around and reuse ---------------------------------------------------------------
  {
    UploadRing ring;
    ring.init(queue, kMiB);
    const uint64_t S = ring.size();
    UploadSpan     a = ring.allocate(300 * kKiB), b = ring.allocate(300 * kKiB), c = ring.allocate(300 * kKiB);
    check(a.offset == 0 && b.offset == 300 * kKiB && c.offset == 600 * kKiB, "consecutive spans follow each other");
    queue.waitForValue(queue.signal());
    const UploadSpan d = ring.allocate(300 * kKiB);
    check(d && d.offset == 0 && ring.usedBytes() == 300 * kKiB,
          "a span that does not fit before the end wraps to offset 0 (the skipped tail of an empty ring is free)");
    const UploadSpan e = ring.allocate(100 * kKiB);
    check(e && e.offset == 300 * kKiB, "reuse after the fence completed continues after the wrapped span");
    queue.waitForValue(queue.signal());
    ring.retire();
    check(ring.usedBytes() == 0, "everything retired after the last signal completed");

    ring.deinit();

    // a full ring waits for the oldest signaled spans (fresh ring: positions from 0)
    ring.init(queue, kMiB);
    Gate gate;
    gate.init(env);
    ring.allocate(700 * kKiB);
    gate.hold(env);
    const uint64_t    v = queue.signal();  // completes only after the gate opens
    std::atomic<bool> done{false};
    UploadSpan        waited{};
    std::thread       t([&] {
      waited = ring.allocate(500 * kKiB);
      done   = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const bool blocked = !done.load();
    gate.release();
    t.join();
    check(blocked && done && waited && queue.isComplete(v), "a full ring waits until the oldest signaled spans complete");
    check(waited.offset == 0 && ring.usedBytes() == 500 * kKiB, "the waited span reuses the retired memory at offset 0");
    queue.waitForValue(queue.signal());
    ring.deinit();

    // An empty ring serves any request up to its size, wherever its head is.
    ring.init(queue, kMiB);
    ring.allocate(600 * kKiB);
    queue.waitForValue(queue.signal());
    ring.retire();
    const UploadSpan large = ring.allocate(S - 64 * kKiB);
    check(ring.usedBytes() == S - 64 * kKiB && large && large.offset == 0,
          "an empty ring serves a request larger than the room on either side of its head");
    queue.waitForValue(queue.signal());
    ring.deinit();
  }

  // ---- overflow: allocations since the last signal fill the ring ------------------------------
  // Both cases are sizing errors the ring logs, once each.
  {
    UploadRing ring;
    ring.init(queue, kMiB);
    ring.allocate(900 * kKiB);
    env.expectLoggedErrors(2);
    const UploadSpan s = ring.allocate(300 * kKiB);
    check(!s && s.size == 0, "a span that does not fit beside unsignaled spans -> empty span");
    const UploadSpan big = ring.allocate(ring.size() + 1);
    check(!big, "a request larger than the ring -> empty span");
    check(env.expectLoggedErrors(0) == 0, "both overflows logged an error");
    queue.waitForValue(queue.signal());
    ring.deinit();
  }

  // ---- concurrent allocate --------------------------------------------------------------
  {
    UploadRing ring;
    ring.init(queue, 8 * kMiB);
    constexpr int                        kThreads = 8, kPerThread = 1000;
    std::vector<std::vector<UploadSpan>> spans(kThreads);
    std::vector<std::thread>             threads;
    for(int t = 0; t < kThreads; t++)
      threads.emplace_back([&, t] {
        std::mt19937_64 rng(env.seed + t);
        for(int i = 0; i < kPerThread; i++)
        {
          const UploadSpan s = ring.allocate(1 + rng() % 512, 1ull << (rng() % 9));
          if(s)
            alloctest::fillPattern(s.cpu, s.size, alloctest::seedOf(t * kPerThread + i, 6));
          spans[t].push_back(s);
        }
      });
    for(auto& th : threads)
      th.join();
    alloctest::IntervalModel model;
    bool                     ok = true;
    for(int t = 0; t < kThreads; t++)
      for(int i = 0; i < kPerThread; i++)
      {
        const UploadSpan& s = spans[t][i];
        ok                  = ok && s && model.insert(0, s.offset, s.offset + s.size)
                              && alloctest::checkPattern(s.cpu, s.size, alloctest::seedOf(t * kPerThread + i, 6));
      }
    check(ok, "concurrent allocate from 8 threads: disjoint spans, contents intact");
    queue.waitForValue(queue.signal());
    ring.retire();
    check(ring.usedBytes() == 0, "concurrent spans retired after the signal");
    ring.deinit();
  }

  // ---- cmdUpdateBuffer and cmdPushData on the GPU ------------------------------------------------
  {
    nvdx12::ResourceAllocator& alloc = env.alloc;
    UploadRing                 ring;
    ring.init(queue, kMiB);
    nvdx12::Buffer dst, readback;
    alloc.createBuffer(dst, 256 * kKiB);  // device, UAV
    alloc.createBuffer(readback, 256 * kKiB, D3D12_RESOURCE_FLAG_NONE, MemoryUsage::eHostReadback);

    std::mt19937_64      rng = env.rng("upload_ring_gpu");
    std::vector<uint8_t> expected(128 * kKiB);
    struct Update
    {
      uint64_t offset, size;
      uint32_t seed;
    };
    std::vector<Update> updates;
    for(uint64_t at = 0; at < 120 * kKiB;)
    {
      const uint64_t size = 1 + rng() % 700;
      updates.push_back({at, size, alloctest::seedOf(updates.size(), 7)});
      alloctest::fillPattern(expected.data() + at, size, updates.back().seed);
      at += size;
    }
    std::vector<uint32_t>  push;
    constexpr uint32_t     kPushes = 64, kPushWords = 256;  // 1 KiB payloads: beyond root constants
    const uint64_t         pushBase   = 128 * kKiB;
    const uint64_t         usedBefore = ring.usedBytes();
    bool                   zeroNoop   = false;
    alloctest::CommandRing cmds;
    cmds.init(env, 1);
    ID3D12GraphicsCommandList7* cmd = cmds.begin(0);
    // size 0: no span, no copy
    nvdx12::cmdUpdateBuffer(cmd, ring, dst, 0, 0, expected.data());
    zeroNoop = ring.usedBytes() == usedBefore;
    for(const Update& u : updates)
      nvdx12::cmdUpdateBuffer(cmd, ring, dst, u.offset, u.size, expected.data() + u.offset);
    uint64_t usedBeforePush = 0;
    if(kernel && kernel->hasPushData())
    {
      kernel->cmdBindPushData(cmd);
      cmd->SetGraphicsRootSignature(kernel->rootSignature());
      usedBeforePush = ring.usedBytes();
      for(uint32_t p = 0; p < kPushes; p++)
      {
        const uint64_t address = dst.address + pushBase + p * kPushWords * 4;
        push.assign(4 + kPushWords, 0);
        push[0] = uint32_t(address);
        push[1] = uint32_t(address >> 32);
        push[2] = kPushWords;
        push[3] = (p % 2) ? alloctest::seedOf(p, 8) : 0;  // odd: pattern, even: payload
        for(uint32_t w = 0; w < kPushWords; w++)
          push[4 + w] = alloctest::patternWord(alloctest::seedOf(p, 9), w);
        ring.cmdPushData(cmd, push.data(), uint32_t(push.size() * 4),
                         (p % 3) ? nvdx12::BindPoint::eCompute : nvdx12::BindPoint::eBoth);
        kernel->cmdDispatchPushData(cmd, kPushWords);
      }
    }
    nvdx12::cmdMemoryBarrier(cmd);
    nvdx12::cmdCopyBuffer(cmd, dst, 0, readback, 0, 256 * kKiB);
    const uint64_t pending = ring.usedBytes();
    queue.waitForValue(cmds.submit(0));
    check(zeroNoop, "cmdUpdateBuffer size 0 allocates nothing");
    check(memcmp(readback.mapping, expected.data(), updates.back().offset + updates.back().size) == 0,
          "cmdUpdateBuffer: " + std::to_string(updates.size()) + " inline updates through the ring land in the buffer");
    if(kernel && kernel->hasPushData())
    {
      bool ok = true;
      for(uint32_t p = 0; p < kPushes; p++)
      {
        const uint32_t* words = reinterpret_cast<const uint32_t*>(readback.mapping + pushBase + p * kPushWords * 4);
        const uint32_t  seed  = (p % 2) ? alloctest::seedOf(p, 8) : alloctest::seedOf(p, 9);
        for(uint32_t w = 0; w < kPushWords; w++)
          ok = ok && words[w] == alloctest::patternWord(seed, w);
      }
      check(ok, "cmdPushData: every dispatch reads its own push data (64 pushes of 1 KiB in one list)");
      check(pending - usedBeforePush >= kPushes * roundUp((4 + kPushWords) * 4, 256),
            "cmdPushData spans are 256-byte aligned ring allocations");
    }
    else
    {
      check(false, "cmdPushData: pattern kernel unavailable");
    }
    // the written bytes only: the rest of the device buffer is undefined
    uint64_t hash = hashBytes(readback.mapping, updates.back().offset + updates.back().size);
    if(kernel && kernel->hasPushData())
      hash = hashBytes(readback.mapping + pushBase, kPushes * kPushWords * 4, hash);
    check.result("gpu", hash);
    ring.retire();
    check(ring.usedBytes() == 0, "ring empty after the submission completed");
    cmds.deinit();
    alloc.destroyBuffer(dst);
    alloc.destroyBuffer(readback);
    ring.deinit();
  }
}

// Thousands of cmdUpdateBuffer / several cmdPushData per signal, several
// batches in flight on a minimum-size ring, every byte verified on readback.
void stress(const TestEnv& env, const Checker& check, const alloctest::PatternKernel* kernel)
{
  nvdx12::ResourceAllocator& alloc  = env.alloc;
  nvdx12::QueueTimeline&     queue  = env.directQueue;
  constexpr uint32_t         kSlots = 12, kPushes = 8, kPushWords = 256;  // more batches in flight than the ring holds
  constexpr uint64_t         kUpdateBytes = 384 * kKiB, kPushBase = 384 * kKiB, kBufferBytes = 512 * kKiB;
  const uint32_t             phase1  = 40;
  const uint32_t             batches = phase1 + (env.warp ? 460u : 2960u) * env.iterations;

  UploadRing ring;
  ring.init(queue, UploadRing::MIN_SIZE);
  struct Slot
  {
    nvdx12::Buffer       dst, readback;
    std::vector<uint8_t> expected;
    uint64_t             updateBytes{0};
    uint32_t             batch{0};
    bool                 submitted{false};
  };
  std::vector<Slot> slots(kSlots);
  for(Slot& s : slots)
  {
    alloc.createBuffer(s.dst, kBufferBytes);
    alloc.createBuffer(s.readback, kBufferBytes, D3D12_RESOURCE_FLAG_NONE, MemoryUsage::eHostReadback);
    s.expected.resize(kBufferBytes);
  }
  alloctest::CommandRing cmds;
  cmds.init(env, kSlots);
  const bool usePush = kernel && kernel->hasPushData();

  std::mt19937_64                    rng        = env.rng("upload_ring_stress");
  size_t                             mismatches = 0;
  uint64_t                           hash = hashBytes(nullptr, 0), allocations = 0, maxUsed = 0, fullWaits = 0;
  std::vector<std::unique_ptr<Gate>> gates;  // kept until the queue is idle
  std::thread                        gateThread;
  std::atomic_bool                   gateHolding{false};
  std::vector<uint32_t>              push(4 + kPushWords);

  auto verify = [&](Slot& s) {
    if(!s.submitted)
      return;
    queue.waitForValue(cmds.fenceValue(uint32_t(&s - slots.data())));
    if(memcmp(s.readback.mapping, s.expected.data(), s.updateBytes) != 0)
      mismatches++;
    if(usePush && memcmp(s.readback.mapping + kPushBase, s.expected.data() + kPushBase, kPushes * kPushWords * 4) != 0)
      mismatches++;
    if(s.batch < phase1)
    {
      hash = hashBytes(s.readback.mapping, s.updateBytes, hash);
      if(usePush)
        hash = hashBytes(s.readback.mapping + kPushBase, kPushes * kPushWords * 4, hash);
    }
    s.submitted = false;
  };

  for(uint32_t batch = 0; batch < batches; batch++)
  {
    const uint32_t slotIndex = batch % kSlots;
    Slot&          s         = slots[slotIndex];
    verify(s);
    ID3D12GraphicsCommandList7* cmd         = cmds.begin(slotIndex);
    const auto                  recordStart = std::chrono::steady_clock::now();
    const bool                  gateHeld    = gateHolding.load();
    s.batch                                 = batch;
    s.updateBytes                           = 0;
    const uint32_t count                    = 2000 + uint32_t(rng() % 2000);
    for(uint32_t i = 0; i < count; i++)
    {
      const uint64_t size = 1 + rng() % 96;
      if(s.updateBytes + size > kUpdateBytes)
        break;
      alloctest::fillPattern(s.expected.data() + s.updateBytes, size, alloctest::seedOf((uint64_t(batch) << 20) | i, 10));
      nvdx12::cmdUpdateBuffer(cmd, ring, s.dst, s.updateBytes, size, s.expected.data() + s.updateBytes);
      s.updateBytes += size;
      allocations++;
    }
    if(usePush)
    {
      kernel->cmdBindPushData(cmd);
      for(uint32_t p = 0; p < kPushes; p++)
      {
        const uint64_t address = s.dst.address + kPushBase + p * kPushWords * 4;
        const uint32_t seed    = alloctest::seedOf((uint64_t(batch) << 8) | p, 11);
        push[0]                = uint32_t(address);
        push[1]                = uint32_t(address >> 32);
        push[2]                = kPushWords;
        push[3]                = (p % 2) ? seed : 0;
        for(uint32_t w = 0; w < kPushWords; w++)
          push[4 + w] = alloctest::patternWord(seed, w);
        alloctest::fillPattern(s.expected.data() + kPushBase + p * kPushWords * 4, kPushWords * 4, seed);
        ring.cmdPushData(cmd, push.data(), uint32_t(push.size() * 4), nvdx12::BindPoint::eCompute);
        kernel->cmdDispatchPushData(cmd, kPushWords);
        allocations++;
      }
    }
    maxUsed = std::max(maxUsed, ring.usedBytes());
    // a batch recorded while the gate held the queue that took longer than half
    // the hold (20 ms) waited in UploadRing::allocate for the GPU
    if(gateHeld && std::chrono::steady_clock::now() - recordStart > std::chrono::milliseconds(20))
      fullWaits++;
    nvdx12::cmdMemoryBarrier(cmd);
    nvdx12::cmdCopyBuffer(cmd, s.dst, 0, s.readback, 0, kBufferBytes);
    // every 64 batches the queue is held for 40 ms: the ring fills with
    // signaled spans and the next allocations wait for the GPU
    if(batch % 64 == 32)
    {
      if(gateThread.joinable())
        gateThread.join();
      gates.push_back(std::make_unique<Gate>());
      gates.back()->init(env);
      gates.back()->hold(env);
      gateHolding = true;
      gateThread  = std::thread([g = gates.back().get(), &gateHolding] {
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        g->release();
        gateHolding = false;
      });
    }
    cmds.submit(slotIndex);
    s.submitted = true;
  }
  if(gateThread.joinable())
    gateThread.join();
  for(uint32_t k = 0; k < kSlots; k++)
    verify(slots[(batches + k) % kSlots]);
  check.result("stress", hash);
  check(mismatches == 0, "stress: " + std::to_string(allocations) + " ring allocations over " + std::to_string(batches)
                             + " signals, every readback matches");
  check(maxUsed <= ring.size(),
        "stress: usedBytes stays within the ring (peak " + std::to_string(maxUsed * 100 / ring.size()) + "%)");
  check(fullWaits > 0, "stress: a full ring waited for the GPU while the queue was held (" + std::to_string(fullWaits) + " batches)");
  ring.retire();
  check(ring.usedBytes() == 0, "stress: ring empty at the end");

  cmds.deinit();
  for(Slot& s : slots)
  {
    alloc.destroyBuffer(s.dst);
    alloc.destroyBuffer(s.readback);
  }
  ring.deinit();
}

}  // namespace

void runUploadRingSuite(const TestEnv& env)
{
  const Checker            check{env, "upload_ring: "};
  alloctest::PatternKernel kernel;
  const bool               kernelOk = kernel.init(env);
  check(kernelOk, "pattern kernel compiled");
  conformance(env, check, kernelOk ? &kernel : nullptr);
  if(env.stress)
  {
    stress(env, check, kernelOk ? &kernel : nullptr);
  }
  kernel.deinit();
}
