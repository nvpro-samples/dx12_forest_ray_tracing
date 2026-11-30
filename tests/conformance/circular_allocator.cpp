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

// nvdx12::BufferCircularAllocator / BufferCircularAllocation.

#include "conformance.hpp"
#include "allocator_test_util.hpp"

#include <algorithm>
#include <atomic>
#include <deque>
#include <thread>

#include <nvdx12/buffer_circular_allocator.hpp>

namespace {

using alloctest::Checker;
using nvdx12::BufferCircularAllocation;
using nvdx12::BufferCircularAllocator;
using nvdx12::BufferRange;
using nvdx12::MemoryUsage;

constexpr uint64_t kKiB = 1024;
constexpr uint64_t kMiB = 1024 * 1024;

bool rangeMatchesBlock(const BufferCircularAllocator& ring, const BufferCircularAllocation& a, uint64_t size, uint32_t alignment)
{
  const BufferRange     r     = ring.subRange(a);
  const nvdx12::Buffer& block = ring.getBlockBuffer(a.getBlockIndex());
  const uint64_t        off   = a.getOffset();
  bool                  ok    = r.buffer == block.buffer.Get() && r.offset == off && r.range == a.getSize();
  ok = ok && a.getSize() == ((size + 15) & ~15ull) && off % alignment == 0 && off + a.getSize() <= block.bufferSize;
  ok = ok && r.gpuAddress == block.gpuAddress + off && r.gpuAddress % std::min(alignment, 256u) == 0;
  ok = ok && r.address == (block.address ? block.address + off : 0);
  ok = ok && r.mapping == (block.mapping ? block.mapping + off : nullptr);
  return ok;
}

BufferCircularAllocator::Report report(const BufferCircularAllocator& ring)
{
  return ring.getReport();
}

bool reportIs(const BufferCircularAllocator& ring, uint64_t requested, uint64_t reserved, uint64_t free, uint64_t allocated)
{
  const BufferCircularAllocator::Report r = ring.getReport();
  return r.requestedSize == requested && r.reservedSize == reserved && r.freeSize == free && r.allocatedSize == allocated;
}

void conformance(const TestEnv& env, const Checker& check)
{
  nvdx12::ResourceAllocator& alloc = env.alloc;

  // ---- init --------------------------------------------------------------------------
  {
    BufferCircularAllocator ring;
    check(ring.init({.resourceAllocator = &alloc, .blockSize = 0}) == E_INVALIDARG && alloc.allocatedBufferBytes() == 0,
          "init: blockSize 0 -> E_INVALIDARG");
    ring.deinit();
    check(ring.init({.resourceAllocator = &alloc, .blockSize = kMiB + 8}) == E_INVALIDARG && alloc.allocatedBufferBytes() == 0,
          "init: blockSize not a multiple of MIN_ALIGNMENT -> E_INVALIDARG");
    ring.deinit();
    check(ring.init({.resourceAllocator = &alloc,
                     .blockSize         = 64 * kKiB,
                     .maxAllocatedSize  = 64 * kKiB * (BufferCircularAllocator::MAX_TOTAL_BLOCKS + 1)})
                  == E_INVALIDARG
              && alloc.allocatedBufferBytes() == 0,
          "init: maxAllocatedSize beyond MAX_TOTAL_BLOCKS blocks -> E_INVALIDARG");
    ring.deinit();
    const uint32_t badAlignments[] = {0, BufferCircularAllocator::MIN_ALIGNMENT / 2, 48};
    bool           rejected        = true;
    for(uint32_t alignment : badAlignments)
    {
      rejected = rejected && ring.init({.resourceAllocator = &alloc, .minAlignment = alignment, .blockSize = kMiB}) == E_INVALIDARG;
      ring.deinit();
    }
    check(rejected && alloc.allocatedBufferBytes() == 0,
          "init: minAlignment 0, below MIN_ALIGNMENT or not a power of two -> E_INVALIDARG");
#ifdef NDEBUG
    check(ring.init({.resourceAllocator = &alloc, .blockSize = BufferCircularAllocation::MAX_BLOCK_SIZE + 16}) == E_INVALIDARG,
          "init: blockSize > MAX_BLOCK_SIZE -> E_INVALIDARG");
    ring.deinit();
#else
    check.skip("init: blockSize > MAX_BLOCK_SIZE -> E_INVALIDARG", "asserts in Debug");
#endif
  }
  {
    BufferCircularAllocator ring;
    check(ring.init({.resourceAllocator = &alloc, .blockSize = kMiB}) == S_OK, "init: keepBlockCount 1");
    check(ring.getBlockCount() == 1 && ring.isBlockValid(0) && !ring.isBlockValid(1)
              && ring.getBlockBuffer(0).bufferSize == kMiB && reportIs(ring, 0, kMiB, 0, kMiB),
          "init: keepBlockCount 1 pre-allocates the active block");
    check(ring.getMaxAllocationSize() == kMiB && ring.getOffsetUnitSize() == 1,
          "getMaxAllocationSize == blockSize, getOffsetUnitSize == 1");
    BufferCircularAllocator moved(std::move(ring));
    check(moved.getBlockCount() == 1 && ring.getBlockCount() == 0, "move constructor transfers the blocks");
    ring.deinit();
    BufferCircularAllocator assigned;
    assigned = std::move(moved);
    check(assigned.getBlockCount() == 1 && moved.getBlockCount() == 0, "move assignment transfers the blocks");
    moved.deinit();
    assigned.deinit();
    check(alloc.allocatedBufferBytes() == 0, "deinit releases every block");
  }
  {
    BufferCircularAllocator ring;
    ring.init({.resourceAllocator = &alloc, .blockSize = kMiB, .keepBlockCount = 0});
    check(ring.getBlockCount() == 0 && reportIs(ring, 0, 0, 0, 0) && alloc.allocatedBufferBytes() == 0,
          "init: keepBlockCount 0 allocates nothing");
    ring.deinit();
  }

  // ---- arguments ----------------------------------------------------------------------
  {
    BufferCircularAllocator ring;
    ring.init({.resourceAllocator = &alloc, .blockSize = 64 * kKiB});
    BufferCircularAllocation a;
    check(ring.subAllocate(a, 0) == S_OK && !a && reportIs(ring, 0, 64 * kKiB, 0, 64 * kKiB),
          "subAllocate size 0 -> S_OK with an invalid allocation");
    const BufferRange r = ring.subRange(a);
    check(!r.buffer && r.offset == 0 && r.range == 0 && r.address == 0 && r.gpuAddress == 0 && !r.mapping,
          "subRange of an invalid allocation is zeroed");
    ring.subFree(a);
    check(!a && reportIs(ring, 0, 64 * kKiB, 0, 64 * kKiB), "subFree of an invalid allocation is a no-op");
#ifdef NDEBUG
    check(ring.subAllocate(a, 64 * kKiB + 1) == E_INVALIDARG && !a && reportIs(ring, 0, 64 * kKiB, 0, 64 * kKiB),
          "subAllocate size > blockSize -> E_INVALIDARG, nothing allocated");
#else
    check.skip("subAllocate size > blockSize -> E_INVALIDARG", "asserts in Debug");
#endif
    check(ring.subAllocate(a, 64 * kKiB) == S_OK && a && a.getOffset() == 0 && a.getSize() == 64 * kKiB,
          "subAllocate size == blockSize fills a block");
    ring.subFree(a);
    ring.deinit();
  }

  // ---- placement: sizes rounded to 16, offsets aligned and in allocation order -------
  for(MemoryUsage usage : {MemoryUsage::eDevice, MemoryUsage::eHostUpload})
  {
    const bool              host = usage != MemoryUsage::eDevice;
    const std::string       tag  = host ? " (host)" : " (device)";
    BufferCircularAllocator ring;
    ring.init({.resourceAllocator = &alloc,
               .usageFlags        = host ? D3D12_RESOURCE_FLAG_NONE : D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
               .memoryUsage       = usage,
               .blockSize         = kMiB});
    BufferCircularAllocation a, b, c;
    ring.subAllocate(a, 100);
    ring.subAllocate(b, 1, 256);
    ring.subAllocate(c, 17, 1);
    check(a.getOffset() == 0 && a.getSize() == 112 && b.getOffset() == 256 && b.getSize() == 16 && c.getOffset() == 272
              && c.getSize() == 32 && a.getBlockIndex() == b.getBlockIndex() && b.getBlockIndex() == c.getBlockIndex(),
          "bump allocation: sizes rounded to 16, offsets aligned to max(alignment, minAlignment)" + tag);
    check(reportIs(ring, 160, kMiB, 0, kMiB), "report.requestedSize sums the reserved (rounded) sizes" + tag);
    bool ok = rangeMatchesBlock(ring, a, 100, 16) && rangeMatchesBlock(ring, b, 1, 256) && rangeMatchesBlock(ring, c, 17, 16);
    check(ok, "subRange: buffer, offset, range, addresses and mapping of the block" + tag);
    if(!host)
      check(ring.subRange(a).address != 0 && (ring.subRange(b).address & 0xFFFFFFFFull) == 256,
            "subRange address is (uavSlot << 32) | offset" + tag);
    else
      check(ring.subRange(a).mapping != nullptr, "subRange mapping set" + tag);

    // every power-of-two alignment
    std::vector<BufferCircularAllocation> all;
    bool                                  aligned = true;
    for(uint32_t al = 1; al <= 64 * 1024; al *= 2)
    {
      all.emplace_back();
      ring.subAllocate(all.back(), 1 + al % 37, al);
      aligned = aligned && rangeMatchesBlock(ring, all.back(), 1 + al % 37, std::max(al, 16u));
    }
    check(aligned, "offsets honor every power-of-two alignment up to 64 KiB" + tag);

    ring.subFree(a);
    ring.subFree(b);
    ring.subFree(c);
    for(auto& x : all)
      ring.subFree(x);
    check(reportIs(ring, 0, kMiB, 0, kMiB), "FIFO frees return the report to zero requested" + tag);
    BufferCircularAllocation d;
    ring.subAllocate(d, 32);
    check(d.getOffset() == 0, "a drained sole block restarts at offset 0" + tag);
    ring.subFree(d);
    ring.deinit();
  }

  // ---- block growth, tail abandoned, recycling per keepBlockCount ---------------------------
  for(uint32_t keep : {0u, 1u, 2u})
  {
    const std::string       tag = " (keepBlockCount " + std::to_string(keep) + ")";
    const uint64_t          bs  = 64 * kKiB;
    BufferCircularAllocator ring;
    ring.init({.resourceAllocator = &alloc, .blockSize = bs, .keepBlockCount = keep});
    std::deque<BufferCircularAllocation> q;
    for(int i = 0; i < 5; i++)
    {
      q.emplace_back();
      ring.subAllocate(q.back(), 40 * kKiB);
    }
    bool distinct = true;
    for(size_t i = 1; i < q.size(); i++)
      distinct = distinct && q[i].getBlockIndex() != q[i - 1].getBlockIndex() && q[i].getOffset() == 0;
    check(distinct && reportIs(ring, 5 * 40 * kKiB, 5 * bs, 0, 5 * bs),
          "a request that does not fit the write block abandons its tail and starts a new block" + tag);
    // FIFO frees: drained read blocks are recycled
    while(q.size() > 1)
    {
      ring.subFree(q.front());
      q.pop_front();
    }
    const uint64_t reserve = std::min<uint64_t>(keep, 4);
    check(reportIs(ring, 40 * kKiB, bs, reserve * bs, (1 + reserve) * bs),
          "drained blocks kept in reserve up to keepBlockCount" + tag);
    ring.subFree(q.front());
    q.pop_front();
    const uint64_t active = keep > 0 ? 1 : 0;
    check(reportIs(ring, 0, active * bs, reserve * bs, (active + reserve) * bs),
          keep > 0 ? "the sole drained block stays active" + tag : "the sole drained block is released" + tag);
    // growth again reuses the reserve before creating buffers
    const uint64_t bytesBefore = alloc.allocatedBufferBytes();
    for(int i = 0; i < 3; i++)
    {
      q.emplace_back();
      ring.subAllocate(q.back(), 40 * kKiB);
    }
    const uint64_t created = (3 > active + reserve) ? (3 - active - reserve) : 0;
    check(alloc.allocatedBufferBytes() == bytesBefore + created * bs, "reserve blocks are reused before new buffers" + tag);
    while(!q.empty())
    {
      ring.subFree(q.front());
      q.pop_front();
    }
    check(ring.getReport().requestedSize == 0, "everything freed" + tag);
    ring.deinit();
  }

  // ---- limits ------------------------------------------------------------------------
  {
    const uint64_t          bs = 64 * kKiB;
    BufferCircularAllocator ring;
    ring.init({.resourceAllocator = &alloc, .blockSize = bs, .maxAllocatedSize = 2 * bs});
    BufferCircularAllocation a, b, c, d;
    ring.subAllocate(a, 40 * kKiB);
    ring.subAllocate(b, 40 * kKiB);
    const BufferCircularAllocator::Report before = report(ring);
    const HRESULT                         hr     = ring.subAllocate(c, 40 * kKiB);
    const BufferCircularAllocator::Report after  = report(ring);
    check(hr == E_OUTOFMEMORY && !c && after.requestedSize == before.requestedSize
              && after.allocatedSize == before.allocatedSize && after.reservedSize == before.reservedSize,
          "block budget exhausted -> E_OUTOFMEMORY, state unchanged");
    check(ring.subAllocate(d, 50 * kKiB) == E_OUTOFMEMORY && !d, "exceeding maxAllocatedSize -> E_OUTOFMEMORY");
    ring.subFree(a);
    check(ring.subAllocate(c, 40 * kKiB) == S_OK && c, "after a FIFO free the budget is usable again");
    ring.subFree(b);
    ring.subFree(c);
    check(ring.getReport().requestedSize == 0, "FIFO frees after a failure return the report to zero");
    ring.deinit();
  }

  // ---- data on the GPU ----------------------------------------------------------------
  for(MemoryUsage usage : {MemoryUsage::eDevice, MemoryUsage::eHostUpload})
  {
    const bool              host = usage != MemoryUsage::eDevice;
    const std::string       tag  = host ? " (host)" : " (device)";
    BufferCircularAllocator ring;
    ring.init({.resourceAllocator = &alloc, .usageFlags = D3D12_RESOURCE_FLAG_NONE, .memoryUsage = usage, .blockSize = 256 * kKiB});
    nvdx12::Buffer staging, readback;
    alloc.createBuffer(staging, 2 * kMiB, D3D12_RESOURCE_FLAG_NONE, MemoryUsage::eHostUpload);
    alloc.createBuffer(readback, 2 * kMiB, D3D12_RESOURCE_FLAG_NONE, MemoryUsage::eHostReadback);
    struct Item
    {
      BufferCircularAllocation a;
      uint64_t                 size;
      uint32_t                 seed;
    };
    std::vector<Item> items;
    std::mt19937_64   rng   = env.rng("circular_allocator_gpu");
    uint64_t          total = 0;
    for(uint32_t i = 0; total < 1500 * kKiB; i++)
    {
      Item it{{}, 1 + rng() % (60 * kKiB), alloctest::seedOf(i, 3)};
      ring.subAllocate(it.a, it.size, 16u << (rng() % 5));
      if(host)
        alloctest::fillPattern(ring.subRange(it.a).mapping, it.size, it.seed);
      total += it.size;
      items.push_back(it);
    }
    alloctest::runOnce(env, [&](ID3D12GraphicsCommandList7* cmd) {
      uint64_t at = 0;
      if(!host)
      {
        for(const Item& it : items)
        {
          alloctest::fillPattern(staging.mapping + at, it.size, it.seed);
          const BufferRange r = ring.subRange(it.a);
          cmd->CopyBufferRegion(r.buffer, r.offset, staging.buffer.Get(), at, it.size);
          at += it.size;
        }
        nvdx12::cmdMemoryBarrier(cmd);
      }
      at = 0;
      for(const Item& it : items)
      {
        const BufferRange r = ring.subRange(it.a);
        cmd->CopyBufferRegion(readback.buffer.Get(), at, r.buffer, r.offset, it.size);
        at += it.size;
      }
    });
    bool     ok = true;
    uint64_t at = 0;
    for(const Item& it : items)
    {
      ok = ok && alloctest::checkPattern(readback.mapping + at, it.size, it.seed);
      at += it.size;
    }
    check(ok, "GPU readback of " + std::to_string(items.size()) + " allocations across blocks matches" + tag);
    check.result(std::string("gpu") + (host ? "_host" : "_device"), hashBytes(readback.mapping, at));
    for(Item& it : items)
      ring.subFree(it.a);
    check(ring.getReport().requestedSize == 0, "FIFO frees return the report to zero" + tag);
    alloc.destroyBuffer(staging);
    alloc.destroyBuffer(readback);
    ring.deinit();
  }

  // ---- threadSafeBlockAccess ----------------------------------------------------------
  {
    BufferCircularAllocator ring;
    check(ring.init({.resourceAllocator = &alloc, .blockSize = 64 * kKiB, .maxAllocatedSize = 16 * kMiB, .threadSafeBlockAccess = true}) == S_OK
              && ring.getBlockCount() == 256,
          "threadSafeBlockAccess pre-sizes the block array");
    // a stable allocation at the read side, churn behind it
    BufferCircularAllocation stable;
    ring.subAllocate(stable, 1024);
    const BufferRange        expected = ring.subRange(stable);
    std::atomic<bool>        stop{false};
    std::atomic<int>         bad{0}, reads{0};
    std::vector<std::thread> readers;
    for(int t = 0; t < 3; t++)
      readers.emplace_back([&] {
        while(!stop.load())
        {
          const BufferRange r = ring.subRange(stable);
          if(r.buffer != expected.buffer || r.offset != expected.offset || r.gpuAddress != expected.gpuAddress
             || ring.getBlockBuffer(stable.getBlockIndex()).buffer.Get() != expected.buffer)
            bad++;
          reads++;
        }
      });
    // allocations only (frees must start with `stable`, the oldest): new blocks
    // are added while the readers run, once one of them read
    while(reads.load() == 0)
      std::this_thread::yield();
    std::mt19937_64                      rng = env.rng("circular_allocator_threads");
    std::deque<BufferCircularAllocation> q;
    for(int i = 0; i < 3000 || reads.load() < 100; i++)
    {
      if(ring.getReport().requestedSize > 8 * kMiB)
        break;
      q.emplace_back();
      ring.subAllocate(q.back(), 1 + rng() % (4 * kKiB));
    }
    const uint32_t blocksUsed = uint32_t(ring.getReport().reservedSize / (64 * kKiB));
    stop                      = true;
    for(auto& t : readers)
      t.join();
    check(bad == 0 && reads > 0 && blocksUsed > 50,
          "threadSafeBlockAccess: concurrent subRange / getBlockBuffer see a stable range while blocks are added");
    ring.subFree(stable);
    while(!q.empty())
    {
      ring.subFree(q.front());
      q.pop_front();
    }
    ring.deinit();
  }
}

// Frames in flight on the direct queue: each frame allocates, writes through
// the mapping (or uploads), copies every allocation to its readback slot and
// is verified and freed (FIFO) once its fence completes.
void stress(const TestEnv& env, const Checker& check)
{
  struct Config
  {
    const char* name;
    uint64_t    blockSize;
    uint32_t    minAlignment;
    uint32_t    keepBlockCount;
    MemoryUsage usage;
    uint32_t    framesInFlight;
  };
  const Config configs[] = {
      {"1MiB_host_keep1", 1 * kMiB, 16, 1, MemoryUsage::eHostUpload, 3},
      {"256KiB_host_keep0", 256 * kKiB, 64, 0, MemoryUsage::eHostUpload, 4},
      {"2MiB_device_keep3", 2 * kMiB, 16, 3, MemoryUsage::eDevice, 3},
  };
  nvdx12::ResourceAllocator& alloc = env.alloc;

  for(const Config& cfg : configs)
  {
    const std::string tag           = std::string(" [") + cfg.name + "]";
    const bool        host          = cfg.usage != MemoryUsage::eDevice;
    const uint32_t    phase1Frames  = 300;
    const uint32_t    totalFrames   = phase1Frames + (env.warp ? 1700u : 5700u) * env.iterations;
    const uint64_t    maxFrameBytes = 3 * cfg.blockSize;  // per-frame budget
    const uint64_t    maxAlloc      = cfg.blockSize / 4;
    const uint32_t    maxAlign      = 4096;

    BufferCircularAllocator ring;
    ring.init({.resourceAllocator = &alloc,
               .debugName         = cfg.name,
               .usageFlags        = D3D12_RESOURCE_FLAG_NONE,
               .memoryUsage       = cfg.usage,
               .minAlignment      = cfg.minAlignment,
               .blockSize         = cfg.blockSize,
               .keepBlockCount    = cfg.keepBlockCount});

    struct Item
    {
      BufferCircularAllocation a;
      uint64_t                 size;
      uint32_t                 seed;
      uint32_t                 alignment;
      uint32_t                 block;
      uint64_t                 offset;
    };
    struct Frame
    {
      std::vector<Item> items;
      nvdx12::Buffer    readback, staging;
      uint64_t          bytes{0};
      bool              submitted{false};
    };
    std::vector<Frame> frames(cfg.framesInFlight);
    for(Frame& f : frames)
    {
      alloc.createBuffer(f.readback, maxFrameBytes, D3D12_RESOURCE_FLAG_NONE, MemoryUsage::eHostReadback);
      if(!host)
        alloc.createBuffer(f.staging, maxFrameBytes, D3D12_RESOURCE_FLAG_NONE, MemoryUsage::eHostUpload);
    }
    alloctest::CommandRing cmds;
    cmds.init(env, cfg.framesInFlight);

    std::mt19937_64          rng = env.rng((std::string("circular_allocator_stress_") + cfg.name).c_str());
    alloctest::IntervalModel model;
    uint64_t                 liveRequested = 0, liveFootprint = 0, peakLive = 0, nextId = 0, allocations = 0;
    uint32_t                 maxActive = 0, maxBuffers = 0;
    bool     errorsOk = true, modelOk = true, alignOk = true, reportOk = true, growthOk = true, drainOk = true;
    size_t   mismatches = 0;
    uint64_t hash       = hashBytes(nullptr, 0);

    auto retire = [&](Frame& f, uint32_t frameIndex) {
      if(!f.submitted)
        return;
      env.directQueue.waitForValue(cmds.fenceValue(frameIndex % cfg.framesInFlight));
      uint64_t at = 0;
      for(Item& it : f.items)
      {
        if(!alloctest::checkPattern(f.readback.mapping + at, it.size, it.seed))
          mismatches++;
        at += it.size;
      }
      if(frameIndex < phase1Frames)
        hash = hashBytes(f.readback.mapping, at, hash);
      for(Item& it : f.items)
      {
        modelOk = modelOk && model.erase(it.block, it.offset);
        liveRequested -= it.a.getSize();
        liveFootprint -= it.a.getSize() + it.alignment;
        ring.subFree(it.a);
        modelOk = modelOk && !it.a;
      }
      reportOk = reportOk && ring.getReport().requestedSize == liveRequested;
      f.items.clear();
      f.submitted = false;
    };

    for(uint32_t frame = 0; frame < totalFrames; frame++)
    {
      const uint32_t slot = frame % cfg.framesInFlight;
      Frame&         f    = frames[slot];
      // frames complete in order, so retiring the oldest keeps FIFO
      retire(f, frame - cfg.framesInFlight);

      // occasionally drain everything: the report must come back to the kept blocks
      if(frame % 97 == 96)
      {
        for(uint32_t k = 1; k < cfg.framesInFlight; k++)
          retire(frames[(slot + k) % cfg.framesInFlight], frame - cfg.framesInFlight + k);
        const BufferCircularAllocator::Report rep          = ring.getReport();
        const uint64_t                        activeBlocks = rep.reservedSize / cfg.blockSize;
        drainOk = drainOk && rep.requestedSize == 0 && activeBlocks == (cfg.keepBlockCount > 0 ? 1u : 0u)
                  && rep.freeSize <= uint64_t(cfg.keepBlockCount) * cfg.blockSize;
      }

      ID3D12GraphicsCommandList7* cmd = cmds.begin(slot);
      // many small allocations, sometimes large ones
      const uint32_t count = 1 + uint32_t(rng() % 200);
      f.bytes              = 0;
      for(uint32_t i = 0; i < count; i++)
      {
        uint64_t size = (rng() % 10) == 0 ? 1 + rng() % maxAlloc : 1 + rng() % 2048;
        if(f.bytes + size > maxFrameBytes)
          break;
        const uint32_t alignment = (rng() % 4) == 0 ? 1u << (rng() % 13) : 16u;
        Item           it{};
        it.size      = size;
        it.alignment = std::max(alignment, cfg.minAlignment);
        it.seed      = alloctest::seedOf(nextId++, 4);
        if(ring.subAllocate(it.a, size, alignment) != S_OK || !it.a)
        {
          errorsOk = false;
          break;
        }
        allocations++;
        const BufferRange r = ring.subRange(it.a);
        it.block            = it.a.getBlockIndex();
        it.offset           = r.offset;
        alignOk             = alignOk && rangeMatchesBlock(ring, it.a, size, std::max(alignment, cfg.minAlignment));
        modelOk             = modelOk && model.insert(it.block, r.offset, r.offset + r.range);
        liveRequested += it.a.getSize();
        liveFootprint += it.a.getSize() + it.alignment;
        if(host)
        {
          alloctest::fillPattern(r.mapping, size, it.seed);
        }
        else
        {
          alloctest::fillPattern(f.staging.mapping + f.bytes, size, it.seed);
          cmd->CopyBufferRegion(r.buffer, r.offset, f.staging.buffer.Get(), f.bytes, size);
        }
        f.bytes += size;
        f.items.push_back(it);
      }
      if(!host)
        nvdx12::cmdMemoryBarrier(cmd);
      uint64_t at = 0;
      for(const Item& it : f.items)
      {
        const BufferRange r = ring.subRange(it.a);
        cmd->CopyBufferRegion(f.readback.buffer.Get(), at, r.buffer, r.offset, it.size);
        at += it.size;
      }
      cmds.submit(slot);
      f.submitted = true;

      peakLive                                  = std::max(peakLive, liveRequested);
      const BufferCircularAllocator::Report rep = ring.getReport();
      reportOk                                  = reportOk && rep.requestedSize == liveRequested;
      const uint32_t active                     = uint32_t(rep.reservedSize / cfg.blockSize);
      const uint32_t buffers                    = uint32_t(rep.allocatedSize / cfg.blockSize);
      maxActive                                 = std::max(maxActive, active);
      maxBuffers                                = std::max(maxBuffers, buffers);
      // all blocks between the read and write block hold live data (with its
      // alignment padding) up to an abandoned tail smaller than the largest
      // request plus its alignment
      const uint64_t minFill = cfg.blockSize - (maxAlloc + 16) - maxAlign;
      growthOk = growthOk && active <= liveFootprint / minFill + 2 && buffers <= active + cfg.keepBlockCount;
    }
    for(uint32_t k = 0; k < cfg.framesInFlight; k++)
    {
      const uint32_t frame = totalFrames + k;
      retire(frames[frame % cfg.framesInFlight], frame - cfg.framesInFlight);
    }
    check.result(std::string("stress_") + cfg.name, hash);

    check(errorsOk, "stress: every subAllocate succeeded" + tag);
    check(modelOk, "stress: live allocations never overlap, frees match the model" + tag);
    check(alignOk, "stress: offsets aligned, ranges inside their blocks" + tag);
    check(reportOk, "stress: report.requestedSize equals the live sum" + tag);
    check(growthOk, "stress: block count bounded by the live data (max " + std::to_string(maxActive) + " active, "
                        + std::to_string(maxBuffers) + " buffers)" + tag);
    check(drainOk, "stress: periodic drains return to the kept blocks" + tag);
    check(mismatches == 0, "stress: every frame's GPU readback matches (" + std::to_string(allocations)
                               + " allocations, " + std::to_string(totalFrames) + " frames)" + tag);
    const BufferCircularAllocator::Report rep = ring.getReport();
    check(rep.requestedSize == 0 && rep.allocatedSize <= (1 + uint64_t(cfg.keepBlockCount)) * cfg.blockSize,
          "stress: after the last frame only the kept blocks remain" + tag);

    cmds.deinit();
    for(Frame& f : frames)
    {
      alloc.destroyBuffer(f.readback);
      alloc.destroyBuffer(f.staging);
    }
    ring.deinit();
  }
}

}  // namespace

void runCircularAllocatorSuite(const TestEnv& env)
{
  const Checker check{env, "circular_allocator: "};
  conformance(env, check);
  if(env.stress)
  {
    stress(env, check);
  }
}
