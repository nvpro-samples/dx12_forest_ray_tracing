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

// nvdx12::BufferSubAllocator / BufferSubAllocation / BufferRange.

#include "conformance.hpp"
#include "allocator_test_util.hpp"

#include <algorithm>
#include <atomic>
#include <thread>

#include <nvdx12/buffer_suballocator.hpp>

namespace {

using alloctest::Checker;
using nvdx12::BufferRange;
using nvdx12::BufferSubAllocation;
using nvdx12::BufferSubAllocator;
using nvdx12::MemoryUsage;

constexpr uint64_t kMiB = 1024 * 1024;

struct Live
{
  BufferSubAllocation allocation;
  uint64_t            size{};
  uint32_t            alignment{};
  uint32_t            seed{};
  uint32_t            block{};
  uint64_t            offset{};
  bool                dedicated{};
  bool                pending{};  // device data not uploaded yet
};

uint32_t powerOfTwoPart(uint32_t v)
{
  return v & (~v + 1);
}

// The checks every fresh sub-allocation must pass against its block.
bool rangeMatchesBlock(const BufferSubAllocator& sub, const BufferSubAllocation& a, uint64_t size, uint32_t alignment)
{
  const BufferRange     r     = sub.subRange(a);
  const nvdx12::Buffer& block = sub.getBlockBuffer(a.getBlockIndex());
  const uint64_t        off   = a.getOffset(sub.getOffsetUnitSize());
  bool ok = r.buffer == block.buffer.Get() && r.offset == off && r.range == size && a.getSize() == size;
  ok      = ok && r.offset % alignment == 0 && r.offset + r.range <= block.bufferSize;
  ok = ok && r.gpuAddress == block.gpuAddress + off && r.gpuAddress % std::min(powerOfTwoPart(alignment), 256u) == 0;
  ok = ok && r.address == (block.address ? block.address + off : 0);
  ok = ok && r.mapping == (block.mapping ? block.mapping + off : nullptr);
  return ok;
}

// Writes the pending device data of `lives` (compute fill through the shader
// address when possible, copies from an upload buffer otherwise), copies every
// range to a readback buffer and compares with the patterns. Ranges are
// processed in chunks of at most `capacity` bytes. Returns the number of
// mismatching ranges; `hash` accumulates the read-back bytes.
size_t verifyOnGpu(const TestEnv&                  env,
                   const BufferSubAllocator&       sub,
                   std::vector<Live*>&             lives,
                   nvdx12::Buffer&                 staging,
                   nvdx12::Buffer&                 readback,
                   const alloctest::PatternKernel* kernel,
                   uint64_t&                       hash,
                   size_t*                         kernelFills = nullptr)
{
  const uint64_t capacity   = readback.bufferSize;
  size_t         mismatches = 0;
  size_t         first      = 0;
  while(first < lives.size())
  {
    size_t   last  = first;
    uint64_t bytes = 0;
    while(last < lives.size() && bytes + lives[last]->size <= capacity)
    {
      bytes += lives[last]->size;
      last++;
    }
    if(last == first)
    {
      return lives.size();  // a range larger than the readback buffer: test setup error
    }
    alloctest::runOnce(env, [&](ID3D12GraphicsCommandList7* cmd) {
      uint64_t at          = 0;
      bool     kernelBound = false;
      for(size_t i = first; i < last; i++)
      {
        Live&             l = *lives[i];
        const BufferRange r = sub.subRange(l.allocation);
        if(l.pending)
        {
          if(kernel && r.address && l.size % 4 == 0 && l.size / 4 <= 65535u * 64u)
          {
            if(!kernelBound)
            {
              kernel->cmdBind(cmd);
              kernelBound = true;
            }
            kernel->cmdFill(cmd, r.address, uint32_t(l.size / 4), l.seed);
            if(kernelFills)
              (*kernelFills)++;
          }
          else
          {
            alloctest::fillPattern(staging.mapping + at, l.size, l.seed);
            cmd->CopyBufferRegion(r.buffer, r.offset, staging.buffer.Get(), at, l.size);
          }
        }
        at += l.size;
      }
      nvdx12::cmdMemoryBarrier(cmd);
      at = 0;
      for(size_t i = first; i < last; i++)
      {
        const BufferRange r = sub.subRange(lives[i]->allocation);
        cmd->CopyBufferRegion(readback.buffer.Get(), at, r.buffer, r.offset, lives[i]->size);
        at += lives[i]->size;
      }
    });
    uint64_t at = 0;
    for(size_t i = first; i < last; i++)
    {
      Live& l = *lives[i];
      if(!alloctest::checkPattern(readback.mapping + at, l.size, l.seed))
        mismatches++;
      l.pending = false;
      at += l.size;
    }
    hash  = hashBytes(readback.mapping, bytes, hash);
    first = last;
  }
  return mismatches;
}

void conformance(const TestEnv& env, const Checker& check, const alloctest::PatternKernel* kernel)
{
  nvdx12::ResourceAllocator& alloc = env.alloc;

  // ---- init ----------------------------------------------------------------------
  {
    BufferSubAllocator sub;
    check(sub.init({.resourceAllocator = &alloc, .blockSize = 0}) == E_INVALIDARG && alloc.allocatedBufferBytes() == 0,
          "init: blockSize 0 -> E_INVALIDARG, nothing allocated");
    sub.deinit();
    check(sub.init({.resourceAllocator = &alloc,
                    .blockSize         = 64 * 1024,
                    .maxAllocatedSize  = 64ull * 1024 * (BufferSubAllocator::MAX_TOTAL_BLOCKS + 1)})
                  == E_INVALIDARG
              && alloc.allocatedBufferBytes() == 0,
          "init: maxAllocatedSize beyond MAX_TOTAL_BLOCKS blocks -> E_INVALIDARG, nothing allocated");
    sub.deinit();
    const uint32_t badAlignments[] = {0, BufferSubAllocator::MIN_ALIGNMENT / 2, 24, BufferSubAllocator::MAX_ALIGNMENT * 2};
    bool rejected = true;
    for(uint32_t alignment : badAlignments)
    {
      rejected = rejected && sub.init({.resourceAllocator = &alloc, .minAlignment = alignment, .blockSize = kMiB}) == E_INVALIDARG;
      sub.deinit();
    }
    check(rejected && alloc.allocatedBufferBytes() == 0,
          "init: minAlignment 0, below MIN_ALIGNMENT, above MAX_ALIGNMENT or not a power of two -> E_INVALIDARG");
  }
  {
    BufferSubAllocator sub;
    check(sub.init({.resourceAllocator = &alloc, .blockSize = kMiB}) == S_OK, "init: keepBlockCount 1");
    const BufferSubAllocator::Report rep = sub.getReport();
    check(sub.getBlockCount() == 1 && sub.isBlockValid(0) && sub.getBlockBuffer(0).bufferSize == kMiB
              && rep.allocatedSize == kMiB && rep.freeSize == kMiB && rep.reservedSize == 0 && rep.requestedSize == 0,
          "init: keepBlockCount 1 pre-allocates one empty block");
    check(sub.getMaxAllocationSize() == 0xFFFFFFFFull, "getMaxAllocationSize == 4 GiB - 1");
    check(sub.getOffsetUnitSize() == BufferSubAllocator::DEFAULT_ALIGNMENT, "getOffsetUnitSize == minAlignment");
    check(!sub.isBlockValid(1) && !sub.isBlockValid(~0u), "isBlockValid: out-of-range indices are invalid");

    // move: the target owns the blocks, the source is deinit-safe
    BufferSubAllocator moved(std::move(sub));
    check(moved.getBlockCount() == 1 && sub.getBlockCount() == 0, "move constructor transfers the blocks");
    sub.deinit();
    BufferSubAllocator assigned;
    assigned = std::move(moved);
    check(assigned.getBlockCount() == 1 && moved.getBlockCount() == 0, "move assignment transfers the blocks");
    moved.deinit();
    assigned.deinit();
    check(alloc.allocatedBufferBytes() == 0, "deinit releases every block");
  }
  {
    BufferSubAllocator sub;
    sub.init({.resourceAllocator = &alloc, .blockSize = kMiB, .keepBlockCount = 0});
    check(sub.getBlockCount() == 0 && sub.getReport().allocatedSize == 0 && alloc.allocatedBufferBytes() == 0,
          "init: keepBlockCount 0 allocates nothing");
    sub.deinit();
  }

  // ---- argument errors, invalid allocations -----------------------------------------
  {
    BufferSubAllocator sub;
    sub.init({.resourceAllocator = &alloc, .blockSize = kMiB});
    BufferSubAllocation a;
    check(sub.subAllocate(a, 0) == E_INVALIDARG && !a && sub.getReport().requestedSize == 0,
          "subAllocate size 0 -> E_INVALIDARG, allocation invalid");
#ifdef NDEBUG
    check(sub.subAllocate(a, sub.getMaxAllocationSize() + 1) == E_INVALIDARG && !a && sub.getReport().requestedSize == 0,
          "subAllocate size > getMaxAllocationSize -> E_INVALIDARG");
#else
    check.skip("subAllocate size > getMaxAllocationSize -> E_INVALIDARG", "asserts in Debug");
#endif
    const BufferRange r = sub.subRange(a);
    check(!r.buffer && r.offset == 0 && r.range == 0 && r.address == 0 && r.gpuAddress == 0 && !r.mapping,
          "subRange of an invalid allocation is zeroed");
    const BufferSubAllocator::Report before = sub.getReport();
    sub.subFree(a);
    const BufferSubAllocator::Report after = sub.getReport();
    check(after.requestedSize == before.requestedSize && after.allocatedSize == before.allocatedSize && !a,
          "subFree of an invalid allocation is a no-op");
    sub.deinit();
  }

  // ---- ranges, alignment, reports (device and host blocks) -------------------------------
  for(MemoryUsage usage : {MemoryUsage::eDevice, MemoryUsage::eHostUpload})
  {
    const bool         host = usage != MemoryUsage::eDevice;
    const std::string  tag  = host ? " (host)" : " (device)";
    BufferSubAllocator sub;
    sub.init({.resourceAllocator = &alloc,
              .usageFlags        = host ? D3D12_RESOURCE_FLAG_NONE : D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
              .memoryUsage       = usage,
              .minAlignment      = 4,
              .blockSize         = 4 * kMiB});
    std::vector<Live> lives;
    bool              allMatch = true;
    uint64_t          sum      = 0;
    uint32_t          id       = 0;
    // every power-of-two alignment up to MAX_ALIGNMENT and non-power-of-two multiples of MIN_ALIGNMENT
    std::vector<uint32_t> alignments;
    for(uint32_t al = BufferSubAllocator::MIN_ALIGNMENT; al <= BufferSubAllocator::MAX_ALIGNMENT; al *= 2)
      alignments.push_back(al);
    for(uint32_t al : {12u, 20u, 36u, 48u, 100u, 400u, 1000u, 4092u, 65532u})
      alignments.push_back(al);
    for(uint32_t al : alignments)
    {
      for(uint64_t size : {1ull, 3ull, 4ull, 17ull, 256ull, 1000ull, 4097ull})
      {
        Live l;
        l.size      = size;
        l.alignment = al;
        l.seed      = alloctest::seedOf(id++, 1);
        if(sub.subAllocate(l.allocation, size, al) != S_OK)
        {
          allMatch = false;
          continue;
        }
        allMatch = allMatch && rangeMatchesBlock(sub, l.allocation, size, al);
        sum += size;
        lives.push_back(l);
      }
    }
    check(allMatch, "subRange of power-of-two and non-power-of-two alignments up to MAX_ALIGNMENT" + tag);
    if(!host)
    {
      const BufferRange r = sub.subRange(lives[0].allocation);
      check(r.address != 0 && (r.address >> 32) == sub.getBlockBuffer(lives[0].allocation.getBlockIndex()).uavSlot
                && (r.address & 0xFFFFFFFFull) == r.offset && !r.mapping,
            "subRange address is (block uavSlot << 32) | offset" + tag);
    }
    else
    {
      const BufferRange r = sub.subRange(lives[0].allocation);
      check(r.mapping != nullptr && r.address == 0, "subRange mapping set, no shader address" + tag);
    }
    alloctest::IntervalModel model;
    bool                     disjoint = true;
    for(const Live& l : lives)
    {
      const BufferRange r = sub.subRange(l.allocation);
      disjoint            = disjoint && model.insert(l.allocation.getBlockIndex(), r.offset, r.offset + r.range);
    }
    check(disjoint, "live ranges do not overlap" + tag);
    BufferSubAllocator::Report rep = sub.getReport();
    check(rep.requestedSize == sum && rep.reservedSize >= sum && rep.reservedSize + rep.freeSize == rep.allocatedSize
              && rep.allocatedSize == uint64_t(sub.getBlockCount()) * 4 * kMiB,
          "report: requestedSize sums the requests, reserved + free == allocated" + tag);

    // GPU: write the patterns (mapping or upload / kernel), read every range back
    nvdx12::Buffer staging, readback;
    alloc.createBuffer(staging, 8 * kMiB, D3D12_RESOURCE_FLAG_NONE, MemoryUsage::eHostUpload);
    alloc.createBuffer(readback, 8 * kMiB, D3D12_RESOURCE_FLAG_NONE, MemoryUsage::eHostReadback);
    std::vector<Live*> ptrs;
    for(Live& l : lives)
    {
      if(host)
        alloctest::fillPattern(sub.subRange(l.allocation).mapping, l.size, l.seed);
      else
        l.pending = true;
      ptrs.push_back(&l);
    }
    uint64_t hash        = hashBytes(nullptr, 0);
    size_t   kernelFills = 0;
    check(verifyOnGpu(env, sub, ptrs, staging, readback, kernel, hash, &kernelFills) == 0,
          "GPU readback of every range matches its pattern" + tag);
    if(!host)
      check(kernel && kernelFills > 0, "compute writes through BufferRange::address land in the range" + tag);
    check.result(std::string("ranges") + (host ? "_host" : "_device"), hash);

    for(Live& l : lives)
    {
      sub.subFree(l.allocation);
      if(l.allocation)
        allMatch = false;
    }
    rep = sub.getReport();
    check(allMatch && rep.requestedSize == 0 && rep.reservedSize == 0 && rep.allocatedSize == 4 * kMiB,
          "subFree resets the allocation; the report returns to one empty block" + tag);
    alloc.destroyBuffer(staging);
    alloc.destroyBuffer(readback);
    sub.deinit();
  }

  // ---- dedicated allocations ---------------------------------------------------------------
  {
    BufferSubAllocator sub;
    sub.init({.resourceAllocator = &alloc, .blockSize = kMiB});
    BufferSubAllocation a, b, c;
    check(sub.subAllocate(a, kMiB) == S_OK && a, "size == blockSize -> S_OK");
    const uint32_t ia = a.getBlockIndex();
    check(ia != 0 && sub.getBlockBuffer(ia).bufferSize == kMiB && sub.subRange(a).offset == 0
              && sub.getReport().allocatedSize == 2 * kMiB && sub.getReport().reservedSize == kMiB,
          "size == blockSize gets a dedicated block of that size");
    check(sub.subAllocate(b, 3 * kMiB + 20, 12) == S_OK && sub.subRange(b).offset == 0
              && sub.getBlockBuffer(b.getBlockIndex()).bufferSize == 3 * kMiB + 20,
          "size > blockSize with a non-power-of-two alignment: dedicated block, offset 0");
    sub.subFree(a);
    check(!sub.isBlockValid(ia) && sub.getReport().allocatedSize == 4 * kMiB + 20, "subFree destroys a dedicated block");
    check(sub.subAllocate(c, 2 * kMiB) == S_OK && c.getBlockIndex() == ia && sub.getBlockCount() == 3,
          "the slot of a freed dedicated block is reused");
    sub.subFree(b);
    sub.subFree(c);
    check(sub.getReport().allocatedSize == kMiB && sub.getReport().requestedSize == 0, "every dedicated block freed");
    sub.deinit();
  }

  // ---- requests below blockSize that an empty block cannot take -------------------------
  {
    // alignment padding: size + alignment - 1 > blockSize
    BufferSubAllocator sub;
    sub.init({.resourceAllocator = &alloc, .blockSize = kMiB});
    BufferSubAllocation a;
    const HRESULT       hr = sub.subAllocate(a, kMiB - 4096, 65536);
    check(hr == S_OK && a && sub.subRange(a).offset % 65536 == 0 && sub.subRange(a).range == kMiB - 4096,
          "size < blockSize whose alignment padding exceeds the block -> S_OK");
    sub.subFree(a);
    const BufferSubAllocator::Report rep = sub.getReport();
    check(rep.allocatedSize == kMiB && rep.requestedSize == 0, "... and leaves no empty block behind");
    sub.deinit();
  }
  {
    // OffsetAllocator bins: free space is binned rounding down, requests rounding up,
    // so a block of 1000 units cannot take a request of 999 units.
    BufferSubAllocator sub;
    sub.init({.resourceAllocator = &alloc, .minAlignment = 16, .blockSize = 1000 * 16});
    BufferSubAllocation a;
    const HRESULT       hr = sub.subAllocate(a, 999 * 16);
    check(hr == S_OK && a && sub.subRange(a).range == 999 * 16, "size < blockSize that the block's bins reject -> S_OK");
    sub.subFree(a);
    const BufferSubAllocator::Report rep = sub.getReport();
    check(rep.allocatedSize == 1000 * 16 && rep.requestedSize == 0, "... and leaves no empty block behind");
    // repeated: no growth
    for(int i = 0; i < 8; i++)
    {
      sub.subAllocate(a, 999 * 16);
      sub.subFree(a);
    }
    check(sub.getReport().allocatedSize == 1000 * 16 && sub.getBlockCount() <= 2, "repeated, the block count stays bounded");
    sub.deinit();
  }

  // ---- limits ------------------------------------------------------------------------
  {
    BufferSubAllocator sub;
    sub.init({.resourceAllocator = &alloc, .blockSize = kMiB, .maxAllocatedSize = 2 * kMiB});
    BufferSubAllocation a, b, c;
    sub.subAllocate(a, kMiB + kMiB / 2);
    const uint64_t requested = sub.getReport().requestedSize;
    check(sub.subAllocate(b, kMiB) == E_OUTOFMEMORY && !b && sub.getReport().requestedSize == requested,
          "exceeding maxAllocatedSize -> E_OUTOFMEMORY, requestedSize unchanged");
    check(sub.subAllocate(b, kMiB / 2) == S_OK, "the remaining budget is still usable");
    sub.subFree(a);
    sub.subFree(b);

    // block budget: two blocks of 1 MiB; three requests of 600 KiB need three blocks
    BufferSubAllocation              d[3];
    HRESULT                          r0     = sub.subAllocate(d[0], 600 * 1024);
    HRESULT                          r1     = sub.subAllocate(d[1], 600 * 1024);
    const BufferSubAllocator::Report before = sub.getReport();
    HRESULT                          r2     = sub.subAllocate(d[2], 600 * 1024);
    const BufferSubAllocator::Report after  = sub.getReport();
    check(r0 == S_OK && r1 == S_OK && r2 == E_OUTOFMEMORY && !d[2] && after.requestedSize == before.requestedSize
              && after.allocatedSize == before.allocatedSize,
          "block budget exhausted -> E_OUTOFMEMORY, state unchanged");
    // dedicated requests count against the block budget too
    check(sub.subAllocate(c, kMiB) == E_OUTOFMEMORY, "dedicated request without a free block slot -> E_OUTOFMEMORY");
    sub.subFree(d[0]);
    sub.subFree(d[1]);
    check(sub.getReport().requestedSize == 0, "frees after failures restore the report");
    sub.deinit();
  }

  // ---- keepBlockCount ------------------------------------------------------------------
  for(uint32_t keep : {0u, 1u, 2u})
  {
    BufferSubAllocator sub;
    sub.init({.resourceAllocator = &alloc, .blockSize = kMiB, .keepBlockCount = keep});
    // one allocation per block
    BufferSubAllocation a[5];
    bool                ok = true;
    for(auto& x : a)
      ok = ok && sub.subAllocate(x, 700 * 1024) == S_OK;
    std::vector<uint32_t> blocks;
    for(auto& x : a)
      blocks.push_back(x.getBlockIndex());
    std::sort(blocks.begin(), blocks.end());
    ok = ok && std::unique(blocks.begin(), blocks.end()) == blocks.end();
    check(ok && sub.getReport().allocatedSize == 5 * kMiB, "keepBlockCount " + std::to_string(keep) + ": one block per large request");
    // free in a scrambled order
    for(int i : {3, 0, 4, 1, 2})
      sub.subFree(a[i]);
    check(sub.getReport().allocatedSize == keep * kMiB && sub.getReport().requestedSize == 0,
          "keepBlockCount " + std::to_string(keep) + ": empty blocks beyond it are destroyed");
    // the kept blocks are reused
    BufferSubAllocation b;
    sub.subAllocate(b, 64);
    check(sub.getReport().allocatedSize == std::max(keep, 1u) * kMiB, "keepBlockCount " + std::to_string(keep) + ": kept block reused");
    sub.subFree(b);
    sub.deinit();
  }

  // ---- threadSafeBlockAccess: subRange / getBlockBuffer from other threads ---------------
  {
    BufferSubAllocator sub;
    check(sub.init({.resourceAllocator = &alloc, .blockSize = 256 * 1024, .maxAllocatedSize = 64 * kMiB, .threadSafeBlockAccess = true}) == S_OK
              && sub.getBlockCount() == 256,
          "threadSafeBlockAccess pre-sizes the block array");
    std::vector<BufferSubAllocation> stable(64);
    std::vector<BufferRange>         expected(64);
    for(size_t i = 0; i < stable.size(); i++)
    {
      sub.subAllocate(stable[i], 200 * 1024);  // one block each
      expected[i] = sub.subRange(stable[i]);
    }
    std::atomic<bool>        stop{false};
    std::atomic<int>         bad{0};
    std::atomic<int>         reads{0};
    std::vector<std::thread> readers;
    for(int t = 0; t < 3; t++)
    {
      readers.emplace_back([&] {
        while(!stop.load())
        {
          for(size_t i = 0; i < stable.size(); i++)
          {
            const BufferRange     r           = sub.subRange(stable[i]);
            const nvdx12::Buffer& blockBuffer = sub.getBlockBuffer(stable[i].getBlockIndex());
            if(r.buffer != expected[i].buffer || r.offset != expected[i].offset
               || r.gpuAddress != expected[i].gpuAddress || blockBuffer.buffer.Get() != expected[i].buffer)
              bad++;
          }
          reads++;
        }
      });
    }
    std::mt19937_64                  rng = env.rng("sub_allocator_threads");
    std::vector<BufferSubAllocation> churn;
    for(int i = 0; i < 4000 || reads.load() < 20; i++)
    {
      if(churn.size() < 100 && (rng() & 1))
      {
        churn.emplace_back();
        sub.subAllocate(churn.back(), 16 + rng() % (180 * 1024));
      }
      else if(!churn.empty())
      {
        const size_t k = rng() % churn.size();
        sub.subFree(churn[k]);
        churn[k] = churn.back();
        churn.pop_back();
      }
    }
    stop = true;
    for(auto& t : readers)
      t.join();
    check(bad == 0 && reads > 0, "threadSafeBlockAccess: concurrent subRange / getBlockBuffer see stable ranges");
    for(auto& c : churn)
      sub.subFree(c);
    for(auto& s : stable)
      sub.subFree(s);
    sub.deinit();
  }
}

// Randomized alloc / free with a CPU model and periodic GPU verification.
void stress(const TestEnv& env, const Checker& check, const alloctest::PatternKernel* kernel)
{
  struct Config
  {
    const char* name;
    uint64_t    blockSize;
    uint32_t    minAlignment;
    uint32_t    keepBlockCount;
    MemoryUsage usage;
  };
  const Config configs[] = {
      {"1MiB_device", 1 * kMiB, 16, 1, MemoryUsage::eDevice},
      {"odd_host", 256 * 1024 + 48, 4, 0, MemoryUsage::eHostUpload},
      {"4MiB_device_keep3", 4 * kMiB, 256, 3, MemoryUsage::eDevice},
  };

  nvdx12::ResourceAllocator& alloc = env.alloc;
  nvdx12::Buffer             staging, readback;
  alloc.createBuffer(staging, 32 * kMiB, D3D12_RESOURCE_FLAG_NONE, MemoryUsage::eHostUpload);
  alloc.createBuffer(readback, 32 * kMiB, D3D12_RESOURCE_FLAG_NONE, MemoryUsage::eHostReadback);

  for(const Config& cfg : configs)
  {
    const std::string tag  = std::string(" [") + cfg.name + "]";
    const bool        host = cfg.usage != MemoryUsage::eDevice;
    // phase 1 runs identically on every device (RESULT), phase 2 is scaled
    const uint32_t phase1Ops   = 6000;
    const uint32_t totalOps    = phase1Ops + (env.warp ? 60000u : 294000u) * env.iterations;
    const uint32_t verifyEvery = 2000;
    const uint64_t liveCap     = 20 * kMiB;

    BufferSubAllocator sub;
    sub.init({.resourceAllocator   = &alloc,
              .debugName           = cfg.name,
              .usageFlags          = host ? D3D12_RESOURCE_FLAG_NONE : D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
              .memoryUsage         = cfg.usage,
              .minAlignment        = cfg.minAlignment,
              .perBlockAllocations = 4096,
              .blockSize           = cfg.blockSize,
              .keepBlockCount      = cfg.keepBlockCount});

    std::mt19937_64          rng = env.rng((std::string("sub_allocator_stress_") + cfg.name).c_str());
    std::vector<Live*>       lives;
    alloctest::IntervalModel model;
    uint64_t                 liveBytes = 0, liveRequested = 0, nextId = 0;
    uint32_t                 peakBlocks = 0;
    bool                     modelOk = true, alignOk = true, reportOk = true, keepOk = true, errorsOk = true;
    size_t                   mismatches = 0;
    uint64_t                 hash       = hashBytes(nullptr, 0);
    uint64_t                 allocs = 0, frees = 0, dedicated = 0;

    auto randomSize = [&]() -> uint64_t {
      const uint32_t r = uint32_t(rng() % 1000);
      if(r < 600)
        return 1 + rng() % 256;
      if(r < 900)
        return 1 + rng() % 8192;
      if(r < 990)
        return 1 + rng() % (cfg.blockSize / 2);
      if(r < 995)
        return cfg.blockSize - 1 - rng() % (cfg.blockSize / 2);  // near the block size: dedicated when it cannot fit
      return cfg.blockSize + rng() % cfg.blockSize;              // dedicated
    };
    auto randomAlignment = [&]() -> uint32_t {
      const uint32_t r = uint32_t(rng() % 100);
      if(r < 70)
        return 4u << (rng() % 4);  // 4..32
      if(r < 95)
        return 64u << (rng() % 4);  // 64..512
      return 1024u << (rng() % 7);  // 1 KiB..64 KiB
    };

    auto checkKeep = [&]() -> uint32_t {
      // An empty non-dedicated block may only survive while the active block
      // count is within keepBlockCount.
      std::vector<bool> isDedicated(sub.getBlockCount(), false);
      for(Live* l : lives)
        if(l->dedicated)
          isDedicated[l->block] = true;
      uint32_t active = 0, empty = 0;
      for(uint32_t b = 0; b < sub.getBlockCount(); b++)
      {
        if(!sub.isBlockValid(b) || isDedicated[b])
          continue;
        active++;
        if(model.liveIn(b) == 0)
          empty++;
      }
      peakBlocks = std::max(peakBlocks, active);
      if(empty > 0 && active > cfg.keepBlockCount)
        keepOk = false;
      return active;
    };

    for(uint32_t op = 0; op < totalOps; op++)
    {
      const bool doAlloc = lives.empty() || (liveBytes < liveCap && (rng() % 100) < 55);
      if(doAlloc)
      {
        Live* l          = new Live;
        l->size          = randomSize();
        l->alignment     = randomAlignment();
        l->seed          = alloctest::seedOf(nextId++, 2);
        const HRESULT hr = sub.subAllocate(l->allocation, l->size, l->alignment);
        if(hr != S_OK)
        {
          errorsOk = false;
          delete l;
          continue;
        }
        allocs++;
        const BufferRange r = sub.subRange(l->allocation);
        l->block            = l->allocation.getBlockIndex();
        l->offset           = r.offset;
        // a dedicated block holds exactly the request at offset 0; a regular
        // block is larger than any request below blockSize
        l->dedicated = r.offset == 0 && sub.getBlockBuffer(l->block).bufferSize == l->size;
        if(l->dedicated)
          dedicated++;
        alignOk = alignOk && rangeMatchesBlock(sub, l->allocation, l->size, l->alignment);
        modelOk = modelOk && model.insert(l->block, r.offset, r.offset + r.range);
        if(host)
          alloctest::fillPattern(r.mapping, l->size, l->seed);
        else
          l->pending = true;
        liveBytes += l->size;
        liveRequested += l->size;
        lives.push_back(l);
      }
      else
      {
        const size_t k = rng() % lives.size();
        Live*        l = lives[k];
        modelOk        = modelOk && model.erase(l->block, l->offset);
        sub.subFree(l->allocation);
        modelOk = modelOk && !l->allocation;
        if(l->dedicated && sub.isBlockValid(l->block) && model.liveIn(l->block) == 0)
          keepOk = false;  // dedicated blocks are freed with their allocation
        liveBytes -= l->size;
        liveRequested -= l->size;
        delete l;
        lives[k] = lives.back();
        lives.pop_back();
        frees++;
      }
      reportOk = reportOk && sub.getReport().requestedSize == liveRequested;
      if((op & 63) == 0)
        checkKeep();

      if((op + 1) % verifyEvery == 0 || op + 1 == phase1Ops || op + 1 == totalOps)
      {
        uint64_t phaseHash = hashBytes(nullptr, 0);
        mismatches += verifyOnGpu(env, sub, lives, staging, readback, kernel, phaseHash);
        if(op + 1 <= phase1Ops)
          hash = hashBytes(&phaseHash, sizeof(phaseHash), hash);
        if(op + 1 == phase1Ops)
          check.result(std::string("stress_") + cfg.name, hash);
      }
    }

    check(errorsOk, "stress: every subAllocate succeeded" + tag);
    check(modelOk, "stress: live ranges never overlap, frees match the model" + tag);
    check(alignOk, "stress: offsets aligned, ranges inside their blocks, addresses consistent" + tag);
    check(reportOk, "stress: report.requestedSize equals the live sum after every operation" + tag);
    check(keepOk, "stress: no empty block beyond keepBlockCount, dedicated blocks freed" + tag);
    check(mismatches == 0, "stress: every GPU readback matches (" + std::to_string(allocs) + " allocs, "
                               + std::to_string(frees) + " frees, " + std::to_string(dedicated) + " dedicated)" + tag);

    const uint32_t activeAtEnd = checkKeep();
    for(Live* l : lives)
    {
      sub.subFree(l->allocation);
      delete l;
    }
    lives.clear();
    const BufferSubAllocator::Report rep = sub.getReport();
    const uint64_t blockBytes            = (cfg.blockSize + cfg.minAlignment - 1) / cfg.minAlignment * cfg.minAlignment;
    check(rep.requestedSize == 0 && rep.reservedSize == 0 && rep.allocatedSize == std::min(cfg.keepBlockCount, activeAtEnd) * blockBytes,
          "stress: after freeing everything only keepBlockCount blocks remain" + tag);
    sub.deinit();
  }

  alloc.destroyBuffer(staging);
  alloc.destroyBuffer(readback);
}

}  // namespace

void runSubAllocatorSuite(const TestEnv& env)
{
  const Checker            check{env, "sub_allocator: "};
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
