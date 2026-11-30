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

// AsyncUploader on the COPY queue (images copied in COMMON, transitions
// drained on the DIRECT queue) and on the DIRECT queue itself: states,
// flushes, error codes, ownership-barrier drains (gated batches, re-uploads
// before the drain, invalid re-uploads), mappings, auto flush, submit
// callback, deinit with outstanding work, and producer threads appending
// random buffer and image uploads concurrently, consumed on the DIRECT queue
// with GPU waits on the returned states and verified byte / texel exact.

#include "upload_test_util.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

#include <nvdx12/async_uploader.hpp>
#include <nvdx12/semaphore.hpp>

namespace {

using namespace uptest;
using nvdx12::SemaphoreState;

constexpr D3D12_BARRIER_LAYOUT kUndefined = D3D12_BARRIER_LAYOUT_UNDEFINED;
constexpr D3D12_BARRIER_LAYOUT kSR        = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
constexpr D3D12_BARRIER_LAYOUT kCommon    = D3D12_BARRIER_LAYOUT_COMMON;
constexpr D3D12_BARRIER_LAYOUT kCopyDest  = D3D12_BARRIER_LAYOUT_COPY_DEST;

std::string name(const std::string& text)
{
  return "async_uploader: " + text;
}

bool sameState(const SemaphoreState& a, const SemaphoreState& b)
{
  return a.getSemaphore() == b.getSemaphore() && a.getTimelineValue() == b.getTimelineValue();
}

// Access to the internals the contracts talk about.
struct Probe : nvdx12::AsyncUploader
{
  size_t pendingTransitions() const
  {
    std::lock_guard lock(m_targetLock);
    size_t          count = 0;
    for(const TargetBarriers& record : m_targetBarriers)
      count += record.ownerAcquisitionBarriers.imageBarriers.size();
    return count;
  }
  // state of the batch whose transition of `image` is pending, invalid if none
  SemaphoreState transitionState(const nvdx12::Image& image) const
  {
    std::lock_guard lock(m_targetLock);
    for(const TargetBarriers& record : m_targetBarriers)
      for(const D3D12_TEXTURE_BARRIER& barrier : record.ownerAcquisitionBarriers.imageBarriers)
        if(barrier.pResource == image.image.Get())
          return record.semaphoreState;
    return {};
  }
};

nvdx12::AsyncUploader::InitInfo copyQueueInfo(const TestEnv& env, const char* debugName)
{
  return {.allocator     = &env.alloc,
          .transferQueue = env.copyQueue,
          .targetQueue   = env.directQueue.getQueueInfo(),
          .flushSize     = 1u << 20,
          .blockSize     = 4u << 20,
          .debugName     = debugName};
}

//--------------------------------------------------------------------------------------------------
// COPY queue contracts

void testCopyQueue(const TestEnv& env, Direct& d, std::mt19937_64& rng)
{
  Probe               up;
  nvdx12::Buffer      dev, rb;
  nvdx12::Image       a, b, c, sr;
  ComPtr<ID3D12Fence> gate;
  bool ok = SUCCEEDED(up.init(copyQueueInfo(env, "conformance async copy"))) && createBuffer(env, dev, 1u << 16)
            && createBuffer(env, rb, 4u << 20, nvdx12::MemoryUsage::eHostReadback)
            && createImage(env, a, D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 33, 17, 2, 1)
            && createImage(env, b, D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_BC7_UNORM, 16, 16, 1, 0)
            && createImage(env, c, D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8_UNORM, 13, 7, 1, 1)
            && createImage(env, sr, D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, 1, kSR)
            && SUCCEEDED(nvdx12::createTimelineSemaphore(env.ctx.getDevice(), 0, gate));
  if(env.check(ok, name("COPY queue: init and test resources")))
  {
    nvdx12::UploaderInterface& iface = up;
    ImageModel                 ma, mb, mc;
    ma.init(a);
    mb.init(b);
    mc.init(c);
    std::vector<uint8_t> bufData = randomBytes(rng, 1u << 16);

    // before any submit
    SemaphoreState out = SemaphoreState::makeFixed(gate, 99);
    env.check(!up.getSubmitState().isValid(), name("getSubmitState is invalid before the first submit"));
    env.check(up.flushPending(&out) == S_OK && !out.isValid(), name("flushPending with nothing appended returns an invalid state"));
    env.check(up.waitForCompletion() == S_OK && up.getSubmitCount() == 0 && !up.hasOwnershipBarriers()
                  && up.getAllocationCount() == 0,
              name("waitForCompletion before any submit returns S_OK; nothing submitted or allocated"));

    // zero sizes
    out = SemaphoreState::makeFixed(gate, 99);
    env.check(iface.appendBufferRange(nvdx12::makeBufferRange(dev, 0, 0), nullptr, &out) == S_OK && !out.isValid(),
              name("appendBufferRange of 0 bytes returns S_OK and an invalid state"));
    out = SemaphoreState::makeFixed(gate, 99);
    env.check(iface.appendImageSub(a, {}, {4, 4, 1}, {}, 0, nullptr, kSR, &out) == S_OK && !out.isValid(),
              name("appendImageSub of 0 bytes returns S_OK and an invalid state"));
    nvdx12::BufferRange                      space;
    nvdx12::UploaderInterface::MappingHandle handle;
    env.check(iface.acquireMapping(0, space, handle) == S_OK && !handle && up.getAllocationCount() == 0,
              name("acquireMapping of 0 bytes returns S_OK, an invalid handle and allocates nothing"));

    // states of a buffer upload
    env.check(iface.appendBuffer(dev, 0, 4096, bufData.data(), &out) == S_OK && out.isValid() && up.getAllocationCount() == 1,
              name("appendBuffer returns a valid state and holds one staging allocation"));
    env.check(sameState(up.getSubmitState(), out), name("getSubmitState with pending work returns the pending batch's state"));
    SemaphoreState flushed;
    env.check(up.flushPending(&flushed) == S_OK && sameState(flushed, out) && up.getSubmitCount() == 1,
              name("flushPending returns the state the appends reported"));
    env.check(sameState(up.getSubmitState(), flushed), name("getSubmitState after the flush returns the last submit"));
    env.check(up.waitForCompletion() == S_OK && flushed.testSignaled(),
              name("the flushPending state is signaled after waitForCompletion"));
    up.releaseCompletedAllocations();
    env.check(up.getAllocationCount() == 0 && up.getAllocationReport().requestedSize == 0,
              name("releaseCompletedAllocations frees the completed batch's staging"));

    // errors
    {
      ExpectedErrors             quiet;
      const std::vector<uint8_t> texels = randomBytes(rng, 4096);
      env.check(iface.appendImageSub(sr, {}, {8, 8, 1}, {}, 256, texels.data(), kSR) == E_INVALIDARG,
                name("a never-uploaded image in SHADER_RESOURCE is rejected on the COPY queue"));
      env.check(iface.appendImageSub(a, {30, 0, 0}, {4, 4, 1}, {}, 64, texels.data(), kSR) == E_INVALIDARG,
                name("appendImageSub outside the mip -> E_INVALIDARG"));
      env.check(iface.appendImageSub(a, {}, {4, 4, 1}, {0, 1, 2}, 128, texels.data(), kSR) == E_INVALIDARG,
                name("appendImageSub with layers past arrayLayers -> E_INVALIDARG"));
      env.check(iface.appendImageSub(a, {}, {4, 4, 1}, {0, 0, 2}, 127, texels.data(), kSR) == E_INVALIDARG,
                name("appendImageSub with too little data -> E_INVALIDARG"));
      env.check(iface.appendImageSub(b, {2, 0, 0}, {4, 4, 1}, {}, 16, texels.data(), kSR) == E_INVALIDARG,
                name("BC7 offset not block aligned -> E_INVALIDARG"));
      env.check(up.getAllocationCount() == 0 && !up.hasOwnershipBarriers() && sr.layout == kSR && a.layout == kUndefined,
                name("rejected appends hand their staging back and change no layout"));
      env.check(up.getSubmitState().isValid() && sameState(up.getSubmitState(), flushed),
                name("rejected appends leave no pending work"));
    }

    // a batch held back by the COPY queue: nothing to drain until it completed
    env.copyQueue.queue->Wait(gate.Get(), 1);
    const std::vector<uint8_t> aData = randomBytes(rng, ma.regionSize({33, 17, 1}) * 2);
    ma.write(0, 0, {}, {33, 17, 1}, aData.data());
    ma.write(0, 1, {}, {33, 17, 1}, aData.data() + aData.size() / 2);
    SemaphoreState outImage, outBuffer;
    bool appended = iface.appendImageSub(a, {}, {33, 17, 1}, {0, 0, 2}, aData.size(), aData.data(), kSR, &outImage) == S_OK;
    appended = appended && iface.appendBuffer(dev, 4096, 8192, bufData.data() + 4096, &outBuffer) == S_OK;
    env.check(appended && a.layout == kSR, name("Image::layout is set to newLayout when the upload is appended"));
    env.check(up.flushPending(&flushed) == S_OK && !flushed.testSignaled() && up.hasOwnershipBarriers()
                  && up.pendingTransitions() == 1,
              name("a gated batch is submitted and its transition waits for the drain"));
    SemaphoreState              st;
    ID3D12GraphicsCommandList7* cmd = d.begin(st);
    up.cmdDrainOwnershipBarriers(cmd);
    d.submit(cmd, st);
    env.check(up.pendingTransitions() == 1 && up.hasOwnershipBarriers(),
              name("cmdDrainOwnershipBarriers records nothing for a batch that did not complete"));
    gate->Signal(1);
    std::vector<SubCheck> ca;
    cmd = d.begin(st);
    recordBufferReadback(cmd, dev, 0, rb, 0, 12288);  // ordered by the GPU waits on the returned states
    const SemaphoreState waits[] = {outImage, outBuffer};
    flushed.wait(~0ull);
    up.cmdDrainOwnershipBarriers(cmd);
    env.check(up.pendingTransitions() == 0 && !up.hasOwnershipBarriers(),
              name("cmdDrainOwnershipBarriers drains a completed batch; hasOwnershipBarriers is false afterwards"));
    recordImageReadback(cmd, a, rb, 16384, ca);
    bool     ran  = d.submit(cmd, st, waits);
    uint64_t hash = hashBytes(rb.mapping, 12288);
    env.check(ran && memcmp(rb.mapping, bufData.data(), 12288) == 0,
              name("buffer uploads read back on the DIRECT queue after a GPU wait"));
    env.check(compareImageReadback(rb, ma, ca, &hash), name("a two-layer image upload reads back after the drain"));

    // a re-upload before the drain moves the transition to the newer batch
    std::vector<uint8_t> top = randomBytes(rng, mb.regionSize({16, 8, 1}));
    mb.write(0, 0, {}, {16, 8, 1}, top.data());
    iface.appendImageSub(b, {}, {16, 8, 1}, {}, top.size(), top.data(), kSR);
    SemaphoreState first;
    up.flushPending(&first);
    std::vector<uint8_t> bottom = randomBytes(rng, mb.regionSize({16, 8, 1}));
    mb.write(0, 0, {0, 8, 0}, {16, 8, 1}, bottom.data());
    appended = iface.appendImageSub(b, {0, 8, 0}, {16, 8, 1}, {}, bottom.size(), bottom.data()) == S_OK;  // UNDEFINED
    for(uint32_t mip = 1; mip < b.mipLevels; mip++)
    {
      const std::vector<uint8_t> data = randomBytes(rng, mb.regionSize(mb.fullExtent(mip)));
      mb.write(mip, 0, {}, mb.fullExtent(mip), data.data());
      appended = appended && iface.appendImageSub(b, {}, mb.fullExtent(mip), {mip, 0, 1}, data.size(), data.data()) == S_OK;
    }
    SemaphoreState second;
    up.flushPending(&second);
    env.check(appended && up.pendingTransitions() == 1 && sameState(up.transitionState(b), second) && b.layout == kSR,
              name("a re-upload before the drain moves the transition to the newer batch (UNDEFINED keeps SHADER_RESOURCE)"));

    // an invalid re-upload before the drain keeps the original transition
    std::vector<uint8_t> cData = randomBytes(rng, 13 * 7);
    mc.write(0, 0, {}, {13, 7, 1}, cData.data());
    iface.appendImageSub(c, {}, {13, 7, 1}, {}, cData.size(), cData.data(), kSR);
    SemaphoreState third;
    up.flushPending(&third);
    {
      ExpectedErrors quiet;
      env.check(iface.appendImageSub(c, {10, 0, 0}, {4, 4, 1}, {}, 16, cData.data(), kSR) == E_INVALIDARG,
                name("a re-upload with an invalid region before the drain is rejected"));
      env.check(up.pendingTransitions() == 2 && sameState(up.transitionState(c), third) && c.layout == kSR,
                name("the rejected re-upload leaves the original transition to be drained"));
      iface.acquireMapping(512, space, handle);
      nvdx12::UploaderInterface::MappedImageSubs bad{{8, 0, 0}, {8, 4, 1}, {}, space};
      const nvdx12::UploaderInterface::MappingHandle acquired = handle;
      env.check(iface.appendImageSubMappings(c, 1, &bad, handle, true, kSR) == E_INVALIDARG && handle == acquired,
                name("appendImageSubMappings with an invalid region is rejected; the handle is left as it was"));
      env.check(iface.appendImageSubMappings(c, 1, &bad, handle, false, kSR) == E_INVALIDARG && handle == acquired,
                name("a rejected appendImageSubMappings without commit does not tag the handle as used"));
      iface.releaseMapping(handle);
      env.check(!handle, name("a handle a rejected appendImageSubMappings left in place can be released"));
      env.check(up.pendingTransitions() == 2 && sameState(up.transitionState(c), third) && c.layout == kSR,
                name("the rejected mapping re-upload leaves the original transition to be drained"));
      // one valid and one invalid sub: nothing is appended, the transition stays in place
      iface.acquireMapping(512, space, handle);
      const nvdx12::UploaderInterface::MappedImageSubs mixed[2] = {{{}, {1, 1, 1}, {}, space}, {{8, 0, 0}, {8, 4, 1}, {}, space}};
      env.check(iface.appendImageSubMappings(c, 2, mixed, handle, true, kSR) == E_INVALIDARG && handle,
                name("appendImageSubMappings with one valid and one invalid sub is rejected as a whole"));
      iface.releaseMapping(handle);
      env.check(up.pendingTransitions() == 2 && sameState(up.transitionState(c), third) && c.layout == kSR,
                name("the rejected mixed re-upload leaves the original transition to be drained"));
    }
    up.waitForCompletion();
    std::vector<SubCheck> cb, cc;
    ran = [&] {
      cmd = d.begin(st);
      up.cmdDrainOwnershipBarriers(cmd);
      env.check(up.pendingTransitions() == 0, name("one drain records exactly the two pending transitions"));
      const uint64_t used = recordImageReadback(cmd, b, rb, 0, cb);
      recordImageReadback(cmd, c, rb, used, cc);
      return d.submit(cmd, st);
    }();
    env.check(ran && compareImageReadback(rb, mb, cb, &hash), name("BC7 image uploaded over two batches reads back texel-exact"));
    env.check(compareImageReadback(rb, mc, cc, &hash), name("R8 image (unaligned rows) reads back after the invalid re-upload"));

    // an image in use on the target queue must go back to COMMON first
    {
      ExpectedErrors quiet;
      env.check(iface.appendImageSub(c, {}, {4, 4, 1}, {}, 16, cData.data(), kSR) == E_INVALIDARG,
                name("re-uploading an image whose transition was drained is rejected"));
    }
    cmd = d.begin(st);
    nvdx12::cmdImageBarrier(cmd, c, kCommon);
    d.submit(cmd, st);
    std::vector<uint8_t> patch = randomBytes(rng, 16);
    mc.write(0, 0, {4, 2, 0}, {4, 4, 1}, patch.data());
    env.check(iface.appendImageSub(c, {4, 2, 0}, {4, 4, 1}, {}, 16, patch.data()) == S_OK && c.layout == kCommon
                  && !up.hasOwnershipBarriers(),
              name("an image back in COMMON uploads again; newLayout UNDEFINED keeps COMMON, nothing to drain"));

    // mappings
    env.check(iface.acquireMapping(1000, space, handle) == S_OK && handle && space.range == 1000 && space.mapping
                  && space.offset % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT == 0,
              name("acquireMapping returns a valid handle and a 512-byte aligned mapping"));
    const uint32_t withMapping = up.getAllocationCount();
    iface.releaseMapping(handle);
    env.check(!handle && up.getAllocationCount() == withMapping - 1,
              name("releaseMapping frees the staging and invalidates the handle"));
    iface.acquireMapping(3000, space, handle);
    memcpy(space.mapping, bufData.data() + 20000, 3000);
    nvdx12::UploaderInterface::MappedBufferRanges ranges[2] = {{nvdx12::makeBufferRange(dev, 20000, 1000), space},
                                                               {nvdx12::makeBufferRange(dev, 21000, 2000), space}};
    ranges[0].mappingRange.range                            = 1000;
    ranges[1].mappingRange.offset += 1000;
    ranges[1].mappingRange.mapping += 1000;
    ranges[1].mappingRange.range = 2000;
    env.check(iface.appendBufferRangeMappings(1, &ranges[0], handle, false, &out) == S_OK && handle,
              name("appendBufferRangeMappings without commit keeps the handle"));
    env.check(iface.appendBufferRangeMappings(1, &ranges[1], handle, true, &out) == S_OK && !handle,
              name("appendBufferRangeMappings with commit consumes the handle"));
    iface.acquireMapping(500, space, handle);
    memcpy(space.mapping, bufData.data() + 23000, 500);
    iface.appendBufferMapping(dev, 23000, 500, space, handle, false);
    iface.commitMapping(handle);
    env.check(!handle, name("commitMapping consumes the handle"));
    up.flushAndWait();
    env.check(up.getAllocationCount() == 0 && up.getAllocationReport().requestedSize == 0,
              name("committed mappings are freed with their batch (getAllocationCount back to 0)"));
    // a mapping committed after the batch holding its copies was flushed, with nothing appended since
    iface.acquireMapping(256, space, handle);
    memcpy(space.mapping, bufData.data() + 23500, 256);
    iface.appendBufferMapping(dev, 23500, 256, space, handle, false);
    up.flushPending();
    iface.commitMapping(handle);
    up.flushPending();
    up.waitForCompletion();
    up.releaseCompletedAllocations();
    env.check(up.getAllocationCount() == 0 && up.getAllocationReport().requestedSize == 0,
              name("a mapping committed after its copies were flushed is freed once they completed"));
    // a mapping committed without any copy, nothing pending
    iface.acquireMapping(256, space, handle);
    iface.commitMapping(handle);
    up.releaseCompletedAllocations();
    env.check(up.getAllocationCount() == 0, name("a mapping committed with no copy and nothing pending is freed by the next release"));

    // auto flush past flushSize
    up.setFlushSize(4096);
    const uint32_t submits = up.getSubmitCount();
    for(uint32_t i = 0; i < 8; i++)
    {
      iface.appendBuffer(dev, 24000 + i * 1500, 1500, bufData.data() + 24000 + i * 1500);
    }
    env.check(up.getSubmitCount() >= submits + 2, name("appends past flushSize submit on their own"));
    up.flushAndWait();
    up.setFlushSize(1u << 20);

    std::vector<SubCheck> cc2;
    ran = [&] {
      cmd = d.begin(st);
      recordBufferReadback(cmd, dev, 0, rb, 0, 1u << 16);
      recordImageReadback(cmd, c, rb, 1u << 16, cc2);
      return d.submit(cmd, st);
    }();
    // written: [0, 12288) before, [20000, 23500) through mappings, [24000, 36000) auto-flushed
    bool same = ran;
    for(const auto& [lo, hi] : {std::pair<uint32_t, uint32_t>{0, 12288}, {20000, 23500}, {24000, 36000}})
    {
      same = same && memcmp(rb.mapping + lo, bufData.data() + lo, hi - lo) == 0;
      hash = hashBytes(rb.mapping + lo, hi - lo, hash);
    }
    env.check(same, name("mapping and auto-flushed buffer uploads read back byte-exact"));
    env.check(compareImageReadback(rb, mc, cc2, &hash), name("a patch of an image in COMMON reads back texel-exact"));
    env.result("async_uploader.copy_queue", hash);
  }
  up.deinit();
  env.check(up.getAllocationCount() == 0 && up.getSubmitCount() == 0, name("deinit resets the counters"));
  env.alloc.destroyBuffer(dev);
  env.alloc.destroyBuffer(rb);
  env.alloc.destroyImage(a);
  env.alloc.destroyImage(b);
  env.alloc.destroyImage(c);
  env.alloc.destroyImage(sr);
}

//--------------------------------------------------------------------------------------------------
// Synchronous use on the DIRECT queue, submit callback, deinit with outstanding work

void testDirectQueue(const TestEnv& env, Direct& d, std::mt19937_64& rng)
{
  nvdx12::AsyncUploader           up;
  nvdx12::Buffer                  dev, rb;
  nvdx12::Image                   s, u, v;
  uint32_t                        begins = 0, ends = 0, badPayload = 0, badCount = 0;
  nvdx12::AsyncUploader::InitInfo info{.allocator     = &env.alloc,
                                       .transferQueue = env.directQueue.getQueueInfo(),
                                       .targetQueue   = env.directQueue.getQueueInfo(),
                                       .blockSize     = 1u << 20,
                                       .debugName     = "conformance async direct"};
  info.onSubmitCallback = [&](ID3D12GraphicsCommandList7* cmd, uint32_t submitCount, SemaphoreState& sem, bool begin,
                              void* payload) -> void* {
    if(begin)
    {
      badCount += submitCount == begins ? 0 : 1;
      begins++;
      return &begins;
    }
    badPayload += payload == &begins && cmd && sem.isValid() ? 0 : 1;
    ends++;
    return nullptr;
  };
  bool ok = SUCCEEDED(up.init(info)) && createBuffer(env, dev, 1u << 16)
            && createBuffer(env, rb, 1u << 20, nvdx12::MemoryUsage::eHostReadback)
            && createImage(env, s, D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 16, 16, 1, 1, kSR)
            && createImage(env, u, D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_BC1_UNORM, 12, 8, 1, 0)
            && createImage(env, v, D3D12_RESOURCE_DIMENSION_TEXTURE3D, DXGI_FORMAT_R8G8B8A8_UNORM, 5, 4, 3, 1);
  if(env.check(ok, name("DIRECT queue: init and test resources")))
  {
    nvdx12::UploaderInterface& iface = up;
    ImageModel                 ms, mu, mv;
    ms.init(s);
    mu.init(u);
    mv.init(v);
    std::vector<uint8_t> bufData = randomBytes(rng, 1u << 16);
    std::vector<uint8_t> sData   = randomBytes(rng, 16 * 16 * 4);
    ms.write(0, 0, {}, {16, 16, 1}, sData.data());
    bool appended = iface.appendBuffer(dev, 0, bufData.size(), bufData.data()) == S_OK;
    appended      = appended && iface.appendImageSub(s, {}, {16, 16, 1}, {}, sData.size(), sData.data()) == S_OK;
    env.check(appended && s.layout == kSR, name("DIRECT queue: an image in SHADER_RESOURCE is accepted and keeps its layout"));
    for(uint32_t mip = 0; mip < u.mipLevels; mip++)
    {
      const std::vector<uint8_t> data = randomBytes(rng, mu.regionSize(mu.fullExtent(mip)));
      mu.write(mip, 0, {}, mu.fullExtent(mip), data.data());
      appended = appended && iface.appendImageSub(u, {}, mu.fullExtent(mip), {mip, 0, 1}, data.size(), data.data()) == S_OK;
    }
    env.check(appended && u.layout == kCopyDest, name("DIRECT queue: newLayout UNDEFINED on an UNDEFINED image ends in COPY_DEST"));
    std::vector<uint8_t> vData = randomBytes(rng, 5 * 4 * 3 * 4);
    mv.write(0, 0, {}, {5, 4, 3}, vData.data());
    appended = appended
               && iface.appendImageSub(v, {}, {5, 4, 3}, {}, vData.size(), vData.data(), D3D12_BARRIER_LAYOUT_COPY_SOURCE) == S_OK;
    SemaphoreState flushed;
    env.check(appended && up.flushPending(&flushed) == S_OK && !up.hasOwnershipBarriers(),
              name("DIRECT queue: the transitions are recorded with the copies, nothing to drain"));
    env.check(v.layout == D3D12_BARRIER_LAYOUT_COPY_SOURCE, name("DIRECT queue: a 3D image ends in newLayout"));

    std::vector<SubCheck>       cs, cu, cv;
    SemaphoreState              st;
    ID3D12GraphicsCommandList7* cmd = d.begin(st);
    recordBufferReadback(cmd, dev, 0, rb, 0, bufData.size());
    uint64_t offset = bufData.size();
    offset += recordImageReadback(cmd, s, rb, offset, cs);
    offset += recordImageReadback(cmd, u, rb, offset, cu);
    recordImageReadback(cmd, v, rb, offset, cv);
    const bool ran  = d.submit(cmd, st, std::span(&flushed, 1));
    uint64_t   hash = hashBytes(rb.mapping, bufData.size());
    env.check(ran && memcmp(rb.mapping, bufData.data(), bufData.size()) == 0, name("DIRECT queue: buffer upload reads back"));
    bool same = compareImageReadback(rb, ms, cs, &hash);
    same      = compareImageReadback(rb, mu, cu, &hash) && same;
    same      = compareImageReadback(rb, mv, cv, &hash) && same;
    env.check(same, name("DIRECT queue: RGBA8, BC1 (every mip) and 3D uploads read back texel-exact"));
    env.result("async_uploader.direct_queue", hash);

    iface.appendBuffer(dev, 0, 64, bufData.data());
    up.flushAndWait();
    env.check(begins == up.getSubmitCount() && ends == begins && badCount == 0 && badPayload == 0,
              name("onSubmitCallback runs before and after the copies of every submit and passes the payload"));
  }
  up.deinit();

  // deinit with outstanding mappings, a submitted and an unflushed batch
  const uint64_t bytesBefore = env.alloc.allocatedBufferBytes();
  Probe          late;
  if(env.check(SUCCEEDED(late.init(copyQueueInfo(env, "conformance async deinit"))), name("deinit test: init")))
  {
    nvdx12::UploaderInterface&               iface = late;
    nvdx12::BufferRange                      s1, s2;
    nvdx12::UploaderInterface::MappingHandle h1, h2;
    std::vector<uint8_t>                     data = randomBytes(rng, 4096);
    iface.appendBuffer(dev, 0, 4096, data.data());
    late.flushPending();
    iface.acquireMapping(1024, s1, h1);
    iface.acquireMapping(2048, s2, h2);
    iface.appendBufferMapping(dev, 4096, 2048, s2, h2, false);  // used, never committed
    iface.appendBuffer(dev, 8192, 4096, data.data());           // never flushed
    env.check(late.getAllocationCount() == 4 && env.alloc.allocatedBufferBytes() > bytesBefore,
              name("deinit test: outstanding mappings and batches hold staging"));
  }
  late.deinit();
  env.check(env.alloc.allocatedBufferBytes() == bytesBefore,
            name("deinit with outstanding mappings and batches frees every staging block"));
  env.directQueue.waitIdle();

  env.alloc.destroyBuffer(dev);
  env.alloc.destroyBuffer(rb);
  env.alloc.destroyImage(s);
  env.alloc.destroyImage(u);
  env.alloc.destroyImage(v);
}

//--------------------------------------------------------------------------------------------------
// Producer threads

struct Producers
{
  static constexpr uint32_t kThreads = 4;

  const TestEnv&  env;
  Direct&         d;
  std::mt19937_64 rng;
  const bool      copyMode;
  Probe           up;

  nvdx12::Buffer                    buffer;
  std::vector<uint8_t>              bufModel;
  uint64_t                          slice{};
  std::vector<nvdx12::Image>        images;  // one per thread
  std::vector<ImageModel>           models;
  std::vector<D3D12_BARRIER_LAYOUT> lastExplicit;  // per image, this round
  std::vector<D3D12_BARRIER_LAYOUT> roundStart;    // per image
  std::vector<SemaphoreState>       lastStates;    // per thread
  nvdx12::Buffer                    readback;

  std::atomic<uint32_t> badAppend{0}, badState{0}, appends{0}, threadFlushes{0};
  uint32_t              badLayout{0}, badDrain{0}, badRelease{0}, badData{0}, rounds{0};

  Producers(const TestEnv& e, Direct& dd, std::mt19937_64 r, bool copy)
      : env(e)
      , d(dd)
      , rng(r)
      , copyMode(copy)
  {
  }

  bool init()
  {
    nvdx12::AsyncUploader::InitInfo info{.allocator     = &env.alloc,
                                         .transferQueue = copyMode ? env.copyQueue : env.directQueue.getQueueInfo(),
                                         .targetQueue   = env.directQueue.getQueueInfo(),
                                         .flushSize     = 256u << 10,
                                         .blockSize     = 8u << 20,
                                         .debugName     = "conformance async producers"};
    bool                            ok = SUCCEEDED(up.init(info)) && createBuffer(env, buffer, 4u << 20);
    bufModel.assign(4u << 20, 0);
    slice                           = bufModel.size() / kThreads;
    const ImageSpec specs[kThreads] = {
        {"rgba8", D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 37, 21, 2},
        {"bc7", D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_BC7_UNORM, 24, 20, 1},
        {"r16_3d", D3D12_RESOURCE_DIMENSION_TEXTURE3D, DXGI_FORMAT_R16_UNORM, 11, 9, 5},
        {"bc1", D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_BC1_UNORM, 20, 12, 2},
    };
    images.reserve(kThreads);
    uint64_t rbSize = bufModel.size();
    for(const ImageSpec& spec : specs)
    {
      images.emplace_back();
      ok = ok && createImage(env, images.back(), spec.dimension, spec.format, spec.width, spec.height, spec.depthOrLayers, 0);
      if(ok)
        rbSize += imageReadbackSize(images.back());
    }
    ok = ok && createBuffer(env, readback, rbSize, nvdx12::MemoryUsage::eHostReadback);
    if(ok)
    {
      models.resize(kThreads);
      for(uint32_t t = 0; t < kThreads; t++)
        models[t].init(images[t]);
      lastExplicit.assign(kThreads, kUndefined);
      roundStart.assign(kThreads, kUndefined);
      lastStates.assign(kThreads, {});
    }
    return ok;
  }

  void deinit()
  {
    up.flushAndWait();
    env.directQueue.waitIdle();
    up.deinit();
    env.alloc.destroyBuffer(buffer);
    env.alloc.destroyBuffer(readback);
    for(nvdx12::Image& image : images)
      env.alloc.destroyImage(image);
  }

  // One producer: `uploads` random appends into its buffer slice and image.
  void produce(uint32_t t, uint64_t seed, uint32_t uploads, bool first)
  {
    std::mt19937_64                            trng(seed);
    nvdx12::UploaderInterface&                 iface = up;
    nvdx12::Image&                             image = images[t];
    ImageModel&                                model = models[t];
    const uint64_t                             base  = slice * t;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;  // written since this thread's last flush
    std::vector<BlockBox>                      boxes;
    uint64_t                                   lastValue = 0;

    auto track = [&](HRESULT hr, const SemaphoreState& out) {
      appends++;
      if(FAILED(hr))
      {
        badAppend++;
        return;
      }
      if(out.isValid())
      {
        // states handed out by one thread are monotonic
        badState += out.getTimelineValue() >= lastValue ? 0 : 1;
        lastValue     = out.getTimelineValue();
        lastStates[t] = out;
      }
    };
    auto flushOwn = [&] {
      up.flushPending();
      threadFlushes++;
      ranges.clear();
      boxes.clear();
    };
    auto layout = [&] {
      static const D3D12_BARRIER_LAYOUT copyLayouts[]   = {kUndefined, kSR};
      static const D3D12_BARRIER_LAYOUT directLayouts[] = {kUndefined, kSR, kCommon, D3D12_BARRIER_LAYOUT_COPY_SOURCE};
      return copyMode ? copyLayouts[trng() % 2] : directLayouts[trng() % 4];
    };
    auto bufferUpload = [&](uint64_t offset, uint64_t size) {
      for(const auto& [lo, hi] : ranges)
      {
        if(offset < hi && lo < offset + size)
        {
          flushOwn();  // copies of one batch are unordered: keep overlapping writes apart
          break;
        }
      }
      ranges.push_back({offset, offset + size});
      std::vector<uint8_t> data = randomBytes(trng, size);
      memcpy(bufModel.data() + offset, data.data(), size);
      SemaphoreState out;
      HRESULT        hr = E_FAIL;
      switch(trng() % 4)
      {
        case 0:
          hr = iface.appendBufferRange(nvdx12::makeBufferRange(buffer, offset, size), data.data(), &out);
          break;
        case 1:
        case 2: {
          nvdx12::BufferRange                      space;
          nvdx12::UploaderInterface::MappingHandle handle;
          hr = iface.acquireMapping(size, space, handle);
          if(FAILED(hr))
            break;
          memcpy(space.mapping, data.data(), size);
          const uint64_t split = size / 2;
          nvdx12::UploaderInterface::MappedBufferRanges r[2] = {{nvdx12::makeBufferRange(buffer, offset, split), space},
                                                                {nvdx12::makeBufferRange(buffer, offset + split, size - split), space}};
          r[0].mappingRange.range = split;
          r[1].mappingRange.offset += split;
          r[1].mappingRange.mapping += split;
          r[1].mappingRange.range = size - split;
          if(trng() % 2)
          {
            hr = iface.appendBufferRangeMappings(2, r, handle, true, &out);
          }
          else
          {
            hr = iface.appendBufferRangeMappings(1, &r[0], handle, false, &out);
            if(SUCCEEDED(hr))
              hr = iface.appendBufferRangeMappings(1, &r[1], handle, false, &out);
            iface.commitMapping(handle);
          }
          break;
        }
        default: {
          // an aborted mapping, then a plain upload
          nvdx12::BufferRange                      space;
          nvdx12::UploaderInterface::MappingHandle handle;
          if(SUCCEEDED(iface.acquireMapping(size, space, handle)))
            iface.releaseMapping(handle);
          hr = iface.appendBuffer(buffer, offset, size, data.data(), &out);
          break;
        }
      }
      track(hr, out);
    };
    auto imageUpload = [&](uint32_t mip, uint32_t layer, uint32_t layers, const nvdx12::Offset3D& offset,
                           const nvdx12::Extent3D& extent) {
      bool clash = false;
      for(uint32_t l = 0; l < layers; l++)
      {
        const BlockBox box = blockBox(model, mip, layer + l, offset, extent);
        clash = clash || std::any_of(boxes.begin(), boxes.end(), [&](const BlockBox& o) { return o.overlaps(box); });
      }
      if(clash)
        flushOwn();
      for(uint32_t l = 0; l < layers; l++)
        boxes.push_back(blockBox(model, mip, layer + l, offset, extent));
      const uint64_t             layerSize = model.regionSize(extent);
      const std::vector<uint8_t> data      = randomBytes(trng, layerSize * layers);
      for(uint32_t l = 0; l < layers; l++)
        model.write(mip, layer + l, offset, extent, data.data() + layerSize * l);
      const D3D12_BARRIER_LAYOUT newLayout = layout();
      if(newLayout != kUndefined)
        lastExplicit[t] = newLayout;
      SemaphoreState out;
      HRESULT        hr = E_FAIL;
      if(trng() % 2)
      {
        hr = iface.appendImageSub(image, offset, extent, {mip, layer, layers}, data.size(), data.data(), newLayout, &out);
      }
      else
      {
        const nvdx12::ImageSubFootprint          fp = nvdx12::makeImageSubFootprint(image.format, extent, layers);
        nvdx12::BufferRange                      space;
        nvdx12::UploaderInterface::MappingHandle handle;
        hr = iface.acquireMapping(fp.size, space, handle);
        if(SUCCEEDED(hr))
        {
          nvdx12::writeImageSubFootprint(fp, space.mapping, data.data(), layers);
          nvdx12::UploaderInterface::MappedImageSubs sub{offset, extent, {mip, layer, layers}, space};
          hr = iface.appendImageSubMappings(image, 1, &sub, handle, true, newLayout, &out);
        }
      }
      track(hr, out);
    };

    if(first)
    {
      // every byte of the slice and every texel of the image
      for(uint64_t offset = base; offset < base + slice;)
      {
        const uint64_t size = std::min<uint64_t>(randRange(trng, 1, 96 * 1024), base + slice - offset);
        bufferUpload(offset, size);
        offset += size;
      }
      for(uint32_t mip = 0; mip < image.mipLevels; mip++)
        imageUpload(mip, 0, image.arrayLayers, {}, model.fullExtent(mip));
    }
    for(uint32_t i = 0; i < uploads; i++)
    {
      if(trng() % 2)
      {
        const uint64_t size   = trng() % 8 == 0 ? randRange(trng, 4097, 128 * 1024) : randRange(trng, 1, 4096);
        const uint64_t offset = base + trng() % (slice - size + 1);
        bufferUpload(offset, size);
      }
      else
      {
        const uint32_t   mip    = randRange(trng, 0, image.mipLevels - 1);
        const uint32_t   layer  = randRange(trng, 0, image.arrayLayers - 1);
        const uint32_t   layers = randRange(trng, 1, image.arrayLayers - layer);
        nvdx12::Offset3D offset;
        nvdx12::Extent3D extent;
        model.randomRegion(trng, mip, offset, extent, 8);
        imageUpload(mip, layer, layers, offset, extent);
      }
    }
  }

  bool round(uint32_t uploads, uint64_t* hash)
  {
    const bool first = rounds++ == 0;
    std::fill(lastExplicit.begin(), lastExplicit.end(), kUndefined);
    std::fill(lastStates.begin(), lastStates.end(), SemaphoreState{});
    uint64_t seeds[kThreads];
    for(uint64_t& s : seeds)
      s = rng();

    std::atomic<uint32_t>    running{kThreads};
    std::vector<std::thread> threads;
    for(uint32_t t = 0; t < kThreads; t++)
    {
      threads.emplace_back([&, t] {
        produce(t, seeds[t], uploads, first);
        running--;
      });
    }
    // the main thread flushes and recycles while the producers append
    while(running.load() != 0)
    {
      up.flushPending();
      up.releaseCompletedAllocations();
      (void)up.getSubmitState();
      std::this_thread::yield();
    }
    for(std::thread& t : threads)
      t.join();

    SemaphoreState flushed;
    up.flushPending(&flushed);

    // buffers: the DIRECT queue waits on the states the producers got back
    std::vector<SemaphoreState> waits;
    for(const SemaphoreState& s : lastStates)
      if(s.isValid())
        waits.push_back(s);
    SemaphoreState              st;
    ID3D12GraphicsCommandList7* cmd = d.begin(st);
    recordBufferReadback(cmd, buffer, 0, readback, 0, bufModel.size());
    const bool submittedBuffer = d.submit(cmd, st, waits, false);

    // images: drained once the host saw the batches complete
    up.waitForCompletion();
    for(uint32_t t = 0; t < kThreads; t++)
    {
      const D3D12_BARRIER_LAYOUT start = roundStart[t] != kUndefined ? roundStart[t] : (copyMode ? kCommon : kCopyDest);
      const D3D12_BARRIER_LAYOUT expect = lastExplicit[t] != kUndefined ? lastExplicit[t] : start;
      badLayout += images[t].layout == expect ? 0 : 1;
    }
    std::vector<std::vector<SubCheck>> checks(kThreads);
    cmd = d.begin(st);
    up.cmdDrainOwnershipBarriers(cmd);
    badDrain += up.hasOwnershipBarriers() || up.pendingTransitions() != 0 ? 1 : 0;
    uint64_t offset = bufModel.size();
    for(uint32_t t = 0; t < kThreads; t++)
    {
      offset += recordImageReadback(cmd, images[t], readback, offset, checks[t]);
      if(copyMode)
        nvdx12::cmdImageBarrier(cmd, images[t], kCommon);  // back to COMMON for the next round's COPY queue uploads
      roundStart[t] = images[t].layout;
    }
    const bool ran = d.submit(cmd, st) && submittedBuffer;

    up.releaseCompletedAllocations();
    badRelease += up.getAllocationCount() == 0 && up.getAllocationReport().requestedSize == 0 ? 0 : 1;

    bool same = ran && memcmp(readback.mapping, bufModel.data(), bufModel.size()) == 0;
    if(hash)
      *hash = hashBytes(readback.mapping, bufModel.size(), *hash);
    for(uint32_t t = 0; t < kThreads; t++)
      same = compareImageReadback(readback, models[t], checks[t], hash) && same;
    badData += same ? 0 : 1;
    return same;
  }
};

void testProducers(const TestEnv& env, Direct& d, std::mt19937_64& rng, bool copyMode)
{
  const std::string mode = copyMode ? "COPY queue" : "DIRECT queue";
  Producers         p(env, d, std::mt19937_64(rng()), copyMode);
  if(env.check(p.init(), name(mode + " producers: resources")))
  {
    const auto start = std::chrono::steady_clock::now();
    uint64_t   hash  = hashBytes(nullptr, 0);
    p.round(100, &hash);
    env.check(p.round(150, &hash), name(mode + " producers: concurrent uploads of 4 threads read back exact"));
    env.result(std::string("async_uploader.producers.") + (copyMode ? "copy" : "direct"), hash);
    uint32_t extra = 0;
    if(env.stress)
    {
      extra = (copyMode ? (env.warp ? 100 : 300) : 40) * env.iterations;
      for(uint32_t r = 0; r < extra; r++)
        p.round(400, nullptr);
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    printf("async_uploader %s: %u rounds, %u appends, %u submits, %u thread flushes, %.1f s\n", mode.c_str(), p.rounds,
           p.appends.load(), p.up.getSubmitCount(), p.threadFlushes.load(), seconds);
    const std::string n = mode + (env.stress ? " stress: " : " producers: ");
    env.check(p.badAppend == 0, name(n + "every append succeeded (" + std::to_string(p.badAppend.load()) + " failed)"));
    env.check(p.badState == 0, name(n + "states returned to a thread are monotonic (" + std::to_string(p.badState.load()) + " off)"));
    env.check(p.badLayout == 0, name(n + "tracked layouts follow newLayout (" + std::to_string(p.badLayout) + " off)"));
    env.check(p.badDrain == 0,
              name(n + "one drain after completion leaves no ownership barrier (" + std::to_string(p.badDrain) + " off)"));
    env.check(p.badRelease == 0, name(n + "all staging is released after each round (" + std::to_string(p.badRelease) + " off)"));
    env.check(p.badData == 0, name(n + "every round reads back exact (" + std::to_string(p.badData) + " rounds off)"));
  }
  p.deinit();
}

}  // namespace

void runAsyncUploaderSuite(const TestEnv& env)
{
  std::mt19937_64 rng = env.rng("async_uploader");
  Direct          d(env);
  if(!env.check(d.init(), name("direct command pools")))
  {
    return;
  }
  testCopyQueue(env, d, rng);
  testDirectQueue(env, d, rng);
  testProducers(env, d, rng, true);
  testProducers(env, d, rng, false);
  d.deinit();
}
