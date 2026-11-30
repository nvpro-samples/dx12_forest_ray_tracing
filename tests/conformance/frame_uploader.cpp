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

// FrameUploader: interface contracts (mappings, frame index, states, stats,
// error codes, layouts), staging retired once the frame's state is signaled,
// and many frames in flight with random buffer and image uploads that wrap
// the circular staging blocks, each frame read back on the GPU right after
// its copies and compared once the frame completed.

#include "upload_test_util.hpp"

#include <chrono>
#include <cstdio>

#include <nvdx12/frame_uploader.hpp>
#include <nvdx12/semaphore.hpp>

namespace {

using namespace uptest;
using nvdx12::SemaphoreState;

constexpr D3D12_BARRIER_LAYOUT kUndefined = D3D12_BARRIER_LAYOUT_UNDEFINED;
constexpr D3D12_BARRIER_LAYOUT kSR        = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
constexpr D3D12_BARRIER_LAYOUT kCopyDest  = D3D12_BARRIER_LAYOUT_COPY_DEST;

std::string name(const std::string& text)
{
  return "frame_uploader: " + text;
}

bool sameState(const SemaphoreState& a, const SemaphoreState& b)
{
  return a.getSemaphore() == b.getSemaphore() && a.getTimelineValue() == b.getTimelineValue();
}

// Access to the internals the contracts talk about.
struct Probe : nvdx12::FrameUploader
{
  size_t   stagingAllocations() const { return m_stagingAllocations.size(); }
  uint64_t requestedBytes() const { return m_bufferCircularAllocator.getReport().requestedSize; }
  bool     batchEmpty() const { return m_batch.isAppendedEmpty(); }
  uint32_t frameIndex() const { return m_frameIndex; }
};

uint32_t handleFrameIndex(const nvdx12::UploaderInterface::MappingHandle& handle)
{
  return uint32_t(handle.value >> 32);
}

// Region readback of an image region (all its layers) into `readback` at `offset`.
struct RegionCheck
{
  uint64_t             offset{};
  uint64_t             rowSize{};
  uint32_t             rowPitch{};
  uint32_t             rows{};  // rows of blocks * depth * layers (layers 512-aligned apart)
  uint32_t             rowsPerLayer{};
  uint64_t             layerPitch{};
  std::vector<uint8_t> expected;  // tightly packed
};

uint64_t recordRegionReadback(ID3D12GraphicsCommandList7* cmd,
                              nvdx12::Image&              image,
                              const nvdx12::Buffer&       readback,
                              uint64_t                    offset,
                              const nvdx12::Offset3D&     origin,
                              const nvdx12::Extent3D&     extent,
                              uint32_t                    mip,
                              uint32_t                    layer,
                              uint32_t                    layers,
                              std::vector<uint8_t>&&      expected,
                              std::vector<RegionCheck>&   checks)
{
  nvdx12::cmdImageBarrier(cmd, image, D3D12_BARRIER_LAYOUT_COPY_SOURCE);
  offset                             = alignUp(offset, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
  const nvdx12::ImageSubFootprint fp = nvdx12::makeImageSubFootprint(image.format, extent, layers);
  for(uint32_t l = 0; l < layers; l++)
  {
    D3D12_TEXTURE_COPY_LOCATION dst{};
    dst.pResource       = readback.buffer.Get();
    dst.Type            = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dst.PlacedFootprint = {offset + fp.layerPitch * l, fp.footprint};
    D3D12_TEXTURE_COPY_LOCATION src{};
    src.pResource        = image.image.Get();
    src.Type             = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    src.SubresourceIndex = image.subresourceIndex(mip, layer + l);
    // whole blocks: a block-compressed box covers the block-rounded (physical) mip size
    const D3D12_BOX box{UINT(origin.x),
                        UINT(origin.y),
                        UINT(origin.z),
                        UINT(origin.x) + fp.footprint.Width,
                        UINT(origin.y) + fp.footprint.Height,
                        UINT(origin.z) + extent.depth};
    cmd->CopyTextureRegion(&dst, 0, 0, 0, &src, &box);
  }
  RegionCheck check;
  check.offset       = offset;
  check.rowSize      = fp.rowSize;
  check.rowPitch     = fp.footprint.RowPitch;
  check.rowsPerLayer = fp.rowCount * extent.depth;
  check.rows         = check.rowsPerLayer * layers;
  check.layerPitch   = fp.layerPitch;
  check.expected     = std::move(expected);
  checks.push_back(std::move(check));
  return offset + fp.size;
}

bool compareRegions(const nvdx12::Buffer& readback, const std::vector<RegionCheck>& checks, uint64_t& hash)
{
  bool ok = true;
  for(const RegionCheck& c : checks)
  {
    for(uint32_t r = 0; r < c.rows; r++)
    {
      const uint32_t layer = r / c.rowsPerLayer;
      const uint32_t row   = r % c.rowsPerLayer;
      const uint8_t* got   = readback.mapping + c.offset + c.layerPitch * layer + uint64_t(row) * c.rowPitch;
      ok                   = ok && memcmp(got, c.expected.data() + uint64_t(r) * c.rowSize, c.rowSize) == 0;
      hash                 = hashBytes(got, c.rowSize, hash);
    }
  }
  return ok;
}

//--------------------------------------------------------------------------------------------------
// Contracts

void testContracts(const TestEnv& env, Direct& d, std::mt19937_64& rng)
{
  Probe               up;
  nvdx12::Buffer      dev, rb;
  nvdx12::Image       array, bc, fresh;
  ComPtr<ID3D12Fence> gate;
  bool ok = SUCCEEDED(up.init({.allocator = &env.alloc, .blockSize = 64 * 1024, .debugName = "conformance frame uploader"}))
            && createBuffer(env, dev, 1u << 16) && createBuffer(env, rb, 1u << 20, nvdx12::MemoryUsage::eHostReadback)
            && createImage(env, array, D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 29, 13, 2, 1)
            && createImage(env, bc, D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_BC7_UNORM, 12, 8, 1, 0)
            && createImage(env, fresh, D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8_UNORM, 7, 5, 1, 1)
            && SUCCEEDED(nvdx12::createTimelineSemaphore(env.ctx.getDevice(), 0, gate));
  if(env.check(ok, name("init and test resources")))
  {
    nvdx12::UploaderInterface&    iface    = up;
    nvdx12::CmdUploaderInterface& cmdIface = up;
    ImageModel                    ma, mb, mf;
    ma.init(array);
    mb.init(bc);
    mf.init(fresh);
    env.check(up.stagingAllocations() == 0 && up.requestedBytes() == 0 && up.frameIndex() == 0,
              name("a fresh uploader holds no staging"));

    // mappings and frame index
    nvdx12::BufferRange                      space;
    nvdx12::UploaderInterface::MappingHandle handle;
    env.check(iface.acquireMapping(0, space, handle) == S_OK && !handle && !space.buffer,
              name("acquireMapping of 0 bytes returns S_OK and an invalid handle"));
    iface.releaseMapping(handle);
    iface.commitMapping(handle);
    SemaphoreState frame1 = env.directQueue.createNextFixedSemaphoreState();
    up.updateFrameSemaphoreState(frame1);
    env.check(iface.acquireMapping(100, space, handle) == S_OK && handle && space.mapping && space.range == 100
                  && space.offset % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT == 0,
              name("acquireMapping returns a 512-byte aligned mapping (offset " + std::to_string(space.offset) + ")"));
    env.check(handleFrameIndex(handle) == 1 && up.frameIndex() == 1, name("the mapping handle carries the frame index (1)"));
    iface.releaseMapping(handle);
    env.check(!handle, name("releaseMapping invalidates the handle"));
    env.check(up.stagingAllocations() == 1, name("released mappings keep their staging until the frame retires (FIFO)"));

    // error codes
    SemaphoreState out = frame1;
    env.check(iface.appendBufferRange(nvdx12::makeBufferRange(dev, 0, 0), nullptr, &out) == S_OK && !out.isValid(),
              name("appendBufferRange of 0 bytes returns S_OK and an invalid state"));
    out = frame1;
    env.check(iface.appendImageSub(array, {}, {4, 4, 1}, {}, 0, nullptr, kSR, &out) == S_OK && !out.isValid(),
              name("appendImageSub of 0 bytes returns S_OK and an invalid state"));
    const std::vector<uint8_t> big = randomBytes(rng, 64 * 1024 + 16);
    {
      ExpectedErrors quiet;
#ifdef NDEBUG
      // a precondition that Debug builds assert in BufferCircularAllocator::subAllocate
      env.check(FAILED(iface.appendBufferRange(nvdx12::makeBufferRange(dev, 0, big.size()), big.data(), &out)) && up.batchEmpty(),
                name("an upload larger than blockSize fails and appends nothing"));
#else
      env.skip(name("an upload larger than blockSize fails and appends nothing"), "asserted in Debug builds");
#endif
      const size_t allocations = up.stagingAllocations();
      env.check(iface.appendImageSub(array, {28, 0, 0}, {2, 4, 1}, {}, 32, big.data(), kSR) == E_INVALIDARG,
                name("appendImageSub outside the mip -> E_INVALIDARG"));
      env.check(iface.appendImageSub(array, {}, {4, 4, 1}, {0, 1, 2}, 128, big.data(), kSR) == E_INVALIDARG,
                name("appendImageSub with layers past arrayLayers -> E_INVALIDARG"));
      env.check(iface.appendImageSub(array, {}, {4, 4, 1}, {0, 0, 2}, 127, big.data(), kSR) == E_INVALIDARG,
                name("appendImageSub with too little data -> E_INVALIDARG"));
      env.check(iface.appendImageSub(bc, {8, 0, 0}, {4, 4, 1}, {1, 0, 1}, 16, big.data(), kSR) == E_INVALIDARG,
                name("BC7 region past the 6x4 mip 1 -> E_INVALIDARG"));
      env.check(iface.appendImageSub(bc, {2, 0, 0}, {4, 4, 1}, {0, 0, 1}, 16, big.data(), kSR) == E_INVALIDARG,
                name("BC7 offset not block aligned -> E_INVALIDARG"));
      env.check(up.stagingAllocations() == allocations && up.batchEmpty() && array.layout == kUndefined,
                name("invalid image appends take no staging and leave the layout"));
      // one valid and one invalid sub: nothing is appended and the handle stays usable
      iface.acquireMapping(512, space, handle);
      const nvdx12::UploaderInterface::MappedImageSubs mixed[2] = {{{}, {1, 1, 1}, {0, 0, 1}, space},
                                                                   {{28, 0, 0}, {4, 4, 1}, {0, 0, 1}, space}};
      env.check(iface.appendImageSubMappings(array, 2, mixed, handle, true, kSR) == E_INVALIDARG && up.batchEmpty()
                    && handle && array.layout == kUndefined,
                name("appendImageSubMappings with one invalid sub appends nothing and keeps the handle"));
      iface.releaseMapping(handle);
    }

    // a frame of uploads through every entry point
    std::vector<uint8_t> bufData = randomBytes(rng, 1u << 16);
    bool appended = iface.appendBufferRange(nvdx12::makeBufferRange(dev, 0, 20000), bufData.data(), &out) == S_OK
                    && sameState(out, frame1);
    appended      = appended && iface.acquireMapping(30000, space, handle) == S_OK;
    memcpy(space.mapping, bufData.data() + 20000, 30000);
    nvdx12::UploaderInterface::MappedBufferRanges ranges[2] = {{nvdx12::makeBufferRange(dev, 20000, 10000), space},
                                                               {nvdx12::makeBufferRange(dev, 30000, 20000), space}};
    ranges[0].mappingRange.range                            = 10000;
    ranges[1].mappingRange.offset += 10000;
    ranges[1].mappingRange.range = 20000;
    appended = appended && iface.appendBufferRangeMappings(1, &ranges[0], handle, false, &out) == S_OK && handle;
    appended = appended && iface.appendBufferRangeMappings(1, &ranges[1], handle, false, &out) == S_OK && handle;
    iface.commitMapping(handle);
    appended = appended && !handle;
    appended = appended && iface.appendBuffer(dev, 50000, 15536, bufData.data() + 50000) == S_OK;
    // image: both layers of the array (rows not 256-aligned), BC7 every mip through a mapping, an UNDEFINED newLayout
    const std::vector<uint8_t> arrayData = randomBytes(rng, ma.regionSize({29, 13, 1}) * 2);
    ma.write(0, 0, {}, {29, 13, 1}, arrayData.data());
    ma.write(0, 1, {}, {29, 13, 1}, arrayData.data() + arrayData.size() / 2);
    appended = appended
               && iface.appendImageSub(array, {}, {29, 13, 1}, {0, 0, 2}, arrayData.size(), arrayData.data(), kSR, &out) == S_OK;
    env.check(array.layout == kSR, name("FrameUploader tracks the final layout when the upload is appended"));
    uint64_t mipBytes = 0;
    for(uint32_t mip = 0; mip < bc.mipLevels; mip++)
    {
      mipBytes += alignUp(nvdx12::makeImageSubFootprint(bc.format, mb.fullExtent(mip)).size, 512);
    }
    appended = appended && iface.acquireMapping(mipBytes, space, handle) == S_OK;
    std::vector<nvdx12::UploaderInterface::MappedImageSubs> subs;
    uint64_t                                                at = 0;
    for(uint32_t mip = 0; mip < bc.mipLevels; mip++)
    {
      const nvdx12::Extent3D          extent = mb.fullExtent(mip);
      const nvdx12::ImageSubFootprint fp     = nvdx12::makeImageSubFootprint(bc.format, extent);
      const std::vector<uint8_t>      data   = randomBytes(rng, fp.tightSize);
      mb.write(mip, 0, {}, extent, data.data());
      nvdx12::writeImageSubFootprint(fp, space.mapping + at, data.data());
      nvdx12::BufferRange sub = space;
      sub.offset += at;
      sub.mapping += at;
      sub.range = fp.size;
      subs.push_back({{}, extent, {mip, 0, 1}, sub});
      at += alignUp(fp.size, 512);
    }
    appended = appended && iface.appendImageSubMappings(bc, subs.size(), subs.data(), handle, true, kSR, &out) == S_OK && !handle;
    const std::vector<uint8_t> freshData = randomBytes(rng, 7 * 5);
    mf.write(0, 0, {}, {7, 5, 1}, freshData.data());
    appended = appended && iface.appendImage(fresh, freshData.size(), freshData.data()) == S_OK;
    env.check(appended && sameState(out, frame1), name("buffer, mapping and image appends report the frame state"));
    env.check(fresh.layout == kCopyDest, name("newLayout UNDEFINED on an UNDEFINED image ends in COPY_DEST"));

    // record, keep the frame from completing, check the staging is held, then let it complete
    const size_t                allocations = up.stagingAllocations();
    SemaphoreState              submitState;
    ID3D12GraphicsCommandList7* cmd = d.begin(submitState);
    env.check(sameState(submitState, frame1), name("the frame state is the submit's state"));
    cmdIface.cmdUploadAppended(cmd);
    const size_t expectCopies = 4 + 2 + bc.mipLevels + 1;
    env.check(up.getStats().copyCount == expectCopies && up.batchEmpty(),
              name("getStats counts the copies of the last cmdUploadAppended (" + std::to_string(up.getStats().copyCount) + ")"));
    copyToCopyBarrier(cmd);
    recordBufferReadback(cmd, dev, 0, rb, 0, 1u << 16);
    std::vector<SubCheck> ca, cb, cf;
    uint64_t              offset = 1u << 16;
    offset += recordImageReadback(cmd, array, rb, offset, ca);
    offset += recordImageReadback(cmd, bc, rb, offset, cb);
    recordImageReadback(cmd, fresh, rb, offset, cf);
    const SemaphoreState gateState = SemaphoreState::makeFixed(gate, 1);
    const bool           ran       = d.submit(cmd, submitState, std::span(&gateState, 1), false);
    up.releaseCompletedAllocations();
    env.check(up.stagingAllocations() == allocations && up.requestedBytes() != 0,
              name("releaseCompletedAllocations keeps the staging of an unsignaled frame"));
    gate->Signal(1);
    if(ran)  // a failed submit signals nothing to wait for
      submitState.wait(~0ull);
    up.releaseCompletedAllocations();
    env.check(up.stagingAllocations() == 0 && up.requestedBytes() == 0,
              name("the frame's staging is freed once its state is signaled"));
    uint64_t hash = hashBytes(rb.mapping, 1u << 16);
    env.check(ran && memcmp(rb.mapping, bufData.data(), 1u << 16) == 0, name("buffer uploads read back byte-exact"));
    bool same = compareImageReadback(rb, ma, ca, &hash);
    same      = compareImageReadback(rb, mb, cb, &hash) && same;
    same      = compareImageReadback(rb, mf, cf, &hash) && same;
    env.check(same, name("image uploads (two layers, BC7 every mip through a mapping, R8) read back texel-exact"));
    env.result("frame_uploader.contracts", hash);

    // empty frame
    SemaphoreState frame2 = env.directQueue.createNextFixedSemaphoreState();
    up.updateFrameSemaphoreState(frame2);
    iface.acquireMapping(16, space, handle);
    env.check(handleFrameIndex(handle) == 2, name("the next frame's handles carry frame index 2"));
    iface.releaseMapping(handle);
    cmd = d.begin(submitState);
    cmdIface.cmdUploadAppended(cmd);
    env.check(up.getStats().copyCount == 0 && up.getStats().copyBytes == 0, name("an empty cmdUploadAppended resets the stats"));
    // UNDEFINED keeps the prior layout (COPY_SOURCE after the readback)
    const std::vector<uint8_t> patch = randomBytes(rng, 16);
    ma.write(0, 1, {4, 4, 0}, {2, 2, 1}, patch.data());
    iface.appendImageSub(array, {4, 4, 0}, {2, 2, 1}, {0, 1, 1}, patch.size(), patch.data());
    env.check(array.layout == D3D12_BARRIER_LAYOUT_COPY_SOURCE, name("newLayout UNDEFINED keeps the image's layout"));
    cmdIface.cmdUploadAppended(cmd);
    recordImageReadback(cmd, array, rb, 0, ca);
    d.submit(cmd, submitState);
    hash = hashBytes(nullptr, 0);
    env.check(compareImageReadback(rb, ma, ca, &hash), name("a patch in COPY_SOURCE reads back texel-exact"));

    // forceAll frees whatever is held
    SemaphoreState frame3 = env.directQueue.createNextFixedSemaphoreState();
    up.updateFrameSemaphoreState(frame3);
    iface.appendBuffer(dev, 0, 256, bufData.data());
    cmd = d.begin(submitState);
    cmdIface.cmdUploadAppended(cmd);
    d.pools.releaseCommandBuffer(cmd);  // never submitted
    up.releaseCompletedAllocations();
    const bool held = up.stagingAllocations() == 1;
    up.releaseCompletedAllocations(true);
    env.check(held && up.stagingAllocations() == 0 && up.requestedBytes() == 0,
              name("releaseCompletedAllocations(true) frees everything"));
  }
  up.deinit();
  env.alloc.destroyBuffer(dev);
  env.alloc.destroyBuffer(rb);
  env.alloc.destroyImage(array);
  env.alloc.destroyImage(bc);
  env.alloc.destroyImage(fresh);
}

//--------------------------------------------------------------------------------------------------
// Frames in flight

struct Frames
{
  static constexpr uint32_t kInFlight = 3;

  const TestEnv&  env;
  Direct&         d;
  std::mt19937_64 rng;
  Probe           up;

  std::vector<nvdx12::Buffer> buffers;
  std::vector<nvdx12::Image>  images;
  std::vector<ImageModel>     models;

  struct Slot
  {
    nvdx12::Buffer                                         readback;
    std::vector<RegionCheck>                               checks;
    std::vector<std::pair<uint64_t, std::vector<uint8_t>>> bufferChecks;
    SemaphoreState                                         state;
    uint32_t                                               allocations{};
  };
  Slot slots[kInFlight];

  uint32_t frames{0}, badSubmit{0}, badAppend{0}, badState{0}, badLayout{0}, badStats{0}, badHandle{0}, badRetire{0}, badData{0};
  uint64_t hash = hashBytes(nullptr, 0);

  Frames(const TestEnv& e, Direct& dd, std::mt19937_64 r)
      : env(e)
      , d(dd)
      , rng(r)
  {
  }

  bool init()
  {
    bool ok = SUCCEEDED(up.init({.allocator = &env.alloc, .blockSize = 256 * 1024, .debugName = "conformance frames"}));
    for(uint64_t size : {1u << 20, 64u << 10})
    {
      buffers.emplace_back();
      ok = ok && createBuffer(env, buffers.back(), size);
    }
    const ImageSpec specs[] = {
        {"rgba8", D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 61, 33, 3},
        {"bc7", D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_BC7_UNORM, 40, 24, 2},
        {"bc1", D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_BC1_UNORM, 16, 16, 1},
        {"r16_3d", D3D12_RESOURCE_DIMENSION_TEXTURE3D, DXGI_FORMAT_R16_UNORM, 13, 9, 6},
        {"r8", D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8_UNORM, 31, 7, 1},
    };
    images.reserve(std::size(specs));
    for(const ImageSpec& spec : specs)
    {
      images.emplace_back();
      ok = ok && createImage(env, images.back(), spec.dimension, spec.format, spec.width, spec.height, spec.depthOrLayers, 0);
    }
    for(Slot& slot : slots)
    {
      ok = ok && createBuffer(env, slot.readback, 8u << 20, nvdx12::MemoryUsage::eHostReadback);
    }
    if(ok)
    {
      models.resize(images.size());
      for(size_t i = 0; i < images.size(); i++)
      {
        models[i].init(images[i]);
      }
    }
    return ok;
  }

  void deinit()
  {
    env.directQueue.waitIdle();
    up.deinit();
    for(nvdx12::Buffer& b : buffers)
      env.alloc.destroyBuffer(b);
    for(nvdx12::Image& i : images)
      env.alloc.destroyImage(i);
    for(Slot& slot : slots)
      env.alloc.destroyBuffer(slot.readback);
  }

  void retire(Slot& slot)
  {
    if(!slot.state.isValid())
      return;
    slot.state.wait(~0ull);
    bool same = compareRegions(slot.readback, slot.checks, hash);
    for(const auto& [offset, expected] : slot.bufferChecks)
    {
      same = same && memcmp(slot.readback.mapping + offset, expected.data(), expected.size()) == 0;
      hash = hashBytes(slot.readback.mapping + offset, expected.size(), hash);
    }
    badData += same ? 0 : 1;
    slot.checks.clear();
    slot.bufferChecks.clear();
    slot.state = {};
  }

  void frame()
  {
    Slot& slot = slots[frames % kInFlight];
    retire(slot);
    up.releaseCompletedAllocations();
    // allocations still held belong to frames that were in flight
    uint32_t inFlight = 0;
    for(const Slot& s : slots)
    {
      inFlight += s.state.isValid() ? s.allocations : 0;
    }
    badRetire += up.stagingAllocations() <= inFlight ? 0 : 1;

    const SemaphoreState frameState = env.directQueue.createNextFixedSemaphoreState();
    up.updateFrameSemaphoreState(frameState);
    frames++;
    SemaphoreState              submitState;
    ID3D12GraphicsCommandList7* cmd = d.begin(submitState);
    badState += sameState(submitState, frameState) ? 0 : 1;

    nvdx12::UploaderInterface&                              iface = up;
    std::vector<std::vector<std::pair<uint64_t, uint64_t>>> ranges(buffers.size());
    std::vector<std::vector<BlockBox>>                      boxes(images.size());
    std::vector<D3D12_BARRIER_LAYOUT>                       finalLayout(images.size(), kUndefined);
    std::vector<D3D12_BARRIER_LAYOUT>                       before(images.size());
    for(size_t i = 0; i < images.size(); i++)
      before[i] = images[i].layout;
    struct BufferOp
    {
      size_t               buffer;
      uint64_t             offset;
      std::vector<uint8_t> data;
    };
    struct ImageOp
    {
      size_t               image;
      uint32_t             mip, layer, layers;
      nvdx12::Offset3D     offset;
      nvdx12::Extent3D     extent;
      std::vector<uint8_t> data;
    };
    std::vector<BufferOp> bufferOps;
    std::vector<ImageOp>  imageOps;
    size_t                copies      = 0;
    uint32_t              allocations = 0;
    SemaphoreState        out;

    const uint32_t ops = randRange(rng, 1, 14);
    for(uint32_t op = 0; op < ops; op++)
    {
      if(rng() % 2 == 0)
      {
        const size_t   b    = rng() % buffers.size();
        const uint64_t size = (rng() % 4 == 0) ? randRange(rng, 4097, 96 * 1024) : randRange(rng, 1, 4096);
        if(size > buffers[b].bufferSize)
          continue;
        const uint64_t offset = rng() % (buffers[b].bufferSize - size + 1);
        bool           clash  = false;
        for(const auto& [lo, hi] : ranges[b])
          clash = clash || (offset < hi && lo < offset + size);
        if(clash)
          continue;
        ranges[b].push_back({offset, offset + size});
        BufferOp bop{b, offset, randomBytes(rng, size)};
        HRESULT  hr;
        if(rng() % 2 == 0)
        {
          hr = iface.appendBufferRange(nvdx12::makeBufferRange(buffers[b], offset, size), bop.data.data(), &out);
        }
        else
        {
          nvdx12::BufferRange                      space;
          nvdx12::UploaderInterface::MappingHandle handle;
          hr = iface.acquireMapping(size, space, handle);
          if(SUCCEEDED(hr))
          {
            badHandle += handleFrameIndex(handle) == frames ? 0 : 1;
            memcpy(space.mapping, bop.data.data(), size);
            hr = iface.appendBufferMapping(buffers[b], offset, size, space, handle, true, &out);
          }
        }
        badAppend += SUCCEEDED(hr) ? 0 : 1;
        badState += SUCCEEDED(hr) && sameState(out, frameState) ? 0 : 1;
        copies++;
        allocations++;
        bufferOps.push_back(std::move(bop));
      }
      else
      {
        const size_t   i     = rng() % images.size();
        ImageModel&    model = models[i];
        nvdx12::Image& image = images[i];
        ImageOp        iop{i};
        iop.mip    = randRange(rng, 0, image.mipLevels - 1);
        iop.layer  = randRange(rng, 0, image.arrayLayers - 1);
        iop.layers = randRange(rng, 1, image.arrayLayers - iop.layer);
        model.randomRegion(rng, iop.mip, iop.offset, iop.extent, 12);
        bool clash = false;
        for(uint32_t l = 0; l < iop.layers; l++)
        {
          const BlockBox box = blockBox(model, iop.mip, iop.layer + l, iop.offset, iop.extent);
          clash =
              clash || std::any_of(boxes[i].begin(), boxes[i].end(), [&](const BlockBox& o) { return o.overlaps(box); });
        }
        if(clash)
          continue;
        for(uint32_t l = 0; l < iop.layers; l++)
          boxes[i].push_back(blockBox(model, iop.mip, iop.layer + l, iop.offset, iop.extent));
        static const D3D12_BARRIER_LAYOUT layouts[] = {kUndefined, kSR, D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_COPY_SOURCE};
        const D3D12_BARRIER_LAYOUT newLayout = layouts[rng() % 4];
        iop.data                             = randomBytes(rng, model.regionSize(iop.extent) * iop.layers);
        HRESULT hr;
        if(rng() % 2 == 0)
        {
          hr = iface.appendImageSub(image, iop.offset, iop.extent, {iop.mip, iop.layer, iop.layers}, iop.data.size(),
                                    iop.data.data(), newLayout, &out);
        }
        else
        {
          const nvdx12::ImageSubFootprint fp = nvdx12::makeImageSubFootprint(image.format, iop.extent, iop.layers);
          nvdx12::BufferRange             space;
          nvdx12::UploaderInterface::MappingHandle handle;
          hr = iface.acquireMapping(fp.size, space, handle);
          if(SUCCEEDED(hr))
          {
            badHandle += handleFrameIndex(handle) == frames ? 0 : 1;
            nvdx12::writeImageSubFootprint(fp, space.mapping, iop.data.data(), iop.layers);
            nvdx12::UploaderInterface::MappedImageSubs sub{iop.offset, iop.extent, {iop.mip, iop.layer, iop.layers}, space};
            hr = iface.appendImageSubMappings(image, 1, &sub, handle, true, newLayout, &out);
          }
        }
        badAppend += SUCCEEDED(hr) ? 0 : 1;
        badState += SUCCEEDED(hr) && sameState(out, frameState) ? 0 : 1;
        if(newLayout != kUndefined)
          finalLayout[i] = newLayout;
        else if(finalLayout[i] == kUndefined)
          finalLayout[i] = before[i] != kUndefined ? before[i] : kCopyDest;
        copies += iop.layers;
        allocations++;
        imageOps.push_back(std::move(iop));
      }
    }
    for(size_t i = 0; i < images.size(); i++)
    {
      if(finalLayout[i] != kUndefined && images[i].layout != finalLayout[i])
        badLayout++;
    }
    up.cmdUploadAppended(cmd);
    badStats += up.getStats().copyCount == copies ? 0 : 1;

    // read back what this frame wrote, right after its copies
    copyToCopyBarrier(cmd);
    uint64_t offset = 0;
    for(BufferOp& bop : bufferOps)
    {
      recordBufferReadback(cmd, buffers[bop.buffer], bop.offset, slot.readback, offset, bop.data.size());
      slot.bufferChecks.push_back({offset, std::move(bop.data)});
      offset = alignUp(offset + slot.bufferChecks.back().second.size(), 16);
    }
    for(ImageOp& iop : imageOps)
    {
      offset = recordRegionReadback(cmd, images[iop.image], slot.readback, offset, iop.offset, iop.extent, iop.mip,
                                    iop.layer, iop.layers, std::move(iop.data), slot.checks);
    }
    if(d.submit(cmd, submitState, {}, false))
    {
      slot.state       = submitState;
      slot.allocations = allocations;
    }
    else
    {
      badSubmit++;  // a list that does not close is a recording error: nothing to wait for
      slot.checks.clear();
      slot.bufferChecks.clear();
      d.pools.releaseCommandBuffer(cmd);
    }
  }

  void run(uint32_t count)
  {
    for(uint32_t f = 0; f < count; f++)
    {
      frame();
    }
    for(Slot& slot : slots)
    {
      retire(slot);
    }
    up.releaseCompletedAllocations();
    badRetire += up.stagingAllocations() == 0 && up.requestedBytes() == 0 ? 0 : 1;
  }
};

void testFrames(const TestEnv& env, Direct& d, std::mt19937_64& rng, bool stressRun)
{
  Frames f(env, d, std::mt19937_64(rng()));
  if(env.check(f.init(), name("frames: resources")))
  {
    const auto start = std::chrono::steady_clock::now();
    f.run(60);
    env.result("frame_uploader.frames", f.hash);
    if(stressRun)
    {
      f.run((env.warp ? 30000 : 60000) * env.iterations);
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    printf("frame_uploader: %u frames, %.1f s\n", f.frames, seconds);
    const std::string n = stressRun ? "stress: " : "frames: ";
    env.check(f.badSubmit == 0,
              name(n + "every frame's command list closes and submits (" + std::to_string(f.badSubmit) + " failed)"));
    env.check(f.badAppend == 0, name(n + "every append succeeded (" + std::to_string(f.badAppend) + " failed)"));
    env.check(f.badState == 0, name(n + "every reported state is the frame state (" + std::to_string(f.badState) + " off)"));
    env.check(f.badHandle == 0, name(n + "every mapping handle carries the frame index (" + std::to_string(f.badHandle) + " off)"));
    env.check(f.badLayout == 0, name(n + "tracked layouts follow the newLayout rules (" + std::to_string(f.badLayout) + " off)"));
    env.check(f.badStats == 0, name(n + "getStats counts every copy of the frame (" + std::to_string(f.badStats) + " off)"));
    env.check(f.badRetire == 0, name(n + "only frames in flight hold staging (" + std::to_string(f.badRetire) + " off)"));
    env.check(f.badData == 0, name(n + "every frame reads back exact on the GPU (" + std::to_string(f.badData) + " frames off)"));
  }
  f.deinit();
}

}  // namespace

void runFrameUploaderSuite(const TestEnv& env)
{
  std::mt19937_64 rng = env.rng("frame_uploader");
  Direct          d(env);
  if(!env.check(d.init(), name("direct command pools")))
  {
    return;
  }
  testContracts(env, d, rng);
  testFrames(env, d, rng, env.stress);
  d.deinit();
}
