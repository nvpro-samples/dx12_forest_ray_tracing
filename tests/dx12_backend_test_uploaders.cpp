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

// The UploaderInterface implementations on queues of their own: the interface
// entry points (on a FrameUploader), FrameUploader cycling frames in flight,
// and AsyncUploader submitting from worker threads on a COPY queue that a
// DIRECT queue consumes (GPU fence waits for buffers, the drained
// COMMON -> SHADER_RESOURCE transitions for images), plus its synchronous
// single-queue mode. Every upload is copied back to readback memory and
// compared, texel by texel for the images.

#include <algorithm>
#include <atomic>
#include <cstring>
#include <span>
#include <thread>
#include <vector>

#include <nvdx12/async_uploader.hpp>
#include <nvdx12/barriers.hpp>
#include <nvdx12/command_pools.hpp>
#include <nvdx12/formats.hpp>
#include <nvdx12/frame_uploader.hpp>
#include <nvdx12/queue.hpp>

#include "dx12_backend_test_ports.hpp"

namespace {

using nvdx12::ComPtr;

// Word `k` of the test data with `seed`.
uint32_t pattern(uint32_t seed, uint32_t k)
{
  return (seed * 0x9E3779B1u) ^ (k * 0x85EBCA77u) ^ 0x5A5A5A5Au;
}

std::vector<uint8_t> makeData(uint32_t seed, size_t bytes)
{
  std::vector<uint8_t> data(bytes);
  for(size_t k = 0; k < bytes / 4; k++)
  {
    const uint32_t word = pattern(seed, uint32_t(k));
    memcpy(data.data() + k * 4, &word, 4);
  }
  return data;
}

bool checkData(const uint8_t* mapping, const std::vector<uint8_t>& expected)
{
  return memcmp(mapping, expected.data(), expected.size()) == 0;
}

// The direct queue the tests consume the uploads on, and its command lists.
struct MainQueue
{
  nvdx12::QueueTimeline&       timeline;
  nvdx12::ManagedCommandPools& pools;

  // A recording list for the next submission, whose state is returned in `state`.
  ID3D12GraphicsCommandList7* begin(nvdx12::SemaphoreState& state)
  {
    state                           = timeline.createNextFixedSemaphoreState();
    ID3D12GraphicsCommandList7* cmd = nullptr;
    return pools.acquireCommandBuffer(state, cmd) == S_OK ? cmd : nullptr;
  }
  // Closes and submits `cmd` after GPU waits on `waits`; `wait` blocks until it completed.
  bool submit(ID3D12GraphicsCommandList7*             cmd,
              nvdx12::SemaphoreState&                 state,
              std::span<const nvdx12::SemaphoreState> waits = {},
              bool                                    wait  = true)
  {
    if(!cmd || FAILED(cmd->Close()))
    {
      return false;
    }
    for(const nvdx12::SemaphoreState& w : waits)
    {
      if(w.isValid() && FAILED(timeline.getQueue()->Wait(w.getSemaphore(), w.getTimelineValue())))
      {
        return false;
      }
    }
    timeline.submit(cmd, state);
    return !wait || state.wait(~0ull) == S_OK;
  }
};

bool createBuffer(const PortTestEnv& env, nvdx12::Buffer& buffer, uint64_t size, nvdx12::MemoryUsage usage = nvdx12::MemoryUsage::eDevice)
{
  return SUCCEEDED(env.alloc.createBuffer(buffer, size, D3D12_RESOURCE_FLAG_NONE, usage));
}

bool createImage(const PortTestEnv& env, nvdx12::Image& image, uint32_t size, uint32_t mips, uint32_t layers)
{
  D3D12_RESOURCE_DESC1 desc{};
  desc.Dimension        = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  desc.Width            = size;
  desc.Height           = size;
  desc.DepthOrArraySize = uint16_t(layers);
  desc.MipLevels        = uint16_t(mips);
  desc.Format           = DXGI_FORMAT_R8G8B8A8_UNORM;
  desc.SampleDesc.Count = 1;
  desc.Layout           = D3D12_TEXTURE_LAYOUT_UNKNOWN;
  return SUCCEEDED(env.alloc.createImage(image, desc, D3D12_BARRIER_LAYOUT_UNDEFINED));
}

// Copy-to-copy ordering of buffer writes and the readback copies after them.
void copyToCopyBarrier(ID3D12GraphicsCommandList7* cmd)
{
  nvdx12::cmdMemoryBarrier(cmd, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST,
                           D3D12_BARRIER_ACCESS_COPY_SOURCE);
}

// One subresource of an image readback: where it lands and what it must hold.
struct ImageCheck
{
  uint32_t                     mip{};
  uint32_t                     layer{};
  nvdx12::SubresourceFootprint footprint;
  const uint8_t*               expected{};  // tightly packed rows
};

// Transitions `image` to COPY_SOURCE and copies `checks` into `readback`
// from `baseOffset` on; fills in the footprints. Returns the bytes used.
uint64_t recordImageReadback(ID3D12GraphicsCommandList7* cmd,
                             nvdx12::Image&              image,
                             const nvdx12::Buffer&       readback,
                             uint64_t                    baseOffset,
                             std::vector<ImageCheck>&    checks)
{
  nvdx12::cmdImageBarrier(cmd, image, D3D12_BARRIER_LAYOUT_COPY_SOURCE);
  uint64_t offset = baseOffset;
  for(ImageCheck& check : checks)
  {
    offset = (offset + D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1) & ~uint64_t(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1);
    check.footprint = nvdx12::imageSubresourceFootprint(image, check.mip, check.layer, offset);
    D3D12_TEXTURE_COPY_LOCATION dst{};
    dst.pResource       = readback.buffer.Get();
    dst.Type            = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dst.PlacedFootprint = check.footprint.footprint;
    D3D12_TEXTURE_COPY_LOCATION src{};
    src.pResource        = image.image.Get();
    src.Type             = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    src.SubresourceIndex = image.subresourceIndex(check.mip, check.layer);
    cmd->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    offset += check.footprint.totalBytes;
  }
  return offset - baseOffset;
}

bool checkImageReadback(const nvdx12::Buffer& readback, const std::vector<ImageCheck>& checks)
{
  for(const ImageCheck& check : checks)
  {
    const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& fp = check.footprint.footprint;
    for(uint32_t row = 0; row < check.footprint.rowCount; row++)
    {
      const uint8_t* texels = readback.mapping + fp.Offset + uint64_t(row) * fp.Footprint.RowPitch;
      if(memcmp(texels, check.expected + row * check.footprint.rowSizeInBytes, check.footprint.rowSizeInBytes) != 0)
      {
        return false;
      }
    }
  }
  return true;
}

//--------------------------------------------------------------------------------------------------
// FrameUploader through the interface: BufferRange and mapping entry points,
// a mapping copied by hand, image subresources in layers

void testUploaderInterface(const PortTestEnv& env, MainQueue& main)
{
  constexpr uint64_t kChunk = 4096;
  nvdx12::Buffer     device, readback, imageReadback;
  nvdx12::Image      image;  // 32x32, 2 mips, 2 layers
  bool ok = createBuffer(env, device, kChunk * 8) && createBuffer(env, readback, kChunk * 8, nvdx12::MemoryUsage::eHostReadback)
            && createBuffer(env, imageReadback, 64 * 1024, nvdx12::MemoryUsage::eHostReadback)
            && createImage(env, image, 32, 2, 2);
  env.check(ok, "uploader interface: test resources");
  if(!ok)
  {
    env.alloc.destroyBuffer(device);
    env.alloc.destroyBuffer(readback);
    env.alloc.destroyBuffer(imageReadback);
    env.alloc.destroyImage(image);
    return;
  }

  nvdx12::FrameUploader uploader;
  ok = SUCCEEDED(uploader.init({.allocator = &env.alloc, .debugName = "interface test uploads"}));
  nvdx12::UploaderInterface& iface = uploader;

  nvdx12::SemaphoreState      submitState;
  ID3D12GraphicsCommandList7* cmd = main.begin(submitState);
  uploader.updateFrameSemaphoreState(submitState);

  std::vector<std::vector<uint8_t>> chunks;
  for(uint32_t i = 0; i < 7; i++)
  {
    chunks.push_back(makeData(10 + i, kChunk));
  }

  // 0: appendBufferRange
  nvdx12::SemaphoreState out0;
  ok = ok && iface.appendBufferRange(nvdx12::makeBufferRange(device, 0, kChunk), std::span(chunks[0]), &out0) == S_OK;
  // 1: appendBufferMapping, filled in place
  nvdx12::BufferRange                      mapping1;
  nvdx12::UploaderInterface::MappingHandle handle1;
  ok = ok && iface.acquireMapping(kChunk, mapping1, handle1) == S_OK && mapping1.mapping;
  if(ok)
  {
    memcpy(mapping1.mapping, chunks[1].data(), kChunk);
    ok = iface.appendBufferMapping(device, kChunk, kChunk, mapping1, handle1) == S_OK && !handle1;
  }
  // 2: an acquired mapping copied by hand, then committed
  nvdx12::BufferRange                      space;
  nvdx12::UploaderInterface::MappingHandle spaceHandle;
  ok = ok && iface.acquireMapping(kChunk, space, spaceHandle) == S_OK && space.buffer
       && space.offset % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT == 0 && space.range == kChunk;
  if(ok)
  {
    memcpy(space.mapping, chunks[2].data(), kChunk);
    iface.commitMapping(spaceHandle);
    ok = !spaceHandle;
  }
  env.check(ok && out0.isValid(), "uploader interface: appendBufferRange / appendBufferMapping / a committed mapping");

  // 3: appendBuffer, reporting the frame's state
  nvdx12::SemaphoreState out3;
  ok = iface.appendBuffer(device, 3 * kChunk, kChunk, chunks[3].data(), &out3) == S_OK
       && out3.getSemaphore() == submitState.getSemaphore() && out3.getTimelineValue() == submitState.getTimelineValue();
  // 4, 5: one acquired mapping feeding two ranges
  nvdx12::BufferRange                      mappingSpace;
  nvdx12::UploaderInterface::MappingHandle handle;
  nvdx12::SemaphoreState                   out45;
  ok = ok && iface.acquireMapping(2 * kChunk, mappingSpace, handle) == S_OK && handle && mappingSpace.mapping
       && mappingSpace.offset % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT == 0;
  if(ok)
  {
    memcpy(mappingSpace.mapping, chunks[4].data(), kChunk);
    memcpy(mappingSpace.mapping + kChunk, chunks[5].data(), kChunk);
    nvdx12::UploaderInterface::MappedBufferRanges ranges[2];
    ranges[0].bufferRange        = nvdx12::makeBufferRange(device, 4 * kChunk, kChunk);
    ranges[0].mappingRange       = mappingSpace;
    ranges[0].mappingRange.range = kChunk;
    ranges[1].bufferRange        = nvdx12::makeBufferRange(device, 5 * kChunk, kChunk);
    ranges[1].mappingRange       = mappingSpace;
    ranges[1].mappingRange.offset += kChunk;
    ranges[1].mappingRange.mapping += kChunk;
    ranges[1].mappingRange.range = kChunk;
    ok = iface.appendBufferRangeMappings(2, ranges, handle, true, &out45) == S_OK && !handle && out45.isValid();
  }
  // an aborted mapping
  {
    nvdx12::BufferRange                      abortedSpace;
    nvdx12::UploaderInterface::MappingHandle abortedHandle;
    ok = ok && iface.acquireMapping(1000, abortedSpace, abortedHandle) == S_OK && abortedHandle;
    iface.releaseMapping(abortedHandle);
    ok = ok && !abortedHandle;
  }
  env.check(ok, "uploader interface: appendBuffer / acquireMapping / appendBufferRangeMappings / releaseMapping");

  // images: mip 0 of both layers from tight data, mip 1 of both layers through a footprint mapping
  const std::vector<uint8_t> mip0 = makeData(30, 32 * 32 * 4 * 2);
  const std::vector<uint8_t> mip1 = makeData(31, 16 * 16 * 4 * 2);
  nvdx12::SemaphoreState     out6, out7;
  ok = iface.appendImageSub(image, {}, {32, 32, 1}, {.mipLevel = 0, .baseArrayLayer = 0, .layerCount = 2},
                            std::span(mip0), D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, &out6)
       == S_OK;
  const nvdx12::ImageSubFootprint footprint1 = nvdx12::makeImageSubFootprint(image.format, {16, 16, 1}, 2);
  ok = ok && footprint1 && iface.acquireMapping(footprint1.size, mappingSpace, handle) == S_OK;
  if(ok)
  {
    nvdx12::writeImageSubFootprint(footprint1, mappingSpace.mapping, mip1.data(), 2);
    nvdx12::UploaderInterface::MappedImageSubs sub;
    sub.extent       = {16, 16, 1};
    sub.subresource  = {.mipLevel = 1, .baseArrayLayer = 0, .layerCount = 2};
    sub.mappingSpace = mappingSpace;
    ok = iface.appendImageSubMappings(image, 1, &sub, handle, false, D3D12_BARRIER_LAYOUT_UNDEFINED, &out7) == S_OK && handle;
    iface.commitMapping(handle);
    ok = ok && !handle;
  }
  env.check(ok && out6.isValid() && out7.isValid(), "uploader interface: appendImageSub / appendImageSubMappings");

  // record: the uploads, the manual copy, then the readbacks
  ok = cmd != nullptr;
  if(cmd)
  {
    uploader.cmdUploadAppended(cmd);
    cmd->CopyBufferRegion(device.buffer.Get(), 2 * kChunk, space.buffer, space.offset, kChunk);
    copyToCopyBarrier(cmd);
    cmd->CopyBufferRegion(readback.buffer.Get(), 0, device.buffer.Get(), 0, 6 * kChunk);
  }
  env.check(uploader.getStats().copyCount == 5 + 4 && image.layout == D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            "uploader interface: cmdUploadAppended records every copy and leaves the image in SHADER_RESOURCE");
  std::vector<ImageCheck> checks;
  for(uint32_t layer = 0; layer < 2; layer++)
  {
    checks.push_back({.mip = 0, .layer = layer, .expected = mip0.data() + layer * 32 * 32 * 4});
    checks.push_back({.mip = 1, .layer = layer, .expected = mip1.data() + layer * 16 * 16 * 4});
  }
  if(cmd)
  {
    recordImageReadback(cmd, image, imageReadback, 0, checks);
  }
  ok = ok && main.submit(cmd, submitState);
  env.check(ok && out0.testSignaled() && out3.testSignaled() && out45.testSignaled() && out6.testSignaled(),
            "uploader interface: submit, the reported states signaled");

  bool dataOk = ok;
  for(uint32_t i = 0; i < 6 && dataOk; i++)
  {
    dataOk = checkData(readback.mapping + i * kChunk, chunks[i]);
  }
  env.check(dataOk, "uploader interface: buffer data read back (ranges, mappings, a hand copy)");
  env.check(ok && checkImageReadback(imageReadback, checks), "uploader interface: image texels read back (2 mips x 2 layers)");

  uploader.releaseCompletedAllocations();

  uploader.deinit();
  env.alloc.destroyBuffer(device);
  env.alloc.destroyBuffer(readback);
  env.alloc.destroyBuffer(imageReadback);
  env.alloc.destroyImage(image);
}

//--------------------------------------------------------------------------------------------------
// FrameUploader: frames in flight

void testFrameUploader(const PortTestEnv& env, MainQueue& main)
{
  constexpr uint32_t kFrames     = 24;
  constexpr uint32_t kInFlight   = 2;
  constexpr uint64_t kSlot       = 2048;  // per frame: two 1 KiB buffer uploads
  constexpr uint64_t kImageSlot  = 16 * 1024;
  constexpr uint32_t kImageSize  = 16;
  constexpr uint64_t kImageBytes = kImageSize * kImageSize * 4;

  nvdx12::Buffer device, readback, imageReadback;
  nvdx12::Image  image;
  bool           ok = createBuffer(env, device, kSlot * kFrames)
                      && createBuffer(env, readback, kSlot * kFrames, nvdx12::MemoryUsage::eHostReadback)
                      && createBuffer(env, imageReadback, kImageSlot * kFrames, nvdx12::MemoryUsage::eHostReadback)
                      && createImage(env, image, kImageSize, 1, 1);
  nvdx12::FrameUploader uploader;
  // small blocks: the frames wrap around the ring several times
  ok = ok && uploader.init({.allocator = &env.alloc, .blockSize = 32 * 1024, .debugName = "test frame uploads"}) == S_OK;
  env.check(ok, "FrameUploader::init and test resources");

  std::vector<nvdx12::SemaphoreState>  frameStates(kFrames);
  std::vector<std::vector<uint8_t>>    frameData(kFrames * 2);
  std::vector<std::vector<uint8_t>>    frameImages(kFrames);
  std::vector<std::vector<ImageCheck>> frameChecks(kFrames);
  bool                                 statesOk = true;
  bool                                 statsOk  = true;
  for(uint32_t f = 0; f < kFrames && ok; f++)
  {
    // frames in flight: wait for the frame that used this slot of the ring
    if(f >= kInFlight)
    {
      ok = frameStates[f - kInFlight].wait(~0ull) == S_OK;
    }
    uploader.releaseCompletedAllocations();

    nvdx12::SemaphoreState      state;
    ID3D12GraphicsCommandList7* cmd = main.begin(state);
    uploader.updateFrameSemaphoreState(state);
    frameStates[f] = state;

    frameData[f * 2]     = makeData(100 + f, kSlot / 2);
    frameData[f * 2 + 1] = makeData(200 + f, kSlot / 2);
    frameImages[f]       = makeData(300 + f, kImageBytes);

    nvdx12::SemaphoreState out;
    ok       = ok && cmd && uploader.appendBuffer(device, f * kSlot, kSlot / 2, frameData[f * 2].data(), &out) == S_OK;
    statesOk = statesOk && out.getTimelineValue() == state.getTimelineValue();

    nvdx12::BufferRange                      space;
    nvdx12::UploaderInterface::MappingHandle handle;
    ok = ok && uploader.acquireMapping(kSlot / 2, space, handle) == S_OK && space.mapping;
    if(ok)
    {
      memcpy(space.mapping, frameData[f * 2 + 1].data(), kSlot / 2);
      ok = uploader.appendBufferMapping(device, f * kSlot + kSlot / 2, kSlot / 2, space, handle) == S_OK && !handle;
    }
    ok = ok && uploader.appendImage(image, std::span(frameImages[f]), D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, &out) == S_OK;
    statesOk = statesOk && out.getTimelineValue() == state.getTimelineValue();
    if(!ok)
    {
      break;
    }

    uploader.cmdUploadAppended(cmd);
    statsOk = statsOk && uploader.getStats().copyCount == 3 && image.layout == D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;

    copyToCopyBarrier(cmd);
    cmd->CopyBufferRegion(readback.buffer.Get(), f * kSlot, device.buffer.Get(), f * kSlot, kSlot);
    // the image ends the frame in COPY_SOURCE; the next frame's upload transitions it from there
    frameChecks[f].push_back({.mip = 0, .layer = 0, .expected = frameImages[f].data()});
    recordImageReadback(cmd, image, imageReadback, f * kImageSlot, frameChecks[f]);
    ok = main.submit(cmd, state, {}, false);
  }
  main.timeline.waitIdle();
  env.check(ok, "FrameUploader: frames recorded and submitted with 2 in flight");
  env.check(statesOk, "FrameUploader: appends report the frame's SemaphoreState");
  env.check(statsOk, "FrameUploader::getStats counts the frame's copies, image left in the requested layout");

  bool buffersOk = ok;
  bool imagesOk  = ok;
  for(uint32_t f = 0; f < kFrames && ok; f++)
  {
    buffersOk = buffersOk && checkData(readback.mapping + f * kSlot, frameData[f * 2])
                && checkData(readback.mapping + f * kSlot + kSlot / 2, frameData[f * 2 + 1]);
    imagesOk  = imagesOk && checkImageReadback(imageReadback, frameChecks[f]);
  }
  env.check(buffersOk, "FrameUploader: every frame's buffer uploads read back");
  env.check(imagesOk, "FrameUploader: every frame's image upload read back");

  uploader.releaseCompletedAllocations();
  uploader.deinit();
  env.alloc.destroyBuffer(device);
  env.alloc.destroyBuffer(readback);
  env.alloc.destroyBuffer(imageReadback);
  env.alloc.destroyImage(image);
}

//--------------------------------------------------------------------------------------------------
// AsyncUploader on a COPY queue, consumed on the direct queue

void testAsyncUploaderCopyQueue(const PortTestEnv& env, MainQueue& main)
{
  ID3D12Device* device = env.ctx.device();

  ComPtr<ID3D12CommandQueue> copyQueue;
  D3D12_COMMAND_QUEUE_DESC   queueDesc{};
  queueDesc.Type = D3D12_COMMAND_LIST_TYPE_COPY;
  env.check(SUCCEEDED(device->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(&copyQueue))), "AsyncUploader: copy queue");
  if(!copyQueue)
  {
    return;
  }
  copyQueue->SetName(L"uploader tests copy");

  constexpr uint32_t kThreads = 4;
  constexpr uint32_t kUploads = 24;
  constexpr uint64_t kSize    = 4096;
  constexpr uint64_t kTotal   = kThreads * kUploads * kSize;

  nvdx12::Buffer buffer, readback, imageReadback;
  nvdx12::Image  image;  // 32x32, 2 mips, 2 layers
  bool ok = createBuffer(env, buffer, kTotal) && createBuffer(env, readback, kTotal, nvdx12::MemoryUsage::eHostReadback)
            && createBuffer(env, imageReadback, 64 * 1024, nvdx12::MemoryUsage::eHostReadback)
            && createImage(env, image, 32, 2, 2);

  std::atomic_uint32_t            callbackCount{0};
  nvdx12::AsyncUploader           uploader;
  nvdx12::AsyncUploader::InitInfo info;
  info.allocator     = &env.alloc;
  info.transferQueue = nvdx12::QueueInfo{D3D12_COMMAND_LIST_TYPE_COPY, 0, copyQueue};
  info.targetQueue   = main.timeline.getQueueInfo();
  info.flushSize     = 32 * 1024;  // several automatic submits
  info.blockSize     = 256 * 1024;
  info.maxOperations = 4096;
  info.debugName     = "test async uploads";
  std::atomic_bool payloadOk{true};
  info.onSubmitCallback = [&](ID3D12GraphicsCommandList7* cmd, uint32_t, nvdx12::SemaphoreState& sem, bool begin,
                              void* payload) -> void* {
    callbackCount++;
    // the begin call's return value comes back as the end call's payload
    void* tag = reinterpret_cast<void*>(uintptr_t(sem.getTimelineValue()));
    if(!begin)
    {
      payloadOk = payloadOk && cmd && payload == tag;
    }
    return begin ? tag : nullptr;
  };
  ok = ok && uploader.init(info) == S_OK;
  env.check(ok, "AsyncUploader::init on a COPY queue and test resources");
  if(!ok)
  {
    uploader.deinit();
    env.alloc.destroyBuffer(buffer);
    env.alloc.destroyBuffer(readback);
    env.alloc.destroyBuffer(imageReadback);
    env.alloc.destroyImage(image);
    return;
  }

  // Worker threads append concurrently; every third upload goes through an acquired mapping.
  std::vector<nvdx12::SemaphoreState> flushStates(kThreads);
  std::vector<std::vector<uint8_t>>   data(kThreads * kUploads);
  for(uint32_t i = 0; i < kThreads * kUploads; i++)
  {
    data[i] = makeData(1000 + i, kSize);
  }
  std::atomic_bool appendsOk{true};
  std::atomic_bool monotonic{true};
  {
    std::vector<std::thread> threads;
    for(uint32_t t = 0; t < kThreads; t++)
    {
      threads.emplace_back([&, t]() {
        uint64_t last = 0;
        for(uint32_t u = 0; u < kUploads; u++)
        {
          const uint32_t         i      = t * kUploads + u;
          const uint64_t         offset = i * kSize;
          nvdx12::SemaphoreState state;
          HRESULT                hr = S_OK;
          if(u % 3 == 0)
          {
            nvdx12::BufferRange                      space;
            nvdx12::UploaderInterface::MappingHandle handle;
            hr = uploader.acquireMapping(kSize, space, handle);
            if(SUCCEEDED(hr))
            {
              memcpy(space.mapping, data[i].data(), kSize);
              hr = uploader.appendBufferMapping(buffer, offset, kSize, space, handle, true, &state);
            }
          }
          else
          {
            hr = uploader.appendBuffer(buffer, offset, std::span(data[i]), &state);
          }
          appendsOk = appendsOk && hr == S_OK && state.isValid();
          // the states one thread receives never go backwards
          monotonic = monotonic && state.getTimelineValue() >= last;
          last      = state.getTimelineValue();
        }
        appendsOk = appendsOk && uploader.flushPending(&flushStates[t]) == S_OK && flushStates[t].isValid()
                    && flushStates[t].getTimelineValue() >= last;
      });
    }
    for(std::thread& thread : threads)
    {
      thread.join();
    }
  }
  env.check(appendsOk, "AsyncUploader: concurrent appends and flushes from 4 threads");
  env.check(monotonic, "AsyncUploader: per-thread SemaphoreStates are monotonic");
  // More submits than the threads' explicit flushes.
  env.check(uploader.getSubmitCount() > kThreads, "AsyncUploader: flushSize triggers automatic submits");

  // The direct queue waits on the copy queue's fence (GPU side) and reads the buffer back.
  {
    nvdx12::SemaphoreState      state;
    ID3D12GraphicsCommandList7* cmd = main.begin(state);
    if(cmd)
    {
      cmd->CopyBufferRegion(readback.buffer.Get(), 0, buffer.buffer.Get(), 0, kTotal);
    }
    ok          = main.submit(cmd, state, flushStates);
    bool dataOk = ok;
    for(uint32_t i = 0; i < kThreads * kUploads && dataOk; i++)
    {
      dataOk = checkData(readback.mapping + i * kSize, data[i]);
    }
    env.check(ok && dataOk, "AsyncUploader: buffers uploaded on the COPY queue read back on the direct queue after a GPU wait");
  }

  // Images: copied in COMMON on the copy queue, transitioned on the direct queue.
  const std::vector<uint8_t> mip0 = makeData(40, 32 * 32 * 4 * 2);
  const std::vector<uint8_t> mip1 = makeData(41, 16 * 16 * 4 * 2);
  nvdx12::SemaphoreState     imageState0, imageState1;
  ok = uploader.appendImageSub(image, {}, {32, 32, 1}, {.mipLevel = 0, .baseArrayLayer = 0, .layerCount = 2},
                               std::span(mip0), D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, &imageState0)
       == S_OK;
  env.check(ok && image.layout == D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, "AsyncUploader::appendImageSub tracks the final layout");
  ok = ok && uploader.flushPending() == S_OK && uploader.hasOwnershipBarriers();
  env.check(ok, "AsyncUploader: the image transition waits for cmdDrainOwnershipBarriers");

  // A second upload to the image before the drain: the transition moves to the newer batch,
  // and newLayout UNDEFINED keeps SHADER_RESOURCE.
  const nvdx12::ImageSubFootprint          footprint1 = nvdx12::makeImageSubFootprint(image.format, {16, 16, 1}, 2);
  nvdx12::BufferRange                      space;
  nvdx12::UploaderInterface::MappingHandle handle;
  ok = ok && uploader.acquireMapping(footprint1.size, space, handle) == S_OK
       && space.offset % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT == 0;
  if(ok)
  {
    nvdx12::writeImageSubFootprint(footprint1, space.mapping, mip1.data(), 2);
    nvdx12::UploaderInterface::MappedImageSubs sub;
    sub.extent       = {16, 16, 1};
    sub.subresource  = {.mipLevel = 1, .baseArrayLayer = 0, .layerCount = 2};
    sub.mappingSpace = space;
    ok = uploader.appendImageSubMappings(image, 1, &sub, handle, true, D3D12_BARRIER_LAYOUT_UNDEFINED, &imageState1) == S_OK;
  }
  // an aborted mapping
  {
    nvdx12::BufferRange                      abortedSpace;
    nvdx12::UploaderInterface::MappingHandle abortedHandle;
    ok = ok && uploader.acquireMapping(1000, abortedSpace, abortedHandle) == S_OK && abortedHandle;
    uploader.releaseMapping(abortedHandle);
  }
  nvdx12::SemaphoreState flushState;
  ok = ok && uploader.flushPending(&flushState) == S_OK && imageState1.getTimelineValue() > imageState0.getTimelineValue()
       && image.layout == D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
  env.check(ok, "AsyncUploader: second image upload through a footprint mapping before the drain");

  // Host-side completion, then the drain on the direct queue and the texel readback.
  ok = ok && flushState.wait(~0ull) == S_OK && imageState0.testSignaled() && imageState1.testSignaled();
  {
    nvdx12::SemaphoreState      state;
    ID3D12GraphicsCommandList7* cmd = main.begin(state);
    std::vector<ImageCheck>     checks;
    for(uint32_t layer = 0; layer < 2; layer++)
    {
      checks.push_back({.mip = 0, .layer = layer, .expected = mip0.data() + layer * 32 * 32 * 4});
      checks.push_back({.mip = 1, .layer = layer, .expected = mip1.data() + layer * 16 * 16 * 4});
    }
    if(cmd)
    {
      uploader.cmdDrainOwnershipBarriers(cmd);
      recordImageReadback(cmd, image, imageReadback, 0, checks);
    }
    env.check(ok && !uploader.hasOwnershipBarriers(), "AsyncUploader::cmdDrainOwnershipBarriers drains completed batches");
    ok = main.submit(cmd, state) && ok;
    env.check(ok && checkImageReadback(imageReadback, checks),
              "AsyncUploader: image uploaded on the COPY queue read back on the direct queue (2 mips x 2 layers)");
  }

  ok = uploader.waitForCompletion() == S_OK;
  uploader.releaseCompletedAllocations();
  env.check(ok && uploader.getAllocationCount() == 0 && uploader.getAllocationReport().requestedSize == 0,
            "AsyncUploader: staging reclaimed after completion");
  env.check(payloadOk && callbackCount == 2 * uploader.getSubmitCount(), "AsyncUploader: onSubmitCallback begin / end per submit");

  uploader.deinit();
  env.alloc.destroyBuffer(buffer);
  env.alloc.destroyBuffer(readback);
  env.alloc.destroyBuffer(imageReadback);
  env.alloc.destroyImage(image);
}

//--------------------------------------------------------------------------------------------------
// AsyncUploader used synchronously on the direct queue

void testAsyncUploaderSameQueue(const PortTestEnv& env, MainQueue& main)
{
  constexpr uint64_t kSize = 8192;
  nvdx12::Buffer     buffer, readback, imageReadback;
  nvdx12::Image      image;
  bool ok = createBuffer(env, buffer, kSize) && createBuffer(env, readback, kSize, nvdx12::MemoryUsage::eHostReadback)
            && createBuffer(env, imageReadback, 64 * 1024, nvdx12::MemoryUsage::eHostReadback)
            && createImage(env, image, 32, 1, 1);

  nvdx12::AsyncUploader uploader;
  ok = ok
       && uploader.init({.allocator     = &env.alloc,
                         .transferQueue = main.timeline.getQueueInfo(),
                         .targetQueue   = main.timeline.getQueueInfo(),
                         .blockSize     = 1024 * 1024,
                         .debugName     = "test sync uploads"})
              == S_OK;
  env.check(ok, "AsyncUploader::init on the direct queue (synchronous)");

  const std::vector<uint8_t> data   = makeData(50, kSize);
  const std::vector<uint8_t> texels = makeData(51, 32 * 32 * 4);
  nvdx12::SemaphoreState     bufferState, imageState;
  ok = ok && uploader.appendBuffer(buffer, 0, std::span(data), &bufferState) == S_OK
       && uploader.appendImage(image, std::span(texels), D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, &imageState) == S_OK;
  if(ok)
  {
    uploader.flushAndWait();
  }
  env.check(ok && bufferState.testSignaled() && imageState.testSignaled() && !uploader.hasOwnershipBarriers()
                && image.layout == D3D12_BARRIER_LAYOUT_SHADER_RESOURCE && uploader.getAllocationCount() == 0,
            "AsyncUploader (same queue): flushAndWait, layout barriers recorded with the copies");

  nvdx12::SemaphoreState      state;
  ID3D12GraphicsCommandList7* cmd = ok ? main.begin(state) : nullptr;
  std::vector<ImageCheck>     checks{{.mip = 0, .layer = 0, .expected = texels.data()}};
  if(cmd)
  {
    cmd->CopyBufferRegion(readback.buffer.Get(), 0, buffer.buffer.Get(), 0, kSize);
    recordImageReadback(cmd, image, imageReadback, 0, checks);
  }
  ok = ok && main.submit(cmd, state);
  env.check(ok && checkData(readback.mapping, data) && checkImageReadback(imageReadback, checks),
            "AsyncUploader (same queue): buffer and image read back");

  uploader.deinit();
  env.alloc.destroyBuffer(buffer);
  env.alloc.destroyBuffer(readback);
  env.alloc.destroyBuffer(imageReadback);
  env.alloc.destroyImage(image);
}

}  // namespace

void runUploaderTests(const PortTestEnv& env)
{
  ID3D12Device* device = env.ctx.device();

  // A direct queue of our own consumes the uploads.
  ComPtr<ID3D12CommandQueue> queue;
  D3D12_COMMAND_QUEUE_DESC   queueDesc{};
  queueDesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  env.check(SUCCEEDED(device->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(&queue))), "uploader tests: command queue");
  if(!queue)
  {
    return;
  }
  queue->SetName(L"uploader tests");
  nvdx12::QueueTimeline timeline;
  if(FAILED(timeline.init(device, nvdx12::QueueInfo{D3D12_COMMAND_LIST_TYPE_DIRECT, 0, queue}, "uploader tests")))
  {
    env.check(false, "uploader tests: QueueTimeline::init");
    return;
  }
  nvdx12::ManagedCommandPools pools;
  env.check(SUCCEEDED(pools.init(device, D3D12_COMMAND_LIST_TYPE_DIRECT, nvdx12::ManagedCommandPools::Mode::SEMAPHORE_STATE)),
            "uploader tests: ManagedCommandPools");

  MainQueue main{timeline, pools};
  testUploaderInterface(env, main);
  testFrameUploader(env, main);
  testAsyncUploaderCopyQueue(env, main);
  testAsyncUploaderSameQueue(env, main);

  timeline.waitIdle();
  pools.deinit();
  timeline.deinit();
}
