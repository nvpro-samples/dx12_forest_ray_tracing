/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// VideoCaptureSystem — readback ring allocation, per-frame readback copies and
// CPU-side hand-off of finished frames to the encoder.
//
// Device waits and fence queries are the caller's job (rationale in the
// header). All readback frames share captureSize; a resize goes through
// destroyReadback + initReadback.

#include "video_capture_system.hpp"

#include <algorithm>
#include <cstring>

#include "nvutils/alignment.hpp"
#include "nvutils/logger.hpp"

#include "dx12/dx12_commands.hpp"
#include "dx12/dx12_context.hpp"
#include "dx12/dx12_descriptor_heap.hpp"


// 16-pixel-aligned dimensions of the planes fp16_to_p010.comp.hlsl writes. The
// encoder frame size is only rounded to even (capture_video.cpp), which
// repacks the planes when the two differ.
static glm::uvec2 p010StorageSize(glm::uvec2 size)
{
  return {(size.x + 15) & ~15u, (size.y + 15) & ~15u};
}


void VideoCaptureSystem::destroyReadback(dx12::ResourceAllocator& alloc)
{
  dx12::DescriptorHeapManager* heap = alloc.heap();
  for(auto& frame : readback)
  {
    if(heap != nullptr && frame.p010LumaSlot.valid())
      heap->releaseImageSlot(frame.p010LumaSlot);
    if(heap != nullptr && frame.p010ChromaSlot.valid())
      heap->releaseImageSlot(frame.p010ChromaSlot);
    if(frame.p010Luma)
      alloc.destroyImage(frame.p010Luma);
    if(frame.p010Chroma)
      alloc.destroyImage(frame.p010Chroma);
    if(frame.buffer)
      alloc.destroyBuffer(frame.buffer);
    if(frame.image)
      alloc.destroyImage(frame.image);
    frame = {};
  }
  readback.clear();
}


bool VideoCaptureSystem::initReadback(uint32_t frameCycleCount, dx12::ResourceAllocator& alloc, glm::uvec2 size)
{
  destroyReadback(alloc);

  dx12::Context*               ctx  = alloc.context();
  dx12::DescriptorHeapManager* heap = alloc.heap();
  if(ctx == nullptr || heap == nullptr)
  {
    LOGE("Video capture: allocator has no context / descriptor heap\n");
    return false;
  }

  readback.resize(frameCycleCount);

  if(hdr)
  {
    // HDR path: the P010 compute shader writes the two planes on the device;
    // both are copied into one host-readable buffer with their copy
    // footprints (256-byte row pitch, chroma plane 512-byte aligned).
    const glm::uvec2 enc = p010StorageSize(size);

    for(auto& frame : readback)
    {
      D3D12_RESOURCE_DESC1 lumaDesc = DEFAULT_D3D12_RESOURCE_DESC1;
      lumaDesc.Width                = enc.x;
      lumaDesc.Height               = enc.y;
      lumaDesc.Format               = DXGI_FORMAT_R16_UNORM;
      lumaDesc.Flags                = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
      if(FAILED(alloc.createImage(frame.p010Luma, lumaDesc)))
      {
        LOGE("Video capture: failed to create P010 luma plane\n");
        destroyReadback(alloc);
        return false;
      }
      dx12::setDebugName(frame.p010Luma.image.Get(), "Video capture P010 luma");

      D3D12_RESOURCE_DESC1 chromaDesc = DEFAULT_D3D12_RESOURCE_DESC1;
      chromaDesc.Width                = enc.x / 2;
      chromaDesc.Height               = enc.y / 2;
      chromaDesc.Format               = DXGI_FORMAT_R16G16_UNORM;
      chromaDesc.Flags                = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
      if(FAILED(alloc.createImage(frame.p010Chroma, chromaDesc)))
      {
        LOGE("Video capture: failed to create P010 chroma plane\n");
        destroyReadback(alloc);
        return false;
      }
      dx12::setDebugName(frame.p010Chroma.image.Get(), "Video capture P010 chroma");

      const dx12::SubresourceFootprint lumaFp = dx12::imageSubresourceFootprint(frame.p010Luma, 0);
      frame.chromaOffset = nvutils::align_up(lumaFp.totalBytes, uint64_t(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT));
      const dx12::SubresourceFootprint chromaFp = dx12::imageSubresourceFootprint(frame.p010Chroma, 0, 0, frame.chromaOffset);

      if(FAILED(alloc.createBuffer(frame.buffer, frame.chromaOffset + chromaFp.totalBytes, D3D12_RESOURCE_FLAG_NONE,
                                   dx12::MemoryUsage::eHostReadback)))
      {
        LOGE("Video capture: failed to create P010 readback buffer\n");
        destroyReadback(alloc);
        return false;
      }
      dx12::setDebugName(frame.buffer.buffer.Get(), "Video capture P010 readback");

      if(!frame.buffer.mapping)
      {
        LOGE("Video capture: P010 readback buffer not mapped\n");
        destroyReadback(alloc);
        return false;
      }

      frame.p010LumaSlot   = heap->acquireImageSlot();
      frame.p010ChromaSlot = heap->acquireImageSlot();
      if(FAILED(NVDX12_FAIL_REPORT(heap->writeImageSlot(frame.p010LumaSlot, frame.p010Luma)))
         || FAILED(NVDX12_FAIL_REPORT(heap->writeImageSlot(frame.p010ChromaSlot, frame.p010Chroma))))
      {
        destroyReadback(alloc);
        return false;
      }
    }
  }
  else
  {
    // SDR path: blit (format conversion) to an intermediate image, then copy to host buffer.
    for(auto& frame : readback)
    {
      D3D12_RESOURCE_DESC1 imageDesc = DEFAULT_D3D12_RESOURCE_DESC1;
      imageDesc.Width                = size.x;
      imageDesc.Height               = size.y;
      imageDesc.Format               = DXGI_FORMAT_R8G8B8A8_UNORM;
      // dx12::cmdBlitImage writes through a UAV.
      imageDesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

      if(FAILED(alloc.createImage(frame.image, imageDesc)))
      {
        LOGE("Video capture: failed to create readback image\n");
        destroyReadback(alloc);
        return false;
      }
      dx12::setDebugName(frame.image.image.Get(), "Video capture readback image");

      const dx12::SubresourceFootprint fp = dx12::imageSubresourceFootprint(frame.image, 0);
      if(FAILED(alloc.createBuffer(frame.buffer, fp.totalBytes, D3D12_RESOURCE_FLAG_NONE, dx12::MemoryUsage::eHostReadback)))
      {
        LOGE("Video capture: failed to create readback buffer\n");
        destroyReadback(alloc);
        return false;
      }
      dx12::setDebugName(frame.buffer.buffer.Get(), "Video capture readback");

      if(!frame.buffer.mapping)
      {
        LOGE("Video capture: readback buffer not mapped\n");
        destroyReadback(alloc);
        return false;
      }
    }
  }

  // Every image starts in the layout its producer writes through.
  {
    dx12::ScopeCommandList cmd(*ctx);
    for(auto& frame : readback)
    {
      if(frame.image)
        dx12::cmdImageBarrier(cmd, frame.image, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
      if(frame.p010Luma)
        dx12::cmdImageBarrier(cmd, frame.p010Luma, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
      if(frame.p010Chroma)
        dx12::cmdImageBarrier(cmd, frame.p010Chroma, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    }
  }

  return true;
}


void VideoCaptureSystem::cmdCopyFrameToReadback(dx12::CommandList cmd, ReadbackFrame& frame)
{
  if(!frame.buffer)
    return;

  if(frame.p010Luma && frame.p010Chroma)
  {
    dx12::cmdCopyImageToBuffer(cmd, frame.p010Luma, frame.buffer, 0);
    dx12::cmdCopyImageToBuffer(cmd, frame.p010Chroma, frame.buffer, frame.chromaOffset);
    dx12::cmdImageBarrier(cmd, frame.p010Luma, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    dx12::cmdImageBarrier(cmd, frame.p010Chroma, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
  }
  else if(frame.image)
  {
    dx12::cmdCopyImageToBuffer(cmd, frame.image, frame.buffer, 0);
    dx12::cmdImageBarrier(cmd, frame.image, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
  }
}


void VideoCaptureSystem::stopAndDestroy(dx12::ResourceAllocator& alloc)
{
  if(capture.isActive())
    capture.stop();
  destroyReadback(alloc);
  readbackNeedsDestroy = false;
}


void VideoCaptureSystem::flushReadback(uint64_t signalCounter)
{
  if(!capture.isActive() || readback.empty())
    return;

  // Frames whose render submit has reached the signal value; touching a buffer
  // before the GPU finishes writing it returns garbage. Several can be ready at
  // once (always on the final flush), so they are encoded in submit order.
  std::vector<ReadbackFrame*> readyFrames;
  for(auto& frame : readback)
  {
    if(frame.pending && signalCounter >= frame.pendingValue)
      readyFrames.push_back(&frame);
  }
  std::sort(readyFrames.begin(), readyFrames.end(),
            [](const ReadbackFrame* a, const ReadbackFrame* b) { return a->pendingValue < b->pendingValue; });

  for(ReadbackFrame* readyFrame : readyFrames)
  {
    ReadbackFrame& frame = *readyFrame;

    // Readback-heap memory is persistently mapped and host-coherent.
    frame.pending      = false;
    frame.pendingValue = 0;

    const uint32_t width  = captureSize.x;
    const uint32_t height = captureSize.y;
    const uint8_t* src    = frame.buffer.mapping;

    if(!src)
    {
      LOGW("Video capture: readback buffer mapping is null, skipping frame\n");
      continue;
    }

    size_t               frameSize;
    std::vector<uint8_t> pixels;

    if(hdr)
    {
      // HDR: the planes were produced by the renderer's compute shader; strip
      // the copy footprints' row pitch into the tight P010 layout (Y plane
      // followed by the interleaved CbCr plane) in a recycled encoder buffer
      // to avoid a per-frame heap allocation.
      const glm::uvec2 enc      = p010StorageSize({width, height});
      const size_t     rowBytes = size_t(enc.x) * 2;  // one 16-bit Y per pixel, one 16-bit Cb/Cr pair per 2 pixels
      frameSize                 = size_t(enc.x) * size_t(enc.y) * 3;
      pixels                    = capture.getRecycledBuffer(frameSize);

      const dx12::SubresourceFootprint lumaFp = dx12::imageSubresourceFootprint(frame.p010Luma, 0);
      const dx12::SubresourceFootprint chromaFp = dx12::imageSubresourceFootprint(frame.p010Chroma, 0, 0, frame.chromaOffset);
      uint8_t* dst = pixels.data();
      for(uint32_t y = 0; y < enc.y; y++)
      {
        std::memcpy(dst, src + lumaFp.footprint.Offset + size_t(y) * lumaFp.footprint.Footprint.RowPitch, rowBytes);
        dst += rowBytes;
      }
      for(uint32_t y = 0; y < enc.y / 2; y++)
      {
        std::memcpy(dst, src + chromaFp.footprint.Offset + size_t(y) * chromaFp.footprint.Footprint.RowPitch, rowBytes);
        dst += rowBytes;
      }
    }
    else
    {
      // SDR: RGBA8, whose alpha the NV12 conversion ignores; strip the row
      // pitch into a recycled encoder buffer.
      const dx12::SubresourceFootprint fp = dx12::imageSubresourceFootprint(frame.image, 0);
      const size_t                     rowSize = size_t(width) * 4;
      frameSize                                = rowSize * size_t(height);
      pixels                                   = capture.getRecycledBuffer(frameSize);
      for(uint32_t y = 0; y < height; y++)
      {
        std::memcpy(pixels.data() + y * rowSize, src + fp.footprint.Offset + size_t(y) * fp.footprint.Footprint.RowPitch, rowSize);
      }
    }

    capture.enqueueFrame(std::move(pixels));
  }
}
