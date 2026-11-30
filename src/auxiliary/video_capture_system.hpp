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

#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

#include "dx12/dx12_common.hpp"
#include "dx12/dx12_resources.hpp"

#include "capture_video.hpp"

// VideoCaptureSystem — owner of every piece of state needed to stream the
// final composited image out to disk as a video (H.264 / H.265 SDR or HDR P010).
//
//   capture          : encoder wrapper (Media Foundation; see capture_video.hpp).
//   readback         : per-frame-cycle D3D12 staging resources (blit image or
//                      P010 plane images + readback buffer).
//   captureSize      : resolution the readback rings were allocated for.
//   fps / codecIndex : user-visible capture settings (persisted via app_config).
//   bitrateMbps      : 0 = auto (resolution-dependent default).
//   hdr              : HEVC Main 10 + PQ path (the renderer's compute shader
//                      converts fp16 -> P010 on the GPU).
//   readbackNeedsDestroy :
//                      set when a capture stops mid-frame (render size or HDR
//                      change, P010 pass lost); the readback rings are then
//                      torn down outside the render loop.
//
// This class never touches the frame fence. The caller owns it and decides
// when a wait is appropriate; the allocator's context is only used for the
// one-time layout initialization of freshly created images.
class VideoCaptureSystem
{
public:
  // Per-frame-cycle readback resources.  One is active at a time; indexing
  // mirrors dxapp::Application::getFrameCycleIndex().
  //
  // HDR: the P010 frame is two images rather than one DXGI_FORMAT_P010
  // resource, because the descriptor heap writes mip-0 UAVs with the image
  // format and cannot express plane views. The planes are copied into
  // `buffer` back to back (chroma at `chromaOffset`) with their 256-byte
  // aligned row pitch; flushReadback packs them into the tight P010 layout
  // the encoder expects.
  struct ReadbackFrame
  {
    dx12::Image image = {};  // Blit target (SDR only: R8G8B8A8_UNORM); tracks its own layout.
    dx12::Buffer buffer = {};  // Readback-heap buffer holding the copy footprints (SDR: RGBA8, HDR: luma then chroma plane).
    dx12::Image     p010Luma   = {};  // HDR only: plane 0, R16_UNORM, 16-pixel aligned size; compute shader output.
    dx12::Image     p010Chroma = {};  // HDR only: plane 1, R16G16_UNORM (R = Cb, G = Cr), half that size.
    dx12::ImageSlot p010LumaSlot;     // Descriptor pairs of the planes
    dx12::ImageSlot p010ChromaSlot;
    uint64_t        chromaOffset = 0;  // Byte offset of the chroma footprint inside `buffer` (512-byte aligned).
    bool            pending      = false;
    uint64_t        pendingValue = 0;
  };

  // VideoCapture clamps an explicit bitrate to [kMinBitrateMbps, kMaxBitrateMbps],
  // so offering other values in the UI or accepting them from a config file
  // would only misreport the recording. 0 selects the automatic bitrate.
  static constexpr float kMinBitrateMbps = 1.0f;
  static constexpr float kMaxBitrateMbps = 300.0f;
  static float           clampBitrateMbps(float mbps)
  {
    return mbps > 0.f ? std::clamp(mbps, kMinBitrateMbps, kMaxBitrateMbps) : 0.f;
  }

  // Encoder + readback state; public so app_config.cpp can persist the
  // settings directly.
  VideoCapture               capture;
  std::vector<ReadbackFrame> readback;
  glm::uvec2                 captureSize          = {};
  int32_t                    fps                  = 60;
  float                      bitrateMbps          = 0.f;    // 0 = auto
  int32_t                    codecIndex           = 1;      // 0 = H.264, 1 = H.265
  bool                       hdr                  = false;  // HDR video capture (10-bit HEVC + PQ)
  bool                       readbackNeedsDestroy = false;

  // Allocate frameCycle worth of readback resources sized to `size`.
  // The `hdr` flag on this object decides SDR (blit+RGBA8) vs HDR (P010 compute
  // output + readback) layout. Images start in UNORDERED_ACCESS (recorded on
  // a scoped command list through the allocator's context).
  bool initReadback(uint32_t frameCycleCount, dx12::ResourceAllocator& alloc, glm::uvec2 size);

  // Records the copies of a finished frame into `frame.buffer`: the blit image
  // (SDR) or both P010 planes (HDR). The sources are transitioned to
  // COPY_SOURCE for the copy and returned to UNORDERED_ACCESS afterwards, so
  // the next blit / P010 dispatch finds them in the layout it writes through.
  void cmdCopyFrameToReadback(dx12::CommandList cmd, ReadbackFrame& frame);

  // Free every ReadbackFrame resource and clear the ring.  Safe to call
  // multiple times (idempotent).  Caller must have already waited for the
  // GPU to be done with these resources (Context::waitIdle or equivalent).
  void destroyReadback(dx12::ResourceAllocator& alloc);

  // Convenience: stop the encoder thread and free the readback rings.
  // Caller remains responsible for the idle wait before calling this.
  void stopAndDestroy(dx12::ResourceAllocator& alloc);

  // Poll each pending readback frame; if its signal value has been reached
  // (signalCounter >= pendingValue), copy the mapped bytes into an
  // encoder-owned buffer and enqueue it.
  // `signalCounter` is the completed value of the frame fence, fetched by
  // the caller via Context::completedValue.
  void flushReadback(uint64_t signalCounter);

  // Convenience shim so callers can treat VideoCaptureSystem as "the capture".
  bool isActive() const { return capture.isActive(); }
};
