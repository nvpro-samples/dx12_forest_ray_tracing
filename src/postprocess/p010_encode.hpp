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

#include <cstdint>

#include "dx12/dx12_common.hpp"

struct Resources;

// P010Encode — GPU fp16 -> P010 conversion pass used by HDR video
// capture. Optional terminal stage in the post-process chain (see
// postprocess.hpp): runs after Compositing has produced the final
// DISPLAY-resolution color image and packs it into the two P010 planes
// the host-side video encoder consumes. Skipped when video capture is
// inactive.
//
// Runs on the global root signature; the host pushes the source-image
// heap slot + the two plane heap slots through P010EncodeShaderIO.  The
// shader reads a floating-point source image (rgba16f, or rgba32f in
// accumulation mode) through the heap image accessors and packs it into
// 10-bit-per-channel P010: a full-resolution R16_UNORM Y plane and a
// half-resolution R16G16_UNORM interleaved CbCr plane, both written
// through their pair UAVs (VideoCaptureSystem::ReadbackFrame owns them).
class P010Encode
{
public:
  // (Re)compile the shader and rebuild the compute pipeline. The
  // accumulation flag sets the OUTPUT_IMAGE_* defines, which key the DXIL
  // cache entry (the source format comes from the descriptor). Returns false
  // when the pipeline was not rebuilt.
  bool recompile(Resources& res, bool useAccumulation);

  // Record the dispatch + post-dispatch shader->copy memory barrier.
  // Caller is responsible for the subsequent plane copies into the readback
  // buffer (VideoCaptureSystem::cmdCopyFrameToReadback).  Safe to call even
  // if isActive() is false (it becomes a no-op); callers typically gate on
  // isActive() to skip the surrounding bookkeeping as well.
  //
  // sourceImageSlot:    heap slot index of the source storage image (one
  //                     of gBuffer.outImageSlot,
  //                     gBuffer.aoImageSlot, or
  //                     gBuffer.dlssOutImageSlot — picked by the
  //                     caller from getVideoCaptureSourceImageSlot
  //                     in forest_element.cpp).
  // lumaImageSlot /     heap slot pairs of the P010 planes
  // chromaImageSlot:    (VideoCaptureSystem::ReadbackFrame::p010LumaSlot /
  //                     p010ChromaSlot); both must be in UNORDERED_ACCESS.
  void dispatch(dx12::CommandList cmd,
                Resources&        res,
                uint32_t          sourceImageSlot,
                uint32_t          lumaImageSlot,
                uint32_t          chromaImageSlot,
                uint32_t          renderWidth,
                uint32_t          renderHeight,
                bool              hdrLinear);

  void deinit(Resources& res);

  // True once recompile() succeeded at least once.
  bool isActive() const { return pipeline != nullptr; }

  dx12::ComPtr<ID3D12PipelineState> pipeline;
};
