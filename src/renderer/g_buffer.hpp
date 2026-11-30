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
#include <vector>

#include <glm/glm.hpp>

#include "nvdx12/render_target.hpp"

#include "dx12/dx12_common.hpp"
#include "dx12/dx12_descriptor_heap.hpp"  // dx12::kInvalidSlot

struct Resources;

// GBuffer — owns the two nvdx12::RenderTarget instances used by the forest
// ray-tracing renderer.
//
//   main     : render-resolution multi-target g-buffer. Eight attachments
//              indexed by the Semantic enum below: ray-traced color, AO,
//              depth (hardware z / w, or linear view depth with "Use HW
//              depth" off), diffuse and specular albedos (split for DLSS-RR),
//              packed normal+roughness, motion vectors and specular motion
//              vectors. Re-allocated via resizeMain() when the viewport or
//              DLSS mode changes.
//
//   dlssOut  : display-resolution single-attachment g-buffer that DLSS
//              writes and the compositing pass reads and writes when DLSS
//              upscales. Sized lazily via updateDlssOut() from a recording
//              command list.
//
// Every attachment is published by nvdx12::RenderTarget through an ImageSlot
// (SRV and UAV) and a display SRV for ImGui. The attachments are compute-only
// targets (UAV, no RTV) resting in UNORDERED_ACCESS: the RT and compute passes
// store through the UAV; compositing and the ImGui preview sample the SRV, so
// the renderer transitions the attachments with dx12::cmdImageBarrier at the
// point of use (docs/DX12_PORTING_GUIDE.md section 5).
//
// Non-owning access to Resources is passed through every entry point; the
// class deliberately does not cache device handles or heaps so it stays
// safe to destroy a RenderSubsystems before its parent tears down its own
// device context.
class GBuffer
{
public:
  // Attachment slots in `main`: the index passed to nvdx12::RenderTarget::getColorImage()
  // and the layout of the `formats` vector handed to resizeMain(). Shaders
  // receive the attachments as explicit heap slots (RtBindings::outImageSlot,
  // aoImageSlot, ...), so only the host side depends on this order.
  enum Semantic : uint32_t
  {
    eOutImage = 0,
    eAOImage,
    eDepth,
    eDiffuseAlbedo,
    eSpecularAlbedo,
    eNormalRoughness,
    eMotionVector,
    eSpecularMotionVector,
    eCount
  };

  // Initialize the display-resolution `dlssOut` g-buffer.  Its size is set
  // later via updateDlssOut() because it follows display resolution, which
  // is only known after the window has been sized.
  void initDlssOut(Resources& res);

  // Release both g-buffers and drop the "GBuffer images" memory-tracker
  // entry.  Safe to call on a default-constructed GBuffer.
  void deinit(Resources& res);

  // (Re)allocate `main` with the given per-attachment `formats` at `size`.
  // Existing contents of `main` are discarded and the new images cleared to
  // zero on a scoped command list.  Updates the "GBuffer images"
  // memory-tracker entry in `res`.
  //
  // `formats.size()` must equal `eCount`; the per-slot meaning is defined
  // by the Semantic enum above.
  void resizeMain(Resources& res, glm::uvec2 size, const std::vector<DXGI_FORMAT>& formats);

  // Reset the eight main-attachment heap slots (ao/out/depth/diffuseAlbedo/
  // specularAlbedo/normalRoughness/motionVector/specularMotionVector) to
  // invalid.  The slot pairs belong to `main`, which releases them in its
  // deinit(); this keeps a stale number from reaching a dispatch.  Shared by
  // resizeMain() (which republishes them from the new `main`) and deinit();
  // dlssOutImageSlot is handled separately by deinit().
  void resetMainSlots();

  // Resize `dlssOut` to `size`.  Must be called with a recording command
  // list (nvdx12::RenderTarget::update records layout transitions, and a
  // recreated image is cleared to zero).  Also republishes dlssOutImageSlot,
  // whose descriptors nvdx12::RenderTarget rewrites when it recreates the
  // image.  Safe to call repeatedly with the same size: the update early-outs.
  void updateDlssOut(Resources& res, dx12::CommandList cmd, glm::uvec2 size);

  // True once updateDlssOut has created the DLSS output image.
  bool hasDlssOut() const { return dlssOut.getSize().width != 0; }

  // Public access on purpose: GBuffer is a composition boundary, not an
  // encapsulation boundary. Callers interact directly with the underlying
  // nvdx12::RenderTarget API (getColorImage / getUiImageView / getSize / ...).
  nvdx12::RenderTarget main;
  nvdx12::RenderTarget dlssOut;

  // SRV slots of the storage images on `main` (nvdx12::RenderTarget::getColorImageSlot;
  // HEAP_UAV reaches the pair's UAV). Refreshed by resizeMain; reset by deinit. The slots are
  // stable across the lifetime of one `main` allocation; call sites (RT
  // pipeline, FogRayMarch::dispatch, froxel volumetrics dispatch, …) cache
  // them per dispatch.
  //
  // Format expectation per slot:
  //   aoImage / outImage          : rgba16f, rgba32f when accumulating.
  //   depthImage                  : r32f.
  //   diffuseAlbedoImage          : rgb10_a2 (RGB DLSS guide, A sky mask:
  //                                 0 = miss/sky, 1 = primary geometry hit).
  //   specularAlbedoImage         : rgba16f (RGB DLSS guide, A cloud transmittance).
  //   normalRoughnessImage        : rgba16f.
  //   motionVectorImage           : rg16f.
  //   specularMotionVectorImage   : rg16f.
  uint32_t aoImageSlot{dx12::kInvalidSlot};
  uint32_t outImageSlot{dx12::kInvalidSlot};
  uint32_t depthImageSlot{dx12::kInvalidSlot};
  uint32_t diffuseAlbedoSlot{dx12::kInvalidSlot};
  uint32_t specularAlbedoSlot{dx12::kInvalidSlot};
  uint32_t normalRoughnessSlot{dx12::kInvalidSlot};
  uint32_t motionVectorSlot{dx12::kInvalidSlot};
  uint32_t specularMotionVectorSlot{dx12::kInvalidSlot};

  // Heap slot pair of the single storage image on `dlssOut`.  Published on
  // the first updateDlssOut(); the number stays the same across resizes and
  // nvdx12::RenderTarget rewrites its descriptors for the recreated image.
  // Format is always rgba16f (see initDlssOut: dlssOut is created with
  // DXGI_FORMAT_R16G16B16A16_FLOAT regardless of the main g-buffer's
  // accumulation mode).  Consumed by P010Encode and Compositing — both
  // pick this slot when DLSS is on and the main g-buffer's outImage
  // slot when DLSS is off.
  uint32_t dlssOutImageSlot{dx12::kInvalidSlot};
};
