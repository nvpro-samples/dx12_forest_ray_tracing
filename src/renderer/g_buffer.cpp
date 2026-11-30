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

// GBuffer — implementation. Image allocation, layouts, heap slot pairs and
// ImGui display descriptors live in nvdx12::RenderTarget; this wrapper owns the
// two instances used by the renderer and routes the reallocate-on-DLSS-mode-change
// sequence (deinit / init / update / clear / heap-slot refresh) through resizeMain().
// The memory-tracker entry is an approximation: width * height * bytes-per-pixel
// per attachment, ignoring driver alignment and tiling overhead.

#include "g_buffer.hpp"

#include <cassert>

#include "resources.hpp"

namespace {

// Compute-only targets: the RT and compute passes store through the UAVs
// and ImGui samples the display SRVs; nothing rasterizes into them.
nvdx12::RenderTarget::CreateInfo attachmentInfo(Resources& res, std::vector<DXGI_FORMAT> formats, const char* name)
{
  return {.alloc          = res.allocator,
          .descriptorHeap = res.resourceHeap,
          .colorFormats   = std::move(formats),
          .colorFlags     = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
          .layouts        = {.color = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS},
          .debugName      = name};
}

}  // namespace


void GBuffer::initDlssOut(Resources& res)
{
  NVDX12_CHECK(dlssOut.init(attachmentInfo(res, {DXGI_FORMAT_R16G16B16A16_FLOAT}, "GBuffer DLSS output")));
}

void GBuffer::resetMainSlots()
{
  aoImageSlot              = dx12::kInvalidSlot;
  outImageSlot             = dx12::kInvalidSlot;
  depthImageSlot           = dx12::kInvalidSlot;
  diffuseAlbedoSlot        = dx12::kInvalidSlot;
  specularAlbedoSlot       = dx12::kInvalidSlot;
  normalRoughnessSlot      = dx12::kInvalidSlot;
  motionVectorSlot         = dx12::kInvalidSlot;
  specularMotionVectorSlot = dx12::kInvalidSlot;
}

void GBuffer::deinit(Resources& res)
{
  // Reset the published slots BEFORE main.deinit() releases them along with
  // the images they describe.
  resetMainSlots();
  dlssOutImageSlot = dx12::kInvalidSlot;
  res.memoryTracker.removeResource("GBuffer images");
  main.deinit();
  dlssOut.deinit();
}

void GBuffer::resizeMain(Resources& res, glm::uvec2 size, const std::vector<DXGI_FORMAT>& formats)
{
  // Heap slots from the previous `main` instance point at images that the
  // upcoming main.deinit() will destroy.  Reset before reinit so no dispatch
  // sees a stale number; the new slots are published below once `main` has
  // been re-initialized.
  resetMainSlots();

  res.memoryTracker.removeResource("GBuffer images");
  main.deinit();

  // One format per Semantic slot; see the declaration.
  assert(formats.size() == static_cast<size_t>(eCount) && "GBuffer::resizeMain: formats.size() must equal Semantic::eCount");

  NVDX12_CHECK(main.init(attachmentInfo(res, formats, "GBuffer main")));

  {
    dx12::ScopeCommandList cmd(*res.context);
    NVDX12_CHECK(main.update(cmd, {size.x, size.y}));
    main.cmdClear(cmd);
  }

  // Publish the slot of every attachment consumed as a storage image (RT
  // pipeline, fog, froxels, compositing). The descriptor carries the format,
  // so one slot serves both accumulation variants. The images are in
  // UNORDERED_ACCESS, the layout the trace pass stores through.
  aoImageSlot  = main.getColorImageSlot(eAOImage).srv;
  outImageSlot = main.getColorImageSlot(eOutImage).srv;
  // Depth (R32_FLOAT; clip z / w, or a view distance without "Use HW depth")
  // is written by the RT pipeline, read through its UAV by the froxel pass and
  // guide cleanup, and sampled by DLSS-RR and the compositing depth view.
  depthImageSlot = main.getColorImageSlot(eDepth).srv;
  // RT pipeline's DLSS-RR guide attachments: rgb10_a2 for diffuse, rgba16f
  // for specular + normalRoughness, rg16f for motion vector.
  diffuseAlbedoSlot   = main.getColorImageSlot(eDiffuseAlbedo).srv;
  specularAlbedoSlot  = main.getColorImageSlot(eSpecularAlbedo).srv;
  normalRoughnessSlot = main.getColorImageSlot(eNormalRoughness).srv;
  motionVectorSlot    = main.getColorImageSlot(eMotionVector).srv;
  // rg16f: where a pixel's reflection was last frame, in pixels.
  specularMotionVectorSlot = main.getColorImageSlot(eSpecularMotionVector).srv;

  // Re-publish the approximate memory footprint to the UI tracker:
  // width * height * bpp per attachment. A format dx12::formatBytesPerPixel does
  // not know is counted as 4 bytes/pixel; add it there rather than relying on
  // the fallback.
  uint64_t total = 0;
  for(DXGI_FORMAT fmt : formats)
  {
    uint32_t bpp = dx12::formatBytesPerPixel(fmt);
    if(bpp == 0)
      bpp = 4;
    total += uint64_t(size.x) * size.y * bpp;
  }
  res.memoryTracker.addResource("GBuffer images", {MemoryTracker::eDeviceImage, size_t(total)});
}

void GBuffer::updateDlssOut(Resources& res, dx12::CommandList cmd, glm::uvec2 size)
{
  const bool recreated = dlssOut.getSize().width != size.x || dlssOut.getSize().height != size.y;
  NVDX12_CHECK(dlssOut.update(cmd, {size.x, size.y}));
  if(recreated)
  {
    dlssOut.cmdClear(cmd);
  }
  // The compositing pass stores into it next; a no-op when already current.
  dx12::cmdImageBarrier(cmd, dlssOut.getColorImage(0), D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);

  // Publish the dlssOut slot pair so heap-only post-process pipelines
  // (P010Encode, Compositing) can pick it when DLSS routes their output to
  // dlssOut.  The number is stable; nvdx12::RenderTarget rewrites the
  // descriptors when it recreates the image on resize.
  dlssOutImageSlot = dlssOut.getColorImageSlot(0).srv;
}
