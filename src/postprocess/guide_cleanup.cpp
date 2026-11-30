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

// GuideCleanup — implementation. Optional pass that sits between
// FogRayMarch and DLSS Ray Reconstruction in the post-process chain
// (see postprocess.hpp). Operates at RENDER resolution and filters the
// DLSS-RR guide buffers in place — depth, normal-roughness, motion
// vectors, specular albedo — to suppress the high-frequency ringing
// that thin foliage geometry triggers in DLSS-RR's temporal heuristics.
//
// Whenever the user toggles a tunable through the UI panel, the panel
// sets `dlssResetRequested`; the DLSS-RR dispatch site consumes and
// clears that flag to wipe DLSS-RR's temporal history on the next
// frame, so history filtered with different settings does not ghost.

#include "guide_cleanup.hpp"

#include <cassert>
#include <utility>

#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"

#include "g_buffer.hpp"
#include "resources.hpp"
#include "shaders/renderer/render_shaderio.h"


void GuideCleanup::recompile(Resources& res)
{
  nvutils::ScopedTimer st("Compiling DLSS guide cleanup pipeline");

  res.rebuildComputePipeline(pipeline, "postprocess/dlss_guide_cleanup.comp.hlsl");
}


static const char* const kSourceNames[] = {"DLSS guide cleanup depth source", "DLSS guide cleanup normal source",
                                           "DLSS guide cleanup motion vector source"};


bool GuideCleanup::ensureSource(Resources& res, SourceIndex index, const dx12::Image& guide)
{
  SourceCopy& source = m_sources[index];
  if(source.image)
    return source.slot.valid();

  D3D12_RESOURCE_DESC1 desc = DEFAULT_D3D12_RESOURCE_DESC1;
  desc.Width                = guide.extent.width;
  desc.Height               = guide.extent.height;
  desc.Format               = guide.format;
  desc.Flags                = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  if(FAILED(NVDX12_FAIL_REPORT(res.allocator->createImage(source.image, desc))))
    return false;
  dx12::setDebugName(source.image.image.Get(), kSourceNames[index]);
  res.memoryTracker.addResource(kSourceNames[index],
                                {MemoryTracker::eDeviceImage, uint64_t(guide.extent.width) * guide.extent.height
                                                                  * dx12::formatBytesPerPixel(guide.format)});

  source.slot = res.resourceHeap->acquireImageSlot();
  if(!source.slot.valid())
    return false;
  // A slot that cannot be written is released, so the cleanup stays off rather
  // than reading an empty descriptor.
  if(FAILED(NVDX12_FAIL_REPORT(res.resourceHeap->writeImageSlot(source.slot, source.image))))
  {
    res.resourceHeap->releaseImageSlot(source.slot);
    source.slot = {};
    return false;
  }
  return true;
}


void GuideCleanup::dispatch(dx12::CommandList cmd, Resources& res, GBuffer& gBuffer, uint32_t renderWidth, uint32_t renderHeight, bool hardwareDepth)
{
  if(!isActive())
    return;

  uint32_t flags = 0;
  if(depthQuantize)
    flags |= DLSS_CLEANUP_DEPTH_QUANTIZE;
  if(normalMedian)
    flags |= DLSS_CLEANUP_NORMAL_MEDIAN;
  if(mvDilation)
    flags |= DLSS_CLEANUP_MV_DILATION;
  if(roughnessClamp)
    flags |= DLSS_CLEANUP_ROUGHNESS_CLAMP;
  if(specularClamp)
    flags |= DLSS_CLEANUP_SPECULAR_CLAMP;

  if(flags == 0)
    return;
  if(hardwareDepth)
    flags |= DLSS_CLEANUP_HW_DEPTH;

  assert(res.resourceHeap != nullptr && "GuideCleanup requires the descriptor heap (heap-only pipeline).");

  // The median and the dilation read 3x3 neighborhoods. Reading them from
  // the guides being filtered would race with the threads (and groups) that
  // write those pixels, so they come from copies of the unfiltered guides.
  if(normalMedian || mvDilation)
  {
    const std::pair<GBuffer::Semantic, SourceIndex> copies[] = {{GBuffer::eDepth, eSourceDepth},
                                                                {GBuffer::eNormalRoughness, eSourceNormalRoughness},
                                                                {GBuffer::eMotionVector, eSourceMotionVector}};
    for(const auto& [semantic, index] : copies)
    {
      if(index == eSourceMotionVector && !mvDilation)
        continue;
      dx12::Image& guide = gBuffer.main.getColorImage(semantic);
      if(!ensureSource(res, index, guide))
        return;
      dx12::cmdCopyImage(cmd, guide, m_sources[index].image);
      dx12::cmdImageBarrier(cmd, guide, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
      dx12::cmdImageBarrier(cmd, m_sources[index].image, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    }
  }

  // Binds the heaps the pipeline reads through, whatever ran before it.
  res.resourceHeap->cmdBind(cmd);
  cmd->SetPipelineState(pipeline.Get());

  render_shaderio::DlssGuideCleanupShaderIO cleanupIO{};
  cleanupIO.width                     = renderWidth;
  cleanupIO.height                    = renderHeight;
  cleanupIO.filterFlags               = flags;
  cleanupIO.depthQuantSteps           = depthQuantSteps;
  cleanupIO.depthEdgeThreshold        = depthEdgeThreshold;
  cleanupIO.normalFilterStrength      = normalStrength;
  cleanupIO.roughnessMin              = roughnessMin;
  cleanupIO.roughnessMax              = roughnessMax;
  cleanupIO.specularAlbedoMax         = specularAlbedoMax;
  cleanupIO.depthImageSlot            = gBuffer.depthImageSlot;
  cleanupIO.normalRoughnessSlot       = gBuffer.normalRoughnessSlot;
  cleanupIO.motionVectorSlot          = gBuffer.motionVectorSlot;
  cleanupIO.specularAlbedoSlot        = gBuffer.specularAlbedoSlot;
  cleanupIO.depthSourceSlot           = m_sources[eSourceDepth].slot.srv;
  cleanupIO.normalRoughnessSourceSlot = m_sources[eSourceNormalRoughness].slot.srv;
  cleanupIO.motionVectorSourceSlot    = m_sources[eSourceMotionVector].slot.srv;

  res.cmdPushData(cmd, cleanupIO);

  // BLOCK_SIZE x BLOCK_SIZE workgroups (dlss_guide_cleanup.comp.hlsl)
  cmd->Dispatch(dx12::getGroupCounts(renderWidth, DLSS_GUIDE_CLEANUP_GROUP_SIZE),
                dx12::getGroupCounts(renderHeight, DLSS_GUIDE_CLEANUP_GROUP_SIZE), 1);
}


void GuideCleanup::releaseSources(Resources& res)
{
  for(uint32_t i = 0; i < eSourceCount; i++)
  {
    SourceCopy& source = m_sources[i];
    if(source.slot.valid() && res.resourceHeap != nullptr)
      res.resourceHeap->releaseImageSlot(source.slot);
    source.slot = {};
    if(source.image)
    {
      res.memoryTracker.removeResource(kSourceNames[i]);
      res.allocator->destroyImage(source.image);
      source.image = {};
    }
  }
}


void GuideCleanup::deinit(Resources& res)
{
  releaseSources(res);
  pipeline.Reset();
}
