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

// Final display-resolution postprocess between DLSS-RR/fog and optional frame
// generation or capture. It builds bloom and local exposure, applies fog blur,
// tone maps, and writes the active output GBuffer.
//
// The heap-only pipeline receives resource slots through CompositingShaderIO;
// per-dispatch parameters are uploaded to the address-referenced parameter
// buffer.

#include "compositing.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>

#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"

#include "dx12/dx12_commands.hpp"
#include "dx12/dx12_descriptor_heap.hpp"
#include "resources.hpp"


bool Compositing::recompile(Resources& res, bool dlssOffAccumulation, bool& invalidShaderNotified)
{
  nvutils::ScopedTimer st("Compiling compositing pipeline");

  // Same defines as fog_ray_march; they key the DXIL cache entry to the
  // accumulation mode (the UAV format comes from the descriptor).
  std::vector<dx12::ShaderDefine> defines;
  if(dlssOffAccumulation)
  {
    defines.push_back({"OUTPUT_IMAGE_TYPE", "rgba32f"});
    defines.push_back({"OUTPUT_IMAGE_RGBA32F", ""});
  }
  else
  {
    defines.push_back({"OUTPUT_IMAGE_TYPE", "rgba16f"});
  }

  // First-time failure: clear the latch so the render loop reports it (RayTracingPipeline::invalidShaderNotified).
  const bool rebuilt = res.rebuildComputePipeline(pipeline, "postprocess/compositing.comp.hlsl", nullptr, defines);
  if(!rebuilt && pipeline == nullptr)
    invalidShaderNotified = false;
  return rebuilt;
}


bool Compositing::init(Resources& res)
{
  if(res.resourceHeap == nullptr)
  {
    LOGE("Compositing::init: resource heap not available — heap-only pipeline can't be used.\n");
    return false;
  }

  // Idempotent: aux-pipeline recompile loops can call this multiple times.
  // Both the params buffer and the guide sampler slot live until deinit(),
  // so the first allocation is kept.
  if(m_paramsBuffer)
  {
    return true;
  }

  // Per-pass parameter buffer for CompositingShaderData, updated by
  // dx12::cmdUpdateBuffer at the head of each Compositing::dispatch.  Sized
  // with headroom above the struct so growing it does not require a resize
  // every time.
  constexpr uint64_t kParamsBufferSize = 320;
  static_assert(sizeof(render_shaderio::CompositingShaderData) <= kParamsBufferSize,
                "CompositingShaderData must fit in the per-pass parameter buffer (resize kParamsBufferSize if expanded)");

  NVDX12_CHECK(res.allocator->createBuffer(m_paramsBuffer, kParamsBufferSize));
  dx12::setDebugName(m_paramsBuffer.buffer.Get(), "Compositing params");
  m_paramsAddress = m_paramsBuffer.address;

  // Shared linear / clamp-to-edge sampler reused by every guide-buffer
  // read in the compositing shader (mip 0 only).
  const D3D12_SAMPLER_DESC guideSamplerDesc =
      dx12::makeSamplerDesc(D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, 0.0f);
  m_guideSamplerSlot = res.resourceHeap->acquireSamplerDescriptor(guideSamplerDesc);
  return true;
}


void Compositing::dispatch(dx12::CommandList                             cmd,
                           Resources&                                    res,
                           glm::uvec3                                    blockCount,
                           const render_shaderio::CompositingShaderData& params,
                           render_shaderio::CompositingShaderIO          slots)
{
  // Every pass reuses the same parameter range. The global barrier completes
  // the prior dispatch (its parameter read and its image stores) before the
  // ring copy overwrites the range; the second one publishes the copy to the
  // dispatch that reads it by address.
  dx12::cmdMemoryBarrier(cmd);
  dx12::cmdUpdateBuffer(cmd, *res.context, m_paramsBuffer, 0, sizeof(params), &params);
  if(params.passId == PASS_TONEMAPPING && m_lumaPartials)
  {
    // Waves that never reach the luminance code leave their slot untouched.
    dx12::cmdFillBuffer(cmd, *res.context, m_lumaPartials, 0, ~0ull, 0u);
  }
  dx12::cmdMemoryBarrier(cmd);

  // Layouts of the images this pass owns, per pass: ping-pong and bloom
  // targets are loaded and stored through UAVs, the luminance mip chain and
  // the exposure-base scratch / history are sampled through SRVs by the
  // pass that follows the one writing them. The g-buffer attachments in
  // `slots` belong to the renderer, which transitions them itself.
  const auto transition = [&](dx12::Image& image, D3D12_BARRIER_LAYOUT layout) {
    if(image)
      dx12::cmdImageBarrier(cmd, image, layout);
  };
  const uint32_t historyCurrent  = (params.localAdaptFrameIndex & 1u) == 0u ? 0u : 1u;
  const uint32_t historyPrevious = 1u - historyCurrent;
  if(params.passId == PASS_BLOOM_EXTRACT || (params.passId >= PASS_KAWASE_BLUR_FIRST && params.passId <= PASS_KAWASE_BLUR_LAST))
  {
    transition(bloomA, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    transition(bloomB, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
  }
  else if(params.passId == PASS_TONEMAPPING)
  {
    transition(bloomA, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    transition(bloomB, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    transition(fogBlurBuffer, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    transition(localBaseHistory[historyCurrent], D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
  }
  else if(params.passId == PASS_LUMA_WRITE)
  {
    transition(localLuma, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
  }
  else if(params.passId == PASS_LOCAL_BASE_DOWNSAMPLE)
  {
    transition(localLuma, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
    transition(localBaseScratch[0], D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
  }
  else if(params.passId == PASS_LOCAL_BASE_BLUR_H)
  {
    transition(localBaseScratch[0], D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
    transition(localBaseScratch[1], D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
  }
  else if(params.passId == PASS_LOCAL_BASE_BLUR_V)
  {
    transition(localBaseScratch[1], D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
    transition(localBaseScratch[0], D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
  }
  else if(params.passId == PASS_LOCAL_BASE_TEMPORAL)
  {
    transition(localBaseScratch[0], D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
    transition(localBaseHistory[historyPrevious], D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
    transition(localBaseHistory[historyCurrent], D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
  }

  // Resolve the parameter address into the IO struct, then bind + push +
  // dispatch.  The renderer never needs to know the params buffer exists.
  slots.paramsAddress       = m_paramsAddress;
  slots.lumaPartialsAddress  = m_lumaPartials.address;
  slots.lumaPartialsPerGroup = m_lumaPartialsPerGroup;

  assert(res.resourceHeap != nullptr && "Compositing::dispatch requires the descriptor heap (heap-only pipeline).");
  res.resourceHeap->cmdBind(cmd);

  cmd->SetPipelineState(pipeline.Get());

  res.cmdPushData(cmd, slots);

  cmd->Dispatch(blockCount.x, blockCount.y, blockCount.z);
}


void Compositing::releaseScratchSlots(Resources& res)
{
  if(res.resourceHeap == nullptr)
    return;

  const auto release = [&](dx12::ImageSlot& slot) {
    if(slot.valid())
    {
      res.resourceHeap->releaseImageSlot(slot);
      slot = {};
    }
  };
  release(m_bloomASlot);
  release(m_bloomBSlot);
  release(m_fogBlurSlot);
  release(m_localLumaWriteSlot);
  if(m_localLumaSampledSlot != dx12::kInvalidSlot)
  {
    res.resourceHeap->releaseSlots(m_localLumaSampledSlot);
    m_localLumaSampledSlot = dx12::kInvalidSlot;
  }
  for(dx12::ImageSlot& slot : m_localBaseScratchSlots)
    release(slot);
  for(dx12::ImageSlot& slot : m_localBaseHistorySlots)
    release(slot);
  if(m_localLumaSamplerSlot != dx12::kInvalidSlot)
  {
    res.resourceHeap->releaseSamplerDescriptor(m_localLumaSamplerSlot);
    m_localLumaSamplerSlot = dx12::kInvalidSlot;
  }
}


void Compositing::resizeOutput(Resources& res, glm::uvec2 outputSize, DXGI_FORMAT beautyFormat)
{
  res.context->waitIdle();
  invalidateLocalBaseHistory();

  // Heap slots track the underlying resource one-to-one — when the image
  // is recreated below, the slots must be released first and re-acquired
  // against the fresh resources.  Sampler slot is also released because
  // the maxLod we hand the descriptor depends on the mip count of the
  // freshly allocated localLuma image.
  releaseScratchSlots(res);
  destroyOutputResources(res);

  // ---- bloom ping-pong buffers, 1/BLOOM_DOWNSCALE resolution -------------
  const uint32_t bloomWidth  = (outputSize.x + BLOOM_DOWNSCALE - 1) / BLOOM_DOWNSCALE;
  const uint32_t bloomHeight = (outputSize.y + BLOOM_DOWNSCALE - 1) / BLOOM_DOWNSCALE;

  D3D12_RESOURCE_DESC1 bloomDesc = DEFAULT_D3D12_RESOURCE_DESC1;
  bloomDesc.Width                = bloomWidth;
  bloomDesc.Height               = bloomHeight;
  bloomDesc.Format               = DXGI_FORMAT_R16G16B16A16_FLOAT;
  bloomDesc.Flags                = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

  NVDX12_CHECK(res.allocator->createImage(bloomA, bloomDesc));
  dx12::setDebugName(bloomA.image.Get(), "Bloom buffer A");
  NVDX12_CHECK(res.allocator->createImage(bloomB, bloomDesc));
  dx12::setDebugName(bloomB.image.Get(), "Bloom buffer B");
  {
    const uint64_t bloomSize = uint64_t(bloomWidth) * bloomHeight * 8;  // R16G16B16A16_FLOAT = 8 bpp
    res.memoryTracker.addResource("Bloom buffer A", {MemoryTracker::eDeviceImage, bloomSize});
    res.memoryTracker.addResource("Bloom buffer B", {MemoryTracker::eDeviceImage, bloomSize});
  }

  // ---- fog blur intermediate (full output resolution) --------------------
  D3D12_RESOURCE_DESC1 fogBlurDesc = DEFAULT_D3D12_RESOURCE_DESC1;
  // Follows the beauty attachment, not a hard-coded rgba16f: this image is
  // the CopyTextureRegion destination for it (see resizeOutput's declaration).
  // The compositing shader only loads it through its UAV; the renderer's copy
  // moves it to COPY_DEST and dispatch() brings it back before the read.
  fogBlurDesc.Width  = outputSize.x;
  fogBlurDesc.Height = outputSize.y;
  fogBlurDesc.Format = beautyFormat;
  fogBlurDesc.Flags  = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

  NVDX12_CHECK(res.allocator->createImage(fogBlurBuffer, fogBlurDesc));
  dx12::setDebugName(fogBlurBuffer.image.Get(), "Fog blur buffer");
  const uint64_t fogBlurBpp = (beautyFormat == DXGI_FORMAT_R32G32B32A32_FLOAT) ? 16 : 8;
  res.memoryTracker.addResource("Fog blur buffer", {MemoryTracker::eDeviceImage, uint64_t(outputSize.x) * outputSize.y * fogBlurBpp});

  // ---- local adaptive grading luminance + mip chain ----------------------
  const uint32_t lumaW              = outputSize.x;
  const uint32_t lumaH              = outputSize.y;
  const uint32_t availableMipLevels = static_cast<uint32_t>(std::floor(std::log2(std::max({lumaW, lumaH, 1u})))) + 1;
  const uint32_t mipCount           = std::min(availableMipLevels, 3u);
  localLumaMipLevels                = mipCount;

  // Mip 0 is stored by PASS_LUMA_WRITE, the chain is built with
  // dx12::cmdGenerateMipmaps (needs ALLOW_UNORDERED_ACCESS) and sampled by
  // the base downsample pass.
  D3D12_RESOURCE_DESC1 lumaDesc = DEFAULT_D3D12_RESOURCE_DESC1;
  lumaDesc.Width                = lumaW;
  lumaDesc.Height               = lumaH;
  lumaDesc.MipLevels            = UINT16(mipCount);
  lumaDesc.Format               = DXGI_FORMAT_R16_FLOAT;
  lumaDesc.Flags                = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

  NVDX12_CHECK(res.allocator->createImage(localLuma, lumaDesc));
  dx12::setDebugName(localLuma.image.Get(), "Local luminance image");
  {
    uint64_t lumaTotalSize = 0;
    uint32_t mw = lumaW, mh = lumaH;
    for(uint32_t m = 0; m < mipCount; m++)
    {
      lumaTotalSize += uint64_t(mw) * mh * 2;  // R16_FLOAT = 2 bpp
      mw = std::max(1u, mw / 2);
      mh = std::max(1u, mh / 2);
    }
    res.memoryTracker.addResource("Local luminance image", {MemoryTracker::eDeviceImage, lumaTotalSize});
  }

  const uint32_t       baseWidth       = (outputSize.x + LOCAL_EXPOSURE_DOWNSCALE - 1) / LOCAL_EXPOSURE_DOWNSCALE;
  const uint32_t       baseHeight      = (outputSize.y + LOCAL_EXPOSURE_DOWNSCALE - 1) / LOCAL_EXPOSURE_DOWNSCALE;
  D3D12_RESOURCE_DESC1 baseScratchDesc = DEFAULT_D3D12_RESOURCE_DESC1;
  baseScratchDesc.Width                = baseWidth;
  baseScratchDesc.Height               = baseHeight;
  baseScratchDesc.Format               = DXGI_FORMAT_R16_FLOAT;
  baseScratchDesc.Flags                = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

  const uint64_t baseScratchSize = uint64_t(baseWidth) * baseHeight * 2;
  for(uint32_t i = 0; i < localBaseScratch.size(); i++)
  {
    const char* name = (i == 0) ? "Local exposure scratch A" : "Local exposure scratch B";
    NVDX12_CHECK(res.allocator->createImage(localBaseScratch[i], baseScratchDesc));
    dx12::setDebugName(localBaseScratch[i].image.Get(), name);
    res.memoryTracker.addResource(name, {MemoryTracker::eDeviceImage, baseScratchSize});
  }
  for(uint32_t i = 0; i < localBaseHistory.size(); i++)
  {
    const char* name = (i == 0) ? "Local exposure history A" : "Local exposure history B";
    NVDX12_CHECK(res.allocator->createImage(localBaseHistory[i], baseScratchDesc));
    dx12::setDebugName(localBaseHistory[i].image.Get(), name);
    res.memoryTracker.addResource(name, {MemoryTracker::eDeviceImage, baseScratchSize});
  }

  {
    // One slot per wave. The compute entry points run [WaveSize(32)]
    // (glsl_compat.h), so on devices whose minimum is 32 this is exact; a
    // smaller reported minimum only adds slots that stay zero.
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 options1{};
    uint32_t                          minWaveLanes = 4;
    if(SUCCEEDED(res.device()->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &options1, sizeof(options1)))
       && options1.WaveLaneCountMin >= 4)
      minWaveLanes = options1.WaveLaneCountMin;
    m_lumaPartialsPerGroup = std::max(1u, (COMPOSITING_BLOCK_SIZE_X * COMPOSITING_BLOCK_SIZE_Y) / minWaveLanes);

    const uint32_t groupsX = dx12::getGroupCounts(outputSize.x, COMPOSITING_BLOCK_SIZE_X);
    const uint32_t groupsY = dx12::getGroupCounts(outputSize.y, COMPOSITING_BLOCK_SIZE_Y);
    const uint64_t bytes   = uint64_t(groupsX) * groupsY * m_lumaPartialsPerGroup * sizeof(glm::vec2);
    NVDX12_CHECK(res.allocator->createBuffer(m_lumaPartials, bytes));
    dx12::setDebugName(m_lumaPartials.buffer.Get(), "Compositing luma partials");
    res.memoryTracker.addResource("Compositing luma partials", {MemoryTracker::eDeviceBuffer, bytes});
  }

  // Linear filtering is used when mip 2 is resampled into the 1/8-resolution
  // exposure base.
  const D3D12_SAMPLER_DESC lumaSamplerDesc =
      dx12::makeSamplerDesc(D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, static_cast<float>(mipCount - 1));

  // Every scratch image starts in UNORDERED_ACCESS: the first pass touching
  // each one stores into it, and dispatch() moves the sampled ones to
  // SHADER_RESOURCE when their reader runs.
  {
    dx12::ScopeCommandList scopeCmd(*res.context);
    dx12::cmdImageBarrier(scopeCmd, bloomA, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    dx12::cmdImageBarrier(scopeCmd, bloomB, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    dx12::cmdImageBarrier(scopeCmd, fogBlurBuffer, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    dx12::cmdImageBarrier(scopeCmd, localLuma, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    for(dx12::Image& image : localBaseScratch)
      dx12::cmdImageBarrier(scopeCmd, image, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    for(dx12::Image& image : localBaseHistory)
      dx12::cmdImageBarrier(scopeCmd, image, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
  }

  // ---- (re)acquire heap slots for the freshly created images ------------
  // Each slot is written against the new resource, since the image it
  // pointed at was destroyed above. Storage images take an ImageSlot (SRV
  // and UAV), the mip-chain read of the local luma a single SRV slot.
  if(res.resourceHeap == nullptr)
  {
    LOGE("Compositing::resizeOutput: resource heap not available — heap-only pipeline can't be used.\n");
    return;
  }

  m_bloomASlot  = res.resourceHeap->acquireImageSlot();
  m_bloomBSlot  = res.resourceHeap->acquireImageSlot();
  m_fogBlurSlot = res.resourceHeap->acquireImageSlot();
  NVDX12_CHECK(res.resourceHeap->writeImageSlot(m_bloomASlot, bloomA));
  NVDX12_CHECK(res.resourceHeap->writeImageSlot(m_bloomBSlot, bloomB));
  NVDX12_CHECK(res.resourceHeap->writeImageSlot(m_fogBlurSlot, fogBlurBuffer));

  // Local luma: two slots needed.
  //   writeSlot   : UAV of mip 0 — PASS_LUMA_WRITE store target.
  //   sampledSlot : SRV over the mip chain used by the base downsample pass.
  m_localLumaWriteSlot   = res.resourceHeap->acquireImageSlot();
  m_localLumaSampledSlot = res.resourceHeap->acquireSlots();
  NVDX12_CHECK(res.resourceHeap->writeImageSlot(m_localLumaWriteSlot, localLuma));
  NVDX12_CHECK(res.resourceHeap->writeSampledImageDescriptor(m_localLumaSampledSlot, localLuma));

  // Sampler slots are deduplicated by D3D12_SAMPLER_DESC; maxLod tracks the
  // new mip count, so a different mip count yields a different slot.
  m_localLumaSamplerSlot = res.resourceHeap->acquireSamplerDescriptor(lumaSamplerDesc);

  for(uint32_t i = 0; i < localBaseScratch.size(); i++)
  {
    m_localBaseScratchSlots[i] = res.resourceHeap->acquireImageSlot();
    NVDX12_CHECK(res.resourceHeap->writeImageSlot(m_localBaseScratchSlots[i], localBaseScratch[i]));
  }
  for(uint32_t i = 0; i < localBaseHistory.size(); i++)
  {
    m_localBaseHistorySlots[i] = res.resourceHeap->acquireImageSlot();
    NVDX12_CHECK(res.resourceHeap->writeImageSlot(m_localBaseHistorySlots[i], localBaseHistory[i]));
  }
}


void Compositing::deinit(Resources& res)
{
  invalidateLocalBaseHistory();
  pipeline.Reset();

  releaseScratchSlots(res);

  if(res.resourceHeap != nullptr && m_guideSamplerSlot != dx12::kInvalidSlot)
  {
    res.resourceHeap->releaseSamplerDescriptor(m_guideSamplerSlot);
    m_guideSamplerSlot = dx12::kInvalidSlot;
  }

  if(m_paramsBuffer)
  {
    res.allocator->destroyBuffer(m_paramsBuffer);
    m_paramsBuffer  = {};
    m_paramsAddress = 0;
  }
  destroyOutputResources(res);
}


void Compositing::destroyOutputResources(Resources& res)
{
  const auto destroyImage = [&](dx12::Image& image, const char* name) {
    if(image)
    {
      res.memoryTracker.removeResource(name);
      res.allocator->destroyImage(image);
      image = {};
    }
  };
  destroyImage(bloomA, "Bloom buffer A");
  destroyImage(bloomB, "Bloom buffer B");
  destroyImage(fogBlurBuffer, "Fog blur buffer");
  destroyImage(localLuma, "Local luminance image");
  localLumaMipLevels = 0;
  destroyImage(localBaseScratch[0], "Local exposure scratch A");
  destroyImage(localBaseScratch[1], "Local exposure scratch B");
  destroyImage(localBaseHistory[0], "Local exposure history A");
  destroyImage(localBaseHistory[1], "Local exposure history B");

  if(m_lumaPartials)
  {
    res.memoryTracker.removeResource("Compositing luma partials");
    res.allocator->destroyBuffer(m_lumaPartials);
    m_lumaPartials = {};
  }
}
