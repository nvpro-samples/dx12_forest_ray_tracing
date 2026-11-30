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

#include "noise_texture.hpp"
#include "shaders/scene/noise_texture_shaderio.h"  // BakeNoisePush, BAKE_NOISE_WORKGROUP_SIZE

// Power-of-two size: the presummed-noise bake wraps lattice coordinates
// with `& (textureSize - 1)`, matching the WRAP sampler.
bool NoiseTexture::init(Resources& res, uint32_t textureSize, uint32_t seed)
{
  if(textureSize == 0 || (textureSize & (textureSize - 1)) != 0)
  {
    LOGE("Noise texture size must be a power of 2, got %u\n", textureSize);
    return false;
  }

  m_textureSize = textureSize;

  // R16F: signed base value noise in [-1, 1] needs more than 8 bits (the FBM
  // octaves are applied at sample time); R32F would double the footprint
  // for no visible gain.
  D3D12_RESOURCE_DESC1 imageDesc = DEFAULT_D3D12_RESOURCE_DESC1;
  imageDesc.Dimension            = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
  imageDesc.Width                = m_textureSize;
  imageDesc.Height               = m_textureSize;
  imageDesc.DepthOrArraySize     = UINT16(m_textureSize);
  imageDesc.Format               = DXGI_FORMAT_R16_FLOAT;
  imageDesc.Flags                = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;  // the bake writes it as a storage image
  if(FAILED(NVDX12_FAIL_REPORT(res.allocator->createImage(m_noiseTexture, imageDesc))))
  {
    LOGE("Failed to create the %u^3 noise texture\n", m_textureSize);
    return false;
  }
  dx12::setDebugName(m_noiseTexture.image.Get(), "3D Noise Texture");

  const size_t imageSizeBytes = size_t(m_textureSize) * m_textureSize * m_textureSize * 2;  // R16F = 2 B / texel
  res.memoryTracker.addResource("3D Noise Texture", {MemoryTracker::eDeviceImage, imageSizeBytes});

  // Mirror the noise volume + its WRAP sampler into the heap so the
  // fog / cloud / froxel pipelines can sample it; the bake compute shader
  // writes through the pair's UAV.
  if(res.resourceHeap == nullptr)
  {
    LOGE("NoiseTexture::init: resource heap not available; the bake pipeline needs the descriptor heap.\n");
    deinit(res);
    return false;
  }
  m_imageSlot = res.resourceHeap->acquireImageSlot();
  if(!m_imageSlot.valid())
  {
    LOGE("NoiseTexture::init: heap returned no slot for the noise volume.\n");
    deinit(res);
    return false;
  }
  NVDX12_CHECK(res.resourceHeap->writeImageSlot(m_imageSlot, m_noiseTexture));
  // Single mip, so the LOD clamp stays at 0; WRAP keeps the volume tileable.
  m_samplerSlot = res.resourceHeap->acquireSamplerDescriptor(
      dx12::makeSamplerDesc(D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_WRAP, 0.0f));

  if(!createPipeline(res))
  {
    LOGE("Failed to create noise texture baking pipeline\n");
    deinit(res);
    return false;
  }
  if(!createPresummedNoise(res))
  {
    deinit(res);
    return false;
  }
  {
    dx12::ScopeCommandList cmd(*res.context);
    bakeNoiseTexture(cmd, res, seed);
    bakePresummedNoise(cmd, res);
  }

  return true;
}

// 2n^3 R16F with two levels; the clouds sample it through the SRV of
// m_presummedImageSlot with a WRAP, linear-mip sampler, and the bake writes
// level 0 through its UAV.
bool NoiseTexture::createPresummedNoise(Resources& res)
{
  const uint32_t       size = 2 * m_textureSize;
  D3D12_RESOURCE_DESC1 desc = DEFAULT_D3D12_RESOURCE_DESC1;
  desc.Dimension            = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
  desc.Width                = size;
  desc.Height               = size;
  desc.DepthOrArraySize     = UINT16(size);
  desc.MipLevels            = 2;
  desc.Format               = DXGI_FORMAT_R16_FLOAT;
  desc.Flags                = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  if(FAILED(NVDX12_FAIL_REPORT(res.allocator->createImage(m_presummedNoise, desc))))
  {
    LOGE("Failed to create the %u^3 pre-summed noise volume\n", size);
    return false;
  }
  dx12::setDebugName(m_presummedNoise.image.Get(), "Pre-summed Noise Volume");
  const size_t texels = size_t(size) * size * size + size_t(m_textureSize) * m_textureSize * m_textureSize;
  res.memoryTracker.addResource("Pre-summed Noise Volume", {MemoryTracker::eDeviceImage, texels * 2});

  m_presummedImageSlot = res.resourceHeap->acquireImageSlot();
  if(!m_presummedImageSlot.valid())
  {
    LOGE("NoiseTexture::init: heap returned no slot for the pre-summed noise volume.\n");
    return false;
  }
  NVDX12_CHECK(res.resourceHeap->writeImageSlot(m_presummedImageSlot, m_presummedNoise));
  m_presummedSamplerSlot = res.resourceHeap->acquireSamplerDescriptor(
      dx12::makeSamplerDesc(D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_WRAP));

  if(!res.rebuildComputePipeline(m_presummedBakePipeline, "scene/bake_presummed_noise.comp.hlsl"))
  {
    LOGE("Failed to create the pre-summed noise baking pipeline\n");
    return false;
  }
  return true;
}

void NoiseTexture::deinit(Resources& res)
{
  res.context->waitIdle();

  // Release heap slots before the underlying image vanishes.
  if(res.resourceHeap != nullptr)
  {
    if(m_imageSlot.valid())
    {
      res.resourceHeap->releaseImageSlot(m_imageSlot);
      m_imageSlot = {};
    }
    if(m_samplerSlot != dx12::kInvalidSlot)
    {
      res.resourceHeap->releaseSamplerDescriptor(m_samplerSlot);
      m_samplerSlot = dx12::kInvalidSlot;
    }
    if(m_presummedImageSlot.valid())
    {
      res.resourceHeap->releaseImageSlot(m_presummedImageSlot);
      m_presummedImageSlot = {};
    }
    if(m_presummedSamplerSlot != dx12::kInvalidSlot)
    {
      res.resourceHeap->releaseSamplerDescriptor(m_presummedSamplerSlot);
      m_presummedSamplerSlot = dx12::kInvalidSlot;
    }
  }

  m_bakePipeline.Reset();
  m_presummedBakePipeline.Reset();
  if(m_presummedNoise)
  {
    res.allocator->destroyImage(m_presummedNoise);
    m_presummedNoise = {};
  }

  if(m_noiseTexture)
  {
    res.allocator->destroyImage(m_noiseTexture);
    m_noiseTexture = {};
  }
  res.memoryTracker.removeResource("3D Noise Texture");
  res.memoryTracker.removeResource("Pre-summed Noise Volume");

  m_textureSize = 0;
}

bool NoiseTexture::createPipeline(Resources& res)
{
  // Global root signature; the bake shader pulls the destination slot and
  // the bake parameters out of `BakeNoisePush`.
  if(!res.rebuildComputePipeline(m_bakePipeline, "scene/bake_noise_texture.comp.hlsl"))
  {
    LOGE("Failed to create noise texture baking pipeline\n");
    return false;
  }
  return true;
}

// Single dispatch of `bake_noise_texture.comp.hlsl` over the whole
// volume.  Workgroup is BAKE_NOISE_WORKGROUP_SIZE³ so the dispatch count
// is `ceil(size / BAKE_NOISE_WORKGROUP_SIZE)` per axis.  The volume is
// written in UNORDERED_ACCESS and left in SHADER_RESOURCE for the
// ray-tracing and froxel shaders that sample it.
void NoiseTexture::bakeNoiseTexture(dx12::CommandList cmd, Resources& res, uint32_t seed)
{
  dx12::cmdImageBarrier(cmd, m_noiseTexture, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);

  // The bake shader resolves its destination through the UAV half of
  // m_imageSlot; bind the heaps, the pipeline, push the IO struct, dispatch.
  res.resourceHeap->cmdBind(cmd);
  cmd->SetPipelineState(m_bakePipeline.Get());

  noise_texture_shaderio::BakeNoisePush pc{
      .outImageSlot = m_imageSlot.srv,
      .textureSize  = m_textureSize,
      .seed         = seed,
      ._pad         = 0u,
  };
  res.cmdPushData(cmd, pc);

  constexpr uint32_t kGroupSize = noise_texture_shaderio::BAKE_NOISE_WORKGROUP_SIZE;
  uint32_t           groupCount = (m_textureSize + kGroupSize - 1) / kGroupSize;
  cmd->Dispatch(groupCount, groupCount, groupCount);

  dx12::cmdImageBarrier(cmd, m_noiseTexture, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
}

// Level 1 is a copy of the noise volume, level 0 comes from
// `bake_presummed_noise.comp.hlsl`; runs after bakeNoiseTexture on the same
// command list and leaves both volumes in SHADER_RESOURCE.
void NoiseTexture::bakePresummedNoise(dx12::CommandList cmd, Resources& res)
{
  dx12::cmdCopyImageRegion(cmd, m_noiseTexture, 0, m_presummedNoise, 1, nullptr, 0, 0, 0);
  dx12::cmdImageBarrier(cmd, m_noiseTexture, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
  dx12::cmdImageBarrier(cmd, m_presummedNoise, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);

  cmd->SetPipelineState(m_presummedBakePipeline.Get());
  noise_texture_shaderio::BakePresummedNoisePush pc{
      .outImageSlot = m_presummedImageSlot.srv,
      .noiseTexSlot = m_imageSlot.srv,
      .textureSize  = m_textureSize,
      ._pad         = 0u,
  };
  res.cmdPushData(cmd, pc);
  constexpr uint32_t kGroupSize = noise_texture_shaderio::BAKE_NOISE_WORKGROUP_SIZE;
  const uint32_t     groupCount = (2 * m_textureSize + kGroupSize - 1) / kGroupSize;
  cmd->Dispatch(groupCount, groupCount, groupCount);

  dx12::cmdImageBarrier(cmd, m_presummedNoise, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
}
