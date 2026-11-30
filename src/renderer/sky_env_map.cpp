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

// Sky Environment Map Generation.
//
// Pre-computes a latitude-longitude environment map from the physical sky
// model so the main RT pipeline can replace per-ray sky evaluation with a
// single sampler lookup. update() is structured as four phases (annotated
// inline below):
//   1) Upload current SkyPhysicalParameters to the GPU parameter buffer.
//   2) Insert a copy -> shader barrier covering everyone that reads the
//      parameters later this frame (RT, compositing, fog compute).
//   3) If parameters changed, dispatch the bake compute pipeline.
//   4) Transition the image to SHADER_RESOURCE and publish the importance
//      tree so the next RT / fog pass sees the freshly baked env map.
//
// Runs purely off the descriptor heap. The output storage image is reached
// through an image slot pair (acquired from Resources::resourceHeap at init())
// and the parameter buffer by shader address, both carried in a single
// SkyEnvMapPush block (shaders/renderer/sky_env_map.h) as push data on the
// global root signature.

#include "sky_env_map.hpp"

#include <cstring>

#include "resources.hpp"
#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"
#include "shaders/renderer/sky_env_map.h"

bool SkyEnvMap::init(Resources& res)
{
  m_context      = res.context;
  m_resourceHeap = res.resourceHeap;

  // 1) Parameter buffer that feeds the bake compute shader and the downstream
  //    RT and fog passes by shader address (its raw UAV slot).
  NVDX12_CHECK(res.allocator->createBuffer(m_paramsBuffer, sizeof(shaderio::SkyPhysicalParameters)));
  dx12::setDebugName(m_paramsBuffer.buffer.Get(), "Sky parameters");
  res.memoryTracker.addResource("Sky parameters", {MemoryTracker::eDeviceBuffer, sizeof(shaderio::SkyPhysicalParameters)});

  constexpr uint64_t importanceBytes = uint64_t(SKY_IMPORTANCE_BUFFER_FLOAT_COUNT) * sizeof(float);
  NVDX12_CHECK(res.allocator->createBuffer(m_importanceTreeBuffer, importanceBytes));
  dx12::setDebugName(m_importanceTreeBuffer.buffer.Get(), "Sky importance tree + aliases");
  res.memoryTracker.addResource("Sky importance tree + aliases", {MemoryTracker::eDeviceBuffer, size_t(importanceBytes)});

  // 2) HDR env-map image. RGBA32F is intentional: the sun disk can blow
  // past fp16 max so an fp16 storage format would saturate the bake.
  // Created directly in the layout the bake stores through.
  D3D12_RESOURCE_DESC1 imageDesc = DEFAULT_D3D12_RESOURCE_DESC1;
  imageDesc.Width                = m_size.x;
  imageDesc.Height               = m_size.y;
  imageDesc.Format               = DXGI_FORMAT_R32G32B32A32_FLOAT;
  imageDesc.Flags                = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

  NVDX12_CHECK(res.allocator->createImage(m_image, imageDesc, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS));
  dx12::setDebugName(m_image.image.Get(), "Sky Environment Map");

  // lat/long sampling: U is longitude (wraps around) and V is latitude
  // (clamps to the poles to avoid sampling across the singularity).
  D3D12_SAMPLER_DESC samplerDesc = dx12::makeSamplerDesc(D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_WRAP);
  samplerDesc.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  samplerDesc.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;

  res.memoryTracker.addResource("Sky Environment Map",
                                {MemoryTracker::eDeviceImage,
                                 size_t(m_size.x) * m_size.y * dx12::formatBytesPerPixel(imageDesc.Format)});

  // Register m_image in the resource heap: the bake shader stores through
  // the pair's UAV, the importance pass and the RT / fog consumers sample
  // the SRV. The slot is acquired once per init() and
  // released in deinit(), so init/deinit cycles (env-map resolution changes)
  // re-acquire it. Without a heap there is no fallback for the heap-only
  // bake pipeline, so init fails.
  if(m_resourceHeap == nullptr)
  {
    LOGE("SkyEnvMap::init: resource heap not available — the bake pipeline depends on the descriptor heap.\n");
    return false;
  }

  // Sampler heap entries are deduplicated by desc, so re-acquiring the same
  // D3D12_SAMPLER_DESC elsewhere (fog, compositing) returns the same slot.
  m_samplerSlot = m_resourceHeap->acquireSamplerDescriptor(samplerDesc);

  m_outImageSlot = m_resourceHeap->acquireImageSlot();
  if(!m_outImageSlot.valid())
  {
    LOGE("SkyEnvMap::init: heap returned no slot for the output env-map image.\n");
    return false;
  }
  NVDX12_CHECK(m_resourceHeap->writeImageSlot(m_outImageSlot, m_image));

  m_paramsDirty = true;
  return true;
}

bool SkyEnvMap::resize(Resources& res, glm::uvec2 newSize)
{
  if(newSize.x == m_size.x && newSize.y == m_size.y)
    return true;
  if(!m_image)  // not yet initialized (e.g. startup config apply)
  {
    setSize(newSize);
    return true;
  }
  res.context->waitIdle();
  deinit(res);
  setSize(newSize);
  return init(res);
}

void SkyEnvMap::deinit(Resources& res)
{
  if(m_resourceHeap != nullptr && m_outImageSlot.valid())
  {
    m_resourceHeap->releaseImageSlot(m_outImageSlot);
    m_outImageSlot = {};
  }
  if(m_resourceHeap != nullptr && m_samplerSlot != dx12::kInvalidSlot)
  {
    m_resourceHeap->releaseSamplerDescriptor(m_samplerSlot);
    m_samplerSlot = dx12::kInvalidSlot;
  }
  if(m_image)
  {
    res.memoryTracker.removeResource("Sky Environment Map");
    res.allocator->destroyImage(m_image);
    m_image = {};
  }
  if(m_paramsBuffer)
  {
    res.memoryTracker.removeResource("Sky parameters");
    res.allocator->destroyBuffer(m_paramsBuffer);
    m_paramsBuffer = {};
  }
  if(m_importanceTreeBuffer)
  {
    res.memoryTracker.removeResource("Sky importance tree + aliases");
    res.allocator->destroyBuffer(m_importanceTreeBuffer);
    m_importanceTreeBuffer = {};
  }
  m_context      = nullptr;
  m_resourceHeap = nullptr;
}

bool SkyEnvMap::initPipeline(Resources& res)
{
  nvutils::ScopedTimer st("Compiling sky environment map pipeline");

  // Both PSOs live on the global root signature: no descriptor tables, the
  // SkyEnvMapPush block arrives as push data (root parameter 0) in update().
  if(!res.rebuildComputePipeline(m_pipeline, "renderer/sky_envmap.comp.hlsl"))
  {
    LOGE("Failed to create sky environment map compute pipeline\n");
    return false;
  }

  if(!res.rebuildComputePipeline(m_importancePipeline, "renderer/sky_env_importance.comp.hlsl"))
  {
    LOGE("Failed to create sky importance compute pipeline\n");
    return false;
  }
  return true;
}

void SkyEnvMap::deinitPipeline(Resources& /*res*/)
{
  m_pipeline.Reset();
  m_importancePipeline.Reset();
}

void SkyEnvMap::update(dx12::CommandList cmd)
{
  // 1) Push parameters every frame even when the bake is skipped, because the
  //    RT and fog passes read the parameter buffer by address
  //    (RtBindings::skyParamAddress, FogComputePushConstant::skyParamAddress).
  // A failed init()/initPipeline() is logged at load; without its resources
  // there is nothing to upload or bake.
  if(!m_paramsBuffer)
    return;
  dx12::cmdUpdateBuffer(cmd, *m_context, m_paramsBuffer, 0, sizeof(shaderio::SkyPhysicalParameters), &m_params);

  if(memcmp(&m_params, &m_lastParams, sizeof(m_params)) != 0)
  {
    m_paramsDirty = true;
  }

  // 2) Single copy -> shader barrier broad enough to cover every later
  //    consumer in the same frame; without this, the local bake dispatch
  //    plus Renderer's own RT/fog passes would each need to re-issue it.
  dx12::cmdMemoryBarrier(cmd);

  if(!m_paramsDirty || !m_pipeline || !m_importancePipeline || !m_image || !m_outImageSlot.valid())
  {
    return;
  }

  // 3) Re-bake. Heap-driven pipeline: the caller must have invoked
  //    DescriptorHeapManager::cmdBind() on this command list before us (the
  //    top of Renderer::render does).
  //    Push data carries the output heap slot + the sky-parameter address;
  //    both are read by sky_envmap.comp.hlsl through the SkyEnvMapPush block
  //    in shaders/renderer/sky_env_map.h.
  shaderio::SkyEnvMapPush push{};
  push.outImageSlot          = m_outImageSlot.srv;
  push._pad                  = 0;
  push.skyParamAddress       = m_paramsBuffer.address;
  push.importanceTreeAddress = m_importanceTreeBuffer.address;
  push.envMapTexSlot         = m_outImageSlot.srv;
  push.envMapSamplerSlot     = m_samplerSlot;

  // The previous bake left the image in SHADER_RESOURCE for its consumers.
  dx12::cmdImageBarrier(cmd, m_image, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);

  cmd->SetPipelineState(m_pipeline.Get());
  m_context->cmdPushData(cmd, &push, sizeof(push));

  // SKY_ENV_MAP_WORKGROUP_SIZE comes from shaders/renderer/sky_env_map.h, the
  // same polyglot header the bake shader uses to pick its group size, so the
  // host dispatch dimensions and the device tile size cannot drift out of sync.
  constexpr uint32_t workgroupSize = SKY_ENV_MAP_WORKGROUP_SIZE;
  uint32_t           groupCountX   = (m_size.x + workgroupSize - 1) / workgroupSize;
  uint32_t           groupCountY   = (m_size.y + workgroupSize - 1) / workgroupSize;
  cmd->Dispatch(groupCountX, groupCountY, 1);

  // The one-workgroup hierarchy builder samples the freshly baked image
  // through its SRV; the layout transition also orders it after the bake.
  dx12::cmdImageBarrier(cmd, m_image, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
  cmd->SetPipelineState(m_importancePipeline.Get());
  m_context->cmdPushData(cmd, &push, sizeof(push));
  cmd->Dispatch(1, 1, 1);

  // 4) Compute writes of the importance tree -> reads by every downstream
  //    consumer (RT, compositing, fog compute). The image is already in
  //    SHADER_RESOURCE for them.
  dx12::cmdMemoryBarrier(cmd);

  m_paramsDirty = false;
  m_lastParams  = m_params;
}
