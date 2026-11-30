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

// FogRayMarch — implementation.  First post-process stage in the chain (see
// postprocess.hpp).  Reads the AO + color GBuffer attachments, the sky
// env-map, the noise volume, the terrain heightmap, and FrameInfo /
// SkyParameters / FroxelConfig — all through descriptor-heap slots and
// shader addresses ferried via FogComputePushConstant.

#include "fog_ray_march.hpp"

#include <algorithm>
#include <cassert>
#include <vector>

#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"

#include "dx12/dx12_commands.hpp"
#include "dx12/dx12_descriptor_heap.hpp"
#include "resources.hpp"


bool FogRayMarch::recompile(Resources& res, bool dlssOffAccumulation)
{
  nvutils::ScopedTimer st("Compiling fog compute pipeline");

  // OUTPUT_IMAGE_TYPE / OUTPUT_IMAGE_RGBA32F name the beauty buffer format
  // the accumulation mode selected; they key the DXIL cache entry (the UAV
  // format comes from the descriptor).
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

  // The march and the apply pass are separate shaders, not one kernel
  // demuxed on a passId: the march carries the ray-query + light-grid register
  // footprint, and the apply pass runs veilDivisor^2 times as many threads.
  // Sharing a pipeline would run those threads at the march's occupancy.
  const bool marchOk = res.rebuildComputePipeline(pipeline, "postprocess/fog_raymarch.comp.hlsl", nullptr, defines);
  const bool applyOk = res.rebuildComputePipeline(applyPipeline, "postprocess/fog_apply.comp.hlsl", nullptr, defines);
  return marchOk && applyOk;
}


void FogRayMarch::releaseVeil(Resources& res)
{
  for(uint32_t i = 0; i < 2; i++)
  {
    if(res.resourceHeap != nullptr && m_veilSlot[i].valid())
      res.resourceHeap->releaseImageSlot(m_veilSlot[i]);
    m_veilSlot[i] = {};

    if(m_veil[i])
    {
      res.memoryTracker.removeResource(i == 0 ? "Fog veil buffer" : "Fog veil history buffer");
      res.allocator->destroyImage(m_veil[i]);
      m_veil[i] = {};
    }
  }
  m_veilExtent   = {0, 0};
  m_veilCur      = 0;
  m_historyValid = false;
}


void FogRayMarch::resizeVeil(Resources& res, glm::uvec2 renderSize, uint32_t divisor)
{
  res.context->waitIdle();

  // The heap slot tracks the underlying resource one-to-one, so it has to be
  // released before the image is recreated and re-acquired against the fresh
  // resource (same contract Compositing::resizeOutput follows).
  releaseVeil(res);

  m_veilDivisor = std::max(1u, divisor);
  if(renderSize.x == 0 || renderSize.y == 0)
    return;

  // Round UP: the last veil texel along each axis may represent a partial
  // block, and its representative render pixel is clamped into range by the
  // shader. Rounding down would leave the right/bottom edge with no veil.
  m_veilExtent = {(renderSize.x + m_veilDivisor - 1) / m_veilDivisor, (renderSize.y + m_veilDivisor - 1) / m_veilDivisor};

  // Both fog shaders only load / store the veil through its UAV, so the images
  // live in UNORDERED_ACCESS for their whole lifetime.
  D3D12_RESOURCE_DESC1 veilDesc = DEFAULT_D3D12_RESOURCE_DESC1;
  veilDesc.Width                = m_veilExtent.x;
  veilDesc.Height               = m_veilExtent.y;
  veilDesc.Format               = DXGI_FORMAT_R16G16B16A16_FLOAT;
  veilDesc.Flags                = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

  if(res.resourceHeap == nullptr)
  {
    LOGE("FogRayMarch::resizeVeil: resource heap not available — heap-only pipeline can't be used.\n");
    m_veilExtent = {0, 0};
    return;
  }

  for(uint32_t i = 0; i < 2; i++)
  {
    const char* name = (i == 0) ? "Fog veil buffer" : "Fog veil history buffer";
    if(FAILED(NVDX12_FAIL_REPORT(res.allocator->createImage(m_veil[i], veilDesc))))
    {
      releaseVeil(res);
      return;
    }
    dx12::setDebugName(m_veil[i].image.Get(), name);
    res.memoryTracker.addResource(name, {MemoryTracker::eDeviceImage, uint64_t(m_veilExtent.x) * m_veilExtent.y * 8});

    {
      dx12::ScopeCommandList scopeCmd(*res.context);
      dx12::cmdImageBarrier(scopeCmd, m_veil[i], D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    }

    m_veilSlot[i] = res.resourceHeap->acquireImageSlot();
    NVDX12_CHECK(res.resourceHeap->writeImageSlot(m_veilSlot[i], m_veil[i]));
  }
}


// Shared by both dispatches — only the pipeline and the grid differ.
static void dispatchOne(dx12::CommandList                              cmd,
                        Resources&                                     res,
                        ID3D12PipelineState*                           pipe,
                        glm::uvec3                                     blockCount,
                        const render_shaderio::FogComputePushConstant& pc)
{
  if(pipe == nullptr)
    return;  // The shader failed to compile; fog is skipped until a recompile succeeds.
  // Binds the heaps the pipeline reads through, whatever ran before it (for
  // both dispatches). The g-buffer attachments this pass reads and writes are
  // accessed through their UAVs; the caller keeps them in UNORDERED_ACCESS.
  assert(res.resourceHeap != nullptr && "FogRayMarch requires the descriptor heap (heap-only pipeline).");
  res.resourceHeap->cmdBind(cmd);

  cmd->SetPipelineState(pipe);

  res.cmdPushData(cmd, pc);

  cmd->Dispatch(blockCount.x, blockCount.y, blockCount.z);
}


void FogRayMarch::dispatch(dx12::CommandList cmd, Resources& res, glm::uvec3 blockCount, const render_shaderio::FogComputePushConstant& pc)
{
  dispatchOne(cmd, res, pipeline.Get(), blockCount, pc);
}


void FogRayMarch::dispatchApply(dx12::CommandList cmd, Resources& res, glm::uvec3 blockCount, const render_shaderio::FogComputePushConstant& pc)
{
  dispatchOne(cmd, res, applyPipeline.Get(), blockCount, pc);
}


void FogRayMarch::deinit(Resources& res)
{
  pipeline.Reset();
  applyPipeline.Reset();
  releaseVeil(res);
}
