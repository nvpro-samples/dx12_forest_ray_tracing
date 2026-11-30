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

// P010Encode — implementation. See p010_encode.hpp for responsibilities.

#include "p010_encode.hpp"

#include <cassert>
#include <vector>

#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"

#include "dx12/dx12_commands.hpp"
#include "resources.hpp"
#include "shaders/renderer/render_shaderio.h"


bool P010Encode::recompile(Resources& res, bool useAccumulation)
{
  nvutils::ScopedTimer st("Compiling P010 conversion pipeline");

  // OUTPUT_IMAGE_RGBA32F / OUTPUT_IMAGE_TYPE name the beauty
  // buffer format the accumulation mode selected.
  std::vector<dx12::ShaderDefine> defines;
  if(useAccumulation)
  {
    defines.push_back({"OUTPUT_IMAGE_TYPE", "rgba32f"});
    defines.push_back({"OUTPUT_IMAGE_RGBA32F", ""});
  }
  else
  {
    defines.push_back({"OUTPUT_IMAGE_TYPE", "rgba16f"});
  }

  return res.rebuildComputePipeline(pipeline, "postprocess/fp16_to_p010.comp.hlsl", nullptr, defines);
}


void P010Encode::dispatch(dx12::CommandList cmd,
                          Resources&        res,
                          uint32_t          sourceImageSlot,
                          uint32_t          lumaImageSlot,
                          uint32_t          chromaImageSlot,
                          uint32_t          renderWidth,
                          uint32_t          renderHeight,
                          bool              hdrLinear)
{
  if(!isActive())
    return;

  // The P010 shader packs the image as 2x2 macro-pixel blocks and expects
  // the encode dimensions rounded up to a 16-pixel alignment.
  const uint32_t encWidth  = (renderWidth + 15) & ~15u;
  const uint32_t encHeight = (renderHeight + 15) & ~15u;

  // Binds the heaps the pipeline reads through: P010 runs from the capture
  // code, after whatever pass recorded last.
  assert(res.resourceHeap != nullptr && "P010Encode requires the descriptor heap (heap-only pipeline).");
  res.resourceHeap->cmdBind(cmd);

  cmd->SetPipelineState(pipeline.Get());

  render_shaderio::P010EncodeShaderIO pc{};
  pc.lumaImageSlot   = lumaImageSlot;
  pc.chromaImageSlot = chromaImageSlot;
  pc.sourceImageSlot = sourceImageSlot;
  pc.width           = renderWidth;
  pc.height          = renderHeight;
  pc.encWidth        = encWidth;
  pc.encHeight       = encHeight;
  pc.hdrLinear       = hdrLinear ? 1u : 0u;

  res.cmdPushData(cmd, pc);

  // One invocation per 2x2 macro-pixel.
  const uint32_t groupsX = dx12::getGroupCounts(encWidth / 2, P010_ENCODE_GROUP_SIZE);
  const uint32_t groupsY = dx12::getGroupCounts(encHeight / 2, P010_ENCODE_GROUP_SIZE);
  cmd->Dispatch(groupsX, groupsY, 1);

  // Make the plane writes visible to the copies that move them into the
  // readback buffer.
  dx12::cmdMemoryBarrier(cmd);
}


void P010Encode::deinit(Resources& /*res*/)
{
  pipeline.Reset();
}
