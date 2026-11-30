/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "dx12_commands.hpp"

#include "dx12_context.hpp"

namespace dx12 {

void cmdDispatchIndirect(CommandList cmd, Context& ctx, const Buffer& args, uint64_t byteOffset)
{
  nvdx12::cmdDispatchIndirect(cmd, ctx.dispatchIndirectSignature(), args, byteOffset);
}

void cmdUpdateBuffer(CommandList cmd, Context& ctx, const Buffer& dst, uint64_t dstOffset, uint64_t size, const void* data)
{
  nvdx12::cmdUpdateBuffer(cmd, ctx.uploadRing(), dst, dstOffset, size, data);
}

void cmdFillBuffer(CommandList cmd, Context& ctx, const Buffer& dst, uint64_t offset, uint64_t size, uint32_t value)
{
  ctx.builtinKernels().cmdFillBuffer(cmd, dst, offset, size, value);
}

void cmdBlitImage(CommandList cmd, Context& ctx, Image& src, Image& dst, Filter filter, const Rect2D& dstRect)
{
  ctx.builtinKernels().cmdBlitImage(cmd, src, dst, filter, dstRect);
}

void cmdGenerateMipmaps(CommandList cmd, Context& ctx, Image& image)
{
  ctx.builtinKernels().cmdGenerateMipmaps(cmd, image);
}

ScopeCommandList::ScopeCommandList(Context& ctx)
    : nvdx12::ScopeCommandList(
        ctx.device(),
        [&ctx](ID3D12CommandList* cmd) {
          auto submit = [&ctx, cmd]() { ctx.submitAndWait(cmd); };
          if(ctx.mainThreadDispatch())
            ctx.mainThreadDispatch()(submit);
          else
            submit();
        },
        ctx.descriptorHeap())
{
}

HRESULT CommandContext::init(Context& ctx, const char* name)
{
  return nvdx12::CommandContext::init(ctx.device(), name);
}

}  // namespace dx12
