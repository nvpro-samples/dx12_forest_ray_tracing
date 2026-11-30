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

#pragma once

// Command recording helpers: the nvdx12 barriers, copies and command
// contexts, plus the forms that take the application's Context (upload
// ring, built-in kernels, dispatch signature and main-thread submission).

#include <nvdx12/barriers.hpp>
#include <nvdx12/builtin_kernels.hpp>
#include <nvdx12/commands.hpp>
#include <nvdx12/formats.hpp>

#include "dx12_common.hpp"
#include "dx12_resources.hpp"

namespace dx12 {

class Context;

using nvdx12::cmdImageBarrier;
using nvdx12::cmdMemoryBarrier;

using nvdx12::cmdCopyBuffer;
using nvdx12::cmdCopyBufferToImage;
using nvdx12::cmdCopyImage;
using nvdx12::cmdCopyImageRegion;
using nvdx12::cmdCopyImageToBuffer;
using nvdx12::Filter;
using nvdx12::mipLevels;
using nvdx12::Rect2D;

// ExecuteIndirect with Context::dispatchIndirectSignature over the 12-byte
// D3D12_DISPATCH_ARGUMENTS at `byteOffset` in `args`.
void cmdDispatchIndirect(CommandList cmd, Context& ctx, const Buffer& args, uint64_t byteOffset);

// Inline update through the context's upload ring.
void cmdUpdateBuffer(CommandList cmd, Context& ctx, const Buffer& dst, uint64_t dstOffset, uint64_t size, const void* data);

// Built-in kernels (see nvdx12::BuiltinKernels for the dispatch semantics).
void cmdFillBuffer(CommandList cmd, Context& ctx, const Buffer& dst, uint64_t offset, uint64_t size, uint32_t value);
// `dstRect` is the destination rectangle in pixels; the default selects the whole image.
void cmdBlitImage(CommandList cmd, Context& ctx, Image& src, Image& dst, Filter filter, const Rect2D& dstRect = {});
void cmdGenerateMipmaps(CommandList cmd, Context& ctx, Image& image);

// Single-time command list whose submit + wait goes through
// Context::mainThreadDispatch, so the render thread stays the only submitter.
class ScopeCommandList : public nvdx12::ScopeCommandList
{
public:
  explicit ScopeCommandList(Context& ctx);
};

// Allocator + list pair created on the application's context.
struct CommandContext : nvdx12::CommandContext
{
  HRESULT init(Context& ctx, const char* name);
};

}  // namespace dx12
