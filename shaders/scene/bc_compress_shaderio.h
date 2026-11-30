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

// Shader I/O of the GPU BC1 / BC3 / BC4 / BC5 block compressor
// (shaders/scene/bc_compress.comp.hlsl).
//
// CPU producer / dispatcher: src/scene/scene_dx12.cpp (SceneDx12::dispatchBcMipChain),
// one push per mip level.  Heap-only pipeline: the source mip pyramid is read
// through a heap slot (texel fetches), the block stream through an address.
#ifndef BC_COMPRESS_SHADERIO_H
#define BC_COMPRESS_SHADERIO_H

#ifndef __cplusplus
#include "shaderio_core.h"
#else
#include <cstdint>
namespace bc_compress_shaderio {
#endif

// One thread per 4x4 block; the host dispatches ceil(blocksX / 8) x ceil(mip block rows / 8) groups.
static const uint32_t BC_COMPRESS_WORKGROUP_SIZE = 8u;

// `compressionMode` values.
static const uint32_t BC_COMPRESS_MODE_BC1 = 0u;
static const uint32_t BC_COMPRESS_MODE_BC3 = 1u;
static const uint32_t BC_COMPRESS_MODE_BC4 = 2u;
static const uint32_t BC_COMPRESS_MODE_BC5 = 3u;

// Push-data block (natural layout: 8-byte address first, then 4-byte fields).
struct BcCompressPush
{
  uint64_t outputBufferAddress;  // BC block stream (uint32 array) written by the shader
  int32_t  mipLevel;             // source mip, read with a texel fetch
  uint32_t texWidth;             // dimensions of that mip
  uint32_t texHeight;
  uint32_t blocksX;          // blocks per row of the output stream: the copy footprint's row pitch in blocks
                             // (at least the mip's block count; blocks past the mip clamp their fetches)
  uint32_t compressionMode;  // BC_COMPRESS_MODE_*
  uint32_t srcImageSlot;     // heap SRV slot of the source mip pyramid
  uint32_t srgbColor;        // 1 = RGB samples are linear and must be encoded to sRGB before BC1/BC3 packing
  uint32_t pad0;
};

#ifdef __cplusplus
}  // namespace bc_compress_shaderio
#endif

#endif  // BC_COMPRESS_SHADERIO_H
