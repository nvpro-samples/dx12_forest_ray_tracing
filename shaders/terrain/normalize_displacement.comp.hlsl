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

// normalize_displacement: zero-mean a displacement texture
// ========================================================
//
// One-shot offline two-pass kernel that recenters a displacement map
// around 0.5. The same shader runs in two modes selected by the
// `mode` push data field:
//
//   mode 0 (reduction): each group reduces 256 texels of one row via
//                       shared memory, then CAS-loops a float atomic add
//                       into totalSumBits. No CPU readback needed.
//   mode 1 (normalize): rereads the accumulated sum, computes
//                       offset = 0.5 - mean, writes (texel + offset)
//                       clamped to [0,1] into the R8 dstImage.
//
// totalSumBits holds the float bit pattern: the host clears it to 0 before
// mode 0 and runs mode 1 after a barrier.
//
// Dispatch shape: ceil(width / NORMALIZE_DISP_WORKGROUP_SIZE) x height groups
// (one row per group row: D3D12 caps each dimension at 65535 groups).

// Heap-only pipeline: the host pushes the source image's heap slot, the
// destination image slot and the sum-buffer address through the NormalizeDispPush block shared with src/scene/scene_dx12.cpp
// (terrain/normalize_displacement_shaderio.h).

#include "shaderio_core.h"
#include "heap_resources.h"
#include "terrain/normalize_displacement_shaderio.h"

PUSH_DATA(NormalizeDispPush, pc);

// The running sum lives in the first dword of the sum buffer.
#define TOTAL_SUM_BITS_OFFSET 0u

groupshared float sharedSum[NORMALIZE_DISP_WORKGROUP_SIZE];

COMPUTE_ENTRY(main, NORMALIZE_DISP_WORKGROUP_SIZE, 1, 1)
{
  ivec2    coord    = ivec2(gl_GlobalInvocationID.x, gl_WorkGroupID.y);
  bool     inBounds = uint32_t(coord.x) < pc.width;
  uint32_t lid      = gl_LocalInvocationID.x;

  if(pc.mode == NORMALIZE_DISP_MODE_REDUCE)
  {
    float v = 0.0;
    if(inBounds)
      v = HEAP_TEX_FETCH_2D(pc.srcImageSlot, coord, 0).r;

    sharedSum[lid] = v;
    GroupMemoryBarrierWithGroupSync();

    for(uint32_t s = NORMALIZE_DISP_WORKGROUP_SIZE / 2u; s > 0u; s >>= 1u)
    {
      if(lid < s)
        sharedSum[lid] += sharedSum[lid + s];
      GroupMemoryBarrierWithGroupSync();
    }

    if(lid == 0u)
      addrAtomicAddFloat(pc.sumBufferAddress, TOTAL_SUM_BITS_OFFSET, sharedSum[0]);
  }
  else
  {
    if(!inBounds)
      return;

    float avg    = uintBitsToFloat(addrLoadAt<uint32_t>(pc.sumBufferAddress, TOTAL_SUM_BITS_OFFSET)) / float(pc.width * pc.height);
    float offset = 0.5 - avg;

    float v = HEAP_TEX_FETCH_2D(pc.srcImageSlot, coord, 0).r;
    v       = clamp(v + offset, 0.0, 1.0);
    HEAP_IMG_STORE_WO(pc.dstImageSlot, coord, vec4(v, 0.0, 0.0, 0.0));
  }
}
