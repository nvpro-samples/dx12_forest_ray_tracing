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

// Shader I/O of the displacement-map recentering kernel
// (shaders/terrain/normalize_displacement.comp.hlsl).
//
// CPU producer / dispatcher: src/scene/scene_dx12.cpp (SceneDx12::runDisplacementNormalizePasses),
// one push per pass.  Heap-only pipeline: the source and destination images
// are reached through heap slots, the reduction sum through an address.
#ifndef NORMALIZE_DISPLACEMENT_SHADERIO_H
#define NORMALIZE_DISPLACEMENT_SHADERIO_H

#ifndef __cplusplus
#include "shaderio_core.h"
#else
#include <cstdint>
namespace normalize_displacement_shaderio {
#endif

// One thread per texel; the host dispatches ceil(width / size) x height groups.
static const uint32_t NORMALIZE_DISP_WORKGROUP_SIZE = 256u;

// `mode` values: pass 0 accumulates the texel sum, pass 1 rewrites the texels.
static const uint32_t NORMALIZE_DISP_MODE_REDUCE    = 0u;
static const uint32_t NORMALIZE_DISP_MODE_NORMALIZE = 1u;

// Push-data block: the 8-byte address first, then 4-byte fields.
struct NormalizeDispPush
{
  uint64_t sumBufferAddress;  // uint32 holding the float bit pattern of the running sum
  uint32_t width;
  uint32_t height;
  uint32_t mode;          // NORMALIZE_DISP_MODE_*
  uint32_t srcImageSlot;  // heap SRV slot of the source displacement map
  uint32_t dstImageSlot;  // heap image slot of the R8 output (UAV at slot + 1)
};

#ifdef __cplusplus
}  // namespace normalize_displacement_shaderio
#endif

#endif  // NORMALIZE_DISPLACEMENT_SHADERIO_H
