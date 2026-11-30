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

// The process-wide shader-visible descriptor heaps (dx12::DescriptorHeapManager,
// declared with the resources) and the sampler pool (docs/DX12_PORTING_GUIDE.md section 3).

#include <nvdx12/descriptor_heap.hpp>
#include <nvdx12/sampler_pool.hpp>

#include "dx12_common.hpp"
#include "dx12_resources.hpp"

namespace dx12 {

using nvdx12::makeSamplerDesc;
using nvdx12::SamplerPool;

}  // namespace dx12
