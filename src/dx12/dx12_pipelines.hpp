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

// Compute pipeline states, ray-tracing state objects and shader binding
// tables on the global root signature (docs/DX12_PORTING_GUIDE.md section 4, section 7),
// with the device-feature opt-ins filled in from the application's Context.

#include <nvdx12/pipeline.hpp>
#include <nvdx12/raytracing_pipeline.hpp>
#include <nvdx12/sbt_generator.hpp>

#include "dx12_common.hpp"
#include "dx12_resources.hpp"
#include "dx12_shaders.hpp"

namespace dx12 {

class Context;

using nvdx12::getGroupCounts;
using nvdx12::RayTracingPipelineCreateInfo;
using nvdx12::SBTGenerator;

// Compute PSO with the RayQuery opt-ins the device needs (opacity
// micromaps, clustered geometry) for shaders compiled below SM 6.9.
ComPtr<ID3D12PipelineState> createComputePipeline(Context& ctx, const ShaderBlob& blob, const char* debugName);

// Ray-tracing state object on the context's global root signature (used when
// createInfo.globalRootSignature is null), named `debugName`. The pipeline
// flags the device supports are added to createInfo.flags:
// ALLOW_OPACITY_MICROMAPS with opacity micromaps, and with clusters
// ALLOW_CLUSTERED_GEOMETRY, without which cluster hits are undefined
// (ClusterID() reports no cluster). Null after logging on failure.
ComPtr<ID3D12StateObject> createRayTracingPipeline(Context& ctx, const RayTracingPipelineCreateInfo& createInfo, const char* debugName);

}  // namespace dx12
