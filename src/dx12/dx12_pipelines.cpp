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

#include "dx12_pipelines.hpp"

#include <nvutils/logger.hpp>

#include "dx12_context.hpp"

namespace dx12 {

// Numeric values: the public Agility SDK header lacks the clustered-geometry flags.
static constexpr D3D12_PIPELINE_STATE_FLAGS kRayQueryAllowOmm =
    D3D12_PIPELINE_STATE_FLAGS(0x80);  // ..._RAYQUERY_ALLOW_OPACITY_MICROMAPS_ON_PRE_SM69_SHADERS
static constexpr D3D12_PIPELINE_STATE_FLAGS kRayQueryAllowClusters =
    D3D12_PIPELINE_STATE_FLAGS(0x100);  // ..._RAYQUERY_ALLOW_CLUSTERED_GEOMETRY_ON_PRE_SM69_SHADERS
static constexpr D3D12_RAYTRACING_PIPELINE_FLAGS kAllowClusteredGeometry =
    D3D12_RAYTRACING_PIPELINE_FLAGS(0x800);  // D3D12_RAYTRACING_PIPELINE_FLAG_ALLOW_CLUSTERED_GEOMETRY

ComPtr<ID3D12PipelineState> createComputePipeline(Context& ctx, const ShaderBlob& blob, const char* debugName)
{
  // Compute shaders are compiled as cs_6_6; RayQuery against acceleration
  // structures with opacity micromaps or clusters needs these opt-ins below SM 6.9.
  D3D12_PIPELINE_STATE_FLAGS flags = D3D12_PIPELINE_STATE_FLAG_NONE;
  if(ctx.features().opacityMicromaps)
    flags |= kRayQueryAllowOmm;
  if(ctx.hasClustersAndPtlas())
    flags |= kRayQueryAllowClusters;
  ComPtr<ID3D12PipelineState> pipeline;
  if(FAILED(nvdx12::createComputePipeline(pipeline, ctx.device(), ctx.globalRootSignature(), blob, flags)))
  {
    LOGE("Compute pipeline %s: creation failed\n", debugName ? debugName : "");
    return pipeline;
  }
  setDebugName(pipeline.Get(), debugName);
  return pipeline;
}

ComPtr<ID3D12StateObject> createRayTracingPipeline(Context& ctx, const RayTracingPipelineCreateInfo& createInfo, const char* debugName)
{
  // The caller's flags are kept; the device opt-ins are added to them (the
  // flag is rejected on devices that do not support the feature).
  RayTracingPipelineCreateInfo info = createInfo;
  if(!info.globalRootSignature)
    info.globalRootSignature = ctx.globalRootSignature();
  if(ctx.features().opacityMicromaps)
    info.flags |= D3D12_RAYTRACING_PIPELINE_FLAG_ALLOW_OPACITY_MICROMAPS;
  if(ctx.hasClustersAndPtlas())
    info.flags |= kAllowClusteredGeometry;
  ComPtr<ID3D12StateObject> pipeline;
  if(FAILED(nvdx12::createRayTracingPipeline(pipeline, ctx.device(), info)))
  {
    LOGE("Ray tracing pipeline %s: creation failed\n", debugName ? debugName : "");
    return pipeline;
  }
  setDebugName(pipeline.Get(), debugName);
  return pipeline;
}

}  // namespace dx12
