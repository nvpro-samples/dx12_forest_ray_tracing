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

// Regular (non-partitioned) TLAS wrapper. getBuildSizes() and build() are thin
// wrappers over dx12::AccelerationStructureBuildData configured with a single
// instance array pointing at the caller-provided instance descriptor buffer.

#include "accel_tlas.hpp"

// Records only the build itself: the caller (Renderer::buildAccelerationStructure)
// issues the post-build global barrier that orders the build against the
// ray-tracing dispatch.
void TopLevelAccelerationStructure::build(dx12::CommandList cmd, D3D12_GPU_VIRTUAL_ADDRESS instanceGpuAddress, uint32_t instanceCount)
{
  dx12::AccelerationStructureBuildData buildData;
  buildData.asType = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
  buildData.setInstances(instanceGpuAddress, instanceCount);
  buildData.finalizeGeometry(m_context->device(), m_buildFlags);

  buildData.cmdBuildAccelerationStructure(cmd, m_buffers.accelerationStructure.gpuAddress, m_buffers.buildScratch.gpuAddress);
}

TopLevelAccelerationStructure::BuildSizeInfo TopLevelAccelerationStructure::getBuildSizes(const BuildSizeQuery& buildSizeQuery)
{
  // The prebuild query only looks at the instance count; the array address
  // is supplied by build().
  dx12::AccelerationStructureBuildData buildData;
  buildData.asType = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
  buildData.setInstances(0, buildSizeQuery.instanceCount);

  const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO& sizeInfo =
      buildData.finalizeGeometry(m_context->device(), buildSizeQuery.buildFlags);

  BuildSizeInfo buildSizeInfo{};
  buildSizeInfo.buildScratchSize          = sizeInfo.ScratchDataSizeInBytes;
  buildSizeInfo.accelerationStructureSize = sizeInfo.ResultDataMaxSizeInBytes;

  return buildSizeInfo;
}
