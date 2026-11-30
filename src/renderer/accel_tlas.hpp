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

#pragma once

// Thin wrapper around a classic monolithic top-level acceleration structure
// (TLAS). Used as the debug/reference fallback path when AccelerationStructures::
// useRegularTlas is set; the default path goes through the partitioned
// TLAS in accel_partitioned.hpp instead. Both expose a similar
// size-query / set-buffers / build surface; AccelerationStructures and
// Renderer::buildAccelerationStructure pick one by useRegularTlas.

#include <cstdint>

#include "dx12/dx12_common.hpp"
#include "dx12/dx12_context.hpp"
#include "dx12/dx12_resources.hpp"
#include "dx12/dx12_accel.hpp"

class TopLevelAccelerationStructure
{
public:
  void init(dx12::Context* context) { m_context = context; }

  void deinit() { *this = {}; }

  struct BuildSizeQuery
  {
    uint32_t instanceCount;
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS buildFlags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE;
  };

  struct BuildSizeInfo
  {
    uint64_t accelerationStructureSize;
    uint64_t buildScratchSize;
  };

  struct Buffers
  {
    dx12::Buffer                buildScratch;
    dx12::AccelerationStructure accelerationStructure;  // traceable: owns the SRV slot behind shaderHandle()
  };

  // Returns the storage and scratch sizes needed to host a TLAS for
  // `instanceCount` instances under the given build flags.
  BuildSizeInfo getBuildSizes(const BuildSizeQuery& buildSizeQuery);

  inline void setBuffers(const Buffers& buffers) { m_buffers = buffers; }

  void setBuildFlags(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS flags) { m_buildFlags = flags; }

  // Records the build of `instanceCount` D3D12_RAYTRACING_INSTANCE_DESC
  // records at `instanceGpuAddress` (a GPU virtual address: the driver reads
  // them) into m_buffers.accelerationStructure.
  void build(dx12::CommandList cmd, D3D12_GPU_VIRTUAL_ADDRESS instanceGpuAddress, uint32_t instanceCount);

  dx12::Context* m_context = nullptr;
  Buffers        m_buffers;
  D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS m_buildFlags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE;
};
