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

#include "accel_buildinfo.hpp"

#include <glm/glm.hpp>
#include <nvutils/logger.hpp>

#include "dx12/dx12_commands.hpp"
#include "resources.hpp"

dx12::AccelerationStructure buildTriangleBlas(Resources&                res,
                                              D3D12_GPU_VIRTUAL_ADDRESS vertexAddress,
                                              uint32_t                  vertexCount,
                                              D3D12_GPU_VIRTUAL_ADDRESS indexAddress,
                                              uint32_t                  triangleCount)
{
  dx12::AccelerationStructure blas{};
  if(vertexCount == 0 || triangleCount == 0)
  {
    LOGE("buildTriangleBlas: empty geometry (%u vertices, %u triangles)\n", vertexCount, triangleCount);
    return blas;
  }

  // Opaque: no ray invokes the any-hit shader.
  const D3D12_RAYTRACING_GEOMETRY_DESC geometry =
      dx12::makeTriangleGeometry(vertexAddress, sizeof(glm::vec3), vertexCount, indexAddress, DXGI_FORMAT_R32_UINT,
                                 triangleCount * 3, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE);

  dx12::AccelerationStructureBuildData buildData{};
  buildData.asType = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
  buildData.addGeometry(geometry);
  // With Shader Model 6.10 the hit shaders fetch vertex positions from the BLAS
  // (TriangleObjectPositions), which needs ALLOW_DATA_ACCESS on every BLAS.
  const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS buildFlags =
      D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE
      | (res.context->features().shaderModel610 ? D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_DATA_ACCESS :
                                               D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE);
  const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO sizeInfo = buildData.finalizeGeometry(res.context->device(), buildFlags);

  if(FAILED(res.allocator->createAcceleration(blas, buildData.makeCreateInfo())))
  {
    LOGE("buildTriangleBlas: failed to create a %llu byte acceleration structure\n",
         static_cast<unsigned long long>(sizeInfo.ResultDataMaxSizeInBytes));
    return {};
  }
  dx12::setDebugName(blas.buffer.buffer.Get(), "triangle BLAS");

  // Buffers are placed on at least 256 bytes, so the 256-byte scratch
  // alignment the API requires is always met.
  dx12::Buffer scratchBuffer;
  if(FAILED(NVDX12_FAIL_REPORT(res.allocator->createBuffer(scratchBuffer, sizeInfo.ScratchDataSizeInBytes))))
  {
    res.allocator->destroyAcceleration(blas);
    return {};
  }
  dx12::setDebugName(scratchBuffer.buffer.Get(), "triangle BLAS scratch");

  {
    dx12::ScopeCommandList cmd(*res.context);
    buildData.cmdBuildAccelerationStructure(cmd, blas.gpuAddress, scratchBuffer.gpuAddress);
  }

  res.allocator->destroyBuffer(scratchBuffer);
  return blas;
}
