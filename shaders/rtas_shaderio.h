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

// GPU-side records of the D3D12 ray-tracing API, laid out exactly like the
// API structs so compute shaders can write them with addrStore. The C++
// side static_asserts each against the SDK declaration.

#ifndef RTAS_SHADERIO_H
#define RTAS_SHADERIO_H

#ifdef __cplusplus
#include <cstdint>
#include <cstddef>
#include <d3d12.h>
namespace rtas_shaderio {
using D3D12_GPU_VIRTUAL_ADDRESS_T = uint64_t;
#else
#include "glsl_compat.h"
typedef uint64_t D3D12_GPU_VIRTUAL_ADDRESS_T;
#endif

// ---- Classic TLAS instance (D3D12_RAYTRACING_INSTANCE_DESC, 64 bytes) ------------
// Bit fields are packed by hand: word 12 = InstanceID:24 | InstanceMask:8,
// word 13 = InstanceContributionToHitGroupIndex:24 | Flags:8.
struct TlasInstanceDesc
{
  float    transform[12];  // row-major 3x4
  uint32_t idAndMask;
  uint32_t hitGroupAndFlags;
  D3D12_GPU_VIRTUAL_ADDRESS_T accelerationStructure;
};

#define TLAS_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE 0x1
#define TLAS_INSTANCE_FLAG_TRIANGLE_FRONT_COUNTERCLOCKWISE 0x2
#define TLAS_INSTANCE_FLAG_FORCE_OPAQUE 0x4
#define TLAS_INSTANCE_FLAG_FORCE_NON_OPAQUE 0x8
#define TLAS_INSTANCE_FLAG_FORCE_OMM_2_STATE 0x10
#define TLAS_INSTANCE_FLAG_DISABLE_OMMS 0x20

// ---- Partitioned TLAS -----------------------------------------------------------------
#define PTLAS_PARTITION_INDEX_GLOBAL 0xffffffffu
#define PTLAS_OP_WRITE_INSTANCE 0
#define PTLAS_OP_UPDATE_INSTANCE 1
#define PTLAS_OP_TRANSLATE_PARTITION 2

// D3D12_RTAS_PARTITIONED_TLAS_OPERATION (24 bytes). The instance writers
// atomically increment `argCount`; the host hands them its address.
struct PtlasOperation
{
  uint32_t                    type;
  uint32_t                    argCount;
  D3D12_GPU_VIRTUAL_ADDRESS_T argData;
  uint64_t                    argStride;
};

// D3D12_RTAS_PARTITIONED_TLAS_OPERATION_WRITE_INSTANCE_ARGS (104 bytes).
struct PtlasWriteInstance
{
  float                       transform[12];  // row-major 3x4
  uint32_t                    instanceID;
  uint32_t                    instanceMask;
  uint32_t                    instanceContributionToHitGroupIndex;
  uint32_t                    instanceFlags;
  D3D12_GPU_VIRTUAL_ADDRESS_T accelerationStructure;
  uint32_t                    instanceIndex;
  uint32_t                    partitionIndex;
  float                       explicitAabbMin[3];
  float                       explicitAabbMax[3];
};

#define PTLAS_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE 0x1
#define PTLAS_INSTANCE_FLAG_TRIANGLE_FRONT_COUNTERCLOCKWISE 0x2
#define PTLAS_INSTANCE_FLAG_FORCE_OPAQUE 0x4
#define PTLAS_INSTANCE_FLAG_FORCE_NON_OPAQUE 0x8
#define PTLAS_INSTANCE_FLAG_FORCE_OMM_2_STATE 0x10
#define PTLAS_INSTANCE_FLAG_DISABLE_OMMS 0x20
#define PTLAS_INSTANCE_FLAG_ENABLE_EXPLICIT_AABB 0x40

// D3D12_RTAS_PARTITIONED_TLAS_OPERATION_UPDATE_INSTANCE_ARGS (16 bytes).
struct PtlasUpdateInstance
{
  uint32_t                    instanceIndex;
  uint32_t                    instanceContributionToHitGroupIndex;
  D3D12_GPU_VIRTUAL_ADDRESS_T accelerationStructure;
};

// D3D12_RTAS_PARTITIONED_TLAS_OPERATION_TRANSLATE_PARTITION_ARGS (16 bytes).
struct PtlasTranslatePartition
{
  uint32_t partitionIndex;
  float    translation[3];
};

// ---- Clusters ------------------------------------------------------------------------------
// D3D12_RTAS_OPERATION_BUILD_CLAS_FROM_TRIANGLES_ARGS (80 bytes). The
// 16-bit pairs are packed into uints: word 2 = triangleCount | uniqueVertexCount << 16,
// word 5 = vertexBufferStride | indexBufferStride << 16,
// word 6 = ommIndexBufferStride | geometryIndexAndFlagsArrayStride << 16,
// word 7 = positionTruncateBitCount | reserved << 16.
struct ClusterTriangleArgs
{
  uint32_t                    clusterID;
  uint32_t                    clusterFlags;
  uint32_t                    triangleCountAndUniqueVertexCount;
  uint32_t                    baseGeometryIndexAndFlags;
  uint32_t                    opacityMicromapBaseLocation;
  uint32_t                    vertexStrideAndIndexStride;
  uint32_t                    ommIndexStrideAndGeometryIndexStride;
  uint32_t                    positionTruncateBitCountAndReserved;
  D3D12_GPU_VIRTUAL_ADDRESS_T vertexBuffer;
  D3D12_GPU_VIRTUAL_ADDRESS_T indexBuffer;
  D3D12_GPU_VIRTUAL_ADDRESS_T geometryIndexAndFlagsArray;
  D3D12_GPU_VIRTUAL_ADDRESS_T geometryIndexAndFlagsIndexBuffer;
  D3D12_GPU_VIRTUAL_ADDRESS_T opacityMicromapArray;
  D3D12_GPU_VIRTUAL_ADDRESS_T opacityMicromapIndexBuffer;
};

// D3D12_RTAS_OPERATION_BUILD_CLUSTER_TEMPLATES_FROM_TRIANGLES_ARGS (96 bytes).
struct ClusterTemplateArgs
{
  ClusterTriangleArgs         triangles;
  D3D12_GPU_VIRTUAL_ADDRESS_T instantiationBoundingBoxLimit;
  uint32_t                    reservedFormatSpecific[2];  // Compressed1 header + padding, zero otherwise
};

// D3D12_RTAS_OPERATION_INSTANTIATE_CLUSTER_TEMPLATES_ARGS (32 bytes).
struct ClusterInstantiateArgs
{
  int32_t                     geometryIndexOffset;
  uint32_t                    clusterIdOffset;
  D3D12_GPU_VIRTUAL_ADDRESS_T clusterTemplate;
  D3D12_GPU_VIRTUAL_ADDRESS_T vertexBuffer;
  uint64_t                    vertexBufferStride;
};

// D3D12_RTAS_OPERATION_BUILD_BLAS_FROM_CLAS_ARGS (16 bytes).
struct ClusterBlasArgs
{
  uint32_t                    clasAddressCount;
  uint32_t                    clasAddressStride;
  D3D12_GPU_VIRTUAL_ADDRESS_T clasAddressArray;
};

#ifdef __cplusplus
static_assert(sizeof(TlasInstanceDesc) == sizeof(D3D12_RAYTRACING_INSTANCE_DESC), "TLAS instance layout");
static_assert(sizeof(PtlasOperation) == sizeof(D3D12_RTAS_PARTITIONED_TLAS_OPERATION), "PTLAS operation layout");
static_assert(offsetof(PtlasOperation, argCount) == offsetof(D3D12_RTAS_PARTITIONED_TLAS_OPERATION, ArgCount), "PTLAS argCount offset");
static_assert(sizeof(PtlasWriteInstance) == sizeof(D3D12_RTAS_PARTITIONED_TLAS_OPERATION_WRITE_INSTANCE_ARGS), "PTLAS write layout");
static_assert(offsetof(PtlasWriteInstance, partitionIndex) == offsetof(D3D12_RTAS_PARTITIONED_TLAS_OPERATION_WRITE_INSTANCE_ARGS, PartitionIndex), "PTLAS partition offset");
static_assert(sizeof(PtlasUpdateInstance) == sizeof(D3D12_RTAS_PARTITIONED_TLAS_OPERATION_UPDATE_INSTANCE_ARGS), "PTLAS update layout");
static_assert(sizeof(PtlasTranslatePartition) == sizeof(D3D12_RTAS_PARTITIONED_TLAS_OPERATION_TRANSLATE_PARTITION_ARGS), "PTLAS translate layout");
static_assert(sizeof(ClusterTriangleArgs) == sizeof(D3D12_RTAS_OPERATION_BUILD_CLAS_FROM_TRIANGLES_ARGS), "CLAS args layout");
static_assert(sizeof(ClusterTemplateArgs) == sizeof(D3D12_RTAS_OPERATION_BUILD_CLUSTER_TEMPLATES_FROM_TRIANGLES_ARGS), "template args layout");
static_assert(sizeof(ClusterInstantiateArgs) == sizeof(D3D12_RTAS_OPERATION_INSTANTIATE_CLUSTER_TEMPLATES_ARGS), "instantiate args layout");
static_assert(sizeof(ClusterBlasArgs) == sizeof(D3D12_RTAS_OPERATION_BUILD_BLAS_FROM_CLAS_ARGS), "cluster BLAS args layout");
}  // namespace rtas_shaderio
#else
// Pack helper for the 16-bit pairs.
uint pack16x2(uint lo, uint hi)
{
  return (lo & 0xFFFFu) | (hi << 16);
}
// Classic instance words.
uint tlasPackIdAndMask(uint instanceId, uint mask)
{
  return (instanceId & 0x00FFFFFFu) | (mask << 24);
}
uint tlasPackHitGroupAndFlags(uint hitGroupIndex, uint flags)
{
  return (hitGroupIndex & 0x00FFFFFFu) | (flags << 24);
}
#endif

#endif  // RTAS_SHADERIO_H
