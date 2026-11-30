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

// Partitioned TLAS and cluster wrappers: partitioned TLAS and cluster operations through
// ID3D12DeviceRaytracing2 / ID3D12CommandListRaytracing2; dx12::Context
// obtains the interfaces, everything else goes through these wrappers.
// Without cluster / PTLAS support (Context::hasClustersAndPtlas() false) every entry point records nothing
// and reports zero sizes; the first call logs a warning.

#include <cstdint>

#include "dx12_common.hpp"
#include "dx12_resources.hpp"

namespace dx12 {

class Context;

// ---- Partitioned TLAS ------------------------------------------------------------

struct PtlasSizeQuery
{
  uint32_t instanceCount{0};
  uint32_t partitionCount{0};
  uint32_t maxInstancesPerPartition{0};
  uint32_t maxInstancesInGlobalPartition{0};
  bool     allowPartitionTranslation{false};
  bool     preferFastTrace{false};  // mutually exclusive with preferFastBuild
  bool     preferFastBuild{false};
};

struct PtlasSizeInfo
{
  uint64_t accelerationStructureSize{0};
  uint64_t buildScratchSize{0};
};

// GPU-side records the instance-writing compute shaders append; the host
// only sizes and zero-initializes them.
using PtlasOperation      = D3D12_RTAS_PARTITIONED_TLAS_OPERATION;                      // Type, ArgCount, ArgData
using PtlasWriteInstance  = D3D12_RTAS_PARTITIONED_TLAS_OPERATION_WRITE_INSTANCE_ARGS;  // 104 bytes
using PtlasUpdateInstance = D3D12_RTAS_PARTITIONED_TLAS_OPERATION_UPDATE_INSTANCE_ARGS;
using PtlasTranslate      = D3D12_RTAS_PARTITIONED_TLAS_OPERATION_TRANSLATE_PARTITION_ARGS;

class PartitionedTlas
{
public:
  void init(Context* ctx) { m_ctx = ctx; }
  void deinit() { *this = {}; }

  // GetRTASOperationPrebuildInfo for the capacity in `query`. Zero sizes
  // without cluster / PTLAS support.
  PtlasSizeInfo getBuildSizes(const PtlasSizeQuery& query);

  // Records one ExecuteIndirectRTASOperations: `opCount` (GPU UINT) operations
  // read from `ops` (PtlasOperation array). `source` is the previous PTLAS
  // for an incremental update (same address as destination for in-place),
  // 0 for the initial build. The inputs desc must describe the same
  // capacity as the size query.
  void cmdBuild(CommandList               cmd,
                const PtlasSizeQuery&     capacity,
                D3D12_GPU_VIRTUAL_ADDRESS destination,
                D3D12_GPU_VIRTUAL_ADDRESS source,
                D3D12_GPU_VIRTUAL_ADDRESS scratch,
                D3D12_GPU_VIRTUAL_ADDRESS opCount,
                D3D12_GPU_VIRTUAL_ADDRESS ops);

private:
  static D3D12_RTAS_PARTITIONED_TLAS_INPUTS_DESC makeInputs(const PtlasSizeQuery& query);

  Context* m_ctx{nullptr};
};

// ---- Clusters ------------------------------------------------------------------------

// The cluster subset of D3D12_RTAS_OPERATION_TYPE, and the destination modes.
enum class ClusterOpType : uint32_t
{
  eBuildBlasFromClas      = D3D12_RTAS_OPERATION_TYPE_BUILD_BLAS_FROM_CLAS,
  eBuildClasFromTriangles = D3D12_RTAS_OPERATION_TYPE_BUILD_CLAS_FROM_TRIANGLES,
  eBuildTemplates         = D3D12_RTAS_OPERATION_TYPE_BUILD_CLUSTER_TEMPLATES_FROM_TRIANGLES,
  eInstantiateTemplates   = D3D12_RTAS_OPERATION_TYPE_INSTANTIATE_CLUSTER_TEMPLATES,
};

enum class ClusterOpMode : uint32_t
{
  eImplicitDestinations = D3D12_RTAS_OPERATION_MODE_IMPLICIT_DESTINATIONS,
  eExplicitDestinations = D3D12_RTAS_OPERATION_MODE_EXPLICIT_DESTINATIONS,
  eGetSizes             = D3D12_RTAS_OPERATION_MODE_GET_SIZES,
};

// Union of the per-type input descs plus the common cluster limits: one
// struct the terrain and forest code fill for every operation type.
struct ClusterOpInputs
{
  ClusterOpType              type{ClusterOpType::eBuildClasFromTriangles};
  ClusterOpMode              mode{ClusterOpMode::eImplicitDestinations};
  D3D12_RTAS_OPERATION_FLAGS flags{D3D12_RTAS_OPERATION_FLAG_NONE};
  uint32_t                   maxArgCount{0};  // ClusterLimits.MaxArgCount / MaxArgCount

  // Triangle inputs (CLAS / templates / instantiate): limits per build.
  D3D12_RTAS_CLUSTER_LIMITS limits{};
  D3D12_VERTEX_FORMAT vertexFormat{D3D12_VERTEX_FORMAT_FLOAT32_3};  // CLAS: VertexFormat; templates: VertexHintFormat; instantiate: VertexSourceFormat
  D3D12_VERTEX_FORMAT vertexInstantiationFormat{D3D12_VERTEX_FORMAT_FLOAT32_3};  // templates only
  D3D12_INDEX_FORMAT  indexFormat{D3D12_INDEX_FORMAT_UINT8};
  D3D12_INDEX_FORMAT  geometryIndexAndFlagsIndexFormat{D3D12_INDEX_FORMAT_NONE};
  D3D12_INDEX_FORMAT  opacityMicromapIndexFormat{D3D12_INDEX_FORMAT_NONE};
  uint32_t            minPositionTruncateBitCount{0};

  // BLAS-from-CLAS inputs.
  uint32_t maxTotalClasCount{0};
  uint32_t maxClasCountPerArg{0};
};

struct ClusterOpSizes
{
  uint64_t resultSize{0};  // total result memory for implicit destinations (0 for GET_SIZES / explicit)
  uint64_t scratchSize{0};
};

// GPU-side addresses of one indirect batch (D3D12_RTAS_BATCHED_OPERATION_DATA).
struct ClusterOpBatch
{
  D3D12_GPU_VIRTUAL_ADDRESS batchResult{0};  // implicit destinations output; 0 otherwise
  D3D12_GPU_VIRTUAL_ADDRESS batchScratch{0};
  D3D12_GPU_VIRTUAL_ADDRESS resultAddresses{0};  // UINT64 per arg: output (implicit) or input (explicit)
  uint32_t                  resultAddressStride{8};
  D3D12_GPU_VIRTUAL_ADDRESS resultSizes{0};       // UINT64 per arg, optional (required for GET_SIZES)
  uint32_t                  resultSizeStride{8};  // multiple of 8
  D3D12_GPU_VIRTUAL_ADDRESS args{0};              // per-type args array
  uint32_t                  argStride{0};
  D3D12_GPU_VIRTUAL_ADDRESS argCount{0};  // GPU UINT; 0 = every one of maxArgCount records
  D3D12_RTAS_OPERATION_ADDRESS_RESOLUTION_FLAGS addressResolution{D3D12_RTAS_OPERATION_ADDRESS_RESOLUTION_FLAG_NONE};
};

// Per-type argument records, written by compute shaders with the layouts in
// shaders/rtas_shaderio.h.
using ClusterTriangleArgs    = D3D12_RTAS_OPERATION_BUILD_CLAS_FROM_TRIANGLES_ARGS;
using ClusterTemplateArgs    = D3D12_RTAS_OPERATION_BUILD_CLUSTER_TEMPLATES_FROM_TRIANGLES_ARGS;
using ClusterInstantiateArgs = D3D12_RTAS_OPERATION_INSTANTIATE_CLUSTER_TEMPLATES_ARGS;
using ClusterBlasArgs        = D3D12_RTAS_OPERATION_BUILD_BLAS_FROM_CLAS_ARGS;

constexpr uint64_t kClasAlignment            = D3D12_RAYTRACING_CLAS_BYTE_ALIGNMENT;              // 128
constexpr uint64_t kClusterTemplateAlignment = D3D12_RAYTRACING_CLUSTER_TEMPLATE_BYTE_ALIGNMENT;  // 32
constexpr uint64_t kClusterBlasAlignment     = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT;

class ClusterOperations
{
public:
  void init(Context* ctx) { m_ctx = ctx; }
  void deinit() { *this = {}; }

  // GetRTASOperationPrebuildInfo for `inputs`.
  ClusterOpSizes getBuildSizes(const ClusterOpInputs& inputs);

  // One ExecuteIndirectRTASOperations over the records in `batch`.
  void cmdBuild(CommandList cmd, const ClusterOpInputs& inputs, const ClusterOpBatch& batch);

  // Natural stride of the args record for `type`, for buffer sizing.
  static uint32_t argStride(ClusterOpType type);

private:
  // Fills the type-specific desc storage and returns the inputs struct
  // pointing at it; valid until the next call on this object.
  D3D12_RTAS_OPERATION_INPUTS makeInputs(const ClusterOpInputs& inputs);

  Context*                                            m_ctx{nullptr};
  D3D12_RTAS_CLUSTER_TRIANGLES_INPUTS_DESC            m_triangles{};
  D3D12_RTAS_CLUSTER_TEMPLATE_TRIANGLES_INPUTS_DESC   m_templates{};
  D3D12_RTAS_INSTANTIATE_CLUSTER_TEMPLATE_INPUTS_DESC m_instantiate{};
  D3D12_RTAS_CLAS_INPUTS_DESC                         m_clas{};
};

}  // namespace dx12
