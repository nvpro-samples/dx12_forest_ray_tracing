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

#include "dx12_rtas.hpp"

#include <atomic>

#include <nvutils/logger.hpp>

#include "dx12_context.hpp"

namespace dx12 {

namespace {

// Clusters / PTLAS absent: the wrappers record nothing; the first one to run logs a warning.
bool checkClustersAndPtlas(Context* ctx, const char* what)
{
  if(ctx && ctx->hasClustersAndPtlas())
    return true;
  static std::atomic<bool> warned{false};
  if(!warned.exchange(true))
    LOGW("%s: partitioned TLAS / clusters are not available on this device or SDK; operation skipped\n", what);
  return false;
}

}  // namespace

// ---- PartitionedTlas ----------------------------------------------------------------

D3D12_RTAS_PARTITIONED_TLAS_INPUTS_DESC PartitionedTlas::makeInputs(const PtlasSizeQuery& query)
{
  uint32_t flags = D3D12_RTAS_PARTITIONED_TLAS_FLAG_NONE;
  if(query.preferFastTrace)
    flags |= D3D12_RTAS_PARTITIONED_TLAS_FLAG_FAST_TRACE;
  else if(query.preferFastBuild)
    flags |= D3D12_RTAS_PARTITIONED_TLAS_FLAG_FAST_BUILD;
  if(query.allowPartitionTranslation)
    flags |= D3D12_RTAS_PARTITIONED_TLAS_FLAG_ENABLE_PARTITION_TRANSLATION;

  D3D12_RTAS_PARTITIONED_TLAS_INPUTS_DESC desc{};
  desc.Flags                             = static_cast<D3D12_RTAS_PARTITIONED_TLAS_FLAGS>(flags);
  desc.InstanceCount                     = query.instanceCount;
  desc.MaxInstancePerPartitionCount      = query.maxInstancesPerPartition;
  desc.PartitionCount                    = query.partitionCount;
  desc.MaxInstanceInGlobalPartitionCount = query.maxInstancesInGlobalPartition;
  return desc;
}

PtlasSizeInfo PartitionedTlas::getBuildSizes(const PtlasSizeQuery& query)
{
  if(!checkClustersAndPtlas(m_ctx, "PartitionedTlas::getBuildSizes"))
    return {};

  D3D12_RTAS_PARTITIONED_TLAS_INPUTS_DESC desc = makeInputs(query);
  D3D12_RTAS_OPERATION_INPUTS             inputs{};
  inputs.Type                       = D3D12_RTAS_OPERATION_TYPE_PARTITIONED_TLAS;
  inputs.pPartitionedTLASInputsDesc = &desc;

  D3D12_RTAS_OPERATION_PREBUILD_INFO info{};
  m_ctx->raytracing2Device()->GetRTASOperationPrebuildInfo(&inputs, &info);

  PtlasSizeInfo sizes;
  sizes.accelerationStructureSize = info.ResultDataMaxSizeInBytes;
  sizes.buildScratchSize          = info.ScratchDataSizeInBytes;
  return sizes;
}

void PartitionedTlas::cmdBuild(CommandList               cmd,
                               const PtlasSizeQuery&     capacity,
                               D3D12_GPU_VIRTUAL_ADDRESS destination,
                               D3D12_GPU_VIRTUAL_ADDRESS source,
                               D3D12_GPU_VIRTUAL_ADDRESS scratch,
                               D3D12_GPU_VIRTUAL_ADDRESS opCount,
                               D3D12_GPU_VIRTUAL_ADDRESS ops)
{
  if(!checkClustersAndPtlas(m_ctx, "PartitionedTlas::cmdBuild"))
    return;
  ComPtr<ID3D12CommandListRaytracing2> list = m_ctx->raytracing2CommandList(cmd);
  if(!list)
  {
    LOGW("PartitionedTlas::cmdBuild: command list has no ID3D12CommandListRaytracing2 interface\n");
    return;
  }

  D3D12_RTAS_PARTITIONED_TLAS_INPUTS_DESC inputsDesc = makeInputs(capacity);

  D3D12_RTAS_PARTITIONED_TLAS_OPERATION_DATA data{};
  data.SourceAccelerationStructureData  = source;
  data.DestAccelerationStructureData    = destination;
  data.ScratchAccelerationStructureData = scratch;
  data.IndirectPartitionedTlasOpCount   = opCount;
  data.IndirectPartitionedTlasOps       = ops;

  D3D12_RTAS_OPERATION_DESC desc{};
  desc.Inputs.Type                       = D3D12_RTAS_OPERATION_TYPE_PARTITIONED_TLAS;
  desc.Inputs.pPartitionedTLASInputsDesc = &inputsDesc;
  desc.pPartitionedTlasOperationData     = &data;
  list->ExecuteIndirectRTASOperations(1, &desc, D3D12_EXECUTE_INDIRECT_RTAS_OPERATIONS_FLAG_NONE);
}

// ---- ClusterOperations ---------------------------------------------------------------

uint32_t ClusterOperations::argStride(ClusterOpType type)
{
  switch(type)
  {
    case ClusterOpType::eBuildBlasFromClas:
      return sizeof(ClusterBlasArgs);
    case ClusterOpType::eBuildClasFromTriangles:
      return sizeof(ClusterTriangleArgs);
    case ClusterOpType::eBuildTemplates:
      return sizeof(ClusterTemplateArgs);
    case ClusterOpType::eInstantiateTemplates:
      return sizeof(ClusterInstantiateArgs);
  }
  return 0;
}

D3D12_RTAS_OPERATION_INPUTS ClusterOperations::makeInputs(const ClusterOpInputs& in)
{
  D3D12_RTAS_OPERATION_INPUTS inputs{};
  inputs.Type = static_cast<D3D12_RTAS_OPERATION_TYPE>(in.type);

  D3D12_RTAS_CLUSTER_LIMITS limits     = in.limits;
  limits.MaxArgCount                   = in.maxArgCount;
  const D3D12_RTAS_OPERATION_MODE mode = static_cast<D3D12_RTAS_OPERATION_MODE>(in.mode);

  switch(in.type)
  {
    case ClusterOpType::eBuildClasFromTriangles:
      m_triangles                                  = {};
      m_triangles.ClusterLimits                    = limits;
      m_triangles.Flags                            = in.flags;
      m_triangles.Mode                             = mode;
      m_triangles.VertexFormat                     = in.vertexFormat;
      m_triangles.IndexFormat                      = in.indexFormat;
      m_triangles.GeometryIndexAndFlagsIndexFormat = in.geometryIndexAndFlagsIndexFormat;
      m_triangles.OpacityMicromapIndexFormat       = in.opacityMicromapIndexFormat;
      m_triangles.MinPositionTruncateBitCount      = in.minPositionTruncateBitCount;
      inputs.pClusterTrianglesDesc                 = &m_triangles;
      break;

    case ClusterOpType::eBuildTemplates:
      m_templates                                  = {};
      m_templates.ClusterLimits                    = limits;
      m_templates.Flags                            = in.flags;
      m_templates.Mode                             = mode;
      m_templates.VertexHintFormat                 = in.vertexFormat;
      m_templates.VertexInstantiationFormat        = in.vertexInstantiationFormat;
      m_templates.IndexFormat                      = in.indexFormat;
      m_templates.GeometryIndexAndFlagsIndexFormat = in.geometryIndexAndFlagsIndexFormat;
      m_templates.OpacityMicromapIndexFormat       = in.opacityMicromapIndexFormat;
      inputs.pClusterTemplateTrianglesDesc         = &m_templates;
      break;

    case ClusterOpType::eInstantiateTemplates:
      m_instantiate                          = {};
      m_instantiate.ClusterLimits            = limits;
      m_instantiate.Flags                    = in.flags;
      m_instantiate.Mode                     = mode;
      m_instantiate.VertexSourceFormat       = in.vertexFormat;
      inputs.pInstantiateClusterTemplateDesc = &m_instantiate;
      break;

    case ClusterOpType::eBuildBlasFromClas:
      m_clas                    = {};
      m_clas.Flags              = in.flags;
      m_clas.MaxArgCount        = in.maxArgCount;
      m_clas.Mode               = mode;
      m_clas.MaxTotalClasCount  = in.maxTotalClasCount;
      m_clas.MaxClasCountPerArg = in.maxClasCountPerArg;
      inputs.pClasDesc          = &m_clas;
      break;
  }
  return inputs;
}

ClusterOpSizes ClusterOperations::getBuildSizes(const ClusterOpInputs& in)
{
  if(!checkClustersAndPtlas(m_ctx, "ClusterOperations::getBuildSizes"))
    return {};

  D3D12_RTAS_OPERATION_INPUTS        inputs = makeInputs(in);
  D3D12_RTAS_OPERATION_PREBUILD_INFO info{};
  m_ctx->raytracing2Device()->GetRTASOperationPrebuildInfo(&inputs, &info);

  ClusterOpSizes sizes;
  sizes.resultSize  = info.ResultDataMaxSizeInBytes;
  sizes.scratchSize = info.ScratchDataSizeInBytes;
  return sizes;
}

void ClusterOperations::cmdBuild(CommandList cmd, const ClusterOpInputs& in, const ClusterOpBatch& batch)
{
  if(!checkClustersAndPtlas(m_ctx, "ClusterOperations::cmdBuild"))
    return;
  ComPtr<ID3D12CommandListRaytracing2> list = m_ctx->raytracing2CommandList(cmd);
  if(!list)
  {
    LOGW("ClusterOperations::cmdBuild: command list has no ID3D12CommandListRaytracing2 interface\n");
    return;
  }

  D3D12_RTAS_BATCHED_OPERATION_DATA data{};
  data.AddressResolutionFlags              = batch.addressResolution;
  data.BatchResultData                     = batch.batchResult;
  data.BatchScratchData                    = batch.batchScratch;
  data.ResultAddressArray.StartAddress     = batch.resultAddresses;
  data.ResultAddressArray.StrideInBytes    = batch.resultAddressStride;
  data.ResultSizeArray.StartAddress        = batch.resultSizes;
  data.ResultSizeArray.StrideInBytes       = batch.resultSizeStride;
  data.IndirectArgumentArray.StartAddress  = batch.args;
  data.IndirectArgumentArray.StrideInBytes = batch.argStride ? batch.argStride : argStride(in.type);
  // GPU address of a UINT count; null builds every one of MaxArgCount records.
  data.IndirectArgumentArraySize           = batch.argCount;
  data.ToolsInfo                           = 0;

  D3D12_RTAS_OPERATION_DESC desc{};
  desc.Inputs                = makeInputs(in);
  desc.pBatchedOperationData = &data;
  list->ExecuteIndirectRTASOperations(1, &desc, D3D12_EXECUTE_INDIRECT_RTAS_OPERATIONS_FLAG_NONE);
}

}  // namespace dx12
