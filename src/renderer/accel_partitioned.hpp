/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// PartitionedAccelerationStructure — header-only helper around the D3D12
// partitioned TLAS (PTLAS) through dx12::PartitionedTlas.
//
// PTLAS organizes top-level instances into N spatial partitions plus one
// global partition (index D3D12_RTAS_PARTITIONED_TLAS_PARTITION_INDEX_GLOBAL_
// PARTITION). Per-frame work is split into GPU operations:
//
//   1. WRITE_INSTANCE  — populate `instanceWriteInfo` with the instance
//      records that should appear in the AS this frame; the count is
//      driven by compute shaders that fan out per scene-level subsystem
//      (forest / terrain / lights / aircraft / scattered).
//   2. (optional) TRANSLATE_PARTITION — set per-partition translation
//      vectors, used when partitions are kept world-relative but the camera
//      moves so that each partition's local origin can shift to keep
//      precision close to the eye.
//   3. (compiled out, see FOREST_PTLAS_UPDATE_PATH below) UPDATE_INSTANCE —
//      re-point the BLAS / hit-group offset of instances that are already
//      resident and did not move, instead of rewriting them.
//
// The operations are executed by ExecuteIndirectRTASOperations from the
// indirect buffers (`operationsInfo` + `operationsCount`); every address in
// those records is a GPU virtual address (docs/DX12_PORTING_GUIDE.md section 2, section 9).
//
// OMM wiring is orthogonal: instance records here reference BLAS addresses
// that may already have OMMs attached; OMM descriptor build happens at BLAS
// time in buildOmmDescsForGeometry() (src/forest/forest_dx12_accel.cpp). PTLAS
// itself is OMM-agnostic.

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include <nvdx12/uploader_interface.hpp>

#include "dx12/dx12_common.hpp"
#include "dx12/dx12_context.hpp"
#include "dx12/dx12_resources.hpp"
#include "dx12/dx12_commands.hpp"
#include "dx12/dx12_rtas.hpp"


// Opt-in workaround for drivers that require out-of-place PTLAS updates.
// D3D12 permits in-place updates, which avoid allocating a second full-size
// PTLAS. Override to 1 at compile time only when testing such a workaround.
#ifndef DXFOREST_ENABLE_PTLAS_PING_PONG
#define DXFOREST_ENABLE_PTLAS_PING_PONG 0
#endif

// PTLAS update path. Resident instances that keep their partition and
// transform (typically a LOD switch) are refreshed with UPDATE_INSTANCE
// records that re-point BLAS and hit-group offset instead of being rewritten,
// and the build may use the smaller update scratch. Compiled out: the path
// loses the device on hybrid systems, and the forest, its only writer, frees
// a plant's items on every LOD switch, so its `useUpdate` test never holds
// (see forest_6_write_instances). Everything that exists only for it is behind this switch
// (update fields here and in acceleration_structures.*, the UPDATE_INSTANCE
// op slot in Renderer::resetPtlasOpsIfNeeded, ForestDx12's update targets and
// the shader branch). ForestDx12::recompilePipelines() forwards the value to the
// shader as the macro of the same name; re-validate on the target drivers
// before enabling.
#ifndef FOREST_PTLAS_UPDATE_PATH
#define FOREST_PTLAS_UPDATE_PATH 0
#endif


class PartitionedAccelerationStructure
{
public:
  void init(dx12::Context* context)
  {
    m_context = context;
    m_ptlas.init(context);
  }

  void deinit() { *this = {}; }

  // PTLAS description used to query the build sizes
  struct BuildSizeQuery
  {
    // Total number of instances
    uint32_t instanceCount;
    // Total number of partitions
    uint32_t partitionCount;
    // Maximum number of instances in any given partition
    uint32_t maxInstancesPerPartition;
    // Maximum number of instances in the global partition (index ~0u), which typically holds dynamic objects
    // that cannot easily be organized spatially
    uint32_t maxInstancesInGlobalPartition;
    // Maximum number of instance write records consumed by one indirect
    // build/update. This can exceed instanceCount when multiple subsystems
    // emit removals and replacements in the same frame.
    uint32_t maxInstanceWriteCount{0};
#if FOREST_PTLAS_UPDATE_PATH
    // Maximum number of instance update records consumed by one indirect
    // build/update. Defaults to instanceCount when updates are enabled.
    uint32_t maxInstanceUpdateCount{0};
#endif
    // Maximum number of simultaneous operations to perform on the AS: up to one each for instance writes,
    // partition writes and instance updates (the app passes 3).
    uint32_t maxOperations;
    // Build flags for the acceleration structure; only the PREFER_FAST_TRACE /
    // PREFER_FAST_BUILD bits reach the PTLAS inputs.
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS buildFlags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE;
#if FOREST_PTLAS_UPDATE_PATH
    // If true, allow a fast path for updating the BLAS underlying the instances
    bool allowInstanceUpdate{false};
#endif
    // If true, allow using per-partition translation vectors
    bool allowPartitionTranslation{false};
  };


  // Size information for the PTLAS buffers
  struct BuildSizeInfo
  {
    // Buffers for the actual build:
    //   Acceleration structure storage
    uint64_t accelerationStructureSize;
    //   Scratch memory used for AS build
    uint64_t buildScratchSize;
#if FOREST_PTLAS_UPDATE_PATH
    //   (Optional) Scratch memory used for AS update
    uint64_t updateScratchSize;
#endif

    // Auxiliary buffers holding build operations, instance and partition info:
    //   Operations to perform on the AS (write, update of instances and partitions)
    uint64_t operationInfoSize;
    //   Number of operations to perform
    uint64_t operationCountSize;
    //   Instance information to write into the AS
    uint64_t instanceWriteInfoSize;
#if FOREST_PTLAS_UPDATE_PATH
    //   (Optional) Instance update information to update the BLAS of the instances
    uint64_t instanceUpdateInfoSize;
#endif
    //   (Optional) Partition information to write into the AS
    uint64_t partitionWriteInfoSize;
  };


  // Storage of the PTLAS along with its auxiliary buffers
  struct Buffers
  {
    // Buffers for the actual build:
    //   Active acceleration structure storage (latest build destination);
    //   traceable, so it owns the SRV slot behind shaderHandle()
    dx12::AccelerationStructure accelerationStructure;
#if DXFOREST_ENABLE_PTLAS_PING_PONG
    //   Staging/source acceleration structure storage (previous build output)
    dx12::AccelerationStructure accelerationStructurePrevious;
#endif
    //   Scratch memory used for AS build
    dx12::Buffer buildScratch;
#if FOREST_PTLAS_UPDATE_PATH
    //   (Optional) Scratch memory used for AS update
    dx12::Buffer updateScratch;
#endif

    // Auxiliary buffers holding build operations, instance and partition info:
    //   Operations to perform on the AS (write, update of instances and partitions)
    dx12::Buffer operationsInfo;
    //   Number of operations to perform
    dx12::Buffer operationsCount;
    //   Instance information to write into the partition AS
    dx12::Buffer instanceWriteInfo;
#if FOREST_PTLAS_UPDATE_PATH
    //   (Optional) Instance update information to update the BLAS of the instances
    dx12::Buffer instanceUpdateInfo;
#endif
    //   (Optional) Partition information to write into the AS
    dx12::Buffer partitionWriteInfo;
  };

  // Returns the sizes for the AS itself (storage + scratch) and for every
  // auxiliary buffer the indirect build needs (operations info/count,
  // per-instance write/update info, optional per-partition translation
  // info). Driver-provided sizes go through GetRTASOperationPrebuildInfo
  // (dx12::PartitionedTlas::getBuildSizes); the indirect-buffer sizes are
  // derived from the worst-case instance/operation counts in the query.
  BuildSizeInfo getBuildSizes(const BuildSizeQuery& buildSizeQuery)
  {
    BuildSizeInfo buildSizes{};

    m_capacity                               = {};
    m_capacity.instanceCount                 = buildSizeQuery.instanceCount;
    m_capacity.partitionCount                = buildSizeQuery.partitionCount;
    m_capacity.maxInstancesPerPartition      = buildSizeQuery.maxInstancesPerPartition;
    m_capacity.maxInstancesInGlobalPartition = buildSizeQuery.maxInstancesInGlobalPartition;
    m_capacity.allowPartitionTranslation     = buildSizeQuery.allowPartitionTranslation;
    m_capacity.preferFastTrace =
        (buildSizeQuery.buildFlags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE) != 0;
    m_capacity.preferFastBuild =
        !m_capacity.preferFastTrace
        && (buildSizeQuery.buildFlags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD) != 0;

    const dx12::PtlasSizeInfo ptlasSizeInfo = m_ptlas.getBuildSizes(m_capacity);

    buildSizes.accelerationStructureSize = ptlasSizeInfo.accelerationStructureSize;

    buildSizes.buildScratchSize = ptlasSizeInfo.buildScratchSize;
#if FOREST_PTLAS_UPDATE_PATH
    // D3D12 reports one scratch size for builds and updates alike.
    buildSizes.updateScratchSize = ptlasSizeInfo.buildScratchSize;
#endif
    buildSizes.operationInfoSize  = buildSizeQuery.maxOperations * sizeof(dx12::PtlasOperation);
    buildSizes.operationCountSize = sizeof(uint32_t);
    const uint32_t maxInstanceWriteCount =
        buildSizeQuery.maxInstanceWriteCount != 0 ? buildSizeQuery.maxInstanceWriteCount : buildSizeQuery.instanceCount;
    buildSizes.instanceWriteInfoSize = maxInstanceWriteCount * sizeof(dx12::PtlasWriteInstance);
#if FOREST_PTLAS_UPDATE_PATH
    const uint32_t maxInstanceUpdateCount =
        buildSizeQuery.maxInstanceUpdateCount != 0 ? buildSizeQuery.maxInstanceUpdateCount : buildSizeQuery.instanceCount;
    if(buildSizeQuery.allowInstanceUpdate)
    {
      buildSizes.instanceUpdateInfoSize = maxInstanceUpdateCount * sizeof(dx12::PtlasUpdateInstance);
    }
#endif
    if(buildSizeQuery.allowPartitionTranslation)
    {
      buildSizes.partitionWriteInfoSize = (buildSizeQuery.partitionCount + 1) * sizeof(dx12::PtlasTranslate);
    }
    return buildSizes;
  }


  void setBuffers(const Buffers& buffers)
  {
    m_buffers      = buffers;
    m_hasBuiltOnce = false;
  }


  const Buffers& getBuffers() const { return m_buffers; }

  // Append the instance write records, the optional per-partition translation
  // vectors and the indirect operation list to `uploader` (the operation count
  // is written into `cmd` directly); the caller flushes the uploads before
  // cmdBuild() reads operationsInfo.
  void uploadPtlasData(nvdx12::UploaderInterface*                   uploader,
                       dx12::CommandList                            cmd,
                       const std::vector<dx12::PtlasWriteInstance>& instances,
                       const std::vector<dx12::PtlasTranslate>&     partitions = {})
  {
    const uint32_t instanceCount = uint32_t(instances.size());

    uploadBuffer(uploader, m_buffers.instanceWriteInfo, instances);

    if(!partitions.empty())
    {
      uploadBuffer(uploader, m_buffers.partitionWriteInfo, partitions);
    }

    // At most two operations: the instance write, plus an optional partition
    // translation write. Even when instanceCount == 0 the WRITE_INSTANCE op is
    // kept with ArgCount=0 so the PTLAS build still materializes a valid
    // (empty) AS that later builds (and, with FOREST_PTLAS_UPDATE_PATH,
    // UPDATE_INSTANCE passes) can safely use as source.
    const uint32_t operationCount = partitions.empty() ? 1 : 2;
    dx12::cmdUpdateBuffer(cmd, *m_context, m_buffers.operationsCount, 0, sizeof(uint32_t), &operationCount);

    std::vector<dx12::PtlasOperation> srcOperations(operationCount);

    // Instance write
    srcOperations[0]                       = {};
    srcOperations[0].Type                  = D3D12_RTAS_PARTITIONED_TLAS_OPERATION_TYPE_WRITE_INSTANCE;
    srcOperations[0].ArgCount              = instanceCount;
    srcOperations[0].ArgData.StartAddress  = m_buffers.instanceWriteInfo.gpuAddress;
    srcOperations[0].ArgData.StrideInBytes = sizeof(dx12::PtlasWriteInstance);

    if(operationCount > 1)
    {
      // Partition write
      srcOperations[1]                       = {};
      srcOperations[1].Type                  = D3D12_RTAS_PARTITIONED_TLAS_OPERATION_TYPE_TRANSLATE_PARTITION;
      srcOperations[1].ArgCount              = uint32_t(partitions.size());
      srcOperations[1].ArgData.StartAddress  = m_buffers.partitionWriteInfo.gpuAddress;
      srcOperations[1].ArgData.StrideInBytes = sizeof(dx12::PtlasTranslate);
    }
    uploadBuffer(uploader, m_buffers.operationsInfo, srcOperations);
  }

  // Record the PTLAS build/update into `cmd`. The first build has no source;
  // subsequent builds update the PTLAS in place unless the opt-in ping-pong
  // workaround is enabled. With FOREST_PTLAS_UPDATE_PATH, `update` selects the
  // update scratch once the PTLAS has been built once.
#if FOREST_PTLAS_UPDATE_PATH
  void cmdBuild(dx12::CommandList cmd, bool update = false)
#else
  void cmdBuild(dx12::CommandList cmd)
#endif
  {
#if DXFOREST_ENABLE_PTLAS_PING_PONG
    if(m_hasBuiltOnce)
    {
      std::swap(m_buffers.accelerationStructure, m_buffers.accelerationStructurePrevious);
    }
    const D3D12_GPU_VIRTUAL_ADDRESS source = m_hasBuiltOnce ? m_buffers.accelerationStructurePrevious.gpuAddress : 0;
#else
    const D3D12_GPU_VIRTUAL_ADDRESS source = m_hasBuiltOnce ? m_buffers.accelerationStructure.gpuAddress : 0;
#endif
#if FOREST_PTLAS_UPDATE_PATH
    const bool                      canUseUpdateScratch = update && m_hasBuiltOnce && m_buffers.updateScratch;
    const D3D12_GPU_VIRTUAL_ADDRESS scratch =
        canUseUpdateScratch ? m_buffers.updateScratch.gpuAddress : m_buffers.buildScratch.gpuAddress;
#else
    const D3D12_GPU_VIRTUAL_ADDRESS scratch = m_buffers.buildScratch.gpuAddress;
#endif

    m_ptlas.cmdBuild(cmd, m_capacity, m_buffers.accelerationStructure.gpuAddress, source, scratch,
                     m_buffers.operationsCount.gpuAddress, m_buffers.operationsInfo.gpuAddress);
    m_hasBuiltOnce = true;
  }

private:
  template <typename T>
  void uploadBuffer(nvdx12::UploaderInterface* uploader, const dx12::Buffer& dst, const std::vector<T>& src)
  {
    if(src.size() > 0 && dst)
    {
      NVDX12_CHECK(uploader->appendBuffer(dst, 0, std::span<const T>(src)));
    }
  }

  // Storage buffers for acceleration structure and auxiliary data
  Buffers m_buffers;
  bool    m_hasBuiltOnce = false;

  // Capacity the PTLAS was sized with; the build must describe the same one.
  dx12::PtlasSizeQuery m_capacity{};

  dx12::PartitionedTlas m_ptlas;
  dx12::Context*        m_context = nullptr;
};
