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

// ForestDx12 pipeline management -- compile, link, and tear down the compute
// pipelines that drive ForestDx12::writeInstances (one per PipelineType stage:
// cleanup partitions, update groups, register plants,
// propagate zone occupancy, allocate / finalize partitions, cleanup items,
// allocate near plants, write instances) plus the OMM bake pipeline.
//
// State for this TU:
//   - All forest compute pipelines and the OMM bake pipeline run on the
//     global root signature and consume push data.
//   - Per-dispatch state is pushed by Resources::cmdPushData: ShaderIO blocks
//     at the dispatch sites in forest_dx12_write_instances.cpp, the
//     ommlod_GpuOmmBakeConstants in forest_dx12_accel.cpp (OMM bake).
//   - Texture access (terrain heightmap + scene-wide textures) goes
//     through the shader-visible descriptor heap; ShaderIO carries heap slot
//     indices and the shader indexes ResourceDescriptorHeap at the point of use.
//   - The forest kernels trace nothing; the OMM bake TLAS travels in
//     ommlod_GpuOmmBakeConstants::tlasAddress, the stamp bake's in
//     ShaderIO::tlasAddress.
//
//   * getShaderFileName(PipelineType)  : enum -> .comp.hlsl filename
//                                        (TU-local).
//   * ForestDx12::recompilePipelines     : compiles every forest shader and
//                                        creates the compute PSOs.
//   * ForestDx12::initPipelines          : first-time pipeline creation
//                                        (forest compute + ommlod bake
//                                        context).
//   * ForestDx12::deinitPipelines        : symmetric teardown.

#include <algorithm>
#include <filesystem>

#include "nvutils/file_operations.hpp"
#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"

#include "forest_dx12.hpp"

static std::string getShaderFileName(ForestDx12::PipelineType type)
{
  switch(type)
  {
    case ForestDx12::e1CleanupPartitions:
      return "forest_1_cleanup_partitions.comp.hlsl";
    case ForestDx12::e2UpdateGroups:
      return "forest_2_update_groups.comp.hlsl";
    case ForestDx12::e3RegisterPlants:
      return "forest_3_register_plants.comp.hlsl";
    case ForestDx12::e3Z1PropagateZoneOccupancy:
      return "forest_3_z1_propagate_zone_occupancy.comp.hlsl";
    case ForestDx12::e3Z2AllocatePartitions:
      return "forest_3_z2_allocate_partitions.comp.hlsl";
    case ForestDx12::e3Z3FinalizePartitions:
      return "forest_3_z3_finalize_partitions.comp.hlsl";
    case ForestDx12::e4CleanupItems:
      return "forest_4_cleanup_items.comp.hlsl";
    case ForestDx12::e5AllocateNearPlants:
      return "forest_5_allocate_plants.comp.hlsl";
    case ForestDx12::e6WriteInstances:
      return "forest_6_write_instances.comp.hlsl";
    default:
      LOGE("Unknown pipeline type %d\n", int32_t(type));
      return "";
  }
}

// ommlod_dx12_recordBake hands the bake constants here; they ride the
// push-data ring and root parameter 0 like every other dispatch.
static void ommBakePushConstants(ID3D12GraphicsCommandList* cmd, const void* data, uint32_t size, void* userData)
{
  static_cast<Resources*>(userData)->cmdPushData(static_cast<dx12::CommandList>(cmd), data, size);
}

bool ForestDx12::recompilePipelines(Resources& res)
{
  nvutils::ScopedTimer timer("Compiling forest pipelines");

  // The forest shaders and the host must agree on the compile-time switches
  // that shape the PTLAS record streams: forest_6_write_instances keys its
  // UPDATE_INSTANCE branch off FOREST_PTLAS_UPDATE_PATH (accel_partitioned.hpp).
  const dx12::ShaderDefine defines[] = {{"FOREST_PTLAS_UPDATE_PATH", FOREST_PTLAS_UPDATE_PATH ? "1" : "0"}};

  // Every stage is compiled and created before any is replaced: a failure
  // keeps the previous set whole, so the passes never mix shader versions.
  std::array<dx12::ShaderBlob, ePipelineCount>                  modules;
  std::array<dx12::ComPtr<ID3D12PipelineState>, ePipelineCount> pipelines;
  for(uint32_t i = 0; i < ePipelineCount; i++)
  {
    const std::string shaderFileName = getShaderFileName(PipelineType(i));
    modules[i]                       = res.compileShader("forest/" + shaderFileName, "cs_6_6", "main", defines);
    if(!modules[i].valid())
      return false;
    pipelines[i] = res.createComputePipeline(modules[i], shaderFileName.c_str());
    if(pipelines[i] == nullptr)
      return false;
  }

  // The previous set may still be executing.
  if(m_pipelines[0] != nullptr)
    res.context->waitIdle();
  m_pipelines = std::move(pipelines);
  return true;
}

bool ForestDx12::initPipelines(Resources& res)
{
  if(!recompilePipelines(res))
  {
    return false;
  }

  // Build the dedicated pipeline that ommlod_dx12_recordBake dispatches: the library ships its bake kernel
  // as HLSL source so the consumer compiles it against its own shader toolchain.  Its includes resolve
  // through the libs/ommlod search paths Renderer::initShaderCompiler registers.
  {
    // Source tree first, like the renderer's search paths, then the packaged
    // layout next to the executable (what package.py emits).
    const std::filesystem::path exepath = nvutils::getExecutablePath().parent_path();
    const std::filesystem::path roots[] = {exepath / std::filesystem::path(TARGET_EXE_TO_SOURCE_DIRECTORY), exepath};

    std::filesystem::path srcDir;
    for(const std::filesystem::path& root : roots)
    {
      std::filesystem::path candidate = root / "libs/ommlod/shaders";
      std::error_code       ec;
      if(std::filesystem::exists(candidate / "ommlod_omm_bake.hlsl", ec))
      {
        srcDir = candidate;
        break;
      }
    }

    if(srcDir.empty())
    {
      LOGE(
          "ommlod_omm_bake.hlsl not found. Searched under:\n"
          "  %s\n"
          "  %s\n"
          "A packaged build needs libs/ommlod/shaders and libs/ommlod/include next to the "
          "executable (package.py copies them).\n",
          (roots[0] / "libs/ommlod/shaders").string().c_str(), (roots[1] / "libs/ommlod/shaders").string().c_str());
      return false;
    }

    const dx12::ShaderBlob blob = res.compileShader(srcDir / "ommlod_omm_bake.hlsl", "cs_6_6");
    if(!blob.valid())
    {
      LOGE("Failed to compile ommlod_omm_bake.hlsl\n");
      return false;
    }

    m_ommBakePipeline = res.createComputePipeline(blob, "ommlod_omm_bake");
    if(m_ommBakePipeline == nullptr)
    {
      return false;
    }
  }

  // The adapter stores the PSO, the root signature and the push callback; the
  // bake TLAS travels via constants.tlasAddress.
  m_ommBakeCtx =
      ommlod_dx12_createBakeContext(m_ommBakePipeline.Get(), res.context->globalRootSignature(), ommBakePushConstants, &res);
  if(m_ommBakeCtx == nullptr)
  {
    LOGE("Failed to create the ommlod DX12 bake context\n");
    return false;
  }
  return true;
}

void ForestDx12::deinitPipelines(Resources& /*res*/)
{
  if(m_ommBakeCtx)
  {
    ommlod_dx12_destroyBakeContext(m_ommBakeCtx);
    m_ommBakeCtx = nullptr;
  }
  m_ommBakePipeline.Reset();

  Resources::destroyPipelines(m_pipelines);
}
