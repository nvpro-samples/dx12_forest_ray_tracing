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

// Shared "everything every subsystem needs" struct + a few helpers that
// don't have a better home:
//   - MemoryTracker   : per-resource VRAM accounting for the UI panel,
//                       grouped by category (PTLAS, Instance, LOD0, LOD1+, OMM).
//   - Resources       : non-owning pointer bag passed into every init/deinit
//                       (context, allocator, uploader, sampler pool, shader
//                       compiler, descriptor heap, scene-level managers,
//                       memory tracker) plus the compute-pipeline, push-data
//                       and upload-flush helpers.
//   - BufferRanges    : sub-allocator helper for packing several aligned
//                       sub-ranges into a single dx12::Buffer.
//
// Single-time command lists are dx12::ScopeCommandList(*res.context); the
// destructor hands the submit to the render thread through the
// LoadingScreen dispatcher installed on the context.

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <span>
#include <string>
#include <vector>
#include <glm/glm.hpp>

#include "imgui.h"

#include "nvutils/logger.hpp"
#include "nvutils/alignment.hpp"

#include <nvdx12/async_uploader.hpp>

#include "dx12/dx12_common.hpp"
#include "dx12/dx12_context.hpp"
#include "dx12/dx12_resources.hpp"
#include "dx12/dx12_descriptor_heap.hpp"
#include "dx12/dx12_commands.hpp"
#include "dx12/dx12_shaders.hpp"
#include "dx12/dx12_pipelines.hpp"

// Tracks every named GPU/host allocation the demo makes so the UI panel can
// show a sortable table and per-category totals. The category tags are the
// primary point of this class: they let us answer "how much VRAM is the
// PTLAS/instance pool/per-LOD geometry/OMM data costing right now?" which is
// the dominant memory question for forest-scale RT.
struct MemoryTracker
{
  enum ResourceType
  {
    eDeviceBuffer,
    eDeviceImage,
    eHostBuffer
  };

  enum ResourceCategory
  {
    eCategoryNone = 0,
    eCategoryPtlasData,
    eCategoryInstanceData,
    eCategoryLod0,
    eCategoryLod1AndAbove,
    eCategoryOmm,
    eResourceCategoryCount
  };

  struct Resource
  {
    ResourceType     type{eDeviceBuffer};
    uint64_t         size{0ull};
    ResourceCategory resourceCategory{eCategoryNone};
  };

  std::map<std::string, Resource> resources;

  // Sum of every resource that is tagged with a non-eCategoryNone category.
  // Drives the headline "total RT memory" UI line.
  size_t rayTracingAccumulatedSize                     = 0ull;
  size_t resourceCategorySizes[eResourceCategoryCount] = {};

  bool sortBySize = true;

  inline void reset()
  {
    resources.clear();
    rayTracingAccumulatedSize = 0ull;
    for(int32_t i = 0; i < eResourceCategoryCount; i++)
      resourceCategorySizes[i] = 0ull;
  }

  inline void addResource(std::string name, Resource r)
  {
    if(name == "")
      return;
    auto [it, inserted] = resources.try_emplace(std::move(name), r);
    if(!inserted)
    {
      assert(it->second.type == r.type);
      it->second.size += r.size;
    }
    const ResourceCategory cat = it->second.resourceCategory;
    if(cat != eCategoryNone)
    {
      rayTracingAccumulatedSize += r.size;
      resourceCategorySizes[cat] += r.size;
    }
  }

  inline void removeResource(std::string name, size_t freed = ~(0ull))
  {
    auto existing = resources.find(name);
    if(existing == resources.end())
      return;
    size_t subtract = std::min(existing->second.size, freed);
    if(existing->second.resourceCategory != eCategoryNone)
    {
      rayTracingAccumulatedSize -= subtract;
      resourceCategorySizes[existing->second.resourceCategory] -= subtract;
    }
    if(existing->second.size > freed)
    {
      existing->second.size -= freed;
    }
    else
    {
      resources.erase(existing);
    }
  }

  struct ResourceWithName
  {
    Resource    r;
    std::string n;
  };
  // Comparator for sorting resources by size in descending order
  static inline bool compareBySize(const ResourceWithName& a, const ResourceWithName& b) { return a.r.size > b.r.size; }

  inline void onUIRender()
  {
    size_t deviceTotal = 0;
    size_t hostTotal   = 0;

    if(ImGui::CollapsingHeader("Memory tracker"))
    {
      ImGui::Text("Ray-tracing data total: %d MB", static_cast<int32_t>(rayTracingAccumulatedSize / (1024ull * 1024ull)));
      ImGui::Text("Per category: PTLAS %d MB | Instance %d MB | LOD 0 %d MB | LOD 1+ %d MB | OMM %d MB",
                  static_cast<int32_t>(resourceCategorySizes[eCategoryPtlasData] / (1024ull * 1024ull)),
                  static_cast<int32_t>(resourceCategorySizes[eCategoryInstanceData] / (1024ull * 1024ull)),
                  static_cast<int32_t>(resourceCategorySizes[eCategoryLod0] / (1024ull * 1024ull)),
                  static_cast<int32_t>(resourceCategorySizes[eCategoryLod1AndAbove] / (1024ull * 1024ull)),
                  static_cast<int32_t>(resourceCategorySizes[eCategoryOmm] / (1024ull * 1024ull)));
      ImGui::SameLine();
      ImGui::TextDisabled("(?)");
      if(ImGui::IsItemHovered())
      {
        ImGui::SetTooltip("Table columns: P = PTLAS data, I = instance data, 0 = LOD 0, 1+ = LOD 1+, O = OMM");
      }

      if(ImGui::Button("Export CSV"))
      {
        std::ofstream out("memory.csv");
        if(!out.is_open())
        {
          LOGE("Cannot write memory.csv in the working directory\n");
        }
        else
        {
          for(auto& r : resources)
            out << "\"" << r.first << "\"," << r.second.size << std::endl;
        }
      }

      ImGui::Checkbox("Sort by size", &sortBySize);

      if(ImGui::BeginTable("MemoryTable", 8, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg))
      {
        ImGui::TableSetupColumn("Resource\nname", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Type", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Size (MB)", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("P", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("I", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("0", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("1+", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("O", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableHeadersRow();

        std::vector<ResourceWithName> resourcesTable;
        resourcesTable.reserve(resources.size());
        for(const auto& pair : resources)
        {
          resourcesTable.push_back({pair.second, pair.first});
        }
        if(sortBySize)
        {
          std::sort(resourcesTable.begin(), resourcesTable.end(), compareBySize);
        }
        for(auto& r : resourcesTable)
        {
          std::string type;
          switch(r.r.type)
          {
            case eDeviceBuffer:
              type = "(D) Buffer";
              deviceTotal += r.r.size;
              break;
            case eDeviceImage:
              type = "(D) Image";
              deviceTotal += r.r.size;
              break;
            case eHostBuffer:
              type = "(H) Buffer";
              hostTotal += r.r.size;
              break;
          }

          if(r.r.size > 0)
          {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextUnformatted(r.n.c_str());
            ImGui::TableSetColumnIndex(1);
            ImGui::TextUnformatted(type.c_str());
            ImGui::TableSetColumnIndex(2);
            if(r.r.size >= 1024ull * 1024ull)
            {
              ImGui::Text("%d MB", static_cast<int32_t>(r.r.size / (1024ull * 1024ull)));
            }
            else
            {
              ImGui::Text("< 1 MB");
            }
            ImGui::TableSetColumnIndex(3);
            ImGui::Text("%s", (r.r.resourceCategory == eCategoryPtlasData) ? "X" : "");
            ImGui::TableSetColumnIndex(4);
            ImGui::Text("%s", (r.r.resourceCategory == eCategoryInstanceData) ? "X" : "");
            ImGui::TableSetColumnIndex(5);
            ImGui::Text("%s", (r.r.resourceCategory == eCategoryLod0) ? "X" : "");
            ImGui::TableSetColumnIndex(6);
            ImGui::Text("%s", (r.r.resourceCategory == eCategoryLod1AndAbove) ? "X" : "");
            ImGui::TableSetColumnIndex(7);
            ImGui::Text("%s", (r.r.resourceCategory == eCategoryOmm) ? "X" : "");
          }
        }

        ImGui::EndTable();
      }

      ImGui::Separator();
      ImGui::Text("Device total: %d MB", static_cast<int32_t>(deviceTotal / (1024ull * 1024ull)));
      ImGui::Text("Host total: %d MB", static_cast<int32_t>(hostTotal / (1024ull * 1024ull)));
    }
  }

  template <typename T>
  size_t getVectorSize(const T& v)
  {
    return v.size() * sizeof(v[0]);
  }
};

// Forward declarations for scene-level managers. Resources holds non-owning
// pointers to them: ownership lives in the top-level Renderer, but every
// subsystem that receives a Resources& can reach the managers without a
// dedicated parameter on each call. The Renderer must clear these pointers
// in deinit() before the manager objects are destroyed, otherwise dangling
// pointers will outlive the owning instances.
struct SceneDx12;
class ForestDx12;
class TerrainDx12;
class LightsDx12;
class WindDx12;
class AircraftDx12;
class ScatteredObjectsDx12;
class NoiseTexture;

// DXFOREST_NO_TRIFETCH=1 (diagnostic): the Shader Model 6.10 forest hit shaders
// read vertex positions from the geometry buffers instead of fetching them
// from the BLAS; terrain hits still fetch.
bool forestNoTrifetchEnv();

struct Resources
{
  dx12::Context*           context{nullptr};
  dx12::ResourceAllocator* allocator{nullptr};
  nvdx12::AsyncUploader*   uploader{nullptr};  // on the direct queue, flushed by flushUploads()
  dx12::SamplerPool*       samplerPool{nullptr};
  dx12::ShaderCompiler*    shaderCompiler{nullptr};
  // The process-wide descriptor heap; every heap-aware subsystem reaches it
  // through this pointer. Set once Renderer::runInitStage(kAlloc) has run.
  dx12::DescriptorHeapManager* resourceHeap{nullptr};
  dx12::Device* device() const { return context->device(); }

  MemoryTracker memoryTracker;

  // Headless runs set this: a shader that fails to compile or to become a
  // pipeline logs the diagnostics and exits the process with code 3 instead
  // of leaving a pass on its previous pipeline.
  bool shaderFailureIsFatal{false};
  // Logs `message` and ends the process with exit code 3 (shaderFailureIsFatal).
  [[noreturn]] void exitOnFatalShaderFailure(const std::string& message) const;

  // Scene-level manager views (non-owning; wired by the Renderer at init
  // time, cleared again in Renderer::deinit() before owners are destroyed).
  SceneDx12*            sceneDx12{nullptr};
  ForestDx12*           forestDx12{nullptr};
  TerrainDx12*          terrainDx12{nullptr};
  LightsDx12*           lightsDx12{nullptr};
  WindDx12*             windDx12{nullptr};
  AircraftDx12*         aircraftDx12{nullptr};
  ScatteredObjectsDx12* scatteredDx12{nullptr};
  NoiseTexture*         noiseTexture{nullptr};

  // On-disk DXIL cache of dx12::ShaderCompiler, keyed by preprocessed source
  // and compile arguments (defined in resources.cpp). initShaderCache points
  // the compiler at a directory under `cacheDir`; entries are written as they
  // are compiled, so deinitShaderCache only logs the hit / miss counts.
  void initShaderCache(const std::filesystem::path& cacheDir);
  void deinitShaderCache();

  // Creates a compute pipeline on the global root signature around the
  // "main" entry point of `blob`. Returns null (and logs) on failure, or
  // exits when shaderFailureIsFatal is set.
  dx12::ComPtr<ID3D12PipelineState> createComputePipeline(const dx12::ShaderBlob& blob, const char* debugName = nullptr) const;

  // Compiles the compute shader at `shaderPath` and, on success, replaces
  // `pipeline` with a PSO built from it, idling the device before the
  // previous one is released. On a compile or creation failure the previous
  // pipeline stays in place and false is returned, so a hot reload never
  // leaves a pass without a pipeline. `outCompiled` receives the blob for
  // callers that keep it around.
  bool rebuildComputePipeline(dx12::ComPtr<ID3D12PipelineState>&  pipeline,
                              const std::filesystem::path&        shaderPath,
                              dx12::ShaderBlob*                   outCompiled = nullptr,
                              std::span<const dx12::ShaderDefine> defines     = {});

  // Compiles one shader; logs the diagnostics, and exits on failure when
  // shaderFailureIsFatal is set. `profile` is "cs_6_6" for compute,
  // "lib_6_9" / "lib_6_10" for ray-tracing libraries.
  dx12::ShaderBlob compileShader(const std::filesystem::path&        filePath,
                                 const char*                         profile    = "cs_6_6",
                                 const char*                         entryPoint = "main",
                                 std::span<const dx12::ShaderDefine> defines    = {}) const;

  // Returns true only if every shader either compiled successfully or holds a
  // default-constructed blob (i.e. wasn't built this pass). A single hard
  // failure poisons the whole batch; the caller should treat that as "do not
  // bind any of these pipelines this frame".
  static bool verifyShaders(size_t numShaders, const dx12::ShaderBlob* shaders)
  {
    for(size_t i = 0; i < numShaders; i++)
    {
      if(!shaders[i].valid() && !shaders[i].errors.empty())
        return false;
    }
    return true;
  }
  template <typename T>
  static bool verifyShaders(T& container)
  {
    return verifyShaders(sizeof(T) / sizeof(dx12::ShaderBlob), (const dx12::ShaderBlob*)&container);
  }

  static void destroyPipelines(size_t numPipelines, dx12::ComPtr<ID3D12PipelineState>* pipelines)
  {
    for(size_t i = 0; i < numPipelines; i++)
      pipelines[i].Reset();
  }
  template <typename T>
  static void destroyPipelines(T& container)
  {
    destroyPipelines(sizeof(T) / sizeof(dx12::ComPtr<ID3D12PipelineState>), (dx12::ComPtr<ID3D12PipelineState>*)&container);
  }

  // Push data for the next dispatch / DispatchRays on `cmd`: the bytes land in
  // the context's upload ring and root parameter 0 points at them.
  void cmdPushData(dx12::CommandList cmd, const void* data, uint32_t size) const
  {
    context->cmdPushData(cmd, data, size);
  }
  template <typename T>
  void cmdPushData(dx12::CommandList cmd, const T& data) const
  {
    context->cmdPushData(cmd, &data, uint32_t(sizeof(T)));
  }

  // Submits the uploads appended so far on the direct queue, from the render
  // thread (Context::mainThreadDispatch): every command list submitted
  // afterwards, the one being recorded included, reads the uploaded data.
  void flushUploads() const;
  // flushUploads, then blocks until the copies completed.
  void finishUploads() const;

  // Uploads `data` over the whole of `buffer`, blocking until the copy has completed.
  void simpleUploadBuffer(const dx12::Buffer& buffer, const void* data)
  {
    NVDX12_CHECK(uploader->appendBuffer(buffer, 0, buffer.bufferSize, data));
    finishUploads();
    uploader->releaseCompletedAllocations();
  }

  // Copies the whole of `buffer` into host memory. Mapped buffers are copied
  // directly; default-heap ones go through a temporary readback buffer on a
  // blocking one-shot command list. Empty for a null buffer or a failed copy.
  std::vector<uint8_t> readBufferToHost(const dx12::Buffer& buffer);

  // Copies mip 0 of `image` into host memory as tightly packed pixels on a
  // blocking one-shot command list, then returns the image to its layout.
  // Empty (and logged) for a format dx12::formatBytesPerPixel does not know.
  std::vector<uint8_t> readImageToHost(dx12::Image& image);

private:
  std::filesystem::path m_shaderCachePath;
};

// Sub-range packer for a single dx12::Buffer: append() returns aligned
// offsets and grows tempOffset, which is the buffer size once every range
// has been appended.
struct BufferRanges
{
  uint64_t tempOffset = 0;

  uint64_t append(uint64_t size, uint64_t alignment)
  {
    tempOffset = nvutils::align_up(tempOffset, alignment);

    uint64_t offset = tempOffset;
    tempOffset += size;

    return offset;
  }

  uint64_t getSize(uint64_t alignment = 4) { return nvutils::align_up(tempOffset, alignment); }
};
