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

// TextureBaker - one-shot baker that ray-traces each plant group top-down into
// the packed stamp map (height above terrain, sky visibility, dominant plant
// material) plus a per-group XOR delta of it. Despite the name and
// the forest_* includes, the baker lives next to the terrain because its
// output is the terrain height/material maps; the plant TLAS is just the
// scene the bake rays query against.
//
// Bake flow (see bake() in terrain_texture_baker.cpp):
//   1. generatePlantInstances - per group, write the TLAS instance records for
//      the group's plants.
//   2. bakeHeightmapDelta - ray-trace that TLAS against a top-down
//      orthographic grid to produce a height delta per texel; accumulates
//      into accumulatedHeightMapBuffer / accumulatedStampMapBuffer and
//      records the group's XOR delta in groupStampDeltaBuffer.
//   3. At runtime the terrain tessellation shader reads the accumulated stamp
//      map directly (TerrainBuilding::stampMap); the forest LOD code re-fills
//      the accumulators by XOR-replaying the per-group data as groups switch.
//
// Cache: readCache()/writeCache() persist groupStampDeltaBuffer, keyed by
// the forest descriptor, texture resolution and bake parameters, so subsequent
// runs skip the ray tracing.

#pragma once

#include <span>
#include <glm/glm.hpp>

#include "dx12/dx12_accel.hpp"
#include "forest_generator.hpp"
#include "resources.hpp"
#include "shaders/forest/forest_shaderio.h"
#include "scene.hpp"

struct SceneDx12;

namespace forestgen {

struct TextureBakerInfo
{
  uint64_t                             groups;
  uint64_t                             plants;
  uint64_t                             uniquePlants;
  uint64_t                             plantNodes;
  terraingen::Terrain*                 terrain          = nullptr;
  dx12::Image*                         terrainHeightMap = nullptr;
  std::vector<forest_shaderio::Group>* groupMetadata    = nullptr;
  uint32_t                             textureSize      = 0;
  // Full-scale value of the stamp entry's 5-bit height field (see
  // stamp_utils.h), from ForestDx12::m_maxStampHeight (computeGroupAabbs).
  float maxStampHeight = 0.f;
  // OMM materials a stamp entry can name (stamp material ids
  // STAMP_MATERIAL_ID_FIRST onward); readCache rejects entries past them.
  uint32_t stampMaterialCount = 0;

  // Heap slots + bindless texture mapping the baker shaders sample through.
  // Populated by ForestDx12::bakeHeightMaps: the image and sampler slots are the
  // ones TerrainDx12 registered for its runtime heightmap (which
  // terrainHeightMap aliases), and the bindless slot buffer is the
  // renderer's m_rtBindlessTextureSlotsBuffer, so the baker acquires no
  // descriptors of its own.
  uint32_t terrainHeightMapTexSlot     = 0u;
  uint32_t terrainHeightMapSamplerSlot = 0u;
  uint64_t bindlessTextureSlotsAddress = 0u;
  uint32_t bindlessTextureCount        = 0u;
};

struct TextureBaker
{
  // Returns false when a bake pipeline failed to build; bake() then leaves the
  // stamp data empty (or takes it from the cache) instead of binding a null pipeline.
  bool init(Resources& res);
  bool pipelinesValid() const
  {
    return generatePlantInstancesPipeline != nullptr && bakeHeightmapDeltaPipeline != nullptr;
  }
  // `scene` supplies the scene buffer address the bake kernels read the
  // instance / geometry / material tables through.
  void bake(Resources& res, SceneDx12& scene, Forest& forest, const TextureBakerInfo& info);
  void deinit(Resources& res);

  // `expectedSizes` is parallel to getCachedBuffers(); a payload whose header
  // disagrees, or whose stamp deltas do not replay to valid entries over
  // `groupHeightMaps` in `groupOrder`, is treated as a corrupt cache and
  // reported as a miss so the caller re-bakes instead of uploading it.
  bool readCache(Resources&                                       res,
                 Forest&                                          forest,
                 const TextureBakerInfo&                          info,
                 std::span<const uint64_t>                        expectedSizes,
                 std::span<const forest_shaderio::GroupHeightMap> groupHeightMaps,
                 std::span<const uint32_t>                        groupOrder);
  bool writeCache(Resources& res, Forest& forest, const TextureBakerInfo& info);

  std::string getStampCacheFilename(Forest& forest, const TextureBakerInfo& info);

  std::vector<std::pair<dx12::Buffer*, std::string>> getCachedBuffers();

  // The pipelines run on the global root signature. Push data goes through
  // Resources::cmdPushData against the live forest_shaderio::ShaderIO push
  // block, all sampled resources come from the descriptor heap, and every
  // buffer is reached through `shaderIO.params` -> ShaderParametersBuffer.
  dx12::ComPtr<ID3D12PipelineState> generatePlantInstancesPipeline;
  dx12::ComPtr<ID3D12PipelineState> bakeHeightmapDeltaPipeline;
  dx12::ShaderBlob                  generatePlantInstancesModule = {};
  dx12::ShaderBlob                  bakeHeightmapDeltaModule     = {};

  dx12::Buffer groupStampDeltaBuffer     = {};
  dx12::Buffer groupHeightMapBuffer      = {};

  dx12::Buffer accumulatedHeightMapBuffer  = {};
  dx12::Buffer accumulatedStampMapBuffer   = {};

  forest_shaderio::ShaderParameters shaderParams  = {};
  forest_shaderio::ShaderIO         shaderIO      = {};
  dx12::Buffer                      uniformBuffer = {};

  // Per-group bake TLAS, rebuilt for every group over the group's plant
  // instances. Traceable: `tlas.shaderHandle()` goes
  // into shaderIO.tlasAddress. Sized once for the largest group.
  dx12::AccelerationStructure          tlas          = {};
  dx12::AccelerationStructureBuildData tlasBuildData = {};
  dx12::Buffer                         tlasScratch   = {};

  // Four timestamps (start, instances generated, TLAS built, bake done) per group, resolved
  // into the readback buffer; ticks scale by the queue timestamp frequency.
  dx12::ComPtr<ID3D12QueryHeap> timingQueryHeap;
  dx12::Buffer                  timingReadback    = {};
  float                         timestampPeriodNs = 0.0f;

  SceneDx12* scenePtr = nullptr;

private:
  // Cross-phase scratch state for bake(). Owns the per-group heightmap
  // layout, the sort order used by the per-group ray-trace loop and the
  // shared instance buffer. Lives on the stack inside
  // bake(); each phase helper documents which fields it reads / writes.
  // Defined in terrain_texture_baker.cpp.
  struct BakeContext;

  // bake() phase helpers, called once each in dependency order. See
  // terrain_texture_baker.cpp for the per-phase docstrings.
  void setupBakeParameters(Resources& res, const TextureBakerInfo& info);
  void computeGroupHeightMapLayout(Resources& res, Forest& forest, const TextureBakerInfo& info, BakeContext& ctx);
  void uploadGroupHeightMapMetadata(Resources& res, BakeContext& ctx);
  void bakePerGroupHeightMaps(Resources& res, Forest& forest, const TextureBakerInfo& info, BakeContext& ctx);
  void bakeOneGroup(Resources& res, Forest& forest, const TextureBakerInfo& info, BakeContext& ctx, uint32_t groupIndex);
  void resetAccumulatorsAndDestroyBakeResources(Resources& res, BakeContext& ctx);
};

}  // namespace forestgen
