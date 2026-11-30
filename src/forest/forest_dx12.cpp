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

// forest_dx12.cpp --- ForestDx12 methods that don't fit into the more focused
// TUs (forest_dx12_init.cpp, forest_dx12_pipelines.cpp, forest_dx12_accel.cpp,
// forest_dx12_clusters.cpp, forest_dx12_write_instances.cpp).  Holds:
//   - convertGeometryAOStoSOA: AOS scene::Vertex -> SOA scene_shaderio packed
//                              vertex layout consumed by the GPU shaders.
//                              The texcoord/normal stream is sized to
//                              numNonOMMVertices (OMM proxy vertices have no
//                              shading data; see PlantElementGeometry).
//   - bakeHeightMaps:          drives the per-group terrain texture bake.
//   - deinit:                  symmetric teardown of all GPU resources allocated
//                              by ForestDx12::init / forest_dx12_init.cpp.
//   - primitiveToGeometry:     fills the D3D12_RAYTRACING_GEOMETRY_DESC of one element.
//   - onUIRender:              ImGui-only debug overlay.

#include <iomanip>
#include <sstream>

#include <glm/gtc/packing.hpp>

#include "imgui.h"

#include "forest_dx12.hpp"
#include "scene.hpp"
#include "shaders/forest/forest_shaderio.h"

// Repack an AoS vertex array into the SoA layouts the GPU consumes. The
// compute* flags select which outputs to fill: each caller wants only one of
// the two streams (positions for the transient BLAS-input buffer,
// texcoordNormals for the persistent shading buffer), so selecting outputs
// avoids doing the full repack twice.
void convertGeometryAOStoSOA(const std::vector<scene::Vertex>&                  vertices,
                             std::vector<scene_shaderio::VertexPosition>&       positions,
                             std::vector<scene_shaderio::VertexTexcoordNormal>& texcoordNormals,
                             uint32_t                                           numNonOMMVertices,
                             bool                                               computePositions,
                             bool                                               computeTexcoordNormals)
{
  if(computePositions)
    positions.resize(vertices.size());
  if(computeTexcoordNormals)
    texcoordNormals.resize(numNonOMMVertices);
  for(size_t i = 0; i < vertices.size(); ++i)
  {
    if(computePositions)
      positions[i].position = vertices[i].position;

    if(computeTexcoordNormals && i < numNonOMMVertices)
    {
      texcoordNormals[i].octantNormal = vertices[i].octantNormal;
      // Same half2 (x low, y high) packing as the glTF and aircraft paths;
      // the shader side is unpackHalf2x16 in raytrace_forest_utils.h.
      texcoordNormals[i].texCoords = glm::packHalf2x16(vertices[i].texCoord);
    }
  }
}

void ForestDx12::bakeHeightMaps(Resources& res, SceneDx12& scene)
{
  const uint32_t textureSize              = m_forest->createInfo.terrainLodTextureResolution;
  m_textureBakerInfo.groups               = m_groups.address;
  m_textureBakerInfo.plants               = m_plants.address;
  m_textureBakerInfo.terrain              = m_terrain;
  m_textureBakerInfo.terrainHeightMap     = m_terrainHeightMap;
  m_textureBakerInfo.uniquePlants         = m_uniquePlants.address;
  m_textureBakerInfo.plantNodes           = m_plantNodes.address;
  m_textureBakerInfo.groupMetadata        = &m_groupMetadata;
  m_textureBakerInfo.textureSize          = textureSize;
  m_textureBakerInfo.maxStampHeight       = m_maxStampHeight;
  m_textureBakerInfo.stampMaterialCount   = uint32_t(m_forest->micromapMaterials.size());

  // Heap-binding state for the baker pipelines: the terrain height map slots
  // come from TerrainDx12 (wired together with m_terrainHeightMap when the
  // scene is built), the bindless slot table from the renderer, which fills it
  // right before this call.
  m_textureBakerInfo.terrainHeightMapTexSlot     = m_terrainHeightMapTexSlot;
  m_textureBakerInfo.terrainHeightMapSamplerSlot = m_terrainHeightMapSamplerSlot;
  m_textureBakerInfo.bindlessTextureSlotsAddress = m_bindlessTextureSlotsAddress;
  m_textureBakerInfo.bindlessTextureCount        = m_bindlessTextureCount;

  m_textureBaker.bake(res, scene, *m_forest, m_textureBakerInfo);

  // The bake can set GROUP_FLAG_DISABLE_HEIGHTMAP on groups it cannot stamp;
  // forest_2 reads the flags from m_groups, uploaded before the bake.
  if(!m_groupMetadata.empty())
  {
    NVDX12_CHECK(res.uploader->appendBuffer(m_groups, 0, std::span<const forest_shaderio::Group>(m_groupMetadata)));
    res.finishUploads();
  }

  // Only now are Geometry::positions / ::triangles dead.  The bake reads both
  // through the addresses in scene.geometryAddresses, which are never
  // re-published, so this has to stay downstream of bake() -- see
  // ForestDx12::freeBakingResiduals().
  freeBakingResiduals(res);
}

void ForestDx12::deinit(Resources& res, SceneDx12& scene)
{
  deinitPipelines(res);
  m_readback               = nullptr;
  m_blasCount              = 0;
  m_totalBlasSizeCompacted = 0;

  m_textureBaker.deinit(res);
  // m_textureBakerInfo.terrainHeightMap aliases TerrainDx12's height map,
  // which TerrainDx12::deinit destroys; nothing to release here.

  res.allocator->destroyAcceleration(m_ommArray);

  res.allocator->destroyBuffer(m_readbackBufferHost);
  res.allocator->destroyBuffer(m_readbackBufferDevice);
  res.allocator->destroyBuffer(m_uniquePlants);
  res.allocator->destroyBuffer(m_plants);
  res.allocator->destroyBuffer(m_plantStates);
  res.allocator->destroyBuffer(m_groups);
  res.allocator->destroyBuffer(m_groupStates);
  res.allocator->destroyBuffer(m_plantNodes);
  res.allocator->destroyBuffer(m_freeItemsIndexList);
  res.allocator->destroyBuffer(m_itemsList);

  destroyOmmBakeBuffers(res);
  res.allocator->destroyBuffer(m_ommSparseBlocks);
  res.allocator->destroyBuffer(m_ommSparseDataBuffer);

  res.allocator->destroyBuffer(m_clusterBlasData);

  res.allocator->destroyBuffer(m_groupOpsBuffer);
  res.allocator->destroyBuffer(m_groupOpsDispatchBuffer);

  for(auto& b : m_allocRequests)
  {
    res.allocator->destroyBuffer(b);
  }

  res.allocator->destroyBuffer(m_uniformBuffer);

  res.allocator->destroyBuffer(m_elementScratchBuffer);


  // `original` is still live where compaction was skipped (failed size query).
  for(auto& as : m_elementAccelerationStructures)
  {
    res.allocator->destroyAcceleration(as.compacted);
    res.allocator->destroyAcceleration(as.original);
  }


  for(auto& g : m_elementGeometries)
  {
    res.allocator->destroyBuffer(g.positions);
    res.allocator->destroyBuffer(g.clusters);
    res.allocator->destroyBuffer(g.texcoordNormals);
    res.allocator->destroyBuffer(g.triangles);
    res.allocator->destroyBuffer(g.perTriangleOmmIndex);
    res.allocator->destroyBuffer(g.perTriangleMaterialIndex);
  }


  for(auto& s : m_uniqueSkeletonTransforms)
  {
    res.allocator->destroyBuffer(s);
  }

  for(auto& s : m_uniqueSkeletonData)
  {
    res.allocator->destroyBuffer(s);
  }

  m_elementAccelerationStructures = {};
  m_elementGeometries             = {};
  m_maxGroupBlasSize              = 0;
  m_maxInstanceCountInPtlas       = 0u;

  m_forest = nullptr;
}

D3D12_RAYTRACING_GEOMETRY_DESC primitiveToGeometry(const forestgen::PlantElementGeometry& prim,
                                                   D3D12_GPU_VIRTUAL_ADDRESS              positionsAddress,
                                                   D3D12_GPU_VIRTUAL_ADDRESS              indexAddress)
{
  // Opaque triangles over float3 positions and uint32 indices.
  return dx12::makeTriangleGeometry(positionsAddress, sizeof(scene_shaderio::VertexPosition),
                                    static_cast<uint32_t>(prim.vertices.size()), indexAddress, DXGI_FORMAT_R32_UINT,
                                    static_cast<uint32_t>(prim.triangles.size()) * 3, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE);
}

static std::string formatNumber(uint64_t value)
{
  const char* suffixes[]  = {"", "K", "M", "B", "T"};
  size_t      suffixIndex = 0;
  double      scaledValue = static_cast<double>(value);

  while(scaledValue >= 1000.0 && suffixIndex < 4)
  {
    scaledValue /= 1000.0;
    ++suffixIndex;
  }

  std::ostringstream oss;
  oss << std::fixed << std::setprecision(suffixIndex > 0 ? 1 : 0) << scaledValue << suffixes[suffixIndex];
  return oss.str();
}

static void ImGuiFormattedNumber(const std::string& title, uint64_t value)
{
  ImGui::Text("%s: %s", title.c_str(), formatNumber(value).c_str());
}

void ForestDx12::onUIRender()
{
  if(ImGui::CollapsingHeader("Forest"))
  {
    ImGuiFormattedNumber("Plant elements", m_forest->elements.size());
    ImGuiFormattedNumber("Unique plants", m_forest->uniquePlants.size());
    ImGuiFormattedNumber("Total plants", m_forest->plants.size());
    ImGuiFormattedNumber("Opacity micromaps", m_forest->micromap.size());
    ImGui::Separator();

    if(m_readback == nullptr)
      return;

    ImGuiFormattedNumber("Resident instances", uint64_t(m_readback->instanceCountInPtlas));
    ImGuiFormattedNumber("PTLAS writes (frame)", uint64_t(m_readback->writeInstanceCount));
    ImGui::Text("Free item slots: %d / %u", m_readback->freeItemsCount, m_itemCount);
    if(m_readback->pickResultNodeIndex == ~0u)
      ImGui::TextUnformatted("Picked node: none");
    else
      ImGui::Text("Picked node: %u", m_readback->pickResultNodeIndex);
  }
}
