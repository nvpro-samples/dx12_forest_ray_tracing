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

#include "light_dx12.hpp"
#include "accel_buildinfo.hpp"  // buildTriangleBlas.
#include "nvutils/primitives.hpp"
#include "terrain_dx12.hpp"                // For TerrainDx12::getHeightMapSlot.
#include "shaders/scene/light_shaderio.h"  // light_shaderio::LightsPush.

#include <algorithm>
#include <filesystem>
#include <iterator>

// Allocates the shader I/O buffer, builds the shared sphere BLAS through
// `initSphereGeometry`, and compiles the two compute pipelines used
// every frame in `writeInstances`.  The light data itself lives in
// `SceneDx12::lightRenderBuffer` / `lightMetadataBuffer`, reached by
// address; only the update pass writes to it (positions).
void LightsDx12::init(Resources& res, const InitInfo& info, SceneDx12& scene)
{
  m_info = info;

  initSphereGeometry(res, scene);

  const uint64_t shaderIOSize = sizeof(light_shaderio::LightsShaderIO);
  if(FAILED(NVDX12_FAIL_REPORT(res.allocator->createBuffer(m_shaderIOBuffer, shaderIOSize))))
    LOGE("LightsDx12: no shader I/O buffer; light instances are not written\n");
  else
  {
    dx12::setDebugName(m_shaderIOBuffer.buffer.Get(), "Lights ShaderIO");
    res.memoryTracker.addResource("Lights ShaderIO", {MemoryTracker::eDeviceBuffer, shaderIOSize});
  }

  if(!initPipelines(res))
  {
    LOGE("LightsDx12::initPipelines failed\n");
  }
}

void LightsDx12::deinit(Resources& res)
{
  res.context->waitIdle();

  deinitPipelines(res);

  res.allocator->destroyBuffer(m_shaderIOBuffer);
  res.allocator->destroyBuffer(m_sphereVertexBuffer);
  res.allocator->destroyBuffer(m_sphereIndexBuffer);
  res.allocator->destroyAcceleration(m_sphereBlas);
}

// Builds the shared light-sphere primitive (positions + indices), one
// BLAS, four emissive materials (one per light type), and the
// matching `scene.geometryAddresses` / `scene.instances` entries.  The
// light hit shaders find this geometry via the contiguous material
// range starting at `m_materialIndex`.
void LightsDx12::initSphereGeometry(Resources& res, SceneDx12& scene)
{
  nvutils::PrimitiveMesh spherePrim = nvutils::createSphereUv(m_info.sphereRadius, 16, 8);

  std::vector<glm::vec3> positions;
  std::vector<uint32_t>  indices;
  positions.reserve(spherePrim.vertices.size());
  for(const auto& v : spherePrim.vertices)
  {
    positions.push_back(v.pos);
  }
  for(const auto& tri : spherePrim.triangles)
  {
    indices.push_back(tri.indices.x);
    indices.push_back(tri.indices.y);
    indices.push_back(tri.indices.z);
  }

  const uint64_t vertexSize = positions.size() * sizeof(glm::vec3);
  if(FAILED(NVDX12_FAIL_REPORT(res.allocator->createBuffer(m_sphereVertexBuffer, vertexSize))))
  {
    LOGE("LightsDx12: no sphere vertex buffer; lights are not drawn\n");
    return;
  }
  dx12::setDebugName(m_sphereVertexBuffer.buffer.Get(), "Light Sphere Vertices");
  res.memoryTracker.addResource("Light Sphere Vertices", {MemoryTracker::eDeviceBuffer, vertexSize});

  const uint64_t indexSize = indices.size() * sizeof(uint32_t);
  if(FAILED(NVDX12_FAIL_REPORT(res.allocator->createBuffer(m_sphereIndexBuffer, indexSize))))
  {
    LOGE("LightsDx12: no sphere index buffer; lights are not drawn\n");
    return;
  }
  dx12::setDebugName(m_sphereIndexBuffer.buffer.Get(), "Light Sphere Indices");
  res.memoryTracker.addResource("Light Sphere Indices", {MemoryTracker::eDeviceBuffer, indexSize});

  {
    NVDX12_CHECK(res.uploader->appendBuffer(m_sphereVertexBuffer, 0, std::span(positions)));
    NVDX12_CHECK(res.uploader->appendBuffer(m_sphereIndexBuffer, 0, std::span(indices)));
    res.finishUploads();
  }
  res.uploader->releaseCompletedAllocations();

  // Register the sphere with `SceneDx12` so the closest-hit shaders can
  // find it through `geometryAddresses[geometryIndex]`.  The sphere has no
  // texcoord / normal or per-triangle material buffers (null addresses).
  const uint32_t vertexCount   = uint32_t(positions.size());
  const uint32_t triangleCount = uint32_t(indices.size()) / 3;

  scene_shaderio::Geometry addresses = {};
  addresses.triangleCount            = triangleCount;
  addresses.triangles                = m_sphereIndexBuffer.address;
  addresses.vertexCount              = vertexCount;
  addresses.positions                = m_sphereVertexBuffer.address;

  m_geometryIndex = uint32_t(scene.geometryAddresses.size());
  scene.geometryAddresses.push_back(addresses);

  // One material per light type, reached through lightBaseMaterialIndex (the
  // aux views show it). getHitMaterial takes the emission from
  // `LightRenderData`; these factors only serve a hit whose light index is out
  // of range.
  const glm::vec3 lightTypeEmissiveColors[] = {
      {1.0f, 0.6f, 0.2f},  // TERRAIN_LIGHT_TORCH       — warm orange
      {0.3f, 0.5f, 1.0f},  // TERRAIN_LIGHT_MAGIC_STONE — cool blue
      {0.8f, 1.0f, 0.3f},  // TERRAIN_LIGHT_FIREFLY     — yellow-green
      {0.7f, 0.8f, 1.0f},  // TERRAIN_LIGHT_PROJECTILE  — white-blue
  };
  static_assert(std::size(lightTypeEmissiveColors) == TERRAIN_LIGHT_TYPE_COUNT, "one fallback emissive color per TERRAIN_LIGHT_* type");

  m_materialIndex = uint32_t(scene.materials.size());

  for(uint32_t i = 0; i < TERRAIN_LIGHT_TYPE_COUNT; i++)
  {
    nvpro_shaders::GltfShadeMaterial mat = nvpro_shaders::defaultGltfMaterial();
    mat.emissiveFactor                   = lightTypeEmissiveColors[i];
    mat.pbrBaseColorFactor               = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
#ifndef USE_SIMPLE_GLTF_MATERIAL
    mat.unlit = 1;
#endif
    scene.materials.push_back(mat);
    scene.materialMetadata.push_back(scene_shaderio::MATERIAL_FLAG_NONE);
    scene.instances.push_back({m_geometryIndex, m_materialIndex + i});
  }

  // Single BLAS, instanced once per light by the write_instances shader.
  // The build reads the vertex / index buffers through their GPU virtual addresses.
  m_sphereBlas = buildTriangleBlas(res, m_sphereVertexBuffer.gpuAddress, vertexCount, m_sphereIndexBuffer.gpuAddress, triangleCount);
  res.memoryTracker.addResource("Light Sphere BLAS", {MemoryTracker::eDeviceBuffer, m_sphereBlas.buffer.bufferSize});
}

bool LightsDx12::initPipelines(Resources& res)
{
  // Both pipelines run on the global root signature; the host pushes a
  // light_shaderio::LightsPush per dispatch (declared in
  // shaders/scene/light_shaderio.h, shared by both compute shaders).  The
  // terrain heightmap reaches the shader through a heap slot owned by
  // TerrainDx12; the LightsShaderIO buffer is reached by address.
  if(!res.rebuildComputePipeline(m_pipelines.computeLightUpdate, "scene/lights_update.comp.hlsl"))
  {
    LOGE("Failed to create light update pipeline for lights\n");
    return false;
  }

  if(!res.rebuildComputePipeline(m_pipelines.computeWriteInstances, "scene/light_geometry_write_instances.comp.hlsl"))
  {
    LOGE("Failed to create write instances pipeline for lights\n");
    return false;
  }

  return true;
}

bool LightsDx12::deinitPipelines(Resources& /*res*/)
{
  m_pipelines.computeWriteInstances.Reset();
  m_pipelines.computeLightUpdate.Reset();
  return true;
}

// Per-frame entry point.  Two compute dispatches: first
// `lights_update.comp.hlsl` ticks animated lights in place (firefly
// motion, torch bobbing), then `light_geometry_write_instances.comp.hlsl`
// emits one (P)TLAS instance per light.  `maxLightCount` covers both
// the current frame and the previous one, so removed lights also get
// their (now-stale) instances overwritten in this pass.
void LightsDx12::writeInstances(dx12::CommandList cmd, Resources& res, const InstanceUpdateInfo& info)
{
  if(!m_pipelines.computeWriteInstances || !m_pipelines.computeLightUpdate || !m_shaderIOBuffer)
    return;

  uint32_t currentLightCount =
      info.lightsEnabled ? std::min<uint32_t>(uint32_t(info.scene->lights.size()), m_info.maxLightCount) : 0;
  uint32_t maxLightCount = std::max(currentLightCount, m_previousLightCount);

  if(maxLightCount == 0)
  {
    m_previousLightCount = currentLightCount;
    return;
  }

  light_shaderio::LightsShaderIO shaderIO{};
  shaderIO.currentTime                  = info.currentTime;  // For GPU animation
  shaderIO.previousTime                 = info.previousTime;
  shaderIO.writeInstances               = info.instanceWrites;
  shaderIO.writeInstancesCounterAddress = info.instanceWriteCountAddress;
  shaderIO.baseInstanceIndex            = m_info.baseInstanceIndex;
  shaderIO.hitGroupIndex       = m_hitGroupIndex;  // single source of truth (set via setHitGroupIndex, shown in UI)
  shaderIO.uniqueInstanceIndex = m_info.uniqueInstanceStart;
  shaderIO.blasAddress         = m_sphereBlas.gpuAddress;  // copied verbatim into the instance records
  shaderIO.lights              = info.scene->lightRenderBuffer.address;
  shaderIO.lightMetadata       = info.scene->lightMetadataBuffer.address;
  shaderIO.lightCount          = currentLightCount;
  shaderIO.previousLightCount  = m_previousLightCount;
  shaderIO.perInstanceIndexMetadata = info.scene->sceneData.perInstanceIndexMetadata;
  shaderIO.maxLightCount            = maxLightCount;
  shaderIO.geometryEnabled          = info.geometryEnabled ? 1u : 0u;
  shaderIO.tlasInstanceDescriptors  = info.tlasInstanceDescriptors;
  shaderIO.useRegularTlas           = info.useRegularTlas ? 1u : 0u;

  shaderIO.terrainSize         = glm::vec2(info.terrain->size.x, info.terrain->size.y);
  shaderIO.terrainHeightScale  = info.terrain->maxHeight;
  shaderIO.terrainHeightOffset = 20.0f;  // firefly height above terrain, m, before the shader's per-firefly modulation

  shaderIO.torchBobbingEnabled   = info.torchBobbingEnabled ? 1u : 0u;
  shaderIO.torchBobbingAmplitude = info.torchBobbingAmplitude;
  shaderIO.torchBobbingSpeed     = info.torchBobbingSpeed;

  dx12::cmdUpdateBuffer(cmd, *res.context, m_shaderIOBuffer, 0, sizeof(shaderIO), &shaderIO);
  dx12::cmdMemoryBarrier(cmd);

  // Re-assert the heap binding: earlier passes in the frame (ImGui, NGX)
  // can have changed the bound descriptor heaps.
  assert(res.resourceHeap != nullptr && "LightsDx12 requires the descriptor heap.");
  res.resourceHeap->cmdBind(cmd);

  // Build the push block once and reuse it for both dispatches; the
  // write_instances pipeline ignores the heightmap slot fields, the
  // update pipeline reads them.  The slot-0 fallback only keeps a missing
  // TerrainDx12 from indexing the heap with garbage.
  light_shaderio::LightsPush push{};
  push.ioAddress            = m_shaderIOBuffer.address;
  push.heightMapTexSlot     = (res.terrainDx12 != nullptr) ? res.terrainDx12->getHeightMapSlot() : 0u;
  push.heightMapSamplerSlot = (res.terrainDx12 != nullptr) ? res.terrainDx12->getHeightMapSamplerSlot() : 0u;

  // Step 1: animation tick.  Writes each light's animated position (firefly
  // wander, torch bobbing) into `lightRenderBuffer`, derived from the anchor
  // in `lightMetadataBuffer` and the current time rather than from the
  // previous position, so no CPU reset is needed between frames.
  if(currentLightCount > 0)
  {
    cmd->SetPipelineState(m_pipelines.computeLightUpdate.Get());
    res.cmdPushData(cmd, push);

    uint32_t lightWorkgroups = (currentLightCount + light_shaderio::LIGHTS_WORKGROUP_SIZE - 1) / light_shaderio::LIGHTS_WORKGROUP_SIZE;
    cmd->Dispatch(lightWorkgroups, 1, 1);

    dx12::cmdMemoryBarrier(cmd);
  }

  // Step 2: write (P)TLAS instances.  Dispatched over `maxLightCount`
  // (this frame ∪ previous frame, non-zero after the early return above) so
  // removed lights also clear their stale entries — without that the BLAS
  // instance for a despawned projectile would linger for one frame.
  cmd->SetPipelineState(m_pipelines.computeWriteInstances.Get());
  res.cmdPushData(cmd, push);

  uint32_t workgroups = (maxLightCount + light_shaderio::LIGHTS_WORKGROUP_SIZE - 1) / light_shaderio::LIGHTS_WORKGROUP_SIZE;
  cmd->Dispatch(workgroups, 1, 1);

  m_previousLightCount = currentLightCount;
}
