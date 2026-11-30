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

// Renderer shim for pipeline lifecycle. Most of the work lives elsewhere:
//
//   recompileRayTracingPipelines()
//       Forwards to RayTracingPipeline (renderer/ray_tracing_pipeline.hpp);
//       also the first-time build (init stage kRtxPipe).
//
//   populateRtBindings()
//       Writes the per-scene RT binding payload (buffer addresses, heap slot
//       indices, TLAS handle) into host-mapped buffers referenced by
//       RT shaders through PushConstant::rtBindings.
//
//   recompileAuxPipelines()
//       Forwards to the compute pipelines outside the RT pass:
//       fog (FogRayMarch: march + apply), comp (Compositing), guide
//       (GuideCleanup), p010 (P010Encode for HDR video capture) and the
//       player / aircraft probes.

#include "renderer.hpp"

#include <stdexcept>
#include "nvutils/logger.hpp"


bool Renderer::recompileRayTracingPipelines()
{
  // Global-root-signature path: no per-pipeline bindings, the descriptor
  // heaps are indexed directly and push data arrives through root parameter
  // 0.  recompileAll() does the actual DXIL compile + state object creation
  // and rebuilds the shader binding tables.
  return m_render.rtPipeline.recompileAll(m_res, outputIsRgba32f());
}


// Fill the host-mapped RtBindings buffer.  Called from places that change
// the underlying resource set:
//
//   * end of loading (the deferred initial ForestElement::onResize ->
//     reallocateGBuffers) -> every slot and address.
//   * GBuffer resize / format toggle (accumulation on/off) -> G-buffer
//     storage-image slots.
//   * Sky env-map resize and light regeneration -> their slots and buffers.
//
// The froxel volumes are not part of RtBindings: their slots travel in the
// fog / compositing push data.
//
// tlasAddress is the one field that can change between frames (rebuild()
// reallocates on a TLAS mode or fast-trace change, and the opt-in PTLAS
// ping-pong alternates buffers); refreshPerFrameRtBindings() rewrites just that
// one on the hot path.  Writes go through the persistent upload-heap mapping,
// so no in-stream buffer update is needed.
void Renderer::populateRtBindings()
{
  if(m_rtBindingsBuffer.mapping == nullptr)
    return;  // createGpuBuffers() hasn't allocated the buffers yet.

  auto* rtb = reinterpret_cast<render_shaderio::RtBindings*>(m_rtBindingsBuffer.mapping);

  // ---- Buffer addresses ---------------------------------------------------
  rtb->tlasAddress              = m_render.accel.tlasAddress();
  rtb->frameInfoAddress         = m_bFrameInfo.address;
  rtb->skyParamAddress          = m_render.sky.paramsBuffer().address;
  rtb->skyImportanceTreeAddress = m_render.sky.importanceTreeBuffer().address;
  rtb->lightGridConfigAddress   = m_scene.lightGridConfigBuffer.address;

  // Refresh the mapping allocated before the terrain texture bake.
  // Preserve the current address if no replacement buffer is available;
  // shader texture-presence checks reject a missing table.
  if(m_rtBindlessTextureSlotsBuffer.address != 0)
  {
    rtb->bindlessTextureSlots = m_rtBindlessTextureSlotsBuffer.address;
  }
  else if(rtb->bindlessTextureSlots == 0)
  {
    static bool s_warned = false;
    if(!s_warned)
    {
      LOGW("populateRtBindings(): bindless texture slot buffer not allocated yet; RtBindings::bindlessTextureSlots stays 0 until createScene().\n");
      s_warned = true;
    }
  }
  rtb->bindlessTextureCount = uint32_t(m_scene.textureImageSlots.size());
  fillBindlessTextureSlots();

  // ---- G-buffer storage-image slots --------------------------------------
  rtb->outImageSlot             = m_render.gBuffer.outImageSlot;
  rtb->aoImageSlot              = m_render.gBuffer.aoImageSlot;
  rtb->depthImageSlot           = m_render.gBuffer.depthImageSlot;
  rtb->diffuseAlbedoSlot        = m_render.gBuffer.diffuseAlbedoSlot;
  rtb->specularAlbedoSlot       = m_render.gBuffer.specularAlbedoSlot;
  rtb->normalRoughnessSlot      = m_render.gBuffer.normalRoughnessSlot;
  rtb->motionVectorSlot         = m_render.gBuffer.motionVectorSlot;
  rtb->specularMotionVectorSlot = m_render.gBuffer.specularMotionVectorSlot;

  // ---- Sky env-map -------------------------------------------------------
  rtb->skyEnvMapTexSlot     = m_render.sky.getImageSlot();
  rtb->skyEnvMapSamplerSlot = m_render.sky.getSamplerSlot();

  // ---- Noise volume (sampler3D, used by cloud / fog code reachable from RT)
  rtb->noiseTexture3DTexSlot     = m_noiseTexture.getImageSlot();
  rtb->noiseTexture3DSamplerSlot = m_noiseTexture.getSamplerSlot();
  rtb->presummedNoiseTexSlot     = m_noiseTexture.getPresummedImageSlot();
  rtb->presummedNoiseSamplerSlot = m_noiseTexture.getPresummedSamplerSlot();

  // ---- Terrain -----------------------------------------------------------
  rtb->terrainHeightMapTexSlot       = m_terrainDx12.getHeightMapSlot();
  rtb->terrainHeightMapSamplerSlot   = m_terrainDx12.getHeightMapSamplerSlot();
  rtb->terrainMaterialMapTexSlot     = m_terrainDx12.getMaterialMapSlot();
  rtb->terrainMaterialMapSamplerSlot = m_terrainDx12.getMaterialMapSamplerSlot();

  // Normal + albedo maps are optional; fall back to the heightmap +
  // heightmap sampler when the texture wasn't loaded so the heap
  // descriptors stay valid (shader-side reads are gated by
  // pc.terrainHasAlbedoMap / pc.terrainHasNormalMap).
  const uint32_t kInvalid          = dx12::kInvalidSlot;
  rtb->terrainNormalMapTexSlot     = (m_terrainDx12.getNormalMapSlot() != kInvalid) ? m_terrainDx12.getNormalMapSlot() :
                                                                                      m_terrainDx12.getHeightMapSlot();
  rtb->terrainNormalMapSamplerSlot = (m_terrainDx12.getNormalMapSamplerSlot() != kInvalid) ?
                                         m_terrainDx12.getNormalMapSamplerSlot() :
                                         m_terrainDx12.getHeightMapSamplerSlot();
  rtb->terrainAlbedoMapTexSlot     = (m_terrainDx12.getAlbedoMapSlot() != kInvalid) ? m_terrainDx12.getAlbedoMapSlot() :
                                                                                      m_terrainDx12.getHeightMapSlot();
  rtb->terrainAlbedoMapSamplerSlot = (m_terrainDx12.getAlbedoMapSamplerSlot() != kInvalid) ?
                                         m_terrainDx12.getAlbedoMapSamplerSlot() :
                                         m_terrainDx12.getHeightMapSamplerSlot();
  rtb->waterSurfaceTexSlot = (m_terrainDx12.getWaterSurfaceSlot() != kInvalid) ? m_terrainDx12.getWaterSurfaceSlot() :
                                                                                 m_terrainDx12.getHeightMapSlot();
  // Water surface uses the heightmap's linear+CLAMP sampler.
  rtb->waterSurfaceSamplerSlot = m_terrainDx12.getHeightMapSamplerSlot();

  // Publish the bindings address on the push constant. Stable across frames;
  // re-set it here in case populateRtBindings() runs before the first
  // traceRays of a fresh init.
  m_pushConst.rtBindings = m_rtBindingsBuffer.address;
}


// Populate the shared RT, forest and terrain texture table with valid descriptor pairs.
void Renderer::fillBindlessTextureSlots()
{
  if(m_rtBindlessTextureSlotsBuffer.mapping == nullptr)
    return;

  if(m_scene.textureImageSlots.size() != m_scene.textureSamplerSlots.size())
    throw std::runtime_error("Scene texture descriptor arrays have different sizes");

  auto* slots = reinterpret_cast<render_shaderio::BindlessTextureSlot*>(m_rtBindlessTextureSlotsBuffer.mapping);
  for(size_t i = 0; i < m_scene.textureImageSlots.size(); ++i)
  {
    const uint32_t imageSlot   = m_scene.textureImageSlots[i];
    const uint32_t samplerSlot = m_scene.textureSamplerSlots[i];
    if(imageSlot == dx12::kInvalidSlot || samplerSlot == dx12::kInvalidSlot)
      throw std::runtime_error("Scene texture has an invalid descriptor pair");
    slots[i] = {imageSlot, samplerSlot};
  }
}


// Refresh the active TLAS address and publish the bindings address.
// Other fields change only with resources; see populateRtBindings().
void Renderer::refreshPerFrameRtBindings()
{
  if(m_rtBindingsBuffer.mapping == nullptr)
    return;  // createGpuBuffers() hasn't allocated the buffers yet.

  auto* rtb        = reinterpret_cast<render_shaderio::RtBindings*>(m_rtBindingsBuffer.mapping);
  rtb->tlasAddress = m_render.accel.tlasAddress();

  m_pushConst.rtBindings = m_rtBindingsBuffer.address;
}


bool Renderer::recompileAuxPipelines()
{
  const bool fogOk = m_render.postprocess.fog.recompile(m_res, outputIsRgba32f());

  // Compositing owns a small params buffer + a shared guide sampler
  // slot.  init() is idempotent, so calling it here (every aux
  // recompile) just no-ops past the first call.
  if(!m_render.postprocess.comp.init(m_res))
  {
    LOGE("Compositing::init failed; the compositing pipeline cannot be used.\n");
  }
  const bool compOk = m_render.postprocess.comp.recompile(m_res, outputIsRgba32f(), m_render.rtPipeline.invalidShaderNotified);

  m_render.postprocess.guide.recompile(m_res);

  const bool p010Ok = m_render.postprocess.p010.recompile(m_res, outputIsRgba32f());

  m_render.playerProbe.recompile(m_res);
  m_render.aircraftProbe.recompile(m_res);
  return fogOk && compOk && p010Ok;
}
