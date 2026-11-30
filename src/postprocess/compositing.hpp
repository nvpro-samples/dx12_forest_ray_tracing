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

#pragma once

#include <array>

#include <glm/glm.hpp>

#include "dx12/dx12_resources.hpp"
#include "shaders/renderer/render_shaderio.h"

struct Resources;

// Final full-resolution postprocess. It runs after DLSS Ray Reconstruction and
// fog, then writes the render-resolution or DLSS output GBuffer selected by the
// active mode. The pipeline runs on the global root signature;
// CompositingShaderIO carries resource slots and the address of its
// per-dispatch parameter buffer.
//
// Owns:
//   - the compute pipeline (built by recompile()).
//   - bloomA / bloomB : reduced-resolution ping-pong buffers for bloom.
//   - fogBlurBuffer   : full-output-resolution copy of the pre-blur
//                       color buffer; used to avoid a read/write race
//                       when the compositing shader blurs fog through
//                       itself.
//   - localLuma             : full-resolution R16F log luminance with up to
//                             three mips consumed by local exposure.
//   - localBaseScratch[2]   : transient 1/8-resolution R16F filter ping-pong.
//   - localBaseHistory[2]   : persistent 1/8-resolution R16F history for the
//                             stabilized exposure base.
//   - m_lumaPartials : one vec2 per subgroup of the tonemapping dispatch,
//                      reduced by PASS_ADAPTATION; sized by resizeOutput.
//   - guideVizMode : GUIDE_VIZ_* radio selector driven by the UI.
//   - paramsBuffer : device buffer holding the active CompositingShaderData;
//                    refreshed per-dispatch via dx12::cmdUpdateBuffer.
//   - heap slots for every scratch image + a shared guide sampler.
class Compositing
{
public:
  // Compile shaders/postprocess/compositing.comp.hlsl and (re)build the
  // compute pipeline.  `dlssOffAccumulation` sets the OUTPUT_IMAGE_* defines,
  // which key the DXIL cache entry (the UAV format comes from the descriptor).
  //
  // `invalidShaderNotified` is the renderer's compile-notification latch; it
  // is cleared when a first-time compile fails. Returns false when the
  // pipeline was not rebuilt (the previous one, if any, is kept).
  bool recompile(Resources& res, bool dlssOffAccumulation, bool& invalidShaderNotified);

  // One-time setup: allocate the per-pass params buffer and acquire the
  // shared guide-sampler heap slot.  Must be called once after construction
  // and before the first dispatch.  Idempotent (safe to call after deinit).
  [[nodiscard]] bool init(Resources& res);

  // Record the params update + barriers + push data + Dispatch.
  // Caller must guarantee the pipeline is valid (pipeline != nullptr).
  // `slots.paramsAddress` is overwritten with the params buffer address, so
  // callers may leave it at 0.
  void dispatch(dx12::CommandList                             cmd,
                Resources&                                    res,
                glm::uvec3                                    blockCount,
                const render_shaderio::CompositingShaderData& params,
                render_shaderio::CompositingShaderIO          slots);

  // (Re)allocate the bloom, fog-blur and local-exposure images and the
  // eye-adaptation partials buffer to match the post-upscale output
  // resolution.  Safe to call repeatedly; existing images (and their heap
  // slots) are released first.  Records the initial layout transitions
  // through a scoped command list.  Updates the memory-tracker entries
  // "Bloom buffer A/B", "Fog blur buffer", "Local luminance image",
  // "Local exposure scratch/history A/B" and "Compositing luma partials".
  //
  // `beautyFormat` is the format of the G-buffer color attachment the
  // visibility-blur copy reads (rgba16f normally, rgba32f on the
  // DLSS-Off-Accumulation path).  The fog-blur intermediate is the
  // CopyTextureRegion destination for that attachment, so it must carry the
  // SAME format: a copy between formats of different texel block size is
  // invalid and reinterprets the source bits.
  void resizeOutput(Resources& res, glm::uvec2 outputSize, DXGI_FORMAT beautyFormat);

  // Destroy the compute pipeline, scratch images, params
  // buffer, and release every heap slot we own.  Drops the memory-tracker
  // entries.  Safe to call on a default-constructed Compositing.
  void deinit(Resources& res);

  // Heap-slot accessors used by Renderer::resolveCompositingSlots.
  uint32_t bloomASlot() const { return m_bloomASlot.srv; }
  uint32_t bloomBSlot() const { return m_bloomBSlot.srv; }
  uint32_t fogBlurSlot() const { return m_fogBlurSlot.srv; }
  uint32_t localLumaWriteSlot() const { return m_localLumaWriteSlot.srv; }
  uint32_t localLumaSampledSlot() const { return m_localLumaSampledSlot; }
  uint32_t localLumaSamplerSlot() const { return m_localLumaSamplerSlot; }
  uint32_t localBaseScratchSlot(uint32_t index) const { return m_localBaseScratchSlots[index].srv; }
  uint32_t localBaseHistorySlot(uint32_t index) const { return m_localBaseHistorySlots[index].srv; }
  uint32_t localAdaptFrameIndex() const { return m_localAdaptFrameIndex; }
  void     advanceLocalAdaptFrame() { ++m_localAdaptFrameIndex; }
  void     invalidateLocalBaseHistory() { m_localAdaptFrameIndex = 0; }
  uint32_t guideSamplerSlot() const { return m_guideSamplerSlot; }

  dx12::ComPtr<ID3D12PipelineState> pipeline;

  dx12::Image bloomA{};
  dx12::Image bloomB{};

  dx12::Image fogBlurBuffer{};

  dx12::Image                localLuma{};
  uint32_t                   localLumaMipLevels{0};
  std::array<dx12::Image, 2> localBaseScratch{};
  std::array<dx12::Image, 2> localBaseHistory{};

  int32_t guideVizMode{0};

private:
  // Per-pass uniform buffer holding CompositingShaderData, populated via
  // dx12::cmdUpdateBuffer (which captures the payload at recording time and
  // copies it into device memory before the dispatch reads it by address).
  // Allocated with headroom above sizeof(CompositingShaderData); see init().
  dx12::Buffer m_paramsBuffer{};
  uint64_t     m_paramsAddress{0};  // shader address of m_paramsBuffer

  // One float2 per wave of the tonemapping dispatch (eye-adaptation partial
  // sums), cleared before that pass and reduced by the adaptation pass.
  dx12::Buffer m_lumaPartials{};
  uint32_t     m_lumaPartialsPerGroup{0};  // slots per workgroup, for the smallest wave size

  // Heap slots owned by this pass: released by deinit, re-acquired by
  // resizeOutput when the underlying image is recreated. Invalid until then.
  dx12::ImageSlot                m_bloomASlot;
  dx12::ImageSlot                m_bloomBSlot;
  dx12::ImageSlot                m_fogBlurSlot;
  dx12::ImageSlot                m_localLumaWriteSlot;
  uint32_t                       m_localLumaSampledSlot{dx12::kInvalidSlot};  // SRV over the mip chain
  uint32_t                       m_localLumaSamplerSlot{dx12::kInvalidSlot};
  std::array<dx12::ImageSlot, 2> m_localBaseScratchSlots{};
  std::array<dx12::ImageSlot, 2> m_localBaseHistorySlots{};
  uint32_t                       m_localAdaptFrameIndex{0};

  // Shared linear, clamp-to-edge sampler for compositing guide textures.
  // Acquired once in init() and released in deinit().
  uint32_t m_guideSamplerSlot{dx12::kInvalidSlot};

  // Release every image and sampler slot resizeOutput acquired, without
  // destroying the images.  Used by resizeOutput before re-creating the
  // images and acquiring fresh slots.
  void releaseScratchSlots(Resources& res);

  // Destroy the images sized by resizeOutput and the luma partials buffer,
  // with their memory-tracker entries. Slots are released separately.
  void destroyOutputResources(Resources& res);
};
