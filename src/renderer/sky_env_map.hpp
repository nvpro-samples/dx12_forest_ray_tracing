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

#include <cstdint>
#include <glm/glm.hpp>

#include "dx12/dx12_common.hpp"
#include "dx12/dx12_context.hpp"
#include "dx12/dx12_resources.hpp"
#include "dx12/dx12_descriptor_heap.hpp"  // dx12::kInvalidSlot.
#include "nvshaders/sky_io.h.slang"

struct Resources;

// Owns the pre-computed lat/long sky environment map and everything the
// renderer needs to keep it current:
//   - m_image         : 2D RGBA32F lat/long sky env map, baked by a compute
//                       pipeline that consumes m_paramsBuffer.
//   - m_pipeline      : compute pipeline that reads SkyPhysicalParameters
//                       and writes one texel of the env map per invocation.
//                       Runs purely off the descriptor heap: the output image
//                       is reached through a heap slot, the parameter buffer
//                       through its address, both ferried in via a single
//                       SkyEnvMapPush block (see shaders/renderer/sky_env_map.h).
//   - m_paramsBuffer  : buffer of SkyPhysicalParameters; consumed both by the
//                       bake pipeline above and by every downstream pass that
//                       needs sun direction / luminance (the RT shaders' sky
//                       helpers, the fog march).
//   - m_importancePipeline / m_importanceTreeBuffer :
//                       one-workgroup pass run after each bake that builds
//                       the equal-solid-angle luminance sum tree + alias
//                       table used for env-map importance sampling.
//   - m_outImageSlot  : ImageSlot of m_image in dx12::DescriptorHeapManager.
//                       Stable across update() calls; rewritten when m_image
//                       is reallocated (init/deinit cycles).
//
// Update flow: callers mutate params() directly and call markDirty() (or
// resize()), then update(cmd) re-uploads m_paramsBuffer and re-runs the
// compute passes. The bake is skipped when neither the parameters nor the
// extent changed since the last one. After the bake the image is transitioned
// to SHADER_RESOURCE so the miss shader and fog passes can sample it.
class SkyEnvMap
{
public:
  [[nodiscard]] bool init(Resources& res);
  void               deinit(Resources& res);

  [[nodiscard]] bool initPipeline(Resources& res);
  void               deinitPipeline(Resources& res);

  // Re-bakes the env map if the parameters or extent changed since the
  // last call. Must be called with a recording command list; uploads
  // the current parameters to paramsBuffer as well.
  void update(dx12::CommandList cmd);

  // Force the next update() to re-bake even if the parameter values look
  // unchanged (used after extent changes, scene resets, etc.).
  void markDirty() { m_paramsDirty = true; }

  shaderio::SkyPhysicalParameters&       params() { return m_params; }
  const shaderio::SkyPhysicalParameters& params() const { return m_params; }

  const dx12::Image&  image() const { return m_image; }
  dx12::Image&        image() { return m_image; }
  const dx12::Buffer& paramsBuffer() const { return m_paramsBuffer; }
  const dx12::Buffer& importanceTreeBuffer() const { return m_importanceTreeBuffer; }

  // Heap slots exposed for downstream consumers (fog / compositing / RT).
  // The image slot is the SRV of the pair the bake pipeline stores into
  // (docs/DX12_PORTING_GUIDE.md section 3). The sampler slot mirrors the
  // env-map sampler (WRAP U / CLAMP V) for lat-long sampling.
  uint32_t getImageSlot() const { return m_outImageSlot.srv; }
  uint32_t getSamplerSlot() const { return m_samplerSlot; }

  glm::uvec2 size() const { return m_size; }

  // Reallocate after in-flight users finish (no-op on an unchanged extent; only
  // records the size before init()). Callers must refresh downstream bindings
  // (populateRtBindings) after a resize because the image and heap slots can
  // change. Returns false only if the re-init fails.
  [[nodiscard]] bool resize(Resources& res, glm::uvec2 newSize);

private:
  // Records the extent only; resize() reallocates the image to match.
  void setSize(glm::uvec2 size)
  {
    m_size        = size;
    m_paramsDirty = true;
  }

  dx12::Image                       m_image{};
  glm::uvec2                        m_size{2048, 1024};
  dx12::ComPtr<ID3D12PipelineState> m_pipeline;
  dx12::ComPtr<ID3D12PipelineState> m_importancePipeline;

  // m_lastParams is the snapshot of the params we last baked with; update()
  // skips the GPU work when memcmp(m_params, m_lastParams) shows the values
  // are unchanged (and m_paramsDirty isn't forced).
  shaderio::SkyPhysicalParameters m_params{};
  shaderio::SkyPhysicalParameters m_lastParams{};
  bool                            m_paramsDirty{true};

  // Buffer mirroring m_params on the GPU. The bake pipeline reads it through
  // pc.skyParamAddress; downstream RT passes read the same buffer through
  // RtBindings::skyParamAddress (see shaders/renderer/raytrace_common.h).
  dx12::Buffer m_paramsBuffer{};
  dx12::Buffer m_importanceTreeBuffer{};

  // ImageSlot of m_image, invalid until init() acquires it.
  dx12::ImageSlot m_outImageSlot;

  // Companion sampler-heap slot (WRAP U / CLAMP V, linear). Acquired alongside
  // m_outImageSlot in init(); released in deinit().
  uint32_t m_samplerSlot{dx12::kInvalidSlot};

  // Cached for descriptor rewriting on resize (heap stays alive, the
  // image is recreated).
  dx12::DescriptorHeapManager* m_resourceHeap{nullptr};

  dx12::Context* m_context{nullptr};
};
