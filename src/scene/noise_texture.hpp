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

#pragma once

#include "resources.hpp"

// Procedural 3D noise volume baked once on init via
// `shaders/scene/bake_noise_texture.comp.hlsl`.  Sampled by the cloud / fog
// shaders and the dust ray-marcher; read-only after the bake.
class NoiseTexture
{
public:
  NoiseTexture()  = default;
  ~NoiseTexture() = default;

  [[nodiscard]] bool init(Resources& res, uint32_t textureSize = 128, uint32_t seed = 0);
  void               deinit(Resources& res);

  // Heap slots consumed by the fog / froxel / RT pipelines.
  // Sentinel == dx12::kInvalidSlot when the heap
  // manager wasn't wired or ran out of slots.
  // Sampler uses WRAP addressing and is therefore distinct from the
  // CLAMP samplers shared by the terrain heightmap / water surface.
  uint32_t getImageSlot() const { return m_imageSlot.srv; }
  uint32_t getSamplerSlot() const { return m_samplerSlot; }

  // Pre-summed octave volume read by the cloud FBM: 2 * textureSize per axis,
  // level 0 = n(x) + 0.65 n(2x), level 1 = n(x), the noise volume itself.
  uint32_t getPresummedImageSlot() const { return m_presummedImageSlot.srv; }
  uint32_t getPresummedSamplerSlot() const { return m_presummedSamplerSlot; }

private:
  dx12::Image m_noiseTexture = {};
  // Bake pipeline on the global root signature.  The bake shader writes its
  // destination (3D R16F) through the UAV half of `m_imageSlot`, the
  // same pair the sampled reads use; seed/size flow through
  // `noise_texture_shaderio::BakeNoisePush`.
  dx12::ComPtr<ID3D12PipelineState> m_bakePipeline;
  uint32_t                          m_textureSize = 0;
  dx12::ImageSlot                   m_imageSlot;
  uint32_t                          m_samplerSlot = dx12::kInvalidSlot;

  dx12::Image                       m_presummedNoise = {};
  dx12::ComPtr<ID3D12PipelineState> m_presummedBakePipeline;
  dx12::ImageSlot                   m_presummedImageSlot;
  uint32_t                          m_presummedSamplerSlot = dx12::kInvalidSlot;

  [[nodiscard]] bool createPipeline(Resources& res);
  void               bakeNoiseTexture(dx12::CommandList cmd, Resources& res, uint32_t seed);
  [[nodiscard]] bool createPresummedNoise(Resources& res);
  void               bakePresummedNoise(dx12::CommandList cmd, Resources& res);
};
