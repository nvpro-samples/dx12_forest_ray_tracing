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

// The Direct3D 12 hosts of nvshaders_host with the DXIL they compile at build
// time, run once each:
// - SkySimpleDx12 / SkyPhysicalDx12 write finite, non-black radiance into
//   every texel, brighter at the sun (the center texel of a camera looking at
//   it) than at its opposite;
// - TonemapperDx12 maps a constant input to a constant 8-bit output, non-black
//   with auto-exposure off, constant with it on (histogram and exposure passes).

#include "conformance.hpp"
#include "upload_test_util.hpp"

#include <cmath>
#include <cstring>
#include <string>

#include <glm/gtc/matrix_transform.hpp>

#include <nvdx12/barriers.hpp>
#include <nvdx12/commands.hpp>
#include <nvdx12/formats.hpp>
#include <nvshaders_host/sky_dx12.hpp>
#include <nvshaders_host/tonemapper_dx12.hpp>

namespace {

using uptest::Direct;

constexpr uint32_t kSize = 32;

// A kSize x kSize image allowing unordered access, in UNORDERED_ACCESS, with its slot pair.
bool createTarget(const TestEnv& env, DXGI_FORMAT format, nvdx12::Image& image, nvdx12::ImageSlot& slot)
{
  D3D12_RESOURCE_DESC1 desc = DEFAULT_D3D12_RESOURCE_DESC1;
  desc.Width                = kSize;
  desc.Height               = kSize;
  desc.Format               = format;
  desc.Flags                = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  if(FAILED(env.alloc.createImage(image, desc, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS)))
    return false;
  slot = env.heap.acquireImageSlot();
  return slot.valid() && SUCCEEDED(env.heap.writeImageSlot(slot, image));
}

void destroyTarget(const TestEnv& env, nvdx12::Image& image, nvdx12::ImageSlot& slot)
{
  env.heap.releaseImageSlot(slot);
  slot = {};
  env.alloc.destroyImage(image);
}

// Records the copy of mip 0 of `image` into `readback` (created here).
bool recordReadback(const TestEnv& env, ID3D12GraphicsCommandList7* cmd, nvdx12::Image& image, nvdx12::Buffer& readback)
{
  const nvdx12::SubresourceFootprint fp = nvdx12::imageSubresourceFootprint(image, 0);
  if(FAILED(env.alloc.createBuffer(readback, fp.totalBytes, D3D12_RESOURCE_FLAG_NONE, nvdx12::MemoryUsage::eHostReadback)))
    return false;
  nvdx12::cmdCopyImageToBuffer(cmd, image, readback, 0);
  return true;
}

// Texel (x, y) of a readback of `image`, `bytes` bytes per texel.
const uint8_t* texel(const nvdx12::Image& image, const nvdx12::Buffer& readback, uint32_t x, uint32_t y, uint32_t bytes)
{
  const nvdx12::SubresourceFootprint fp = nvdx12::imageSubresourceFootprint(image, 0);
  return readback.mapping + fp.footprint.Offset + uint64_t(y) * fp.footprint.Footprint.RowPitch + uint64_t(x) * bytes;
}

// Renders `sky` looking at `target` and returns the luminance of every texel; false when the run failed.
template <typename Sky, typename Params>
bool renderSky(const TestEnv& env, Direct& direct, Sky& sky, const Params& params, const glm::vec3& target, std::vector<float>& luminance)
{
  nvdx12::Image     image;
  nvdx12::ImageSlot slot;
  nvdx12::Buffer    readback;
  bool              ok = createTarget(env, DXGI_FORMAT_R32G32B32A32_FLOAT, image, slot);
  if(ok)
  {
    const glm::mat4             view = glm::lookAt(glm::vec3(0.0f), target, glm::vec3(0.0f, 0.0f, 1.0f));
    const glm::mat4             proj = glm::perspectiveRH_ZO(glm::radians(60.0f), 1.0f, 0.1f, 100.0f);
    nvdx12::SemaphoreState      state;
    ID3D12GraphicsCommandList7* cmd = direct.begin(state);
    ok                              = cmd != nullptr;
    if(ok)
    {
      sky.runCompute(cmd, {kSize, kSize}, view, proj, params, slot);
      ok = recordReadback(env, cmd, image, readback);
    }
    ok = direct.submit(cmd, state) && ok;
  }
  luminance.clear();
  for(uint32_t y = 0; ok && y < kSize; y++)
  {
    for(uint32_t x = 0; x < kSize; x++)
    {
      const float* rgba = reinterpret_cast<const float*>(texel(image, readback, x, y, 16));
      luminance.push_back(0.2126f * rgba[0] + 0.7152f * rgba[1] + 0.0722f * rgba[2]);
    }
  }
  env.alloc.destroyBuffer(readback);
  destroyTarget(env, image, slot);
  return ok;
}

template <typename Sky, typename Params>
void testSky(const TestEnv& env, Direct& direct, const char* name, const Params& params)
{
  const std::string prefix = std::string("shaders_host: ") + name + ": ";
  Sky               sky;
  if(!env.check(SUCCEEDED(sky.init(&env.alloc, &env.heap)), prefix + "init with the build-time DXIL"))
  {
    sky.deinit();
    return;
  }
  const glm::vec3    sun(params.sunDirection.x, params.sunDirection.y, params.sunDirection.z);
  std::vector<float> towardSun, awayFromSun;
  const bool ok = renderSky(env, direct, sky, params, sun, towardSun) && renderSky(env, direct, sky, params, -sun, awayFromSun);
  bool positive = ok;
  for(size_t i = 0; positive && i < towardSun.size(); i++)
  {
    positive = std::isfinite(towardSun[i]) && std::isfinite(awayFromSun[i]) && towardSun[i] > 0.0f && awayFromSun[i] > 0.0f;
  }
  const size_t center = size_t(kSize / 2) * kSize + kSize / 2;
  env.check(positive, prefix + "finite, non-black radiance in every texel");
  env.check(positive && towardSun[center] > awayFromSun[center], prefix + "brighter at the sun than at its opposite");
  sky.deinit();
}

void testTonemapper(const TestEnv& env, Direct& direct)
{
  const std::string         prefix = "shaders_host: TonemapperDx12: ";
  nvshaders::TonemapperDx12 tonemapper;
  if(!env.check(SUCCEEDED(tonemapper.init(&env.alloc, &env.heap)), prefix + "init with the build-time DXIL"))
  {
    tonemapper.deinit();
    return;
  }

  // Constant linear input, sampled through an SRV slot.
  nvdx12::Image  input;
  nvdx12::Buffer upload;
  uint32_t       inputSlot = env.heap.acquireSlots();
  {
    D3D12_RESOURCE_DESC1 desc = DEFAULT_D3D12_RESOURCE_DESC1;
    desc.Width                = kSize;
    desc.Height               = kSize;
    desc.Format               = DXGI_FORMAT_R32G32B32A32_FLOAT;
    bool ok                   = inputSlot != nvdx12::kInvalidSlot && SUCCEEDED(env.alloc.createImage(input, desc))
              && SUCCEEDED(env.heap.writeSampledImageDescriptor(inputSlot, input));
    const nvdx12::SubresourceFootprint fp = nvdx12::imageSubresourceFootprint(input, 0);
    ok = ok && SUCCEEDED(env.alloc.createBuffer(upload, fp.totalBytes, D3D12_RESOURCE_FLAG_NONE, nvdx12::MemoryUsage::eHostUpload));
    if(ok)
    {
      const float color[4] = {0.5f, 0.25f, 0.125f, 1.0f};
      for(uint32_t y = 0; y < kSize; y++)
        for(uint32_t x = 0; x < kSize; x++)
          memcpy(upload.mapping + fp.footprint.Offset + uint64_t(y) * fp.footprint.Footprint.RowPitch + x * 16, color, 16);
    }
    if(!env.check(ok, prefix + "input image"))
    {
      env.heap.releaseSlots(inputSlot);
      env.alloc.destroyBuffer(upload);
      env.alloc.destroyImage(input);
      tonemapper.deinit();
      return;
    }
  }

  for(int autoExposure = 0; autoExposure <= 1; autoExposure++)
  {
    const std::string name = prefix + (autoExposure ? "auto-exposure on: " : "auto-exposure off: ");
    nvdx12::Image     output;
    nvdx12::ImageSlot outputSlot;
    nvdx12::Buffer    readback;
    bool              ok = createTarget(env, DXGI_FORMAT_R8G8B8A8_UNORM, output, outputSlot);
    if(ok)
    {
      shaderio::TonemapperData settings{};
      settings.dither       = 0;  // a constant input then maps to a constant output
      settings.autoExposure = autoExposure;
      nvdx12::SemaphoreState      state;
      ID3D12GraphicsCommandList7* cmd = direct.begin(state);
      ok                              = cmd != nullptr;
      if(ok)
      {
        if(autoExposure == 0)
        {
          nvdx12::cmdCopyBufferToImage(cmd, upload, 0, input);
        }
        nvdx12::cmdImageBarrier(cmd, input, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
        tonemapper.runCompute(cmd, {kSize, kSize}, settings, inputSlot, outputSlot);
        ok = recordReadback(env, cmd, output, readback);
      }
      ok = direct.submit(cmd, state) && ok;
    }
    bool constant = ok;
    if(ok)
    {
      uint32_t first = 0;
      memcpy(&first, texel(output, readback, 0, 0, 4), 4);
      for(uint32_t y = 0; constant && y < kSize; y++)
        for(uint32_t x = 0; constant && x < kSize; x++)
        {
          uint32_t value = 0;
          memcpy(&value, texel(output, readback, x, y, 4), 4);
          constant = value == first;
        }
      if(autoExposure == 0)
      {
        // Filmic mapping of (0.5, 0.25, 0.125): ordered, non-black channels.
        const uint8_t* rgba = texel(output, readback, 0, 0, 4);
        constant            = constant && rgba[0] > rgba[1] && rgba[1] > rgba[2] && rgba[2] > 0;
      }
    }
    env.check(constant, name + "a constant input maps to a constant output" + (autoExposure ? "" : " with ordered channels"));
    env.alloc.destroyBuffer(readback);
    destroyTarget(env, output, outputSlot);
  }

  env.heap.releaseSlots(inputSlot);
  env.alloc.destroyBuffer(upload);
  env.alloc.destroyImage(input);
  tonemapper.deinit();
}

}  // namespace

void runShadersHostSuite(const TestEnv& env)
{
  Direct direct(env);
  if(!env.check(direct.init(), "shaders_host: direct command pools"))
    return;
  testSky<nvshaders::SkySimpleDx12>(env, direct, "SkySimpleDx12", shaderio::SkySimpleParameters{});
  testSky<nvshaders::SkyPhysicalDx12>(env, direct, "SkyPhysicalDx12", shaderio::SkyPhysicalParameters{});
  testTonemapper(env, direct);
  direct.deinit();
}
