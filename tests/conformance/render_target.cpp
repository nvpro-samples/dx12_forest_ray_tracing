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

// RenderTarget: create-info validation; compute-only targets (UAVs, no RTVs)
// cleared through their UAVs, also after a resize that may reuse the memory of
// filled images; raster targets cleared through their RTVs (sRGB included) and their
// render passes (CLEAR and PRESERVE beginning accesses); every depth format
// cleared through the DSV and read back through the SRV in the color twin of
// the typeless image; MSAA color and depth resolves at the end of a render
// pass; layered targets; descriptor slots that keep their numbers.

#include "conformance.hpp"
#include "upload_test_util.hpp"

#include <array>
#include <cmath>
#include <cstring>
#include <string>

#include <nvdx12/barriers.hpp>
#include <nvdx12/commands.hpp>
#include <nvdx12/compute_pipeline.hpp>
#include <nvdx12/formats.hpp>
#include <nvdx12/graphics_pipeline.hpp>
#include <nvdx12/pipeline.hpp>
#include <nvdx12/render_target.hpp>
#include <nvdx12/shader_compiler.hpp>

namespace {

using nvdx12::ComPtr;
using nvdx12::RenderTarget;
using uptest::Direct;
using uptest::ExpectedErrors;

std::string name(const std::string& text)
{
  return "render_target: " + text;
}

constexpr std::string_view kDepthReadShader = R"hlsl(
#include <nvdx12/shaders/bindless.h>
struct DepthReadArgs
{
  uint srcSlot;  // depth SRV
  uint dstSlot;  // raw UAV of the output buffer
  uint width;
  uint height;
};
PUSH_CONSTANTS(DepthReadArgs, args);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
  Texture2D<float>    src = ResourceDescriptorHeap[args.srcSlot];
  RWByteAddressBuffer dst = ResourceDescriptorHeap[args.dstSlot];
  if(id.x < args.width && id.y < args.height)
    dst.Store(4 * (id.y * args.width + id.x), asuint(src.Load(int3(id.xy, 0))));
}
)hlsl";

struct DepthReadArgs
{
  uint32_t srcSlot;
  uint32_t dstSlot;
  uint32_t width;
  uint32_t height;
};

// Host-visible buffer the checks copy images into, one 512-byte aligned region per copy.
struct Readback
{
  const TestEnv& env;
  nvdx12::Buffer buffer;
  uint64_t       used{0};

  bool init(uint64_t size)
  {
    return SUCCEEDED(env.alloc.createBuffer(buffer, size, D3D12_RESOURCE_FLAG_NONE, nvdx12::MemoryUsage::eHostReadback));
  }
  void deinit() { env.alloc.destroyBuffer(buffer); }

  // Records the copy of (mip 0, `layer`) of `image` and returns where it lands.
  nvdx12::SubresourceFootprint record(ID3D12GraphicsCommandList7* cmd, nvdx12::Image& image, uint32_t layer = 0)
  {
    const nvdx12::SubresourceFootprint fp = nvdx12::imageSubresourceFootprint(image, 0, layer, used);
    nvdx12::cmdCopyImageToBuffer(cmd, image, buffer, used, 0, layer);
    used = uptest::alignUp(used + fp.totalBytes, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    return fp;
  }

  // True when every texel of a recorded region holds the `texelBytes` bytes at `expected`.
  bool allTexels(const nvdx12::SubresourceFootprint& fp, const void* expected, uint32_t texelBytes) const
  {
    for(uint32_t row = 0; row < fp.rowCount; row++)
    {
      const uint8_t* bytes = buffer.mapping + fp.footprint.Offset + uint64_t(row) * fp.footprint.Footprint.RowPitch;
      for(uint32_t x = 0; x < fp.footprint.Footprint.Width; x++)
      {
        if(memcmp(bytes + uint64_t(x) * texelBytes, expected, texelBytes) != 0)
        {
          return false;
        }
      }
    }
    return true;
  }

  uint64_t hash(const nvdx12::SubresourceFootprint& fp, uint64_t value) const
  {
    for(uint32_t row = 0; row < fp.rowCount; row++)
    {
      value = hashBytes(buffer.mapping + fp.footprint.Offset + uint64_t(row) * fp.footprint.Footprint.RowPitch,
                        fp.rowSizeInBytes, value);
    }
    return value;
  }
};

// Compute pass reading a depth SRV (Texture2D<float>) into a float buffer.
struct DepthReader
{
  const TestEnv&              env;
  nvdx12::ShaderCompiler      compiler;
  ComPtr<ID3D12RootSignature> rootSignature;
  ComPtr<ID3D12PipelineState> pso;
  nvdx12::Buffer              output;

  bool init(uint64_t maxTexels)
  {
    if(FAILED(compiler.init()))
    {
      return false;
    }
    compiler.addSearchPath(DXFOREST_NVPRO_CORE2_DIR);
    compiler.setMaxShaderModel(env.ctx.getFeatures().shaderModel);
    compiler.setCacheEnabled(false);
    ID3D12Device* device = env.ctx.getDevice();
    const nvdx12::ShaderBlob blob = compiler.compileSource(kDepthReadShader, "conformance_depth_read.hlsl", "cs_6_6", "main");
    if(!blob.valid())
    {
      printf("%s\n", blob.errors.c_str());
    }
    return blob.valid() && SUCCEEDED(nvdx12::createBindlessRootSignature(rootSignature, device))
           && SUCCEEDED(nvdx12::createComputePipeline(pso, device, rootSignature.Get(), blob))
           && SUCCEEDED(env.alloc.createBuffer(output, maxTexels * sizeof(float))) && output.uavSlot != nvdx12::kInvalidSlot;
  }
  void deinit()
  {
    env.alloc.destroyBuffer(output);
    pso.Reset();
    rootSignature.Reset();
    compiler.deinit();
  }

  // Reads `width` x `height` texels of the SRV at `slot` and copies them to `readback` at `offset`.
  void record(ID3D12GraphicsCommandList7* cmd, uint32_t slot, uint32_t width, uint32_t height, nvdx12::Buffer& readback, uint64_t offset)
  {
    // A previous record's copy may still read `output`.
    nvdx12::cmdMemoryBarrier(cmd, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                             D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
    env.heap.cmdBind(cmd);
    cmd->SetComputeRootSignature(rootSignature.Get());
    cmd->SetPipelineState(pso.Get());
    nvdx12::cmdPushConstants(cmd, DepthReadArgs{slot, output.uavSlot, width, height}, nvdx12::BindPoint::eCompute);
    cmd->Dispatch((width + 7) / 8, (height + 7) / 8, 1);
    nvdx12::cmdMemoryBarrier(cmd, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY,
                             D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_COPY_SOURCE);
    nvdx12::cmdCopyBuffer(cmd, output, 0, readback, offset, uint64_t(width) * height * sizeof(float));
  }

  static bool matches(const nvdx12::Buffer& readback, uint64_t offset, uint32_t count, float expected, float tolerance)
  {
    const float* values = reinterpret_cast<const float*>(readback.mapping + offset);
    for(uint32_t i = 0; i < count; i++)
    {
      if(std::fabs(values[i] - expected) > tolerance)
      {
        return false;
      }
    }
    return true;
  }
};

// Fills every color image of `rt` with the bytes of `upload`.
void fillColorImages(ID3D12GraphicsCommandList7* cmd, RenderTarget& rt, uint32_t colorCount, const nvdx12::Buffer& upload)
{
  for(uint32_t i = 0; i < colorCount; i++)
  {
    nvdx12::Image& image = rt.getColorImage(i);
    for(uint32_t layer = 0; layer < image.arrayLayers; layer++)
    {
      nvdx12::cmdCopyBufferToImage(cmd, upload, 0, image, 0, layer);
    }
  }
}

//--------------------------------------------------------------------------------------------------
// Create-info and lifecycle errors

void testValidation(const TestEnv& env, Direct& direct)
{
  const auto check   = env.check;
  const auto rejects = [&](const RenderTarget::CreateInfo& info, const std::string& what) {
    RenderTarget rt;
    HRESULT      hr;
    {
      ExpectedErrors quiet;
      hr = rt.init(info);
    }
    rt.deinit();
    check(hr == E_INVALIDARG, name(what + " -> E_INVALIDARG"));
  };

  const std::vector<DXGI_FORMAT> rgba16f = {DXGI_FORMAT_R16G16B16A16_FLOAT};
  rejects({}, "init without an allocator");
  rejects({.alloc = &env.alloc}, "no color, depth or stencil format");
  rejects({.alloc = &env.alloc, .colorFormats = {DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN}}, "a DXGI_FORMAT_UNKNOWN color format");
  rejects({.alloc = &env.alloc, .depthFormat = DXGI_FORMAT_D32_FLOAT, .stencilFormat = DXGI_FORMAT_D24_UNORM_S8_UINT},
          "different depth and stencil formats");
  rejects({.alloc = &env.alloc, .colorFormats = rgba16f, .layerCount = 0}, "layerCount 0");
  rejects({.alloc = &env.alloc, .colorFormats = rgba16f, .msaa = {.samples = 4}}, "MSAA color without colorResolve");
  rejects({.alloc = &env.alloc, .colorFormats = rgba16f, .msaa = {.samples = 4, .colorResolve = D3D12_RESOLVE_MODE_DECOMPRESS}},
          "resolve mode DECOMPRESS");
  rejects({.alloc         = &env.alloc,
           .depthFormat   = DXGI_FORMAT_D24_UNORM_S8_UINT,
           .stencilFormat = DXGI_FORMAT_D24_UNORM_S8_UINT,
           .msaa          = {.samples = 4, .stencilResolve = D3D12_RESOLVE_MODE_AVERAGE}},
          "stencil resolve AVERAGE");
  rejects({.alloc = &env.alloc, .colorFormats = {DXGI_FORMAT_R32_UINT}, .msaa = {.samples = 4, .colorResolve = D3D12_RESOLVE_MODE_AVERAGE}},
          "AVERAGE resolve of an integer color format");
  rejects({.alloc = &env.alloc, .colorFormats = rgba16f, .layouts = {.color = D3D12_BARRIER_LAYOUT_COPY_DEST}}, "layouts.color COPY_DEST");
  rejects({.alloc = &env.alloc, .depthFormat = DXGI_FORMAT_D32_FLOAT, .layouts = {.depth = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE}},
          "layouts.depth SHADER_RESOURCE");
  rejects({.alloc        = &env.alloc,
           .colorFormats = rgba16f,
           .msaa         = {.samples = 4, .colorResolve = D3D12_RESOLVE_MODE_AVERAGE},
           .layouts      = {.color = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS}},
          "MSAA with layouts.color UNORDERED_ACCESS");
  rejects({.alloc = &env.alloc, .colorFormats = rgba16f, .colorFlags = D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS},
          "colorFlags without ALLOW_RENDER_TARGET or ALLOW_UNORDERED_ACCESS");
  rejects({.alloc        = &env.alloc,
           .colorFormats = rgba16f,
           .colorFlags   = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
           .layouts      = {.color = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS}},
          "layouts.color UNORDERED_ACCESS without ALLOW_UNORDERED_ACCESS");
  rejects({.alloc       = &env.alloc,
           .depthFormat = DXGI_FORMAT_D32_FLOAT,
           .depthFlags  = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET},
          "depthFlags with ALLOW_RENDER_TARGET");

  nvdx12::SemaphoreState      state;
  ID3D12GraphicsCommandList7* cmd = direct.begin(state);
  if(!check(cmd != nullptr, name("validation command list")))
  {
    return;
  }
  {
    RenderTarget rt;
    {
      ExpectedErrors quiet;
      check(rt.update(cmd, {4, 4}) == E_INVALIDARG, name("update before init -> E_INVALIDARG"));
    }
    check(SUCCEEDED(rt.init({.alloc = &env.alloc, .colorFormats = rgba16f})), name("init"));
    {
      ExpectedErrors quiet;
      check(rt.init({.alloc = &env.alloc, .colorFormats = rgba16f}) == E_INVALIDARG, name("double init -> E_INVALIDARG"));
    }
    check(SUCCEEDED(rt.update(cmd, {8, 4})) && rt.getSize().width == 8 && rt.getAspectRatio() == 2.0f, name("update sets the size"));
    {
      ExpectedErrors quiet;
      check(rt.update(cmd, {0, 4}) == E_INVALIDARG && rt.getSize().width == 8 && rt.getColorImage(0),
            name("a zero extent fails and keeps the images"));
      check(rt.setMsaa({.samples = 4}) == E_INVALIDARG && rt.getSampleCount() == 1,
            name("setMsaa with an invalid configuration fails and keeps the configuration"));
    }
    // The list references the images: it completes before they are destroyed.
    direct.submit(cmd, state);
    rt.deinit();
  }
  cmd = direct.begin(state);
  if(!check(cmd != nullptr, name("validation command list")))
  {
    return;
  }
  {
    // UNORDERED_ACCESS working layout: every color image needs a typed UAV, which sRGB formats do not have.
    RenderTarget rt;
    check(SUCCEEDED(rt.init({.alloc        = &env.alloc,
                             .colorFormats = {DXGI_FORMAT_R8G8B8A8_UNORM_SRGB},
                             .layouts      = {.color = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS}})),
          name("init sRGB with layouts.color UNORDERED_ACCESS"));
    {
      ExpectedErrors quiet;
      check(rt.update(cmd, {4, 4}) == E_INVALIDARG && rt.getSize().width == 0,
            name("update of an sRGB target in UNORDERED_ACCESS -> E_INVALIDARG, no images"));
    }
    rt.deinit();
    check(SUCCEEDED(rt.init({.alloc = &env.alloc, .colorFormats = {DXGI_FORMAT_R8G8B8A8_UNORM_SRGB}, .colorFlags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS})),
          name("init sRGB with colorFlags ALLOW_UNORDERED_ACCESS"));
    {
      ExpectedErrors quiet;
      check(rt.update(cmd, {4, 4}) == E_INVALIDARG, name("ALLOW_UNORDERED_ACCESS on an sRGB format -> E_INVALIDARG"));
    }
    rt.deinit();
  }
  direct.submit(cmd, state);
}

//--------------------------------------------------------------------------------------------------
// Compute-only targets: UAVs, no RTVs, resting in UNORDERED_ACCESS

void testComputeOnly(const TestEnv& env, Direct& direct)
{
  const auto                     check      = env.check;
  const std::vector<DXGI_FORMAT> formats    = {DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R32_UINT,
                                               DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16_FLOAT};
  const uint32_t                 colorCount = uint32_t(formats.size());
  RenderTarget                   rt;
  if(!check(SUCCEEDED(rt.init({.alloc        = &env.alloc,
                               .colorFormats = formats,
                               .colorFlags   = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                               .layouts      = {.color = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS},
                               .debugName    = "conformance compute"})),
            name("compute-only: init")))
  {
    return;
  }
  nvdx12::Buffer upload;
  Readback       readback{env};
  bool ok = SUCCEEDED(env.alloc.createBuffer(upload, 64 * 1024, D3D12_RESOURCE_FLAG_NONE, nvdx12::MemoryUsage::eHostUpload))
            && readback.init(1u << 20);
  std::vector<nvdx12::ImageSlot> slots;
  {
    nvdx12::SemaphoreState      state;
    ID3D12GraphicsCommandList7* cmd = direct.begin(state);
    ok                              = ok && cmd != nullptr && SUCCEEDED(rt.update(cmd, {16, 16}));
    bool layout                     = ok;
    for(uint32_t i = 0; ok && i < colorCount; i++)
    {
      const nvdx12::Image& image = rt.getColorImage(i);
      layout                     = layout && image.layout == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS && image.allowsUav()
               && (image.flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) == 0 && rt.getColorAttachmentView(i).ptr == 0
               && rt.getColorImageSlot(i).valid() && rt.getUiImageView(i).ptr != 0 && !rt.getColorImageResolved(i)
               && &rt.getSampleImage(i) == &rt.getColorImage(i);
      slots.push_back(rt.getColorImageSlot(i));
    }
    check(layout, name("compute-only: UAVs without RTVs, in UNORDERED_ACCESS, with slots and display SRVs"));
    if(ok)
    {
      memset(upload.mapping, 0xAB, upload.bufferSize);
      fillColorImages(cmd, rt, colorCount, upload);
    }
    ok = direct.submit(cmd, state) && ok;
  }
  // Resize: the new images may take the memory of the filled ones; cmdClear zeroes them through their UAVs.
  std::vector<nvdx12::SubresourceFootprint> zeros, values;
  {
    nvdx12::SemaphoreState      state;
    ID3D12GraphicsCommandList7* cmd = direct.begin(state);
    ok                              = ok && cmd != nullptr && SUCCEEDED(rt.update(cmd, {15, 16}));
    bool same                       = ok;
    for(uint32_t i = 0; ok && i < colorCount; i++)
    {
      same = same && rt.getColorImageSlot(i) == slots[i];
    }
    check(same && rt.getSize().width == 15, name("compute-only: a resize keeps the slot numbers"));
    if(ok)
    {
      rt.cmdClear(cmd);
      bool layout = true;
      for(uint32_t i = 0; i < colorCount; i++)
      {
        layout = layout && rt.getColorImage(i).layout == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
        zeros.push_back(readback.record(cmd, rt.getColorImage(i)));
      }
      check(layout, name("compute-only: cmdClear leaves the images in UNORDERED_ACCESS"));
      rt.cmdClear(cmd, {3.0f, 0.5f, 0.75f, 1.0f});
      for(uint32_t i = 0; i < colorCount; i++)
      {
        values.push_back(readback.record(cmd, rt.getColorImage(i)));
      }
    }
    ok = direct.submit(cmd, state) && ok;
  }
  bool zero = ok;
  for(uint32_t i = 0; zero && i < colorCount; i++)
  {
    const uint8_t nothing[16] = {};
    zero                      = readback.allTexels(zeros[i], nothing, nvdx12::formatBytesPerPixel(formats[i]));
  }
  check(zero, name("compute-only: cmdClear zeroes float, integer and packed images through their UAVs after a resize"));
  if(ok)
  {
    const float    rgba32f[4] = {3.0f, 0.5f, 0.75f, 1.0f};
    const uint32_t r32ui      = 3;
    const uint16_t rg16f[2]   = {0x4200, 0x3800};  // 3.0, 0.5
    check(readback.allTexels(values[0], rgba32f, 16) && readback.allTexels(values[1], &r32ui, 4)
              && readback.allTexels(values[3], rg16f, 4),
          name("compute-only: cmdClear values (float through ClearUnorderedAccessViewFloat, R32_UINT through ...Uint)"));
    // R10G10B10A2_UNORM: red clamps to 1, alpha 1 -> 3; green and blue within one step of the exact value.
    bool           packed = true;
    const uint8_t* row    = readback.buffer.mapping + values[2].footprint.Offset;
    uint32_t       texel  = 0;
    memcpy(&texel, row, 4);
    const uint32_t r = texel & 1023, g = (texel >> 10) & 1023, b = (texel >> 20) & 1023, a = texel >> 30;
    packed = r == 1023 && std::abs(int(g) - 512) <= 1 && std::abs(int(b) - 767) <= 1 && a == 3;
    check(packed, name("compute-only: cmdClear of R10G10B10A2_UNORM converts the float values"));
    uint64_t hash = hashBytes(nullptr, 0);
    hash          = readback.hash(values[0], hash);
    hash          = readback.hash(values[1], hash);
    hash          = readback.hash(values[3], hash);
    env.result("render_target.compute_clear", hash);
  }
  readback.deinit();
  env.alloc.destroyBuffer(upload);
  rt.deinit();
}

//--------------------------------------------------------------------------------------------------
// Raster targets: RTVs, DSV, render passes

void testRaster(const TestEnv& env, Direct& direct, DepthReader& depthReader)
{
  const auto                     check      = env.check;
  const std::vector<DXGI_FORMAT> formats    = {DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R16G16B16A16_FLOAT};
  const uint32_t                 colorCount = uint32_t(formats.size());
  constexpr uint32_t             kWidth = 20, kHeight = 11;
  RenderTarget                   rt;
  if(!check(SUCCEEDED(rt.init({.alloc = &env.alloc, .colorFormats = formats, .depthFormat = DXGI_FORMAT_D32_FLOAT, .debugName = "conformance raster"})),
            name("raster: init")))
  {
    return;
  }
  nvdx12::Buffer upload;
  Readback       readback{env};
  bool ok = SUCCEEDED(env.alloc.createBuffer(upload, 64 * 1024, D3D12_RESOURCE_FLAG_NONE, nvdx12::MemoryUsage::eHostUpload))
            && readback.init(1u << 20);
  {
    nvdx12::SemaphoreState      state;
    ID3D12GraphicsCommandList7* cmd = direct.begin(state);
    ok                              = ok && cmd != nullptr && SUCCEEDED(rt.update(cmd, {kWidth - 1, kHeight}));
    if(ok)
    {
      memset(upload.mapping, 0xAB, upload.bufferSize);
      fillColorImages(cmd, rt, colorCount, upload);
    }
    ok = direct.submit(cmd, state) && ok;
  }

  // Resize, then cmdClear through the RTVs (the sRGB image has no UAV), depth through the DSV.
  std::vector<nvdx12::SubresourceFootprint> zeros;
  uint64_t                                  depthOffset = 0;
  {
    nvdx12::SemaphoreState      state;
    ID3D12GraphicsCommandList7* cmd = direct.begin(state);
    ok                              = ok && cmd != nullptr && SUCCEEDED(rt.update(cmd, {kWidth, kHeight}));
    bool layout                     = ok;
    for(uint32_t i = 0; ok && i < colorCount; i++)
    {
      const nvdx12::Image& image = rt.getColorImage(i);
      layout                     = layout && image.layout == D3D12_BARRIER_LAYOUT_RENDER_TARGET && !image.allowsUav()
               && rt.getColorAttachmentView(i).ptr != 0 && rt.getColorImageSlot(i).valid();
    }
    const nvdx12::Image& depth = rt.getDepthImage();
    check(layout && depth.format == DXGI_FORMAT_R32_TYPELESS && depth.layout == D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE
              && rt.getDepthFormat() == DXGI_FORMAT_D32_FLOAT && rt.getDepthImageView().ptr != 0
              && rt.getDepthImageSlot() != nvdx12::kInvalidSlot && rt.getColorLayout() == D3D12_BARRIER_LAYOUT_RENDER_TARGET
              && rt.getColorSampleLayout() == D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
          name("raster: RTVs in RENDER_TARGET, typeless depth with a DSV and an SRV slot in DEPTH_STENCIL_WRITE"));
    if(ok)
    {
      rt.cmdClear(cmd, {0.0f, 0.0f, 0.0f, 0.0f}, {0.125f, 0});
      for(uint32_t i = 0; i < colorCount; i++)
      {
        zeros.push_back(readback.record(cmd, rt.getColorImage(i)));
      }
      nvdx12::cmdImageBarrier(cmd, rt.getDepthImage(), D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
      depthOffset = readback.used;
      depthReader.record(cmd, rt.getDepthImageSlot(), kWidth, kHeight, readback.buffer, depthOffset);
      readback.used += uptest::alignUp(uint64_t(kWidth) * kHeight * sizeof(float), D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    }
    ok = direct.submit(cmd, state) && ok;
  }
  bool zero = ok;
  for(uint32_t i = 0; zero && i < colorCount; i++)
  {
    const uint8_t nothing[16] = {};
    zero                      = readback.allTexels(zeros[i], nothing, nvdx12::formatBytesPerPixel(formats[i]));
  }
  check(zero, name("raster: cmdClear zeroes the color images through their RTVs (sRGB included) after a resize"));
  check(ok && DepthReader::matches(readback.buffer, depthOffset, kWidth * kHeight, 0.125f, 0.0f),
        name("raster: cmdClear clears the depth through the DSV; the SRV reads it"));

  // fillState and the render pass: CLEAR, then PRESERVE after a cmdClear.
  nvdx12::RenderTargetState       renderState;
  nvdx12::GraphicsPipelineCreator creator;
  rt.fillState(renderState);
  renderState.fillPipelineRenderingCreateInfo(creator);
  check(renderState.colorCount == colorCount && renderState.renderArea.right == LONG(kWidth)
            && renderState.renderArea.bottom == LONG(kHeight)
            && renderState.colorAttachments[0].cpuDescriptor.ptr == rt.getColorAttachmentView(0).ptr
            && renderState.colorAttachments[1].cpuDescriptor.ptr == rt.getColorAttachmentView(1).ptr
            && renderState.depthStencilAttachment.cpuDescriptor.ptr == rt.getDepthImageView().ptr
            && renderState.depthStencilAttachment.StencilBeginningAccess.Type == D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_NO_ACCESS
            && renderState.resolveSubresources.empty() && creator.colorFormats == formats
            && creator.renderingState.depthAttachmentFormat == DXGI_FORMAT_D32_FLOAT,
        name("raster: fillState and fillPipelineRenderingCreateInfo"));
  const float red[4]  = {1.0f, 0.0f, 0.0f, 1.0f};
  const float half[4] = {0.25f, 0.5f, 2.0f, 1.0f};
  std::copy_n(red, 4, renderState.colorAttachments[0].BeginningAccess.Clear.ClearValue.Color);
  std::copy_n(half, 4, renderState.colorAttachments[1].BeginningAccess.Clear.ClearValue.Color);
  renderState.depthStencilAttachment.DepthBeginningAccess.Clear.ClearValue.DepthStencil = {0.25f, 0};

  nvdx12::SubresourceFootprint cleared[2], preserved[2];
  uint64_t                     clearedDepth = 0, preservedDepth = 0;
  {
    nvdx12::SemaphoreState      state;
    ID3D12GraphicsCommandList7* cmd = direct.begin(state);
    ok                              = ok && cmd != nullptr;
    if(ok)
    {
      readback.used = 0;
      for(uint32_t i = 0; i < colorCount; i++)
      {
        nvdx12::cmdImageBarrier(cmd, rt.getColorImage(i), rt.getColorLayout());
      }
      nvdx12::cmdImageBarrier(cmd, rt.getDepthImage(), rt.getDepthLayout());
      renderState.cmdBeginRendering(cmd, {});
      cmd->EndRenderPass();
      for(uint32_t i = 0; i < colorCount; i++)
      {
        cleared[i] = readback.record(cmd, rt.getColorImage(i));
      }
      nvdx12::cmdImageBarrier(cmd, rt.getDepthImage(), D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
      clearedDepth = readback.used;
      depthReader.record(cmd, rt.getDepthImageSlot(), kWidth, kHeight, readback.buffer, clearedDepth);
      readback.used += uptest::alignUp(uint64_t(kWidth) * kHeight * sizeof(float), D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);

      // cmdClear returns the images to their working layouts; PRESERVE keeps what it wrote.
      rt.cmdClear(cmd, {0.0f, 0.0f, 1.0f, 1.0f}, {0.75f, 0});
      renderState.cmdBeginRendering(cmd, {.colorLoad = D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_PRESERVE,
                                          .depthLoad = D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_PRESERVE});
      cmd->EndRenderPass();
      for(uint32_t i = 0; i < colorCount; i++)
      {
        preserved[i] = readback.record(cmd, rt.getColorImage(i));
      }
      nvdx12::cmdImageBarrier(cmd, rt.getDepthImage(), D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
      preservedDepth = readback.used;
      depthReader.record(cmd, rt.getDepthImageSlot(), kWidth, kHeight, readback.buffer, preservedDepth);
    }
    ok = direct.submit(cmd, state) && ok;
  }
  const uint8_t  redSrgb[4]  = {255, 0, 0, 255};
  const uint16_t halfRgba[4] = {0x3400, 0x3800, 0x4000, 0x3C00};  // 0.25, 0.5, 2.0, 1.0
  const uint8_t  blueSrgb[4] = {0, 0, 255, 255};
  const uint16_t blueRgba[4] = {0, 0, 0x3C00, 0x3C00};
  check(ok && readback.allTexels(cleared[0], redSrgb, 4) && readback.allTexels(cleared[1], halfRgba, 8)
            && DepthReader::matches(readback.buffer, clearedDepth, kWidth * kHeight, 0.25f, 0.0f),
        name("raster: cmdBeginRendering with CLEAR clears color (sRGB and float) and depth to the state's values"));
  check(ok && readback.allTexels(preserved[0], blueSrgb, 4) && readback.allTexels(preserved[1], blueRgba, 8)
            && DepthReader::matches(readback.buffer, preservedDepth, kWidth * kHeight, 0.75f, 0.0f),
        name("raster: cmdBeginRendering with PRESERVE keeps the contents cmdClear wrote"));
  if(ok)
  {
    uint64_t hash = hashBytes(nullptr, 0);
    for(uint32_t i = 0; i < colorCount; i++)
    {
      hash = readback.hash(cleared[i], hash);
      hash = readback.hash(preserved[i], hash);
    }
    env.result("render_target.raster", hash);
  }
  readback.deinit();
  env.alloc.destroyBuffer(upload);
  rt.deinit();
}

//--------------------------------------------------------------------------------------------------
// Depth formats: typeless images, DSV clears, SRV reads

void testDepthFormats(const TestEnv& env, Direct& direct, DepthReader& depthReader)
{
  struct DepthFormat
  {
    DXGI_FORMAT format;
    DXGI_FORMAT typeless;
    bool        stencil;
    const char* name;
    float       tolerance;  // of the stored clear value
  };
  const DepthFormat formats[] = {
      {DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R32_TYPELESS, false, "D32_FLOAT", 0.0f},
      {DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_R16_TYPELESS, false, "D16_UNORM", 1.0f / 65535.0f},
      {DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_R24G8_TYPELESS, true, "D24_UNORM_S8_UINT", 1.0f / 16777215.0f},
      {DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32G8X24_TYPELESS, true, "D32_FLOAT_S8X24_UINT", 0.0f}};
  constexpr uint32_t kWidth = 19, kHeight = 11;  // not multiples of the group size
  constexpr float    kClear = 0.25f;
  nvdx12::Buffer     readback;
  if(!env.check(SUCCEEDED(env.alloc.createBuffer(readback, uint64_t(kWidth) * kHeight * sizeof(float),
                                                 D3D12_RESOURCE_FLAG_NONE, nvdx12::MemoryUsage::eHostReadback)),
                name("depth: readback buffer")))
  {
    return;
  }
  for(size_t f = 0; f < std::size(formats); f++)
  {
    const DepthFormat&          format = formats[f];
    const std::string           prefix = std::string("depth ") + format.name + ": ";
    RenderTarget                rt;
    nvdx12::SemaphoreState      state;
    ID3D12GraphicsCommandList7* cmd = direct.begin(state);
    bool                        ok  = cmd != nullptr
              && SUCCEEDED(rt.init({.alloc         = &env.alloc,
                                    .depthFormat   = format.format,
                                    .stencilFormat = format.stencil ? format.format : DXGI_FORMAT_UNKNOWN,
                                    .debugName     = "conformance depth"}))
              && SUCCEEDED(rt.update(cmd, {kWidth, kHeight}));
    const nvdx12::Image& depth = rt.getDepthImage();
    env.check(ok && depth.format == format.typeless && depth.layout == D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE
                  && rt.getDepthImageView().ptr != 0 && rt.getDepthImageSlot() != nvdx12::kInvalidSlot,
              name(prefix + "created typeless, with a DSV and an SRV slot, in DEPTH_STENCIL_WRITE"));
    nvdx12::RenderTargetState depthOnly;
    rt.fillState(depthOnly, true);
    const D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE stencilAccess =
        format.stencil ? D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_CLEAR : D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_NO_ACCESS;
    env.check(depthOnly.colorCount == 0 && depthOnly.depthStencilAttachment.StencilBeginningAccess.Type == stencilAccess,
              name(prefix + "fillState(depthOnly) has no color and a stencil access only with a stencil format"));
    if(ok)
    {
      rt.cmdClear(cmd, {}, {kClear, 0});
      nvdx12::cmdImageBarrier(cmd, rt.getDepthImage(), D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
      depthReader.record(cmd, rt.getDepthImageSlot(), kWidth, kHeight, readback, 0);
    }
    ok = direct.submit(cmd, state) && ok;
    env.check(ok && DepthReader::matches(readback, 0, kWidth * kHeight, kClear, format.tolerance),
              name(prefix + "the value cmdClear wrote through the DSV reads back through the SRV"));
    rt.deinit();
  }
  env.alloc.destroyBuffer(readback);
}

//--------------------------------------------------------------------------------------------------
// MSAA: resolves at the end of the render pass

bool supportsSamples(const TestEnv& env, DXGI_FORMAT format, uint32_t samples)
{
  D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS levels{.Format = format, .SampleCount = samples};
  return SUCCEEDED(env.ctx.getDevice()->CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &levels, sizeof(levels)))
         && levels.NumQualityLevels > 0;
}

void testMsaa(const TestEnv& env, Direct& direct, DepthReader& depthReader)
{
  const auto         check  = env.check;
  constexpr uint32_t kWidth = 13, kHeight = 9, kSamples = 4;
  if(!supportsSamples(env, DXGI_FORMAT_R16G16B16A16_FLOAT, kSamples) || !supportsSamples(env, DXGI_FORMAT_D32_FLOAT, kSamples))
  {
    env.skip(name("MSAA"), "4 samples not supported");
    return;
  }
  RenderTarget rt;
  if(!check(SUCCEEDED(rt.init({.alloc        = &env.alloc,
                               .colorFormats = {DXGI_FORMAT_R16G16B16A16_FLOAT},
                               .depthFormat  = DXGI_FORMAT_D32_FLOAT,
                               .msaa = {.samples = kSamples, .colorResolve = D3D12_RESOLVE_MODE_AVERAGE, .depthResolve = D3D12_RESOLVE_MODE_MIN},
                               .debugName = "conformance MSAA"})),
            name("MSAA: init")))
  {
    return;
  }
  Readback readback{env};
  bool     ok = readback.init(1u << 20);
  {
    nvdx12::SemaphoreState      state;
    ID3D12GraphicsCommandList7* cmd = direct.begin(state);
    ok                              = ok && cmd != nullptr && SUCCEEDED(rt.update(cmd, {kWidth, kHeight}));
    ok                              = direct.submit(cmd, state) && ok;
  }
  const nvdx12::ImageSlot slot = rt.getColorImageSlot();
  check(ok && rt.getColorImage().sampleCount == kSamples && rt.getColorImage().layout == D3D12_BARRIER_LAYOUT_RENDER_TARGET
            && rt.getColorImageResolved().sampleCount == 1 && rt.getColorImageResolved().layout == D3D12_BARRIER_LAYOUT_RESOLVE_DEST
            && &rt.getSampleImage() == &rt.getColorImageResolved() && !rt.getColorImage().allowsUav()
            && rt.getDepthImage().sampleCount == kSamples && rt.getDepthImage().layout == D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE
            && rt.getDepthImageResolved().sampleCount == 1
            && rt.getDepthImageResolved().layout == D3D12_BARRIER_LAYOUT_RESOLVE_DEST && rt.getColorAllocation() != nullptr
            && rt.getColorAllocationResolved() != nullptr && rt.getDepthAllocationResolved() != nullptr,
        name("MSAA: multisampled attachments in RENDER_TARGET / DEPTH_STENCIL_WRITE, resolve images in RESOLVE_DEST"));

  nvdx12::RenderTargetState renderState;
  rt.fillState(renderState);
  check(renderState.sampleCount == kSamples && renderState.colorAttachments[0].EndingAccess.Type == D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_RESOLVE
            && renderState.depthStencilAttachment.DepthEndingAccess.Type == D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_RESOLVE
            && renderState.resolveSubresources.size() == 2,
        name("MSAA: fillState resolves color and depth"));
  {
    nvdx12::RenderTargetState intermediate;
    rt.fillState(intermediate, false, false);
    check(intermediate.colorAttachments[0].EndingAccess.Type == D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_PRESERVE
              && intermediate.resolveSubresources.empty(),
          name("MSAA: fillState without resolve preserves"));
  }
  const float color[4] = {0.25f, 0.5f, 0.75f, 1.0f};
  std::copy_n(color, 4, renderState.colorAttachments[0].BeginningAccess.Clear.ClearValue.Color);
  renderState.depthStencilAttachment.DepthBeginningAccess.Clear.ClearValue.DepthStencil = {0.5f, 0};

  nvdx12::SubresourceFootprint resolved, cleared;
  uint64_t                     depthOffset = 0;
  {
    nvdx12::SemaphoreState      state;
    ID3D12GraphicsCommandList7* cmd = direct.begin(state);
    ok                              = ok && cmd != nullptr;
    if(ok)
    {
      renderState.cmdBeginRendering(cmd, {});
      cmd->EndRenderPass();
      resolved = readback.record(cmd, rt.getSampleImage());
      nvdx12::cmdImageBarrier(cmd, rt.getDepthImageResolved(), D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
      depthOffset = readback.used;
      depthReader.record(cmd, rt.getDepthImageSlot(), kWidth, kHeight, readback.buffer, depthOffset);
      readback.used += uptest::alignUp(uint64_t(kWidth) * kHeight * sizeof(float), D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
      // cmdClear covers the multisampled and the resolve images.
      rt.cmdClear(cmd, {1.0f, 1.0f, 1.0f, 1.0f});
      cleared = readback.record(cmd, rt.getSampleImage());
    }
    ok = direct.submit(cmd, state) && ok;
  }
  const uint16_t halfColor[4] = {0x3400, 0x3800, 0x3A00, 0x3C00};  // 0.25, 0.5, 0.75, 1.0
  const uint16_t halfOnes[4]  = {0x3C00, 0x3C00, 0x3C00, 0x3C00};
  check(ok && readback.allTexels(resolved, halfColor, 8), name("MSAA: the render pass resolves the cleared color (AVERAGE)"));
  check(ok && DepthReader::matches(readback.buffer, depthOffset, kWidth * kHeight, 0.5f, 0.0f),
        name("MSAA: the render pass resolves the cleared depth (MIN); the depth slot reads the resolved image"));
  check(ok && readback.allTexels(cleared, halfOnes, 8), name("MSAA: cmdClear clears the resolve image"));
  if(ok)
  {
    env.result("render_target.msaa", readback.hash(cleared, readback.hash(resolved, hashBytes(nullptr, 0))));
  }

  // Back to one sample: the next update recreates the images without resolve, in the same slots.
  check(SUCCEEDED(rt.setSampleCount(1)), name("MSAA: setSampleCount(1)"));
  {
    nvdx12::SemaphoreState      state;
    ID3D12GraphicsCommandList7* cmd = direct.begin(state);
    ok                              = ok && cmd != nullptr && SUCCEEDED(rt.update(cmd, {kWidth, kHeight}));
    ok                              = direct.submit(cmd, state) && ok;
  }
  check(ok && rt.getColorImage().sampleCount == 1 && !rt.getColorImageResolved() && !rt.getDepthImageResolved()
            && &rt.getSampleImage() == &rt.getColorImage() && rt.getColorImageSlot() == slot,
        name("MSAA: setSampleCount(1) recreates single-sampled images without resolve, keeping the slots"));
  readback.deinit();
  rt.deinit();
}

// Depth-stencil resolves: both planes of a typeless D24_UNORM_S8_UINT image, and an
// image created in its depth format (no SRV).
void testMsaaDepthStencil(const TestEnv& env, Direct& direct, DepthReader& depthReader)
{
  const auto         check  = env.check;
  constexpr uint32_t kWidth = 11, kHeight = 7, kSamples = 4;
  if(!supportsSamples(env, DXGI_FORMAT_D24_UNORM_S8_UINT, kSamples) || !supportsSamples(env, DXGI_FORMAT_D32_FLOAT, kSamples))
  {
    env.skip(name("MSAA depth-stencil"), "4 samples not supported");
    return;
  }
  RenderTarget stencil, typed;
  bool         ok =
      SUCCEEDED(stencil.init(
          {.alloc         = &env.alloc,
           .depthFormat   = DXGI_FORMAT_D24_UNORM_S8_UINT,
           .stencilFormat = DXGI_FORMAT_D24_UNORM_S8_UINT,
           .msaa = {.samples = kSamples, .depthResolve = D3D12_RESOLVE_MODE_MAX, .stencilResolve = D3D12_RESOLVE_MODE_MAX}}))
      && SUCCEEDED(typed.init({.alloc       = &env.alloc,
                               .depthFormat = DXGI_FORMAT_D32_FLOAT,
                               .depthFlags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
                               .msaa = {.samples = kSamples, .depthResolve = D3D12_RESOLVE_MODE_AVERAGE}}));
  Readback readback{env};
  ok = readback.init(1u << 16) && ok;
  nvdx12::SubresourceFootprint typedDepth;
  uint64_t                     stencilDepth = 0;
  {
    nvdx12::SemaphoreState      state;
    ID3D12GraphicsCommandList7* cmd = direct.begin(state);
    ok                              = ok && cmd != nullptr && SUCCEEDED(stencil.update(cmd, {kWidth, kHeight}))
         && SUCCEEDED(typed.update(cmd, {kWidth, kHeight}));
    if(ok)
    {
      nvdx12::RenderTargetState stencilState, typedState;
      stencil.fillState(stencilState, true);
      stencilState.depthStencilAttachment.DepthBeginningAccess.Clear.ClearValue.DepthStencil   = {0.5f, 7};
      stencilState.depthStencilAttachment.StencilBeginningAccess.Clear.ClearValue.DepthStencil = {0.5f, 7};
      stencilState.cmdBeginRendering(cmd, {.stencilLoad  = D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_CLEAR,
                                           .stencilStore = D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_PRESERVE});
      cmd->EndRenderPass();
      typed.fillState(typedState, true);
      typedState.depthStencilAttachment.DepthBeginningAccess.Clear.ClearValue.DepthStencil = {0.25f, 0};
      typedState.cmdBeginRendering(cmd, {});
      cmd->EndRenderPass();

      nvdx12::cmdImageBarrier(cmd, stencil.getDepthImageResolved(), D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
      stencilDepth = readback.used;
      depthReader.record(cmd, stencil.getDepthImageSlot(), kWidth, kHeight, readback.buffer, stencilDepth);
      readback.used += uptest::alignUp(uint64_t(kWidth) * kHeight * sizeof(float), D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
      typedDepth = readback.record(cmd, typed.getDepthImageResolved());
    }
    ok = direct.submit(cmd, state) && ok;
  }
  const float quarter = 0.25f;
  check(ok && stencil.getDepthImageResolved() && stencil.getDepthImage().format == DXGI_FORMAT_R24G8_TYPELESS
            && DepthReader::matches(readback.buffer, stencilDepth, kWidth * kHeight, 0.5f, 1.0f / 16777215.0f),
        name("MSAA depth-stencil: D24_UNORM_S8_UINT resolves depth (stencil resolve requested); the depth slot reads it"));
  check(ok && typed.getDepthImage().format == DXGI_FORMAT_D32_FLOAT && typed.getDepthImageSlot() == nvdx12::kInvalidSlot
            && readback.allTexels(typedDepth, &quarter, 4),
        name("MSAA depth-stencil: a typed D32_FLOAT image without SRV resolves (AVERAGE) in its format"));
  readback.deinit();
  stencil.deinit();
  typed.deinit();
}

//--------------------------------------------------------------------------------------------------
// Layered targets

void testLayers(const TestEnv& env, Direct& direct)
{
  const auto         check   = env.check;
  constexpr uint32_t kLayers = 3;
  RenderTarget       compute, raster;
  bool               ok = SUCCEEDED(compute.init({.alloc        = &env.alloc,
                                                  .colorFormats = {DXGI_FORMAT_R32_FLOAT},
                                                  .layerCount   = kLayers,
                                                  .colorFlags   = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                                  .layouts      = {.color = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS}}))
            && SUCCEEDED(raster.init({.alloc = &env.alloc, .colorFormats = {DXGI_FORMAT_R32_FLOAT}, .layerCount = kLayers}));
  Readback readback{env};
  ok = readback.init(1u << 16) && ok;
  nvdx12::SubresourceFootprint computeLast, rasterLast;
  {
    nvdx12::SemaphoreState      state;
    ID3D12GraphicsCommandList7* cmd = direct.begin(state);
    ok = ok && cmd != nullptr && SUCCEEDED(compute.update(cmd, {8, 8})) && SUCCEEDED(raster.update(cmd, {8, 8}));
    if(ok)
    {
      compute.cmdClear(cmd, {0.5f, 0.0f, 0.0f, 0.0f});
      computeLast = readback.record(cmd, compute.getColorImage(), kLayers - 1);
      nvdx12::RenderTargetState renderState;
      raster.fillState(renderState);
      renderState.colorAttachments[0].BeginningAccess.Clear.ClearValue.Color[0] = 0.25f;
      renderState.cmdBeginRendering(cmd, {});
      cmd->EndRenderPass();
      rasterLast = readback.record(cmd, raster.getColorImage(), kLayers - 1);
    }
    ok = direct.submit(cmd, state) && ok;
  }
  const float computeValue = 0.5f, rasterValue = 0.25f;
  check(ok && compute.getLayerCount() == kLayers && compute.getColorImage().arrayLayers == kLayers
            && readback.allTexels(computeLast, &computeValue, 4) && readback.allTexels(rasterLast, &rasterValue, 4),
        name("layers: cmdClear (UAV) and a CLEAR render pass (RTV array) reach the last layer"));
  readback.deinit();
  compute.deinit();
  raster.deinit();
}

}  // namespace

void runRenderTargetSuite(const TestEnv& env)
{
  Direct      direct(env);
  DepthReader depthReader{env};
  if(!env.check(direct.init() && depthReader.init(1024), name("command pools and depth read pipeline")))
  {
    depthReader.deinit();
    direct.deinit();
    return;
  }
  testValidation(env, direct);
  testComputeOnly(env, direct);
  testRaster(env, direct, depthReader);
  testDepthFormats(env, direct, depthReader);
  testMsaa(env, direct, depthReader);
  testMsaaDepthStencil(env, direct, depthReader);
  testLayers(env, direct);
  direct.deinit();
  depthReader.deinit();
}
