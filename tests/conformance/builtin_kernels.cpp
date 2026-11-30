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

// The short barrier forms (cmdImageBarrier, cmdBufferBarrier) and the
// built-in kernels (BuiltinKernels::cmdGenerateMipmaps, cmdBlitImage):
// - the scopes the short forms record and track, for every layout, and the
//   tracked > layout precedence of the source scope;
// - observable stage ordering through the short forms alone: a pixel shader
//   reading what a dispatch wrote and writing what the next dispatch reads,
//   followed by a dispatch overwriting what the pixel shader read;
// - mip generation against a CPU area-filter reference on odd and
//   non-power-of-two sizes, 1D / 2D, arrays, float / half / UNORM formats,
//   the level means being preserved, plus the rejected cases;
// - blits into sub-rectangles keeping every texel outside the rectangle,
//   and a blit on a full descriptor heap recording nothing.
// RESULT lines hash exact integer readbacks or CPU references (filtered
// values may differ by an ulp between devices); the mipmap hash covers the
// CPU chain built from the level-0 readback, not the generated GPU levels.

#include "conformance.hpp"
#include "upload_test_util.hpp"

#include <DirectXPackedVector.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include <nvdx12/barriers.hpp>
#include <nvdx12/builtin_kernels.hpp>
#include <nvdx12/formats.hpp>
#include <nvdx12/graphics_pipeline.hpp>
#include <nvdx12/pipeline.hpp>
#include <nvdx12/shader_compiler.hpp>
#include <nvdx12/upload_ring.hpp>

namespace {

using nvdx12::ComPtr;
using uptest::alignUp;
using uptest::Direct;

//--------------------------------------------------------------------------------------------------
// Stage coverage of a sync mask, by the D3D12 definitions of the umbrella bits.

bool covers(D3D12_BARRIER_SYNC sync, D3D12_BARRIER_SYNC stage)
{
  const UINT s = UINT(sync);
  if((s & D3D12_BARRIER_SYNC_ALL) || (s & UINT(stage)) == UINT(stage))
    return true;
  constexpr UINT kShading = D3D12_BARRIER_SYNC_VERTEX_SHADING | D3D12_BARRIER_SYNC_PIXEL_SHADING
                            | D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_RAYTRACING;
  constexpr UINT kNonPixel = D3D12_BARRIER_SYNC_VERTEX_SHADING | D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_RAYTRACING;
  UINT covered = s;
  if(s & D3D12_BARRIER_SYNC_ALL_SHADING)
    covered |= kShading;
  if(s & D3D12_BARRIER_SYNC_NON_PIXEL_SHADING)
    covered |= kNonPixel;
  if(s & D3D12_BARRIER_SYNC_DRAW)
    covered |= D3D12_BARRIER_SYNC_INDEX_INPUT | D3D12_BARRIER_SYNC_VERTEX_SHADING | D3D12_BARRIER_SYNC_PIXEL_SHADING
               | D3D12_BARRIER_SYNC_DEPTH_STENCIL | D3D12_BARRIER_SYNC_RENDER_TARGET;
  return (covered & UINT(stage)) == UINT(stage);
}

constexpr D3D12_BARRIER_SYNC kShaderStages[] = {D3D12_BARRIER_SYNC_VERTEX_SHADING, D3D12_BARRIER_SYNC_PIXEL_SHADING,
                                                D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_RAYTRACING};

bool coversAllShaders(D3D12_BARRIER_SYNC sync)
{
  for(D3D12_BARRIER_SYNC stage : kShaderStages)
  {
    if(!covers(sync, stage))
      return false;
  }
  return true;
}

//--------------------------------------------------------------------------------------------------
// Shared state: compiler, root signature, upload ring, kernels.

struct Fixture
{
  const TestEnv&              env;
  Direct                      direct;
  ComPtr<ID3D12RootSignature> rootSignature;
  nvdx12::UploadRing          ring;
  nvdx12::BuiltinKernels      kernels;
  bool                        kernelsReady{false};
  // Slots the kernels hand back, freed once the list they were recorded into completed.
  std::vector<std::pair<uint32_t, uint32_t>> pendingSlots;

  explicit Fixture(const TestEnv& e)
      : env(e)
      , direct(e)
  {
  }

  bool init(nvdx12::ShaderCompiler& compiler)
  {
    if(!direct.init() || FAILED(nvdx12::createBindlessRootSignature(rootSignature, env.ctx.getDevice()))
       || FAILED(ring.init(env.directQueue, 4ull << 20)))
      return false;
    kernelsReady = SUCCEEDED(kernels.init({.device                = env.ctx.getDevice(),
                                           .compiler              = &compiler,
                                           .rootSignature         = rootSignature.Get(),
                                           .pushDataRootParameter = nvdx12::kRootParamPushData,
                                           .descriptorHeap        = &env.heap,
                                           .uploadRing            = &ring}));
    collectReleasedSlots();
    return kernelsReady;
  }
  void collectReleasedSlots()
  {
    kernels.setSlotReleaseCallback(
        [this](ID3D12CommandList*, uint32_t first, uint32_t count) { pendingSlots.emplace_back(first, count); });
  }
  void deinit()
  {
    direct.deinit();
    releasePending();
    kernels.deinit();
    ring.deinit();
    rootSignature.Reset();
  }
  void releasePending()
  {
    for(auto [first, count] : pendingSlots)
      env.heap.releaseSlots(first, count);
    pendingSlots.clear();
  }

  // Records with `record` into a fresh list (heaps and root signatures bound), submits and waits.
  bool run(const std::function<void(ID3D12GraphicsCommandList7*)>& record)
  {
    nvdx12::SemaphoreState      state;
    ID3D12GraphicsCommandList7* cmd = direct.begin(state);
    if(!cmd)
      return false;
    env.heap.cmdBind(cmd);
    cmd->SetComputeRootSignature(rootSignature.Get());
    cmd->SetGraphicsRootSignature(rootSignature.Get());
    record(cmd);
    const bool ok = direct.submit(cmd, state);
    releasePending();
    return ok;
  }
};

bool createImage(const TestEnv&           env,
                 nvdx12::Image&           image,
                 D3D12_RESOURCE_DIMENSION dimension,
                 DXGI_FORMAT              format,
                 uint32_t                 width,
                 uint32_t                 height,
                 uint32_t                 layers,
                 uint32_t                 mips,  // 0: full chain
                 D3D12_RESOURCE_FLAGS     flags)
{
  D3D12_RESOURCE_DESC1 desc{};
  desc.Dimension        = dimension;
  desc.Width            = width;
  desc.Height           = height;
  desc.DepthOrArraySize = uint16_t(layers);
  desc.MipLevels        = uint16_t(mips);
  desc.Format           = format;
  desc.SampleDesc.Count = 1;
  desc.Layout           = D3D12_TEXTURE_LAYOUT_UNKNOWN;
  desc.Flags            = flags;
  return SUCCEEDED(env.alloc.createImage(image, desc));
}

// Records the upload of tightly packed level-0 data of every layer
// (`texelBytes` per texel) through `upload`, which it creates.
bool recordLevel0Upload(const TestEnv&                           env,
                        ID3D12GraphicsCommandList7*              cmd,
                        nvdx12::Image&                           image,
                        const std::vector<std::vector<uint8_t>>& layers,
                        uint32_t                                 texelBytes,
                        nvdx12::Buffer&                          upload)
{
  uint64_t size = 0;
  for(uint32_t layer = 0; layer < image.arrayLayers; layer++)
  {
    size = alignUp(size, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    size += nvdx12::imageSubresourceFootprint(image, 0, layer, size).totalBytes;
  }
  if(!uptest::createBuffer(env, upload, std::max<uint64_t>(size, 256), nvdx12::MemoryUsage::eHostUpload))
    return false;
  nvdx12::cmdImageBarrier(cmd, image, D3D12_BARRIER_LAYOUT_COPY_DEST);
  uint64_t       offset = 0;
  const uint64_t row    = uint64_t(image.extent.width) * texelBytes;
  for(uint32_t layer = 0; layer < image.arrayLayers; layer++)
  {
    offset                                  = alignUp(offset, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    const nvdx12::SubresourceFootprint fp   = nvdx12::imageSubresourceFootprint(image, 0, layer, offset);
    const uint32_t                     rows = image.extent.height;
    for(uint32_t y = 0; y < rows; y++)
    {
      memcpy(upload.mapping + fp.footprint.Offset + uint64_t(y) * fp.footprint.Footprint.RowPitch,
             layers[layer].data() + y * row, row);
    }
    D3D12_TEXTURE_COPY_LOCATION src{};
    src.pResource       = upload.buffer.Get();
    src.Type            = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    src.PlacedFootprint = fp.footprint;
    D3D12_TEXTURE_COPY_LOCATION dst{};
    dst.pResource        = image.image.Get();
    dst.Type             = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    dst.SubresourceIndex = image.subresourceIndex(0, layer);
    cmd->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    offset += fp.totalBytes;
  }
  return true;
}

// Tightly packed texels of one subresource of a readback.
std::vector<uint8_t> readSub(const nvdx12::Buffer& readback, const uptest::SubCheck& sub, uint32_t texelBytes)
{
  const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& fp  = sub.footprint.footprint;
  const uint64_t                            row = uint64_t(fp.Footprint.Width) * texelBytes;
  std::vector<uint8_t>                      out(row * fp.Footprint.Height);
  for(uint32_t y = 0; y < fp.Footprint.Height; y++)
  {
    memcpy(out.data() + y * row, readback.mapping + fp.Offset + uint64_t(y) * fp.Footprint.RowPitch, row);
  }
  return out;
}

//--------------------------------------------------------------------------------------------------
// 1. Scopes of the short forms

void testShortFormScopes(const TestEnv& env, Fixture& fx)
{
  const auto check = env.check;
  using L          = D3D12_BARRIER_LAYOUT;

  // Destination scopes: every stage the layout can be used by.
  {
    const auto [srSync, srAccess] = nvdx12::layoutDestinationScope(D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
    check(coversAllShaders(srSync) && srAccess == D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
          "short forms: SHADER_RESOURCE scope covers vertex, pixel, compute and ray-tracing shaders");
    const auto [uaSync, uaAccess] = nvdx12::layoutDestinationScope(D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    check(coversAllShaders(uaSync) && covers(uaSync, D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW)
              && uaAccess == D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
          "short forms: UNORDERED_ACCESS scope covers every shader stage and ClearUnorderedAccessView");
    const auto [csSync, csAccess] = nvdx12::layoutDestinationScope(D3D12_BARRIER_LAYOUT_COPY_SOURCE);
    const auto [cdSync, cdAccess] = nvdx12::layoutDestinationScope(D3D12_BARRIER_LAYOUT_COPY_DEST);
    check(covers(csSync, D3D12_BARRIER_SYNC_COPY) && csAccess == D3D12_BARRIER_ACCESS_COPY_SOURCE
              && covers(cdSync, D3D12_BARRIER_SYNC_COPY) && cdAccess == D3D12_BARRIER_ACCESS_COPY_DEST,
          "short forms: COPY_SOURCE / COPY_DEST scopes are the copies");
    const auto [rtSync, rtAccess] = nvdx12::layoutDestinationScope(D3D12_BARRIER_LAYOUT_RENDER_TARGET);
    check(covers(rtSync, D3D12_BARRIER_SYNC_RENDER_TARGET) && rtAccess == D3D12_BARRIER_ACCESS_RENDER_TARGET,
          "short forms: RENDER_TARGET scope");
    const auto [cmSync, cmAccess] = nvdx12::layoutDestinationScope(D3D12_BARRIER_LAYOUT_COMMON);
    const auto [grSync, grAccess] = nvdx12::layoutDestinationScope(D3D12_BARRIER_LAYOUT_GENERIC_READ);
    check(cmSync == D3D12_BARRIER_SYNC_ALL && cmAccess == D3D12_BARRIER_ACCESS_COMMON
              && grSync == D3D12_BARRIER_SYNC_ALL && grAccess == D3D12_BARRIER_ACCESS_COMMON,
          "short forms: COMMON / GENERIC_READ wait for and release everything");
    const auto [unSync, unAccess] = nvdx12::layoutDestinationScope(D3D12_BARRIER_LAYOUT_UNDEFINED);
    check(unSync == D3D12_BARRIER_SYNC_ALL && unAccess == D3D12_BARRIER_ACCESS_NO_ACCESS,
          "short forms: a transition to UNDEFINED discards and allows later barriers (SYNC_ALL, NO_ACCESS)");
  }

  // Source scopes: tracked > layout > nothing.
  {
    const L layouts[]   = {D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                           D3D12_BARRIER_LAYOUT_COPY_SOURCE,     D3D12_BARRIER_LAYOUT_COPY_DEST,
                           D3D12_BARRIER_LAYOUT_RENDER_TARGET,   D3D12_BARRIER_LAYOUT_COMMON,
                           D3D12_BARRIER_LAYOUT_GENERIC_READ,    D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE};
    bool    untrackedOk = true;
    for(L from : layouts)
    {
      nvdx12::Image image;
      image.layout                       = from;
      const D3D12_TEXTURE_BARRIER b      = nvdx12::makeImageBarrier(image, D3D12_BARRIER_LAYOUT_COMMON);
      const auto [layoutSync, layoutAcc] = nvdx12::inferPipelineStageAccessTuple(from);
      untrackedOk = untrackedOk && b.SyncBefore == layoutSync && b.AccessBefore == layoutAcc && b.LayoutBefore == from
                    && b.LayoutAfter == D3D12_BARRIER_LAYOUT_COMMON && b.Flags == D3D12_TEXTURE_BARRIER_FLAG_NONE;
    }
    check(untrackedOk, "makeImageBarrier: an untracked image waits for the whole scope of its layout");

    nvdx12::Image pixelRead;
    pixelRead.layout                    = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
    pixelRead.stageMask                 = D3D12_BARRIER_SYNC_PIXEL_SHADING;
    pixelRead.accessMask                = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
    const D3D12_TEXTURE_BARRIER tracked = nvdx12::makeImageBarrier(pixelRead, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    check(tracked.SyncBefore == D3D12_BARRIER_SYNC_PIXEL_SHADING && tracked.AccessBefore == D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
          "makeImageBarrier: the tracked scope is the source scope");
    check(coversAllShaders(tracked.SyncAfter) && tracked.AccessAfter == D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
          "makeImageBarrier: the destination is the new layout's whole scope");

    nvdx12::Image               fresh;
    const D3D12_TEXTURE_BARRIER first = nvdx12::makeImageBarrier(fresh, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    check(first.SyncBefore == D3D12_BARRIER_SYNC_NONE && first.AccessBefore == D3D12_BARRIER_ACCESS_NO_ACCESS
              && first.LayoutBefore == D3D12_BARRIER_LAYOUT_UNDEFINED && first.Flags == D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
          "makeImageBarrier: a new image (UNDEFINED, untracked) has no prior access and is discarded");
    check(first.Subresources.IndexOrFirstMipLevel == 0xFFFFFFFFu && first.Subresources.NumMipLevels == 0,
          "makeImageBarrier: every subresource");
  }

  // Buffer short form.
  {
    nvdx12::Buffer             buffer;
    const D3D12_BUFFER_BARRIER b = nvdx12::makeBufferBarrier(buffer);
    check(coversAllShaders(b.SyncBefore) && coversAllShaders(b.SyncAfter)
              && covers(b.SyncBefore, D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW) && b.AccessBefore == D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
              && b.AccessAfter == D3D12_BARRIER_ACCESS_UNORDERED_ACCESS && b.Offset == 0 && b.Size == UINT64_MAX,
          "makeBufferBarrier: UAV to UAV over every shader stage and the whole buffer");
  }

  // Recorded on a real list: tracking, no-op on an unchanged layout, explicit scopes.
  {
    nvdx12::Image image;
    if(!check(createImage(env, image, D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, 1,
                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
              "short forms: create image"))
      return;
    bool       afterUa = false, unchanged = false, afterSr = false, explicitOk = false, toUndefined = false;
    const bool ran = fx.run([&](ID3D12GraphicsCommandList7* cmd) {
      nvdx12::cmdImageBarrier(cmd, image, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
      afterUa         = image.layout == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS && coversAllShaders(image.stageMask)
                        && image.accessMask == D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
      image.stageMask = D3D12_BARRIER_SYNC_COMPUTE_SHADING;  // as an explicit barrier would have tracked it
      nvdx12::cmdImageBarrier(cmd, image, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
      unchanged = image.stageMask == D3D12_BARRIER_SYNC_COMPUTE_SHADING;
      nvdx12::cmdImageBarrier(cmd, image, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
      afterSr = image.layout == D3D12_BARRIER_LAYOUT_SHADER_RESOURCE && coversAllShaders(image.stageMask)
                && image.accessMask == D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
      nvdx12::cmdImageMemoryBarrier(cmd, image,
                                    {.newLayout     = D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                                     .dstStageMask  = D3D12_BARRIER_SYNC_COPY,
                                     .dstAccessMask = D3D12_BARRIER_ACCESS_COPY_SOURCE});
      explicitOk = image.stageMask == D3D12_BARRIER_SYNC_COPY && image.accessMask == D3D12_BARRIER_ACCESS_COPY_SOURCE;
      nvdx12::cmdImageBarrier(cmd, image, D3D12_BARRIER_LAYOUT_UNDEFINED);
      toUndefined = image.layout == D3D12_BARRIER_LAYOUT_UNDEFINED && image.stageMask == D3D12_BARRIER_SYNC_ALL
                    && image.accessMask == D3D12_BARRIER_ACCESS_NO_ACCESS;
      nvdx12::cmdImageBarrier(cmd, image, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    });
    check(ran, "short forms: list executed");
    check(afterUa, "cmdImageBarrier tracks the new layout and its whole scope");
    check(unchanged, "cmdImageBarrier tracks nothing when the layout is current");
    check(afterSr, "cmdImageBarrier UNORDERED_ACCESS -> SHADER_RESOURCE tracks every shader stage");
    check(explicitOk, "cmdImageMemoryBarrier tracks its explicit destination scope");
    check(toUndefined, "cmdImageBarrier to UNDEFINED tracks no access, with a scope later barriers may follow");
    env.alloc.destroyImage(image);
  }
}

//--------------------------------------------------------------------------------------------------
// 2. Stage ordering through the short forms: dispatch -> pixel shader -> dispatch.

constexpr std::string_view kStageShaders = R"hlsl(
#include <nvdx12/shaders/bindless.h>
struct StageArgs
{
  uint dstSlot;  // UAV written (csFill, csCopy, psMain side output)
  uint srcSlot;  // SRV read (csCopy, psMain)
  uint seed;
  uint pad;
};
PUSH_CONSTANTS(StageArgs, args);

uint pattern(uint x, uint y, uint seed)
{
  uint h = x * 0x8da6b343u ^ y * 0xd8163841u ^ seed * 0xcb1ab31fu;
  h ^= h >> 13;
  h *= 0x5bd1e995u;
  h ^= h >> 15;
  return h;
}

[numthreads(8, 8, 1)]
void csFill(uint3 id : SV_DispatchThreadID)
{
  RWTexture2D<uint> dst = ResourceDescriptorHeap[args.dstSlot];
  uint w, h;
  dst.GetDimensions(w, h);
  if(id.x < w && id.y < h)
    dst[id.xy] = pattern(id.x, id.y, args.seed);
}

[numthreads(8, 8, 1)]
void csCopy(uint3 id : SV_DispatchThreadID)
{
  RWTexture2D<uint> dst = ResourceDescriptorHeap[args.dstSlot];
  Texture2D<uint>   src = ResourceDescriptorHeap[args.srcSlot];
  uint w, h;
  dst.GetDimensions(w, h);
  if(id.x < w && id.y < h)
    dst[id.xy] = src.Load(int3(id.xy, 0));
}

float4 vsMain(uint id : SV_VertexID) : SV_Position
{
  return float4(id == 1 ? 3.0 : -1.0, id == 2 ? 3.0 : -1.0, 0.5, 1.0);
}

uint psMain(float4 pos : SV_Position) : SV_Target0
{
  uint2             p    = uint2(pos.xy);
  Texture2D<uint>   src  = ResourceDescriptorHeap[args.srcSlot];
  RWTexture2D<uint> side = ResourceDescriptorHeap[args.dstSlot];
  side[p] = pattern(p.x, p.y, args.seed);
  return src.Load(int3(p, 0));
}
)hlsl";

struct StageArgs
{
  uint32_t dstSlot;
  uint32_t srcSlot;
  uint32_t seed;
  uint32_t pad;
};

uint32_t pattern(uint32_t x, uint32_t y, uint32_t seed)
{
  uint32_t h = (x * 0x8da6b343u) ^ (y * 0xd8163841u) ^ (seed * 0xcb1ab31fu);
  h ^= h >> 13;
  h *= 0x5bd1e995u;
  h ^= h >> 15;
  return h;
}

void testStageOrdering(const TestEnv& env, Fixture& fx, nvdx12::ShaderCompiler& compiler)
{
  const auto check = env.check;
  // The pipelines.
  ComPtr<ID3D12PipelineState> fillPso, copyPso, drawPso;
  {
    nvdx12::ShaderBlob fill = compiler.compileSource(kStageShaders, "conformance_stages.hlsl", "cs_6_6", "csFill");
    nvdx12::ShaderBlob copy = compiler.compileSource(kStageShaders, "conformance_stages.hlsl", "cs_6_6", "csCopy");
    nvdx12::ShaderBlob vs   = compiler.compileSource(kStageShaders, "conformance_stages.hlsl", "vs_6_6", "vsMain");
    nvdx12::ShaderBlob ps   = compiler.compileSource(kStageShaders, "conformance_stages.hlsl", "ps_6_6", "psMain");
    for(const nvdx12::ShaderBlob* b : {&fill, &copy, &vs, &ps})
    {
      if(!b->valid())
        printf("%s\n", b->errors.c_str());
    }
    if(!check(fill.valid() && copy.valid() && vs.valid() && ps.valid(), "stage ordering: shaders compile"))
      return;
    nvdx12::GraphicsPipelineState state;
    state.depthStencilState.DepthEnable = FALSE;
    state.rasterizationState.CullMode   = D3D12_CULL_MODE_NONE;
    nvdx12::GraphicsPipelineCreator creator;
    creator.pipelineInfo.pRootSignature          = fx.rootSignature.Get();
    creator.colorFormats                         = {DXGI_FORMAT_R32_UINT};
    creator.renderingState.depthAttachmentFormat = DXGI_FORMAT_UNKNOWN;
    creator.addShader(nvdx12::GraphicsShaderStage::eVertex, vs);
    creator.addShader(nvdx12::GraphicsShaderStage::ePixel, ps);
    ID3D12Device* device = env.ctx.getDevice();
    if(!check(SUCCEEDED(nvdx12::createComputePipeline(fillPso, device, fx.rootSignature.Get(), fill))
                  && SUCCEEDED(nvdx12::createComputePipeline(copyPso, device, fx.rootSignature.Get(), copy))
                  && SUCCEEDED(creator.createGraphicsPipeline(device, state, drawPso)),
              "stage ordering: pipelines"))
      return;
  }

  const uint32_t width  = env.stress ? 768 : 160;
  const uint32_t height = env.stress ? 512 : 96;
  const uint32_t rounds = env.stress ? 24 * env.iterations : 3;

  // A: written by dispatches, read by the pixel shader. B: render target.
  // C: written by the pixel shader through a UAV, read by a dispatch into E.
  nvdx12::Image a, b, c, e;
  bool          created = true;
  for(nvdx12::Image* img : {&a, &c, &e})
    created = created
              && createImage(env, *img, D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R32_UINT, width, height, 1, 1,
                             D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  created = created
            && createImage(env, b, D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R32_UINT, width, height, 1, 1,
                           D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
  nvdx12::Buffer readback;
  const uint64_t imageBytes = uptest::imageReadbackSize(a);
  created = created && uptest::createBuffer(env, readback, 3 * imageBytes, nvdx12::MemoryUsage::eHostReadback);
  ComPtr<ID3D12DescriptorHeap> rtvHeap;
  {
    D3D12_DESCRIPTOR_HEAP_DESC desc{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
    created = created && SUCCEEDED(env.ctx.getDevice()->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&rtvHeap)));
  }
  const uint32_t slots = env.heap.acquireSlots(5);  // A uav, A srv, C uav, C srv, E uav
  if(check(created && slots != nvdx12::kInvalidSlot, "stage ordering: resources"))
  {
    const D3D12_CPU_DESCRIPTOR_HANDLE rtv = rtvHeap->GetCPUDescriptorHandleForHeapStart();
    env.ctx.getDevice()->CreateRenderTargetView(b.image.Get(), nullptr, rtv);
    env.heap.writeStorageImageDescriptor(slots + 0, a, 0);
    env.heap.writeSampledImageDescriptor(slots + 1, a);
    env.heap.writeStorageImageDescriptor(slots + 2, c, 0);
    env.heap.writeSampledImageDescriptor(slots + 3, c);
    env.heap.writeStorageImageDescriptor(slots + 4, e, 0);

    std::mt19937_64 rng    = env.rng("builtin_kernels.stages");
    bool            allOk  = true;
    uint64_t        hash   = 0;
    const uint32_t  groupX = (width + 7) / 8, groupY = (height + 7) / 8;
    for(uint32_t round = 0; round < rounds; round++)
    {
      const uint32_t                seedA = uint32_t(rng()), seedC = uint32_t(rng()), seedJunk = uint32_t(rng());
      std::vector<uptest::SubCheck> checksB, checksE, checksA;
      const bool                    ran = fx.run([&](ID3D12GraphicsCommandList7* cmd) {
        // Dispatch writes A.
        nvdx12::cmdImageBarrier(cmd, a, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
        cmd->SetPipelineState(fillPso.Get());
        nvdx12::cmdPushConstants(cmd, StageArgs{slots + 0, 0, seedA, 0}, nvdx12::BindPoint::eCompute);
        cmd->Dispatch(groupX, groupY, 1);
        // Pixel shader reads A (compute write -> pixel read), writes C through a UAV and B as a target.
        nvdx12::cmdImageBarrier(cmd, a, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
        nvdx12::cmdImageBarrier(cmd, b, D3D12_BARRIER_LAYOUT_RENDER_TARGET);
        nvdx12::cmdImageBarrier(cmd, c, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
        cmd->SetPipelineState(drawPso.Get());
        cmd->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
        nvdx12::GraphicsPipelineState::cmdSetViewportAndScissor(cmd, nvdx12::Extent2D{width, height});
        cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        nvdx12::cmdPushConstants(cmd, StageArgs{slots + 2, slots + 1, seedC, 0}, nvdx12::BindPoint::eGraphics);
        cmd->DrawInstanced(3, 1, 0, 0);
        // A dispatch overwrites A (pixel read -> compute write).
        nvdx12::cmdImageBarrier(cmd, a, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
        cmd->SetPipelineState(fillPso.Get());
        nvdx12::cmdPushConstants(cmd, StageArgs{slots + 0, 0, seedJunk, 0}, nvdx12::BindPoint::eCompute);
        cmd->Dispatch(groupX, groupY, 1);
        // A dispatch reads C (pixel UAV write -> compute read) into E.
        nvdx12::cmdImageBarrier(cmd, c, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
        nvdx12::cmdImageBarrier(cmd, e, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
        cmd->SetPipelineState(copyPso.Get());
        nvdx12::cmdPushConstants(cmd, StageArgs{slots + 4, slots + 3, 0, 0}, nvdx12::BindPoint::eCompute);
        cmd->Dispatch(groupX, groupY, 1);
        // Copies read B, E and A.
        uptest::recordImageReadback(cmd, b, readback, 0, checksB);
        uptest::recordImageReadback(cmd, e, readback, imageBytes, checksE);
        uptest::recordImageReadback(cmd, a, readback, 2 * imageBytes, checksA);
      });
      if(!ran)
      {
        allOk = false;
        break;
      }
      const std::vector<uint8_t> dataB = readSub(readback, checksB[0], 4);
      const std::vector<uint8_t> dataE = readSub(readback, checksE[0], 4);
      const std::vector<uint8_t> dataA = readSub(readback, checksA[0], 4);
      const uint32_t*            pb    = reinterpret_cast<const uint32_t*>(dataB.data());
      const uint32_t*            pe    = reinterpret_cast<const uint32_t*>(dataE.data());
      const uint32_t*            pa    = reinterpret_cast<const uint32_t*>(dataA.data());
      uint32_t                   bad   = 0;
      for(uint32_t y = 0; y < height; y++)
      {
        for(uint32_t x = 0; x < width; x++)
        {
          const size_t i = size_t(y) * width + x;
          bad += pb[i] != pattern(x, y, seedA);
          bad += pe[i] != pattern(x, y, seedC);
          bad += pa[i] != pattern(x, y, seedJunk);
        }
      }
      if(bad != 0)
      {
        printf("  stage ordering round %u: %u mismatching texels\n", round, bad);
        allOk = false;
      }
      hash = hashBytes(dataB.data(), dataB.size(), hash);
      hash = hashBytes(dataE.data(), dataE.size(), hash);
      hash = hashBytes(dataA.data(), dataA.size(), hash);
    }
    check(allOk, "stage ordering: compute write -> pixel read, pixel read -> compute write, pixel UAV write -> compute read ("
                     + std::to_string(rounds) + " rounds, short forms only)");
    env.result("builtin_kernels.stage_ordering", hash);
    env.heap.releaseSlots(slots, 5);
  }
  for(nvdx12::Image* img : {&a, &b, &c, &e})
    env.alloc.destroyImage(*img);
  env.alloc.destroyBuffer(readback);
}

//--------------------------------------------------------------------------------------------------
// 3. Mipmaps against a CPU area-filter reference

enum class Kind
{
  eF32,
  eF16,
  eUnorm8
};

struct FormatInfo
{
  DXGI_FORMAT format;
  Kind        kind;
  uint32_t    channels;
  uint32_t    texelBytes() const { return channels * (kind == Kind::eF32 ? 4 : kind == Kind::eF16 ? 2 : 1); }
  double      tolerance() const { return kind == Kind::eF32 ? 1e-5 : kind == Kind::eF16 ? 1e-3 : 0.75 / 255.0; }
};

double decode(const FormatInfo& f, const uint8_t* texel, uint32_t c)
{
  switch(f.kind)
  {
    case Kind::eF32: {
      float v;
      memcpy(&v, texel + 4 * c, 4);
      return v;
    }
    case Kind::eF16: {
      uint16_t v;
      memcpy(&v, texel + 2 * c, 2);
      return DirectX::PackedVector::XMConvertHalfToFloat(v);
    }
    default:
      return texel[c] / 255.0;
  }
}

void encodeRandom(const FormatInfo& f, std::mt19937_64& rng, uint8_t* texel)
{
  for(uint32_t c = 0; c < f.channels; c++)
  {
    const float v = float(rng() % 1000001) / 1000000.0f;
    switch(f.kind)
    {
      case Kind::eF32:
        memcpy(texel + 4 * c, &v, 4);
        break;
      case Kind::eF16: {
        const uint16_t h = DirectX::PackedVector::XMConvertFloatToHalf(v);
        memcpy(texel + 2 * c, &h, 2);
        break;
      }
      default:
        texel[c] = uint8_t(rng());
        break;
    }
  }
}

// Level of one layer as doubles (channels interleaved).
struct Level
{
  uint32_t            width{}, height{};
  std::vector<double> v;
};

// The area-weighted reduction of `src` to floor(size / 2) (at least 1) per axis.
Level reduce(const Level& src, uint32_t channels)
{
  Level dst;
  dst.width  = std::max(1u, src.width / 2);
  dst.height = std::max(1u, src.height / 2);
  dst.v.assign(size_t(dst.width) * dst.height * channels, 0.0);
  auto taps = [](uint32_t d, uint32_t s, uint32_t n, uint32_t& first, double w[3]) -> uint32_t {
    if(s == n)
    {
      first = d;
      w[0]  = 1.0;
      return 1;
    }
    first = 2 * d;
    if(s == 2 * n)
    {
      w[0] = w[1] = 0.5;
      return 2;
    }
    w[0] = double(n - d) / s;
    w[1] = double(n) / s;
    w[2] = double(d + 1) / s;
    return 3;
  };
  for(uint32_t y = 0; y < dst.height; y++)
  {
    double         wy[3];
    uint32_t       y0;
    const uint32_t ny = taps(y, src.height, dst.height, y0, wy);
    for(uint32_t x = 0; x < dst.width; x++)
    {
      double         wx[3];
      uint32_t       x0;
      const uint32_t nx = taps(x, src.width, dst.width, x0, wx);
      for(uint32_t c = 0; c < channels; c++)
      {
        double sum = 0.0;
        for(uint32_t j = 0; j < ny; j++)
          for(uint32_t i = 0; i < nx; i++)
            sum += wx[i] * wy[j] * src.v[(size_t(y0 + j) * src.width + x0 + i) * channels + c];
        dst.v[(size_t(y) * dst.width + x) * channels + c] = sum;
      }
    }
  }
  return dst;
}

Level decodeLevel(const FormatInfo& f, const std::vector<uint8_t>& tight, uint32_t width, uint32_t height)
{
  Level l{width, height, std::vector<double>(size_t(width) * height * f.channels)};
  for(size_t t = 0; t < size_t(width) * height; t++)
    for(uint32_t c = 0; c < f.channels; c++)
      l.v[t * f.channels + c] = decode(f, tight.data() + t * f.texelBytes(), c);
  return l;
}

double mean(const Level& l, uint32_t channels, uint32_t c)
{
  double sum = 0.0;
  for(size_t t = 0; t < size_t(l.width) * l.height; t++)
    sum += l.v[t * channels + c];
  return sum / (double(l.width) * l.height);
}

// Hash of the CPU reference quantized to a fixed step per format kind (1/255 UNORM8,
// 1/512 F16, 1/4096 F32).
uint64_t hashQuantized(const Level& l, const FormatInfo& f, uint64_t hash)
{
  const double scale = f.kind == Kind::eUnorm8 ? 255.0 : f.kind == Kind::eF16 ? 512.0 : 4096.0;
  for(double v : l.v)
  {
    const int64_t q = int64_t(std::floor(v * scale + 0.5));
    hash            = hashBytes(&q, sizeof(q), hash);
  }
  return hash;
}

struct MipCase
{
  std::string              name;
  D3D12_RESOURCE_DIMENSION dimension;
  FormatInfo               format;
  uint32_t                 width, height, layers;
};

// Runs one case; `hash` receives the quantized CPU chain the GPU matched.
bool runMipCase(const TestEnv& env, Fixture& fx, const MipCase& mc, std::mt19937_64& rng, uint64_t& hash, bool verbose)
{
  const auto    check = env.check;
  const bool    is1D  = mc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
  nvdx12::Image image;
  if(!createImage(env, image, mc.dimension, mc.format.format, mc.width, is1D ? 1 : mc.height, mc.layers, 0,
                  D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
  {
    return check(false, "mipmaps " + mc.name + ": create image");
  }
  const uint32_t                    texelBytes = mc.format.texelBytes();
  std::vector<std::vector<uint8_t>> level0(mc.layers);
  for(auto& layer : level0)
  {
    layer.resize(size_t(image.extent.width) * image.extent.height * texelBytes);
    for(size_t t = 0; t < size_t(image.extent.width) * image.extent.height; t++)
      encodeRandom(mc.format, rng, layer.data() + t * texelBytes);
  }
  nvdx12::Buffer upload, readback;
  bool ok = uptest::createBuffer(env, readback, uptest::imageReadbackSize(image), nvdx12::MemoryUsage::eHostReadback);
  std::vector<uptest::SubCheck> subs;
  bool                          layoutOk = false, scopeOk = false;
  ok = ok && fx.run([&](ID3D12GraphicsCommandList7* cmd) {
    if(!recordLevel0Upload(env, cmd, image, level0, texelBytes, upload))
      return;
    fx.kernels.cmdGenerateMipmaps(cmd, image);
    layoutOk = image.layout == D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
    scopeOk  = coversAllShaders(image.stageMask) && image.accessMask == D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
    uptest::recordImageReadback(cmd, image, readback, 0, subs);
  });
  ok = ok && upload && subs.size() == size_t(image.mipLevels) * image.arrayLayers;

  bool   levelOk = ok, chainOk = ok, meanOk = ok;
  double worstLevel = 0.0, worstChain = 0.0, worstMean = 0.0;
  if(ok)
  {
    for(uint32_t layer = 0; layer < image.arrayLayers; layer++)
    {
      Level gpuPrev, cpu;
      for(uint32_t mip = 0; mip < image.mipLevels; mip++)
      {
        const uptest::SubCheck& sub = subs[image.subresourceIndex(mip, layer)];
        const Level gpu = decodeLevel(mc.format, readSub(readback, sub, texelBytes),
                                      sub.footprint.footprint.Footprint.Width, sub.footprint.footprint.Footprint.Height);
        if(mip == 0)
        {
          cpu = gpu;
        }
        else
        {
          // Against the filtered previous GPU level (one level's error), and
          // against the CPU chain from level 0 (float formats only).
          const Level ref = reduce(gpuPrev, mc.format.channels);
          cpu             = reduce(cpu, mc.format.channels);
          if(ref.width != gpu.width || ref.height != gpu.height)
          {
            levelOk = false;
            break;
          }
          for(size_t i = 0; i < gpu.v.size(); i++)
          {
            worstLevel = std::max(worstLevel, std::abs(gpu.v[i] - ref.v[i]));
            if(mc.format.kind == Kind::eF32)
              worstChain = std::max(worstChain, std::abs(gpu.v[i] - cpu.v[i]));
          }
          if(mc.format.kind == Kind::eF32)
          {
            for(uint32_t c = 0; c < mc.format.channels; c++)
              worstMean =
                  std::max(worstMean, std::abs(mean(gpu, mc.format.channels, c) - mean(gpuPrev, mc.format.channels, c)));
          }
        }
        hash    = hashQuantized(cpu, mc.format, hash);
        gpuPrev = gpu;
      }
    }
    levelOk = levelOk && worstLevel <= mc.format.tolerance();
    chainOk = worstChain <= 1e-5;
    meanOk  = worstMean <= 1e-5;
  }
  const bool all = ok && levelOk && chainOk && meanOk && layoutOk && scopeOk;
  if(verbose || !all)
  {
    check(ok, "mipmaps " + mc.name + ": generated and read back");
    check(levelOk, "mipmaps " + mc.name + ": every level is the area filter of the previous one");
    if(mc.format.kind == Kind::eF32)
    {
      check(chainOk, "mipmaps " + mc.name + ": the chain matches the CPU reference");
      check(meanOk, "mipmaps " + mc.name + ": every level keeps the mean of the previous one");
    }
    check(layoutOk && scopeOk, "mipmaps " + mc.name + ": left in SHADER_RESOURCE with every shader stage tracked");
  }
  if(!all)
  {
    printf("  %s: worst level error %g, chain error %g, mean drift %g\n", mc.name.c_str(), worstLevel, worstChain, worstMean);
  }
  env.alloc.destroyImage(image);
  env.alloc.destroyBuffer(upload);
  env.alloc.destroyBuffer(readback);
  return all;
}

void testMipmaps(const TestEnv& env, Fixture& fx)
{
  const auto       check = env.check;
  const FormatInfo f32x4{DXGI_FORMAT_R32G32B32A32_FLOAT, Kind::eF32, 4};
  const FormatInfo f32x1{DXGI_FORMAT_R32_FLOAT, Kind::eF32, 1};
  const FormatInfo f16x4{DXGI_FORMAT_R16G16B16A16_FLOAT, Kind::eF16, 4};
  const FormatInfo u8x4{DXGI_FORMAT_R8G8B8A8_UNORM, Kind::eUnorm8, 4};
  const FormatInfo u8x1{DXGI_FORMAT_R8_UNORM, Kind::eUnorm8, 1};
  constexpr auto   k2D = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  constexpr auto   k1D = D3D12_RESOURCE_DIMENSION_TEXTURE1D;

  const MipCase cases[] = {
      {"rgba32f 7x5", k2D, f32x4, 7, 5, 1},
      {"rgba32f 1x9", k2D, f32x4, 1, 9, 1},
      {"rgba32f 9x1", k2D, f32x4, 9, 1, 1},
      {"rgba32f 33x17 x3 layers", k2D, f32x4, 33, 17, 3},
      {"r32f 64x64 (power of two)", k2D, f32x1, 64, 64, 1},
      {"r32f 1D 13 x2 layers", k1D, f32x1, 13, 1, 2},
      {"rgba16f 37x23", k2D, f16x4, 37, 23, 1},
      {"rgba8 255x3", k2D, u8x4, 255, 3, 1},
      {"r8 1D 100", k1D, u8x1, 100, 1, 1},
      {"rgba8 61x45 x2 layers", k2D, u8x4, 61, 45, 2},
  };
  std::mt19937_64 rng  = env.rng("builtin_kernels.mipmaps");
  uint64_t        hash = 0;
  for(const MipCase& mc : cases)
    runMipCase(env, fx, mc, rng, hash, true);
  env.result("builtin_kernels.mipmaps", hash);

  if(env.stress)
  {
    const FormatInfo formats[]  = {f32x4, f32x1, f16x4, u8x4, u8x1};
    const uint32_t   count      = 150 * env.iterations;
    uint32_t         passed     = 0;
    uint64_t         stressHash = 0;
    for(uint32_t i = 0; i < count; i++)
    {
      MipCase mc;
      mc.dimension = (rng() % 5 == 0) ? k1D : k2D;
      mc.format    = formats[rng() % 5];
      mc.width     = uptest::randRange(rng, 1, 300);
      mc.height    = mc.dimension == k1D ? 1 : uptest::randRange(rng, 1, 300);
      mc.layers    = uptest::randRange(rng, 1, 4);
      mc.name = "random " + std::to_string(mc.width) + "x" + std::to_string(mc.height) + " x" + std::to_string(mc.layers);
      passed += runMipCase(env, fx, mc, rng, stressHash, false) ? 1 : 0;
    }
    check(passed == count, "mipmaps stress: " + std::to_string(passed) + " / " + std::to_string(count) + " random chains match the reference");
    env.result("builtin_kernels.mipmaps_stress", stressHash);
  }

  // Rejected images: nothing is recorded, the image keeps its layout, no slot leaks.
  {
    nvdx12::Image noUav, intFormat, volume;
    bool created = createImage(env, noUav, k2D, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, 16, 16, 1, 0, D3D12_RESOURCE_FLAG_NONE)
                   && createImage(env, intFormat, k2D, DXGI_FORMAT_R32_UINT, 16, 16, 1, 0, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
                   && createImage(env, volume, D3D12_RESOURCE_DIMENSION_TEXTURE3D, DXGI_FORMAT_R32_FLOAT, 8, 8, 8, 0,
                                  D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if(check(created, "mipmaps: create rejected images"))
    {
      const uint32_t used = env.heap.usedResourceDescriptors();
      fx.run([&](ID3D12GraphicsCommandList7* cmd) {
        env.expectLoggedErrors(3);
        fx.kernels.cmdGenerateMipmaps(cmd, noUav);
        fx.kernels.cmdGenerateMipmaps(cmd, intFormat);
        fx.kernels.cmdGenerateMipmaps(cmd, volume);
      });
      check(env.expectLoggedErrors(0) == 0, "mipmaps: each rejected image logs an error");
      check(noUav.layout == D3D12_BARRIER_LAYOUT_UNDEFINED && intFormat.layout == D3D12_BARRIER_LAYOUT_UNDEFINED
                && volume.layout == D3D12_BARRIER_LAYOUT_UNDEFINED && env.heap.usedResourceDescriptors() == used,
            "mipmaps: sRGB without UAV, integer formats and 3D images are rejected without recording anything");
    }
    for(nvdx12::Image* img : {&noUav, &intFormat, &volume})
      env.alloc.destroyImage(*img);
  }
}

//--------------------------------------------------------------------------------------------------
// 4. Blits into sub-rectangles

struct Rgba8
{
  uint32_t             width{}, height{};
  std::vector<uint8_t> texels;
  uint8_t*             at(uint32_t x, uint32_t y) { return texels.data() + (size_t(y) * width + x) * 4; }
  const uint8_t*       at(uint32_t x, uint32_t y) const { return texels.data() + (size_t(y) * width + x) * 4; }
};

// vkCmdBlitImage's sampling at the destination texel center, in double:
// expected value per channel (0..255), and for nearest whether the source
// texel is ambiguous (center within 1e-4 of a texel edge).
void blitReference(const Rgba8& src, nvdx12::Filter filter, const nvdx12::Rect2D& rect, uint32_t x, uint32_t y, double out[4], bool& ambiguous)
{
  const double u = (x + 0.5) / rect.width * src.width;
  const double v = (y + 0.5) / rect.height * src.height;
  ambiguous      = false;
  auto clampX    = [&](int64_t i) { return uint32_t(std::clamp<int64_t>(i, 0, src.width - 1)); };
  auto clampY    = [&](int64_t i) { return uint32_t(std::clamp<int64_t>(i, 0, src.height - 1)); };
  if(filter == nvdx12::Filter::eNearest)
  {
    ambiguous        = std::abs(u - std::round(u)) < 1e-4 || std::abs(v - std::round(v)) < 1e-4;
    const uint8_t* t = src.at(clampX(int64_t(std::floor(u))), clampY(int64_t(std::floor(v))));
    for(int c = 0; c < 4; c++)
      out[c] = t[c];
    return;
  }
  const double  px = u - 0.5, py = v - 0.5;
  const int64_t x0 = int64_t(std::floor(px)), y0 = int64_t(std::floor(py));
  const double  fx = px - x0, fy = py - y0;
  for(int c = 0; c < 4; c++)
  {
    const double a = src.at(clampX(x0), clampY(y0))[c], b = src.at(clampX(x0 + 1), clampY(y0))[c];
    const double d = src.at(clampX(x0), clampY(y0 + 1))[c], e = src.at(clampX(x0 + 1), clampY(y0 + 1))[c];
    out[c] = (a + (b - a) * fx) * (1 - fy) + (d + (e - d) * fx) * fy;
  }
}

struct BlitOp
{
  nvdx12::Filter filter;
  nvdx12::Rect2D rect;
};

// Blits `src` into the rectangles of `ops` in turn (one list), starting from
// `initial` (uploaded first) or from an UNDEFINED destination when it is
// null; checks every texel against the model. Returns false on a mismatch.
bool runBlits(const TestEnv&             env,
              Fixture&                   fx,
              const Rgba8&               src,
              uint32_t                   dstWidth,
              uint32_t                   dstHeight,
              const Rgba8*               initial,
              const std::vector<BlitOp>& ops,
              uint64_t&                  exactHash,
              uint64_t&                  refHash,
              std::string&               detail)
{
  nvdx12::Image  srcImage, dstImage;
  nvdx12::Buffer srcUpload, dstUpload, readback;
  bool ok = createImage(env, srcImage, D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, src.width,
                        src.height, 1, 1, D3D12_RESOURCE_FLAG_NONE)
            && createImage(env, dstImage, D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, dstWidth,
                           dstHeight, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
            && uptest::createBuffer(env, readback, uptest::imageReadbackSize(dstImage), nvdx12::MemoryUsage::eHostReadback);
  std::vector<uptest::SubCheck> subs;
  ok = ok && fx.run([&](ID3D12GraphicsCommandList7* cmd) {
    if(!recordLevel0Upload(env, cmd, srcImage, {src.texels}, 4, srcUpload))
      return;
    if(initial && !recordLevel0Upload(env, cmd, dstImage, {initial->texels}, 4, dstUpload))
      return;
    for(size_t i = 0; i < ops.size(); i++)
    {
      // Blits into one destination are unordered dispatches (as vkCmdBlitImage
      // calls are), so overlapping rectangles need a barrier in between; the
      // layout stays UNORDERED_ACCESS, which cmdImageBarrier would skip.
      if(i > 0)
        nvdx12::cmdMemoryBarrier(cmd);
      fx.kernels.cmdBlitImage(cmd, srcImage, dstImage, ops[i].filter, ops[i].rect);
    }
    uptest::recordImageReadback(cmd, dstImage, readback, 0, subs);
  });
  ok = ok && subs.size() == 1;
  if(ok)
  {
    const std::vector<uint8_t> got = readSub(readback, subs[0], 4);
    // Model: the last blit covering a texel defines it, else the initial content.
    uint32_t bad = 0;
    for(uint32_t y = 0; y < dstHeight; y++)
    {
      for(uint32_t x = 0; x < dstWidth; x++)
      {
        const uint8_t* g    = got.data() + (size_t(y) * dstWidth + x) * 4;
        int            last = -1;
        for(int i = int(ops.size()) - 1; i >= 0 && last < 0; i--)
        {
          const nvdx12::Rect2D& r = ops[i].rect;
          const uint32_t        w = r.width ? r.width : dstWidth, h = r.height ? r.height : dstHeight;
          if(x >= r.x && x < r.x + w && y >= r.y && y < r.y + h)
            last = i;
        }
        if(last < 0)
        {
          if(initial)  // outside every rectangle: the initial content, byte for byte
          {
            bad += memcmp(g, initial->at(x, y), 4) != 0;
            exactHash = hashBytes(g, 4, exactHash);
          }
          continue;
        }
        nvdx12::Rect2D r = ops[last].rect;
        if(r.width == 0)
          r = {0, 0, dstWidth, dstHeight};
        double ref[4];
        bool   ambiguous = false;
        blitReference(src, ops[last].filter, r, x - r.x, y - r.y, ref, ambiguous);
        for(int c = 0; c < 4; c++)
        {
          const double tol = ops[last].filter == nvdx12::Filter::eNearest ? (ambiguous ? 255.0 : 0.0) : 0.75;
          if(std::abs(double(g[c]) - ref[c]) > tol)
          {
            if(bad < 4)
              printf("  blit %s rect (%u, %u, %u x %u) of %ux%u from %ux%u: texel (%u, %u).%d = %u, expected %.3f\n",
                     ops[last].filter == nvdx12::Filter::eNearest ? "nearest" : "linear", r.x, r.y, r.width, r.height,
                     dstWidth, dstHeight, src.width, src.height, x, y, c, g[c], ref[c]);
            bad++;
          }
          const int64_t q = int64_t(std::floor(ref[c] + 0.5));
          refHash         = hashBytes(&q, sizeof(q), refHash);
        }
      }
    }
    if(bad)
      detail = std::to_string(bad) + " mismatching texels";
    ok = bad == 0;
  }
  env.alloc.destroyImage(srcImage);
  env.alloc.destroyImage(dstImage);
  env.alloc.destroyBuffer(srcUpload);
  env.alloc.destroyBuffer(dstUpload);
  env.alloc.destroyBuffer(readback);
  return ok;
}

Rgba8 randomRgba8(std::mt19937_64& rng, uint32_t width, uint32_t height)
{
  Rgba8 img{width, height, uptest::randomBytes(rng, size_t(width) * height * 4)};
  return img;
}

void testBlits(const TestEnv& env, Fixture& fx)
{
  const auto      check     = env.check;
  std::mt19937_64 rng       = env.rng("builtin_kernels.blits");
  uint64_t        exactHash = 0, refHash = 0;
  std::string     detail;

  const Rgba8 src     = randomRgba8(rng, 16, 16);
  const Rgba8 initial = randomRgba8(rng, 40, 30);
  // runBlits writes `detail` only on a mismatch, so each case starts from an empty one.
  const auto blitCase = [&](uint32_t width, uint32_t height, const Rgba8* initialContent,
                            const std::vector<BlitOp>& ops, const std::string& name) {
    detail.clear();
    const bool ok = runBlits(env, fx, src, width, height, initialContent, ops, exactHash, refHash, detail);
    check(ok, name + (detail.empty() ? "" : " " + detail));
  };
  blitCase(40, 30, &initial, {{nvdx12::Filter::eNearest, {5, 7, 13, 9}}},
           "cmdBlitImage nearest into a sub-rectangle keeps every texel outside it");
  blitCase(40, 30, &initial,
           {{nvdx12::Filter::eNearest, {5, 7, 13, 9}},
            {nvdx12::Filter::eLinear, {11, 3, 27, 21}},
            {nvdx12::Filter::eLinear, {0, 29, 40, 1}}},
           "cmdBlitImage: overlapping linear and nearest sub-rectangles in one list");
  blitCase(24, 20, nullptr, {{nvdx12::Filter::eLinear, {}}}, "cmdBlitImage: whole destination from UNDEFINED (discarded)");
  env.result("builtin_kernels.blit_exact", exactHash);
  env.result("builtin_kernels.blit_reference", refHash);

  if(env.stress)
  {
    const uint32_t count  = 200 * env.iterations;
    uint32_t       passed = 0;
    uint64_t       stressExact = 0, stressRef = 0;
    for(uint32_t i = 0; i < count; i++)
    {
      const Rgba8         s  = randomRgba8(rng, uptest::randRange(rng, 1, 64), uptest::randRange(rng, 1, 64));
      const uint32_t      dw = uptest::randRange(rng, 1, 128), dh = uptest::randRange(rng, 1, 128);
      const Rgba8         d0 = randomRgba8(rng, dw, dh);
      std::vector<BlitOp> ops(uptest::randRange(rng, 1, 4));
      for(BlitOp& op : ops)
      {
        op.filter      = (rng() & 1) ? nvdx12::Filter::eLinear : nvdx12::Filter::eNearest;
        op.rect.x      = uptest::randRange(rng, 0, dw - 1);
        op.rect.y      = uptest::randRange(rng, 0, dh - 1);
        op.rect.width  = uptest::randRange(rng, 1, dw - op.rect.x);
        op.rect.height = uptest::randRange(rng, 1, dh - op.rect.y);
      }
      passed += runBlits(env, fx, s, dw, dh, &d0, ops, stressExact, stressRef, detail) ? 1 : 0;
    }
    check(passed == count, "cmdBlitImage stress: " + std::to_string(passed) + " / " + std::to_string(count)
                               + " random sub-rectangle sequences match the model");
    env.result("builtin_kernels.blit_stress_exact", stressExact);
    env.result("builtin_kernels.blit_stress_reference", stressRef);
  }
}

// A full descriptor heap: the blit takes its slots before recording
// anything, so neither image is transitioned.
void testBlitFullHeap(const TestEnv& env, Fixture& fx)
{
  nvdx12::Image src, dst;
  bool ok = createImage(env, src, D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, 1, D3D12_RESOURCE_FLAG_NONE)
            && createImage(env, dst, D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, 1,
                           D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  const D3D12_BARRIER_LAYOUT srcLayout = src.layout, dstLayout = dst.layout;
  bool                       untouched = false;
  ok                                   = ok && fx.run([&](ID3D12GraphicsCommandList7* cmd) {
    // Every halving of the request fails once when the heap runs out, then the blit's request.
    std::vector<std::pair<uint32_t, uint32_t>> taken;
    for(uint32_t n = 1u << 16; n >= 1; n /= 2)
    {
      env.expectLoggedErrors(1);
      for(uint32_t slot = env.heap.acquireSlots(n); slot != nvdx12::kInvalidSlot; slot = env.heap.acquireSlots(n))
        taken.emplace_back(slot, n);
    }
    env.expectLoggedErrors(1);
    fx.kernels.cmdBlitImage(cmd, src, dst, nvdx12::Filter::eLinear);
    untouched = env.expectLoggedErrors(0) == 0 && src.layout == srcLayout && dst.layout == dstLayout;
    for(auto [first, count] : taken)
      env.heap.releaseSlots(first, count);
  });
  env.check(ok && untouched, "cmdBlitImage: a full descriptor heap records no barrier and leaves both images untouched");
  env.alloc.destroyImage(src);
  env.alloc.destroyImage(dst);
}

// Without a release callback the kernels hold their transient slots until
// the submission of the list they were recorded into completed.
void testDefaultSlotRelease(const TestEnv& env, Fixture& fx)
{
  nvdx12::Image src, dst;
  bool ok = createImage(env, src, D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, 1, D3D12_RESOURCE_FLAG_NONE)
            && createImage(env, dst, D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, 1,
                           D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  fx.kernels.setSlotReleaseCallback({});
  const uint32_t base = env.heap.usedResourceDescriptors();
  const auto     blit = [&](nvdx12::Filter filter, uint32_t& usedAfter) {
    nvdx12::SemaphoreState      state;
    ID3D12GraphicsCommandList7* cmd = fx.direct.begin(state);
    if(!cmd)
      return false;
    env.heap.cmdBind(cmd);
    cmd->SetComputeRootSignature(fx.rootSignature.Get());
    fx.kernels.cmdBlitImage(cmd, src, dst, filter);
    usedAfter = env.heap.usedResourceDescriptors();
    return fx.direct.submit(cmd, state);
  };
  uint32_t usedFirst = 0, usedSecond = 0;
  ok = ok && blit(nvdx12::Filter::eLinear, usedFirst) && blit(nvdx12::Filter::eNearest, usedSecond);
  // The second blit's slots stay with the kernels until deinit (the suite checks every slot came back).
  env.check(ok && usedFirst == base + 2 && usedSecond == base + 2,
            "cmdBlitImage without a release callback: the slots stay taken while the list records and return once its "
            "submission completed");
  fx.collectReleasedSlots();
  env.alloc.destroyImage(src);
  env.alloc.destroyImage(dst);
}

// The kernels include bindless.h through the nvpro_core2 root, then the
// executable folder: an include directory without the header is skipped
// for the next one.
void testIncludeFallback(const TestEnv& env)
{
  nvdx12::ShaderCompiler compiler;  // no search paths
  if(!env.check(SUCCEEDED(compiler.init()), "builtin kernels: include fallback: ShaderCompiler::init"))
    return;
  compiler.setMaxShaderModel(env.ctx.getFeatures().shaderModel);
  compiler.setCacheEnabled(false);
  const std::wstring missing = (std::filesystem::temp_directory_path() / L"nvdx12_conformance_no_such_dir").wstring();
  const std::wstring args[]  = {L"-I", missing, L"-I", std::filesystem::path(DXFOREST_NVPRO_CORE2_DIR).wstring()};
  const nvdx12::ShaderBlob blob = compiler.compileSource("#include <nvdx12/shaders/bindless.h>\n[numthreads(1, 1, 1)] void main() {}\n",
                                                         "conformance_include_fallback.hlsl", "cs_6_6", "main", {}, args);
  env.check(blob.valid(), "builtin kernels: an include directory without the header is skipped for the next one");
  compiler.deinit();
}

}  // namespace

void runBuiltinKernelsSuite(const TestEnv& env)
{
  nvdx12::ShaderCompiler compiler;
  if(!env.check(SUCCEEDED(compiler.init()), "builtin kernels: ShaderCompiler::init"))
    return;
  compiler.addSearchPath(DXFOREST_NVPRO_CORE2_DIR);
  compiler.setMaxShaderModel(env.ctx.getFeatures().shaderModel);
  compiler.setCacheEnabled(false);

  Fixture fx(env);
  if(env.check(fx.init(compiler), "builtin kernels: BuiltinKernels::init (fill, blit, mipmap 2D / 1D)"))
  {
    testShortFormScopes(env, fx);
    testStageOrdering(env, fx, compiler);
    testMipmaps(env, fx);
    testBlits(env, fx);
    testBlitFullHeap(env, fx);
    testDefaultSlotRelease(env, fx);
  }
  fx.deinit();
  compiler.deinit();
  testIncludeFallback(env);
}
