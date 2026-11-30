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

// Backend smoke test: device bring-up with the debug layer, descriptor
// heap and sampler pool, buffers (fill / inline update / copy / readback),
// staged buffer and image uploads (block-compressed
// included), mip generation, blits, a GPU timer section, runtime-compiled
// compute shaders writing through shader addresses and root constants,
// graphics PSO creation, a descriptor-heap access micro-benchmark, a
// cluster build when the device supports it, a BLAS / TLAS / DispatchRays
// round trip, and the nvdx12 acceleration-structure builder, allocators and
// uploaders (dx12_backend_test_*.cpp). Prints PASS/FAIL (or SKIP) per check
// and returns the number of failures.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <nvutils/file_operations.hpp>
#include <nvutils/logger.hpp>
#include <nvutils/profiler.hpp>

#include <nvdx12/frame_uploader.hpp>
#include <nvdx12/graphics_pipeline.hpp>

#include "dx12/dx12_accel.hpp"
#include "dx12/dx12_commands.hpp"
#include "dx12/dx12_context.hpp"
#include "dx12/dx12_descriptor_heap.hpp"
#include "dx12/dx12_rtas.hpp"
#include "dx12/dx12_pipelines.hpp"
#include "dx12/dx12_profiler.hpp"
#include "dx12/dx12_resources.hpp"
#include "dx12/dx12_shaders.hpp"
#include "dx12_backend_test_ports.hpp"

// Byte sizes of the structs shared with the shaders, the same numbers
// tests/shaders/headers_shared.comp.hlsl asserts on the HLSL side (and the
// Vulkan sample pins); keep all of them equal.
#include "nvpro/dh_scn_desc.h"
#include "nvpro/dh_sky.h"
#include "renderer/froxel_shaderio.h"
#include "renderer/render_shaderio.h"
#include "renderer/sky_env_map.h"
#include "scene/light_shaderio.h"
#include "scene/player_wake_shaderio.h"
#include "scene/scene_shaderio.h"

static_assert(sizeof(render_shaderio::FrameInfo) == 496, "FrameInfo");
static_assert(sizeof(render_shaderio::RtBindings) == 152, "RtBindings");
static_assert(sizeof(render_shaderio::BindlessTextureSlot) == 8, "BindlessTextureSlot");
static_assert(sizeof(render_shaderio::PushConstant) == 232, "PushConstant");
static_assert(sizeof(render_shaderio::TerrainShaderOutput) == 10152, "TerrainShaderOutput");
static_assert(sizeof(render_shaderio::CompositingShaderIO) == 120, "CompositingShaderIO");
static_assert(sizeof(render_shaderio::FogComputePushConstant) == 120, "FogComputePushConstant");
static_assert(sizeof(render_shaderio::FroxelComputePushConstant) == 48, "FroxelComputePushConstant");
static_assert(sizeof(render_shaderio::PlayerProbeShaderIO) == 40, "PlayerProbeShaderIO");
static_assert(sizeof(render_shaderio::AircraftProbeShaderIO) == 40, "AircraftProbeShaderIO");
static_assert(sizeof(render_shaderio::P010EncodeShaderIO) == 32, "P010EncodeShaderIO");
static_assert(sizeof(render_shaderio::DlssGuideCleanupShaderIO) == 64, "DlssGuideCleanupShaderIO");
static_assert(sizeof(scene_shaderio::Scene) == 176, "Scene");
static_assert(sizeof(scene_shaderio::Geometry) == 48, "Geometry");
static_assert(sizeof(scene_shaderio::PerInstanceIndexMetadata) == 64, "PerInstanceIndexMetadata");
static_assert(sizeof(scene_shaderio::ZonePartitionInfo) == 8, "ZonePartitionInfo");
static_assert(sizeof(nvpro_shaders::GltfShadeMaterial) == 124, "GltfShadeMaterial");
static_assert(sizeof(nvpro_shaders::PhysicalSkyParameters) == 88, "PhysicalSkyParameters");
static_assert(sizeof(light_shaderio::LightRenderData) == 32, "LightRenderData");
static_assert(sizeof(light_shaderio::LightMetadata) == 32, "LightMetadata");
static_assert(sizeof(light_shaderio::LightGridRenderData) == 64, "LightGridRenderData");
static_assert(sizeof(light_shaderio::LightsShaderIO) == 128, "LightsShaderIO");
static_assert(sizeof(light_shaderio::LightGridPush) == 32, "LightGridPush");
static_assert(sizeof(light_shaderio::LightsPush) == 16, "LightsPush");
static_assert(sizeof(froxel_shaderio::FroxelConfig) == 328, "FroxelConfig");
static_assert(sizeof(player_wake_shaderio::PlayerWakePoint) == 40, "PlayerWakePoint");
static_assert(sizeof(player_wake_shaderio::PlayerWake) == 1012, "PlayerWake");
static_assert(sizeof(shaderio::SkyEnvMapPush) == 32, "SkyEnvMapPush");

// Agility SDK selection: D3D12Core.dll is copied to <exe>/D3D12 by the build.
extern "C" {
__declspec(dllexport) extern const UINT  D3D12SDKVersion = DXFOREST_D3D12_SDK_VERSION;
__declspec(dllexport) extern const char* D3D12SDKPath    = ".\\D3D12\\";
}

namespace {

int              g_failures = 0;
std::atomic<int> g_loggedErrors{0};

void check(bool ok, const char* name)
{
  printf("%s: %s\n", ok ? "PASS" : "FAIL", name);
  if(!ok)
  {
    g_failures++;
  }
}

std::filesystem::path exeDirectory()
{
  return nvutils::getExecutablePath().parent_path();
}

// Reads one RGBA8 texel out of a readback buffer laid out by `footprint`.
void readTexel(const uint8_t* mapping, const dx12::SubresourceFootprint& footprint, uint32_t x, uint32_t y, uint8_t out[4])
{
  const uint8_t* row = mapping + footprint.footprint.Offset + uint64_t(y) * footprint.footprint.Footprint.RowPitch;
  memcpy(out, row + x * 4, 4);
}

bool texelNear(const uint8_t texel[4], int r, int g, int b, int a, int tolerance)
{
  return std::abs(int(texel[0]) - r) <= tolerance && std::abs(int(texel[1]) - g) <= tolerance
         && std::abs(int(texel[2]) - b) <= tolerance && std::abs(int(texel[3]) - a) <= tolerance;
}

struct TestShaderArgs
{
  uint64_t outAddress;
  uint32_t count;
  uint32_t pad;
};

struct PushConstantsArgs
{
  uint64_t outAddress;
  uint32_t count;
  uint32_t factor;
};

const char* kTestShader = R"hlsl(
#include <nvdx12/shaders/bindless.h>
struct TestShaderArgs
{
  uint64_t outAddress;
  uint     count;
  uint     pad;
};
PUSH_DATA(TestShaderArgs, args);
[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  if(dtid.x < args.count)
  {
    addrStore<uint>(args.outAddress, dtid.x, dtid.x * 3u + 1u);
  }
}
)hlsl";


const char* kPushConstantsShader = R"hlsl(
#include <nvdx12/shaders/bindless.h>
struct PushConstantsArgs
{
  uint64_t outAddress;
  uint     count;
  uint     factor;
};
PUSH_CONSTANTS(PushConstantsArgs, pc);
[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  if(dtid.x < pc.count)
  {
    addrStore<uint>(pc.outAddress, dtid.x, dtid.x * pc.factor + 7u);
  }
}
)hlsl";

const char* kRasterShader = R"hlsl(
struct VsOut
{
  float4 position : SV_Position;
};
VsOut vsMain(uint id : SV_VertexID)
{
  VsOut o;
  o.position = float4(id == 1 ? 3.0 : -1.0, id == 2 ? 3.0 : -1.0, 0.5, 1.0);
  return o;
}
float4 psMain(VsOut i) : SV_Target0
{
  return float4(1.0, 0.0, 0.0, 1.0);
}
)hlsl";

const char* kBenchShader = R"hlsl(
#include <nvdx12/shaders/bindless.h>
struct BenchArgs
{
  uint texSlot;
  uint samSlot;
  uint outSlot;
  uint taps;
  uint64_t bufAddress;
};
PUSH_DATA(BenchArgs, a);
#ifdef NONUNIFORM
#define IDX(x) NonUniformResourceIndex(x)
#else
#define IDX(x) (x)
#endif
[numthreads(16, 16, 1)] void main(uint3 id : SV_DispatchThreadID)
{
  float2 uv  = (float2(id.xy) + 0.5) / float2(1920.0, 1080.0);
  float4 acc = float4(0, 0, 0, 0);
#ifdef BUFFER_LOADS
  RWByteAddressBuffer b = ResourceDescriptorHeap[IDX(uint(a.bufAddress >> 32))];
  for(uint i = 0; i < a.taps; i++)
    acc += asfloat(b.Load4(((id.y * 1920u + id.x + i * 4096u) * 16u) & 0xFFFF0u));
#elif defined(ATOMIC32)
  RWByteAddressBuffer b = ResourceDescriptorHeap[IDX(uint(a.bufAddress >> 32))];
  uint prev;
  b.InterlockedAdd(((id.y * 1920u + id.x) * 4u) & 0xFFFFCu, 1u, prev);
  acc.x = float(prev);
#elif defined(ATOMIC64_CAS)
  RWByteAddressBuffer b = ResourceDescriptorHeap[IDX(uint(a.bufAddress >> 32))];
  uint64_t prev;
  b.InterlockedCompareExchange64(((id.y * 1920u + id.x) * 8u) & 0xFFFF8u, 0ull, uint64_t(id.x + 1u), prev);
  acc.x = float(uint(prev));
#else
  Texture2D<float4> t = ResourceDescriptorHeap[IDX(a.texSlot)];
  SamplerState      sm = SamplerDescriptorHeap[IDX(a.samSlot)];
  for(uint i = 0; i < a.taps; i++)
    acc += t.SampleLevel(sm, uv + float2(i, i) * 0.001, 0);
#endif
  RWTexture2D<float4> o = ResourceDescriptorHeap[IDX(a.outSlot)];
  o[id.xy] = acc;
}
)hlsl";

}  // namespace

int main()
{
  nvutils::Logger::getInstance().breakOnError(false);
  nvutils::Logger::getInstance().setLogCallback([](nvutils::Logger::LogLevel level, const std::string&) {
    if(level == nvutils::Logger::LogLevel::eERROR)
    {
      g_loggedErrors++;
    }
  });

  // ---- Context -------------------------------------------------------------
  dx12::Context         ctx;
  dx12::ContextInitInfo info{};
  info.enableDebugLayer = true;
  info.breakOnError     = false;
  if(!ctx.init(info))
  {
    check(false, "Context::init");
    return 1;
  }
  check(true, "Context::init");
  {
    // The exports above must have redirected the runtime to <exe>/D3D12.
    wchar_t corePath[MAX_PATH]{};
    HMODULE core = GetModuleHandleW(L"D3D12Core.dll");
    if(core)
    {
      GetModuleFileNameW(core, corePath, MAX_PATH);
    }
    const std::filesystem::path loaded   = corePath;
    const std::filesystem::path expected = exeDirectory() / "D3D12" / "D3D12Core.dll";
    printf("  D3D12Core.dll: %ls\n", corePath);
    std::error_code ec;
    check(core && std::filesystem::equivalent(loaded, expected, ec), "Agility SDK D3D12Core.dll loaded from the exe folder");
  }
  check(ctx.features().enhancedBarriers, "enhanced barriers supported");
  check(ctx.features().shaderModel >= D3D_SHADER_MODEL_6_6, "shader model >= 6.6");
  check(ctx.features().timestampFrequency > 0, "timestamp frequency");
  check(ctx.builtinKernels().fillBufferPipeline() && ctx.builtinKernels().blitImagePipeline() && ctx.builtinKernels().mipmapPipeline(),
        "built-in kernels compiled");

  dx12::DescriptorHeapManager heap;
  check(SUCCEEDED(heap.init(ctx.device(), 4096, 64)), "DescriptorHeapManager::init");
  heap.setRootSignature(ctx.globalRootSignature());
  ctx.setDescriptorHeap(&heap);

  dx12::ResourceAllocator alloc;
  check(alloc.init(&ctx, &heap), "ResourceAllocator::init");
  // The uploads are recorded into the smoke command list below.
  nvdx12::FrameUploader uploader;
  check(SUCCEEDED(uploader.init({.allocator = &alloc, .debugName = "backend test uploads"})), "FrameUploader::init");

  dx12::SamplerPool samplers;
  samplers.init(&heap);
  uint32_t samplerA = 0, samplerB = 0, samplerC = 0;
  samplers.acquireSampler(samplerA);
  samplers.acquireSampler(samplerB);
  samplers.acquireSampler(samplerC, dx12::makeSamplerDesc(D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_TEXTURE_ADDRESS_MODE_CLAMP));
  check(samplerA == samplerB && samplerA != samplerC, "sampler deduplication");

  nvutils::ProfilerManager              profilerManager;
  nvutils::ProfilerTimeline::CreateInfo timelineInfo{};
  timelineInfo.name                   = "test";
  nvutils::ProfilerTimeline* timeline = profilerManager.createTimeline(timelineInfo);
  dx12::ProfilerGpuTimer     gpuTimer;
  gpuTimer.init(timeline, ctx.device(), ctx.queue(), true);

  const uint32_t baselineDescriptors = heap.usedResourceDescriptors();

  // ---- Resources -----------------------------------------------------------
  constexpr uint64_t kBufferBytes = 1u << 20;
  dx12::Buffer       deviceBuffer, readbackBuffer, stagedBuffer, stagedReadback, shaderOut, shaderReadback;
  check(SUCCEEDED(alloc.createBuffer(deviceBuffer, kBufferBytes)), "createBuffer device");
  dx12::setDebugName(deviceBuffer.buffer.Get(), "device buffer");
  check(deviceBuffer.uavSlot != dx12::kInvalidSlot && deviceBuffer.address == (uint64_t(deviceBuffer.uavSlot) << 32),
        "buffer shader address");
  {
    constexpr D3D12_RESOURCE_FLAGS kNoUav    = D3D12_RESOURCE_FLAG_NONE;
    constexpr dx12::MemoryUsage    kReadback = dx12::MemoryUsage::eHostReadback;
    check(SUCCEEDED(alloc.createBuffer(readbackBuffer, kBufferBytes, kNoUav, kReadback)) && readbackBuffer.mapping != nullptr,
          "createBuffer readback (mapped)");
    dx12::setDebugName(readbackBuffer.buffer.Get(), "readback");
    check(SUCCEEDED(alloc.createBuffer(stagedReadback, 4096, kNoUav, kReadback)), "createBuffer staged readback");
    dx12::setDebugName(stagedReadback.buffer.Get(), "staged readback");
    check(SUCCEEDED(alloc.createBuffer(shaderReadback, 4096, kNoUav, kReadback)), "createBuffer shader readback");
    dx12::setDebugName(shaderReadback.buffer.Get(), "shader readback");
  }
  check(SUCCEEDED(alloc.createBuffer(stagedBuffer, 4096)), "createBuffer staged");
  dx12::setDebugName(stagedBuffer.buffer.Get(), "staged buffer");
  check(SUCCEEDED(alloc.createBuffer(shaderOut, 4096)), "createBuffer shader out");
  dx12::setDebugName(shaderOut.buffer.Get(), "shader out");
  dx12::Buffer pcOut, pcReadback;
  check(SUCCEEDED(alloc.createBuffer(pcOut, 4096)), "createBuffer push constants out");
  dx12::setDebugName(pcOut.buffer.Get(), "push constants out");
  check(SUCCEEDED(alloc.createBuffer(pcReadback, 4096, D3D12_RESOURCE_FLAG_NONE, dx12::MemoryUsage::eHostReadback)),
        "createBuffer push constants readback");
  dx12::setDebugName(pcReadback.buffer.Get(), "push constants readback");

  dx12::Buffer uploadBuffer;
  check(SUCCEEDED(alloc.createBuffer(uploadBuffer, 4096, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, dx12::MemoryUsage::eHostUpload))
            && uploadBuffer.mapping,
        "createBuffer upload (mapped)");
  dx12::setDebugName(uploadBuffer.buffer.Get(), "upload buffer");

  std::vector<uint32_t> stagedData(1024);
  for(uint32_t i = 0; i < 1024; i++)
  {
    stagedData[i] = 0x1000 + i;
  }
  check(SUCCEEDED(uploader.appendBuffer(stagedBuffer, 0, std::span<const uint32_t>(stagedData))), "FrameUploader::appendBuffer");

  constexpr uint32_t kSrcSize = 256, kDstSize = 128;
  dx12::Image        srcImage, dstImage;
  {
    D3D12_RESOURCE_DESC1 desc = DEFAULT_D3D12_RESOURCE_DESC1;
    desc.Width                = kSrcSize;
    desc.Height               = kSrcSize;
    desc.MipLevels            = UINT16(dx12::mipLevels(kSrcSize, kSrcSize));
    desc.Format               = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Flags                = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    check(SUCCEEDED(alloc.createImage(srcImage, desc)) && srcImage.mipLevels == 9, "createImage 256x256 with mips");
    dx12::setDebugName(srcImage.image.Get(), "source image");
    desc.Width     = kDstSize;
    desc.Height    = kDstSize;
    desc.MipLevels = 1;
    check(SUCCEEDED(alloc.createImage(dstImage, desc)), "createImage 128x128");
    dx12::setDebugName(dstImage.image.Get(), "blit target");
  }
  // A block-compressed image: 8x8 BC1 is two rows of two 8-byte blocks.
  dx12::Image          bcImage;
  std::vector<uint8_t> bcBlocks(4 * 8);
  for(uint32_t i = 0; i < bcBlocks.size(); i++)
  {
    bcBlocks[i] = uint8_t(0xA0 + i);
  }
  {
    D3D12_RESOURCE_DESC1 desc = DEFAULT_D3D12_RESOURCE_DESC1;
    desc.Width                = 8;
    desc.Height               = 8;
    desc.Format               = DXGI_FORMAT_BC1_UNORM;
    desc.Flags                = D3D12_RESOURCE_FLAG_NONE;  // compressed formats take no UAV
    check(SUCCEEDED(alloc.createImage(bcImage, desc)), "createImage 8x8 BC1");
    dx12::setDebugName(bcImage.image.Get(), "BC1 image");
    check(SUCCEEDED(uploader.appendImage(bcImage, bcBlocks.size(), bcBlocks.data(), D3D12_BARRIER_LAYOUT_SHADER_RESOURCE)),
          "FrameUploader::appendImage block-compressed");
  }
  const dx12::SubresourceFootprint bcFootprint = dx12::imageSubresourceFootprint(bcImage, 0, 0, 960 * 1024);
  check(bcFootprint.footprint.Footprint.RowPitch == 256 && bcFootprint.rowCount == 2, "BC1 footprint: two block rows");
  std::vector<uint8_t> pixels(kSrcSize * kSrcSize * 4);
  for(uint32_t y = 0; y < kSrcSize; y++)
  {
    for(uint32_t x = 0; x < kSrcSize; x++)
    {
      uint8_t* p = &pixels[(y * kSrcSize + x) * 4];
      p[0]       = uint8_t(x);
      p[1]       = uint8_t(y);
      p[2]       = 128;
      p[3]       = 255;
    }
  }
  check(SUCCEEDED(uploader.appendImage(srcImage, pixels.size(), pixels.data(), D3D12_BARRIER_LAYOUT_SHADER_RESOURCE)),
        "FrameUploader::appendImage");

  const dx12::SubresourceFootprint mip0Footprint = dx12::imageSubresourceFootprint(srcImage, 0, 0, 0);
  const dx12::SubresourceFootprint mip1Footprint = dx12::imageSubresourceFootprint(srcImage, 1, 0, 512 * 1024);
  const dx12::SubresourceFootprint dstFootprint  = dx12::imageSubresourceFootprint(dstImage, 0, 0, 768 * 1024);
  check(mip0Footprint.footprint.Footprint.RowPitch == kSrcSize * 4 && mip0Footprint.totalBytes == kSrcSize * kSrcSize * 4,
        "imageSubresourceFootprint mip 0");
  dx12::Buffer imageReadback;
  check(SUCCEEDED(alloc.createBuffer(imageReadback, 1u << 20, D3D12_RESOURCE_FLAG_NONE, dx12::MemoryUsage::eHostReadback)),
        "createBuffer image readback");
  dx12::setDebugName(imageReadback.buffer.Get(), "image readback");

  // ---- Runtime-compiled compute shader ---------------------------------------------
  dx12::ShaderCompiler              compiler;
  dx12::ComPtr<ID3D12PipelineState> testPso, pcPso;
  const bool                        compilerReady = SUCCEEDED(compiler.init());
  check(compilerReady, "ShaderCompiler::init");
  if(compilerReady)
  {
    compiler.addSearchPath(DXFOREST_SHADER_DIR);
    compiler.addSearchPath(DXFOREST_NVPRO_CORE2_DIR);  // <nvdx12/shaders/bindless.h>
    dx12::ShaderBlob blob = compiler.compileSource(kTestShader, "dx12_backend_test.hlsl", "cs_6_6", "main");
    if(!blob.valid())
    {
      printf("%s\n", blob.errors.c_str());
    }
    check(blob.valid(), "compileSource test shader");
    if(blob.valid())
    {
      testPso = dx12::createComputePipeline(ctx, blob, "test shader");
      check(testPso != nullptr, "createComputePipeline test shader");
    }
    // Graphics PSOs from the default state and from an edited one; an invalid
    // blob fails the creation.
    {
      dx12::ShaderBlob vs = compiler.compileSource(kRasterShader, "raster.hlsl", "vs_6_6", "vsMain");
      dx12::ShaderBlob ps = compiler.compileSource(kRasterShader, "raster.hlsl", "ps_6_6", "psMain");
      if(!vs.valid() || !ps.valid())
      {
        printf("%s\n%s\n", vs.errors.c_str(), ps.errors.c_str());
      }
      check(vs.valid() && ps.valid(), "compileSource raster shaders");
      nvdx12::GraphicsPipelineState   state;    // depth on, back-face culling
      nvdx12::GraphicsPipelineCreator creator;  // R8G8B8A8 + D32_FLOAT
      creator.pipelineInfo.pRootSignature = ctx.globalRootSignature();
      creator.addShader(nvdx12::GraphicsShaderStage::eVertex, vs);
      creator.addShader(nvdx12::GraphicsShaderStage::ePixel, ps);
      nvdx12::ComPtr<ID3D12PipelineState> pso;
      check(SUCCEEDED(creator.createGraphicsPipeline(ctx.device(), state, pso)), "createGraphicsPipeline: default state");
      // Two targets, no depth.
      creator.colorFormats                         = {DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM};
      creator.renderingState.depthAttachmentFormat = DXGI_FORMAT_UNKNOWN;
      state.depthStencilState.DepthEnable          = FALSE;
      state.inputAssemblyState.topology            = D3D_PRIMITIVE_TOPOLOGY_LINELIST;
      state.colorBlendEnables                      = {FALSE, TRUE};
      state.colorWriteMasks                        = {D3D12_COLOR_WRITE_ENABLE_ALL, D3D12_COLOR_WRITE_ENABLE_ALL};
      state.colorBlendEquations                    = {{},
                                                      {.srcColorBlendFactor = D3D12_BLEND_SRC_ALPHA,
                                                       .dstColorBlendFactor = D3D12_BLEND_INV_SRC_ALPHA,
                                                       .colorBlendOp        = D3D12_BLEND_OP_ADD,
                                                       .srcAlphaBlendFactor = D3D12_BLEND_ONE,
                                                       .dstAlphaBlendFactor = D3D12_BLEND_ZERO,
                                                       .alphaBlendOp        = D3D12_BLEND_OP_ADD}};
      check(SUCCEEDED(creator.createGraphicsPipeline(ctx.device(), state, pso)),
            "createGraphicsPipeline: lines, two targets with their own blending, no depth");
      // The rejection logs two errors on purpose; they do not count against the run.
      const int errorsBefore = g_loggedErrors.load();
      creator.addShader(nvdx12::GraphicsShaderStage::ePixel, dx12::ShaderBlob{});
      check(FAILED(creator.createGraphicsPipeline(ctx.device(), state, pso)), "createGraphicsPipeline rejects an invalid shader blob");
      g_loggedErrors = errorsBefore;
    }
    // The same store driven by root constants (PUSH_CONSTANTS / cmdPushConstants).
    dx12::ShaderBlob pcBlob = compiler.compileSource(kPushConstantsShader, "dx12_backend_test_pc.hlsl", "cs_6_6", "main");
    if(!pcBlob.valid())
    {
      printf("%s\n", pcBlob.errors.c_str());
    }
    check(pcBlob.valid(), "compileSource push constants shader");
    if(pcBlob.valid())
    {
      pcPso = dx12::createComputePipeline(ctx, pcBlob, "push constants shader");
      check(pcPso != nullptr, "createComputePipeline push constants shader");
    }
  }

  // ---- Recording -----------------------------------------------------------------
  const uint32_t header[4] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
  {
    dx12::ScopeCommandList cmd(ctx);
    auto                   section = gpuTimer.cmdAsyncSection(cmd, "smoke");

    uploader.cmdUploadAppended(cmd);
    dx12::cmdMemoryBarrier(cmd);

    dx12::cmdFillBuffer(cmd, ctx, deviceBuffer, 0, ~0ull, 0xDEADBEEFu);
    dx12::cmdMemoryBarrier(cmd);
    dx12::cmdUpdateBuffer(cmd, ctx, deviceBuffer, 0, sizeof(header), header);
    dx12::cmdMemoryBarrier(cmd);
    dx12::cmdCopyBuffer(cmd, deviceBuffer, 0, readbackBuffer, 0, kBufferBytes);
    dx12::cmdCopyBuffer(cmd, stagedBuffer, 0, stagedReadback, 0, 4096);

    dx12::cmdGenerateMipmaps(cmd, ctx, srcImage);
    dx12::cmdBlitImage(cmd, ctx, srcImage, dstImage, dx12::Filter::eLinear);
    // Two blits into overlapping rectangles of one destination need a barrier
    // in between (builtin_kernels.hpp).
    dx12::cmdMemoryBarrier(cmd);
    // The whole source scaled into a 32x32 window of the destination.
    dx12::cmdBlitImage(cmd, ctx, srcImage, dstImage, dx12::Filter::eNearest, dx12::Rect2D{64, 64, 32, 32});
    dx12::cmdCopyImageToBuffer(cmd, srcImage, imageReadback, 0, 0);
    dx12::cmdCopyImageToBuffer(cmd, srcImage, imageReadback, 512 * 1024, 1);
    dx12::cmdCopyImageToBuffer(cmd, dstImage, imageReadback, 768 * 1024, 0);
    dx12::cmdCopyImageToBuffer(cmd, bcImage, imageReadback, 960 * 1024, 0);

    if(testPso)
    {
      heap.cmdBind(cmd);  // the blit left its own PSO bound; the heaps stay
      cmd.get()->SetPipelineState(testPso.Get());
      TestShaderArgs args{shaderOut.address, 1024, 0};
      ctx.cmdPushData(cmd, &args, sizeof(args));
      cmd.get()->Dispatch(1024 / 64, 1, 1);
      if(pcPso)
      {
        cmd.get()->SetPipelineState(pcPso.Get());
        const PushConstantsArgs pcArgs{pcOut.address, 1024, 5};
        nvdx12::cmdPushConstants(cmd.get(), pcArgs, nvdx12::BindPoint::eCompute);
        cmd.get()->Dispatch(1024 / 64, 1, 1);
      }
      dx12::cmdMemoryBarrier(cmd);
      dx12::cmdCopyBuffer(cmd, shaderOut, 0, shaderReadback, 0, 4096);
      dx12::cmdCopyBuffer(cmd, pcOut, 0, pcReadback, 0, 4096);
    }
  }
  // The scope waited for its list; allocations without a frame state go at once.
  uploader.releaseCompletedAllocations();

  // ---- Verification --------------------------------------------------------------
  {
    const uint32_t* words    = reinterpret_cast<const uint32_t*>(readbackBuffer.mapping);
    bool            headerOk = memcmp(words, header, sizeof(header)) == 0;
    bool            fillOk   = true;
    for(uint64_t i = 4; i < kBufferBytes / 4 && fillOk; i++)
    {
      fillOk = words[i] == 0xDEADBEEFu;
    }
    check(headerOk, "cmdUpdateBuffer header");
    check(fillOk, "cmdFillBuffer 0xDEADBEEF");
    check(memcmp(stagedReadback.mapping, stagedData.data(), 4096) == 0, "staged buffer upload");
  }
  {
    uint8_t texel[4];
    readTexel(imageReadback.mapping, mip0Footprint, 37, 201, texel);
    check(texelNear(texel, 37, 201, 128, 255, 0), "image upload mip 0 texel");
    readTexel(imageReadback.mapping, mip1Footprint, 10, 20, texel);
    check(texelNear(texel, 21, 41, 128, 255, 1), "cmdGenerateMipmaps mip 1 texel (2x2 box)");
    readTexel(imageReadback.mapping, mip1Footprint, 127, 0, texel);
    check(texelNear(texel, 254, 1, 128, 255, 1), "cmdGenerateMipmaps mip 1 corner texel");
    readTexel(imageReadback.mapping, dstFootprint, 10, 20, texel);
    check(texelNear(texel, 21, 41, 128, 255, 1), "cmdBlitImage linear texel");
    readTexel(imageReadback.mapping, dstFootprint, 72, 72, texel);
    check(texelNear(texel, 68, 68, 128, 255, 2), "cmdBlitImage sub-rectangle texel");
    {
      const uint8_t* rows = imageReadback.mapping + 960 * 1024;
      const bool     bcOk = memcmp(rows, bcBlocks.data(), 16) == 0
                        && memcmp(rows + bcFootprint.footprint.Footprint.RowPitch, bcBlocks.data() + 16, 16) == 0;
      check(bcOk, "block-compressed upload round trip");
    }
    check(srcImage.layout == D3D12_BARRIER_LAYOUT_COPY_SOURCE && dstImage.layout == D3D12_BARRIER_LAYOUT_COPY_SOURCE,
          "image layout tracking");
  }
  if(testPso)
  {
    const uint32_t* words = reinterpret_cast<const uint32_t*>(shaderReadback.mapping);
    bool            ok    = true;
    for(uint32_t i = 0; i < 1024 && ok; i++)
    {
      ok = words[i] == i * 3u + 1u;
    }
    check(ok, "compute shader addrStore through shader address");
  }
  if(pcPso)
  {
    const uint32_t* words = reinterpret_cast<const uint32_t*>(pcReadback.mapping);
    bool            ok    = true;
    for(uint32_t i = 0; i < 1024 && ok; i++)
    {
      ok = words[i] == i * 5u + 7u;
    }
    check(ok, "compute shader root constants (cmdPushConstants)");
  }
  {
    nvutils::ProfilerTimeline::TimerInfo timerInfo;
    std::string                          apiName;
    bool                                 found = timeline->getAsyncTimerInfo("smoke", timerInfo, apiName);
    printf("  GPU section 'smoke': %.1f us (%s)\n", found ? timerInfo.gpu.last : 0.0, apiName.c_str());
    check(found && timerInfo.numAveraged > 0 && timerInfo.gpu.last > 0.0 && apiName == "DX12", "ProfilerGpuTimer async section");
  }

  // ---- Micro-benchmark: heap access patterns ------------------------------------
  // 1920x1080 threads, 8 taps each; prints GPU time per dispatch for
  // non-uniform vs uniform descriptor indexing, sampled vs raw-buffer reads,
  // and the cost of re-binding the heaps between dispatches.
  if(compilerReady)
  {
    struct Variant
    {
      const char*                     name;
      std::vector<dx12::ShaderDefine> defines;
      bool                            rebind;
    };
    const Variant variants[] = {
        {"sample, NonUniformResourceIndex", {{"NONUNIFORM", ""}}, false},
        {"sample, uniform index", {}, false},
        {"sample, uniform, rebind heaps", {}, true},
        {"raw buffer loads, NonUniformResourceIndex", {{"NONUNIFORM", ""}, {"BUFFER_LOADS", ""}}, false},
        {"raw buffer loads, uniform index", {{"BUFFER_LOADS", ""}}, false},
        {"32-bit InterlockedAdd, distinct addresses", {{"ATOMIC32", ""}}, false},
        {"64-bit CompareExchange, distinct addresses", {{"ATOMIC64_CAS", ""}}, false},
    };

    dx12::Image          benchOut;
    D3D12_RESOURCE_DESC1 oi = DEFAULT_D3D12_RESOURCE_DESC1;
    oi.Width                = 1920;
    oi.Height               = 1080;
    oi.Format               = DXGI_FORMAT_R16G16B16A16_FLOAT;
    oi.Flags                = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    check(SUCCEEDED(alloc.createImage(benchOut, oi)), "createImage bench output");
    dx12::setDebugName(benchOut.image.Get(), "bench output");
    const dx12::ImageSlot benchOutSlot = heap.acquireImageSlot();
    heap.writeImageSlot(benchOutSlot, benchOut);
    const uint32_t benchTexSlot = heap.acquireSlots();
    heap.writeSampledImageDescriptor(benchTexSlot, srcImage);
    dx12::Buffer benchBuf;
    check(SUCCEEDED(alloc.createBuffer(benchBuf, 1u << 20)), "createBuffer bench");
    dx12::setDebugName(benchBuf.buffer.Get(), "bench buffer");

    struct BenchArgs
    {
      uint32_t texSlot, samSlot, outSlot, taps;
      uint64_t bufAddress;
    };
    constexpr uint32_t kDispatches = 20;
    for(const Variant& v : variants)
    {
      dx12::ShaderBlob blob = compiler.compileSource(kBenchShader, "bench.hlsl", "cs_6_6", "main", v.defines);
      if(!blob.valid())
      {
        printf("%s\n", blob.errors.c_str());
        check(false, "compile bench shader");
        continue;
      }
      dx12::ComPtr<ID3D12PipelineState> pso = dx12::createComputePipeline(ctx, blob, "bench");
      if(pso == nullptr)
      {
        check(false, "create bench pipeline");
        continue;
      }
      {
        dx12::ScopeCommandList cmd(ctx);
        dx12::cmdImageBarrier(cmd, benchOut, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
        dx12::cmdImageBarrier(cmd, srcImage, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
        heap.cmdBind(cmd);
        cmd.get()->SetPipelineState(pso.Get());
        BenchArgs args{benchTexSlot, samplerA, benchOutSlot.uav(), 8, benchBuf.address};
        ctx.cmdPushData(cmd, &args, sizeof(args));
        auto section = gpuTimer.cmdAsyncSection(cmd, v.name);
        for(uint32_t i = 0; i < kDispatches; i++)
        {
          if(v.rebind)
          {
            heap.cmdBind(cmd);
            cmd.get()->SetPipelineState(pso.Get());
            ctx.cmdPushData(cmd, &args, sizeof(args));
          }
          cmd.get()->Dispatch(1920 / 16, (1080 + 15) / 16, 1);
          dx12::cmdMemoryBarrier(cmd);
        }
      }
      timeline->frameAdvance();
      nvutils::ProfilerTimeline::TimerInfo info{};
      std::string                          api;
      if(timeline->getAsyncTimerInfo(v.name, info, api))
        printf("  bench %-44s %8.1f us / dispatch\n", v.name, info.gpu.last / double(kDispatches));
      else
        printf("  bench %-44s (no timer)\n", v.name);
    }
    heap.releaseImageSlot(benchOutSlot);
    heap.releaseSlots(benchTexSlot);
    alloc.destroyImage(benchOut);
    alloc.destroyBuffer(benchBuf);
  }
  // The bench samples through samplerA.
  samplers.releaseSampler(samplerA);
  samplers.releaseSampler(samplerB);
  samplers.releaseSampler(samplerC);
  samplers.deinit();

  // ---- Cluster acceleration structures from triangles ---------------------------
  // Four two-triangle clusters: GET_SIZES must return a size for every record
  // and the explicit-destination build must complete without a device loss.
  if(ctx.hasClustersAndPtlas())
  {
    constexpr uint32_t kClusters = 4;
    dx12::Buffer clasVertices, clasIndices, clasArgs, clasSizes, clasSizesReadback, clasAddresses, clasScratch, clasStorage;
    constexpr D3D12_RESOURCE_FLAGS kNoUav = D3D12_RESOURCE_FLAG_NONE;
    constexpr dx12::MemoryUsage    kHost  = dx12::MemoryUsage::eHostUpload;
    check(SUCCEEDED(alloc.createBuffer(clasVertices, kClusters * 4 * 3 * sizeof(float), kNoUav, kHost)), "createBuffer clas vertices");
    dx12::setDebugName(clasVertices.buffer.Get(), "clas vertices");
    check(SUCCEEDED(alloc.createBuffer(clasIndices, kClusters * 6 * sizeof(uint8_t), kNoUav, kHost)), "createBuffer clas indices");
    dx12::setDebugName(clasIndices.buffer.Get(), "clas indices");
    check(SUCCEEDED(alloc.createBuffer(clasArgs, kClusters * sizeof(dx12::ClusterTriangleArgs), kNoUav, kHost)), "createBuffer clas args");
    dx12::setDebugName(clasArgs.buffer.Get(), "clas args");
    check(SUCCEEDED(alloc.createBuffer(clasAddresses, kClusters * sizeof(uint64_t), kNoUav, kHost)), "createBuffer clas addresses");
    dx12::setDebugName(clasAddresses.buffer.Get(), "clas addresses");

    float*   v = reinterpret_cast<float*>(clasVertices.mapping);
    uint8_t* i = clasIndices.mapping;
    for(uint32_t c = 0; c < kClusters; c++)
    {
      const float quad[12] = {0, 0, float(c), 1, 0, float(c), 1, 1, float(c), 0, 1, float(c)};
      memcpy(v + c * 12, quad, sizeof(quad));
      const uint8_t idx[6] = {0, 1, 2, 0, 2, 3};
      memcpy(i + c * 6, idx, sizeof(idx));
    }
    auto* args = reinterpret_cast<dx12::ClusterTriangleArgs*>(clasArgs.mapping);
    for(uint32_t c = 0; c < kClusters; c++)
    {
      args[c]                           = {};
      args[c].ClusterID                 = c;
      args[c].ClusterFlags              = D3D12_RTAS_CLUSTER_OPERATION_CLAS_FLAG_NONE;
      args[c].TriangleCount             = 2;
      args[c].UniqueVertexIndexCount    = 4;
      args[c].BaseGeometryIndexAndFlags = D3D12_RTAS_CLUSTERED_GEOMETRY_FLAG_OPAQUE;
      args[c].VertexBufferStride        = 12;
      args[c].IndexBufferStride         = 1;
      args[c].VertexBuffer              = clasVertices.gpuAddress + c * 12 * sizeof(float);
      args[c].IndexBuffer               = clasIndices.gpuAddress + c * 6;
    }

    dx12::ClusterOperations ops;
    ops.init(&ctx);
    dx12::ClusterOpInputs inputs{};
    inputs.type                                                 = dx12::ClusterOpType::eBuildClasFromTriangles;
    inputs.mode                                                 = dx12::ClusterOpMode::eExplicitDestinations;
    inputs.flags                                                = D3D12_RTAS_OPERATION_FLAG_FAST_TRACE;
    inputs.maxArgCount                                          = kClusters;
    inputs.limits.MaxGeometryIndexValue                         = 0;
    inputs.limits.MaxUniqueGeometryIndexAndFlagsCountPerCluster = 1;
    inputs.limits.MaxTriangleCountPerCluster                    = 2;
    inputs.limits.MaxUniqueVertexIndexCountPerCluster           = 4;
    inputs.limits.MaxTotalTriangleCount                         = 2 * kClusters;
    inputs.limits.MaxSumOfUniqueVertexIndexCounts               = 4 * kClusters;
    inputs.vertexFormat                                         = D3D12_VERTEX_FORMAT_FLOAT32_3;
    inputs.indexFormat                                          = D3D12_INDEX_FORMAT_UINT8;
    dx12::ClusterOpInputs sizesInputs                           = inputs;
    sizesInputs.mode                                            = dx12::ClusterOpMode::eGetSizes;
    const uint64_t scratch = std::max(ops.getBuildSizes(inputs).scratchSize, ops.getBuildSizes(sizesInputs).scratchSize);
    check(SUCCEEDED(alloc.createBuffer(clasScratch, std::max<uint64_t>(scratch, 4096))), "createBuffer clas scratch");
    dx12::setDebugName(clasScratch.buffer.Get(), "clas scratch");
    check(SUCCEEDED(alloc.createBuffer(clasSizes, 256)), "createBuffer clas sizes");
    dx12::setDebugName(clasSizes.buffer.Get(), "clas sizes");
    check(SUCCEEDED(alloc.createBuffer(clasSizesReadback, 256, D3D12_RESOURCE_FLAG_NONE, dx12::MemoryUsage::eHostReadback)),
          "createBuffer clas sizes readback");
    dx12::setDebugName(clasSizesReadback.buffer.Get(), "clas sizes readback");

    // Argument count in a device buffer, written by a copy before the build.
    dx12::Buffer clasCount;
    check(SUCCEEDED(alloc.createBuffer(clasCount, 256)), "createBuffer clas count");
    dx12::setDebugName(clasCount.buffer.Get(), "clas count");
    dx12::ClusterOpBatch batch{};
    batch.batchScratch     = clasScratch.gpuAddress;
    batch.resultSizes      = clasSizes.gpuAddress;
    batch.resultSizeStride = sizeof(uint64_t);
    batch.args             = clasArgs.gpuAddress;
    batch.argStride        = sizeof(dx12::ClusterTriangleArgs);
    batch.argCount         = clasCount.gpuAddress;
    {
      dx12::ScopeCommandList cmd(ctx);
      const uint32_t         count = kClusters;
      dx12::cmdUpdateBuffer(cmd, ctx, clasCount, 0, sizeof(count), &count);
      dx12::cmdMemoryBarrier(cmd);
      ops.cmdBuild(cmd, sizesInputs, batch);
      dx12::cmdMemoryBarrier(cmd);
      dx12::cmdCopyBuffer(cmd, clasSizes, 0, clasSizesReadback, 0, kClusters * sizeof(uint64_t));
    }
    const uint64_t* sizes    = reinterpret_cast<const uint64_t*>(clasSizesReadback.mapping);
    bool            allSized = true;
    uint64_t        total    = 0;
    for(uint32_t c = 0; c < kClusters; c++)
    {
      printf("  CLAS %u size %llu\n", c, static_cast<unsigned long long>(sizes[c]));
      allSized = allSized && sizes[c] != 0;
      total += (uint64_t(sizes[c]) + dx12::kClasAlignment - 1) & ~(dx12::kClasAlignment - 1);
    }
    check(allSized, "CLAS GET_SIZES wrote a size for every cluster");

    if(allSized)
    {
      check(SUCCEEDED(alloc.createBuffer(clasStorage, total, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE)),
            "createBuffer clas storage");
      dx12::setDebugName(clasStorage.buffer.Get(), "clas storage");
      uint64_t* addresses = reinterpret_cast<uint64_t*>(clasAddresses.mapping);
      uint64_t  offset    = 0;
      for(uint32_t c = 0; c < kClusters; c++)
      {
        addresses[c] = clasStorage.gpuAddress + offset;
        offset += (uint64_t(sizes[c]) + dx12::kClasAlignment - 1) & ~(dx12::kClasAlignment - 1);
      }
      dx12::ClusterOpBatch buildBatch{};
      buildBatch.batchScratch        = clasScratch.gpuAddress;
      buildBatch.resultAddresses     = clasAddresses.gpuAddress;
      buildBatch.resultAddressStride = sizeof(uint64_t);
      buildBatch.args                = clasArgs.gpuAddress;
      buildBatch.argStride           = sizeof(dx12::ClusterTriangleArgs);
      buildBatch.argCount            = clasCount.gpuAddress;
      {
        dx12::ScopeCommandList cmd(ctx);
        ops.cmdBuild(cmd, inputs, buildBatch);
      }
      check(!ctx.checkDeviceRemoved(), "CLAS explicit build completed without device loss");
    }

    alloc.destroyBuffer(clasVertices);
    alloc.destroyBuffer(clasIndices);
    alloc.destroyBuffer(clasArgs);
    alloc.destroyBuffer(clasSizes);
    alloc.destroyBuffer(clasSizesReadback);
    alloc.destroyBuffer(clasAddresses);
    alloc.destroyBuffer(clasScratch);
    alloc.destroyBuffer(clasStorage);
    alloc.destroyBuffer(clasCount);
  }
  else
  {
    printf("SKIP: cluster build (the device has no cluster support)\n");
  }

  // ---- Ray tracing: BLAS + TLAS + DispatchRays -------------------------------------
  // One triangle at z = 1 covering the unit square; 4x4 rays from z = 0 along
  // +z must all hit it with t = 1 (the closest hit adds TMin to RayTCurrent).
  if(compilerReady)
  {
    dx12::ShaderBlob rtBlob =
        compiler.compileFile(std::filesystem::path(DXFOREST_TEST_SHADER_DIR) / "compat_smoke.rgen.hlsl", "lib_6_9");
    if(!rtBlob.valid())
    {
      printf("%s\n", rtBlob.errors.c_str());
    }
    check(rtBlob.valid(), "compileFile compat_smoke.rgen.hlsl");

    dx12::ComPtr<ID3D12StateObject> rtPipeline;
    dx12::SBTGenerator              sbt;
    dx12::Buffer                    sbtBuffer;
    if(rtBlob.valid())
    {
      dx12::RayTracingPipelineCreateInfo          createInfo{};
      dx12::RayTracingPipelineCreateInfo::Library library{};
      library.blob    = &rtBlob;
      library.exports = {L"smokeRaygen", L"smokeClosestHit", L"smokeMiss"};
      createInfo.libraries.push_back(library);
      createInfo.hitGroups.push_back({L"SmokeHitGroup", L"smokeClosestHit", L"", L""});
      createInfo.maxPipelineRayPayloadSize      = 32;
      createInfo.maxPipelineRayHitAttributeSize = 8;
      createInfo.maxPipelineRayRecursionDepth   = 1;
      rtPipeline                                = dx12::createRayTracingPipeline(ctx, createInfo, "smoke RT pipeline");
      check(rtPipeline != nullptr, "createRayTracingPipeline smoke");
      if(rtPipeline)
      {
        sbt.addRaygen(L"smokeRaygen");
        sbt.addMiss(L"smokeMiss");
        sbt.addHitGroup(L"SmokeHitGroup");
        check(SUCCEEDED(alloc.createBuffer(sbtBuffer, sbt.calculateSBTBufferSize(rtPipeline.Get()),
                                           D3D12_RESOURCE_FLAG_NONE, dx12::MemoryUsage::eHostUpload)),
              "createBuffer smoke SBT");
        dx12::setDebugName(sbtBuffer.buffer.Get(), "smoke SBT");
        if(sbtBuffer)
        {
          check(SUCCEEDED(sbt.populateSBTBuffer(sbtBuffer.gpuAddress, size_t(sbtBuffer.bufferSize), sbtBuffer.mapping)),
                "SBTGenerator::populateSBTBuffer smoke");
        }
      }
    }

    if(rtPipeline && sbtBuffer)
    {
      // Geometry and instance in host-visible memory (GPU VAs are what the
      // build inputs take).
      dx12::Buffer vertexBuffer, indexBuffer, instanceBuffer, rtOut, rtReadback, blasScratch, tlasScratch;
      constexpr D3D12_RESOURCE_FLAGS kNoUav = D3D12_RESOURCE_FLAG_NONE;
      constexpr dx12::MemoryUsage    kHost  = dx12::MemoryUsage::eHostUpload;
      check(SUCCEEDED(alloc.createBuffer(vertexBuffer, 3 * 3 * sizeof(float), kNoUav, kHost)), "createBuffer rt vertices");
      dx12::setDebugName(vertexBuffer.buffer.Get(), "rt test vertices");
      check(SUCCEEDED(alloc.createBuffer(indexBuffer, 3 * sizeof(uint32_t), kNoUav, kHost)), "createBuffer rt indices");
      dx12::setDebugName(indexBuffer.buffer.Get(), "rt test indices");
      // Sparse instance array like the forest TLAS: one live instance deep
      // inside a large array of inactive (null BLAS) entries.
      constexpr uint32_t kInstanceCount = 1u << 20;
      constexpr uint32_t kLiveInstance  = 100000;
      constexpr uint64_t kInstanceBytes = uint64_t(kInstanceCount) * sizeof(D3D12_RAYTRACING_INSTANCE_DESC);
      check(SUCCEEDED(alloc.createBuffer(instanceBuffer, kInstanceBytes, kNoUav, kHost)), "createBuffer rt instance");
      dx12::setDebugName(instanceBuffer.buffer.Get(), "rt test instances");
      const float    vertices[9] = {-1.0f, -1.0f, 1.0f, 4.0f, -1.0f, 1.0f, -1.0f, 4.0f, 1.0f};
      const uint32_t indices[3]  = {0, 1, 2};
      memcpy(vertexBuffer.mapping, vertices, sizeof(vertices));
      memcpy(indexBuffer.mapping, indices, sizeof(indices));

      dx12::AccelerationStructureBuildData blasData;
      blasData.asType = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
      blasData.addGeometry(dx12::makeTriangleGeometry(vertexBuffer.gpuAddress, 3 * sizeof(float), 3, indexBuffer.gpuAddress,
                                                      DXGI_FORMAT_R32_UINT, 3, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE));
      blasData.finalizeGeometry(ctx.device(), D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE);
      dx12::AccelerationStructure blas, tlas;
      check(SUCCEEDED(alloc.createAcceleration(blas, blasData.makeCreateInfo())), "createAcceleration BLAS");
      dx12::setDebugName(blas.buffer.buffer.Get(), "rt test BLAS");
      check(SUCCEEDED(alloc.createBuffer(blasScratch, blasData.sizeInfo.ScratchDataSizeInBytes)), "createBuffer BLAS scratch");
      dx12::setDebugName(blasScratch.buffer.Get(), "rt test BLAS scratch");

      D3D12_RAYTRACING_INSTANCE_DESC instance{};
      instance.Transform[0][0] = instance.Transform[1][1] = instance.Transform[2][2] = 1.0f;
      instance.InstanceID                                                            = 7;
      instance.InstanceMask                                                          = 0xFF;
      instance.InstanceContributionToHitGroupIndex                                   = 0;
      instance.Flags                 = D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE;
      instance.AccelerationStructure = blas.gpuAddress;
      memset(instanceBuffer.mapping, 0, size_t(kInstanceBytes));
      memcpy(instanceBuffer.mapping + size_t(kLiveInstance) * sizeof(instance), &instance, sizeof(instance));

      dx12::AccelerationStructureBuildData tlasData;
      tlasData.setInstances(instanceBuffer.gpuAddress, kInstanceCount);
      tlasData.finalizeGeometry(ctx.device(), D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE);
      check(SUCCEEDED(alloc.createAcceleration(tlas, tlasData.makeCreateInfo())), "createAcceleration TLAS");
      dx12::setDebugName(tlas.buffer.buffer.Get(), "rt test TLAS");
      check(SUCCEEDED(alloc.createBuffer(tlasScratch, tlasData.sizeInfo.ScratchDataSizeInBytes)), "createBuffer TLAS scratch");
      dx12::setDebugName(tlasScratch.buffer.Get(), "rt test TLAS scratch");

      constexpr uint32_t kRtWidth = 4, kRtHeight = 4;
      check(SUCCEEDED(alloc.createBuffer(rtOut, kRtWidth * kRtHeight * 16)), "createBuffer rt output");
      dx12::setDebugName(rtOut.buffer.Get(), "rt test output");
      check(SUCCEEDED(alloc.createBuffer(rtReadback, kRtWidth * kRtHeight * 16, D3D12_RESOURCE_FLAG_NONE, dx12::MemoryUsage::eHostReadback)),
            "createBuffer rt readback");
      dx12::setDebugName(rtReadback.buffer.Get(), "rt test readback");

      dx12::Image          rtImage;
      D3D12_RESOURCE_DESC1 imgDesc = DEFAULT_D3D12_RESOURCE_DESC1;
      imgDesc.Width                = kRtWidth;
      imgDesc.Height               = kRtHeight;
      imgDesc.Format               = DXGI_FORMAT_R32G32B32A32_FLOAT;
      imgDesc.Flags                = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
      check(SUCCEEDED(alloc.createImage(rtImage, imgDesc)), "createImage rt image");
      dx12::setDebugName(rtImage.image.Get(), "rt test image");
      const dx12::ImageSlot rtImageSlot = heap.acquireImageSlot();
      heap.writeImageSlot(rtImageSlot, rtImage);

      struct SmokeRtPushData
      {
        uint64_t tlas;
        uint64_t output;
        uint32_t width;
        uint32_t imageSlot;
      };

      {
        dx12::ScopeCommandList cmd(ctx);
        blasData.cmdBuildAccelerationStructure(cmd, blas.gpuAddress, blasScratch.gpuAddress);
        dx12::cmdAccelerationStructureBarrier(cmd);
        tlasData.cmdBuildAccelerationStructure(cmd, tlas.gpuAddress, tlasScratch.gpuAddress);
        dx12::cmdAccelerationStructureBarrier(cmd);
        dx12::cmdImageBarrier(cmd, rtImage, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);

        heap.cmdBind(cmd);
        cmd.get()->SetPipelineState1(rtPipeline.Get());
        SmokeRtPushData push{tlas.shaderHandle(), rtOut.address, kRtWidth, rtImageSlot.srv};
        ctx.cmdPushData(cmd, &push, sizeof(push));
        const D3D12_DISPATCH_RAYS_DESC dispatch = sbt.getDispatchRaysDesc(kRtWidth, kRtHeight);
        cmd.get()->DispatchRays(&dispatch);
        dx12::cmdMemoryBarrier(cmd);
        dx12::cmdCopyBuffer(cmd, rtOut, 0, rtReadback, 0, kRtWidth * kRtHeight * 16);
      }

      const float* result   = reinterpret_cast<const float*>(rtReadback.mapping);
      uint32_t     hitCount = 0;
      for(uint32_t i = 0; i < kRtWidth * kRtHeight; i++)
      {
        const float hitT = result[i * 4 + 3];
        if(std::fabs(hitT - 1.001f) < 1e-4f)
          hitCount++;
      }
      if(hitCount != kRtWidth * kRtHeight)
      {
        printf("DispatchRays: %u/%u rays hit; ray 0 = (%g %g %g | t=%g)\n", hitCount, kRtWidth * kRtHeight, result[0],
               result[1], result[2], result[3]);
      }
      check(hitCount == kRtWidth * kRtHeight, "DispatchRays hits the BLAS through the TLAS");

      heap.releaseImageSlot(rtImageSlot);
      alloc.destroyImage(rtImage);
      alloc.destroyBuffer(vertexBuffer);
      alloc.destroyBuffer(indexBuffer);
      alloc.destroyBuffer(instanceBuffer);
      alloc.destroyBuffer(rtOut);
      alloc.destroyBuffer(rtReadback);
      alloc.destroyBuffer(blasScratch);
      alloc.destroyBuffer(tlasScratch);
      alloc.destroyAcceleration(blas);
      alloc.destroyAcceleration(tlas);
    }
    if(sbtBuffer)
      alloc.destroyBuffer(sbtBuffer);
    rtPipeline.Reset();
  }

  // ---- Teardown -------------------------------------------------------------------
  if(compilerReady)
  {
    compiler.deinit();
  }
  testPso.Reset();
  pcPso.Reset();
  gpuTimer.deinit();
  profilerManager.destroyTimeline(timeline);
  uploader.deinit();
  alloc.destroyBuffer(deviceBuffer);
  alloc.destroyBuffer(readbackBuffer);
  alloc.destroyBuffer(stagedBuffer);
  alloc.destroyBuffer(stagedReadback);
  alloc.destroyBuffer(shaderOut);
  alloc.destroyBuffer(pcOut);
  alloc.destroyBuffer(pcReadback);
  alloc.destroyBuffer(shaderReadback);
  alloc.destroyBuffer(uploadBuffer);
  alloc.destroyBuffer(imageReadback);
  alloc.destroyImage(srcImage);
  alloc.destroyImage(bcImage);
  alloc.destroyImage(dstImage);

  // The nvdx12 counterparts of nvvk classes: acceleration-structure builder,
  // allocators, uploaders.
  {
    const PortTestEnv portEnv{ctx, heap, alloc, &check};
    runAccelerationStructureBuilderTests(portEnv);
    runAllocatorTests(portEnv);
    runUploaderTests(portEnv);
  }

  ctx.waitIdle();  // retires the transient blit / mipmap descriptor slots
  check(heap.usedResourceDescriptors() == baselineDescriptors, "descriptor slots released (incl. deferred)");
  check(alloc.allocatedBufferBytes() == 0 && alloc.allocatedImageBytes() == 0, "allocator byte counters back to zero");
  alloc.deinit();
  ctx.setDescriptorHeap(nullptr);
  heap.deinit();
  ctx.deinit();

  check(g_loggedErrors == 0, "no errors logged (debug layer and backend)");
  printf("%d failure(s)\n", g_failures);
  return g_failures;
}
