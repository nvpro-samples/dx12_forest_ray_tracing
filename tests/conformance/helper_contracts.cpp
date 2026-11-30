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

// Host-side contracts of helpers that record nothing by themselves:
// - the access masks makeImageMemoryBarrier infers from a given stage (only
//   what the layout permits, ACCESS_COMMON for COMMON, NO_ACCESS for
//   UNDEFINED), the reads and writes an inferred destination covers (write
//   after write), the acceleration-structure read the ray-tracing stage adds
//   to global and buffer barriers, and the input and scratch accesses of the
//   build stage;
// - the SBTGenerator layout: raygen records on a 64-byte stride, every
//   table on a 64-byte boundary;
// - Context::init releases the device when a later step fails;
// - format sizes of the packed and 4-bit formats, hresultToString names.

#include "conformance.hpp"

#include <string>

#include <nvdx12/barriers.hpp>
#include <nvdx12/check_error.hpp>
#include <nvdx12/formats.hpp>
#include <nvdx12/sbt_generator.hpp>

namespace {

bool hasAccess(D3D12_BARRIER_ACCESS access, D3D12_BARRIER_ACCESS bit)
{
  return (UINT(access) & UINT(bit)) != 0;
}

void testStageInferredTextureAccess(const TestEnv& env)
{
  const auto check = env.check;
  using P          = nvdx12::ImageMemoryBarrierParams;

  // SHADER_RESOURCE read by a pixel shader: no UAV / CBV / VB access, which a texture cannot have there.
  D3D12_TEXTURE_BARRIER b = nvdx12::makeImageMemoryBarrier(P{.oldLayout    = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                                                             .newLayout    = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                                                             .srcStageMask = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                                             .dstStageMask = D3D12_BARRIER_SYNC_PIXEL_SHADING});
  check(b.AccessBefore == D3D12_BARRIER_ACCESS_UNORDERED_ACCESS && b.AccessAfter == D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        "barriers: UNORDERED_ACCESS (compute) -> SHADER_RESOURCE (pixel) infers UAV -> SRV access only");

  // A write stage leaving a read layout: the layout's access.
  b = nvdx12::makeImageMemoryBarrier(P{.oldLayout    = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                                       .newLayout    = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                                       .srcStageMask = D3D12_BARRIER_SYNC_PIXEL_SHADING,
                                       .dstStageMask = D3D12_BARRIER_SYNC_COMPUTE_SHADING});
  check(b.AccessBefore == D3D12_BARRIER_ACCESS_SHADER_RESOURCE && b.AccessAfter == D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        "barriers: SHADER_RESOURCE (pixel) -> UNORDERED_ACCESS (compute) infers SRV -> UAV access only");

  // Ray tracing reading a texture: no acceleration-structure access on a texture barrier.
  b = nvdx12::makeImageMemoryBarrier(P{.oldLayout    = D3D12_BARRIER_LAYOUT_COPY_DEST,
                                       .newLayout    = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                                       .srcStageMask = D3D12_BARRIER_SYNC_COPY,
                                       .dstStageMask = D3D12_BARRIER_SYNC_RAYTRACING});
  check(b.AccessBefore == D3D12_BARRIER_ACCESS_COPY_DEST && b.AccessAfter == D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        "barriers: COPY_DEST (copy) -> SHADER_RESOURCE (ray tracing) infers COPY_DEST -> SRV access only");

  // UNDEFINED before: no access, whatever the stage.
  b = nvdx12::makeImageMemoryBarrier(P{.oldLayout    = D3D12_BARRIER_LAYOUT_UNDEFINED,
                                       .newLayout    = D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                                       .srcStageMask = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                       .dstStageMask = D3D12_BARRIER_SYNC_RENDER_TARGET});
  check(b.AccessBefore == D3D12_BARRIER_ACCESS_NO_ACCESS && b.AccessAfter == D3D12_BARRIER_ACCESS_RENDER_TARGET,
        "barriers: UNDEFINED with a source stage infers NO_ACCESS before");

  // COMMON and GENERIC_READ permit every access: ACCESS_COMMON.
  b = nvdx12::makeImageMemoryBarrier(P{.oldLayout    = D3D12_BARRIER_LAYOUT_COMMON,
                                       .newLayout    = D3D12_BARRIER_LAYOUT_GENERIC_READ,
                                       .srcStageMask = D3D12_BARRIER_SYNC_COPY,
                                       .dstStageMask = D3D12_BARRIER_SYNC_PIXEL_SHADING});
  check(b.AccessBefore == D3D12_BARRIER_ACCESS_COMMON && b.AccessAfter == D3D12_BARRIER_ACCESS_COMMON,
        "barriers: COMMON / GENERIC_READ with given stages infer ACCESS_COMMON");

  // Depth: the write side keeps the write, the read side the read.
  b = nvdx12::makeImageMemoryBarrier(P{.oldLayout    = D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
                                       .newLayout    = D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
                                       .srcStageMask = D3D12_BARRIER_SYNC_DEPTH_STENCIL,
                                       .dstStageMask = D3D12_BARRIER_SYNC_DEPTH_STENCIL});
  check(b.AccessBefore == D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE && b.AccessAfter == D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ,
        "barriers: DEPTH_STENCIL_WRITE -> DEPTH_STENCIL_READ infers write -> read access");

  // SYNC_NONE after: no access.
  b = nvdx12::makeImageMemoryBarrier(P{.oldLayout    = D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                                       .newLayout    = D3D12_BARRIER_LAYOUT_PRESENT,
                                       .srcStageMask = D3D12_BARRIER_SYNC_RENDER_TARGET,
                                       .dstStageMask = D3D12_BARRIER_SYNC_NONE});
  check(b.AccessBefore == D3D12_BARRIER_ACCESS_RENDER_TARGET && b.AccessAfter == D3D12_BARRIER_ACCESS_NO_ACCESS,
        "barriers: RENDER_TARGET -> PRESENT with SYNC_NONE after infers NO_ACCESS after");
}

void testInferredDestinationAccess(const TestEnv& env)
{
  const auto check = env.check;

  // Writes after the barrier must see earlier writes too (write after write).
  const D3D12_BUFFER_BARRIER copyToCopy =
      nvdx12::makeBufferMemoryBarrier({.srcStageMask = D3D12_BARRIER_SYNC_COPY, .dstStageMask = D3D12_BARRIER_SYNC_COPY});
  const D3D12_GLOBAL_BARRIER computeToCopy = nvdx12::makeMemoryBarrier(D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY);
  check(hasAccess(copyToCopy.AccessAfter, D3D12_BARRIER_ACCESS_COPY_SOURCE)
            && hasAccess(copyToCopy.AccessAfter, D3D12_BARRIER_ACCESS_COPY_DEST)
            && hasAccess(computeToCopy.AccessAfter, D3D12_BARRIER_ACCESS_COPY_SOURCE)
            && hasAccess(computeToCopy.AccessAfter, D3D12_BARRIER_ACCESS_COPY_DEST),
        "barriers: an inferred destination covers the stage's reads and writes (buffer and global barriers)");

  // A texture keeps both where its layout permits both.
  const D3D12_TEXTURE_BARRIER toDepthWrite =
      nvdx12::makeImageMemoryBarrier(nvdx12::ImageMemoryBarrierParams{.oldLayout = D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
                                                                      .newLayout = D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
                                                                      .srcStageMask = D3D12_BARRIER_SYNC_PIXEL_SHADING,
                                                                      .dstStageMask = D3D12_BARRIER_SYNC_DEPTH_STENCIL});
  check(toDepthWrite.AccessAfter == (D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ),
        "barriers: DEPTH_STENCIL_READ -> DEPTH_STENCIL_WRITE infers depth reads and writes after");

  // The postbuild-info write is the buffer's only access at that stage.
  const D3D12_BUFFER_BARRIER toPostbuild =
      nvdx12::makeBufferMemoryBarrier({.srcStageMask = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                       .dstStageMask = D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO});
  check(toPostbuild.AccessAfter == D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        "barriers: a buffer barrier to the postbuild-info stage infers unordered access after");
}

void testRayTracingReadAccess(const TestEnv& env)
{
  const auto check = env.check;
  check(hasAccess(nvdx12::inferAccessMaskFromStage(D3D12_BARRIER_SYNC_RAYTRACING, true), D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ)
            && !hasAccess(nvdx12::inferAccessMaskFromStage(D3D12_BARRIER_SYNC_RAYTRACING, false),
                          D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ),
        "barriers: the ray-tracing stage infers acceleration-structure reads (reads only)");
  const D3D12_GLOBAL_BARRIER global =
      nvdx12::makeMemoryBarrier(D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE, D3D12_BARRIER_SYNC_RAYTRACING);
  const D3D12_BUFFER_BARRIER buffer = nvdx12::makeBufferMemoryBarrier(
      {.srcStageMask = D3D12_BARRIER_SYNC_COMPUTE_SHADING, .dstStageMask = D3D12_BARRIER_SYNC_RAYTRACING});
  check(hasAccess(global.AccessAfter, D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ)
            && !hasAccess(buffer.AccessAfter, D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ)
            && hasAccess(buffer.AccessAfter, D3D12_BARRIER_ACCESS_SHADER_RESOURCE),
        "barriers: global barriers to the ray-tracing stage include acceleration-structure reads, buffer barriers "
        "(ordinary buffers) only the shader accesses");
  // A buffer side whose stage only touches acceleration structures accesses nothing of the buffer.
  const D3D12_BUFFER_BARRIER toAsCopy =
      nvdx12::makeBufferMemoryBarrier({.srcStageMask = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                       .dstStageMask = D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE});
  check(toAsCopy.AccessAfter == D3D12_BARRIER_ACCESS_NO_ACCESS,
        "barriers: a buffer barrier to acceleration-structure copies infers NO_ACCESS");

  // Builds read their inputs as shader resources and write the scratch as unordered access.
  const D3D12_GLOBAL_BARRIER toBuild =
      nvdx12::makeMemoryBarrier(D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE);
  const D3D12_GLOBAL_BARRIER fromBuild =
      nvdx12::makeMemoryBarrier(D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
  check(hasAccess(toBuild.AccessAfter, D3D12_BARRIER_ACCESS_SHADER_RESOURCE)
            && hasAccess(toBuild.AccessAfter, D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ)
            && hasAccess(fromBuild.AccessBefore, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS)
            && hasAccess(fromBuild.AccessBefore, D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE),
        "barriers: the build stage infers shader-resource input reads and unordered-access scratch writes");
  // A texture barrier keeps only what its layout permits.
  const D3D12_TEXTURE_BARRIER texture = nvdx12::makeImageMemoryBarrier(
      nvdx12::ImageMemoryBarrierParams{.oldLayout    = D3D12_BARRIER_LAYOUT_COPY_DEST,
                                       .newLayout    = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                                       .srcStageMask = D3D12_BARRIER_SYNC_COPY,
                                       .dstStageMask = D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE});
  check(texture.AccessAfter == D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        "barriers: a texture barrier to the build stage infers the layout's access only");
}

void testSbtLayout(const TestEnv& env)
{
  // Two raygen records (64 bytes each), two miss records (32 each), one hit
  // record: raygen at 0, miss at 128, hit at 192, the end at 256.
  nvdx12::SBTGenerator sbt;
  sbt.addRaygen(L"rayGenA");
  sbt.addRaygen(L"rayGenB");
  sbt.addMiss(L"missA");
  sbt.addMiss(L"missB");
  sbt.addHitGroup(L"hit");
  env.check(sbt.calculateSBTBufferSize(nullptr) == 256,
            "sbt: raygen records on a 64-byte stride, every table on a 64-byte boundary (256 bytes)");
  env.check(sbt.getSBTRegion(nvdx12::SBTGenerator::eRaygen, 1).StartAddress == 0, "sbt: no region before populateSBTBuffer");
}

void testContextInitFailure(const TestEnv& env)
{
  // CreateCommandQueue rejects the queue type after the device exists:
  // createDevice logs the failure once.
  nvdx12::ContextInitInfo info{};
  info.queues                 = {{D3D12_COMMAND_LIST_TYPE(0x7F)}};
  info.useWarpDevice          = env.warp;
  info.enableValidationLayers = false;
  info.verbose                = false;
  info.enableDred             = false;
  info.dxgiFactory            = env.ctx.getDxgiFactory();
  nvdx12::Context ctx;
  env.expectLoggedErrors(1);
  const HRESULT hr = ctx.init(info);
  env.check(env.expectLoggedErrors(0) == 0, "context: a failed init logs the failing step");
  env.check(FAILED(hr) && ctx.getDevice() == nullptr, "context: a failed init releases the device (no deinit needed)");
  ctx.deinit();
}

void testFormatsAndErrors(const TestEnv& env)
{
  const nvdx12::FormatBlockInfo packed = nvdx12::formatBlockInfo(DXGI_FORMAT_R8G8_B8G8_UNORM);
  const nvdx12::FormatBlockInfo bc1    = nvdx12::formatBlockInfo(DXGI_FORMAT_BC1_UNORM);
  env.check(nvdx12::formatBytesPerPixel(DXGI_FORMAT_A4B4G4R4_UNORM) == 2 && nvdx12::formatBytesPerPixel(DXGI_FORMAT_YUY2) == 0,
            "formats: A4B4G4R4 is 2 bytes per pixel, video formats 0");
  env.check(packed.width == 2 && packed.height == 1 && packed.bytes == 4 && bc1.width == 4 && bc1.height == 4 && bc1.bytes == 8,
            "formats: R8G8_B8G8 is a 2x1 block of 4 bytes, BC1 a 4x4 block of 8");
  env.check(nvdx12::hresultToString(DXGI_ERROR_DEVICE_REMOVED).find("DXGI_ERROR_DEVICE_REMOVED") != std::string::npos,
            "check_error: hresultToString names DXGI_ERROR_DEVICE_REMOVED");
}

}  // namespace

void runHelperContractsSuite(const TestEnv& env)
{
  testStageInferredTextureAccess(env);
  testInferredDestinationAccess(env);
  testRayTracingReadAccess(env);
  testSbtLayout(env);
  testContextInitFailure(env);
  testFormatsAndErrors(env);
}
