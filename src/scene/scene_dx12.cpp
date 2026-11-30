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

#include <algorithm>
#include <cmath>
#include <cstring>

#include <glm/gtc/packing.hpp>

// stb_image / stb_dxt implementations live in scene_dx12_textures.cpp
// (the TU that actually consumes stbi_load / stb_compress_dxt_block).
#include "scene_dx12.hpp"
#include "resources.hpp"
#include "loading_screen.hpp"  // LoadingScreen::dispatchToMainThreadAndWait for the idle waits.

using bc_compress_shaderio::BcCompressPush;

// Generates mips 1..N-1 of `image` from a fully populated mip 0 with the
// built-in downsample kernel.  On exit every mip (including 0) is in
// SHADER_RESOURCE layout so the BC compression dispatch can fetch it
// directly; a single mip only gets that transition.
//
// Used by the BC1/3 and BC5 compression paths, the displacement
// normalization path and the plain texture upload in scene_dx12_textures.cpp.
void cmdGenerateMipChain(dx12::CommandList cmd, Resources& res, dx12::Image& image)
{
  if(image.mipLevels <= 1)
  {
    // Also orders the readers after whatever wrote mip 0 (e.g. the
    // displacement normalization, which leaves it in UNORDERED_ACCESS).
    dx12::cmdImageBarrier(cmd, image, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
    return;
  }

  dx12::cmdGenerateMipmaps(cmd, *res.context, image);
}

namespace {

float srgb8ToLinear(uint8_t v)
{
  const float srgb = float(v) / 255.0f;
  if(srgb <= 0.04045f)
    return srgb / 12.92f;
  return std::pow((srgb + 0.055f) / 1.055f, 2.4f);
}

uint8_t linearToByte(float v)
{
  v = std::clamp(v, 0.0f, 1.0f);
  return uint8_t(std::lround(v * 255.0f));
}

uint8_t linearToSrgb8(float v)
{
  v                = std::clamp(v, 0.0f, 1.0f);
  const float srgb = v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
  return linearToByte(srgb);
}

float decodeColorByte(uint8_t v, bool srgb)
{
  return srgb ? srgb8ToLinear(v) : float(v) / 255.0f;
}

uint8_t encodeColorByte(float v, bool srgb)
{
  return srgb ? linearToSrgb8(v) : linearToByte(v);
}

// `texelCount` sRGB RGBA8 texels as linear RGBA half floats (alpha is
// already linear), the layout of an R16G16B16A16_FLOAT image.
std::vector<uint16_t> srgbRgba8ToLinearHalf(const uint8_t* rgba, size_t texelCount)
{
  uint16_t colorLut[256];
  uint16_t alphaLut[256];
  for(uint32_t v = 0; v < 256; ++v)
  {
    colorLut[v] = glm::packHalf1x16(srgb8ToLinear(uint8_t(v)));
    alphaLut[v] = glm::packHalf1x16(float(v) / 255.0f);
  }

  std::vector<uint16_t> half(texelCount * 4);
  for(size_t i = 0; i < texelCount * 4; ++i)
    half[i] = ((i & 3) == 3) ? alphaLut[rgba[i]] : colorLut[rgba[i]];
  return half;
}

// Byte size of the BC block stream of the largest mip of `bcImage`, laid
// out with the 256-byte aligned row pitch the buffer-to-image copy expects.
// Every block row is a full pitch: the compression kernel writes the padding
// blocks of the last row too.
uint64_t bcBlockStreamSize(const dx12::Image& bcImage)
{
  const dx12::SubresourceFootprint footprint = dx12::imageSubresourceFootprint(bcImage, 0);
  return uint64_t(footprint.footprint.Footprint.RowPitch) * footprint.rowCount;
}

}  // namespace

std::vector<std::vector<uint8_t>> SceneDx12::generateBoxFilterMipChain(const uint8_t* rgbaData, uint32_t w, uint32_t h, uint32_t mipLevels, bool srgb)
{
  float colorLut[256];
  for(uint32_t v = 0; v < 256; ++v)
    colorLut[v] = decodeColorByte(uint8_t(v), srgb);

  std::vector<std::vector<uint8_t>> mips;
  mips.reserve(mipLevels);
  mips.emplace_back(rgbaData, rgbaData + size_t(w) * h * 4);

  uint32_t srcW = w;
  uint32_t srcH = h;
  for(uint32_t mip = 1; mip < mipLevels; ++mip)
  {
    const uint32_t dstW = std::max(1u, srcW / 2u);
    const uint32_t dstH = std::max(1u, srcH / 2u);

    const std::vector<uint8_t>& src = mips.back();
    std::vector<uint8_t>        dst(size_t(dstW) * dstH * 4);

    for(uint32_t y = 0; y < dstH; ++y)
    {
      const uint32_t sy0 = std::min(srcH - 1, y * 2);
      const uint32_t sy1 = std::min(srcH - 1, y * 2 + 1);
      for(uint32_t x = 0; x < dstW; ++x)
      {
        const uint32_t sx0     = std::min(srcW - 1, x * 2);
        const uint32_t sx1     = std::min(srcW - 1, x * 2 + 1);
        const size_t   taps[4] = {(size_t(sy0) * srcW + sx0) * 4, (size_t(sy0) * srcW + sx1) * 4,
                                  (size_t(sy1) * srcW + sx0) * 4, (size_t(sy1) * srcW + sx1) * 4};
        const size_t   dstIdx  = (size_t(y) * dstW + x) * 4;
        for(uint32_t c = 0; c < 3; ++c)
        {
          float sum = 0.0f;
          for(size_t tap : taps)
            sum += colorLut[src[tap + c]];
          dst[dstIdx + c] = encodeColorByte(sum * 0.25f, srgb);
        }
        const uint32_t alphaSum = uint32_t(src[taps[0] + 3]) + src[taps[1] + 3] + src[taps[2] + 3] + src[taps[3] + 3];
        dst[dstIdx + 3]         = uint8_t((alphaSum + 2u) / 4u);
      }
    }

    mips.push_back(std::move(dst));
    srcW = dstW;
    srcH = dstH;
  }

  return mips;
}

std::vector<std::vector<uint8_t>> SceneDx12::generateAlphaWeightedColorMipChain(const uint8_t* rgbaData,
                                                                                uint32_t       w,
                                                                                uint32_t       h,
                                                                                uint32_t       mipLevels,
                                                                                bool           srgb)
{
  std::vector<std::vector<uint8_t>> mips;
  mips.reserve(mipLevels);
  mips.emplace_back(rgbaData, rgbaData + size_t(w) * h * 4);

  uint32_t srcW = w;
  uint32_t srcH = h;
  for(uint32_t mip = 1; mip < mipLevels; ++mip)
  {
    const uint32_t dstW = std::max(1u, srcW / 2u);
    const uint32_t dstH = std::max(1u, srcH / 2u);

    const std::vector<uint8_t>& src = mips.back();
    std::vector<uint8_t>        dst(size_t(dstW) * dstH * 4);

    for(uint32_t y = 0; y < dstH; ++y)
    {
      const float    srcY0 = float(y) * float(srcH) / float(dstH);
      const float    srcY1 = float(y + 1) * float(srcH) / float(dstH);
      const uint32_t iy0   = uint32_t(std::floor(srcY0));
      const uint32_t iy1   = std::min(srcH, uint32_t(std::ceil(srcY1)));

      for(uint32_t x = 0; x < dstW; ++x)
      {
        const float    srcX0 = float(x) * float(srcW) / float(dstW);
        const float    srcX1 = float(x + 1) * float(srcW) / float(dstW);
        const uint32_t ix0   = uint32_t(std::floor(srcX0));
        const uint32_t ix1   = std::min(srcW, uint32_t(std::ceil(srcX1)));

        float alphaSum       = 0.0f;
        float coverageSum    = 0.0f;
        float alphaWeightSum = 0.0f;
        float weightedRgb[3] = {0.0f, 0.0f, 0.0f};
        float fallbackRgb[3] = {0.0f, 0.0f, 0.0f};

        for(uint32_t sy = iy0; sy < iy1; ++sy)
        {
          const float yWeight = std::max(0.0f, std::min(float(sy + 1), srcY1) - std::max(float(sy), srcY0));
          for(uint32_t sx = ix0; sx < ix1; ++sx)
          {
            const float xWeight = std::max(0.0f, std::min(float(sx + 1), srcX1) - std::max(float(sx), srcX0));
            const float weight  = xWeight * yWeight;
            if(weight <= 0.0f)
              continue;

            const size_t srcIdx = (size_t(sy) * srcW + sx) * 4;
            const float  alpha  = float(src[srcIdx + 3]) / 255.0f;
            const float  aw     = alpha * weight;

            const float rgb[3] = {decodeColorByte(src[srcIdx + 0], srgb), decodeColorByte(src[srcIdx + 1], srgb),
                                  decodeColorByte(src[srcIdx + 2], srgb)};
            weightedRgb[0] += rgb[0] * aw;
            weightedRgb[1] += rgb[1] * aw;
            weightedRgb[2] += rgb[2] * aw;
            fallbackRgb[0] += rgb[0] * weight;
            fallbackRgb[1] += rgb[1] * weight;
            fallbackRgb[2] += rgb[2] * weight;
            alphaWeightSum += aw;
            alphaSum += alpha * weight;
            coverageSum += weight;
          }
        }

        const size_t dstIdx = (size_t(y) * dstW + x) * 4;
        if(alphaWeightSum > 0.0f)
        {
          dst[dstIdx + 0] = encodeColorByte(weightedRgb[0] / alphaWeightSum, srgb);
          dst[dstIdx + 1] = encodeColorByte(weightedRgb[1] / alphaWeightSum, srgb);
          dst[dstIdx + 2] = encodeColorByte(weightedRgb[2] / alphaWeightSum, srgb);
        }
        else
        {
          dst[dstIdx + 0] = encodeColorByte(coverageSum > 0.0f ? fallbackRgb[0] / coverageSum : 0.0f, srgb);
          dst[dstIdx + 1] = encodeColorByte(coverageSum > 0.0f ? fallbackRgb[1] / coverageSum : 0.0f, srgb);
          dst[dstIdx + 2] = encodeColorByte(coverageSum > 0.0f ? fallbackRgb[2] / coverageSum : 0.0f, srgb);
        }
        dst[dstIdx + 3] = linearToByte(coverageSum > 0.0f ? alphaSum / coverageSum : 0.0f);
      }
    }

    mips.push_back(std::move(dst));
    srcW = dstW;
    srcH = dstH;
  }

  return mips;
}

// Uploads one tightly packed level per entry of `rgbaMips` through the
// uploader, which re-pitches each level into its copy footprint and leaves
// the image in SHADER_RESOURCE layout.
void SceneDx12::uploadRgbaMipChain(Resources& res, dx12::Image& image, const std::vector<std::vector<uint8_t>>& rgbaMips, uint32_t mipLevels)
{
  for(uint32_t mip = 0; mip < mipLevels; ++mip)
  {
    const dx12::Extent3D mipExtent{std::max(1u, image.extent.width >> mip), std::max(1u, image.extent.height >> mip), 1};
    NVDX12_CHECK(res.uploader->appendImageSub(image, {}, mipExtent, {.mipLevel = mip}, rgbaMips[mip].size(),
                                              rgbaMips[mip].data(), D3D12_BARRIER_LAYOUT_SHADER_RESOURCE));
  }

  res.flushUploads();
}

// Big hammer barrier covering shader / copy / acceleration-structure
// stages.  Declared in scene_dx12.hpp.
void memoryBarrier(dx12::CommandList cmd)
{
  dx12::cmdMemoryBarrier(cmd);
}

namespace {

// Hard cap of lights per grid cell; the compute shader drops (and rolls back)
// inserts above it.  lightGridIndices costs numCells x 2 KiB.
constexpr uint32_t kMaxLightsPerCell = 512;

// Estimates the longest light list in the grid: each light registers into its home cell and the 8
// neighbors (scene_update_light_grid.comp.hlsl), so a cell collects the lights homed around it.
uint32_t maxLightGridListLength(const std::vector<light_shaderio::LightRenderData>& lights, glm::vec2 terrainSize, glm::uvec2 resolution)
{
  if(lights.empty() || resolution.x == 0 || resolution.y == 0 || terrainSize.x <= 0.0f || terrainSize.y <= 0.0f)
    return 0;
  std::vector<uint32_t> homeCount(size_t(resolution.x) * resolution.y, 0);
  for(const light_shaderio::LightRenderData& light : lights)
  {
    const glm::vec2  normalized = (glm::vec2(light.position.x, light.position.z) + terrainSize * 0.5f) / terrainSize;
    const glm::uvec2 cell =
        glm::uvec2(glm::clamp(normalized * glm::vec2(resolution), glm::vec2(0.0f), glm::vec2(resolution) - 1.0f));
    homeCount[size_t(cell.y) * resolution.x + cell.x]++;
  }
  uint32_t longest = 0;
  for(int32_t y = 0; y < int32_t(resolution.y); y++)
  {
    for(int32_t x = 0; x < int32_t(resolution.x); x++)
    {
      uint32_t list = 0;
      for(int32_t dy = -1; dy <= 1; dy++)
        for(int32_t dx = -1; dx <= 1; dx++)
        {
          const int32_t nx = x + dx;
          const int32_t ny = y + dy;
          if(nx >= 0 && ny >= 0 && nx < int32_t(resolution.x) && ny < int32_t(resolution.y))
            list += homeCount[size_t(ny) * resolution.x + nx];
        }
      longest = std::max(longest, list);
    }
  }
  return longest;
}

}  // namespace

// Allocates the spatial light grid (cell offsets, indices, atomic
// counters), uploads the per-cell offsets prefix-sum, and creates the
// `scene_update_light_grid.comp.hlsl` compute pipeline.  Idempotent: calling
// it again tears the previous grid down (`deinitLightGrid`) and rebuilds it
// at the new size; the light buffers themselves are left alone.
void SceneDx12::initLightGrid(Resources& res, glm::vec2 terrainSize, float cellSize)
{
  deinitLightGrid(res);

  // Whole cells covering the terrain; at least one so a degenerate size still
  // gets valid buffers.
  lightGridResolution = glm::max(glm::uvec2(1u), glm::uvec2(glm::ceil(terrainSize / cellSize)));
  // getLightGridCell maps positions with terrainSize / gridResolution, so the
  // real cell is at most cellSize wide; publish that width so registration
  // radii (range / cellSize) never under-cover.
  const glm::vec2 effectiveCell = terrainSize / glm::vec2(lightGridResolution);
  if(effectiveCell.x > 0.0f && effectiveCell.y > 0.0f)
    cellSize = std::min(effectiveCell.x, effectiveCell.y);

  uint32_t numCells = lightGridResolution.x * lightGridResolution.y;

  NVDX12_CHECK(res.allocator->createBuffer(lightGridCellOffsets, sizeof(uint32_t) * numCells));
  dx12::setDebugName(lightGridCellOffsets.buffer.Get(), "Light grid cell offsets");
  res.memoryTracker.addResource("Light grid cell offsets", {MemoryTracker::eDeviceBuffer, sizeof(uint32_t) * numCells});

  NVDX12_CHECK(res.allocator->createBuffer(lightGridIndices, sizeof(uint32_t) * numCells * kMaxLightsPerCell));
  dx12::setDebugName(lightGridIndices.buffer.Get(), "Light grid indices");
  res.memoryTracker.addResource("Light grid indices", {MemoryTracker::eDeviceBuffer, sizeof(uint32_t) * numCells * kMaxLightsPerCell});

  // Atomic insertion counters live in their own buffer so we can clear
  // them with a single fill at the start of `updateLightGrid`.
  NVDX12_CHECK(res.allocator->createBuffer(lightGridCellCounters, sizeof(uint32_t) * numCells));
  dx12::setDebugName(lightGridCellCounters.buffer.Get(), "Light grid cell counters");
  res.memoryTracker.addResource("Light grid cell counters", {MemoryTracker::eDeviceBuffer, sizeof(uint32_t) * numCells});

  // Seed render data with valid buffer addresses but `lights = 0` and
  // `lightCount = 0` — the sampling shaders short-circuit when the count
  // is zero, so this is safe to bind before any lights are uploaded.
  // The renderer sets `lightBaseMaterialIndex` once the grid exists.
  lightGridRenderData.terrainSize            = terrainSize;
  lightGridRenderData.gridResolution         = lightGridResolution;
  lightGridRenderData.cellSize               = cellSize;
  lightGridRenderData.cellOffsets            = lightGridCellOffsets.address;
  lightGridRenderData.indices                = lightGridIndices.address;
  lightGridRenderData.lights                 = 0;
  lightGridRenderData.cellCounters           = lightGridCellCounters.address;
  lightGridRenderData.lightCount             = 0u;
  lightGridRenderData.lightBaseMaterialIndex = 0u;
  lightGridRenderData._pad1                  = 0u;

  // The RT pipeline reaches this block by address through
  // `rtb.lightGridConfigAddress`; the grid update pass reads the same buffer.
  NVDX12_CHECK(res.allocator->createBuffer(lightGridConfigBuffer, sizeof(light_shaderio::LightGridRenderData)));
  dx12::setDebugName(lightGridConfigBuffer.buffer.Get(), "Light grid config");
  res.memoryTracker.addResource("Light grid config", {MemoryTracker::eDeviceBuffer, sizeof(light_shaderio::LightGridRenderData)});

  // Pre-populate the config buffer so shaders that bind it before
  // `updateLightGrid` runs (e.g. on the very first frame) don't read garbage.
  {
    dx12::ScopeCommandList cmd(*res.context);
    dx12::cmdUpdateBuffer(cmd, *res.context, lightGridConfigBuffer, 0, sizeof(light_shaderio::LightGridRenderData), &lightGridRenderData);
  }

  // Each cell pre-claims a fixed-size slot in `lightGridIndices`; we
  // never reshuffle, the compute shader just appends within its slot
  // up to `kMaxLightsPerCell`.
  std::vector<uint32_t> offsets(numCells);
  for(uint32_t i = 0; i < numCells; i++)
  {
    offsets[i] = i * kMaxLightsPerCell;
  }

  {
    NVDX12_CHECK(res.uploader->appendBuffer(lightGridCellOffsets, 0, std::span(offsets)));
    res.finishUploads();
  }
  res.uploader->releaseCompletedAllocations();

  // Global root signature; the LightGridRenderData block is reached through
  // the push block's gridConfigAddress, the same buffer the RT pipeline
  // dereferences through RtLightGridConfigBuf.
  if(!res.rebuildComputePipeline(lightGridPipeline, "scene/scene_update_light_grid.comp.hlsl"))
  {
    LOGE("Failed to create light grid compute pipeline\n");
  }
}

// Waits for the device to go idle before a light-buffer teardown.  During
// staged startup this runs on the loader worker (initLightGrid) while the
// render thread is still submitting splash frames.  The queue is only used
// from the render thread, so the wait is handed to that thread in that case
// (and runs inline when the loading dispatcher is not active).
static void waitForLightBuffersIdle(Resources& res)
{
  LoadingScreen::instance().dispatchToMainThreadAndWait([&] { res.context->waitIdle(); });
}

void SceneDx12::deinitLightGrid(Resources& res)
{
  // The grid buffers may still be in flight in command lists from
  // previous frames; wait for the GPU to drain before tearing them down.
  waitForLightBuffersIdle(res);

  lightGridPipeline.Reset();

  res.memoryTracker.removeResource("Light grid cell offsets");
  res.memoryTracker.removeResource("Light grid indices");
  res.memoryTracker.removeResource("Light grid config");
  res.memoryTracker.removeResource("Light grid cell counters");

  if(lightGridCellOffsets)
    res.allocator->destroyBuffer(lightGridCellOffsets);
  if(lightGridIndices)
    res.allocator->destroyBuffer(lightGridIndices);
  if(lightGridConfigBuffer)
    res.allocator->destroyBuffer(lightGridConfigBuffer);
  if(lightGridCellCounters)
    res.allocator->destroyBuffer(lightGridCellCounters);

  lightGridCellOffsets  = {};
  lightGridIndices      = {};
  lightGridConfigBuffer = {};
  lightGridCellCounters = {};
}

// Releases the light render / metadata buffers and anything still parked in
// `bufferDestroyQueue`.  Only `deinit`
// calls this: the buffers are (re)allocated on demand by
// `uploadLightRenderData`, so a light-grid resize must leave them alone.
void SceneDx12::deinitLightBuffers(Resources& res)
{
  waitForLightBuffersIdle(res);

  res.memoryTracker.removeResource("Light render data");
  res.memoryTracker.removeResource("Light metadata");

  for(dx12::Buffer& buffer : bufferDestroyQueue)
  {
    res.allocator->destroyBuffer(buffer);
  }
  bufferDestroyQueue.clear();

  if(lightRenderBuffer)
    res.allocator->destroyBuffer(lightRenderBuffer);
  if(lightMetadataBuffer)
    res.allocator->destroyBuffer(lightMetadataBuffer);

  lightRenderBuffer   = {};
  lightMetadataBuffer = {};
}

// Allocates `buffer` with `capacityBytes` when it is missing or too small
// for `requiredBytes`, queueing the old one for deferred destruction. Sizing
// by capacity rather than by need lets uploadLightRange append the per-frame
// dynamic tail without the buffers ever growing again.  The buffers get the
// raw UAV the shaders address.
static void ensureLightBufferCapacity(Resources&                 res,
                                      dx12::Buffer&              buffer,
                                      size_t                     requiredBytes,
                                      size_t                     capacityBytes,
                                      const char*                trackerName,
                                      std::vector<dx12::Buffer>& destroyQueue)
{
  if(buffer && buffer.bufferSize >= requiredBytes)
    return;
  if(buffer)
    destroyQueue.push_back(buffer);

  res.memoryTracker.removeResource(trackerName);
  NVDX12_CHECK(res.allocator->createBuffer(buffer, capacityBytes));
  dx12::setDebugName(buffer.buffer.Get(), trackerName);
  res.memoryTracker.addResource(trackerName, {MemoryTracker::eDeviceBuffer, capacityBytes});
}

// Copies `bytes` of `data` to the start of `dst` through the context's upload
// ring. Ring spans stay reserved until the GPU has consumed them, so
// successive uploads never overwrite memory an in-flight copy still reads.
// Returns false when the ring cannot hold the data.
static bool uploadThroughRing(dx12::CommandList cmd, Resources& res, const dx12::Buffer& dst, size_t bytes, const void* data)
{
  nvdx12::UploadSpan span = res.context->uploadRing().allocate(bytes, 16);
  if(!span)
    return false;
  memcpy(span.cpu, data, bytes);
  cmd->CopyBufferRegion(dst.buffer.Get(), 0, span.resource, span.offset, bytes);
  return true;
}

// Re-uploads `lights` and `lightMetadata` to GPU in full through the upload
// ring.  The device buffers are grown on demand to
// hold max(lights.size(), capacityLights) entries; retired buffers go through
// `bufferDestroyQueue` so they are only destroyed after an idle wait on the
// next call (no in-flight use-after-free).  Called when the static prefix of
// the light list changes; the per-frame dynamic tail goes through
// uploadLightRange instead.
void SceneDx12::uploadLightRenderData(dx12::CommandList cmd, Resources& res, uint32_t capacityLights)
{
  if(!bufferDestroyQueue.empty())
  {
    // Retired buffers are released after a device-wide wait, which stalls the
    // device whenever the light list grows; the light list changes rarely.
    waitForLightBuffersIdle(res);
    for(auto& b : bufferDestroyQueue)
    {
      res.allocator->destroyBuffer(b);
    }
    bufferDestroyQueue.clear();
  }

  // No lights: tear the buffers down (queued for deferred destroy) and
  // bail out.  Shaders see `lightCount = 0` via the config buffer and
  // skip the sampling path entirely.
  if(lights.empty())
  {
    for(dx12::Buffer* buffer : {&lightRenderBuffer, &lightMetadataBuffer})
    {
      if(*buffer)
      {
        bufferDestroyQueue.push_back(*buffer);
        *buffer = {};
      }
    }
    return;
  }

  // Grow-only, sized for the capacity hint: a shrinking list keeps its
  // oversized buffers, so dynamic lights spawning and despawning never
  // thrash allocations.
  const size_t capacity      = std::max<size_t>(lights.size(), capacityLights);
  const size_t renderBytes   = lights.size() * sizeof(light_shaderio::LightRenderData);
  const size_t metadataBytes = lightMetadata.size() * sizeof(light_shaderio::LightMetadata);
  ensureLightBufferCapacity(res, lightRenderBuffer, renderBytes, capacity * sizeof(light_shaderio::LightRenderData),
                            "Light render data", bufferDestroyQueue);
  if(!lightMetadata.empty())
  {
    ensureLightBufferCapacity(res, lightMetadataBuffer, metadataBytes, capacity * sizeof(light_shaderio::LightMetadata),
                              "Light metadata", bufferDestroyQueue);
  }
  if(!lightRenderBuffer || (!lightMetadata.empty() && !lightMetadataBuffer))
  {
    LOGE("SceneDx12::uploadLightRenderData: light buffer allocation failed; lights not uploaded\n");
    return;
  }

  if(!uploadThroughRing(cmd, res, lightRenderBuffer, renderBytes, lights.data())
     || (!lightMetadata.empty() && !uploadThroughRing(cmd, res, lightMetadataBuffer, metadataBytes, lightMetadata.data())))
  {
    LOGE("SceneDx12::uploadLightRenderData: upload ring exhausted; lights not uploaded\n");
  }

  // Makes the copies visible to the compute and ray-tracing stages; the
  // render buffer is also rewritten by lights_update.comp.hlsl.
  dx12::cmdMemoryBarrier(cmd);

  // Overflowing inserts are dropped in atomic order, so the surviving lights
  // change from frame to frame: they flicker and the light estimator is biased.
  const uint32_t longestList = maxLightGridListLength(lights, lightGridRenderData.terrainSize, lightGridResolution);
  if(longestList > kMaxLightsPerCell)
    LOGW("Light grid: up to %u lights share one cell list (capacity %u); lower the light density\n", longestList, kMaxLightsPerCell);
}

// Re-sends lights[first, first + count) and their metadata straight from the
// command list through the inline upload ring, so no staging memory is shared
// between frames in flight.  The range must fit the existing device buffers
// (lightBufferCapacity); the caller falls back to uploadLightRenderData
// otherwise.
void SceneDx12::uploadLightRange(dx12::CommandList cmd, Resources& res, uint32_t first, uint32_t count)
{
  if(count == 0)
    return;
  assert(first + count <= lightBufferCapacity());
  assert(first + count <= lights.size() && first + count <= lightMetadata.size());

  const uint64_t renderOffset   = uint64_t(first) * sizeof(light_shaderio::LightRenderData);
  const uint64_t renderBytes    = uint64_t(count) * sizeof(light_shaderio::LightRenderData);
  const uint64_t metadataOffset = uint64_t(first) * sizeof(light_shaderio::LightMetadata);
  const uint64_t metadataBytes  = uint64_t(count) * sizeof(light_shaderio::LightMetadata);
  dx12::cmdUpdateBuffer(cmd, *res.context, lightRenderBuffer, renderOffset, renderBytes, lights.data() + first);
  dx12::cmdUpdateBuffer(cmd, *res.context, lightMetadataBuffer, metadataOffset, metadataBytes, lightMetadata.data() + first);

  dx12::cmdMemoryBarrier(cmd);
}

uint32_t SceneDx12::lightBufferCapacity() const
{
  if(!lightRenderBuffer || !lightMetadataBuffer)
    return 0;
  return uint32_t(std::min(lightRenderBuffer.bufferSize / sizeof(light_shaderio::LightRenderData),
                           lightMetadataBuffer.bufferSize / sizeof(light_shaderio::LightMetadata)));
}

// Per-frame: clears the atomic insertion counters, refreshes the
// config block with the live `lightCount` and addresses, then dispatches
// `scene_update_light_grid.comp.hlsl` (one workgroup per
// LIGHT_GRID_WORKGROUP_SIZE lights).  Ends on a barrier so both the
// ray-tracing shaders and the volumetric froxel compute pass can read the
// grid right after.
void SceneDx12::updateLightGrid(dx12::CommandList cmd, Resources& res)
{
  if(!lightGridPipeline)
    return;

  if(lights.empty())
  {
    if(lightGridRenderData.lightCount == 0u)
      return;

    lightGridRenderData.lightCount = 0u;
    lightGridRenderData.lights     = 0;
    dx12::cmdUpdateBuffer(cmd, *res.context, lightGridConfigBuffer, 0, sizeof(light_shaderio::LightGridRenderData), &lightGridRenderData);

    dx12::cmdMemoryBarrier(cmd);
    return;
  }

  dx12::cmdFillBuffer(cmd, *res.context, lightGridCellCounters, 0, ~0ull, 0);
  dx12::cmdMemoryBarrier(cmd);

  lightGridRenderData.cellOffsets  = lightGridCellOffsets.address;
  lightGridRenderData.indices      = lightGridIndices.address;
  lightGridRenderData.lightCount   = static_cast<uint32_t>(lights.size());
  lightGridRenderData.lights       = lightRenderBuffer.address;
  lightGridRenderData.cellCounters = lightGridCellCounters.address;

  dx12::cmdUpdateBuffer(cmd, *res.context, lightGridConfigBuffer, 0, sizeof(light_shaderio::LightGridRenderData), &lightGridRenderData);

  dx12::cmdMemoryBarrier(cmd);

  // The fill kernel leaves its own pipeline bound; re-establish the heaps and
  // the grid pipeline before the dispatch.
  assert(res.resourceHeap != nullptr && "SceneDx12::updateLightGrid requires the descriptor heap.");
  res.resourceHeap->cmdBind(cmd);

  cmd->SetPipelineState(lightGridPipeline.Get());

  light_shaderio::LightGridPush pushConst{
      .lightCount        = static_cast<uint32_t>(lights.size()),
      .maxLightsPerCell  = kMaxLightsPerCell,
      .lights            = lightRenderBuffer.address,
      .cellCounters      = lightGridCellCounters.address,
      .gridConfigAddress = lightGridConfigBuffer.address,
  };
  res.cmdPushData(cmd, pushConst);

  constexpr uint32_t kGroupSize = light_shaderio::LIGHT_GRID_WORKGROUP_SIZE;
  uint32_t           workGroups = std::max(1u, (static_cast<uint32_t>(lights.size()) + kGroupSize - 1) / kGroupSize);
  cmd->Dispatch(workGroups, 1, 1);

  // Two-stage downstream: ray-tracing shaders sample the grid for
  // direct lighting, the froxel compute pass samples it for
  // volumetric.  Both must see the writes from the dispatch above.
  dx12::cmdMemoryBarrier(cmd);
}

// ============================================================================
// GPU texture compression (BC1 / BC3 / BC4 / BC5 with mipmap generation).
// ============================================================================

bool SceneDx12::initGpuCompression(Resources& res)
{
  if(bcCompressPipeline)
    return true;
  if(bcCompressPipelineFailed)
    return false;

  nvutils::ScopedTimer timer("Compiling BC compression pipeline");
  // Global root signature: the shader reaches its source image through the
  // heap and its compressed-output buffer through an address, both carried in
  // BcCompressPush.
  if(!res.rebuildComputePipeline(bcCompressPipeline, "scene/bc_compress.comp.hlsl"))
  {
    LOGW("GPU BC compression pipeline unavailable; textures fall back to single-mip CPU compression\n");
    bcCompressPipelineFailed = true;
    return false;
  }

  return true;
}

void SceneDx12::deinitGpuCompression(Resources& /*res*/)
{
  bcCompressPipeline.Reset();
  bcCompressPipelineFailed = false;
}

bool SceneDx12::dispatchBcMipChain(dx12::CommandList  cmd,
                                   Resources&         res,
                                   const dx12::Image& srcImage,
                                   dx12::Image&       dstImage,
                                   dx12::Buffer&      compBuffer,
                                   uint32_t           w,
                                   uint32_t           h,
                                   uint32_t           mipLevels,
                                   uint32_t           mode,
                                   bool               encodeSrgbColor,
                                   uint32_t           srcMipOffset)
{
  // Per-mip pattern (loop body, identical across BC1/3/4/5 except for `mode`):
  //   1. dispatch BC compression compute (writes block stream to compBuffer)
  //   2. barrier: compute writes -> copy reads on compBuffer
  //   3. copy compBuffer -> dstImage mip (transitions the mip to COPY_DEST)
  //   4. barrier: copy reads -> compute writes on compBuffer (so the next mip can reuse it)
  //
  // Caller must have the source mip pyramid in SHADER_RESOURCE layout and
  // `compBuffer` sized by bcBlockStreamSize for `dstImage`.
  //
  // Acquire a sampled-image slot for the source mip pyramid (one SRV
  // covers all mips, the shader picks the level by index), bind heaps once,
  // push the IO per mip and dispatch.  The slot is released once the list
  // has executed, so a later acquire cannot rewrite the descriptor first.
  assert(res.resourceHeap != nullptr && "SceneDx12::dispatchBcMipChain requires the descriptor heap.");
  const uint32_t srcSlot = res.resourceHeap->acquireSlots();
  if(srcSlot == dx12::kInvalidSlot)
  {
    LOGE("SceneDx12::dispatchBcMipChain: out of heap image slots\n");
    return false;
  }
  NVDX12_CHECK(res.resourceHeap->writeSampledImageDescriptor(srcSlot, srcImage));
  res.resourceHeap->cmdBind(cmd);
  cmd->SetPipelineState(bcCompressPipeline.Get());

  constexpr uint32_t kGroupSize = bc_compress_shaderio::BC_COMPRESS_WORKGROUP_SIZE;

  for(uint32_t mip = 0; mip < mipLevels; mip++)
  {
    uint32_t mipW    = std::max(1u, w >> mip);
    uint32_t mipH    = std::max(1u, h >> mip);
    uint32_t blocksX = (mipW + 3) / 4;
    uint32_t blocksY = (mipH + 3) / 4;

    // The copy reads the block stream with the mip's placed footprint, whose
    // row pitch is 256-byte aligned.  The shader writes `blocksX` blocks per
    // row, so widening it to the pitch lays the stream out exactly as the
    // copy expects; the padding blocks fetch out-of-range texels, land inside
    // the buffer (see bcBlockStreamSize) and are never copied.
    const dx12::SubresourceFootprint footprint     = dx12::imageSubresourceFootprint(dstImage, mip);
    const uint32_t                   bytesPerBlock = uint32_t(footprint.rowSizeInBytes / blocksX);
    const uint32_t                   pitchBlocksX  = footprint.footprint.Footprint.RowPitch / bytesPerBlock;

    BcCompressPush pc{
        .outputBufferAddress = compBuffer.address,
        .mipLevel            = int32_t(mip + srcMipOffset),
        .texWidth            = mipW,
        .texHeight           = mipH,
        .blocksX             = pitchBlocksX,
        .compressionMode     = mode,
        .srcImageSlot        = srcSlot,
        .srgbColor           = encodeSrgbColor ? 1u : 0u,
        .pad0                = 0u,
    };
    res.cmdPushData(cmd, pc);
    cmd->Dispatch((pitchBlocksX + kGroupSize - 1) / kGroupSize, (blocksY + kGroupSize - 1) / kGroupSize, 1);

    dx12::cmdMemoryBarrier(cmd);

    dx12::cmdCopyBufferToImage(cmd, compBuffer, 0, dstImage, mip);

    if(mip + 1 < mipLevels)
    {
      dx12::cmdMemoryBarrier(cmd);
    }
  }

  res.context->deferSlotRelease(cmd, srcSlot, 1);
  return true;
}

namespace {

// CPU compression fallback used when the BC compute pipeline can't be
// initialized (e.g. shader compilation failed).  Produces a single-mip
// image and finishes its own upload.
dx12::Image cpuCompressBc3Fallback(SceneDx12& scene, Resources& res, const uint8_t* rgbaData, uint32_t w, uint32_t h, bool srgb)
{
  dx12::Image                result{};
  DXGI_FORMAT                compressedFormat;
  const std::vector<uint8_t> compressedData = scene.compressTexture(rgbaData, w, h, 4, compressedFormat, srgb);

  D3D12_RESOURCE_DESC1 desc = DEFAULT_D3D12_RESOURCE_DESC1;
  desc.Width                = w;
  desc.Height               = h;
  desc.Format               = compressedFormat;
  desc.Flags                = D3D12_RESOURCE_FLAG_NONE;  // block-compressed formats take no UAV
  NVDX12_CHECK(res.allocator->createImage(result, desc));
  dx12::setDebugName(result.image.Get(), "BC texture (CPU)");

  // The uploader re-pitches the tightly packed block rows like texel rows
  // and leaves the image in SHADER_RESOURCE layout.
  {
    NVDX12_CHECK(res.uploader->appendImage(result, compressedData.size(), compressedData.data(), D3D12_BARRIER_LAYOUT_SHADER_RESOURCE));
    res.finishUploads();
  }
  return result;
}

}  // namespace

// Pipeline:
//   1. Upload mip 0 to `tempImage` (linear half floats for sRGB color).
//   2. `cmdGenerateMipChain` populates tempImage mips 1..N with the
//      downsample kernel, or albedo RGBA inputs can provide CPU-built
//      alpha-weighted RGB mips.
//   3. `dispatchBcMipChain` runs per-mip BC1/BC3 compression into `compBuffer`
//      and copies `compBuffer` to `result` mip N.
// The intermediate image is required because the BC compression shader
// samples a regular texture; it cannot read from the BC image we are
// writing to.  The mip kernel writes through a UAV, which sRGB formats do
// not allow, so sRGB color textures use an R16G16B16A16_FLOAT temp image
// holding linear values: mips are filtered in linear light and the BC
// shader re-encodes RGB to sRGB before packing.  The alpha-weighted chain is
// the exception: it is built on the CPU and uploaded as sRGB bytes, which the
// shader packs unchanged.  Falls back to CPU
// compression (single-mip) if the GPU compute pipeline can't be
// initialized or the dispatch cannot run.
dx12::Image SceneDx12::gpuCompressBC1or3WithMipmaps(Resources&     res,
                                                    const uint8_t* rgbaData,
                                                    uint32_t       w,
                                                    uint32_t       h,
                                                    uint32_t       originalComp,
                                                    bool           srgb,
                                                    bool           alphaWeightedColorMips,
                                                    uint32_t       maxSize)
{
  if(!initGpuCompression(res))
  {
    return cpuCompressBc3Fallback(*this, res, rgbaData, w, h, srgb);
  }

  const bool        hasAlpha         = (originalComp == 4);
  const uint32_t    mipLevels        = dx12::mipLevels(w, h);
  // The source chain keeps every mip; the result starts at the first one that fits.
  const uint32_t    droppedMips      = mipsAboveSize(w, h, maxSize);
  const uint32_t    outW             = std::max(1u, w >> droppedMips);
  const uint32_t    outH             = std::max(1u, h >> droppedMips);
  const bool        useAlphaWeighted = alphaWeightedColorMips && srgb && hasAlpha && mipLevels > 1;
  const bool        linearSource     = srgb && !useAlphaWeighted;
  const DXGI_FORMAT compressedFormat = hasAlpha ? (srgb ? DXGI_FORMAT_BC3_UNORM_SRGB : DXGI_FORMAT_BC3_UNORM) :
                                                  (srgb ? DXGI_FORMAT_BC1_UNORM_SRGB : DXGI_FORMAT_BC1_UNORM);

  // Allocate work resources: temp RGBA8, or RGBA16F holding linear values for
  // sRGB color (sampled by the compute shader),
  // final BC image (the function's return value), and a scratch
  // `compBuffer` sized for the largest mip's BC blocks.
  dx12::Image tempImage{};
  {
    D3D12_RESOURCE_DESC1 tempDesc = DEFAULT_D3D12_RESOURCE_DESC1;
    tempDesc.Width                = w;
    tempDesc.Height               = h;
    tempDesc.MipLevels            = UINT16(mipLevels);
    tempDesc.Format               = linearSource ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM;
    tempDesc.Flags                = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;  // mip kernel destination
    NVDX12_CHECK(res.allocator->createImage(tempImage, tempDesc));
    dx12::setDebugName(tempImage.image.Get(), "BC source RGBA");
  }

  dx12::Image result{};
  {
    D3D12_RESOURCE_DESC1 desc = DEFAULT_D3D12_RESOURCE_DESC1;
    desc.Width                = outW;
    desc.Height               = outH;
    desc.MipLevels            = UINT16(mipLevels - droppedMips);
    desc.Format               = compressedFormat;
    desc.Flags                = D3D12_RESOURCE_FLAG_NONE;
    NVDX12_CHECK(res.allocator->createImage(result, desc));
    dx12::setDebugName(result.image.Get(), "BC texture");
  }

  dx12::Buffer compBuffer{};
  NVDX12_CHECK(res.allocator->createBuffer(compBuffer, bcBlockStreamSize(result)));
  dx12::setDebugName(compBuffer.buffer.Get(), "BC block stream");

  bool compressed = false;
  {
    dx12::ScopeCommandList cmd(*res.context);

    if(useAlphaWeighted)
    {
      std::vector<std::vector<uint8_t>> rgbaMips = generateAlphaWeightedColorMipChain(rgbaData, w, h, mipLevels, srgb);
      uploadRgbaMipChain(res, tempImage, rgbaMips, mipLevels);
    }
    else
    {
      // Upload mip 0, which the uploader leaves in SHADER_RESOURCE.
      if(linearSource)
      {
        const std::vector<uint16_t> linearHalf = srgbRgba8ToLinearHalf(rgbaData, size_t(w) * h);
        NVDX12_CHECK(res.uploader->appendImage(tempImage, linearHalf.size() * sizeof(uint16_t), linearHalf.data(),
                                               D3D12_BARRIER_LAYOUT_SHADER_RESOURCE));
        res.flushUploads();
      }
      else
      {
        NVDX12_CHECK(res.uploader->appendImage(tempImage, size_t(w) * h * 4, rgbaData, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE));
        res.flushUploads();
      }

      cmdGenerateMipChain(cmd, res, tempImage);
    }

    // Per-mip BC compression dispatch into the final image.
    compressed = dispatchBcMipChain(cmd, res, tempImage, result, compBuffer, outW, outH, mipLevels - droppedMips,
                                    hasAlpha ? bc_compress_shaderio::BC_COMPRESS_MODE_BC3 : bc_compress_shaderio::BC_COMPRESS_MODE_BC1,
                                    linearSource, droppedMips);

    dx12::cmdImageBarrier(cmd, result, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
  }
  // ScopeCommandList submitted and queue idle - safe to destroy temp resources
  res.allocator->destroyImage(tempImage);
  res.allocator->destroyBuffer(compBuffer);
  res.uploader->releaseCompletedAllocations();

  // The image holds no blocks when the dispatch could not run; use the CPU path.
  if(!compressed)
  {
    res.allocator->destroyImage(result);
    return cpuCompressBc3Fallback(*this, res, rgbaData, w, h, srgb);
  }
  return result;
}

dx12::Image SceneDx12::gpuCompressBC5WithMipmaps(Resources& res, uint32_t w, uint32_t h, const std::vector<std::vector<uint8_t>>& rgbaMips)
{
  dx12::Image result{};

  // -------- Step 1: validate inputs and ensure the BC compute pipeline is up --------
  if(rgbaMips.empty())
    return result;

  if(!initGpuCompression(res))
  {
    LOGW("GPU BC5 compression unavailable\n");
    return result;
  }

  // -------- Step 2: allocate temp RGBA8 image, final BC5 image, and compression buffer --------
  uint32_t mipLevels       = dx12::mipLevels(w, h);
  bool     allMipsProvided = (rgbaMips.size() >= mipLevels);

  dx12::Image tempImage{};
  {
    D3D12_RESOURCE_DESC1 tempDesc = DEFAULT_D3D12_RESOURCE_DESC1;
    tempDesc.Width                = w;
    tempDesc.Height               = h;
    tempDesc.MipLevels            = UINT16(mipLevels);
    tempDesc.Format               = DXGI_FORMAT_R8G8B8A8_UNORM;
    tempDesc.Flags                = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;  // mip kernel destination
    NVDX12_CHECK(res.allocator->createImage(tempImage, tempDesc));
    dx12::setDebugName(tempImage.image.Get(), "BC5 source RGBA8");
  }

  {
    D3D12_RESOURCE_DESC1 desc = DEFAULT_D3D12_RESOURCE_DESC1;
    desc.Width                = w;
    desc.Height               = h;
    desc.MipLevels            = UINT16(mipLevels);
    desc.Format               = DXGI_FORMAT_BC5_UNORM;
    desc.Flags                = D3D12_RESOURCE_FLAG_NONE;
    NVDX12_CHECK(res.allocator->createImage(result, desc));
    dx12::setDebugName(result.image.Get(), "BC5 texture");
  }

  dx12::Buffer compBuffer{};
  NVDX12_CHECK(res.allocator->createBuffer(compBuffer, bcBlockStreamSize(result)));
  dx12::setDebugName(compBuffer.buffer.Get(), "BC5 block stream");

  bool compressed = false;
  {
    dx12::ScopeCommandList cmd(*res.context);

    // -------- Step 3: upload mip pyramid (pre-built or kernel-generated) --------
    if(allMipsProvided)
    {
      uploadRgbaMipChain(res, tempImage, rgbaMips, mipLevels);
    }
    else
    {
      // Upload mip 0 only, generate remaining mips with the downsample kernel
      NVDX12_CHECK(res.uploader->appendImage(tempImage, rgbaMips[0].size(), rgbaMips[0].data(), D3D12_BARRIER_LAYOUT_SHADER_RESOURCE));
      res.flushUploads();

      cmdGenerateMipChain(cmd, res, tempImage);
    }

    // -------- Step 4: per-mip BC5 compression dispatch + buffer→image copy --------
    compressed = dispatchBcMipChain(cmd, res, tempImage, result, compBuffer, w, h, mipLevels, bc_compress_shaderio::BC_COMPRESS_MODE_BC5);

    dx12::cmdImageBarrier(cmd, result, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
  }

  res.allocator->destroyImage(tempImage);
  res.allocator->destroyBuffer(compBuffer);
  res.uploader->releaseCompletedAllocations();

  // An empty image tells the caller there is no BC5 texture to bind.
  if(!compressed)
  {
    LOGE("gpuCompressBC5WithMipmaps: compression skipped, no BC5 image\n");
    res.allocator->destroyImage(result);
  }
  return result;
}

// ============================================================================
// Displacement texture normalization (mean → 0.5) + mipmap + BC4
// compression on GPU.  The BC4 pass runs on the BC compression pipeline.
// ============================================================================

bool SceneDx12::initNormalizationPipeline(Resources& res)
{
  if(normalizeDispPipeline)
    return true;

  nvutils::ScopedTimer timer("Compiling displacement normalization pipeline");
  // initGpuCompression builds the BC pipeline that the BC4 pass of the
  // displacement chain dispatches through `dispatchBcMipChain`.
  if(!initGpuCompression(res))
    return false;

  // Global root signature: the shader resolves the source image + destination
  // storage image via heap slots pushed through `NormalizeDispPush`, and the
  // reduction sum is reached by address.
  if(!res.rebuildComputePipeline(normalizeDispPipeline, "terrain/normalize_displacement.comp.hlsl"))
  {
    LOGW("Normalize displacement pipeline unavailable\n");
    return false;
  }

  return true;
}

void SceneDx12::deinitNormalizationPipeline(Resources& /*res*/)
{
  normalizeDispPipeline.Reset();
}

// Two-pass compute over the freshly-uploaded R16 source:
//   pass 0 — sum all pixel values into `sumBuffer`,
//   pass 1 — read sum, subtract the offset, write the normalized R8
//            result into `normImage` (which is in UNORDERED_ACCESS layout).
// Caller is responsible for *reaching* this state (zeroing sumBuffer,
// transitioning normImage to UNORDERED_ACCESS, uploading srcImage to
// SHADER_RESOURCE) and for *leaving* it (barrier on normImage before mip
// generation).
//
// Per call we acquire two scratch heap slots (sampled source mip 0, storage
// destination mip 0), share them across both passes, write the sum sink by
// address, and release the slots once the list has executed.
bool SceneDx12::runDisplacementNormalizePasses(dx12::CommandList  cmd,
                                               Resources&         res,
                                               const dx12::Image& srcImage,
                                               const dx12::Image& normImage,
                                               dx12::Buffer&      sumBuffer,
                                               uint32_t           w,
                                               uint32_t           h)
{
  assert(res.resourceHeap != nullptr && "SceneDx12::runDisplacementNormalizePasses requires the descriptor heap.");

  const uint32_t        srcSlot = res.resourceHeap->acquireSlots();
  const dx12::ImageSlot dstSlot = res.resourceHeap->acquireImageSlot();
  if(srcSlot == dx12::kInvalidSlot || !dstSlot.valid())
  {
    LOGE("SceneDx12::runDisplacementNormalizePasses: out of heap image slots\n");
    if(srcSlot != dx12::kInvalidSlot)
      res.resourceHeap->releaseSlots(srcSlot);
    if(dstSlot.valid())
      res.resourceHeap->releaseImageSlot(dstSlot);
    return false;
  }

  // Both passes read the R16 source as a sampled image, fetched by integer
  // coordinate.
  NVDX12_CHECK(res.resourceHeap->writeSampledImageDescriptor(srcSlot, srcImage));
  // Pass 1 writes the normalized R8 value through the UAV of mip 0.
  NVDX12_CHECK(res.resourceHeap->writeImageSlot(dstSlot, normImage));

  res.resourceHeap->cmdBind(cmd);
  cmd->SetPipelineState(normalizeDispPipeline.Get());

  using namespace normalize_displacement_shaderio;
  // One group row per texel row: a 4096^2 map would need 65536 groups in one dimension.
  const uint32_t groupsX = dx12::getGroupCounts(w, NORMALIZE_DISP_WORKGROUP_SIZE);

  auto doPass = [&](uint32_t mode) {
    NormalizeDispPush pc{
        .sumBufferAddress = sumBuffer.address,
        .width            = w,
        .height           = h,
        .mode             = mode,
        .srcImageSlot     = srcSlot,
        .dstImageSlot     = dstSlot.srv,
    };
    res.cmdPushData(cmd, pc);
    cmd->Dispatch(groupsX, h, 1);
  };

  // Pass 0: reduction.  Each group reduces its texels in shared memory, then
  // one thread adds the group sum to sumBuffer[0] with a CAS float add.
  doPass(NORMALIZE_DISP_MODE_REDUCE);

  // Reduction writes → normalize reads on sumBuffer (compute → compute).
  dx12::cmdMemoryBarrier(cmd);

  // Pass 1: normalize.  Reads sumBuffer[0], computes offset, writes the
  // R8 result into mip 0 of normImage.
  doPass(NORMALIZE_DISP_MODE_NORMALIZE);

  res.context->deferSlotRelease(cmd, srcSlot, 1);
  res.context->deferSlotRelease(cmd, dstSlot);
  return true;
}

// Pipeline:
//   1. Init the normalize+BC compute pipelines (early-out on failure).
//   2. Allocate four work resources: R16 src, R8 norm (with full mip
//      chain), a 4-byte sum accumulator, and a BC4 compression scratch
//      buffer.  The R8 image's mip 0 is the live working surface; mips
//      1..N-1 get generated after normalization.
//   3. Upload raw R16 → srcImage, zero `sumBuffer`, transition normImage
//      to UNORDERED_ACCESS.
//   4. `runDisplacementNormalizePasses` performs the reduce+normalize.
//   5. `cmdGenerateMipChain` builds R8 mips 1..N-1 from mip 0.
//   6. `dispatchBcMipChain(mode=BC4)` compresses every R8 mip into the
//      final BC4 image.
dx12::Image SceneDx12::gpuNormalizeDisplacementWithMipmaps(Resources& res, const uint16_t* rawData, uint32_t w, uint32_t h)
{
  dx12::Image result{};

  if(!initNormalizationPipeline(res))
  {
    LOGW("GPU normalization unavailable\n");
    return result;
  }

  const uint32_t mipLevels = dx12::mipLevels(w, h);

  // Allocate work resources.
  dx12::Image srcImage{};
  {
    D3D12_RESOURCE_DESC1 desc = DEFAULT_D3D12_RESOURCE_DESC1;
    desc.Width                = w;
    desc.Height               = h;
    desc.Format               = DXGI_FORMAT_R16_UNORM;
    desc.Flags                = D3D12_RESOURCE_FLAG_NONE;
    NVDX12_CHECK(res.allocator->createImage(srcImage, desc));
    dx12::setDebugName(srcImage.image.Get(), "Displacement source R16");
  }

  dx12::Image normImage{};
  {
    D3D12_RESOURCE_DESC1 desc = DEFAULT_D3D12_RESOURCE_DESC1;
    desc.Width                = w;
    desc.Height               = h;
    desc.MipLevels            = UINT16(mipLevels);
    desc.Format               = DXGI_FORMAT_R8_UNORM;
    desc.Flags                = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;  // normalize pass + mip kernel destination
    NVDX12_CHECK(res.allocator->createImage(normImage, desc));
    dx12::setDebugName(normImage.image.Get(), "Displacement normalized R8");
  }

  dx12::Buffer sumBuffer{};
  NVDX12_CHECK(res.allocator->createBuffer(sumBuffer, sizeof(float)));
  dx12::setDebugName(sumBuffer.buffer.Get(), "Displacement sum");

  {
    D3D12_RESOURCE_DESC1 desc = DEFAULT_D3D12_RESOURCE_DESC1;
    desc.Width                = w;
    desc.Height               = h;
    desc.MipLevels            = UINT16(mipLevels);
    desc.Format               = DXGI_FORMAT_BC4_UNORM;
    desc.Flags                = D3D12_RESOURCE_FLAG_NONE;
    NVDX12_CHECK(res.allocator->createImage(result, desc));
    dx12::setDebugName(result.image.Get(), "Displacement BC4");
  }

  dx12::Buffer compBuffer{};
  NVDX12_CHECK(res.allocator->createBuffer(compBuffer, bcBlockStreamSize(result)));
  dx12::setDebugName(compBuffer.buffer.Get(), "BC4 block stream");

  bool processed = false;
  {
    dx12::ScopeCommandList cmd(*res.context);

    // Upload raw R16 + prep sum buffer / normImage layout.
    NVDX12_CHECK(res.uploader->appendImage(srcImage, size_t(w) * h * 2, rawData, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE));
    res.flushUploads();

    dx12::cmdFillBuffer(cmd, *res.context, sumBuffer, 0, sizeof(float), 0);
    dx12::cmdMemoryBarrier(cmd);
    dx12::cmdImageBarrier(cmd, normImage, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);

    processed = runDisplacementNormalizePasses(cmd, res, srcImage, normImage, sumBuffer, w, h);

    // Compute write → kernel read on normImage mip 0 (then mip generation).
    dx12::cmdMemoryBarrier(cmd);

    cmdGenerateMipChain(cmd, res, normImage);

    // BC4 compression: each R8 mip → BC4 mip in `result`.
    // `cmdGenerateMipChain` already left every mip of normImage in
    // SHADER_RESOURCE, which is exactly what `dispatchBcMipChain` needs
    // for its sampled-image heap descriptor.
    processed = dispatchBcMipChain(cmd, res, normImage, result, compBuffer, w, h, mipLevels, bc_compress_shaderio::BC_COMPRESS_MODE_BC4)
                && processed;

    dx12::cmdImageBarrier(cmd, result, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
  }

  res.allocator->destroyImage(srcImage);
  res.allocator->destroyImage(normImage);
  res.allocator->destroyBuffer(sumBuffer);
  res.allocator->destroyBuffer(compBuffer);
  res.uploader->releaseCompletedAllocations();

  // An empty image tells loadDisplacementTextureNormalized the GPU path failed.
  if(!processed)
    res.allocator->destroyImage(result);
  return result;
}

// ============================================================================
// Scene-wide buffer management: init / deinit, terrain material layout, and
// the one-shot scene `upload` that packs every CPU-side mirror into its GPU
// buffer.  Texture creation/loading lives in scene_dx12_textures.cpp.
// ============================================================================

void SceneDx12::setTerrainMaterialLayout(Resources&                                                 res,
                                         const terrain_shaderio::TerrainMaterialLayout&             layout,
                                         const std::vector<terrain_shaderio::TerrainMaterialEntry>& materialEntries)
{
  res.memoryTracker.removeResource("Terrain material layout");
  res.allocator->destroyBuffer(terrainMaterialLayoutBuffer);

  const size_t headerSize  = sizeof(terrain_shaderio::TerrainMaterialLayout);
  const size_t entriesSize = materialEntries.size() * sizeof(terrain_shaderio::TerrainMaterialEntry);
  const size_t totalSize   = headerSize + entriesSize;

  if(totalSize == 0)
  {
    sceneData.terrainMaterialLayout = 0;
    return;
  }

  NVDX12_CHECK(res.allocator->createBuffer(terrainMaterialLayoutBuffer, totalSize));
  dx12::setDebugName(terrainMaterialLayoutBuffer.buffer.Get(), "Terrain material layout");

  terrain_shaderio::TerrainMaterialLayout header = layout;
  header.materialEntries                         = terrainMaterialLayoutBuffer.address + headerSize;
  header.materialCount                           = static_cast<uint32_t>(materialEntries.size());

  NVDX12_CHECK(res.uploader->appendBuffer(terrainMaterialLayoutBuffer, 0, std::span(&header, 1)));
  if(entriesSize > 0)
    NVDX12_CHECK(res.uploader->appendBuffer(terrainMaterialLayoutBuffer, headerSize, std::span(materialEntries)));

  res.finishUploads();

  res.memoryTracker.addResource("Terrain material layout", {MemoryTracker::eDeviceBuffer, totalSize});

  sceneData.terrainMaterialLayout = terrainMaterialLayoutBuffer.address;
}

void SceneDx12::deinit(Resources& res)
{
  deinitLightGrid(res);
  deinitLightBuffers(res);
  deinitNormalizationPipeline(res);
  deinitGpuCompression(res);

  res.allocator->destroyBuffer(ommBuffer);
  res.allocator->destroyBuffer(geometryBuffer);
  res.allocator->destroyBuffer(materialBuffer);
  res.allocator->destroyBuffer(materialMetadataBuffer);
  res.allocator->destroyBuffer(instanceBuffer);
  res.allocator->destroyBuffer(perInstanceIndexMetadataBuffer);
  res.allocator->destroyBuffer(sceneBuffer);
  res.allocator->destroyBuffer(terrainMaterialLayoutBuffer);
  res.allocator->destroyBuffer(instanceZoneCounters);
  res.allocator->destroyBuffer(zonePerPartition);
  res.allocator->destroyBuffer(zonePartitionInfo);

  // Release per-texture heap slots BEFORE the underlying images are
  // destroyed.  The heap's release is a freelist push, so it doesn't
  // dereference the image — but keeping the order matches every other
  // heap-slot owner in the codebase (g_buffer, terrain_dx12, ...).
  if(res.resourceHeap != nullptr)
  {
    for(uint32_t slot : textureImageSlots)
    {
      if(slot != dx12::kInvalidSlot)
        res.resourceHeap->releaseSlots(slot);
    }
    for(uint32_t slot : textureSamplerSlots)
    {
      if(slot != dx12::kInvalidSlot)
        res.resourceHeap->releaseSamplerDescriptor(slot);
    }
  }
  textureImageSlots.clear();
  textureSamplerSlots.clear();

  for(auto& tex : textures)
  {
    res.allocator->destroyImage(tex);
  }
  *this = {};
}

void SceneDx12::upload(Resources& res, const UploadInfo& info)
{
  res.memoryTracker.removeResource("OMM metadata buffer");
  res.memoryTracker.removeResource("Scene geom addresses");
  res.memoryTracker.removeResource("Scene materials");
  res.memoryTracker.removeResource("Scene material metadata");
  res.memoryTracker.removeResource("Scene instances");
  res.memoryTracker.removeResource("Scene per instance index data");
  res.memoryTracker.removeResource("Scene metadata");
  res.allocator->destroyBuffer(ommBuffer);
  res.allocator->destroyBuffer(geometryBuffer);
  res.allocator->destroyBuffer(materialBuffer);
  res.allocator->destroyBuffer(materialMetadataBuffer);
  res.allocator->destroyBuffer(instanceBuffer);
  res.allocator->destroyBuffer(perInstanceIndexMetadataBuffer);
  res.allocator->destroyBuffer(sceneBuffer);

  res.memoryTracker.removeResource("Scene zone counters");
  res.memoryTracker.removeResource("Scene zone partition info");
  res.memoryTracker.removeResource("Scene zone per partition");
  res.allocator->destroyBuffer(instanceZoneCounters);
  res.allocator->destroyBuffer(zonePerPartition);
  res.allocator->destroyBuffer(zonePartitionInfo);

  if(info.partitionCount > 0)
  {
    NVDX12_CHECK(res.allocator->createBuffer(instanceZoneCounters, scene_shaderio::getTotalZoneCount() * sizeof(uint32_t)));
    dx12::setDebugName(instanceZoneCounters.buffer.Get(), "Scene zone counters");
    NVDX12_CHECK(res.allocator->createBuffer(zonePartitionInfo, scene_shaderio::getTotalZoneCount()
                                                                    * sizeof(scene_shaderio::ZonePartitionInfo)));
    dx12::setDebugName(zonePartitionInfo.buffer.Get(), "Scene zone partition info");
    NVDX12_CHECK(res.allocator->createBuffer(zonePerPartition, info.partitionCount * sizeof(uint32_t)));
    dx12::setDebugName(zonePerPartition.buffer.Get(), "Scene zone per partition");
    res.memoryTracker.addResource("Scene zone counters",
                                  {MemoryTracker::eDeviceBuffer, scene_shaderio::getTotalZoneCount() * sizeof(uint32_t)});
    res.memoryTracker.addResource("Scene zone partition info",
                                  {MemoryTracker::eDeviceBuffer,
                                   scene_shaderio::getTotalZoneCount() * sizeof(scene_shaderio::ZonePartitionInfo)});
    res.memoryTracker.addResource("Scene zone per partition",
                                  {MemoryTracker::eDeviceBuffer, info.partitionCount * sizeof(uint32_t)});
  }
  if(!omms.empty())
  {
    NVDX12_CHECK(res.allocator->createBuffer(ommBuffer, std::span(omms).size_bytes()));
    dx12::setDebugName(ommBuffer.buffer.Get(), "OMM metadata buffer");
    NVDX12_CHECK(res.uploader->appendBuffer(ommBuffer, 0, std::span(omms)));
    res.memoryTracker.addResource("OMM metadata buffer", {MemoryTracker::eDeviceBuffer, res.memoryTracker.getVectorSize(omms),
                                                          MemoryTracker::eCategoryOmm});
  }
  NVDX12_CHECK(res.allocator->createBuffer(geometryBuffer, std::span(geometryAddresses).size_bytes()));
  dx12::setDebugName(geometryBuffer.buffer.Get(), "Scene geom addresses");
  NVDX12_CHECK(res.uploader->appendBuffer(geometryBuffer, 0, std::span(geometryAddresses)));
  res.memoryTracker.addResource("Scene geom addresses",
                                {MemoryTracker::eDeviceBuffer, res.memoryTracker.getVectorSize(geometryAddresses)});

  NVDX12_CHECK(res.allocator->createBuffer(materialBuffer, std::span(materials).size_bytes()));
  dx12::setDebugName(materialBuffer.buffer.Get(), "Scene materials");
  NVDX12_CHECK(res.uploader->appendBuffer(materialBuffer, 0, std::span(materials)));
  res.memoryTracker.addResource("Scene materials", {MemoryTracker::eDeviceBuffer, res.memoryTracker.getVectorSize(materials)});

  assert(materials.size() == materialMetadata.size());

  NVDX12_CHECK(res.allocator->createBuffer(materialMetadataBuffer, std::span(materialMetadata).size_bytes()));
  dx12::setDebugName(materialMetadataBuffer.buffer.Get(), "Scene material metadata");
  NVDX12_CHECK(res.uploader->appendBuffer(materialMetadataBuffer, 0, std::span(materialMetadata)));
  res.memoryTracker.addResource("Scene material metadata",
                                {MemoryTracker::eDeviceBuffer, res.memoryTracker.getVectorSize(materialMetadata)});

  NVDX12_CHECK(res.allocator->createBuffer(instanceBuffer, std::span(instances).size_bytes()));
  dx12::setDebugName(instanceBuffer.buffer.Get(), "Scene instances");
  NVDX12_CHECK(res.uploader->appendBuffer(instanceBuffer, 0, std::span(instances)));
  res.memoryTracker.addResource("Scene instances", {MemoryTracker::eDeviceBuffer, res.memoryTracker.getVectorSize(instances)});

  NVDX12_CHECK(res.allocator->createBuffer(perInstanceIndexMetadataBuffer,
                                           sizeof(scene_shaderio::PerInstanceIndexMetadata) * uniqueInstanceCount));
  dx12::setDebugName(perInstanceIndexMetadataBuffer.buffer.Get(), "Scene per instance index data");
  res.memoryTracker.addResource("Scene per instance index data",
                                {MemoryTracker::eDeviceBuffer, sizeof(scene_shaderio::PerInstanceIndexMetadata) * uniqueInstanceCount});

  sceneData.geometries               = geometryBuffer.address;
  sceneData.materials                = materialBuffer.address;
  sceneData.materialMetadata         = materialMetadataBuffer.address;
  sceneData.materialCount            = uint32_t(materials.size());
  sceneData.instances                = instanceBuffer.address;
  sceneData.perInstanceIndexMetadata = perInstanceIndexMetadataBuffer.address;
  sceneData.perOmmMetadata           = ommBuffer.address;
  sceneData.ommMetadataCount         = uint32_t(omms.size());
  sceneData.windResolution           = info.windResolution;
  sceneData.sceneSize                = info.sceneSize;
  sceneData.airVelocity              = info.airVelocityAddress;
  sceneData.airDustDensity           = info.airDustDensityAddress;
  sceneData.plantDeflection          = info.plantDeflectionAddress;
  sceneData.windLodMagnitude         = info.windLodMagnitudeAddress;

  sceneData.instanceZoneCounters  = instanceZoneCounters.address;
  sceneData.zonePerPartition      = zonePerPartition.address;
  sceneData.zonePartitionInfo     = zonePartitionInfo.address;
  sceneData.terrainMaterialLayout = terrainMaterialLayoutBuffer.address;

  sceneData.ommSparseBlocksBase = info.ommSparseBlocksBase;
  sceneData.ommSparseDataBase   = info.ommSparseDataBase;
  sceneData.ommSparseBlockCount = info.ommSparseBlockCount;
  sceneData.ommSparseDataCount  = info.ommSparseDataCount;

  NVDX12_CHECK(res.allocator->createBuffer(sceneBuffer, sizeof(scene_shaderio::Scene)));
  dx12::setDebugName(sceneBuffer.buffer.Get(), "Scene metadata");
  NVDX12_CHECK(res.uploader->appendBuffer(sceneBuffer, 0, std::span(&sceneData, 1)));
  res.memoryTracker.addResource("Scene metadata", {MemoryTracker::eDeviceBuffer, sizeof(scene_shaderio::Scene)});
  res.finishUploads();
}
