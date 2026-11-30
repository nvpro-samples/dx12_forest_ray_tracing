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

// Helpers shared by the conformance suites (written for the uploader suites):
// a DIRECT queue runner, expected-error scopes, buffers, CPU models of buffer
// and image contents, random block-aligned image regions, and readbacks
// compared byte-exact against the models.

#pragma once

#include "conformance.hpp"

#include <algorithm>
#include <cstring>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <nvdx12/barriers.hpp>
#include <nvdx12/command_pools.hpp>
#include <nvdx12/formats.hpp>
#include <nvdx12/queue.hpp>
#include <nvdx12/staging.hpp>
#include <nvutils/logger.hpp>

namespace uptest {

using nvdx12::ComPtr;

// Silences the logger while a negative test triggers the errors it logs on
// purpose (the harness counts every logged error); keep the scope tight. The
// destructor restores nvutils' default level, which follows DEBUG.
struct ExpectedErrors
{
  ExpectedErrors()
  {
    nvutils::Logger::getInstance().setMinimumLogLevel(nvutils::Logger::LogLevel(nvutils::Logger::eERROR + 1));
  }
  ~ExpectedErrors()
  {
#ifdef DEBUG
    nvutils::Logger::getInstance().setMinimumLogLevel(nvutils::Logger::eDEBUG);
#else
    nvutils::Logger::getInstance().setMinimumLogLevel(nvutils::Logger::eSTATS);
#endif
  }
  ExpectedErrors(const ExpectedErrors&)            = delete;
  ExpectedErrors& operator=(const ExpectedErrors&) = delete;
};

inline void fillRandom(std::mt19937_64& rng, uint8_t* dst, size_t size)
{
  size_t i = 0;
  for(; i + 8 <= size; i += 8)
  {
    const uint64_t v = rng();
    memcpy(dst + i, &v, 8);
  }
  if(i < size)
  {
    const uint64_t v = rng();
    memcpy(dst + i, &v, size - i);
  }
}

inline std::vector<uint8_t> randomBytes(std::mt19937_64& rng, size_t size)
{
  std::vector<uint8_t> data(size);
  fillRandom(rng, data.data(), size);
  return data;
}

inline uint32_t randRange(std::mt19937_64& rng, uint32_t lo, uint32_t hi)  // inclusive
{
  return lo + uint32_t(rng() % (uint64_t(hi) - lo + 1));
}

//--------------------------------------------------------------------------------------------------
// The DIRECT queue (env.directQueue) with command lists of its own.

struct Direct
{
  const TestEnv&              env;
  nvdx12::ManagedCommandPools pools;

  explicit Direct(const TestEnv& e)
      : env(e)
  {
  }
  bool init()
  {
    return SUCCEEDED(pools.init(env.ctx.getDevice(), D3D12_COMMAND_LIST_TYPE_DIRECT,
                                nvdx12::ManagedCommandPools::Mode::SEMAPHORE_STATE, D3D12_COMMAND_LIST_FLAG_NONE, 16));
  }
  void deinit()
  {
    env.directQueue.waitIdle();
    pools.deinit();
  }
  // A recording list for the next submission; `state` receives its fixed state.
  ID3D12GraphicsCommandList7* begin(nvdx12::SemaphoreState& state)
  {
    state                           = env.directQueue.createNextFixedSemaphoreState();
    ID3D12GraphicsCommandList7* cmd = nullptr;
    return pools.acquireCommandBuffer(state, cmd) == S_OK ? cmd : nullptr;
  }
  // Closes and submits `cmd` after GPU waits on `waits`; `wait` blocks until it completed.
  bool submit(ID3D12GraphicsCommandList7*             cmd,
              nvdx12::SemaphoreState&                 state,
              std::span<const nvdx12::SemaphoreState> waits = {},
              bool                                    wait  = true)
  {
    if(!cmd || FAILED(cmd->Close()))
    {
      return false;
    }
    for(const nvdx12::SemaphoreState& w : waits)
    {
      if(w.isValid() && FAILED(env.directQueue.getQueue()->Wait(w.getSemaphore(), w.getTimelineValue())))
      {
        return false;
      }
    }
    env.directQueue.submit(cmd, state);
    return !wait || state.wait(~0ull) == S_OK;
  }
};

inline void copyToCopyBarrier(ID3D12GraphicsCommandList7* cmd)
{
  nvdx12::cmdMemoryBarrier(cmd, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST,
                           D3D12_BARRIER_ACCESS_COPY_SOURCE);
}

inline bool createBuffer(const TestEnv& env, nvdx12::Buffer& buffer, uint64_t size, nvdx12::MemoryUsage usage = nvdx12::MemoryUsage::eDevice)
{
  return SUCCEEDED(env.alloc.createBuffer(buffer, size, D3D12_RESOURCE_FLAG_NONE, usage));
}

inline bool createImage(const TestEnv&           env,
                        nvdx12::Image&           image,
                        D3D12_RESOURCE_DIMENSION dimension,
                        DXGI_FORMAT              format,
                        uint32_t                 width,
                        uint32_t                 height,
                        uint32_t                 depthOrLayers,
                        uint32_t                 mips,  // 0: full chain
                        D3D12_BARRIER_LAYOUT     initialLayout = D3D12_BARRIER_LAYOUT_UNDEFINED)
{
  D3D12_RESOURCE_DESC1 desc{};
  desc.Dimension        = dimension;
  desc.Width            = width;
  desc.Height           = height;
  desc.DepthOrArraySize = uint16_t(depthOrLayers);
  desc.MipLevels        = uint16_t(mips);
  desc.Format           = format;
  desc.SampleDesc.Count = 1;
  desc.Layout           = D3D12_TEXTURE_LAYOUT_UNKNOWN;
  return SUCCEEDED(env.alloc.createImage(image, desc, initialLayout));
}

//--------------------------------------------------------------------------------------------------
// CPU model of an image: every subresource tightly packed (rows of blocks, then slices).

struct SubModel
{
  uint32_t             blocksX{}, blocksY{}, depth{};
  uint32_t             width{}, height{};  // texels of the mip
  uint64_t             rowSize{};
  std::vector<uint8_t> data;
  std::vector<uint8_t> written;  // 1 per byte of `data` that an upload defined
};

struct ImageModel
{
  nvdx12::Image*          image{};
  nvdx12::FormatBlockInfo block{};
  std::vector<SubModel>   subs;  // image->subresourceIndex(mip, layer)

  void init(nvdx12::Image& img)
  {
    image = &img;
    block = nvdx12::formatBlockInfo(img.format);
    subs.assign(size_t(img.mipLevels) * img.arrayLayers, {});
    for(uint32_t layer = 0; layer < img.arrayLayers; layer++)
    {
      for(uint32_t mip = 0; mip < img.mipLevels; mip++)
      {
        const nvdx12::Extent3D e = mipExtent(mip);
        SubModel&              s = subs[img.subresourceIndex(mip, layer)];
        s.width                  = e.width;
        s.height                 = e.height;
        s.blocksX                = (e.width + block.width - 1) / block.width;
        s.blocksY                = (e.height + block.height - 1) / block.height;
        s.depth                  = e.depth;
        s.rowSize                = uint64_t(s.blocksX) * block.bytes;
        s.data.assign(s.rowSize * s.blocksY * s.depth, 0);
        s.written.assign(s.data.size(), 0);
      }
    }
  }
  nvdx12::Extent3D mipExtent(uint32_t mip) const
  {
    const bool is3D = image->dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    return {std::max(1u, image->extent.width >> mip), std::max(1u, image->extent.height >> mip),
            is3D ? std::max(1u, image->extent.depth >> mip) : 1u};
  }
  SubModel&       sub(uint32_t mip, uint32_t layer) { return subs[image->subresourceIndex(mip, layer)]; }
  const SubModel& sub(uint32_t mip, uint32_t layer) const { return subs[image->subresourceIndex(mip, layer)]; }

  // tightly packed bytes of one layer of a region
  uint64_t regionSize(const nvdx12::Extent3D& extent) const
  {
    return uint64_t((extent.width + block.width - 1) / block.width) * block.bytes
           * ((extent.height + block.height - 1) / block.height) * extent.depth;
  }
  // writes one layer of tightly packed region data
  void write(uint32_t mip, uint32_t layer, const nvdx12::Offset3D& offset, const nvdx12::Extent3D& extent, const uint8_t* tight)
  {
    SubModel&      s       = sub(mip, layer);
    const uint32_t bx      = uint32_t(offset.x) / block.width;
    const uint32_t by      = uint32_t(offset.y) / block.height;
    const uint32_t bw      = (extent.width + block.width - 1) / block.width;
    const uint32_t bh      = (extent.height + block.height - 1) / block.height;
    const uint64_t rowSize = uint64_t(bw) * block.bytes;
    for(uint32_t z = 0; z < extent.depth; z++)
    {
      for(uint32_t y = 0; y < bh; y++)
      {
        const uint64_t at = (uint64_t(offset.z + z) * s.blocksY + by + y) * s.rowSize + uint64_t(bx) * block.bytes;
        memcpy(s.data.data() + at, tight + (uint64_t(z) * bh + y) * rowSize, rowSize);
        memset(s.written.data() + at, 1, rowSize);
      }
    }
  }
  // full extent of a mip, in texels
  nvdx12::Extent3D fullExtent(uint32_t mip) const { return mipExtent(mip); }

  // A random block-aligned region of mip `mip`; the extent either covers
  // whole blocks or, at the right / bottom edge of the mip, stops at the
  // mip's texel size.
  void randomRegion(std::mt19937_64& rng, uint32_t mip, nvdx12::Offset3D& offset, nvdx12::Extent3D& extent, uint32_t maxBlocks = 64) const
  {
    const SubModel& s  = subs[image->subresourceIndex(mip, 0)];
    const uint32_t  bx = randRange(rng, 0, s.blocksX - 1);
    const uint32_t  by = randRange(rng, 0, s.blocksY - 1);
    const uint32_t  z  = randRange(rng, 0, s.depth - 1);
    const uint32_t  bw = randRange(rng, 1, std::min(maxBlocks, s.blocksX - bx));
    const uint32_t  bh = randRange(rng, 1, std::min(maxBlocks, s.blocksY - by));
    const uint32_t  d  = randRange(rng, 1, std::min(4u, s.depth - z));
    offset             = {int32_t(bx * block.width), int32_t(by * block.height), int32_t(z)};
    extent             = {bw * block.width, bh * block.height, d};
    const bool clip    = (rng() & 1) != 0;
    if(clip && offset.x + extent.width > s.width)
    {
      extent.width = s.width - offset.x;
    }
    if(clip && offset.y + extent.height > s.height)
    {
      extent.height = s.height - offset.y;
    }
  }
};

// Block box of a region, for overlap tests within a batch.
struct BlockBox
{
  uint32_t sub{};
  uint32_t x0{}, y0{}, z0{}, x1{}, y1{}, z1{};
  bool     overlaps(const BlockBox& o) const
  {
    return sub == o.sub && x0 < o.x1 && o.x0 < x1 && y0 < o.y1 && o.y0 < y1 && z0 < o.z1 && o.z0 < z1;
  }
};

inline BlockBox blockBox(const ImageModel& m, uint32_t mip, uint32_t layer, const nvdx12::Offset3D& offset, const nvdx12::Extent3D& extent)
{
  BlockBox b;
  b.sub = m.image->subresourceIndex(mip, layer);
  b.x0  = uint32_t(offset.x) / m.block.width;
  b.y0  = uint32_t(offset.y) / m.block.height;
  b.z0  = uint32_t(offset.z);
  b.x1  = b.x0 + (extent.width + m.block.width - 1) / m.block.width;
  b.y1  = b.y0 + (extent.height + m.block.height - 1) / m.block.height;
  b.z1  = b.z0 + extent.depth;
  return b;
}

//--------------------------------------------------------------------------------------------------
// Readbacks

struct SubCheck
{
  uint32_t                     mip{};
  uint32_t                     layer{};
  nvdx12::SubresourceFootprint footprint;
};

inline uint64_t alignUp(uint64_t v, uint64_t a)
{
  return (v + a - 1) & ~(a - 1);
}

// Bytes a readback of every subresource of `image` needs.
inline uint64_t imageReadbackSize(const nvdx12::Image& image)
{
  uint64_t size = 0;
  for(uint32_t layer = 0; layer < image.arrayLayers; layer++)
  {
    for(uint32_t mip = 0; mip < image.mipLevels; mip++)
    {
      size = alignUp(size, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
      size += nvdx12::imageSubresourceFootprint(image, mip, layer, size).totalBytes;
    }
  }
  return alignUp(size, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
}

// Transitions `image` to COPY_SOURCE and copies every subresource into
// `readback` from `baseOffset` on. Returns the bytes used.
inline uint64_t recordImageReadback(ID3D12GraphicsCommandList7* cmd,
                                    nvdx12::Image&              image,
                                    const nvdx12::Buffer&       readback,
                                    uint64_t                    baseOffset,
                                    std::vector<SubCheck>&      checks)
{
  nvdx12::cmdImageBarrier(cmd, image, D3D12_BARRIER_LAYOUT_COPY_SOURCE);
  checks.clear();
  uint64_t offset = baseOffset;
  for(uint32_t layer = 0; layer < image.arrayLayers; layer++)
  {
    for(uint32_t mip = 0; mip < image.mipLevels; mip++)
    {
      offset = alignUp(offset, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
      SubCheck                    check{mip, layer, nvdx12::imageSubresourceFootprint(image, mip, layer, offset)};
      D3D12_TEXTURE_COPY_LOCATION dst{};
      dst.pResource       = readback.buffer.Get();
      dst.Type            = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
      dst.PlacedFootprint = check.footprint.footprint;
      D3D12_TEXTURE_COPY_LOCATION src{};
      src.pResource        = image.image.Get();
      src.Type             = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
      src.SubresourceIndex = image.subresourceIndex(mip, layer);
      cmd->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
      offset += check.footprint.totalBytes;
      checks.push_back(check);
    }
  }
  return offset - baseOffset;
}

// Compares a readback against the model (the bytes uploads defined); hashes
// those bytes of the readback into `hash`.
inline bool compareImageReadback(const nvdx12::Buffer&        readback,
                                 const ImageModel&            model,
                                 const std::vector<SubCheck>& checks,
                                 uint64_t*                    hash = nullptr)
{
  bool ok = true;
  for(const SubCheck& check : checks)
  {
    const SubModel&                           s  = model.sub(check.mip, check.layer);
    const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& fp = check.footprint.footprint;
    if(check.footprint.rowSizeInBytes != s.rowSize || check.footprint.rowCount != s.blocksY || fp.Footprint.Depth != s.depth)
    {
      return false;
    }
    for(uint32_t z = 0; z < s.depth; z++)
    {
      for(uint32_t row = 0; row < s.blocksY; row++)
      {
        const uint8_t* texels = readback.mapping + fp.Offset + (uint64_t(z) * s.blocksY + row) * fp.Footprint.RowPitch;
        const uint64_t at     = (uint64_t(z) * s.blocksY + row) * s.rowSize;
        const uint8_t* expect = s.data.data() + at;
        const uint8_t* mask   = s.written.data() + at;
        if(std::all_of(mask, mask + s.rowSize, [](uint8_t m) { return m != 0; }))
        {
          ok = ok && memcmp(texels, expect, s.rowSize) == 0;
          if(hash)
          {
            *hash = hashBytes(texels, s.rowSize, *hash);
          }
          continue;
        }
        for(uint64_t i = 0; i < s.rowSize; i++)
        {
          if(mask[i])
          {
            ok = ok && texels[i] == expect[i];
            if(hash)
            {
              *hash = hashBytes(texels + i, 1, *hash);
            }
          }
        }
      }
    }
  }
  return ok;
}

// Copies `size` bytes of `src` into `readback` at `dstOffset`.
inline void recordBufferReadback(ID3D12GraphicsCommandList7* cmd,
                                 const nvdx12::Buffer&       src,
                                 uint64_t                    srcOffset,
                                 const nvdx12::Buffer&       readback,
                                 uint64_t                    dstOffset,
                                 uint64_t                    size)
{
  cmd->CopyBufferRegion(readback.buffer.Get(), dstOffset, src.buffer.Get(), srcOffset, size);
}

// Image formats exercised by the uploader suites.
struct ImageSpec
{
  const char*              name;
  D3D12_RESOURCE_DIMENSION dimension;
  DXGI_FORMAT              format;
  uint32_t                 width, height, depthOrLayers;
};

inline std::span<const ImageSpec> imageSpecs()
{
  static const ImageSpec specs[] = {
      {"rgba8_2d_array", D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 45, 27, 3},
      {"r8_2d", D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8_UNORM, 37, 23, 1},
      {"rgba16f_2d_array", D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R16G16B16A16_FLOAT, 33, 64, 2},
      {"r32_uint_2d", D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R32_UINT, 70, 3, 1},
      {"bc1_2d_array", D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_BC1_UNORM, 20, 12, 3},
      {"bc7_2d", D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_BC7_UNORM, 36, 28, 1},
      {"bc1_16_2d", D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_BC1_UNORM_SRGB, 16, 16, 1},  // 2x2 and 1x1 mips
      {"rgba8_3d", D3D12_RESOURCE_DIMENSION_TEXTURE3D, DXGI_FORMAT_R8G8B8A8_UNORM, 19, 11, 7},
      {"r16_3d", D3D12_RESOURCE_DIMENSION_TEXTURE3D, DXGI_FORMAT_R16_UNORM, 9, 17, 5},
  };
  return specs;
}

}  // namespace uptest
