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

// Texture loading and registration methods of `SceneDx12`:
//   - `compressTexture`                   — multi-threaded CPU BC1/BC3 fallback
//   - `loadTexture` / `prefetchTextureFiles` — stb_image-driven load (optionally decoded
//                                           ahead on worker threads) + GPU/CPU BC + mip pyramid
//   - `loadDisplacementTextureNormalized` — R16 → normalize → BC4 GPU pipeline
//   - `loadTextureFromMemory`             — same as loadTexture but for embedded GLTF images
//   - `findCachedTexture` / `loadDecodedTexture` — the cache lookup and the GPU half
//                                           shared by the two loaders above
//   - `findTextureWithSameFile`           — loadTexture's lookup of the same file under another path
//   - `registerLoadedTexture` / `appendTextureSlots` — sampler, `textures` entry, heap slots
//
// The BC compression / displacement normalization compute pipelines themselves
// (`initGpuCompression`, `dispatchBcMipChain`, `gpuCompressBC1or3WithMipmaps`,
// `gpuCompressBC5WithMipmaps`, `gpuNormalizeDisplacementWithMipmaps`) live in
// `scene_dx12.cpp` because terrain/forest code paths drive them directly.
//
// This TU is the single instantiation site for `stb_image` and `stb_dxt`;
// the corresponding `STB_*_IMPLEMENTATION` defines below MUST stay here.

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <exception>
#include <fstream>
#include <mutex>
#include <thread>
#include <stdexcept>

#define STB_IMAGE_IMPLEMENTATION
#define STB_DXT_IMPLEMENTATION
#include <stb/stb_image.h>
#include <stb/stb_dxt.h>

#include "scene_dx12.hpp"
#include "resources.hpp"
#include "worker_threads.hpp"

// Worker for compressTexture's CPU thread pool: writes the BC1/BC3
// blocks for [startBlock, endBlock) into `compressed`. Each thread keeps
// its own 4x4 RGBA scratch (`blockData`), which MUST stay thread-local.
//
// Edge blocks past w/h are sample-clamped so non-multiple-of-4 textures
// still produce valid blocks.
static void compressBcBlockRange(uint32_t       startBlock,
                                 uint32_t       endBlock,
                                 const uint8_t* data,
                                 uint32_t       w,
                                 uint32_t       h,
                                 uint32_t       comp,
                                 uint32_t       blockSize,
                                 uint32_t       blocksX,
                                 size_t         bytesPerBlock,
                                 bool           hasAlpha,
                                 uint8_t*       compressed)
{
  std::vector<uint8_t> blockData(blockSize * blockSize * 4);  // thread-local 4x4 RGBA scratch

  for(uint32_t blockIdx = startBlock; blockIdx < endBlock; blockIdx++)
  {
    uint32_t bx = blockIdx % blocksX;
    uint32_t by = blockIdx / blocksX;

    for(uint32_t y = 0; y < blockSize; y++)
    {
      for(uint32_t x = 0; x < blockSize; x++)
      {
        uint32_t srcX   = std::min(bx * blockSize + x, w - 1);
        uint32_t srcY   = std::min(by * blockSize + y, h - 1);
        uint32_t dstIdx = (y * blockSize + x) * 4;
        uint32_t srcIdx = (srcY * w + srcX) * comp;

        blockData[dstIdx + 0] = data[srcIdx + 0];
        blockData[dstIdx + 1] = comp > 1 ? data[srcIdx + 1] : data[srcIdx + 0];
        blockData[dstIdx + 2] = comp > 2 ? data[srcIdx + 2] : data[srcIdx + 0];
        blockData[dstIdx + 3] = comp > 3 ? data[srcIdx + 3] : 255;
      }
    }

    size_t blockOffset = blockIdx * bytesPerBlock;
    stb_compress_dxt_block(&compressed[blockOffset], blockData.data(), hasAlpha ? 1 : 0, STB_DXT_NORMAL);
  }
}

// Anisotropic filtering for every material sampler.
//
// The material path samples through SampleGrad with ray-cone gradients, and
// isotropic filtering picks the mip from the *longer* gradient axis.  Looking
// across a ground plane that axis is enormous while the perpendicular one is
// tiny, so a tiled detail texture collapses to a flat wash a few meters out
// even though it is pin-sharp underfoot -- detail present in the asset, gone
// in the render.  Anisotropy is what lets the two axes filter separately.
//
// Every D3D12 device supports 16x anisotropy, so the limit is a constant.
static constexpr float kMaterialMaxAnisotropy = 16.0f;

// Material textures are clamped to mip 5: the plant texture atlases pad
// their entries by 32 px, which survives five 2x reductions; coarser mips
// would bleed neighboring atlas entries together.
static constexpr float kMaterialAtlasMaxMipLod = 5.0f;

// Linear, anisotropic, wrap-addressed material sampler.  Mipmapped textures
// filter between levels up to the atlas guard-band clamp, or over the whole
// chain with `fullMipChain`; single-level textures clamp the LOD at 0.
static D3D12_SAMPLER_DESC makeMaterialSamplerDesc(const dx12::Image& image, bool mipmapped, bool fullMipChain)
{
  const uint32_t mipLevels = image.mipLevels == 0 ? 1u : image.mipLevels;
  const float    lastMip   = static_cast<float>(mipLevels - 1u);
  const float    maxLod    = mipmapped ? (fullMipChain ? lastMip : std::min(kMaterialAtlasMaxMipLod, lastMip)) : 0.0f;
  return dx12::makeSamplerDesc(D3D12_FILTER_ANISOTROPIC, D3D12_TEXTURE_ADDRESS_MODE_WRAP, maxLod, kMaterialMaxAnisotropy);
}

std::vector<uint8_t> SceneDx12::compressTexture(const uint8_t* data, uint32_t w, uint32_t h, uint32_t comp, DXGI_FORMAT& outFormat, bool srgb)
{
  // BC compression works on 4x4 blocks
  const uint32_t blockSize   = 4;
  const uint32_t blocksX     = (w + blockSize - 1) / blockSize;
  const uint32_t blocksY     = (h + blockSize - 1) / blockSize;
  const uint32_t totalBlocks = blocksX * blocksY;

  bool         hasAlpha       = (comp == 4);
  const size_t bytesPerBlock  = hasAlpha ? 16 : 8;  // BC3/DXT5 = 16 bytes, BC1/DXT1 = 8 bytes
  const size_t compressedSize = totalBlocks * bytesPerBlock;

  std::vector<uint8_t> compressed(compressedSize);
  outFormat = hasAlpha ? (srgb ? DXGI_FORMAT_BC3_UNORM_SRGB : DXGI_FORMAT_BC3_UNORM) :
                         (srgb ? DXGI_FORMAT_BC1_UNORM_SRGB : DXGI_FORMAT_BC1_UNORM);

  uint32_t numThreads = std::max(1u, std::thread::hardware_concurrency());
  if(totalBlocks < numThreads * 4)
  {
    numThreads = std::max(1u, totalBlocks / 4);
  }

  std::vector<std::thread> threads;
  threads.reserve(numThreads);
  scene::WorkerExceptions errors;

  uint32_t blocksPerThread = totalBlocks / numThreads;
  uint32_t remainingBlocks = totalBlocks % numThreads;

  {
    scene::JoinThreadsOnExit joinGuard(threads);
    uint32_t                 startBlock = 0;
    for(uint32_t i = 0; i < numThreads; i++)
    {
      uint32_t blocksForThisThread = blocksPerThread + (i < remainingBlocks ? 1 : 0);
      uint32_t endBlock            = startBlock + blocksForThisThread;

      if(blocksForThisThread > 0)
      {
        threads.emplace_back([&errors, startBlock, endBlock, data, w, h, comp, blockSize, blocksX, bytesPerBlock,
                              hasAlpha, out = compressed.data()]() {
          errors.run([&]() {
            compressBcBlockRange(startBlock, endBlock, data, w, h, comp, blockSize, blocksX, bytesPerBlock, hasAlpha, out);
          });
        });
      }

      startBlock = endBlock;
    }
  }
  errors.rethrowFirst();

  return compressed;
}

namespace {

// Pad a tightly-packed 3-channel RGB buffer into a 4-channel RGBA buffer
// so the result can be uploaded as DXGI_FORMAT_R8G8B8A8_*.  Alpha is filled
// with 0xFF.  `outRgba` is resized to 4*w*h bytes.
void expandRgbToRgba(const unsigned char* rgb, int32_t w, int32_t h, std::vector<uint8_t>& outRgba)
{
  outRgba.assign(size_t(4) * w * h, 255);
  for(int32_t y = 0; y < h; ++y)
  {
    for(int32_t x = 0; x < w; ++x)
    {
      const size_t texel   = size_t(x) + size_t(y) * size_t(w);
      const size_t srcIdx  = texel * 3;
      const size_t dstIdx  = texel * 4;
      outRgba[dstIdx + 0]  = rgb[srcIdx + 0];
      outRgba[dstIdx + 1]  = rgb[srcIdx + 1];
      outRgba[dstIdx + 2]  = rgb[srcIdx + 2];
    }
  }
}

// RGB sources are padded to RGBA before this is consulted, so three
// channels resolve to the four-channel format.
DXGI_FORMAT selectUncompressedTextureFormat(int32_t comp, bool srgb)
{
  switch(comp)
  {
    case 1:
      return DXGI_FORMAT_R8_UNORM;
    case 2:
      return DXGI_FORMAT_R8G8_UNORM;
    default:
      return srgb ? DXGI_FORMAT_R8G8B8A8_UNORM_SRGB : DXGI_FORMAT_R8G8B8A8_UNORM;
  }
}

// Memory-tracker estimate for a freshly-loaded texture.  BC-compressed
// 3+-channel textures are sized from their 4x4 block payload, everything
// else from raw w*h*comp.  The 4/3 factor approximates the mip chain
// (geometric series sum 1 + 1/4 + 1/16 + ... -> 4/3).
size_t computeLoadedTextureMemoryBytes(uint32_t w, uint32_t h, uint32_t comp, bool useCompression, bool generateMipmaps)
{
  size_t memorySize = size_t(w) * h * comp;
  if(useCompression && comp >= 3)
  {
    const bool     hasAlpha      = (comp == 4);
    const uint32_t bytesPerBlock = hasAlpha ? 16 : 8;
    const uint32_t bx            = (w + 3) / 4;
    const uint32_t by            = (h + 3) / 4;
    memorySize                   = size_t(bx) * by * bytesPerBlock * 4 / 3;
  }
  else if(generateMipmaps)
  {
    memorySize = memorySize * 4 / 3;
  }
  return memorySize;
}

// True when every texel of the RGBA8 image has an alpha of 255.
bool isAlphaOpaque(const unsigned char* rgba, int32_t w, int32_t h)
{
  const size_t texelCount = size_t(w) * size_t(h);
  for(size_t i = 0; i < texelCount; ++i)
  {
    if(rgba[i * 4 + 3] != 255)
      return false;
  }
  return true;
}

// True when two files of the same size hold the same bytes. Reads both in
// chunks, so neither file is held in memory whole.
bool filesHaveSameBytes(const std::filesystem::path& a, const std::filesystem::path& b)
{
  std::ifstream fileA(a, std::ios::binary);
  std::ifstream fileB(b, std::ios::binary);
  if(!fileA || !fileB)
    return false;
  std::vector<char> chunkA(size_t(1) << 20);
  std::vector<char> chunkB(chunkA.size());
  for(;;)
  {
    fileA.read(chunkA.data(), std::streamsize(chunkA.size()));
    fileB.read(chunkB.data(), std::streamsize(chunkB.size()));
    const std::streamsize readA = fileA.gcount();
    if(readA != fileB.gcount() || std::memcmp(chunkA.data(), chunkB.data(), size_t(readA)) != 0)
      return false;
    if(readA < std::streamsize(chunkA.size()))
      return true;
  }
}

}  // namespace

dx12::Image SceneDx12::loadTextureGpuCompressedImpl(Resources&           res,
                                                    const unsigned char* data,
                                                    int32_t              w,
                                                    int32_t              h,
                                                    int32_t&             comp,
                                                    bool                 srgb,
                                                    bool                 alphaWeightedColorMips,
                                                    uint32_t             maxSize)
{
  // BC1 decodes alpha as 1, at half the size of BC3.
  if(comp == 4 && isAlphaOpaque(data, w, h))
  {
    comp = 3;
    return gpuCompressBC1or3WithMipmaps(res, data, w, h, 3, srgb, alphaWeightedColorMips, maxSize);
  }

  std::vector<uint8_t> paddedRgba;
  if(comp == 3)
  {
    expandRgbToRgba(data, w, h, paddedRgba);
  }

  const uint8_t* rgbaPtr = (comp == 3) ? paddedRgba.data() : reinterpret_cast<const uint8_t*>(data);
  return gpuCompressBC1or3WithMipmaps(res, rgbaPtr, w, h, comp, srgb, alphaWeightedColorMips, maxSize);
}

dx12::Image SceneDx12::loadTextureUncompressedImpl(Resources&           res,
                                                   const unsigned char* data,
                                                   int32_t              w,
                                                   int32_t              h,
                                                   int32_t&             comp,
                                                   bool                 srgb,
                                                   bool                 generateMipmaps,
                                                   bool                 alphaWeightedColorMips)
{
  dx12::ScopeCommandList cmd(*res.context);

  std::vector<uint8_t> paddedRgba;
  dx12::Image          image{};
  D3D12_RESOURCE_DESC1 imageDesc = DEFAULT_D3D12_RESOURCE_DESC1;
  imageDesc.Width                = uint32_t(w);
  imageDesc.Height               = uint32_t(h);
  imageDesc.MipLevels            = UINT16(generateMipmaps ? dx12::mipLevels(uint32_t(w), uint32_t(h)) : 1u);

  // The alpha-weighted chain only applies to a genuine RGBA source.
  const bool useAlphaWeighted = generateMipmaps && alphaWeightedColorMips && srgb && comp == 4 && imageDesc.MipLevels > 1;

  const uint8_t* texels = data;
  if(comp == 3)
  {
    imageDesc.Format = srgb ? DXGI_FORMAT_R8G8B8A8_UNORM_SRGB : DXGI_FORMAT_R8G8B8A8_UNORM;
    expandRgbToRgba(data, w, h, paddedRgba);
    texels = paddedRgba.data();
    comp   = 4;  // RGB padded to RGBA -- caller's `comp` now reflects the on-GPU channel count.
  }
  else
  {
    imageDesc.Format = selectUncompressedTextureFormat(comp, srgb);
  }

  // The downsample kernel writes through a UAV, which sRGB formats do not
  // allow: those get a CPU-built chain and no UAV flag; UNORM formats get
  // the flag and the kernel.
  const bool srgbFormat = (imageDesc.Format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
  const bool cpuMips    = generateMipmaps && imageDesc.MipLevels > 1 && (useAlphaWeighted || srgbFormat);
  imageDesc.Flags = (generateMipmaps && !cpuMips) ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;

  NVDX12_CHECK(res.allocator->createImage(image, imageDesc));
  dx12::setDebugName(image.image.Get(), "Texture");

  if(cpuMips)
  {
    std::vector<std::vector<uint8_t>> mips =
        useAlphaWeighted ? generateAlphaWeightedColorMipChain(texels, uint32_t(w), uint32_t(h), imageDesc.MipLevels, srgb) :
                           generateBoxFilterMipChain(texels, uint32_t(w), uint32_t(h), imageDesc.MipLevels, srgb);
    uploadRgbaMipChain(res, image, mips, imageDesc.MipLevels);
  }
  else
  {
    NVDX12_CHECK(res.uploader->appendImage(image, size_t(comp) * w * h, texels, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE));
    res.flushUploads();

    if(generateMipmaps)
    {
      cmdGenerateMipChain(cmd, res, image);
    }
  }

  return image;
}

void SceneDx12::registerLoadedTexture(Resources& res, dx12::Image& image, bool mipmapped, size_t memoryBytes, bool fullMipChain)
{
  const D3D12_SAMPLER_DESC samplerDesc = makeMaterialSamplerDesc(image, mipmapped, fullMipChain);

  textures.push_back(image);
  appendTextureSlots(res, image, samplerDesc);

  res.memoryTracker.addResource("Textures", {MemoryTracker::eDeviceImage, memoryBytes});
}

int32_t SceneDx12::findCachedTexture(const std::string& key, const char* keyKind, bool srgb, bool alphaWeightedColorMips, uint32_t maxSize) const
{
  const auto it = textureNameToIndex.find(key);
  if(it == textureNameToIndex.end())
    return -1;

  // Dedup is by `key` only, so whoever loaded this file first fixed its
  // format for everyone. A file pulled in as both a color map and a data
  // map (normal / ORM / mask) therefore samples wrong for one of the two:
  // an sRGB albedo handed back as UNORM comes out roughly 3.5x too bright
  // and washed out. Nothing here can repair it after the upload, so report
  // it rather than let it show up as a mystery in the render.
  const auto srgbIt = textureNameToSrgb.find(key);
  if(srgbIt != textureNameToSrgb.end() && srgbIt->second != srgb)
  {
    LOGW(
        "Texture '%s' was uploaded as %s but is now requested as %s; the cache is keyed on %s "
        "alone, so both users get the %s image and one of them samples wrong.\n",
        key.c_str(), srgbIt->second ? "sRGB" : "UNORM", srgb ? "sRGB" : "UNORM", keyKind, srgbIt->second ? "sRGB" : "UNORM");
  }
  const auto alphaMipIt = textureNameToAlphaWeightedColorMips.find(key);
  if(alphaMipIt != textureNameToAlphaWeightedColorMips.end() && alphaMipIt->second != alphaWeightedColorMips)
  {
    LOGW(
        "Texture '%s' was uploaded with alpha-weighted color mips %s but is now requested with them %s; "
        "the cache is keyed on %s alone, so both users get the first mip policy.\n",
        key.c_str(), alphaMipIt->second ? "enabled" : "disabled", alphaWeightedColorMips ? "enabled" : "disabled", keyKind);
  }
  const auto maxSizeIt = textureNameToMaxSize.find(key);
  if(maxSizeIt != textureNameToMaxSize.end() && maxSizeIt->second != maxSize)
  {
    LOGW(
        "Texture '%s' was uploaded with a size limit of %u but is now requested with %u (0: none); the cache is keyed "
        "on %s alone, so both users get the first size.\n",
        key.c_str(), maxSizeIt->second, maxSize, keyKind);
  }
  return int32_t(it->second);
}

int32_t SceneDx12::findTextureWithSameFile(const std::filesystem::path& filepath, bool srgb, bool alphaWeightedColorMips, uint32_t maxSize) const
{
  std::error_code ec;
  const uintmax_t size = std::filesystem::file_size(filepath, ec);
  const auto      it   = ec ? uploadedTextureFilesBySize.end() : uploadedTextureFilesBySize.find(size);
  if(it == uploadedTextureFilesBySize.end())
    return -1;
  for(const UploadedTextureFile& file : it->second)
  {
    if(file.srgb == srgb && file.alphaWeightedColorMips == alphaWeightedColorMips && file.maxSize == maxSize
       && filesHaveSameBytes(file.path, filepath))
      return int32_t(file.textureIndex);
  }
  return -1;
}

int32_t SceneDx12::loadDecodedTexture(Resources&           res,
                                      const std::string&   key,
                                      const unsigned char* data,
                                      int32_t              w,
                                      int32_t              h,
                                      int32_t              comp,
                                      bool                 useCompression,
                                      bool                 srgb,
                                      bool                 alphaWeightedColorMips,
                                      uint32_t             maxSize)
{
  const bool generateMipmaps = true;

  // Past the device limit the image creation would be fatal; the material
  // renders with its factors instead.
  if(uint32_t(w) > D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION || uint32_t(h) > D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION)
  {
    LOGW("Texture '%s' is %dx%d, larger than the %u texel texture limit; skipped\n", key.c_str(), w, h,
         uint32_t(D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION));
    return -1;
  }

  // A gray or gray+alpha color texture would upload as R8 / R8G8 UNORM: it
  // would sample as (g, 0, 0) and skip the sRGB decode. Expand it to RGBA.
  std::vector<uint8_t> grayExpanded;
  if(srgb && comp < 3)
  {
    const size_t texelCount = size_t(w) * size_t(h);
    grayExpanded.resize(texelCount * 4);
    for(size_t i = 0; i < texelCount; ++i)
    {
      const uint8_t gray      = data[i * comp];
      grayExpanded[i * 4 + 0] = gray;
      grayExpanded[i * 4 + 1] = gray;
      grayExpanded[i * 4 + 2] = gray;
      grayExpanded[i * 4 + 3] = comp == 2 ? data[i * comp + 1] : uint8_t(255);
    }
    data = grayExpanded.data();
    comp = 4;
  }

  // Both helpers copy `data` (and any RGB->RGBA scratch they allocate) into
  // staging and finish their uploads before returning.
  dx12::Image image{};
  uint32_t    droppedMips = 0;
  if(useCompression && comp >= 3)
  {
    image       = loadTextureGpuCompressedImpl(res, data, w, h, comp, srgb, alphaWeightedColorMips, maxSize);
    droppedMips = mipsAboveSize(uint32_t(w), uint32_t(h), maxSize);
  }
  else
  {
    image = loadTextureUncompressedImpl(res, data, w, h, comp, srgb, generateMipmaps, alphaWeightedColorMips);
  }

  res.uploader->releaseCompletedAllocations();

  if(!image)
  {
    LOGW("Texture '%s': image creation failed\n", key.c_str());
    return -1;
  }

  registerLoadedTexture(res, image, generateMipmaps,
                        computeLoadedTextureMemoryBytes(std::max(1u, uint32_t(w) >> droppedMips),
                                                        std::max(1u, uint32_t(h) >> droppedMips), uint32_t(comp),
                                                        useCompression, generateMipmaps),
                        false);

  const uint32_t textureIndex              = uint32_t(textures.size() - 1);
  textureNameToIndex[key]                  = textureIndex;
  textureNameToSrgb[key]                   = srgb;
  textureNameToAlphaWeightedColorMips[key] = alphaWeightedColorMips;
  textureNameToMaxSize[key]                = maxSize;
  return int32_t(textureIndex);
}

void SceneDx12::appendTextureSlots(Resources& res, const dx12::Image& image, const D3D12_SAMPLER_DESC& samplerDesc)
{
  if(res.resourceHeap == nullptr || res.samplerPool == nullptr)
    throw std::runtime_error("Scene texture registration requires descriptor heaps and a sampler pool");

  // Reserved first, so the push_backs below cannot throw once the slots are acquired.
  textureImageSlots.reserve(textures.capacity());
  textureSamplerSlots.reserve(textures.capacity());

  const uint32_t imageSlot = res.resourceHeap->acquireSlots();
  if(imageSlot == dx12::kInvalidSlot)
    throw std::runtime_error("No image descriptor slot is available for a scene texture");

  // Material sampling needs every mip and layer, with a 2D image view.
  if(FAILED(NVDX12_FAIL_REPORT(res.resourceHeap->writeSampledImageDescriptor(imageSlot, image))))
  {
    res.resourceHeap->releaseSlots(imageSlot);
    throw std::runtime_error("Could not write the image descriptor for a scene texture");
  }

  uint32_t samplerSlot = dx12::kInvalidSlot;
  if(FAILED(NVDX12_FAIL_REPORT(res.samplerPool->acquireSampler(samplerSlot, samplerDesc))))
  {
    res.resourceHeap->releaseSlots(imageSlot);
    throw std::runtime_error("Could not allocate the sampler descriptor for a scene texture");
  }

  textureImageSlots.push_back(imageSlot);
  textureSamplerSlots.push_back(samplerSlot);
}

// Loads an external texture file via stb_image and registers it in `textures`.
// When `useCompression` is true and the source has 3+ channels, or is a gray
// sRGB color texture (expanded to RGBA first), the GPU BC pipeline kicks in: padded to RGBA if needed, BC1/BC3 compression with
// mipmaps via `gpuCompressBC1or3WithMipmaps`.  Otherwise we upload uncompressed
// and generate mipmaps with the downsample kernel.  Repeated calls with the
// same file path return the cached texture index.
int32_t SceneDx12::loadTexture(Resources&                                res,
                               const char*                               filename,
                               bool                                      useCompression,
                               bool                                      srgb,
                               bool                                      alphaWeightedColorMips,
                               const std::vector<std::filesystem::path>& defaultSearchPaths,
                               uint32_t                                  maxSize)
{
  const std::filesystem::path filepath = nvutils::findFile(filename, defaultSearchPaths, false);
  if(filepath.empty())
  {
    LOGW("Texture NOT FOUND: '%s'\n", filename);
    return -1;
  }

  const std::string key = filepath.string();
  {
    const int32_t cached = findCachedTexture(key, "path", srgb, alphaWeightedColorMips, maxSize);
    if(cached >= 0)
      return cached;
  }

  // The same file under another path uploads once; this path maps to it.
  const int32_t sameFile = findTextureWithSameFile(filepath, srgb, alphaWeightedColorMips, maxSize);
  if(sameFile >= 0)
  {
    prefetchedTextures.erase(key);
    textureNameToIndex[key]                  = uint32_t(sameFile);
    textureNameToSrgb[key]                   = srgb;
    textureNameToAlphaWeightedColorMips[key] = alphaWeightedColorMips;
    textureNameToMaxSize[key]                = maxSize;
    return sameFile;
  }

  int32_t w    = 0;
  int32_t h    = 0;
  int32_t comp = 0;

  // Pixels may already be decoded by prefetchTextureFiles; take ownership of
  // them and drop the cache entry so the (large) raw buffer is not held twice.
  std::vector<unsigned char> prefetched;
  {
    auto it = prefetchedTextures.find(key);
    if(it != prefetchedTextures.end())
    {
      prefetched = std::move(it->second.pixels);
      w          = it->second.width;
      h          = it->second.height;
      comp       = it->second.components;
      prefetchedTextures.erase(it);
    }
  }

  std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> decoded(nullptr, &stbi_image_free);
  stbi_uc*                                             data = prefetched.empty() ? nullptr : prefetched.data();
  if(data == nullptr)
  {
    decoded.reset(stbi_load(key.c_str(), &w, &h, &comp, 0));
    data = decoded.get();
  }
  if(!data)
  {
    LOGW("Texture LOAD FAILED: '%s'\n", key.c_str());
    return -1;
  }
  assert(comp >= 1 && comp <= 4);

  const int32_t textureIndex =
      loadDecodedTexture(res, key, data, w, h, comp, useCompression, srgb, alphaWeightedColorMips, maxSize);
  std::error_code ec;
  const uintmax_t fileSize = std::filesystem::file_size(filepath, ec);
  if(textureIndex >= 0 && !ec)
    uploadedTextureFilesBySize[fileSize].push_back({filepath, uint32_t(textureIndex), srgb, alphaWeightedColorMips, maxSize});
  return textureIndex;
}

// Decodes `paths` across worker threads into `prefetchedTextures`.  Only the
// stb_image call is parallel; the GPU-side upload/compress stays in
// loadTexture, which must run on one thread.
void SceneDx12::prefetchTextureFiles(const std::vector<std::string>&           paths,
                                     size_t                                    threadCount,
                                     const std::vector<std::filesystem::path>& defaultSearchPaths)
{
  if(paths.empty())
    return;

  // Resolve and filter first: paths already uploaded (or already prefetched)
  // are skipped, and duplicates within `paths` collapse to one decode.
  std::vector<std::string> pending;
  pending.reserve(paths.size());
  for(const std::string& path : paths)
  {
    const std::filesystem::path resolved = nvutils::findFile(path, defaultSearchPaths, false);
    if(resolved.empty())
      continue;
    const std::string key = resolved.string();
    if(textureNameToIndex.count(key) || prefetchedTextures.count(key))
      continue;
    if(std::find(pending.begin(), pending.end(), key) == pending.end())
      pending.push_back(key);
  }
  if(pending.empty())
    return;

  std::vector<PrefetchedTexture> decoded(pending.size());

  const size_t            workerCount = std::max<size_t>(1, std::min(pending.size(), threadCount));
  std::atomic<size_t>     nextIndex{0};
  scene::WorkerExceptions errors;
  auto                    decodeLoop = [&]() {
    errors.run([&]() {
      while(!errors.failed())
      {
        const size_t i = nextIndex.fetch_add(1, std::memory_order_relaxed);
        if(i >= pending.size())
          break;

        int32_t  w = 0, h = 0, comp = 0;
        stbi_uc* data = stbi_load(pending[i].c_str(), &w, &h, &comp, 0);
        if(!data)
          continue;  // loadTexture will report the failure when it gets here

        decoded[i].width      = w;
        decoded[i].height     = h;
        decoded[i].components = comp;
        decoded[i].pixels.assign(data, data + size_t(w) * size_t(h) * size_t(comp));
        stbi_image_free(data);
      }
    });
  };

  std::vector<std::thread> workers;
  workers.reserve(workerCount - 1);
  {
    scene::JoinThreadsOnExit joinGuard(workers);
    for(size_t t = 1; t < workerCount; ++t)
      workers.emplace_back(decodeLoop);
    decodeLoop();
  }
  errors.rethrowFirst();

  for(size_t i = 0; i < pending.size(); ++i)
  {
    if(!decoded[i].pixels.empty())
      prefetchedTextures.emplace(pending[i], std::move(decoded[i]));
  }
}

void SceneDx12::discardPrefetchedTextures()
{
  prefetchedTextures.clear();
}

// Loads a displacement texture and normalizes it so the mean is 0.5, on the
// GPU only: upload raw R16 → normalize via compute → mipmap kernel → BC4.
// Returns -1 when the file is missing or unreadable or the GPU path fails.
int32_t SceneDx12::loadDisplacementTextureNormalized(Resources&                                res,
                                                     const char*                               filename,
                                                     const std::vector<std::filesystem::path>& defaultSearchPaths)
{
  if(filename == nullptr || filename[0] == '\0')
    return -1;

  const std::filesystem::path filepath = nvutils::findFile(filename, defaultSearchPaths, false);
  if(filepath.empty())
  {
    LOGW("Texture NOT FOUND: '%s'\n", filename);
    return -1;
  }

  // Own key space: the same file loaded as a color texture is a different
  // (BC1/BC3, unnormalized) image and must not be handed back here, or vice versa.
  const std::string key = "displacement:" + filepath.string();
  auto              it  = textureNameToIndex.find(key);
  if(it != textureNameToIndex.end())
    return it->second;

  int32_t w    = 0;
  int32_t h    = 0;
  int32_t comp = 0;

  // Load as one 16-bit channel regardless of source depth (stb promotes
  // 8-bit to 16-bit). All per-pixel work (sum + normalize) happens on GPU.
  uint16_t* data16 = stbi_load_16(filepath.string().c_str(), &w, &h, &comp, 1);
  if(!data16)
  {
    LOGW("Texture LOAD FAILED: '%s'\n", filename);
    return -1;
  }
  if(uint32_t(w) > D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION || uint32_t(h) > D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION)
  {
    LOGW("Displacement texture '%s' is %dx%d, larger than the %u texel texture limit; skipped\n", filename, w, h,
         uint32_t(D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION));
    stbi_image_free(data16);
    return -1;
  }

  dx12::Image image = gpuNormalizeDisplacementWithMipmaps(res, data16, uint32_t(w), uint32_t(h));
  stbi_image_free(data16);

  if(!image)
  {
    LOGW("GPU displacement processing failed for '%s'\n", filename);
    return -1;
  }

  uint32_t bx      = (w + 3) / 4;
  uint32_t by      = (h + 3) / 4;
  size_t   memSize = size_t(bx) * by * 8 * 4 / 3;  // BC4: 8 bytes/block, ~4/3 for mip chain
  // Not an atlas: the tessellator coarsens displacement past mip 5 with distance.
  registerLoadedTexture(res, image, true, memSize, true);

  textureNameToIndex[key] = uint32_t(textures.size() - 1);
  return uint32_t(textures.size() - 1);
}

// Load texture from raw image data (for embedded GLTF images)
int32_t SceneDx12::loadTextureFromMemory(Resources&           res,
                                         const std::string&   name,
                                         const unsigned char* data,
                                         int32_t              w,
                                         int32_t              h,
                                         int32_t              comp,
                                         bool                 useCompression,
                                         bool                 srgb,
                                         bool                 alphaWeightedColorMips,
                                         uint32_t             maxSize)
{
  if(!data || w <= 0 || h <= 0 || comp <= 0 || comp > 4)
  {
    LOGW("Invalid texture data for '%s'\n", name.c_str());
    return -1;
  }

  // Check cache
  const int32_t cached = findCachedTexture(name, "name", srgb, alphaWeightedColorMips, maxSize);
  if(cached >= 0)
    return cached;

  return loadDecodedTexture(res, name, data, w, h, comp, useCompression, srgb, alphaWeightedColorMips, maxSize);
}
