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

// `SceneDx12` owns the GPU scene resources shared across the renderer
// subsystems (forest, terrain, lights, aircraft, scattered objects): the
// geometry / material / instance descriptor arrays read by every hit shader,
// the texture registry, the forest PTLAS zone tables, the unified light system
// with its per-frame spatial grid, and the BC / displacement compression
// pipelines used during load. The `// =====` banners below group the fields.

#pragma once

#include <algorithm>

#include "dx12/dx12_accel.hpp"
#include "dx12/dx12_commands.hpp"
#include "resources.hpp"
// Shared glTF material struct (API-agnostic, also used by forest_generator.hpp).
#include "nvpro/dh_scn_desc.h"

#include "shaders/scene/bc_compress_shaderio.h"
#include "shaders/terrain/normalize_displacement_shaderio.h"
#include "shaders/scene/scene_shaderio.h"
#include "shaders/terrain/terrain_shaderio.h"
#include "nvutils/file_operations.hpp"
#include "nvutils/timers.hpp"

#include "shaders/renderer/render_shaderio.h"
#include "shaders/scene/light_shaderio.h"

struct GeometryBuffers
{
  std::string  name;
  uint32_t     vertexCount       = {};
  uint32_t     triangleCount     = {};
  uint32_t     numNonOMMVertices = 0;
  dx12::Buffer clusters;
  dx12::Buffer triangles;
  dx12::Buffer positions;
  dx12::Buffer texcoordNormals;
  dx12::Buffer perTriangleOmmIndex;
  dx12::Buffer perTriangleMaterialIndex;
};

inline void trackGeometryBufferMemory(Resources&                      res,
                                      const GeometryBuffers&          gb,
                                      MemoryTracker::ResourceCategory geometryCategory = MemoryTracker::eCategoryNone)
{
  const std::string& prefix = gb.name;
  res.memoryTracker.addResource(prefix + " triangles", {MemoryTracker::eDeviceBuffer, gb.triangles.bufferSize, geometryCategory});
  res.memoryTracker.addResource(prefix + " vertex positions",
                                {MemoryTracker::eDeviceBuffer, gb.positions.bufferSize, geometryCategory});
  res.memoryTracker.addResource(prefix + " tex coord and normals",
                                {MemoryTracker::eDeviceBuffer, gb.texcoordNormals.bufferSize, geometryCategory});
  res.memoryTracker.addResource(prefix + " clusters", {MemoryTracker::eDeviceBuffer, gb.clusters.bufferSize, geometryCategory});
  res.memoryTracker.addResource(prefix + " per triangle OMM index",
                                {MemoryTracker::eDeviceBuffer, gb.perTriangleOmmIndex.bufferSize, MemoryTracker::eCategoryOmm});
  res.memoryTracker.addResource(prefix + " per triangle material index",
                                {MemoryTracker::eDeviceBuffer, gb.perTriangleMaterialIndex.bufferSize, geometryCategory});
}

struct SceneDx12
{
  // ============================================================================
  // 1. Scene descriptor arrays (geometry, materials, instances, OMMs)
  // ============================================================================
  // CPU-side mirrors — the source of truth at scene-build time.  `upload()`
  // packs them into the matching `*Buffer` below; shaders thereafter index
  // those buffers via `sceneData`.
  std::vector<scene_shaderio::Geometry>         geometryAddresses;
  std::vector<nvpro_shaders::GltfShadeMaterial> materials;
  std::vector<uint32_t> materialMetadata;  // low 16 bits: flags; high 16 bits: fp16 average UV density
  std::vector<scene_shaderio::InstanceMetadata> instances;
  std::vector<scene_shaderio::OmmMetadata>      omms;

  // GPU mirrors of the arrays above, plus `perInstanceIndexMetadataBuffer`:
  // one PerInstanceIndexMetadata per reserved unique instance ID (previous
  // transform, write index / LOD, pixel counters), written by every instance
  // writer (forest passes, lights, aircraft, scattered objects). `upload()`
  // destroys and rebuilds them; it runs several times during load and never
  // per frame.
  dx12::Buffer geometryBuffer;
  dx12::Buffer materialBuffer;
  dx12::Buffer materialMetadataBuffer;
  dx12::Buffer instanceBuffer;
  dx12::Buffer ommBuffer;
  dx12::Buffer perInstanceIndexMetadataBuffer;

  // Monotonic instance ID allocator — handed out by `reserveInstanceIds`.
  uint32_t uniqueInstanceCount = 0;

  // ============================================================================
  // 2. Scene-wide & terrain buffers
  // ============================================================================
  // `sceneData`/`sceneBuffer` is the root scene buffer every shader reaches by
  // address (push data) to find the rest of this struct's GPU buffers.  The terrain buffers are
  // kept here (rather than in `TerrainDx12`) because they're addressed via
  // `sceneData` and consumed by both terrain *and* forest shaders.
  scene_shaderio::Scene sceneData{};
  dx12::Buffer          sceneBuffer;
  dx12::Buffer          terrainMaterialLayoutBuffer;

  // ============================================================================
  // 3. Texture registry
  // ============================================================================
  // `textures` is the single bindless texture array consumed by every
  // shader.  `textureNameToIndex` deduplicates by source URI so repeated
  // `loadTexture` calls return the same index.
  std::vector<dx12::Image>                  textures;
  std::unordered_map<std::string, uint32_t> textureNameToIndex;
  // Color space each cached path was actually uploaded with.  The cache above
  // is keyed on the path alone, so the first caller decides the format for
  // everyone; this lets loadTexture report a later caller that wanted the
  // other one instead of silently handing back a mis-decoded image.
  std::unordered_map<std::string, bool>     textureNameToSrgb;
  std::unordered_map<std::string, bool>     textureNameToAlphaWeightedColorMips;
  std::unordered_map<std::string, uint32_t> textureNameToMaxSize;

  // Source files of the textures loadTexture uploaded, by byte size: the same
  // file under another path (one model shared by biome/ and scatter/) is
  // compared byte for byte and uploads only once.
  struct UploadedTextureFile
  {
    std::filesystem::path path;
    uint32_t              textureIndex           = 0;
    bool                  srgb                   = false;
    bool                  alphaWeightedColorMips = false;
    uint32_t              maxSize                = 0;
  };
  std::unordered_map<uintmax_t, std::vector<UploadedTextureFile>> uploadedTextureFilesBySize;

  // Pixels decoded ahead of time by prefetchTextureFiles, keyed by resolved
  // path.  loadTexture moves the entry out and erases it, so nothing lingers
  // once a texture has been uploaded.
  struct PrefetchedTexture
  {
    std::vector<unsigned char> pixels;
    int32_t                    width      = 0;
    int32_t                    height     = 0;
    int32_t                    components = 0;
  };
  std::unordered_map<std::string, PrefetchedTexture> prefetchedTextures;

  // Per-texture heap slots — populated in registerLoadedTexture, the one
  // place that appends to `textures`. Indices match `textures` 1:1, so a
  // shader holding a texture index can ferry it through to a heap lookup as
  // `HEAP_TEX_SAMPLE_2D(textureImageSlots[idx], textureSamplerSlots[idx], uv)`.
  //
  // The RT shaders read these slot tables through the renderer's
  // `m_rtBindlessTextureSlotsBuffer`, which `populateRtBindings` refills when
  // bindings change (load, resize, settings); these vectors own the slots.
  //
  // One image slot and one sampler slot per entry of `textures`. Release
  // happens in `deinit`, before the texture images are destroyed.
  std::vector<uint32_t> textureImageSlots;
  std::vector<uint32_t> textureSamplerSlots;

  // ============================================================================
  // 4. Forest PTLAS zone tables
  // ============================================================================
  // Zone tables of the forest PTLAS (see `scene_shaderio::ZONES_MAX_INSTANCES`):
  // `instanceZoneCounters` and `zonePartitionInfo` hold one entry per zone,
  // `zonePerPartition` one per partition (`getPartitionCount`). Created by
  // `upload()`; the forest passes reset and fill them each frame.
  dx12::Buffer instanceZoneCounters;
  dx12::Buffer zonePerPartition;
  dx12::Buffer zonePartitionInfo;

  // ============================================================================
  // 5. Unified light system & spatial grid
  // ============================================================================
  // `lights` holds every light kind. The renderer lays it out as a static
  // prefix (generated lights, then hand-placed torches), re-uploaded in full by
  // `uploadLightRenderData` when its composition changes, followed by a dynamic
  // tail (spells, flashlight, searchlights) re-sent every frame through
  // `uploadLightRange`. Shaders read only `lightRenderBuffer` and never see the
  // split. `lightMetadata` is the animation state (mirrored to
  // `lightMetadataBuffer`) `lights_update.comp.hlsl` reads to derive every
  // animated position each frame.
  std::vector<light_shaderio::LightRenderData> lights;         // packed render lights (32 bytes / light, GPU-mirrored)
  std::vector<light_shaderio::LightMetadata>   lightMetadata;  // anim/physics state (mirrored to lightMetadataBuffer)
  dx12::Buffer                                 lightRenderBuffer;  // GPU mirror of `lights`; sampled by every shader
  dx12::Buffer lightMetadataBuffer;  // read by `scene/lights_update.comp.hlsl` for animation

  // Buffers retired by `uploadLightRenderData`; destroyed after a device idle
  // wait at its next call, so no in-flight frame still uses them.
  std::vector<dx12::Buffer> bufferDestroyQueue;

  // Spatial light grid — rebuilt every frame by `updateLightGrid`
  // (compute dispatch in `scene/scene_update_light_grid.comp.hlsl`).
  // Cell size: Renderer's kLightGridCellSize (renderer_scene.cpp).
  dx12::Buffer lightGridCellOffsets;   // per-cell start offset into `lightGridIndices`
  dx12::Buffer lightGridIndices;       // packed light indices, max 512 lights/cell
  dx12::Buffer lightGridConfigBuffer;  // LightGridRenderData: grid update, RT shaders, froxel pass
  dx12::Buffer lightGridCellCounters;  // atomic insertion counters, reused / cleared per frame
  light_shaderio::LightGridRenderData lightGridRenderData;
  glm::uvec2                          lightGridResolution{};
  // scene_update_light_grid runs on the global root signature.  The
  // LightGridRenderData buffer is reached by address in the push block.
  dx12::ComPtr<ID3D12PipelineState> lightGridPipeline;

  // ============================================================================
  // Scene lifecycle & terrain glue
  // ============================================================================

  void setTerrainMaterialLayout(Resources&                                                 res,
                                const terrain_shaderio::TerrainMaterialLayout&             layout,
                                const std::vector<terrain_shaderio::TerrainMaterialEntry>& materialEntries);

  // Light system management.  `updateLightGrid` rebuilds the spatial grid
  // every frame.  `uploadLightRenderData` copies the whole CPU `lights` /
  // `lightMetadata` vectors through the upload ring, growing the device buffers to
  // hold at least `capacityLights` entries; `uploadLightRange` re-sends
  // `count` entries starting at `first` into the existing buffers, which
  // must already hold them (see `lightBufferCapacity`).  `deinitLightGrid`
  // tears down the grid only (so `initLightGrid` can resize it);
  // `deinitLightBuffers` releases the light render / metadata buffers and
  // is called from `deinit`.
  void initLightGrid(Resources& res, glm::vec2 terrainSize, float cellSize);
  void deinitLightGrid(Resources& res);
  void deinitLightBuffers(Resources& res);
  void updateLightGrid(dx12::CommandList cmd, Resources& res);
  void uploadLightRenderData(dx12::CommandList cmd, Resources& res, uint32_t capacityLights = 0);
  void uploadLightRange(dx12::CommandList cmd, Resources& res, uint32_t first, uint32_t count);
  // Lights the current device buffers can hold; 0 before the first upload.
  uint32_t lightBufferCapacity() const;

  // ============================================================================
  // 6a. GPU BC texture compression pipeline
  // ============================================================================
  // Shared GPU texture compression (BC1/BC3/BC4/BC5) used during scene
  // load.  One compute pipeline (`shaders/scene/bc_compress.comp.hlsl`)
  // services all four formats by switching mode in push data.
  // Per-dispatch state — source-image heap slot, output-buffer
  // address, mip parameters — rides in
  // `bc_compress_shaderio::BcCompressPush`, shared with the shader.
  dx12::ComPtr<ID3D12PipelineState> bcCompressPipeline;
  // Set when the pipeline failed to compile, so later textures skip the
  // retry and its warning.
  bool bcCompressPipelineFailed = false;

  bool initGpuCompression(Resources& res);
  void deinitGpuCompression(Resources& res);
  // Per-mip BC dispatch + buffer→image copy.  Shared by the BC1/BC3 color,
  // BC5 and BC4 displacement paths (only `mode` differs, routing to the
  // matching encoder branch in `bc_compress.comp.hlsl`).  `srcImage` provides the sampled
  // mip-pyramid (the heap descriptor is written once with all mips for
  // the duration of the call); `dstImage` is the BC-format result
  // image (transitioned to COPY_DEST by the copies); `compBuffer` is a
  // scratch buffer sized by bcBlockStreamSize (full-pitch rows, padding blocks
  // included).  `w`, `h` and `mipLevels` describe `dstImage`, whose mip i is
  // compressed from source mip i + `srcMipOffset`.
  // Returns false, recording nothing, when the heap has no free image slot.
  [[nodiscard]] bool dispatchBcMipChain(dx12::CommandList  cmd,
                                        Resources&         res,
                                        const dx12::Image& srcImage,
                                        dx12::Image&       dstImage,
                                        dx12::Buffer&      compBuffer,
                                        uint32_t           w,
                                        uint32_t           h,
                                        uint32_t           mipLevels,
                                        uint32_t           mode,
                                        bool               encodeSrgbColor = false,
                                        uint32_t           srcMipOffset    = 0);
  // A texture larger than `maxSize` texels per side (0: no limit) drops its top mips.
  dx12::Image gpuCompressBC1or3WithMipmaps(Resources&     res,
                                           const uint8_t* rgbaData,
                                           uint32_t       w,
                                           uint32_t       h,
                                           uint32_t       originalComp,
                                           bool           srgb,
                                           bool           alphaWeightedColorMips = false,
                                           uint32_t       maxSize                = 0);
  dx12::Image gpuCompressBC5WithMipmaps(Resources& res, uint32_t w, uint32_t h, const std::vector<std::vector<uint8_t>>& rgbaMips);

  // ============================================================================
  // 6b. GPU displacement normalization pipeline
  // ============================================================================
  // GPU displacement-texture processing pipeline (the two passes are listed at
  // runDisplacementNormalizePasses), followed by mip generation with the
  // downsample kernel and a BC4 pass through `dispatchBcMipChain`, so
  // `initNormalizationPipeline` runs `initGpuCompression` first.
  //
  // Its push block is normalize_displacement_shaderio::NormalizeDispPush,
  // shared with the shader.
  dx12::ComPtr<ID3D12PipelineState> normalizeDispPipeline;

  bool initNormalizationPipeline(Resources& res);
  void deinitNormalizationPipeline(Resources& res);
  // Two-pass GPU normalization:
  //   pass 0: reduction — sum every pixel into `sumBuffer` (zeroed by caller).
  //   pass 1: normalize — read sum, subtract offset, write to `normImage`
  //                       (in UNORDERED_ACCESS layout).
  // Caller is responsible for the surrounding barrier on `normImage`
  // before mip generation.  Returns false, recording nothing, when the heap
  // has no free image slots.
  [[nodiscard]] bool runDisplacementNormalizePasses(dx12::CommandList  cmd,
                                                    Resources&         res,
                                                    const dx12::Image& srcImage,
                                                    const dx12::Image& normImage,
                                                    dx12::Buffer&      sumBuffer,
                                                    uint32_t           w,
                                                    uint32_t           h);
  dx12::Image gpuNormalizeDisplacementWithMipmaps(Resources& res, const uint16_t* rawData, uint32_t w, uint32_t h);

  // ============================================================================
  // CPU compression fallback + texture loading API + scene `upload` plumbing
  // ============================================================================
  // CPU fallback for BC compression, used when the GPU pipeline is
  // unavailable.  Picks BC1 (8 bytes/block) for RGB and BC3 (16
  // bytes/block) for RGBA.  Edge blocks past `w`/`h` are sample-clamped,
  // so dimensions need not be multiples of 4.  Worker pool sized to
  // `hardware_concurrency` (capped down for small textures).
  static std::vector<uint8_t> compressTexture(const uint8_t* data, uint32_t w, uint32_t h, uint32_t comp, DXGI_FORMAT& outFormat, bool srgb = false);

  void deinit(Resources& res);

  // Plumbing data passed by the renderer into `upload()`: addresses for
  // the wind-sim buffers (owned by `WindDx12`), the OMM sparse-data base
  // (owned by `ForestDx12`) and the partition count for the zone tables.
  // `SceneDx12` does not own any of these — it only forwards the pointers
  // into `sceneData` so shaders can reach them through the scene buffer.
  struct UploadInfo
  {
    uint64_t   airVelocityAddress;
    uint64_t   airDustDensityAddress;
    uint64_t   plantDeflectionAddress;
    uint64_t   windLodMagnitudeAddress;
    glm::uvec2 windResolution;
    glm::uvec2 sceneSize;
    uint32_t   partitionCount;
    uint64_t   ommSparseBlocksBase = 0;
    uint64_t   ommSparseDataBase   = 0;
    uint32_t   ommSparseBlockCount = 0;
    uint32_t   ommSparseDataCount  = 0;
  };

  void upload(Resources& res, const UploadInfo& info);

  // Loads an external texture file via stb_image and registers it in `textures`.
  // When `useCompression` is true and the source has 3+ channels, or is a gray
  // sRGB color texture (expanded to RGBA first), the GPU BC pipeline kicks in: padded to RGBA if needed, BC1/BC3 compression with
  // mipmaps via `gpuCompressBC1or3WithMipmaps`.  Otherwise we upload uncompressed
  // and generate mipmaps with the built-in downsample kernel.  Repeated calls with the same
  // file path return the cached texture index.  `alphaWeightedColorMips` is
  // intended for RGBA albedo/base-color textures: it changes only mip RGB;
  // mip alpha remains a normal average.  A BC-compressed texture larger than
  // `maxSize` texels per side (0: no limit) drops its top mips.
  inline static const std::vector<std::filesystem::path> kDefaultTextureSearchPaths = {".", "..", "../..", "../../.."};

  int32_t loadTexture(Resources&                                res,
                      const char*                               filename,
                      bool                                      useCompression         = true,
                      bool                                      srgb                   = false,
                      bool                                      alphaWeightedColorMips = false,
                      const std::vector<std::filesystem::path>& defaultSearchPaths     = kDefaultTextureSearchPaths,
                      uint32_t                                  maxSize                = 0);

  // Size limit of the plant, scatter and aircraft textures; the terrain keeps
  // its full resolution.
  static constexpr uint32_t kMaxAssetTextureSize = 2048;

  // Top mips a w x h texture drops to fit `maxSize` texels per side (0: no limit).
  static uint32_t mipsAboveSize(uint32_t w, uint32_t h, uint32_t maxSize)
  {
    uint32_t mips = 0;
    while(maxSize != 0 && std::max(w >> mips, h >> mips) > maxSize)
      ++mips;
    return mips;
  }

  // Decodes `paths` on worker threads and keeps the pixels so the matching
  // loadTexture() calls skip stb_image.  The GPU side of loadTexture has to stay
  // on one thread (shared uploader, heap slots and `textures`), but the
  // image decode in front of it dominates the load and is embarrassingly parallel.
  //
  // Decoded pixels are large (raw RGBA), so callers should feed this in chunks
  // and let each chunk drain through loadTexture before queueing the next.
  // Entries are consumed (and freed) by loadTexture; discardPrefetchedTextures
  // drops whatever is left.
  void prefetchTextureFiles(const std::vector<std::string>&           paths,
                            size_t                                    threadCount,
                            const std::vector<std::filesystem::path>& defaultSearchPaths = kDefaultTextureSearchPaths);
  void discardPrefetchedTextures();
  // Decoded-but-not-yet-uploaded count, so callers can keep the prefetch a
  // fixed distance ahead instead of decoding everything up front.
  size_t prefetchedTextureCount() const { return prefetchedTextures.size(); }

  // Loads a displacement texture and normalizes it so the mean is 0.5.
  // Uses the GPU pipeline: upload raw R16 → normalize via compute → mip kernel → BC4 compress.
  // Returns -1 when the file cannot be loaded or the GPU pipeline is unavailable.
  int32_t loadDisplacementTextureNormalized(Resources&  res,
                                            const char* filename,
                                            const std::vector<std::filesystem::path>& defaultSearchPaths = kDefaultTextureSearchPaths);

  // Load texture from raw image data (for embedded GLTF images)
  int32_t loadTextureFromMemory(Resources&           res,
                                const std::string&   name,
                                const unsigned char* data,
                                int32_t              w,
                                int32_t              h,
                                int32_t              comp,
                                bool                 useCompression         = true,
                                bool                 srgb                   = false,
                                bool                 alphaWeightedColorMips = false,
                                uint32_t             maxSize                = 0);

  inline uint32_t reserveInstanceIds(uint32_t count)
  {
    uint32_t id = uniqueInstanceCount;
    uniqueInstanceCount += count;
    return id;
  }

  inline uint32_t getPartitionCount() const
  {
    // Quadtree partition allocator: target ZONES_MAX_INSTANCES instances per
    // partition, but a parent that splits with ZONES_MAX_INSTANCES+1 instances
    // produces children with only ZONES_MAX_INSTANCES/4.  We overallocate
    // 4x so the partition hash table stays sparse and probe sequences stay short.
    return 4u * uniqueInstanceCount / (scene_shaderio::ZONES_MAX_INSTANCES / 4);
  }

private:
  // ============================================================================
  // loadTexture helpers
  // ============================================================================
  // Cache lookup shared by `loadTexture` (keyed on the resolved path) and
  // `loadTextureFromMemory` (keyed on the name).  Warns when the cached
  // upload used a different color space / mip policy / size limit than the
  // one now requested, since the cache is keyed on `key` alone.  Returns the
  // cached texture index, or -1 when `key` has not been loaded yet.
  int32_t findCachedTexture(const std::string& key, const char* keyKind, bool srgb, bool alphaWeightedColorMips, uint32_t maxSize) const;

  // Index of a texture loadTexture uploaded from a file with the same bytes as
  // `filepath` and the same color space, mip policy and size limit, or -1.
  int32_t findTextureWithSameFile(const std::filesystem::path& filepath, bool srgb, bool alphaWeightedColorMips, uint32_t maxSize) const;

  // GPU half shared by `loadTexture` and `loadTextureFromMemory` once the
  // pixels are decoded: BC-compresses (3+ channels with `useCompression`,
  // dropping the top mips past `maxSize`) or uploads raw with a
  // compute-generated mip chain, registers the texture and records the cache
  // entry for `key`.  `data` must remain alive for the duration of the call.
  // Returns the new texture index, or -1 when the image exceeds the device's
  // 2D texture limit.
  int32_t loadDecodedTexture(Resources&           res,
                             const std::string&   key,
                             const unsigned char* data,
                             int32_t              w,
                             int32_t              h,
                             int32_t              comp,
                             bool                 useCompression,
                             bool                 srgb,
                             bool                 alphaWeightedColorMips,
                             uint32_t             maxSize);

  // GPU BC1/BC3 path: pads RGB to RGBA, compresses RGBA with an opaque alpha as
  // BC1 (setting `comp` to 3), then runs the GPU compression pipeline.  `data`
  // must remain alive for the call (read synchronously into staging).
  dx12::Image loadTextureGpuCompressedImpl(Resources&           res,
                                           const unsigned char* data,
                                           int32_t              w,
                                           int32_t              h,
                                           int32_t&             comp,
                                           bool                 srgb,
                                           bool                 alphaWeightedColorMips,
                                           uint32_t             maxSize);

  // Uncompressed path: creates the destination image, uploads `data`
  // through the uploader ahead of an internal ScopeCommandList, which
  // builds the mip chain (if `generateMipmaps`).  Mutates `comp` to
  // reflect the on-GPU channel count when RGB→RGBA padding is applied.
  // `data` must remain alive for the duration of the call.
  dx12::Image loadTextureUncompressedImpl(Resources&           res,
                                          const unsigned char* data,
                                          int32_t              w,
                                          int32_t              h,
                                          int32_t&             comp,
                                          bool                 srgb,
                                          bool                 generateMipmaps,
                                          bool                 alphaWeightedColorMips);

  static std::vector<std::vector<uint8_t>> generateAlphaWeightedColorMipChain(const uint8_t* rgbaData,
                                                                              uint32_t       w,
                                                                              uint32_t       h,
                                                                              uint32_t       mipLevels,
                                                                              bool           srgb);
  // 2x2 box-filter RGBA8 mip chain, RGB averaged in linear light when `srgb`
  // (as a sampler filters sRGB images).  Odd dimensions drop the last row /
  // column; the tap clamp covers a dimension of 1.  For sRGB images, which the
  // downsample kernel cannot write.
  static std::vector<std::vector<uint8_t>> generateBoxFilterMipChain(const uint8_t* rgbaData, uint32_t w, uint32_t h, uint32_t mipLevels, bool srgb);
  static void uploadRgbaMipChain(Resources& res, dx12::Image& image, const std::vector<std::vector<uint8_t>>& rgbaMips, uint32_t mipLevels);

  // Sampler creation (LINEAR, anisotropic, mip-mapped material sampling when
  // `mipmapped`, past the atlas mip clamp when `fullMipChain`), registration
  // into `textures` + heap slots, and memory tracker bookkeeping (`memoryBytes`
  // is the caller's device-memory estimate).  Shared by `loadDecodedTexture`
  // and the displacement path.
  void registerLoadedTexture(Resources& res, dx12::Image& image, bool mipmapped, size_t memoryBytes, bool fullMipChain);

  // Append heap-slot bookkeeping for the texture that was just pushed
  // into `textures`.  Acquires one image slot
  // (multi-mip sampled view) plus one sampler slot (deduped by the
  // shared sampler pool) and throws when either cannot be written, so
  // the vectors stay 1:1 with `textures`.  Must be called immediately after the matching
  // `textures.push_back(image)` in registerLoadedTexture so vector indices
  // stay aligned.
  void appendTextureSlots(Resources& res, const dx12::Image& image, const D3D12_SAMPLER_DESC& samplerDesc);
};

// Big hammer barrier covering shader / copy / acceleration-structure
// stages.  Used between passes where the precise dependency is intricate.
// Defined in scene_dx12.cpp.
void memoryBarrier(dx12::CommandList cmd);

// Generates mips 1..N-1 of a color image with the built-in downsample
// kernel from a fully populated mip 0.  On return the image is in
// SHADER_RESOURCE layout, a single mip included.
void cmdGenerateMipChain(dx12::CommandList cmd, Resources& res, dx12::Image& image);

// Pair of original + compacted BLAS handles.  After the compaction copy in
// `compactAccelerationStructures` (see scene/accel_compaction.hpp) the
// original is destroyed unless the caller asked otherwise; when compaction
// was skipped for an entry, `compacted` stays empty and `original` is kept.
struct CompactableAccel
{
  std::string                     memTrackerName;
  MemoryTracker::ResourceCategory resourceCategory{MemoryTracker::eCategoryLod1AndAbove};
  dx12::AccelerationStructure     original;
  dx12::AccelerationStructure     compacted;

  // The structure to reference: `compacted` once compaction ran, `original`
  // when it was skipped (size query failed or the copy could not be allocated).
  const dx12::AccelerationStructure& current() const { return compacted.gpuAddress ? compacted : original; }
};

// `compactAccelerationStructures` lives in scene/accel_compaction.hpp so the
// many consumers of scene_dx12.hpp do not compile a body only one of them
// calls; include that header from the call site (forest_dx12_init.cpp).
