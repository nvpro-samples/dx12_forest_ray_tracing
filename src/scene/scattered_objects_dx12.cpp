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

#include "scattered_objects_dx12.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <span>
#include <thread>
#include <unordered_map>

#include <glm/gtc/constants.hpp>
#include "imgui.h"

#include "app_ui.hpp"
#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"

#include "terrain_dx12.hpp"  // For terrain heap-slot accessors.
#include "app_common.hpp"    // kTerrainTypeNames
#include "app_config.hpp"    // default scatter settings (kFallbackTargetDensity check)
#include "worker_threads.hpp"
#include "shaders/scene/scattered_objects_shaderio.h"

static_assert(offsetof(scattered_objects_shaderio::ScatteredObjectsShaderIO, tlasInstanceDescriptors) % 8 == 0,
              "tlasInstanceDescriptors must be 8-byte aligned");
static_assert(offsetof(scattered_objects_shaderio::ScatteredObjectsShaderIO, slotClaimTable)
                  == offsetof(scattered_objects_shaderio::ScatteredObjectsShaderIO, tlasInstanceDescriptors) + 8,
              "slotClaimTable must follow tlasInstanceDescriptors (both uint64)");
static_assert(offsetof(scattered_objects_shaderio::ScatteredObjectsShaderIO, activeBitmap)
                  == offsetof(scattered_objects_shaderio::ScatteredObjectsShaderIO, slotClaimTable) + 8,
              "activeBitmap must follow slotClaimTable (both uint64)");
static_assert(offsetof(scattered_objects_shaderio::ScatteredObjectsShaderIO, playerWakePrevRotation)
                  == offsetof(scattered_objects_shaderio::ScatteredObjectsShaderIO, activeBitmap) + 8,
              "playerWakePrevRotation must follow activeBitmap (both uint64)");
static_assert(offsetof(scattered_objects_shaderio::ScatteredObjectsShaderIO, useRegularTlas)
                  == offsetof(scattered_objects_shaderio::ScatteredObjectsShaderIO, playerWakePrevRotation) + 8,
              "useRegularTlas must follow playerWakePrevRotation");
static_assert(offsetof(scattered_objects_shaderio::ScatteredObjectsShaderIO, hashTableCapacity)
                  == offsetof(scattered_objects_shaderio::ScatteredObjectsShaderIO, useRegularTlas) + 4,
              "hashTableCapacity must follow useRegularTlas");
static_assert(offsetof(scattered_objects_shaderio::ScatteredObjectsShaderIO, sceneBufferAddress) % 8 == 0,
              "sceneBufferAddress must be 8-byte aligned");

static_assert(ScatteredObjectsDx12::kFallbackTargetDensity
                  == appconfig::kDefaultScatterDensity / (appconfig::kDefaultScatterCellSizeMeters * appconfig::kDefaultScatterCellSizeMeters),
              "kFallbackTargetDensity must equal the configured default density / cellSize^2");

// Upper end of the "Target density" slider (objects per m^2); the instance
// budget estimate assumes it.
static constexpr float kMaxSliderDensity = ScatteredObjectsDx12::kMaxDensity;

uint32_t ScatteredObjectsDx12::getLastWrittenInstanceCount() const
{
  return m_scatterCountMapped ? *m_scatterCountMapped : 0u;
}

// Instance budget: the expected count at the densest slider setting (50/m2)
// within the configured radius, frustum and falloff, doubled for hash
// collisions and clamped to [256, 100000] (in practice the 100k ceiling beyond
// ~40 m). It is a target, not a maximum: the hash table and its instance IDs
// hold twice as many, and updateReachScale keeps the measured count near 85%
// of it by shortening reach.
//
// Formula breakdown:
//   - cell size at max density (50/m²) gives the densest possible grid;
//   - frustum overscan widens the FOV that the writer scans;
//   - 0.76 effective fraction: a conservative factor for the falloff (the
//     shader's [0.8R, R] quadratic falloff alone averages ~0.87 over the disc)
//     and for per-instance reaches shorter than R;
//   - 2x safety margin absorbs hash collisions / packing inefficiency;
//   - clamped to [256, 100000].
uint32_t ScatteredObjectsDx12::estimateMaxInstances(float radius, float spawnProbability, float frustumOverscan)
{
  if(radius <= 0.0f)
    return 0;

  const float prob = std::clamp(spawnProbability, 0.01f, 1.0f);

  const float cellSize = std::sqrt(prob / kMaxSliderDensity);

  // Approximation: assume the user runs around with a ~50° half-FOV; the
  // overscan is applied via tan() so the effect is non-linear at wide FOVs.
  constexpr float halfFovRad         = 50.0f * glm::pi<float>() / 180.0f;
  const float     effectiveHalfAngle = std::atan(std::max(frustumOverscan, 1.0f) * std::tan(halfFovRad));
  const float     frustumFraction    = std::min(1.0f, effectiveHalfAngle / glm::pi<float>());

  constexpr float falloffFraction = 0.76f;

  const float effectiveArea     = glm::pi<float>() * radius * radius * frustumFraction * falloffFraction;
  const float cellsPerSqm       = 1.0f / (cellSize * cellSize);
  const float expectedInstances = effectiveArea * cellsPerSqm * prob;

  constexpr float    safetyMargin = 2.0f;
  constexpr uint32_t kMaxBudget   = 100000u;
  uint32_t           budget       = static_cast<uint32_t>(std::ceil(expectedInstances * safetyMargin));
  return std::clamp(budget, 256u, kMaxBudget);
}

namespace {

// Appends the running sum of `probabilities` (negatives clamped to 0) to
// `outCdf`, one entry per probability, and returns the total.  The shader
// picks a model by searching this slice for the first entry >= a random
// value in [0, total).
float buildModelCdf(const std::vector<float>& probabilities, std::vector<float>& outCdf)
{
  float cdfMax = 0.0f;
  for(float p : probabilities)
  {
    cdfMax += std::max(0.0f, p);
    outCdf.push_back(cdfMax);
  }
  return cdfMax;
}

}  // namespace

// One-time scene-load setup.  Loads every model via `GltfLoader`
// (sharing buffers with `SceneDx12`), builds the per-terrain-type
// model lists + CDFs, and allocates the hash-table backing buffers.
// `m_hashTableCapacity = 2 * m_maxInstances` keeps the load factor at 0.5,
// so linear probing averages about two probes; the writer gives up after 32.
void ScatteredObjectsDx12::init(Resources&                             res,
                                const InitInfo&                        info,
                                SceneDx12&                             scene,
                                const std::vector<ScatteredModelInfo>& models,
                                const float*                           perTerrainDensityMultipliers)
{
  static_assert(kMaxVariants == scattered_objects_shaderio::SCATTER_MAX_VARIANTS,
                "host variant cap must match the shader's SCATTER_MAX_VARIANTS");
  static_assert(kTypeVariantSlots == scattered_objects_shaderio::SCATTER_TYPE_VARIANT_SLOTS,
                "host slot count must match the shader's SCATTER_TYPE_VARIANT_SLOTS");

  nvutils::ScopedTimer st("Initializing scattered objects");
  m_info = info;
  // Terrain maps travel through the heap; whether a material map exists is
  // decided by TerrainDx12 having registered its slot.  res.terrainDx12 is valid
  // here because the Renderer initializes it before the scattered objects.
  m_hasTerrainMaterialMap = (res.terrainDx12 != nullptr) && (res.terrainDx12->getMaterialMapSlot() != dx12::kInvalidSlot);

  m_spawnProbability = std::clamp(info.density, 0.01f, 1.0f);
  setDesiredRadius(info.radius);
  m_desiredPropRadius = std::clamp(2.0f * m_desiredRadius, 1.0f, kMaxPropRadius);
  setTargetDensity((info.cellSize > 0.0f) ? (m_spawnProbability / (info.cellSize * info.cellSize)) : kFallbackTargetDensity);

  m_maxInstances = info.maxInstances;
  // Also the number of unique instance IDs in use.  The caller owns that
  // reservation; it has to, because it needs the returned start index for
  // InitInfo::uniqueInstanceStart.
  m_hashTableCapacity = hashTableCapacityFor(m_maxInstances);

  for(uint32_t t = 0; t < kTerrainTypeCount; ++t)
    m_terrainTypeDensityMultiplier[t] = (perTerrainDensityMultipliers != nullptr) ? perTerrainDensityMultipliers[t] : 1.0f;

  // Ground cover on the vegetation types is a texture you stand in; props on
  // open ground, along a road or on rock are read against a long view.  Spend
  // the far range on the latter.  <= 1 always, so this only ever gives budget
  // back -- see terrainTypeReachMultiplier.
  for(uint32_t t = 0; t < kTerrainTypeCount; ++t)
    m_terrainTypeReachMultiplier[t] = 1.0f;
  m_terrainTypeReachMultiplier[TERRAIN_TYPE_LOW_VEGETATION]  = 0.70f;
  m_terrainTypeReachMultiplier[TERRAIN_TYPE_MED_VEGETATION]  = 0.70f;
  m_terrainTypeReachMultiplier[TERRAIN_TYPE_HIGH_VEGETATION] = 0.60f;

  if(models.empty())
  {
    LOGW("ScatteredObjectsDx12: No models to load\n");
    return;
  }

  m_modelEntries.clear();
  m_modelEntries.reserve(models.size());

  // Collapse the loader's placement rules onto distinct assets.  The manifest
  // deliberately lists one path under several terrain types / variants, and
  // SceneDx12's texture cache keys on resolved path, so without this each rule
  // would parse the glTF, upload its textures and build its BLAS all over again.
  struct UniqueModel
  {
    std::filesystem::path        path;
    std::vector<ModelAssignment> assignments;
    bool                         isFoliage = false;
    bool                         isCliff   = false;
    float                        scale     = 0.0f;
  };
  std::vector<UniqueModel>                uniqueModels;
  std::unordered_map<std::string, size_t> pathToUnique;
  for(const ScatteredModelInfo& m : models)
  {
    const std::string key = m.path.string();
    auto              it  = pathToUnique.find(key);
    if(it == pathToUnique.end())
    {
      it = pathToUnique.emplace(key, uniqueModels.size()).first;
      uniqueModels.push_back({m.path});
    }
    UniqueModel& unique = uniqueModels[it->second];
    unique.assignments.push_back({m.terrainTypeMask, m.variant, m.probability});
    unique.isFoliage = unique.isFoliage || m.isFoliage;
    unique.isCliff   = unique.isCliff || m.isCliff;
    // Dedup is by path, so a model listed twice at different scales takes the
    // larger.  Documented on ScatteredModelInfo::modelScale.
    unique.scale = std::max(unique.scale, m.modelScale);
  }
  if(uniqueModels.size() != models.size())
  {
    LOGI(" Scatter assets: %zu placement rules over %zu distinct models\n", models.size(), uniqueModels.size());
  }

  GltfLoader::LoadOptions options;
  options.loadMaterials     = true;
  options.loadTextures      = true;
  options.compressTextures  = true;
  options.maxTextureSize    = SceneDx12::kMaxAssetTextureSize;
  options.createBlas        = true;
  options.registerWithScene = true;
  // 0.15 = 15% of model height embedded below origin so plants /
  // rocks have visible "roots" and don't appear to float on slopes.
  options.recenterForScattering = true;
  options.embedBelowGroundRatio = 0.15f;

  // Loading is split so the CPU-bound work can use the whole machine:
  //   1. parse + geometry for every model, in parallel (GltfLoader::loadCpu
  //      holds no state and each call owns its LoadResult);
  //   2. decode the referenced texture files in parallel, in chunks, so the
  //      raw pixels of at most a few textures are resident at once;
  //   3. the GPU half, serially -- SceneDx12's uploader, heap slots
  //      and texture registry are all single-threaded.
  const size_t threadCount = std::max<size_t>(1, std::thread::hardware_concurrency());

  std::vector<ModelEntry> pending(uniqueModels.size());
  std::vector<uint8_t>    pendingOk(uniqueModels.size(), 0);
  {
    std::atomic<size_t>     nextModel{0};
    scene::WorkerExceptions errors;
    auto                    loadCpuLoop = [&]() {
      errors.run([&]() {
        while(!errors.failed())
        {
          const size_t i = nextModel.fetch_add(1, std::memory_order_relaxed);
          if(i >= uniqueModels.size())
            break;

          const UniqueModel& unique = uniqueModels[i];

          pending[i].isFoliage   = unique.isFoliage;
          pending[i].isCliff     = unique.isCliff;
          pending[i].modelScale  = unique.scale;
          pending[i].assignments = unique.assignments;
          pendingOk[i] = m_loader.loadCpu(unique.path.string(), pending[i].loadResult, options) ? 1u : 0u;
        }
      });
    };

    std::vector<std::thread> workers;
    workers.reserve(threadCount - 1);
    {
      scene::JoinThreadsOnExit joinGuard(workers);
      for(size_t t = 1; t < threadCount; ++t)
        workers.emplace_back(loadCpuLoop);
      loadCpuLoop();
    }
    errors.rethrowFirst();
  }

  // Decoded textures are raw RGBA and can be tens of MB each, so warm the cache
  // a chunk at a time and let each chunk drain into the GPU before the next.
  constexpr size_t         kTexturePrefetchChunk = 16;
  std::vector<std::string> texturePaths;
  for(size_t i = 0; i < uniqueModels.size(); ++i)
  {
    if(!pendingOk[i])
      continue;
    for(std::string& path : GltfLoader::collectExternalTexturePaths(pending[i].loadResult))
      texturePaths.push_back(std::move(path));
  }

  size_t nextTexture = 0;
  for(size_t i = 0; i < uniqueModels.size(); ++i)
  {
    if(!pendingOk[i])
    {
      LOGW("ScatteredObjectsDx12: Failed to load '%s'\n", uniqueModels[i].path.string().c_str());
      continue;
    }

    // Keep roughly one chunk of decoded pixels in flight ahead of the uploader.
    if(nextTexture < texturePaths.size() && scene.prefetchedTextureCount() < kTexturePrefetchChunk / 2)
    {
      const size_t chunkEnd = std::min(texturePaths.size(), nextTexture + kTexturePrefetchChunk);
      scene.prefetchTextureFiles({texturePaths.begin() + nextTexture, texturePaths.begin() + chunkEnd}, threadCount);
      nextTexture = chunkEnd;
    }

    if(!m_loader.finishGpu(res, scene, pending[i].loadResult, options))
    {
      LOGW("ScatteredObjectsDx12: Failed to upload '%s'\n", uniqueModels[i].path.string().c_str());
      continue;
    }
    m_modelEntries.push_back(std::move(pending[i]));
  }
  scene.discardPrefetchedTextures();

  if(m_modelEntries.empty())
  {
    LOGW("ScatteredObjectsDx12: No models loaded successfully\n");
    return;
  }

  std::vector<scattered_objects_shaderio::ScatteredObjectModel> allModelData;
  allModelData.reserve(m_modelEntries.size());
  for(const ModelEntry& entry : m_modelEntries)
  {
    const GltfLoader::LoadResult&                    result = entry.loadResult;
    scattered_objects_shaderio::ScatteredObjectModel model{};
    model.blasAddress = result.blasAddress;
    model.instanceID  = result.instanceIndex;

    // Base-color texture heap slots, so the writer can read the model's mean
    // albedo straight off its 1x1 mip.  Sentinel when the model has no texture
    // or the device has no descriptor heap; the shader then skips the grading.
    model.baseColorTexSlot     = dx12::kInvalidSlot;
    model.baseColorSamplerSlot = dx12::kInvalidSlot;
    if(result.materialStartIndex < scene.materials.size())
    {
      const int32_t texIndex = scene.materials[result.materialStartIndex].pbrBaseColorTexture.index;
      if(texIndex >= 0 && size_t(texIndex) < scene.textureImageSlots.size()
         && size_t(texIndex) < scene.textureSamplerSlots.size())
      {
        model.baseColorTexSlot     = scene.textureImageSlots[texIndex];
        model.baseColorSamplerSlot = scene.textureSamplerSlots[texIndex];
      }
    }
    model.flags = entry.isFoliage ? scattered_objects_shaderio::SCATTERED_MODEL_FLAG_FOLIAGE : 0u;
    if(entry.isCliff)
      model.flags |= scattered_objects_shaderio::SCATTERED_MODEL_FLAG_CLIFF;
    // Radius of a sphere centered on the model ORIGIN, where the writer shader
    // puts it, not on the AABB center: recenterMeshesForScattering parks the
    // origin low, so the half-diagonal would undershoot and the frustum test
    // would cull visible leaves. Take the far corner instead (also feeds the
    // min-pixel-size test).
    const glm::vec3 originExtent = glm::max(glm::abs(result.aabbMin), glm::abs(result.aabbMax));
    model.boundingRadius         = std::max(0.01f, glm::length(originExtent));
    model.baseScale              = entry.modelScale;
    // Ground footprint: the horizontal half-extent only.  The scatter writer
    // fits each object to the terrain across this radius, so it must not carry
    // the model's height the way boundingRadius does.
    model.footprintRadius = std::max(0.01f, glm::length(glm::vec2(originExtent.x, originExtent.z)));

    allModelData.push_back(model);
  }

  std::vector<float> modelProbabilities;
  modelProbabilities.reserve(m_modelEntries.size());
  for(const ModelEntry& entry : m_modelEntries)
  {
    // Only used by the no-terrain-differentiation fallback below, where every
    // model shares one pool; the first rule's weight is the representative one.
    modelProbabilities.push_back(entry.assignments.empty() ? 1.0f : entry.assignments.front().probability);
  }

  // Build per-terrain-type model lists
  std::vector<scattered_objects_shaderio::ScatteredObjectModel> flatModels;
  std::vector<float>                                            flatCdf;
  m_totalGpuModels = 0;

  bool anyTerrainSpecificModels = false;
  for(const ModelEntry& entry : m_modelEntries)
  {
    for(const ModelAssignment& a : entry.assignments)
    {
      if(a.terrainTypeMask != ~0u || a.variant != ScatterVariant::eAny)
      {
        anyTerrainSpecificModels = true;
        break;
      }
    }
    if(anyTerrainSpecificModels)
      break;
  }

  // Two layouts depending on whether the scene differentiates by
  // terrain type:
  //   - per-type lists: each type gets its own contiguous block of
  //     models in `flatModels` plus its own CDF; lookups in the
  //     shader use `terrainTypeModelStart/Count`.
  //   - one common list: `terrainTypeModelStart` = 0 for every
  //     terrain type, so all types share the same model pool.
  if(anyTerrainSpecificModels && m_hasTerrainMaterialMap)
  {
    // Resolve manifest variant *names* onto the indices the material map packs
    // into its high nibble.  Types that do not declare a variant report
    // kInvalidVariant, in which case no slot is ever specialized for it.
    const TerrainDx12::TerrainVariantIndices* variantIndices =
        (res.terrainDx12 != nullptr) ? res.terrainDx12->getVariantIndices().data() : nullptr;

    for(uint32_t t = 0; t < kTerrainTypeCount; ++t)
    {
      const uint32_t typeBit = 1u << t;

      // Gather this type's rules once, split by variant.
      auto gather = [&](ScatterVariant want, std::vector<uint32_t>& outIdx, std::vector<float>& outProb) {
        for(uint32_t i = 0; i < uint32_t(allModelData.size()); ++i)
        {
          for(const ModelAssignment& a : m_modelEntries[i].assignments)
          {
            if((a.terrainTypeMask & typeBit) != 0 && a.variant == want)
            {
              outIdx.push_back(i);
              outProb.push_back(a.probability);
              break;
            }
          }
        }
      };

      std::vector<uint32_t> defaultIdx;
      std::vector<float>    defaultProb;
      gather(ScatterVariant::eAny, defaultIdx, defaultProb);

      // Which concrete variant index (if any) each named list maps to, in
      // kScatterNamedVariants order (wet, damaged, dirty).
      static_assert(kScatterNamedVariantCount == 3, "TerrainVariantIndices carries exactly wet / damaged / dirty");
      uint32_t namedSlot[kScatterNamedVariantCount] = {TerrainDx12::kInvalidVariant, TerrainDx12::kInvalidVariant,
                                                       TerrainDx12::kInvalidVariant};
      if(variantIndices != nullptr)
      {
        namedSlot[0] = variantIndices[t].wetIndex;
        namedSlot[1] = variantIndices[t].damagedIndex;
        namedSlot[2] = variantIndices[t].dirtyIndex;
      }

      // Emit one run per variant slot.  A named list *replaces* the default for
      // its variant; every other variant points at the default run, so
      // folder-authored (variant-agnostic) packs place the same models on
      // every variant.
      uint32_t defaultStart = ~0u, defaultCount = 0;
      float    defaultCdfMax = 0.0f;
      auto     emitRun       = [&](const std::vector<uint32_t>& idx, const std::vector<float>& prob, uint32_t& outStart,
                         uint32_t& outCount, float& outCdfMax) {
        outStart = m_totalGpuModels;
        for(uint32_t i : idx)
          flatModels.push_back(allModelData[i]);
        outCdfMax = buildModelCdf(prob, flatCdf);
        m_totalGpuModels += uint32_t(idx.size());
        // Zero or negative weights everywhere disable placement, as the loader documents.
        outCount = outCdfMax > 0.0f ? uint32_t(idx.size()) : 0u;
      };

      emitRun(defaultIdx, defaultProb, defaultStart, defaultCount, defaultCdfMax);

      for(uint32_t v = 0; v < kMaxVariants; ++v)
      {
        const uint32_t slot           = t * kMaxVariants + v;
        m_terrainTypeModelStart[slot] = defaultStart;
        m_terrainTypeModelCount[slot] = defaultCount;
        m_terrainTypeCdfMax[slot]     = defaultCdfMax;
      }

      for(uint32_t n = 0; n < kScatterNamedVariantCount; ++n)
      {
        if(namedSlot[n] == TerrainDx12::kInvalidVariant || namedSlot[n] >= kMaxVariants)
          continue;
        std::vector<uint32_t> idx;
        std::vector<float>    prob;
        gather(kScatterNamedVariants[n].variant, idx, prob);
        if(idx.empty())
          continue;  // no dedicated list -> keep inheriting the default run
        const uint32_t slot = t * kMaxVariants + namedSlot[n];
        emitRun(idx, prob, m_terrainTypeModelStart[slot], m_terrainTypeModelCount[slot], m_terrainTypeCdfMax[slot]);
        // Worth logging: this is the only place a manifest variant *name* turns
        // into the concrete index the material map carries, so a silent
        // mismatch here would look like "my wet models never spawn".
        LOGI(" Scatter: terrain type %u variant '%s' -> material variant %u, %u model(s) (default has %u)\n", t,
             kScatterNamedVariants[n].name, namedSlot[n], uint32_t(idx.size()), defaultCount);
      }
    }
  }
  else
  {
    flatModels       = allModelData;
    float cdfMax     = buildModelCdf(modelProbabilities, flatCdf);
    m_totalGpuModels = uint32_t(allModelData.size());

    for(uint32_t slot = 0; slot < kTypeVariantSlots; ++slot)
    {
      m_terrainTypeModelStart[slot] = 0;
      m_terrainTypeModelCount[slot] = cdfMax > 0.0f ? m_totalGpuModels : 0u;
      m_terrainTypeCdfMax[slot]     = cdfMax;
    }
  }

  // Every rule may name a variant no terrain type declares; with nothing left
  // to place, drop the models instead of creating zero-sized buffers.
  if(flatModels.empty())
  {
    LOGW("ScatteredObjectsDx12: no placement rule maps to a terrain type / variant present on this terrain\n");
    for(ModelEntry& entry : m_modelEntries)
      m_loader.unload(res, entry.loadResult);
    m_modelEntries.clear();
    return;
  }

  const uint64_t modelBufferSize = sizeof(scattered_objects_shaderio::ScatteredObjectModel) * flatModels.size();
  NVDX12_CHECK(res.allocator->createBuffer(m_modelBuffer, modelBufferSize));
  dx12::setDebugName(m_modelBuffer.buffer.Get(), "Scattered object models");
  res.memoryTracker.addResource("Scattered object models", {MemoryTracker::eDeviceBuffer, modelBufferSize});

  if(!flatCdf.empty())
  {
    const uint64_t cdfBufferSize = sizeof(float) * flatCdf.size();
    NVDX12_CHECK(res.allocator->createBuffer(m_modelCdfBuffer, cdfBufferSize));
    dx12::setDebugName(m_modelCdfBuffer.buffer.Get(), "Scattered object model CDF");
    res.memoryTracker.addResource("Scattered object model CDF", {MemoryTracker::eDeviceBuffer, cdfBufferSize});
  }

  {
    NVDX12_CHECK(res.uploader->appendBuffer(m_modelBuffer, 0, std::span(flatModels)));
    if(m_modelCdfBuffer && !flatCdf.empty())
    {
      NVDX12_CHECK(res.uploader->appendBuffer(m_modelCdfBuffer, 0, std::span(flatCdf)));
    }
    res.finishUploads();
  }
  res.uploader->releaseCompletedAllocations();

  const uint64_t shaderIOSize = sizeof(scattered_objects_shaderio::ScatteredObjectsShaderIO);
  NVDX12_CHECK(res.allocator->createBuffer(m_shaderIOBuffer, shaderIOSize));
  dx12::setDebugName(m_shaderIOBuffer.buffer.Get(), "Scattered objects ShaderIO");
  res.memoryTracker.addResource("Scattered objects ShaderIO", {MemoryTracker::eDeviceBuffer, shaderIOSize});

  // Farthest any prop of each (type, variant) slot can reach before the reach
  // scale (ScatteredObjectsShaderIO::slotPropReach), cliff props included,
  // foliage not: the writer skips cells beyond the scatter radius past this.
  // The per-type reach multiplier is left at its 1.0 maximum, since the panel
  // can raise it after this is built.
  {
    const float        variance = std::clamp(info.scaleVariance, 0.0f, 1.0f);
    std::vector<float> slotReach(kTypeVariantSlots, 0.0f);
    for(uint32_t slot = 0; slot < kTypeVariantSlots; ++slot)
    {
      const uint32_t start = m_terrainTypeModelStart[slot];
      const uint32_t count = m_terrainTypeModelCount[slot];
      for(uint32_t i = start; i < start + count && i < flatModels.size(); ++i)
      {
        const auto& m = flatModels[i];
        if((m.flags & scattered_objects_shaderio::SCATTERED_MODEL_FLAG_FOLIAGE) != 0u)
          continue;
        slotReach[slot] = std::max(slotReach[slot], m.boundingRadius * m.baseScale * (1.0f + variance));
      }
    }
    const uint64_t bytes = sizeof(float) * slotReach.size();
    NVDX12_CHECK(res.allocator->createBuffer(m_slotPropReachBuffer, bytes));
    dx12::setDebugName(m_slotPropReachBuffer.buffer.Get(), "Scattered objects slot prop reach");
    res.memoryTracker.addResource("Scattered objects slot prop reach", {MemoryTracker::eDeviceBuffer, bytes});
    NVDX12_CHECK(res.uploader->appendBuffer(m_slotPropReachBuffer, 0, std::span(slotReach)));
    res.finishUploads();
    res.uploader->releaseCompletedAllocations();
  }

  // The counter is written by the shader on the device and copied into a
  // readback buffer, mapped for its lifetime, at the end of writeInstances.
  const uint64_t scatterCountSize = sizeof(uint32_t);
  NVDX12_CHECK(res.allocator->createBuffer(m_scatterCountDevice, scatterCountSize));
  dx12::setDebugName(m_scatterCountDevice.buffer.Get(), "Scattered objects count (device)");
  NVDX12_CHECK(res.allocator->createBuffer(m_scatterCountHost, scatterCountSize, D3D12_RESOURCE_FLAG_NONE,
                                           dx12::MemoryUsage::eHostReadback));
  dx12::setDebugName(m_scatterCountHost.buffer.Get(), "Scattered objects count (host)");
  m_scatterCountMapped = reinterpret_cast<uint32_t*>(m_scatterCountHost.mapping);
  res.memoryTracker.addResource("Scattered objects count (device)", {MemoryTracker::eDeviceBuffer, scatterCountSize});
  res.memoryTracker.addResource("Scattered objects count (host)", {MemoryTracker::eHostBuffer, scatterCountSize});

  const uint64_t claimBufferSize = sizeof(uint64_t) * m_hashTableCapacity;
  NVDX12_CHECK(res.allocator->createBuffer(m_slotClaimBuffer, claimBufferSize));
  dx12::setDebugName(m_slotClaimBuffer.buffer.Get(), "Scattered objects slot claim table");
  // 0xFF...FF is the empty-slot sentinel matching the `SLOT_EMPTY`
  // constant in the writer shader; the persistence across frames means
  // the table is never re-cleared after init.
  {
    dx12::ScopeCommandList cmd(*res.context);
    dx12::cmdFillBuffer(cmd, *res.context, m_slotClaimBuffer, 0, claimBufferSize, 0xFFFFFFFFu);
  }
  res.memoryTracker.addResource("Scattered objects slot claim table", {MemoryTracker::eDeviceBuffer, claimBufferSize});

  // Per-slot rotation vector from last frame, so foliage reports real motion
  // instead of reading as static geometry to DLSS. Zeroed at init: a zero
  // rotation vector is the identity, so a slot with no history reports no
  // motion, which is what a newly appeared instance should do.
  const uint64_t prevRotationSize = sizeof(float) * 4 * m_hashTableCapacity;
  NVDX12_CHECK(res.allocator->createBuffer(m_playerWakePrevRotation, prevRotationSize));
  dx12::setDebugName(m_playerWakePrevRotation.buffer.Get(), "Scattered objects wake previous rotation");
  {
    dx12::ScopeCommandList cmd(*res.context);
    dx12::cmdFillBuffer(cmd, *res.context, m_playerWakePrevRotation, 0, prevRotationSize, 0u);
  }
  res.memoryTracker.addResource("Scattered objects wake previous rotation", {MemoryTracker::eDeviceBuffer, prevRotationSize});

  const uint32_t bitmapWords      = (m_hashTableCapacity + 31u) / 32u;
  const uint64_t bitmapBufferSize = sizeof(uint32_t) * bitmapWords;
  NVDX12_CHECK(res.allocator->createBuffer(m_activeBitmapBuffer, bitmapBufferSize));
  dx12::setDebugName(m_activeBitmapBuffer.buffer.Get(), "Scattered objects active bitmap");
  res.memoryTracker.addResource("Scattered objects active bitmap", {MemoryTracker::eDeviceBuffer, bitmapBufferSize});

  if(!initPipelines(res))
  {
    LOGE("ScatteredObjectsDx12::initPipelines failed\n");
  }
}

void ScatteredObjectsDx12::deinit(Resources& res)
{
  res.context->waitIdle();

  for(ModelEntry& entry : m_modelEntries)
  {
    m_loader.unload(res, entry.loadResult);
  }
  m_modelEntries.clear();

  deinitPipelines(res);
  res.allocator->destroyBuffer(m_slotPropReachBuffer);
  m_slotPropReachBuffer = {};
  res.allocator->destroyBuffer(m_modelBuffer);
  res.allocator->destroyBuffer(m_modelCdfBuffer);
  res.allocator->destroyBuffer(m_scatterCountDevice);
  res.allocator->destroyBuffer(m_scatterCountHost);
  res.allocator->destroyBuffer(m_shaderIOBuffer);
  res.allocator->destroyBuffer(m_slotClaimBuffer);
  res.allocator->destroyBuffer(m_activeBitmapBuffer);
  res.allocator->destroyBuffer(m_playerWakePrevRotation);
  m_modelBuffer            = {};
  m_modelCdfBuffer         = {};
  m_scatterCountDevice     = {};
  m_scatterCountHost       = {};
  m_shaderIOBuffer         = {};
  m_slotClaimBuffer        = {};
  m_activeBitmapBuffer     = {};
  m_playerWakePrevRotation = {};
  m_maxInstances           = 0;
  m_hashTableCapacity      = 0;
  m_totalGpuModels         = 0;
  m_scatterCountMapped     = nullptr;
  m_hasTerrainMaterialMap  = false;
  m_effectiveCellSize      = 1.0f;
  m_effectiveRadius        = 0.0f;
  m_forceRewrite           = true;
  m_reachScale             = 1.0f;
  m_effectiveGridRadius    = 0;
  for(uint32_t slot = 0; slot < kTypeVariantSlots; ++slot)
  {
    m_terrainTypeModelStart[slot] = 0;
    m_terrainTypeModelCount[slot] = 0;
    m_terrainTypeCdfMax[slot]     = 0.0f;
  }
  for(uint32_t t = 0; t < kTerrainTypeCount; ++t)
    m_terrainTypeDensityMultiplier[t] = 1.0f;
}

bool ScatteredObjectsDx12::initPipelines(Resources& res)
{
  // Global root signature; the host pushes a ScatteredObjectsPush per
  // dispatch, and the shader reaches the ShaderIO buffer by address and the
  // terrain maps through heap slots.
  if(!res.rebuildComputePipeline(m_pipeline, "scene/scattered_objects_write_instances.comp.hlsl"))
  {
    LOGE("ScatteredObjectsDx12: Failed to create the scattered_objects_write_instances pipeline\n");
    return false;
  }
  return true;
}

void ScatteredObjectsDx12::deinitPipelines(Resources& /*res*/)
{
  m_pipeline.Reset();
}

// Close the loop on scatter budget use.
//
// An open-loop estimate (expected instances from radius, density and
// frustum/falloff factors) is easily an order of magnitude off, and would clamp
// the radius while only a fraction of the budget is in use, culling objects far
// closer than necessary.
//
// The GPU already reports what it placed, so use that instead.  sizeCullPixels
// and the per-type / contrast multipliers set each object's reach RELATIVE to
// the others; this sets the overall scale so the budget is spent, whatever the
// model mix, density or field of view turn out to be.
void ScatteredObjectsDx12::updateReachScale(bool enabled)
{
  if(m_scatterCountMapped == nullptr || m_maxInstances == 0 || !enabled)
    return;

  const uint32_t measured = *m_scatterCountMapped;
  // Zero placed is the emptiest budget there is, not a reason to hold: from high
  // enough nothing is within reach, and holding here would keep it so until the
  // camera came back down -- every prop then popping in at once.

  // Leave headroom: a camera turn can swing the count sharply, and overshoot
  // fills the hash table toward claim failures, which drop instances that flicker.
  constexpr float kTarget = 0.85f;
  constexpr float kLow    = 0.72f;
  constexpr float kHigh   = 0.93f;

  const float used = std::max(float(measured), 1.0f) / float(m_maxInstances);
  if(used > kLow && used < kHigh)
    return;  // deadband, so the cutoff is not permanently drifting

  // Instance count goes with reach^2, so the correction is a square root.
  const float ratio   = std::clamp(kTarget / used, 0.25f, 4.0f);
  const float desired = m_reachScale * std::sqrt(ratio);

  // Asymmetric: back off an overshoot quickly because it heads for dropped instances,
  // grow into headroom slowly because a moving cutoff reads as objects fading in.
  const float rate = (desired < m_reachScale) ? 0.20f : 0.02f;
  m_reachScale     = std::clamp(m_reachScale + (desired - m_reachScale) * rate, 0.1f, 16.0f);
}

// Per-frame entry point: three sequential dispatches of the
// scattered objects writer shader (clear / scatter / cleanup).  The
// hash table buffers persist across frames so an instance keeps the
// same slot while it is in view — this is critical for motion
// vectors, which require stable instance IDs.
void ScatteredObjectsDx12::writeInstances(dx12::CommandList cmd, Resources& res, const InstanceWriteInfo& info, dx12::ProfilerGpuTimer* profiler)
{
  if(!m_pipeline || m_modelEntries.empty() || m_maxInstances == 0)
    return;

  const float clampedDensity = std::max(m_targetDensity, 0.01f);
  const float cellSize       = std::sqrt(m_spawnProbability / clampedDensity);

  // The radius is simply what was asked for.  What keeps the instance count
  // inside the budget is updateReachScale, which measures rather than predicts.
  updateReachScale(info.enabled);
  const float effectiveRadius = std::max(m_desiredRadius, 1.0f);
  // Props reach further than foliage; the grid spans the larger of the two.
  const float propRadius = std::max(effectiveRadius, m_desiredPropRadius);

  // The place pass is a 1D dispatch over every grid cell, so the grid must fit
  // in D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION groups. At the densest
  // slider settings a large radius would exceed it; the grid (and so the
  // scattered area) is truncated instead.
  constexpr uint32_t kMaxGridWidth = 4095u;
  constexpr uint64_t kMaxGridThreads =
      uint64_t(D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION) * scattered_objects_shaderio::SCATTER_WORKGROUP_SIZE;
  static_assert(uint64_t(kMaxGridWidth) * kMaxGridWidth <= kMaxGridThreads, "the scatter grid must fit in one dispatch dimension");

  const float    gridRadiusCells = std::ceil(propRadius / std::max(cellSize, 0.001f));
  const uint32_t gridRadius      = uint32_t(std::min(gridRadiusCells, float((kMaxGridWidth - 1u) / 2u)));
  const uint32_t gridWidth       = gridRadius * 2u + 1u;
  const uint32_t gridCells       = gridWidth * gridWidth;

  m_effectiveCellSize   = cellSize;
  m_effectiveRadius     = effectiveRadius;
  m_effectiveGridRadius = gridRadius;

  scattered_objects_shaderio::ScatteredObjectsShaderIO shaderIO{};
  shaderIO.eyePosition                  = info.eyePosition;
  shaderIO.radius                       = effectiveRadius;
  shaderIO.writeInstances               = info.instanceWrites;
  shaderIO.writeInstancesCounterAddress = info.instanceWriteCountAddress;
  shaderIO.perInstanceIndexMetadata     = info.perInstanceIndexMetadata;
  shaderIO.models                       = m_modelBuffer.address;
  shaderIO.modelCdf                     = m_modelCdfBuffer.address;
  shaderIO.scatterInstanceCount         = m_scatterCountDevice.address;
  shaderIO.modelCount                   = m_totalGpuModels;
  shaderIO.baseUniqueInstanceIndex      = m_info.uniqueInstanceStart;
  shaderIO.gridRadius                   = gridRadius;
  shaderIO.seed                         = m_info.seed;
  shaderIO.cellSize                     = cellSize;
  shaderIO.density                      = m_spawnProbability;
  shaderIO.foliageClumpSize             = m_foliageClumpSize;
  shaderIO.foliageClumpStrength         = std::clamp(m_foliageClumpStrength, 0.0f, 1.0f);
  shaderIO.propClumpSize                = m_propClumpSize;
  shaderIO.propClumpStrength            = std::clamp(m_propClumpStrength, 0.0f, 1.0f);
  // Props are only written when they change: a new cell size or new prop clumps
  // move them without changing their claim, so every one is rewritten then.
  const bool placementChanged = cellSize != m_writtenCellSize || shaderIO.propClumpSize != m_writtenPropClumpSize
                                || shaderIO.propClumpStrength != m_writtenPropClumpGain;
  shaderIO.forceRewrite          = (m_forceRewrite || placementChanged) ? 1u : 0u;
  m_forceRewrite                 = false;
  m_writtenCellSize              = cellSize;
  m_writtenPropClumpSize         = shaderIO.propClumpSize;
  m_writtenPropClumpGain         = shaderIO.propClumpStrength;
  shaderIO.scaleFadeBandWidth    = std::clamp(m_scaleFadeBandWidth, 0.01f, 1.0f);
  shaderIO.minPixelSize          = m_info.minPixelSize;
  shaderIO.sizeCullPixels        = std::max(m_sizeCullPixels, 0.25f);
  shaderIO.contrastReachStrength = std::clamp(m_contrastReachStrength, 0.0f, 1.0f);
  shaderIO.reachScale            = m_reachScale;
  for(uint32_t t = 0; t < kTerrainTypeCount; ++t)
    shaderIO.terrainTypeReachMultiplier[t] = std::clamp(m_terrainTypeReachMultiplier[t], 0.05f, 1.0f);
  shaderIO.projScaleY                  = info.projScaleY;
  shaderIO.viewportHeight              = info.viewportHeight;
  shaderIO.scaleVariance               = std::clamp(m_info.scaleVariance, 0.0f, 1.0f);
  shaderIO.hitGroupIndex               = m_info.hitGroupIndex;
  shaderIO.enabled                     = info.enabled ? 1u : 0u;
  shaderIO.terrainSize                 = m_info.terrainSize;
  shaderIO.terrainHeightScale          = m_info.terrainHeightScale;
  shaderIO.frustumOverscan             = m_info.frustumOverscan;
  shaderIO.viewProjection              = info.viewProjection;
  shaderIO.tlasInstanceDescriptors     = info.tlasInstanceDescriptors;
  shaderIO.useRegularTlas              = info.useRegularTlas ? 1u : 0u;
  shaderIO.hasTerrainMaterialMap       = m_hasTerrainMaterialMap ? 1u : 0u;
  shaderIO.timeMs                      = info.timeMs;
  shaderIO.windStrength                = info.windStrength;
  shaderIO.windMode                    = info.windMode;
  shaderIO.playerWake                  = info.playerWake;
  shaderIO.playerWakeGroundScale       = info.playerWakeGroundScale;
  shaderIO.playerWakeGroundRadiusScale = info.playerWakeGroundRadiusScale;
  shaderIO.playerWakeMaxPatchFootprint = info.playerWakeMaxPatchFootprint;
  shaderIO.windResolutionX             = info.windResolution.x;
  shaderIO.windResolutionZ             = info.windResolution.y;
  shaderIO.sceneBufferAddress          = info.sceneBufferAddress;
  shaderIO.bindlessTextureSlotsAddress = info.bindlessTextureSlotsAddress;
  shaderIO.bindlessTextureCount        = info.bindlessTextureCount;
  shaderIO.slotClaimTable              = m_slotClaimBuffer.address;
  shaderIO.activeBitmap                = m_activeBitmapBuffer.address;
  shaderIO.playerWakePrevRotation      = m_playerWakePrevRotation.address;
  shaderIO.hashTableCapacity           = m_hashTableCapacity;
  shaderIO.slotPropReach               = m_slotPropReachBuffer.address;
  if(res.terrainDx12 != nullptr)
  {
    shaderIO.terrainTessViewPos   = res.terrainDx12->getTessViewPos();
    shaderIO.terrainTessRate      = res.terrainDx12->getTessRate();
    shaderIO.terrainMinEdgeLength = res.terrainDx12->getMinEdgeLength();
  }

  for(uint32_t slot = 0; slot < kTypeVariantSlots; ++slot)
  {
    shaderIO.terrainTypeModelStart[slot] = m_terrainTypeModelStart[slot];
    shaderIO.terrainTypeModelCount[slot] = m_terrainTypeModelCount[slot];
    shaderIO.terrainTypeCdfMax[slot]     = m_terrainTypeCdfMax[slot];
    // Density is authored per terrain type; every variant of a type shares it.
    shaderIO.terrainTypeDensityMultiplier[slot] = m_terrainTypeDensityMultiplier[slot / kMaxVariants];
  }
  shaderIO.maxTypeDensityMultiplier = 1.0f;
  for(uint32_t t = 0; t < kTerrainTypeCount; ++t)
    shaderIO.maxTypeDensityMultiplier = std::max(shaderIO.maxTypeDensityMultiplier, m_terrainTypeDensityMultiplier[t]);

  // The grid may have been truncated to fit one dispatch: props go no further
  // than it reaches.
  shaderIO.propRadius   = std::max(shaderIO.radius, std::min(propRadius, float(gridRadius) * cellSize));
  m_effectivePropRadius = shaderIO.propRadius;

  // DXFOREST_SCATTER_STATS: log the budget state every 60 frames, for headless
  // runs that cannot read the panel.
  static const bool logStats = std::getenv("DXFOREST_SCATTER_STATS") != nullptr;
  static uint32_t   logFrame = 0;
  if(logStats && (logFrame++ % 60u) == 0u)
    LOGI("Scatter stats: %u / %u instances, reach scale %.2f, radius %.0f m, prop radius %.0f m\n",
         (m_scatterCountMapped ? *m_scatterCountMapped : 0u), m_maxInstances, m_reachScale, m_effectiveRadius, m_effectivePropRadius);

  // Upload the ShaderIO block through the inline upload ring.
  dx12::cmdUpdateBuffer(cmd, *res.context, m_shaderIOBuffer, 0, sizeof(shaderIO), &shaderIO);
  dx12::cmdMemoryBarrier(cmd);

  // Re-assert the heap binding: earlier passes in the frame (ImGui, DLSS)
  // can have changed the bound descriptor heaps.
  assert(res.resourceHeap != nullptr && "ScatteredObjectsDx12 requires the descriptor heap.");
  assert(res.terrainDx12 != nullptr && "ScatteredObjectsDx12 needs TerrainDx12 for heap-slot lookup.");
  res.resourceHeap->cmdBind(cmd);

  cmd->SetPipelineState(m_pipeline.Get());

  scattered_objects_shaderio::ScatteredObjectsPush push{};
  push.ioAddress              = m_shaderIOBuffer.address;
  push.heightMapTexSlot       = res.terrainDx12->getHeightMapSlot();
  push.heightMapSamplerSlot   = res.terrainDx12->getHeightMapSamplerSlot();
  push.materialMapTexSlot     = res.terrainDx12->getMaterialMapSlot();
  push.albedoMapTexSlot       = res.terrainDx12->getAlbedoMapSlot();
  push.albedoMapSamplerSlot   = res.terrainDx12->getAlbedoMapSamplerSlot();
  push.materialMapSamplerSlot = res.terrainDx12->getMaterialMapSamplerSlot();
  push.waterSurfaceTexSlot    = res.terrainDx12->getWaterSurfaceSlot();

  constexpr uint32_t kGroupSize    = scattered_objects_shaderio::SCATTER_WORKGROUP_SIZE;
  const uint32_t     bitmapWords   = (m_hashTableCapacity + 31u) / 32u;
  const uint32_t     bitmapThreads = (bitmapWords + kGroupSize - 1u) / kGroupSize;
  const uint32_t     hashThreads   = (m_hashTableCapacity + kGroupSize - 1u) / kGroupSize;

  // Pass 0 — Clear: only the active-bitmap and instance counter
  // are cleared.  The slot-claim table is kept (persistent) so
  // re-visited cells map back to the same slot.
  {
    nvutils::ProfilerTimeline::FrameSectionID sec =
        profiler ? profiler->cmdFrameBeginSection(cmd, "Scatter Clear") : nvutils::ProfilerTimeline::FrameSectionID{};
    push.passId = 0;
    res.cmdPushData(cmd, push);
    cmd->Dispatch(bitmapThreads, 1, 1);
    if(profiler)
      profiler->cmdFrameEndSection(cmd, sec);
  }

  dx12::cmdMemoryBarrier(cmd);

  // Pass 1 — Scatter: dispatched over `gridWidth² / SCATTER_WORKGROUP_SIZE`
  // workgroups; each thread tests one cell against the spawn
  // probability + terrain mask, hashes its (x,z) into the slot
  // table, and writes a (P)TLAS instance descriptor on success.
  {
    nvutils::ProfilerTimeline::FrameSectionID sec =
        profiler ? profiler->cmdFrameBeginSection(cmd, "Scatter Place") : nvutils::ProfilerTimeline::FrameSectionID{};
    push.passId = 1;
    res.cmdPushData(cmd, push);
    cmd->Dispatch((gridCells + kGroupSize - 1u) / kGroupSize, 1, 1);
    if(profiler)
      profiler->cmdFrameEndSection(cmd, sec);
  }

  dx12::cmdMemoryBarrier(cmd);

  // Pass 2 — Cleanup: every slot that wasn't claimed this frame
  // gets a "removed" instance descriptor so the (P)TLAS knows the
  // entry is gone.  Without this, an off-screen instance would
  // linger as stale geometry.
  {
    nvutils::ProfilerTimeline::FrameSectionID sec =
        profiler ? profiler->cmdFrameBeginSection(cmd, "Scatter Cleanup") : nvutils::ProfilerTimeline::FrameSectionID{};
    push.passId = 2;
    res.cmdPushData(cmd, push);
    cmd->Dispatch(hashThreads, 1, 1);
    if(profiler)
      profiler->cmdFrameEndSection(cmd, sec);
  }

  // Final barrier + counter readback into the host-mapped buffer.
  dx12::cmdMemoryBarrier(cmd);
  dx12::cmdCopyBuffer(cmd, m_scatterCountDevice, 0, m_scatterCountHost, 0, sizeof(uint32_t));
}

void ScatteredObjectsDx12::onUIRender()
{
  if(ImGui::CollapsingHeader("Scattered objects"))
  {
    // AlwaysClamp: the per-frame scatter grid grows with radius / cell size squared.
    ImGui::SliderFloat("Max distance (m)", &m_desiredRadius, 10.0f, kMaxRadius, "%.0f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::SliderFloat("Prop max distance (m)", &m_desiredPropRadius, 10.0f, kMaxPropRadius, "%.0f", ImGuiSliderFlags_AlwaysClamp);
    if(ImGui::IsItemHovered())
      ImGui::SetTooltip(
          "How far props (stones, branches, slabs) may be placed. Foliage stops at Max\n"
          "distance; props are sparse enough to go further, so each fades by its own size\n"
          "and contrast instead of all ending at one line. Limited by the grid the scatter\n"
          "pass can dispatch (about 1 km at the default cell size).");
    ImGui::SliderFloat("Target density (obj/m\xc2\xb2)", &m_targetDensity, 0.05f, kMaxDensity, "%.2f",
                       ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);

    ImGui::SliderFloat("Foliage clump size (m)", &m_foliageClumpSize, 0.5f, 40.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
    if(ImGui::IsItemHovered())
      ImGui::SetTooltip("Patch wavelength for foliage models. Props use the Prop clump settings below.");
    ImGui::SliderFloat("Foliage clump strength", &m_foliageClumpStrength, 0.0f, 1.0f, "%.2f");
    if(ImGui::IsItemHovered())
      ImGui::SetTooltip(
          "0 = foliage scattered uniformly, 1 = tight patches with bare ground between.\n"
          "Clumping thins the foliage between patches; it does not add any.");

    ImGui::SliderFloat("Prop clump size (m)", &m_propClumpSize, 0.5f, 40.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
    if(ImGui::IsItemHovered())
      ImGui::SetTooltip(
          "Scatter wavelength for props (stones, twigs, branches), on its own field so it does not\n"
          "line up with the foliage patches.");
    ImGui::SliderFloat("Prop clump strength", &m_propClumpStrength, 0.0f, 1.0f, "%.2f");
    if(ImGui::IsItemHovered())
      ImGui::SetTooltip(
          "0 = props scattered uniformly. Keep this well below the foliage value: stones gather,\n"
          "but they do not grow in beds the way herbs do.");

    ImGui::SliderFloat("Distance fade band", &m_scaleFadeBandWidth, 0.05f, 1.0f, "%.2f x reach");
    ImGui::SetItemTooltip(
        "How far before its spawn cutoff an instance starts shrinking, as a fraction of its own\n"
        "reach (its size-based cull distance, at most Max distance). Wider = earlier, gentler\n"
        "shrink and less visible pop-in; narrower = objects hold full size longer, then go quickly.");
    ImGui::SliderFloat("Fade-out size (px)", &m_sizeCullPixels, 0.5f, 48.0f, "%.1f");
    ImGui::SetItemTooltip(
        "On-screen diameter at which an object has finished fading out. Each instance's cull distance "
        "comes from its own projected size, so boulders reach much further than pebbles and everything "
        "leaves at the same apparent size. Larger = everything culls closer.");
    ImGui::SliderFloat("Contrast grading", &m_contrastReachStrength, 0.0f, 1.0f, "%.2f");
    ImGui::SetItemTooltip(
        "Shortens the reach of objects whose albedo matches the ground under them, and spends that "
        "budget on the ones that stand out. 0 disables it.");

    if(ImGui::TreeNode("Far range by terrain type"))
    {
      static_assert(std::size(app_common::kTerrainTypeNames) == kTerrainTypeCount, "terrain type name table out of sync");
      ImGui::TextWrapped("Scales each type's reach. Distance is worth more on ground and road than under your feet.");
      for(uint32_t t = 0; t < kTerrainTypeCount; ++t)
        ImGui::SliderFloat(app_common::kTerrainTypeNames[t].displayName, &m_terrainTypeReachMultiplier[t], 0.05f, 1.0f, "%.2f");
      ImGui::TreePop();
    }

    ImGui::Separator();

    // The budget is a target: the hash table (and the instance range behind it)
    // holds twice as many, so instances over budget are still rendered.
    const uint32_t active    = getLastWrittenInstanceCount();
    const uint32_t gridWidth = m_effectiveGridRadius * 2u + 1u;
    const uint64_t gridCells = uint64_t(gridWidth) * uint64_t(gridWidth);

    ImGui::Text("Cell size: %.3f m  |  Effective radius: %.0f m (props %.0f m)", m_effectiveCellSize, m_effectiveRadius,
                m_effectivePropRadius);
    ImGui::Text("Grid cells: %llu (%u radius)", gridCells, m_effectiveGridRadius);
    ImGui::Text("Active instances: %u / %u budget  |  Hash table: %u", active, m_maxInstances, m_hashTableCapacity);
    ImGui::Text("Reach scale: %.2fx (auto, targets 85%% of budget)", m_reachScale);
    if(active > m_maxInstances)
      ImGui::TextColored(app_ui::uiColor(1.f, 0.6f, 0.f), "Over budget by %u", active - m_maxInstances);
    ImGui::Text("Models loaded: %d (GPU: %u)", int32_t(m_modelEntries.size()), m_totalGpuModels);

    if(m_hasTerrainMaterialMap)
    {
      for(uint32_t t = 0; t < kTerrainTypeCount; ++t)
      {
        // Default-variant slot of each terrain type (see m_terrainTypeModelCount layout).
        const uint32_t count = m_terrainTypeModelCount[t * kMaxVariants];
        if(count > 0)
          ImGui::Text("  %s: %u models", app_common::kTerrainTypeNames[t].displayName, count);
      }
    }
  }
}
