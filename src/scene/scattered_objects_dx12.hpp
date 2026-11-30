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

#pragma once

#include <algorithm>
#include <vector>
#include <string>
#include <filesystem>

#include "resources.hpp"
#include "scene_dx12.hpp"
#include "gltf_loader.hpp"
#include "scattered_objects_loader.hpp"
#include "shaders/scene/player_wake_shaderio.h"
#include "dx12/dx12_profiler.hpp"
#include "shaders/terrain/terrain_type_defs.h"

// Procedural scattering of arbitrary GLTF objects around the camera.
//
// Cadence:
//   - `init` once on scene load: each entry in `models` is loaded via
//     `GltfLoader` (sharing buffers / textures / BLAS with `SceneDx12`)
//     and registered in `m_modelEntries`.  The hash-table-backed slot
//     allocator is sized from `estimateMaxInstances`.
//   - `writeInstances` every frame: dispatches
//     `shaders/scene/scattered_objects_write_instances.comp.hlsl`,
//     which iterates a 2D grid around the eye, hashes each cell into
//     `m_slotClaimBuffer`, applies terrain-type filtering and frustum +
//     LOD culling, and emits (P)TLAS instance descriptors.
//   - The hash table (`m_slotClaimBuffer` + `m_activeBitmapBuffer`)
//     persists across frames so that an instance keeps the same slot
//     while it is in view (stable instance IDs are required for motion
//     vectors).
class ScatteredObjectsDx12
{
public:
  struct InitInfo
  {
    uint32_t uniqueInstanceStart = 0;
    uint32_t hitGroupIndex       = 0;
    uint32_t maxInstances        = 0;
    uint32_t seed                = 0;

    float radius          = 0.0f;
    float cellSize        = 0.0f;
    float density         = 0.0f;
    float minPixelSize    = 0.0f;
    float scaleVariance   = 0.0f;
    float frustumOverscan = 0.0f;

    // Heightmap / material-map / water-surface-height descriptors are
    // reached through the descriptor heap; writeInstances queries the slots
    // from res.terrainDx12 per dispatch.  Whether a material map exists is
    // derived host-side (m_hasTerrainMaterialMap), so the shader can skip the
    // material lookup without one.
    glm::vec2   terrainSize        = {};
    float       terrainHeightScale = 0.0f;
  };

  struct InstanceWriteInfo
  {
    glm::vec3  eyePosition;
    glm::mat4  viewProjection{1.0f};
    float      projScaleY     = 1.0f;
    float      viewportHeight = 1.0f;
    float      timeMs         = 0.0f;
    float      windStrength   = 0.0f;
    uint32_t   windMode       = 0;  // 0 = random breeze (cheap), 1 = sample the `WindDx12` plant-deflection grid
    glm::uvec2 windResolution = {0, 0};

    // Trail of recent player positions; the same block the forest instance
    // write receives, so canopy and ground cover react to one shared wake.
    player_wake_shaderio::PlayerWake playerWake                  = {};
    float                            playerWakeGroundScale       = 1.f;
    float                            playerWakeGroundRadiusScale = 1.f;
    float                            playerWakeMaxPatchFootprint = 0.58f;
    uint64_t                         sceneBufferAddress          = 0;
    uint64_t                         bindlessTextureSlotsAddress = 0;
    uint32_t                         bindlessTextureCount        = 0;
    uint64_t                         instanceWriteCountAddress;
    uint64_t                         instanceWrites;
    uint64_t                         perInstanceIndexMetadata;
    bool                             enabled                 = true;
    uint64_t                         tlasInstanceDescriptors = 0;
    bool                             useRegularTlas          = false;
  };

  void init(Resources&                             res,
            const InitInfo&                        info,
            SceneDx12&                             scene,
            const std::vector<ScatteredModelInfo>& models,
            const float*                           perTerrainDensityMultipliers = nullptr);
  void deinit(Resources& res);

  void writeInstances(dx12::CommandList cmd, Resources& res, const InstanceWriteInfo& info, dx12::ProfilerGpuTimer* profiler = nullptr);
  // The next writeInstances rewrites every instance: the acceleration structure
  // lost the props that are only written when they change.
  void requestRewrite() { m_forceRewrite = true; }

  void onUIRender();

  bool     hasModels() const { return !m_modelEntries.empty(); }
  uint32_t getMaxInstancesInGlobalPartition() const { return m_hashTableCapacity; }
  uint32_t getLastWrittenInstanceCount() const;

  float getDesiredRadius() const { return m_desiredRadius; }
  // Radius and density bound the per-frame scatter grid ((2 radius / cell size)^2
  // threads), so the setters keep them within 1-1000 m and 0.01-50 objects per
  // square meter (docs/REFERENCE.md).
  static constexpr float kMaxRadius  = 1000.0f;
  // Props only; the grid the writer can dispatch caps it further (4095 cells wide).
  static constexpr float kMaxPropRadius = 2000.0f;
  static constexpr float kMaxDensity = 50.0f;
  void                   setDesiredRadius(float r) { m_desiredRadius = std::clamp(r, 1.0f, kMaxRadius); }
  // Used only when init() is handed a non-positive cellSize and so cannot
  // derive the density; equals the configured default
  // (kDefaultScatterDensity / kDefaultScatterCellSizeMeters^2 in app_config.hpp).
  static constexpr float kFallbackTargetDensity = 3.0f;

  float getTargetDensity() const { return m_targetDensity; }
  void  setTargetDensity(float d) { m_targetDensity = std::clamp(d, 0.01f, kMaxDensity); }

  float getFoliageClumpSize() const { return m_foliageClumpSize; }
  void  setFoliageClumpSize(float s) { m_foliageClumpSize = s; }
  float getFoliageClumpStrength() const { return m_foliageClumpStrength; }
  void  setFoliageClumpStrength(float s) { m_foliageClumpStrength = s; }
  float getPropClumpSize() const { return m_propClumpSize; }
  void  setPropClumpSize(float s) { m_propClumpSize = s; }
  float getPropClumpStrength() const { return m_propClumpStrength; }
  void  setPropClumpStrength(float s) { m_propClumpStrength = s; }

  // Frustum- and falloff-aware budget estimation for the maximum slider density.
  static uint32_t estimateMaxInstances(float radius, float spawnProbability, float frustumOverscan);

  // Drive `m_reachScale` from the instance count the previous frame produced:
  // closed-loop on the measured count, because an open-loop estimate of it is
  // easily an order of magnitude off for a given model set and would clamp the
  // radius long before the budget is anywhere near spent.
  void updateReachScale(bool enabled);

  // Slot count of the stable-instance hash table. Also the number of unique
  // instance IDs the caller must reserve, since the writer shader turns a slot
  // index straight into an instance ID.
  static uint32_t hashTableCapacityFor(uint32_t maxInstances) { return 2u * maxInstances; }

private:
  [[nodiscard]] bool initPipelines(Resources& res);
  void               deinitPipelines(Resources& res);

  // One placement rule for a model: which terrain types, which material variant,
  // and with what selection weight.  A model shared by several terrain types
  // carries several assignments but is still loaded (and BLAS-built) once.
  struct ModelAssignment
  {
    uint32_t       terrainTypeMask = ~0u;
    ScatterVariant variant         = ScatterVariant::eAny;
    float          probability     = 1.0f;
  };

  struct ModelEntry
  {
    GltfLoader::LoadResult       loadResult;
    bool                         isFoliage  = false;
    bool                         isCliff    = false;
    float                        modelScale = 1.0f;
    std::vector<ModelAssignment> assignments;
  };

  InitInfo m_info;

  GltfLoader              m_loader;
  std::vector<ModelEntry> m_modelEntries;

  dx12::Buffer m_shaderIOBuffer;
  dx12::Buffer m_modelBuffer;
  dx12::Buffer m_modelCdfBuffer;      // per-terrain-type CDF used to pick a model from the cell hash
  dx12::Buffer m_scatterCountDevice;  // GPU-written instance counter
  dx12::Buffer m_scatterCountHost;    // host-visible mirror of `m_scatterCountDevice` for CPU readback
  dx12::Buffer m_slotClaimBuffer;     // hash table: cell hash -> claimed slot id (persistent across frames)
  dx12::Buffer m_activeBitmapBuffer;  // 1 bit per slot: set if the slot was claimed this frame; used for slot reclamation
  // Per-slot rotation vector (axis * angle) from last frame; see
  // ScatteredObjectsShaderIO::playerWakePrevRotation for why this is keyed on
  // the slot rather than stored per instance.
  dx12::Buffer m_playerWakePrevRotation;

  // ScatteredObjectsShaderIO::slotPropReach: per (type, variant) slot, the
  // largest static reach of its props, so the writer can skip cells beyond the
  // scatter radius that no prop of that ground could reach.
  dx12::Buffer m_slotPropReachBuffer;

  // Runs on the global root signature. Heap slots for
  // the terrain maps are owned by TerrainDx12 and queried per dispatch.
  dx12::ComPtr<ID3D12PipelineState> m_pipeline;

  uint32_t  m_maxInstances       = 0;
  uint32_t  m_hashTableCapacity  = 0;
  uint32_t  m_totalGpuModels     = 0;
  uint32_t* m_scatterCountMapped = nullptr;

  // Runtime-adjustable parameters (UI sliders)
  float m_desiredRadius = 200.0f;
  // How far props are placed (>= m_desiredRadius); 2x the scatter radius at init.
  float m_desiredPropRadius = 400.0f;
  float m_targetDensity = kFallbackTargetDensity;

  // Clumping (see scattered_objects_write_instances.comp.hlsl).
  // 4 m patches at 0.75 strength reads as distinct herb patches without
  // leaving obvious bald ground between them.  Props clump on a coarser
  // scale and far more weakly -- enough to get a few stones lying together
  // rather than an even sprinkle, but stones do not grow in beds.
  float m_foliageClumpSize     = 4.0f;
  float m_foliageClumpStrength = 0.75f;
  float m_propClumpSize        = 7.0f;
  float m_propClumpStrength    = 0.35f;
  // Fraction of an instance's own reach (its size-based cull distance, at most the
  // scatter radius) over which it shrinks away as the camera nears its spawn cutoff.  Smaller holds objects at full size for longer
  // and then shrinks them quickly; larger starts the shrink earlier and gentler.
  float m_scaleFadeBandWidth = 0.2f;
  // On-screen diameter, in pixels, at which an instance has finished fading
  // out. Each instance derives its own cull distance from this (see
  // SCATTER_REACH_MIN_METERS); too small a value lets the budget-limited radius
  // cut every model at the same distance instead of grading reach by size.
  float m_sizeCullPixels = 24.0f;
  // How strongly reach is graded by object-vs-ground albedo contrast.  See
  // SCATTER_CONTRAST_REACH_MIN.
  float m_contrastReachStrength = 1.0f;
  // Global reach multiplier, closed-loop on the measured instance count.
  float m_reachScale       = 1.0f;
  float m_spawnProbability = 0.35f;

  // Placement the props were last written with; a change rewrites them all.
  bool  m_forceRewrite         = true;
  float m_writtenCellSize      = 0.0f;
  float m_writtenPropClumpSize = 0.0f;
  float m_writtenPropClumpGain = 0.0f;

  // Derived each frame
  float    m_effectiveCellSize   = 1.0f;
  float    m_effectiveRadius     = 0.0f;
  float    m_effectivePropRadius = 0.0f;
  uint32_t m_effectiveGridRadius = 0;

  static constexpr uint32_t kTerrainTypeCount = TERRAIN_TYPE_COUNT;
  // Mirrors scattered_objects_shaderio::SCATTER_MAX_VARIANTS; kept as a literal
  // so this header does not have to pull in the shader I/O header.  The .cpp
  // static_asserts the two agree.
  static constexpr uint32_t kMaxVariants      = 16u;
  static constexpr uint32_t kTypeVariantSlots = kTerrainTypeCount * kMaxVariants;

  // Indexed [terrainType * kMaxVariants + variantIndex], mirroring the shader.
  uint32_t m_terrainTypeModelStart[kTypeVariantSlots]        = {};
  uint32_t m_terrainTypeModelCount[kTypeVariantSlots]        = {};
  float    m_terrainTypeCdfMax[kTypeVariantSlots]            = {};
  float    m_terrainTypeDensityMultiplier[kTerrainTypeCount] = {};
  // Per-terrain-type scale on the cull reach, indexed by TERRAIN_TYPE_*.  Ground,
  // road, rock and shore carry props read against a long view and keep the full
  // budget; the vegetation types are ground cover you stand in, so they spend
  // less of it far away.  Seeded in init().
  float m_terrainTypeReachMultiplier[kTerrainTypeCount] = {};

  bool m_hasTerrainMaterialMap = false;
};
