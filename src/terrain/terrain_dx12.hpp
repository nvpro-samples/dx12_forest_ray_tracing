/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// TerrainDx12 -- D3D12-side driver for the GPU terrain pipeline. Owns:
//   - heightmap / material / normal / albedo / water-surface textures
//   - the tessellation-table buffers (see TessellationTableDx12)
//   - per-frame compute pipelines (coarse/fine LOD, quad/tri instantiate,
//     triangle split, BLAS clusters insert/setup, write-instances)
//   - the BLAS / CLAS storage and intermediate buffers
// One TerrainDx12 maps to one terrain (one Terrain*) and reserves a contiguous
// range of TLAS instance slots; their instance records (TlasInstanceDesc /
// PtlasWriteInstance) are produced by terrain_write_instances.comp.hlsl every frame.

#pragma once

#include <filesystem>
#include "terrain_generator.hpp"
#include "resources.hpp"
#include "dx12/dx12_rtas.hpp"
#include "dx12/dx12_profiler.hpp"
#include "scene_dx12.hpp"
#include "shaders/terrain/terrain_shaderio.h"
#include "terrain_tessellation_table_dx12.hpp"


namespace appconfig {
struct TerrainMaterialTextures;
struct TerrainMaterialTextureSet;
struct TerrainMaterialType;
}  // namespace appconfig

// Displaced-position reconstruction convention (TESS_QUANTIZED_BOX). The
// tessellation shaders are compiled with TerrainDx12::InitInfo::useQuantizedBox
// and the ray-tracing hit shaders with this constant, so the two stay in step
// as long as no code path overrides the default.
inline constexpr bool kTerrainQuantizedBox = true;

class TerrainDx12
{
public:
  struct InitInfo
  {
    dx12::Buffer         readbackDeviceBuffer;
    dx12::Buffer         readbackHostBuffer;
    dx12::Buffer         frameInfoBuffer;
    terraingen::Terrain* terrain = nullptr;

    bool useTriangleSplitting = true;
    bool useQuantizedBox      = kTerrainQuantizedBox;

    // Height samples per tessellation grid cell; a coarse tile spans
    // TESS_TILE_SIZE cells.
    uint32_t coarseTileStride = 16;

    // Coarse tiles per BLAS along each axis (one TLAS instance per blasStride^2 tiles).
    uint32_t blasStride = 4;

    uint32_t baseInstanceIndex       = 0;
    uint32_t maxFineTiles            = 1 << 10;
    uint32_t maxGeneratedClusters    = 1 << 16;
    uint32_t maxSplitTriangles       = 1 << 15;
    uint32_t maxGeneratedClasMiB     = 64;
    uint32_t maxGeneratedVertices    = 1 << 21;
    uint32_t targetGeneratedVertices = 1 << 20;

    uint32_t minPositionTruncateBitCount = 2;

    // Normal map resolution scale relative to height map (1.0 = same resolution, 0.5 = half resolution)
    float normalMapScale = 0.5f;

    const appconfig::TerrainMaterialTextures* materialTextures     = nullptr;
    std::vector<std::filesystem::path>        materialSearchPaths  = {};
  };


  // Returns the actual maximum number of instances that can be active simultaneously
  uint32_t init(Resources& res, const InitInfo& info, SceneDx12& scene);

  void deinit(Resources& res);

  struct InstanceUpdateInfo
  {
    glm::vec3            eyePosition;
    glm::mat4            viewProjMatrix;
    glm::vec2            viewport;
    float                timeMs           = 0.0f;
    uint64_t             windEmitters     = 0;
    uint32_t             windEmitterCount = 0;
    uint64_t             windVelocity     = 0;
    glm::uvec2           windResolution{0};
    glm::uvec2           windGridSize{0};
    uint64_t             instanceWriteCountAddress;
    uint64_t             instanceWrites;
    SceneDx12*           scene;
    bool                 enabled;
    bool                 useGlobalPartition;
    terraingen::Terrain* terrain      = nullptr;
    uint32_t             stampMapSize = 0;
    uint64_t             stampMap     = 0;
    // Must equal the value the stamp was baked with; see
    // forest_shaderio's ShaderParameters::maxStampHeight.
    float maxStampHeight = 0.f;
    // Regular TLAS support
    uint64_t tlasInstanceDescriptors = 0;
    bool     useRegularTlas          = false;
    // The terrain shaders read bindless material textures through the same
    // (slot, sampler-slot) lookup the RT pipeline uses
    // (Renderer::m_rtBindlessTextureSlotsBuffer).  The renderer fills these
    // per frame; while they are 0 the in-shader NULL guard rolls every texture
    // lookup to heap slot 0, nvdx12's reserved null UAV.
    uint64_t bindlessTextureSlotsAddress = 0;
    uint32_t bindlessTextureCount        = 0;
  };

  void writeInstances(dx12::CommandList cmd, Resources& res, const InstanceUpdateInfo& info, dx12::ProfilerGpuTimer& profiler);

  void onUIRender();


  // Material variant indices per terrain type, as packed into the high nibble of
  // the material map by resolvePerCellMaterialIds.  kInvalidVariant means the
  // type does not declare that variant (e.g. highVegetation has no "damaged").
  // Consumed by ScatteredObjectsDx12 to resolve manifest variant *names* onto the
  // indices the material map actually carries.
  static constexpr uint32_t kInvalidVariant = 0xFFFFFFFFu;
  struct TerrainVariantIndices
  {
    uint32_t variantCount = 1;
    uint32_t defaultIndex = 0;
    uint32_t wetIndex     = kInvalidVariant;
    uint32_t damagedIndex = kInvalidVariant;
    uint32_t dirtyIndex   = kInvalidVariant;
  };
  const std::array<TerrainVariantIndices, TERRAIN_TYPE_COUNT>& getVariantIndices() const { return m_variantIndices; }
  uint32_t getMaxInstancesInGlobalPartition() const { return m_buildingShaderio.numInstances; }

  // Inputs of the band-limited material displacement (vertex spacing =
  // distance to the tessellation eye / tessRate, at least minEdgeLength). The
  // scatter writer mirrors them so objects sit on the surface the tessellator
  // actually built, including while tessellation is frozen.
  float     getTessRate() const { return m_buildingShaderio.tessRate; }
  float     getMinEdgeLength() const { return m_buildingShaderio.minEdgeLength; }
  glm::vec3 getTessViewPos() const { return m_buildingShaderio.viewPos; }

  // Descriptor heap slot indices.
  //
  // Heightmap heap slots, registered once at init and stable until deinit().
  // Read by the terrain passes, ForestDx12, lights_update, scattered_objects,
  // fog, froxels and RT.
  //
  // dx12::kInvalidSlot only when the heap had no free slot at init (2^18
  // entries, acquired early), so consumers use the slots unchecked.
  uint32_t getHeightMapSlot() const { return m_heightMapSlot; }
  uint32_t getHeightMapSamplerSlot() const { return m_heightMapSamplerSlot; }

  // False when init() failed or returned early; the terrain has no GPU resources.
  bool isInitialized() const { return m_initialized; }

  // Material map (Texture2D<uint>, R8_UINT, SHADER_RESOURCE layout —
  // upload-only, never written by GPU at runtime).  Acquired alongside
  // the heightmap in initMaps(); paired with the material-map sampler
  // acquired in initSamplers() (D3D12 reads the map with Load, see there). Consumers:
  // the terrain tessellation passes, scattered_objects_write_instances and RT.
  uint32_t getMaterialMapSlot() const { return m_materialMapSlot; }
  uint32_t getMaterialMapSamplerSlot() const { return m_materialMapSamplerSlot; }

  // Water-surface height (Texture2D, R32_FLOAT, SHADER_RESOURCE
  // layout): the absolute water level baked by
  // bakeTerrainWaterField, or a 1x1 "dry" sentinel when the bake produced
  // nothing.  Upload-only.  Sampled with the linear heightmap sampler
  // (getHeightMapSamplerSlot).
  uint32_t getWaterSurfaceSlot() const { return m_waterSurfaceSlot; }

  // Albedo + normal map heap entries.  Both are normally valid (the albedo
  // falls back to a 1x1 white texel, the normal map to one derived from the
  // heightmap); without GPU BC5 compression the normal map is missing and its
  // slot stays dx12::kInvalidSlot.  The ray-tracing shaders gate their samples
  // on PushConstant::terrainHasAlbedoMap / ::terrainHasNormalMap.  Each map gets
  // its own sampler slot because the maps and samplers are configured
  // independently in initSamplers().
  uint32_t getAlbedoMapSlot() const { return m_albedoMapSlot; }
  uint32_t getAlbedoMapSamplerSlot() const { return m_albedoMapSamplerSlot; }
  uint32_t getNormalMapSlot() const { return m_normalMapSlot; }
  uint32_t getNormalMapSamplerSlot() const { return m_normalMapSamplerSlot; }

  bool pipelineValid() const { return m_pipelines.computeBlasClustersInsert != nullptr; }

  // Rebuild all compute pipelines; used by the renderer when shader sources
  // change at runtime. Keeps the previous set if compilation fails.
  bool reinitPipelines(Resources& res);

  dx12::Image& getHeightMap() { return m_heightMap; }

  terraingen::Terrain* getTerrain() { return m_terrain; }

  bool getFreezeTessellation() const { return m_freezeTessellation; }
  void setFreezeTessellation(bool freeze) { m_freezeTessellation = freeze; }

private:
  InitInfo m_info;
  float    m_pixelsPerSegment       = 8.0;    // pixels per edge segment; the shader's tessRate is viewport.y / this
  float    m_minEdgeLength          = 0.05f;  // minimum triangle edge in meters (5 cm)
  float    m_pixelsPerSegmentManual = 0.0f;
  // Rate when the current pool-overflow ramp started (0: no ramp), restored once
  // the overflow proves independent of the rate.
  float m_pixelsPerSegmentBeforeOverflow = 0.0f;
  // Set at init when the coarse tiles alone exceed the cluster pool; the controller ignores overflows.
  bool m_poolOverflowAtInit = false;
  // Set when an overflow persists at the coarsest rate; cleared once the overflow stops.
  bool     m_poolOverflowAtCoarsest = false;
  uint32_t m_coarsestOverflowFrames = 0;  // consecutive overflowing readbacks at the coarsest rate
  bool     m_rateSettling           = false;  // the rate steps toward 70-80% usage after leaving 60-90%
  bool     m_freezeDoesSkip         = true;
  uint32_t m_maxTotalClusters       = 0;
  uint32_t m_persistentThreads      = 4 * 1024;

  dx12::Buffer m_geometryBuffer;
  dx12::Buffer m_buildingBuffer;
  dx12::Buffer m_splitBuffer;
  dx12::Buffer m_dataBuffer;
  dx12::Buffer m_blasDataBuffer;
  dx12::Buffer m_clasDataBuffer;
  dx12::Buffer m_scratchBuffer;

  TessellationTableDx12 m_tessTable;

  terrain_shaderio::TerrainBuilding m_buildingShaderio;
  terrain_shaderio::TerrainGeometry m_geometryShaderio;

  // The push block ferries all per-dispatch inputs (buffer addresses +
  // heap slots + buildSetup selector) to the terrain
  // compute pipelines.  Built once per writeInstances() inside
  // prePassFillsAndBind() and refreshed by the dispatch helpers that
  // need to mutate `buildSetup` between consecutive terrain_build_setup
  // invocations.
  terrain_shaderio::TerrainShaderIO m_pushIO{};

  size_t m_scratchSize  = 0;
  size_t m_blasDataSize = 0;


  terraingen::Terrain* m_terrain             = nullptr;
  uint32_t             m_uniqueInstanceIndex = 0;
  // Device context for push data and indirect dispatches inside the
  // per-frame dispatch helpers, which receive no Resources.
  dx12::Context* m_context = nullptr;

  // Cluster operations: template instantiation (CLAS) and
  // BLAS-from-CLAS builds, with the size-query inputs kept from init.
  dx12::ClusterOperations m_clusterOps;
  dx12::ClusterOpInputs   m_clusterTriangleInput;
  dx12::ClusterOpInputs   m_clusterBlasInput;

  struct Shaders
  {
    dx12::ShaderBlob computeWriteInstances;
    dx12::ShaderBlob computeFineLod;
    dx12::ShaderBlob computeCoarseLod;
    dx12::ShaderBlob computeQuadInstantiate;
    dx12::ShaderBlob computeTriangleInstantiate;
    dx12::ShaderBlob computeTriangleSplit;
    dx12::ShaderBlob computeBlasClustersInsert;
    dx12::ShaderBlob computeBlasSetup;
    dx12::ShaderBlob computeBuildSetup;
  };
  Shaders m_shaders;

  struct Pipelines
  {
    dx12::ComPtr<ID3D12PipelineState> computeWriteInstances;
    dx12::ComPtr<ID3D12PipelineState> computeCoarseLod;
    dx12::ComPtr<ID3D12PipelineState> computeFineLod;
    dx12::ComPtr<ID3D12PipelineState> computeQuadInstantiate;
    dx12::ComPtr<ID3D12PipelineState> computeTriangleInstantiate;
    dx12::ComPtr<ID3D12PipelineState> computeTriangleSplit;
    dx12::ComPtr<ID3D12PipelineState> computeBlasClustersInsert;
    dx12::ComPtr<ID3D12PipelineState> computeBlasSetup;
    dx12::ComPtr<ID3D12PipelineState> computeBuildSetup;
  };

  Pipelines m_pipelines;
  bool      m_initialized           = false;  // init() completed; writeInstances() is a no-op otherwise
  bool      m_clusters              = false;  // cluster builds enabled (false: static upload only)
  bool      m_buildSkippedLastFrame = false;  // the previous writeInstances() skipped the build (hidden or frozen)
  bool      m_blasBuilt             = false;  // a BLAS build was recorded: the instances may reference the BLASes

  // The terrain compute pipelines run on the global root signature: every
  // buffer input flows through TerrainShaderIO, every image input through a
  // heap slot, and dispatches push state via Resources::cmdPushData.
  [[nodiscard]] bool initPipelines(Resources& res);
  void               deinitPipelines(Resources& res);

  void initGeneratedClas(const InitInfo& info);
  void initGeneratedBlas(const InitInfo& info);
  void initGeometry(Resources& res, const InitInfo& info, SceneDx12& scene);
  void initMaps(Resources& res, const InitInfo& info, SceneDx12& scene);
  void initMaterials(Resources& res, const InitInfo& info, SceneDx12& scene);

  // Cross-phase scratch state owned by the initMaps / initMaterials
  // orchestrators.  Defined in terrain_dx12_maps.cpp; the orchestrators construct
  // one on the stack and tear it down when they return.
  struct MapInitContext;
  struct MaterialInitContext;

  // initMaps phase helpers, called in the order declared from the orchestrator
  // (terrain_dx12_maps.cpp).
  void loadAlbedoMap(MapInitContext& ctx);
  void buildBaseHeightAndMaterialMaps(MapInitContext& ctx);
  void buildNormalMap(MapInitContext& ctx);
  void uploadFixedSizeMaps(Resources& res, MapInitContext& ctx);
  void compressAndUploadAlbedoMap(Resources& res, SceneDx12& scene, MapInitContext& ctx);
  void compressAndUploadNormalMap(Resources& res, SceneDx12& scene, MapInitContext& ctx);

  // initMaterials phase helpers.  Each phase mutates `ctx` and/or scene.
  void registerAllTerrainTypeMaterials(Resources& res, const InitInfo& info, SceneDx12& scene, MaterialInitContext& ctx);
  void addTypeMaterials(Resources&                            res,
                        const InitInfo&                       info,
                        SceneDx12&                            scene,
                        MaterialInitContext&                  ctx,
                        terraingen::TerrainType               type,
                        const appconfig::TerrainMaterialType& typeConfig);
  void finalizeAndUploadMaterialLayout(Resources& res, SceneDx12& scene, MaterialInitContext& ctx);
  void resolvePerCellMaterialIds(const MaterialInitContext& ctx);

  // -- init() phase helpers --------------------------------------------------
  // initSamplers acquires the four heap sampler slots (through the sampler pool).
  // initBuildingBuffers allocates m_scratchBuffer / m_buildingBuffer /
  // m_blasDataBuffer / m_dataBuffer / m_clasDataBuffer / m_splitBuffer and
  // populates the BLAS/CLAS pool addresses on m_buildingShaderio.
  // initSceneAddresses publishes the terrain geometry buffer address in
  // scene.sceneData, which SceneDx12::upload uploads.
  void initSamplers(Resources& res);
  // Counterpart of initSamplers for the heap sampler slots; called from the
  // init() failure path and from deinit().
  void releaseSamplerSlots(Resources& res);
  void initBuildingBuffers(Resources& res, const InitInfo& info, uint32_t scratchAlignment, uint32_t blasAlignment);
  void initSceneAddresses(SceneDx12& scene);

  // -- writeInstances() phase helpers ----------------------------------------
  // Each helper owns one phase of the per-frame terrain dispatch sequence
  // documented above writeInstances(). They share state via m_buildingShaderio
  // + the persistent compute buffers; pipeline barriers between phases enforce
  // visibility of writes made by an earlier phase to the next phase's reads.
  // Also latches the camera (view position, view-projection), so a frozen
  // tessellation keeps the camera it was frozen with.
  void applyTessellationRateAdaptation(const InstanceUpdateInfo& info);
  void updatePerFrameShaderio(const InstanceUpdateInfo& info);
  // prePassFillsAndBind builds m_pushIO from the current
  // InstanceUpdateInfo + the cached heap slots / buffer addresses, binds
  // the resource heaps, and pushes the
  // first TerrainShaderIO (buildSetup = 0).  All downstream dispatch
  // helpers reuse m_pushIO and only mutate the `buildSetup` field when
  // they need to refresh terrain_build_setup's selector.
  void prePassFillsAndBind(dx12::CommandList cmd, Resources& res, const InstanceUpdateInfo& info, bool doBuild, uint32_t instanceCount);
  void dispatchCoarseLodPass(dx12::CommandList cmd, dx12::ProfilerGpuTimer& profiler);
  void dispatchFineLodPass(dx12::CommandList cmd, dx12::ProfilerGpuTimer& profiler);
  void dispatchClusterInstantiation(dx12::CommandList cmd, dx12::ProfilerGpuTimer& profiler);
  void dispatchClasAndBlasSetup(dx12::CommandList cmd, dx12::ProfilerGpuTimer& profiler);
  void dispatchBlasClustersInsert(dx12::CommandList cmd, dx12::ProfilerGpuTimer& profiler);
  void dispatchBlasBuild(dx12::CommandList cmd, dx12::ProfilerGpuTimer& profiler, uint32_t instanceCount);
  void dispatchTlasInstanceWrites(dx12::CommandList cmd, dx12::ProfilerGpuTimer& profiler, uint32_t instanceCount);

  uint32_t m_materialBaseIndex = {};

  dx12::Image m_heightMap;
  dx12::Image m_materialMap;
  // Filled by initMaterials from MaterialInitContext::typeInfos so the variant
  // layout outlives that function's scratch state.
  std::array<TerrainVariantIndices, TERRAIN_TYPE_COUNT> m_variantIndices{};
  dx12::Image                                           m_albedoMap;
  dx12::Image                                           m_waterSurfaceHeight;
  dx12::Image                                           m_normalMap;


  // Heap-slot indices for the terrain image+sampler set (see
  // getHeightMapSlot / getMaterialMapSlot / ...).  Acquired in
  // initSamplers / initMaps, released in deinit; dx12::kInvalidSlot
  // until acquired.  Sampler slots are ref-counted by the heap manager so two
  // consumers with the same D3D12_SAMPLER_DESC collapse to the same heap index.
  uint32_t        m_heightMapSlot          = dx12::kInvalidSlot;
  uint32_t        m_heightMapSamplerSlot   = dx12::kInvalidSlot;
  uint32_t        m_materialMapSlot        = dx12::kInvalidSlot;
  uint32_t        m_materialMapSamplerSlot = dx12::kInvalidSlot;
  uint32_t        m_waterSurfaceSlot       = dx12::kInvalidSlot;
  uint32_t        m_albedoMapSlot          = dx12::kInvalidSlot;
  uint32_t        m_albedoMapSamplerSlot   = dx12::kInvalidSlot;
  uint32_t        m_normalMapSlot          = dx12::kInvalidSlot;
  uint32_t        m_normalMapSamplerSlot   = dx12::kInvalidSlot;
  bool            m_freezeTessellation     = false;
};
