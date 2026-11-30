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

// Renderer scene-construction implementation. Splits cleanly into:
//   - Renderer::Renderer() / seedOverridableDefaults() — constructor-time
//     defaults for every knob JSON config or the UI may override; they must be
//     seeded before the config is applied, not in the scene-creation path
//     below, which runs after it.
//   - createScene() / createGpuBuffers() — terrain + biome + lights +
//     aircraft + scattered + forest setup, plus PTLAS instance budgeting
//     and wind grid sizing.
//   - regenerateLights() / placeTorchAtPlayer() — light
//     authoring + flashlight + spell projectile lifecycle.
//   - castSpell() / updateAnimatedLights() — spell projectile physics with
//     gravity for shrapnel, terrain collision, and explosion fragmentation.
//   - updateSunFromTimeAndSeason() — analytic sun position from
//     time-of-day + day-of-year (assumes ~45° latitude).
//   - writeAircraftInstances() — feed active + fleet aircraft into either
//     the PTLAS write stream or the regular-TLAS instance descriptor buffer.
//   - initFroxelVolumetrics() / dispatchFroxelVolumetrics() / updateFroxelConfig() —
//     lazily-initialized 3D fog grid (m_froxelTileSize px tiles, m_froxelSlices
//     depth slices), with temporal blending through a current + previous
//     pair of R16G16B16A16_FLOAT 3D images.

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>
#include <system_error>

#include "app_config.hpp"
#include "shaders/renderer/render_shaderio.h"  // FroxelComputePushConstant (heap dispatch).
#include "forest_generator.hpp"
#include "renderer.hpp"
#include <glm/gtc/packing.hpp>
#include <glm/gtc/constants.hpp>
#include "light_generator.hpp"
#include "loading_screen.hpp"
#include "scene.hpp"
#include "terrain_loader.hpp"

#include "dx12/dx12_commands.hpp"
#include "nvutils/file_operations.hpp"
#include "nvutils/timers.hpp"

// Froxel-volumetrics compute shader, compiled by buildFroxelPipeline() both at
// lazy init and on UI-triggered recompile.
static constexpr const char* kFroxelVolumetricsShaderPath = "renderer/froxel_volumetrics.comp.hlsl";

// Plants are binned into square groups of this many meters per side
// (ForestCreateInfo::plantGroupsPerAxis).
static constexpr float kPlantGroupSize = 128.f;

// XZ extent of one light-grid cell (SceneDx12::initLightGrid). The grid
// registers every light into its own cell and its immediate neighbors, and
// no light reaches past ~30 m, so one cell lookup finds every relevant light.
static constexpr float kLightGridCellSize = 100.0f;

// Handheld flashlight offsets from the camera eye: in the right hand, held
// low. Shared by the carried light and its drop position.
static constexpr float kHandOffsetRight = 0.3f;  // meters to the right of the eye
static constexpr float kHandOffsetDown  = 0.5f;  // meters below the eye
// Clearance between an aircraft-mounted light and the bottom of the model's
// AABB, so the light sphere never intersects the hull.
static constexpr float kAircraftMountClearance = 0.5f;

extern std::shared_ptr<nvutils::CameraManipulator> g_cameraManip;


static bool filenameContainsIgnore(const std::filesystem::path& path)
{
  // UTF-8, not path::string(): a name outside the system code page would throw.
  const std::string filename  = nvutils::utf8FromPath(path.filename());
  constexpr char    ignored[] = "ignore";
  return std::search(filename.begin(), filename.end(), ignored, ignored + sizeof(ignored) - 1,
                     [](char lhs, char rhs) {
                       if(lhs >= 'A' && lhs <= 'Z')
                         lhs = static_cast<char>(lhs - 'A' + 'a');
                       return lhs == rhs;
                     })
         != filename.end();
}

static void findXMLFiles(const std::string& basePath, std::vector<std::string>& xmlFiles)
{
  LOGI("Looking for biome in %s\n", basePath.c_str());
  const std::filesystem::path root(basePath);
  if(!std::filesystem::exists(root) || !std::filesystem::is_directory(root) || filenameContainsIgnore(root))
  {
    return;
  }

  std::error_code ec;
  for(auto it = std::filesystem::recursive_directory_iterator(root, std::filesystem::directory_options::skip_permission_denied, ec);
      !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec))
  {
    const std::filesystem::directory_entry& entry = *it;
    if(filenameContainsIgnore(entry.path()))
    {
      if(entry.is_directory())
        it.disable_recursion_pending();
      continue;
    }
    if(entry.is_regular_file() && entry.path().extension() == ".xml")
    {
      // The plant loaders take narrow paths; a name outside the system code page cannot reach them.
      std::string narrow;
      try
      {
        narrow = entry.path().string();
      }
      catch(const std::system_error&)
      {
        LOGW("Skipping biome file '%s': the name is outside the system code page\n", nvutils::utf8FromPath(entry.path()).c_str());
        continue;
      }
      xmlFiles.push_back(std::move(narrow));
    }
  }
  if(ec)
    LOGW("Stopped scanning biome folder '%s': %s\n", basePath.c_str(), ec.message().c_str());
}

// Build the entire scene from scratch: SceneDx12, terrain, lights, aircraft,
// scattered objects, forest, wind. The order matters — every manager appends
// to a shared base instance index (`m_maxActiveInstances`) so the ranges
// must not overlap, and forest LOD estimation needs the terrain heights to
// be ready first. Called once from the kScene init stage.
void Renderer::createScene()
{
  SCOPED_TIMER(__FUNCTION__);

  // Sub-progress checkpoints, weighted by the typical wall time of each step
  // (step 3, the forest, dominates) so the splash bar keeps moving through kScene.
  setLoaderSubProgress(0.0f);

  // -------- Step 1: biome/terrain authoring --------
  m_maxActiveInstances = 0u;

  m_forestInfo.plantFilenames.clear();

  if(!m_sourceBiomeFolder.empty() && m_sourceBiomeFolder != "procedural")
  {
    findXMLFiles(m_sourceBiomeFolder, m_forestInfo.plantFilenames);
  }

  // There is no procedural plant generator: loadPlants() only reads
  // plantFilenames, so an empty list would give a terrain-only scene. An empty
  // biome folder is a configuration error; stop here with the cause.
  if(m_forestInfo.plantFilenames.empty())
  {
    LOGE("No plant assets found for biome '%s'.\n", m_sourceBiomeFolder.empty() ? "<not set>" : m_sourceBiomeFolder.c_str());
    LOGE("Procedural plant generation is not implemented; --biome must point at a folder of SpeedTree XML plant descriptions.\n");
    // Runs on the loader thread while the main thread renders the splash:
    // exit() here would run static destructors under a live render loop.
    requestExit(1, "no plant assets found for the biome");
    return;
  }


  // The LAZ loader discovers every .laz file under lazFolder. "procedural" is a
  // sentinel rather than a folder (same convention as m_sourceBiomeFolder
  // above, and what main.cpp's --terrainsizex/y validation assumes). An empty
  // lazFolder is what routes createTerrain to the flat debug terrain; leaving
  // the sentinel in place would send the literal string to the LAZ loader.
  if(m_terrainInfo.useMapSpec || m_sourceTerrainFolder == "procedural")
  {
    m_terrainInfo.lazFolder.clear();
  }
  else
  {
    m_terrainInfo.lazFolder = m_sourceTerrainFolder;
  }
  if(!terraingen::createTerrain(m_terrainInfo, m_terrain))
  {
    requestExit(1, "terrain could not be generated");
    return;
  }
  setLoaderSubProgress(0.04f);

  // -------- Step 2: per-subsystem D3D12 init (terrain/lights/aircraft/scatter) --------
  if(!initTerrainDx12())
    return;
  m_context->checkpoint("Renderer::createScene after initTerrainDx12");
  initLightsDx12();
  m_context->checkpoint("Renderer::createScene after initLightsDx12");
  initAircraftDx12();
  m_context->checkpoint("Renderer::createScene after initAircraftDx12");
  initScatteredObjectsDx12();
  m_context->checkpoint("Renderer::createScene after initScatteredObjectsDx12");
  setLoaderSubProgress(0.07f);

  // -------- Step 3: forest growth + per-zone instance budget + ForestDx12 init --------
  initForestDx12();
  m_context->checkpoint("Renderer::createScene after initForestDx12");
  m_res.uploader->releaseCompletedAllocations();
  setLoaderSubProgress(0.80f);

  // -------- Step 3b: bindless-texture slot array (host-mapped buffer) --------
  // Allocated here, before the terrain texture baker dispatched from
  // uploadSceneAndBakeHeightMaps() below, which forwards its address in the
  // baker's push struct (no baker shader samples material textures).  By this point
  // every scene texture is uploaded (initScatteredObjectsDx12 + initAircraftDx12 +
  // initForestDx12 are done) and m_scene.textureImageSlots /
  // textureSamplerSlots have their final sizes.  populateRtBindings()
  // rewrites the same mapping later, which keeps it current should texture
  // slots ever be re-acquired.
  allocateRtBindlessTextureSlotsBuffer();

  // -------- Step 4: wind sim grid + scene upload + heightmap bake --------
  initWindSimulation();
  uploadSceneAndBakeHeightMaps();
  setLoaderSubProgress(0.95f);

  // -------- Step 5: default camera + initial push-constants + light grid --------
  finalizePushConstantsAndLightGrid();

  m_res.uploader->releaseCompletedAllocations();
  setLoaderSubProgress(1.0f);
}

// Step 2.1: terrain D3D12-side init. Terrain owns the first slice of the
// shared TLAS instance budget so it must be initialized before any other
// subsystem that calls `m_scene.reserveInstanceIds`. Returns false (after
// requestExit) when the terrain GPU resources could not be created.
bool Renderer::initTerrainDx12()
{
  TerrainDx12::InitInfo terrainInitInfo{};
  terrainInitInfo.terrain              = &m_terrain;
  terrainInitInfo.baseInstanceIndex    = m_maxActiveInstances;
  terrainInitInfo.readbackDeviceBuffer = m_readbackDevice;
  terrainInitInfo.frameInfoBuffer      = m_bFrameInfo;
  terrainInitInfo.readbackHostBuffer   = m_readbackHost;
  if(m_config)
  {
    terrainInitInfo.materialTextures = &m_config->terrain().materialTextures;
    if(!m_config->basePath().empty())
    {
      terrainInitInfo.materialSearchPaths.emplace_back(m_config->basePath());
    }
  }

  uint32_t terrainInstances = m_terrainDx12.init(m_res, terrainInitInfo, m_scene);
  if(!m_terrainDx12.isInitialized())
  {
    requestExit(1, "terrain GPU resources could not be created");
    return false;
  }
  m_maxActiveInstances += terrainInstances;
  return true;
}

// Step 2.2: light-geometry init. Reserves up to 100k instance IDs; the lights'
// material index reaches the light grid in finalizePushConstantsAndLightGrid.
void Renderer::initLightsDx12()
{
  LightsDx12::InitInfo lightsInitInfo{};
  lightsInitInfo.baseInstanceIndex = m_maxActiveInstances;
  // Upper bound on light-sphere instances, equal to the generator's cap on the
  // static set: with a full static set, the placed and dynamic lights behind it
  // light the scene but draw no sphere. Also feeds the PTLAS global-partition
  // budget through LightsDx12::getMaxLightCount() (AccelerationStructures::allocatePtlasBuffers).
  lightsInitInfo.maxLightCount = kMaxStaticLights;
  lightsInitInfo.sphereRadius  = 0.5f;
  // The heightmap is reached through a heap slot owned by TerrainDx12,
  // queried by LightsDx12::writeInstances() per dispatch.

  // Reserve IDs before buffer creation so perInstanceIndexMetadata is sized correctly
  lightsInitInfo.uniqueInstanceStart = m_scene.reserveInstanceIds(lightsInitInfo.maxLightCount);

  m_lightsDx12.init(m_res, lightsInitInfo, m_scene);
  m_lightsDx12.setHitGroupIndex(RayTracingPipeline::eClosestHitLights - RayTracingPipeline::eClosestHit);
  m_maxActiveInstances += lightsInitInfo.maxLightCount;
}

// Step 2.3: aircraft model init. Reserves a contiguous block for the
// active aircraft + the AI fleet; loads the user-supplied GLTF or falls back
// to a procedural sphere when no path is configured.
void Renderer::initAircraftDx12()
{
  AircraftDx12::InitInfo aircraftInitInfo{};
  // Generic-geometry hit group, like the forest.
  aircraftInitInfo.hitGroupIndex = RayTracingPipeline::eClosestHit - RayTracingPipeline::eClosestHit;
  m_aircraftDx12.init(m_res, aircraftInitInfo);
  uint32_t aircraftInstanceCapacity = 1 + m_aircraftFleetMax;
  m_aircraftDx12.setInstanceCapacity(aircraftInstanceCapacity);
  m_maxActiveInstances += aircraftInstanceCapacity;

  bool aircraftLoaded = false;
  if(!m_aircraftModelPath.empty())
  {
    aircraftLoaded = m_aircraftDx12.loadModel(m_res, m_scene, m_aircraftModelPath);
  }
  if(!aircraftLoaded)
  {
    m_aircraftDx12.createProceduralSphere(m_res, m_scene, 1.5f);
  }

  if(aircraftInstanceCapacity > 1)
  {
    m_scene.reserveInstanceIds(aircraftInstanceCapacity - 1);
  }
}

// Step 2.4: scattered-objects (pebbles / shrubs / props) init. No-op when
// the config has no scatter folder or the loader fails to find any models.
void Renderer::initScatteredObjectsDx12()
{
  const std::string scatterPath = m_config ? m_config->values().paths.scatter : std::string{};
  if(scatterPath.empty())
    return;

  m_scatteredLoader.clear();
  if(!m_scatteredLoader.loadFromFolder(scatterPath))
    return;

  const appconfig::ScatterSettings  defaultScatterSettings{};
  const appconfig::ScatterSettings& scatterSettings = m_config ? m_config->values().scatter : defaultScatterSettings;
  ScatteredObjectsDx12::InitInfo    scatterInfo{};
  scatterInfo.radius          = scatterSettings.radius;
  scatterInfo.cellSize        = scatterSettings.cellSize;
  scatterInfo.density         = scatterSettings.density;
  scatterInfo.minPixelSize    = scatterSettings.minPixelSize;
  scatterInfo.scaleVariance   = scatterSettings.scaleVariance;
  scatterInfo.seed            = scatterSettings.seed;
  scatterInfo.frustumOverscan = scatterSettings.frustumOverscan;
  scatterInfo.hitGroupIndex   = RayTracingPipeline::eClosestHit - RayTracingPipeline::eClosestHit;  // forest hit group
  scatterInfo.terrainSize     = glm::vec2(m_terrain.size.x, m_terrain.size.y);
  scatterInfo.terrainHeightScale = m_terrain.maxHeight;
  // Terrain heightmap / material map / water surface heightmap are
  // reached through heap slots owned by TerrainDx12; ScatteredObjectsDx12
  // queries them at dispatch time through res.terrainDx12.
  scatterInfo.maxInstances =
      ScatteredObjectsDx12::estimateMaxInstances(scatterInfo.radius, scatterInfo.density, scatterInfo.frustumOverscan);
  if(scatterInfo.maxInstances > 0)
  {
    // The writer shader indexes perInstanceIndexMetadata by
    // uniqueInstanceStart + hash slot, and the hash table is twice the instance
    // budget to keep its load factor at 0.5. Reserving only maxInstances would
    // let the upper half of the table write into the next subsystem's IDs.
    scatterInfo.uniqueInstanceStart =
        m_scene.reserveInstanceIds(ScatteredObjectsDx12::hashTableCapacityFor(scatterInfo.maxInstances));
    m_scatteredDx12.init(m_res, scatterInfo, m_scene, m_scatteredLoader.getModels(), m_scatteredLoader.getDensityMultipliers());
    m_maxActiveInstances += m_scatteredDx12.getMaxInstancesInGlobalPartition();
  }
}

// Step 3: grow the forest, estimate the per-frame PTLAS instance budget
// from per-LOD annulus areas + planted plant counts, compute the per-leaf-
// zone LOD0 cap (drives `m_maxInstancesPerZone`), and stand up ForestDx12 +
// the partition-tracking buffers. A ForestDx12 failure disables the vegetation
// (m_forestInitFailed).
void Renderer::initForestDx12()
{
  // The stamp map is side x side packed words in two device buffers (heights,
  // stamp entries) plus a host composite of the same size; capping the side at
  // the 2D texture limit bounds them (16384: 1 GiB per buffer).
  const float stampTexels = max(m_terrain.size.x, m_terrain.size.y) * m_forestInfo.terrainStampingTextureDensity;
  m_forestInfo.terrainLodTextureResolution =
      std::bit_ceil(uint32_t(std::min(stampTexels, float(D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION))));
  if(stampTexels > float(D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION))
    LOGW("Terrain stamp map clamped to %u texels per side; lower assetLodding.terrainStampingTextureDensity\n",
         m_forestInfo.terrainLodTextureResolution);

  m_forestInfo.plantGroupsPerAxis.x = uint32_t((m_terrain.size.x + (kPlantGroupSize - 1.f)) / kPlantGroupSize);
  m_forestInfo.plantGroupsPerAxis.y = uint32_t((m_terrain.size.y + (kPlantGroupSize - 1.f)) / kPlantGroupSize);

  m_forestInfo.terrain = &m_terrain;

  const bool forestGenerated = createForest(m_forestInfo, &m_forest);
  // createForest is the bulk of step 3 (cache + layout load + plant groups);
  // the weights are chosen so the interpolated bar tracks wall time.
  setLoaderSubProgress(0.40f);

  ForestDx12::InitInfo forestInitInfo{};
  forestInitInfo.forest            = &m_forest;
  forestInitInfo.baseInstanceIndex = m_maxActiveInstances;

  m_forest.estimatedMaxInstanceCount = 0;

  {
    // Scene XZ extent is the forest size by construction (commitPlantInstance
    // bins plants into a fixed grid spanning that range); Y is bounded by the
    // terrain height. The compact PlantInstance carries no absolute position,
    // which is fine since the values here only feed a log line and the density
    // estimator below (which uses sizeX*sizeZ).
    const float minX = -0.5f * m_forest.size.x;
    const float minZ = -0.5f * m_forest.size.y;
    const float maxX = +0.5f * m_forest.size.x;
    const float maxZ = +0.5f * m_forest.size.y;
    const float minY = 0.f;
    const float maxY = m_forest.createInfo.terrain ? m_forest.createInfo.terrain->maxHeight : m_forest.maxHeight;

    std::vector<int32_t> plantCountByUniquePlant(m_forest.uniquePlants.size(), 0);
    for(size_t i = 0; i < m_forest.plants.size(); ++i)
    {
      plantCountByUniquePlant[m_forest.plants[i].uniquePlantIndex]++;
    }

    // The estimate below multiplies each unique plant's density by its LOD
    // annulus areas; an asset with no placed plant still counts one.
    for(size_t i = 0; i < plantCountByUniquePlant.size(); i++)
    {
      plantCountByUniquePlant[i] = std::max(1, plantCountByUniquePlant[i]);
    }

    const float sizeX = std::max(1.f, maxX - minX);
    const float sizeY = std::max(1.f, maxY - minY);
    const float sizeZ = std::max(1.f, maxZ - minZ);
    LOGI("Terrain size: { %8.3f, %8.3f, %8.3f }\n", sizeX, sizeY, sizeZ);

    // Y is up.
    const float sceneArea = sizeX * sizeZ;

    float rx =
        (float)forestInitInfo.forest->createInfo.terrain->size.x / forestInitInfo.forest->createInfo.plantGroupsPerAxis.x;
    float ry =
        (float)forestInitInfo.forest->createInfo.terrain->size.y / forestInitInfo.forest->createInfo.plantGroupsPerAxis.y;
    float groupRadius = sqrtf(rx * rx + ry * ry);

    uint64_t estimatedInstanceCount = 0;

    // this estimate assumes uniform plant placement, which is not accurate.
    for(size_t i = 0; i < m_forest.uniquePlants.size(); ++i)
    {
      const forestgen::Plant& plant = m_forest.uniquePlants[i];

      // compute area this plant grows on
      uint32_t growthTerrainSamples = 0;
      uint32_t allTerrainSamples    = 0;
      for(uint32_t terrainType = 0; terrainType < static_cast<uint32_t>(terraingen::eTerrainTypeCount); terrainType++)
      {
        if(canGrow(plant.type, static_cast<terraingen::TerrainType>(terrainType)))
        {
          growthTerrainSamples += m_terrain.samplesPerType[terrainType];
        }
        allTerrainSamples += m_terrain.samplesPerType[terrainType];
      }

      const float growthArea = sceneArea * ((float)growthTerrainSamples / (float)allTerrainSamples);
      const float density    = float(plantCountByUniquePlant[i]) / growthArea;

      float              scale = glm::length(plant.aabbMax - plant.aabbMin);
      std::vector<float> cutoffDistances(PLANT_LODS + 1);
      // Assume that the lodSwitchDistanceFactor is 1.
      cutoffDistances[0] = 0.0f;
      for(int32_t j = 1; j <= PLANT_LODS; ++j)
      {
        cutoffDistances[j] = plant.lods[j - 1].endDistance * scale;
      }

      if(forestInitInfo.forest->createInfo.groupMode != forestgen::ForestCreateInfo::eGroupMode_None)
      {
        // Runtime switches from individual plants to one group instance at
        // Group::startDistance (the coarsest plant LOD end), not at the later
        // Group::endDistance used for the heightmap/stamp transition. Keep the
        // individual estimate bounded by that first transition. groupRadius
        // conservatively converts the runtime's AABB distance to this circular
        // area estimate.
        cutoffDistances[PLANT_LODS] += groupRadius;
      }
      else
      {
        // Ensure that the furthest LOD has "unlimited" extent to account for all trees being 1 instance each.
        cutoffDistances[PLANT_LODS] = FLT_MAX;
      }

      // Derive an estimated max. instance count from the planted plants.
      float    cumulativeArea            = 0.f;
      uint64_t plantInstanceContribution = 0;
      for(int32_t j = 1; j < PLANT_LODS + 1; ++j)
      {
        const int32_t lod         = j - 1;
        const float   area        = min(growthArea, glm::pi<float>() * powf(cutoffDistances[j], 2.f));
        const float   annulusArea = area - cumulativeArea;
        cumulativeArea            = area;
        assert(annulusArea >= 0.0f);

        const uint64_t treesInAnnulus  = uint64_t(std::ceil(std::max(0.f, annulusArea * density)));
        const uint64_t lodContribution = treesInAnnulus * uint64_t(plant.lods[lod].elementIndices.size());
        plantInstanceContribution += lodContribution;
        estimatedInstanceCount += lodContribution;
      }

      if(plantInstanceContribution >= 500000u)
      {
        LOGI(
            "Forest budget asset %zu: type=%s planted=%d scale=%.2f finalIndividualCutoff=%.2f contribution=%llu "
            "lodNodes=[%zu %zu %zu %zu %zu %zu]\n",
            i, forestgen::toString(plant.type), plantCountByUniquePlant[i], scale, cutoffDistances[PLANT_LODS],
            static_cast<unsigned long long>(plantInstanceContribution), plant.lods[0].elementIndices.size(),
            plant.lods[1].elementIndices.size(), plant.lods[2].elementIndices.size(), plant.lods[3].elementIndices.size(),
            plant.lods[4].elementIndices.size(), plant.lods[5].elementIndices.size());
      }
    }

    estimatedInstanceCount += uint64_t(m_forest.groups.size());
    if(estimatedInstanceCount > std::numeric_limits<uint32_t>::max())
    {
      LOGW("Forest visibility estimate %llu exceeds the 32-bit instance budget; clamping to %u\n",
           static_cast<unsigned long long>(estimatedInstanceCount), std::numeric_limits<uint32_t>::max());
      estimatedInstanceCount = std::numeric_limits<uint32_t>::max();
    }
    m_forest.estimatedMaxInstanceCount = uint32_t(estimatedInstanceCount);
  }

  // The item pool and the PTLAS storage are sized once from this estimate and
  // never grow; forest_5 cancels allocations past the pool, and the adaptive
  // LOD budget reacts to them. The floor and the configured percentage below
  // set the final size.
  // The estimate above is already derived from the actual number of planted
  // instances and their per-LOD element counts. plantDensityFactor is an LOD
  // solver modeling knob; applying it here a second time under-allocates the
  // runtime item pool (0.33 by default), especially for multi-element assets.
  const uint32_t visibilityEstimatedInstanceCount = std::max(100000u, m_forest.estimatedMaxInstanceCount);
  m_forest.estimatedMaxInstanceCount              = visibilityEstimatedInstanceCount;

  if(m_config)
  {
    const float pct = std::clamp(m_config->values().forestPtlasMaxInstanceCountPercentage, 0.f, 100.f);
    m_forest.estimatedMaxInstanceCount = std::max(100000u, (uint32_t)(m_forest.estimatedMaxInstanceCount * pct / 100.f));
    LOGI("Forest instance budget estimate: visibility=%u configured=%.1f%% final=%u\n",
         visibilityEstimatedInstanceCount, pct, m_forest.estimatedMaxInstanceCount);
  }

  forestInitInfo.maxInstanceBudget = m_forest.estimatedMaxInstanceCount;
  LOGI("Max. inst render budget: %u\n", forestInitInfo.maxInstanceBudget);

  std::vector<uint32_t> lod0InstancesPerLeafZone(scene_shaderio::getLeafZoneCount(), 0);
  for(size_t i = 0; i < m_forest.plants.size(); ++i)
  {
    // Must place each plant exactly where the GPU does, or a plant near a zone
    // boundary is counted in the wrong zone and the PTLAS maxInstancesPerPartition
    // can be too small.
    const forestgen::PlantInstance& plant = m_forest.plants[i];
    if(forestgen::isUngrouped(plant) || plant.groupId >= m_forest.groups.size())
      continue;

    const vec2 groupPosition = forestgen::getPlantWorldPositionXZ(plant, m_forest.groups[plant.groupId]);

    const uint32_t leafZoneIndex =
        scene_shaderio::getLeafZoneIndex(m_terrain.size, vec3(groupPosition.x, 0.f, groupPosition.y));

    lod0InstancesPerLeafZone[leafZoneIndex] +=
        uint32_t(m_forest.uniquePlants[plant.uniquePlantIndex].lods[0].elementIndices.size());
  }
  m_maxInstancesPerZone = scene_shaderio::ZONES_MAX_INSTANCES;
  for(uint32_t c : lod0InstancesPerLeafZone)
  {
    m_maxInstancesPerZone = std::max(m_maxInstancesPerZone, c);
  }
  m_forestDx12.m_terrainHeightMap = &m_terrainDx12.getHeightMap();
  m_forestDx12.m_terrain          = m_terrainDx12.getTerrain();
  // The forest compute pipelines are heap-only: they reach the terrain height
  // map through TerrainDx12's heap slots (image + sampler), ferried into each
  // per-frame forest_shaderio::ShaderIO push payload.  Cached here because the
  // slots are stable for TerrainDx12's lifetime.
  m_forestDx12.m_terrainHeightMapTexSlot     = m_terrainDx12.getHeightMapSlot();
  m_forestDx12.m_terrainHeightMapSamplerSlot = m_terrainDx12.getHeightMapSamplerSlot();

  // init() returns the forest's instance count: 0 for an empty forest (the
  // scene then renders terrain only) or on failure.
  m_forestEnabled    = m_forestDx12.init(m_res, forestInitInfo, m_scene) != 0;
  m_forestInitFailed = !m_forestEnabled && (!m_forest.plants.empty() || !forestGenerated);
  if(!forestGenerated)
  {
    LOGE("Forest generation failed; vegetation is disabled\n");
  }
  else if(m_forestInitFailed)
  {
    LOGE("Forest GPU initialization failed; vegetation is disabled\n");
  }
  // ForestDx12 init (pipelines, uploads, element BLAS and OMM builds) is the
  // last heavy GPU sub-step of step 3.
  setLoaderSubProgress(0.70f);

  if(m_forestEnabled)
  {
    m_maxActiveInstances += forestInitInfo.maxInstanceBudget;
  }

  NVDX12_CHECK(m_alloc.createBuffer(m_touchedPartitionsWritten, (m_scene.getPartitionCount() + 2) * sizeof(uint32_t)));
  dx12::setDebugName(m_touchedPartitionsWritten.buffer.Get(), "Touched partitions written");
  m_res.memoryTracker.addResource("(UI only) Partition change tracking",
                                  {MemoryTracker::eDeviceBuffer, m_touchedPartitionsWritten.bufferSize});
  NVDX12_CHECK(m_alloc.createBuffer(m_touchedPartitionsUpdated, (m_scene.getPartitionCount() + 2) * sizeof(uint32_t)));
  dx12::setDebugName(m_touchedPartitionsUpdated.buffer.Get(), "Touched partitions updated");
  m_res.memoryTracker.addResource("(UI only) Partition change tracking",
                                  {MemoryTracker::eDeviceBuffer, m_touchedPartitionsUpdated.bufferSize});
}

// Step 4.1: wind sim grid sizing: ~3 m per cell (333 cells per km), clamped to
// [128, 2048] per axis to keep memory bounded on very large worlds.
void Renderer::initWindSimulation()
{
  WindDx12::InitInfo windInfo{};
  uint32_t           baseRes      = 333;
  float              terrainScale = std::max(m_terrain.size.x, m_terrain.size.y) / 1000.0f;
  uint32_t           scaledRes    = static_cast<uint32_t>(baseRes * terrainScale);
  scaledRes                       = std::min(scaledRes, 2048u);
  scaledRes                       = std::max(scaledRes, 128u);
  windInfo.resolution             = {scaledRes, scaledRes};
  windInfo.terrain                = &m_terrain;
  windInfo.windGridSize           = glm::vec2(m_terrain.size);

  if(!m_windDx12.init(m_res, windInfo))
  {
    LOGE("Wind simulation pipeline unavailable; the wind field stays static until a shader reload succeeds\n");
  }
}

// Step 4.2: stage every per-subsystem buffer address into SceneDx12 and
// upload the scene buffer; then bake plant LOD6 heightmaps (must run after
// the upload because baking reads OMM data through the scene buffer).
void Renderer::uploadSceneAndBakeHeightMaps()
{
  m_pushConst.partitionCount = m_scene.getPartitionCount();

  SceneDx12::UploadInfo uploadInfo{};
  uploadInfo.airVelocityAddress      = m_windDx12.getVelocityBuffer().address;
  uploadInfo.airDustDensityAddress   = m_windDx12.getDustDensityBuffer().address;
  uploadInfo.plantDeflectionAddress  = m_windDx12.getPlantDeflectionBuffer().address;
  uploadInfo.windLodMagnitudeAddress = m_windDx12.getWindLodMagnitudeBuffer().address;
  uploadInfo.windResolution          = m_windDx12.getResolution();
  uploadInfo.sceneSize               = glm::uvec2(m_terrain.size);
  uploadInfo.partitionCount          = m_pushConst.partitionCount;
  uploadInfo.ommSparseBlocksBase     = m_forestDx12.getOmmSparseBlocksAddress();
  uploadInfo.ommSparseDataBase       = m_forestDx12.getOmmSparseDataAddress();
  uploadInfo.ommSparseBlockCount     = m_forestDx12.getOmmSparseBlockCount();
  uploadInfo.ommSparseDataCount      = m_forestDx12.getOmmSparseDataCount();

  m_scene.upload(m_res, uploadInfo);

  // Bake heightmaps for plant LOD6 (distant plants rendered as heightmap
  // displacement). Must be called after m_scene.upload() because baking
  // needs OMM data from scene.
  if(m_forestEnabled)
  {
    // Forward the bindless texture mapping into the heap-only baker's push
    // block.  The slot buffer is allocated + populated by
    // allocateRtBindlessTextureSlotsBuffer() in createScene() step 3b (right
    // before this), so the address is valid here.  The FOREST_IMPLEMENTATION
    // block of shaders/forest/forest_shaderio.h turns it into MAT_EVAL_TEXTURE,
    // which no baker shader samples (bake_heightmap_delta reads material
    // indices only).
    m_forestDx12.m_bindlessTextureSlotsAddress = m_rtBindlessTextureSlotsBuffer.address;
    m_forestDx12.m_bindlessTextureCount        = uint32_t(m_scene.textureImageSlots.size());

    m_forestDx12.bakeHeightMaps(m_res, m_scene);
  }
  else
  {
    // Nothing to bake, but the vertex positions / OMM-only index buffers that
    // only the bake still needed are released on the way out of
    // bakeHeightMaps(), so an empty or failed forest releases them here instead.
    m_forestDx12.freeBakingResiduals(m_res);
  }
}

// Defaults for everything JSON config (Config::applyUiParameters) or the UI
// may override.
//
// ORDERING CONTRACT — this must run before applyUiParameters, and the only
// point that qualifies is construction. main() builds ForestElement (hence
// Renderer), then calls applyUiParameters, and only afterwards does the
// splash loader run the renderer's init stages. Assigning any of these from the
// init path instead (finalizePushConstantsAndLightGrid, createGpuBuffers,
// runInitStage/kAlloc) would let the hard-coded value win and silently discard
// the matching JSON keys: `rendering.clouds`, `rendering.leaf*`,
// `rendering.maxDepth`, `wind.speedOverlay`,
// `lodControl.lods[0]`.
//
// A knob only belongs here if it is a pure default. Anything derived from
// scene/device state (buffer addresses, worldSize, ...) stays in the init
// path; it is not something config can express.
Renderer::Renderer()
{
  seedOverridableDefaults();
}

void Renderer::seedOverridableDefaults()
{
  // Authored default viewpoint, in absolute world coordinates.  Seeded here
  // rather than in the init stage that consumes it, so `camera` in a JSON config
  // overrides it instead of being silently overwritten.
  m_startupCamera         = nvutils::CameraManipulator::Camera{};
  m_startupCamera.eye     = {727.5735069859692, 459.78939126273144, 267.5421281394788};
  m_startupCamera.ctr     = {726.8466254806547, 459.58781497608425, 266.8580844121904};
  m_startupCamera.up      = {0.0, 1.0, 0.0};
  m_startupCamera.fov     = 60.0;
  m_startupCamera.nearFar = {0.009999999776482582, 100000.0};

  // Headless A/B switch for the player wake (a --play run cannot reach the UI
  // toggle); the config's wake.enabled yields to it (app_config.cpp).
  if(getenv("DXFOREST_WAKE_OFF") != nullptr)
  {
    m_playerWake.enabled = false;
  }

  m_pushConst.maxDepth = 2;

  m_pushConst.useTextures            = 1;
  m_pushConst.useSkylight            = 1;
  m_pushConst.leafSpecularity        = 0.f;
  m_pushConst.leafSubsurfaceStrength = 0.38f;
  m_pushConst.plantBaseBlendHeight   = 0.5f;

  m_pushConst.exposure = 1.f;

  m_pushConst.showUpdates = 0;
  m_windSpeedOverlay      = false;

  m_pushConst.cloudHeight                = 1800.f;
  m_pushConst.cloudThickness             = 500.f;
  m_pushConst.cloudOpacity               = 0.8f;
  m_pushConst.cloudScattering            = 1.0f;
  m_pushConst.cloudAbsorption            = 1.0f;
  m_pushConst.rayleighScatteringStrength = 0.2f;  // Atmospheric haze blend (0 = off, 1 = full effect, 2 = exaggerated)

  m_forestInstanceWriteInfo.lodWriteInfos[0].minimalScreenCoverage = 400;
  m_forestInstanceWriteInfo.lodWriteInfos[0].globalPartition       = false;
}

// Step 5: camera reset, then wire the scene-derived push-constant
// fields (buffer addresses, world size) that only exist once the scene is
// built. Light grid + dynamic light merge are also rebuilt here so the very
// first traced frame already has a populated grid.
//
// Deliberately does NOT re-seed the look knobs (clouds, leaves, maxDepth...):
// those are constructor defaults (seedOverridableDefaults), so config and UI
// edits survive startup.
void Renderer::finalizePushConstantsAndLightGrid()
{
  // m_startupCamera carries the authored default (seedOverridableDefaults) or
  // whatever the JSON `camera` section replaced it with.
  g_cameraManip->setCamera(m_startupCamera, true);
  g_cameraManip->setMode(nvutils::CameraManipulator::Fly);
  g_cameraManip->setSpeed(20.f);

  m_pushConst.touchedPartitionsWritten = m_touchedPartitionsWritten.address;
  m_pushConst.touchedPartitionsUpdated = m_touchedPartitionsUpdated.address;

  m_pushConst.worldSize = glm::length(m_terrain.size);

  m_scene.initLightGrid(m_res, m_terrain.size, kLightGridCellSize);
  m_scene.lightGridRenderData.lightBaseMaterialIndex = m_lightsDx12.getMaterialIndex();

  regenerateLights();
  updateFlashlight();

  m_render.sky.params() =
      shaderio::SkyPhysicalParameters{.multiplier = 0.3142f, .groundColor = glm::vec3(0.1f), .nightColor = glm::vec3(0.f)};
  // Config/UI state is applied before staged scene creation. Re-derive the
  // sun direction after assigning the default sky struct, otherwise this
  // assignment silently restores SkyPhysicalParameters' generic 45-degree
  // sun until the user touches the time-of-day control.
  updateSunFromTimeAndSeason();
  m_render.sky.markDirty();
}


void Renderer::createGpuBuffers()
{
  SCOPED_TIMER(__FUNCTION__);

  // Device-local; the heap-only pipelines (fog, froxels, RT) dereference
  // FrameInfo through the shader address in their push block, and
  // uploadFrameInfoAndZeroReadback refreshes it in-stream every frame.
  NVDX12_CHECK(m_alloc.createBuffer(m_bFrameInfo, sizeof(render_shaderio::FrameInfo)));
  dx12::setDebugName(m_bFrameInfo.buffer.Get(), "Frame info");
  m_res.memoryTracker.addResource("Frame info", {MemoryTracker::eDeviceBuffer, sizeof(render_shaderio::FrameInfo)});

  // Host-mapped RtBindings buffer (upload heap with a raw UAV, which the
  // backend places in the GPU-upload heap). RT shaders dereference it through
  // pc.rtBindings; populateRtBindings() refreshes the mapped struct whenever
  // the underlying slot set changes, and the writes are visible on the next
  // command-list submission.
  NVDX12_CHECK(m_alloc.createBuffer(m_rtBindingsBuffer, sizeof(render_shaderio::RtBindings),
                                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, dx12::MemoryUsage::eHostUpload));
  dx12::setDebugName(m_rtBindingsBuffer.buffer.Get(), "RT bindings");
  m_res.memoryTracker.addResource("RT bindings", {MemoryTracker::eHostBuffer, sizeof(render_shaderio::RtBindings)});

  // The sky parameter buffer lives in m_render.sky; it is created by
  // SkyEnvMap::init() which is called after createGpuBuffers().

  render_shaderio::TerrainShaderOutput shaderOutput{};
  shaderOutput.previousAverageRadiance       = 0.f;  // log(1.0)
  shaderOutput.currentAverageRadiance        = 0.f;
  shaderOutput.previousHighlightLogLuminance = 0.f;  // log(1.0)
  shaderOutput.currentHighlightLogLuminance  = 0.f;
  // Readback-heap buffer, mapped for its lifetime; copyReadback() refreshes it
  // from the device copy every frame.
  NVDX12_CHECK(m_alloc.createBuffer(m_readbackHost, sizeof(render_shaderio::TerrainShaderOutput),
                                    D3D12_RESOURCE_FLAG_NONE, dx12::MemoryUsage::eHostReadback));
  dx12::setDebugName(m_readbackHost.buffer.Get(), "Render readback host");
  if(m_readbackHost.mapping != nullptr)
  {
    std::memcpy(m_readbackHost.mapping, &shaderOutput, sizeof(shaderOutput));
  }
  m_res.memoryTracker.addResource("Render readback host", {MemoryTracker::eHostBuffer, m_readbackHost.bufferSize});


  NVDX12_CHECK(m_alloc.createBuffer(m_readbackDevice, sizeof(render_shaderio::TerrainShaderOutput)));
  dx12::setDebugName(m_readbackDevice.buffer.Get(), "Render readback device");
  NVDX12_CHECK(m_uploader.appendBuffer(m_readbackDevice, 0, std::span(&shaderOutput, 1)));
  m_res.memoryTracker.addResource("Render readback device", {MemoryTracker::eDeviceBuffer, m_readbackDevice.bufferSize});

  m_pushConst.readback = m_readbackDevice.address;
  m_res.finishUploads();
  m_uploader.releaseCompletedAllocations();
}

lightgen::LightCreateInfo Renderer::lightCreateInfo() const
{
  lightgen::LightCreateInfo lightInfo{};
  lightInfo.terrainSize  = m_terrain.size;
  lightInfo.lightDensity = m_settings.lightDensity;

  // Configure light type proportions (torches, magic stones, fireflies)
  lightInfo.torchProportion      = m_settings.torchProportion;
  lightInfo.magicStoneProportion = m_settings.magicStoneProportion;
  lightInfo.fireflyProportion    = m_settings.fireflyProportion;

  // Per-light-type parameters
  lightInfo.torchHeight    = m_settings.torchHeight;
  lightInfo.torchIntensity = m_settings.torchIntensity;
  lightInfo.torchSize      = m_settings.torchSize;
  lightInfo.torchColorCool = m_settings.torchColorCool;
  lightInfo.torchColorHot  = m_settings.torchColorHot;

  lightInfo.magicStoneIntensity = m_settings.magicStoneIntensity;
  lightInfo.magicStoneSize      = m_settings.magicStoneSize;
  lightInfo.magicStoneColor1    = m_settings.magicStoneColor1;
  lightInfo.magicStoneColor2    = m_settings.magicStoneColor2;
  lightInfo.magicStoneColor3    = m_settings.magicStoneColor3;

  lightInfo.fireflyIntensity = m_settings.fireflyIntensity;
  lightInfo.fireflySize      = m_settings.fireflySize;
  lightInfo.fireflySpeedKmh  = m_settings.fireflySpeedKmh;
  lightInfo.fireflyColor     = m_settings.fireflyColor;

  // Vary seed based on density and mode so different modes give different distributions
  lightInfo.seed = 12345 + uint32_t(std::clamp(m_settings.lightDensity, 0.0f, 1.0f) * 1000000.0f);

  // Provide terrain object for accurate height queries
  lightInfo.terrain = &m_terrain;
  return lightInfo;
}

// Regenerate the static-light set (torches, magic stones, fireflies) from
// the configured density + per-type proportions. Replaces SceneDx12's light
// buffer wholesale; dynamic lights (spell projectiles, flashlight) are
// re-merged in updateFlashlight() right after.
void Renderer::regenerateLights()
{
  LoadingScreen::instance().dispatchToMainThreadAndWait([this] { m_context->waitIdle(); });

  // Generate trail lights using heightmap data
  lightgen::LightGenerationResult result = lightgen::generateLights(lightCreateInfo());

  // Store static lights and metadata separately for dynamic merging; the
  // version bump makes updateFlashlight() rebuild and re-upload the prefix.
  m_staticLights        = result.renderLights;
  m_staticLightMetadata = result.metadata;
  ++m_staticLightSetVersion;

  // Initially, scene lights = static lights
  m_scene.lights        = result.renderLights;
  m_scene.lightMetadata = result.metadata;

  if(!result.renderLights.empty())
  {
    // Record the light-data upload and the light-grid update into one temp
    // command list and submit once: uploadLightRenderData ends with a memory
    // barrier on the light buffer that already satisfies updateLightGrid's
    // read, so a separate submit+wait is redundant.
    dx12::CommandList cmd = createTempCmdList();
    m_scene.uploadLightRenderData(cmd, m_res, lightBufferCapacityHint());

    m_pushConst.lightCount = uint32_t(result.renderLights.size());

    m_scene.updateLightGrid(cmd, m_res);
    submitAndWaitTempCmdList(cmd);
  }
  else
  {
    LOGW("No lights generated\n");
    m_pushConst.lightCount = 0;
  }
}

// Stores `color` in a light record as a normalized uint8 RGB triple and folds
// its magnitude into the intensity: intensity / kLightIntensityNormalizationFactor
// * |color|, with a pure-black color guarded to zero. The generated lights
// (light_generator.cpp) pack their records the same way.
static void packLightColorAndIntensity(light_shaderio::LightRenderData& light, glm::vec3 color, float intensity)
{
  // A negative channel (an HDR color edit has no lower bound) adds no light.
  color                      = glm::max(color, glm::vec3(0.0f));
  const float colorMagnitude = glm::length(color);
  color                      = colorMagnitude > 1e-6f ? color / colorMagnitude : glm::vec3(0.0f);

  light.colorR    = uint8_t(glm::clamp(color.x, 0.0f, 1.0f) * 255.0f);
  light.colorG    = uint8_t(glm::clamp(color.y, 0.0f, 1.0f) * 255.0f);
  light.colorB    = uint8_t(glm::clamp(color.z, 0.0f, 1.0f) * 255.0f);
  light.intensity = (intensity / lightgen::kLightIntensityNormalizationFactor) * colorMagnitude;
}

void Renderer::placeTorchAtPlayer()
{
  glm::dvec3 eye = g_cameraManip->getEye();
  glm::vec2  posXZ(float(eye.x), float(eye.z));

  terraingen::TerrainSample sample = m_terrain.getFromAbsoluteCoordinates(posXZ.x, posXZ.y);

  light_shaderio::LightRenderData light{};
  light.position   = glm::vec3(posXZ.x, sample.height + m_settings.torchHeight, posXZ.y);
  light.radius     = glm::packHalf1x16(25.0f);
  light.sphereSize = glm::packHalf1x16(m_settings.torchSize);

  packLightColorAndIntensity(light, glm::mix(m_settings.torchColorCool, m_settings.torchColorHot, 0.5f), m_settings.torchIntensity);
  light.spotAnglePacked = 0;
  light.directionPacked = 0;
  light.flags           = TERRAIN_LIGHT_TORCH;

  light_shaderio::LightMetadata meta{};
  meta.basePosition = light.position;
  meta.animPhase    = float(eye.x + eye.z) * 0.1f;  // deterministic but varied phase
  meta.animSpeed    = 1.2f;

  // Hand-placed torches live in their own list, not among the generated ones:
  // in m_staticLights they would sit behind both the "Local Lights" master
  // switch and the per-type torch toggle, and placing one is an explicit
  // request for a light.
  //
  // Bounded, and oldest-first: this list is unfiltered, so without a cap a
  // player leaning on T grows the light buffer without limit.
  if(m_placedLights.size() >= kMaxPlacedLights)
  {
    m_placedLights.erase(m_placedLights.begin());
    m_placedLightMetadata.erase(m_placedLightMetadata.begin());
  }
  m_placedLights.push_back(light);
  m_placedLightMetadata.push_back(meta);
  ++m_staticLightSetVersion;

  updateFlashlight();

  LOGI("Torch placed at (%.1f, %.1f, %.1f)\n", light.position.x, light.position.y, light.position.z);
}

uint32_t Renderer::lightBufferCapacityHint() const
{
  return uint32_t(m_staticLights.size() + kMaxPlacedLights) + kDynamicLightReserve;
}

// Seconds over which a dying light fades out instead of popping. The end fade
// covers timeout; the fizzle covers shrapnel reaching the ground.
static constexpr float kEndFadeSeconds      = 1.0f;
static constexpr float kGroundFizzleSeconds = 1.0f;

// Window over which the ORB (not the light) fades, and the curve it follows.
// These are separate from the intensity fade above because the two are not
// judged the same way: the light's contribution to the forest falls off
// smoothly, but the orb's own radiance is clipped by the scene exposure until
// the fade drops under ~0.27, so a linear fade is invisible for its first
// three quarters and then disappears in a blink. Cubing spends that clipped
// range fast and leaves a long visible tail.
static constexpr float kVisualFadeSeconds = 1.0f;

// Spell projectile lights carry their visual fade in the otherwise-unused
// directionPacked field (they are not spotlights, and the shaders that read a
// light direction gate on TERRAIN_LIGHT_IS_SPOTLIGHT or on a spot angle above 0,
// which only spotlights have; projectile-typed spotlights such as flashlights
// keep their beam direction there). 16 bits is
// far more resolution than a fade needs.
static uint32_t packProjectileFade(float fade)
{
  return uint32_t(glm::clamp(fade, 0.0f, 1.0f) * 65535.0f);
}

// Spawn a new spell projectile (a fast-moving point light with the
// TERRAIN_LIGHT_PROJECTILE flag). The projectile flies forward at
// m_settings.spellSpeed, drags wind behind it (runWindSimulation), and on
// terrain impact spawns a brief flash + N shrapnel fragments via
// updateAnimatedLights().
void Renderer::castSpell()
{
  if(m_animatedLights.size() >= kMaxDynamicLights)
    return;

  glm::vec3 spellOrigin;
  glm::vec3 forward;

  // In aircraft mode, shoot from aircraft position with pitch-aligned direction
  if(m_aircraftEnabled && m_activeAircraft)
  {
    spellOrigin = glm::vec3(m_activeAircraft->getPosition());
    forward     = glm::vec3(m_activeAircraft->getAimDirection());
  }
  else
  {
    glm::dvec3 eye, center, up;
    g_cameraManip->getLookat(eye, center, up);
    spellOrigin = glm::vec3(eye);
    forward     = glm::normalize(glm::vec3(center - eye));
  }

  if(m_onSpellCast)
  {
    // The same branch that chose the origin decides this: a spell fired from
    // the craft has to carry across whatever distance the camera mode has put
    // between the listener and the aircraft.
    m_onSpellCast(spellOrigin, m_aircraftEnabled && m_activeAircraft != nullptr);
  }

  AnimatedLight spell;
  spell.light.position   = spellOrigin;
  spell.light.radius     = glm::packHalf1x16(30.0f);  // Influence radius (meters)
  spell.light.sphereSize = glm::packHalf1x16(0.5f);   // Spell sphere size (meters)

  packLightColorAndIntensity(spell.light, m_settings.spellColor, m_settings.spellIntensity);

  // Point light (not spotlight)
  spell.light.spotAnglePacked = 0;
  spell.light.directionPacked = packProjectileFade(1.0f);

  spell.light.flags = TERRAIN_LIGHT_PROJECTILE;

  spell.velocity           = forward * m_settings.spellSpeed;
  spell.lifetime           = m_settings.spellDuration;
  spell.maxLifetime        = m_settings.spellDuration;
  spell.canExplode         = true;
  spell.spellId            = ++m_spellSerial;
  spell.originalIntensity  = spell.light.intensity;
  spell.originalRadius     = 30.0f;  // Original spell radius
  spell.originalSphereSize = 0.5f;

  m_animatedLights.push_back(spell);
}

// Step every active spell projectile / shrapnel / flash. Three things
// happen per entry: (1) lifetime tick + erase on expiry, (2) integrate
// position with optional gravity (shrapnel only), (3) on terrain hit, the
// main projectile explodes into a flash + ~32 shrapnel fragments. We can't
// modify m_animatedLights while iterating, so newly-spawned explosions
// land in `explosionsToAdd` and merge afterwards.
void Renderer::updateAnimatedLights(float deltaTime)
{
  // Last frame's flashlight positions become the previous ones.
  for(FlashlightTrack& track : m_flashlightTracks)
  {
    track.previous      = track.current;
    track.previousValid = track.currentValid;
    track.currentValid  = false;
  }

  // -------- Step 1: per-light advance + lifetime decay + ground hit-test --------
  std::vector<AnimatedLight> explosionsToAdd;

  for(auto it = m_animatedLights.begin(); it != m_animatedLights.end();)
  {
    it->lifetime -= deltaTime;

    if(it->lifetime <= 0.0f)
    {
      // Remove expired lights
      it = m_animatedLights.erase(it);
    }
    else
    {
      // Store old position for collision detection
      glm::vec3 oldPos        = it->light.position;
      it->previousPosition    = oldPos;
      it->hasPreviousPosition = true;

      // Apply gravity to velocity (for parabolic trajectory)
      const float gravity = 9.81f;  // m/s²
      if(!it->canExplode)           // Only apply gravity to shrapnel, not main spells
      {
        it->velocity.y -= gravity * deltaTime;
      }

      it->light.position += it->velocity * deltaTime;

      // Wind coupling for in-flight spells lives in runWindSimulation().

      // Check for terrain collision
      terraingen::TerrainSample sample = m_terrain.getFromAbsoluteCoordinates(it->light.position.x, it->light.position.z);
      bool hitGround = (it->light.position.y <= sample.height + 0.5f);  // 0.5m above ground = hit

      if(hitGround && !it->canExplode)
      {
        // Shrapnel hit ground: fizzle out over a short window instead of
        // blinking off at contact. Rewriting maxLifetime as well as lifetime
        // is what makes the Step-3 fade restart from full rather than jump to
        // whatever fraction of the original 2.5 s was left. The guard stops it
        // from being re-armed every frame while it sits on the ground.
        if(it->maxLifetime > kGroundFizzleSeconds)
        {
          it->maxLifetime = kGroundFizzleSeconds;
          it->lifetime    = std::min(it->lifetime, kGroundFizzleSeconds);
          it->velocity    = glm::vec3(0.0f);
        }
      }
      if(hitGround && it->canExplode)
      {
        // -------- Step 2: spell impact -> wind pulse + flash + shrapnel cone --------
        // Audio first: oldPos is the pre-step position (i.e. the last one
        // above ground) and it->velocity still holds the approach speed.
        // Both are gone by the end of this block.
        if(m_onSpellImpact)
        {
          glm::vec3 impactPos = oldPos;
          impactPos.y         = sample.height;
          m_onSpellImpact(impactPos, glm::length(it->velocity));
        }

        // Explosion effect: create fragments based on impact physics
        const int32_t numExplosionLights = 32;
        // Explosion speed scales with spell speed
        float       explosionSpeed    = glm::length(it->velocity) * 0.4f;  // 40% of spell speed
        const float explosionDuration = 2.5f;

        // Add a wind velocity pulse at the impact point
        if(m_windMode == ForestDx12::WindMode::eCustomWind)
        {
          glm::vec2 impactPosXZ    = glm::vec2(oldPos.x, oldPos.z);
          float     velocityMag    = glm::length(it->velocity);
          float     impactStrength = std::max(velocityMag * 10.0f, 50.0f);
          m_windDx12.addSpellImpact(impactPosXZ, impactStrength);
        }

        // Create bright flash at impact point
        AnimatedLight flash;
        flash.light.position   = oldPos;
        flash.light.position.y = sample.height + 1.0f;
        flash.light.radius     = glm::packHalf1x16(15.0f);  // Large radius for flash
        flash.light.sphereSize = glm::packHalf1x16(0.3f);   // Flash sphere size (meters)

        // Use same color as original spell but 5x brighter intensity
        flash.light.colorR    = it->light.colorR;
        flash.light.colorG    = it->light.colorG;
        flash.light.colorB    = it->light.colorB;
        flash.light.intensity = it->light.intensity * 5.0f;  // Very bright

        flash.light.spotAnglePacked = 0;
        flash.light.directionPacked = packProjectileFade(1.0f);
        flash.light.flags           = TERRAIN_LIGHT_PROJECTILE | TERRAIN_LIGHT_IS_SPARK;

        // Flash animation properties (in AnimatedLight struct)
        flash.velocity           = glm::vec3(0.0f);  // Stationary
        flash.lifetime           = 0.15f;            // Very brief flash
        flash.maxLifetime        = 0.15f;
        flash.canExplode         = false;
        flash.originalIntensity  = flash.light.intensity;
        flash.originalRadius     = 15.0f;  // Original flash radius
        flash.originalSphereSize = 0.3f;
        explosionsToAdd.push_back(flash);

        // Compute terrain normal at impact point from neighboring heights
        float                     offset       = 1.0f;  // 1 meter offset for gradient computation
        terraingen::TerrainSample centerSample = sample;
        terraingen::TerrainSample rightSample =
            m_terrain.getFromAbsoluteCoordinates(it->light.position.x + offset, it->light.position.z);
        terraingen::TerrainSample forwardSample =
            m_terrain.getFromAbsoluteCoordinates(it->light.position.x, it->light.position.z + offset);

        // Compute tangent vectors
        glm::vec3 tangentRight   = glm::vec3(offset, rightSample.height - centerSample.height, 0.0f);
        glm::vec3 tangentForward = glm::vec3(0.0f, forwardSample.height - centerSample.height, offset);

        // Normal is cross product of tangents
        glm::vec3 terrainNormal = glm::normalize(glm::cross(tangentRight, tangentForward));

        // Get incoming direction
        glm::vec3 incomingDir = glm::normalize(it->velocity);

        // Reflect direction off terrain for main scatter cone
        glm::vec3 reflectedDir = glm::reflect(incomingDir, terrainNormal);

        // Setup random number generator for realistic explosion distribution
        std::random_device                    rd;
        std::mt19937                          rng(rd());
        std::uniform_real_distribution<float> angleDist(0.0f, 2.0f * glm::pi<float>());
        std::uniform_real_distribution<float> radiusDist(0.0f, 1.0f);
        std::uniform_real_distribution<float> speedVariation(0.6f, 1.4f);
        std::uniform_real_distribution<float> heightVariation(0.3f, 1.0f);

        for(int32_t i = 0; i < numExplosionLights; i++)
        {
          if(m_animatedLights.size() + explosionsToAdd.size() >= kMaxDynamicLights)
            break;

          // Random angle around the explosion center
          float angle = angleDist(rng);

          // Use sqrt for uniform area distribution (more particles near center otherwise)
          // Then scale by max spread angle for hemisphere coverage
          float maxSpread  = 1.2f;  // Maximum spread angle in radians (~70 degrees)
          float coneSpread = std::sqrt(radiusDist(rng)) * maxSpread;

          // Create orthogonal basis from upward direction (hemisphere explosion)
          // Blend between reflected direction and pure upward based on randomness
          glm::vec3 baseDir = glm::normalize(glm::mix(reflectedDir, glm::vec3(0, 1, 0), 0.5f));
          glm::vec3 up      = glm::abs(baseDir.y) < 0.99f ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0);
          glm::vec3 right   = glm::normalize(glm::cross(up, baseDir));
          glm::vec3 forward = glm::normalize(glm::cross(baseDir, right));

          // Scatter in a filled cone/hemisphere pattern
          float     offsetX      = cos(angle) * sin(coneSpread);
          float     offsetY      = sin(angle) * sin(coneSpread);
          float     offsetZ      = cos(coneSpread);  // Height component based on spread angle
          glm::vec3 explosionDir = glm::normalize(baseDir * offsetZ + right * offsetX + forward * offsetY);

          // Ensure shrapnel goes upward (flip if pointing down)
          if(explosionDir.y < 0.1f)
          {
            explosionDir.y = 0.1f + radiusDist(rng) * 0.4f;
            explosionDir   = glm::normalize(explosionDir);
          }

          AnimatedLight explosion;
          explosion.light.position   = oldPos;                // Start at impact point
          explosion.light.position.y = sample.height + 1.0f;  // Just above ground
          explosion.light.radius     = glm::packHalf1x16(3.0f);
          explosion.light.sphereSize = glm::packHalf1x16(0.2f);  // Explosion shrapnel sphere size (meters)

          // Use same color as original spell but 3x brighter intensity
          explosion.light.colorR    = it->light.colorR;
          explosion.light.colorG    = it->light.colorG;
          explosion.light.colorB    = it->light.colorB;
          explosion.light.intensity = it->light.intensity * 3.0f;  // Brighter explosion

          explosion.light.spotAnglePacked = 0;
          explosion.light.directionPacked = packProjectileFade(1.0f);
          explosion.light.flags = TERRAIN_LIGHT_PROJECTILE | TERRAIN_LIGHT_IS_SPARK;  // Shrapnel cannot explode

          // Explosion animation properties with randomized speed
          float thisSpeed    = explosionSpeed * speedVariation(rng);
          explosion.velocity = explosionDir * thisSpeed;

          // Add upward component for parabolic arcs
          explosion.velocity.y += thisSpeed * heightVariation(rng);

          explosion.lifetime           = explosionDuration;
          explosion.maxLifetime        = explosionDuration;
          explosion.canExplode         = false;  // Explosion particles don't create more explosions
          explosion.originalIntensity  = explosion.light.intensity;
          explosion.originalRadius     = 3.0f;  // Original shrapnel radius
          explosion.originalSphereSize = 0.2f;

          explosionsToAdd.push_back(explosion);
        }

        // Remove the original spell
        it = m_animatedLights.erase(it);
        continue;
      }

      // -------- Step 3: lifetime fade-out (radius + intensity) --------
      // Fade out as lifetime decreases
      float fadeRatio = it->lifetime / it->maxLifetime;

      // Final-moments fade applied to every animated light, so the main
      // projectile's intensity also reaches zero at timeout instead of
      // blinking out at full.
      float endFade = glm::clamp(it->lifetime / kEndFadeSeconds, 0.0f, 1.0f);

      // Capped at maxLifetime so short-lived lights (the 0.15 s impact flash)
      // fade across their whole life instead of being born already invisible.
      float visualWindow = std::min(kVisualFadeSeconds, it->maxLifetime);
      float visualLinear = glm::clamp(it->lifetime / visualWindow, 0.0f, 1.0f);
      float visualFade   = visualLinear * visualLinear * visualLinear;

      if(!it->canExplode)
      {
        // Shrapnel and flash: smooth fade out including intensity
        // Apply quadratic fade for smoother visual (fade^2 makes it more gradual at first, faster at end)
        float smoothFade = fadeRatio * fadeRatio;

        // Fade both radius and intensity to zero using stored original values
        it->light.radius    = glm::packHalf1x16(it->originalRadius * smoothFade);
        it->light.intensity = it->originalIntensity * smoothFade;
      }
      else
      {
        it->light.radius    = glm::packHalf1x16(it->originalRadius * glm::max(0.3f, fadeRatio));
        it->light.intensity = it->originalIntensity * endFade;
      }

      // The orb's on-screen brightness is deliberately decoupled from the
      // light's intensity (see spellOrbRadiance), so fading the light alone
      // would dim the forest while leaving the sphere at full brightness until
      // it vanished. Hand the shader the fade explicitly: spell projectiles are not
      // spotlights, so directionPacked is unused for them and carries it.
      it->light.directionPacked = packProjectileFade(visualFade);

      // Shrink the drawn sphere as well. Dimming alone is not enough at the
      // size these read on screen -- a few-pixel dot losing brightness looks
      // like it blinked out. Linear (not the cubed curve) so the shrink stays
      // visible across the whole window.
      it->light.sphereSize = glm::packHalf1x16(it->originalSphereSize * visualLinear);

      ++it;
    }
  }

  // -------- Step 4: merge deferred explosions + rebuild flashlight --------
  // Add explosions after iteration is complete
  for(const auto& explosion : explosionsToAdd)
  {
    if(m_animatedLights.size() < kMaxDynamicLights)
      m_animatedLights.push_back(explosion);
  }

  // Rebuild dynamic lights (including flashlight)
  updateFlashlight();
}

// Compute the sky's sun direction from m_settings.timeOfDay (hours) + m_settings.dayOfYear
// (1..365). Standard solar geometry: declination from day of year, hour
// angle from time of day, then convert (elevation, azimuth) to a unit
// vector. Latitude is hard-coded at 45° N (mid-latitudes look-and-feel);
// expose it as config if a polar/equatorial preset is ever added.
void Renderer::updateSunFromTimeAndSeason()
{
  const float latitude = 45.0f * glm::pi<float>() / 180.0f;

  // Solar declination ranges from -23.5° (winter solstice) to +23.5°
  // (summer solstice); the 1.39 rad phase puts the maximum on day 172.
  float dayAngle    = 2.0f * glm::pi<float>() * (m_settings.dayOfYear - 1.0f) / 365.0f;
  float declination = 0.409f * sin(dayAngle - 1.39f);

  // Hour angle based on time of day
  // -180° at midnight, 0° at noon, +180° at next midnight
  float hourAngle = ((m_settings.timeOfDay - 12.0f) / 12.0f) * glm::pi<float>();

  // Solar elevation (altitude)
  float sinElevation = sin(latitude) * sin(declination) + cos(latitude) * cos(declination) * cos(hourAngle);
  float elevation    = asin(glm::clamp(sinElevation, -1.0f, 1.0f));

  // Solar azimuth (compass direction)
  float cosAzimuth = (sin(declination) - sin(latitude) * sinElevation) / (cos(latitude) * cos(elevation));
  float azimuth    = acos(glm::clamp(cosAzimuth, -1.0f, 1.0f));

  // Adjust azimuth for morning (east) vs afternoon (west)
  if(hourAngle > 0.0f)
    azimuth = 2.0f * glm::pi<float>() - azimuth;

  // Convert to Cartesian coordinates (Y-up)
  shaderio::SkyPhysicalParameters& skyParams = m_render.sky.params();
  skyParams.sunDirection.x                   = cos(elevation) * sin(azimuth);
  skyParams.sunDirection.y                   = sin(elevation);
  skyParams.sunDirection.z                   = cos(elevation) * cos(azimuth);
  skyParams.sunDirection                     = glm::normalize(skyParams.sunDirection);
}

void Renderer::toggleFlashlight()
{
  m_settings.flashlightEnabled = !m_settings.flashlightEnabled;
  // The flashlight is rebuilt from m_settings whenever the dynamic light list
  // is; a disabled flashlight is simply not appended.
  updateFlashlight();
}

void Renderer::dropFlashlight()
{
  if(!m_settings.flashlightEnabled)
  {
    // Can't drop a flashlight that isn't enabled
    return;
  }

  m_settings.flashlightDropped = !m_settings.flashlightDropped;

  if(m_settings.flashlightDropped)
  {
    // Dropped from wherever it is carried right now: under the flown aircraft,
    // or from the hand.
    glm::vec3 forward;
    flashlightMountPose(m_settings.droppedFlashlightPosition, forward);

    // Direction: slightly downward (15 degrees down from forward)
    float     downAngle                   = glm::radians(15.0f);
    glm::vec3 downwardForward             = glm::normalize(forward - glm::vec3(0, 1, 0) * glm::sin(downAngle));
    m_settings.droppedFlashlightDirection = downwardForward;

    LOGI("Flashlight dropped at position (%.1f, %.1f, %.1f)\n", m_settings.droppedFlashlightPosition.x,
         m_settings.droppedFlashlightPosition.y, m_settings.droppedFlashlightPosition.z);
  }
  else
  {
    // Picking up: flashlight will follow camera again
    LOGI("Flashlight picked up\n");
  }

  updateFlashlight();
}

// Push one flashlight-like spotlight into m_dynamicLights. Shared by the
// handheld flashlight, the aircraft-mounted headlight, and the per-fleet
// searchlights -- each call site supplies a different intensity multiplier
// on top of m_settings.flashlightIntensity. Caps at kDynamicLightReserve:
// spells stop at kMaxDynamicLights, so they never crowd these lights out.
void Renderer::appendFlashlightLikeLight(const glm::vec3& position, const glm::vec3& previousPosition, const glm::vec3& forwardDir, float intensityMultiplier)
{
  if(m_dynamicLights.size() >= kDynamicLightReserve)
    return;

  light_shaderio::LightRenderData light{};
  light.position = position;
  // Radius = the light's authoritative reach (see lightEffectiveRange, which lets
  // spotlights honor it instead of deriving range from brightness). Scaled by
  // the square root of the intensity multiplier, the inverse-square reach: the
  // 1000x aircraft searchlight reaches about 32x as far as the handheld, which
  // stays at flashlightRange.
  light.radius     = glm::packHalf1x16(m_settings.flashlightRange * std::max(1.0f, std::sqrt(intensityMultiplier)));
  light.sphereSize = glm::packHalf1x16(0.3f);

  packLightColorAndIntensity(light, m_settings.flashlightColor, m_settings.flashlightIntensity);
  light.intensity *= intensityMultiplier;

  float spotAngleRad    = glm::radians(m_settings.flashlightConeAngle);
  light.spotAnglePacked = uint8_t(glm::clamp(spotAngleRad / glm::pi<float>(), 0.0f, 1.0f) * 255.0f);
  light.directionPacked = scene_shaderio::compress_unit_vec(glm::normalize(forwardDir));
  light.flags           = TERRAIN_LIGHT_PROJECTILE | TERRAIN_LIGHT_IS_SPOTLIGHT;

  m_dynamicLights.push_back(light);
  light_shaderio::LightMetadata meta{};
  meta.previousPosition = previousPosition;
  m_dynamicLightMetadata.push_back(meta);
}

glm::vec3 Renderer::trackFlashlightLikeLight(uint32_t slot, const glm::vec3& position)
{
  if(slot >= m_flashlightTracks.size())
    m_flashlightTracks.resize(slot + 1);
  FlashlightTrack& track = m_flashlightTracks[slot];
  track.current          = position;
  track.currentValid     = true;
  return track.previousValid ? track.previous : position;
}

glm::vec3 Renderer::aircraftFlashlightMount(const Aircraft& aircraft) const
{
  const glm::vec3 origin       = glm::vec3(aircraft.getPosition());
  const glm::vec3 heightOffset = glm::vec3(0.0f, m_aircraftDx12.getModelAABBMin().y - kAircraftMountClearance, 0.0f);
  return origin + heightOffset;
}

bool Renderer::flashlightMountPose(glm::vec3& position, glm::vec3& forward) const
{
  // In aircraft mode the light rides under the hull and points along the
  // pitch-aligned aim direction.
  if(m_aircraftEnabled && m_activeAircraft)
  {
    position = aircraftFlashlightMount(*m_activeAircraft);
    forward  = glm::vec3(m_activeAircraft->getAimDirection());
    return true;
  }

  glm::dvec3 eye, center, up;
  g_cameraManip->getLookat(eye, center, up);
  const glm::vec3 origin = glm::vec3(eye);
  forward                = glm::normalize(glm::vec3(center - eye));
  const glm::vec3 right  = glm::normalize(glm::cross(forward, glm::vec3(up)));

  // Slightly to the right and below the eye, where a hand would hold it.
  const glm::vec3 handOffset   = right * kHandOffsetRight;
  const glm::vec3 heightOffset = glm::vec3(0.0f, -kHandOffsetDown, 0.0f);
  position                     = origin + handOffset + heightOffset;
  return false;
}

// Rebuild m_dynamicLights from scratch (animated spells + handheld
// flashlight + per-fleet-aircraft searchlights) and lay m_scene.lights out
// as [static prefix | dynamic tail]. The prefix -- static lights filtered by
// the per-type toggles, then the hand-placed torches -- is only rebuilt when
// its inputs change, which also flags it for a full GPU upload; the tail is
// re-appended on every call. Nothing is uploaded here: uploadAndCountLights()
// does that once per frame in Renderer::render().
void Renderer::updateFlashlight()
{
  m_dynamicLights.clear();
  m_dynamicLightMetadata.clear();
  const bool sceneLightsEnabled = m_settings.enableLights;

  // Census counters for the change-triggered log at the end of this
  // function -- see the comment there.
  uint32_t aircraftSearchlights = 0;
  uint32_t fleetSearchlights    = 0;

  // Spells and the flashlight stay in the light list whatever enableLights
  // says: the setting filters only the generated scenery lights out of the
  // buffer, and LIGHTING_FLAG_ENABLE_LIGHTS follows the buffer (traceRays()).
  for(const auto& animLight : m_animatedLights)
  {
    m_dynamicLights.push_back(animLight.light);
    light_shaderio::LightMetadata meta{};
    meta.previousPosition = animLight.hasPreviousPosition ? animLight.previousPosition : animLight.light.position;
    m_dynamicLightMetadata.push_back(meta);
  }

  // Add the player's handheld flashlight.
  if(m_settings.flashlightEnabled)
  {
    glm::vec3 tempDirection;
    glm::vec3 position;

    if(m_settings.flashlightDropped)
    {
      position      = m_settings.droppedFlashlightPosition;
      tempDirection = m_settings.droppedFlashlightDirection;
      appendFlashlightLikeLight(position, trackFlashlightLikeLight(0, position), tempDirection, 1.0f);
    }
    else
    {
      // Carried: under the flown aircraft as a 1000x searchlight, or in the
      // player's hand.
      const bool onAircraft = flashlightMountPose(position, tempDirection);
      if(onAircraft)
      {
        appendFlashlightLikeLight(position, trackFlashlightLikeLight(0, position), tempDirection, 1000.0f);
        aircraftSearchlights = 1;
      }
      else
      {
        appendFlashlightLikeLight(position, trackFlashlightLikeLight(0, position), tempDirection, 1.0f);
      }
    }
  }

  // One searchlight per fleet aircraft; like the flashlight, independent of
  // the "Local lights" switch.
  if(m_aircraftFleetSearchlights && m_enableAircraftFleet)
  {
    uint32_t fleetCount = std::min<uint32_t>(m_aircraftFleetCount, static_cast<uint32_t>(m_aircraftFleet.size()));
    for(uint32_t i = 0; i < fleetCount; ++i)
    {
      if(m_dynamicLights.size() >= kDynamicLightReserve)
        break;

      const auto&     ac       = m_aircraftFleet[i].aircraft;
      const glm::vec3 position = aircraftFlashlightMount(ac);
      const glm::vec3 forward  = glm::vec3(ac.getAimDirection());
      appendFlashlightLikeLight(position, trackFlashlightLikeLight(1 + i, position), forward, 1000.0f);
      ++fleetSearchlights;
    }
  }

  // Static prefix: filtered static lights, then the hand-placed torches.
  // Rebuilt only when its inputs change; the signature packs the version
  // bumped by every mutation of m_staticLights / m_placedLights with the
  // toggles that drive the filter.
  const uint64_t prefixSignature = (m_staticLightSetVersion << 4) | (uint64_t(sceneLightsEnabled) << 3)
                                   | (uint64_t(m_settings.enableTorches) << 2)
                                   | (uint64_t(m_settings.enableMagicStones) << 1) | uint64_t(m_settings.enableFireflies);
  if(prefixSignature != m_lightPrefixSignature)
  {
    m_lightPrefixSignature = prefixSignature;
    m_lightPrefixDirty     = true;
    m_scene.lights.clear();
    m_scene.lightMetadata.clear();

    if(sceneLightsEnabled)
    {
      for(size_t i = 0; i < m_staticLights.size(); ++i)
      {
        const auto&    light     = m_staticLights[i];
        const uint32_t lightType = light.flags & TERRAIN_LIGHT_TYPE_MASK;
        const bool     included  = (lightType == TERRAIN_LIGHT_TORCH && m_settings.enableTorches)
                              || (lightType == TERRAIN_LIGHT_MAGIC_STONE && m_settings.enableMagicStones)
                              || (lightType == TERRAIN_LIGHT_FIREFLY && m_settings.enableFireflies);
        if(included)
        {
          m_scene.lights.push_back(light);
          m_scene.lightMetadata.push_back(i < m_staticLightMetadata.size() ? m_staticLightMetadata[i] :
                                                                             light_shaderio::LightMetadata{});
        }
      }
    }

    // Hand-placed torches: never filtered, for the same reason spells and the
    // flashlight are not. See the category note on m_staticLights.
    m_scene.lights.insert(m_scene.lights.end(), m_placedLights.begin(), m_placedLights.end());
    m_scene.lightMetadata.insert(m_scene.lightMetadata.end(), m_placedLightMetadata.begin(), m_placedLightMetadata.end());
    m_scene.lightMetadata.resize(m_scene.lights.size());
    m_lightPrefixCount = uint32_t(m_scene.lights.size());
  }
  else
  {
    // Drop the previous tail; the prefix entries in front are still current.
    m_scene.lights.resize(m_lightPrefixCount);
    m_scene.lightMetadata.resize(m_lightPrefixCount);
  }

  // Dynamic tail: spells, flashlight, searchlights. The CPU positions them, so
  // the animation kernel leaves them alone; their metadata carries only the
  // previous-frame position.
  m_scene.lights.insert(m_scene.lights.end(), m_dynamicLights.begin(), m_dynamicLights.end());
  m_scene.lightMetadata.insert(m_scene.lightMetadata.end(), m_dynamicLightMetadata.begin(), m_dynamicLightMetadata.end());

  // The list is uploaded and the light grid rebuilt once per frame in render()
  // (uploadAndCountLights / updateLightGrid).

  // Light census, logged when the composition changes (this runs every frame),
  // so a headless run's log shows whether the aircraft searchlights are in the
  // light list.
  const uint64_t census = (uint64_t(aircraftSearchlights) << 48) | (uint64_t(fleetSearchlights & 0xFFFF) << 32)
                          | (uint64_t(m_dynamicLights.size() & 0xFFFF) << 16) | uint64_t(m_scene.lights.size() & 0xFFFF);
  if(census != m_lightCensusSignature)
  {
    m_lightCensusSignature = census;
    LOGD("Lights: %zu total (%zu dynamic, %u searchlights)\n", m_scene.lights.size(), m_dynamicLights.size(),
         aircraftSearchlights + fleetSearchlights);
  }
}

void Renderer::writeAircraftInstances(dx12::CommandList cmd)
{
  if(!m_aircraftDx12.hasModel())
    return;

  AircraftDx12::InstanceWriteInfo info{};
  assignAccelInstanceTargets(info);
  info.perInstanceIndexMetadata = m_scene.perInstanceIndexMetadataBuffer.address;

  if(m_activeAircraft)
  {
    info.aircraft   = m_activeAircraft;
    info.enabled    = m_aircraftEnabled;
    info.instanceId = 0;
    m_aircraftDx12.writeInstance(cmd, m_res, info);
  }

  if(m_aircraftFleetInitialized)
  {
    uint32_t fleetCapacity = std::min<uint32_t>(m_aircraftFleetMax, static_cast<uint32_t>(m_aircraftFleet.size()));
    uint32_t fleetCount    = std::min(m_aircraftFleetCount, fleetCapacity);
    for(uint32_t i = 0; i < fleetCapacity; ++i)
    {
      info.aircraft   = &m_aircraftFleet[i].aircraft;
      info.enabled    = m_enableAircraftFleet && (i < fleetCount);
      info.instanceId = 1 + i;
      m_aircraftDx12.writeInstance(cmd, m_res, info);
    }
  }
}

// Lazily build the froxel volumetric grid. The grid is sized in tiles of
// `m_froxelTileSize` pixels at *render* resolution (viewportSize), so that
// froxel coordinates trivially map to ray-tracing
// pixel coordinates. Two 3D R16G16B16A16_FLOAT images are allocated for
// temporal blending: m_froxelDataImage is the always-current write
// target; m_froxelDataImagePrev holds the previous frame's data and is
// refreshed by a small image copy at the end of each fog frame (see
// dispatchFroxelVolumetrics). The sampler is trilinear with clamp-to-edge (the
// volume has one mip).
void Renderer::initFroxelVolumetrics()
{
  if(m_froxelDataImage || m_froxelGridAllocFailed)
    return;

  uint32_t tileSize     = static_cast<uint32_t>(m_froxelTileSize);
  uint32_t renderWidth  = m_viewportSize.x;
  uint32_t renderHeight = m_viewportSize.y;
  uint32_t gridX        = (renderWidth + tileSize - 1) / tileSize;
  uint32_t gridY        = (renderHeight + tileSize - 1) / tileSize;
  uint32_t gridZ        = static_cast<uint32_t>(m_froxelSlices);

  // Tile size and grid resolution change together, only when the grid is rebuilt.
  m_froxelConfig.froxelTileSize = tileSize;
  m_froxelConfig.gridResolution = glm::uvec3(gridX, gridY, gridZ);
  m_froxelConfig.screenSize     = glm::vec2(renderWidth, renderHeight);

  // Same rationale as m_bFrameInfo: this buffer travels by shader address to
  // the fog march / apply and froxel passes and is refreshed in-stream. Kept when the grid
  // allocation fails: fog_apply still reads it.
  if(!m_froxelConfigBuffer)
  {
    NVDX12_CHECK(m_alloc.createBuffer(m_froxelConfigBuffer, sizeof(froxel_shaderio::FroxelConfig)));
    dx12::setDebugName(m_froxelConfigBuffer.buffer.Get(), "Froxel config");
    m_res.memoryTracker.addResource("Froxel config", {MemoryTracker::eDeviceBuffer, sizeof(froxel_shaderio::FroxelConfig)});
  }

  // Both images allow unordered access (compute write target) and are
  // copyable, so the post-dispatch copy from current -> prev (which keeps the
  // RT/compositing bindings stable) can run.
  D3D12_RESOURCE_DESC1 imageDesc = DEFAULT_D3D12_RESOURCE_DESC1;
  imageDesc.Dimension            = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
  imageDesc.Width                = gridX;
  imageDesc.Height               = gridY;
  imageDesc.DepthOrArraySize     = UINT16(gridZ);
  imageDesc.Format               = DXGI_FORMAT_R16G16B16A16_FLOAT;
  imageDesc.Flags                = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

  // A small tile size at high resolution can exceed device memory. Fail soft:
  // compositing then skips the froxel term, and the next invalidate retries.
  if(FAILED(m_alloc.createImage(m_froxelDataImage, imageDesc)) || FAILED(m_alloc.createImage(m_froxelDataImagePrev, imageDesc)))
  {
    LOGE(
        "Froxel grid %ux%ux%u could not be allocated; volumetric visibility blur is disabled. "
        "Raise the froxel tile size.\n",
        gridX, gridY, gridZ);
    m_alloc.destroyImage(m_froxelDataImage);
    m_alloc.destroyImage(m_froxelDataImagePrev);
    m_froxelGridAllocFailed = true;
    return;
  }
  m_froxelHistoryValid = false;
  dx12::setDebugName(m_froxelDataImage.image.Get(), "Froxel data image");
  dx12::setDebugName(m_froxelDataImagePrev.image.Get(), "Froxel data image prev");
  {
    uint64_t froxelImageSize = uint64_t(gridX) * gridY * gridZ * dx12::formatBytesPerPixel(imageDesc.Format);
    m_res.memoryTracker.addResource("Froxel data image", {MemoryTracker::eDeviceImage, froxelImageSize});
    m_res.memoryTracker.addResource("Froxel data image prev", {MemoryTracker::eDeviceImage, froxelImageSize});
  }

  const D3D12_SAMPLER_DESC samplerDesc =
      dx12::makeSamplerDesc(D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT, D3D12_TEXTURE_ADDRESS_MODE_CLAMP);

  // Starting layouts of the ping-pong pair: the current volume is the compute
  // write target, the previous one is sampled. dispatchFroxelVolumetrics
  // re-establishes both every frame around the copy.
  {
    dx12::ScopeCommandList cmd(*m_context);
    dx12::cmdImageBarrier(cmd, m_froxelDataImage, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    dx12::cmdImageBarrier(cmd, m_froxelDataImagePrev, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
  }

  // Mirror the two froxel volumes + the sampler into the resource heap so
  // froxel_volumetrics.comp.hlsl (and the compositing visibility blur) can
  // reach them through ResourceDescriptorHeap.  m_froxelDataImage gets two slot
  // pairs -- one written as a storage image (SRV + UAV) for the compute write
  // and one sampled-only for the readers -- and m_froxelDataImagePrev one
  // sampled-image slot.  One CLAMP linear sampler slot serves every froxel
  // read.
  if(m_res.resourceHeap != nullptr)
  {
    m_froxelDataImageSlot = m_res.resourceHeap->acquireImageSlot();
    if(m_froxelDataImageSlot.valid())
    {
      NVDX12_CHECK(m_res.resourceHeap->writeImageSlot(m_froxelDataImageSlot, m_froxelDataImage));
    }

    m_froxelDataPrevTexSlot = m_res.resourceHeap->acquireSlots();
    if(m_froxelDataPrevTexSlot != dx12::kInvalidSlot)
    {
      NVDX12_CHECK(m_res.resourceHeap->writeSampledImageDescriptor(m_froxelDataPrevTexSlot, m_froxelDataImagePrev));
    }

    // Sampled view of the current-frame froxel volume, the resource behind the
    // storage pair above; compositing reads it through this slot, which the
    // compute pass never touches.
    m_froxelDataCurrentTexSlot = m_res.resourceHeap->acquireSlots();
    if(m_froxelDataCurrentTexSlot != dx12::kInvalidSlot)
    {
      NVDX12_CHECK(m_res.resourceHeap->writeSampledImageDescriptor(m_froxelDataCurrentTexSlot, m_froxelDataImage));
    }

    m_froxelDataSamplerSlot = m_res.resourceHeap->acquireSamplerDescriptor(samplerDesc);
  }

  if(!m_froxelPipeline)
    buildFroxelPipeline();
}

void Renderer::deinitFroxelVolumetrics(bool keepPipeline)
{
  if(!keepPipeline)
    m_froxelPipeline.Reset();

  // Release heap slots BEFORE the resources the descriptors point at are
  // torn down by destroyImage().  The heap manager doesn't free the
  // underlying resource (it only re-uses the slot for a future descriptor
  // write), so this must happen on the same control-flow path that
  // destroys the image.
  if(m_res.resourceHeap != nullptr)
  {
    if(m_froxelDataImageSlot.valid())
    {
      m_res.resourceHeap->releaseImageSlot(m_froxelDataImageSlot);
      m_froxelDataImageSlot = {};
    }
    if(m_froxelDataPrevTexSlot != dx12::kInvalidSlot)
    {
      m_res.resourceHeap->releaseSlots(m_froxelDataPrevTexSlot);
      m_froxelDataPrevTexSlot = dx12::kInvalidSlot;
    }
    if(m_froxelDataCurrentTexSlot != dx12::kInvalidSlot)
    {
      m_res.resourceHeap->releaseSlots(m_froxelDataCurrentTexSlot);
      m_froxelDataCurrentTexSlot = dx12::kInvalidSlot;
    }
    if(m_froxelDataSamplerSlot != dx12::kInvalidSlot)
    {
      m_res.resourceHeap->releaseSamplerDescriptor(m_froxelDataSamplerSlot);
      m_froxelDataSamplerSlot = dx12::kInvalidSlot;
    }
  }

  m_res.memoryTracker.removeResource("Froxel config");
  m_res.memoryTracker.removeResource("Froxel data image");
  m_res.memoryTracker.removeResource("Froxel data image prev");

  m_alloc.destroyBuffer(m_froxelConfigBuffer);
  m_alloc.destroyImage(m_froxelDataImage);
  m_alloc.destroyImage(m_froxelDataImagePrev);
  m_froxelGridAllocFailed = false;
}

// Build (or rebuild) the froxel volumetrics compute pipeline on the global
// root signature: every binding the shader touches is reached through the
// resource heap or a shader address carried in push data — see
// FroxelComputePushConstant in shaders/renderer/render_shaderio.h.  Compiles
// the shader and swaps the new pipeline in; on a compile failure the previous
// pipeline stays.
bool Renderer::buildFroxelPipeline()
{
  return m_res.rebuildComputePipeline(m_froxelPipeline, kFroxelVolumetricsShaderPath);
}

void Renderer::recompileFroxelPipeline()
{
  // No grid yet: fog and the wind overlay have never been on, and
  // initFroxelVolumetrics() builds the pipeline on first use.
  if(!m_froxelPipeline && !m_froxelDataImage)
  {
    return;
  }

  LOGI("Recompiling froxel volumetrics pipeline\n");
  if(buildFroxelPipeline())
    LOGI("Froxel volumetrics pipeline recompiled successfully\n");
}

void Renderer::updateFroxelConfig()
{
  // One strength multiplier over the three densities. Applied here rather than
  // on the members themselves so the sliders keep showing what the user typed.
  // With fog off the march still runs for the wind-speed overlay, without any
  // fog or dust.
  const float fogStrength = m_fogEnabled ? std::max(m_fogStrength, 0.0f) : 0.0f;

  m_froxelConfig.nearPlane  = kFogNearPlane;
  m_froxelConfig.farPlane   = m_fogMaxDistance;
  m_froxelConfig.fogDensity = m_fogDensity * fogStrength;

  // Ray tracing dispatches at the viewport size.
  m_froxelConfig.screenSize      = glm::vec2(m_viewportSize.x, m_viewportSize.y);
  m_froxelConfig.fogScattering = m_fogScattering;
  m_froxelConfig.fogAbsorption = m_fogAbsorption;
  m_froxelConfig.fogAnisotropy = m_fogAnisotropy;
  m_froxelConfig.temporalBlend   = m_froxelHistoryValid ? m_fogTemporalBlend : 0.0f;
  m_froxelConfig.depthIsHardware = m_settings.dlssUseHwDepth ? 1u : 0u;
  m_froxelConfig.timeSec       = float(m_animationClockMs) * 0.001f;

  m_froxelConfig.heightFogDensity = m_heightFogDensity * fogStrength;
  m_froxelConfig.heightFogFalloff = m_heightFogFalloff;
  m_froxelConfig.heightFogOffset  = m_heightFogOffset;
  m_froxelConfig.maxFogHeight     = m_maxFogHeight;
  m_froxelConfig.noiseScale       = m_fogNoiseScale;
  m_froxelConfig.noiseStrength    = m_fogNoiseStrength;

  m_froxelConfig.invViewMatrix = glm::mat4(m_finfo.viewInv);
  m_froxelConfig.invProjMatrix = glm::mat4(m_finfo.projInv);

  m_froxelConfig.lightGridConfigAddress = m_scene.lightGridConfigBuffer.address;
  m_froxelConfig.tlasAddress            = m_render.accel.tlasAddress();
  m_froxelConfig.fogEnabled             = m_fogEnabled ? 1 : 0;

  m_froxelConfig.dustDensity          = m_dustDensity * fogStrength;
  m_froxelConfig.dustHeight           = m_dustHeight;
  m_froxelConfig.primaryRaymarchSteps = static_cast<uint32_t>(m_primaryRaymarchSteps);

  m_froxelConfig.fogColor  = m_fogColor;
  m_froxelConfig.dustColor = m_dustColor;

  m_froxelConfig.windGridSize = glm::vec2(m_terrain.size.x, m_terrain.size.y);

  m_froxelConfig.sceneBuffer        = m_scene.sceneBuffer.address;
  m_froxelConfig.windResolution     = m_windDx12.getResolution();
  m_froxelConfig.terrainSize        = glm::vec2(m_terrain.size.x, m_terrain.size.y);
  m_froxelConfig.terrainHeightScale = m_terrain.maxHeight;

  m_froxelConfig.windSpeedOverlay  = m_windSpeedOverlay ? 1u : 0u;
  m_froxelConfig.windOverlayHeight = 20.0f;
}

void Renderer::dispatchFroxelVolumetrics(dx12::CommandList cmd)
{
  // Skip if fog is disabled and wind overlay is also disabled
  if(!m_fogEnabled && !m_windSpeedOverlay)
    return;

  // Lazy initialization - wait until viewport size is valid
  if(!m_froxelDataImage)
  {
    if(m_viewportSize.x == 0 || m_viewportSize.y == 0)
      return;  // Wait for valid viewport size
    initFroxelVolumetrics();
  }
  if(!m_froxelConfigBuffer)
    return;

  // Uploaded before the volume guard below.
  updateFroxelConfig();
  dx12::cmdUpdateBuffer(cmd, *m_context, m_froxelConfigBuffer, 0, sizeof(froxel_shaderio::FroxelConfig), &m_froxelConfig);
  dx12::cmdMemoryBarrier(cmd);

  // A failed first compile leaves no pipeline (recompileFroxelPipeline can
  // retry); a failed grid allocation leaves no image.
  if(!m_froxelPipeline || !m_froxelDataImage)
    return;

  // The current volume is stored through its UAV, the previous one sampled;
  // the depth attachment is read through its UAV.
  dx12::cmdImageBarrier(cmd, m_froxelDataImage, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
  dx12::cmdImageBarrier(cmd, m_froxelDataImagePrev, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
  if(m_render.gBuffer.main.getSize().width != 0)
  {
    dx12::cmdImageBarrier(cmd, m_render.gBuffer.main.getColorImage(GBuffer::eDepth), D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
  }

  render_shaderio::FroxelComputePushConstant pc{};
  pc.froxelConfigAddress       = m_froxelConfigBuffer.address;
  pc.frameIndex                = m_pushConst.frameIndex;
  pc.froxelDataImageSlot       = m_froxelDataImageSlot.srv;
  pc.froxelDataPrevTexSlot     = m_froxelDataPrevTexSlot;
  pc.froxelDataPrevSamplerSlot = m_froxelDataSamplerSlot;
  pc.noiseTextureTexSlot       = m_noiseTexture.getImageSlot();
  pc.noiseTextureSamplerSlot   = m_noiseTexture.getSamplerSlot();
  pc.heightMapTexSlot          = m_terrainDx12.getHeightMapSlot();
  pc.heightMapSamplerSlot      = m_terrainDx12.getHeightMapSamplerSlot();
  pc.depthImageSlot            = m_render.gBuffer.depthImageSlot;

  cmd->SetPipelineState(m_froxelPipeline.Get());

  const uint32_t groupCountX = dx12::getGroupCounts(m_froxelConfig.gridResolution.x, FROXEL_COMPUTE_GROUP_SIZE);
  const uint32_t groupCountY = dx12::getGroupCounts(m_froxelConfig.gridResolution.y, FROXEL_COMPUTE_GROUP_SIZE);

  // Push data lands in the context's upload ring; root parameter 0 of the
  // global root signature points the shader at it.

  // Pass 0 (extinction): one thread per (X,Y) froxel column; evaluates sigmaT
  // for every Z slice.
  pc.passId = 0;
  m_res.cmdPushData(cmd, pc);
  cmd->Dispatch(groupCountX, groupCountY, 1);

  dx12::cmdMemoryBarrier(cmd);

  // Pass 1 (integration): walks each column front-to-back and stores the
  // camera-to-froxel transmittance in alpha.
  pc.passId = 1;
  m_res.cmdPushData(cmd, pc);
  cmd->Dispatch(groupCountX, groupCountY, 1);

  dx12::cmdMemoryBarrier(cmd);

  // Temporal history: this frame's just-written m_froxelDataImage must
  // become the next frame's "prev" read source. Keep m_froxelDataImage as the
  // always-current write target and refresh m_froxelDataImagePrev with a
  // small 3D image copy: the heap slots every consumer holds stay valid, so
  // nothing has to be re-bound or idled between frames (a per-frame device
  // idle is observed by Streamline's interposer and stalls DLSS-G frame
  // generation). The copy moves both volumes into the copy layouts; the
  // current one goes back to being sampled by the compositing pass, the
  // previous one is transitioned at the top of the next fog frame.
  dx12::cmdCopyImage(cmd, m_froxelDataImage, m_froxelDataImagePrev);
  dx12::cmdImageBarrier(cmd, m_froxelDataImage, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);

  // Make the refreshed prev image visible to next frame's compute reads
  // (and to any consumer sampling m_froxelDataImage).
  dx12::cmdMemoryBarrier(cmd);
  m_froxelHistoryValid = true;
}
