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

// Renderer — top-level orchestrator implementation. Holds the per-frame
// command-recording entry point (render()), the init/deinit lifecycle and
// the aircraft-fleet update. Scene construction lives in renderer_scene.cpp;
// pipeline creation forwards to RayTracingPipeline / PostProcess in
// renderer_pipelines.cpp.

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <random>
#include <set>

#include <glm/gtc/constants.hpp>

#include "app_common.hpp"
#include "app_config.hpp"
#include "renderer.hpp"
#include "forest_lod_config.h"  // getLodDistanceFactor
#include "loading_screen.hpp"

#include "shaders/renderer/render_shaderio.h"
#include "shaders/scene/light_shaderio.h"
// Shared sky header of the HLSL shaders: calcSunColor/calcPhysicalScale for
// FrameInfo::cloudSunColor must use the same formula the miss shader does.
#include "nvpro/dh_sky.h"

#include "nvutils/camera_manipulator.hpp"
std::shared_ptr<nvutils::CameraManipulator> g_cameraManip{};

#include "nvutils/file_operations.hpp"
#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"

#include "dx12/dx12_commands.hpp"


// Process-wide profiler manager. The renderer creates a "Primary Timeline" on
// it in the kAlloc init stage, and ForestElement / app_ui_frame query the same manager for
// their UI panels. Singleton by convention, not enforced.
nvutils::ProfilerManager g_profilerManager;

// Resets the renderer's one-shot allocator and opens its list with the
// descriptor heaps and the global root signature bound, so subsystems can
// dispatch into it directly.
dx12::CommandList Renderer::createTempCmdList()
{
  NVDX12_CHECK(m_tempCmd.begin());
  dx12::CommandList cmd = m_tempCmd.list.Get();
  m_heap->cmdBind(cmd);
  return cmd;
}

void Renderer::submitAndWaitTempCmdList(dx12::CommandList cmd)
{
  NVDX12_CHECK(m_tempCmd.close());

  // The render thread is the only queue submitter (see dx12::Context).
  LoadingScreen::instance().dispatchToMainThreadAndWait([this, cmd] { m_context->submitAndWait(cmd); });
}

// Stash the InitInfo so per-stage methods can reference fields (context,
// ngxContext, ...) without the caller having to keep their copy alive
// across frames. Sets the device context eagerly -- later stages and
// Renderer methods (e.g. createTempCmdList) read it.
void Renderer::beginStagedInit(const InitInfo& info)
{
  m_pendingInitInfo = info;
  m_initialized     = false;

  m_context      = info.context;
  m_viewportSize = info.viewportSize;
}

void Renderer::runInitStage(InitStage stage)
{
  // One branch per stage. Timers and the m_initialized flip live here;
  // isInitialized() turns true after the last stage.
  const InitInfo& info = m_pendingInitInfo;

  // Each stage starts at 0% sub-progress so the splash bar does not keep the
  // previous stage's 100%; long stages (kScene) republish it as they advance.
  setLoaderSubProgress(0.0f);

  switch(stage)
  {
    case InitStage::kAlloc: {
      nvutils::ScopedTimer st("Renderer init [Alloc]");

      initDlssStack(info);
      initShaderCompiler();

      m_res.context = m_context;

      // The process-wide descriptor heaps (shader-visible CBV_SRV_UAV + sampler
      // heaps and their slot allocators) are created by main() and registered
      // on the context; subsystems reach them through `Resources::resourceHeap`
      // instead of poking Renderer internals. The allocator writes buffer UAVs
      // into them, so they are needed first.
      m_heap = m_context->descriptorHeap();
      if(m_heap == nullptr)
      {
        // Request orderly shutdown while the render thread is drawing the splash.
        LOGE("Renderer initialization stopped: no shader-visible descriptor heap is registered on the device context.\n");
        requestExit(1, "descriptor heaps are required and none is registered on the device context");
        return;
      }

      m_alloc.init(m_context, m_heap);
      // Synchronous uploads on the direct queue: the image layout transitions
      // go with the copies, and batches leave through Resources::flushUploads
      // (a batch past the 4 GiB flush size would submit from the appending
      // thread). No block is kept between loads.
      const nvdx12::QueueInfo directQueue = m_context->queueTimeline()->getQueueInfo();
      NVDX12_CHECK(m_uploader.init(
          {.allocator = &m_alloc, .transferQueue = directQueue, .targetQueue = directQueue, .flushSize = ~0u, .keepBlockCount = 0, .debugName = "Renderer uploads"}));

      // Sampler slot 0 is reserved for the linear/repeat default.
      m_samplerPool.init(m_heap);
      NVDX12_CHECK(m_samplerPool.acquireSampler(m_defaultSamplerSlot));
      assert(m_defaultSamplerSlot == 0 && "shaders rely on the default sampler in slot 0");

      NVDX12_CHECK(m_tempCmd.init(*m_context, "Renderer temp command list"));

      initProfiling();

      m_res.allocator      = &m_alloc;
      m_res.uploader       = &m_uploader;
      m_res.samplerPool    = &m_samplerPool;
      m_res.shaderCompiler = &m_shaderCompiler;

      // Publish non-owning views of the scene-level managers through Resources so
      // any code holding a Resources& can reach them. Ownership stays on this
      // class; the views must be cleared in deinit() before this->managers go out
      // of scope (otherwise dangling pointers leak into m_res's lifetime).
      m_res.sceneDx12     = &m_scene;
      m_res.forestDx12    = &m_forestDx12;
      m_res.terrainDx12   = &m_terrainDx12;
      m_res.lightsDx12    = &m_lightsDx12;
      m_res.windDx12      = &m_windDx12;
      m_res.aircraftDx12  = &m_aircraftDx12;
      m_res.scatteredDx12 = &m_scatteredDx12;
      m_res.noiseTexture  = &m_noiseTexture;
      m_res.resourceHeap  = m_heap;

      initShaderCache();

      // NOISE_VOLUME_SIZE^3 R16_SFLOAT noise volume, sampled by clouds, fog dust
      // detail and leaf sub-pixel jitter: anything needing cheap spatial randomness.
      // The fog, froxel and ray-tracing passes index the heap with its slots
      // every frame, so the run cannot continue without it.
      if(!m_noiseTexture.init(m_res, NOISE_VOLUME_SIZE, 0))
      {
        LOGE("Failed to initialize noise texture\n");
        requestExit(1, "the noise volume could not be created");
        return;
      }

      m_forestInfo.maxPlantsPerHectare[forestgen::eLarge]       = appconfig::kDefaultPlantsPerHectareLarge;
      m_forestInfo.maxPlantsPerHectare[forestgen::eMedium]      = appconfig::kDefaultPlantsPerHectareMedium;
      m_forestInfo.maxPlantsPerHectare[forestgen::eSmall]       = appconfig::kDefaultPlantsPerHectareSmall;
      m_forestInfo.maxPlantsPerHectare[forestgen::eGroundCover] = appconfig::kDefaultPlantsPerHectareGroundCover;

      if(m_config)
      {
        const auto& forestConfig                                  = m_config->forest();
        m_forestInfo.maxPlantsPerHectare[forestgen::eLarge]       = forestConfig.large;
        m_forestInfo.maxPlantsPerHectare[forestgen::eMedium]      = forestConfig.medium;
        m_forestInfo.maxPlantsPerHectare[forestgen::eSmall]       = forestConfig.smallPlants;
        m_forestInfo.maxPlantsPerHectare[forestgen::eGroundCover] = forestConfig.groundCover;

        const auto& lod                                       = m_config->assetLodding();
        m_forestInfo.lodOmmSubdivisionLevel                   = lod.lodOmmSubdivisionLevel;
        m_forestInfo.lodOmmScaleFactor                        = lod.lodOmmScaleFactor;
        m_forestInfo.lodGeoErrorInPixels                      = lod.lodGeoErrorInPixels;
        m_forestInfo.lodAnimationErrorInPixels                = lod.lodAnimationErrorInPixels;
        m_forestInfo.lodAnimationSkipErrorInPixels            = lod.lodAnimationSkipErrorInPixels;
        m_forestInfo.terrainStampingTexelErrorInPixels        = lod.terrainStampingTexelErrorInPixels;
        m_forestInfo.terrainStampingDisplacementErrorInPixels = lod.terrainStampingDisplacementErrorInPixels;
        m_forestInfo.terrainStampingTextureDensity            = lod.terrainStampingTextureDensity;
        m_forestInfo.referenceViewportHeightInPixels          = lod.referenceViewportHeightInPixels;
        m_forestInfo.plantDensityFactor                       = lod.plantDensityFactor;
      }

      m_terrainInfo.targetSampleDensity = 2.f;

      if(m_terrainSizeOverride.x > 0 && m_terrainSizeOverride.y > 0)
      {
        m_terrainInfo.targetSizeOverride = m_terrainSizeOverride;
      }
      else
      {
        m_terrainInfo.targetSizeOverride = {-1.f, -1.f};
      }

      m_terrainInfo.randomSeed = 42;

      if(m_useTerrainMapSpec)
      {
        m_terrainInfo.useMapSpec = true;
        m_terrainInfo.mapSpec    = m_terrainMapSpec;
      }

      m_forestInfo.randomSeed          = 42;
      m_forestInfo.overrideTerrainSize = glm::vec2(-1.f);
      // Vertical headroom assumed for the forest when no terrain supplies one
      // (Forest::maxHeight, the bounding-height fallback in createScene).
      m_forestInfo.maxHeight = 300.f;

      g_cameraManip->setSpeed(50.f);
      g_cameraManip->setClipPlanes(glm::vec2(0.01f, 100000.f));

      m_render.rtPipeline.init();

      // The LOD0 coverage / culling / blending defaults live in
      // seedOverridableDefaults() so config can override them; `enabled` has
      // no config key and is seeded here.
      for(size_t i = 0; i < forest_shaderio::RENDER_LOD_COUNT; i++)
        m_forestInstanceWriteInfo.lodWriteInfos[i].enabled = true;
      break;
    }

    case InitStage::kBuffers: {
      nvutils::ScopedTimer st("Renderer init [Buffers]");
      createGpuBuffers();
      break;
    }

    case InitStage::kScene: {
      nvutils::ScopedTimer st("Renderer init [Scene]");
      createScene();
      break;
    }

    // The ray-tracing and post-process pipelines are created on the render
    // thread rather than on this worker: building them while the render thread
    // submits splash frames can lose the device. Dispatching means nothing is
    // submitted while they build, at the cost of a short splash freeze. The
    // per-subsystem compute pipelines of the other stages are built on the worker.
    case InitStage::kRtxPipe: {
      nvutils::ScopedTimer st("Renderer init [RtxPipeline]");
      LoadingScreen::instance().dispatchToMainThreadAndWait([this] { recompileRayTracingPipelines(); });
      break;
    }

    case InitStage::kAuxPipes: {
      nvutils::ScopedTimer st("Renderer init [AuxPipelines]");
      LoadingScreen::instance().dispatchToMainThreadAndWait([this] { recompileAuxPipelines(); });
      break;
    }

    case InitStage::kSky: {
      nvutils::ScopedTimer st("Renderer init [Sky]");
      // The RT shaders, the fog march and compositing sample the baked map every frame.
      if(!m_render.sky.init(m_res) || !m_render.sky.initPipeline(m_res))
      {
        LOGE("Failed to initialize the sky environment map\n");
        requestExit(1, "the sky environment map could not be created");
      }
      break;
    }

    case InitStage::kAccel: {
      nvutils::ScopedTimer st("Renderer init [Accel]");
      // kScene has already loaded the aircraft (one merged BLAS, one instance per aircraft).
      m_render.accel.create(m_res, m_maxInstancesPerZone, m_forestDx12.getMaxInstancesInGlobalPartition());
      break;
    }

    case InitStage::kGBuffer: {
      nvutils::ScopedTimer st("Renderer init [GBuffer]");
      m_render.gBuffer.initDlssOut(m_res);
      // Final stage: drop the cached InitInfo so we don't keep stray
      // pointers (NgxContext, device context) alive longer than needed,
      // and signal "ready" to external pollers.
      m_pendingInitInfo = InitInfo{};
      m_initialized     = true;
      break;
    }

    case InitStage::kCount:
      break;
  }
}

// Profiling: stand up the global profiler timeline + the GPU profiler
// hooked to the direct queue. Order matters -- the GPU profiler must see
// the timeline already created.
void Renderer::initProfiling()
{
  m_profilerTimeline = g_profilerManager.createTimeline({.name = "Primary Timeline"});
  m_profilerGpu.init(m_profilerTimeline, m_context->device(), m_context->queue(), false);
}

// DLSS support probe: cache the NGX context, query whether DLSS-RR is
// supported on this adapter, and demote a DLSS `beautyMode` to eOff when it
// isn't (Off (accumulation) needs no DLSS and stays).
void Renderer::initDlssStack(const InitInfo& info)
{
  Dlss& dlss       = m_render.postprocess.dlss;
  dlss.ngxContext  = info.ngxContext;
  dlss.supported   = (dlss.ngxContext != nullptr);
  dlss.fgSupported = info.streamlineFgSupported;

  if(dlss.supported)
    dlss.supported = DlssRayReconstruction::querySupport(*dlss.ngxContext);

  // "Off (accumulation)" needs no DLSS; only the DLSS modes fall back to Off.
  if(!dlss.supported && dlss.beautyMode != Dlss::eOffAccumulation)
    dlss.beautyMode = Dlss::eOff;
}

// Shader compiler init: the dxc runtime next to the executable, debug info,
// full optimization, the search paths (shaders/ and the ommlod shaders and
// headers from the source tree when it exists, else next to the executable;
// nvdx12/shaders/) and the Shader Model 6.10 define every shader reads. The DXIL
// cache directory is set by initShaderCache().
void Renderer::initShaderCompiler()
{
  if(FAILED(m_shaderCompiler.init()))
  {
    LOGE("Shader compiler initialization failed (dxcompiler.dll next to the executable is required)\n");
  }
  m_shaderCompiler.setDebugInfo(true);
  m_shaderCompiler.setOptimizationLevel(3);
  m_shaderCompiler.setMaxShaderModel(m_context->features().shaderModel);
  m_shaderCompiler.addGlobalDefine("FOREST_HAS_SM_6_10", m_context->features().shaderModel610 ? "1" : "0");
  if(forestNoTrifetchEnv())
  {
    m_shaderCompiler.addGlobalDefine("FOREST_NO_TRIFETCH", "1");
    LOGW("DXFOREST_NO_TRIFETCH set: forest hit shaders read their vertex position buffers instead of the BLAS\n");
  }

  {
    const std::filesystem::path exepath   = nvutils::getExecutablePath().parent_path();
    const std::filesystem::path sourceDir = exepath / std::filesystem::path(TARGET_EXE_TO_SOURCE_DIRECTORY);
    // Source tree first (development builds), then the copy next to the
    // executable (install and package layouts).
    m_shaderCompiler.addSearchPath(sourceDir / "shaders");
    m_shaderCompiler.addSearchPath(exepath / "shaders");
    m_shaderCompiler.addSearchPath(sourceDir / "libs/ommlod/include");
    m_shaderCompiler.addSearchPath(exepath / "libs/ommlod/include");
    m_shaderCompiler.addSearchPath(sourceDir / "libs/ommlod/shaders");
    m_shaderCompiler.addSearchPath(exepath / "libs/ommlod/shaders");
    // <nvdx12/shaders/bindless.h> resolves against the copy next to the
    // executable or the nvpro_core2 checkout the build used.
    m_shaderCompiler.addSearchPath(exepath);
    m_shaderCompiler.addSearchPath(std::filesystem::path(DXFOREST_NVPRO_CORE2_DIR));
  }
}

// Shader cache discovery: prefer the path baked into the appconfig, fall
// back to <cwd>/cache. The DXIL cache is shared by every shader compile
// (RT libraries, post-process, terrain compute, etc.).
//
// The CWD-relative fallback is a convenience for ad-hoc runs and is
// flagged with a warning -- launching the executable from a different
// directory will silently land on a different cache, which usually shows
// up as a long first-frame stall. Production / packaged runs should always
// set `cachePath` in the .nvforest so the location is deterministic.
void Renderer::initShaderCache()
{
  if(m_config && !m_config->paths().cachePath.empty())
  {
    m_res.initShaderCache(m_config->paths().cachePath);
  }
  else
  {
    const std::filesystem::path cwdCache = std::filesystem::current_path() / "cache";
    LOGW(
        "Shader cache path was not configured; falling back to '%s' (relative to the current working directory). "
        "Set cachePath in the .nvforest to make this deterministic.\n",
        nvutils::utf8FromPath(cwdCache).c_str());
    m_res.initShaderCache(cwdCache);
  }
}

void Renderer::deinit()
{
  // m_context is set by beginStagedInit (onAttach, or onUIRender once the
  // startup dialog has returned) before the loader thread runs kAlloc; without
  // a context nothing was created.
  if(m_context == nullptr)
  {
    // Start-up never reached beginStagedInit (e.g. the config dialog was
    // canceled), but Streamline may already have hooked the factory: shut it
    // down so its plugins are released before the device goes away.
    m_render.postprocess.dlss.streamline.deinit();
    return;
  }

  m_context->waitIdle();

  if(m_res.allocator == nullptr)
  {
    // kAlloc never ran (window closed before the loader thread started) or
    // stopped before the Resources views were wired (unsupported device). Only
    // what it created exists; the subsystem deinits would dereference null views.
    m_render.postprocess.dlss.deinit(m_alloc);
    m_profilerGpu.deinit();
    m_uploader.deinit();
    m_alloc.deinit();
    if(m_defaultSamplerSlot != dx12::kInvalidSlot)
    {
      m_samplerPool.releaseSampler(m_defaultSamplerSlot);
      m_defaultSamplerSlot = dx12::kInvalidSlot;
    }
    m_samplerPool.deinit();
    m_heap    = nullptr;
    m_tempCmd = {};
    m_shaderCompiler.deinit();
    // The timeline is created after the heap check, so it may not exist here
    // (destroyTimeline asserts on an unknown timeline).
    if(m_profilerTimeline != nullptr)
    {
      g_profilerManager.destroyTimeline(m_profilerTimeline);
      m_profilerTimeline = nullptr;
    }
    m_initialized = false;
    return;
  }

  destroyResources();

  // Clear the non-owning manager views before m_scene / m_forestDx12 / ... are
  // destroyed as members of this class.
  m_res.sceneDx12     = nullptr;
  m_res.forestDx12    = nullptr;
  m_res.terrainDx12   = nullptr;
  m_res.lightsDx12    = nullptr;
  m_res.windDx12      = nullptr;
  m_res.aircraftDx12  = nullptr;
  m_res.scatteredDx12 = nullptr;
  m_res.noiseTexture  = nullptr;
  m_res.resourceHeap  = nullptr;
  m_initialized       = false;
}


// Allocate one mapped {imageSlot, samplerSlot} pair per scene texture,
// plus a zeroed safety margin (including for an empty scene).
// Fill the mapping before the terrain texture bake; populateRtBindings
// refreshes it after resource changes. Shaders must check texture presence
// before sampling: the zeroed margin is not a valid texture descriptor.
void Renderer::allocateRtBindlessTextureSlotsBuffer()
{
  constexpr uint32_t kBindlessSlotSafetyMargin = 4096u;
  const uint32_t     sceneSlotCount            = uint32_t(m_scene.textureImageSlots.size());
  const uint32_t     slotCount  = std::max(sceneSlotCount + kBindlessSlotSafetyMargin, kBindlessSlotSafetyMargin);
  const uint64_t     slotsBytes = slotCount * sizeof(render_shaderio::BindlessTextureSlot);
  // Replace any previous allocation if a scene was already loaded.
  if(m_rtBindlessTextureSlotsBuffer)
  {
    m_res.memoryTracker.removeResource("RT bindless slots", m_rtBindlessTextureSlotsBuffer.bufferSize);
    m_alloc.destroyBuffer(m_rtBindlessTextureSlotsBuffer);
  }
  NVDX12_CHECK(m_alloc.createBuffer(m_rtBindlessTextureSlotsBuffer, slotsBytes,
                                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, dx12::MemoryUsage::eHostUpload));
  dx12::setDebugName(m_rtBindlessTextureSlotsBuffer.buffer.Get(), "RT bindless slots");
  m_res.memoryTracker.addResource("RT bindless slots", {MemoryTracker::eHostBuffer, slotsBytes});

  // Zero the whole array, then fill the first sceneSlotCount entries; the
  // trailing safety margin stays at {0, 0}.
  if(m_rtBindlessTextureSlotsBuffer.mapping != nullptr)
  {
    std::memset(m_rtBindlessTextureSlotsBuffer.mapping, 0, slotsBytes);
    fillBindlessTextureSlots();
  }
}


void Renderer::recompileTerrainPipelines()
{
  m_terrainDx12.reinitPipelines(m_res);
}


namespace {

// Fold an angle in degrees into [-180, 180).
double wrapAngleDegrees(double a)
{
  a = std::fmod(a + 180.0, 360.0);
  if(a < 0.0)
    a += 360.0;
  return a - 180.0;
}

// Frame-rate independent blend factor for an exponential follower with time
// constant `tau` seconds: state = mix(state, target, expBlend(tau, dt)).
double expBlend(double tau, double dt)
{
  return 1.0 - std::exp(-dt / std::max(tau, 1e-4));
}

// Smooth 0..1 ramp of how far `dist` has intruded inside `radius`. Squared so
// both the value and its derivative vanish at the boundary -- a steering term
// built on this fades in without a kink, which a plain linear ramp does not.
double intrusion(double dist, double radius)
{
  double w = glm::clamp(1.0 - dist / std::max(radius, 1e-3), 0.0, 1.0);
  return w * w;
}

}  // namespace

// AI fleet animation: keeps a swarm of aircraft loosely orbiting a point in
// front of the camera, spread out by mutual separation.
//
// Two properties are load-bearing and easy to break:
//
//   * Smoothness. Nothing here assigns a pose. Each aircraft owns an integrated
//     position/velocity/heading; every frame we evaluate an analytic *goal* and
//     steer the velocity toward it through an exponential filter, so bounded
//     acceleration is structural rather than tuned. Every perturbation
//     (separation, map bounds, the anchor chasing the camera) enters as a
//     velocity term and inherits that filtering. Writing the analytic point
//     straight into the transform would turn a clamp or a separation push into
//     a one-frame teleport which, through the velocity-driven tilt and heading,
//     would ripple into the pose for the next second.
//
//   * Visibility. The anchor leads the camera by m_fleetViewLead along the view
//     direction, and the orbits are sized in hundreds of meters. Orbiting the
//     camera's own position on a ~1 km ring is close to the worst case: the
//     aircraft are always ~1 km away, distributed over the full 360°, so only
//     a couple sit in the frustum at any time and the ones that do are specks
//     behind the canopy.
void Renderer::updateAircraftFleet(double deltaTime)
{
  uint32_t fleetCount = std::min(m_aircraftFleetCount, m_aircraftFleetMax);
  if(!m_aircraftDx12.hasModel())
    return;

  if(m_terrain.size.x <= 0.0f || m_terrain.size.y <= 0.0f)
    return;

  // ---- Tuning. Distances in meters, times in seconds. --------------------
  constexpr double kAnchorTau       = 5.0;   // anchor lag behind the camera
  constexpr double kVelocityTau     = 1.1;   // velocity follower; the accel limiter
  constexpr double kApproachGain    = 0.55;  // 1/s: position error -> velocity
  constexpr double kMaxSpeed        = 55.0;
  constexpr double kMaxVerticalRate = 20.0;  // total, including the terrain-following feed-forward
  constexpr double kSeparation      = 45.0;  // soft bubble radius between aircraft
  constexpr double kSeparationSpeed = 14.0;  // m/s of push at full overlap
  constexpr double kCameraBubble    = 90.0;  // don't fly through the viewer
  constexpr double kCameraPushSpeed = 25.0;
  constexpr double kYawGain         = 1.5;    // 1/s: heading error -> turn rate
  constexpr double kMaxYawRate      = 22.0;   // deg/s
  constexpr double kYawRateTau      = 0.7;    // filters the *rate*, bounding angular accel
  constexpr double kEdgeMargin      = 150.0;  // soft map border where aircraft turn back

  // Terrain following. The ground each aircraft sees goes through two cascaded
  // low-pass stages of kGroundTau, probed 2*kGroundTau ahead *in time* along its
  // own track so the cascade's group delay cancels at whatever speed it happens
  // to be flying. Everything vertical reads that estimate; nothing reads the raw
  // sampler except the kHardFloor backstop.
  constexpr double kGroundTau      = 2.2;   // per stage
  constexpr double kMinClearance   = 25.0;  // AGL at which ground resistance reaches full strength
  constexpr double kFloorBand      = 35.0;  // resistance fades in over this, i.e. from 60 m AGL
  constexpr double kFloorPushSpeed = 12.0;  // m/s of climb at full intrusion
  constexpr double kHardFloor      = 5.0;   // backstop only; see the note at the clamp

  // Forward terrain probing, i.e. cliffs. See the probe loop for the geometry.
  constexpr double kObstacleClearance = 45.0;  // height to clear a probed hit by
  constexpr double kObstacleClimbGain = 0.5;   // 1/s floor on the climb demand when stopped
  constexpr double kStandoffRange     = 90.0;  // hold off a blocking face over this range
  constexpr double kStandoffSpeed     = 30.0;  // m/s of backing off at zero range

  const double spread = std::max(double(m_fleetSpread), 40.0);

  // ---- Fleet anchor ------------------------------------------------------
  // Kept up to date even while the fleet is disabled, so switching it on seeds
  // the formation around wherever the camera is looking right now.
  const bool attachActive = m_attachCameraToFleetAircraft && m_enableAircraftFleet && (fleetCount > 0);

  glm::dvec3 eye, center, up;
  g_cameraManip->getLookat(eye, center, up);

  glm::dvec2 viewDir(center.x - eye.x, center.z - eye.z);
  double     viewLen = glm::length(viewDir);
  viewDir            = (viewLen > 1e-6) ? viewDir / viewLen : glm::dvec2(0.0, -1.0);

  glm::dvec2 anchorTarget = glm::dvec2(eye.x, eye.z) + viewDir * double(m_fleetViewLead);

  // Pull the anchor back inside the map, otherwise standing at the border and
  // looking outwards parks the whole fleet on the clamp line. Only half the
  // spread is reserved: the cloud is nearly map-sized, so demanding that all of
  // it fit would pin the anchor near the center and stop the fleet following
  // the camera at all. Aircraft that do overshoot are handled by the soft border
  // steering further down.
  const glm::dvec2 anchorLimit(std::max(0.5 * m_terrain.size.x - 0.5 * spread - kEdgeMargin, 0.0),
                               std::max(0.5 * m_terrain.size.y - 0.5 * spread - kEdgeMargin, 0.0));
  anchorTarget.x = glm::clamp(anchorTarget.x, -anchorLimit.x, anchorLimit.x);
  anchorTarget.y = glm::clamp(anchorTarget.y, -anchorLimit.y, anchorLimit.y);

  // While the camera rides a fleet aircraft, the anchor would chase the very
  // aircraft it positions -- a feedback loop that walks the formation off the
  // map. Freeze it instead and let the leader orbit what it already has.
  const bool anchorFollowsCamera = !attachActive;

  // Places `entry` on its orbit around the current anchor, at rest. Used for the
  // initial fill and whenever the fleet is (re-)enabled.
  auto seedEntry = [&](FleetAircraft& entry) {
    glm::dvec2 xz = m_fleetAnchor + glm::dvec2(entry.homeFrac) * spread
                    + glm::dvec2(std::cos(entry.orbitAngle), std::sin(entry.orbitAngle)) * (entry.orbitRadiusFrac * spread);
    double terrainH = m_terrain.getFromAbsoluteCoordinates(float(xz.x), float(xz.y)).height;

    entry.pos = glm::dvec3(xz.x, terrainH + entry.heightOffset, xz.y);
    entry.vel = glm::dvec3(0.0);
    // Seed both filter stages at the true height, or the first seconds are spent
    // climbing out of a ground estimate of zero.
    entry.groundFilt1 = terrainH;
    entry.groundFilt2 = terrainH;
    entry.yawRate     = 0.0;
    // Face along the orbit tangent (-sin, cos) so nobody spawns pointing the
    // wrong way and swings round during the first second of flight. Aircraft
    // forward is (-sin(yaw), -cos(yaw)), hence the negated arguments.
    entry.yaw = glm::degrees(std::atan2(std::sin(entry.orbitAngle), -std::cos(entry.orbitAngle)));
    entry.aircraft.setPosition(entry.pos);
    entry.aircraft.setOrientation(entry.yaw, 0.0, 0.0);
  };

  if(m_fleetNeedsSeed)
    m_fleetAnchor = anchorTarget;

  // Build the fleet on first use and rebuild it whenever m_aircraftFleetMax
  // changes; otherwise the entries are reused every frame.
  if(m_aircraftFleet.size() != m_aircraftFleetMax)
  {
    m_aircraftFleet.clear();
    m_aircraftFleet.reserve(m_aircraftFleetMax);

    std::mt19937                          rng(1337u + m_aircraftFleetMax * 31u);
    std::uniform_real_distribution<float> angleDist(0.0f, 2.0f * glm::pi<float>());
    std::uniform_real_distribution<float> unitDist(0.0f, 1.0f);
    // Orbit radius is a large fraction of the home scatter on purpose: it is
    // what makes each aircraft's range to the viewer cycle near <-> far. With
    // small orbits every aircraft keeps whatever range it spawned at, so half
    // the fleet is a permanent distant speck and the other half permanently
    // crowds the frame.
    std::uniform_real_distribution<float> radiusFracDist(0.30f, 0.60f);
    // Altitudes well above the ~30 m canopy so they read against the sky; the
    // wide band also stops them looking like a single layer. The lower bound
    // also clears the ground-resistance band, so cruise never fights it.
    std::uniform_real_distribution<float> heightDist(70.0f, 190.0f);
    std::uniform_real_distribution<float> speedDist(16.0f, 28.0f);

    for(uint32_t i = 0; i < m_aircraftFleetMax; ++i)
    {
      FleetAircraft entry{};
      entry.aircraft.init(nullptr, &m_terrain, &m_windDx12);
      entry.aircraft.configureFromBoundingBox(m_aircraftDx12.getModelAABBMin(), m_aircraftDx12.getModelAABBMax());

      entry.orbitAngle      = angleDist(rng);
      entry.phase           = angleDist(rng);
      entry.orbitRadiusFrac = radiusFracDist(rng);
      // sqrt(u) makes the homes area-uniform over the disc rather than
      // radius-uniform, i.e. most aircraft end up out towards the rim and only a
      // minority near the viewer. A radius-uniform draw piles them at the center,
      // which is the crowding this is meant to avoid.
      float homeMag      = std::sqrt(unitDist(rng)) * 0.85f;
      float homeBearing  = angleDist(rng);
      entry.homeFrac     = glm::vec2(std::cos(homeBearing), std::sin(homeBearing)) * homeMag;
      entry.cruiseSpeed  = speedDist(rng);
      entry.heightOffset = heightDist(rng);

      seedEntry(entry);
      m_aircraftFleet.push_back(std::move(entry));
    }
    m_aircraftFleetInitialized = true;
  }

  if(!m_enableAircraftFleet || fleetCount == 0)
  {
    for(auto& entry : m_aircraftFleet)
      entry.aircraft.deactivateWindEmitters();
    // Next enable re-forms the fleet around the current view instead of having
    // them stream in from wherever they were left.
    m_fleetNeedsSeed = true;
    m_fleetAnchor    = anchorTarget;
    return;
  }

  if(m_fleetNeedsSeed)
  {
    for(auto& entry : m_aircraftFleet)
      seedEntry(entry);
    m_fleetNeedsSeed = false;
  }
  else
  {
    // Aircraft brought in by a larger count re-form around the current view
    // too, instead of streaming in from where they were last active.
    for(uint32_t i = m_fleetActiveCount; i < fleetCount; ++i)
      seedEntry(m_aircraftFleet[i]);
  }
  m_fleetActiveCount = fleetCount;

  // Pause has to freeze the fleet too. The aircraft stay in the scene and keep
  // rendering; only their motion, orbit clock and rotor wash stop advancing.
  if(!m_animate)
    return;

  // A hitch (shader recompile, PTLAS rebuild, alt-tab) must not translate into
  // a kilometer of travel in one step. 0.2 s rather than something tighter so a
  // video capture pinned to a low output framerate still advances in real time.
  const double dt = std::min(deltaTime, 0.2);
  if(dt <= 0.0)
    return;

  m_aircraftFleetTime += dt;

  if(anchorFollowsCamera)
    m_fleetAnchor = glm::mix(m_fleetAnchor, anchorTarget, expBlend(kAnchorTau, dt));

  const uint32_t attachIndex = attachActive ? std::min(m_fleetCameraIndex, fleetCount - 1) : UINT32_MAX;

  // ---- Mutual separation, as a steering velocity -------------------------
  // Evaluated on last frame's positions (all of which are already settled) so
  // the result does not depend on iteration order.
  std::vector<glm::dvec3>& avoidance = m_fleetAvoidanceScratch;
  avoidance.assign(fleetCount, glm::dvec3(0.0));
  for(uint32_t i = 0; i < fleetCount; ++i)
  {
    for(uint32_t j = i + 1; j < fleetCount; ++j)
    {
      glm::dvec3 delta = m_aircraftFleet[i].pos - m_aircraftFleet[j].pos;
      double     dist  = glm::length(delta);
      if(dist >= kSeparation)
        continue;

      // Exactly coincident (only reachable right after a seed): split them along
      // a fixed axis rather than dividing by zero.
      glm::dvec3 dir  = (dist > 1e-3) ? delta / dist : glm::dvec3(1.0, 0.0, 0.0);
      glm::dvec3 push = dir * (intrusion(dist, kSeparation) * kSeparationSpeed);
      avoidance[i] += push;
      avoidance[j] -= push;
    }

    if(!attachActive)
    {
      glm::dvec3 delta = m_aircraftFleet[i].pos - eye;
      double     dist  = glm::length(delta);
      if(dist < kCameraBubble)
      {
        glm::dvec3 dir = (dist > 1e-3) ? delta / dist : glm::dvec3(0.0, 1.0, 0.0);
        // Bias upward: passing over the viewer looks intentional, clipping
        // through them at eye level does not.
        avoidance[i] += (dir + glm::dvec3(0.0, 0.5, 0.0)) * (intrusion(dist, kCameraBubble) * kCameraPushSpeed);
      }
    }
  }

  // ---- Integrate ---------------------------------------------------------
  for(uint32_t i = 0; i < fleetCount; ++i)
  {
    FleetAircraft& entry = m_aircraftFleet[i];

    const double radius = std::max(double(entry.orbitRadiusFrac) * spread, 40.0);
    const double omega  = double(entry.cruiseSpeed) / radius;  // rad/s
    // Integrated rather than `phase + t * omega`: omega changes with the spread
    // slider and the radius breathing, and a recomputed absolute angle would
    // teleport the goal.
    entry.orbitAngle = std::fmod(entry.orbitAngle + omega * dt, 2.0 * glm::pi<double>());

    // Slow radial breathing so the orbits don't read as perfect circles. Capped
    // in absolute meters: as a pure fraction of the radius it would induce a
    // radial velocity several times larger than the cruise speed itself.
    const double breathe = std::sin(m_aircraftFleetTime * 0.12 + entry.phase) * std::min(0.08 * radius, 18.0);
    const double r       = radius + breathe;

    const double cosA = std::cos(entry.orbitAngle);
    const double sinA = std::sin(entry.orbitAngle);

    // The cloud is a good fraction of the map, so goals genuinely do fall off
    // the edge near the borders. Clamping the *goal* is fine -- the velocity
    // follower turns the kink into a smooth curve -- where clamping the
    // *position* would snap.
    glm::dvec2 goalXZ = m_fleetAnchor + glm::dvec2(entry.homeFrac) * spread + glm::dvec2(cosA, sinA) * r;
    goalXZ.x          = glm::clamp(goalXZ.x, -0.5 * m_terrain.size.x, 0.5 * m_terrain.size.x);
    goalXZ.y          = glm::clamp(goalXZ.y, -0.5 * m_terrain.size.y, 0.5 * m_terrain.size.y);

    double heightOffset = entry.heightOffset;
    if(i == attachIndex)
    {
      // Camera-attached aircraft varies altitude more: 70m..180m AGL
      double t     = 0.5 + 0.5 * std::sin(m_aircraftFleetTime * 0.08 + entry.phase);
      heightOffset = 70.0 + t * 110.0;
    }

    // ---- Vertical: fly over a low-passed ground, never the raw heightmap -----
    // getFromAbsoluteCoordinates is bilinear over heightmap texels, so its value
    // is only C0: the gradient jumps at every texel edge, which at cruise is a
    // ~2 Hz staircase. Anything reading it per-frame drags that staircase into
    // the altitude, and differencing two samples to get a slope is worse still --
    // the derivative of a piecewise-linear function is piecewise *constant*,
    // i.e. literal steps.
    //
    // Two cascaded stages, not one. The climb rate is read off the difference
    // between them, and a single stage's derivative is (input - output)/tau,
    // which passes the sampler noise through at full amplitude -- worse than
    // reading the raw terrain. With a cascade the rate is
    // (stage1 - stage2)/tau, and stage1 is already filtered.
    const double probeLead = 2.0 * kGroundTau * glm::length(glm::dvec2(entry.vel.x, entry.vel.z));
    {
      const glm::dvec2 hv(entry.vel.x, entry.vel.z);
      const double     hs = glm::length(hv);
      // Probing this far ahead cancels the cascade's 2*tau group delay at
      // whatever speed this aircraft happens to be flying.
      const glm::dvec2 probe =
          (hs > 1.0) ? glm::dvec2(entry.pos.x, entry.pos.z) + hv / hs * probeLead : glm::dvec2(entry.pos.x, entry.pos.z);
      const double groundProbe = m_terrain.getFromAbsoluteCoordinates(float(probe.x), float(probe.y)).height;
      const double blend       = expBlend(kGroundTau, dt);
      entry.groundFilt1        = glm::mix(entry.groundFilt1, groundProbe, blend);
      entry.groundFilt2        = glm::mix(entry.groundFilt2, entry.groundFilt1, blend);
    }

    // Rate of climb the terrain demands, straight out of the cascade. Feeding it
    // forward is what keeps the vertical loop from lagging on long hillsides and
    // sinking into the resistance band.
    const double groundRate = (entry.groundFilt1 - entry.groundFilt2) / kGroundTau;

    const double goalY = entry.groundFilt2 + heightOffset + std::sin(m_aircraftFleetTime * 0.35 + entry.phase) * 3.0;
    const glm::dvec3 goal(goalXZ.x, goalY, goalXZ.y);

    // ---- Look ahead for walls ----------------------------------------------
    // The filtered ground above is the terrain *under* the aircraft; it says
    // nothing about what is in front, and a cliff is exactly the case where
    // those differ. Reacting only to what is underneath means flying at the
    // face, bottoming out on the hard floor and stepping up it.
    //
    // Probe the ground along the track at a spread of ranges and ask two
    // questions of each hit: how fast would we have to climb to top it, and how
    // fast could we still be flying and top it at kMaxVerticalRate. The first is
    // a climb demand, the second a speed limit. Both come out of the same
    // geometry, so a gentle rise produces a gentle climb and no slowdown, while
    // a wall produces a hard slowdown and a full-rate climb, with no special
    // case distinguishing them.
    double obstacleClimb = 0.0;
    double forwardLimit  = kMaxSpeed;
    double blockedRange  = std::numeric_limits<double>::max();
    {
      const glm::dvec2 hv(entry.vel.x, entry.vel.z);
      const double     hs = glm::length(hv);
      // Probe along the track, or -- once a standoff has actually stopped the
      // aircraft -- along where it is trying to go, otherwise the probes stop
      // seeing the wall the moment they succeed in halting it.
      glm::dvec2       toGoal  = goalXZ - glm::dvec2(entry.pos.x, entry.pos.z);
      const double     goalLen = glm::length(toGoal);
      const glm::dvec2 dir     = (hs > 1.0) ? hv / hs : (goalLen > 1e-3 ? toGoal / goalLen : glm::dvec2(0.0, -1.0));

      // 15 m exists only so an aircraft that somehow ends up against a face still
      // sees it; the standoff should mean nothing ever gets that close.
      for(double probeRange : {15.0, 30.0, 70.0, 130.0, 220.0, 340.0})
      {
        const glm::dvec2 p = glm::dvec2(entry.pos.x, entry.pos.z) + dir * probeRange;
        const double     h = m_terrain.getFromAbsoluteCoordinates(float(p.x), float(p.y)).height;

        const double deficit = (h + kObstacleClearance) - entry.pos.y;
        if(deficit <= 0.0)
          continue;  // this probe clears; most of them do, most of the time

        // deficit / (range / speed), plus a floor so the demand does not vanish
        // as the standoff brings the aircraft to a stop in front of the wall.
        obstacleClimb = std::max(obstacleClimb, deficit * std::max(hs / probeRange, kObstacleClimbGain));
        forwardLimit  = std::min(forwardLimit, kMaxVerticalRate * probeRange / deficit);
        blockedRange  = std::min(blockedRange, probeRange);
      }
    }

    // Feed-forward the orbit's own tangential velocity, so the position term
    // only has to correct residual error instead of dragging the aircraft round
    // the circle at a permanent lag. Same idea vertically with groundRate.
    glm::dvec3 desiredVel(-sinA * omega * r, groundRate, cosA * omega * r);
    desiredVel += (goal - entry.pos) * kApproachGain;
    desiredVel += avoidance[i];

    // Climbing to clear a wall overrides the cruise altitude, never lowers it.
    desiredVel.y = std::max(desiredVel.y, std::min(obstacleClimb, kMaxVerticalRate));

    // Ground resistance: a cushion rising smoothly from zero (value and slope)
    // at the top of kFloorBand to kFloorPushSpeed at kMinClearance, measured
    // against the low-passed ground so it adds no texel noise.
    desiredVel.y += intrusion(entry.pos.y - entry.groundFilt2 - kMinClearance, kFloorBand) * kFloorPushSpeed;

    // Soft map border: steer back in over the last kEdgeMargin meters, so the
    // goal clamp above is only ever a backstop. intrusion() is zero further in,
    // so this costs nothing away from the edges.
    const glm::dvec2 halfExtent(0.5 * m_terrain.size.x, 0.5 * m_terrain.size.y);
    desiredVel.x -= std::copysign(intrusion(halfExtent.x - std::abs(entry.pos.x), kEdgeMargin) * 25.0, entry.pos.x);
    desiredVel.z -= std::copysign(intrusion(halfExtent.y - std::abs(entry.pos.z), kEdgeMargin) * 25.0, entry.pos.z);

    // Wall response, horizontal half: limit only the component heading at the
    // wall (lateral motion is how the aircraft gets out), then push it off to a
    // standoff while it climbs. Both are velocity terms eased by kVelocityTau.
    if(blockedRange < std::numeric_limits<double>::max())
    {
      const glm::dvec2 hv(entry.vel.x, entry.vel.z);
      const double     hs = glm::length(hv);
      if(hs > 1e-3)
      {
        const glm::dvec2 dir = hv / hs;
        glm::dvec2       desired(desiredVel.x, desiredVel.z);
        const double     closing = glm::dot(desired, dir);
        if(closing > forwardLimit)
          desired -= dir * (closing - forwardLimit);
        desired -= dir * (intrusion(blockedRange, kStandoffRange) * kStandoffSpeed);
        desiredVel.x = desired.x;
        desiredVel.z = desired.y;
      }
    }

    desiredVel.y      = glm::clamp(desiredVel.y, -kMaxVerticalRate, kMaxVerticalRate);
    double horizSpeed = glm::length(glm::dvec2(desiredVel.x, desiredVel.z));
    if(horizSpeed > kMaxSpeed)
    {
      desiredVel.x *= kMaxSpeed / horizSpeed;
      desiredVel.z *= kMaxSpeed / horizSpeed;
    }

    entry.vel = glm::mix(entry.vel, desiredVel, expBlend(kVelocityTau, dt));
    entry.pos += entry.vel * dt;

    // Hard-floor backstop at the post-move position, reached only when a wall
    // outclimbs kMaxVerticalRate; the position pop beats drawing the aircraft
    // inside the terrain.
    const double hardFloorY = m_terrain.getFromAbsoluteCoordinates(float(entry.pos.x), float(entry.pos.z)).height + kHardFloor;
    if(entry.pos.y < hardFloorY)
    {
      entry.pos.y = hardFloorY;
      entry.vel.y = std::max(entry.vel.y, 0.0);
    }

    // ---- Heading: filter the turn *rate*, not the angle -------------------
    // Clamping the per-frame yaw step instead would bound angular velocity
    // but lets it jump between 0 and the cap in a single frame, which is exactly
    // what reads as a jerk. Filtering the rate bounds angular acceleration too.
    double desiredYawRate = 0.0;
    if(glm::length(glm::dvec2(entry.vel.x, entry.vel.z)) > 1.0)
    {
      glm::dvec2 dir       = glm::normalize(glm::dvec2(entry.vel.x, entry.vel.z));
      double     targetYaw = glm::degrees(std::atan2(-dir.x, -dir.y));
      double     deltaYaw  = wrapAngleDegrees(targetYaw - entry.yaw);
      double     yawLimit  = (i == attachIndex) ? kMaxYawRate * 0.6 : kMaxYawRate;
      desiredYawRate       = glm::clamp(deltaYaw * kYawGain, -yawLimit, yawLimit);
    }
    entry.yawRate = glm::mix(entry.yawRate, desiredYawRate, expBlend(kYawRateTau, dt));
    entry.yaw     = wrapAngleDegrees(entry.yaw + entry.yawRate * dt);

    entry.aircraft.updateExternalMotion(entry.pos, entry.vel, entry.yaw, dt, entry.yawRate);
  }

  for(size_t i = fleetCount; i < m_aircraftFleet.size(); ++i)
  {
    m_aircraftFleet[i].aircraft.deactivateWindEmitters();
  }
}


// Per-frame command recording. The body is intentionally short: each phase
// is a private helper member (declared in renderer.hpp under "render() phase
// helpers"). Each helper records one logical phase of the frame; the
// orchestrator interleaves them with explicit dx12::cmdMemoryBarrier(cmd)
// (SYNC_ALL global barriers) so the dispatch graph stays trivially correct
// (perf cost is acceptable in this demo). Helpers are defined in source order
// just below.
void Renderer::render(dx12::CommandList cmd)
{
  // Phase table of contents (matches the order below):
  //   1. clock advance + light/flashlight animation
  //   2. RT pipeline validity guard (early-out on invalid shaders)
  //   3. playback bookkeeping (recorded camera, recording advance, stats CSV),
  //      then the progressive-accumulation reset on camera change
  //   4. accel rebuild on PTLAS<->TLAS toggle
  //   5. selection / pick resolve + per-frame buffer zeroing
  //   6. projection matrix + FrameInfo upload + sky env-map update
  //   7. wind sim + forest/terrain/lights/scattered instance writes + light
  //      grid + aircraft instance writes + TLAS or PTLAS build
  //   8. froxel volumetrics when fog contributes extinction (the wind-speed
  //      overlay only uploads FroxelConfig)
  //   9. RT pipeline trace
  //  10. fog compute + player/aircraft probes + readback copy + DLSS guide
  //      cleanup + DLSS-RR
  //  11. compositing / tone-map / bloom / local-adaptation / eye-adaptation
  //  12. finalize: stash SL prev matrices, frameIndex++, recording

  // Transient heap slots of executed lists (built-in kernels: luma mips, capture and FG blits) go back to the heap.
  m_context->releaseCompletedSlots();
  // Frees the staging of runtime uploads (accel rebuild) whose batches
  // completed; an idle uploader would keep its last block.
  m_uploader.releaseCompletedAllocations();

#ifdef OUTPUT_RENDER_ALPHA
  // OUTPUT_RENDER_ALPHA forces alpha-output mode for material captures.
  // Volumetric fog reads that channel as a distance, so it has to be off.
  m_fogEnabled = false;
#endif

  // Frame-global heap bind: the two descriptor heaps and the global root
  // signature stay bound for every dispatch below. Only NGX rebinds its own
  // heaps, and runDlssRayReconstruction() restores ours afterwards.
  m_heap->cmdBind(cmd);


  advanceFrameClock();

  // DLSS-G tags the depth guide as hardware depth (sl::Constants has no linear
  // mode), so the linear guide is not used while it runs.
  if(!m_settings.dlssUseHwDepth && m_render.postprocess.dlss.streamline.isFrameGenerationEnabled())
  {
    LOGW("Frame Generation reads hardware depth: \"Use HW depth\" is turned back on\n");
    m_settings.dlssUseHwDepth = true;
  }

  // Per-frame light + flashlight animation. m_deltaTimeMs is in milliseconds;
  // these helpers expect seconds.
  //
  // Pause zeroes the step instead of skipping the calls: spell lights and the
  // wind grid still have to be evaluated and uploaded each frame, they just must
  // not advance.
  const float deltaTimeSec = animationAdvances() ? static_cast<float>(m_deltaTimeMs / 1000.0) : 0.0f;
  updateAnimatedLights(deltaTimeSec);  // also rebuilds the flashlight

  // Stashed for the player wake, which is stepped later in the frame (see
  // stepPlayerWake), with the same pause gate as the lights. The wake ages its
  // trail by a nominal 1/60 s on a zero step (PlayerWakeTracker::update), so
  // pushed foliage still settles while the animation is paused.
  m_playerWakeDeltaSeconds = deltaTimeSec;

  if(!ensureRayTracingPipelinesValid())
    return;

  // Playback sets this frame's camera first, so a cut in the recording resets
  // the accumulation on the frame it happens.
  m_recording.m_renderer = this;
  runPlaybackBookkeeping();

  resetProgressiveAccumIfCameraChanged();

  NVDX12_DBG_SCOPE(cmd);
  rebuildAccelIfRequested(cmd);

  updateLightAnimationFreezeState();
  // effectiveAnimationTime continues from the freeze point when
  // m_settings.enableLightAnimation is toggled back on; the helper above maintains
  // m_frozenTime / m_animationTimeOffset.
  const float effectiveAnimationTime =
      m_settings.enableLightAnimation ? (float(m_animationClockMs) - m_animationTimeOffset) : m_frozenTime;

  const bool instanceFilterActive = resolveSelectionAndPickQueries();

  prepareTouchedPartitionAndInstanceBuffers(cmd);

  const glm::dmat4 proj = buildProjectionMatrix();
  updateFrameInfo(proj);
  uploadFrameInfoAndZeroReadback(cmd);
  // Pushes sky parameters to the GPU-side parameter buffer and re-bakes the
  // latitude-longitude env map if the parameters changed since the last frame.
  m_render.sky.update(cmd);

  dx12::cmdMemoryBarrier(cmd);
  resetPtlasOpsIfNeeded(cmd);
  dx12::cmdMemoryBarrier(cmd);

  runWindSimulation(cmd, deltaTimeSec);

  stepPlayerWake();
  writeForestInstancesPass(cmd, proj, instanceFilterActive);
  writeTerrainInstancesPass(cmd, proj, instanceFilterActive);
  uploadAndCountLights(cmd);
  writeLightInstancesPass(cmd, effectiveAnimationTime);
  writeScatteredObjectsPass(cmd, proj);

  // Rebuild after animation; an empty list clears the previous grid.
  m_scene.updateLightGrid(cmd, m_res);

  writeAircraftInstances(cmd);
  dx12::cmdMemoryBarrier(cmd);

  buildAccelerationStructure(cmd);

  updateFroxelOrFogDisable(cmd);

  debugSkyStats();
  traceRays(cmd);
  dx12::cmdMemoryBarrier(cmd);

  runFogCompute(cmd);
  dx12::cmdMemoryBarrier(cmd);

  // Player collision/climb probe. Deliberately the last thing before the
  // readback copy: the TLAS is built by here, so the probe sees the same world
  // the frame was rendered from.
  {
    const glm::dvec3 eye = g_cameraManip->getEye();
    m_render.playerProbe.dispatch(cmd, m_res, m_render.accel.tlasAddress(), m_readbackDevice.address, glm::vec3(eye),
                                  float(eye.y - m_playerEyeHeight));

    // Aircraft clearance bundle, same slot and for the same reason. The two are
    // mutually exclusive in practice -- one is gated on walk mode, the other on
    // aircraft mode -- so this is never a second dispatch, it is the other one.
    // No barrier between them: they write disjoint ranges of the readback.
    if(m_activeAircraft != nullptr)
    {
      m_render.aircraftProbe.dispatch(cmd, m_res, m_render.accel.tlasAddress(), m_readbackDevice.address,
                                      glm::vec3(m_activeAircraft->getHullCenter()), m_activeAircraft->getClearanceProbeRange());
    }

    dx12::cmdMemoryBarrier(cmd);
  }

  copyReadback(cmd);
  dx12::cmdMemoryBarrier(cmd);

  runDlssRayReconstruction(cmd, proj);
  dx12::cmdMemoryBarrier(cmd);

  runCompositing(cmd);
  dx12::cmdMemoryBarrier(cmd);

  finalizeFrame(proj);
}


// ---- render() phase helpers --------------------------------------------------
// Order matches the orchestrator above. Each helper records a logical phase of
// the per-frame command stream. They are private members because they read /
// mutate Renderer state (m_pushConst, m_finfo, m_render.*, m_forestDx12, ...) and
// the unintuitive mid-frame state must not leak out of this TU.

// Advance m_animationClockMs by this frame's m_deltaTimeMs when animationAdvances(),
// so every animation system queried later in the frame sees the same time. In
// playback the recorded frame times replace both.
void Renderer::advanceFrameClock()
{
  // m_deltaTimeMs / m_fixedDeltaTimeMs are set by updateUiFrameState() at the
  // top of ForestElement::onUIRender, so the UI and the render see the same step.
  if(animationAdvances())
    m_animationClockMs += m_deltaTimeMs;
  if(m_playbackMode && m_recording.m_currentFrame < m_recording.m_frames.size())
  {
    m_frameNbr      = m_recording.m_currentFrame;
    double currTime = m_recording.m_frames[m_recording.m_currentFrame].time;
    if(m_recording.m_currentFrame == 0)
    {
      m_animationClockMs = currTime;
      m_deltaTimeMs      = 0.0f;
      m_cloudOffset      = glm::dvec3(0.0);  // Replay the clouds from the same start
    }
    else
    {
      m_deltaTimeMs      = currTime - m_animationClockMs;
      m_animationClockMs = currTime;
    }
  }
  else
  {
    m_deltaTimeMs = liveDeltaTimeMs();
  }
}

double Renderer::liveDeltaTimeMs() const
{
  return (m_fixedDeltaTimeMs > 0.0) ? m_fixedDeltaTimeMs : (ImGui::GetIO().DeltaTime * 1000.0);
}


// Pipeline-validity guard for the RT pipeline traceRays() binds and the terrain
// pipelines. They share invalidShaderNotified so the LOGE is not repeated every
// frame. Returns false when the caller must skip the rest of the frame.
bool Renderer::ensureRayTracingPipelinesValid()
{
  // The pipeline traceRays binds this frame.
  if(m_render.rtPipeline.pipeline(getCurrentPipeline()) == nullptr)
  {
    if(!m_render.rtPipeline.invalidShaderNotified)
    {
      LOGE("Ray tracing pipeline is not available (shader compilation failed; see the errors above). Frame skipped.\n");
      m_render.rtPipeline.invalidShaderNotified = true;
    }
    return false;
  }

  if(!m_terrainDx12.pipelineValid())
  {
    if(!m_render.rtPipeline.invalidShaderNotified)
    {
      LOGE("Terrain pipeline is not available (shader compilation failed; see the errors above). Frame skipped.\n");
      m_render.rtPipeline.invalidShaderNotified = true;
    }
    return false;
  }
  return true;
}


// Playback-mode bookkeeping: advances the recording cursor and writes the
// stats CSV when the recording finishes (then exits). No-op when not in
// playback mode.
void Renderer::runPlaybackBookkeeping()
{
  if(!m_playbackMode)
    return;

  if(m_recording.playNextFrame() || m_benchMode)
    return;

  // Recording finished. When stats recording is enabled, dump everything to
  // stats.csv (and to LOGI for the test harness) and request shutdown.
  LOGI("====== PLAYBACK FINISHED ======\n");

  if(!m_recordStats)
    return;

  const char* statsPath = "stats.csv";
  FILE*       f         = fopen(statsPath, "wb");
  if(!f)
  {
    std::error_code   ec;
    const std::string absolutePath = nvutils::utf8FromPath(std::filesystem::absolute(statsPath, ec));
    LOGE("Failed to open the stats output file %s\n", ec ? statsPath : absolutePath.c_str());
    requestExit(1, "stats output file could not be opened");
    return;
  }

  fprintf(f, "FrameNbr, ");
  std::set<std::pair<std::string, std::string>> headings;
  const uint32_t                                count = uint32_t(m_recording.m_statsFrames.size());
  for(size_t i = 0; i < count; ++i)
  {
    const CameraRecording::StatsFrame& statsFrame = m_recording.m_statsFrames[i];
    for(const auto& it : statsFrame.statMap)
      headings.insert({it.first, it.second.unit});
  }
  for(const auto& it : headings)
  {
    fprintf(f, "%s, ", it.first.c_str());
    LOGI("%s,,, ", it.first.c_str());
  }
  fprintf(f, "\nCount, ");
  LOGI("\n");
  for(const auto& it : headings)
  {
    fprintf(f, "%s, ", it.second.c_str());
    LOGI("%s,,, ", it.second.c_str());
  }
  fprintf(f, "\n");
  LOGI("\n");

  struct AccumulatedStat
  {
    double  sumValue = 0.0;
    double  minValue = DBL_MAX;
    double  maxValue = -DBL_MAX;
    int32_t count    = 0;
  };
  std::map<std::string, AccumulatedStat> accStats;

  for(size_t i = 0; i < count; ++i)
  {
    const CameraRecording::StatsFrame& statsFrame = m_recording.m_statsFrames[i];

    auto renderElem = statsFrame.statMap.find("Render");
    bool accumulate = renderElem != statsFrame.statMap.end() && renderElem->second.value != 0.0;

    fprintf(f, "%llu, ", static_cast<unsigned long long>(i));

    for(const auto& it : headings)
    {
      bool   floatType = true;
      double value     = 0.0;
      auto   elem      = statsFrame.statMap.find(it.first);
      if(elem != statsFrame.statMap.end())
      {
        value     = elem->second.value;
        floatType = elem->second.unit != "Count";
      }
      if(floatType)
        fprintf(f, "%f, ", value);
      else
        fprintf(f, "%llu, ", static_cast<unsigned long long>(value));
      if(accumulate)
      {
        auto accElem = accStats.find(it.first);
        if(accElem == accStats.end())
          accStats[it.first] = {value, value, value, 1};
        else
        {
          accElem->second.sumValue += value;
          accElem->second.minValue = std::min(accElem->second.minValue, value);
          accElem->second.maxValue = std::max(accElem->second.maxValue, value);
          accElem->second.count++;
        }
      }
    }
    fprintf(f, "\n");
  }
  const bool writeFailed = ferror(f) != 0;
  const bool closeFailed = fclose(f) != 0;
  if(writeFailed || closeFailed)
  {
    std::error_code   ec;
    const std::string absolutePath = nvutils::utf8FromPath(std::filesystem::absolute(statsPath, ec));
    LOGE("Failed to write the stats output file %s\n", ec ? statsPath : absolutePath.c_str());
    requestExit(1, "stats output file could not be written");
    return;
  }

  for(const auto& it : headings)
  {
    auto accElem = accStats.find(it.first);
    if(accElem == accStats.end())
      continue;
    double avg = accElem->second.sumValue / double(accElem->second.count);
    LOGI("%f, %f, %f, ", accElem->second.maxValue, avg, accElem->second.minValue);
  }
  LOGI("\n");

  requestExit(0, "playback finished");
}


// Reset the progressive-accumulation index whenever the camera moved, the
// frame counter just rolled over to zero, or the user is animating
// (animation invalidates accumulation as well).
void Renderer::resetProgressiveAccumIfCameraChanged()
{
  if(m_lastCameraMatrix != g_cameraManip->getViewMatrix() || m_pushConst.frameIndex == 0 || animationAdvances())
  {
    m_pushConst.progressiveRenderIndex = 0;
    m_lastCameraMatrix                 = g_cameraManip->getViewMatrix();
  }
  else
  {
    m_pushConst.progressiveRenderIndex++;
  }
}

// Ask for an orderly shutdown rather than calling exit() from inside the
// render loop or the loader worker. ForestElement picks this up and calls
// dxapp::Application::close(), which lets the run loop finish the frame and
// then tear down through Application::deinit -> onDetach -> Renderer::deinit,
// where the device idle that DLSS-RR's resource release depends on
// actually happens.
//
// First caller wins: an init failure that trips this should not have its exit
// code overwritten by a later, more routine request.
void Renderer::requestExit(int32_t exitCode, const char* reason)
{
  if(m_exitRequested.load())
    return;
  m_exitCode = exitCode;
  m_exitRequested.store(true);
  LOGI("Shutting down: %s (exit code %d).\n", reason != nullptr ? reason : "no reason given", exitCode);
}


// PTLAS<->TLAS or fast-trace<->fast-build UI toggle. The backing buffers
// change size, so the queue is drained before they are destroyed: submitted
// frames may still reference them, and the device idle is the simplest
// correctness guarantee.
void Renderer::rebuildAccelIfRequested(dx12::CommandList cmd)
{
  if(m_render.accel.needRebuild())
  {
    m_render.accel.clearRebuildRequest();
    m_context->waitIdle();
    m_render.accel.rebuild(m_res, cmd, m_maxInstancesPerZone, m_forestDx12.getMaxInstancesInGlobalPartition());
    m_scatteredDx12.requestRewrite();
    m_pushConst.frameIndex             = 0;
    m_pushConst.progressiveRenderIndex = 0;
  }
}


// Bookkeep m_frozenTime / m_animationTimeOffset across light-animation
// toggles so that re-enabling animation continues from where it was
// frozen, rather than snapping to the current animation clock.
void Renderer::updateLightAnimationFreezeState()
{
  const float currentClockMs = float(m_animationClockMs);

  if(m_previousEnableLightAnimation && !m_settings.enableLightAnimation)
  {
    // Animation was just disabled - freeze at current animation time
    m_frozenTime = currentClockMs - m_animationTimeOffset;
  }
  else if(!m_previousEnableLightAnimation && m_settings.enableLightAnimation)
  {
    // Animation was just re-enabled - set offset so animation continues from frozen point
    m_animationTimeOffset = currentClockMs - m_frozenTime;
  }
  m_previousEnableLightAnimation = m_settings.enableLightAnimation;
}


// Consume the previous frame's pick readback (alt-click hit), then update
// m_finfo's selection-filter fields. A selection change resets frameIndex and
// progressiveRenderIndex (DLSS history and accumulation restart). Returns the
// instanceFilterActive flag, which downstream instance-write helpers need
// to gate per-plant / per-node filtering.
bool Renderer::resolveSelectionAndPickQueries()
{
  // Read pick result from forest readback (one frame after submission)
  if(m_pickQuerySubmitted && m_forestDx12.m_readback)
  {
    m_selectedNodeIndexInPlant = m_forestDx12.m_readback->pickResultNodeIndex;
    m_pickQuerySubmitted       = false;
  }

  uint32_t effectivePlantIndex = m_selectedPlantFilter ? m_selectedPlantIndex : ~0u;
  // Instance filter requires both the plant index (always set by alt-click) and the resolved node index
  bool instanceFilterActive = m_selectedInstanceFilter && m_selectedPlantIndex != ~0u && m_selectedNodeIndexInPlant != ~0u;

  m_finfo.selectedPlantFilter = (effectivePlantIndex != ~0u) ? 1u : 0u;
  if(m_finfo.selectedPlantIndex != effectivePlantIndex)
  {
    m_pushConst.frameIndex             = 0;
    m_pushConst.progressiveRenderIndex = 0;
    m_finfo.selectedPlantIndex         = effectivePlantIndex;
  }

  m_finfo.selectedInstanceFilter  = instanceFilterActive ? 1u : 0u;
  uint32_t effectiveInstanceValue = instanceFilterActive ? 0u : ~0u;
  if(m_finfo.selectedInstanceIndex != effectiveInstanceValue)
  {
    m_pushConst.frameIndex             = 0;
    m_pushConst.progressiveRenderIndex = 0;
    m_finfo.selectedInstanceIndex      = effectiveInstanceValue;
  }
  return instanceFilterActive;
}


// Reset the touched-partition counters (PTLAS) or zero the instance
// descriptor buffer (regular TLAS) at the start of each frame. Frame 0
// resets everything; subsequent frames only reset the per-frame counter
// slot inside the touched-partition buffers (PTLAS).
void Renderer::prepareTouchedPartitionAndInstanceBuffers(dx12::CommandList cmd)
{
  if(m_pushConst.frameIndex == 0)
  {
    if(!m_render.accel.useRegularTlas())
    {
      // Reset the timestamps for the touched partitions (PTLAS only)
      dx12::cmdFillBuffer(cmd, *m_context, m_touchedPartitionsWritten, 0, (m_pushConst.partitionCount + 2) * sizeof(uint32_t), 0);
      dx12::cmdFillBuffer(cmd, *m_context, m_touchedPartitionsUpdated, 0, (m_pushConst.partitionCount + 2) * sizeof(uint32_t), 0);
    }
    else
    {
      // Clear instance descriptors for regular TLAS
      dx12::cmdFillBuffer(cmd, *m_context, m_render.accel.instanceDescriptors(), 0, ~0ull, 0);
    }
  }
  else
  {
    if(!m_render.accel.useRegularTlas())
    {
      uint32_t zero = 0;
      // Reset the touched partitions counter only (PTLAS only)
      dx12::cmdUpdateBuffer(cmd, *m_context, m_touchedPartitionsWritten,
                            (m_pushConst.partitionCount + 1) * sizeof(uint32_t), sizeof(uint32_t), &zero);
      dx12::cmdUpdateBuffer(cmd, *m_context, m_touchedPartitionsUpdated,
                            (m_pushConst.partitionCount + 1) * sizeof(uint32_t), sizeof(uint32_t), &zero);
    }
  }
}


// Build the projection. Clip-space Y points down: the raygen shaders map the
// top-left pixel to the negative-Y corner when they unproject through
// FrameInfo::projInv, and the ray-traced image never passes through the
// rasterizer's clip-space convention. aspect comes from the render-resolution
// G-buffer, not the output viewport, which is why this cannot just call
// CameraManipulator::getPerspectiveMatrix(): that one uses the window aspect,
// and the two differ whenever DLSS is upscaling.
glm::dmat4 Renderer::buildProjectionMatrix() const
{
  const nvdx12::Extent2D renderSize = m_render.gBuffer.main.getSize();
  const double           aspect     = renderSize.width / double(std::max(renderSize.height, 1u));
  const glm::dvec2       clip       = g_cameraManip->getClipPlanes();

  // perspectiveRH_ZO computes 1/tan(fov/2), so a zero FOV yields an infinite
  // matrix and takes the device down a few frames later.
  const double fov = glm::clamp(g_cameraManip->getFov(), nvutils::CameraConstants::MIN_FOV, nvutils::CameraConstants::MAX_FOV);
  glm::dmat4 proj = glm::perspectiveRH_ZO(glm::radians(fov), aspect, clip.x, clip.y);

  proj[1][1] *= -1;  // Y points down in clip space, matching the pixel-to-ray mapping of the raygen shaders
  return proj;
}


// Populate m_finfo (the GPU-side per-frame uniform). Frame 0 sets both
// projView and previousProjView to the same matrix; subsequent frames roll
// previousProjView one frame behind so motion-vector reconstruction works.
void Renderer::updateFrameInfo(const glm::dmat4& proj)
{
  const glm::dmat4 viewMatrix = g_cameraManip->getViewMatrix();
  if(m_pushConst.frameIndex == 0)
  {
    m_finfo.projView         = proj * viewMatrix;
    m_finfo.previousProjView = m_finfo.projView;
  }
  else
  {
    m_finfo.previousProjView = m_finfo.projView;
    m_finfo.projView         = proj * viewMatrix;
  }

  glm::dmat4 cameraRotation = viewMatrix;
  // Keep only camera orientation (no translation) for cameraToClip.
  cameraRotation[3]        = glm::dvec4(0.0, 0.0, 0.0, 1.0);
  m_finfo.cameraToClip     = proj * cameraRotation;
  m_finfo.cameraToPrevClip = proj * m_prevViewMatrix * glm::inverse(viewMatrix) * cameraRotation;

  m_prevViewMatrix = viewMatrix;

  m_finfo.projInv   = glm::inverse(proj);
  m_finfo.viewInv   = glm::inverse(viewMatrix);
  m_finfo.modeFlags = (uint32_t)m_renderMode;
  m_finfo.farPlane  = float(g_cameraManip->getClipPlanes().y);
  m_finfo.viewportf = glm::vec2(m_viewportWidth, m_viewportHeight);
  {
    glm::dvec3 eye, center, up;
    g_cameraManip->getLookat(eye, center, up);
    m_finfo.viewPos          = glm::vec3(eye);
    m_finfo.windEmitters     = m_windDx12.getEmitterBuffer().address;
    m_finfo.windEmitterCount = m_windDx12.getActiveEmitterCount();
    m_finfo.waterDisturbance = m_windDx12.getWaterDisturbanceBuffer().address;
    m_finfo.windVelocity     = m_windDx12.getVelocityBuffer().address;
    m_finfo.windResolution   = m_windDx12.getResolution();
    m_finfo.windGridSize     = glm::uvec2(m_terrain.size);
  }
  m_finfo.deltaTimeMs = animationAdvances() ? static_cast<float>(m_deltaTimeMs) : 0.0f;

  // Analytic cloud sun color: pure function of the physical-sky parameters,
  // evaluated once per frame here instead of per miss-ray in
  // cloud_density.h::renderVolumetricClouds. The formula is the sky model's
  // (dh_sky.h calcSunColor, which fog_raymarch also calls);
  // FrameInfo::cloudSunColor spells it out.
  {
    const shaderio::SkyPhysicalParameters& sky = m_render.sky.params();

    glm::vec3 sunDirZUp =
        glm::normalize(glm::vec3(sky.sunDirection.x, sky.sunDirection.z, std::max(sky.sunDirection.y, 0.001f)));
    const glm::vec3 sunRadiance = nvpro_shaders::calcSunColor(sunDirZUp, std::max(2.0f, 2.0f + sky.haze));
    const glm::vec2 sunScales = nvpro_shaders::calcPhysicalScale(sky.sunDiskScale, sky.sunGlowIntensity, sky.sunDiskIntensity);
    glm::vec3 sunColor = sunRadiance * sky.rgbUnitConversion * sky.multiplier * 100.0f * sunScales.x / (glm::pi<float>() * 200.0f);

    // Smooth fade as the sun goes below the horizon
    sunColor *= glm::smoothstep(-0.1f, 0.05f, sky.sunDirection.y);

    m_finfo.cloudSunColor = sunColor;
  }

  m_finfo.giCompensationStrength = m_settings.giCompensationStrength;
  m_finfo.dlssGuideFlattenMax    = m_settings.dlssFlattenAlbedoGuide ? RendererSettings::kDlssGuideFlattenMax : 0.0f;

  m_pushConst.spp = m_spp;
}


// Push the FrameInfo upload and zero the readback "this-frame" region; the
// barrier makes both visible to the passes of the frame.
void Renderer::uploadFrameInfoAndZeroReadback(dx12::CommandList cmd)
{
  dx12::cmdUpdateBuffer(cmd, *m_context, m_bFrameInfo, 0, sizeof(render_shaderio::FrameInfo), &m_finfo);
  dx12::cmdFillBuffer(cmd, *m_context, m_readbackDevice, offsetof(render_shaderio::TerrainShaderOutput, numFineTiles), ~0ull, 0);
  dx12::cmdMemoryBarrier(cmd);
}


// Reset the PTLAS write/update operation argCounts back to zero so the
// downstream instance-writer compute kernels can atomicAdd into them.
// No-op for regular TLAS mode (handled by prepareTouchedPartitionAndInstanceBuffers).
void Renderer::resetPtlasOpsIfNeeded(dx12::CommandList cmd)
{
  if(m_render.accel.useRegularTlas())
    return;

  const auto& ptlasBuffers = m_render.accel.partitionedAS().getBuffers();

  // Slot 0 is the WRITE_INSTANCE op every writer appends to; slot 1, the
  // UPDATE_INSTANCE op fed by the forest's update branch, only exists with the
  // PTLAS update path compiled in (FOREST_PTLAS_UPDATE_PATH). The driver reads
  // the records, so ArgData carries GPU virtual addresses.
  dx12::PtlasOperation ptlasOps[2] = {};

  ptlasOps[0].ArgCount              = 0;
  ptlasOps[0].Type                  = D3D12_RTAS_PARTITIONED_TLAS_OPERATION_TYPE_WRITE_INSTANCE;
  ptlasOps[0].ArgData.StartAddress  = ptlasBuffers.instanceWriteInfo.gpuAddress;
  ptlasOps[0].ArgData.StrideInBytes = sizeof(dx12::PtlasWriteInstance);

  uint32_t srcCount = 1;
#if FOREST_PTLAS_UPDATE_PATH
  const bool hasUpdateBuffer = bool(ptlasBuffers.instanceUpdateInfo);
  if(hasUpdateBuffer)
  {
    ptlasOps[1].ArgCount              = 0;
    ptlasOps[1].Type                  = D3D12_RTAS_PARTITIONED_TLAS_OPERATION_TYPE_UPDATE_INSTANCE;
    ptlasOps[1].ArgData.StartAddress  = ptlasBuffers.instanceUpdateInfo.gpuAddress;
    ptlasOps[1].ArgData.StrideInBytes = sizeof(dx12::PtlasUpdateInstance);
    srcCount                          = 2;
  }
#endif

  dx12::cmdUpdateBuffer(cmd, *m_context, ptlasBuffers.operationsInfo, 0, sizeof(dx12::PtlasOperation) * srcCount, &ptlasOps[0]);

  // Number of operation records consumed by the next PTLAS build.
  dx12::cmdUpdateBuffer(cmd, *m_context, ptlasBuffers.operationsCount, 0, sizeof(uint32_t), &srcCount);
}


// Wind simulation update. In Simulated wind it walks the animated-light list to
// produce per-projectile breeze impulses, plus an optional fan effect tied to
// the current pick hit when m_fanEnabled is on; otherwise only the emitters the
// water rings read are kept current (WindDx12::updateWithoutSolver).
// m_windStrength becomes the solver's global wind strength (and, scaled down,
// its ambient breeze); the forest and scatter instance writes and the cloud
// advection read it directly.
void Renderer::runWindSimulation(dx12::CommandList cmd, float deltaTimeSec)
{
  // Set in both wind modes and also when the solver skips the frame: the
  // aircraft drag and the wind bed read it.
  m_windStrength                                = std::clamp(m_windStrength, 0.f, kMaxWindStrength);
  m_windDx12.getWindParams().globalWindStrength = m_windStrength;

  if(m_windMode != ForestDx12::WindMode::eCustomWind)
  {
    // The fan and the walking wake are solver inputs: they go (the fan comes
    // back with Simulated wind). The aircraft move their own emitters.
    m_windDx12.setFanEnabled(false);
    if(m_playerWakeEmitterId >= 0)
    {
      m_windDx12.removeEmitter(m_playerWakeEmitterId);
      m_playerWakeEmitterId = -1;
    }
    m_windDx12.updateWithoutSolver(cmd, m_res, deltaTimeSec);
    return;
  }

  std::vector<WindDx12::ActiveSpell>& activeSpells = m_activeSpellsScratch;
  activeSpells.clear();
  float spellStrengthMult = m_windDx12.getSpellTrajectoryStrength();
  for(const auto& light : m_animatedLights)
  {
    // canExplode flag distinguishes the main projectile from its
    // shrapnel — only the projectile drags wind behind it.
    if(light.canExplode)
    {
      WindDx12::ActiveSpell spell;
      spell.position = glm::vec2(light.light.position.x, light.light.position.z);
      spell.height   = light.light.position.y;  // Altitude for height-based attenuation
      // Subtle spell effect - just a gentle breeze as it passes
      float velocityMag = glm::length(light.velocity);
      spell.strength    = std::max(velocityMag * 0.5f, 2.5f) * spellStrengthMult;
      spell.radius      = 12.0f;
      activeSpells.push_back(spell);
    }
  }
  m_windDx12.setActiveSpells(activeSpells);

  WindDx12::UpdateInfo windUpdateInfo{};
  windUpdateInfo.deltaTime = deltaTimeSec;
  windUpdateInfo.timeSec   = static_cast<float>(m_animationClockMs / 1000.0);  // animation clock, seconds

  const auto* shaderOutput = reinterpret_cast<const render_shaderio::TerrainShaderOutput*>(m_readbackHost.mapping);

  // Player wake: a small disturbance that follows whoever is on foot, so
  // wading through a pool leaves rings behind.
  //
  // Deliberately not conditioned on "am I in water".  It does not need to be:
  // the water surface only raises rings where it has depth, and the emitter's
  // own altitude falloff removes it the moment the camera lifts off the ground.
  // Registering it as an ordinary wind emitter also means the grass leans
  // away from a walker, which is the same disturbance seen on land.
  {
    constexpr double kWakeEyeTolerance = 0.6;  // meters of slack around eye height
    // The width of a person at the waterline, and read as exactly that.  The
    // live injection scales the radius by the emitter's height above ground,
    //
    //    scaledRadius   = radius + altAboveGround * 0.8   (cut off at 1.5x)
    //    geometricAtten = radius / max(radius, altAboveGround)
    //
    // so a half-meter emitter at a walker's 1.7 m eye height still spreads to
    // 1.9 m and reaches 2.8 m -- well clear of the ~3 m wind cell spacing --
    // while the attenuation term reads the radius as a real length and injects
    // 0.5/1.7 of what a 3 m source would.
    constexpr float kWakeRadius = 0.5f;  // meters, a person at the waist
    // Below the foam threshold, or walking near a pond raises whitewater that
    // starts and stops with the player's footsteps.
    //
    // The stir target is clamp(divergence * 5, 0, 1), which this drives past one
    // at the center, so lowering the strength shrinks the disturbed patch rather
    // than softening its peak.  Softening the peak would mean making the stir
    // respond proportionally instead of saturating, which is a change to the
    // wind simulation.
    constexpr float  kWakeStrength  = 0.033f;
    constexpr double kWakeFullSpeed = 2.0;  // m/s for a full-strength wake

    const glm::dvec3 eye  = g_cameraManip->getEye();
    const double     step = glm::length(glm::dvec2(eye.x - m_playerWakeLastEye.x, eye.z - m_playerWakeLastEye.z));
    m_playerWakeLastEye   = eye;

    const double speed = step / std::max(double(deltaTimeSec), 1e-3);
    // Walk mode, not an inference from the camera's height.  A free camera
    // descending towards water passes through the one-eye-height band on its way
    // down, and a height test alone fires for those frames and puts a burst of
    // rings on the surface tied to nothing.  The probe carries walk mode
    // straight from Player::isWalkMode(), so ask rather than guess; the height
    // test stays as the second half of the condition, where it distinguishes
    // standing on the ground from the moment of a jump.
    const double eyeAboveGround = eye.y - double(shaderOutput->probeGroundY);
    const bool   onFoot         = playerProbe().walkModeActive && shaderOutput->probeGroundValid != 0
                        && std::abs(eyeAboveGround - double(m_playerEyeHeight)) < kWakeEyeTolerance;
    const float moving = float(std::clamp(speed / kWakeFullSpeed, 0.0, 1.0));

    if(onFoot && moving > 0.02f)
    {
      const glm::vec2 wakePos(float(eye.x), float(eye.z));
      if(m_playerWakeEmitterId < 0)
        m_playerWakeEmitterId = m_windDx12.addEmitter(wakePos, kWakeStrength * moving, kWakeRadius,
                                                      wind_shaderio::EMITTER_FLAG_ACTIVE | wind_shaderio::EMITTER_FLAG_SURFACE_FINE);
      if(m_playerWakeEmitterId >= 0)
        m_windDx12.updateEmitterWithPhase(m_playerWakeEmitterId, wakePos, kWakeStrength * moving, kWakeRadius, float(eye.y), 0.0f);
    }
    else if(m_playerWakeEmitterId >= 0)
    {
      m_windDx12.removeEmitter(m_playerWakeEmitterId);
      m_playerWakeEmitterId = -1;
    }
  }

  m_windDx12.setFanEnabled(m_fanEnabled);
  if(m_fanEnabled && shaderOutput->hasHit)
  {
    // Use world position directly (wind sim uses world coords)
    glm::vec2 fanPos = glm::vec2(shaderOutput->hitPosition.x, shaderOutput->hitPosition.z);

    // Oscillating strength for a natural fan effect, about 1.4 Hz on the animation clock.
    const float oscillation = 0.7f + 0.3f * static_cast<float>(std::sin(m_animationClockMs * 0.009));
    float       strength    = m_settings.fanStrength * oscillation;

    m_windDx12.setFanPosition(fanPos, strength, m_settings.fanRadius);
  }

  windUpdateInfo.windStrength = m_windStrength;
  {
    dx12::ProfilerGpuTimer::FrameSection timerSection = m_profilerGpu.cmdFrameSection(cmd, "Wind simulation");
    m_windDx12.update(cmd, m_res, windUpdateInfo);
  }
}


// Steps the player wake and builds m_playerWakeBlock, which the forest and the
// scattered-object writers both read. It runs right before those writers rather
// than with the other per-frame animation, because playback applies the
// recorded camera further down the frame than that: the eye up there is still
// the previous pose, and a path starting far from the default camera would read
// as one huge jump every frame. Stepping it immediately before it is consumed
// also guarantees the wake and the instance transforms it deforms come from the
// same camera pose.
void Renderer::stepPlayerWake()
{
  // In Aircraft mode the wake follows the hull, not the chase camera behind it;
  // otherwise it follows the eye. The ring is reset on the handover so it does
  // not drag a wake between the two positions.
  const bool aircraftWake = m_aircraftEnabled && m_activeAircraft != nullptr;
  if(aircraftWake != m_playerWakeFromAircraft)
  {
    m_playerWake.reset();
    m_playerWakeFromAircraft = aircraftWake;
  }

  if(aircraftWake)
  {
    // Speed treated as a full-strength push. Well under the craft's cruise, so
    // ordinary flight saturates the effect and the branches part fully rather
    // than scaling with the throttle.
    constexpr float kAircraftWakeReferenceSpeed = 12.0f;

    const glm::dvec3 half = m_activeAircraft->getHullHalfExtents();

    PlayerWakeTracker::Contact hull;
    hull.radius     = float(std::max(half.x, half.z));
    hull.halfHeight = float(half.y);
    // The hull center is already the center of the contact volume, unlike the
    // player's, which is handed over as an eye position.
    hull.centerOffset   = 0.0f;
    hull.referenceSpeed = kAircraftWakeReferenceSpeed;
    // Spacing and the teleport guard both scale off the hull: at the player's
    // 18 cm the ring would cover four meters, which a craft crosses in a tenth
    // of a second, and every frame would churn the whole trail.
    hull.spacing          = std::max(0.5f, hull.radius * 0.2f);
    hull.teleportDistance = std::max(12.0f, hull.radius * 2.0f);

    m_playerWake.update(glm::vec3(m_activeAircraft->getHullCenter()), m_playerWakeDeltaSeconds, hull);
  }
  else
  {
    m_playerWake.update(glm::vec3(g_cameraManip->getEye()), m_playerWakeDeltaSeconds);
  }
  m_playerWakeBlock = m_playerWake.build();
}

// Forest (vegetation) instance-write compute pipeline. Emits per-instance
// acceleration-structure writes / updates (PTLAS or regular TLAS) plus the
// per-plant animation state. Gated by m_showVegetation OR m_cycleVegetation
// (the cycle path runs ONE frame with empty output to drop all instances).
void Renderer::writeForestInstancesPass(dx12::CommandList cmd, const glm::dmat4& proj, bool instanceFilterActive)
{
  const bool runVegetationPass = m_showVegetation || m_cycleVegetation;
  if(!runVegetationPass)
    return;

  m_forestInstanceWriteInfo.eyePosition = g_cameraManip->getEye();
  m_forestInstanceWriteInfo.playerWake  = m_playerWakeBlock;

  assignAccelInstanceTargets(m_forestInstanceWriteInfo);
#if FOREST_PTLAS_UPDATE_PATH
  if(!m_render.accel.useRegularTlas())
  {
    // The forest is the only writer that also emits UPDATE_INSTANCE records.
    m_forestInstanceWriteInfo.instanceUpdateCountAddress = m_render.accel.instanceUpdateArgCountAddress();
    m_forestInstanceWriteInfo.instanceUpdates = m_render.accel.partitionedAS().getBuffers().instanceUpdateInfo.address;
  }
#endif

  m_forestInstanceWriteInfo.frameIndex = m_pushConst.frameIndex;
  m_forestInstanceWriteInfo.scene      = &m_scene;

  m_forestInstanceWriteInfo.windMode       = m_windMode;
  m_forestInstanceWriteInfo.windStrength   = m_windStrength;
  m_forestInstanceWriteInfo.windResolution = m_windDx12.getResolution();
  m_forestInstanceWriteInfo.freezeLod      = m_freezeLod;

  m_forestInstanceWriteInfo.viewProjection        = proj * g_cameraManip->getViewMatrix();
  m_forestInstanceWriteInfo.animationStopDistance = (!m_animate) ? 0.0f : m_animationStopDistance;

  // Only pass touched partition buffers for PTLAS mode
  m_forestInstanceWriteInfo.touchedPartitionsWritten = m_render.accel.useRegularTlas() ? 0 : m_touchedPartitionsWritten.address;
  m_forestInstanceWriteInfo.touchedPartitionsUpdated = m_render.accel.useRegularTlas() ? 0 : m_touchedPartitionsUpdated.address;
  m_forestInstanceWriteInfo.partitionCount           = m_pushConst.partitionCount;
  m_forestInstanceWriteInfo.useVisibilityBasedUpdate = m_useVisibilityBasedUpdate ? 1 : 0;
  // Plant filter: pass plant index. Instance filter: pass plant + node (both required).
  m_forestInstanceWriteInfo.selectedPlantIndex = (m_selectedPlantFilter || instanceFilterActive) ? m_selectedPlantIndex : ~0u;
  m_forestInstanceWriteInfo.selectedNodeIndexInPlant = instanceFilterActive ? m_selectedNodeIndexInPlant : ~0u;

  // Submit pending pick query to the shader; mark as in-flight for readback next frame.
  m_forestInstanceWriteInfo.pickQueryInstanceIndex = m_pendingPickInstanceIndex;
  if(m_pendingPickInstanceIndex != ~0u)
  {
    m_pickQuerySubmitted       = true;
    m_pendingPickInstanceIndex = ~0u;
  }

  m_forestInstanceWriteInfo.lodSwitchDistanceFactor =
      m_lodSwitchDistanceFactor
      * (getLodDistanceFactor(1.f, m_forestInfo.referenceViewportHeightInPixels, m_viewportHeight, (float)g_cameraManip->getRadFov())
         / getLodDistanceFactor(1.f, m_forestInfo.referenceViewportHeightInPixels));

  m_forestInstanceWriteInfo.resetPtlas = (m_pushConst.frameIndex == 0 || m_cycleVegetation) ? 1 : 0;
  m_forestInstanceWriteInfo.timeMs     = float(m_animationClockMs);
  m_forestInstanceWriteInfo.profiler   = &m_profilerGpu;
  m_forestInstanceWriteInfo.enabled    = m_showVegetation;

  {
    dx12::ProfilerGpuTimer::FrameSection timerSection = m_profilerGpu.cmdFrameSection(cmd, "Tree instances animation");
    if(m_forestEnabled)
    {
      m_forestDx12.writeInstances(cmd, m_res, m_forestInstanceWriteInfo);
    }
  }

  m_cycleVegetation = false;
}


// Terrain instance-write pass. Mirrors the forest pass but for the
// triangle/cluster-LoD terrain. The stamp map is only forwarded when there
// is no active plant/instance filter, since under filtering only the
// selected plant should receive stamps.
void Renderer::writeTerrainInstancesPass(dx12::CommandList cmd, const glm::dmat4& proj, bool instanceFilterActive)
{
  TerrainDx12::InstanceUpdateInfo terrainUpdateInfo{};
  terrainUpdateInfo.viewProjMatrix   = proj * g_cameraManip->getViewMatrix();
  terrainUpdateInfo.eyePosition      = g_cameraManip->getEye();
  terrainUpdateInfo.viewport         = glm::vec2(m_viewportWidth, m_viewportHeight);
  terrainUpdateInfo.timeMs           = float(m_animationClockMs);
  terrainUpdateInfo.windEmitters     = m_windDx12.getEmitterBuffer().address;
  terrainUpdateInfo.windEmitterCount = m_windDx12.getActiveEmitterCount();
  terrainUpdateInfo.windVelocity     = m_windDx12.getVelocityBuffer().address;
  terrainUpdateInfo.windResolution   = m_windDx12.getResolution();
  terrainUpdateInfo.windGridSize     = glm::uvec2(m_terrain.size);

  assignAccelInstanceTargets(terrainUpdateInfo);

  terrainUpdateInfo.scene   = &m_scene;
  terrainUpdateInfo.enabled = m_showTerrain;

  if(m_cycleTerrain)
  {
    terrainUpdateInfo.enabled = false;
    m_cycleTerrain            = false;
  }

  terrainUpdateInfo.useGlobalPartition = m_terrainInGlobalPartition;

  if(m_forestEnabled && m_showVegetation && (!m_selectedPlantFilter || m_selectedPlantIndex == ~0u) && !instanceFilterActive)
  {
    terrainUpdateInfo.stampMap       = accumulatedStampMapBufferAddress();
    terrainUpdateInfo.stampMapSize   = m_forestDx12.m_textureBakerInfo.textureSize;
    terrainUpdateInfo.maxStampHeight = m_forestDx12.m_maxStampHeight;
  }
  else
  {
    terrainUpdateInfo.stampMap       = 0;
    terrainUpdateInfo.stampMapSize   = 0;
    terrainUpdateInfo.maxStampHeight = 0.f;
  }
  terrainUpdateInfo.terrain = m_terrainDx12.getTerrain();

  // The heap-only terrain compute pipelines reach the bindless material
  // textures through the same BindlessTextureSlot[] buffer as the RT
  // pipeline (Renderer::m_rtBindlessTextureSlotsBuffer).
  terrainUpdateInfo.bindlessTextureSlotsAddress = m_rtBindlessTextureSlotsBuffer.address;
  terrainUpdateInfo.bindlessTextureCount        = uint32_t(m_scene.textureImageSlots.size());

  {
    dx12::ProfilerGpuTimer::FrameSection timerSection = m_profilerGpu.cmdFrameSection(cmd, "Terrain update");
    m_terrainDx12.writeInstances(cmd, m_res, terrainUpdateInfo, m_profilerGpu);
  }
}


// Publish this frame's light list to the GPU and update the shader-visible
// count. The static prefix goes up in full only when updateFlashlight()
// rebuilt it, or when the device buffers cannot take the list as a range
// update; otherwise just the dynamic tail is re-sent, a few lights riding
// inside the command buffer.
void Renderer::uploadAndCountLights(dx12::CommandList cmd)
{
  const uint32_t lightCount = uint32_t(m_scene.lights.size());
  m_pushConst.lightCount    = lightCount;
  if(lightCount == 0u)
    return;

  const uint32_t tailCount = lightCount - m_lightPrefixCount;
  if(m_lightPrefixDirty || lightCount > m_scene.lightBufferCapacity())
  {
    // Logged because it should be rare: a line per frame here means the
    // prefix signature is unstable or the tail outgrew the reserve.
    LOGI("Lights: full GPU upload of %u lights (%u static, %u dynamic)\n", lightCount, m_lightPrefixCount, tailCount);
    m_scene.uploadLightRenderData(cmd, m_res, lightBufferCapacityHint());
    m_lightPrefixDirty = false;
  }
  else
  {
    m_scene.uploadLightRange(cmd, m_res, m_lightPrefixCount, tailCount);
  }
}


// Light geometry instance-writer pass: writes the sphere proxies for
// torch / magic-stone / firefly / spell lights into the TLAS. Animation
// (torch bobbing, firefly flight) happens GPU-side inside writeInstances.
void Renderer::writeLightInstancesPass(dx12::CommandList cmd, float effectiveAnimationTime)
{
  LightsDx12::InstanceUpdateInfo lightsUpdateInfo{};
  lightsUpdateInfo.currentTime = effectiveAnimationTime;  // continues from freeze
  // The first frame has no previous time, so its lights report no motion.
  lightsUpdateInfo.previousTime = m_hasPreviousLightAnimationTime ? m_previousLightAnimationTime : effectiveAnimationTime;
  m_previousLightAnimationTime    = effectiveAnimationTime;
  m_hasPreviousLightAnimationTime = true;

  // The WRITE_INSTANCE argCount is shared with the forest / terrain writers:
  // they increment it, then the lights do.
  assignAccelInstanceTargets(lightsUpdateInfo);

  lightsUpdateInfo.scene           = &m_scene;
  lightsUpdateInfo.terrain         = &m_terrain;  // For terrain height sampling
  lightsUpdateInfo.lightsEnabled   = !m_scene.lights.empty();
  lightsUpdateInfo.geometryEnabled = m_showLightGeometry;


  lightsUpdateInfo.torchBobbingEnabled   = m_settings.torchBobbing;
  lightsUpdateInfo.torchBobbingAmplitude = m_settings.torchBobbingAmplitude;
  lightsUpdateInfo.torchBobbingSpeed     = m_settings.torchBobbingSpeed;

  m_lightsDx12.writeInstances(cmd, m_res, lightsUpdateInfo);
}


// Scattered-objects instance-writer (rocks, shrubs, props). Skipped when
// the scene has no scattered models loaded. projScaleY is forwarded so the
// shader can compute a screen-space size threshold for LoD culling.
void Renderer::writeScatteredObjectsPass(dx12::CommandList cmd, const glm::dmat4& proj)
{
  if(!m_scatteredDx12.hasModels())
    return;

  ScatteredObjectsDx12::InstanceWriteInfo scatterUpdateInfo{};
  scatterUpdateInfo.eyePosition    = g_cameraManip->getEye();
  scatterUpdateInfo.viewProjection = proj * g_cameraManip->getViewMatrix();
  scatterUpdateInfo.projScaleY     = std::abs(float(proj[1][1]));
  scatterUpdateInfo.viewportHeight = float(m_viewportHeight);
  assignAccelInstanceTargets(scatterUpdateInfo);
  scatterUpdateInfo.perInstanceIndexMetadata = m_scene.perInstanceIndexMetadataBuffer.address;
  scatterUpdateInfo.enabled                  = m_scatteredObjectsEnabled;
  scatterUpdateInfo.timeMs                   = float(m_animationClockMs);
  scatterUpdateInfo.windStrength             = m_windStrength;
  scatterUpdateInfo.windMode                 = m_windMode;
  scatterUpdateInfo.windResolution           = m_windDx12.getResolution();
  // Ground cover reads the same wake as the canopy, built once above.
  scatterUpdateInfo.playerWake                      = m_playerWakeBlock;
  scatterUpdateInfo.playerWakeGroundScale           = m_playerWake.groundCoverScale;
  scatterUpdateInfo.playerWakeGroundRadiusScale     = m_playerWake.groundCoverRadiusScale;
  scatterUpdateInfo.playerWakeMaxPatchFootprint     = m_playerWake.groundCoverMaxFootprint;
  scatterUpdateInfo.sceneBufferAddress              = m_scene.sceneBuffer.address;
  scatterUpdateInfo.bindlessTextureSlotsAddress     = m_rtBindlessTextureSlotsBuffer.address;
  scatterUpdateInfo.bindlessTextureCount            = uint32_t(m_scene.textureImageSlots.size());
  dx12::ProfilerGpuTimer::FrameSection timerSection = m_profilerGpu.cmdFrameSection(cmd, "Scattered objects");
  m_scatteredDx12.writeInstances(cmd, m_res, scatterUpdateInfo, &m_profilerGpu);
}


// Build (regular) or update (partitioned) the top-level acceleration
// structure consumed by the trace pass. The internal memory barrier ensures
// the build is visible to the subsequent ray-tracing dispatch.
void Renderer::buildAccelerationStructure(dx12::CommandList cmd)
{
  if(m_render.accel.useRegularTlas())
  {
    debugTlasInstances(cmd);
    dx12::ProfilerGpuTimer::FrameSection timerSection = m_profilerGpu.cmdFrameSection(cmd, "TLAS Build");
    m_render.accel.topLevelAS().build(cmd, m_render.accel.instanceDescriptors().gpuAddress, m_render.accel.instanceCount());
    dx12::cmdMemoryBarrier(cmd);
  }
  else
  {
    dx12::ProfilerGpuTimer::FrameSection timerSection = m_profilerGpu.cmdFrameSection(cmd, "PTLAS Update");
#if FOREST_PTLAS_UPDATE_PATH
    // Full-build scratch even with the update path compiled in: the update
    // path is unstable (device loss) on hybrid systems.
    m_render.accel.partitionedAS().cmdBuild(cmd, false);
#else
    m_render.accel.partitionedAS().cmdBuild(cmd);
#endif
    dx12::cmdMemoryBarrier(cmd);
  }
}


void Renderer::debugSkyStats()
{
  static const bool enabled = app_common::envFlagSet("DXFOREST_DEBUG_SKY");
  if(!enabled || m_pushConst.frameIndex != 6)
    return;
  dx12::Image& img = m_render.sky.image();
  if(!img)
    return;
  std::vector<uint8_t> px = m_res.readImageToHost(img);
  if(px.empty() || img.format != DXGI_FORMAT_R32G32B32A32_FLOAT)
  {
    LOGI("Sky debug: no pixels or unexpected format %d\n", int(img.format));
    return;
  }
  const float* f      = reinterpret_cast<const float*>(px.data());
  const size_t n      = size_t(img.extent.width) * img.extent.height;
  double       sum[3] = {0.0, 0.0, 0.0};
  float        mx[3]  = {0.0f, 0.0f, 0.0f};
  for(size_t i = 0; i < n; i++)
    for(int c = 0; c < 3; c++)
    {
      sum[c] += f[i * 4 + c];
      mx[c] = std::max(mx[c], f[i * 4 + c]);
    }
  LOGI("Sky env map %ux%u: mean (%g %g %g) max (%g %g %g); sun dir (%g %g %g) mult %g sat %g haze %g\n", img.extent.width,
       img.extent.height, sum[0] / double(n), sum[1] / double(n), sum[2] / double(n), mx[0], mx[1], mx[2],
       m_render.sky.params().sunDirection.x, m_render.sky.params().sunDirection.y, m_render.sky.params().sunDirection.z,
       m_render.sky.params().multiplier, m_render.sky.params().saturation, m_render.sky.params().haze);
  // CPU reference through the same header the shader uses (the shader
  // zeroes the sun disc), at the center column: phi = 0, theta from the row.
  static_assert(sizeof(nvpro_shaders::PhysicalSkyParameters) == sizeof(shaderio::SkyPhysicalParameters));
  nvpro_shaders::PhysicalSkyParameters cpuParams{};
  memcpy(&cpuParams, &m_render.sky.params(), sizeof(cpuParams));
  cpuParams.sunDiskIntensity = 0.0f;
  const uint32_t w = img.extent.width, h = img.extent.height;
  for(uint32_t y : {0u, h / 4u, h / 2u, (3u * h) / 4u, h - 1u})
  {
    const float*    p     = &f[(size_t(y) * w + w / 2u) * 4];
    const float     theta = ((float(y) + 0.5f) / float(h) - 0.5f) * glm::pi<float>();
    const glm::vec3 dir(0.0f, std::sin(theta), std::cos(theta));
    const glm::vec3 cpu = nvpro_shaders::evalPhysicalSky(cpuParams, dir);
    LOGI("  row %u: gpu (%g %g %g) cpu (%g %g %g)\n", y, p[0], p[1], p[2], cpu.x, cpu.y, cpu.z);
  }
  // Tonemapped copy for visual inspection (sky_envmap.ppm in the working directory).
  if(FILE* out = fopen("sky_envmap.ppm", "wb"))
  {
    fprintf(out,
            "P6\n"
            "%u %u\n"
            "255\n",
            w, h);
    std::vector<uint8_t> rgb(size_t(w) * h * 3);
    for(size_t i = 0; i < n; i++)
      for(int c = 0; c < 3; c++)
      {
        const float v   = std::max(0.0f, f[i * 4 + c] * 4.0f);
        const float enc = v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
        rgb[i * 3 + c]  = uint8_t(std::clamp(enc, 0.0f, 1.0f) * 255.0f + 0.5f);
      }
    fwrite(rgb.data(), 1, rgb.size(), out);
    fclose(out);
  }
}

void Renderer::debugTlasInstances(dx12::CommandList cmd)
{
  static const bool enabled = app_common::envFlagSet("DXFOREST_DEBUG_TLAS");
  if(!enabled)
    return;

  const uint32_t      frame = m_pushConst.frameIndex;
  const dx12::Buffer& src   = m_render.accel.instanceDescriptors();

  if(m_debugTlasReadback && m_debugTlasReadbackFrame != ~0u && frame > m_debugTlasReadbackFrame)
  {
    m_context->waitIdle();
    const auto*        descs = reinterpret_cast<const D3D12_RAYTRACING_INSTANCE_DESC*>(m_debugTlasReadback.mapping);
    const uint32_t     count = uint32_t(m_debugTlasReadback.bufferSize / sizeof(D3D12_RAYTRACING_INSTANCE_DESC));
    uint32_t           live = 0, maskZero = 0, badTransform = 0, printed = 0;
    float              minY = 1e30f, maxY = -1e30f, minScale = 1e30f, maxScale = 0.0f;
    double             sumY = 0.0;
    std::set<uint64_t> blasSet;
    for(uint32_t i = 0; i < count; i++)
    {
      const D3D12_RAYTRACING_INSTANCE_DESC& d = descs[i];
      if(d.AccelerationStructure == 0)
        continue;
      live++;
      if(d.InstanceMask == 0)
        maskZero++;
      blasSet.insert(d.AccelerationStructure);
      bool finite = true;
      for(int r = 0; r < 3; r++)
        for(int c = 0; c < 4; c++)
          finite = finite && std::isfinite(d.Transform[r][c]);
      if(!finite)
        badTransform++;
      else
      {
        const float scale = std::sqrt(d.Transform[0][0] * d.Transform[0][0] + d.Transform[1][0] * d.Transform[1][0]
                                      + d.Transform[2][0] * d.Transform[2][0]);
        minY              = std::min(minY, d.Transform[1][3]);
        maxY              = std::max(maxY, d.Transform[1][3]);
        sumY += d.Transform[1][3];
        minScale = std::min(minScale, scale);
        maxScale = std::max(maxScale, scale);
      }
      if(printed < 4)
      {
        printed++;
        LOGI("  tlas[%u] id=%u mask=0x%x hg=%u flags=0x%x blas=0x%llx\n    [%g %g %g %g]\n    [%g %g %g %g]\n    [%g %g %g %g]\n",
             i, d.InstanceID, d.InstanceMask, d.InstanceContributionToHitGroupIndex, d.Flags,
             static_cast<unsigned long long>(d.AccelerationStructure), d.Transform[0][0], d.Transform[0][1],
             d.Transform[0][2], d.Transform[0][3], d.Transform[1][0], d.Transform[1][1], d.Transform[1][2],
             d.Transform[1][3], d.Transform[2][0], d.Transform[2][1], d.Transform[2][2], d.Transform[2][3]);
      }
    }
    if(live != 0)
    {
      LOGI("  transforms: y in [%g, %g] (mean %g), x-axis scale in [%g, %g]; terrain maxHeight=%g size=%gx%g\n", minY, maxY,
           sumY / double(live), minScale, maxScale, m_terrain.maxHeight, float(m_terrain.size.x), float(m_terrain.size.y));
    }
    const forest_shaderio::ForestShaderOutput* rb = m_forestDx12.readback();
    LOGI("TLAS debug frame %u: %u/%u live instances, %u with mask 0, %zu distinct BLAS, %u non-finite transforms; eye=(%g %g %g)\n",
         m_debugTlasReadbackFrame, live, count, maskZero, blasSet.size(), badTransform, g_cameraManip->getEye().x,
         g_cameraManip->getEye().y, g_cameraManip->getEye().z);
    if(rb)
    {
      LOGI("  forest readback: instanceCountInPtlas=%u writeInstanceCount=%u freeItems=%d canceled=%u groupsGeom=%u groupsHeight=%u invalidLod=%u\n",
           rb->instanceCountInPtlas, rb->writeInstanceCount, rb->freeItemsCount, rb->canceledAllocations,
           rb->numGroupsActiveAsGeometry, rb->numGroupsActiveAsHeightmap, rb->invalidLodCount);
    }
    m_debugTlasReadbackFrame = ~0u;
  }

  if(frame == 5 || frame == 60 || frame == 200)
  {
    if(!m_debugTlasReadback)
    {
      if(FAILED(m_res.allocator->createBuffer(m_debugTlasReadback, src.bufferSize, D3D12_RESOURCE_FLAG_NONE,
                                              dx12::MemoryUsage::eHostReadback)))
        return;
      dx12::setDebugName(m_debugTlasReadback.buffer.Get(), "Debug TLAS readback");
    }
    dx12::cmdCopyBuffer(cmd, src, 0, m_debugTlasReadback, 0, src.bufferSize);
    dx12::cmdMemoryBarrier(cmd);
    m_debugTlasReadbackFrame = frame;
  }
}


// Run the froxel volumetrics pass only when compositing samples the volume.
// Otherwise upload just the froxel config, which the fog march/apply passes
// read while fog or the wind-speed overlay is on (pc.applyFog).
void Renderer::updateFroxelOrFogDisable(dx12::CommandList cmd)
{
  if(froxelVolumeHasExtinction())
  {
    // The first time fog is enabled, dispatchFroxelVolumetrics() lazily
    // creates the grid (one synchronous submit). After that the pass keeps
    // writing m_froxelDataImage and refreshes m_froxelDataImagePrev with a
    // small 3D image copy, so no per-frame device idle is needed.
    dx12::ProfilerGpuTimer::FrameSection timerSection = m_profilerGpu.cmdFrameSection(cmd, "Froxel Volumetrics");
    dispatchFroxelVolumetrics(cmd);
  }
  else if(m_fogEnabled || m_windSpeedOverlay)
  {
    if(!m_froxelConfigBuffer && m_viewportSize.x != 0 && m_viewportSize.y != 0)
      initFroxelVolumetrics();
    if(!m_froxelConfigBuffer)
      return;
    updateFroxelConfig();
    dx12::cmdUpdateBuffer(cmd, *m_context, m_froxelConfigBuffer, 0, sizeof(froxel_shaderio::FroxelConfig), &m_froxelConfig);
    dx12::cmdMemoryBarrier(cmd);
  }
}


// Bind the active RT state object + push the per-frame constants, then
// DispatchRays at render-resolution. Fills the entire push-data block:
// terrain mapping, accumulation flags, light + animation state, material
// map, etc.
//
// Global-root-signature pipeline:
//   - the descriptor heaps bound at the top of render() are the only
//     descriptor source; every attachment is written through its UAV slot.
//   - Push data is delivered via Resources::cmdPushData (root SRV t0).
//   - pc.rtBindings carries the shader address of m_rtBindingsBuffer; RT
//     shaders dereference it through rtb -> heap slot / buffer address.
void Renderer::traceRays(dx12::CommandList cmd)
{
  dx12::ProfilerGpuTimer::FrameSection timerSection = m_profilerGpu.cmdFrameSection(cmd, "Render");

  // The raygen stores every attachment through its UAV, and the miss shader
  // samples the baked sky env map.
  for(uint32_t attachment = 0; attachment < GBuffer::eCount; attachment++)
  {
    dx12::cmdImageBarrier(cmd, m_render.gBuffer.main.getColorImage(attachment), D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
  }
  if(m_render.sky.image())
  {
    dx12::cmdImageBarrier(cmd, m_render.sky.image(), D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
  }

  // Refresh only the per-frame field in RtBindings. Most of the struct is
  // stable across frames (heap slot indices for the G-buffer, sky env-map,
  // terrain maps, …) and is rewritten at its resource-change site; the only
  // field that can change between frames is tlasAddress (PTLAS ↔ regular TLAS
  // toggle + the opt-in PTLAS ping-pong, see m_render.accel). Using the lightweight
  // refresh here avoids the per-frame O(sceneTextureCount) bindless-slot pass.
  refreshPerFrameRtBindings();

  m_pushConst.terrainPhysicalToTexture =
      glm::vec2(float(double(1) / double(m_terrain.size.x)), float(double(1) / double(m_terrain.size.y)));
  m_pushConst.terrainHeightScale    = m_terrain.maxHeight;
  m_pushConst.terrainInstanceOffset = glm::vec2(-m_terrain.size.x * 0.5f, -m_terrain.size.y * 0.5f);
  // "Use textures" also turns off the terrain macro maps, so the ground goes to
  // flat factors like every other surface. Gating the two "has map" flags here
  // covers every shader that reads them (albedo, normals, plant-base blend, tint).
  // A map that failed to upload has no heap slot (populateRtBindings then binds
  // the heightmap in its place).
  const bool     useMaps = m_pushConst.useTextures != 0u && m_terrainInfo.useMapSpec;
  const uint32_t kNoSlot = dx12::kInvalidSlot;
  const bool hasAlbedo = useMaps && !m_terrainInfo.mapSpec.albedoMap.empty() && m_terrainDx12.getAlbedoMapSlot() != kNoSlot;
  const bool hasNormal = useMaps && !m_terrainInfo.mapSpec.normalMap.empty() && m_terrainDx12.getNormalMapSlot() != kNoSlot;
  m_pushConst.terrainHasAlbedoMap = hasAlbedo ? 1u : 0u;
  m_pushConst.terrainHasNormalMap = hasNormal ? 1u : 0u;

  m_pushConst.scene = m_scene.sceneBuffer.address;

  m_pushConst.timeMs = float(m_animationClockMs);  // precision: see PushConstant::timeMs
  {
    // Integrate the cloud advection offset from the same XZ wind direction
    // that drives the wind sim and tree sway, so the clouds visibly follow
    // the wind blowing through the forest. Integrating (rather than scaling
    // the animation clock by the wind) lets wind changes speed the clouds up or
    // slow them down without relocating them. The small vertical component
    // gives the cloud shapes a slow evolution; it scales with the wind too, so
    // at 0 m/s the clouds hold still.
    const glm::vec2 windDirRaw = m_windDx12.getWindParams().globalWindDirection;
    const float     windDirLen = glm::length(windDirRaw);
    const glm::vec2 windDirN   = (windDirLen > 0.001f) ? (windDirRaw / windDirLen) : glm::vec2(1.0f, 0.0f);
    const double    deltaSec   = animationAdvances() ? double(m_deltaTimeMs) / 1000.0 : 0.0;
    m_cloudOffset += glm::dvec3(windDirN.x, 0.1, windDirN.y) * (double(m_windStrength) * deltaSec * kCloudNoiseUnitsPerMeter);
    m_pushConst.cloudOffsetX = float(m_cloudOffset.x);
    m_pushConst.cloudOffsetY = float(m_cloudOffset.y);
    m_pushConst.cloudOffsetZ = float(m_cloudOffset.z);
  }
  m_pushConst.touchedPartitionsWritten = m_touchedPartitionsWritten.address;
  m_pushConst.touchedPartitionsUpdated = m_touchedPartitionsUpdated.address;

  // tlasAddress lives in RtBindings (refreshed by refreshPerFrameRtBindings above).
  m_pushConst.useAccumulation = (getCurrentDlssMode() == Dlss::eOffAccumulation) ? 1 : 0;

  // LIGHTING_FLAG_ENABLE_LIGHTS follows the light BUFFER, not
  // m_settings.enableLights: it means "there are lights worth sampling", and
  // the user's preference is applied by filtering generated lights OUT of the
  // buffer in updateFlashlight(). Driving the flag from the setting would give
  // lights that light fog but not surfaces, because the volumetric path never
  // reads it.
  m_pushConst.lightingFlags =
      (!m_scene.lights.empty() ? LIGHTING_FLAG_ENABLE_LIGHTS : 0u)
      | (m_settings.primaryOnlyNoShadows ? LIGHTING_FLAG_PRIMARY_ONLY_NO_SHADOWS : 0u)
      | (m_settings.decorrelateCloudShadowSamples ? LIGHTING_FLAG_DECORRELATE_CLOUD_SHADOWS : 0u)
      | (m_settings.stratifiedEnvironmentSampling ? LIGHTING_FLAG_STRATIFIED_ENVIRONMENT : 0u)
      | (m_settings.checkerboardEnvironmentSampling ? LIGHTING_FLAG_CHECKERBOARD_ENVIRONMENT : 0u)
      | (m_settings.groupEnvironmentDirections2x2 ? LIGHTING_FLAG_GROUP_ENVIRONMENT_2X2 : 0u)
      | (m_settings.useSkyAliasSampling ? LIGHTING_FLAG_SKY_ALIAS_SAMPLING : 0u)
      | (m_settings.deferRussianRouletteFirstBounce ? LIGHTING_FLAG_RR_DEFER_FIRST_BOUNCE : 0u)
      | (m_useVisibilityBasedUpdate ? LIGHTING_FLAG_PIXEL_COUNTERS : 0u)
      | (postDlssHazeExpected() ? LIGHTING_FLAG_POST_DLSS_HAZE : 0u)
      | (m_settings.dlssJitterSequence == render_shaderio::JITTER_SEQUENCE_HALTON_UNCLIPPED ? LIGHTING_FLAG_HALTON_JITTER : 0u)
      | (m_settings.dlssJitterSequence == render_shaderio::JITTER_SEQUENCE_NONE ? LIGHTING_FLAG_NO_JITTER : 0u)
      | (!m_settings.dlssUseHwDepth ? LIGHTING_FLAG_DLSS_LINEAR_DEPTH : 0u)
      | (m_settings.diffuseTexturesTimesPi ? LIGHTING_FLAG_DIFFUSE_TEXTURES_TIMES_PI : 0u)
      | render_shaderio::diffuseSrgbTransformToFlags(m_settings.diffuseTextureSrgbTransform)
      | render_shaderio::diffuseAlbedoMultiplierToFlags(m_settings.dlssDiffuseAlbedoMultiplier)
      | render_shaderio::cloudNoiseRatioToFlags(m_settings.cloudNoiseRatio);
  m_pushConst.shadowRayBudget = m_settings.shadowRayBudget;
  m_pushConst.textureSize     = m_forestDx12.m_textureBakerInfo.textureSize;
  m_pushConst.stampMap        = accumulatedStampMapBufferAddress();
  // The same slot table as rtb.bindlessTextureSlots, which keeps its last good address too.
  if(m_rtBindlessTextureSlotsBuffer.address != 0)
    m_pushConst.bindlessTextureSlots = m_rtBindlessTextureSlotsBuffer.address;
  m_pushConst.bindlessTextureCount = uint32_t(m_scene.textureImageSlots.size());

  m_pushConst.starBrightness = m_settings.starBrightness;
  m_pushConst.skyBrightness  = m_settings.skyBrightness;
  m_pushConst.heatMapScaling = m_heatMapScaling;

  m_pushConst.giDistanceCutoff      = m_settings.giDistanceCutoff;
  m_pushConst.fireflyClampLuminance = m_settings.fireflyClampLuminance;

  // Push data lands in the context's upload ring and root parameter 0 points
  // at it; the shaders read the struct with the same natural layout as C++.
  const RayTracingPipeline::Kind kind = getCurrentPipeline();
  cmd->SetPipelineState1(m_render.rtPipeline.pipeline(kind));
  m_res.cmdPushData(cmd, m_pushConst);

  const glm::uvec2& size = m_viewportSize;
  const D3D12_DISPATCH_RAYS_DESC desc = m_render.rtPipeline.dispatchDesc(kind, size.x, size.y);
  cmd->DispatchRays(&desc);
}


// Two dispatches, separated by a memory barrier:
//   1. the MARCH, at veil resolution (render resolution / veilDivisor per
//      axis), writing the medium (mean scattered radiance, mean extinction per
//      meter of fog column mass) into FogRayMarch's veil;
//   2. the APPLY, at render resolution, which upsamples that veil, evaluates it
//      at each pixel's own primary-hit distance, composites into the color
//      buffer, fogs the DLSS-RR albedo guides, and runs the firefly clamp +
//      progressive accumulation.
// With fog off (or no froxel config yet) only the apply pass runs: it still
// owes the frame the firefly filter, the accumulation blend, and the publish of
// the aerial-perspective guide (haze_guide.h).
bool Renderer::fogComputeWillRun() const
{
  const auto& fogPass = m_render.postprocess.fog;
  // Deliberately NOT gated on m_froxelConfigBuffer: that buffer is created
  // lazily by initFroxelVolumetrics(), i.e. only once fog (or the wind overlay)
  // has been enabled in the session, while the apply pass owes the frame the
  // three fog-independent things listed above. The fog composite itself is
  // gated inside the shader on pc.applyFog.
  return (fogPass.pipeline != nullptr) && (fogPass.applyPipeline != nullptr) && fogPass.veilReady();
}

void Renderer::runFogCompute(dx12::CommandList cmd)
{
  auto& fogPass = m_render.postprocess.fog;
  if(!fogComputeWillRun())
    return;

  dx12::ProfilerGpuTimer::FrameSection timerSection = m_profilerGpu.cmdFrameSection(cmd, "Fog Compute");

  const glm::uvec2& size = m_viewportSize;
  uint32_t          fogW = size.x;
  uint32_t          fogH = size.y;

  render_shaderio::FogComputePushConstant fogPC{};
  // Shader addresses of the three parameter buffers.  m_froxelConfigBuffer
  // does not exist until initFroxelVolumetrics() has run; fall back to
  // m_bFrameInfo as a non-zero, valid address.  fogPC.applyFog (below) is 0 in
  // that case, so the fog-config reads never fire.
  fogPC.frameInfoAddress    = m_bFrameInfo.address;
  fogPC.skyParamAddress     = m_render.sky.paramsBuffer().address;
  fogPC.froxelConfigAddress = m_froxelConfigBuffer ? m_froxelConfigBuffer.address : m_bFrameInfo.address;

  // Heap slots.  Owners: GBuffer (eAOImage / eOutImage and the albedo
  // guides), FogRayMarch (veil), SkyEnvMap, NoiseTexture, TerrainDx12.  The
  // three samplers are deduped through dx12::SamplerPool so two consumers
  // requesting the same D3D12_SAMPLER_DESC share a slot.
  fogPC.aoImageSlot   = m_render.gBuffer.aoImageSlot;
  fogPC.outImageSlot  = m_render.gBuffer.outImageSlot;
  fogPC.veilImageSlot = fogPass.veilHeapSlot();
  fogPC.veilDivisor   = fogPass.veilDivisor();
  // 2x2 Bayer rotation of the marched sub-pixel (see FogComputePushConstant).
  // Computed once here so the march and apply dispatches cannot diverge.
  {
    const uint32_t kBayerX[4] = {0u, 1u, 1u, 0u};
    const uint32_t kBayerY[4] = {0u, 1u, 0u, 1u};
    const uint32_t phase      = m_pushConst.frameIndex & 3u;
    const bool     subsampled = fogPC.veilDivisor > 1u;
    fogPC.veilSubOffsetX      = subsampled ? (kBayerX[phase] % fogPC.veilDivisor) : 0u;
    fogPC.veilSubOffsetY      = subsampled ? (kBayerY[phase] % fogPC.veilDivisor) : 0u;
  }
  fogPC.diffuseAlbedoSlot       = m_render.gBuffer.diffuseAlbedoSlot;
  fogPC.specularAlbedoSlot      = m_render.gBuffer.specularAlbedoSlot;
  fogPC.skyEnvMapTexSlot        = m_render.sky.getImageSlot();
  fogPC.skyEnvMapSamplerSlot    = m_render.sky.getSamplerSlot();
  fogPC.noiseTextureTexSlot     = m_noiseTexture.getImageSlot();
  fogPC.noiseTextureSamplerSlot = m_noiseTexture.getSamplerSlot();
  fogPC.heightMapTexSlot        = m_terrainDx12.getHeightMapSlot();
  fogPC.heightMapSamplerSlot    = m_terrainDx12.getHeightMapSamplerSlot();

  // Temporal veil history: only when last frame's march is in the other veil and
  // nothing converges progressively (that path averages in fog_apply instead).
  fogPC.veilHistorySlot   = fogPass.veilHistoryHeapSlot();
  fogPC.veilHistoryWeight = (fogPass.historyValid() && m_pushConst.useAccumulation == 0 && m_pushConst.frameIndex > 0)
                                ? std::clamp(m_fogVeilStability, 0.0f, 0.99f)
                                : 0.0f;
  fogPC.frameIndex             = m_pushConst.frameIndex;
  fogPC.useAccumulation        = m_pushConst.useAccumulation;
  fogPC.progressiveRenderIndex = m_pushConst.progressiveRenderIndex;
  fogPC.modeFlags              = m_finfo.modeFlags;
  // With no config buffer the address above points at m_bFrameInfo, so the fog
  // block must not run. The pass itself still dispatches -- it owes the frame
  // the firefly clamp, the accumulation blend and the haze guide.
  fogPC.applyFog         = ((m_fogEnabled || m_windSpeedOverlay) && m_froxelConfigBuffer) ? 1u : 0u;
  fogPC.forceFullQuality = dlssUpscaleActive() ? 1u : 0u;

  // The fog always composites in place (into eAOImage), so DLSS-RR denoises the
  // fogged image. Whenever RR is actually running, also fog its albedo guides by
  // the same per-pixel transmittance -- otherwise RR demodulates the view-ray
  // inscatter by the bare surface albedo and paints it back onto the geometry.
  // See FogComputePushConstant::fogAlbedoGuides for the demodulation math.
  // The progressive-accumulation path is DLSS-off and has no guides to fog.
  const bool albedoGuidesReady = m_render.gBuffer.diffuseAlbedoSlot != dx12::kInvalidSlot
                                 && m_render.gBuffer.specularAlbedoSlot != dx12::kInvalidSlot;
  fogPC.fogAlbedoGuides =
      (fogPC.forceFullQuality != 0u && albedoGuidesReady && m_render.postprocess.dlss.rayReconstruction.m_useRR) ? 1u : 0u;

  // Stage 1 — the march, one ray per veil texel. Skipped outright when there is
  // no fog to integrate: the apply pass leaves transmittance at 1 and never
  // reads the (then stale) veil.
  if(fogPC.applyFog != 0u)
  {
    const glm::uvec2 veilSize   = fogPass.veilExtent();
    glm::uvec3       veilBlocks = {dx12::getGroupCounts(veilSize.x, FOG_COMPUTE_GROUP_SIZE),
                                   dx12::getGroupCounts(veilSize.y, FOG_COMPUTE_GROUP_SIZE), 1};
    fogPass.dispatch(cmd, m_res, veilBlocks, fogPC);
    // The apply pass reads every veil texel the march just wrote, and reads
    // across workgroup boundaries (the tent kernel), so the two dispatches
    // cannot overlap.
    dx12::cmdMemoryBarrier(cmd);
  }

  // Stage 2 — composite + albedo guides, one thread per render pixel.
  glm::uvec3 fogBlocks = {dx12::getGroupCounts(fogW, FOG_COMPUTE_GROUP_SIZE),
                          dx12::getGroupCounts(fogH, FOG_COMPUTE_GROUP_SIZE), 1};
  fogPass.dispatchApply(cmd, m_res, fogBlocks, fogPC);

  // This frame's veil becomes next frame's history. A frame with no march leaves
  // nothing worth blending toward, so the next fog frame restarts its history.
  if(fogPC.applyFog != 0u)
  {
    fogPass.advanceHistory();
    // Next frame's march reads this veil and overwrites the previous one.
    dx12::cmdMemoryBarrier(cmd);
  }
  else
  {
    fogPass.invalidateHistory();
  }
}


// Copy the GPU-side TerrainShaderOutput readback buffer to the host-mapped
// readback-heap buffer. The next frame's host readers (runWindSimulation,
// ForestElement::updateCamera's probe relay, the pick and the debug panels)
// read m_readbackHost.mapping; this copy is what makes those reads see fresh
// data.
void Renderer::copyReadback(dx12::CommandList cmd)
{
  dx12::cmdCopyBuffer(cmd, m_readbackDevice, 0, m_readbackHost, 0, sizeof(render_shaderio::TerrainShaderOutput));
}


// Streamline + DLSS Ray Reconstruction: sets the SL camera constants whenever
// DLSS-RR or DLSS-G is active, then runs the guide-cleanup pass and the
// DLSS-RR denoise (skipped in OFF / OFF_ACCUMULATION modes).
void Renderer::runDlssRayReconstruction(dx12::CommandList cmd, const glm::dmat4& proj)
{
  Dlss&            dlssState = m_render.postprocess.dlss;
  const Dlss::Mode dlssMode  = getCurrentDlssMode();
  const glm::vec2  delta     = render_shaderio::sampleDelta(m_pushConst.frameIndex, m_settings.dlssJitterSequence);

  // DLSS-G needs the camera constants for every frame it presents, DLSS-RR or
  // not, so they are set before the early-outs and the reset-frame bypass below.
  if(dlssUpscaleActive() || dlssState.streamline.isFrameGenerationEnabled())
  {
    StreamlineIntegration::ConstantsInfo slConstants{};
    slConstants.view = g_cameraManip->getViewMatrix();
    slConstants.proj = glm::mat4(proj);
    slConstants.prevView = m_render.postprocess.dlss.slPrevValid ? m_render.postprocess.dlss.slPrevView : slConstants.view;
    slConstants.prevProj = m_render.postprocess.dlss.slPrevValid ? m_render.postprocess.dlss.slPrevProj : slConstants.proj;
    slConstants.jitter      = delta;
    slConstants.reset       = (m_pushConst.frameIndex == 0);
    slConstants.nearPlane   = float(g_cameraManip->getClipPlanes().x);
    slConstants.farPlane    = float(g_cameraManip->getClipPlanes().y);
    slConstants.fovYRadians = static_cast<float>(glm::radians(g_cameraManip->getFov()));
    // Render-resolution aspect, matching buildProjectionMatrix() (the window
    // aspect differs under a forced resolution).
    const nvdx12::Extent2D renderSize      = m_render.gBuffer.main.getSize();
    slConstants.aspectRatio                = float(renderSize.width) / float(std::max(renderSize.height, 1u));
    slConstants.depthInverted              = false;
    slConstants.motionVectorsIncludeCamera = true;
    slConstants.motionVectorsJittered      = false;
    // MVs are written at render resolution, in render-resolution pixels.
    slConstants.motionVectorsWidth  = renderSize.width;
    slConstants.motionVectorsHeight = renderSize.height;
    dlssState.streamline.setConstants(slConstants, m_streamlineFrameIndex);
  }

  if(!dlssUpscaleActive())
    return;

  if(!dlssState.supported || dlssState.ngxContext == nullptr)
  {
    static bool sWarnedDlssUnavailable = false;
    if(!sWarnedDlssUnavailable)
    {
      LOGW("DLSS path requested but NGX/DLSS support is unavailable; falling back to non-DLSS output.\n");
      sWarnedDlssUnavailable = true;
    }
    dlssState.beautyMode = Dlss::eOff;
    m_dlssModeDemoted    = true;
    return;
  }

  if(!m_render.gBuffer.hasDlssOut())
  {
    static bool sWarnedDlssOutMissing = false;
    if(!sWarnedDlssOutMissing)
    {
      LOGW("DLSS path requested but DLSS output buffer is missing; falling back to non-DLSS output.\n");
      sWarnedDlssOutMissing = true;
    }
    dlssState.beautyMode = Dlss::eOff;
    m_dlssModeDemoted    = true;
    return;
  }

  static bool sLoggedDlssRuntimeState = false;
  if(!sLoggedDlssRuntimeState)
  {
    const nvdx12::Extent2D inputSize  = m_render.gBuffer.main.getSize();
    const nvdx12::Extent2D outputSize = m_render.gBuffer.dlssOut.getSize();
    LOGD("DLSS runtime: mode=%d useRR=%d rrPreset=%d input=%ux%u output=%ux%u\n", int32_t(dlssMode),
         dlssState.rayReconstruction.m_useRR ? 1 : 0, int32_t(dlssState.rayReconstruction.m_preset), inputSize.width,
         inputSize.height, outputSize.width, outputSize.height);
    sLoggedDlssRuntimeState = true;
  }

  if(m_pushConst.frameIndex == 0 && dlssState.rayReconstruction.m_useRR)
  {
    // Keep presentation and capture on the output-sized image while RR history resets.
    static bool sLoggedDlssWarmupBypass = false;
    if(!sLoggedDlssWarmupBypass)
    {
      LOGI("Skipping DLSS-RR on reset frame; scaling the native render into the output image.\n");
      sLoggedDlssWarmupBypass = true;
    }
    m_render.postprocess.guide.dlssResetRequested = true;
    GBuffer& gb                                   = m_render.gBuffer;
    // The built-in blit binds the same heaps and global root signature.
    dx12::cmdBlitImage(cmd, *m_context, gb.main.getColorImage(GBuffer::eAOImage), gb.dlssOut.getColorImage(), dx12::Filter::eLinear);
    return;
  }

  DlssRayReconstruction::DenoiseInfo denoiseInfo{};
  denoiseInfo.jitter     = delta;
  denoiseInfo.modelView  = g_cameraManip->getViewMatrix();
  denoiseInfo.projection = proj;
  denoiseInfo.reset      = (m_pushConst.frameIndex == 0) || m_render.postprocess.guide.dlssResetRequested;
  m_render.postprocess.guide.dlssResetRequested = false;

  // Thin geometry (pine needles, grass blades) sub-pixel jitters the
  // depth/normal/MV buffers and confuses DLSS's temporal accumulator.
  // The guide-cleanup compute pass quantizes depth, runs a 3x3 normal
  // median, dilates motion vectors and clamps roughness/specular before
  // DLSS sees them. Skipped in OFF / OFF_ACCUMULATION modes.
  if(m_render.postprocess.guide.isActive())
  {
    dx12::ProfilerGpuTimer::FrameSection cleanupTimerSection = m_profilerGpu.cmdFrameSection(cmd, "DLSS Guide Cleanup");

    const glm::uvec2& size = m_viewportSize;
    uint32_t          w    = size.x;
    uint32_t          h    = size.y;

    // The guide attachments are still in the UNORDERED_ACCESS layout the
    // trace pass left them in, which GuideCleanup keeps.
    m_render.postprocess.guide.dispatch(cmd, m_res, m_render.gBuffer, w, h, m_settings.dlssUseHwDepth);

    dx12::cmdMemoryBarrier(cmd);
  }

  dx12::ProfilerGpuTimer::FrameSection timerSection = m_profilerGpu.cmdFrameSection(cmd, "DLSS");

  // NGX reads its inputs through shader-resource views and writes the output
  // through an unordered-access view.
  {
    GBuffer& gb = m_render.gBuffer;
    for(GBuffer::Semantic input : {GBuffer::eAOImage, GBuffer::eDiffuseAlbedo, GBuffer::eSpecularAlbedo, GBuffer::eSpecularMotionVector,
                                   GBuffer::eNormalRoughness, GBuffer::eMotionVector, GBuffer::eDepth})
    {
      dx12::cmdImageBarrier(cmd, gb.main.getColorImage(input), D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
    }
    dx12::cmdImageBarrier(cmd, gb.dlssOut.getColorImage(), D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
  }

  NVSDK_NGX_Result r = dlssState.rayReconstruction.cmdDenoise(cmd, *dlssState.ngxContext, denoiseInfo);
  if(r != NVSDK_NGX_Result_Success)
  {
    LOGE("DLSS failed: %d\n", r);
    dlssState.beautyMode                          = Dlss::eOff;
    m_dlssModeDemoted                             = true;
    m_render.postprocess.guide.dlssResetRequested = true;
    m_pushConst.frameIndex                        = 0;
    m_frameIndexResetPending                      = true;
  }

  // NGX binds its own descriptor heaps and root signature while it evaluates.
  m_heap->cmdBind(cmd);
}


// Compositing pass: optional fog blur copy, local-adaptation
// luminance mip chain, bloom (Kawase blur), tone-map / color-grade, and
// the one-group eye-adaptation step. All of these run on the same
// pipeline (m_render.postprocess.comp) -- the kernel demuxes via passId.
void Renderer::runCompositing(dx12::CommandList cmd)
{
  // -------- Step 1: profiler timer + populate CompositingShaderData --------
  dx12::ProfilerGpuTimer::FrameSection   timerSection = m_profilerGpu.cmdFrameSection(cmd, "Compositing");
  render_shaderio::CompositingShaderData compositingShaderData;
  uint32_t                               fullResWidth        = 0;
  uint32_t                               fullResHeight       = 0;
  uint32_t                               bloomWidth          = 0;
  uint32_t                               bloomHeight         = 0;
  bool                                   needsVisibilityBlur = false;
  fillCompositingShaderData(compositingShaderData, fullResWidth, fullResHeight, bloomWidth, bloomHeight, needsVisibilityBlur);

  glm::uvec3 bloomBlocks   = {(bloomWidth + COMPOSITING_BLOCK_SIZE_X - 1) / COMPOSITING_BLOCK_SIZE_X,
                              (bloomHeight + COMPOSITING_BLOCK_SIZE_Y - 1) / COMPOSITING_BLOCK_SIZE_Y, 1};
  glm::uvec3 fullResBlocks = {(fullResWidth + COMPOSITING_BLOCK_SIZE_X - 1) / COMPOSITING_BLOCK_SIZE_X,
                              (fullResHeight + COMPOSITING_BLOCK_SIZE_Y - 1) / COMPOSITING_BLOCK_SIZE_Y, 1};

  Compositing& comp = m_render.postprocess.comp;
  if(comp.pipeline == nullptr)
  {
    if(!m_render.rtPipeline.invalidShaderNotified)
    {
      LOGE("Compositing pipeline is not available (shader compilation failed; see the errors above).\n");
      m_render.rtPipeline.invalidShaderNotified = true;
    }
    return;
  }

  // -------- Step 2: resolve heap slots for active GBuffer + scratch --------
  bool useDlssOut = dlssUpscaleActive();
  if(useDlssOut && !m_render.gBuffer.hasDlssOut())
  {
    static bool sWarnedCompositingDlssOutMissing = false;
    if(!sWarnedCompositingDlssOutMissing)
    {
      LOGW("Compositing fallback: DLSS output image is unavailable; using main GBuffer output.\n");
      sWarnedCompositingDlssOutMissing = true;
    }
    useDlssOut = false;
  }

  // A DLSS failure earlier in this frame switched to the non-DLSS output while
  // the render targets keep their DLSS sizes; the resize it requested restores
  // matching sizes before the next frame, so this frame is not composited.
  if(!useDlssOut && (m_viewportSize.x != fullResWidth || m_viewportSize.y != fullResHeight))
    return;

  const render_shaderio::CompositingShaderIO slots = resolveCompositingSlots(useDlssOut);

  // No fog composite here: the fog apply pass (fog_apply.comp.hlsl) composites
  // in place before DLSS-RR (and fogs RR's albedo guides by the same
  // transmittance), so everything below already sees a fogged image.

  // Layouts of the G-buffer attachments the compositing passes receive in
  // CompositingShaderIO (Compositing::dispatch handles its own images). The
  // color targets and the albedo alpha reads are UAV loads; only the guide
  // visualization (the only reader of the depth guide here) samples one
  // attachment through its SRV, so that attachment alone moves to the
  // shader-resource layout.
  {
    GBuffer& gb = m_render.gBuffer;
    dx12::cmdImageBarrier(cmd, gb.main.getColorImage(GBuffer::eAOImage), D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    dx12::cmdImageBarrier(cmd, gb.main.getColorImage(GBuffer::eOutImage), D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    if(gb.hasDlssOut())
    {
      dx12::cmdImageBarrier(cmd, gb.dlssOut.getColorImage(), D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    }
    const auto guideLayout = [&](std::initializer_list<int32_t> sampledByModes) {
      for(int32_t mode : sampledByModes)
      {
        if(comp.guideVizMode == mode)
          return D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
      }
      return D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    };
    dx12::cmdImageBarrier(cmd, gb.main.getColorImage(GBuffer::eDepth), guideLayout({GUIDE_VIZ_DEPTH}));
    dx12::cmdImageBarrier(cmd, gb.main.getColorImage(GBuffer::eNormalRoughness),
                          guideLayout({GUIDE_VIZ_NORMALS, GUIDE_VIZ_ROUGHNESS}));
    dx12::cmdImageBarrier(cmd, gb.main.getColorImage(GBuffer::eMotionVector), guideLayout({GUIDE_VIZ_MOTION_VECTORS}));
    dx12::cmdImageBarrier(cmd, gb.main.getColorImage(GBuffer::eDiffuseAlbedo), guideLayout({GUIDE_VIZ_DIFFUSE_ALBEDO}));
    dx12::cmdImageBarrier(cmd, gb.main.getColorImage(GBuffer::eSpecularAlbedo), guideLayout({GUIDE_VIZ_SPECULAR_ALBEDO}));
    if(m_froxelDataImage)
    {
      dx12::cmdImageBarrier(cmd, m_froxelDataImage, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
    }
  }

  // -------- Step 3: visibility-blur copy + local-adaptation luma mip chain --------
  if(needsVisibilityBlur && comp.fogBlurBuffer)
  {
    runCompositingVisibilityBlurCopy(cmd, fullResWidth, fullResHeight, useDlssOut);
  }
  runCompositingLocalAdaptation(cmd, slots, compositingShaderData, fullResBlocks, fullResWidth, fullResHeight);

  // -------- Step 4: bloom (Kawase blur, ping-pong at half-res) --------
  runCompositingBloom(cmd, slots, compositingShaderData, bloomBlocks);

  // -------- Step 5: tonemap + bloom upsample + eye adaptation --------
  runCompositingTonemapAndAdaptation(cmd, slots, compositingShaderData, fullResBlocks);
}

// Populate the per-frame shader parameters and derived dispatch dimensions.
void Renderer::fillCompositingShaderData(render_shaderio::CompositingShaderData& data,
                                         uint32_t&                               fullResWidth,
                                         uint32_t&                               fullResHeight,
                                         uint32_t&                               bloomWidth,
                                         uint32_t&                               bloomHeight,
                                         bool&                                   needsVisibilityBlur) const
{
  const glm::uvec2&  size    = m_actualViewportSize;
  const Compositing& comp    = m_render.postprocess.comp;
  data.localAdaptFrameIndex  = comp.localAdaptFrameIndex();
  data.frameIndex            = m_pushConst.frameIndex;
  data.modeFlags             = m_renderMode;
  data.exposure              = m_exposure;
  data.bloomIntensity        = m_bloomIntensity;
  data.bloomThreshold        = m_bloomThreshold;
  data.bloomMaxLuminance     = m_bloomMaxLuminance;
  data.readback              = m_readbackDevice.address;
  data.visualAdaptationSpeed = m_visualAdaptationSpeed;
  // Pass i taps int((i + 1) * bloomRadius) half-resolution pixels away. A step
  // above 4/3 leaves gaps that turn a single bright pixel into a grid of dots,
  // so radii above the default 32 px keep that step and add passes instead.
  data.bloomRadius          = glm::clamp(m_bloomRadius / 24.0f, 0.8f, 4.0f / 3.0f);
  data.kawaseIterationCount = 5u;
  if(m_bloomRadius > 32.0f)
    data.kawaseIterationCount =
        std::min(5u + uint32_t(std::lround((m_bloomRadius - 32.0f) / 10.0f)), uint32_t(KAWASE_BLUR_MAX_ITERATIONS));

  fullResWidth  = size.x;
  fullResHeight = size.y;
  bloomWidth    = (fullResWidth + BLOOM_DOWNSCALE - 1) / BLOOM_DOWNSCALE;
  bloomHeight   = (fullResHeight + BLOOM_DOWNSCALE - 1) / BLOOM_DOWNSCALE;

  data.fullResWidth  = fullResWidth;
  data.fullResHeight = fullResHeight;
  data.bloomWidth    = bloomWidth;
  data.bloomHeight   = bloomHeight;

  // Drive one visibility blur from froxel and cloud transmittance.
  const bool hasFroxelExtinction = froxelVolumeHasExtinction();
  const bool hasCloudExtinction = m_pushConst.cloudCoverDensity > 0.0f;
  const bool froxelReady         = hasFroxelExtinction && bool(m_froxelDataImage) && m_froxelPipeline != nullptr;

  data.fogBlur          = (hasFroxelExtinction || hasCloudExtinction) ? m_fogBlur : 0.0f;
  data.fogBlurHasFroxel = froxelReady ? 1u : 0u;
  data.fogNearPlane     = kFogNearPlane;
  data.fogFarPlane      = m_fogMaxDistance;

  // Render resolution for depth buffer scaling (depth is at pre-DLSS resolution).
  // m_viewportSize is the render resolution, m_actualViewportSize is output resolution.
  data.renderWidth  = m_viewportSize.x;
  data.renderHeight = m_viewportSize.y;

  const bool supportsVisibilityBlur = isBeautyMode();
  // fogComputeWillRun() for the same reason the post-DLSS haze needs it: the
  // blur's distance comes out of the aerial-perspective guide, and that guide
  // only exists once the fog apply pass has published it.
  needsVisibilityBlur = supportsVisibilityBlur && m_fogBlur > 0.0f && (froxelReady || hasCloudExtinction) && fogComputeWillRun();
  data.fogBlurEnabled = (needsVisibilityBlur && comp.fogBlurBuffer) ? 1u : 0u;

  // Froxel grid parameters for sampling optical depth from froxel data
  data.froxelTileSize = m_froxelConfig.froxelTileSize;
  data.froxelGridX    = m_froxelConfig.gridResolution.x;
  data.froxelGridY    = m_froxelConfig.gridResolution.y;
  data.froxelGridZ    = m_froxelConfig.gridResolution.z;

  // 0 = SDR, 1 = HDR linear (no OETF), 2 = HDR nonlinear (sRGB OETF)
  data.hdrOutput     = m_hdrCompositing ? (m_hdrLinearOutput ? 1u : 2u) : 0u;
  data.hdrPaperWhite = m_hdrPaperWhite;
  data.hdrPeakNits   = m_hdrPeakNits;

  // Tone mapping / color grading
  data.tmExposure    = m_tmExposure;
  data.tmTemperature = m_tmTemperature;
  data.tmTint        = m_tmTint;
  data.tmSaturation  = m_tmSaturation;
  data.tmVibrance    = m_tmVibrance;
  data.tmShadows     = m_tmShadows;
  data.tmMidtones    = m_tmMidtones;
  data.tmHighlights  = m_tmHighlights;
  data.tmCoolR       = m_tmCoolR;
  data.tmCoolG       = m_tmCoolG;
  data.tmCoolB       = m_tmCoolB;
  data.tmWarmR       = m_tmWarmR;
  data.tmWarmG       = m_tmWarmG;
  data.tmWarmB       = m_tmWarmB;
  data.tmBalance     = m_tmBalance;
  data.tmWhitePoint  = m_tmWhitePoint;
  data.tmCurve       = m_tmCurve;
  // The curve divides by a, m, P and P - S1 = (P - m)(1 - l), and raises 0 to
  // the power c: keep them away from zero so no UI or config value renders NaN
  // (a black frame).
  const float uchiP  = std::max(m_tmUchiP, 0.01f);
  data.tmUchiA       = std::max(m_tmUchiA, 0.01f);
  data.tmUchiM       = std::max(m_tmUchiM, 0.001f);
  data.tmUchiL       = std::min(m_tmUchiL, 0.99f);
  data.tmUchiP       = std::abs(uchiP - data.tmUchiM) < 1e-3f ? data.tmUchiM + 1e-3f : uchiP;
  data.tmUchiC       = std::max(m_tmUchiC, 0.01f);
  data.tmUchiB       = m_tmUchiB;

  // Capped at 25x the width so the band-contrast curve stays monotone (see
  // applyBandContrast in compositing.comp.hlsl).
  data.tmBandContrast = std::min(m_tmBandContrast, 25.0f * m_tmBandWidth);
  data.tmBandPivot    = m_tmBandPivot;
  data.tmBandWidth    = m_tmBandWidth;

  const bool localAdaptResourcesReady = comp.localLuma && comp.localBaseScratch[0] && comp.localBaseScratch[1]
                                        && comp.localBaseHistory[0] && comp.localBaseHistory[1];
  data.localAdaptStrength   = (m_localTonemappingEnabled && localAdaptResourcesReady) ? m_localAdaptStrength : 0.0f;
  data.localAdaptRadiusLog2 = m_localAdaptRadiusLog2;
  data.useAccumulation      = m_pushConst.useAccumulation;
  data.guideVizMode = static_cast<uint32_t>(comp.guideVizMode) | (!m_settings.dlssUseHwDepth ? GUIDE_VIZ_DEPTH_IS_LINEAR : 0u);
  // fogComputeWillRun(): the guide the haze reads is published by the fog apply
  // pass. Without it the color alpha still holds the rgen's raw distance
  // encoding, which this would misread as a transmittance.
  const bool postDlssHaze      = postDlssHazeExpected();
  data.atmosphericHaze         = postDlssHaze ? m_pushConst.rayleighScatteringStrength : 0.0f;
  data.cloudCoverDensity       = m_pushConst.cloudCoverDensity;
  const glm::vec3 sunDirection = glm::normalize(m_render.sky.params().sunDirection);
  data.sunDirectionX           = sunDirection.x;
  data.sunDirectionY           = sunDirection.y;
  data.sunDirectionZ           = sunDirection.z;
}

// Pack the active heap slots into a CompositingShaderIO.  DLSS-on
// routes outImage/aoImage at gBuffer.dlssOut (single slot covering
// both color and AO), DLSS-off splits across the main g-buffer's outImage
// and aoImage slots.  Every other slot is a static reference
// to a resource the renderer or Compositing already owns — passId,
// kawaseIteration etc. change between dispatches and live in the
// CompositingShaderData parameter buffer refreshed inside Compositing::dispatch.
//
// `paramsAddress` is left at 0 here; Compositing::dispatch overwrites
// it with the buffer's shader address before issuing the push.
render_shaderio::CompositingShaderIO Renderer::resolveCompositingSlots(bool useDlssOut) const
{
  const Compositing& comp = m_render.postprocess.comp;

  render_shaderio::CompositingShaderIO io{};
  io.paramsAddress    = 0;  // filled inside Compositing::dispatch
  io.frameInfoAddress = m_bFrameInfo.address;

  // Active output GBuffer.  Heap slot pairs live on the `GBuffer` class next
  // to the images they describe.
  // DLSS-on routes both color and AO at gBuffer.dlssOutImageSlot
  // (single rgba16f attachment); DLSS-off splits across the main outImage
  // and aoImage (matching OUTPUT_IMAGE_TYPE).
  if(useDlssOut)
  {
    io.outImageSlot = m_render.gBuffer.dlssOutImageSlot;
    io.aoImageSlot  = m_render.gBuffer.dlssOutImageSlot;
  }
  else
  {
    io.outImageSlot = m_render.gBuffer.outImageSlot;
    io.aoImageSlot  = m_render.gBuffer.aoImageSlot;
  }

  // Input GBuffer (render-resolution storage / sampled reads): the slot of
  // each attachment's ImageSlot serves both access modes.
  io.inDepthSlot              = m_render.gBuffer.depthImageSlot;
  io.inDiffuseAlbedoSlot      = m_render.gBuffer.diffuseAlbedoSlot;
  io.inSpecularAlbedoSlot     = m_render.gBuffer.specularAlbedoSlot;
  io.inNormalRoughnessSlot    = m_render.gBuffer.normalRoughnessSlot;
  io.inMotionVectorSlot       = m_render.gBuffer.motionVectorSlot;
  io.inAtmosphereDistanceSlot = m_render.gBuffer.aoImageSlot;

  // Scratch slots owned by Compositing.  When resizeOutput hasn't run
  // yet the slots stay at the sentinel; the shader still indexes them,
  // but the bloom passes are gated by bloomIntensity and won't fire,
  // and fogBlurEnabled gates the fog-blur read.
  io.bloomASlot            = comp.bloomASlot();
  io.bloomBSlot            = comp.bloomBSlot();
  io.fogBlurSlot           = comp.fogBlurSlot();
  io.localLumaWriteSlot    = comp.localLumaWriteSlot();
  io.localLumaSampledSlot  = comp.localLumaSampledSlot();
  io.localLumaSamplerSlot  = comp.localLumaSamplerSlot();
  io.localBaseScratchASlot = comp.localBaseScratchSlot(0);
  io.localBaseScratchBSlot = comp.localBaseScratchSlot(1);
  io.localBaseHistoryASlot = comp.localBaseHistorySlot(0);
  io.localBaseHistoryBSlot = comp.localBaseHistorySlot(1);

  // Froxel volumetrics.  Falls back to the noise texture when the
  // froxel image isn't ready yet; both paths share the same sampler pool /
  // heap slot pair.
  if(m_froxelDataImage && m_froxelPipeline != nullptr && m_froxelDataCurrentTexSlot != dx12::kInvalidSlot)
  {
    io.froxelDataTexSlot     = m_froxelDataCurrentTexSlot;
    io.froxelDataSamplerSlot = m_froxelDataSamplerSlot;
  }
  else
  {
    io.froxelDataTexSlot     = m_noiseTexture.getImageSlot();
    io.froxelDataSamplerSlot = m_noiseTexture.getSamplerSlot();
  }

  // Shared linear sampler for every guide visualization read.
  io.guideSamplerSlot     = comp.guideSamplerSlot();
  io.skyEnvMapTexSlot     = m_render.sky.getImageSlot();
  io.skyEnvMapSamplerSlot = m_render.sky.getSamplerSlot();

  return io;
}

// Copy the post-DLSS color image into a staging image (`comp.fogBlurBuffer`)
// so the same image isn't read & written by the next compute pass. Caller
// has already verified the buffer exists.
void Renderer::runCompositingVisibilityBlurCopy(dx12::CommandList cmd, uint32_t fullResWidth, uint32_t fullResHeight, bool useDlssOut)
{
  Compositing& comp = m_render.postprocess.comp;
  dx12::Image& srcImage =
      useDlssOut ? m_render.gBuffer.dlssOut.getColorImage() : m_render.gBuffer.main.getColorImage(GBuffer::eAOImage);

  // Both images are at fullResWidth x fullResHeight (checked by the caller),
  // so the whole-resource copy covers the region. The copy leaves both ends
  // in the copy layouts; Compositing::dispatch returns its staging image to
  // UAV access, the color source is ours.
  dx12::cmdCopyImage(cmd, srcImage, comp.fogBlurBuffer);
  dx12::cmdImageBarrier(cmd, srcImage, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
}


// Stable per-pass names for the compositing GPU timer sections; the profiler
// keys its rows by name, so every Kawase iteration gets its own.
static const char* compositingPassName(uint32_t passId)
{
  static const char* const kKawaseNames[] = {"Comp kawase 0", "Comp kawase 1", "Comp kawase 2",
                                             "Comp kawase 3", "Comp kawase 4", "Comp kawase 5",
                                             "Comp kawase 6", "Comp kawase 7", "Comp kawase 8"};
  static_assert(std::size(kKawaseNames) == KAWASE_BLUR_MAX_ITERATIONS);
  if(passId >= PASS_KAWASE_BLUR_FIRST && passId <= PASS_KAWASE_BLUR_LAST)
    return kKawaseNames[passId - PASS_KAWASE_BLUR_FIRST];
  switch(passId)
  {
    case PASS_BLOOM_EXTRACT:
      return "Comp bloom extract";
    case PASS_TONEMAPPING:
      return "Comp tonemap";
    case PASS_ADAPTATION:
      return "Comp adaptation";
    case PASS_LUMA_WRITE:
      return "Comp luma write";
    case PASS_LOCAL_BASE_DOWNSAMPLE:
      return "Comp base downsample";
    case PASS_LOCAL_BASE_BLUR_H:
      return "Comp base blur h";
    case PASS_LOCAL_BASE_BLUR_V:
      return "Comp base blur v";
    case PASS_LOCAL_BASE_TEMPORAL:
      return "Comp base temporal";
    default:
      return "Comp other";
  }
}

// Build and stabilize the low-frequency luminance base used by local exposure.
void Renderer::runCompositingLocalAdaptation(dx12::CommandList                           cmd,
                                             const render_shaderio::CompositingShaderIO& slots,
                                             render_shaderio::CompositingShaderData&     data,
                                             const glm::uvec3&                           fullResBlocks,
                                             uint32_t                                    fullResWidth,
                                             uint32_t                                    fullResHeight)
{
  Compositing& comp = m_render.postprocess.comp;
  if(!(data.localAdaptStrength > 0.0f && isBeautyMode()))
  {
    comp.invalidateLocalBaseHistory();
    return;
  }

  data.passId = PASS_LUMA_WRITE;
  // localLumaWriteSlot is owned by Compositing and exposes mip 0 as R16F.
  {
    dx12::ProfilerGpuTimer::FrameSection passSection = m_profilerGpu.cmdFrameSection(cmd, compositingPassName(data.passId));
    comp.dispatch(cmd, m_res, fullResBlocks, data, slots);
  }
  dx12::cmdMemoryBarrier(cmd);

  // Mips 1..N-1 of the luminance image through the built-in downsample
  // kernel (the image ends in the shader-resource layout the sampled reads
  // of the next pass need).
  if(comp.localLumaMipLevels > 1)
  {
    dx12::ProfilerGpuTimer::FrameSection mipSection = m_profilerGpu.cmdFrameSection(cmd, "Comp luma mips");
    dx12::cmdGenerateMipmaps(cmd, *m_context, comp.localLuma);
    dx12::cmdMemoryBarrier(cmd);
  }

  const uint32_t   baseWidth  = (fullResWidth + LOCAL_EXPOSURE_DOWNSCALE - 1) / LOCAL_EXPOSURE_DOWNSCALE;
  const uint32_t   baseHeight = (fullResHeight + LOCAL_EXPOSURE_DOWNSCALE - 1) / LOCAL_EXPOSURE_DOWNSCALE;
  const glm::uvec3 baseBlocks = {(baseWidth + COMPOSITING_BLOCK_SIZE_X - 1) / COMPOSITING_BLOCK_SIZE_X,
                                 (baseHeight + COMPOSITING_BLOCK_SIZE_Y - 1) / COMPOSITING_BLOCK_SIZE_Y, 1};

  // Downsample, apply a separable Gaussian, then stabilize the low-frequency
  // base in screen space. All filtering after mip generation runs at 1/8
  // resolution. Compositing::dispatch moves its scratch / history pair
  // between UAV and SRV access per pass.
  for(uint32_t passId = PASS_LOCAL_BASE_DOWNSAMPLE; passId <= PASS_LOCAL_BASE_TEMPORAL; passId++)
  {
    data.passId = passId;
    {
      dx12::ProfilerGpuTimer::FrameSection passSection = m_profilerGpu.cmdFrameSection(cmd, compositingPassName(data.passId));
      comp.dispatch(cmd, m_res, baseBlocks, data, slots);
    }
    dx12::cmdMemoryBarrier(cmd);
  }
  comp.advanceLocalAdaptFrame();
}

// Bloom: extract bright pixels at half-res, then a Kawase blur ping-pong
// between bloomA and bloomB. Skipped when bloom intensity is zero or the
// render mode bypasses post-process (aux/minimal).
void Renderer::runCompositingBloom(dx12::CommandList                           cmd,
                                   const render_shaderio::CompositingShaderIO& slots,
                                   render_shaderio::CompositingShaderData&     data,
                                   const glm::uvec3&                           bloomBlocks)
{
  if(!(m_bloomIntensity > 0.0f && isBeautyMode()))
  {
    return;
  }

  Compositing& comp = m_render.postprocess.comp;

  // Extract bloom and downsample
  data.passId          = PASS_BLOOM_EXTRACT;
  data.kawaseIteration = 0;
  {
    dx12::ProfilerGpuTimer::FrameSection passSection = m_profilerGpu.cmdFrameSection(cmd, compositingPassName(data.passId));
    comp.dispatch(cmd, m_res, bloomBlocks, data, slots);
  }
  dx12::cmdMemoryBarrier(cmd);

  // Kawase blur iterations (ping-pong between bloomA / bloomB)
  for(uint32_t i = 0; i < data.kawaseIterationCount; i++)
  {
    data.passId          = PASS_KAWASE_BLUR_FIRST + i;
    data.kawaseIteration = i;
    {
      dx12::ProfilerGpuTimer::FrameSection passSection = m_profilerGpu.cmdFrameSection(cmd, compositingPassName(data.passId));
      comp.dispatch(cmd, m_res, bloomBlocks, data, slots);
    }
    dx12::cmdMemoryBarrier(cmd);
  }
}

// Final tonemap + bloom upsample, plus the single-workgroup eye-adaptation
// pass that reduces the per-wave luminance partials the tonemap wrote. The
// barrier between them publishes those partials to the reduction.
void Renderer::runCompositingTonemapAndAdaptation(dx12::CommandList                           cmd,
                                                  const render_shaderio::CompositingShaderIO& slots,
                                                  render_shaderio::CompositingShaderData&     data,
                                                  const glm::uvec3&                           fullResBlocks)
{
  Compositing& comp = m_render.postprocess.comp;

  // Tone mapping pass: bloom upsample & composite
  data.passId = PASS_TONEMAPPING;
  {
    dx12::ProfilerGpuTimer::FrameSection passSection = m_profilerGpu.cmdFrameSection(cmd, compositingPassName(data.passId));
    comp.dispatch(cmd, m_res, fullResBlocks, data, slots);
  }

  // The tonemap pass stores one (sum, max) luminance partial per wave; the
  // adaptation pass reads all of them.
  dx12::cmdMemoryBarrier(cmd);

  // Single-workgroup eye-adaptation pass: reduces the partials, smooths the
  // result against previousAverageRadiance and the highlight statistic. Only
  // the beauty modes without a guide view meter: on any other frame the
  // partials are zero and would pull the exposure toward log(1).
  if(isBeautyMode() && comp.guideVizMode == GUIDE_VIZ_OFF)
  {
    data.passId = PASS_ADAPTATION;
    dx12::ProfilerGpuTimer::FrameSection passSection = m_profilerGpu.cmdFrameSection(cmd, compositingPassName(data.passId));
    comp.dispatch(cmd, m_res, {1, 1, 1}, data, slots);
  }
}


// End-of-frame book-keeping: stash this frame's view/proj as the previous
// for next frame's Streamline constants, advance frame counters, and persist
// stats / camera trace if requested.
void Renderer::finalizeFrame(const glm::dmat4& proj)
{
  m_render.postprocess.dlss.slPrevView  = g_cameraManip->getViewMatrix();
  m_render.postprocess.dlss.slPrevProj  = glm::mat4(proj);
  m_render.postprocess.dlss.slPrevValid = true;

  m_pushConst.frameIndex   = m_frameIndexResetPending ? 0u : m_pushConst.frameIndex + 1u;
  m_frameIndexResetPending = false;
  m_streamlineFrameIndex++;
  m_frameRendered = true;

  if(!m_playbackMode)
    m_frameNbr++;

  if(m_recordStats)
    m_recording.recordStats();

  if(m_recordCamera)
    m_recording.recordFrame(m_animationClockMs);
}


// dlss.deinit() releases NGX before slShutdown; see dlss.cpp.
void Renderer::destroyResources()
{
  m_alloc.destroyBuffer(m_bFrameInfo);
  m_alloc.destroyBuffer(m_debugTlasReadback);

  // RT binding buffers.  The bindless slot buffer only exists once
  // createScene() has run, hence the guards around the tracker bookkeeping.
  if(m_rtBindlessTextureSlotsBuffer)
  {
    m_res.memoryTracker.removeResource("RT bindless slots", m_rtBindlessTextureSlotsBuffer.bufferSize);
    m_alloc.destroyBuffer(m_rtBindlessTextureSlotsBuffer);
  }
  if(m_rtBindingsBuffer)
  {
    m_res.memoryTracker.removeResource("RT bindings", m_rtBindingsBuffer.bufferSize);
    m_alloc.destroyBuffer(m_rtBindingsBuffer);
  }

  m_render.sky.deinitPipeline(m_res);
  m_render.sky.deinit(m_res);

  m_render.postprocess.dlss.deinit(m_alloc);
  m_render.gBuffer.deinit(m_res);

  m_render.postprocess.fog.deinit(m_res);
  m_render.postprocess.comp.deinit(m_res);
  m_render.postprocess.guide.deinit(m_res);
  m_render.playerProbe.deinit(m_res);
  m_render.aircraftProbe.deinit(m_res);
  m_render.postprocess.p010.deinit(m_res);

  // Frees the PTLAS / regular-TLAS buffer sets and the PTLAS wrapper.
  m_render.accel.deinit(m_res);

  m_alloc.destroyBuffer(m_readbackHost);
  m_alloc.destroyBuffer(m_readbackDevice);
  m_alloc.destroyBuffer(m_touchedPartitionsWritten);
  m_alloc.destroyBuffer(m_touchedPartitionsUpdated);

  terraingen::destroyTerrain(m_terrain);
  destroyForest(&m_forest);

  m_forestDx12.deinit(m_res, m_scene);
  m_terrainDx12.deinit(m_res);
  m_lightsDx12.deinit(m_res);
  m_aircraftDx12.deinit(m_res);
  m_scatteredDx12.deinit(m_res);
  m_windDx12.deinit(m_res);
  // The wake emitter id indexes the wind grid that was just destroyed; the
  // previous-view matrix goes with it, so a later init starts without history.
  m_playerWakeEmitterId = -1;
  m_playerWakeLastEye   = glm::dvec3(0.0, 0.0, 0.0);
  m_prevViewMatrix      = glm::identity<glm::dmat4>();
  m_noiseTexture.deinit(m_res);
  deinitFroxelVolumetrics();

  m_scene.deinit(m_res);

  m_render.rtPipeline.deinit(m_res);

  m_res.deinitShaderCache();
  m_shaderCompiler.deinit();
  m_profilerGpu.deinit();
  // The uploader's staging blocks are m_alloc buffers (copy sources without
  // descriptor slots): release them while the allocator is still alive.
  // m_alloc frees its slots in the process-wide heap, which main() owns and
  // outlives us.
  m_uploader.deinit();
  m_alloc.deinit();
  if(m_defaultSamplerSlot != dx12::kInvalidSlot)
  {
    m_samplerPool.releaseSampler(m_defaultSamplerSlot);
    m_defaultSamplerSlot = dx12::kInvalidSlot;
  }
  m_samplerPool.deinit();
  m_heap    = nullptr;
  m_tempCmd = {};
  g_profilerManager.destroyTimeline(m_profilerTimeline);
  m_profilerTimeline = nullptr;
  m_res.memoryTracker.reset();
}
