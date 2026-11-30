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

#define IMGUI_DEFINE_MATH_OPERATORS  // ImGui ImVec math

#include <algorithm>
#include <array>
#include <atomic>
#include <functional>
#include <memory>

#include "app_common.hpp"  // HDR defaults
#include "upscale_dlss.hpp"
#include "upscale_streamline.hpp"

#include "capture_recording.hpp"

namespace appconfig {
class Config;
}


#include "renderer_settings.hpp"


#include "shaders/renderer/render_shaderio.h"
#include "shaders/scene/light_shaderio.h"
#include "shaders/renderer/froxel_shaderio.h"

// RenderSubsystems aggregator owns the per-subsystem rendering state (sky
// env map, etc.). Included here so Renderer can hold it as a value member
// and external code (UI, config, element wrapper) can reach sub-objects
// through `m_render`. The sky_io shaderio types transitively arrive via
// sky_env_map.hpp.
#include "render_subsystems.hpp"

#include "dx12/dx12_common.hpp"
#include "dx12/dx12_context.hpp"
#include "dx12/dx12_resources.hpp"
#include "dx12/dx12_descriptor_heap.hpp"
#include "dx12/dx12_commands.hpp"
#include "dx12/dx12_shaders.hpp"
#include "dx12/dx12_profiler.hpp"

#include "forest_generator.hpp"
// app_config.hpp is intentionally NOT included here -- the only header-side
// use of appconfig::Config is via std::shared_ptr (see m_config / setConfig
// below), which works with the forward declaration above. Consumers that
// dereference Config (renderer.cpp, renderer_scene.cpp, main.cpp, ...)
// include app_config.hpp directly, which keeps the app config parser out of
// every TU that includes renderer.hpp.
#include "forest_dx12.hpp"
#include "aircraft_dx12.hpp"
#include "scattered_objects_loader.hpp"
#include "scattered_objects_dx12.hpp"
#include "noise_texture.hpp"
#include "scene.hpp"
#include "terrain_generator.hpp"
#include "terrain_dx12.hpp"
#include "light_generator.hpp"
#include "light_dx12.hpp"
#include "wind_dx12.hpp"
#include "player_wake.hpp"

#include "nvutils/primitives.hpp"
#include "resources.hpp"


// Owns the scene managers and RenderSubsystems (m_render). The ordered
// frame phases are listed in renderer.cpp and IMPLEMENTATION_NOTES.md.
//
//   m_forest / m_forestDx12     plant placement / per-instance GPU state
//   m_terrain / m_terrainDx12   heightmap / runtime tessellation
//   m_scene                     textures, materials, lights, light grid
//   m_lightsDx12, m_windDx12, m_aircraftDx12, m_scatteredDx12
//                               light spheres, wind solver, aircraft, scattered props
//   m_recording                 camera recording / playback (--play, bench mode)
//   m_render                    sky, G-buffers, acceleration structures, RT
//                               pipelines, post-process chain, ground probes
//
// Integration entry points: beginStagedInit / runInitStage, render,
// recompile* and deinit. Use subsystem accessors for queries, setXxx()
// for exposed controls, and settings() for RendererSettings. Public
// fields support app_ui_*.cpp and ForestElement; prefer the accessors
// when integrating the renderer into another application.
class Renderer
{
public:
  // Seed overridable defaults before Config::applyUiParameters runs.
  // Init stages must preserve the resulting config and UI values.
  Renderer();
  ~Renderer() = default;


  struct InitInfo
  {
    // Device, direct queue, fence and the shared pipeline objects; owned by
    // main() and outlives the renderer.
    dx12::Context* context = nullptr;
    glm::uvec2     viewportSize{};
    NgxContext*    ngxContext            = nullptr;
    bool           streamlineFgSupported = false;
  };

  // ForestElement runs these stages in order on its loader worker,
  // handing kRtxPipe / kAuxPipes and queue submissions to the render thread.
  // beginStagedInit copies InitInfo; successful kGBuffer completion marks initialization complete.
  enum class InitStage : uint32_t
  {
    kAlloc = 0,  // device handles, allocator, sampler pool, shader cache, noise texture, forestInfo defaults
    kBuffers,    // createGpuBuffers
    kScene,      // createScene (HEAVY: terrain + forest + scattered objects load)
    kRtxPipe,    // recompileRayTracingPipelines (HEAVY: ray-tracing shader compile)
    kAuxPipes,   // recompileAuxPipelines (HEAVY: compute pipelines compile)
    kSky,        // sky env map + sky bake pipeline
    kAccel,      // accel.create (TLAS / PTLAS allocation)
    kGBuffer,    // gBuffer.initDlssOut (DLSS output target, allocated on the first resize)
    kCount
  };

  void beginStagedInit(const InitInfo& info);
  void runInitStage(InitStage stage);
  bool isInitialized() const { return m_initialized.load(); }

  // Progress (0..1) within the running InitStage, published by the stage body
  // via setLoaderSubProgress() so the splash bar moves during kScene, the
  // longest stage. Relaxed: nothing else is synchronized through it.
  float getLoaderSubProgress() const { return m_loaderSubProgress.load(std::memory_order_relaxed); }

  void setConfig(const std::shared_ptr<appconfig::Config>& config) { m_config = config; }

  void deinit();

  void render(dx12::CommandList cmd);

  // One-shot command list on the renderer's own allocator (m_tempCmd):
  // createTempCmdList resets and opens it, submitAndWaitTempCmdList
  // closes it and hands the submit and its wait to the render thread through
  // LoadingScreen::dispatchToMainThreadAndWait. One list is in flight at a
  // time.
  dx12::CommandList createTempCmdList();
  void              submitAndWaitTempCmdList(dx12::CommandList cmd);

private:
  // -- render() phase helpers ------------------------------------------------
  //
  // Each helper records one logical phase of the per-frame command stream.
  // They are intentionally private: render() is the only legal caller, so the
  // unintuitive mid-frame state (e.g. m_pushConst.frameIndex == 0 special
  // cases, m_finfo half-populated) does not leak out of this TU. Helpers are
  // declared and defined in the order render() calls them; see the phase
  // table at the top of render() in renderer.cpp.

  // Frame-state predicates shared by several phases.
  //
  // Animation (lights, wind, wake, clouds) advances only while not paused.
  [[nodiscard]] bool animationAdvances() const { return m_animate; }

  // Pre-trace prep: timing, validity guards, recording bookkeeping.
  void       advanceFrameClock();                             // m_deltaTimeMs, m_animationClockMs
  bool       ensureRayTracingPipelinesValid();                // false => caller must early-out
  void       runPlaybackBookkeeping();                        // playback recording advance / stats CSV
  void       resetProgressiveAccumIfCameraChanged();          // m_pushConst.progressiveRenderIndex
  void       rebuildAccelIfRequested(dx12::CommandList cmd);  // PTLAS<->TLAS toggle handling
  void       updateLightAnimationFreezeState();               // m_frozenTime / m_animationTimeOffset
  bool       resolveSelectionAndPickQueries();                // returns instanceFilterActive
  void       prepareTouchedPartitionAndInstanceBuffers(dx12::CommandList cmd);
  glm::dmat4 buildProjectionMatrix() const;
  void       updateFrameInfo(const glm::dmat4& proj);  // m_finfo (proj/view/etc.)
  void       uploadFrameInfoAndZeroReadback(dx12::CommandList cmd);

  // Per-frame simulation and instance writers.
  void resetPtlasOpsIfNeeded(dx12::CommandList cmd);
  void runWindSimulation(dx12::CommandList cmd, float deltaTimeSec);
  void stepPlayerWake();
  void writeForestInstancesPass(dx12::CommandList cmd, const glm::dmat4& proj, bool instanceFilterActive);
  void writeTerrainInstancesPass(dx12::CommandList cmd, const glm::dmat4& proj, bool instanceFilterActive);
  void uploadAndCountLights(dx12::CommandList cmd);
  void writeLightInstancesPass(dx12::CommandList cmd, float effectiveAnimationTime);
  void writeScatteredObjectsPass(dx12::CommandList cmd, const glm::dmat4& proj);
  void buildAccelerationStructure(dx12::CommandList cmd);
  // DXFOREST_DEBUG_TLAS=1: copies the regular-TLAS instance array back to the
  // host on a few frames and logs what the instance writers produced.
  void debugTlasInstances(dx12::CommandList cmd);
  // DXFOREST_DEBUG_SKY=1: logs mean / max / column samples of the baked sky env map on frame 6.
  void debugSkyStats();

  // Slots a full light upload allocates: room for every generated and placed
  // light plus kDynamicLightReserve, so placing a torch or casting a spell
  // never reallocates the device buffers.
  uint32_t lightBufferCapacityHint() const;

  // Trace + post-process chain.
  void updateFroxelOrFogDisable(dx12::CommandList cmd);
  // DispatchRays on the active RT state object. Every pass of this chain
  // runs on the global root signature with the two descriptor heaps bound
  // (m_heap->cmdBind); the heaps stay bound across passes.
  void traceRays(dx12::CommandList cmd);
  void runFogCompute(dx12::CommandList cmd);
  // Whether runFogCompute() will dispatch this frame. Compositing has to know:
  // the fog apply pass is what converts the color alpha from the rgen's
  // primary-ray distance into the aerial-perspective guide (haze_guide.h), so
  // every consumer of that guide is off for a frame the pass sits out.
  [[nodiscard]] bool fogComputeWillRun() const;
  // Whether compositing applies the aerial haze after DLSS-RR this frame, so the
  // rgen must leave it out. Frame 0 is excluded because runDlssRayReconstruction()
  // bypasses RR on it and compositing then shows the raw render. Never with
  // OUTPUT_RENDER_ALPHA: the output alpha is then the render coverage, not a haze guide.
  [[nodiscard]] bool postDlssHazeExpected() const
  {
#ifdef OUTPUT_RENDER_ALPHA
    return false;
#else
    return dlssUpscaleActive() && m_render.postprocess.dlss.rayReconstruction.m_useRR && fogComputeWillRun()
           && m_pushConst.frameIndex != 0;
#endif
  }
  void               copyReadback(dx12::CommandList cmd);
  // NGX / Streamline DLSS-RR sets its own descriptor heaps and root
  // signature while it evaluates, so this call ends with m_heap->cmdBind(cmd)
  // to rebind ours before the compositing passes that follow.
  void runDlssRayReconstruction(dx12::CommandList cmd, const glm::dmat4& proj);
  void runCompositing(dx12::CommandList cmd);
  void finalizeFrame(const glm::dmat4& proj);

public:
  // -- public scene + light controls ----------------------------------------
  // Inputs of the static light set (density, type mix, per-type parameters).
  lightgen::LightCreateInfo lightCreateInfo() const;
  void                      regenerateLights();

  void placeTorchAtPlayer();
  void castSpell();

  // Optional spell audio hooks (unset: no audio dependency). Callbacks rather than
  // polling because both moments are transient: the impact position and speed
  // are overwritten by the explosion in the same updateAnimatedLights() call.
  //
  // Both run on the main thread: m_onSpellCast from castSpell(), m_onSpellImpact
  // from updateAnimatedLights().
  std::function<void(const glm::vec3& position, bool fromAircraft)> m_onSpellCast;
  std::function<void(const glm::vec3& position, float impactSpeed)> m_onSpellImpact;
  void                                                              toggleFlashlight();
  void                                                              dropFlashlight();

  void updateFlashlight();
  void updateSunFromTimeAndSeason();

  void setActiveAircraft(const Aircraft* aircraft, bool enabled)
  {
    m_activeAircraft  = aircraft;
    m_aircraftEnabled = enabled;
  }

  // Both return false when a pipeline that writes the beauty image (RT, fog,
  // compositing, P010) did not compile and kept its previous version.
  bool recompileRayTracingPipelines();
  bool recompileAuxPipelines();
  void recompileTerrainPipelines();

  // Populates the host-visible RtBindings buffer with the current heap
  // slots / buffer addresses (terrain maps, sky env-map, noise volume, G-buffer
  // attachments, light grid, …) and refreshes the bindless-texture
  // slot array.  Cheap (mapped writes); call any time the underlying
  // resource set changes (scene load, g-buffer resize, sky env-map resize,
  // light regeneration).  Idempotent.
  void populateRtBindings();

  // Per-frame subset of populateRtBindings(): rewrites only the field that
  // changes between frames (the TLAS address: PTLAS <-> regular TLAS, PTLAS
  // ping-pong). Every other binding is rewritten by the full
  // populateRtBindings() at its resource-change site.
  void refreshPerFrameRtBindings();

  // Drop the froxel volumetric grid so the next fog frame's lazy
  // initFroxelVolumetrics() reallocates it at the current render
  // resolution.  The 3D froxel image extents are baked at creation time and
  // do not otherwise track viewport / DLSS resolution changes, so the resize
  // path must invalidate the grid.  The pipeline is kept: it does not depend
  // on the grid size.  Call only after the device is idle (the images may
  // still be referenced by in-flight frames).
  void invalidateFroxelVolumetrics() { deinitFroxelVolumetrics(/*keepPipeline=*/true); }

private:
  // -- scene init / teardown -----------------------------------------------
  // Tear down all D3D12 state: scene resources, subsystems, then the
  // allocator, shader cache, sampler pool and profiler timeline.
  void destroyResources();

  // Constructor-time seeding of every knob that config or the UI may later
  // override (push-constant look knobs, LOD0 instance-write flags). Kept
  // separate from the init stages so the "defaults first, config second"
  // ordering is enforced by construction order rather than by convention.
  void seedOverridableDefaults();

  void createScene();
  void createGpuBuffers();

  // -- createScene() phase helpers ------------------------------------------
  // Each helper records one logical phase of the scene-construction pipeline.
  // Order matches the phase comments in createScene(); each helper appends to
  // a shared base instance index (m_maxActiveInstances) so call ordering is
  // load-bearing.
  bool initTerrainDx12();
  void initLightsDx12();
  void initAircraftDx12();
  void initScatteredObjectsDx12();
  void initForestDx12();
  void initWindSimulation();
  void uploadSceneAndBakeHeightMaps();
  void finalizePushConstantsAndLightGrid();

  // Allocate the bindless-texture slot array. Must run AFTER scene textures
  // have been loaded into m_scene.textureImageSlots and BEFORE the first
  // populateRtBindings() call.
  void allocateRtBindlessTextureSlotsBuffer();
  // Fill the mapped slot array; reject incomplete descriptor pairs before GPU use.
  void fillBindlessTextureSlots();

  // -- Init stage helpers (runInitStage) --------------------------------------
  void initProfiling();
  void initShaderCompiler();
  void initDlssStack(const InitInfo& info);
  void initShaderCache();

  // -- runCompositing() phase helpers ----------------------------------------
  void fillCompositingShaderData(render_shaderio::CompositingShaderData& data,
                                 uint32_t&                               fullResWidth,
                                 uint32_t&                               fullResHeight,
                                 uint32_t&                               bloomWidth,
                                 uint32_t&                               bloomHeight,
                                 bool&                                   needsVisibilityBlur) const;
  // Resolve the heap slots and buffer addresses shared by all compositing
  // passes. Per-pass state lives in CompositingShaderData.
  render_shaderio::CompositingShaderIO resolveCompositingSlots(bool useDlssOut) const;
  void runCompositingVisibilityBlurCopy(dx12::CommandList cmd, uint32_t fullResWidth, uint32_t fullResHeight, bool useDlssOut);
  void runCompositingLocalAdaptation(dx12::CommandList                           cmd,
                                     const render_shaderio::CompositingShaderIO& slots,
                                     render_shaderio::CompositingShaderData&     data,
                                     const glm::uvec3&                           fullResBlocks,
                                     uint32_t                                    fullResWidth,
                                     uint32_t                                    fullResHeight);
  void runCompositingBloom(dx12::CommandList                           cmd,
                           const render_shaderio::CompositingShaderIO& slots,
                           render_shaderio::CompositingShaderData&     data,
                           const glm::uvec3&                           bloomBlocks);
  void runCompositingTonemapAndAdaptation(dx12::CommandList                           cmd,
                                          const render_shaderio::CompositingShaderIO& slots,
                                          render_shaderio::CompositingShaderData&     data,
                                          const glm::uvec3&                           fullResBlocks);

  // -- light + aircraft + RT-pipeline private helpers -----------------------
  void updateAnimatedLights(float deltaTime);

  // Push one flashlight-like spotlight (handheld flashlight, aircraft
  // headlight, or fleet searchlight -- each call site sets a different
  // intensityMultiplier on top of m_settings.flashlightIntensity).
  // Used by updateFlashlight; capped at kDynamicLightReserve, which spells
  // (capped at kMaxDynamicLights) never fill.
  void appendFlashlightLikeLight(const glm::vec3& position, const glm::vec3& previousPosition, const glm::vec3& forwardDir, float intensityMultiplier);
  // Records `position` as this frame's for flashlight slot `slot` and returns
  // the previous frame's (the same position when there is none).
  glm::vec3 trackFlashlightLikeLight(uint32_t slot, const glm::vec3& position);

  // Where a flashlight carried by the active source sits and points: under
  // the flown aircraft's hull when in aircraft mode (returns true), otherwise
  // in the camera's right hand, held low (returns false). Shared by the
  // handheld light and the drop position.
  bool flashlightMountPose(glm::vec3& position, glm::vec3& forward) const;
  // Mount point of a searchlight under `aircraft`: its position, lowered past
  // the model's AABB so the light sphere cannot intersect the hull.
  glm::vec3 aircraftFlashlightMount(const Aircraft& aircraft) const;

  // Write the active aircraft + every fleet aircraft into either the PTLAS
  // instance-write stream or the regular-TLAS instance-descriptor buffer
  // (whichever m_render.accel is currently in). Called from render().
  void writeAircraftInstances(dx12::CommandList cmd);

  // Points a subsystem's instance-write block at the acceleration structure
  // currently in use: the PTLAS write stream (the WRITE_INSTANCE argCount slot
  // plus the record array) or the regular-TLAS descriptor buffer. Every
  // per-subsystem *WriteInfo / *UpdateInfo struct spells these four fields the
  // same way; the forest adds the UPDATE_INSTANCE pair itself when the PTLAS
  // update path is compiled in (FOREST_PTLAS_UPDATE_PATH).
  template <typename InstanceInfo>
  void assignAccelInstanceTargets(InstanceInfo& info) const
  {
    if(!m_render.accel.useRegularTlas())
    {
      info.instanceWriteCountAddress = m_render.accel.instanceWriteArgCountAddress();
      info.instanceWrites      = m_render.accel.partitionedAS().getBuffers().instanceWriteInfo.address;
    }
    info.tlasInstanceDescriptors = m_render.accel.instanceDescriptors().address;
    info.useRegularTlas          = m_render.accel.useRegularTlas();
  }

  // TLAS/PTLAS lifecycle is owned by AccelerationStructures
  // (m_render.accel); see renderer/acceleration_structures.hpp.
  //
  // RT pipeline lifecycle is owned by RayTracingPipeline (m_render.rtPipeline);
  // see renderer/ray_tracing_pipeline.hpp.  The RT state objects live on the
  // global root signature (push data + directly indexed descriptor heaps, no
  // local root signatures); recompileRayTracingPipelines() recompiles the
  // three RT pipelines (five shader stages each) and rebuilds their SBTs.
  // recompileAuxPipelines() rebuilds the compute pipelines outside the RT
  // pass (fog march + apply, compositing, DLSS guide cleanup, P010, and the
  // player / aircraft probes).  Scene-level resource state for RT shaders is
  // published through populateRtBindings(), which writes the host-mapped
  // m_rtBindingsBuffer referenced by pc.rtBindings.

public:
  // -- swapchain + viewport state (UI-published) ---------------------------
  glm::uvec2 m_actualViewportSize = {};

  // Top-left corner + size (x, y, w, h, in swapchain pixels) of the docked
  // Viewport's ImGui::Image. Captured once per ImGui frame in
  // app_ui_frame.cpp, consumed by Streamline DLSS-G's "Final Color
  // Subrect" path: SL only warps the rect, pixels outside it are copied
  // verbatim from the real backbuffer onto each generated frame so the
  // dockspace panels never warp. The marshaling into sl::Extent (which is
  // { top, left, w, h }, not this order) and the spatially-aligned HUD-less
  // requirement live in upscale_streamline.cpp.
  glm::ivec4 m_sceneViewportRect{0, 0, 0, 0};


  // ----- shared resource handles + RendererSettings accessor -----
  //
  // m_alloc is public because the video capture / DLSS-FG hudless-buffer and
  // ImGui preview paths in forest_element.cpp need access to the
  // renderer-owned allocator. The uploader, sampler pool, shader
  // compiler, and RendererSettings backing storage live in the private block
  // at the bottom of the class and are reachable via the appropriate accessor
  // (e.g. settings()).
  dx12::ResourceAllocator m_alloc{};

  // ----- Descriptor heaps -----
  //
  // Non-owning: the process-wide dx12::DescriptorHeapManager belongs to
  // main() (the ImGui font atlas and the splash live in it) and is
  // registered on the context before the application exists. It holds the
  // shader-visible CBV_SRV_UAV and sampler heaps + the slot allocators, and
  // is published through Resources::resourceHeap so any subsystem holding a
  // Resources& can call into it. ImGui preview textures are plain SRV slots
  // in the same heap (nvdx12::RenderTarget::getUiImageView).
  //
  // Lifetime:
  //   * Taken from m_context->descriptorHeap() in runInitStage(kAlloc)
  //     before m_alloc.init (the allocator writes buffer UAVs into it).
  //   * Bound at the top of every command list from Renderer::render
  //     (m_heap->cmdBind: SetDescriptorHeaps + the global root signature) and
  //     again after NGX evaluated, which binds its own heaps.
  dx12::DescriptorHeapManager* m_heap{nullptr};

  RendererSettings&       settings() { return m_settings; }
  const RendererSettings& settings() const { return m_settings; }

  // ----- subsystem façades -----
  // Narrow accessors that hide the m_render / m_forestDx12 reach-through chains
  // for cross-module callers (UI, config, app entry point). Internal Renderer
  // code is free to keep going through the chain directly.

  [[nodiscard]] DlssRayReconstruction& dlssRayReconstruction() { return m_render.postprocess.dlss.rayReconstruction; }
  [[nodiscard]] const DlssRayReconstruction& dlssRayReconstruction() const
  {
    return m_render.postprocess.dlss.rayReconstruction;
  }

  [[nodiscard]] StreamlineIntegration&       dlssStreamline() { return m_render.postprocess.dlss.streamline; }
  [[nodiscard]] const StreamlineIntegration& dlssStreamline() const { return m_render.postprocess.dlss.streamline; }

  [[nodiscard]] Dlss::Mode dlssBeautyMode() const { return m_render.postprocess.dlss.beautyMode; }
  // The output images (eOutImage / eAOImage, the fog-blur copy) are rgba32f when
  // the beauty DLSS mode is Off (accumulation), rgba16f otherwise, in every render
  // mode; the pipelines that store to them compile against the same choice
  // (OUTPUT_IMAGE_TYPE), so a render-mode change needs no recompile.
  [[nodiscard]] bool       outputIsRgba32f() const { return dlssBeautyMode() == Dlss::eOffAccumulation; }
  void                     setDlssBeautyMode(Dlss::Mode mode) { m_render.postprocess.dlss.beautyMode = mode; }

  [[nodiscard]] bool dlssSupported() const { return m_render.postprocess.dlss.supported; }
  // DLSS-G does not support the FP16 scRGB swapchain (DLSSGStatus::eFailHDRFormatNotSupported).
  // False until Renderer::initDlssStack has run (the loader's kAlloc stage).
  [[nodiscard]] bool dlssFgSupported() const { return m_render.postprocess.dlss.fgSupported && !m_hdrLinearOutput; }

  // Shader address (raw UAV slot << 32 | offset) of the accumulated
  // stamp-map buffer, for the shader I/O structs that reference it.
  [[nodiscard]] uint64_t accumulatedStampMapBufferAddress() const
  {
    return m_forestDx12.m_textureBaker.accumulatedStampMapBuffer.address;
  }

  // Aggregate-subsystem accessors. RenderSubsystems is a composition
  // boundary, not an encapsulation boundary (see render_subsystems.hpp),
  // so handing out a reference to a sub-object is intentional: the UI
  // and config layers read/write many fields of the same sub-object per
  // panel, and the accessor saves them spelling out `m_render.<sub>`.

  [[nodiscard]] GBuffer&       gBuffer() { return m_render.gBuffer; }
  [[nodiscard]] const GBuffer& gBuffer() const { return m_render.gBuffer; }

  [[nodiscard]] AccelerationStructures&       accelerationStructures() { return m_render.accel; }
  [[nodiscard]] const AccelerationStructures& accelerationStructures() const { return m_render.accel; }

  [[nodiscard]] SkyEnvMap&       skyEnvMap() { return m_render.sky; }
  [[nodiscard]] const SkyEnvMap& skyEnvMap() const { return m_render.sky; }

  [[nodiscard]] P010Encode&       postprocessP010() { return m_render.postprocess.p010; }
  [[nodiscard]] const P010Encode& postprocessP010() const { return m_render.postprocess.p010; }

  // Ground-movement master switch + probe pass. `enabled` gates the dispatch,
  // and ForestElement mirrors it into Player each frame so collision and
  // climbing turn on and off with it.
  [[nodiscard]] PlayerProbe&       playerProbe() { return m_render.playerProbe; }
  [[nodiscard]] const PlayerProbe& playerProbe() const { return m_render.playerProbe; }

  [[nodiscard]] AircraftProbe&       aircraftProbe() { return m_render.aircraftProbe; }
  [[nodiscard]] const AircraftProbe& aircraftProbe() const { return m_render.aircraftProbe; }

  [[nodiscard]] GuideCleanup&       postprocessGuide() { return m_render.postprocess.guide; }
  [[nodiscard]] const GuideCleanup& postprocessGuide() const { return m_render.postprocess.guide; }

  [[nodiscard]] Compositing&       postprocessCompositing() { return m_render.postprocess.comp; }
  [[nodiscard]] const Compositing& postprocessCompositing() const { return m_render.postprocess.comp; }

  [[nodiscard]] FogRayMarch&       postprocessFog() { return m_render.postprocess.fog; }
  [[nodiscard]] const FogRayMarch& postprocessFog() const { return m_render.postprocess.fog; }

  // Top-level Dlss accessor. The narrower dlssRayReconstruction() /
  // dlssStreamline() / dlssBeautyMode() / dlssSupported() / etc.
  // accessors above stay because they cover the most common consumer
  // patterns; this one is the catch-all for code that touches the FG
  // hudless target, the NGX context, or other Dlss-internal state.
  [[nodiscard]] Dlss&       dlss() { return m_render.postprocess.dlss; }
  [[nodiscard]] const Dlss& dlss() const { return m_render.postprocess.dlss; }

  // Sole field the UI needs from RayTracingPipeline; expose it directly
  // rather than handing out the whole struct.
  [[nodiscard]] bool rtPipelineInvalidShaderNotified() const { return m_render.rtPipeline.invalidShaderNotified; }

  // ----- snapshot accessors for cross-module callers -----
  //
  // The renderer keeps the underlying fields public because the UI panels
  // (app_ui_*.cpp) mutate them directly. These accessors give the JSON
  // config layer (app_config.cpp) and the application entry point
  // (main.cpp) a narrow, stable read/write surface that does not depend on
  // member-name layout. Prefer these over reaching into the raw fields
  // from any new cross-module code.

  // HDR compositing snapshot (saved by Config::saveTopLevelSection). The
  // `m_hdr*` members are mutated by the UI and by the application
  // policy in forest_element; this struct is a read-only view into their
  // current values.
  struct HdrCompositingSnapshot
  {
    bool  compositing = false;
    float paperWhite  = app_common::kDefaultHdrPaperWhiteNits;
    float peakNits    = app_common::kDefaultHdrPeakNits;
  };
  [[nodiscard]] HdrCompositingSnapshot hdrCompositingSnapshot() const
  {
    return {m_hdrCompositing, m_hdrPaperWhite, m_hdrPeakNits};
  }

  // Render-mode getter/setter (one of MODE_*). Setter does not validate the
  // mode; getCurrentPipeline() / currentPipelineNeedsDlss() consume it
  // directly and any unknown value falls through to the aux-buffers
  // pipeline by their default branches.
  [[nodiscard]] int32_t renderMode() const { return m_renderMode; }
  void                  setRenderMode(int32_t mode) { m_renderMode = mode; }

  // Recording (camera / playback) accessors. The recording session itself
  // (CameraRecording) is exposed by reference because main.cpp/playback
  // code calls endRecording() and other mutating methods on it; the surrounding
  // scalar flags get plain getters/setters.
  [[nodiscard]] bool                   isRecordingCamera() const { return m_recordCamera; }
  [[nodiscard]] CameraRecording&       recording() { return m_recording; }
  [[nodiscard]] const CameraRecording& recording() const { return m_recording; }

  // Convenience forwarder for the many app/UI call sites; the mode logic
  // lives on m_render.postprocess.dlss (renderer::Dlss).
  inline Dlss::Mode getCurrentDlssMode() const { return m_render.postprocess.dlss.currentMode(isBeautyMode()); }
  // True when DLSS is upscaling this frame's beauty output (a DLSS mode other
  // than off / off-accumulation, on a pipeline whose output DLSS denoises).
  [[nodiscard]] bool dlssUpscaleActive() const
  {
    const Dlss::Mode dlssMode = getCurrentDlssMode();
    return currentPipelineNeedsDlss() && dlssMode != Dlss::eOff && dlssMode != Dlss::eOffAccumulation;
  }

  // Map the user-facing render mode to one of the three RT pipelines:
  // MODE_MINIMAL -> eMinimal; MODE_BEAUTY_GI / MODE_UPDATED_PARTITIONS share the
  // beauty-GI pipeline (they differ in push-constant flags); every other mode
  // uses the aux-buffers pipeline.
  RayTracingPipeline::Kind getCurrentPipeline() const
  {
    switch(m_renderMode)
    {
      case MODE_MINIMAL:
        return RayTracingPipeline::eMinimal;
      case MODE_BEAUTY_GI:
      case MODE_UPDATED_PARTITIONS:
        return RayTracingPipeline::eBeautyGlobalIllumination;
      default:
        return RayTracingPipeline::eAuxBuffers;
    }
  }

  // The two path-traced "beauty" modes: the only ones that run the post-process
  // chain (bloom, local adaptation, visibility blur) in full.
  bool isBeautyMode() const { return m_renderMode == MODE_BEAUTY_GI || m_renderMode == MODE_UPDATED_PARTITIONS; }

  // True only for the modes whose output is meant to be denoised by DLSS-RR.
  // The aux/minimal pipelines bypass DLSS even when an upscale mode is set.
  bool currentPipelineNeedsDlss() const { return isBeautyMode(); }

  // Recompile the froxel-volumetrics compute pipeline (recompile requests, e.g.
  // R over the viewport).
  void recompileFroxelPipeline();

  // Per-frame scene fleet update (called from forest_element after camera
  // matrices are committed; modifies fleet aircraft positions/orientations).
  void updateAircraftFleet(double deltaTime);

  // ===================================================================
  // Public data members -- mutated directly by the UI panels
  // (app_ui_*.cpp), forest_element.cpp, and (where flagged) the JSON
  // config layer. New cross-module code should prefer the accessor
  // surface declared above; these fields are public for the UI code and are
  // NOT a stable interface. Grouped below by purpose, with sub-banners.
  // ===================================================================

  // ---- Device context set by beginStagedInit() ---------------------------
  // Non-owning: the device, direct queue and fence belong to main(). The
  // same pointer is published as m_res.context.
  dx12::Context* m_context = nullptr;
  glm::uvec2     m_viewportSize{};

  // ---- Staged-init bookkeeping ------------------------------------------
  // Cached InitInfo from beginStagedInit() so later stages can read fields
  // (context, ngxContext, ...) without the caller having to
  // keep their own copy alive across frames. Cleared
  // back to a default-constructed value at the end of kGBuffer to free
  // any references it carried.
  InitInfo m_pendingInitInfo{};
  // Set on the loader thread, polled on the main thread (onResize, UI).
  std::atomic<bool> m_initialized{false};

  // ---- Aggregator for per-stage D3D12 rendering state --------------------
  // See render_subsystems.hpp for the full sub-object list (sky / gBuffer /
  // accel / rtPipeline / postprocess / playerProbe / aircraftProbe); each
  // sub-object owns its own init/deinit pair and the names compose into the
  // field paths used throughout this file (e.g. m_render.postprocess.dlss).
  RenderSubsystems m_render;

  // ---- Scene-managers (sub-system owners; UI / config touch their inner
  //      state directly) ------------------------------------------------
  forestgen::Forest    m_forest;
  ForestDx12           m_forestDx12;
  // False when the forest is empty or ForestDx12::init failed; the per-frame
  // forest kernels and the plant heightmap bake are skipped.
  bool                 m_forestEnabled = false;
  // ForestDx12::init failed on a non-empty forest; a headless run then exits with code 4.
  bool                 m_forestInitFailed = false;
  Resources            m_res;
  terraingen::Terrain  m_terrain;
  TerrainDx12          m_terrainDx12;
  AircraftDx12         m_aircraftDx12;
  ScatteredObjectsDx12 m_scatteredDx12;
  WindDx12             m_windDx12;
  // Per-frame scratch, kept as members so the frame loop does not allocate.
  std::vector<WindDx12::ActiveSpell> m_activeSpellsScratch;
  std::vector<glm::dvec3>            m_fleetAvoidanceScratch;

  // Trail of recent player positions used to shove nearby branches aside.
  // Deliberately not part of WindDx12: the wind grid is ~3 m per cell and plants
  // sample it once at their root, so it cannot represent a body-sized, height-
  // specific contact. See shaders/scene/player_wake_shaderio.h.
  PlayerWakeTracker m_playerWake;
  // Which source the ring above is currently being driven by -- the camera
  // eye, or the hull of the craft being flown. Kept so the handover between
  // them can reset the trail; see the update call.
  bool m_playerWakeFromAircraft = false;
  // Frame step for m_playerWake. Captured where the animation pause gate is
  // evaluated, but consumed later in stepPlayerWake -- see there for
  // why the wake cannot be stepped at the same place.
  float m_playerWakeDeltaSeconds = 0.f;
  // Wake block built once per frame and shared by the forest and scattered
  // instance writes, so canopy and ground cover react to the same trail.
  player_wake_shaderio::PlayerWake m_playerWakeBlock = {};

  // ---- Push constant (UI-tweaked) ------------------------------------------
  render_shaderio::PushConstant m_pushConst{};

  // ---- Profiler timeline (created in initProfiling; read by the UI) ------
  nvutils::ProfilerTimeline* m_profilerTimeline{};

  // ---- Plant pick (Alt+click viewport) + optional RT instance filter -----
  // Two-phase pick query: pending = set by UI (m_pendingPickInstanceIndex
  // is the only externally-poked field), submitted = sent to shader,
  // awaiting readback.
  uint32_t m_selectedPlantIndex       = ~0u;
  uint32_t m_selectedNodeIndexInPlant = ~0u;
  bool     m_selectedPlantFilter      = false;
  bool     m_selectedInstanceFilter   = false;
  uint32_t m_pendingPickInstanceIndex = ~0u;
  // Raw terrain material byte under the last Alt+click: low nibble = terrain
  // type, high nibble = variant.  ~0u when the pick was not on terrain.
  uint32_t m_pickedTerrainMaterialRaw = ~0u;

  // ---- Wind sim ----------------------------------------------------------
  uint32_t             m_maxActiveInstances = 0;
  ForestDx12::WindMode m_windMode           = ForestDx12::eCustomWind;
  // Global wind speed in m/s fed to the wind solver (WindDx12 globalWindStrength).
  // Zero by default: no wind and no breeze (the plants are still).  Capped at
  // kMaxWindStrength by the config loader, the sliders and runWindSimulation.
  static constexpr float kMaxWindStrength = 20.f;
  float                  m_windStrength   = 0.f;
  // Cloud advection offset in cloud-noise units (1 unit = 1 km of noise),
  // integrated every frame from the wind direction and m_windStrength and
  // handed to the RT shaders (PushConstant::cloudOffset{X,Y,Z}). Kept as
  // state so wind changes alter the clouds' speed, not their position.
  static constexpr double kCloudNoiseUnitsPerMeter = 1.0 / 600.0;
  glm::dvec3              m_cloudOffset            = glm::dvec3(0.0);

  // ---- Readback (host-visible target for terrain / pick output) ----------
  dx12::Buffer m_readbackHost;

  // Player eye height above its feet, mirrored here by ForestElement each frame
  // so the player probe can anchor its ray origins to the feet rather than to
  // the camera (see PlayerProbe::dispatch); the player wake also compares it
  // with the ground probe to tell standing from jumping. A plain float rather
  // than a back-pointer to the Player.
  float m_playerEyeHeight = 2.0f;

  // ---- Wind fan + visibility toggles ---------------------------------------
  bool m_fanEnabled           = false;
  bool m_showTerrain          = true;
  bool m_showVegetation       = true;
  bool m_showLightGeometry    = true;
  bool m_cycleVegetation      = false;

  // ---- Render mode + samples-per-pixel (mutate via setRenderMode()) ------
  int32_t  m_renderMode = MODE_BEAUTY_GI;
  uint32_t m_spp        = 1;

  // ---- Viewport dims (window vs scene-image) -----------------------------
  int32_t m_viewportWidth = 0, m_viewportHeight = 0;
  int32_t m_windowViewportWidth = 0, m_windowViewportHeight = 0;
  float   m_animationStopDistance = 100000.f;

  // ---- Forest creation + scene source paths (UI startup / playback) -----
  forestgen::ForestCreateInfo m_forestInfo   = {};
  bool                        m_playbackMode = false;
  bool                        m_recordStats  = false;
  // Benchmark mode (--bench): playback whose recording cursor BenchMode moves itself;
  // the end of the recording neither writes stats.csv nor ends the run.
  bool m_benchMode = false;

  // Orderly-shutdown request, observed by ForestElement and turned into
  // dxapp::Application::close(). Used where a playback run ends or an
  // unsupported-hardware init aborts, instead of exit(): exit() would run the
  // C++ exit handlers with a frame still in flight and never reach
  // Renderer::deinit or its Context::waitIdle, so NGX would destroy its
  // DLSS-RR images and buffers out from under the executing command list.
  //
  // requestExit may be called from the loader worker thread: m_exitCode is
  // written before the atomic flag is set, so a reader that sees the flag sees the code.
  std::atomic<bool> m_exitRequested{false};
  int32_t           m_exitCode = 0;
  // Set when render() drops the DLSS beauty mode to Off after a DLSS failure;
  // ForestElement then rebuilds the render targets for the new mode.
  bool m_dlssModeDemoted = false;
  // A frame reset requested mid-frame (DLSS failure): finalizeFrame() starts
  // the next frame at index 0 instead of incrementing.
  bool m_frameIndexResetPending = false;
  // Counts rendered frames and is never reset (unlike m_pushConst.frameIndex):
  // keys the Streamline frame tokens and Reflex markers.
  uint32_t                   m_streamlineFrameIndex = 0;
  // Set by finalizeFrame; ForestElement::onRender clears it first, so a frame
  // that rendered nothing (warm-up, invalid pipelines) gives DLSS-G no inputs.
  bool                       m_frameRendered = false;
  void                       requestExit(int32_t exitCode, const char* reason);
  bool                       m_recordCamera = false;
  std::string                m_sourceBiomeFolder;
  std::string                m_sourceTerrainFolder;
  bool                       m_useTerrainMapSpec = false;
  terraingen::TerrainMapSpec m_terrainMapSpec;
  std::string                m_aircraftModelPath;  // Path to aircraft GLTF model
  bool                       m_scatteredObjectsEnabled = true;

  // ---- Aircraft fleet ----------------------------------------------------
  // Each entry carries its own integrated flight state (pos/vel/yaw/yawRate).
  // updateAircraftFleet() never assigns a pose directly: it builds a goal point
  // and steers this state toward it, which is what keeps the motion smooth. The
  // `*Frac` members are normalized so the formation can be resized live from
  // m_fleetSpread without teleporting anybody.
  struct FleetAircraft
  {
    Aircraft   aircraft;
    glm::dvec3 pos{0.0};
    glm::dvec3 vel{0.0};
    glm::vec2  homeFrac{0.0f};          // orbit center offset from the anchor, in units of m_fleetSpread
    float      orbitRadiusFrac = 0.0f;  // orbit radius, in units of m_fleetSpread
    float      cruiseSpeed     = 0.0f;  // m/s along its own orbit
    float      heightOffset    = 0.0f;  // target altitude above ground
    float      phase           = 0.0f;  // desync for the breathing / bob oscillators
    double     orbitAngle      = 0.0;   // integrated, so the radius can change without a jump
    double     yaw             = 0.0;   // degrees
    double     yawRate         = 0.0;   // degrees/s, filtered -> bounded angular acceleration
    // Two cascaded low-pass stages over the terrain height along this aircraft's
    // track. The whole vertical channel is driven off these rather than off the
    // raw heightmap sampler, which is only C0 and staircases the altitude. Two
    // stages rather than one because the climb rate is read off the difference
    // between them: a single stage's derivative is (input - output)/tau, which
    // carries the raw sampler noise at full amplitude. See updateAircraftFleet.
    double groundFilt1 = 0.0;
    double groundFilt2 = 0.0;
  };

  bool                       m_enableAircraftFleet       = false;
  bool                       m_aircraftFleetSearchlights = false;
  uint32_t                   m_aircraftFleetCount        = 16;
  uint32_t                   m_aircraftFleetMax          = 16;
  std::vector<FleetAircraft> m_aircraftFleet;

  // Fleet placement: orbit centers are scattered area-uniformly over a disc of
  // radius m_fleetSpread around an anchor trailing the camera, with orbit radii
  // a large fraction of it, so each aircraft's range cycles near <-> far.
  // Shrinking the spread crowds the frame. m_fleetViewLead biases the anchor
  // along the view; keep it small relative to the spread or the fleet piles
  // into the frustum.
  float m_fleetViewLead = 120.0f;
  float m_fleetSpread   = 1200.0f;

  // ---- Fleet camera (chase / drone / first-person) ------------------------
  bool       m_attachCameraToFleetAircraft = false;
  uint32_t   m_fleetCameraIndex            = 0;
  double     m_fleetCameraBlendT           = 1.0;
  double     m_fleetCameraBlendDuration    = 1.5;
  glm::dvec3 m_fleetCameraBlendFromEye{0.0};
  glm::dvec3 m_fleetCameraBlendFromCenter{0.0};
  glm::dvec3 m_fleetCameraDroneEye{0.0};

  enum class FleetCameraMode
  {
    Chase       = 0,
    Drone       = 1,
    FirstPerson = 2
  };
  FleetCameraMode m_fleetCameraMode = FleetCameraMode::Chase;

  // ---- Startup camera ----------------------------------------------------
  // Applied by finalizePushConstantsAndLightGrid when createScene resets the
  // camera.  Seeded with the authored viewpoint in seedOverridableDefaults so a
  // JSON `camera` section can overwrite it before that init stage runs.
  nvutils::CameraManipulator::Camera m_startupCamera;

  // ---- Camera recording + playback file (mutate via recording() etc.) ----
  CameraRecording m_recording;
  std::string     m_recordingFileName;

  // ---- Visibility-driven update + heat-map -------------------------------
  bool  m_useVisibilityBasedUpdate = true;
  bool  m_terrainInGlobalPartition = false;
  bool  m_cycleTerrain             = false;
  float m_heatMapScaling           = 1.f;

  // ---- Final-resolution overrides (UI dropdown) --------------------------
  bool m_forceFinalResolution = false;
  static inline const std::vector<glm::uvec2> kSupportedForcedResolutions{{1280, 720}, {1920, 1080}, {2560, 1440}, {2880, 1620}, {3840, 2160}};

  glm::uvec2 m_forcedFinalResolution  = kSupportedForcedResolutions[3];
  bool       m_useCustomResolution    = false;
  glm::uvec2 m_customForcedResolution = {1920, 1080};

  // ---- Wall-clock delta exposed to UI / video capture --------------------
  double m_deltaTimeMs = 0.0;
  // When > 0, overrides the wall-clock delta time with a fixed value (in ms).
  // Used during video capture so that animation advances at exactly the
  // output framerate.
  double m_fixedDeltaTimeMs = 0.0;
  // Fixed step used outside video capture, 0 for the wall clock (benchmark mode sets it).
  double m_pinnedDeltaTimeMs = 0.0;
  // m_fixedDeltaTimeMs when set, else this frame's wall-clock delta in ms.
  double liveDeltaTimeMs() const;

  // ---- LOD / animation toggles ------------------------------------------
  bool  m_freezeLod = false;
  bool  m_animate   = true;
  float m_exposure  = .1f;
  // Eye-adaptation rate per frame (not per second). 0 freezes adaptation at the
  // frame-0 exposure; pin rendering.exposure too for reproducible A/B captures.
  float m_visualAdaptationSpeed = 1.f;

  // ---- HDR compositing settings -- can be enabled independently of
  //      display HDR. When enabled on an SDR display, highlights >1.0 clip
  //      on-screen but captured images/video retain the full HDR range.
  //      Cross-module read goes through hdrCompositingSnapshot(). ---------
  bool  m_hdrCompositing  = false;    // User-togglable HDR compositing mode
  bool  m_hdrDisplay      = false;    // True when the swapchain is actually HDR
  bool  m_hdrLinearOutput = false;    // True when the swapchain uses linear scRGB (no sRGB OETF)
  float m_hdrPaperWhite   = app_common::kDefaultHdrPaperWhiteNits;  // SDR reference white in nits
  float m_hdrPeakNits     = app_common::kDefaultHdrPeakNits;        // Display peak brightness in nits

  // ---- Live JSON config (settings persistence) --------------------------
  std::shared_ptr<appconfig::Config> m_config;

  // ---- Tone mapping / color grading -------------------------------------
  uint32_t m_tmCurve       = TM_CURVE_UCHIMURA;
  float    m_tmExposure    = 0.35f;
  float    m_tmTemperature = 6500.0f;
  float    m_tmTint        = 0.0f;
  float    m_tmSaturation  = 0.82f;
  float    m_tmVibrance    = 0.0f;
  float    m_tmShadows     = -0.03f;
  float    m_tmMidtones    = 0.0f;
  float    m_tmHighlights  = -0.08f;
  float    m_tmCoolR       = 0.99f;
  float    m_tmCoolG       = 1.0f;
  float    m_tmCoolB       = 1.02f;
  float    m_tmWarmR       = 1.02f;
  float    m_tmWarmG       = 1.0f;
  float    m_tmWarmB       = 0.98f;
  float    m_tmBalance     = 0.0f;
  float    m_tmWhitePoint  = 6.0f;
  // Uchimura parameters
  float m_tmUchiP = 1.0f;   // Max brightness
  float m_tmUchiA = 1.0f;   // Contrast
  float m_tmUchiM = 0.22f;  // Linear section start
  float m_tmUchiL = 0.4f;   // Linear section length
  float m_tmUchiC = 1.2f;   // Black tightness
  float m_tmUchiB = 0.0f;   // Black offset

  // Band-limited local contrast around a luminance pivot (applyBandContrast in
  // shaders/postprocess/compositing.comp.hlsl): widens the tonal range of the
  // band without shifting the overall mean.
  float m_tmBandContrast = 0.6f;
  float m_tmBandPivot    = 0.118f;
  float m_tmBandWidth    = 0.12f;

  // ---- Bloom -------------------------------------------------------------
  float m_bloomIntensity = 0.003f;  // Bloom strength (0 = off)
  float m_bloomThreshold = 1.5f;    // Luminance threshold for bloom (typical 1.0-2.5)
  float m_bloomRadius = 32.0f;  // Bloom blur radius in pixels; renders clamped to 19.2-72 (fillCompositingShaderData)
  // Caps one pixel's bloom contribution so near-point sources (stars) can't
  // bloom into blobs while large bright sources still do. 0 = no cap.
  float m_bloomMaxLuminance = 4.0f;

  // ---- Local adaptive grading -------------------------------------------
  bool  m_localTonemappingEnabled = true;
  float m_localAdaptStrength      = 0.5f;  // 0 = global-only, 1 = fully local
  float m_localAdaptRadiusLog2    = 8.0f;  // 8 = 256 full-resolution pixels

  // ---- Volumetric fog ----------------------------------------------------
  // Near plane of the froxel slices and of the compositing fog blur.
  static constexpr float kFogNearPlane = 0.1f;

  bool m_fogEnabled = false;  // Master toggle for volumetric fog
  // Wind-speed false-color overlay, drawn by the fog march/apply passes from
  // FroxelConfig::windSpeedOverlay; the froxel volume itself does not run for it.
  bool m_windSpeedOverlay = false;
  // One multiplier over every density below (global, height and dust), so fog
  // can be dialed up or down without rebalancing four sliders that interact.
  float m_fogStrength = 1.0f;
  // Default chosen to be visible: against the 0..0.1 slider, anything much
  // lower sits at a fraction of a percent of the range, and enabling fog
  // looks like it does nothing.
  float m_fogDensity       = 0.004f;    // Global fog density (0 = no fog)
  float m_fogScattering    = 0.8f;      // Scattering coefficient (how much light scatters)
  float m_fogAbsorption    = 0.2f;      // Absorption coefficient (how much light is absorbed)
  float m_fogAnisotropy    = 0.3f;      // Henyey-Greenstein phase parameter (-1 to 1, 0 = isotropic)
  float m_fogMaxDistance   = 20000.0f;  // Maximum fog distance
  float m_heightFogDensity = 0.01f;     // Height-based fog density
  float m_heightFogFalloff = 50.0f;     // Height fog falloff distance
  float m_heightFogOffset  = 0.0f;      // Height fog base offset
  float m_maxFogHeight     = 200.0f;    // Fog height scale (density at 5% at this height)
  float m_fogNoiseScale    = 0.02f;     // Noise scale for fog variation
  float m_fogNoiseStrength = 1.0f;      // Noise strength (0 = uniform fog)
  float m_fogTemporalBlend = 0.9f;      // Froxel transmittance history weight (0-1)
  float m_fogBlur          = 0.5f;      // Fog/cloud visibility blur strength
  // Weight of last frame's reprojected fog veil in the fog march (0 = off). The
  // march is Monte Carlo; this is what makes dense fog / dust temporally stable.
  float m_fogVeilStability = 0.92f;

  // ---- Wind-driven dust --------------------------------------------------
  float   m_dustDensity          = 0.0005f;  // Dust density when windy (0 = no dust)
  float   m_dustHeight           = 8.0f;     // Maximum height for dust (meters above ground)
  int32_t m_primaryRaymarchSteps = 32;       // Minimum fog march steps per primary ray (at most 96 are used)

  // ---- Fog/dust material colors ------------------------------------------
  glm::vec3 m_fogColor  = glm::vec3(0.9f, 0.9f, 0.95f);    // Light gray-blue for mist/fog
  glm::vec3 m_dustColor = glm::vec3(0.20f, 0.15f, 0.13f);  // Dark warm soil; avoids white HDR plumes

  // ---- Froxel grid parameters --------------------------------------------
  int32_t m_froxelTileSize = 30;  // Froxel tile size in pixels (N = NxN pixels per froxel)
  int32_t m_froxelSlices   = 64;  // Number of depth slices in froxel grid (more = finer depth resolution)
  // Ranges shared by the UI sliders and the config loader.
  static constexpr int32_t kFroxelTileSizeMin = 1;
  static constexpr int32_t kFroxelTileSizeMax = 64;
  static constexpr int32_t kFroxelSlicesMin   = 16;
  static constexpr int32_t kFroxelSlicesMax   = FROXEL_DEPTH_SLICES;

  // ---- LOD distance + per-frame forest instance-write info ---------------
  float                         m_lodSwitchDistanceFactor = 1.f;
  ForestDx12::InstanceWriteInfo m_forestInstanceWriteInfo = {};

  // ---- Terrain extent override + linear-upscaling parameters -------------
  glm::vec2 m_terrainSizeOverride   = {-1.f, -1.f};
  bool      m_useLinearUpscaling    = false;
  float     m_linearUpscalingFactor = 1.f;
  static constexpr float kLinearUpscalingFactorMin = 0.1f;

  // ---- Per-render-frame counter (incremented by finalizeFrame) -----------
  size_t m_frameNbr = 0;

  // ===================================================================
  // Public capacity constants + spell-light list -----------------------
  // ===================================================================
  static constexpr uint32_t kMaxDynamicLights = 32;

  // How many hand-placed torches are kept. They are never filtered, so the
  // list needs its own bound; past this the oldest is dropped.
  static constexpr size_t kMaxPlacedLights = 32;

  // Dynamic lights with animation. Mutated by spell / flashlight code on
  // the renderer side; also surfaced read-only by the light-debug UI.
  struct AnimatedLight
  {
    light_shaderio::LightRenderData light;
    glm::vec3                       velocity;
    float                           lifetime;  // Remaining time in seconds
    float                           maxLifetime;
    bool                            canExplode{true};   // Only main spells explode, not shrapnel
    uint32_t                        spellId{0};         // Main spells: cast serial (the audio's rush voices)
    float                           originalIntensity;  // Store original intensity for smooth fading
    float                           originalRadius;     // Store original radius for smooth fading
    // Visible sphere size at spawn. Distinct from originalRadius, which is the
    // light's influence radius: fading only that would dim the surroundings but
    // leave the drawn sphere at full size, so a dying light would blink out
    // instead of shrinking away.
    float originalSphereSize{0.5f};
    // Position before the latest physics step, for the motion vectors; a light
    // spawned since then has none and reports no motion.
    glm::vec3 previousPosition{0.0f};
    bool      hasPreviousPosition{false};
  };
  std::vector<AnimatedLight> m_animatedLights;
  uint32_t                   m_spellSerial = 0;  // last AnimatedLight::spellId

  // ===================================================================
  // Private state -- per-frame scratch, render-loop guards, internals.
  // Members below are NOT part of the public surface.
  // ===================================================================
private:
  // ---- Loader sub-progress ------------------------------------------------
  // Fraction of the running InitStage, written by the loader thread and read by
  // the splash on the main thread. Only kScene publishes intermediate values.
  std::atomic<float> m_loaderSubProgress{0.0f};

  // Written by the InitStage bodies only.
  void setLoaderSubProgress(float fraction)
  {
    m_loaderSubProgress.store(std::clamp(fraction, 0.0f, 1.0f), std::memory_order_relaxed);
  }

  // ---- One-shot command list (set up by the kAlloc stage, torn down in destroyResources)
  // Allocator + list behind createTempCmdList / submitAndWaitTempCmdList.
  dx12::CommandContext m_tempCmd{};

  // debugTlasInstances() state.
  dx12::Buffer m_debugTlasReadback;
  uint32_t     m_debugTlasReadbackFrame{~0u};

  // ---- Uploader / sampler pool / shader compiler -------------------------
  nvdx12::AsyncUploader m_uploader{};
  dx12::SamplerPool     m_samplerPool{};
  uint32_t              m_defaultSamplerSlot{dx12::kInvalidSlot};  // linear / repeat default, slot 0
  dx12::ShaderCompiler  m_shaderCompiler{};

  // ---- User-facing configuration knobs storage. The UI mutates these via
  //      Renderer::settings(). See renderer_settings.hpp for the full set.
  RendererSettings m_settings;

  // ---- Light-animation freeze state. Mutated only by the renderer itself.
  bool  m_previousEnableLightAnimation{false};  // For detecting animation toggle
  float m_frozenTime{0.0f};                     // Time when animation was disabled (for freezing state)
  float m_animationTimeOffset{0.0f};            // Time offset so animation continues from frozen point

  // ---- Light containers (compact 32-byte shader-side records + metadata).
  // Light categories, and which switch owns each:
  //
  //   m_staticLights   GENERATED scenery -- the thousands of scattered torches,
  //                    magic stones and fireflies. The ONLY category "Local
  //                    Lights" and the per-type toggles turn off.
  //   m_placedLights   torches the player put down by hand. Always on.
  //   m_dynamicLights  spells in flight, flashlight, searchlights. Always on.
  //
  // Every category that is on lights fog and surfaces alike. Do not add a
  // switch that lights one but not the other -- see the note on
  // LIGHTING_FLAG_ENABLE_LIGHTS in traceRays().
  std::vector<light_shaderio::LightRenderData> m_staticLights;         // Static terrain lights (compact 32 bytes)
  std::vector<light_shaderio::LightRenderData> m_dynamicLights;        // Dynamic spell lights (compact 32 bytes)
  std::vector<light_shaderio::LightMetadata>   m_dynamicLightMetadata;  // ...their previous positions (motion vectors)
  std::vector<light_shaderio::LightMetadata>   m_staticLightMetadata;  // Animation/physics metadata for static lights
  std::vector<light_shaderio::LightRenderData> m_placedLights;         // Hand-placed torches; never filtered
  std::vector<light_shaderio::LightMetadata>   m_placedLightMetadata;  // ...and their animation metadata

  // m_scene.lights is laid out as [static prefix | dynamic tail]. The prefix
  // (filtered m_staticLights, then m_placedLights) is rebuilt by
  // updateFlashlight() only when its signature changes -- the per-type
  // toggles plus a version bumped by every mutation of those two vectors --
  // which also flags it for a full GPU upload in uploadAndCountLights(). The
  // tail is rebuilt and re-sent every frame; dynamic lights carry default
  // metadata since the CPU positions them.
  uint64_t m_staticLightSetVersion = 0;
  uint64_t m_lightPrefixSignature  = ~0ull;  // Inputs of the prefix currently in m_scene.lights.
  uint32_t m_lightPrefixCount      = 0;
  // Light animation clock of the previous frame (light motion vectors).
  float m_previousLightAnimationTime    = 0.0f;
  bool  m_hasPreviousLightAnimationTime = false;
  // Flashlight-like lights at this frame and the previous one, for their motion
  // vectors: slot 0 is the player's flashlight, slot 1 + i fleet searchlight i.
  struct FlashlightTrack
  {
    glm::vec3 previous{0.0f};
    glm::vec3 current{0.0f};
    bool      previousValid = false;
    bool      currentValid  = false;
  };
  std::vector<FlashlightTrack> m_flashlightTracks;
  bool     m_lightPrefixDirty      = true;  // Prefix changed since the last full GPU upload.
  // Light slots kept free beyond the prefix on every full upload, so the tail
  // (at most kMaxDynamicLights spells plus flashlight and searchlights) fits
  // without reallocating.
  static constexpr uint32_t kDynamicLightReserve = 256;

  // ---- Capacity caches / scratch -----------------------------------------
  uint32_t     m_maxInstancesPerZone = 0;
  dx12::Buffer m_bFrameInfo;

  // ---- RT heap binding buffers ------------------------------------------
  // m_rtBindingsBuffer holds a single render_shaderio::RtBindings struct
  // that ferries every RT buffer address, image/sampler
  // heap slot, and TLAS handle through PushConstant::rtBindings.
  // m_rtBindlessTextureSlotsBuffer holds
  // an array of BindlessTextureSlot{imageSlot, samplerSlot} so RT
  // shaders can reconstruct a sampled texture + sampler pair from a texture
  // index.
  //
  // Both buffers live in the upload heap and stay mapped: writes from
  // populateRtBindings() are visible to the GPU on the next submission
  // without a cmdUpdateBuffer round-trip.  The bindings buffer is allocated
  // in createGpuBuffers(), the slot buffer in createScene()
  // (allocateRtBindlessTextureSlotsBuffer); both are destroyed in
  // destroyResources().
  dx12::Buffer m_rtBindingsBuffer{};
  dx12::Buffer m_rtBindlessTextureSlotsBuffer{};

  // ---- Render-loop guards ------------------------------------------------
  bool m_pickQuerySubmitted = false;

  // ---- Profiler GPU timeline (host-side timer state) ---------------------
  dx12::ProfilerGpuTimer m_profilerGpu{};

  // ---- Sub-systems with private internals --------------------------------
  // Lights / scattered-object loaders / shared scene GPU buffer / noise
  // texture: held by value but only ever poked by Renderer methods, so
  // they live in private state.
  LightsDx12             m_lightsDx12;
  ScatteredObjectsLoader m_scatteredLoader;
  SceneDx12              m_scene;
  NoiseTexture           m_noiseTexture;

  // ---- Froxel volumetrics internals --------------------------------------
  froxel_shaderio::FroxelConfig     m_froxelConfig{};
  dx12::Buffer                      m_froxelConfigBuffer;
  dx12::Image                       m_froxelDataImage;
  dx12::Image                       m_froxelDataImagePrev;
  dx12::ComPtr<ID3D12PipelineState> m_froxelPipeline;
  // Set when the grid images could not be allocated; stops a retry every frame
  // until deinitFroxelVolumetrics() (resize or froxel slider change) clears it.
  bool m_froxelGridAllocFailed{false};
  // False from a (re)allocation until the first dispatch has filled the
  // previous volume: both volumes start undefined, so that dispatch blends no
  // history.
  bool m_froxelHistoryValid{false};
  // Froxel volumetrics runs on the global root signature: bindings are heap
  // slots + buffer addresses carried in push data. The ping-pong pair is
  // transitioned each frame (UNORDERED_ACCESS for the write target,
  // SHADER_RESOURCE for the sampled previous frame).
  //
  // Heap slots owned by initFroxelVolumetrics (released in
  // deinitFroxelVolumetrics).  Re-acquired on every (re)init.
  dx12::ImageSlot m_froxelDataImageSlot;                    // storage image rgba16f 3D (RW) — owned by froxel compute
  uint32_t m_froxelDataCurrentTexSlot{dx12::kInvalidSlot};  // sampled image rgba16f 3D over the same resource as m_froxelDataImage
  uint32_t m_froxelDataPrevTexSlot{dx12::kInvalidSlot};  // sampled image rgba16f 3D
  uint32_t m_froxelDataSamplerSlot{dx12::kInvalidSlot};  // CLAMP linear sampler shared by both temporal froxel sample paths (current + prev)

  // ---- Previous-frame camera state for FrameInfo::cameraToPrevClip --------
  // Last frame's view matrix; identity until the first frame.
  glm::dmat4 m_prevViewMatrix = glm::identity<glm::dmat4>();

  // ---- Player wake wind emitter (runWindSimulation) ----------------------
  // WindDx12 emitter id of the on-foot wake, -1 while none is registered, and
  // the eye position it was last stepped from. Both are reset with m_windDx12 in
  // destroyResources.
  int        m_playerWakeEmitterId = -1;
  glm::dvec3 m_playerWakeLastEye{0.0, 0.0, 0.0};

  // ---- Readback (device side; host-visible side is m_readbackHost) -------
  dx12::Buffer m_readbackDevice;

  // ---- Terrain create info (consumed during createScene) -----------------
  terraingen::TerrainCreateInfo m_terrainInfo = {};

  // ---- Active aircraft for rendering. setActiveAircraft() is the
  //      public mutator. ---------------------------------------------------
  const Aircraft* m_activeAircraft  = nullptr;
  bool            m_aircraftEnabled = false;

  // ---- Fleet AI bookkeeping (drives updateAircraftFleet) -----------------
  double m_aircraftFleetTime        = 0.0;
  bool   m_aircraftFleetInitialized = false;

  // World-space XZ point the whole formation orbits; lags the camera by a few
  // seconds so turning the view sweeps the fleet across the sky instead of
  // dragging it. Re-seeded (along with every aircraft) whenever the fleet is
  // switched on, so enabling it never makes them fly in from the last spot.
  glm::dvec2 m_fleetAnchor{0.0};
  bool       m_fleetNeedsSeed = true;
  // Fleet size of the last update; members above it are re-seeded when the
  // count grows.
  uint32_t m_fleetActiveCount = 0;

  // Packed (aircraftSearchlights, fleetSearchlights, dynamicLights, totalLights)
  // from the last updateFlashlight(); the census line is only logged when this
  // changes. See the tail of updateFlashlight().
  uint64_t m_lightCensusSignature = ~0ull;

  // ---- Touched-partition reduction buffers (PTLAS path) ------------------
  dx12::Buffer m_touchedPartitionsWritten;
  dx12::Buffer m_touchedPartitionsUpdated;

  // ---- Animation clock + cached view matrix ------------------------------
  double     m_animationClockMs = 0.0;  // freezes on pause; advanced by the fixed delta during capture
  glm::dmat4 m_lastCameraMatrix = glm::dmat4(1);

  // ---- Per-frame uploaded FrameInfo (kept private; UI doesn't read it) ---
  render_shaderio::FrameInfo m_finfo = {};

  // ---- Private methods (froxel pipeline lifecycle) -----------------------
  void initFroxelVolumetrics();
  void deinitFroxelVolumetrics(bool keepPipeline = false);
  void updateFroxelConfig();
  void dispatchFroxelVolumetrics(dx12::CommandList cmd);
  bool buildFroxelPipeline();
  // Whether fog/dust contributes extinction, i.e. whether compositing samples
  // the froxel volume (fogBlurHasFroxel) and the volume is worth computing.
  [[nodiscard]] bool froxelVolumeHasExtinction() const
  {
    return m_fogEnabled && m_fogStrength > 0.0f && (m_fogDensity > 0.0f || m_heightFogDensity > 0.0f || m_dustDensity > 0.0f);
  }
};
