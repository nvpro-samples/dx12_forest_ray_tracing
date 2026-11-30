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

#pragma once

// Streamline (DLSS-G / Frame Generation + Reflex + PCL) integration on D3D12.
//
// Strict separation from `upscale_dlss.{cpp,hpp}`:
//   - This file owns Streamline (sl.interposer.dll, sl.dlss_g.dll, etc.)
//     and uses the SL API for DLSS-G, Reflex, and PCL markers.
//   - upscale_dlss.{cpp,hpp} owns DLSS-RR via raw NGX.
// Both can be live in the same process. When SL is loaded its interposer
// wraps the NGX entry points, which forces a strict shutdown order:
// release NGX features first, then slShutdown(), only then the app's own
// NgxContext::deinit. Skipping or reordering steps leaves dangling NGX
// handles or strands the interposer with hooked thunks still in flight.
//
// Manual hooking (sl::PreferenceFlags::eUseManualHooking): the application
// keeps linking d3d12.lib / dxgi.lib, loads sl.interposer.dll dynamically,
// creates its native device, and hands it to SL with slSetD3DDevice.  The
// DXGI factory is upgraded with slUpgradeInterface, so the swap chain created
// from it is an SL proxy through which DLSS-G interposes Present; every other
// call goes to the native interfaces.
//
// Build configurations: `USE_STREAMLINE_FG` selects between the real
// integration and a no-op stub (below) so builds without FG can include
// this header verbatim without dragging in sl_*.h.
//
// Public surface highlights:
//   - init / deinit, and upgradeInterface for the DXGI factory proxy. D3D12 has nothing to satisfy at device creation time; the
//     DLSS-G OS / driver minimums are reported by refreshSupportDiagnostics.
//   - setConstants(...) once per frame BEFORE evaluateFrameGeneration.
//   - evaluateFrameGeneration sets the sl::ResourceTag set for DLSS-G; the
//     actual frame interpolation runs on SL's intercepted Present path.
//   - markReflex* are PCL latency markers; SL uses them to compute the
//     reflex cadence and to align FG with present timing.

#include <cstdint>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "dx12/dx12_common.hpp"
#include "project_identity.hpp"

#ifdef USE_STREAMLINE_FG

#include <sl.h>
#include <sl_consts.h>
#include <sl_core_types.h>
#include <sl_helpers.h>
#include <sl_dlss_g.h>
#include <sl_reflex.h>

class StreamlineIntegration
{
public:
  struct InitInfo
  {
    ID3D12Device* device        = nullptr;  // native device; slSetD3DDevice receives it
    IDXGIAdapter* adapter       = nullptr;  // adapter the device runs on (support probe, diagnostics)
    uint32_t      applicationId = 0;
    const char*   projectId     = project_identity::kProjectId;
    const char*   engineVersion = project_identity::kEngineVersion;
  };

  struct ConstantsInfo
  {
    glm::mat4 view;
    glm::mat4 proj;
    glm::mat4 prevView;
    glm::mat4 prevProj;
    glm::vec2 jitter{};
    bool      reset                      = false;
    float     nearPlane                  = 0.1f;
    float     farPlane                   = 10000.0f;
    float     fovYRadians                = 1.0f;
    float     aspectRatio                = 1.0f;
    bool      depthInverted              = false;
    bool      motionVectorsIncludeCamera = true;
    bool      motionVectorsJittered      = false;
    // MV-buffer dimensions in pixels. Used to compute sl::Constants::mvecScale
    // when MVs are stored in render-resolution pixel units (the convention
    // used by this app's RT shaders). 0 = leave mvecScale = (1,1).
    uint32_t motionVectorsWidth  = 0;
    uint32_t motionVectorsHeight = 0;
  };

  // One tagged input. `state` is the legacy D3D12_RESOURCE_STATES SL expects
  // even under enhanced barriers: UNORDERED_ACCESS layout ->
  // D3D12_RESOURCE_STATE_UNORDERED_ACCESS, SHADER_RESOURCE ->
  // NON_PIXEL_SHADER_RESOURCE, PRESENT -> PRESENT.
  struct TaggedResource
  {
    ID3D12Resource*       resource = nullptr;
    DXGI_FORMAT           format   = DXGI_FORMAT_UNKNOWN;
    glm::uvec2            extent{};
    D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
  };

  struct EvaluateInfo
  {
    dx12::CommandList cmd        = nullptr;
    uint32_t          frameIndex = 0;

    // Pre-UI, final scene color that FG should interpolate.
    TaggedResource hudlessColor{};

    // Optional but recommended inputs.
    TaggedResource depth{};
    TaggedResource motionVectors{};

    // Swapchain back buffer being presented.
    TaggedResource backbuffer{};

    // Backbuffer subrect (swapchain pixels, x / y / width / height) for
    // DLSS-G "Final Color Subrect" mode. SL runs FG inside this rect;
    // outside, it copies the backbuffer verbatim onto each generated frame
    // so ImGui panels can never warp. width==0 -> no subrect, SL runs FG
    // over the whole backbuffer. The marshaling into sl::Extent must
    // respect its { top, left, width, height } field order.
    glm::ivec4 sceneRect{};
  };

  struct FrameGenerationState
  {
    bool     valid                      = false;
    uint32_t statusMask                 = 0;
    uint32_t numFramesActuallyPresented = 1;
    uint32_t numFramesToGenerateMax     = 1;
    uint64_t estimatedVRAMUsageInBytes  = 0;
    bool     vsyncSupportAvailable      = false;
  };

  struct SupportDiagnostics
  {
    bool     valid                = false;
    int32_t  fgSupportResult      = 0;
    bool     requirementsValid    = false;
    uint32_t requirementFlags     = 0;
    uint32_t osDetectedMajor      = 0;
    uint32_t osDetectedMinor      = 0;
    uint32_t osDetectedBuild      = 0;
    uint32_t osRequiredMajor      = 0;
    uint32_t osRequiredMinor      = 0;
    uint32_t osRequiredBuild      = 0;
    uint32_t driverDetectedMajor  = 0;
    uint32_t driverDetectedMinor  = 0;
    uint32_t driverDetectedBuild  = 0;
    uint32_t driverRequiredMajor  = 0;
    uint32_t driverRequiredMinor  = 0;
    uint32_t driverRequiredBuild  = 0;
    bool     hybridGraphicsLikely = false;
  };

  // slInit (manual hooking, RenderAPI::eD3D12) + slSetD3DDevice, then the
  // feature probe. Call after the native device exists and before the
  // swap chain is created, so upgradeInterface can wrap the factory.
  [[nodiscard]] bool init(const InitInfo& info);
  void               deinit();

  // slUpgradeInterface: replaces `*baseInterface` (IDXGIFactory*,
  // ID3D12Device* or IDXGISwapChain*) by its Streamline proxy. The swap chain
  // must be created from the proxy factory and presented through the proxy
  // swap chain. The application upgrades only the factory. Returns false and
  // leaves the pointer untouched when SL is not loaded.
  bool upgradeInterface(IUnknown** baseInterface);

  bool     isInitialized() const { return m_initialized; }
  bool     isFrameGenerationSupported() const { return m_fgSupported; }
  bool     isFrameGenerationEnabled() const { return m_fgEnabled; }
  void     setFrameGenerationEnabled(bool enabled);
  uint32_t getNumFramesToGenerate() const { return m_dlssgOptions.numFramesToGenerate; }
  void     setNumFramesToGenerate(uint32_t numFramesToGenerate);

  sl::DLSSGQueueParallelismMode getQueueParallelismMode() const { return m_dlssgOptions.queueParallelismMode; }
  void                          setQueueParallelismMode(sl::DLSSGQueueParallelismMode mode);

  bool     getFlagRetainResourcesWhenOff() const;
  void     setFlagRetainResourcesWhenOff(bool enabled);
  bool     getFlagRequestVRAMEstimate() const;
  void     setFlagRequestVRAMEstimate(bool enabled);
  bool     getFlagShowOnlyInterpolatedFrame() const;
  void     setFlagShowOnlyInterpolatedFrame(bool enabled);
  bool     getFlagFullscreenMenuDetection() const;
  void     setFlagFullscreenMenuDetection(bool enabled);
  bool     getFlagDynamicResolutionEnabled() const;
  void     setFlagDynamicResolutionEnabled(bool enabled);
  uint32_t getDynamicResolutionWidth() const { return m_dlssgOptions.dynamicResWidth; }
  uint32_t getDynamicResolutionHeight() const { return m_dlssgOptions.dynamicResHeight; }
  void     setDynamicResolutionSize(uint32_t width, uint32_t height);

  bool                        isReflexAvailable() const { return m_reflexAvailable; }
  sl::ReflexMode              getReflexMode() const { return m_reflexOptions.mode; }
  void                        setReflexMode(sl::ReflexMode mode);
  uint32_t                    getReflexFrameLimitUs() const { return m_reflexOptions.frameLimitUs; }
  void                        setReflexFrameLimitUs(uint32_t frameLimitUs);
  const FrameGenerationState& getFrameGenerationState() const { return m_fgState; }
  const SupportDiagnostics&   getSupportDiagnostics() const { return m_supportDiagnostics; }
  bool                        isHardwareSchedulingKnown() const { return m_hagsKnown; }
  bool                        isHardwareSchedulingEnabled() const { return m_hagsEnabled; }
  bool                        isHybridGraphicsLikely() const { return m_supportDiagnostics.hybridGraphicsLikely; }
  void                        refreshFrameGenerationState();
  void                        refreshSupportDiagnostics();
  void                        markReflexRenderSubmitStart(uint32_t frameIndex);
  void                        markReflexRenderSubmitEnd(uint32_t frameIndex);
  void                        markReflexPresentStart(uint32_t frameIndex);
  void                        markReflexPresentEnd(uint32_t frameIndex);

  void setConstants(const ConstantsInfo& info, uint32_t frameIndex);
  void evaluateFrameGeneration(const EvaluateInfo& info);

private:
  void                applyDlssgOptions();
  void                setPclMarker(sl::PCLMarker marker, uint32_t frameIndex);
  sl::FrameToken*     getOrCreateFrameToken(uint32_t frameIndex);
  static bool         hasFlag(sl::DLSSGFlags flags, sl::DLSSGFlags flag);
  static void         setFlag(sl::DLSSGFlags& flags, sl::DLSSGFlags flag, bool enabled);
  static sl::float4x4 toSlMatrix(const glm::mat4& m);
  static sl::Resource makeD3D12Resource(const TaggedResource& resource);

  // -- init() phase helpers --------------------------------------------------
  // One helper per phase of the SL bring-up sequence. The order in init() is
  // load-bearing: phase 1 populates the entry-point pointers phase 4 consumes,
  // phase 4 hands SL the device before phase 5 probes feature support, etc.
  bool loadSlInterposerAndCoreEntryPoints();
  void buildSlPreferences(const InitInfo& info, sl::Preferences& pref) const;
  void logD3D12AndPlatformDiagnostics(const InitInfo& info);
  bool initSlD3D12Hookup(const InitInfo& info, const sl::Preferences& pref);
  void probeSlFeatureSupport(const InitInfo& info);
  void resolvePerFeatureFunctionsAndApplyDefaults();

  bool m_initialized     = false;
  bool m_fgSupported     = false;
  bool m_fgEnabled       = false;
  bool m_reflexAvailable = false;

  sl::ViewportHandle   m_viewport{0};
  sl::DLSSGOptions     m_dlssgOptions{};
  sl::ReflexOptions    m_reflexOptions{};
  FrameGenerationState m_fgState{};
  SupportDiagnostics   m_supportDiagnostics{};
  bool                 m_hagsKnown                   = false;
  bool                 m_hagsEnabled                 = false;
  bool                 m_loggedRequirementsOnce      = false;
  bool                 m_hasCachedFrameToken         = false;
  uint32_t             m_cachedFrameTokenIndex       = 0;
  sl::FrameToken*      m_cachedFrameToken            = nullptr;
  uint32_t             m_fgDiagCounter               = 0;  // paces the telemetry windows of refreshFrameGenerationState
  static constexpr uint32_t kVramEstimateInterval = 60;  // state queries per VRAM estimate (see refreshFrameGenerationState)
  uint32_t             m_vramEstimateCountdown       = 0;
  uint64_t             m_lastVramEstimateBytes       = 0;
  uint32_t             m_diagWindowSetConstants      = 0;
  uint32_t             m_diagWindowSetTag            = 0;
  uint32_t             m_diagWindowRenderSubmitStart = 0;
  uint32_t             m_diagWindowRenderSubmitEnd   = 0;
  uint32_t             m_diagWindowPresentStart      = 0;
  uint32_t             m_diagWindowPresentEnd        = 0;
  uint32_t             m_diagWindowTokenRequests     = 0;
  uint32_t             m_diagWindowTokenReused       = 0;
  uint32_t             m_diagWindowTokenNew          = 0;
  uint32_t             m_diagWindowTokenFailed       = 0;
  // Per-frame failures logged once until the call succeeds again.
  bool                 m_setConstantsFailing          = false;
  bool                 m_clearTagsFailing             = false;
  bool                 m_setTagFailing                = false;
  uint64_t             m_diagWindowPresentedRawTotal  = 0;
  uint32_t             m_diagWindowStateCalls         = 0;
  uint32_t             m_upgradedInterfaces           = 0;  // since init
  uint32_t             m_fgPassThroughWindows         = 0;
  bool                 m_loggedFgPassThroughWarning   = false;

  void*                          m_slModule                 = nullptr;
  PFun_slInit*                   m_slInit                   = nullptr;
  PFun_slShutdown*               m_slShutdown               = nullptr;
  PFun_slIsFeatureSupported*     m_slIsFeatureSupported     = nullptr;
  PFun_slSetD3DDevice*           m_slSetD3DDevice           = nullptr;
  PFun_slUpgradeInterface*       m_slUpgradeInterface       = nullptr;
  PFun_slSetConstants*           m_slSetConstants           = nullptr;
  PFun_slSetTagForFrame*         m_slSetTagForFrame         = nullptr;
  PFun_slGetNewFrameToken*       m_slGetNewFrameToken       = nullptr;
  PFun_slGetFeatureRequirements* m_slGetFeatureRequirements = nullptr;
  PFun_slGetFeatureFunction*     m_slGetFeatureFunction     = nullptr;
  PFun_slDLSSGSetOptions*        m_slDLSSGSetOptions        = nullptr;
  PFun_slDLSSGGetState*          m_slDLSSGGetState          = nullptr;
  PFun_slReflexSetOptions*       m_slReflexSetOptions       = nullptr;
  PFun_slPCLSetMarker*           m_slPCLSetMarker           = nullptr;
};

#else

// Builds without USE_STREAMLINE_FG: a no-op stub with the same shape as the
// real class so call sites compile unchanged. init() returns false and
// every other method is a no-op, so toggling FG in the UI is harmless.
//
// The sl:: enums exposed on the API surface are reproduced here with the
// values of `sl_dlss_g.h` / `sl_reflex.h`; if upstream reorders them this
// header has to follow.
namespace sl {
enum class DLSSGQueueParallelismMode : uint32_t
{
  eBlockPresentingClientQueue = 0,
  eBlockNoClientQueues        = 1,
};
enum class ReflexMode : uint32_t
{
  eOff                 = 0,
  eLowLatency          = 1,
  eLowLatencyWithBoost = 2,
};
}  // namespace sl

class StreamlineIntegration
{
public:
  struct InitInfo
  {
    ID3D12Device* device        = nullptr;
    IDXGIAdapter* adapter       = nullptr;
    uint32_t      applicationId = 0;
    const char*   projectId     = project_identity::kProjectId;
    const char*   engineVersion = project_identity::kEngineVersion;
  };

  struct ConstantsInfo
  {
    glm::mat4 view;
    glm::mat4 proj;
    glm::mat4 prevView;
    glm::mat4 prevProj;
    glm::vec2 jitter{};
    bool      reset                      = false;
    float     nearPlane                  = 0.1f;
    float     farPlane                   = 10000.0f;
    float     fovYRadians                = 1.0f;
    float     aspectRatio                = 1.0f;
    bool      depthInverted              = false;
    bool      motionVectorsIncludeCamera = true;
    bool      motionVectorsJittered      = false;
    uint32_t  motionVectorsWidth         = 0;
    uint32_t  motionVectorsHeight        = 0;
  };

  struct TaggedResource
  {
    ID3D12Resource*       resource = nullptr;
    DXGI_FORMAT           format   = DXGI_FORMAT_UNKNOWN;
    glm::uvec2            extent{};
    D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
  };

  struct EvaluateInfo
  {
    dx12::CommandList cmd        = nullptr;
    uint32_t          frameIndex = 0;
    TaggedResource    hudlessColor{};
    TaggedResource    depth{};
    TaggedResource    motionVectors{};
    TaggedResource    backbuffer{};
    glm::ivec4        sceneRect{};
  };

  struct FrameGenerationState
  {
    bool     valid                      = false;
    uint32_t statusMask                 = 0;
    uint32_t numFramesActuallyPresented = 1;
    uint32_t numFramesToGenerateMax     = 1;
    uint64_t estimatedVRAMUsageInBytes  = 0;
    bool     vsyncSupportAvailable      = false;
  };

  struct SupportDiagnostics
  {
    bool     valid                = false;
    int32_t  fgSupportResult      = 0;
    bool     requirementsValid    = false;
    uint32_t requirementFlags     = 0;
    uint32_t osDetectedMajor      = 0;
    uint32_t osDetectedMinor      = 0;
    uint32_t osDetectedBuild      = 0;
    uint32_t osRequiredMajor      = 0;
    uint32_t osRequiredMinor      = 0;
    uint32_t osRequiredBuild      = 0;
    uint32_t driverDetectedMajor  = 0;
    uint32_t driverDetectedMinor  = 0;
    uint32_t driverDetectedBuild  = 0;
    uint32_t driverRequiredMajor  = 0;
    uint32_t driverRequiredMinor  = 0;
    uint32_t driverRequiredBuild  = 0;
    bool     hybridGraphicsLikely = false;
  };

  [[nodiscard]] bool init(const InitInfo&) { return false; }
  void               deinit() {}

  bool upgradeInterface(IUnknown**) { return false; }

  bool                          isInitialized() const { return false; }
  bool                          isFrameGenerationSupported() const { return false; }
  bool                          isFrameGenerationEnabled() const { return false; }
  void                          setFrameGenerationEnabled(bool) {}
  uint32_t                      getNumFramesToGenerate() const { return 1; }
  void                          setNumFramesToGenerate(uint32_t) {}
  sl::DLSSGQueueParallelismMode getQueueParallelismMode() const
  {
    return sl::DLSSGQueueParallelismMode::eBlockPresentingClientQueue;
  }
  void                        setQueueParallelismMode(sl::DLSSGQueueParallelismMode) {}
  bool                        getFlagRetainResourcesWhenOff() const { return false; }
  void                        setFlagRetainResourcesWhenOff(bool) {}
  bool                        getFlagRequestVRAMEstimate() const { return false; }
  void                        setFlagRequestVRAMEstimate(bool) {}
  bool                        getFlagShowOnlyInterpolatedFrame() const { return false; }
  void                        setFlagShowOnlyInterpolatedFrame(bool) {}
  bool                        getFlagFullscreenMenuDetection() const { return false; }
  void                        setFlagFullscreenMenuDetection(bool) {}
  bool                        getFlagDynamicResolutionEnabled() const { return false; }
  void                        setFlagDynamicResolutionEnabled(bool) {}
  uint32_t                    getDynamicResolutionWidth() const { return 0; }
  uint32_t                    getDynamicResolutionHeight() const { return 0; }
  void                        setDynamicResolutionSize(uint32_t, uint32_t) {}
  bool                        isReflexAvailable() const { return false; }
  sl::ReflexMode              getReflexMode() const { return sl::ReflexMode::eOff; }
  void                        setReflexMode(sl::ReflexMode) {}
  uint32_t                    getReflexFrameLimitUs() const { return 0; }
  void                        setReflexFrameLimitUs(uint32_t) {}
  const FrameGenerationState& getFrameGenerationState() const { return m_fgState; }
  const SupportDiagnostics&   getSupportDiagnostics() const { return m_supportDiagnostics; }
  bool                        isHardwareSchedulingKnown() const { return false; }
  bool                        isHardwareSchedulingEnabled() const { return false; }
  bool                        isHybridGraphicsLikely() const { return false; }
  void                        refreshFrameGenerationState() {}
  void                        refreshSupportDiagnostics() {}
  void                        markReflexRenderSubmitStart(uint32_t) {}
  void                        markReflexRenderSubmitEnd(uint32_t) {}
  void                        markReflexPresentStart(uint32_t) {}
  void                        markReflexPresentEnd(uint32_t) {}
  void                        setConstants(const ConstantsInfo&, uint32_t) {}
  void                        evaluateFrameGeneration(const EvaluateInfo&) {}

private:
  FrameGenerationState m_fgState{};
  SupportDiagnostics   m_supportDiagnostics{};
};

#endif
