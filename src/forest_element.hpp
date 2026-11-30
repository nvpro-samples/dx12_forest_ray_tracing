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

// =========================================================================
// ForestElement: the demo's top-level dxapp::IAppElement.
//
// Declares ForestElement, the single application element wired into
// dxapp::Application by main.cpp. It owns the Renderer, InputSystem and
// VideoCaptureSystem and routes the application callbacks (onAttach /
// onRender / onResize / onPreRender / onUIRender) into them. Readers
// typically start here to see how the renderer plugs into the application
// shell; the per-frame UI panels live in app_ui_*.cpp via the UiVariant in
// app_ui.hpp.
// =========================================================================

#include <atomic>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <thread>

#include "nvutils/timers.hpp"

// 0 builds without the Quick controls window.
#define ENABLE_EXEC_UI 1

// IMGUI_DEFINE_MATH_OPERATORS exposes ImVec2/ImVec4 operator
// overloads.  Must be defined before imgui.h is first included; we
// pull in imgui_internal.h below so the define has to live here.
#define IMGUI_DEFINE_MATH_OPERATORS

#include "scene.hpp"
#include "terrain_dx12.hpp"
#include "terrain_generator.hpp"
#include "forest_lod_config.h"
#include "forest_dx12.hpp"
#include "forest_generator.hpp"
#include "wind_dx12.hpp"

#include "accel_partitioned.hpp"

#include "renderer.hpp"
#include "dx12/dx12_application.hpp"
#include "imgui_internal.h"

#include "input_system.hpp"
#if DXFOREST_ENABLE_AUDIO
#include "audio_system.hpp"
#endif  // DXFOREST_ENABLE_AUDIO
#include "video_capture_system.hpp"

struct UiVariant;  // app_ui.hpp
class BenchMode;   // bench_mode.hpp

class ForestElement : public dxapp::IAppElement
{
public:
  ForestElement()           = default;
  ~ForestElement() override = default;

  void onAttach(dxapp::Application* app) override;
  void onDetach() override;
  void onRender(dx12::CommandList cmd) override;
  // `size` is the window viewport size; {~0u, ~0u} rebuilds the render targets
  // for the current window size (after a render-mode, DLSS or shader change).
  void onResize(dx12::CommandList cmd, const glm::uvec2& size) override;
  void onPreRender() override;
  // Runs every loop iteration, also while the window is minimized.
  void onUpdate() override;
  // Writes the --pngdumpfreq image of the frame just submitted.
  void onPostRender() override;
  void onUIRender() override;
  void onUIMenu() override;

  // The reference bundle handed to every UI panel (see app_ui.hpp).
  UiVariant makeUiVariant();

  // Opt-in (DXFOREST_LOADER_PROBE) device-liveness poll for the loading screen;
  // see the definition in forest_element.cpp for why it exists.
  void probeLoaderDeviceLiveness();

  void updateCamera(std::shared_ptr<nvutils::CameraManipulator> cameraManip, ImGuiWindow* viewportWindow);

#if DXFOREST_ENABLE_AUDIO
  // Opens the audio device and wires the spell hooks.  Call only once the
  // config is loaded, and never before the startup file dialog -- see the
  // definition for why the second half of that matters.
  void initAudio();

  // Per-frame audio: moves the listener, converts the player's AudioEvents
  // into triggers, and pushes the continuous state (wind, aircraft drive).
  // Called from updateUiFrameState (app_ui_frame.cpp) right after
  // updateCamera, so after Player::update has run and the events for this
  // frame exist. A no-op when no audio device opened.
  void updateAudio(float deltaTime);
#endif  // DXFOREST_ENABLE_AUDIO
  void reallocateGBuffers();
  void createFgHudlessBuffer(glm::uvec2 extent);
  void setFullscreen(bool enable);

  // True while fullscreen is meant to look like a game rather than a tool:
  // no menu bar, no docked windows, no panels, and the mouse captured.  The
  // elements registered in main.cpp (File/View menu, profiler, logger) query
  // this to suppress themselves, as they do while loading.
  bool isUiHiddenForFullscreen() const { return m_hideUiForFullscreen && m_hideControlsInFullscreen; }

  // Puts GLFW in/out of GLFW_CURSOR_DISABLED so the hidden-UI fullscreen
  // behaves like a first-person game: no pointer, and the look-around that
  // normally needs a held left button runs unconditionally (see the
  // m_mouseCaptured branch in updateCamera).  Idempotent, called once per
  // frame from onUIRender.
  void updateMouseCapture();
  // `defaultExtension` settles the format when the path carries none that
  // the image writer recognizes -- a name typed without one in the Save-as
  // dialog is ordinary, not an error, so the caller says what it meant.
  bool saveImageToFile(const std::filesystem::path& imageSavePath, const char* defaultExtension = ".png");

  // Wires up dxapp::Application::setFrameGenerationCallback with the DLSS-G
  // evaluation lambda.  Installed only once the loader worker has joined: the
  // callback reads G-buffer and DLSS resources the worker is still building,
  // and Streamline must not see them half-made.  Until then FG is simply off,
  // which is harmless because the splash doesn't need it.
  void installFrameGenerationCallback();

  dxapp::Application* m_app = nullptr;
  Renderer            m_renderer;
  InputSystem         m_input;
#if DXFOREST_ENABLE_AUDIO
  // Audio is a leaf: it reads state the other subsystems already compute and
  // writes nothing back, so it is initialized last and torn down first, and
  // every one of its entry points is a no-op when no device opened. Nothing
  // in onRender touches it.
  //
  // Guarded rather than stubbed: a stub class would be a second copy of the
  // API to keep in step, and it would drift silently. Everything that touches
  // m_audio carries the same guard -- `grep -n DXFOREST_ENABLE_AUDIO` lists
  // every site.
  audio::AudioSystem m_audio;
#endif  // DXFOREST_ENABLE_AUDIO
  VideoCaptureSystem m_videoCaptureSystem;

  struct FileStatus
  {
    std::string               message;
    std::string               path;
    std::string               detail;
    bool                      failed = false;
    nvutils::PerformanceTimer timer;
  };
  FileStatus m_fileStatus;
  void showFileStatus(const char* message, const std::filesystem::path& path, bool failed = false, const std::string& detail = {});

  bool m_isFullscreen        = false;
  bool m_hideUiForFullscreen = false;
  // Tracks the GLFW cursor mode: set by updateMouseCapture, read by
  // updateCamera.  Kept as its own flag rather than re-deriving it from
  // isUiHiddenForFullscreen so the camera always sees the state the window
  // is actually in, even on the frame the two disagree.
  bool m_mouseCaptured = false;
  // A left press on the scene that may become a captured look-drag; cleared on
  // release (updateMouseCapture).
  bool m_lookDragArmed = false;
  // Frames after a capture start that only re-anchor the look (see updateCamera).
  int m_captureSettleFrames = 0;
  // Fleet camera attach of the previous frame (updateCamera seeds the blend on
  // the edge).
  bool m_fleetAttachWasActive = false;
  // On by default (fullscreen hides everything); the View menu and the
  // fullscreen config section can turn it off.
  bool m_hideControlsInFullscreen = true;
  // A deferred setFullscreen: the config is applied before the element is
  // attached (m_app is null), so the request is parked here and serviced on
  // the next UI frame. The target
  // is separate from the flag because Reset has to be able to request windowed,
  // not just fullscreen.
  bool    m_pendingFullscreen       = false;
  bool    m_pendingFullscreenTarget = false;
  int32_t m_windowedPos[2]          = {0, 0};
  int32_t m_windowedSize[2]         = {0, 0};

  int32_t m_dumpPngFrequency = 0;  // 0 disables --pngdumpfreq
  // Playback-frame window the PNG dump is restricted to, [start, end].  Each
  // dump stalls the device (idle + readback + PNG encode), so a whole
  // recording at --pngdumpfreq 1 is neither affordable nor necessary:
  // motion artifacts live in a specific stretch of the path.  Defaults span
  // everything, so an unqualified --pngdumpfreq dumps the whole recording.
  int32_t               m_dumpPngStartFrame = 0;
  int32_t               m_dumpPngEndFrame   = std::numeric_limits<int32_t>::max();
  bool                  m_pngDumpPending    = false;  // set by onRender, written by onPostRender
  size_t                m_pngDumpFrameNbr   = 0;
  std::filesystem::path m_autoVideoCapturePath;
  bool                  m_autoVideoCaptureAttempted     = false;
  bool                  m_autoVideoCaptureFailed        = false;  // --videocapture did not start
  bool                  m_videoCaptureFinalizedForClose = false;

  bool  m_timeOfDayPlaying       = false;
  float m_timeOfDayCycleDuration = 60.0f;  // seconds for a full 24h cycle

  // View-menu show/hide flags for the two top-level UI panels.  Both default
  // to visible; the user's choice is saved to the imgui ini through the
  // SettingsHandler installed in onAttach.
  bool m_showQuickControls = true;
  bool m_showAdvanced      = true;

  // Bottom-left control legend.  On by default: it is the first thing that
  // tells a new user the demo is drivable at all.
  bool m_showKeyBindings = true;

  // Free-text filter typed into the search box at the top of the
  // Advanced panel; matched (case-insensitive substring) against every
  // CollapsingHeader title and its catalog keywords to hide non-matching
  // sections.  Sized large
  // enough for any label currently in the panel; reused across frames
  // so InputTextWithHint sees a stable buffer.
  char m_advancedSearchBuf[64] = {0};

  // ---- Threaded staged init / splash screen state ---------------------
  // The renderer's init runs on a dedicated worker thread (m_loaderThread)
  // so the main thread keeps pumping ImGui frames -- the splash + log
  // overlay stays animated even during multi-second I/O / pipeline /
  // BLAS-build phases.  Worker -> main communication uses two atomics:
  //
  //   m_loaderStageInProgress  - last stage the worker started.  Read by
  //                              onUIRender to label the splash banner.
  //                              Written by the worker before each stage.
  //   m_loaderDone             - set to true by the worker after the
  //                              final stage; read by main to know when
  //                              to join, run the deferred onResize, and
  //                              hide the splash.
  //
  // m_pendingInitInfo is set in main.cpp via setPendingInit() before
  // Application::addElement hands us off to onAttach().  onAttach (or
  // onUIRender, once a config chooser has returned) passes it to
  // Renderer::beginStagedInit; the worker then runs Renderer::runInitStage
  // stage by stage.
  //
  // m_loaderActive is the master "still loading" gate read by the UI
  // path and by onRender; it stays true until the worker is joined and
  // the deferred main-thread onResize finishes.  The loader-frame
  // kickoff lead-in (m_loaderKickoffFrames) guarantees the user sees the
  // splash on the first frame before the worker spawns.
  Renderer::InitInfo    m_pendingInitInfo{};
  std::thread           m_loaderThread;
  std::atomic<uint32_t> m_loaderStageInProgress{0};
  std::atomic<bool>     m_loaderDone{false};
  // Set when the window closes; the worker stops at the next stage boundary.
  std::atomic<bool> m_loaderCancelRequested{false};
  // True once the first post-load onUIRender has snapshotted the
  // initial UI state via Config::captureInitialSnapshot.  Reset
  // buttons in the Quick controls / Advanced panels read this snapshot via
  // m_renderer.m_config->resetToInitial(*this).
  bool     m_initialSnapshotCaptured{false};
  // --bench: drives the views, variants and timer collection from onUIRender.
  std::shared_ptr<BenchMode> m_bench;
  uint32_t m_loaderKickoffFrames        = 1;
  bool     m_loaderActive               = true;
  uint32_t m_postLoadRenderWarmupFrames = 0;

  // Deferred startup configuration (interactive launch, no CLI arguments).
  //
  // Choosing the config from a dialog raised before any window exists would
  // put the Streamline bring-up silence immediately AFTER the user has
  // interacted -- it reads as a crash. Instead main.cpp installs a chooser
  // here and we call it from the frame after the splash has been
  // painted and presented, so the modal dialog appears over a window that is
  // visibly alive.
  //
  // The callback opens the dialog, loads the config and applies everything
  // derived from it. It returns false if the user canceled or the chosen
  // config could not be applied, in which case we close the application
  // rather than load a default scene the user never asked for. When a chooser
  // is installed, beginStagedInit is held back until it has returned: the
  // loader must not start against an unconfigured renderer.
  using ConfigChooser = std::function<bool()>;
  void setConfigChooser(ConfigChooser chooser)
  {
    m_configChooser  = std::move(chooser);
    m_awaitingConfig = static_cast<bool>(m_configChooser);
  }

  ConfigChooser m_configChooser;
  bool          m_awaitingConfig = false;

  void setPendingInit(const Renderer::InitInfo& info) { m_pendingInitInfo = info; }
  bool isLoading() const { return m_loaderActive; }

  // Shader recompiles requested from the UI are deferred by one frame: the
  // frame that makes the request draws a "Recompiling shaders" notice, and the
  // recompile runs at the start of the next frame's onUIRender, so the notice
  // is what is on screen for the whole stall -- over ten seconds when the
  // shaders miss the pipeline cache. It has to run before any window draws:
  // the application shell finalizes the ImGui draw data (ImGui::Render) right after
  // onUIRender, and the recompile's onResize reallocates the images the
  // viewport window displays, so a later slot would leave that frame drawing
  // a destroyed image. Requests made in the same frame merge.
  struct RecompileRequest
  {
    bool rayTracing        = false;
    bool aux               = false;  // post-process chain
    bool terrain           = false;
    bool froxel            = false;
    bool wind              = false;
    bool forest            = false;  // forest_1..6 instance passes
    bool resetAccumulation = false;  // progressiveRenderIndex = 0 once the pipelines are back
    // Beauty DLSS mode to apply right before the recompile. It travels with the
    // request because the mode selects the pipeline variant and the GBuffer
    // format, which have to change in the same frame as the pipelines.
    std::optional<Dlss::Mode> beautyMode;

    bool any() const { return rayTracing || aux || terrain || froxel || wind || forest; }
  };
  static RecompileRequest allPipelines();
  void                    requestPipelineRecompile(const RecompileRequest& request);

  RecompileRequest m_pendingRecompile;
  // Set once the notice has been drawn, i.e. the notice frame is on its way
  // to the screen; the recompile runs at the start of the next UI frame.
  bool m_recompileNoticeShown = false;
  void drawRecompileNotice();
  void runPendingRecompile();
};

// Start recording the capture source image to `capturePath` (the extension is
// forced to .mp4 and missing directories are created); shared by the UI and
// --videocapture. HDR needs H.265 and the GPU P010 converter; without the
// converter HDR capture does not start. Returns true when a capture is running.
bool startVideoCaptureTo(ForestElement& element, std::filesystem::path capturePath);

// Shows the outcome of a capture that just stopped in the file status overlay
// ("Video saved", or the write error); `reason` says why it stopped early.
void reportVideoCaptureStopped(ForestElement& element, const char* reason = nullptr);

// Encodes the video readbacks after a device wait: all of them, or none after a
// device loss (the frame fence then reads UINT64_MAX, so no pending readback can
// be trusted). The frames already read back still make a playable file.
void flushVideoCaptureAfterWait(ForestElement& element, bool deviceLost);
