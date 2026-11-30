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

// ForestElement IAppElement implementation (declared in forest_element.hpp).
// Owns:
//   * the lifecycle hooks the application calls (onAttach / onDetach /
//     onResize / onPreRender / onRender / onUIMenu / onUIRender);
//   * the staged renderer init on a loader thread, with the splash screen it
//     drives;
//   * screenshots and video capture;
//   * the DLSS-G frame-generation callback that blits the HUD-less scene
//     into a backbuffer-aligned subrect and tags the swapchain's
//     "Final Color Subrect" so SL only warps the scene area, never the
//     ImGui dockspace;
//   * G-buffer (re)allocation, DLSS-RR (re)init on mode change, and
//     resolution policy when the user forces a final resolution or
//     enables linear upscaling.
//
// A small amount of cross-panel UI plumbing (makeTimestampedFile, tooltip,
// the persisted last-video-capture-directory externs) is defined alongside
// the lifecycle methods because ForestElement::onAttach is where those
// externs are wired into ImGui's SettingsHandler.  The ImGui panel bodies
// themselves live in app_ui_frame.cpp, app_ui_basic.cpp and
// app_ui_advanced.cpp; their declarations are in app_ui.hpp.

// app_ui.hpp defines IMGUI_DEFINE_MATH_OPERATORS before pulling in
// imgui.h; include it before any nvgui/<imgui> consumer so later includes
// of imgui_internal.h (through forest_element.hpp) see the math-operator
// implementation.
#include "app_ui.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <format>
#include <limits>
#include <new>
#include <unordered_map>

#include <GLFW/glfw3.h>
#include <glm/gtc/constants.hpp>
#include "nvgui/IconsMaterialSymbols.h"
#include "nvgui/settings_handler.hpp"
#include "nvgui/window.hpp"
#include "nvutils/file_operations.hpp"
#include "nvutils/logger.hpp"

#include "dx12/dx12_commands.hpp"

#include "app_config.hpp"
#include "bench_mode.hpp"
#include "capture_image.hpp"
#include "app_resources.hpp"
#include "camera_path.hpp"
#include "forest_element.hpp"
#include "nvutils/camera_manipulator.hpp"
#include "loading_screen.hpp"


extern std::shared_ptr<nvutils::CameraManipulator> g_cameraManip;


namespace fs = std::filesystem;

// Cross-TU definitions for the externs declared in app_ui.hpp.
// The UI panels (app_ui_*.cpp) read/write these; onAttach below
// wires them to the ImGui ini through nvgui::SettingsHandler so the
// user's choice persists across sessions.
namespace app_ui {
std::filesystem::path lastVideoCaptureDir;
std::string           lastVideoCaptureDirStr;
}  // namespace app_ui

static bool                   s_videoSettingsInitialized = false;
static nvgui::SettingsHandler s_videoSettingsHandler;

// Persisted "View" menu state for the two top-level panels.  Bound to the
// singleton ForestElement's m_showQuickControls / m_showAdvanced in onAttach so the
// user's choice survives across sessions; defaults are "both visible".  The
// SettingsHandler is static (program lifetime) but is bound to the
// ForestElement members in onAttach -- that is safe because
// dxapp::Application::deinit() saves the ImGui ini *before* destroying the
// IAppElements (nvapp/application_base.cpp, SaveIniSettingsToDisk).
static bool                                                s_panelSettingsInitialized = false;
static nvgui::SettingsHandler                              s_panelSettingsHandler;
static std::unordered_map<GLFWwindow*, ForestElement*>     s_closeCallbackElements;
static std::unordered_map<GLFWwindow*, GLFWwindowclosefun> s_previousCloseCallbacks;

static void finalizeVideoCaptureForClose(ForestElement& element)
{
  if(element.m_videoCaptureFinalizedForClose)
    return;

  element.m_videoCaptureFinalizedForClose = true;
  if(!element.m_videoCaptureSystem.capture.isActive() && element.m_videoCaptureSystem.readback.empty())
    return;

  LOGI("Finalizing video capture before app close\n");
  if(element.m_renderer.m_context != nullptr)
  {
    element.m_renderer.m_context->waitIdle();
    // A lost device still lets the encoder finalize the MP4 from the frames
    // already read back.
    const bool deviceLost = element.m_renderer.m_context->checkDeviceRemoved();
    if(deviceLost)
    {
      LOGE("Device-lost checkpoint failed while finalizing video capture on close\n");
    }

    flushVideoCaptureAfterWait(element, deviceLost);
    element.m_videoCaptureSystem.stopAndDestroy(element.m_renderer.m_alloc);
  }
  else
  {
    element.m_videoCaptureSystem.capture.stop();
  }
  LOGI("Video capture finalized before app close\n");
}

static void windowCloseCallback(GLFWwindow* window)
{
  auto elementIt = s_closeCallbackElements.find(window);
  if(elementIt != s_closeCallbackElements.end() && elementIt->second != nullptr)
  {
    // Stops the loader at the next stage boundary instead of finishing the load.
    elementIt->second->m_loaderCancelRequested.store(true, std::memory_order_release);
    finalizeVideoCaptureForClose(*elementIt->second);
  }

  auto previousIt = s_previousCloseCallbacks.find(window);
  if(previousIt != s_previousCloseCallbacks.end() && previousIt->second != nullptr)
    previousIt->second(window);
  else
    glfwSetWindowShouldClose(window, GLFW_TRUE);
}

static void finalizeVideoCaptureIfCloseRequested(ForestElement& element)
{
  GLFWwindow* window = element.m_app ? element.m_app->getWindowHandle() : nullptr;
  if(window != nullptr && glfwWindowShouldClose(window))
    finalizeVideoCaptureForClose(element);
}

fs::path makeTimestampedFile(const std::string& prefix, const std::string& extension)
{
  std::string ext = extension;
  if(!ext.empty() && ext.front() != '.')
  {
    ext = "." + ext;
  }

  const std::chrono::system_clock::time_point now = std::chrono::system_clock::now();
  std::time_t                                 t   = std::chrono::system_clock::to_time_t(now);

  std::tm tm{};
#ifdef _WIN32
  localtime_s(&tm, &t);
#else
  localtime_r(&t, &tm);
#endif

  std::string timestamp = std::format("{:04}{:02}{:02}_{:02}{:02}{:02}", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                                      tm.tm_hour, tm.tm_min, tm.tm_sec);

  fs::path result = fs::current_path() / (prefix + timestamp + ext);
  return result;
}

static GLFWmonitor* getWindowMonitor(GLFWwindow* window)
{
  if(!window)
    return glfwGetPrimaryMonitor();

  int32_t winX = 0;
  int32_t winY = 0;
  int32_t winW = 0;
  int32_t winH = 0;
  glfwGetWindowPos(window, &winX, &winY);
  glfwGetWindowSize(window, &winW, &winH);

  const int32_t centerX = winX + winW / 2;
  const int32_t centerY = winY + winH / 2;

  int32_t       monitorCount = 0;
  GLFWmonitor** monitors     = glfwGetMonitors(&monitorCount);
  if(!monitors || monitorCount == 0)
    return glfwGetPrimaryMonitor();

  for(int32_t i = 0; i < monitorCount; ++i)
  {
    GLFWmonitor*       monitor = monitors[i];
    const GLFWvidmode* mode    = glfwGetVideoMode(monitor);
    if(!mode)
      continue;

    int32_t monX = 0;
    int32_t monY = 0;
    glfwGetMonitorPos(monitor, &monX, &monY);

    if(centerX >= monX && centerX < monX + mode->width && centerY >= monY && centerY < monY + mode->height)
      return monitor;
  }

  return monitors[0];
}

void tooltip(const char* text, ImGuiHoveredFlags flags)
{
  if(ImGui::IsItemHovered(flags) && ImGui::BeginTooltip())
  {
    ImGui::TextUnformatted(text);
    ImGui::EndTooltip();
  }
}

// The image a screenshot or video capture reads: the DLSS output when DLSS
// upscales, the tone-mapped accumulation target (eAOImage; eOutImage keeps the
// HDR history) when accumulating, else the main color target. Writes its size
// to `outSize`; null before the G-buffers exist.
static dx12::Image* getVideoCaptureSourceImage(ForestElement& element, glm::uvec2& outSize)
{
  GBuffer&   gb       = element.m_renderer.gBuffer();
  Dlss::Mode dlssMode = element.m_renderer.getCurrentDlssMode();
  if(element.m_renderer.dlssUpscaleActive())
  {
    outSize = {gb.dlssOut.getSize().width, gb.dlssOut.getSize().height};
    return gb.hasDlssOut() ? &gb.dlssOut.getColorImage() : nullptr;
  }
  outSize = {gb.main.getSize().width, gb.main.getSize().height};
  if(outSize.x == 0)
    return nullptr;
  if(dlssMode == Dlss::eOffAccumulation)
    return &gb.main.getColorImage(GBuffer::eAOImage);
  return &gb.main.getColorImage(GBuffer::eOutImage);
}

// Heap-slot companion to getVideoCaptureSourceImage above: returns the
// descriptor-heap slot for the image the SDR path would blit from.
// Used by the heap-only P010Encode pipeline; kept colocated with
// getVideoCaptureSourceImage so the two stay in lockstep when DLSS mode
// flips.
static uint32_t getVideoCaptureSourceImageSlot(ForestElement& element)
{
  GBuffer&   gb       = element.m_renderer.gBuffer();
  Dlss::Mode dlssMode = element.m_renderer.getCurrentDlssMode();
  if(element.m_renderer.dlssUpscaleActive())
  {
    return gb.dlssOutImageSlot;
  }
  if(dlssMode == Dlss::eOffAccumulation)
    return gb.aoImageSlot;
  return gb.outImageSlot;
}

void ForestElement::showFileStatus(const char* message, const std::filesystem::path& path, bool failed, const std::string& detail)
{
  std::error_code ec;
  const auto      absolutePath = std::filesystem::absolute(path, ec);
  m_fileStatus.message         = message;
  m_fileStatus.path            = nvutils::utf8FromPath((ec ? path : absolutePath).lexically_normal());
  m_fileStatus.detail          = detail;
  m_fileStatus.failed          = failed;
  m_fileStatus.timer.reset();
}

void flushVideoCaptureAfterWait(ForestElement& element, bool deviceLost)
{
  element.m_videoCaptureSystem.flushReadback(deviceLost ? 0 : ~0ull);
}

void reportVideoCaptureStopped(ForestElement& element, const char* reason)
{
  const auto& capture = element.m_videoCaptureSystem.capture;
  if(capture.writeFailed())
    element.showFileStatus("Video capture failed", capture.outputPath(), true,
                           capture.lastError() + " The output file may be incomplete.");
  else
  {
    std::string detail = reason ? reason : "";
    if(const uint64_t dropped = capture.droppedFrames())
      detail += (detail.empty() ? "" : " ") + std::to_string(dropped)
                + " frames were dropped because the encoder could not keep up; the video skips time there.";
    element.showFileStatus("Video saved", capture.outputPath(), false, detail);
  }
}

bool startVideoCaptureTo(ForestElement& element, std::filesystem::path capturePath)
{
  Renderer&           renderer = element.m_renderer;
  VideoCaptureSystem& capture  = element.m_videoCaptureSystem;

  if(capture.capture.isActive())
    return true;

  if(capturePath.empty())
    return false;
  if(capturePath.extension() != ".mp4")
    capturePath.replace_extension(".mp4");
  std::error_code pathError;
  const auto      absolutePath = std::filesystem::absolute(capturePath, pathError);
  if(pathError)
  {
    element.showFileStatus("Could not start video capture", capturePath, true, pathError.message());
    return false;
  }
  capturePath = absolutePath.lexically_normal();
  if(capturePath.has_parent_path())
  {
    std::error_code ec;
    std::filesystem::create_directories(capturePath.parent_path(), ec);
    if(ec)
    {
      LOGE("Video capture: failed to create output directory '%s': %s\n",
           nvutils::utf8FromPath(capturePath.parent_path()).c_str(), ec.message().c_str());
      element.showFileStatus("Could not start video capture", capturePath, true, ec.message());
      return false;
    }
  }

  glm::uvec2 renderSize{};
  getVideoCaptureSourceImage(element, renderSize);
  if(renderSize.x == 0 || renderSize.y == 0)
  {
    LOGW("Video capture: render size not ready\n");
    element.showFileStatus("Could not start video capture", capturePath, true,
                           "The rendered image is not ready. Try again after the scene appears.");
    return false;
  }

  const VideoCodec chosenCodec = capture.codecIndex == 0 ? VideoCodec::eH264 : VideoCodec::eH265;
  // HDR compositing outputs scRGB, which only the HDR (P010, HEVC) path encodes
  // correctly; VideoCapture::start switches an H.264 request to HEVC.
  capture.hdr = renderer.m_hdrCompositing;
  // HDR frames come only from the GPU P010 pass.
  if(capture.hdr && !renderer.postprocessP010().isActive())
  {
    LOGE("Video capture: HDR recording needs the P010 encode pass, which is unavailable\n");
    element.showFileStatus("Could not start video capture", capturePath, true,
                           "HDR video conversion is unavailable. Turn off HDR compositing (Advanced > Lighting & "
                           "tonemap > Lighting) to record SDR video, or check the log.");
    return false;
  }
  // The readback buffers come first: the encoder creates the output file.
  if(!capture.initReadback(element.m_app->getFrameCycleSize(), renderer.m_alloc, renderSize))
  {
    element.showFileStatus("Could not start video capture", capturePath, true,
                           "Could not allocate capture buffers. Try a lower output resolution.");
    return false;
  }
  if(!capture.capture.start(capturePath, renderSize.x, renderSize.y, capture.fps, capture.bitrateMbps, chosenCodec,
                            capture.hdr))
  {
    LOGE("Video capture failed: %s\n", capture.capture.lastError().c_str());
    capture.destroyReadback(renderer.m_alloc);
    element.showFileStatus("Could not start video capture", capturePath, true, capture.capture.lastError());
    return false;
  }

  capture.captureSize          = renderSize;
  capture.readbackNeedsDestroy = false;
  LOGI("Video capture started: %s (%ux%u)\n", nvutils::utf8FromPath(capturePath).c_str(), renderSize.x, renderSize.y);
  element.showFileStatus("Recording video", capture.capture.outputPath());
  return true;
}

// Drain submitted frames now; release readbacks after command recording ends.
static void stopVideoCaptureWhileRecording(ForestElement& element, const char* reason)
{
  element.m_renderer.m_context->waitIdle();
  flushVideoCaptureAfterWait(element, element.m_renderer.m_context->checkDeviceRemoved());
  element.m_videoCaptureSystem.capture.stop();
  element.m_videoCaptureSystem.readbackNeedsDestroy = true;
  reportVideoCaptureStopped(element, reason);
}

static void recordVideoFrame(ForestElement& element, dx12::CommandList cmd)
{
  if(!element.m_videoCaptureSystem.capture.isActive() || element.m_videoCaptureSystem.readback.empty())
    return;

  glm::uvec2   renderSize{};
  dx12::Image* srcImage = getVideoCaptureSourceImage(element, renderSize);
  if(srcImage == nullptr)
    return;

  if(renderSize != element.m_videoCaptureSystem.captureSize)
  {
    LOGW("Video capture: render size changed, stopping capture\n");
    stopVideoCaptureWhileRecording(element, "Recording stopped because the output resolution changed.");
    return;
  }
  // The encoding (SDR blit or HDR P010) is chosen at start from the compositing mode.
  if(element.m_videoCaptureSystem.hdr != element.m_renderer.m_hdrCompositing)
  {
    LOGW("Video capture: HDR compositing changed, stopping capture\n");
    stopVideoCaptureWhileRecording(element, "Recording stopped because HDR compositing changed.");
    return;
  }

  dx12::Context& ctx        = *element.m_renderer.m_context;
  uint32_t       frameIndex = element.m_app->getFrameCycleIndex();
  auto&          frame      = element.m_videoCaptureSystem.readback[frameIndex];
  const bool p010Path = element.m_videoCaptureSystem.hdr && frame.p010Luma && element.m_renderer.postprocessP010().isActive();

  // HDR capture allocates only P010 buffers, so without the P010 pass there is
  // no SDR intermediate image to copy into.
  if(element.m_videoCaptureSystem.hdr && !p010Path)
  {
    LOGE("Video capture: the P010 encode pass is unavailable, stopping HDR capture\n");
    stopVideoCaptureWhileRecording(element, "Recording stopped because HDR video conversion became unavailable.");
    return;
  }

  frame.pending = true;
  // The frame's command list is signaled right after this recording with
  // the next fence value; nothing else signals the queue in between.
  frame.pendingValue = ctx.lastSignaledValue() + 1;

  if(p010Path)
  {
    // HDR path: a compute shader converts fp16 directly to the two P010
    // planes on the device, then the planes are copied to the host-visible
    // readback buffer.  The pipeline is
    // heap-only, so we hand it the source image's heap slot (read through
    // its UAV, hence the UNORDERED_ACCESS layout) and the plane slots; the
    // gBuffer wrapper has populated the source slot at gBuffer.resizeMain /
    // GBuffer::updateDlssOut time.
    const uint32_t srcSlot = getVideoCaptureSourceImageSlot(element);

    dx12::cmdImageBarrier(cmd, *srcImage, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    element.m_renderer.postprocessP010().dispatch(cmd, element.m_renderer.m_res, srcSlot, frame.p010LumaSlot.srv,
                                                  frame.p010ChromaSlot.srv, renderSize.x, renderSize.y,
                                                  element.m_renderer.m_hdrLinearOutput);
  }
  else
  {
    // SDR path: blit float source -> R8G8B8A8_UNORM intermediate (the
    // blit also handles format conversion), then copy that into the
    // host-visible readback buffer for the encoder. The blit is a compute
    // dispatch that leaves its PSO bound; the renderer sets its own PSO
    // before every dispatch, so nothing has to be restored here.
    dx12::cmdBlitImage(cmd, ctx, *srcImage, frame.image, dx12::Filter::eNearest);
  }
  element.m_videoCaptureSystem.cmdCopyFrameToReadback(cmd, frame);
}

// sRGB-aware color helper (see app_ui.hpp) for the onAttach style
// pre-linearization.
using app_ui::srgbColorToLinear;

// Maps a Renderer::InitStage index to the user-facing label shown above
// the splash log.
static const char* loaderStageLabel(uint32_t stageIndex)
{
  switch(Renderer::InitStage(stageIndex))
  {
    case Renderer::InitStage::kAlloc:
      return "Initializing GPU resources...";
    case Renderer::InitStage::kBuffers:
      return "Allocating scene buffers...";
    case Renderer::InitStage::kScene:
      return "Loading terrain, forest and props...";
    case Renderer::InitStage::kRtxPipe:
      return "Compiling ray-tracing pipelines...";
    case Renderer::InitStage::kAuxPipes:
      return "Compiling auxiliary pipelines...";
    case Renderer::InitStage::kSky:
      return "Building sky environment...";
    case Renderer::InitStage::kAccel:
      return "Building acceleration structures...";
    case Renderer::InitStage::kGBuffer:
      return "Preparing display buffers...";
    case Renderer::InitStage::kCount:
      return "Almost ready...";
  }
  return "Loading...";
}

// Streamline frame index of the frame just recorded, handed to the Reflex
// markers and the FG evaluation; clamped at zero for the very first frame.
static uint32_t lastRenderedFrameIndex(const Renderer& renderer)
{
  return renderer.m_streamlineFrameIndex > 0 ? renderer.m_streamlineFrameIndex - 1 : 0;
}

#if DXFOREST_ENABLE_AUDIO
// Opens the audio device and hooks the spell moments.
//
// Requires a loaded config: the settings come straight out of it, so calling
// this before one exists opens a device with defaults and silently ignores the
// scene's whole `audio` section.
//
// Just as load-bearing, this must not run before the startup file dialog.
// miniaudio's WASAPI backend puts the calling thread into a multi-threaded COM
// apartment and leaves it there, while nvgui's dialog needs the showing thread
// in an STA: its CoInitializeEx then returns RPC_E_CHANGED_MODE and
// IFileDialog::Show() wedges with no dialog on screen and no way forward.  The
// same hazard, and the thread trick that solves it for the save dialogs, is
// written up in app_ui_file_dialog.hpp.
//
// Skipped outright for unattended work: a --play or --bench run and a
// PNG-dumping run are unattended by definition, and opening a device on a
// machine that has none is a multi-second timeout we would rather not pay on
// every batch run.
void ForestElement::initAudio()
{
  const bool unattended = m_renderer.m_playbackMode || m_dumpPngFrequency >= 1;
  if(unattended)
  {
    LOGI("Audio: skipped (unattended run).\n");
    return;
  }
  if(m_renderer.m_config == nullptr)
    return;

  m_audio.init(m_renderer.m_config->audio());
  // Hook the spell moments. Both are fired from inside the renderer because
  // both have call sites the element does not own -- the Advanced panel casts
  // spells too, and the impact happens deep inside the animated-light
  // integration.
  m_renderer.m_onSpellCast = [this](const glm::vec3& position, bool fromAircraft) {
    m_audio.playSpellCast(position, fromAircraft);
  };
  m_renderer.m_onSpellImpact = [this](const glm::vec3& position, float impactSpeed) {
    m_audio.playSpellImpact(position, impactSpeed);
  };
}
#endif  // DXFOREST_ENABLE_AUDIO

// False only when the output the swapchain's window is on reports HDR off; an
// output that cannot be queried keeps the HDR request.
static bool windowOutputHasHdr(IDXGISwapChain4* swapchain)
{
  dx12::ComPtr<IDXGIOutput>  output;
  dx12::ComPtr<IDXGIOutput6> output6;
  DXGI_OUTPUT_DESC1          desc{};
  if(swapchain == nullptr || FAILED(swapchain->GetContainingOutput(&output)) || FAILED(output.As(&output6))
     || FAILED(output6->GetDesc1(&desc)))
    return true;
  return desc.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
}

void ForestElement::onAttach(dxapp::Application* app)
{
  m_app = app;

  // See framesInFlight in main.cpp.
  assert(app->getFrameCycleSize() == 1 && "ForestElement expects one frame in flight");

  // The movement keys are polled as physical positions rather than read from
  // ImGui, so that WASD stays WASD-shaped on AZERTY and friends. See
  // MouseKeyboardController::setWindow.
  m_input.keyboard.setWindow(app->getWindowHandle());

  // main requests the scRGB swapchain (FP16, G10) only when a display has HDR
  // on, and nvdx12app keeps the requested format, so the swapchain is either
  // scRGB or SDR. When the window opens on an SDR display of a mixed setup it
  // goes back to SDR here; moving the window to another display later is not
  // followed. Everything downstream (compositing output encoding, the HDR video
  // path, ImGui color pre-linearization) keys off these two flags. A headless
  // run has no swapchain: it renders SDR.
  m_renderer.m_hdrDisplay      = false;
  m_renderer.m_hdrLinearOutput = false;
  if(!app->isHeadless() && app->getSwapchainColorSpace() == DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709)
  {
    if(windowOutputHasHdr(app->getSwapchain()))
    {
      m_renderer.m_hdrDisplay      = true;
      m_renderer.m_hdrLinearOutput = true;
    }
    else
    {
      LOGW("\"hdr\" is set, but the window's display has HDR turned off: using an SDR swapchain\n");
      app->setPreferredSwapchainFormat(DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
    }
  }
  LOGI("Swapchain: %s\n", m_renderer.m_hdrDisplay ? "HDR (scRGB linear)" : "SDR");

  m_renderer.m_hdrCompositing = m_renderer.m_hdrDisplay || m_renderer.m_hdrCompositing;

  // The configuration was applied before the swapchain format was known.
  if(m_renderer.m_hdrLinearOutput && m_renderer.dlssStreamline().isFrameGenerationEnabled())
  {
    LOGW("DLSS Frame Generation does not support the scRGB HDR swapchain; it is turned off\n");
    m_renderer.dlssStreamline().setFrameGenerationEnabled(false);
  }

  // Load the splash texture before any heavy init, while the main thread
  // still owns an uncontended queue. The JPG is embedded in the executable
  // (app_resources); without it the splash falls back to a dark background.
  const app_resources::Blob splash = app_resources::getSplashJpg();
  LoadingScreen::instance().loadSplashTexture(*m_pendingInitInfo.context, *app->getDescriptorHeap(), splash.data,
                                              splash.size, m_renderer.m_hdrLinearOutput);

  // The live window keeps the GLFW default icon until WM_SETICON is sent;
  // applyWindowIcon sends the embedded one.
  app_resources::applyWindowIcon(app->getWindowHandle());
  if(GLFWwindow* window = app->getWindowHandle())
  {
    s_closeCallbackElements[window]  = this;
    s_previousCloseCallbacks[window] = glfwSetWindowCloseCallback(window, windowCloseCallback);
  }

  // Lock resize and maximize while loading: they would rebuild the swapchain
  // mid-load. Closing stays allowed and cancels the load at the next stage
  // boundary. Unlocked on the loader's finalize frame.
  app_resources::setWindowChromeLoading(app->getWindowHandle(), true);

  // Begin the staged renderer init. The stages run back to back on a loader
  // thread that onUIRender spawns after the kickoff frame, so the splash +
  // log overlay keep animating through multi-second loads and BLAS builds.
  //
  // Queue ownership stays on the main thread. Worker-side one-shot command
  // lists are handed back through LoadingScreen's dispatcher and executed
  // from onUIRender between splash frames (except an uploader batch past its
  // 4 GiB flush size, which submits from the loader thread; D3D12 serializes
  // submissions to a queue).
  //
  // Held back when a config chooser is installed: on that path the renderer
  // has nothing to load yet, and beginStagedInit runs from onUIRender once
  // the user has picked a config (see m_awaitingConfig there).
  if(!m_awaitingConfig)
    m_renderer.beginStagedInit(m_pendingInitInfo);
  m_loaderStageInProgress.store(0, std::memory_order_relaxed);
  m_loaderDone.store(false, std::memory_order_relaxed);
  m_loaderKickoffFrames = 1;
  m_loaderActive        = true;

  // When the swapchain uses linear scRGB, ImGui style colors (which are in
  // sRGB) must be pre-linearized so the display interprets them correctly.
  app_ui::g_linearSwapchain = m_renderer.m_hdrLinearOutput;
  if(app_ui::g_linearSwapchain)
  {
    ImGuiStyle& style = ImGui::GetStyle();
    for(int32_t i = 0; i < ImGuiCol_COUNT; i++)
      style.Colors[i] = srgbColorToLinear(style.Colors[i]);
  }

  if(!s_videoSettingsInitialized)
  {
    s_videoSettingsHandler.setHandlerName("VideoCapture");
    s_videoSettingsHandler.setSetting("LastDir", &app_ui::lastVideoCaptureDirStr);
    s_videoSettingsHandler.addImGuiHandler();
    if(ImGui::GetIO().IniFilename)
      ImGui::LoadIniSettingsFromDisk(ImGui::GetIO().IniFilename);
    if(!app_ui::lastVideoCaptureDirStr.empty())
      app_ui::lastVideoCaptureDir = nvutils::pathFromUtf8(app_ui::lastVideoCaptureDirStr);
    s_videoSettingsInitialized = true;
  }

  if(!s_panelSettingsInitialized)
  {
    s_panelSettingsHandler.setHandlerName("ForestPanels");
    s_panelSettingsHandler.setSetting("ShowBasic", &m_showQuickControls);
    s_panelSettingsHandler.setSetting("ShowAdvanced", &m_showAdvanced);
    s_panelSettingsHandler.setSetting("ShowKeyBindings", &m_showKeyBindings);
    // hideControlsInFullscreen is a .nvforest key (Save parameters, Reset), not an ini setting.
    s_panelSettingsHandler.addImGuiHandler();
    // Re-load now that this handler is registered: SettingsHandler can
    // only restore keys whose handler was installed before
    // LoadIniSettingsFromDisk runs.  Same pattern as the VideoCapture
    // handler above; the second LoadIniSettingsFromDisk is idempotent for
    // keys that loaded the first time.
    if(ImGui::GetIO().IniFilename)
      ImGui::LoadIniSettingsFromDisk(ImGui::GetIO().IniFilename);
    s_panelSettingsInitialized = true;
  }

#if DXFOREST_ENABLE_AUDIO
  // ---- Audio -------------------------------------------------------------
  // Last thing brought up, because it depends on nothing but the config, and a
  // failure here is not a failure of the demo.
  //
  // Held back when a config chooser is installed: there is no config to read
  // yet, and opening the device here would wedge the startup file dialog (see
  // initAudio).  onUIRender calls this once the user has picked a config, in
  // the same place it re-applies the other settings onAttach could not see.
  if(!m_awaitingConfig)
    initAudio();

#endif  // DXFOREST_ENABLE_AUDIO
  // The DLSS-G frame-generation callback is registered later, from onUIRender
  // once the loader worker has joined (see installFrameGenerationCallback):
  // registering it here would expose partially initialized GBuffer resources
  // to Streamline.  The Reflex marker callbacks are wired up now but skip
  // work until the renderer is initialized: the StreamlineIntegration is up
  // (NGX/SL init runs in main.cpp before addElement), but its frame counter
  // is meaningless until the main render loop is producing real frames.
  app->setQueueSubmitStartCallback([this](uint64_t /*frameIndex*/) {
    if(isLoading() || !m_renderer.isInitialized())
      return;
    m_renderer.dlssStreamline().markReflexRenderSubmitStart(lastRenderedFrameIndex(m_renderer));
  });
  app->setQueueSubmitEndCallback([this](uint64_t /*frameIndex*/) {
    if(isLoading() || !m_renderer.isInitialized())
      return;
    m_renderer.dlssStreamline().markReflexRenderSubmitEnd(lastRenderedFrameIndex(m_renderer));
  });
  app->setPresentStartCallback([this](uint64_t /*frameIndex*/) {
    if(isLoading() || !m_renderer.isInitialized())
      return;
    m_renderer.dlssStreamline().markReflexPresentStart(lastRenderedFrameIndex(m_renderer));
  });
  app->setPresentEndCallback([this](uint64_t /*frameIndex*/) {
    if(isLoading() || !m_renderer.isInitialized())
      return;
    m_renderer.dlssStreamline().markReflexPresentEnd(lastRenderedFrameIndex(m_renderer));
    // numFramesActuallyPresented counts the frames since the previous query:
    // one query per frame keeps it a per-frame cadence for every reader.
    if(m_renderer.dlssStreamline().isFrameGenerationSupported())
      m_renderer.dlssStreamline().refreshFrameGenerationState();
  });
}

// Registers the SL DLSS-G frame-generation callback with the
// dxapp::Application.  Split out of onAttach and called only after the loader
// worker thread has joined: registered before initialization completes, the
// callback would let Streamline consume GBuffer and swapchain resources that
// are still changing.
void ForestElement::installFrameGenerationCallback()
{
  if(!m_app)
    return;

  // SL DLSS-G frame-generation callback. Invoked once per swapchain
  // image after our render submit lands; we tag the HUD-less color,
  // depth, motion vectors, and the backbuffer + scene-rect subrect so
  // SL only warps inside the viewport panel and copies the dockspace
  // pixels through verbatim. The Final-Color-Subrect path is the right
  // fit for windowed-scene-with-dockspace layouts; the
  // kBufferTypeUIColorAndAlpha overlay assumes the whole backbuffer is
  // the rendered scene and would warp the ImGui chrome.
  m_app->setFrameGenerationCallback([this](dx12::CommandList cmd, ID3D12Resource* backBuffer, DXGI_FORMAT swapFormat,
                                           const glm::uvec2& swapExtent, uint64_t /*frameIndex*/) {
    // The callback is only registered after loading completes; still guard
    // against firing before the renderer is fully wired up.
    if(isLoading() || !m_renderer.isInitialized())
      return;
    // evaluateFrameGeneration ignores the frame when FG is off; skip the HUD-less blit too.
    const StreamlineIntegration& streamline = m_renderer.dlssStreamline();
    if(!streamline.isFrameGenerationSupported() || !streamline.isFrameGenerationEnabled())
      return;
    GBuffer& gb = m_renderer.gBuffer();
    Dlss&    dl = m_renderer.dlss();

    StreamlineIntegration::EvaluateInfo fgInfo{};
    fgInfo.cmd        = cmd;
    fgInfo.frameIndex = lastRenderedFrameIndex(m_renderer);
    // A frame that rendered nothing (post-load warm-up, invalid pipelines) has
    // no valid inputs: evaluateFrameGeneration then hands Streamline null tags,
    // as its guide asks for invalid inputs. The depth guide is hardware depth
    // whenever Frame Generation runs (Renderer::render turns it on).
    if(!m_renderer.m_frameRendered)
    {
      fgInfo.backbuffer.extent = swapExtent;
      m_renderer.dlssStreamline().evaluateFrameGeneration(fgInfo);
      return;
    }

    const Dlss::Mode        dlssMode   = m_renderer.getCurrentDlssMode();
    const bool              dlssActive = m_renderer.dlssUpscaleActive();
    const GBuffer::Semantic nonDlssHudlessImage = (dlssMode == Dlss::eOffAccumulation) ? GBuffer::eAOImage : GBuffer::eOutImage;

    // Streamline reads every tagged image as a (non-pixel) shader resource;
    // the images are transitioned to that layout before they are tagged.
    auto tag = [](dx12::Image& image, const glm::uvec2& extent) {
      StreamlineIntegration::TaggedResource tagged{};
      tagged.resource = image.image.Get();
      tagged.format   = image.format;
      tagged.extent   = extent;
      tagged.state    = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
      return tagged;
    };

    dx12::Image& srcHudlessImage = dlssActive ? gb.dlssOut.getColorImage() : gb.main.getColorImage(nonDlssHudlessImage);
    const nvdx12::Extent2D srcHudlessSize   = dlssActive ? gb.dlssOut.getSize() : gb.main.getSize();
    const glm::uvec2       srcHudlessExtent = {srcHudlessSize.width, srcHudlessSize.height};
    const glm::uvec2       mainExtent       = {gb.main.getSize().width, gb.main.getSize().height};

    // SL subrect: only use viewport subrect mode when the scene rectangle is
    // valid and in-bounds for the current swap extent; otherwise this frame
    // gets null tags (stale or out-of-range panel coordinates).
    const glm::ivec4 sceneRectRaw  = m_renderer.m_sceneViewportRect;  // x, y, w, h
    const bool       rectHasExtent = (sceneRectRaw.z > 0 && sceneRectRaw.w > 0);
    const bool       rectNonNeg    = (sceneRectRaw.x >= 0 && sceneRectRaw.y >= 0);
    const uint32_t   rectLeft      = rectNonNeg ? static_cast<uint32_t>(sceneRectRaw.x) : 0u;
    const uint32_t   rectTop       = rectNonNeg ? static_cast<uint32_t>(sceneRectRaw.y) : 0u;
    const bool sceneRectInBounds   = rectHasExtent && rectNonNeg && rectLeft < swapExtent.x && rectTop < swapExtent.y
                                   && uint32_t(sceneRectRaw.z) <= (swapExtent.x - rectLeft)
                                   && uint32_t(sceneRectRaw.w) <= (swapExtent.y - rectTop);

    glm::ivec4 fgSceneRect{};
    bool       usedHudlessSubrect = false;
    if(srcHudlessImage && dl.fgHudlessBuffer && sceneRectInBounds)
    {
      // The fgHudlessExtent may lag swapExtent on the frame the user
      // resizes the window; clamp the scene rect to the actual fg buffer
      // size so a stale sceneViewportRect can't trigger a copy OOB.
      const glm::uvec2 dstExtent = dl.fgHudlessExtent;
      const int32_t    sxClamped = std::max<int32_t>(0, std::min<int32_t>(sceneRectRaw.x, int32_t(dstExtent.x)));
      const int32_t    syClamped = std::max<int32_t>(0, std::min<int32_t>(sceneRectRaw.y, int32_t(dstExtent.y)));
      const uint32_t   swClamped = std::min<uint32_t>(uint32_t(sceneRectRaw.z), dstExtent.x - uint32_t(sxClamped));
      const uint32_t   shClamped = std::min<uint32_t>(uint32_t(sceneRectRaw.w), dstExtent.y - uint32_t(syClamped));
      if(swClamped == 0 || shClamped == 0)
      {
        // This frame's subrect does not intersect the current FG hudless
        // buffer: the HUD-less input stays empty and the frame gets null tags.
        fgSceneRect = {};
      }
      else
      {
        fgSceneRect        = {sxClamped, syClamped, int32_t(swClamped), int32_t(shClamped)};
        usedHudlessSubrect = true;
      }

      if(usedHudlessSubrect)
      {
        // Place the scene image inside the rect: CopyTextureRegion when it
        // already has the rect's size and format, the scaled compute blit
        // into the rect otherwise.
        const bool sameSize   = srcHudlessExtent.x == swClamped && srcHudlessExtent.y == shClamped;
        const bool sameFormat = srcHudlessImage.format == dl.fgHudlessBuffer.format;
        if(sameSize && sameFormat)
        {
          const D3D12_BOX srcBox{0, 0, 0, swClamped, shClamped, 1};
          dx12::cmdCopyImageRegion(cmd, srcHudlessImage, 0, dl.fgHudlessBuffer, 0, &srcBox, uint32_t(sxClamped),
                                   uint32_t(syClamped), 0);
        }
        else
        {
          const dx12::Rect2D dstRect{uint32_t(sxClamped), uint32_t(syClamped), swClamped, shClamped};
          dx12::cmdBlitImage(cmd, *m_renderer.m_context, srcHudlessImage, dl.fgHudlessBuffer, dx12::Filter::eLinear, dstRect);
        }
      }

      if(usedHudlessSubrect)
      {
        dx12::cmdImageBarrier(cmd, srcHudlessImage, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
        dx12::cmdImageBarrier(cmd, dl.fgHudlessBuffer, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
        fgInfo.hudlessColor = tag(dl.fgHudlessBuffer, dstExtent);
      }
    }
    // No scene rect yet (e.g. the first frame before the Viewport panel ran),
    // no FG buffer or an out-of-bounds subrect: the HUD-less input stays empty,
    // so this frame gets null tags. Without a subrect Streamline wants a
    // HUD-less image of the backbuffer's size, which the viewport image is not.

    dx12::Image& depthImage = gb.main.getColorImage(GBuffer::eDepth);
    dx12::cmdImageBarrier(cmd, depthImage, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
    fgInfo.depth = tag(depthImage, mainExtent);

    dx12::Image& motionVectorImage = gb.main.getColorImage(GBuffer::eMotionVector);
    dx12::cmdImageBarrier(cmd, motionVectorImage, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
    fgInfo.motionVectors = tag(motionVectorImage, mainExtent);

    // The back buffer is in RENDER_TARGET here; it is tagged in the state it
    // has when Streamline consumes it, at Present: the PRESENT layout the
    // application transitions it to, the legacy PRESENT state.
    fgInfo.backbuffer.resource = backBuffer;
    fgInfo.backbuffer.format   = swapFormat;
    fgInfo.backbuffer.extent   = swapExtent;
    fgInfo.backbuffer.state    = D3D12_RESOURCE_STATE_PRESENT;

    // Final Color Subrect: SL runs FG only inside this rect and copies
    // the dockspace pixels outside it from the real backbuffer onto the
    // generated frame verbatim, so the ImGui panels can never warp. A frame
    // without a valid scene rect has no HUD-less input and gets null tags.
    // sl::Extent is { top, left, w, h } -- the marshaling from the
    // (x, y, w, h) rect lives in upscale_streamline.cpp.
    fgInfo.sceneRect = fgSceneRect;

    m_renderer.dlssStreamline().evaluateFrameGeneration(fgInfo);
  });
}

void ForestElement::onDetach()
{
#if DXFOREST_ENABLE_AUDIO
  // Audio first, and before the loader-thread wait below: the callbacks
  // installed on the renderer capture `this`, and the device thread must stop
  // touching our voices before anything else is torn down.
  m_renderer.m_onSpellCast   = nullptr;
  m_renderer.m_onSpellImpact = nullptr;
  m_audio.deinit();
#endif  // DXFOREST_ENABLE_AUDIO

  // The window can close while the loader is still running. The renderer
  // cannot be torn down while the worker touches it, and an un-joined
  // std::thread terminates the process: cancel the remaining stages and wait
  // for the current one to finish.
  m_loaderCancelRequested.store(true, std::memory_order_release);
  if(m_loaderThread.joinable())
  {
    // Hidden first: nothing pumps window messages during the wait, which can
    // last a whole scene stage.
    if(m_app != nullptr && m_app->getWindowHandle() != nullptr)
      glfwHideWindow(m_app->getWindowHandle());
    LOGI("Waiting for the loader thread to finish its current stage before shutdown...\n");
    while(!m_loaderDone.load(std::memory_order_acquire))
    {
      if(!LoadingScreen::instance().pumpMainThreadDispatch())
        LoadingScreen::instance().waitForMainThreadTask(std::chrono::milliseconds(16));
    }
    m_loaderThread.join();
    LoadingScreen::instance().endMainThreadDispatch();
    if(m_app != nullptr)
      m_app->setRenderWhileMinimized(false);
  }

  finalizeVideoCaptureForClose(*this);
  if(m_app)
  {
    if(GLFWwindow* window = m_app->getWindowHandle())
    {
      auto previousIt = s_previousCloseCallbacks.find(window);
      glfwSetWindowCloseCallback(window, previousIt != s_previousCloseCallbacks.end() ? previousIt->second : nullptr);
      s_previousCloseCallbacks.erase(window);
      s_closeCallbackElements.erase(window);
    }

    m_app->setFrameGenerationCallback({});
    m_app->setQueueSubmitStartCallback({});
    m_app->setQueueSubmitEndCallback({});
    m_app->setPresentStartCallback({});
    m_app->setPresentEndCallback({});
  }
  m_renderer.deinit();

  // The loader's finalize frame destroys the splash texture on the normal path;
  // a canceled start-up or an aborted load never gets there.  ImGui sampled
  // its descriptor in frames that may still be in flight, so drain the device
  // first.
  if(m_app != nullptr)
    m_app->getQueueTimeline()->waitIdle();
  LoadingScreen::instance().destroySplashTexture();
}

void ForestElement::onRender(dx12::CommandList cmd)
{
  m_renderer.m_frameRendered = false;
  finalizeVideoCaptureIfCloseRequested(*this);
  if(GLFWwindow* window = m_app ? m_app->getWindowHandle() : nullptr; window != nullptr && glfwWindowShouldClose(window))
    return;

  // Nothing to record while the loader thread builds the renderer; ImGui still
  // draws the splash. isLoading() rather than isInitialized(): the renderer is
  // initialized before the deferred onResize refreshes the RtBindings G-buffer slots.
  if(isLoading() || !m_renderer.isInitialized())
    return;

  // Give the queue a couple of frames after loading before recording the full
  // render workload.
  if(m_postLoadRenderWarmupFrames > 0)
  {
    --m_postLoadRenderWarmupFrames;
    return;
  }

  if(!m_autoVideoCapturePath.empty() && !m_autoVideoCaptureAttempted)
  {
    m_autoVideoCaptureAttempted = true;
    if(!startVideoCaptureTo(*this, m_autoVideoCapturePath))
    {
      LOGE("Automatic video capture could not start; no video file will be recorded.\n");
      m_autoVideoCaptureFailed = true;
      // A headless run exists to produce the video.
      if(m_app->isHeadless())
        m_renderer.requestExit(1, "video capture could not start");
    }
  }

  // The frame's push data and inline updates stay in flight across the temporary lists render() submits and waits
  // for (froxel init, light buffer growth) until the frame's own submission.
  m_renderer.m_context->uploadRing().beginDeferral(cmd);
  m_renderer.render(cmd);
  recordVideoFrame(*this, cmd);

  // The renderer asks to stop when a playback recording runs out (see
  // Renderer::requestExit).  Closing the app rather than exiting the
  // process lets this frame finish and the normal teardown path run.
  // A playback capture ends the same way: the last recorded frame is rendered
  // and read back here, and the close path flushes every pending readback
  // before the encoder finalizes (finalizeVideoCaptureForClose).
  if(m_renderer.m_exitRequested && m_app != nullptr)
    m_app->close();

  // --pngdumpfreq: dump every Nth rendered frame (playback ground truth).
  // --pngdumpstart / --pngdumpend restrict it to an inclusive frame window,
  // since each dump stalls the device; the defaults span the whole recording.
  const bool inDumpWindow = int64_t(m_renderer.m_frameNbr) >= int64_t(m_dumpPngStartFrame)
                            && int64_t(m_renderer.m_frameNbr) <= int64_t(m_dumpPngEndFrame);
  // Written in onPostRender: the frame's command buffer is only submitted
  // after onRender returns.
  if(m_dumpPngFrequency >= 1 && inDumpWindow && m_renderer.m_frameNbr % size_t(m_dumpPngFrequency) == 0)
  {
    m_pngDumpPending  = true;
    m_pngDumpFrameNbr = m_renderer.m_frameNbr;
  }
}

void ForestElement::onPostRender()
{
  if(!m_pngDumpPending)
    return;
  m_pngDumpPending = false;

  // saveImageToFile waits for the device, so the copy sees this frame's image.
  char fn[256];
  snprintf(fn, sizeof(fn), "img_%05zu.png", m_pngDumpFrameNbr);
  saveImageToFile(fn);
}

void ForestElement::onPreRender()
{
  finalizeVideoCaptureIfCloseRequested(*this);

  // The loader thread creates the timeline; frames are counted once loading is
  // over (no GPU section is recorded before that).
  if(isLoading() || m_renderer.m_profilerTimeline == nullptr)
    return;
  m_renderer.m_profilerTimeline->frameAdvance();
}

void ForestElement::reallocateGBuffers()
{
  m_renderer.m_context->waitIdle();
  if(m_renderer.m_context->checkDeviceRemoved())
  {
    LOGE("Device-lost checkpoint failed in ForestElement::reallocateGBuffers pre-resize wait\n");
  }

  std::vector<DXGI_FORMAT> formats(GBuffer::eCount);

  if(m_renderer.outputIsRgba32f())
  {
    formats[GBuffer::eOutImage] = DXGI_FORMAT_R32G32B32A32_FLOAT;
    formats[GBuffer::eAOImage]  = DXGI_FORMAT_R32G32B32A32_FLOAT;
  }
  else
  {
    formats[GBuffer::eOutImage] = DXGI_FORMAT_R16G16B16A16_FLOAT;
    formats[GBuffer::eAOImage]  = DXGI_FORMAT_R16G16B16A16_FLOAT;
  }
  formats[GBuffer::eDepth]                = DXGI_FORMAT_R32_FLOAT;
  formats[GBuffer::eDiffuseAlbedo]        = DXGI_FORMAT_R10G10B10A2_UNORM;
  formats[GBuffer::eSpecularAlbedo]       = DXGI_FORMAT_R16G16B16A16_FLOAT;
  formats[GBuffer::eNormalRoughness]      = DXGI_FORMAT_R16G16B16A16_FLOAT;
  formats[GBuffer::eMotionVector]         = DXGI_FORMAT_R16G16_FLOAT;
  formats[GBuffer::eSpecularMotionVector] = DXGI_FORMAT_R16G16_FLOAT;

  {
    const glm::uvec2 renderSize{uint32_t(m_renderer.m_viewportWidth), uint32_t(m_renderer.m_viewportHeight)};
    m_renderer.gBuffer().resizeMain(m_renderer.m_res, renderSize, formats);
    // The new attachments start cleared; restart progressive accumulation so the
    // next frame does not average against them.
    m_renderer.m_pushConst.progressiveRenderIndex = 0;

    // The fog veil is sized off the same render resolution but cannot live on
    // the main G-buffer: GBuffer allocates every attachment at ONE size.
    // FogRayMarch owns it instead.  The progressive-accumulation reference path
    // marches per render pixel (divisor 1) -- it converges a still image over
    // hundreds of frames, where a subsampled veil would be a permanent
    // resolution loss rather than noise that averages out.
    m_renderer.postprocessFog().resizeVeil(m_renderer.m_res, renderSize,
                                           m_renderer.getCurrentDlssMode() == Dlss::eOffAccumulation ? 1u : FogRayMarch::kVeilDivisor);
    // The guide cleanup's source copies follow the guides' size; its next
    // dispatch recreates them.
    m_renderer.postprocessGuide().releaseSources(m_renderer.m_res);
  }

  // The froxel grid is sized off the render resolution (viewportSize), which
  // just changed.  Drop it here (the pre-resize waitIdle above guarantees no
  // frame still references it); the next fog frame lazily reallocates it at the
  // new size. Froxel slots travel in the compositing push data, not in RtBindings.
  m_renderer.invalidateFroxelVolumetrics();

  m_renderer.populateRtBindings();

  // Fog and compositing compute bindings are built inline at their
  // dispatch sites in Renderer::render, so resize-time work is limited
  // to (re)allocating images and rewriting the ray-tracing descriptor.
}

// The Frame Generation HUD-less staging image, swapchain-sized, in SHADER_RESOURCE layout.
void ForestElement::createFgHudlessBuffer(glm::uvec2 extent)
{
  Dlss& dl = m_renderer.dlss();

  // Copy destination for the scene image and a shader resource for
  // Streamline; unordered access as well so the scaled blit kernel can
  // write it.
  D3D12_RESOURCE_DESC1 fgImageDesc = DEFAULT_D3D12_RESOURCE_DESC1;
  fgImageDesc.Width                = extent.x;
  fgImageDesc.Height               = extent.y;
  fgImageDesc.Format               = DXGI_FORMAT_R16G16B16A16_FLOAT;
  fgImageDesc.Flags                = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

  NVDX12_FAIL_REPORT(m_renderer.m_alloc.createImage(dl.fgHudlessBuffer, fgImageDesc));
  dx12::setDebugName(dl.fgHudlessBuffer.image.Get(), "FG hudless");

  dx12::ScopeCommandList scopeCmd(*m_renderer.m_context);
  dx12::cmdImageBarrier(scopeCmd, dl.fgHudlessBuffer, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
}

void ForestElement::onResize(dx12::CommandList cmd, const glm::uvec2& _size)
{
  glm::uvec2 size = _size;

  // Application::onViewportSizeChange dispatches onResize to every
  // element on every viewport change, including the very first one
  // (triggered when run() reads the initial framebuffer size).  During
  // the staged loader the renderer's GBuffer / DLSS / scene state is
  // half-built or absent: even an apparently-trivial access to the
  // G-buffer attachments can blow up because they have not been allocated
  // yet.  We just stash the requested size; once the loader completes we
  // re-run onResize manually with the real command list (see the "Worker
  // finished" block in onUIRender).
  if(!m_renderer.isInitialized())
  {
    if(size.x != ~0u && size.y != ~0u)
    {
      m_renderer.m_windowViewportWidth  = size.x;
      m_renderer.m_windowViewportHeight = size.y;
    }
    return;
  }

  // A zero-sized viewport (minimized, or a window shorter than the menu bar)
  // has nothing to render; the restore brings a real size.
  if(size.x != ~0u && size.y != ~0u && (size.x == 0 || size.y == 0))
    return;

  // Drain unconditionally, not just on the frame-generation path. Below this
  // point we release the DLSS-RR NGX feature and resize the G-buffers, both of
  // which free GPU-visible memory, and doing that while a frame is still
  // executing crashes the process. The first resize after loading runs with
  // m_loaderActive still true -- the deferred initial onResize fires before the
  // flag clears -- and it follows thousands of submitted splash frames, so it
  // needs the wait as much as any.
  m_renderer.m_context->waitIdle();

  if(size.x == ~0u || size.y == ~0u)
  {
    size.x = m_renderer.m_windowViewportWidth;
    size.y = m_renderer.m_windowViewportHeight;
  }
  else
  {
    m_renderer.m_windowViewportWidth  = size.x;
    m_renderer.m_windowViewportHeight = size.y;
    g_cameraManip->setWindowSize({size.x, size.y});
  }
  // A size stored while loading can still be zero; images need at least 1x1.
  size.x = std::max(size.x, 1u);
  size.y = std::max(size.y, 1u);

  if(!m_renderer.m_forceFinalResolution)
  {
    m_renderer.m_viewportWidth  = m_renderer.m_windowViewportWidth;
    m_renderer.m_viewportHeight = m_renderer.m_windowViewportHeight;
    m_renderer.m_viewportSize = {uint32_t(m_renderer.m_windowViewportWidth), uint32_t(m_renderer.m_windowViewportHeight)};
  }
  else
  {
    m_renderer.m_viewportWidth  = m_renderer.m_forcedFinalResolution.x;
    m_renderer.m_viewportHeight = m_renderer.m_forcedFinalResolution.y;
    size.x                      = m_renderer.m_viewportWidth;
    size.y                      = m_renderer.m_viewportHeight;

    m_renderer.m_viewportSize = {(uint32_t)m_renderer.m_viewportWidth, (uint32_t)m_renderer.m_viewportHeight};
  }

  if(m_renderer.m_useLinearUpscaling)
  {
    // Same range as the UI slider; a config can hold anything.
    m_renderer.m_linearUpscalingFactor = std::clamp(m_renderer.m_linearUpscalingFactor, Renderer::kLinearUpscalingFactorMin, 1.0f);
    size.y = std::max(1u, uint32_t(size.y * m_renderer.m_linearUpscalingFactor));
    size.x = std::max(1u, uint32_t(size.x * m_renderer.m_linearUpscalingFactor));
  }

  Dlss::Mode dlssMode = m_renderer.getCurrentDlssMode();

  // outputSize is the upscaled / display target -- DLSS-RR writes here
  // and the bloom ping-pong, fog blur and compositing chain are sized
  // off it.
  const glm::uvec2 outputSize = size;

  GBuffer& gb = m_renderer.gBuffer();
  Dlss&    dl = m_renderer.dlss();

  if(dlssMode != Dlss::eOff && dlssMode != Dlss::eOffAccumulation && m_renderer.currentPipelineNeedsDlss())
  {
    dl.rayReconstruction.deinit();

    DlssRayReconstruction::SupportedSizeInfo sizeInfo{};
    sizeInfo.outputSize = {size.x, size.y};

    // On a failed query every mode renders at the output size (DLSS AA).
    DlssRayReconstruction::SupportedSizes sizes{};
    if(NVSDK_NGX_FAILED(dl.rayReconstruction.querySupportedInputSizes(*dl.ngxContext, sizeInfo, &sizes)))
    {
      LOGW("DLSS input size query failed; rendering at the output size\n");
      sizes.minSize = sizes.maxSize = sizes.optimalSize = sizeInfo.outputSize;
    }

    DlssRayReconstruction::InitInfo info{};

    // Any other mode takes the optimal size (inputSize must never stay 0x0;
    // applyDlssSection range-checks the config value).
    switch(dlssMode)
    {
      case Dlss::eMinResolution:
        info.inputSize = sizes.minSize;
        break;
      case Dlss::eOptimalResolution:
        info.inputSize = sizes.optimalSize;
        break;
      case Dlss::eAA:
        info.inputSize = sizeInfo.outputSize;
        break;
      case Dlss::eOff:
      case Dlss::eOffAccumulation:
      default:
        info.inputSize = sizes.optimalSize;
        break;
    }
    info.inputSize.x   = std::clamp(info.inputSize.x, 1u, sizeInfo.outputSize.x);
    info.inputSize.y   = std::clamp(info.inputSize.y, 1u, sizeInfo.outputSize.y);
    info.outputSize    = outputSize;
    info.hardwareDepth = m_renderer.settings().dlssUseHwDepth;

    {
      // One-shot init of DLSS-RR: a ScopeCommandList submits + waits on
      // destruction, so cmdInit() is fully complete before we move on.
      // Named distinctly from the outer `cmd` parameter to avoid shadowing
      // (the outer cmd is used again below to resize the DLSS output image).
      dx12::ScopeCommandList dlssInitCmd(*m_renderer.m_context);
      if(NVSDK_NGX_FAILED(dl.rayReconstruction.cmdInit(dlssInitCmd, *dl.ngxContext, info)))
        LOGE("DLSS feature creation failed for %ux%u -> %ux%u; the DLSS output stays empty\n", info.inputSize.x,
             info.inputSize.y, info.outputSize.x, info.outputSize.y);
    }

    m_renderer.m_viewportWidth  = info.inputSize.x;
    m_renderer.m_viewportHeight = info.inputSize.y;
    m_renderer.m_viewportSize   = {(uint32_t)m_renderer.m_viewportWidth, (uint32_t)m_renderer.m_viewportHeight};

    gb.updateDlssOut(m_renderer.m_res, cmd, outputSize);

    // DLSS on: actualViewportSize is the upscaled output (used by the
    // compositing pass). DLSS off: it tracks the render size below.
    m_renderer.m_actualViewportSize = outputSize;
  }
  else
  {
    gb.updateDlssOut(m_renderer.m_res, cmd, outputSize);

    // Without DLSS the render size is the output size, including the linear
    // upscaling factor, so the G-buffer and the compositing images agree.
    m_renderer.m_viewportWidth      = size.x;
    m_renderer.m_viewportHeight     = size.y;
    m_renderer.m_viewportSize       = size;
    m_renderer.m_actualViewportSize = m_renderer.m_viewportSize;
  }
  m_renderer.m_res.memoryTracker.removeResource("DLSS output GBuffer");
  m_renderer.m_res.memoryTracker.addResource("DLSS output GBuffer",
                                             {MemoryTracker::eDeviceImage, uint64_t(outputSize.x) * outputSize.y * 8});

  // Bloom ping-pong (half resolution per axis), fog blur intermediate (full res) and the
  // local-adaptive luma mip chain belong to renderer::Compositing; one
  // call rebuilds them in lock-step.
  // Same format fork as reallocateGBuffers(): the fog-blur intermediate is a
  // straight copy of the beauty attachment, so it has to be the same format
  // or the copy is invalid and reinterprets the bits.
  m_renderer.postprocessCompositing().resizeOutput(m_renderer.m_res, outputSize,
                                                   m_renderer.outputIsRgba32f() ? DXGI_FORMAT_R32G32B32A32_FLOAT :
                                                                                  DXGI_FORMAT_R16G16B16A16_FLOAT);

  // Keep the FG HUD-less staging image in lock-step with the swapchain so
  // Streamline can run the Final-Color-Subrect path instead of falling back
  // to full-frame interpolation when docked UI is present. Only allocated when
  // the device supports Frame Generation; the wait above idled the device.
  // A minimized window has a 0x0 swapchain and no image; the resize on restore
  // creates it.
  if(dl.fgHudlessBuffer)
  {
    m_renderer.m_alloc.destroyImage(dl.fgHudlessBuffer);
    dl.fgHudlessBuffer = {};
  }

  const glm::uvec2 swapExtent = m_app->getWindowSize();
  dl.fgHudlessExtent          = swapExtent;
  if(m_renderer.dlssStreamline().isFrameGenerationSupported() && swapExtent.x > 0 && swapExtent.y > 0)
    createFgHudlessBuffer(swapExtent);

  reallocateGBuffers();

  if(dlssMode != Dlss::eOff && dlssMode != Dlss::eOffAccumulation)
  {
    // Binds one main G-buffer attachment as a DLSS-RR input.
    const auto setGBufferResource = [&](DlssRayReconstruction::ResourceType id, GBuffer::Semantic imageId) {
      dl.rayReconstruction.setResource(id, gb.main.getColorImage(imageId));
    };
    setGBufferResource(DlssRayReconstruction::eColorIn, GBuffer::eAOImage);
    setGBufferResource(DlssRayReconstruction::eDiffuseAlbedo, GBuffer::eDiffuseAlbedo);
    setGBufferResource(DlssRayReconstruction::eSpecularAlbedo, GBuffer::eSpecularAlbedo);
    setGBufferResource(DlssRayReconstruction::eNormalRoughness, GBuffer::eNormalRoughness);
    setGBufferResource(DlssRayReconstruction::eMotionVector, GBuffer::eMotionVector);
    setGBufferResource(DlssRayReconstruction::eDepth, GBuffer::eDepth);
    setGBufferResource(DlssRayReconstruction::eSpecularMotionVector, GBuffer::eSpecularMotionVector);

    dl.rayReconstruction.setResource(DlssRayReconstruction::eColorOut, gb.dlssOut.getColorImage());
  }
}

void ForestElement::updateCamera(std::shared_ptr<nvutils::CameraManipulator> cameraManip, ImGuiWindow* viewportWindow)
{
  nvutils::CameraManipulator::Inputs inputs;  // Mouse inputs

  cameraManip->updateAnim();

  // Capped at 0.25 s: a stall or a restore from minimize would otherwise feed one
  // huge step to the player / aircraft physics; real time is kept down to 4 fps.
  const float deltaTime = std::min(static_cast<float>(m_renderer.m_deltaTimeMs / 1000.0), 0.25f);

  // Initialize player once when terrain is ready
  if(!m_input.player.isInitialized() && m_renderer.m_terrain.samples.sizeX > 0)
  {
    // Configure aircraft parameters from the loaded model's bounding box first:
    // init replays a configured Aircraft mode and pose, which seed the chase
    // camera from these offsets.
    if(m_renderer.m_aircraftDx12.hasModel())
    {
      m_input.player.getAircraft().configureFromBoundingBox(m_renderer.m_aircraftDx12.getModelAABBMin(),
                                                            m_renderer.m_aircraftDx12.getModelAABBMax());
    }
    m_input.player.init(cameraManip, &m_renderer.m_terrain, &m_renderer.m_windDx12, &m_renderer.m_forest);
  }

  // Collect input from all controllers
  PlayerInput playerInput{};

  // Sync player state to controller config
  m_input.gamepad.config.walkMode     = m_input.player.isWalkMode();
  m_input.gamepad.config.isGrounded   = m_input.player.isGrounded();
  m_input.gamepad.config.aircraftMode = m_input.player.isAircraftMode();
  m_input.gamepad.config.detachedFreeMode =
      m_input.player.isAircraftMode() && m_input.player.getAircraft().getCameraMode() == AircraftCameraMode::DetachedFree;

  // Gamepad first, keyboard second: the gamepad assigns its PlayerInput fields
  // and the keyboard ORs / adds on top, so swapping the two would drop keys.
  m_input.gamepad.followFirstGamepad();
  if(m_input.gamepad.isConnected())
    m_input.gamepad.update(playerInput, deltaTime);

  // Keyboard input (movement requires viewport focus, actions work globally).
  // A captured mouse reports unbounded virtual positions that wander outside
  // the window, so hover testing stops meaning anything there -- capture only
  // happens when the scene owns the whole screen anyway, which is the same
  // answer hover would give if it still worked.
  bool canProcessKeyboard = m_mouseCaptured || nvgui::isWindowHovered(viewportWindow);

  // Keyboard focus follows the pointer into the scene. ImGui nav focus is
  // sticky: after a click in a panel, an arrow key (also a nav key) would step
  // both the camera and that panel's selection. Movement is already gated on
  // the pointer being over the scene (canProcessKeyboard), so focus is made to
  // agree with it. Skipped while an item is active or a popup is open:
  // FocusWindow(NULL) would clear the active item and close the popup.
  if(canProcessKeyboard && !ImGui::IsAnyItemActive() && !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel))
  {
    ImGui::SetWindowFocus(nullptr);
  }

  // In aircraft mode, always allow movement; in walk mode, only when grounded
  bool canMove = m_input.player.isAircraftMode() || !m_input.player.isWalkMode() || m_input.player.isGrounded();
  m_input.keyboard.update(playerInput, canMove && canProcessKeyboard);

  // Mouse input for aircraft (depends on camera mode)
  AircraftCameraMode aircraftCamMode = AircraftCameraMode::Chase;
  if(m_input.player.isAircraftMode() && canProcessKeyboard)
  {
    aircraftCamMode   = m_input.player.getAircraft().getCameraMode();
    ImVec2 mouseDelta = ImGui::GetIO().MouseDelta;
    float  mouseWheel = ImGui::GetIO().MouseWheel;

    if(aircraftCamMode == AircraftCameraMode::DetachedFree)
    {
      // DetachedFree: Camera manipulator handles mouse look, wheel changes speed
      if(mouseWheel != 0.0f)
      {
        m_input.player.setCameraSpeed(g_cameraManip->getSpeed() * std::exp(double(mouseWheel) / 5.0));
      }
    }
    else if(aircraftCamMode == AircraftCameraMode::DetachedOrbit)
    {
      // DetachedOrbit: Mouse drag orbits, wheel zooms in/out
      if((ImGui::IsMouseDown(ImGuiMouseButton_Left) || ImGui::IsMouseDown(ImGuiMouseButton_Right))
         && (mouseDelta.x != 0.0f || mouseDelta.y != 0.0f))
      {
        float sensitivity = 0.15f;
        playerInput.look.x += mouseDelta.x * sensitivity;
        playerInput.look.y -= mouseDelta.y * sensitivity;
      }
      // Mouse wheel = orbit zoom (via altitude/cameraZoom)
      if(mouseWheel != 0.0f)
      {
        playerInput.altitude -= mouseWheel * 0.5f;  // Negative so scroll up = zoom in
      }
    }
    else
    {
      // Chase/StaticDrone: the wheel sets the aircraft's speed, which is what
      // it does in every other mode -- Fly scales the camera speed with it (Walk
      // only with collision off) -- so a keyboard-and-mouse pilot has a way to
      // change speed.
      // The gamepad has it on the triggers (see GamepadController::update).
      //
      // Proportional to the current setting rather than a fixed step, so a
      // notch is worth the same fraction at a 14 km/h hover-taxi as at 400
      // km/h; adjustSpeedMultiplier itself stays additive for the triggers.
      // Accumulated into speedChange rather than applied here so both input
      // devices still meet in one place.
      if(mouseWheel != 0.0f)
      {
        constexpr double kWheelSpeedStep = 0.15;
        playerInput.speedChange += double(mouseWheel) * kWheelSpeedStep * m_input.player.getAircraft().getSpeedMultiplier();
      }

      // Right-click drag controls pitch/roll
      if(ImGui::IsMouseDown(ImGuiMouseButton_Right) && (mouseDelta.x != 0.0f || mouseDelta.y != 0.0f))
      {
        float sensitivity = 0.15f;
        playerInput.look.x += mouseDelta.x * sensitivity;
        playerInput.look.y -= mouseDelta.y * sensitivity;
      }
    }
  }

  const bool attachActive = m_renderer.m_attachCameraToFleetAircraft && m_renderer.m_enableAircraftFleet
                            && (m_renderer.m_aircraftFleetCount > 0) && !m_renderer.m_aircraftFleet.empty();
  // An attach starts from the current view, whoever started it (the checkbox, a
  // config, re-enabling the fleet): blend from here, and the Drone eye stays here.
  if(attachActive && !m_fleetAttachWasActive)
  {
    glm::dvec3 eye, center, up;
    cameraManip->getLookat(eye, center, up);
    m_renderer.m_fleetCameraBlendFromEye    = eye;
    m_renderer.m_fleetCameraBlendFromCenter = center;
    m_renderer.m_fleetCameraBlendT          = 0.0;
    m_renderer.m_fleetCameraDroneEye        = eye;
  }
  m_fleetAttachWasActive = attachActive;
  if(attachActive)
  {
    // Lock camera movement while attached to a fleet aircraft
    playerInput.move        = glm::vec2(0.0f);
    playerInput.look        = glm::vec2(0.0f);
    playerInput.altitude    = 0.0f;
    playerInput.speedChange = 0.0f;
    playerInput.yawControl  = 0.0f;
  }

  // Hand the player last frame's ground probe before it moves. The probe is
  // written by terrain_coarse_lod and copied out by Renderer::copyReadback, so
  // what is in the host buffer now is the displaced ground height under the
  // camera as of the previous frame -- see Player::setGroundProbe for why one
  // frame of lag is harmless here.
  if(m_renderer.m_readbackHost.mapping != nullptr)
  {
    const render_shaderio::TerrainShaderOutput& rb =
        *(const render_shaderio::TerrainShaderOutput*)m_renderer.m_readbackHost.mapping;
    m_input.player.setGroundProbe(glm::dvec2(rb.probeXZ.x, rb.probeXZ.y), double(rb.probeGroundY), rb.probeGroundValid != 0);

    // Ground movement: the master switch lives on the probe pass (it is the
    // thing that costs a dispatch), so mirror it into the player rather than
    // duplicating the state, and hand over last frame's solid heightfield.
    m_input.player.setGroundMovementEnabled(m_renderer.playerProbe().enabled && m_input.player.isWalkMode());
    m_input.player.setGroundProbeGrid(glm::dvec2(rb.probeGridCenterXZ.x, rb.probeGridCenterXZ.y),
                                      double(rb.probeGridExtent), rb.probeGridY, PLAYER_PROBE_GRID, rb.probeGridValid != 0);

    // Aircraft clearance, same arrangement: the master switch lives on the pass
    // that costs the dispatch, and last frame's samples are handed over before
    // the craft moves. Gated on aircraft mode as well as on the readback flag --
    // the readback fields sit above the "reset after this" line, so the last
    // bundle written stays in the buffer indefinitely after the mode is left.
    Aircraft& aircraft = m_input.player.getAircraft();
    aircraft.setCollisionEnabled(m_renderer.aircraftProbe().enabled);
    aircraft.setClearanceProbe(glm::dvec3(rb.aircraftProbeOriginWS), rb.aircraftProbeHits, AIRCRAFT_PROBE_RAYS,
                               rb.aircraftProbeValid != 0 && m_input.player.isAircraftMode());
  }

  // The probe anchors its rays to the player's feet, and only the player knows
  // how far below the eye those are once crouch is taken into account.
  m_renderer.m_playerEyeHeight                  = float(m_input.player.getCurrentHeight());
  m_renderer.playerProbe().walkModeActive       = m_input.player.isWalkMode();
  m_renderer.aircraftProbe().aircraftModeActive = m_input.player.isAircraftMode();

  // Home: back to the startup pose. Resolved here rather than inside Player
  // because the pose belongs to the renderer (the config's `camera` section or
  // the authored default). Skipped while something else owns the camera: a
  // fleet aircraft it is attached to, or a recorded path.
  if(playerInput.returnToStart && !attachActive && !g_cameraPathPlugin->isPlaying())
    m_input.player.returnTo(m_renderer.m_startupCamera);

  // Update player (handles movement, physics, speed changes)
  // Fly and Walk also stand still while a fleet aircraft carries the camera:
  // Walk would otherwise fall against a pose the renderer resets every frame.
  m_input.player.setRecordingOwnsCamera(m_renderer.m_playbackMode || (attachActive && !m_input.player.isAircraftMode()));
  m_input.player.update(playerInput, deltaTime);

  // Set active aircraft for rendering (always pass aircraft to update visibility)
  if(m_renderer.m_aircraftDx12.hasModel())
  {
    bool enabled = m_input.player.isAircraftMode();
    m_renderer.setActiveAircraft(&m_input.player.getAircraft(), enabled);
  }

  // Update autonomous aircraft fleet
  m_renderer.updateAircraftFleet(deltaTime);

  // Handle application actions (not player-specific)
  // In aircraft mode, bumpers also cast spells
  bool shouldCastSpell = playerInput.castSpell || (m_input.player.isAircraftMode() && playerInput.castSpellBumper);
  if(shouldCastSpell)
    m_renderer.castSpell();
  if(playerInput.toggleFlashlight)
    m_renderer.toggleFlashlight();
  if(playerInput.dropFlashlight)
    m_renderer.dropFlashlight();
  if(playerInput.placeTorch)
    m_renderer.placeTorchAtPlayer();

  if(attachActive)
  {
    uint32_t activeCount =
        m_renderer.m_enableAircraftFleet ?
            std::min(m_renderer.m_aircraftFleetCount, static_cast<uint32_t>(m_renderer.m_aircraftFleet.size())) :
            0u;
    if(activeCount > 0)
    {
      uint32_t    idx     = std::min(m_renderer.m_fleetCameraIndex, activeCount - 1);
      const auto& ac      = m_renderer.m_aircraftFleet[idx].aircraft;
      glm::dvec3  pos     = ac.getPosition();
      glm::dvec3  forward = ac.getForward();
      glm::dvec3  up(0.0, 1.0, 0.0);

      glm::dvec3 targetEye    = pos - forward * ac.config.chaseCameraDistance + up * ac.config.chaseCameraHeight;
      glm::dvec3 targetCenter = pos;

      if(m_renderer.m_fleetCameraMode == Renderer::FleetCameraMode::Drone)
      {
        targetEye    = m_renderer.m_fleetCameraDroneEye;
        targetCenter = pos;
      }
      else if(m_renderer.m_fleetCameraMode == Renderer::FleetCameraMode::FirstPerson)
      {
        // The nose is local -Z (getForward), so the nose extent is -aabbMin.z.
        const glm::vec3 aabbMin       = m_renderer.m_aircraftDx12.getModelAABBMin();
        const glm::vec3 aabbMax       = m_renderer.m_aircraftDx12.getModelAABBMax();
        double          forwardOffset = std::max(1.0, double(-aabbMin.z + 1.0f));
        double          upOffset      = std::max(0.2, double(aabbMax.y * 0.2f));
        targetEye               = pos + forward * forwardOffset + up * upOffset;
        targetCenter            = pos + forward * (forwardOffset + 10.0) + up * upOffset;
      }

      double dt = m_renderer.m_deltaTimeMs / 1000.0;
      if(m_renderer.m_fleetCameraBlendT < 1.0)
      {
        double duration                = std::max(0.1, m_renderer.m_fleetCameraBlendDuration);
        m_renderer.m_fleetCameraBlendT = std::min(1.0, m_renderer.m_fleetCameraBlendT + dt / duration);
        double     t                   = m_renderer.m_fleetCameraBlendT;
        double     smoothT             = t * t * (3.0 - 2.0 * t);
        glm::dvec3 eye                 = glm::mix(m_renderer.m_fleetCameraBlendFromEye, targetEye, smoothT);
        glm::dvec3 center              = glm::mix(m_renderer.m_fleetCameraBlendFromCenter, targetCenter, smoothT);
        g_cameraManip->setLookat(eye, center, up, true);
      }
      else
      {
        g_cameraManip->setLookat(targetEye, targetCenter, up, true);
      }
    }
    return;
  }

  // Mouse look and camera manipulation (separate from player movement)
  if(!canProcessKeyboard)
    return;

  // In aircraft mode, only use camera manipulator for DetachedFree mode
  bool useManipulator = !m_input.player.isAircraftMode()
                        || m_input.player.getAircraft().getCameraMode() == AircraftCameraMode::DetachedFree;

  inputs.lmb = ImGui::IsMouseDown(ImGuiMouseButton_Left);
  inputs.mmb = ImGui::IsMouseDown(ImGuiMouseButton_Middle);
  // The right button is deliberately not handed to the manipulator: it would
  // dolly the camera, which nothing else in the control scheme does. The button
  // keeps its aircraft Chase pitch/roll role, handled directly in this file.
  inputs.ctrl     = ImGui::IsKeyDown(ImGuiKey_LeftCtrl) || ImGui::IsKeyDown(ImGuiKey_RightCtrl);
  inputs.shift    = ImGui::IsKeyDown(ImGuiKey_LeftShift) || ImGui::IsKeyDown(ImGuiKey_RightShift);
  inputs.alt      = ImGui::IsKeyDown(ImGuiKey_LeftAlt) || ImGui::IsKeyDown(ImGuiKey_RightAlt);
  ImVec2 mousePos = ImGui::GetMousePos();

  if(useManipulator)
  {
    // A plain left press on the scene arms the capture; it engages once the
    // press becomes a drag (updateMouseCapture), so a click alone never hides
    // the pointer. Modified presses keep their pan / dolly / pick meaning.
    if(ImGui::IsMouseClicked(ImGuiMouseButton_Left) && !inputs.ctrl && !inputs.shift && !inputs.alt
       && !ImGui::IsAnyItemActive())
      m_lookDragArmed = true;

    if(ImGui::IsMouseClicked(ImGuiMouseButton_Left) || ImGui::IsMouseClicked(ImGuiMouseButton_Middle)
       || ImGui::IsMouseClicked(ImGuiMouseButton_Right))
    {
      cameraManip->setMousePosition({mousePos.x, mousePos.y});
      m_input.smoothedMousePos = {mousePos.x, mousePos.y};
      m_input.hasSmoothedMouse = true;
    }

    // A captured mouse is a permanent left-drag: there is no button to hold
    // and no drag threshold to cross, every motion is a look.
    if(m_mouseCaptured || ImGui::IsMouseDragging(ImGuiMouseButton_Left, 1.0F)
       || ImGui::IsMouseDragging(ImGuiMouseButton_Middle, 1.0F) || ImGui::IsMouseDragging(ImGuiMouseButton_Right, 1.0F))
    {
      glm::dvec2 targetPos{mousePos.x, mousePos.y};
      glm::dvec2 smoothPos = targetPos;

      // Where our own pointer sat last frame, sampled before the smoothing
      // below overwrites it.  Used as the capture anchor -- see below.
      const glm::dvec2 anchorPos = m_input.hasSmoothedMouse ? m_input.smoothedMousePos : targetPos;

      double inertia = m_input.player.getCameraInertia();
      if(inertia > 0.0)
      {
        double timeConstant = std::max(0.001, m_input.player.config.inertiaTime) * inertia * 6.0;
        double alpha        = 1.0 - std::exp(-deltaTime / timeConstant);
        if(!m_input.hasSmoothedMouse)
          m_input.smoothedMousePos = targetPos;
        else
          m_input.smoothedMousePos = glm::mix(m_input.smoothedMousePos, targetPos, alpha);
        smoothPos                = m_input.smoothedMousePos;
        m_input.hasSmoothedMouse = true;
      }
      else
      {
        m_input.smoothedMousePos = targetPos;
        m_input.hasSmoothedMouse = true;
      }

      if(m_captureSettleFrames > 0)
      {
        // The cursor mode switch can move the reported position once; re-anchor
        // on it instead of turning that step into a view jump.
        --m_captureSettleFrames;
        m_input.smoothedMousePos = targetPos;
        cameraManip->setMousePosition(targetPos);
      }
      else if(m_mouseCaptured)
      {
        // Anchor to where our pointer was last frame instead of to whatever
        // position the manipulator currently holds.  It rotates by the
        // difference between the two and then stores the new one, so it is a
        // shared register: Player::applyLook has already replayed the
        // gamepad's right stick through this same LookAround path earlier in
        // the frame and left *its* end position behind.  Measuring from that
        // would subtract the stick's rotation right back out and leave the
        // right stick dead in fullscreen.  Windowed, this branch only runs
        // while a mouse button is held, so the two never overlap.
        cameraManip->setMousePosition(anchorPos);

        // Look only.  Feeding `inputs` here would let Shift and Ctrl turn the
        // look into the manipulator's dolly and pan, since capture holds the
        // left button down for the whole session.
        nvutils::CameraManipulator::Inputs lookOnly{};
        lookOnly.lmb = true;
        cameraManip->mouseMove(smoothPos, lookOnly);
      }
      else
      {
        cameraManip->mouseMove(smoothPos, inputs);
      }
    }
    else
    {
      m_input.smoothedMousePos = {mousePos.x, mousePos.y};
      m_input.hasSmoothedMouse = true;
    }
  }

  // Mouse wheel adjusts speed (for non-aircraft modes, or handled above for aircraft)
  if(!m_input.player.isAircraftMode())
  {
    float wheel = ImGui::GetIO().MouseWheel;
    if(wheel != 0.f)
    {
      // exp() keeps the factor positive however many notches one frame delivers.
      m_input.player.setCameraSpeed(g_cameraManip->getSpeed() * std::exp(double(wheel) / 5.0));
    }
  }
}

#if DXFOREST_ENABLE_AUDIO
// Vegetation brush thresholds, in player-wake pushed bones: below the minimum
// the contact is a twig, not a rustle; the gain saturates at the full count.
static constexpr uint32_t kLeafBrushMinBones  = 40;
static constexpr uint32_t kLeafBrushFullBones = 4000;

void ForestElement::updateAudio(float deltaTime)
{
  if(!m_audio.isActive())
    return;

  // Only the first m_aircraftFleetCount entries are flown and drawn.
  const size_t fleetCount = std::min<size_t>(m_renderer.m_aircraftFleetCount, m_renderer.m_aircraftFleet.size());

  // ---- Listener ----------------------------------------------------------
  glm::dvec3 eye, center, up;
  g_cameraManip->getLookat(eye, center, up);
  const glm::vec3 eyeF = glm::vec3(eye);
  // Keeps the previous direction when eye and center coincide.
  static glm::vec3 s_listenerForward = glm::vec3(0.0f, 0.0f, -1.0f);
  const glm::vec3  lookDir           = glm::vec3(center - eye);
  const float      lookLen           = glm::length(lookDir);
  if(lookLen > 1e-6f)
    s_listenerForward = lookDir / lookLen;
  const glm::vec3 forward = s_listenerForward;

  // Listener velocity, for doppler. Differentiated from the pose rather than
  // taken from the player, because in aircraft and recorded-path modes the
  // camera is not the player and the ear follows the camera.
  static glm::vec3 s_previousEye    = eyeF;
  static bool      s_hasPreviousEye = false;
  glm::vec3        listenerVelocity(0.0f);
  if(s_hasPreviousEye && deltaTime > 1e-4f)
  {
    listenerVelocity = (eyeF - s_previousEye) / deltaTime;
    // A mode switch or a config-driven teleport shows up here as a single
    // enormous frame velocity, which would smear every voice in the mix
    // through a doppler sweep. Anything past a fast aircraft is a jump, not
    // motion.
    constexpr float kMaxListenerSpeed = 400.0f;
    if(glm::length(listenerVelocity) > kMaxListenerSpeed)
      listenerVelocity = glm::vec3(0.0f);
  }
  s_previousEye    = eyeF;
  s_hasPreviousEye = true;

  m_audio.setListener(eyeF, forward, glm::vec3(up), listenerVelocity);

  // ---- Terrain under the feet -------------------------------------------
  // The terrain under the eye (type, height, standing water); props the player
  // stands on (rocks, logs) are not heard. Sampled once and reused for both the
  // footfall and the vegetation test.
  uint32_t terrainType  = terraingen::eGroundWithoutVegetation;
  float    groundHeight = 0.0f;
  float    waterDepth   = 0.0f;
  if(m_renderer.m_terrain.samples.sizeX > 0)
  {
    const terraingen::TerrainSample sample = m_renderer.m_terrain.getFromAbsoluteCoordinates(float(eye.x), float(eye.z));
    terrainType  = uint32_t(sample.terrainType);
    groundHeight = sample.height;
    // Standing water is a baked field, not a terrain type, so it has to be asked
    // for separately -- see Terrain::standingWaterDepthAt.
    waterDepth = m_renderer.m_terrain.standingWaterDepthAt(float(eye.x), float(eye.z));
  }

  // Vertical context. Birds fade out with height above the terrain (they
  // belong to the forest floor); the wind bed grows with ABSOLUTE altitude
  // (a ridge is windy because of where it is). Both are pushed every frame in
  // every mode -- ambience is not walk-mode furniture.
  m_audio.setListenerAltitude(float(eye.y) - groundHeight, float(eye.y));

  // ---- Player events -----------------------------------------------------
  const Player::AudioEvents& ev = m_input.player.audioEvents();
  if(m_input.player.isWalkMode())
  {
    // Footfalls are placed at the feet, not at the eye: at a 2 m stand height
    // the difference is audible as elevation once the listener is spatialized.
    const glm::vec3 feet = eyeF - glm::vec3(0.0f, float(m_input.player.getCurrentHeight()), 0.0f);

    for(uint32_t i = 0; i < ev.footfalls; ++i)
      m_audio.playFootstep(terrainType, waterDepth, ev.footfallIntensity, ev.crouchAmount, feet);

    if(ev.jumped)
      m_audio.playJump(feet);
    if(ev.landed)
    {
      m_audio.playLanding(ev.landingSpeed, ev.landingFallHeight, feet);
      // Feet hit ground as well as the player grunting, and the two carry
      // different information: the grunt is the effort, the footstep is the
      // SURFACE. Landing on rock and landing in mud should not sound alike,
      // and only the terrain-typed footstep bank knows the difference.
      // Intensity is driven from the impact rather than from gait speed --
      // arriving from a height is not a walking pace.
      const float landIntensity = std::min(1.0f, 0.5f + ev.landingSpeed / 12.0f);
      // Not softened by crouch: landing is not a choice about how quietly to
      // move, and a crouched landing is if anything harder.
      m_audio.playFootstep(terrainType, waterDepth, landIntensity, 0.0f, feet);
    }
    if(ev.climbed)
      m_audio.playClimb(feet);

    // Vegetation brushing past, triggered on footfalls (the stride is the
    // clock; a timer would keep rustling after the player stops). Contact comes
    // from the player wake's capsule-vs-bone test, not the terrain type. Below
    // kLeafBrushMinBones it is a twig, not a rustle; the gain saturates at
    // kLeafBrushFullBones so the range separates thin from dense cover.
    const uint32_t pushedBones = m_renderer.m_forestDx12.getPlayerWakePushedBones();
    if(ev.footfalls > 0 && ev.brushingVegetation && pushedBones > kLeafBrushMinBones)
    {
      const float intensity = std::min(1.0f, float(pushedBones) / float(kLeafBrushFullBones));
      m_audio.playLeafBrush(feet, intensity);
    }

    // Sliding down ground too steep to stand on. A level, pushed every frame;
    // when the slope releases, the grains already playing finish on their fades.
    m_audio.setSliding(ev.sliding, ev.slideSpeed, terrainType, feet);
  }
  else
  {
    // Not in walk mode: make sure the scrape is not left running from the
    // last time the player was on foot.
    m_audio.setSliding(false, 0.0f, terrainType, eyeF);

    // Foliage still brushes past off foot. Without a stride, contact is the
    // clock (rate-limited in playLeafBrush), gated on movement because contact
    // is a level: hovering in a canopy must not rustle forever.
    constexpr float kLeafBrushMinSpeed = 1.0f;

    const uint32_t pushedBones = m_renderer.m_forestDx12.getPlayerWakePushedBones();
    if(pushedBones > kLeafBrushMinBones && m_renderer.m_playerWake.speed() > kLeafBrushMinSpeed)
    {
      const float intensity = std::min(1.0f, float(pushedBones) / float(kLeafBrushFullBones));
      m_audio.playLeafBrush(eyeF, intensity);
    }
  }

  // ---- Ambience ----------------------------------------------------------
  // Wind strength is the scene's own, normalized against the audio's reference
  // for a strong breeze (audio::kStrongWindMps); the bed saturates above it.
  const float windStrength = m_renderer.m_windDx12.getWindParams().globalWindStrength / audio::kStrongWindMps;
  // Canopy enclosure: how much vegetation is AROUND the listener, sampled on a
  // ring rather than at the point underfoot.
  //
  // A point sample fails exactly where it is most noticeable -- a forest
  // trail is classified as road, so stepping onto one would drop the canopy
  // to zero while the trees are still a couple of meters away on either side.
  // The ring keeps a narrow path enclosed and still opens up in a real
  // clearing, which is the distinction that matters.
  //
  // Still a proxy: the true quantity is how much canopy is overhead, which
  // only the forest instance data knows. But it is a proxy that fails in the
  // right direction.
  const auto vegetationWeight = [](uint32_t type) -> float {
    switch(type)
    {
      case terraingen::eHighVegetation:
        return 1.0f;
      case terraingen::eMediumVegetation:
        return 0.6f;
      case terraingen::eLowVegetation:
        return 0.3f;
      default:
        return 0.0f;
    }
  };

  float canopyDensity = 0.0f;
  if(m_renderer.m_terrain.samples.sizeX > 0)
  {
    const audio::AmbienceSettings& amb          = m_audio.settings().ambience;
    float                          ring         = 0.0f;
    constexpr int32_t              kRingSamples = 8;
    for(int32_t i = 0; i < kRingSamples; ++i)
    {
      const float angle = (glm::two_pi<float>() * float(i)) / float(kRingSamples);
      const float sx    = float(eye.x) + std::cos(angle) * amb.canopySampleRadius;
      const float sz    = float(eye.z) + std::sin(angle) * amb.canopySampleRadius;
      ring += vegetationWeight(uint32_t(m_renderer.m_terrain.getFromAbsoluteCoordinates(sx, sz).terrainType));
    }
    ring /= float(kRingSamples);

    const float centerCover = vegetationWeight(terrainType);
    const float target      = amb.canopyCenterWeight * centerCover + (1.0f - amb.canopyCenterWeight) * ring;

    // Smoothed: the terrain classes have hard edges, and walking out of the
    // trees should be a transition rather than a switch.
    static float s_canopySmoothed = 0.0f;
    const float  alpha            = 1.0f - std::exp(-deltaTime / std::max(0.05f, amb.canopySmoothTime));
    s_canopySmoothed += (target - s_canopySmoothed) * alpha;
    canopyDensity = s_canopySmoothed;
  }
  m_audio.setWindState(windStrength, canopyDensity);
  // The scene's audio gust parameters (stored on WindDx12::WindParams; no
  // shader reads them) shape the bed's gust envelope.
  const WindDx12::WindParams& windParams = m_renderer.m_windDx12.getWindParams();
  m_audio.setWindField(windParams.turbulenceScale, windParams.turbulenceStrength);

  // Downwash: the strongest push of air onto the listener among the craft
  // within downwashWindRadius.
  // Uses the ALTITUDE-COUPLED emitter strength rather than the engine load --
  // this is about what reaches the ground, which is exactly what the emitter
  // value already models.
  float downwash = 0.0f;
  {
    const auto accumulate = [&](const glm::dvec3& craftPos, float strength) {
      const float distance = float(glm::length(craftPos - eye));
      const float reach    = m_audio.settings().ambience.downwashWindRadius;
      if(distance < reach)
        downwash = std::max(downwash, strength * (1.0f - distance / reach));
    };
    if(m_input.player.isAircraftMode())
    {
      const Aircraft& ac = m_input.player.getAircraft();
      accumulate(ac.getPosition(), ac.getDownwashStrength());
    }
    if(m_renderer.m_enableAircraftFleet)
    {
      for(size_t i = 0; i < fleetCount; ++i)
        accumulate(m_renderer.m_aircraftFleet[i].pos, m_renderer.m_aircraftFleet[i].aircraft.getDownwashStrength());
    }
  }
  m_audio.setDownwashWind(downwash);

  // ---- Aircraft ----------------------------------------------------------
  // Every craft in the world is submitted; AudioSystem gives generator voices
  // to the nearest few and silences the rest. Not gated on the player being in
  // aircraft mode -- the fleet is overhead whatever the player is doing, and
  // hearing it pass while walking or flying is most of what it is there for.
  m_audio.beginAircraftFrame();

  if(m_input.player.isAircraftMode())
  {
    const Aircraft& ac = m_input.player.getAircraft();
    m_audio.submitAircraft(0, glm::vec3(ac.getPosition()), glm::vec3(ac.getVelocity()), ac.getDriveLoad(),
                           float(ac.config.downwashFrequency));
  }

  if(m_renderer.m_enableAircraftFleet)
  {
    for(size_t i = 0; i < fleetCount; ++i)
    {
      const Renderer::FleetAircraft& member = m_renderer.m_aircraftFleet[i];
      // pos/vel rather than the embedded Aircraft's own accessors: the fleet
      // is driven through updateExternalMotion, and these are the authored
      // trajectory the renderer actually places the model on.
      // Craft ids: 0 is the flown craft, fleet member i is i + 1.
      m_audio.submitAircraft(uint32_t(i + 1), glm::vec3(member.pos), glm::vec3(member.vel),
                             member.aircraft.getDriveLoad(), float(member.aircraft.config.downwashFrequency));
    }
  }

  m_audio.endAircraftFrame();

  // ---- Spells in flight ---------------------------------------------------
  // A looping air rush per projectile, positioned and given its velocity so
  // the engine's doppler does the work. Main spells only: an explosion throws
  // 32 shrapnel fragments, and giving each of those a rush voice would turn
  // every impact into a swarm.
  // Paused spells stop aging, so their rush would hold; submitting none fades it.
  m_audio.beginSpellFrame();
  if(m_renderer.m_animate)
  {
    for(const Renderer::AnimatedLight& light : m_renderer.m_animatedLights)
    {
      if(light.canExplode)
        m_audio.submitSpellInFlight(light.spellId, light.light.position, light.velocity, light.maxLifetime - light.lifetime);
    }
  }
  m_audio.endSpellFrame();

  m_audio.update(deltaTime, m_renderer.settings().timeOfDay);
}
#endif  // DXFOREST_ENABLE_AUDIO


void ForestElement::setFullscreen(bool enable)
{
  if(!m_app)
    return;

  GLFWwindow* window = m_app->getWindowHandle();
  if(!window || enable == m_isFullscreen)
    return;

  if(enable)
  {
    glfwGetWindowPos(window, &m_windowedPos[0], &m_windowedPos[1]);
    glfwGetWindowSize(window, &m_windowedSize[0], &m_windowedSize[1]);

    GLFWmonitor*       monitor = getWindowMonitor(window);
    const GLFWvidmode* mode    = monitor ? glfwGetVideoMode(monitor) : nullptr;
    if(!monitor || !mode)
      return;

    glfwSetWindowMonitor(window, monitor, 0, 0, mode->width, mode->height, mode->refreshRate);
  }
  else
  {
    glfwSetWindowMonitor(window, nullptr, m_windowedPos[0], m_windowedPos[1], m_windowedSize[0], m_windowedSize[1], 0);
  }

  m_isFullscreen        = enable;
  m_hideUiForFullscreen = enable;
}

void ForestElement::updateMouseCapture()
{
  GLFWwindow* window = m_app ? m_app->getWindowHandle() : nullptr;
  if(!window)
    return;

  // A look-drag started on the scene keeps the pointer captured until the
  // button is released, so the drag never runs into a window edge or another
  // window. It also ends when the window loses focus.
  if(!ImGui::IsMouseDown(ImGuiMouseButton_Left) || !glfwGetWindowAttrib(window, GLFW_FOCUSED))
    m_lookDragArmed = false;
  const bool lookDrag = m_lookDragArmed && (m_mouseCaptured || ImGui::IsMouseDragging(ImGuiMouseButton_Left, 1.0F));

  const bool wanted = isUiHiddenForFullscreen() || lookDrag;
  if(wanted == m_mouseCaptured)
    return;

  // GLFW_CURSOR_DISABLED hides the pointer and hands us unbounded virtual
  // motion, which is what a mouse-look wants: no edge to run into, and no
  // cursor to lose over the scene.  GLFW restores the cursor on its own when
  // the window loses focus, and puts it back where it was when we return to
  // GLFW_CURSOR_NORMAL, so Alt+Tab and Esc both behave.
  glfwSetInputMode(window, GLFW_CURSOR, wanted ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
  m_mouseCaptured = wanted;
  m_captureSettleFrames = wanted ? 3 : 0;

  // The manipulator turns *displacements* into rotation, and it only latches
  // its reference position on a mouse click, which a captured mouse never
  // delivers.  Re-anchor it (and the inertia filter) on the position the
  // cursor had when capture started, or the first captured frame would rotate
  // by the distance between here and wherever the last drag ended.
  if(wanted)
  {
    const ImVec2 mousePos    = ImGui::GetMousePos();
    m_input.smoothedMousePos = {mousePos.x, mousePos.y};
    m_input.hasSmoothedMouse = true;
    if(g_cameraManip)
      g_cameraManip->setMousePosition({mousePos.x, mousePos.y});
  }
}


bool ForestElement::saveImageToFile(const std::filesystem::path& imageSavePathIn, const char* defaultExtension)
{
  // Preserve a typed suffix: "shot.v2" becomes "shot.v2.png".
  std::filesystem::path imageSavePath = imageSavePathIn;
  if(!nvutils::extensionMatches(imageSavePath, ".png") && !nvutils::extensionMatches(imageSavePath, ".jpg")
     && !nvutils::extensionMatches(imageSavePath, ".jpeg") && !nvutils::extensionMatches(imageSavePath, ".bmp")
     && !nvutils::extensionMatches(imageSavePath, ".hdr"))
    imageSavePath += defaultExtension;

  glm::uvec2   size{};
  dx12::Image* image = getVideoCaptureSourceImage(*this, size);

  LOGI("Saving image to %s\n", nvutils::utf8FromPath(imageSavePath).c_str());
  bool    saved = false;
  HRESULT result =
      image && *image && (image->format == DXGI_FORMAT_R16G16B16A16_FLOAT || image->format == DXGI_FORMAT_R32G32B32A32_FLOAT) ?
          S_OK :
          E_INVALIDARG;
  if(SUCCEEDED(result))
  {
    m_app->getQueueTimeline()->waitIdle();
    result = m_app->getDevice()->GetDeviceRemovedReason();
  }
  if(SUCCEEDED(result))
  {
    const auto                    footprint = nvdx12::imageSubresourceFootprint(*image, 0);
    const CD3DX12_HEAP_PROPERTIES heap(D3D12_HEAP_TYPE_READBACK);
    const auto                    desc = CD3DX12_RESOURCE_DESC::Buffer(footprint.totalBytes);
    nvdx12::Buffer                readback{};
    result = m_app->getDevice()->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST,
                                                         nullptr, IID_PPV_ARGS(&readback.buffer));
    if(SUCCEEDED(result))
    {
      readback.bufferSize             = footprint.totalBytes;
      readback.memoryUsage            = nvdx12::MemoryUsage::eHostReadback;
      ID3D12GraphicsCommandList7* cmd = m_app->createTempCmdList();
      result                          = cmd ? S_OK : E_FAIL;
      if(SUCCEEDED(result))
      {
        const D3D12_BARRIER_LAYOUT entryLayout = image->layout;
        nvdx12::cmdCopyImageToBuffer(cmd, *image, readback, 0);
        if(entryLayout != D3D12_BARRIER_LAYOUT_UNDEFINED)
          nvdx12::cmdImageBarrier(cmd, *image, entryLayout);
        result = m_app->submitAndWaitTempCmdList(cmd);
      }
      if(SUCCEEDED(result))
      {
        void* pixels = nullptr;
        result       = readback.buffer->Map(0, nullptr, &pixels);
        if(SUCCEEDED(result))
        {
          const auto& layout = footprint.footprint;
          saved = capture::saveImage(imageSavePath, layout.Footprint.Width, layout.Footprint.Height, layout.Footprint.RowPitch,
                                     image->format == DXGI_FORMAT_R16G16B16A16_FLOAT ? capture::PixelFormat::eRgba16Float :
                                                                                       capture::PixelFormat::eRgba32Float,
                                     static_cast<const uint8_t*>(pixels) + layout.Offset);
          const D3D12_RANGE noWrite{0, 0};
          readback.buffer->Unmap(0, &noWrite);
        }
      }
    }
  }
  if(FAILED(result))
    LOGE("Screenshot readback failed (0x%08X)\n", unsigned(result));
  showFileStatus(saved ? "Image saved" : "Could not save image", imageSavePath, !saved,
                 saved ? "" : "Check the destination folder, available disk space, and the log for details.");
  return saved;
}

// DXFOREST_LOADER_PROBE reports device loss with the active loading stage and
// splash-frame index, and counts the frames painted during each stage.
void ForestElement::probeLoaderDeviceLiveness()
{
  static const bool kEnabled = std::getenv("DXFOREST_LOADER_PROBE") != nullptr;
  if(!kEnabled || m_app == nullptr || m_renderer.m_context == nullptr)
    return;

  static constexpr uint32_t kNoStage    = 0xFFFFFFFFu;
  static uint32_t           lastStage   = kNoStage;
  static uint64_t           stageFrames = 0;
  static bool               reported    = false;

  const uint32_t stageNow = m_loaderStageInProgress.load(std::memory_order_relaxed);
  if(stageNow != lastStage)
  {
    if(lastStage != kNoStage)
      LOGI("[loader-probe] stage %u painted %llu splash frames\n", lastStage, static_cast<unsigned long long>(stageFrames));
    lastStage   = stageNow;
    stageFrames = 0;
  }
  ++stageFrames;

  if(reported)
    return;

  // checkDeviceRemoved logs the removal reason and the DRED report itself; a
  // lost fence also reads UINT64_MAX, so that sentinel counts as a loss too.
  const uint64_t counter = m_renderer.m_context->completedValue();
  const bool     lost = m_renderer.m_context->checkDeviceRemoved() || (counter == std::numeric_limits<uint64_t>::max());
  if(lost)
  {
    reported = true;
    LOGE("[loader-probe] device lost during stage %u, splash frame %llu of that stage (fence %llu)\n", stageNow,
         static_cast<unsigned long long>(stageFrames), static_cast<unsigned long long>(counter));
  }
}

// Bundles the references the UI code (app_ui_*.cpp) needs into the UiVariant
// every panel and the menu toolbar receive.
UiVariant ForestElement::makeUiVariant()
{
  return UiVariant{this,
                   m_app,
                   m_renderer,
                   m_input,
#if DXFOREST_ENABLE_AUDIO
                   m_audio,
#endif
                   m_videoCaptureSystem,
                   m_isFullscreen,
                   m_hideUiForFullscreen,
                   m_pendingFullscreen,
                   m_pendingFullscreenTarget,
                   m_timeOfDayPlaying,
                   m_timeOfDayCycleDuration,
                   m_showQuickControls,
                   m_showAdvanced,
                   m_showKeyBindings,
                   m_hideControlsInFullscreen,
                   m_advancedSearchBuf};
}

void ForestElement::onUpdate()
{
#if DXFOREST_ENABLE_AUDIO
  // nvapp skips onUIRender, and with it updateAudio, while the window is
  // minimized: fade the buses out so the looping generators (spell rush,
  // drives) do not hold their last gain until the window comes back.
  GLFWwindow* window    = m_app != nullptr ? m_app->getWindowHandle() : nullptr;
  const bool  iconified = window != nullptr && glfwGetWindowAttrib(window, GLFW_ICONIFIED) == GLFW_TRUE;
  if(iconified != m_audio.isSuspended())
    m_audio.setSuspended(iconified);
#endif  // DXFOREST_ENABLE_AUDIO
}

void ForestElement::onUIRender()
{
  finalizeVideoCaptureIfCloseRequested(*this);

  // ----- Splash + threaded renderer init ---------------------------------
  // The worker thread runs the heavy init stages off-main; this body just
  // paints the splash + log overlay every frame and polls the worker's
  // atomic "done" flag.  m_loaderKickoffFrames forces one full splash
  // paint *before* the worker is spawned, so the user always sees the
  // splash before any stage starts (even the very fast ones).
  //
  // Queue safety: the worker prepares GPU work, but submissions and idle
  // waits are handed synchronously to this main thread, which owns the
  // queue (except an uploader batch past its 4 GiB flush size, which submits
  // from the loader thread; D3D12 serializes submissions to a queue).
  if(m_loaderActive)
  {
    // Drain every pending handoff, then pace the splash.
    //
    // The pacing is load-bearing, not cosmetic: unpaced, this loop submits
    // empty frames as fast as the driver accepts them -- thousands per second
    // for the whole load -- and the device is eventually lost. The splash has
    // nothing to animate faster than the log scrolls, so park until either the
    // next handoff arrives or the frame budget expires. Waking on the handoff
    // is what keeps this free: the loader never waits on the frame budget.
    bool pumped = false;
    while(LoadingScreen::instance().pumpMainThreadDispatch())
      pumped = true;
    if(!pumped)
      LoadingScreen::instance().waitForMainThreadTask(std::chrono::milliseconds(16));

    probeLoaderDeviceLiveness();

    const uint32_t totalStages  = uint32_t(Renderer::InitStage::kCount);
    const uint32_t stageRaw     = m_loaderStageInProgress.load(std::memory_order_relaxed);
    const uint32_t currentStage = std::min(stageRaw, totalStages > 0 ? totalStages - 1 : 0);
    // kCount ("Almost ready") once every stage finished; a failed load keeps the stage that stopped.
    const uint32_t labelStage = std::min(stageRaw, totalStages);

    // Progress weighted by each stage's approximate share of a warm-cache
    // load, so the bar tracks wall-clock time rather than stage count; the
    // weights only need to be roughly right. Indexed by Renderer::InitStage.
    static constexpr float kStageWeights[uint32_t(Renderer::InitStage::kCount)] = {
        0.001f,   // kAlloc
        0.0001f,  // kBuffers
        0.940f,   // kScene: the bulk; createScene reports sub-progress across it
        0.011f,   // kRtxPipe
        0.001f,   // kAuxPipes
        0.001f,   // kSky
        0.045f,   // kAccel
        0.001f,   // kGBuffer
    };
    float totalWeight      = 0.0f;
    float cumulativeBefore = 0.0f;
    for(uint32_t i = 0; i < totalStages; ++i)
    {
      if(i < currentStage)
        cumulativeBefore += kStageWeights[i];
      totalWeight += kStageWeights[i];
    }
    const float subProgress   = (stageRaw >= totalStages) ? 1.0f : m_renderer.getLoaderSubProgress();
    const float currentWeight = (stageRaw >= totalStages) ? 0.0f : kStageWeights[currentStage] * subProgress;
    const float progress = (totalWeight > 0.0f) ? std::clamp((cumulativeBefore + currentWeight) / totalWeight, 0.0f, 1.0f) : 1.0f;

    // We *defer* drawFullscreen below until we know we're not in the
    // finalize frame: when the worker is done we destroy the splash
    // texture in this same onUIRender, which releases the heap slot the
    // splash's ImTextureID points at. Recording an AddImage(splash) into
    // this frame's draw list and *then* releasing the slot would leave
    // ImGui sampling a freed descriptor at ImGui_ImplDX12_RenderDrawData
    // time.

    if(m_loaderKickoffFrames > 0)
    {
      // First frame: paint the splash, do nothing else.  On the next
      // onUIRender the kickoff counter hits zero and we spawn the worker.
      LoadingScreen::instance().drawFullscreen(loaderStageLabel(labelStage), progress);
      --m_loaderKickoffFrames;
      return;
    }

    // Deferred startup config, opened only after the kickoff frame has been
    // presented so the modal dialog sits over the splash, not a black window.
    if(m_awaitingConfig)
    {
      m_awaitingConfig = false;
      if(!m_configChooser())
      {
        // Canceled, or the chosen config could not be applied (the chooser
        // has then already requested exit with an error code, which the
        // request below does not override). Loading a default scene the user
        // never asked for would be worse than closing, so stop here and let
        // the normal teardown run -- nothing has been staged yet, so there is
        // nothing to unwind.
        m_loaderActive = false;
        m_renderer.requestExit(0, "startup configuration dialog canceled");
        if(m_app != nullptr)
          m_app->close();
        return;
      }
      // Re-apply onAttach's HDR compositing default: on this path the config
      // was applied after onAttach and overwrote it.
      m_renderer.m_hdrCompositing = m_renderer.m_hdrDisplay || m_renderer.m_hdrCompositing;

#if DXFOREST_ENABLE_AUDIO
      // Audio waited for this moment for two reasons: onAttach had no config to
      // read the settings from, and opening the device before the dialog above
      // would have wedged it in a multi-threaded COM apartment (see initAudio).
      initAudio();
#endif  // DXFOREST_ENABLE_AUDIO

      // Config is applied; the renderer can now be told what to build.
      m_renderer.beginStagedInit(m_pendingInitInfo);
      LoadingScreen::instance().drawFullscreen(loaderStageLabel(labelStage), progress);
      return;
    }

    // Spawn the worker thread on the first frame after the kickoff.
    // m_loaderThread.joinable() is the simplest "did we start it yet?"
    // check; it stays false until std::thread is constructed and flips
    // back to false only on join().
    if(!m_loaderThread.joinable())
    {
      LoadingScreen::instance().drawFullscreen(loaderStageLabel(labelStage), progress);
      LoadingScreen::instance().beginMainThreadDispatch();
      // nvapp skips onUIMenu / onUIRender while minimized, and both pump the
      // loader's main-thread handoffs; without this a minimized window stalls the load.
      if(m_app != nullptr)
        m_app->setRenderWhileMinimized(true);
      m_loaderThread = std::thread([this]() {
        const uint32_t total    = uint32_t(Renderer::InitStage::kCount);
        bool           finished = true;
        for(uint32_t s = 0; s < total; ++s)
        {
          // Publish the stage we are about to start so the splash banner
          // can label it.  Memory order is "relaxed" because the only
          // consumer (the main thread) just reads it for display.
          m_loaderStageInProgress.store(s, std::memory_order_relaxed);
          try
          {
            m_renderer.runInitStage(Renderer::InitStage(s));
          }
          catch(const std::exception& e)
          {
            // Nothing above this thread would log it: an exception escaping the
            // worker terminates the process before the main thread can say why.
            LOGE("Loading failed during stage %u: %s\n", s, e.what());
            m_renderer.requestExit(1, "loading failed");
          }
          catch(...)
          {
            LOGE("Loading failed during stage %u with a non-standard exception\n", s);
            m_renderer.requestExit(1, "loading failed");
          }

          // A stage can decide the run cannot continue (e.g. the device lacks
          // descriptor-heap support). Every later stage would then build on
          // half-initialized state, so stop here and let the main thread close
          // the app through the normal teardown. A window close cancels the
          // remaining stages the same way.
          if(m_renderer.m_exitRequested || m_loaderCancelRequested.load(std::memory_order_acquire))
          {
            finished = false;
            break;
          }
        }
        // Report 100% by parking at totalStages when every stage ran (a
        // stopped load keeps its stage for the error frame's label), then flip
        // the done flag with release semantics so the main thread's acquire
        // load synchronizes every prior write (descriptors, BLASes, pipeline
        // handles, ...) against its joiner.
        if(finished)
          m_loaderStageInProgress.store(total, std::memory_order_relaxed);
        m_loaderDone.store(true, std::memory_order_release);
      });
      return;
    }

    // Worker still running -- repaint the splash, wait for the next frame.
    if(!m_loaderDone.load(std::memory_order_acquire))
    {
      LoadingScreen::instance().drawFullscreen(loaderStageLabel(labelStage), progress);
      return;
    }

    // Worker finished.  Joining is mandatory: it makes the std::thread
    // destructor happy (an un-joined joinable thread terminates the
    // process) and synchronizes the worker's writes into this thread.
    if(m_loaderThread.joinable())
      m_loaderThread.join();
    LoadingScreen::instance().endMainThreadDispatch();
    if(m_app != nullptr)
      m_app->setRenderWhileMinimized(false);

    // A stage gave up (see the break in the worker above). Nothing below this
    // point is safe -- the deferred onResize walks G-buffer and RT-binding
    // state that was never built -- so close the app and let the normal
    // teardown run. The LOGE that explains why is in the console and the log
    // file. This last frame still draws the splash; the window closes right
    // after it.
    if(m_renderer.m_exitRequested || m_loaderCancelRequested.load(std::memory_order_acquire))
    {
      LoadingScreen::instance().drawFullscreen(loaderStageLabel(labelStage), progress);
      m_loaderActive = false;
      app_resources::setWindowChromeLoading(m_app ? m_app->getWindowHandle() : nullptr, false);
      if(m_app != nullptr)
        m_app->close();
      return;
    }

    // Run the deferred initial onResize on the main thread.  At this
    // point the worker is gone and queue ownership is back to the ordinary
    // application render loop. onResize ->
    // reallocateGBuffers -> populateRtBindings refreshes the RT
    // binding buffer's G-buffer slot indices to match the freshly
    // resized attachments; without this the very first frame after
    // loading would write/sample through stale heap slots and produce
    // garbage. The RT pipeline reads these slots directly, so stale heap
    // entries are visible as bad pixels instead of validation noise.
    {
      dx12::ScopeCommandList cmd(*m_renderer.m_context);
      const glm::uvec2       viewportSize = m_app ? m_app->getViewportSize() : glm::uvec2{1, 1};
      this->onResize(cmd, viewportSize);
    }

    // Only now that the worker thread is gone: the frame-generation callback
    // reads G-buffer and DLSS resources the worker was still building, and
    // from here on no other thread touches the queue.
    installFrameGenerationCallback();

    // Drain the device before tearing down the splash texture: ImGui
    // sampled its descriptor up to the previous frame, and releasing the
    // slot and the resource while that frame may still run is a
    // use-after-free on the GPU. Cheap here (one frame in flight, and the
    // worker already drained the queue stage by stage).
    if(m_renderer.m_context != nullptr)
    {
      m_renderer.m_context->waitIdle();
      if(m_renderer.m_context->checkDeviceRemoved())
      {
        LOGE("Device-lost checkpoint failed in ForestElement::onUIRender splash-teardown wait\n");
      }
    }
    LoadingScreen::instance().destroySplashTexture();

    // Loader is done -- restore the title-bar buttons / resize edge
    // / WndProc that we locked during onAttach. Doing this here
    // (rather than later in the normal UI path) means the chrome
    // becomes interactive on the very same frame the splash
    // disappears, with no visible delay.
    app_resources::setWindowChromeLoading(m_app ? m_app->getWindowHandle() : nullptr, false);

    m_loaderActive               = false;
    m_postLoadRenderWarmupFrames = 2;
    LOGI("Loading complete.\n");
    // Wall-clock total for the launch: D3D12 / Streamline / NGX bring-up
    // plus the asset load, excluding any time the user spent in the config
    // dialog. The per-phase ScopedTimers break this down, but they are
    // scattered far up the log by the time the app is up, so state the
    // total once here -- this is the frame the UI becomes interactive on.
    LOGI("Startup complete in %.2f s.\n", LoadingScreen::secondsSinceStartupBegin());
    // Fall through so this frame still draws the normal UI.
  }

  // First frame after loading completes: snapshot the current
  // post-init state so the Reset button in Quick controls / Advanced has a
  // well-defined target to restore. We do it here (rather than in
  // onAttach) because configureRendererFromConfig and the multi-stage
  // renderer init both run after the JSON applyUiParameters call --
  // a snapshot taken before that would miss CLI overrides
  // (--forcedresolution etc.) and the renderer's own
  // post-construction adjustments.
  if(!m_initialSnapshotCaptured && m_renderer.m_config)
  {
    // Before the snapshot: the renderer init reset the scatter runtime values
    // from the top-level scatter keys, which would discard saved UI edits.
    m_renderer.m_config->applyPostInitSections(*this);
    m_renderer.m_config->captureInitialSnapshot(*this);
    m_initialSnapshotCaptured = true;
  }

  // ----- Normal per-frame UI ---------------------------------------------
  // Thin orchestrator: per-frame glue lives in updateUiFrameState
  // (delta-time, video-capture tick, fullscreen) and the three window
  // bodies live in drawQuickControlsWindow / drawAdvancedWindow /
  // drawViewportWindow. Each callee handles its own ENABLE_EXEC_UI and
  // hideUiForFullscreen guards so the call sites here stay
  // unconditional.
  UiVariant ctx = makeUiVariant();

  // A DLSS failure in Renderer::render dropped the beauty mode to Off; the
  // render targets keep the DLSS input size until this resize. The resize also
  // re-creates a DLSS feature whose depth type no longer matches "Use HW depth",
  // which the config, bench variants and Frame Generation change outside the
  // DLSS controls (Renderer::render turns it on while Frame Generation runs,
  // after this frame's resizes).
  const bool dlssDepthTypeStale =
      m_renderer.dlssUpscaleActive()
      && m_renderer.dlss().rayReconstruction.featureDepthTypeDiffers(m_renderer.settings().dlssUseHwDepth);
  if((m_renderer.m_dlssModeDemoted || dlssDepthTypeStale) && m_renderer.isInitialized())
  {
    m_renderer.m_dlssModeDemoted = false;
    dx12::ScopeCommandList cmd(*m_renderer.m_context);
    onResize(cmd, {~0u, ~0u});
  }

  // First, before any window draws: a recompile requested last frame runs now,
  // while that frame's notice is on screen, and the viewport below then picks
  // up the reallocated images before ImGui::Render captures the draw data.
  runPendingRecompile();
  // After the recompile, so a variant switch never measures a frame that waits on one.
  if(m_bench && m_initialSnapshotCaptured && m_renderer.isInitialized())
    m_bench->tick(*this);
  updateMouseCapture();
  updateUiFrameState(ctx);
  drawQuickControlsWindow(ctx);
  drawAdvancedWindow(ctx);
  drawViewportWindow(ctx);
  // Last, so a request made by any of the windows above shows its notice in
  // this very frame.
  drawRecompileNotice();
  drawFileStatus(ctx);
}

ForestElement::RecompileRequest ForestElement::allPipelines()
{
  RecompileRequest all;
  all.rayTracing = true;
  all.aux        = true;
  all.terrain    = true;
  all.froxel     = true;
  all.wind       = true;
  all.forest     = true;
  return all;
}

void ForestElement::requestPipelineRecompile(const RecompileRequest& request)
{
  m_pendingRecompile.rayTracing |= request.rayTracing;
  m_pendingRecompile.aux |= request.aux;
  m_pendingRecompile.terrain |= request.terrain;
  m_pendingRecompile.froxel |= request.froxel;
  m_pendingRecompile.wind |= request.wind;
  m_pendingRecompile.forest |= request.forest;
  m_pendingRecompile.resetAccumulation |= request.resetAccumulation;
  if(request.beautyMode)
    m_pendingRecompile.beautyMode = request.beautyMode;
}

// The notice frame: drawn once, on the frame that made the request. The next
// frame's onUIRender does the work while this frame is what is on screen.
// Drawn over the main viewport rather than inside a panel so it also shows in
// fullscreen with the controls hidden.
void ForestElement::drawRecompileNotice()
{
  if(!m_pendingRecompile.any() || m_recompileNoticeShown)
    return;
  m_recompileNoticeShown = true;

  static constexpr const char* kNoticeText = ICON_MS_AUTORENEW "  Recompiling shaders...";

  const ImGuiViewport* viewport = ImGui::GetMainViewport();
  ImGui::SetNextWindowViewport(viewport->ID);
  ImGui::SetNextWindowPos(viewport->GetCenter(), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
  ImGui::SetNextWindowBgAlpha(0.85f);

  // Size the window ourselves instead of asking for AlwaysAutoResize. ImGui
  // hides a window on the frame it is *created* when its size is not set by
  // the API, so it can measure itself first (see "Hide new windows for one
  // frame" in imgui.cpp). This notice lives for exactly one frame per
  // recompile, so that measuring frame would be the whole notice and the
  // first recompile of a run would show nothing. The size below is what the
  // auto-fit would compute -- content plus WindowPadding on both sides, with
  // no decoration to account for.
  const ImVec2 textSize = ImGui::CalcTextSize(kNoticeText);
  const ImVec2 padding  = ImGui::GetStyle().WindowPadding;
  ImGui::SetNextWindowSize(ImVec2(textSize.x + 2.0f * padding.x, textSize.y + 2.0f * padding.y));

  const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs
                                 | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing
                                 | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoMove;
  if(ImGui::Begin("##recompileNotice", nullptr, flags))
  {
    ImGui::TextUnformatted(kNoticeText);
    ImGui::BringWindowToDisplayFront(ImGui::GetCurrentWindow());
  }
  ImGui::End();
}

void ForestElement::runPendingRecompile()
{
  // Not before the notice frame has been presented: it is what stays on
  // screen for the whole stall.
  if(!m_pendingRecompile.any() || !m_recompileNoticeShown || !m_renderer.isInitialized())
    return;

  const RecompileRequest request = m_pendingRecompile;
  m_pendingRecompile             = {};
  m_recompileNoticeShown         = false;

  const Dlss::Mode previousBeautyMode   = m_renderer.dlssBeautyMode();
  const bool       previousRgba32f      = m_renderer.outputIsRgba32f();
  if(request.beautyMode)
    m_renderer.setDlssBeautyMode(*request.beautyMode);
  bool outputPipelinesOk = true;
  if(request.rayTracing)
    outputPipelinesOk &= m_renderer.recompileRayTracingPipelines();
  if(request.aux)
    outputPipelinesOk &= m_renderer.recompileAuxPipelines();

  // A failed pass keeps its previous pipeline, built for the previous output
  // format; switching the G-buffer format under it would make it store
  // through the wrong image format. Stay in the previous mode instead.
  const bool formatChanged = previousRgba32f != m_renderer.outputIsRgba32f();
  if(formatChanged && !outputPipelinesOk)
  {
    LOGE("Shader compilation failed; keeping the previous DLSS mode\n");
    m_renderer.setDlssBeautyMode(previousBeautyMode);
    if(request.rayTracing)
      m_renderer.recompileRayTracingPipelines();
    if(request.aux)
      m_renderer.recompileAuxPipelines();
  }
  if(request.terrain)
    m_renderer.recompileTerrainPipelines();
  if(request.froxel)
    m_renderer.recompileFroxelPipeline();
  if(request.wind)
    m_renderer.m_windDx12.recompilePipeline(m_renderer.m_res);
  if(request.forest && m_renderer.m_forestEnabled)
    m_renderer.m_forestDx12.recompilePipelines(m_renderer.m_res);
  if(request.resetAccumulation)
    m_renderer.m_pushConst.progressiveRenderIndex = 0;

  // The GBuffer format and the DLSS context follow the pipelines, so the
  // resize belongs to the same frame as the recompile. {~0u, ~0u} keeps the
  // current window size; onResize re-derives the render size from it.
  dx12::ScopeCommandList cmd(*m_renderer.m_context);
  onResize(cmd, {~0u, ~0u});
}

void ForestElement::onUIMenu()
{
  finalizeVideoCaptureIfCloseRequested(*this);

  // Second pump site: nvdx12app skips drawFrame (and with it onUIRender)
  // after a failure that closes the application. The loader worker blocks in
  // dispatchToMainThreadAndWait until someone pumps, and onUIMenu runs before
  // the frame-fence wait. No pacing wait here -- that belongs to the site that
  // actually paints a frame.
  if(m_loaderActive)
  {
    while(LoadingScreen::instance().pumpMainThreadDispatch())
      ;
  }

  // While loading, the menu bar holds only "Copy log" (for reporting a stuck
  // load): the panels would read half-built state, and UiGatedDefaultMenu
  // already hides File.
  if(m_loaderActive)
  {
    if(ImGui::MenuItem(ICON_MS_CONTENT_COPY " Copy log"))
    {
      LoadingScreen::instance().copyLogToClipboard();
    }
    return;
  }

  // Fullscreen with hidden controls emits an empty bar (the application shell
  // owns the bar itself) and gives its height back to the work area, which
  // would otherwise leave a gray strip and a scrollbar. The inset is rebuilt
  // every frame, so this undoes itself once menus return.
  if(isUiHiddenForFullscreen())
  {
    static_cast<ImGuiViewportP*>(ImGui::GetMainViewport())->BuildWorkInsetMin.y = 0.0f;
    return;
  }

  // The View menu lets the user toggle the two top-level panels, the key
  // bindings legend and fullscreen.  Sits to the right of the File menu
  // inserted by the default menu element; drawMenuToolbar then adds the
  // centered icon strip (see app_ui.hpp) inside the same menu bar.
  // Note: no top-level "Copy log" entry post-load. That button is only
  // surfaced during loading; the logger element owns the regular log
  // window and its copy/filter controls once initialization completes.
  if(ImGui::BeginMenu("View"))
  {
    ImGui::MenuItem(ICON_MS_TUNE " Quick controls", nullptr, &m_showQuickControls);
    ImGui::MenuItem(ICON_MS_TUNE " Advanced", nullptr, &m_showAdvanced);
    // No shortcut shown where H is a movement key (Workman), which ignores it.
    ImGui::MenuItem(ICON_MS_KEYBOARD " Key bindings", m_input.keyboard.isMovementLetter(ImGuiKey_H) ? nullptr : "H", &m_showKeyBindings);
    ImGui::Separator();

    bool fullscreenChecked = m_isFullscreen;
    if(ImGui::MenuItem(ICON_MS_FULLSCREEN " Fullscreen", "F11", &fullscreenChecked))
    {
      setFullscreen(fullscreenChecked);
    }
    ImGui::MenuItem("Hide controls in fullscreen", nullptr, &m_hideControlsInFullscreen);
    if(ImGui::IsItemHovered())
      ImGui::SetTooltip("Off keeps the panels reachable while fullscreen; the viewport stays borderless either way.");
    ImGui::EndMenu();
  }

  // Same UiVariant as the panels, so the toolbar mutates the same fields.
  UiVariant ctx = makeUiVariant();
  drawMenuToolbar(ctx);
}
