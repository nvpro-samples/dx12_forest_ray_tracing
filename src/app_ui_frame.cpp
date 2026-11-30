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

// Per-frame UI state, viewport presentation and the menu toolbar.

// app_ui.hpp must come first: it defines IMGUI_DEFINE_MATH_OPERATORS
// and then includes imgui.h, a contract downstream headers (nvgui/axis.hpp,
// forest_element.hpp -> imgui_internal.h) rely on.
#include "app_ui.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>

#include <GLFW/glfw3.h>

#include "nvgui/axis.hpp"
#include "nvgui/IconsMaterialSymbols.h"
#include "nvutils/logger.hpp"

#include "app_common.hpp"
#include "forest_element.hpp"
#include "nvutils/camera_manipulator.hpp"

extern std::shared_ptr<nvutils::CameraManipulator> g_cameraManip;

void stopVideoCapture(UiVariant& ctx)
{
  Renderer&           renderer           = ctx.renderer;
  VideoCaptureSystem& videoCaptureSystem = ctx.videoCaptureSystem;

  // Every submitted frame is complete after the wait, so the pending readbacks
  // are encoded before the file is finalized.
  renderer.m_context->waitIdle();
  flushVideoCaptureAfterWait(*ctx.element, renderer.m_context->checkDeviceRemoved());
  videoCaptureSystem.stopAndDestroy(renderer.m_alloc);
  if(videoCaptureSystem.capture.writeFailed())
    LOGE("Video capture failed: %s\n", videoCaptureSystem.capture.lastError().c_str());
  else
    LOGI("Video capture stopped\n");
  reportVideoCaptureStopped(*ctx.element);
}

void updateUiFrameState(UiVariant& ctx)
{
  Renderer&           renderer     = ctx.renderer;
  VideoCaptureSystem& videoCapture = ctx.videoCaptureSystem;
  dxapp::Application* app          = ctx.app;

  if(videoCapture.capture.isActive() && videoCapture.capture.writeFailed())
    stopVideoCapture(ctx);

  // Use one timestep for camera, physics and animation. Capture pins it to the
  // frame rate the encoder started with; otherwise the renderer supplies the
  // live frame time.
  renderer.m_fixedDeltaTimeMs = videoCapture.capture.isActive() ? (1000.0 / videoCapture.capture.fps()) : renderer.m_pinnedDeltaTimeMs;
  renderer.m_deltaTimeMs = renderer.liveDeltaTimeMs();

  if(videoCapture.readbackNeedsDestroy && !videoCapture.capture.isActive())
  {
    renderer.m_context->waitIdle();
    videoCapture.destroyReadback(renderer.m_alloc);
    videoCapture.readbackNeedsDestroy = false;
  }

  if(videoCapture.capture.isActive() && !videoCapture.readback.empty())
  {
    // The frame fence's completed value tells us which submitted frames are
    // done on the GPU; it is queried here because VideoCaptureSystem never
    // waits on the device or queries the fence itself. After a device loss the
    // fence reads UINT64_MAX and no pending readback can be trusted.
    const uint64_t completed = renderer.m_context->completedValue();
    if(completed != UINT64_MAX)
      videoCapture.flushReadback(completed);
  }

  ctx.element->updateCamera(g_cameraManip, ImGui::FindWindowByName("Viewport"));

#if DXFOREST_ENABLE_AUDIO
  // Update audio every frame, including while the cursor is outside the viewport.
  ctx.element->updateAudio(static_cast<float>(renderer.m_deltaTimeMs / 1000.0));
#endif  // DXFOREST_ENABLE_AUDIO

  if(app)
  {
    GLFWwindow* window       = app->getWindowHandle();
    const bool  isFullscreen = window && glfwGetWindowMonitor(window) != nullptr;
    if(!isFullscreen && ctx.hideUiForFullscreen)
    {
      ctx.isFullscreen        = false;
      ctx.hideUiForFullscreen = false;
    }
  }

  if(ctx.pendingFullscreen)
  {
    ctx.pendingFullscreen = false;
    if(ctx.pendingFullscreenTarget != ctx.isFullscreen)
      ctx.element->setFullscreen(ctx.pendingFullscreenTarget);
  }

  // Let text inputs consume Escape before exiting fullscreen.
  if(ctx.isFullscreen && !ImGui::GetIO().WantTextInput && ImGui::IsKeyPressed(ImGuiKey_Escape, false))
  {
    ctx.element->setFullscreen(false);
  }

  // Toggle once per press, outside text input.
  if(!ImGui::GetIO().WantTextInput && ImGui::IsKeyPressed(ImGuiKey_F11, false))
  {
    ctx.element->setFullscreen(!ctx.isFullscreen);
  }

  // The legend shortcut remains available when fullscreen hides the menu.
  if(!ImGui::GetIO().WantTextInput && !ctx.input.keyboard.isMovementLetter(ImGuiKey_H) && ImGui::IsKeyPressed(ImGuiKey_H, false))
  {
    ctx.showKeyBindings = !ctx.showKeyBindings;
  }

  // DLSS Off-Accumulation only converges when the scene is paused.
  // Auto-pause animation here (before any panel runs) so the rule holds
  // whether or not the Quick controls panel is visible.
  if(renderer.getCurrentDlssMode() == Dlss::eOffAccumulation)
  {
    renderer.m_animate = false;
  }

  // Advance time of day even when panels are hidden, using the capture timestep.
  if(ctx.timeOfDayPlaying)
  {
    const float hoursPerSecond = 24.0f / std::max(ctx.timeOfDayCycleDuration, 1.0f);
    renderer.settings().timeOfDay += static_cast<float>(renderer.m_deltaTimeMs / 1000.0) * hoursPerSecond;
    // fmod: a long frame can advance more than a whole day.
    renderer.settings().timeOfDay = std::fmod(renderer.settings().timeOfDay, 24.0f);
    renderer.updateSunFromTimeAndSeason();
  }

  // Frame Generation owns presentation: keep V-Sync off while it is on, even if
  // View > V-Sync (Ctrl+Shift+V) or a config load (the `vsync` key) just re-enabled it.
  if(ctx.app != nullptr && renderer.dlssFgSupported() && renderer.dlssStreamline().isFrameGenerationEnabled() && ctx.app->isVsync())
  {
    ctx.app->setVsync(false);
  }
}

void drawFileStatus(UiVariant& ctx)
{
  auto& status = ctx.element->m_fileStatus;
  if(status.message.empty())
    return;
  const double remaining = 10.0 - status.timer.getSeconds();
  if(!status.failed && remaining <= 0.0)
  {
    status = {};
    return;
  }

  const ImGuiViewport* viewport = ImGui::GetMainViewport();
  const float          padding  = ImGui::GetFontSize();
  const float          width    = std::min(36.0f * padding, std::max(1.0f, viewport->WorkSize.x - 2.0f * padding));
  ImGui::SetNextWindowViewport(viewport->ID);
  ImGui::SetNextWindowPos(ImVec2(viewport->WorkPos.x + padding, viewport->WorkPos.y + viewport->WorkSize.y - padding),
                          ImGuiCond_Always, ImVec2(0.0f, 1.0f));
  ImGui::SetNextWindowSizeConstraints(ImVec2(width, 0.0f), ImVec2(width, std::max(1.0f, viewport->WorkSize.y - 2.0f * padding)));
  const float alpha = status.failed ? 1.0f : static_cast<float>(std::clamp(remaining, 0.0, 1.0));
  ImGui::PushStyleVar(ImGuiStyleVar_Alpha, ImGui::GetStyle().Alpha * alpha);
  const ImGuiWindowFlags flags = ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoTitleBar
                                 | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings
                                 | ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoDocking;
  if(ImGui::Begin("File status", nullptr, flags))
  {
    // Keep feedback above the scene and below popups without taking keyboard focus.
    ImGuiContext& imgui = *ImGui::GetCurrentContext();
    if(!imgui.OpenPopupStack.empty() && imgui.OpenPopupStack[0].Window)
      ImGui::BringWindowToDisplayBehind(ImGui::GetCurrentWindow(), imgui.OpenPopupStack[0].Window);
    else
      ImGui::BringWindowToDisplayFront(ImGui::GetCurrentWindow());
    if(status.failed)
      ImGui::PushStyleColor(ImGuiCol_Text, app_ui::uiColor(1.0f, 0.45f, 0.35f));
    ImGui::TextWrapped("%s", status.message.c_str());
    if(status.failed)
      ImGui::PopStyleColor();
    if(!status.detail.empty())
      ImGui::TextWrapped("%s", status.detail.c_str());
    ImGui::TextWrapped("%s", status.path.c_str());
    if(ImGui::Button("Copy path"))
      ImGui::SetClipboardText(status.path.c_str());
    if(ImGui::GetContentRegionAvail().x
       > ImGui::CalcTextSize("Dismiss").x + 2.0f * ImGui::GetStyle().FramePadding.x + ImGui::GetStyle().ItemSpacing.x)
      ImGui::SameLine();
    if(ImGui::Button("Dismiss"))
      status = {};
  }
  ImGui::End();
  ImGui::PopStyleVar();
}

void drawViewportWindow(UiVariant& ctx)
{
  using app_ui::uiColor;

  Renderer&        renderer = ctx.renderer;
  const Dlss::Mode dlssMode = renderer.getCurrentDlssMode();

  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0F, 0.0F));
  ImGuiWindowFlags viewportFlags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse
                                   | ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;
  // Note: from the second frame on, these flags and the pos/size below are
  // advisory at best.  dxapp::Application::run does its own bare
  // `Begin("Viewport")` earlier in the frame, and ImGui latches flags and
  // geometry on the *first* Begin of a window each frame -- ours is an
  // append, and an append inherits.  What actually makes the fullscreen
  // viewport borderless is that it is docked into a dockspace that covers
  // the whole screen (see ForestElement::onUIMenu for the work-area inset
  // that gets it there).
  if(ctx.hideUiForFullscreen)
  {
    const ImGuiViewport* mainViewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(mainViewport->Pos);
    ImGui::SetNextWindowSize(mainViewport->Size);
    viewportFlags |= ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings
                     | ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus | ImGuiWindowFlags_NoDocking;
  }
  ImGui::Begin("Viewport", nullptr, viewportFlags);

  // Fullscreen: paint over the main menu bar.  dxapp::Application owns that
  // bar and re-issues it every frame, so it cannot be removed; the elements
  // only leave it empty, and ForestElement::onUIMenu gives its reserved
  // strip back to the work area.  What is left is the bar's own background,
  // drawn after the dockspace because the bar window is created later, so
  // raise the dock tree instead: the scene then owns those pixels, and since
  // hover is resolved in the same order the invisible bar also stops
  // swallowing the mouse along the top edge of the screen.  Raising the dock
  // tree root rather than this window is deliberate -- a docked window is a
  // child of its host and EndFrame sorts it right behind it anyway, so the
  // host is what has to move.  Only when the controls are hidden too: with
  // "Hide controls in fullscreen" off the panels are meant to stay reachable,
  // and the display front is exactly where they need to be.
  if(ctx.hideUiForFullscreen && ctx.hideControlsInFullscreen)
  {
    ImGuiWindow* viewportWindow = ImGui::GetCurrentWindow();
    ImGui::BringWindowToDisplayFront(viewportWindow->RootWindowDockTree ? viewportWindow->RootWindowDockTree : viewportWindow);
  }

  // Keep the viewport docked: if it's undocked (e.g. from a stale
  // imgui.ini), force a dock reset.  Once docked, prevent it from being
  // undocked by the user.
  if(ImGuiWindow* vpWin = ImGui::GetCurrentWindow())
  {
    if(vpWin->DockNode)
    {
      vpWin->DockNode->LocalFlags |= ImGuiDockNodeFlags_NoUndocking;
    }
  }

  const ImVec2 corner = ImGui::GetCursorScreenPos();     // Top-left of the viewport rect
  const ImVec2 avail  = ImGui::GetContentRegionAvail();  // Whole rect available to the scene

  // Which image is about to be shown, and how many pixels it really has.
  // Decided here rather than at the ImGui::Image calls below because the
  // letterbox math, the frame-generation subrect and the picking mapping all
  // have to agree on it.
  GBuffer&     gb             = renderer.gBuffer();
  const bool   showDlssOutput = renderer.dlssUpscaleActive() && gb.hasDlssOut();
  const ImVec2 nativeSize     = showDlssOutput ?
                                    ImVec2(float(renderer.m_actualViewportSize.x), float(renderer.m_actualViewportSize.y)) :
                                    ImVec2(float(renderer.m_viewportSize.x), float(renderer.m_viewportSize.y));

  // Preserve the render target aspect ratio and center the image in the viewport.
  // Forced output sizes can differ from the panel aspect; fill the remaining bars black.
  ImVec2 imageSize   = avail;
  ImVec2 imageCorner = corner;
  if(nativeSize.x >= 1.0f && nativeSize.y >= 1.0f && avail.x >= 1.0f && avail.y >= 1.0f)
  {
    const float scale = std::min(avail.x / nativeSize.x, avail.y / nativeSize.y);
    imageSize         = ImVec2(std::floor(nativeSize.x * scale), std::floor(nativeSize.y * scale));
    imageCorner =
        ImVec2(corner.x + std::floor((avail.x - imageSize.x) * 0.5f), corner.y + std::floor((avail.y - imageSize.y) * 0.5f));

    // Sub-pixel slack: a fractional content region (docked panels, DPI scaling)
    // would otherwise leave a permanent one-pixel black seam in the ordinary
    // case where the two shapes already agree.  Snap back to filling the rect.
    if(avail.x - imageSize.x < 1.0f && avail.y - imageSize.y < 1.0f)
    {
      imageSize   = avail;
      imageCorner = corner;
    }

    if(imageSize.x < avail.x || imageSize.y < avail.y)
    {
      ImGui::GetWindowDrawList()->AddRectFilled(corner, ImVec2(corner.x + avail.x, corner.y + avail.y), IM_COL32_BLACK);
    }
  }

  // Forward the scene-image rect (in swapchain pixels) to the DLSS-G callback
  // (ForestElement::installFrameGenerationCallback): the HUD-less color is
  // blitted into it and it becomes SL's Final Color Subrect, so only the scene
  // is interpolated. `imageCorner` is already in screen-space pixels (ImGui
  // DisplayPos = 0 in this app), and `imageSize` is the size passed to
  // ImGui::Image below, so this rect is exactly where the scene texture lands
  // inside the swapchain; the letterbox bars are outside it.
  {
    const int32_t  sx            = static_cast<int32_t>(std::floor(imageCorner.x));
    const int32_t  sy            = static_cast<int32_t>(std::floor(imageCorner.y));
    const uint32_t sw            = static_cast<uint32_t>(std::max(0.0f, std::ceil(imageSize.x)));
    const uint32_t sh            = static_cast<uint32_t>(std::max(0.0f, std::ceil(imageSize.y)));
    renderer.m_sceneViewportRect = glm::ivec4(sx, sy, int32_t(sw), int32_t(sh));
  }

  if(ImGui::IsWindowHovered())
  {
    const ImVec2 mousePos = ImGui::GetMousePos();
    // Image occupies `imageSize` at `imageCorner`; map normalized UV to the trace
    // launch grid (the viewport size).  DLSS shows an upscaled output
    // (actualViewportSize) while tracing uses input resolution.
    const uint32_t traceW      = renderer.m_viewportSize.x;
    const uint32_t traceH      = renderer.m_viewportSize.y;
    uint32_t       nativeDispW = traceW;
    uint32_t       nativeDispH = traceH;
    if(showDlssOutput)
    {
      nativeDispW = renderer.m_actualViewportSize.x;
      nativeDispH = renderer.m_actualViewportSize.y;
    }

    const float dispWPix = std::max(imageSize.x, 1.0f);
    const float dispHPix = std::max(imageSize.y, 1.0f);
    const float lx       = static_cast<float>(mousePos.x - imageCorner.x);
    const float ly       = static_cast<float>(mousePos.y - imageCorner.y);
    const float u        = ImClamp(lx / dispWPix, 0.0f, 1.0f);
    const float v        = ImClamp(ly / dispHPix, 0.0f, 1.0f);

    if(nativeDispW > 0U && nativeDispH > 0U && traceW > 0U && traceH > 0U)
    {
      const uint32_t outPx = std::min(static_cast<uint32_t>(u * static_cast<float>(nativeDispW - 1U) + 0.5f), nativeDispW - 1U);
      const uint32_t outPy = std::min(static_cast<uint32_t>(v * static_cast<float>(nativeDispH - 1U) + 0.5f), nativeDispH - 1U);
      uint32_t mx =
          static_cast<uint32_t>((static_cast<double>(outPx) * static_cast<double>(traceW)) / static_cast<double>(nativeDispW));
      uint32_t my =
          static_cast<uint32_t>((static_cast<double>(outPy) * static_cast<double>(traceH)) / static_cast<double>(nativeDispH));
      mx                          = std::min(mx, traceW - 1U);
      my                          = std::min(my, traceH - 1U);
      renderer.m_pushConst.mouseX = mx;
      renderer.m_pushConst.mouseY = my;
    }

    // The minimal pipeline writes no pick readback.
    if(ImGui::IsMouseClicked(ImGuiMouseButton_Left) && ImGui::GetIO().KeyAlt && renderer.m_readbackHost.mapping
       && renderer.getCurrentPipeline() != RayTracingPipeline::eMinimal)
    {
      const render_shaderio::TerrainShaderOutput* ro =
          (const render_shaderio::TerrainShaderOutput*)renderer.m_readbackHost.mapping;
      renderer.m_selectedPlantIndex       = ro->pickForestPlantIndex;
      renderer.m_pendingPickInstanceIndex = ro->pickInstanceId;
      renderer.m_pickedTerrainMaterialRaw = ro->pickTerrainMaterialRaw;
      renderer.m_selectedNodeIndexInPlant = ~0u;
    }
  }
  // Only while the viewport itself is hovered: an R typed anywhere else must
  // not trigger a multi-second pipeline rebuild. Not where R is a movement key
  // (Colemak's move back).
  const bool viewportHovered = ImGui::IsWindowHovered();
  if(viewportHovered && !ImGui::GetIO().WantTextInput && !ctx.input.keyboard.isMovementLetter(ImGuiKey_R)
     && ImGui::IsKeyReleased(ImGuiKey_R))
  {
    // Deferred by one frame so the "Recompiling shaders" notice is on screen
    // during the stall; the onResize runs with it (ForestElement::runPendingRecompile).
    ctx.element->requestPipelineRecompile(ForestElement::allPipelines());
  }

  ImGui::SetCursorScreenPos(imageCorner);
  if(showDlssOutput)
  {
    ctx.app->registerImguiImage(&gb.dlssOut.getColorImage());
    ImGui::Image(ImTextureID(gb.dlssOut.getUiImageView().ptr), imageSize);
  }
  else if(dlssMode == Dlss::eOffAccumulation)
  {
    // When accumulation is on, compositing writes tonemapped output to
    // imageAO; display that image.
    ctx.app->registerImguiImage(&gb.main.getColorImage(GBuffer::eAOImage));
    ImGui::Image(ImTextureID(gb.main.getUiImageView(GBuffer::eAOImage).ptr), imageSize);
  }
  else
  {
    ctx.app->registerImguiImage(&gb.main.getColorImage(GBuffer::eOutImage));
    ImGui::Image(ImTextureID(gb.main.getUiImageView(GBuffer::eOutImage).ptr), imageSize);
  }

  nvgui::Axis(g_cameraManip->getViewMatrix(), 25.f);

  // Control legend, last so it draws over the scene image.  `imageCorner` /
  // `imageSize` are the image rect, so the legend anchors to the scene rather
  // than to the OS window: it stays put when panels are docked or resized, and
  // it sits inside the picture rather than out on a letterbox bar.
  drawKeyBindingsOverlay(ctx, imageCorner, imageSize);

  if(renderer.m_forestDx12.instanceBudgetExceeded())
  {
    ImGui::SetWindowFontScale(3.f);
    ImGui::SetCursorPos(ImVec2(0, 0));
    ImGui::TextColored(uiColor(1, 0, 0), "WARNING: Instance budget exceeded");
    ImGui::SetWindowFontScale(1.f);
  }

  ImGui::End();
  ImGui::PopStyleVar();
}

void pushIconStyle(bool isActive)
{
  // Green highlights engaged toolbar toggles. Convert literal sRGB colors for HDR output.
  if(isActive)
  {
    ImGui::PushStyleColor(ImGuiCol_Button, app_ui::uiColor(0.2f, 0.6f, 0.2f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, app_ui::uiColor(0.3f, 0.7f, 0.3f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, app_ui::uiColor(0.1f, 0.5f, 0.1f, 1.0f));
  }
  else
  {
    ImGui::PushStyleColor(ImGuiCol_Button, app_ui::uiColor(0.3f, 0.3f, 0.3f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, app_ui::uiColor(0.4f, 0.4f, 0.4f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, app_ui::uiColor(0.2f, 0.2f, 0.2f, 1.0f));
  }
}

void popIconStyle()
{
  ImGui::PopStyleColor(3);
}

namespace {

float toolbarButtonWidth(const char* label)
{
  return ImGui::CalcTextSize(label, nullptr, true).x + ImGui::GetStyle().FramePadding.x * 2.0f;
}

float toolbarAircraftCameraWidth()
{
  float maxLabelWidth = 0.0f;
  for(const char* name : app_common::kAircraftCameraModeNames)
  {
    char label[64];
    std::snprintf(label, sizeof(label), ICON_MS_SWITCH_CAMERA " %s", name);
    maxLabelWidth = std::max(maxLabelWidth, ImGui::CalcTextSize(label).x);
  }
  const ImGuiStyle& style = ImGui::GetStyle();
  return maxLabelWidth + style.FramePadding.x * 2.0f + ImGui::GetFrameHeight() + style.ItemInnerSpacing.x;
}

float toolbarSpeedWidth()
{
  return ImGui::CalcTextSize(ICON_MS_SPEED " 9999.9 m/s").x + ImGui::GetStyle().FramePadding.x * 2.0f;
}

void drawToolbarCapture(UiVariant& ctx)
{
  ForestElement&      element            = *ctx.element;
  VideoCaptureSystem& videoCaptureSystem = ctx.videoCaptureSystem;
  pushIconStyle(false);
  if(ImGui::Button(ICON_MS_PHOTO_CAMERA))
  {
    element.saveImageToFile(makeTimestampedFile("forest_", ".png"));
  }
  popIconStyle();
  tooltip("Save image (timestamped PNG in working directory)");

  ImGui::SameLine();
  const bool capturing = videoCaptureSystem.capture.isActive();
  pushIconStyle(capturing);
  if(ImGui::Button(ICON_MS_VIDEOCAM))
  {
    if(capturing)
    {
      stopVideoCapture(ctx);
    }
    else
    {
      startVideoCaptureTo(*ctx.element, makeTimestampedFile("forest_", ".mp4"));
    }
  }
  popIconStyle();
  tooltip(capturing ? "Stop video capture" : "Start video capture (timestamped MP4 in working directory)");
}

void drawToolbarFullscreen(UiVariant& ctx)
{
  ForestElement& element = *ctx.element;
  pushIconStyle(ctx.isFullscreen);
  if(ImGui::Button(ICON_MS_FULLSCREEN))
  {
    element.setFullscreen(!ctx.isFullscreen);
  }
  popIconStyle();
  tooltip(ctx.isFullscreen ? "Exit fullscreen (F11 / Esc)" : "Enter fullscreen (F11)");
}

void drawToolbarAnimation(UiVariant& ctx)
{
  Renderer&  renderer           = ctx.renderer;
  const bool animationForcedOff = renderer.getCurrentDlssMode() == Dlss::eOffAccumulation;
  ImGui::BeginDisabled(animationForcedOff);
  pushIconStyle(!renderer.m_animate);
  const char* animLabel = renderer.m_animate ? ICON_MS_PAUSE_CIRCLE "##animation" : ICON_MS_PLAY_CIRCLE "##animation";
  if(ImGui::Button(animLabel))
  {
    renderer.m_animate                          = !renderer.m_animate;
    renderer.m_pushConst.progressiveRenderIndex = 0;
  }
  popIconStyle();
  ImGui::EndDisabled();
  tooltip(animationForcedOff ? "Animation is paused by DLSS Off (Accumulation): the accumulated image only converges on a still scene" :
          renderer.m_animate ? "Pause animation" :
                               "Resume animation",
          ImGuiHoveredFlags_AllowWhenDisabled);

#if DXFOREST_ENABLE_AUDIO
  ImGui::SameLine();
  {
    const bool audioActive = ctx.audio.isActive();
    const bool muted       = ctx.audio.isMuted();
    ImGui::BeginDisabled(!audioActive);
    pushIconStyle(muted && audioActive);
    if(ImGui::Button(muted ? ICON_MS_VOLUME_OFF "##mute" : ICON_MS_VOLUME_UP "##mute"))
      ctx.audio.setMuted(!muted);
    popIconStyle();
    ImGui::EndDisabled();
    const std::string inactive =
        "Audio inactive" + (ctx.audio.statusMessage().empty() ? std::string() : ": " + ctx.audio.statusMessage());
    tooltip(!audioActive ? inactive.c_str() : (muted ? "Unmute" : "Mute all audio"), ImGuiHoveredFlags_AllowWhenDisabled);
  }

#endif  // DXFOREST_ENABLE_AUDIO
}

void drawToolbarPlayer(UiVariant& ctx)
{
  const PlayerMode currentPlayerMode = ctx.input.player.getMode();

  pushIconStyle(currentPlayerMode == PlayerMode::Walk);
  if(ImGui::Button(ICON_MS_DIRECTIONS_WALK))
  {
    if(currentPlayerMode != PlayerMode::Walk)
      ctx.input.player.setMode(PlayerMode::Walk);
  }
  popIconStyle();
  tooltip("Walk mode (gravity + ground following)");

  ImGui::SameLine();
  pushIconStyle(currentPlayerMode == PlayerMode::Fly);
  if(ImGui::Button(ICON_MS_FLIGHT))
  {
    if(currentPlayerMode != PlayerMode::Fly)
      ctx.input.player.setMode(PlayerMode::Fly);
  }
  popIconStyle();
  tooltip("Fly mode (free 6-DoF camera)");

  ImGui::SameLine();
  pushIconStyle(currentPlayerMode == PlayerMode::Aircraft);
  if(ImGui::Button(ICON_MS_HELICOPTER))
  {
    if(currentPlayerMode != PlayerMode::Aircraft)
      ctx.input.player.setMode(PlayerMode::Aircraft);
  }
  popIconStyle();
  tooltip("Aircraft mode (M cycles walk / fly / aircraft)");

  ImGui::SameLine();
  ImGui::TextColored(app_ui::uiColor(0.7f, 0.9f, 1.0f), "%s", app_common::kPlayerModeNames[static_cast<int32_t>(currentPlayerMode)]);
}

void drawToolbarCamera(UiVariant& ctx)
{
  const PlayerMode currentPlayerMode = ctx.input.player.getMode();
  const bool       inAircraft        = currentPlayerMode == PlayerMode::Aircraft;
  ImGui::BeginDisabled(!inAircraft);
  Aircraft&                ac          = ctx.input.player.getAircraft();
  const AircraftCameraMode currentCam  = ac.getCameraMode();
  const char* const*       camNames    = app_common::kAircraftCameraModeNames;
  constexpr int32_t        camCount    = IM_ARRAYSIZE(app_common::kAircraftCameraModeNames);
  const int32_t            currentCamI = static_cast<int32_t>(currentCam);

  char comboPreview[64];
  std::snprintf(comboPreview, sizeof(comboPreview), ICON_MS_SWITCH_CAMERA " %s", camNames[currentCamI]);

  ImGui::SetNextItemWidth(toolbarAircraftCameraWidth());

  pushIconStyle(false);
  const bool comboOpen = ImGui::BeginCombo("##aircraftcam", comboPreview, ImGuiComboFlags_HeightRegular);
  popIconStyle();
  if(!comboOpen && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
  {
    tooltip(std::format("Aircraft camera mode (V or D-pad Right cycles){}\n"
                        "  Chase: follow behind the aircraft\n"
                        "  Detached free: fly the camera freely; the aircraft holds still\n"
                        "  Orbit: orbit around the aircraft\n"
                        "  Drone: fixed camera, the controls fly the aircraft",
                        inAircraft ? "" : " -- applies in Aircraft mode"),
            ImGuiHoveredFlags_AllowWhenDisabled);
  }
  if(comboOpen)
  {
    for(int32_t i = 0; i < camCount; ++i)
    {
      const bool isSelected = (i == currentCamI);
      if(ImGui::Selectable(camNames[i], isSelected) && i != currentCamI)
      {
        ac.setCameraMode(static_cast<AircraftCameraMode>(i));
      }
      if(isSelected)
        ImGui::SetItemDefaultFocus();
    }
    ImGui::EndCombo();
  }
  ImGui::EndDisabled();
}

void drawToolbarSpeed(UiVariant& ctx)
{
  const PlayerMode currentPlayerMode = ctx.input.player.getMode();
  Player&          player            = ctx.input.player;
  float            speed             = 0.0f;
  bool             editable          = false;
  const char*      speedWhat         = "Movement speed";
  const char*      speedWhy          = "";

  if(currentPlayerMode == PlayerMode::Fly)
  {
    speed     = float(g_cameraManip->getSpeed());
    editable  = true;
    speedWhat = "Fly speed";
    speedWhy  = "Top speed of the free camera (mouse wheel also adjusts it).";
  }
  else if(currentPlayerMode == PlayerMode::Aircraft)
  {
    Aircraft& ac = player.getAircraft();
    if(ac.getCameraMode() == AircraftCameraMode::DetachedFree)
    {
      speed     = float(ac.getDetachedCameraSpeed());
      editable  = true;
      speedWhat = "Camera speed";
      speedWhy =
          "Top speed of the detached camera (mouse wheel also adjusts it).\n"
          "Shared with Fly mode, so detaching keeps the last fly speed.";
    }
    else
    {
      speed     = float(ac.getFlyingSpeed());
      speedWhat = "Aircraft speed";
      speedWhy =
          "Commanded top speed of the aircraft: base speed x speed multiplier.\n"
          "The mouse wheel (Chase and Drone cameras) and the gamepad triggers change\n"
          "the multiplier; switch to the Detached free camera to set a speed here.";
    }
  }
  else
  {
    speed     = float(player.isRunning() ? player.config.runSpeed : player.config.walkPaceSpeed);
    speedWhat = "Walk pace";
    speedWhy =
        "Walking pace comes from the gait model (Shift toggles run).\n"
        "Switch to Fly mode to set a speed here.";
  }

  ImGui::SetNextItemWidth(toolbarSpeedWidth());
  ImGui::BeginDisabled(!editable);
  float edited = speed;
  if(ImGui::SliderFloat("##maxspeed", &edited, 0.1f, float(player.config.maxCameraSpeed), ICON_MS_SPEED " %.1f m/s",
                        ImGuiSliderFlags_Logarithmic))
  {
    player.setCameraSpeed(double(edited));
  }
  ImGui::EndDisabled();
  if(ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))  // format only when shown
    tooltip(std::format("{}: {:.1f} m/s\n{}", speedWhat, speed, speedWhy), ImGuiHoveredFlags_AllowWhenDisabled);
}

void drawToolbarLighting(UiVariant& ctx)
{
  Renderer&  renderer     = ctx.renderer;
  const bool flashlightOn = renderer.settings().flashlightEnabled;
  pushIconStyle(flashlightOn);
  if(ImGui::Button(flashlightOn ? ICON_MS_FLASHLIGHT_ON : ICON_MS_FLASHLIGHT_OFF))
  {
    renderer.settings().flashlightEnabled = !flashlightOn;
    renderer.updateFlashlight();
  }
  popIconStyle();
  tooltip(flashlightOn ? "Flashlight on (E to toggle, X to drop)" : "Flashlight off (E to toggle)");

  ImGui::SameLine();
  pushIconStyle(renderer.m_enableAircraftFleet);
  if(ImGui::Button(ICON_MS_GROUPS))
  {
    renderer.m_enableAircraftFleet = !renderer.m_enableAircraftFleet;
  }
  popIconStyle();
  tooltip(renderer.m_enableAircraftFleet ? "Disable autonomous aircraft fleet" :
                                           "Enable autonomous aircraft fleet (count + camera in Advanced > Scene & capture)");
}

void drawToolbarLod(UiVariant& ctx)
{
  Renderer&  renderer      = ctx.renderer;
  const bool foliageFrozen = renderer.m_freezeLod;
  pushIconStyle(foliageFrozen);
  const char* foliageLabel = foliageFrozen ? ICON_MS_FOREST " " ICON_MS_PLAY_ARROW "##foliageFreeze" :
                                             ICON_MS_FOREST " " ICON_MS_PAUSE "##foliageFreeze";
  if(ImGui::Button(foliageLabel))
  {
    renderer.m_freezeLod = !foliageFrozen;
  }
  popIconStyle();
  tooltip(foliageFrozen ? "Resume foliage LOD updates" : "Freeze foliage LOD");

  ImGui::SameLine();
  const bool terrainFrozen = renderer.m_terrainDx12.getFreezeTessellation();
  pushIconStyle(terrainFrozen);
  const char* terrainLabel = terrainFrozen ? ICON_MS_LANDSCAPE " " ICON_MS_PLAY_ARROW "##terrainFreeze" :
                                             ICON_MS_LANDSCAPE " " ICON_MS_PAUSE "##terrainFreeze";
  if(ImGui::Button(terrainLabel))
  {
    renderer.m_terrainDx12.setFreezeTessellation(!terrainFrozen);
  }
  popIconStyle();
  tooltip(terrainFrozen ? "Resume terrain LOD updates" : "Freeze terrain LOD");
}

void drawToolbarDlss(UiVariant& ctx)
{
  app_ui::sections::drawDlssModeCombo(ctx, "##dlssModeMenu", /*withTooltip=*/true, /*shortLabels=*/true);
}

struct ToolbarGroup
{
  const char* label;
  float       width;
  void (*draw)(UiVariant&);
};

}  // namespace

void drawMenuToolbar(UiVariant& ctx)
{
  const ImGuiStyle& style            = ImGui::GetStyle();
  const float       spacing          = style.ItemSpacing.x;
  float             playerLabelWidth = 0.0f;
  for(const char* name : app_common::kPlayerModeNames)
    playerLabelWidth = std::max(playerLabelWidth, ImGui::CalcTextSize(name).x);

  float animationWidth = std::max(toolbarButtonWidth(ICON_MS_PAUSE_CIRCLE), toolbarButtonWidth(ICON_MS_PLAY_CIRCLE));
#if DXFOREST_ENABLE_AUDIO
  animationWidth += spacing + std::max(toolbarButtonWidth(ICON_MS_VOLUME_OFF), toolbarButtonWidth(ICON_MS_VOLUME_UP));
  const char* animationLabel = "Animation & audio";
#else
  const char* animationLabel = "Animation";
#endif

  // Keep capture and fullscreen first. Each group is drawn once, inline or under More.
  const ToolbarGroup groups[] = {
      {"Capture", toolbarButtonWidth(ICON_MS_PHOTO_CAMERA) + spacing + toolbarButtonWidth(ICON_MS_VIDEOCAM), drawToolbarCapture},
      {"Fullscreen", toolbarButtonWidth(ICON_MS_FULLSCREEN), drawToolbarFullscreen},
      {animationLabel, animationWidth, drawToolbarAnimation},
      {"Navigation",
       toolbarButtonWidth(ICON_MS_DIRECTIONS_WALK) + toolbarButtonWidth(ICON_MS_FLIGHT)
           + toolbarButtonWidth(ICON_MS_HELICOPTER) + playerLabelWidth + spacing * 3.0f,
       drawToolbarPlayer},
      {"Movement speed", toolbarSpeedWidth(), drawToolbarSpeed},
      {"Aircraft camera", toolbarAircraftCameraWidth(), drawToolbarCamera},
      {"Lights & fleet",
       std::max(toolbarButtonWidth(ICON_MS_FLASHLIGHT_ON), toolbarButtonWidth(ICON_MS_FLASHLIGHT_OFF)) + spacing
           + toolbarButtonWidth(ICON_MS_GROUPS),
       drawToolbarLighting},
      {"Level of detail",
       std::max(toolbarButtonWidth(ICON_MS_FOREST " " ICON_MS_PLAY_ARROW), toolbarButtonWidth(ICON_MS_FOREST " " ICON_MS_PAUSE)) + spacing
           + std::max(toolbarButtonWidth(ICON_MS_LANDSCAPE " " ICON_MS_PLAY_ARROW), toolbarButtonWidth(ICON_MS_LANDSCAPE " " ICON_MS_PAUSE)),
       drawToolbarLod},
      {"DLSS", app_ui::sections::dlssQuickComboWidth(), drawToolbarDlss},
  };

  // Measure with this frame's font and style; no previous-frame size influences fitting.
  const ImVec2 start          = ImGui::GetCursorScreenPos();
  const float  right          = ImGui::GetWindowPos().x + ImGui::GetWindowWidth() - style.WindowPadding.x;
  const float  availableWidth = std::max(0.0f, right - start.x);
  float        totalWidth     = -spacing;
  for(const ToolbarGroup& group : groups)
    totalWidth += std::ceil(group.width) + spacing;
  const bool  overflow     = totalWidth > availableWidth;
  const char* moreLabel    = "More " ICON_MS_EXPAND_MORE;
  const float moreWidth    = toolbarButtonWidth(moreLabel);
  const float inlineBudget = availableWidth - (overflow ? moreWidth + spacing : 0.0f);
  int         visibleCount = 0;
  float       inlineWidth  = 0.0f;
  for(const ToolbarGroup& group : groups)
  {
    const float candidate = inlineWidth + (visibleCount > 0 ? spacing : 0.0f) + std::ceil(group.width);
    if(candidate > inlineBudget)
      break;
    inlineWidth = candidate;
    ++visibleCount;
  }

  const float toolbarWidth = inlineWidth + (overflow ? (visibleCount > 0 ? spacing : 0.0f) + moreWidth : 0.0f);
  float       x            = std::max(start.x, (ImGui::GetWindowPos().x + right - toolbarWidth) * 0.5f);
  ImGui::PushID("Toolbar");
  for(int i = 0; i < visibleCount; ++i)
  {
    ImGui::SetCursorScreenPos(ImVec2(x, start.y));
    ImGui::BeginGroup();
    groups[i].draw(ctx);
    ImGui::EndGroup();
    x += std::ceil(groups[i].width) + spacing;
  }

  if(overflow)
  {
    ImGui::SetCursorScreenPos(ImVec2(x, start.y));
    if(ImGui::Button(moreLabel))
      ImGui::OpenPopup("More controls");
    tooltip("Additional toolbar controls");
    if(ImGui::BeginPopup("More controls"))
    {
      for(int i = visibleCount; i < IM_ARRAYSIZE(groups); ++i)
      {
        ImGui::SeparatorText(groups[i].label);
        groups[i].draw(ctx);
      }
      ImGui::EndPopup();
    }
  }
  ImGui::PopID();
}
