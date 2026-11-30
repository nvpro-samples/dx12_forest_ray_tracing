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

// Shared plumbing for the ImGui-panel TUs that ForestElement::onUIRender
// (forest_element.cpp) dispatches into:
//
//   * UiVariant           -- non-owning bag of references into
//                            ForestElement passed to every panel free
//                            function; lets panels touch the few
//                            scalars they need without becoming friends
//                            of ForestElement.
//   * updateUiFrameState  -- pre-UI per-frame glue (delta-time, camera
//                            and audio updates, time of day, video-capture
//                            tick, accumulation pause, FG V-Sync, H key and
//                            fullscreen handling). Lives in app_ui_frame.cpp.
//   * drawViewportWindow  -- the "Viewport" ImGui window body
//                            (app_ui_frame.cpp).
//   * drawQuickControlsWindow -- the "Quick controls" ImGui window
//                            (app_ui_basic.cpp). Behind ENABLE_EXEC_UI.
//   * drawAdvancedWindow  -- the "Advanced" ImGui window
//                            (app_ui_advanced.cpp). Always built.
//   * uiColor / srgbXxx   -- sRGB-aware color helpers used by every
//                            panel; gamma-decode the literal when the
//                            swapchain is scRGB-linear.

#pragma once

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>

#include <glm/glm.hpp>

// imgui_internal.h (pulled in later from forest_element.hpp) requires this
// macro to be set before imgui.h is ever included -- and panel TUs that
// include this header may include it before forest_element.hpp.
#ifndef IMGUI_DEFINE_MATH_OPERATORS
#define IMGUI_DEFINE_MATH_OPERATORS
#endif

#include <imgui.h>

#include "dx12/dx12_application.hpp"

class Renderer;
class ForestElement;
class InputSystem;
class VideoCaptureSystem;

#if DXFOREST_ENABLE_AUDIO
namespace audio {
class AudioSystem;
}
#endif  // DXFOREST_ENABLE_AUDIO

namespace app_ui {

// Cached once in ForestElement::onAttach (forest_element.cpp) from
// m_renderer.m_hdrLinearOutput.  When true, ImGui is rendering into a
// linear swapchain so sRGB literals coming from panel code must be
// gamma-decoded to land at the right display luminance.  `inline` so
// every TU that includes the header shares the single definition.
inline bool g_linearSwapchain = false;

inline float srgbChannelToLinear(float v)
{
  return (v <= 0.04045f) ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
}

inline ImVec4 srgbColorToLinear(const ImVec4& c)
{
  return ImVec4(srgbChannelToLinear(c.x), srgbChannelToLinear(c.y), srgbChannelToLinear(c.z), c.w);
}

inline ImVec4 uiColor(float r, float g, float b, float a = 1.0f)
{
  ImVec4 c(r, g, b, a);
  return g_linearSwapchain ? srgbColorToLinear(c) : c;
}

// Persisted "last directory the user chose to save a video capture
// into."  Defined in forest_element.cpp; read/written by the video-capture
// section in app_ui_advanced.cpp and by ForestElement::onAttach (which
// wires it to the ImGui ini via nvgui::SettingsHandler so the choice
// survives restarts).
extern std::filesystem::path lastVideoCaptureDir;
extern std::string           lastVideoCaptureDirStr;

}  // namespace app_ui

// Shared helpers used by every UI panel TU.  Defined in forest_element.cpp.
// makeTimestampedFile builds `<prefix><yyyymmdd_hhmmss><extension>` under
// the current working directory.  tooltip wraps the usual
// IsItemHovered/BeginTooltip/Text/EndTooltip dance for the last item;
// `flags` is passed to IsItemHovered (ImGuiHoveredFlags_AllowWhenDisabled
// for a hint on a grayed-out control, ImGuiHoveredFlags_ForTooltip for the
// delayed, stationary-mouse behavior of ImGui::SetItemTooltip).  The text
// is shown verbatim, not as a printf format.
std::filesystem::path makeTimestampedFile(const std::string& prefix, const std::string& extension);
void                  tooltip(const char* text, ImGuiHoveredFlags flags = ImGuiHoveredFlags_None);
inline void           tooltip(const std::string& text, ImGuiHoveredFlags flags = ImGuiHoveredFlags_None)
{
  tooltip(text.c_str(), flags);
}

// Non-owning context handed to every panel free function.  `element` is a
// back-pointer for the actions that remain member functions of ForestElement
// (setFullscreen, onResize, saveImageToFile, showFileStatus, pipeline
// recompiles, camera and audio updates); all other
// references point directly at the subsystem or scalar presentation state
// each panel touches so panels don't have to double-dereference through
// `element`.
struct UiVariant
{
  ForestElement*      element = nullptr;
  dxapp::Application* app     = nullptr;
  Renderer&           renderer;
  InputSystem&        input;
#if DXFOREST_ENABLE_AUDIO
  audio::AudioSystem& audio;
#endif  // DXFOREST_ENABLE_AUDIO
  VideoCaptureSystem& videoCaptureSystem;

  bool&  isFullscreen;
  bool&  hideUiForFullscreen;
  bool&  pendingFullscreen;
  bool&  pendingFullscreenTarget;
  bool&  timeOfDayPlaying;
  float& timeOfDayCycleDuration;

  // View-menu visibility flags for the two top-level panels.  Bound to
  // ForestElement::m_showQuickControls / m_showAdvanced and persisted via the
  // existing nvgui::SettingsHandler so the layout choice survives across
  // sessions.  drawQuickControlsWindow / drawAdvancedWindow early-return when
  // their flag is false, matching the hideUiForFullscreen pattern.
  bool& showQuickControls;
  bool& showAdvanced;

  // View-menu toggle for the bottom-left control legend (app_ui_keybinds.cpp).
  // Persisted alongside the panel flags; on by default.
  bool& showKeyBindings;

  // User preference: does going fullscreen also hide the panels?  Kept separate
  // from hideUiForFullscreen (which only drives the borderless viewport
  // treatment) so the user can run fullscreen and still reach a control; panel
  // visibility is this AND that.
  bool& hideControlsInFullscreen;

  // Free-text filter applied to every CollapsingHeader inside
  // drawAdvancedWindow.  Empty string means "show everything" (the
  // common case).
  char (&advancedSearchBuf)[64];
};

void updateUiFrameState(UiVariant& ctx);
void drawViewportWindow(UiVariant& ctx);

// Control legend pinned to the bottom-left of the scene image.  Called from
// drawViewportWindow with the image rect, and draws into that window's draw
// list so it clips to the viewport.
void drawKeyBindingsOverlay(UiVariant& ctx, const ImVec2& viewportPos, const ImVec2& viewportSize);

// "Quick controls" panel: a curated surface of the
// controls touched most often (time of day, sky, fog, local lights, wind,
// the most common LOD knobs, render mode, resolution, DLSS, audio, save image /
// fullscreen, reset to startup values).  Behind ENABLE_EXEC_UI; also hidden when
// the user toggles it off through the View menu or
// hideUiForFullscreen.  Defined in app_ui_basic.cpp.
void drawQuickControlsWindow(UiVariant& ctx);

// "Advanced" panel: a tabbed, search-filterable workspace with one
// tab per concern (Forest LOD, Scene & capture, Rendering, Sky &
// volumetrics, Lighting & tonemap, DLSS, Wind, Audio when built with
// DXFOREST_ENABLE_AUDIO, Acceleration & memory, Stats, Diagnostics).
// Honors the View-menu visibility flag and the
// hideUiForFullscreen guard.  Defined in app_ui_advanced.cpp.
void drawAdvancedWindow(UiVariant& ctx);

// Toolbar rendered from ForestElement::onUIMenu. Groups that do not fit
// move into More; capture and fullscreen have priority. Defined in app_ui_frame.cpp.
void drawMenuToolbar(UiVariant& ctx);

// Inactive/active icon-button color helpers used by drawMenuToolbar
// and any other place that wants a depressed-button visual when a
// boolean state is on.  Defined in app_ui_frame.cpp.
void pushIconStyle(bool isActive);
void popIconStyle();

// Video capture stop, shared by the toolbar button and Advanced > Scene &
// capture > Capture; both start through startVideoCaptureTo (forest_element.hpp).
// Defined in app_ui_frame.cpp.
void stopVideoCapture(UiVariant& ctx);

// Result of the last screenshot / parameter save / video capture, with the
// full path and copy / dismiss actions. Defined in app_ui_frame.cpp.
void drawFileStatus(UiVariant& ctx);

// Search-filter helper for the Advanced panel.  Returns true when the
// section name or its catalog keywords match the user's filter
// (case-insensitive substring) or when the filter is empty.  Defined in
// app_ui_advanced.cpp next to the section catalog it consults.
bool sectionVisible(const char* name, const char* searchBuf);

// Section helpers shared with drawQuickControlsWindow (app_ui_basic.cpp) and the
// menu toolbar (app_ui_frame.cpp).  All are defined in app_ui_advanced.cpp;
// the rest of that file's helpers stay file-local because
// drawAdvancedWindow is their only caller.
namespace app_ui {
namespace sections {
void drawSaveImageSection(UiVariant& ctx);
void drawFullscreenSection(UiVariant& ctx);

// Render-mode picker: a single-line ImGui::BeginCombo (tooltip on the
// closed combo only) with the heatmap-scale slider beneath it.  Resets the
// progressive accumulation when the mode differs from `previousRenderMode`.
void drawRenderModeSection(UiVariant& ctx, int32_t previousRenderMode);
// True for the render modes the picker above offers; the config loader
// rejects any other value.
bool isUserSelectableRenderMode(int32_t mode);

// Wind heading slider editing the wind sim's globalWindDirection, which also
// drives cloud advection.  Same widget on the Quick controls and Advanced wind rows.
void drawWindDirectionSlider(UiVariant& ctx);

// The "Min. LOD override" / "Max. LOD override" checkbox + slider rows, with
// the max kept at or above the min.  Same rows on Quick controls > Forest LOD and
// Advanced > Forest LOD.
void drawLodOverrideRows(UiVariant& ctx);

// The forced-resolution state a resolution panel can change.  Captured before
// the widgets run and handed to applyForcedResolutionChange afterwards, which
// fires the onResize the renderer needs when any of it moved.
struct ForcedResolutionState
{
  bool       force;
  glm::uvec2 forced;
  bool       useLinearUpscaling;
  float      linearUpscalingFactor;
};
ForcedResolutionState captureForcedResolutionState(const UiVariant& ctx);
void                  applyForcedResolutionChange(UiVariant& ctx, const ForcedResolutionState& before);

// Apply a DLSS beauty-mode change initiated by any UI surface
// (Quick controls panel, menu toolbar, ...).  Handles the
// setDlssBeautyMode + recompile-across-OffAccumulation-boundary +
// onResize cascade.
// Modes are passed as `int32_t` so this header can stay free of the
// heavy dlss.hpp include chain (D3D12 / glm / streamline); the
// implementation casts to ::Dlss::Mode at the call site.  No-op
// when the mode didn't actually change.  A switch across the
// "Off (accumulation)" boundary goes through the deferred pipeline
// recompile in every render mode (the output format follows the
// beauty mode); otherwise the mode is set in a beauty render mode
// and onResize runs.
void applyDlssBeautyModeChange(UiVariant& ctx, int32_t previousMode, int32_t requestedMode);

// DLSS-mode dropdown, backed by the one mode catalog every surface
// shares.  Internally calls applyDlssBeautyModeChange when the user
// picks a different mode.  `id` should be unique per call site (ImGui
// uses it to disambiguate the popup state).  `withTooltip` toggles the
// closed-combo tooltip listing the modes -- on for the menu (icon-only
// context, the tooltip is the only hint); off where the row is already
// labeled.  `shortLabels` picks the abbreviated names and a fitted
// combo width for the toolbar and the Quick controls row.  Disabled outside
// the render modes DLSS applies to; without DLSS support only Off and Off
// (accumulation) can be picked.  Returns true on the frame the user picked a
// new mode.
bool drawDlssModeCombo(UiVariant& ctx, const char* id, bool withTooltip, bool shortLabels = false);

// Width of the short-label combo at the current font scale and style.
float dlssQuickComboWidth();

// The Ray Reconstruction toggle and the Frame Generation toggle, each
// carrying its own side effects (an onResize for RR, the vsync handover
// for FG) so no surface can render the checkbox without them.  Return
// true on the frame the value changed.
bool drawDlssRrToggle(UiVariant& ctx, const char* label);
bool drawDlssFgToggle(UiVariant& ctx, const char* label);

// Which subset of the DLSS controls to render.
enum class DlssScope
{
  // One row: mode, RR, FG, and the input -> output resolution readout.
  eQuick,
  // The full editor (Advanced > DLSS): Super Resolution, Ray Reconstruction
  // with the guide cleanup, and Debug; frame generation has its own section.
  eFull,
};

// The Quick controls row and the Advanced editor both render through this, so
// they are subsets of one definition rather than two copies that drift apart.
void drawDlssControls(UiVariant& ctx, DlssScope scope);

// "Reset to startup values" button used by both Quick controls and Advanced
// panels. Applies Renderer::m_config->resetToInitial(*ForestElement) through
// applyConfigChange; disabled until the startup snapshot exists and absent
// when no Config was supplied.
void drawResetButton(UiVariant& ctx);

// Runs `apply` (config readers writing live state) and fires the cascades the
// panels' change detection does not: a history restart (frameIndex 0), light
// regeneration, the vegetation / terrain-partition PTLAS cycles, the DLSS
// beauty-mode recompile and an onResize. Shared by the Reset button and the
// benchmark mode.
void applyConfigChange(UiVariant& ctx, const std::function<void()>& apply);
}  // namespace sections
}  // namespace app_ui
