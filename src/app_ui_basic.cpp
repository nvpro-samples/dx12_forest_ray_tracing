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

// Quick controls for common scene and rendering settings. Shared controls live
// in app_ui::sections; the full editors are in the Advanced panel.

// app_ui.hpp defines IMGUI_DEFINE_MATH_OPERATORS before pulling
// imgui.h, and must come before forest_element.hpp (which transitively
// includes imgui_internal.h).
#include "app_ui.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <format>
#include <optional>

#include <nvgui/IconsMaterialSymbols.h>

#include "app_common.hpp"
#include "app_config.hpp"
#include "forest_element.hpp"

#if ENABLE_EXEC_UI

namespace {

void drawTimeOfDayQuickSection(UiVariant& ctx)
{
  Renderer& renderer               = ctx.renderer;
  bool&     timeOfDayPlaying       = ctx.timeOfDayPlaying;
  float&    timeOfDayCycleDuration = ctx.timeOfDayCycleDuration;

  // The animation itself is ticked in updateUiFrameState() so it also runs
  // while this panel is closed or hidden; this section only edits its state.

  if(ImGui::SliderFloat("Time of day", &renderer.settings().timeOfDay, 0.0f, 24.0f, "%.1f h", ImGuiSliderFlags_AlwaysClamp))
  {
    renderer.updateSunFromTimeAndSeason();
  }
  tooltip("0 = midnight, 12 = noon. Sunrise and sunset vary with the season (45 degrees north).");

  ImGui::SameLine();
  if(ImGui::Button(timeOfDayPlaying ? "Stop" : "Play"))
    timeOfDayPlaying = !timeOfDayPlaying;

  ImGui::SameLine();
  ImGui::SetNextItemWidth(80.0f);
  ImGui::DragFloat("##CycleDuration", &timeOfDayCycleDuration, 1.0f, 1.0f, 600.0f, "%.0f s");
  tooltip("Duration of a full 24h day cycle in seconds");

  float seasonValue = renderer.settings().dayOfYear;
  if(ImGui::SliderFloat("Season", &seasonValue, 1.0f, 365.0f, "Day %.0f"))
  {
    renderer.settings().dayOfYear = seasonValue;
    renderer.updateSunFromTimeAndSeason();
  }
  tooltip("80 = spring equinox, 172 = summer solstice, 266 = autumn equinox, 355 = winter solstice");

  ImGui::SameLine();
  if(ImGui::Button("Now"))
  {
    const std::chrono::system_clock::time_point now     = std::chrono::system_clock::now();
    const std::time_t                           nowTime = std::chrono::system_clock::to_time_t(now);

    std::tm localTime{};
#ifdef _WIN32
    const bool haveLocalTime = localtime_s(&localTime, &nowTime) == 0;
#else
    const bool haveLocalTime = localtime_r(&nowTime, &localTime) != nullptr;
#endif

    if(haveLocalTime)
    {
      renderer.settings().timeOfDay = static_cast<float>(localTime.tm_hour) + static_cast<float>(localTime.tm_min) / 60.0f;
      // tm_yday is 0-based; the Season slider is 1-365, so day 366 of a leap year clamps to 365.
      renderer.settings().dayOfYear = static_cast<float>(std::min(localTime.tm_yday + 1, 365));
      renderer.updateSunFromTimeAndSeason();
    }
  }
  tooltip("Set time and season to current system date/time");
}

void drawDlssQuickSelector(UiVariant& ctx)
{
  // The quick scope of the one DLSS definition shared with Advanced > DLSS and
  // the menu toolbar: mode, RR, FG and the resolution readout, each carrying
  // the same side effects the full editor applies.
  app_ui::sections::drawDlssControls(ctx, app_ui::sections::DlssScope::eQuick);
}

void drawSkyBrightnessQuick(UiVariant& ctx)
{
  // The full Sky / Atmosphere panel lives in Advanced > Sky &
  // volumetrics; this slider is the one knob users reach for when
  // the scene reads under- or over-exposed.  Same target as the
  // Advanced version (renderer.settings().skyBrightness) so the two
  // surfaces stay in sync.
  Renderer& renderer = ctx.renderer;
  ImGui::SliderFloat("Sky brightness", &renderer.settings().skyBrightness, 0.0f, 1.0f, "%.2f");
  tooltip(
      "Scales the sky radiance rays see when they leave the scene: the visible sky and clouds,\n"
      "and the sky light reached by bounces");
}

void drawFogQuick(UiVariant& ctx)
{
  // Just the master toggle; density / scattering / dust live in
  // Advanced > Sky & volumetrics > Atmosphere & volumetrics.
  Renderer& renderer = ctx.renderer;
  // OUTPUT_RENDER_ALPHA forces fog off every frame, as in Advanced.
#ifdef OUTPUT_RENDER_ALPHA
  ImGui::BeginDisabled(true);
#endif
  ImGui::Checkbox("Volumetric fog##volumetricFogEnabled", &renderer.m_fogEnabled);
#ifdef OUTPUT_RENDER_ALPHA
  ImGui::EndDisabled();
#endif
  tooltip("Master toggle for volumetric fog (full density / scattering controls in Advanced)");
}

void drawLightsQuick(UiVariant& ctx)
{
  // Master switch for the scenery lights; player and aircraft lights are independent.
  Renderer& renderer = ctx.renderer;
  ImGui::Checkbox("Local lights", &renderer.settings().enableLights);
  tooltip(
      "The scattered scenery lights: generated torches, magic stones and\n"
      "fireflies.\n\n"
      "Does not cover the flashlight, spells, aircraft searchlights or\n"
      "torches you place by hand -- those have their own controls.");
}

void drawWindStrengthQuick(UiVariant& ctx)
{
  // Wind strength and heading only; the wind solver's own parameters live
  // in Advanced > Wind.  Same range as the Advanced slider
  // (Renderer::kMaxWindStrength).
  Renderer& renderer = ctx.renderer;
  ImGui::SliderFloat("Wind strength", &renderer.m_windStrength, 0.0f, Renderer::kMaxWindStrength, "%.1f m/s",
                     ImGuiSliderFlags_AlwaysClamp);
  tooltip(
      "Global wind speed (m/s): drives the wind solver, plant and scattered-object\n"
      "sway, cloud drift, the aircraft's drift and the wind sound");

  app_ui::sections::drawWindDirectionSlider(ctx);
}

void drawResolutionQuick(UiVariant& ctx)
{
  // Preset output sizes; the custom-size editor is in Advanced > Scene & capture.
  Renderer& renderer = ctx.renderer;

  const app_ui::sections::ForcedResolutionState before = app_ui::sections::captureForcedResolutionState(ctx);

  // A recording playback renders at a fixed size, so the switch is locked then.
  ImGui::BeginDisabled(renderer.m_playbackMode);
  ImGui::Checkbox("Force final resolution", &renderer.m_forceFinalResolution);
  ImGui::EndDisabled();
  if(renderer.m_playbackMode)
    tooltip("Locked during recording playback: the recorded frames render at a fixed size.", ImGuiHoveredFlags_AllowWhenDisabled);

  ImGui::BeginDisabled(!renderer.m_forceFinalResolution || renderer.m_playbackMode);

  // Show the applied output size; the custom editor can hold an unapplied draft.
  const std::optional<size_t> matchedPreset =
      renderer.m_useCustomResolution ?
          std::nullopt :
          app_common::findResolutionPreset(renderer.kSupportedForcedResolutions, renderer.m_forcedFinalResolution);
  std::string preview;
  if(!matchedPreset)
  {
    preview = std::format("Custom {}x{}", renderer.m_forcedFinalResolution.x, renderer.m_forcedFinalResolution.y);
  }
  else
  {
    preview = std::format("{}p", renderer.kSupportedForcedResolutions[*matchedPreset].y);
  }

  ImGui::SetNextItemWidth(160.0f);
  const bool comboOpen = ImGui::BeginCombo("Resolution", preview.c_str());
  if(!comboOpen && ImGui::IsItemHovered())
  {
    ImGui::BeginTooltip();
    ImGui::TextUnformatted("Forced output resolution");
    ImGui::Separator();
    for(const glm::uvec2& r : renderer.kSupportedForcedResolutions)
      ImGui::Text("  %ux%u", r.x, r.y);
    if(!matchedPreset)
      ImGui::Text("  Custom %ux%u (set in Advanced)", renderer.m_forcedFinalResolution.x,
                  renderer.m_forcedFinalResolution.y);
    ImGui::EndTooltip();
  }
  if(comboOpen)
  {
    for(size_t i = 0; i < renderer.kSupportedForcedResolutions.size(); i++)
    {
      const glm::uvec2& r        = renderer.kSupportedForcedResolutions[i];
      const std::string label    = std::format("{}p", r.y);
      const bool        selected = (matchedPreset == i);
      if(ImGui::Selectable(label.c_str(), selected) && (!selected || renderer.m_useCustomResolution))
      {
        renderer.m_useCustomResolution   = false;
        renderer.m_forcedFinalResolution = r;
      }
      if(selected)
        ImGui::SetItemDefaultFocus();
    }
    ImGui::EndCombo();
  }

  ImGui::EndDisabled();

  app_ui::sections::applyForcedResolutionChange(ctx, before);
}

void drawDlssFgMultiplierQuick(UiVariant& ctx)
{
  // The FG checkbox itself is part of drawDlssControls so Quick controls and Advanced
  // cannot disagree about it; this adds the frame multiplier, which reads as
  // part of the same row.
#ifdef USE_STREAMLINE_FG
  Renderer&              renderer   = ctx.renderer;
  StreamlineIntegration& streamline = renderer.dlssStreamline();

  ImGui::BeginDisabled(!renderer.dlssFgSupported() || !streamline.isFrameGenerationEnabled());
  const StreamlineIntegration::FrameGenerationState& fgState             = streamline.getFrameGenerationState();
  uint32_t                                           numFramesToGenerate = streamline.getNumFramesToGenerate();
  const uint32_t                                     maxFrameGen         = std::max(1u, fgState.numFramesToGenerateMax);
  const uint32_t                                     minFrameGen         = 1u;
  ImGui::SetNextItemWidth(140.0f);
  if(ImGui::SliderScalar("Generated frames", ImGuiDataType_U32, &numFramesToGenerate, &minFrameGen, &maxFrameGen, "%u extra"))
  {
    streamline.setNumFramesToGenerate(numFramesToGenerate);
  }
  tooltip(
      "Frames Streamline interpolates between rendered frames.\n"
      "1 = 2x presentation cadence (one extra frame per render).\n"
      "Capped by what the runtime reports as supported.",
      ImGuiHoveredFlags_AllowWhenDisabled);
  ImGui::EndDisabled();
#else
  (void)ctx;
#endif
}

void drawLodControlSectionQuick(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  // Common LOD controls for image comparisons; per-LOD coverage is in Advanced.
  if(ImGui::CollapsingHeader("Forest LOD", ImGuiTreeNodeFlags_DefaultOpen))
  {
    ImGui::SliderFloat("LOD switch distance factor", &renderer.m_lodSwitchDistanceFactor, 0.01f, 10.f, "%.3fx",
                       ImGuiSliderFlags_AlwaysClamp);
    tooltip("Global multiplier on the projected-size LOD distance.\nLower = coarser LODs sooner.");

    app_ui::sections::drawLodOverrideRows(ctx);
  }
}

// Master and per-bus audio levels, with status for inactive devices or missing clips.
#if DXFOREST_ENABLE_AUDIO
void drawAudioQuick(UiVariant& ctx)
{
  audio::AudioSystem& sys = ctx.audio;

  if(!sys.isActive())
  {
    const std::string& why = sys.statusMessage();
    ImGui::TextDisabled("Audio inactive%s%s", why.empty() ? "" : ": ", why.c_str());
    return;
  }

  audio::Settings& settings = sys.settings();
  bool             changed  = false;

  changed |= ImGui::SliderFloat("Master", &settings.masterVolume, 0.0f, 1.0f, "%.2f");
  tooltip("Overall audio level. Everything below is relative to this.");

  for(uint32_t i = 0; i < audio::eBusCount; ++i)
    changed |= ImGui::SliderFloat(audio::kBusNames[i], &settings.busVolume[i], 0.0f, 1.0f, "%.2f");

  if(changed)
    sys.applyVolumes();

  if(!sys.statusMessage().empty())
  {
    ImGui::TextDisabled("%s", sys.statusMessage().c_str());
    tooltip("Some clips named by the scene config could not be loaded; see the log.");
  }
}
#endif  // DXFOREST_ENABLE_AUDIO

}  // namespace

void drawQuickControlsWindow(UiVariant& ctx)
{
  if((ctx.hideUiForFullscreen && ctx.hideControlsInFullscreen) || !ctx.showQuickControls)
    return;

  ImGui::Begin("Quick controls");

  // Group scene lighting and weather controls together.
  if(ImGui::CollapsingHeader("Environment", ImGuiTreeNodeFlags_DefaultOpen))
  {
    drawTimeOfDayQuickSection(ctx);
    drawSkyBrightnessQuick(ctx);
    drawFogQuick(ctx);
    drawLightsQuick(ctx);
    drawWindStrengthQuick(ctx);
  }

#if DXFOREST_ENABLE_AUDIO
  // Audio includes environmental and player sounds.
  if(ImGui::CollapsingHeader("Audio"))
  {
    drawAudioQuick(ctx);
  }
#endif  // DXFOREST_ENABLE_AUDIO

  drawLodControlSectionQuick(ctx);

  // Group render mode, resolution and DLSS for capture setup.
  if(ImGui::CollapsingHeader("Rendering", ImGuiTreeNodeFlags_DefaultOpen))
  {
    ImGui::SeparatorText("Render mode");
    static int32_t s_previousRenderMode = ctx.renderer.m_renderMode;
    app_ui::sections::drawRenderModeSection(ctx, s_previousRenderMode);
    s_previousRenderMode = ctx.renderer.m_renderMode;

    ImGui::SeparatorText("Resolution");
    drawResolutionQuick(ctx);

    ImGui::SeparatorText("DLSS");
    drawDlssQuickSelector(ctx);
    drawDlssFgMultiplierQuick(ctx);
  }

  if(ImGui::CollapsingHeader("Capture & display", ImGuiTreeNodeFlags_DefaultOpen))
  {
    app_ui::sections::drawSaveImageSection(ctx);
    app_ui::sections::drawFullscreenSection(ctx);
  }

  // Reset applies to all saved settings, regardless of the open section.
  ImGui::Separator();
  app_ui::sections::drawResetButton(ctx);

  ImGui::End();
}

#else  // ENABLE_EXEC_UI

// When exec-mode UI is disabled the Quick controls window degrades to a no-op so
// onUIRender can still call drawQuickControlsWindow(ctx) unconditionally.
void drawQuickControlsWindow(UiVariant& /*ctx*/) {}

#endif  // ENABLE_EXEC_UI
