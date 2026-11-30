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

// Advanced settings, grouped into searchable sections. Shared controls are
// exported through app_ui::sections; other helpers remain file-local.
// Include app_ui.hpp first so ImGui math operators precede imgui_internal.h.
#include "app_ui.hpp"
#include "app_ui_file_dialog.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <string>

#include <GLFW/glfw3.h>

#include "nvgui/camera.hpp"
#include "nvgui/IconsMaterialSymbols.h"
#include "nvutils/file_operations.hpp"
#include "nvutils/logger.hpp"

#include "app_common.hpp"
#include "app_config.hpp"
#include "forest_element.hpp"

// g_cameraManip is defined in renderer.cpp; same pattern as the other
// app_ui_*.cpp TUs.  The Gamepad and Camera sections read it.
extern std::shared_ptr<nvutils::CameraManipulator> g_cameraManip;

namespace fs = std::filesystem;

using app_ui::uiColor;

namespace {

// Case-insensitive substring search.  Used both by sectionVisible (to
// gate a single CollapsingHeader) and by the cross-tab search-results
// panel (to look up matching entries in kAdvancedSections).  No
// allocation; all strings involved are short.
bool stringContainsCI(const char* haystack, const char* needle)
{
  if(haystack == nullptr || needle == nullptr || needle[0] == '\0')
    return false;
  for(const char* p = haystack; *p != '\0'; ++p)
  {
    const char* h = p;
    const char* n = needle;
    while(*h != '\0' && *n != '\0' && std::tolower(static_cast<unsigned char>(*h)) == std::tolower(static_cast<unsigned char>(*n)))
    {
      ++h;
      ++n;
    }
    if(*n == '\0')
      return true;
  }
  return false;
}

// Searchable sections and their keywords, grouped in display order by tab.
struct AdvancedSection
{
  const char* tab;
  const char* section;
  const char* keywords;
};

const AdvancedSection kAdvancedSections[] = {
    {"Forest LOD", "Plants", "per-LOD coverage table animation stop distance visibility-based update terrain global partition show vegetation show terrain scattered objects"},
    {"Forest LOD", "Forest LOD",
     "freeze foliage freeze terrain LOD switch distance out of frustum min max LOD override wind LOD influence adaptive LOD budget occupancy throttle recover"},
    {"Forest LOD", "Plant selection", "filter RT filter selected plant instance node alt-click pick"},

    {"Scene & capture", "Player & aircraft",
     "player mode walk fly helicopter aircraft fleet drone chase orbit detached camera mode height eye collision "
     "climbing climb collide trunk boulder run walk speed pace inertia terrain bounds restrict altitude downwash searchlights"},
    {"Scene & capture", "Resolution", "force final resolution custom 720p 1080p 1440p 1620p 2160p linear upscaling"},
    {"Scene & capture", "Camera", "camera widget position lookat field of view fov navigation"},
    {"Scene & capture", "Capture", "save image PNG HDR Radiance video MP4 H264 H265 codec bitrate FPS save parameters JSON fullscreen"},
    {"Scene & capture", "Scattered objects", "scattered objects density radius placement hash table grid models terrain type"},

    {"Rendering", "Materials",
     "GI max depth global illumination environment stratified tiled checkerboard alias sampling 2x2 leaf needle specular subsurface plant base blend use textures roulette primary only shadows"},

    {"Sky & volumetrics", "Sky", "cloud cover sky brightness"},
    {"Sky & volumetrics", "Atmosphere & volumetrics",
     "cloud height thickness opacity scattering absorption atmospheric haze rayleigh volumetric fog density anisotropy height fog noise wind dust raymarch froxel"},

    {"Lighting & tonemap", "Lighting",
     "exposure tone mapping ACES Reinhard Uchimura white point temperature tint saturation vibrance split toning bloom local adaptation visual adaptation HDR display paper white nits env map sky env-map resolution light density torch firefly magic stone flashlight spell star brightness shadow ray budget"},
    {"Lighting & tonemap", "Environment lights",
     "local lights scenery lights torch magic stone firefly flashlight light density light intensity light animation"},

    {"DLSS", "DLSS", "DLSS super resolution ray reconstruction RR preset DLAA optimal accumulation guide cleanup depth quantize normal median motion vector dilation roughness specular albedo visualize jitter HW depth diffuse sRGB transform PI"},
    {"DLSS", "DLSS Frame Generation", "frame generation FG multiplier queue parallelism reflex vsync latency hardware scheduling streamline"},

    {"Wind", "Wind", "wind direction wind strength wind solver random breeze simulated gust turbulence wind speed overlay damping emitter player wake push branches foliage ground cover springback trunk stiffness"},

#if DXFOREST_ENABLE_AUDIO
    {"Audio", "Audio mix", "audio sound volume master mute bus ambience footsteps player aircraft spell gain mixer"},
    {"Audio", "Sound levels",
     "audio clip volume footstep terrain type grass gravel snow mud rock road shore water vegetation pitch jitter "
     "slice onset distance attenuation birds wind canopy leaves jump land climb grunt cast impact explosion"},
    {"Audio", "Ion drive", "aircraft ion drive engine hover throttle band cutoff filter noise gain pulse downwash detune drives procedural"},
#endif  // DXFOREST_ENABLE_AUDIO

    {"Acceleration & memory", "Acceleration structure", "TLAS PTLAS prefer fast trace partition BLAS regular"},
    {"Acceleration & memory", "Terrain", "terrain heightmap tessellation chunk grid resolution LOD"},

    {"Stats", "Statistics", "plant count instance count partition count BLAS samples LOD readback"},
    {"Stats", "Acceleration stats", "TLAS size PTLAS size BLAS count instance count scratch size memory tracker forest"},

    {"Diagnostics", "Debug", "walk mode ground height movement tuning"},
#ifdef DXFOREST_DEBUG_SHADER_VALUES
    {"Diagnostics", "Debug shader values", "shader debug partition stats counters"},
#endif
    {"Diagnostics", "Gamepad", "stick button trigger axis xbox controller invert pitch dead zone sensitivity"},
    {"Diagnostics", "DLSS-G diagnostics",
     "DLSS frame generation diagnostics support resolution VRAM driver OS hybrid graphics reflex hardware scheduling"},
};

// Search targets point into the static section catalog and are consumed during this frame.
const char* s_pendingTabSwitch = nullptr;
const char* s_pendingSection   = nullptr;

// Selected tab persists while the panel is hidden. The custom strip wraps
// labels onto multiple rows because ImGui tab bars cannot wrap.
int32_t s_activeAdvancedTab = 0;

}  // namespace

// Match a section name or its catalog keywords. An empty search shows all sections.
bool sectionVisible(const char* name, const char* searchBuf)
{
  if(searchBuf == nullptr || searchBuf[0] == '\0')
    return true;
  if(stringContainsCI(name, searchBuf))
    return true;
  // Any matching catalog entry makes the section visible.
  for(const AdvancedSection& s : kAdvancedSections)
  {
    if(std::strcmp(s.section, name) == 0 && s.keywords != nullptr && stringContainsCI(s.keywords, searchBuf))
      return true;
  }
  return false;
}

namespace {

// Wrapping tab strip: renders one styled button per tab and folds
// onto a new row when the next button would overflow the available
// width.  Active tab uses ImGuiCol_TabSelected, inactive tabs use
// ImGuiCol_Tab + ImGuiCol_TabHovered, so the strip reads as a tab
// bar even though it's a sequence of Buttons.  Returns the new
// active index (== `active` when nothing was clicked).
int32_t drawWrappingTabBar(const char* id, const char* const* names, int32_t count, int32_t active)
{
  const ImGuiStyle& style      = ImGui::GetStyle();
  const float       availWidth = ImGui::GetContentRegionAvail().x;
  int32_t           newActive  = active;

  ImGui::PushID(id);
  // Track the running width of the current row so we can decide
  // whether to SameLine or wrap onto the next line for each item.
  // First button just gets emitted -- no SameLine needed because
  // ImGui already places the first call on a fresh line.
  float currentRowWidth = 0.0f;
  for(int32_t i = 0; i < count; ++i)
  {
    const float buttonWidth = ImGui::CalcTextSize(names[i]).x + style.FramePadding.x * 2.0f;
    if(i > 0)
    {
      const float candidateWidth = currentRowWidth + style.ItemSpacing.x + buttonWidth;
      if(candidateWidth > availWidth)
      {
        currentRowWidth = buttonWidth;
      }
      else
      {
        ImGui::SameLine();
        currentRowWidth = candidateWidth;
      }
    }
    else
    {
      currentRowWidth = buttonWidth;
    }

    const bool isActive = (i == active);
    if(isActive)
    {
      ImGui::PushStyleColor(ImGuiCol_Button, style.Colors[ImGuiCol_TabSelected]);
      ImGui::PushStyleColor(ImGuiCol_ButtonHovered, style.Colors[ImGuiCol_TabSelected]);
      ImGui::PushStyleColor(ImGuiCol_ButtonActive, style.Colors[ImGuiCol_TabSelected]);
    }
    else
    {
      ImGui::PushStyleColor(ImGuiCol_Button, style.Colors[ImGuiCol_Tab]);
      ImGui::PushStyleColor(ImGuiCol_ButtonHovered, style.Colors[ImGuiCol_TabHovered]);
      ImGui::PushStyleColor(ImGuiCol_ButtonActive, style.Colors[ImGuiCol_TabHovered]);
    }
    if(ImGui::Button(names[i]))
    {
      newActive = i;
    }
    ImGui::PopStyleColor(3);
  }
  ImGui::PopID();
  return newActive;
}

// The section header is the next widget at each call site.
void revealSearchTarget(const char* name)
{
  if(s_pendingSection != nullptr && std::strcmp(s_pendingSection, name) == 0)
  {
    ImGui::SetNextItemOpen(true);
    ImGui::SetScrollFromPosY(ImGui::GetCursorPosY(), 0.0f);
    s_pendingSection = nullptr;
  }
}

// Display a section only when it matches the search filter.
bool advancedSection(UiVariant& ctx, const char* name, ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_DefaultOpen)
{
  if(!sectionVisible(name, ctx.advancedSearchBuf))
    return false;
  revealSearchTarget(name);
  return ImGui::CollapsingHeader(name, flags);
}

// Search results select the owning tab and reveal the selected section.
// The filter stays active until the user clears it.
void drawSearchResults(UiVariant& ctx)
{
  const char* search = ctx.advancedSearchBuf;
  if(search[0] == '\0')
    return;

  // Pass 1: count hits and the tab headers they bring, to size the scroll child.
  int32_t     hits     = 0;
  int32_t     tabCount = 0;
  const char* countTab = nullptr;
  for(const AdvancedSection& s : kAdvancedSections)
  {
    if(stringContainsCI(s.section, search) || (s.keywords && stringContainsCI(s.keywords, search)))
    {
      ++hits;
      if(countTab == nullptr || std::strcmp(countTab, s.tab) != 0)
      {
        ++tabCount;
        countTab = s.tab;
      }
    }
  }
  if(hits == 0)
  {
    ImGui::TextColored(uiColor(1.0f, 0.6f, 0.4f), ICON_MS_SEARCH " No matches for '%s'", search);
    return;
  }
  ImGui::TextColored(uiColor(0.7f, 0.9f, 1.0f), ICON_MS_SEARCH " %d hit%s -- click to jump", hits, hits == 1 ? "" : "s");

  // Cap the panel height at 12 rows; longer result sets get a scroll bar.
  // Each hit is one row, each tab one header row plus spacing.
  const float rowHeight    = ImGui::GetTextLineHeightWithSpacing();
  const float maxHeight    = rowHeight * 12.0f;
  const float wantedHeight = rowHeight * (static_cast<float>(hits + 2 * tabCount));
  ImGui::BeginChild("##searchResults", ImVec2(0.0f, std::min(maxHeight, wantedHeight)), ImGuiChildFlags_Borders);

  const char* lastTab = nullptr;
  int32_t     idx     = 0;
  for(const AdvancedSection& s : kAdvancedSections)
  {
    const bool nameHit    = stringContainsCI(s.section, search);
    const bool keywordHit = s.keywords && stringContainsCI(s.keywords, search);
    if(!nameHit && !keywordHit)
      continue;

    if(lastTab == nullptr || std::strcmp(lastTab, s.tab) != 0)
    {
      if(lastTab != nullptr)
        ImGui::Spacing();
      ImGui::TextDisabled("%s", s.tab);
      lastTab = s.tab;
    }
    ImGui::PushID(idx++);
    char label[128];
    std::snprintf(label, sizeof(label), "  " ICON_MS_CHEVRON_RIGHT " %s", s.section);
    if(ImGui::Selectable(label))
    {
      s_pendingTabSwitch = s.tab;
      s_pendingSection   = s.section;
    }
    // Hint at why this section matched when the hit came from the
    // keyword string rather than the visible label.
    if(keywordHit && !nameHit)
      tooltip("Matches keywords for this section");
    ImGui::PopID();
  }

  ImGui::EndChild();
}

}  // namespace

namespace {

void drawShaderErrorNotice(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  if(renderer.rtPipelineInvalidShaderNotified())
  {
    ImGui::TextColored(uiColor(1.f, 0.f, 0.f), "Shader compilation error(s) - see the log; fix the shader and press R over the viewport");
  }
}

void drawPlantsSection(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  if(advancedSection(ctx, "Plants"))
  {
    // Two of the columns only do anything under a precondition set elsewhere in
    // the UI. Both preconditions are hoisted above the table and the dependent
    // columns are disabled when their precondition is off, so a control that
    // cannot currently do anything looks like it cannot.
    if(ImGui::Checkbox("Visibility-based updates", &renderer.m_useVisibilityBasedUpdate))
    {
      renderer.m_pushConst.frameIndex = 0;
    }
    tooltip(
        "Feed the per-instance pixel counters back into LOD selection.\n"
        "Both coverage columns below are read only while this is on.");

    // Partition assignment is skipped entirely on a regular TLAS, so the
    // per-LOD flag is never looked at.
    const bool partitionsActive = !renderer.accelerationStructures().useRegularTlas();
    const bool coverageActive   = renderer.m_useVisibilityBasedUpdate;

    // The coverage defaults reach 400 px (LOD 0): a logarithmic 0..1000 range holds them.
    constexpr uint32_t kCoverageMin = 0;
    constexpr uint32_t kCoverageMax = 1000;
    if(ImGui::BeginTable("##LODAdvanced", 4, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_SizingStretchProp))
    {
      ImGui::TableSetupColumn("LOD");
      ImGui::TableSetupColumn("Global partition", ImGuiTableColumnFlags_WidthStretch);
      ImGui::TableSetupColumn("Min. coverage", ImGuiTableColumnFlags_WidthStretch);
      ImGui::TableSetupColumn("Anim min. coverage", ImGuiTableColumnFlags_WidthStretch);
      ImGui::TableHeadersRow();

      for(uint32_t i = 0; i < forest_shaderio::RENDER_PLANT_LOD_COUNT; i++)
      {
        ForestDx12::LodWriteInfo& lodInfo = renderer.m_forestInstanceWriteInfo.lodWriteInfos[i];

        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::Text("%u", i);
        ImGui::TableSetColumnIndex(1);
        ImGui::BeginDisabled(!partitionsActive);
        ImGui::Checkbox(std::format("##GlobalPartitionAdvanced{}", i).c_str(), &lodInfo.globalPartition);
        ImGui::EndDisabled();
        if(!partitionsActive)
          tooltip(
              "Needs the partitioned TLAS. Turn off \"Use regular TLAS\"\n"
              "under Acceleration & memory > Acceleration structure.",
              ImGuiHoveredFlags_AllowWhenDisabled);

        ImGui::TableSetColumnIndex(2);
        // The last LOD is the coarsest, so there is no coarser level to drop to
        // and the shader never reads its threshold.
        if(i < forest_shaderio::RENDER_PLANT_LOD_COUNT - 1)
        {
          ImGui::BeginDisabled(!coverageActive);
          ImGui::SliderScalar(std::format("##MinScreenCoverageAdvanced{}", i).c_str(), ImGuiDataType_U32,
                              &lodInfo.minimalScreenCoverage, &kCoverageMin, &kCoverageMax, "%u px", ImGuiSliderFlags_Logarithmic);
          ImGui::EndDisabled();
          if(!coverageActive)
            tooltip("Needs \"Visibility-based updates\" above.", ImGuiHoveredFlags_AllowWhenDisabled);
        }
        ImGui::TableSetColumnIndex(3);
        ImGui::BeginDisabled(!coverageActive);
        ImGui::SliderScalar(std::format("##MinAnimScreenCoverageAdvanced{}", i).c_str(), ImGuiDataType_U32,
                            &lodInfo.animMinimalScreenCoverage, &kCoverageMin, &kCoverageMax, "%u px", ImGuiSliderFlags_Logarithmic);
        ImGui::EndDisabled();
        if(!coverageActive)
          tooltip("Needs \"Visibility-based updates\" above.", ImGuiHoveredFlags_AllowWhenDisabled);
      }
      ImGui::EndTable();
    }

    ImGui::Separator();

    // Uploaded as 0 whenever animation is paused, so the slider is inert then.
    ImGui::BeginDisabled(!renderer.m_animate);
    ImGui::SliderFloat("Animation stop distance", &renderer.m_animationStopDistance, 0.f, 100000.f, "%.0f m");
    ImGui::EndDisabled();
    if(!renderer.m_animate)
      tooltip("Animation is paused, so nothing is animating to stop.", ImGuiHoveredFlags_AllowWhenDisabled);

    ImGui::Checkbox("Show terrain", &renderer.m_showTerrain);
    if(ImGui::Checkbox("Show vegetation", &renderer.m_showVegetation))
    {
      renderer.m_cycleVegetation = true;
    }
    ImGui::Checkbox("Show scattered objects", &renderer.m_scatteredObjectsEnabled);

    ImGui::BeginDisabled(!partitionsActive);
    bool terrainInGlobalPartition = renderer.m_terrainInGlobalPartition;
    ImGui::Checkbox("Terrain in global partition", &renderer.m_terrainInGlobalPartition);
    if(terrainInGlobalPartition != renderer.m_terrainInGlobalPartition)
    {
      renderer.m_cycleTerrain = true;
    }
    ImGui::EndDisabled();
    if(!partitionsActive)
      tooltip(
          "Needs the partitioned TLAS. Turn off \"Use regular TLAS\"\n"
          "under Acceleration & memory > Acceleration structure.",
          ImGuiHoveredFlags_AllowWhenDisabled);
  }
}

void drawAtmosphereSection(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  // Atmospheric controls: cloud detail, fog, dust, froxel.  The material
  // toggles live in drawMaterialsSection (Rendering tab) and the cloud-cover
  // slider in drawSkySection (Sky & volumetrics > Sky).
  if(advancedSection(ctx, "Atmosphere & volumetrics"))
  {
    ImGui::SliderFloat("Cloud height", &renderer.m_pushConst.cloudHeight, 0.f, 2000.f, "%.0f m");
    ImGui::SliderFloat("Cloud thickness", &renderer.m_pushConst.cloudThickness, 0.f, 1000.f, "%.0f m");
    ImGui::SliderFloat("Cloud opacity", &renderer.m_pushConst.cloudOpacity, 0.f, 100.f);
    ImGui::SliderFloat("Cloud scattering", &renderer.m_pushConst.cloudScattering, 0.f, 5.f, "%.2f");
    tooltip("In-scattering brightness multiplier.\nHigher = brighter, more luminous clouds.");
    ImGui::SliderFloat("Cloud absorption", &renderer.m_pushConst.cloudAbsorption, 0.f, 5.f, "%.2f");
    tooltip("Extinction multiplier controlling cloud optical density.\nHigher = denser, more opaque clouds.");
    if(ImGui::SliderFloat("Cloud noise ratio", &renderer.settings().cloudNoiseRatio, 0.0f, 1.0f, "%.2f"))
      renderer.m_pushConst.frameIndex = 0;
    tooltip(
        "Controls per-step randomization of cloud ray-march step length.\n"
        "0 = stable step size, 1 = maximum jitter/variance.");
    if(ImGui::Checkbox("Decorrelate cloud shadows", &renderer.settings().decorrelateCloudShadowSamples))
      renderer.m_pushConst.frameIndex = 0;
    tooltip(
        "Use per-pixel/per-frame jitter for cloud-shadow attenuation samples.\n"
        "Disable to use the stable world-space dither path.");
    ImGui::SliderFloat("Atmospheric haze", &renderer.m_pushConst.rayleighScatteringStrength, 0.f, 2.f, "%.2fx");

    ImGui::Separator();
    ImGui::Text("Volumetric fog");

#ifdef OUTPUT_RENDER_ALPHA
    ImGui::BeginDisabled(true);
#endif
    ImGui::Checkbox("Enable volumetric fog", &renderer.m_fogEnabled);
#ifdef OUTPUT_RENDER_ALPHA
    ImGui::EndDisabled();
#endif
    ImGui::BeginDisabled(!renderer.m_fogEnabled);

    ImGui::SliderFloat("Fog strength", &renderer.m_fogStrength, 0.0f, 4.0f, "%.2fx");
    tooltip(
        "Multiplies all three densities below at once (global, height and\n"
        "dust). Use this to dial the whole effect in or out; use the\n"
        "individual densities to change the mix between them.");

    ImGui::SliderFloat("Fog density", &renderer.m_fogDensity, 0.0f, 0.1f, "%.4f /m", ImGuiSliderFlags_AlwaysClamp);
    tooltip("Global, height-independent fog density (0 = no fog). Scaled by Fog strength.");

    ImGui::SliderFloat("Fog scattering", &renderer.m_fogScattering, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    tooltip("How much light scatters in fog");

    ImGui::SliderFloat("Fog absorption", &renderer.m_fogAbsorption, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    tooltip("How much light is absorbed by fog");

    ImGui::SliderFloat("Fog anisotropy", &renderer.m_fogAnisotropy, -app_common::kFogAnisotropyMax,
                       app_common::kFogAnisotropyMax, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    tooltip("Henyey-Greenstein phase parameter\n<0 = back-scatter, 0 = isotropic, >0 = forward-scatter");

    // The range reaches the 20 km default (Renderer::m_fogMaxDistance).
    ImGui::SliderFloat("Fog max distance", &renderer.m_fogMaxDistance, 100.0f, 20000.0f, "%.0f m",
                       ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
    tooltip("Maximum distance for fog effects");

    ImGui::Separator();
    ImGui::Text("Height fog");

    ImGui::SliderFloat("Height fog density", &renderer.m_heightFogDensity, 0.0f, 0.1f, "%.4f /m", ImGuiSliderFlags_AlwaysClamp);
    tooltip("Additional fog density near ground level. Scaled by Fog strength.");

    ImGui::SliderFloat("Height falloff", &renderer.m_heightFogFalloff, 1.0f, 200.0f, "%.1f m");
    tooltip("Exponential scale of the height fog: its density falls by 1/e per this many meters above the offset");

    ImGui::SliderFloat("Height offset", &renderer.m_heightFogOffset, -100.0f, 100.0f, "%.1f m");
    tooltip("Base height for height-based fog");

    ImGui::SliderFloat("Max fog height", &renderer.m_maxFogHeight, 50.0f, 2000.0f, "%.0f m");
    tooltip("Height scale of the fog: its density falls to 5% at this height\n(the march stops at 4x the height)");

    ImGui::Separator();
    ImGui::Text("Fog noise");

    ImGui::SliderFloat("Noise scale", &renderer.m_fogNoiseScale, 0.001f, 0.1f, "%.4f");
    tooltip("Scale of noise for fog variation");

    ImGui::SliderFloat("Noise strength", &renderer.m_fogNoiseStrength, 0.0f, 1.0f, "%.2f");
    tooltip("Strength of noise-based density variation (0 = uniform fog)");

    ImGui::SliderFloat("Temporal blend", &renderer.m_fogTemporalBlend, 0.0f, 0.99f, "%.2f");
    tooltip("Weight of the previous frame in the froxel transmittance volume that sizes the fog / cloud blur\n(same froxel, no reprojection; higher = smoother but slower to react)");

    ImGui::SliderFloat("Fog stability", &renderer.m_fogVeilStability, 0.0f, 0.99f, "%.2f");
    tooltip(
        "Weight of the previous frame's (reprojected) fog in the fog march. The march is Monte Carlo, so\n"
        "higher = steadier dense fog and dust, at the cost of a little lag when the fog changes quickly.\n"
        "0 = no temporal filtering.");

    ImGui::SliderFloat("Fog / cloud blur", &renderer.m_fogBlur, 0.0f, 2.0f, "%.2f");
    tooltip("Blur from visibility loss through fog, dust, and clouds");

    ImGui::Separator();
    ImGui::Text("Wind-driven dust");

    ImGui::SliderFloat("Dust density", &renderer.m_dustDensity, 0.0f, 0.02f, "%.4f /m", ImGuiSliderFlags_AlwaysClamp);
    tooltip(
        "Dust density when wind is blowing (0 = no dust effect)\n"
        "0.001-0.003 = natural ground dust, values above 0.01 become dense plumes");

    ImGui::SliderFloat("Dust height", &renderer.m_dustHeight, 1.0f, 20.0f, "%.1f m");
    tooltip("Cap on the dust layer's height above ground (meters), before noise: thinner dust stays lower, and noise moves the top by about 40% either way");

    ImGui::SliderInt("Primary raymarch steps", &renderer.m_primaryRaymarchSteps, app_common::kPrimaryRaymarchStepsMin,
                     app_common::kPrimaryRaymarchStepsMax, "%d steps");
    tooltip("Minimum ray march samples per primary fog ray; long rays take more, at most 96\n(higher = less banding, lower = better performance)");

    ImGui::Separator();
    ImGui::Text("Fog / dust material");

    // Albedos: a typed value outside [0, 1] would make the medium absorb
    // everything or gain energy.
    if(ImGui::ColorEdit3("Fog color", &renderer.m_fogColor.x))
      renderer.m_fogColor = glm::clamp(renderer.m_fogColor, 0.0f, 1.0f);
    tooltip("Albedo/tint color for fog scattering (e.g., white-gray for mist)");

    if(ImGui::ColorEdit3("Dust color", &renderer.m_dustColor.x))
      renderer.m_dustColor = glm::clamp(renderer.m_dustColor, 0.0f, 1.0f);
    tooltip("Albedo/tint color for dust scattering (e.g., tan/brown for desert dust)");

    ImGui::Separator();
    ImGui::Text("Froxel quality");

    // The grid extents are baked into the froxel images, so a change rebuilds
    // the grid on the next fog frame. The rebuild drains the device, so it
    // waits for the slider release.
    ImGui::SliderInt("Froxel tile size", &renderer.m_froxelTileSize, Renderer::kFroxelTileSizeMin,
                     Renderer::kFroxelTileSizeMax, "%d pixels", ImGuiSliderFlags_AlwaysClamp);
    bool froxelGridChanged = ImGui::IsItemDeactivatedAfterEdit();
    tooltip("Size of each froxel in pixels (lower = higher quality but more expensive)\n1-2 = very high quality\n4-8 = balanced\n16 and above = fast but blocky");

    ImGui::SliderInt("Froxel depth slices", &renderer.m_froxelSlices, Renderer::kFroxelSlicesMin,
                     Renderer::kFroxelSlicesMax, "%d slices", ImGuiSliderFlags_AlwaysClamp);
    froxelGridChanged |= ImGui::IsItemDeactivatedAfterEdit();
    tooltip("Number of depth slices in the froxel grid. More slices = finer depth resolution but higher memory/compute cost.");
    if(froxelGridChanged)
    {
      renderer.m_context->waitIdle();
      renderer.invalidateFroxelVolumetrics();
    }
    ImGui::EndDisabled();
  }
}

#if DXFOREST_ENABLE_AUDIO
// A row of controls for one ClipSet. The whole point of this panel is that the
// ClipSet fields are read at TRIGGER time and cached nowhere, so every slider
// here takes effect on the very next footfall with no reload -- which is the
// only way tuning a mix is bearable.
void drawClipSetRow(const char* label, audio::ClipSet& set)
{
  if(set.files.empty())
  {
    ImGui::TextDisabled("%s: no clips", label);
    return;
  }

  ImGui::PushID(label);
  if(ImGui::TreeNode(label, "%s (%zu clip%s)", label, set.files.size(), set.files.size() == 1 ? "" : "s"))
  {
    ImGui::SliderFloat("Volume", &set.volume, 0.0f, 2.0f, "%.2f");
    tooltip(
        "Linear gain for this sound, on top of its bus and the master.\n"
        "Above 1 is allowed: some source recordings are simply quiet.");
    ImGui::SliderFloat("Normalize to peak", &set.normalizePeak, 0.0f, 1.0f, "%.2f");
    tooltip(
        "Scale the clip so its loudest sample hits this level. 0 plays it at its\n"
        "authored level.\n"
        "These recordings come from wildly different sources -- a close-mic'd footstep\n"
        "peaks near full scale, a distant wind recording can sit 30 dB below it -- so\n"
        "without this the sliders spend their range compensating for the source\n"
        "material instead of setting the mix. Takes effect on the next trigger\n"
        "(at once for the wind and canopy beds).");

    ImGui::SliderFloat("Pitch jitter", &set.pitchJitter, 0.0f, 0.5f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    tooltip(
        "Random pitch applied per trigger, +/- this fraction.\n"
        "The main defense against a small clip bank sounding like a loop.");

    ImGui::SliderFloat("Min distance", &set.minDistance, 0.5f, 100.0f, "%.1f m", ImGuiSliderFlags_AlwaysClamp);
    tooltip("Below this distance the sound plays at full volume.");
    ImGui::SliderFloat("Max distance", &set.maxDistance, std::max(10.0f, set.minDistance), 4000.0f, "%.0f m",
                       ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
    tooltip(
        "Where the attenuation stops: the level falls as Min / distance up to\n"
        "here and holds beyond it, so a larger value makes far sounds quieter.\n"
        "A spell impact lands hundreds of meters downrange -- if you cannot\n"
        "hear it, raise Min distance.");

    if(set.sliceSeconds > 0.0f)
    {
      ImGui::SliderFloat("Window", &set.sliceSeconds, 0.05f, 5.0f, "%.2f s", ImGuiSliderFlags_AlwaysClamp);
      tooltip("Length of the window cut out of the source recording.");
      if(set.fadeFraction > 0.0f)
      {
        ImGui::SliderFloat("Fade (fraction of window)", &set.fadeFraction, 0.0f, 0.5f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        tooltip("Fade in and out of the window, as a fraction of its length (fadeFraction). At 0 the window edges click.");
      }
      else
      {
        ImGui::SliderFloat("Fade", &set.fadeSeconds, 0.0f, 0.5f, "%.3f s", ImGuiSliderFlags_AlwaysClamp);
        tooltip("Fade in and out of the window. At 0 the window edges click.");
      }
      ImGui::Checkbox("Onset aligned", &set.onsetAligned);
      tooltip(
          "Start the window at a detected transient instead of at a random point.\n"
          "Only applies to clips whose onsets were analyzed at load: set onsetAligned in the scene's audio section.");
      ImGui::Checkbox("Strongest onset", &set.onsetStrongest);
      tooltip(
          "Always start at the loudest transient in the file rather than a random one.\n"
          "Right for a single authored sound with a build-up -- an explosion whose\n"
          "recording opens with a swoosh -- and wrong for a bank, where the whole\n"
          "point is that consecutive triggers differ.");
    }

    for(const std::string& file : set.files)
    {
      ImGui::BulletText("%s", nvutils::utf8FromPath(std::filesystem::path(file).filename()).c_str());
    }
    ImGui::TreePop();
  }
  ImGui::PopID();
}

void drawAudioMixSection(UiVariant& ctx)
{
  audio::AudioSystem& sys = ctx.audio;

  if(!sys.isActive())
  {
    ImGui::TextDisabled("Audio inactive%s%s", sys.statusMessage().empty() ? "" : ": ", sys.statusMessage().c_str());
    ImGui::TextWrapped(
        "Audio is skipped for unattended runs (--play, --bench, --pngdumpfreq) and when no output device could be opened. "
        "Otherwise, check that the scene config has an `audio` section naming clips that exist.");
    return;
  }

  bool muted = sys.isMuted();
  if(ImGui::Checkbox("Mute", &muted))
    sys.setMuted(muted);
  tooltip("Same switch as the speaker icon in the toolbar.");

  audio::Settings& settings = sys.settings();
  bool             changed  = false;
  changed |= ImGui::SliderFloat("Master", &settings.masterVolume, 0.0f, 1.0f, "%.2f");
  ImGui::Separator();
  for(uint32_t i = 0; i < audio::eBusCount; ++i)
    changed |= ImGui::SliderFloat(audio::kBusNames[i], &settings.busVolume[i], 0.0f, 1.0f, "%.2f");
  if(changed)
    sys.applyVolumes();

  ImGui::Separator();
  ImGui::Text("%u clips decoded, %u voices active", sys.loadedClipCount(), sys.activeVoiceCount());

  // Bed diagnostics. The beds are the one part of the mix with no trigger to
  // watch for, so when they are inaudible there is nothing to observe except
  // these numbers: whether the voice exists at all, and what gain is on it.
  const audio::AudioSystem::BedDebug wind   = sys.windBedDebug();
  const audio::AudioSystem::BedDebug canopy = sys.canopyBedDebug();
  ImGui::Text("Wind bed:   %s  gain %.3f x clip %.2f", wind.valid ? "live" : "FAILED", wind.gain, wind.clipVolume);
  ImGui::Text("Canopy bed: %s  gain %.3f x clip %.2f", canopy.valid ? "live" : "FAILED", canopy.gain, canopy.clipVolume);
  ImGui::Text("Wind strength %.2f   canopy density %.2f   height AGL %.1f m", sys.windStrengthDebug(),
              sys.canopyDensityDebug(), sys.heightAboveGroundDebug());
  ImGui::Text("Sliding: %s   speed %.1f m/s   grains %u", sys.slidingDebug() ? "YES" : "no", sys.slideSpeedDebug(),
              sys.slideGrainsDebug());
  tooltip(
      "Sliding only starts on terrain steeper than Player maxClimbAngle (55 deg\n"
      "by default), so if this never reads YES the slope was not steep enough --\n"
      "the sound is not the thing that is missing.");
  if(sys.rushDistanceDebug() >= 0.0f)
    ImGui::Text("Nearest spell: %.0f m   rush gain %.4f", sys.rushDistanceDebug(), sys.rushGainDebug());
  else
    ImGui::TextDisabled("Nearest spell: none in flight");
  tooltip(
      "Wind strength is the scene's globalWindStrength normalized; canopy density is\n"
      "the vegetation on a ring around the listener (Canopy sample radius), so it is\n"
      "zero away from vegetation.\n"
      "If a bed reads FAILED, its clip did not decode -- check the log.");
  if(!sys.statusMessage().empty())
    ImGui::TextDisabled("%s", sys.statusMessage().c_str());
}

void drawSoundLevelsSection(UiVariant& ctx)
{
  audio::AudioSystem& sys = ctx.audio;
  if(!sys.isActive())
  {
    ImGui::TextDisabled("Audio inactive%s%s", sys.statusMessage().empty() ? "" : ": ", sys.statusMessage().c_str());
    return;
  }
  audio::Settings& settings = sys.settings();
  ImGui::TextDisabled("Live tuning: not saved by Save parameters, not restored by Reset.");

  ImGui::SeparatorText("Footsteps");
  ImGui::SliderFloat("Crouch gain", &settings.footsteps.crouchGain, 0.0f, 1.0f, "%.2f");
  tooltip("Footstep level at full crouch, as a fraction of standing.");
  ImGui::SliderFloat("Crouch pitch", &settings.footsteps.crouchPitch, 0.6f, 1.2f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
  tooltip(
      "Pitch at full crouch. Slightly down: a foot set down deliberately has\n"
      "less of the sharp attack that reads as a stride.");
  drawClipSetRow("Default", settings.footsteps.defaultSteps);
  for(uint32_t i = 0; i < terraingen::eTerrainTypeCount; ++i)
    drawClipSetRow(app_common::kTerrainTypeNames[i].displayName, settings.footsteps.byTerrainType[i]);

  ImGui::SeparatorText("Ambience");
  drawClipSetRow("Wind bed", settings.ambience.windBed);
  drawClipSetRow("Canopy", settings.ambience.canopyFar);
  drawClipSetRow("Leaves", settings.ambience.leavesNear);
  drawClipSetRow("Birds", settings.ambience.birds);
  ImGui::SliderFloat("Bird interval min", &settings.ambience.birdMinInterval, 1.0f, 60.0f, "%.1f s", ImGuiSliderFlags_AlwaysClamp);
  ImGui::SliderFloat("Bird interval max", &settings.ambience.birdMaxInterval, 1.0f, 120.0f, "%.1f s", ImGuiSliderFlags_AlwaysClamp);
  ImGui::SliderFloat("Bird radius max", &settings.ambience.birdMaxRadius, 5.0f, 200.0f, "%.0f m");
  ImGui::SliderFloat("Birds full below", &settings.ambience.birdFullHeight, 5.0f, 200.0f, "%.0f m");
  tooltip("Height above the terrain below which birds play at full volume.");
  ImGui::SliderFloat("Birds silent above", &settings.ambience.birdSilentHeight, 20.0f, 800.0f, "%.0f m");
  tooltip(
      "Height above the terrain past which birds stop entirely.\n"
      "They belong to the forest floor, not to the sky.");
  ImGui::SliderFloat("Bed fade", &settings.ambience.bedFadeSeconds, 0.05f, 5.0f, "%.2f s");
  tooltip("How quickly the beds follow a change in their driving parameters.");
  ImGui::SliderFloat("Bed start fade", &settings.ambience.bedStartFadeSeconds, 0.05f, 3.0f, "%.2f s");
  tooltip("The first fade-in after load, which has no previous state to ease away from.");
  ImGui::SliderFloat("Canopy sample radius", &settings.ambience.canopySampleRadius, 2.0f, 100.0f, "%.0f m");
  tooltip(
      "How far out the terrain is sampled to judge enclosure. Sampling only the\n"
      "point underfoot silences the canopy on a forest trail, which is classified\n"
      "as road even though the trees are still a couple of meters away.");
  ImGui::SliderFloat("Canopy center weight", &settings.ambience.canopyCenterWeight, 0.0f, 1.0f, "%.2f");
  tooltip("Weight of the point underfoot against the ring around it.");
  ImGui::SliderFloat("Canopy smoothing", &settings.ambience.canopySmoothTime, 0.05f, 6.0f, "%.2f s");
  ImGui::SliderFloat("Wind min gain", &settings.ambience.windMinGain, 0.0f, 1.0f, "%.2f");
  tooltip(
      "Absolute floor on the wind bed, applied after wind strength, altitude,\n"
      "gusting and downwash. A forest is never silent, and those terms multiply --\n"
      "so they can all sit near their minimum at once and produce a level none of\n"
      "them individually asked for.");
  ImGui::SliderFloat("Wind floor", &settings.ambience.windFloor, 0.0f, 1.0f, "%.2f");
  tooltip(
      "Share of the wind bed that plays even when the scene's wind strength is zero.\n"
      "Without it, a calm scene has no ambience at all however the sliders are set.");
  ImGui::SliderFloat("Wind altitude base", &settings.ambience.windAltitudeBase, 0.0f, 2000.0f, "%.0f m");
  tooltip(
      "Absolute altitude where the wind boost starts. Terrain does not begin at\n"
      "y=0, so leaving this at zero spends most of the ramp below the ground.");
  ImGui::SliderFloat("Wind ground gain", &settings.ambience.windGroundGain, 0.0f, 2.0f, "%.2fx");
  tooltip("Wind bed gain at and below the base altitude -- what you hear standing on the floor.");
  ImGui::SliderFloat("Wind altitude ref", &settings.ambience.windAltitudeReference, 50.0f, 3000.0f, "%.0f m",
                     ImGuiSliderFlags_Logarithmic);
  tooltip("Absolute altitude at which the wind boost is fully applied.");
  ImGui::SliderFloat("Wind altitude boost", &settings.ambience.windAltitudeBoost, 1.0f, 4.0f, "%.2fx");
  tooltip("Wind bed gain multiplier at and above the reference altitude.");

  ImGui::SeparatorText("Player");
  drawClipSetRow("Jump", settings.player.jump);
  drawClipSetRow("Land", settings.player.land);
  drawClipSetRow("Land (heavy)", settings.player.landHeavy);
  drawClipSetRow("Climb", settings.player.climb);
  drawClipSetRow("Landing grunt", settings.player.landGrunt);
  ImGui::SliderFloat("Grunt above fall height", &settings.player.gruntFallHeight, 0.5f, 15.0f, "%.1f m");
  tooltip(
      "Drop height above which the player also grunts on landing, on top of the\n"
      "impact sound. Height rather than impact speed, because the conversion\n"
      "depends on the player gravity (35 here, not 9.81) and nobody has an\n"
      "intuition for the resulting speeds.");
  ImGui::SliderFloat("Heavy landing above", &settings.player.heavyLandingSpeed, 1.0f, 20.0f, "%.1f m/s");
  tooltip("Downward speed at touchdown above which the heavy landing clip replaces the light one.");

  ImGui::SeparatorText("Slide (granular)");
  ImGui::Checkbox("Slide enabled", &settings.slide.enabled);
  tooltip(
      "Short overlapping windows streamed out of a continuous recording of the\n"
      "right material. Gravel is individual stones knocking together, and no\n"
      "amount of filtering makes noise granular -- the structure IS the sound,\n"
      "so this uses a real take rather than the generator the drive and the\n"
      "spell rush use.");
  drawClipSetRow("Slide default", settings.slide.defaultClips);
  for(uint32_t i = 0; i < terraingen::eTerrainTypeCount; ++i)
  {
    ImGui::PushID(int32_t(1000 + i));
    drawClipSetRow(app_common::kTerrainTypeNames[i].displayName, settings.slide.byTerrainType[i]);
    ImGui::PopID();
  }
  ImGui::SliderFloat("Grains/s (idle)", &settings.slide.grainRateIdle, 1.0f, 40.0f, "%.0f");
  ImGui::SliderFloat("Grains/s (full)", &settings.slide.grainRateFull, 1.0f, 60.0f, "%.0f");
  tooltip(
      "Windows per second. Density is most of what separates a slow scrape from\n"
      "a fast one -- faster scree is MORE stones, not louder ones.");
  ImGui::SliderFloat("Slide idle gain", &settings.slide.idleGain, 0.0f, 1.5f, "%.2f");
  ImGui::SliderFloat("Slide full gain", &settings.slide.fullGain, 0.0f, 2.0f, "%.2f");
  ImGui::SliderFloat("Slide speed ref", &settings.slide.speedReference, 1.0f, 20.0f, "%.1f m/s");

  ImGui::SeparatorText("Spell");
  drawClipSetRow("Cast", settings.spell.cast);
  drawClipSetRow("Impact", settings.spell.impact);
  ImGui::SeparatorText("Rush (generated, in flight)");
  ImGui::SliderFloat("Rush volume", &settings.spell.rushVolume, 0.0f, 3.0f, "%.2f");
  ImGui::SliderFloat("Rush idle gain", &settings.spell.rushIdleGain, 0.0f, 1.0f, "%.2f");
  ImGui::SliderFloat("Rush speed ref", &settings.spell.rushSpeedReference, 5.0f, 300.0f, "%.0f m/s");
  tooltip("Projectile speed at which the rush is at full tilt. Match it to Spell speed.");
  ImGui::SliderFloat("Rush low cut (idle)", &settings.spell.rushLowCutIdleHz, 20.0f, 1000.0f, "%.0f Hz");
  ImGui::SliderFloat("Rush high cut (idle)", &settings.spell.rushHighCutIdleHz, 100.0f, 8000.0f, "%.0f Hz", ImGuiSliderFlags_Logarithmic);
  ImGui::SliderFloat("Rush low cut (full)", &settings.spell.rushLowCutFullHz, 20.0f, 1000.0f, "%.0f Hz");
  ImGui::SliderFloat("Rush high cut (full)", &settings.spell.rushHighCutFullHz, 100.0f, 12000.0f, "%.0f Hz", ImGuiSliderFlags_Logarithmic);
  ImGui::SliderFloat("Rush min distance", &settings.spell.rushMinDistance, 1.0f, 200.0f, "%.0f m", ImGuiSliderFlags_AlwaysClamp);
  tooltip("Full level inside this radius; the falloff starts here.");
  ImGui::SliderFloat("Rush falloff power", &settings.spell.rushFalloffPower, 0.5f, 4.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
  tooltip(
      "Exponent on (minDistance / distance). 1 is inverse distance; above that\n"
      "falls off faster. The engine attenuation is neutral for this voice, so\n"
      "this curve is the whole story and can be read back below.");
  ImGui::SliderFloat("Rush fade start", &settings.spell.rushFadeStart, 10.0f, 1000.0f, "%.0f m");
  ImGui::SliderFloat("Rush fade end", &settings.spell.rushFadeEnd, 20.0f, 2000.0f, "%.0f m");
  tooltip(
      "Distance window over which the rush fades to silence, on top of the (min/d)^power falloff;\n"
      "without it a level shot is still audible twenty seconds later.");
  ImGui::SliderFloat("Rush max age", &settings.spell.rushMaxAge, 0.0f, 30.0f, "%.1f s");
  tooltip(
      "Seconds after launch at which the rush ends regardless of distance.\n"
      "A spell flies straight for its full 30 s lifetime, so without this a few\n"
      "shots leave a wall of rush behind for half a minute.\n"
      "0 disables the age fade; distance alone then ends the rush.");
  ImGui::SliderFloat("Rush age fade", &settings.spell.rushAgeFade, 0.1f, 5.0f, "%.1f s");
  tooltip("Seconds of fade-out ending at Rush max age.");
  ImGui::SliderFloat("Impact reference speed", &settings.spell.impactReferenceSpeed, 10.0f, 300.0f, "%.0f m/s");
  tooltip("Projectile speed at which the impact reaches full volume.");
  ImGui::SliderFloat("Aircraft cast gain", &settings.spell.aircraftCastGain, 1.0f, 8.0f, "%.2fx");
  tooltip(
      "Extra gain for a spell cast from the aircraft. The craft is tens to\n"
      "hundreds of meters from the listener depending on camera mode, so the\n"
      "on-foot level arrives as nothing.");
  ImGui::SliderFloat("Aircraft cast max distance", &settings.spell.aircraftCastMaxDistance,
                     std::max(100.0f, settings.spell.aircraftCastMinDistance), 4000.0f, "%.0f m",
                     ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
  tooltip("Max distance of a spell cast from the aircraft: the attenuation stops here.");
  if(ImGui::Button("Cast spell [F]"))
    ctx.renderer.castSpell();
  tooltip(
      "Same action as the button on the Lighting tab, repeated here so the cast\n"
      "and impact sounds can be auditioned without leaving this panel.");
}

void drawIonDriveSection(UiVariant& ctx)
{
  audio::AudioSystem& sys = ctx.audio;
  if(!sys.isActive())
  {
    ImGui::TextDisabled("Audio inactive%s%s", sys.statusMessage().empty() ? "" : ": ", sys.statusMessage().c_str());
    return;
  }
  audio::IonDriveSettings& ion = sys.settings().ionDrive;
  ImGui::TextDisabled("Live tuning: not saved by Save parameters, not restored by Reset.");

  ImGui::TextWrapped(
      "The aircraft drive is generated, not sampled: band-limited noise whose band and gain follow engine load, "
      "pulsing at the aircraft's downwashFrequency. Every control here is live -- switch to Aircraft mode (M) and "
      "fly with this panel open.");
  ImGui::Separator();

  ImGui::BeginDisabled(!sys.hasIonDriveVoices());
  ImGui::Checkbox("Enabled", &ion.enabled);
  ImGui::EndDisabled();
  tooltip(sys.hasIonDriveVoices() ? "Mutes or restores the drives." :
                                    "The scene starts with the ion drive disabled, so no drive voices exist;\n"
                                    "enable it in the scene file (audio.ionDrive.enabled).",
          ImGuiHoveredFlags_AllowWhenDisabled);

  int32_t drives = int32_t(ion.driveCount);
  if(ImGui::SliderInt("Drive units", &drives, 1, 4))
    ion.driveCount = uint32_t(drives);
  tooltip(
      "Independent noise bands, detuned against each other.\n"
      "The beating between them is what makes the craft read as large.");
  ImGui::SliderFloat("Detune", &ion.detune, 0.0f, 0.5f, "%.3f");
  tooltip("How far apart the drive units sit in frequency, as a fraction of the band.");

  ImGui::SeparatorText("Band (lower = larger craft)");
  ImGui::SliderFloat("Zero-load low cut", &ion.idleLowCutHz, 15.0f, 400.0f, "%.0f Hz");
  ImGui::SliderFloat("Zero-load high cut", &ion.idleHighCutHz, 60.0f, 3000.0f, "%.0f Hz", ImGuiSliderFlags_Logarithmic);
  ImGui::SliderFloat("Full low cut", &ion.fullLowCutHz, 15.0f, 400.0f, "%.0f Hz");
  ImGui::SliderFloat("Full high cut", &ion.fullHighCutHz, 100.0f, 8000.0f, "%.0f Hz", ImGuiSliderFlags_Logarithmic);

  ImGui::SeparatorText("Level");
  ImGui::SliderFloat("Zero-load gain", &ion.idleGain, 0.0f, 1.0f, "%.3f");
  tooltip(
      "Level at zero drive load. The load never drops below the hover load\n"
      "(Aircraft::kHoverDriveLoad, 0.45), so a hover plays 45% of the way from\n"
      "here to Full gain.");
  ImGui::SliderFloat("Full gain", &ion.fullGain, 0.0f, 1.5f, "%.3f");
  ImGui::SliderFloat("Pulse depth", &ion.pulseDepth, 0.0f, 1.0f, "%.3f");
  tooltip("Depth of the amplitude throb. Its rate is the aircraft's downwashFrequency.");
  ImGui::SliderFloat("Response", &ion.responseTime, 0.02f, 2.0f, "%.2f s");
  tooltip("How quickly the drive follows a change in engine load.");

  ImGui::SliderFloat("Gust response", &ion.gustDepth, 0.0f, 1.0f, "%.2f");
  tooltip(
      "How hard each engine wanders on its own as gusts load and unload it.\n"
      "Unlike the pulse above -- which is one rhythm shared by every drive --\n"
      "each engine gets its own, so they never line up and a hover stops\n"
      "sounding like a held pad. Scaled by the craft's airspeed (its own speed\n"
      "plus the scene wind), with a floor at hover, so a hovering craft still\n"
      "wanders a little.");
  ImGui::SliderFloat("Gust rate", &ion.gustRateHz, 0.05f, 2.0f, "%.2f Hz");
  tooltip("Rate of that wander. Slow: this is weather, not vibrato.");

  ImGui::SeparatorText("Distance");
  ImGui::SliderFloat("Min distance##ion", &ion.minDistance, 1.0f, 100.0f, "%.0f m", ImGuiSliderFlags_AlwaysClamp);
  ImGui::SliderFloat("Max distance##ion", &ion.maxDistance, std::max(50.0f, ion.minDistance), 4000.0f, "%.0f m",
                     ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);

  ImGui::Separator();
  const Aircraft& ac = ctx.input.player.getAircraft();
  ImGui::Text("Engine load: %.2f   Downwash: %.2f   Pulse: %.1f Hz", ac.getDriveLoad(), ac.getDownwashStrength(),
              ac.config.downwashFrequency);
  if(!ctx.input.player.isAircraftMode())
    ImGui::TextDisabled("Not in aircraft mode -- press M until the aircraft comes up.");
}

#endif  // DXFOREST_ENABLE_AUDIO

void drawWindSection(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  if(advancedSection(ctx, "Wind"))
  {
    ImGui::Text("Wind mode");
    ImGui::Indent();
    if(ImGui::RadioButton("Random breeze", renderer.m_windMode == ForestDx12::eRandomBreeze))
      renderer.m_windMode = ForestDx12::eRandomBreeze;
    if(ImGui::RadioButton("Simulated wind", renderer.m_windMode == ForestDx12::eCustomWind))
      renderer.m_windMode = ForestDx12::eCustomWind;
    ImGui::Unindent();
    ImGui::SliderFloat("Wind strength", &renderer.m_windStrength, 0.f, Renderer::kMaxWindStrength, "%.1f m/s",
                       ImGuiSliderFlags_AlwaysClamp);
    tooltip(
        "Global wind speed (m/s): drives the wind solver, plant and scattered-object\n"
        "sway, cloud drift, the aircraft's drift and the wind sound");
    app_ui::sections::drawWindDirectionSlider(ctx);
    ImGui::SeparatorText("Player wake");
    {
      // Independent of the wind grid above, which is ~3 m per cell and sampled
      // once per plant at its root -- see shaders/scene/player_wake_shaderio.h.
      PlayerWakeTracker& wake = renderer.m_playerWake;

      ImGui::Checkbox("Push branches aside", &wake.enabled);
      tooltip("Foliage is pushed away along the player's recent path.");

      ImGui::BeginDisabled(!wake.enabled);

      ImGui::SliderFloat("Wake strength", &wake.strength, 0.f, 4.f, "%.2f");
      ImGui::SliderFloat("Wake radius", &wake.radius, 0.2f, 3.f, "%.2f m");
      tooltip("Horizontal reach. A little wider than a body, since arms and shoulders sweep.");

      ImGui::SliderFloat("Body half-height", &wake.halfHeight, 0.3f, 2.f, "%.2f m");
      tooltip("Vertical reach. With the offset below, this is what reaches the player's feet.");

      ImGui::SliderFloat("Eye to body center", &wake.eyeToBodyCenter, 0.f, 1.5f, "%.2f m");
      tooltip("How far below the camera the contact volume is centered.");

      ImGui::SliderFloat("Wake lifetime", &wake.lifetime, 0.2f, 4.f, "%.2f s");
      tooltip("Length of the trail left behind a moving player.");

      ImGui::SliderFloat("Standing push", &wake.staticPush, 0.f, 1.5f, "%.2f");
      tooltip("Push from simply standing in foliage. At 0 it closes back over a stationary player.");

      ImGui::SliderFloat("Springback freq", &wake.recoveryFrequency, 0.f, 3.f, "%.2f Hz");
      tooltip("Bounce rate as a branch swings back. 0 relaxes without overshooting.");

      ImGui::SliderFloat("Springback damping", &wake.recoveryDamping, 0.2f, 8.f, "%.2f");

      ImGui::SliderFloat("Springback overshoot", &wake.overshoot, 0.f, 1.f, "%.2f");
      tooltip("How far branches swing back past rest. At 1 they read as attracted to the player.");

      ImGui::SliderFloat("Max push angle", &wake.maxPushAngle, 0.f, 0.3f, "%.3f rad");
      tooltip("Per-bone cap. Wind and wake together are clamped to 0.3 rad regardless.");

      ImGui::SliderFloat("Trunk stiffness", &wake.depthExponent, 1.f, 6.f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
      tooltip("Keeps the push on the tips. Lower values make whole trees lurch.");

      ImGui::SliderFloat("Reference speed", &wake.referenceSpeed, 0.5f, 8.f, "%.2f m/s");
      tooltip("Speed treated as full strength. Walking is ~1.5 m/s, running ~5.");

      ImGui::SeparatorText("Ground cover");

      ImGui::SliderFloat("Ground bend scale", &wake.groundCoverScale, 0.f, 8.f, "%.2f");
      tooltip("Scattered plants pivot on one joint, where a tree spreads the bend over many.");

      ImGui::SliderFloat("Ground reach scale", &wake.groundCoverRadiusScale, 1.f, 4.f, "%.2f x");
      tooltip("Reach for ground cover, relative to the wake radius. Legs sweep wider than a torso.");

      ImGui::SliderFloat("Max patch footprint", &wake.groundCoverMaxFootprint, 0.f, 1.5f, "%.2f");
      tooltip(
          "Footprint radius in model units, before the scatter scale.\n"
          "Wider models are multi-plant patches sharing one origin, and are left alone:\n"
          "rotating one tilts the whole patch instead of parting its blades.");

      ImGui::EndDisabled();
    }

    ImGui::Checkbox("Wind speed overlay", &renderer.m_windSpeedOverlay);
    tooltip("False-color air speed of the wind solver, 0-20 m/s (Simulated wind).");

    ImGui::Separator();
    // The wind solver only runs in Simulated wind mode; its parameters are
    // inert under Random breeze, the audio gust pair is not.
    const bool windSimulated = renderer.m_windMode == ForestDx12::eCustomWind;
    if(!windSimulated)
      ImGui::TextDisabled("Wind simulation settings apply in Simulated wind mode.");
    renderer.m_windDx12.onUIRender(windSimulated);
  }
}

void drawAccelerationStructureSection(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  if(advancedSection(ctx, "Acceleration structure"))
  {
    AccelerationStructures& accel = renderer.accelerationStructures();

    bool useRegularTlas = accel.useRegularTlas();
    // Without PTLAS support (--allowdegraded) the regular TLAS is the only option.
    ImGui::BeginDisabled(!accel.ptlasAvailable());
    if(ImGui::Checkbox("Use regular TLAS (non-partitioned)", &useRegularTlas))
    {
      renderer.m_pushConst.progressiveRenderIndex = 0;
      accel.setUseRegularTlas(useRegularTlas);
    }
    ImGui::EndDisabled();
    tooltip(accel.ptlasAvailable() ? "Use regular TLAS instead of partitioned TLAS.\nWrites instance descriptors directly to a fixed buffer.\n"
                                     "Switching will reallocate buffers on next frame." :
                                     "The partitioned TLAS is not supported by this device or driver.",
            ImGuiHoveredFlags_AllowWhenDisabled);

    bool preferFastTrace = accel.preferFastTrace();
    if(ImGui::Checkbox("Prefer fast trace (TLAS/PTLAS)", &preferFastTrace))
    {
      renderer.m_pushConst.progressiveRenderIndex = 0;
      accel.setPreferFastTrace(preferFastTrace);
    }
    tooltip("When enabled: build for faster ray tracing (PREFER_FAST_TRACE).\nWhen disabled: build for faster build time (PREFER_FAST_BUILD).\nChanging will destroy and rebuild TLAS/PTLAS on next frame.");

    // Read-only PTLAS partition diagnostics live in Stats > Statistics >
    // "Used partitions" rather than being duplicated here.
  }
}

// Acceleration-structure sizes plus the forest and global memory trackers.
// Hosted under the Stats tab so the Acceleration & memory tab stays focused
// on tuning knobs.
void drawAccelerationStatsSection(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  if(!advancedSection(ctx, "Acceleration stats"))
    return;

  AccelerationStructures& accel = renderer.accelerationStructures();
  if(!accel.useRegularTlas())
  {
    ImGui::Text("PTLAS : %.2f MB", accel.stats().ptlasAccelerationStructureSize / (1024.f * 1024.f));
    ImGui::Text("PTLAS scratch: %.2f MB", accel.stats().ptlasBuildScratchSize / (1024.f * 1024.f));
  }
  else
  {
    ImGui::Text("Regular TLAS : %.2f MB", accel.stats().tlasAccelerationStructureSize / (1024.f * 1024.f));
    ImGui::Text("Regular TLAS scratch: %.2f MB", accel.stats().tlasBuildScratchSize / (1024.f * 1024.f));
  }

  ImGui::Separator();
  renderer.m_forestDx12.onUIRender();
  renderer.m_res.memoryTracker.onUIRender();
}

// Thin wrappers over the subsystem-owned onUIRender calls so the
// Advanced search / sectionVisible plumbing has a name to gate on.
// Each onUIRender already opens its own ImGui::CollapsingHeader,
// so we don't add an outer advancedSection() header -- we just bail
// out early when the search filter excludes us.
void drawTerrainStatsSection(UiVariant& ctx)
{
  if(!sectionVisible("Terrain", ctx.advancedSearchBuf))
    return;
  revealSearchTarget("Terrain");
  ctx.renderer.m_terrainDx12.onUIRender();
}

void drawScatteredObjectsSection(UiVariant& ctx)
{
  if(!sectionVisible("Scattered objects", ctx.advancedSearchBuf))
    return;
  revealSearchTarget("Scattered objects");
  ctx.renderer.m_scatteredDx12.onUIRender();
}

void drawLightingExposureToneSection(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  ImGui::SliderFloat("Exposure", &renderer.m_exposure, 0.f, 100.f, "%.2fx");
  ImGui::SliderFloat("Visual adaptation speed", &renderer.m_visualAdaptationSpeed, 0.f, 1.f, "%.3f", ImGuiSliderFlags_Logarithmic);

  ImGui::Separator();
  ImGui::Text("Tone mapping");

  {
    static const char* curveNames[] = {"ACES Filmic", "Reinhard Extended", "Uchimura (GT)"};
    int32_t            curveIdx     = static_cast<int32_t>(renderer.m_tmCurve);
    if(ImGui::Combo("Tone curve", &curveIdx, curveNames, IM_ARRAYSIZE(curveNames)))
      renderer.m_tmCurve = static_cast<uint32_t>(curveIdx);
  }

  if(renderer.m_tmCurve == TM_CURVE_REINHARD)
  {
    ImGui::SliderFloat("White point", &renderer.m_tmWhitePoint, 1.0f, 20.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
    tooltip("Controls how bright a value must be to map to white.\nHigher = more highlight detail preserved.");
  }
  else if(renderer.m_tmCurve == TM_CURVE_UCHIMURA)
  {
    ImGui::SliderFloat("Max brightness", &renderer.m_tmUchiP, 0.5f, 2.0f, "%.2f");
    tooltip("Peak output brightness. Higher values preserve more highlight range.");
    ImGui::SliderFloat("Contrast", &renderer.m_tmUchiA, 0.01f, 5.0f, "%.2f");
    tooltip("Slope of the linear section. Higher = more contrast in mid-tones.");
    ImGui::SliderFloat("Linear start", &renderer.m_tmUchiM, 0.001f, 1.0f, "%.3f");
    tooltip("Where the linear (contrast) section begins.");
    ImGui::SliderFloat("Linear length", &renderer.m_tmUchiL, 0.0f, 0.99f, "%.3f");
    tooltip("Length of the linear section. Longer = more mid-range before shoulder.");
    ImGui::SliderFloat("Black tightness", &renderer.m_tmUchiC, 1.0f, 3.0f, "%.2f");
    tooltip("Shape of the toe (shadow) region. Higher = tighter blacks.");
    ImGui::SliderFloat("Black offset", &renderer.m_tmUchiB, 0.0f, 0.1f, "%.4f");
    tooltip("Lifts the black point (pedestal). 0 = true black.");
  }

  ImGui::SliderFloat("Band contrast (EV)", &renderer.m_tmBandContrast, 0.0f, 1.5f, "%.2f");
  tooltip(
      "Extra output range given to one luminance band, in EV. 0 = off.\n"
      "Aimed at the sky, whose HDR range is too narrow to fill enough\n"
      "8-bit codes. The range is given back just outside the band, so\n"
      "content away from the pivot keeps its level and its contrast.");
  ImGui::SliderFloat("Band pivot", &renderer.m_tmBandPivot, 0.01f, 0.6f, "%.3f", ImGuiSliderFlags_Logarithmic);
  tooltip(
      "Center of the band, as a post-tone-curve display luminance.\n"
      "Content at exactly this luminance keeps its level; the band\n"
      "expands the spread around it.");
  ImGui::SliderFloat("Band width (EV)", &renderer.m_tmBandWidth, 0.05f, 0.5f, "%.3f");
  tooltip(
      "Logistic width. The boosted range is about 4.4x this wide,\n"
      "so set it to the target's own spread divided by 4.4.");

  ImGui::SliderFloat("TM exposure (EV)", &renderer.m_tmExposure, -2.0f, 4.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
  tooltip("Additional exposure applied to the tone curve (in EV stops)");
  ImGui::SliderFloat("Temperature (K)", &renderer.m_tmTemperature, 2000.0f, 12000.0f, "%.0f", ImGuiSliderFlags_AlwaysClamp);
  tooltip(
      "Tints the image toward the color of light at this temperature. About 6600 is neutral\n"
      "(the default 6500 nearly so); lower = warmer, higher = cooler.");
  ImGui::SliderFloat("Tint", &renderer.m_tmTint, -1.0f, 1.0f, "%.3f");
  tooltip("Green-magenta tint correction");
  ImGui::SliderFloat("Saturation", &renderer.m_tmSaturation, 0.0f, 2.0f, "%.2f");
  ImGui::SliderFloat("Vibrance", &renderer.m_tmVibrance, 0.0f, 1.0f, "%.3f");
  tooltip("Boosts saturation of desaturated colors while leaving saturated colors alone");

  ImGui::Text("Shadow / midtone / highlight");
  ImGui::SliderFloat("Shadows", &renderer.m_tmShadows, -0.5f, 0.5f, "%.3f");
  ImGui::SliderFloat("Midtones", &renderer.m_tmMidtones, -0.5f, 0.5f, "%.3f");
  ImGui::SliderFloat("Highlights", &renderer.m_tmHighlights, -0.5f, 0.5f, "%.3f");

  if(ImGui::TreeNode("Split toning"))
  {
    ImGui::SliderFloat("Cool R", &renderer.m_tmCoolR, 0.9f, 1.1f, "%.3f");
    ImGui::SliderFloat("Cool G", &renderer.m_tmCoolG, 0.9f, 1.1f, "%.3f");
    ImGui::SliderFloat("Cool B", &renderer.m_tmCoolB, 0.9f, 1.1f, "%.3f");
    ImGui::SliderFloat("Warm R", &renderer.m_tmWarmR, 0.9f, 1.1f, "%.3f");
    ImGui::SliderFloat("Warm G", &renderer.m_tmWarmG, 0.9f, 1.1f, "%.3f");
    ImGui::SliderFloat("Warm B", &renderer.m_tmWarmB, 0.9f, 1.1f, "%.3f");
    ImGui::SliderFloat("Balance", &renderer.m_tmBalance, -0.5f, 0.5f, "%.3f");
    tooltip("Shifts the split between cool (shadows) and warm (highlights) tones");
    ImGui::TreePop();
  }
}

void drawLightingBloomSection(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  ImGui::Separator();
  ImGui::Text("Bloom");
  ImGui::SliderFloat("Bloom intensity", &renderer.m_bloomIntensity, 0.f, 0.25f, "%.3f");
  tooltip("Bloom strength (0 = off; the default 0.003 is a subtle glow)");
  ImGui::SliderFloat("Bloom threshold", &renderer.m_bloomThreshold, 0.5f, 4.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
  tooltip("Luminance threshold for bloom (typical 1.0-2.5)");
  // Radii below 19.2 px render as 19.2 (fillCompositingShaderData scales by radius / 24, floored at 0.8).
  ImGui::SliderFloat("Bloom radius", &renderer.m_bloomRadius, 20.0f, 64.0f, "%.0f px");
  tooltip("Bloom blur radius in pixels (20-48 for a good burn-out effect)");
  ImGui::SliderFloat("Bloom max luminance", &renderer.m_bloomMaxLuminance, 0.0f, 32.0f, "%.2f");
  tooltip(
      "Most one pixel may contribute to bloom (0 = no limit).\n"
      "Large bright areas still bloom fully because many pixels contribute;\n"
      "this only stops near-point sources such as stars from blooming into\n"
      "blobs. Lower it if stars blob, raise it for stronger highlight burn-out.");
}

void drawLightingLocalAdaptationSection(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  ImGui::Separator();
  ImGui::Text("Local adaptation");
  ImGui::Checkbox("Enable local tonemapping", &renderer.m_localTonemappingEnabled);
  tooltip("Toggle local exposure adaptation in the tonemapper.");
  ImGui::BeginDisabled(!renderer.m_localTonemappingEnabled);
  ImGui::SliderFloat("Local adapt strength", &renderer.m_localAdaptStrength, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
  tooltip(
      "Blend between global (0) and local (1) exposure adaptation.\n"
      "Values around 0.3 give subtle, natural-looking results.");
  ImGui::BeginDisabled(renderer.m_localAdaptStrength <= 0.0f);
  ImGui::SliderFloat("Locality radius", &renderer.m_localAdaptRadiusLog2, LOCAL_EXPOSURE_MIN_RADIUS_LOG2,
                     LOCAL_EXPOSURE_MAX_RADIUS_LOG2, "2^%.1f px");
  tooltip(
      "Exposure-filter radius in log2 full-resolution pixels.\n"
      "8 corresponds to a 256-pixel radius; larger values produce broader transitions.\n"
      "Takes effect once the local adapt strength is above 0.",
      ImGuiHoveredFlags_AllowWhenDisabled);
  ImGui::EndDisabled();
  ImGui::EndDisabled();
}

void drawLightingHdrSection(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  ImGui::Separator();
  ImGui::Text("HDR");
  // Only offer the toggle when the swapchain actually came back HDR. On an SDR
  // swapchain the mode still has a use (HDR video capture), but that is a
  // deliberate choice rather than something to stumble into from here, so it is
  // reachable through the config file instead (and can be turned off here).
  ImGui::BeginDisabled(!renderer.m_hdrDisplay && !renderer.m_hdrCompositing);
  ImGui::Checkbox("HDR compositing", &renderer.m_hdrCompositing);
  ImGui::EndDisabled();
  tooltip(renderer.m_hdrDisplay ? "Enables HDR tone mapping with extended range." :
                                  "The swapchain is SDR, so this would only affect captures, not what\n"
                                  "you see: video is recorded as 10-bit HDR, and saved images keep the\n"
                                  "HDR values unconverted. Set \"hdr\": true in the .nvforest file to\n"
                                  "request an HDR swapchain, or \"hdrCompositing\": true to force the\n"
                                  "mode anyway for capture.",
          ImGuiHoveredFlags_AllowWhenDisabled);
  if(renderer.m_hdrDisplay)
  {
    ImGui::TextColored(uiColor(0.4f, 1.0f, 0.4f), "Display: HDR (scRGB linear)");
  }
  else if(renderer.m_hdrCompositing)
    ImGui::TextColored(uiColor(1.0f, 0.8f, 0.3f), "Display: SDR (highlights clip on-screen)");
  ImGui::BeginDisabled(!renderer.m_hdrCompositing);
  ImGui::SliderFloat("Paper white (nits)", &renderer.m_hdrPaperWhite, app_common::kHdrPaperWhiteMinNits,
                     app_common::kHdrPaperWhiteMaxNits, "%.0f");
  tooltip("SDR reference white brightness. Typical 200 for desktop, 100-150 for dim room.", ImGuiHoveredFlags_AllowWhenDisabled);
  ImGui::SliderFloat("Peak brightness (nits)", &renderer.m_hdrPeakNits, app_common::kHdrPeakMinNits,
                     app_common::kHdrPeakMaxNits, "%.0f");
  tooltip("Display peak brightness. Check your monitor specs (common: 600, 1000, 1600).", ImGuiHoveredFlags_AllowWhenDisabled);
  ImGui::EndDisabled();
}

void drawLightingSkySection(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  ImGui::Separator();
  ImGui::Text("Sky");

  // Sky environment map resolution control
  SkyEnvMap&       sky            = renderer.skyEnvMap();
  constexpr int    kSizeCount     = int(std::size(app_common::kSkyEnvMapSizes));
  int32_t          currentResIdx  = 2;  // 2048x1024, the default
  const glm::uvec2 currentSkySize = sky.size();
  for(int32_t i = 0; i < kSizeCount; i++)
  {
    if(currentSkySize == app_common::kSkyEnvMapSizes[i])
    {
      currentResIdx = i;
      break;
    }
  }

  if(ImGui::Combo("Sky env-map resolution", &currentResIdx, app_common::kSkyEnvMapSizeLabels, kSizeCount))
  {
    // Same path as a config-driven size change: the image and its heap slot
    // are reallocated, the bake pipeline is resolution-independent.
    if(!sky.resize(renderer.m_res, app_common::kSkyEnvMapSizes[currentResIdx]))
      LOGE("Failed to re-init sky environment map at new resolution\n");
    sky.markDirty();
    renderer.populateRtBindings();
  }
  tooltip("Resolution of the pre-computed sky environment map (re-baked on change)\nHigher = better quality but more memory");
}

void drawLightingLightsSection(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  ImGui::Separator();
  ImGui::Text("Lights");

  // Light type proportions
  ImGui::Text("Light type mix:");
  bool proportionsChanged = false;
  proportionsChanged |= ImGui::SliderFloat("Torches", &renderer.settings().torchProportion, 0.0f, 1.0f, "%.2f");
  tooltip("Fire-colored lights on flat ground (trails/roads)");

  proportionsChanged |= ImGui::SliderFloat("Magic stones", &renderer.settings().magicStoneProportion, 0.0f, 1.0f, "%.2f");
  tooltip("Glowing colored stones on the floor");

  proportionsChanged |= ImGui::SliderFloat("Fireflies", &renderer.settings().fireflyProportion, 0.0f, 1.0f, "%.2f");
  tooltip("Flying lights");

  // The proportions are a probability mass over {torch, magicStone, firefly}:
  // an edit renormalizes them so the sliders show the mix the generator uses.
  float sum = renderer.settings().torchProportion + renderer.settings().magicStoneProportion + renderer.settings().fireflyProportion;
  if(proportionsChanged && sum > 0.001f)
  {
    renderer.settings().torchProportion /= sum;
    renderer.settings().magicStoneProportion /= sum;
    renderer.settings().fireflyProportion /= sum;
  }

  // Per-light-type parameters
  ImGui::Separator();
  ImGui::Text("Torch parameters:");
  bool torchChanged = false;
  torchChanged |= ImGui::SliderFloat("Torch height (m)", &renderer.settings().torchHeight, 0.5f, 5.0f, "%.2f");
  torchChanged |= ImGui::SliderFloat("Torch size (m)", &renderer.settings().torchSize, 0.1f, 2.0f, "%.2f");
  torchChanged |= ImGui::ColorEdit3("Torch cool color", &renderer.settings().torchColorCool.x,
                                    ImGuiColorEditFlags_HDR | ImGuiColorEditFlags_Float);
  torchChanged |= ImGui::ColorEdit3("Torch hot color", &renderer.settings().torchColorHot.x,
                                    ImGuiColorEditFlags_HDR | ImGuiColorEditFlags_Float);
  ImGui::Checkbox("Torch bobbing", &renderer.settings().torchBobbing);
  tooltip("Soft vertical bobbing animation for torches");
  ImGui::BeginDisabled(!renderer.settings().torchBobbing);
  ImGui::SliderFloat("Bobbing amplitude (m)", &renderer.settings().torchBobbingAmplitude, 0.01f, 0.5f, "%.2f");
  ImGui::SliderFloat("Bobbing speed", &renderer.settings().torchBobbingSpeed, 0.5f, 8.0f, "%.1f rad/s");
  ImGui::EndDisabled();

  ImGui::Separator();
  ImGui::Text("Magic stone parameters:");
  bool stoneChanged = false;
  stoneChanged |= ImGui::SliderFloat("Stone size (m)", &renderer.settings().magicStoneSize, 0.1f, 2.0f, "%.2f");
  stoneChanged |= ImGui::ColorEdit3("Stone color 1", &renderer.settings().magicStoneColor1.x,
                                    ImGuiColorEditFlags_HDR | ImGuiColorEditFlags_Float);
  stoneChanged |= ImGui::ColorEdit3("Stone color 2", &renderer.settings().magicStoneColor2.x,
                                    ImGuiColorEditFlags_HDR | ImGuiColorEditFlags_Float);
  stoneChanged |= ImGui::ColorEdit3("Stone color 3", &renderer.settings().magicStoneColor3.x,
                                    ImGuiColorEditFlags_HDR | ImGuiColorEditFlags_Float);

  ImGui::Separator();
  ImGui::Text("Firefly parameters:");
  bool fireflyChanged = false;
  fireflyChanged |= ImGui::SliderFloat("Firefly size (m)", &renderer.settings().fireflySize, 0.05f, 0.5f, "%.2f");
  fireflyChanged |= ImGui::SliderFloat("Firefly speed (relative)", &renderer.settings().fireflySpeedKmh, 0.5f, 10.0f, "%.1f");
  fireflyChanged |= ImGui::ColorEdit3("Firefly color", &renderer.settings().fireflyColor.x,
                                      ImGuiColorEditFlags_HDR | ImGuiColorEditFlags_Float);

  // regenerateLights() drains the device, so apply once the widget (slider or
  // color picker) is released rather than on every drag frame.
  static bool s_lightsDirty = false;
  s_lightsDirty |= proportionsChanged || torchChanged || stoneChanged || fireflyChanged;
  if(s_lightsDirty && !ImGui::IsAnyItemActive())
  {
    s_lightsDirty = false;
    renderer.regenerateLights();
    renderer.populateRtBindings();
  }

  ImGui::Separator();
  ImGui::Checkbox("Show light geometry", &renderer.m_showLightGeometry);
  tooltip("Render sphere geometry at light positions");

  int32_t shadowRayBudget = static_cast<int32_t>(renderer.settings().shadowRayBudget);
  if(ImGui::SliderInt("Shadow ray budget", &shadowRayBudget, int32_t(app_common::kShadowRayBudgetMin),
                      int32_t(app_common::kShadowRayBudgetMax), "%d rays", ImGuiSliderFlags_AlwaysClamp))
  {
    renderer.settings().shadowRayBudget = static_cast<uint32_t>(shadowRayBudget);
  }
  tooltip(
      "Shadow rays per primary hit; bounces get half of it, minimum one.\n"
      "Recommended: 3+ for smooth cell boundaries");

  ImGui::SliderFloat("GI distance cutoff", &renderer.settings().giDistanceCutoff,
                     app_common::kGiDistanceCutoffMinMeters, app_common::kGiDistanceCutoffMaxMeters, "%.0f m");
  tooltip(
      "Past this distance a primary hit is shaded with direct light and\n"
      "ambient only -- no bounces, whatever Max depth says. Raising it is\n"
      "what makes distant geometry stop looking flat, at the cost of paths\n"
      "over the whole visible range. 0 removes the cutoff.");

  ImGui::SliderFloat("Firefly clamp", &renderer.settings().fireflyClampLuminance, 1.0f, 50.0f, "%.1f");
  tooltip(
      "Upper bound on path throughput luminance. Low values kill single-pixel\n"
      "fireflies but also cut real energy out of bright specular paths, which\n"
      "reads as an overall dimming. Raise it if highlights look clipped.");

  ImGui::Separator();
  ImGui::Text("Night sky");
  ImGui::SliderFloat("Star brightness", &renderer.settings().starBrightness, 0.0f, 1.0f, "%.3f");
  tooltip(
      "Brightness of the stars and Milky Way in the night sky. Generated per\n"
      "ray by the primary miss shader, so they twinkle, but they do not appear\n"
      "in reflections and contribute no indirect light. Only visible with the\n"
      "sun below the horizon.");

  ImGui::Separator();
  ImGui::Text("Dynamic lights (spells)");
  ImGui::Text("Spell lights (incl. explosion fragments): %zu / %u", renderer.m_animatedLights.size(), renderer.kMaxDynamicLights);
  tooltip("Casting is refused while every slot is taken.");

  // Spell parameters
  ImGui::SliderFloat("Spell intensity", &renderer.settings().spellIntensity, 1.0f, 100000.0f, "%.0f", ImGuiSliderFlags_Logarithmic);
  tooltip("Brightness of spell lights");

  ImGui::ColorEdit3("Spell color", &renderer.settings().spellColor.x, ImGuiColorEditFlags_HDR | ImGuiColorEditFlags_Float);

  ImGui::SliderFloat("Spell speed", &renderer.settings().spellSpeed, 50.0f, 500.0f, "%.0f m/s");
  tooltip("Speed at which fireballs travel");

  ImGui::SliderFloat("Spell duration", &renderer.settings().spellDuration, 1.0f, 60.0f, "%.0f s");
  tooltip("How long fireballs remain active before fading");

  if(ImGui::Button("Cast spell [F]", ImVec2(150, 0)))
  {
    renderer.castSpell();
  }
  tooltip("Cast a fireball from the camera, or from the aircraft in Aircraft mode (or press F key)");

  ImGui::SameLine();
  if(ImGui::Button("Place torch [T]"))
  {
    renderer.placeTorchAtPlayer();
  }
  tooltip("Place a torch at the player's position (up to 32; the oldest is replaced)");

  ImGui::SameLine();
  if(ImGui::Button("Clear all spells"))
  {
    renderer.m_animatedLights.clear();
    renderer.updateFlashlight();
  }
}

void drawLightingSection(UiVariant& ctx)
{
  if(advancedSection(ctx, "Lighting"))
  {
    drawLightingExposureToneSection(ctx);
    drawLightingBloomSection(ctx);
    drawLightingLocalAdaptationSection(ctx);
    drawLightingHdrSection(ctx);
    drawLightingSkySection(ctx);
    drawLightingLightsSection(ctx);
  }
}

// ImGui's scalar sliders take their bounds by pointer; this takes them by value
// so the ground-movement tuning block below can spell its ranges inline.
bool sliderDouble(const char* label, double& value, double min, double max, const char* format)
{
  return ImGui::SliderScalar(label, ImGuiDataType_Double, &value, &min, &max, format);
}

void drawDebugSection(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  if(advancedSection(ctx, "Debug"))
  {
    // The readback buffer is host-visible and persistently mapped at
    // init time, so reading it here is a plain pointer cast -- no
    // map/unmap dance per frame.
    if(renderer.m_readbackHost.mapping == nullptr)
    {
      ImGui::TextDisabled("Readback buffer not mapped");
      return;
    }
    const render_shaderio::TerrainShaderOutput& readback =
        *(const render_shaderio::TerrainShaderOutput*)renderer.m_readbackHost.mapping;
    ImGui::Text("Terrain hit: %.3f, %.3f, %.3f", readback.hitPosition.x, readback.hitPosition.y, readback.hitPosition.z);

    // Walk-mode ground bookkeeping. `clearance` is the number to watch: while
    // grounded it should read Player::config.standHeight. If it does and the
    // eye still looks low, the eye height is not what is wrong.
    // `probe bias` is how far the tessellated surface sits above the smooth
    // heightmap here (terrain_coarse_lod writes it, Player::setGroundProbe
    // folds it in); 0.00 with a walk-mode camera means the probe is not
    // landing.
    const Player::GroundDebug ground = ctx.input.player.getGroundDebug();
    ImGui::Text("eye y      = %8.3f", ground.eyeY);
    ImGui::Text("heightmap  = %8.3f", ground.heightmapY);
    ImGui::Text("probe bias = %8.3f", ground.probeBias);
    ImGui::Text("ground y   = %8.3f", ground.groundY);
    ImGui::Text("clearance  = %8.3f  (stand %.2f)", ground.clearance, ctx.input.player.config.standHeight);
    ImGui::Text("hit below eye = %8.3f", ground.eyeY - readback.hitPosition.y);
    ImGui::Text("gait offset y = %8.3f  (lag %6.3f, grade %6.2f rise/run)", ground.gaitOffsetY, ground.gaitStepLag,
                ground.gaitGroundSlope);
    ImGui::Text("walk speed = %8.3f m/s", ground.walkSpeed);
    ImGui::Text("support y  = %8.3f  (probe grid %s)", ground.supportY, ground.probeGridValid ? "live" : "off");
    ImGui::Text("blocked by = %8.3f m rise%s", ground.blockedRise, ground.blockedSlide ? "  (slide refused too)" : "");
    ImGui::Text("landing dip = %8.3f m", ground.landingDip);

    // Live tuning for the ground-movement feel knobs. These are the ones that
    // want to be judged by walking around rather than by reasoning, and every
    // rebuild to try a number costs an app restart.
    if(ImGui::TreeNode("Ground movement tuning"))
    {
      Player::Config& cfg = ctx.input.player.config;
      sliderDouble("Player radius", cfg.playerRadius, 0.0, 1.0, "%.2f m");
      tooltip("Body radius: the standoff from tree trunks and from props.", ImGuiHoveredFlags_ForTooltip);
      if(sliderDouble("Trunk radius scale", cfg.trunkRadiusScale, 0.0, 2.0, "%.2fx"))
        ctx.input.player.invalidateTrunkCache();
      tooltip("Scales the trunk collision radius estimated from each tree's bounding box (which tends to overestimate it).",
              ImGuiHoveredFlags_ForTooltip);
      sliderDouble("Step up", cfg.stepUpHeight, 0.0, 1.0, "%.2f m");
      tooltip("Rise walked up without reacting. Above this a surface is an obstacle.", ImGuiHoveredFlags_ForTooltip);
      sliderDouble("Climb on contact", cfg.climbAutoHeight, 0.0, 2.0, "%.2f m");
      sliderDouble("Climb with jump", cfg.climbMaxHeight, 0.0, 3.0, "%.2f m");
      sliderDouble("Walk pace", cfg.walkPaceSpeed, 0.0, 10.0, "%.1f m/s");
      sliderDouble("Run pace", cfg.runSpeed, 0.0, 10.0, "%.1f m/s");
      ImGui::SeparatorText("Landing impact");
      sliderDouble("Min drop", cfg.landingMinDrop, 0.0, 3.0, "%.2f m");
      tooltip("Below this a drop is a step and gets no reaction at all.", ImGuiHoveredFlags_ForTooltip);
      sliderDouble("Dip per meter", cfg.landingDipPerMeter, 0.0, 1.0, "%.3f m/m");
      sliderDouble("Dip max", cfg.landingDipMax, 0.0, 1.0, "%.2f m");
      sliderDouble("Recover time", cfg.landingRecoverTime, 0.0, 1.0, "%.2f s");
      tooltip("Spring time constant; the landing settles in roughly 4x this.", ImGuiHoveredFlags_ForTooltip);
      sliderDouble("Head tilt from", cfg.landingTiltDrop, 0.0, 20.0, "%.1f m");
      sliderDouble("Head tilt ramp", cfg.landingTiltRampDrop, 0.0, 20.0, "%.1f m");
      tooltip("Meters beyond the threshold over which the tilt reaches full strength.", ImGuiHoveredFlags_ForTooltip);
      sliderDouble("Head tilt max", cfg.landingTiltMaxDegrees, 0.0, 40.0, "%.1f deg");
      sliderDouble("Hip pivot (of height)", cfg.landingHipPivotFraction, 0.0, 1.0, "%.2f");
      tooltip(
          "Eye-to-hip distance as a fraction of player height. This is the radius of the\n"
          "arc the head swings through, so it sets how much the view moves FORWARD as the\n"
          "body folds. 0 pivots about the eye, which reads as the head coming loose.",
          ImGuiHoveredFlags_ForTooltip);
      ImGui::TreePop();
    }
    ImGui::Text("climb      = %s  (ledge %5.2f m)",
                ground.climbing ? "MANTLING" : (ground.climbCandidateRise > 0.0 ? "ready" : "-"), ground.climbCandidateRise);
  }

#ifdef DXFOREST_DEBUG_SHADER_VALUES
  if(advancedSection(ctx, "Debug shader values"))
  {
    if(renderer.m_readbackHost.mapping == nullptr)
    {
      ImGui::TextDisabled("Readback buffer not mapped");
      return;
    }
    const render_shaderio::TerrainShaderOutput& readback =
        *static_cast<const render_shaderio::TerrainShaderOutput*>(renderer.m_readbackHost.mapping);
    ImGui::Text("Debug = %f, %f, %f, %f", readback.debug.x, readback.debug.y, readback.debug.z, readback.debug.w);
    ImGui::Text(" debugI :  %10d", readback.debugI);
    ImGui::Text(" debugUI:  %10u", readback.debugUI);
    ImGui::Text(" debugU64:  0x%" PRIX64, readback.debugU64);
    ImGui::Text(" debugF :  %f", readback.debugF);
    static bool debugFloat = false;
    static bool debugHex   = false;
    static bool debugAll   = false;
    ImGui::Checkbox(" as float", &debugFloat);
    ImGui::SameLine();
    ImGui::Checkbox("hex", &debugHex);
    ImGui::SameLine();
    ImGui::Checkbox("all", &debugAll);
    uint32_t count = debugAll ? 64 : 32;

    if(ImGui::BeginTable("##Debug", 4, ImGuiTableFlags_BordersOuter))
    {
      ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, 32);
      ImGui::TableSetupColumn("A", ImGuiTableColumnFlags_WidthStretch);
      ImGui::TableSetupColumn("B", ImGuiTableColumnFlags_WidthStretch);
      ImGui::TableSetupColumn("C", ImGuiTableColumnFlags_WidthStretch);
      ImGui::TableHeadersRow();
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      for(uint32_t i = 0; i < count; i++)
      {
        ImGui::Text("%2d", i);
        if(debugFloat)
        {
          ImGui::TableNextColumn();
          ImGui::Text("%f", std::bit_cast<float>(readback.debugA[i]));
          ImGui::TableNextColumn();
          ImGui::Text("%f", std::bit_cast<float>(readback.debugB[i]));
          ImGui::TableNextColumn();
          ImGui::Text("%f", std::bit_cast<float>(readback.debugC[i]));
        }
        else if(debugHex)
        {
          ImGui::TableNextColumn();
          ImGui::Text("%X", readback.debugA[i]);
          ImGui::TableNextColumn();
          ImGui::Text("%X", readback.debugB[i]);
          ImGui::TableNextColumn();
          ImGui::Text("%X", readback.debugC[i]);
        }
        else
        {
          ImGui::TableNextColumn();
          ImGui::Text("%d", readback.debugA[i]);
          ImGui::TableNextColumn();
          ImGui::Text("%d", readback.debugB[i]);
          ImGui::TableNextColumn();
          ImGui::Text("%d", readback.debugC[i]);
        }

        ImGui::TableNextRow();
        ImGui::TableNextColumn();
      }

      ImGui::EndTable();
    }
  }
#endif  // DXFOREST_DEBUG_SHADER_VALUES
}

void drawGamepadSection(UiVariant& ctx)
{
  InputSystem& input = ctx.input;

  if(advancedSection(ctx, "Gamepad"))
  {
    // The settings are drawn whether or not a pad is plugged in -- disabled
    // without one -- so they can be read and are not mistaken for having
    // vanished. The live readouts below only make sense with a pad.
    const bool padConnected = input.gamepad.isConnected();
    ImGui::BeginDisabled(!padConnected);
    ImGui::Text("Sensitivity");

    ImGui::SliderFloat("Look sensitivity", &input.gamepad.config.lookSensitivity, 0.5f, 5.0f, "%.1f");
    tooltip(
        "Right stick rotation speed. In Aircraft mode (except Detached free) it scales the\n"
        "right stick's thrust command; above 1 it reaches full thrust before full deflection.",
        ImGuiHoveredFlags_AllowWhenDisabled);

    ImGui::SliderFloat("Move sensitivity", &input.gamepad.config.moveSensitivity, 0.2f, 3.0f, "%.1f");
    tooltip("Left stick movement speed", ImGuiHoveredFlags_AllowWhenDisabled);

    ImGui::SliderFloat("Dead zone", &input.gamepad.config.deadZone, GamepadController::kDeadZoneMin,
                       GamepadController::kDeadZoneMax, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    tooltip("Ignore stick movements below this threshold", ImGuiHoveredFlags_AllowWhenDisabled);

    ImGui::SliderFloat("Response curve", &input.gamepad.config.responseExponent, 1.0f, 3.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
    tooltip("Higher = more precision near center", ImGuiHoveredFlags_AllowWhenDisabled);

    ImGui::Separator();
    ImGui::Text("Speed control (trigger travel)");

    ImGui::SliderFloat("Delta threshold", &input.gamepad.config.triggerDeltaThreshold, 0.01f, 0.1f, "%.2f");
    tooltip("Minimum trigger movement to register (filters noise)", ImGuiHoveredFlags_AllowWhenDisabled);

    ImGui::SliderFloat("Speed per travel", &input.gamepad.config.speedChangePerTravel, 1.0f, 20.0f, "%.1f");
    tooltip(
        "Full trigger travel adds this to the aircraft's speed multiplier; in Fly mode and\n"
        "the detached free camera it scales the camera speed",
        ImGuiHoveredFlags_AllowWhenDisabled);

    ImGui::Checkbox("Invert pitch", &input.gamepad.config.invertPitch);
    tooltip(
        "Right-stick look in Fly, Walk and the detached free camera: unchecked, pushing up looks up\n"
        "(like dragging the mouse up); checked inverts it. Flying the aircraft keeps its own stick axes.",
        ImGuiHoveredFlags_AllowWhenDisabled);
    ImGui::EndDisabled();

    ImGui::Separator();
    if(padConnected)
    {
      const char* name = input.gamepad.getName();
      ImGui::TextColored(uiColor(0.2f, 0.8f, 0.2f), "Connected: %s", name ? name : "Unknown");

      ImGui::Separator();
      ImGui::Text("Current state");
      ImGui::Text("Camera speed: %.3f m/s", g_cameraManip->getSpeed());

      // Visual stick display
      glm::vec2 leftStick  = input.gamepad.getLeftStick();
      glm::vec2 rightStick = input.gamepad.getRightStick();

      ImGui::Text("Left stick:  X=%.2f  Y=%.2f", leftStick.x, leftStick.y);
      ImGui::Text("Right stick: X=%.2f  Y=%.2f", rightStick.x, rightStick.y);

      // Show trigger position and delta
      float lt      = input.gamepad.getLeftTrigger();
      float rt      = input.gamepad.getRightTrigger();
      float ltDelta = input.gamepad.getLeftTriggerDelta();
      float rtDelta = input.gamepad.getRightTriggerDelta();

      ImGui::Text("LT: %.2f", lt);
      ImGui::SameLine();
      ImGui::ProgressBar(lt, ImVec2(60, 0), "");
      ImGui::SameLine();
      if(ltDelta != 0.0f)
        ImGui::TextColored(ltDelta > 0 ? uiColor(0.8f, 0.3f, 0.3f) : uiColor(0.5f, 0.5f, 0.5f), " %+.2f", ltDelta);
      else
        ImGui::Text("      ");

      ImGui::Text("RT: %.2f", rt);
      ImGui::SameLine();
      ImGui::ProgressBar(rt, ImVec2(60, 0), "");
      ImGui::SameLine();
      if(rtDelta != 0.0f)
        ImGui::TextColored(rtDelta > 0 ? uiColor(0.2f, 0.8f, 0.2f) : uiColor(0.5f, 0.5f, 0.5f), " %+.2f", rtDelta);
      else
        ImGui::Text("      ");

      ImGui::Separator();

      ImGui::Text("%s mode", app_common::kPlayerModeNames[static_cast<int32_t>(input.player.getMode())]);
      if(input.player.isWalkMode())
      {
        if(input.player.isGrounded())
          ImGui::TextColored(uiColor(0.5f, 1.0f, 0.5f), "Grounded");
        else
          ImGui::TextColored(uiColor(1.0f, 0.7f, 0.3f), "In air (%.1f m/s)", input.player.getVerticalSpeed());
      }
      ImGui::Text("LB: %s  RB: %s", input.gamepad.isButtonHeld(GLFW_GAMEPAD_BUTTON_LEFT_BUMPER) ? "HELD" : "-",
                  input.gamepad.isButtonHeld(GLFW_GAMEPAD_BUTTON_RIGHT_BUMPER) ? "HELD" : "-");

      // The mapping itself is listed once, in the key-bindings overlay, which
      // switches to the pad layout for the current mode while a pad is in use.
      ImGui::Separator();
      ImGui::TextDisabled("Button mapping: key-bindings overlay (H) while the pad is in use.");
    }
    else
    {
      ImGui::TextColored(uiColor(0.8f, 0.3f, 0.3f), "No gamepad connected");
      ImGui::Text("Connect an Xbox/PlayStation/Switch controller; the settings above apply once one is.");
    }
  }
}

// =========================================================================
// Section helpers, file-local.  The Quick controls panel (app_ui_basic.cpp)
// reaches only the subset exported in `namespace app_ui::sections` further
// down.
// =========================================================================

void drawSaveParametersSection(UiVariant& ctx)
{
  ForestElement&      element  = *ctx.element;
  Renderer&           renderer = ctx.renderer;
  dxapp::Application* app      = ctx.app;

  static app_ui::AsyncSaveFileDialog s_paramDialog;

  ImGui::BeginDisabled(s_paramDialog.isOpen());
  if(ImGui::Button("Save parameters as..."))
  {
    // Opens next to the loaded config: relative scene paths kept from it resolve there. The
    // "_saved" suffix sorts after the original, so a bundled assets folder still starts on it.
    std::filesystem::path initialFile;
    if(renderer.m_config)
    {
      const std::filesystem::path& loaded = renderer.m_config->filePath();
      const std::wstring name = loaded.empty() ? L"parameters.nvforest" : loaded.stem().wstring() + L"_saved.nvforest";
      initialFile             = renderer.m_config->basePath() / name;
    }
    s_paramDialog.open(app->getWindowHandle(), "Save parameters", appconfig::kForestConfigSaveFilter, initialFile);
  }
  ImGui::EndDisabled();
  {
    std::filesystem::path paramPath;
    if(s_paramDialog.takeResult(paramPath) && !paramPath.empty())
    {
      try
      {
        if(paramPath.extension() != appconfig::kForestConfigExtension)
          paramPath.replace_extension(appconfig::kForestConfigExtension);
        if(!renderer.m_config)
          element.showFileStatus("Could not save parameters", paramPath, true, "No configuration is available to save.");
        else if(renderer.m_config->saveAllParameters(element, paramPath))
          element.showFileStatus("Parameters saved", paramPath);
        else
          element.showFileStatus("Could not save parameters", paramPath, true, "Check the destination folder and available disk space.");
      }
      catch(const std::exception& e)
      {
        element.showFileStatus("Could not save parameters", paramPath, true, e.what());
      }
    }
  }
  tooltip("Save the current .nvforest settings to a file\nthat can be loaded with --forest");
}

void drawVideoCaptureSection(UiVariant& ctx)
{
  VideoCaptureSystem& videoCaptureSystem = ctx.videoCaptureSystem;
  dxapp::Application* app                = ctx.app;

  // Encoder settings are read when a capture starts; lock them while one runs so
  // a change is not mistaken for a live adjustment.
  const bool capturing = videoCaptureSystem.capture.isActive();
  ImGui::BeginDisabled(capturing);
  static const char* codecNames[] = {"H.264", "H.265 (HEVC)"};
  ImGui::Combo("Codec", &videoCaptureSystem.codecIndex, codecNames, IM_ARRAYSIZE(codecNames));
  tooltip("With HDR compositing on, the capture is always 10-bit H.265.");
  if(ImGui::InputInt("Capture FPS", &videoCaptureSystem.fps))
    videoCaptureSystem.fps = std::clamp(videoCaptureSystem.fps, app_common::kVideoCaptureFpsMin, app_common::kVideoCaptureFpsMax);
  tooltip(
      "Recording advances the animation by 1/FPS per rendered frame, so the\n"
      "video plays at real speed even when rendering is slower.\n"
      "During --play playback, each recorded frame becomes one video frame.");
  if(ImGui::SliderFloat("Bitrate (Mbps)", &videoCaptureSystem.bitrateMbps, 0.f, VideoCaptureSystem::kMaxBitrateMbps,
                        videoCaptureSystem.bitrateMbps <= 0.f ? "Auto" : "%.1f"))
    videoCaptureSystem.bitrateMbps = VideoCaptureSystem::clampBitrateMbps(videoCaptureSystem.bitrateMbps);
  tooltip(std::format("0 = auto (resolution-dependent). The encoder takes {:.0f} to {:.0f} Mbps.",
                      VideoCaptureSystem::kMinBitrateMbps, VideoCaptureSystem::kMaxBitrateMbps));
  ImGui::EndDisabled();
  if(capturing)
    ImGui::TextDisabled("Encoder settings apply to the next capture.");

  if(!videoCaptureSystem.capture.isActive())
  {
    static app_ui::AsyncSaveFileDialog s_videoDialog;

    ImGui::BeginDisabled(s_videoDialog.isOpen());
    if(ImGui::Button("Start video capture"))
    {
      std::filesystem::path defaultName = makeTimestampedFile("forest_", ".mp4").filename();
      std::filesystem::path defaultPath = app_ui::lastVideoCaptureDir.empty() ? makeTimestampedFile("forest_", ".mp4") :
                                                                                (app_ui::lastVideoCaptureDir / defaultName);
      s_videoDialog.open(app->getWindowHandle(), "Save video", "MP4|*.mp4", defaultPath);
    }
    ImGui::EndDisabled();
    {
      std::filesystem::path capturePath;
      if(s_videoDialog.takeResult(capturePath) && !capturePath.empty())
      {
        if(capturePath.extension() != ".mp4")
          capturePath.replace_extension(".mp4");
        app_ui::lastVideoCaptureDir    = capturePath.parent_path();
        app_ui::lastVideoCaptureDirStr = nvutils::utf8FromPath(app_ui::lastVideoCaptureDir);
        startVideoCaptureTo(*ctx.element, capturePath);
      }
    }
    tooltip(
        "Captures the rendered image: the DLSS output when DLSS upscales, otherwise the render resolution\n"
        "(the forced final resolution when set, reduced by linear upscaling).");
  }
  else
  {
    if(ImGui::Button("Stop video capture"))
    {
      stopVideoCapture(ctx);
      return;
    }
    ImGui::SameLine();
    // Shows the running capture's own settings: "Reset to startup values" can
    // change the panel values mid-capture.
    const VideoCapture& capture    = videoCaptureSystem.capture;
    const char*         codecLabel = capture.codec() == VideoCodec::eH265 ? "H.265" : "H.264";
    const char*         hdrLabel   = capture.hdr() ? " HDR" : "";
    if(capture.bitrateMbps() > 0.f)
      ImGui::Text("Recording %ux%u @ %d FPS, %s%s, %.1f Mbps", videoCaptureSystem.captureSize.x,
                  videoCaptureSystem.captureSize.y, videoCaptureSystem.capture.fps(), codecLabel, hdrLabel,
                  capture.bitrateMbps());
    else
      ImGui::Text("Recording %ux%u @ %d FPS, %s%s, auto bitrate", videoCaptureSystem.captureSize.x,
                  videoCaptureSystem.captureSize.y, videoCaptureSystem.capture.fps(), codecLabel, hdrLabel);
  }
  if(videoCaptureSystem.capture.isActive())
  {
    const std::string path = nvutils::utf8FromPath(videoCaptureSystem.capture.outputPath());
    ImGui::TextWrapped("Output: %s", path.c_str());
    if(ImGui::Button("Copy video path"))
      ImGui::SetClipboardText(path.c_str());
  }
}

void drawPlayerModeSection(UiVariant& ctx)
{
  Renderer&    renderer = ctx.renderer;
  InputSystem& input    = ctx.input;

  int32_t playerMode = static_cast<int32_t>(input.player.getMode());
  ImGui::Text("Player mode:");
  for(int32_t i = 0; i < IM_ARRAYSIZE(app_common::kPlayerModeNames); ++i)
  {
    ImGui::SameLine();
    if(ImGui::RadioButton(app_common::kPlayerModeNames[i], &playerMode, i))
      input.player.setMode(static_cast<PlayerMode>(i));
  }

  float cameraInertia = float(input.player.getCameraInertia() * 100.0);
  if(ImGui::SliderFloat("Camera inertia (%)", &cameraInertia, 0.0f, 100.0f, "%.0f%%"))
    input.player.setCameraInertia(cameraInertia / 100.0);
  tooltip("0% = no inertia, 100% = full inertia");

  // Navigation clamps. They live in Player, not in the gamepad layer, so they
  // apply to every input device.
  bool preventBelowGround = input.player.getPreventBelowGround();
  if(ImGui::Checkbox("Prevent below ground", &preventBelowGround))
    input.player.setPreventBelowGround(preventBelowGround);
  tooltip("Keep the fly camera at least the walk crouch height above the terrain and the water.");

  bool restrictToTerrainBounds = input.player.getRestrictToTerrainBounds();
  if(ImGui::Checkbox("Restrict to terrain bounds", &restrictToTerrainBounds))
    input.player.setRestrictToTerrainBounds(restrictToTerrainBounds);
  tooltip(
      "Keep Fly and Walk inside the terrain footprint. Off lets the camera\n"
      "leave the map, where the height lookup saturates at the border, so\n"
      "the ground reads as the edge height and the forest stops.\n"
      "Also settable at startup with --nocamerabounds.");

  // Walk-mode avatar. Eye height is not gated on the mode (Fly keeps the crouch
  // animation current for the next Walk entry); collision genuinely only
  // exists in Walk, so its checkbox is disabled outside it rather than hidden --
  // hiding it would read as the setting having vanished.
  ImGui::TextDisabled("Player height and the collision switches: live tuning, not saved by Save parameters, not restored by Reset.");
  float standHeight = float(input.player.config.standHeight);
  // Not below the crouch height, which the crouch animation eases down to.
  if(ImGui::SliderFloat("Player height (m)", &standHeight, float(input.player.config.crouchHeight), 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp))
    input.player.config.standHeight = standHeight;
  tooltip(
      "Eye height above the feet. Eases to the new value rather than snapping,\n"
      "because it shares the crouch animation path.");

  ImGui::BeginDisabled(!input.player.isWalkMode());
  ImGui::Checkbox("Collision & climbing", &renderer.playerProbe().enabled);
  ImGui::EndDisabled();
  tooltip(std::format("Walk mode collides with terrain, solid props and tree trunks; foliage stays passable.\n"
                      "Climb obstacles up to {:.1f} m on contact or {:.1f} m with a jump.\n"
                      "Shift toggles walking / running at {:.1f} / {:.1f} m/s.\n"
                      "Uses one {}-ray dispatch per frame, only in Walk mode.",
                      input.player.config.climbAutoHeight, input.player.config.climbMaxHeight,
                      input.player.config.walkPaceSpeed, input.player.config.runSpeed, PLAYER_PROBE_CELLS),
          ImGuiHoveredFlags_AllowWhenDisabled);

  if(input.player.isWalkMode() && renderer.playerProbe().enabled)
  {
    ImGui::SameLine();
    if(input.player.isClimbing())
      ImGui::TextDisabled("(climbing)");
    else if(input.player.isRunning())
      ImGui::TextDisabled("(running, %.1f m/s -- Shift to walk)", input.player.config.runSpeed);
    else
      ImGui::TextDisabled("(walking, %.1f m/s -- Shift to run)", input.player.config.walkPaceSpeed);
  }

  // Aircraft settings stay visible outside Aircraft mode, disabled, for the
  // same reason as the walk-mode collision switch above.
  const bool inAircraft = input.player.isAircraftMode();
  Aircraft&  ac         = input.player.getAircraft();
  if(!inAircraft)
    ImGui::TextDisabled("Aircraft settings apply in Aircraft mode.");
  ImGui::BeginDisabled(!inAircraft);
  {
    // Aircraft collision includes tree canopies; walking only collides with their trunks.
    ImGui::Checkbox("Aircraft collision", &renderer.aircraftProbe().enabled);
    tooltip(std::format("Blocks the flown aircraft against terrain, props and trees (canopy included),\n"
                        "using the model's own bounding box as the hull -- so it works for whatever\n"
                        "glTF is loaded. Slides along what it touches rather than stopping dead.\n"
                        "Grass and leaf-card scatter are ignored, so it can still set down in a meadow.\n"
                        "Costs one {}-direction dispatch (two ray queries per direction) per frame,\n"
                        "and only in aircraft mode.",
                        AIRCRAFT_PROBE_RAYS),
            ImGuiHoveredFlags_AllowWhenDisabled);
    if(inAircraft && renderer.aircraftProbe().enabled && ac.getContactCount() > 0)
    {
      ImGui::SameLine();
      if(ac.isHullBuried())
        ImGui::TextDisabled("(buried, escaping)");
      else
        ImGui::TextDisabled("(%u contacts)", ac.getContactCount());
    }

    if(inAircraft)
    {
      ImGui::Text("Altitude: %.1f m (AGL: %.1f m)", ac.getPosition().y, ac.getAltitudeAboveGround());
      ImGui::Text("Speed: %.1f km/h | V/S: %.1f m/s | x%.1f", ac.getSpeed() * 3.6, ac.getVerticalSpeed(), ac.getSpeedMultiplier());
      // Yaw accumulates turns; 0 faces -Z and the angle grows counter-clockwise seen from above.
      ImGui::Text("Heading: %.0f deg", std::fmod(std::fmod(std::round(ac.getYaw()), 360.0) + 360.0, 360.0));
    }

    int32_t camMode = static_cast<int32_t>(ac.getCameraMode());
    if(ImGui::Combo("Camera mode", &camMode, app_common::kAircraftCameraModeNames, IM_ARRAYSIZE(app_common::kAircraftCameraModeNames)))
    {
      ac.setCameraMode(static_cast<AircraftCameraMode>(camMode));
    }

    ImGui::Separator();
    ImGui::Text("Aircraft settings");

    float minAlt = static_cast<float>(ac.config.minAltitude);
    if(ImGui::SliderFloat("Min altitude (m)", &minAlt, 0.0f, 10.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp))
      ac.config.minAltitude = minAlt;
    tooltip(
        "Extra clearance under the hull above the terrain or standing water. With aircraft collision\n"
        "on, this backstop sits 3 m lower and the collision probe holds the hull, so small values\n"
        "have no effect.",
        ImGuiHoveredFlags_AllowWhenDisabled);

    float downwash = static_cast<float>(ac.config.downwashSpeed);
    if(ImGui::SliderFloat("Downwash speed (m/s)", &downwash, 0.0f, 50.0f, "%.0f"))
      ac.config.downwashSpeed = downwash;
    tooltip("Peak wind speed under rotor in m/s\nLight: 15-25, Heavy: 30-45", ImGuiHoveredFlags_AllowWhenDisabled);

    ImGui::Separator();
    if(renderer.m_aircraftDx12.hasModel())
    {
      const fs::path model(renderer.m_aircraftDx12.getModelPath());
      ImGui::Text("Model: %s", nvutils::utf8FromPath(model.filename()).c_str());
      tooltip(nvutils::utf8FromPath(model));
    }
    else
    {
      ImGui::TextColored(uiColor(1.0f, 0.7f, 0.0f), "No model (use --aircraft <path>)");
    }
  }
  ImGui::EndDisabled();
}

void drawAircraftFleetSection(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  ImGui::Checkbox("Enable fleet", &renderer.m_enableAircraftFleet);

  // Searchlights are always-on lights, like the flashlight and spells: the
  // "Local lights" switch covers the generated scenery lights only.
  ImGui::Checkbox("Fleet searchlights", &renderer.m_aircraftFleetSearchlights);
  tooltip("Give each fleet aircraft a searchlight aimed along its nose.");
  int32_t fleetCount = static_cast<int32_t>(renderer.m_aircraftFleetCount);
  int32_t fleetMax   = static_cast<int32_t>(renderer.m_aircraftFleetMax);
  // Minimum 1: zero is already expressed by the "Enable fleet" checkbox, and a
  // count of 0 with the fleet enabled just looks like the feature is broken.
  if(ImGui::SliderInt("Fleet count", &fleetCount, 1, std::max(fleetMax, 1), "%d aircraft", ImGuiSliderFlags_AlwaysClamp))
  {
    renderer.m_aircraftFleetCount = static_cast<uint32_t>(fleetCount);
  }
  tooltip("Number of autonomous aircraft flying around the map.\nUncheck \"Enable fleet\" to turn them off.");

  ImGui::SliderFloat("Fleet spread", &renderer.m_fleetSpread, 300.0f, 2500.0f, "%.0f m");
  tooltip(
      "Radius of the area the aircraft roam, centered near the camera.\n"
      "This is the crowding control: ~1200 m gives roughly two on\n"
      "screen with one of them close. Halving it puts the whole fleet\n"
      "in your face; doubling it leaves the sky empty most of the time.");

  ImGui::SliderFloat("Fleet view lead", &renderer.m_fleetViewLead, 0.0f, 600.0f, "%.0f m");
  tooltip(
      "Bias of the roaming area along the view direction, so aircraft\n"
      "are a little more likely to be ahead than behind. Keep it small\n"
      "next to Fleet spread -- large values herd everyone into the frustum.");

  // The fleet camera needs a fleet to follow.
  ImGui::BeginDisabled(!renderer.m_enableAircraftFleet || fleetCount <= 0);
  bool attachCam = renderer.m_attachCameraToFleetAircraft;
  // ForestElement::updateCamera seeds the blend when the attach starts.
  if(ImGui::Checkbox("Attach camera to fleet aircraft", &attachCam))
    renderer.m_attachCameraToFleetAircraft = attachCam;
  int32_t fleetCamIndex = static_cast<int32_t>(renderer.m_fleetCameraIndex);
  if(ImGui::SliderInt("Fleet camera index", &fleetCamIndex, 0, fleetCount > 0 ? fleetCount - 1 : 0))
  {
    renderer.m_fleetCameraIndex = static_cast<uint32_t>(fleetCamIndex);
  }
  // Indexed by Renderer::FleetCameraMode.
  const char* fleetCamModes[] = {"Chase", "Drone", "First person"};
  static_assert(IM_ARRAYSIZE(fleetCamModes) == static_cast<int32_t>(Renderer::FleetCameraMode::FirstPerson) + 1,
                "fleetCamModes must name every FleetCameraMode, in enum order");
  int32_t fleetCamMode = static_cast<int32_t>(renderer.m_fleetCameraMode);
  if(ImGui::Combo("Fleet camera mode", &fleetCamMode, fleetCamModes, IM_ARRAYSIZE(fleetCamModes)))
  {
    renderer.m_fleetCameraMode = static_cast<Renderer::FleetCameraMode>(fleetCamMode);
    glm::dvec3 eye, center, up;
    g_cameraManip->getLookat(eye, center, up);
    renderer.m_fleetCameraBlendFromEye    = eye;
    renderer.m_fleetCameraBlendFromCenter = center;
    renderer.m_fleetCameraBlendT          = 0.0;
    if(renderer.m_fleetCameraMode == Renderer::FleetCameraMode::Drone)
      renderer.m_fleetCameraDroneEye = eye;
  }
  ImGui::EndDisabled();
}

void drawResolutionSection(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  const app_ui::sections::ForcedResolutionState before = app_ui::sections::captureForcedResolutionState(ctx);

  // A recording playback renders at a fixed size, so the switch is locked then.
  ImGui::BeginDisabled(renderer.m_playbackMode);
  ImGui::Checkbox("Force final resolution", &renderer.m_forceFinalResolution);
  ImGui::EndDisabled();
  if(renderer.m_playbackMode)
    tooltip("Locked during recording playback: the recorded frames render at a fixed size.", ImGuiHoveredFlags_AllowWhenDisabled);

  ImGui::BeginDisabled(!renderer.m_forceFinalResolution || renderer.m_playbackMode);

  const std::optional<size_t> matchedPreset =
      app_common::findResolutionPreset(renderer.kSupportedForcedResolutions, renderer.m_forcedFinalResolution);
  if(!matchedPreset && !renderer.m_useCustomResolution)
  {
    renderer.m_useCustomResolution    = true;
    renderer.m_customForcedResolution = renderer.m_forcedFinalResolution;
  }

  const int32_t customModeIndex     = int32_t(renderer.kSupportedForcedResolutions.size());
  int32_t       forceResolutionMode = renderer.m_useCustomResolution ? customModeIndex : 0;

  if(!renderer.m_useCustomResolution)
  {
    forceResolutionMode = int32_t(*matchedPreset);
  }

  for(size_t i = 0; i < renderer.kSupportedForcedResolutions.size(); i++)
  {
    ImGui::RadioButton(std::format("{}p", renderer.kSupportedForcedResolutions[i].y).c_str(), &forceResolutionMode, int32_t(i));
    ImGui::SameLine();
  }
  ImGui::RadioButton("Custom", &forceResolutionMode, customModeIndex);

  bool wasCustom                 = renderer.m_useCustomResolution;
  renderer.m_useCustomResolution = (forceResolutionMode == customModeIndex);

  if(renderer.m_useCustomResolution && !wasCustom)
    renderer.m_customForcedResolution = renderer.m_forcedFinalResolution;

  // The typed editor is always drawn, disabled unless "Custom" is selected.
  ImGui::BeginDisabled(!renderer.m_useCustomResolution);
  int32_t customW = int32_t(renderer.m_customForcedResolution.x);
  int32_t customH = int32_t(renderer.m_customForcedResolution.y);
  ImGui::SetNextItemWidth(100);
  ImGui::InputInt("Width", &customW, 0, 0);
  ImGui::SameLine();
  ImGui::SetNextItemWidth(100);
  ImGui::InputInt("Height", &customH, 0, 0);
  ImGui::SameLine();
  // 16384 is D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION; anything near it would
  // already exhaust memory for the g-buffers.
  renderer.m_customForcedResolution = {uint32_t(std::clamp(customW, 1, 16384)), uint32_t(std::clamp(customH, 1, 16384))};
  const bool applyCustom = ImGui::Button("Set");
  ImGui::EndDisabled();

  if(renderer.m_useCustomResolution)
  {
    if(applyCustom)
      renderer.m_forcedFinalResolution = renderer.m_customForcedResolution;
  }
  else
  {
    renderer.m_forcedFinalResolution = renderer.kSupportedForcedResolutions[forceResolutionMode];
  }

  ImGui::EndDisabled();

  ImGui::Checkbox("Use linear upscaling", &renderer.m_useLinearUpscaling);
  ImGui::BeginDisabled(!renderer.m_useLinearUpscaling);

  ImGui::SliderFloat("Resolution factor before linear upscaling", &renderer.m_linearUpscalingFactor,
                     Renderer::kLinearUpscalingFactorMin, 1.f, "%.2fx", ImGuiSliderFlags_AlwaysClamp);
  ImGui::EndDisabled();

  app_ui::sections::applyForcedResolutionChange(ctx, before);
}

void drawSkySection(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  // Time-of-day controls live in the Quick controls panel
  // (drawTimeOfDayQuickSection in app_ui_basic.cpp) so two surfaces never
  // drive the same animation timer; this section holds the static sky
  // state.  Cloud cover is homed here rather than in the Atmosphere
  // section so it appears only once.
  ImGui::SliderFloat("Cloud cover", &renderer.m_pushConst.cloudCoverDensity, 0.0f, 1.0f, "%.2f");
  tooltip("Amount of cloud coverage (0 = clear sky, 1 = fully overcast)");

  ImGui::SliderFloat("Sky brightness", &renderer.settings().skyBrightness, 0.0f, 1.0f, "%.2f");
  tooltip(
      "Scales the sky radiance rays see when they leave the scene: the visible sky and clouds,\n"
      "and the sky light reached by bounces");
}

void drawEnvironmentLightsSection(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  ImGui::Checkbox("Local lights", &renderer.settings().enableLights);
  tooltip(
      "The scattered scenery lights: generated torches, magic stones and\n"
      "fireflies. With it off the world is lit by sun and sky alone.\n\n"
      "Does not cover the flashlight, spells, aircraft searchlights or\n"
      "torches you place by hand -- those have their own controls. Every\n"
      "light that is on lights fog and surfaces alike.");

  ImGui::SameLine();
  ImGui::BeginDisabled(!renderer.settings().enableLights);
  ImGui::Checkbox("Light animation", &renderer.settings().enableLightAnimation);
  tooltip("Animate the scenery lights (torch bobbing, firefly flight)");

  // regenerateLights() is heavy: it drains the device (waitIdle),
  // regenerates every light on the CPU and submits+waits a fresh upload.
  // Running it on each drag frame stalls the whole pipeline, so commit only
  // when a slider is released (IsItemDeactivatedAfterEdit). The bound setting
  // still tracks the drag live; only the GPU regeneration is deferred.
  bool lightsNeedRegen = false;

  ImGui::SliderFloat("Torch intensity", &renderer.settings().torchIntensity, 1.0f, 100000.0f, "%.0f", ImGuiSliderFlags_Logarithmic);
  lightsNeedRegen |= ImGui::IsItemDeactivatedAfterEdit();
  tooltip("Brightness of torch lights");

  ImGui::SliderFloat("Stone intensity", &renderer.settings().magicStoneIntensity, 10.0f, 200.0f, "%.0f");
  lightsNeedRegen |= ImGui::IsItemDeactivatedAfterEdit();
  tooltip("Brightness of magic stone lights");

  ImGui::SliderFloat("Firefly intensity", &renderer.settings().fireflyIntensity, 1.0f, 100000.0f, "%.0f", ImGuiSliderFlags_Logarithmic);
  lightsNeedRegen |= ImGui::IsItemDeactivatedAfterEdit();
  tooltip("Brightness of firefly lights");

  ImGui::SliderFloat("Light density", &renderer.settings().lightDensity, 0.0001f, 0.01f, "%.4f lights/m^2", ImGuiSliderFlags_Logarithmic);
  lightsNeedRegen |= ImGui::IsItemDeactivatedAfterEdit();
  tooltip("Requested lights per square meter. Lights keep 30 m apart, which caps the placed density near 0.0008.");

  if(lightsNeedRegen)
  {
    // regenerateLights() drains the device itself before reallocating, so no
    // separate waitIdle is needed here.
    renderer.regenerateLights();
    renderer.populateRtBindings();
  }

  ImGui::Text("Light count: %u", renderer.m_pushConst.lightCount);

  // End of the "Local lights" block: the flashlight below is always available,
  // so it sits outside. See the light-category note in renderer.hpp.
  ImGui::EndDisabled();

  ImGui::Separator();

  if(ImGui::Checkbox("Flashlight [E]", &renderer.settings().flashlightEnabled))
  {
    renderer.updateFlashlight();
  }
  tooltip("Toggle flashlight (or press E key). Always available: the\n\"Local lights\" switch above covers scenery lights only.");

  ImGui::SameLine();
  ImGui::BeginDisabled(!renderer.settings().flashlightEnabled);
  // Through dropFlashlight, like the X key: it records where the light is put down.
  bool flashlightDropped = renderer.settings().flashlightDropped;
  if(ImGui::Checkbox("Dropped [X]", &flashlightDropped))
    renderer.dropFlashlight();
  tooltip("Drop flashlight at current position (or press X)");
  ImGui::EndDisabled();

  if(ImGui::SliderFloat("Flashlight intensity", &renderer.settings().flashlightIntensity, 1.0f, 100000.0f, "%.0f", ImGuiSliderFlags_Logarithmic))
  {
    renderer.updateFlashlight();
  }
  tooltip("Brightness of flashlight");

  if(ImGui::SliderFloat("Flashlight cone angle", &renderer.settings().flashlightConeAngle, 15.0f, 90.0f, "%.0f deg"))
  {
    renderer.updateFlashlight();
  }
  tooltip("Spread of the flashlight beam");
  if(ImGui::ColorEdit3("Flashlight color", &renderer.settings().flashlightColor.x))
  {
    renderer.updateFlashlight();
  }
  tooltip("Color of the flashlight beam");
}

void drawPlantSelectionSection(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  // Selection is driven entirely by Alt+click in the viewport; Alt+clicking
  // empty space clears it and the readout updates the same frame.
  ImGui::TextUnformatted("Plant selection (Alt+click in viewport)");

  // Single-line readout: plant index (or "none") and instance node
  // (or "none") side by side.
  char plantLabel[64];
  char instanceLabel[64];
  if(renderer.m_selectedPlantIndex == ~0u)
    std::snprintf(plantLabel, sizeof(plantLabel), "Plant: (none)");
  else
    std::snprintf(plantLabel, sizeof(plantLabel), "Plant: %u", renderer.m_selectedPlantIndex);
  if(renderer.m_selectedNodeIndexInPlant == ~0u)
    std::snprintf(instanceLabel, sizeof(instanceLabel), "Instance: (none)");
  else
    std::snprintf(instanceLabel, sizeof(instanceLabel), "Instance: %u", renderer.m_selectedNodeIndexInPlant);
  ImGui::Text("%s    |    %s", plantLabel, instanceLabel);

  // Terrain material under the same Alt+click.  The scatter manifest and the
  // material config are both keyed on terrain type, so knowing which type a
  // given patch of ground actually is turns "why does this look wrong" into a
  // lookup instead of a guess.
  {
    const uint32_t raw = renderer.m_pickedTerrainMaterialRaw;
    if(raw == ~0u)
    {
      ImGui::TextUnformatted("Terrain: (not terrain)");
    }
    else
    {
      const uint32_t type    = raw & 0x0Fu;
      const uint32_t variant = (raw >> 4) & 0x0Fu;
      ImGui::Text("Terrain: %s (type %u, variant %u, raw 0x%02X)",
                  type < IM_ARRAYSIZE(app_common::kTerrainTypeNames) ? app_common::kTerrainTypeNames[type].jsonName : "?",
                  type, variant, raw);
    }
  }

  // The two filter flags are independent in storage, but filtering to an
  // instance already implies filtering to its plant, so the combo exposes
  // only the three meaningful states.
  enum FilterMode
  {
    eFilterNone = 0,
    eFilterPlant,
    eFilterInstance,
  };
  int32_t currentMode = eFilterNone;
  if(renderer.m_selectedInstanceFilter)
    currentMode = eFilterInstance;
  else if(renderer.m_selectedPlantFilter)
    currentMode = eFilterPlant;

  static const char* kFilterNames[] = {"None", "Filter plant", "Filter instance"};
  if(ImGui::Combo("RT filter", &currentMode, kFilterNames, IM_ARRAYSIZE(kFilterNames)))
  {
    renderer.m_selectedPlantFilter    = (currentMode == eFilterPlant) || (currentMode == eFilterInstance);
    renderer.m_selectedInstanceFilter = (currentMode == eFilterInstance);
  }
  tooltip(
      "Restrict ray tracing to:\n"
      "  None             - all instances are traced\n"
      "  Filter plant     - only the picked plant index (and the terrain)\n"
      "  Filter instance  - only the picked plant + node");
}

void drawLodControlSection(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  bool freezeTessellation = renderer.m_terrainDx12.getFreezeTessellation();
  ImGui::Checkbox("Freeze terrain LOD", &freezeTessellation);
  renderer.m_terrainDx12.setFreezeTessellation(freezeTessellation);

  ImGui::Checkbox("Freeze foliage LOD", &renderer.m_freezeLod);

  ImGui::Text("LOD decision based on projected size");
  ImGui::SliderFloat("LOD switch distance factor", &renderer.m_lodSwitchDistanceFactor, 0.01f, 10.f, "%.3fx",
                     ImGuiSliderFlags_AlwaysClamp);
  tooltip("Global multiplier on the projected-size LOD distance.\nLower = coarser LODs sooner.");
  ImGui::SliderFloat("LOD out of frustum distance multiplier", &renderer.m_forestInstanceWriteInfo.outOfFrustumDistanceMultiplier,
                     1.0f, 64.f, "%.2fx", ImGuiSliderFlags_AlwaysClamp);

  app_ui::sections::drawLodOverrideRows(ctx);

  ImGui::Separator();
  auto& writeInfo = renderer.m_forestInstanceWriteInfo;
  ImGui::Checkbox("Adaptive LOD budget", &writeInfo.adaptiveLodBudget);
  tooltip(
      "Pull the foliage LOD switch distances in while the instance pool sized at load\n"
      "time is nearly full, so plant allocations are not dropped, and restore them once\n"
      "occupancy falls below the low threshold.");
  ImGui::Text("Item pool %.1f%% full, LOD distance throttle %.3fx", 100.f * renderer.m_forestDx12.getItemOccupancy(),
              renderer.m_forestDx12.getLodBudgetThrottle());
  ImGui::BeginDisabled(!writeInfo.adaptiveLodBudget);
  ImGui::SliderFloat("Throttle above occupancy", &writeInfo.adaptiveLodBudgetHighOccupancy, 0.5f, 0.99f, "%.2f",
                     ImGuiSliderFlags_AlwaysClamp);
  writeInfo.adaptiveLodBudgetLowOccupancy =
      std::min(writeInfo.adaptiveLodBudgetLowOccupancy, writeInfo.adaptiveLodBudgetHighOccupancy);
  ImGui::SliderFloat("Recover below occupancy", &writeInfo.adaptiveLodBudgetLowOccupancy, 0.f,
                     writeInfo.adaptiveLodBudgetHighOccupancy, "%.2f", ImGuiSliderFlags_AlwaysClamp);
  ImGui::SliderFloat("Minimum throttle", &writeInfo.adaptiveLodBudgetMinFactor, 0.1f, 1.f, "%.2fx", ImGuiSliderFlags_AlwaysClamp);
  ImGui::EndDisabled();

  ImGui::Separator();
  ImGui::Text("Wind-based LOD adjustment");
  ImGui::SliderFloat("Wind LOD influence", &renderer.m_forestInstanceWriteInfo.windLodInfluence, 0.0f, 0.5f,
                     "%.3f LOD per m/s", ImGuiSliderFlags_AlwaysClamp);
  tooltip("LOD levels reduced per m/s of wind speed.\nHigher values make trees use finer LODs in windy areas.");
  ImGui::SliderFloat("Wind LOD max reduction", &renderer.m_forestInstanceWriteInfo.windLodMaxReduction, 0.0f, 4.0f,
                     "%.1f LODs", ImGuiSliderFlags_AlwaysClamp);
  tooltip("Maximum LOD levels that can be reduced due to wind.\nLimits how much finer the LOD can get.");
}

void drawMaterialsSection(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  // Path-tracer surface controls plus the per-material toggles.  Sky/cloud/fog
  // live in their own tab.
  // GI bounces are forced to 0 by the rgen when "Primary only - no shadows"
  // is on, so the slider would only mislead the user -- gray it out to make
  // the dependency obvious.
  ImGui::BeginDisabled(renderer.settings().primaryOnlyNoShadows);
  if(ImGui::SliderInt("GI max depth", &renderer.m_pushConst.maxDepth, 0, app_common::kGiMaxDepthMax, "%d bounces"))
  {
    renderer.m_pushConst.progressiveRenderIndex = 0;
  }
  ImGui::EndDisabled();

  ImGui::BeginDisabled(renderer.settings().primaryOnlyNoShadows || renderer.m_pushConst.maxDepth == 0);
  if(ImGui::SliderFloat("GI roulette compensation", &renderer.settings().giCompensationStrength, 0.0f, 1.0f))
    renderer.m_pushConst.progressiveRenderIndex = 0;
  tooltip(
      "Analytic ambient estimate subtracted from the Russian-roulette bounce, so roulette only\n"
      "carries the residual. Roulette uses the surface albedo as its survival probability, so it\n"
      "kills most paths before any GI is gathered and pays the survivors back at 3-10x; DLSS-RR\n"
      "rejects that as outliers and reconstructs the indirect too dark. This spreads the same\n"
      "energy over every shaded pixel instead, at no ray cost, and stays unbiased at any value.\n"
      "Raise until the indirect matches the reference below; overshooting tints open sky into\n"
      "closed canopy. 0 restores plain roulette.");

  if(ImGui::Checkbox("Reference: always trace the first GI bounce", &renderer.settings().deferRussianRouletteFirstBounce))
    renderer.m_pushConst.frameIndex = 0;
  tooltip(
      "Exempt the first indirect bounce from Russian roulette, buying the missing GI samples\n"
      "with rays instead of estimating them. Costs bounce rays, so this is a tuning reference\n"
      "for the slider above rather than a shipping setting.\n"
      "Toggling resets DLSS history.");
  ImGui::EndDisabled();

  if(ImGui::Checkbox("Stratified environment sampling", &renderer.settings().stratifiedEnvironmentSampling))
    renderer.m_pushConst.frameIndex = 0;
  tooltip(
      "Stratify environment directions across each 8x8 screen tile.\n"
      "Disable for independent per-pixel sampling.\n"
      "Toggling resets temporal accumulation and DLSS history.");

  if(ImGui::Checkbox("Tiled environment redistribution", &renderer.settings().checkerboardEnvironmentSampling))
    renderer.m_pushConst.frameIndex = 0;
  tooltip(
      "Trace two primary environment rays in half of the 8x4 screen tiles and none in the others.\n"
      "The tile phase alternates every frame and preserves the average environment-ray count.\n"
      "Coherent tiles reduce RT-lane divergence compared with a per-pixel checkerboard.\n"
      "Local-light sampling is unchanged; toggling resets DLSS history.");

  if(ImGui::Checkbox("Group environment directions (2x2)", &renderer.settings().groupEnvironmentDirections2x2))
    renderer.m_pushConst.frameIndex = 0;
  tooltip(
      "Share the coarse primary environment proposal inside each 2x2 screen quad.\n"
      "Each pixel keeps independent within-bin jitter and the same marginal PDF.\n"
      "Secondary-hit sampling is unchanged; toggling resets DLSS history.");

  if(ImGui::Checkbox("Sky alias-table sampling", &renderer.settings().useSkyAliasSampling))
    renderer.m_pushConst.frameIndex = 0;
  tooltip(
      "Pick sky directions with a constant-time alias-table lookup instead of walking the importance tree.\n"
      "The sampling distribution is identical; only the cost differs.\n"
      "Toggling resets DLSS history.");

  if(ImGui::Checkbox("Primary only - no shadows", &renderer.settings().primaryOnlyNoShadows))
    renderer.m_pushConst.frameIndex = 0;
  tooltip(
      "Shade only primary hits from the sun center.\n"
      "Skips shadow rays, local lights, and GI bounces.\n"
      "Useful as a baseline for measuring NEE / GI cost.");

  ImGui::SliderFloat("Leaf / needle specularity", &renderer.m_pushConst.leafSpecularity, 0.f, 1.f, "%.3f");
  ImGui::SliderFloat("Leaf / needle subsurface", &renderer.m_pushConst.leafSubsurfaceStrength, 0.f, 1.f, "%.3f");
  tooltip("Controls foliage translucency for leaves/needles.\n0 = off, 1 = strong backlight.");
  ImGui::SliderFloat("Plant base blend height", &renderer.m_pushConst.plantBaseBlendHeight, 0.f, 2.f, "%.2f m");
  tooltip(
      "Height above the ground over which trunk bark fades into the terrain\n"
      "albedo and normal, so trunks sit in the ground instead of on it.\n"
      "Bark surfaces only, and only when the terrain has an albedo map --\n"
      "with no albedo map (terrain.geometry.maps.albedo unset) this does nothing\n"
      "at any value.");

  bool useTextures = renderer.m_pushConst.useTextures != 0;
  if(ImGui::Checkbox("Use textures", &useTextures))
  {
    renderer.m_pushConst.useTextures = useTextures ? 1u : 0u;
    renderer.m_pushConst.frameIndex  = 0;
  }
  tooltip(
      "Off shades everything from flat material factors: no glTF maps, and no\n"
      "terrain macro albedo or normal map either. Expect it to run slower, not\n"
      "faster -- the factor colors are brighter than the textures they replace,\n"
      "so far fewer samples fall under the shadow-ray contribution threshold.");
}

void drawDlssGuideCleanupSection(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  if(ImGui::TreeNode("Guide buffer cleanup"))
  {
    GuideCleanup& gc = renderer.postprocessGuide();

    bool  prevEnabled      = gc.enabled;
    bool  prevDepthQuant   = gc.depthQuantize;
    bool  prevNormalMedian = gc.normalMedian;
    bool  prevMvDilation   = gc.mvDilation;
    bool  prevRoughClamp   = gc.roughnessClamp;
    bool  prevSpecClamp    = gc.specularClamp;
    float prevQuantSteps   = gc.depthQuantSteps;
    float prevEdgeThresh   = gc.depthEdgeThreshold;
    float prevNormalStr    = gc.normalStrength;
    float prevRoughMin     = gc.roughnessMin;
    float prevRoughMax     = gc.roughnessMax;
    float prevSpecMax      = gc.specularAlbedoMax;

    ImGui::Checkbox("Enable##GuideCleanup", &gc.enabled);
    tooltip("Pre-filter DLSS guide buffers to reduce blur from thin geometry (pine needles, grass)");

    ImGui::BeginDisabled(!gc.enabled);

    ImGui::Checkbox("Depth quantization", &gc.depthQuantize);
    tooltip("Snap depth to log-spaced levels so nearby foliage shares the same depth");
    ImGui::BeginDisabled(!gc.depthQuantize);
    ImGui::SliderFloat("Quant steps", &gc.depthQuantSteps, app_common::kGuideDepthQuantStepsMin,
                       app_common::kGuideDepthQuantStepsMax, "%.0f per octave", ImGuiSliderFlags_AlwaysClamp);
    tooltip(
        "Levels per doubling of distance (log2 spacing). Higher = finer quantization\n"
        "(less aggressive, more depth precision kept)",
        ImGuiHoveredFlags_AllowWhenDisabled);
    ImGui::EndDisabled();

    ImGui::Checkbox("Normal median filter", &gc.normalMedian);
    tooltip("3x3 depth-aware weighted median picks the most representative normal in a neighborhood");
    ImGui::BeginDisabled(!gc.normalMedian);
    ImGui::SliderFloat("Normal strength", &gc.normalStrength, app_common::kGuideNormalStrengthMin,
                       app_common::kGuideNormalStrengthMax, "%.2f");
    tooltip("Blend between original (0) and median-filtered (1) normal", ImGuiHoveredFlags_AllowWhenDisabled);
    ImGui::SliderFloat("Depth edge threshold", &gc.depthEdgeThreshold, app_common::kGuideDepthEdgeThresholdMin,
                       app_common::kGuideDepthEdgeThresholdMax, "%.3f");
    tooltip("Relative depth difference above which pixels are considered on different surfaces", ImGuiHoveredFlags_AllowWhenDisabled);
    ImGui::EndDisabled();

    ImGui::Checkbox("Motion vector dilation", &gc.mvDilation);
    tooltip("Propagate motion vector from the nearest (closest depth) pixel in a 3x3 neighborhood");

    ImGui::Checkbox("Roughness clamp", &gc.roughnessClamp);
    tooltip("Clamp roughness to a range to prevent extreme specular/diffuse noise");
    ImGui::BeginDisabled(!gc.roughnessClamp);
    ImGui::SliderFloat("Roughness min", &gc.roughnessMin, app_common::kGuideRoughnessMin, app_common::kGuideRoughnessMax, "%.2f");
    gc.roughnessMax = std::max(gc.roughnessMax, gc.roughnessMin);  // clamp(x, lo, hi) needs lo <= hi
    ImGui::SliderFloat("Roughness max", &gc.roughnessMax, gc.roughnessMin, app_common::kGuideRoughnessMax, "%.2f");
    ImGui::EndDisabled();

    ImGui::Checkbox("Specular albedo clamp", &gc.specularClamp);
    tooltip("Cap specular albedo luminance to suppress firefly-inducing highlights from thin geometry");
    ImGui::BeginDisabled(!gc.specularClamp);
    ImGui::SliderFloat("Specular max", &gc.specularAlbedoMax, app_common::kGuideSpecularAlbedoMin,
                       app_common::kGuideSpecularAlbedoMax, "%.2f");
    tooltip("Maximum luminance for specular albedo (higher = less clamping)", ImGuiHoveredFlags_AllowWhenDisabled);
    ImGui::EndDisabled();

    ImGui::EndDisabled();

    if(prevEnabled != gc.enabled || prevDepthQuant != gc.depthQuantize || prevNormalMedian != gc.normalMedian
       || prevMvDilation != gc.mvDilation || prevRoughClamp != gc.roughnessClamp || prevSpecClamp != gc.specularClamp
       || prevQuantSteps != gc.depthQuantSteps || prevEdgeThresh != gc.depthEdgeThreshold || prevNormalStr != gc.normalStrength
       || prevRoughMin != gc.roughnessMin || prevRoughMax != gc.roughnessMax || prevSpecMax != gc.specularAlbedoMax)
    {
      gc.dlssResetRequested = true;
    }

    ImGui::TreePop();
  }
}

void drawDlssVisualizeGuideSection(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  // Compact ImGui::Combo: the seven options fit one dropdown row each, the
  // currently-active visualization reads from the closed-combo preview, and
  // the section does not eat vertical space when the user isn't flipping
  // between guide-buffer overlays.
  static const char* kGuideVizNames[] = {
      "Off", "Depth", "Normals", "Roughness", "Motion vectors", "Diffuse albedo", "Specular albedo",
  };
  static_assert(GUIDE_VIZ_OFF == 0 && GUIDE_VIZ_DEPTH == 1 && GUIDE_VIZ_NORMALS == 2 && GUIDE_VIZ_ROUGHNESS == 3
                    && GUIDE_VIZ_MOTION_VECTORS == 4 && GUIDE_VIZ_DIFFUSE_ALBEDO == 5 && GUIDE_VIZ_SPECULAR_ALBEDO == 6,
                "GUIDE_VIZ_* constants must stay packed 0..6 to index kGuideVizNames");
  int32_t& guideVizMode = renderer.postprocessCompositing().guideVizMode;
  ImGui::Combo("Visualize guide buffers", &guideVizMode, kGuideVizNames,
               static_cast<int32_t>(sizeof(kGuideVizNames) / sizeof(kGuideVizNames[0])));
  tooltip("Overlay one of the DLSS guide buffers on the viewport for inspection");
}

// RR preset catalog: the presets app_common::isSupportedRrPreset accepts.
// Preset F is the RR2 default model and the app's startup preset.
struct DlssPresetEntry
{
  NVSDK_NGX_RayReconstruction_Hint_Render_Preset preset;
  const char*                                    label;
};
static const DlssPresetEntry kDlssPresets[] = {
    {NVSDK_NGX_RayReconstruction_Hint_Render_Preset_Default, "Default"},
    {NVSDK_NGX_RayReconstruction_Hint_Render_Preset_D, "D"},
    {NVSDK_NGX_RayReconstruction_Hint_Render_Preset_E, "E"},
    {NVSDK_NGX_RayReconstruction_Hint_Render_Preset_F, "F"},
};
static constexpr int32_t kDlssPresetCount = static_cast<int32_t>(sizeof(kDlssPresets) / sizeof(kDlssPresets[0]));

// The RR preset and the HW-depth guide both change the upscaler's feature
// configuration, so they need the same onResize that RR itself does. Kept in
// one place next to the controls that write them.
static void applyDlssFeatureConfigChanges(UiVariant& ctx)
{
  Renderer&              renderer = ctx.renderer;
  DlssRayReconstruction& rr       = renderer.dlssRayReconstruction();

  static NVSDK_NGX_RayReconstruction_Hint_Render_Preset s_previousPreset     = rr.m_preset;
  static bool                                           s_previousHwDepth    = renderer.settings().dlssUseHwDepth;
  static int32_t                                        s_previousRenderMode = renderer.m_renderMode;

  const bool hwDepth = renderer.settings().dlssUseHwDepth;
  if((s_previousPreset != rr.m_preset || s_previousHwDepth != hwDepth || s_previousRenderMode != renderer.m_renderMode) && ctx.element)
  {
    dx12::ScopeCommandList cmd(*renderer.m_context);
    ctx.element->onResize(cmd, {~0u, ~0u});
  }
  s_previousPreset     = rr.m_preset;
  s_previousHwDepth    = hwDepth;
  s_previousRenderMode = renderer.m_renderMode;
}

// Body of app_ui::sections::drawDlssControls. Lives in this anonymous
// namespace so it can reach the section helpers above; the exported wrapper at
// the bottom of the file translates DlssScope into `full`.
void drawDlssControlsImpl(UiVariant& ctx, bool full)
{
  Renderer&              renderer = ctx.renderer;
  DlssRayReconstruction& rr       = renderer.dlssRayReconstruction();

  // An unsupported preset would otherwise be handed to NGX verbatim.
  if(!app_common::isSupportedRrPreset(rr.m_preset))
    rr.m_preset = NVSDK_NGX_RayReconstruction_Hint_Render_Preset_Default;

  // The mode combo stays outside this scope: it also offers the two modes that
  // need no DLSS and gates itself (drawDlssModeCombo).
  const bool dlssUsable = renderer.dlssSupported() && renderer.currentPipelineNeedsDlss();

  if(!full)
  {
    ImGui::TextUnformatted("DLSS");
    ImGui::SameLine();
    app_ui::sections::drawDlssModeCombo(ctx, "##dlssModeQuick", /*withTooltip=*/true, /*shortLabels=*/true);
    ImGui::BeginDisabled(!dlssUsable);
    ImGui::SameLine();
    app_ui::sections::drawDlssRrToggle(ctx, "RR");
    ImGui::EndDisabled();
    // Frame Generation needs neither DLSS-RR nor a beauty mode; the toggle gates itself.
    ImGui::SameLine();
    app_ui::sections::drawDlssFgToggle(ctx, "FG");
    ImGui::BeginDisabled(!dlssUsable);

    ImGui::Text("Input %ux%u  " ICON_MS_ARROW_FORWARD "  Output %ux%u", renderer.m_viewportSize.x,
                renderer.m_viewportSize.y, renderer.m_actualViewportSize.x, renderer.m_actualViewportSize.y);

    applyDlssFeatureConfigChanges(ctx);
    ImGui::EndDisabled();
    return;
  }

  // ---- Super Resolution --------------------------------------------------
  ImGui::SeparatorText("Super Resolution");
  app_ui::sections::drawDlssModeCombo(ctx, "DLSS mode", /*withTooltip=*/false, /*shortLabels=*/false);
  ImGui::BeginDisabled(!dlssUsable);

  {
    static const char* kJitterNames[] = {"Wang hash", "Unclipped Halton", "None (diagnostic)"};
    uint32_t&          jitterSequence = renderer.settings().dlssJitterSequence;
    if(jitterSequence >= render_shaderio::JITTER_SEQUENCE_COUNT)
      jitterSequence = render_shaderio::JITTER_SEQUENCE_HALTON_UNCLIPPED;

    int32_t jitterIdx = static_cast<int32_t>(jitterSequence);
    ImGui::SetNextItemWidth(180.0f);
    if(ImGui::Combo("Jitter", &jitterIdx, kJitterNames, IM_ARRAYSIZE(kJitterNames)))
    {
      jitterSequence                  = static_cast<uint32_t>(jitterIdx);
      renderer.m_pushConst.frameIndex = 0;
    }
    tooltip(
        "Primary-ray jitter sequence used by DLSS metadata. Halton uses frameIndex + 1 without phase wrapping.\n"
        "None is a diagnostic: every ray goes through the pixel center and the host reports a jitter of (0,0)\n"
        "to NGX to match. The image goes aliased and soft; anything still flickering is not the jitter's doing.");
  }

  ImGui::Text("Input size %ux%u", renderer.m_viewportSize.x, renderer.m_viewportSize.y);
  ImGui::Text("Output size %ux%u", renderer.m_actualViewportSize.x, renderer.m_actualViewportSize.y);

  // ---- Ray Reconstruction ------------------------------------------------
  ImGui::SeparatorText("Ray Reconstruction");
  app_ui::sections::drawDlssRrToggle(ctx, "Use RR");
  ImGui::SameLine();
  const ::Dlss::Mode rrMode = renderer.getCurrentDlssMode();
  ImGui::BeginDisabled(!rr.m_useRR || rrMode == ::Dlss::eOff || rrMode == ::Dlss::eOffAccumulation);
  {
    int32_t currentPresetIdx = 0;
    for(int32_t i = 0; i < kDlssPresetCount; ++i)
    {
      if(kDlssPresets[i].preset == rr.m_preset)
      {
        currentPresetIdx = i;
        break;
      }
    }
    ImGui::SetNextItemWidth(160.0f);
    if(ImGui::BeginCombo("RR preset", kDlssPresets[currentPresetIdx].label))
    {
      for(int32_t i = 0; i < kDlssPresetCount; ++i)
      {
        const bool selected = (i == currentPresetIdx);
        if(ImGui::Selectable(kDlssPresets[i].label, selected) && !selected)
        {
          rr.m_preset = kDlssPresets[i].preset;
        }
        if(selected)
          ImGui::SetItemDefaultFocus();
      }
      ImGui::EndCombo();
    }
  }
  ImGui::EndDisabled();

  // DLSS Frame Generation needs hardware depth; Renderer::render keeps it on
  // while Frame Generation runs.
  const bool fgOn = renderer.dlssStreamline().isFrameGenerationEnabled();
  ImGui::BeginDisabled(fgOn);
  ImGui::Checkbox("Use HW depth", &renderer.settings().dlssUseHwDepth);
  ImGui::EndDisabled();
  tooltip(
      "Depth guide input for DLSS.\nOn = hardware depth (NDC z/w).\nOff = linear depth input.\n"
      "Frame Generation needs hardware depth: it stays on while Frame Generation is on.",
      ImGuiHoveredFlags_AllowWhenDisabled);

  if(ImGui::SliderFloat("Diffuse albedo multiplier", &renderer.settings().dlssDiffuseAlbedoMultiplier, 0.0f, 8.0f, "%.2fx"))
    renderer.m_pushConst.frameIndex = 0;
  tooltip("Scales the diffuse albedo guide before it is handed to DLSS.");

  if(ImGui::Checkbox("Flatten albedo guide on distant foliage", &renderer.settings().dlssFlattenAlbedoGuide))
    renderer.m_pushConst.frameIndex = 0;
  tooltip(
      "Fades the diffuse albedo guide toward neutral once one pixel covers more than a leaf.\n"
      "Sub-pixel foliage cannot supply a stable guide -- the primary sample lands on a\n"
      "different leaf every frame -- and DLSS-RR answers that with the slow blotchy crawl\n"
      "seen in shaded canopy. Off restores the unmodified guide: sharper distant canopy,\n"
      "more crawl. Near foliage is unaffected either way.");

  if(ImGui::Checkbox("Multiply diffuse textures by PI", &renderer.settings().diffuseTexturesTimesPi))
    renderer.m_pushConst.frameIndex = 0;
  tooltip("Applies a PI multiplier to diffuse texture color before shading.\nUseful for assets authored in a BRDF-normalized convention.");

  {
    static const char* kDiffuseSrgbNames[] = {"None", "sRGB forward (linear->sRGB)", "sRGB inverse (sRGB->linear)"};
    uint32_t&          srgbMode            = renderer.settings().diffuseTextureSrgbTransform;
    if(srgbMode >= render_shaderio::DIFFUSE_SRGB_TRANSFORM_COUNT)
      srgbMode = render_shaderio::DIFFUSE_SRGB_TRANSFORM_NONE;

    int32_t srgbIdx = static_cast<int32_t>(srgbMode);
    ImGui::SetNextItemWidth(240.0f);
    if(ImGui::Combo("Diffuse sRGB transform", &srgbIdx, kDiffuseSrgbNames, IM_ARRAYSIZE(kDiffuseSrgbNames)))
    {
      srgbMode                        = static_cast<uint32_t>(srgbIdx);
      renderer.m_pushConst.frameIndex = 0;
    }
    tooltip("Applies an additional transform to diffuse texture samples before shading.");
  }

  drawDlssGuideCleanupSection(ctx);

  // ---- Debug -------------------------------------------------------------
  // Guide visualization is an inspection overlay, not a quality control, so it
  // sits behind a tree with the other debug-only items instead of competing
  // with the settings above.
  if(ImGui::TreeNode("Debug##dlss"))
  {
    drawDlssVisualizeGuideSection(ctx);
#ifdef USE_STREAMLINE_FG
    StreamlineIntegration& streamline = renderer.dlssStreamline();
    const bool             fgActive   = renderer.dlssFgSupported() && streamline.isFrameGenerationEnabled();
    ImGui::BeginDisabled(!fgActive);
    bool interpolatedOnly = streamline.getFlagShowOnlyInterpolatedFrame();
    if(ImGui::Checkbox("Show only interpolated frame", &interpolatedOnly))
      streamline.setFlagShowOnlyInterpolatedFrame(interpolatedOnly);
    ImGui::EndDisabled();
    tooltip(fgActive ? "Present only DLSS-G's generated frames, so interpolation artifacts are visible in isolation." :
                       "Enable frame generation first.",
            ImGuiHoveredFlags_AllowWhenDisabled);
#endif
    ImGui::TreePop();
  }

  applyDlssFeatureConfigChanges(ctx);
  ImGui::EndDisabled();
}

void drawDlssSection(UiVariant& ctx)
{
  drawDlssControlsImpl(ctx, /*full=*/true);
}

void drawDlssFrameGenerationSection(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  // The enable checkbox is the shared one, so Quick controls, Advanced and the toolbar
  // all go through the same vsync handover.
  app_ui::sections::drawDlssFgToggle(ctx, "Enable DLSS Frame Generation");

  ImGui::BeginDisabled(!renderer.dlssFgSupported());
  StreamlineIntegration& streamline = renderer.dlssStreamline();
  ImGui::Text("Streamline FG: %s", streamline.isFrameGenerationSupported() ? "Supported" : "Unsupported");

#ifdef USE_STREAMLINE_FG
  streamline.refreshSupportDiagnostics();

  const StreamlineIntegration::FrameGenerationState& fgState = streamline.getFrameGenerationState();

  uint32_t       numFramesToGenerate = streamline.getNumFramesToGenerate();
  const uint32_t maxFrameGen         = std::max(1u, fgState.numFramesToGenerateMax);
  const uint32_t minFrameGen         = 1u;
  if(ImGui::SliderScalar("Generated frames", ImGuiDataType_U32, &numFramesToGenerate, &minFrameGen, &maxFrameGen, "%u extra"))
  {
    streamline.setNumFramesToGenerate(numFramesToGenerate);
  }
  tooltip(
      "Frames Streamline interpolates between rendered frames.\n"
      "1 = 2x presentation cadence (one extra frame per render).\n"
      "Capped by what the runtime reports as supported.");

  // Streamline applies the queue-parallelism mode to Vulkan only: D3D12 always
  // blocks the presenting queue. The config key stays for parity with the VK app.
  const char* queueModeTip = "Vulkan only: on D3D12, DLSS-G always blocks the presenting queue.";
  int32_t     queueMode    = static_cast<int32_t>(streamline.getQueueParallelismMode());
  ImGui::BeginDisabled();
  ImGui::RadioButton("Queue mode: Balanced", &queueMode, 0);
  tooltip(queueModeTip, ImGuiHoveredFlags_AllowWhenDisabled);
  ImGui::RadioButton("Queue mode: Aggressive", &queueMode, 1);
  tooltip(queueModeTip, ImGuiHoveredFlags_AllowWhenDisabled);
  ImGui::EndDisabled();

  bool retainResources = streamline.getFlagRetainResourcesWhenOff();
  if(ImGui::Checkbox("Retain resources when FG off", &retainResources))
    streamline.setFlagRetainResourcesWhenOff(retainResources);
  bool requestVramEstimate = streamline.getFlagRequestVRAMEstimate();
  if(ImGui::Checkbox("Request VRAM estimate", &requestVramEstimate))
    streamline.setFlagRequestVRAMEstimate(requestVramEstimate);
  // "Show only interpolated frame" lives in DLSS > Debug with the other
  // inspection-only toggles.
  bool fullscreenMenuDetection = streamline.getFlagFullscreenMenuDetection();
  ImGui::BeginDisabled(!fullscreenMenuDetection);
  if(ImGui::Checkbox("Fullscreen menu detection", &fullscreenMenuDetection))
    streamline.setFlagFullscreenMenuDetection(fullscreenMenuDetection);
  ImGui::EndDisabled();
  tooltip("Needs a UI color-and-alpha tag, which this application does not provide.", ImGuiHoveredFlags_AllowWhenDisabled);
  bool dynamicResolution = streamline.getFlagDynamicResolutionEnabled();
  if(ImGui::Checkbox("Dynamic resolution hint", &dynamicResolution))
    streamline.setFlagDynamicResolutionEnabled(dynamicResolution);
  ImGui::BeginDisabled(!dynamicResolution);
  {
    const uint32_t minDyn  = app_common::kDynamicResolutionMinPx;
    uint32_t       dynW    = streamline.getDynamicResolutionWidth();
    uint32_t       dynH    = streamline.getDynamicResolutionHeight();
    dynW                   = std::max<uint32_t>(minDyn, std::min(dynW, renderer.m_actualViewportSize.x));
    dynH                   = std::max<uint32_t>(minDyn, std::min(dynH, renderer.m_actualViewportSize.y));
    const uint32_t maxDynW = std::max<uint32_t>(minDyn, renderer.m_actualViewportSize.x);
    const uint32_t maxDynH = std::max<uint32_t>(minDyn, renderer.m_actualViewportSize.y);
    if(ImGui::SliderScalar("Dynamic width", ImGuiDataType_U32, &dynW, &minDyn, &maxDynW, "%u px", ImGuiSliderFlags_AlwaysClamp))
      streamline.setDynamicResolutionSize(dynW, dynH);
    if(ImGui::SliderScalar("Dynamic height", ImGuiDataType_U32, &dynH, &minDyn, &maxDynH, "%u px", ImGuiSliderFlags_AlwaysClamp))
      streamline.setDynamicResolutionSize(dynW, dynH);
  }
  ImGui::EndDisabled();
  ImGui::EndDisabled();  // frame generation controls

  // Reflex does not depend on frame generation.
  ImGui::SeparatorText("Reflex");
  ImGui::BeginDisabled(!streamline.isReflexAvailable());
  int32_t reflexMode = static_cast<int32_t>(streamline.getReflexMode());
  // DLSS-G needs Reflex on.
  ImGui::BeginDisabled(streamline.isFrameGenerationEnabled());
  if(ImGui::RadioButton("Reflex Off", &reflexMode, 0))
    streamline.setReflexMode(static_cast<sl::ReflexMode>(0));
  ImGui::EndDisabled();
  tooltip(streamline.isFrameGenerationEnabled() ? "Frame Generation needs Reflex: turn Frame Generation off first." : "No Reflex latency reduction.",
          ImGuiHoveredFlags_AllowWhenDisabled);
  if(ImGui::RadioButton("Reflex On", &reflexMode, 1))
    streamline.setReflexMode(static_cast<sl::ReflexMode>(1));
  if(ImGui::RadioButton("Reflex On + Boost", &reflexMode, 2))
    streamline.setReflexMode(static_cast<sl::ReflexMode>(2));
  uint32_t       frameLimitUs    = streamline.getReflexFrameLimitUs();
  const uint32_t minFrameLimitUs = 0u;
  const uint32_t maxFrameLimitUs = app_common::kReflexFrameLimitMaxUs;
  if(ImGui::SliderScalar("Frame limit", ImGuiDataType_U32, &frameLimitUs, &minFrameLimitUs, &maxFrameLimitUs, "%u us",
                         ImGuiSliderFlags_AlwaysClamp))
    streamline.setReflexFrameLimitUs(frameLimitUs);
  if(frameLimitUs > 0)
    ImGui::Text("Reflex cap: %.1f FPS", 1000000.0f / static_cast<float>(frameLimitUs));
  else
    ImGui::Text("Reflex cap: uncapped");
  ImGui::EndDisabled();
#else
  ImGui::EndDisabled();  // frame generation controls
#endif
}

// Read-only DLSS-G support and status readouts from StreamlineIntegration.
// No user-tunable knobs, so it lives under Diagnostics rather than next to
// the DLSS configuration.
void drawDlssGDiagnosticsSection(UiVariant& ctx)
{
  if(!advancedSection(ctx, "DLSS-G diagnostics"))
    return;

  // Read-only and never grayed out: it explains why frame generation is unavailable.
#ifdef USE_STREAMLINE_FG
  Renderer&              renderer   = ctx.renderer;
  StreamlineIntegration& streamline = renderer.dlssStreamline();
  streamline.refreshSupportDiagnostics();

  const StreamlineIntegration::FrameGenerationState& fgState     = streamline.getFrameGenerationState();
  const StreamlineIntegration::SupportDiagnostics&   supportDiag = streamline.getSupportDiagnostics();

  ImGui::Text("State valid: %s", fgState.valid ? "yes" : "no");
  ImGui::Text("FG enabled (app): %s", streamline.isFrameGenerationEnabled() ? "yes" : "no");
  ImGui::Text("Status mask: 0x%08X", fgState.statusMask);
  const uint32_t fgStatus = fgState.statusMask;
  ImGui::Text("Status: ResolutionTooLow=%s ReflexMissing=%s HDRUnsupported=%s ConstantsInvalid=%s",
              (fgStatus & static_cast<uint32_t>(sl::DLSSGStatus::eFailResolutionTooLow)) ? "yes" : "no",
              (fgStatus & static_cast<uint32_t>(sl::DLSSGStatus::eFailReflexNotDetectedAtRuntime)) ? "yes" : "no",
              (fgStatus & static_cast<uint32_t>(sl::DLSSGStatus::eFailHDRFormatNotSupported)) ? "yes" : "no",
              (fgStatus & static_cast<uint32_t>(sl::DLSSGStatus::eFailCommonConstantsInvalid)) ? "yes" : "no");
  ImGui::Text("Generated max: %u", fgState.numFramesToGenerateMax);
  ImGui::Text("Presented cadence: x%u", fgState.numFramesActuallyPresented);
  ImGui::Text("Estimated VRAM: %.2f MB", static_cast<double>(fgState.estimatedVRAMUsageInBytes) / (1024.0 * 1024.0));
  ImGui::Text("V-Sync support available: %s", fgState.vsyncSupportAvailable ? "yes" : "no");
  ImGui::Text("Reflex available: %s", streamline.isReflexAvailable() ? "yes" : "no");

  ImGui::Separator();
  if(streamline.isHybridGraphicsLikely())
  {
    ImGui::TextColored(uiColor(1.f, 0.6f, 0.2f),
                       "NVIDIA + Intel system: the DLSS-G plugin is not loaded unless SL_FORCE_ENABLE_DLSS_G is set.");
  }
  if(!supportDiag.valid)
    ImGui::TextUnformatted("Streamline is not initialized: no support probe ran.");
  else
    ImGui::Text("isFeatureSupported result: %d", supportDiag.fgSupportResult);
  if(supportDiag.fgSupportResult == static_cast<int32_t>(sl::Result::eErrorFeatureNotSupported))
  {
    ImGui::TextUnformatted("Meaning: Feature not supported on this runtime adapter/platform.");
  }
  ImGui::Text("Requirements available: %s", supportDiag.requirementsValid ? "yes" : "no");
  if(supportDiag.requirementsValid)
  {
    const uint32_t flags = supportDiag.requirementFlags;
    ImGui::Text("Requirement flags: 0x%08X", flags);
    ImGui::Text("API support: D3D11=%s D3D12=%s Vulkan=%s",
                (flags & static_cast<uint32_t>(sl::FeatureRequirementFlags::eD3D11Supported)) ? "yes" : "no",
                (flags & static_cast<uint32_t>(sl::FeatureRequirementFlags::eD3D12Supported)) ? "yes" : "no",
                (flags & static_cast<uint32_t>(sl::FeatureRequirementFlags::eVulkanSupported)) ? "yes" : "no");
    ImGui::Text("Requires V-Sync off: %s",
                (flags & static_cast<uint32_t>(sl::FeatureRequirementFlags::eVSyncOffRequired)) ? "yes" : "no");
    ImGui::Text("Requires hardware scheduling: %s",
                (flags & static_cast<uint32_t>(sl::FeatureRequirementFlags::eHardwareSchedulingRequired)) ? "yes" : "no");
    const bool requiresHags = (flags & static_cast<uint32_t>(sl::FeatureRequirementFlags::eHardwareSchedulingRequired)) != 0;
    if(requiresHags && !streamline.isHardwareSchedulingEnabled())
    {
      if(streamline.isHardwareSchedulingKnown())
        ImGui::TextColored(uiColor(1.f, 0.6f, 0.2f), "Warning: DLSS-G requires hardware scheduling, but it appears disabled.");
      else
        ImGui::TextColored(uiColor(1.f, 0.6f, 0.2f),
                           "Warning: DLSS-G requires hardware scheduling; current state is not confirmed enabled.");
    }
    ImGui::Text("OS detected: %u.%u.%u", supportDiag.osDetectedMajor, supportDiag.osDetectedMinor, supportDiag.osDetectedBuild);
    ImGui::Text("OS required: %u.%u.%u", supportDiag.osRequiredMajor, supportDiag.osRequiredMinor, supportDiag.osRequiredBuild);
    ImGui::Text("Driver detected: %u.%u.%u", supportDiag.driverDetectedMajor, supportDiag.driverDetectedMinor,
                supportDiag.driverDetectedBuild);
    ImGui::Text("Driver required: %u.%u.%u", supportDiag.driverRequiredMajor, supportDiag.driverRequiredMinor,
                supportDiag.driverRequiredBuild);
  }
#else
  ImGui::TextDisabled("Streamline FG not enabled in this build");
#endif
}

void drawCameraSection(UiVariant& ctx)
{
  Renderer&  renderer   = ctx.renderer;
  Player&    player     = ctx.input.player;
  const bool inAircraft = player.getMode() == PlayerMode::Aircraft;

  if(inAircraft)
  {
    ImGui::TextDisabled("Camera is driven by the aircraft.");
    tooltip("Leave Aircraft mode (toolbar or M) to move the camera manually.");
  }

  // The widget's Examine/Fly/Walk buttons write CameraManipulator::Modes
  // directly, while the toolbar writes PlayerMode. Player is the source of
  // truth, so whatever the widget did is routed back through Player::setMode,
  // which mirrors into the manipulator and keeps the two surfaces in agreement.
  const nvutils::CameraManipulator::Modes modeBefore = g_cameraManip->getMode();

  // nvgui::CameraWidget loads <exe>.json the first time it is *drawn* (see
  // CameraPresetManager::update -> loadSetting), and that load pushes the
  // file's "mode", "speed" and "anim_duration" straight into the manipulator.
  // Merely opening this section would therefore change how the player moves
  // -- walk turning into fly, and the movement speed jumping to whatever was
  // last written to that file.  Opening a panel is not a decision, so the
  // three values the load can reach are put back on that one frame; the saved
  // cameras and the camera-path plugin state it also restores are the widget's
  // own data and are left alone.  Everything after this frame is a real click.
  static bool  s_presetSettingsLoaded = false;
  const double speedBefore            = g_cameraManip->getSpeed();
  const double animDurationBefore     = g_cameraManip->getAnimationDuration();

  ImGui::BeginDisabled(inAircraft);
  bool changed = nvgui::CameraWidget(g_cameraManip);
  ImGui::EndDisabled();

  if(!s_presetSettingsLoaded)
  {
    s_presetSettingsLoaded = true;
    g_cameraManip->setMode(modeBefore);
    g_cameraManip->setSpeed(speedBefore);
    g_cameraManip->setAnimationDuration(animDurationBefore);
    changed = false;
  }
  // The widget's Speed field (up to 1000 m/s) goes through the player's ceiling.
  if(g_cameraManip->getSpeed() != speedBefore)
    player.setCameraSpeed(g_cameraManip->getSpeed());

  const nvutils::CameraManipulator::Modes modeAfter = g_cameraManip->getMode();
  if(modeAfter != modeBefore)
  {
    if(inAircraft)
    {
      // The aircraft owns the camera; refuse the change instead of leaving the
      // two enums disagreeing.
      g_cameraManip->setMode(modeBefore);
    }
    else
    {
      // Examine is a manipulator-only variation of the free camera (it changes
      // how drags are interpreted), so it maps onto PlayerMode::Fly.
      player.setMode(modeAfter == nvutils::CameraManipulator::Modes::Walk ? PlayerMode::Walk : PlayerMode::Fly);
      g_cameraManip->setMode(modeAfter);
    }
    changed = true;
  }

  // Near/far are edited in the widget's own Projection section ("Z-Clip").

  if(changed)
  {
    renderer.m_pushConst.frameIndex = 0;
  }
}

void drawStatsSection(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;

  render_shaderio::TerrainShaderOutput* shaderOutput = (render_shaderio::TerrainShaderOutput*)renderer.m_readbackHost.mapping;
  ImGui::Text("Total plant count: %d", (int32_t)renderer.m_forest.plants.size());
  ImGui::Text("Total foliage virtual triangle count: %.2fG", double(renderer.m_forestDx12.m_virtualTriangleCount) / 1e9);
  ImGui::Text("Total foliage virtual instance count: %6.3fM", double(renderer.m_forestDx12.m_virtualInstanceCount) / 1000000.0);
  ImGui::Text("Unique plant count: %d", (int32_t)renderer.m_forest.uniquePlants.size());
  ImGui::Text("Partition count: %u", renderer.m_pushConst.partitionCount);
  ImGui::Text("Max instance count: %6.3fM", float(renderer.m_maxActiveInstances) / 1000000.0f);

  if(renderer.m_forestDx12.m_readback)
  {
    ImGui::Text("Total instance count: %6.3fM", float(renderer.m_forestDx12.m_readback->instanceCountInPtlas) / 1000000.0f);

    for(uint32_t i = 0; i < forest_shaderio::RENDER_PLANT_LOD_COUNT - 1; i++)
    {
      ImGui::Text("LOD %u plant count: %d", i, (int32_t)renderer.m_forestDx12.m_readback->lodInfo[i].usedSlots);
    }
    ImGui::Text("LOD %u(stamped) plant count: %d", forest_shaderio::RENDER_PLANT_LOD_COUNT - 1,
                (int32_t)renderer.m_forestDx12.m_readback->lodInfo[forest_shaderio::RENDER_PLANT_LOD_COUNT - 1].usedSlots);

    ImGui::Text("Written instances: %d", (int32_t)renderer.m_forestDx12.m_readback->writeInstanceCount);
    ImGui::Text("Updated instances: %d", (int32_t)renderer.m_forestDx12.m_readback->updateInstanceCount);
  }

  ImGui::Text("Scattered instances (frame): %u", renderer.m_scatteredDx12.getLastWrittenInstanceCount());
  const AccelerationStructures& accel = renderer.accelerationStructures();
  if(!accel.useRegularTlas())
  {
    if(renderer.m_forestDx12.m_readback)
    {
      ImGui::Text("Updated zones: %d", (int32_t)renderer.m_forestDx12.m_readback->updatedZones);
      ImGui::Text("Used partitions: %d", (int32_t)renderer.m_forestDx12.m_readback->totalUsedPartitions);
    }
    if(shaderOutput != nullptr)
    {
      ImGui::Text("Written partitions: %d", (int32_t)shaderOutput->touchedPartitionsWritten);
      ImGui::Text("Updated partitions: %d", (int32_t)shaderOutput->touchedPartitionsUpdated);
    }
    ImGui::Text("PTLAS size (MB): %9.6g", double(accel.stats().ptlasAccelerationStructureSize) / (1024.0 * 1024.0));
    ImGui::Text("PTLAS scratch size (MB): %9.6g", double(accel.stats().ptlasBuildScratchSize) / (1024.0 * 1024.0));
  }
  else
  {
    ImGui::Text("Regular TLAS size (MB): %9.6g", double(accel.stats().tlasAccelerationStructureSize) / (1024.0 * 1024.0));
    ImGui::Text("Regular TLAS scratch size (MB): %9.6g", double(accel.stats().tlasBuildScratchSize) / (1024.0 * 1024.0));
  }

  uint32_t percentageInstancesUsedPtlas =
      renderer.m_forestDx12.m_itemCount ?
          (100 * renderer.m_forestDx12.getCurrentInstanceCount()) / renderer.m_forestDx12.m_itemCount :
          0u;
  uint32_t percentageMaxInstancesUsedPtlas =
      renderer.m_forestDx12.m_itemCount ?
          (100 * renderer.m_forestDx12.getMaxInstanceCountInPtlas()) / renderer.m_forestDx12.m_itemCount :
          0u;
  ImGui::Text("Used instances in PTLAS: %u%%", percentageInstancesUsedPtlas);
  ImGui::Text("Max used instances in PTLAS: %u%%", percentageMaxInstancesUsedPtlas);

  ImGui::Text("Tree BLAS total count: %d", (int32_t)renderer.m_forestDx12.m_blasCount);
  ImGui::Text("Tree BLAS size (MB): %9.6g", double(renderer.m_forestDx12.m_totalBlasSizeCompacted) / (1024.0 * 1024.0));

  if(renderer.m_forestDx12.m_readback)
  {
    ImGui::Text("Active groups:  %6d", (int32_t)renderer.m_forestDx12.m_readback->numGroupsActiveAsGeometry);
    ImGui::Text("Stamped groups: %6d", (int32_t)renderer.m_forestDx12.m_readback->numGroupsActiveAsHeightmap);

    ImGui::Text("Conservative active groups size (MB): %9.6g",
                double(renderer.m_forestDx12.m_maxGroupBlasSize * renderer.m_forestDx12.m_readback->numGroupsActiveAsGeometry)
                    / (1024.0 * 1024.0));
  }
  ImGui::Text("Conservative total groups size (MB):  %9.6g",
              double(renderer.m_forestDx12.m_maxGroupBlasSize * renderer.m_forest.groups.size()) / (1024.0 * 1024.0));
  ImGui::Text("Max. group BLAS size (MB):            %9.6g", double(renderer.m_forestDx12.m_maxGroupBlasSize) / (1024.0 * 1024.0));
}

}  // namespace

namespace app_ui::sections {

// Helpers shared with app_ui_basic.cpp and app_ui_frame.cpp; these are the
// only ones that must be reachable outside this file, everything else above
// stays anonymous.

void drawSaveImageSection(UiVariant& ctx)
{
  ForestElement&      element = *ctx.element;
  dxapp::Application* app     = ctx.app;

  // The native dialog runs on its own thread (see app_ui_file_dialog.hpp);
  // the pick lands a few frames after the click.  Shared by both "... as..."
  // buttons because the shell only allows one modal dialog on the window.
  static app_ui::AsyncSaveFileDialog s_saveDialog;

  std::filesystem::path imageSavePath;
  bool                  saveImage = false;
  // Which of the two "... as..." buttons opened s_saveDialog, so a name typed
  // without an extension is completed with the format that button meant
  // rather than always PNG.  Static alongside the dialog because the result
  // arrives frames after the click.
  static const char* s_saveDefaultExtension = ".png";
  const char*        defaultExtension       = ".png";

  if(ImGui::Button("Save image to working directory"))
  {
    imageSavePath = makeTimestampedFile("forest_", ".png");
    saveImage     = true;
  }
  tooltip(
      "Saves the output image as an 8-bit PNG. With HDR compositing on, the HDR\n"
      "values are clipped to the PNG range, not tone-mapped to SDR.");
  ImGui::SameLine();
  ImGui::BeginDisabled(s_saveDialog.isOpen());
  if(ImGui::Button("Save image as..."))
  {
    s_saveDefaultExtension = ".png";
    s_saveDialog.open(app->getWindowHandle(), "Save image", "PNG|*.png");
  }
  ImGui::EndDisabled();
  if(ImGui::Button("Save HDR image to working directory"))
  {
    imageSavePath = makeTimestampedFile("forest_hdr_", ".hdr");
    saveImage     = true;
  }
  tooltip(
      "Saves the output image as Radiance HDR, unconverted: with \"HDR compositing\"\n"
      "it keeps the extended-range values (scRGB, encoded like the swapchain),\n"
      "otherwise the tone-mapped SDR values.");
  ImGui::SameLine();
  ImGui::BeginDisabled(s_saveDialog.isOpen());
  if(ImGui::Button("Save HDR image as..."))
  {
    s_saveDefaultExtension = ".hdr";
    s_saveDialog.open(app->getWindowHandle(), "Save HDR image", "Radiance HDR|*.hdr");
  }
  ImGui::EndDisabled();

  if(s_saveDialog.takeResult(imageSavePath))
  {
    saveImage        = true;
    defaultExtension = s_saveDefaultExtension;
  }

  // A canceled dialog returns an empty path.
  if(saveImage && !imageSavePath.empty())
  {
    element.saveImageToFile(imageSavePath, defaultExtension);
  }
}

void drawFullscreenSection(UiVariant& ctx)
{
  ForestElement& element = *ctx.element;

  if(ImGui::Button(ctx.isFullscreen ? "Exit fullscreen" : "Enter fullscreen"))
  {
    element.setFullscreen(!ctx.isFullscreen);
  }
  tooltip("F11 toggles fullscreen, Esc leaves it");
}

void drawWindDirectionSlider(UiVariant& ctx)
{
  // Wind and cloud advection share this heading (0 deg = +X, 90 deg = +Z).
  // Slider edits produce a unit-length direction.
  WindDx12::WindParams& wp        = ctx.renderer.m_windDx12.getWindParams();
  float                 windAngle = std::atan2(wp.globalWindDirection.y, wp.globalWindDirection.x);
  if(ImGui::SliderAngle("Wind direction", &windAngle, -180.0f, 180.0f, "%.0f deg"))
  {
    wp.globalWindDirection = {std::cos(windAngle), std::sin(windAngle)};
  }
  tooltip(
      "Wind heading on the XZ plane (0 deg = +X, 90 deg = +Z); steers the simulated wind\n"
      "(plant sway, dust), cloud drift and the aircraft's drift");
}

void drawLodOverrideRows(UiVariant& ctx)
{
  Renderer& renderer = ctx.renderer;
  auto&     info     = renderer.m_forestInstanceWriteInfo;

  if(ImGui::Checkbox("Min. LOD override", &info.useMinLodOverride))
    renderer.m_pushConst.progressiveRenderIndex = 0;
  tooltip("Keeps individually rendered plants at this LOD or coarser.");
  ImGui::SameLine();
  ImGui::BeginDisabled(!info.useMinLodOverride);
  if(ImGui::SliderInt("##Override min LOD", &info.minLodOverride, 0, forest_shaderio::RENDER_PLANT_LOD_COUNT - 1,
                      "LOD %d", ImGuiSliderFlags_AlwaysClamp))
    renderer.m_pushConst.progressiveRenderIndex = 0;
  ImGui::EndDisabled();

  if(ImGui::Checkbox("Max. LOD override", &info.useMaxLodOverride))
    renderer.m_pushConst.progressiveRenderIndex = 0;
  tooltip(
      "Caps how coarse individually rendered plants may get.\n"
      "Distant groups still fall back to merged group geometry and heightmap\n"
      "stamps: forcing the whole map to individual plants would need far more\n"
      "instances than the budget reserved at load time.");

  info.maxLodOverride = std::max(info.minLodOverride, info.maxLodOverride);

  ImGui::SameLine();
  ImGui::BeginDisabled(!info.useMaxLodOverride);
  if(ImGui::SliderInt("##Override max LOD", &info.maxLodOverride, info.minLodOverride,
                      forest_shaderio::RENDER_PLANT_LOD_COUNT - 1, "LOD %d", ImGuiSliderFlags_AlwaysClamp))
    renderer.m_pushConst.progressiveRenderIndex = 0;
  ImGui::EndDisabled();
}

ForcedResolutionState captureForcedResolutionState(const UiVariant& ctx)
{
  const Renderer& renderer = ctx.renderer;
  return {renderer.m_forceFinalResolution, renderer.m_forcedFinalResolution, renderer.m_useLinearUpscaling,
          renderer.m_linearUpscalingFactor};
}

void applyForcedResolutionChange(UiVariant& ctx, const ForcedResolutionState& before)
{
  Renderer& renderer = ctx.renderer;
  if(before.forced != renderer.m_forcedFinalResolution || before.force != renderer.m_forceFinalResolution
     || before.useLinearUpscaling != renderer.m_useLinearUpscaling || before.linearUpscalingFactor != renderer.m_linearUpscalingFactor)
  {
    // {~0u, ~0u}: onResize re-derives the size from the renderer's
    // forced-resolution settings instead of a fresh viewport size.
    dx12::ScopeCommandList cmd(*renderer.m_context);
    ctx.element->onResize(cmd, {~0u, ~0u});
  }
}

// Render-mode catalog: mode id, dropdown label, and a short tooltip line.
// The hints are concatenated into the closed-combo tooltip so every mode is
// explained before the user opens the list.
struct RenderModeEntry
{
  int32_t     id;
  const char* label;
  const char* hint;
};
static const RenderModeEntry kRenderModes[] = {
    {MODE_BEAUTY_GI, "Beauty", "Path-traced beauty pass with global illumination"},
    {MODE_HEATMAP_1, "Heatmap", "Per-pixel cost heatmap (needs a shader clock, which HLSL lacks: a flat tint here)"},
    {MODE_INSTANCE_ID, "Instances", "Color by per-instance ID"},
    {MODE_GEOMETRY_ID, "BLASes", "Color by bottom-level acceleration structure ID"},
    {MODE_ANIMATED_INSTANCE, "Animated instances", "Highlight animated instances"},
    {MODE_PARTITION_ID, "Partitions", "Color by partition ID (PTLAS)"},
    {MODE_PARTITION_HEATMAP, "Partitions occupancy", "Heat-coded per-partition instance count"},
    {MODE_UPDATED_PARTITIONS, "Updated partitions", "Highlight partitions that were rebuilt this frame"},
    {MODE_LODS, "Levels of detail", "Color by selected LOD"},
    {MODE_WIREFRAME, "Wireframe", "Wireframe overlay"},
    {MODE_MINIMAL, "Minimal", "Bare-minimum debug shading (cheapest)"},
};

bool isUserSelectableRenderMode(int32_t mode)
{
  for(const RenderModeEntry& entry : kRenderModes)
  {
    if(entry.id == mode)
      return true;
  }
  return false;
}

void drawRenderModeSection(UiVariant& ctx, int32_t previousRenderMode)
{
  Renderer& renderer = ctx.renderer;

  // Compact ImGui::BeginCombo.  Tooltip only on the closed combo (like the
  // aircraft camera dropdown in app_ui_frame.cpp); entries inside the popup
  // don't carry per-row tooltips because the mode label IS the entry text.
  const char* preview = kRenderModes[0].label;
  for(const RenderModeEntry& e : kRenderModes)
  {
    if(e.id == renderer.m_renderMode)
    {
      preview = e.label;
      break;
    }
  }
  const bool comboOpen = ImGui::BeginCombo("Render mode", preview);
  if(!comboOpen && ImGui::IsItemHovered())
  {
    // Only built while the closed combo is hovered, so the loop costs
    // nothing the rest of the time.
    ImGui::BeginTooltip();
    ImGui::TextUnformatted("Render mode");
    ImGui::Separator();
    for(const RenderModeEntry& e : kRenderModes)
    {
      ImGui::Text("  %s: %s", e.label, e.hint);
    }
    ImGui::EndTooltip();
  }
  if(comboOpen)
  {
    for(const RenderModeEntry& e : kRenderModes)
    {
      const bool selected = (e.id == renderer.m_renderMode);
      if(ImGui::Selectable(e.label, selected) && !selected)
      {
        renderer.m_renderMode = e.id;
      }
      if(selected)
        ImGui::SetItemDefaultFocus();
    }
    ImGui::EndCombo();
  }

  // Heatmap-scale slider, disabled unless Heatmap is the active mode.
  ImGui::BeginDisabled(renderer.m_renderMode != MODE_HEATMAP_1);
  ImGui::SetNextItemWidth(140.0f);
  ImGui::SliderFloat("Heatmap scale", &renderer.m_heatMapScaling, 0.0f, 100.0f, "%.1f");
  tooltip("Heatmap intensity scale (applies in the Heatmap render mode)", ImGuiHoveredFlags_AllowWhenDisabled);
  ImGui::EndDisabled();

  if(previousRenderMode != renderer.m_renderMode)
  {
    renderer.m_pushConst.progressiveRenderIndex = 0;
  }
}

struct DlssModeEntry
{
  ::Dlss::Mode mode;
  const char*  label;
  const char*  hint;
};

// Why Frame Generation is grayed out. Surfaced as a tooltip on every FG
// control so an unavailable feature reads as "not supported here, because X"
// rather than as a broken checkbox.
static const char* dlssFgUnsupportedReason(const Renderer& renderer)
{
#ifdef USE_STREAMLINE_FG
  const StreamlineIntegration& streamline = renderer.dlssStreamline();
  // The scRGB reason only where the hardware has Frame Generation.
  if(renderer.m_hdrLinearOutput && streamline.isFrameGenerationSupported())
    return "DLSS Frame Generation does not support the scRGB (FP16) HDR swapchain.\nRemove \"hdr\" from the .nvforest file to use it.";
  if(streamline.isHybridGraphicsLikely())
    return "Frame Generation is disabled on systems with both an NVIDIA and an Intel GPU\n(SL_FORCE_ENABLE_DLSS_G overrides this).";
  // fgSupportResult is recorded at Streamline init (probeSlFeatureSupport) and
  // stays 0 (eOk) when Streamline did not initialize, so it needs no valid check.
  const StreamlineIntegration::SupportDiagnostics& diag = streamline.getSupportDiagnostics();
  if(diag.fgSupportResult == static_cast<int32_t>(sl::Result::eErrorDriverOutOfDate)
     || diag.fgSupportResult == static_cast<int32_t>(sl::Result::eErrorOSOutOfDate))
    return "This driver or OS build is older than DLSS Frame Generation requires.\nSee Diagnostics > DLSS-G for the exact versions.";
  return "DLSS Frame Generation is not supported on this system.\nSee Diagnostics > DLSS-G for details.";
#else
  (void)renderer;
  return "This build was compiled without Streamline Frame Generation support.";
#endif
}

// The single DLSS mode catalog. Every surface (Quick controls row, menu toolbar,
// Advanced editor) renders this same array, so a mode cannot exist on one
// panel and be missing from another. The hints carry the caveats of the less
// common modes (Off-Accumulation, Minimum resolution).
static const DlssModeEntry kDlssModes[] = {
    {::Dlss::eOff, "Off", "DLSS disabled (native resolution)"},
    {::Dlss::eOffAccumulation, "Off (accumulation)", "No DLSS; accumulates samples over time. Needs a still camera to converge"},
    {::Dlss::eMinResolution, "Minimum resolution", "Lowest input resolution the runtime allows (fastest, softest)"},
    {::Dlss::eOptimalResolution, "Optimal resolution", "DLSS upscaling at the runtime-selected optimal input resolution"},
    {::Dlss::eAA, "DLAA - Native resolution", "DLAA: native-resolution antialiasing without upscaling"},
};

// Short labels for the width-constrained surfaces (toolbar, Quick controls row); the
// Advanced combo uses the full label above.
static const char* dlssShortLabel(::Dlss::Mode mode)
{
  switch(mode)
  {
    case ::Dlss::eOff:
      return "Off";
    case ::Dlss::eOffAccumulation:
      return "Off (Accum)";
    case ::Dlss::eMinResolution:
      return "Min res";
    case ::Dlss::eOptimalResolution:
      return "Optimal";
    case ::Dlss::eAA:
      return "DLAA";
    default:
      return "Off";
  }
}

float dlssQuickComboWidth()
{
  // Font scale and style can change when the window moves between displays.
  float maxLabelW = 0.0f;
  for(const DlssModeEntry& e : kDlssModes)
  {
    maxLabelW = std::max(maxLabelW, ImGui::CalcTextSize(dlssShortLabel(e.mode)).x);
  }
  const ImGuiStyle& style = ImGui::GetStyle();
  return maxLabelW + style.FramePadding.x * 2.0f + ImGui::GetFrameHeight() + style.ItemInnerSpacing.x;
}

bool drawDlssModeCombo(UiVariant& ctx, const char* id, bool withTooltip, bool shortLabels)
{
  Renderer& renderer = ctx.renderer;

  const ::Dlss::Mode current        = renderer.getCurrentDlssMode();
  const ::Dlss::Mode previousBeauty = renderer.dlssBeautyMode();

  auto labelFor = [shortLabels](const DlssModeEntry& e) { return shortLabels ? dlssShortLabel(e.mode) : e.label; };

  // Off and Off (accumulation) need no DLSS, so only the render mode disables
  // the combo; without DLSS support the DLSS entries are disabled instead.
  const bool supported = renderer.dlssSupported();
  ImGui::BeginDisabled(!renderer.currentPipelineNeedsDlss());

  if(shortLabels)
    ImGui::SetNextItemWidth(dlssQuickComboWidth());

  const char* preview = labelFor(kDlssModes[0]);
  for(const DlssModeEntry& e : kDlssModes)
  {
    if(e.mode == current)
    {
      preview = labelFor(e);
      break;
    }
  }
  const bool comboOpen = ImGui::BeginCombo(id, preview);
  if(!renderer.currentPipelineNeedsDlss())
    tooltip("DLSS applies to the Beauty and Updated partitions render modes", ImGuiHoveredFlags_AllowWhenDisabled);
  else if(!supported && !comboOpen)
    tooltip("DLSS is not supported on this GPU or driver; Off and Off (accumulation) remain available");
  else if(withTooltip && !comboOpen && ImGui::IsItemHovered())
  {
    ImGui::BeginTooltip();
    ImGui::TextUnformatted("DLSS mode");
    ImGui::Separator();
    for(const DlssModeEntry& e : kDlssModes)
      ImGui::Text("  %s: %s", labelFor(e), e.hint);
    ImGui::EndTooltip();
  }
  bool changed = false;
  if(comboOpen)
  {
    for(const DlssModeEntry& e : kDlssModes)
    {
      const bool selected  = (e.mode == current);
      const bool needsDlss = e.mode != ::Dlss::eOff && e.mode != ::Dlss::eOffAccumulation;
      if(ImGui::Selectable(labelFor(e), selected, (needsDlss && !supported) ? ImGuiSelectableFlags_Disabled : 0) && !selected)
      {
        applyDlssBeautyModeChange(ctx, previousBeauty, e.mode);
        changed = true;
      }
      tooltip(e.hint);
      if(selected)
        ImGui::SetItemDefaultFocus();
    }
    ImGui::EndCombo();
  }
  ImGui::EndDisabled();
  return changed;
}

bool drawDlssRrToggle(UiVariant& ctx, const char* label)
{
  Renderer&              renderer = ctx.renderer;
  DlssRayReconstruction& rr       = renderer.dlssRayReconstruction();

  // Toggling RR swaps the DLSS-RR feature in and out of the upscaler context,
  // so the upscaler needs an onResize to re-initialize with the new feature
  // set; without it the next frame still binds the previous feature handle and
  // produces black or garbled output. Applied here rather than in each caller
  // so no surface can forget it.
  // RR is only consulted while a DLSS mode is active (see Renderer::render),
  // so the toggle is disabled, not hidden, under Off / Off (Accumulation).
  const ::Dlss::Mode mode       = renderer.getCurrentDlssMode();
  const bool         dlssActive = mode != ::Dlss::eOff && mode != ::Dlss::eOffAccumulation;
  ImGui::BeginDisabled(!dlssActive);
  const bool changed = ImGui::Checkbox(label, &rr.m_useRR);
  ImGui::EndDisabled();
  tooltip(dlssActive ? "Ray Reconstruction: DLSS denoises and upscales in one pass.\nOff: DLSS Super Resolution upscales without denoising." :
                       "Ray Reconstruction needs a DLSS mode other than Off.",
          ImGuiHoveredFlags_AllowWhenDisabled);
  if(changed && ctx.element)
  {
    dx12::ScopeCommandList cmd(*renderer.m_context);
    ctx.element->onResize(cmd, {~0u, ~0u});
  }
  return changed;
}

bool drawDlssFgToggle(UiVariant& ctx, const char* label)
{
  Renderer&              renderer   = ctx.renderer;
  dxapp::Application*    app        = ctx.app;
  StreamlineIntegration& streamline = renderer.dlssStreamline();

  const bool supported = renderer.dlssFgSupported();
  ImGui::BeginDisabled(!supported);
  bool fgEnabled = streamline.isFrameGenerationEnabled();
  bool changed   = ImGui::Checkbox(label, &fgEnabled);
  ImGui::EndDisabled();
  if(changed)
  {
    streamline.setFrameGenerationEnabled(fgEnabled);
    // DLSS-G reads the depth guide as NDC depth.
    if(fgEnabled)
      renderer.settings().dlssUseHwDepth = true;
    // FG takes over the present mode, so the user's vsync preference has to be
    // re-asserted, then forced off while FG owns presentation.
    if(app)
    {
      app->setVsync(app->isVsync());
      if(fgEnabled)
        app->setVsync(false);
    }
  }
  tooltip(supported ? "DLSS Frame Generation (interpolated frames). Forces V-Sync off while active;\nthe View > V-Sync toggle has no effect until Frame Generation is off.\nTurns on \"Use HW depth\", which Frame Generation needs." :
                      dlssFgUnsupportedReason(renderer),
          ImGuiHoveredFlags_AllowWhenDisabled);
  return changed;
}

void drawDlssControls(UiVariant& ctx, DlssScope scope)
{
  drawDlssControlsImpl(ctx, scope == DlssScope::eFull);
}

// True in the render modes whose pipelines carry the DLSS beauty mode
// (OUTPUT_IMAGE_TYPE and the GBuffer format follow it).
static bool isBeautyScene(const Renderer& renderer)
{
  return renderer.m_renderMode == MODE_BEAUTY_GI || renderer.m_renderMode == MODE_UPDATED_PARTITIONS;
}

// The OffAccumulation-boundary cascade every beauty-mode switch goes through.
// OUTPUT_IMAGE_TYPE flips between rgba32f and rgba16f across that boundary, so
// pipelines and GBuffer images must be rebuilt together: the rebuild is
// deferred by one frame so the "Recompiling shaders" notice is on screen
// during the stall, and the mode switch travels with the request so no frame
// renders the new mode on the old pipelines (the request carries the onResize
// too).  Returns true when the switch was handed to the recompile, in which
// case the caller must leave the live mode as it was; false when the boundary
// was not crossed. Runs in every render mode: the output format follows the
// beauty mode (Renderer::outputIsRgba32f).
static bool requestBeautyModeSwitch(UiVariant& ctx, ::Dlss::Mode previous, ::Dlss::Mode next)
{
  const bool previousWasOffAccum = (previous == ::Dlss::eOffAccumulation);
  const bool nextIsOffAccum      = (next == ::Dlss::eOffAccumulation);
  if(previousWasOffAccum == nextIsOffAccum)
    return false;

  ForestElement::RecompileRequest request;
  request.rayTracing        = true;
  request.aux               = true;
  request.resetAccumulation = true;
  request.beautyMode        = next;
  ctx.element->requestPipelineRecompile(request);
  return true;
}

void applyDlssBeautyModeChange(UiVariant& ctx, int32_t previousMode, int32_t requestedMode)
{
  if(previousMode == requestedMode)
    return;

  Renderer&          renderer   = ctx.renderer;
  const ::Dlss::Mode prevBeauty = static_cast<::Dlss::Mode>(previousMode);
  const ::Dlss::Mode newBeauty  = static_cast<::Dlss::Mode>(requestedMode);
  if(requestBeautyModeSwitch(ctx, prevBeauty, newBeauty))
    return;
  if(isBeautyScene(renderer))
    renderer.setDlssBeautyMode(newBeauty);
  // onResize re-allocates the GBuffer with the right format and
  // refreshes the DLSS upscaler's input/output dimensions.  Cheap;
  // safe to do on every transition.
  dx12::ScopeCommandList cmd(*renderer.m_context);
  ctx.element->onResize(cmd, {~0u, ~0u});
}

void applyConfigChange(UiVariant& ctx, const std::function<void()>& apply)
{
  // Most fields settle through the renderer's per-frame reads, but the history
  // restart below and the cascades the panels run for their own edits must run
  // here too:
  //   * a DLSS beauty mode crossing the OffAccumulation boundary needs a
  //     pipeline recompile (rgba32f vs rgba16f OUTPUT_IMAGE_TYPE);
  //   * resolution and DLSS-context changes need an onResize;
  //   * light-generation inputs need regenerateLights(), and the vegetation and
  //     terrain-partition toggles need their instances cycled out of the PTLAS.
  Renderer&                       renderer                 = ctx.renderer;
  const ::Dlss::Mode              previousBeauty           = renderer.dlssBeautyMode();
  const lightgen::LightCreateInfo previousLights           = renderer.lightCreateInfo();
  const bool                      showVegetation           = renderer.m_showVegetation;
  const bool                      terrainInGlobalPartition = renderer.m_terrainInGlobalPartition;

  apply();

  // The restored settings include ones whose own controls restart the history
  // (jitter, environment sampling, cloud noise, ...): restart it once for all.
  // frameIndex 0 also rebuilds the PTLAS and the forest partition counters.
  renderer.m_pushConst.frameIndex = 0;

  if(renderer.lightCreateInfo() != previousLights)
  {
    renderer.regenerateLights();
    renderer.populateRtBindings();
  }
  if(renderer.m_showVegetation != showVegetation)
    renderer.m_cycleVegetation = true;
  if(renderer.m_terrainInGlobalPartition != terrainInGlobalPartition)
    renderer.m_cycleTerrain = true;

  // Same deferral as applyDlssBeautyModeChange: the pipelines that exist
  // keep the previous mode until the recompile switches both together.
  if(requestBeautyModeSwitch(ctx, previousBeauty, renderer.dlssBeautyMode()))
    renderer.setDlssBeautyMode(previousBeauty);

  // {~0u, ~0u}: keep the renderer's forced-resolution settings instead of
  // overriding them with the window size.
  dx12::ScopeCommandList cmd(*renderer.m_context);
  ctx.element->onResize(cmd, {~0u, ~0u});
}

void drawResetButton(UiVariant& ctx)
{
  Renderer&      renderer = ctx.renderer;
  ForestElement* element  = ctx.element;
  if(!element || !renderer.m_config)
    return;
  const bool armed = renderer.m_config->hasInitialSnapshot();
  ImGui::BeginDisabled(!armed);
  if(ImGui::Button(ICON_MS_REFRESH " Reset to startup values"))
    applyConfigChange(ctx, [&] { renderer.m_config->resetToInitial(*element); });
  ImGui::EndDisabled();
  tooltip(armed ? "Restore every setting a .nvforest file holds to the value it had when the app started\n"
                  "(the loaded config or built-in defaults; audio: master and bus volumes only)" :
                  "Reset target not yet captured (waiting for renderer init to finish)",
          ImGuiHoveredFlags_AllowWhenDisabled);
}

}  // namespace app_ui::sections

void drawAdvancedWindow(UiVariant& ctx)
{
  if((ctx.hideUiForFullscreen && ctx.hideControlsInFullscreen) || !ctx.showAdvanced)
    return;

  ImGui::Begin("Advanced");

  // Search names and keywords across tabs; the clear button restores all sections.
  ImGui::SetNextItemWidth(220.0f);
  ImGui::InputTextWithHint("##search", ICON_MS_SEARCH " Search parameters", ctx.advancedSearchBuf, sizeof(ctx.advancedSearchBuf));
  ImGui::SameLine();
  if(ImGui::SmallButton(ICON_MS_CLEAR "##clearSearch"))
    ctx.advancedSearchBuf[0] = '\0';
  tooltip("Clear filter");

  // Matching sections link to their owning tabs.
  drawSearchResults(ctx);

  ImGui::Separator();

  // Show the shader-error banner ABOVE the tab bar so it stays visible
  // regardless of which tab is selected -- a compile error on, say,
  // the lighting shaders would otherwise be hidden if the user is on
  // the Forest LOD tab.
  drawShaderErrorNotice(ctx);

  // Wrapping multi-line tab strip (drawWrappingTabBar), used instead of
  // ImGui::BeginTabBar so the labels stay full-length even on narrow
  // windows.  Tabs whose names match s_pendingTabSwitch (set by the
  // search-result click handler) get auto-selected on this frame.
  static const char* kAdvancedTabNames[] = {
      "Forest LOD",
      "Scene & capture",
      "Rendering",
      "Sky & volumetrics",
      "Lighting & tonemap",
      "DLSS",
      "Wind",
#if DXFOREST_ENABLE_AUDIO
      "Audio",
#endif  // DXFOREST_ENABLE_AUDIO
      "Acceleration & memory",
      "Stats",
      "Diagnostics",
  };
  static constexpr int32_t kAdvancedTabCount = sizeof(kAdvancedTabNames) / sizeof(kAdvancedTabNames[0]);
  if(s_pendingTabSwitch != nullptr)
  {
    for(int32_t i = 0; i < kAdvancedTabCount; ++i)
    {
      if(std::strcmp(s_pendingTabSwitch, kAdvancedTabNames[i]) == 0)
      {
        s_activeAdvancedTab = i;
        break;
      }
    }
    s_pendingTabSwitch = nullptr;
  }
  // Which tab is showing, by name.  Comparing names rather than indices
  // keeps the strip above the single place the tab order (including the
  // audio-conditional entry) is decided.
  const auto activeTab = [](const char* name) {
    return s_activeAdvancedTab >= 0 && s_activeAdvancedTab < kAdvancedTabCount
           && std::strcmp(kAdvancedTabNames[s_activeAdvancedTab], name) == 0;
  };

  s_activeAdvancedTab = drawWrappingTabBar("AdvancedTabs", kAdvancedTabNames, kAdvancedTabCount, s_activeAdvancedTab);
  ImGui::Separator();

  // Each tab body is a plain `if` block keyed off the active tab, so
  // only the selected tab's content runs each frame -- same cost
  // structure as ImGui::BeginTabItem (which also short-circuits
  // unselected tabs).
  if(activeTab("Forest LOD"))
  {
    drawPlantsSection(ctx);
    if(advancedSection(ctx, "Forest LOD"))
    {
      drawLodControlSection(ctx);
    }
    if(advancedSection(ctx, "Plant selection"))
    {
      drawPlantSelectionSection(ctx);
    }
  }
  else if(activeTab("Scene & capture"))
  {
    if(advancedSection(ctx, "Player & aircraft"))
    {
      drawPlayerModeSection(ctx);
      ImGui::Separator();
      drawAircraftFleetSection(ctx);
    }
    if(advancedSection(ctx, "Resolution"))
    {
      drawResolutionSection(ctx);
    }
    if(advancedSection(ctx, "Camera"))
    {
      drawCameraSection(ctx);
    }
    if(advancedSection(ctx, "Capture"))
    {
      app_ui::sections::drawSaveImageSection(ctx);
      ImGui::Separator();
      drawVideoCaptureSection(ctx);
      ImGui::Separator();
      drawSaveParametersSection(ctx);
      ImGui::Separator();
      app_ui::sections::drawFullscreenSection(ctx);
    }
    // drawScatteredObjectsSection wraps m_scatteredDx12.onUIRender() (which
    // opens its own CollapsingHeader) and gates it on the search filter.
    drawScatteredObjectsSection(ctx);
  }
  else if(activeTab("Rendering"))
  {
    if(advancedSection(ctx, "Materials"))
    {
      drawMaterialsSection(ctx);
    }
  }
  else if(activeTab("Sky & volumetrics"))
  {
    if(advancedSection(ctx, "Sky"))
    {
      drawSkySection(ctx);
    }
    // drawAtmosphereSection already opens its own CollapsingHeader.
    drawAtmosphereSection(ctx);
  }
  else if(activeTab("Lighting & tonemap"))
  {
    // drawLightingSection opens its own "Lighting" CollapsingHeader and
    // fills it with the exposure / bloom / adaptation / HDR / sky / lights
    // sub-blocks.
    drawLightingSection(ctx);
    if(advancedSection(ctx, "Environment lights"))
    {
      drawEnvironmentLightsSection(ctx);
    }
  }
  else if(activeTab("DLSS"))
  {
    if(advancedSection(ctx, "DLSS"))
    {
      drawDlssSection(ctx);
    }
    if(advancedSection(ctx, "DLSS Frame Generation"))
    {
      drawDlssFrameGenerationSection(ctx);
    }
  }
  else if(activeTab("Wind"))
  {
    // drawWindSection already opens its own CollapsingHeader (Wind);
    // its trailing m_windDx12.onUIRender(...) emits another sub-header.
    drawWindSection(ctx);
  }
  else if(activeTab("Acceleration & memory"))
  {
    drawAccelerationStructureSection(ctx);
    // Terrain tessellation / chunk LOD readouts sit next to the
    // acceleration-structure tuning controls above.
    drawTerrainStatsSection(ctx);
  }
  else if(activeTab("Stats"))
  {
    if(advancedSection(ctx, "Statistics"))
    {
      drawStatsSection(ctx);
    }
    // Acceleration-structure sizes and the memory tracker: diagnostic
    // readouts, so they sit with the rest of the Stats tab rather than with
    // the acceleration tuning knobs.
    drawAccelerationStatsSection(ctx);
  }
  else if(activeTab("Diagnostics"))
  {
    drawDebugSection(ctx);
    drawGamepadSection(ctx);
    drawDlssGDiagnosticsSection(ctx);
  }
#if DXFOREST_ENABLE_AUDIO
  else if(activeTab("Audio"))
  {
    if(advancedSection(ctx, "Audio mix"))
    {
      drawAudioMixSection(ctx);
    }
    if(advancedSection(ctx, "Sound levels"))
    {
      drawSoundLevelsSection(ctx);
    }
    if(advancedSection(ctx, "Ion drive"))
    {
      drawIonDriveSection(ctx);
    }
  }
#endif  // DXFOREST_ENABLE_AUDIO

  // Panel-level Reset button: same helper as Quick controls > Reset, after
  // the tab body and framed by a separator as a panel-wide action.
  ImGui::Separator();
  app_ui::sections::drawResetButton(ctx);

  s_pendingSection = nullptr;
  ImGui::End();
}
