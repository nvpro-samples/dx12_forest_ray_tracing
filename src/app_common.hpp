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

// Shared names, ranges, and validation helpers for startup, configuration, and UI.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <optional>
#include <vector>

#include <glm/glm.hpp>
#include <nvsdk_ngx_defs.h>
#include <nvsdk_ngx_defs_dlssd.h>

#include "terrain_generator.hpp"
#include "input_player.hpp"  // PlayerMode, and AircraftCameraMode through aircraft.hpp

namespace app_common {

// True when the environment variable is set to anything but the empty string
// or a value starting with '0': `FOO=1` enables, `FOO=0` and unset disable.
inline bool envFlagSet(const char* name)
{
  const char* value = std::getenv(name);
  return value != nullptr && value[0] != '\0' && value[0] != '0';
}

// ---- Terrain types ----------------------------------------------------------

// One row per terraingen::TerrainType. `jsonName` is the spelling the config
// uses wherever a section is keyed by terrain type (terrain.materials.<name>,
// audio footsteps / slide sets); `displayName` is the panel label. Ordered
// like the enum so the table can be indexed by a type.
struct TerrainTypeName
{
  terraingen::TerrainType type;
  const char*             jsonName;
  const char*             displayName;
};

inline constexpr TerrainTypeName kTerrainTypeNames[] = {
    {terraingen::eWater, "water", "Water"},
    {terraingen::eGroundWithoutVegetation, "ground", "Ground"},
    {terraingen::eLowVegetation, "lowVegetation", "Low vegetation"},
    {terraingen::eMediumVegetation, "mediumVegetation", "Medium vegetation"},
    {terraingen::eHighVegetation, "highVegetation", "High vegetation"},
    {terraingen::eRoad, "road", "Road"},
    {terraingen::eSnow, "snow", "Snow"},
    {terraingen::eShore, "shore", "Shore"},
    {terraingen::eRock, "rock", "Rock"},
};
static_assert(std::size(kTerrainTypeNames) == static_cast<size_t>(terraingen::eTerrainTypeCount),
              "kTerrainTypeNames must name every terraingen::TerrainType");

constexpr bool terrainTypeNamesInEnumOrder()
{
  for(size_t i = 0; i < std::size(kTerrainTypeNames); ++i)
  {
    if(static_cast<size_t>(kTerrainTypeNames[i].type) != i)
      return false;
  }
  return true;
}
static_assert(terrainTypeNamesInEnumOrder(), "kTerrainTypeNames[i] must describe TerrainType i");

// ---- Slider ranges shared by the panels and the config clamps ---------------

// HDR compositing (Lighting & tonemap > HDR; applyTopLevelSection). The
// defaults: 200 nits matches the SDR-equivalent Windows reference white,
// 1000 nits targets a typical HDR10 display.
inline constexpr float kDefaultHdrPaperWhiteNits = 200.0f;
inline constexpr float kDefaultHdrPeakNits       = 1000.0f;
inline constexpr float kHdrPaperWhiteMinNits = 80.0f;
inline constexpr float kHdrPaperWhiteMaxNits = 400.0f;
inline constexpr float kHdrPeakMinNits       = 100.0f;
inline constexpr float kHdrPeakMaxNits       = 10000.0f;

// GI distance cutoff, meters (Lighting > Lights; applyLightsSection).
inline constexpr float kGiDistanceCutoffMinMeters = 0.0f;
inline constexpr float kGiDistanceCutoffMaxMeters = 500.0f;

// GI max depth slider upper bound, bounces (applyRenderingSection).
inline constexpr int32_t kGiMaxDepthMax = 10;

// Shadow rays per primary hit (Lighting > Lights; applyLightsSection). Each is
// a per-pixel loop iteration in the beauty rgen.
inline constexpr uint32_t kShadowRayBudgetMin = 1;
inline constexpr uint32_t kShadowRayBudgetMax = 16;

// DLSS guide-buffer cleanup (DLSS > Guide buffer cleanup; applyDlssSection).
inline constexpr float kGuideDepthQuantStepsMin    = 1.0f;
inline constexpr float kGuideDepthQuantStepsMax    = 64.0f;
inline constexpr float kGuideNormalStrengthMin     = 0.0f;
inline constexpr float kGuideNormalStrengthMax     = 1.0f;
inline constexpr float kGuideDepthEdgeThresholdMin = 0.001f;
inline constexpr float kGuideDepthEdgeThresholdMax = 0.1f;
inline constexpr float kGuideRoughnessMin          = 0.0f;
inline constexpr float kGuideRoughnessMax          = 1.0f;
inline constexpr float kGuideSpecularAlbedoMin     = 0.0f;
inline constexpr float kGuideSpecularAlbedoMax     = 1.0f;

// Fog (Sky & volumetrics > Atmosphere; applyRenderingSection). |g| must stay
// below 1: the Henyey-Greenstein phase function diverges at 1.
inline constexpr float   kFogAnisotropyMax        = 0.99f;
inline constexpr int32_t kPrimaryRaymarchStepsMin = 1;
inline constexpr int32_t kPrimaryRaymarchStepsMax = 96;  // fog_raymarch.comp.hlsl marches at most 96 steps

// Sky env-map resolutions (Lighting & tonemap > Sky; applyRenderingSection).
// The config accepts only these, so a bad size never reaches image creation.
inline const glm::uvec2      kSkyEnvMapSizes[] = {{512, 256}, {1024, 512}, {2048, 1024}, {4096, 2048}, {8192, 4096}};
inline constexpr const char* kSkyEnvMapSizeLabels[] = {"512x256", "1024x512", "2048x1024", "4096x2048", "8192x4096"};
static_assert(std::size(kSkyEnvMapSizes) == std::size(kSkyEnvMapSizeLabels), "one label per sky env-map size");

inline bool isSupportedSkyEnvMapSize(glm::uvec2 size)
{
  for(const glm::uvec2& s : kSkyEnvMapSizes)
  {
    if(s == size)
      return true;
  }
  return false;
}

// Video capture frame rate (Scene & capture > Capture; applyVideoCaptureSection).
inline constexpr int32_t kVideoCaptureFpsMin = 1;
inline constexpr int32_t kVideoCaptureFpsMax = 240;

// Streamline frame generation (DLSS Frame Generation; applyStreamlineSection).
inline constexpr uint32_t kDynamicResolutionMinPx = 64u;
inline constexpr uint32_t kReflexFrameLimitMaxUs  = 50000u;

// ---- UI name tables ---------------------------------------------------------

// Indexed by PlayerMode.
inline constexpr const char* kPlayerModeNames[] = {"Fly", "Walk", "Aircraft"};
static_assert(std::size(kPlayerModeNames) == static_cast<size_t>(PlayerMode::Aircraft) + 1,
              "kPlayerModeNames must name every PlayerMode, in enum order");

// Indexed by AircraftCameraMode.
inline constexpr const char* kAircraftCameraModeNames[] = {"Chase", "Detached free", "Orbit", "Drone"};
static_assert(std::size(kAircraftCameraModeNames) == static_cast<size_t>(AircraftCameraMode::StaticDrone) + 1,
              "kAircraftCameraModeNames must name every AircraftCameraMode, in enum order");

// ---- Forced-resolution presets ----------------------------------------------

// Index of the preset (Renderer::kSupportedForcedResolutions) with exactly
// this extent, or nullopt when none matches -- a custom resolution.
inline std::optional<size_t> findResolutionPreset(const std::vector<glm::uvec2>& presets, glm::uvec2 extent)
{
  for(size_t i = 0; i < presets.size(); ++i)
  {
    if(presets[i].x == extent.x && presets[i].y == extent.y)
      return i;
  }
  return std::nullopt;
}

// Index of the preset with this height (the --forcedresolution spelling), or
// nullopt when no preset has it.
inline std::optional<size_t> findResolutionPresetByHeight(const std::vector<glm::uvec2>& presets, uint32_t height)
{
  for(size_t i = 0; i < presets.size(); ++i)
  {
    if(presets[i].y == height)
      return i;
  }
  return std::nullopt;
}

// ---- DLSS-RR presets --------------------------------------------------------

// The presets the app exposes: Default, D, E and F. NGX marks G..O "do not
// use", and some driver stacks output black for them.
inline bool isSupportedRrPreset(NVSDK_NGX_RayReconstruction_Hint_Render_Preset preset)
{
  switch(preset)
  {
    case NVSDK_NGX_RayReconstruction_Hint_Render_Preset_Default:
    case NVSDK_NGX_RayReconstruction_Hint_Render_Preset_D:
    case NVSDK_NGX_RayReconstruction_Hint_Render_Preset_E:
    case NVSDK_NGX_RayReconstruction_Hint_Render_Preset_F:
      return true;
    default:
      return false;
  }
}

}  // namespace app_common
