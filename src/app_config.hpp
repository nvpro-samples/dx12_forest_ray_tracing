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

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <tinygltf/json.hpp>

#include "app_common.hpp"
#include "audio_settings.hpp"
#include "terrain_generator.hpp"

class ForestElement;

// appconfig: declarative description of the forest config file the demo
// consumes via --forest.  The file carries the .nvforest extension (see
// kForestConfigExtension below) and its payload is plain JSON; loadFromFile
// rejects any other extension.
// Config holds the parsed values, basePath
// (so all string-valued paths resolve relative to the config file rather
// than CWD), and the original JSON text -- saveAllParameters() uses the
// raw text as a starting point so unknown keys are preserved across
// load/save round-trips.

namespace appconfig {

// The forest configuration file extension.  The payload is still plain
// JSON -- the distinct extension exists only so a forest spec is
// recognizable as one instead of looking like an arbitrary .json file.
//
// This constant drives the file dialogs and the extension stamped onto
// files the app writes.
inline constexpr const char* kForestConfigExtension = ".nvforest";

// nvgui file-dialog filters.  .nvforest leads, so it is what the dialog
// defaults to.
inline constexpr const char* kForestConfigOpenFilter = "NVIDIA forest configuration|*.nvforest|All files|*.*";
inline constexpr const char* kForestConfigSaveFilter = "NVIDIA forest configuration|*.nvforest";

// True when `path` carries the current forest-config extension.  Compared
// case-insensitively: Windows dialogs happily hand back ".NVFOREST".
bool hasForestConfigExtension(const std::filesystem::path& path);

// Load-time keys read by loadFromFile (string paths resolve relative to the
// config file; UI-state sections such as `rendering` or `lights` are handled
// by the applyXxxSection helpers in app_config.cpp):
// - vsync, hdr, hdrCompositing (bool); hdrPaperWhite, hdrPeakNits (float)
// - play (string path); `record` is command-line only, so opening a config
//   can never start overwriting a recording
// - biome (string path to a folder of SpeedTree XML files)
// - aircraft (string path, or object with `model`), scatter, cachePath (string paths)
// - maxPlantsPerHectare{Large,Medium,Small,GroundCover} (float)
// - scatterRadius, scatterCellSize, scatterDensity, scatterMinPixels, scatterScaleVariance,
//   scatterSeed, scatterFrustumOverscan (float/uint; all-lowercase spellings also accepted)
// - forestPtlasMaxInstanceCountPercentage (float, 0-100): share of the estimated max PTLAS instance count to use
// - assetLodding (object): ommSubdivisionLevel, ommScaleFactor, geometricErrorInPixels,
//   animationErrorInPixels, animationSkipErrorInPixels, terrainStampingTexelErrorInPixels,
//   terrainStampingDisplacementErrorInPixels, terrainStampingTextureDensity, referenceViewportHeightInPixels,
//   plantDensityFactor
// - slProjectId, slApplicationId, or streamline.{projectId, applicationId} (snake_case accepted)
// - audio (object): see parseAudioSpec in app_config.cpp
// - terrain.geometry.terrainsizex, terrain.geometry.terrainsizey (float)
// - terrain.geometry.laz (string path to LAZ folder)
// - terrain.geometry.maps object keys: albedo/albedoMap, height/heightMap, normal/normalMap,
//   vegetationDensityThreshold, vegetationDensityScale, vegetationHighLumaThreshold,
//   vegetationMediumLumaThreshold, attributes/attributeMaps (array of attribute maps),
//   lowVegetationDensityMap, mediumVegetationDensityMap, highVegetationDensityMap
//   (optional per-level density maps that override attribute-based vegetation classification)
// - maps.height / heightMap: a path, or {file, format}; format "exr" (also "raw", "float",
//   "float32": heights in meters, the default for .exr) or "normalized" ([0,1] over 1 m)
// - maps.normal / normalMap: a path, or {file, space}; space "opengl" (default) or "dx" / "directx"
// - maps.attributes[] entries: file, channelOrder (rgba, bgra, bgr, argb, abgr), threshold
//   (aliases waterThreshold, water_threshold; used by the water / trail / rock / snow channels),
//   channels.{r,g,b,a}: water, trail / road, vegetation, rock, snow, wet, damaged, dirty
//   (wet / damaged / dirty flag a cell above 0.5); with no channels, G is vegetation
// - aircraft.position ([x, y, z] m) and aircraft.yaw (degrees): startup pose, read only
// - terrain.materials.<type>: a folder string, or an object with `folder` and/or
//   `variants` (an object without `variants` is one texture set); variants or
//   texture keys win over `folder`, whose textures are used only without them
// - terrain.materials.<type>.variants.<name> with basecolor, normal, metallicRoughness, metallic, roughness, opacity,
//   displacement, occlusion (normal maps: green toward +v, world +Z on flat ground)
//   types: water, shore, highVegetation, mediumVegetation, lowVegetation, ground, rock, road, snow

// Default plant counts per hectare for each size class.  Calibrated to land
// the population of a typical 1 km² biome around the worst-case PTLAS
// instance budget while leaving headroom for scattered objects (see
// forestPtlasMaxInstanceCountPercentage).
inline constexpr float kDefaultPlantsPerHectareLarge       = 500.f;
inline constexpr float kDefaultPlantsPerHectareMedium      = 1000.f;
inline constexpr float kDefaultPlantsPerHectareSmall       = 3000.f;
inline constexpr float kDefaultPlantsPerHectareGroundCover = 20000.f;

struct ForestPlantDensity
{
  float large       = kDefaultPlantsPerHectareLarge;
  float medium      = kDefaultPlantsPerHectareMedium;
  float smallPlants = kDefaultPlantsPerHectareSmall;
  float groundCover = kDefaultPlantsPerHectareGroundCover;
};

// Scatter pass defaults.  Radius/cellSize define the world-space tiling that
// drives population density; frustumOverscan keeps just-off-screen instances
// alive so that camera rotation does not pop them in/out.
// ScatteredObjectsDx12 derives its runtime "Target Density (obj/m^2)" -- the
// value the UI slider and the `targetDensity` config key expose -- as
// density / cellSize^2.  These two are chosen so that default works out to
// exactly 3 obj/m^2: a 75% spawn chance on a 0.5 m grid.
inline constexpr float    kDefaultScatterRadiusMeters    = 200.0f;
inline constexpr float    kDefaultScatterCellSizeMeters  = 0.5f;
inline constexpr float    kDefaultScatterDensity         = 0.75f;
inline constexpr float    kDefaultScatterScaleVariance   = 0.5f;
inline constexpr uint32_t kDefaultScatterSeed            = 1337u;
inline constexpr float    kDefaultScatterFrustumOverscan = 1.5f;

struct ScatterSettings
{
  float    radius          = kDefaultScatterRadiusMeters;
  float    cellSize        = kDefaultScatterCellSizeMeters;
  float    density         = kDefaultScatterDensity;
  float    minPixelSize    = 0.0f;
  float    scaleVariance   = kDefaultScatterScaleVariance;
  uint32_t seed            = kDefaultScatterSeed;
  float    frustumOverscan = kDefaultScatterFrustumOverscan;
};

// Asset-lodding defaults.  These are the reference values the LOD selector
// was tuned against; UI sliders move relative to them.
//
// referenceViewportHeightInPixels = 1080: every pixel-space threshold below
//   is expressed for a 1080p framebuffer and rescaled at runtime when the
//   actual viewport differs.
// terrainStampingTextureDensity = 0.4: texels per world-space meter of the terrain
//   LOD texture (its resolution is the terrain extent times this, rounded up
//   to a power of two); larger -> sharper, more memory.
// plantDensityFactor = 0.33: scales the plant densities the LOD bake's memory
//   estimate uses; the scatter still places maxPlantsPerHectare. Changing it
//   rebakes the plant LODs.
// terrainStamping*ErrorInPixels = 4: anything thinner than 4 pixels at the
//   reference viewport falls below visible detail; geometry / displacement
//   below this is skipped or coarsened.
inline constexpr float kDefaultLodOmmSubdivisionLevel                   = 4.f;
inline constexpr float kDefaultLodOmmScaleFactor                        = 5.f;
inline constexpr float kDefaultLodGeoErrorInPixels                      = 1.f;
inline constexpr float kDefaultLodAnimationErrorInPixels                = 4.5f;
inline constexpr float kDefaultLodAnimationSkipErrorInPixels            = 2.5f;
inline constexpr float kDefaultTerrainStampingTexelErrorInPixels        = 4.f;
inline constexpr float kDefaultTerrainStampingDisplacementErrorInPixels = 4.f;
inline constexpr float kDefaultTerrainStampingTextureDensity            = 0.4f;
inline constexpr float kDefaultReferenceViewportHeightInPixels          = 1080.f;
inline constexpr float kDefaultPlantDensityFactor                       = 0.33f;

struct AssetLodSettings
{
  float lodOmmSubdivisionLevel                   = kDefaultLodOmmSubdivisionLevel;
  float lodOmmScaleFactor                        = kDefaultLodOmmScaleFactor;
  float lodGeoErrorInPixels                      = kDefaultLodGeoErrorInPixels;
  float lodAnimationErrorInPixels                = kDefaultLodAnimationErrorInPixels;
  float lodAnimationSkipErrorInPixels            = kDefaultLodAnimationSkipErrorInPixels;
  float terrainStampingTexelErrorInPixels        = kDefaultTerrainStampingTexelErrorInPixels;
  float terrainStampingDisplacementErrorInPixels = kDefaultTerrainStampingDisplacementErrorInPixels;
  float terrainStampingTextureDensity            = kDefaultTerrainStampingTextureDensity;
  float referenceViewportHeightInPixels          = kDefaultReferenceViewportHeightInPixels;
  float plantDensityFactor                       = kDefaultPlantDensityFactor;
};

struct TerrainMaterialTextureSet
{
  std::string baseColor;
  std::string normal;
  std::string metallicRoughness;
  std::string metallic;
  std::string roughness;
  std::string opacity;
  std::string displacement;
  std::string occlusion;
};

struct TerrainMaterialVariant
{
  std::string               name;
  TerrainMaterialTextureSet textures;
};

struct TerrainMaterialType
{
  std::string                         folder;
  std::vector<TerrainMaterialVariant> variants;
};

struct TerrainMaterialTextures
{
  TerrainMaterialType water            = {};
  TerrainMaterialType shore            = {};
  TerrainMaterialType highVegetation   = {};
  TerrainMaterialType mediumVegetation = {};
  TerrainMaterialType lowVegetation    = {};
  TerrainMaterialType ground           = {};
  TerrainMaterialType rock             = {};
  TerrainMaterialType road             = {};
  TerrainMaterialType snow             = {};

  // The slot for a terrain type, so the config parser can fill the named
  // members from the shared terrain-type table (app_common::kTerrainTypeNames).
  TerrainMaterialType& byType(terraingen::TerrainType type)
  {
    switch(type)
    {
      case terraingen::eWater:
        return water;
      case terraingen::eShore:
        return shore;
      case terraingen::eHighVegetation:
        return highVegetation;
      case terraingen::eMediumVegetation:
        return mediumVegetation;
      case terraingen::eLowVegetation:
        return lowVegetation;
      case terraingen::eGroundWithoutVegetation:
        return ground;
      case terraingen::eRock:
        return rock;
      case terraingen::eRoad:
        return road;
      case terraingen::eSnow:
      default:
        return snow;
    }
  }
};

struct Paths
{
  std::string play;
  std::string record;
  std::string biome;
  std::string aircraft;
  std::string scatter;
  std::string cachePath;
};

struct TerrainSettings
{
  bool                       useMapSpec          = false;
  std::string                sourceTerrainFolder = "";
  terraingen::TerrainMapSpec mapSpec             = {};
  TerrainMaterialTextures    materialTextures    = {};
  glm::vec2                  sizeOverride        = {-1.f, -1.f};
};

struct StreamlineSettings
{
  std::string projectId;
  uint32_t    applicationId = 0;
};

// Default share, in percent, of the estimated forest instance budget (item
// pool and PTLAS storage, sized once at load). Lower the top-level .nvforest
// key when the full-density forest does not fit in GPU memory; it has no UI
// control.
inline constexpr float kDefaultForestPtlasMaxInstanceCountPercentage = 100.f;

struct ConfigValues
{
  bool               vSync          = false;
  bool               hdrOutput      = false;
  bool               hdrCompositing = false;
  float              hdrPaperWhite  = app_common::kDefaultHdrPaperWhiteNits;
  float              hdrPeakNits    = app_common::kDefaultHdrPeakNits;
  Paths              paths          = {};
  TerrainSettings    terrain        = {};
  ForestPlantDensity forest         = {};
  ScatterSettings    scatter        = {};
  AssetLodSettings   assetLodding   = {};
  StreamlineSettings streamline     = {};
  // The scene's sound. Populated by loadFromFile (paths resolve against the
  // config's own directory, like every other asset); the volume fields are
  // the only part the UI writes back, via applyAudioSection/saveAudioSection.
  audio::Settings audio                                 = {};
  float           forestPtlasMaxInstanceCountPercentage = kDefaultForestPtlasMaxInstanceCountPercentage;
};

class Config
{
public:
  bool                         loadFromFile(const std::filesystem::path& path);
  bool                         isLoaded() const { return m_loaded; }
  const std::filesystem::path& basePath() const { return m_basePath; }
  // The loaded config file; empty when none was loaded.
  const std::filesystem::path& filePath() const { return m_filePath; }

  const ConfigValues&       values() const { return m_values; }
  ConfigValues&             valuesMutable() { return m_values; }
  const Paths&              paths() const { return m_values.paths; }
  const TerrainSettings&    terrain() const { return m_values.terrain; }
  const ForestPlantDensity& forest() const { return m_values.forest; }
  const AssetLodSettings&   assetLodding() const { return m_values.assetLodding; }
  const audio::Settings&    audio() const { return m_values.audio; }

  void applyUiParameters(ForestElement& element) const;

  // Re-applies the sections the renderer init overwrites (scatteredObjects:
  // ScatteredObjectsDx12::init derives its runtime radius and density from the
  // top-level scatter keys). Call once the loader has finished.
  void applyPostInitSections(ForestElement& element) const;

  bool saveAllParameters(const ForestElement& element, const std::filesystem::path& path) const;

  // Snapshot the current UI-mutable state as the "initial value" a Reset
  // button restores: every saveXxxSection helper runs into an in-memory JSON
  // tree, kept parsed so a Reset never re-tokenizes.  The caller picks the
  // moment (the first frame of onUIRender, once configureRendererFromConfig
  // and applyUiParameters have both run and no user input has mutated state).
  void captureInitialSnapshot(const ForestElement& element);

  // Re-apply the snapshot captured by captureInitialSnapshot; no-op without
  // one.  Call it through app_ui::sections::applyConfigChange, which restarts
  // the history and runs the cascades the panels run for their own edits (light
  // regeneration, PTLAS cycling, the DLSS-mode recompile, onResize).
  void resetToInitial(ForestElement& element) const;
  bool hasInitialSnapshot() const { return !m_initialSnapshot.is_null() && !m_initialSnapshot.empty(); }
  const nlohmann::json& initialSnapshot() const { return m_initialSnapshot; }

  // Apply a partial config tree to the running scene through the same section readers
  // as resetToInitial. Returns the dotted paths of the keys no reader looked up.
  std::vector<std::string> applyOverrides(const nlohmann::json& overrides, ForestElement& element) const;

  const StreamlineSettings& streamline() const { return m_values.streamline; }

private:
  void resetDefaults();

  // Inner of applyUiParameters / resetToInitial: dispatch every
  // applyXxxSection helper given an already-parsed JSON tree.  Public
  // applyUiParameters parses m_rawJsonContent (the user's original
  // JSON file) and calls this; resetToInitial passes m_initialSnapshot
  // (built by captureInitialSnapshot from the live element).
  void applyAllSections(const nlohmann::json& root, ForestElement& element) const;

  // Mirror of applyAllSections for the save direction: run every
  // saveXxxSection helper into `root`, in the same order.  saveAllParameters
  // writes the result to a file; captureInitialSnapshot keeps it in memory.
  void saveAllSections(nlohmann::json& root, const ForestElement& element) const;

  // Section helpers used by applyUiParameters / saveAllParameters.  Each pair
  // (applyXxxSection / saveXxxSection) is responsible for one top-level JSON
  // object and is kept physically adjacent in the .cpp so the load/save mirror
  // is obvious at a glance.  applyTopLevelSection is a partial counterpart: it
  // restores vsync and the HDR compositing knobs, but hdr /
  // forestPtlasMaxInstanceCountPercentage / assetLodding are consumed once at
  // startup and cannot be re-applied to a running scene.
  void applyTopLevelSection(const nlohmann::json& root, ForestElement& element) const;
  void saveTopLevelSection(nlohmann::json& root, const ForestElement& element) const;

  void applyRenderModeSection(const nlohmann::json& root, ForestElement& element) const;
  void saveRenderModeSection(nlohmann::json& root, const ForestElement& element) const;

  void applyEnvironmentSection(const nlohmann::json& root, ForestElement& element) const;
  void saveEnvironmentSection(nlohmann::json& root, const ForestElement& element) const;

  void applyLightsSection(const nlohmann::json& root, ForestElement& element) const;
  void saveLightsSection(nlohmann::json& root, const ForestElement& element) const;

  void applyLodControlSection(const nlohmann::json& root, ForestElement& element) const;
  void saveLodControlSection(nlohmann::json& root, const ForestElement& element) const;

  void applyRenderingSection(const nlohmann::json& root, ForestElement& element) const;
  void saveRenderingSection(nlohmann::json& root, const ForestElement& element) const;

  void applyAnimationSection(const nlohmann::json& root, ForestElement& element) const;
  void saveAnimationSection(nlohmann::json& root, const ForestElement& element) const;

  void applyWindSection(const nlohmann::json& root, ForestElement& element) const;
  void saveWindSection(nlohmann::json& root, const ForestElement& element) const;

  void applyVisibilitySection(const nlohmann::json& root, ForestElement& element) const;
  void saveVisibilitySection(nlohmann::json& root, const ForestElement& element) const;

  void applyScatteredObjectsSection(const nlohmann::json& root, ForestElement& element) const;
  void saveScatteredObjectsSection(nlohmann::json& root, const ForestElement& element) const;

  void applyAccelerationStructureSection(const nlohmann::json& root, ForestElement& element) const;
  void saveAccelerationStructureSection(nlohmann::json& root, const ForestElement& element) const;

  void applyResolutionSection(const nlohmann::json& root, ForestElement& element) const;
  void saveResolutionSection(nlohmann::json& root, const ForestElement& element) const;

  void applyDlssSection(const nlohmann::json& root, ForestElement& element) const;
  void saveDlssSection(nlohmann::json& root, const ForestElement& element) const;
  void applyStreamlineSection(const nlohmann::json& root, ForestElement& element) const;
  void saveStreamlineSection(nlohmann::json& root, const ForestElement& element) const;

  void applyAircraftFleetSection(const nlohmann::json& root, ForestElement& element) const;
  void saveAircraftFleetSection(nlohmann::json& root, const ForestElement& element) const;

  void applyGamepadSection(const nlohmann::json& root, ForestElement& element) const;
  void saveGamepadSection(nlohmann::json& root, const ForestElement& element) const;

  void applyPlayerSection(const nlohmann::json& root, ForestElement& element) const;
  // Apply-only, like the aircraft pose: a save counterpart would pin every
  // user-saved config to wherever the camera happened to be at the time.
  void applyCameraSection(const nlohmann::json& root, ForestElement& element) const;
  void savePlayerSection(nlohmann::json& root, const ForestElement& element) const;

  void applyAircraftSection(const nlohmann::json& root, ForestElement& element) const;
  void saveAircraftSection(nlohmann::json& root, const ForestElement& element) const;

  // Volumes only. The clip lists are load-time content, not UI state: a
  // "save my current look" must not rewrite the scene's sound design, and
  // re-applying a clip list to a running AudioSystem would mean reopening the
  // device mid-frame.
#if DXFOREST_ENABLE_AUDIO
  void applyAudioSection(const nlohmann::json& root, ForestElement& element) const;
  void saveAudioSection(nlohmann::json& root, const ForestElement& element) const;
#endif  // DXFOREST_ENABLE_AUDIO

  void applyVideoCaptureSection(const nlohmann::json& root, ForestElement& element) const;
  void saveVideoCaptureSection(nlohmann::json& root, const ForestElement& element) const;

  void applyFullscreenSection(const nlohmann::json& root, ForestElement& element) const;
  void saveFullscreenSection(nlohmann::json& root, const ForestElement& element) const;

  ConfigValues          m_values = {};
  bool                  m_loaded = false;
  std::filesystem::path m_basePath;
  std::filesystem::path m_filePath;
  std::string           m_rawJsonContent;
  // Filled by captureInitialSnapshot, consumed by resetToInitial.  Kept as a
  // parsed json tree so Reset never re-tokenizes.  Empty until the first
  // capture.
  nlohmann::json m_initialSnapshot;
};

}  // namespace appconfig
