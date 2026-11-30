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

// Application entry point. runApplication() calls six steps in order, one
// helper each (see the "Step N" comments below):
//   1. parseCommandLineAndLoadConfig: CLI / JSON config (appconfig::Config).
//   2. initDeviceContext: dx12::Context (adapter, device, direct queue,
//      feature table).
//   3. initApplicationStreamlineAndNgx: Streamline (slInit + slSetD3DDevice,
//      and the DXGI factory proxy the swapchain is created from), then the
//      descriptor heap and dxapp::Application, then NGX.
//   4. configureRendererFromConfig: CLI / JSON state into Renderer fields.
//   5. registerElementsAndRun: IAppElements (default menu, FG-aware title,
//      profiler, ForestElement) and the main loop; ForestElement initializes
//      the Renderer on its loader thread.
//   6. teardownApp: application.deinit() drives ForestElement::onDetach ->
//      Renderer::deinit (which releases DLSS-RR through the still-loaded SL
//      interposer), then ngxContext.deinit(), the descriptor heap and the
//      dx12::Context. NGX features must be released while the SL interposer
//      is loaded, and sl.interposer.dll is never unloaded because later
//      D3D12 / DXGI calls still route through its hooked thunks.
//
// main() is a thin shim over runApplication(). Shared mutable state is held
// in the local RunApp stack object, so lifetimes stay scoped to the run.

#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <GLFW/glfw3.h>
#include <nvdx12app/elem_default_menu.hpp>
#include <nvdx12app/elem_logger.hpp>
#include <nvdx12/check_error.hpp>
#include <nvdx12app/elem_profiler.hpp>
#include <nvgui/file_dialog.hpp>
#include <nvutils/camera_manipulator.hpp>
#include <nvutils/file_operations.hpp>
#include <nvutils/logger.hpp>
#include <nvutils/parameter_parser.hpp>
#include <nvutils/parameter_registry.hpp>
#include <nvutils/timers.hpp>

#include "dx12/dx12_application.hpp"
#include "dx12/dx12_context.hpp"
#include "dx12/dx12_descriptor_heap.hpp"

#include "app_common.hpp"
#include "app_config.hpp"
#include "bench_mode.hpp"
#include "app_resources.hpp"
#include "camera_path.hpp"
#include "capture_recording.hpp"
#include "elem_fg_title.hpp"
#include "fatal_error_log.hpp"
#include "forest_element.hpp"
#include "forest_generator.hpp"
#include "input_mouse_keyboard.hpp"
#include "loading_screen.hpp"
#include "renderer.hpp"
#include "scene.hpp"
#include "terrain_generator.hpp"
#include "upscale_dlss.hpp"
#include "upscale_streamline.hpp"

// Agility SDK exports: D3D12.dll loads D3D12Core.dll of this version from
// the folder next to the executable instead of the system runtime.
extern "C" {
__declspec(dllexport) extern const UINT  D3D12SDKVersion = DXFOREST_D3D12_SDK_VERSION;
__declspec(dllexport) extern const char* D3D12SDKPath    = ".\\D3D12\\";
}

extern std::shared_ptr<nvutils::CameraManipulator> g_cameraManip;
extern nvutils::ProfilerManager                    g_profilerManager;

namespace {

// Hide menus and their shortcuts during loading and when fullscreen hides the UI.
// Closing the window remains available to cancel loading.
class UiGatedDefaultMenu : public nvdx12app::ElementDefaultMenu
{
public:
  using HideUiFn = std::function<bool()>;
  explicit UiGatedDefaultMenu(HideUiFn hideUi)
      : m_hideUi(std::move(hideUi))
  {
  }
  void onAttach(nvdx12app::Application* app) override
  {
    m_window = app->getWindowHandle();
    nvdx12app::ElementDefaultMenu::onAttach(app);
  }
  void onUIMenu() override
  {
    if(m_hideUi && m_hideUi())
      return;
    // Where Q is a movement key (AZERTY's strafe left), Ctrl+Q would quit while
    // descending and strafing: the lock hides Q from the menu's shortcut this
    // frame; File > Exit stays.
    if(isMovementLetter(m_window, ImGuiKey_Q))
      ImGui::SetKeyOwner(ImGuiKey_Q, ImGui::GetID("##movementQ"), ImGuiInputFlags_LockThisFrame);
    nvdx12app::ElementDefaultMenu::onUIMenu();
  }

private:
  HideUiFn    m_hideUi;
  GLFWwindow* m_window = nullptr;
};

// Apply the same visibility gate to profiler menus and windows.
class UiGatedProfiler : public nvdx12app::ElementProfiler
{
public:
  using HideUiFn = std::function<bool()>;
  UiGatedProfiler(nvutils::ProfilerManager*                                 profiler,
                  std::shared_ptr<nvdx12app::ElementProfiler::ViewSettings> defaultViewSettings,
                  HideUiFn                                                  hideUi)
      : nvdx12app::ElementProfiler(profiler, std::move(defaultViewSettings))
      , m_hideUi(std::move(hideUi))
  {
  }
  void onUIMenu() override
  {
    if(m_hideUi && m_hideUi())
      return;
    nvdx12app::ElementProfiler::onUIMenu();
  }
  void onUIRender() override
  {
    if(m_hideUi && m_hideUi())
      return;
    nvdx12app::ElementProfiler::onUIRender();
  }

private:
  HideUiFn m_hideUi;
};

// Stock logger element whose window and menu entry are hidden, like the
// profiler's, while the loading overlay is up and while fullscreen hides the UI.
class UiGatedLogger : public nvdx12app::ElementLogger
{
public:
  using HideUiFn = std::function<bool()>;

  UiGatedLogger(bool show, HideUiFn hideUi)
      : nvdx12app::ElementLogger(show)
      , m_hideUi(std::move(hideUi))
  {
  }

  void onUIRender() override
  {
    if(m_hideUi && m_hideUi())
      return;
    nvdx12app::ElementLogger::onUIRender();
  }

  void onUIMenu() override
  {
    if(m_hideUi && m_hideUi())
      return;
    nvdx12app::ElementLogger::onUIMenu();
  }

private:
  HideUiFn m_hideUi;
};

std::thread::id s_mainThreadId;

// Set while Application::run() drives frames.
ForestElement* s_runningElement = nullptr;

// NVDX12_CHECK callback, run after the error is logged. A worker-thread failure
// (the loader) exits with code 3. On the main thread the running video capture
// is finalized first (the element teardown never runs, and the frames encoded
// so far stay a playable file), then the process ends with _Exit(1): exit()
// would run static destructors (logger, loading screen, camera) while the
// loader thread may still use them.
void onD3D12CheckFailure(HRESULT /*result*/)
{
  if(std::this_thread::get_id() != s_mainThreadId)
    fatalerrorlog::fatal("Direct3D 12 call failed on a worker thread");
  if(s_runningElement != nullptr)
    s_runningElement->m_videoCaptureSystem.capture.stop();
  std::fflush(nullptr);
  std::_Exit(EXIT_FAILURE);
}

// The forest configuration that ships with the executable: the first
// .nvforest found in <exe dir>/assets, which is the layout package.py
// produces.  Loaded when the command line names none, so an installed build
// starts straight into its own scene instead of asking; absent, the caller
// falls back to the file dialog.
//
// "First" is by sorted filename rather than directory order, so a package
// that happens to hold several configs picks the same one on every machine
// instead of whatever the filesystem enumerates first.
std::optional<std::filesystem::path> findBundledForestConfigPath()
{
  std::error_code             ec;
  const std::filesystem::path exeDir = nvutils::getExecutablePath().parent_path();
  if(exeDir.empty())
    return std::nullopt;

  const std::filesystem::path assetsDir = exeDir / "assets";
  if(!std::filesystem::is_directory(assetsDir, ec))
    return std::nullopt;

  std::optional<std::filesystem::path> best;
  for(const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(assetsDir, ec))
  {
    if(!entry.is_regular_file(ec) || !appconfig::hasForestConfigExtension(entry.path()))
      continue;
    if(!best.has_value() || entry.path().filename() < best->filename())
      best = entry.path();
  }

  if(!best.has_value())
    return std::nullopt;

  LOGI("Using the forest configuration bundled with the executable: %s\n", nvutils::utf8FromPath(*best).c_str());
  return best;
}

// Open the config dialog after the first splash frame, with the application as owner.
std::optional<std::filesystem::path> promptForForestConfig(GLFWwindow* owner)
{
  // Exclude user browsing time without discarding device and Streamline startup time.
  const std::chrono::steady_clock::time_point dialogOpened = std::chrono::steady_clock::now();
  const std::filesystem::path                 selected =
      nvgui::windowOpenFileDialog(owner, "Choose a forest configuration", appconfig::kForestConfigOpenFilter);
  LoadingScreen::excludeFromStartup(std::chrono::duration<double>(std::chrono::steady_clock::now() - dialogOpened).count());

  if(selected.empty())
    return std::nullopt;
  return selected;
}

std::string uppercaseAscii(std::string s)
{
  for(char& c : s)
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return s;
}

// Accepts a preset name or its NGX enum value; nullopt for anything
// app_common::isSupportedRrPreset rejects.
std::optional<NVSDK_NGX_RayReconstruction_Hint_Render_Preset> parseRrPresetArgument(const std::string& value)
{
  if(value.empty())
    return std::nullopt;

  std::optional<NVSDK_NGX_RayReconstruction_Hint_Render_Preset> preset;
  const std::string                                             upper = uppercaseAscii(value);
  if(upper == "DEFAULT")
    preset = NVSDK_NGX_RayReconstruction_Hint_Render_Preset_Default;
  else if(upper.size() == 1 && upper[0] >= 'A' && upper[0] <= 'O')
    preset = static_cast<NVSDK_NGX_RayReconstruction_Hint_Render_Preset>(1 + (upper[0] - 'A'));
  else
  {
    try
    {
      size_t parsedChars = 0;
      int    rawValue    = std::stoi(value, &parsedChars, 0);
      if(parsedChars == value.size() && rawValue >= 0)
        preset = static_cast<NVSDK_NGX_RayReconstruction_Hint_Render_Preset>(rawValue);
    }
    catch(...)
    {
    }
  }

  if(preset.has_value() && !app_common::isSupportedRrPreset(*preset))
    return std::nullopt;
  return preset;
}

// Stack-resident state shared between the runApplication() phase helpers.
// Lifetimes are scoped to a single application run; nothing here is
// global. teardownApp releases the members explicitly in the required order.
struct RunApp
{
  // ---- D3D12 / app skeleton ----
  dx12::Context                ctx;
  dx12::ContextInitInfo        ctxSetup;
  dx12::DescriptorHeapManager  heap;
  dxapp::ApplicationCreateInfo appInfo;
  dxapp::Application           application;

  // ---- Configuration ----
  nvutils::ParameterRegistry         parameterRegistry;
  std::filesystem::path              forestConfigPath;
  std::shared_ptr<appconfig::Config> appConfig = std::make_shared<appconfig::Config>();
  // The D3D12 debug layer. Debug builds opt in, everything else opts out:
  // the layer validates every API call and every barrier, which is the wrong
  // trade for a Release run and outright expensive for a long soak.
  // --validation 0/1 overrides either way.
#ifdef NDEBUG
  bool debugLayer = false;
#else
  bool debugLayer = true;
#endif
  // Set only by --allowdegraded: run with a regular TLAS and no terrain when
  // the device lacks partitioned TLAS / clusters instead of exiting.
  bool allowDegraded = false;
  // DRED breadcrumbs and page faults name the operation a device removal
  // happened in; their cost is below the run-to-run noise of the frame time.
  // --dred 0 turns them off.
  bool    dred              = true;
  int32_t forcedResolution  = -1;
  int32_t dumpPngFrequency  = 0;
  int32_t dumpPngStartFrame = 0;
  int32_t dumpPngEndFrame   = std::numeric_limits<int32_t>::max();
  // Set only by --nocamerabounds. Stays false when the switch is absent, which
  // is what lets the override be applied after the JSON config without
  // clobbering a `player.restrictToTerrainBounds` the config asked for.
  bool                  disableCameraTerrainBounds = false;
  std::filesystem::path videoCapturePath;
  std::string           rrPresetArg;
  bool                  playbackMode = false;
  // --bench spec and its optional output override; `bench` is the parsed spec.
  std::filesystem::path      benchSpecPath;
  std::filesystem::path      benchOutputPath;
  std::shared_ptr<BenchMode> bench;
  // Validated forms of --rrpreset / --forcedresolution, checked with the
  // other switches before the device exists, so a bad value has nothing to
  // tear down; configureRendererFromConfig applies them.
  std::optional<NVSDK_NGX_RayReconstruction_Hint_Render_Preset> rrPreset;
  std::optional<glm::uvec2>                                     forcedFinalResolution;
  bool helpRequested = false;  // --help / -h: print the switches and exit with 0

  // Set when the run was launched with no arguments, so the config is picked
  // from a dialog raised on the first painted frame instead of before any
  // window exists.
  bool deferredConfigDialog = false;
  bool parametersRegistered = false;

  // ---- Streamline ----
  bool streamlineEnabled = false;

  // ---- NGX / DLSS ----
  NgxContext ngxContext;
  bool       dlssSupported  = true;
  bool       ngxInitialized = false;  // gates ngxContext.deinit() independently of dlssSupported

  // ---- Application elements registered with `application` ----
  std::shared_ptr<ForestElement> appElement;
  std::shared_ptr<UiGatedLogger> loggerElement;
};

// Step 1: parse CLI, load the selected or bundled config, then reapply CLI overrides.
// configPathCandidate is supplied by the deferred chooser; startup passes nullopt.
// With no arguments or bundled config, selection waits for the first painted frame.
// The deferred chooser cannot change HDR or Streamline/NGX identity after initialization.
int32_t parseCommandLineAndLoadConfig(int32_t argc, char** argv, RunApp& app, const std::optional<std::filesystem::path>& configPathCandidate)
{
  // Help is available even when the selected or bundled configuration is invalid.
  for(int32_t i = 1; i < argc; ++i)
  {
    if(argv[i] != nullptr && (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0))
    {
      app.helpRequested = true;
      break;
    }
  }

  appconfig::ConfigValues&    configValuesMutable = app.appConfig->valuesMutable();
  appconfig::Paths&           configPaths         = configValuesMutable.paths;
  appconfig::TerrainSettings& terrainSettings     = configValuesMutable.terrain;
  appconfig::ScatterSettings& scatterSettings     = configValuesMutable.scatter;
  app.appInfo.vSync                               = configValuesMutable.vSync;

  // Register once: loading resets Config values in place, preserving destination addresses.
  if(!app.parametersRegistered)
  {
    app.parametersRegistered = true;

    app.parameterRegistry.add({.name = "vsync", .help = "Enable or disable V-Sync"}, &app.appInfo.vSync);
    // Accept a bare .nvforest path as well as --forest/-f.
    app.parameterRegistry.add({.name = "forest",
                               .help = "Path to a forest configuration file (.nvforest; JSON payload); may also be given as a bare path with no switch",
                               .shortName = "f"},
                              {appconfig::kForestConfigExtension}, &app.forestConfigPath);
    app.parameterRegistry.add({.name = "play", .help = "Play a camera path previously recorded with --record"},
                              &configPaths.play);
    app.parameterRegistry.add({.name = "record", .help = "Record a camera path to this file"}, &configPaths.record);
    app.parameterRegistry.add({.name = "biome", .help = "Path to a folder containing SpeedTree XML files"}, &configPaths.biome);
    app.parameterRegistry.add({.name = "terrain", .help = "Path to a folder containing LAZ terrain files, or \"procedural\" for a flat debug terrain"},
                              &terrainSettings.sourceTerrainFolder);
    app.parameterRegistry.add({.name = "terrainsizex", .help = "Terrain width in meters; required with --terrain procedural or no terrain source"},
                              &terrainSettings.sizeOverride.x);
    app.parameterRegistry.add({.name = "terrainsizey", .help = "Terrain length in meters; required with --terrain procedural or no terrain source"},
                              &terrainSettings.sizeOverride.y);
    app.parameterRegistry.add({.name = "aircraft", .help = "Path to a glTF / GLB file for the aircraft model"},
                              &configPaths.aircraft);
    app.parameterRegistry.add({.name = "scatter", .help = "GLTF/GLB file, or folder of models (terrain-type subfolders)"},
                              &configPaths.scatter);
    app.parameterRegistry.add({.name = "scatterradius", .help = "Scatter radius in meters"}, &scatterSettings.radius);
    app.parameterRegistry.add({.name = "scattercellsize", .help = "Scatter grid cell size in meters"}, &scatterSettings.cellSize);
    app.parameterRegistry.add({.name = "scatterdensity", .help = "Spawn probability per cell (0-1)"}, &scatterSettings.density);
    app.parameterRegistry.add({.name = "scatterminpixels", .help = "Minimum on-screen size in pixels for visibility"},
                              &scatterSettings.minPixelSize);
    app.parameterRegistry.add({.name = "scatterscalevariance", .help = "Random scale variation (0-1)"}, &scatterSettings.scaleVariance);
    app.parameterRegistry.add({.name = "scatterseed", .help = "Scatter random seed"}, &scatterSettings.seed);
    app.parameterRegistry.add({.name = "scatterfrustumoverscan", .help = "Frustum overscan multiplier"},
                              &scatterSettings.frustumOverscan);
    app.parameterRegistry.add({.name = "pngdumpfreq", .help = "Dump PNG images of the playback frames that are multiples of N (playback only)"},
                              &app.dumpPngFrequency);
    app.parameterRegistry.add({.name = "pngdumpstart", .help = "Playback frames before it are not dumped; dumps stay on multiples of --pngdumpfreq (default 0)"},
                              &app.dumpPngStartFrame);
    app.parameterRegistry.add({.name = "pngdumpend", .help = "Playback frames after it are not dumped (default unbounded)"},
                              &app.dumpPngEndFrame);
    app.parameterRegistry.add({.name = "videocapture", .help = "Record rendered output to an MP4 video file", .shortName = "vc"},
                              &app.videoCapturePath);
    app.parameterRegistry.add({.name = "bench", .help = "Run the A/B benchmark described by this JSON file, then exit"},
                              &app.benchSpecPath);
    app.parameterRegistry.add({.name = "benchout", .help = "Per-frame CSV path for --bench (overrides the spec's output)"},
                              &app.benchOutputPath);
    app.parameterRegistry.add({.name = "rrpreset", .help = "DLSS Ray Reconstruction preset: Default, D, E, F, or the matching NGX enum value"},
                              &app.rrPresetArg);
    app.parameterRegistry.add({.name = "headless", .help = "Enable or disable headless mode (playback or benchmark mode only)"},
                              &app.appInfo.headless);
    app.parameterRegistry.add({.name = "forcedresolution",
                               .help = "Force the final render resolution by height: 720, 1080, 1440, 1620 or 2160 (-1 to disable)"},
                              &app.forcedResolution);
    app.parameterRegistry.add({.name = "validation", .help = "Enable or disable the D3D12 debug layer (default: on in Debug builds only)"},
                              &app.debugLayer);
    app.parameterRegistry.add({.name = "allowdegraded", .help = "Run with a regular TLAS and no terrain when the device lacks partitioned TLAS / clusters instead of exiting"},
                              &app.allowDegraded, true);
    app.parameterRegistry.add({.name = "dred", .help = "Enable or disable DRED breadcrumbs and page-fault reports for device removals"},
                              &app.dred);
    // Flag form (no value): the trigger-value overload forces true when the
    // switch is present and leaves the field alone otherwise.
    app.parameterRegistry.add({.name = "nocamerabounds",
                               .help = "Let the Fly/Walk camera leave the terrain footprint instead of being clamped to it"},
                              &app.disableCameraTerrainBounds, true);
  }

  nvutils::ParameterParser cli(nvutils::utf8FromPath(nvutils::getExecutablePath().stem()));
  cli.add(app.parameterRegistry);
  if(app.helpRequested)
  {
    cli.printHelp();
    return 0;
  }

  // Use the registered parser for selection so repeated options, bare paths, and
  // --configfile all follow the same precedence and argument boundaries.
  cli.parse(argc, argv);
  std::optional<std::filesystem::path> selectedConfig = configPathCandidate;
  if(cli.wasParsed("forest"))
    selectedConfig = app.forestConfigPath;
  else if(!selectedConfig.has_value())
    selectedConfig = findBundledForestConfigPath();

  app.deferredConfigDialog = (argc <= 1) && !selectedConfig.has_value();
  const bool preDialogPass = app.deferredConfigDialog;
  if(selectedConfig.has_value())
  {
    app.forestConfigPath                     = selectedConfig.value();
    std::filesystem::path resolvedConfigPath = app.forestConfigPath;
    if(resolvedConfigPath.is_relative())
      resolvedConfigPath = std::filesystem::current_path() / resolvedConfigPath;
    if(!app.appConfig->loadFromFile(resolvedConfigPath))
      return 1;

    app.appInfo.vSync = configValuesMutable.vSync;
    cli.parse(argc, argv);
    // --terrain replaces the config's terrain source, terrain maps included. The
    // maps' physical size goes with them unless --terrainsizex/y set one.
    if(terrainSettings.useMapSpec && cli.wasParsed("terrain"))
    {
      LOGI("--terrain replaces the terrain maps of the configuration\n");
      terrainSettings.useMapSpec = false;
      if(!cli.wasParsed("terrainsizex") && !cli.wasParsed("terrainsizey"))
        terrainSettings.sizeOverride = {-1.f, -1.f};
    }
  }

  app.playbackMode = !configPaths.play.empty();

  if(!app.benchSpecPath.empty() && !preDialogPass)
  {
    if(app.playbackMode || !configPaths.record.empty() || !app.videoCapturePath.empty() || app.dumpPngFrequency >= 1)
    {
      LOGE("--bench cannot be combined with --play, --record, --videocapture or --pngdumpfreq (or a config 'play' key).\n");
      return 1;
    }
    app.bench = BenchMode::load(app.benchSpecPath, app.benchOutputPath);
    if(!app.bench)
      return 1;
  }

  // Must precede anything that computes a cache key: asset paths hash relative to
  // the config file, so a content pack keeps its cache when it moves.
  scene::setAssetPathHashBase(app.appConfig->basePath());

  if(!configPaths.cachePath.empty())
  {
    forestgen::setForestAssetCachePath(configPaths.cachePath);
    terraingen::setTerrainAssetCachePath(configPaths.cachePath);
  }

  if(app.appInfo.headless)
  {
    if(!app.playbackMode && !app.bench)
    {
      LOGE("Running in headless mode is only supported in playback or benchmark mode.\n");
      return 1;
    }
    app.appInfo.headlessFrameCount = INT_MAX;
  }

  if(!app.rrPresetArg.empty())
  {
    app.rrPreset = parseRrPresetArgument(app.rrPresetArg);
    if(!app.rrPreset.has_value())
    {
      LOGE("Unsupported DLSS-RR preset '%s'. Use Default, D, E or F (or the matching NGX enum value).\n",
           app.rrPresetArg.c_str());
      return 1;
    }
  }

  // --forcedresolution names a preset by its height; -1 (the default) leaves
  // the renderer's own choice alone.  Any other value that matches no preset
  // -- 0 included -- is an error, like every other unsupported height.
  if(app.forcedResolution != -1)
  {
    const auto& presets = Renderer::kSupportedForcedResolutions;
    const std::optional<size_t> preset = app_common::findResolutionPresetByHeight(presets, uint32_t(app.forcedResolution));
    if(!preset.has_value())
    {
      LOGE("Unsupported forced resolution %d (720, 1080, 1440, 1620 or 2160)\n", app.forcedResolution);
      return 1;
    }
    app.forcedFinalResolution = presets[*preset];
  }

  // -1 keeps the source extent; explicit dimensions must be finite and positive.
  const bool sizeXProvided = terrainSettings.sizeOverride.x != -1.f;
  const bool sizeYProvided = terrainSettings.sizeOverride.y != -1.f;
  if((sizeXProvided && (!std::isfinite(terrainSettings.sizeOverride.x) || terrainSettings.sizeOverride.x <= 0.f))
     || (sizeYProvided && (!std::isfinite(terrainSettings.sizeOverride.y) || terrainSettings.sizeOverride.y <= 0.f)))
  {
    LOGE(
        "Terrain size (--terrainsizex / --terrainsizey or terrain.geometry.terrainsizex / terrainsizey) must be finite "
        "and positive, got %g x %g\n",
        terrainSettings.sizeOverride.x, terrainSettings.sizeOverride.y);
    return 1;
  }

  if(!std::isfinite(scatterSettings.radius) || !std::isfinite(scatterSettings.cellSize)
     || !std::isfinite(scatterSettings.density) || !std::isfinite(scatterSettings.minPixelSize)
     || !std::isfinite(scatterSettings.scaleVariance) || !std::isfinite(scatterSettings.frustumOverscan))
  {
    LOGE("Scatter radius, cell size, density, minimum pixel size, scale variance and frustum overscan must be finite\n");
    return 1;
  }

  // Only meaningful once a terrain source is actually known. On the
  // pre-dialog pass of the deferred path there is no config yet, so
  // sourceTerrainFolder is still empty and this would reject the run for
  // "no terrain size" before the user has even been asked which forest to
  // open. The pass that carries the chosen config runs the check for real.
  if(!preDialogPass && !terrainSettings.useMapSpec
     && (terrainSettings.sourceTerrainFolder.empty() || terrainSettings.sourceTerrainFolder == "procedural"))
  {
    if(terrainSettings.sizeOverride.x <= 0.f || terrainSettings.sizeOverride.y <= 0.f)
    {
      if(cli.wasParsed("terrain"))
        LOGE(
            "--terrain needs --terrainsizex and --terrainsizey (meters) for the flat debug terrain: it replaces the "
            "configuration's terrain, size included\n");
      else if(app.appConfig && app.appConfig->isLoaded())
        LOGE(
            "'%s' names no terrain: add terrain.geometry (laz or maps), or terrain.geometry.terrainsizex / "
            "terrainsizey for the flat debug terrain\n",
            nvutils::utf8FromPath(app.appConfig->filePath()).c_str());
      else
        LOGE(
            "No terrain source: pass a .nvforest file (--forest), or --terrainsizex and --terrainsizey with positive "
            "values for the flat debug terrain\n");
      return 1;
    }
  }

  return 0;
}

// Step 2: build the dx12::ContextInitInfo (debug layer, experimental
// features) and create the device context: adapter, device, direct queue,
// fence, feature table and the shared pipeline objects.  Returns 0 on
// success, 1 when the context cannot be created or the device lacks the GPU
// upload heap, or partitioned TLAS / clusters without --allowdegraded.
//
// The main-thread dispatch hook is installed right after the context exists
// and before any dx12::ScopeCommandList runs, so every single-time command
// list submits through LoadingScreen's dispatcher.
int32_t initDeviceContext(RunApp& app)
{
  // The D3D12 debug layer is the request (Debug default / --validation);
  // GPU-based validation stays off: it serializes every dispatch and is a
  // separate opt-in on the ContextInitInfo when a bug needs it.
  app.ctxSetup.enableDebugLayer           = app.debugLayer;
  app.ctxSetup.enableGpuValidation        = false;
  app.ctxSetup.enableDred                 = app.dred;
  app.ctxSetup.enableExperimentalFeatures = true;
  if(!app.debugLayer)
  {
    LOGI("D3D12 debug layer is off (pass --validation 1 to enable it).\n");
  }

  if(!app.ctx.init(app.ctxSetup))
  {
    LOGE("Error in D3D12 context creation\n");
    return 1;
  }

  // Queue submission from worker threads goes through the render thread;
  // the dispatcher runs the function inline until the loader thread exists.
  app.ctx.setMainThreadDispatch(
      [](std::function<void()> f) { LoadingScreen::instance().dispatchToMainThreadAndWait(std::move(f)); });

  const dx12::DeviceFeatures& features = app.ctx.features();

  // The adapter exposes the driver branch; the documented minimum is 621.01.
  if(features.adapterName.find("NVIDIA") != std::string::npos && features.driverVersionMajor != 0 && features.driverVersionMajor < 621U)
  {
    LOGW(
        "NVIDIA driver 621.01 or newer is required (detected branch: %u). "
        "Download a current driver at https://www.nvidia.com/en-us/drivers/\n",
        features.driverVersionMajor);
  }

  // The ray-tracing bindings and the bindless texture table are host-written
  // buffers the shaders address, which D3D12 only allows in the GPU upload heap.
  if(!features.gpuUploadHeap)
  {
    LOGE("The GPU upload heap is not available on this device: enable Resizable BAR in the system firmware settings\n");
    app.ctx.deinit();
    return 1;
  }

  // Partitioned TLAS and cluster acceleration structures come from the preview
  // preview. Without them the renderer can only build a regular TLAS per
  // frame with the terrain, which has no non-cluster path, off; that
  // degraded run is an explicit opt-in.
  if(!features.clustersAndPtlas)
  {
    if(!app.allowDegraded)
    {
      LOGE(
          "=====================================================================================\n"
          "Partitioned TLAS and cluster acceleration structures are not available on this\n"
          "device / SDK. Pass --allowdegraded to run with a regular TLAS and without the terrain.\n"
          "=====================================================================================\n");
      app.ctx.deinit();
      return 1;
    }
    LOGW(
        "=====================================================================================\n"
        "Partitioned TLAS and cluster acceleration structures are not available on this\n"
        "device / SDK: the forest falls back to a regular TLAS and the terrain is disabled.\n"
        "=====================================================================================\n");
  }

  return 0;
}

// True when a display has HDR on (Windows HDR). On an SDR desktop an scRGB
// swapchain is clipped to [0, 1], so the HDR compositing scale would leave the
// image too bright. Every adapter is checked: on hybrid laptops the displays
// hang off the integrated GPU.
bool anyDisplayHasHdr()
{
  dx12::ComPtr<IDXGIFactory1> factory;
  if(FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))
    return false;
  dx12::ComPtr<IDXGIAdapter1> adapter;
  for(UINT a = 0; SUCCEEDED(factory->EnumAdapters1(a, adapter.ReleaseAndGetAddressOf())); ++a)
  {
    dx12::ComPtr<IDXGIOutput> output;
    for(UINT o = 0; SUCCEEDED(adapter->EnumOutputs(o, output.ReleaseAndGetAddressOf())); ++o)
    {
      dx12::ComPtr<IDXGIOutput6> output6;
      DXGI_OUTPUT_DESC1          desc{};
      if(SUCCEEDED(output.As(&output6)) && SUCCEEDED(output6->GetDesc1(&desc)) && desc.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020)
        return true;
    }
  }
  return false;
}

// The default ImGui dock layout: Advanced and Quick controls share a
// right-hand column (Quick controls in front), the Profiler sits below them,
// and the Viewport owns the central node without a tab bar.
void setupDockLayout(dxapp::ApplicationCreateInfo& appInfo)
{
  appInfo.dockSetup = [](ImGuiID viewportID) {
    ImGuiID settingID = ImGui::DockBuilderSplitNode(viewportID, ImGuiDir_Right, 0.25F, nullptr, &viewportID);
    ImGui::DockBuilderDockWindow("Advanced", settingID);
    ImGui::DockBuilderDockWindow("Quick controls", settingID);

    // Re-dock the Viewport to the central leaf node (viewportID was updated by SplitNode).
    // Without this, the Viewport's DockId still points to the root (now a split/parent node),
    // and ImGui's DockContextBindNodeToWindow undocks windows from split nodes.
    ImGui::DockBuilderDockWindow("Viewport", viewportID);
    if(ImGuiDockNode* centralNode = ImGui::DockBuilderGetNode(viewportID))
    {
      centralNode->LocalFlags |= ImGuiDockNodeFlags_NoTabBar;
    }

    ImGuiID profilerID = ImGui::DockBuilderSplitNode(settingID, ImGuiDir_Down, 0.35F, nullptr, &settingID);
    ImGui::DockBuilderDockWindow("Profiler", profilerID);

    // Quick controls is the front tab of a fresh layout. The selection is set
    // on the node that holds the tabs after the split, by tab ID (a docked
    // window's tab is "#TAB" in its ID scope).
    if(ImGuiDockNode* settingNode = ImGui::DockBuilderGetNode(settingID))
    {
      settingNode->SelectedTabId = ImHashStr("#TAB", 0, ImHashStr("Quick controls"));
    }
  };
}

// NGX bring-up and the DLSS-RR feature-requirement check.  Runs after
// dxapp::Application::init; every failure only clears app.dlssSupported, so
// the renderer starts without DLSS instead of aborting.
void initNgx(RunApp& app)
{
  NgxContext::InitInfo ngxInitInfo{};
  // The device is native: Streamline only proxies the DXGI factory and the
  // swapchain, never the device itself (see initApplicationStreamlineAndNgx).
  ngxInitInfo.device                  = app.ctx.device();
  ngxInitInfo.appInfo.applicationPath = nvutils::getExecutablePath().parent_path();
  // NGX takes the same per-title project ID as Streamline (see
  // initApplicationStreamlineAndNgx).
  if(app.appConfig && app.appConfig->isLoaded() && !app.appConfig->streamline().projectId.empty())
  {
    ngxInitInfo.appInfo.projectId = app.appConfig->streamline().projectId;
  }

  NVSDK_NGX_Result ngxResult{};
  {
    SCOPED_TIMER("NGX init");
    ngxResult = app.ngxContext.init(ngxInitInfo);
  }
  app.ngxInitialized = (ngxResult == NVSDK_NGX_Result_Success);
  if(!app.ngxInitialized)
  {
    LOGW("NGX init failed: %d - DLSS unsupported\n", ngxResult);
    app.dlssSupported = false;
    return;
  }

  NVSDK_NGX_FeatureRequirement requirements{};
  ngxResult = DlssRayReconstruction::getFeatureRequirements(ngxInitInfo.appInfo, app.ctx.adapter(), requirements);
  if(ngxResult != NVSDK_NGX_Result_Success)
  {
    LOGW("Cannot query DLSS-RR feature requirements: %d - DLSS unsupported\n", ngxResult);
    app.dlssSupported = false;
  }
  else if(requirements.FeatureSupported != NVSDK_NGX_FeatureSupportResult_Supported)
  {
    LOGW("DLSS-RR not available on this adapter (support result 0x%x, minimum OS %s)\n",
         uint32_t(requirements.FeatureSupported), requirements.MinOSVersion);
    app.dlssSupported = false;
  }
}

// Teardown for a failure before the elements are registered (inside
// initApplicationStreamlineAndNgx or configureRendererFromConfig):
// Streamline, NGX, the application shell, the descriptor heap and the device
// context, each a no-op when it never came up.
void teardownFailedInit(RunApp& app)
{
  // Streamline shuts down before the swap chain and factory proxies it handed
  // out are released, as in the normal teardown (ForestElement::onDetach).
  if(app.appElement)
  {
    app.appElement->m_renderer.dlssStreamline().deinit();
  }
  app.application.deinit();
  if(app.ngxInitialized)
  {
    app.ngxContext.deinit();
  }
  app.ctx.setDescriptorHeap(nullptr);
  app.heap.deinit();
  app.ctx.deinit();
}

// Step 3: appInfo setup (including setupDockLayout), ForestElement creation,
// Streamline init, the descriptor heap, dxapp::Application::init, then initNgx.
//
// SL ordering: dxapp::Application::init MUST follow Streamline init.
// Streamline's manual hooking hands the native device to the interposer
// (slSetD3DDevice) and wraps the DXGI factory in a proxy
// (slUpgradeInterface); the swapchain has to be created from that proxy so
// DLSS-G can interpose Present.  The matching shutdown invariant is that the
// interposer DLL must remain loaded for every D3D12 / DXGI call we make
// through teardown.
int32_t initApplicationStreamlineAndNgx(RunApp& app)
{
  app.appInfo.name           = TARGET_NAME;
  app.appInfo.context        = app.ctx.core();
  app.appInfo.queue          = app.ctx.queueTimeline();
  app.appInfo.descriptorHeap = &app.heap;
  // One frame in flight, headless included: env-map resizes, CPU readbacks and heap slot reuse assume the previous
  // frame completed.
  app.appInfo.framesInFlight = 1;

  // `hdr: true` in the config asks for an HDR swapchain when a display has HDR
  // on. scRGB half-float is the request because the compositing pass already
  // outputs linear extended-range color; ForestElement::onAttach reads back
  // what was actually created rather than assuming this succeeded.
  if(app.appConfig && app.appConfig->values().hdrOutput)
  {
    if(anyDisplayHasHdr())
    {
      app.appInfo.swapchainFormat = DXGI_FORMAT_R16G16B16A16_FLOAT;
      app.appInfo.colorSpace      = DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709;
    }
    else
    {
      LOGW("\"hdr\" is set, but no display has HDR turned on: using an SDR swapchain\n");
    }
  }

  setupDockLayout(app.appInfo);

  app.appElement = std::make_shared<ForestElement>();
  app.appElement->m_renderer.setConfig(app.appConfig);
  // A headless benchmark that silently kept a previous pipeline would
  // produce different images; a shader failure ends the run instead.
  app.appElement->m_renderer.m_res.shaderFailureIsFatal = app.appInfo.headless;

  StreamlineIntegration::InitInfo streamlineInit{};
  streamlineInit.device  = app.ctx.device();
  streamlineInit.adapter = app.ctx.adapter();
  if(app.appConfig && app.appConfig->isLoaded())
  {
    // Per-title identity from the config when present; otherwise the
    // project_identity defaults baked into InitInfo apply.
    const appconfig::StreamlineSettings& slCfg = app.appConfig->streamline();
    if(slCfg.applicationId != 0)
    {
      streamlineInit.applicationId = slCfg.applicationId;
      LOGD("SL startup: using applicationId=%u from config.\n", streamlineInit.applicationId);
    }
    if(!slCfg.projectId.empty())
    {
      streamlineInit.projectId = slCfg.projectId.c_str();
      LOGD("SL startup: using projectId='%s' from config.\n", streamlineInit.projectId);
    }
  }
  {
    // The single most expensive step before the main window exists: slInit
    // loads and signature-verifies every sl.*.dll plugin and probes for OTA
    // updates, then slSetD3DDevice builds SL's device state.  ~5 s together, against ~0.4 s for ctx.init.
    SCOPED_TIMER("Streamline init");
    app.streamlineEnabled = app.appElement->m_renderer.dlssStreamline().init(streamlineInit);
  }

  // The swapchain is created from a DXGI factory of our own; with Streamline
  // loaded it is the interposer's proxy, so CreateSwapChainForHwnd hands
  // back the proxy swapchain whose Present DLSS-G hooks.
  {
    dx12::ComPtr<IDXGIFactory6> factory;
    // The DXGI debug flag needs the Graphics Tools optional feature; without it
    // the plain factory still lets Streamline hook the swapchain.
    HRESULT factoryResult = E_FAIL;
    if(app.debugLayer)
    {
      factoryResult = CreateDXGIFactory2(DXGI_CREATE_FACTORY_DEBUG, IID_PPV_ARGS(&factory));
      if(FAILED(factoryResult))
        LOGW("DXGI debug factory unavailable (0x%08X, Graphics Tools not installed?); using a plain one\n", unsigned(factoryResult));
    }
    if(FAILED(factoryResult))
      factoryResult = NVDX12_FAIL_REPORT(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)));
    if(SUCCEEDED(factoryResult))
    {
      if(app.streamlineEnabled)
      {
        IUnknown* upgraded = factory.Detach();
        if(app.appElement->m_renderer.dlssStreamline().upgradeInterface(&upgraded))
        {
          LOGD("SL startup: DXGI factory upgraded to the Streamline proxy.\n");
        }
        // The proxy implements the interface it replaced; a QueryInterface
        // instead of a cast keeps the reference count honest.
        NVDX12_FAIL_REPORT(upgraded->QueryInterface(IID_PPV_ARGS(&factory)));
        upgraded->Release();
      }
      app.appInfo.swapchainFactory = factory;
    }
  }

#ifdef USE_STREAMLINE_FG
  if(app.streamlineEnabled)
  {
    const StreamlineIntegration::SupportDiagnostics& supportDiag =
        app.appElement->m_renderer.dlssStreamline().getSupportDiagnostics();
    if(supportDiag.requirementsValid)
    {
      const bool requiresVsyncOff =
          (supportDiag.requirementFlags & static_cast<uint32_t>(sl::FeatureRequirementFlags::eVSyncOffRequired)) != 0;
      if(requiresVsyncOff && app.appInfo.vSync)
      {
        LOGW("DLSS-G requires V-Sync off; turning V-Sync off.\n");
        app.appInfo.vSync = false;
      }
    }
  }

#endif

  // The process-wide shader-visible heaps. ImGui's font atlas and the
  // element preview textures take slots here, and the blit / mipmap helpers
  // reach it through the context.
  if(FAILED(app.heap.init(app.ctx.device())))
  {
    LOGE("Descriptor heap creation failed\n");
    teardownFailedInit(app);
    return 1;
  }
  app.heap.setRootSignature(app.ctx.globalRootSignature());
  app.ctx.setDescriptorHeap(&app.heap);

  {
    SCOPED_TIMER("Application init (window + swapchain + ImGui)");
    if(FAILED(app.application.init(app.appInfo)))
    {
      LOGE("Application init failed (window, swapchain or ImGui)\n");
      teardownFailedInit(app);
      return 1;
    }
  }
  if(!app.appInfo.headless)
  {
    GLFWwindow* window = app.application.getWindowHandle();
    if(window != nullptr)
    {
      glfwMaximizeWindow(window);
      // The creation-time focus request is dropped by Windows after the long
      // windowless bring-up, leaving the app behind other windows; ask again
      // and let the platform shim handle the foreground lock.
      glfwShowWindow(window);
      glfwFocusWindow(window);
      app_resources::bringWindowToFront(window);
    }
  }

  app.appConfig->applyUiParameters(*app.appElement);

  // After applyUiParameters on purpose: the JSON `player` section is applied
  // there, so setting this earlier would let a config file overwrite an
  // explicit command-line switch. The initial-state snapshot is taken later
  // still (first UI frame), so Reset restores the overridden value too.
  if(app.disableCameraTerrainBounds)
  {
    LOGW("Camera terrain-bounds restriction disabled (--nocamerabounds)\n");
    app.appElement->m_input.player.setRestrictToTerrainBounds(false);
  }

  initNgx(app);
  return 0;
}

// Step 4: wire CLI / JSON config state into renderer fields (forced
// resolution override, playback / record paths, source folders, HDR knobs).
// Returns false after logging when a switch or the playback file is unusable;
// the caller ends the run through the normal teardown, since exit() here would
// skip the NGX / Streamline shutdown.
bool configureRendererFromConfig(RunApp& app)
{
  const appconfig::ConfigValues& configValues = app.appConfig->values();

  // Validated in parseCommandLineAndLoadConfig; applied here, after
  // applyUiParameters, so the command line wins over the config's
  // forcedWidth / forcedHeight.
  if(app.forcedFinalResolution.has_value())
  {
    const glm::uvec2& resolution = app.forcedFinalResolution.value();
    LOGW("Overriding final render resolution to (%u, %u)\n", resolution.x, resolution.y);
    app.appElement->m_renderer.m_forcedFinalResolution = resolution;
    app.appElement->m_renderer.m_forceFinalResolution  = true;
    app.appElement->m_renderer.m_useCustomResolution   = false;
  }
  app.appElement->m_autoVideoCapturePath = app.videoCapturePath;
  if(app.rrPreset.has_value())
  {
    app.appElement->m_renderer.dlssRayReconstruction().m_preset = app.rrPreset.value();
    LOGI("DLSS-RR startup preset set to '%s' (enum %d)\n", app.rrPresetArg.c_str(), int32_t(app.rrPreset.value()));
  }
  if(!configValues.paths.play.empty())
  {
    const std::string playPath = nvutils::utf8FromPath(std::filesystem::path(configValues.paths.play));
    if(!app.appElement->m_renderer.m_recording.load(playPath))
    {
      LOGE("Cannot play back '%s'.\n", playPath.c_str());
      return false;
    }
    // stats.csv is written after the last frame: fail now if it cannot be.
    if(FILE* statsProbe = fopen("stats.csv", "ab"))
    {
      fclose(statsProbe);
    }
    else
    {
      LOGE("Cannot write stats.csv in the working directory; the playback statistics would be lost.\n");
      return false;
    }
    app.appElement->m_renderer.m_playbackMode         = true;
    app.appElement->m_renderer.m_recordStats          = true;
    app.appElement->m_renderer.m_forceFinalResolution = true;
    app.appElement->m_dumpPngFrequency                = app.dumpPngFrequency;
    app.appElement->m_dumpPngStartFrame               = app.dumpPngStartFrame;
    app.appElement->m_dumpPngEndFrame                 = app.dumpPngEndFrame;

    LOGI("====== PLAYBACK STARTED ======\n");
    if(app.dumpPngFrequency >= 1)
      LOGI("PNG dump: every %d frame(s), playback frames [%d, %d]\n", app.dumpPngFrequency, app.dumpPngStartFrame, app.dumpPngEndFrame);
  }

  if(app.bench)
  {
    // Playback without a file: BenchMode fills the recording and moves its cursor.
    app.appElement->m_bench                           = app.bench;
    app.appElement->m_renderer.m_playbackMode         = true;
    app.appElement->m_renderer.m_benchMode            = true;
    app.appElement->m_renderer.m_forceFinalResolution = true;
  }

  app.appElement->m_renderer.m_recordingFileName =
      !configValues.paths.play.empty() ? configValues.paths.play : configValues.paths.record;

  if(!configValues.paths.record.empty())
  {
    if(!configValues.paths.play.empty())
    {
      LOGW("Cannot record and play back at the same time. Playback will be used.\n");
    }
    else
    {
      const std::string recordPath = nvutils::utf8FromPath(std::filesystem::path(app.appElement->m_renderer.m_recordingFileName));
      LOGI("Camera recording output: %s\n", recordPath.c_str());
      if(app.appElement->m_renderer.m_recording.beginRecording(recordPath))
      {
        app.appElement->m_renderer.m_recordCamera = true;
        LOGI("====== RECORDING STARTED ======\n");
      }
      else
      {
        LOGE("Camera recording could not start; no frames will be recorded.\n");
      }
    }
  }

  app.appElement->m_renderer.m_sourceBiomeFolder   = configValues.paths.biome;
  app.appElement->m_renderer.m_sourceTerrainFolder = configValues.terrain.sourceTerrainFolder;
  app.appElement->m_renderer.m_useTerrainMapSpec   = configValues.terrain.useMapSpec;
  app.appElement->m_renderer.m_terrainMapSpec      = configValues.terrain.mapSpec;
  app.appElement->m_renderer.m_aircraftModelPath   = configValues.paths.aircraft;
  app.appElement->m_renderer.m_terrainSizeOverride = configValues.terrain.sizeOverride;
  app.appElement->m_renderer.m_hdrPaperWhite =
      std::clamp(configValues.hdrPaperWhite, app_common::kHdrPaperWhiteMinNits, app_common::kHdrPaperWhiteMaxNits);
  app.appElement->m_renderer.m_hdrPeakNits =
      std::clamp(configValues.hdrPeakNits, app_common::kHdrPeakMinNits, app_common::kHdrPeakMaxNits);
  if(configValues.hdrCompositing)
    app.appElement->m_renderer.m_hdrCompositing = true;
  return true;
}

// Step 5: register the IAppElements (default menu, FG-aware title,
// profiler, ForestElement), build Renderer::InitInfo from the device
// context / application state, hand it to ForestElement, and then drive
// the main loop via application.run().
void registerElementsAndRun(RunApp& app)
{
  g_cameraManip = std::make_shared<nvutils::CameraManipulator>();
  nvutils::cameraPlugins().push_back(g_cameraPathPlugin);

  nvdx12app::ElementProfiler::ViewSettings viewSettings{.name       = "Profiler",
                                                        .defaultTab = nvdx12app::ElementProfiler::TABLE,
                                                        .pieChart   = {.cpuTotal = false, .levels = 2},
                                                        .lineChart  = {.cpuLine = false}};

  // Chrome gate: File / View (and their Ctrl+Q / Ctrl+Shift+V shortcuts),
  // the profiler and the log window all disappear while the splash screen
  // is up and again while fullscreen is hiding its controls.  The
  // ForestElement shared_ptr is captured by value so the lambda stays
  // safe even if main()'s teardown order shifts.
  std::shared_ptr<ForestElement> appElementForMenu = app.appElement;
  auto                           hideUiFn          = [appElementForMenu]() -> bool {
    return appElementForMenu && (appElementForMenu->isLoading() || appElementForMenu->isUiHiddenForFullscreen());
  };

  std::shared_ptr<UiGatedProfiler> elemProfiler = std::make_shared<UiGatedProfiler>(
      &g_profilerManager, std::make_shared<nvdx12app::ElementProfiler::ViewSettings>(std::move(viewSettings)), hideUiFn);

  app.application.addElement(std::make_shared<UiGatedDefaultMenu>(hideUiFn));

  // FG-aware title bar. ImGui::GetIO().Framerate is render-loop FPS, not
  // display FPS, so a plain FPS title looks "stuck" once SL starts
  // generating frames. The element reads numFramesActuallyPresented (refreshed
  // after every present) once per second and prints displayed FPS = render FPS
  // * multiplier; without
  // Streamline the getter reports 1 and the title falls back to the plain
  // FPS / frametime line. Capturing appElement by copy keeps the renderer
  // alive for the title element independent of teardown order.
  std::shared_ptr<ForestElement> capturedAppElement = app.appElement;
  forest_app::ElementFgWindowTitle::PresentMultiplierGetter fgPresentMultiplierGetter = [capturedAppElement]() -> uint32_t {
    if(!capturedAppElement)
    {
      return 1u;
    }
    StreamlineIntegration& sl = capturedAppElement->m_renderer.dlssStreamline();
    if(!sl.isFrameGenerationSupported())
    {
      return 1u;
    }
    const uint32_t reported = sl.getFrameGenerationState().numFramesActuallyPresented;
    return (reported == 0u) ? 1u : reported;
  };
  app.application.addElement(std::make_shared<forest_app::ElementFgWindowTitle>(std::string{}, std::string{},
                                                                                std::move(fgPresentMultiplierGetter)));
  app.application.addElement(elemProfiler);

  // The renderer is not initialized here: that would freeze the window for
  // the entire load. The InitInfo is handed to ForestElement before it is
  // attached, and ForestElement runs every Renderer::runInitStage back to back
  // on a loader worker thread while the splash + log overlay stay animated.
  Renderer::InitInfo initInfo{};
  initInfo.context      = &app.ctx;
  initInfo.viewportSize = app.application.getViewportSize();
  initInfo.ngxContext   = app.dlssSupported ? (&app.ngxContext) : nullptr;
  initInfo.streamlineFgSupported =
      app.streamlineEnabled && app.appElement->m_renderer.dlssStreamline().isFrameGenerationSupported();
  app.appElement->setPendingInit(initInfo);

  // addElement runs onAttach inline (see Application::addElement); the
  // splash texture is loaded there and beginStagedInit captures the
  // info above (or, when a config chooser is installed, from
  // ForestElement::onUIRender once the user has picked a config). The
  // loader worker that runs the stages is spawned from onUIRender once
  // Application::run() begins driving frames.
  app.application.addElement(app.appElement);
  app.application.addElement(app.loggerElement);

  app.application.setVsync(app.appInfo.vSync);
  s_runningElement = app.appElement.get();
  try
  {
    app.application.run();
  }
  catch(const std::exception& e)
  {
    // Nothing above this frame would log it: an exception escaping the main
    // loop terminates the process before anyone can say why.
    fatalerrorlog::fatal(("uncaught exception in the main loop: " + std::string(e.what())).c_str());
  }
  s_runningElement = nullptr;
}

// Step 6: ordered teardown (application.deinit -> NGX -> descriptor heap ->
// device context), then the streamed camera recording is closed.
void teardownApp(RunApp& app)
{
  // Shutdown order is load-bearing. application.deinit() drives
  // ForestElement::onDetach -> Renderer::deinit, which releases DLSS-RR
  // through the still-loaded SL interposer (so the NGX feature handle is
  // recognized). Only after that is the app-level NgxContext torn down.
  // Streamline itself is released inside Renderer::deinit and must NOT
  // FreeLibrary the interposer DLL because the surrounding deinit chain still
  // calls patched D3D12 / DXGI thunks.
  app.application.deinit();

  if(app.ngxInitialized)
  {
    // After slShutdown ran inside the renderer deinit, NGX's global refcount
    // is already zero. NgxContext::deinit treats NotInitialized as a soft
    // success so we don't spam a misleading "NGX Error:" on exit.
    app.ngxContext.deinit();
  }

  // The heap holds device objects, so it goes before the context; its deinit
  // also reclaims the slots of lists that were never submitted.
  app.ctx.setDescriptorHeap(nullptr);
  app.heap.deinit();
  app.ctx.deinit();

  Renderer& renderer = app.appElement->m_renderer;
  if(renderer.isRecordingCamera())
  {
    if(renderer.recording().m_recordingWriteFailed)
      LOGE("====== RECORDING FAILED after %llu frames ======\n",
           static_cast<unsigned long long>(renderer.recording().m_recordedFrames));
    else
      LOGI("====== RECORDING FINISHED (%llu frames) ======\n", static_cast<unsigned long long>(renderer.recording().m_recordedFrames));
    renderer.recording().endRecording();
  }
}

// Top-level orchestrator.  Walks the steps above in order and returns the
// first non-zero exit code (or 0 on a clean run).
int32_t runApplication(int32_t argc, char** argv)
{
  // Start the clock for the "Startup complete" line ForestElement logs when
  // the loader finishes; time spent in the config dialog is excluded (see
  // promptForForestConfig).
  LoadingScreen::markStartupBegin();

  // DXFOREST_VERBOSE=1 drops the log floor to eDEBUG. The LOGD lines around the
  // Streamline bring-up and the device feature report are the only record
  // of what the SDKs and the adapter offered, so without this a requirement
  // mismatch is invisible.
  if(app_common::envFlagSet("DXFOREST_VERBOSE"))
  {
    nvutils::Logger::getInstance().setMinimumLogLevel(nvutils::Logger::eDEBUG);
  }

  // Before anything that can fail: from here on an uncaught exception or an
  // abort() on any thread is named in the log instead of ending the process
  // silently.
  fatalerrorlog::install();
  s_mainThreadId = std::this_thread::get_id();
  nvdx12::CheckError::getInstance().setCallbackFunction(onD3D12CheckFailure);

  // Initialize GLFW up front so a failure is reported before anything else
  // runs; the later glfwInit calls inside the application shell are no-ops.
  if(glfwInit() != GLFW_TRUE)
  {
    LOGE("Failed to initialize GLFW\n");
    return 1;
  }

  RunApp app;

  // Capture logs before any initialization starts. The loading overlay remains
  // visible during staged startup; the logger element takes over as the
  // interactive log window once the loader has finished.
  app.loggerElement = std::make_shared<UiGatedLogger>(false, [&app]() {
    return !app.appElement || app.appElement->isLoading() || app.appElement->isUiHiddenForFullscreen();
  });
  app.loggerElement->setLevelFilter(nvdx12app::ElementLogger::eBitAll);
  std::weak_ptr<UiGatedLogger> weakLogger = app.loggerElement;
  // Clears the callback on every return path: it reaches the LoadingScreen
  // singleton, which a log line during static destruction must not touch.
  struct LogCallbackReset
  {
    ~LogCallbackReset() { nvutils::Logger::getInstance().setLogCallback(nullptr); }
  } logCallbackReset;
  LoadingScreen::installLogCallback([weakLogger](nvutils::Logger::LogLevel level, const std::string& message) {
    if(std::shared_ptr<UiGatedLogger> logger = weakLogger.lock())
    {
      logger->addLog(uint32_t(level), "%s", message.c_str());
    }
  });

  // Select CLI or bundled configuration, or defer the no-argument chooser until the window is painted.
  if(int32_t rc = parseCommandLineAndLoadConfig(argc, argv, app, std::nullopt); rc != 0)
    return rc;
  if(app.helpRequested)
    return 0;

  {
    // No window exists until Application::init inside
    // initApplicationStreamlineAndNgx, so every phase here is timed. Named
    // ScopedTimers rather than SCOPED_TIMER: two nested uses of that macro
    // collide (its local is literally "scopedTimer__LINE__", C4456). Named for
    // launch: on the interactive path the config is chosen later.
    nvutils::ScopedTimer startupTimer("Startup: device, window and SDK bring-up");
    {
      nvutils::ScopedTimer contextTimer("D3D12 device context");
      if(int32_t rc = initDeviceContext(app); rc != 0)
        return rc;
    }

    if(int32_t rc = initApplicationStreamlineAndNgx(app); rc != 0)
    {
      return rc;
    }
  }

  if(app.deferredConfigDialog)
  {
    // The window now exists but has not been painted yet.  ForestElement
    // paints the splash on its kickoff frame and calls this back on the
    // NEXT frame, so by the time the modal dialog goes up the splash is
    // genuinely on screen behind it.  Everything the config feeds --
    // renderer fields, UI parameters, vSync -- is applied here, before
    // ForestElement is allowed to start the staged loader.
    //
    // Capturing `app` by reference is safe: the callback only fires from
    // inside registerElementsAndRun's Application::run(), which is a
    // deeper frame of this same function.
    app.appElement->setConfigChooser([&app]() -> bool {
      const std::optional<std::filesystem::path> chosen = promptForForestConfig(app.application.getWindowHandle());
      if(!chosen.has_value())
        return false;  // canceled: ForestElement closes the app

      // A failed load is not a cancel: request exit code 1 with the real
      // reason first, so ForestElement's "canceled" request is ignored.
      // Parameters were registered and parsed on the first pass; this pass
      // only loads the chosen config, so it needs no arguments.
      if(parseCommandLineAndLoadConfig(0, nullptr, app, chosen) != 0)
      {
        app.appElement->m_renderer.requestExit(1, "the chosen forest configuration could not be loaded");
        return false;
      }

      // The swapchain and the Streamline / NGX identity were created before
      // the dialog, from the defaults.
      const appconfig::ConfigValues& chosenValues = app.appConfig->values();
      if(chosenValues.hdrOutput)
      {
        LOGW("The chosen config sets \"hdr\", which only applies when the .nvforest is passed on the command line.\n");
      }
      if(chosenValues.streamline.applicationId != 0 || !chosenValues.streamline.projectId.empty())
      {
        LOGW(
            "The chosen config sets the Streamline application / project ID, which only applies when the .nvforest is "
            "passed on the command line.\n");
      }

      app.appConfig->applyUiParameters(*app.appElement);
      if(!configureRendererFromConfig(app))
      {
        app.appElement->m_renderer.requestExit(1, "the chosen forest configuration is not usable");
        return false;
      }
      // vSync is a config value, and registerElementsAndRun already applied
      // the default before run() started; re-apply now that we know what the
      // config actually asked for.
      app.application.setVsync(app.appInfo.vSync);
      return true;
    });
  }
  else if(!configureRendererFromConfig(app))
  {
    teardownFailedInit(app);
    return 1;
  }
  registerElementsAndRun(app);

  // Read the requested exit code before teardown: a run that ended by asking
  // the app to close -- playback finishing, or an init stage giving up on
  // unsupported hardware -- reports its status here rather than calling exit()
  // from the render loop or the loader worker, which would skip this whole
  // teardown and crash in NGX; see Renderer::requestExit.
  int32_t exitCode = app.appElement ? app.appElement->m_renderer.m_exitCode : 0;
  // A lost device or a failed frame submission ends the run like a close and
  // exits with EXIT_FAILURE.
  if(exitCode == 0 && FAILED(app.application.getFailure()))
  {
    LOGE("The application stopped on an error: %s\n", dx12::hresultToString(app.application.getFailure()).c_str());
    exitCode = EXIT_FAILURE;
  }
  // A headless run without its vegetation is not a valid benchmark.
  if(exitCode == 0 && app.appInfo.headless && app.appElement && app.appElement->m_renderer.m_forestInitFailed)
  {
    LOGE("Forest initialization failed during this headless run (exit code 4)\n");
    exitCode = 4;
  }

  teardownApp(app);

  // The teardown finalizes the video: a headless --videocapture run that did
  // not produce a complete one fails.
  if(exitCode == 0 && app.appInfo.headless && !app.videoCapturePath.empty() && app.appElement
     && (app.appElement->m_autoVideoCaptureFailed || app.appElement->m_videoCaptureSystem.capture.writeFailed()))
  {
    LOGE("Video capture failed during this headless run (exit code 1)\n");
    exitCode = 1;
  }

  return exitCode;
}

}  // namespace

int32_t main(int32_t argc, char** argv)
{
  return runApplication(argc, argv);
}
