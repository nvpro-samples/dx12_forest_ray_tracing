# Reference

Command line, configuration and build reference for dx12_forest_ray_tracing.
For an overview, requirements and controls see the [README](../README.md);
for the architecture see [IMPLEMENTATION_NOTES.md](../IMPLEMENTATION_NOTES.md).

## Command-line switches

With a forest configuration file, which is the usual way to launch:

```
dx12_forest_ray_tracing.exe "D:\Assets\my_forest.nvforest"
```

A `.nvforest` file — plain JSON with a distinct extension — is recognized as a
bare positional argument, so dragging one onto the executable works, as does
double-clicking it once the extension is associated. The equivalent
`--forest` / `-f` form is:

```
dx12_forest_ray_tracing.exe --forest "D:\Assets\my_forest.nvforest"
```

If multiple `--forest` / `-f` or bare `.nvforest` paths are supplied, the last
one selects the configuration. Other switches override its settings regardless
of where the configuration path appears. Repeated switches use their last value.

With no configuration path supplied, the application takes the alphabetically
first `.nvforest` in an `assets` folder beside the executable. If none exists,
a launch with no arguments opens a file dialog; launches with arguments use
built-in defaults and the supplied switches.

The configuration root must be a JSON object. Integer settings require integer
JSON values within their destination range; floating-point settings require
finite, representable numbers. Invalid typed values are logged and leave the
existing or default setting unchanged.

Pointing at the source assets directly (with a configuration, these replace its plant and terrain sources):

```
dx12_forest_ray_tracing.exe --biome "D:\Biomes\biome_low_altitude" --terrain "D:\Terrains\archail"
```

With an aircraft model:

```
dx12_forest_ray_tracing.exe --biome "D:\Biomes\biome_low_altitude" --terrain "D:\Terrains\archail" --aircraft "path/to/dropship.glb"
```

`--terrain procedural` (with `--terrainsizex` / `--terrainsizey`) replaces the
terrain data with a flat debug plane, so only a biome folder is needed to
verify a build. There is no procedural plant generator: `--biome` must always
point at a folder of SpeedTree XML plant descriptions, and the application
exits during loading when none are found.

Every switch is registered in `src/main.cpp`; `<exe> --help` (`-h`) prints the
list and exits with 0 without loading a scene.

nvpro_core2's `--configfile` (`-cf`) reads additional switches from a text file
at that point in argument order, including `--forest` or a bare `.nvforest`
path. A forest path inside that file resolves relative to its directory.

Boolean switches take a number (`--vsync 0`); any other value
prints the help and exits. `--nocamerabounds` and `--allowdegraded` are bare
flags. Defaults come from the `.nvforest` where it has the key, otherwise from
the constants below.

### Scene sources

| Switch | Value | Effect |
|---|---|---|
| `--forest`, `-f` | path | `.nvforest` configuration file (JSON payload). Also accepts a bare positional path. The last occurrence selects the config; other switches override its settings. |
| `--biome` | path | Folder of SpeedTree XML files, the only supported plant format (glTF plant import is not supported). Use instead of a config's biome path. Searched recursively; files and folders whose name contains `ignore` are skipped. Each plant's type (ground cover, small, medium, large: density and LOD) comes from `plant_categorization.json` in the deepest folder shared by the XML files, generated from the file names (`groundcover`, `small`, `med`) when missing. |
| `--terrain` | path | Folder of LAZ terrain files, or the literal `procedural` for a flat debug terrain. Replaces the config's terrain source, terrain maps included; the maps' size then applies only if `--terrainsizex` / `--terrainsizey` set it again. |
| `--terrainsizex` | meters | Terrain width override. Must be positive. **Required** (with `--terrainsizey`) for `procedural` / empty terrain sources. The forest addresses at most 65,535 plant groups (one per 128 m cell and plant-size bin), about 8.7 km per side (the number of size bins grows with the terrain diagonal); a larger terrain gets no vegetation (forest generation fails; a headless run exits with code 4). |
| `--terrainsizey` | meters | Terrain length override. Same rules. |
| `--aircraft` | path | GLTF/GLB aircraft model. Falls back to a 1.5 m-radius sphere. |
| `--scatter` | path | GLTF/GLB file, or folder of models used as the scattered-prop source (terrain-type subfolders, root-level models for every type, optional `scatter_manifest.json`). |

### Scattered objects

These only matter once `--scatter` (or the config's scatter path) names a
source. The radius and the density are also editable live under *Advanced >
Scene & capture > Scattered objects* (Max distance, Target density); the other
switches apply at load. A config saved from the application carries a
`scatteredObjects` section whose `maxDistance` and `targetDensity` are applied
after loading and replace what `--scatterradius`, `--scattercellsize` and
`--scatterdensity` set.

| Switch | Default | Effect |
|---|---|---|
| `--scatterradius` | `200` | Scatter radius around the camera, in meters (kept within 1-1000). |
| `--scattercellsize` | `0.5` | Scatter grid cell size, in meters. The resulting density (spawn probability / cell size²) is kept within 0.01-50 objects per m². |
| `--scatterdensity` | `0.75` | Spawn probability per cell, `0..1` (values below `0.01` use `0.01`). |
| `--scatterminpixels` | `0` | Minimum on-screen size, in pixels, below which an instance is culled. |
| `--scatterscalevariance` | `0.5` | Random per-instance scale variation, `0..1`. |
| `--scatterseed` | `1337` | Placement RNG seed. Same seed + same source ⇒ same layout. |
| `--scatterfrustumoverscan` | `1.5` | Frustum overscan multiplier used when deciding what to keep resident. |

### Camera paths, capture and playback

| Switch | Value | Effect |
|---|---|---|
| `--record` | path | Record the camera path to this file. Ignored with a warning if `--play` is also given. |
| `--play` | path | Play back a path recorded with `--record`. Enables stats recording (`stats.csv` in the working directory) and forces the final resolution: 2880x1620 unless `--forcedresolution` or the config's `resolution.forcedWidth` / `forcedHeight` say otherwise. Failure to load the file is fatal. |
| `--pngdumpfreq` | N | Dump a PNG (`img_<frame>.png` in the working directory) of the playback frames that are multiples of N (0, N, 2N, ...). The dumps do not follow the recording's cuts: with views N frames long, frame N is the next view's first frame (one sample in accumulation), and N - 1 dumps the first view's last frame but frame N - 1 - k of view k (0-based). Use 1 (every frame) for the last frame of every view. **Playback only**; ignored without `--play`. |
| `--pngdumpstart` | frame | Playback frames before it are not dumped (the dumps stay on multiples of `--pngdumpfreq`). Default `0`. |
| `--pngdumpend` | frame | Playback frames after it are not dumped. Default unbounded. |
| `--videocapture`, `-vc` | path | Start recording the rendered output to this MP4 as soon as the first frame is presented. Codec / bitrate / FPS live in *Advanced > Scene & capture > Capture*. While recording, the animation advances by `1/FPS` per frame, so the video plays at real speed however slowly it renders. During `--play` the recording's own frame times drive the animation (one video frame per recorded frame), so the video is real-time only when the path was recorded while capturing at the same FPS. With HDR compositing the capture is 10-bit HEVC (PQ) even when H.264 is selected; a change of the render size or of HDR compositing ends the recording. A headless run whose capture cannot start or fails to write exits with code 1. |
| `--bench` | path | Run the in-process A/B benchmark described by this JSON file (below), then exit with 0. Not combinable with `--play`, `--record`, `--videocapture` or `--pngdumpfreq`. |
| `--benchout` | path | Per-frame CSV for `--bench`, overriding the spec's `output`. A relative path resolves against the working directory. |

#### Benchmark spec

The scene loads once. Each round renders every view under every variant (the
variant order rotates by one each round), each cell running `warmupFrames`
frames on the view's first camera, then `frames` measured frames: a fixed
camera advances the clock by `1/fps` per frame; a recording replays its
recorded clock. Frames that wait on a shader recompile are not counted
as warmup. Like `--play`, a bench run forces the final resolution (2880x1620
unless `--forcedresolution` or the config's `resolution.forcedWidth` /
`forcedHeight` say otherwise).

```json
{
  "warmupFrames": 60, "frames": 120, "rounds": 3, "fps": 60,
  "order": "rotate",
  "output": "out/clouds.csv",
  "settings": { "dlss.mode": 3 },
  "views": [
    { "name": "skyup", "recording": "recs/skyup.rec" },
    { "name": "fixed", "camera": { "eye": [0, 300, 0], "ctr": [10, 300, 0], "up": [0, 1, 0], "fov": 60 }, "time": 1000 }
  ],
  "variants": [
    { "name": "clouds" },
    { "name": "noclouds", "settings": { "environment": { "cloudCover": 0 } } }
  ]
}
```

- `views`: a `.rec` recording, or a fixed camera (`time` is the animation clock in ms;
  missing `eye` / `ctr` / `up` / `fov` keep the startup camera's). A recording
  shorter than the cell's frames starts over.
- `variants[].settings` and the common `settings`: `.nvforest` keys, nested or
  dotted. Each cell applies the startup state, then the common settings, then
  the variant's, exactly as *Reset to startup values* applies the startup
  state, so any runtime config key can be compared. A key no runtime reader
  uses (a typo, or a load-time key such as `assetLodding`) ends the run with
  exit code 1 before anything is measured, and so does a `camera` section:
  the camera belongs in `views[].camera`.
- `order`: `rotate` (default) or `fixed`. Relative paths resolve against the spec file.

Outputs: `<output>` holds one row per measured frame (`round, view, variant,
frame`, then the GPU time of every profiler section in us; the forest
instance counters, canceled allocations, and the item-pool occupancy and
adaptive LOD budget factor in per mille come from the latest completed frame,
a few frames after the timers' frame); `<output stem>_summary.csv` and
`_summary.txt` hold the median, p10 and p90 of each (view, variant, pass), its
delta against the first variant, and the minimum and maximum of the per-round deltas as a noise
estimate. Other forest-sample or Unreal Editor processes and a busy GPU at launch are
reported as warnings and in the summary.

### Presentation and device setup

| Switch | Default | Effect |
|---|---|---|
| `--vsync` | from config | Enable / disable V-Sync. Note that DLSS Frame Generation requires V-Sync off; the app warns and turns it off when Streamline reports `eVSyncOffRequired`. |
| `--forcedresolution` | `-1` (off) | Force the final render resolution, given as a **height** in pixels. Must be one of `720`, `1080`, `1440`, `1620`, `2160` — any other value exits with `Unsupported forced resolution`. |
| `--headless` | `0` | Run without a window (e.g. `--headless 1 --play path.rec`). **Only supported together with `--play` or `--bench`**; otherwise the app exits with an error. A shader that fails to compile or to become a pipeline ends a headless run with exit code 3 after logging the compiler diagnostics, instead of leaving the pass on its previous pipeline. If forest generation or the forest GPU initialization fails, the run continues without vegetation and exits with code 4 at the end. |
| `--rrpreset` | `F` | DLSS Ray Reconstruction startup preset: `Default`, `D`, `E` or `F` (case-insensitive), or the matching NGX enum value `0`, `4`, `5` or `6`. Any other value is rejected and the application exits. |
| `--nocamerabounds` | (flag) | Let the Fly/Walk camera leave the terrain footprint instead of being clamped to it. Applied after the config's `player` section so it always wins. |
| `--validation` | on in Debug | Enable the D3D12 debug layer (`d3d12SDKLayers.dll` from the `D3D12\` runtime folder). |
| `--allowdegraded` | (flag) | Run on a device / driver without partitioned TLAS and cluster acceleration structures, using a regular TLAS and no terrain. Without it the app exits with an error on such a device. |
| `--dred` | `1` | DRED breadcrumbs and page-fault reports, printed when the device is removed. Independent of the debug layer. The debug layer and DRED are the GPU validation tools of this application: NVIDIA ray tracing validation and Nsight Aftermath, which the Vulkan application offers, have no D3D12 path in nvpro_core2. |

Exit codes: `0` on success (including a finished `--play` / `--bench` and a
canceled startup dialog); `1` on a startup, configuration or loading error,
a lost device, a failed frame submission or another failed Direct3D 12 call on
the main thread, or a headless `--videocapture` run without a complete video;
`3` on a fatal error (an uncaught exception, `abort()`, a crash, a Direct3D 12
failure on a worker thread, or a shader failure in a headless run); `4` for a
headless run whose forest generation or GPU initialization failed.

### Configuration-only and command-line-only settings

A `.nvforest` file is a JSON object whose top-level keys and sections (`biome`,
`terrain`, `scatter`, `aircraft`, `animation`, `environment`, `rendering`,
`lights`, `lodControl`, `assetLodding`, `dlss`, `audio`, ...) map onto the
settings below and in the panels. The keys read at load are listed in the doc
block of `src/app_config.hpp`; *Advanced > Scene & capture > Capture > Save
parameters as...* writes a complete file to start from.

The forest/terrain **asset cache path** is config-only — a
top-level `cachePath` key in the `.nvforest`, feeding
`forestgen::setForestAssetCachePath` /
`terraingen::setTerrainAssetCachePath` (without it the caches go to the
working directory). Conversely `--record` is
command-line only: the config reader does not honor a `record` key,
so opening a config can never start overwriting a recording.

Cache files store asset paths relative to the `.nvforest`, and the cache
file names are keyed on those relative paths, so a content pack (config,
assets and `cachePath` folder) can be moved or copied to another machine
without rebaking. The keys only see each input's file name and size, so
after editing an asset in place without changing its size, clear the cache
folder.

The top-level `forestPtlasMaxInstanceCountPercentage` key (`0`–`100`, default
`100`) scales the PTLAS instance budget estimated at load. Lower it on GPUs
where the full-density forest does not fit in memory.

The budget assumes uniform plant density and the reference LOD distances, so
dense areas can ask for more. While `lodControl.adaptiveBudget.enabled` is on
(default), the foliage LOD switch distances are pulled in, down to
`minFactor` (default `0.5`), while the instance pool is more than
`highOccupancy` full (default `0.97`) or allocations are dropped, and restored
once it is less than `lowOccupancy` full (default `0.95`). Terrain and
scattered objects are not affected. The Forest LOD tab shows the occupancy
and the current factor.

The Streamline project GUID and NVIDIA-issued application id are
`streamline` keys in the `.nvforest` config (`projectId`, `applicationId`),
parsed in `src/app_config.cpp`. With neither set, the GUID falls back to
`project_identity::kProjectId` in `src/project_identity.hpp`.

## Runtime environment variables

The executable reads the following at startup; all are optional. They are
diagnostics knobs: `SL_*` for the Streamline / NGX integration, `DXFOREST_*`
for the application. The application's own variables share the `DXFOREST_` prefix; the Vulkan
version uses the same names with a `FOREST_` prefix. A *flag* is on when the
variable is set to a value that is neither empty nor starts with `0`; *any
value* means the variable only has to be set.

| Variable | Effect |
|---|---|
| `SL_DISABLE_MANUAL_HOOKING` | Any value. Initializes Streamline without `sl::PreferenceFlags::eUseManualHooking`; the app still calls `slSetD3DDevice` and wraps the DXGI factory with `slUpgradeInterface` (the swapchain is created from that proxy). Use to isolate frame-generation hooking issues. See `src/auxiliary/upscale_streamline.cpp`. |
| `SL_LOG_LEVEL` | Streamline's own log verbosity, routed into the application log: unset, empty or `0` turns it off (default); `2` selects verbose; any other value selects Streamline's default level. See `src/auxiliary/upscale_streamline.cpp`. |
| `SL_DISABLE_OTA` | Flag. Skips Streamline's over-the-air plugin update probe at `slInit`, so the run uses strictly the shipped plugin DLLs. See `src/auxiliary/upscale_streamline.cpp`. |
| `SL_FORCE_ENABLE_DLSS_G` | Any value. Re-enables DLSS-G plugin loading in the code paths that otherwise suppress it (for example on hybrid-graphics laptops). See `src/auxiliary/upscale_streamline.cpp`. |
| `DXFOREST_LOADER_PROBE` | Any value. Polls device liveness (`GetDeviceRemovedReason`) once per loading-screen frame and logs the init stage a device removal occurred in, plus per-stage splash-frame counts. Diagnostic only; it names the loading stage and splash-frame index of a device loss. See `src/forest_element.cpp`. |
| `DXFOREST_BAKE_TRACE` | Flag. Logs one flushed line per plant group before its heightmap-bake submit (so a device loss names the group) and, after a bake that did not come from the cache, the stamp coverage statistics. Off by default because it costs real wall-clock time. See `src/terrain/terrain_texture_baker.cpp`. |
| `DXFOREST_STAMP_DUMP` | Flag. Writes the composited heightmap stamp map into the working directory as raw 32-bit entries (`stamp_raw.bin`) plus 8-bit PGMs (height, coverage, sky visibility) for offline comparison with the vegetation density maps; `DXFOREST_STAMP_DUMP_TAG` suffixes the file names. Needs a stamp bake: on a stamp-cache hit it only logs a warning. See `src/terrain/terrain_texture_baker.cpp`. |
| `DXFOREST_SCATTER_STATS` | Any value. Logs the scattered-object budget state every 60 frames: instances placed / budget, reach scale, scatter and prop radius. Meant for headless runs that cannot read the panel. |
| `DXFOREST_WAKE_OFF` | Any value. Disables the player wake that pushes nearby foliage aside, and makes the config ignore its `animation.playerWake.enabled` key. Meant for headless runs that cannot reach the UI. |
| `DXFOREST_VERBOSE` | Flag. Lowers the log floor to debug level, which also shows the adapter and feature-tier report of the device setup. See `src/main.cpp`. |
| `DXFOREST_NO_TERRAIN` | Flag. Runs without the terrain: no tessellation table, no per-frame terrain cluster builds and no terrain TLAS instances; the terrain maps still load. Diagnostic only. See `src/terrain/terrain_dx12.cpp`. |
| `DXFOREST_NO_CLUSTERS` | Flag. Skips the forest cluster and merged-cluster geometries (CLAS and cluster BLAS); their instances stay inactive and the forest renders its regular BLAS geometries only. Diagnostic only. See `src/forest/forest_dx12_clusters.cpp`. |
| `DXFOREST_NO_TRIFETCH` | Flag. Keeps the per-vertex position buffers resident after the heightmap bake and compiles the hit shaders with `FOREST_NO_TRIFETCH`, so the forest hit shaders read `Geometry::positions` instead of fetching the triangle from the BLAS (terrain hits still fetch). Diagnostic only. See `src/renderer/renderer.cpp`. |
| `DXFOREST_TERRAIN_STAGES` | When `=N`, records only the first `N` of the seven per-frame terrain stages (coarse LOD, fine LOD, cluster instantiation, CLAS / BLAS setup, BLAS clusters insert, BLAS build, TLAS instance writes); later stages are skipped. Diagnostic only. See `src/terrain/terrain_dx12.cpp`. |
| `DXFOREST_DUMP_RT_STACK` | Directory. Writes the stack size of each ray-tracing shader and of the pipeline (`ID3D12StateObjectProperties`) to `rt<kind>_stack.txt` whenever a ray-tracing state object is built. Diagnostic only; the Vulkan application's `FOREST_DUMP_RT_STACK`. Driver statistics and SASS (the Vulkan `FOREST_DUMP_PIPELINES`) have no D3D12 path. See `src/renderer/ray_tracing_pipeline.cpp`. |
| `DXFOREST_RT_PROFILE` | Overrides the shader profile the ray-tracing libraries compile with (for example `lib_6_9`). Diagnostic only. See `src/renderer/ray_tracing_pipeline.cpp`. |
| `DXFOREST_DEBUG_SKY` | Flag. On frame 6, logs the mean and maximum of the baked sky environment map and five rows of its center column next to a CPU evaluation of the same sky model, and writes a tonemapped copy (`sky_envmap.ppm`) into the working directory. Diagnostic only. See `src/renderer/renderer.cpp`. |
| `DXFOREST_DEBUG_TLAS` | Flag. With the regular TLAS (`accelerationStructure.useRegularTlas`), copies the instance array back on frames 5, 60 and 200 and logs the live instances, masks, distinct BLAS, non-finite transforms and the forest readback counters. Diagnostic only. See `src/renderer/renderer.cpp`. |
| `DXFOREST_SUBMIT_TRACE` | Flag. Logs every direct-queue submission (frame, temporary and single-use lists; upload batches run on their own timeline) with its fence value, and the device-removed state at the init checkpoints, so the log order attributes a device removal to the list or init phase that caused it. Diagnostic only. See `src/dx12/dx12_context.cpp`. |

## CMake options

All options are listed by `cmake -L`; the notable ones:

| Option | Default | Purpose |
|---|---|---|
| `DXFOREST_AGILITY_SDK_VERSION` | `1.722.0-preview` | Microsoft.Direct3D.D3D12 NuGet version. 1.722.0-preview is the first version with the partitioned TLAS and cluster API; configuring with an older one stops with an error (see [Direct3D 12 SDKs](../README.md#direct3d-12-sdks)). |
| `DXFOREST_DXC_VERSION` | `1.10.2605.37-preview` | Microsoft.Direct3D.DXC NuGet version. |
| `USE_STREAMLINE_FG` | `ON` | Enable NVIDIA Streamline for DLSS Frame Generation, Reflex, and PCL. When `OFF`, the app still uses DLSS-RR through NGX directly. |
| `STREAMLINE_SDK_ROOT` | (empty) | Path to a local Streamline SDK root. If empty and `USE_STREAMLINE_FG=ON`, CMake downloads the version pinned by `STREAMLINE_SDK_VERSION`. |
| `STREAMLINE_SDK_VERSION` | `2.14.1` | Streamline SDK release tag used by the download fallback. |
| `DXFOREST_ENABLE_AUDIO` | `ON` | Build the audio subsystem (miniaudio playback, procedural aircraft drive). When `OFF`, the `external/miniaudio` submodule is not needed and the `audio` config section is parsed but ignored. |
| `DXFOREST_STRICT_WARNINGS` | `OFF` | Enable `/W4 /permissive-` on the executable target. Off by default because `nvpro_core2` headers warn under `/W4`. |
| `DXFOREST_VALIDATE_SHADERS` | `ON` | Compile every HLSL shader, including the test shaders, with `dxc.exe` as part of the build (`validate_shaders` target), so shader errors fail the build. The runtime compiles the shaders itself and does not consume these outputs. |
| `DXFOREST_BUILD_BACKEND_TEST` | `ON` | Build the test executables when `tests/` is present: `dx12_backend_test` (device bring-up, descriptor heap, buffers, staged uploads, images with mip generation and blits, runtime-compiled compute and graphics pipelines, GPU timers, a cluster build when available, and a BLAS / TLAS / `DispatchRays` round trip), `dx12_app_test` (headless frames, then a window with ImGui, a preview image and a screenshot) and `dx12_conformance_test` (conformance and stress tests of the nvpro_core2 D3D12 helpers and shader hosts: `--warp`, `--stress`, `--iterations N`, `--seed S`, `--filter name`). They run without any scene content. Also builds `capture_image_test`, which checks image formats and safe file replacement without a GPU, and, with `DXFOREST_ENABLE_AUDIO`, `audio_offline_test`, which renders the audio mix without a device and checks it. |
| `DXFOREST_BUILD_APP` | `ON` | Build the application executable. `OFF` builds only the backend library and the tests. |
| `NvproCore2_ROOT` | (searched) | Directory that contains the `nvpro_core2/` checkout to build against; searched in this repository and up to two folders above it. |
| `NGX_USE_STATIC_MSVCRT` | `OFF` | Link the NGX static library built against the static VC runtime (`/MT`) instead of the dynamic one (`/MD`). |
| `DLSS_USE_DEVELOP_LIBRARIES` | `OFF` | Copy the non-distributable `dev/` DLSS DLLs (debug overlay, Ctrl-Alt-F12) instead of the `rel/` ones, in any configuration. |
| `OMMLOD_BUILD_TESTS` | `ON` | Build the `ommlod_simplifier_test` unit test of the in-tree `ommlod` library and register it, with the `ommlod_shader_sync` check, for `ctest -C RelWithDebInfo -R ommlod` from the build folder. |
| `OMMLOD_INSTALL` | `OFF` in-tree | Generate the `ommlod` install and export rules. Defaults to `ON` only when `libs/ommlod` is configured on its own. |
| `OMMLOD_MESHOPTIMIZER_SOURCE_DIR` | `external/meshoptimizer/src` | meshoptimizer sources compiled into `ommlod`. Must be this repository's modified fork. |
| `OMMLOD_EIGEN_INCLUDE_DIR` | `external/eigen` | Eigen include root used by `ommlod`. |

## Build-time defines

These are not CMake cache entries; pass the `/D` ones via `CMAKE_CXX_FLAGS` or a
local `target_compile_definitions(...)` to opt in. Change the ones marked
*header* in the header their row names: `OUTPUT_RENDER_ALPHA` because the
shaders compiled at runtime read it, `PLANT_LOD_PROFILE`, `GLTF_LOADER_PROFILE`
and `ENABLE_EXEC_UI` because the header defines them unconditionally.

| Define | Set via | Effect |
|---|---|---|
| `DXFOREST_ENABLE_OVERLAP_LIMIT` | `/D` | Re-enables the per-candidate AABB overlap rejection in `exceedsOverlapLimit` (`src/forest/forest_generator.cpp`). Off by default because the spatial query is too slow at shipping forest densities. |
| `DXFOREST_ENABLE_OMM_CALIBRATION_LOG` | `/D` | Prints per-OMM and per-micro-triangle average byte costs (the metrics in the paper). Triggers an extra scene upload; do not ship enabled. |
| `DXFOREST_ENABLE_BLAS_SIZE_REGRESSION_LOG` | `/D` | Fits the buffer-size regression that produces the per-element cost coefficients in the paper. Pulls `<Eigen/Dense>` into the TU; do not ship enabled. |
| `DXFOREST_ENABLE_TRIANGLE_CLUSTER_REGRESSION_LOG` | `/D` | Fits the per-cluster element-buffer byte regression used to derive the per-OMM/per-non-OMM cost coefficients in the paper. Pulls `<Eigen/Dense>` into `forest_dx12_clusters.cpp`; do not ship enabled. |
| `DXFOREST_ENABLE_CLUSTER_BLAS_SIZE_REGRESSION_LOG` | `/D` | Fits the per-cluster CBLAS-size regression that produces the per-cluster CBLAS cost numbers in the paper. Same constraints as above. |
| `SL_DISABLE_SIGNATURE_NOISE_FILTER` | `/D` | Bypasses the RAII guard that drops Streamline's "signed by NVIDIA and the signature was verified" `printf` lines from stdout. Useful when investigating which SL plugin and NGX model DLLs are loaded. See `src/auxiliary/upscale_streamline.cpp`. |
| `DXFOREST_DEBUG_SHADER_VALUES` | `/D` | Shows the "Debug shader values" section of the Diagnostics tab: the free `debug*` slots of the terrain readback struct (`TerrainShaderOutput` in `shaders/renderer/render_shaderio.h`) that any shader can write for an experiment. The slots stay in the struct either way. |
| `OUTPUT_RENDER_ALPHA` | header | Writes the render (coverage) alpha into the output alpha channel instead of the primary-hit distance, for material captures. Volumetric fog reads that distance, so fog is forced off. Defined (commented out) in `shaders/renderer/render_shaderio.h`. |
| `FOREST_PTLAS_UPDATE_PATH` | `/D …=1` | Compiles in the PTLAS `UPDATE_INSTANCE` path (resident instances re-pointed instead of rewritten) and passes the value to the forest shaders. Off by default: it loses the device on hybrid-graphics systems, so re-validate on the target drivers before enabling. The forest shaders receive it under the same name, hence no `DXFOREST_` prefix. Defined in `src/renderer/accel_partitioned.hpp`. |
| `DXFOREST_ENABLE_PTLAS_PING_PONG` | `/D …=1` | Builds the PTLAS out of place into a second full-size buffer, a workaround for drivers that reject in-place updates. Off by default. Defined in `src/renderer/accel_partitioned.hpp`. |
| `PLANT_LOD_PROFILE` | header | `1` prints a per-phase breakdown of the cold-cache plant LOD bake. Defined as `0` in `src/forest/plant_lod/plant_lod_internal.hpp`. |
| `GLTF_LOADER_PROFILE` | header | `1` accumulates per-phase glTF load timings (parse, geometry, materials, textures, buffers, BLAS). Defined as `0` in `src/scene/gltf_loader.hpp`. |
| `ENABLE_EXEC_UI` | header | `0` builds without the Quick controls window. Defined as `1` in `src/forest_element.hpp`. |

## Packaging a redistributable

Packaging needs Python 3.10 or newer.

Run `python package.py <out-dir> [config.nvforest]` to assemble a
redistributable folder: executable + DLLs + the Agility runtime folder
`D3D12\` + the shader trees compiled at runtime (`shaders\` with the
HLSL sources and headers, `libs\ommlod\{shaders,include}\` with the
OMM bake kernel, and `nvdx12\shaders\` with `bindless.h` from the
nvpro_core2 checkout the build used),
plus, when a `.nvforest` is given, that scene and every asset it references
under `<out-dir>\assets` so the packaged executable starts with no arguments.
The folder also gets a `README.md` generated from `docs\package_readme.md`,
the application `LICENSE`, and a `PACKAGE-LICENSES\` folder with the notices of
every redistributed component (the Agility SDK, DXC, DLSS, Streamline and
Slang texts come from the build tree's `_deps\`; `--build-dir` names
another build folder). License and readme
files found next to a copied asset travel with it, so the pack's own
`README.md` and `LICENSE` end up under `assets\`.
Referenced audio clips are collected whether their paths are absolute, relative
to `audio.folder`, or relative to the configuration file when no folder is set.
Cache data (the `cachePath` folder, any folder named `cache`, `*_cache_*.bin`
files) and version-control metadata are omitted; the packaged app bakes its
cache on first run. The destination must be a new or empty directory so
previous DLLs, assets and caches cannot be carried into the package.

The script uses the selected CMake cache (`_build` by default;
`--build-dir` selects another) to locate `<output root>/_bin/<config>`.
The default configuration is `Release`; `--build-config` selects another.
The build cache must belong to this checkout and match the requested
configuration for a single-configuration generator. Produce a `Release`
build before packaging, or select an existing `RelWithDebInfo` build:

```
cmake --build _build --config RelWithDebInfo --parallel
python package.py <out-dir> D:\Assets\my_forest.nvforest --build-config RelWithDebInfo
```

Packaging requires `DLSS_USE_DEVELOP_LIBRARIES=OFF` in the selected build
cache and a non-Debug build. Development DLSS DLLs are not redistributable,
even when copied into a Release output folder. Streamline DLLs explicitly
marked `DEVELOPMENT`, `DEBUG` or `NOT FOR PRODUCTION` are also rejected;
use production Streamline binaries when packaging. Missing required inputs,
invalid model JSON and external model URIs that escape the model's directory
are rejected. Keep external glTF/GLB buffers and images inside that directory;
embedded data URIs are supported.

`package.py` copies an explicit allow-list of executable + DLLs + the
`D3D12\` runtime + shaders + referenced assets rather than walking the
working tree, so scratch files left in a working checkout stay out of the
redistributable. It is the supported way to build a redistributable:
`cmake --install` lays out the executable, DLLs and shader trees but none of
the license texts.

Run the packaging checks without a GPU or scene assets:

```
python -m unittest discover -s tests -p test_package.py
```

## User interface

The application has a menu bar with a toolbar, a Quick controls panel and a
search-filterable Advanced panel.

### Loading screen

While the renderer initializes (scene, terrain, plant LOD bake, RT
pipelines, accel structures), the window shows a splash image with
an ImGui-rendered console overlay at 50% opacity that mirrors every log
line. The init runs on a worker thread, so the splash and the log stay
live for the whole load.

* Splash image: `media/splash.jpg`, embedded into the executable at
  build time as an `RCDATA` resource (`src/app_resources.rc.in`), so a
  shipped `.exe` needs no `media/` folder next to it; replace it and
  rebuild to change it. The image fills the window and is center-cropped
  on the long axis. If the resource cannot be decoded the splash falls
  back to a dark background with the same log overlay (look for a
  `Splash image ...` warning).
* The log mirror remains available after loading: open it with
  `Ctrl+Shift+L` or via `View > Log Window` (not in fullscreen while the
  controls are hidden).

### Menu bar

- **View** — toggle the visibility of the **Quick controls** and
  **Advanced** panels and of the **Key bindings** legend, jump straight
  to fullscreen, and choose whether fullscreen also hides the panels
  (**Hide controls in fullscreen**, on by default).
- **Toolbar (icon strip)** — one-click toggles with tooltips; an active
  toggle has a green background. Controls that do not fit move into **More**,
  with capture and fullscreen given priority in the visible strip.
  - Rendering and capture controls:
    - Foliage LOD freeze / resume (forest icon + play/pause).
    - Terrain LOD freeze / resume (landscape icon + play/pause).
    - Animation pause / resume (single circle play/pause icon).
    - Mute / unmute all audio (grayed out when no audio device is
      available; omitted when audio is disabled at build time).
    - Save image (timestamped PNG in the working directory).
    - Toggle video capture (timestamped MP4; settings live in
      Advanced > Scene & capture > Capture).
    - Enter / leave fullscreen.
  - Scene and player controls:
    - Walk / Fly / Aircraft player-mode buttons (mutually exclusive,
      the active mode is highlighted).
    - Aircraft camera dropdown (Chase / Detached free / Orbit / Drone;
      disabled outside Aircraft mode).
    - Movement speed slider for the current mode (the mouse wheel
      drives the same value in Fly, Detached free, Chase and Drone; Walk
      shows the walk / run pace, read-only).
    - Flashlight on/off (same as the `E` key).
    - Aircraft fleet on/off (count and per-fleet camera live in
      Advanced > Scene & capture > Player & aircraft).
    - DLSS mode quick-pick (same choices as the Quick controls panel).

Saving an image or parameters shows the result and full destination path in a
status panel, with **Copy path** and **Dismiss** buttons. Success messages fade
after ten seconds; errors remain until dismissed or another operation reports a
result. Video capture reports start, failure, and completed save; the Capture
section also shows the current recording's output path. A change in output
resolution ends the recording and reports the reason.

### Quick controls panel

The most-used controls. Every section except Audio opens by default:

- **Environment** — time of day (Play / cycle-duration / Now and a
  season slider), sky brightness, volumetric-fog master toggle,
  local-lights master toggle, wind strength and direction.
- **Audio** (builds with `DXFOREST_ENABLE_AUDIO`) — master volume and
  one slider per bus (Ambience, Footsteps, Player, Aircraft, Spell),
  plus a status line when the audio system is inactive or a clip
  failed to load.
- **Forest LOD** — LOD switch distance factor, Min/Max LOD override (the
  terrain and foliage freeze toggles are toolbar buttons).
- **Rendering** — three sub-sections under one header:
  - Render mode dropdown (Beauty, Heatmap, Instances, BLASes,
    Animated instances, Partitions, Partitions occupancy, Updated
    partitions, Levels of detail, Wireframe, Minimal) with the
    heatmap scale slider beneath it. The heatmap times rays with a shader
    clock, which HLSL does not have, so it shows a flat tint here.
  - Resolution (master "Force final resolution" toggle + the
    supported preset modes 720p / 1080p / 1440p / 1620p / 2160p —
    custom resolution lives in Advanced).
  - DLSS mode selector (Off / Off (accumulation) / Minimum
    resolution / Optimal resolution / DLAA - Native resolution), the RR and FG toggles,
    the Frame Generation "Generated frames" slider, and a live `Input WxH → Output WxH` readout.
- **Capture & display** — Save image / Save HDR / Fullscreen.

Animation freeze is on the toolbar only. Everything else is in the
Advanced panel.

### Advanced panel

A tabbed workspace with a search box at the top. The application's own
sections open by default; the subsystem sub-headers (wind simulation,
terrain, scattered objects, forest statistics) start collapsed. Typing
in the box lists every matching section across all tabs, grouped by tab;
click a result to select its tab, expand the matching section and scroll it
into view. The case-insensitive match covers section titles and a per-section
keyword list (e.g. `anisotropy`, `froxel`, `flashlight`, `frame generation`),
and each tab hides the sections that do not match. The X button clears the
filter.

Tabs:

- **Forest LOD** — the per-LOD partition/coverage table, visibility-
  based updates, animation stop distance, terrain / vegetation /
  scattered-object visibility, the terrain and foliage LOD freezes,
  switch distance factor, out-of-frustum multiplier, Min/Max LOD override,
  adaptive LOD budget, wind-LOD influence, plant selection.
- **Scene & capture** — aircraft & fleet, player modes, scattered objects, resolution
  (including custom width/height + linear upscaling factor), camera,
  screenshot / HDR / video / parameters saving. Scene sources are chosen
  on the command line or in the `.nvforest` file only.
- **Rendering** — GI depth and Russian-roulette compensation, the
  environment-sampling toggles, primary-only shading, material
  toggles (textures, leaf specularity / subsurface),
  plant base blend.
- **Sky & volumetrics** — sky toggles + cloud cover, atmosphere &
  fog (cloud detail, fog density, dust, froxel quality, light
  contribution).
- **Lighting & tonemap** — exposure, tone mapping curves, bloom,
  local adaptation, HDR display, sky env-map, light density &
  per-type editors, environment lights (flashlight, intensities).
- **DLSS** — upscaling mode (Off / Off (accumulation) / Minimum resolution /
  Optimal resolution / DLAA - Native resolution), the Ray Reconstruction toggle and its preset selector
  (Default / D / E / F, defaulting to F — presets G..O are marked
  "do not use" by NGX and are not offered), guide-buffer cleanup,
  visualization modes, and the Frame Generation controls.
- **Wind** — wind mode (random breeze / simulated), strength and
  direction, the player-wake controls, the wind-speed overlay, plus
  the full wind solver controls.
- **Audio** (builds with `DXFOREST_ENABLE_AUDIO`) — the mixer and its
  bed diagnostics, per-clip-set levels, and the procedural ion drive.
- **Acceleration & memory** — regular TLAS vs. PTLAS,
  prefer-fast-trace, and the terrain heightmap / tessellation knobs.
- **Stats** — live plant / instance / partition / BLAS counts, plus
  the acceleration-structure size and forest/terrain memory tracker.
- **Diagnostics** — walk-mode debug readouts, gamepad axis visualization,
  DLSS-G frame-generation diagnostics (and, when built with
  `DXFOREST_DEBUG_SHADER_VALUES`, the shader debug readback slots).

The visibility of both panels and of the key-bindings legend persists across
runs through ImGui's settings INI file; "Hide controls in fullscreen" is the
`.nvforest` key `hideControlsInFullscreen` (written by *Save parameters as...*,
restored by *Reset to startup values*). The search text is not saved.
