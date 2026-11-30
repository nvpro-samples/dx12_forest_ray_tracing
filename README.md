# dx12_forest_ray_tracing

![A path-traced forest rendered by the demo](media/splash.jpg)

Direct3D 12 ray-tracing demo showing how to render large dynamic forests
in real time by combining three DirectX Raytracing features:

- **[Partitioned TLAS](https://microsoft.github.io/DirectX-Specs/d3d/Raytracing2.html)** (
  `D3D12_RTAS_PARTITIONED_TLAS_*` operations recorded with
  `ExecuteIndirectRTASOperations`) — incremental rebuilds of the
  top-level acceleration structure. Active zones of a 2D quadtree over the
  world map to PTLAS partitions, and only the partitions whose instances
  changed are rebuilt, so per-frame work scales with what changed, not with
  the total instance count.
- **[Cluster Acceleration Structures](https://microsoft.github.io/DirectX-Specs/d3d/Raytracing2.html)** (
  cluster templates, CLAS and BLAS-from-CLAS operations) — runtime
  tessellation of terrain into CLAS templates that are cheaply
  instantiated per frame. The terrain BLAS is built fresh every frame
  from compute output; no static terrain mesh exists on the GPU. Plant
  LODs use CLAS too: the bake splits each plant's LOD-1 geometry per bone
  into clusters that the intermediate LODs share, and each of them adds
  only a cluster BLAS over them; LOD 0 and the final AABB-proxy LOD use
  regular BLASes (see
  [IMPLEMENTATION_NOTES.md](IMPLEMENTATION_NOTES.md#bake-time-pipeline-one-shot-per-scene)).
- **[Opacity Micromaps](https://microsoft.github.io/DirectX-Specs/d3d/Raytracing.html)** (
  `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_ARRAY`
  and `D3D12_RAYTRACING_GEOMETRY_TYPE_OMM_TRIANGLES`) — per-triangle
  1-bit (2-state) opacity grids baked from the foliage geometry at scene
  load (and cached), so traversal resolves leaf transparency in hardware
  and the foliage needs no any-hit shader.

The ray-tracing shaders use **Shader Execution Reordering** (Shader
Model 6.9 `dx::HitObject`) to coherence-sort hits before shading. The
application also integrates **NVIDIA DLSS Ray Reconstruction** (via NGX
for D3D12) and optionally **DLSS Frame Generation + Reflex + PCL** (via
Streamline for D3D12).

Shaders are HLSL, compiled at run time with dxc: Shader Model 6.6 for
compute (6.9 for `bake_heightmap_delta.comp.hlsl`, whose ray queries trace
against opacity micromaps), 6.10 for the ray-tracing libraries (6.9 on
devices without Shader Model 6.10),
all through the SM 6.6 `ResourceDescriptorHeap` bindless path. The shader
I/O headers under `shaders/` are compiled by both C++ and HLSL.

## Paper

The techniques in this demo are described in:

> **Real-time Path Tracing of Massive Dynamic Foliage.**
> Dirk Gerrit van Antwerpen, Edd Biddulph, Pascal Gautron, Christoph Kubisch,
> Jan Schmid, Martin Stich.
> *High-Performance Graphics 2026.*
> <https://dl.acm.org/doi/10.1145/3820021>

## Requirements

- **Windows 10/11, 64-bit**, with **Visual Studio 2022** or newer and the
  **Windows 10/11 SDK**. The application is Direct3D 12 only; CMake
  stops on any other platform.
- **CMake 3.22+** (matches the policy floor in `CMakeLists.txt`), with
  Ninja or the Visual Studio generator, and **Git** for the submodules.
- **Internet access** on the first configure, which downloads the Agility
  SDK, DXC, DLSS, Streamline and Slang SDKs.
- **Python 3.10** or newer, for packaging and the package checks in CTest.
- **Vulkan SDK** (LunarG). The application does not use Vulkan; the SDK
  is needed only because the configure step of `nvpro_core2` requires
  its headers. No Vulkan library is built or linked.
- **GPU and driver:** an NVIDIA RTX GPU with ray tracing tier 1.1,
  Shader Model 6.6 and enhanced barriers at minimum, and **NVIDIA driver 621.01
  or newer** with support for DXR 1.2 opacity micromaps, Shader Execution Reordering,
  Partitioned TLAS, cluster acceleration structures and Shader Model 6.10.
  **Resizable BAR** must be enabled (the D3D12 GPU upload heap); the app
  exits with an error otherwise. Blackwell-class GPUs run the full-density
  forest. On Ada or Ampere GPUs, lower the top-level
  `forestPtlasMaxInstanceCountPercentage` key of the `.nvforest` file
  (`0`–`100`, default `100`) if the forest does not fit in GPU memory.
- **The forest content pack** (see [Getting the assets](#getting-the-assets)):
  the application has no built-in or procedurally generated scene.
- **Windows Developer Mode** on: partitioned TLAS and clusters are preview
  features of the Agility SDK, which the application turns on with `D3D12EnableExperimentalFeatures`.
- **Disk:** about 4 GB for the content pack, plus about 1.4 GB for the cache
  the first launch writes. An SSD is strongly recommended.
- **Memory:** 32 GB of system RAM is recommended. With the shipped content
  pack, the first launch's cache bake peaks at about 25 GB; later launches
  need less.
- **Paths:** the scene, cache and install folder paths must be representable
  in the system code page.

### Direct3D 12 SDKs

The project compiles against the Agility SDK, not against the D3D12
headers of the Windows SDK, and ships the Agility runtime next to the
executable. CMake downloads the Microsoft.Direct3D.D3D12 Agility SDK
(`DXFOREST_AGILITY_SDK_VERSION`, default `1.722.0-preview`) and the
Microsoft.Direct3D.DXC shader compiler (`DXFOREST_DXC_VERSION`, default
`1.10.2605.37-preview`) from NuGet. Agility SDK 1.722.0-preview is the
first public release with the partitioned TLAS and cluster API
(`ID3D12DeviceRaytracing2`, `ID3D12CommandListRaytracing2`), which the
renderer requires: configuring with an older version stops with an error.
The ray-tracing shaders compile with Shader Model 6.10, or 6.9 on a device
without it.

A device or driver without partitioned TLAS / cluster support makes the
app **exit with an error** unless it is
started with `--allowdegraded`; with the switch the forest falls back to a
regular TLAS and the **terrain is disabled**, because the terrain pipeline
has no non-cluster path. Everything else (OMMs, SER, DLSS) works.

The build copies the Agility runtime (`D3D12Core.dll`,
`d3d12SDKLayers.dll`) into `<exe dir>/D3D12/` and the shader compiler
runtime (`dxcompiler.dll`, `dxil.dll`) next to the executable. The
executable exports `D3D12SDKVersion` / `D3D12SDKPath`, so the system
D3D12 loader picks that runtime up without any installation.

## Getting the assets

The application needs a scene to run and generates none itself: the plants
come from SpeedTree XML files, the terrain from height maps or LAZ files, and
none of them is part of this repository. Download the content pack
from [https://developer.download.nvidia.com/ProGraphics/nvpro-samples/forest_ray_tracing_assets_20261112.zip](https://developer.download.nvidia.com/ProGraphics/nvpro-samples/forest_ray_tracing_assets_20261112.zip). It is released by NVIDIA under the MIT
License, with some third-party items under CC0 1.0 and CC BY 4.0; see the
`README.md` and `LICENSE` inside the pack. Unzip it anywhere and launch the
`.nvforest` file at its root.

The first launch takes a few minutes: the application builds the terrain,
turns the plant library into level-of-detail meshes and opacity micromaps,
lays out the forest and writes the result to the cache folder named by the
`.nvforest`. Later launches reuse the cache.

## Building

The project is a CMake build. [nvpro_core2](https://github.com/nvpro-samples/nvpro_core2)
and most third-party libraries under `external/` are git submodules
(meshoptimizer is vendored), so clone recursively (or run
`git submodule update --init --recursive` in an existing checkout). The
submodule is the supported setup: it pins an `nvpro_core2` revision that
contains the D3D12 helpers (`nvdx12`, `nvdx12app`) required by this application.
Use that pinned revision when reproducing a build.
`cmake/FindNvproCore2.cmake` also builds against another checkout given
through `NvproCore2_ROOT` (the directory that contains `nvpro_core2/`),
provided it has `nvdx12` (configuring stops otherwise). Standard recipe:

```
git clone --recursive https://github.com/nvpro-samples/dx12_forest_ray_tracing.git
cd dx12_forest_ray_tracing
cmake -S . -B _build
cmake --build _build --config RelWithDebInfo --parallel
```

The first configure downloads the pinned Agility SDK, DXC, DLSS and
Streamline SDKs (and Slang, through `nvpro_core2`) into the build tree's
`_deps/`. A warning that the Slang download from its CDN failed is harmless:
the download falls back to GitHub.

`tools\configure_ninja.cmd [extra -D options]` configures a Ninja
RelWithDebInfo build in `_build_ninja` from a Visual Studio developer
environment (`tools\vsenv.cmd` locates it); Ninja gives fast incremental
compiles of single translation units. The build also needs that
environment, so build it with `tools\vsenv.cmd cmake --build _build_ninja`.

The application links against `libs/ommlod/` in-tree. There is no
external dependency on a separate `ommlod` package.

The CMake options and build-time defines are listed in
[docs/REFERENCE.md](docs/REFERENCE.md#cmake-options).

### Built executable

The CMake target, and therefore the executable, is named after the checkout
folder. For an unmodified clone the executable is
`_bin/<config>/dx12_forest_ray_tracing.exe`; a clone into `my-forest-fork/`
produces `my-forest-fork.exe`.

Next to it sit the `D3D12/` runtime folder, `dxcompiler.dll`, `dxil.dll`
and the DLSS and Streamline DLLs, all copied by the build. The shaders are
not copied: the executable compiles them from the source tree's `shaders/`
(and `libs/ommlod/`, and `nvdx12/shaders` of the nvpro_core2 checkout the
build used), and only falls back to copies next to the executable, as in a
package.

With Python 3.10 or newer, `python package.py <out-dir> [config.nvforest]` assembles a
redistributable folder from `_bin\Release\` by default (add `--build-config RelWithDebInfo`
for the configuration built above); see
[Packaging a redistributable](docs/REFERENCE.md#packaging-a-redistributable).

## Running

Launch the executable with a forest configuration file:

```
dx12_forest_ray_tracing.exe "D:\Assets\my_forest.nvforest"
```

Dragging a `.nvforest` file onto the executable works too. Without arguments,
the application loads the first `.nvforest` in an `assets` folder beside the
executable, and opens a file dialog when there is none. `--biome` and
`--terrain` override the configuration's plant and terrain sources with a
folder of SpeedTree XML plants and a folder of LAZ terrain files; without any
configuration (no file and no `assets` folder) they define the scene. There is
no procedural plant generator, so `--biome` is then required;
`--terrain procedural` only replaces the terrain with a flat debug plane.

`<exe> --help` lists every switch; the full reference, with defaults, is in
[docs/REFERENCE.md](docs/REFERENCE.md#command-line-switches). The most used:

| Switch | Effect |
|---|---|
| `--forcedresolution 1080` | Force the output height in pixels: `720`, `1080`, `1440`, `1620` or `2160`. |
| `--vsync 0` | Override the scene's V-Sync setting. Frame Generation needs V-Sync off. |
| `--rrpreset F` | DLSS Ray Reconstruction preset: `Default`, `D`, `E` or `F`. |
| `--record path.rec` | Record the camera path to a file. |
| `--play path.rec` | Replay a recorded camera path and write per-frame statistics to `stats.csv`. |
| `--headless 1` | Run without a window; only together with `--play` or `--bench`. |
| `--videocapture path.mp4` | Record the rendered output to an MP4 file. |
| `--nocamerabounds` | Let the camera leave the terrain footprint. |
| `--allowdegraded` | Run without partitioned TLAS / clusters: regular TLAS, no terrain (see [Direct3D 12 SDKs](#direct3d-12-sdks)). |

Boolean switches take a numeric value (`--vsync 0`, not `--vsync false`).

### Recordings

`recordings/` holds camera paths recorded in the content-pack scene:
`over_treetops.rec`, `through_trees_fast.rec` and `zoom_out.rec`. A benchmark
run replays one without a window and writes `stats.csv` to the working
directory:

```
dx12_forest_ray_tracing.exe <scene>.nvforest --play recordings/zoom_out.rec --headless 1
```

## Controls

Press `H` in the application for the key-bindings overlay. The
[user interface](docs/REFERENCE.md#user-interface) section of the reference
describes the panels.

The application has three player modes: **Fly** (free-flying camera, the
default), **Walk** (walking on the terrain with physics) and **Aircraft**
(drone-style controls with physics).

### Keyboard

| Key | Action |
|-----|--------|
| H | Toggle the key bindings overlay |
| F11 | Toggle fullscreen |
| Esc | Exit fullscreen |
| R | Recompile all shader pipelines (the viewport must be hovered) |
| M | Cycle player mode (Walk -> Fly -> Aircraft -> Walk) |
| Home | Return to the starting position (the camera, or the aircraft in aircraft mode) |
| V | Cycle aircraft camera modes (Chase / Detached free / Orbit / Drone) |
| F | Cast spell (shoots a light projectile) |
| E | Toggle flashlight |
| X | Drop flashlight |
| T | Place a torch at the player's position |
| C | Crouch (walk mode) |
| Space | Jump / climb (walk mode) |

The movement keys are bound to key *positions*, not to printed letters, so the
cluster stays under the left hand on any layout: an AZERTY keyboard drives it
with ZQSD, a Dvorak one with `,AOE`. The key-bindings overlay (H) shows the
labels your own keyboard uses. The named action keys above (F, E, X, T, M, V,
...) are the letters printed on the keycaps; one that your layout puts on a
movement key (E on Dvorak, R on Colemak, H on Workman, Ctrl+Q on AZERTY) is
ignored, so moving never triggers it, and the overlay dims it.

| Key | Fly / Walk mode | Aircraft mode |
|-----|-----------------|---------------|
| W/S, Up/Down | Move forward / backward | Pitch forward / backward (move forward / back) |
| A/D, Left/Right | Strafe left / right | Yaw left / right (rotate) |
| Shift | Ascend (fly mode); toggle walking / running pace (walk mode) | Ascend |
| Ctrl | Descend (fly mode) | Descend |

### Mouse

- **Left-click drag** — Look around (Fly, Walk and the aircraft's Detached free camera).
- **Right-click drag** — Pitch / roll in aircraft Chase and Drone modes.
- **Alt + Left-click** — Pick the plant under the cursor (see Advanced > Forest LOD > Plant selection).
- **Left/Right-click drag** — Orbit around the aircraft (aircraft Orbit mode).
- **Middle-click drag** — Pan camera.
- **Scroll wheel** — Fly and the aircraft's Detached free camera: camera speed (tops out at 343 m/s); aircraft Chase / Drone: flying speed; Orbit: zoom. Walk keeps the walk / run pace (Shift); with Collision & climbing off it walks at the camera speed, which the wheel sets.

### Gamepad (Xbox layout)

| Button | Action |
|--------|--------|
| D-pad Up | Cycle player mode (Walk -> Fly -> Aircraft -> Walk) |
| D-pad Right | Cycle aircraft camera modes |
| D-pad Down | Place torch |
| D-pad Left | Toggle flashlight |
| X | Cast spell |
| Y | Drop flashlight |

| Input | Fly mode | Walk mode | Aircraft mode (Mode 2 drone controls) |
|-------|----------|-----------|---------------------------------------|
| Left Stick | Move forward / back, strafe left / right | Move forward / back, strafe left / right | Y: throttle (up = ascend); X: yaw |
| Right Stick | Look around | Look around | Y: pitch (up = fly forward); X: roll / strafe |
| LB/RB | Descend / Ascend | — | Cast spells |
| LT/RT | Decrease / increase movement speed | — | Decrease / increase movement speed |
| A | — | Jump / climb | — |
| B | — | Crouch (held) | — |
| RT | — | Cast spell | — |
| L3 (left stick click) | — | Toggle walking / running pace | — |

Each trigger press changes the speed in proportion to how far the trigger
travels; holding it does not keep changing it. In Walk mode the buttons follow the usual first-person layout.

### Aircraft camera modes

In aircraft mode, press V (keyboard) or D-pad Right (gamepad) to cycle
through:

1. **Chase** — Camera follows behind and above the aircraft; the mouse controls pitch/roll.
2. **Detached free** — Free-flying camera like Fly mode (WASD moves, mouse looks, wheel changes speed); the aircraft stays in place.
3. **Orbit** — Camera orbits around the aircraft: mouse orbits, wheel zooms in/out.
4. **Drone** — Fixed camera position, controls move the aircraft.

## Documentation

| Document | Contents |
|---|---|
| [CONTRIBUTING.md](CONTRIBUTING.md) | Development workflow, test commands and contribution requirements. |
| [IMPLEMENTATION_NOTES.md](IMPLEMENTATION_NOTES.md) | Architecture overview for new graphics/D3D12 engineers. Covers the per-frame pipeline, the multi-pass forest plant instancing chain (PTLAS-driven), the runtime terrain tessellation pipeline (CLAS-driven), the OMM bake, the upscaling/frame-generation chain, and the init/teardown order. **Read this first.** |
| [docs/REFERENCE.md](docs/REFERENCE.md) | Command-line switches, configuration-only settings, environment variables, CMake options, build-time defines, packaging and the user interface. |
| [docs/DX12_PORTING_GUIDE.md](docs/DX12_PORTING_GUIDE.md) | The rules the D3D12 backend and the HLSL shaders follow: shader addresses, the descriptor heap, the global root signature, enhanced barriers, the Agility SDK and the partitioned TLAS / cluster API, the shader vocabulary of `shaders/glsl_compat.h`, plus a correspondence table to the Vulkan sample `vk_forest_ray_tracing` for readers of both. |
| [libs/ommlod/IMPLEMENTATION_NOTES.md](libs/ommlod/IMPLEMENTATION_NOTES.md) | Internals of the in-tree `ommlod` library: skeleton merging, mesh simplification, OMM proxy generation, the GPU bake. For library contributors. |
| [libs/ommlod/INTEGRATION_NOTES.md](libs/ommlod/INTEGRATION_NOTES.md) | Step-by-step guide for integrating `ommlod` into another application: LOD generation, instance grouping, OMM generation, OMM baking, and runtime usage. |

## Licenses

dx12_forest_ray_tracing is licensed under Apache 2.0. Please see the copyright notice in [LICENSE](LICENSE).

This repository includes the following pieces of open-source software:
* cereal (see PACKAGE-LICENSES/cereal-LICENSE.md)
* eigen (see PACKAGE-LICENSES/eigen-LICENSE.md)
* LASzip (see PACKAGE-LICENSES/LASzip-LICENSE.md)
* meshoptimizer (see PACKAGE-LICENSES/meshoptimizer-LICENSE.md)
  * Meshoptimizer has been forked and modified from [upstream commit 5b3becdaff6d6f98cd05dbdd89974ccdd4615e5b](https://github.com/zeux/meshoptimizer/tree/5b3becdaff6d6f98cd05dbdd89974ccdd4615e5b). In addition to the copyright notice, places where NVIDIA has made modifications are wrapped by `/* NVIDIA BEGIN */` and `/* NVIDIA END */` markers; single changed lines end with `// NVIDIA`. Like all packages, it contains a copy of its own license that matches the one in PACKAGE-LICENSES.
* miniaudio (see PACKAGE-LICENSES/miniaudio-LICENSE)
* nvpro_core2 (see nvpro_core2/LICENSE and its dependencies in nvpro_core2/PACKAGE-LICENSES)
* tinyxml2 (see PACKAGE-LICENSES/tinyxml2-LICENSE.txt)

`shaders/nvpro` holds modified HLSL ports of nvpro_core's `nvvkhl/shaders`
headers; the third-party code in them (minimal AgX, MIT) is covered by
PACKAGE-LICENSES/minimal-agx-LICENSE.md.

At configure time CMake downloads the NVIDIA DLSS SDK (NVIDIA RTX SDKs
License), the NVIDIA Streamline SDK (MIT; plugins under their own licenses),
Slang (Apache-2.0 WITH LLVM-exception) and the Microsoft Agility SDK and DirectX Shader Compiler NuGet packages (under
Microsoft's license terms) into the build tree. They are not part of this
repository and are governed by their own licenses. Their license texts
ship with the redistributable: `package.py` reads them from the build
tree's `_deps\` and writes them into the package's `PACKAGE-LICENSES\`
(see [Packaging a redistributable](docs/REFERENCE.md#packaging-a-redistributable)).

## Trademarks

NVIDIA, RTX, DLSS and Reflex are trademarks and/or registered trademarks of
NVIDIA Corporation. Microsoft, DirectX and Direct3D are trademarks of the
Microsoft group of companies. Vulkan is a registered trademark of the Khronos
Group Inc. SpeedTree is a registered trademark of Unity Technologies. Other
names may be trademarks of their respective owners.
