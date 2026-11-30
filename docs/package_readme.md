# {exe_stem}

Direct3D 12 ray-tracing demo that renders a large dynamic forest in real
time. It combines three DirectX Raytracing features -- partitioned top-level
acceleration structures and cluster acceleration structures for the terrain
and the plant levels of detail, and opacity micromaps for the foliage
(DXR 1.2) -- with Shader
Execution Reordering, DLSS Ray Reconstruction and, optionally, DLSS Frame
Generation and Reflex through Streamline.

Source code and full documentation:
<https://github.com/nvpro-samples/dx12_forest_ray_tracing>

## Requirements

- Windows 10 or 11, 64-bit.
- An NVIDIA RTX GPU (ray tracing tier 1.1, Shader Model 6.6 and enhanced
  barriers at minimum) with **NVIDIA driver 621.01 or newer**, supporting DXR 1.2
  opacity micromaps and Shader Execution Reordering. The partitioned TLAS and the cluster-built
  terrain need driver support (621.01 has it) and Windows Developer Mode,
  which these preview features of the bundled Agility SDK require. Without
  them, launch with `--allowdegraded` to render the forest on a regular
  TLAS with terrain disabled; otherwise startup fails.
- Resizable BAR must be enabled; the application requires D3D12 GPU upload heaps.
- Disk space for the packaged runtime, scene assets and generated cache.
  The reference scene adds about 1.4 GB of cache data. An SSD is recommended.
- 32 GB of system RAM is recommended for the reference scene; its initial
  cache bake peaks at about 25 GB. Requirements vary with the scene.
- The folder paths of this package and of any scene it loads must be
  representable in the system code page.

Blackwell-class GPUs run the full-density forest. On Ada or Ampere GPUs,
lower the top-level `forestPtlasMaxInstanceCountPercentage` key of the
scene's `.nvforest` file (0 to 100, default 100) if the forest does not fit in
GPU memory.

Install the Microsoft Visual C++ Redistributable
for Visual Studio 2017-2026 (x64). The Direct3D 12 runtime the application
uses ships in the `D3D12` folder (the executable tells the system loader to
pick it up), the shaders compile at startup from the `shaders` folders
shipped here, and every other DLL the executable loads sits next to it.

## Running

Start `{exe}`. Without arguments it loads the first `.nvforest` file in the
`assets` folder beside it, and opens a file dialog when there is none.
{bundled}

The first scene load generates terrain and plant data and can take several
minutes. A bundled scene stores its generated cache in `assets\cache`;
other scenes use the `cachePath` in their `.nvforest` configuration (relative
to that file, or the working directory when absent). Later launches reuse
cached data, but still initialize GPU resources; startup time depends on
scene size and hardware.

Caches are derived data and can be deleted while the application is closed.
After editing scene assets, clear the scene's cache to force regeneration;
same-size file edits are not detected by the cache's filename/size checks.

Other scenes load the same way, `{exe} path\to\scene.nvforest`, or by
dragging the file onto the executable. `{exe} --help` lists every switch;
the ones most worth knowing:

| Switch | Effect |
|---|---|
| `--forcedresolution 1080` | Force the output height in pixels: 720, 1080, 1440, 1620 or 2160. |
| `--vsync 0` | Override the scene's V-Sync setting. Frame Generation needs V-Sync off. |
| `--rrpreset F` | DLSS Ray Reconstruction preset: `Default`, `D`, `E` or `F`. |
| `--play path.rec` | Replay a recorded camera path and write per-frame statistics to `stats.csv` in the working directory, which must be writable; add `--headless 1` to run without a window. |
| `--nocamerabounds` | Let the camera leave the terrain footprint. |
| `--allowdegraded` | Allow devices without partitioned TLAS / clusters: regular TLAS, no terrain. |

The application writes `log_{exe_stem}.txt` and its UI settings next to the
executable.

## Controls

Press `H` in the application for the bindings of the current mode; they switch to the gamepad layout while a gamepad
is in use.

| Key | Action |
|---|---|
| W A S D, arrow keys | Move |
| Left mouse drag | Look around |
| Scroll wheel | Movement speed |
| Shift, Ctrl | Ascend, descend (Fly mode); Shift toggles walking and running (Walk mode) |
| Space, C | Jump, crouch (Walk mode) |
| M | Cycle player mode: Walk, Fly, Aircraft |
| V | Cycle the aircraft camera |
| F, E, T | Cast a light spell, toggle the flashlight, place a torch |
| Home | Return to the start position |
| F11, Esc | Enter, leave fullscreen |

The movement keys are bound to key positions, not letters, so the same
cluster works on AZERTY or Dvorak layouts.

## What is in this folder

| Path | Contents |
|---|---|
| `{exe}` | The application. |
| `D3D12\` | The Direct3D 12 Agility SDK runtime (`D3D12Core.dll`, `d3d12SDKLayers.dll`). |
| `dxcompiler.dll`, `dxil.dll` | The DirectX Shader Compiler, used to compile the shaders at startup. |
| `*.dll` (other) | NVIDIA DLSS (`nvngx_*.dll`), Streamline when present (`sl.*.dll`) and the Slang compiler. |
| `shaders\`, `libs\ommlod\` | HLSL sources and headers, including the opacity-micromap bake kernel, compiled at startup. |
| `nvdx12\shaders\` | `bindless.h` from nvpro_core2, included by the shaders above and by the built-in compute kernels. |
| `assets\` (when bundled) | The packaged configuration, referenced scene content and available asset notices. |
| `PACKAGE-LICENSES\` | License texts for everything listed below. |

## Licenses

The application is licensed under the Apache License 2.0; see `LICENSE`.
Third-party software it contains or ships with:

| Component | License text |
|---|---|
| cereal, Eigen, LASzip, meshoptimizer (forked and modified), miniaudio, tinyxml2, minimal AgX | `PACKAGE-LICENSES\*-LICENSE*` |
| nvpro_core2 and its dependencies | `PACKAGE-LICENSES\nvpro_core2-LICENSE`, `PACKAGE-LICENSES\nvpro_core2\` |
| Microsoft DirectX 12 Agility SDK (`D3D12\`) | `PACKAGE-LICENSES\AgilitySDK\` |
| Microsoft DirectX Shader Compiler (`dxcompiler.dll`, `dxil.dll`) | `PACKAGE-LICENSES\DXC\` |
| NVIDIA DLSS (`nvngx_dlss.dll`, `nvngx_dlssd.dll`) | `PACKAGE-LICENSES\DLSS-LICENSE.txt` |
| NVIDIA Streamline, DLSS Frame Generation, Reflex, NIS, Nsight Perf (`sl.nvperf.dll`), when present | `PACKAGE-LICENSES\streamline\` |
| Slang | `PACKAGE-LICENSES\slang-LICENSE` |

This application statically links LASzip (<https://github.com/LASzip/LASzip>),
licensed under the GNU LGPL v2.1 (`PACKAGE-LICENSES\LASzip-LICENSE.md`). The
complete source of LASzip and of this application, sufficient to modify LASzip
and relink the executable, is available at
<https://github.com/nvpro-samples/dx12_forest_ray_tracing> (submodule
`external/LASzip`).

Bundled assets have their own license terms. Read the notices under `assets`,
including `assets\README.md` and `assets\LICENSE` when present; the
application's Apache-2.0 license does not cover scene content.
