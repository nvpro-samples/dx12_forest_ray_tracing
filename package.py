#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Assemble a self-contained, redistributable folder of the application.

Usage:
    python package.py <output-dir> [config.nvforest] [--build-config Release]
                      [--build-dir _build] [--dry-run]

<output-dir>      target folder, empty or non-existent; keep it outside the
                  source tree (only a folder that contains it is refused).
[config.nvforest] scene to bundle.  Copied into <output-dir>/assets together
                  with every asset it references; the application picks up
                  the first .nvforest in that folder on startup, so the
                  packaged executable runs with no arguments.  Omit it to
                  produce the bare runtime layout.
--build-config    build configuration to take the binaries from (default:
                  Release, i.e. _bin/Release/).  Debug is refused: a Debug
                  build needs the debug C runtime, which may not be
                  redistributed.
--build-dir       CMake build folder, relative to the repository root
                  (default: _build). Checks that development DLSS binaries
                  are disabled.  Read for the license texts of the SDKs
                  CMake downloaded into its _deps/ (Agility SDK, DXC, DLSS,
                  Streamline, Slang) and for the nvpro_core2 checkout the
                  build used.
--dry-run         print what would be copied without writing anything.

Resulting layout:
    <output-dir>/README.md                    generated from docs/package_readme.md
    <output-dir>/dx12_forest_ray_tracing.exe
    <output-dir>/D3D12/                       Agility SDK runtime (D3D12Core.dll, d3d12SDKLayers.dll)
    <output-dir>/dxcompiler.dll, dxil.dll     DirectX Shader Compiler runtime
    <output-dir>/*.dll                        DLSS, Streamline, Slang
    <output-dir>/LICENSE                      the application's license
    <output-dir>/PACKAGE-LICENSES/...         notices of every redistributed component:
                                              the repository's third-party code, nvpro_core2,
                                              the Agility SDK, DXC, DLSS, Streamline (when its
                                              DLLs ship) and Slang
    <output-dir>/shaders/...                  HLSL sources + .h headers, compiled at runtime
    <output-dir>/libs/ommlod/shaders/...      OMM bake kernel (HLSL source)
    <output-dir>/libs/ommlod/include/...      headers the bake kernel #includes
    <output-dir>/nvdx12/shaders/...           nvpro_core2's bindless.h, #included by the shaders
    <output-dir>/assets/<name>.nvforest       (with [config.nvforest])
    <output-dir>/assets/biome/, terrain/, audio/, ...
    <output-dir>/assets/README.md, LICENSE    the pack's own notices, plus any
                                              license/readme found next to a copied file

Nothing else from the source tree is copied: the script assembles an
explicit allow-list rather than walking the working tree.  Every DLL in
_bin/<build-config>/ and the D3D12/ runtime folder are packaged along with
the executable (and its .pdb when the build produced one), so run a fresh,
clean build first.

Assets are resolved the same way the C++ loader does (relative to the config
file's directory), copied file by file or folder by folder, and the copied
config is rewritten with paths relative to its new home.  Only what the
config names is copied: biome, scatter, terrain maps, material folders, referenced
audio clips, the aircraft model with its glTF companions, ...  Cache data
(the config's ``cachePath`` folder, any folder named ``cache`` and any
``*_cache_*.bin`` file found inside an asset folder) is always skipped: the packaged application bakes
its caches into <output-dir>/assets/cache on first run, and once baked the
whole folder can be moved or copied because cache keys and the asset paths
stored in the caches are relative to the .nvforest.
"""

import argparse
import fnmatch
import json
import os
import re
import shutil
import struct
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def resolve_path(base: Path, value: str) -> Path:
    """Resolve a config value path the same way the C++ app does."""
    if not isinstance(value, str):
        raise ValueError(f"Config asset path must be a string, got {value!r}")
    p = Path(value)
    if not p.is_absolute():
        p = base / p
    return p


def _is_within(path: Path, root: Path) -> bool:
    """True when `path` is `root` or lies below it (both already resolved)."""
    return path == root or root in path.parents


def ensure_disjoint(src: Path, dst: Path, what: str) -> None:
    """Stop before a copy whose destination is its own source or contains it.

    Every copy here replaces the destination first, so overlapping paths would
    delete the input (repackaging a package into itself, or an asset that
    already lives under the output folder)."""
    src_r, dst_r = src.resolve(), dst.resolve()
    if _is_within(src_r, dst_r) or _is_within(dst_r, src_r):
        print(f"Error: {what} source and destination overlap:\n"
              f"  source:      {src_r}\n  destination: {dst_r}\n"
              f"Choose an output folder outside the source assets.", file=sys.stderr)
        sys.exit(1)


def copy_file(src: Path, dst: Path, *, dry_run: bool = False) -> bool:
    if not src.is_file():
        raise FileNotFoundError(f"Required file not found: {src}")
    ensure_disjoint(src, dst, "file")
    if not dry_run:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(src), str(dst))
    print(f"  [COPY] {src}  ->  {dst}")
    return True


# Cache data is never part of a package: the app rebuilds it on first run and
# the packaged pack stays portable once baked (cache paths are relative to the
# .nvforest).  `EXCLUDED_DIRS` holds the resolved cachePath of the source
# config; the pattern catches cache files that ended up inside an asset folder.
EXCLUDED_DIRS: set[Path] = set()
CACHE_FILE_PATTERN = "*_cache_*.bin"


def _ignore_asset_entries(directory: str, names: list[str]) -> set[str]:
    ignored: set[str] = set()
    for name in names:
        entry = Path(directory) / name
        if name.lower() in (".git", ".hg", ".svn"):
            ignored.add(name)
        elif entry.is_dir() and (entry.resolve() in EXCLUDED_DIRS or name.lower() == "cache"):
            ignored.add(name)
        elif fnmatch.fnmatch(name, CACHE_FILE_PATTERN):
            ignored.add(name)
    if ignored:
        print(f"  [SKIP] cache or version-control data in {directory}: {', '.join(sorted(ignored))}")
    return ignored


def copy_directory(src: Path, dst: Path, *, dry_run: bool = False) -> bool:
    if not src.is_dir():
        raise NotADirectoryError(f"Required directory not found: {src}")
    if src.resolve() in EXCLUDED_DIRS:
        raise ValueError(f"Required asset directory is also configured as a cache: {src}")
    ensure_disjoint(src, dst, "directory")
    if not dry_run:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            shutil.rmtree(str(dst))
        shutil.copytree(str(src), str(dst), ignore=_ignore_asset_entries)
    print(f"  [DIR]  {src}  ->  {dst}")
    return True


# License and readme files travel with whatever sits next to them, so a CC BY
# model keeps its attribution and a pack keeps its README.  Matched on the
# lower-cased file name.
NOTICE_PATTERNS = ("readme*", "license*", "*licenses*", "notice*", "copying*", "authors*", "third_party*", "third-party*")


def copy_notices(src_dir: Path, dst_dir: Path, *, dry_run: bool = False) -> None:
    if not src_dir.is_dir():
        return
    for entry in sorted(src_dir.iterdir()):
        if entry.is_file() and any(fnmatch.fnmatch(entry.name.lower(), p) for p in NOTICE_PATTERNS):
            copy_file(entry, dst_dir / entry.name, dry_run=dry_run)


def read_gltf_json(path: Path) -> dict:
    """Read the model JSON, including the first JSON chunk of GLB versions 2 and 3."""
    if path.suffix.lower() != ".glb":
        with path.open(encoding="utf-8-sig") as f:
            return json.load(f)

    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8 or prefix[:4] != b"glTF":
            raise ValueError(f"Invalid GLB header: {path}")
        version = struct.unpack("<I", prefix[4:])[0]
        if version == 2:
            header = f.read(12)
            if len(header) != 12:
                raise ValueError(f"Truncated GLB header: {path}")
            length, json_length, chunk_type = struct.unpack("<II4s", header)
        elif version == 3:
            header = f.read(24)
            if len(header) != 24:
                raise ValueError(f"Truncated GLB header: {path}")
            length, json_length, chunk_type, encoding = struct.unpack("<QQ4sI", header)
            if encoding != 0 or length >= 1 << 63 or json_length >= 1 << 63:
                raise ValueError(f"Unsupported GLB length or chunk encoding: {path}")
        else:
            raise ValueError(f"Unsupported GLB version {version}: {path}")
        if (chunk_type != b"JSON" or json_length == 0 or json_length % 4 != 0
                or f.tell() + json_length > length or length > path.stat().st_size):
            raise ValueError(f"Invalid GLB JSON chunk: {path}")
        return json.loads(f.read(json_length))


def copy_gltf_with_companions(gltf_path: Path, dst_dir: Path, *,
                              dry_run: bool = False) -> list[tuple[Path, Path]]:
    """Copy a model and its local companions; return their source/destination pairs."""
    if not gltf_path.is_file():
        raise FileNotFoundError(f"Required model not found: {gltf_path}")

    src_dir = gltf_path.parent
    gltf = read_gltf_json(gltf_path)
    if not isinstance(gltf, dict):
        raise ValueError(f"Model must contain a JSON object: {gltf_path}")
    referenced: set[str] = set()
    for kind in ("buffers", "images"):
        entries = gltf.get(kind, [])
        if not isinstance(entries, list):
            raise ValueError(f"Model {kind} must be an array: {gltf_path}")
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("uri", ""), str):
                raise ValueError(f"Invalid model {kind} entry: {gltf_path}")
            uri = entry.get("uri", "")
            if uri and not uri.startswith("data:"):
                referenced.add(uri)

    files = [(gltf_path, dst_dir / gltf_path.name)]
    destination_root = dst_dir.resolve()
    for uri in sorted(referenced):
        parsed = urlsplit(uri)
        relative = Path(unquote(parsed.path))
        destination = dst_dir / relative
        if (parsed.scheme or parsed.netloc or parsed.query or parsed.fragment
                or relative.is_absolute() or relative.drive
                or not _is_within(destination.resolve(), destination_root)):
            raise ValueError(f"Model URI must stay inside its package folder: {uri!r} in {gltf_path}")
        source = src_dir / relative
        if not source.is_file():
            raise FileNotFoundError(f"Model companion not found: {source}")
        files.append((source, destination))

    for source, destination in files:
        copy_file(source, destination, dry_run=dry_run)
    return files


# ---------------------------------------------------------------------------
# Collect referenced paths from config
# ---------------------------------------------------------------------------

class AssetCollector:
    """Walk the parsed JSON and collect every referenced asset, then copy
    everything into the target folder while building a rewritten config."""

    def __init__(self, config: dict, base_path: Path, target: Path, *,
                 dry_run: bool = False):
        self.config = config
        self.base = base_path
        self.target = target
        self.dry_run = dry_run
        self._notice_dirs: set[tuple[Path, Path]] = set()
        # Destination file -> resolved source, so two different files with the
        # same name (height/map.png, color/map.png) never land on one path.
        self._file_destinations: dict[Path, Path] = {}

        # The source pack's cache folder must never travel with the assets,
        # even when it sits inside a folder that is copied wholesale.
        cache_path = config.get("cachePath")
        if cache_path:
            EXCLUDED_DIRS.add(resolve_path(base_path, cache_path).resolve())

    # -- path bookkeeping ---------------------------------------------------

    def _target_subdir(self, label: str) -> Path:
        return self.target / label

    def _resolve(self, value: str) -> Path:
        return resolve_path(self.base, value)

    def _unique_destination(self, src: Path, dst_dir: Path) -> Path:
        """Destination for `src` under `dst_dir`: its own name when free or
        already used by this same file, otherwise prefixed with the source
        folder name."""
        src_key = src.resolve()
        for name in (src.name, f"{src_key.parent.name}_{src.name}"):
            dst = dst_dir / name
            owner = self._file_destinations.get(dst)
            if owner is None or owner == src_key:
                if owner is None and name != src.name:
                    print(f"  [NOTE] {src} renamed to {name}: another asset already uses {src.name}")
                self._file_destinations[dst] = src_key
                return dst
        print(f"Error: cannot find a free destination name for {src} under {dst_dir}.", file=sys.stderr)
        sys.exit(1)

    def _copy_file_asset(self, value: str, label: str) -> str:
        """Copy a single file asset.  Returns the new relative path string."""
        src = self._resolve(value)
        dst_dir = self._target_subdir(label)
        dst = self._unique_destination(src, dst_dir)
        copy_file(src, dst, dry_run=self.dry_run)
        self._copy_notices_once(src.parent, dst_dir)
        return str(Path(label) / dst.name)

    def _copy_notices_once(self, src_dir: Path, dst_dir: Path) -> None:
        """Notices next to a file asset; folder assets bring theirs along anyway."""
        key = (src_dir.resolve(), dst_dir.resolve())
        if key in self._notice_dirs:
            return
        self._notice_dirs.add(key)
        for entry in sorted(src_dir.iterdir()):
            if entry.is_file() and any(fnmatch.fnmatch(entry.name.lower(), p) for p in NOTICE_PATTERNS):
                copy_file(entry, self._unique_destination(entry, dst_dir), dry_run=self.dry_run)

    def _copy_dir_asset(self, value: str, label: str) -> str:
        """Copy an entire directory.  Returns the new relative path string."""
        src = self._resolve(value)
        dst = self._target_subdir(label)
        copy_directory(src, dst, dry_run=self.dry_run)
        # Reserve copied paths so later texture overrides cannot replace other assets or notices.
        for directory, dirs, files in os.walk(src):
            ignored = _ignore_asset_entries(directory, dirs + files)
            dirs[:] = [name for name in dirs if name not in ignored]
            for name in files:
                if name not in ignored:
                    source = Path(directory) / name
                    self._file_destinations[dst / source.relative_to(src)] = source.resolve()
        return label

    def _copy_gltf_asset(self, value: str, label: str) -> str:
        """Copy a GLTF + companions.  Returns the new relative path string."""
        src = self._resolve(value)
        dst_dir = self._target_subdir(label)
        files = copy_gltf_with_companions(src, dst_dir, dry_run=self.dry_run)
        for source, destination in files:
            self._file_destinations[destination] = source.resolve()
        for source, destination in files:
            self._copy_notices_once(source.parent, destination.parent)
        return str(Path(label) / src.name)

    # -- top-level path fields ---------------------------------------------

    def process_top_level_paths(self) -> None:
        # `record` is command-line only (Config::loadFromFile ignores it), so only `play` names a file.
        simple_file_keys = ["play"]
        for key in simple_file_keys:
            if key in self.config and self.config[key]:
                self.config[key] = self._copy_file_asset(self.config[key], key)

        # "aircraft" is either a bare model path or an object with a "model"
        # field, matching Config::loadFromFile.
        aircraft = self.config.get("aircraft")
        if isinstance(aircraft, str) and aircraft:
            self.config["aircraft"] = self._copy_gltf_asset(aircraft, "aircraft")
        elif isinstance(aircraft, dict) and aircraft.get("model"):
            aircraft["model"] = self._copy_gltf_asset(aircraft["model"], "aircraft")

        if "biome" in self.config and self.config["biome"]:
            self.config["biome"] = self._copy_biome(self.config["biome"])

        if "scatter" in self.config and self.config["scatter"]:
            self.config["scatter"] = self._copy_scatter(self.config["scatter"])

        # The cache is not copied (see copy_directory); the packaged app bakes
        # into <target>/cache on its first run, also when the source config
        # names no cache folder (the app would otherwise write to its CWD).
        self.config["cachePath"] = "cache"

    # -- biome folder -------------------------------------------------------

    def _copy_biome(self, value: str) -> str:
        src = self._resolve(value)
        label = "biome"
        dst = self._target_subdir(label)

        if src.is_dir():
            copy_directory(src, dst, dry_run=self.dry_run)
        elif src.is_file():
            copy_file(src, dst / src.name, dry_run=self.dry_run)
        else:
            raise FileNotFoundError(f"Biome path not found: {src}")

        return label

    # -- scatter folder -----------------------------------------------------

    def _copy_scatter(self, value: str) -> str:
        src = self._resolve(value)
        label = "scatter"
        dst = self._target_subdir(label)

        if src.is_file() and src.suffix.lower() in (".gltf", ".glb"):
            return self._copy_gltf_asset(value, label)

        if src.is_dir():
            copy_directory(src, dst, dry_run=self.dry_run)
        else:
            raise FileNotFoundError(f"Scatter path not found: {src}")

        return label

    # -- terrain spec -------------------------------------------------------

    def process_terrain(self) -> None:
        terrain = self.config.get("terrain")
        if terrain is None:
            return
        if not isinstance(terrain, dict):
            raise ValueError("Config terrain must be an object")

        geometry = terrain.get("geometry")
        if geometry is not None:
            self._process_geometry(geometry)

        materials = terrain.get("materials")
        if materials is not None:
            self._process_materials(materials)

    def _process_geometry(self, geometry: dict) -> None:
        if not isinstance(geometry, dict):
            raise ValueError("Config terrain.geometry must be an object")
        if "laz" in geometry and geometry["laz"]:
            geometry["laz"] = self._copy_dir_asset(
                geometry["laz"], "terrain/laz")

        maps = geometry.get("maps")
        if maps is None:
            return
        if not isinstance(maps, dict):
            raise ValueError("Config terrain.geometry.maps must be an object")

        map_file_keys = [
            "albedo", "albedoMap",
            "lowVegetationDensityMap", "low_vegetation_density_map",
            "mediumVegetationDensityMap", "medium_vegetation_density_map",
            "highVegetationDensityMap", "high_vegetation_density_map",
        ]
        for key in map_file_keys:
            if key in maps and maps[key] and isinstance(maps[key], str):
                maps[key] = self._copy_file_asset(
                    maps[key], "terrain/maps")

        for hkey in ("height", "heightMap"):
            if hkey not in maps:
                continue
            node = maps[hkey]
            if isinstance(node, str) and node:
                maps[hkey] = self._copy_file_asset(node, "terrain/maps")
            elif isinstance(node, dict):
                if "file" in node and node["file"]:
                    node["file"] = self._copy_file_asset(
                        node["file"], "terrain/maps")

        for nkey in ("normal", "normalMap"):
            if nkey not in maps:
                continue
            node = maps[nkey]
            if isinstance(node, str) and node:
                maps[nkey] = self._copy_file_asset(node, "terrain/maps")
            elif isinstance(node, dict):
                if "file" in node and node["file"]:
                    node["file"] = self._copy_file_asset(
                        node["file"], "terrain/maps")

        for akey in ("attributes", "attributeMaps"):
            if akey not in maps or not isinstance(maps[akey], list):
                continue
            for entry in maps[akey]:
                if isinstance(entry, dict) and "file" in entry and entry["file"]:
                    entry["file"] = self._copy_file_asset(
                        entry["file"], "terrain/maps")

    # -- materials ----------------------------------------------------------

    MATERIAL_TYPES = [
        "water", "shore", "highVegetation", "mediumVegetation",
        "lowVegetation", "ground", "rock", "road", "snow",
    ]

    TEXTURE_KEYS = [
        "basecolor", "baseColor", "baseColorMap", "basecolorMap",
        "normal", "normalMap",
        "metallicRoughness", "metallicRoughnessMap", "metallic_roughness",
        "metallic", "metallicMap",
        "roughness", "roughnessMap",
        "opacity", "opacityMap", "alpha", "alphaMap", "transparency",
        "displacement", "displacementMap",
        "occlusion", "occlusionMap", "ao", "ambientOcclusion",
    ]

    def _process_materials(self, materials: dict) -> None:
        if not isinstance(materials, dict):
            raise ValueError("Config terrain.materials must be an object")
        for mtype in self.MATERIAL_TYPES:
            if mtype not in materials:
                continue
            node = materials[mtype]
            mat_label = f"terrain/materials/{mtype}"

            if isinstance(node, str) and node:
                materials[mtype] = self._copy_dir_asset(node, mat_label)
                continue

            if not isinstance(node, dict):
                continue

            if "folder" in node and node["folder"]:
                node["folder"] = self._copy_dir_asset(
                    node["folder"], mat_label)

            if "variants" in node and isinstance(node["variants"], dict):
                for _vname, variant in node["variants"].items():
                    if isinstance(variant, dict):
                        self._copy_material_textures(variant, mat_label)
            else:
                self._copy_material_textures(node, mat_label)

    def _copy_material_textures(self, node: dict, label: str) -> None:
        for key in self.TEXTURE_KEYS:
            if key in node and node[key] and isinstance(node[key], str):
                node[key] = self._copy_file_asset(node[key], label)

    # -- audio ---------------------------------------------------------------

    def process_audio(self) -> None:
        """Copy referenced clips and make their paths relative to the packaged audio folder."""
        audio = self.config.get("audio")
        if audio is None:
            return
        if not isinstance(audio, dict):
            raise ValueError("Config audio must be an object")
        audio_root = self._resolve(audio.get("folder", ""))
        clip_keys = {
            "footsteps": ["default", "waterShallow", "waterDeep", *self.MATERIAL_TYPES],
            "ambience": ["wind", "canopy", "leaves", "birds"],
            "player": ["jump", "land", "landHeavy", "climb", "landGrunt"],
            "spell": ["cast", "impact", "aircraftCast"],
            "slide": ["default", *self.MATERIAL_TYPES],
        }
        copied = False

        def copy_clip(value: str) -> str:
            source = resolve_path(audio_root, value)
            return Path(self._copy_file_asset(str(source), "audio")).name

        for section, keys in clip_keys.items():
            group = audio.get(section, {})
            if not isinstance(group, dict):
                raise ValueError(f"Config audio.{section} must be an object")
            for key in keys:
                if key not in group:
                    continue
                clips = group[key]
                if isinstance(clips, str):
                    group[key] = copy_clip(clips)
                    copied = True
                    continue
                if isinstance(clips, dict):
                    clips = clips.get("files", [])
                if not isinstance(clips, list):
                    raise ValueError(f"Config audio.{section}.{key} must name a clip or a clip list")
                for index, value in enumerate(clips):
                    clips[index] = copy_clip(value)
                    copied = True
        if copied:
            self._copy_notices_once(audio_root, self._target_subdir("audio"))
            audio["folder"] = "audio"

    def run(self) -> dict:
        print(f"Base path: {self.base}")
        print(f"Target:    {self.target}")
        print()

        self.process_top_level_paths()
        self.process_terrain()
        self.process_audio()
        copy_notices(self.base, self.target, dry_run=self.dry_run)

        return self.config


# ---------------------------------------------------------------------------
# Runtime: executable, DLLs and the shader trees compiled at runtime
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent

# The CMake target is named after the checkout folder (see CMakeLists.txt), so
# the executable follows the repository directory name.
EXECUTABLE_NAME = REPO_ROOT.name + ".exe"

# Source trees shipped verbatim (relative to the repository root -> relative to
# the output folder).  shaders/ holds the HLSL sources and the .h headers they
# include (dxc reads them at startup).  ommlod needs BOTH of its directories:
# the bake kernel #includes from libs/ommlod/include and the shader compiler
# needs each on its search path; without them the package fails with "Could
# not initialize pipelines" during load.  nvdx12/shaders/bindless.h, from
# nvpro_core2, is included by the application shaders and by the nvdx12
# built-in kernels; both find it through the executable folder.  It is taken
# from the nvpro_core2 checkout the build used (NvproCore2_ROOT in the CMake
# cache).
SHADER_TREES = (
    ("shaders", "shaders"),
    ("libs/ommlod/shaders", "libs/ommlod/shaders"),
    ("libs/ommlod/include", "libs/ommlod/include"),
)
NVPRO_CORE2_SHADER_TREE = ("nvdx12/shaders", "nvdx12/shaders")

# The Agility SDK runtime the build copies next to the executable.  The
# executable exports D3D12SDKPath = ".\D3D12\", so the folder name is fixed.
D3D12_RUNTIME_DIR = "D3D12"


def _ignore_build_artifacts(directory: str, names: list[str]) -> set[str]:
    """Skip compiled shader binaries and Python bytecode inside the shader trees."""
    return {n for n in names if n.endswith(".dxil") or n == "__pycache__"}


def validate_streamline_runtime(bin_dir: Path) -> None:
    """Reject Streamline DLLs whose version resources mark a development build."""
    markers = tuple(value.encode("utf-16-le") for value in
                    ("NVIDIA STREAMLINE DEVELOPMENT", "NVIDIA STREAMLINE DEBUG", "NOT FOR PRODUCTION"))
    for dll in sorted(bin_dir.glob("sl.*.dll")):
        data = dll.read_bytes()
        if any(marker in data for marker in markers):
            raise ValueError(f"{dll} is a development Streamline binary. "
                             "Use the production Streamline SDK binaries and rebuild before packaging.")


def copy_runtime(output_dir: Path, bin_dir: Path, nvpro_core2: Path, *, dry_run: bool = False) -> None:
    exe = bin_dir / EXECUTABLE_NAME
    if not exe.exists():
        print(f"Error: {exe} not found. Build the selected configuration first, "
              f"or pass a different --build-config.", file=sys.stderr)
        sys.exit(1)

    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
    copy_file(exe, output_dir / exe.name, dry_run=dry_run)
    # Debug symbols, when the build wrote them next to the executable
    # (RelWithDebInfo / Debug): a package meant for profiling or crash
    # analysis is only useful with them.
    pdb = exe.with_suffix(".pdb")
    if pdb.exists():
        copy_file(pdb, output_dir / pdb.name, dry_run=dry_run)
    # Nsight Aftermath DLLs, if a local build drops any next to the executable,
    # are not part of the redistributable.
    for dll in sorted(bin_dir.glob("*.dll")):
        if not dll.name.lower().startswith("gfsdk_aftermath"):
            copy_file(dll, output_dir / dll.name, dry_run=dry_run)
    # Without the D3D12/ folder the system loader falls back to the OS
    # runtime, which lacks the preview features the application requires.
    runtime_dir = bin_dir / D3D12_RUNTIME_DIR
    if not (runtime_dir / "D3D12Core.dll").is_file():
        print(f"Error: {runtime_dir / 'D3D12Core.dll'} not found. The build copies the Agility SDK "
              f"runtime there (dx12_sdk_copy_runtime in cmake/DirectX12Sdk.cmake); rebuild first.",
              file=sys.stderr)
        sys.exit(1)
    copy_directory(runtime_dir, output_dir / D3D12_RUNTIME_DIR, dry_run=dry_run)
    for dll in ("dxcompiler.dll", "dxil.dll"):
        if not (bin_dir / dll).is_file():
            print(f"Error: {bin_dir / dll} not found; the shaders cannot compile without it. "
                  f"Rebuild first.", file=sys.stderr)
            sys.exit(1)

    copy_file(REPO_ROOT / "LICENSE", output_dir / "LICENSE", dry_run=dry_run)
    copy_directory(REPO_ROOT / "PACKAGE-LICENSES", output_dir / "PACKAGE-LICENSES", dry_run=dry_run)

    trees = [(REPO_ROOT / src_tree, dst_tree) for src_tree, dst_tree in SHADER_TREES]
    trees.append((nvpro_core2 / NVPRO_CORE2_SHADER_TREE[0], NVPRO_CORE2_SHADER_TREE[1]))
    for src, dst_tree in trees:
        dst = output_dir / dst_tree
        if not src.is_dir():
            print(f"Error: shader tree not found: {src}", file=sys.stderr)
            sys.exit(1)
        ensure_disjoint(src, dst, "shader tree")
        if not dry_run:
            if dst.exists():
                shutil.rmtree(str(dst))
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(str(src), str(dst), ignore=_ignore_build_artifacts)
        print(f"  [DIR]  {src}  ->  {dst}")


# ---------------------------------------------------------------------------
# Licenses: the application's own and one text per redistributed component
# ---------------------------------------------------------------------------

def read_cmake_cache(build_dir: Path) -> dict[str, str]:
    """NAME -> VALUE of every `NAME:TYPE=VALUE` entry in CMakeCache.txt."""
    cache = build_dir / "CMakeCache.txt"
    if not cache.exists():
        print(f"Error: {cache} not found; pass the CMake build folder with --build-dir.", file=sys.stderr)
        sys.exit(1)
    values: dict[str, str] = {}
    for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"([^#/\s][^:=]*):[A-Z]+=(.*)", line)
        if m:
            values[m.group(1)] = m.group(2)
    return values


def nvpro_core2_dir(build_dir: Path) -> Path:
    """The nvpro_core2 checkout the build compiled against (cmake/FindNvproCore2.cmake
    stores its parent folder as NvproCore2_ROOT in the CMake cache)."""
    root = read_cmake_cache(build_dir).get("NvproCore2_ROOT", "")
    if not root:
        print(f"Error: NvproCore2_ROOT not found in {build_dir / 'CMakeCache.txt'}; configure the build first.",
              file=sys.stderr)
        sys.exit(1)
    return Path(root) / "nvpro_core2"


def runtime_directory(cache: dict[str, str], build_config: str, build_dir: Path) -> Path:
    """Locate binaries using the selected standalone build's output settings."""
    source = cache.get("CMAKE_HOME_DIRECTORY", "")
    if not source or Path(source).resolve() != REPO_ROOT.resolve():
        raise ValueError("--build-dir must name a CMake build configured from this repository")
    configurations = cache.get("CMAKE_CONFIGURATION_TYPES", "").split(";")
    if configurations != [""]:
        if build_config not in configurations:
            raise ValueError(f"Configuration {build_config!r} is not present in the selected build")
    elif cache.get("CMAKE_BUILD_TYPE", "") != build_config:
        raise ValueError(f"--build-config must match CMAKE_BUILD_TYPE={cache.get('CMAKE_BUILD_TYPE', '')!r}")
    output = Path(cache.get("NVPRO_CORE2_OUTPUT_DIR") or REPO_ROOT)
    if not output.is_absolute():
        output = build_dir / output
    return output / "_bin" / build_config


def require_file(path: Path, what: str) -> Path:
    if not path.is_file():
        print(f"Error: {what} not found at {path}. A package without it must not be "
              f"redistributed, so the script stops here.", file=sys.stderr)
        sys.exit(1)
    return path


def copy_d3d12_sdk_licenses(lic: Path, cache: dict[str, str], deps: Path, *,
                            dry_run: bool = False) -> None:
    """License texts of the D3D12 runtime (D3D12/) and the shader compiler
    (dxcompiler.dll, dxil.dll), into PACKAGE-LICENSES/AgilitySDK/ and /DXC/.

    Taken from the NuGet packages cmake/DirectX12Sdk.cmake extracted into
    <build-dir>/_deps/AgilitySDK-<version> and DXC-<version>."""
    agility = deps / f"AgilitySDK-{cache.get('DXFOREST_AGILITY_SDK_VERSION', '')}"
    for name in ("LICENSE.txt", "LICENSE-CODE.txt"):
        copy_file(require_file(agility / name, f"Agility SDK {name} (DXFOREST_AGILITY_SDK_VERSION in the CMake cache)"),
                  lic / "AgilitySDK" / name, dry_run=dry_run)

    dxc = deps / f"DXC-{cache.get('DXFOREST_DXC_VERSION', '')}"
    for name in ("LICENSE-MS.txt", "LICENSE-LLVM.txt", "LICENCE-MIT.txt"):
        copy_file(require_file(dxc / name, f"DXC {name} (DXFOREST_DXC_VERSION in the CMake cache)"),
                  lic / "DXC" / name, dry_run=dry_run)


def copy_streamline_licenses(cache: dict[str, str], deps: Path, lic: Path, *, dry_run: bool = False) -> None:
    """Streamline SDK, plugin and Nsight notices into PACKAGE-LICENSES/streamline."""
    streamline = Path(cache.get("STREAMLINE_SDK_ROOT") or deps / f"Streamline-{cache.get('STREAMLINE_SDK_VERSION', '')}")
    if not streamline.is_dir():
        # STREAMLINE_SDK_VERSION only enters the cache once the application
        # target is configured; fall back to the folder download_package() made.
        candidates = sorted(deps.glob("Streamline-*"))
        if candidates:
            streamline = candidates[-1]
    copy_file(require_file(streamline / "license.txt", "Streamline SDK license"),
              lic / "streamline" / "license.txt", dry_run=dry_run)
    copy_file(require_file(streamline / "3rd-party-licenses.md", "Streamline third-party notices"),
              lic / "streamline" / "3rd-party-licenses.md", dry_run=dry_run)
    plugin_licenses = sorted((streamline / "bin" / "x64").glob("*.license.txt"))
    if not plugin_licenses:
        print(f"Error: no plugin licenses (*.license.txt) under {streamline / 'bin' / 'x64'}.", file=sys.stderr)
        sys.exit(1)
    for entry in plugin_licenses:
        copy_file(entry, lic / "streamline" / entry.name, dry_run=dry_run)
    # license.txt defers sl.nvperf.dll to the Nsight Perf SDK license, a PDF
    # at the SDK root (and the Nsight Graphics SDK license beside it).
    nsight_licenses = sorted(streamline.glob("NVIDIA Nsight*License*"))
    if not any("Perf" in entry.name for entry in nsight_licenses):
        print(f"Error: Nsight Perf SDK license not found under {streamline}.", file=sys.stderr)
        sys.exit(1)
    for entry in nsight_licenses:
        copy_file(entry, lic / "streamline" / entry.name, dry_run=dry_run)


def copy_licenses(output_dir: Path, build_dir: Path, *, ships_streamline: bool = True,
                  dry_run: bool = False) -> None:
    """Adds to PACKAGE-LICENSES/ (the repository's third-party notices, copied by
    copy_runtime) the components the package ships on top of the source tree:
    nvpro_core2 and the SDKs whose binaries sit next to the executable (the
    Agility SDK runtime, DXC, DLSS, Streamline when `ships_streamline`, Slang)."""
    lic = output_dir / "PACKAGE-LICENSES"
    nvpro_core2 = nvpro_core2_dir(build_dir)
    copy_file(require_file(nvpro_core2 / "LICENSE", "nvpro_core2 license"),
              lic / "nvpro_core2-LICENSE", dry_run=dry_run)
    copy_directory(nvpro_core2 / "PACKAGE-LICENSES", lic / "nvpro_core2", dry_run=dry_run)

    # The SDKs CMake fetched into <build-dir>/_deps, located the way the build
    # did: the DLSS version from the download URL in CMakeLists.txt, the
    # Agility SDK / DXC / Streamline / Slang from the CMake cache.
    cache = read_cmake_cache(build_dir)
    deps = build_dir / "_deps"
    copy_d3d12_sdk_licenses(lic, cache, deps, dry_run=dry_run)
    cmake_lists = (REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    m = re.search(r"NVIDIA/DLSS/archive/refs/tags/v([0-9.]+)\.zip", cmake_lists)
    if m is None:
        print("Error: DLSS version not found in CMakeLists.txt.", file=sys.stderr)
        sys.exit(1)
    dlss_dirs = sorted(deps.glob(f"*/DLSS-{m.group(1)}"))
    dlss_license = (dlss_dirs[0] if dlss_dirs else deps / f"DLSS-{m.group(1)}") / "LICENSE.txt"
    copy_file(require_file(dlss_license, "DLSS SDK license"), lic / "DLSS-LICENSE.txt", dry_run=dry_run)

    # Streamline notices, only when its DLLs ship (USE_STREAMLINE_FG=ON builds).
    if ships_streamline:
        copy_streamline_licenses(cache, deps, lic, dry_run=dry_run)

    # Slang (nvpro_core2's nvslang, fetched by its FindSlang.cmake): the
    # executable links nvslang, so the build places the Slang runtime DLL next
    # to it and the package ships it.  Every shader the application compiles
    # at run time is HLSL and goes through dxc.
    slang_root = cache.get("Slang_ROOT", "")
    copy_file(require_file(Path(slang_root) / "LICENSE", "Slang license (Slang_ROOT in the CMake cache)"),
              lic / "slang-LICENSE", dry_run=dry_run)


README_TEMPLATE = REPO_ROOT / "docs" / "package_readme.md"


def write_readme(output_dir: Path, scene_name: str | None, *, dry_run: bool = False) -> None:
    """<output-dir>/README.md from docs/package_readme.md, with the executable
    and scene names filled in."""
    text = require_file(README_TEMPLATE, "README template").read_text(encoding="utf-8")
    bundled = (f"This package bundles `assets\\{scene_name}`." if scene_name
               else "This package bundles no scene, and the application generates none: get the forest "
                    "content pack linked from the source repository's README and pass its `.nvforest` "
                    "file on the command line.")
    text = (text.replace("{exe}", EXECUTABLE_NAME)
                .replace("{exe_stem}", Path(EXECUTABLE_NAME).stem)
                .replace("{bundled}", bundled))
    dst = output_dir / "README.md"
    if not dry_run:
        dst.write_text(text, encoding="utf-8", newline="\n")
    print(f"  [GEN]  {dst}")


# ---------------------------------------------------------------------------
# Assets: everything the config references, into <output-dir>/assets
# ---------------------------------------------------------------------------

def bundle_assets(config_path: Path, assets_dir: Path, *, dry_run: bool = False) -> None:
    if not dry_run:
        assets_dir.mkdir(parents=True, exist_ok=True)

    try:
        with open(config_path, "r", encoding="utf-8-sig") as f:
            config = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"Error: cannot read forest config {config_path}: {e}", file=sys.stderr)
        sys.exit(1)
    if not isinstance(config, dict):
        print(f"Error: {config_path.name} does not contain a JSON object.", file=sys.stderr)
        sys.exit(1)

    collector = AssetCollector(config, config_path.parent, assets_dir, dry_run=dry_run)
    updated_config = collector.run()

    out_config_path = assets_dir / config_path.name
    if not dry_run:
        with open(out_config_path, "w", encoding="utf-8") as f:
            json.dump(updated_config, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Updated config written to {out_config_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Assemble a redistributable folder: executable + DLLs + D3D12 runtime + "
                    "shader trees, plus (optionally) a .nvforest scene with every asset it references.")
    parser.add_argument("output_dir", help="Empty or new target folder for the package")
    parser.add_argument("config", nargs="?", default=None,
                        help="Forest config (.nvforest) to bundle into <output-dir>/assets")
    parser.add_argument("--build-config", default="Release",
                        help="Build configuration to take the binaries from (default: Release; "
                             "Debug is refused)")
    parser.add_argument("--build-dir", default="_build",
                        help="CMake build folder relative to the repository root, read for the build settings, output location and SDK "
                             "license texts, the nvpro_core2 checkout and the D3D12 SDK selection "
                             "(default: _build)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print what would be copied without writing files")
    args = parser.parse_args()

    # A Debug executable needs the debug C runtime, which may not be redistributed.
    if args.build_config.lower() == "debug":
        print("Error: --build-config Debug is not supported. Debug builds need the debug C runtime, "
              "which may not be redistributed; package a Release (or RelWithDebInfo) build instead.",
              file=sys.stderr)
        sys.exit(1)

    try:
        output_dir = Path(args.output_dir).resolve()
        config_path = Path(args.config).resolve() if args.config else None
        if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
            print(f"Error: output folder must be empty or new: {output_dir}. "
                  "Choose a fresh folder so stale files cannot enter the package.", file=sys.stderr)
            sys.exit(1)
        if config_path is not None and not config_path.exists():
            print(f"Error: config file not found: {config_path}", file=sys.stderr)
            sys.exit(1)

        # Refuse overlapping layouts before touching any file; copy_file/copy_directory re-check per copy.
        if _is_within(REPO_ROOT, output_dir):
            print(f"Error: output folder {output_dir} contains the repository; "
                  f"choose a folder that is not an ancestor of {REPO_ROOT}.", file=sys.stderr)
            sys.exit(1)
        if config_path is not None:
            # Same rule as Config::loadFromFile (app_config.cpp): only .nvforest files.
            if config_path.suffix.lower() != ".nvforest":
                print(f"Error: '{config_path.name}' is not a .nvforest file.", file=sys.stderr)
                sys.exit(1)
            ensure_disjoint(config_path.parent, output_dir / "assets", "scene")

        print(f"Output: {output_dir}")
        print()
        build_dir = (REPO_ROOT / args.build_dir).resolve()
        cache = read_cmake_cache(build_dir)
        # The development DLSS DLLs (lib/Windows_x86_64/dev in the DLSS SDK) carry the same names as the
        # release ones, so the CMake option is the only way to tell them apart.
        develop_dlss = cache.get("DLSS_USE_DEVELOP_LIBRARIES", "OFF").upper()
        if develop_dlss not in ("", "0", "OFF", "FALSE", "NO", "N", "IGNORE", "NOTFOUND"):
            print("Error: DLSS_USE_DEVELOP_LIBRARIES must be OFF when packaging. "
                  "Reconfigure and rebuild with redistributable DLSS binaries.", file=sys.stderr)
            sys.exit(1)

        bin_dir = runtime_directory(cache, args.build_config, build_dir)
        validate_streamline_runtime(bin_dir)
        copy_runtime(output_dir, bin_dir, nvpro_core2_dir(build_dir), dry_run=args.dry_run)
        ships_streamline = any(bin_dir.glob("sl.*.dll"))
        copy_licenses(output_dir, build_dir, ships_streamline=ships_streamline, dry_run=args.dry_run)

        if config_path is not None:
            # <output-dir>/assets is where the application looks for a bundled scene
            # when started with no arguments (findBundledForestConfigPath in main.cpp).
            print(f"\nBundling scene {config_path} ...")
            bundle_assets(config_path, output_dir / "assets", dry_run=args.dry_run)
        write_readme(output_dir, config_path.name if config_path else None, dry_run=args.dry_run)
        if not args.dry_run:
            file_count = sum(1 for f in output_dir.rglob("*") if f.is_file())
            print(f"\n[OK] {file_count} files in {output_dir}")
    except (OSError, ValueError) as e:
        # Permission problems, a full disk, a locked file: report the path instead
        # of a Python traceback and leave the partial package for inspection.
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)

    if config_path is None:
        print("Runtime only -- no scene bundled; the app will ask for a .nvforest on startup.")
    else:
        print(f"Run it with no arguments: {output_dir / EXECUTABLE_NAME}")


if __name__ == "__main__":
    main()
