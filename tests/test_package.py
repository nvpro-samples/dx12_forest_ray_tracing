# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packaging checks; run with python -m unittest discover -s tests -p test_package.py."""

import contextlib
import importlib.util
import io
import json
import struct
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("forest_package", Path(__file__).resolve().parents[1] / "package.py")
package = importlib.util.module_from_spec(spec)
spec.loader.exec_module(package)


class PackageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.destination = self.root / "package" / "model"
        self.model = self.source / "model.gltf"
        self.stdout = contextlib.redirect_stdout(io.StringIO())
        self.stderr = contextlib.redirect_stderr(io.StringIO())
        self.stdout.__enter__()
        self.stderr.__enter__()
        self.addCleanup(self.stdout.__exit__, None, None, None)
        self.addCleanup(self.stderr.__exit__, None, None, None)

    def write_model(self, value):
        self.model.write_text(json.dumps(value), encoding="utf-8")

    def test_local_and_encoded_companions(self):
        (self.source / "textures").mkdir()
        (self.source / "textures" / "leaf color.png").write_bytes(b"texture")
        (self.source / "mesh.bin").write_bytes(b"mesh")
        self.write_model({"buffers": [{"uri": "mesh.bin"}],
                          "images": [{"uri": "textures/leaf%20color.png"},
                                     {"uri": "data:image/png;base64,AA=="}]})
        package.copy_gltf_with_companions(self.model, self.destination)
        self.assertEqual((self.destination / "textures" / "leaf color.png").read_bytes(), b"texture")
        self.assertEqual((self.destination / "mesh.bin").read_bytes(), b"mesh")

    def test_model_uri_cannot_escape_package(self):
        for uri in ("../escape.bin", "%2e%2e/escape.bin", "..\\escape.bin",
                    "/escape.bin", "C:/escape.bin", "C:escape.bin",
                    "https://example.invalid/asset.bin", "//server/share/asset.bin"):
            with self.subTest(uri=uri):
                self.write_model({"buffers": [{"uri": uri}]})
                with self.assertRaises(ValueError):
                    package.copy_gltf_with_companions(self.model, self.destination)
                self.assertFalse(self.destination.exists())

    def test_missing_model_companion_fails_before_copy(self):
        self.write_model({"buffers": [{"uri": "missing.bin"}]})
        with self.assertRaises(FileNotFoundError):
            package.copy_gltf_with_companions(self.model, self.destination)
        self.assertFalse(self.destination.exists())

    def test_invalid_model_json_fails_before_copy(self):
        self.model.write_text("{invalid", encoding="utf-8")
        with self.assertRaises(ValueError):
            package.copy_gltf_with_companions(self.model, self.destination)
        self.assertFalse(self.destination.exists())

    def test_invalid_model_structure_fails_before_copy(self):
        for value in ([], {"buffers": {}}, {"images": [None]}, {"images": [{"uri": 3}]}):
            with self.subTest(value=value):
                self.write_model(value)
                with self.assertRaises(ValueError):
                    package.copy_gltf_with_companions(self.model, self.destination)
                self.assertFalse(self.destination.exists())

    def write_glb(self, value, version):
        data = json.dumps(value).encode("utf-8")
        data += b" " * (-len(data) % 4)
        if version == 2:
            header = struct.pack("<4sIII4s", b"glTF", 2, 20 + len(data), len(data), b"JSON")
        else:
            header = struct.pack("<4sIQQ4sI", b"glTF", 3, 32 + len(data), len(data), b"JSON", 0)
        self.model = self.source / "model.glb"
        self.model.write_bytes(header + data)

    def test_glb_external_companions_are_collected(self):
        (self.source / "textures").mkdir()
        (self.source / "textures/leaf.png").write_bytes(b"leaf")
        (self.source / "mesh.bin").write_bytes(b"mesh")
        for version in (2, 3):
            with self.subTest(version=version):
                self.write_glb({"asset": {"version": "2.0"},
                                "buffers": [{"uri": "mesh.bin", "byteLength": 4}],
                                "images": [{"uri": "textures/leaf.png"}]}, version)
                package.copy_gltf_with_companions(self.model, self.destination)
                self.assertEqual((self.destination / "textures/leaf.png").read_bytes(), b"leaf")
                self.assertEqual((self.destination / "mesh.bin").read_bytes(), b"mesh")
                self.assertEqual((self.destination / "model.glb").read_bytes(), self.model.read_bytes())

    def test_glb_embedded_resources_need_no_external_files(self):
        for version in (2, 3):
            with self.subTest(version=version):
                self.write_glb({"asset": {"version": "2.0"},
                                "images": [{"uri": "data:image/png;base64,AA=="}]}, version)
                package.copy_gltf_with_companions(self.model, self.destination, dry_run=True)
                self.assertFalse(self.destination.exists())

    def test_glb_invalid_headers_fail_before_copy(self):
        self.model = self.source / "model.glb"
        for data in (b"glTF", b"invalid header", struct.pack("<4sI", b"glTF", 99),
                     struct.pack("<4sIII4s", b"glTF", 2, 24, 4, b"BIN\0") + b"{}  ",
                     struct.pack("<4sIII4s", b"glTF", 2, 1000, 980, b"JSON") + b"{}  ",
                     struct.pack("<4sIQQ4sI", b"glTF", 3, 36, 4, b"JSON", 1) + b"{}  "):
            with self.subTest(data=data):
                self.model.write_bytes(data)
                with self.assertRaises(ValueError):
                    package.copy_gltf_with_companions(self.model, self.destination)
                self.assertFalse(self.destination.exists())

    def test_glb_companions_use_the_same_path_checks_as_gltf(self):
        for version in (2, 3):
            for uri in ("missing.bin", "../escape.bin"):
                with self.subTest(version=version, uri=uri):
                    self.write_glb({"buffers": [{"uri": uri}]}, version)
                    with self.assertRaises((FileNotFoundError, ValueError)):
                        package.copy_gltf_with_companions(self.model, self.destination)
                    self.assertFalse(self.destination.exists())

    def test_gltf_companion_notices_are_preserved(self):
        textures = self.source / "textures"
        textures.mkdir()
        (textures / "leaf.png").write_bytes(b"leaf")
        (textures / "LICENSE.txt").write_text("texture license", encoding="utf-8")
        (self.source / "LICENSE.txt").write_text("model license", encoding="utf-8")
        self.write_model({"images": [{"uri": "textures/leaf.png"}]})
        package.AssetCollector({"scatter": "model.gltf"}, self.source, self.destination).run()
        self.assertEqual((self.destination / "scatter/textures/LICENSE.txt").read_text(), "texture license")
        self.assertEqual((self.destination / "scatter/LICENSE.txt").read_text(), "model license")

    def test_required_file_and_directory_are_not_optional(self):
        for copy in (package.copy_file, package.copy_directory):
            with self.subTest(copy=copy.__name__):
                with self.assertRaises(OSError):
                    copy(self.source / "missing", self.destination)
                self.assertFalse(self.destination.exists())

    def test_dry_run_does_not_write(self):
        self.write_model({"buffers": [{"uri": "mesh.bin"}]})
        (self.source / "mesh.bin").write_bytes(b"mesh")
        package.copy_gltf_with_companions(self.model, self.destination, dry_run=True)
        self.assertFalse(self.destination.exists())

    def test_custom_build_output_and_configuration(self):
        cache = {"CMAKE_HOME_DIRECTORY": str(package.REPO_ROOT),
                 "CMAKE_BUILD_TYPE": "RelWithDebInfo",
                 "NVPRO_CORE2_OUTPUT_DIR": str(self.root / "custom output")}
        self.assertEqual(package.runtime_directory(cache, "RelWithDebInfo", self.root / "build"),
                         self.root / "custom output" / "_bin" / "RelWithDebInfo")
        with self.assertRaises(ValueError):
            package.runtime_directory(cache, "Release", self.root / "build")
        cache["CMAKE_CONFIGURATION_TYPES"] = "Debug;Release;RelWithDebInfo"
        self.assertEqual(package.runtime_directory(cache, "Release", self.root / "build").name, "Release")
        with self.assertRaises(ValueError):
            package.runtime_directory(cache, "../Release", self.root / "build")
        cache["CMAKE_HOME_DIRECTORY"] = str(self.source)
        with self.assertRaises(ValueError):
            package.runtime_directory(cache, "Release", self.root / "build")

    def test_default_build_output(self):
        cache = {"CMAKE_HOME_DIRECTORY": str(package.REPO_ROOT),
                 "CMAKE_BUILD_TYPE": "Release"}
        self.assertEqual(package.runtime_directory(cache, "Release", self.root / "build"),
                         package.REPO_ROOT / "_bin" / "Release")

    def test_relative_build_output_is_relative_to_build_directory(self):
        cache = {"CMAKE_HOME_DIRECTORY": str(package.REPO_ROOT),
                 "CMAKE_BUILD_TYPE": "Release", "NVPRO_CORE2_OUTPUT_DIR": "custom output"}
        self.assertEqual(package.runtime_directory(cache, "Release", self.root / "build"),
                         self.root / "build" / "custom output" / "_bin" / "Release")

    def test_asset_notices_survive_filename_collisions(self):
        collector = package.AssetCollector({}, self.source, self.destination)
        for name in ("height", "color"):
            folder = self.source / name
            folder.mkdir()
            (folder / "map.png").write_bytes(name.encode())
            (folder / "LICENSE.txt").write_text(name, encoding="utf-8")
            (folder / "NOTICE").write_text(f"notice {name}", encoding="utf-8")
            collector._copy_file_asset(f"{name}/map.png", "terrain/maps")
        target = self.destination / "terrain/maps"
        self.assertEqual((target / "LICENSE.txt").read_text(), "height")
        self.assertEqual((target / "color_LICENSE.txt").read_text(), "color")
        self.assertEqual((target / "NOTICE").read_text(), "notice height")
        self.assertEqual((target / "color_NOTICE").read_text(), "notice color")

    def test_notices_follow_each_asset_destination(self):
        (self.source / "clip.rec").write_bytes(b"recording")
        for name in ("COPYING", "AUTHORS.txt", "NOTICE.md"):
            (self.source / name).write_text(name, encoding="utf-8")
        collector = package.AssetCollector({}, self.source, self.destination)
        collector._copy_file_asset("clip.rec", "first")
        collector._copy_file_asset("clip.rec", "second")
        for label in ("first", "second"):
            for name in ("COPYING", "AUTHORS.txt", "NOTICE.md"):
                self.assertEqual((self.destination / label / name).read_text(), name)

    def test_single_scatter_model_keeps_notices(self):
        self.write_model({})
        (self.source / "LICENSE.txt").write_text("model notice", encoding="utf-8")
        collector = package.AssetCollector({"scatter": "model.gltf"}, self.source, self.destination)
        collector.process_top_level_paths()
        self.assertEqual((self.destination / "scatter/LICENSE.txt").read_text(), "model notice")

    def test_audio_without_folder_copies_all_clip_spellings(self):
        (self.source / "sounds").mkdir()
        for name in ("wind.wav", "jump.wav", "step.wav"):
            (self.source / "sounds" / name).write_bytes(name.encode())
        (self.source / "LICENSE.txt").write_text("scene notice", encoding="utf-8")
        config = {"audio": {"ambience": {"wind": "sounds/wind.wav"},
                            "player": {"jump": ["sounds/jump.wav"]},
                            "footsteps": {"default": {"files": ["sounds/step.wav"], "volume": 0.5}}}}
        package.AssetCollector(config, self.source, self.destination).run()
        audio = config["audio"]
        self.assertEqual(audio["folder"], "audio")
        self.assertEqual(audio["ambience"]["wind"], "wind.wav")
        self.assertEqual(audio["player"]["jump"], ["jump.wav"])
        self.assertEqual(audio["footsteps"]["default"], {"files": ["step.wav"], "volume": 0.5})
        for name in ("wind.wav", "jump.wav", "step.wav"):
            self.assertEqual((self.destination / "audio" / name).read_bytes(), name.encode())
        self.assertEqual((self.destination / "audio/LICENSE.txt").read_text(), "scene notice")

    def test_audio_folder_preserves_external_and_same_named_clips(self):
        sounds = self.source / "sounds"
        sounds.mkdir()
        (sounds / "clip.wav").write_bytes(b"inside")
        (self.source / "clip.wav").write_bytes(b"outside")
        config = {"audio": {"folder": "sounds", "spell": {"cast": ["clip.wav", "../clip.wav"],
                                                          "impact": str(self.source / "clip.wav")}}}
        package.AssetCollector(config, self.source, self.destination).run()
        cast = config["audio"]["spell"]["cast"]
        self.assertNotEqual(cast[0], cast[1])
        self.assertEqual((self.destination / "audio" / cast[0]).read_bytes(), b"inside")
        self.assertEqual((self.destination / "audio" / cast[1]).read_bytes(), b"outside")
        self.assertEqual(config["audio"]["spell"]["impact"], cast[1])

    def test_missing_audio_clip_is_an_error(self):
        config = {"audio": {"player": {"jump": "missing.wav"}}}
        with self.assertRaises(FileNotFoundError):
            package.AssetCollector(config, self.source, self.destination).run()
        self.assertFalse(self.destination.exists())

    def test_audio_dry_run_keeps_the_destination_absent(self):
        (self.source / "clip.wav").write_bytes(b"clip")
        config = {"audio": {"slide": {"ground": {"files": ["clip.wav"]}}}}
        package.AssetCollector(config, self.source, self.destination, dry_run=True).run()
        self.assertEqual(config["audio"]["folder"], "audio")
        self.assertFalse(self.destination.exists())

    def test_material_folder_preserves_original_files_and_notices(self):
        for name in ("material", "override"):
            folder = self.source / name
            folder.mkdir()
            (folder / "map.png").write_bytes(name.encode())
            (folder / "LICENSE.txt").write_text(name, encoding="utf-8")
        config = {"terrain": {"materials": {"ground": {"folder": "material", "variants": {
            "other": {"basecolor": "override/map.png"}}}}}}
        package.AssetCollector(config, self.source, self.destination).run()
        target = self.destination / "terrain/materials/ground"
        self.assertEqual((target / "map.png").read_bytes(), b"material")
        self.assertEqual((target / "override_map.png").read_bytes(), b"override")
        self.assertEqual((target / "LICENSE.txt").read_text(), "material")
        self.assertEqual((target / "override_LICENSE.txt").read_text(), "override")
        self.assertEqual(Path(config["terrain"]["materials"]["ground"]["variants"]["other"]["basecolor"]).name,
                         "override_map.png")

    def test_malformed_nested_asset_sections_have_actionable_errors(self):
        for config in ({"terrain": "folder"}, {"terrain": {"geometry": [1]}},
                       {"terrain": {"geometry": {"maps": [1]}}}, {"terrain": {"materials": [1]}},
                       {"audio": [1]}, {"audio": {"player": [1]}},
                       {"audio": {"player": {"jump": {"files": "clip.wav"}}}}):
            with self.subTest(config=config):
                with self.assertRaisesRegex(ValueError, "Config"):
                    package.AssetCollector(config, self.source, self.destination).run()
                self.assertFalse(self.destination.exists())

    def test_nonstring_asset_paths_have_actionable_errors(self):
        for value in (123, True, ["clip.wav"], {"path": "clip.wav"}):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "path must be a string"):
                    package.resolve_path(self.source, value)

    def test_required_asset_cannot_be_excluded_as_cache(self):
        source = self.source / "material"
        source.mkdir()
        package.EXCLUDED_DIRS.add(source.resolve())
        self.addCleanup(package.EXCLUDED_DIRS.clear)
        with self.assertRaisesRegex(ValueError, "also configured as a cache"):
            package.copy_directory(source, self.destination)
        self.assertFalse(self.destination.exists())

    def test_asset_directories_exclude_version_control_metadata(self):
        for name in (".git", ".hg", ".svn"):
            folder = self.source / name
            folder.mkdir()
            (folder / "history").write_bytes(b"private revisions")
        nested = self.source / "nested"
        nested.mkdir()
        (nested / ".git").write_text("gitdir: private worktree", encoding="utf-8")
        (nested / "mesh.bin").write_bytes(b"mesh")
        (self.source / ".hidden-texture").write_bytes(b"texture")
        package.copy_directory(self.source, self.destination)
        self.assertFalse((self.destination / "nested/.git").exists())
        for name in (".git", ".hg", ".svn"):
            self.assertFalse((self.destination / name).exists())
        self.assertEqual((self.destination / "nested/mesh.bin").read_bytes(), b"mesh")
        self.assertEqual((self.destination / ".hidden-texture").read_bytes(), b"texture")

    def test_output_permission_failure_is_reported_before_copy(self):
        self.destination.mkdir(parents=True)
        errors = io.StringIO()
        with patch("sys.argv", ["package.py", str(self.destination)]), \
                patch.object(package.Path, "iterdir", side_effect=PermissionError("access denied")), \
                patch.object(package, "copy_runtime") as copy_runtime, contextlib.redirect_stderr(errors):
            with self.assertRaises(SystemExit) as raised:
                package.main()
            self.assertEqual(raised.exception.code, 1)
            copy_runtime.assert_not_called()
        self.assertIn("Error: access denied", errors.getvalue())

    def test_existing_output_is_rejected_without_changes(self):
        self.destination.mkdir(parents=True)
        sentinel = self.destination / "old-runtime.dll"
        sentinel.write_bytes(b"keep")
        with patch("sys.argv", ["package.py", str(self.destination)]), \
                patch.object(package, "copy_runtime") as copy_runtime:
            with self.assertRaises(SystemExit) as raised:
                package.main()
            self.assertEqual(raised.exception.code, 1)
            copy_runtime.assert_not_called()
        self.assertEqual(sentinel.read_bytes(), b"keep")

    def test_development_streamline_is_rejected_before_runtime_copy(self):
        build = self.root / "build"
        build.mkdir()
        (build / "CMakeCache.txt").write_text(
            f"CMAKE_HOME_DIRECTORY:INTERNAL={package.REPO_ROOT}\n"
            f"NVPRO_CORE2_OUTPUT_DIR:PATH={self.root / 'output'}\n"
            "CMAKE_BUILD_TYPE:STRING=Release\n", encoding="utf-8")
        binaries = self.root / "output/_bin/Release"
        binaries.mkdir(parents=True)
        for marker in ("NVIDIA STREAMLINE DEVELOPMENT", "NVIDIA STREAMLINE DEBUG", "NOT FOR PRODUCTION"):
            with self.subTest(marker=marker):
                (binaries / "sl.interposer.dll").write_bytes(marker.encode("utf-16-le"))
                with patch("sys.argv", ["package.py", str(self.destination), "--build-dir", str(build)]), \
                        patch.object(package, "copy_runtime") as copy_runtime:
                    with self.assertRaises(SystemExit) as raised:
                        package.main()
                    self.assertEqual(raised.exception.code, 1)
                    copy_runtime.assert_not_called()
                self.assertFalse(self.destination.exists())

    def test_production_streamline_is_accepted(self):
        (self.source / "sl.interposer.dll").write_bytes("NVIDIA STREAMLINE PRODUCTION".encode("utf-16-le"))
        package.validate_streamline_runtime(self.source)

    def test_development_dlss_is_rejected_before_runtime_copy(self):
        # A complete build: without the DLSS check, main() would reach copy_runtime.
        build = self.root / "build"
        build.mkdir()
        binaries = self.root / "output/_bin/Release"
        binaries.mkdir(parents=True)
        (binaries / "sl.interposer.dll").write_bytes("NVIDIA STREAMLINE PRODUCTION".encode("utf-16-le"))
        for value in ("ON", "TRUE", "1", "YES"):
            with self.subTest(value=value):
                (build / "CMakeCache.txt").write_text(
                    f"CMAKE_HOME_DIRECTORY:INTERNAL={package.REPO_ROOT}\n"
                    f"NVPRO_CORE2_OUTPUT_DIR:PATH={self.root / 'output'}\n"
                    "CMAKE_BUILD_TYPE:STRING=Release\n"
                    f"DLSS_USE_DEVELOP_LIBRARIES:BOOL={value}\n", encoding="utf-8")
                errors = io.StringIO()
                with patch("sys.argv", ["package.py", str(self.destination), "--build-dir", str(build)]), \
                        patch.object(package, "copy_runtime") as copy_runtime, contextlib.redirect_stderr(errors):
                    with self.assertRaises(SystemExit) as raised:
                        package.main()
                    self.assertEqual(raised.exception.code, 1)
                    copy_runtime.assert_not_called()
                self.assertIn("DLSS_USE_DEVELOP_LIBRARIES", errors.getvalue())
                self.assertFalse(self.destination.exists())


if __name__ == "__main__":
    unittest.main()
