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

// CPU screenshot checks: encoding, readback row layout, and safe file replacement.
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include <glm/gtc/packing.hpp>
#include <nvutils/file_operations.hpp>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include <stb/stb_image.h>

#include "auxiliary/capture_image.hpp"

namespace {

int g_failures = 0;

void check(bool ok, const char* name)
{
  printf("%s: %s\n", ok ? "PASS" : "FAIL", name);
  if(!ok)
    ++g_failures;
}

std::vector<uint8_t> readFile(const std::filesystem::path& path)
{
  std::ifstream file(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

void testFormat(const std::filesystem::path& path, capture::PixelFormat format)
{
  constexpr uint32_t   width = 16, height = 8;
  const size_t         componentBytes = format == capture::PixelFormat::eRgba8       ? 1 :
                                        format == capture::PixelFormat::eRgba16Float ? 2 :
                                                                                       4;
  const size_t         pitch          = width * 4 * componentBytes + 32;
  std::vector<uint8_t> pixels(pitch * height, 0xCD);
  for(uint32_t y = 0; y < height; ++y)
    for(uint32_t x = 0; x < width; ++x)
      for(size_t c = 0; c < 4; ++c)
      {
        const float value  = c == 0 ? (y < 4 ? 0.75f : 0.25f) : c == 1 ? 0.5f : c == 2 ? 0.125f : 0.f;
        uint8_t*    target = pixels.data() + y * pitch + (x * 4 + c) * componentBytes;
        if(componentBytes == 1)
          *target = uint8_t(value * 255.f + 0.5f);
        else if(componentBytes == 2)
        {
          const uint16_t half = glm::packHalf1x16(value);
          std::memcpy(target, &half, sizeof(half));
        }
        else
          std::memcpy(target, &value, sizeof(value));
      }

  bool       ok      = capture::saveImage(path, width, height, pitch, format, pixels.data());
  const auto encoded = readFile(path);
  int        w = 0, h = 0, components = 0;
  if(nvutils::extensionMatches(path, ".hdr"))
  {
    float* decoded = stbi_loadf_from_memory(encoded.data(), int(encoded.size()), &w, &h, &components, 4);
    ok &= decoded && w == width && h == height;
    if(decoded && w == width && h == height)
    {
      ok &= std::abs(decoded[0] - 0.75f) < 0.01f && std::abs(decoded[width * 6 * 4] - 0.25f) < 0.01f;
      ok &= std::abs(decoded[1] - 0.5f) < 0.01f && std::abs(decoded[2] - 0.125f) < 0.01f;
      for(size_t i = 3; i < size_t(width) * height * 4; i += 4)
        ok &= decoded[i] == 1.f;
    }
    stbi_image_free(decoded);
  }
  else
  {
    uint8_t* decoded = stbi_load_from_memory(encoded.data(), int(encoded.size()), &w, &h, &components, 4);
    ok &= decoded && w == width && h == height;
    if(decoded && w == width && h == height)
    {
      ok &= std::abs(int(decoded[0]) - 191) <= 3 && std::abs(int(decoded[width * 6 * 4]) - 64) <= 3;
      ok &= std::abs(int(decoded[1]) - 128) <= 3 && std::abs(int(decoded[2]) - 32) <= 3;
      for(size_t i = 3; i < size_t(width) * height * 4; i += 4)
        ok &= decoded[i] == 255;
    }
    stbi_image_free(decoded);
  }
  check(ok, nvutils::utf8FromPath(path.filename()).c_str());
}

void testFiles(const std::filesystem::path& directory)
{
  for(auto format : {capture::PixelFormat::eRgba8, capture::PixelFormat::eRgba16Float, capture::PixelFormat::eRgba32Float})
    for(const char* extension : {".png", ".jpg", ".jpeg", ".bmp", ".hdr", ".PNG"})
      testFormat(directory / (std::to_string(int(format)) + extension), format);

  const std::array<float, 8> pixels{4.f, 0.5f, 0.125f, 0.f, 0.25f, 0.5f, 0.75f, 0.f};
  const auto                 hdrPath = directory / "range.hdr";
  check(capture::saveImage(hdrPath, 2, 1, sizeof(pixels), capture::PixelFormat::eRgba32Float, pixels.data()), "HDR save");
  const auto hdr = readFile(hdrPath);
  int        w = 0, h = 0, components = 0;
  float*     decoded = stbi_loadf_from_memory(hdr.data(), int(hdr.size()), &w, &h, &components, 4);
  check(decoded && w == 2 && h == 1 && decoded[0] == 4.f && decoded[1] == 0.5f && decoded[2] == 0.125f,
        "HDR values above one are preserved");
  stbi_image_free(decoded);

  const auto path = directory / u8"capture_\u68EE\u6797_\u00E9t\u00E9.png";
  check(capture::saveImage(path, 2, 1, sizeof(pixels), capture::PixelFormat::eRgba32Float, pixels.data()), "Unicode destination");
  const auto original = readFile(path);
  check(!original.empty(), "Unicode file is readable through its native path");
  check(capture::saveImage(path, 1, 1, sizeof(pixels), capture::PixelFormat::eRgba32Float, pixels.data()),
        "Overwrite existing screenshot");
  check(readFile(path) != original, "Overwrite replaces the previous bytes");
  const auto replacement = readFile(path);
  check(!capture::saveImage(path, 2, 1, 4, capture::PixelFormat::eRgba32Float, pixels.data()) && readFile(path) == replacement,
        "Rejected pixels preserve an existing screenshot");
  check(!capture::saveImage(directory / "missing" / "capture.png", 2, 1, sizeof(pixels),
                            capture::PixelFormat::eRgba32Float, pixels.data()),
        "Missing parent directory reports failure");

  const auto blocked = directory / "blocked.png";
  std::filesystem::create_directory(blocked);
  const auto marker = blocked / "keep.txt";
  {
    std::ofstream file(marker);
    file << "keep";
  }
  const auto markerBytes = readFile(marker);
  check(!capture::saveImage(blocked, 2, 1, sizeof(pixels), capture::PixelFormat::eRgba32Float, pixels.data())
            && readFile(marker) == markerBytes && !markerBytes.empty(),
        "Invalid destination preserves its existing contents");
  std::filesystem::remove(marker);
  bool noTemporaries = true;
  for(const auto& entry : std::filesystem::directory_iterator(directory))
    noTemporaries &= entry.path().extension() != ".tmp";
  check(noTemporaries, "Failed writes leave no temporary files");
}

}  // namespace

int main()
{
  std::filesystem::path directory;
  bool                  created = false;
  try
  {
    directory = std::filesystem::temp_directory_path()
                / ("forest_capture_image_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    created = std::filesystem::create_directory(directory);
    if(!created)
      throw std::runtime_error("Could not create a fresh test directory");
    testFiles(directory);
  }
  catch(const std::exception& e)
  {
    check(false, e.what());
  }
  if(created)
  {
    // Only remove known files and direct children of the directory this run created.
    std::error_code ec;
    std::filesystem::remove(directory / "blocked.png" / "keep.txt", ec);
    for(const auto& entry : std::filesystem::directory_iterator(directory, ec))
      std::filesystem::remove(entry.path(), ec);
    std::filesystem::remove(directory, ec);
    check(!ec, "Test files cleaned up");
  }
  return g_failures ? 1 : 0;
}
