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

#include "capture_image.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <ostream>
#include <vector>

#include <glm/gtc/packing.hpp>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_WRITE_STATIC
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
#include <stb/stb_image_write.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif

#include "scene/cache_stream.hpp"

namespace capture {
namespace {

struct ImageSink
{
  std::ostream& stream;
  bool          failed = false;
};

void writeImageBytes(void* context, void* data, int size)
{
  auto& sink = *static_cast<ImageSink*>(context);
  if(sink.failed)
    return;
  // The encoder's C callback must not let stream exceptions escape.
  try
  {
    sink.stream.write(static_cast<const char*>(data), size);
    sink.failed = !sink.stream;
  }
  catch(...)
  {
    sink.failed = true;
  }
}

}  // namespace

bool saveImage(const std::filesystem::path& path, uint32_t width, uint32_t height, size_t rowPitch, PixelFormat format, const void* pixels)
{
  try
  {
    const bool   png            = nvutils::extensionMatches(path, ".png");
    const bool   jpg            = nvutils::extensionMatches(path, ".jpg") || nvutils::extensionMatches(path, ".jpeg");
    const bool   bmp            = nvutils::extensionMatches(path, ".bmp");
    const bool   hdr            = nvutils::extensionMatches(path, ".hdr");
    const size_t componentBytes = format == PixelFormat::eRgba8 ? 1 : format == PixelFormat::eRgba16Float ? 2 : 4;
    // stb uses signed int sizes internally, including its packed pixel count.
    if(!pixels || !width || !height || uint64_t(width) * height > uint64_t(std::numeric_limits<int>::max()) / 4
       || rowPitch < size_t(width) * 4 * componentBytes || height > std::numeric_limits<size_t>::max() / rowPitch
       || (!png && !jpg && !bmp && !hdr))
    {
      LOGE("Screenshot: invalid pixels, dimensions, or file extension\n");
      return false;
    }

    const size_t         count = size_t(width) * height * 4;
    std::vector<uint8_t> pixels8(hdr ? 0 : count);
    std::vector<float>   pixelsF(hdr ? count : 0);
    for(uint32_t y = 0; y < height; ++y)
    {
      const auto* row = static_cast<const uint8_t*>(pixels) + size_t(y) * rowPitch;
      for(uint32_t x = 0; x < width; ++x)
      {
        const size_t target = (size_t(y) * width + x) * 4;
        for(size_t c = 0; c < 3; ++c)
        {
          const uint8_t* source = row + (size_t(x) * 4 + c) * componentBytes;
          float          value;
          if(format == PixelFormat::eRgba8)
            value = *source / 255.f;
          else if(format == PixelFormat::eRgba16Float)
          {
            uint16_t half;
            std::memcpy(&half, source, sizeof(half));
            value = glm::unpackHalf1x16(half);
          }
          else
            std::memcpy(&value, source, sizeof(value));

          // Render guides can contain invalid values; never pass NaN to an integer conversion.
          if(!std::isfinite(value))
            value = 0.f;
          if(hdr)
            pixelsF[target + c] = std::max(value, 0.f);
          else
            pixels8[target + c] = uint8_t(std::clamp(value, 0.f, 1.f) * 255.f + 0.5f);
        }
        // G-buffer alpha contains render guides, not screenshot opacity.
        if(hdr)
          pixelsF[target + 3] = 1.f;
        else
          pixels8[target + 3] = 255;
      }
    }

    // Writes a temporary file and renames it over `path`.
    return scene::writeCacheFile(path, "image", [&](std::ostream& stream) {
      ImageSink sink{stream};
      int       encoded;
      if(png)
        encoded = stbi_write_png_to_func(writeImageBytes, &sink, int(width), int(height), 4, pixels8.data(), int(width * 4));
      else if(jpg)
        encoded = stbi_write_jpg_to_func(writeImageBytes, &sink, int(width), int(height), 4, pixels8.data(), 90);
      else if(bmp)
        encoded = stbi_write_bmp_to_func(writeImageBytes, &sink, int(width), int(height), 4, pixels8.data());
      else
        encoded = stbi_write_hdr_to_func(writeImageBytes, &sink, int(width), int(height), 4, pixelsF.data());
      if(!encoded || sink.failed)
        stream.setstate(std::ios::failbit);
    });
  }
  catch(const std::exception& e)
  {
    LOGE("Screenshot failed: %s\n", e.what());
    return false;
  }
}

}  // namespace capture
