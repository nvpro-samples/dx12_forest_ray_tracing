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

#include <cstddef>
#include <cstdint>
#include <filesystem>

namespace capture {

enum class PixelFormat
{
  eRgba8,
  eRgba16Float,
  eRgba32Float,
};

// Saves pitched readback pixels with opaque alpha. The file format follows the
// extension (.png, .jpg / .jpeg, .bmp, .hdr; anything else fails). NaN / Inf
// become 0; .hdr keeps values above 1 (negatives clamp to 0), the 8-bit formats
// clamp to [0, 1] with no transfer function. Success includes encoding,
// writing, closing, and replacing the destination; failure preserves an existing file.
bool saveImage(const std::filesystem::path& path, uint32_t width, uint32_t height, size_t rowPitch, PixelFormat format, const void* pixels);

}  // namespace capture
