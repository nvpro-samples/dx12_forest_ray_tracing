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

// Embedded splash/icon resources and loading-window controls.

#include <cstddef>
#include <cstdint>

struct GLFWwindow;

namespace app_resources {

struct Blob
{
  const uint8_t* data = nullptr;
  size_t         size = 0;
};

// Returns splash JPG bytes valid for the process lifetime; do not free them.
// An empty blob means the resource is unavailable.
Blob getSplashJpg();

// Applies the embedded icon to the GLFW window on Windows.
void applyWindowIcon(GLFWwindow* window);

// Disables resize and maximize while loading to protect swapchain resources.
// Moving and closing remain available. Repeated calls are safe; false restores resizing.
void setWindowChromeLoading(GLFWwindow* window, bool loading);

// Restores and raises the window once after creation, requesting foreground focus.
// Windows focus policy may deny the request; the window does not stay always on top.
void bringWindowToFront(GLFWwindow* window);

}  // namespace app_resources
