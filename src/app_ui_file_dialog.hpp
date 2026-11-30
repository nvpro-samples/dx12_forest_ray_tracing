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

// Poll-based native save dialog. A worker provides the Win32 single-threaded COM
// apartment required by IFileDialog; the audio backend can initialize the main
// thread as multithreaded. The main loop keeps rendering and pumping owner messages.
// Call open() to start, then takeResult() each frame until it returns true.

#pragma once

#include <filesystem>
#include <memory>
#include <mutex>

struct GLFWwindow;

namespace app_ui {

class AsyncSaveFileDialog
{
public:
  // Starts the dialog unless one is already up (the shell only lets the
  // window own one modal dialog at a time).  Returns true when it started.
  bool open(GLFWwindow* window, const char* title, const char* filter, const std::filesystem::path& initialFilename = {});

  bool isOpen() const { return m_state != nullptr; }

  // On the frame the dialog closes, writes what the user picked into
  // `result` and returns true, exactly once.  `result` is empty when the
  // user canceled.  Returns false on every other frame.
  bool takeResult(std::filesystem::path& result);

private:
  // Shared with a detached worker, so destroying this object (a function-local
  // static at exit) never waits for a dialog the user left open.
  struct State
  {
    std::mutex            mutex;
    bool                  ready = false;
    std::filesystem::path result;
  };
  std::shared_ptr<State> m_state;
};

}  // namespace app_ui
