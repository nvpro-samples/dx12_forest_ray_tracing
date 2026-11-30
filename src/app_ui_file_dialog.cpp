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

#include "app_ui_file_dialog.hpp"

#include <string>
#include <thread>
#include <system_error>
#include <utility>

#include "nvgui/file_dialog.hpp"
#include "nvutils/logger.hpp"

namespace app_ui {

bool AsyncSaveFileDialog::open(GLFWwindow* window, const char* title, const char* filter, const std::filesystem::path& initialFilename)
{
  if(m_state != nullptr || window == nullptr)
    return false;

  // Copies, not pointers: the worker outlives this call by design.
  std::string           titleCopy(title != nullptr ? title : "");
  std::string           filterCopy(filter != nullptr ? filter : "");
  std::filesystem::path initialCopy = initialFilename;

  auto state = std::make_shared<State>();
  try
  {
    std::thread([state, window, titleCopy, filterCopy, initialCopy]() {
      std::filesystem::path picked;
      try
      {
        picked = nvgui::windowSaveFileDialog(window, titleCopy.c_str(), filterCopy.c_str(), initialCopy);
      }
      catch(...)
      {
        picked.clear();  // Reported as a cancel; an escaping exception would terminate the process.
      }
      std::lock_guard<std::mutex> lock(state->mutex);
      state->result = std::move(picked);
      state->ready  = true;
    }).detach();
  }
  catch(const std::system_error& e)
  {
    LOGE("Could not start the save dialog: %s\n", e.what());
    return false;
  }
  m_state = std::move(state);
  return true;
}

bool AsyncSaveFileDialog::takeResult(std::filesystem::path& result)
{
  if(m_state == nullptr)
    return false;
  {
    std::lock_guard<std::mutex> lock(m_state->mutex);
    if(!m_state->ready)
      return false;
    result = std::move(m_state->result);
  }
  m_state.reset();
  return true;
}

}  // namespace app_ui
