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

#include "elem_fg_title.hpp"

#include <algorithm>

#include <GLFW/glfw3.h>
#undef APIENTRY

#include <fmt/format.h>
#include <imgui/imgui.h>
#include <nvutils/file_operations.hpp>
#include <nvutils/logger.hpp>

namespace forest_app {

ElementFgWindowTitle::ElementFgWindowTitle(std::string prefix, std::string suffix, PresentMultiplierGetter getPresentMultiplier)
    : m_prefix(std::move(prefix))
    , m_suffix(std::move(suffix))
    , m_getPresentMultiplier(getPresentMultiplier ? std::move(getPresentMultiplier) : PresentMultiplierGetter(&identityPresentMultiplier))
{
}

void ElementFgWindowTitle::onAttach(nvapp::ApplicationBase* app)
{
  m_app = app;
}

void ElementFgWindowTitle::onUIRender()
{
  GLFWwindow* window = (m_app != nullptr) ? m_app->getWindowHandle() : nullptr;
  if(window == nullptr)  // headless mode
  {
    return;
  }

  m_dirtyTimer += ImGui::GetIO().DeltaTime;
  if(m_dirtyTimer <= 1.0f)
  {
    return;
  }
  m_dirtyTimer = 0.0f;

  const auto& size = m_app->getViewportSize();
  // ImGui's smoothed FPS counts main-thread frames, i.e. render FPS.
  // With FG on, SL presents `multiplier` swapchain images per render
  // frame, so displayed FPS = renderFps * multiplier. Surfacing that
  // distinction in the title bar is the entire point of this element.
  const float       renderFps = ImGui::GetIO().Framerate;
  const float       frameMs   = 1000.0f / std::max(renderFps, 1e-3f);
  const std::string exeName   = nvutils::utf8FromPath(nvutils::getExecutablePath().stem());

  // Resolve multiplier safely. Treat 0 (uninitialized SL state) as 1.
  uint32_t multiplier = 1u;
  if(m_getPresentMultiplier)
  {
    const uint32_t reported = m_getPresentMultiplier();
    multiplier              = (reported == 0u) ? 1u : reported;
  }

  std::string title;
  if(!m_prefix.empty())
  {
    title += fmt::format("{} | ", m_prefix);
  }
  title += fmt::format("{} | {}x{}", exeName, size.x, size.y);

  if(multiplier > 1u)
  {
    const float displayedFps = renderFps * static_cast<float>(multiplier);
    title += fmt::format(" | {:.0f} FPS render / {:.0f} FPS displayed (x{}) / {:.3f}ms", renderFps, displayedFps, multiplier, frameMs);
  }
  else
  {
    title += fmt::format(" | {:.0f} FPS / {:.3f}ms", renderFps, frameMs);
  }

  if(!m_suffix.empty())
  {
    title += fmt::format(" | {}", m_suffix);
  }

  glfwSetWindowTitle(window, title.c_str());
}

}  // namespace forest_app
