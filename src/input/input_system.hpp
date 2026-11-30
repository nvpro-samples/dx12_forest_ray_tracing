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

#include <glm/vec2.hpp>

#include "input_gamepad.hpp"
#include "input_mouse_keyboard.hpp"
#include "input_player.hpp"

// Per-element controller, player, and mouse-smoothing state.
// ForestElement::updateCamera coordinates input with renderer-owned scene actions.
class InputSystem
{
public:
  GamepadController       gamepad;
  MouseKeyboardController keyboard;
  Player                  player;
  glm::dvec2              smoothedMousePos = {0.0, 0.0};
  bool                    hasSmoothedMouse = false;
};
