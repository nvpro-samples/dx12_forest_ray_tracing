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

#include <glm/glm.hpp>
#include "input_player.hpp"
#include "imgui.h"

struct GLFWwindow;

// MouseKeyboardController — keyboard side of the input dispatch.
// Reads ImGui's IO state once per frame and OR-s the result into the
// shared PlayerInput vector (so a key and a gamepad button can both
// fire the same action). Mouse look itself is *not* consumed here:
// the ForestElement camera path handles mouse drags directly via
// CameraManipulator. This class only contributes WASD/Shift/Ctrl
// + the discrete action keys.
//
// The movement cluster is read as PHYSICAL keys (see setWindow below), the
// named actions as the letters printed on the user's keycaps. The four keys
// written W/S/A/D below are therefore the ones in those positions -- ZQSD on
// AZERTY, ",AOE" on Dvorak. An action whose letter sits on a movement key (E on
// Dvorak, R on Colemak) is skipped, so moving never fires it.
//
// Key bindings (see the README's "Controls" section):
//   W/S, A/D, arrow keys        : movement (Fly/Walk; aircraft non-
//                                 DetachedFree remaps W/S to pitch
//                                 and A/D to yaw via Player::update).
//                                 Up/Down mirror W/S, Left/Right A/D.
//   Shift / Ctrl                : ascend/descend (Fly), throttle
//                                 (Aircraft), zoom (aircraft Orbit);
//                                 tap Shift toggles walk / run (Walk).
//   Space                       : jump, or climb a ledge (Walk only).
//   C                           : crouch (Walk only).
//   F                           : cast spell (all modes).
//   E                           : flashlight toggle (all modes).
//   X                           : drop flashlight (all modes).
//   T                           : place torch (all modes).
//   M                           : cycle Walk / Fly / Aircraft mode.
//   V                           : cycle aircraft camera modes.
//   Home                        : return to the startup pose.
//
// Not owned here: R (recompile shaders), H (key bindings legend) and
// F11 / Escape (fullscreen) are app-level keys handled in app_ui_frame.cpp.

// True when the active layout prints `letterKey` (ImGuiKey_A..Z) on one of the
// physical movement keys of `window`: Q on AZERTY, E on Dvorak, R and S on
// Colemak. Letter shortcuts check it so that moving never triggers them.
bool isMovementLetter(GLFWwindow* window, ImGuiKey letterKey);

class MouseKeyboardController
{
public:
  struct Config
  {
    float moveSensitivity = 1.0f;
  };

  Config config;

  // `canMove` gates the movement axes only: ForestElement clears it while the
  // pointer is off the viewport (and uncaptured) or while airborne in Walk mode.
  void update(PlayerInput& input, bool canMove);

  // GLFW window the movement keys are polled from, or nullptr to fall back to
  // ImGui's key state.  GLFW key tokens are physical positions named after the
  // US layout, which is what a movement cluster wants; ImGui's GLFW backend
  // translates them into the active layout's letters
  // (ImGui_ImplGlfw_TranslateUntranslatedKey), which scatters WASD on any
  // non-QWERTY layout.  Movement only: F, E, X, T, M, V are mnemonics -- the
  // letter the user reads -- so they stay on ImGui.
  void setWindow(GLFWwindow* window) { m_window = window; }

  bool isMovementLetter(ImGuiKey letterKey) const { return ::isMovementLetter(m_window, letterKey); }

private:
  GLFWwindow* m_window = nullptr;
  // Set by a Shift press; cleared by any other key, button or focus change
  // before the release, so Shift-drags and shortcuts do not toggle running.
  bool m_shiftTap = false;
};
