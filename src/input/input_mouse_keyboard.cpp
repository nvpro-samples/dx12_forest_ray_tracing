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

// Keyboard bindings are documented in input_mouse_keyboard.hpp.
// Axes add to gamepad input; action buttons combine with it.

#include <GLFW/glfw3.h>

#include "input_mouse_keyboard.hpp"

// GLFW preserves the physical WASD positions across keyboard layouts.
static bool physicalKeyDown(GLFWwindow* window, int glfwKey)
{
  return window != nullptr && glfwGetKey(window, glfwKey) == GLFW_PRESS;
}

bool isMovementLetter(GLFWwindow* window, ImGuiKey letterKey)
{
  if(window == nullptr || letterKey < ImGuiKey_A || letterKey > ImGuiKey_Z)
    return false;
  // glfwGetKeyName gives the layout's character for a physical key, the same
  // translation ImGui's GLFW backend applies to the letter keys.
  for(int glfwKey : {GLFW_KEY_W, GLFW_KEY_A, GLFW_KEY_S, GLFW_KEY_D})
  {
    const char* name = glfwGetKeyName(glfwKey, 0);
    if(name == nullptr || name[0] == '\0' || name[1] != '\0')
      continue;
    const char c = (name[0] >= 'A' && name[0] <= 'Z') ? char(name[0] - 'A' + 'a') : name[0];
    if(c >= 'a' && c <= 'z' && ImGuiKey(ImGuiKey_A + (c - 'a')) == letterKey)
      return true;
  }
  return false;
}

// True when a key or mouse button other than Shift went down this frame.
static bool nonShiftKeyPressed()
{
  for(int key = ImGuiKey_NamedKey_BEGIN; key < ImGuiKey_NamedKey_END; ++key)
  {
    if(key == ImGuiKey_LeftShift || key == ImGuiKey_RightShift || key == ImGuiKey_ReservedForModShift)
      continue;
    if(ImGui::IsKeyPressed(ImGuiKey(key), false))
      return true;
  }
  return false;
}

void MouseKeyboardController::update(PlayerInput& input, bool canMove)
{
  // Text editing consumes player keys. Panel navigation focus alone does not.
  if(ImGui::GetIO().WantTextInput)
    return;

  bool ctrl  = ImGui::IsKeyDown(ImGuiKey_LeftCtrl) || ImGui::IsKeyDown(ImGuiKey_RightCtrl);
  bool shift = ImGui::IsKeyDown(ImGuiKey_LeftShift) || ImGui::IsKeyDown(ImGuiKey_RightShift);
  bool alt   = ImGui::IsKeyDown(ImGuiKey_LeftAlt) || ImGui::IsKeyDown(ImGuiKey_RightAlt);

  // Movement axis. Held under Alt is reserved for editor look-around in
  // the underlying CameraManipulator, so we suppress movement keys then.
  if(canMove && !alt)
  {
    // Use physical WASD positions, with ImGui letters as the windowless fallback.
    // ForestElement::updateCamera releases UI navigation focus over the viewport
    // so the arrow-key alternatives control movement there.
    const auto moveKeyDown = [this](int glfwKey, ImGuiKey letterKey, ImGuiKey arrowKey) {
      const bool letterHeld = (m_window != nullptr) ? physicalKeyDown(m_window, glfwKey) : ImGui::IsKeyDown(letterKey);
      return letterHeld || ImGui::IsKeyDown(arrowKey);
    };

    if(moveKeyDown(GLFW_KEY_W, ImGuiKey_W, ImGuiKey_UpArrow))
      input.move.y += config.moveSensitivity;
    if(moveKeyDown(GLFW_KEY_S, ImGuiKey_S, ImGuiKey_DownArrow))
      input.move.y -= config.moveSensitivity;
    if(moveKeyDown(GLFW_KEY_D, ImGuiKey_D, ImGuiKey_RightArrow))
      input.move.x += config.moveSensitivity;
    if(moveKeyDown(GLFW_KEY_A, ImGuiKey_A, ImGuiKey_LeftArrow))
      input.move.x -= config.moveSensitivity;

    // Fly: vertical. Aircraft: throttle. (Same source axis routed by
    // Player::updateAircraftMode based on camera mode.)
    if(shift)
      input.altitude += config.moveSensitivity;
    if(ctrl)
      input.altitude -= config.moveSensitivity;
  }

  // The action letters, unless the layout puts them on a movement key.
  const auto actionDown    = [this](ImGuiKey key) { return !isMovementLetter(key) && ImGui::IsKeyDown(key); };
  const auto actionPressed = [this](ImGuiKey key, bool repeat) {
    return !isMovementLetter(key) && ImGui::IsKeyPressed(key, repeat);
  };

  const bool jumpPressed = ImGui::IsKeyPressed(ImGuiKey_Space);
  const bool crouchHeld  = actionDown(ImGuiKey_C);
  // Tap Shift to run: holding it modifies mouse dragging in CameraManipulator
  // and it is part of shortcuts such as Win+Shift+S, so only a press and
  // release with nothing else in between toggles.
  const bool super = ImGui::IsKeyDown(ImGuiKey_LeftSuper) || ImGui::IsKeyDown(ImGuiKey_RightSuper);
  const bool shiftPressed = ImGui::IsKeyPressed(ImGuiKey_LeftShift, false) || ImGui::IsKeyPressed(ImGuiKey_RightShift, false);
  const bool shiftReleased = !shift && (ImGui::IsKeyReleased(ImGuiKey_LeftShift) || ImGui::IsKeyReleased(ImGuiKey_RightShift));
  if(shiftPressed)
    m_shiftTap = !ctrl && !alt && !super && !nonShiftKeyPressed();
  else if(ImGui::GetIO().AppFocusLost || nonShiftKeyPressed())
    m_shiftTap = false;
  const bool runTogglePressed = shiftReleased && m_shiftTap;
  if(shiftReleased)
    m_shiftTap = false;

  input.jump             = input.jump || jumpPressed;
  input.crouch           = input.crouch || crouchHeld;
  input.toggleRun        = input.toggleRun || runTogglePressed;
  input.castSpell        = input.castSpell || actionPressed(ImGuiKey_F, true);
  input.toggleFlashlight = input.toggleFlashlight || actionPressed(ImGuiKey_E, false);
  input.dropFlashlight   = input.dropFlashlight || actionPressed(ImGuiKey_X, false);
  input.placeTorch       = input.placeTorch || actionPressed(ImGuiKey_T, false);

  // Mode changes and Home remain available while movement is gated.
  input.cycleMode = input.cycleMode || actionPressed(ImGuiKey_M, false);
  // Ctrl+Shift+V is the View menu's V-Sync shortcut.
  const bool vsyncChord      = ImGui::GetIO().KeyCtrl && ImGui::GetIO().KeyShift;
  input.toggleAircraftCamera = input.toggleAircraftCamera || (actionPressed(ImGuiKey_V, false) && !vsyncChord);
  // ForestElement restores the renderer's startup pose.
  input.returnToStart = input.returnToStart || ImGui::IsKeyPressed(ImGuiKey_Home, false);
}
