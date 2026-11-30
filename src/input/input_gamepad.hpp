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

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include "input_player.hpp"

// GamepadController — gamepad layer of the input dispatch (Xbox layout).
// Polled once per frame by ForestElement, BEFORE the keyboard layer: it
// assigns its PlayerInput fields and the keyboard then ORs/adds on top, so a
// key and a button can fire the same action.
//
// Three control profiles, picked from `Config` flags:
//
//   1. Standard Fly/Walk (!aircraftMode):
//        Left stick  = movement (move.x/y), L3 = pace toggle (Walk).
//        Right stick = look (look.x/y).
//        LB/RB       = altitude (Fly); unused in Walk.
//        A / B / RT  = jump / crouch / cast (Walk only).
//
//   2. Aircraft Mode 2 drone (aircraftMode && !detachedFreeMode):
//        Left  Y     = throttle (input.altitude).
//        Left  X     = yaw      (input.yawControl).
//        Right Y     = pitch    (input.look.y).
//        Right X     = roll     (input.look.x).
//        LB/RB       = cast spell, reported as castSpellBumper so the
//                      consumer can honor it in Aircraft mode only (the
//                      same buttons are altitude in Fly).
//
//   3. Aircraft DetachedFree (aircraftMode && detachedFreeMode):
//        Behaves like Standard Fly: stick → move/look, bumpers →
//        altitude. The aircraft itself stays put; only the camera
//        flies.
//
// Buttons (always-on, mode-independent):
//   X           : cast spell.
//   Y           : drop flashlight.
//   D-pad Up    : cycle player mode (Walk -> Fly -> Aircraft).
//   D-pad Right : cycle aircraft camera modes.
//   D-pad Down  : place torch.
//   D-pad Left  : toggle flashlight.
//
// Outside Walk, trigger press travel adjusts speed once; holding does not
// keep accelerating. triggerDeltaThreshold is a hysteresis on the travel: it
// filters rest-position jitter at any frame rate.
class GamepadController
{
public:
  // Shared dead-zone limits for the UI and config loader.
  static constexpr float kDeadZoneMin = 0.05f;
  static constexpr float kDeadZoneMax = 0.3f;

  struct Config
  {
    float   deadZone              = 0.15f;
    float   lookSensitivity       = 2.5f;
    float   moveSensitivity       = 1.0f;
    float   triggerDeltaThreshold = 0.02f;
    float   speedChangePerTravel  = 5.0f;
    bool    invertPitch           = false;
    float   responseExponent      = 2.0f;  // gamma curve on stick magnitude
    int32_t joystickId            = GLFW_JOYSTICK_1;  // moved by followFirstGamepad() to the first connected gamepad
    bool    walkMode              = false;
    bool    isGrounded            = true;
    bool    aircraftMode          = false;  // Mode 2 drone controls (LS = throttle/yaw)
    bool    detachedFreeMode      = false;  // Aircraft camera in DetachedFree
  };

  Config config;

  // Points config.joystickId at the first connected gamepad when its slot holds
  // none; called every frame before isConnected().
  void followFirstGamepad();
  bool isConnected() const;

  // True for recent non-neutral input from a connected pad; selects the UI legend.
  bool        isRecentlyUsed() const;
  const char* getName() const;

  void update(PlayerInput& input, float deltaTime);

  bool wasButtonJustPressed(int32_t button) const;
  bool isButtonHeld(int32_t button) const;

  // State queries — exposed for the on-screen gamepad debug panel.
  glm::vec2 getLeftStick() const { return m_leftStick; }
  glm::vec2 getRightStick() const { return m_rightStick; }
  float     getLeftTrigger() const { return m_leftTrigger; }
  float     getRightTrigger() const { return m_rightTrigger; }
  float     getLeftTriggerDelta() const { return m_leftTriggerDelta; }
  float     getRightTriggerDelta() const { return m_rightTriggerDelta; }

private:
  // Dead zone + gamma curve on a stick, applied radially so the dead zone is
  // a circle rather than a square.
  glm::vec2 processStick(float x, float y) const;

  GLFWgamepadstate m_state{};
  GLFWgamepadstate m_prevState{};
  glm::vec2        m_leftStick{0.0f};
  glm::vec2        m_rightStick{0.0f};
  float            m_leftTrigger       = 0.0f;
  float            m_rightTrigger      = 0.0f;
  // Trigger values the travel deltas are measured from (see triggerTravel).
  float            m_leftTriggerReference  = 0.0f;
  float            m_rightTriggerReference = 0.0f;
  float            m_leftTriggerDelta  = 0.0f;
  float            m_rightTriggerDelta = 0.0f;
  // Seconds since the last non-neutral input on this pad; huge until one
  // arrives. Advanced in update(), which is also the only place it is reset.
  float m_secondsSinceInput = 1.0e9f;
};
