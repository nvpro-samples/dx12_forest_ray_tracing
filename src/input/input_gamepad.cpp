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

// Gamepad bindings and control profiles are documented in input_gamepad.hpp.

#include "input_gamepad.hpp"
#include <algorithm>
#include <cmath>

// Travel of `value` since `reference`, or 0 while it stays within `threshold`;
// a reported change moves the reference to `value`.
static float triggerTravel(float value, float& reference, float threshold)
{
  const float travel = value - reference;
  if(std::abs(travel) < threshold)
    return 0.0f;
  reference = value;
  return travel;
}

void GamepadController::followFirstGamepad()
{
  // A pad can enumerate in any GLFW slot (another controller in slot 1, or a
  // pad left in slot 2 after unplugging).
  if(glfwJoystickIsGamepad(config.joystickId))
    return;
  for(int32_t id = GLFW_JOYSTICK_1; id <= GLFW_JOYSTICK_LAST; ++id)
  {
    if(glfwJoystickIsGamepad(id))
    {
      config.joystickId = id;
      return;
    }
  }
}

bool GamepadController::isConnected() const
{
  return glfwJoystickPresent(config.joystickId) && glfwJoystickIsGamepad(config.joystickId);
}

const char* GamepadController::getName() const
{
  return isConnected() ? glfwGetGamepadName(config.joystickId) : nullptr;
}

glm::vec2 GamepadController::processStick(float x, float y) const
{
  glm::vec2 raw(x, y);
  float     mag = glm::length(raw);

  if(mag < config.deadZone)
    return glm::vec2(0.0f);

  glm::vec2 dir        = raw / mag;
  float     normalized = (mag - config.deadZone) / (1.0f - config.deadZone);
  float     curved     = std::pow(std::clamp(normalized, 0.0f, 1.0f), config.responseExponent);
  return dir * curved;
}

bool GamepadController::wasButtonJustPressed(int32_t button) const
{
  return m_state.buttons[button] == GLFW_PRESS && m_prevState.buttons[button] == GLFW_RELEASE;
}

bool GamepadController::isButtonHeld(int32_t button) const
{
  return m_state.buttons[button] == GLFW_PRESS;
}

bool GamepadController::isRecentlyUsed() const
{
  // Keep the gamepad legend visible briefly between inputs.
  constexpr float kIdleTimeout = 5.0f;
  return isConnected() && m_secondsSinceInput < kIdleTimeout;
}

void GamepadController::update(PlayerInput& input, float deltaTime)
{
  m_prevState = m_state;

  m_secondsSinceInput += deltaTime;

  if(!glfwGetGamepadState(config.joystickId, &m_state))
    return;

  // Ignore stick drift when deciding whether to show the gamepad legend.
  {
    constexpr float kAxisWake = 0.35f;
    bool            touched   = false;
    for(int32_t a = 0; a <= GLFW_GAMEPAD_AXIS_LAST && !touched; ++a)
    {
      // Triggers rest at -1 and the sticks at 0, so compare each against its
      // own rest position rather than against zero.
      const bool  isTrigger = (a == GLFW_GAMEPAD_AXIS_LEFT_TRIGGER || a == GLFW_GAMEPAD_AXIS_RIGHT_TRIGGER);
      const float rest      = isTrigger ? -1.0f : 0.0f;
      touched               = std::abs(m_state.axes[a] - rest) > kAxisWake;
    }
    for(int32_t b = 0; b <= GLFW_GAMEPAD_BUTTON_LAST && !touched; ++b)
      touched = m_state.buttons[b] == GLFW_PRESS;
    if(touched)
      m_secondsSinceInput = 0.0f;
  }

  // Triggers — GLFW reports [-1, +1]; remap to [0, 1] travel.
  m_leftTrigger  = (m_state.axes[GLFW_GAMEPAD_AXIS_LEFT_TRIGGER] + 1.0f) * 0.5f;
  m_rightTrigger = (m_state.axes[GLFW_GAMEPAD_AXIS_RIGHT_TRIGGER] + 1.0f) * 0.5f;

  // Travel since the last reported change: the reference moves only once the
  // trigger is triggerDeltaThreshold away from it, so resting-finger flutter is
  // ignored while a slow squeeze still adds up at any frame rate.
  m_leftTriggerDelta  = triggerTravel(m_leftTrigger, m_leftTriggerReference, config.triggerDeltaThreshold);
  m_rightTriggerDelta = triggerTravel(m_rightTrigger, m_rightTriggerReference, config.triggerDeltaThreshold);

  // Only trigger presses change speed; holding and releasing do not.
  // Walk reserves RT for casting and L3 for the running pace.
  if(!config.walkMode)
  {
    float rtPress  = std::max(0.0f, m_rightTriggerDelta);
    float ltPress  = std::max(0.0f, m_leftTriggerDelta);
    float netDelta = rtPress - ltPress;
    if(std::abs(netDelta) > 0.001f)
    {
      input.speedChange = netDelta * config.speedChangePerTravel;
    }
  }

  m_leftStick  = processStick(m_state.axes[GLFW_GAMEPAD_AXIS_LEFT_X], m_state.axes[GLFW_GAMEPAD_AXIS_LEFT_Y]);
  m_rightStick = processStick(m_state.axes[GLFW_GAMEPAD_AXIS_RIGHT_X], m_state.axes[GLFW_GAMEPAD_AXIS_RIGHT_Y]);

  if(config.aircraftMode && !config.detachedFreeMode)
  {
    // Aircraft uses Mode 2 drone controls: left-stick throttle/yaw, right-stick pitch/roll.
    if(glm::length(m_leftStick) > 0.001f)
    {
      input.altitude -= m_leftStick.y * config.moveSensitivity;
      input.yawControl = -m_leftStick.x * config.moveSensitivity;
    }
    if(glm::length(m_rightStick) > 0.001f)
    {
      input.look.y = m_rightStick.y * config.lookSensitivity;
      input.look.x = m_rightStick.x * config.lookSensitivity;
    }
    // Keep bumper casts separate from the free camera's altitude controls.
    input.castSpellBumper =
        wasButtonJustPressed(GLFW_GAMEPAD_BUTTON_RIGHT_BUMPER) || wasButtonJustPressed(GLFW_GAMEPAD_BUTTON_LEFT_BUMPER);
  }
  else
  {
    // Fly and the detached aircraft camera share controls; Walk gates motion while airborne.
    const bool walkControls = config.walkMode && !config.aircraftMode;
    if((!walkControls || config.isGrounded) && glm::length(m_leftStick) > 0.001f)
    {
      input.move.y = -m_leftStick.y * config.moveSensitivity;
      input.move.x = m_leftStick.x * config.moveSensitivity;
    }
    if(glm::length(m_rightStick) > 0.001f)
    {
      float pitch  = config.invertPitch ? -m_rightStick.y : m_rightStick.y;
      input.look.x = m_rightStick.x * config.lookSensitivity;
      input.look.y = pitch * config.lookSensitivity;
    }

    if(!walkControls)
    {
      // Fly: bumpers are vertical motion, on the same unit axis as Shift/Ctrl.
      if(isButtonHeld(GLFW_GAMEPAD_BUTTON_RIGHT_BUMPER))
        input.altitude += config.moveSensitivity;
      if(isButtonHeld(GLFW_GAMEPAD_BUTTON_LEFT_BUMPER))
        input.altitude -= config.moveSensitivity;
    }
    else
    {
      // Walk: A jumps, B holds crouch, RT casts.
      input.jump   = wasButtonJustPressed(GLFW_GAMEPAD_BUTTON_A);
      input.crouch = isButtonHeld(GLFW_GAMEPAD_BUTTON_B);

      // The trigger has no pressed/released state of its own: threshold its
      // travel at the halfway point and take the crossing as the press.
      const float previousRightTrigger = (m_prevState.axes[GLFW_GAMEPAD_AXIS_RIGHT_TRIGGER] + 1.0f) * 0.5f;
      const bool  rightTriggerPressed  = m_rightTrigger > 0.5f && previousRightTrigger <= 0.5f;
      input.castSpell                = input.castSpell || rightTriggerPressed;

      // Toggle the running pace on a press, matching the keyboard.
      input.toggleRun = wasButtonJustPressed(GLFW_GAMEPAD_BUTTON_LEFT_THUMB);
    }
  }

  // These actions use the same bindings in every player mode.
  input.castSpell      = input.castSpell || wasButtonJustPressed(GLFW_GAMEPAD_BUTTON_X);
  input.dropFlashlight = wasButtonJustPressed(GLFW_GAMEPAD_BUTTON_Y);

  input.cycleMode            = wasButtonJustPressed(GLFW_GAMEPAD_BUTTON_DPAD_UP);
  input.toggleAircraftCamera = wasButtonJustPressed(GLFW_GAMEPAD_BUTTON_DPAD_RIGHT);
  input.placeTorch           = wasButtonJustPressed(GLFW_GAMEPAD_BUTTON_DPAD_DOWN);
  input.toggleFlashlight     = wasButtonJustPressed(GLFW_GAMEPAD_BUTTON_DPAD_LEFT);
}
