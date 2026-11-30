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

// =========================================================================
// Viewport control legend for the current player mode and input device.
// Keep the tables in sync with input_mouse_keyboard.cpp, Player and GamepadController.
// Physical movement keys use the current keyboard layout; H toggles the legend.

#include <cctype>
#include <cstddef>
#include <string>
#include <vector>

#include <GLFW/glfw3.h>

#include "imgui.h"
#include "imgui_internal.h"

#include "app_ui.hpp"
#include "input_system.hpp"

namespace {

// One legend row: `keys` holds the key caps, '|'-separated, drawn left to
// right as individual boxes ("W|A|S|D" -> four caps).
struct KeyBind
{
  const char* keys;
  const char* action;
  // True when the single-letter caps in `keys` are key *positions* (the
  // movement cluster, polled through GLFW); localizeCaps relabels them with
  // the active layout's names at draw time.  Multi-letter caps are left alone.
  bool physical = false;
};

// Fly is the default mode: a free camera with no ground contact.
// clang-format off
constexpr KeyBind kFlyBinds[] = {
    {"W|A|S|D|Arrows", "Move", true},
    {"Shift|Ctrl", "Up / down"},
    {"LMB", "Look around"},
    {"Wheel", "Camera speed"},
    {"F", "Cast spell"},
    {"E", "Flashlight"},
    {"X", "Drop flashlight"},
    {"T", "Place torch"},
    {"M", "Walk / fly / aircraft"},
    {"Home", "Back to start"},
    {"H", "Key bindings"},
    {"F11", "Fullscreen"},
    {"Esc", "Exit fullscreen"},
};
// clang-format on

// Walk adds ground physics. Ctrl does nothing here so it is left out rather
// than listed as inert; Shift, which is the ascend axis in Fly, is reused as the
// pace toggle because walk mode ignores the altitude axis entirely.
// clang-format off
constexpr KeyBind kWalkBinds[] = {
    {"W|A|S|D|Arrows", "Move", true},
    {"Shift", "Walk / run"},
    {"Space", "Jump / climb"},
    {"C", "Crouch"},
    {"LMB", "Look around"},
    {"F", "Cast spell"},
    {"E", "Flashlight"},
    {"X", "Drop flashlight"},
    {"T", "Place torch"},
    {"M", "Walk / fly / aircraft"},
    {"Home", "Back to start"},
    {"H", "Key bindings"},
    {"F11", "Fullscreen"},
    {"Esc", "Exit fullscreen"},
};
// clang-format on

// Aircraft with a camera locked to it (Chase / Drone).
// clang-format off
constexpr KeyBind kAircraftBinds[] = {
    {"W|S|Up|Down", "Pitch", true},
    {"A|D|Left|Right", "Yaw", true},
    {"Shift|Ctrl", "Throttle"},
    {"RMB", "Roll / pitch"},
    {"Wheel", "Flying speed"},
    {"V", "Cycle camera"},
    {"F", "Cast spell"},
    {"E", "Flashlight"},
    {"X", "Drop flashlight"},
    {"T", "Place torch"},
    {"M", "Walk / fly / aircraft"},
    {"Home", "Back to start"},
    {"H", "Key bindings"},
    {"F11", "Fullscreen"},
    {"Esc", "Exit fullscreen"},
};
// clang-format on

// Detached Orbit parks the aircraft: a mouse drag orbits the camera, and the
// wheel and Shift / Ctrl zoom.
// clang-format off
constexpr KeyBind kAircraftOrbitBinds[] = {
    {"LMB|RMB", "Orbit camera"},
    {"Wheel", "Zoom"},
    {"Shift|Ctrl", "Zoom out / in"},
    {"V", "Cycle camera"},
    {"F", "Cast spell"},
    {"E", "Flashlight"},
    {"X", "Drop flashlight"},
    {"T", "Place torch"},
    {"M", "Walk / fly / aircraft"},
    {"Home", "Back to start"},
    {"H", "Key bindings"},
    {"F11", "Fullscreen"},
    {"Esc", "Exit fullscreen"},
};
// clang-format on

// The Detached free camera detaches from the aircraft and flies like Fly
// mode, so the flight controls above would be actively misleading there.
// clang-format off
constexpr KeyBind kAircraftDetachedBinds[] = {
    {"W|A|S|D|Arrows", "Move camera", true},
    {"Shift|Ctrl", "Up / down"},
    {"LMB", "Look around"},
    {"Wheel", "Camera speed"},
    {"V", "Cycle camera"},
    {"F", "Cast spell"},
    {"E", "Flashlight"},
    {"X", "Drop flashlight"},
    {"T", "Place torch"},
    {"M", "Walk / fly / aircraft"},
    {"Home", "Back to start"},
    {"H", "Key bindings"},
    {"F11", "Fullscreen"},
    {"Esc", "Exit fullscreen"},
};
// clang-format on

// =========================================================================
// Gamepad legends use GLFW's normalized Xbox labels and replace the keyboard legend
// while GamepadController::isRecentlyUsed() is true.

// Mode 2 drone layout: left stick is throttle and yaw, right stick is the
// attitude the craft translates with.
// clang-format off
constexpr KeyBind kAircraftPadBinds[] = {
    {"LS", "Throttle / yaw"},
    {"RS", "Pitch / roll"},
    {"LT|RT", "Flying speed"},
    {"LB|RB", "Cast spell"},
    {"D-Right", "Cycle camera"},
    {"D-Left", "Flashlight"},
    {"D-Down", "Place torch"},
    {"D-Up", "Walk / fly / aircraft"},
    {"X", "Cast spell"},
    {"Y", "Drop flashlight"},
};
// clang-format on

// Orbit parks the aircraft: the right stick orbits, the left stick zooms.
// clang-format off
constexpr KeyBind kAircraftOrbitPadBinds[] = {
    {"RS", "Orbit camera"},
    {"LS", "Zoom"},
    {"LT|RT", "Flying speed"},
    {"LB|RB", "Cast spell"},
    {"D-Right", "Cycle camera"},
    {"D-Left", "Flashlight"},
    {"D-Down", "Place torch"},
    {"D-Up", "Walk / fly / aircraft"},
    {"X", "Cast spell"},
    {"Y", "Drop flashlight"},
};
// clang-format on

// DetachedFree hands the sticks to the camera; the aircraft is parked.
// clang-format off
constexpr KeyBind kAircraftDetachedPadBinds[] = {
    {"LS", "Move camera"},
    {"RS", "Look"},
    {"LB|RB", "Down / up"},
    {"LT|RT", "Camera speed"},
    {"D-Right", "Cycle camera"},
    {"D-Left", "Flashlight"},
    {"D-Down", "Place torch"},
    {"D-Up", "Walk / fly / aircraft"},
    {"X", "Cast spell"},
    {"Y", "Drop flashlight"},
};
// clang-format on

// clang-format off
constexpr KeyBind kFlyPadBinds[] = {
    {"LS", "Move"},
    {"RS", "Look"},
    {"LB|RB", "Down / up"},
    {"LT|RT", "Camera speed"},
    {"D-Left", "Flashlight"},
    {"D-Down", "Place torch"},
    {"D-Up", "Walk / fly / aircraft"},
    {"X", "Cast spell"},
    {"Y", "Drop flashlight"},
};
// clang-format on

// Walk-mode actions use the face buttons.
// clang-format off
constexpr KeyBind kWalkPadBinds[] = {
    {"LS", "Move"},
    {"RS", "Look"},
    {"A", "Jump / climb"},
    {"B", "Crouch"},
    {"L3", "Walk / run"},
    {"RT|X", "Cast spell"},
    {"D-Left", "Flashlight"},
    {"D-Down", "Place torch"},
    {"D-Up", "Walk / fly / aircraft"},
    {"Y", "Drop flashlight"},
};
// clang-format on

struct Legend
{
  const char*    title;
  const KeyBind* binds;
  size_t         count;
};

Legend legendForMode(const UiVariant& ctx)
{
  // A pad in hand gets pad captions. The titles carry the suffix so it is
  // obvious which device the legend is describing, rather than leaving the
  // player to infer it from the cap names.
  const bool pad = ctx.input.gamepad.isRecentlyUsed();

  switch(ctx.input.player.getMode())
  {
    case PlayerMode::Walk:
      return pad ? Legend{"WALK \xe2\x80\x94 GAMEPAD", kWalkPadBinds, IM_ARRAYSIZE(kWalkPadBinds)} :
                   Legend{"WALK", kWalkBinds, IM_ARRAYSIZE(kWalkBinds)};
    case PlayerMode::Aircraft:
      switch(ctx.input.player.getAircraft().getCameraMode())
      {
        case AircraftCameraMode::DetachedFree:
          return pad ? Legend{"AIRCRAFT \xe2\x80\x94 FREE CAMERA \xe2\x80\x94 GAMEPAD", kAircraftDetachedPadBinds,
                              IM_ARRAYSIZE(kAircraftDetachedPadBinds)} :
                       Legend{"AIRCRAFT \xe2\x80\x94 FREE CAMERA", kAircraftDetachedBinds, IM_ARRAYSIZE(kAircraftDetachedBinds)};
        case AircraftCameraMode::DetachedOrbit:
          return pad ? Legend{"AIRCRAFT \xe2\x80\x94 ORBIT \xe2\x80\x94 GAMEPAD", kAircraftOrbitPadBinds,
                              IM_ARRAYSIZE(kAircraftOrbitPadBinds)} :
                       Legend{"AIRCRAFT \xe2\x80\x94 ORBIT", kAircraftOrbitBinds, IM_ARRAYSIZE(kAircraftOrbitBinds)};
        default:
          return pad ? Legend{"AIRCRAFT \xe2\x80\x94 GAMEPAD", kAircraftPadBinds, IM_ARRAYSIZE(kAircraftPadBinds)} :
                       Legend{"AIRCRAFT", kAircraftBinds, IM_ARRAYSIZE(kAircraftBinds)};
      }
    case PlayerMode::Fly:
    default:
      return pad ? Legend{"FLY \xe2\x80\x94 GAMEPAD", kFlyPadBinds, IM_ARRAYSIZE(kFlyPadBinds)} :
                   Legend{"FLY", kFlyBinds, IM_ARRAYSIZE(kFlyBinds)};
  }
}

// Geometry, all in unscaled pixels; multiplied by the ImGui font scale so
// the legend tracks DPI and the user's font-size choice.
constexpr float kPanelPadX   = 14.0f;
constexpr float kPanelPadY   = 12.0f;
constexpr float kMarginX     = 18.0f;
constexpr float kMarginY     = 18.0f;
constexpr float kRowSpacing  = 5.0f;
constexpr float kCapPadX     = 7.0f;
constexpr float kCapPadY     = 3.0f;
constexpr float kCapGap      = 4.0f;
constexpr float kCapToAction = 12.0f;
constexpr float kTitleGap    = 8.0f;

// Splits "W|A|S|D" into successive caps.  Returns false once exhausted;
// `outBegin`/`outEnd` bound the next token without allocating.
bool nextCap(const char*& cursor, const char*& outBegin, const char*& outEnd)
{
  if(cursor == nullptr || *cursor == '\0')
    return false;
  outBegin = cursor;
  while(*cursor != '\0' && *cursor != '|')
    ++cursor;
  outEnd = cursor;
  if(*cursor == '|')
    ++cursor;
  return outEnd != outBegin;
}

float measureCapsWidth(const char* keys, float scale)
{
  const char* cursor = keys;
  const char* begin  = nullptr;
  const char* end    = nullptr;
  float       width  = 0.0f;
  bool        first  = true;
  while(nextCap(cursor, begin, end))
  {
    const float textW = ImGui::CalcTextSize(begin, end).x;
    width += textW + 2.0f * kCapPadX * scale;
    if(!first)
      width += kCapGap * scale;
    first = false;
  }
  return width;
}

// Relabel a physical row's single-letter caps with the names the active
// keyboard layout gives those keys ("W" -> "Z" on AZERTY). Returns `keys`
// unchanged for every other row.
//
// A layout whose label is not a single ASCII character (Cyrillic, Greek, ...)
// keeps the US letter: the legend font has no glyph for it, so the honest
// label would draw as a box.
std::string localizeCaps(const KeyBind& bind)
{
  if(!bind.physical)
    return bind.keys;

  std::string out;
  const char* cursor = bind.keys;
  const char* begin  = nullptr;
  const char* end    = nullptr;
  bool        first  = true;
  while(nextCap(cursor, begin, end))
  {
    if(!first)
      out.push_back('|');
    first = false;

    if(end - begin == 1 && *begin >= 'A' && *begin <= 'Z')
    {
      const char* name = glfwGetKeyName(GLFW_KEY_A + (*begin - 'A'), 0);
      // glfwGetKeyName returns the lowercase label; the caps are drawn upper.
      if(name != nullptr && name[0] != '\0' && name[1] == '\0' && static_cast<unsigned char>(name[0]) < 0x80)
      {
        out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(name[0]))));
        continue;
      }
    }
    out.append(begin, end);
  }
  return out;
}

}  // namespace

void drawKeyBindingsOverlay(UiVariant& ctx, const ImVec2& viewportPos, const ImVec2& viewportSize)
{
  using app_ui::uiColor;

  if(!ctx.showKeyBindings)
    return;
  if(viewportSize.x <= 0.0f || viewportSize.y <= 0.0f)
    return;

  const Legend legend = legendForMode(ctx);
  if(legend.count == 0)
    return;
  const bool padLegend = ctx.input.gamepad.isRecentlyUsed();

  const float uiScale   = ImGui::GetIO().FontGlobalScale > 0.0f ? ImGui::GetIO().FontGlobalScale : 1.0f;
  const float lineH     = ImGui::GetTextLineHeight();
  const float capPadY   = kCapPadY * uiScale;
  const float rowH      = lineH + 2.0f * capPadY;
  const float capPadX   = kCapPadX * uiScale;
  const float capGap    = kCapGap * uiScale;
  const float rowGap    = kRowSpacing * uiScale;
  const float padX      = kPanelPadX * uiScale;
  const float padY      = kPanelPadY * uiScale;
  const float capToText = kCapToAction * uiScale;

  // Resolved once per row: the measuring pass and the drawing pass below have
  // to see the same caps, and a physical row's caps depend on the layout.
  std::vector<std::string> capStrings(legend.count);
  for(size_t i = 0; i < legend.count; ++i)
    capStrings[i] = localizeCaps(legend.binds[i]);

  // Column layout: every action label starts at the same x, so the caps
  // column is as wide as the widest key group in this legend.
  float capsColumnW = 0.0f;
  for(size_t i = 0; i < legend.count; ++i)
    capsColumnW = ImMax(capsColumnW, measureCapsWidth(capStrings[i].c_str(), uiScale));

  float actionsColumnW = 0.0f;
  for(size_t i = 0; i < legend.count; ++i)
    actionsColumnW = ImMax(actionsColumnW, ImGui::CalcTextSize(legend.binds[i].action).x);

  const float  titleH   = lineH + kTitleGap * uiScale;
  const float  contentW = ImMax(capsColumnW + capToText + actionsColumnW, ImGui::CalcTextSize(legend.title).x);
  const float  panelW   = padX * 2.0f + contentW;
  const float  panelH   = padY * 2.0f + titleH + float(legend.count) * rowH + float(legend.count - 1) * rowGap;
  const float  panelX   = viewportPos.x + kMarginX * uiScale;
  const float  panelY   = viewportPos.y + viewportSize.y - kMarginY * uiScale - panelH;
  const ImVec2 panelMin(panelX, panelY);
  const ImVec2 panelMax(panelX + panelW, panelY + panelH);

  // Hide the legend if it cannot fit inside the viewport.
  if(panelW > viewportSize.x - 2.0f * kMarginX * uiScale || panelH > viewportSize.y - 2.0f * kMarginY * uiScale)
    return;

  ImDrawList* dl = ImGui::GetWindowDrawList();

  const ImU32 panelBg     = ImGui::GetColorU32(uiColor(0.05f, 0.06f, 0.07f, 0.62f));
  const ImU32 panelBorder = ImGui::GetColorU32(uiColor(1.0f, 1.0f, 1.0f, 0.10f));
  const ImU32 capBg       = ImGui::GetColorU32(uiColor(1.0f, 1.0f, 1.0f, 0.12f));
  const ImU32 capBorder   = ImGui::GetColorU32(uiColor(1.0f, 1.0f, 1.0f, 0.28f));
  const ImU32 capText     = ImGui::GetColorU32(uiColor(1.0f, 1.0f, 1.0f, 0.95f));
  const ImU32 actionText  = ImGui::GetColorU32(uiColor(0.86f, 0.88f, 0.90f, 0.90f));
  const ImU32 ignoredText = ImGui::GetColorU32(uiColor(0.86f, 0.88f, 0.90f, 0.35f));
  const ImU32 titleText   = ImGui::GetColorU32(uiColor(0.55f, 0.80f, 0.45f, 0.95f));

  const float rounding = 6.0f * uiScale;
  dl->AddRectFilled(panelMin, panelMax, panelBg, rounding);
  dl->AddRect(panelMin, panelMax, panelBorder, rounding);

  float cursorY = panelMin.y + padY;
  dl->AddText(ImVec2(panelMin.x + padX, cursorY), titleText, legend.title);
  cursorY += titleH;

  for(size_t i = 0; i < legend.count; ++i)
  {
    const KeyBind& bind = legend.binds[i];
    // An action letter the layout puts on a movement key is ignored
    // (isMovementLetter), so its row is dimmed.
    const bool ignored = !padLegend && !bind.physical && bind.keys[0] >= 'A' && bind.keys[0] <= 'Z' && bind.keys[1] == '\0'
                         && ctx.input.keyboard.isMovementLetter(ImGuiKey(ImGuiKey_A + (bind.keys[0] - 'A')));

    float       capX   = panelMin.x + padX;
    const char* cursor = capStrings[i].c_str();
    const char* begin  = nullptr;
    const char* end    = nullptr;
    while(nextCap(cursor, begin, end))
    {
      const float  textW = ImGui::CalcTextSize(begin, end).x;
      const ImVec2 capMin(capX, cursorY);
      const ImVec2 capMax(capX + textW + 2.0f * capPadX, cursorY + rowH);
      dl->AddRectFilled(capMin, capMax, capBg, 3.0f * uiScale);
      dl->AddRect(capMin, capMax, capBorder, 3.0f * uiScale);
      dl->AddText(ImVec2(capMin.x + capPadX, capMin.y + capPadY), ignored ? ignoredText : capText, begin, end);
      capX = capMax.x + capGap;
    }

    dl->AddText(ImVec2(panelMin.x + padX + capsColumnW + capToText, cursorY + capPadY),
                ignored ? ignoredText : actionText, bind.action);
    cursorY += rowH + rowGap;
  }
}
