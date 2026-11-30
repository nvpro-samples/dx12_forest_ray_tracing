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

#pragma once

#include <cstdint>
#include <glm/glm.hpp>

#include "dx12/dx12_common.hpp"

struct Resources;

// PlayerProbe — one-workgroup compute pass that ray-casts a small local
// heightfield of solid geometry around the player.
//
// Drives walk-mode collision and climbing: see
// shaders/scene/player_probe.comp.hlsl for the query itself and
// Player::supportHeightAt for what the result is used for. The pass writes into
// the shared TerrainShaderOutput readback buffer, so it needs no buffer of its
// own -- Renderer::copyReadback already ships that to the host and
// ForestElement::updateCamera already relays it into Player.
//
// Compute PSO on the global root signature; everything the shader needs (TLAS
// handle, readback address, grid placement) goes through PlayerProbeShaderIO
// push data. Same shape as GuideCleanup.
//
// Dispatch must happen after the TLAS build and before copyReadback. It is a
// no-op unless enabled -- the "Collision & climbing" checkbox in the player
// mode panel is the master switch for the whole feature, and with it off the
// player skips collision and climbing entirely.
class PlayerProbe
{
public:
  // Compile shaders/scene/player_probe.comp.hlsl and (re)build the pipeline.
  // Replace the active pipeline only after successful compilation and creation.
  void recompile(Resources& res);

  // Record the probe dispatch. `eyePosition` is the camera, which in walk mode
  // is the player; `feetY` is the altitude of the player's feet (eye minus the
  // stand / crouch eye height), used to place the ray origins. `tlasAddress` is
  // the shader handle of the active TLAS / PTLAS (AccelerationStructures::tlasAddress).
  void dispatch(dx12::CommandList cmd, Resources& res, uint64_t tlasAddress, uint64_t readbackAddress, const glm::vec3& eyePosition, float feetY);

  void deinit(Resources& res);

  bool isActive() const { return enabled && walkModeActive && pipeline != nullptr; }

  // Enables the probe and Player collision/climbing response.
  // Dispatch also requires walkModeActive.
  bool enabled{true};

  // Mirrored from Player each frame; skips the probe outside walk mode.
  bool walkModeActive{false};

  dx12::ComPtr<ID3D12PipelineState> pipeline;
};
