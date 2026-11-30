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

// AircraftProbe -- outward ray bundle that samples the world around the flown
// aircraft, so it can be blocked by terrain and trees instead of sinking
// through the one and flying inside the other.
//
// The aircraft counterpart of PlayerProbe, and built the same way: a compute
// PSO on the global root signature, writing into the shared
// TerrainShaderOutput readback buffer that Renderer::copyReadback already ships
// to the host and forest_element.cpp already relays. It therefore needs no
// buffer, no root signature and no lifetime of its own beyond the pipeline.
//
// The query itself differs from PlayerProbe's: walking is a heightfield
// problem, flying is not. See shaders/scene/aircraft_probe.comp.hlsl for the
// query and Aircraft::resolveClearance for what the host does with the result.
//
// Dispatch must happen after the TLAS build and before copyReadback. It is a
// no-op unless enabled and the player is actually flying -- Walk and Fly pay
// nothing for it being on.
class AircraftProbe
{
public:
  // Compile shaders/scene/aircraft_probe.comp.hlsl and (re)build the pipeline.
  // Replace the active pipeline only after successful compilation and creation.
  void recompile(Resources& res);

  // Record the bundle. `originWS` is the hull center (Aircraft::getHullCenter),
  // `range` how far each ray reaches (Aircraft::getClearanceProbeRange) -- both
  // come from the aircraft because both depend on the loaded model's AABB.
  // `tlasAddress` is the shader handle of the active TLAS / PTLAS.
  void dispatch(dx12::CommandList cmd, Resources& res, uint64_t tlasAddress, uint64_t readbackAddress, const glm::vec3& originWS, float range);

  void deinit(Resources& res);

  bool isActive() const { return enabled && aircraftModeActive && pipeline != nullptr; }

  // Enables the probe and Aircraft collision response. When disabled,
  // Aircraft uses only the heightmap clearance clamp.
  bool enabled{true};

  // Mirrored from Player each frame. The bundle is only ever cast for the craft
  // the user is flying; the AI fleet keeps its own heightmap terrain-following
  // in Renderer::updateAircraftFleet and is not probed.
  bool aircraftModeActive{false};

  dx12::ComPtr<ID3D12PipelineState> pipeline;
};
