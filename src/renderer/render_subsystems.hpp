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

#include "sky_env_map.hpp"
#include "g_buffer.hpp"
#include "acceleration_structures.hpp"
#include "ray_tracing_pipeline.hpp"
#include "postprocess.hpp"
#include "player_probe.hpp"
#include "aircraft_probe.hpp"

struct Resources;

// RenderSubsystems — composition aggregator owning every per-stage piece of
// D3D12 rendering state. Held by value as `m_render` on the top-level
// Renderer; sub-object names match the field paths used throughout the code
// base (e.g. m_render.sky, m_render.postprocess.dlss).
//
// Sub-objects:
//   sky          : pre-baked latitude-longitude sky env map + the
//                  PhysicalSkyParameters buffer (sky_env_map.hpp). Sampled by
//                  the RT shaders, the fog march and compositing.
//   gBuffer      : two nvdx12::RenderTarget. `main` is render-resolution with the
//                  eight GBuffer::Semantic attachments (out, AO, depth, diffuse
//                  albedo, specular albedo, normal-roughness, motion vectors,
//                  specular motion vectors; the bloom scratch lives in
//                  Compositing). `dlssOut` is the single display-resolution
//                  DLSS upscale destination.
//   accel        : TLAS / PTLAS state — see acceleration_structures.hpp for
//                  the partitioned vs regular trade-off and rebuild policy.
//   rtPipeline   : three heap-driven RT pipelines (minimal / aux /
//                  beauty-GI) and their SBTs.
//   postprocess  : fog ray march + compositing + DLSS guide cleanup +
//                  P010 encode + DLSS state (NGX + Streamline + FG hudless).
//   playerProbe  : one-workgroup ray-cast of a local solid-geometry
//                  heightfield around the player, driving walk-mode collision
//                  and climbing (player_probe.hpp). Lives here rather than in
//                  postprocess because it runs before copyReadback, not in the
//                  post chain, and because it owns the master switch for the
//                  whole ground-movement feature.
//   aircraftProbe: the same idea for the flown aircraft, but an outward ray
//                  bundle rather than a heightfield -- flying can be blocked
//                  from any direction, walking cannot (aircraft_probe.hpp).
//                  Dispatched next to playerProbe and into the same readback.
//
// Public access on every sub-object is deliberate: this is a composition
// boundary, not an encapsulation boundary. Each sub-object exposes its own
// init/deinit pair.
class RenderSubsystems
{
public:
  SkyEnvMap              sky;
  GBuffer                gBuffer;
  AccelerationStructures accel;
  RayTracingPipeline     rtPipeline;
  PostProcess            postprocess;
  PlayerProbe            playerProbe;
  AircraftProbe          aircraftProbe;
};
