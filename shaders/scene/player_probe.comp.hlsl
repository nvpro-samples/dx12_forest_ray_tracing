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

// player_probe: local walkable heightfield for walk-mode collision and climbing
// =============================================================================
//
// One workgroup, one downward ray query per lane, over a PLAYER_PROBE_GRID^2
// grid of XZ positions spanning PLAYER_PROBE_EXTENT meters centered on the
// camera. Each lane writes the world Y of the top of the nearest solid surface
// beneath its cell into TerrainShaderOutput::probeGridY, which
// Renderer::copyReadback ships to the host for the *next* frame's
// Player::update.
//
// Why a heightfield and not a swept capsule or a set of purpose-built queries:
// Player's walk physics is already a heightfield walker -- it asks the world
// for one number, "how high is the ground at this XZ", and derives ground
// following, the step-up dead-band, the slope clamp and the steep-slope slide
// from it. Handing it a heightfield that includes props rather than only
// terrain makes all of those work against props too, and turns blocking and
// climbing into a comparison between two samples of the same field rather than
// into new mechanisms. See Player::supportHeightAt.
//
// SOLID GEOMETRY ONLY. The cull mask is RT_INSTANCE_VISIBILITY_SOLID_BIT, which
// terrain and non-foliage scattered objects set and which forest plants,
// foliage-flagged scattered objects and aircraft clear (see
// renderer/raytrace_cull_mask.h and the three *_write_instances shaders). Grass
// and leaf cards are alpha-tested quads; without this the probe would read the
// canopy as a ledge and the player would climb a fern.
//
// LIMITS, by construction:
//   * Overhangs ARE handled, via the front/back-face test at the hit: the rays
//     start just above climb reach, so anything arching over the player is
//     above the origin and never sampled, and anything the origin lands inside
//     comes back as a back face and is reported BLOCKED. What is not handled is
//     a second floor: a walkable surface directly above another one is invisible
//     from below, because one downward ray per cell can only report one height.
//   * Thin vertical geometry narrower than the cell pitch (~25 cm) can fall
//     between samples. The pitch is chosen against the smallest prop worth
//     blocking on, not against the smallest prop.
//   * The back-face test assumes outward-facing winding on solid geometry.
//     Instances are written with TRIANGLE_CULL_DISABLE so both faces are
//     hittable and the flag is meaningful; if a mesh were wound inside-out its
//     cells would read BLOCKED and the player would be walled out of it.

#include "renderer/render_shaderio.h"
// Defines only: this shader has no FrameInfo, so it cannot take the two
// accessors in that header.
#define RT_CULL_MASK_DEFINES_ONLY 1
#include "renderer/raytrace_cull_mask.h"

PUSH_DATA(PlayerProbeShaderIO, pc);

COMPUTE_ENTRY(main, PLAYER_PROBE_GRID, PLAYER_PROBE_GRID, 1)
{
  const uvec2 cell = gl_GlobalInvocationID.xy;
  if(cell.x >= pc.gridSize || cell.y >= pc.gridSize)
    return;

  // Cell centers, so the sampled field is symmetric about the camera and a
  // bilinear read of it is well defined right up to the last row.
  const vec2 uv       = (vec2(cell) + vec2(0.5, 0.5)) / float(pc.gridSize);
  const vec2 sampleXZ = pc.centerXZ + (uv - vec2(0.5, 0.5)) * pc.extent;

  RayDesc ray;
  ray.Origin    = vec3(sampleXZ.x, pc.originY, sampleXZ.y);
  ray.TMin      = 0.0;
  ray.Direction = vec3(0.0, -1.0, 0.0);
  ray.TMax      = pc.maxDistance;

  // Opaque: props carry alpha-tested materials in places, but any-hit
  // evaluation here would cost a material fetch per cell to decide something
  // that does not matter -- a hole in a prop's texture is not a hole you fall
  // through.  With every hit forced opaque, a single Proceed() runs the
  // traversal to completion without handing back candidates.
  RayQuery<RAY_FLAG_FORCE_OPAQUE> rayQuery;
  rayQuery.TraceRayInline(ADDR_TLAS(pc.tlasAddress), RAY_FLAG_NONE, RT_INSTANCE_VISIBILITY_SOLID_BIT, ray);
  rayQuery.Proceed();

  float hitY = PLAYER_PROBE_NO_HIT;
  if(rayQuery.CommittedStatus() != COMMITTED_NOTHING)
  {
    // The ray starts PLAYER_PROBE_HEADROOM above the feet, just past climb
    // reach, so overhangs above it are never sampled and the floor beneath them
    // is found. A FRONT-face hit is a top surface the player can stand or
    // mantle on: report its height. A BACK-face hit means the origin is inside
    // solid geometry at body height, i.e. a wall: report BLOCKED. Without the
    // back-face test, tall props would read as ground and the player would walk
    // through them.
    if(rayQuery.CommittedTriangleFrontFace())
      hitY = pc.originY - rayQuery.CommittedRayT();
    else
      hitY = PLAYER_PROBE_BLOCKED;
  }

  addrStoreAt<float>(pc.readbackAddress, TERRAIN_SHADER_OUTPUT_PROBE_GRID_Y_OFFSET + (cell.y * pc.gridSize + cell.x) * 4u, hitY);

  // One lane stamps the footprint the grid describes. Written after the grid
  // in program order but without a barrier: the host reads this buffer a frame
  // later, long after the dispatch has retired, so intra-dispatch ordering
  // between lanes is not observable.
  if(cell.x == 0u && cell.y == 0u)
  {
    addrStoreAt<vec2>(pc.readbackAddress, TERRAIN_SHADER_OUTPUT_PROBE_GRID_CENTER_XZ_OFFSET, pc.centerXZ);
    addrStoreAt<float>(pc.readbackAddress, TERRAIN_SHADER_OUTPUT_PROBE_GRID_EXTENT_OFFSET, pc.extent);
    addrStoreAt<uint32_t>(pc.readbackAddress, TERRAIN_SHADER_OUTPUT_PROBE_GRID_VALID_OFFSET, 1u);
  }
}
