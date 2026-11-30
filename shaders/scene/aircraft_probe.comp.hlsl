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

// aircraft_probe: outward clearance ray bundle around the flown aircraft
// =============================================================================
//
// AIRCRAFT_PROBE_RAYS rays, one per lane, cast OUTWARD from the hull center
// over a Fibonacci-spiral direction set. Each lane writes the world position of
// the first surface its ray met, tagged with one of the AIRCRAFT_PROBE_* kinds
// (miss / contact / solid contact / inside solid), into
// TerrainShaderOutput::aircraftProbeHits. Renderer::copyReadback ships that to
// the host, and Aircraft::resolveClearance collides against it on the *next*
// frame. See the block comment above AircraftProbeShaderIO in
// renderer/render_shaderio.h for why this returns points and not distances.
//
// Outward-from-inside rather than a downward heightfield like the player probe:
// an aircraft is a volume that can be blocked from any direction, so the query
// covers the whole sphere. Casting from inside the hull makes the result
// model-independent -- the hull's extent in each direction is applied on the
// host against whatever glTF is loaded, so a bigger model simply consumes more
// of each ray.
//
// The direction set is FIXED, not jittered per frame. The response is a hard
// positional push, so sampling noise becomes noise in the correction: a
// hovering craft that shivers against a tree.
//
// LIMITS, by construction:
//   * Angular resolution. AIRCRAFT_PROBE_RAYS over the sphere is a sample every
//     ~9 degrees, so at 8 m reach the gaps are a bit over a meter. A canopy is
//     always caught; a bare trunk under one can slip between rays. Accepted: a
//     tree is mostly canopy.
//   * Alpha. Rays are opaque, so a leaf card blocks regardless of its cutout --
//     the conservative direction, and the one we want.
//   * Over standing water the drawn surface IS the water: the terrain mesh is
//     clamped up to the plane and no bed geometry exists beneath it.

#include "renderer/render_shaderio.h"
// Defines only: this shader has no FrameInfo, so it cannot take the two
// accessors in that header.
#define RT_CULL_MASK_DEFINES_ONLY 1
#include "renderer/raytrace_cull_mask.h"

PUSH_DATA(AircraftProbeShaderIO, pc);

// Fibonacci spiral on the unit sphere: the cheapest way to get a direction set
// with no clustering at the poles and no seam, which matters because a cluster
// is a direction the collision response is over-weighted in.
vec3 probeDirection(uint32_t i, uint32_t count)
{
  const float goldenAngle = 2.399963229728653;  // pi * (3 - sqrt(5))

  const float y   = 1.0 - (2.0 * float(i) + 1.0) / float(count);
  const float r   = sqrt(max(0.0, 1.0 - y * y));
  const float phi = goldenAngle * float(i);

  return vec3(r * cos(phi), y, r * sin(phi));
}

// Nearest committed hit along `ray` against the instances in `mask`; returns
// false on a miss.  Every hit is forced opaque, so a single Proceed() runs the
// traversal to completion without handing back candidates.
bool traceProbe(uint32_t mask, RayDesc ray, out float t, out bool frontFace)
{
  RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
  q.TraceRayInline(ADDR_TLAS(pc.tlasAddress), RAY_FLAG_NONE, mask, ray);
  q.Proceed();
  t         = 0.0;
  frontFace = false;
  if(q.CommittedStatus() == COMMITTED_NOTHING)
    return false;
  t         = q.CommittedRayT();
  frontFace = q.CommittedTriangleFrontFace();
  return true;
}

COMPUTE_ENTRY(main, AIRCRAFT_PROBE_LOCAL_SIZE, 1, 1)
{
  const uint32_t rayIndex = gl_GlobalInvocationID.x;
  if(rayIndex >= pc.rayCount)
    return;

  const vec3 direction = probeDirection(rayIndex, pc.rayCount);

  RayDesc ray;
  ray.Origin    = pc.originWS;
  ray.TMin      = 0.0;
  ray.Direction = direction;
  ray.TMax      = pc.maxDistance;

  // Opaque: props and plants carry alpha-tested materials, but any-hit
  // evaluation would cost a material fetch per ray to decide something that
  // does not matter -- a hole in a leaf texture is not a hole an aircraft fits
  // through.
  float tSolid, tBulky;
  bool  frontSolid, frontBulky;
  bool  hasSolid = traceProbe(RT_INSTANCE_VISIBILITY_SOLID_BIT, ray, tSolid, frontSolid);
  bool  hasBulky = traceProbe(RT_INSTANCE_VISIBILITY_BULKY_BIT, ray, tBulky, frontBulky);

  vec4 hit = vec4(0.0, 0.0, 0.0, AIRCRAFT_PROBE_MISS);

  if(hasSolid && !frontSolid)
  {
    // Behind a solid surface along this direction. A bulky contact further
    // along would be on the far side of that wall, and pushing away from it
    // would drive the craft deeper.
    hit = vec4(pc.originWS + direction * tSolid, AIRCRAFT_PROBE_INSIDE_SOLID);
  }
  else if(hasBulky && frontBulky)
  {
    // A genuine obstacle surface. It is solid only when the solid query hit the
    // same surface: a canopy in front of the ground is a plain contact, which
    // the host's buried test must not take for solid geometry.
    const bool bulkyIsSolid = hasSolid && frontSolid && tSolid <= tBulky + 0.01;
    hit = vec4(pc.originWS + direction * tBulky, bulkyIsSolid ? AIRCRAFT_PROBE_CONTACT_SOLID : AIRCRAFT_PROBE_CONTACT);
  }
  else if(hasSolid && frontSolid)
  {
    // Bulky came back a back face (a leaf card seen from behind) but solid is a
    // clean front face -- the terrain under the canopy.
    hit = vec4(pc.originWS + direction * tSolid, AIRCRAFT_PROBE_CONTACT_SOLID);
  }

  addrStoreAt<vec4>(pc.readbackAddress, TERRAIN_SHADER_OUTPUT_AIRCRAFT_PROBE_HITS_OFFSET + rayIndex * 16u, hit);

  // One lane stamps the pose the bundle belongs to. Written without a barrier:
  // the host reads this buffer a frame later, long after the dispatch retired,
  // so intra-dispatch ordering between lanes is not observable.
  if(rayIndex == 0u)
  {
    addrStoreAt<vec3>(pc.readbackAddress, TERRAIN_SHADER_OUTPUT_AIRCRAFT_PROBE_ORIGIN_WS_OFFSET, pc.originWS);
    addrStoreAt<uint32_t>(pc.readbackAddress, TERRAIN_SHADER_OUTPUT_AIRCRAFT_PROBE_VALID_OFFSET, 1u);
  }
}
