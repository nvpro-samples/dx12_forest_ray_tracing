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

/*
*
* Instance-mask bit allocation for the 8-bit instance mask used by
* TraceRay() / RayQuery.
*
*   bit 0  (0x01) — the only bit emissive light spheres set
*                   (light_geometry_write_instances.comp.hlsl). Other geometry
*                   sets it too, but also bits 3..6, so shadow rays (0xFE) skip
*                   the lights and nothing else: lights do not occlude themselves.
*   bit 1  (0x02) — RT_INSTANCE_VISIBILITY_SOLID_BIT: geometry the player can
*                   stand on, climb and be blocked by. Terrain and NON-foliage
*                   scattered objects set it; forest plants, scattered objects
*                   flagged SCATTERED_MODEL_FLAG_FOLIAGE and aircraft clear it,
*                   so the player walks through grass and leaf cards instead of
*                   standing on them, and a craft flying overhead does not
*                   become the ground. Read by
*                   shaders/scene/player_probe.comp.hlsl and by the solid
*                   query of shaders/scene/aircraft_probe.comp.hlsl.
*   bit 2  (0x04) — RT_INSTANCE_VISIBILITY_BULKY_BIT: geometry an AIRCRAFT
*                   must not fly into. A strict superset of the solid set:
*                   everything solid plus forest plants, whose trunks and
*                   canopy are not something the player should stand on but
*                   are very much something an aircraft should not enter.
*                   Cleared by ground cover (grass, foliage-flagged scattered
*                   objects), so a craft can still touch down in a meadow, and
*                   by aircraft themselves, so a probe does not report the very
*                   hull it is cast from. Read only by
*                   shaders/scene/aircraft_probe.comp.hlsl.
*   bits 3..6     — a single "default geometry" bucket. Foliage / terrain /
*                   aircraft / scattered objects all set these, so clearing
*                   bits 1 and 2 changes nothing about what primary or shadow
*                   rays see: those use 0xFF / 0xFE and still match on bits 3..6.
*   bit 7  (0x80) — RT_INSTANCE_VISIBILITY_SELECTED_BIT: tags the user-
*                   selected plant or instance for "isolation" debug views.
*                   When this bit is set on a single instance, the rgen uses
*                   cull mask 0x80 so all other geometry except the terrain
*                   (mask 0xFF) is culled.
*
* IMPORTANT: when adding a new geometry kind, allocate a dedicated bit here
* and update every *_write_instances shader that writes the matching
* TlasInstanceDesc / PtlasWriteInstance record (rtas_shaderio.h), otherwise
* rays will silently skip or over-include the new kind. The instance mask is
* ANDed with the cull mask passed to TraceRay, so a 0 bit on either side
* disables the intersection.
*
* Requires the FrameInfo alias `FRAME_INFO` (see raytrace_common.h).
*/
#ifndef RAYTRACE_CULL_MASK_H
#define RAYTRACE_CULL_MASK_H

#define RT_INSTANCE_VISIBILITY_SELECTED_BIT 0x80u

// Cull masks used when no plant / instance is isolated: primary and GI rays
// see everything, shadow rays exclude bit 0 (the light spheres) so lights do
// not shadow. rtCullMaskPrimary() / rtCullMaskShadow() below return these.
#define RT_CULL_MASK_PRIMARY_DEFAULT 0xFFu
#define RT_CULL_MASK_SHADOW_DEFAULT 0xFEu

// Solid-geometry bit, see the bit table above. Cleared for anything the player
// should pass through; the player probe traces with it as its cull mask so it
// sees only what it can stand on.
#define RT_INSTANCE_VISIBILITY_SOLID_BIT 0x02u

// Aircraft-obstacle bit, see the bit table above. Set by everything solid AND
// by forest plants; the aircraft clearance probe traces with it as its cull
// mask. The two bits are independent on purpose -- "the player can stand on it"
// and "an aircraft must not fly into it" are different questions, and a tree is
// the case where they disagree.
#define RT_INSTANCE_VISIBILITY_BULKY_BIT 0x04u

// Every bucket bit plus the solid and bulky bits: the mask of non-foliage
// scattered objects and the base of the masks below.
#define RT_INSTANCE_MASK_DEFAULT 0x7Fu

// Light proxy spheres: bit 0 only, so primary rays see them and shadow rays,
// which mask bit 0 out, do not.
#define RT_INSTANCE_MASK_LIGHT 0x01u

// Ground cover -- grass, leaf-card scatter. Nothing collides with it at all.
#define RT_INSTANCE_MASK_GROUND_COVER                                                                                  \
  (RT_INSTANCE_MASK_DEFAULT & ~(RT_INSTANCE_VISIBILITY_SOLID_BIT | RT_INSTANCE_VISIBILITY_BULKY_BIT))

// An aircraft hull: invisible to both probes. Solid is cleared so an aircraft
// passing overhead does not become the ground under the player's feet; bulky is
// cleared so the clearance probe, whose rays start inside the hull, does not
// report its own model as an obstacle in every direction at once.
#define RT_INSTANCE_MASK_AIRCRAFT                                                                                      \
  (RT_INSTANCE_MASK_DEFAULT & ~(RT_INSTANCE_VISIBILITY_SOLID_BIT | RT_INSTANCE_VISIBILITY_BULKY_BIT))

// The *_write_instances compute shaders need the bit allocation above but have
// no FrameInfo, so they define RT_CULL_MASK_DEFINES_ONLY before including this
// and get the constants without the two accessors below.
#ifndef RT_CULL_MASK_DEFINES_ONLY

// Cull mask for primary / GI rays. Returns RT_CULL_MASK_PRIMARY_DEFAULT
// (everything visible) unless the user has selected a single plant/instance,
// in which case only the selected geometry's bit 7 is kept.
uint32_t rtCullMaskPrimary()
{
  if(FRAME_INFO.selectedPlantFilter != 0u && FRAME_INFO.selectedPlantIndex != ~0u)
    return RT_INSTANCE_VISIBILITY_SELECTED_BIT;
  if(FRAME_INFO.selectedInstanceFilter != 0u && FRAME_INFO.selectedInstanceIndex != ~0u)
    return RT_INSTANCE_VISIBILITY_SELECTED_BIT;
  return RT_CULL_MASK_PRIMARY_DEFAULT;
}

// Cull mask for shadow rays. Same isolation logic as primary, but the default
// excludes bit 0 (light spheres) — lights must not shadow.
uint32_t rtCullMaskShadow()
{
  if(FRAME_INFO.selectedPlantFilter != 0u && FRAME_INFO.selectedPlantIndex != ~0u)
    return RT_INSTANCE_VISIBILITY_SELECTED_BIT;
  if(FRAME_INFO.selectedInstanceFilter != 0u && FRAME_INFO.selectedInstanceIndex != ~0u)
    return RT_INSTANCE_VISIBILITY_SELECTED_BIT;
  return RT_CULL_MASK_SHADOW_DEFAULT;
}

#endif  // RT_CULL_MASK_DEFINES_ONLY

#endif  // RAYTRACE_CULL_MASK_H
