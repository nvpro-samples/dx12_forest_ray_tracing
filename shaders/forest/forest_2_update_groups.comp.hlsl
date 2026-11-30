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

// forest_2: per-group state update
// ================================
//
// For each spatial group of plants, picks one of three group
// states based on camera distance + frustum:
//
//   GROUP_STATE_INDIVIDUAL   each plant in the group is rendered as its
//                            own LOD'd instance (the common case),
//   GROUP_STATE_GEOMETRY     the whole group collapses to a single
//                            pre-baked merged geometry (RENDER_LOD_GROUP),
//   GROUP_STATE_HEIGHTMAP    the group is rendered as a baked terrain
//                            stamp (no per-plant geometry).
//
// Ops are recorded into groupOps (groupIndex packed in the low 16 bits,
// newState | optional GROUP_OP_FLAG_EXITING_HEIGHTMAP in the high 16 bits)
// for forest_3 to consume: every INDIVIDUAL group gets one every frame
// (forest_3 re-selects its plants' LODs), other groups on a state change,
// and steady GEOMETRY groups also on a PTLAS reset frame. When a group switches into
// GEOMETRY, this pass also issues the alloc request for the group's
// representative plant entry.
//
// Dispatch shape: 1D, workgroupSize = 96, one thread per active group.
//
// Reads:  ShaderParameters (groups, eyePosition, viewProjection, lodSpecs,
//         lod overrides, freezeLod), plant states.
// Writes: groupStates, groupOps + the group-op count, plantStates (of the
//         group plant, every frame its group renders as GEOMETRY), the zone
//         counter of each group proxy (atomic add), readback counters
//         (numGroupsActiveAsGeometry/Heightmap, lodInfo.usedSlots,
//         allocBucketInfo for the group plant).
// Consumed by: forest_3_register_plants and the partition / alloc
// passes that follow.
//
// For the full pipeline order (forest_1 .. forest_6) see the header in
// forest_1_cleanup_partitions.comp.hlsl.

#define FOREST_IMPLEMENTATION
#include "forest/forest_shaderio.h"

// Let a group with no baked merged proxy start stamping at startDistance rather
// than at the stamp map's own resolution floor. See the use site in main().
#define STAMP_ALLOW_EARLY_WITHOUT_PROXY 1

COMPUTE_ENTRY(main, FOREST_WORKGROUP_SIZE, 1, 1)
{
  uint32_t groupIndex = gl_GlobalInvocationID.x;
  if(groupIndex >= GET_PARAMS().activeGroups)
    return;

  Group group = SHIO_LOAD(GroupBuffer, GET_PARAMS().groups, groupIndex);

  if(group.numPlants == 0)
    return;

  uint32_t oldState = SHIO_LOAD(U32Buffer, GET_PARAMS().groupStates, groupIndex);

  bool useGroup = false;
  bool useStamp = false;

  // maxLodOverride deliberately does not take part in this decision. It caps the
  // per-plant LOD in forest_3; if it also vetoed the group and heightmap
  // representations, every group on the map would become individual plants in a
  // single frame, orders of magnitude past the instance budget sized at load
  // time from per-LOD annulus areas. The minLodOverride case below is safe
  // because forcing groups on only ever reduces the instance count; the UI and
  // the config clamp the override to the plant LODs, so it is defensive.
  if(GET_PARAMS().minLodOverride != ~0u && GET_PARAMS().minLodOverride >= RENDER_LOD_GROUP)
  {
    useGroup = true;
  }
  else
  {
    vec3  eyePos   = GET_PARAMS().eyePosition;
    float distance = distanceToAABB(eyePos, group.aabbMin, group.aabbMax) / (GET_PARAMS().lodSwitchDistanceFactor);

    // Only use groups if there's baked group geometry.
    useGroup = (group.nodeIndex != ~0u) && (distance > group.startDistance);
    useStamp = (distance > group.endDistance);

    // A group with no baked merged proxy has nothing to show between the end of
    // its per-plant LOD chain and endDistance, so it stamps from startDistance
    // instead of popping to nothing. That magnifies the stamp map well past the
    // texel density endDistance encodes and reads as soft bright/dark patches;
    // more texels would multiply the memory of the group deltas.
    // STAMP_ALLOW_EARLY_WITHOUT_PROXY 0 keeps the coarsest individual LOD out to
    // endDistance instead, paying PTLAS instances over that annulus rather than
    // memory.
    if(group.nodeIndex == ~0u)
#if STAMP_ALLOW_EARLY_WITHOUT_PROXY
      useStamp = (distance > min(group.startDistance, group.endDistance));
#else
      useStamp = (distance > group.endDistance);
#endif

    float outOfFrustumDistance = distance * GET_PARAMS().outOfFrustumDistanceMultiplier;

    bool outOfFrustumUseGroups = (group.nodeIndex != ~0u) && (outOfFrustumDistance > group.startDistance);
    bool outOfFrustumUseStamp  = (outOfFrustumDistance > group.endDistance);

    if((group.flags & GROUP_FLAG_DISABLE_HEIGHTMAP) != 0u)
    {
      useStamp             = false;
      outOfFrustumUseStamp = false;
    }

    // Only do the frustum check if it would change the LOD decision
    if((!useStamp && outOfFrustumUseStamp) || (!useGroup && outOfFrustumUseGroups))
    {
      if(!intersectsFrustum(eyePos, GET_PARAMS().viewProjection, group.aabbMin, group.aabbMax))
      {
        useGroup = outOfFrustumUseGroups;
        useStamp = outOfFrustumUseStamp;
      }
    }
  }

  uint32_t newState = useStamp ? GROUP_STATE_HEIGHTMAP : useGroup ? GROUP_STATE_GEOMETRY : GROUP_STATE_INDIVIDUAL;

  if(GET_PARAMS().freezeLod != 0)
    newState = oldState;

  SHIO_STORE(U32Buffer, GET_PARAMS().groupStates, groupIndex, newState);

  // The host zeroes both counters on a PTLAS reset frame, so that frame counts
  // every group's state instead of its transition.
  const bool resetFrame = GET_PARAMS().resetPtlas != 0;
  if(resetFrame)
  {
    if(newState == GROUP_STATE_GEOMETRY)
      addrAtomicAdd(SHADER_OUTPUT_ADDR, FOREST_OUTPUT_GROUPS_ACTIVE_AS_GEOMETRY_OFFSET, 1u);
    if(newState == GROUP_STATE_HEIGHTMAP)
      addrAtomicAdd(SHADER_OUTPUT_ADDR, FOREST_OUTPUT_GROUPS_ACTIVE_AS_HEIGHTMAP_OFFSET, 1u);
  }
  else if(newState != oldState)
  {
    int32_t asGeometry  = 0;
    int32_t asHeightmap = 0;

    if(oldState == GROUP_STATE_GEOMETRY)
      asGeometry = -1;
    if(oldState == GROUP_STATE_HEIGHTMAP)
      asHeightmap = -1;

    if(newState == GROUP_STATE_GEOMETRY)
      asGeometry = +1;
    if(newState == GROUP_STATE_HEIGHTMAP)
      asHeightmap = +1;

    if(asGeometry != 0)
      addrAtomicAdd(SHADER_OUTPUT_ADDR, FOREST_OUTPUT_GROUPS_ACTIVE_AS_GEOMETRY_OFFSET, asGeometry);
    if(asHeightmap != 0)
      addrAtomicAdd(SHADER_OUTPUT_ADDR, FOREST_OUTPUT_GROUPS_ACTIVE_AS_HEIGHTMAP_OFFSET, asHeightmap);
  }

  // A reset frame drops every PTLAS item, so a steady GEOMETRY group needs an op
  // too: forest_3 then returns its proxy to RENDER_LOD_NONE and frees its item,
  // and the next frame requests the proxy again. Steady HEIGHTMAP groups must not
  // get one: forest_3 applies the stamp delta with XOR on every HEIGHTMAP op.
  if(newState != oldState || newState == GROUP_STATE_INDIVIDUAL || (resetFrame && newState == GROUP_STATE_GEOMETRY))
  {
    uint32_t groupOpIndex = addrAtomicAdd(GET_PARAMS().groupOpCountAddress, 0u, 1u);
    // The flag rides on the op only: newState stays a plain state for the
    // GEOMETRY request below, which must also run on the transition frame.
    uint32_t opState = newState;
    if(oldState == GROUP_STATE_HEIGHTMAP && newState != oldState)
      opState |= GROUP_OP_FLAG_EXITING_HEIGHTMAP;
    SHIO_STORE(U32Buffer, GET_PARAMS().groupOps, groupOpIndex, groupIndex | (opState << 16));
  }

  if(newState == GROUP_STATE_GEOMETRY)
  {
    uint32_t plantIndex  = group.firstPlant;
    uint32_t selectedLod = RENDER_LOD_GROUP;

    uint32_t plantState       = SHIO_LOAD(U32Buffer, GET_PARAMS().plantStates, plantIndex);
    uint32_t currentRenderLod = getPlantCurrentRenderLod(plantState);

    // Defensive: a group without baked merged geometry has no node to
    // allocate, and requesting one would read past plantNodes.
    if((getLodSpec(selectedLod).flags & LOD_FLAG_ENABLED) == 0u || group.nodeIndex == ~0u)
    {
      removeTree(plantIndex, currentRenderLod);
      return;
    }

    // No LOD override clamp here: this branch renders the group's merged
    // geometry, which only exists at RENDER_LOD_GROUP. Clamping selectedLod down
    // to maxLodOverride would point the allocator at plant LOD data for
    // group.firstPlant, so a whole group would collapse to its first plant.
    setPlantPreviousRenderLod(plantState, currentRenderLod);
    setPlantLodBlendFactor(plantState, 255u);
    SHIO_STORE(U32Buffer, GET_PARAMS().plantStates, plantIndex, plantState);

    if(currentRenderLod != RENDER_LOD_NONE)
    {
      Scene    scene     = GET_SCENE();
      vec3     pos       = (group.aabbMax + group.aabbMin) / 2.f;
      uint32_t zoneIndex = getLeafZoneIndex(scene.sceneSize, pos);
      addrAtomicAdd(scene.instanceZoneCounters, U32_BYTE_OFFSET(zoneIndex), 1u);
    }

    // If it is already in the target state, nothing to do.
    //
    // On a PTLAS reset frame there is nothing to do either: forest_3 runs right
    // after this pass and unconditionally drives every plant of every group op
    // -- including this proxy at group.firstPlant -- to RENDER_LOD_NONE. An
    // allocation queued here would reach forest_5 as a request for a plant
    // without a renderable LOD, which forest_5 has to discard through
    // recordInvalidPlantLod(). The group is queued on the frame after the
    // reset instead: its state is then stable and this pass finds the proxy at
    // RENDER_LOD_NONE.
    if((currentRenderLod != selectedLod || getPlantAllocationIncomplete(plantState)) && GET_PARAMS().resetPtlas == 0)
    {
      // A dropped request (list full) leaves the proxy at its old LOD; see
      // requestPlantAllocation for why nothing may be touched before the slot
      // is reserved.
      if(!requestPlantAllocation(plantIndex, currentRenderLod, selectedLod, 1))
      {
        return;
      }
    }
  }
}
