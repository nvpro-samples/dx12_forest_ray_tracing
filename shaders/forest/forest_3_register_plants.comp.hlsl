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

// forest_3: register plants (per-plant LOD selection + alloc requests)
// ====================================================================
//
// The "core" of the per-frame plant update. Iterates over
// every plant in every group affected by a forest_2 group op; for each
// plant:
//
//   1. picks a LOD from the plant's projected screen footprint (camera
//      distance divided by the plant's world-space size, see
//      forest_shaderio.h), with optional frustum-based demotion,
//   2. applies wind / visibility / freeze / min-max LOD overrides,
//   3. updates the per-zone instance counter (used by the partition
//      sub-passes 3_z1..3_z3),
//   4. on LOD change: increments the new bucket's alloc request count
//      and the allocate-items kernel's group count, and writes the
//      plant index into the bucket's request list.
//
// Also applies the per-group baked stampMap delta as XOR when a
// group enters or leaves HEIGHTMAP state (XOR is self-inverse, so the
// same delta cleanly undoes the enter on exit).
//
// Dispatch shape: 1D, 256 threads/group, one workgroup per group op; each
// workgroup co-operatively iterates the plants in its group with stride
// gl_WorkGroupSize.x.
//
// Reads:  groupOps, groups, plants, uniquePlants, plantStates, lodSpecs,
//         wind/scene buffers, perInstanceIndexMetadata pixel counters.
// Writes: plantStates (LOD, blend factor, render-mode-updated flag),
//         instanceZoneCounters, stampMap (XOR delta), readback
//         lodInfo + allocBucketInfo (alloc requests + kernel group counts).
// Consumed by: forest_3_z1..z3 (partition occupancy + finalize), then
// forest_4..6.
//
// Pipeline order: see forest_1_cleanup_partitions.comp.hlsl.

#define FOREST_IMPLEMENTATION
#include "forest/forest_shaderio.h"

#define REGISTER_PLANTS_WORKGROUP_SIZE 256

COMPUTE_ENTRY(main, REGISTER_PLANTS_WORKGROUP_SIZE, 1, 1)
{
  uint32_t groupOpIndex = gl_WorkGroupID.x;
  uint32_t numGroupOps  = SHIO_LOAD(U32Buffer, GET_PARAMS().groupOpCountAddress, 0);

  if(groupOpIndex >= numGroupOps)
    return;

  uint32_t op         = SHIO_LOAD(U32Buffer, GET_PARAMS().groupOps, groupOpIndex);
  uint32_t groupIndex = op & 0xFFFF;
  uint32_t newState   = op >> 16;

  Group g = SHIO_LOAD(GroupBuffer, GET_PARAMS().groups, groupIndex);
  if(g.numPlants == 0)
    return;

  bool isExitingHeightmap = (newState & GROUP_OP_FLAG_EXITING_HEIGHTMAP) != 0;
  bool isGrouped          = ((newState & 3) == GROUP_STATE_GEOMETRY);
  // XOR the delta both when entering and exiting heightmap mode.
  // XOR is self-inverse, so applying the same delta on exit undoes the enter.
  bool isHeightMap = (newState == GROUP_STATE_HEIGHTMAP || isExitingHeightmap);

  // Apply (or remove) this group's baked stampMap delta.
  // Guard against null buffer address (bake() not called)
  if(isHeightMap && GET_PARAMS().groupHeightMaps != 0)
  {
    GroupHeightMap groupHeightMap = SHIO_LOAD(GroupHeightMapBuffer, GET_PARAMS().groupHeightMaps, groupIndex);
    uint32_t       w              = groupHeightMap.x1 - groupHeightMap.x0;
    uint32_t       textureSize    = GET_PARAMS().textureSize;
    for(uint32_t i = gl_LocalInvocationID.x; i < groupHeightMap.count; i += gl_WorkGroupSize.x)
    {
      uint32_t x = i % w;
      uint32_t z = i / w;

      uint32_t globalHeightMapOffset = (groupHeightMap.x0 + x) + (groupHeightMap.z0 + z) * textureSize;
      uint32_t localHeightMapOffset  = groupHeightMap.offset + i;

      uint32_t materialIdDelta = SHIO_LOAD(U32Buffer, GET_PARAMS().groupStampDeltas, localHeightMapOffset);

      addrAtomicXor(GET_PARAMS().stampMap, U32_BYTE_OFFSET(globalHeightMapOffset), materialIdDelta);
    }
  }

  Scene      scene  = GET_SCENE();
  const vec3 eyePos = GET_PARAMS().eyePosition;
  for(uint32_t plantIndexInGroup = gl_LocalInvocationID.x; plantIndexInGroup < g.numPlants;
      plantIndexInGroup += gl_WorkGroupSize.x)
  {
    uint32_t plantIndex = g.firstPlant + plantIndexInGroup;
    uint32_t plantState = SHIO_LOAD(U32Buffer, GET_PARAMS().plantStates, plantIndex);

    uint32_t currentRenderLod = getPlantCurrentRenderLod(plantState);

    if(GET_PARAMS().resetPtlas != 0)
    {
      removeTree(plantIndex, currentRenderLod);
      continue;
    }

    // Loaded once per plant: the record is immutable during this pass, and
    // every branch below that reaches the alloc request reads it.
    Plant          plant            = SHIO_LOAD(PlantBuffer, GET_PARAMS().plants, plantIndex);
    const uint32_t uniquePlantIndex = getPlantUniqueIndex(plant);
#define UNIQUE_PLANT SHIO_LOAD(UniquePlantBuffer, GET_PARAMS().uniquePlants, uniquePlantIndex)
#define UNIQUE_PLANT_LOD(_lod) getUniquePlantLod(uniquePlantIndex, _lod)

    uint32_t selectedLod    = RENDER_LOD_NONE;
    float    lodBlendFactor = 1.0f;
    bool     fadeAnimation  = true;

    if(newState == GROUP_STATE_HEIGHTMAP)
    {
      selectedLod = RENDER_LOD_NONE;
    }
    else if(isGrouped)
    {
      if(plantIndexInGroup == 0)
      {
        // The leader of the group is already handled in the group update phase.
        continue;
      }
      else
      {
        selectedLod = RENDER_LOD_NONE;
      }
    }
    else
    {
      vec3 aabbMin = getPlantAabbMin(plant, plantIndex);
      vec3 aabbMax = getPlantAabbMax(plant, plantIndex);

      float scale               = length(aabbMax - aabbMin);
      float distanceScaleFactor = 1.f / (scale * GET_PARAMS().lodSwitchDistanceFactor);
      float eyeToAabb           = distanceToAABB(eyePos, aabbMin, aabbMax);
      float distance            = eyeToAabb * distanceScaleFactor;
      selectedLod               = 0;
      float startDistance       = 0;
      float endDistance         = UNIQUE_PLANT_LOD(0).endDistance;

      // LODs are generated for the default wind influence (getDefaultWindInfluence);
      // stronger wind results in visual artifacts.
      // Adjusting down the distance for wind speeds above the maximum lowers the LOD level and reduces motion artifacts.
      // Plant grouping decisions do not take wind speed into account.
      if(GET_PARAMS().windMode == WIND_MODE_SIMULATION)
      {
        vec2  windWorld            = computeWindSpeedAtRoot(plantIndex);
        float windMagnitude        = length(windWorld);
        float windInfluence        = getWindInfluence(windMagnitude);
        float defaultWindInfluence = getDefaultWindInfluence();

        distance *= defaultWindInfluence / max(defaultWindInfluence, windInfluence);
      }

      while(selectedLod < RENDER_PLANT_LOD_COUNT - 1 && distance > endDistance)
      {
        selectedLod++;
        startDistance = endDistance;
        endDistance   = UNIQUE_PLANT_LOD(selectedLod).endDistance;
      }

      // Only do the frustum check if it would change the LOD decision
      float outOfFrustumDistance = distance * GET_PARAMS().outOfFrustumDistanceMultiplier;
      if(selectedLod < RENDER_PLANT_LOD_COUNT - 1 && outOfFrustumDistance > endDistance)
      {
        if(!intersectsFrustum(eyePos, GET_PARAMS().viewProjection, aabbMin, aabbMax))
        {
          distance = outOfFrustumDistance;
          do
          {
            selectedLod++;
            startDistance = endDistance;
            endDistance   = UNIQUE_PLANT_LOD(selectedLod).endDistance;
          } while(selectedLod < RENDER_PLANT_LOD_COUNT - 1 && distance > endDistance);
        }
      }

      // animation cutoff.
      float animationEndDistance =
          min((GET_PARAMS().animationStopDistance * distanceScaleFactor), UNIQUE_PLANT.animationEndDistance);
      // fade the animation when the next lod cutoff is beyond the animation cutoff
      fadeAnimation = (animationEndDistance < endDistance);
      // when animation fading is enabled, the lod blend is used for smooth fade out
      float clampedEndDistance = min(animationEndDistance, endDistance);
      lodBlendFactor = (clampedEndDistance <= startDistance) ? 1.f :  // disable animation
                           clamp((distance - startDistance) / (clampedEndDistance - startDistance), 0.f, 1.f);  // smooth fadeout

      // Visibility-based demotion only applies to single-node LODs: the pixel
      // counter is per instance, and a multi-node plant has no plant-level
      // counter to test.
      if(currentRenderLod < RENDER_PLANT_LOD_COUNT && UNIQUE_PLANT_LOD(currentRenderLod).nodeCount == 1
         && GET_PARAMS().useVisibilityBasedUpdate != 0)
      {
        uint32_t instanceIndex  = getPlantSingleInstanceIndex(plant);
        uint32_t screenCoverage = getPixelCounterCurrent(
            SHIO_LOAD(PerInstanceIndexMetadataBuffer, scene.perInstanceIndexMetadata, instanceIndex).packedPixelCounters);

        uint32_t threshold = getLodSpec(selectedLod).minimalScreenCoverage;
        if(screenCoverage < threshold && selectedLod < RENDER_PLANT_LOD_COUNT - 1)
        {
          // disable animation
          fadeAnimation  = true;
          lodBlendFactor = 1.f;

          // reduce the LOD
          selectedLod++;
          // the current LOD is already 1 instance. reducing the lod further unnecessarily increases instance writes.
          if(selectedLod >= currentRenderLod)
            selectedLod = currentRenderLod;
        }
      }

      // Wind-based LOD adjustment: in strong wind (aircraft downwash, etc.)
      // pull the LOD towards finer detail so the plants actually look like
      // they're moving. We use the slowly-decaying peak magnitude rather
      // than the instantaneous wind speed to avoid LOD popping when gusts
      // briefly cancel out.
      if(GET_PARAMS().windLodInfluence > 0.0 && selectedLod > 0)
      {
        float windMagnitude = computeWindLodMagnitudeAtRoot(plantIndex);

        float lodReduction = windMagnitude * GET_PARAMS().windLodInfluence;
        lodReduction       = min(lodReduction, GET_PARAMS().windLodMaxReduction);

        int32_t newLod = int32_t(selectedLod) - int32_t(lodReduction);
        selectedLod    = uint32_t(max(newLod, 0));
      }
    }

    // plantState is written back below; the shared helpers (removeTree,
    // requestPlantAllocation) do their own read-modify-write of the same word
    // and only ever run after the store.
    setPlantPreviousRenderLod(plantState, currentRenderLod);

    if(selectedLod >= RENDER_LOD_COUNT)
    {
      SHIO_STORE(U32Buffer, GET_PARAMS().plantStates, plantIndex, plantState);
      removeTree(plantIndex, currentRenderLod);
      continue;
    }

    if(GET_PARAMS().freezeLod != 0)
    {
      selectedLod = currentRenderLod;
    }

    if(selectedLod == RENDER_LOD_NONE || ((getLodSpec(selectedLod).flags & LOD_FLAG_ENABLED) == 0u))
    {
      SHIO_STORE(U32Buffer, GET_PARAMS().plantStates, plantIndex, plantState);
      removeTree(plantIndex, currentRenderLod);
      continue;
    }

    if(GET_PARAMS().minLodOverride != ~0u)
    {
      selectedLod = max(GET_PARAMS().minLodOverride, selectedLod);
    }

    if(GET_PARAMS().maxLodOverride != ~0u)
    {
      selectedLod = min(GET_PARAMS().maxLodOverride, selectedLod);
    }

    // freezeLod can keep a group proxy LOD on a plant of an individual group;
    // it has no per-plant LOD to index, so it keeps its current items.
    if(selectedLod >= RENDER_PLANT_LOD_COUNT)
    {
      SHIO_STORE(U32Buffer, GET_PARAMS().plantStates, plantIndex, plantState);
      continue;
    }

    if(GET_PARAMS().freezeLod == 0)
    {
      setFadeAnimation(plantState, fadeAnimation);
      // Always set the LOD blend factor.
      setPlantLodBlendFactor(plantState, uint32_t(lodBlendFactor * 255.0));
    }
    SHIO_STORE(U32Buffer, GET_PARAMS().plantStates, plantIndex, plantState);

    vec3     pos       = getWorldspacePlantPosition(plant, plantIndex);
    uint32_t zoneIndex = getLeafZoneIndex(scene.sceneSize, pos);
    addrAtomicAdd(scene.instanceZoneCounters, U32_BYTE_OFFSET(zoneIndex), UNIQUE_PLANT_LOD(selectedLod).nodeCount);

    // Nothing to do when already in the target state with every node allocated.
    if(currentRenderLod != selectedLod || getPlantAllocationIncomplete(plantState))
    {
      // A dropped request (list full) leaves the plant at its old LOD; see
      // requestPlantAllocation for why nothing may be touched before the slot
      // is reserved.
      if(!requestPlantAllocation(plantIndex, currentRenderLod, selectedLod, UNIQUE_PLANT_LOD(selectedLod).nodeCount))
      {
        continue;
      }
    }
  }
}

#undef UNIQUE_PLANT
#undef UNIQUE_PLANT_LOD
