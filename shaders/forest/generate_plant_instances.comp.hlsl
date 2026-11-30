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

// generate_plant_instances: build a single-group TLAS for offline baking
// ======================================================================
//
// One-shot helper used by the heightmap baking pipeline (NOT part of
// the per-frame forest_1..6 chain). Builds a small private TLAS for one
// group: each plant uses the lowest-LOD single-node BLAS. The result is
// consumed by shaders/terrain/bake_heightmap_delta.comp.hlsl, which
// ray-traces into this TLAS to bake group heightmap deltas.
//
// Dispatch shape: 1D, workgroupSize = 96, one thread per plant in the
// group. Each plant gets one TLAS slot. A plant whose last LOD is a single
// node references that BLAS, with mask 0x01 (the mask the bake rays trace)
// only when its asset can stamp (UNIQUE_PLANT_FLAG_STAMPS, see
// BAKE_ONLY_STAMPABLE_PLANTS) and mask 0 otherwise; a multi-node last LOD
// gets an inactive instance (mask 0, null BLAS). Dense groups are dispatched
// in batches of 256K plants within the group's one submission;
// ShaderParameters.offsetX supplies the first instance of each batch.
//
// Reads:  groups[groupIndex], plants, uniquePlants, plantNodes, the terrain
//         height map (plant transforms).
// Writes: writeInstances (filled with TlasInstanceDesc entries, ready for
//         the TLAS build). BLAS addresses are GPU virtual addresses copied
//         verbatim from the plant node table.

// Global-root-signature baker dispatch, sharing the configuration of its sibling kernels.
// The terrain height map is reached through the heap slots in ShaderIO via
// getPlantTransform.
#define FOREST_IMPLEMENTATION
#include "forest/forest_shaderio.h"

// Restrict the stamp bake's TLAS to assets that can actually be replaced by a
// stamp. 0 puts every plant back in it. See the use site in main().
#define BAKE_ONLY_STAMPABLE_PLANTS 1

COMPUTE_ENTRY(main, FOREST_WORKGROUP_SIZE, 1, 1)
{
  Group g = SHIO_LOAD(GroupBuffer, GET_PARAMS().groups, GET_PARAMS().groupIndex);

  // offsetX lets the host split very dense groups into dispatch batches.
  // The global output index remains relative to the complete group/TLAS.
  uint32_t plantIndexInGroup = uint32_t(GET_PARAMS().offsetX) + gl_GlobalInvocationID.x;
  if(plantIndexInGroup >= g.numPlants)
    return;

  uint32_t plantIndex = g.firstPlant + plantIndexInGroup;

  Plant plant = SHIO_LOAD(PlantBuffer, GET_PARAMS().plants, plantIndex);

  uint32_t       uniquePlantIndex = getPlantUniqueIndex(plant);
  const uint32_t selectedLod      = RENDER_PLANT_LOD_COUNT - 1;
  PlantLod       lod              = getUniquePlantLod(uniquePlantIndex, selectedLod);
  uint32_t       nodeCount        = lod.nodeCount;
  uint32_t       nodeIndex        = lod.rootNodeIndex;

  // Mask 0x01 is what bake_heightmap_delta's vertical rays trace against, so
  // only assets that can actually stamp carry it; see UNIQUE_PLANT_FLAG_STAMPS
  // for why a tree in this TLAS would mound the terrain to canopy height.
#if BAKE_ONLY_STAMPABLE_PLANTS
  bool canStamp = (SHIO_LOAD(UniquePlantBuffer, GET_PARAMS().uniquePlants, uniquePlantIndex).flags & UNIQUE_PLANT_FLAG_STAMPS) != 0u;
#else
  bool canStamp = true;
#endif

  uint32_t mask  = (nodeCount == 1 && canStamp) ? 0x01 : 0x00;
  uint32_t flags = 0;

  uint32_t uniqueInstanceIndex   = 0;
  uint64_t accelerationStructure = uint64_t(0);
  if(nodeCount == 1)
  {
    PlantNode node        = SHIO_LOAD(PlantNodeBuffer, GET_PARAMS().plantNodes, nodeIndex);
    uniqueInstanceIndex   = node.uniqueInstanceIndex;
    accelerationStructure = node.accelerationStructure;
  }

  TlasInstanceDesc instanceData =
      makeTlasInstanceDesc(getPlantTransform(plant, plantIndex), uniqueInstanceIndex, mask, 0, flags, accelerationStructure);

  uint32_t instanceIndex = plantIndexInGroup;
  SHIO_STORE(TlasInstanceDescBuffer, GET_PARAMS().writeInstances, instanceIndex, instanceData);
}
