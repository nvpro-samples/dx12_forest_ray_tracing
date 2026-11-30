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

// forest_5: allocate plants from free list
// ========================================
//
// For each (plant, node) entry in the bucket-keyed alloc
// request list produced by forest_2 / forest_3, claim a free item slot
// from the ring buffer and bind the (plantIndex, nodeIndex) pair to
// it. The bucket index for the dispatch is passed in shaderIO.passId
// (host runs one dispatch per bucket, with allocKernelGroupCount
// grown by forest_2 / forest_3 in requestPlantAllocation).
//
// Dispatch shape: 1D, workgroupSize = 96. Total threads per bucket =
// allocBucketInfo[bucket].currentAllocRequestCount * slotSize, where
// slotSize is the bucket's allocated nodes-per-plant capacity.
//
// Reads:  allocBucketInfo[bucket].allocRequests, plantStates, plants,
//         uniquePlants (to get nodeCount), itemsList[i].instanceIndex
//         (the PTLAS/TLAS instance index the slot owns, fixed at init).
// Writes: itemsList[i] (plantIndex, nodeIndexInPlant, flags=ACTIVE),
//         freeItemsBegin (the freeItemIndexList consumer index), freeItemsCount,
//         canceledAllocations and the plant's allocation-incomplete bit on
//         overflow, perInstanceIndexMetadata
//         (packedPixelCounters reset to PIXEL_COUNTER_REMOVAL,
//         instanceForestPlantIndex_updated tagged with the high "updated"
//         bit so downstream renderers know to reset history).
// Consumed by: forest_6_write_instances and the renderer's per-instance
// metadata readers.
//
// Pipeline order: see forest_1_cleanup_partitions.comp.hlsl.

#define FOREST_IMPLEMENTATION
#include "forest/forest_shaderio.h"

COMPUTE_ENTRY(main, FOREST_WORKGROUP_SIZE, 1, 1)
{
  // One thread per (request, node slot) pair.
  uint32_t requestThreadIndex = gl_GlobalInvocationID.x;

  uint32_t bucketIndex  = shaderIO.passId;
  uint32_t bucketOffset = allocBucketInfoOffset(bucketIndex);
  uint32_t slotSize     = getAllocBucketSlotSize(bucketIndex);

  // The request count keeps rising past the list capacity when forest_2/forest_3
  // cancel requests, so clamp before turning it into a read range.
  uint32_t requestCount = min(SHADER_OUTPUT_LOAD(uint32_t, bucketOffset + ALLOC_BUCKET_INFO_REQUEST_COUNT_OFFSET),
                              GET_PARAMS().maxAllocRequestsPerBucket);

  if(uint64_t(requestThreadIndex) >= uint64_t(requestCount) * uint64_t(slotSize))
  {
    return;
  }

  uint32_t nodeIndexInPlant = requestThreadIndex % slotSize;
  uint32_t plantIndexInList = requestThreadIndex / slotSize;
  uint64_t allocRequests    = SHADER_OUTPUT_LOAD(uint64_t, bucketOffset + ALLOC_BUCKET_INFO_ALLOC_REQUESTS_OFFSET);
  uint32_t plantIndex       = SHIO_LOAD(U32Buffer, allocRequests, plantIndexInList);

  uint32_t plantState = SHIO_LOAD(U32Buffer, GET_PARAMS().plantStates, plantIndex);
  uint32_t lod        = getPlantCurrentRenderLod(plantState);

  if(lod != RENDER_LOD_GROUP && lod >= RENDER_PLANT_LOD_COUNT)
  {
    // No item is allocated yet; pass 5 reports its request-thread index instead.
    recordInvalidPlantLod(5, requestThreadIndex, plantIndex, PTLAS_ITEM_FLAG_NONE, plantState, lod);
    return;
  }

  uint32_t nodeCount = 1;
  if(lod != RENDER_LOD_GROUP)
  {
    Plant plant = SHIO_LOAD(PlantBuffer, GET_PARAMS().plants, plantIndex);

    nodeCount = getUniquePlantLod(getPlantUniqueIndex(plant), lod).nodeCount;
  }

  if(nodeIndexInPlant >= nodeCount)
  {
    return;
  }

  int32_t remainingFreeItems = addrAtomicAdd(SHADER_OUTPUT_ADDR, FOREST_OUTPUT_FREE_ITEMS_COUNT_OFFSET, int(-1));

  // If we overflowed our budget, put the counter back and bail out. The plant
  // may now hold only some of its nodes, so flag it for a full re-request.
  if(remainingFreeItems <= 0)
  {
    addrAtomicAdd(SHADER_OUTPUT_ADDR, FOREST_OUTPUT_FREE_ITEMS_COUNT_OFFSET, 1u);
    addrAtomicAdd(SHADER_OUTPUT_ADDR, FOREST_OUTPUT_CANCELED_ALLOCATIONS_OFFSET, 1u);
    addrAtomicOr(GET_PARAMS().plantStates, U32_BYTE_OFFSET(plantIndex), PLANT_STATE_ALLOCATION_INCOMPLETE_BIT);
    return;
  }

  // Otherwise take an entry from the free list and put the instance info
  uint32_t freeIndexSlot = addrAtomicAdd(SHADER_OUTPUT_ADDR, FOREST_OUTPUT_FREE_ITEMS_BEGIN_OFFSET, 1u) % GET_PARAMS().itemsListsCount;
  uint64_t freeItemIndexList = SHADER_OUTPUT_LOAD(uint64_t, FOREST_OUTPUT_FREE_ITEM_INDEX_LIST_OFFSET);
  uint32_t itemIndex         = SHIO_LOAD(U32Buffer, freeItemIndexList, freeIndexSlot);

  uint64_t  itemsList = SHADER_OUTPUT_LOAD(uint64_t, FOREST_OUTPUT_ITEMS_LIST_OFFSET);
  PtlasItem item      = SHIO_LOAD(PtlasItemBuffer, itemsList, itemIndex);

  item.plantIndex       = plantIndex;
  item.nodeIndexInPlant = nodeIndexInPlant;
  item.flags            = PTLAS_ITEM_FLAG_ACTIVE;
  SHIO_STORE(PtlasItemBuffer, itemsList, itemIndex, item);

  uint32_t itemInstanceIndex = item.instanceIndex;

  Scene                    scene = GET_SCENE();
  PerInstanceIndexMetadata allocMeta = SHIO_LOAD(PerInstanceIndexMetadataBuffer, scene.perInstanceIndexMetadata, itemInstanceIndex);
  allocMeta.packedPixelCounters              = PIXEL_COUNTER_REMOVAL;
  allocMeta.instanceForestPlantIndex_updated = plantIndex | 0x80000000;
  SHIO_STORE(PerInstanceIndexMetadataBuffer, scene.perInstanceIndexMetadata, itemInstanceIndex, allocMeta);
}
