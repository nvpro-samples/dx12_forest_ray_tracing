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

// forest_4: cleanup items
// =======================
//
// For every slot in the PTLAS items pool, decide:
//
//   * if the slot is inactive or has no plant -> skip,
//   * if the slot was allocated but never inserted into the PTLAS, reclaim it
//     onto the free-item ring when its plant changed LOD or has an invalid
//     LOD, and skip it otherwise,
//   * if the per-instance INSTANCE_FLAG_TRANSFORM_CHANGED bit is set,
//     refresh the cached `previousTransform` (read from the regular
//     TLAS instance descriptor or the PTLAS write buffer depending on
//     useRegularTlas) and clear the dirty bit,
//   * if the plant's render mode flipped this frame
//     (getPlantRenderModeUpdated), tag the item with
//     PTLAS_ITEM_FLAG_REMOVE_FROM_PTLAS and push the slot onto the
//     free-item ring (a producer-consumer ring keyed by
//     (freeItemsBegin + freeItemsCount) % itemsListsCount),
//   * otherwise, count it into instanceCountInPtlas for readback.
//
// Dispatch shape: 1D, workgroupSize = 96, one thread per slot.
//
// Reads:  itemsList, plantStates, perInstanceIndexMetadata, writeInstances
//         or tlasInstanceDescriptors (depending on useRegularTlas).
// Writes: itemsList[i].flags (REMOVE_FROM_PTLAS), freeItemIndexList,
//         perInstanceIndexMetadata.previousTransform, readback
//         instanceCountInPtlas + freeItemsCount.
// Consumed by: forest_5_allocate_plants (which pulls from the free list)
// and forest_6_write_instances (which honors REMOVE_FROM_PTLAS).
//
// Pipeline order: see forest_1_cleanup_partitions.comp.hlsl.

#define FOREST_IMPLEMENTATION
#include "forest/forest_shaderio.h"

// Appends `itemIndex` to the free-item ring.
void recycleItem(uint32_t itemIndex)
{
  uint32_t freeItemsBegin = SHADER_OUTPUT_LOAD(uint32_t, FOREST_OUTPUT_FREE_ITEMS_BEGIN_OFFSET);
  uint32_t freeIndexSlot =
      (uint32_t(addrAtomicAdd(SHADER_OUTPUT_ADDR, FOREST_OUTPUT_FREE_ITEMS_COUNT_OFFSET, int(1))) + freeItemsBegin)
      % GET_PARAMS().itemsListsCount;
  uint64_t freeItemIndexList = SHADER_OUTPUT_LOAD(uint64_t, FOREST_OUTPUT_FREE_ITEM_INDEX_LIST_OFFSET);
  SHIO_STORE(U32Buffer, freeItemIndexList, freeIndexSlot, itemIndex);
}

COMPUTE_ENTRY(main, FOREST_WORKGROUP_SIZE, 1, 1)
{

  uint32_t itemIndex = gl_GlobalInvocationID.x;
  if(itemIndex >= GET_PARAMS().itemsListsCount)
  {
    return;
  }

  uint64_t  itemsList = SHADER_OUTPUT_LOAD(uint64_t, FOREST_OUTPUT_ITEMS_LIST_OFFSET);
  PtlasItem item      = SHIO_LOAD(PtlasItemBuffer, itemsList, itemIndex);

  // Item is already inactive, nothing to do
  if((item.flags & PTLAS_ITEM_FLAG_ACTIVE) == 0)
  {
    return;
  }

  if(item.plantIndex == ~0u)
  {
    return;
  }

  uint32_t plantState        = SHIO_LOAD(U32Buffer, GET_PARAMS().plantStates, item.plantIndex);
  uint32_t currentLod        = getPlantCurrentRenderLod(plantState);
  bool     renderModeChanged = getPlantRenderModeUpdated(plantState);
  bool     invalidLod        = currentLod != RENDER_LOD_GROUP && currentLod >= RENDER_PLANT_LOD_COUNT;

  // An item that was allocated but never inserted into the PTLAS has no
  // removal record to emit. Reclaim it directly when its plant changed LOD
  // or became non-rendered; otherwise forest_6 can safely perform its first
  // insertion this frame.
  if((item.flags & PTLAS_ITEM_FLAG_IS_IN_PTLAS) == 0)
  {
    if(renderModeChanged || invalidLod)
    {
      item.flags      = PTLAS_ITEM_FLAG_NONE;
      item.plantIndex = ~0u;
      SHIO_STORE(PtlasItemBuffer, itemsList, itemIndex, item);

      recycleItem(itemIndex);
    }
    return;
  }

  Scene    scene             = GET_SCENE();
  uint32_t itemInstanceIndex = item.instanceIndex;

  PerInstanceIndexMetadata metadata = SHIO_LOAD(PerInstanceIndexMetadataBuffer, scene.perInstanceIndexMetadata, itemInstanceIndex);
  uint32_t                 flags    = metadata.partitionIndex_flags >> 24;

  if((flags & INSTANCE_FLAG_TRANSFORM_CHANGED) != 0)
  {
    mat3x4 instanceTransform;

    if(GET_PARAMS().useRegularTlas != 0)
    {
      // Regular TLAS: Read from instance descriptor buffer
      TlasInstanceDesc instanceDesc = SHIO_LOAD(TlasInstanceDescBuffer, GET_PARAMS().tlasInstanceDescriptors, itemInstanceIndex);
      instanceTransform             = tlasInstanceGetTransform(instanceDesc);
    }
    else
    {
      // PTLAS: Read from instance write buffer
      uint32_t           instanceWriteIndex = metadata.instanceWriteIndex_lod & 0x00FFFFFF;
      PtlasWriteInstance instanceData = SHIO_LOAD(PtlasWriteInstanceBuffer, GET_PARAMS().writeInstances, instanceWriteIndex);
      instanceTransform               = ptlasInstanceGetTransform(instanceData);
    }

    metadata.previousTransform = instanceTransform;
    metadata.partitionIndex_flags &= ~(INSTANCE_FLAG_TRANSFORM_CHANGED << 24);
    SHIO_STORE(PerInstanceIndexMetadataBuffer, scene.perInstanceIndexMetadata, itemInstanceIndex, metadata);
  }

  if(renderModeChanged || invalidLod)
  {
    item.flags |= PTLAS_ITEM_FLAG_REMOVE_FROM_PTLAS;
    SHIO_STORE(PtlasItemBuffer, itemsList, itemIndex, item);

    // In any case we give back that item to the free list
    recycleItem(itemIndex);
    return;
  }

  if(currentLod != RENDER_LOD_NONE)
  {
    addrAtomicAdd(SHADER_OUTPUT_ADDR, FOREST_OUTPUT_INSTANCE_COUNT_IN_PTLAS_OFFSET, 1u);
  }
}
