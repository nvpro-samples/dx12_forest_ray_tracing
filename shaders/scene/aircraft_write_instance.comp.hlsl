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
* Update cadence: one 1x1x1 dispatch per aircraft (the player, then every
* fleet slot) each frame before the AS build. Dispatcher:
* AircraftDx12::writeInstance, called from Renderer::writeAircraftInstances.
*
* Writes one aircraft as a single AS instance (regular TLAS or
* PTLAS), carrying the previous-frame transform in PerInstanceIndexMetadata
* so DLSS sees consistent motion vectors. When pc.enabled is 0 the
* instance mask is cleared to 0 so the aircraft becomes invisible to all
* rays without removing the entry.
*/

#include "rtas_shaderio.h"
#include "scene/scene_shaderio.h"
// Cull-mask bit allocation. Defines only -- this shader has no FrameInfo for
// the two accessors.
#define RT_CULL_MASK_DEFINES_ONLY 1
#include "renderer/raytrace_cull_mask.h"

#include "scene/aircraft_shaderio.h"
#include "scene/instance_records.h"

PUSH_DATA(AircraftShaderIO, pc);

COMPUTE_ENTRY(main, 1, 1, 1)
{
  if(pc.blasAddress == 0)
    return;

  mat3x4 transform = mat3x4Cols(pc.transform0, pc.transform1, pc.transform2);

  // Both collision bits deliberately CLEARED (RT_INSTANCE_MASK_AIRCRAFT):
  //
  //   SOLID -- a landed or very low aircraft would otherwise become the ground
  //     the player probe reports (its rays start PLAYER_PROBE_HEADROOM above
  //     the feet), and the ground would move with it. A landed aircraft not
  //     being solid is a much smaller loss than the ground moving with it.
  //
  //   BULKY -- the aircraft clearance probe casts its rays from INSIDE the
  //     hull. With this bit set every ray would leave through the craft's own
  //     model, come back as a back face at a few meters, and be read as "buried
  //     in geometry" on every frame in every direction.
  //
  // See renderer/raytrace_cull_mask.h.
  uint32_t instanceMask   = (pc.enabled != 0) ? RT_INSTANCE_MASK_AIRCRAFT : 0x00;
  uint64_t accelStructure = pc.blasAddress;

  // Slot of the PTLAS write operation; the regular TLAS path has none.
  uint32_t writeOffset = 0;

  if(pc.useRegularTlas != 0)
  {
    // Regular TLAS: Write instance descriptor directly
    TlasInstanceDesc instanceDesc = makeTlasInstanceDesc(transform, pc.baseInstanceIndex, instanceMask, pc.hitGroupIndex,
                                                         TLAS_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE, accelStructure);
    addrStore<TlasInstanceDesc>(pc.tlasInstanceDescriptors, pc.instanceIndex, instanceDesc);
  }
  else
  {
    // PTLAS: Allocate and write operation
    writeOffset = addrAtomicAdd(pc.writeInstancesCounterAddress, 0u, 1u);

    PtlasWriteInstance instance = makePtlasWriteInstance(transform, pc.baseInstanceIndex, instanceMask,
                                                         pc.hitGroupIndex, PTLAS_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE,
                                                         pc.instanceIndex, PTLAS_PARTITION_INDEX_GLOBAL, accelStructure);
    addrStore<PtlasWriteInstance>(pc.writeInstances, writeOffset, instance);
  }

  // Write per-instance metadata with previous frame's transform for motion vectors
  PerInstanceIndexMetadata metadata;
  metadata.previousTransform                = mat3x4Cols(pc.prevTransform0, pc.prevTransform1, pc.prevTransform2);
  metadata.instanceWriteIndex_lod           = writeOffset | (INSTANCE_LOD_TERRAIN_OR_LIGHT << 24);
  metadata.partitionIndex_flags             = 0 | (INSTANCE_FLAG_NONE << 24);
  metadata.instanceForestPlantIndex_updated = 0x7FFFFFFF;
  metadata.packedPixelCounters              = 0u;

  addrStore<PerInstanceIndexMetadata>(pc.perInstanceIndexMetadata, pc.instanceIndex, metadata);
}
