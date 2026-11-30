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

// Update cadence: ONE dispatch per frame, AFTER lights_update.comp.hlsl
// (which animates positions inside LightRenderData) and BEFORE the TLAS /
// PTLAS build. Dispatcher: src/scene/light_dx12.cpp.
//
// Writes one instance descriptor per light sphere into either:
//   - the regular TLAS (TlasInstanceDesc), or
//   - the partitioned TLAS (PtlasWriteInstance).
//
// Lights set only cull-mask bit 0 (instanceMask = 0x01): primary and GI rays
// (0xFF) hit them, shadow rays (0xFE) do not -- see
// shaders/renderer/raytrace_cull_mask.h for the full bit allocation. Stale lights (threadIndex past lightCount but within
// previousLightCount) are written as removals so the AS releases the slot.

#include "rtas_shaderio.h"
#include "scene/light_shaderio.h"
#define RT_CULL_MASK_DEFINES_ONLY
#include "renderer/raytrace_cull_mask.h"
#include "scene/instance_records.h"

// Heap-only pipeline: the LightsShaderIO block reaches the shader through an
// address carried in push data. The LightsPush struct is shared with
// lights_update.comp.hlsl; the heightmap slot fields are present but unused here.
PUSH_DATA(LightsPush, pc);

#define SHADER_IO addrLoad<LightsShaderIO>(pc.ioAddress)

// Clears the PTLAS / regular-TLAS instance at `instanceIndex` and its
// per-instance metadata: a zero transform, mask 0 and a null BLAS.
void writeLightRemoval(uint32_t instanceIndex)
{
  if(SHADER_IO.useRegularTlas != 0)
  {
    // Regular TLAS: Clear instance descriptor directly
    TlasInstanceDesc instanceDesc = makeTlasInstanceDesc(zeroTransform3x4(), 0u, 0u, 0u, 0u, 0ull);
    addrStore<TlasInstanceDesc>(SHADER_IO.tlasInstanceDescriptors, instanceIndex, instanceDesc);
  }
  else
  {
    // PTLAS: Allocate and write operation
    uint32_t writeOffset = addrAtomicAdd(SHADER_IO.writeInstancesCounterAddress, 0u, 1u);

    // Write removal instance (zero transform, zero BLAS)
    PtlasWriteInstance removal = makePtlasWriteInstance(zeroTransform3x4(), SHADER_IO.baseInstanceIndex, 0x0u,
                                                        SHADER_IO.hitGroupIndex, 0u, instanceIndex, 0u, 0ull);
    addrStore<PtlasWriteInstance>(SHADER_IO.writeInstances, writeOffset, removal);
  }

  // Write removal metadata
  addrStore<PerInstanceIndexMetadata>(SHADER_IO.perInstanceIndexMetadata, instanceIndex,
                                      makeRemovalMetadata(0 | (INSTANCE_LOD_REMOVED << 24)));
}

COMPUTE_ENTRY(main, LIGHTS_WORKGROUP_SIZE, 1, 1)
{
  uint32_t threadIndex = gl_GlobalInvocationID.x;

  if(threadIndex >= SHADER_IO.maxLightCount)
    return;

  // Determine if this is an active light or a removal
  bool isActive  = (threadIndex < SHADER_IO.lightCount);
  bool isRemoval = (threadIndex < SHADER_IO.previousLightCount && !isActive);

  uint32_t instanceIndex = SHADER_IO.uniqueInstanceIndex + threadIndex;

  // Removals: slots that held a light last frame but not this one, and every
  // slot while the light geometry is disabled.
  if(isRemoval || (SHADER_IO.geometryEnabled == 0 && isActive))
  {
    writeLightRemoval(instanceIndex);
    return;
  }

  if(!isActive)
    return;

  LightRenderData light = SHIO_LOAD(LightRenderDataBuffer, SHADER_IO.lights, threadIndex);

  // Already animated by lights_update.comp.hlsl earlier this frame.
  vec3 animatedPos = getLightPosition(light);

  // Single shared BLAS for every light sphere.
  uint64_t blasAddress = SHADER_IO.blasAddress;

  // Scale transform by sphere size, then translate to animated position
  float  scale = getLightSphereSize(light);  // Convert f16 to f32
  mat3x4 transform =
      mat3x4Cols(vec4(scale, 0, 0, animatedPos.x), vec4(0, scale, 0, animatedPos.y), vec4(0, 0, scale, animatedPos.z));

  // The same sphere at its previous-frame position, written by lights_update or
  // the CPU; light_hit.h derives the motion vectors from it.
  vec3   previousPos = SHIO_LOAD(LightMetadataBuffer, SHADER_IO.lightMetadata, threadIndex).previousPosition;
  mat3x4 previousTransform =
      mat3x4Cols(vec4(scale, 0, 0, previousPos.x), vec4(0, scale, 0, previousPos.y), vec4(0, 0, scale, previousPos.z));

  // Lights use cull-mask bit 0 only (visible to primary rays, not shadow
  // rays); see shaders/renderer/raytrace_cull_mask.h.
  const uint32_t lightInstanceMask = RT_INSTANCE_MASK_LIGHT;
  // Force opaque + disable triangle culling.
  const uint32_t lightInstanceFlags = PTLAS_INSTANCE_FLAG_FORCE_OPAQUE | PTLAS_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE;

  // Slot of the PTLAS write operation; the regular TLAS path has none.
  uint32_t writeOffset = 0;

  if(SHADER_IO.useRegularTlas != 0)
  {
    // Regular TLAS: Write instance descriptor directly
    TlasInstanceDesc instanceDesc = makeTlasInstanceDesc(transform, SHADER_IO.baseInstanceIndex, lightInstanceMask,
                                                         SHADER_IO.hitGroupIndex, lightInstanceFlags, blasAddress);
    addrStore<TlasInstanceDesc>(SHADER_IO.tlasInstanceDescriptors, instanceIndex, instanceDesc);
  }
  else
  {
    // PTLAS: Allocate and write operation
    writeOffset = addrAtomicAdd(SHADER_IO.writeInstancesCounterAddress, 0u, 1u);

    // All lights share the same instanceID (geometry/material), but unique instanceIndex for per-instance data
    PtlasWriteInstance instance =
        makePtlasWriteInstance(transform, SHADER_IO.baseInstanceIndex, lightInstanceMask, SHADER_IO.hitGroupIndex,
                               lightInstanceFlags, instanceIndex, PTLAS_PARTITION_INDEX_GLOBAL, blasAddress);
    addrStore<PtlasWriteInstance>(SHADER_IO.writeInstances, writeOffset, instance);
  }

  // Write perInstanceIndexMetadata
  PerInstanceIndexMetadata metadata;
  metadata.previousTransform      = previousTransform;
  metadata.instanceWriteIndex_lod = writeOffset | (INSTANCE_LOD_TERRAIN_OR_LIGHT << 24);  // LOD in upper 8 bits
  // Store light index in lower 24 bits of partitionIndex_flags for retrieval in closest hit shader
  metadata.partitionIndex_flags             = (threadIndex & 0x00FFFFFFu) | (INSTANCE_FLAG_NONE << 24);
  metadata.instanceForestPlantIndex_updated = 0x7FFFFFFF;
  metadata.packedPixelCounters              = 0u;

  addrStore<PerInstanceIndexMetadata>(SHADER_IO.perInstanceIndexMetadata, instanceIndex, metadata);
}
