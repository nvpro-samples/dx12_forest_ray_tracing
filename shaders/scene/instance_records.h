/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// Builders for the acceleration-structure instance records the instance
// writers emit (aircraft_write_instance, light_geometry_write_instances,
// scattered_objects_write_instances, terrain_write_instances and the forest
// passes): a regular TLAS instance descriptor and a PTLAS write-instance
// argument, both from the row-major 3x4 transform the shaders assemble as a
// mat3x4 (column c holds row c). HLSL only.
#ifndef SCENE_INSTANCE_RECORDS_H
#define SCENE_INSTANCE_RECORDS_H

#include "rtas_shaderio.h"

mat3x4 zeroTransform3x4()
{
  return mat3x4Cols(vec4(0, 0, 0, 0), vec4(0, 0, 0, 0), vec4(0, 0, 0, 0));
}

// TlasInstanceDesc / PtlasWriteInstance hold the row-major 3x4 as 12 floats,
// the same bytes as the mat3x4.
void tlasInstanceSetTransform(inout TlasInstanceDesc d, mat3x4 m)
{
  [unroll] for(uint r = 0; r < 3; r++)
  {
    d.transform[4 * r + 0] = m.c[r].x;
    d.transform[4 * r + 1] = m.c[r].y;
    d.transform[4 * r + 2] = m.c[r].z;
    d.transform[4 * r + 3] = m.c[r].w;
  }
}
void ptlasInstanceSetTransform(inout PtlasWriteInstance w, mat3x4 m)
{
  [unroll] for(uint r = 0; r < 3; r++)
  {
    w.transform[4 * r + 0] = m.c[r].x;
    w.transform[4 * r + 1] = m.c[r].y;
    w.transform[4 * r + 2] = m.c[r].z;
    w.transform[4 * r + 3] = m.c[r].w;
  }
}
// The transforms read back as a mat3x4.
mat3x4 tlasInstanceGetTransform(TlasInstanceDesc d)
{
  return mat3x4Cols(vec4(d.transform[0], d.transform[1], d.transform[2], d.transform[3]),
                    vec4(d.transform[4], d.transform[5], d.transform[6], d.transform[7]),
                    vec4(d.transform[8], d.transform[9], d.transform[10], d.transform[11]));
}
mat3x4 ptlasInstanceGetTransform(PtlasWriteInstance w)
{
  return mat3x4Cols(vec4(w.transform[0], w.transform[1], w.transform[2], w.transform[3]),
                    vec4(w.transform[4], w.transform[5], w.transform[6], w.transform[7]),
                    vec4(w.transform[8], w.transform[9], w.transform[10], w.transform[11]));
}

// `blas` is the BLAS GPU virtual address copied from the host table.
TlasInstanceDesc makeTlasInstanceDesc(mat3x4 transform, uint32_t instanceId, uint32_t mask, uint32_t hitGroupIndex, uint32_t flags, uint64_t blas)
{
  TlasInstanceDesc desc;
  tlasInstanceSetTransform(desc, transform);
  desc.idAndMask             = tlasPackIdAndMask(instanceId, mask);
  desc.hitGroupAndFlags      = tlasPackHitGroupAndFlags(hitGroupIndex, flags);
  desc.accelerationStructure = blas;
  return desc;
}

// Explicit AABB stays zero; none of the writers uses it.
PtlasWriteInstance makePtlasWriteInstance(mat3x4   transform,
                                          uint32_t instanceId,
                                          uint32_t mask,
                                          uint32_t hitGroupIndex,
                                          uint32_t flags,
                                          uint32_t instanceIndex,
                                          uint32_t partitionIndex,
                                          uint64_t blas)
{
  PtlasWriteInstance inst;
  ptlasInstanceSetTransform(inst, transform);
  inst.instanceID                          = instanceId;
  inst.instanceMask                        = mask;
  inst.instanceContributionToHitGroupIndex = hitGroupIndex;
  inst.instanceFlags                       = flags;
  inst.accelerationStructure               = blas;
  inst.instanceIndex                       = instanceIndex;
  inst.partitionIndex                      = partitionIndex;
  [unroll] for(int k = 0; k < 3; k++)
  {
    inst.explicitAabbMin[k] = 0.0f;
    inst.explicitAabbMax[k] = 0.0f;
  }
  return inst;
}

#endif  // SCENE_INSTANCE_RECORDS_H
