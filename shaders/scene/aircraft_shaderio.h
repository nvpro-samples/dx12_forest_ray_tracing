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
* Aircraft instance shader I/O.
*
* CPU producer / dispatcher: src/scene/aircraft_dx12.cpp.
*   - Builds AircraftShaderIO every frame for each aircraft slot (player and
*     fleet) and the previous frame's transform (for DLSS motion vectors).
*   - Dispatches shaders/scene/aircraft_write_instance.comp.hlsl with this
*     struct as push data; the kernel writes a single AS instance
*     into the PTLAS or regular TLAS.
*/

#ifndef AIRCRAFT_SHADERIO_H
#define AIRCRAFT_SHADERIO_H

#ifdef __cplusplus
#include <glm/glm.hpp>
namespace aircraft_shaderio {
using namespace glm;
#else
#include "shaderio_core.h"
#endif

struct AircraftShaderIO
{
  // Current transform matrix (3x4 row-major, stored as 3 vec4s)
  vec4 transform0;
  vec4 transform1;
  vec4 transform2;

  // Previous frame's transform (for motion vectors)
  vec4 prevTransform0;
  vec4 prevTransform1;
  vec4 prevTransform2;

  // Shader addresses (docs/DX12_PORTING_GUIDE.md section 2); writeInstancesCounterAddress
  // points at the PTLAS operation's ArgCount.
  uint64_t writeInstances;
  uint64_t writeInstancesCounterAddress;
  uint64_t perInstanceIndexMetadata;
  // BLAS GPU virtual address, copied verbatim into the instance record.
  uint64_t blasAddress;

  // Regular TLAS support
  uint64_t tlasInstanceDescriptors;
  uint32_t useRegularTlas;

  // Instance parameters
  uint32_t baseInstanceIndex;
  uint32_t instanceIndex;
  uint32_t hitGroupIndex;
  uint32_t enabled;
};

#ifdef __cplusplus
}  // namespace aircraft_shaderio
#endif

#endif  // AIRCRAFT_SHADERIO_H
