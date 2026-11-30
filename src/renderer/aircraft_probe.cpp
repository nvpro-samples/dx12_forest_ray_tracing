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

// AircraftProbe -- implementation. See aircraft_probe.hpp for the role and
// shaders/scene/aircraft_probe.comp.hlsl for the query.

#include "aircraft_probe.hpp"

#include <cassert>

#include "nvutils/timers.hpp"

#include "resources.hpp"
#include "shaders/renderer/render_shaderio.h"


void AircraftProbe::recompile(Resources& res)
{
  nvutils::ScopedTimer st("Compiling aircraft probe pipeline");

  res.rebuildComputePipeline(pipeline, "scene/aircraft_probe.comp.hlsl");
}


void AircraftProbe::dispatch(dx12::CommandList cmd, Resources& res, uint64_t tlasAddress, uint64_t readbackAddress, const glm::vec3& originWS, float range)
{
  // The TLAS handle carries its SRV slot in the high word
  // (docs/DX12_PORTING_GUIDE.md section 2); no slot means no acceleration structure
  // to trace against.
  if(!isActive() || uint32_t(tlasAddress >> 32) == dx12::kInvalidSlot || readbackAddress == 0 || !(range > 0.0f))
    return;

  assert(res.resourceHeap != nullptr && "AircraftProbe requires the descriptor heap (heap-only pipeline).");
  res.resourceHeap->cmdBind(cmd);

  cmd->SetPipelineState(pipeline.Get());

  render_shaderio::AircraftProbeShaderIO probeIO{};
  probeIO.tlasAddress     = tlasAddress;
  probeIO.readbackAddress = readbackAddress;
  probeIO.originWS        = originWS;
  probeIO.maxDistance     = range;
  probeIO.rayCount        = AIRCRAFT_PROBE_RAYS;

  res.cmdPushData(cmd, probeIO);

  static_assert(AIRCRAFT_PROBE_RAYS % AIRCRAFT_PROBE_LOCAL_SIZE == 0,
                "AIRCRAFT_PROBE_RAYS must be a multiple of AIRCRAFT_PROBE_LOCAL_SIZE: the group count below rounds down.");
  cmd->Dispatch(AIRCRAFT_PROBE_RAYS / AIRCRAFT_PROBE_LOCAL_SIZE, 1, 1);
}


void AircraftProbe::deinit(Resources& /*res*/)
{
  pipeline.Reset();
}
