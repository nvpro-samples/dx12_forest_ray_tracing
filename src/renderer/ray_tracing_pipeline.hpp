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

#pragma once

#include <cstdint>

#include "dx12/dx12_common.hpp"
#include "dx12/dx12_pipelines.hpp"

#include "shader_hit_groups.hpp"

struct Resources;

// RayTracingPipeline — owns the three RT state objects (minimal / aux buffers /
// beauty-GI) and their shader binding tables.
//
// Every state object is built on the global root signature (push data in
// root parameter 0, descriptor heaps indexed directly) with no local root
// signatures; the renderer drives it through `cmd->SetPipelineState1` +
// `res.cmdPushData` + `DispatchRays` (see Renderer::traceRays).
// `dispatchDesc(Kind, w, h)` returns the D3D12_DISPATCH_RAYS_DESC with the
// SBT record ranges and the launch size.
//
// SBT layout (each Kind has its own SBT, but they share the same group
// indices):
//   group 0  : raygen
//                - raytrace_minimal.rgen.hlsl for Kind::eMinimal
//                - raytrace_aux.rgen.hlsl for eAuxBuffers
//                - raytrace_beauty_gi.rgen.hlsl for eBeautyGlobalIllumination
//   group 1  : miss (the Kind's .rmiss.hlsl: sky / env-map miss)
//   group 2  : closest hit (forest / scattered / aircraft) — eClosestHit
//   group 3  : closest hit (terrain)                       — eClosestHitTerrain
//   group 4  : closest hit (lights)                        — eClosestHitLights
//
// The InstanceContributionToHitGroupIndex that registration compute passes
// write into instance records selects which closest-hit group is used:
// 0 = forest/scattered/aircraft, 1 = terrain, 2 = lights. Miss shaders use a
// single record so the offset there is always 0.
class RayTracingPipeline
{
public:
  // The three RT pipelines the app cycles through. eKindCount is the size
  // of the pipelines[] / sbt[] arrays.
  enum Kind : uint32_t
  {
    eMinimal,                   // Diagnostic raygen — minimum work to validate the pipeline path.
    eAuxBuffers,                // Debug-view raygen (wireframe, IDs, cost / partition heatmaps, LODs).
    eBeautyGlobalIllumination,  // Full beauty + GI raygen, used as the actual render output.
    eKindCount
  };

  // Shader stage slots inside a single RT pipeline. Order matches the group
  // indices baked into the SBT; the per-instance hit-group selection uses
  // these as offsets in the SBT region. The canonical enum is
  // shader_hit_groups::Stage, kept in its own header so per-domain TUs
  // (terrain, lights, ...) can compute their hit-group offset without this
  // class; the aliases below expose it as `RayTracingPipeline::eXxx`.
  using StageIndices                               = shader_hit_groups::Stage;
  static constexpr StageIndices eRaygen            = shader_hit_groups::eRaygen;
  static constexpr StageIndices eMiss              = shader_hit_groups::eMiss;
  static constexpr StageIndices eClosestHit        = shader_hit_groups::eClosestHit;
  static constexpr StageIndices eClosestHitTerrain = shader_hit_groups::eClosestHitTerrain;
  static constexpr StageIndices eClosestHitLights  = shader_hit_groups::eClosestHitLights;
  static constexpr StageIndices eShaderGroupCount  = shader_hit_groups::eShaderGroupCount;

  // Prepares the three SBTs (record names per group).  Safe to call again
  // after deinit().
  void init();

  // Compile a single RT pipeline (and rebuild its SBT).  Returns true on
  // success.  dlssOffAccumulation keys the DXIL cache entry to the
  // accumulation mode (the UAV format comes from the descriptor).
  bool recompile(Kind kind, Resources& res, bool dlssOffAccumulation);

  // Recompile all three RT pipelines.  Returns true only if every pipeline
  // compiled.
  bool recompileAll(Resources& res, bool dlssOffAccumulation);

  // Destroys the state objects and SBT buffers.  Pair with init().
  void deinit(Resources& res);

  [[nodiscard]] ID3D12StateObject*       pipeline(Kind kind) const { return pipelines[kind].Get(); }
  [[nodiscard]] D3D12_DISPATCH_RAYS_DESC dispatchDesc(Kind kind, uint32_t width, uint32_t height) const
  {
    return sbt[kind].getDispatchRaysDesc(width, height);
  }

  dx12::ComPtr<ID3D12StateObject> pipelines[eKindCount]  = {};
  dx12::SBTGenerator              sbt[eKindCount]        = {};
  dx12::Buffer                    sbtBuffers[eKindCount] = {};  // host-visible records of sbt[], one per Kind

  // Frees the SBT buffer of one kind (no-op when there is none).
  void destroySbtBuffer(Kind kind, Resources& res);

  // Set once the render loop has reported a missing pipeline, so it logs once
  // and the UI shows its shader-error notice. Pipeline-creation or SBT failures
  // here, a first-time Compositing failure and a fully successful recompileAll()
  // clear it so the next missing pipeline is reported; the terrain and
  // compositing checks share it.
  bool invalidShaderNotified{false};
};
