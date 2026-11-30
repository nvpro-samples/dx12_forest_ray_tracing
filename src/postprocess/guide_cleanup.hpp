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
#include "dx12/dx12_resources.hpp"

struct Resources;
class GBuffer;

// GuideCleanup — pre-DLSS guide-buffer cleanup compute pass.
//
// Runs before DLSS Ray Reconstruction (render resolution) and filters the
// depth / normal-roughness / motion-vector / specular-albedo guide buffers
// to reduce noise from thin high-frequency geometry (pine needles, grass
// blades) that would otherwise confuse DLSS-RR's temporal stability
// heuristics.
//
// Runs on the global root signature; the host pushes the guide-image heap
// slots through DlssGuideCleanupShaderIO.  The guides are filtered in place
// on `gBuffer.main`; the 3x3 neighborhoods (depth, normal, motion vector)
// are read from copies taken just before the dispatch, so no thread reads a
// pixel another thread has already filtered.
//
// Owns:
//   - the compute pipeline driving shaders/postprocess/dlss_guide_cleanup.comp.hlsl.
//   - the source copies of the depth, normal-roughness and motion-vector
//     guides, created on first use at render resolution.
//   - 12 user-facing tunables (6 toggles + 6 floats) surfaced in the
//     "Guide buffer cleanup" ImGui sub-panel.
//   - `dlssResetRequested`: a one-shot flag the DLSS dispatch site
//     consumes to reset DLSS-RR temporal history whenever any of the
//     tunables above change, so history filtered with different
//     settings does not ghost for a frame.
class GuideCleanup
{
public:
  // Compile shaders/postprocess/dlss_guide_cleanup.comp.hlsl and (re)build
  // the compute pipeline. Safe to call repeatedly; the previous pipeline is
  // kept when the compile fails and replaced once the new one is built.
  void recompile(Resources& res);

  // Run the cleanup pass on `gBuffer.main` at render resolution. No-op when
  // `enabled` is false, when the pipeline failed to compile, or when no
  // filters are active. The guides must be in UNORDERED_ACCESS and are left
  // there. The caller is responsible for profiling and the memory barrier
  // that follows. `hardwareDepth`: the depth guide holds clip z / w rather than
  // a view distance (RendererSettings::dlssUseHwDepth).
  void dispatch(dx12::CommandList cmd, Resources& res, GBuffer& gBuffer, uint32_t renderWidth, uint32_t renderHeight, bool hardwareDepth);

  // Destroy the source copies; the next dispatch recreates them at the new
  // size. Call when the render resolution changes, with the GPU idle.
  void releaseSources(Resources& res);

  // Destroy the pipeline and the source copies. Safe to call on a
  // default-constructed GuideCleanup.
  void deinit(Resources& res);

  // True when the user has enabled the pass AND the pipeline compiled
  // successfully. Dispatch is a no-op unless this returns true; the
  // DLSS dispatch site uses this to decide whether to wrap the call
  // in a profiler section.
  bool isActive() const { return enabled && pipeline != nullptr; }

  // ---- tunables driven by the ImGui sub-panel ---------------------------
  bool  enabled{false};
  bool  depthQuantize{true};
  bool  normalMedian{true};
  bool  mvDilation{true};
  bool  roughnessClamp{false};
  bool  specularClamp{false};
  float depthQuantSteps{8.0f};
  float depthEdgeThreshold{0.02f};
  float normalStrength{0.8f};
  float roughnessMin{0.3f};
  float roughnessMax{0.9f};
  float specularAlbedoMax{0.8f};

  // One-shot DLSS-RR history reset, consumed by runDlssRayReconstruction().
  // Raised by the cleanup tunables, the RR reset-frame bypass and a failed evaluate.
  bool dlssResetRequested{false};

  // Null until recompile() succeeds (isActive()).
  dx12::ComPtr<ID3D12PipelineState> pipeline;

private:
  // Copy of one guide the filters read neighborhoods from.
  struct SourceCopy
  {
    dx12::Image     image;
    dx12::ImageSlot slot;
  };
  enum SourceIndex : uint32_t
  {
    eSourceDepth,
    eSourceNormalRoughness,
    eSourceMotionVector,
    eSourceCount
  };

  // Creates the copy of `guide` if it does not exist yet; false on failure.
  bool ensureSource(Resources& res, SourceIndex index, const dx12::Image& guide);

  SourceCopy m_sources[eSourceCount];
};
