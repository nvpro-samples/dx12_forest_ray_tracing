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

#include <glm/glm.hpp>

#include "dx12/dx12_resources.hpp"
#include "upscale_dlss.hpp"
#include "upscale_streamline.hpp"

// Dlss — owner of the DLSS + Streamline state consumed by the beauty path.
// Sits between GuideCleanup and Compositing in the per-frame chain (see
// postprocess.hpp): rayReconstruction turns RENDER -> DISPLAY resolution,
// then Compositing runs at DISPLAY resolution. Frame Generation runs outside
// the rendered frame (Streamline interposes the presentation path), but its
// hudless target is owned here because it is a swap-chain-sized image.
//
//   rayReconstruction : NGX DLSS Ray Reconstruction (super-resolution + AI
//                       denoising driven by the RT guide buffers).
//   streamline        : DLSS-G (Frame Generation) + Reflex via the Streamline
//                       interposer. Lifecycle is driven from main.cpp because
//                       the DXGI factory and swap chain must be upgraded to
//                       the Streamline proxies when they are created.
//   ngxContext        : non-owning pointer to the NGX context created in
//                       main.cpp; needed by rayReconstruction.cmdInit.
//   fgHudlessBuffer   : swap-chain-sized blit target so FG sees a
//                       resolution-matched color input whatever the render
//                       resolution (DLSS scale, linear upscaling or a forced
//                       resolution). The scene
//                       is blitted into the on-screen scene rect (positioned,
//                       not stretched) so it stays spatially aligned with the
//                       backbuffer when Streamline runs FG on a subrect.
//   slPrev*           : previous-frame view/proj for the Streamline constants
//                       (camera jitter / reprojection).
//
// SHARP EDGE: shutdown order matters. Streamline's interposer wraps NGX, so
// feature handles created while sl was loaded must be released *before*
// slShutdown(); see deinit() in dlss.cpp.
class Dlss
{
public:
  enum Mode
  {
    eOff,
    eOffAccumulation,
    eMinResolution,
    eOptimalResolution,
    eAA,
  };

  // Only the beauty passes support DLSS; everything else forces eOff.
  Mode currentMode(bool beautyPass) const { return beautyPass ? beautyMode : eOff; }

  // Tear down instance-owned resources: the NGX features first, then
  // Streamline (streamline.deinit() calls slShutdown), then the images.
  // The interposer DLL stays loaded until process exit.
  void deinit(dx12::ResourceAllocator& alloc);

  NgxContext*           ngxContext{nullptr};
  DlssRayReconstruction rayReconstruction{};
  StreamlineIntegration streamline{};

  bool supported   = false;
  bool fgSupported = false;

  Mode beautyMode = eOptimalResolution;

  dx12::Image fgHudlessBuffer{};
  glm::uvec2  fgHudlessExtent{};

  glm::mat4 slPrevView  = glm::mat4(1.0f);
  glm::mat4 slPrevProj  = glm::mat4(1.0f);
  bool      slPrevValid = false;
};
