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

// Dlss — implementation. See dlss.hpp for responsibilities.

#include "dlss.hpp"

#include "dx12/dx12_context.hpp"


void Dlss::deinit(dx12::ResourceAllocator& alloc)
{
  // Order matters: Streamline's interposer DLL wraps NGX, so any NGX feature
  // handles created while sl was loaded must be released BEFORE slShutdown
  // (streamline.deinit() below). Otherwise NVSDK_NGX_D3D12_ReleaseFeature
  // reports "invalid handle" / NVSDK_NGX_Result_FAIL_InvalidParameter at exit.
  // Belt and braces: the orderly shutdown path already drains the device in
  // Renderer::deinit before reaching here, but releasing an NGX feature
  // destroys resources the GPU may still be reading, and a caller that
  // arrives here without having waited would corrupt memory rather than
  // fail loudly. The allocator has no context when the renderer stopped
  // before creating it (Renderer::deinit's early branch).
  if(dx12::Context* context = alloc.context())
    context->waitIdle();

  rayReconstruction.deinit();
  streamline.deinit();

  if(fgHudlessBuffer)
  {
    alloc.destroyImage(fgHudlessBuffer);
    fgHudlessBuffer = {};
    fgHudlessExtent = {};
  }
}
