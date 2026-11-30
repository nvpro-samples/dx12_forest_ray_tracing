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

#include "fog_ray_march.hpp"
#include "compositing.hpp"
#include "guide_cleanup.hpp"
#include "p010_encode.hpp"
#include "dlss.hpp"

// PostProcess — aggregator for every image-space post-processing stage
// that runs between the ray-tracing pipeline's output and the swap-chain
// image. Owned by RenderSubsystems. Non-polymorphic; each nested
// sub-object has its own init/deinit surface.
//
// Pipeline order (per frame, beauty/GI render mode):
//
//   1. Renderer ray-tracing pipeline  -> guide buffers + fp16 color
//                                        (RENDER resolution)
//   2. fog.dispatch() + dispatchApply -> veil march (veil resolution),
//                                        then composite into color (RENDER
//                                        resolution; pre-DLSS so DLSS-RR
//                                        sees fog-baked input)
//   3. guide.dispatch()               -> depth quantize, normal median,
//                                        MV dilation, roughness/specular
//                                        clamps on the DLSS-RR guide
//                                        buffers (RENDER resolution).
//                                        No-op when guide.isActive() is
//                                        false.
//   4. dlss.rayReconstruction.cmdDenoise -> super-resolution + AI denoise
//                                        from RENDER -> DISPLAY
//                                        resolution (skipped unless
//                                        Renderer::dlssUpscaleActive()).
//   5. comp.dispatch() (multi-pass)   -> tone map / bloom / fog blur /
//                                        local adaptive grading at
//                                        DISPLAY resolution. The
//                                        bloom/fog-blur intermediates
//                                        are owned here, not by fog.
//   6. (optional) p010.dispatch()     -> fp16 -> P010 packing for HDR
//                                        video capture (pulls from the
//                                        composited image).
//   7. (optional) FG via dlss.streamline:
//                                     -> Streamline DLSS-G interpolates
//                                        N generated frames around our
//                                        single rendered frame at
//                                        DISPLAY resolution. The
//                                        spatially-aligned hudless blit
//                                        target lives on dlss.fgHudless*.
//
// Sub-objects:
//
//   fog    : volumetric fog march (veil res) + apply (compute, render res).
//   comp   : final compositing / tone map / bloom / fog blur / local
//            adaptive grading (compute, display res).
//   guide  : DLSS guide-buffer cleanup (compute, render res).
//   p010   : fp16 -> P010 packing for HDR video capture (compute).
//   dlss   : DLSS Ray Reconstruction + Streamline + NGX wrapper, plus
//            the FG hudless backbuffer-sized blit target.
class PostProcess
{
public:
  FogRayMarch  fog;
  Compositing  comp;
  GuideCleanup guide;
  P010Encode   p010;
  Dlss         dlss;
};
