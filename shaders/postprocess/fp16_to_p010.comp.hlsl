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
 * Post chain position: optional terminal pass for HDR HEVC video capture, at
 *   encode resolution (encWidth x encHeight). Runs after compositing and
 *   before frame generation; reads the final scRGB fp16 image and produces
 *   the P010 (10-bit YUV 4:2:0) planes for HEVC Main 10 encode.
 *
 * Each thread processes one 2x2 pixel block, producing:
 *   - 4 luma (Y) samples in the Y plane.
 *   - 1 chroma pair (Cb, Cr) in the interleaved UV plane.
 *
 * Output: one image per plane (VideoCaptureSystem::ReadbackFrame):
 *   pc.lumaImageSlot    R16_UNORM    (encWidth x encHeight);
 *                       the 10-bit code sits in the top bits (code << 6).
 *   pc.chromaImageSlot  R16G16_UNORM (encWidth/2 x encHeight/2),
 *                       R = Cb, G = Cr, same 16-bit placement.
 * Both slots follow the heap convention (SRV at slot, UAV at slot + 1), so the
 * stores go through HEAP_IMG_STORE_RW. The host supplies the two slots in
 * P010EncodeShaderIO (shaders/renderer/render_shaderio.h).
 *
 * Dispatched from src/postprocess/p010_encode.cpp.
 */

#include "renderer/render_shaderio.h"
#include "heap_resources.h"
#include "nvpro/dh_tonemap.h"  // toLinear

PUSH_DATA(P010EncodeShaderIO, pc);

float linearToPQ(float nits)
{
  float Y  = max(nits / 10000.0, 0.0);
  float Ym = pow(Y, 0.1593017578125);
  float n  = (0.8359375 + 18.8515625 * Ym) / (1.0 + 18.6875 * Ym);
  return pow(n, 78.84375);
}

// A 10-bit code placed in the top bits of a 16-bit UNORM texel.
float p010Unorm(uint32_t code10)
{
  return float(code10 << 6) / 65535.0;
}

COMPUTE_ENTRY(main, P010_ENCODE_GROUP_SIZE, P010_ENCODE_GROUP_SIZE, 1)
{
  uint32_t bx = gl_GlobalInvocationID.x;
  uint32_t by = gl_GlobalInvocationID.y;
  uint32_t x  = bx * 2;
  uint32_t y  = by * 2;

  if(x >= pc.encWidth || y >= pc.encHeight)
    return;

  float    pqR[4], pqG[4], pqB[4];
  uint32_t yCode[4];

  for(int32_t k = 0; k < 4; k++)
  {
    uint32_t py = min(y + uint32_t(k >> 1), pc.height - 1);
    uint32_t px = min(x + uint32_t(k & 1), pc.width - 1);

    vec4 pixel = HEAP_IMG_LOAD_RW(0, pc.sourceImageSlot, ivec2(px, py));
    vec3 color = pixel.rgb;

    vec3 nits;
    if(pc.hdrLinear != 0)
    {
      nits = max(color, vec3(0.0, 0.0, 0.0)) * 80.0;
    }
    else
    {
      nits = toLinear(color);
      nits = max(nits, vec3(0.0, 0.0, 0.0)) * 80.0;
    }

    // BT.709 -> BT.2020
    vec3 bt2020;
    bt2020.r = 0.6274040 * nits.r + 0.3292820 * nits.g + 0.0433136 * nits.b;
    bt2020.g = 0.0690970 * nits.r + 0.9195400 * nits.g + 0.0113612 * nits.b;
    bt2020.b = 0.0163916 * nits.r + 0.0880132 * nits.g + 0.8955950 * nits.b;

    pqR[k] = linearToPQ(max(bt2020.r, 0.0));
    pqG[k] = linearToPQ(max(bt2020.g, 0.0));
    pqB[k] = linearToPQ(max(bt2020.b, 0.0));

    float yf = 0.2627 * pqR[k] + 0.6780 * pqG[k] + 0.0593 * pqB[k];
    // + 0.5: round to the nearest code (the conversion truncates).
    yCode[k] = uint32_t(clamp(yf * 876.0 + 64.5, 64.0, 940.0));
  }

  // Y plane: one R16_UNORM texel per pixel
  HEAP_IMG_STORE_RW(0, pc.lumaImageSlot, ivec2(x, y), vec4(p010Unorm(yCode[0]), 0.0, 0.0, 0.0));
  HEAP_IMG_STORE_RW(0, pc.lumaImageSlot, ivec2(x + 1, y), vec4(p010Unorm(yCode[1]), 0.0, 0.0, 0.0));
  HEAP_IMG_STORE_RW(0, pc.lumaImageSlot, ivec2(x, y + 1), vec4(p010Unorm(yCode[2]), 0.0, 0.0, 0.0));
  HEAP_IMG_STORE_RW(0, pc.lumaImageSlot, ivec2(x + 1, y + 1), vec4(p010Unorm(yCode[3]), 0.0, 0.0, 0.0));

  // UV plane: average 2x2 block in PQ domain, interleave Cb/Cr
  float    avgR   = (pqR[0] + pqR[1] + pqR[2] + pqR[3]) * 0.25;
  float    avgG   = (pqG[0] + pqG[1] + pqG[2] + pqG[3]) * 0.25;
  float    avgB   = (pqB[0] + pqB[1] + pqB[2] + pqB[3]) * 0.25;
  float    avgY   = 0.2627 * avgR + 0.6780 * avgG + 0.0593 * avgB;
  float    cbf    = (avgB - avgY) / 1.8814;
  float    crf    = (avgR - avgY) / 1.4746;
  uint32_t cbCode = uint32_t(clamp(cbf * 896.0 + 512.5, 64.0, 960.0));
  uint32_t crCode = uint32_t(clamp(crf * 896.0 + 512.5, 64.0, 960.0));

  HEAP_IMG_STORE_RW(0, pc.chromaImageSlot, ivec2(bx, by), vec4(p010Unorm(cbCode), p010Unorm(crCode), 0.0, 0.0));
}
