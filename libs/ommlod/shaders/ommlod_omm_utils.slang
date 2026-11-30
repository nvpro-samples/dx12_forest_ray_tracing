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

// Micro-triangle indexing and barycentric coordinate utilities for OMM
// baking.  Imported by `ommlod_omm_bake.slang` via `import
// ommlod_omm_utils;`.
//
// This file is a Slang module (no entry point), not a shader stage.
// The public functions are `micro2bary`, which expands a micro-triangle
// index into three barycentric corners, and its inverse
// `bary2indexFromFloat`; the rest are internal bit-twiddling helpers used
// to interleave / deinterleave row-column indices on the micro-triangle grid.
//
// Installed next to the bake shader so consumer Slang hit shaders can import
// the same functions; the in-tree GLSL hit shaders carry a copy instead
// (shaders/forest/omm_utils.h).
//
// Bit layouts here match the Vulkan / DirectX OMM extension's
// canonical micro-triangle indexing scheme so the bits we write
// downstream are interpretable by the GPU AS build code.  Touch with
// care: these helpers are validated against the canonical reference,
// not derived from first principles.

module ommlod_omm_utils;

uint32_t interleaveBits(uint32_t x, uint32_t y)
{
  x = (x & 0xffffu) | (y << 16);
  x = ((((x >> 8) & 0x0000ff00u) | ((x << 8) & ~0x0000ff00u)) & 0x00ffff00u) | (x & ~0x00ffff00u);
  x = ((((x >> 4) & 0x00f000f0u) | ((x << 4) & ~0x00f000f0u)) & 0x0ff00ff0u) | (x & ~0x0ff00ff0u);
  x = ((((x >> 2) & 0x0c0c0c0cu) | ((x << 2) & ~0x0c0c0c0cu)) & 0x3c3c3c3cu) | (x & ~0x3c3c3c3cu);
  x = ((((x >> 1) & 0x22222222u) | ((x << 1) & ~0x22222222u)) & 0x66666666u) | (x & ~0x66666666u);
  return x;
}

uint32_t prefixEor(uint32_t x)
{
  x ^= x >> 1;
  x ^= x >> 2;
  x ^= x >> 4;
  x ^= x >> 8;
  return x;
}

void quantizeBary(float u, float v, uint32_t level, out uint32_t iu, out uint32_t iv, out uint32_t iw)
{
  uint32_t      resolution = 1u << level;
  precise float fu         = u * float(resolution);
  precise float fv         = v * float(resolution);

  iu = uint32_t(fu);
  iv = uint32_t(fv);

  precise float uf = fu - float(iu);
  precise float vf = fv - float(iv);

  if(iu >= resolution)
    iu = resolution - 1u;
  if(iv >= resolution)
    iv = resolution - 1u;

  uint32_t iuv = iu + iv;

  if(iuv >= resolution)
    iu -= iuv - resolution + 1u;

  iw = ~(iu + iv);

  if(uf + vf > 1.0 && iuv < resolution - 1u)
    --iw;
}

uint32_t bary2index(uint32_t iu, uint32_t iv, uint32_t iw, uint32_t level)
{
  uint32_t b0 = ~(iu ^ iw);
  b0 &= ((1u << level) - 1u);

  uint32_t t  = (iu ^ iv) & b0;
  uint32_t f  = prefixEor(t);
  uint32_t b1 = ((f ^ iu) & ~b0) | t;

  return interleaveBits(b0, b1);
}

uint32_t extractEvenBits(uint32_t x)
{
  x &= 0x55555555;
  x = (x | (x >> 1)) & 0x33333333;
  x = (x | (x >> 2)) & 0x0f0f0f0f;
  x = (x | (x >> 4)) & 0x00ff00ff;
  x = (x | (x >> 8)) & 0x0000ffff;
  return x;
}

// Index at `level` of the micro-triangle containing barycentrics (u, v) =
// (b1, b2); inverse of micro2bary. Hit shaders call it at the fragment level F
// to address the 32-fragment sparse blocks.
public uint32_t bary2indexFromFloat(float u, float v, uint32_t level)
{
  uint32_t iu, iv, iw;
  quantizeBary(u, v, level, iu, iv, iw);
  return bary2index(iu, iv, iw, level);
}

void index2dbary(uint32_t index, out uint32_t u, out uint32_t v, out uint32_t w)
{
  uint32_t b0 = extractEvenBits(index);
  uint32_t b1 = extractEvenBits(index >> 1);

  uint32_t fx = prefixEor(b0);
  uint32_t fy = prefixEor(b0 & ~b1);

  uint32_t t = fy ^ b1;

  u = (fx & ~t) | (b0 & ~t) | (~b0 & ~fx & t);
  v = fy ^ b0;
  w = (~fx & ~t) | (b0 & ~t) | (~b0 & fx & t);
}

// Expand a 1D micro-triangle `index` into the three barycentric corners
// of that micro-triangle on the parent triangle.  `subdivisionLevel ==
// 0` is the trivial case (one micro-triangle == the parent triangle).
// The 64-bit `literal` mask encodes the canonical "x-flip" pattern;
// together with the per-row XOR of the iu/iv/iw parities in `yFlipped`,
// it implements the standard Vulkan/DirectX OMM micro-triangle layout.
// Shift counts are masked to 0..63: index reaches 4^level, and SPIR-V
// leaves 64-bit shifts by 64 or more undefined.
public
void micro2bary(uint32_t index, uint32_t subdivisionLevel, out float2 bary0, out float2 bary1, out float2 bary2)
{
  if(subdivisionLevel == 0)
  {
    bary0 = float2(0, 0);
    bary1 = float2(1, 0);
    bary2 = float2(0, 1);
    return;
  }

  uint32_t iu, iv, iw;
  index2dbary(index, iu, iv, iw);

  iu = iu & ((1 << subdivisionLevel) - 1);
  iv = iv & ((1 << subdivisionLevel) - 1);
  iw = iw & ((1 << subdivisionLevel) - 1);

  uint32_t yFlipped = (iu & 1) ^ (iv & 1) ^ (iw & 1) ^ 1;

  const uint64_t literal = (0x8888888888888888ull ^ 0xf000f000f000f000ull ^ 0xffff000000000000ull);

  uint32_t xFlipped = uint32_t(literal >> (index & 63u)) & 1;
  xFlipped ^= uint32_t(literal >> ((index >> 6) & 63u)) & 1;

  const float levelScale = asfloat((127u - subdivisionLevel) << 23);

  float du = 1.f * levelScale;
  float dv = 1.f * levelScale;

  float u = float(iu) * levelScale;
  float v = float(iv) * levelScale;

  bary0 = float2(u + xFlipped * du, v + yFlipped * dv);
  bary1 = float2(u + (1 - xFlipped) * du, v + yFlipped * dv);
  bary2 = float2(u + yFlipped * du, v + (1 - yFlipped) * dv);
}
