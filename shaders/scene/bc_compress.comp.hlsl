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
 * GPU compute shader: BC1 / BC3 / BC4 / BC5 block compression.
 *
 * Update cadence: ONE-SHOT bake invoked when material textures (plants,
 * terrain, scattered objects, aircraft) and the terrain albedo / normal maps
 * are compressed at load time. Not part of the per-frame
 * pipeline. Dispatcher: SceneDx12 (src/scene/scene_dx12.cpp).
 *
 * Each thread processes one 4x4 pixel block, reading from a source image
 * (texel fetch at a specified mip level) and writing compressed block data
 * to a buffer. The host then copies the buffer into the compressed texture
 * with CopyTextureRegion.
 *
 *   BC1 (DXT1):    8 bytes/block = 2 uint32 (color block only).
 *   BC3 (DXT5):   16 bytes/block = 4 uint32 (alpha block + BC1 color).
 *   BC4 (RGTC1):   8 bytes/block = 2 uint32 (single-channel R).
 *   BC5 (RGTC2):  16 bytes/block = 4 uint32 (two single-channel blocks R+G).
 */

// Heap-only pipeline: the host pushes the source image's heap slot + the
// output buffer's address through BcCompressPush
// (shaders/scene/bc_compress_shaderio.h, shared with SceneDx12).

#include "shaderio_core.h"
#include "heap_resources.h"
#include "scene/bc_compress_shaderio.h"

PUSH_DATA(BcCompressPush, pc);

uint32_t packRGB565(vec3 c)
{
  uvec3 q = uvec3(clamp(c * vec3(31.0, 63.0, 31.0) + 0.5, vec3(0.0, 0.0, 0.0), vec3(31.0, 63.0, 31.0)));
  return (q.r << 11) | (q.g << 5) | q.b;
}

vec3 unpackRGB565(uint32_t p)
{
  return vec3(float((p >> 11) & 0x1Fu) / 31.0, float((p >> 5) & 0x3Fu) / 63.0, float(p & 0x1Fu) / 31.0);
}

vec3 encodeLinearToSrgb(vec3 linearRgb)
{
  linearRgb   = clamp(linearRgb, vec3(0.0, 0.0, 0.0), vec3(1.0, 1.0, 1.0));
  bvec3 isLow = lessThanEqual(linearRgb, vec3(0.0031308, 0.0031308, 0.0031308));
  vec3  low   = 12.92 * linearRgb;
  vec3  high  = 1.055 * pow(linearRgb, vec3(1.0 / 2.4, 1.0 / 2.4, 1.0 / 2.4)) - 0.055;
  return select(isLow, low, high);
}

// Compress 16 scalar values into a BC4-style block (8 bytes = 2 uint32).
// Values are expected in [0, 1].
uvec2 compressSingleChannelBlock(float values[16])
{
  float vMin = 1.0, vMax = 0.0;
  for(int32_t i = 0; i < 16; i++)
  {
    vMin = min(vMin, values[i]);
    vMax = max(vMax, values[i]);
  }

  uint32_t a0 = uint32_t(vMax * 255.0 + 0.5);
  uint32_t a1 = uint32_t(vMin * 255.0 + 0.5);

  if(a0 == a1)
  {
    if(a0 < 255u)
      a0++;
    else
      a1--;
  }

  float aRange = float(a0) - float(a1);

  uint32_t idxLow = 0u, idxHigh = 0u;
  for(int32_t i = 0; i < 8; i++)
  {
    uint32_t a   = uint32_t(values[i] * 255.0 + 0.5);
    float    t   = clamp(float(a0 - a) / aRange, 0.0, 1.0);
    uint32_t lvl = uint32_t(t * 7.0 + 0.5);
    uint32_t idx = (lvl == 0u) ? 0u : ((lvl == 7u) ? 1u : lvl + 1u);
    idxLow |= idx << (i * 3);
  }
  for(int32_t i = 0; i < 8; i++)
  {
    uint32_t a   = uint32_t(values[i + 8] * 255.0 + 0.5);
    float    t   = clamp(float(a0 - a) / aRange, 0.0, 1.0);
    uint32_t lvl = uint32_t(t * 7.0 + 0.5);
    uint32_t idx = (lvl == 0u) ? 0u : ((lvl == 7u) ? 1u : lvl + 1u);
    idxHigh |= idx << (i * 3);
  }

  uint32_t word0 = a0 | (a1 << 8) | ((idxLow & 0xFFFFu) << 16);
  uint32_t word1 = (idxLow >> 16) | (idxHigh << 8);
  return uvec2(word0, word1);
}

COMPUTE_ENTRY(main, BC_COMPRESS_WORKGROUP_SIZE, BC_COMPRESS_WORKGROUP_SIZE, 1)
{
  uint32_t bx      = gl_GlobalInvocationID.x;
  uint32_t by      = gl_GlobalInvocationID.y;
  uint32_t bCountY = (pc.texHeight + 3u) >> 2;

  if(bx >= pc.blocksX || by >= bCountY)
    return;

  const uint32_t compressionMode = pc.compressionMode;

  // Read 4x4 texel block, clamping at image edges
  vec4 texels[16];
  for(int32_t j = 0; j < 4; j++)
    for(int32_t i = 0; i < 4; i++)
    {
      ivec2 coord =
          min(ivec2(int32_t(bx) * 4 + i, int32_t(by) * 4 + j), ivec2(int32_t(pc.texWidth) - 1, int32_t(pc.texHeight) - 1));
      texels[j * 4 + i] = HEAP_TEX_FETCH_2D(pc.srcImageSlot, coord, pc.mipLevel);
    }

  // ===================== Single-channel blocks (BC3 alpha / BC4 / BC5) ====
  uvec2 block0 = uvec2(0u, 0u);
  uvec2 block1 = uvec2(0u, 0u);

  if(compressionMode >= BC_COMPRESS_MODE_BC3)
  {
    float channel[16];
    for(int32_t i = 0; i < 16; i++)
      channel[i] = (compressionMode == BC_COMPRESS_MODE_BC3) ? texels[i].a : texels[i].r;
    block0 = compressSingleChannelBlock(channel);

    if(compressionMode == BC_COMPRESS_MODE_BC5)
    {
      for(int32_t i = 0; i < 16; i++)
        channel[i] = texels[i].g;
      block1 = compressSingleChannelBlock(channel);
    }
  }

  // ===================== BC1 color block (8 bytes) =====================
  uint32_t colorWord    = 0u;
  uint32_t colorIndices = 0u;

  if(compressionMode <= BC_COMPRESS_MODE_BC3)
  {
    vec3 colorTexels[16];
    for(int32_t i = 0; i < 16; i++)
      colorTexels[i] = (pc.srgbColor != 0u) ? encodeLinearToSrgb(texels[i].rgb) : texels[i].rgb;

    vec3 cMin = vec3(1.0, 1.0, 1.0), cMax = vec3(0.0, 0.0, 0.0);
    for(int32_t i = 0; i < 16; i++)
    {
      cMin = min(cMin, colorTexels[i]);
      cMax = max(cMax, colorTexels[i]);
    }

    uint32_t c0 = packRGB565(cMax);
    uint32_t c1 = packRGB565(cMin);

    if(c0 < c1)
    {
      uint32_t tmp = c0;
      c0           = c1;
      c1           = tmp;
    }
    if(c0 == c1)
    {
      if(c0 < 0xFFFFu)
        c0++;
      else
        c1--;
    }

    vec3 ep0 = unpackRGB565(c0);
    vec3 ep1 = unpackRGB565(c1);

    vec3 palette[4];
    palette[0] = ep0;
    palette[1] = ep1;
    palette[2] = (2.0 * ep0 + ep1) / 3.0;
    palette[3] = (ep0 + 2.0 * ep1) / 3.0;

    for(int32_t i = 0; i < 16; i++)
    {
      vec3     tc      = colorTexels[i];
      float    bestD   = 1e30;
      uint32_t bestIdx = 0u;
      for(uint32_t j = 0u; j < 4u; j++)
      {
        vec3  diff = tc - palette[j];
        float d    = dot(diff, diff);
        if(d < bestD)
        {
          bestD   = d;
          bestIdx = j;
        }
      }
      colorIndices |= bestIdx << (i * 2);
    }

    colorWord = c0 | (c1 << 16);
  }

  // ===================== Write output =====================
  uint32_t       blockIdx = by * pc.blocksX + bx;
  const uint64_t outAddr  = pc.outputBufferAddress;

  if(compressionMode == BC_COMPRESS_MODE_BC3)
  {
    // BC3: alpha block + color block (4 uint32)
    uint32_t off = blockIdx * 4u;
    SHIO_STORE(U32Buffer, outAddr, off + 0, block0.x);
    SHIO_STORE(U32Buffer, outAddr, off + 1, block0.y);
    SHIO_STORE(U32Buffer, outAddr, off + 2, colorWord);
    SHIO_STORE(U32Buffer, outAddr, off + 3, colorIndices);
  }
  else if(compressionMode == BC_COMPRESS_MODE_BC4)
  {
    // BC4: single-channel block only (2 uint32)
    uint32_t off = blockIdx * 2u;
    SHIO_STORE(U32Buffer, outAddr, off + 0, block0.x);
    SHIO_STORE(U32Buffer, outAddr, off + 1, block0.y);
  }
  else if(compressionMode == BC_COMPRESS_MODE_BC5)
  {
    // BC5: two independent single-channel blocks (4 uint32)
    uint32_t off = blockIdx * 4u;
    SHIO_STORE(U32Buffer, outAddr, off + 0, block0.x);
    SHIO_STORE(U32Buffer, outAddr, off + 1, block0.y);
    SHIO_STORE(U32Buffer, outAddr, off + 2, block1.x);
    SHIO_STORE(U32Buffer, outAddr, off + 3, block1.y);
  }
  else
  {
    // BC1: color block only (2 uint32)
    uint32_t off = blockIdx * 2u;
    SHIO_STORE(U32Buffer, outAddr, off + 0, colorWord);
    SHIO_STORE(U32Buffer, outAddr, off + 1, colorIndices);
  }
}
