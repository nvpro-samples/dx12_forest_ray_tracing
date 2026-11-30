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

// Heap-resources declarations.
//
// Lives at shaders/ root for the same reason as shaderio_core.h: shaders in
// every module pull it in by bare name, and it owns no per-module data. Host
// (C++) code never includes this header.
//
// Images and samplers are reached through the Shader Model 6.6
// ResourceDescriptorHeap[] / SamplerDescriptorHeap[]. Slots come from
// dx12::DescriptorHeapManager (acquireImageSlot for storage images,
// acquireSlots for sampled-only images, SamplerPool for samplers) and travel
// to the shader in push data or a shader I/O struct; a storage image's slot
// is the SRV of its nvdx12::ImageSlot (docs/DX12_PORTING_GUIDE.md section 3).
// HEAP_SRV / HEAP_UAV / HEAP_SAMPLER from nvdx12/shaders/bindless.h read the
// pair; the macros below type the accesses.
//
// Every heap-bound image read/write goes through these macros so the
// expansion can be changed in one place. The UAV format comes from the
// descriptor, so one macro family serves every format; the `_array` argument
// of the RW macros is a format tag for the reader (see below).

#ifndef HEAP_RESOURCES_H
#define HEAP_RESOURCES_H

#ifndef __cplusplus

#include <nvdx12/shaders/bindless.h>  // HEAP_SRV, HEAP_UAV, HEAP_SAMPLER

// Format tags for the `_array` argument of the HEAP_IMG_*_RW macros. They
// name the format a call site reads the image as; the descriptor carries the
// actual format, so the tag does not take part in the expansion.
#define heapStorageImages2D_rgba16f 0
#define heapStorageImages2D_r32f 0
#define heapStorageImages3D_rgba16f 0

// ---------------------------------------------------------------------------
// Storage images (the pair's UAV)
// ---------------------------------------------------------------------------
#define HEAP_IMG_STORE_WO(_slot, _coord, _val) heapImageStore2D((_slot), (_coord), (_val))
#define HEAP_IMG_STORE_WO_3D(_slot, _coord, _val) heapImageStore3D((_slot), (_coord), (_val))
#define HEAP_IMG_SIZE_WO(_slot) heapImageSize2D(_slot)

// Read+write storage images; `_array` is a format tag (see above).
#define HEAP_IMG_LOAD_RW(_array, _slot, _coord) heapImageLoad2D((_slot), (_coord))
#define HEAP_IMG_STORE_RW(_array, _slot, _coord, _val) heapImageStore2D((_slot), (_coord), (_val))
#define HEAP_IMG_SIZE_RW(_array, _slot) heapImageSize2D(_slot)
#define HEAP_IMG_LOAD_RW_3D(_array, _slot, _coord) heapImageLoad3D((_slot), (_coord))
#define HEAP_IMG_STORE_RW_3D(_array, _slot, _coord, _val) heapImageStore3D((_slot), (_coord), (_val))

float4 heapImageLoad2D(uint slot, int2 coord)
{
  RWTexture2D<float4> img = HEAP_UAV(slot);
  return img[coord];
}
void heapImageStore2D(uint slot, int2 coord, float4 value)
{
  RWTexture2D<float4> img = HEAP_UAV(slot);
  img[coord]              = value;
}
int2 heapImageSize2D(uint slot)
{
  RWTexture2D<float4> img = HEAP_UAV(slot);
  uint w, h;
  img.GetDimensions(w, h);
  return int2(w, h);
}
float4 heapImageLoad3D(uint slot, int3 coord)
{
  RWTexture3D<float4> img = HEAP_UAV(slot);
  return img[coord];
}
void heapImageStore3D(uint slot, int3 coord, float4 value)
{
  RWTexture3D<float4> img = HEAP_UAV(slot);
  img[coord]              = value;
}
// Single-channel storage images (R32F depth, R16F local exposure).
float heapImageLoad2D_r(uint slot, int2 coord)
{
  RWTexture2D<float> img = HEAP_UAV(slot);
  return img[coord];
}
void heapImageStore2D_r(uint slot, int2 coord, float value)
{
  RWTexture2D<float> img = HEAP_UAV(slot);
  img[coord]             = value;
}

// ---------------------------------------------------------------------------
// Sampled images + samplers
// ---------------------------------------------------------------------------
#define HEAP_TEX_SAMPLE_2D(_texSlot, _samSlot, _uv) heapTexSample2D((_texSlot), (_samSlot), (_uv))
#define HEAP_TEX_SAMPLE_LOD_2D(_texSlot, _samSlot, _uv, _lod) heapTexSampleLod2D((_texSlot), (_samSlot), (_uv), (_lod))
#define HEAP_TEX_SAMPLE_GRAD_2D(_texSlot, _samSlot, _uv, _dx, _dy) heapTexSampleGrad2D((_texSlot), (_samSlot), (_uv), (_dx), (_dy))
#define HEAP_TEX_FETCH_2D(_texSlot, _coord, _lod) heapTexFetch2D((_texSlot), (_coord), (_lod))
#define HEAP_TEX_SIZE_2D(_texSlot, _lod) heapTexSize2D((_texSlot), (_lod))
#define HEAP_TEX_LEVELS_2D(_texSlot) heapTexLevels2D(_texSlot)
#define HEAP_UTEX_SAMPLE_2D(_texSlot, _samSlot, _uv) heapUTexSample2D((_texSlot), (_samSlot), (_uv))
#define HEAP_UTEX_FETCH_2D(_texSlot, _coord) heapUTexFetch2D((_texSlot), (_coord))
#define HEAP_UTEX_SIZE_2D(_texSlot, _samSlot) heapUTexSize2D(_texSlot)
#define HEAP_TEX_SAMPLE_3D(_texSlot, _samSlot, _uvw) heapTexSample3D((_texSlot), (_samSlot), (_uvw))
#define HEAP_TEX_SAMPLE_LOD_3D(_texSlot, _samSlot, _uvw, _lod)                                                         \
  heapTexSampleLod3D((_texSlot), (_samSlot), (_uvw), (_lod))
#define HEAP_TEX_FETCH_3D(_texSlot, _coord, _lod) heapTexFetch3D((_texSlot), (_coord), (_lod))

float4 heapTexSample2D(uint texSlot, uint samSlot, float2 uv)
{
  Texture2D<float4> tex = HEAP_SRV(texSlot);
  SamplerState      sam = HEAP_SAMPLER(samSlot);
  return tex.SampleLevel(sam, uv, 0.0);  // compute and RT have no implicit derivatives
}
float4 heapTexSampleLod2D(uint texSlot, uint samSlot, float2 uv, float lod)
{
  Texture2D<float4> tex = HEAP_SRV(texSlot);
  SamplerState      sam = HEAP_SAMPLER(samSlot);
  return tex.SampleLevel(sam, uv, lod);
}
float4 heapTexSampleGrad2D(uint texSlot, uint samSlot, float2 uv, float2 ddxUv, float2 ddyUv)
{
  Texture2D<float4> tex = HEAP_SRV(texSlot);
  SamplerState      sam = HEAP_SAMPLER(samSlot);
  return tex.SampleGrad(sam, uv, ddxUv, ddyUv);
}
float4 heapTexFetch2D(uint texSlot, int2 coord, int lod)
{
  Texture2D<float4> tex = HEAP_SRV(texSlot);
  return tex.Load(int3(coord, lod));
}
int2 heapTexSize2D(uint texSlot, int lod)
{
  Texture2D<float4> tex = HEAP_SRV(texSlot);
  uint w, h, levels;
  tex.GetDimensions(uint(lod), w, h, levels);
  return int2(w, h);
}
int heapTexLevels2D(uint texSlot)
{
  Texture2D<float4> tex = HEAP_SRV(texSlot);
  uint w, h, levels;
  tex.GetDimensions(0, w, h, levels);
  return int(levels);
}
uint4 heapUTexSample2D(uint texSlot, uint samSlot, float2 uv)
{
  // Integer textures cannot be filtered: nearest texel of the clamped uv, as
  // the clamp-to-edge sampler every caller passes (the terrain material map) gives.
  Texture2D<uint4> tex = HEAP_SRV(texSlot);
  uint w, h;
  tex.GetDimensions(w, h);
  int2 coord = int2(min(floor(saturate(uv) * float2(w, h)), float2(w, h) - 1.0));
  return tex.Load(int3(coord, 0));
}
uint4 heapUTexFetch2D(uint texSlot, int2 coord)
{
  Texture2D<uint4> tex = HEAP_SRV(texSlot);
  return tex.Load(int3(coord, 0));
}
int2 heapUTexSize2D(uint texSlot)
{
  Texture2D<uint4> tex = HEAP_SRV(texSlot);
  uint w, h;
  tex.GetDimensions(w, h);
  return int2(w, h);
}
float4 heapTexSample3D(uint texSlot, uint samSlot, float3 uvw)
{
  Texture3D<float4> tex = HEAP_SRV(texSlot);
  SamplerState      sam = HEAP_SAMPLER(samSlot);
  return tex.SampleLevel(sam, uvw, 0.0);
}
float4 heapTexSampleLod3D(uint texSlot, uint samSlot, float3 uvw, float lod)
{
  Texture3D<float4> tex = HEAP_SRV(texSlot);
  SamplerState      sam = HEAP_SAMPLER(samSlot);
  return tex.SampleLevel(sam, uvw, lod);
}
float4 heapTexFetch3D(uint texSlot, int3 coord, int lod)
{
  Texture3D<float4> tex = HEAP_SRV(texSlot);
  return tex.Load(int4(coord, lod));
}

#endif  // !__cplusplus

#endif  // HEAP_RESOURCES_H
