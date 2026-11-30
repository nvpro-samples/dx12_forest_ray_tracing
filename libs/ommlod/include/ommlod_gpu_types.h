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

/*
 * GPU struct layouts for the ommlod bake, compiled as C, C++, Slang and HLSL
 * from this one file; never duplicate a layout in a shader.  `__SLANG__`
 * (Slang) and `__HLSL_VERSION` (dxc) map ommlod_vec3 / ommlod_uint to
 * float3 / uint, otherwise to float[3] / uint32_t: 12 and 4 bytes with no
 * padding in every language, so the offsets match.  The HLSL bake reads the
 * structs with ByteAddressBuffer Load<T>, which uses this natural layout
 * (64-bit members 8-byte aligned, as in C).  The structs are plain C (no
 * namespace) because they are part of the C ABI.
 *
 * The runtime Slang compiler does not search the includer's directory, so
 * the app must add libs/ommlod/include to its Slang search paths; dxc needs
 * it on its include path (-I).  See INTEGRATION_NOTES.md for the bake
 * walkthrough.
 */

#ifndef OMMLOD_GPU_TYPES_H_
#define OMMLOD_GPU_TYPES_H_

/* -------------------------------------------------------------------------- */
/* Language bridge: vec3 / uint / uint64_t                                    */
/* -------------------------------------------------------------------------- */

#ifdef __SLANG__

typedef float3 ommlod_vec3;
typedef uint   ommlod_uint;
/* uint64_t is a Slang builtin */

#elif defined(__HLSL_VERSION)

/* uint64_t is an HLSL builtin; the sized uint32_t / int32_t names the bake
   kernel uses need -enable-16bit-types. */
typedef float3 ommlod_vec3;
typedef uint   ommlod_uint;

#else /* C / C++ */

#ifdef __cplusplus
#include <cstdint>
#else
#include <stdint.h>
#endif

typedef float    ommlod_vec3[3];
typedef uint32_t ommlod_uint;

#endif /* __SLANG__ / __HLSL_VERSION */

/* -------------------------------------------------------------------------- */
/* Bake dispatch and TLAS constants                                           */
/*                                                                            */
/* Preprocessor-only so the same definitions serve C, C++, Slang and HLSL.    */
/* -------------------------------------------------------------------------- */

/* Threads per compute workgroup of the bake shader: `[numthreads(            */
/* OMMLOD_BAKE_GROUP_SIZE, 1, 1)]`.  The host recorders size the dispatch     */
/* from ommlod_GpuOmmBakeConstants, whose subdivisionLevel is the micromap    */
/* level F + S (ommlod_OmmDesc::subdivisionLevel is F):                       */
/*     fragmentSubdiv = subdivisionLevel - superSampleSubdivisionLevel        */
/*     fragmentCount  = 1u << (2u * fragmentSubdiv)                           */
/*     dispatchX      = ceil(fragmentCount / OMMLOD_BAKE_GROUP_SIZE)          */
/*     dispatchY      = ommCount, in chunks of at most 65535                  */
/*     dispatchZ      = 1                                                     */
/* The shader requires 32-lane subgroups: each wave allocates one sparse      */
/* block of 32 fragments from its ballot.  Where the device's subgroup size   */
/* differs, create the Vulkan pipeline with a required subgroup size of 32    */
/* (VkPipelineShaderStageRequiredSubgroupSizeCreateInfo); the HLSL kernel     */
/* declares [WaveSize(32)].                                                   */
#define OMMLOD_BAKE_GROUP_SIZE 96

/* Highest micromap subdivision level the library emits or accepts (the Vulkan 2-state limit). */
#define OMMLOD_MAX_SUBDIVISION_LEVEL 12

/* Highest super-sample level S: the bake keeps the 4^S sub-sample opacity    */
/* bits of a fragment in one 32-bit mask.                                     */
#define OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL 2

/* TLAS instance masks written by ommlod_computeBakeInstances and used as     */
/* TraceRayInline masks by the bake shader: the coverage rays and the         */
/* reference AO ray hit the source instances only; the proxy-mesh AO ray hits */
/* the proxy target instance only.                                            */
#define OMMLOD_BAKE_MASK_SOURCE 0x1
#define OMMLOD_BAKE_MASK_TARGET 0x2

/* -------------------------------------------------------------------------- */
/* ommlod_GpuOmmSparseData packing                                            */
/*                                                                            */
/* nrmMtrl = octantNormal(2 x OMMLOD_SPARSE_NORMAL_BITS bits)                 */
/*         | materialOffset << OMMLOD_SPARSE_MATERIAL_SHIFT                   */
/* uvAo    = quantized u | quantized v << OMMLOD_SPARSE_UV_V_SHIFT             */
/*         | quantized ao << OMMLOD_SPARSE_AO_SHIFT                           */
/* where u, v in [0,1] scale to OMMLOD_SPARSE_UV_MASK and the relative AO in  */
/* [0, OMMLOD_SPARSE_AO_SCALE] scales to OMMLOD_SPARSE_AO_MASK.  Written by   */
/* `encodeOmmSparseData` in the bake shaders (.slang, .hlsl) and the CPU     */
/* bake; every consumer decoder (the in-tree GLSL one lives in                */
/* shaders/scene/scene_shaderio.h) must use the same values.                  */
#define OMMLOD_SPARSE_NORMAL_BITS 14
#define OMMLOD_SPARSE_NORMAL_MASK 0xFFFFFFF
#define OMMLOD_SPARSE_MATERIAL_SHIFT 28
#define OMMLOD_SPARSE_UV_MASK 0xFFF
#define OMMLOD_SPARSE_UV_V_SHIFT 12
#define OMMLOD_SPARSE_AO_MASK 0xFF
#define OMMLOD_SPARSE_AO_SHIFT 24
#define OMMLOD_SPARSE_AO_SCALE 4

/* -------------------------------------------------------------------------- */
/* C linkage guard                                                            */
/* -------------------------------------------------------------------------- */

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------- */
/* Structures                                                                 */
/*                                                                            */
/* The fields on these structs are written by the host helpers in             */
/* `ommlod.h` (`ommlod_fillOmmBakeTargets`, `ommlod_fillOmmBakeParams`)        */
/* and read back by the bake shaders (`shaders/ommlod_omm_bake.slang`, and    */
/* `shaders/ommlod_omm_bake.hlsl` for Direct3D 12).                           */
/* -------------------------------------------------------------------------- */

/*
 * Per-target baking descriptor: a single micromap projection target (front or
 * back side of a card triangle) in the common bake coordinate frame.
 *
 * `t` and `b` are not free: the bake shader stores every sampled shading normal
 * as its components along (t, b, n), and the renderer must reproduce that frame
 * to decode it.  The frame is therefore the triangle's own edge frame --
 * t = normalize(v1 - v0), n = normalize(cross(v1 - v0, v2 - v0)),
 * b = cross(n, t), negated wholesale for the back face -- because that is the
 * only frame the renderer can rebuild after the proxy geometry has been moved.
 * The LOD group merge bakes a per-mesh transform into the proxy vertices and
 * keeps the OMM indices, so the decoder's edges carry that transform and its
 * frame comes out transformed with them.  A frame derived from `n` alone (Duff
 * et al. and similar) is not covariant that way and would decode every merged
 * or rotated proxy with a twist around `n`.
 *
 * This makes the vertex order part of the format: the renderer must see v0, v1,
 * v2 in the order the bake did.  The reference app's decoder,
 * `lookUpOmmSparseData` in its shaders/forest/omm_sparse_data_utils.h, is the
 * matching side (INTEGRATION_NOTES.md, Phase 6).
 */
struct ommlod_GpuOmmTarget
{
  ommlod_vec3 v0;               /* triangle corner 0 in bake space           */
  float       d;                /* signed plane distance: dot(v0, n)         */
  ommlod_vec3 v1;               /* triangle corner 1                         */
  ommlod_uint pad;              /* reserved; keep zero                       */
  ommlod_vec3 v2;               /* triangle corner 2                         */
  ommlod_uint backside;         /* 0 = front face, 1 = back face             */
  ommlod_vec3 n;                /* plane (shading) normal                    */
  ommlod_uint group;            /* OBB leaf group (ommlod_OmmDesc::groupIndex) */
  ommlod_vec3 t;                /* tangent:   edge frame, see note above     */
  float       distanceRangeMin; /* near clip along -n for ray marching       */
  ommlod_vec3 b;                /* bitangent: edge frame, see note above     */
  float       distanceRangeMax; /* far clip along -n for ray marching        */
};

/*
 * Per-OMM GPU dispatch parameters: one struct per parameter slot (front/back).
 */
struct ommlod_GpuOmmBakeParams
{
  ommlod_uint firstTarget;
  ommlod_uint thisTarget;
  ommlod_uint lastTarget;
  ommlod_uint targetsPerPlane;

  ommlod_uint micromapGeometry;
  ommlod_uint firstInstanceIndex;
  ommlod_uint group;
  ommlod_uint baseMaterialIndex;

  ommlod_uint subdivisionLevel;
  ommlod_uint pad;
  uint64_t    opacityDataAddress;

  float    modelRadius;
  float    pad1; /* reserved; keep zero */
  uint64_t targetsAddress;

  uint64_t sparseDataAllocatorAddress;
  uint64_t materialIndexAddress;

  uint64_t perMicromapGeometryGroupOffsetsAddress;
  uint64_t perMicromapGeometryGroupOffsetStartAddress;

  uint64_t sourceTriangleGroupAddress;
  uint64_t groupInstanceOffsetsAddress;

  uint64_t sparseBlockBufferAddress;
  uint64_t sparseDataBufferAddress;
};

/* Compact packed opacity sample (two 32-bit words); see the OMMLOD_SPARSE_*
   constants above for the bit layout. */
struct ommlod_GpuOmmSparseData
{
  ommlod_uint nrmMtrl; /* 28-bit octant-packed normal | 4-bit material offset */
  ommlod_uint uvAo;    /* 12+12-bit UV | 8-bit relative AO                    */
};

/* One sparse bitmask block (32 fragments of one OMM). */
struct ommlod_GpuOmmSparseBlock
{
  ommlod_uint baseIndex;
  ommlod_uint bitmask;
};

/*
 * Push-constant / root-constant block passed every dispatch.
 * See ommlod_vk.h / ommlod_dx12.h for how this is bound per API.
 */
struct ommlod_GpuOmmBakeConstants
{
  uint64_t paramsBufferAddress;
  uint64_t sceneAddress;
  uint64_t tlasAddress; /* BDA of the bake TLAS; the shader synthesizes a   */
                        /* RaytracingAccelerationStructure from it, so no   */
                        /* TLAS descriptor is bound.                        */

  ommlod_uint subdivisionLevel;            /* per-batch max level; the recorder derives dispatch X from it */
  ommlod_uint superSampleSubdivisionLevel; /* must be <= subdivisionLevel        */
  ommlod_uint passIndex;                   /* 0 = opacity bits, 1 = sparse data  */
  ommlod_uint ommCount;                    /* number of params (= dispatch Y)    */
};

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* OMMLOD_GPU_TYPES_H_ */
