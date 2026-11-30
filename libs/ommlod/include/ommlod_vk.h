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
 * Header-only Vulkan bake adapter: the Vulkan calls compile in the app's
 * translation unit with the app's loader, so the core library has no Vulkan
 * dependency.
 *
 * The app compiles shaders/ommlod_omm_bake.slang and owns the pipeline and
 * optional layout; the context only remembers those handles.  The shader
 * binds no descriptors (buffers and the TLAS arrive as device addresses in
 * ommlod_GpuOmmBakeConstants).  create / destroy manage the context;
 * recordBake records one subdivision level of a bake pass.  Record into a
 * command buffer from one thread at a time, as Vulkan requires.
 *
 * The bake shader needs 32-lane subgroups (a sparse block covers 32
 * fragments and one subgroup ballot) and SPIR-V cannot express that, so the
 * compute stage must chain a VkPipelineShaderStageRequiredSubgroupSizeCreateInfo
 * with requiredSubgroupSize = 32 (Vulkan 1.3 subgroupSizeControl, 32 within
 * [minSubgroupSize, maxSubgroupSize] and VK_SHADER_STAGE_COMPUTE_BIT in
 * requiredSubgroupSizeStages) unless the device's subgroup size already is 32.
 * INTEGRATION_NOTES.md (Phases 3-4) has the full sequence.
 */

#ifndef OMMLOD_VK_H_
#define OMMLOD_VK_H_

#include "ommlod_gpu_types.h"

/* Vulkan types must be available.  If the app uses volk or another loader,
   include that header *before* this one.  Otherwise we fall back to the
   standard Vulkan header.

   Heap-only mode calls vkCmdPushDataEXT, which the standard vulkan-1 import
   library does not export.  The call is compiled only when the headers define
   VK_EXT_descriptor_heap and the build defines VK_NO_PROTOTYPES (volk, or your
   own dispatch); otherwise, or with OMMLOD_VK_NO_PUSH_DATA, heap-only mode
   returns -1. */
#ifndef VK_VERSION_1_0
#include <vulkan/vulkan.h>
#endif

#if defined(VK_EXT_descriptor_heap) && defined(VK_NO_PROTOTYPES) && !defined(OMMLOD_VK_NO_PUSH_DATA)
#define OMMLOD_VK_HAS_PUSH_DATA 1
#else
#define OMMLOD_VK_HAS_PUSH_DATA 0
#endif

#include <stdlib.h>

/*
 * Tiny POD context: the adapter does NOT own any Vulkan object.  It only
 * memoizes the two app-created handles so `recordBake` can bind them
 * without an extra parameter at every call site.
 */
struct ommlod_VkBakeContext
{
  VkPipelineLayout pipelineLayout;
  VkPipeline       pipeline;
};

/*
 * Allocate and initialize a bake context that wraps the app's compute
 * pipeline (+ optional layout).
 *
 * Modes:
 *   - Push-constant mode: `layout` is the VkPipelineLayout used to
 *     create the pipeline (carries the push-constant range).
 *     `recordBake` then uses `vkCmdPushConstants`.
 *   - Heap-only mode: `layout == VK_NULL_HANDLE`.  The pipeline must
 *     have been created with VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT.
 *     `recordBake` then uses `vkCmdPushDataEXT` (requires
 *     VK_EXT_descriptor_heap to be enabled by the app and exposed by
 *     its Vulkan loader).
 *
 * Ownership: returned pointer is heap-allocated by malloc().  Release
 *            with ommlod_vk_destroyBakeContext (and only that).  The
 *            adapter does NOT take ownership of `pipeline`/`layout` -
 *            the app is responsible for destroying those.
 * Pairing:   create / destroy.
 *
 * Returns NULL if `pipeline` is VK_NULL_HANDLE, or if malloc fails (so
 * the caller can detect both invalid input and OOM with a single null
 * check).  `layout == VK_NULL_HANDLE` is valid (heap-only mode).
 */
static inline struct ommlod_VkBakeContext* ommlod_vk_createBakeContext(VkPipeline pipeline, VkPipelineLayout layout)
{
  if(!pipeline)
    return NULL;

  struct ommlod_VkBakeContext* ctx = (struct ommlod_VkBakeContext*)malloc(sizeof(struct ommlod_VkBakeContext));
  if(!ctx)
    return NULL;

  ctx->pipeline       = pipeline;
  ctx->pipelineLayout = layout;
  return ctx;
}

/*
 * Release a context allocated by ommlod_vk_createBakeContext.  Safe to
 * call with NULL (no-op).  Does not touch the wrapped Vulkan handles.
 */
static inline void ommlod_vk_destroyBakeContext(struct ommlod_VkBakeContext* ctx)
{
  free(ctx);
}

/*
 * Record one subdivision level of a bake pass into `cmd` (one or more
 * dispatches).
 *
 * Dispatch shape (matches the [numthreads(OMMLOD_BAKE_GROUP_SIZE, 1, 1)]
 * declaration in `ommlod_omm_bake.slang`; see ommlod_gpu_types.h), from
 * `constants`, whose subdivisionLevel is the micromap level F + S:
 *     fragmentSubdiv = subdivisionLevel - superSampleSubdivisionLevel
 *     fragmentCount  = 1u << (2u * fragmentSubdiv)
 *     dispatchX      = ceil(fragmentCount / OMMLOD_BAKE_GROUP_SIZE)
 *     dispatchY      = ommCount, split into dispatches of at most 65535
 *     dispatchZ      = 1
 *
 * Caller responsibilities:
 *   - In both modes `constants->tlasAddress` must hold the device
 *     address of the bake TLAS; the shader binds no TLAS descriptor.
 *   - Push-constant mode (`ctx->pipelineLayout != VK_NULL_HANDLE`):
 *     `pipelineLayout` must carry a push-constant range covering
 *     `ommlod_GpuOmmBakeConstants`.
 *   - Heap-only mode (`ctx->pipelineLayout == VK_NULL_HANDLE`): the
 *     caller must have bound its descriptor heaps to `cmd`.  The
 *     adapter pushes the constants through `vkCmdPushDataEXT` (which
 *     does not require a pipeline layout).
 *
 * Pre-conditions:
 *   - `ctx` non-NULL with non-NULL `pipeline` (`pipelineLayout` is
 *     mode-dependent; see above).
 *   - `constants` non-NULL.
 *   - `constants->subdivisionLevel >= constants->superSampleSubdivisionLevel`
 *     (unsigned subtraction would otherwise underflow into ~0u and blow
 *     up the dispatch; this guard mirrors `ommlod_computeOmmBakeSetup`'s
 *     -2 error so CPU and GPU sides agree).
 *   - `constants->subdivisionLevel <= OMMLOD_MAX_SUBDIVISION_LEVEL`
 *     (mirrors `ommlod_computeOmmBakeSetup`'s -3 error).
 *   - `constants->superSampleSubdivisionLevel <=
 *     OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL` (mirrors the -4 error).
 *
 * Pairing: none (action verb).
 *
 * Error contract:
 *    0   on success (including the no-op `ommCount == 0` case, which
 *        skips the dispatch entirely).
 *   -1   on null/invalid arguments, or heap-only mode in a build without
 *        vkCmdPushDataEXT (OMMLOD_VK_HAS_PUSH_DATA == 0, see above).
 *   -2   on subdivision-level underflow.
 *   -3   on a subdivision level above OMMLOD_MAX_SUBDIVISION_LEVEL.
 *   -4   on a super-sample level above
 *        OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL.
 */
static inline int32_t ommlod_vk_recordBake(struct ommlod_VkBakeContext* ctx, VkCommandBuffer cmd, const struct ommlod_GpuOmmBakeConstants* constants)
{
  if(!ctx || !ctx->pipeline || !constants)
    return -1;
#if !OMMLOD_VK_HAS_PUSH_DATA
  if(ctx->pipelineLayout == VK_NULL_HANDLE)
    return -1;
#endif
  if(constants->subdivisionLevel < constants->superSampleSubdivisionLevel)
    return -2;
  if(constants->subdivisionLevel > OMMLOD_MAX_SUBDIVISION_LEVEL)
    return -3;
  if(constants->superSampleSubdivisionLevel > OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL)
    return -4;
  if(constants->ommCount == 0)
    return 0;

  uint32_t fragSubdiv    = constants->subdivisionLevel - constants->superSampleSubdivisionLevel;
  uint32_t fragmentCount = 1u << (2u * fragSubdiv);
  uint32_t dispatchX     = (fragmentCount + (OMMLOD_BAKE_GROUP_SIZE - 1u)) / OMMLOD_BAKE_GROUP_SIZE;

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipeline);

  /* Vulkan guarantees only 65535 groups along Y: dispatch in chunks, advancing the params address the shader indexes by dispatchThreadID.y. */
  const uint32_t                    maxDispatchY = 65535u;
  struct ommlod_GpuOmmBakeConstants chunk        = *constants;
  for(uint32_t first = 0; first < constants->ommCount; first += maxDispatchY)
  {
    uint32_t dispatchY = constants->ommCount - first;
    if(dispatchY > maxDispatchY)
      dispatchY = maxDispatchY;

    chunk.paramsBufferAddress = constants->paramsBufferAddress + (uint64_t)first * sizeof(struct ommlod_GpuOmmBakeParams);
    chunk.ommCount = dispatchY;

    if(ctx->pipelineLayout != VK_NULL_HANDLE)
    {
      vkCmdPushConstants(cmd, ctx->pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(chunk), &chunk);
    }
#if OMMLOD_VK_HAS_PUSH_DATA
    else
    {
      VkPushDataInfoEXT pushInfo;
      pushInfo.sType        = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT;
      pushInfo.pNext        = NULL;
      pushInfo.offset       = 0;
      pushInfo.data.address = &chunk;
      pushInfo.data.size    = sizeof(chunk);
      vkCmdPushDataEXT(cmd, &pushInfo);
    }
#endif

    vkCmdDispatch(cmd, dispatchX, dispatchY, 1);
  }
  return 0;
}

#endif /* OMMLOD_VK_H_ */
