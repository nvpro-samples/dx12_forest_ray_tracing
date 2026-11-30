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
 * Header-only Direct3D 12 bake adapter: the D3D12 calls compile in the app's
 * translation unit against the d3d12.h it already uses (Agility SDK or
 * system), so the core library has no graphics API dependency.  Counterpart
 * of ommlod_vk.h; usable from C and C++.
 *
 * Division of responsibilities:
 *   - The app compiles shaders/ommlod_omm_bake.hlsl to DXIL with dxc:
 *     `-T cs_6_6 -E main -HV 2021 -enable-16bit-types`, with
 *     libs/ommlod/include (ommlod_gpu_types.h) and libs/ommlod/shaders
 *     (ommlod_omm_utils.hlsli) on the include path.  The device needs
 *     Shader Model 6.6 dynamic resources, inline ray tracing (DXR 1.1) and
 *     a wave size of 32 (the kernel declares [WaveSize(32)]).
 *   - The app creates the ID3D12PipelineState and the root signature.  The
 *     shader reads its constants from root SRV `t0` (a ByteAddressBuffer
 *     holding one ommlod_GpuOmmBakeConstants) and reaches every buffer and
 *     the TLAS through the shader-visible descriptor heap, so the root
 *     signature needs D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
 *     and a root SRV for `t0`.  recordBake hands each constants block to the
 *     caller's ommlod_Dx12PushConstantsFn, which typically copies it into an
 *     upload ring and calls SetComputeRootShaderResourceView.
 *   - The adapter owns no GPU object; it stores the app's pipeline objects
 *     and records bind / push / dispatch into a caller-provided command list.
 *
 * Shader-address contract.  The kernel has no raw pointers: every 64-bit
 * address it dereferences (in ommlod_GpuOmmBakeConstants, in
 * ommlod_GpuOmmBakeParams, and in the app's scene structs reached from
 * sceneAddress) is a shader address
 *
 *     shaderAddress = (uint64_t(heapSlot) << 32) | byteOffset
 *
 * where heapSlot indexes a raw UAV (RWByteAddressBuffer over the whole
 * resource, DXGI_FORMAT_R32_TYPELESS + D3D12_BUFFER_UAV_FLAG_RAW) in the
 * CBV_SRV_UAV heap bound to the command list, and byteOffset is the offset of
 * the first element inside that resource.  Address arithmetic works as with
 * device addresses (base + index * stride); a carry into the high word
 * selects the next heap slot, so a buffer larger than 4 GiB owns consecutive
 * slots.  Field by field:
 *   - constants.paramsBufferAddress: the ommlod_GpuOmmBakeParams of the
 *     current subdivision-level bucket.  recordBake advances it by
 *     first * sizeof(ommlod_GpuOmmBakeParams) for each 65535-OMM chunk, so
 *     the bucket must be addressable that way (one slot, or consecutive
 *     slots for a buffer past 4 GiB).
 *   - constants.sceneAddress: the app's scene descriptor (see the scene
 *     structs at the top of the shader); the addresses it holds use the
 *     same encoding.
 *   - constants.tlasAddress: uint64_t(tlasSrvSlot) << 32, the heap slot of
 *     the bake TLAS SRV (a raytracing acceleration structure SRV whose
 *     Location is the TLAS GPU virtual address).  The low word is ignored.
 *   - every *Address member of ommlod_GpuOmmBakeParams written by
 *     ommlod_fillOmmBakeParams: shader addresses of the buffers the app
 *     passes in ommlod_OmmBakeAddresses / ommlod_OmmBakePerOmm.
 *     materialIndexAddress may be 0 ("none"), so a real buffer must not
 *     encode to 0 (heap slot 0 at byte offset 0).
 * The TLAS instances themselves are built from ommlod_computeBakeInstances
 * with BLAS GPU virtual addresses, as for any D3D12_RAYTRACING_INSTANCE_DESC.
 *
 * Sequence (INTEGRATION_NOTES.md walks through it):
 *   1. Compile ommlod_omm_bake.hlsl to DXIL; create the PSO and root signature.
 *   2. ctx = ommlod_dx12_createBakeContext(pso, rootSignature, pushFn, userData)
 *   3. Build the bake TLAS and its SRV, fill targets and params with the
 *      helpers of ommlod.h using shader addresses, and store
 *      tlasSrvSlot << 32 in constants.tlasAddress.
 *   4. Bind the descriptor heaps, then ommlod_dx12_recordBake(ctx, cmd,
 *      &constants) per subdivision level and pass (pass 0 = opacity bits,
 *      pass 1 = sparse data), with a UAV barrier between the passes.
 *   5. ommlod_dx12_destroyBakeContext(ctx)
 */

#ifndef OMMLOD_DX12_H_
#define OMMLOD_DX12_H_

#ifdef _WIN32

#include "ommlod_gpu_types.h"
#include <d3d12.h>
#include <stdlib.h>

/* COM method calls spelled for both C++ and C translation units. */
#ifdef __cplusplus
#define OMMLOD_DX12_CALL(obj, method, ...) (obj)->method(__VA_ARGS__)
#else
#define OMMLOD_DX12_CALL(obj, method, ...) (obj)->lpVtbl->method((obj), __VA_ARGS__)
#endif

/*
 * Delivers one ommlod_GpuOmmBakeConstants block (`data`, `size` bytes) to the
 * shader's root SRV `t0` on `cmd`.  Called once per dispatch, after the
 * pipeline state and compute root signature are set.  `data` is valid only
 * during the call, so copy it.  `userData` is the pointer given at context
 * creation.
 */
typedef void (*ommlod_Dx12PushConstantsFn)(ID3D12GraphicsCommandList* cmd, const void* data, uint32_t size, void* userData);

/*
 * Tiny POD context: the adapter does NOT own any D3D12 object.  It only
 * memoizes the app's handles and the push callback so recordBake can bind
 * them without extra parameters at every call site.  COM reference counts
 * are untouched on creation and on destroy.
 */
struct ommlod_Dx12BakeContext
{
  ID3D12PipelineState*       pipelineState;
  ID3D12RootSignature*       rootSignature;
  ommlod_Dx12PushConstantsFn pushConstants;
  void*                      pushConstantsUserData;
};

/*
 * Allocate and initialize a bake context wrapping the app's compute PSO,
 * root signature and constants callback.
 *
 * Ownership: returned pointer is heap-allocated by malloc().  Release with
 *            ommlod_dx12_destroyBakeContext (and only that).  The adapter
 *            does NOT take ownership of `pso` / `rootSignature`; the app
 *            keeps them alive for the lifetime of the context.
 * Pairing:   create / destroy.
 *
 * Returns NULL if `pso`, `rootSignature` or `pushConstants` is NULL, or if
 * malloc fails.  `userData` may be NULL.
 */
static inline struct ommlod_Dx12BakeContext* ommlod_dx12_createBakeContext(ID3D12PipelineState*       pso,
                                                                           ID3D12RootSignature*       rootSignature,
                                                                           ommlod_Dx12PushConstantsFn pushConstants,
                                                                           void*                      userData)
{
  if(!pso || !rootSignature || !pushConstants)
    return NULL;

  struct ommlod_Dx12BakeContext* ctx = (struct ommlod_Dx12BakeContext*)malloc(sizeof(struct ommlod_Dx12BakeContext));
  if(!ctx)
    return NULL;

  ctx->pipelineState         = pso;
  ctx->rootSignature         = rootSignature;
  ctx->pushConstants         = pushConstants;
  ctx->pushConstantsUserData = userData;
  return ctx;
}

/*
 * Release a context allocated by ommlod_dx12_createBakeContext.  Safe to call
 * with NULL (no-op).  Does not touch the wrapped D3D12 objects.
 */
static inline void ommlod_dx12_destroyBakeContext(struct ommlod_Dx12BakeContext* ctx)
{
  free(ctx);
}

/*
 * Record one subdivision level of a bake pass into `cmd` (one or more
 * dispatches).
 *
 * Dispatch shape (matches the [numthreads(OMMLOD_BAKE_GROUP_SIZE, 1, 1)]
 * declaration in ommlod_omm_bake.hlsl; see ommlod_gpu_types.h), from
 * `constants`, whose subdivisionLevel is the micromap level F + S:
 *     fragmentSubdiv = subdivisionLevel - superSampleSubdivisionLevel
 *     fragmentCount  = 1u << (2u * fragmentSubdiv)
 *     dispatchX      = ceil(fragmentCount / OMMLOD_BAKE_GROUP_SIZE)
 *     dispatchY      = ommCount, split into dispatches of at most 65535
 *     dispatchZ      = 1
 *
 * Recorded commands: SetPipelineState, SetComputeRootSignature, then per
 * chunk the push callback (with paramsBufferAddress and ommCount of that
 * chunk) and Dispatch.
 *
 * Caller responsibilities:
 *   - The CBV_SRV_UAV descriptor heap the shader addresses index is bound
 *     to `cmd` (SetDescriptorHeaps); the adapter does not bind heaps.
 *   - The address fields of `constants` hold shader addresses (see the
 *     header comment).
 *   - The push callback points root SRV `t0` at a copy of each constants
 *     block that stays valid until the command list has executed.
 *
 * Pre-conditions:
 *   - `ctx` non-NULL with non-NULL `pipelineState`, `rootSignature` and
 *     `pushConstants`; `cmd` and `constants` non-NULL.
 *   - constants->subdivisionLevel >= constants->superSampleSubdivisionLevel
 *     (the unsigned subtraction would otherwise underflow; mirrors
 *     ommlod_computeOmmBakeSetup's -2).
 *   - constants->subdivisionLevel <= OMMLOD_MAX_SUBDIVISION_LEVEL (-3) and
 *     constants->superSampleSubdivisionLevel <=
 *     OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL (-4).
 *
 * Pairing: none (action verb).
 *
 * Error contract:
 *    0   on success (including the no-op ommCount == 0 case).
 *   -1   on null/invalid arguments.
 *   -2   on subdivision-level underflow.
 *   -3   on a subdivision level above OMMLOD_MAX_SUBDIVISION_LEVEL.
 *   -4   on a super-sample level above
 *        OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL.
 */
static inline int32_t ommlod_dx12_recordBake(struct ommlod_Dx12BakeContext*           ctx,
                                             ID3D12GraphicsCommandList*               cmd,
                                             const struct ommlod_GpuOmmBakeConstants* constants)
{
  if(!ctx || !ctx->pipelineState || !ctx->rootSignature || !ctx->pushConstants || !cmd || !constants)
    return -1;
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

  OMMLOD_DX12_CALL(cmd, SetPipelineState, ctx->pipelineState);
  OMMLOD_DX12_CALL(cmd, SetComputeRootSignature, ctx->rootSignature);

  /* D3D12 allows only 65535 groups along Y: dispatch in chunks, advancing the params address the shader indexes by dispatchThreadID.y. */
  const uint32_t                    maxDispatchY = 65535u;
  struct ommlod_GpuOmmBakeConstants chunk        = *constants;
  for(uint32_t first = 0; first < constants->ommCount; first += maxDispatchY)
  {
    uint32_t dispatchY = constants->ommCount - first;
    if(dispatchY > maxDispatchY)
      dispatchY = maxDispatchY;

    chunk.paramsBufferAddress = constants->paramsBufferAddress + (uint64_t)first * sizeof(struct ommlod_GpuOmmBakeParams);
    chunk.ommCount = dispatchY;

    ctx->pushConstants(cmd, &chunk, (uint32_t)sizeof(chunk), ctx->pushConstantsUserData);
    OMMLOD_DX12_CALL(cmd, Dispatch, dispatchX, dispatchY, 1u);
  }
  return 0;
}

#endif /* _WIN32 */

#endif /* OMMLOD_DX12_H_ */
