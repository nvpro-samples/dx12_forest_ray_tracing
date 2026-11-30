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
 * CPU OMM bake: the algorithm of shaders/ommlod_omm_bake.slang run on the
 * host, for consumers that bake offline without a GPU bake path (an asset
 * cook, for instance).  It produces the same data layout: opacity bits per
 * micro-triangle, ommlod_GpuOmmSparseBlock per 32 fragments and
 * ommlod_GpuOmmSparseData records (front at even, back at odd slots).  The
 * values agree with the GPU bake up to floating-point rounding: the CPU bake
 * works in object space, the GPU bake in the unit-diagonal bake space of
 * ommlod_computeBakeInstances.
 *
 * Ray tracing is delegated to a caller-supplied ommlod_CpuTracer over two
 * geometries, selected by the bake's instance masks:
 *   OMMLOD_BAKE_MASK_SOURCE  the source triangles, built from
 *                            ommlod_getCpuSourcePositions / Indices so that
 *                            primitive ids match the per-source-triangle
 *                            arrays of ommlod_OmmResult;
 *   OMMLOD_BAKE_MASK_TARGET  the proxy mesh (ommlod_OmmResult::vertexPositions
 *                            / indices).
 *
 * Distances (modelRadius, the AO ray length 2 * modelRadius) are in object
 * units; one "bake unit" is the diagonal of the source geometry's AABB,
 * which ommlod_computeBakeInstances maps to 1.
 */

#ifndef OMMLOD_CPU_BAKE_H_
#define OMMLOD_CPU_BAKE_H_

#include "ommlod.h"

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------- */
/* Caller-supplied tracer                                                     */
/* -------------------------------------------------------------------------- */

/* One ray-triangle intersection reported to the library. */
struct ommlod_CpuRayHit
{
  uint32_t primitiveId; /* triangle index in the queried geometry          */
  float    t;           /* hit distance along the ray                      */
  float    baryU;       /* barycentric of vertex 1 (b1)                    */
  float    baryV;       /* barycentric of vertex 2 (b2); b0 = 1 - b1 - b2  */
};

/* Sink the tracer calls once per intersected triangle during `enumerate`, in
   any order: the bake result does not depend on it. */
typedef void (*ommlod_CpuEmitHitFn)(void* emitUser, const struct ommlod_CpuRayHit* hit);

/*
 * enumerate: report every triangle of the geometry selected by `mask` that
 *            the segment [origin + tMin * dir, origin + tMax * dir] (both
 *            ends included) intersects, front and back faces alike, by
 *            calling emit(emitUser, &hit).  `dir` is unit length.  Used by
 *            the coverage rays, which need every candidate.
 * occluded:  return nonzero if the segment intersects any triangle of the
 *            geometry selected by `mask`.  Used by the AO rays.
 *
 * `mask` is OMMLOD_BAKE_MASK_SOURCE or OMMLOD_BAKE_MASK_TARGET.  With
 * ommlod_CpuOmmBakeParams::parallelFor both are called concurrently.
 */
struct ommlod_CpuTracer
{
  void* user;

  void (*enumerate)(void* user, const float origin[3], const float dir[3], float tMin, float tMax, uint32_t mask, ommlod_CpuEmitHitFn emit, void* emitUser);

  int (*occluded)(void* user, const float origin[3], const float dir[3], float tMin, float tMax, uint32_t mask);
};

/* -------------------------------------------------------------------------- */
/* Flattened source geometry                                                  */
/* -------------------------------------------------------------------------- */

/*
 * The source triangles of an ommlod_createOmmProxies call, flattened the way
 * that call flattens them (object space, source entries in order), so their
 * index space matches perSourceTriangleGroup / perSourceTriangleMaterial.
 * Normals are transformed with the inverse transpose of each entry's
 * transform.
 *
 * Pairing:   create / destroy.
 * Returns:   NULL on NULL `meshes` / `sources`, sourceCount == 0, a meshIndex
 *            out of range, a mesh with vertices but no positions or a
 *            position stride below 12, triangles but no indices, an index out
 *            of range, a position that is not finite once transformed, more
 *            than UINT32_MAX vertices, or allocation failure.
 */
struct ommlod_CpuSourceGeometry;

OMMLOD_API struct ommlod_CpuSourceGeometry* ommlod_createCpuSourceGeometry(const struct ommlod_MeshDesc* meshes,
                                                                           size_t                        meshCount,
                                                                           const struct ommlod_OmmSourceEntry* sources,
                                                                           size_t sourceCount);

/* Safe to call with NULL. */
OMMLOD_API void ommlod_destroyCpuSourceGeometry(struct ommlod_CpuSourceGeometry* geometry);

/* 3 floats per vertex, for the OMMLOD_BAKE_MASK_SOURCE geometry; NULL for a
   NULL handle.  `outVertexCount` may be NULL. */
OMMLOD_API const float* ommlod_getCpuSourcePositions(const struct ommlod_CpuSourceGeometry* geometry, size_t* outVertexCount);

/* 3 indices per triangle into ommlod_getCpuSourcePositions; NULL for a NULL
   handle.  `outTriangleCount` may be NULL. */
OMMLOD_API const uint32_t* ommlod_getCpuSourceIndices(const struct ommlod_CpuSourceGeometry* geometry, size_t* outTriangleCount);

/* -------------------------------------------------------------------------- */
/* Bake                                                                       */
/* -------------------------------------------------------------------------- */

/*
 * Optional executor for the per-OMM loop: parallelFor(user, count, body,
 * bodyUser) must call body(bodyUser, i) once for every i in [0, count),
 * possibly concurrently, and return when all calls are done.  The bodies
 * never throw.
 */
typedef void (*ommlod_CpuOmmBakeBodyFn)(void* bodyUser, size_t index);
typedef void (*ommlod_CpuParallelForFn)(void* user, size_t count, ommlod_CpuOmmBakeBodyFn body, void* bodyUser);

struct ommlod_CpuOmmBakeParams
{
  int32_t  frontAndBack;  /* nonzero: also write the back records (odd slots) */
  uint32_t ommsPerPlane;  /* card triangles per plane: 1, or 2 for            */
                          /* ommlod_OmmFlagQuad (0 means 1); the              */
                          /* targetsPerPlane of a front-only GPU bake          */
  uint32_t numAoSamples;  /* AO rays per estimate (0 means 32, as the GPU)    */
  float    coverageScale; /* scales each sub-sample's coverage before the     */
                          /* opacity decision; <= 0 means 1, the GPU value    */
  float modelRadius;      /* AO rays reach 2 * modelRadius, object units;     */
                          /* <= 0 means 2 bake units, the GPU value           */

  /* NULL runs serially; otherwise the tracer must allow concurrent calls. */
  ommlod_CpuParallelForFn parallelFor;
  void*                   parallelForUser;
};

/*
 * Bake output, partitioned per OMM in ommlod_OmmResult::ommDescs order.
 *
 * Opacity: 1 bit per micro-triangle (1 = opaque), 4^micromapSubdivisionLevel
 * bits per OMM in 32-bit words, each OMM starting on a word (the layout of
 * ommlod_computeOmmBakeSetup's opacity buffer).
 *
 * Sparse: per OMM, one block per 32 fragments; a block's bitmask marks the
 * fragments that carry a record and its baseIndex counts records from the
 * start of the OMM's run.  Each record has two slots, front then back; the
 * back slots stay zero without frontAndBack.
 */
struct ommlod_CpuOmmBakeResult
{
  size_t ommCount;

  uint8_t* opacity;          /* concatenated per-OMM opacity words           */
  size_t   opacityByteCount; /* total bytes in `opacity`                     */
  size_t*  ommOpacityOffset; /* [ommCount] byte offset of each OMM's bits    */
  size_t*  ommOpacityBits;   /* [ommCount] micro-triangle count per OMM      */

  struct ommlod_GpuOmmSparseBlock* sparseBlocks;     /* concatenated         */
  size_t                           sparseBlockCount; /* total blocks         */
  struct ommlod_GpuOmmSparseData*  sparseData;       /* concatenated         */
  size_t                           sparseDataCount;  /* total records        */

  size_t* ommSparseBlockOffset; /* [ommCount] first block index per OMM      */
  size_t* ommSparseBlockCount;  /* [ommCount] block count per OMM            */
  size_t* ommSparseDataOffset;  /* [ommCount] first data record per OMM      */
  size_t* ommSparseDataCount;   /* [ommCount] data record count per OMM      */
};

/*
 * Run the CPU OMM bake.
 *
 *   omm        an ommlod_OmmResult (or a caller-built one with the same
 *              fields): proxy vertexPositions / indices, ommDescs in
 *              non-decreasing groupIndex order with both subdivision levels,
 *              perSourceTriangleGroup, and optionally perSourceTriangleMaterial.
 *              ommlod_createOmmFromAABB leaves the per-source arrays NULL, so
 *              its result needs them filled by the caller, with malloc:
 *              ommlod_destroyOmmResult frees them.
 *   sourceGeom ommlod_createCpuSourceGeometry of the same sources; its
 *              triangle count must equal omm->sourceTriangleCount.
 *   tracer     see ommlod_CpuTracer.
 *   params     may be NULL for the defaults.
 *   outResult  filled with library-allocated arrays; release with
 *              ommlod_destroyCpuOmmBakeResult (also after a failure).
 *
 * Each OMM bakes with its own super-sample level S = micromapSubdivisionLevel
 * - subdivisionLevel.
 *
 * Error contract (the level codes of ommlod_computeOmmBakeSetup):
 *    0 on success.
 *   -1 on invalid arguments (NULL pointers, a count mismatch, a triangle or
 *      vertex index out of range, a decreasing groupIndex, a non-finite card
 *      vertex position or distance, or a perSourceTriangleMaterial entry
 *      outside [baseMaterialIndex, baseMaterialIndex + 15] for a card of the
 *      triangle's group: records store a 4-bit offset) or allocation
 *      failure.
 *   -2 if a micromapSubdivisionLevel is below its subdivisionLevel.
 *   -3 if a micromapSubdivisionLevel exceeds OMMLOD_MAX_SUBDIVISION_LEVEL.
 *   -4 if a super-sample level exceeds
 *      OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL.
 */
OMMLOD_API int32_t ommlod_bakeOmmCpu(const struct ommlod_OmmResult*         omm,
                                     const struct ommlod_CpuSourceGeometry* sourceGeom,
                                     const struct ommlod_CpuTracer*         tracer,
                                     const struct ommlod_CpuOmmBakeParams*  params,
                                     struct ommlod_CpuOmmBakeResult*        outResult);

/* Release the arrays of a bake result and zero it.  Safe to call with NULL or
   a zeroed result. */
OMMLOD_API void ommlod_destroyCpuOmmBakeResult(struct ommlod_CpuOmmBakeResult* result);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* OMMLOD_CPU_BAKE_H_ */
