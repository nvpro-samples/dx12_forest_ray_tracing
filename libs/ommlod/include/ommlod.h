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

#ifndef OMMLOD_H_
#define OMMLOD_H_

#include <stddef.h>
#include <stdint.h>

#include "ommlod_gpu_types.h"

/* Version: major * 10000 + minor * 100 + patch */
#define OMMLOD_VERSION 10200 /* 1.2.0 */

#ifndef OMMLOD_API
#define OMMLOD_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ==========================================================================
 * Contract summary.  INTEGRATION_NOTES.md walks through the integration;
 * IMPLEMENTATION_NOTES.md gives the rationale for these conventions.
 *
 * Ownership: opaque handles and the arrays inside ommlod_OmmResult are
 * allocated by the library; release them only through the matching
 * ommlod_destroy* call.  There is no custom-allocator hook.
 *
 * Failures: no function throws or asserts on caller input; every failure,
 * allocation failure included, is reported through the documented return
 * value.
 *
 * Thread safety: never use one handle from two threads at once (the get*
 * accessors excepted: they do not modify the handle); everything else may
 * run in parallel as long as the caller-owned buffers of concurrent calls
 * are disjoint.
 *
 * Verbs:
 *   create / destroy  allocate a handle or result, and release it (NULL-safe).
 *   compute           derive values or layouts into caller-owned outputs.
 *   fill              write a caller-owned buffer.
 *   sort              check or establish the order of a caller-owned buffer.
 *   get               cheap accessor; no side effects.
 *   simplify          extract a mesh LOD from a simplifier handle.
 *   recordBake        record GPU commands (ommlod_vk.h / ommlod_dx12.h only).
 *   bake              run the CPU OMM bake (ommlod_cpu_bake.h only).
 *
 * Naming: types and flag enumerators are ommlod_PascalCase, functions
 * ommlod_camelCase, macros OMMLOD_UPPER_SNAKE_CASE.
 *
 * Terms used throughout:
 *   card            one OMM-carrying proxy triangle, or with ommlod_OmmFlagQuad
 *                   one quad of two such triangles; each triangle has its own
 *                   micromap.
 *   fragment        a shading cell at the card's fragment level F; the bake
 *                   stores one sparse record per covered fragment.
 *   micro-triangle  an opacity cell at the micromap level F + S; it carries
 *                   one opacity bit, and a fragment covers 4^S of them.
 * ========================================================================== */

/* ========================================================================== */
/* Mesh simplification                                                        */
/* ========================================================================== */

struct ommlod_Simplifier_s;
typedef struct ommlod_Simplifier_s* ommlod_Simplifier;

/*
 * Build a simplifier (opaque handle) from a static mesh.
 *
 * Internally drives meshoptimizer's edge-collapse simplifier, records every
 * collapse, and post-processes them into a thinning-aware schedule that pairs
 * a per-error-level vertex count with a per-error-level triangle count.
 * The resulting schedule lets the caller pick a target LOD by *error* rather
 * than by a fixed simplification ratio.
 *
 * Parameters:
 *   indices                 triangle indices, length `indexCount`, each
 *                           < `vertexCount`.
 *                           MUST satisfy `indexCount % 3 == 0`.
 *   indexCount              number of indices (3 per triangle).
 *   vertexPositions         pointer to the first float of vertex 0's xyz.
 *   vertexCount             number of vertices.
 *   vertexPositionsStride   bytes between two consecutive vertex positions.
 *                           MUST be >= 12 (i.e. 3 * sizeof(float)), <= 256
 *                           and a multiple of 4 (meshoptimizer's limits).
 *                           Pass `sizeof(YourVertex)` to read directly from
 *                           an interleaved vertex array.
 *
 * Ownership: returned handle is library-allocated; release via
 *            ommlod_destroySimplifier (and only that).
 * Pairing:   create / destroy.
 * Returns:   handle on success; NULL on any precondition violation
 *            (null pointer, zero-sized inputs, indexCount not a multiple of
 *            3, an index >= vertexCount, stride out of range, more than
 *            UINT32_MAX vertices or triangles), on internal allocation
 *            failure, or when meshoptimizer's collapse records form a cycle.
 */
OMMLOD_API ommlod_Simplifier ommlod_createSimplifier(const uint32_t* indices,
                                                     size_t          indexCount,
                                                     const float*    vertexPositions,
                                                     size_t          vertexCount,
                                                     size_t          vertexPositionsStride);

/*
 * Release a simplifier created by ommlod_createSimplifier.  Safe to call
 * with NULL (no-op).  Must not be called twice on the same handle.
 */
OMMLOD_API void ommlod_destroySimplifier(ommlod_Simplifier simplifier);

struct ommlod_SimplificationLevel
{
  float  error;
  size_t triangleCount;
  size_t vertexCount;
};

/*
 * Number of entries in the simplification schedule (including the base
 * level at error = 0).  Returns 0 if `simplifier` is NULL.
 */
OMMLOD_API size_t ommlod_getSimplificationLevelCount(ommlod_Simplifier simplifier);

/*
 * Copy up to `count` schedule entries into `levels`, sorted by increasing
 * error.  Entry 0 is the unsimplified mesh (error = 0).  Subsequent entries
 * each remove one triangle, so the schedule has N + 1 entries (base level
 * included) for an N-triangle mesh in the dense-collapse case.
 *
 * Returns: number of entries actually written (<= count).
 *          Returns 0 if any pointer is NULL or count == 0.
 */
OMMLOD_API size_t ommlod_getSimplificationSchedule(ommlod_Simplifier simplifier, struct ommlod_SimplificationLevel* levels, size_t count);

/*
 * Look up triangle and vertex counts that the schedule reaches at a given
 * error budget.  Cheap binary-search-like accessor; does not run the
 * simplifier.  Returns a zeroed struct if `simplifier` is NULL or
 * `targetError` is NaN.
 */
OMMLOD_API struct ommlod_SimplificationLevel ommlod_getSimplificationAtError(ommlod_Simplifier simplifier, float targetError);

/*
 * Simplify the mesh at a target error level (action verb, no teardown).
 * Applies every collapse whose error is <= targetError, the same inclusive
 * bound ommlod_getSimplificationAtError counts with.
 *
 * Output sizing:
 *   destination          MUST hold at least
 *                        getSimplificationAtError(simplifier, targetError).triangleCount * 3
 *                        uint32_t entries.  Caller allocates.  The number of
 *                        triangles written can be lower than that count,
 *                        never higher.
 *   destinationMaterials Optional (pass NULL to skip).  When non-NULL, must
 *                        hold one entry per output triangle and requires a
 *                        non-NULL `materialIds` input (NULL returns 0).
 *
 * Preconditions (any violation returns 0; this is the documented error
 * sentinel - failures are NOT signaled via assert because release builds
 * strip asserts and would let bad inputs through silently):
 *   - destination, simplifier, indices != NULL
 *   - materialIds != NULL when destinationMaterials != NULL
 *   - targetError is not NaN
 *   - indexCount > 0 and indexCount % 3 == 0
 *   - indices/indexCount describe the SAME mesh that was passed to
 *     ommlod_createSimplifier (same triangle count, every index below its
 *     vertexCount).  Mismatched inputs would silently produce garbage
 *     indices, so the call fails instead.
 *
 * Output indices: each triangle keeps its own side of a UV or normal seam.
 * A collapse moves the copies of a seam vertex together, each onto the copy
 * on its own side, so per-vertex attributes stay valid at every level.
 *
 * Returns: number of triangles written to `destination`
 *          (so the caller knows how much of the buffer is valid),
 *          or 0 on any precondition violation.
 */
OMMLOD_API size_t ommlod_simplify(uint32_t*         destination,
                                  uint32_t*         destinationMaterials,
                                  ommlod_Simplifier simplifier,
                                  const uint32_t*   indices,
                                  size_t            indexCount,
                                  const uint32_t*   materialIds,
                                  float             targetError);

/* ========================================================================== */
/* OMM proxy generation                                                       */
/* ========================================================================== */

/* ommlod_OmmOptions::flags.  ommlod_OmmFlagTriangle is the zero value, i.e. the
 * default card shape; the other bits combine.  A leaf holding a triangle whose
 * material is in ommlod_OmmOptions::forceBakeMaterialIds is always baked;
 * otherwise ForceNodeFlattening keeps its source triangles, and
 * EnableNodeFlattening keeps them when that is cheaper by the byte estimate. */
enum
{
  ommlod_OmmFlagTriangle             = 0, /* 3 card triangles per baked leaf          */
  ommlod_OmmFlagQuad                 = 1, /* 3 quads (6 triangles); ignores FitLeafPlanes */
  ommlod_OmmFlagEnableNodeFlattening = 2, /* keep a leaf's triangles when cheaper     */
  ommlod_OmmFlagFitLeafPlanes        = 4, /* fit the 3 card planes to the leaf's triangles */
  ommlod_OmmFlagForceNodeFlattening  = 8, /* keep every leaf that is not force-baked */
  ommlod_OmmFlagPartitionByMaterial  = 16 /* one OBB tree per material id           */
};

/* Fully-opaque OMM special index (matches VK_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_OPAQUE_EXT
   and D3D12_RAYTRACING_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_OPAQUE). */
#define OMMLOD_OMM_INDEX_FULLY_OPAQUE ((uint32_t)-2)

/*
 * perTriangleMaterial encoding.  A kept source triangle stores its material ID
 * (at most 0x7FFFFFFE); a card triangle with micromap index m stores
 *     OMMLOD_OMM_MATERIAL_MICROMAP_BASE - m  =  (uint32_t)(-2 - m)
 * so the sign bit separates the two and hit shaders decode m = -(int)id - 2.
 * 0xFFFFFFFF (-1) is never written.  ommIndices is a separate parallel array
 * (m for cards, OMMLOD_OMM_INDEX_FULLY_OPAQUE for kept triangles), so BASE - 0
 * and FULLY_OPAQUE share a value but never an array.
 */
#define OMMLOD_OMM_MATERIAL_MICROMAP_BASE ((uint32_t)-2)

struct ommlod_OmmOptions
{
  float targetError;               /* object-space error budget  (default: 0.04)  */
  float targetOmmSubdivisionLevel; /* fragment level F of a card of the target    */
                                   /* size: 4^F fragments        (default: 7.0)   */
                                   /* Larger cards get proportionally higher      */
                                   /* levels, clamped to                          */
                                   /* OMMLOD_MAX_SUBDIVISION_LEVEL - S.           */
  float    targetOmmScale;         /* OBB size / error           (default: 10.0)  */
  /* Bits per fragment (not per micro-triangle, despite the names) inside and
     outside the leaf's OBB rectangle on a card.  The defaults are generic
     starting points; a fragment also carries 4^S opacity bits, so a caller
     that prices the bake sets both from its own record and opacity sizes. */
  float    bitsPerMicrotriInner;   /* inner-area bits estimate   (default: 64.0)  */
  float    bitsPerMicrotriOuter;   /* outer-area bits estimate   (default: 16.0)  */
  double   bytesPerTriangleOmm;    /* OMM proxy tri cost         (default: 64.0)  */
  double   bytesPerTriangleSource; /* source tri cost            (default: 42.0)  */
  uint32_t flags;                  /* ommlod_OmmFlag* bits                        */
  /* Super-sample level S: the bake samples opacity S levels finer than the
     shading fragments.  At most OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL
     (default: 2). */
  uint32_t superSampleSubdivisionLevel;
  /* Material ids whose leaves are always baked, whatever the flattening flags;
     caller-owned for the duration of the call.  NULL / 0 disables it. */
  const uint32_t* forceBakeMaterialIds;
  size_t          forceBakeMaterialCount;
};

/*
 * Returns an OmmOptions struct populated with the library's defaults.
 * The defaults are tuned for the foliage-style geometry the library was
 * designed for; tune `targetError` and `targetOmmScale` first when
 * adapting to a new mesh class.  Pure value-returning function: no
 * teardown counterpart.
 */
OMMLOD_API struct ommlod_OmmOptions ommlod_getDefaultOmmOptions(void);

/*
 * One card triangle and its micromap.  The library derives both levels from
 * ommlod_OmmOptions::superSampleSubdivisionLevel S, clamping the fragment
 * level F to OMMLOD_MAX_SUBDIVISION_LEVEL - S so the micromap level F + S is
 * always valid; the bake helpers read micromapSubdivisionLevel.
 */
struct ommlod_OmmDesc
{
  uint32_t subdivisionLevel;         /* fragment (shading) level F               */
  uint32_t micromapSubdivisionLevel; /* micromap (opacity) level F + S           */
  uint32_t groupIndex;               /* OBB leaf the card belongs to             */
  uint32_t baseMaterialIndex;        /* fragments store a 4-bit material offset  */
                                     /* from it: the smallest material id of the */
                                     /* call, or the leaf's own material with    */
                                     /* ommlod_OmmFlagPartitionByMaterial        */
  uint32_t geometryTriangleIndex;    /* card triangle in ommlod_OmmResult::indices */
  float    minDistance;              /* signed distances along the card normal   */
  float    maxDistance;              /* that bound the bake ray march, object units */
};

struct ommlod_MeshDesc
{
  const float* vertexPositions; /* 3 floats per vertex            */
  size_t       vertexCount;
  size_t       vertexPositionsStride; /* bytes (>= 12)                  */
  /* Optional per-vertex shading attributes carried through the flatten     */
  /* phase so non-baked ("hero") source triangles in the OMM proxy keep     */
  /* their original normals + texCoords. Pass NULL to fall back to a        */
  /* default UP normal and (0,0) texcoord (the value used when the caller   */
  /* does not have these attributes).                                       */
  /* A normal stride below 4 or a texcoord stride below 8 drops that        */
  /* attribute, as if its pointer were NULL.                                */
  const uint32_t* vertexNormals;         /* octant-encoded, 1 per vertex   */
  size_t          vertexNormalsStride;   /* bytes (>= 4) when vertexNormals!=NULL */
  const float*    vertexTexCoords;       /* 2 floats per vertex            */
  size_t          vertexTexCoordsStride; /* bytes (>= 8) when vertexTexCoords!=NULL */
  const uint32_t* indices;               /* 3 uints per triangle, each < vertexCount */
  size_t          triangleCount;
  const uint32_t* materialIds; /* per-triangle, or NULL          */
};

/* Material ids (ommlod_MeshDesc::materialIds, or the source entry's
   materialIndex when materialIds is NULL) must be <= 0x7FFFFFFE, and unless
   ommlod_OmmFlagPartitionByMaterial is set the ids of one
   ommlod_createOmmProxies call must span at most 16 consecutive values (the
   bake stores a 4-bit offset from the smallest).  ~0u means "no material" and
   is replaced by that smallest id. */
struct ommlod_OmmSourceEntry
{
  size_t       meshIndex;     /* index into meshes array             */
  const float* transform;     /* 4x4 column-major, or NULL           */
  uint32_t     materialIndex; /* fallback material for this mesh     */
};

/*
 * Library-allocated result. Free with ommlod_destroyOmmResult.
 * All pointer fields are library-owned; do not free individually.
 */
struct ommlod_OmmResult
{
  float*    vertexPositions; /* 3 floats per vertex         */
  uint32_t* vertexNormals;   /* octant-encoded, 1 per vert  */
  /* Per-vertex texCoords (2 floats per vertex). Always non-NULL when      */
  /* vertexCount > 0. Hero vertices (indices < nonOmmVertexCount) carry    */
  /* the texcoords of their `ommlod_MeshDesc::vertexTexCoords` source,     */
  /* passed through untransformed. Proxy vertices (indices >=              */
  /* nonOmmVertexCount) are zero-filled: hits on them are shaded from the  */
  /* sparse-baked sample data, not from vertex attributes.                 */
  float* vertexTexCoords; /* 2 floats per vertex         */
  size_t vertexCount;

  uint32_t* indices; /* 3 uints per triangle        */
  size_t    triangleCount;

  uint32_t* ommIndices;          /* per output tri              */
  uint32_t* perTriangleMaterial; /* per output tri              */

  struct ommlod_OmmDesc* ommDescs;
  size_t                 ommCount;

  /* Per source triangle, concatenated across the source entries in order. */
  uint32_t* perSourceTriangleGroup;    /* OBB leaf group, or ~0u      */
  uint32_t* perSourceTriangleMaterial; /* material ID                 */
  size_t    sourceTriangleCount;

  uint32_t* perSourceGeometryOffset; /* per source entry: first triangle */
  size_t    sourceEntryCount;

  size_t nonOmmVertexCount;
  float  ommError;
};

/*
 * Populate `result` with a proxy mesh built from a set of input meshes via
 * OBB-tree decomposition.  A byte-cost heuristic either flattens each leaf
 * (keeps its source triangles) or bakes it into cards: 3 triangles, one per
 * OBB principal plane or per fitted plane with ommlod_OmmFlagFitLeafPlanes,
 * or 3 quads (6 triangles) with ommlod_OmmFlagQuad, which ignores FitLeafPlanes.
 * With ommlod_OmmFlagPartitionByMaterial the triangles are grouped by material
 * id before the split, so every leaf holds one material.
 *
 * Output (caller passes a zero-initialized struct; library fills it):
 *   `result` is populated with library-allocated arrays on its pointer
 *   fields.  All such arrays must be released together by
 *   ommlod_destroyOmmResult.  Do NOT free the individual fields.
 *
 * Pairing:   create / destroy.  Even on failure the result is left in a
 *            zeroed state so destroyOmmResult is safe to call.
 *
 * Error contract:
 *    0 on success.
 *   -1 on invalid arguments (any required pointer is NULL, sourceCount
 *      == 0, sources[s].meshIndex out of range, a mesh with
 *      vertexCount > 0 whose vertexPositions is NULL or whose
 *      vertexPositionsStride < 12, a mesh with triangleCount > 0 and NULL
 *      indices or an index >= its vertexCount, a vertex position that is
 *      not finite once transformed, material ids outside the contract
 *      above, more than INT32_MAX source triangles or UINT32_MAX source
 *      vertices in total, or invalid options), or on allocation failure.
 *
 * `options` may be NULL; in that case the defaults from
 * `ommlod_getDefaultOmmOptions()` are used.  Valid options have
 * targetError >= 0 (not NaN), targetOmmScale > 0, non-negative bits and
 * bytes estimates, every float field other than targetError finite,
 * superSampleSubdivisionLevel <= OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL, and
 * non-NULL forceBakeMaterialIds when forceBakeMaterialCount > 0.
 */
OMMLOD_API int32_t ommlod_createOmmProxies(struct ommlod_OmmResult*            result,
                                           const struct ommlod_MeshDesc*       meshes,
                                           size_t                              meshCount,
                                           const struct ommlod_OmmSourceEntry* sources,
                                           size_t                              sourceCount,
                                           const struct ommlod_OmmOptions*     options);

/*
 * Release all library-allocated arrays held by `result` (vertexPositions,
 * indices, ommDescs, ...).  Zeroes the struct on return so a stale pointer
 * cannot be reused.  Safe to call with NULL or with an already-zeroed
 * result.  Counterpart of ommlod_createOmmProxies and
 * ommlod_createOmmFromAABB.  Every non-NULL pointer field is released with
 * free(), so an array a caller places in a result (the per-source arrays
 * ommlod_bakeOmmCpu needs on an ommlod_createOmmFromAABB result) must come
 * from malloc and is freed here.
 */
OMMLOD_API void ommlod_destroyOmmResult(struct ommlod_OmmResult* result);

/*
 * Populate `result` with a proxy mesh of exactly 3 cards enclosing an AABB,
 * one per principal plane (XY, XZ, YZ).  This is the cheap path for when
 * only an AABB is available; `options->flags` and the force-bake list are
 * ignored, superSampleSubdivisionLevel applies as in ommlod_createOmmProxies.
 *
 * `aabbMin`/`aabbMax` are required (3 floats each) and must be finite with
 * aabbMin <= aabbMax on every axis; this is not validated.
 * `baseMaterialIndex` is written into every emitted ommlod_OmmDesc.
 * `options` may be NULL, in which case the defaults are used; otherwise they
 * must be valid as for ommlod_createOmmProxies.
 *
 * Pairing:   ommlod_destroyOmmResult.  Even on failure a non-NULL result is
 *            left zeroed, so destroyOmmResult is safe to call.
 * Error contract:
 *    0 on success.
 *   -1 on null `result`, `aabbMin` or `aabbMax`, invalid options, or on
 *      allocation failure.
 */
OMMLOD_API int32_t ommlod_createOmmFromAABB(struct ommlod_OmmResult*        result,
                                            const float*                    aabbMin,
                                            const float*                    aabbMax,
                                            uint32_t                        baseMaterialIndex,
                                            const struct ommlod_OmmOptions* options);

/* ========================================================================== */
/* OMM cost planning                                                          */
/* ========================================================================== */

/*
 * One node of the OBB decomposition ommlod_createOmmProxies performs, so a
 * caller can price a bake without running it.
 *
 *   halfSizes      oriented half extents in source units; the vector
 *                  ommlod_estimateOmmLeafBytes takes.
 *   triangleCount  source triangles under the node.
 *   materialIndex  with ommlod_OmmFlagPartitionByMaterial the node's material,
 *                  otherwise the smallest material id of the call (the
 *                  baseMaterialIndex its cards would carry).
 *   child0/child1  indices into the same node array, or -1 for a leaf.
 *
 * A node splits when it holds more triangles than the card triangles it would
 * bake into (3, or 6 with ommlod_OmmFlagQuad) AND 2 * max(halfSizes) exceeds
 * the target card size targetError * targetOmmScale.  Only the second test
 * depends on the target size, so a tree built at the finest size of interest
 * contains the decomposition of every coarser size: descend while
 * 2 * max(halfSizes) > size to recover its leaves.
 */
struct ommlod_OmmCostNode
{
  float    halfSizes[3];
  uint32_t triangleCount;
  uint32_t materialIndex;
  int32_t  child0;
  int32_t  child1;
};

/*
 * Build the OBB decomposition ommlod_createOmmProxies would build for the
 * same meshes, sources and options, with `minExtentThreshold` in place of
 * targetError * targetOmmScale, and report it as a tree in depth-first,
 * left-first order; no proxy is generated.  One root per material with
 * ommlod_OmmFlagPartitionByMaterial, otherwise a single root (none without
 * triangles).
 *
 * Capacity: `outNodeCount` and `outRootCount` always receive the required
 * counts.  When `outNodes` or `outRoots` is NULL or too small nothing is
 * copied and the function returns 1, so the caller can resize and retry.
 *
 * Error contract:
 *    0 on success (arrays filled).
 *    1 when the caller's capacity is insufficient (counts written).
 *   -1 on null `outNodeCount` / `outRootCount`, or on any input that
 *      ommlod_createOmmProxies rejects with -1 (allocation failure included).
 */
OMMLOD_API int32_t ommlod_buildOmmCostTree(const struct ommlod_MeshDesc*       meshes,
                                           size_t                              meshCount,
                                           const struct ommlod_OmmSourceEntry* sources,
                                           size_t                              sourceCount,
                                           const struct ommlod_OmmOptions*     options,
                                           float                               minExtentThreshold,
                                           struct ommlod_OmmCostNode*          outNodes,
                                           size_t                              maxNodes,
                                           int32_t*                            outRoots,
                                           size_t                              maxRoots,
                                           size_t*                             outNodeCount,
                                           size_t*                             outRootCount);

/*
 * The library's own sizing rules, exposed so a cost model never re-derives
 * them.  `options` may be NULL for the defaults; invalid options (see
 * ommlod_createOmmProxies) or NULL arrays make each function return 0.
 *
 * ommlod_ommMicroTrianglesPerArea: fragments (not micro-triangles, despite the
 *   name) per unit area,
 *     exp2(2 * targetOmmSubdivisionLevel) / (size * size / 2)
 *   with size = ommExtentThreshold when > 0, else targetError * targetOmmScale.
 *
 * ommlod_estimateOmmLeafBytes: bytes of baking a leaf with these half sizes
 *   (cards plus opacity data, each card priced at its clamped fragment level),
 *   compared by ommlod_createOmmProxies with triangleCount *
 *   bytesPerTriangleSource when node flattening is enabled.  Both estimates
 *   saturate at SIZE_MAX / 2 + 1, the cost of a card that is never baked.
 *
 * ommlod_ommLeafSubdivisionLevels: writes the fragment level F of each card
 *   triangle such a leaf emits on its OBB planes (3, or 6 with
 *   ommlod_OmmFlagQuad; not with ommlod_OmmFlagFitLeafPlanes) and returns that
 *   count.  The micromap level is F + superSampleSubdivisionLevel.
 */
OMMLOD_API float ommlod_ommMicroTrianglesPerArea(const struct ommlod_OmmOptions* options, float ommExtentThreshold);
OMMLOD_API size_t ommlod_estimateOmmLeafBytes(const float halfSizes[3], float microTrianglesPerArea, const struct ommlod_OmmOptions* options);
OMMLOD_API uint32_t ommlod_ommLeafSubdivisionLevels(const float                     halfSizes[3],
                                                    float                           microTrianglesPerArea,
                                                    const struct ommlod_OmmOptions* options,
                                                    uint32_t                        outLevels[6]);

/* ========================================================================== */
/* OMM GPU bake preparation                                                   */
/* ========================================================================== */

/* Forward declarations; actual structs are in ommlod_gpu_types.h */
struct ommlod_GpuOmmTarget;
struct ommlod_GpuOmmBakeParams;

/* ---- Bake instance layout (TLAS) ---- */

struct ommlod_BakeInstance
{
  float    transform[12]; /* 3x4 row-major (VK/DX12 instance-compatible) */
  uint32_t customIndex;
  uint32_t mask;        /* OMMLOD_BAKE_MASK_SOURCE (source geometry) or  */
                        /* OMMLOD_BAKE_MASK_TARGET (proxy target); see   */
                        /* ommlod_gpu_types.h                            */
  uint32_t sourceIndex; /* index into source arrays, ~0u for target     */
  uint32_t pad;
};

/*
 * Compute TLAS instance layout for one micromap geometry (action verb;
 * pure compute, no teardown).
 *
 * Normalizes the combined source AABB to a unit diagonal "bake space"
 * (uniform scale + offset) and outputs per-instance transforms ready to
 * be copied into VkAccelerationStructureInstanceKHR / D3D12 RAYTRACING
 * INSTANCE descriptors.  The caller fills in the API-specific AS handle
 * field on each instance.
 *
 * Inputs:
 *   sourceAabbMin/Max      [sourceCount * 3] floats: each source's local
 *                          AABB.  Required.
 *   sourceTransforms       [sourceCount * 16] floats, one 4x4 column-major
 *                          matrix per source, or NULL for identity.
 *   sourceGeometryIndices  [sourceCount]; instance i gets customIndex =
 *                          sourceGeometryIndices[i] + firstGeometryIndex.
 *                          Required when `instances` is non-NULL.
 *   ioInstanceOffset       running offset, advanced by `instanceSpacing` so
 *                          consecutive geometries do not overlap in one
 *                          bake TLAS; offset / instanceSpacing numbers the
 *                          geometry's cell in a 16x16 grid of columns of
 *                          `instanceSpacing`-sized cells, which keeps the
 *                          bake-space coordinates small.  NULL = 0.
 *   instanceSpacing        must be >= 1 + 2 * outModelRadius: a geometry
 *                          spans at most one unit per axis and the AO rays
 *                          reach 2 * modelRadius, so a smaller spacing lets
 *                          them hit the neighboring geometry.
 *
 * Outputs (`instances` points to caller memory of `sourceCount + 1`
 * entries, or is NULL to compute only the transform outputs):
 *   instances[0..sourceCount-1]  source-mesh instances;
 *                                mask = OMMLOD_BAKE_MASK_SOURCE.
 *   instances[sourceCount]       target instance (the proxy itself);
 *                                mask = OMMLOD_BAKE_MASK_TARGET,
 *                                sourceIndex = ~0u.
 *   outBakeTransform   3x4 row-major matrix expected by
 *                      ommlod_fillOmmBakeTargets (or NULL to skip).
 *   outBakeScale       uniform scale produced by the AABB normalization,
 *                      to be threaded into ommlod_fillOmmBakeTargets'
 *                      `bakeScale` parameter (or NULL to skip).
 *   outModelRadius     half the AO ray length of the bake shader (its AO
 *                      rays reach 2 * modelRadius).  Constant in
 *                      normalized bake space (the combined AABB is scaled
 *                      to a unit diagonal, so it does not track the asset
 *                      size); it is threaded through to
 *                      ommlod_fillOmmBakeParams rather than hardcoded so
 *                      the library can change how it is derived (or NULL
 *                      to skip).
 *
 * Pairing: none (caller-owned output buffers).
 *
 * Returns `sourceCount + 1`, or 0 (nothing written) on NULL AABB pointers,
 *         NULL `sourceGeometryIndices` with non-NULL `instances`,
 *         `sourceCount == 0`, or an empty or non-finite combined AABB.
 */
OMMLOD_API size_t ommlod_computeBakeInstances(struct ommlod_BakeInstance* instances,
                                              float                       outBakeTransform[12],
                                              float*                      outBakeScale,
                                              float*                      outModelRadius,
                                              const float*                sourceAabbMin,
                                              const float*                sourceAabbMax,
                                              const float*                sourceTransforms,
                                              const uint32_t*             sourceGeometryIndices,
                                              size_t                      sourceCount,
                                              float*                      ioInstanceOffset,
                                              float                       instanceSpacing,
                                              uint32_t                    firstGeometryIndex);

/* ---- Bake setup ---- */

/* Buffer sizes in bytes. */
struct ommlod_OmmBakeSetup
{
  size_t targetBufferSize;      /* targetCount ommlod_GpuOmmTarget              */
  size_t paramsBufferSize;      /* paramsCount ommlod_GpuOmmBakeParams          */
  size_t opacityBufferSize;     /* one bit per micro-triangle, each OMM padded  */
                                /* to a multiple of 4 bytes                     */
  size_t sparseBlockBufferSize; /* one ommlod_GpuOmmSparseBlock per 32          */
                                /* fragments of each OMM                        */
  size_t sparseDataBufferSize;  /* upper bound: one record per fragment and     */
                                /* face; size the final buffer from the pass-0  */
                                /* allocator readback instead                   */
  size_t   sparseAllocatorSize; /* one uint32_t counter                         */
  uint32_t targetCount;         /* ommCount, times 2 with frontAndBack          */
  uint32_t paramsCount;         /* same as targetCount                          */
};

/*
 * Compute the buffer sizes and counts the bake pass needs (action verb;
 * pure compute, no teardown).  Output is a populated `setup` struct - no
 * GPU resources are allocated here, only sizes are reported.  The caller
 * uses the sizes to allocate its own buffers and then calls
 * ommlod_fillOmmBakeTargets / fillOmmBakeParams to populate them.
 *
 * Inputs:
 *   ommDescs                       [ommCount] OMM descriptors; sizes come
 *                                  from micromapSubdivisionLevel, which
 *                                  must equal subdivisionLevel +
 *                                  superSampleSubdivisionLevel.
 *   superSampleSubdivisionLevel    The S the descriptors were created with
 *                                  (ommlod_OmmOptions), at most
 *                                  OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL.
 *                                  The shader computes `fragment level =
 *                                  micromap level - S` in unsigned
 *                                  arithmetic, so a micromap level below S
 *                                  would underflow into ~0u and trigger
 *                                  absurd dispatch sizes; the level check
 *                                  (-2) refuses it before the bake submits
 *                                  such a dispatch.
 *   frontAndBack                   Nonzero -> bake both faces (doubles
 *                                  targetCount / paramsCount).
 *
 * Pairing: none.
 *
 * Error contract:
 *    0   on success.
 *   -1   on invalid arguments (null `setup` or `ommDescs`).
 *   -2   if any ommDescs[i].micromapSubdivisionLevel differs from
 *        subdivisionLevel + superSampleSubdivisionLevel, which includes the
 *        underflow case.  ommlod_vk_recordBake / ommlod_dx12_recordBake
 *        guard the underflow too; both must agree, so callers should
 *        validate via this function before recording the bake.
 *   -3   if any ommDescs[i].micromapSubdivisionLevel >
 *        OMMLOD_MAX_SUBDIVISION_LEVEL (also guarded at record time).
 *   -4   if superSampleSubdivisionLevel >
 *        OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL (also guarded at record
 *        time).
 */
OMMLOD_API int32_t ommlod_computeOmmBakeSetup(struct ommlod_OmmBakeSetup*  setup,
                                              const struct ommlod_OmmDesc* ommDescs,
                                              size_t                       ommCount,
                                              uint32_t                     superSampleSubdivisionLevel,
                                              int32_t                      frontAndBack);

/* ---- Target fill ---- */

/*
 * Fill GPU `ommlod_GpuOmmTarget` entries from raw proxy-mesh data (action
 * verb; writes into caller-owned `targets` buffer).
 *
 * Vertex stride contract (lets callers feed interleaved vertex buffers
 * directly instead of repacking position-only arrays):
 *   `vertexPositions` points at the float-x of the first vertex's position.
 *   `vertexPositionsStride` is the byte stride between two consecutive
 *   vertices, NOT the size of `position` itself:
 *     - Pass 0 or 12 for a tightly-packed float[3] array.
 *     - Pass `sizeof(YourVertex)` to read directly from an interleaved
 *       vertex buffer (consumer-side: add a `static_assert` that
 *       `offsetof(YourVertex, position) == 0`).
 *     - Must be >= 12 (3 * sizeof(float)); 0 is rewritten to 12 internally.
 *
 * `indices`:        3 uints per triangle (the proxy mesh, not the source).
 * `ommDescs`:       [ommCount] OMM descriptors; only `geometryTriangleIndex`,
 *                   `groupIndex` and `min/maxDistance` are read.  Every
 *                   `geometryTriangleIndex` must be below the proxy's
 *                   triangle count; it is not checked.  They must be in
 *                   non-decreasing `groupIndex` order (ommlod_createOmmProxies
 *                   emits them so): ommlod_fillOmmBakeParams addresses the
 *                   targets by their position in this order.
 * `bakeTransform`:  3x4 row-major matrix from ommlod_computeBakeInstances;
 *                   NULL for identity (proxies stay in their own frame).
 * `bakeScale`:      uniform scale from ommlod_computeBakeInstances, used
 *                   to scale `desc.minDistance`/`maxDistance` into bake
 *                   space.  Pass 1.0f when not normalizing.
 * `frontAndBack`:   nonzero -> interleave front/back targets
 *                   [front0, back0, front1, back1, ...] so the bake
 *                   shader can pick one based on `target.backside`.
 *
 * Pairing: none.
 *
 * Returns:
 *   number of targets written (`ommCount * 2` if frontAndBack else
 *   `ommCount`).  Returns 0 on invalid arguments (any required pointer
 *   NULL, ommCount == 0, or stride < 12).
 */
OMMLOD_API size_t ommlod_fillOmmBakeTargets(struct ommlod_GpuOmmTarget*  targets,
                                            const float*                 vertexPositions,
                                            size_t                       vertexPositionsStride,
                                            const uint32_t*              indices,
                                            const struct ommlod_OmmDesc* ommDescs,
                                            size_t                       ommCount,
                                            const float*                 bakeTransform,
                                            float                        bakeScale,
                                            int32_t                      frontAndBack);

/* ---- Sort targets by group ---- */

/*
 * Check that `targets` is in non-decreasing `group` order (as
 * ommlod_fillOmmBakeTargets emits it), then optionally fill a lookup table
 * mapping group id -> first target index.  `targets` is never modified.
 *
 * Two-call usage:
 *   1. Call with `groupOffsets = NULL` to learn the required count.
 *   2. Allocate that many entries and call again with a non-NULL pointer.
 *
 * Each `groupOffsets[g]` is either the first sorted index whose target has
 * group == g, or ~0u when no target carries that group (so the consumer
 * can short-circuit empty groups without a linear scan).
 *
 * Pairing: none.
 *
 * Returns number of `groupOffsets` entries needed (maxGroup + 1), or 0 if
 * `targetCount == 0`, `targets` is NULL, the group sequence decreases, or
 * any target carries the reserved group `~0u` (nothing is written in that
 * case).
 */
OMMLOD_API size_t ommlod_sortTargetsByGroup(const struct ommlod_GpuOmmTarget* targets, size_t targetCount, uint32_t* groupOffsets);

/* ---- Params fill ---- */

struct ommlod_OmmBakeAddresses
{
  uint64_t targets;
  uint64_t sparseData;
  uint64_t sparseAllocator;
  uint64_t perMicromapGeoGroupOffsets;
  uint64_t perMicromapGeoGroupOffsetStart;
  uint64_t sourceTriangleGroup;  /* per-geometry buffer: group id per source triangle      */
  uint64_t groupInstanceOffsets; /* per-geometry buffer: first source triangle per instance */
  uint64_t materialIndex;        /* per-geometry buffer: material per source triangle       */
};

struct ommlod_OmmBakePerOmm
{
  uint64_t opacityDataAddress;     /* absolute GPU VA for this OMM's opacity data   */
  uint64_t sparseBlockBaseAddress; /* absolute GPU VA for this OMM's sparse blocks  */
};

/*
 * Fill `params` from raw arrays for one micromap geometry (action verb;
 * writes into caller-owned buffer).  Call once per micromap geometry; the
 * library does not aggregate across geometries.
 *
 * `ommDescs`:        [ommCount] OMM descriptors for this geometry, in
 *                    non-decreasing `groupIndex` order, the same order that
 *                    was passed to ommlod_fillOmmBakeTargets: each param
 *                    stores the index of its target in that order, and its
 *                    micromapSubdivisionLevel as the params' level.
 * `perOmm`:          [ommCount] per-OMM GPU VAs.  opacityDataAddress must be
 *                    4-byte aligned: the bake ORs 32-bit words into it.
 * `addresses`:       GPU buffer addresses (mix of per-geometry and global)
 *                    that every emitted params slot references.
 * `firstInstanceIndex`: index of this geometry's first source instance in
 *                    the bake TLAS; the shader subtracts it from the hit
 *                    instance index to read `groupInstanceOffsets`.
 * `micromapGeometryIndex`: index of this micromap geometry; selects its
 *                    entry in the per-geometry group-offset start table.
 * `modelRadius`:     the value ommlod_computeBakeInstances returned.
 * `targetBaseIndex`: index into the global targets buffer for this
 *                    geometry's first target.
 * `targetsPerPlane`: number of consecutive targets one card plane occupies
 *                    in the sorted targets buffer: card triangles per plane
 *                    (1, or 2 for a quad) times 2 when targets are
 *                    front/back interleaved.  The bake steps by it to visit
 *                    each plane of a group once, so it must be nonzero.
 * `frontAndBack`:    nonzero -> emits `2 * ommCount` params (front then
 *                    back interleaved, matching ommlod_fillOmmBakeTargets).
 *
 * Pairing: none.
 *
 * Returns number of params written, or 0 on null pointers, `ommCount == 0`,
 * `targetsPerPlane == 0`, or a decreasing `groupIndex` sequence.
 */
OMMLOD_API size_t ommlod_fillOmmBakeParams(struct ommlod_GpuOmmBakeParams*       params,
                                           const struct ommlod_OmmDesc*          ommDescs,
                                           size_t                                ommCount,
                                           const struct ommlod_OmmBakePerOmm*    perOmm,
                                           const struct ommlod_OmmBakeAddresses* addresses,
                                           uint32_t                              firstInstanceIndex,
                                           uint32_t                              micromapGeometryIndex,
                                           float                                 modelRadius,
                                           uint32_t                              targetBaseIndex,
                                           uint32_t                              targetsPerPlane,
                                           int32_t                               frontAndBack);

/* ---- Histogram ---- */

/* Histogram buckets: levels 0..OMMLOD_MAX_SUBDIVISION_LEVEL plus one spare. */
#define OMMLOD_BAKE_HISTOGRAM_SIZE 14

/*
 * Compute a per-subdivision-level histogram from already-filled bake
 * params (action verb; pure compute).  With the params sorted by level, the
 * prefix sums give each level's range of params, i.e. the ommCount and
 * params offset of one recordBake call per level.
 *
 * `histogram` points to OMMLOD_BAKE_HISTOGRAM_SIZE uints (NULL is a no-op);
 * the function zeroes it then increments per-level counts.  Subdivision
 * levels >= OMMLOD_BAKE_HISTOGRAM_SIZE are silently dropped.
 *
 * Pairing: none.
 */
OMMLOD_API void ommlod_computeOmmBakeHistogram(uint32_t histogram[OMMLOD_BAKE_HISTOGRAM_SIZE],
                                               const struct ommlod_GpuOmmBakeParams* params,
                                               size_t                                paramsCount);

/* ---- Source data ---- */

/*
 * Copy source-triangle `group` and `material` arrays into caller-owned
 * GPU staging buffers (action verb; thin memcpy).  Provided as a typed
 * helper so callers don't have to remember the per-element width.  Each
 * NULL output pointer is skipped, so the function can also be used to
 * copy only one of the two arrays.  Pairing: none.
 */
OMMLOD_API void ommlod_fillOmmBakeSourceData(uint32_t*       sourceTriangleGroupsOut,
                                             uint32_t*       materialIndicesOut,
                                             const uint32_t* sourceTriangleGroups,
                                             const uint32_t* sourceMaterialIndices,
                                             size_t          sourceTriangleCount);

/* ========================================================================== */
/* Skeleton simplification                                                    */
/* ========================================================================== */

struct ommlod_BoneDesc
{
  float    transform[16]; /* 4x4 column-major local transform */
  uint32_t parentIndex;   /* ~0u for root                     */
  float    swayAmplitudeA;
  float    swayAmplitudeB;
  float    leanAmplitude;
};

struct ommlod_SkeletonDesc
{
  const struct ommlod_BoneDesc* bones;
  size_t                        boneCount;
  uint32_t                      rootIndex;
};

struct ommlod_ElementAttachment
{
  uint32_t boneIndex;
  float    transform[16]; /* element-to-skeleton space, 4x4 col-major */
  float    aabbMin[3];
  float    aabbMax[3];
};

struct ommlod_BoneMergeSchedule;

struct ommlod_BoneMergeStep
{
  float    arcLength;
  uint32_t mergedBone;       /* original bone index removed */
  uint32_t elementBoneCount; /* remaining element-bearing bones */
};

/*
 * Create a greedy bone-merge schedule for a wind-animated skeleton.
 *
 * The algorithm computes, for every bone, the linearized motion arc its
 * attached elements would lose if the bone were frozen to its parent;
 * then iteratively merges the cheapest bone into its parent.  The output
 * schedule is the sequence of merges sorted by increasing arc length,
 * usable as a motion-aware LOD schedule on the application side.
 *
 * Inputs:
 *   skeleton          per-bone descriptor (bones array MUST be non-empty).
 *                     rootIndex is the bone whose arc getBoneMergeFrozenArc
 *                     reports; it is not checked to have no parent.
 *   attachments       [attachmentCount] element attachments referencing
 *                     bones by index.
 *   windInfluence     scales leanAmplitude and swayAmplitudeA (swayAmplitudeB is unscaled).  Steps
 *                     are sorted by arc length when windInfluence and the amplitudes are non-negative.
 *
 * Ownership: returned pointer is library-allocated; release via
 *            ommlod_destroyBoneMergeSchedule and only that.
 * Pairing:   create / destroy.
 *
 * Returns NULL on:
 *   - null skeleton, null bones array, boneCount == 0 or >= UINT32_MAX,
 *   - `skeleton->rootIndex >= boneCount`,
 *   - any `bones[i].parentIndex` that is neither ~0u nor < boneCount, or a
 *     parent chain that does not reach a root within boneCount steps,
 *   - null `attachments` with attachmentCount > 0,
 *   - any `attachments[i].boneIndex >= skeleton->boneCount`,
 *   - allocation failure.
 *
 * Callers MUST null-check the return value and skip motion-aware LOD
 * generation entirely when it is NULL: there is no schedule to walk, and
 * `size_t` arithmetic on a zero step count underflows.
 */
OMMLOD_API struct ommlod_BoneMergeSchedule* ommlod_createBoneMergeSchedule(const struct ommlod_SkeletonDesc* skeleton,
                                                                           const struct ommlod_ElementAttachment* attachments,
                                                                           size_t attachmentCount,
                                                                           float  windInfluence);

/*
 * Release a schedule created by ommlod_createBoneMergeSchedule.  Safe to
 * call with NULL.  Counterpart of `create`.
 */
OMMLOD_API void ommlod_destroyBoneMergeSchedule(struct ommlod_BoneMergeSchedule* schedule);

/*
 * Number of merge steps in the schedule.  Returns 0 if `schedule` is
 * NULL.  Cheap accessor; safe to call repeatedly.
 */
OMMLOD_API size_t ommlod_getBoneMergeStepCount(const struct ommlod_BoneMergeSchedule* schedule);

/*
 * Copy up to `count` merge steps into `steps`, sorted by increasing
 * `arcLength`.  Returns the number of entries actually written
 * (<= count).  Returns 0 on null pointers or count == 0.
 */
OMMLOD_API size_t ommlod_getBoneMergeSteps(const struct ommlod_BoneMergeSchedule* schedule, struct ommlod_BoneMergeStep* steps, size_t count);

/*
 * Number of element-bearing bones before any merges (i.e. the head of
 * the elementBoneCount progression).  Used as the initial record by app code
 * that walks the schedule.  Returns 0 if `schedule` is NULL.
 */
OMMLOD_API uint32_t ommlod_getBoneMergeInitialElementBoneCount(const struct ommlod_BoneMergeSchedule* schedule);

/*
 * Motion arc of the root bone after all merges have been applied -
 * i.e. the largest arc the whole skeleton could trace once it has
 * collapsed into a single rigid body.  Returns 0.0f if `schedule` is
 * NULL, and FLT_MAX if no element ends up attached to the root (for
 * example with no attachments).  Used by the app to clamp the motion-aware
 * LOD distance.
 */
OMMLOD_API float ommlod_getBoneMergeFrozenArc(const struct ommlod_BoneMergeSchedule* schedule);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* OMMLOD_H_ */
