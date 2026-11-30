# ommlod Implementation Notes

Internal architecture of the ommlod library, for contributors.
For application-side wiring and the terms used here see [INTEGRATION_NOTES.md](INTEGRATION_NOTES.md).
For host-application context see the parent
[../../IMPLEMENTATION_NOTES.md](../../IMPLEMENTATION_NOTES.md).

## What it does

ommlod is a self-contained C-ABI library that solves three problems for
foliage / vegetation rendering:

1. **Motion-aware skeleton merging.** Given a wind-animated skeleton plus a
   set of per-bone deformable elements, build a greedy schedule of bone
   merges ordered by motion-arc cost. Drives motion-aware LOD: bones that
   move very little can be merged into their parent without visible error.
2. **Mesh simplification with on-demand re-extraction.** Wraps
   meshoptimizer's collapse-recording API and post-processes the history
   into a sorted error schedule, so the application can ask "what does this
   mesh look like at error e?" cheaply, repeatedly.
3. **Opacity Micromap baking infrastructure.** Generates OBB-tree-based OMM
   proxies for foliage geometry, lays out the GPU bake instances and the
   GPU-side parameter tables, and records the actual bake compute dispatches
   on Vulkan or Direct3D 12 command lists. The bake kernel ships as Slang
   source ([shaders/ommlod_omm_bake.slang](shaders/ommlod_omm_bake.slang))
   and as its HLSL port
   ([shaders/ommlod_omm_bake.hlsl](shaders/ommlod_omm_bake.hlsl)); a CPU
   port (`ommlod_cpu_bake.h`) bakes offline over a caller-supplied tracer.

The library is intentionally narrow: it produces data and records GPU work,
but does not own buffers, descriptor sets, pipelines, semaphores, or any
other application-layer Vulkan/DX12 state. Lifetime of every output is
explicit and the application owns it.

## Directory layout

```
libs/ommlod/
  CMakeLists.txt
  LICENSE                       Apache License 2.0, installed with the library.
  cmake/ommlodConfig.cmake.in   Package config for find_package(ommlod CONFIG).
  include/                      Public headers (only these on the public
                                include path).
    ommlod.h                       Core C API: skeleton, simplifier, OMM
                                   proxies, bake helpers, sentinels, error
                                   codes, verb conventions.
    ommlod_vk.h                    Vulkan bake adapter (header-only).
    ommlod_dx12.h                  Direct3D 12 bake adapter (header-only,
                                   C and C++).
    ommlod_cpu_bake.h              CPU bake over a caller-supplied tracer
                                   (OMMLOD_ENABLE_CPU_BAKE).
    ommlod_gpu_types.h             GPU struct layouts. Shared with shaders
                                   via #ifdef __SLANG__ / __HLSL_VERSION.
  src/                          PRIVATE — not on the public include path
                                of the CMake build.
    ommlod_internal.h              allocArray / freeArray heap helpers,
                                   compressUnitVec / decompressUnitVec
                                   octant normal packing, the
                                   simplifier's collapse chain walk.
    ommlod_math.h                  vec3 / Mat3 / Mat4 helpers shared by
                                   the four algebra TUs below.
    ommlod_skeleton.cpp            Bone merge schedule.
    ommlod_simplifier.cpp          meshoptimizer wrapper.
    ommlod_omm.cpp                 OBB-tree OMM proxy generation.
    ommlod_omm_bake.cpp            Host-side bake setup helpers.
    ommlod_omm_bake_cpu.cpp        CPU port of the bake kernel.
  shaders/
    ommlod_omm_bake.slang          GPU compute shader — runs the bake.
    ommlod_omm_utils.slang         Utility module imported by the bake
                                   shader; shipped so Slang consumers can
                                   import it too (the in-tree hit shaders
                                   are GLSL and copy its functions instead).
    ommlod_omm_bake.hlsl           HLSL port of the bake shader (DXIL).
    ommlod_omm_utils.hlsli         HLSL port of the utility module.
  tests/                        ommlod_simplifier_test (ctest), and the
                                ommlod_shader_sync constant check.
  ue/                           ommlod.Build.cs and ommlod.tps for an Unreal
                                Engine ThirdParty module; the module also
                                carries LICENSE, which the .tps names.
```

`target_include_directories(ommlod PUBLIC include PRIVATE src)` —
`include/` is reachable from consumers, `src/` is not. A build that
compiles the .cpp files from its own wrapper translation units (the Unreal
module) puts `src/` on an include path too, but anything in `src/`
(including `ommlod_internal.h` and `ommlod_math.h`) is still for library
maintainers only.

## Public API surface

There are exactly five public headers. Together they form the entire
external contract.

### `include/ommlod.h`

The core C API. Function families:

- **Skeleton merge schedule**:
  `ommlod_createBoneMergeSchedule`, `ommlod_destroyBoneMergeSchedule`,
  `ommlod_getBoneMergeStepCount`, `ommlod_getBoneMergeSteps`,
  `ommlod_getBoneMergeFrozenArc`, `ommlod_getBoneMergeInitialElementBoneCount`.
- **Mesh simplifier**:
  `ommlod_createSimplifier`, `ommlod_destroySimplifier`,
  `ommlod_getSimplificationLevelCount`,
  `ommlod_getSimplificationSchedule`,
  `ommlod_getSimplificationAtError`, `ommlod_simplify`.
- **OMM proxy generation**:
  `ommlod_getDefaultOmmOptions`, `ommlod_createOmmProxies`,
  `ommlod_createOmmFromAABB`, `ommlod_destroyOmmResult`.
- **OMM cost planning**:
  `ommlod_buildOmmCostTree`, `ommlod_ommMicroTrianglesPerArea`,
  `ommlod_estimateOmmLeafBytes`, `ommlod_ommLeafSubdivisionLevels`.
- **Bake setup helpers** (host-side, no GPU touch):
  `ommlod_computeBakeInstances`,
  `ommlod_computeOmmBakeSetup`,
  `ommlod_fillOmmBakeTargets`,
  `ommlod_sortTargetsByGroup`,
  `ommlod_fillOmmBakeParams`,
  `ommlod_computeOmmBakeHistogram`,
  `ommlod_fillOmmBakeSourceData`.

Plus the opaque handles (`ommlod_Simplifier`, `ommlod_BoneMergeSchedule`),
the shared types (`ommlod_SimplificationLevel`, `ommlod_SkeletonDesc`,
`ommlod_BoneDesc`, `ommlod_ElementAttachment`, `ommlod_BoneMergeStep`,
`ommlod_MeshDesc`, `ommlod_OmmDesc`, `ommlod_OmmResult`,
`ommlod_OmmOptions`, `ommlod_OmmSourceEntry`, `ommlod_OmmCostNode`,
`ommlod_BakeInstance`, `ommlod_OmmBakeSetup`, `ommlod_OmmBakeAddresses`,
`ommlod_OmmBakePerOmm`), the option flags (`ommlod_OmmFlagTriangle`,
`ommlod_OmmFlagQuad`, `ommlod_OmmFlagEnableNodeFlattening`,
`ommlod_OmmFlagFitLeafPlanes`, `ommlod_OmmFlagForceNodeFlattening`,
`ommlod_OmmFlagPartitionByMaterial`), the
named sentinels, `OMMLOD_BAKE_HISTOGRAM_SIZE` (14), `OMMLOD_VERSION`, and
the error-code conventions.

The header block also documents memory ownership (library-allocated, no
allocator hook), naming, and thread safety: handles are not thread-safe
across concurrent non-const calls, different handles may be used in
parallel, and the pure-compute functions are thread-safe when their
caller-owned buffers are disjoint.

### `include/ommlod_vk.h`

Vulkan bake adapter. Header-only so each consumer can drive the loader
choice (volk, the standard Vulkan loader, a custom one) from its own
translation unit without configure-time toggles in this library. The
header guards `#include <vulkan/vulkan.h>` behind `#ifndef VK_VERSION_1_0`,
so consumers that already include their loader header (e.g. `volk.h`)
before `ommlod_vk.h` skip the standard-Vulkan include automatically.
Three functions:

- `ommlod_vk_createBakeContext(VkPipeline, VkPipelineLayout)` — wraps
  the caller-owned pipeline (and optional layout) into a small POD
  `ommlod_VkBakeContext*`. No Vulkan resources are created internally;
  the context is a small POD container. Returns `NULL` on a null pipeline
  or allocation failure.
- `ommlod_vk_destroyBakeContext` — frees the wrapper. Does not destroy
  the underlying pipeline or layout (caller-owned).
- `ommlod_vk_recordBake(ctx, cmd, constants)` — records one level
  batch: bind the pipeline, then push the constants and dispatch once
  per chunk of at most 65535 params along Y (advancing
  `paramsBufferAddress`). Two passes per OMM set (opacity bits +
  sparse-block allocation, then sparse data); the application records
  both. Error codes match `ommlod_computeOmmBakeSetup`.

Two binding modes, selected by the layout handle passed at creation:

- **Classic push constants** — `layout != VK_NULL_HANDLE`; `recordBake`
  uses `vkCmdPushConstants` against that layout, which must carry a
  push-constant range covering `ommlod_GpuOmmBakeConstants`.
- **Heap-only** — `layout == VK_NULL_HANDLE`; the pipeline was created with
  `VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT` and `recordBake` pushes
  the constants with `vkCmdPushDataEXT` (`VK_EXT_descriptor_heap` must be
  enabled). This is the mode the in-tree renderer uses. It needs
  `VK_NO_PROTOTYPES` (see ommlod_vk.h).

In both modes the bake TLAS reaches the shader as a device address in
`ommlod_GpuOmmBakeConstants::tlasAddress`; the shader declares no
descriptor bindings.

### `include/ommlod_dx12.h`

`include/ommlod_dx12.h` is the Direct3D 12 counterpart of `ommlod_vk.h`
and drives `shaders/ommlod_omm_bake.hlsl`:
`ommlod_dx12_createBakeContext(pso, rootSignature, pushConstants,
userData)` / `ommlod_dx12_destroyBakeContext` / `ommlod_dx12_recordBake`,
with the same `-1` to `-4` error codes and the same 65535-OMM dispatch
chunking. The kernel reads its constants from root SRV `t0`; the caller's
`ommlod_Dx12PushConstantsFn` puts each constants block there (typically
an upload ring and `SetComputeRootShaderResourceView`). It compiles as C
or C++ (`OMMLOD_DX12_CALL` spells the COM calls for both).

HLSL has no raw pointers, so every 64-bit address the kernel
dereferences is a shader address `(heapSlot << 32) | byteOffset` into a
raw UAV of the SM 6.6 `ResourceDescriptorHeap`, and `tlasAddress` holds
the TLAS SRV's heap slot in its high word. The chunked dispatch advances
`paramsBufferAddress` by plain offset arithmetic, which this encoding
supports (a carry selects the next slot). The header comment spells out
the contract field by field.

### `include/ommlod_cpu_bake.h`

The CPU bake: `ommlod_createCpuSourceGeometry` flattens the sources as
`ommlod_createOmmProxies` does (normals through the inverse transpose of
each source transform), and `ommlod_bakeOmmCpu` runs the kernel's
algorithm per OMM over the caller's `ommlod_CpuTracer` (`enumerate` for
the coverage rays, `occluded` for the AO rays), optionally through the
caller's parallel-for. See `ommlod_omm_bake_cpu.cpp` below.

### `include/ommlod_gpu_types.h`

GPU struct layouts. Single source of truth, consumed by C, C++, Slang and
HLSL through the `#ifdef __SLANG__` / `__HLSL_VERSION` aliasing pattern
(see "GPU bridge" below).
Defines:

- `ommlod_GpuOmmTarget` — one bake target (front or back face of one proxy
  triangle) in bake space: corners `v0` / `v1` / `v2`, plane distance `d`,
  the edge frame `n` / `t` / `b` the shader encodes sampled normals in,
  `backside`, `group` and the `distanceRangeMin` / `distanceRangeMax` clip
  along `-n` (plus one reserved `pad` slot).
  The renderer must see `v0, v1, v2` in the same order the bake did to
  decode the normals.
- `ommlod_GpuOmmBakeParams` — per-OMM dispatch parameters: the target range
  (`firstTarget` / `thisTarget` / `lastTarget` / `targetsPerPlane`),
  geometry / instance / group / base-material indices, `subdivisionLevel`,
  `modelRadius`, and the device addresses of every buffer the bake reads or
  writes (targets, opacity data, sparse blocks, sparse data, sparse
  allocator, material indices, group offsets).
- `ommlod_GpuOmmSparseData` — packed per-fragment record emitted by the
  bake: `nrmMtrl` (28-bit octant-packed normal | 4-bit material offset) and
  `uvAo` (12+12-bit UV | 8-bit relative AO). The bit layout is spelled by
  the `OMMLOD_SPARSE_*` preprocessor constants in the same header, which the
  bake shader's `encodeOmmSparseData` consumes and every decoder must match.
- `OMMLOD_BAKE_GROUP_SIZE` (96) and `OMMLOD_BAKE_MASK_SOURCE` /
  `OMMLOD_BAKE_MASK_TARGET` (0x1 / 0x2) — the workgroup width and the TLAS
  instance masks shared by the shader, the host recorders and
  `ommlod_computeBakeInstances`.
- `ommlod_GpuOmmSparseBlock` — per-block sparse allocator entry:
  `baseIndex` + a 32-bit `bitmask` of populated fragments.
- `ommlod_GpuOmmBakeConstants` — push-constant block read by the bake
  shader: `paramsBufferAddress`, `sceneAddress`, `tlasAddress`,
  `subdivisionLevel`, `superSampleSubdivisionLevel`, `passIndex`,
  `ommCount`.

## Internal layout (`src/`)

### `ommlod_skeleton.cpp` — bone merge schedule

Implements the skeleton merge family in `ommlod.h`.

The algorithm is a greedy pendingArc minimizer:

1. **World transforms** are computed by walking the parent hierarchy from
   each root using a stack-based DFS (O(N²) inner search, but bone counts
   are tens-to-hundreds so a sparse children index is not worth the
   allocation).
2. **`maxAngle` per bone** = `leanAmplitude * windInfluence +
   swayAmplitudeA * windInfluence + swayAmplitudeB`. `swayAmplitudeB` is
   intentionally NOT scaled by `windInfluence`: it represents motion that
   survives at zero wind.
3. **`pendingArc`** = sum over the chain from a child to its merge target
   of `max_corner_distance(b, child_elements) * b.maxAngle`. Empty bones
   have `pendingArc = FLT_MAX` and are never merged; only element-bearing
   bones enter the schedule.
4. **Merge loop** picks the cheapest still-mergeable bone, transfers its
   elements to its merge target, reparents children, and recomputes
   `pendingArc` for affected bones.

`frozenArc` reported back to the caller is the root bone's `pendingArc`
after the full merge — i.e. the arc at which the entire skeleton
collapses into one rigid body. The application uses it as the upper
bound for motion-aware LOD distance.

`ommlod::math::inverse` (in `ommlod_math.h`) returns identity on
near-singular input rather than NaN-poisoning the result. The algorithm
uses the inverse only to project pivot points into element-local space;
identity gives a "wrong but bounded" answer instead of propagating NaN
through `pendingArc` / `frozenArc`. **Do not "fix" this to a hard error**
— an identity inverse biases that element's arc but keeps it finite, and
the rest of the schedule forms normally.

The `Mat4` / `vec3` types come from `ommlod_math.h` (`Vec3` in this file
is an alias). Layout is `m[col*4 + row]` (column-major, glm-compatible).
See the "Math header" note below.

### `ommlod_simplifier.cpp` — meshoptimizer wrapper

Implements the simplifier family in `ommlod.h`.

- `ommlod_createSimplifier` calls `meshopt_simplifyWithRecord` with
  `target_index_count = 0` and `target_error = FLT_MAX`, asking
  meshoptimizer to simplify as far as it can. The simplified index
  buffer is **discarded** — only the per-edge collapse history is kept,
  so any LOD can be rebuilt on demand inside `ommlod_simplify`.
- The collapse history is post-processed into a sorted `schedule` of
  `(error, triangleCount, vertexCount)` levels by simulating each
  triangle's collapse chain twice: first to estimate per-terminal-vertex
  decimation error, then again post-pruning to harvest the actual error
  levels at which triangles vanish.
- A 3 % relative-decimation pruning step undoes every collapse whose error
  exceeds 3 % of its root vertex's decimation error, so the schedule tracks
  the fine collapses.
- `ommlod_simplify` walks the collapse chains up to `targetError`,
  builds a runtime remap and emits the resulting non-degenerate
  triangles. Optionally also emits a per-output-triangle material id.
  Returns the number of **triangles** written.

**Error modes** (all return `0` / `nullptr` — `assert` is deliberately
NOT used here because release builds strip asserts and the function
must fail loud in shipping code):

- any required pointer null,
- `indexCount % 3 != 0`, or an index `>= vertexCount`,
- `vertexPositionsStride` outside `[12, 256]` or not a multiple of 4,
- triangle-count mismatch between `createSimplifier` and `ommlod_simplify`
  (collapse chains would be applied to the wrong indices),
- `vertexCount == 0` or `indexCount == 0`,
- collapse records that form a cycle (meshoptimizer guarantees acyclic
  chains; the walk checks it rather than overflow its stack),
- NaN `targetError`,
- allocation failure.

### `ommlod_omm.cpp` — OMM proxy generation

Implements `ommlod_createOmmProxies`, `ommlod_createOmmFromAABB` and the
cost-planning entry points.

`ommlod_createOmmProxies` is the primary path:

1. **Concatenate** input meshes into a flat vertex/triangle buffer;
   compute the min/max material id over all sources (without
   `ommlod_OmmFlagPartitionByMaterial` the call fails when they span more
   than 16 values, see "Sentinel encodings").
2. **Build an OBB tree** by recursively splitting on the principal axis
   (one tree per material id with `ommlod_OmmFlagPartitionByMaterial`,
   after a stable sort of the triangles by material).
   The principal axis comes from `Eigen::SelfAdjointEigenSolver` on the
   covariance of triangle centroids. Each split uses an SAH-style cost:
   sort centroids along the axis (ties by triangle index, so the order is
   the same with every standard library), run an O(n) "left/right
   accumulating bounds" scan, pick the index that minimizes
   `volume(left) * area(left) + volume(right) * area(right)`.
   Non-finite source positions are rejected up front: they would break
   this order and the byte estimates.
3. **Per leaf, decide bake-vs-flatten** by comparing
   `estimateOmmBytesForLeaf` (proxy + opacity-micromap data cost) against
   `estimateSourceTrianglesBytes` (cost of keeping source triangles
   verbatim). Each card is priced at the fragment level it is emitted
   with (clamped to `OMMLOD_MAX_SUBDIVISION_LEVEL - S`), and both
   estimates saturate at half the `size_t` range. Gated by
   `ommlod_OmmFlagEnableNodeFlattening`; with the
   flag off, every leaf bakes. A leaf holding a material of
   `forceBakeMaterialIds` always bakes, and
   `ommlod_OmmFlagForceNodeFlattening` keeps every other leaf.
4. **Phase 1 (flatten)** — emit each non-baked leaf's source triangles
   verbatim, marking each with `OMMLOD_OMM_INDEX_FULLY_OPAQUE`. Their
   normals and texture coordinates are carried through from the optional
   `ommlod_MeshDesc::vertexNormals` / `vertexTexCoords` streams.
5. **Phase 2 (bake)** — for each baked leaf, emit 3 enclosing proxy
   triangles (or 6 when `ommlod_OmmFlagQuad` is set), one per
   principal-plane projection; with `ommlod_OmmFlagFitLeafPlanes`, fit 3
   local planes instead, all three sharing the leaf's group. The
   per-triangle material slot is the sentinel encoding
   `OMMLOD_OMM_MATERIAL_MICROMAP_BASE - micromapIdx`. Each card's
   fragment level comes from its area, clamped to
   `OMMLOD_MAX_SUBDIVISION_LEVEL - superSampleSubdivisionLevel` so the
   micromap level it also reports stays buildable.

`ommlod_getDefaultOmmOptions()` returns
`flags = ommlod_OmmFlagTriangle | ommlod_OmmFlagEnableNodeFlattening` and
`superSampleSubdivisionLevel = 2`.

`ommlod_buildOmmCostTree` runs steps 1 and 2 with the same split rule and
order and returns the decomposition as a tree; the split rule's size test
is the only one that depends on the card size, so a tree built at the
finest size contains every coarser decomposition.
`ommlod_estimateOmmLeafBytes`, `ommlod_ommMicroTrianglesPerArea` and
`ommlod_ommLeafSubdivisionLevels` expose step 3's estimate and the level
rule of step 5.

`ommlod_createOmmFromAABB` is the cheap path for "no source mesh" cases:
build exactly 3 enclosing equilateral proxy triangles directly from an
AABB. The in-tree application uses it for the coarsest LOD of every plant
(`createFullPlantAabbOmmGeometry` in
`src/forest/plant_lod/plant_lod_omm_proxy.cpp`), which is also the input
of the group bake.

`ommlod_destroyOmmResult` does a blanket `freeArray` over every pointer
field then memsets the struct to zero, so a stale pointer cannot be
reused. Safe to call with NULL.

### `ommlod_omm_bake.cpp` — host-side bake helpers

Implements the bake-setup family in `ommlod.h`. None of these touch the
GPU directly; they prepare the buffers the bake shader will read.

- `ommlod_computeBakeInstances` — aggregates every source's transformed
  AABB into a combined AABB, derives a uniform-scale "bake space"
  transform (`scale = 1.f / length(extent)`), and writes per-instance
  3x4 row-major transforms ready for `VkAccelerationStructureInstance
  KHR` / DX12 `RAYTRACING_INSTANCE_DESC`. Returns `sourceCount + 1`
  (sources first with `mask = OMMLOD_BAKE_MASK_SOURCE`, then the target
  instance with `mask = OMMLOD_BAKE_MASK_TARGET`, `sourceIndex = ~0u`), or
  `0` on missing inputs, `sourceCount == 0` or an empty / non-finite
  combined AABB. Consecutive geometries take cells of a 16x16 grid of
  columns rather than one diagonal line: the bake rays round to a few
  1e-5 bake units instead of 1e-3 at the far end of a large forest, which
  is far below the micro-triangle size.
  `outModelRadius` is half the AO ray length of the bake shader (the AO
  rays reach `2 * modelRadius`): a constant
  (2.0) in normalized bake space, since the combined AABB is scaled to
  unit extent and the value therefore does not track the asset size. It
  is returned via an out-param so the caller threads it through to
  `fillOmmBakeParams::modelRadius` rather than hardcoding it, which lets
  the library change how it is derived without touching call sites.
- `ommlod_computeOmmBakeSetup` — pure compute that reports only buffer
  sizes (caller allocates). Hosts the unsigned-underflow guard: for
  every OMM, `subdivisionLevel >= superSampleSubdivisionLevel`;
  otherwise return `-2`; a level above `OMMLOD_MAX_SUBDIVISION_LEVEL`
  returns `-3`; a super-sample level above
  `OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL` returns `-4`.
  `ommlod_vk_recordBake` enforces all three again at record time. The
  sizes are those of a fresh bake; `sparseDataBufferSize` is the upper
  bound of one record per fragment and face, before the pass-0 readback.
- `ommlod_fillOmmBakeTargets` — writes one (or two if `frontAndBack`)
  `ommlod_GpuOmmTarget` per OMM. **Vertex-stride contract**: stride 0 is
  rewritten to 12 (tightly packed `float[3]`); any other stride must be
  `>= 12`. Lets callers feed an interleaved vertex buffer directly with
  `static_assert(offsetof(YourVertex, position) == 0)` on the consumer
  side, removing a redundant `std::vector<float>` copy.
- `ommlod_sortTargetsByGroup` — group-order check + group-offset lookup
  table. Two-call usage: pass `groupOffsets = NULL` first to learn the
  required count, then call again with allocated memory. Groups with no
  target get `~0u`. The targets must already be in non-decreasing group
  order (returns `0` otherwise).
- `ommlod_fillOmmBakeParams` — per-OMM parameter slots (front/back
  interleaved when `frontAndBack`). Threads through the model radius
  and the GPU buffer addresses needed by the bake shader. `thisTarget`
  is the target's position in `ommDescs` order, so the descriptors must
  be in non-decreasing `groupIndex` order, as `ommlod_createOmmProxies`
  emits them; a decreasing sequence or `targetsPerPlane == 0` returns
  `0`.
- `ommlod_computeOmmBakeHistogram` — fills
  `uint32_t[OMMLOD_BAKE_HISTOGRAM_SIZE]` with the per-level distribution
  so the application can size dispatches uniformly.
- `ommlod_fillOmmBakeSourceData` — typed memcpy helper for the per-
  source group/material arrays.

This translation unit uses the raw-float helpers of `ommlod_math.h`
(`addTransformedAABB`, `mat4x4Mul`, `mat4ColMajorTo3x4RowMajor`,
`loadVec3`, `storeVec3`, `transformPoint3x4`, ...).

### `ommlod_omm_bake_cpu.cpp` — CPU bake

A host port of the bake kernel. The kernel's two passes collapse into one
walk over each OMM's 32-fragment blocks, which are the kernel's waves:
coverage and opacity per fragment (the latched nearest hit of each
sub-sample until one is opaque, the plane-fit softmax and water-filling
over at most 8 planes, the dither), then the block's store threshold and
allocation, then the AO estimates and the encoded records. The back
target traces the same segment reversed, so its nearest hit is the front
ray's farthest one and one enumeration serves both sides.

The result does not depend on the order the tracer reports hits in: at
equal distances the lowest primitive id is the latched sample, and each
ray's coverage is summed in primitive id order. The opacity words are
baked straight into the result array; the sparse blocks and records of
each OMM are copied into the result and released one OMM at a time, so
the peak memory is the result plus one more copy of the sparse output.

The CPU bake works in object space. One bake unit is the source AABB
diagonal, so the kernel's bake-space constants become `modelRadius = 2`
diagonals (AO rays reach twice that), a ray epsilon of
`max(0.05 * modelRadius, 1e-3 diagonals)` and an AO origin offset of
`1e-6 * modelRadius`. Results match the GPU up to rounding.

## GPU bridge: `ommlod_gpu_types.h`

`include/ommlod_gpu_types.h` is the single source of truth for the
layout of every GPU-visible struct. The same physical file is compiled
four different ways:

- **C** (`#include "ommlod_gpu_types.h"` from C TUs).
- **C++** (the same `#include`, with the `extern "C"` guard inside the
  file enforcing C linkage).
- **Slang** (`#include "ommlod_gpu_types.h"` from
  `ommlod_omm_bake.slang`; Slang's preprocessor honors `#include`).
- **HLSL** (the same `#include` from `ommlod_omm_bake.hlsl`, compiled by
  dxc, which predefines `__HLSL_VERSION`).

The bridge is implemented via an `#ifdef __SLANG__` /
`#elif defined(__HLSL_VERSION)` aliasing pattern:

| Type alias        | C / C++             | Slang / HLSL |
|-------------------|---------------------|--------------|
| `ommlod_vec3`     | `float[3]`          | `float3`     |
| `ommlod_uint`     | `uint32_t`          | `uint`       |
| `uint64_t`        | `<stdint.h>`        | built-in     |

All shapes have **identical memory layout** (no padding, no alignment
trickery) — that is the whole point: a struct field `ommlod_vec3 v0`
sits at the same byte offset in every language. The HLSL kernel reads
the structs with `ByteAddressBuffer::Load<T>`, which uses this natural
layout.

The deliberate non-use of a `shaderio` namespace (deviating from
`nvpro_core2`'s `slang_types.h` style): ommlod exposes a flat C API and
these structs are part of its public C ABI surface. Wrapping them in a
C++/Slang namespace would break the C contract.

**Slang search-path requirement** (cross-cuts host and shader): the
runtime Slang compiler (`nvslang::SlangCompiler` in the reference app)
only searches the directories it is explicitly configured with — the *includer*'s directory is NOT auto-
added for transitive includes, unlike `glslangValidator`. The host
therefore MUST add `libs/ommlod/include` to the runtime Slang
compiler's search paths so that `#include "ommlod_gpu_types.h"` from
`ommlod_omm_bake.slang` resolves at runtime.

## The bake shaders

### `shaders/ommlod_omm_bake.slang`

The bake compute shader (`[numthreads(OMMLOD_BAKE_GROUP_SIZE, 1, 1)]`,
i.e. 96 threads; requires the `spvGroupNonUniform`,
`spvGroupNonUniformBallot` and `spvRayQueryKHR` capabilities; the in-tree
renderer compiles it with profile `spirv_1_6`).
It has no descriptor bindings: the only binding is the
`[[vk::push_constant]]` `ommlod_GpuOmmBakeConstants` block, every buffer is
reached through the device addresses in `ommlod_GpuOmmBakeParams`, and the
bake TLAS is reconstructed at each `TraceRayInline` site from
`constants.tlasAddress`. The coverage rays and the reference AO ray are
traced with `OMMLOD_BAKE_MASK_SOURCE` (0x1), i.e. against the source
instances only; the proxy-mesh AO ray uses `OMMLOD_BAKE_MASK_TARGET` (0x2)
and hits the proxy target instance only.

The top of the file declares the **host scene description** the bake reads
source geometry through (`SceneDesc`, `Geometry`, `VertexPosition`,
`VertexTexcoordNormal`, addressed from `constants.sceneAddress`). These
mirror the in-tree `shaders/scene/scene_shaderio.h` layout; a consumer
with a different scene representation replaces those declarations without
touching the rest of the shader.

Two-pass dispatch (`constants.passIndex`):

- **Pass 0** — ray-samples the source geometry for each fragment and
  writes the **opacity bits** (front-side targets only) into the per-OMM
  opacity buffer; per 32-fragment block, a wave ballot of the fragments
  that need a sparse record is turned into one `InterlockedAdd` on the
  sparse allocator counter (`sparseDataAllocatorAddress`, a single
  `uint32_t`) and one `ommlod_GpuOmmSparseBlock` (`baseIndex`, `bitmask`).
  The host reads the counter back to size the sparse-data buffer.
- **Pass 1** — re-runs the same sampling plus AO, and writes one
  `ommlod_GpuOmmSparseData` record (UV, normal, AO, material offset) per
  flagged fragment into `sparseDataBufferAddress`, at
  `2 * (block.baseIndex + popcount(bitmask below the fragment)) +
  backside`, so front and back faces interleave.

Dispatch shape per pass (`OMMLOD_BAKE_GROUP_SIZE` is defined in
`ommlod_gpu_types.h`):

```
fragmentSubdiv = subdivisionLevel - superSampleSubdivisionLevel
dispatchX      = ceil((1u << (2u * fragmentSubdiv)) / OMMLOD_BAKE_GROUP_SIZE)
dispatchY      = ommCount
dispatchZ      = 1
```

The pass-0 skip on backside targets (`if (passId == 0 && target.backside
!= 0) return;`) is a bandwidth/atomic optimization, NOT a correctness
gate. Pass 1 must run on both faces — back-side targets carry their own
AO and per-fragment data slots. **Never copy the pass-0 skip into
pass 1**; doing so silently halves sparse data coverage.

### `shaders/ommlod_omm_utils.slang`

A small Slang module imported by `ommlod_omm_bake.slang`. Its **public
symbols** are:

```slang
public void micro2bary(uint index, uint subdivisionLevel,
                       out float2 bary0, out float2 bary1, out float2 bary2);
public uint bary2indexFromFloat(float u, float v, uint level);
```

`micro2bary` expands a 1-D micro-triangle index into the three
barycentric corners on the parent triangle, following the canonical
Vulkan / DirectX `VK_EXT_opacity_micromap` micro-triangle indexing
scheme (Morton-style row/column interleave plus the per-row XOR
parity flip). Subdivision level 0 returns the parent triangle's
corners directly. `bary2indexFromFloat` is its inverse: the index at
`level` of the micro-triangle containing barycentrics (u, v) = (b1, b2).
A hit shader calls it at the fragment level F to find its sparse block
(`index >> 5`) and bit (`index & 31`).

The rest of the file is internal bit-twiddling: `index2dbary`,
`extractEvenBits` and `prefixEor` back `micro2bary`; `quantizeBary`,
`bary2index` and `interleaveBits` back `bary2indexFromFloat`. None of it
is `public`, so consumers cannot import individual helpers.

What this module deliberately does NOT provide:

- Sparse-data block lookups. The packed-fragment-record layout is
  consumer-private; `ommlod_omm_bake.slang` writes it during the bake
  but the lookup pattern depends on what the consumer chose to bake
  (material id, AO, normals, ...). Roll your own using whichever GPU
  buffer addresses you fed to `ommlod_OmmBakeAddresses::sparseData`.
- Material-id sentinel decoding. The encoding is documented as a
  one-line formula (see "Sentinel encodings" below); consumers
  inline that decode where they need it. The in-tree consumer's
  decode lives in
  [shaders/terrain/stamp_utils.h](../../shaders/terrain/stamp_utils.h)
  (`isPlantMaterialIndex`, `materialIndexToOmmIndex`) and is a useful
  reference.

If you are writing a Slang hit shader that fetches the per-fragment
data the bake wrote, import this module exactly the same way the bake
does and address the record with `bary2indexFromFloat`.

### `shaders/ommlod_omm_bake.hlsl` and `ommlod_omm_utils.hlsli`

The Direct3D 12 port (dxc `-T cs_6_6 -HV 2021 -enable-16bit-types`,
`[WaveSize(32)]`). Statement for statement the Slang kernel, except that
`Ptr<T>` reads and writes go through `ommlodLoad` / `ommlodStore` /
`ommlodAtomic*` on shader addresses, the constants come from root SRV
`t0`, and the TLAS is the heap SRV named by `tlasAddress`. The utility
header prefixes its helpers with `ommlod` (HLSL has no modules) and
exposes `micro2bary` and `ommlodBary2indexFromFloat`.

## Backend split (Vulkan vs DX12)

The library is API-agnostic at its core: every host-side helper
(`ommlod_omm_bake.cpp`, `ommlod_omm.cpp`, `ommlod_simplifier.cpp`,
`ommlod_skeleton.cpp`) computes data structures that work for both
backends.

The only API-specific code is the recorder pair (`ommlod_vk.h`,
`ommlod_dx12.h`) and the kernel's resource access:

- Both wrap a caller-owned compute pipeline + layout/root-signature into
  a small POD context.
- Both expose `recordBake(ctx, cmd, constants)` that binds the pipeline,
  pushes the constants and issues a `Dispatch` with the shape computed
  above.
- Neither owns any GPU resource. The application owns pipeline,
  layout/root-signature, all buffers (TLAS, OMM target buffer, OMM
  bake-params buffer, sparse-data buffer, ...).

A new backend needs one new header on the host side and a kernel with
its resource access. The Slang kernel reads through raw device pointers
and synthesizes its TLAS from an address, which DXIL cannot express, so
Direct3D 12 has its own hand port, `ommlod_omm_bake.hlsl`, that reaches
the same data through shader addresses into the descriptor heap. The two
kernels match statement by statement otherwise; change them (and the CPU
bake) together. The `ommlod_shader_sync` test compares their tuning
constants.

## Math header (`src/ommlod_math.h`)

Private. Header-only `vec3` (arithmetic operators, dot/cross/length/
lengthSq/normalize/min/max), `Mat3` (three columns: `mul`, `transpose`,
`mat3FromCols`), column-major `Mat4` (`mat4Identity`, `mat4FromFloats`,
`mat4FromMat3AndTranslation`, `mul`, `transformPoint`, `translation`,
cofactor `inverse` with the identity fallback described above),
`loadVec3` / `storeVec3` for `float[3]`-style storage, `transformPoint3x4`
for `point * 3x4 row-major`, `addTransformedAABB` for "AABB after 4x4
transform" expansion (used in `computeBakeInstances`), `mat4x4Mul` for
column-major 4x4 multiply on raw floats, and `mat4ColMajorTo3x4RowMajor`
for the conversion that `VkAccelerationStructureInstanceKHR` /
`D3D12_RAYTRACING_INSTANCE_DESC` formats require.

Used by `ommlod_omm_bake.cpp` (raw-float helpers), `ommlod_skeleton.cpp`
and `ommlod_omm.cpp` (the two latter alias `Vec3` onto `vec3`). The
library has no third-party math dependency on its public surface; Eigen
(used by `ommlod_omm.cpp` for the covariance eigen-decomposition) is a
PRIVATE include on the `ommlod` target.

## Verb conventions (`ommlod.h` header block)

The C API uses a closed verb vocabulary so call sites are visually
unambiguous:

| Verb         | Purpose                                                | Pair         |
|--------------|--------------------------------------------------------|--------------|
| `create*`    | Heap-owning lifecycle. Returns library-allocated handle / pointer-fields-populated POD. | `destroy*`   |
| `init*`      | Not used by the C API; left to caller-side C++ wrappers. | `deinit*` |
| `compute*`   | Pure compute, no teardown. Caller passes scratch where needed. | (none)   |
| `fill*`      | Write into a caller-owned buffer.                      | (none)       |
| `sort*`      | Check or establish the order of a caller-owned buffer. | (none)       |
| `simplify`   | Run mesh simplification using a previously created handle. | (none)   |
| `get*`       | Cheap accessor on an existing handle.                  | (none)       |
| `recordBake` | Record GPU commands into the caller's command buffer (in `ommlod_vk.h` / `ommlod_dx12.h`). | (none) |
| `bake`       | Run the CPU bake into a library-allocated result (`ommlod_cpu_bake.h`). | `destroy*` |

**Forbidden**: `build*`, `generate*`, `make*`, `allocate*`, `free*`,
`new*`, `delete*`; every `create*` pairs with a `destroy*`.

## Sentinel encodings

- **`OMMLOD_OMM_INDEX_FULLY_OPAQUE = (uint32_t)-2`.** Matches the
  Vulkan / DXR `..._FULLY_OPAQUE` special index, used in `ommIndices`
  for source triangles kept by the flatten phase.
- **`OMMLOD_OMM_MATERIAL_MICROMAP_BASE = (uint32_t)-2`.** Used to
  encode card micromap indices through the same `perTriangleMaterial`
  slot that carries regular material IDs:

  ```
  Encode  (host, ommlod_omm.cpp):
    perTriangleMaterial[i] = OMMLOD_OMM_MATERIAL_MICROMAP_BASE - micromapIdx
                           = (uint32_t)(-2 - micromapIdx)

    micromapIdx = 0  ->  0xFFFFFFFE
    micromapIdx = 1  ->  0xFFFFFFFD
    ...

  Decode  (consumer hit shaders):
    localIdx = -(int)materialId - 2
  ```

  The bake shader itself never decodes the sentinel: it reads the source
  triangle's regular material index and stores it relative to
  `ommlod_GpuOmmBakeParams::baseMaterialIndex` (the `- baseMaterialIndex`
  in `ommlod_omm_bake.slang`). Only hit shaders that land on a proxy
  triangle perform the decode above.

  Reserved values:

  - `0` to `0x7FFFFFFE` — regular material IDs. `ommlod_createOmmProxies`
    rejects larger ids and, without `ommlod_OmmFlagPartitionByMaterial`,
    calls whose ids span more than 16 values (the bake's 4-bit material
    offset; partitioned leaves hold one material at offset 0); a source id
    of `~0u` ("no material") is replaced by the call's smallest id.
  - `0xFFFFFFFF (-1)` — reserved (Vulkan's
    `VK_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_TRANSPARENT_EXT`); never
    written.
  - `0xFFFFFFFE (-2)` and below — micromap index `m` at `-2 - m`.

  `OMMLOD_OMM_INDEX_FULLY_OPAQUE` has the same value as `BASE - 0` but
  lives only in `ommIndices`, while the sentinel lives only in
  `perTriangleMaterial`; the two parallel arrays never share a slot, so
  nothing has to disambiguate them. Regular IDs stay below bit 31, so
  the sign separates them from sentinels; counting down from `-2`
  keeps `-1` unused and the decode to one negate and subtract.

## Error-code conventions

| Returned by                          | Convention                                                            |
|--------------------------------------|-----------------------------------------------------------------------|
| `int32_t`-returning entry points     | `0` = success, `-1` = invalid argument or allocation failure, `-2` = inconsistent levels (a micromap level below S, or not the fragment level plus S), `-3` = micromap level above `OMMLOD_MAX_SUBDIVISION_LEVEL`, `-4` = super-sample level above `OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL`. `ommlod_buildOmmCostTree` also returns `1` for an insufficient capacity. |
| `size_t`-returning entry points      | `0` = invalid input / no output produced. **Not** signaled via `assert` because release builds strip asserts. |
| Handle-returning `create*` calls     | `NULL` on failure. The matching `destroy*` is safe to call with `NULL`. |

Allocation failures follow the same conventions: every entry point catches
`std::bad_alloc` and returns its failure value, so no exception crosses the
C API.

The `-2`, `-3` and `-4` level codes are enforced at pre-flight
(`ommlod_computeOmmBakeSetup`), at GPU-record time
(`ommlod_vk_recordBake`, `ommlod_dx12_recordBake`) and by the CPU bake.
Same codes everywhere so callers can branch uniformly.

## CMake integration

Inside the library:

- `target_include_directories(ommlod PUBLIC include PRIVATE src)` — see
  the layout note above. The PUBLIC entry uses the `BUILD_INTERFACE` /
  `INSTALL_INTERFACE` generator-expression split so the same target
  works in both the build tree and after `cmake --install`.
- The `eigen` include directory is PRIVATE. It is an implementation
  detail; consumers don't need it.
- meshoptimizer is compiled into `ommlod`: its `.cpp` files are listed
  explicitly rather than `file(GLOB ...)`-ed for deterministic builds, and
  its source directory is a build-interface-only system include for
  in-tree consumers. It is not installed and no public header includes it.
- `add_library(ommlod::ommlod ALIAS ommlod)` is the canonical name for
  consumers; the installed export uses the same `ommlod::` namespace so
  `find_package(ommlod CONFIG)` users see identical spelling at the call
  site.
- External-dependency paths (meshoptimizer source dir, Eigen include
  dir) live behind `OMMLOD_MESHOPTIMIZER_SOURCE_DIR` /
  `OMMLOD_EIGEN_INCLUDE_DIR` cache variables. Defaults are this repo's
  copies (`external/meshoptimizer/src`, `external/eigen`); standalone
  builds override them on the cmake command line. CMake configure fails
  fast (with a precise message naming the missing probe file) if either
  path is wrong, so a misconfigured external never reaches the compiler.
- The meshoptimizer copy must define `MESHOPT_NVIDIA_RECORD_VERSION` 2
  or later (the NVIDIA per-wedge collapse record patch): configure checks
  the header and `ommlod_simplifier.cpp` has an `#error` for builds that
  bypass the CMake file.
- Builds that compile meshoptimizer themselves need only `simplifier.cpp`
  (`meshopt_simplifyWithRecord`) and `indexgenerator.cpp`
  (`meshopt_generatePositionRemap`) for `ommlod_simplifier.cpp`.
  `allocator.cpp` defines just `meshopt_setAllocator`, plus the allocator
  storage when `MESHOPTIMIZER_ALLOC_EXPORT` is defined (otherwise the
  storage is inline in `meshoptimizer.h`), so add it only for one of those.
  The other ommlod sources do not use meshoptimizer.
- `OMMLOD_ENABLE_CPU_BAKE` (ON) adds `ommlod_omm_bake_cpu.cpp` and
  `ommlod_cpu_bake.h`.
- `OMMLOD_BUILD_TESTS` builds `ommlod_simplifier_test` and registers the
  `ommlod_shader_sync` check (ctest); ON standalone, OFF under
  `add_subdirectory`.
- `set_target_properties(ommlod PROPERTIES FOLDER "libs")` puts the
  library under a `libs/` filter in VS Solution Explorer.

Install / export — only generated when `OMMLOD_INSTALL` is ON
(defaults to ON for standalone builds, OFF when the file is consumed
via `add_subdirectory`):

- `install(TARGETS ommlod EXPORT ommlodTargets ...)` plus
  `install(EXPORT ... NAMESPACE ommlod::)` produce a
  `ommlodTargets.cmake` import file under
  `${CMAKE_INSTALL_LIBDIR}/cmake/ommlod`.
- `configure_package_config_file(cmake/ommlodConfig.cmake.in ...)` +
  `write_basic_package_version_file(... COMPATIBILITY SameMinorVersion)`
  produce `ommlodConfig.cmake` and `ommlodConfigVersion.cmake` next to
  the targets file. Together they make `find_package(ommlod CONFIG)`
  work after a standard install.
- The shaders ship as source under
  `${CMAKE_INSTALL_DATADIR}/ommlod/shaders` (typically
  `share/ommlod/shaders`): the Slang files with `OMMLOD_INSTALL_SLANG`,
  the HLSL files with `OMMLOD_INSTALL_HLSL` (both ON). The package config
  exposes their location as `ommlod_SHADER_DIR` (when any is installed),
  and the installed header directory as `ommlod_INCLUDE_DIR`, so
  consumers can feed both to their runtime shader compiler without
  guessing where the installer dropped them.
- The library does not compile its shaders — they are part of the
  target's source list (so the IDE shows them; the HLSL files are marked
  `HEADER_FILE_ONLY` so Visual Studio does not hand them to fxc) but the
  application is responsible for compiling them at runtime (the
  reference app uses `nvslang::SlangCompiler`). See INTEGRATION_NOTES.md
  "Slang shader integration" and "HLSL shader integration" for the
  runtime search-path requirements.

## See also

- [INTEGRATION_NOTES.md](INTEGRATION_NOTES.md) — application integration
  step-by-step.
- [../../IMPLEMENTATION_NOTES.md](../../IMPLEMENTATION_NOTES.md) — host
  application architecture; explains how the in-tree forest module
  consumes this library at scale.
