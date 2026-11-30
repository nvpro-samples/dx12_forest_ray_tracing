# ommlod Integration Notes

Standalone integration guide for embedding ommlod into a renderer.
Covers LOD generation, instance grouping, OMM proxy generation, the
two-pass GPU OMM bake, BLAS wiring, and runtime hit-shader decoding.

ommlod is a small, self-contained C-ABI library that produces:

- **Mesh LODs** — runs `meshoptimizer` to its asymptote and exposes the
  collapse history as a queryable schedule (`get-LOD-at-error`).
- **Motion-aware bone-merge schedules** — for skinned assets, produces
  a sequence of bone collapses ordered by motion-arc cost so that
  high-LOD skeletons share animation parameters with lower-LOD
  skeletons.
- **Opacity Micromap (OMM) proxies** — coarser meshes (or AABB
  surfaces) that scale OMM cost by surface area instead of source
  triangle count.
- **A GPU OMM bake** — a compute shader (Slang for Vulkan, HLSL for
  Direct3D 12) that writes opacity bits and packed per-fragment data into
  a sparse buffer, driven by a tiny C recorder you bind into your own
  command-buffer chain.
- **A CPU OMM bake** — the same algorithm on the host, over a ray tracer
  you supply (`ommlod_cpu_bake.h`), for offline cooks without a GPU bake
  path.

For the library's internal architecture see
[IMPLEMENTATION_NOTES.md](IMPLEMENTATION_NOTES.md).

## Terms

- **Proxy mesh**: the whole output of `ommlod_createOmmProxies` or
  `ommlod_createOmmFromAABB` — kept ("flattened") source triangles plus
  cards.
- **Card**: one OMM-carrying proxy triangle (with `ommlod_OmmFlagQuad`,
  a quad of two such triangles). Each card triangle has its own
  micromap and is a bake target.
- **Group** has three meanings, kept apart by their qualifier:
  - *OBB leaf group* — the leaf of the OBB tree a card and its source
    triangles belong to (`ommlod_OmmDesc::groupIndex`,
    `ommlod_GpuOmmTarget::group`, `perSourceTriangleGroup`).
  - *OMM group* — the application's set of instances that share one
    proxy mesh and are baked together (one micromap geometry).
  - *Level batch* — the bake params of one subdivision level, recorded
    as one `ommlod_vk_recordBake` call (§4.4).
- **Fragment** vs **micro-triangle**: a fragment is a shading cell at
  the card's fragment level F and owns one sparse record; a
  micro-triangle is an opacity cell at the micromap level F + S and
  owns one opacity bit. Each fragment covers 4^S micro-triangles.

## End-to-end timeline

The integration follows six phases, from scene load to per-hit shading:

```
[scene load, CPU — Phase 1: LOD generation]
  - one ommlod_Simplifier per unique source mesh
  - one ommlod_BoneMergeSchedule per skinned object
  - per LOD candidate: ommlod_simplify -> simplified mesh

[scene load, CPU — Phase 2: OMM proxy generation]
  - per OMM group: ommlod_createOmmProxies (or ommlod_createOmmFromAABB
    for AABB-only proxies)

[device init, GPU — Phase 3: Bake pipeline + bake context]
  - compile ommlod_omm_bake.slang
  - create your compute pipeline (+ push-constant-only layout, or
    heap-only)
  - ommlod_vk_createBakeContext

[scene load, GPU — Phase 4: Two-pass GPU bake]
  - PASS 0 (opacity bits + sparse-block allocation):
      ommlod_computeBakeInstances     -> bake TLAS layout + modelRadius
      ommlod_fillOmmBakeTargets        -> per-OMM bake targets
      ommlod_sortTargetsByGroup x2
      ommlod_fillOmmBakeParams
      ommlod_computeOmmBakeHistogram
      ommlod_vk_recordBake             -> compute dispatch (per subdiv level)
      readback sparse allocator counter -> size sparse-data buffer

[between bake passes — Phase 5: Wire OMMs into the BLAS]
  - vkCreateMicromapEXT + vkCmdBuildMicromapsEXT
  - chain VkAccelerationStructureTrianglesOpacityMicromapEXT into the
    BLAS-build geometry's triangles.pNext

[scene load, GPU — Phase 4 continued]
  - PASS 1 (sparse data): passIndex=1, against the OMM-linked geometry,
    writing front- and back-face records into the sized buffer

[runtime, per-hit — Phase 6: Hit-shader integration]
  - import ommlod_omm_utils for bary2indexFromFloat / micro2bary
  - inline your own sentinel decode + sparse-record lookup — ommlod
    ships no hit-side helpers for either (see Phase 6)

[device deinit]
  - ommlod_vk_destroyBakeContext
  - vkDestroyPipeline (+ vkDestroyPipelineLayout)
```

Phases 1–2 are pure CPU work and can be cached to disk so repeat scene
loads skip them. Phases 3–5 are GPU work but still one-shot per scene.
Phase 6 is per-frame.

## What ommlod decides, and what it leaves to you

ommlod is a set of primitives, not a LOD system. It answers four
questions and nothing else:

| ommlod decides | you decide |
|---|---|
| which triangles survive at a given object-space error (simplifier) | which errors to evaluate, and how they relate to screen pixels |
| in which order bones merge, and the motion arc each merge hides (schedule) | how many LODs to build, and how many instances each one emits |
| per OBB leaf, whether to bake an OMM card or keep the source triangles (proxy generator) | the byte costs that drive that choice, and whether to keep the proxy at all |
| opacity bits and per-fragment shading records (GPU bake) | when to bake, where the data lives, and how hit shaders read it back |

The section "From primitives to a LOD ladder" describes how the in-tree
application combines these primitives. Re-deriving one of those policy
rules as a count or a constant where the reference expresses it as an
error produces visible defects; read that section before designing your
own.

## Required reading first

Eight contracts every integrator must understand before writing code.
The first five are about meaning; the last three are about mechanics.

1. **Every error is an object-space distance in the units of your vertex
   positions.** `targetError` for the simplifier and for the proxy
   generator is the same quantity: the largest deviation a
   collapse or a card may introduce, measured in the source mesh's own
   space. If instances are scaled, divide the desired world-space error
   by the largest instance scale before calling. Nothing in ommlod knows
   about pixels, distances or cameras; see "From primitives to a LOD
   ladder" for the conversion the reference application uses.
2. **Every OMM has two levels, and the library sets both.** The bake
   super-samples opacity `superSampleSubdivisionLevel` (S) levels finer
   than the shading fragments. Set S once in `ommlod_OmmOptions`; each
   `ommlod_OmmDesc` then carries the fragment level `subdivisionLevel`
   (F, clamped to `12 - S`) and the micromap level
   `micromapSubdivisionLevel` (`F + S`). Build the micromap in Phase 5 at
   `micromapSubdivisionLevel`, size the sparse blocks from F, and pass the
   same S to the bake (§4.2). Never add S by hand.
3. **Flattening keeps source triangles verbatim; it never simplifies
   them.** With `ommlod_OmmFlagEnableNodeFlattening` set (the default)
   an OBB leaf that is cheaper to keep than to bake is copied into the
   output as-is. If you want those triangles reduced, simplify the mesh
   before handing it to `ommlod_createOmmProxies`. A material that must
   always be carded goes in `ommlod_OmmOptions::forceBakeMaterialIds`
   (§2.3).
4. **Every piece of geometry that moves with a bone must be an element
   attached to that bone.** The merge schedule only sees the
   attachments you give it. A whole trunk described as one element on
   the root is invisible to the motion-arc computation and can never be
   merged or animated at any LOD.
5. **Per-triangle OMM data is addressed by position in the traced
   geometry's index buffer.** `ommIndices`, `perTriangleMaterial` and
   `ommlod_OmmDesc::geometryTriangleIndex` are all positions in
   `result.indices`. Any repacking, splitting or reordering of that
   index buffer downstream must carry the same permutation, or hits
   will read valid but wrong micromaps with no error anywhere. Vertex
   order within a triangle is part of the format too (see the
   `ommlod_GpuOmmTarget` comment in `ommlod_gpu_types.h`).
6. **Every `ommlod_*` return is a hard signal.** `int32_t` returns are
   `0` on success and negative on failure (codes in each function's
   header comment); `NULL` handles are failure; a `size_t` `0` is
   failure except where it is a valid empty answer (bone-merge steps
   with nothing to merge, `ommlod_simplify` when everything collapses,
   `ommlod_sortTargetsByGroup` on zero targets). ommlod never throws and
   never asserts on caller input.
7. **Lifecycle verbs are paired.** Every `create*` is matched by
   exactly one `destroy*`. The matching `destroy*` is safe to call
   with `NULL` (so failure paths are linear).
8. **GPU bridge requires a shader search-path entry.** When you compile
   `libs/ommlod/shaders/ommlod_omm_bake.slang` (or your own shader
   that imports `ommlod_omm_utils.slang`), add `libs/ommlod/include`
   to the runtime Slang search paths. Without it,
   `#include "ommlod_gpu_types.h"` from the Slang side fails at runtime
   even though a build-time `glslangValidator`-style include resolution
   would find it.  The HLSL kernel needs the same directory on dxc's
   include path.

The code samples below are written for Vulkan and use
`nvslang::SlangCompiler` and `nvvk::*` from nvpro_core2 for brevity.
Neither is required; any Slang front end and any Vulkan helper layer
works. The Direct3D 12 path has the same structure; see the Direct3D 12
notes at the end of Phase 3 and the header comment of `ommlod_dx12.h`.

## Linking the library

ommlod can be consumed in two ways. Both end up linking the same
target; both expose the canonical link name `ommlod::ommlod`.

### Option A — In-tree subdirectory (this repo's setup)

```cmake
add_subdirectory(libs/ommlod)
target_link_libraries(your_target PRIVATE ommlod::ommlod)
```

When `libs/ommlod/CMakeLists.txt` is consumed as a subdirectory of a
larger project, the install rules are off by default (`OMMLOD_INSTALL`
defaults to OFF), so the parent project keeps full control of its own
install layout. Set `-DOMMLOD_INSTALL=ON` to opt in.

A copy of `libs/ommlod/` outside this repository needs the two dependency
paths set before the `add_subdirectory` call (see Option B for what they
point at):

```cmake
set(OMMLOD_MESHOPTIMIZER_SOURCE_DIR /abs/path/to/meshoptimizer/src)
set(OMMLOD_EIGEN_INCLUDE_DIR /abs/path/to/eigen)
add_subdirectory(path/to/ommlod ommlod)
```

The library brings its `meshoptimizer.h` onto your include path (build
interface only); its only other dependency (`eigen`) is hidden behind a
PRIVATE include directive in `libs/ommlod/CMakeLists.txt`.

`ommlod.lib` embeds the object files of its meshoptimizer copy (1.0 plus
the `meshopt_simplifyWithRecord` extension), so it conflicts with any
other meshoptimizer in the same link: which definition each `meshopt_*`
call binds to then depends on link order. Use one meshoptimizer per link,
or check that the declarations your code calls match ommlod's copy.

### Option B — Standalone build + `find_package`

This is the lift-out path: copy `libs/ommlod/`, this repo's meshoptimizer
copy (`external/meshoptimizer`) and an Eigen copy anywhere on disk, build,
install, then consume from your own project via `find_package`
(upstream meshoptimizer lacks `meshopt_simplifyWithRecord`; configure
checks for it).

```bash
# Build + install ommlod somewhere (the install prefix is wherever
# your downstream project will look — for example a global install
# tree or a per-project _install/ directory).
cmake -S /abs/path/to/ommlod -B /tmp/ommlod-build \
      -DOMMLOD_MESHOPTIMIZER_SOURCE_DIR=/abs/path/to/external/meshoptimizer/src \
      -DOMMLOD_EIGEN_INCLUDE_DIR=/abs/path/to/eigen \
      -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/ommlod-build --config Release
cmake --build /tmp/ommlod-build --config Debug
cmake --install /tmp/ommlod-build --config Release --prefix /abs/path/to/install
cmake --install /tmp/ommlod-build --config Debug --prefix /abs/path/to/install
```

Install every configuration your consumer builds in: with MSVC a release
`ommlod.lib` does not link into a debug executable (runtime library and
`_ITERATOR_DEBUG_LEVEL` mismatch). The debug library is `ommlodd.lib`, and
the exported targets select the matching one per configuration. With a
single-configuration generator, use one build tree per `CMAKE_BUILD_TYPE`.

Then in the consumer project's `CMakeLists.txt`:

```cmake
list(APPEND CMAKE_PREFIX_PATH "/abs/path/to/install")
find_package(ommlod 1.2 CONFIG REQUIRED)
target_link_libraries(your_target PRIVATE ommlod::ommlod)
```

The package config also exports two paths the consumer needs at
runtime to set up its Slang compiler — see "Slang shader integration"
below:

| Variable                | Purpose                                                |
|-------------------------|--------------------------------------------------------|
| `ommlod_SHADER_DIR`     | `share/ommlod/shaders/` (where `.slang` files live).   |
| `ommlod_INCLUDE_DIR`    | `include/`; needed because Slang `#include`s `ommlod_gpu_types.h` from there at runtime, not just at build time. |

The two cache variables in the build command above,
`OMMLOD_MESHOPTIMIZER_SOURCE_DIR` and `OMMLOD_EIGEN_INCLUDE_DIR`, are the
required overrides when building outside this repo. Both must point at
directories that contain the expected probe files (`simplifier.cpp`,
`Eigen/Core`); CMake configure fails fast if either of them is wrong.

## Phase 1 — LOD generation (CPU, scene load)

For each unique source mesh you want LODded, build **one simplifier**
that becomes the source of truth for "what does this mesh look like at
error e?". For each skinned object that needs motion-aware LOD, build
**one bone-merge schedule**. Then evaluate as many LOD candidates as
you want against the simplifier.

### 1.1 — Build a simplifier per source mesh

```cpp
// Your renderer's vertex type. `position` MUST be at offset 0 to use the
// strided API; otherwise you have to copy positions into a flat float[3]
// array first.
struct Vertex {
    float position[3];   // <-- offset 0
    float normal[3];
    float texcoord[2];
};
static_assert(offsetof(Vertex, position) == 0,
              "ommlod_createSimplifier reads positions from offset 0 of stride");

ommlod_Simplifier simp = ommlod_createSimplifier(
    indices.data(),                 // uint32_t[]
    indices.size(),                 // total index count = triCount * 3
    &vertices.data()->position[0],  // base of position stream
    vertices.size(),
    sizeof(Vertex));                // stride
if (!simp) {
    LOG_WARN("ommlod_createSimplifier failed; skipping this mesh");
    return; // continue with the rest of the scene
}

// ... use simp ...

ommlod_destroySimplifier(simp);
```

API contract:

- Returns `NULL` on null pointers, zero-sized inputs,
  `indexCount % 3 != 0`, an index `>= vertexCount`, a stride outside
  `[12, 256]` or not a multiple of 4, or allocation failure.
- Pairs with `ommlod_destroySimplifier`.

A null return is logged but not fatal: degenerate meshes are simply
skipped during LOD estimation. Every downstream loop must null-check
before calling `ommlod_simplify` or `ommlod_getSimplificationAtError`.

### 1.2 — Build a bone-merge schedule per skinned object

Skinned objects need a motion-aware schedule so that bones with small
motion arcs can be merged into their parents at higher LODs without
visible error.

```cpp
// One bone descriptor per bone in the source skeleton.
std::vector<ommlod_BoneDesc> boneDescs(skeleton.bones.size());
for (size_t bi = 0; bi < skeleton.bones.size(); bi++) {
    const Bone&      bone = skeleton.bones[bi];
    ommlod_BoneDesc& bd   = boneDescs[bi];
    std::memcpy(bd.transform, bone.transform, sizeof(float) * 16);
    bd.parentIndex    = bone.parentIndex;        // ~0u for the root
    bd.swayAmplitudeA = bone.windSwayAmplitudeA;
    bd.swayAmplitudeB = bone.windSwayAmplitudeB;
    bd.leanAmplitude  = bone.windLeanAmplitude;
}

ommlod_SkeletonDesc skelDesc{};
skelDesc.bones     = boneDescs.data();
skelDesc.boneCount = boneDescs.size();
skelDesc.rootIndex = skeleton.rootIndex;

// One attachment per element of the rendered object that is bound to a
// bone (a leaf branch on a tree, an arm of a character, etc.).
std::vector<ommlod_ElementAttachment> attachments;
for (const Element& e : object.elements) {
    ommlod_ElementAttachment att{};
    att.boneIndex = e.boneIndex;        // < skelDesc.boneCount
    std::memcpy(att.transform, e.localTransform, sizeof(float) * 16);
    att.aabbMin[0] = e.aabbMin[0]; /* ... y, z */
    att.aabbMax[0] = e.aabbMax[0]; /* ... y, z */
    attachments.push_back(att);
}

ommlod_BoneMergeSchedule* schedule = ommlod_createBoneMergeSchedule(
    &skelDesc,
    attachments.data(),
    attachments.size(),
    /*windInfluence=*/1.0f);

if (schedule) {
    size_t stepCount = ommlod_getBoneMergeStepCount(schedule);
    std::vector<ommlod_BoneMergeStep> steps(stepCount);
    ommlod_getBoneMergeSteps(schedule, steps.data(), stepCount);

    uint32_t initialElementBoneCount = ommlod_getBoneMergeInitialElementBoneCount(schedule);
    float    frozenArc               = ommlod_getBoneMergeFrozenArc(schedule);
    // ... copy into your application's per-LOD bone-merge table ...

    ommlod_destroyBoneMergeSchedule(schedule);
}
```

API contract:

- Returns `NULL` on null skeleton, empty `bones[]`,
  `rootIndex >= boneCount`, a `parentIndex` that is neither `~0u` nor a
  valid bone or a parent chain with a cycle, NULL `attachments` with
  `attachmentCount > 0`, any `attachments[i].boneIndex >= boneCount`, or
  allocation failure.
  Out-of-range indices cause a `NULL` return, NOT silent clamping.
- Pairs with `ommlod_destroyBoneMergeSchedule`.

A null return means motion-aware LOD is disabled for this object;
every other phase still runs as normal. Beware `size_t` underflow if
you compute things like `mergeRecords.size() - 1` immediately after a
null return — it wraps to `SIZE_MAX`.

What the inputs mean:

- **Amplitudes are angles in radians**: the largest rotation a bone
  undergoes about its pivot under the wind the LOD is built for. Each
  bone's effective angle is
  `lean * windInfluence + swayA * windInfluence + swayB`. `swayB` is
  deliberately not scaled: it stands for motion that survives at zero
  wind. Pass 0 for terms your animation model does not have.
- **`windInfluence` is a scalar in [0, 1)**, the fraction of the
  authored amplitudes the LOD should be built for. The reference
  derives it from a wind speed as `w / (w + 2)` and passes about
  0.17 for its default wind (`w = 0.4`). Passing 1.0 builds the ladder
  for a storm: every arc is ~6x larger, every LOD transition ~6x
  further away.
- **An element is the unit of rigid motion.** For each attachment the
  library computes, for every bone on the chain from the element's bone
  up to the merge target, the distance from that bone's pivot to the
  element's farthest AABB corner, times that bone's angle, and sums
  them; that is the motion arc the merge would freeze. Anything not
  described as an element on the bone that moves it does not enter
  this sum. Describe a segmented trunk as one element per segment on
  that segment's bone, not as one element on the root. If your bone
  binding is per vertex, split geometry at bone boundaries before
  building elements; a spatial partition that ignores bones gives the
  wrong pivot to a third of the vertices.
- **Transforms are column-major 4x4**; `ommlod_ElementAttachment::
  transform` is the element's local frame in which `aabbMin/Max` are
  expressed, `ommlod_BoneDesc::transform` is the bone's local
  transform relative to its parent.

What the outputs mean, and how the reference consumes them:

- Steps come sorted by increasing `arcLength`. Step `k` merges
  `mergedBone` into its current merge target (its parent, or whatever
  the parent was merged into earlier); after it, `elementBoneCount`
  element-bearing bones remain. Each step is therefore a candidate LOD
  with `elementBoneCount` rigid instances and a motion error of
  `arcLength`.
- To rebuild the group a bone belongs to after `k` steps, replay the
  first `k` steps with a union-find: `merged -> its target`, where a
  target that was itself merged earlier resolves to its survivor. This
  reproduces the library's internal `mergeTargetIndex` exactly and is
  how the reference maps LOD `n` bones to LOD `n+1` bones for
  transition blending.
- The schedule never merges across disconnected roots. A skeleton with
  several roots ends at one group per root, not one group. Choose a
  skeleton root (or add one) if you need a single rigid terminal.
- `frozenArc` is the arc of the fully merged skeleton, i.e. the motion
  error of rendering the plant as one rigid body; the reference uses it
  as the distance at which animation can stop.
- The schedule depends only on skeleton and attachments, not on
  geometry resolution. Build it once per asset and share it across
  every geometric LOD.

### 1.3 — Evaluate LOD candidates

For each candidate object-space error, ask the simplifier how the mesh
would look at that error. The reference application calls this quantity
the "small-world error": the error expressed in the space of the
unscaled source mesh. It derives it from a screen-space pixel budget and
a distance (see "From primitives to a LOD ladder"); the library only
sees the resulting distance.

```cpp
// smallWorldError is in source-mesh units. If the mesh is instanced with
// a scale, the error must shrink by the largest scale so that the
// world-space deviation stays within budget.
const float targetError = smallWorldError / maxObjectScale;

ommlod_SimplificationLevel level =
    ommlod_getSimplificationAtError(simp, targetError);
if (level.triangleCount == 0)
    return; // div-by-zero downstream otherwise

// level.triangleCount and level.vertexCount tell you how big the
// simplified mesh would be. Use these to estimate memory / accel-
// structure cost before committing to producing the simplified mesh.
```

`getSimplificationAtError` is a cheap lookup into the simplifier's
internal collapse history; it does NOT actually simplify the mesh.
`ommlod_getSimplificationLevelCount` / `ommlod_getSimplificationSchedule`
expose the whole schedule (entry 0 is the unsimplified mesh at error 0).

To actually emit a simplified mesh:

```cpp
// Size the destination from the schedule lookup: ommlod_simplify writes at
// most level.triangleCount triangles for the same targetError (the write
// count can be lower, never higher). ommlod_simplify takes no capacity
// argument, so the two calls must use the same targetError.
std::vector<uint32_t> outIndices(level.triangleCount * 3);
std::vector<uint32_t> outMaterialIds; // optional; one per output triangle
if (perTriangleMaterialIds) outMaterialIds.resize(level.triangleCount);

size_t outTriCount = ommlod_simplify(
    outIndices.data(),
    perTriangleMaterialIds ? outMaterialIds.data() : nullptr,
    simp,
    originalIndices.data(),
    originalIndices.size(),                       // == triCount * 3
    perTriangleMaterialIds,                       // nullable
    targetError);
outIndices.resize(outTriCount * 3);
if (perTriangleMaterialIds) outMaterialIds.resize(outTriCount);
```

API contract:

- `ommlod_simplify` returns the **number of output triangles** (so the
  valid index range is `outTriCount * 3`), or `0` on failure.
- Simplification only rewrites the index buffer; vertices are reused
  as-is. Per-triangle material IDs are remapped 1:1 — pass the optional
  `destinationMaterials` pointer to receive them back compacted.
- **Pitfall**: the `indexCount` argument MUST equal the `indexCount`
  you originally passed to `ommlod_createSimplifier` (and likewise the
  underlying triangle count must match). Mismatches return `0` rather
  than producing garbage.
- `level.triangleCount` is the upper bound for the emit at the same
  `targetError`; allocate `level.triangleCount * 3` indices and shrink
  to the returned count. A NaN `targetError` is a precondition
  violation for both calls (zeroed struct / `0`).
- Building a simplifier runs meshoptimizer to its asymptote and
  records every collapse; it is the expensive step. Build one per
  unique source mesh and reuse it for every LOD and every instance.
  Querying it is a binary search and is cheap enough to call inside a
  solver loop.

## Phase 2 — OMM proxy generation (CPU, scene load)

After the simplified mesh exists, generate an OMM proxy mesh for it.
The proxy is what the ray tracer traces at that LOD: a mix of card
triangles that carry an OMM and source triangles kept verbatim. The
cards are the bake targets of Phase 4.

The generator builds an OBB tree over the input triangles, cuts it
where leaves reach `targetError * targetOmmScale` in size, and for
every leaf either **bakes** it (emits 3 enclosing triangles, one per
principal plane, each with a micromap) or **flattens** it (copies the
leaf's source triangles through unchanged). The choice is a byte-cost
comparison you parameterize (§2.3). The AABB path skips the tree and
emits 3 cards for a box.

The library exposes two flavors: a real-mesh path that builds an OBB
tree and emits proxy triangles, and a cheap AABB-only fallback for
objects you do not have a mesh for.

### 2.1 — `ommlod_createOmmProxies` (real source mesh)

```cpp
// One MeshDesc per source mesh you want sampled.
std::vector<ommlod_MeshDesc> meshDescs(sourceMeshes.size());   // zero-init
for (size_t mi = 0; mi < sourceMeshes.size(); mi++) {
    if (sourceMeshes[mi].vertices.empty()) continue;
    meshDescs[mi].indices               = sourceMeshes[mi].indices.data();
    meshDescs[mi].triangleCount         = sourceMeshes[mi].indices.size() / 3;
    meshDescs[mi].vertexPositions       = &sourceMeshes[mi].vertices.data()->position[0];
    meshDescs[mi].vertexCount           = sourceMeshes[mi].vertices.size();
    meshDescs[mi].vertexPositionsStride = sizeof(Vertex);
    meshDescs[mi].materialIds           = sourceMeshes[mi].perTriMaterialIds.data(); // nullable
    // Optional: vertexNormals (octant-encoded uint32 per vertex) and
    // vertexTexCoords (2 floats per vertex) with their strides, so source
    // triangles that are kept verbatim ("flattened") keep their shading
    // attributes. NULL falls back to an UP normal and (0,0).
}

// One SourceEntry per (mesh, world transform) pair to sample.
std::vector<ommlod_OmmSourceEntry> sources(instances.size());
for (size_t si = 0; si < instances.size(); si++) {
    sources[si].meshIndex     = instances[si].meshIndex;
    sources[si].transform     = &instances[si].transform[0][0]; // column-major float[16], or nullptr
    sources[si].materialIndex = instances[si].materialIndex;
}

ommlod_OmmOptions opts = ommlod_getDefaultOmmOptions();
// Defaults: flags = ommlod_OmmFlagTriangle | ommlod_OmmFlagEnableNodeFlattening.
// opts.flags |= ommlod_OmmFlagQuad;           // 3 quads (6 triangles) per leaf instead of 3 triangles
// opts.flags |= ommlod_OmmFlagFitLeafPlanes;  // 3 fitted planes per leaf instead of OBB faces

ommlod_OmmResult result{};
if (ommlod_createOmmProxies(&result,
                            meshDescs.data(), meshDescs.size(),
                            sources.data(),  sources.size(),
                            &opts) == 0)
{
    // result.vertexPositions / vertexNormals / vertexTexCoords / vertexCount
    //                                          — proxy geometry verts; the first
    //                                            nonOmmVertexCount are flattened
    //                                            source ("hero") vertices
    // result.indices / triangleCount           — proxy geometry tris
    // result.ommDescs[] / ommCount             — per-OMM descriptor
    //                                            (subdivisionLevel,
    //                                            micromapSubdivisionLevel,
    //                                            groupIndex, baseMaterialIndex, ...)
    // result.ommIndices / perTriangleMaterial  — per output triangle
    // result.perSourceTriangleGroup / perSourceTriangleMaterial /
    //   sourceTriangleCount                    — per source triangle, concatenated
    //                                            across the source entries
    // result.perSourceGeometryOffset / sourceEntryCount, result.ommError
    // ... copy/translate into your application's data model ...
}
ommlod_destroyOmmResult(&result);
```

Reading the result:

- `indices[0 .. 3*triangleCount)` is the proxy. Triangles are emitted
  flattened-first, then cards. `vertexPositions` has the source
  transforms baked in (one copy per source entry), so the proxy is in
  the frame the transforms map into; pass identity transforms if you
  want it in mesh space.
- The first `nonOmmVertexCount` vertices belong to flattened triangles
  and carry the normals and texcoords you supplied (or UP and (0,0)).
  Card vertices carry the card's plane normal and zero texcoords: hits
  on cards are shaded from the baked sparse records, not from vertex
  attributes.
- `ommIndices[t]` is the card's micromap index, or
  `OMMLOD_OMM_INDEX_FULLY_OPAQUE` for a flattened triangle.
  `perTriangleMaterial[t]` is the source material id for a flattened
  triangle and the sentinel `OMMLOD_OMM_MATERIAL_MICROMAP_BASE - m` for
  a card. See §6.1 for why both are needed.
- `ommDescs[m]`: `geometryTriangleIndex` is the card's position in
  `indices`; `subdivisionLevel` is the fragment level chosen from the
  card's area (§2.3), at most `12 - S`, and `micromapSubdivisionLevel`
  is that level plus the options' `superSampleSubdivisionLevel` S;
  `groupIndex` identifies the OBB leaf, shared by its three cards;
  `baseMaterialIndex` is the smallest material id across all sources of
  the call, and the bake stores each fragment's material as a 4-bit
  offset from it (so one call must not span more than 16 consecutive
  material ids; the call returns `-1` otherwise). With
  `ommlod_OmmFlagPartitionByMaterial` every leaf holds one material and
  its cards carry that material, so the 16-id window does not apply.
  `minDistance`/`maxDistance` bound the ray march along the card normal.
- `perSourceTriangleGroup[s]` maps source triangle `s` (in
  concatenation order over the source entries, `perSourceGeometryOffset`
  gives each entry's start) to the OBB leaf that owns it, or `~0u`. The
  bake shader reads this to know which source hits belong to the card
  being baked. It is NULL when `sourceTriangleCount` is 0, and always
  NULL from the AABB path, whose three cards all carry `groupIndex 0`;
  to bake an AABB proxy, build the group array yourself with every
  source triangle in group 0.
- `ommError` echoes the error the proxy was built for (`targetError`,
  or `size / targetOmmScale` for the AABB path).

Two things the generator does not do: it does not simplify anything
(flattened triangles are the input triangles), and it does not remove
the source triangles a card replaces from anything but its own output.
If you trace the proxy, trace only the proxy.

### 2.2 — `ommlod_createOmmFromAABB` (cheap fallback)

When you only have an AABB (no source mesh):

```cpp
ommlod_OmmOptions opts = ommlod_getDefaultOmmOptions();

ommlod_OmmResult result{};
if (ommlod_createOmmFromAABB(&result,
                             aabbMin /* float[3] */,
                             aabbMax /* float[3] */,
                             baseMaterialIndex,
                             &opts) != 0)
{
    LOG_WARN("ommlod_createOmmFromAABB failed; skipping AABB OMM proxy");
    return;
}
// ... use result ...
ommlod_destroyOmmResult(&result);
```

API contract for both:

- Returns `0` on success, `-1` on invalid arguments (see the input
  contract in `ommlod.h`) or allocation failure.
- Pairs with `ommlod_destroyOmmResult` (safe on a zero-init struct).
- Pointer fields inside `ommResult` are library-allocated;
  `destroyOmmResult` blanket-frees and zeroes the struct. **Never
  free them individually.**
- `options` may be NULL, in which case `ommlod_getDefaultOmmOptions()` is
  used.

### 2.3 — Options: what each field controls

`ommlod_getDefaultOmmOptions()` is the right starting point, but the
defaults encode the reference renderer's costs and the reference
content's scale. Set every field deliberately.

| field | meaning | default | reference app |
|---|---|---|---|
| `targetError` | object-space error, same units and meaning as the simplifier's. Sets the card size together with `targetOmmScale`. | 0.04 | solved per plant family, see below |
| `targetOmmScale` | card size / error. Leaf OBBs are cut at `targetError * targetOmmScale`. Larger cards = fewer, coarser cards. | 10 | 5 |
| `targetOmmSubdivisionLevel` | fragment level a card of the target size gets: `4^level` fragments over the target card area. Smaller cards get proportionally lower levels; the level is derived from area, never fixed. | 7 | 4 |
| `bitsPerMicrotriInner` | estimated bits per fragment in the card's covered interior (opacity bit + sparse record). | 64 | shading record bytes x 8 |
| `bitsPerMicrotriOuter` | estimated bits per fragment in the card's uncovered margin. | 16 | 1 x 4^S + block header share |
| `bytesPerTriangleOmm` | acceleration-structure cost of one card triangle. | 64 | per-triangle BLAS estimate x reference count |
| `bytesPerTriangleSource` | acceleration-structure cost of one retained source triangle. | 42 | per-triangle BLAS estimate x reference count |
| `flags` | see below. | Triangle + EnableNodeFlattening | per-element proxies: Triangle + EnableNodeFlattening + FitLeafPlanes; merged-bone rebake: Triangle + FitLeafPlanes (every leaf bakes); AABB proxies: `ommlod_createOmmFromAABB`, which ignores flags |
| `superSampleSubdivisionLevel` | S, how many levels finer than the shading fragments the bake samples opacity; at most `OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL` (2). Clamps the fragment level to `12 - S` and sets `micromapSubdivisionLevel` (§4.2). | 2 | 2 (`lodOmmOpacitySuperSampleSubdivisionLevel`) |
| `forceBakeMaterialIds` / `forceBakeMaterialCount` | material ids whose leaves always bake, whatever the flattening flags. Caller-owned during the call. | NULL / 0 | unused |

**The bake-vs-flatten economy.** For every OBB leaf the generator
compares `3 x bytesPerTriangleOmm + estimated micromap bits / 8`
(from the leaf's projected areas and the two bit rates) against
`leafTriangleCount x bytesPerTriangleSource`, and bakes only when the
card is cheaper. Consequences worth knowing before you tune:

- Small leaves with few triangles flatten; dense leaves bake. That is
  the intended behavior: bark and scaffolding branches that simplify
  well stay geometry, needle and leaf clusters that would vanish under
  simplification become cards.
- The two byte costs are the only place where your renderer's actual
  cost of a triangle enters. If your ray tracer duplicates retained
  geometry per instance while cards are shared, say so here by scaling
  `bytesPerTriangleSource` by the instance count; the reference scales
  both sides by the reference count because both are shared for it.
  Copying the reference's constants into a renderer with a different
  cost structure produces the wrong decision everywhere at once.
- The decision is per leaf. A leaf holding a triangle whose material is
  in `forceBakeMaterialIds` always bakes (alpha-tested foliage must not
  survive as plain triangles); `ommlod_OmmFlagForceNodeFlattening` keeps
  every other leaf. Without `ommlod_OmmFlagPartitionByMaterial` a leaf
  can mix materials, so a forced material also bakes its neighbours in
  the same leaf; partition to keep the override exact.

**Flags.**

- `ommlod_OmmFlagEnableNodeFlattening` (default on): run the economy
  above. Off: every leaf bakes, no source triangle survives.
- `ommlod_OmmFlagQuad`: 6 card triangles per leaf (two per plane)
  instead of 3 equilateral ones. Tighter fit, more triangles.
- `ommlod_OmmFlagFitLeafPlanes`: fit the three planes to the leaf's
  triangles instead of using the OBB faces. Ignored with
  `ommlod_OmmFlagQuad`.
- `ommlod_OmmFlagForceNodeFlattening`: keep the source triangles of
  every leaf that is not force-baked, regardless of the economy.
- `ommlod_OmmFlagPartitionByMaterial`: build one OBB tree per material
  id, so every leaf and card holds one material (offset 0 in the sparse
  records) and the call may span any material ids. Off by default: the
  output without it is unchanged.

**Pricing without baking.** `ommlod_buildOmmCostTree` returns the OBB
decomposition `ommlod_createOmmProxies` would build, as a tree built at
the finest card size you care about; descending while
`2 * max(halfSizes) > size` recovers the leaves of any coarser size.
`ommlod_estimateOmmLeafBytes`, `ommlod_ommMicroTrianglesPerArea` and
`ommlod_ommLeafSubdivisionLevels` expose the library's own per-leaf byte
estimate and level rule, so a planner prices candidate states with the
numbers the generator will use.

### Practical: grouping instances before the bake

The bake operates on a **set of instances that share an OMM**. The
library does not group for you — that is application policy. Such an
instance group (one proxy mesh shared by many instances) is unrelated
to the OBB leaf `groupIndex` the library assigns inside a proxy mesh.
Common strategies:

- **By LOD level + material set.** All instances at the same LOD with
  the same material set share an OMM.
- **By geometry family.** Group instances that share *any* source
  geometry (a Disjoint-Set Union over shared meshes). Useful when
  multiple objects share atlas materials.
- **By spatial cluster.** When an instance's screen footprint is small
  relative to the bake's modelRadius, several spatially-coherent
  instances can share one OMM proxy.

The output of grouping is one `ommlod_MeshDesc[]` + one
`ommlod_OmmSourceEntry[]` per OMM group, ready for `createOmmProxies`.
Within one call, all sources must share one material index space,
because `baseMaterialIndex` and the 4-bit per-fragment material offset
are relative to it.

## From primitives to a LOD ladder: what the reference application does

Everything in this section is application policy, not library
behavior. It is here because the primitives only produce a good
result when combined this way, and because re-deriving any rule below
as a count or a constant produces a visible defect. The code lives in
`src/forest/plant_lod/plant_lod_bake.cpp`; line references are to the
in-tree version.

**Errors, pixels and distances.** One conversion factor turns a pixel
budget into a distance per unit of error:
`factor(px) = viewportHeight / (2 * tan(fov/2) * px)`. A LOD with
object-space error `e` on a plant of scale `s` is valid from distance
`e * s * factor(geoPixels)`. The reference uses `geoPixels = 1.0` for
geometry and `animPixels = 4.5` for animation. Motion error is
converted to the geometric domain as
`motionErrorToGeometricError(arc) = arc * factor(anim) / factor(geo)`,
which is a pure ratio: there is no absolute floor anywhere. The arc
scales with the plant, so grass gets a small budget and a tree a large
one without any per-size tuning.

**The ladder.** A plant has up to 6 LODs, chosen per plant by a dynamic
program over the merge schedule, not a fixed count:

- LOD 0 is the source: full geometry, every element its own instance
  on its own bone. Nothing is simplified or carded at LOD 0.
- LOD 1 to n-1 share **one** proxy geometry (simplified + carded at one
  error) and differ only in how many instances they emit: LOD `k`
  emits the `elementBoneCount` of some merge step, and coarser LODs emit
  fewer. The geometric error is the same across these LODs; the
  **animation** error (the step's `arcLength`) is what separates their
  distances. Do not read identical triangle counts across LOD 1..n-1 as
  a broken ladder; that is the design, and it is what later lets
  cluster geometry be shared across LODs.
- The last LOD is the AABB proxy (`ommlod_createOmmFromAABB`): three
  cards, one rigid instance, animation faded to zero before it.

**Which error to bake at.** The per-plant error is not chosen; it is
solved. `searchOptimalSmallWorldError` brackets and bisects one
small-world error per plant family, re-running simplification, proxy
generation and the ladder DP at each probe, and minimizes total
estimated memory against the plant's density in the scene. This is
what makes the ladder an equilibrium rather than a constant. If your
pipeline cannot afford the search (per-asset offline bakes with no
scene knowledge), expect to tune one constant per content class, and
expect it to be wrong for the other classes.

**Simplify, then card, then compare.** For each element geometry at the
chosen error (line ~1349 onward):

1. Simplify the source with `ommlod_simplify` at
   `smallWorldError / elementScale`, but **only geometry that carries
   no OMM**. Carded geometry is never re-simplified per LOD.
2. Run `ommlod_createOmmProxies` on the simplified geometry at the same
   error, with the byte costs computed from the element's own BLAS
   size estimate and reference count.
3. Keep the proxy **only if it has fewer triangles than the simplified
   geometry** (line ~1897). Otherwise trace the simplified triangles
   with no OMM. This single comparison is why trunks stay geometry and
   canopies become cards: bark simplifies to few triangles and beats
   three cards per leaf; needles do not simplify without vanishing, so
   the cards win.

**Animation across the ladder.** Node count is a property of the LOD,
taken from the merge step, and a distant plant keeps animating with
fewer instances rather than switching to a fixed small count. Bones
that are absorbed between LOD `k` and `k+1` have their amplitudes
blended toward the survivor over the whole distance band of LOD `k`
(linear in normalized distance, no hysteresis), so joints never open
at a transition. A rigid plant rides the mass-weighted mean of its
bone transforms, not one selected bone; riding a single mid-height
bone over-tilts the crown by about 2x. Animation stops entirely below
a coverage of about 2 pixels.

**What does not transfer.** The reference's byte constants describe a
renderer where retained geometry and cards are both instanced through
cluster acceleration structures. A renderer that duplicates retained
triangles per instance pays far more for retention and must model
that in `bytesPerTriangleSource`; copying the constants yields carded
grass as opaque slabs or vanished canopies depending on the direction
of the mismatch. Likewise, the bisection assumes the whole scene is
known at bake time; an asset-at-a-time pipeline has to substitute a
per-class error and accept the loss.

## Phase 3 — Bake pipeline + bake context (GPU init, one-shot)

ommlod ships its bake compute kernel as Slang source —
`libs/ommlod/shaders/ommlod_omm_bake.slang` — so the consumer compiles
it with its own shader toolchain.

**Design constraint: the reference bake runs on the GPU, at load time,
against a ray-traceable copy of the source geometry.** For each
micro-triangle of each proxy target it casts rays along the target's
normal through the target plane (front and, when `frontAndBack` is set,
back), hits only the source instances (`OMMLOD_BAKE_MASK_SOURCE`),
derives a coverage fraction, dithers it into an opaque bit, and for
covered fragments records the hit's normal in the target's edge frame,
its UV, its material offset and an AO ratio between the proxy and the
source (`ommlod_GpuOmmSparseData`, packing constants in
`ommlod_gpu_types.h`). An engine that bakes in a cook without a GPU uses
the CPU bake instead ("CPU bake" at the end of Phase 4).

The shader declares **no descriptor bindings**. Its only binding is the
`[[vk::push_constant]]` `ommlod_GpuOmmBakeConstants` block; every buffer
is reached through device addresses carried in
`ommlod_GpuOmmBakeParams`, and the bake TLAS is rebuilt at each
`TraceRayInline` site from `constants.tlasAddress`. That leaves two ways
to create the pipeline:

- **Push-constant-only layout** — a `VkPipelineLayout` with zero
  descriptor set layouts and one push-constant range of
  `sizeof(ommlod_GpuOmmBakeConstants)`; `ommlod_vk_recordBake` pushes
  the constants with `vkCmdPushConstants`.
- **Heap-only** (what this repo does) — the pipeline is created with
  `VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT` and
  `layout = VK_NULL_HANDLE`; pass `VK_NULL_HANDLE` to
  `ommlod_vk_createBakeContext` and the recorder pushes the constants
  with `vkCmdPushDataEXT` (`VK_EXT_descriptor_heap` must be enabled).
  The standard `vulkan-1` import library does not export that entry
  point, so the adapter compiles that call only when `VK_NO_PROTOTYPES`
  is defined (volk, or your own dispatch table); otherwise, or with
  `OMMLOD_VK_NO_PUSH_DATA`, heap-only `recordBake` returns `-1`.

The device needs ray queries, buffer device addresses and subgroup
ballot operations; the in-tree renderer compiles the shader with profile
`spirv_1_6` and the Slang capabilities `spvGroupNonUniformBallot`,
`spvGroupNonUniform`, `spvRayQueryKHR`.

```cpp
// 1. Compile the Slang source.
nvslang::SlangCompiler slangCompiler;
slangCompiler.setProfile("spirv_1_6");
slangCompiler.defaultTarget();
slangCompiler.defaultOptions();
for (const char* cap : {"spvGroupNonUniformBallot", "spvGroupNonUniform", "spvRayQueryKHR"})
    slangCompiler.addCapability(cap);

// Both directories MUST be on the search path; the Slang side #includes
// ommlod_gpu_types.h from include/, and breaks if either path is missing.
slangCompiler.addSearchPaths({
    pathToOmmlod / "shaders",
    pathToOmmlod / "include",
});

if (!slangCompiler.compileFile(pathToOmmlod / "shaders" / "ommlod_omm_bake.slang")) {
    LOG_ERROR("Slang compile failed: %s", slangCompiler.getLastDiagnosticMessage().c_str());
    return false;
}

VkShaderModuleCreateInfo moduleCI{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
moduleCI.codeSize = slangCompiler.getSpirvSize();
moduleCI.pCode    = slangCompiler.getSpirv();
VkShaderModule shaderModule = VK_NULL_HANDLE;
vkCreateShaderModule(device, &moduleCI, nullptr, &shaderModule);

// 2. Pipeline layout: push constants only, no descriptor sets.
VkPushConstantRange pushRange{};
pushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
pushRange.offset     = 0;
pushRange.size       = sizeof(ommlod_GpuOmmBakeConstants);

VkPipelineLayoutCreateInfo layoutCI{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
layoutCI.pushConstantRangeCount = 1;
layoutCI.pPushConstantRanges    = &pushRange;

VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
vkCreatePipelineLayout(device, &layoutCI, nullptr, &pipelineLayout);

// 3. Compute pipeline.
VkComputePipelineCreateInfo pipelineCI{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
pipelineCI.layout       = pipelineLayout;
pipelineCI.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
pipelineCI.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
pipelineCI.stage.module = shaderModule;
pipelineCI.stage.pName  = "main";

VkPipeline pipeline = VK_NULL_HANDLE;
vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipelineCI, nullptr, &pipeline);
vkDestroyShaderModule(device, shaderModule, nullptr);

// 4. Hand the pipeline + layout to ommlod (pass VK_NULL_HANDLE as the
//    layout for a heap-only pipeline).
ommlod_VkBakeContext* bakeCtx = ommlod_vk_createBakeContext(pipeline, pipelineLayout);
```

Hard requirements:

- **Both** `libs/ommlod/shaders` AND `libs/ommlod/include` must be on
  the Slang search path. The Slang side `#include`s
  `ommlod_gpu_types.h`; without that path the compile fails at runtime
  with a misleading "module not found" error.
- **Push constants** = `sizeof(ommlod_GpuOmmBakeConstants)` at offset
  0, `VK_SHADER_STAGE_COMPUTE_BIT`. Size mismatch crashes the dispatch.
- **Scene description contract.** The top of `ommlod_omm_bake.slang`
  declares the structs through which the bake reads *your* source
  geometry (`SceneDesc`, `Geometry`, `VertexPosition`,
  `VertexTexcoordNormal`), addressed from `constants.sceneAddress`. As
  shipped they mirror this repo's `shaders/scene/scene_shaderio.h`; a
  consumer with a different scene layout edits those declarations (and
  nothing else in the shader).
- The pipeline + layout are caller-owned. ommlod's bake context is
  just a thin handle holding both; teardown is the mirror image:

```cpp
ommlod_vk_destroyBakeContext(bakeCtx);
vkDestroyPipeline(device, pipeline, nullptr);
vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
```

**Direct3D 12.** `ommlod_dx12.h` is the DX12 counterpart with the same
contract shape and return codes. The kernel is
`shaders/ommlod_omm_bake.hlsl` (plus `ommlod_omm_utils.hlsli`), a hand
port of the Slang kernel, compiled with dxc
`-T cs_6_6 -E main -HV 2021 -enable-16bit-types` and both
`libs/ommlod/include` and `libs/ommlod/shaders` on the include path. It
reads its constants from root SRV `t0` (a `ByteAddressBuffer` holding
one `ommlod_GpuOmmBakeConstants`); every buffer and the TLAS are reached
through the SM 6.6 `ResourceDescriptorHeap`, so the root signature needs
`CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED`. The device must run 32-wide waves
(`[WaveSize(32)]`).

```cpp
// pushFn copies the constants where root SRV t0 can read them, e.g. an
// upload ring + SetComputeRootShaderResourceView(0, gpuAddress).
ommlod_Dx12BakeContext* bakeCtx = ommlod_dx12_createBakeContext(pso, rootSignature, pushFn, userData);
```

Every 64-bit address the DX12 kernel dereferences is a *shader address*,
`(uint64_t(heapSlot) << 32) | byteOffset`, where `heapSlot` indexes a raw
UAV over the buffer in the descriptor heap bound to the command list.
That applies to `constants.paramsBufferAddress`, `constants.sceneAddress`,
the addresses inside your scene structs, and every `*Address` member of
`ommlod_GpuOmmBakeParams` (pass shader addresses in
`ommlod_OmmBakeAddresses` and `ommlod_OmmBakePerOmm`).
`constants.tlasAddress` is `uint64_t(tlasSrvSlot) << 32`, the heap slot of
the bake TLAS SRV. `ommlod_dx12_recordBake` splits more than 65535 OMMs
into several dispatches and advances `paramsBufferAddress` by the chunk
offset, so the params of one level must be addressable by plain offset
arithmetic. The header comment of `ommlod_dx12.h` spells out the full
contract.

## Phase 4 — Two-pass GPU bake (scene load)

The bake runs as **two passes** of the same shader. Pass 0 writes the
opacity bits (front faces) and allocates sparse blocks, counting the
fragments that need a per-fragment record in a single `uint32_t`
allocator; pass 1 writes those records into the buffer you sized from
that count. Same dispatch shape, same params — only `passIndex` (and
the sparse-data address, once known) differs.

The expected order is:

```
PASS 0: opacity bits + sparse-block allocation
  zero the sparse allocator counter
  for each OMM group:
    fill bake instances + bake targets + bake params
  build bake-time TLAS
  record dispatches, one per non-empty subdivision-level bucket
  read back sparse allocator counter -> size sparse-data buffer
[between passes:] vkCreateMicromapEXT + vkCmdBuildMicromapsEXT
[between passes:] BLAS builds with OMM chained in pNext (Phase 5)
PASS 1: sparse data
  same flow, with passIndex=1, writing into the sized buffer
```

The five sub-steps below all happen inside one of the two passes.

Properties of the bake you should know before relying on its output:

- **Opacity is dithered.** A fragment whose coverage is below 1 is set
  opaque with probability equal to its coverage (a hashed pattern, not
  a threshold). At low subdivision levels a sparsely covered card can
  come out fully transparent. The reference bakes fragments at level 4
  with 2 levels of super-sampling, so opacity is decided on 16 samples
  per fragment; lowering either number raises the variance.
- **Output is not reproducible bit for bit.** Sparse records are
  allocated through one global atomic, so their order in the buffer
  varies run to run and GPU to GPU. Do not hash the sparse buffer into
  a content key; hash the inputs.
- **The sparse store needs 32-lane subgroups.** Block accounting is
  written around `WaveActiveBallot` over blocks of 32 fragments. On a
  device whose subgroup size is not 32, create the pipeline with
  `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo::requiredSubgroupSize
  = 32`; the shader's `[WaveSize(32)]` has no effect in SPIR-V.
- **AO sample count is a shader constant** (`numAoSamples`, 32 rays per
  estimate), not an option.
- **Pass 0 only writes opacity for front-facing targets**; back
  targets contribute sparse records in pass 1 but no opacity bits.

### 4.1 — Compute bake instances + bake TLAS layout

For each OMM group, gather the source AABBs/transforms, then ask
ommlod for the bake-time TLAS instance layout. The library produces
`sourceCount + 1` instances (the sources with
`mask = OMMLOD_BAKE_MASK_SOURCE`, plus one OMM-proxy target with
`mask = OMMLOD_BAKE_MASK_TARGET`, `sourceIndex = ~0u`; both constants live
in `ommlod_gpu_types.h`). The bake shader traces its coverage and
reference-AO rays with the source mask, so only the sources are hit; its
proxy-mesh AO ray uses the target mask and hits the proxy mesh only.

```cpp
size_t srcCount = group.sourceMeshIndices.size();
std::vector<float>        srcAabbMin   (srcCount * 3);
std::vector<float>        srcAabbMax   (srcCount * 3);
std::vector<float>        srcTransforms(srcCount * 16);   // or nullptr if all identity
std::vector<uint32_t>     srcGeoIndices(srcCount);

for (size_t s = 0; s < srcCount; s++) {
    const SourceMesh& src = sourceMeshes[group.sourceMeshIndices[s]];
    std::memcpy(&srcAabbMin   [s*3],  src.aabbMin,    3 * sizeof(float));
    std::memcpy(&srcAabbMax   [s*3],  src.aabbMax,    3 * sizeof(float));
    std::memcpy(&srcTransforms[s*16], &group.sourceTransforms[s][0][0],
                16 * sizeof(float));
    srcGeoIndices[s] = (uint32_t)group.sourceMeshIndices[s];
}

float bakeTransform[12]; // row-major 3x4
float bakeScale   = 1.f;
float modelRadius = 2.f; // overwritten by the call

std::vector<ommlod_BakeInstance> bakeInsts(srcCount + 1);
size_t instanceCount = ommlod_computeBakeInstances(
    bakeInsts.data(), bakeTransform, &bakeScale, &modelRadius,
    srcAabbMin.data(), srcAabbMax.data(), srcTransforms.data(),
    srcGeoIndices.data(), srcCount,
    &instanceOffset,           // running offset across groups (input/output)
    /*instanceSpacing=*/8.f,   // >= 1 + 2 * modelRadius keeps AO rays off the neighbors
    /*firstGeometryIndex=*/0);

if (instanceCount != srcCount + 1) {
    LOG_ERROR("ommlod_computeBakeInstances returned %zu, expected %zu",
              instanceCount, srcCount + 1);
    return false;
}
group.modelRadius = modelRadius; // thread it through to fillOmmBakeParams below
```

Convert `bakeInsts` to `VkAccelerationStructureInstanceKHR` and bind
each one's BLAS device address (sources to your existing per-source
BLASes, the target instance — `bakeInst.sourceIndex == ~0u` — to your
OMM-proxy BLAS). Do not call this with `sourceCount == 0`; skip the
group instead.

API contract:

- Returns `sourceCount + 1`, or `0` on NULL AABB pointers, NULL
  `sourceGeometryIndices` with non-NULL `instances`, `sourceCount == 0`
  or an empty / non-finite combined AABB. Verify the count.
- `*outModelRadius` is half the AO ray length of the bake shader (its AO
  rays reach `2 * modelRadius`). It is a
  constant in normalized bake space (the combined AABB is scaled to unit
  extent, so the value does not track the asset size). **Thread it
  through to `fillOmmBakeParams::modelRadius`** rather than hardcoding
  it, so the library can change how it is derived without touching call
  sites.

### 4.2 — Build OMM descriptors + bake targets

A single **`buildOmmDescs` helper** is the recommended pattern: it
produces the `ommlod_OmmDesc[]` for one group, and is called both here
and in §4.3 below to keep the per-OMM descriptor layout consistent
across both call sites (the in-tree consumer's version is
`buildOmmDescsForGeometry` in `src/forest/forest_vk_accel.cpp`).

```cpp
// Application-side helper. Single source of truth for how your
// per-OMM metadata maps to ommlod_OmmDesc.
static void buildOmmDescs(std::vector<ommlod_OmmDesc>& out,
                          const OmmGroup&             group,
                          /* ... per-OMM metadata refs ... */)
{
    out.resize(group.ommCount);
    for (size_t i = 0; i < group.ommCount; ++i) {
        // Both levels exactly as ommlod_createOmmProxies produced them.
        out[i].subdivisionLevel         = group.omms[i].subdivisionLevel;
        out[i].micromapSubdivisionLevel = group.omms[i].micromapSubdivisionLevel;
        out[i].groupIndex            = group.omms[i].groupIndex;
        out[i].baseMaterialIndex     = group.omms[i].baseMaterialIndex;
        out[i].geometryTriangleIndex = group.omms[i].geometryTriangleIndex;
        out[i].minDistance           = group.omms[i].distanceRange[0];
        out[i].maxDistance           = group.omms[i].distanceRange[1];
    }
}
```

**Two levels per OMM.** `subdivisionLevel` is the fragment level `F`:
`4^F` shading fragments, one sparse record each, and one sparse block
per 32 fragments. `micromapSubdivisionLevel` is `F + S`, where `S` is the
`superSampleSubdivisionLevel` of the options the proxies were made with:
the micromap has one opacity bit per micro-triangle at that level. The
bake helpers read `micromapSubdivisionLevel` (it is the level of
`ommlod_GpuOmmBakeParams` and of the dispatch) and the shader derives the
fragment level as `micromap level - S`; `VkMicromapTriangleEXT` (or
`D3D12_RAYTRACING_OPACITY_MICROMAP_DESC`) carries the micromap level too.
The in-tree consumer stores both levels per micromap and writes them in
`forest_vk_accel.cpp`. Size the buffers accordingly:

```cpp
const uint32_t F = desc.subdivisionLevel;
const uint32_t S = superSampleSubdivisionLevel;           // as in the options

vkTriangle.subdivisionLevel = desc.micromapSubdivisionLevel; // F + S
vkTriangle.format           = VK_OPACITY_MICROMAP_FORMAT_2_STATE_EXT;
vkTriangle.dataOffset       = opacityBytes;                // 4-byte aligned

opacityBytes   += std::max(1u, (1u << (2 * (F + S))) / 8); // 1 bit / micro-tri
opacityBytes    = (opacityBytes + 3) & ~3u;                // atomicOr granularity
sparseBlocks   += ((1u << (2 * F)) + 31) / 32;
```

With the levels the generator produced, the `-2` level check never
fires: it rejects a descriptor whose micromap level is not its fragment
level plus the `S` the bake runs with, which includes the underflow of a
micromap level below `S`. The proxy generator clamps `F` to
`OMMLOD_MAX_SUBDIVISION_LEVEL - S` (12 is the Vulkan and Direct3D 12
2-state limit), so `F + S` is always buildable; a device with a lower
`maxOpacity2StateSubdivisionLevel` needs `F` lowered to that limit
minus `S`, applied to the fragment level everywhere.

`S` is transient bake cost only; it does not change the sparse buffer.
The reference uses `S = 2`, which is also the maximum
(`OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL`): the shader keeps a
fragment's `4^S` opacity samples in one 32-bit mask.

Optionally validate the descriptors up front with
`ommlod_computeOmmBakeSetup(&setup, ommDescs, count,
superSampleSubdivisionLevel, frontAndBack)`, which also reports the
buffer sizes and returns `-2` on inconsistent levels, `-3`
on a micromap level above `OMMLOD_MAX_SUBDIVISION_LEVEL` or `-4` on a
super-sample level above `OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL`
before anything is recorded. Its `sparseDataBufferSize` is an upper
bound (one record per fragment and face); size the real buffer from the
pass-0 readback (§4.5).

Then fill the per-OMM bake targets directly from your interleaved
proxy vertex buffer (read positions via stride):

```cpp
std::vector<ommlod_OmmDesc> ommDescs;
buildOmmDescs(ommDescs, group, /* ... */);

std::vector<ommlod_GpuOmmTarget> localTargets(group.ommCount * 2); // *2 for frontAndBack=1

ommlod_fillOmmBakeTargets(
    localTargets.data(),
    reinterpret_cast<const float*>(proxy.vertices.data()),
    sizeof(Vertex),                            // stride
    proxy.indices.data(),
    ommDescs.data(), group.ommCount,
    bakeTransform, bakeScale,
    /*frontAndBack=*/1);
```

Then build the per-group offset table — call twice, first with `nullptr` to
size it, then again to populate it:

```cpp
size_t groupOffsetCount =
    ommlod_sortTargetsByGroup(localTargets.data(), localTargets.size(), nullptr);

std::vector<uint32_t> offsets(groupOffsetCount);
ommlod_sortTargetsByGroup(localTargets.data(), localTargets.size(), offsets.data());
```

API contracts:

- `ommlod_fillOmmBakeTargets` returns
  `ommCount * (frontAndBack ? 2 : 1)`, or `0` on
  `vertexPositionsStride < 12` / null pointers / `ommCount == 0`.
- `ommlod_sortTargetsByGroup` is a **two-call API**: `nullptr` first
  to size, then with a buffer to populate. Groups without a target get
  `~0u`.
- The descriptors must be in non-decreasing `groupIndex` order (as
  `ommlod_createOmmProxies` emits them); `ommlod_sortTargetsByGroup` and
  `ommlod_fillOmmBakeParams` return `0` otherwise.
- Vertex stride of `sizeof(Vertex)` requires
  `offsetof(Vertex, position) == 0`. Pin that with a static assertion.

The group order gives the shader a contiguous target range per group, so a
fragment can walk every target of its group (all projections of one
OBB leaf) without a scatter. Dispatch batching is by subdivision level,
not by group (§4.3, §4.4).

### 4.3 — Fill bake params per group

A second loop (necessarily after the group offsets are finalized)
fills `ommlod_GpuOmmBakeParams`. This is where the per-group
`modelRadius` from §4.1 is threaded in, and where the GPU buffer
addresses are bound.

```cpp
std::vector<ommlod_GpuOmmBakeParams> ommParams;
uint32_t                              targetOffset = 0;

for (uint32_t gi = 0; gi < groups.size(); gi++) {
    const OmmGroup& group = groups[gi];
    size_t          numOmms = group.ommCount;

    std::vector<ommlod_OmmDesc> ommDescs;
    buildOmmDescs(ommDescs, group, /* ... */);

    // Per-OMM metadata: where opacity bits go, where sparse blocks live.
    std::vector<ommlod_OmmBakePerOmm> perOmm(numOmms);
    for (size_t i = 0; i < numOmms; i++) {
        perOmm[i].opacityDataAddress     = ommBitsBuffer.address + group.omms[i].dataOffset;
        perOmm[i].sparseBlockBaseAddress = sparseBlocksBuffer.address
                                         + group.omms[i].sparseBlockIndex * sizeof(ommlod_GpuOmmSparseBlock);
    }

    // GPU buffer addresses the bake shader will read from / write to.
    ommlod_OmmBakeAddresses addresses{};
    addresses.targets                        = bakeTargetBuffer.address;
    addresses.sparseData                     = sparseDataBuffer.address;       // sized after pass 0
    addresses.sparseAllocator                = sparseAllocatorBuffer.address;  // 1x uint32 counter
    addresses.perMicromapGeoGroupOffsets     = groupOffsetsBuffer.address;
    addresses.perMicromapGeoGroupOffsetStart = groupOffsetStartBuffer.address;
    addresses.sourceTriangleGroup            = group.groupBuffer.address;
    addresses.groupInstanceOffsets           = group.groupInstanceOffsetsBuffer.address;
    addresses.materialIndex                  = group.perTriMaterialBuffer.address;

    size_t paramsCount = numOmms * 2;
    size_t prevSize    = ommParams.size();
    ommParams.resize(prevSize + paramsCount);

    ommlod_fillOmmBakeParams(
        &ommParams[prevSize], ommDescs.data(), numOmms,
        perOmm.data(), &addresses,
        firstInstanceIndex[gi], gi,
        group.modelRadius,                  // <-- from §4.1, NOT a hard-coded constant
        targetOffset,
        group.ommsPerProjection * 2,        // targetsPerPlane: card triangles per plane x 2 faces
                                            // (OMMs per plane x 2 for frontAndBack)
        /*frontAndBack=*/1);

    targetOffset += (uint32_t)paramsCount;
}

// Sort by subdivisionLevel so each dispatch has a uniform per-thread workload.
std::sort(ommParams.begin(), ommParams.end(),
          [](const auto& a, const auto& b)
          { return a.subdivisionLevel < b.subdivisionLevel; });

// Histogram drives one dispatch per non-empty subdivision-level bucket.
uint32_t histogram[OMMLOD_BAKE_HISTOGRAM_SIZE] = {};
ommlod_computeOmmBakeHistogram(histogram, ommParams.data(), ommParams.size());
```

### 4.4 — Record the bake

One level batch (one `recordBake` call) per non-empty subdivision
level. The bake-time
TLAS travels as a device address in the push-constant block; the
per-bucket constants are written directly into it.

```cpp
VkAccelerationStructureDeviceAddressInfoKHR tlasAddrInfo{
    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR };
tlasAddrInfo.accelerationStructure = bakeTimeTlas;   // built from your VkAccelerationStructureInstanceKHR[]
const VkDeviceAddress tlasAddress = vkGetAccelerationStructureDeviceAddressKHR(device, &tlasAddrInfo);

// One dispatch per non-empty subdivision-level bucket.
uint32_t baseIndex = 0;
for (uint32_t subdivLevel = 0;
     subdivLevel < OMMLOD_BAKE_HISTOGRAM_SIZE;
     baseIndex += histogram[subdivLevel++])
{
    if (histogram[subdivLevel] == 0) continue;

    ommlod_GpuOmmBakeConstants constants{};
    constants.paramsBufferAddress         = ommParamsBuffer.address
                                          + baseIndex * sizeof(ommlod_GpuOmmBakeParams);
    constants.sceneAddress                = sceneBuffer.address; // your SceneDesc (see Phase 3)
    constants.tlasAddress                 = tlasAddress;        // device address of the bake TLAS
    constants.subdivisionLevel            = subdivLevel;
    constants.superSampleSubdivisionLevel = superSampleSubdivisionLevel;
    constants.passIndex                   = pass;     // 0 = opacity bits + allocation, 1 = sparse data
    constants.ommCount                    = histogram[subdivLevel];

    if (ommlod_vk_recordBake(bakeCtx, cmd, &constants) != 0)
        return false;
    memoryBarrier(cmd);
}
```

API contract:

- `ommlod_vk_recordBake` returns `0` on success (including the
  `ommCount == 0` no-op case), `-1` on null/invalid args, `-2` on
  subdivision-level underflow
  (`subdivisionLevel < superSampleSubdivisionLevel`), `-3` on a level
  above `OMMLOD_MAX_SUBDIVISION_LEVEL` and `-4` on a super-sample level
  above `OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL`. It splits
  `ommCount` into dispatches of at most 65535 along Y (the Vulkan
  minimum guarantee), advancing `paramsBufferAddress` per chunk.
- `ommlod_dx12_recordBake(bakeCtx, cmd, &constants)` records the same
  pass on Direct3D 12 with the same return codes and chunking; the
  constants carry shader addresses and `tlasSrvSlot << 32` instead of
  device addresses (Phase 3), and the descriptor heap must be bound to
  `cmd` beforehand.

### 4.5 — Read back the sparse allocator (after pass 0 only)

After pass 0, the sparse-data allocator counter holds the number of
fragments that need a per-fragment record. Copy it host-side, then size
your sparse-data buffer (two records per fragment: front and back face):

```cpp
// Pass 0 produced this counter. Copy device->host.
{
    VkBufferCopy cpy{}; cpy.size = sizeof(uint32_t);
    vkCmdCopyBuffer(cmd, sparseAllocatorBuffer.buffer,
                    sparseAllocatorReadbackBuffer.buffer, 1, &cpy);
    memoryBarrier(cmd);
}
const uint32_t  fragmentCount = *reinterpret_cast<const uint32_t*>(sparseAllocatorReadbackBuffer.mapping);
const VkDeviceSize sparseDataSize =
    2 * fragmentCount * sizeof(ommlod_GpuOmmSparseData);

if (sparseDataSize == 0) {
    // A zero readback means the sparse allocator never observed a
    // single OMM block — typically because pass 0 dispatched without
    // a valid TLAS (tlasAddress == 0) or with invalid OmmDesc/instances.
    // Return false here to abort bring-up cleanly instead of binding a
    // 0-byte buffer to pass 1.
    LOG_ERROR("Sparse OMM allocator readback is 0; bake failed");
    return false;
}

// Allocate the pass-1 output buffer at the size pass 0 measured.
allocateSparseDataBuffer(sparseDataSize);
```

**Pitfall — sparse allocator readback of 0 means failure.** A zero
byte-size from the readback is a hard failure: destroy the partial
state, return `false` to your scene loader, log the error. Allocating
a zero-sized GPU buffer and binding it downstream is a recipe for
opaque driver crashes well after the actual point of failure.

Pass 1 is invoked the same way after the BLASes are built (Phase 5);
it re-runs the same shader logic but with `passIndex = 1` and
`addresses.sparseData` pointing at the new buffer, writing the
per-fragment records into the slots pass 0 allocated.

### 4.6 — CPU bake (offline cooks)

`ommlod_cpu_bake.h` (built with `OMMLOD_ENABLE_CPU_BAKE`, on by default)
runs the bake kernel's algorithm on the host and returns the same data:
opacity bits per micro-triangle, sparse blocks per 32 fragments and
two-slot sparse records. Values match the GPU bake up to floating-point
rounding (the CPU works in object space, the GPU in normalized bake
space). Unreal Engine's foliage cook uses it with Embree.

```cpp
// Flatten the sources exactly as ommlod_createOmmProxies did, and build the
// two geometries your tracer answers for: the source triangles
// (OMMLOD_BAKE_MASK_SOURCE) and the proxy (OMMLOD_BAKE_MASK_TARGET).
ommlod_CpuSourceGeometry* source = ommlod_createCpuSourceGeometry(meshDescs.data(), meshDescs.size(),
                                                                  sources.data(), sources.size());
size_t          vertexCount = 0, triangleCount = 0;
const float*    positions   = ommlod_getCpuSourcePositions(source, &vertexCount);
const uint32_t* indices     = ommlod_getCpuSourceIndices(source, &triangleCount);
// ... build your acceleration structures over positions/indices and result.vertexPositions/indices ...

ommlod_CpuTracer tracer = {&myScenes, &enumerateAllHits, &anyHit};
ommlod_CpuOmmBakeParams params = {};
params.ommsPerPlane = 1;                 // 2 with ommlod_OmmFlagQuad
params.parallelFor  = &myParallelFor;    // optional; the tracer must then be thread-safe

ommlod_CpuOmmBakeResult baked = {};
if (ommlod_bakeOmmCpu(&result, source, &tracer, &params, &baked) == 0)
{
    // baked.opacity + ommOpacityOffset[i]: OMM i's bits, at
    // result.ommDescs[i].micromapSubdivisionLevel.
    // baked.sparseBlocks / sparseData + the per-OMM offsets and counts:
    // OMM i's blocks; block baseIndex counts records from the OMM's first.
}
ommlod_destroyCpuOmmBakeResult(&baked);
ommlod_destroyCpuSourceGeometry(source);
```

The tracer's `enumerate` must report every triangle on the segment, both
faces, including hits at `tMax`; `occluded` answers any-hit queries for
the AO rays. Each OMM bakes with its own `S = micromapSubdivisionLevel -
subdivisionLevel`, so there is no super-sample parameter to keep in
sync. `modelRadius` (object units, AO rays reach `2 * modelRadius`)
defaults to two source-AABB diagonals, the value the GPU bake uses in
its normalized space.

The hits may come in any order; the result does not depend on it. For an
`ommlod_createOmmFromAABB` result, fill `perSourceTriangleGroup` (and
optionally `perSourceTriangleMaterial`) with `malloc`'d arrays:
`ommlod_destroyOmmResult` frees them. Each material must lie within
`baseMaterialIndex + [0, 15]` of its group's cards, or the bake returns -1;
leave `perSourceTriangleMaterial` NULL when the records need no material.

## Phase 5 — Wire OMMs into the BLAS

The integration uses `VK_EXT_opacity_micromap` directly (ommlod has
no API for this — it is your responsibility because the per-triangle
OMM index table is yours). The OMM is bound at *BLAS-build time* by
chaining `VkAccelerationStructureTrianglesOpacityMicromapEXT` into
the geometry's `pNext`. There is no TLAS-instance-flag involvement.

### 5.1 — Build the actual `VkMicromapEXT`

```cpp
// Aggregate your per-OMM descriptors into per-subdivision-level usage
// counts. Vulkan caps 2-state OMMs at level 12; ommlod's histogram
// constant (OMMLOD_BAKE_HISTOGRAM_SIZE = 14) is a bucket count, not
// a hardware limit. micromapSubdivisionLevel stays within 12; a device with
// a lower maxOpacity2StateSubdivisionLevel needs F lowered (§4.2).
constexpr uint32_t kUsageLevels = 13; // levels 0..12
std::vector<VkMicromapUsageEXT> usage(kUsageLevels, VkMicromapUsageEXT{
    .count = 0, .format = VK_OPACITY_MICROMAP_FORMAT_2_STATE_EXT });
for (uint32_t lvl = 0; lvl < kUsageLevels; lvl++)
    usage[lvl].subdivisionLevel = lvl;
for (const auto& desc : opacityMicromapDescs)      // VkMicromapTriangleEXT[], level = F + S
    usage[desc.subdivisionLevel].count++;

VkMicromapBuildInfoEXT buildInfo{
    .sType            = VK_STRUCTURE_TYPE_MICROMAP_BUILD_INFO_EXT,
    .type             = VK_MICROMAP_TYPE_OPACITY_MICROMAP_EXT,
    .flags            = VK_BUILD_MICROMAP_PREFER_FAST_TRACE_BIT_EXT,
    .mode             = VK_BUILD_MICROMAP_MODE_BUILD_EXT,
    .usageCountsCount = (uint32_t)usage.size(),
    .pUsageCounts     = usage.data(),
};

VkMicromapBuildSizesInfoEXT sizeInfo{ VK_STRUCTURE_TYPE_MICROMAP_BUILD_SIZES_INFO_EXT };
vkGetMicromapBuildSizesEXT(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                           &buildInfo, &sizeInfo);

// Allocate scratch + result buffers from sizeInfo.

VkMicromapCreateInfoEXT createInfo{
    .sType  = VK_STRUCTURE_TYPE_MICROMAP_CREATE_INFO_EXT,
    .buffer = micromapResultBuffer.buffer,
    .size   = sizeInfo.micromapSize,
    .type   = VK_MICROMAP_TYPE_OPACITY_MICROMAP_EXT,
};

VkMicromapEXT micromap = VK_NULL_HANDLE;
vkCreateMicromapEXT(device, &createInfo, nullptr, &micromap);

buildInfo.scratchData.deviceAddress   = scratchBuffer.address;
buildInfo.triangleArray.deviceAddress = micromapDescsBuffer.address; // VkMicromapTriangleEXT[]
buildInfo.triangleArrayStride         = sizeof(VkMicromapTriangleEXT);
buildInfo.data.deviceAddress          = ommBitsBuffer.address;       // packed opacity bits
buildInfo.dstMicromap                 = micromap;

vkCmdBuildMicromapsEXT(cmd, 1u, &buildInfo);
memoryBarrier(cmd);
```

This is plain `VK_EXT_opacity_micromap`; ommlod has no opinion on it
because the per-OMM descriptor table layout is yours.

### 5.2 — Chain the OMM into the BLAS-build geometry

```cpp
// One per BLAS geometry. Storage MUST out-live the build call —
// the struct is referenced by pointer through pNext.
std::vector<VkAccelerationStructureTrianglesOpacityMicromapEXT> micromapInfos;
micromapInfos.reserve(geometryCount);

for (uint32_t gi = 0; gi < geometryCount; ++gi) {
    nvvk::AccelerationStructureGeometryInfo geometryInfo =
        primitiveToGeometry(/* your VBO + IBO addresses */);

    if (geometries[gi].hasOmm) {
        auto& info = micromapInfos.emplace_back();
        info = VkAccelerationStructureTrianglesOpacityMicromapEXT{
            .sType            = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_EXT,
            .indexType        = VK_INDEX_TYPE_UINT32,
            .indexBuffer      = geometries[gi].perTriangleOmmIndexBuffer.address,
            .indexStride      = sizeof(uint32_t),
            .usageCountsCount = geometries[gi].usageCount,
            .pUsageCounts     = &usageCounts[geometries[gi].usageStart],
            .micromap         = micromap,
        };
        geometryInfo.geometry.geometry.triangles.pNext = &info;
    }

    blasBuildData.addGeometry(geometryInfo);
}

// ... vkCmdBuildAccelerationStructuresKHR(...) ...
```

Notes:

- `perTriangleOmmIndexBuffer` is a `uint32_t` per BLAS triangle
  pointing into the micromap's triangle table, or one of the Vulkan
  special indices. Build it from `result.ommIndices`: an entry below
  `ommCount` is a micromap index (offset by this geometry's base in
  the shared triangle table); `OMMLOD_OMM_INDEX_FULLY_OPAQUE` marks a
  flattened source triangle and is bit-identical to
  `VK_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_OPAQUE_EXT`, so it can be
  copied through.
- **The table is indexed by position in the BLAS geometry's index
  buffer.** If you split, merge or reorder `result.indices` when
  building the BLAS (per-material segments, per-bone splits, instance
  merging), apply the same permutation to this table and to anything
  else you address with `PrimitiveIndex()` at hit time. A stale table
  reads a valid but wrong micromap and no validation layer will tell
  you.
- **`pNext` lifetime is critical.** The `micromapInfo` struct is
  referenced by pointer through `pNext`; storing it in a vector that
  gets resized after the loop would dangle. Reserve the vector
  up-front so `emplace_back` does not invalidate prior pointers, or
  store one struct per geometry in a stable container.
- TLAS instance flags do not need any OMM-specific bit. The OMM
  becomes implicitly active for any ray query that hits this BLAS.

## Phase 6 — Runtime hit-shader integration

Hit shaders that want to read the data your bake wrote into the sparse
buffer have to do **two consumer-private things** at hit time:

1. **Detect** that the hit landed on a triangle whose `materialIndex`
   was rewritten by the OMM proxy generator into the
   `OMMLOD_OMM_MATERIAL_MICROMAP_BASE` sentinel range, then decode it
   into an OMM index.
2. **Look up** per-fragment data from the sparse buffer addressed by
   `ommlod_OmmBakeAddresses::sparseData` (whatever you chose to bake —
   material id, AO, normals, ...), using the same packing the bake
   shader wrote with.

ommlod **does not ship hit-side helpers** for either of those. Both
are consumer-policy: the encoding base lives on the host (it is
`OMMLOD_OMM_MATERIAL_MICROMAP_BASE`, see `ommlod.h`), the sparse
record layout is whatever your bake compute shader chose to write,
and decoding either one is a one-liner inlined at the call site.

What the library *does* ship is `ommlod_omm_utils.slang`, a Slang
module with two public functions: `bary2indexFromFloat`, which maps a
hit's barycentrics to the micro-triangle (or fragment) index that
addresses the sparse data, and its inverse `micro2bary` — the canonical
Vulkan / DirectX micro-triangle index → barycentric expansion. Import
it from a Slang hit shader instead of copying the bit twiddling.

### 6.1 — Decoding the material-index sentinel

Mirror the host-side encoding from `ommlod_omm.cpp` exactly:

```cpp
// Host (encode), inside the OMM proxy generator:
//   perTriangleMaterial[i] = OMMLOD_OMM_MATERIAL_MICROMAP_BASE - micromapIdx
//                          = (uint32_t)(-2 - micromapIdx)
```

```slang
// Hit shader (decode):
bool isOmmMaterial(int materialIndex) {
    // OMMLOD_OMM_MATERIAL_MICROMAP_BASE is (uint)-2, so the sentinel range
    // is materialIndex <= -2 (i.e. -2, -3, -4, ...).
    return materialIndex <= -2;
}
uint decodeOmmIndex(int materialIndex) {
    return uint(-materialIndex - 2);   // (-2 - m) -> m
}
```

**Which array carries which encoding.** `result.perTriangleMaterial`
holds the real material id for flattened source triangles and the
sentinel `BASE - m` for card triangles; this is the array to feed your
per-triangle material buffer, and the decode above applies to it.
`result.ommIndices` holds `m` for card triangles and
`OMMLOD_OMM_INDEX_FULLY_OPAQUE` (also `-2`) for flattened ones; this is
the array for the Vulkan OMM index buffer (§5.2). Do not apply the
material decode to `ommIndices`: there, `-2` means "no micromap", not
"micromap 0". The two arrays are parallel and disambiguate each other.

For an in-tree GLSL reference of the same idea see
[shaders/terrain/stamp_utils.h](../../shaders/terrain/stamp_utils.h)
(`isPlantMaterialIndex`, `materialIndexToOmmIndex`); it spells the base
as `STAMP_MATERIAL_ID_FIRST = 2` (plant indices are
`<= -STAMP_MATERIAL_ID_FIRST`), which is the same `-2` boundary.

See IMPLEMENTATION_NOTES.md, Sentinel encodings.

### 6.2 — Looking up sparse data

The sparse buffer's record layout is whatever your bake shader wrote.
The reference layout is `ommlod_GpuOmmSparseData` as written by
[shaders/ommlod_omm_bake.slang](shaders/ommlod_omm_bake.slang) (records
are stored at `2 * fragmentSlot + backside`, addressed through the
`ommlod_GpuOmmSparseBlock` table); copy its packing helpers (or rebuild
equivalents) into your hit shader. The micro-triangle ↔ barycentric
arithmetic is the only piece the library can reuse for you:

```slang
import ommlod_omm_utils; // brings in bary2indexFromFloat and micro2bary

[shader("closesthit")]
void main(inout HitPayload payload,
          in    BuiltInTriangleIntersectionAttributes attr)
{
    if (!isOmmMaterial(int(payload.materialIndex)))
        return; // ordinary surface, no OMM lookup needed

    uint  ommIndex     = decodeOmmIndex(int(payload.materialIndex));
    // Fragment level F (the ommlod_OmmDesc level before adding the bake's
    // super-sample level S): one sparse block per 32 fragments.
    uint  fragmentIdx  = bary2indexFromFloat(attr.barycentrics.x, attr.barycentrics.y,
                                             ommDescs[ommIndex].subdivisionLevel);
    uint  blockIdx     = fragmentIdx >> 5;
    uint  bitIdx       = fragmentIdx & 31;

    // Look up your packed-fragment-record at (ommIndex, blockIdx, bitIdx) in
    // the buffer pointed at by sparseData; the layout is the one your
    // pass-1 bake wrote, and the decode is consumer-private.
}
```

Hard requirement for the `import` to resolve at runtime: your
`nvslang::SlangCompiler` must have BOTH `libs/ommlod/shaders` AND
`libs/ommlod/include` on its search paths.

GLSL hit shaders cannot `import` a Slang module. A GLSL renderer needs
the same functions in a GLSL header; the Vulkan forest sample carries them
in `shaders/forest/omm_utils.h`. HLSL consumers include the library's
`ommlod_omm_utils.hlsli` instead. Both samples keep their sparse-record
lookup in [shaders/forest/omm_sparse_data_utils.h](../../shaders/forest/omm_sparse_data_utils.h).

## Error-handling pattern

A robust call site for the LOD generation phases:

```cpp
ommlod_BoneMergeSchedule* sched = ommlod_createBoneMergeSchedule(
    &skeleton, attachments.data(), attachments.size(), windInfluence);
if (!sched) {
    // No motion-aware LOD for this object; everything else still works.
    return useStaticLodFallback(object);
}

ommlod_Simplifier simp = ommlod_createSimplifier(
    indices.data(), indices.size(),
    vertexPositions, vertexCount, sizeof(Vertex));
if (!simp) {
    ommlod_destroyBoneMergeSchedule(sched);
    return false;
}

const auto level = ommlod_getSimplificationAtError(simp, targetError);
if (level.triangleCount == 0) {
    ommlod_destroySimplifier(simp);
    ommlod_destroyBoneMergeSchedule(sched);
    return false; // div-by-zero downstream otherwise.
}

ommlod_OmmResult result{};
const int32_t rc = ommlod_createOmmFromAABB(
    &result, aabbMin, aabbMax, baseMaterialIndex, /*opts*/ nullptr);
if (rc != 0) {
    ommlod_destroySimplifier(simp);
    ommlod_destroyBoneMergeSchedule(sched);
    return false;
}
// ... use result ...
ommlod_destroyOmmResult(&result);
ommlod_destroySimplifier(simp);
ommlod_destroyBoneMergeSchedule(sched);
return true;
```

Strict tear-down order: every `create*` has its `destroy*` linearly
paired in reverse on every error path. `destroyOmmResult` is safe to
call on a zero-initialized struct (no destruction happens), and every
`destroy*` is safe to call with `NULL`, so the failure paths stay
linear.

## Vertex layout requirements (consumer side)

If you use the strided API on `ommlod_createSimplifier` /
`ommlod_fillOmmBakeTargets` (recommended), pin the layout with a
static assertion so a future field reorder fails the build instead of
silently corrupting the bake:

```cpp
struct Vertex {
    glm::vec3 position;   // <-- MUST stay at offset 0
    glm::vec3 normal;
    glm::vec2 texcoord;
    // ...
};
static_assert(offsetof(Vertex, position) == 0,
              "ommlod reads positions from offset 0 of the vertex stride");
```

If your vertex layout cannot put position at offset 0, pass the
positions via a separate tightly-packed `float[3]` array with stride
`12` (the stride argument cannot be `< 12`).

## Slang shader integration

The library ships two Slang shaders:

- `ommlod_omm_bake.slang` — the bake compute shader you compile in
  Phase 3. You do not import it; you compile it as the entry-point
  (`main`, `[numthreads(OMMLOD_BAKE_GROUP_SIZE, 1, 1)]`, 96 threads). It needs the
  `spvGroupNonUniform`, `spvGroupNonUniformBallot` and `spvRayQueryKHR`
  capabilities; this repo compiles it with profile `spirv_1_6`.
- `ommlod_omm_utils.slang` — a Slang module exposing two public
  functions: `bary2indexFromFloat` (barycentrics → micro-triangle index)
  and `micro2bary` (canonical Vulkan/DX micro-triangle index →
  three barycentric corners). The bake shader imports it; you can
  too if you write a Slang hit shader and want the same expansion
  (see Phase 6.2).

For both, your `nvslang::SlangCompiler` must have the following on its
search paths:

```cpp
nvslang::SlangCompiler compiler;
compiler.addSearchPaths({pathToOmmlod / "shaders",    // for ommlod_omm_utils.slang
                         pathToOmmlod / "include"});  // for ommlod_gpu_types.h
```

Without `include/`, the bake shader fails at runtime with "module not
found" / "File not found" errors (because it `#include`s
`ommlod_gpu_types.h` from there).

## HLSL shader integration (Direct3D 12)

The library ships the bake kernel for Direct3D 12 as
`ommlod_omm_bake.hlsl` plus `ommlod_omm_utils.hlsli`, a hand port of the
Slang files that differs only in resource access. Compile it with dxc
`-T cs_6_6 -E main -HV 2021 -enable-16bit-types -I <ommlod>/include
-I <ommlod>/shaders`; Phase 3 lists the root signature and address
contract. Consumer HLSL hit shaders include `ommlod_omm_utils.hlsli` for
`micro2bary` and `ommlodBary2indexFromFloat`.

The `ommlod_shader_sync` test checks that both kernels declare the same
tuning constants; keep any algorithm change in the Slang kernel, the
HLSL kernel and the CPU bake together.

## CMake integration recap

In-tree subdirectory consumer:

```cmake
add_subdirectory(libs/ommlod)
target_link_libraries(your_target PRIVATE ommlod::ommlod)
```

Standalone (post-install) consumer:

```cmake
find_package(ommlod 1.2 CONFIG REQUIRED)
target_link_libraries(your_target PRIVATE ommlod::ommlod)
# ${ommlod_SHADER_DIR} and ${ommlod_INCLUDE_DIR} are now defined.
```

Options: `OMMLOD_ENABLE_CPU_BAKE` (ON) builds `ommlod_cpu_bake.h`;
`OMMLOD_INSTALL_SLANG` and `OMMLOD_INSTALL_HLSL` (both ON) choose which
kernels install under `share/ommlod/shaders` (`ommlod_SHADER_DIR` is only
defined when one does). The meshoptimizer copy must define
`MESHOPT_NVIDIA_RECORD_VERSION` 2 or later (the per-wedge collapse
records of `external/meshoptimizer`); configure and the simplifier source
both refuse an older one.

Either way, at runtime both paths must reach your Slang compiler:

```cpp
nvslang::SlangCompiler compiler;
// In-tree:
compiler.addSearchPaths({"libs/ommlod/include", "libs/ommlod/shaders"});
// Or, after find_package, with the CMake paths passed as definitions:
//   target_compile_definitions(your_target PRIVATE
//       OMMLOD_INCLUDE_DIR="${ommlod_INCLUDE_DIR}" OMMLOD_SHADER_DIR="${ommlod_SHADER_DIR}")
compiler.addSearchPaths({OMMLOD_INCLUDE_DIR, OMMLOD_SHADER_DIR});
```

## Common pitfalls

Ordered by cost when they hit. The first group produces wrong images
or silent memory corruption with no error anywhere; the second group
fails loudly at the call site.

Silent:

1. **Replacing an error with a count or a constant.** An absolute
   error floor flattens the ladder for small plants and makes every
   LOD identical for large ones; a triangle budget is inert because
   the simplifier obeys the error, not the count; a fixed node count
   at every distance is not an animation LOD. Wherever the reference
   expresses a decision as an error (see "From primitives to a LOD
   ladder"), keep it an error.
2. **Sizing the simplifier output with a different `targetError` than
   the lookup.** `ommlod_simplify` writes at most
   `getSimplificationAtError(simp, e).triangleCount` triangles for the
   same `e` and has no capacity argument; query and emit with one value.
3. **Confusing the fragment level with the micromap level** (§4.2), or
   adding `S` to a level by hand instead of reading
   `micromapSubdivisionLevel`.
4. **Attaching a whole mesh to one bone** (§1.2). The schedule cannot
   merge or animate what it does not see as separate elements. Same
   family: assigning bones per spatial cluster instead of per vertex or
   per authored element.
5. **Retention wins by default on non-instanced geometry.** With the
   default byte costs, a mesh referenced once keeps its source
   triangles and gets no card; if you simplified it coarsely first,
   the silhouette is gone and nothing restores it. Set both byte costs
   from your own renderer's numbers (§2.3).
6. **Repacking an index buffer without carrying the OMM table** (§5.2).
   Hits read a valid but wrong micromap.
7. **Applying the material-sentinel decode to `ommIndices`** (§6.1).
   `-2` means "no micromap" there.
8. **Hardcoded `modelRadius`** instead of the value returned by
   `ommlod_computeBakeInstances`. Constant today, but the value is
   the library's to choose.
9. **Two sites independently build `ommlod_OmmDesc[]`.** The target
   writer and the params writer must agree; use one helper.
10. **`pNext` storage lifetime on the BLAS build path.** Each
    `VkAccelerationStructureTrianglesOpacityMicromapEXT` is referenced
    by pointer through `pNext` and must out-live the build call.

Loud:

11. **Ignoring a `0` / `NULL` / `-1` return.** ommlod never throws and
    never asserts on caller input.
12. **`size_t` underflow after a null return** (`size() - 1` on an
    empty container).
13. **Sparse allocator readback of 0** treated as success. Usually a
    `tlasAddress` that does not point at the bake TLAS.
14. **Missing shader search-path entry** for `libs/ommlod/include`
    (Slang search path, or dxc `-I`).
15. **Triangle-count mismatch** between `ommlod_createSimplifier` and
    `ommlod_simplify`; the return value is a triangle count, not an
    index count.
16. **Vertex stride < 12** on `ommlod_fillOmmBakeTargets`.

## See also

- [IMPLEMENTATION_NOTES.md](IMPLEMENTATION_NOTES.md) — library
  internals (skeleton merging, simplifier, OBB tree, GPU bridge,
  Slang shaders).
