# DX12 backend and shader guide

Rules every translation unit and shader in this repository follows. Read
this before touching a `*_dx12.cpp` file or a `.hlsl` file. Section 13 maps
the backend and shader vocabulary onto the Vulkan sample
`vk_forest_ray_tracing`, which shares this host architecture, for readers
who work on both.

## 1. Layering

```
src/dx12/        The application's view of the D3D12 helpers (namespace
                 dx12): thin aliases over nvpro_core2's nvdx12 / nvdx12app
                 units, the Context that composes them (nvdx12::Context,
                 QueueTimeline, UploadRing, BuiltinKernels) with the
                 ID3D12DeviceRaytracing2 interfaces, and the PTLAS /
                 cluster wrappers (dx12_rtas), which live here because they need the preview
                 SDK. This is the only place that includes <d3d12.h>.
nvpro_core2/nvdx12/     Resources, allocator, descriptor heap, sampler
                 pool, uploaders, barriers, commands, upload ring, built-in
                 kernels, shader compiler, pipelines, acceleration
                 structures, profiler, queue timeline, context.
nvpro_core2/nvdx12app/  nvapp::ApplicationBase back end: swapchain, frame
                 loop, ImGui DX12 renderer, screenshots.
src/<module>/    Application code. forest/, terrain/ and scene/ split
                 API-agnostic host logic from the *_dx12.{hpp,cpp} GPU glue;
                 renderer/, postprocess/ and the DLSS / Streamline wrappers
                 are D3D12 code throughout. All of it reaches the device
                 through src/dx12/.
shaders/         HLSL. The shared *_shaderio.h headers are compiled by both
                 C++ and HLSL; they are bit-identical on both sides.
```

The `dx12` namespace re-exports the nvdx12 types under the application's
names (`dx12::Buffer`, `dx12::Image`, `dx12::CommandList` for
`ID3D12GraphicsCommandList7*`, `dx12::ScopeCommandList`,
`dx12::ProfilerGpuTimer`); the queue timeline (`nvdx12::QueueTimeline`)
and the uploaders are used under their nvdx12 names.
The application shell `dxapp::Application` is `nvdx12app::Application`,
which derives from `nvapp::ApplicationBase`: the base owns the GLFW window,
the ImGui context and dockspace, the element list and the frame loop; the
derived class adds the swapchain, the per-frame command lists and the ImGui
DX12 renderer. The stock menu, logger and profiler elements are the
nvdx12app mirrors of the nvapp ones (`nvdx12app::ElementDefaultMenu`,
`ElementLogger`, `ElementProfiler`); the window title is the app's own
`ElementFgWindowTitle`. nvdx12 compiles against the application's SDK, which
the application names through `DX12AgilitySdk_ROOT` and
`DX12AgilitySdk_SDK_VERSION`: `FindDX12AgilitySdk.cmake` accepts the flat
preview layout, and `NVDX12_EXPORT_AGILITY_SDK=OFF` leaves the
`D3D12SDKVersion` / `D3D12SDKPath` exports to the application.

## 2. Two kinds of 64-bit addresses

HLSL has no pointers; a shader reaches a buffer through a raw UAV
descriptor in the shader-visible heap. To keep every shared struct
bit-identical between C++ and HLSL, the 64-bit address fields carry an
encoded **shader address**:

```
shader address = (uint64(heapSlotOfRawUav) << 32) | byteOffset
```

Address arithmetic keeps working: the 64-bit `addr + offset`
(`Buffer::addressAt`, `addrElem`) moves the byte offset, and a buffer
larger than 4 GiB owns consecutive heap slots, one per 4 GiB window, so a
carry into the high word lands on the right descriptor. The index and byte
offset the `addr*` accessors take are 32-bit and added to the low word only,
so each access must lie inside the window its address names.

The HLSL side of the contract is `nvdx12/shaders/bindless.h` in
nvpro_core2 (`#include <nvdx12/shaders/bindless.h>`): the `addrLoad` /
`addrStore` / `addrAtomic*` accessors run on the raw UAV an address names
(section 8 lists them), and `nvdx12::BuiltinKernels` compiles its kernels
against the same header.

Every scene buffer, the static ones (geometry, materials, scene tables)
included, is its own `ResourceAllocator::createBuffer` allocation with its
own raw UAV slot; D3D12MA places the small ones in shared heaps, and each
shows up in the allocator's accounting.

| Field                      | Meaning                                                      |
|----------------------------|--------------------------------------------------------------|
| `dx12::Buffer::address`    | shader address; store it in shader I/O structs               |
| `dx12::Buffer::gpuAddress` | `D3D12_GPU_VIRTUAL_ADDRESS`; pass it to the D3D12 API         |
| `dx12::AccelerationStructure::gpuAddress` | BLAS / CLAS / template / OMM array address for the API **and** for instance records written by shaders |
| `dx12::AccelerationStructure::shaderHandle()` | `uint64(srvSlot) << 32`; what a shader needs to trace against a TLAS or PTLAS |

Rules:

- A `uint64_t` that a shader dereferences is a shader address.
- A `uint64_t` the driver consumes (acceleration-structure build inputs,
  indirect argument buffers, SBT, PTLAS and cluster operation arguments,
  BLAS addresses inside instance records, CLAS addresses inside cluster
  BLAS reference lists) is a GPU virtual address.
- Shaders that copy BLAS / CLAS addresses into records never dereference
  them, so those table fields hold `gpuAddress` values.
- A TLAS or PTLAS reached from a shader (`RtBindings::tlasAddress`,
  `FroxelConfig::tlasAddress`, probe push data, the OMM bake constants) is
  a shader handle; the shader does
  `RaytracingAccelerationStructure tlas = ResourceDescriptorHeap[uint(h >> 32)]`.

## 3. Descriptor heap

One shader-visible `CBV_SRV_UAV` heap and one sampler heap for the whole
process (`dx12::DescriptorHeapManager`, published through
`Resources::resourceHeap`). Shader Model 6.6 `ResourceDescriptorHeap[]` /
`SamplerDescriptorHeap[]` index them directly; there are no descriptor
tables and no root descriptors except the push-data SRV below.

Image slots come in pairs, typed `nvdx12::ImageSlot`: `acquireImageSlot()`
returns the pair, `srv` is the SRV slot the shader receives and `uav()` the
UAV of mip 0 right after it. `writeImageSlot()` writes both,
`writeSampledImageDescriptor(slot.srv, ...)` the SRV only. `bindless.h`'s `HEAP_SRV` /
`HEAP_UAV` hide the `+ 1`; the `HEAP_TEX_*` and `HEAP_IMG_*` macros of
`heap_resources.h` type the accesses. Single descriptors (`acquireSlots`)
serve everything else: buffers own raw UAV slots allocated and written by
`ResourceAllocator::createBuffer` (`writeBufferDescriptor`), SRV-only images
(`writeSampledImageDescriptor`) and display SRVs one slot.

Sampler slots are deduplicated by `D3D12_SAMPLER_DESC` through
`dx12::SamplerPool` (`DescriptorHeap::acquireSamplerDescriptor` underneath);
the slot index is what the shader uses.

ImGui display of scene images: ImGui alpha-blends every texture it draws,
and the beauty images carry the haze guide in alpha. The g-buffer therefore
keeps separate display SRVs (`DescriptorHeapManager::writeDisplayImage`,
component mapping R,G,B,1) and hands those to `ImGui::Image`; sampling the
plain SRV would blend the whole viewport against the window background.

## 4. Root signature and push data

One global root signature for every compute pipeline and every ray-tracing
state object:

| Root parameter | Contents                                                |
|----------------|---------------------------------------------------------|
| 0              | root SRV `t0`: push data, a `ByteAddressBuffer`          |
| 1              | 60 root constants `b0` (240 bytes): `nvdx12::cmdPushConstants` |
| flags          | `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED`, `SAMPLER_HEAP_DIRECTLY_INDEXED` |

Two tiers of pushing exist, as on the Vulkan side (`vkCmdPushConstants`,
`vkCmdPushDataEXT`). `nvdx12::cmdPushConstants(cmd, data, bindPoint)` sets
root constants, up to 240 bytes in constant-buffer packing, read in the
shader through `PUSH_CONSTANTS(T, name)`; this application does not use
them. It pushes data everywhere (the forest's blocks exceed 240 bytes):
`res.cmdPushData(cmd, data, size)` copies the data into an
upload ring and points root parameter 0 at it (an
`nvdx12::UploadRing` follows the signals of the `QueueTimeline` it is created
on; `nvdx12app::Application` owns one on its frame queue, `cmdPushData` and
`getUploadRing`, while the renderer uses its own in `dx12::Context`). Constant-buffer
packing never enters the picture; the shader reads the struct with
`g_pushData.Load<T>(0)`, which uses the same natural layout as C++. The
root SRV declaration and `PUSH_DATA` come from `bindless.h`:

```hlsl
#include <nvdx12/shaders/bindless.h>
PUSH_DATA(ShaderIO, shaderIO);   // static const ShaderIO shaderIO = g_pushData.Load<ShaderIO>(0);
```

Ray tracing shaders do not keep a copy: `raytrace_common.h` defines `pc` as
`g_pushData.Load<PushConstant>(0)` and `RTB`, `FRAME_INFO`, `SKY_INFO` and
`LIGHT_GRID_CONFIG` as loads at each use. A `static const` copy made at
shader entry stays live across every `TraceRay` and `Invoke`, and shader
execution reordering saves and restores it with the thread; reloading the
few fields a site needs is cheaper than carrying the structs. The same rule
applies to constant blocks reached through an address in compute kernels
(`#define SHADER_IO addrLoad<ScatteredObjectsShaderIO>(pc.ioAddress)`),
which keeps the entry block free of up-front loads.

Bind order per command list: `res.resourceHeap->cmdBind(cmd)` once (sets
the two descriptor heaps and the compute root signature), then per
dispatch `cmd->SetPipelineState(pso); res.cmdPushData(cmd, ...); cmd->Dispatch(...)`.
Ray tracing uses `cmd->SetPipelineState1(stateObject)` and `DispatchRays`
with the same root signature.

## 5. Barriers and layouts

Enhanced barriers only (`ID3D12GraphicsCommandList7::Barrier`). Resources are
created with an initial barrier layout (`CreateResource3` of the D3D12 Memory
Allocator behind `nvdx12::ResourceAllocator`); buffers have no layout,
textures have a layout tracked in `dx12::Image::layout`.

- `dx12::cmdMemoryBarrier(cmd)` records a global barrier (SYNC_ALL /
  ACCESS_COMMON). The per-frame schedule places one between dependent
  dispatches.
- `dx12::cmdImageBarrier(cmd, image, newLayout)` transitions a texture.
  Storage images use `D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS`, sampled images
  `D3D12_BARRIER_LAYOUT_SHADER_RESOURCE`, copies `COPY_SOURCE` /
  `COPY_DEST`. The helper is idempotent: a transition to the current layout
  records nothing.

No layout allows UAV writes and sampled reads at once, so an image that is
both stored to and sampled is transitioned at the point of use (G-buffer
attachments before compositing, the sky env map after its bake, the froxel
ping-pong pair each frame).

Acceleration structure buffers are created as acceleration-structure
resources (`D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE`) and never
transitioned; a global barrier orders builds against consumers.

## 6. Command helpers

| Operation                      | Call                                                        |
|--------------------------------|-------------------------------------------------------------|
| compute dispatch               | `cmd->Dispatch`                                             |
| indirect dispatch              | `dx12::cmdDispatchIndirect(cmd, *res.context, buffer, offset)` (`ExecuteIndirect` with the shared dispatch command signature) |
| small buffer update            | `dx12::cmdUpdateBuffer(cmd, *res.context, buffer, offset, size, data)` (ring upload + `CopyBufferRegion`) |
| buffer fill                    | `dx12::cmdFillBuffer(cmd, *res.context, buffer, offset, size, value)` (compute fill kernel) |
| buffer copy                    | `cmd->CopyBufferRegion`                                     |
| image copy                     | `dx12::cmdCopyImage(cmd, src, dst)` (`CopyTextureRegion`)   |
| scaled blit                    | `dx12::cmdBlitImage(cmd, *res.context, src, dst, filter, dstRect)` (compute kernel; `dstRect` defaults to the whole destination) |
| image to buffer                | `dx12::cmdCopyImageToBuffer(cmd, image, buffer, offset)` (placed footprint at a 512-aligned offset, row pitch 256-aligned; `dx12::imageSubresourceFootprint` reports the layout) |
| buffer to image                | `dx12::cmdCopyBufferToImage(cmd, buffer, offset, image)`    |
| mip generation                 | `dx12::cmdGenerateMipmaps(cmd, *res.context, image)`                      |
| GPU timing                     | `dx12::ProfilerGpuTimer` sections                           |
| device idle                    | `dx12::Context::waitIdle()`                                 |
| single-time command list       | `dx12::ScopeCommandList cmd(*res.context)`; submits through `LoadingScreen::dispatchToMainThreadAndWait` while a worker thread loads (section 11) |

Readback buffers (`D3D12_HEAP_TYPE_READBACK`) are mapped once for their
lifetime; host-visible upload buffers likewise. `Buffer::mapping` is valid
for those, null for default-heap buffers.

## 7. Pipelines and shaders

- Compute: `Resources::rebuildComputePipeline(pso, "forest/forest_1_cleanup_partitions.comp.hlsl", nullptr, defines)`
  compiles with dxc (`cs_6_6`, `-HV 2021`, `-enable-16bit-types`,
  `-I shaders`) and creates the PSO with the global root signature; the
  third parameter, `outCompiled`, optionally receives the DXIL blob. A
  compile failure keeps the previous PSO.
- Ray tracing: one DXIL library per stage (the minimal pipeline shares one
  closest-hit library, see section 14), compiled as `lib_6_9`
  (`lib_6_10` on a Shader Model 6.10 device). The state object
  carries `D3D12_RAYTRACING_PIPELINE_FLAG_ALLOW_OPACITY_MICROMAPS`. SBT
  layout and hit-group indices are defined in `shader_hit_groups.hpp`.
- Compiled DXIL is cached on disk under the scene cache folder, keyed by
  the hash of the preprocessed source and the compile arguments.
- Every compute entry point is declared `[numthreads(...)] [WaveSize(32)]`;
  the wave-cooperative code assumes 32 lanes.
- Rasterization: `nvdx12::GraphicsPipelineState` holds the members of
  `nvvk::GraphicsPipelineState` as D3D12 structures with its defaults
  (back-face culling, depth test on, per-attachment blending, one attachment
  without blending) and `GraphicsPipelineCreator` holds the root signature
  (`pipelineInfo`), the formats (one R8G8B8A8_UNORM target and a D32_FLOAT
  depth buffer by default) and per-stage DXIL, and builds the PSO; the
  topology type follows the command-list topology and an invalid shader
  blob fails the creation. Vertices are pulled through shader addresses; the
  global root signature has no input layout. `DescriptorHeap::cmdBind` sets it
  for compute and, on a direct list, for graphics; `cmdPushConstants` and
  `cmdPushData` take the bind point. `nvdx12::RenderTarget` mirrors `nvvk::RenderTarget`: color and depth
  images with their SRV/UAV slot pairs, ImGui display SRVs, RTVs and a DSV, and
  the render pass state (`RenderTargetState::cmdBeginRendering`); this
  renderer's `GBuffer` wrapper owns two compute-only ones (`main`, `dlssOut`:
  UAVs, no RTVs, resting in UNORDERED_ACCESS) like the Vulkan wrapper owns two
  `nvvk::RenderTarget` (storage images resting in GENERAL).
- Shared GPU features: `nvshaders_host` provides the tone mapper and the
  skies as D3D12 hosts (`TonemapperDx12`, `SkySimpleDx12`, `SkyPhysicalDx12`)
  built from the same Slang sources through `compile_slang(... TARGET dxil)`,
  behind `NVPRO2_NVSHADERS_HOST_DX12` with `NVPRO2_DXC_DIR` naming the
  `dxcompiler.dll` slangc needs. `nvslang::SlangCompiler::dxilTarget()` and
  `getCode()` give the same at run time.

## 8. Shader vocabulary

`shaders/glsl_compat.h` is included by every shader before anything else
(the `*_shaderio.h` headers include it themselves on the HLSL side). It
provides GLSL-style type names and builtins, the matrix wrappers, the
compute entry point and the subgroup operations, so shading code reads the
same in this repository and in the Vulkan sample. It includes the HLSL side
of the nvdx12 shader contract, `nvdx12/shaders/bindless.h` from nvpro_core2:
the shader-address accessors, the push-constant and push-data accessors and
the heap pairs (`HEAP_SRV`, `HEAP_UAV`, `HEAP_SAMPLER`). Use the names they
provide rather than their raw HLSL equivalents. `shaders/forest_compat.h`
adds the application's `forestClusterID()` and `CLUSTER_ID_INVALID` on top
of it.

Types and builtins: `vec2/3/4`, `ivec*`, `uvec*`, `bvec*`, `uint32_t`,
`int32_t`, `uint64_t`, `float16_t`, `f16vec*`, `uint16_t`, `uint8_t` (a
`uint` holding one byte), `mix`, `fract`, `inversesqrt`, `mod`,
`atan(y, x)`, `floatBitsToUint`, `uintBitsToFloat`, `intBitsToFloat`,
`floatBitsToInt`, `packHalf2x16`, `unpackHalf2x16`, `packUnorm4x8`,
`unpackUnorm4x8`, `bitfieldExtract`, `bitfieldInsert`, `bitCount`,
`findLSB`, `findMSB`, `greaterThan` and the other relational vector
functions, `any`, `all`, `not`. `dFdx` / `dFdy` map to `ddx` / `ddy`,
which the compiler rejects at the call site outside pixel shaders. `mix` is
`lerp`, which blends: GLSL's per-component select `mix(x, y, bvecN)` is
written `select(b, y, x)`.

Matrices: `mat2`, `mat3`, `mat4`, `mat3x4`, `mat4x3` are structs of column
vectors with the same memory layout as glm, so shared structs stay
bit-identical. Operators do not apply; use the helpers:

| Expression                   | Helper                                   |
|------------------------------|------------------------------------------|
| matrix * vector              | `mulMV(M, v)`                            |
| vector * matrix              | `mulVM(v, M)`                            |
| matrix * matrix              | `mulMM(A, B)`                            |
| column `i`                   | `M.c[i]`                                 |
| element `i, j`               | `M.c[i][j]`                              |
| upper-left 3x3 of a `mat4`   | `mat3FromMat4(M4)`                       |
| `mat3` from columns          | `mat3Cols(c0, c1, c2)`                   |
| identity `mat4`              | `mat4Identity()`                         |
| transpose, inverse           | `transpose(M)`, `inverse(M)` (overloads in the compat header) |
| `mat3x4` instance transform  | `transformPoint3x4(M, p)`                |

Buffers (section 2): loads and stores are explicit.

| Access                                    | Call                                          |
|-------------------------------------------|-----------------------------------------------|
| array element read                        | `addrLoad<Elem>(ref, i)` or `SHIO_LOAD(T, ref, i)` |
| array element write                       | `addrStore(ref, i, v)`                        |
| struct field read                         | `addrLoad<Struct>(ref).member`                |
| struct field write                        | load the struct, modify, `addrStore(ref, 0, s)`, or use an `*_OFFSET` constant with `addrStoreAt<T>(ref, byteOffset, v)` |
| atomic add on a field                     | `addrAtomicAdd(ref, FIELD_OFFSET, v)`         |
| other 32-bit atomics                      | `addrAtomicMax / addrAtomicOr / addrAtomicXor / addrAtomicCompSwap / addrAtomicExchange` |
| 64-bit atomics                            | `addrAtomicAdd64 / addrAtomicCompSwap64` (SM 6.6) |
| float atomic add                          | `addrAtomicAddFloat` (compare-exchange loop)  |
| single byte                               | `addrLoadU8(addr, i)`                         |

Plain raw buffer accesses are coherent only within a thread group, and
`SHIO_BUFFER_REF_DECLARE*` drop the GLSL `readonly` / `coherent` keywords.
A shader that spins on values other thread groups write defines
`ADDR_GLOBALLY_COHERENT` before including `glsl_compat.h`, which switches
every accessor to a `globallycoherent RWByteAddressBuffer` (see section 9).

Byte offsets for atomically updated struct members are declared next to the
struct in the shader I/O header as `static const uint32_t NAME_OFFSET = ...;`
with a C++ `static_assert(offsetof(...) == NAME_OFFSET)` under `__cplusplus`
(`FOREST_OUTPUT_WRITE_INSTANCE_COUNT_OFFSET` in forest_shaderio.h, for
example).

The same offsets serve array members of a parameter block. A block read
through a use-site macro (`#define IO addrLoad<T>(addr)`, section 4) costs
only the fields a site reads. An array field indexed with a runtime value is
different: the whole struct then lives in indexable per-thread memory for the
entire kernel. Read dynamically indexed arrays straight from the buffer with
`addrLoadAt<T>(addr, NAME_OFFSET + stride * i)` (`SCATTER_IO_*_OFFSET` in
scattered_objects_shaderio.h); never index an array of the static-const
copy.

Images and samplers: the `HEAP_*` macros from `heap_resources.h` index
`ResourceDescriptorHeap` / `SamplerDescriptorHeap`.
`HEAP_TEX_SAMPLE_2D(texSlot, sampSlot, uv)` samples, `HEAP_IMG_SIZE_*` and
`HEAP_TEX_SIZE_2D(texSlot, lod)` query sizes, `HEAP_TEX_LEVELS_2D(texSlot)`
the mip count.

Compute built-ins: `gl_GlobalInvocationID`, `gl_LocalInvocationID`,
`gl_WorkGroupID`, `gl_LocalInvocationIndex`, `gl_SubgroupInvocationID` and
the other `gl_Subgroup*` values are static globals assigned at the top of
the entry point from `SV_DispatchThreadID`, `SV_GroupThreadID`,
`SV_GroupID`, `SV_GroupIndex`, `WaveGetLaneIndex()`. There is no
`gl_NumWorkGroups`; shaders that need the dispatch size receive it in push
data. The `COMPUTE_ENTRY(name, X, Y, Z)` macro writes the entry function,
the attributes and the global assignments, and calls `void name_body()`.

Wave operations: the compat header provides the `subgroup*` names
(`subgroupBallot`, `subgroupBallotBitCount`, `subgroupBallotExclusiveBitCount`,
`subgroupBallotFindLSB`, `subgroupAdd / Min / Max / Or / And / Xor`,
`subgroupExclusiveAdd`, `subgroupInclusiveAdd`, `subgroupAny / All / Elect`,
`subgroupBroadcastFirst / Broadcast / Shuffle / ShuffleXor`) over the `Wave*` intrinsics,
plus `ballotBitCount`, `ballotExclusiveBitCount` and `ballotFindLSB` on a
`uint4` ballot and the shuffle-based `waveClusteredAdd4` /
`waveClusteredOr4`.

Ray tracing uses the HLSL intrinsics directly (`TraceRay`,
`DispatchRaysIndex()`, `InstanceID()`, `PrimitiveIndex()`, `RayTCurrent()`,
`HitKind()`, ...); payloads are plain structs and the compiler passes
`-disable-payload-qualifiers` for library profiles.
`mat4x3FromObjectToWorld()` wraps `ObjectToWorld3x4()`. Under
`FOREST_HAS_SM_6_10` the hit shaders fetch vertex positions with
`TriangleObjectPositions()` (SM 6.10, BLAS built with `ALLOW_DATA_ACCESS`)
and read `ClusterID()`; otherwise they fall back to the vertex-buffer fetch,
which needs `Geometry::positions` to stay allocated for the whole session
(`ForestDx12::freeBakingResiduals` keeps it), and `ClusterID()` reads as
`CLUSTER_ID_INVALID`. Shader Execution Reordering uses `dx::HitObject`,
`dx::HitObject::TraceRay`, `dx::MaybeReorderThread` and `HitObject::Invoke`
(SM 6.9). Inline queries against OMM geometry declare
`RayQuery<RAY_FLAG_NONE, RAYQUERY_FLAG_ALLOW_OPACITY_MICROMAPS>` when compiled
for SM 6.9 (`bake_heightmap_delta`); compute shaders compiled as cs_6_6, such
as the fog march, use a plain `RayQuery<RAY_FLAG_NONE>` and rely on the
pipeline-state flags in `src/dx12/dx12_pipelines.cpp`. There is no shader
clock; the heat-map clock view reports 0.

HLSL has no scalar splat constructor: write `vec3(1.0, 1.0, 1.0)` or
`(1.0).xxx`, never `vec3(1.0)`.

## 9. Partitioned TLAS and clusters

PTLAS and cluster acceleration structures use the preview Agility SDK API
(`ID3D12DeviceRaytracing2::GetRTASOperationPrebuildInfo`,
`ID3D12CommandListRaytracing2::ExecuteIndirectRTASOperations`), public
since Agility SDK 1.722.0-preview. `cmake/DirectX12Sdk.cmake` fetches that
SDK (Microsoft.Direct3D.D3D12, `DXFOREST_AGILITY_SDK_VERSION`) and the
shader compiler (Microsoft.Direct3D.DXC, `DXFOREST_DXC_VERSION`) from
NuGet, and stops configuring when the SDK's `d3d12.h` lacks the API.

The ray-tracing shaders compile with Shader Model 6.10 and
`FOREST_HAS_SM_6_10=1` (`dx12::DeviceFeatures::shaderModel610`); on a device
without it they compile with `FOREST_HAS_SM_6_10=0` and `lib_6_9`. A device
or driver that reports no PTLAS / cluster support makes the application exit
with an error unless `--allowdegraded` is passed, in which case it falls back
to a regular TLAS and runs without the terrain, which has no non-cluster
path.

`src/dx12/dx12_rtas.hpp` wraps the API; `*_dx12.cpp` files call the wrapper,
never the interfaces. The GPU-side argument structs are declared for HLSL in
`shaders/rtas_shaderio.h` with the same field order as the API header; the
compute shaders that fill them (`terrain_*_instantiate`,
`forest_6_write_instances`, `*_write_instances`) write those structs.

Two batched-operation details of the preview runtime:

- `ResultSizeArray` entries are `UINT64` with a stride that is a multiple of
  8 bytes, for every operation type. A 4-byte stride makes the runtime write
  every other entry and leaves the rest at zero (`dx12_backend_test` checks
  this with a four-cluster GET_SIZES). Host code reads the arrays as
  `uint64_t`; the terrain lookup tables that stay 32-bit are filled from a
  host copy.
- `IndirectArgumentArraySize` is the GPU address of a `UINT` count. Null
  means every one of `ClusterLimits.MaxArgCount` records is processed.

`TriangleObjectPositions()` on cluster geometry requires
`D3D12_RTAS_OPERATION_FLAG_ALLOW_DATA_ACCESS` on the operation that built
the CLAS (CLAS from triangles, cluster templates, template instantiation);
the size queries must carry the same flags. Regular BLAS carry
`BUILD_FLAG_ALLOW_DATA_ACCESS` for the same reason.

Pipelines must opt in to clustered geometry. Every ray-tracing state object
that traces against a TLAS or PTLAS containing cluster BLAS sets
`D3D12_RAYTRACING_PIPELINE_FLAG_ALLOW_CLUSTERED_GEOMETRY` (added by
`dx12::createRayTracingPipeline` on devices with cluster support), and compute shaders below SM 6.9 that use `RayQuery`
on such structures get `D3D12_PIPELINE_STATE_FLAG_RAYQUERY_ALLOW_CLUSTERED_
GEOMETRY_ON_PRE_SM69_SHADERS` on their PSO (the opacity-micromap twin of that
flag applies for the same reason). Without the flag, hits on cluster geometry
are undefined: `ClusterID()` reports no cluster and the hit shaders
misread the cluster indices.

Inline ray queries and opacity micromaps: on the preview runtime a
`RayQuery<..., RAYQUERY_FLAG_ALLOW_OPACITY_MICROMAPS>` traced from a ray
generation library does not report the OMM-linked leaf triangles, while
`dx::HitObject::TraceRay` with the same flags does. Every shadow ray (sun,
sky and local lights, the last from `shaders/scene/light_sampling.h`)
therefore goes through `shadowRayVisible` in raytrace_beauty_gi.rgen.hlsl,
which uses `HitObject::TraceRay` with `RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH |
RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER`; the water
mirror-distance trace (`traceReflectionDistance`) also uses
`HitObject::TraceRay`. The compute-shader ray
queries (fog march, probes, terrain bake) cannot take that route and use
`RayQuery`; whether they see the leaf geometry on this runtime is untested.

Cross-group memory visibility: a shader that spins on buffer values other
thread groups write (the terrain triangle-split work queue) must read them
through `globallycoherent` resources; plain `RWByteAddressBuffer` loads can
keep returning stale cache lines even after `DeviceMemoryBarrier()`, and
the dispatch never terminates. Such a shader defines
`ADDR_GLOBALLY_COHERENT` before including `glsl_compat.h`, which switches
every `addr*` accessor to a `globallycoherent RWByteAddressBuffer`.

Environment switches isolate the PTLAS / cluster pieces at run time without a
rebuild (all diagnostic): `DXFOREST_NO_TERRAIN=1`, `DXFOREST_NO_CLUSTERS=1`
(forest LOD clusters), `DXFOREST_NO_TRIFETCH=1` (forest hit shaders read
the kept position buffers instead of the position fetch), `DXFOREST_RT_PROFILE=lib_6_9`,
`DXFOREST_TERRAIN_STAGES=N` (first N of the seven per-frame terrain stages),
plus `accelerationStructure.useRegularTlas` in the scene file. Each switch
logs a line at startup; check it before trusting a run. Three more log
intermediate data: `DXFOREST_DEBUG_SKY=1` (baked sky rows against a CPU
evaluation), `DXFOREST_DEBUG_TLAS=1` (regular-TLAS instance statistics) and
`DXFOREST_SUBMIT_TRACE=1` (every direct-queue submission with its fence value).

## 10. Opacity micromaps

DXR 1.2: the OMM array is an acceleration structure of type
`D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_ARRAY`, built
with `BuildRaytracingAccelerationStructure` from
`D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_DESC`. A BLAS with OMMs uses
`D3D12_RAYTRACING_GEOMETRY_TYPE_OMM_TRIANGLES` and a
`D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC`; the instance flags are
`FORCE_OMM_2_STATE` / `DISABLE_OMMS`. Support is
`D3D12_FEATURE_DATA_D3D12_OPTIONS21::OpacityMicromapSupported`. The
micromap bake itself (ommlod) runs as a compute shader compiled at startup
from `libs/ommlod/shaders/ommlod_omm_bake.hlsl` and recorded through the
adapter in `libs/ommlod/include/ommlod_dx12.h`. This sample uses 2-state
OMMs: pass 0 writes hardware opacity and allocates sparse blocks; the host
builds the OMM array and linked proxy acceleration structures before pass 1
writes front/back sparse shading records. See the forest-module section of
[IMPLEMENTATION_NOTES.md](../IMPLEMENTATION_NOTES.md).

## 11. Threads

The render thread owns queue submission and idle waits. Worker threads
record on their own command allocators (`dx12::ScopeCommandList`) and hand
the submit back through `LoadingScreen::dispatchToMainThreadAndWait`, as
`Resources::flushUploads` does for the uploader's batches.
`ID3D12Device` methods are thread-safe; `ID3D12CommandQueue` is only
touched from the render thread, except by an uploader batch past its flush
size, which submits from the appending thread. The push-data ring and the descriptor heap
slot allocators are thread-safe.

## 12. Naming

Module GPU glue lives in `*_dx12.{hpp,cpp}` files and classes named
`XxxDx12` (`ForestDx12`, `TerrainDx12`, `SceneDx12`, `LightsDx12`,
`WindDx12`, `AircraftDx12`, `ScatteredObjectsDx12`). CMake options and C++
guards use the `DXFOREST_` prefix.

## 13. Correspondence to the Vulkan sample

`vk_forest_ray_tracing` has the same host architecture, module layout,
caches, configuration files, recordings and UI; the GPU API layer differs.
The tables below map its vocabulary onto this repository's.

Host types and helpers:

| Vulkan sample                              | This repository                                             |
|--------------------------------------------|-------------------------------------------------------------|
| `VkDevice`, `VkPhysicalDevice`, `VkInstance`, `nvvk::QueueInfo` | `dx12::Context*` (`res.context`)                 |
| `VkCommandBuffer`                          | `dx12::CommandList`                                         |
| `nvvk::Buffer` / `nvvk::BufferTyped<T>` / `nvvk::LargeBuffer` | `dx12::Buffer` / `dx12::BufferTyped<T>` / `dx12::Buffer` (`.buffer`, `.address`, `.gpuAddress`, `.mapping`) |
| `nvvk::BufferRange` / `BufferRangeTyped<T>` | `nvdx12::BufferRange` / `BufferRangeTyped<T>` (`makeBufferRange`)  |
| `nvvk::Image`                              | `dx12::Image` (`.image`, `.format`, `.extent`, `.mipLevels`, `.layout`) |
| `nvvk::AccelerationStructure` (`.address`) | `dx12::AccelerationStructure` (`.gpuAddress`, `.shaderHandle()`) |
| `VkDeviceAddress`, `VkDeviceSize`          | `uint64_t`                                                  |
| `VkFormat`                                 | `DXGI_FORMAT`                                               |
| `VkExtent2D` / `VkExtent3D` / `VkOffset3D` | `nvdx12::Extent2D` / `Extent3D` / `Offset3D`                |
| `VkRect2D`                                 | `D3D12_RECT` (`DEFAULT_D3D12_RECT(width, height)`)          |
| `VkImageLayout`                            | `D3D12_BARRIER_LAYOUT`                                      |
| `VkPipeline` (member)                      | `dx12::ComPtr<ID3D12PipelineState>`                         |
| `VkPipeline` (parameter)                   | `ID3D12PipelineState*`                                      |
| `vkCreateRayTracingPipelinesKHR` + `nvvk::SBTGenerator` | `nvdx12::createRayTracingPipeline` (`RayTracingPipelineCreateInfo`, `ComPtr<ID3D12StateObject>`; app wrapper `dx12::createRayTracingPipeline(ctx, ...)`) + `dx12::SBTGenerator` (exports by name; `calculateSBTBufferSize(pipeline)`, `populateSBTBuffer(address, size, data)`) |
| `nvvk::getGroupCounts`                     | `nvdx12::getGroupCounts` (`compute_pipeline.hpp`; `Extent2D` / `Extent3D` / `uint32_t`) |
| `shaderc::SpvCompilationResult`            | `dx12::ShaderBlob`                                          |
| `VkSampler`                                | `uint32_t` sampler slot                                     |
| `nvapp::ImTexture` / `VkDescriptorSet` (ImGui previews) | heap slots; `ImTextureID` = `heap->gpuHandle(slot).ptr` |
| `nvvk::ResourceAllocator`                  | `dx12::ResourceAllocator`                                   |
| `nvvk::AsyncUploader` on the graphics queue (`res.uploader`) | `nvdx12::AsyncUploader` on the direct queue (`res.uploader`): same `append*`, `res.flushUploads()` (the batch is submitted from the render thread, ahead of the list being recorded), `res.finishUploads()` for a scope that only uploads, `releaseCompletedAllocations()`; the Vulkan uploader orders each batch with barriers (`orderUploadBatch`), which ExecuteCommandLists boundaries provide in D3D12 |
| `nvvk::UploaderInterface` / `CmdUploaderInterface`, `FrameUploader`, `AsyncUploader` | `nvdx12::` same names (`uploader_interface.hpp`, `frame_uploader.hpp`, `async_uploader.hpp`; no queue ownership: images cross queues in COMMON) |
| `nvvk::SamplerPool`                        | `dx12::SamplerPool` (default sampler trilinear over the whole chain) |
| `nvvk::DescriptorHeap` (`acquireSamplerDescriptor`, `write*Descriptor`) | `nvdx12::DescriptorHeap` (same names on heap slots; `writeImageSlot` for SRV / UAV pairs, `cmdBind`) |
| `nvvk::BufferSubAllocator` / `BufferCircularAllocator` | `nvdx12::BufferSubAllocator` / `BufferCircularAllocator` (same API; `subRange` gives a `BufferRange`) |
| `nvvk::ManagedCommandPools`                | `nvdx12::ManagedCommandPools` (command allocators recycled by fence value) |
| `nvvk::mipLevels`, `findSupportedFormat`, `findDepthFormat` | `nvdx12::` same names (`formats.hpp`)          |
| `DEFAULT_VkClearDepthStencilValue`, `DEFAULT_VkRect2D(extent)` | `DEFAULT_D3D12_DEPTH_STENCIL_VALUE`, `DEFAULT_D3D12_RECT(width, height)` |
| `nvvkglsl::GlslCompiler`                   | `dx12::ShaderCompiler`                                      |
| `nvvk::ProfilerGpuTimer`                   | `dx12::ProfilerGpuTimer`                                    |
| `nvvk::Context` (`getInstance`, `getPhysicalDevice`, `forceGPU`, `preSelectPhysicalDeviceCallback`) | `nvdx12::Context` (`getDxgiFactory`, `getAdapter`, `forceGPU`, `preSelectPhysicalDeviceCallback` with a device) |
| `nvvk::QueueInfo`                          | `nvdx12::QueueInfo` (`familyIndex` = `D3D12_COMMAND_LIST_TYPE`) |
| `nvvk::QueueTimeline`, `SubmitInfo`, `CmdPreSubmitInfo` | `nvdx12::QueueTimeline`, `SubmitInfo`, `CmdPreSubmitInfo` (command lists, fence waits / signals) |
| `nvvk::SemaphoreState`, `SemaphoreSubmitState`, `createTimelineSemaphore` | `nvdx12::` same names on `ID3D12Fence` (state waits and tests take no device) |
| `nvvk::createTransientCommandPool`, `create/begin/endSingleTimeCommands` | `nvdx12::` same names (`ID3D12CommandAllocator`, list type) |
| `nvvk::ScopeCommandBuffer cmd(device, queue)` | `dx12::ScopeCommandList cmd(*res.context)`               |
| `nvvk::RenderTarget` as storage targets (`GBuffer`: GENERAL layouts, default usage) | `nvdx12::RenderTarget` (`colorFlags` ALLOW_UNORDERED_ACCESS and `layouts.color` UNORDERED_ACCESS; `update(cmd, Extent2D)` then `cmdClear(cmd)` on a recreating update in both; slot pairs, `getUiImageView().ptr` where Vulkan wraps `getUiImageView()` in an `nvapp::ImTexture`) |
| `nvvk::RenderTarget` / `RenderTargetState` | `nvdx12::RenderTarget` / `RenderTargetState` (same names; RTV / DSV handles and heap slots for views, D3D12 render passes, `std::optional<D3D12_RESOLVE_MODE>` resolves) |
| `nvvk::GraphicsPipelineState` / `GraphicsPipelineCreator` | `nvdx12::GraphicsPipelineState` / `GraphicsPipelineCreator` (same members as D3D12 structures; root signature in `pipelineInfo.pRootSignature`; `createGraphicsPipeline(device, state, pipeline)`) |
| `nvshaders::Tonemapper`, `SkySimple`, `SkyPhysical` | `nvshaders::TonemapperDx12`, `SkySimpleDx12`, `SkyPhysicalDx12` |
| `nvapp::ElementCamera`, `ElementDefaultMenu`, `ElementDefaultWindowTitle`, `ElementLogger`, `ElementProfiler`, `ElementSequencer` | `nvdx12app::` same names |
| `nvvk::AccelerationStructureBuilder` / `AccelerationStructureHelper` | `nvdx12::` same names (compacted sizes from postbuild info; the builder records its own barriers) |
| `nvvk::AccelerationStructureBuildData`     | `dx12::AccelerationStructureBuildData` (`asGeometry`, `buildInfo`, `sizeInfo`, `makeCreateInfo()`; `setInstances` for the TLAS; builds record no barrier, use `cmdAccelerationStructureBarrier`) |
| `nvvk::toTransformMatrixKHR`               | `dx12::toTransformMatrix(matrix, instance.Transform)`       |
| `nvvk::PartitionedAccelerationStructure`   | `dx12::PartitionedTlas`                                     |
| `VkMicromapEXT`                            | `dx12::AccelerationStructure` (OMM array)                   |
| `vkDeviceWaitIdle(device)`                 | `res.context->waitIdle()`                                   |
| `NVVK_CHECK(expr)` (fatal)                 | `NVDX12_CHECK(expr)`                                        |
| `NVVK_FAIL_REPORT(expr)` (log, pass on)    | `NVDX12_FAIL_REPORT(expr)`                                  |
| `NVVK_DBG_SCOPE(cmd)`                      | `NVDX12_DBG_SCOPE(cmd)`                                     |
| `VK_WHOLE_SIZE`                            | `~0ull`                                                     |
| `P010EncodeShaderIO::outputBufferAddress` (uint16 pairs packed in one buffer) | `lumaImageSlot` / `chromaImageSlot` (R16_UNORM and R16G16_UNORM images for the Media Foundation encoder) |
| `kMaxTerrainSamplesPerAxis` 32768, checked against `maxImageDimension2D` | 16384 (`D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION`): larger height maps and LAZ grids are rejected, a larger albedo map falls back to white |
| `nvapp::Application` / `nvapp::IAppElement` | `dxapp::Application` / `dxapp::IAppElement` (on `nvapp::ApplicationBase`) |
| `*_vk.{hpp,cpp}`, `XxxVk`, `VKFOREST_*`    | `*_dx12.{hpp,cpp}`, `XxxDx12`, `DXFOREST_*`                 |

Commands and barriers:

| Vulkan sample                                      | This repository                                   |
|----------------------------------------------------|---------------------------------------------------|
| `memoryBarrier(cmd)` / full `vkCmdPipelineBarrier` | `dx12::cmdMemoryBarrier(cmd)`                     |
| `nvvk::cmdImageMemoryBarrier(cmd, img, newLayout)` | `dx12::cmdImageBarrier(cmd, image, newLayout)` (short form), or `nvdx12::cmdImageMemoryBarrier(cmd, image, params)` (same params as nvvk; tracked source scope unless `srcStageMask` is given) |
| `VK_IMAGE_LAYOUT_GENERAL` as storage image         | `D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS`           |
| `VK_IMAGE_LAYOUT_GENERAL` / `SHADER_READ_ONLY` as sampled image | `D3D12_BARRIER_LAYOUT_SHADER_RESOURCE` |
| transfer src / dst                                 | `D3D12_BARRIER_LAYOUT_COPY_SOURCE` / `COPY_DEST`  |
| `vkCmdDispatchIndirect`                            | `dx12::cmdDispatchIndirect`                       |
| `vkCmdUpdateBuffer`, `vkCmdFillBuffer`             | `dx12::cmdUpdateBuffer`, `dx12::cmdFillBuffer`    |
| `vkCmdCopyImage`, `vkCmdBlitImage`                 | `dx12::cmdCopyImage`, `dx12::cmdBlitImage`        |
| `vkCmdCopyImageToBuffer`, `vkCmdCopyBufferToImage` | `dx12::cmdCopyImageToBuffer`, `dx12::cmdCopyBufferToImage` |
| `nvvk::cmdGenerateMipmaps`                         | `dx12::cmdGenerateMipmaps`                        |
| `vkCmdWriteTimestamp`                              | `dx12::ProfilerGpuTimer` sections                 |
| `vkCmdPushConstants(cmd, layout, stages, 0, size, data)` | `res.cmdPushData(cmd, data, size)` here; `nvdx12::cmdPushConstants(cmd, data, bindPoint)` for root constants (240 bytes) |
| `vkCmdPushDataEXT(cmd, data, size)`                | `res.cmdPushData(cmd, data, size)`                |
| `GL_EXT_buffer_reference` device address           | shader address (section 2)                        |

Partitioned TLAS and cluster vocabulary:

| Vulkan sample                                                   | This repository                                                  |
|-----------------------------------------------------------------|------------------------------------------------------------------|
| `VkPartitionedAccelerationStructureInstancesInputNV`            | `D3D12_RTAS_PARTITIONED_TLAS_INPUTS_DESC`                        |
| `vkGetPartitionedAccelerationStructuresBuildSizesNV`            | `GetRTASOperationPrebuildInfo` (type `PARTITIONED_TLAS`)         |
| `VkBuildPartitionedAccelerationStructureIndirectCommandNV`      | `D3D12_RTAS_PARTITIONED_TLAS_OPERATION` (`Type`, `ArgCount`, `ArgData`) |
| `VkPartitionedAccelerationStructureWriteInstanceDataNV` (104 B) | `D3D12_RTAS_PARTITIONED_TLAS_OPERATION_WRITE_INSTANCE_ARGS` (104 B, `PartitionIndex` at 76) |
| `VK_PARTITIONED_ACCELERATION_STRUCTURE_PARTITION_INDEX_GLOBAL_NV` | `D3D12_RTAS_PARTITIONED_TLAS_PARTITION_INDEX_GLOBAL_PARTITION` |
| `vkCmdBuildPartitionedAccelerationStructuresNV`                 | `ExecuteIndirectRTASOperations` with `D3D12_RTAS_PARTITIONED_TLAS_OPERATION_DATA` |
| `vkGetClusterAccelerationStructureBuildSizesNV`                 | `GetRTASOperationPrebuildInfo` (cluster types)                    |
| `vkCmdBuildClusterAccelerationStructureIndirectNV`              | `ExecuteIndirectRTASOperations` with `D3D12_RTAS_BATCHED_OPERATION_DATA` |
| `VkClusterAccelerationStructureBuildTriangleClusterInfoNV`      | `D3D12_RTAS_OPERATION_BUILD_CLAS_FROM_TRIANGLES_ARGS`             |
| `...BuildTriangleClusterTemplateInfoNV`                         | `D3D12_RTAS_OPERATION_BUILD_CLUSTER_TEMPLATES_FROM_TRIANGLES_ARGS` |
| `...InstantiateClusterInfoNV`                                   | `D3D12_RTAS_OPERATION_INSTANTIATE_CLUSTER_TEMPLATES_ARGS`         |
| `...BuildClustersBottomLevelInfoNV`                             | `D3D12_RTAS_OPERATION_BUILD_BLAS_FROM_CLAS_ARGS`                  |
| op type `COMPUTE_SIZES` / implicit / explicit destinations      | `D3D12_RTAS_OPERATION_MODE_GET_SIZES / IMPLICIT_DESTINATIONS / EXPLICIT_DESTINATIONS` |
| `VK_EXT_opacity_micromap` instance flags                        | `FORCE_OMM_2_STATE` / `DISABLE_OMMS`                              |

Shader vocabulary (GLSL in the Vulkan sample, HLSL here; everything not
listed is provided under its GLSL name by `glsl_compat.h`, section 8):

| GLSL                                             | HLSL                                              |
|--------------------------------------------------|---------------------------------------------------|
| `M * v`, `v * M`, `A * B`, `M[i]`, `M[i][j]`     | `mulMV`, `mulVM`, `mulMM`, `M.c[i]`, `M.c[i][j]`  |
| `SHIO_ARRAY_ELEM(T, ref, d, i)` read / write     | `addrLoad<Elem>(ref, i)` / `addrStore(ref, i, v)` |
| `SHIO_FIELD(T, ref, field).member`               | `addrLoad<Struct>(ref).member`                    |
| `atomicAdd(SHIO_FIELD(...).counter, v)`          | `addrAtomicAdd(ref, COUNTER_OFFSET, v)`           |
| `U8Buffer(addr).d[i]`                            | `addrLoadU8(addr, i)`                             |
| `imageSize`, `textureSize(s, lod)`, `textureQueryLevels` | `HEAP_IMG_SIZE_*`, `HEAP_TEX_SIZE_2D(texSlot, lod)`, `HEAP_TEX_LEVELS_2D(texSlot)` |
| `layout(local_size_x = X, ...)` + `void main()`  | `COMPUTE_ENTRY(main, X, Y, Z)` + `void main_body()` |
| `layout(push_constant) uniform X_ { T pc; };`    | `PUSH_DATA(T, pc);` (`PUSH_CONSTANTS(T, pc);` for root constants, up to 240 bytes) |
| `gl_NumWorkGroups`                               | dispatch size in push data                        |
| `subgroupClusteredAdd(v, 4)`, `subgroupClusteredOr(v, 4)` | `waveClusteredAdd4`, `waveClusteredOr4`  |
| `rayPayloadEXT T p;` + `traceRayEXT(as, flags, mask, sbtOff, sbtStride, miss, o, tmin, d, tmax, 0)` | `T p; TraceRay(as, flags, mask, sbtOff, sbtStride, miss, ray, p)` |
| `rayPayloadInEXT`                                | the payload parameter of the hit / miss entry      |
| `hitAttributeEXT vec2 bary`                      | `BuiltInTriangleIntersectionAttributes attr` parameter |
| `gl_LaunchIDEXT / gl_LaunchSizeEXT`              | `DispatchRaysIndex() / DispatchRaysDimensions()`   |
| `gl_InstanceCustomIndexEXT`, `gl_InstanceID`     | `InstanceID()`, `InstanceIndex()`                  |
| `gl_PrimitiveID`, `gl_GeometryIndexEXT`          | `PrimitiveIndex()`, `GeometryIndex()`              |
| `gl_HitTEXT`, `gl_RayTminEXT`                    | `RayTCurrent()`, `RayTMin()`                       |
| `gl_WorldRayOriginEXT / DirectionEXT`            | `WorldRayOrigin() / WorldRayDirection()`           |
| `gl_ObjectToWorldEXT` (mat4x3)                   | `mat4x3FromObjectToWorld()`                        |
| `gl_HitKindEXT == gl_HitKindFrontFacingTriangleEXT` | `HitKind() == HIT_KIND_TRIANGLE_FRONT_FACE`     |
| `gl_HitTriangleVertexPositionsEXT[i]`            | `TriangleObjectPositions().p0 / .p1 / .p2` under `FOREST_HAS_SM_6_10` |
| `gl_ClusterIDNV_`                                | `ClusterID()` under `FOREST_HAS_SM_6_10`, else `CLUSTER_ID_INVALID` |
| `hitObjectNV` / `hitObjectTraceRayNV` / `reorderThreadNV` / `hitObjectExecuteShaderNV` | `dx::HitObject` / `dx::HitObject::TraceRay` / `dx::MaybeReorderThread` / `HitObject::Invoke` |
| `rayQueryEXT`                                    | `RayQuery<RAY_FLAG_NONE, RAYQUERY_FLAG_ALLOW_OPACITY_MICROMAPS>` |
| `gl_RayFlagsForceOpacityMicromap2StateEXT`       | `RAY_FLAG_FORCE_OMM_2_STATE`                       |
| `clockARB()`                                     | none; the heat-map clock view reports 0            |
| `x.comp.glsl`, `x.rgen.glsl`, `x.rchit.glsl`, `x.rmiss.glsl` | `x.comp.hlsl`, `x.rgen.hlsl`, `x.rchit.hlsl`, `x.rmiss.hlsl` |

## 14. Shader file conventions

- File names carry the stage suffix: `x.comp.hlsl`, `x.rgen.hlsl`,
  `x.rchit.hlsl`, `x.rmiss.hlsl`.
- Compute entry point: `COMPUTE_ENTRY(main, X, Y, Z)` with the group size.
  Profile `cs_6_6`, except `cs_6_9` for `terrain/bake_heightmap_delta.comp.hlsl`,
  whose ray queries trace against opacity micromaps.
- Ray-tracing libraries export fixed names, one library per file: raygen
  files export `RayGen`, miss files `Miss`, the generic closest hit
  `ClosestHit`, the terrain closest hit `ClosestHitTerrain`, the lights
  closest hit `ClosestHitLights`; the minimal pipeline compiles one
  closest-hit file that exports all three. The three pipelines (minimal, aux, beauty)
  are separate state objects, so the same names recur across pipelines.
  Hit groups are named `HitGroup`, `HitGroupTerrain`, `HitGroupLights`.
  Profile `lib_6_9` (`lib_6_10` on a Shader Model 6.10 device).
- Push data: `PUSH_DATA(T, pc);` at file scope, after the includes (the forest
  passes share theirs in `forest_shaderio.h`).
- Shared shader I/O headers keep one struct definition for both languages.
  Use `uint32_t` rather than `bool`. A run of four `uint8_t` members is one
  `uint32_t packedXxx` on the HLSL side with accessors; the C++ side keeps
  its fields and a `static_assert` on `sizeof` guards the layout.
  `float16_t` / `uint16_t` members are fine (the compiler runs with
  `-enable-16bit-types`). Matrices are `mat4` / `mat3` (the compat structs
  have the glm layout).
- Members updated atomically from shaders get a byte-offset constant next to
  the struct, `static const uint32_t NAME_OFFSET = ...;`, mirrored by
  `static_assert(offsetof(...) == ...)` under `__cplusplus`.
- `#include` paths are relative to one of the directories on the HLSL
  include path: `shaders/`, `libs/ommlod/shaders` (`ommlod_omm_utils.hlsli`),
  `libs/ommlod/include` (`ommlod_gpu_types.h`, for the OMM bake kernel) and
  the nvpro_core2 root (`nvdx12/shaders/bindless.h`); cross-module
  includes carry the subfolder (`#include "scene/scene_shaderio.h"`).
- `shaders/glsl_compat.h`, `shaders/shaderio_core.h`,
  `shaders/forest_compat.h`, `shaders/heap_resources.h` and
  `shaders/rtas_shaderio.h` are shared by
  every shader; a helper a single module needs goes into a module-local
  header first and moves into the shared header once a second module uses
  it.
