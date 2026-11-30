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

// GPU baking of Opacity Micro-Maps (OMMs) for plant proxy geometry,
// Direct3D 12 (DXIL) twin of `ommlod_omm_bake.slang`.
// For each micro-triangle, casts rays through the proxy surface to determine
// its 2-state opacity (opaque / transparent) by testing against the original
// high-detail geometry via inline ray tracing.
//
// Hand port of ommlod_omm_bake.slang: the two kernels match statement by
// statement except for resource access (shader addresses below instead of
// Ptr<T>).  Change both together; the CPU bake (src/ommlod_omm_bake_cpu.cpp)
// mirrors the same steps.
//
// Compile: dxc -T cs_6_6 -E main -HV 2021 -enable-16bit-types
//          -I libs/ommlod/include -I libs/ommlod/shaders
//
// Dispatch shape (recorded on the host side by ommlod_dx12_recordBake; see
// libs/ommlod/include/ommlod_dx12.h and OMMLOD_BAKE_GROUP_SIZE in
// ommlod_gpu_types.h):
//
//     fragmentSubdivisionLevel = subdivisionLevel - superSampleSubdivisionLevel
//     dispatchX = ceil((1u << (2u * fragmentSubdivisionLevel)) / OMMLOD_BAKE_GROUP_SIZE)
//     dispatchY = ommCount, in chunks of at most 65535
//     dispatchZ = 1
//     [numthreads(OMMLOD_BAKE_GROUP_SIZE, 1, 1)]
//
// Each dispatchY slot maps to one ommlod_GpuOmmBakeParams entry (one OMM
// target).  Each thread within the group handles one fragment, which covers
// 4^superSampleSubdivisionLevel micro-triangles of the OMM; fragments past the
// per-OMM fragmentCount early-out at the top of `main`.  The host-side guard
// `subdivisionLevel >= superSampleSubdivisionLevel` is enforced at
// pre-flight (`ommlod_computeOmmBakeSetup`) AND at record time
// (`recordBake` returns -2) - if it ever fails here, the underflow
// would explode the dispatch.
//
// The shader runs in two passes (`constants.passIndex`):
//   Pass 0: write opacity bits (front side only) and allocate sparse
//           blocks for the lanes that hit non-zero coverage.
//   Pass 1: re-run the same coverage logic, plus AO sampling, then
//           write `ommlod_GpuOmmSparseData` records into the
//           pre-allocated slots.
//
// Resource access.  HLSL has no raw pointers, so every 64-bit address the
// Slang kernel dereferences through `Ptr<T>` is a *shader address*:
//
//     shaderAddress = (uint64(heapSlot) << 32) | byteOffset
//
// where `heapSlot` indexes a raw UAV (RWByteAddressBuffer) in the
// SM 6.6 shader-visible ResourceDescriptorHeap and `byteOffset` is the
// offset inside that buffer.  Address arithmetic moves the byte offset;
// a carry into the high word selects the next heap slot, which is how a
// buffer larger than 4 GiB spans consecutive slots.  The same encoding
// applies to the addresses inside `ommlod_GpuOmmBakeParams`, to
// `constants.paramsBufferAddress` / `constants.sceneAddress`, and to the
// addresses the app's own scene structs carry.  `constants.tlasAddress`
// is `uint64(tlasSrvSlot) << 32`: the heap slot of the bake TLAS SRV.
// An address of 0 means "no buffer" (`materialIndexAddress`).
//
// GPU struct layouts are shared with the host through ommlod_gpu_types.h
// (see it for the language-bridge typedefs).  ByteAddressBuffer
// `Load<T>` / `Store<T>` use the natural C layout, so the structs read
// back byte-identical to what the host wrote.
#include "ommlod_gpu_types.h"
#include "ommlod_omm_utils.hlsli"

// ---------------------------------------------------------------------------
// App-provided GPU scene description (outside the ommlod library surface).
//
// These structs describe the *host* application's scene buffer layout
// rather than the library's own data.  The ommlod core treats them as
// opaque `uint64_t` shader addresses, threaded through
// `ommlod_GpuOmmBakeConstants::sceneAddress`.  An app embedding ommlod
// in a different scene representation can replace these definitions
// without touching the rest of the shader.
// ---------------------------------------------------------------------------

struct VertexPosition
{
  float3 position;
};

struct VertexTexcoordNormal
{
  uint32_t octantNormal;
  uint32_t texCoords;
};

struct Geometry
{
  uint32_t triangleCount;
  uint32_t vertexCount;
  uint32_t numNonOMMVertices;
  uint64_t positions;
  uint64_t texcoordNormals;
  uint64_t triangles;
  uint64_t perTriangleMaterialIndex;
};

struct SceneDesc
{
  uint64_t geometries;
};

// ---------------------------------------------------------------------------
// Bindings
//
// The only root-signature input is the push-data root SRV `t0`, a
// ByteAddressBuffer holding one `ommlod_GpuOmmBakeConstants`.  Every GPU
// resource (scene buffers, OMM params, AND the bake TLAS) is reached through
// the shader addresses carried inside `ommlod_GpuOmmBakeParams` /
// `ommlod_GpuOmmBakeConstants`, so the shader binds no per-buffer descriptor.
// The root signature must allow direct heap indexing
// (CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED).
// ---------------------------------------------------------------------------

ByteAddressBuffer g_constants : register(t0);

static const ommlod_GpuOmmBakeConstants constants = g_constants.Load<ommlod_GpuOmmBakeConstants>(0);

// ---------------------------------------------------------------------------
// Shader-address helpers: the `Ptr<T>` operations of the Slang kernel.
// `index` is an element index (stride sizeof(T)), like `ptr[index]`.
// ---------------------------------------------------------------------------

// The raw UAV the shader address names (its heap slot in the high word).
RWByteAddressBuffer ommlodBuffer(uint64_t addr)
{
  RWByteAddressBuffer buffer = ResourceDescriptorHeap[NonUniformResourceIndex(uint(addr >> 32))];
  return buffer;
}

template <typename T>
T ommlodLoad(uint64_t addr, uint32_t index)
{
  const uint64_t      elementAddr = addr + uint64_t(index) * uint64_t(sizeof(T));
  RWByteAddressBuffer buffer      = ommlodBuffer(elementAddr);
  return buffer.Load<T>(uint(elementAddr));
}

template <typename T>
void ommlodStore(uint64_t addr, uint32_t index, T value)
{
  const uint64_t      elementAddr = addr + uint64_t(index) * uint64_t(sizeof(T));
  RWByteAddressBuffer buffer      = ommlodBuffer(elementAddr);
  buffer.Store<T>(uint(elementAddr), value);
}

uint32_t ommlodAtomicAdd(uint64_t addr, uint32_t index, uint32_t value)
{
  const uint64_t      elementAddr = addr + uint64_t(index) * 4ul;
  RWByteAddressBuffer buffer      = ommlodBuffer(elementAddr);
  uint32_t            original;
  buffer.InterlockedAdd(uint(elementAddr), value, original);
  return original;
}

uint32_t ommlodAtomicOr(uint64_t addr, uint32_t index, uint32_t value)
{
  const uint64_t      elementAddr = addr + uint64_t(index) * 4ul;
  RWByteAddressBuffer buffer      = ommlodBuffer(elementAddr);
  uint32_t            original;
  buffer.InterlockedOr(uint(elementAddr), value, original);
  return original;
}

// The bake TLAS: `constants.tlasAddress` holds its SRV heap slot in the
// high 32 bits.
RaytracingAccelerationStructure ommlodTlas()
{
  RaytracingAccelerationStructure tlas = ResourceDescriptorHeap[uint(constants.tlasAddress >> 32)];
  return tlas;
}

// ---------------------------------------------------------------------------
// Inline helpers: Wang hash, PCG random
// ---------------------------------------------------------------------------

uint32_t wangHash(uint32_t seed)
{
  seed = (seed ^ 61) ^ (seed >> 16);
  seed *= 9;
  seed = seed ^ (seed >> 4);
  seed *= 0x27d4eb2d;
  seed = seed ^ (seed >> 15);
  return seed;
}

uint32_t pcg(inout uint32_t state)
{
  uint32_t prev = state * 747796405u + 2891336453u;
  uint32_t word = ((prev >> ((prev >> 28u) + 4u)) ^ prev) * 277803737u;
  state         = prev;
  return (word >> 22u) ^ word;
}

float rand(inout uint32_t seed)
{
  uint32_t r = pcg(seed);
  return float(r) * (1.0f / float(0xffffffffu));
}

// ---------------------------------------------------------------------------
// Inline helpers: stochastic 1D/2D/4D sampling (hashed PRNG; `base` only
// decorrelates the dimensions).
// ---------------------------------------------------------------------------

float stochastic1D(uint32_t index, uint32_t base)
{
  uint32_t seed = wangHash(index + wangHash(base));
  return rand(seed);
}

float2 stochastic2D(uint32_t index)
{
  return float2(stochastic1D(index, 2), stochastic1D(index, 3));
}

float4 stochastic4D(uint32_t index)
{
  return float4(stochastic1D(index, 2), stochastic1D(index, 3), stochastic1D(index, 5), stochastic1D(index, 7));
}

float3 sampleHemisphere(float2 u)
{
  float phi      = 2.0 * 3.14159265358979323846 * u.x;
  float cosTheta = 1.0 - u.y;
  float sinTheta = sqrt(1.0 - cosTheta * cosTheta);
  return float3(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta);
}

// ---------------------------------------------------------------------------
// Inline helper: computeBasis
// ---------------------------------------------------------------------------

void computeBasis(float3 normal, inout float3 tangent, out float3 bitangent)
{
  bitangent = normalize(cross(normal, tangent));
  tangent   = normalize(cross(bitangent, normal));
}

// ---------------------------------------------------------------------------
// Tuning constants
// ---------------------------------------------------------------------------

// Hemisphere rays per fragment for each of the two AO estimates (imposter and
// reference); the attenuation ratio below is formed from these two counts.
static const int32_t numAoSamples = 32;

// Relative offset that lifts AO ray origins off their surface; scaled by
// 1 + the largest |translation| component of the hit instance so it tracks the
// bake-space coordinate size instead of being a fixed absolute epsilon.
static const float aoOriginOffsetScale = 0.000001f;

// A lane stores a sparse record when at least numSamples / this many of its
// sub-samples were opaque (the threshold then halves until one lane in the
// wave qualifies, see the sparse block allocation below).
static const uint32_t sparseStoreOpacityDivisor = 4;

// Floor on the imposter attenuation used as the denominator of the AO ratio,
// as a fraction of the reference attenuation: bounds the correction factor
// to 1 / 0.1 when the proxy is (almost) fully occluded but the source is not.
static const float minImposterAttenuationFraction = 0.1f;

// ---------------------------------------------------------------------------
// Inline helpers: octant-encoded normal compress / decompress
// ---------------------------------------------------------------------------

static const float kFloatMax = 3.402823466e+38f;

float intToFloatM11(int32_t v, int32_t bitsPerComponent)
{
  int32_t  b    = bitsPerComponent;
  uint32_t shft = uint32_t(24 - b);
  if(v >= 0)
    return asfloat(0x3F800000u | (uint32_t(v) << shft)) - 1.0f;
  else
    return asfloat((0x80000000u | 0x3F800000u) | (uint32_t(-v) << shft)) + 1.0f;
}

uint32_t compressUnitVecBits(float3 nv, int32_t bitsPerComponent)
{
  if((nv.x < kFloatMax) && !isinf(nv.x))
  {
    int32_t  b    = bitsPerComponent;
    uint32_t mask = (b == 32) ? ~0u : ((1u << b) - 1u);
    int32_t  maxQ = int32_t(mask >> 1);
    float    d2   = float(maxQ) / (abs(nv.x) + abs(nv.y) + abs(nv.z));
    int32_t  x    = int32_t(round(nv.x * d2));
    int32_t  y    = int32_t(round(nv.y * d2));

    if(nv.z < 0.0f)
    {
      int32_t maskx = x >> 31;
      int32_t masky = y >> 31;
      int32_t tmp   = maxQ + maskx + masky;
      int32_t tmpx  = x;
      x             = (tmp - (y ^ masky)) ^ maskx;
      y             = (tmp - (tmpx ^ maskx)) ^ masky;
    }

    uint32_t ux     = uint32_t(x + maxQ) & mask;
    uint32_t uy     = uint32_t(y + maxQ) & mask;
    uint32_t packed = (uy << b) | ux;

    uint32_t sentinel = (~0u) >> (32u - 2u * uint32_t(b));
    if(packed == sentinel)
      return sentinel - 1u;
    return packed;
  }
  else
  {
    int32_t b = bitsPerComponent;
    return (~0u) >> (32u - 2u * uint32_t(b));
  }
}

float3 decompressUnitVecBits(uint32_t packed, int32_t bitsPerComponent)
{
  int32_t  b        = bitsPerComponent;
  uint32_t sentinel = (~0u) >> (32u - 2u * uint32_t(b));
  if(packed != sentinel)
  {
    uint32_t msk  = (b == 32) ? ~0u : ((1u << b) - 1u);
    int32_t  maxQ = int32_t(msk >> 1);

    int32_t x = int32_t(packed & msk) - maxQ;
    int32_t y = int32_t((packed >> b) & msk) - maxQ;

    int32_t maskx = x >> 31;
    int32_t masky = y >> 31;
    int32_t tmp0  = maxQ + maskx + masky;
    int32_t ymask = y ^ masky;
    int32_t tmp1  = tmp0 - (x ^ maskx);
    int32_t z     = tmp1 - ymask;

    if(z < 0)
    {
      x = (tmp0 - ymask) ^ maskx;
      y = tmp1 ^ masky;
    }

    float zf = intToFloatM11(z, b);
    return normalize(float3(intToFloatM11(x, b), intToFloatM11(y, b), zf));
  }
  else
  {
    return float3(kFloatMax, kFloatMax, kFloatMax);
  }
}

float3 decompressUnitVec(uint32_t packed)
{
  return decompressUnitVecBits(packed, 16);
}

// ---------------------------------------------------------------------------
// Inline helpers: OmmSparseData encode / decode
//
// The bit layout is defined by the OMMLOD_SPARSE_* constants in
// ommlod_gpu_types.h.  `encodeOmmSparseData` is what the bake writes;
// `decodeOmmSparseData` is not called by this shader and is kept as the
// reference decoder that consumer hit shaders must match (the in-tree
// decoder lives in shaders/scene/scene_shaderio.h).
// ---------------------------------------------------------------------------

ommlod_GpuOmmSparseData encodeOmmSparseData(float2 texCoord, float3 normal, float relativeAo, uint32_t materialOffset)
{
  texCoord    = clamp(texCoord, float2(0.f, 0.f), float2(1.f, 1.f));
  uint32_t n  = compressUnitVecBits(normal, OMMLOD_SPARSE_NORMAL_BITS);
  uint32_t uv = uint32_t(texCoord.x * OMMLOD_SPARSE_UV_MASK) | (uint32_t(texCoord.y * OMMLOD_SPARSE_UV_MASK) << OMMLOD_SPARSE_UV_V_SHIFT);

  uint32_t quantizedAo = uint32_t(clamp(relativeAo / OMMLOD_SPARSE_AO_SCALE, 0.f, 1.f) * OMMLOD_SPARSE_AO_MASK);
  ommlod_GpuOmmSparseData data;
  data.nrmMtrl = n | (materialOffset << OMMLOD_SPARSE_MATERIAL_SHIFT);
  data.uvAo    = uv | (quantizedAo << OMMLOD_SPARSE_AO_SHIFT);
  return data;
}

void decodeOmmSparseData(ommlod_GpuOmmSparseData data, out float2 texCoord, out float3 normal, out float relativeAo, out uint32_t materialOffset)
{
  normal         = decompressUnitVecBits(data.nrmMtrl & OMMLOD_SPARSE_NORMAL_MASK, OMMLOD_SPARSE_NORMAL_BITS);
  texCoord.x     = float(data.uvAo & OMMLOD_SPARSE_UV_MASK) / float(OMMLOD_SPARSE_UV_MASK);
  texCoord.y     = float((data.uvAo >> OMMLOD_SPARSE_UV_V_SHIFT) & OMMLOD_SPARSE_UV_MASK) / float(OMMLOD_SPARSE_UV_MASK);
  relativeAo = float(OMMLOD_SPARSE_AO_SCALE) * float((data.uvAo >> OMMLOD_SPARSE_AO_SHIFT) & OMMLOD_SPARSE_AO_MASK)
               / float(OMMLOD_SPARSE_AO_MASK);
  materialOffset = data.nrmMtrl >> OMMLOD_SPARSE_MATERIAL_SHIFT;
}

// ---------------------------------------------------------------------------
// Inline helpers: matrix utilities
// ---------------------------------------------------------------------------

// HLSL float3x4 row-major: row 0 = (r00,r01,r02,tx), etc.
// Access: m[row][col], e.g. m[0][3] = tx.

float3x3 extractUpper3x3(float3x4 m)
{
  return float3x3(m[0].xyz, m[1].xyz, m[2].xyz);
}

// Cofactor matrix over the determinant, i.e. transpose(inverse(m)).
float3x3 inverseTranspose3x3(float3x3 m)
{
  float3 c0     = cross(m[1], m[2]);
  float3 c1     = cross(m[2], m[0]);
  float3 c2     = cross(m[0], m[1]);
  float  det    = dot(m[0], c0);
  float  invDet = 1.0f / det;
  return float3x3(c0 * invDet, c1 * invDet, c2 * invDet);
}

float3 transformNormal(float3x4 objectToWorld, float3 normal)
{
  float3x3 upper        = extractUpper3x3(objectToWorld);
  float3x3 normalMatrix = inverseTranspose3x3(upper);
  return normalize(mul(normalMatrix, normal));
}

float3 transformPoint(float3x4 m, float3 p)
{
  return mul(m, float4(p, 1.f));
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

// The sparse-sample store below uses WaveActiveBallot / WaveActiveCountBits /
// WaveIsFirstLane, and a sparse block covers 32 fragments: `ballot.x` is the
// whole wave.  [WaveSize(32)] pins the lane count the layout assumes; the
// pipeline creation fails on a device that cannot run 32-wide waves instead
// of producing truncated blocks.
[numthreads(OMMLOD_BAKE_GROUP_SIZE, 1, 1)][WaveSize(32)] void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
  ommlod_GpuOmmBakeParams ommParams = ommlodLoad<ommlod_GpuOmmBakeParams>(constants.paramsBufferAddress, dispatchThreadID.y);

  uint32_t fragmentIndex               = dispatchThreadID.x;
  uint32_t subdivisionLevel            = ommParams.subdivisionLevel;
  uint32_t superSampleSubdivisionLevel = constants.superSampleSubdivisionLevel;
  uint32_t fragmentSubdivisionLevel    = subdivisionLevel - superSampleSubdivisionLevel;

  uint32_t fragmentCount = 1u << (2u * fragmentSubdivisionLevel);
  if(fragmentIndex >= fragmentCount)
    return;

  uint32_t passId = constants.passIndex;

  ommlod_GpuOmmTarget target = ommlodLoad<ommlod_GpuOmmTarget>(ommParams.targetsAddress, ommParams.thisTarget);

  // Pass 0 only fills opacity bits, and only on the front side -
  // back-side opacity bits would just mirror the front and waste
  // both bandwidth and atomic contention on the opacity buffer.
  // The back-side targets still participate in pass 1 (sparse data
  // writes), so they are not removed from the dispatch entirely.
  if(passId == 0 && target.backside != 0)
    return;

  RaytracingAccelerationStructure tlas = ommlodTlas();

  float3 v0 = target.v0;
  float3 v1 = target.v1;
  float3 v2 = target.v2;

  float modelRadius = ommParams.modelRadius;

  float3 planeNormal    = target.n;
  float3 planeTangent   = target.t;
  float3 planeBitangent = target.b;

  const float rayEpsilon = max(0.05f * modelRadius, 1e-3f);
  float3      direction  = -planeNormal;

  int32_t numSamples = int32_t(1u << (2u * superSampleSubdivisionLevel));

  float3   sampleOmmPoint       = float3(0, 0, 0);
  float3   sampleHitPoint       = float3(0, 0, 0);
  int32_t  samplePrimitiveId    = -1;
  int32_t  sampleGeometryId     = -1;
  float3x4 sampleTransform      = (float3x4)0;
  uint32_t sampleMaterialOffset = 0;
  float2   sampleHitBary        = float2(0, 0);
  uint32_t instanceOffset       = 0;
  uint32_t sampleInstanceOffset = 0;

  float3   sampleShadingNormal = float3(0, 0, 0);
  float2   sampleTexCoord      = float2(0, 0);
  uint32_t opaqueMask          = 0;
  uint32_t referenceOcclusion  = 0;
  uint32_t imposterOcclusion   = 0;

  for(uint32_t i = 0; i < uint32_t(numSamples); ++i)
  {
    uint32_t microTriangleIndex = fragmentIndex * uint32_t(numSamples) + i;

    float2 stochasticPoint = stochastic2D(microTriangleIndex);

    float2 bary0, bary1, bary2;
    micro2bary(microTriangleIndex, subdivisionLevel, bary0, bary1, bary2);

    float sqrtU = sqrt(stochasticPoint.x);
    float w1    = 1.0 - sqrtU;
    float w2    = sqrtU * (1.0 - stochasticPoint.y);
    float w3    = sqrtU * stochasticPoint.y;

    float2 bary   = w1 * bary0 + w2 * bary1 + w3 * bary2;
    float3 pos    = (1.f - bary.x - bary.y) * v0 + bary.x * v1 + bary.y * v2;
    float  rayMin = target.distanceRangeMin - rayEpsilon;
    float  rayMax = target.distanceRangeMax + rayEpsilon;
    float3 origin = pos + rayMax * planeNormal;
    float  len    = max(rayMax - rayMin, rayEpsilon);

    RayQuery<RAY_FLAG_NONE> rayQuery;
    RayDesc                 ray;
    ray.Origin    = origin;
    ray.Direction = direction;
    ray.TMin      = 0.f;
    ray.TMax      = len;
    rayQuery.TraceRayInline(tlas, RAY_FLAG_FORCE_NON_OPAQUE, OMMLOD_BAKE_MASK_SOURCE, ray);

    float hitt     = len;
    float coverage = 0;

    while(rayQuery.Proceed())
    {
      if(rayQuery.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
      {
        int32_t primitiveId   = rayQuery.CandidatePrimitiveIndex();
        int32_t geometryIndex = rayQuery.CandidateInstanceID();
        int32_t instanceIndex = rayQuery.CandidateInstanceIndex();

        instanceOffset = ommlodLoad<uint32_t>(ommParams.groupInstanceOffsetsAddress, uint32_t(instanceIndex) - ommParams.firstInstanceIndex);

        SceneDesc scene = ommlodLoad<SceneDesc>(constants.sceneAddress, 0);
        Geometry  g     = ommlodLoad<Geometry>(scene.geometries, uint32_t(geometryIndex));

        uint64_t triOffset = g.triangles;
        uint64_t vtxOffset = g.positions;

        uint32_t grp = ommlodLoad<uint32_t>(ommParams.sourceTriangleGroupAddress, instanceOffset + uint32_t(primitiveId));

        if(ommParams.group == grp)
        {
          // Record nearest hit for AO sampling (pass 1).
          if(opaqueMask == 0)
          {
            if(hitt > rayQuery.CandidateTriangleRayT())
            {
              hitt = rayQuery.CandidateTriangleRayT();

              sampleOmmPoint       = pos;
              samplePrimitiveId    = primitiveId;
              sampleGeometryId     = geometryIndex;
              sampleTransform      = rayQuery.CandidateObjectToWorld3x4();
              sampleHitBary        = rayQuery.CandidateTriangleBarycentrics();
              sampleInstanceOffset = instanceOffset;
              sampleHitPoint       = origin + hitt * direction;
            }
          }

          // Fetch triangle indices and vertex positions.
          uint3 triangleIdx;
          triangleIdx.x = ommlodLoad<uint32_t>(triOffset, uint32_t(primitiveId) * 3 + 0);
          triangleIdx.y = ommlodLoad<uint32_t>(triOffset, uint32_t(primitiveId) * 3 + 1);
          triangleIdx.z = ommlodLoad<uint32_t>(triOffset, uint32_t(primitiveId) * 3 + 2);

          float3 pos0 = ommlodLoad<VertexPosition>(vtxOffset, triangleIdx.x).position;
          float3 pos1 = ommlodLoad<VertexPosition>(vtxOffset, triangleIdx.y).position;
          float3 pos2 = ommlodLoad<VertexPosition>(vtxOffset, triangleIdx.z).position;

          float3x4 transform = rayQuery.CandidateObjectToWorld3x4();

          pos0 = transformPoint(transform, pos0);
          pos1 = transformPoint(transform, pos1);
          pos2 = transformPoint(transform, pos2);

          float3 edge1 = pos1 - pos0;
          float3 edge2 = pos2 - pos0;

          float3 geoNormal = normalize(cross(edge1, edge2));

          // Softmax weighting across projection targets for coverage. The
          // projected-area term below still conserves source area, but the
          // preference comes from a plane-fit error: angular projection loss
          // plus normalized squared distance from the source triangle to each
          // candidate proxy plane. A sharp softmax keeps the best plane
          // dominant unless another plane fits about as well, or the best
          // plane cannot carry all source area by itself.
          const float beta = 24.0f;
          float       projArea[8];
          float       fitCost[8];
          float       weight[8];
          int32_t     targetCount = 0;
          float       bestFitCost = kFloatMax;

          uint32_t micromapGeometry = ommParams.micromapGeometry;
          uint32_t groupOffsetStart = ommlodLoad<uint32_t>(ommParams.perMicromapGeometryGroupOffsetStartAddress, micromapGeometry);

          uint32_t groupStart =
              ommParams.firstTarget + ommlodLoad<uint32_t>(ommParams.perMicromapGeometryGroupOffsetsAddress, groupOffsetStart + grp);

          uint32_t ommTargetsPerPlane = ommParams.targetsPerPlane;
          uint32_t targetPlaneBase = ommParams.thisTarget - ((ommParams.thisTarget - ommParams.firstTarget) % ommTargetsPerPlane);

          uint32_t tt = 0;
          // At most 8 projection targets fit the per-target arrays above.
          for(uint32_t ti = groupStart; ti <= ommParams.lastTarget && targetCount < 8; ti += ommTargetsPerPlane)
          {
            ommlod_GpuOmmTarget projections = ommlodLoad<ommlod_GpuOmmTarget>(ommParams.targetsAddress, ti);
            if(projections.group == grp)
            {
              if(ti == targetPlaneBase)
                tt = uint32_t(targetCount);

              float p = clamp(abs(dot(geoNormal, projections.n)), 0.0f, 1.0f);

              float3 pe0     = projections.v1 - projections.v0;
              float3 pe1     = projections.v2 - projections.v0;
              float3 pe2     = projections.v2 - projections.v1;
              float  scaleSq = max(max(dot(pe0, pe0), dot(pe1, pe1)), dot(pe2, pe2));
              scaleSq        = max(scaleSq, 1e-8f);

              float d0 = dot(pos0, projections.n) - projections.d;
              float d1 = dot(pos1, projections.n) - projections.d;
              float d2 = dot(pos2, projections.n) - projections.d;

              float normalizedDistanceSq = (d0 * d0 + d1 * d1 + d2 * d2) / (3.0f * scaleSq);
              float cost                 = (1.0f - p) + 4.0f * normalizedDistanceSq;

              projArea[targetCount] = p;
              fitCost[targetCount]  = cost;
              bestFitCost           = min(bestFitCost, cost);
              ++targetCount;
            }
            else
            {
              break;
            }
          }

          float ucoverage = 0.0f;
          if(targetCount == 1)
          {
            // With a single projection, a ray hit means the source triangle is
            // represented by this OMM, so coverage is full.
            ucoverage = 1.0f;
          }
          else if(targetCount > 1)
          {
            for(uint32_t wi = 0; wi < uint32_t(targetCount); ++wi)
              weight[wi] = exp(-beta * max(0.0f, fitCost[wi] - bestFitCost));

            // Water-filling for target area conservation across multiple
            // projection planes.  A saturated weight is marked -1 and keeps
            // that value in later iterations.
            float T = 1.0f;
            for(uint32_t itr = 0; itr < uint32_t(targetCount); ++itr)
            {
              float denom = 0.0f;
              for(uint32_t wi = 0; wi < uint32_t(targetCount); ++wi)
              {
                if(weight[wi] != -1.0f)
                  denom += projArea[wi] * weight[wi];
              }

              if(denom <= 0.0f)
                break;

              float k      = T / denom;
              bool  anySat = false;
              for(uint32_t wi = 0; wi < uint32_t(targetCount); ++wi)
              {
                if(weight[wi] == -1.0f)
                  continue;
                float wVal = k * weight[wi];
                if(wVal > 1.0f)
                {
                  wVal = -1.0f;
                  T -= projArea[wi];
                  anySat = true;
                }
                weight[wi] = wVal;
              }
              if(!anySat)
                break;
            }

            ucoverage = abs(weight[tt]);
          }

          coverage += ucoverage;

          if(coverage >= 1.f)
            rayQuery.CommitNonOpaqueTriangleHit();
        }
      }
    }

    // Dithering to reduce area due to multiple projections of the same triangle.
    if(coverage >= 1.0f || stochastic1D(microTriangleIndex, 11) < coverage)
      opaqueMask |= (1u << i);
  }

  // -----------------------------------------------------------------------
  // Pass 1: sample AO once alpha data is available for all OMM targets.
  // -----------------------------------------------------------------------

  // A hit exactly at TMax adds coverage without recording a sample geometry.
  if(passId == 1 && opaqueMask != 0 && sampleGeometryId >= 0)
  {
    SceneDesc scene = ommlodLoad<SceneDesc>(constants.sceneAddress, 0);
    Geometry  g     = ommlodLoad<Geometry>(scene.geometries, uint32_t(sampleGeometryId));

    uint64_t triOffset    = g.triangles;
    uint64_t vtxOffset    = g.positions;
    uint64_t matIdxOffset = ommParams.materialIndexAddress;
    uint64_t texNrmOffset = g.texcoordNormals;

    uint3 triangleIdx;
    triangleIdx.x = ommlodLoad<uint32_t>(triOffset, uint32_t(samplePrimitiveId) * 3 + 0);
    triangleIdx.y = ommlodLoad<uint32_t>(triOffset, uint32_t(samplePrimitiveId) * 3 + 1);
    triangleIdx.z = ommlodLoad<uint32_t>(triOffset, uint32_t(samplePrimitiveId) * 3 + 2);

    sampleMaterialOffset = 0;
    if(matIdxOffset != 0)
    {
      sampleMaterialOffset =
          ommlodLoad<uint32_t>(matIdxOffset, sampleInstanceOffset + uint32_t(samplePrimitiveId)) - ommParams.baseMaterialIndex;
    }

    float3 p0 = ommlodLoad<VertexPosition>(vtxOffset, triangleIdx.x).position;
    float3 p1 = ommlodLoad<VertexPosition>(vtxOffset, triangleIdx.y).position;
    float3 p2 = ommlodLoad<VertexPosition>(vtxOffset, triangleIdx.z).position;

    VertexTexcoordNormal a0 = ommlodLoad<VertexTexcoordNormal>(texNrmOffset, triangleIdx.x);
    VertexTexcoordNormal a1 = ommlodLoad<VertexTexcoordNormal>(texNrmOffset, triangleIdx.y);
    VertexTexcoordNormal a2 = ommlodLoad<VertexTexcoordNormal>(texNrmOffset, triangleIdx.z);

    float2 texCoord0 = float2(f16tof32(a0.texCoords), f16tof32(a0.texCoords >> 16));
    float2 texCoord1 = float2(f16tof32(a1.texCoords), f16tof32(a1.texCoords >> 16));
    float2 texCoord2 = float2(f16tof32(a2.texCoords), f16tof32(a2.texCoords >> 16));

    float2 texCoord = (1 - sampleHitBary.x - sampleHitBary.y) * texCoord0 + sampleHitBary.x * texCoord1 + sampleHitBary.y * texCoord2;

    p0 = transformPoint(sampleTransform, p0);
    p1 = transformPoint(sampleTransform, p1);
    p2 = transformPoint(sampleTransform, p2);

    const float wldErr =
        aoOriginOffsetScale * (max(max(abs(sampleTransform[0][3]), abs(sampleTransform[1][3])), abs(sampleTransform[2][3])) + 1.f);

    float3 edge1 = p1 - p0;
    float3 edge2 = p2 - p0;

    float2 deltaUV1 = texCoord1 - texCoord0;
    float2 deltaUV2 = texCoord2 - texCoord0;

    float3 geoNormal = normalize(cross(edge1, edge2));

    // A zero-area UV triangle has no UV tangent; fall back to any tangent
    // orthogonal to the normal so the AO basis stays finite.
    float  uvDet     = deltaUV1.x * deltaUV2.y - deltaUV2.x * deltaUV1.y;
    float3 uvTangent = deltaUV2.y * edge1 - deltaUV1.y * edge2;
    float3 geoTangent;
    if(abs(uvDet) > 1e-20f && dot(uvTangent, uvTangent) > 1e-20f)
      geoTangent = normalize(uvTangent) * (uvDet < 0.f ? -1.f : 1.f);
    else
      geoTangent = normalize(cross(geoNormal, abs(geoNormal.x) < 0.9f ? float3(1, 0, 0) : float3(0, 1, 0)));

    float3 nrm0 = decompressUnitVec(a0.octantNormal);
    float3 nrm1 = decompressUnitVec(a1.octantNormal);
    float3 nrm2 = decompressUnitVec(a2.octantNormal);
    float3 nrm  = (1 - sampleHitBary.x - sampleHitBary.y) * nrm0 + sampleHitBary.x * nrm1 + sampleHitBary.y * nrm2;
    nrm         = transformNormal(sampleTransform, nrm);

    if(dot(planeNormal, nrm) < 0)
      nrm = -nrm;

    // Project into the target frame. (planeTangent, planeBitangent, planeNormal)
    // is the proxy triangle's edge frame, which the renderer rebuilds from the
    // triangle's vertices -- read the ommlod_GpuOmmTarget comment in
    // ommlod_gpu_types.h before changing what the host puts in target.t/.b.
    float3 shadingNormal = normalize(float3(dot(nrm, planeTangent), dot(nrm, planeBitangent), dot(nrm, planeNormal)));

    if(dot(geoNormal, direction) > 0)
    {
      geoNormal  = -geoNormal;
      geoTangent = -geoTangent;
    }

    float3 geoBitangent;
    computeBasis(geoNormal, geoTangent, geoBitangent);

    sampleShadingNormal = shadingNormal;
    sampleTexCoord      = texCoord;

    // AO sampling: imposter and reference rays.
    for(int32_t j = 0; j < numAoSamples; ++j)
    {
      float4 stochasticPt   = stochastic4D(uint32_t(j) + fragmentIndex * uint32_t(numAoSamples));
      float3 hemisphereSamp = sampleHemisphere(float2(stochasticPt.z, stochasticPt.w));

      // --- Imposter AO ray ---
      float3 impAOOrigin = sampleOmmPoint;
      float3 impAODirection =
          normalize(hemisphereSamp.x * geoTangent + hemisphereSamp.y * geoBitangent + hemisphereSamp.z * geoNormal);
      if(dot(impAODirection, planeNormal) >= 0)
        impAOOrigin += wldErr * planeNormal;
      else
        impAOOrigin -= wldErr * planeNormal;

      {
        RayQuery<RAY_FLAG_NONE> imposterQuery;
        RayDesc                 impRay;
        impRay.Origin    = impAOOrigin;
        impRay.Direction = impAODirection;
        impRay.TMin      = 0.f;
        impRay.TMax      = 2 * modelRadius;
        imposterQuery.TraceRayInline(tlas, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, OMMLOD_BAKE_MASK_TARGET, impRay);

        while(imposterQuery.Proceed())
          imposterQuery.CommitNonOpaqueTriangleHit();

        if(imposterQuery.CommittedStatus() != COMMITTED_NOTHING)
          imposterOcclusion += 1;
      }

      // --- Reference AO ray ---
      float3 refAOOrigin = sampleHitPoint + wldErr * geoNormal;
      float3 refAODirection =
          normalize(hemisphereSamp.x * geoTangent + hemisphereSamp.y * geoBitangent + hemisphereSamp.z * geoNormal);

      {
        RayQuery<RAY_FLAG_NONE> occlusionQuery;
        RayDesc                 occRay;
        occRay.Origin    = refAOOrigin;
        occRay.Direction = refAODirection;
        occRay.TMin      = 0.f;
        occRay.TMax      = 2 * modelRadius;
        occlusionQuery.TraceRayInline(tlas, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, OMMLOD_BAKE_MASK_SOURCE, occRay);

        while(occlusionQuery.Proceed())
          occlusionQuery.CommitNonOpaqueTriangleHit();

        if(occlusionQuery.CommittedStatus() != COMMITTED_NOTHING)
          referenceOcclusion += 1;
      }
    }
  }
  // -----------------------------------------------------------------------
  // Sparse block allocation and data output
  // -----------------------------------------------------------------------

  uint32_t opaqueSubSampleCount = countbits(opaqueMask);

  bool  storeSparseSample = opaqueSubSampleCount > 0;
  uint4 ballot            = WaveActiveBallot(storeSparseSample);

  if(WaveActiveCountBits(storeSparseSample) > 0)
  {
    // Lower the store threshold until some lane qualifies, so every wave with
    // an opaque fragment stores at least one record; lookUpOmmSparseData
    // borrows neighboring records within the 32-fragment block.
    uint32_t threshold = max(1u, uint32_t(numSamples) / sparseStoreOpacityDivisor);
    storeSparseSample  = opaqueSubSampleCount >= threshold;
    ballot             = WaveActiveBallot(storeSparseSample);
    while(WaveActiveCountBits(storeSparseSample) == 0)
    {
      threshold /= 2;
      storeSparseSample = opaqueSubSampleCount >= threshold;
      ballot            = WaveActiveBallot(storeSparseSample);
    }
  }

  uint32_t blockIndex = fragmentIndex / 32;

  if(passId == 1)
  {
    // --- Pass 1: write sparse data (texcoords, normals, AO). ---
    uint32_t                 mask  = (1u << (fragmentIndex & 31u));
    ommlod_GpuOmmSparseBlock block = ommlodLoad<ommlod_GpuOmmSparseBlock>(ommParams.sparseBlockBufferAddress, blockIndex);

    if((block.bitmask & mask) != 0)
    {
      float ao = 1.f;
      if(storeSparseSample)
      {
        float referenceAttenuation = 1.f - float(referenceOcclusion) / float(numAoSamples);
        float imposterAttenuation  = 1.f - float(imposterOcclusion) / float(numAoSamples);

        // The 1e-6 floor keeps a fully occluded sample (both estimates 0) at 0 instead of 0/0.
        float attenuation =
            referenceAttenuation / max(max(minImposterAttenuationFraction * referenceAttenuation, imposterAttenuation), 1e-6f);

        ao                  = attenuation;
        sampleTexCoord      = float2(frac(sampleTexCoord.x), frac(sampleTexCoord.y));
        sampleShadingNormal = normalize(sampleShadingNormal);
      }
      else
      {
        sampleShadingNormal = float3(0, 0, 1);
        sampleTexCoord      = float2(0, 0);
      }

      ommlod_GpuOmmSparseData data = encodeOmmSparseData(sampleTexCoord, sampleShadingNormal, ao, sampleMaterialOffset);

      uint32_t dataIndex = block.baseIndex + countbits(block.bitmask & (mask - 1));
      dataIndex *= 2;
      if(target.backside != 0)
        dataIndex += 1;

      ommlodStore<ommlod_GpuOmmSparseData>(ommParams.sparseDataBufferAddress, dataIndex, data);
    }
  }
  else
  {
    // --- Pass 0: allocate sparse blocks. ---
    uint32_t subgroupMask = ballot.x;
    uint32_t totalActive  = WaveActiveCountBits(storeSparseSample);

    if(WaveIsFirstLane())
    {
      uint32_t baseIndex = ommlodAtomicAdd(ommParams.sparseDataAllocatorAddress, 0, totalActive);

      ommlod_GpuOmmSparseBlock block;
      block.bitmask   = subgroupMask;
      block.baseIndex = baseIndex;
      ommlodStore<ommlod_GpuOmmSparseBlock>(ommParams.sparseBlockBufferAddress, blockIndex, block);
    }

    // Opacity bits, one per micro-triangle, at this OMM's opacity data address.
    if(opaqueSubSampleCount > 0)
    {
      uint32_t baseMicroTriangleIndex = fragmentIndex * uint32_t(numSamples);
      uint32_t wordIndex              = baseMicroTriangleIndex / 32;
      uint32_t bitIndex               = baseMicroTriangleIndex % 32;

      ommlodAtomicOr(ommParams.opacityDataAddress, wordIndex, opaqueMask << bitIndex);
    }
  }
}
