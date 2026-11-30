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

// Compile-only smoke test of the shared HLSL headers: every compat facility
// a compute shader uses is exercised once so dxc validates the headers.
//   dxc -T cs_6_6 -E main -HV 2021 -enable-16bit-types -I shaders -I nvpro_core2 -DFOREST_HAS_SM_6_10=0 tests/shaders/compat_smoke.comp.hlsl

#include "glsl_compat.h"
#include "shaderio_core.h"
#include "heap_resources.h"
#include "rtas_shaderio.h"

struct SmokeRecord
{
  vec4     value;
  uint32_t counter;
  uint32_t pad[3];
};
static const uint32_t SMOKE_RECORD_COUNTER_OFFSET = 16;

struct SmokePushData
{
  uint64_t records;  // shader address of a SmokeRecord array
  uint64_t tlas;
  mat4     transform;
  uint32_t texSlot;
  uint32_t samplerSlot;
  uint32_t imageSlot;
  uint32_t count;
  uint8_t  flagsByte;
};

PUSH_DATA(SmokePushData, pc);

COMPUTE_ENTRY(main, 256, 1, 1)
{
  uint idx = gl_GlobalInvocationID.x;
  if(idx >= pc.count)
    return;

  SmokeRecord rec = addrLoad<SmokeRecord>(pc.records, idx);
  uint        u32 = SHIO_LOAD(uint32s_in, pc.records, idx);

  vec4 p    = mulMV(pc.transform, rec.value);
  vec3 q    = mulVM(p.xyz, mat3FromMat4(pc.transform));
  mat4 inv  = inverse(pc.transform);
  mat3 inv3 = inverse(mat3FromMat4(inv));
  p += mulMV(inv, vec4(q, 1.0));
  p.xyz += mulMV(inv3, q);
  p.x += mod(p.y, 3.0) + atan(p.z, p.w) + fract(p.x) + mix(p.y, p.z, 0.5) + inversesqrt(abs(p.w) + 1.0);
  p.y += float(bitCount(u32) + findLSB(u32) + findMSB(u32)) + float(bitfieldExtract(u32, 3, 4));
  p.z += uintBitsToFloat(floatBitsToUint(p.z)) + unpackHalf2x16(packHalf2x16(p.xy)).x + unpackUnorm4x8(packUnorm4x8(p)).w;
  p.w += float(any(greaterThan(p.xy, vec2(0.5, 0.5))) || all(lessThan(p.xyz, vec3(2.0, 2.0, 2.0)))
               || any(not(equal(uvec2(u32, u32), uvec2(1u, 1u)))));
  p.x += float(pc.flagsByte & 0xFFu);

  // Wave helpers.
  uint4 ballot = subgroupBallot(p.x > 0.0);
  uint  sum    = subgroupAdd(idx) + subgroupExclusiveAdd(idx) + subgroupBallotBitCount(ballot)
             + subgroupBallotExclusiveBitCount(ballot) + subgroupBallotFindLSB(ballot) + waveClusteredAdd4(idx)
             + waveClusteredOr4(idx) + subgroupShuffleXor(idx, 1u) + subgroupBroadcastFirst(idx);
  if(subgroupElect())
    sum += 1u;

  // Heap textures and images.
  vec4 tex = HEAP_TEX_SAMPLE_2D(pc.texSlot, pc.samplerSlot, p.xy);
  tex += HEAP_TEX_SAMPLE_LOD_2D(pc.texSlot, pc.samplerSlot, p.xy, 1.0);
  tex += HEAP_TEX_FETCH_2D(pc.texSlot, ivec2(idx, 0), 0);
  ivec2 size = HEAP_TEX_SIZE_2D(pc.texSlot, 0) + HEAP_IMG_SIZE_RW(heapStorageImages2D_rgba16f, pc.imageSlot);
  tex += HEAP_IMG_LOAD_RW(heapStorageImages2D_rgba16f, pc.imageSlot, ivec2(idx, 0));
  HEAP_IMG_STORE_RW(heapStorageImages2D_rgba16f, pc.imageSlot, ivec2(idx % uint(size.x), 0), tex);
  HEAP_IMG_STORE_WO(pc.imageSlot, ivec2(0, 0), p);

  // Ray query against a TLAS reached through a shader handle.
  RayDesc ray;
  ray.Origin    = p.xyz;
  ray.Direction = vec3(0, 1, 0);
  ray.TMin      = 0.0;
  ray.TMax      = 1000.0;
  RayQuery<RAY_FLAG_NONE> rq;
  rq.TraceRayInline(ADDR_TLAS(pc.tlas), RAY_FLAG_NONE, 0xFF, ray);
  rq.Proceed();
  float hitT = rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? rq.CommittedRayT() : -1.0;

  // Partitioned TLAS / cluster shader I/O records.
  TlasInstanceDesc inst;
  inst.transform[0]          = 1.0;
  inst.idAndMask             = tlasPackIdAndMask(idx, 0xFFu);
  inst.hitGroupAndFlags      = tlasPackHitGroupAndFlags(0u, TLAS_INSTANCE_FLAG_FORCE_OMM_2_STATE);
  inst.accelerationStructure = pc.tlas;
  PtlasWriteInstance wi;
  wi.partitionIndex = PTLAS_PARTITION_INDEX_GLOBAL;
  ClusterTriangleArgs cta;
  cta.triangleCountAndUniqueVertexCount = pack16x2(64u, 96u);

  // Stores, atomics and typed element addresses.
  rec.value = p + tex
              + vec4(hitT, float(sum), float(inst.idAndMask + wi.partitionIndex + cta.triangleCountAndUniqueVertexCount), 0.0);
  rec.counter = addrAtomicAdd(addrElem(SmokeRecord, pc.records, idx), SMOKE_RECORD_COUNTER_OFFSET, 1u);
  addrStore(pc.records, idx, rec);
  addrStoreAt<uint>(pc.records, SMOKE_RECORD_COUNTER_OFFSET, addrLoadU8(pc.records, idx));
  addrAtomicAddFloat(pc.records, 0u, 1.0);
  addrAtomicMax(pc.records, 4u, idx);
  addrAtomicAdd64(SHIO_ADDR_OFFSET(pc.records, 8), 0u, uint64_t(idx));
  addrAtomicCompSwap64(pc.records, 8u, 0ull, 1ull);
}
