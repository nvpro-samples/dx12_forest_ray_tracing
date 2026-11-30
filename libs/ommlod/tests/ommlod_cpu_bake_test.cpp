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

// CPU bake tests with a brute-force tracer.  They check what holds without a
// GPU: opacity against the analytic coverage of a flat source, at S = 0 and
// S = 2; the sparse block and record layout; serial and parallel runs, and
// hits reported in either order, giving identical bytes; non-finite inputs;
// and the error codes.  They do not compare against the GPU kernel's output,
// which differs by floating-point rounding.

#include <ommlod_cpu_bake.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace {

int g_cpuBakeFailures = 0;

void check(bool ok, const char* what)
{
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
  if(!ok)
    g_cpuBakeFailures++;
}

// Two triangle soups traced by brute force, both faces, every hit reported.
struct BruteForceTracer
{
  const float*    sourcePositions;
  const uint32_t* sourceIndices;
  size_t          sourceTriangles;
  const float*    proxyPositions;
  const uint32_t* proxyIndices;
  size_t          proxyTriangles;
};

bool intersect(const float* o, const float* d, const float* p0, const float* p1, const float* p2, float& t, float& u, float& v)
{
  const float e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
  const float e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
  const float p[3]  = {d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]};
  const float det   = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
  if(std::abs(det) < 1e-12f)
    return false;
  const float inv  = 1.f / det;
  const float s[3] = {o[0] - p0[0], o[1] - p0[1], o[2] - p0[2]};
  u                = (s[0] * p[0] + s[1] * p[1] + s[2] * p[2]) * inv;
  const float q[3] = {s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]};
  v                = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * inv;
  t                = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv;
  return u >= 0.f && v >= 0.f && u + v <= 1.f;
}

void traceAll(const BruteForceTracer& tracer,
              const float*            origin,
              const float*            dir,
              float                   tMin,
              float                   tMax,
              uint32_t                mask,
              ommlod_CpuEmitHitFn     emit,
              void*                   emitUser,
              bool*                   any)
{
  const bool      source    = mask == OMMLOD_BAKE_MASK_SOURCE;
  const float*    positions = source ? tracer.sourcePositions : tracer.proxyPositions;
  const uint32_t* indices   = source ? tracer.sourceIndices : tracer.proxyIndices;
  const size_t    count     = source ? tracer.sourceTriangles : tracer.proxyTriangles;
  for(size_t i = 0; i < count; ++i)
  {
    float t, u, v;
    if(!intersect(origin, dir, &positions[indices[i * 3] * 3], &positions[indices[i * 3 + 1] * 3],
                  &positions[indices[i * 3 + 2] * 3], t, u, v)
       || t < tMin || t > tMax)
      continue;
    if(any)
    {
      *any = true;
      return;
    }
    const ommlod_CpuRayHit hit = {uint32_t(i), t, u, v};
    emit(emitUser, &hit);
  }
}

void enumerateHits(void* user, const float origin[3], const float dir[3], float tMin, float tMax, uint32_t mask, ommlod_CpuEmitHitFn emit, void* emitUser)
{
  traceAll(*static_cast<const BruteForceTracer*>(user), origin, dir, tMin, tMax, mask, emit, emitUser, nullptr);
}

// The same hits as enumerateHits, reported last to first.
void enumerateHitsReversed(void* user, const float origin[3], const float dir[3], float tMin, float tMax, uint32_t mask, ommlod_CpuEmitHitFn emit, void* emitUser)
{
  std::vector<ommlod_CpuRayHit> hits;
  const ommlod_CpuEmitHitFn     collect = [](void* sink, const ommlod_CpuRayHit* hit) {
    static_cast<std::vector<ommlod_CpuRayHit>*>(sink)->push_back(*hit);
  };
  traceAll(*static_cast<const BruteForceTracer*>(user), origin, dir, tMin, tMax, mask, collect, &hits, nullptr);
  for(size_t i = hits.size(); i > 0; --i)
    emit(emitUser, &hits[i - 1]);
}

int anyHit(void* user, const float origin[3], const float dir[3], float tMin, float tMax, uint32_t mask)
{
  bool any = false;
  traceAll(*static_cast<const BruteForceTracer*>(user), origin, dir, tMin, tMax, mask, nullptr, nullptr, &any);
  return any ? 1 : 0;
}

uint32_t popcount(uint32_t x)
{
  uint32_t count = 0;
  for(; x; x &= x - 1)
    count++;
  return count;
}

// Executor running the bodies on a few threads, interleaved.
void threadedFor(void*, size_t count, ommlod_CpuOmmBakeBodyFn body, void* bodyUser)
{
  std::vector<std::thread> threads;
  for(size_t t = 0; t < 3; ++t)
    threads.emplace_back([=]() {
      for(size_t i = t; i < count; i += 3)
        body(bodyUser, i);
    });
  for(std::thread& thread : threads)
    thread.join();
}

// ommlod_omm_utils.slang's micro2bary, for the test's own geometry checks.
void microTriangleCentroid(uint32_t index, uint32_t level, float& bu, float& bv)
{
  if(level == 0)
  {
    bu = bv = 1.f / 3.f;
    return;
  }
  auto evenBits = [](uint32_t x) {
    x &= 0x55555555u;
    x = (x | (x >> 1)) & 0x33333333u;
    x = (x | (x >> 2)) & 0x0f0f0f0fu;
    x = (x | (x >> 4)) & 0x00ff00ffu;
    x = (x | (x >> 8)) & 0x0000ffffu;
    return x;
  };
  auto prefixEor = [](uint32_t x) {
    x ^= x >> 1;
    x ^= x >> 2;
    x ^= x >> 4;
    x ^= x >> 8;
    return x;
  };
  const uint32_t b0 = evenBits(index), b1 = evenBits(index >> 1);
  const uint32_t fx = prefixEor(b0), fy = prefixEor(b0 & ~b1), t = fy ^ b1;
  const uint32_t mask = (1u << level) - 1u;
  const uint32_t iu   = ((fx & ~t) | (b0 & ~t) | (~b0 & ~fx & t)) & mask;
  const uint32_t iv   = (fy ^ b0) & mask;
  const uint32_t iw   = ((~fx & ~t) | (b0 & ~t) | (~b0 & fx & t)) & mask;
  const uint32_t yf   = (iu & 1u) ^ (iv & 1u) ^ (iw & 1u) ^ 1u;
  const uint64_t lit  = 0x8888888888888888ull ^ 0xf000f000f000f000ull ^ 0xffff000000000000ull;
  const uint32_t xf   = (uint32_t(lit >> (index & 63u)) & 1u) ^ (uint32_t(lit >> ((index >> 6) & 63u)) & 1u);
  const float    s    = std::ldexp(1.f, -int32_t(level));
  const float    u = float(iu) * s, v = float(iv) * s;
  bu = (3.f * u + (float(xf) + float(1u - xf) + float(yf)) * s) / 3.f;
  bv = (3.f * v + (float(yf) + float(yf) + float(1u - yf)) * s) / 3.f;
}

// A flat 4 x 2 rectangle at z = 0 (material 5, normals +z, UVs over [0,1]),
// baked into the three cards of one OBB leaf.  The crossed variant adds a
// coincident copy of the rectangle with other UVs (every coverage ray then
// hits two triangles at the same distance) and the rectangle tilted by 30
// degrees about x, so the rays also sum different coverage values.
struct FlatScene
{
  float                     positions[24]    = {-2, -1, 0, 2, -1, 0, 2, 1, 0, -2, 1, 0,  //
                                                -2, -1, 0, 2, -1, 0, 2, 1, 0, -2, 1, 0};
  float                     allPositions[36] = {};  // positions, then the tilted rectangle
  uint32_t                  normals[12]      = {};
  float                     texCoords[24]    = {0,     0,     1,     0,     1, 1, 0, 1, 0.25f, 0.5f, 0.75f, 0.5f,
                                                0.75f, 0.25f, 0.25f, 0.25f, 0, 0, 1, 0, 1,     1,    0,     1};
  uint32_t                  indices[18]      = {0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7, 8, 9, 10, 8, 10, 11};
  uint32_t                  materialIds[6]   = {5, 5, 5, 5, 5, 5};
  ommlod_MeshDesc           mesh             = {};
  ommlod_OmmSourceEntry     source           = {};
  ommlod_OmmResult          omm              = {};
  ommlod_CpuSourceGeometry* geometry         = nullptr;
  BruteForceTracer          tracer           = {};

  bool create(uint32_t superSample, bool crossed = false)
  {
    // Octant encoding of +z (ommlod's 16-bit packing: x and y at the midpoint).
    for(uint32_t& n : normals)
      n = (32767u << 16) | 32767u;
    std::memcpy(allPositions, positions, sizeof(positions));
    for(int v = 0; v < 4; ++v)
    {
      allPositions[24 + v * 3 + 0] = positions[v * 3 + 0];
      allPositions[24 + v * 3 + 1] = positions[v * 3 + 1] * 0.8660254f;
      allPositions[24 + v * 3 + 2] = positions[v * 3 + 1] * 0.5f;
    }
    mesh.vertexPositions       = allPositions;
    mesh.vertexCount           = crossed ? 12 : 4;
    mesh.vertexPositionsStride = 12;
    mesh.vertexNormals         = normals;
    mesh.vertexNormalsStride   = 4;
    mesh.vertexTexCoords       = texCoords;
    mesh.vertexTexCoordsStride = 8;
    mesh.indices               = indices;
    mesh.triangleCount         = crossed ? 6 : 2;
    mesh.materialIds           = materialIds;

    ommlod_OmmOptions options           = ommlod_getDefaultOmmOptions();
    options.flags                       = ommlod_OmmFlagTriangle;
    options.targetError                 = 0.4f;
    options.targetOmmSubdivisionLevel   = 3.f;
    options.superSampleSubdivisionLevel = superSample;
    if(ommlod_createOmmProxies(&omm, &mesh, 1, &source, 1, &options) != 0 || omm.ommCount == 0 || (!crossed && omm.ommCount != 3))
      return false;
    geometry = ommlod_createCpuSourceGeometry(&mesh, 1, &source, 1);
    if(!geometry)
      return false;
    tracer.sourcePositions = ommlod_getCpuSourcePositions(geometry, nullptr);
    tracer.sourceIndices   = ommlod_getCpuSourceIndices(geometry, &tracer.sourceTriangles);
    tracer.proxyPositions  = omm.vertexPositions;
    tracer.proxyIndices    = omm.indices;
    tracer.proxyTriangles  = omm.triangleCount;
    return true;
  }

  ~FlatScene()
  {
    ommlod_destroyCpuSourceGeometry(geometry);
    ommlod_destroyOmmResult(&omm);
  }
};

bool sameBake(const ommlod_CpuOmmBakeResult& a, const ommlod_CpuOmmBakeResult& b)
{
  return a.opacityByteCount == b.opacityByteCount && a.sparseBlockCount == b.sparseBlockCount
         && a.sparseDataCount == b.sparseDataCount && std::memcmp(a.opacity, b.opacity, a.opacityByteCount) == 0
         && std::memcmp(a.sparseBlocks, b.sparseBlocks, a.sparseBlockCount * sizeof(ommlod_GpuOmmSparseBlock)) == 0
         && (a.sparseDataCount == 0
             || std::memcmp(a.sparseData, b.sparseData, a.sparseDataCount * sizeof(ommlod_GpuOmmSparseData)) == 0);
}

void testFlatSource(uint32_t superSample)
{
  std::printf("-- CPU bake of a flat rectangle, S = %u\n", superSample);

  FlatScene scene;
  check(scene.create(superSample), "the scene builds");
  if(!scene.geometry)
    return;

  ommlod_CpuTracer tracer = {&scene.tracer, &enumerateHits, &anyHit};

  ommlod_CpuOmmBakeParams params = {};
  params.frontAndBack            = 1;
  params.numAoSamples            = 8;

  ommlod_CpuOmmBakeResult serial = {};
  check(ommlod_bakeOmmCpu(&scene.omm, scene.geometry, &tracer, &params, &serial) == 0 && serial.ommCount == 3, "the bake succeeds");
  if(serial.ommCount != 3)
    return;

  // The card in the source's plane is opaque over the rectangle and clear
  // around it; micro-triangles within one micro edge of the border are skipped.
  bool   coverageMatches = true;
  bool   otherCardsClear = true;
  size_t opaqueInside    = 0;
  for(size_t i = 0; i < 3; ++i)
  {
    const ommlod_OmmDesc& desc    = scene.omm.ommDescs[i];
    const uint32_t*       tri     = &scene.omm.indices[desc.geometryTriangleIndex * 3];
    const float*          p0      = &scene.omm.vertexPositions[tri[0] * 3];
    const float*          p1      = &scene.omm.vertexPositions[tri[1] * 3];
    const float*          p2      = &scene.omm.vertexPositions[tri[2] * 3];
    const bool            inPlane = std::abs(p0[2]) < 1e-4f && std::abs(p1[2]) < 1e-4f && std::abs(p2[2]) < 1e-4f;
    const uint32_t        level   = desc.micromapSubdivisionLevel;
    const float           edge =
        std::sqrt((p1[0] - p0[0]) * (p1[0] - p0[0]) + (p1[1] - p0[1]) * (p1[1] - p0[1])) * std::ldexp(1.f, -int32_t(level));
    const uint8_t* bits = serial.opacity + serial.ommOpacityOffset[i];
    check(serial.ommOpacityBits[i] == (size_t(1) << (2 * level)), "opacity holds one bit per micro-triangle");
    for(uint32_t m = 0; m < (1u << (2 * level)); ++m)
    {
      const bool opaque = (bits[m / 8] >> (m % 8)) & 1u;
      if(!inPlane)
      {
        otherCardsClear = otherCardsClear && !opaque;
        continue;
      }
      float bu, bv;
      microTriangleCentroid(m, level, bu, bv);
      const float x      = (1.f - bu - bv) * p0[0] + bu * p1[0] + bv * p2[0];
      const float y      = (1.f - bu - bv) * p0[1] + bu * p1[1] + bv * p2[1];
      const float inside = std::min(2.f - std::abs(x), 1.f - std::abs(y));
      if(inside > edge)
      {
        coverageMatches = coverageMatches && opaque;
        opaqueInside++;
      }
      else if(inside < -edge)
        coverageMatches = coverageMatches && !opaque;
    }
  }
  check(opaqueInside > 0 && coverageMatches, "the in-plane card is opaque exactly over the source");
  check(otherCardsClear, "the perpendicular cards stay clear");

  // Each block's records are packed after its baseIndex, two slots each.
  bool layout = true, recordsDecode = true;
  for(size_t i = 0; i < 3; ++i)
  {
    const uint32_t fragmentCount = 1u << (2 * scene.omm.ommDescs[i].subdivisionLevel);
    layout                       = layout && serial.ommSparseBlockCount[i] == (fragmentCount + 31) / 32;
    uint32_t expectedBase        = 0;
    for(size_t b = 0; b < serial.ommSparseBlockCount[i]; ++b)
    {
      const ommlod_GpuOmmSparseBlock& block = serial.sparseBlocks[serial.ommSparseBlockOffset[i] + b];
      layout                                = layout && block.baseIndex == expectedBase;
      expectedBase += popcount(block.bitmask);
    }
    layout = layout && serial.ommSparseDataCount[i] == size_t(expectedBase) * 2;
    for(size_t r = 0; r < serial.ommSparseDataCount[i]; ++r)
    {
      // Material offset 0 (desc base 5, source 5) and a normal along the
      // target normal: the 14-bit octant code of (0, 0, 1) is the midpoint.
      const ommlod_GpuOmmSparseData& data = serial.sparseData[serial.ommSparseDataOffset[i] + r];
      recordsDecode                       = recordsDecode && (data.nrmMtrl >> OMMLOD_SPARSE_MATERIAL_SHIFT) == 0;
      const uint32_t nx = data.nrmMtrl & 0x3FFFu, ny = (data.nrmMtrl >> 14) & 0x3FFFu;
      recordsDecode = recordsDecode && nx >= 8190 && nx <= 8192 && ny >= 8190 && ny <= 8192;
    }
  }
  check(layout, "sparse blocks pack two record slots per marked fragment");
  check(recordsDecode, "records carry the flat source's normal and material offset 0");

  // A parallel run gives the same bytes.
  ommlod_CpuOmmBakeResult parallel = {};
  params.parallelFor               = &threadedFor;
  check(ommlod_bakeOmmCpu(&scene.omm, scene.geometry, &tracer, &params, &parallel) == 0 && sameBake(serial, parallel),
        "a parallel run is identical to the serial one");
  ommlod_destroyCpuOmmBakeResult(&parallel);
  ommlod_destroyCpuOmmBakeResult(&serial);
}

void testCpuBakeErrors()
{
  std::printf("-- CPU bake error codes\n");

  FlatScene scene;
  check(scene.create(2), "the scene builds");
  if(!scene.geometry)
    return;
  ommlod_CpuTracer        tracer = {&scene.tracer, &enumerateHits, &anyHit};
  ommlod_CpuOmmBakeResult result = {};

  check(ommlod_bakeOmmCpu(nullptr, scene.geometry, &tracer, nullptr, &result) == -1, "NULL result input returns -1");
  ommlod_CpuTracer noOccluded = {&scene.tracer, &enumerateHits, nullptr};
  check(ommlod_bakeOmmCpu(&scene.omm, scene.geometry, &noOccluded, nullptr, &result) == -1, "an incomplete tracer returns -1");

  ommlod_OmmDesc   descs[3];
  ommlod_OmmResult edited = scene.omm;
  edited.ommDescs         = descs;
  auto run                = [&](uint32_t fragment, uint32_t micromap) {
    std::memcpy(descs, scene.omm.ommDescs, sizeof(descs));
    descs[1].subdivisionLevel         = fragment;
    descs[1].micromapSubdivisionLevel = micromap;
    const int32_t ret                 = ommlod_bakeOmmCpu(&edited, scene.geometry, &tracer, nullptr, &result);
    ommlod_destroyCpuOmmBakeResult(&result);
    return ret;
  };
  check(run(3, 2) == -2, "a micromap level below the fragment level returns -2");
  check(run(11, 13) == -3, "a micromap level above the maximum returns -3");
  check(run(1, 4) == -4, "a super-sample level above the maximum returns -4");
  check(run(1, 1) == 0, "a level pair with S = 0 bakes");

  std::memcpy(descs, scene.omm.ommDescs, sizeof(descs));
  descs[0].groupIndex = 1;
  check(ommlod_bakeOmmCpu(&edited, scene.geometry, &tracer, nullptr, &result) == -1, "a decreasing groupIndex returns -1");
  check(result.opacity == nullptr && result.ommCount == 0, "a failed bake leaves the result zeroed");
  check(ommlod_createCpuSourceGeometry(&scene.mesh, 1, &scene.source, 0) == nullptr, "createCpuSourceGeometry rejects no sources");

  // Records store the material as a 4-bit offset from the card's base.
  std::vector<uint32_t> materials(scene.omm.perSourceTriangleMaterial,
                                  scene.omm.perSourceTriangleMaterial + scene.omm.sourceTriangleCount);
  edited                           = scene.omm;
  edited.perSourceTriangleMaterial = materials.data();
  const uint32_t base              = scene.omm.ommDescs[0].baseMaterialIndex;
  auto           runMaterial       = [&](uint32_t material) {
    materials[1]      = material;
    const int32_t ret = ommlod_bakeOmmCpu(&edited, scene.geometry, &tracer, nullptr, &result);
    ommlod_destroyCpuOmmBakeResult(&result);
    return ret;
  };
  check(runMaterial(base + 15) == 0, "a material offset of 15 bakes");
  check(runMaterial(base + 16) == -1, "a material offset of 16 returns -1");
  check(runMaterial(base - 1) == -1, "a material below the card's base returns -1");

  // Non-finite card input.
  std::vector<float> cardPositions(scene.omm.vertexPositions, scene.omm.vertexPositions + scene.omm.vertexCount * 3);
  edited                                                                                = scene.omm;
  edited.vertexPositions                                                                = cardPositions.data();
  cardPositions[scene.omm.indices[scene.omm.ommDescs[2].geometryTriangleIndex * 3] * 3] = NAN;
  check(ommlod_bakeOmmCpu(&edited, scene.geometry, &tracer, nullptr, &result) == -1, "a NaN card vertex returns -1");
  edited = scene.omm;
  std::memcpy(descs, scene.omm.ommDescs, sizeof(descs));
  descs[0].maxDistance = INFINITY;
  edited.ommDescs      = descs;
  check(ommlod_bakeOmmCpu(&edited, scene.geometry, &tracer, nullptr, &result) == -1, "an infinite card distance returns -1");
}

void testNonFiniteSources()
{
  std::printf("-- CPU bake of non-finite sources\n");

  FlatScene scene;
  check(scene.create(2), "the scene builds");
  if(!scene.geometry)
    return;

  // A position, or a transform that takes positions out of range.
  scene.allPositions[4] = NAN;
  check(ommlod_createCpuSourceGeometry(&scene.mesh, 1, &scene.source, 1) == nullptr, "createCpuSourceGeometry rejects a NaN position");
  scene.allPositions[4]  = -1.f;
  const float scale[16]  = {3e38f, 0, 0, 0, 0, 3e38f, 0, 0, 0, 0, 3e38f, 0, 0, 0, 0, 1};
  scene.source.transform = scale;
  check(ommlod_createCpuSourceGeometry(&scene.mesh, 1, &scene.source, 1) == nullptr,
        "createCpuSourceGeometry rejects a position the transform overflows");
  scene.source.transform = nullptr;

  // NaN and infinite texcoords encode as UV 0 instead of undefined conversions.
  for(float& uv : scene.texCoords)
    uv = NAN;
  scene.texCoords[0]                 = INFINITY;
  ommlod_CpuSourceGeometry* geometry = ommlod_createCpuSourceGeometry(&scene.mesh, 1, &scene.source, 1);
  ommlod_CpuTracer          tracer   = {&scene.tracer, &enumerateHits, &anyHit};
  ommlod_CpuOmmBakeResult   result   = {};
  check(geometry && ommlod_bakeOmmCpu(&scene.omm, geometry, &tracer, nullptr, &result) == 0, "a bake with NaN texcoords succeeds");
  bool zeroUv = result.sparseDataCount > 0;
  for(size_t r = 0; r < result.sparseDataCount; r += 2)
    zeroUv = zeroUv && (result.sparseData[r].uvAo & ((1u << OMMLOD_SPARSE_AO_SHIFT) - 1u)) == 0;
  check(zeroUv, "NaN texcoords encode as UV 0");
  ommlod_destroyCpuOmmBakeResult(&result);
  ommlod_destroyCpuSourceGeometry(geometry);
}

void testHitOrder()
{
  std::printf("-- CPU bake with hits in either order\n");

  FlatScene scene;
  check(scene.create(2, true), "the crossed scene builds");
  if(!scene.geometry)
    return;

  ommlod_CpuOmmBakeParams params = {};
  params.frontAndBack            = 1;
  params.numAoSamples            = 4;

  const ommlod_CpuTracer  forward  = {&scene.tracer, &enumerateHits, &anyHit};
  const ommlod_CpuTracer  backward = {&scene.tracer, &enumerateHitsReversed, &anyHit};
  ommlod_CpuOmmBakeResult a = {}, b = {};
  check(ommlod_bakeOmmCpu(&scene.omm, scene.geometry, &forward, &params, &a) == 0
            && ommlod_bakeOmmCpu(&scene.omm, scene.geometry, &backward, &params, &b) == 0 && a.sparseDataCount > 0,
        "both bakes succeed");
  check(sameBake(a, b), "reversing the hit order leaves the bytes unchanged");
  ommlod_destroyCpuOmmBakeResult(&a);
  ommlod_destroyCpuOmmBakeResult(&b);
}

}  // namespace

int ommlod_cpuBakeTests()
{
  testFlatSource(0);
  testFlatSource(2);
  testCpuBakeErrors();
  testNonFiniteSources();
  testHitOrder();
  return g_cpuBakeFailures;
}
