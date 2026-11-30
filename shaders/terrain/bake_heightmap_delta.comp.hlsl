/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// bake_heightmap_delta: per-group plant heightmap delta baker
// ===========================================================
//
// One-shot offline shader (run once per group during init). For each
// texel within the group's heightmap rectangle, traces a stratified set of
// vertical rays through the per-group TLAS that TextureBaker::bakeOneGroup
// builds from generate_plant_instances' records; if the ray hits plant
// geometry (resolved
// through `terrain/stamp_utils.h`'s isPlantMaterialIndex /
// materialIndexToStampMaterialId), records the highest hit, majority-votes
// a proxy material/baryCoords/frame and measures the foliage's sky
// visibility. The result is packed via packStampEntry and XORed against
// the existing stampMap to produce a per-group materialIdDelta,
// applied/un-applied at runtime in
// `forest/forest_3_register_plants.comp.hlsl` when a group enters or
// exits HEIGHTMAP state.
//
// Dispatch shape: 2D, STAMP_BAKE_WORKGROUP_SIZE^2 (8x8) threads, one thread
// per heightmap texel inside the group rectangle.
//
// Reads:  per-group TLAS (the TLAS macro: shader handle shaderIO.tlasAddress),
//         the terrain heightmap (the TERRAIN_HEIGHT_MAP heap slot pair), scene
//         instance/material/geometry/perOmmMetadata buffers.
// Writes: heightMap (bake-only accumulator: [0:15] 16-bit max height,
//         [16:23] composited coverage, [24:31] composited fixed-area
//         density), stampMap (final packed entry),
//         groupStampDeltas (XOR delta for runtime apply/undo).

// FOREST_IMPLEMENTATION selects the heap-only kernel interface of
// forest_shaderio.h: the `TLAS` macro (shader handle shaderIO.tlasAddress),
// the `TERRAIN_HEIGHT_MAP` heap slot pair and GET_PARAMS() over the
// ShaderParameters buffer.
#define FOREST_IMPLEMENTATION
#include "forest/forest_shaderio.h"
#include "terrain/stamp_utils.h"

// The renderer's per-hit record; lookUpOmmSparseData fills materialIndex,
// texCoord, ao and texGrad, and this bake reads materialIndex back.
#include "renderer/payload.h"

#include "forest/omm_sparse_data_utils.h"

#include "nvpro/random.h"
#include "nvpro/constants.h"

// The bake reads material indices only (lookUpOmmSparseData) and evaluates no
// material.
#include "nvpro/pbr_mat_struct.h"
#include "nvpro/dh_scn_desc.h"
#include "nvpro/pbr_mat_eval.h"
#include "nvpro/bsdf_structs.h"
#include "nvpro/bsdf_functions.h"

#include "nvpro/dh_sky.h"

// How much of a leaf's remaining sky the vegetation of NEIGHBORING groups
// takes away; see the cross-group block in main().
static const float kStampCrossGroupShadow = 0.6;

// Plant BLASes carry opacity micromaps; ray queries only honor them with
// the SM 6.9 flag. Both the build-time validation and the runtime compile
// target cs_6_9; a lower target would trace without it.
#if defined(__SHADER_TARGET_MAJOR) && (__SHADER_TARGET_MAJOR > 6 || __SHADER_TARGET_MINOR >= 9)
#define BAKE_RAY_QUERY RayQuery<RAY_FLAG_NONE, RAYQUERY_FLAG_ALLOW_OPACITY_MICROMAPS>
#else
#define BAKE_RAY_QUERY RayQuery<RAY_FLAG_NONE>
#endif

// Normalized terrain height at `uv`.
float bakeTerrainHeight(vec2 uv)
{
  return HEAP_PAIR_TEX_SAMPLE_2D(TERRAIN_HEIGHT_MAP, uv).r;
}

RayDesc bakeRay(vec3 origin, vec3 direction, float tMax)
{
  RayDesc ray;
  ray.Origin    = origin;
  ray.TMin      = 0.0;
  ray.Direction = direction;
  ray.TMax      = tMax;
  return ray;
}

// Ray queries are register-heavy.  A 32x32 block monopolizes an SM with 1024
// threads; 8x8 allows several blocks to remain resident and hide
// traversal/memory latency.
COMPUTE_ENTRY(main, STAMP_BAKE_WORKGROUP_SIZE, STAMP_BAKE_WORKGROUP_SIZE, 1)
{
  ShaderParameters params         = GET_PARAMS();
  GroupHeightMap   groupHeightMap = addrLoad<GroupHeightMap>(params.groupHeightMaps, params.groupIndex);
  ivec2            iuv            = ivec2(gl_GlobalInvocationID.xy);
  if(iuv.x >= int32_t(groupHeightMap.x1 - groupHeightMap.x0) || iuv.y >= int32_t(groupHeightMap.z1 - groupHeightMap.z0))
    return;

  if(uint32_t(groupHeightMap.x0 + iuv.x) >= params.textureSize)
    return;

  if(uint32_t(groupHeightMap.z0 + iuv.y) >= params.textureSize)
    return;

  vec2 sceneSize = vec2(params.sceneSizeX, params.sceneSizeZ);

  float maxHeight = 0.0;

  // Fine groundcover is substantially smaller than a terrain-stamp texel. A
  // 4x4 stratified pattern captures its coverage while remaining cheap enough
  // for this cached, one-shot bake. The per-texel random rotation avoids a
  // visible sampling lattice without moving any sample outside its texel.
  const uint32_t sampleGridWidth = 4u;
  const uint32_t maxSamples      = sampleGridWidth * sampleGridWidth;
  uint32_t       numHits         = 0;

  // Sky visibility of the vegetation this texel stands for, measured here because the
  // runtime stamp is a flat sheet with nothing above it. Upward rays start at each
  // downward hit; only this group's TLAS occludes (cross-group shadowing is estimated below).
  uint32_t numSkyRays    = 0;
  uint32_t numSkyBlocked = 0;
  // Budgeted per hit, so a texel with a single plant hit still gets 16 binary samples
  // (standard error 0.125, under one step of the 3-bit field). The rays stop at the first hit.
  const uint32_t skyRaysPerHit = 16u;
  // Far enough to catch neighboring groundcover, short enough that the ray
  // does not go looking for canopy tens of meters away that the stamp is not
  // standing in for.
  const float skyRayLength = 4.0;

  // Constant-size online state rather than per-sample arrays: arrays of that
  // size spill to local memory and cut occupancy.
  uint32_t proxyMaterialId = ~0u;
  vec2     proxyBaryCoords = vec2(0.0, 0.0);
  uint32_t proxyFrame      = 0u;
  // Boyer-Moore majority-vote state: the texel's dominant plant material.
  uint32_t proxyVoteCount  = 0u;
  uvec2    stampTexel      = uvec2(groupHeightMap.x0 + iuv.x, groupHeightMap.z0 + iuv.y);
  uint32_t heightMapOffset = stampTexel.x + stampTexel.y * params.textureSize;
  vec2     baseUv          = vec2(groupHeightMap.x0 + iuv.x, groupHeightMap.z0 + iuv.y) / sceneSize;

  uint32_t sampleSeed     = wangHash(heightMapOffset + wangHash(params.groupIndex));
  vec2     sampleRotation = vec2(rand(sampleSeed), rand(sampleSeed));

  for(uint32_t i = 0; i < maxSamples; ++i)
  {
    uvec2 sampleCell    = uvec2(i % sampleGridWidth, i / sampleGridWidth);
    vec2  sampleInTexel = fract((vec2(sampleCell) + vec2(0.5, 0.5)) / float(sampleGridWidth) + sampleRotation);
    vec2  sampleUv      = baseUv + sampleInTexel / sceneSize;

    // Sample the terrain height at the ray's actual XZ position. Using the
    // texel-corner height for a center/sub-texel ray can stop above short
    // plants on a steep slope.
    float terrainHeightNormalized = bakeTerrainHeight(sampleUv);
    float h0                      = terrainHeightNormalized * params.terrainHeightScale;

    float h1     = h0 + params.maxTreeHeight;
    vec3  origin = vec3(sampleUv / params.terrainPhysicalToTexture + params.terrainInstanceOffset, h1).xzy;
    vec3  target = vec3(sampleUv / params.terrainPhysicalToTexture + params.terrainInstanceOffset, h0).xzy;
    vec3  direction = normalize(target - origin);
    float rayLength = distance(target, origin) + 1.0 / 256.0;

    // Mask 0x01: the stampable plant instances.  Terrain height comes from the
    // height map, so the bake TLAS holds no terrain.
    BAKE_RAY_QUERY rayQuery;
    rayQuery.TraceRayInline(TLAS, RAY_FLAG_NONE, 0x01, bakeRay(origin, direction, rayLength));

    while(rayQuery.Proceed())
      rayQuery.CommitNonOpaqueTriangleHit();

    bool hit = (rayQuery.CommittedStatus() == COMMITTED_TRIANGLE_HIT);

    if(hit)
    {
      uint32_t primitiveID = rayQuery.CommittedPrimitiveIndex();
      uint32_t geometryID  = rayQuery.CommittedInstanceID();

      float    t             = rayQuery.CommittedRayT();
      vec2     bary          = rayQuery.CommittedTriangleBarycentrics();
      uint32_t hitMaterialId = ~0u;

      {
        Scene s = addrLoad<Scene>(params.scene);

        InstanceMetadata iInfo  = addrLoad<InstanceMetadata>(s.instances, geometryID);
        int32_t          meshId = int32_t(iInfo.geometryIndex);

        Geometry g = addrLoad<Geometry>(s.geometries, meshId);
        if(primitiveID >= g.triangleCount)
          continue;

        if(g.perTriangleMaterialIndex != 0)
        {
          uint32_t m = SHIO_LOAD(U32Buffer, g.perTriangleMaterialIndex, primitiveID);

          if(isPlantMaterialIndex(int32_t(m)))
          {
            vec2 baryCoords = stampQuantizedBaryCoords(bary);

            uvec3 triangleIndex;
            for(uint32_t vertex = 0u; vertex < 3u; ++vertex)
              triangleIndex[vertex] = SHIO_LOAD(U32Buffer, g.triangles, primitiveID * 3u + vertex);

            // Defense in depth, not a data fix: g.triangles / g.positions are raw
            // device addresses out of scene.geometryAddresses, and nothing
            // re-publishes those rows if the underlying buffers are released.  A
            // stale row hands back arbitrary words here, and the g.positions
            // fetches below would then walk into unmapped memory and lose the
            // device.  ForestDx12::freeBakingResiduals() releases those buffers
            // and runs only after this bake (its ordering contract); this check
            // just refuses to dereference anything that cannot be a real vertex
            // index.
            // primitiveID is bounded by g.triangleCount above.
            if(triangleIndex.x >= g.vertexCount || triangleIndex.y >= g.vertexCount || triangleIndex.z >= g.vertexCount)
              continue;

            VertexPosition vertex0 = addrLoad<VertexPosition>(g.positions, triangleIndex.x);
            VertexPosition vertex1 = addrLoad<VertexPosition>(g.positions, triangleIndex.y);
            VertexPosition vertex2 = addrLoad<VertexPosition>(g.positions, triangleIndex.z);

            vec3 objectGeoNormal =
                normalize(cross(vertex1.position.xyz - vertex0.position.xyz, vertex2.position.xyz - vertex0.position.xyz));
            // Normal transform: n * W2O (row vector times the 3x3 part of the world-to-object matrix).
            float3x4 worldToObject  = rayQuery.CommittedWorldToObject3x4();
            vec3     worldGeoNormal = normalize(mul(objectGeoNormal, (float3x3)worldToObject));
            if(dot(worldGeoNormal, direction) > 0.0)
              worldGeoNormal = -worldGeoNormal;

            vec3     worldNormal   = worldGeoNormal;
            vec3     worldTangent  = vec3(0.0, 0.0, 0.0);
            uint32_t hitProxyFrame = quantizeStampProxyFrame(worldGeoNormal, stampTexel);

            vec3 barycentrics;
            barycentrics.xy = baryCoords;
            barycentrics.z  = 1.0 - barycentrics.x - barycentrics.y;

            barycentrics = barycentrics.zxy;

            HitState hitState = (HitState)0;

            hitState.materialIndex = m;

            // Stamp bake: world proxy normal, no proxy triangle and no instance
            // transform, so vec3(0) selects the normal-only fallback frame.
            lookUpOmmSparseData(s, barycentrics, direction, hitState, worldNormal, worldTangent, worldGeoNormal, false,
                                worldGeoNormal, vec3(0.0, 0.0, 0.0), mat3Identity(), 0.0);

            if(hitState.materialIndex != ~0u)
            {
              hitMaterialId = m;

              // Boyer-Moore majority vote: the stored proxy is the material
              // that dominates this texel's plant hits. The draw is the texel's
              // ENTIRE appearance over many pixels, so a random draw would show
              // up as albedo variance the real geometry does not have. A
              // majority is only safe because the bake sees stampable plants
              // alone (BAKE_ONLY_STAMPABLE_PLANTS in generate_plant_instances):
              // groundcover, with no bark or canopy to average into a muddy
              // tan. Needs no per-sample material evaluation.
              if(proxyVoteCount == 0u)
              {
                proxyMaterialId = hitMaterialId;
                proxyBaryCoords = baryCoords;
                proxyFrame      = hitProxyFrame;
                proxyVoteCount  = 1u;
              }
              else if(hitMaterialId == proxyMaterialId)
              {
                ++proxyVoteCount;
              }
              else
              {
                --proxyVoteCount;
              }
            }
          }
        }
      }

      // Count every committed hit: mask 0x01 only hits plants, and OMMs already
      // culled transparent micro-triangles. Not gated on isPlantMaterialIndex:
      // fully opaque triangles carry no micromap but are coverage.
      ++numHits;
      {
        vec3  hitPos              = origin + direction * t;
        float hitHeightNormalized = hitPos.y / params.terrainHeightScale;
        float height              = clamp(hitHeightNormalized - terrainHeightNormalized, 0.0, 1.0);

        maxHeight = max(maxHeight, height);

        // Cosine-weighted about world up: what the sky actually delivers to a
        // roughly upward-facing leaf. Seeded per sample and per ray so the
        // texel's rays explore different directions and average to a real
        // estimate rather than repeating one direction.
        uint32_t skySeed = wangHash(sampleSeed + i * 0x9e3779b9u);
        for(uint32_t s = 0; s < skyRaysPerHit; ++s)
        {
          float su     = rand(skySeed);
          float sv     = rand(skySeed);
          float sr     = sqrt(su);
          float sphi   = 2.0 * M_PI * sv;
          vec3  skyDir = normalize(vec3(sr * cos(sphi), sqrt(max(0.0, 1.0 - su)), sr * sin(sphi)));

          BAKE_RAY_QUERY skyQuery;
          skyQuery.TraceRayInline(TLAS, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0x01,
                                  bakeRay(hitPos + skyDir * (1.0 / 256.0), skyDir, skyRayLength));
          while(skyQuery.Proceed())
            skyQuery.CommitNonOpaqueTriangleHit();

          ++numSkyRays;
          if(skyQuery.CommittedStatus() != COMMITTED_NOTHING)
            ++numSkyBlocked;
        }
      }
    }
  }

  // Local vegetation density over a FIXED WORLD AREA (a 2.5 m groundcover
  // clump, the scale over which plants shade each other), for the cross-group
  // shadowing term below. Not the per-texel coverage: that is a fraction of a
  // TEXEL and would make a physical quantity move with the map resolution.
  // Any-hit rays, so they are cheap.
  const float    kDensityCellMeters = 2.5;
  const uint32_t densityGridWidth   = 3u;
  const uint32_t densitySamples     = densityGridWidth * densityGridWidth;
  uint32_t       numDensityHits     = 0u;
  {
    vec2     texelCenterUv = baseUv + vec2(0.5, 0.5) / sceneSize;
    vec2     cellUv        = vec2(kDensityCellMeters, kDensityCellMeters) * params.terrainPhysicalToTexture;
    uint32_t densitySeed   = wangHash(heightMapOffset ^ 0x2545f491u);
    for(uint32_t i = 0; i < densitySamples; ++i)
    {
      vec2 cell   = vec2(float(i % densityGridWidth), float(i / densityGridWidth));
      vec2 jitter = vec2(rand(densitySeed), rand(densitySeed));
      vec2 sUv    = texelCenterUv + ((cell + jitter) / float(densityGridWidth) - vec2(0.5, 0.5)) * cellUv;

      float dh0 = bakeTerrainHeight(sUv) * params.terrainHeightScale;
      vec3  dOrigin =
          vec3(sUv / params.terrainPhysicalToTexture + params.terrainInstanceOffset, dh0 + params.maxTreeHeight).xzy;
      vec3 dTarget = vec3(sUv / params.terrainPhysicalToTexture + params.terrainInstanceOffset, dh0).xzy;
      vec3 dDir    = normalize(dTarget - dOrigin);

      BAKE_RAY_QUERY densityQuery;
      densityQuery.TraceRayInline(TLAS, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0x01,
                                  bakeRay(dOrigin, dDir, distance(dTarget, dOrigin) + 1.0 / 256.0));
      while(densityQuery.Proceed())
        densityQuery.CommitNonOpaqueTriangleHit();
      if(densityQuery.CommittedStatus() != COMMITTED_NOTHING)
        ++numDensityHits;
    }
  }
  float localDensity = float(numDensityHits) / float(densitySamples);

  if(numHits > 0)
  {
    // The stratified sample set is an unbiased estimator of the texel's plant
    // coverage, so use it as-is. Passing it through sqrt() to keep fine
    // sub-texel coverage from being rounded away by the alpha quantization would
    // inflate sparse coverage several-fold (1/16 of the samples hitting a plant
    // becomes a third of the texel covered), making a stamped area read as
    // markedly denser and darker than the same area once its group switches
    // back to real geometry. The rounding problem is handled where it belongs,
    // in quantizeStampAlpha's dither.
    float alpha = float(numHits) / float(maxSamples);

    uint32_t finalHeightFixed = uint32_t(maxHeight * 65535.0);
    // Normalized against maxStampHeight, not maxTreeHeight: the ray above still
    // reaches maxTreeHeight so nothing stops being FOUND, but the 5-bit field
    // spends its codes on the range stampable plants actually occupy.
    uint32_t finalHeightFixed5 =
        uint32_t(clamp(maxHeight * (params.terrainHeightScale / params.maxStampHeight), 0.0, 1.0)
                 * float(STAMP_HEIGHT_MAX_VALUE));

    uint32_t w = groupHeightMap.x1 - groupHeightMap.x0;
    // Bake-only accumulator, never shipped or cached. [0:15] is the 16-bit
    // height used to decide which layer is on top, [16:23] the composited
    // coverage, [24:31] the composited fixed-area density (see
    // kDensityCellMeters).
    uint32_t previousAccum   = SHIO_LOAD(U32Buffer, params.heightMap, heightMapOffset);
    uint32_t previousHeight  = previousAccum & 0xFFFFu;
    float    previousDensity = float((previousAccum >> 24) & 0xFFu) / 255.0;
    float    combinedDensity = previousDensity + localDensity * (1.0 - previousDensity);

    // Sky visibility over the texel's foliage. No hits means nothing to shade,
    // and the value is unused in that case.
    float skyVisibility = (numSkyRays > 0u) ? (1.0 - float(numSkyBlocked) / float(numSkyRays)) : 1.0;

    if(proxyMaterialId != ~0u)
    {
      uint32_t previousPacked = SHIO_LOAD(U32Buffer, params.stampMap, heightMapOffset);
      bool     previousValid  = isValidStampMaterialId(stampEntryMaterialId(previousPacked));

      // Fixed per texel and independent of groupIndex, so the quantizer stays
      // monotonic as successive groups composite into the same texel (see
      // quantizeStampAlpha). Decorrelated from the proxy-frame and runtime
      // promotion hashes, which key off the same texel.
      float alphaDither = float(wangHash(heightMapOffset ^ 0x517cc1b7u) & 0x00FFFFFFu) / 16777216.0;

      uint32_t selectedMaterialId    = materialIndexToStampMaterialId(int32_t(proxyMaterialId));
      // The entry stores 16 bits; a wider ID leaves the texel unstamped rather
      // than wrapping onto another plant's material or raising bare ground.
      if(selectedMaterialId > 0xFFFFu)
        return;
      vec2     selectedBaryCoords    = proxyBaryCoords;
      uint32_t selectedProxyFrame    = proxyFrame;
      float    combinedAlpha         = alpha;
      uint32_t combinedHeightFixed5  = finalHeightFixed5;
      float    combinedSkyVisibility = skyVisibility;

      if(previousValid)
      {
        float previousAlpha = float((previousAccum >> 16) & 0xFFu) / 255.0;
        float unionAlpha    = previousAlpha + alpha * (1.0 - previousAlpha);

        combinedAlpha        = unionAlpha;
        combinedHeightFixed5 = max(combinedHeightFixed5, stampEntryHeightRaw(previousPacked));

        // Coverage-weighted average, not a product: the stamp needs the mean sky visibility
        // per leaf. A product would darken a texel with the number of overlapping groups,
        // which tracks group bookkeeping rather than vegetation.
        float previousVis = stampEntrySkyVisibility(previousPacked);
        float weightSum   = previousAlpha + alpha;
        combinedSkyVisibility = (weightSum > 1e-4) ? (previousVis * previousAlpha + skyVisibility * alpha) / weightSum : skyVisibility;

        // Keep the material population statistically representative despite
        // storing only one sparse sample per texel. A taller incoming layer
        // owns all of its coverage; a lower one is visible only through holes
        // in the previous layer.
        bool  incomingIsHigher     = finalHeightFixed > previousHeight;
        float incomingVisibleAlpha = incomingIsHigher ? alpha : alpha * (1.0 - previousAlpha);
        // Deterministic counterpart of the per-texel vote: keep whichever layer
        // actually covers more of this texel, rather than flipping a weighted
        // coin. Leaving this stochastic would put back much of the variance the
        // majority vote above removes.
        bool selectIncoming = incomingVisibleAlpha > (unionAlpha - incomingVisibleAlpha);
        if(!selectIncoming)
        {
          selectedMaterialId = stampEntryMaterialId(previousPacked);
          selectedBaryCoords = stampEntryBaryCoords(previousPacked);
          selectedProxyFrame = stampEntryProxyFrame(previousPacked);
        }
      }

      uint32_t quantizedAlpha = quantizeStampAlpha(combinedAlpha, alphaDither);

      // Cross-group shadowing, which the per-group rays cannot see. combinedDensity is the
      // union over the touching groups of the fixed-cell density; treating the surroundings as
      // a medium of that density, a leaf keeps ~(1 - k*density) of its sky. k = 0 disables it.
      float crossGroupTransmittance = 1.0 - kStampCrossGroupShadow * clamp(combinedDensity, 0.0, 1.0);
      float finalSkyVisibility      = clamp(combinedSkyVisibility * crossGroupTransmittance, 0.0, 1.0);

      // Round to nearest and never store 0: index 0 would render the stamp
      // fully black, and the darkest thing this measures is a leaf under other
      // leaves, not a void. The floor of 1 is 1/7 visibility.
      uint32_t quantizedOcclusion = max(1u, uint32_t(finalSkyVisibility * float(STAMP_OCCLUSION_MAX_VALUE) + 0.5));

      // A texel the dither rounds down to zero coverage carries no vegetation
      // at all, so leave it unstamped rather than storing a material nothing
      // will ever promote to. Writing the entry anyway would still displace
      // the terrain by the plant height through the stamp map, mounding up
      // ground that renders as bare dirt. The delta buffer is zero-filled
      // before the bake, so skipping the store leaves this group's XOR delta a
      // no-op here. Only reachable when nothing has stamped this texel yet:
      // the union above is monotonic, so a composite never drops back to zero.
      if(quantizedAlpha == 0u)
        return;

      uint32_t packedMaterialIdBaryCoords =
          packStampEntry(selectedMaterialId, selectedBaryCoords, selectedProxyFrame, quantizedOcclusion, combinedHeightFixed5);

      SHIO_STORE(U32Buffer, params.heightMap, heightMapOffset,
                 max(finalHeightFixed, previousHeight) | (uint32_t(clamp(combinedAlpha, 0.0, 1.0) * 255.0 + 0.5) << 16)
                     | (uint32_t(clamp(combinedDensity, 0.0, 1.0) * 255.0 + 0.5) << 24));

      uint32_t materialIdDelta = packedMaterialIdBaryCoords ^ previousPacked;
      SHIO_STORE(U32Buffer, params.groupStampDeltas, groupHeightMap.offset + iuv.x + iuv.y * w, materialIdDelta);
      SHIO_STORE(U32Buffer, params.stampMap, heightMapOffset, packedMaterialIdBaryCoords);
    }
  }
}
