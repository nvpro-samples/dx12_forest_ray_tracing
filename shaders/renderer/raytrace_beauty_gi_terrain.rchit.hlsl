/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// RT pass:    beauty / global illumination (RayTracingPipeline::eBeautyGlobalIllumination).
// Payload:    HitPayload (HitState only, see payload.h).
// SBT routing: hit-group 1 (eClosestHitTerrain) of the eBeautyGlobalIllumination SBT.
//             Selected via instanceContributionToHitGroupIndex set in
//             src/terrain/terrain_dx12.cpp.
//
// Extends the generic *.rchit with foliage-stamp promotion: on primary rays, a
// terrain hit the stamp map covers is shaded as the plant it stands for, its
// material and normals resolved through the OMM (opacity micromap) sparse-data
// lookup, instead of as bare terrain.
#include "renderer/raytrace_common.h"

#include "terrain/raytrace_terrain_utils.h"
#include "terrain/stamp_utils.h"
#include "forest/omm_sparse_data_utils.h"

// ---------------------------------------------------------------------------
// Foliage-stamp promotion tuning.  All of these are read once, in ClosestHitTerrain() below,
// where each is explained at its use site.
// ---------------------------------------------------------------------------

// Floor on the per-pixel lookup jitter, in stamp texels.
static const float kStampJitterRadius = 0.5;
// Half-width, in texels, of the neighborhood the coverage dither draws from.
static const int32_t kStampGapFillRadius = 2;
// Half-width of the per-pixel barycentric jitter, in barycentric units.
static const float kStampBaryJitter = 0.35;
// Level the baked sky-visibility field is pulled toward, and how much of its
// per-texel deviation about that level survives.
static const float kStampOcclusionMean     = 0.30;
static const float kStampOcclusionContrast = 0.45;
// Crown cells: world size of one stamped crown (m), how far its normal leans
// at the rim, and the width (in cells) of the dithered band along its edges.
#define STAMP_CROWN_CELLS 1
static const float kStampCrownCell = 1.6;
static const float kStampCrownDome = 1.2;
static const float kStampCrownEdge = 0.35;

[shader("closesthit")] void ClosestHitTerrain(inout HitPayload payload, BuiltInTriangleIntersectionAttributes attr)
{
  const vec2 attribs = attr.barycentrics;

  // Barycentric coordinate on the triangle
  vec3 barycentrics = vec3(1.0 - attribs.x - attribs.y, attribs.x, attribs.y);

  uint32_t instanceID = InstanceIndex() & 0x00FFFFFF;
  Scene    scene      = SHIO_FIELD_LOAD(SceneBuffer, pc.scene);

  uint32_t geometryID = InstanceID();

  // Retrieve the Instance buffer information
  InstanceMetadata iInfo = SHIO_LOAD(InstanceMetadataBuffer, scene.instances, geometryID);

  int32_t meshId = int32_t(iInfo.geometryIndex);

  HitState hit = getHitState(meshId, barycentrics, instanceID, payload.hitState.instanceId == IS_PRIMARY_RAY_INSTANCE_ID);

  vec2 uv = (hit.pos.xz - pc.terrainInstanceOffset) * pc.terrainPhysicalToTexture;

  // Guard against null stampMap buffer (bake() not called). Also gate on
  // primary rays: the foliage-stamp promotion below (hashes + several rand()s +
  // a buffer fetch + sparse OMM traversal) is primary-view detail, so skip it on
  // GI-bounce terrain hits where bare terrain is acceptable.
  if(pc.stampMap != 0 && FRAME_INFO.selectedPlantIndex == ~0u && FRAME_INFO.selectedInstanceIndex == ~0u
     && payload.hitState.instanceId == IS_PRIMARY_RAY_INSTANCE_ID)
  {
    vec2 stampTexel = vec2(1.0, 1.0) / vec2(pc.textureSize, pc.textureSize);

    // Keyed on world position ONLY, never pc.frameIndex: materialId is
    // uncorrelated between neighboring texels, so a per-frame re-roll would
    // make the pixel's material white noise in time, and it feeds the DLSS-RR
    // albedo guide, whose demodulation turns that into blotches tens of texels
    // across. Fixed per world point, the draw is still varied per pixel.
    uvec2 jitterKey = uvec2(floatBitsToUint(hit.pos.x), floatBitsToUint(hit.pos.z));
#if STAMP_CROWN_CELLS
    // Crown cells: every pixel of a Voronoi cell in world XZ shares the draws
    // below, so a cell is one coherent plant crown or one gap instead of
    // per-pixel noise that accumulation averages into a flat carpet. Only
    // where a cell spans a few pixels; farther out a crown is below a pixel.
    bool inCrown      = false;
    bool crownBlocked = false;
    vec2 crownCenter  = vec2(0.0, 0.0);
    {
      uint32_t    crownSeed  = xxhash32(uvec3(jitterKey, 0x85ebca6bu));
      const float cellPixels = kStampCrownCell / max(hit.hitT * rtPixelAngle(), 1e-6);
      inCrown                = rand(crownSeed) < smoothstep(1.5, 3.0, cellPixels);
      if(inCrown)
      {
        const vec2  cellPos  = hit.pos.xz / kStampCrownCell;
        const ivec2 cellBase = ivec2(floor(cellPos));
        float       dist1    = 1e30;
        float       dist2    = 1e30;
        vec2        center1  = vec2(0.0, 0.0);
        vec2        center2  = vec2(0.0, 0.0);
        ivec2       cell1    = ivec2(0, 0);
        ivec2       cell2    = ivec2(0, 0);
        for(int32_t dy = -1; dy <= 1; ++dy)
        {
          for(int32_t dx = -1; dx <= 1; ++dx)
          {
            const ivec2 cell   = cellBase + ivec2(dx, dy);
            uint32_t    seed   = xxhash32(uvec3(uvec2(cell), 0x9e3779b9u));
            const vec2  center = vec2(cell) + vec2(rand(seed), rand(seed));
            const float dist   = length(center - cellPos);
            if(dist < dist1)
            {
              dist2   = dist1;
              center2 = center1;
              cell2   = cell1;
              dist1   = dist;
              center1 = center;
              cell1   = cell;
            }
            else if(dist < dist2)
            {
              dist2   = dist;
              center2 = center;
              cell2   = cell;
            }
          }
        }
        // Straight Voronoi edges read as polygons; near an edge a pixel joins
        // the neighbor crown at random, so crowns interlock.
        const float joinNeighbor = 0.5 * (1.0 - smoothstep(0.0, kStampCrownEdge, dist2 - dist1));
        const bool  useSecond    = rand(crownSeed) < joinNeighbor;
        crownCenter              = (useSecond ? center2 : center1) * kStampCrownCell;
        jitterKey                = uvec2(useSecond ? cell2 : cell1);

        // The crown's texel is the cell center's, which can lie across a road
        // or clearing edge: a pixel is promoted only off roads and where the
        // stamp texels around the pixel itself hold foliage.
        const ivec2 materialSize  = HEAP_PAIR_UTEX_SIZE_2D(TERRAIN_MATERIAL_MAP);
        const ivec2 materialTexel = clamp(ivec2(uv * vec2(materialSize)), ivec2(0, 0), materialSize - ivec2(1, 1));
        crownBlocked = terrainDecodeType(HEAP_PAIR_UTEX_FETCH_2D(TERRAIN_MATERIAL_MAP, materialTexel).r) == TERRAIN_TYPE_ROAD;
        const ivec2 t0       = ivec2(floor(uv * float(pc.textureSize) - 0.5));
        bool        anyStamp = false;
        for(int32_t ty = 0; ty <= 1; ++ty)
        {
          for(int32_t tx = 0; tx <= 1; ++tx)
          {
            const ivec2    t = clamp(t0 + ivec2(tx, ty), ivec2(0, 0), ivec2(int32_t(pc.textureSize) - 1, int32_t(pc.textureSize) - 1));
            const uint32_t p = SHIO_LOAD(U32Buffer, pc.stampMap, t.x + t.y * pc.textureSize);
            anyStamp         = anyStamp || isValidStampMaterialId(stampEntryMaterialId(p));
          }
        }
        crownBlocked = crownBlocked || !anyStamp;

        uv = (crownCenter - pc.terrainInstanceOffset) * pc.terrainPhysicalToTexture;
      }
    }
#endif

    // Radius of the per-pixel lookup jitter, in stamp texels. A texel holds ONE
    // material / bary coord / proxy frame, so without jitter every pixel of a
    // texel shades one flat color and the map reads as a hard patchwork: the
    // jitter is the reconstruction filter for a one-sample-per-texel signal.
    // Each pixel draws from ~(2r+1)^2 texels and accumulation converges to their
    // mean, so the effective resolution is the map divided by (2r+1); 0.5 keeps
    // a 2x2 dither. Widened to half the pixel footprint once that exceeds a
    // texel: the map has no mip chain, and the scaled jitter is the stochastic
    // box filter a mip level would provide.
    float       stampPixelWorld = hit.hitT * rtPixelAngle();
    float       stampFootprintTexels = stampPixelWorld * pc.terrainPhysicalToTexture.x * float(pc.textureSize);
    const float jitterRadius         = max(kStampJitterRadius, 0.5 * stampFootprintTexels);

    uint32_t shapeSeed = xxhash32(uvec3(jitterKey, 0xa3c59ec3u));
    float    axisA     = mix(0.75f, 1.25f, rand(shapeSeed));
    float    axisB     = mix(0.75f, 1.25f, rand(shapeSeed));
    float    rot       = rand(shapeSeed) * (2.0f * M_PI);

    uint32_t sampleSeed = xxhash32(uvec3(jitterKey, 0x6c078965u));
    float    u1         = rand(sampleSeed);
    float    u2         = rand(sampleSeed);
    float    r          = sqrt(u1);
    float    t          = 2.0f * M_PI * u2;
    vec2     d          = r * vec2(cos(t), sin(t));

    vec2  a      = d * vec2(axisA, axisB);
    float c      = cos(rot);
    float s      = sin(rot);
    vec2  jitter = vec2(a.x * c - a.y * s, a.x * s + a.y * c);
    jitter       = clamp(jitter, vec2(-jitterRadius, -jitterRadius), vec2(jitterRadius, jitterRadius)) * stampTexel;

    vec2  jitteredUv = uv + jitter;
    ivec2 iuv        = clamp(ivec2(jitteredUv * float(pc.textureSize)), 0, int32_t(pc.textureSize) - 1);

    uint32_t packed     = SHIO_LOAD(U32Buffer, pc.stampMap, iuv.x + iuv.y * pc.textureSize);
    uint32_t materialId = stampEntryMaterialId(packed);

    // Gap fill: a mean-preserving coverage dither. The map is a BINARY sample of
    // a fractional canopy (a texel has an entry only where a bake ray hit a
    // plant), so point sampling it puts hard texel-sized patches of bright bare
    // ground through the canopy, and with the per-pixel jitter a fine
    // stamped/unstamped speckle that reconstruction turns into mottling. Draw
    // ONE tap from the neighborhood including the center and promote iff it is
    // valid: the promotion probability is the local valid fraction exactly, a
    // covered texel can come out bare too, and a texel in a real clearing has
    // no valid neighbors and stays bare. Filling every empty texel instead
    // would only add coverage and paint over the boulders between the plants.
    {
      uint32_t      fillSeed = xxhash32(uvec3(jitterKey, 0x27d4eb2fu));
      const int32_t side     = 2 * kStampGapFillRadius + 1;
      const int32_t count    = side * side;

      const int32_t  idx = min(int32_t(rand(fillSeed) * float(count)), count - 1);
      const ivec2    off = ivec2(idx % side, idx / side) - ivec2(kStampGapFillRadius, kStampGapFillRadius);
      const ivec2    t2  = clamp(iuv + off, ivec2(0, 0), ivec2(int32_t(pc.textureSize) - 1, int32_t(pc.textureSize) - 1));
      const uint32_t p2  = SHIO_LOAD(U32Buffer, pc.stampMap, t2.x + t2.y * pc.textureSize);

      // The valid fraction comes from vertical bake rays; a slanted view sees
      // more canopy per ground texel. A second tap with probability 1/mu - 1
      // (mu = |ray.y|, at most 1) approximates the coverage 1 - (1 - p)^(1/mu).
      const float    obliqueTap = clamp(1.0 / max(abs(WorldRayDirection().y), 0.5) - 1.0, 0.0, 1.0);
      const int32_t  idx2       = min(int32_t(rand(fillSeed) * float(count)), count - 1);
      const ivec2    t3         = clamp(iuv + ivec2(idx2 % side, idx2 / side) - ivec2(kStampGapFillRadius, kStampGapFillRadius),
                                        ivec2(0, 0), ivec2(int32_t(pc.textureSize) - 1, int32_t(pc.textureSize) - 1));
      const uint32_t p3         = SHIO_LOAD(U32Buffer, pc.stampMap, t3.x + t3.y * pc.textureSize);
      const bool     p2Valid    = isValidStampMaterialId(stampEntryMaterialId(p2));
      const bool     useTap3    = !p2Valid && rand(fillSeed) < obliqueTap && isValidStampMaterialId(stampEntryMaterialId(p3));

      if(p2Valid)
      {
        packed     = p2;
        materialId = stampEntryMaterialId(packed);
        iuv        = t2;
      }
      else if(useTap3)
      {
        packed     = p3;
        materialId = stampEntryMaterialId(packed);
        iuv        = t3;
      }
      else
      {
        // Fall through to bare terrain even if this texel had an entry: that is
        // the half of the dither that keeps the mean honest.
        packed     = 0u;
        materialId = 0u;
      }
    }

    vec2 baryCoords = stampEntryBaryCoords(packed);

    // Sub-texel detail at no storage cost. The map holds ONE sample per texel
    // and a texel covers tens of pixels at stamping distance; more texels is not
    // an option (the group delta buffers scale with the map). baryCoords picks
    // one of the 1024 resident micro-triangles of the proxy triangle, which is
    // what actually varies across a stamped slope (lit leaf, gap or stem), so
    // jittering it per pixel integrates the plant's texture instead of showing
    // one point of it. The material id stays per texel so a texel keeps one
    // plant's color family. Above ~0.35 the gain flattens and the mean drifts
    // brighter than real geometry. Keyed on world position only (no flicker).
    {
      uint32_t barySeed = xxhash32(uvec3(floatBitsToUint(hit.pos.x), floatBitsToUint(hit.pos.z), 0x1b873593u));
      baryCoords += (vec2(rand(barySeed), rand(barySeed)) - vec2(0.5, 0.5)) * kStampBaryJitter;
      baryCoords    = max(baryCoords, vec2(0.0, 0.0));
      float barySum = baryCoords.x + baryCoords.y;
      if(barySum > 1.0)
        baryCoords /= barySum;
    }

    uint32_t proxyFrame = stampEntryProxyFrame(packed);

    // Every texel that carries a material is promoted. The terrain here is
    // displaced to the canopy envelope, so seen from outside it is foliage and
    // the ground under it is not visible; dithering against the bake's
    // volumetric occupancy would show raised bare dirt through the envelope.
#if STAMP_CROWN_CELLS
    if(crownBlocked)
      materialId = 0u;
#endif
    if(isValidStampMaterialId(materialId))
    {
      barycentrics.xy = baryCoords;
      barycentrics.z  = 1.0 - barycentrics.x - barycentrics.y;

      barycentrics = barycentrics.zxy;

      HitState newHit      = hit;
      newHit.materialIndex = stampMaterialIdToMaterialIndex(materialId);

      // The vertical frames stand in for two-sided cards and face the viewer.
      // The up frame (0) never faces the ray: the stamp is the top of a
      // heightfield canopy, reached from above even by a ray pointing upward.
      // Orienting it, or the decoded leaf normal lookUpOmmSparseData flips
      // toward its ray argument, by the sign of the ray's y shaded every stamp
      // above eye level as a leaf underside -- a hard line along the horizon.
      // That lookup is therefore handed a ray straight down onto the proxy.
      vec3 worldGeoNormal = stampProxyFrameNormal(proxyFrame, uvec2(iuv));
      if(proxyFrame != 0u && dot(worldGeoNormal, WorldRayDirection()) > 0.0)
        worldGeoNormal = -worldGeoNormal;
      vec3 orientRayDir = (proxyFrame == 0u) ? -worldGeoNormal : WorldRayDirection();

      vec3  worldNormal           = worldGeoNormal;
      vec3  worldTangent          = vec3(0.0, 0.0, 0.0);
      lookUpOmmSparseData(scene, barycentrics, orientRayDir, newHit, worldNormal, worldTangent,
                          worldGeoNormal, false, worldGeoNormal, vec3(0.0, 0.0, 0.0), mat3Identity(), stampPixelWorld);
#if STAMP_CROWN_CELLS
      // Dome the crown: the normal leans away from the cell center, so each
      // crown has a lit and a shaded side.
      if(inCrown)
      {
        const vec2 lean = (hit.pos.xz - crownCenter) * (kStampCrownDome / kStampCrownCell);
        worldNormal     = normalize(worldNormal + vec3(lean.x, 0.0, lean.y));
      }
#endif

      // Canopy occlusion on the stamp. stampProxyFrameNormal quantizes leaf
      // normals to four directions and most groundcover collapses to the flat,
      // sky-facing frame, so a stamp shades brighter and flatter than the stand
      // it replaces. `occlusion` is applied in bsdfEvaluate, which also serves
      // the NEE'd sky and clouds, so this scales the dominant light on an
      // overcast slope.
      //
      // Filtered, unlike the material above: the material is one sparse sample
      // per texel whose variety IS the detail, while sky occlusion is a noisy
      // low-frequency estimate from a finite ray budget, so averaging it
      // removes error. INTERPOLATED, not box-averaged: a per-texel average is
      // still piecewise constant and renders as a grid of rectangles. The -0.5
      // puts the taps on texel centers (same convention as the displacement in
      // terrain_tessellation.h). Taps without a stamp contribute no weight
      // rather than counting as open (a bright fringe around every stamped
      // region). Keyed on the unjittered uv so it does not inherit the material
      // lookup's dither.
      vec2  occP  = uv * float(pc.textureSize) - 0.5;
      ivec2 occT0 = ivec2(floor(occP));
      vec2  occF  = occP - vec2(occT0);

      float skyVisSum    = 0.0;
      float skyVisWeight = 0.0;
      for(int32_t dy = 0; dy <= 1; ++dy)
      {
        for(int32_t dx = 0; dx <= 1; ++dx)
        {
          ivec2 tapTexel = clamp(occT0 + ivec2(dx, dy), ivec2(0, 0), ivec2(int32_t(pc.textureSize) - 1, int32_t(pc.textureSize) - 1));
          uint32_t tapPacked = SHIO_LOAD(U32Buffer, pc.stampMap, tapTexel.x + tapTexel.y * pc.textureSize);
          if(!isValidStampMaterialId(stampEntryMaterialId(tapPacked)))
            continue;
          float w = mix(1.0 - occF.x, occF.x, float(dx)) * mix(1.0 - occF.y, occF.y, float(dy));
          skyVisSum += stampEntrySkyVisibility(tapPacked) * w;
          skyVisWeight += w;
        }
      }
      float skyVis = (skyVisWeight > 1e-4) ? (skyVisSum / skyVisWeight) : stampEntrySkyVisibility(packed);

      // Two independent occlusions, multiplied: newHit.ao is the plant's OWN
      // baked micro-triangle occlusion (real geometry gets the same), skyVis is
      // what a flat sheet at the canopy envelope cannot get for free -- the
      // shading of the surrounding plants and the gaps between them
      // (bake_heightmap_delta measures it per texel). kStampOcclusionContrast
      // scales the field's noisy texel-to-texel deviation about
      // kStampOcclusionMean, a fixed level near the shipped map's mean, so the
      // average brightness moves only as far as the map's mean differs from it.
      float stampVis = mix(kStampOcclusionMean, max(skyVis, 1e-4), kStampOcclusionContrast);
      newHit.ao      = float16_t(float(newHit.ao) * clamp(stampVis, 0.0, 1.0));

      // Drops every terrain bit -- this is foliage now -- and tags the hit so
      // getHitMaterial can recognize it. It cannot infer that on its own: the
      // hit keeps the terrain instance's metadata, whose LOD byte is the 0xFE
      // terrain sentinel rather than a plant LOD.
      newHit.surfaceFlags = uint16_t(HIT_FLAG_STAMPED_PLANT);
      newHit.geonrm       = f16vec3(worldGeoNormal);
      newHit.nrm          = f16vec3(worldNormal);
      newHit.tan          = f16vec3(worldTangent);

      if(newHit.materialIndex != ~0u)
        hit = newHit;
    }
  }

  hit.instanceId   = instanceID;
  payload.hitState = hit;
}
