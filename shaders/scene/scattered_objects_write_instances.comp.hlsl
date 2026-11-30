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

// Update cadence: THREE dispatches per frame (passId 0..2) before the AS
// build, dispatched from src/scene/scattered_objects_dx12.cpp.
//   passID == 0  Clear the active-slot bitmap and reset the scatter counter.
//   passID == 1  Scatter pass: iterate cells in a (2*gridRadius+1)^2 grid
//                around the camera, deterministically pick a model and
//                claim a stable slot in a 64-bit hash table. Foliage
//                applies wind sway (random-breeze or wind-simulation
//                modes); static objects skip the write when re-claiming.
//   passID == 2  Cleanup: walk the claim table, evict slots that were not
//                marked active this frame, and emit removals so PTLAS
//                releases the instance index.
//
// Stable slot reuse keeps DLSS motion-vector consistency across frames
// (re-claimed instances keep their previous transform identity).

#include "rtas_shaderio.h"
#include "scene/scattered_objects_shaderio.h"
// Cull-mask bit allocation (RT_INSTANCE_MASK_DEFAULT / _GROUND_COVER and the
// solid / bulky bits the player and aircraft probes trace against). Defines
// only -- this shader has no FrameInfo for the two accessors.
#define RT_CULL_MASK_DEFINES_ONLY 1
#include "renderer/raytrace_cull_mask.h"
#include "renderer/render_shaderio.h"  // BindlessTextureSlot

#include "heap_resources.h"            // heap texture / sampler slots + sample macros
#include "misc_utils.h"                // M_PI, luminance709
#include "terrain/terrain_shaderio.h"  // TerrainMaterialLayout / TerrainMaterialEntry + TERRAIN_DISP_* constants
#include "scene/wind_grid.h"           // windGridCellIndex
#include "scene/instance_records.h"    // TLAS / PTLAS instance record builders
#include "scene/plant_sway.h"          // getWindInfluence, getSwayWave

// Heap-only pipeline. ScatteredObjectsPush (shaders/scene/scattered_objects_shaderio.h)
// carries everything the shader needs: the per-frame block address, the
// pass-id selector, and the terrain-map heap slots.
PUSH_DATA(ScatteredObjectsPush, pc);

#define SHADER_IO addrLoad<ScatteredObjectsShaderIO>(pc.ioAddress)
#define PASS_ID pc.passId

uint32_t hash32(uvec3 v)
{
  v = v * 1664525u + 1013904223u;
  v.x += v.y * v.z;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  v ^= (v >> 16);
  v += (v << 3);
  v ^= (v >> 4);
  v *= 0x27d4eb2du;
  v ^= (v >> 15);
  return v.x ^ v.y ^ v.z;
}

float randomFloat(uint32_t seed)
{
  return float(seed & 0x00FFFFFFu) / float(0x01000000u);
}

// Smoothly interpolated value noise on a `patchSize`-meter lattice, in [0,1].
// Drives clumping: herbs grow in patches and stones come to rest in
// scatters, so spawn probability follows this field instead of being uniform
// per cell.  Foliage and props use different seeds so their patches do not
// line up.
float clumpPatchField(vec2 worldXZ, float patchSize, uint32_t seed)
{
  vec2 p = worldXZ / max(patchSize, 0.01);
  vec2 c = floor(p);
  vec2 f = p - c;
  vec2 w = f * f * (3.0 - 2.0 * f);  // smoothstep weights

  ivec2 ic  = ivec2(c);
  float n00 = randomFloat(hash32(uvec3(uint32_t(ic.x), uint32_t(ic.y), seed)));
  float n10 = randomFloat(hash32(uvec3(uint32_t(ic.x + 1), uint32_t(ic.y), seed)));
  float n01 = randomFloat(hash32(uvec3(uint32_t(ic.x), uint32_t(ic.y + 1), seed)));
  float n11 = randomFloat(hash32(uvec3(uint32_t(ic.x + 1), uint32_t(ic.y + 1), seed)));

  return mix(mix(n00, n10, w.x), mix(n01, n11, w.x), w.y);
}

// Density multiplier for a cell sitting at `patchValue` of the field above.
// Contrast-stretches the field around its 0.5 mean and rescales so the mean
// multiplier stays 1. The writer's early rejects cap the density at
// density * densityMultiplier, so values above 1 have no effect: clumping only
// thins the cells between patches. strength == 0 returns exactly 1.
float clumpDensity(float patchValue, float strength)
{
  float gain   = 1.0 / max(1.0 - strength, 1.0 / 32.0);
  float shaped = clamp((patchValue - 0.5) * gain + 0.5, 0.0, 1.0);
  return mix(1.0, 2.0 * shaped, strength);
}

// Picks a model from the terrain type's CDF slice using `seed`.
uint32_t pickModelIndex(uint32_t seed, uint32_t typeModelStart, uint32_t typeModelCount, float typeCdfMax)
{
  uint32_t modelIndex = typeModelStart + (seed % typeModelCount);
  if(SHADER_IO.modelCdf != 0 && typeCdfMax > 0.0)
  {
    // First CDF entry >= pick, by binary search: the CDF is non-decreasing, so
    // this is the entry a linear scan would stop at, in log2 of the 17-47
    // dependent loads a slot's list takes.  No entry reaching pick (rounding)
    // keeps the fallback above, as the scan did.
    float pick = randomFloat(seed ^ 0xA511E9B3u) * typeCdfMax;
    if(SHIO_LOAD(F32Buffer, SHADER_IO.modelCdf, typeModelStart + typeModelCount - 1u) >= pick)
    {
      uint32_t lo = 0u;
      uint32_t hi = typeModelCount - 1u;
      while(lo < hi)
      {
        uint32_t mid = (lo + hi) >> 1;
        if(SHIO_LOAD(F32Buffer, SHADER_IO.modelCdf, typeModelStart + mid) >= pick)
          hi = mid;
        else
          lo = mid + 1u;
      }
      modelIndex = typeModelStart + lo;
    }
  }
  return modelIndex;
}

void writeRemoval(uint32_t instanceIndex)
{
  // Slot of the PTLAS write operation; the regular TLAS path has none.
  uint32_t writeOffset = 0;

  if(SHADER_IO.useRegularTlas != 0u && SHADER_IO.tlasInstanceDescriptors != 0u)
  {
    TlasInstanceDesc removalDesc = makeTlasInstanceDesc(zeroTransform3x4(), instanceIndex, 0u, SHADER_IO.hitGroupIndex, 0u, 0ull);
    addrStore<TlasInstanceDesc>(SHADER_IO.tlasInstanceDescriptors, instanceIndex, removalDesc);
  }
  else
  {
    writeOffset = addrAtomicAdd(SHADER_IO.writeInstancesCounterAddress, 0u, 1u);
    PtlasWriteInstance removal =
        makePtlasWriteInstance(zeroTransform3x4(), 0u, 0x0u, SHADER_IO.hitGroupIndex, 0u, instanceIndex, 0u, 0ull);
    addrStore<PtlasWriteInstance>(SHADER_IO.writeInstances, writeOffset, removal);
  }
  addrStore<PerInstanceIndexMetadata>(SHADER_IO.perInstanceIndexMetadata, instanceIndex,
                                      makeRemovalMetadata(writeOffset | (INSTANCE_LOD_SCATTERED << 24)));
}

static const uint64_t SLOT_EMPTY = 0xFFFFFFFFFFFFFFFFull;

// Rodrigues rotation about `axis` by `angle`, as the 3x3 the instance
// transform's rows are multiplied through. Shared by the current pose and the
// replay of last frame's pose, so the two cannot drift apart.
mat3 scatterRotationMatrix(vec3 axis, float angle)
{
  float cc = cos(angle), ss = sin(angle), tt = 1.0 - cc;
  vec3  aa = axis;
  return mat3Cols(vec3(tt * aa.x * aa.x + cc, tt * aa.x * aa.y + ss * aa.z, tt * aa.x * aa.z - ss * aa.y),
                  vec3(tt * aa.x * aa.y - ss * aa.z, tt * aa.y * aa.y + cc, tt * aa.y * aa.z + ss * aa.x),
                  vec3(tt * aa.x * aa.z + ss * aa.y, tt * aa.y * aa.z - ss * aa.x, tt * aa.z * aa.z + cc));
}

uint64_t packCellId(ivec2 cell)
{
  return uint64_t(uint32_t(cell.x)) | (uint64_t(uint32_t(cell.y)) << 32);
}

// Deliberate downward bias, applied on top of the displacement estimate.
//
// The estimate cannot match the tessellator exactly: it displaces along the
// surface normal and moves vertices in XZ as well as Y, and it blends four
// material neighbors where this pass samples one.  The residual is centimeters,
// but it is signed -- and floating reads as broken while slightly buried reads
// as bedded in.  So bias the error downward rather than trying to zero it.
//
// Three terms, because the error has three sources:
//   BASE  a floor -- general uncertainty, applies even on dead-flat ground
//   REL   x footprint radius -- a wide object bridges more ground than a narrow one
//   DISP  x |local displacement| -- the dominant one, and the reason this is
//         adaptive: where the drawn surface sits far from the base heightmap the
//         estimate of it is least reliable, so bite deeper there and barely at
//         all where the ground is smooth.  A fixed offset can only be right on
//         average, which means visibly wrong at both ends.
// These constants are small: what is left after the displacement estimate
// below is small, and this is just bedding-in.
static const float SCATTER_GROUND_BITE_BASE = 0.03;  // meters
static const float SCATTER_GROUND_BITE_REL  = 0.03;  // x footprint radius
static const float SCATTER_GROUND_BITE_DISP = 0.15;  // x |displacement| at the instance
static const float SCATTER_GROUND_BITE_MAX  = 0.35;  // meters, absolute ceiling
// ...and never sink more than this fraction of the object's own size.  Without
// it the absolute cap would swallow small things whole: a 0.16 m grass tuft or
// a 0.19 m pebble patch vanishes under a 0.28 m bite that merely half-buries a
// 0.67 m boulder.  An absolute offset cannot serve both.
static const float SCATTER_GROUND_BITE_SIZE = 0.16;  // x the instance's bounding radius
// Clumping promotes every cell in a patch to one model, which is what makes
// pebbles gather and herbs grow in beds.  Applied to something large it instead
// stacks copies of the same big object on top of each other -- a patch of 3.2 m
// trunks becomes a logjam of intersecting geometry.  Objects wider than this
// keep their own pick and stay individually placed.
static const float SCATTER_CLUMP_MAX_FOOTPRINT = 0.90;  // meters, footprint radius

// A reclaimed prop is rewritten once the drawn ground under it has moved this
// far: the terrain's displacement is band-limited by distance, so its seat
// drifts slowly as the camera moves.  Below a centimeter nobody sees it.
static const float SCATTER_SEAT_REWRITE_EPS = 0.01;  // meters

// Fade to ground color, in fade bands (scaleFadeBandWidth x reach) left before
// the cutoff: none at START, full at END.  START > 1 begins it before the
// shrink; END > 0 completes it while the object is still mostly full size, so
// what shrinks away no longer stands out from the ground.
static const float SCATTER_GROUND_FADE_START = 1.5;
static const float SCATTER_GROUND_FADE_END   = 0.25;

// Height of the contact band above the ground plane, over which a prop shifts
// to the ground's color: a base plus a fraction of the object's height, capped
// so a boulder gets a dirt line, not a painted skirt.
static const float SCATTER_CONTACT_HEIGHT_BASE = 0.03;  // meters
static const float SCATTER_CONTACT_HEIGHT_REL  = 0.06;  // x object height
static const float SCATTER_CONTACT_HEIGHT_MAX  = 0.12;  // meters

// How far an instance's up vector leans back toward world vertical instead of
// following the ground.  Vegetation grows toward the sky whatever the slope, so
// a grass tuft fully aligned to a 30 deg bank reads as growing sideways; debris
// genuinely lies on the surface and keeps most of the terrain normal.  Leaning
// toward vertical also reduces exposure to the residual mismatch between the
// displacement estimate and the tessellated surface.  Gated by the object's
// aspect at the point of use; see the tangent-basis construction in main().
static const float SCATTER_FOLIAGE_UPRIGHT = 0.75;
static const float SCATTER_PROP_UPRIGHT    = 0.20;

// A trail verge straddles the trail EDGE, and most of it is on the trail side:
// the tread stays bare where it is walked, and grass encroaches inward from the
// margins.  So the test is "am I near a road boundary", not "am I next to road" --
// excluding road cells outright would put the whole band on the forest side of
// the line, where it sits in shade behind the trees and reads as nothing at all.
//
// Stepped in TEXELS of the material map, not meters.  That map shares the height
// map's grid -- 2048^2 over a 5000 m terrain, so 2.44 m per texel -- and taps
// closer than a texel land back in the center texel and count nothing.
static const float SCATTER_TRAIL_EDGE_BOOST = 6.0;  // peak density multiplier along the verge
static const float SCATTER_TRAIL_EDGE_HITS  = 1.5;  // opposite-class neighbors for the full boost
// Reach of the boundary search, in material-map texels (2.44 m each).  This sets
// the verge WIDTH: taps land at this radius and at twice it, so the band extends
// about 2x this many texels either side of the edge.  Scaling it costs nothing --
// the tap count is fixed -- and a boundary closer than the radius is still found,
// because a tap aimed at it simply lands further across.
static const float SCATTER_TRAIL_EDGE_TEXELS = 2.2;
// Share of verge cells that switch to the grass set at full verge strength.
// Below 1.0 on purpose: a trail narrower than the verge is wide has EVERY cell
// qualify, so remapping all of them would replace the slabs and pebble patches
// with grass and strip the small trails of their own content.  The remainder
// keeps its native model list, interleaving trail furniture with the grass.
static const float SCATTER_VERGE_GRASS_SHARE = 0.7;

float scatterTrailEdgeDensity(vec2 uv, uint32_t terrainType)
{
  if(SHADER_IO.hasTerrainMaterialMap == 0u || terrainType == TERRAIN_TYPE_WATER)
    return 1.0;

  vec2  texel    = 1.0 / vec2(HEAP_UTEX_SIZE_2D(pc.materialMapTexSlot, pc.materialMapSamplerSlot));
  bool  onRoad   = (terrainType == TERRAIN_TYPE_ROAD);
  float edgeHits = 0.0;

  // Count neighbors of the OPPOSITE class.  Deep in the tread every neighbor is
  // road and deep in the forest none is, so both interiors score zero and only the
  // boundary lights up -- on both sides of it.
  for(int j = -1; j <= 1; ++j)
  {
    for(int i = -1; i <= 1; ++i)
    {
      if(i == 0 && j == 0)
        continue;
      vec2 p = clamp(uv + vec2(float(i), float(j)) * texel * SCATTER_TRAIL_EDGE_TEXELS, vec2(0.0, 0.0), vec2(1.0, 1.0));
      uint32_t m = HEAP_UTEX_SAMPLE_2D(pc.materialMapTexSlot, pc.materialMapSamplerSlot, p).r;
      if(((m & SCATTER_TERRAIN_TYPE_MASK) == TERRAIN_TYPE_ROAD) != onRoad)
        edgeHits += 1.0;
    }
  }
  for(int k = 0; k < 4; ++k)
  {
    float a = float(k) * (0.5 * M_PI);
    vec2 p = clamp(uv + vec2(cos(a), sin(a)) * 2.0 * texel * SCATTER_TRAIL_EDGE_TEXELS, vec2(0.0, 0.0), vec2(1.0, 1.0));
    uint32_t m = HEAP_UTEX_SAMPLE_2D(pc.materialMapTexSlot, pc.materialMapSamplerSlot, p).r;
    if(((m & SCATTER_TERRAIN_TYPE_MASK) == TERRAIN_TYPE_ROAD) != onRoad)
      edgeHits += 0.5;
  }

  float f = clamp(edgeHits / SCATTER_TRAIL_EDGE_HITS, 0.0, 1.0);
  return mix(1.0, SCATTER_TRAIL_EDGE_BOOST, f);
}

// ---------------------------------------------------------------------------
// Terrain displacement, so instances sit on the surface that is actually drawn.
//
// The tessellator displaces terrain vertices by a triplanar sample of the
// material's height map (terrain_tessellation.h).  Seating on the BASE heightmap
// alone would place every instance on a surface up to ~0.27 m away from the
// rendered one -- floating where the displacement dips, buried where it rises --
// and hiding that by sinking objects (min over the footprint) buries them on
// slopes instead.
//
// Same octave weights and band limit as the tessellator
// (terrainSampleTriplanarDisplacementMultiForGeometry): each octave reads the
// mip whose texels match the vertex spacing the tessellator gives this spot,
// `footprint` = distance to its eye / tessRate, never finer than
// TERRAIN_TESS_DISP_SAMPLE_LOD.  The drawn surface flattens with distance, so
// an object seated on the fine field would float or sink in the middle
// distance; seated this way it follows the ground, and the writer rewrites a
// prop whenever its seat moves (see SCATTER_SEAT_REWRITE_EPS).  The octave loop
// keeps the material UV scale, so it samples a different field than the
// tessellator (see the macro term below) and the ground bite absorbs the
// difference. Y projection only -- the triplanar collapses to it on near-level
// ground; ordinary scatter is rejected past 57 deg, and cliff props are seated
// along the face normal instead.
//
// If the tessellator's constants move, these must move with them.
// ---------------------------------------------------------------------------
float scatterDisplacementLod(uint32_t imageSlot, float footprint)
{
  float texels = footprint * float(HEAP_TEX_SIZE_2D(imageSlot, 0).x);
  return max(TERRAIN_TESS_DISP_SAMPLE_LOD, log2(max(texels, 1e-6)));
}

float scatterTerrainDisplacement(vec2 worldXZ, uint32_t terrainType, float normalUpAbs, float footprint)
{
  // The tessellator builds oPos from cellPos * gridToPhysical -- terrain-LOCAL
  // physical space, origin at the terrain corner -- and derives its triplanar UVs
  // from that.  World XZ is centered on the terrain, so the two differ by half the
  // terrain extent: 2500 m here.  Sampling in world space would put every lookup
  // ~46.9 tiles away at the dominant octave, i.e. at an arbitrary point in the
  // texture: the right magnitude with no relation to the actual displacement.
  vec2 localXZ = worldXZ + SHADER_IO.terrainSize * 0.5;
  if(SHADER_IO.sceneBufferAddress == 0u || SHADER_IO.bindlessTextureSlotsAddress == 0u
     || SHADER_IO.bindlessTextureCount == 0u || terrainType == TERRAIN_TYPE_WATER)
    return 0.0;

  Scene sc = addrLoad<Scene>(SHADER_IO.sceneBufferAddress);
  if(sc.terrainMaterialLayout == 0u || sc.materials == 0u)
    return 0.0;

  TerrainMaterialLayout lay = addrLoad<TerrainMaterialLayout>(sc.terrainMaterialLayout);
  if(lay.materialCount == 0u)
    return 0.0;
  uint32_t             flatId = terrainDefaultMaterialId(sc.terrainMaterialLayout, terrainType);
  TerrainMaterialEntry ent    = addrLoad<TerrainMaterialEntry>(lay.materialEntries, flatId);
  GltfShadeMaterial    mat    = addrLoad<GltfShadeMaterial>(sc.materials, ent.materialIndex);
  if(mat.displacementTexture.index < 0)
    return 0.0;

  uint                safe = min(uint(mat.displacementTexture.index), SHADER_IO.bindlessTextureCount - 1u);
  BindlessTextureSlot sl   = addrLoad<BindlessTextureSlot>(SHADER_IO.bindlessTextureSlotsAddress, safe);
  // The surface textures' tiling constant, which the tessellator's
  // displacement lookup does not apply; see the macro term below.  Measured
  // A/B (fixed walking-height views): dropping it sank pebble patches, grass and
  // slabs into the ground, because the ground bite was tuned around this field.
  // The band limit applies to the field actually sampled.
  float us = TERRAIN_MATERIAL_UV_SCALE;

  float       acc    = 0.0;
  float       wsum   = TERRAIN_DISP_MS_WEIGHT0 + TERRAIN_DISP_MS_WEIGHT1 + TERRAIN_DISP_MS_WEIGHT2;
  const float sc0[3] = {TERRAIN_DISP_MS_SCALE0, TERRAIN_DISP_MS_SCALE1, TERRAIN_DISP_MS_SCALE2};
  const float w0[3]  = {TERRAIN_DISP_MS_WEIGHT0, TERRAIN_DISP_MS_WEIGHT1, TERRAIN_DISP_MS_WEIGHT2};
  for(int i = 0; i < 3; ++i)
  {
    vec2  uv  = localXZ * sc0[i] * us;
    float lod = scatterDisplacementLod(sl.imageSlot, footprint * sc0[i] * us);
    vec4  t   = HEAP_TEX_SAMPLE_LOD_2D(sl.imageSlot, sl.samplerSlot, uv, lod);
    acc += TERRAIN_DISP_BASE_SCALE * (t.r - 0.5) * w0[i];
  }
  // Rock coarse octave, matching the tessellator: without it scattered objects
  // seat on the undisplaced rock and hover meters off a pushed-out cliff.
  float macroGain = terrainDispMacroGain(terrainType, normalUpAbs);
  float macro     = 0.0;
  if(macroGain > 0.0)
  {
    // No `us` here, unlike the octave loop above.  The tessellator samples
    // displacement through an IDENTITY uvTransform (buildTerrainMaterial never
    // assigns one to displacementTexture) and pre-scales worldPos itself, so the
    // extra TERRAIN_MATERIAL_UV_SCALE that loop applies puts it on a 3.33x
    // different field.  The ground bite is tuned around that discrepancy, so the
    // loop keeps it; the macro term matches the tessellator exactly.
    vec2  uvM  = localXZ * TERRAIN_DISP_ROCK_MACRO_SCALE;
    float lodM = scatterDisplacementLod(sl.imageSlot, footprint * TERRAIN_DISP_ROCK_MACRO_SCALE);
    vec4  tM   = HEAP_TEX_SAMPLE_LOD_2D(sl.imageSlot, sl.samplerSlot, uvM, lodM);
    macro      = macroGain * TERRAIN_DISP_BASE_SCALE * (tM.r - 0.5);
  }
  return acc / max(wsum, 1e-6) + macro;
}

// Four heightmap taps around `uv`, one per axis direction, each `offset`
// (in UV) away and clamped to the map: returns (left, right, down, up), i.e.
// (uv - (ox, 0), uv + (ox, 0), uv - (0, oy), uv + (0, oy)).  Feeds both the
// fixed-baseline terrain normal and the footprint-sized seating fit.
vec4 sampleHeightCross(vec2 uv, vec2 offset)
{
  float hL = HEAP_TEX_SAMPLE_2D(pc.heightMapTexSlot, pc.heightMapSamplerSlot,
                                clamp(uv - vec2(offset.x, 0.0), vec2(0.0, 0.0), vec2(1.0, 1.0)))
                 .r;
  float hR = HEAP_TEX_SAMPLE_2D(pc.heightMapTexSlot, pc.heightMapSamplerSlot,
                                clamp(uv + vec2(offset.x, 0.0), vec2(0.0, 0.0), vec2(1.0, 1.0)))
                 .r;
  float hD = HEAP_TEX_SAMPLE_2D(pc.heightMapTexSlot, pc.heightMapSamplerSlot,
                                clamp(uv - vec2(0.0, offset.y), vec2(0.0, 0.0), vec2(1.0, 1.0)))
                 .r;
  float hU = HEAP_TEX_SAMPLE_2D(pc.heightMapTexSlot, pc.heightMapSamplerSlot,
                                clamp(uv + vec2(0.0, offset.y), vec2(0.0, 0.0), vec2(1.0, 1.0)))
                 .r;
  return vec4(hL, hR, hD, hU);
}

COMPUTE_ENTRY(main, SCATTER_WORKGROUP_SIZE, 1, 1)
{
  uint32_t index = gl_GlobalInvocationID.x;

  // --- Pass 0: Clear bitmap + reset counter (claim table is persistent) ---
  if(PASS_ID == 0u)
  {
    uint32_t bitmapWords = (SHADER_IO.hashTableCapacity + 31u) / 32u;
    if(index >= bitmapWords)
      return;
    SHIO_STORE(U32Buffer, SHADER_IO.activeBitmap, index, 0u);
    if(index == 0u)
      SHIO_STORE(U32Buffer, SHADER_IO.scatterInstanceCount, 0, 0u);
    return;
  }

  // --- Pass 2: Cleanup — write removals only for stale slots (claimed, but not marked active this frame) ---
  if(PASS_ID == 2u)
  {
    if(index >= SHADER_IO.hashTableCapacity)
      return;
    // Skip empty slots — they never had a PTLAS instance
    if(SHIO_LOAD(U64Buffer, SHADER_IO.slotClaimTable, index) == SLOT_EMPTY)
      return;
    // Skip slots marked active this frame
    uint32_t word = index / 32u;
    uint32_t bit  = index % 32u;
    if((SHIO_LOAD(U32Buffer, SHADER_IO.activeBitmap, word) & (1u << bit)) != 0u)
      return;
    // Stale entry from a previous frame — evict and write removal
    SHIO_STORE(U64Buffer, SHADER_IO.slotClaimTable, index, SLOT_EMPTY);
    writeRemoval(SHADER_IO.baseUniqueInstanceIndex + index);
    return;
  }

  // --- Pass 1: Scatter — iterate grid cells, claim or re-claim stable slots ---
  uint32_t gridWidth = SHADER_IO.gridRadius * 2u + 1u;
  uint32_t gridCells = gridWidth * gridWidth;
  if(index >= gridCells)
    return;

  if(SHADER_IO.enabled == 0u || SHADER_IO.modelCount == 0u || SHADER_IO.hashTableCapacity == 0u)
    return;

  ivec2 baseCell = ivec2(floor(SHADER_IO.eyePosition.xz / SHADER_IO.cellSize));
  ivec2 offset   = ivec2(int32_t(index % gridWidth) - int32_t(SHADER_IO.gridRadius),
                         int32_t(index / gridWidth) - int32_t(SHADER_IO.gridRadius));
  ivec2 cell     = baseCell + offset;

  uint32_t seedB    = hash32(uvec3(uint32_t(cell.x) ^ 0x9E3779B9u, uint32_t(cell.y) ^ 0x85EBCA6Bu, SHADER_IO.seed));
  vec2     jitter   = vec2(randomFloat(seedB), randomFloat(seedB >> 8));
  vec2     worldXZ  = (vec2(cell) + jitter) * SHADER_IO.cellSize;
  vec3     worldPos = vec3(worldXZ.x, 0.0f, worldXZ.y);

  // The terrain maps are edge-clamped, so a cell past the map border would
  // otherwise spawn an object at the border height, floating over nothing.
  vec2 terrainHalfExtent = SHADER_IO.terrainSize * 0.5f;
  if(any(greaterThan(abs(worldXZ), terrainHalfExtent)))
    return;

  // XZ distance hard cutoff (cheap, before texture samples).  Foliage stops at
  // the scatter radius; props go on to propRadius.
  float distXZ  = length(worldPos.xz - SHADER_IO.eyePosition.xz);
  bool  farCell = distXZ > SHADER_IO.radius;
  if(distXZ > max(SHADER_IO.radius, SHADER_IO.propRadius))
    return;

  // Early spawn check without distance falloff. The threshold carries the
  // largest per-type multiplier times the trail-edge boost, so this prefilter
  // never rejects a candidate the re-tightened test below would accept.
  uint32_t seedA       = hash32(uvec3(uint32_t(cell.x), uint32_t(cell.y), SHADER_IO.seed));
  float    spawnChance = randomFloat(seedA);
  if(spawnChance > SHADER_IO.density * SCATTER_TRAIL_EDGE_BOOST * SHADER_IO.maxTypeDensityMultiplier)
    return;

  // Terrain type / model selection
  vec2 uv = (worldPos.xz + SHADER_IO.terrainSize * 0.5f) / SHADER_IO.terrainSize;
  uv      = clamp(uv, vec2(0.0f, 0.0f), vec2(1.0f, 1.0f));

  // Beyond the scatter radius most cells must go before the full selection: one
  // material tap gives the farthest any prop of this ground (or of the grass set
  // a trail verge may swap in) could reach at this frame's reach scale.
  if(farCell)
  {
    uint32_t farSlot = 0u;
    if(SHADER_IO.hasTerrainMaterialMap != 0u)
    {
      uint32_t raw = HEAP_UTEX_SAMPLE_2D(pc.materialMapTexSlot, pc.materialMapSamplerSlot, uv).r;
      farSlot      = min(raw & SCATTER_TERRAIN_TYPE_MASK, uint32_t(TERRAIN_TYPE_COUNT) - 1u) * SCATTER_MAX_VARIANTS
                + min((raw >> SCATTER_TERRAIN_VARIANT_SHIFT) & SCATTER_TERRAIN_VARIANT_MASK, SCATTER_MAX_VARIANTS - 1u);
    }
    float maxStaticReach = max(SHIO_LOAD(F32Buffer, SHADER_IO.slotPropReach, farSlot),
                               SHIO_LOAD(F32Buffer, SHADER_IO.slotPropReach, TERRAIN_TYPE_LOW_VEGETATION * SCATTER_MAX_VARIANTS));
    float reachK = SHADER_IO.projScaleY * SHADER_IO.viewportHeight / max(SHADER_IO.sizeCullPixels, 0.25) * SHADER_IO.reachScale;
    if(distXZ > min(maxStaticReach * reachK, SHADER_IO.propRadius))
      return;
  }

  uint32_t typeModelStart    = 0;
  uint32_t typeModelCount    = SHADER_IO.modelCount;
  float    typeCdfMax        = 0.0;
  float    densityMultiplier = 1.0;
  float    reachMultiplier   = 1.0;
  float    vergeEdge         = 1.0;  // >1 inside the trail verge

  if(SHADER_IO.hasTerrainMaterialMap != 0u)
  {
    uint32_t rawMaterial = HEAP_UTEX_SAMPLE_2D(pc.materialMapTexSlot, pc.materialMapSamplerSlot, uv).r;
    uint32_t terrainType = rawMaterial & SCATTER_TERRAIN_TYPE_MASK;
    terrainType          = min(terrainType, uint32_t(TERRAIN_TYPE_COUNT) - 1u);
    // The variant nibble selects the per-variant model list, so a model placed
    // on `rock` can differ across dry/wet/dirty rock.  Slots for variants
    // without their own model list are filled host-side with the type's
    // default run, so reading it is always safe.
    uint32_t variant = (rawMaterial >> SCATTER_TERRAIN_VARIANT_SHIFT) & SCATTER_TERRAIN_VARIANT_MASK;
    variant          = min(variant, SCATTER_MAX_VARIANTS - 1u);

    // A trail verge needs different models, not just more of them: the verge
    // borrows the lowVegetation model set, whose grass is tall enough to read
    // along a trail, instead of densifying the surrounding type's set.
    float edge = scatterTrailEdgeDensity(uv, terrainType);
    vergeEdge  = edge;
    if(edge > 1.0)
    {
      // Scale the swap with verge strength so the trail center keeps more of its
      // own character than the margins do.  Seeded off the cell with a different
      // constant than spawnChance so the two decisions stay decorrelated.
      float strength = (edge - 1.0) / max(SCATTER_TRAIL_EDGE_BOOST - 1.0, 1e-4);
      float pick     = randomFloat(hash32(uvec3(uint32_t(cell.x), uint32_t(cell.y), SHADER_IO.seed ^ 0x9E3779B9u)));
      if(pick < strength * SCATTER_VERGE_GRASS_SHARE)
      {
        terrainType = TERRAIN_TYPE_LOW_VEGETATION;
        variant     = 0u;
      }
    }

    uint32_t slot     = terrainType * SCATTER_MAX_VARIANTS + variant;
    // Straight from the buffer; see SCATTER_IO_*_OFFSET in scattered_objects_shaderio.h.
    typeModelStart    = addrLoadAt<uint32_t>(pc.ioAddress, SCATTER_IO_TYPE_MODEL_START_OFFSET + 4u * slot);
    typeModelCount    = addrLoadAt<uint32_t>(pc.ioAddress, SCATTER_IO_TYPE_MODEL_COUNT_OFFSET + 4u * slot);
    typeCdfMax        = addrLoadAt<float>(pc.ioAddress, SCATTER_IO_TYPE_CDF_MAX_OFFSET + 4u * slot);
    densityMultiplier = addrLoadAt<float>(pc.ioAddress, SCATTER_IO_TYPE_DENSITY_MULTIPLIER_OFFSET + 4u * slot);
    reachMultiplier   = addrLoadAt<float>(pc.ioAddress, SCATTER_IO_TYPE_REACH_MULTIPLIER_OFFSET + 4u * terrainType);
    // Deliberately allowed to push density * multiplier past 1.0: a verge that
    // saturates its cells is the intended look, so this overshoots the target.
    densityMultiplier *= edge;
  }
  else
  {
    typeModelStart    = addrLoadAt<uint32_t>(pc.ioAddress, SCATTER_IO_TYPE_MODEL_START_OFFSET);
    typeModelCount    = addrLoadAt<uint32_t>(pc.ioAddress, SCATTER_IO_TYPE_MODEL_COUNT_OFFSET);
    typeCdfMax        = addrLoadAt<float>(pc.ioAddress, SCATTER_IO_TYPE_CDF_MAX_OFFSET);
    densityMultiplier = 1.0;  // no terrain type here; slot 0 holds the water multiplier
  }

  // Re-tighten now that the real multiplier is known, so relaxing the prefilter
  // above does not push up to SCATTER_TRAIL_EDGE_BOOST times the candidates
  // through the footprint fit and the displacement taps. Distance and slope are
  // <= 1; clumping can only thin a cell from here, never lift it above
  // density * densityMultiplier.
  if(spawnChance > SHADER_IO.density * densityMultiplier)
    return;

  if(typeModelCount == 0u)
    return;

  uint32_t seedC      = hash32(uvec3(uint32_t(cell.x) ^ 0xC2B2AE35u, uint32_t(cell.y) ^ 0x27D4EB2Du, SHADER_IO.seed));
  uint32_t modelIndex = pickModelIndex(seedC, typeModelStart, typeModelCount, typeCdfMax);

  ScatteredObjectModel model = SHIO_LOAD(ScatteredObjectModelBuffer, SHADER_IO.models, modelIndex);
  // Decided here because the placement rules below all branch on it.
  bool isCliffProp = (model.flags & SCATTERED_MODEL_FLAG_CLIFF) != 0u;
  if(model.blasAddress == 0u)
    return;
  // Beyond the scatter radius only props are placed.  Tested before the clump
  // re-pick, which never crosses categories.
  if(farCell && (model.flags & SCATTERED_MODEL_FLAG_FOLIAGE) != 0u)
    return;

  // Clumping.  Foliage grows in patches and props come to rest in scatters,
  // but on very different scales, so the two categories get their own patch
  // size, strength and field seed.  Which category this cell drew is only
  // known after the pick above, hence the re-pick rather than a branch up
  // front.
  const uint32_t modelIsFoliage = model.flags & SCATTERED_MODEL_FLAG_FOLIAGE;
  const float    clumpSize      = modelIsFoliage != 0u ? SHADER_IO.foliageClumpSize : SHADER_IO.propClumpSize;
  const float    clumpStrength  = modelIsFoliage != 0u ? SHADER_IO.foliageClumpStrength : SHADER_IO.propClumpStrength;
  const uint32_t fieldSeed      = modelIsFoliage != 0u ? 0x5BF03635u : 0x9E3779B9u;

  float patchValue = 0.0;
  bool  clumpCell  = clumpStrength > 0.0;
  if(clumpCell)
  {
    patchValue = clumpPatchField(worldXZ, clumpSize, SHADER_IO.seed ^ fieldSeed);

    // A real patch of herbs is usually one species, and a scatter of stones
    // usually one kind of stone, so re-pick using a seed that is constant
    // across the patch.  If that pick crosses categories (foliage / prop /
    // cliff prop: isCliffProp above set the placement rules) the cell keeps
    // its own model, which just softens the effect.
    ivec2    patchCell       = ivec2(floor(worldXZ / max(clumpSize, 0.01)));
    uint32_t patchSeed       = hash32(uvec3(uint32_t(patchCell.x) ^ 0x68E31DA4u, uint32_t(patchCell.y) ^ 0xB5297A4Du,
                                            SHADER_IO.seed ^ fieldSeed ^ 0x1B56C4E9u));
    uint32_t patchModelIndex = pickModelIndex(patchSeed, typeModelStart, typeModelCount, typeCdfMax);
    ScatteredObjectModel patchModel = SHIO_LOAD(ScatteredObjectModelBuffer, SHADER_IO.models, patchModelIndex);
    const uint32_t categoryFlags = SCATTERED_MODEL_FLAG_FOLIAGE | SCATTERED_MODEL_FLAG_CLIFF;
    if(patchModel.blasAddress != 0u && (patchModel.flags & categoryFlags) == (model.flags & categoryFlags)
       && patchModel.footprintRadius <= SCATTER_CLUMP_MAX_FOOTPRINT)
    {
      modelIndex = patchModelIndex;
      model      = patchModel;
    }
  }

  float randScale  = randomFloat(seedC >> 8);
  float scaleRange = max(SHADER_IO.scaleVariance, 0.0f);
  float scale      = model.baseScale * mix(1.0f - scaleRange, 1.0f + scaleRange, randScale);
  scale            = max(0.01f, scale);

  // Early out on this instance's largest possible reach, before the height,
  // footprint-fit, displacement and contrast taps.  Everything below only
  // lowers the reach (slope scale <= 1, contrast grading <= 1, monotone clamp),
  // and at or beyond its reach the distance falloff is 0, so the spawn test
  // would reject the cell anyway.  The margin covers a cliff prop's bite moving
  // it sideways; spawnChance == 0 would pass that test, so it does here too.
  // Mostly matters for the props beyond the scatter radius: their ground's
  // slot-reach bound passes most cells, most of which hold small props.
  {
    float maxReachBound = (model.flags & SCATTERED_MODEL_FLAG_FOLIAGE) != 0u ? SHADER_IO.radius : max(SHADER_IO.radius, SHADER_IO.propRadius);
    float reachBound    = clamp((model.boundingRadius * scale * SHADER_IO.projScaleY * SHADER_IO.viewportHeight)
                                    / max(SHADER_IO.sizeCullPixels, 0.25) * reachMultiplier * SHADER_IO.reachScale,
                                min(SCATTER_REACH_MIN_METERS, SHADER_IO.radius), maxReachBound);
    if(distXZ - 1.0 > reachBound && spawnChance > 0.0)
      return;
  }

  // Sample terrain heightmap (heap-bound sampled image + sampler).
  float heightSample  = HEAP_TEX_SAMPLE_2D(pc.heightMapTexSlot, pc.heightMapSamplerSlot, uv).r;
  float terrainHeight = heightSample * SHADER_IO.terrainHeightScale;
  // Baked water surface height. Scattered props are small, so any standing
  // water at all removes them.
  float waterHeight = HEAP_TEX_SAMPLE_2D(pc.waterSurfaceTexSlot, pc.heightMapSamplerSlot, uv).r;
  if(terrainHeight <= waterHeight)
    return;

  // Terrain normal from heightmap gradients.  Same slot pair as above.
  vec2  texelSize     = 1.0 / max(SHADER_IO.terrainSize, vec2(1.0, 1.0));
  vec4  hCross        = sampleHeightCross(uv, texelSize);
  float hL            = hCross.x;
  float hR            = hCross.y;
  float hD            = hCross.z;
  float hU            = hCross.w;
  float dHdX          = (hR - hL) * SHADER_IO.terrainHeightScale * 0.5;
  float dHdZ          = (hU - hD) * SHADER_IO.terrainHeightScale * 0.5;
  vec3  terrainNormal = normalize(vec3(-dHdX, 1.0, -dHdZ));

  float slope = clamp(1.0 - terrainNormal.y, 0.0, 1.0);
  // Everything else shrinks as the ground steepens, on the reasoning that less
  // of it can lodge there.  A cliff prop is the opposite case -- the steepness
  // is the reason it exists -- so it keeps its size.
  float slopeScale = isCliffProp ? 1.0 : mix(1.0, 0.35, slope);
  scale            = max(0.01f, scale * slopeScale);

  // Footprint fit: the gradient above spans a fixed 2 m baseline, too coarse to
  // seat a small object, whose edges would float off any crest it straddles.
  // Re-sample at the object's own extent and seat it low (embedBelowGroundRatio
  // expects partial burial). `slope` stays on the coarse normal, since it gates
  // spawning and density and must not move where objects appear.
  float footprintRadius = max(model.footprintRadius * scale, 0.01);

  vec2  footprintUv = vec2(footprintRadius, footprintRadius) / max(SHADER_IO.terrainSize, vec2(1.0, 1.0));
  vec4  fCross      = sampleHeightCross(uv, footprintUv);
  float fL          = fCross.x;
  float fR          = fCross.y;
  float fD          = fCross.z;
  float fU          = fCross.w;

  // Seat against the local plane, not the raw minimum, which on any slope sinks
  // every object by ~footprintRadius * tan(slope). The mean of four symmetric
  // taps is the fitted plane's center value, so planar ground at any tilt sinks
  // nothing; min() with the center still drops objects into convex crests.
  // The gradient divides by the real span (2 * footprintRadius).
  float footprintSpan = 2.0 * footprintRadius;
  float fdHdX         = (fR - fL) * SHADER_IO.terrainHeightScale / footprintSpan;
  float fdHdZ         = (fU - fD) * SHADER_IO.terrainHeightScale / footprintSpan;
  vec3  fitNormal     = normalize(vec3(-fdHdX, 1.0, -fdHdZ));

  float planeCenter = 0.25 * (fL + fR + fD + fU);
  float fitHeight   = min(heightSample, planeCenter) * SHADER_IO.terrainHeightScale;

  // Lift onto the displaced surface, and re-derive the up vector from the
  // displaced gradient so position and orientation come from the same surface.
  uint32_t dispType = SHADER_IO.hasTerrainMaterialMap != 0u ?
                          min(HEAP_UTEX_SAMPLE_2D(pc.materialMapTexSlot, pc.materialMapSamplerSlot, uv).r & SCATTER_TERRAIN_TYPE_MASK,
                              uint32_t(TERRAIN_TYPE_COUNT) - 1u) :
                          uint32_t(TERRAIN_TYPE_GROUND);
  // Same slope ramp the tessellator uses, from the footprint-fitted normal, so an
  // instance lands on the surface the geometry actually has.
  float dispUp = abs(fitNormal.y);
  // The tessellator's vertex spacing here, which band-limits its displacement.
  // Measured from ITS eye, which differs from ours only while tessellation is
  // frozen.
  float tessDist      = length(vec3(worldXZ.x, fitHeight, worldXZ.y) - SHADER_IO.terrainTessViewPos);
  float dispFootprint = SHADER_IO.terrainTessRate > 0.0 ? max(tessDist / SHADER_IO.terrainTessRate, SHADER_IO.terrainMinEdgeLength) :
                                                          SHADER_IO.terrainMinEdgeLength;
  float dC            = scatterTerrainDisplacement(worldXZ, dispType, dispUp, dispFootprint);
  float dX            = scatterTerrainDisplacement(worldXZ + vec2(footprintRadius, 0.0), dispType, dispUp, dispFootprint);
  float dZ            = scatterTerrainDisplacement(worldXZ + vec2(0.0, footprintRadius), dispType, dispUp, dispFootprint);

  // The tessellator does `oPos += normal * disp`, so the VERTICAL rise at a
  // given XZ is disp * normal.y, not disp.  Using the undisplaced normal here
  // because that is the one the tessellator used when it displaced.
  fitHeight += dC * max(fitNormal.y, 0.1);

  // ...then bite in, to keep the residual on the buried side of correct.  Scaled
  // by the local displacement, so smooth ground is barely touched and chaotic
  // ground -- where our estimate is worst -- is bitten hardest.
  float bite = SCATTER_GROUND_BITE_BASE + SCATTER_GROUND_BITE_REL * footprintRadius + SCATTER_GROUND_BITE_DISP * abs(dC);
  bite = min(bite, min(SCATTER_GROUND_BITE_MAX, SCATTER_GROUND_BITE_SIZE * model.boundingRadius * scale));
  fitHeight -= bite;
  fdHdX += (dX - dC) / max(footprintRadius, 1e-4);
  fdHdZ += (dZ - dC) / max(footprintRadius, 1e-4);
  fitNormal = normalize(vec3(-fdHdX, 1.0, -fdHdZ));

  worldPos.y = fitHeight;

  if(isCliffProp)
  {
    // The footprint fit above seats an object on the plane through four taps
    // around it, which is meaningful on rolling terrain and meaningless on a
    // wall -- the taps there straddle tens of meters of drop.  Fall back to the
    // 2 m-baseline normal and re-take the bite along it, so the boulder is
    // lodged INTO the face instead of hanging off it.
    fitNormal       = terrainNormal;
    float cliffBite = SCATTER_CLIFF_BITE * model.boundingRadius * scale;
    worldPos.y += bite;  // undo the downward bite
    worldPos -= terrainNormal * cliffBite;
  }

  // Steepness cutoff (SCATTER_MAX_SLOPE, 57 deg).  The slope falloff below is
  // steep enough that density has thinned well before this point; a cutoff at
  // still-dense slope would draw a bare band along a contour wherever a bank
  // exceeds it.
  if(isCliffProp)
  {
    if(slope < SCATTER_CLIFF_MIN_SLOPE)
      return;
  }
  else if(slope > SCATTER_MAX_SLOPE)
  {
    return;
  }

  // 3D distance-based density falloff
  const float kFadeBandStart = 0.8;

  float distToEye = length(worldPos - SHADER_IO.eyePosition);

  // Grade the reach below by how much the object stands out from the ground beneath
  // it.  Size decides how big a departure would be; this decides whether anyone
  // would notice it.  The object's mean albedo comes free from the 1x1 mip of
  // its own base-color texture, and the ground's from the aerial albedo map.
  float contrastReach = 1.0;
  if(SHADER_IO.contrastReachStrength > 0.0 && model.baseColorTexSlot != 0xFFFFFFFFu && pc.albedoMapTexSlot != 0xFFFFFFFFu)
  {
    float objectLum =
        luminance709(HEAP_TEX_SAMPLE_LOD_2D(model.baseColorTexSlot, model.baseColorSamplerSlot, vec2(0.5, 0.5), 20.0).rgb);
    float groundLum = luminance709(HEAP_TEX_SAMPLE_LOD_2D(pc.albedoMapTexSlot, pc.albedoMapSamplerSlot, uv, 0.0).rgb);
    // Michelson contrast: a ratio, so it behaves the same in shadow and sun
    // rather than collapsing wherever the terrain happens to be dark.
    float contrast = abs(objectLum - groundLum) / max(objectLum + groundLum, 1e-3);
    contrastReach = mix(SCATTER_CONTRAST_REACH_MIN, 1.0, smoothstep(SCATTER_CONTRAST_LO, SCATTER_CONTRAST_HI, contrast));
    contrastReach = mix(1.0, contrastReach, clamp(SHADER_IO.contrastReachStrength, 0.0, 1.0));
  }

  // This instance's own reach, from its projected size (see
  // SCATTER_REACH_MIN_METERS), graded by contrast and scaled to fit the budget.
  // Everything downstream -- the density falloff, the inverted spawn cutoff, the
  // shrink-fade -- works in this normalized space, so each instance thins out
  // and shrinks away against ITS distance rather than one shared horizon.
  // Capped by the scatter radius for foliage and by propRadius for props.
  float maxReach = (model.flags & SCATTERED_MODEL_FLAG_FOLIAGE) != 0u ? SHADER_IO.radius : max(SHADER_IO.radius, SHADER_IO.propRadius);
  float reach    = clamp((model.boundingRadius * scale * SHADER_IO.projScaleY * SHADER_IO.viewportHeight)
                             / max(SHADER_IO.sizeCullPixels, 0.25) * reachMultiplier * contrastReach * SHADER_IO.reachScale,
                         min(SCATTER_REACH_MIN_METERS, SHADER_IO.radius), maxReach);

  float distFraction    = min(distToEye / reach, 1.0);
  float t               = max(distFraction - kFadeBandStart, 0.0) / (1.0 - kFadeBandStart);
  float distanceFalloff = 1.0 - t * t;
  // The slope * 2.2 steepening makes density thin across the range that
  // survives the cutoff, instead of sitting near 1.0 and then falling off a
  // cliff.  Steep ground should be sparse, not empty.
  // Same inversion as the scale for cliff props: the steep end is where they
  // belong, so the thinning that keeps ordinary props off banks must not apply.
  float slopeDensity = isCliffProp ? 1.0 : mix(1.0, 0.15, clamp(slope * 2.2, 0.0, 1.0));
  float clumping     = clumpCell ? clumpDensity(patchValue, clumpStrength) : 1.0;

  // A verge is a continuous strip, not a patchwork.  Clumping exists to leave
  // gaps, and the slope term drops to 0.15 on the banked sides of a trail --
  // between them they would eat most of what the boost places and leave the
  // band reading as scattered tufts.
  bool  inVerge    = vergeEdge > 1.0;
  float vergeSlope = inVerge ? mix(slopeDensity, 1.0, 0.8) : slopeDensity;
  float vergeClump = inVerge ? 1.0 : clumping;

  float spawnProbability = SHADER_IO.density * distanceFalloff * vergeSlope * densityMultiplier * vergeClump;
  if(spawnChance > spawnProbability)
    return;

  // Invert spawnProbability to get the distance at which this instance stops
  // spawning, so the scale-down below can shrink it as the camera approaches
  // that cutoff.  This MUST invert the same expression the test above used --
  // verge-adjusted slope and clumping included -- or a verge instance is
  // shrunk against a threshold it does not actually have.
  float terminalDistFraction =
      sqrt(1.0 - spawnChance / max(SHADER_IO.density * vergeSlope * densityMultiplier * vergeClump, 1e-6)) * (1.0 - kFadeBandStart)
      + kFadeBandStart;

  // Precise frustum culling with real Y position.  worldPos is the object's
  // *origin*, which sits on the ground, so every test here has to carry the
  // bounding radius or a plant whose base is off-screen loses its leaves too.
  vec4  clip        = mulMV(SHADER_IO.viewProjection, vec4(worldPos, 1.0));
  float worldRadius = model.boundingRadius * scale;

  // clip.w is the view-space depth.  Culling on `clip.w <= 0` alone would drop
  // anything whose origin crosses the eye plane even when it still has geometry
  // in front of the camera (nettles you are standing in would blink out as you
  // turn).  Only cull when the whole sphere is behind.
  if(clip.w + worldRadius <= 0.0)
    return;

  // Lateral tests divide by clip.w, so they are only meaningful once the
  // sphere is entirely in front of the eye plane.  A straddling object is
  // kept: it is by definition close enough to be on screen.
  if(clip.w > worldRadius)
  {
    float overscan = max(SHADER_IO.frustumOverscan, 1.0);
    // Project against the view depth (clip.w), not the 3D distance to the eye:
    // for an object out at the edge of a wide frustum distToEye is well past
    // the depth, which would shrink the margin exactly where it is needed most.
    float ndcRadius = (worldRadius / clip.w) * SHADER_IO.projScaleY;
    float ndcLimit  = overscan + ndcRadius;
    if(abs(clip.x) > clip.w * ndcLimit || abs(clip.y) > clip.w * ndcLimit || clip.z < -clip.w * ndcLimit)
      return;
  }

  float pixelDiameter = (model.boundingRadius * scale / max(distToEye, 0.001f)) * SHADER_IO.projScaleY * SHADER_IO.viewportHeight;
  if(pixelDiameter < SHADER_IO.minPixelSize)
    return;

  // Shrink toward nothing across the last scaleFadeBandWidth of the way to this
  // instance's own cutoff distance. The byte tops out at 254: cell (-1,-1) with
  // 255 would pack to SLOT_EMPTY in the claim table below.
  float    fadeBand        = max(SHADER_IO.scaleFadeBandWidth, 1e-3);
  uint32_t scaleU8         = uint32_t(clamp((terminalDistFraction - distFraction) / fadeBand, 0.0, 1.0) * 254.0);
  uint32_t previousScaleU8 = 0u;

  // Claim a stable slot via 64-bit hash table probing with exact cell coordinates,
  // so the PTLAS instance index stays put across frames. Bits 24..31 (cell.x sign
  // extension) carry the scale byte as payload: clear them before writing and
  // mask both sides when matching, or a cell would miss its own slot and flicker.
  // Safe while |cell.x| < 2^23: the terrain-extent test above bounds it by the
  // terrain half-extent over the cell size.
  const uint64_t kCellIdentityMask = 0xFFFFFFFF00FFFFFFull;
  uint64_t       cellId            = (packCellId(cell) & kCellIdentityMask) | (uint64_t(scaleU8) << 24);
  uint32_t       preferredSlot =
      hash32(uvec3(uint32_t(cell.x) ^ 0x55555555u, uint32_t(cell.y) ^ 0xAAAAAAAAu, 0u)) % SHADER_IO.hashTableCapacity;

  uint32_t claimedSlot = SHADER_IO.hashTableCapacity;
  bool     isReclaim   = false;
  for(uint32_t probe = 0; probe < 32; probe++)
  {
    uint32_t slot = (preferredSlot + probe) % SHADER_IO.hashTableCapacity;
    uint64_t prev = addrAtomicCompSwap64(SHADER_IO.slotClaimTable, slot * 8u, SLOT_EMPTY, cellId);
    if(prev == SLOT_EMPTY)
    {
      previousScaleU8 = scaleU8 ^ 0xFFu;
      claimedSlot     = slot;
      break;
    }
    if((prev & kCellIdentityMask) == (cellId & kCellIdentityMask))
    {
      previousScaleU8 = uint32_t((prev >> 24) & 0xFFu);
      claimedSlot     = slot;
      isReclaim       = true;
      // Store the new scale byte so the next frame compares against what the PTLAS holds.
      // Other probes match on kCellIdentityMask only, so swapping the payload is safe.
      if(previousScaleU8 != scaleU8)
        addrAtomicCompSwap64(SHADER_IO.slotClaimTable, slot * 8u, prev, cellId);
      break;
    }
  }
  if(claimedSlot >= SHADER_IO.hashTableCapacity)
    return;

  // Mark slot active in the bitmap
  uint32_t bitmapWord = claimedSlot / 32u;
  uint32_t bitmapBit  = claimedSlot % 32u;
  addrAtomicOr(SHADER_IO.activeBitmap, bitmapWord * 4u, 1u << bitmapBit);

  addrAtomicAdd(SHADER_IO.scatterInstanceCount, 0u, 1u);

  bool isFoliage = (model.flags & SCATTERED_MODEL_FLAG_FOLIAGE) != 0u;

  // The placement scale, before the distance fade: the lean below depends on
  // the object's aspect, which the fade must not change.
  float placementScale = scale;
  scale *= float(scaleU8) / 254.0;

  uint32_t instanceIndex = SHADER_IO.baseUniqueInstanceIndex + claimedSlot;

  // Object height above its footprint (boundingRadius is a 3D radius).
  float objH = sqrt(max(model.boundingRadius * placementScale * model.boundingRadius * placementScale - footprintRadius * footprintRadius, 0.0));

  // Ground blend, read by the hit shader (SCATTER_META_*, scene_shaderio.h).
  // Shrinking at full contrast is what makes a distant stone pop, so it first
  // takes on the ground's color, starting before the shrink band and done
  // shortly after the shrink starts.  `remaining` counts fade bands left to the
  // cutoff: > 1 before the shrink, 1..0 across it.
  float    remaining   = (terminalDistFraction - distFraction) / fadeBand;
  float    groundBlend = 1.0 - smoothstep(SCATTER_GROUND_FADE_END, SCATTER_GROUND_FADE_START, remaining);
  uint32_t blendU8     = uint32_t(clamp(groundBlend, 0.0, 1.0) * 255.0 + 0.5);

  // Contact band for props resting on the ground: where the ground plane sits
  // above the instance origin (the bite pushed the origin down) and how far up
  // the object the ground color creeps.  Foliage grows out of the ground rather
  // than sitting on it, and a cliff prop is bitten in along the face normal, so
  // neither has one.
  uint32_t contactOffsetCm = 0u;
  uint32_t contactHeightCm = 0u;
  if(!isFoliage && !isCliffProp)
  {
    float faded     = float(scaleU8) / 254.0;
    contactOffsetCm = uint32_t(clamp(bite * 100.0 + 0.5, 0.0, 255.0));
    float band      = min(SCATTER_CONTACT_HEIGHT_BASE + SCATTER_CONTACT_HEIGHT_REL * objH, SCATTER_CONTACT_HEIGHT_MAX);
    contactHeightCm = uint32_t(clamp(band * faded * 100.0 + 0.5, 0.0, 255.0));
  }
  uint32_t scatterMeta = (blendU8 << SCATTER_META_GROUND_BLEND_SHIFT) | (contactOffsetCm << SCATTER_META_CONTACT_OFFSET_SHIFT)
                         | (contactHeightCm << SCATTER_META_CONTACT_HEIGHT_SHIFT);

  // Re-claimed static instances already have correct data in the PTLAS, unless
  // it was rebuilt or the placement changed (forceRewrite), the fade moved, or
  // the drawn ground under them did: the displacement is band-limited by
  // distance, so the seat drifts as the camera moves.  Foliage must always write
  // because the wind animation changes every frame.
  if(isReclaim && !isFoliage && (previousScaleU8 == scaleU8) && SHADER_IO.forceRewrite == 0u)
  {
    // A prop's previousTransform is its current transform (it never animates),
    // so the stored metadata holds its last seat.
    PerInstanceIndexMetadata stored = addrLoad<PerInstanceIndexMetadata>(SHADER_IO.perInstanceIndexMetadata, instanceIndex);
    if((stored.partitionIndex_flags & 0x00FFFFFFu) == scatterMeta
       && abs(stored.previousTransform.c[1].w - worldPos.y) < SCATTER_SEAT_REWRITE_EPS)
      return;
  }

  // Tangent basis from the footprint-fitted normal, leaned back toward vertical
  // by the amount appropriate to what this instance is (SCATTER_*_UPRIGHT), and
  // gated on the object's ASPECT rather than on the foliage flag alone.
  //
  // These are rigid meshes, so a vertical instance keeps its base plane
  // horizontal.  A wide flat patch therefore has to conform: an angular error
  // of eps over half-width r lifts its edge by r*sin(eps), so a 0.5 m patch left
  // 15 deg off the surface protrudes 13 cm and a row of them reads as a shelf.
  // A tall narrow tuft has almost no width to lever with and looks wrong growing
  // sideways, so it wants the opposite.  Foliage-ness does not predict which is
  // which -- grass patches and grass tufts are both foliage.
  float wideness = footprintRadius / max(objH, 0.02);     // >1 = wider than tall
  float slim     = 1.0 - smoothstep(0.6, 1.2, wideness);  // 1 = tall/narrow, 0 = flat/wide
  // No slope term: protrusion is r*sin(eps), so it scales with WIDTH, and `slim`
  // already zeroes the lean for anything wide.  A narrow tuft has almost no r to
  // lever with, so it can keep standing upright however steep the ground -- which
  // is also what real grass does.
  float upright = (isFoliage ? SCATTER_FOLIAGE_UPRIGHT : SCATTER_PROP_UPRIGHT) * slim;
  vec3  up      = normalize(mix(fitNormal, vec3(0.0, 1.0, 0.0), upright));
  uint32_t seedYaw = hash32(uvec3(uint32_t(cell.x) ^ 0xD1B54A35u, uint32_t(cell.y) ^ 0x94D049BBu, SHADER_IO.seed ^ modelIndex));
  float yaw          = randomFloat(seedYaw) * (2.0 * M_PI);
  vec3  worldForward = normalize(vec3(cos(yaw), 0.0, sin(yaw)));
  // up.y > 0 (both ground normals lean toward +Y) and worldForward is level,
  // so the cross product never vanishes.
  vec3  right        = normalize(cross(worldForward, up));
  vec3 forward = normalize(cross(up, right));

  // Basis vectors go in the COLUMNS, so each transform row is a ROW of the
  // row-major 3x4 the TLAS expects -- the same packing aircraft_dx12.cpp does
  // (transform0 = {m[0][0], m[1][0], m[2][0], m[3][0]}, a row gathered across
  // glm's columns).
  //
  // Writing right/up/forward straight into the three rows would make them rows,
  // which for an orthonormal basis is the INVERSE rotation.  That error is
  // invisible on level ground, where the basis is symmetric (right = (-s,0,c),
  // up = (0,1,0), forward = (c,0,s) transposes to itself), and only appears once
  // `up` leaves vertical: 16 deg on a 20 deg slope, 28 deg by 45 deg.
  mat3x4 transform = mat3x4Cols(vec4(right.x * scale, up.x * scale, forward.x * scale, worldPos.x),
                                vec4(right.y * scale, up.y * scale, forward.y * scale, worldPos.y),
                                vec4(right.z * scale, up.z * scale, forward.z * scale, worldPos.z));

  // Pose the renderer will treat as "where this instance was last frame".
  // Props never animate, so for them it is simply the current transform; the
  // foliage branch below overwrites it once it knows last frame's rotation.
  mat3x4 previousTransform = transform;

  // Foliage wind animation — supports both the random breeze and wind
  // simulation modes, matching the forest system's root-bone behavior.
  if(isFoliage)
  {
    uint32_t h   = hash32(uvec3(uint32_t(cell.x) ^ 0x1234u, uint32_t(cell.y) ^ 0x5678u, SHADER_IO.seed));
    float    rr0 = float(h & 0xFFFFu) / 65536.0;
    float    rr1 = float(h >> 16) / 65536.0;
    float    rr3 = (rr0 + rr1) * 0.5;
    if(rr0 == 0.0 && rr1 == 0.0)
      rr0 = 1.0;

    vec3  swayAxis  = vec3(0.0, 0.0, 0.0);
    float swayAngle = 0.0;

    if(SHADER_IO.windMode == WIND_MODE_SIMULATION && SHADER_IO.sceneBufferAddress != 0u)
    {
      Scene scene = addrLoad<Scene>(SHADER_IO.sceneBufferAddress);

      // Sample wind velocity at this object's world position
      vec2 planePos = worldPos.xz + vec2(scene.sceneSize.x, scene.sceneSize.y) * 0.5;
      planePos /= vec2(scene.sceneSize.x, scene.sceneSize.y);
      vec2 gridPos = planePos * vec2(SHADER_IO.windResolutionX, SHADER_IO.windResolutionZ);
      gridPos      = clamp(gridPos, vec2(0, 0), vec2(SHADER_IO.windResolutionX - 1, SHADER_IO.windResolutionZ - 1));

      // The cell the forest root bone reads (getPlantDeflectionAtRoot in
      // forest_shaderio.h): the cell at or below, clamped to the grid by the shared
      // rule in scene/wind_grid.h.
      uvec2    windRes  = uvec2(SHADER_IO.windResolutionX, SHADER_IO.windResolutionZ);
      uint32_t airCoord = windGridCellIndex(ivec2(gridPos), windRes);

      vec2 windWorld = vec2(0.0, 0.0);
      if(scene.plantDeflection != 0u)
      {
        windWorld.x = SHIO_LOAD(F32Buffer, scene.plantDeflection, 4 * airCoord + 0);
        windWorld.y = SHIO_LOAD(F32Buffer, scene.plantDeflection, 4 * airCoord + 1);
      }
      else if(scene.airVelocity != 0u)
      {
        windWorld.x = SHIO_LOAD(F32Buffer, scene.airVelocity, 4 * airCoord + 0);
        windWorld.y = SHIO_LOAD(F32Buffer, scene.airVelocity, 4 * airCoord + 2);
      }

      float windMagnitude = length(windWorld);
      float windInfluence = getWindInfluence(windMagnitude);

      // Root-bone trunk parameters: slow period, clamped amplitude
      float period = 6.0 + rr3 * 3.0;
      float phase  = (rr0 + rr1) * M_PI;
      float sway   = getSwayWave(SHADER_IO.timeMs, period, phase);

      float amplitude = 0.082 * windInfluence;

      // Sway axis: perpendicular to the wind in the XZ plane, or a fixed
      // per-instance axis derived from its yaw when there is no wind.
      vec3 defaultAxis = vec3(sin(yaw), 0.0, cos(yaw));

      float leanAngle = 0.0;
      if(windMagnitude > 0.001)
      {
        vec2 windDir = windWorld / windMagnitude;
        swayAxis     = normalize(vec3(windDir.y, 0.0, -windDir.x));
        leanAngle    = windInfluence * 0.05;
      }
      else
      {
        swayAxis = normalize(defaultAxis);
      }

      swayAngle = clamp(sway * amplitude + leanAngle, -0.3, 0.3);
    }
    else
    {
      // Random breeze mode
      float animTime      = 10.0 * SHADER_IO.timeMs / 1000.0;
      float windStr       = SHADER_IO.windStrength;
      float amplitude     = windStr * 0.1 * 1.0 / 100.0;
      float amplitudeDamp = min(0.9, 1.0 - clamp(windStr / 200.0, 0.0, 1.0));
      amplitude *= 1.0 - amplitudeDamp;

      swayAxis  = normalize(vec3(rr0, 0.0, rr1));
      swayAngle = amplitude * sin(animTime * rr3 + rr3 * M_PI);
    }

    // Player wake, combined with the wind sway as rotation *vectors* so the
    // 0.3 rad clamp below bounds the total -- two separately clamped rotations
    // could reach nearly twice that. These models have no skeleton, so there is
    // no depth gate and no chain to spread the bend over.
    vec3 rotationVector = normalize(swayAxis) * swayAngle;

    // Multi-plant "patch" assets bake several plants around one origin, so a
    // single rigid rotation tilts the whole patch like a board instead of
    // parting its blades. Wider models are those; see
    // PlayerWakeTracker::groundCoverMaxFootprint for the measured cutoff.
    bool isRigidPatch = model.footprintRadius > SHADER_IO.playerWakeMaxPatchFootprint;

    if(!isRigidPatch && SHADER_IO.playerWake.pointCount != 0u && SHADER_IO.playerWake.strength > 0.0)
    {
      // Ground cover is the most numerous thing in the scene, so the early-out
      // is a cheap expanded-box test rather than a full bounds overlap.
      vec3 reach = vec3(model.boundingRadius * scale, model.boundingRadius * scale, model.boundingRadius * scale);
      if(all(greaterThanEqual(worldPos + reach, SHADER_IO.playerWake.aabbMin))
         && all(lessThanEqual(worldPos - reach, SHADER_IO.playerWake.aabbMax)))
      {
        // Tested as an upright segment, not a point: a fern's origin is on the
        // ground while the fronds being brushed are at knee height.
        //
        // Height comes from boundingRadius with footprintRadius taken out of
        // it, because boundingRadius is a 3D radius and on a wide flat plant is
        // dominated by width -- which would put the "top" of something
        // ankle-deep at head height.
        float horizontal = min(model.footprintRadius, model.boundingRadius);
        float clumpHeight = sqrt(max(model.boundingRadius * model.boundingRadius - horizontal * horizontal, 0.0)) * scale;

        vec3 wakeBase = worldPos;
        vec3 wakeTop  = worldPos + up * clumpHeight;

        PlayerWakeAccumulator acc = playerWakeBegin();

        for(uint32_t wi = 0u; wi < SHADER_IO.playerWake.pointCount; wi++)
        {
          // `radius` is the ellipsoid's horizontal semi-axis, so scaling it
          // alone widens the contact volume without raising it.
          PlayerWakePoint wp = addrLoadAt<PlayerWakePoint>(pc.ioAddress, SCATTER_IO_WAKE_POINTS_OFFSET + SCATTER_IO_WAKE_POINT_STRIDE * wi);
          wp.radius *= SHADER_IO.playerWakeGroundRadiusScale;

          acc = playerWakeAccumulate(acc, wp, wakeBase, wakeTop, SHADER_IO.playerWake.recoveryFrequency,
                                     SHADER_IO.playerWake.recoveryDamping, SHADER_IO.playerWake.overshoot);
        }

        {
          vec3  push          = playerWakeResolve(acc);
          vec2  pushXZ        = push.xz;  // Clumps bend sideways; vertical push is dropped.
          float pushMagnitude = length(pushXZ);

          if(pushMagnitude > 1e-4)
          {
            vec2 pushDir = pushXZ / pushMagnitude;
            // Same axis construction and sign convention as the wind lean
            // above, so a positive angle bends along the push.
            vec3  pushAxis  = normalize(vec3(pushDir.y, 0.0, -pushDir.x));
            float pushAngle = min(pushMagnitude * SHADER_IO.playerWake.strength * SHADER_IO.playerWakeGroundScale,
                                  SHADER_IO.playerWake.maxPushAngle * SHADER_IO.playerWakeGroundScale);
            rotationVector += pushAxis * pushAngle;
          }
        }
      }
    }

    float combinedAngle = length(rotationVector);
    if(combinedAngle > 1e-6)
    {
      swayAxis  = rotationVector / combinedAngle;
      swayAngle = min(combinedAngle, 0.3);
    }
    else
    {
      swayAxis  = vec3(0.0, 1.0, 0.0);
      swayAngle = 0.0;
    }

    // Rebuild last frame's pose before overwriting the transform, so this
    // foliage reports real world-space motion.
    //
    // Storing the *current* transform as the previous one would make
    // worldspaceMotion (raytrace_forest_utils.h) come out as exactly zero and
    // leave DLSS treating bending geometry as static -- tolerable for a slow
    // wind sway, not for the much faster shove of the player wake.
    //
    // Only the rotation changes between frames -- the translation, scale and
    // terrain-aligned basis are all static per instance -- so replaying last
    // frame's rotation on this frame's base transform reproduces the previous
    // pose. Any scale change (the LOD fade band) is ignored, which is a
    // sub-frame error on a value that moves slowly by construction.
    vec3 baseRow0 = transform.c[0].xyz;
    vec3 baseRow1 = transform.c[1].xyz;
    vec3 baseRow2 = transform.c[2].xyz;

    // Apply rotation to the 3x3 part, preserving .w translation
    mat3 rot = scatterRotationMatrix(normalize(swayAxis), swayAngle);

    transform.c[0].xyz = mulVM(baseRow0, rot);
    transform.c[1].xyz = mulVM(baseRow1, rot);
    transform.c[2].xyz = mulVM(baseRow2, rot);

    // A slot that was not reclaimed has no history: the instance appeared this
    // frame, and reporting motion for it would streak it in from wherever the
    // slot's previous tenant stood.
    if(isReclaim && SHADER_IO.playerWakePrevRotation != 0ull)
    {
      vec3 stored = vec3(SHIO_LOAD(F32Buffer, SHADER_IO.playerWakePrevRotation, 4 * claimedSlot + 0),
                         SHIO_LOAD(F32Buffer, SHADER_IO.playerWakePrevRotation, 4 * claimedSlot + 1),
                         SHIO_LOAD(F32Buffer, SHADER_IO.playerWakePrevRotation, 4 * claimedSlot + 2));

      float prevAngle            = length(stored);
      vec3  prevAxis             = (prevAngle > 1e-6) ? (stored / prevAngle) : vec3(0.0, 1.0, 0.0);
      mat3  prevRot              = scatterRotationMatrix(prevAxis, prevAngle);
      previousTransform.c[0].xyz = mulVM(baseRow0, prevRot);
      previousTransform.c[1].xyz = mulVM(baseRow1, prevRot);
      previousTransform.c[2].xyz = mulVM(baseRow2, prevRot);
    }
    else
    {
      previousTransform = transform;
    }

    if(SHADER_IO.playerWakePrevRotation != 0ull)
    {
      vec3 currentRotation = normalize(swayAxis) * swayAngle;
      SHIO_STORE(F32Buffer, SHADER_IO.playerWakePrevRotation, 4 * claimedSlot + 0, currentRotation.x);
      SHIO_STORE(F32Buffer, SHADER_IO.playerWakePrevRotation, 4 * claimedSlot + 1, currentRotation.y);
      SHIO_STORE(F32Buffer, SHADER_IO.playerWakePrevRotation, 4 * claimedSlot + 2, currentRotation.z);
    }
  }

  // DLSS motion vectors: previousTransform is what the renderer treats as "last
  // frame's world position" -- the current transform for props, which never
  // move, and the replayed last-frame rotation for foliage (above).
  PerInstanceIndexMetadata metadata;
  uint32_t                 flags = INSTANCE_FLAG_TERRAIN_ALBEDO_TINT;

  // Props are solid, scattered foliage is neither solid nor bulky: the player
  // probe traces the solid bit, so ferns and grass clumps must not read as
  // ledges, and the aircraft probe traces the bulky bit, so a craft must still
  // be able to set down in a meadow instead of hovering on a grass blade. Rays
  // that matter for shading are unaffected -- they cull on 0xFF / 0xFE, which
  // still matches bits 3..6.  See renderer/raytrace_cull_mask.h.
  const uint32_t scatterInstanceMask = isFoliage ? RT_INSTANCE_MASK_GROUND_COVER : RT_INSTANCE_MASK_DEFAULT;

  if(isReclaim)
  {
    metadata = addrLoad<PerInstanceIndexMetadata>(SHADER_IO.perInstanceIndexMetadata, instanceIndex);
  }
  else
  {
    metadata.instanceForestPlantIndex_updated = 0x7FFFFFFF;
    metadata.packedPixelCounters              = 0u;
  }

  metadata.previousTransform = previousTransform;

  // Scatter always lives in the global partition, so the 24-bit partition field
  // carries the ground-blend data instead (SCATTER_META_*).
  metadata.partitionIndex_flags = scatterMeta | (flags << 24);

  if(SHADER_IO.useRegularTlas != 0u && SHADER_IO.tlasInstanceDescriptors != 0u)
  {
    TlasInstanceDesc instanceDesc = makeTlasInstanceDesc(transform, model.instanceID, scatterInstanceMask, SHADER_IO.hitGroupIndex,
                                                         TLAS_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE, model.blasAddress);
    addrStore<TlasInstanceDesc>(SHADER_IO.tlasInstanceDescriptors, instanceIndex, instanceDesc);
    metadata.instanceWriteIndex_lod = 0 | (INSTANCE_LOD_SCATTERED << 24);
  }
  else
  {
    uint32_t           writeOffset = addrAtomicAdd(SHADER_IO.writeInstancesCounterAddress, 0u, 1u);
    PtlasWriteInstance instance    = makePtlasWriteInstance(transform, model.instanceID, scatterInstanceMask,
                                                            SHADER_IO.hitGroupIndex, PTLAS_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE,
                                                            instanceIndex, PTLAS_PARTITION_INDEX_GLOBAL, model.blasAddress);
    addrStore<PtlasWriteInstance>(SHADER_IO.writeInstances, writeOffset, instance);
    metadata.instanceWriteIndex_lod = writeOffset | (INSTANCE_LOD_SCATTERED << 24);
  }
  addrStore<PerInstanceIndexMetadata>(SHADER_IO.perInstanceIndexMetadata, instanceIndex, metadata);
}
