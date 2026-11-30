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

// Scattered-object instance shader I/O (decorative props, scattered foliage,
// rocks, etc. that orbit the camera in a stable hash-grid pattern).
//
// CPU producer / dispatcher: src/scene/scattered_objects_dx12.cpp.
//   - Owns the model table, claim-table, scatter-instance counter and
//     per-frame ScatteredObjectsShaderIO upload.
//   - Dispatches shaders/scene/scattered_objects_write_instances.comp.hlsl
//     three times per frame (passId 0 = clear bitmap, 1 = scatter,
//     2 = cleanup of stale slots).
#ifndef SCATTERED_OBJECTS_SHADERIO_H
#define SCATTERED_OBJECTS_SHADERIO_H

#include "terrain/terrain_type_defs.h"

#ifndef __cplusplus
#include "scene/scene_shaderio.h"
#include "shaderio_core.h"
#include "scene/player_wake_shaderio.h"
#define INLINE
#else
#include <cstddef>
#include <glm/glm.hpp>
#include "scene/player_wake_shaderio.h"
using namespace glm;
using namespace player_wake_shaderio;
#define INLINE inline
namespace scattered_objects_shaderio {
#endif

// The terrain material map packs type and variant into one 8-bit id, built by
// TerrainDx12::resolvePerCellMaterialIds (layout in terrain_type_defs.h), so both
// come from a single sample of the material map.
static const uint32_t SCATTER_TERRAIN_TYPE_MASK     = (1u << TERRAIN_MATERIAL_TYPE_BITS) - 1u;
static const uint32_t SCATTER_TERRAIN_VARIANT_SHIFT = TERRAIN_MATERIAL_TYPE_BITS;
static const uint32_t SCATTER_TERRAIN_VARIANT_MASK  = (1u << (8u - TERRAIN_MATERIAL_TYPE_BITS)) - 1u;
// Matches the 16-material cap in TerrainDx12 (materialCount = min(materials.size(), 16)).
static const uint32_t SCATTER_MAX_VARIANTS       = 16u;
static const uint32_t SCATTER_TYPE_VARIANT_SLOTS = TERRAIN_TYPE_COUNT * SCATTER_MAX_VARIANTS;

// Workgroup width of scattered_objects_write_instances.comp.hlsl; the host
// divides its three dispatch counts by it.
static const uint32_t SCATTER_WORKGROUP_SIZE = 256u;

// Per-model data used by the scatter instance writer.
// Bit flags for ScatteredObjectModel::flags
static const uint32_t SCATTERED_MODEL_FLAG_FOLIAGE = 1u;  // wind-animated foliage
// Lodged in a cliff face rather than resting on walkable ground.  The terrain is
// a heightfield, so it cannot describe an overhang at all -- one XZ column has
// one height.  An instance has no such limit: it is independent geometry, so it
// can hang over and can be any size.
static const uint32_t SCATTERED_MODEL_FLAG_CLIFF = 2u;

// Steepness cutoff for ordinary scatter, as 1 - normal.y.  0.45 is 57 deg:
// past the ~34 deg repose angle of loose sand, but not past what a lodged
// stone, a root or a grass tuft holds on to.
static const float SCATTER_MAX_SLOPE = 0.45f;
// Cliff props are the inverse of every other scatter rule: they belong ONLY
// where the ground is too steep for anything else to hold.  0.42 is ~55 deg,
// just under the SCATTER_MAX_SLOPE cutoff that rejects everything else, so the
// two classes meet without leaving a bare band between them.
static const float SCATTER_CLIFF_MIN_SLOPE = 0.42f;
// How far into the face to bury one, as a fraction of its bounding radius.
// Along the FACE NORMAL, not down: on a vertical wall "down" runs parallel to
// the surface and buries nothing.
static const float SCATTER_CLIFF_BITE = 0.35f;

// --- Per-instance reach ---------------------------------------------------
//
// One cull distance for every model is what makes large objects pop.  At the
// cut a boulder still covers many pixels, so its removal is plainly visible,
// while a pebble at the same distance has been sub-pixel for a long while and
// nobody would have noticed it go.
//
// The plant LODs already solve this: forest_3_register_plants divides the
// distance by the plant's own size, so a bigger plant switches later.  Applying
// the same rule here gives every instance a reach derived from its PROJECTED
// size, so boulder and pebble alike fade out at the same APPARENT size, and the
// existing shrink-fade then carries each one away at its own distance.
//
// The reach is capped by the scatter radius, so this can only ever place FEWER
// instances than a flat radius would -- which is what pays for a larger radius.
// The floor keeps small props from vanishing under your feet if the pixel
// target is set aggressively.
static const float SCATTER_REACH_MIN_METERS = 12.0f;

// How far reach is cut for an object that matches the ground it stands on.
// Size says how BIG a departure is; contrast says how VISIBLE it is.  A pale
// boulder on dark loam is caught by the eye long after a gray one on gray
// scree, so spending equal distance on both wastes the budget on the object
// nobody can see.  Applied as a multiplier <= 1, so like the per-type control
// this can only give budget back.
static const float SCATTER_CONTRAST_REACH_MIN = 0.55f;
// Michelson contrast between object and ground luminance, below/above which the
// cut is full/absent.  0.30 is roughly a 2:1 luminance ratio.
static const float SCATTER_CONTRAST_LO = 0.02f;
static const float SCATTER_CONTRAST_HI = 0.30f;

struct ScatteredObjectModel
{
  uint64_t blasAddress;  // BLAS GPU virtual address, copied verbatim into the instance record

  uint32_t instanceID;
  uint32_t flags;

  // Heap slots of the model's base-color texture.  Read at a high LOD, so the
  // fetch lands on the 1x1 mip and returns the model's mean albedo for free --
  // no CPU-side texture analysis, and it tracks the asset automatically.
  uint32_t baseColorTexSlot;
  uint32_t baseColorSamplerSlot;

  float boundingRadius;
  float baseScale;
  // Horizontal (XZ) extent about the origin, in model units.  Distinct from
  // boundingRadius, which is a 3D radius and on a tall plant is dominated by
  // height -- useless as a ground footprint.
  float footprintRadius;
  uint32_t pad0;  // keeps the stride a multiple of the uint64 alignment
};
#ifdef __cplusplus
static_assert(sizeof(ScatteredObjectModel) == 40, "ScatteredObjectModel stride must match HLSL");
#endif

#ifndef __cplusplus
BUFFER_REF_DECL(ScatteredObjectModel);
#endif

// Shader IO parameters for scattered object instance writing.
struct ScatteredObjectsShaderIO
{
  vec3  eyePosition;
  float radius;

  uint64_t writeInstances;
  uint64_t writeInstancesCounterAddress;
  uint64_t perInstanceIndexMetadata;
  uint64_t models;
  uint64_t modelCdf;
  uint64_t scatterInstanceCount;

  uint32_t modelCount;
  uint32_t baseUniqueInstanceIndex;
  uint32_t gridRadius;
  uint32_t seed;

  float cellSize;
  float density;
  float minPixelSize;
  float projScaleY;

  // Target on-screen diameter, in the same pixel units as minPixelSize, at
  // which an instance has finished fading out.  Drives the per-instance reach.
  float sizeCullPixels;

  // 0 disables the object-vs-ground contrast grading entirely; 1 applies it in
  // full.  See SCATTER_CONTRAST_REACH_MIN.
  float contrastReachStrength;

  // Global multiplier on every instance's reach, driven host-side from the
  // instance count the previous frame actually produced.  sizeCullPixels and the
  // per-type / contrast multipliers decide the RELATIVE reach of each object;
  // this decides the overall scale, so the budget gets used whatever the model
  // mix, density or field of view happen to be.
  float reachScale;

  // Per terrain type, scales that reach.  Distance budget is not worth the same
  // everywhere: a prop on open ground or along a road is read against a long
  // view and wants to carry, while ground cover on the vegetation types is a
  // texture you stand in and does not need to survive to the horizon.  Clamped
  // to <= 1 host-side so it can only ever spend LESS than the solved budget.
  float terrainTypeReachMultiplier[TERRAIN_TYPE_COUNT];

  float    viewportHeight;
  float    scaleVariance;
  uint32_t hitGroupIndex;
  uint32_t enabled;

  vec2  terrainSize;
  float terrainHeightScale;
  float frustumOverscan;

  mat4 viewProjection;

  // Regular TLAS path (same buffer/count as PTLAS global partition)
  uint64_t tlasInstanceDescriptors;

  // Persistent hash table for stable slot assignment.
  // Each slot stores a packed uint64 cell ID: cellX in bits 0..23, the fade-scale
  // byte in 24..31 (masked out when matching), cellY in the high 32; see the
  // claim in scattered_objects_write_instances.comp.hlsl.
  // Sentinel = 0xFFFFFFFFFFFFFFFF. Capacity is hashTableCapacity, twice the instance budget.
  uint64_t slotClaimTable;

  // Bitmap tracking which hash table slots are active this frame (1 bit per slot).
  uint64_t activeBitmap;

  // Per-slot rotation vector (axis * angle) written last frame, so foliage can
  // report real world-space motion.
  //
  // Without it the pass would store the *current* transform into
  // PerInstanceIndexMetadata::previousTransform, making worldspaceMotion come
  // out as exactly zero -- DLSS would then treat bending geometry as static and
  // smear it. A whole second transform per instance would grow that metadata
  // struct by 75% (it is exactly 64 bytes with no padding) across every
  // instance in the scene; keying off the scatter slot instead costs 16 bytes
  // per slot, and only scattered objects have slots.
  //
  // Keyed on the slot rather than the instance because slot identity is what
  // guarantees frame-to-frame continuity: `isReclaim` means the same cell
  // re-took the same slot, so the stored rotation genuinely belongs to this
  // object. A freshly claimed slot has no history and reports no motion.
  uint64_t playerWakePrevRotation;

  uint32_t useRegularTlas;
  uint32_t hashTableCapacity;

  // Per (terrain type, material variant) model ranges within the models/CDF
  // buffers, indexed as `terrainType * SCATTER_MAX_VARIANTS + variant`.  Models
  // are laid out as contiguous blocks per slot.  Variants with no dedicated
  // manifest entry are resolved host-side to point at their type's default run,
  // so the shader never needs a fallback path.
  uint32_t terrainTypeModelStart[SCATTER_TYPE_VARIANT_SLOTS];
  uint32_t terrainTypeModelCount[SCATTER_TYPE_VARIANT_SLOTS];
  float    terrainTypeCdfMax[SCATTER_TYPE_VARIANT_SLOTS];
  float    terrainTypeDensityMultiplier[SCATTER_TYPE_VARIANT_SLOTS];

  uint32_t hasTerrainMaterialMap;

  float timeMs;        // animation time in milliseconds
  float windStrength;  // wind strength scalar (used for WIND_MODE_RANDOM_BREEZE)

  uint32_t windMode;  // WIND_MODE_* (scene/plant_sway.h)
  uint32_t windResolutionX;

  uint32_t windResolutionZ;
  // max(1, largest terrainTypeDensityMultiplier): the spawn prefilter's bound.
  float maxTypeDensityMultiplier;

  uint64_t sceneBufferAddress;  // address of Scene struct (for wind sim airVelocity/plantDeflection)

  // Bindless texture slot table (Renderer::m_rtBindlessTextureSlotsBuffer), the
  // same one the terrain pass gets.  Needed to sample a terrain material's
  // displacement map so instances can be seated on the DISPLACED surface rather
  // than the base heightmap -- see scatterTerrainDisplacement() in
  // scattered_objects_write_instances.comp.hlsl.
  uint64_t bindlessTextureSlotsAddress;
  uint32_t bindlessTextureCount;
  uint32_t _padBindless;

  // Clumping.  Nothing on a forest floor is sprinkled uniformly: small plants
  // and herbs grow in patches, and stones, twigs and branches come to rest in
  // scatters.  Both get their spawn probability modulated by a low-frequency
  // value-noise field, and a clump tends towards a single model.  Props use
  // their own (typically larger, weaker) patch settings and a different field
  // seed, so stone scatters do not line up with herb patches.
  float foliageClumpSize;      // patch wavelength in meters
  float foliageClumpStrength;  // 0 = uniform (field disabled), 1 = hard-edged patches
  float propClumpSize;
  float propClumpStrength;

  // Width, as a fraction of the instance's own reach (its size-based cull
  // distance, at most the scatter radius), of the band over which it shrinks to
  // nothing as the camera approaches the distance at which it stops spawning.
  float scaleFadeBandWidth;

  // Trail of recent player positions, the same block the forest pass reads.
  // Ground cover is what the player physically wades through, so it wants the
  // wake at least as much as the canopy does -- see the note in the isFoliage
  // block of scattered_objects_write_instances.comp.hlsl for why the response
  // is shaped differently here.
  PlayerWake playerWake;

  // Multiplier on the wake's push angle for scattered foliage. A tree spreads
  // its bend over a whole bone chain, so a per-bone cap of ~0.2 rad still adds
  // up to a large visible sweep at the tips. These models have no skeleton at
  // all: the entire clump pivots on one joint at its base, so the same cap
  // would barely tilt it. This scales the single joint up to compensate; the
  // shared 0.3 rad clamp still bounds the result.
  float playerWakeGroundScale;

  // Horizontal reach multiplier applied to each wake point for ground cover.
  // See PlayerWakeTracker::groundCoverRadiusScale for why this differs from
  // the reach the canopy uses.
  float playerWakeGroundRadiusScale;

  // Largest model footprint radius (in model units, before instance scale)
  // that the player wake is allowed to push. Anything wider is a multi-plant
  // "patch" asset and is left alone -- see the note at the test site.
  float playerWakeMaxPatchFootprint;

  // 1: re-claimed props are written too (after an acceleration-structure
  // rebuild, or when the cell size or the prop clumps changed).
  uint32_t forceRewrite;

  // The terrain tessellator's displacement band limit (TerrainBuilding's
  // viewPos / tessRate / minEdgeLength), so an object is seated on the
  // displacement mip the drawn surface has at its distance -- see
  // scatterTerrainDisplacement().
  vec3  terrainTessViewPos;
  float terrainTessRate;
  float terrainMinEdgeLength;

  // Props (everything but foliage) are placed out to propRadius >= radius, so
  // they fade by their own size and contrast instead of all ending at the
  // scatter radius.  The grid spans propRadius; cells beyond `radius` are only
  // evaluated for props, and only where a prop of that ground could reach them
  // (slotPropReach).
  float    propRadius;
  uint32_t _padProp0;
  uint32_t _padProp1;
  // float[SCATTER_TYPE_VARIANT_SLOTS]: per (terrain type, variant) slot, the
  // largest static reach (bounding radius x largest scale x type reach
  // multiplier) of any prop in its model list, foliage excluded.
  uint64_t slotPropReach;
};
// Byte offsets of the dynamically indexed arrays of ScatteredObjectsShaderIO.
// The HLSL kernel reads those elements straight from the buffer: indexing an
// array of the static-const copy makes the compiler keep the whole block in
// indexable per-thread memory.
static const uint32_t SCATTER_IO_TYPE_REACH_MULTIPLIER_OFFSET   = 108;
static const uint32_t SCATTER_IO_TYPE_MODEL_START_OFFSET        = 280;
static const uint32_t SCATTER_IO_TYPE_MODEL_COUNT_OFFSET        = 856;
static const uint32_t SCATTER_IO_TYPE_CDF_MAX_OFFSET            = 1432;
static const uint32_t SCATTER_IO_TYPE_DENSITY_MULTIPLIER_OFFSET = 2008;
static const uint32_t SCATTER_IO_WAKE_POINTS_OFFSET             = 2712;
static const uint32_t SCATTER_IO_WAKE_POINT_STRIDE              = 40;
#ifdef __cplusplus
static_assert(offsetof(ScatteredObjectsShaderIO, terrainTypeReachMultiplier) == SCATTER_IO_TYPE_REACH_MULTIPLIER_OFFSET,
              "scatter IO offset");
static_assert(offsetof(ScatteredObjectsShaderIO, terrainTypeModelStart) == SCATTER_IO_TYPE_MODEL_START_OFFSET, "scatter IO offset");
static_assert(offsetof(ScatteredObjectsShaderIO, terrainTypeModelCount) == SCATTER_IO_TYPE_MODEL_COUNT_OFFSET, "scatter IO offset");
static_assert(offsetof(ScatteredObjectsShaderIO, terrainTypeCdfMax) == SCATTER_IO_TYPE_CDF_MAX_OFFSET, "scatter IO offset");
static_assert(offsetof(ScatteredObjectsShaderIO, terrainTypeDensityMultiplier) == SCATTER_IO_TYPE_DENSITY_MULTIPLIER_OFFSET,
              "scatter IO offset");
static_assert(offsetof(ScatteredObjectsShaderIO, playerWake) + offsetof(PlayerWake, points) == SCATTER_IO_WAKE_POINTS_OFFSET,
              "scatter IO offset");
static_assert(sizeof(PlayerWakePoint) == SCATTER_IO_WAKE_POINT_STRIDE, "scatter IO offset");
// No implicit padding before the table address: HLSL and C++ must agree on it.
static_assert(offsetof(ScatteredObjectsShaderIO, slotPropReach) == offsetof(ScatteredObjectsShaderIO, _padProp1) + 4,
              "scatter IO: implicit padding before slotPropReach");
#endif

// Push-data block consumed by scattered_objects_write_instances.comp.hlsl.
// Heap-only pipeline: the pass-id, the ScatteredObjectsShaderIO address, and
// the heap slots of the terrain maps it reads all ride here.  Natural layout:
// 8-byte address first, then 4-byte fields packed back-to-back (40 bytes).
//
// Sampler reuse: the water surface shares the heightmap's linear+clamp
// sampler, so it has no sampler slot of its own.
struct ScatteredObjectsPush
{
  uint64_t ioAddress;               // Shader address of the ScatteredObjectsShaderIO buffer.
  uint32_t passId;                  // 0 = clear, 1 = scatter, 2 = cleanup.
  uint32_t heightMapTexSlot;        // heap slot of terrain heightmap (R32_FLOAT).
  uint32_t heightMapSamplerSlot;    // shared with waterSurface (linear+clamp).
  uint32_t materialMapTexSlot;      // heap slot of terrain material map (R8_UINT).
  uint32_t materialMapSamplerSlot;  // material-map sampler (nearest+clamp).
  uint32_t waterSurfaceTexSlot;     // heap slot of water-surface-height (R32_FLOAT).
  uint32_t albedoMapTexSlot;        // heap slot of the aerial terrain albedo map.
  uint32_t albedoMapSamplerSlot;    // albedo-map sampler (linear+clamp).
};

#ifdef __cplusplus
}  // namespace scattered_objects_shaderio
#endif

#endif  // SCATTERED_OBJECTS_SHADERIO_H
