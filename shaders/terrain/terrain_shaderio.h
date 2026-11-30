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
#ifndef TERRAIN_SHADERIO_H
#define TERRAIN_SHADERIO_H

// Shared CPU/GPU layout for the runtime-tessellated terrain pipeline.
//
// Filled CPU-side primarily by `src/terrain/terrain_dx12.cpp` and consumed
// GPU-side through the push-data/heap interface by the entire `shaders/terrain/`
// compute chain:
//
//   coarse_lod -> fine_lod -> triangle_split (optional) ->
//   {quad,triangle}_instantiate -> CLAS template instantiation ->
//   blas_setup_insertion -> blas_clusters_insert -> blas build ->
//   write_instances
//
// and by the closest-hit helpers in
// `shaders/terrain/raytrace_terrain_utils.h` and
// `shaders/forest/raytrace_forest_utils.h` (triplanar material lookup)
// when ray-tracing into terrain BLASes.
//
// The file also holds the terrain shading constants (bedding, clumping,
// displacement octaves) and the water-wave model (terrainWaterWaveHeight) that
// terrain_tessellation.h evaluates.
//
// Encoding notes worth keeping near the structs:
//   * Material map texture stores a flat 8-bit ID; the LOW 4 bits are
//     the terrain type (TERRAIN_MATERIAL_TYPE_MASK), the full 8 bits
//     index TerrainMaterialEntry[].
//   * TerrainQuadCluster / TerrainTriangleCluster pack themselves into
//     a TemplateInstantiateInfo via the
//     terrainQuadClusterPack / terrainTriangleClusterPack
//     helpers below; this is intentional to avoid an extra side buffer
//     between cluster generation and CLAS template instantiation.

#include "scene/scene_shaderio.h"
#include "shaderio_core.h"
#include "rtas_shaderio.h"  // ClusterInstantiateArgs / ClusterBlasArgs records


#include "terrain/terrain_type_defs.h"

#define TESS_TILE_SIZE 8
#define TESS_TILE_CELLS (TESS_TILE_SIZE * TESS_TILE_SIZE)

#define TESS_FINE_CELL_FINE_FACTOR 4
#define TESS_FINE_CELL_MAX_FACTOR 256

#define TESSTABLE_QUAD_SIZE 8
#define TESSTABLE_QUAD_MAX_TRIANGLES (TESSTABLE_QUAD_SIZE * TESSTABLE_QUAD_SIZE * 2)
#define TESSTABLE_QUAD_MAX_VERTICES ((TESSTABLE_QUAD_SIZE + 1) * (TESSTABLE_QUAD_SIZE + 1))

#define TESSTABLE_COORD_SHIFT 15
#define TESSTABLE_COORD_MAX (1 << TESSTABLE_COORD_SHIFT)

#define TESSTABLE_TRI_LOOKUP_SIZE 16
#define TESSTABLE_TRI_SIZE 11
#define TESSTABLE_TRI_MAX_TRIANGLES (TESSTABLE_TRI_SIZE * TESSTABLE_TRI_SIZE)
#define TESSTABLE_TRI_MAX_VERTICES (((TESSTABLE_TRI_SIZE + 1) * (TESSTABLE_TRI_SIZE + 1 + 1)) / 2)

#ifdef __cplusplus
namespace terrain_shaderio {
using namespace glm;
#else

// Pack / unpack helpers for the 16- and 8-bit cluster encodings below. Byte
// vectors are uvec4 of bytes (HLSL has no 8-bit type).
uint32_t pack32(u16vec2 v)
{
  return uint32_t(v.x) | (uint32_t(v.y) << 16);
}
u16vec2 unpack16(uint32_t v)
{
  return u16vec2(uint16_t(v & 0xFFFFu), uint16_t(v >> 16));
}
uint64_t pack64(u16vec4 v)
{
  return uint64_t(v.x) | (uint64_t(v.y) << 16) | (uint64_t(v.z) << 32) | (uint64_t(v.w) << 48);
}
u16vec4 unpack16(uint64_t v)
{
  return u16vec4(uint16_t(v & 0xFFFFu), uint16_t((v >> 16) & 0xFFFFu), uint16_t((v >> 32) & 0xFFFFu), uint16_t(v >> 48));
}
uint64_t pack64(uvec2 v)
{
  return uint64_t(v.x) | (uint64_t(v.y) << 32);
}
uvec2 unpack32(uint64_t v)
{
  return uvec2(uint32_t(v), uint32_t(v >> 32));
}
uvec4 unpack8(uint32_t v)
{
  return uvec4(v & 0xFFu, (v >> 8) & 0xFFu, (v >> 16) & 0xFFu, v >> 24);
}
uint32_t pack8(uvec4 v)
{
  return (v.x & 0xFFu) | ((v.y & 0xFFu) << 8) | ((v.z & 0xFFu) << 16) | ((v.w & 0xFFu) << 24);
}

#define TRIANGLE_INSTANTIATE_BATCHSIZE 1
#define QUAD_INSTANTIATE_BATCHSIZE 2

#ifndef MAX_SPLIT_TRIANGLES
#define MAX_SPLIT_TRIANGLES 1024
#endif

#ifndef TESS_USE_TRIANGLE_SPLITTING
#define TESS_USE_TRIANGLE_SPLITTING 1
#endif

#ifndef TESS_QUANTIZED_BOX
#define TESS_QUANTIZED_BOX 1
#endif

#ifndef MAX_FINE_TILES
#define MAX_FINE_TILES 1024
#endif

#ifndef MAX_GENERATED_CLUSTERS
#define MAX_GENERATED_CLUSTERS 1024
#endif

#ifndef MAX_GENERATED_CLUSTER_DATA
#define MAX_GENERATED_CLUSTER_DATA 1024
#endif

#ifndef MAX_GENERATED_VERTICES
#define MAX_GENERATED_VERTICES 1024
#endif

#endif

// All terrain compute pipelines run on the global root signature: buffer
// inputs travel through ShaderIO addresses and image inputs through heap
// slots in the push data.

static const uint32_t BUILD_SETUP_FINE_LOD             = 0;
static const uint32_t BUILD_SETUP_QUAD_INSTANTIATE     = 1;
static const uint32_t BUILD_SETUP_TRIANGLE_INSTANTIATE = 2;
static const uint32_t BUILD_SETUP_STATS                = 3;

// Dimensions of the various compute shader workgroups
static const uint32_t COARSE_BATCH_SIZE              = 2;
static const uint32_t FINE_WORKGROUP                 = 128;
static const uint32_t CLUSTER_BLAS_INSERT_WORKGROUP  = 64;
static const uint32_t BLAS_BUILD_SETUP_WORKGROUP     = 64;
static const uint32_t TERRAIN_INSTANCES_WORKGROUP    = 64;
static const uint32_t TRIANGLE_SPLIT_WORKGROUP       = 64;
static const uint32_t TRIANGLE_INSTANTIATE_WORKGROUP = 64;

// A subdivision configuration (for example edge subdivisions: 1x2x3)
// refers to a range of triangles and vertices within
// the TessellationTable
struct TessTableEntry
{
  uint16_t firstTriangle;
  uint16_t firstVertex;
  uint16_t numTriangles;
  uint16_t numVertices;
};
SHIO_BUFFER_REF_DECLARE_ARRAY(TessTableEntrys_in, TessTableEntry, readonly, 8);

// The tessellation table contains pre-computed subdivisions of triangles
struct TessellationTable
{
  // vertices are stored as uv coordinates in 16-bit
  SHIO_BUFFER_REF(uint32s_in) vertices;
  // triangles as 3 x 8-bit indices with padding
  SHIO_BUFFER_REF(uint32s_in) triangles;
  // for each tessellation configuration store the pre-computed subdivision information
  SHIO_BUFFER_REF(TessTableEntrys_in) entries;
  // for each tessellation configuration provide pre-build templates to build CLAS from
  SHIO_BUFFER_REF(uint64s_in) templateAddresses;
  // as well as their worst-case instantiation size, so we can estimate the size of the resulting CLAS
  SHIO_BUFFER_REF(uint32s_in) templateInstantiationSizes;
};

struct TerrainFineTile
{
#ifdef __cplusplus
  u8vec4 minEdgeSegments;
#else
  uint32_t minEdgeSegments;  // u8vec4: one byte per edge, x in the low byte
#endif
  uint32_t coarseTileIndex;
};
SHIO_BUFFER_REF_DECLARE_ARRAY(TerrainFineTiles_inout, TerrainFineTile, , 8);
SHIO_BUFFER_REF_DECLARE_SIZE(TerrainFineTile_size, TerrainFineTile, 8);

#ifndef __cplusplus
uint32_t terrainFineTileMinEdgeSegments(TerrainFineTile tile, uint32_t edge)
{
  return (tile.minEdgeSegments >> (8u * edge)) & 0xFFu;
}
#endif

// built live
struct TerrainQuadCluster
{
  u16vec2 gridPos;
  u16vec2 quadOffset;
#ifdef __cplusplus
  u8vec2 clusterSize;
  u8vec2 gridSize;  // 1 or TESS_TILE_SIZE
#else
  u16vec2 clusterSize;  // byte-range values
  u16vec2 gridSize;     // 1 or TESS_TILE_SIZE
#endif
  u16vec4  edgeSegments;
  uint32_t cellIndex;
};

struct TerrainTriangleCluster
{
  // 3 vertices: each a cell-local u16vec2 fixed-point position (TESSTABLE_COORD_MAX == 1.0), pack32'd
  uvec3 subPos;
  // tessellation-table index of the (sorted) edge factors; bit 15 selects the mirrored config (z edge factor > y), see terrainTessConfig
  uint32_t edgeConfig;
  // lower 16 bits: cell x; upper 16 bits: cell y. Grid position = ((cell << TESSTABLE_COORD_SHIFT) + subPos[i]) / TESSTABLE_COORD_MAX
  uint32_t gridPos;
};

SHIO_BUFFER_REF_DECLARE_ARRAY(TerrainTriangleClusters_inout, TerrainTriangleCluster, , 4);

// A renderable instance contains matrix, material and geometry information
struct TerrainGeometry
{
  uvec2 tileCount;
  uvec2 gridResolution;
  uvec2 instanceStride;
  uvec2 instanceCount;

  vec2 physicalToTexture;
  vec2 gridToTexture;
  vec2 gridToPhysical;
  vec2 instanceOffset;

  vec3     boxScale;
  vec3     invBoxScale;
  float    heightScale;
  uint32_t coarseTileCount;
  uint32_t materialBaseIndex;
};

SHIO_BUFFER_REF_DECLARE_ARRAY(TerrainGeometrys_in, TerrainGeometry, readonly, 8);

// Flat material entry: one per resolved terrain material.
// The material map texture stores an 8-bit ID that indexes into this array.
// Lower 4 bits of the ID encode the terrain type for cheap type queries.
struct TerrainMaterialEntry
{
  uint32_t materialIndex;
  uint32_t terrainType;
};

struct TerrainMaterialLayout
{
  uint64_t materialEntries;  // buffer ref to TerrainMaterialEntry[]
  uint32_t materialCount;    // number of flat material entries
  uint32_t _padMaterialCount;
  // Default (first) material ID per terrain type, for fallback / remapping
  uint32_t defaultMaterialIds[TERRAIN_TYPE_COUNT];
  // Flat material ID of the variant named "strata", or 0xFFFFFFFF if the type
  // does not declare one.  This variant is deliberately excluded from the map
  // baker's random per-cell pick: it is a *second rock*, selected in the shader
  // by the bedding field, not something the 2D material map could ever place.
  uint32_t strataMaterialIds[TERRAIN_TYPE_COUNT];
};

// Per-type arrays are read element-wise at these offsets: indexing an array
// member of a struct loaded whole puts the copy in indexable thread memory.
static const uint32_t TERRAIN_MATERIAL_LAYOUT_DEFAULT_IDS_OFFSET = 16;
#ifdef __cplusplus
static_assert(offsetof(TerrainMaterialLayout, defaultMaterialIds) == TERRAIN_MATERIAL_LAYOUT_DEFAULT_IDS_OFFSET,
              "TerrainMaterialLayout offset");
static_assert(sizeof(TerrainMaterialEntry) == 8, "TerrainMaterialEntry size");
#else
// Default (first) flat material ID of a terrain type.
uint32_t terrainDefaultMaterialId(uint64_t layoutAddress, uint32_t materialType)
{
  materialType = min(materialType, uint32_t(TERRAIN_TYPE_COUNT - 1));
  return addrLoadAt<uint32_t>(layoutAddress, TERRAIN_MATERIAL_LAYOUT_DEFAULT_IDS_OFFSET + 4u * materialType);
}
#endif

// Material map encoding: lower 4 bits encode the terrain type.
// The full 8-bit value is a flat material ID that indexes into TerrainMaterialEntry[].
static const uint32_t TERRAIN_MATERIAL_TYPE_MASK = (1u << TERRAIN_MATERIAL_TYPE_BITS) - 1u;

// Past this steepness the terrain type is rock, whatever the material map says: the map
// stores one type per XZ column and cannot describe a vertical face, and soil and plants
// do not hold past the ~35 degree angle of repose. 0.5 is 60 degrees from horizontal.
static const float TERRAIN_ROCK_SLOPE_COS = 0.50f;

// Peak +/- value swing applied to rock albedo by the coarse macro field, as a
// fraction: a visible tonal break-up without reading as painted-on dirt.
static const float TERRAIN_ROCK_MACRO_TINT = 0.35f;

// --- Bedding -------------------------------------------------------------
//
// A sedimentary sequence is a stack of DIFFERENT rocks, so the bedding field
// returns a choice of material rather than a tint (see terrainRockIsBed).
//
// Slot height, in meters.  A bed occupies some fraction of its slot, so the
// visible bands come out thinner than this.
static const float TERRAIN_ROCK_BED_THICKNESS = 2.4f;
// Dip.  Beds are planes; a few degrees off horizontal is enough to keep them
// from reading as contour lines when they cut a face.
static const float TERRAIN_ROCK_BED_DIP_X = 0.22f;
static const float TERRAIN_ROCK_BED_DIP_Z = 0.13f;
// Folding: warps the bed coordinate so the sequence arches and sags over a few
// hundred meters instead of ruling straight across the massif.
static const float TERRAIN_ROCK_BED_FOLD_SCALE = 0.004f;  // ~250 m wavelength
static const float TERRAIN_ROCK_BED_FOLD_AMP   = 7.0f;    // meters, > 2 slots
// A bed contact in the field is ragged at every scale you look at it, never a
// ruled line: it wanders around nodules and joints over tens of meters, and
// frays meter by meter right at the contact.  These four octaves ride on top
// of the fold.  Their peak swings (half of each amplitude) sum to well under
// one slot, so beds stay continuous instead of dissolving into speckle.
static const float TERRAIN_ROCK_BED_WANDER_SCALE = 0.040f;  // ~25 m
static const float TERRAIN_ROCK_BED_WANDER_AMP   = 1.30f;
static const float TERRAIN_ROCK_BED_FRAY_SCALE   = 0.170f;  // ~6 m
static const float TERRAIN_ROCK_BED_FRAY_AMP     = 0.78f;
static const float TERRAIN_ROCK_BED_GRAIN_SCALE  = 0.660f;  // ~1.5 m
static const float TERRAIN_ROCK_BED_GRAIN_AMP    = 0.38f;
static const float TERRAIN_ROCK_BED_CHIP_SCALE   = 1.700f;  // ~0.6 m
static const float TERRAIN_ROCK_BED_CHIP_AMP     = 0.15f;
// Fraction of slots that are the bed rock rather than the host rock.
static const float TERRAIN_ROCK_BED_SHARE = 0.52f;
// Lateral thinning, so a bed pinches out along strike and the band breaks.
static const float TERRAIN_ROCK_BED_PINCH_SCALE = 0.0180f;  // ~55 m wavelength
// How the bed actually reads.  The two rocks sit close in value on purpose, so
// a hard albedo step at the contact would be the only thing visible and it
// would look drawn on.  Instead the bed carries a soft recess shade that is
// ZERO exactly at both contacts and plateaus through the middle: the material
// swap happens where the shading difference vanishes, so the seam disappears
// and what you see is a band of shade, the way a recessed bed reads in the
// field.  The pair is asymmetric: a bed undercuts at its base and leaves a
// lit ledge at its top, so the eye reads a dark/light pair per bed.
static const float TERRAIN_ROCK_BED_SHADE    = 0.21f;  // undercut, lower part of the bed
static const float TERRAIN_ROCK_BED_LIT      = 0.09f;  // ledge, upper part of the bed
static const float TERRAIN_ROCK_BED_SHOULDER = 0.30f;  // fraction of bed spent feathering

// --- Vegetation clumping --------------------------------------------------
//
// The vegetation albedos carry ordinary fine detail but are almost uniform at
// LARGE scale, far more so than ground, road or rock.  Their detail therefore
// mips away with distance and leaves nothing underneath it, so a hillside
// filters to one flat green wash.
//
// Grass is not uniform in the field -- it clumps, thins over rises and dries
// out in patches -- so this puts that structure back in WORLD space.  Baking it
// into the texture would not work: the material tiles every few meters, so any
// large-scale variation baked in would repeat with the tile and read as tiling.
// The octaves reach down to half a meter because that is the scale the eye
// actually reads grass by: a hillside at a couple of hundred meters is legible
// as grass because of TUFTING at roughly half a meter to two meters, the band
// between where the tiled albedo has filtered to its mean and where the patch
// and landform scales start.
static const float TERRAIN_VEG_CLUMP_WL0 = 0.45f;  // blades and litter
static const float TERRAIN_VEG_CLUMP_WL1 = 1.20f;  // tufts
static const float TERRAIN_VEG_CLUMP_WL2 = 2.5f;   // clumps
static const float TERRAIN_VEG_CLUMP_WL3 = 9.0f;   // patches
static const float TERRAIN_VEG_CLUMP_WL4 = 34.0f;  // thinning over the larger forms
// Weighted toward the FINE end, which is the opposite of the usual fBm falloff
// and is deliberate: the coarse octaves survive every viewing distance, so left
// on equal footing they are all that is ever seen.
static const float TERRAIN_VEG_CLUMP_A0 = 0.90f;
static const float TERRAIN_VEG_CLUMP_A1 = 1.00f;
static const float TERRAIN_VEG_CLUMP_A2 = 0.75f;
static const float TERRAIN_VEG_CLUMP_A3 = 0.65f;
static const float TERRAIN_VEG_CLUMP_A4 = 0.75f;
// Peak value swing, as a fraction, and how far the bright side pulls toward dry
// straw.  Value does most of the work; the hue shift keeps the bright patches
// from reading as lighting rather than as different growth.
static const float TERRAIN_VEG_CLUMP_VALUE = 0.30f;
static const float TERRAIN_VEG_CLUMP_DRY   = 0.50f;
// The same field also tilts the shading normal.  Albedo alone reads as a stain
// painted on a smooth surface -- it does not change when the sun moves, and it
// is the light and shade BETWEEN tufts that says "grass" rather than the color
// difference.  Radians of tilt at unit gradient; the field is normalized, so
// this is a slope, not a height.
static const float TERRAIN_VEG_CLUMP_RELIEF = 0.55f;
// The break-up is not gated on the terrain TYPE alone.  Most of what reads as
// grass on these slopes is classified `ground` and only looks green because the
// aerial macro map tints it, so a type gate would skip the very pixels the
// field is meant for.  Ground is admitted too, weighted by how vegetated the
// macro map says it actually is, which follows the thing the eye is responding
// to instead of a 2D classification that disagrees with it.
static const float TERRAIN_VEG_CLUMP_GREEN_GAIN = 6.0f;

// Bare ground has the same problem and the same cause: its albedo tiles at a
// few meters, so past the near field it filters to a flat wash with nothing
// underneath it.  The octaves above are scale-free, so soil reuses them and
// only the RESPONSE differs -- one field evaluation serves both, and the two
// blend into each other across a slope instead of meeting at a seam.
//
// Soil leans on relief rather than color: a dirt bank reads through the shading
// of its clods and runnels, where grass reads partly through color differences between
// tufts.  The dust tint warms the raised side, which is where the fines end up.
// Kept well back: bare soil has the least real structure of its own to hide a
// procedural response behind, so this is just enough to stop it reading as a
// flat wash, not enough to read as noise.
static const float TERRAIN_SOIL_CLUMP_VALUE  = 0.13f;
static const float TERRAIN_SOIL_CLUMP_RELIEF = 0.42f;
static const float TERRAIN_SOIL_DUST         = 0.20f;

// Every tiled terrain material has the same problem -- it filters to its mean
// past the near field and leaves the surface with no structure between the tile
// and the landform -- so the field is shared by all of them and only the
// RESPONSE is per type.  What differs is which channel each surface reads
// through:
//
//   road    compacted, so little color swing; what shows is ruts and wear.
//   shore   sand holds almost no color variation; it is nearly all relief.
//   snow    color variation on snow reads as dirt, which is wrong, so this is
//           relief only -- drift and scour, which is exactly what a snowfield
//           lacks at distance.
//   rock    already has the bedding and the cliff-scale color field, so this
//           is kept light; it is here to break up the mid scale between them,
//           not to compete with either.
//
// Water is excluded outright: it has its own surface model and a static field
// on a moving fluid reads as a stain.
static const float TERRAIN_ROAD_CLUMP_VALUE   = 0.09f;
static const float TERRAIN_ROAD_CLUMP_RELIEF  = 0.28f;
static const float TERRAIN_ROAD_DUST          = 0.14f;
static const float TERRAIN_SHORE_CLUMP_VALUE  = 0.14f;
static const float TERRAIN_SHORE_CLUMP_RELIEF = 0.50f;
static const float TERRAIN_SHORE_DUST         = 0.20f;
static const float TERRAIN_SNOW_CLUMP_VALUE   = 0.07f;
static const float TERRAIN_SNOW_CLUMP_RELIEF  = 0.85f;
static const float TERRAIN_SNOW_DUST          = 0.05f;
static const float TERRAIN_ROCK_CLUMP_VALUE   = 0.10f;
static const float TERRAIN_ROCK_CLUMP_RELIEF  = 0.40f;
static const float TERRAIN_ROCK_DUST          = 0.10f;


static const float TERRAIN_DISP_MS_SCALE0  = 1.f;
static const float TERRAIN_DISP_MS_SCALE1  = 0.25f;
static const float TERRAIN_DISP_MS_SCALE2  = 0.0625f;
static const float TERRAIN_DISP_MS_WEIGHT0 = 0.4f;
static const float TERRAIN_DISP_MS_WEIGHT1 = 2.35f;
static const float TERRAIN_DISP_MS_WEIGHT2 = 4.25f;
#ifndef TERRAIN_DISP_USE_FINE
#define TERRAIN_DISP_USE_FINE 1
#endif
// Per-octave displacement amplitude, BEFORE the multi-scale weights are
// normalized away.  Every consumer divides by its own weight sum, so the
// displacement a surface actually gets is +/-0.5 * this = +/-0.70 m.
//
// Larger values turn the ~1.7 m macro wavelength into spikes whose
// near-vertical faces flip the triplanar projection axes.
static const float TERRAIN_DISP_BASE_SCALE = 1.4f;
static const float TERRAIN_DISP_SAMPLE_LOD = 0.0f;

// Optional rock-only macro octave (tile ~833 m, features ~26 m); GAIN 0 disables it.
// Added after the normalized octave sum, which would otherwise rebalance it away.
static const float TERRAIN_DISP_ROCK_MACRO_SCALE = 0.0012f;
// Multiplies a sampler that already returns +/-TERRAIN_DISP_BASE_SCALE/2, i.e.
// +/-0.70 m, so the octave reaches about +/-0.7 * gain meters at full ramp
// (5.0 gives +/-3.5 m).  0 switches the octave off; every consumer guards on
// this constant, so no samples are taken.
static const float TERRAIN_DISP_ROCK_MACRO_GAIN = 0.0f;

// Amplitude ramp for the coarse octave, driven by SLOPE and nothing else.
// Shared so the tessellator, the RT reconstruction and the scatter writer cannot
// disagree about the surface.  Applied per corner BEFORE the bilinear blend.
// Slope is continuous, so the ramp cannot step; a gate on terrain type would,
// wherever the 2.44 m material map changes class between neighboring vertices,
// and a 6 m amplitude step there tears the mesh into shelves.  Full past ~69
// degrees, gone by ~41, smooth between.
static const float TERRAIN_DISP_MACRO_UP_STEEP = 0.35f;  // |n.y| at or below which the gain is full
static const float TERRAIN_DISP_MACRO_UP_FLAT  = 0.75f;  // |n.y| at or above which it is zero

#ifndef __cplusplus  // shader only: this header is shared with the host
float terrainDispMacroGain(uint32_t terrainType, float normalUpAbs)
{
  if(terrainType == TERRAIN_TYPE_WATER)
    return 0.0f;
  float steep = 1.0f - smoothstep(TERRAIN_DISP_MACRO_UP_STEEP, TERRAIN_DISP_MACRO_UP_FLAT, normalUpAbs);
  return TERRAIN_DISP_ROCK_MACRO_GAIN * steep;
}
#endif

// The full glTF material build tiles the terrain surface textures by this scale
// through uvTransform (terrain_dx12_maps.cpp: every 1/0.3 = 3.33 m; rock
// kTerrainRockUvScaleFactor coarser).  The shipped USE_SIMPLE_GLTF_MATERIAL
// build has no uvTransform: the surface textures repeat every 1 m of XZ (world
// XZ on the triplanar path of primary hits, terrain-local in bounces), rock
// included; primary hits also blend in a copy stretched to 4 m
// (TERRAIN_DISP_MS_SCALE1), which carries most of the weight.  The
// tessellator's displacement lookup stays untiled; scatterTerrainDisplacement's
// octave loop applies this scale anyway, in both builds.
static const float TERRAIN_MATERIAL_UV_SCALE = 0.3f;

// Mip at which the tessellator reads the material displacement textures, and which the
// scatter writer must read to land on the same surface. 5 keeps displacement to macro
// shape (a 1024 map at 32x32); anything sharper tracks detail the geometry does not carry.
#ifndef TERRAIN_TESS_DISP_SAMPLE_LOD
#define TERRAIN_TESS_DISP_SAMPLE_LOD 5.0
#endif

// Indirect instantiation record of a CLAS template
// (D3D12_RTAS_OPERATION_INSTANTIATE_CLUSTER_TEMPLATES_ARGS, shaders/rtas_shaderio.h).
// Until the instantiate pass overwrites it, the record carries the packed
// TerrainQuadCluster / TerrainTriangleCluster of the cluster to build.
#ifdef __cplusplus
using TemplateInstantiateInfo = rtas_shaderio::ClusterInstantiateArgs;
#else
typedef ClusterInstantiateArgs TemplateInstantiateInfo;
#endif
SHIO_BUFFER_REF_DECLARE_ARRAY(TemplateInstantiateInfos_inout, TemplateInstantiateInfo, , 16);
SHIO_BUFFER_REF_DECLARE_SIZE(TemplateInstantiateInfo_size, TemplateInstantiateInfo, 32);

#ifndef __cplusplus

void terrainQuadClusterPack(TerrainQuadCluster cluster, uint64_t vertexBufferAddress, out TemplateInstantiateInfo temp)
{
  temp.clusterIdOffset = cluster.cellIndex;
  // pack cluster.clusterSize and cluster.gridSize into the geometry index offset
  temp.geometryIndexOffset =
      int32_t(pack8(uvec4(cluster.clusterSize.x, cluster.clusterSize.y, cluster.gridSize.x, cluster.gridSize.y)));
  // pack cluster.gridPos and cluster.quadOffset into the vertex buffer stride
  temp.vertexBufferStride =
      pack64(u16vec4(cluster.gridPos.x, cluster.gridPos.y, cluster.quadOffset.x, cluster.quadOffset.y));
  temp.clusterTemplate = pack64(cluster.edgeSegments);
  temp.vertexBuffer    = vertexBufferAddress;
}

TerrainQuadCluster terrainQuadClusterUnpack(TemplateInstantiateInfo temp)
{
  TerrainQuadCluster cluster;
  cluster.cellIndex    = temp.clusterIdOffset;
  uvec4 temp8          = unpack8(uint32_t(temp.geometryIndexOffset));
  cluster.clusterSize  = u16vec2(uint16_t(temp8.x), uint16_t(temp8.y));
  cluster.gridSize     = u16vec2(uint16_t(temp8.z), uint16_t(temp8.w));
  u16vec4 temp16       = unpack16(temp.vertexBufferStride);
  cluster.gridPos      = u16vec2(temp16.x, temp16.y);
  cluster.quadOffset   = u16vec2(temp16.z, temp16.w);
  cluster.edgeSegments = unpack16(temp.clusterTemplate);
  return cluster;
}

void terrainTriangleClusterPack(TerrainTriangleCluster cluster, uint64_t vertexBufferAddress, out TemplateInstantiateInfo temp)
{
  temp.clusterIdOffset     = (1u << 31);
  temp.geometryIndexOffset = int32_t(cluster.edgeConfig);
  temp.vertexBufferStride  = pack64(uvec2(cluster.gridPos, cluster.subPos[0]));
  temp.clusterTemplate     = pack64(uvec2(cluster.subPos[1], cluster.subPos[2]));
  temp.vertexBuffer        = vertexBufferAddress;
}

TerrainTriangleCluster terrainTriangleClusterUnpack(TemplateInstantiateInfo temp)
{
  TerrainTriangleCluster cluster;
  cluster.edgeConfig = uint32_t(temp.geometryIndexOffset);
  uvec2 gridPos      = unpack32(temp.vertexBufferStride);
  uvec2 subPos12     = unpack32(temp.clusterTemplate);
  cluster.gridPos    = gridPos.x;
  cluster.subPos[0]  = gridPos.y;
  cluster.subPos[1]  = subPos12.x;
  cluster.subPos[2]  = subPos12.y;
  return cluster;
}

#endif

// Indirect build record of a BLAS from an array of CLAS addresses
// (D3D12_RTAS_OPERATION_BUILD_BLAS_FROM_CLAS_ARGS): clasAddressCount,
// clasAddressStride (8) and the GPU virtual address of the array.
#ifdef __cplusplus
using BlasBuildInfo = rtas_shaderio::ClusterBlasArgs;
#else
typedef ClusterBlasArgs BlasBuildInfo;
#endif
SHIO_BUFFER_REF_DECLARE_ARRAY(BlasBuildInfos_inout, BlasBuildInfo, , 16);
SHIO_BUFFER_REF_DECLARE_SIZE(BlasBuildInfo_size, BlasBuildInfo, 16);
// clasAddressCount is the per-BLAS cluster counter the tessellation passes increment atomically.
static const uint32_t BLAS_BUILD_INFO_CLAS_ADDRESS_COUNT_OFFSET = 0;

// The central structure that contains relevant information to
// perform the runtime tessellation and building of
// all relevant clusters to be rendered in the current frame.
// (not optimally packed for cache efficiency but readability)
struct TerrainBuilding
{
  vec3 viewPos;
  mat4 viewProjMatrix;

  float    tessRate;
  float    timeMs;         // animation clock, milliseconds; as a float it steps by ~2 ms after ~4.7 h
  float    minEdgeLength;  // minimum triangle edge in world-space meters (e.g. 0.05 = 5 cm)
  uint32_t windEmitterCount;
  uint64_t windEmitters;
  // The solved air velocity, so the swell can run at a speed the weather
  // sets. Needed identically here and on the ray-tracing side: the two
  // evaluate the same wave and must agree, or the geometry and the normal
  // describe different surfaces.
  uint64_t windVelocity;
  uvec2    windResolution;
  uvec2    windGridSize;  // world-space extent of the wind grid, in meters

  uint32_t numInstances;

  uint32_t fineTileCounter;

  int32_t  splitTriangleCounter;
  uint32_t splitReadCounter;
  uint32_t splitWriteCounter;

  uint32_t genVertexCounter;
  uint32_t genClusterCounter;
  uint32_t genClusterDataCounter;
  uint32_t actualClusterCounter;

  uint32_t quadClusterCount;
  uint32_t triangleClusterCount;

  DispatchIndirectCommand dispatchFineLod;

  SHIO_BUFFER_REF(TerrainFineTiles_inout) fineTiles;
  SHIO_BUFFER_REF(TerrainTriangleClusters_inout) splitTriangles;

  DispatchIndirectCommand dispatchQuadInstantiate;
  DispatchIndirectCommand dispatchTriangleInstantiate;
  DispatchIndirectCommand dispatchBlasTempInsert;

  uint32_t blasClusterCounter;

  // generated clusters base address (GPU virtual address: CLAS destinations the driver consumes)
  uint64_t genClusterData;
  // generated vertices for the CLAS build/template instantiation input
  SHIO_BUFFER_REF(vec3s_inout) genVertices;

  // template instantiations
  // these buffers are effectively SoA, sized according to the max
  // number of CLAS to be built

  // which instance the instantiation belongs to
  SHIO_BUFFER_REF(uint32s_inout) tempInstanceIDs;
  // indirect instantiation arguments
  SHIO_BUFFER_REF(TemplateInstantiateInfos_inout) tempInstantiations;
  // contains CLAS addresses
  SHIO_BUFFER_REF(uint64s_inout) tempClusterAddresses;

  // blas
  // per instance
  SHIO_BUFFER_REF(BlasBuildInfos_inout) blasBuildInfos;
  SHIO_BUFFER_REF(uint64s_inout) blasBuildSizes;  // UINT64 per BLAS, written by the cluster BLAS build
  // BLAS GPU virtual addresses, written by the cluster BLAS build and copied into instance records
  SHIO_BUFFER_REF(uint64s_inout) blasBuildAddresses;
  // split into per-instance regions
  SHIO_BUFFER_REF(uint64s_inout) blasClusterAddresses;

  // instances
  uint64_t writeInstancesCounterAddress;
  uint64_t writeInstances;
  uint32_t baseInstanceIndex;
  uint32_t uniqueInstanceIndex;

  // Regular TLAS support
  uint64_t tlasInstanceDescriptors;
  uint32_t useRegularTlas;
  uint32_t enabled;

  uint64_t scene;

  uint32_t useGlobalPartition;
  uint32_t hitGroupIndex;

  // stamps
  uint64_t stampMap;
  uint32_t stampMapSize;
  // Must match forest_shaderio's ShaderParameters::maxStampHeight -- the encode
  // side of this same field lives in bake_heightmap_delta. See the comment
  // there; a mismatch silently rescales every stamp's displacement.
  float    maxStampHeight;
  float    terrainHeightScale;

  // GPU virtual addresses of genVertices and blasClusterAddresses. The
  // shaders write both buffers through the shader addresses above and hand
  // the driver these addresses in the instantiate / BLAS build records.
  uint64_t genVerticesGpuVa;
  uint64_t blasClusterAddressesGpuVa;
};

SHIO_BUFFER_REF_DECLARE_SIZE(TerrainBuilding_size, TerrainBuilding, 408);

// Byte offsets of the TerrainBuilding members the kernels update atomically
// or store individually (docs/DX12_PORTING_GUIDE.md section 14).
static const uint32_t TERRAIN_BUILDING_FINE_TILE_COUNTER_OFFSET             = 132;
static const uint32_t TERRAIN_BUILDING_SPLIT_TRIANGLE_COUNTER_OFFSET        = 136;
static const uint32_t TERRAIN_BUILDING_SPLIT_READ_COUNTER_OFFSET            = 140;
static const uint32_t TERRAIN_BUILDING_SPLIT_WRITE_COUNTER_OFFSET           = 144;
static const uint32_t TERRAIN_BUILDING_GEN_VERTEX_COUNTER_OFFSET            = 148;
static const uint32_t TERRAIN_BUILDING_GEN_CLUSTER_COUNTER_OFFSET           = 152;
static const uint32_t TERRAIN_BUILDING_GEN_CLUSTER_DATA_COUNTER_OFFSET      = 156;
static const uint32_t TERRAIN_BUILDING_ACTUAL_CLUSTER_COUNTER_OFFSET        = 160;
static const uint32_t TERRAIN_BUILDING_QUAD_CLUSTER_COUNT_OFFSET            = 164;
static const uint32_t TERRAIN_BUILDING_TRIANGLE_CLUSTER_COUNT_OFFSET        = 168;
static const uint32_t TERRAIN_BUILDING_DISPATCH_FINE_LOD_OFFSET             = 172;
static const uint32_t TERRAIN_BUILDING_DISPATCH_QUAD_INSTANTIATE_OFFSET     = 200;
static const uint32_t TERRAIN_BUILDING_DISPATCH_TRIANGLE_INSTANTIATE_OFFSET = 212;
static const uint32_t TERRAIN_BUILDING_DISPATCH_BLAS_TEMP_INSERT_OFFSET     = 224;
static const uint32_t TERRAIN_BUILDING_BLAS_CLUSTER_COUNTER_OFFSET          = 236;

#ifdef __cplusplus
static_assert(offsetof(TerrainBuilding, fineTileCounter) == TERRAIN_BUILDING_FINE_TILE_COUNTER_OFFSET, "TerrainBuilding offset");
static_assert(offsetof(TerrainBuilding, splitTriangleCounter) == TERRAIN_BUILDING_SPLIT_TRIANGLE_COUNTER_OFFSET, "TerrainBuilding offset");
static_assert(offsetof(TerrainBuilding, splitReadCounter) == TERRAIN_BUILDING_SPLIT_READ_COUNTER_OFFSET, "TerrainBuilding offset");
static_assert(offsetof(TerrainBuilding, splitWriteCounter) == TERRAIN_BUILDING_SPLIT_WRITE_COUNTER_OFFSET, "TerrainBuilding offset");
static_assert(offsetof(TerrainBuilding, genVertexCounter) == TERRAIN_BUILDING_GEN_VERTEX_COUNTER_OFFSET, "TerrainBuilding offset");
static_assert(offsetof(TerrainBuilding, genClusterCounter) == TERRAIN_BUILDING_GEN_CLUSTER_COUNTER_OFFSET, "TerrainBuilding offset");
static_assert(offsetof(TerrainBuilding, genClusterDataCounter) == TERRAIN_BUILDING_GEN_CLUSTER_DATA_COUNTER_OFFSET,
              "TerrainBuilding offset");
static_assert(offsetof(TerrainBuilding, actualClusterCounter) == TERRAIN_BUILDING_ACTUAL_CLUSTER_COUNTER_OFFSET, "TerrainBuilding offset");
static_assert(offsetof(TerrainBuilding, quadClusterCount) == TERRAIN_BUILDING_QUAD_CLUSTER_COUNT_OFFSET, "TerrainBuilding offset");
static_assert(offsetof(TerrainBuilding, triangleClusterCount) == TERRAIN_BUILDING_TRIANGLE_CLUSTER_COUNT_OFFSET, "TerrainBuilding offset");
static_assert(offsetof(TerrainBuilding, dispatchFineLod) == TERRAIN_BUILDING_DISPATCH_FINE_LOD_OFFSET, "TerrainBuilding offset");
static_assert(offsetof(TerrainBuilding, dispatchQuadInstantiate) == TERRAIN_BUILDING_DISPATCH_QUAD_INSTANTIATE_OFFSET,
              "TerrainBuilding offset");
static_assert(offsetof(TerrainBuilding, dispatchTriangleInstantiate) == TERRAIN_BUILDING_DISPATCH_TRIANGLE_INSTANTIATE_OFFSET,
              "TerrainBuilding offset");
static_assert(offsetof(TerrainBuilding, dispatchBlasTempInsert) == TERRAIN_BUILDING_DISPATCH_BLAS_TEMP_INSERT_OFFSET,
              "TerrainBuilding offset");
static_assert(offsetof(TerrainBuilding, blasClusterCounter) == TERRAIN_BUILDING_BLAS_CLUSTER_COUNTER_OFFSET, "TerrainBuilding offset");
static_assert(offsetof(rtas_shaderio::ClusterBlasArgs, clasAddressCount) == BLAS_BUILD_INFO_CLAS_ADDRESS_COUNT_OFFSET,
              "ClusterBlasArgs offset");
static_assert(sizeof(TerrainFineTile) == 8, "TerrainFineTile size");
static_assert(sizeof(TerrainBuilding) == 408, "TerrainBuilding size");
#endif

// The push data ferries all per-dispatch state for the terrain compute
// pipelines: six buffer addresses (one of them the bindless slot table of the
// material textures) and heap slots for the three images and two samplers
// (the water surface reuses the heightmap's).
// TerrainDx12::prePassFillsAndBind pushes it once per writeInstances(); the
// dispatches that follow reuse it across pipeline changes, and only the
// terrain_build_setup dispatches push it again to change buildSetup. Every
// shader in shaders/terrain/*.comp.hlsl that defines
// TERRAIN_HEAP_PIPELINE reads it through the `pc.terrain.*` macros below.
//
// Field ordering: 8-byte addresses first (no alignment holes), then 4-byte
// slots, then the `buildSetup` index. Total size = 80 bytes.
struct TerrainShaderIO
{
  // Address suffixes keep struct members lower camel while shader macros stay
  // all-caps (`TERRAIN_BUILD`, `TERRAIN_READBACK_*`, etc.).
  uint64_t frameInfoAddress;             // FrameInfo (read)
  uint64_t tessTableAddress;             // TessellationTable[s] (read)
  uint64_t readbackAddress;              // TerrainShaderOutput (read + write)
  uint64_t geometriesAddress;            // TerrainGeometry[1] (read)
  uint64_t buildingAddress;              // TerrainBuilding (read + write, atomics)
  uint64_t bindlessTextureSlotsAddress;  // BindlessTextureSlot[] for MAT_EVAL_TEXTURE
  uint32_t bindlessTextureCount;         // safety bound for MAT_EVAL_TEXTURE indexing

  uint32_t heightMapTexSlot;
  uint32_t heightMapSamplerSlot;
  uint32_t materialMapTexSlot;
  uint32_t materialMapSamplerSlot;
  uint32_t waterSurfaceTexSlot;  // sampler reused = heightMap sampler

  uint32_t buildSetup;  // selects BUILD_SETUP_* inside terrain_build_setup
  uint32_t _pad;        // keeps the struct 8-byte aligned end-to-end
};

// -----------------------------------------------------------------------
// Heap-only pipeline interface.
//
// Activated when a shader defines TERRAIN_HEAP_PIPELINE before including
// this header.  Every live terrain compute kernel driven by
// `src/terrain/terrain_dx12.cpp` does so.
//
// The block provides:
//   * The push data (TerrainShaderIO) as `pc.terrain`.
//   * Load macros for the pushed buffers (`TERRAIN_BUILD.X`,
//     `TERRAIN_GEOMETRY(i).X`, `TERRAIN_TESS_TABLE.X`, `TERRAIN_TRI_TABLE.X`,
//     `TERRAIN_VIEW.X`) and offset-based store / atomic macros for the
//     members of TerrainBuilding and of the readback.
//   * Heap slot pairs for the image inputs (TERRAIN_HEIGHT_MAP,
//     TERRAIN_MATERIAL_MAP, WATER_SURFACE_HEIGHT_MAP, MAT_EVAL_TEXTURE(idx));
//     terrain_material_utils.h and terrain_tessellation.h sample through
//     the HEAP_PAIR_* accessors with them.
//
// `TERRAIN_VIEW` is not read by any terrain shader; the frame-info address
// travels in the push struct so the interface stays uniform across pipelines.
#if defined(TERRAIN_HEAP_PIPELINE) && !defined(__cplusplus)

#include "renderer/render_shaderio.h"  // FrameInfo, TerrainShaderOutput
#include "heap_resources.h"

// Tessellation table can have one or two TessellationTable entries
// depending on whether triangle splitting is enabled.  The C++ side
// sizes `TessellationTableDx12::m_ubo` as `sizeof(TessellationTable) *
// (withTriangles ? 2 : 1)` so the shader-side struct must mirror the same
// conditional layout.  Every shader that accesses `triTable.X` MUST
// compile with TESS_USE_TRIANGLE_SPLITTING defined so the CPU and shader layouts match.
struct TerrainTessTableUbo
{
  TessellationTable tessTable;
#if defined(TESS_USE_TRIANGLE_SPLITTING) && (TESS_USE_TRIANGLE_SPLITTING != 0)
  TessellationTable triTable;
#endif
};

// Bindless texture slot lookup.  Backed by the same buffer the RT
// pipeline already populates (`Renderer::m_rtBindlessTextureSlotsBuffer`),
// so terrain and RT share a single descriptor-heap mapping; the host just
// copies the address into the push struct.
struct TerrainBindlessTextureSlot
{
  uint imageSlot;
  uint samplerSlot;
};

// The kernels read the push data as `pc.terrain.*`.
struct TerrainPushDataBlock
{
  TerrainShaderIO terrain;
};
PUSH_DATA(TerrainPushDataBlock, pc);

// Whole-struct loads; the compiler keeps only the members a kernel reads.
#define TERRAIN_VIEW addrLoad<FrameInfo>(pc.terrain.frameInfoAddress)
#define TERRAIN_GEOMETRY(_i) addrLoad<TerrainGeometry>(pc.terrain.geometriesAddress, (_i))
#define TERRAIN_BUILD addrLoad<TerrainBuilding>(pc.terrain.buildingAddress)
#define TERRAIN_TESS_TABLE addrLoad<TerrainTessTableUbo>(pc.terrain.tessTableAddress).tessTable
#if defined(TESS_USE_TRIANGLE_SPLITTING) && (TESS_USE_TRIANGLE_SPLITTING != 0)
#define TERRAIN_TRI_TABLE addrLoad<TerrainTessTableUbo>(pc.terrain.tessTableAddress).triTable
#endif

// Member-granular access to TerrainBuilding by the *_OFFSET constants above
// and to the readback by render_shaderio.h's TERRAIN_SHADER_OUTPUT_*_OFFSET
// (`_FIELD` is the upper-case member name).
#define TERRAIN_BUILD_LOAD(_T, _FIELD) addrLoadAt<_T>(pc.terrain.buildingAddress, TERRAIN_BUILDING_##_FIELD##_OFFSET)
#define TERRAIN_BUILD_STORE(_T, _FIELD, _v)                                                                            \
  addrStoreAt<_T>(pc.terrain.buildingAddress, TERRAIN_BUILDING_##_FIELD##_OFFSET, (_v))
#define TERRAIN_BUILD_ATOMIC_ADD(_FIELD, _v)                                                                           \
  addrAtomicAdd(pc.terrain.buildingAddress, TERRAIN_BUILDING_##_FIELD##_OFFSET, (_v))
#define TERRAIN_READBACK_STORE(_T, _FIELD, _v)                                                                         \
  addrStoreAt<_T>(pc.terrain.readbackAddress, TERRAIN_SHADER_OUTPUT_##_FIELD##_OFFSET, (_v))
#define TERRAIN_READBACK_ATOMIC_ADD(_FIELD, _v)                                                                        \
  addrAtomicAdd(pc.terrain.readbackAddress, TERRAIN_SHADER_OUTPUT_##_FIELD##_OFFSET, (_v))

// Per-BLAS cluster counter (ClusterBlasArgs::clasAddressCount) of instance `_i`.
#define TERRAIN_BLAS_INFO_ATOMIC_ADD_COUNT(_i, _v)                                                                     \
  addrAtomicAdd(addrElem(BlasBuildInfo, TERRAIN_BUILD.blasBuildInfos, (_i)), BLAS_BUILD_INFO_CLAS_ADDRESS_COUNT_OFFSET, (_v))

// GPU virtual address of a generated-vertex range for an instantiate record,
// and the shader address of that range back from the record.
uint64_t terrainGenVerticesGpuVa(uint32_t vertexOffset)
{
  return TERRAIN_BUILD.genVerticesGpuVa + uint64_t(vertexOffset) * 12ull;
}
uint64_t terrainGenVerticesShaderAddress(uint64_t gpuVa)
{
  return TERRAIN_BUILD.genVertices + (gpuVa - TERRAIN_BUILD.genVerticesGpuVa);
}
// Same pair for the per-BLAS CLAS address slices.
uint64_t terrainBlasClusterAddressesGpuVa(uint32_t referenceOffset)
{
  return TERRAIN_BUILD.blasClusterAddressesGpuVa + uint64_t(referenceOffset) * 8ull;
}
uint64_t terrainBlasClusterAddressesShaderAddress(uint64_t gpuVa)
{
  return TERRAIN_BUILD.blasClusterAddresses + (gpuVa - TERRAIN_BUILD.blasClusterAddressesGpuVa);
}

// Heap `texSlot, samSlot` pairs of the terrain maps, consumed through the
// HEAP_PAIR_* accessors of misc_utils.h (same convention as raytrace_common.h).
// Water surface and height map share a linear+clamp sampler (set up in
// TerrainDx12::initSamplers); only one sampler slot travels.
#define TERRAIN_HEIGHT_MAP pc.terrain.heightMapTexSlot, pc.terrain.heightMapSamplerSlot
#define TERRAIN_MATERIAL_MAP pc.terrain.materialMapTexSlot, pc.terrain.materialMapSamplerSlot
#define WATER_SURFACE_HEIGHT_MAP pc.terrain.waterSurfaceTexSlot, pc.terrain.heightMapSamplerSlot

// Bindless material textures.  Same defensive pattern as the RT pipeline
// (raytrace_common.h):
//   * Index clamp so callers that forget the isTexturePresent(tinfo)
//     guard still index inside the slot table.
//   * Base-address NULL guard so a push before the bindless slots exist falls
//     back to slot 0 (nvdx12's reserved null UAV: the load is safe, the sample
//     is not meaningful) instead of trapping.
uint terrainMatEvalImageSlot(uint idx)
{
  if(pc.terrain.bindlessTextureSlotsAddress == uint64_t(0) || pc.terrain.bindlessTextureCount == 0u)
    return 0u;
  uint safe = min(idx, max(pc.terrain.bindlessTextureCount, 1u) - 1u);
  return addrLoad<TerrainBindlessTextureSlot>(pc.terrain.bindlessTextureSlotsAddress, safe).imageSlot;
}
uint terrainMatEvalSamplerSlot(uint idx)
{
  if(pc.terrain.bindlessTextureSlotsAddress == uint64_t(0) || pc.terrain.bindlessTextureCount == 0u)
    return 0u;
  uint safe = min(idx, max(pc.terrain.bindlessTextureCount, 1u) - 1u);
  return addrLoad<TerrainBindlessTextureSlot>(pc.terrain.bindlessTextureSlotsAddress, safe).samplerSlot;
}

// MAT_EVAL_TEXTURE(idx) is the `texSlot, samSlot` pair of bindless texture
// `idx`; terrain_tessellation.h samples through HEAP_PAIR_TEX_SAMPLE_LOD_2D.
#define MAT_EVAL_TEXTURE(_idx) terrainMatEvalImageSlot(uint(_idx)), terrainMatEvalSamplerSlot(uint(_idx))

#endif  // TERRAIN_HEAP_PIPELINE && !__cplusplus
#ifndef __cplusplus
#include "misc_utils.h"  // M_PI
// Mirror of wind_shaderio.h's WindEmitter, field for field. Duplicated rather than
// included: wind_shaderio.h declares ShaderParameters, ShaderIO and workgroupSize, names the
// forest and RT headers also use. The layout is natural, so keep both in step: a mismatch
// reads garbage rather than failing to build.
struct TerrainWaterSource
{
  vec2  position;
  float strength;
  float radius;

  float    frequency;
  float    phase;
  uint32_t flags;

  float height;
  vec2  _pad;
};

static const uint32_t TERRAIN_WATER_SOURCE_ACTIVE  = 0x1;   // EMITTER_FLAG_ACTIVE
static const uint32_t TERRAIN_WATER_SOURCE_IMPULSE = 0x4;   // EMITTER_FLAG_IMPULSE
static const uint32_t TERRAIN_WATER_SOURCE_FINE    = 0x10;  // EMITTER_FLAG_SURFACE_FINE
static const uint32_t TERRAIN_WATER_SOURCE_MAX     = 64u;   // MAX_WIND_EMITTERS

// Rings raised by whatever is disturbing the water: rotor downwash, a spell
// impact, anything else that registers a wind emitter.
//
// Keyed on the source position, which makes the phase k*r - w*t: a genuine
// circular wave whose speed is a number in meters per second.  It cannot come
// from the air solver instead, which is diffusion-only and so carries no waves.
static const float TERRAIN_WATER_RING_WL    = 2.60;  // crest spacing, meters
static const float TERRAIN_WATER_RING_SPEED = 1.50;  // meters per second, outward
// A blast front is not a rotor ripple and cannot share its speed: the impulse
// lasts 0.15 s, so at 1.5 m/s the front would cover 20 cm before the source went
// quiet.  Ten meters a second carries the front about 11 m before
// WindDx12::updateExplosions removes the emitter (1.15 s).
static const float TERRAIN_WATER_BLAST_SPEED = 10.0;
// Seconds over which a blast's surface disturbance dies away.
static const float TERRAIN_WATER_BLAST_LIFE = 0.85;
static const float TERRAIN_WATER_RING_AMP   = 0.090;  // meters
static const float TERRAIN_WATER_RING_REACH = 1.00;   // multiples of the emitter radius
// Floor on that reach, in meters.  The emitter radius is an aerodynamic
// quantity -- 5 m for the aircraft -- and a rotor wash spreads much wider on a
// water surface than the wind emitter that drives the air solve.
static const float TERRAIN_WATER_RING_MIN_REACH = 28.0;
// How much of the water column a forced ring may use.  A wave breaks when its
// height passes about 0.78 of the depth, the solitary-wave limit; this is an
// amplitude, half of that height, hence 0.39.
//
// Higher than the swell's fraction because a rotor or a blast drives the
// surface rather than riding it: a downwash on a 5 cm puddle visibly shoves the
// water aside, where a gravity wave that size cannot exist.
static const float TERRAIN_WATER_RING_DEPTH_FRAC = 0.39;

// Depth over which the RT hit normal is leveled over standing water, and how far a mound may
// stand proud before it keeps its own. The feather matches PUDDLE_SURFACE_DEPTH, so no band
// shades as a mirror while being sampled as ground.
static const float TERRAIN_WATER_NORMAL_FEATHER  = 0.015;
static const float TERRAIN_WATER_NORMAL_OVERHANG = 0.20;

// Distance over which the surface stops being displaced, in meters.  Set far
// enough out to keep every lake a viewer can stand beside; it exists only to
// stop the tessellator refining water on the far side of the map, where a swell
// really is sub-pixel.  The displacement costs a couple of percent of frame
// time at most, so there is little to buy back by fading earlier.
static const float TERRAIN_WATER_WAVE_NEAR = 400.0;
static const float TERRAIN_WATER_WAVE_FAR  = 900.0;

// Peak swell amplitude in meters, on open water.
//
// Kept small because this is real geometry: it moves the silhouette, the
// waterline and the reflection together, so it reads far stronger than the same
// number applied to a normal.  Every body of water comes out of the puddle bake
// and so is at most kPuddleMaxDepth deep: ponds, not open sea.
//
// This is the binding cap for anything deeper than AMP/DEPTH_FRAC, about 23 cm,
// so it sets the swell in the deep ponds and leaves everything shallower to the
// depth-proportional cap below, untouched by changes here.
static const float TERRAIN_WATER_SWELL_AMP = 0.050;

// A wave cannot be taller than the water carrying it.  Real waves break at a
// steepness set by depth, and without this a swell sized for a meter-deep pond
// punches through the bed of a shallow one -- crests in mid air over dry
// ground, troughs below the bottom.  Capping the amplitude at a fraction of the
// local depth is the cheap version of that limit, and it also makes the swell
// fade out on its own approaching the shore.
//
// Well below the breaking limit, because shallow water seen from just above its
// own surface shows the swell nearly edge-on, where a few centimeters on a
// three-meter wave reads as corrugation rather than as water.  Detail at that
// scale belongs to the ripple normals instead.
static const float TERRAIN_WATER_SWELL_DEPTH_FRAC = 0.22;

// Small self-contained value noise, for warping the swell.
//
// The shading side has one of these, but this header is compiled into the
// tessellator too and cannot reach it, and the warp has to be identical on both
// or the geometry and its normal describe different surfaces.
float terrainWaterHash(vec2 c)
{
  uvec2 u = uvec2(ivec2(c) + ivec2(32768, 32768));
  uint  h = u.x * 374761393u + u.y * 668265263u;
  h       = (h ^ (h >> 13)) * 1274126177u;
  return float(h ^ (h >> 16)) * (1.0 / 4294967296.0);
}

float terrainWaterNoise(vec2 p)
{
  vec2  i = floor(p);
  vec2  f = p - i;
  vec2  w = f * f * (3.0 - 2.0 * f);
  float a = terrainWaterHash(i);
  float b = terrainWaterHash(i + vec2(1.0, 0.0));
  float c = terrainWaterHash(i + vec2(0.0, 1.0));
  float d = terrainWaterHash(i + vec2(1.0, 1.0));
  return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}

// Local horizontal wind speed, bilinearly, in m/s.
float terrainWaterWindSpeed(vec2 worldXZ, uint64_t vel, uvec2 res, uvec2 size)
{
  if(vel == uint64_t(0) || res.x == 0u || res.y == 0u)
    return 0.0;

  vec2 fres = vec2(res);
  vec2 fsz  = max(vec2(size), vec2(1.0, 1.0));
  // Cell x sits at uv = x / res, as in the solver's gridToWorld.
  vec2 loc = clamp((worldXZ + fsz * 0.5) / fsz, vec2(0.0, 0.0), vec2(1.0, 1.0)) * fres;

  ivec2 c0 = ivec2(floor(loc));
  vec2  fr = loc - vec2(c0);
  ivec2 lo = clamp(c0, ivec2(0, 0), ivec2(res) - 1);
  ivec2 hi = clamp(c0 + 1, ivec2(0, 0), ivec2(res) - 1);
  int   w  = int(res.x);

  vec2 v00 = vec2(SHIO_LOAD(F32Buffer, vel, 4 * (lo.x + lo.y * w) + 0), SHIO_LOAD(F32Buffer, vel, 4 * (lo.x + lo.y * w) + 2));
  vec2 v10 = vec2(SHIO_LOAD(F32Buffer, vel, 4 * (hi.x + lo.y * w) + 0), SHIO_LOAD(F32Buffer, vel, 4 * (hi.x + lo.y * w) + 2));
  vec2 v01 = vec2(SHIO_LOAD(F32Buffer, vel, 4 * (lo.x + hi.y * w) + 0), SHIO_LOAD(F32Buffer, vel, 4 * (lo.x + hi.y * w) + 2));
  vec2 v11 = vec2(SHIO_LOAD(F32Buffer, vel, 4 * (hi.x + hi.y * w) + 0), SHIO_LOAD(F32Buffer, vel, 4 * (hi.x + hi.y * w) + 2));

  return length(mix(mix(v00, v10, fr.x), mix(v01, v11, fr.x), fr.y));
}

// How much faster the swell runs for a given wind. Saturating, so a gale does not
// send it off at an implausible rate.
static const float TERRAIN_WATER_WIND_HALF = 4.0;  // m/s at which the boost is half its maximum
static const float TERRAIN_WATER_WIND_RATE = 3.2;  // multiplier added at full saturation

float terrainWaterWaveHeight(vec2 worldXZ, float depth, float timeMs, uint64_t sources, uint32_t sourceCount, vec2 viewXZ, uint64_t windVel, uvec2 windRes, uvec2 windSize)
{
  // Most calls come from dry ground. Water this shallow gets no swell (its
  // amplitude ramps in from 0.05 m) and no rings: cutting them here (at most
  // 0.39 * 0.02 = 8 mm) leaves a step too small to see.
  if(depth <= 0.02)
    return 0.0;

  float viewFade = 1.0 - smoothstep(TERRAIN_WATER_WAVE_NEAR, TERRAIN_WATER_WAVE_FAR, distance(worldXZ, viewXZ));
  if(viewFade <= 0.001)
    return 0.0;

  const float kTwoPi   = 2.0 * M_PI;
  const float kGravity = 9.81;
  // The swell runs at a speed the weather sets, by scaling the absolute time:
  // every train speeds up together. The phases stay coherent only where the
  // local wind is uniform and steady; across a wind gradient the phase offset
  // grows with the session time.
  float windSpd   = terrainWaterWindSpeed(worldXZ, windVel, windRes, windSize);
  float windBoost = 1.0 + TERRAIN_WATER_WIND_RATE * (windSpd / (windSpd + TERRAIN_WATER_WIND_HALF));
  float t         = timeMs * 0.001 * windBoost;

  // Rings first: they exist even on water too shallow to carry a swell, which
  // is most of the map.
  float rings = 0.0;
  if(sources != uint64_t(0) && sourceCount != 0u)
  {
    float ringAmp = min(TERRAIN_WATER_RING_AMP, TERRAIN_WATER_RING_DEPTH_FRAC * depth);
    float k       = kTwoPi / TERRAIN_WATER_RING_WL;
    float w       = k * TERRAIN_WATER_RING_SPEED;

    uint32_t n = min(sourceCount, TERRAIN_WATER_SOURCE_MAX);
    for(uint32_t i = 0u; i < n; ++i)
    {
      TerrainWaterSource e = addrLoad<TerrainWaterSource>(sources, i);
      if((e.flags & TERRAIN_WATER_SOURCE_ACTIVE) == 0u)
        continue;

      // Fine sources (a wading player) stir the surface without displacing it: the ring
      // train cannot be shorter than the swell's alias limit, far larger than the source.
      // Their disturbance arrives through the stir field as roughness, ripples and foam.
      if((e.flags & TERRAIN_WATER_SOURCE_FINE) != 0u)
        continue;

      float reach = max(max(e.radius, 1.0) * TERRAIN_WATER_RING_REACH, TERRAIN_WATER_RING_MIN_REACH);
      float r     = length(worldXZ - e.position);
      if(r >= reach)
        continue;

      // A blast is a transient, so its wave has to arrive rather than simply be
      // there, or the pattern exists everywhere inside the reach from the first
      // frame and the whole lake flickers once.
      if((e.flags & TERRAIN_WATER_SOURCE_IMPULSE) != 0u)
      {
        float front = e.phase * TERRAIN_WATER_BLAST_SPEED;
        if(r > front)
          continue;
      }

      // A circular wave's amplitude falls as the inverse square root of the distance,
      // which keeps a disturbance local well inside the reach. Capped inside the source,
      // where the wave has not begun to spread.
      float r0     = max(e.radius, 0.05);
      float spread = sqrt(r0 / max(r, r0));
      // Fade to nothing at the edge of the reach, or the ring pattern ends on a
      // hard circle. Squared so the center keeps most of the amplitude.
      float env = 1.0 - r / reach;
      env *= env * spread;
      // No altitude term here: Aircraft::updateWindInteraction already folds
      // height into the emitter strength through an altitudeFactor that decays
      // exponentially above the ground-effect height.
      //
      // Emitter strengths are small -- an aircraft sits near 0.4 -- so normalize
      // rather than clamp, or nothing would reach full amplitude.
      float lead = 1.0;
      if((e.flags & TERRAIN_WATER_SOURCE_IMPULSE) != 0u)
      {
        env *= smoothstep(0.0, 0.30, abs(e.frequency)) * exp(-e.phase / TERRAIN_WATER_BLAST_LIFE);
        lead = smoothstep(0.0, 3.0, e.phase * TERRAIN_WATER_BLAST_SPEED - r);
      }
      else
      {
        env *= smoothstep(0.0, 0.30, abs(e.strength));
      }

      rings += ringAmp * env * viewFade * lead * sin(k * r - w * t);
    }
  }

  // Bound the superposition: rings sum over every active source, of which there
  // are as many as there are aircraft in the fleet.  The shading decides a point
  // is dry ground poking through the surface by comparing the hit against the
  // highest crest the wave is allowed to reach, so a crest above that allowance
  // has its water stripped off and the bed appears on the surface.
  rings = clamp(rings, -TERRAIN_WATER_RING_AMP, TERRAIN_WATER_RING_AMP);

  float amp = min(TERRAIN_WATER_SWELL_AMP, TERRAIN_WATER_SWELL_DEPTH_FRAC * depth) * smoothstep(0.05, 0.70, depth) * viewFade;
  if(amp <= 1e-4)
    return rings;

  // Two wave trains, chosen by depth and cross-faded rather than scaled.  A
  // hand's depth of water cannot carry a four-meter swell; what it can carry is
  // fine, quick chop.  Cross-faded because stretching a wavelength spatially
  // warps the phase and rings the result.
  float bigWeight = smoothstep(0.10, 0.45, depth);

  // Warp the sampling position with slow noise before the trains see it.
  //
  // Three plane waves interfere into a doubly-periodic pattern, which is
  // invisible under the noise ripples and obvious on calm water where they have
  // faded out: a regular lattice in the highlights across a whole lake.  No
  // choice of wavelengths fixes that, a sum of sines being periodic by
  // construction, but a domain warp does.  Two octaves, both far longer than any
  // train, so each wave still looks like a wave locally.
  vec2 warp =
      vec2(terrainWaterNoise(worldXZ * 0.031 + vec2(11.3, 4.7)), terrainWaterNoise(worldXZ * 0.023 + vec2(31.9, 17.1))) - 0.5;
  warp += 0.45 * (vec2(terrainWaterNoise(worldXZ * 0.079 + vec2(5.1, 23.3)), terrainWaterNoise(worldXZ * 0.061 + vec2(41.7, 8.9))) - 0.5);
  worldXZ += warp * 9.0;

  vec2 d0 = vec2(0.94, 0.34), d1 = vec2(-0.38, 0.93), d2 = vec2(0.21, -0.98);
  // Trains shorter than ~2.3 m alias in the RT normal reconstruction (which
  // differentiates this displaced height field) and turn the water into a sky
  // mirror; finer detail belongs to the ripple normals in raytrace_forest_utils.h.
  float k0 = kTwoPi / mix(2.60, 3.60, bigWeight);
  float k1 = kTwoPi / 2.30;
  float k2 = kTwoPi / mix(3.40, 5.30, bigWeight);

  float h = 0.50 * sin(dot(worldXZ, d0) * k0 - sqrt(kGravity * k0) * t);
  h += 0.30 * sin(dot(worldXZ, d1) * k1 - sqrt(kGravity * k1) * t + 1.7);
  h += 0.20 * sin(dot(worldXZ, d2) * k2 - sqrt(kGravity * k2) * t + 4.1);
  // Bound the sum, not each term: the swell and the ring caps are independent and
  // together could reach the bed, where terrainWaterClamp would return the ground in
  // trough-shaped shards. 0.55 of the depth keeps every trough above the bed.
  float total = amp * h + rings;
  float limit = 0.55 * depth;
  return clamp(total, -limit, limit);
}

#endif  // !__cplusplus


#ifdef __cplusplus
}  // namespace
#endif

#endif
