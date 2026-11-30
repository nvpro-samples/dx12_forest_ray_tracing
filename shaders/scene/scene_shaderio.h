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

// Authoritative scene shader I/O — every struct here is mapped 1:1 between
// GPU shaders and the CPU code that allocates the matching buffers / heap
// slots / push-data uploads. Producer files:
//   - src/scene/scene_dx12.cpp                  (Scene struct, geometries,
//                                              materials, OMM, instance metadata,
//                                              zone / partition tables)
//   - src/scene/wind_dx12.cpp                   (velocity / dust /
//                                              plant deflection buffer addresses)
//   - src/scene/light_dx12.cpp                  (light sphere BLAS, light
//                                              instance writer)
//   - src/scene/scattered_objects_dx12.cpp      (scattered-object instance writer)
//   - src/scene/aircraft_dx12.cpp               (aircraft instance writer)
//   - src/terrain/terrain_dx12.cpp              (terrain geometry table)
//   - src/forest/forest_dx12_*.cpp              (plant geometries, OMM sparse pool;
//                                              forest_6 writes plant instance metadata)
// PerInstanceIndexMetadata is written every frame by the various
// *_write_instances.comp.hlsl shaders and consumed by the RT closest-hit
// shaders in shaders/renderer/.
#ifndef SCENE_SHADERIO_H
#define SCENE_SHADERIO_H


#ifndef __cplusplus
#include "rtas_shaderio.h"
#include "shaderio_core.h"
#include "misc_utils.h"  // roundEven
#include "nvpro/dh_scn_desc.h"
#include "scene/instance_records.h"  // zeroTransform3x4
#define INLINE
#else
#include <cstddef>
#include <string>
#include <glm/glm.hpp>
#define INLINE inline
using namespace glm;

namespace scene_shaderio {
#endif


#define C_STACK_MAX 3.402823466e+38f

INLINE float int_to_float_m11(const int32_t v, const int32_t bitsPerComponent)
{
  const int32_t  b    = bitsPerComponent;
  const uint32_t shft = uint32_t(24 - b);
  return (v >= 0) ? (uintBitsToFloat(0x3F800000u | (uint32_t(v) << shft)) - 1.0f) :
                    (uintBitsToFloat((0x80000000u | 0x3F800000u) | (uint32_t(-v) << shft)) + 1.0f);
}

INLINE uint32_t compress_unit_vec_bits(vec3 nv, const int32_t bitsPerComponent)
{
  // map to octahedron and then flatten to 2D (see 'Octahedron Environment Maps' by Engelhardt & Dachsbacher)
  if((nv.x < C_STACK_MAX) && !isinf(nv.x))
  {
    const int32_t  b    = bitsPerComponent;
    const uint32_t mask = (b == 32) ? ~0u : ((1u << b) - 1u);
    const int32_t  maxQ = int32_t(mask >> 1);  // 2^(b-1)-1
    const float    d    = float(maxQ) / (abs(nv.x) + abs(nv.y) + abs(nv.z));
    int32_t        x    = int32_t(roundEven(nv.x * d));
    int32_t        y    = int32_t(roundEven(nv.y * d));

    if(nv.z < 0.0f)
    {
      const int32_t maskx = x >> 31;
      const int32_t masky = y >> 31;
      const int32_t tmp   = maxQ + maskx + masky;
      const int32_t tmpx  = x;
      x                   = (tmp - (y ^ masky)) ^ maskx;
      y                   = (tmp - (tmpx ^ maskx)) ^ masky;
    }

    const uint32_t ux     = uint32_t(x + maxQ) & mask;
    const uint32_t uy     = uint32_t(y + maxQ) & mask;
    const uint32_t packed = (uy << b) | ux;

    // b-bits-per-component sentinel occupies exactly lower 2*b bits
    const uint32_t sentinel = (~0u) >> (32u - 2u * uint32_t(b));
    if(packed == sentinel)
      return sentinel - 1u;
    return packed;
  }
  else
  {
    // return the b-bits-per-component sentinel value fully set in lower 2*b bits
    const int32_t b = bitsPerComponent;
    return (~0u) >> (32u - 2u * uint32_t(b));
  }
}

INLINE uint32_t compress_unit_vec(vec3 nv)
{
  return compress_unit_vec_bits(nv, 16);
}

INLINE vec3 decompress_unit_vec_bits(uint32_t packed, const int32_t bitsPerComponent)
{
  const int32_t  b        = bitsPerComponent;
  const uint32_t sentinel = (~0u) >> (32u - 2u * uint32_t(b));
  if(packed != sentinel)  // the sentinel marks an invalid / non-finite input
  {
    const uint32_t msk  = (b == 32) ? ~0u : ((1u << b) - 1u);
    const int32_t  maxQ = int32_t(msk >> 1);

    int32_t x = int32_t(packed & msk) - maxQ;
    int32_t y = int32_t((packed >> b) & msk) - maxQ;

    const int32_t maskx = x >> 31;
    const int32_t masky = y >> 31;
    const int32_t tmp0  = maxQ + maskx + masky;
    const int32_t ymask = y ^ masky;
    const int32_t tmp1  = tmp0 - (x ^ maskx);
    const int32_t z     = tmp1 - ymask;

    if(z < 0)
    {
      x = (tmp0 - ymask) ^ maskx;
      y = tmp1 ^ masky;
    }

    const float zf = int_to_float_m11(z, b);
    return normalize(vec3(int_to_float_m11(x, b), int_to_float_m11(y, b), zf));
  }
  else
  {
    return vec3(C_STACK_MAX, C_STACK_MAX, C_STACK_MAX);
  }
}

INLINE vec3 decompress_unit_vec(uint32_t packed)
{
  return decompress_unit_vec_bits(packed, 16);
}
struct BoneWeight
{
  uint32_t boneIndexAndWeight;  // 24b index + 8b weight
};

struct VertexPosition
{
  vec3 position;
};

struct VertexTexcoordNormal
{
  uint32_t octantNormal;
  uint32_t texCoords;
};

// Loaded on the GPU from a raw buffer (natural layout): pad0 keeps the uint64_t
// addresses on 8-byte offsets explicitly on both sides.
struct Geometry
{
  uint32_t triangleCount;
  uint32_t vertexCount;
  uint32_t numNonOMMVertices;
  uint32_t pad0;
  uint64_t positions;
  uint64_t texcoordNormals;
  uint64_t triangles;
  uint64_t perTriangleMaterialIndex;
};

// Packing of the sparse OMM records written by the bake shader
// (libs/ommlod/shaders/ommlod_omm_bake.hlsl). The values mirror the
// OMMLOD_SPARSE_* constants of libs/ommlod/include/ommlod_gpu_types.h and are
// pinned to them by static_asserts in src/forest/forest_dx12_accel.cpp.
static const uint32_t OMM_SPARSE_NORMAL_BITS    = 14u;
static const uint32_t OMM_SPARSE_NORMAL_MASK    = 0xFFFFFFFu;
static const uint32_t OMM_SPARSE_MATERIAL_SHIFT = 28u;
static const uint32_t OMM_SPARSE_UV_MASK        = 0xFFFu;
static const uint32_t OMM_SPARSE_UV_V_SHIFT     = 12u;
static const uint32_t OMM_SPARSE_AO_MASK        = 0xFFu;
static const uint32_t OMM_SPARSE_AO_SHIFT       = 24u;
static const uint32_t OMM_SPARSE_AO_SCALE       = 4u;

struct OmmSparseData
{
  // Octant encoded normal and material Index
  uint32_t nrmMtrl;
  // 12 bits for each UV coordinate, 8 bits for relative ambient occlusion between OMM approximation and ground truth
  uint32_t uvAo;
};

struct OmmSparseBlock
{
  uint32_t baseIndex;
  uint32_t bitmask;
};

struct InstanceMetadata
{
  uint32_t geometryIndex;
  uint32_t materialIndex;
};

static const uint32_t MATERIAL_FLAG_NONE   = 0u;
static const uint32_t MATERIAL_FLAG_LEAF   = 0x1u << 0;
static const uint32_t MATERIAL_FLAG_NEEDLE = 0x1u << 1;
static const uint32_t MATERIAL_FLAG_BARK   = 0x1u << 2;

static const uint32_t MATERIAL_FLAGS_MASK               = 0x0000FFFFu;
static const uint32_t MATERIAL_TEXTURE_UV_DENSITY_SHIFT = 16u;

#ifndef __cplusplus
INLINE uint32_t materialMetadataFlags(uint32_t metadata)
{
  return metadata & MATERIAL_FLAGS_MASK;
}

INLINE float materialMetadataAverageTextureUvDensity(uint32_t metadata)
{
  return unpackHalf2x16(metadata).y;
}
#endif


struct OmmMetadata
{
  uint32_t subdivisionLevel;
  // material index for the first source material. Sparse data entries store an offset from this base index.
  uint32_t baseMaterialIndex;

  // index of first sparse block for this OMM (into scene.ommSparseBlocksBase buffer)
  uint32_t sparseBlockIndex;
  uint32_t pad;
};


static const uint32_t ZONES_MIP_LEVELS      = 10u;
static const uint32_t ZONES_LEAVES_PER_AXIS = 1u << (ZONES_MIP_LEVELS - 1);
static const uint32_t ZONES_MAX_INSTANCES   = 1024u;

INLINE uint32_t getLeafZoneCount()
{
  return ZONES_LEAVES_PER_AXIS * ZONES_LEAVES_PER_AXIS;
}


INLINE uint32_t getTotalZoneCount()
{
  return (4u * ZONES_LEAVES_PER_AXIS * ZONES_LEAVES_PER_AXIS - 1u) / 3u;
}

INLINE uint32_t getZoneCountAtLevel(uint32_t level)
{
  if(level >= ZONES_MIP_LEVELS)
    return 0u;
  uint32_t dim = ZONES_LEAVES_PER_AXIS >> level;
  return dim * dim;
}

INLINE uint32_t getZoneOffsetAtLevel(uint32_t level)
{
  if(level >= ZONES_MIP_LEVELS)
    return getTotalZoneCount();
  uint32_t offset = 0u;
  uint32_t dim    = ZONES_LEAVES_PER_AXIS;
  for(uint32_t l = 0u; l < level; ++l, dim >>= 1)
  {
    offset += dim * dim;
  }
  return offset;
}

// Where a global zone index sits in the mip pyramid: its level, its index
// within that level and the level's dimension (zones per axis).  The zone
// buffer stores every level back to back, finest first, so the level is found
// by walking the level sizes.  An index past the last level leaves `level` at
// 0, `local` untouched and `dim` at 0 (the callers' out-of-range behavior).
struct ZoneLocation
{
  uint32_t level;
  uint32_t local;
  uint32_t dim;
};

INLINE ZoneLocation findZoneLevel(uint32_t idx)
{
  ZoneLocation loc;
  loc.level = 0u;
  loc.dim   = ZONES_LEAVES_PER_AXIS;

  uint32_t offset = 0u;
  for(uint32_t l = 0u; l < ZONES_MIP_LEVELS; ++l)
  {
    uint32_t levelSize = loc.dim * loc.dim;
    if(idx < offset + levelSize)
    {
      loc.level = l;
      idx -= offset;
      break;
    }
    offset += levelSize;
    loc.dim >>= 1;
  }
  loc.local = idx;
  return loc;
}

INLINE uvec4 getChildZoneIndices(uint32_t idx)
{
  const ZoneLocation loc = findZoneLevel(idx);

  // If already at finest level (level 0), return sentinel values
  if(loc.level == 0u)
    return uvec4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

  uint32_t x = loc.local % loc.dim;
  uint32_t y = loc.local / loc.dim;

  uint32_t childLevel = loc.level - 1u;
  uint32_t childDim   = ZONES_LEAVES_PER_AXIS >> childLevel;

  // Calculate child positions
  uint32_t childX = x << 1;
  uint32_t childY = y << 1;

  uint32_t childOffset = getZoneOffsetAtLevel(childLevel);

  // Calculate the 4 children indices
  uint32_t child0 = childOffset + (childY * childDim + childX);
  uint32_t child1 = childOffset + (childY * childDim + childX + 1u);
  uint32_t child2 = childOffset + ((childY + 1u) * childDim + childX);
  uint32_t child3 = childOffset + ((childY + 1u) * childDim + childX + 1u);

  return uvec4(child0, child1, child2, child3);
}

struct ZonePartitionInfo
{
  uint32_t partitionIndex;  // inner nodes: own partition index, leaf nodes: own or youngest ancestor's partition index
  uint16_t ownsPartition;   // 1 = this zone owns a partition slot (parent full, local not full)
  uint16_t isUpdated;       // 1 = this zone changed its partition and all its instances need to be reassigned.
};

struct Scene
{
  uint64_t geometries;
  uint64_t materials;

  uint64_t instances;
  uint64_t perInstanceIndexMetadata;
  uint64_t perOmmMetadata;
  uint32_t ommMetadataCount;
  uint32_t _padOmmMetadataCount;

  uvec2 windResolution;
  uvec2 sceneSize;

  uint64_t airVelocity;
  // The wind emitter table is deliberately not here: this struct is uploaded
  // only during load, before any aircraft or blast registers an emitter. It
  // lives on the per-frame FrameInfo (shading) and TerrainBuilding (tessellation).
  uint64_t airDustDensity;    // Simulated dust density field (kicked up by wind, settles over time)
  uint64_t plantDeflection;   // Plant deflection state (vec4: deflection XZ, velocity XZ) for inertia
  uint64_t windLodMagnitude;  // Peak plant-deflection magnitude for LOD decisions (with slow decay)
  uint64_t materialMetadata;  // packed uint32 per material: flags in low 16 bits, fp16 UV density in high 16 bits
  uint32_t materialCount;
  uint32_t _padMaterialCount;

  uint64_t terrainGeometries;
  uint64_t terrainMaterialLayout;

  uint64_t instanceZoneCounters;
  uint64_t zonePerPartition;

  uint64_t zonePartitionInfo;

  // OMM sparse data: base device addresses and total counts (for indexing and debugging)
  uint64_t ommSparseBlocksBase;
  uint64_t ommSparseDataBase;
  uint32_t ommSparseBlockCount;
  uint32_t ommSparseDataCount;
};

#ifdef __cplusplus
// The HLSL side reads it through addrLoad; tests/shaders/headers_shared.comp.hlsl asserts the same size.
static_assert(sizeof(Scene) == 176, "scene_shaderio::Scene size");
static_assert(offsetof(Geometry, positions) == 16, "scene_shaderio::Geometry::positions offset");
static_assert(sizeof(Geometry) == 48, "scene_shaderio::Geometry size");
#else
INLINE bool sceneMaterialIndexValid(Scene scene, uint32_t materialIndex)
{
  return scene.materialCount != 0u && materialIndex < scene.materialCount;
}

INLINE uint32_t safeSceneMaterialIndex(Scene scene, uint32_t materialIndex)
{
  return sceneMaterialIndexValid(scene, materialIndex) ? materialIndex : 0u;
}
#endif


INLINE uint32_t getLeafZoneIndex(uvec2 sceneSize, vec3 pos)
{
  uint32_t x = uint32_t(clamp(0.5f + pos.x / sceneSize.x, 0.f, 1.f) * ZONES_LEAVES_PER_AXIS);
  uint32_t y = uint32_t(clamp(0.5f + pos.z / sceneSize.y, 0.f, 1.f) * ZONES_LEAVES_PER_AXIS);
  return clamp(x + ZONES_LEAVES_PER_AXIS * y, 0u, getLeafZoneCount() - 1u);
}


// The zone buffer stores all mip levels appended consecutively in a linear
// array (finest level first, ZONES_LEAVES_PER_AXIS zones per axis).
// Returns the parent zone's global index in the next coarser mip level.
INLINE uint32_t getParentZoneIndex(uint32_t idx)
{
  const ZoneLocation loc = findZoneLevel(idx);

  uint32_t x = loc.local % loc.dim;
  uint32_t y = loc.local / loc.dim;

  uint32_t parentLevel = loc.level + 1;
  if(parentLevel >= ZONES_MIP_LEVELS)
    return loc.local;  // Root level has no parent: returns the level-local index unchanged

  uint32_t parentDim = ZONES_LEAVES_PER_AXIS >> parentLevel;
  uint32_t parentX   = x >> 1;
  uint32_t parentY   = y >> 1;
  uint32_t parentIdx = parentY * parentDim + parentX;

  uint32_t parentOffset = getZoneOffsetAtLevel(parentLevel);

  uint32_t parentGlobalIdx = parentOffset + parentIdx;

  // Sanity check: parentGlobalIdx must be within parent level range
  uint32_t parentLevelSize = parentDim * parentDim;
  if(parentGlobalIdx < parentOffset || parentGlobalIdx >= parentOffset + parentLevelSize)
    return 0xFFFFFFFF;  // Out of bounds

  return parentGlobalIdx;
}

static const uint32_t INSTANCE_FLAG_NONE                = uint32_t(0);
static const uint32_t INSTANCE_FLAG_USE_ALBEDO_FIX      = uint32_t(0x1 << 2);
static const uint32_t INSTANCE_FLAG_TRANSFORM_CHANGED   = uint32_t(0x1 << 5);
static const uint32_t INSTANCE_FLAG_TERRAIN_ALBEDO_TINT = uint32_t(0x1 << 6);

// LOD byte (bits 31..24 of PerInstanceIndexMetadata::instanceWriteIndex_lod)
// written for instances that are not plants. Plant LODs run 0..RENDER_LOD_NONE
// (127), so a hit shader excludes every other instance kind with one compare.
// INSTANCE_LOD_TERRAIN_OR_LIGHT also tags the aircraft. INSTANCE_LOD_REMOVED
// tags the metadata of a slot whose instance was removed
// (light_geometry_write_instances.comp.hlsl).
static const uint32_t INSTANCE_LOD_SCATTERED        = uint32_t(0xFD);
static const uint32_t INSTANCE_LOD_TERRAIN_OR_LIGHT = uint32_t(0xFE);
static const uint32_t INSTANCE_LOD_REMOVED          = uint32_t(0xFF);

// PTLAS_PARTITION_INDEX_GLOBAL as the 24-bit partition field of
// PerInstanceIndexMetadata::partitionIndex_flags stores it.
static const uint32_t INSTANCE_PARTITION_GLOBAL = uint32_t(0x00FFFFFF);

// Scattered objects always live in the global partition, so their 24-bit
// partition field carries how they blend into the ground instead (written by
// scattered_objects_write_instances.comp.hlsl, read by the hit shader):
//   bits  0..7   ground blend, 0..255: the distance fade's pull toward the
//                ground color, done before the object shrinks away
//   bits  8..15  contact offset, cm: ground plane height above the instance
//                origin, along its up axis (the origin is bitten into the ground)
//   bits 16..23  contact height, cm: band above the ground plane over which the
//                object takes on the ground color; 0 = no contact band
static const uint32_t SCATTER_META_GROUND_BLEND_SHIFT   = 0u;
static const uint32_t SCATTER_META_CONTACT_OFFSET_SHIFT = 8u;
static const uint32_t SCATTER_META_CONTACT_HEIGHT_SHIFT = 16u;

// The partition index of an instance's metadata, for the debug views that color
// by partition: scattered objects reuse that field (SCATTER_META_*).
INLINE uint32_t instanceMetadataPartitionIndex(uint32_t partitionIndex_flags, uint32_t instanceWriteIndex_lod)
{
  if((instanceWriteIndex_lod >> 24) == INSTANCE_LOD_SCATTERED)
    return INSTANCE_PARTITION_GLOBAL;
  return partitionIndex_flags & 0x00FFFFFFu;
}

struct PerInstanceIndexMetadata
{
  mat3x4 previousTransform;

  // Lower 24 bits stores instanceWriteIndex, upper 8 bits stores lod.
  uint32_t instanceWriteIndex_lod;
  // Lower 24 bits stores partitionIndex, upper 8 bits stores flags.
  uint32_t partitionIndex_flags;
  // Lower 31 bits: global plant index (0x7FFFFFFF = not a plant); bit 31: written this frame (forest only).
  uint32_t instanceForestPlantIndex_updated;

  // Pixel counters packed into a single u32 for atomic operations:
  // bits [15:0]  = current frame counter (atomicAdd target)
  // bits [31:16] = previous frame counter (pingponged from current)
  uint32_t packedPixelCounters;
};

// Byte offset of packedPixelCounters, the member the hit shaders bump atomically.
#ifdef __cplusplus
static_assert(offsetof(PerInstanceIndexMetadata, packedPixelCounters) == 60, "PerInstanceIndexMetadata::packedPixelCounters offset");
static_assert(sizeof(PerInstanceIndexMetadata) == 64, "PerInstanceIndexMetadata size");
#else
static const uint32_t PER_INSTANCE_INDEX_METADATA_PIXEL_COUNTERS_OFFSET = 60;
#endif

// Safe ceiling for atomicAdd on the lower 16 bits — stops incrementing well before overflow.
static const uint32_t PIXEL_COUNTER_SAFE_MAX = 0x7FFFu;
// Sentinel for removal: previous counter saturated, current counter zeroed.
static const uint32_t PIXEL_COUNTER_REMOVAL = 0xFFFF0000u;

INLINE uint32_t getPixelCounterCurrent(uint32_t packed)
{
  return packed & 0xFFFFu;
}

INLINE uint32_t getPixelCounterPrevious(uint32_t packed)
{
  return packed >> 16u;
}

INLINE uint32_t packPixelCounters(uint32_t current, uint32_t previous)
{
  return (current & 0xFFFFu) | ((previous & 0xFFFFu) << 16u);
}

// Pingpong: move current → previous, reset current to 0.
INLINE uint32_t pixelCounterPingpong(uint32_t packed)
{
  return (packed & 0xFFFFu) << 16u;
}

#ifndef __cplusplus

// Metadata written for a slot whose (P)TLAS instance is being removed: a zero
// previous transform, no flags, no plant, and the removal pixel-counter
// sentinel.  `instanceWriteIndexLod` is the packed write index + LOD byte the
// writer wants recorded (the LOD byte identifies the writer, see
// INSTANCE_LOD_* / RENDER_LOD_NONE).  Shared by the light, scattered-object
// and forest instance writers.
PerInstanceIndexMetadata makeRemovalMetadata(uint32_t instanceWriteIndexLod)
{
  PerInstanceIndexMetadata removalMetadata;
  removalMetadata.previousTransform                = zeroTransform3x4();
  removalMetadata.instanceWriteIndex_lod           = instanceWriteIndexLod;
  removalMetadata.partitionIndex_flags             = 0 | (INSTANCE_FLAG_NONE << 24);
  removalMetadata.instanceForestPlantIndex_updated = 0x7FFFFFFF;
  removalMetadata.packedPixelCounters              = PIXEL_COUNTER_REMOVAL;
  return removalMetadata;
}

BUFFER_REF_DECL(ZonePartitionInfo);

// Buffer references: `SHIO_LOAD(GeometryBuffer, addr, i)` reads element i,
// `SHIO_FIELD_LOAD(SceneBuffer, addr)` the single Scene struct.
SHIO_BUFFER_REF_DECLARE_ARRAY(GeometryBuffer, Geometry, , 8);
SHIO_BUFFER_REF_DECLARE_ARRAY(InstanceMetadataBuffer, InstanceMetadata, , 4);
SHIO_BUFFER_REF_DECLARE_ARRAY(MaterialBuffer, GltfShadeMaterial, , 4);
SHIO_BUFFER_REF_DECLARE(SceneBuffer, Scene, , 8);
SHIO_BUFFER_REF_DECLARE_ARRAY(OmmMetadataBuffer, OmmMetadata, , 4);
SHIO_BUFFER_REF_DECLARE_ARRAY(PerInstanceIndexMetadataBuffer, PerInstanceIndexMetadata, , 4);
SHIO_BUFFER_REF_DECLARE_ARRAY(VertexPositionBuffer, VertexPosition, , 4);
SHIO_BUFFER_REF_DECLARE_ARRAY(VertexTexcoordNormalBuffer, VertexTexcoordNormal, , 4);
SHIO_BUFFER_REF_DECLARE_ARRAY(OmmSparseDataBuffer, OmmSparseData, , 4);
SHIO_BUFFER_REF_DECLARE_ARRAY(OmmSparseBlockBuffer, OmmSparseBlock, , 4);


// Encoder / decoder of the OmmSparseData record. The records themselves are
// written by the ommlod bake shader (libs/ommlod/shaders/ommlod_omm_bake.hlsl).
OmmSparseData encodeOmmSparseData(vec2 texCoord, vec3 normal, float relativeAo, uint32_t materialOffset)
{
  texCoord   = clamp(texCoord, vec2(0.f, 0.f), vec2(1.f, 1.f));
  uint32_t n = compress_unit_vec_bits(normal, int32_t(OMM_SPARSE_NORMAL_BITS));
  uint32_t uv = uint32_t(texCoord.x * OMM_SPARSE_UV_MASK) | (uint32_t(texCoord.y * OMM_SPARSE_UV_MASK) << OMM_SPARSE_UV_V_SHIFT);

  // note: AO is a scaling factor to correct OMM AO to match the target AO. This value may be larger than 1!
  uint32_t      quantized_ao = uint32_t(clamp(relativeAo / OMM_SPARSE_AO_SCALE, 0.f, 1.f) * OMM_SPARSE_AO_MASK);
  OmmSparseData data;
  data.nrmMtrl = n | (materialOffset << OMM_SPARSE_MATERIAL_SHIFT);

  data.uvAo = uv | (quantized_ao << OMM_SPARSE_AO_SHIFT);
  return data;
}

void decodeOmmSparseData(OmmSparseData data, out vec2 texCoord, out vec3 normal, out float relativeAo, out uint32_t materialOffset)
{
  normal     = decompress_unit_vec_bits(data.nrmMtrl & OMM_SPARSE_NORMAL_MASK, int32_t(OMM_SPARSE_NORMAL_BITS));
  texCoord.x = (float(data.uvAo & OMM_SPARSE_UV_MASK) / OMM_SPARSE_UV_MASK);
  texCoord.y = (float((data.uvAo >> OMM_SPARSE_UV_V_SHIFT) & OMM_SPARSE_UV_MASK) / OMM_SPARSE_UV_MASK);
  relativeAo = OMM_SPARSE_AO_SCALE * float((data.uvAo >> OMM_SPARSE_AO_SHIFT) & OMM_SPARSE_AO_MASK) / OMM_SPARSE_AO_MASK;
  materialOffset = (data.nrmMtrl >> OMM_SPARSE_MATERIAL_SHIFT);
}

#endif


#ifdef __cplusplus
}  // namespace scene_shaderio
#endif

#endif
