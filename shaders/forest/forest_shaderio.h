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

#ifndef FOREST_SHADERIO_H
#define FOREST_SHADERIO_H

// Shared CPU/GPU layout for the forest pipeline.
//
// Filled on the CPU side primarily by `src/forest/forest_dx12_init.cpp` and
// `src/forest/forest_dx12_write_instances.cpp`, and consumed on the GPU side by
// every `shaders/forest/forest_*.comp.hlsl` and the heightmap baking shaders
// (`generate_plant_instances.comp.hlsl`,
// `shaders/terrain/bake_heightmap_delta.comp.hlsl`). The HLSL bodies guarded by
// `FOREST_IMPLEMENTATION` provide the shared helpers (LOD distance metric,
// wind sampling, plant transform, partition tracking) used across the chain.
//
// Buffers are reached through 64-bit shader addresses (docs/DX12_PORTING_GUIDE.md
// section 2). Members that shaders update atomically or store individually
// have `*_OFFSET` byte constants next to their struct; the C++ side
// static_asserts them against offsetof.
//
// LOD metric for individual plants (forest_3_register_plants): the camera
// distance divided by the plant's world-space size, so big trees and small
// bushes switch LOD at the same on-screen footprint.

#ifndef __cplusplus
#include "shaderio_core.h"
#include "rtas_shaderio.h"
#include "scene/instance_records.h"
#include "scene/scene_shaderio.h"
#include "scene/player_wake_shaderio.h"
#include "scene/wind_grid.h"

#define CHECK_STRUCT_ALIGNMENT(_s)
#define CHECK_STRUCT_ALIGNMENT_8B(_s)
#define REF(_type) inout _type
#define CREF(_type) in _type
#ifndef INLINE
#define INLINE
#endif
#else
#include <string>
#include <glm/glm.hpp>
#include "scene/scene_shaderio.h"
#include "scene/player_wake_shaderio.h"

#define CHECK_STRUCT_ALIGNMENT(_s) static_assert(sizeof(_s) % 16 == 0)
#define CHECK_STRUCT_ALIGNMENT_8B(_s) static_assert(sizeof(_s) % 8 == 0)
#define REF(_type) _type&
#define CREF(_type) const _type&
#define INLINE inline
using namespace glm;

namespace forest_shaderio {
using namespace scene_shaderio;
using namespace player_wake_shaderio;
#endif
// Every consumer of this header (the forest_*.comp.hlsl chain,
// generate_plant_instances, bake_heightmap_delta) runs on the global root
// signature: resources are reached either through heap_resources.h (heap
// slots) or through shader addresses in `ShaderIO`.

// Group size of the forest_*.comp.hlsl kernels (COMPUTE_ENTRY needs the literal).
#define FOREST_WORKGROUP_SIZE 96
static const uint32_t workgroupSize = FOREST_WORKGROUP_SIZE;


// PtlasItem.flags bits. ACTIVE means the slot owns a plant node; IS_IN_PTLAS
// means the corresponding instance has been written to the PTLAS at least
// once and is still tracked as live (so subsequent writes can choose between
// regular write and PTLAS update); REMOVE_FROM_PTLAS is set by
// forest_4_cleanup_items when a plant's render mode changes, requesting
// forest_6 to emit a removal write.
static const uint32_t PTLAS_ITEM_FLAG_NONE              = 0;
static const uint32_t PTLAS_ITEM_FLAG_ACTIVE            = 0x1 << 1;
static const uint32_t PTLAS_ITEM_FLAG_IS_IN_PTLAS       = 0x1 << 2;
static const uint32_t PTLAS_ITEM_FLAG_REMOVE_FROM_PTLAS = 0x1 << 3;

struct AnimationProperties
{
  float leafOscillationFrequency;
  float leafRigidity;
  float branchRigidity;
};


// One slot in the PTLAS items pool. plantIndex == ~0u marks an unused slot; a slot forest_4 returns to
// the free ring keeps its plantIndex until forest_6 removes it or forest_5 reassigns it (a slot that
// never reached the PTLAS is cleared at once). instanceIndex
// is the PTLAS/TLAS instance index owned by this slot (baseInstanceIndex + slot), fixed at init, so
// the renderer's per-instance metadata stays with the slot frame-to-frame.
struct PtlasItem
{
  uint32_t plantIndex;
  uint32_t nodeIndexInPlant;
  uint32_t instanceIndex;
  uint32_t flags;
};
CHECK_STRUCT_ALIGNMENT(PtlasItem);

// Bit flags for BoneData::flags.
#define BONE_FLAG_LEAF 1u
#ifdef __cplusplus
constexpr uint16_t BONE_DATA_INDEX_INVALID = 0xFFFFu;
#else
static const uint16_t BONE_DATA_INDEX_INVALID = uint16_t(0xFFFFu);
#endif

struct BoneTransform
{
  mat3x4 transform;
};
CHECK_STRUCT_ALIGNMENT(BoneTransform);
struct BoneData
{
  uint16_t parentIndex;       // GPU bone parent; BONE_DATA_INDEX_INVALID if none
  uint16_t originalBoneSeed;  // root skeleton bone index (originalIndex), hash / variation
  float    leanAngleAmplitude;
  float    swayAngleAmplitude;
  uint16_t depth;
  uint16_t mergeTargetIndex;  // next LOD bone index, or BONE_DATA_INDEX_INVALID
  // Depth of the deepest bone of the LOD-0 skeleton this bone belongs to.
  // Wind flexibility is driven by depth / maxDepth rather than by the absolute
  // depth: a sapling with a 2-deep skeleton must reach the same "floppy tip"
  // end of the curve as a 10-deep hero tree, or its foliage reads as rigid.
  uint16_t maxDepth;
  uint16_t flags;  // BONE_FLAG_* bits

  // Object-space extent of this bone's shaft, baked once at load by
  // ForestDx12::buildAndUploadSkeletons for the player wake. The bone transforms
  // are local rotations, so finding where a bone *is* would otherwise take a
  // second parent-chain walk per bone in the instance-write pass.
  // `objectStart` is the bone's joint, `objectEnd` the far end of its shaft
  // (mean of its children's joints, or an extrapolation for a leaf): a segment
  // to measure against rather than a point, see playerWakeDistanceToSegment.
  vec3 objectStart;
  vec3 objectEnd;
};

// Normalized position in the skeleton hierarchy: 0 at the trunk, 1 at the
// deepest bone of this plant's LOD-0 skeleton.
INLINE float getBoneRelativeDepth(uint32_t depth, uint32_t maxDepth)
{
  return (maxDepth == 0u) ? 1.f : min(float(depth) / float(maxDepth), 1.f);
}

// Chain length a plant needs before per-bone amplitudes alone produce the
// intended bend, and the ceiling on how much we compensate below it.
#define BONE_REFERENCE_CHAIN_LENGTH 12.f
#define BONE_MAX_CHAIN_COMPENSATION 4.f

// Shallowest hierarchy we will still compensate. At maxDepth 1 every branch
// hangs directly off the root, so there is no chain to spread the extra bend
// along: the whole deflection lands on a single joint and swings each branch
// rigidly, which tears the geometry apart instead of bending it. Large plants
// with many bones can have such a flat hierarchy, so depth is a poor size proxy
// for them -- they are not saplings. Leave those alone.
#define BONE_MIN_COMPENSATED_DEPTH 2u

// Per-bone rotations compose from the trunk out to the tip, so a plant's visible
// bend is roughly (chain length) x (per-bone angle). Short-chained saplings
// therefore bend several times less than long-chained hero trees for identical
// per-bone amplitudes -- they read as rigid stakes next to a leaning tree.
// Scale amplitudes up on short chains so the tip deflects by a comparable
// total angle. Long chains are left untouched (factor clamped to
// >= 1) so the hero trees keep the look they were authored against.
INLINE float getBoneChainCompensation(uint32_t maxDepth)
{
  if(maxDepth < BONE_MIN_COMPENSATED_DEPTH)
  {
    return 1.f;
  }
  const float chainLength = float(maxDepth) + 1.f;
  return clamp(BONE_REFERENCE_CHAIN_LENGTH / chainLength, 1.f, BONE_MAX_CHAIN_COMPENSATION);
}


#define MAX_BONES_PER_PLANT_NODE 2

struct PlantNode
{
  mat3x4     transform;
  BoneWeight boneWeights[MAX_BONES_PER_PLANT_NODE];

  uint64_t accelerationStructure;

  uint32_t depth;
  uint32_t parent;
  uint32_t mergeTargetIndex;
  uint32_t isLeaf;

  uint32_t uniqueInstanceIndex;
  uint32_t triangleCount;
  uint32_t pad0;  // keeps the struct a multiple of 16 bytes
  uint32_t pad1;
};
CHECK_STRUCT_ALIGNMENT(PlantNode);

// Per-plant LOD count is bounded so the value fits in 7 bits in PlantState.
// RENDER_LOD_GROUP is a virtual LOD index used for the merged group geometry
// path (one BLAS for the whole group). RENDER_LOD_NONE = 127 is the
// "not currently rendered" sentinel that fits in the same 7-bit field.
static const uint32_t RENDER_PLANT_LOD_COUNT = 6;
static const uint32_t RENDER_LOD_GROUP       = RENDER_PLANT_LOD_COUNT;
static const uint32_t RENDER_LOD_COUNT       = RENDER_PLANT_LOD_COUNT + 1;
static const uint32_t RENDER_LOD_NONE        = 127;

// Group flags shared by the CPU and GPU. Groups above the bake limit remain
// renderable as individual plants / merged geometry, but never transition to
// the terrain-heightmap representation. This bounds the one-shot TLAS build
// and avoids Windows TDRs on exceptionally dense assets.
static const uint32_t GROUP_FLAG_DISABLE_HEIGHTMAP    = 1u << 0;
static const uint32_t MAX_HEIGHTMAP_BAKE_GROUP_PLANTS = 1u << 20;

static const uint32_t MAX_ALLOC_BUCKET_COUNT = 16;


// Group LOD states (stored in groupStates[], encoded in group ops)
static const uint32_t GROUP_STATE_INDIVIDUAL = 0;  // individual plant LODs
static const uint32_t GROUP_STATE_GEOMETRY   = 1;  // merged group geometry
static const uint32_t GROUP_STATE_HEIGHTMAP  = 2;  // baked heightmap stamp

// Flag OR'd into the newState field of group ops
static const uint32_t GROUP_OP_FLAG_EXITING_HEIGHTMAP = 4u;  // group is leaving heightmap state

// Plant size classes, stored in the plant state by setPlantType. MUST match
// forestgen::PlantType (eGroundCover, eSmall, eMedium, eLarge); the C++ side
// static_asserts the pairing in forest_dx12_init.cpp.
static const uint32_t PLANT_TYPE_GROUND_COVER = 0;
static const uint32_t PLANT_TYPE_SMALL        = 1;
static const uint32_t PLANT_TYPE_MEDIUM       = 2;
static const uint32_t PLANT_TYPE_LARGE        = 3;

// PLANT_INSTANCE_SCALE_* for getPlantScaleFactor.
#include "forest/plant_instance_scale.h"

struct PlantLod
{
  uint64_t boneTransforms;
  uint64_t boneData;
  uint32_t boneCount;
  uint32_t nodeCount;
  uint32_t rootNodeIndex;
  float    endDistance;
};
CHECK_STRUCT_ALIGNMENT(PlantLod);

// UniquePlant.flags bits.
//   ALIGN_TO_TERRAIN: groundcover, whose transform is tilted to the terrain
//     normal in getPlantTransform.
//   STAMPS: the asset can enter the terrain stamp (finite stampStartDistance,
//     which plant_lod_bake forces to infinity for types >= eMedium). The bake
//     honors the same rule: a tree left in the per-group TLAS would record
//     its canopy as the texel's stamp height and material and mound the
//     terrain to canopy height under knee-high vegetation.
static const uint32_t UNIQUE_PLANT_FLAG_ALIGN_TO_TERRAIN = 1u << 0;
static const uint32_t UNIQUE_PLANT_FLAG_STAMPS           = 1u << 1;

struct UniquePlant
{
  vec3     aabbMin;
  vec3     aabbMax;
  uint32_t flags;
  float    heightOffset;
  float    animationEndDistance;
  uint32_t pad[3];

  PlantLod lods[RENDER_PLANT_LOD_COUNT];
};
CHECK_STRUCT_ALIGNMENT(UniquePlant);
// Byte layout used to load one PlantLod without the whole UniquePlant.
static const uint32_t UNIQUE_PLANT_SIZE        = 240;
static const uint32_t UNIQUE_PLANT_LODS_OFFSET = 48;
static const uint32_t PLANT_LOD_SIZE           = 32;

INLINE bool isValidGroup(uint16_t id)
{
  return id != 0xFFFF;
}

INLINE uint32_t getGroupIndex(uint16_t id)
{
  return id;
}

INLINE void setGroupId(REF(uint16_t) id, uint32_t index)
{
  id = uint16_t(index);
}

struct GroupHeightMap
{
  uint32_t offset;
  uint32_t count;
  uint32_t x0;
  uint32_t z0;
  uint32_t x1;
  uint32_t z1;
};

struct Group
{
  vec3     aabbMin;
  vec3     aabbMax;
  float    startDistance;
  float    endDistance;
  uint32_t nodeIndex;
  uint32_t firstPlant;
  uint32_t numPlants;
  uint32_t flags;
};
CHECK_STRUCT_ALIGNMENT(Group);

struct Plant
{
  uint16_t groupId;
#ifdef __cplusplus
  uint8_t groupLocalCoordinates[2];
#else
  // The two uint8_t groupLocalCoordinates of the C++ side, x in the low byte.
  uint16_t packedGroupLocalCoordinates;
#endif
  // Lower 24 bits stores singleInstanceIndex, upper 8 bits stores uniquePlantIndex.
  uint32_t singleInstanceIndex_uniquePlantIndex;
};

CHECK_STRUCT_ALIGNMENT_8B(Plant);

// Unique plants the 8-bit uniquePlantIndex field of Plant can address.
static const uint32_t MAX_UNIQUE_PLANTS = 1u << 8;

// Group-local position of the plant in [0, 255] on both axes.
INLINE uvec2 getPlantGroupLocalCoordinates(Plant t)
{
#ifdef __cplusplus
  return uvec2(t.groupLocalCoordinates[0], t.groupLocalCoordinates[1]);
#else
  uint32_t packed = uint32_t(t.packedGroupLocalCoordinates);
  return uvec2(packed & 0xFFu, (packed >> 8) & 0xFFu);
#endif
}

INLINE uint32_t getBits(uint32_t v, uint32_t start, uint32_t count)
{
  return (v >> start) & ((1u << count) - 1u);
}
INLINE void setBits(REF(uint32_t) v, uint32_t start, uint32_t count, uint32_t value)
{
  uint32_t mask = ((1u << count) - 1u) << start;
  v             = (v & ~mask) | ((value & ((1u << count) - 1u)) << start);
}

INLINE uint32_t getPlantPreviousRenderLod(CREF(uint32_t) s)
{
  return getBits(s, 0, 7);
}
INLINE void setPlantPreviousRenderLod(REF(uint32_t) s, uint32_t lod)
{
  setBits(s, 0, 7, lod);
}

// Set by forest_5 when the free-item ring ran dry before every node of the plant
// got an item; forest_2 / forest_3 then re-request the plant at its current LOD.
// forest_5 sets it with an atomic OR because several nodes of one plant can cancel.
static const uint32_t PLANT_STATE_ALLOCATION_INCOMPLETE_BIT = 1u << 7;
INLINE bool           getPlantAllocationIncomplete(CREF(uint32_t) s)
{
  return getBits(s, 7, 1) != 0;
}
INLINE void setPlantAllocationIncomplete(REF(uint32_t) s, bool incomplete)
{
  setBits(s, 7, 1, incomplete ? 1 : 0);
}


INLINE bool getPlantRenderModeUpdated(CREF(uint32_t) s)
{
  return getBits(s, 8, 1) != 0;
}
INLINE void setPlantRenderModeUpdated(REF(uint32_t) s, bool updated)
{
  setBits(s, 8, 1, updated ? 1 : 0);
}

INLINE uint32_t getPlantType(CREF(uint32_t) s)
{
  return getBits(s, 9, 7);
}
INLINE void setPlantType(REF(uint32_t) s, uint32_t type)
{
  setBits(s, 9, 7, type);
}

INLINE uint32_t getPlantCurrentRenderLod(CREF(uint32_t) s)
{
  return getBits(s, 16, 7);
}
INLINE void setPlantCurrentRenderLod(REF(uint32_t) s, uint32_t lod)
{
  setBits(s, 16, 7, lod);
}

INLINE bool getFadeAnimation(CREF(uint32_t) s)
{
  return getBits(s, 23, 1) != 0;
}
INLINE void setFadeAnimation(REF(uint32_t) s, bool animate)
{
  setBits(s, 23, 1, animate ? 1 : 0);
}

INLINE uint32_t getPlantLodBlendFactor(CREF(uint32_t) s)
{
  return getBits(s, 24, 8);
}
INLINE void setPlantLodBlendFactor(REF(uint32_t) s, uint32_t factor)
{
  setBits(s, 24, 8, factor);
}

static const uint32_t LOD_FLAG_NONE             = 0;
static const uint32_t LOD_FLAG_ENABLED          = 1 << 0;
static const uint32_t LOD_FLAG_GLOBAL_PARTITION = 1 << 1;

struct LodSpec
{
  uint32_t flags;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t minimalScreenCoverage;

  uint32_t animMinimalScreenCoverage;
  uint32_t pad2;
  uint32_t pad3;
  uint32_t pad4;
};
CHECK_STRUCT_ALIGNMENT(LodSpec);
static const uint32_t LOD_SPEC_SIZE = 32;

// Loaded on the GPU from a raw buffer (scalar layout), so every uint64_t has
// to sit on an 8-byte offset on both sides: the pad members make that
// alignment padding explicit rather than relying on the two compilers agreeing.
struct ShaderParameters
{
  uint64_t groups;
  uint64_t plants;
  uint64_t plantNodes;
  uint64_t uniquePlants;

  float    outOfFrustumDistanceMultiplier;
  uint32_t pad0;

  uint64_t writeInstancesCounterAddress;
  uint64_t writeInstances;

  uint64_t updateInstancesCounterAddress;
  uint64_t updateInstances;

  // Regular TLAS instance descriptors (TlasInstanceDesc, rtas_shaderio.h)
  uint64_t tlasInstanceDescriptors;
  uint32_t useRegularTlas;
  uint32_t pad1;

  uint64_t groupOpCountAddress;
  uint64_t groupOps;

  vec3     eyePosition;
  uint32_t activeGroups;

  uint32_t baseInstanceIndex;
  uint32_t frameIndex;
  uint32_t sceneSizeX;
  uint32_t itemsListsCount;

  uint32_t sceneSizeZ;
  uint32_t windResolutionX;
  float    timeMs;  // animation clock, milliseconds; as a float it steps by ~2 ms after ~4.7 h
  uint32_t windResolutionZ;

  uint64_t scene;

  uint32_t windMode;
  float    windStrength;
  uint32_t freezeLod;
  float    animationStopDistance;

  mat4 viewProjection;

  uint32_t partitionCount;
  uint32_t pad3;

  uint64_t touchedPartitionsWritten;
  uint64_t touchedPartitionsUpdated;

  uint32_t useVisibilityBasedUpdate;
  uint32_t resetPtlas;

  LodSpec lodSpecs[RENDER_LOD_COUNT];

  uint64_t plantStates;
  uint64_t groupStates;

  uint32_t minLodOverride;
  uint32_t maxLodOverride;
  float    lodSwitchDistanceFactor;

  float terrainHeightScale;
  float maxTreeHeight;
  // Full-scale value of the stamp entry's 5-bit height field: twice the tallest
  // stampable asset (headroom for the overhang a vertical ray picks up on a
  // slope), not maxTreeHeight, which is the bake's ray length and would spend
  // most of the codes on heights no stampable plant reaches.
  float maxStampHeight;
  vec2  terrainPhysicalToTexture;
  vec2  terrainInstanceOffset;

  // Terrain heightmap baking parameters.

  uint32_t groupIndex;
  uint32_t offsetX;

  uint64_t heightMap;
  uint64_t stampMap;
  uint64_t groupHeightMaps;
  uint64_t groupStampDeltas;
  uint32_t textureSize;

  // Wind-based LOD influence: when wind speed is high, push LOD towards finer detail
  // windLodInfluence controls how many LOD levels to reduce per unit of wind speed
  // e.g., 0.1 means at 10 m/s wind speed, reduce LOD by 1 level
  float    windLodInfluence;
  float    windLodMaxReduction;  // Maximum LOD levels to reduce due to wind (e.g., 3.0)
  uint32_t allocBucketCount;
  // Capacity (in uint32_t entries) of each allocBucketInfo[].allocRequests list.
  // forest_2 / forest_3 append to those lists with an unguarded atomicAdd, so they
  // must compare the returned slot against this before writing: a mass LOD
  // transition (e.g. enabling the max-LOD override) can produce more requests in
  // one frame than the list can hold, and the overrun is a device-lost fault.
  uint32_t maxAllocRequestsPerBucket;
  // ~0u: all trees use full instance mask; else non-matching trees clear visibility bit 0x80.
  uint32_t selectedPlantIndex;
  uint32_t selectedNodeIndexInPlant;
  // One-shot query: TLAS instance index to resolve into stable (plant, node) pair. ~0u = no query.
  uint32_t pickQueryInstanceIndex;

  uint32_t allocBucketSlotSizes[MAX_ALLOC_BUCKET_COUNT];

  // Trail of recent player positions that shoves branches aside. Refreshed
  // every frame by PlayerWakeTracker; consumed per bone in
  // computeLocalBoneTransform3x4. Lives inline rather than behind a device
  // address because it is ~1 kB of per-frame data and ShaderParameters is
  // already re-uploaded every frame.
  PlayerWake playerWake;
};
// Byte offsets of the dynamically indexed arrays, loaded element-wise on the
// GPU instead of through the whole struct.
static const uint32_t FOREST_PARAMS_LOD_SPECS_OFFSET               = 272;
static const uint32_t FOREST_PARAMS_ALLOC_BUCKET_SLOT_SIZES_OFFSET = 624;
static const uint32_t FOREST_PARAMS_PLAYER_WAKE_POINTS_OFFSET      = 740;
static const uint32_t PLAYER_WAKE_POINT_SIZE                       = 40;


struct LodDynamicInfo
{
  uint32_t usedSlots;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
CHECK_STRUCT_ALIGNMENT(LodDynamicInfo);
static const uint32_t LOD_DYNAMIC_INFO_SIZE              = 16;
static const uint32_t LOD_DYNAMIC_INFO_USED_SLOTS_OFFSET = 0;

struct AllocBucketDynamicInfo
{
  uvec3    allocKernelGroupCount;
  uint32_t pad0;

  uint64_t allocRequests;
  uint32_t currentAllocRequestCount;
  uint32_t pad1;
};
CHECK_STRUCT_ALIGNMENT(AllocBucketDynamicInfo);
static const uint32_t ALLOC_BUCKET_INFO_SIZE                  = 32;
static const uint32_t ALLOC_BUCKET_INFO_GROUP_COUNT_X_OFFSET  = 0;
static const uint32_t ALLOC_BUCKET_INFO_ALLOC_REQUESTS_OFFSET = 16;
static const uint32_t ALLOC_BUCKET_INFO_REQUEST_COUNT_OFFSET  = 24;

struct ForestShaderOutput
{
  uint32_t updatedZones;
  uint32_t instanceCountInPtlas;
  uint32_t totalUsedPartitions;

  uint32_t writeInstanceCount;
  uint32_t updateInstanceCount;
  int32_t  freeItemsCount;
  uint32_t freeItemsBegin;
  uint32_t pad0;  // keeps freeItemIndexList on an 8-byte offset (see ShaderParameters)

  uint64_t freeItemIndexList;
  uint64_t itemsList;

  uint32_t canceledAllocations;
  uint32_t pickResultNodeIndex;
  uint32_t numGroupsActiveAsGeometry;
  uint32_t numGroupsActiveAsHeightmap;

  // First invalid plant-LOD state observed by an allocation/write pass.
  // firstInvalidLodItemIndex == ~0u means no invalid state was seen this frame.
  uint32_t invalidLodCount;
  uint32_t firstInvalidLodItemIndex;
  uint32_t firstInvalidLodPlantIndex;
  uint32_t firstInvalidLod;

  uint32_t firstInvalidLodItemFlags;
  uint32_t firstInvalidLodPlantState;
  uint32_t firstInvalidLodPass;
  uint32_t invalidLodPad;

  // Bones the player wake actually deflected this frame.
  //
  // This is the only place contact is known: whether a branch is really being
  // brushed is decided per bone against the wake's ellipsoid, and the host has
  // no way to reach that conclusion on its own -- terrain type says what the
  // player is standing on, not whether anything is in the way. The leaf-brush
  // sound is gated on it (see ForestElement::updateAudio), so it stays silent
  // in a clearing that happens to be typed as vegetation and speaks up in a
  // thicket.
  uint32_t playerWakePushedBones;
  uint32_t playerWakePad0;
  uint32_t playerWakePad1;
  uint32_t playerWakePad2;

  LodDynamicInfo lodInfo[RENDER_LOD_COUNT];

  AllocBucketDynamicInfo allocBucketInfo[MAX_ALLOC_BUCKET_COUNT];
};
CHECK_STRUCT_ALIGNMENT(ForestShaderOutput);
// Byte offsets of the members the forest passes update atomically or store
// one at a time (readback buffer at ShaderIO.readback).
static const uint32_t FOREST_OUTPUT_UPDATED_ZONES_OFFSET                 = 0;
static const uint32_t FOREST_OUTPUT_INSTANCE_COUNT_IN_PTLAS_OFFSET       = 4;
static const uint32_t FOREST_OUTPUT_TOTAL_USED_PARTITIONS_OFFSET         = 8;
static const uint32_t FOREST_OUTPUT_WRITE_INSTANCE_COUNT_OFFSET          = 12;
static const uint32_t FOREST_OUTPUT_UPDATE_INSTANCE_COUNT_OFFSET         = 16;
static const uint32_t FOREST_OUTPUT_FREE_ITEMS_COUNT_OFFSET              = 20;
static const uint32_t FOREST_OUTPUT_FREE_ITEMS_BEGIN_OFFSET              = 24;
static const uint32_t FOREST_OUTPUT_FREE_ITEM_INDEX_LIST_OFFSET          = 32;
static const uint32_t FOREST_OUTPUT_ITEMS_LIST_OFFSET                    = 40;
static const uint32_t FOREST_OUTPUT_CANCELED_ALLOCATIONS_OFFSET          = 48;
static const uint32_t FOREST_OUTPUT_PICK_RESULT_NODE_INDEX_OFFSET        = 52;
static const uint32_t FOREST_OUTPUT_GROUPS_ACTIVE_AS_GEOMETRY_OFFSET     = 56;
static const uint32_t FOREST_OUTPUT_GROUPS_ACTIVE_AS_HEIGHTMAP_OFFSET    = 60;
static const uint32_t FOREST_OUTPUT_INVALID_LOD_COUNT_OFFSET             = 64;
static const uint32_t FOREST_OUTPUT_FIRST_INVALID_LOD_ITEM_INDEX_OFFSET  = 68;
static const uint32_t FOREST_OUTPUT_FIRST_INVALID_LOD_PLANT_INDEX_OFFSET = 72;
static const uint32_t FOREST_OUTPUT_FIRST_INVALID_LOD_OFFSET             = 76;
static const uint32_t FOREST_OUTPUT_FIRST_INVALID_LOD_ITEM_FLAGS_OFFSET  = 80;
static const uint32_t FOREST_OUTPUT_FIRST_INVALID_LOD_PLANT_STATE_OFFSET = 84;
static const uint32_t FOREST_OUTPUT_FIRST_INVALID_LOD_PASS_OFFSET        = 88;
static const uint32_t FOREST_OUTPUT_PLAYER_WAKE_PUSHED_BONES_OFFSET      = 96;
static const uint32_t FOREST_OUTPUT_LOD_INFO_OFFSET                      = 112;
static const uint32_t FOREST_OUTPUT_ALLOC_BUCKET_INFO_OFFSET             = 224;
static const uint32_t FOREST_OUTPUT_SIZE                                 = 736;


struct ShaderIO
{
  uint64_t params;
  uint64_t readback;

  uint32_t passId;

  // Heap slot indices for the terrain height map sampled by
  // getPlantTransform() / getWorldspacePlantPosition() (TERRAIN_HEIGHT_MAP
  // below). Both slots are owned by TerrainDx12; the renderer copies them onto
  // ForestDx12 when the scene is created.
  uint32_t terrainHeightMapTexSlot;
  uint32_t terrainHeightMapSamplerSlot;

  // Number of entries in the bindless material-texture table below.
  uint32_t bindlessTextureCount;

  // Shader handle (heap SRV slot << 32) of the per-bake TLAS for the current
  // plant group. Only bake_heightmap_delta.comp.hlsl uses it (through the TLAS
  // macro); every other dispatch sharing this push block leaves it zero.
  uint64_t tlasAddress;

  // Bindless material-texture table: one BindlessTextureSlot (imageSlot +
  // samplerSlot) per scene texture, the same buffer the RT pipeline uses
  // (Renderer::m_rtBindlessTextureSlotsBuffer). The MAT_EVAL_TEXTURE override
  // below resolves texture indices through it. Zero when no table is
  // available; the lookup helpers then return slot 0.
  uint64_t bindlessTextureSlotsAddress;
};
CHECK_STRUCT_ALIGNMENT_8B(ShaderIO);


INLINE uint32_t getPlantSingleInstanceIndex(Plant t)
{
  return t.singleInstanceIndex_uniquePlantIndex & 0x00FFFFFFu;
}

INLINE uint32_t getPlantUniqueIndex(Plant t)
{
  return (t.singleInstanceIndex_uniquePlantIndex & 0xFF000000u) >> 24;
}

INLINE void setPlantSingleInstanceIndex(REF(Plant) t, uint32_t i)
{
  t.singleInstanceIndex_uniquePlantIndex = (t.singleInstanceIndex_uniquePlantIndex & 0xFF000000u) | (i & 0x00FFFFFFu);
}

INLINE void setPlantUniqueIndex(REF(Plant) t, uint32_t i)
{
  t.singleInstanceIndex_uniquePlantIndex = (t.singleInstanceIndex_uniquePlantIndex & 0x00FFFFFFu) | (i << 24);
}

// getWindInfluence (and, shader side only, getSwayWave).
#include "scene/plant_sway.h"

// default target wind influence used for LOD generation
INLINE float getDefaultWindInfluence()
{
  // Loose upper bound for 'normal' wind, used as the target wind speed for LOD
  // construction.  Keep in line with the wind simulation's typical output.
  return getWindInfluence(float(0.4));
}

#ifndef __cplusplus

// Element types behind the shader addresses of this module
// (SHIO_LOAD(PlantBuffer, addr, i) loads a Plant, and so on).
BUFFER_REF_DECL(Plant);
BUFFER_REF_DECL(UniquePlant);
BUFFER_REF_DECL(Group);
BUFFER_REF_DECL(PlantNode);
BUFFER_REF_DECL(GroupHeightMap);
BUFFER_REF_DECL(BoneTransform);
BUFFER_REF_DECL(BoneData);
BUFFER_REF_DECL(PtlasItem);
BUFFER_REF_DECL(PlantLod);
BUFFER_REF_DECL(LodSpec);
// Instance records written for the acceleration-structure builds (rtas_shaderio.h).
BUFFER_REF_DECL(TlasInstanceDesc);
BUFFER_REF_DECL(PtlasWriteInstance);
BUFFER_REF_DECL(PtlasUpdateInstance);
SHIO_BUFFER_REF_DECLARE(ShaderReadbackBuffer, ForestShaderOutput, , 8);
SHIO_BUFFER_REF_DECLARE(ShaderParametersBuffer, ShaderParameters, , 8);

// Byte offset of element `_idx` of a uint32_t array, for the addrAtomic* helpers.
#define U32_BYTE_OFFSET(_idx) ((_idx) * 4u)

// mat3x4 helpers. The forest stores affine transforms the way the
// acceleration-structure APIs do: c[r] is row r of a row-major 3x4 matrix, so
// mat3x4Diag() puts d on c[r][r].
mat3x4 mat3x4Diag(float d)
{
  return mat3x4Cols(vec4(d, 0, 0, 0), vec4(0, d, 0, 0), vec4(0, 0, d, 0));
}
mat3x4 mat3x4Identity()
{
  return mat3x4Diag(1.0);
}
mat3x4 mat3x4Add(mat3x4 a, mat3x4 b)
{
  return mat3x4Cols(a.c[0] + b.c[0], a.c[1] + b.c[1], a.c[2] + b.c[2]);
}
mat3x4 mat3x4Scale(mat3x4 a, float s)
{
  return mat3x4Cols(a.c[0] * s, a.c[1] * s, a.c[2] * s);
}
bool mat3x4Equals(mat3x4 a, mat3x4 b)
{
  return all(a.c[0] == b.c[0]) && all(a.c[1] == b.c[1]) && all(a.c[2] == b.c[2]);
}
// The xyz parts of the three stored vec4s as the columns of a mat3.
mat3 mat3FromMat3x4(mat3x4 m)
{
  return mat3Cols(m.c[0].xyz, m.c[1].xyz, m.c[2].xyz);
}


#ifdef FOREST_IMPLEMENTATION


// FOREST_IMPLEMENTATION is shared by two shader groups, both driven through
// the same GET_PARAMS() -> ShaderParameters indirection (shader address in
// shaderIO.params) and the same ShaderIO push data:
//
//   - the forest_*.comp.hlsl kernels driven by ForestDx12, which reach every
//     sampled texture through ShaderIO heap slot indices and the heap
//     accessors declared in heap_resources.h;
//
//   - the terrain_texture_baker.cpp pipelines (generate_plant_instances,
//     bake_heightmap_delta), which additionally use the TLAS macro
//     (shaderIO.tlasAddress) for ray queries into the per-group TLAS.  The
//     MAT_EVAL_TEXTURE override below would sample material textures through
//     the bindless slot buffer; no kernel calls a material-evaluation
//     function.

#include "heap_resources.h"
// misc_utils.h provides M_PI, wangHash, the mat3x4 helpers and the HEAP_PAIR_*
// sampling wrappers.
#include "misc_utils.h"

// Push data of every forest / terrain-bake dispatch.
PUSH_DATA(ShaderIO, shaderIO);

// Per-group bake TLAS; only bake_heightmap_delta ray-queries, the forest
// kernels leave shaderIO.tlasAddress at 0.
#define TLAS ADDR_TLAS(shaderIO.tlasAddress)

// Terrain height map: a heap (texture, sampler) slot pair for the HEAP_PAIR_*
// wrappers, e.g. HEAP_PAIR_TEX_SAMPLE_2D(TERRAIN_HEIGHT_MAP, uv).
#define TERRAIN_HEIGHT_MAP shaderIO.terrainHeightMapTexSlot, shaderIO.terrainHeightMapSamplerSlot

// Bindless material-texture slot table used by the MAT_EVAL_TEXTURE override.
struct ForestBindlessTextureSlot
{
  uint imageSlot;
  uint samplerSlot;
};
BUFFER_REF_DECL(ForestBindlessTextureSlot);

// Bindless-texture lookup helpers for the MAT_EVAL_TEXTURE override. Two
// defensive guards before the slot read, matching _matEvalImageSlot /
// _matEvalSamplerSlot in raytrace_common.h:
//   * a null bindlessTextureSlotsAddress (or empty table) returns slot 0
//     (nvdx12's reserved null UAV: the load is safe, the sample is not
//     meaningful) instead of faulting on the first load;
//   * the index is clamped, so a caller that skips the isTexturePresent(tinfo)
//     guard still reads a live slot rather than past the end of the table.
uint _forestMatEvalImageSlot(uint idx)
{
  if(shaderIO.bindlessTextureSlotsAddress == uint64_t(0) || shaderIO.bindlessTextureCount == 0u)
    return 0u;
  uint safe = min(idx, max(shaderIO.bindlessTextureCount, 1u) - 1u);
  return SHIO_LOAD(ForestBindlessTextureSlotBuffer, shaderIO.bindlessTextureSlotsAddress, safe).imageSlot;
}
uint _forestMatEvalSamplerSlot(uint idx)
{
  if(shaderIO.bindlessTextureSlotsAddress == uint64_t(0) || shaderIO.bindlessTextureCount == 0u)
    return 0u;
  uint safe = min(idx, max(shaderIO.bindlessTextureCount, 1u) - 1u);
  return SHIO_LOAD(ForestBindlessTextureSlotBuffer, shaderIO.bindlessTextureSlotsAddress, safe).samplerSlot;
}

// MAT_EVAL_TEXTURE override: a texture index resolves to the heap (image slot,
// sampler slot) pair of the bindless table, sampled through the HEAP_PAIR_*
// wrappers (pbr_mat_eval.h picks this up through its #ifndef guard).
#ifndef MAT_EVAL_TEXTURE
#define MAT_EVAL_TEXTURE(_idx) _forestMatEvalImageSlot(uint(_idx)), _forestMatEvalSamplerSlot(uint(_idx))
#endif

// Readback buffer (ForestShaderOutput) accessors: member reads and stores go
// through the FOREST_OUTPUT_*_OFFSET constants, atomics through addrAtomic*.
#define SHADER_OUTPUT_ADDR shaderIO.readback
#define SHADER_OUTPUT_LOAD(_type, _offset) SHIO_MEMBER_LOAD(_type, shaderIO.readback, _offset)
#define SHADER_OUTPUT_STORE(_type, _offset, _val) SHIO_MEMBER_STORE(_type, shaderIO.readback, _offset, _val)

uint32_t lodInfoUsedSlotsOffset(uint32_t lod)
{
  return FOREST_OUTPUT_LOD_INFO_OFFSET + lod * LOD_DYNAMIC_INFO_SIZE + LOD_DYNAMIC_INFO_USED_SLOTS_OFFSET;
}
uint32_t allocBucketInfoOffset(uint32_t bucketIndex)
{
  return FOREST_OUTPUT_ALLOC_BUCKET_INFO_OFFSET + bucketIndex * ALLOC_BUCKET_INFO_SIZE;
}

void recordInvalidPlantLod(uint32_t passId, uint32_t itemIndex, uint32_t plantIndex, uint32_t itemFlags, uint32_t plantState, uint32_t lod)
{
  addrAtomicAdd(SHADER_OUTPUT_ADDR, FOREST_OUTPUT_INVALID_LOD_COUNT_OFFSET, 1u);
  if(addrAtomicCompSwap(SHADER_OUTPUT_ADDR, FOREST_OUTPUT_FIRST_INVALID_LOD_ITEM_INDEX_OFFSET, ~0u, itemIndex) == ~0u)
  {
    SHADER_OUTPUT_STORE(uint32_t, FOREST_OUTPUT_FIRST_INVALID_LOD_PLANT_INDEX_OFFSET, plantIndex);
    SHADER_OUTPUT_STORE(uint32_t, FOREST_OUTPUT_FIRST_INVALID_LOD_OFFSET, lod);
    SHADER_OUTPUT_STORE(uint32_t, FOREST_OUTPUT_FIRST_INVALID_LOD_ITEM_FLAGS_OFFSET, itemFlags);
    SHADER_OUTPUT_STORE(uint32_t, FOREST_OUTPUT_FIRST_INVALID_LOD_PLANT_STATE_OFFSET, plantState);
    SHADER_OUTPUT_STORE(uint32_t, FOREST_OUTPUT_FIRST_INVALID_LOD_PASS_OFFSET, passId);
  }
}

// Forward all params reads to the ShaderParameters behind shaderIO.params. The
// indirection is a macro (rather than a fetched-once local) so the compiler
// keeps only the member loads a shader uses, matching the approach the RT
// shaders take with the RTB macro in raytrace_common.h.
#define GET_PARAMS() SHIO_FIELD_LOAD(ShaderParametersBuffer, shaderIO.params)
#define GET_SCENE() SHIO_FIELD_LOAD(SceneBuffer, GET_PARAMS().scene)

// Dynamically indexed ShaderParameters arrays, loaded element-wise.
LodSpec getLodSpec(uint32_t lod)
{
  return addrLoadAt<LodSpec>(shaderIO.params, FOREST_PARAMS_LOD_SPECS_OFFSET + lod * LOD_SPEC_SIZE);
}
uint32_t getAllocBucketSlotSize(uint32_t bucketIndex)
{
  return addrLoadAt<uint32_t>(shaderIO.params, FOREST_PARAMS_ALLOC_BUCKET_SLOT_SIZES_OFFSET + bucketIndex * 4u);
}
PlayerWakePoint getPlayerWakePoint(uint32_t i)
{
  return addrLoadAt<PlayerWakePoint>(shaderIO.params, FOREST_PARAMS_PLAYER_WAKE_POINTS_OFFSET + i * PLAYER_WAKE_POINT_SIZE);
}
// One PlantLod of a UniquePlant, without loading the whole record.
PlantLod getUniquePlantLod(uint32_t uniquePlantIndex, uint32_t lod)
{
  return addrLoadAt<PlantLod>(GET_PARAMS().uniquePlants,
                              uniquePlantIndex * UNIQUE_PLANT_SIZE + UNIQUE_PLANT_LODS_OFFSET + lod * PLANT_LOD_SIZE);
}

uint32_t computeAllocBucket(uint32_t nodeCount)
{
  for(uint32_t i = 0; i < GET_PARAMS().allocBucketCount; i++)
  {
    if(getAllocBucketSlotSize(i) >= nodeCount)
      return i;
  }
  return GET_PARAMS().allocBucketCount - 1u;
}

// Drops a plant out of the rendered set: its LOD becomes RENDER_LOD_NONE, the
// change is flagged for forest_4 / forest_6, and the slot it held in the
// per-LOD census is released. Shared by forest_2 and forest_3.
void removeTree(uint32_t plantIndex, uint32_t currentRenderLod)
{
  uint32_t plantState = SHIO_LOAD(U32Buffer, GET_PARAMS().plantStates, plantIndex);
  setPlantCurrentRenderLod(plantState, RENDER_LOD_NONE);
  setPlantRenderModeUpdated(plantState, true);
  setPlantAllocationIncomplete(plantState, false);
  SHIO_STORE(U32Buffer, GET_PARAMS().plantStates, plantIndex, plantState);

  // RENDER_LOD_NONE and corrupt LODs have no census entry; on a PTLAS reset
  // frame the host zeroed the census, so removals are not subtracted.
  if(currentRenderLod < RENDER_LOD_COUNT && GET_PARAMS().resetPtlas == 0)
  {
    addrAtomicAdd(SHADER_OUTPUT_ADDR, lodInfoUsedSlotsOffset(currentRenderLod), int(-1));
  }
}

// Queues `plantIndex` for forest_5 to allocate `nodeCount` item slots at
// `selectedLod`, moves it between the per-LOD census counters and grows the
// bucket's indirect dispatch. Shared by forest_2 (group proxy) and forest_3.
//
// The slot is reserved BEFORE any plant state is touched. The request list has
// a fixed capacity (a max LOD override or a near-zero FOV overflows it in
// bulk), and a dropped plant must keep its old LOD: recorded at selectedLod it
// would point at geometry never allocated, and the callers' currentRenderLod ==
// selectedLod test would never request it again. Returns false when dropped
// (counted in canceledAllocations).
bool requestPlantAllocation(uint32_t plantIndex, uint32_t currentRenderLod, uint32_t selectedLod, uint32_t nodeCount)
{
  uint32_t bucketIndex  = computeAllocBucket(nodeCount);
  uint32_t bucketSlot   = getAllocBucketSlotSize(bucketIndex);
  uint32_t bucketOffset = allocBucketInfoOffset(bucketIndex);

  uint32_t baseSlot = addrAtomicAdd(SHADER_OUTPUT_ADDR, bucketOffset + ALLOC_BUCKET_INFO_REQUEST_COUNT_OFFSET, 1u);

  if(baseSlot >= GET_PARAMS().maxAllocRequestsPerBucket)
  {
    addrAtomicAdd(SHADER_OUTPUT_ADDR, FOREST_OUTPUT_CANCELED_ALLOCATIONS_OFFSET, 1u);
    return false;
  }

  uint32_t plantState = SHIO_LOAD(U32Buffer, GET_PARAMS().plantStates, plantIndex);
  setPlantRenderModeUpdated(plantState, true);
  setPlantCurrentRenderLod(plantState, selectedLod);
  setPlantAllocationIncomplete(plantState, false);

  // A same-LOD request re-allocates every node of an incomplete plant; with no
  // previous LOD, forest_6 writes the new items instead of skipping them as unchanged.
  if(currentRenderLod == selectedLod)
  {
    setPlantPreviousRenderLod(plantState, RENDER_LOD_NONE);
  }
  SHIO_STORE(U32Buffer, GET_PARAMS().plantStates, plantIndex, plantState);

  addrAtomicAdd(SHADER_OUTPUT_ADDR, lodInfoUsedSlotsOffset(selectedLod), 1u);
  if(currentRenderLod < RENDER_LOD_COUNT)
  {
    addrAtomicAdd(SHADER_OUTPUT_ADDR, lodInfoUsedSlotsOffset(currentRenderLod), int(-1));
  }

  // 64-bit, and capped so forest_5's thread index cannot wrap.
  uint64_t allocateItemsThreadCount = uint64_t(baseSlot + 1) * uint64_t(bucketSlot);
  uint32_t allocateItemsGroupCount =
      uint32_t(min((allocateItemsThreadCount + workgroupSize - 1) / workgroupSize, uint64_t(0xFFFFFFFFu / workgroupSize)));

  addrAtomicMax(SHADER_OUTPUT_ADDR, bucketOffset + ALLOC_BUCKET_INFO_GROUP_COUNT_X_OFFSET, allocateItemsGroupCount);
  uint64_t allocRequests = SHADER_OUTPUT_LOAD(uint64_t, bucketOffset + ALLOC_BUCKET_INFO_ALLOC_REQUESTS_OFFSET);
  SHIO_STORE(U32Buffer, allocRequests, baseSlot, plantIndex);
  return true;
}

// The "no partition" state every zone starts in on frame 0 and the quadtree
// root is pinned to; written by forest_1 and forest_3_z2.
ZonePartitionInfo makeUnownedZonePartitionInfo()
{
  ZonePartitionInfo info;
  info.ownsPartition  = uint16_t(0);
  info.isUpdated      = uint16_t(0);
  info.partitionIndex = ~0u;
  return info;
}

// Plant placement runs in `precise` scalar helpers so the GLSL and HLSL builds round
// alike: the stamp bake ray-traces these transforms. Only scalars are precise, since
// glslang hangs when a precise value traces back to a vector or struct local.

// Per-instance uniform scale in [PLANT_INSTANCE_SCALE_MIN, PLANT_INSTANCE_SCALE_MAX)
// from wangHash(plantIndex), bit-identical to forestgen::getPlantHashScale.
float getPlantScaleFactor(uint32_t plantIndex)
{
  uint32_t hash = wangHash(plantIndex);
  precise float scaleFactor = PLANT_INSTANCE_SCALE_MIN + PLANT_INSTANCE_SCALE_RANGE * float((hash >> 8u) & 0xFFFFu) / 65536.0;
  return scaleFactor;
}

// min + (max - min) * t, written out rather than mix(): forestgen::getPlantWorldPositionXZ
// evaluates the same expression on the host.
float plantLerp(float minValue, float maxValue, float t)
{
  precise float value = minValue + (maxValue - minValue) * t;
  return value;
}

float plantGroundY(float terrainHeight, float terrainHeightScale, float heightOffset, float scaleFactor)
{
  precise float y = terrainHeight * terrainHeightScale + heightOffset * scaleFactor;
  return y;
}

vec3 getWorldspacePlantPosition(Plant t, uint32_t plantIndex)
{
  float heightOffset = SHIO_LOAD(UniquePlantBuffer, GET_PARAMS().uniquePlants, getPlantUniqueIndex(t)).heightOffset;

  Group group = SHIO_LOAD(GroupBuffer, GET_PARAMS().groups, getGroupIndex(t.groupId));

  vec2 local = vec2(getPlantGroupLocalCoordinates(t)) / 255.0;
  vec3 p;
  p.x = plantLerp(group.aabbMin.x, group.aabbMax.x, local.x);
  p.z = plantLerp(group.aabbMin.z, group.aabbMax.z, local.y);

  vec2 uv = (p.xz - GET_PARAMS().terrainInstanceOffset) * GET_PARAMS().terrainPhysicalToTexture;

  p.y = plantGroundY(HEAP_PAIR_TEX_SAMPLE_2D(TERRAIN_HEIGHT_MAP, uv).r, GET_PARAMS().terrainHeightScale, heightOffset,
                     getPlantScaleFactor(plantIndex));

  return p;
}

// Unit tangent (x, y) = (run, rise) of a slope given in rise per meter.
vec2 plantSlopeTangent(float heightDelta, float terrainHeightScale, float texelsPerMeter)
{
  precise float slope     = heightDelta * terrainHeightScale * texelsPerMeter;
  precise float invLength = inversesqrt(1.0 + slope * slope);
  precise float rise      = slope * invLength;
  return vec2(invLength, rise);
}

// normalize(cross(tangentZ, tangentX)) for tangentX = (runX, riseX, 0) and
// tangentZ = (0, riseZ, runZ).
vec3 plantSlopeNormal(float runX, float riseX, float runZ, float riseZ)
{
  precise float x         = -runZ * riseX;
  precise float y         = runZ * runX;
  precise float z         = -riseZ * runX;
  precise float invLength = inversesqrt(x * x + y * y + z * z);
  precise float unitX     = x * invLength;
  precise float unitY     = y * invLength;
  precise float unitZ     = z * invLength;
  return vec3(unitX, unitY, unitZ);
}

// One row of the plant transform: the alignment row (a0, a1, a2) times
// rotation * axisSwap * scale, whose rows are (c, s, 0), (0, 0, k), (-s, c, 0)
// with k the scale and c, s its products with the cosine and sine of the yaw.
vec4 getPlantTransformRow(float a0, float a1, float a2, float c, float s, float k, float translation)
{
  precise float x = a0 * c - a2 * s;
  precise float y = a0 * s + a2 * c;
  precise float z = a1 * k;
  return vec4(x, y, z, translation);
}

// WARNING: THE UNIQUE TREE TRANSFORM IS ASSUMED TO BE A Y-Z SWAPPING IDENTITY MATRIX!
//
// world = translation * alignment * rotation * axisSwap * scale, expanded. The
// result is row-major (c[r] is row r), as the instance descriptor wants.
mat3x4 getPlantTransform(Plant t, uint32_t plantIndex)
{
  vec3 p = getWorldspacePlantPosition(t, plantIndex);

  // Alignment rows. h.w - h.z and h.w - h.x are the height steps toward -x and
  // -z (textureGather order), so these rows are the transpose of the slope
  // frame: column 1, where the plant's up axis lands, follows the terrain
  // normal. Identity for plants that stand upright.
  vec3 alignRow0 = vec3(1, 0, 0);
  vec3 alignRow1 = vec3(0, 1, 0);
  vec3 alignRow2 = vec3(0, 0, 1);

  if((SHIO_LOAD(UniquePlantBuffer, GET_PARAMS().uniquePlants, getPlantUniqueIndex(t)).flags & UNIQUE_PLANT_FLAG_ALIGN_TO_TERRAIN) != 0)
  {
    vec2 uv = (p.xz - GET_PARAMS().terrainInstanceOffset) * GET_PARAMS().terrainPhysicalToTexture;
    vec4 h  = HEAP_PAIR_TEX_GATHER_2D(TERRAIN_HEIGHT_MAP, uv);

    // The 2x2 footprint spans one texel along each axis.
    vec2 texelsPerMeter = vec2(HEAP_PAIR_TEX_SIZE_2D(TERRAIN_HEIGHT_MAP, 0)) * GET_PARAMS().terrainPhysicalToTexture;
    vec2 tangentX       = plantSlopeTangent(h.w - h.z, GET_PARAMS().terrainHeightScale, texelsPerMeter.x);
    vec2 tangentZ       = plantSlopeTangent(h.w - h.x, GET_PARAMS().terrainHeightScale, texelsPerMeter.y);

    alignRow0 = vec3(tangentX.x, tangentX.y, 0);
    alignRow1 = plantSlopeNormal(tangentX.x, tangentX.y, tangentZ.x, tangentZ.y);
    alignRow2 = vec3(0, tangentZ.y, tangentZ.x);
  }

  uint32_t      hash        = wangHash(plantIndex);
  precise float yaw         = float(hash & 0xFFFFu) / 65536.0 * M_PI * 2.0;
  precise float scaleFactor = getPlantScaleFactor(plantIndex);
  precise float cosScaled   = cos(yaw) * scaleFactor;
  precise float sinScaled   = sin(yaw) * scaleFactor;

  return mat3x4Cols(getPlantTransformRow(alignRow0.x, alignRow0.y, alignRow0.z, cosScaled, sinScaled, scaleFactor, p.x),
                    getPlantTransformRow(alignRow1.x, alignRow1.y, alignRow1.z, cosScaled, sinScaled, scaleFactor, p.y),
                    getPlantTransformRow(alignRow2.x, alignRow2.y, alignRow2.z, cosScaled, sinScaled, scaleFactor, p.z));
}

vec3 getPlantAabbMin(Plant t, uint32_t plantIndex)
{
  float scaleFactor = getPlantScaleFactor(plantIndex);
  return SHIO_LOAD(UniquePlantBuffer, GET_PARAMS().uniquePlants, getPlantUniqueIndex(t)).aabbMin.xzy * scaleFactor
         + getWorldspacePlantPosition(t, plantIndex);
}

vec3 getPlantAabbMax(Plant t, uint32_t plantIndex)
{
  float scaleFactor = getPlantScaleFactor(plantIndex);
  return SHIO_LOAD(UniquePlantBuffer, GET_PARAMS().uniquePlants, getPlantUniqueIndex(t)).aabbMax.xzy * scaleFactor
         + getWorldspacePlantPosition(t, plantIndex);
}

// Wind-grid resolution as the (x, z) pair windGridCellIndex (scene/wind_grid.h)
// takes.  The clamp of a cell to the grid lives there, shared with the
// simulation and the other readers of its buffers.
uvec2 getWindGridResolution()
{
  return uvec2(GET_PARAMS().windResolutionX, GET_PARAMS().windResolutionZ);
}

vec2 getWindSpeed(int32_t x, int32_t y)
{
  uint32_t airCoord = windGridCellIndex(ivec2(x, y), getWindGridResolution());

  Scene scene = GET_SCENE();

  // Velocity is stored as vec4 (vx, vy, vz, unused) - read vx (index 0) and vz (index 2) for horizontal wind
  float vx = SHIO_LOAD(F32Buffer, scene.airVelocity, 4 * airCoord + 0);
  float vz = SHIO_LOAD(F32Buffer, scene.airVelocity, 4 * airCoord + 2);

  return vec2(vx, vz);
}

// Get the peak plant-deflection magnitude for LOD decisions
// This value has slow decay, preventing LOD popping when waves briefly cancel
float getWindLodMagnitude(int32_t x, int32_t y)
{
  uint32_t airCoord = windGridCellIndex(ivec2(x, y), getWindGridResolution());

  Scene scene = GET_SCENE();

  return SHIO_LOAD(F32Buffer, scene.windLodMagnitude, airCoord);
}

ivec2 getWindGridLocationForPlant(uint32_t plantIndex)
{
  Plant plant = SHIO_LOAD(PlantBuffer, GET_PARAMS().plants, plantIndex);

  // The translation of getPlantTransform(), without building the full matrix.
  vec2 planePosition = getWorldspacePlantPosition(plant, plantIndex).xz;

  planePosition += vec2(GET_PARAMS().sceneSizeX, GET_PARAMS().sceneSizeZ) * 0.5f;

  planePosition /= vec2(GET_PARAMS().sceneSizeX, GET_PARAMS().sceneSizeZ);

  vec2 planeLocation = vec2(planePosition * vec2(GET_PARAMS().windResolutionX, GET_PARAMS().windResolutionZ));
  planeLocation = clamp(planeLocation, vec2(0, 0), vec2(GET_PARAMS().windResolutionX - 1, GET_PARAMS().windResolutionZ - 1));

  return ivec2(int32_t(planeLocation.x), int32_t(planeLocation.y));
}

// Get plant deflection state with inertia (provides smooth, physically-based response)
// Returns the deflection direction/magnitude that plants should bend toward
// This has momentum/inertia, so plants don't snap instantly to wind changes
vec2 getPlantDeflectionAtRoot(uint32_t plantIndex)
{
  ivec2 loc = getWindGridLocationForPlant(plantIndex);

  uint32_t airCoord = windGridCellIndex(loc, getWindGridResolution());

  Scene scene = GET_SCENE();

  // Plant deflection is stored as vec4: (deflectionX, deflectionZ, velocityX, velocityZ)
  // We only need the deflection (first two components)
  if(scene.plantDeflection == 0)
    return getWindSpeed(loc.x, loc.y);  // Fallback to raw wind if buffer not available

  float deflX = SHIO_LOAD(F32Buffer, scene.plantDeflection, 4 * airCoord + 0);
  float deflZ = SHIO_LOAD(F32Buffer, scene.plantDeflection, 4 * airCoord + 1);

  return vec2(deflX, deflZ);
}

vec2 computeWindSpeedAtRoot(uint32_t plantIndex)
{
  // Use plant deflection with inertia instead of raw wind velocity
  // This gives smooth, natural plant movement without jitter
  return getPlantDeflectionAtRoot(plantIndex);
}

// Get the peak plant-deflection magnitude at plant location for LOD decisions
// Uses slowly-decaying peak values to prevent LOD popping when waves briefly cancel
float computeWindLodMagnitudeAtRoot(uint32_t plantIndex)
{
  ivec2 loc = getWindGridLocationForPlant(plantIndex);
  return getWindLodMagnitude(loc.x, loc.y);
}

// Per-plant state for the player wake, built once per plant node and threaded
// down into every bone of that node's chain.
//
// The point of building it once is the early-out: getPlantTransform costs a
// textureGather (terrain-aligned plants sample the height map), and the wake
// only ever touches the handful of plants the player is standing in. Every
// other plant in the forest pays a point-count compare and, at worst, one AABB
// overlap test.
struct PlayerPushContext
{
  mat3x4   plantTransform;  // object -> world for this plant
  uint32_t pushEnabled;     // 0 = plant is nowhere near the wake, skip entirely
};

PlayerPushContext makeInactivePlayerPushContext()
{
  PlayerPushContext ctx;
  ctx.plantTransform = mat3x4Identity();
  ctx.pushEnabled    = 0u;
  return ctx;
}

// Build the wake context for one plant.
//
// The plant's world AABB is what gets tested, not its origin: a tree's origin
// is at its foot while the branches the player actually brushes are meters out
// to the side and up. Computing that AABB is not free, so the point-count and
// strength checks come first -- with the feature off or the player standing
// still, this is a single compare per node.
PlayerPushContext makePlayerPushContext(Plant plant, uint32_t plantIndex)
{
  PlayerPushContext ctx = makeInactivePlayerPushContext();

  if(GET_PARAMS().playerWake.pointCount == 0u || GET_PARAMS().playerWake.strength <= 0.0)
  {
    return ctx;
  }

  vec3 wakeMin = GET_PARAMS().playerWake.aabbMin;
  vec3 wakeMax = GET_PARAMS().playerWake.aabbMax;

  vec3 plantMin = getPlantAabbMin(plant, plantIndex);
  vec3 plantMax = getPlantAabbMax(plant, plantIndex);

  if(!(all(greaterThanEqual(plantMax, wakeMin)) && all(lessThanEqual(plantMin, wakeMax))))
  {
    return ctx;
  }

  ctx.plantTransform = getPlantTransform(plant, plantIndex);
  ctx.pushEnabled    = 1u;
  return ctx;
}

vec3 transformPointAs4x4(mat3x4 m, vec3 p)
{
  vec4 h = vec4(p, 1.0);
  return vec3(dot(m.c[0], h), dot(m.c[1], h), dot(m.c[2], h));
}

// Total world-space shove on one bone, combined over the wake.
//
// Points are loaded one at a time from the parameter buffer rather than copied
// into a local PlayerWake: the block is ~1 kB and this runs per bone.
vec3 playerWakePushForBone(vec3 boneStartWorld, vec3 boneEndWorld)
{
  PlayerWakeAccumulator acc = playerWakeBegin();

  uint32_t count = GET_PARAMS().playerWake.pointCount;
  for(uint32_t i = 0u; i < count; i++)
  {
    acc = playerWakeAccumulate(acc, getPlayerWakePoint(i), boneStartWorld, boneEndWorld, GET_PARAMS().playerWake.recoveryFrequency,
                               GET_PARAMS().playerWake.recoveryDamping, GET_PARAMS().playerWake.overshoot);
  }

  return playerWakeResolve(acc);
}

// The player wake on one bone as a rotation vector (axis * angle) in the
// plant-local frame; zero when nothing pushes the bone. `c` / `s` rotate world
// XZ into that frame, as the wind does. Counts the pushed bones (leaf-brush
// sound).
vec3 playerWakeRotationVector(PlayerPushContext pushCtx, BoneData boneData, float relDepth, float chainCompensation, float c, float s)
{
  if(pushCtx.pushEnabled == 0u)
    return vec3(0.0, 0.0, 0.0);

  vec3 boneStartWorld = transformPointAs4x4(pushCtx.plantTransform, boneData.objectStart);
  vec3 boneEndWorld   = transformPointAs4x4(pushCtx.plantTransform, boneData.objectEnd);

  vec3  push    = playerWakePushForBone(boneStartWorld, boneEndWorld);
  vec2  pushXZ  = push.xz;  // Branches swing sideways; vertical push is dropped.
  float pushMag = length(pushXZ);
  if(pushMag <= 1e-4)
    return vec3(0.0, 0.0, 0.0);

  addrAtomicAdd(SHADER_OUTPUT_ADDR, FOREST_OUTPUT_PLAYER_WAKE_PUSHED_BONES_OFFSET, 1u);

  // Gate the trunk out of the effect. Per-bone rotations compose down the
  // chain, so a trunk bone that responds to the player swings every branch
  // above it -- the tree would lurch as a whole instead of its foliage parting.
  // Raising relDepth to a power leaves the trunk at essentially zero while the
  // tips keep almost all of it.
  float depthGate = pow(relDepth, GET_PARAMS().playerWake.depthExponent);

  // Same chain-length compensation the sway/lean amplitudes get: a 4-bone
  // sapling has far fewer joints to accumulate bend over than a 20-bone pine
  // and would otherwise barely move when brushed.
  float pushAngle =
      min(pushMag * GET_PARAMS().playerWake.strength * depthGate * chainCompensation, GET_PARAMS().playerWake.maxPushAngle);

  // Map the world-space push into the plant-local frame exactly the way the
  // wind does, so both bends live in the same space and the vector sum is
  // meaningful.
  vec2 pushDir   = pushXZ / pushMag;
  vec2 localPush = vec2(pushDir.x * c - pushDir.y * s, pushDir.x * s + pushDir.y * c);

  return normalize(vec3(localPush.y, -localPush.x, 0.0)) * pushAngle;
}

mat3x4 computeLocalBoneTransform3x4(uint32_t            plantIndex,
                                    uint32_t            boneIndex,
                                    uint64_t            boneTransformsAddress,
                                    uint64_t            boneDataAddress,
                                    AnimationProperties props,
                                    float               coeffLodBlend,
                                    uint64_t            nextLodBoneDataAddress,
                                    PlayerPushContext   pushCtx)
{
  BoneTransform boneTransform = SHIO_LOAD(BoneTransformBuffer, boneTransformsAddress, boneIndex);
  BoneData      boneData      = SHIO_LOAD(BoneDataBuffer, boneDataAddress, boneIndex);

  bool isLeaf = (boneData.flags & BONE_FLAG_LEAF) != 0u;

  // Flexibility is relative to this plant's own hierarchy, not to an absolute
  // depth: saplings only have a handful of levels and would otherwise never
  // leave the stiff, trunk-like end of the curves below.
  float relDepth = getBoneRelativeDepth(uint32_t(boneData.depth), uint32_t(boneData.maxDepth));

  // Compensates for how few bones a shallow skeleton has to accumulate bend over.
  float chainCompensation = getBoneChainCompensation(uint32_t(boneData.maxDepth));

  // Generate per-bone randomness for natural variation
  uint32_t h  = wangHash(plantIndex + uint32_t(boneData.originalBoneSeed) + uint32_t(boneData.depth));
  float    r0 = float(h & 0xFFFF) / 65536;
  float    r1 = float(h >> 16) / 65536;
  float    r3 = (r0 + r1) * 0.5f;

  if(r0 == 0.f && r1 == 0.f)
  {
    r0 = 1.f;
  }

  float time = 10.f * GET_PARAMS().timeMs / 1000.f;

  if(GET_PARAMS().windMode == WIND_MODE_SIMULATION)
  {
    // Get wind velocity from simulation (already temporally smoothed)
    vec2  windWorld     = computeWindSpeedAtRoot(plantIndex);
    float windMagnitude = length(windWorld);

    // Per-bone-type oscillation period in seconds. Trunks (depth 0) are
    // slowest; leaves the fastest; branches interpolate over the plant's own
    // depth range, so the tips of a 2-deep sapling flutter as fast as the tips
    // of a 10-deep hero tree. The r3 jitter spreads neighboring trees out of
    // phase so a forest doesn't move in lockstep.
    float period;

    if(boneData.depth == 0)
    {
      period = 6.0 + r3 * 3.0;
    }
    else if(isLeaf)
    {
      period = 1.2 + r3 * 0.6;
    }
    else
    {
      period = 4.0 - relDepth * 2.0 + r3 * 1.0;
    }


    // Stable per-bone phase offset; masking plantIndex to 8 bits keeps the
    // float math precise.
    float phase = (r0 + r1) * M_PI + float(plantIndex & 0xFFu) * 0.1;
    float sway  = getSwayWave(GET_PARAMS().timeMs, period, phase);

    float windInfluence = getWindInfluence(windMagnitude);

    // Sway/lean amplitude scales with wind influence; at zero wind, trees are
    // still. The wind simulator already injects an ambient breeze, so no
    // separate idle-motion term is needed here.
    float swayAmp = boneData.swayAngleAmplitude;
    float leanAmp = boneData.leanAngleAmplitude;
    if(coeffLodBlend > 0.0)
    {
      float swayTgt = 0.0;
      float leanTgt = 0.0;
      if(nextLodBoneDataAddress != uint64_t(0) && boneData.mergeTargetIndex != BONE_DATA_INDEX_INVALID)
      {
        BoneData tgt = SHIO_LOAD(BoneDataBuffer, nextLodBoneDataAddress, uint32_t(boneData.mergeTargetIndex));
        swayTgt      = tgt.swayAngleAmplitude;
        leanTgt      = tgt.leanAngleAmplitude;
      }
      swayAmp = mix(swayAmp, swayTgt, coeffLodBlend);
      leanAmp = mix(leanAmp, leanTgt, coeffLodBlend);
    }
    // Applied after the LOD blend so both sides of the blend get the same
    // per-plant factor and the transition stays continuous.
    swayAmp *= chainCompensation;
    leanAmp *= chainCompensation;

    float amplitude = swayAmp * windInfluence;

    // The rotation axis is wind-direction-driven; a per-plant random axis
    // would produce visible direction discontinuities at LOD blends.
    // yang is the plant's Y-up rotation; we use it to bring wind from world
    // into the plant-local frame so the axis is perpendicular to wind in the
    // model's XY plane (model is Z-up before the world axis swap).
    uint32_t treeHash = wangHash(plantIndex);
    float    yang     = float(treeHash & 0xFFFFu) / 65536.0 * M_PI * 2.0;
    float    c        = cos(yang);
    float    s        = sin(yang);

    vec3 defaultAxis = vec3(s, c, 0.0);

    vec3  axis      = defaultAxis;
    float leanAngle = 0.0;

    if(windMagnitude > 0.001)
    {
      vec2 windDir = windWorld / windMagnitude;

      vec2 localWind = vec2(windDir.x * c - windDir.y * s, windDir.x * s + windDir.y * c);

      axis = normalize(vec3(localWind.y, -localWind.x, 0.0));

      leanAngle = windInfluence * leanAmp;
    }

    float swayAngle = sway * amplitude;
    float angle     = swayAngle + leanAngle;

    // Player wake: the branches the player is physically walking through get
    // shoved aside, on top of whatever the wind is already doing.
    //
    // Wind and wake are combined as rotation *vectors* (axis * angle) rather
    // than as two composed rotations. For the small angles involved here
    // (everything below is under a third of a radian) rotation vectors add to
    // first order, and doing it this way means the existing safety clamp still
    // bounds the total. Composing two separately-clamped rotations would let
    // the pair reach nearly twice that and tear the geometry away from its
    // bones.
    vec3 rotationVector = axis * angle + playerWakeRotationVector(pushCtx, boneData, relDepth, chainCompensation, c, s);

    float combinedAngle = length(rotationVector);

    // Hard-clamp final per-bone angle: anything past ~0.3 rad starts to
    // separate the geometry from its bones and look broken.
    if(combinedAngle > 1e-6)
    {
      axis  = rotationVector / combinedAngle;
      angle = min(combinedAngle, 0.3);
    }
    else
    {
      angle = 0.0;
    }

    mat3x4 rotation = rotationMatrix3x4(axis, angle);
    return multiplyAs4x4(boneTransform.transform, rotation);
  }

  // WIND_MODE_RANDOM_BREEZE: purely random oscillation.
  {
    float windStrength = GET_PARAMS().windStrength;

    float amplitude = (1.f - props.branchRigidity) * windStrength * 0.1f * float(boneData.depth + 1) / 100.f;

    if(boneData.depth == 0)
    {
      float amplitudeDamp = min(0.9f, 1.f - clamp(windStrength / 200.f, 0.f, 1.f));
      amplitude *= 1.f - amplitudeDamp;
    }

    vec3 axis = vec3(r0, 0.0, r1);

    if(isLeaf)
    {
      r3 *= props.leafOscillationFrequency;
      amplitude *= 1.f + (1.f - props.leafRigidity);
      axis.y = 1.0f;
    }

    float angle = amplitude * sin(time * r3 + r3 * M_PI);

    // The player wake parts the branches here too, in the same plant-local
    // frame as under the simulated wind. The sum is clamped like there, but
    // never below the breeze's own angle.
    if(pushCtx.pushEnabled != 0u)
    {
      uint32_t treeHash = wangHash(plantIndex);
      float    yang     = float(treeHash & 0xFFFFu) / 65536.0 * M_PI * 2.0;
      vec3     wake = playerWakeRotationVector(pushCtx, boneData, relDepth, chainCompensation, cos(yang), sin(yang));
      vec3     rotationVector = normalize(axis) * angle + wake;
      float    combinedAngle  = length(rotationVector);
      if(dot(wake, wake) > 0.0 && combinedAngle > 1e-6)
      {
        axis  = rotationVector / combinedAngle;
        angle = min(combinedAngle, max(0.3, abs(angle)));
      }
    }

    mat3x4 rotation                = rotationMatrix3x4(axis, angle);
    mat3x4 currentBoneTransform3x4 = multiplyAs4x4(boneTransform.transform, rotation);
    return currentBoneTransform3x4;
  }
}


void markPartitionWritten(uint32_t partitionID)
{

  if(partitionID == PTLAS_PARTITION_INDEX_GLOBAL)
  {
    partitionID = GET_PARAMS().partitionCount;
  }
  uint32_t timestamp =
      addrAtomicExchange(GET_PARAMS().touchedPartitionsWritten, U32_BYTE_OFFSET(partitionID), GET_PARAMS().frameIndex);
  if(timestamp != GET_PARAMS().frameIndex)
  {
    addrAtomicAdd(GET_PARAMS().touchedPartitionsWritten, U32_BYTE_OFFSET(GET_PARAMS().partitionCount + 1), 1u);
  }
}

void markPartitionUpdated(uint32_t partitionID)
{

  if(partitionID == PTLAS_PARTITION_INDEX_GLOBAL)
  {
    partitionID = GET_PARAMS().partitionCount;
  }
  uint32_t timestamp =
      addrAtomicExchange(GET_PARAMS().touchedPartitionsUpdated, U32_BYTE_OFFSET(partitionID), GET_PARAMS().frameIndex);
  if(timestamp != GET_PARAMS().frameIndex)
  {
    addrAtomicAdd(GET_PARAMS().touchedPartitionsUpdated, U32_BYTE_OFFSET(GET_PARAMS().partitionCount + 1), 1u);
  }
}

float distanceToAABB(vec3 position, vec3 aabbMin, vec3 aabbMax)
{
  // Calculate the closest point on the AABB to the position
  vec3 closestPoint = clamp(position, aabbMin, aabbMax);

  // Return the distance from the position to the closest point
  return length(position - closestPoint);
}


#ifndef FLT_MAX
#define FLT_MAX 3.402823466e+38F
#endif
bool intersectsFrustum(vec3 eyePos, mat4 projView, vec3 aabbMin, vec3 aabbMax)
{
  // Early-out: is the camera inside the AABB?
  if(all(greaterThanEqual(eyePos, aabbMin)) && all(lessThanEqual(eyePos, aabbMax)))
  {
    return true;
  }

  vec3  projectedMin = vec3(FLT_MAX, FLT_MAX, FLT_MAX);
  vec3  projectedMax = vec3(-FLT_MAX, -FLT_MAX, -FLT_MAX);
  float maxZ         = -FLT_MAX;

  // Loop over all 8 corners of the AABB (using bit masks)
  for(int32_t i = 0; i < 8; ++i)
  {
    vec3 corner = vec3((i & 1) != 0 ? aabbMax.x : aabbMin.x, (i & 2) != 0 ? aabbMax.y : aabbMin.y,
                       (i & 4) != 0 ? aabbMax.z : aabbMin.z);

    vec4 clipPos = mulMV(projView, vec4(corner, 1.0));

    if(clipPos.w <= 0.0001)
    {
      continue;  // Skip points behind the near plane
    }

    vec3 ndc     = clipPos.xyz / clipPos.w;
    projectedMin = min(projectedMin, ndc);
    projectedMax = max(projectedMax, ndc);
    maxZ         = max(maxZ, clipPos.z);
  }

  float overscan = 1.2;

  // AABB is completely outside clip space (with overscan)
  if(projectedMax.x < -overscan || projectedMin.x > overscan || projectedMax.y < -overscan || projectedMin.y > overscan || maxZ < 0.0)
  {
    return false;
  }

  return true;
}

#endif
#else

// For intellisense
inline ShaderParameters GET_PARAMS()
{
  return {};
}
#endif

INLINE AnimationProperties getAnimationProperties(uint32_t plantType)
{
  AnimationProperties props;

  switch(plantType)
  {
    default:  // plantType is a 7-bit field; an unknown type animates as medium
    case PLANT_TYPE_MEDIUM:
      props.leafOscillationFrequency = 2.0f;
      props.leafRigidity             = 0.4f;
      props.branchRigidity           = 0.6f;
      break;
    case PLANT_TYPE_LARGE:
      props.leafOscillationFrequency = 2.25f;
      props.leafRigidity             = 0.4f;
      props.branchRigidity           = 0.6f;
      break;
    case PLANT_TYPE_GROUND_COVER:
      props.leafOscillationFrequency = 1.75f;
      props.leafRigidity             = 0.5f;
      props.branchRigidity           = 0.7f;
      break;
    case PLANT_TYPE_SMALL:
      props.leafOscillationFrequency = 2.75f;
      props.leafRigidity             = 0.3f;
      props.branchRigidity           = 0.5f;
      break;
  }

  return props;
}

#ifdef __cplusplus
// The HLSL side reads these members through the byte offsets declared above.
static_assert(sizeof(Plant) == 8, "Plant layout");
static_assert(offsetof(Plant, groupLocalCoordinates) == 2, "Plant layout");
static_assert(offsetof(Plant, singleInstanceIndex_uniquePlantIndex) == 4, "Plant layout");
static_assert(sizeof(UniquePlant) == UNIQUE_PLANT_SIZE, "UniquePlant layout");
static_assert(offsetof(UniquePlant, lods) == UNIQUE_PLANT_LODS_OFFSET, "UniquePlant layout");
static_assert(sizeof(PlantLod) == PLANT_LOD_SIZE, "PlantLod layout");
static_assert(sizeof(LodSpec) == LOD_SPEC_SIZE, "LodSpec layout");
static_assert(offsetof(ShaderParameters, lodSpecs) == FOREST_PARAMS_LOD_SPECS_OFFSET, "ShaderParameters layout");
static_assert(offsetof(ShaderParameters, allocBucketSlotSizes) == FOREST_PARAMS_ALLOC_BUCKET_SLOT_SIZES_OFFSET,
              "ShaderParameters layout");
static_assert(offsetof(ShaderParameters, playerWake) + offsetof(PlayerWake, points) == FOREST_PARAMS_PLAYER_WAKE_POINTS_OFFSET,
              "ShaderParameters layout");
static_assert(sizeof(PlayerWakePoint) == PLAYER_WAKE_POINT_SIZE, "PlayerWakePoint layout");
static_assert(sizeof(LodDynamicInfo) == LOD_DYNAMIC_INFO_SIZE, "LodDynamicInfo layout");
static_assert(offsetof(LodDynamicInfo, usedSlots) == LOD_DYNAMIC_INFO_USED_SLOTS_OFFSET, "LodDynamicInfo layout");
static_assert(sizeof(AllocBucketDynamicInfo) == ALLOC_BUCKET_INFO_SIZE, "AllocBucketDynamicInfo layout");
static_assert(offsetof(AllocBucketDynamicInfo, allocKernelGroupCount) == ALLOC_BUCKET_INFO_GROUP_COUNT_X_OFFSET,
              "AllocBucketDynamicInfo layout");
static_assert(offsetof(AllocBucketDynamicInfo, allocRequests) == ALLOC_BUCKET_INFO_ALLOC_REQUESTS_OFFSET,
              "AllocBucketDynamicInfo layout");
static_assert(offsetof(AllocBucketDynamicInfo, currentAllocRequestCount) == ALLOC_BUCKET_INFO_REQUEST_COUNT_OFFSET,
              "AllocBucketDynamicInfo layout");
static_assert(sizeof(ForestShaderOutput) == FOREST_OUTPUT_SIZE, "ForestShaderOutput layout");
static_assert(offsetof(ForestShaderOutput, updatedZones) == FOREST_OUTPUT_UPDATED_ZONES_OFFSET, "ForestShaderOutput layout");
static_assert(offsetof(ForestShaderOutput, instanceCountInPtlas) == FOREST_OUTPUT_INSTANCE_COUNT_IN_PTLAS_OFFSET,
              "ForestShaderOutput layout");
static_assert(offsetof(ForestShaderOutput, totalUsedPartitions) == FOREST_OUTPUT_TOTAL_USED_PARTITIONS_OFFSET,
              "ForestShaderOutput layout");
static_assert(offsetof(ForestShaderOutput, writeInstanceCount) == FOREST_OUTPUT_WRITE_INSTANCE_COUNT_OFFSET,
              "ForestShaderOutput layout");
static_assert(offsetof(ForestShaderOutput, updateInstanceCount) == FOREST_OUTPUT_UPDATE_INSTANCE_COUNT_OFFSET,
              "ForestShaderOutput layout");
static_assert(offsetof(ForestShaderOutput, freeItemsCount) == FOREST_OUTPUT_FREE_ITEMS_COUNT_OFFSET, "ForestShaderOutput layout");
static_assert(offsetof(ForestShaderOutput, freeItemsBegin) == FOREST_OUTPUT_FREE_ITEMS_BEGIN_OFFSET, "ForestShaderOutput layout");
static_assert(offsetof(ForestShaderOutput, freeItemIndexList) == FOREST_OUTPUT_FREE_ITEM_INDEX_LIST_OFFSET,
              "ForestShaderOutput layout");
static_assert(offsetof(ForestShaderOutput, itemsList) == FOREST_OUTPUT_ITEMS_LIST_OFFSET, "ForestShaderOutput layout");
static_assert(offsetof(ForestShaderOutput, canceledAllocations) == FOREST_OUTPUT_CANCELED_ALLOCATIONS_OFFSET, "ForestShaderOutput layout");
static_assert(offsetof(ForestShaderOutput, pickResultNodeIndex) == FOREST_OUTPUT_PICK_RESULT_NODE_INDEX_OFFSET,
              "ForestShaderOutput layout");
static_assert(offsetof(ForestShaderOutput, numGroupsActiveAsGeometry) == FOREST_OUTPUT_GROUPS_ACTIVE_AS_GEOMETRY_OFFSET,
              "ForestShaderOutput layout");
static_assert(offsetof(ForestShaderOutput, numGroupsActiveAsHeightmap) == FOREST_OUTPUT_GROUPS_ACTIVE_AS_HEIGHTMAP_OFFSET,
              "ForestShaderOutput layout");
static_assert(offsetof(ForestShaderOutput, invalidLodCount) == FOREST_OUTPUT_INVALID_LOD_COUNT_OFFSET, "ForestShaderOutput layout");
static_assert(offsetof(ForestShaderOutput, firstInvalidLodItemIndex) == FOREST_OUTPUT_FIRST_INVALID_LOD_ITEM_INDEX_OFFSET,
              "ForestShaderOutput layout");
static_assert(offsetof(ForestShaderOutput, firstInvalidLodPlantIndex) == FOREST_OUTPUT_FIRST_INVALID_LOD_PLANT_INDEX_OFFSET,
              "ForestShaderOutput layout");
static_assert(offsetof(ForestShaderOutput, firstInvalidLod) == FOREST_OUTPUT_FIRST_INVALID_LOD_OFFSET, "ForestShaderOutput layout");
static_assert(offsetof(ForestShaderOutput, firstInvalidLodItemFlags) == FOREST_OUTPUT_FIRST_INVALID_LOD_ITEM_FLAGS_OFFSET,
              "ForestShaderOutput layout");
static_assert(offsetof(ForestShaderOutput, firstInvalidLodPlantState) == FOREST_OUTPUT_FIRST_INVALID_LOD_PLANT_STATE_OFFSET,
              "ForestShaderOutput layout");
static_assert(offsetof(ForestShaderOutput, firstInvalidLodPass) == FOREST_OUTPUT_FIRST_INVALID_LOD_PASS_OFFSET,
              "ForestShaderOutput layout");
static_assert(offsetof(ForestShaderOutput, playerWakePushedBones) == FOREST_OUTPUT_PLAYER_WAKE_PUSHED_BONES_OFFSET,
              "ForestShaderOutput layout");
static_assert(offsetof(ForestShaderOutput, lodInfo) == FOREST_OUTPUT_LOD_INFO_OFFSET, "ForestShaderOutput layout");
static_assert(offsetof(ForestShaderOutput, allocBucketInfo) == FOREST_OUTPUT_ALLOC_BUCKET_INFO_OFFSET, "ForestShaderOutput layout");
}  // namespace forest_shaderio
#endif


#endif  // FOREST_SHADERIO_H
