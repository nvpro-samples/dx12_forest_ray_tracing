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

// plant_lod/plant_lod_types.hpp --- data types owned by the LOD baker.
//
// Per-plant geometry, bone skeletons, OMM descriptors, per-LOD metadata, plus
// the BakerConfig consumed by the public API in forest_generator.hpp.  This is
// the public surface of the baker: every type that crosses the baker / app
// boundary lives here.
//
// forest_generator.hpp re-exports these types as forestgen:: aliases for the
// rest of the forest module; this header itself stays free of app types so the
// baker is self-contained.

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

// Number of geometry LODs per plant element (0 = detailed, 1 = degraded).
#define PLANT_GEOMETRY_LODS 2
// Number of plant-level LODs in the hierarchy (skeleton + element subset).
#define PLANT_LODS 6

namespace plant_lod {

// Baker-owned vertex layout.  The app's scene::Vertex / scene::BoneWeight are
// type aliases of these definitions (see scene.hpp) so this header is
// self-sufficient.  Bones attach to whole elements, not to vertices: every
// PlantElement is fully assigned to one bone in skeletons[lod] (see
// PlantElement::boneWeights[0]).

struct BoneWeight
{
  uint32_t boneIndex = ~0u;
  float    weight    = 0.f;

  template <class Archive>
  void serialize(Archive& ar)
  {
    ar(boneIndex, weight);
  }
};

struct Vertex
{
  glm::vec3 position;
  uint32_t  octantNormal;
  glm::vec2 texCoord;

  template <class Archive>
  void serialize(Archive& ar)
  {
    ar(position, octantNormal, texCoord);
  }
};

enum PlantElementType
{
  eBranch,
  eLeafTwig,
  eComposite
};

enum GeometryKind
{
  eGeometryHero          = 0,  // full detail triangle geometry
  eGeometryTemporary     = 1,  // temporary OMM baking target
  eGeometryTriangle      = 2,  // Triangle. May include OMMs
  eGeometryCluster       = 3,  // source geometry for cluster
  eGeometryMergedCluster = 4   // cluster blas
};

struct PlantElementGeometry
{
  std::vector<Vertex>     vertices;
  std::vector<glm::uvec3> triangles;
  std::vector<uint32_t>   ommIndices;
  glm::vec3               aabbMin     = {};
  glm::vec3               aabbMax     = {};
  uint32_t                geometryLod = 0u;
  uint32_t                lod         = 0u;
  std::vector<uint32_t>   perTriangleMaterialId;
  uint32_t                skeletonIndex = ~0u;
  // Valid for eGeometryMergedCluster: indices of the cluster geometries merged in this geometry.
  std::vector<uint32_t> clusters;

  // Maximum object space approximation error for OMM geometry.
  float lodOmmError = 0.f;
  // Maximum object space approximation error for non-OMM geometry.
  float lodNonOmmError = 0.f;

  uint32_t numNonOMMVertices = 0;
  // Geometry usage kind; defaults to hero geometry.
  GeometryKind geometryKind = eGeometryHero;

  template <class Archive>
  void serialize(Archive& ar)
  {
    ar(vertices, triangles, ommIndices, aabbMin, aabbMax, geometryLod, lod, perTriangleMaterialId, skeletonIndex,
       clusters, lodOmmError, lodNonOmmError, numNonOMMVertices, geometryKind);
  }
};

struct PlantOpacityMicroMapMaterial
{
  uint32_t microMapIndex     = 0;
  uint32_t baseMaterialIndex = 0;

  template <class Archive>
  void serialize(Archive& ar)
  {
    ar(microMapIndex, baseMaterialIndex);
  }
};

struct PlantOpacityMicroMap
{
  uint32_t subdivisionLevel         = {};   // fragment (shading) level
  uint32_t micromapSubdivisionLevel = {};   // opacity level: subdivisionLevel + the bake's super-sample level
  uint32_t groupIndex               = ~0u;  // only triangles with matching group ID project onto this OMM
  uint32_t baseMaterialIndex        = ~0u;  // Sparse data stores a material index offset relative to this base index
  // Index of the OMM proxy triangle in geometries[micromapGeometry.geometryIndex].triangles.
  uint32_t geometryTriangleIndex = ~0u;
  // Distance range of the projected triangles to the OMM.
  float minDistance = 0.f;
  float maxDistance = 0.f;
  enum MapType
  {
    eMicroMapType_Unknown,
    eMicroMapType_SingleGeometry,
    eMicroMapType_MergedGeometry,
    eMicroMapType_FullPlant
  } mapType = eMicroMapType_Unknown;
  template <class Archive>
  void serialize(Archive& ar)
  {
    ar(subdivisionLevel, micromapSubdivisionLevel, groupIndex, baseMaterialIndex, geometryTriangleIndex, minDistance,
       maxDistance, mapType);
  }
};

struct PlantOpacityMicroMapGeometry
{
  // original full detail geometry.
  std::vector<uint32_t> sourceGeometryIndices;
  // transforms for the source geometry
  std::vector<glm::mat4> sourceGeometryTransforms;
  // original material.
  std::vector<uint32_t> perSourceTriangleMaterialIndex;
  // approximate omm geometry.
  uint32_t geometryIndex = ~0u;

  // Number of OMMs per projection axis (triangle vs quad)
  uint32_t ommsPerProjection = 1u;

  // per geometry triangle micromap indices.
  std::vector<uint32_t> micromaps;
  // per source geometry triangle micromap groups.
  std::vector<uint32_t> groups;
  // per geometry offset in the above groups array
  std::vector<uint32_t> perGeometryGroupOffset;

  template <class Archive>
  void serialize(Archive& ar)
  {
    ar(sourceGeometryIndices, sourceGeometryTransforms, perSourceTriangleMaterialIndex, geometryIndex,
       ommsPerProjection, micromaps, groups, perGeometryGroupOffset);
  }
};

struct Bone
{
  // The LOD bake bounds the sway as A * wind + B (B wind-independent); the
  // renderer animates (A + B) * wind times the chain compensation
  // (ForestDx12::buildAndUploadSkeletons, computeLocalBoneTransform3x4).
  float swayAngleAmplitudeA = 0.f;
  float swayAngleAmplitudeB = 0.f;

  // lean angle is linear in the wind influence (amplitude = A * wind)
  float leanAngleAmplitude = 0.f;

  glm::mat4             transform = {};
  std::vector<uint32_t> childrenIndices;
  uint32_t              depth       = 0u;
  uint32_t              parentIndex = ~0u;

  uint32_t              originalIndex = ~0u;
  std::vector<uint32_t> mergedOriginalIndices;
  uint32_t              mergeTargetIndex = ~0u;

  template <class Archive>
  void serialize(Archive& ar)
  {
    ar(transform, childrenIndices, depth, parentIndex, originalIndex, mergedOriginalIndices, mergeTargetIndex,
       leanAngleAmplitude, swayAngleAmplitudeA, swayAngleAmplitudeB);
  }
};

struct Skeleton
{
  std::vector<Bone> bones;
  uint32_t          rootIndex = 0u;
  template <class Archive>
  void serialize(Archive& ar)
  {
    ar(bones, rootIndex);
  }
};

struct PlantElement
{
  uint32_t                geometryIndex[PLANT_GEOMETRY_LODS] = {};
  PlantElementType        type          = {};
  glm::mat4               transform     = {};
  uint32_t                parentIndex   = ~0u;
  uint32_t                branchLevel   = ~0u;
  uint32_t                materialIndex = ~0u;
  uint32_t                lod           = ~0u;
  std::vector<BoneWeight> boneWeights;
  uint32_t                uniquePlantIndex = 0u;
  uint32_t                mergeTargetIndex = 0u;

  template <class Archive>
  void serialize(Archive& ar)
  {
    ar(geometryIndex, type, transform, parentIndex, branchLevel, materialIndex, lod, boneWeights, uniquePlantIndex, mergeTargetIndex);
  }
};

struct PlantLod
{
  std::vector<uint32_t> elementIndices;

  float scale       = 0.0f;
  float endDistance = 0.0f;

  template <class Archive>
  void serialize(Archive& ar)
  {
    ar(elementIndices, scale, endDistance);
  }
};

// Shader-side constants the baker needs.  Passing them through a BakerConfig
// keeps the baker independent of the shader binding layout and makes its inputs
// explicit.  The app populates BakerConfig once from its shader-side
// source of truth (see loadOrBuildForestAssets in forest_generator.cpp).
struct AnimationProperties
{
  float leafRigidity   = 0.f;
  float branchRigidity = 0.f;
};

struct BakerConfig
{
  // Per-plant-type animation tuning.  Indexed by integer plant type id
  // (= forestgen::PlantType).  Must be populated by the caller with one
  // entry for every plant type used in the forest.
  std::vector<AnimationProperties> animationProperties;

  // Default wind influence used when estimating LOD animation error and
  // simplifying skeletons.
  float defaultWindInfluence = 0.f;

  // Size in bytes of one GPU-side OMM sparse block / metadata entry.
  // Used by LOD memory estimation inside the baker.
  size_t ommSparseBlockSize = 0;
  size_t ommMetadataSize    = 0;
};

// Per-bone amplitudes produced by computeBoneAnimationParams.  Indexed by
// bone index in the plant's LOD-0 skeleton (plant.skeletons[0].bones); the
// caller is responsible for splicing them back onto Bone members of the
// same skeleton.
struct BoneAmplitudes
{
  float leanAngleAmplitude  = 0.f;
  float swayAngleAmplitudeA = 0.f;
  float swayAngleAmplitudeB = 0.f;
};

}  // namespace plant_lod
