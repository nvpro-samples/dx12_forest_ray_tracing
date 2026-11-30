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

#ifndef OMM_SPARSE_DATA_UTILS_H
#define OMM_SPARSE_DATA_UTILS_H

// Closest-hit-side OMM (Opacity Micromap) sparse-data lookup.
//
// The GPU bake (libs/ommlod/shaders/ommlod_omm_bake.hlsl, pass 1) writes a
// "sparse" pool where each OMM block only stores samples for opaque
// micro-triangles (one bit per micro tri in `block.bitmask`); transparent
// micro-tris are skipped, so we use bitCount to translate a global
// micro-triangle index into a sparse-pool index. The packing types are in
// `libs/ommlod/include/ommlod_gpu_types.h` and the constants in
// `libs/ommlod/include/ommlod.h`
// (`OMMLOD_OMM_MATERIAL_MICROMAP_BASE` is the base material index that
// `materialIndexToOmmIndex()` from `terrain/stamp_utils.h` peels off to
// turn a hit-shader material index back into an entry in `perOmmMetadata`).
//
// A micro-triangle without its own sample borrows the next stored sample in its
// 32-fragment block (the block's last one when none follows). Only a block
// with no sample at all falls back to the
// geometric normal, texcoord (0.5, 0.5), AO 1 and the OMM's base material;
// failed bounds checks return materialIndex ~0u.
#include "terrain/stamp_utils.h"
#include "ommlod_omm_utils.hlsli"  // libs/ommlod/shaders: micro-triangle indexing shared with the bake

#ifndef REF
#define REF(_type) inout _type
#endif
#ifndef CREF
#define CREF(_type) in _type
#endif

// Duff et al. tangent: the frame for hits without a proxy triangle (stamped
// terrain, `localFaceEdge1 == vec3(0)`) and the default tangent of the early
// returns in `lookUpOmmSparseData`.  It
// cannot reproduce the bake frame, so normals decoded on that path are rotated
// about the normal by an unknown angle.
vec3 ommProxyTangent(vec3 normal)
{
  if(normal.z < -0.99998796F)
    return vec3(0.0F, -1.0F, 0.0F);

  float a = 1.0F / (1.0F + normal.z);
  float b = -normal.x * normal.y * a;
  return vec3(1.0F - normal.x * normal.x * a, b, -normal.x);
}

// Sparse normals are stored relative to the proxy triangle's edge frame (see
// ommlod_GpuOmmTarget in libs/ommlod/include/ommlod_gpu_types.h), so the decode
// frame is rebuilt from that same triangle:
//
//   `localFaceNormal`  normalize(cross(p1 - p0, p2 - p0)), NOT flipped for the
//                      ray direction -- `backside` selects the face, here and
//                      in the bake, so the flip is applied identically to the
//                      whole frame below.
//   `localFaceEdge1`   p1 - p0, with the vertex order the bake used.
//                      vec3(0) when there is no triangle (stamped hits).
//   `localToWorldNormal`  row-vector normal matrix for the space those two are
//                      expressed in, i.e. the 3x3 of WorldToObject3x4() for a
//                      proxy hit (mulVM applies it), or the identity if they
//                      are already world.
//
// Any transform baked into the proxy vertices (the LOD group merge does exactly
// that) is absorbed automatically: it shows up in `localFaceEdge1` and
// `localFaceNormal`, so the rebuilt frame carries it too.
//
// `worldTangent` is written, not read: the decode frame is derived here so it
// cannot drift from the bake frame at a call site.
void lookUpOmmSparseData(REF(Scene) scene,
                         vec3 barycentrics,
                         vec3 rayDir,
                         REF(HitState) hit,
                         REF(vec3) worldNormal,
                         REF(vec3) worldTangent,
                         REF(vec3) worldGeoNormal,
                         bool  backside,
                         vec3  localFaceNormal,
                         vec3  localFaceEdge1,
                         mat3  localToWorldNormal,
                         float textureWorldFootprint)
{
  // Geometric fallbacks for the early returns below, which callers still pack.
  worldNormal  = worldGeoNormal;
  worldTangent = ommProxyTangent(worldGeoNormal);
  hit.ao       = float16_t(1.f);
  hit.texCoord = vec2(0.5f, 0.5f);
  hit.texGrad  = float16_t(0.f);

  if(!isPlantMaterialIndex(int32_t(hit.materialIndex)) || scene.perOmmMetadata == uint64_t(0)
     || scene.ommSparseBlocksBase == uint64_t(0) || scene.ommSparseDataBase == uint64_t(0))
  {
    hit.materialIndex = ~0u;
    return;
  }

  uint32_t ommIndex = materialIndexToOmmIndex(int32_t(hit.materialIndex));
  if(ommIndex >= scene.ommMetadataCount)
  {
    hit.materialIndex = ~0u;
    return;
  }

  OmmMetadata omm = SHIO_LOAD(OmmMetadataBuffer, scene.perOmmMetadata, ommIndex);

  uint32_t microTriangleIndex = ommlodBary2indexFromFloat(barycentrics.y, barycentrics.z, omm.subdivisionLevel);

  uint32_t blockIndex     = microTriangleIndex >> 5;
  uint32_t bitIndex       = microTriangleIndex & 31;
  uint32_t sparseBlockIdx = omm.sparseBlockIndex + blockIndex;

  if(sparseBlockIdx >= scene.ommSparseBlockCount)
  {
    hit.materialIndex = ~0u;
    return;
  }

  OmmSparseBlock block               = SHIO_LOAD(OmmSparseBlockBuffer, scene.ommSparseBlocksBase, sparseBlockIdx);
  uint32_t       sparseSampleInBlock = bitCount(block.bitmask & ((1u << bitIndex) - 1));

  // micro triangles with insufficient opaque subsamples borrow their neighbor sample in the block.
  // if there's no samples to the right, clamp to take the neighbor to the left.
  const uint32_t totalSparseSamplesInBlock = bitCount(block.bitmask);

  // Rebuild the bake frame. Keep this identical to ommlod_fillOmmBakeTargets.
  vec3 localNormal = normalize(localFaceNormal);
  vec3 localTangent, localBitangent;

  if(dot(localFaceEdge1, localFaceEdge1) > 0.0)
  {
    localTangent   = normalize(localFaceEdge1);
    localBitangent = normalize(cross(localNormal, localTangent));
  }
  else
  {
    // Fall back to a normal-only basis.
    localTangent   = ommProxyTangent(localNormal);
    localBitangent = cross(localNormal, localTangent);
  }

  if(backside)
  {
    localNormal    = -localNormal;
    localTangent   = -localTangent;
    localBitangent = -localBitangent;
  }

  worldTangent = normalize(mulVM(localTangent, localToWorldNormal));

  // Fallback for a block with no stored sample, e.g. when the hit's micro-triangle
  // index differs from the bake's through floating-point operation order.
  if(totalSparseSamplesInBlock == 0)
  {
    hit.materialIndex = 0;
  }
  else
  {

    sparseSampleInBlock = min(sparseSampleInBlock, totalSparseSamplesInBlock - 1);

    uint32_t sparseSampleIndex = block.baseIndex + sparseSampleInBlock;
    sparseSampleIndex          = 2 * sparseSampleIndex + (backside ? 1 : 0);

    // ommSparseDataCount counts the records of both faces.
    if(sparseSampleIndex >= scene.ommSparseDataCount)
    {
      hit.materialIndex = ~0u;
      return;
    }

    OmmSparseData data = SHIO_LOAD(OmmSparseDataBuffer, scene.ommSparseDataBase, sparseSampleIndex);

    vec3     normal;
    vec2     texCoord;
    float    ao;
    uint32_t materialOffset;
    decodeOmmSparseData(data, texCoord, normal, ao, materialOffset);
    hit.materialIndex = materialOffset;
    hit.ao            = float16_t(ao);
    hit.texCoord      = texCoord;

    vec3 decoded = normal.x * localTangent + normal.y * localBitangent + normal.z * localNormal;
    worldNormal  = normalize(mulVM(decoded, localToWorldNormal));
  }

  hit.materialIndex += omm.baseMaterialIndex;

  // Flip the decoded normal toward the ray when it faces away. Each face has
  // its own baked record (AO included), selected by backside above.
  if(dot(worldNormal, rayDir) > 0.f)
    worldNormal = -worldNormal;

  uint32_t materialMetadata = 0u;
  if(scene.materialCount != 0u && scene.materialMetadata != 0)
  {
    materialMetadata = SHIO_LOAD(U32Buffer, scene.materialMetadata, safeSceneMaterialIndex(scene, hit.materialIndex));
  }
  float averageUvDensity = materialMetadataAverageTextureUvDensity(materialMetadata);
  hit.texGrad            = float16_t(textureWorldFootprint * averageUvDensity);

  // discard original OMM imposter surface.
  worldGeoNormal = worldNormal;
}

#endif  // OMM_SPARSE_DATA_UTILS_H
