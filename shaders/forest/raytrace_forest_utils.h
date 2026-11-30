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

#ifndef RAYTRACE_FOREST_UTILS_H
#define RAYTRACE_FOREST_UTILS_H

// Hit and material helpers of the forest + terrain ray tracing:
//
//   * closest hit (FOREST_CLOSEST_HIT; raytrace_beauty_gi.rchit.hlsl,
//     raytrace_aux.rchit.hlsl): getHitMetadata / getHitState for mesh, cluster
//     and OMM proxy hits -- ray-differential texture LOD, UV tangent frame, and
//     the OMM (Opacity Micromap) decoded-hit lookup that defers to
//     `omm_sparse_data_utils.h` when `isPlantMaterialIndex(hit.materialIndex)`
//     reports the geometry is plant foliage -- the OMM material range is the
//     negative per-triangle indices counting down from
//     `OMMLOD_OMM_MATERIAL_MICROMAP_BASE` (see `terrain/stamp_utils.h`);
//   * raygen (raytrace_beauty_gi.rgen.hlsl): getHitMaterial, the material
//     evaluation of every path vertex -- glTF materials, the terrain material
//     map with triplanar normals, macro albedo, break-up and rock bedding,
//     surface water (damp ground, puddles, authored water, foam), leaf cuticle,
//     bark ground blend -- and the spell-orb look.
//
// Mesh hits compute a pointOffset the raygen does not apply (only terrain
// shadow rays use an offset, raytrace_terrain_utils.h); OMM hits carry none.
// Secondary rays go through a fast path that skips multi-scale triplanar
// and bark-base-color blending; the visual cost is negligible
// on indirect lighting and the I-cache savings are real.

#ifdef __cplusplus
#include "glm/glm.hpp"
#include "glm/common.hpp"
using namespace glm;

#endif

#include "forest_compat.h"
#include "renderer/raytrace_utils.h"
#include "forest/omm_sparse_data_utils.h"
#include "renderer/shadow_terminator.h"
#include "terrain/terrain_shaderio.h"
#include "terrain/terrain_material_utils.h"
#include "scene/wind_grid.h"
#include "nvpro/dh_tonemap.h"  // toLinear

// Terrain maps and material textures are heap slot pairs (TERRAIN_HEIGHT_MAP,
// TERRAIN_MATERIAL_MAP, WATER_SURFACE_HEIGHT_MAP, TERRAIN_ALBEDO_MAP and
// MAT_EVAL_TEXTURE(idx) in renderer/raytrace_common.h), sampled through the
// HEAP_PAIR_* wrappers of misc_utils.h.

// Upper-left 3x3 of a mat4x3: its first three columns.
mat3 mat3FromMat4x3(mat4x3 m)
{
  return mat3Cols(m.c[0], m.c[1], m.c[2]);
}

// Give stamp-promoted hits the coarse-LOD normal-distribution correction.
// See the use site in getHitMaterial().
#define STAMP_NORMAL_PERTURBATION 1

// fp32 counterpart of the nvpro orthonormalBasis (func.h), which works in f16vec3.
void localOrthonormalBasis(vec3 normal, out vec3 tangent, out vec3 bitangent)
{
  if(normal.z < -0.99998796F)  // Handle the singularity
  {
    tangent   = vec3(0.0F, -1.0F, 0.0F);
    bitangent = vec3(-1.0F, 0.0F, 0.0F);
    return;
  }
  float a   = 1.0F / (1.0F + normal.z);
  float b   = -normal.x * normal.y * a;
  tangent   = vec3(1.0F - normal.x * normal.x * a, b, -normal.x);
  bitangent = vec3(b, 1.0f - normal.y * normal.y * a, -normal.y);
}

// World-space size of one pixel at `pos`, for a surface facing the camera.
float terrainPixelFootprint(vec3 pos)
{
  return length(pos - FRAME_INFO.viewPos) * rtPixelAngle();
}

float terrainNormalLodFromDistance(vec3 worldPos, GltfTextureInfo tinfo)
{
  if(!isTexturePresent(tinfo))
  {
    return 0.0;
  }

  float pixelWorld = terrainPixelFootprint(worldPos);

#ifndef USE_SIMPLE_GLTF_MATERIAL
  vec2  scale   = vec2(length(tinfo.uvTransform.c[0].xy), length(tinfo.uvTransform.c[1].xy));
  float uvScale = max(scale.x, scale.y);
#else
  float uvScale = 1.0;
#endif

  vec2  texSize    = vec2(HEAP_PAIR_TEX_SIZE_2D(MAT_EVAL_TEXTURE(tinfo.index), 0));
  float texelWorld = 1.0 / (max(uvScale, 1e-6) * max(texSize.x, texSize.y));
  float lod        = log2(max(pixelWorld / max(texelWorld, 1e-6), 1e-6));
  int   levels     = max(HEAP_PAIR_TEX_LEVELS_2D(MAT_EVAL_TEXTURE(tinfo.index)), 1);
  float maxLod     = float(levels - 1);
  return clamp(lod, 0.0, maxLod);
}

// Decode one tangent-space normal-map sample and scale its XY.
vec3 _decodeNormalRgb(vec3 rgb, float normalScale)
{
  vec3 n = rgb * 2.0 - 1.0;
  n.xy *= normalScale;
  return n;
}

#if STOCHASTIC_USE_SIMPLEX_GRID

// Sample one simplex vertex of a NORMAL MAP and return the decoded tangent
// normal whose XY components have been counter-rotated by -theta so they
// align with the (still grid-pre-rotated) UV axes. The caller applies the
// inverse grid pre-rotation once on the blended result.
vec3 _stochSampleVertexNormalLod(in GltfTextureInfo tinfo, vec2 scaledUv, vec2 vertex, vec2 hashKey, float cellSize, float seedOffset, float lod, float normalScale)
{
  vec3  h        = _stochCellHash(hashKey, seedOffset);
  float cs       = cos(h.x);
  float sn       = sin(h.x);
  vec2  local    = scaledUv - vertex;
  vec2  rotated  = vec2(local.x * cs - local.y * sn, local.x * sn + local.y * cs);
  vec2  sampleUv = (vertex + rotated + vec2(h.y, h.z)) * cellSize;
  vec3 n = _decodeNormalRgb(HEAP_PAIR_TEX_SAMPLE_LOD_2D(MAT_EVAL_TEXTURE(tinfo.index), sampleUv, lod).xyz, normalScale);
  // Counter-rotate XY by -theta to undo the per-cell rotation, so the
  // normal's tangent-space directions match the (pre-rotated) UV axes.
  vec2 xy = vec2(n.x * cs + n.y * sn, -n.x * sn + n.y * cs);
  return vec3(xy.x, xy.y, n.z);
}

vec3 sampleStochasticNormalLodLayer(in GltfTextureInfo tinfo, vec2 uv, float lod, float cellSize, float seedOffset, float normalScale)
{
  vec2 rotated  = _stochGridPreRotate(uv);
  vec2 scaledUv = rotated / cellSize;

  vec2 v0, v1, v2, k0, k1, k2;
  vec3 w;
  _stochSimplexVertices(scaledUv, v0, v1, v2, k0, k1, k2, w);

  vec3 n0 = _stochSampleVertexNormalLod(tinfo, scaledUv, v0, k0, cellSize, seedOffset, lod, normalScale);
  vec3 n1 = _stochSampleVertexNormalLod(tinfo, scaledUv, v1, k1, cellSize, seedOffset, lod, normalScale);
  vec3 n2 = _stochSampleVertexNormalLod(tinfo, scaledUv, v2, k2, cellSize, seedOffset, lod, normalScale);

  vec3 blended = n0 * w.x + n1 * w.y + n2 * w.z;
  // Counter-rotate XY through the inverse of the fixed grid pre-rotation.
  vec2 xy = _stochGridPostRotate(blended.xy);
  return vec3(xy.x, xy.y, blended.z);
}

vec3 sampleStochasticNormalLodLayerFast(in GltfTextureInfo tinfo, vec2 uv, float lod, float cellSize, float seedOffset, float normalScale)
{
  vec2 rotated  = _stochGridPreRotate(uv);
  vec2 scaledUv = rotated / cellSize;

  vec2 v0, v1, v2, k0, k1, k2;
  vec3 w;
  _stochSimplexVertices(scaledUv, v0, v1, v2, k0, k1, k2, w);

  vec2 vBest, kBest;
  _stochNearestVertex(w, v0, v1, v2, k0, k1, k2, vBest, kBest);

  vec3 n  = _stochSampleVertexNormalLod(tinfo, scaledUv, vBest, kBest, cellSize, seedOffset, lod, normalScale);
  vec2 xy = _stochGridPostRotate(n.xy);
  return vec3(xy.x, xy.y, n.z);
}

#else  // !STOCHASTIC_USE_SIMPLEX_GRID

// Fallback: plain SampleLevel (no stochastic randomization).
vec3 sampleStochasticNormalLodLayer(in GltfTextureInfo tinfo, vec2 uv, float lod, float cellSize, float seedOffset, float normalScale)
{
  return _decodeNormalRgb(HEAP_PAIR_TEX_SAMPLE_LOD_2D(MAT_EVAL_TEXTURE(tinfo.index), uv, lod).xyz, normalScale);
}

vec3 sampleStochasticNormalLodLayerFast(in GltfTextureInfo tinfo, vec2 uv, float lod, float cellSize, float seedOffset, float normalScale)
{
  return sampleStochasticNormalLodLayer(tinfo, uv, lod, cellSize, seedOffset, normalScale);
}

#endif  // STOCHASTIC_USE_SIMPLEX_GRID

// Helper: sample and decode one triplanar normal scale level, skipping negligible axes.
// Both faces of an axis share the same UVs (no mirroring), so only the
// out-of-plane component takes the face sign; the in-plane relief keeps its
// world direction.
//
// The stochastic simplex sampler internally decodes the RGB,
// scales XY by `normalScale`, counter-rotates by the per-vertex `theta`
// before blending, and finally undoes the fixed grid pre-rotation. The
// returned tangent-space normal therefore has XY aligned with world UV
// axes and can be projected to world space directly.
vec3 sampleTriplanarNormalLodScale(in GltfTextureInfo tinfo, float lod, float normalScale, vec3 w, vec3 pos, float seedOffset, vec3 nrmSign)
{
  vec3 accum = vec3(0.0, 0.0, 0.0);
  if(w.x > 0.0)
  {
    vec2 uvX = applyUvTransform(pos.zy, tinfo);
    vec3 nx = TERRAIN_TRIPLANAR_FAST_STOCHASTIC != 0 ?
                  sampleStochasticNormalLodLayerFast(tinfo, uvX, lod, STOCHASTIC_TILING_CELL_SIZE, seedOffset, normalScale) :
                  sampleStochasticNormalLodLayer(tinfo, uvX, lod, STOCHASTIC_TILING_CELL_SIZE, seedOffset, normalScale);
    accum += normalize(vec3(nrmSign.x * nx.z, nx.y, nx.x)) * w.x;
  }
  if(w.y > 0.0)
  {
    vec2 uvY = applyUvTransform(pos.xz, tinfo);
    vec3 ny = TERRAIN_TRIPLANAR_FAST_STOCHASTIC != 0 ?
                  sampleStochasticNormalLodLayerFast(tinfo, uvY, lod, STOCHASTIC_TILING_CELL_SIZE, seedOffset, normalScale) :
                  sampleStochasticNormalLodLayer(tinfo, uvY, lod, STOCHASTIC_TILING_CELL_SIZE, seedOffset, normalScale);
    accum += normalize(vec3(ny.x, nrmSign.y * ny.z, ny.y)) * w.y;
  }
  if(w.z > 0.0)
  {
    vec2 uvZ = applyUvTransform(pos.xy, tinfo);
    vec3 nz = TERRAIN_TRIPLANAR_FAST_STOCHASTIC != 0 ?
                  sampleStochasticNormalLodLayerFast(tinfo, uvZ, lod, STOCHASTIC_TILING_CELL_SIZE, seedOffset, normalScale) :
                  sampleStochasticNormalLodLayer(tinfo, uvZ, lod, STOCHASTIC_TILING_CELL_SIZE, seedOffset, normalScale);
    accum += normalize(vec3(nz.x, nz.y, nrmSign.z * nz.z)) * w.z;
  }
  return normalize(accum);
}

vec3 sampleTriplanarNormalLod(in GltfTextureInfo tinfo, MeshState state, float lod, float normalScale)
{
  vec3 nrm     = normalize(g_triplanarState.normal);
  vec3 w       = triplanarWeights(nrm);
  vec3 nrmSign = sign(nrm);

  // Cull axes with negligible weight and renormalize.
  w.x = w.x > TRIPLANAR_WEIGHT_THRESHOLD ? w.x : 0.0;
  w.y = w.y > TRIPLANAR_WEIGHT_THRESHOLD ? w.y : 0.0;
  w.z = w.z > TRIPLANAR_WEIGHT_THRESHOLD ? w.z : 0.0;
  w /= max(w.x + w.y + w.z, 1e-6);

  vec3 n0 = sampleTriplanarNormalLodScale(tinfo, lod, normalScale, w,
                                          g_triplanarState.position * TERRAIN_DISP_MS_SCALE0, 0.0, nrmSign);

  // Each scale stretches the texture in world space, so the same pixel
  // footprint covers fewer texels and the correct mip is lower by log2(scale):
  // -2 for SCALE1 (4x stretch), -4 for SCALE2 (16x).  Passing the base `lod`
  // to every layer would over-blur the stretched layers, which carry most of
  // the normal (85% in the two-scale build), by 2 and 4 mip levels, leaving a
  // smooth normal however strong the source map is.
  vec3 n1 = sampleTriplanarNormalLodScale(tinfo, max(lod + log2(TERRAIN_DISP_MS_SCALE1), 0.0), normalScale, w,
                                          g_triplanarState.position * TERRAIN_DISP_MS_SCALE1, 37.0, nrmSign);

  vec3 blended;
// #if, not #ifdef: raytrace_common.h defines TERRAIN_TRIPLANAR_TWO_SCALE (and
// raytrace_terrain_utils.h falls back to 0), so the macro is always defined.
#if TERRAIN_TRIPLANAR_TWO_SCALE
  float wsum = TERRAIN_DISP_MS_WEIGHT0 + TERRAIN_DISP_MS_WEIGHT1;
  blended    = normalize((n0 * TERRAIN_DISP_MS_WEIGHT0 + n1 * TERRAIN_DISP_MS_WEIGHT1) / max(wsum, 1e-6));
#else
  vec3 n2 = sampleTriplanarNormalLodScale(tinfo, max(lod + log2(TERRAIN_DISP_MS_SCALE2), 0.0), normalScale, w,
                                          g_triplanarState.position * TERRAIN_DISP_MS_SCALE2, 73.0, nrmSign);

  blended = normalize(n0 * TERRAIN_DISP_MS_WEIGHT0 + n1 * TERRAIN_DISP_MS_WEIGHT1 + n2 * TERRAIN_DISP_MS_WEIGHT2);
#endif
  if(dot(blended, vec3(state.N)) < 0.0F)
    blended = -blended;
  return blended;
}

// Terrain normal under a plant, for bending the bark normal toward the ground
// in the plant-base blend below.  The authored terrain normal map wins when
// there is one, so the heightmap fallback runs only for terrains without one;
// that fallback is the shared one-texel gradient (terrainHeightmapNormal in
// terrain_material_utils.h).
vec3 terrainNormalFromHeight(vec2 uv)
{
  if(pc.terrainHasNormalMap != 0u)
    return terrainDecodeNormalMap(uv);
  return terrainHeightmapNormal(uv, pc.terrainPhysicalToTexture, pc.terrainHeightScale);
}

// Stochastic terrain-material lookup: jitters the sample by an anisotropic,
// rotated disk whose shape and offset are fixed per world position, so the
// pick is frame-stable.
uint32_t terrainStochasticMaterialRawStable(vec3 pos, vec2 uv)
{
  ivec2 texSize = HEAP_PAIR_UTEX_SIZE_2D(TERRAIN_MATERIAL_MAP);
  vec2  texel   = vec2(1.0, 1.0) / vec2(texSize);

  // Seeded on all three axes, not just XZ.  The material map is 2D, so a
  // near-vertical face covers almost no XZ: seeded on XZ alone, every height in
  // a column would hash to the same seed, take the same jitter and therefore
  // the same sample, and a variant boundary that should dither across the face
  // would smear into a horizontal band following the contour.  Folding pos.y in
  // decorrelates the column so the boundary breaks up vertically as well.
  uint32_t shapeSeed = xxhash32(uvec3(floatBitsToUint(pos.x), floatBitsToUint(pos.z), floatBitsToUint(pos.y) ^ 0x9e3779b9u));
  float axisA = mix(0.75f, 1.25f, rand(shapeSeed));
  float axisB = mix(0.75f, 1.25f, rand(shapeSeed));
  float rot   = rand(shapeSeed) * (2.0f * M_PI);

  uint32_t sampleSeed = xxhash32(uvec3(floatBitsToUint(pos.x), floatBitsToUint(pos.z), floatBitsToUint(pos.y) ^ 0x2468ace1u));
  float u1 = rand(sampleSeed);
  float u2 = rand(sampleSeed);
  float r  = sqrt(u1);
  float t  = 2.0f * M_PI * u2;
  vec2  d  = r * vec2(cos(t), sin(t));

  vec2  a      = d * vec2(axisA, axisB);
  float c      = cos(rot);
  float s      = sin(rot);
  vec2  jitter = vec2(a.x * c - a.y * s, a.x * s + a.y * c);
  jitter       = clamp(jitter, vec2(-1.5, -1.5), vec2(1.5, 1.5)) * texel;
  return HEAP_PAIR_UTEX_SAMPLE_2D(TERRAIN_MATERIAL_MAP, uv + jitter).r;
}


// Triangle position fetch is a Shader Model 6.10 intrinsic; the public SDK
// build and devices without Shader Model 6.10 read the vertex buffers instead.
#if FOREST_HAS_SM_6_10 && !defined(FOREST_NO_TRIFETCH)
#define USE_TRIFETCH
#endif


#ifdef FOREST_CLOSEST_HIT

// Two distinct paths: regular (non-cluster) hits look up an
// InstanceMetadata entry by InstanceID(); cluster hits have no such entry and
// instead carry the geometry index in the cluster ID, with material lookup
// deferred to per-triangle indices.
InstanceMetadata getHitMetadata()
{
  InstanceMetadata iInfo;

  uint32_t clusterID = forestClusterID();
  if(clusterID == CLUSTER_ID_INVALID)
  {
    Scene scene = SHIO_FIELD_LOAD(SceneBuffer, pc.scene);

    uint32_t geometryID = InstanceID();
    iInfo               = SHIO_LOAD(InstanceMetadataBuffer, scene.instances, geometryID);
  }
  else
  {
    iInfo.geometryIndex = clusterID;
    // Sentinel: merged cluster meshes always provide per-triangle materials,
    // so the per-instance material index is unused; ~0u marks it unused. If
    // the per-triangle lookup fails, the closest hit copies it and
    // loadSceneMaterialSafe falls back to material 0.
    iInfo.materialIndex = ~0u;
  }

  return iInfo;
}

// Return hit position and normal in world space
HitState getHitState(int32_t meshID, vec3 barycentrics, uint32_t instanceID, bool needPreviousPosition)
{

  Scene scene = SHIO_FIELD_LOAD(SceneBuffer, pc.scene);

  Geometry geometry = SHIO_LOAD(GeometryBuffer, scene.geometries, meshID);

  HitState hit;
  hit.texGrad = float16_t(0.0);
  if(geometry.perTriangleMaterialIndex != 0)
  {
    hit.materialIndex = SHIO_LOAD(U32Buffer, geometry.perTriangleMaterialIndex, PrimitiveIndex());
  }
  else
  {
    hit.materialIndex = ~0u;
  }


  uvec3 triangleIndex;
  uvec3 attributeTriangleIndex;

  vec3 pos0, pos1, pos2;
  vec3 nrm0, nrm1, nrm2;
  vec2 texCoord0, texCoord1, texCoord2;

#ifdef USE_TRIFETCH
  BuiltInTrianglePositions trianglePositions = TriangleObjectPositions();
  pos0 = trianglePositions.p0;
  pos1 = trianglePositions.p1;
  pos2 = trianglePositions.p2;
#endif

  // Plant (OMM proxy) hit; taken before lookUpOmmSparseData replaces hit.materialIndex.
  const bool plantHit = isPlantMaterialIndex(int32_t(hit.materialIndex));

  // With position fetch, OMM-only geometry keeps no triangle indices
  // (freeBakingResiduals), so they are read only where something consumes them.
#ifdef USE_TRIFETCH
  const bool loadTriangleIndices = !plantHit;
#else
  const bool loadTriangleIndices = true;
#endif
  if(loadTriangleIndices)
  {
    if(forestClusterID() != CLUSTER_ID_INVALID)
    {
      for(uint32_t i = 0; i < 3; i++)
        triangleIndex[i] = addrLoadU8(geometry.triangles, PrimitiveIndex() * 3 + i);
    }
    else
    {
      for(uint32_t i = 0; i < 3; i++)
        triangleIndex[i] = SHIO_LOAD(U32Buffer, geometry.triangles, PrimitiveIndex() * 3 + i);
    }
  }

#ifndef USE_TRIFETCH
  {
    VertexPosition v0 = SHIO_LOAD(VertexPositionBuffer, geometry.positions, triangleIndex.x);
    VertexPosition v1 = SHIO_LOAD(VertexPositionBuffer, geometry.positions, triangleIndex.y);
    VertexPosition v2 = SHIO_LOAD(VertexPositionBuffer, geometry.positions, triangleIndex.z);

    pos0 = v0.position.xyz;
    pos1 = v1.position.xyz;
    pos2 = v2.position.xyz;
  }
#endif

  if(plantHit)
  {
    texCoord0 = vec2(0, 0);
    texCoord1 = vec2(1, 0);
    texCoord2 = vec2(0, 1);
  }
  else
  {
    attributeTriangleIndex = triangleIndex;

    VertexTexcoordNormal v0 =
        SHIO_LOAD(VertexTexcoordNormalBuffer, geometry.texcoordNormals, attributeTriangleIndex.x);
    VertexTexcoordNormal v1 =
        SHIO_LOAD(VertexTexcoordNormalBuffer, geometry.texcoordNormals, attributeTriangleIndex.y);
    VertexTexcoordNormal v2 =
        SHIO_LOAD(VertexTexcoordNormalBuffer, geometry.texcoordNormals, attributeTriangleIndex.z);

    nrm0 = decompress_unit_vec(v0.octantNormal);
    nrm1 = decompress_unit_vec(v1.octantNormal);
    nrm2 = decompress_unit_vec(v2.octantNormal);

    texCoord0 = unpackHalf2x16(v0.texCoords);
    texCoord1 = unpackHalf2x16(v1.texCoords);
    texCoord2 = unpackHalf2x16(v2.texCoords);
  }


  const vec3 position = pos0 * barycentrics.x + pos1 * barycentrics.y + pos2 * barycentrics.z;
  hit.pos             = matrixMultiplyFma(mat4x3FromObjectToWorld(), vec4(position, 1.0));

  hit.hitT = RayTCurrent();

  // World-space triangle edges and the matching UV deltas.  Shared by the ray
  // differentials below and by the UV-aligned tangent frame further down, so
  // they are computed once rather than twice.
  const vec3 we1  = mul((float3x3)ObjectToWorld3x4(), pos1 - pos0);
  const vec3 we2  = mul((float3x3)ObjectToWorld3x4(), pos2 - pos0);
  const vec2 duv1 = texCoord1 - texCoord0;
  const vec2 duv2 = texCoord2 - texCoord0;
  // Kept signed: the magnitude is the UV-space area the differentials want,
  // the sign says whether the UV shell is mirrored (see the tangent frame).
  const float uvDet = duv1.x * duv2.y - duv2.x * duv1.y;

  const float textureWorldFootprint = textureWorldFootprintAtHit(hit.hitT, needPreviousPosition);

  if(needPreviousPosition)
  {
    hit.worldspaceMotion =
        hit.pos
        - matrixMultiplyFma(
            SHIO_LOAD(PerInstanceIndexMetadataBuffer, scene.perInstanceIndexMetadata, instanceID).previousTransform,
            vec4(position, 1.f));
  }

  // Compute geometric normal from triangle edges
  vec3       edge1     = pos1 - pos0;
  vec3       edge2     = pos2 - pos0;
  const vec3 geoNormal = normalize(cross(edge1, edge2));

  // Transform geometric normal to world space
  // Normals need transpose-inverse: transform by worldToObject transposed (row-vector multiplication)
  vec3 worldGeoNormal = normalize(mul(geoNormal, (float3x3)WorldToObject3x4()));

  // Handle backside - flip normal to face the ray
  bool backside = (dot(worldGeoNormal, WorldRayDirection()) > 0.f);
  if(backside)
  {
    worldGeoNormal = -worldGeoNormal;
  }

  vec3 worldTangent;
  vec3 worldNormal;  // shading normal

  if(plantHit)
  {
    // OMM shading normals are stored against the proxy triangle's edge frame
    // (see ommlod_fillOmmBakeTargets), so hand over the raw triangle plus the
    // normal matrix. lookUpOmmSparseData rebuilds the frame and applies the
    // backside rule the bake used; the UV tangent below then replaces the
    // tangent it writes.
    lookUpOmmSparseData(scene, barycentrics, WorldRayDirection(), hit, worldNormal, worldTangent, worldGeoNormal,
                        backside, geoNormal, edge1, mat3FromMat4x3(mat4x3FromWorldToObject()), textureWorldFootprint);
  }
  else
  {
    // Analytical ray differentials for texture LOD selection. Compute a
    // pixel-sized footprint at the hit point, then convert from world space to
    // UV space using the triangle's area ratio.
    float wArea  = length(cross(we1, we2));
    float uvArea = abs(uvDet);
    // textureWorldFootprint is the pixel cone's cross-section PERPENDICULAR to
    // the ray. What the texture actually has to cover is its projection onto
    // the surface, which is larger by 1/cos(incidence). Without this term the
    // LOD is picked as if every surface were face-on, so grazing geometry --
    // which is most of a leaf canopy -- samples several mips too sharp and
    // aliases. Clamped rather than exact: the gradient handed to the sampler
    // below is isotropic, so widening it blurs BOTH axes, and an uncapped
    // 1/cos would smear a near-edge-on card into mush along its sharp axis.
    // 4x (about two mip levels) is the conservative end of that trade; raise
    // kMinIncidenceCos's reciprocal if grazing foliage still shimmers.
    const float kMinIncidenceCos = 0.25f;
    float       incidenceCos     = max(abs(dot(worldGeoNormal, WorldRayDirection())), kMinIncidenceCos);
    float       uvGrad           = textureWorldFootprint / incidenceCos * sqrt(max(uvArea, 1e-20) / max(wArea, 1e-20));

    hit.texGrad = float16_t(uvGrad);

    // Fallback tangent from the (possibly flipped) geometric normal alone; the
    // UV-derived tangent below replaces it whenever the triangle has a usable
    // UV parameterization.
    vec3 worldBitangent;
    localOrthonormalBasis(worldGeoNormal, worldTangent, worldBitangent);

    vec3 normal = normalize(nrm0 * barycentrics.x + nrm1 * barycentrics.y + nrm2 * barycentrics.z);
    worldNormal = mul(normal, (float3x3)WorldToObject3x4());
    worldNormal = normalize(worldNormal);

    hit.texCoord = vec2(texCoord0 * barycentrics.x + texCoord1 * barycentrics.y + texCoord2 * barycentrics.z);
    hit.ao       = float16_t(1.f);
  }

  if(dot(worldNormal, worldGeoNormal) < 0.f)
  {
    worldNormal = -worldNormal;
  }

  hit.surfaceFlags = uint16_t(0);

  // Re-derive the tangent from the UV parameterization: a tangent built from
  // the normal alone is unrelated to how the normal map is laid out (over the
  // bark, about a third of the triangles read the map inverted). Every input is
  // already resident for the ray differentials, so this costs no memory.
  // Placed after lookUpOmmSparseData on purpose: the OMM decode rebuilds the
  // bake frame internally and must not see this tangent. Plant (OMM) hits pass
  // through here too: their placeholder UVs give uvDet = 1, so their tangent
  // becomes the world-space proxy edge p1 - p0.
  if(abs(uvDet) > 1e-20f)
  {
    // d(position)/du, up to the 1/uvDet scale that normalize() discards. Only
    // the sign of uvDet survives it, and that sign is the u-direction flip on a
    // mirrored shell, so it has to be applied explicitly.
    vec3 uvTangent = we1 * duv2.y - we2 * duv1.y;
    if(dot(uvTangent, uvTangent) > 1e-20f)
    {
      worldTangent = normalize(uvTangent) * (uvDet < 0.f ? -1.f : 1.f);
      // A mirrored shell's bitangent is -cross(N,T) rather than +cross(N,T).
      // computeBasis() downstream only ever yields a right-handed frame, so the
      // sign has to ride along on the hit and flip B there.
      if(uvDet < 0.f)
        hit.surfaceFlags |= uint16_t(HIT_FLAG_MIRRORED_UV);
    }
  }

  // Shadow-corrected position for terminator mitigation: shading normals that
  // differ from the geometric normal produce harsh shadow lines along triangle
  // edges.
  //
  // Meshes with per-vertex normals compute the pointOffset position from
  // "Hacking the Shadow Terminator" (Johannes Hanika: the hit point projected
  // onto the planes of the vertex normals, blended barycentrically), but the
  // raygen does not use it: only terrain shadow rays start from the offset
  // (computeDirectLighting).
  //
  // Gated on the same predicate that decided whether per-vertex normals were
  // fetched above: the plant branch leaves nrm0/nrm1/nrm2 uninitialized, and
  // pointOffset consumes them.
  if(!plantHit)
  {
    // Regular mesh: use pointOffset with per-vertex normals
    vec3 shadowPos   = pointOffset(position, pos0, pos1, pos2, nrm0, nrm1, nrm2, barycentrics);
    hit.shadowOffset = f16vec3(matrixMultiplyFma(mat4x3FromObjectToWorld(), vec4(shadowPos, 1.0)) - hit.pos);
  }
  else
  {
    // OMM sparse geometry has no per-vertex normals to derive a pointOffset
    // from; the shadow ray leaves from the hit position itself.
    hit.shadowOffset = f16vec3(0.0, 0.0, 0.0);
  }

  hit.geonrm = f16vec3(worldGeoNormal);
  hit.nrm    = f16vec3(worldNormal);
  hit.tan    = f16vec3(worldTangent);
  return hit;
}
#endif

static const float TERRAIN_MACRO_LUMINANCE_MIN      = 0.70;
static const float TERRAIN_MACRO_LUMINANCE_MAX      = 1.30;
static const float TERRAIN_MACRO_LUMINANCE_STRENGTH = 0.55;
static const float TERRAIN_MACRO_CHROMA_STRENGTH    = 0.45;
// Far-field values.  The tiled detail materials carry most of their contrast
// below a few pixels, so under minification they average to a flat wash and
// the macro map is the only thing still holding variation -- a cliff reads as
// one dull expanse from a distance while its closeup has plenty of relief.
// The near-field commitment is right up close and backwards far away, so it
// ramps with terrainLod.
static const float TERRAIN_MACRO_LUMINANCE_STRENGTH_FAR = 0.85;
static const float TERRAIN_MACRO_CHROMA_STRENGTH_FAR    = 0.70;
static const float TERRAIN_MACRO_FAR_LOD_MIN            = 0.35;
static const float TERRAIN_MACRO_FAR_LOD_MAX            = 1.20;

// Average luminance of the terrain albedo map (its coarsest mip). A per-frame
// constant; callers that need it more than once per hit should fetch it once
// and pass it to terrainMacroRelativeLuminance below.
float terrainMacroAlbedoAverageLuminance()
{
  int  lastMip    = max(HEAP_PAIR_TEX_LEVELS_2D(TERRAIN_ALBEDO_MAP) - 1, 0);
  vec3 averageLin = HEAP_PAIR_TEX_SAMPLE_LOD_2D(TERRAIN_ALBEDO_MAP, vec2(0.5, 0.5), float(lastMip)).rgb;
  return max(luminance(averageLin), 1e-3);
}

float terrainMacroRelativeLuminance(vec3 macroLin, float averageLum)
{
  // Normalize macro luminance against the map's coarsest mip.
  float relativeLum = luminance(macroLin) / averageLum;
  return clamp(relativeLum, TERRAIN_MACRO_LUMINANCE_MIN, TERRAIN_MACRO_LUMINANCE_MAX);
}

vec3 mixTerrainAlbedo(vec3 macroLin, vec3 baseLin, float chromaStrength, float relativeLum, float luminanceStrength)
{
  float macroLum  = max(luminance(macroLin), 1e-3);
  vec3  macroTint = macroLin / macroLum;
  vec3  tinted    = baseLin * mix(vec3(1.0, 1.0, 1.0), macroTint, chromaStrength);

  // Keep the tiled detail material dominant.
  tinted *= mix(1.0, relativeLum, luminanceStrength);
  return clamp(tinted, 0.0, 1.0);  // linear RGB
}

vec3 reduceTerrainVegetationGreen(vec3 color, float strength)
{
  // Reduce excess green while preserving luminance.
  float greenExcess = max(color.g - max(color.r, color.b), 0.0);
  vec3  adjusted    = color;
  adjusted.g -= greenExcess * strength;
  adjusted.r += greenExcess * strength * 0.25;

  float sourceLum   = max(luminance(color), 1e-4);
  float adjustedLum = max(luminance(adjusted), 1e-4);
  return clamp(adjusted * (sourceLum / adjustedLum), 0.0, 1.0);
}

// Hash-driven value noise.  Self-contained on purpose: the bedding field runs
// BEFORE the terrain material is loaded, so no material texture is in hand yet.
float terrainHash01(uint32_t h)
{
  return float(h & 0x00FFFFFFu) * (1.0 / float(0x01000000u));
}

// Value noise, also returning its analytic gradient in `grad`.  The gradient
// costs no extra hashes -- it is the derivative of the same smoothstep
// interpolant -- which is what makes a normal perturbation affordable here.
float terrainValueNoiseD(vec2 p, out vec2 grad)
{
  vec2  i  = floor(p);
  vec2  f  = p - i;
  vec2  w  = f * f * (3.0 - 2.0 * f);
  vec2  dw = 6.0 * f * (1.0 - f);
  uvec2 c  = uvec2(ivec2(i) + 65536);
  float a  = terrainHash01(xxhash32(uvec3(c.x, c.y, 0x27d4eb2fu)));
  float b  = terrainHash01(xxhash32(uvec3(c.x + 1u, c.y, 0x27d4eb2fu)));
  float d  = terrainHash01(xxhash32(uvec3(c.x, c.y + 1u, 0x27d4eb2fu)));
  float e  = terrainHash01(xxhash32(uvec3(c.x + 1u, c.y + 1u, 0x27d4eb2fu)));

  float k1 = b - a;
  float k2 = d - a;
  float k3 = a - b - d + e;
  grad     = vec2((k1 + k3 * w.y) * dw.x, (k2 + k3 * w.x) * dw.y);
  return a + k1 * w.x + k2 * w.y + k3 * w.x * w.y;
}

float terrainValueNoise(vec2 p)
{
  vec2 unused;
  return terrainValueNoiseD(p, unused);
}

// Weight for one octave, dropped as its wavelength approaches the pixel
// footprint.  Without this the fine octaves keep being evaluated on distant
// hillsides where they are sub-pixel, and shimmer instead of reading as detail.
float terrainBandFade(float wavelength, float pixelWorld)
{
  // Nyquist is 2 px; fading between 2 and 5 keeps an octave until it genuinely
  // cannot be resolved.  A wider window drops the fine band long before that.
  return smoothstep(2.0, 5.0, wavelength / max(pixelWorld, 1e-4));
}

// Break-up of the ground surface, in world space and from blade/clod scale up,
// so it survives the distance at which the tiled albedo has already filtered to
// its mean.  Signed, roughly [-0.5, 0.5].
//
// One field serves both ground cover and bare soil; only the response differs
// (see TERRAIN_SOIL_*).  That is not just a saving -- it is what lets the two
// blend along a slope instead of meeting at a seam.
//
// `grad` comes back as the field's derivative with respect to WORLD XZ, in
// units of field per meter.  The caller tilts the shading normal with it, so
// the break-up is lit rather than painted.
float terrainGroundClumpD(vec3 pos, float pixelWorld, out vec2 grad)
{
  const float wl[5] = {TERRAIN_VEG_CLUMP_WL0, TERRAIN_VEG_CLUMP_WL1, TERRAIN_VEG_CLUMP_WL2, TERRAIN_VEG_CLUMP_WL3, TERRAIN_VEG_CLUMP_WL4};
  const float amp[5] = {TERRAIN_VEG_CLUMP_A0, TERRAIN_VEG_CLUMP_A1, TERRAIN_VEG_CLUMP_A2, TERRAIN_VEG_CLUMP_A3, TERRAIN_VEG_CLUMP_A4};
  const float off[5] = {5.1, 19.7, 61.3, 113.9, 191.7};
  // Every octave shares one square lattice, and that is visible: the cells line
  // up across scales and the result reads as evenly-sized blobs on a grid --
  // the giveaway that it is noise.  Rotating each octave by an unrelated angle
  // decorrelates them, at the cost of one 2x2 per octave.
  const float rot[5] = {0.0, 0.91, 1.87, 2.64, 3.57};

  float sum    = 0.0;
  float energy = 0.0;
  grad         = vec2(0.0, 0.0);
  for(int i = 0; i < 5; ++i)
  {
    float invWl = 1.0 / wl[i];
    float w     = amp[i] * terrainBandFade(wl[i], pixelWorld);
    // A faded octave adds nothing to the sum, the gradient or the energy.
    if(w <= 0.0)
      continue;
    float cs    = cos(rot[i]);
    float sn    = sin(rot[i]);
    mat2  rotM  = mat2Cols(vec2(cs, sn), vec2(-sn, cs));
    vec2  g;
    sum += (terrainValueNoiseD(mulMV(rotM, pos.xz) * invWl + off[i], g) - 0.5) * w;
    // Chain rule twice over: the noise is sampled in units of wavelengths, so
    // its derivative scales back into meters, and it is sampled in a rotated
    // frame, so the gradient rotates back too (g * rotM is transpose(rotM) * g).
    grad += mulVM(g, rotM) * (w * invWl);
    // Combine in quadrature, not by summing amplitudes.  These octaves are
    // independent, so their contributions add as energy; dividing by the plain
    // sum understates the result by ~2x and lets whichever octaves survive the
    // fade -- always the coarsest -- dominate what is left.
    energy += w * w;
  }
  float invTotal = inversesqrt(max(energy, 1e-6));
  grad *= invTotal;
  return sum * invTotal;
}

// How one terrain type expresses the shared break-up field: `value` is the
// albedo swing, `relief` the normal tilt, and `tint`/`tintAmount` the color the
// raised side picks up.  See the TERRAIN_*_CLUMP_* block for why each surface is
// weighted the way it is.
void terrainBreakupResponse(uint32_t terrainType, float cover, out float value, out float relief, out vec3 tint, out float tintAmount)
{
  if(terrainType >= TERRAIN_TYPE_LOW_VEGETATION && terrainType <= TERRAIN_TYPE_HIGH_VEGETATION)
  {
    value      = TERRAIN_VEG_CLUMP_VALUE;
    relief     = TERRAIN_VEG_CLUMP_RELIEF;
    tint       = vec3(1.10, 1.02, 0.82);
    tintAmount = TERRAIN_VEG_CLUMP_DRY;
  }
  else if(terrainType == TERRAIN_TYPE_GROUND)
  {
    // Ground straddles the two: `cover` is how green the macro map says it is,
    // so a bank passes from soil response to cover response without a seam.
    value      = mix(TERRAIN_SOIL_CLUMP_VALUE, TERRAIN_VEG_CLUMP_VALUE, cover);
    relief     = mix(TERRAIN_SOIL_CLUMP_RELIEF, TERRAIN_VEG_CLUMP_RELIEF, cover);
    tint       = mix(vec3(1.07, 1.00, 0.90), vec3(1.10, 1.02, 0.82), cover);
    tintAmount = mix(TERRAIN_SOIL_DUST, TERRAIN_VEG_CLUMP_DRY, cover);
  }
  else if(terrainType == TERRAIN_TYPE_ROAD)
  {
    value      = TERRAIN_ROAD_CLUMP_VALUE;
    relief     = TERRAIN_ROAD_CLUMP_RELIEF;
    tint       = vec3(1.06, 1.01, 0.94);
    tintAmount = TERRAIN_ROAD_DUST;
  }
  else if(terrainType == TERRAIN_TYPE_SHORE)
  {
    value      = TERRAIN_SHORE_CLUMP_VALUE;
    relief     = TERRAIN_SHORE_CLUMP_RELIEF;
    tint       = vec3(1.05, 1.02, 0.97);
    tintAmount = TERRAIN_SHORE_DUST;
  }
  else if(terrainType == TERRAIN_TYPE_SNOW)
  {
    value      = TERRAIN_SNOW_CLUMP_VALUE;
    relief     = TERRAIN_SNOW_CLUMP_RELIEF;
    tint       = vec3(1.0, 1.0, 1.0);
    tintAmount = TERRAIN_SNOW_DUST;
  }
  else  // rock
  {
    value      = TERRAIN_ROCK_CLUMP_VALUE;
    relief     = TERRAIN_ROCK_CLUMP_RELIEF;
    tint       = vec3(1.04, 1.01, 0.97);
    tintAmount = TERRAIN_ROCK_DUST;
  }
}

// True where the bedded sequence exposes the SECOND rock (the "strata" variant)
// rather than the host rock.  Returning a choice instead of a darkening is the
// whole point: real strata differ in albedo, roughness, normal and relief
// together, and one texture darkened just reads as a painted line.
//
// Three things keep it off a ruler:
//   - a broad fold field warps the bed coordinate, so beds arch and sag,
//   - every slot draws its own thickness and its own identity from a hash of
//     the slot index, so the sequence is irregular and never repeats,
//   - a lateral field thins each bed along strike, so beds pinch out and break
//     instead of banding a whole cliff at one altitude.
bool terrainRockIsBed(vec3 pos, out float shade)
{
  vec3  bedNormal = normalize(vec3(TERRAIN_ROCK_BED_DIP_X, 1.0, TERRAIN_ROCK_BED_DIP_Z));
  float along     = dot(pos, bedNormal);
  // Fold, then break the contact up across four finer scales (wander, fray,
  // grain, chip).  All of these are functions of XZ only: on a face that makes
  // the contact line wander up and down as you track along it, which is exactly
  // the ragged edge wanted -- a 3D field would instead eat holes through the bed.
  along += (terrainValueNoise(pos.xz * TERRAIN_ROCK_BED_FOLD_SCALE) - 0.5) * TERRAIN_ROCK_BED_FOLD_AMP;
  along += (terrainValueNoise(pos.xz * TERRAIN_ROCK_BED_WANDER_SCALE + 11.3) - 0.5) * TERRAIN_ROCK_BED_WANDER_AMP;
  along += (terrainValueNoise(pos.xz * TERRAIN_ROCK_BED_FRAY_SCALE + 37.9) - 0.5) * TERRAIN_ROCK_BED_FRAY_AMP;
  along += (terrainValueNoise(pos.xz * TERRAIN_ROCK_BED_GRAIN_SCALE + 71.1) - 0.5) * TERRAIN_ROCK_BED_GRAIN_AMP;
  along += (terrainValueNoise(pos.xz * TERRAIN_ROCK_BED_CHIP_SCALE + 143.7) - 0.5) * TERRAIN_ROCK_BED_CHIP_AMP;

  float u    = along / TERRAIN_ROCK_BED_THICKNESS;
  float slot = floor(u);

  shade = 0.0;

  uint32_t h = xxhash32(uvec3(floatBitsToUint(slot), 0x9e3779b9u, 0x85ebca6bu));
  if(terrainHash01(h) >= TERRAIN_ROCK_BED_SHARE)
    return false;  // this slot is host rock

  float thick  = mix(0.30, 1.00, terrainHash01(xxhash32(uvec3(h, 0xc2b2ae35u, 0u))));
  float strike = terrainValueNoise(pos.xz * TERRAIN_ROCK_BED_PINCH_SCALE + vec2(slot * 7.31, slot * 3.17));
  thick *= smoothstep(0.38, 0.80, strike);
  float f = (u - slot) / max(thick, 1e-4);
  if(f >= 1.0)
    return false;

  // A weathered bed does not read as one flat dark band: it undercuts at its
  // base and leaves a lit ledge at its top, so what the eye picks up is a
  // dark/light PAIR per bed.  Signed, +1 at the base and -1 at the top.
  //
  // The envelope still goes to zero at both contacts, which is what keeps the
  // material swap invisible -- the two rocks sit close in value, so the seam
  // has to land where the shading difference vanishes or it reads as drawn on.
  float envelope = smoothstep(0.0, TERRAIN_ROCK_BED_SHOULDER, f) * (1.0 - smoothstep(1.0 - TERRAIN_ROCK_BED_SHOULDER, 1.0, f));
  shade = envelope * (1.0 - 2.0 * smoothstep(0.25, 0.75, f));
  return true;
}

// Coarse, world-space tap of a material's height map, used to vary rock color at
// cliff scale.  The tiled material repeats every few meters, so nothing in it can
// differ across a face a hundred meters tall -- which is why a cliff minifies to one
// flat wash however much detail its closeup has.  The aerial macro map cannot help
// either: it is indexed by world XZ and has no data for a vertical face.
//
// Sampled triplanar at the SAME scale as the rock macro displacement, so the light
// and dark areas land on the forms the geometry actually has -- protruding buttresses
// read lighter, recesses darker -- instead of fighting them.
float terrainRockMacroField(vec3 worldPos, vec3 nrm, GltfTextureInfo tinfo)
{
  if(!isTexturePresent(tinfo))
    return 0.0;
  vec3  p = worldPos * TERRAIN_DISP_ROCK_MACRO_SCALE;
  vec3  w = terrainTriplanarWeights(normalize(nrm));
  float h = HEAP_PAIR_TEX_SAMPLE_LOD_2D(MAT_EVAL_TEXTURE(tinfo.index), p.zy, TERRAIN_TESS_DISP_SAMPLE_LOD).r * w.x
            + HEAP_PAIR_TEX_SAMPLE_LOD_2D(MAT_EVAL_TEXTURE(tinfo.index), p.xz, TERRAIN_TESS_DISP_SAMPLE_LOD).r * w.y
            + HEAP_PAIR_TEX_SAMPLE_LOD_2D(MAT_EVAL_TEXTURE(tinfo.index), p.xy, TERRAIN_TESS_DISP_SAMPLE_LOD).r * w.z;
  return h - 0.5f;  // -0.5 .. 0.5
}

float terrainMaterialDetailScale(vec3 smoothNormal, float relativeLum)
{
  float slope      = 1.0 - clamp(abs(normalize(smoothNormal).y), 0.0, 1.0);
  float slopeScale = mix(0.58, 0.90, smoothstep(0.08, 0.70, slope));
  float macroScale = mix(0.90, 1.05, smoothstep(TERRAIN_MACRO_LUMINANCE_MIN, TERRAIN_MACRO_LUMINANCE_MAX, relativeLum));
  return slopeScale * macroScale;
}

bool materialHasDiffuseTexture(in GltfShadeMaterial material)
{
  bool hasTexture = isTexturePresent(material.pbrBaseColorTexture);
#ifndef USE_SIMPLE_GLTF_MATERIAL
  hasTexture = hasTexture || isTexturePresent(material.pbrDiffuseTexture);
#endif
  return hasTexture;
}

vec3 diffuseLinearToSrgb(vec3 linearRgb)
{
  vec3 lo = 12.92 * linearRgb;
  vec3 hi = 1.055 * pow(max(linearRgb, vec3(0.0, 0.0, 0.0)), vec3(1.0 / 2.4, 1.0 / 2.4, 1.0 / 2.4)) - 0.055;
  return mix(lo, hi, step(vec3(0.0031308, 0.0031308, 0.0031308), linearRgb));
}

void applyDiffuseTextureColorTransform(in GltfShadeMaterial material, inout PbrMaterial evalMat)
{
  if(!materialHasDiffuseTexture(material))
    return;

  vec3 baseColor = vec3(evalMat.baseColor);

  uint32_t srgbTransform = diffuseSrgbTransformFromFlags(pc.lightingFlags);
  if(srgbTransform == DIFFUSE_SRGB_TRANSFORM_FORWARD)
    baseColor = diffuseLinearToSrgb(baseColor);
  else if(srgbTransform == DIFFUSE_SRGB_TRANSFORM_INVERSE)
    baseColor = toLinear(baseColor);

  if(multiplyDiffuseTexturesByPiFromFlags(pc.lightingFlags))
    baseColor = clamp(baseColor * M_PI, vec3(0.0, 0.0, 0.0), vec3(1.0, 1.0, 1.0));

  evalMat.baseColor = f16vec3(baseColor);
}

INLINE GltfShadeMaterial loadSceneMaterialSafe(Scene scene, uint32_t materialIndex)
{
  if(scene.materialCount == 0u || scene.materials == 0)
    return defaultGltfMaterial();

  return SHIO_LOAD(MaterialBuffer, scene.materials, safeSceneMaterialIndex(scene, materialIndex));
}

INLINE uint32_t loadSceneMaterialFlagsSafe(Scene scene, uint32_t materialIndex)
{
  if(scene.materialCount == 0u || scene.materialMetadata == 0)
    return 0u;

  uint32_t materialMetadata = SHIO_LOAD(U32Buffer, scene.materialMetadata, safeSceneMaterialIndex(scene, materialIndex));
  return materialMetadataFlags(materialMetadata);
}


// ---------------------------------------------------------------------------
// Spell-projectile orb shading
// ---------------------------------------------------------------------------
// The spell spheres are emissive geometry with a single flat radiance, which on
// screen reads as a featureless white ball. Everything below only changes what
// the primary ray SEES on that sphere; NEE keeps sampling it as a uniform area
// light, so the illumination it casts on the forest is untouched.

// 3D value noise built on the same xxhash32 the terrain fields use.
float orbValueNoise3(vec3 p)
{
  vec3  i = floor(p);
  vec3  f = p - i;
  vec3  w = f * f * (3.0 - 2.0 * f);
  uvec3 c = uvec3(ivec3(i) + 65536);

  float n000 = terrainHash01(xxhash32(uvec3(c.x, c.y, c.z)));
  float n100 = terrainHash01(xxhash32(uvec3(c.x + 1u, c.y, c.z)));
  float n010 = terrainHash01(xxhash32(uvec3(c.x, c.y + 1u, c.z)));
  float n110 = terrainHash01(xxhash32(uvec3(c.x + 1u, c.y + 1u, c.z)));
  float n001 = terrainHash01(xxhash32(uvec3(c.x, c.y, c.z + 1u)));
  float n101 = terrainHash01(xxhash32(uvec3(c.x + 1u, c.y, c.z + 1u)));
  float n011 = terrainHash01(xxhash32(uvec3(c.x, c.y + 1u, c.z + 1u)));
  float n111 = terrainHash01(xxhash32(uvec3(c.x + 1u, c.y + 1u, c.z + 1u)));

  float x00 = mix(n000, n100, w.x);
  float x10 = mix(n010, n110, w.x);
  float x01 = mix(n001, n101, w.x);
  float x11 = mix(n011, n111, w.x);
  return mix(mix(x00, x10, w.y), mix(x01, x11, w.y), w.z);
}

// Three octaves is enough: the orb is a sub-meter sphere, so the finest band is
// already near the pixel footprint at any distance you can see it from.
float orbFbm3(vec3 p)
{
  float f = 0.5 * orbValueNoise3(p);
  f += 0.25 * orbValueNoise3(p * 2.03 + 17.1);
  f += 0.125 * orbValueNoise3(p * 4.01 + 43.7);
  return f * (1.0 / 0.875);
}

// The physical radiance of a spell sphere is intensity / surface area, which
// at the default 20000 intensity works out to roughly (76, 229, 381) -- every
// channel is about two orders of magnitude above the tone mapper's white
// point, so the orb clips to flat white and neither its blue hue nor any
// pattern painted on it can survive. What we draw is therefore decoupled from
// what the light emits, which is free to do: the rgen reads this emissive ONLY
// on the primary hit (bounce rays break out of the path loop the moment they
// hit an emissive light) and NEE samples the light straight from the light
// buffer. Nothing below changes the illumination the spell casts.
//
// `unitRadiance` is that radiance per unit of the normalized hue `lightColor`
// (about 450 at the defaults); it is used only to scale the orb's display
// brightness gently (fourth root), so raising Spell Intensity still makes the
// orb look hotter without pushing it back into full clipping.
static const float kOrbCeiling = 0.26;

vec3 spellOrbRadiance(vec3 lightColor, float unitRadiance, float fade, float hitT, vec3 hitPos, vec3 lightPos, vec3 rayDirection)
{
  vec3  n   = normalize(hitPos - lightPos);  // true sphere normal, not the camera-facing one
  float ndv = clamp(dot(n, -rayDirection), 0.0, 1.0);


  // Two fields scrolling against each other, so the surface churns instead of
  // sliding rigidly with the projectile. The time is wrapped: pc.timeMs grows
  // without bound, and once the noise coordinate is large enough float32 stops
  // resolving the +/-6.5 the normal contributes, which would quantize the
  // pattern into bands and eventually flatten it altogether.
  float t = mod(pc.timeMs * 0.001, 1024.0);
  // Rates are noise units per second against features ~1 unit wide: a point
  // sees ~16-18 features pass per second, a fast churn.
  float a    = orbFbm3(n * 3.5 + vec3(0.0, -t * 17.50, 0.0));
  float b    = orbFbm3(n * 6.5 + vec3(t * 11.25, t * 7.50, -t * 8.75));
  float turb = mix(a, b, 0.5);

  // Contrast stretch. Three octaves of interpolated value noise, averaged again
  // across two fields, land in a narrow band around 0.5 (roughly +/-0.07);
  // stretching it to 0..1 is what lets the lane (0.22-0.52) and vein
  // (0.50-0.78) ramps below fire.
  turb = clamp(0.5 + (turb - 0.5) * 5.0, 0.0, 1.0);

  float veins = smoothstep(0.50, 0.78, turb);

  // Level and saturation are two different problems here, and only the second
  // one is solvable without knowing the scene's exposure gain. The spell's
  // normalized hue is (0.2, 0.6, 1.0) -- every channel non-zero -- so once the
  // gain lifts even the SMALLEST channel past the white point the orb clips to
  // white whatever pattern is on it. Holding a pale blue would mean keeping the
  // body under ~0.17, which is too dim to see. Crushing the minor channels
  // instead gives a deep saturated blue that stays blue at any gain, exactly
  // like a pure primary does, and leaves the level free to be readable.
  vec3 hue = lightColor / max(max(lightColor.r, max(lightColor.g, lightColor.b)), 1e-3);
  hue      = pow(hue, vec3(2.9, 2.9, 2.9));

  float lum = exp2(mix(-6.5, -2.5, turb) + veins * 0.7);

  // Dark lanes, carved rather than dimmed. At the usual exposure the blue
  // channel is clipped across the whole body, so no amount of brightness
  // variation shows through it -- the churning has to be cut out to near-zero
  // to be visible. Black reads as black at any exposure, which is the same
  // reason the saturated hue above survives.
  float lanes = smoothstep(0.22, 0.52, turb);
  lum *= mix(1e-4, 1.0, lanes);

  // Limb darkening -- the orb falls off toward its silhouette rather than
  // ending on a hard bright edge, which is most of what sells it as a sphere.
  lum *= mix(0.08, 1.0, pow(ndv, 1.2));

  // A brighter middle: a narrow highlight of at most ~0.13, which the ceiling
  // below still bounds, so the center lifts without clipping to white.
  lum += 0.085 * pow(ndv, 12.0) * (0.5 + veins);

  lum *= 1.0 + 0.10 * sin(t * 4.0);

  // Fourth-root coupling to the emitted intensity, applied to the CEILING
  // rather than to lum: the clamp below takes the brightest parts back to the
  // ceiling, so only a coupled ceiling lets a higher Spell Intensity read
  // hotter; shrapnel and the impact flash are sparks and never come here.
  // 0.0022 puts the default projectile (unitRadiance about 450) just under 1x.
  float ceiling = kOrbCeiling * clamp(pow(max(unitRadiance, 1e-3) * 0.0022, 0.25), 0.6, 2.0);

  // Hard ceiling, applied last. Any white pixel on the orb is channel clipping:
  // blue is already clipped, so the orb turns white the moment GREEN crosses
  // too. The hue exponent above (2.9) holds green at ~0.23 of blue, which is
  // what leaves room for this ceiling.
  lum = min(lum, ceiling);

  // Distance flattening. A small, distant sphere covers one or two pixels, so
  // none of the structure above resolves and what reaches the screen is the
  // AVERAGE over the sphere, which sits far below the ceiling because the body
  // is mostly dim and a quarter of it is cut to black lanes. That average is
  // what reads as a dull blue dot. As the sphere shrinks toward pixel size,
  // lerp the whole thing up to the ceiling so it becomes a bright point
  // instead. The hit point is on the surface, so its distance from the center
  // IS the radius -- no extra parameter needed for it.
  float sphereRadius = length(hitPos - lightPos);
  float apparent     = sphereRadius / max(hitT, 1e-3);
  // Thresholds in half-angle: 2 px of half-angle is a ~4 px sphere, 10 px a
  // ~20 px one. A much wider window would start flattening spheres large
  // enough to show their structure.
  float pixelAngle = rtPixelAngle();
  float small      = 1.0 - smoothstep(2.0 * pixelAngle, 10.0 * pixelAngle, apparent);
  lum         = mix(lum, ceiling, small * 0.9);

  // Death fade, applied after the ceiling so it actually reaches zero.
  lum *= fade;

  return hue * lum;
}

// ---------------------------------------------------------------------------
// Surface water: damp ground and standing puddles
// ---------------------------------------------------------------------------
//
// Both regimes are driven by one scalar, the signed distance from the terrain
// surface up to the baked water reference height (bakeTerrainWaterField in
// src/terrain/terrain_water_bake.cpp):
//
//     d >  0          standing water, d meters deep
//    -0.5 < d <= 0    damp ground
//     d <= -0.5       dry
//
// Two regimes rather than one because on terrain this steep they are physically
// different things.  A slope sheds water: it gets dark and slick and streaks
// along the flow direction, but it holds no standing water.  Only local flats
// and hollows pond, and the bake gates on slope for exactly that reason.
//
// Standing water is a dielectric specular layer over a dark diffuse body, which
// is what water is: the bed shows through the diffuse term and the sky reflects
// off the specular one, independently.

// d below this is dry; above PUDDLE_WET_HI it is fully damp.
static const float PUDDLE_WET_LO = -0.50;
static const float PUDDLE_WET_HI = -0.02;
// Meters of depth over which standing water fades in at a pool edge.  The level
// is baked on a coarse texel grid and sampled bilinearly, so d is piecewise-linear with
// kinks on the texel lattice; the feather has to be wide enough to straddle them
// or those kinks show as straight-edged, axis-aligned blocks.
static const float PUDDLE_EDGE_FEATHER = 0.09;
// Depth at which the surface is water's: level, with water's roughness.  Far
// tighter than the coverage feather, which softens the rim's color, silhouette
// and mirror strength: blending the wet ground's roughness across nine
// centimeters turns every riffle and margin into a glossy sheet that throws the
// sun back as a broad white highlight.  TERRAIN_WATER_NORMAL_FEATHER follows it.
static const float PUDDLE_SURFACE_DEPTH = 0.015;
// Sub-texel shape, so a pool edge is not a smooth bilinear blob.  Amplitude is
// in meters of water level; the wavelengths are the puddle-outline scales.
static const float PUDDLE_DETAIL_AMPLITUDE = 0.030;
static const float PUDDLE_DETAIL_WL0       = 1.70;
static const float PUDDLE_DETAIL_WL1       = 0.55;
// Damp ground: albedo and roughness multipliers at full wetness, plus the
// grazing-only sheen that keeps a wet slope from reading as flat dark mud.
static const float PUDDLE_WET_DARKEN = 0.55;
static const float PUDDLE_WET_ROUGH  = 0.62;
static const float PUDDLE_WET_SHEEN  = 0.18;
// Roughness anisotropy along the downhill flow direction on damp slopes.  Wet
// rock and mud streak; an isotropic highlight on a slope reads as plastic.
static const float PUDDLE_WET_ANISO = 0.55;

// Water's slope distribution, from the Cox & Munk (1954) fit: the mean square
// slope of a water surface is 0.003 + 0.00512*U, for wind speed U in m/s.  The
// intercept matters most -- with no wind at all the surface still carries
// capillary and short gravity waves, so it is never a mirror in the strict
// sense.
//
// GGX alpha is exactly that spread.  With alpha^2 = 2*sigma_axis^2 and
// sigma_axis^2 = mss/2, alpha^2 IS the mean square slope, so the alpha handed to
// the BSDF is sqrt(mss) rather than anything fitted by eye.
//
// The meter-scale trains below are modeled explicitly as a normal, so strictly
// only the spectrum beneath them belongs here; applyTerrainWater subtracts the
// variance the ripple normal carries (keptSlopeVar) before taking alpha.
static const float PUDDLE_MSS_CALM   = 0.003;    // Cox-Munk intercept, dead calm
static const float PUDDLE_MSS_PER_MS = 0.00512;  // added mean square slope per m/s
// A rotor or a detonation drives the short waves far harder than its effect on
// the mean wind would suggest, so it contributes here in its own right.
static const float PUDDLE_MSS_DISTURB = 0.030;
// The unresolved remainder never reaches zero: below a millimeter of wavelength
// the surface always carries something, and a true zero is a mirror.  Kept
// small, though: as GGX alpha this is 0.003, a 0.2 degree spread, which still
// reflects a tree line crisply from across a pond.  Ten times this wanders the
// reflected ray by a degree and smears the far shore into fog.
static const float PUDDLE_MSS_FLOOR = 0.00001;

// Fetch.  Cox and Munk measured the open Pacific, where the wind has hundreds of
// kilometers to work on the water; their coefficients describe a fully developed
// sea.  A stream or a pond in a wooded valley has tens of meters of fetch and a
// canopy breaking the wind before it arrives, and cannot develop the same slope
// spectrum at the same wind speed.  The fit's shape -- linear in wind, additive
// in variance -- carries over; its magnitude does not.
//
// The one calibrated factor of the Cox-Munk gloss term.  Raise it for
// choppier water.
static const float PUDDLE_MSS_FETCH = 0.001;

// Pixels-per-wavelength window over which a ripple octave fades out.
//
// Eight is a floor, not a preference: the reflection is near-mirror, so a
// ripple resolved any finer beats against the pixel grid (regular chevrons
// across the far field at four pixels per wavelength).  Fading out earlier is
// equally wrong -- flatter water is a sharper mirror of a very high-contrast
// environment and pops harder in motion.
static const float PUDDLE_RIPPLE_PX_MIN = 8.0;
static const float PUDDLE_RIPPLE_PX_MAX = 20.0;

// Beer-Lambert extinction of the water column, per meter, per channel.
//
// Forest water, not distilled: tannins and silt take red first, then blue, so
// the residual cast is green rather than cyan.  A hand's depth still shows the
// bed, half a meter hides most of it.  Clear-water values a third of these let a
// sunlit sand bed read through a river as sheets of white.
//
// Whatever survives absorption is the bed, so the water carries the bed's
// texture rather than a flat color.  Darkening it with depth is also what gives
// the specular term room to be seen: a small wave over a sharp, stationary bed
// is invisible, because the eye locks onto the bed instead.
static const vec3 PUDDLE_EXTINCTION = vec3(1.9, 0.75, 1.05);

// Shortest cosine the slant path is allowed to see. A view along the surface has
// an unbounded path length; without this the water goes black at the horizon.
static const float PUDDLE_PATH_MIN_COS = 0.22;

// What the column itself scatters back once the bed is gone.  Small: this keeps
// genuinely deep water from going black, and is not what gives shallow water its
// color.
static const vec3 PUDDLE_SCATTER = vec3(0.012, 0.020, 0.015);

// What a rotor or a blast does to the surface, beyond raising rings.
//
// How much of the ambient ripple survives directly under a source.  Air driven
// onto water pushes the existing chop outward and leaves a smoother, darker
// disc, which is easier to see than a little extra ripple would be.
static const float PUDDLE_DISTURB_CALM = 0.25;
// ...but only at the very center: the displaced water makes the ring around the
// calm rougher than the undisturbed surface.  Calming the whole disc gives a
// uniformly smooth ellipse with no edge and no interior, which reads as a decal.
static const float PUDDLE_DISTURB_CHOP = 2.4;
// How much faster the ripples run under a source, on top of being larger.  A
// rotor is the largest thing that happens to a pond and should dominate its
// motion; these are not ocean swells with their own momentum.
static const float PUDDLE_DISTURB_RATE = 3.0;
// ...and with the wind itself.  Wave speed is the most direct cue for how hard
// it is blowing: chop in strong wind travels visibly faster, not merely further.
// windFactor saturates with speed, so this adds nothing on a calm day.  Held to
// a few times the gravity speed: past that the surface beats several times a
// second and, once the denoiser follows it, flickers.
static const float PUDDLE_WIND_RATE = 2.0;

// Window on the integrated disturbance, which the solver keeps in 0..1.
//
// The top sits ABOVE the field's peak on purpose.  A downwash spreads air over
// its whole footprint, so the divergence under it is a plateau rather than a
// peak; any window ending below that plateau saturates across all of it and
// everything keyed on the disturbance gets a hard circular edge.  Keeping the
// shoulder lets it arrive as a gradient.
//
// These track the solver: kStirRise, kStirFall and the diffusion weight in
// wind_update.comp.hlsl all move the range this has to span, and a window left
// behind makes the foam disappear rather than merely weaken.
static const float PUDDLE_DISTURB_STIR_LO = 0.15;
static const float PUDDLE_DISTURB_STIR_HI = 0.75;

// Foam.  Only the core of a wash aerates: a disturbed lake shows traveling
// rings, and foam only where something is genuinely beating it.
static const float PUDDLE_FOAM_START = 0.62;  // disturbance at which foam appears
// The band of the breakup noise the mask is torn across.  Centered a little above
// its mean, so rather more than half of the core is left open water.
static const float PUDDLE_FOAM_TEAR_LO = 0.95;
static const float PUDDLE_FOAM_TEAR_HI = 1.65;
// Coarsest foam octave, in meters.  Five octaves from here reach a few
// centimeters, subject to the footprint band-limit.
static const float PUDDLE_FOAM_BASE_WL = 2.60;
// Domain warp for the foam, in meters, and the scale it varies over.
static const float PUDDLE_FOAM_WARP      = 1.30;
static const float PUDDLE_FOAM_WARP_FREQ = 0.42;
// How far the foam is sheared along the flow, in meters, and the band over which
// that shear ramps up and back down.  A band rather than a ramp from the center:
// displacing by a distance that grows with radius is a dilation about one point,
// which makes that point a visible focus.
static const float PUDDLE_FOAM_SMEAR     = 9.0;
static const float PUDDLE_FOAM_SMEAR_IN  = 0.28;
static const float PUDDLE_FOAM_SMEAR_MID = 0.52;
static const float PUDDLE_FOAM_SMEAR_OUT = 0.95;
// Foam is aerated water, not snow.
static const vec3  PUDDLE_FOAM_COLOR = vec3(0.50, 0.53, 0.54);
static const float PUDDLE_FOAM_ROUGH = 0.55;  // foam is not a mirror
// How opaque the thickest foam may get.  Open water stays visible through even
// the heaviest spray.
static const float PUDDLE_FOAM_MAX = 0.34;
// How much the foam's own noise varies its opacity inside the mass.
static const float PUDDLE_FOAM_BODY_VAR = 0.55;
// Radius of the clear hole under the source, as a fraction of the reach, and how
// much foam survives inside it.
static const float PUDDLE_FOAM_HOLE       = 0.34;
static const float PUDDLE_FOAM_HOLE_FLOOR = 0.34;
// Concentric rings of spray: how many across the reach, how fast they travel
// outward, and how deeply they cut the foam between crests.
static const float PUDDLE_FOAM_RING_COUNT = 7.0;
static const float PUDDLE_FOAM_RING_RATE  = 1.30;
static const float PUDDLE_FOAM_RING_DEPTH = 0.75;

// Weight of the dielectric specular layer on open water. The BSDF applies the
// Fresnel term itself, so this is a layer weight, not a pre-multiplied one.
static const float PUDDLE_SPECULAR = 1.0;
// Water's normal-incidence reflectance, and the one the shared BSDF assumes.
// That BSDF has a single dielectric F0 for every material in the scene and it is
// 0.04 -- IOR 1.5, which is glass.  Water is 1.33, so its F0 is half that.  The
// two agree at grazing angles, so correcting by the ratio of the Schlick curves
// only changes the near field, where the error would turn dark water white.
static const float PUDDLE_F0      = 0.020;
static const float PUDDLE_BSDF_F0 = 0.040;

// Authored water -- the material map's rivers and lakes -- has no entry in the
// baked field, so its body reads as open water of this depth over a dark silt
// bed.
static const float PUDDLE_OPEN_WATER_DEPTH = 1.0;
static const vec3  PUDDLE_OPEN_WATER_BED   = vec3(0.09, 0.075, 0.06);

// Ripples.  The amplitude is a normal *tilt*, not a height: what a puddle needs
// is for the mirror to break up, and tilt is the quantity that does that.  Each
// train derives its own tilt by dividing this by its wavelength, so lengthening
// the trains without raising this flattens the surface.
static const float PUDDLE_RIPPLE_TILT = 0.185;
// Three fixed-wavelength trains, cross-faded by body size below.  Fixed, because
// the wavelength divides the noise coordinate: varying it spatially warps the
// field into rings rather than changing the apparent scale.  Ratios stay away
// from small whole numbers so the three do not beat into a pattern of their own.
static const float PUDDLE_RIPPLE_WL0 = 3.40;
static const float PUDDLE_RIPPLE_WL1 = 1.90;
static const float PUDDLE_RIPPLE_WL2 = 1.05;
// Each octave drifts at the phase speed of a gravity wave of its own wavelength,
// c = sqrt(g * lambda / 2pi), so the trains keep a believable relationship as the
// wavelengths are tuned.
//
// pc.timeMs is converted to seconds at the point of use.
static const float PUDDLE_RIPPLE_GRAVITY = 9.81;
// The gravity phase speed as is.  A rotor beating a pond runs faster, but that
// is PUDDLE_DISTURB_RATE's job where a source stands; everywhere else the
// trains settle under their own weight.
static const float PUDDLE_RIPPLE_SPEED_GAIN = 1.0;
// A rotation per octave.  None may be 0: terrainValueNoiseD is built on a square
// lattice, so an unrotated train lines its crests up with world X/Z and the
// surface reads as a regular grid.  Deliberately not simple fractions of each
// other, so the three lattices never come back into register.
static const float PUDDLE_RIPPLE_ROT0 = 0.37;
static const float PUDDLE_RIPPLE_ROT1 = 1.71;
static const float PUDDLE_RIPPLE_ROT2 = 2.62;
// Weight of the fine octave, relative to the coarse one.
//
// The single most important number here for temporal stability, and not obvious
// from a still.  Sub-meter normal detail on a near-mirror is what DLSS cannot
// hold together; the large trains cost almost nothing.  Lowering this weight
// buys more temporal stability than shrinking every ripple.  Raise it and the
// water will sparkle in stills and boil in motion.
static const float PUDDLE_RIPPLE_FINE_WEIGHT = 0.35;

// Shallow water does not have flatter waves, it has shorter ones.  Amplitude
// scales with depth because a swell needs room; slope does not, and two meters
// of ramp multiplying together would leave five centimeters of water with under
// one percent of its slope -- a flawless mirror with perfectly still reflections
// over a stream.  The floors are therefore high and the wavelength cross-fade
// does the work.
static const float PUDDLE_SHALLOW_SLOPE_FLOOR = 0.55;
// A puddle is not a small lake: wave length and height both scale with the size
// of the body.  Depth stands in for size -- the baked field has no notion of
// fetch -- which is crude but monotonic, since the shallow margins and isolated
// puddles are exactly the small bodies.
static const float PUDDLE_SIZE_DEPTH_LO = 0.03;
static const float PUDDLE_SIZE_DEPTH_HI = 0.45;
static const float PUDDLE_SIZE_AMP_MIN  = 0.70;  // tilt multiplier for the smallest
// How the three trains are mixed by body size.  A puddle is dominated by the
// short train, open water by the long one.
static const float PUDDLE_SIZE_W0_SMALL = 0.55;
static const float PUDDLE_SIZE_W2_SMALL = 0.85;
static const float PUDDLE_SIZE_W2_LARGE = 0.04;
// Half-saturation of the wind response, in the air grid's own velocity units.
// Above the forest's own 2.0 (getWindInfluence in scene/plant_sway.h) on purpose:
// at 2.0 the ambient wind already sits at the top of the curve over open water,
// leaving an aircraft downwash no headroom to show.
static const float PUDDLE_WIND_HALF = 4.0;
// The ripple multiplier at zero wind, not at typical wind.  Ordinary weather has
// to produce obvious ripples; wind adds chop on top rather than being the only
// thing that creates it.
static const float PUDDLE_WIND_CALM_AMP = 0.10;
// Wind shifts energy into the shorter train, which is what reads as choppier
// water.  It only ever scales the fine octave *down* from the weight validated
// above, so wind cannot trade flicker for chop.
static const float PUDDLE_WIND_CALM_FINE = 0.25;

// Continuous wind-grid coordinate of a world position: cell x sits at
// uv = x / resolution, as in the solver's gridToWorld (scene/wind_shaderio.h).
vec2 terrainWindGridLoc(Scene scene, vec3 worldPos)
{
  vec2 size = vec2(scene.sceneSize.x, scene.sceneSize.y);
  vec2 uv   = (worldPos.xz + size * 0.5) / max(size, vec2(1.0, 1.0));
  return clamp(uv, vec2(0.0, 0.0), vec2(1.0, 1.0)) * vec2(scene.windResolution);
}

// The integrated water disturbance, bilinearly.
//
// The solver advances this field alongside the dust, fed by the divergence of
// the surface air and given a fast rise and a slow fall.  The decay is the point:
// reading the divergence directly leaves the water with no memory, so a wake
// vanishes the instant a craft moves off it and a blast is one frame of foam.
float terrainWaterStirAt(vec3 worldPos)
{
  if(FRAME_INFO.waterDisturbance == uint64_t(0))
    return 0.0;

  Scene scene = SHIO_FIELD_LOAD(SceneBuffer, pc.scene);
  uvec2 res   = scene.windResolution;
  vec2  loc   = terrainWindGridLoc(scene, worldPos);

  ivec2 c0 = ivec2(floor(loc));
  vec2  fr = loc - vec2(c0);

  float d00 = SHIO_LOAD(F32Buffer, FRAME_INFO.waterDisturbance, windGridCellIndex(c0, res));
  float d10 = SHIO_LOAD(F32Buffer, FRAME_INFO.waterDisturbance, windGridCellIndex(c0 + ivec2(1, 0), res));
  float d01 = SHIO_LOAD(F32Buffer, FRAME_INFO.waterDisturbance, windGridCellIndex(c0 + ivec2(0, 1), res));
  float d11 = SHIO_LOAD(F32Buffer, FRAME_INFO.waterDisturbance, windGridCellIndex(c0 + ivec2(1, 1), res));
  return mix(mix(d00, d10, fr.x), mix(d01, d11, fr.x), fr.y);
}

// Horizontal wind of one grid cell, for the bilinear taps of
// terrainWaterWindAt.
vec2 terrainWaterWindTap(int32_t x, int32_t y)
{
  Scene scene = SHIO_FIELD_LOAD(SceneBuffer, pc.scene);

  // Zero OUTSIDE the grid rather than the border cell's value: the +1 taps of
  // terrainWaterWindAt that land at x == res.x or y == res.y fade the chop out
  // over the last cell at the +X / +Z edges (cell 0 sits on the -X / -Z edge),
  // and are answered here before anything is indexed.
  if(x < 0 || x >= scene.windResolution.x)
  {
    return vec2(0.f, 0.f);
  }
  if(y < 0 || y >= scene.windResolution.y)
  {
    return vec2(0.f, 0.f);
  }

  // Inside the grid the shared clamp (scene/wind_grid.h) is a no-op; it is the
  // one cell-to-index rule the simulation and every other reader use.
  uint32_t airCoord = windGridCellIndex(ivec2(x, y), scene.windResolution);

  // Velocity is stored as vec4 (vx, vy, vz, unused) - read vx (index 0) and vz (index 2) for horizontal wind
  float vx = SHIO_LOAD(F32Buffer, scene.airVelocity, 4 * airCoord + 0);
  float vz = SHIO_LOAD(F32Buffer, scene.airVelocity, 4 * airCoord + 2);

  return vec2(vx, vz);
}

// Wind velocity at a world position, bilinearly. The forest passes sample the
// cell at or below the plant root once per plant (getPlantDeflectionAtRoot in
// forest_shaderio.h), which is fine for bending a plant but would put
// hard-edged blocks of chop across the water.
vec2 terrainWaterWindAt(vec3 worldPos)
{
  vec2 loc = terrainWindGridLoc(SHIO_FIELD_LOAD(SceneBuffer, pc.scene), worldPos);

  ivec2 i0 = ivec2(floor(loc));
  vec2  fr = loc - vec2(i0);

  vec2 w00 = terrainWaterWindTap(i0.x, i0.y);
  vec2 w10 = terrainWaterWindTap(i0.x + 1, i0.y);
  vec2 w01 = terrainWaterWindTap(i0.x, i0.y + 1);
  vec2 w11 = terrainWaterWindTap(i0.x + 1, i0.y + 1);

  return mix(mix(w00, w10, fr.x), mix(w01, w11, fr.x), fr.y);
}

// Fade weight for one ripple octave, in pixels-per-wavelength rather than the
// Nyquist-ish window terrainBandFade uses.
float terrainWaterRippleFade(float wavelength, float pixelWorld)
{
  return smoothstep(PUDDLE_RIPPLE_PX_MIN, PUDDLE_RIPPLE_PX_MAX, wavelength / max(pixelWorld, 1e-4));
}

// Foam density, as an FBM -- the same shape the cloud density uses.
//
// Each octave is band-limited against the pixel footprint and the running total
// is normalized by the weight actually used, so dropping fine octaves with
// distance changes the detail without changing the mean.  The threshold this
// feeds is fixed, so an unnormalized sum would drift below it as octaves fade.
float terrainWaterFoamFbm(vec2 p, float pixelWorld)
{
  const float lacunarity  = 2.0;
  const float persistence = 0.62;

  float amp   = 1.0;
  float freq  = 1.0 / PUDDLE_FOAM_BASE_WL;
  float value = 0.0;
  float norm  = 0.0;

  for(int32_t i = 0; i < 5; ++i)
  {
    // Frequency only grows, so once one octave is gone every finer one is too.
    float w = smoothstep(2.5, 6.0, (1.0 / freq) / max(pixelWorld, 1e-4));
    if(w <= 0.0)
      break;
    value += amp * w * terrainValueNoise(p * freq);
    norm += amp * w;
    amp *= persistence;
    freq *= lacunarity;
  }
  return (norm > 1e-5) ? (value / norm) : 0.5;
}

// The water's large wave train alone, now and one frame ago, left by
// applyTerrainWater for the reflection motion vector the path tracer hands
// DLSS-RR.  The fine trains move the reflected image tens of pixels a frame
// in a field no reprojection can follow; they stay texture for RR to filter.
static vec3 g_waterSwellN     = vec3(0.0, 1.0, 0.0);
static vec3 g_waterSwellPrevN = vec3(0.0, 1.0, 0.0);

// Analytic ripple normal for standing water.  Value noise rather than a sine
// stack: terrainValueNoiseD hands back its gradient for free, so the tilt costs
// no extra taps, and each octave fades on the pixel footprint before it aliases.
//
// `keptSlopeVar` returns the slope variance this normal carries, so the roughness
// can take the rest of the spectrum without counting these trains twice.
// `swellOnly` keeps the first train and drops the fine ones.
vec3 terrainWaterRippleNormal(vec3      up,
                              vec2      worldXZ,
                              float     pixelWorld,
                              float     amount,
                              float     sizeScale,
                              float     agitation,
                              float     timeScale,
                              float     timeMs,
                              bool      swellOnly,
                              out float keptSlopeVar)
{
  keptSlopeVar = 0.0;
  if(amount <= 0.001)
    return up;

  // Calmer water on smaller bodies and in still air.  Amplitude is safe to vary
  // spatially; see the note by PUDDLE_RIPPLE_WL0 for why wavelength is not.
  float wl0 = PUDDLE_RIPPLE_WL0;
  float wl1 = PUDDLE_RIPPLE_WL1;
  float wl2 = PUDDLE_RIPPLE_WL2;
  amount *= mix(PUDDLE_SIZE_AMP_MIN, 1.0, sizeScale);
  // Wind scales the ambient response and, above it, adds outright: a rotor should
  // visibly beat the surface rather than merely take it to the top of its
  // calm-weather range.  Squared so that dead calm actually reaches the calm
  // amplitude -- a linear mix is already at 0.06 by 0.25 m/s.
  float drive = agitation * agitation;
  amount *= mix(PUDDLE_WIND_CALM_AMP, 1.0, drive) * (1.0 + 1.6 * drive);

  // Cross-fading fixed-wavelength trains, rather than stretching one. That is
  // what makes an apparent change of scale safe to drive from fields that vary
  // across the surface -- body size here, wind below.
  float w0 = mix(PUDDLE_SIZE_W0_SMALL, 1.0, sizeScale);
  float w1 = swellOnly ? 0.0 : PUDDLE_RIPPLE_FINE_WEIGHT * mix(PUDDLE_WIND_CALM_FINE, 1.0, agitation);
  float w2 = swellOnly ? 0.0 : mix(PUDDLE_SIZE_W2_SMALL, PUDDLE_SIZE_W2_LARGE, sizeScale) * mix(PUDDLE_WIND_CALM_FINE, 1.0, agitation);

  // timeMs is milliseconds; the ripple speeds are in m/s.
  float tSec = timeMs * 0.001 * timeScale;
  float spd0 = PUDDLE_RIPPLE_SPEED_GAIN * sqrt(PUDDLE_RIPPLE_GRAVITY * wl0 / (2.0 * M_PI));
  float spd1 = PUDDLE_RIPPLE_SPEED_GAIN * sqrt(PUDDLE_RIPPLE_GRAVITY * wl1 / (2.0 * M_PI));
  float spd2 = PUDDLE_RIPPLE_SPEED_GAIN * sqrt(PUDDLE_RIPPLE_GRAVITY * wl2 / (2.0 * M_PI));

  // Three trains crossing, each drifting its own way.  The interference is what
  // stops the surface reading as one set of parallel ridges sliding sideways.
  vec2 dir0 = vec2(0.94, 0.34);
  vec2 dir1 = vec2(-0.38, 0.93);
  vec2 dir2 = vec2(0.21, -0.98);
  vec2 p0   = worldXZ - dir0 * (tSec * spd0);
  vec2 p1   = worldXZ - dir1 * (tSec * spd1);
  vec2 p2   = worldXZ - dir2 * (tSec * spd2);

  float c0 = cos(PUDDLE_RIPPLE_ROT0), s0 = sin(PUDDLE_RIPPLE_ROT0);
  float c1 = cos(PUDDLE_RIPPLE_ROT1), s1 = sin(PUDDLE_RIPPLE_ROT1);
  float c2 = cos(PUDDLE_RIPPLE_ROT2), s2 = sin(PUDDLE_RIPPLE_ROT2);
  p0 = vec2(c0 * p0.x - s0 * p0.y, s0 * p0.x + c0 * p0.y);
  p1 = vec2(c1 * p1.x - s1 * p1.y, s1 * p1.x + c1 * p1.y);
  p2 = vec2(c2 * p2.x - s2 * p2.y, s2 * p2.x + c2 * p2.y);

  vec2  g0, g1, g2;
  float f0 = terrainWaterRippleFade(wl0, pixelWorld);
  float f1 = terrainWaterRippleFade(wl1, pixelWorld);
  float f2 = terrainWaterRippleFade(wl2, pixelWorld);
  terrainValueNoiseD(p0 / wl0, g0);
  terrainValueNoiseD(p1 / wl1 + vec2(19.3, 5.1), g1);
  terrainValueNoiseD(p2 / wl2 + vec2(4.7, 31.2), g2);

  // Rotate the gradients back into world space, or the normal tilts along the
  // rotated lattice instead of along the wave.
  g0 = vec2(c0 * g0.x + s0 * g0.y, -s0 * g0.x + c0 * g0.y);
  g1 = vec2(c1 * g1.x + s1 * g1.y, -s1 * g1.x + c1 * g1.y);
  g2 = vec2(c2 * g2.x + s2 * g2.y, -s2 * g2.x + c2 * g2.y);

  // Gradients come back per noise-cell; convert to per-meter so the tilt does
  // not scale with the wavelength.
  float amp0  = PUDDLE_RIPPLE_TILT * amount * w0 / wl0;
  float amp1  = PUDDLE_RIPPLE_TILT * amount * w1 / wl1;
  float amp2  = PUDDLE_RIPPLE_TILT * amount * w2 / wl2;
  vec2  slope = g0 * (f0 * amp0) + g1 * (f1 * amp1) + g2 * (f2 * amp2);

  // Value-noise gradients are roughly uniform in [-0.5, 0.5] per axis, so the
  // per-axis variance an octave carries is about (amp * f)^2 / 12.
  float k0     = amp0 * f0;
  float k1     = amp1 * f1;
  float k2     = amp2 * f2;
  keptSlopeVar = (k0 * k0 + k1 * k1 + k2 * k2) / 12.0;

  return normalize(up + vec3(-slope.x, 0.0, -slope.y));
}

// Smallest cosine a water normal may make with the ray that reaches it.  A
// normal facing away -- a ripple tilt seen at a grazing angle, or a skimming
// reflection meeting the swell geometry while the shading normal is level --
// aborts the mirror draw and hands the pixel to the sky fallback.  Leaning the
// normal toward the ray by this margin is what a wave slope does anyway, and
// the reflection then carries on.
static const float PUDDLE_MIN_FACING = 0.05;

vec3 terrainWaterFaceRay(vec3 n, vec3 rayDirection)
{
  float facing = dot(-rayDirection, n);
  if(facing < PUDDLE_MIN_FACING)
    n = normalize(n - rayDirection * (PUDDLE_MIN_FACING - facing));
  return n;
}

struct TerrainWaterField
{
  float depth;     // meters of standing water, 0 where none
  float coverage;  // 0..1 standing-water weight: color and silhouette
  float surface;   // 0..1 water-surface weight: normal, roughness, specular
  float wetness;   // 0..1 damp weight (1 wherever coverage is 1)
  vec2  flowDir;   // unit downhill direction in world XZ
  vec2  worldXZ;   // for the ripple field
  vec2  wind;      // local horizontal air velocity, drives the chop
  float pixelWorld;
  float sizeScale;   // 0 = small puddle, 1 = open water
  float disturb;     // 0..1, how hard a rotor / blast is driving this point
  vec2  disturbDir;  // proxy for the direction away from the source: the local wind direction
  float disturbR;    // proxy for the distance to it, as a fraction of its reach: 1 - disturb
  float windFactor;  // 0 = dead calm, ->1 as the local air velocity rises
};

// Samples the baked reference height and turns it into the two weights.
// `uv` is the terrain map UV, `pixelWorld` the world-space pixel footprint used
// to fade out detail octaves before they alias.
TerrainWaterField terrainWaterFieldAt(vec3 worldPos, vec2 uv, vec3 surfaceNormal, float pixelWorld)
{
  TerrainWaterField f;

  // Depth over the *undisplaced* bed, from the absolute water level.  Measuring
  // against the rendered surface instead would give zero everywhere the surface
  // has been clamped to the water plane, which is exactly the flooded region.
  float bedY  = HEAP_PAIR_TEX_SAMPLE_2D(TERRAIN_HEIGHT_MAP, uv).r * pc.terrainHeightScale;
  float level = HEAP_PAIR_TEX_SAMPLE_2D(WATER_SURFACE_HEIGHT_MAP, uv).r;
  float d     = level - bedY;

  // That test is against the heightmap, but the surface actually rendered
  // carries the stamp map and the procedural displacement on top of it.  Where
  // those push the ground above the water plane the ray hits a mound standing
  // proud of the water, and shading it as water makes small puddles look like
  // they sit above the terrain.  Geometry that is genuinely submerged is
  // clamped to the plane, so a hit above the plane is by definition not.
  //
  // Allow for the wave, but do not try to reproduce it: the tessellator derives
  // the wave from the level minus the *displaced* ground it is clamping, while
  // this has only the raw heightmap, so the two amplitudes differ wherever the
  // stamp moved the bed -- enough to strip the water off patches shaped like
  // the wave field.  Testing against the highest crest the wave can reach is
  // safe both ways: a mound that really stands proud still fails it, a crest
  // never does, and the 1.5x margin costs nothing because the two amplitudes
  // are independent caps rather than a joint bound.
  float aboveWater = worldPos.y - (level + 1.5 * (TERRAIN_WATER_SWELL_AMP + TERRAIN_WATER_RING_AMP));

  // Sub-texel outline detail, world-stable so DLSS can accumulate it.  Seeded
  // from world XZ only -- a per-frame jitter here would simply be denoised away.
  float detail = (terrainValueNoise(worldPos.xz / PUDDLE_DETAIL_WL0) - 0.5) * terrainBandFade(PUDDLE_DETAIL_WL0, pixelWorld);
  detail += 0.5 * (terrainValueNoise(worldPos.xz / PUDDLE_DETAIL_WL1 + vec2(37.13, 11.7)) - 0.5)
            * terrainBandFade(PUDDLE_DETAIL_WL1, pixelWorld);
  d += detail * PUDDLE_DETAIL_AMPLITUDE;

  // Standing water only exists on ground that faces up: the baked field is
  // coarse enough that a pool's level can bleed onto the top of a cliff.
  //
  // The thresholds sit well below anything a water surface can reach, because
  // the normal tested here is the shading normal and carries the wave
  // displacement and the material's own detail -- a ramp anywhere near the
  // water's own range lets an ordinary crest dip into it and take the coverage
  // with it, blending dry terrain through in patches that ride the waves.  A
  // cliff sits near 0.3 and a wave crest above 0.98, so the gap is wide.
  float upness = smoothstep(0.30, 0.62, clamp(surfaceNormal.y, 0.0, 1.0));

  f.depth      = max(d, 0.0);
  float guards = upness * (1.0 - smoothstep(0.0, 0.06, aboveWater));
  f.coverage   = smoothstep(0.0, PUDDLE_EDGE_FEATHER, d) * guards;
  f.surface    = smoothstep(0.0, PUDDLE_SURFACE_DEPTH, d) * guards;
  f.wetness    = max(smoothstep(PUDDLE_WET_LO, PUDDLE_WET_HI, d), f.coverage);
  f.sizeScale  = smoothstep(PUDDLE_SIZE_DEPTH_LO, PUDDLE_SIZE_DEPTH_HI, f.depth);

  // Wind and disturbance are read by terrainWaterSampleAir, only for wet ground.
  f.wind       = vec2(0.0, 0.0);
  f.windFactor = 0.0;
  f.disturb    = 0.0;
  f.disturbDir = vec2(1.0, 0.0);
  f.disturbR   = 1.0;

  // Downhill direction.  For n = normalize(-dH/dx, 1, -dH/dz) the XZ part
  // already points downhill, so no extra heightmap taps are needed.
  vec2 g    = surfaceNormal.xz;
  f.flowDir = (dot(g, g) > 1e-8) ? normalize(g) : vec2(1.0, 0.0);

  f.worldXZ    = worldPos.xz;
  f.pixelWorld = pixelWorld;
  return f;
}

// The local air over the water: wind for the chop and gloss, the solver's stir
// field for the disturbance.  The stir field rather than the emitter table, so
// the disturbance inherits the solver's altitude falloff, lag and memory; it is
// fed by the divergence of the surface air, so it peaks under a source and stays
// near zero in ambient wind however fast that wind is.
void terrainWaterSampleAir(inout TerrainWaterField f)
{
  vec3 worldPos = vec3(f.worldXZ.x, 0.0, f.worldXZ.y);
  f.wind        = terrainWaterWindAt(worldPos);
  float windMag = length(f.wind);
  f.windFactor  = windMag / (windMag + PUDDLE_WIND_HALF);
  f.disturb     = smoothstep(PUDDLE_DISTURB_STIR_LO, PUDDLE_DISTURB_STIR_HI, terrainWaterStirAt(worldPos));
  f.disturbDir  = (windMag > 1e-4) ? f.wind / windMag : vec2(1.0, 0.0);
  f.disturbR    = 1.0 - f.disturb;
}

// Corrects the dielectric weight from the BSDF's F0 to water's.  `specular`
// scales the whole Schlick curve, so the ratio of the two curves at this angle
// converts one into the other.  Done here rather than in the BSDF so it leaves
// every other material on the shared constant, and the DLSS guide follows
// automatically since it derives its F0 from this same weight.
float terrainWaterFresnelRatio(float ndv)
{
  float schP   = pow(1.0 - clamp(ndv, 0.0, 1.0), 5.0);
  float fWater = PUDDLE_F0 + (1.0 - PUDDLE_F0) * schP;
  float fBsdf  = PUDDLE_BSDF_F0 + (1.0 - PUDDLE_BSDF_F0) * schP;
  return fWater / max(fBsdf, 1e-4);
}

// Full shading application, primary rays.  `evalMat` must already hold its
// final normal/tangent frame: this replaces them where water stands.
void applyTerrainWater(inout PbrMaterial evalMat, TerrainWaterField f, vec3 rayDirection)
{
  if(f.wetness <= 0.002)
    return;
  terrainWaterSampleAir(f);

  vec3 N    = normalize(vec3(evalMat.N));
  vec3 base = vec3(evalMat.baseColor);
  // Work in perceptual roughness, matching the neighboring terrain code.
  vec2 pr = sqrt(clamp(vec2(evalMat.roughness), vec2(0.0, 0.0), vec2(1.0, 1.0)));

  // ---- Regime A: damp ground -------------------------------------------
  base *= mix(1.0, PUDDLE_WET_DARKEN, f.wetness);
  pr *= mix(1.0, PUDDLE_WET_ROUGH, f.wetness);

  // Streak the highlight along the flow direction.  Only the tangent frame and
  // the roughness ratio change; the mean roughness is preserved.
  vec3 flowT = vec3(f.flowDir.x, 0.0, f.flowDir.y);
  flowT -= N * dot(flowT, N);
  float flowLen = length(flowT);
  if(flowLen > 1e-4)
  {
    flowT       = flowT / flowLen;
    vec3  flowB = normalize(cross(N, flowT));
    float aniso = mix(1.0, PUDDLE_WET_ANISO, f.wetness * (1.0 - f.coverage));
    evalMat.T   = f16vec3(flowT);
    evalMat.B   = f16vec3(flowB);
    pr          = vec2(pr.x * aniso, pr.y / max(aniso, 1e-3));
  }

  // Weak dielectric sheen.  computeLobeWeights applies the Fresnel, so this is
  // the layer weight only.
  float spec = f.wetness * PUDDLE_WET_SHEEN;

  // ---- Regime B: standing water ----------------------------------------
  if(f.coverage > 0.0)
  {
    // A puddle is level even where the ground is not.  Blended rather than
    // switched: a hard normal change at the rim hard-edges the silhouette and
    // makes the denoiser boil along it.
    vec3 waterN = normalize(mix(N, vec3(0.0, 1.0, 0.0), f.surface));

    // Calm at the center of a disturbance, rough in the ring around it.
    float core   = smoothstep(0.55, 1.0, f.disturb);
    float collar = smoothstep(0.05, 0.55, f.disturb) * (1.0 - core);
    // Ripples ramp in with depth as well as coverage: the last centimeter at
    // the rim is a wet film over mud, not open water.  Floored rather than
    // gated to zero, so shallow ponds still ripple; see PUDDLE_SHALLOW_SLOPE_FLOOR.
    float keptSlopeVar = 0.0;
    float rippleAmount = f.coverage * mix(PUDDLE_SHALLOW_SLOPE_FLOOR, 1.0, smoothstep(0.01, 0.12, f.depth))
                         * mix(1.0, PUDDLE_DISTURB_CALM, core) * (1.0 + PUDDLE_DISTURB_CHOP * collar);
    // Wind and disturbance are alternative ways for the surface to be
    // energetic, so the roughness below takes them the same way.
    float agitation = clamp(max(f.windFactor, f.disturb), 0.0, 1.0);
    float rippleRate = 1.0 + PUDDLE_DISTURB_RATE * f.disturb + PUDDLE_WIND_RATE * f.windFactor;
    vec3  levelN     = waterN;
    waterN = terrainWaterRippleNormal(waterN, f.worldXZ, f.pixelWorld, rippleAmount, f.sizeScale, agitation, rippleRate,
                                      pc.timeMs, false, keptSlopeVar);
    waterN = terrainWaterFaceRay(waterN, rayDirection);

    // The large train alone, now and one frame ago, for the reflection's
    // motion vector.  Its phase is analytic in time, so the previous frame is
    // a second evaluation, not a history buffer.
    float swellSlopeVar = 0.0;
    vec3  swellN      = terrainWaterRippleNormal(levelN, f.worldXZ, f.pixelWorld, rippleAmount, f.sizeScale, agitation,
                                                 rippleRate, pc.timeMs, true, swellSlopeVar);
    vec3  swellPrevN  = terrainWaterRippleNormal(levelN, f.worldXZ, f.pixelWorld, rippleAmount, f.sizeScale, agitation,
                                                 rippleRate, pc.timeMs - FRAME_INFO.deltaTimeMs, true, swellSlopeVar);
    g_waterSwellN     = terrainWaterFaceRay(swellN, rayDirection);
    g_waterSwellPrevN = terrainWaterFaceRay(swellPrevN, rayDirection);

    // Beer-Lambert down to the bed and back, per channel, toward the water's
    // own color rather than toward black: a thin column then reads as murky
    // water over ground instead of as ground with a coating, which is also what
    // turbid water does -- most of what comes back off a pond is scattered by
    // the water, not by the bottom.
    //
    // The path is the slant path, not the depth, so the far half of a pond is
    // darker than the near half.  One length down along the view and one back
    // up treats the bed as lit from overhead and keeps this to one exponential.
    float ndvW = clamp(dot(-rayDirection, waterN), 0.0, 1.0);
    float path = f.depth * (1.0 + 1.0 / max(ndvW, PUDDLE_PATH_MIN_COS));
    vec3  att  = exp(-PUDDLE_EXTINCTION * path);
    vec3  wet  = base * att + PUDDLE_SCATTER * (1.0 - att);
    base       = mix(base, wet, f.coverage);
    // The mirror's strength follows the coverage feather, not the surface
    // depth: a full mirror over a rim whose color is still mostly ground reads
    // as a white sheet along every bank.  Normal and roughness stay on the
    // tight ramp (PUDDLE_SURFACE_DEPTH), so the rim never turns glossy.
    spec = max(spec, f.coverage * PUDDLE_SPECULAR) * terrainWaterFresnelRatio(ndvW);

    // Roughness follows how agitated the water is.  A water surface has no
    // roughness of its own; what it has is ripples finer than a pixel, and
    // those scale with the wind -- Cox-Munk, see the note by PUDDLE_MSS_CALM.
    float windSpd = length(f.wind);
    float mss     = PUDDLE_MSS_FETCH * (PUDDLE_MSS_CALM + PUDDLE_MSS_PER_MS * windSpd) + PUDDLE_MSS_DISTURB * f.disturb;
    // Minus the part of the spectrum the normal already carries: the trains
    // above belong to the same surface Cox-Munk describes, so handing it the
    // full figure counts them twice, once as geometry and again as gloss.
    // Subtracting also makes the split self-correcting -- as wind raises the
    // modeled waves they claim more of the budget and the gloss recedes.
    //
    // alpha is the RMS slope and the variances are what add, hence one root;
    // `pr` is perceptual roughness, sqrt(alpha) -- the writeback at the end of
    // the function squares it -- hence the second.
    float waterAlpha = sqrt(clamp(max(mss - keptSlopeVar, PUDDLE_MSS_FLOOR), 0.0, 1.0));
    float waterRough = sqrt(clamp(waterAlpha, 0.0, 1.0));
    pr               = mix(pr, vec2(waterRough, waterRough), f.surface);

    // Set Ng as well as N.  Both brdf_diffuse_sample and brdf_ggx_smith_sample
    // reject samples with dot(k2, Ng) <= 0, so leaving Ng on the slope would
    // black out the downhill half of every puddle.
    vec3 wT, wB;
    localOrthonormalBasis(waterN, wT, wB);
    evalMat.N  = f16vec3(waterN);
    evalMat.Ng = f16vec3(waterN);
    evalMat.T  = f16vec3(wT);
    evalMat.B  = f16vec3(wB);
  }

  // ---- Foam, over everything: it is suspended air, not a property of the
  //      water underneath it ---------------------------------------------
  //
  // Nothing here may depend on the bearing from the source.  The radial
  // structure comes from the amplitude, which already has it; the texture comes
  // from two FBMs drifting apart, so the mass churns rather than sliding across
  // the water as one sheet.

  // The noise below is only evaluated where the foam factors are nonzero.
  float foamCore = smoothstep(PUDDLE_FOAM_START, 1.0, f.disturb);
  if(foamCore > 0.0 && f.coverage > 0.0 && f.depth > 0.04)
  {
    float dTime = pc.timeMs * 0.001;
    vec2  s0    = vec2(0.61, -0.79) * (dTime * 1.10);
    vec2  s1    = vec2(-0.86, -0.51) * (dTime * 1.70);
    // A domain warp displaces the sample without rotating anything, so it cannot
    // wind the field around a center.  The offset is a little over a meter, which
    // pulls the FBM off its own grid and gives the mass wispy, torn edges.
    vec2 wq   = f.worldXZ * PUDDLE_FOAM_WARP_FREQ;
    vec2 warp = vec2(terrainValueNoise(wq + vec2(3.1, 11.9)), terrainValueNoise(wq + vec2(27.3, 5.4))) - 0.5;

    // Streak the foam outward by sliding the sample along the flow by a
    // noise-modulated distance: adjacent samples move by different amounts, so
    // the field is sheared along the flow rather than translated along it, and
    // shear is what elongates features.
    //
    // A band rather than a ramp.  Displacing by direction times an amount that
    // grows with radius is a radial dilation: every feature maps away from one
    // point, which then reads as a focus.  A band rises well outside the center
    // and falls away again toward the edge, so it smears a ring instead of
    // magnifying about an origin, and it leaves the center alone where the
    // normalized flow direction is undefined.
    float smearBand = smoothstep(PUDDLE_FOAM_SMEAR_IN, PUDDLE_FOAM_SMEAR_MID, f.disturbR)
                      * (1.0 - smoothstep(PUDDLE_FOAM_SMEAR_MID, PUDDLE_FOAM_SMEAR_OUT, f.disturbR));
    float smearAmt = smearBand * PUDDLE_FOAM_SMEAR;
    float smearA   = (terrainValueNoise(f.worldXZ * 0.26 + vec2(9.1, 2.7)) - 0.5) * smearAmt;
    float smearB   = (terrainValueNoise(f.worldXZ * 0.19 + vec2(37.5, 21.3)) - 0.5) * smearAmt;

    vec2 pa = f.worldXZ + s0 + warp * PUDDLE_FOAM_WARP + f.disturbDir * smearA;
    vec2 pb = f.worldXZ * 1.7 + s1 + vec2(23.1, 9.7) - warp * (PUDDLE_FOAM_WARP * 0.7) + f.disturbDir * (smearB * 1.7);

    float fa = terrainWaterFoamFbm(pa, f.pixelWorld);
    float fb = terrainWaterFoamFbm(pb, f.pixelWorld);
    // Biased low: an FBM averages about half, so starting below the threshold
    // lets the quieter parts of the field fall through, which is what opens holes
    // in the mass and breaks its edge into clumps.
    float ragged = clamp(-0.15 + 2.45 * mix(fa, fb, 0.45), 0.0, 2.0);

    // The disturbance decides whether there is foam, the noise only where within
    // it; kept as separate factors so the noise cannot carry weak water over the
    // line.  Gated on real depth as well, since aerated water needs water to
    // aerate and a damp margin is still mostly soil.
    float foamBreakup = smoothstep(PUDDLE_FOAM_TEAR_LO, PUDDLE_FOAM_TEAR_HI, ragged);
    float foam        = foamCore * foamBreakup * f.coverage * smoothstep(0.04, 0.14, f.depth);
    // Shaped like a real rotor wash: a clear hole under the aircraft, and rings.
    // Photography shows the surface directly beneath a rotor dark, smooth and
    // free of foam -- the column of air lands there and pushes the water out
    // rather than aerating it -- with the spray thrown outward into a broken
    // annulus.  Both terms are functions of disturbR alone, so the rings are
    // concentric by construction and cannot produce spokes.  The hole ramps from
    // a fraction rather than from nothing: a craft this size over a shallow pond
    // drags some froth back under itself, and an empty center reads as a cut-out.
    float hole  = mix(PUDDLE_FOAM_HOLE_FLOOR, 1.0, smoothstep(0.0, PUDDLE_FOAM_HOLE, f.disturbR));
    float rings = 0.5 + 0.5 * sin(f.disturbR * PUDDLE_FOAM_RING_COUNT * (2.0 * M_PI) - dTime * PUDDLE_FOAM_RING_RATE);
    foam *= hole * mix(1.0 - PUDDLE_FOAM_RING_DEPTH, 1.0, rings);

    // Fold the field back in past the threshold, where the mask saturates, so the
    // middle of the wash gets thick and thin patches instead of one flat value.
    foam *= mix(1.0 - PUDDLE_FOAM_BODY_VAR, 1.0, fa);
    // Capped below 1: leaving some water in even at the center keeps the froth
    // reading as something floating on a surface rather than as a solid sheet.
    foam = min(foam, PUDDLE_FOAM_MAX);
    if(foam > 0.0)
    {
      base = mix(base, PUDDLE_FOAM_COLOR, foam);
      pr   = mix(pr, vec2(PUDDLE_FOAM_ROUGH, PUDDLE_FOAM_ROUGH), foam);
      // Keep part of the specular: killing it entirely detaches the foam from
      // the surface and it reads as a sprite laid over the water.
      spec = mix(spec, spec * 0.35, foam);
    }
  }

  evalMat.baseColor = f16vec3(clamp(base, vec3(0.0, 0.0, 0.0), vec3(1.0, 1.0, 1.0)));
  evalMat.roughness = f16vec2(clamp(pr * pr, vec2(1e-4, 1e-4), vec2(1.0, 1.0)));
  evalMat.specular  = clamp(evalMat.specular + spec, 0.0, 1.0);
}

// Cheap variant for secondary bounces: albedo only.  Keeps indirect lighting
// consistent with the darkened surface without paying for the tangent frame or
// adding a near-specular lobe to the GI paths.
void applyTerrainWaterSecondary(inout PbrMaterial evalMat, vec2 uv)
{
  float bedY    = HEAP_PAIR_TEX_SAMPLE_2D(TERRAIN_HEIGHT_MAP, uv).r * pc.terrainHeightScale;
  float d       = HEAP_PAIR_TEX_SAMPLE_2D(WATER_SURFACE_HEIGHT_MAP, uv).r - bedY;
  float wetness = smoothstep(PUDDLE_WET_LO, PUDDLE_WET_HI, d);
  if(wetness <= 0.002)
    return;
  vec3 base = vec3(evalMat.baseColor) * mix(1.0, PUDDLE_WET_DARKEN, wetness);
  // No view vector on this path, so a straight down-and-back column.
  vec3 attS = exp(-PUDDLE_EXTINCTION * (2.0 * max(d, 0.0)));
  base *= mix(vec3(1.0, 1.0, 1.0), attS, smoothstep(0.0, PUDDLE_EDGE_FEATHER, d));
  evalMat.baseColor = f16vec3(clamp(base, vec3(0.0, 0.0, 0.0), vec3(1.0, 1.0, 1.0)));
}

// "Use textures" off: every texture slot goes, so the material evaluates to
// its flat factors. The terrain tessellation reads the scene's own copy of the
// material, so the drawn terrain keeps its displacement.
void stripMaterialTextures(inout GltfShadeMaterial material)
{
  material.pbrBaseColorTexture.index         = -1;
  material.normalTexture.index               = -1;
  material.pbrMetallicRoughnessTexture.index = -1;
  material.emissiveTexture.index             = -1;
  material.displacementTexture.index         = -1;
#ifndef USE_SIMPLE_GLTF_MATERIAL
  material.transmissionTexture.index          = -1;
  material.thicknessTexture.index             = -1;
  material.clearcoatTexture.index             = -1;
  material.clearcoatRoughnessTexture.index    = -1;
  material.clearcoatNormalTexture.index       = -1;
  material.specularTexture.index              = -1;
  material.specularColorTexture.index         = -1;
  material.iridescenceTexture.index           = -1;
  material.iridescenceThicknessTexture.index  = -1;
  material.anisotropyTexture.index            = -1;
  material.sheenColorTexture.index            = -1;
  material.sheenRoughnessTexture.index        = -1;
  material.occlusionTexture.index             = -1;
  material.pbrDiffuseTexture.index            = -1;
  material.pbrSpecularGlossinessTexture.index = -1;
#endif
}

// terrainPixelFootprint's pixelWorld, measured along a surface of geometric
// normal `geoN`, which is not the same number: pixelWorld describes a pixel on
// a surface facing the camera and says nothing about how that surface is
// tilted.  A water plane seen from near its own level is tilted almost 90
// degrees away, so one pixel covers a strip of it tens of times longer along
// the view direction.  Dividing by the cosine is the standard correction,
// bounded because it goes to infinity at the horizon and a fade that wide would
// erase the ripples on the far half of every lake.
float terrainSurfaceFootprint(vec3 pos, vec3 geoN, float pixelWorld)
{
  vec3  viewDir = normalize(pos - FRAME_INFO.viewPos);
  float cosTilt = max(abs(dot(viewDir, normalize(geoN))), 0.02);
  return pixelWorld * min(1.0 / cosTilt, 24.0);
}

// Leaf / needle cuticle: a glossy, partly metallic sheen set by
// pc.leafSpecularity.
void applyLeafCuticle(inout PbrMaterial evalMat)
{
  float cuticleRoughness = max(0.15, 1.0 - pc.leafSpecularity);
  evalMat.roughness      = f16vec2((cuticleRoughness * cuticleRoughness).xx);
  evalMat.metallic       = float16_t(0.7f);
}

// Terrain material of a hit: one frame-stable stochastic lookup yields the flat
// entry id and, through terrainDecodeType, the type.  Water reads as ground
// (authored water hits return before any terrain material is picked), and
// genuine faces are reclassified as rock (see TERRAIN_ROCK_SLOPE_COS).  The
// variant nibble is preserved, so the rock variants still vary across the face
// instead of collapsing to a single texture; rock slots past rock's own
// variants hold its default (TerrainDx12::finalizeAndUploadMaterialLayout), and
// getHitMaterial redirects its strata variant.
uint32_t terrainHitMaterialId(HitState hit, vec2 uv, out uint32_t materialType)
{
  uint32_t flatId = terrainStochasticMaterialRawStable(hit.pos, uv);
  materialType    = terrainDecodeType(flatId);
  if(materialType == TERRAIN_TYPE_WATER)
    materialType = TERRAIN_TYPE_GROUND;
  if(abs(normalize(vec3(hit.nrm)).y) < TERRAIN_ROCK_SLOPE_COS)
  {
    flatId       = (flatId & ~TERRAIN_MATERIAL_TYPE_MASK) | TERRAIN_TYPE_ROCK;
    materialType = TERRAIN_TYPE_ROCK;
  }
  return flatId;
}

// hit.ao is the tessellation coarseness on terrain hits (raytrace_terrain_utils.h):
// coarse far-field triangles raise the material occlusion to a power of up to 3.
// Every other hit carries an occlusion factor.
void applyHitOcclusion(inout PbrMaterial evalMat, HitState hit)
{
  if((hit.surfaceFlags & HIT_FLAG_TERRAIN) != 0u)
    evalMat.occlusion = float16_t(pow(clamp(float(evalMat.occlusion), 0.0, 1.0), mix(1.0, 3.0, float(hit.ao))));
  else
    evalMat.occlusion = float16_t(float(evalMat.occlusion) * float(hit.ao));
}

// The BSDF builds and measures directions in the T / B / N frame, so the frame
// must be orthonormal after the last change of N: the simple glTF material's
// evaluateMaterial keeps the mesh tangents under a normal map, and the foliage,
// terrain and water code below tilts N further. Gram-Schmidt of T against N;
// B = cross(N, T) keeps the handedness of the incoming B (mirrored UVs).
void orthonormalizeShadingFrame(inout PbrMaterial mat)
{
  vec3 N = normalize(vec3(mat.N));
  vec3 T = vec3(mat.T) - N * dot(N, vec3(mat.T));
  // A tangent along N leaves no direction: any perpendicular one will do.
  if(dot(T, T) < 1e-8)
    T = cross(N, abs(N.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0));
  T      = normalize(T);
  vec3 B = cross(N, T);
  if(dot(B, vec3(mat.B)) < 0.0)
    B = -B;
  mat.N = f16vec3(N);
  mat.T = f16vec3(T);
  mat.B = f16vec3(B);
}

// How far the distance fade bends a scattered object's shading normal toward
// the ground's.  Partial on purpose: the object's own shape has to keep
// reading, it should just stop catching the light differently from the ground
// as it fades away.  The contact band does not bend the normal at all: on a
// boulder's near-vertical base that lit the band like flat ground, a smooth
// bright stripe.
static const float SCATTER_FADE_NORMAL_BLEND = 0.35;
// Break-up of the contact band's upper edge, as a fraction of the band height,
// and the noise frequency (1/m) that drives it.  A level line around a stone
// reads as paint; dirt creeps up unevenly.
static const float SCATTER_CONTACT_EDGE_JITTER = 0.9;
static const float SCATTER_CONTACT_EDGE_FREQ   = 7.0;

// Mean albedo of a material's base-color texture (four taps of the coarsest mip
// its sampler allows) times its factor, with the diffuse color transform the
// hit applies.  Used to shift an object's color to a target MEAN while keeping
// its own texture detail.
vec3 scatterMaterialMeanAlbedo(GltfShadeMaterial mat)
{
  vec3 c = mat.pbrBaseColorFactor.rgb;
  if(pc.useTextures != 0 && isTexturePresent(mat.pbrBaseColorTexture))
  {
    // The material sampler stops at mip 5, so one tap is a local average;
    // four spread taps get close to the texture mean.
    vec3 m = HEAP_PAIR_TEX_SAMPLE_LOD_2D(MAT_EVAL_TEXTURE(mat.pbrBaseColorTexture.index), vec2(0.125, 0.375), 16.0).rgb
             + HEAP_PAIR_TEX_SAMPLE_LOD_2D(MAT_EVAL_TEXTURE(mat.pbrBaseColorTexture.index), vec2(0.625, 0.125), 16.0).rgb
             + HEAP_PAIR_TEX_SAMPLE_LOD_2D(MAT_EVAL_TEXTURE(mat.pbrBaseColorTexture.index), vec2(0.375, 0.875), 16.0).rgb
             + HEAP_PAIR_TEX_SAMPLE_LOD_2D(MAT_EVAL_TEXTURE(mat.pbrBaseColorTexture.index), vec2(0.875, 0.625), 16.0).rgb;
    PbrMaterial tmp = defaultPbrMaterial();
    tmp.baseColor   = f16vec3(c * m * 0.25);
    applyDiffuseTextureColorTransform(mat, tmp);
    c = vec3(tmp.baseColor);
  }
  return c;
}

// Mean color the terrain shows at `uv` from a distance: its tiled material's
// average albedo (four taps of the coarsest mip the material sampler allows),
// pulled toward the aerial map exactly as the terrain hit pulls it.  The aerial
// map alone is the wrong target: over vegetated ground it is canopy green while
// the ground under a stone is the tiled material.
vec3 scatterGroundAlbedo(Scene scene, vec2 uv, vec3 terrainAlbedo, float terrainLum, float chroma, float lumStr)
{
  vec3 tiled = vec3(0.5, 0.5, 0.5);
  if(scene.terrainMaterialLayout != 0)
  {
    uint32_t type = min(terrainDecodeType(terrainMaterialMapSample(uv)), uint32_t(TERRAIN_TYPE_COUNT) - 1u);
    if(type == TERRAIN_TYPE_WATER)
      type = TERRAIN_TYPE_GROUND;
    uint32_t              flatId = terrainDefaultMaterialId(scene.terrainMaterialLayout, type);
    TerrainMaterialLayout lay    = addrLoad<TerrainMaterialLayout>(scene.terrainMaterialLayout);
    TerrainMaterialEntry  ent    = addrLoad<TerrainMaterialEntry>(lay.materialEntries, flatId);
    tiled                        = scatterMaterialMeanAlbedo(loadSceneMaterialSafe(scene, ent.materialIndex));
  }
  return mixTerrainAlbedo(terrainAlbedo, tiled, chroma, terrainLum, lumStr);
}

// Ground tint and ground blend of a scattered object (INSTANCE_LOD_SCATTERED).
//
// 1. Tint: the terrain commits harder to the aerial map with distance
//    (TERRAIN_MACRO_*_FAR); the object follows the same ramp, or it drifts
//    away from the ground around it exactly where it is about to fade out.
// 2. Distance fade: the writer's ground-blend byte pulls the object to the
//    ground color before it shrinks away, so the shrink is not at full contrast.
// 3. Contact: a band with a broken-up edge above the ground plane shifts to the
//    ground's MEAN color while keeping the object's own texture detail, so the
//    object meets the ground instead of cutting into it.
void applyScatterGroundBlend(inout PbrMaterial        evalMat,
                             Scene                    scene,
                             HitState                 hit,
                             PerInstanceIndexMetadata instanceIndexInfo,
                             GltfShadeMaterial        hitMaterial,
                             vec2                     baseUv,
                             vec3                     terrainAlbedo,
                             float                    terrainLum)
{
  float lodFar = smoothstep(TERRAIN_LOD_FOOTPRINT_NEAR, TERRAIN_LOD_FOOTPRINT_FAR, terrainPixelFootprint(vec3(hit.pos)));
  float far    = smoothstep(TERRAIN_MACRO_FAR_LOD_MIN, TERRAIN_MACRO_FAR_LOD_MAX, lodFar);
  float chroma = mix(TERRAIN_MACRO_CHROMA_STRENGTH, TERRAIN_MACRO_CHROMA_STRENGTH_FAR, far);
  float lumStr = mix(TERRAIN_MACRO_LUMINANCE_STRENGTH, TERRAIN_MACRO_LUMINANCE_STRENGTH_FAR, far);
  vec3  tinted = mixTerrainAlbedo(terrainAlbedo, vec3(evalMat.baseColor), chroma, terrainLum, lumStr);

  uint32_t meta          = instanceIndexInfo.partitionIndex_flags & 0x00FFFFFFu;
  float    groundBlend   = float((meta >> SCATTER_META_GROUND_BLEND_SHIFT) & 0xFFu) / 255.0;
  float    contactOffset = float((meta >> SCATTER_META_CONTACT_OFFSET_SHIFT) & 0xFFu) * 0.01;
  float    contactHeight = float((meta >> SCATTER_META_CONTACT_HEIGHT_SHIFT) & 0xFFu) * 0.01;

  // A prop's previousTransform is its current transform: rows of the 3x4, with
  // the scaled basis in the columns (right, up, forward) and the origin in .w.
  float contact = 0.0;
  if(contactHeight > 0.0)
  {
    mat3x4 xf     = instanceIndexInfo.previousTransform;
    vec3   origin = vec3(xf.c[0].w, xf.c[1].w, xf.c[2].w);
    vec3   up     = normalize(vec3(xf.c[0].y, xf.c[1].y, xf.c[2].y));
    float  h      = dot(vec3(hit.pos) - origin, up) - contactOffset;
    // Noise in the plane plus height, so the edge wanders both around the
    // object and up and down its face.
    vec3  p    = vec3(hit.pos) * SCATTER_CONTACT_EDGE_FREQ;
    float n    = terrainValueNoise(p.xz + vec2(p.y * 0.7, -p.y * 0.4)) - 0.5;
    float edge = contactHeight * (1.0 + SCATTER_CONTACT_EDGE_JITTER * n);
    contact    = 1.0 - smoothstep(0.35 * edge, edge, h);
  }

  if(max(groundBlend, contact) <= 0.0)
  {
    evalMat.baseColor = f16vec3(tinted);
    return;
  }

  vec3 ground = scatterGroundAlbedo(scene, baseUv, terrainAlbedo, terrainLum, chroma, lumStr);

  // Contact: move the object's mean to the ground's, keep its detail.  Replacing
  // the color outright left a flat, untextured band.
  vec3 meanTinted = mixTerrainAlbedo(terrainAlbedo, scatterMaterialMeanAlbedo(hitMaterial), chroma, terrainLum, lumStr);
  // The ratio is bounded so a dark mossy stone on bright sand is lifted, not
  // blown out.
  vec3 ratio      = clamp(ground / max(meanTinted, vec3(0.02, 0.02, 0.02)), vec3(0.4, 0.4, 0.4), vec3(2.0, 2.0, 2.0));
  vec3 contactCol = clamp(tinted * ratio, 0.0, 1.0);
  vec3 color      = mix(tinted, contactCol, contact);
  // Distance fade: toward the ground's flat mean, since detail is sub-pixel by then.
  color             = mix(color, ground, groundBlend);
  evalMat.baseColor = f16vec3(clamp(color, 0.0, 1.0));

  if(groundBlend <= 0.0)
    return;
  float normalAmount = groundBlend * SCATTER_FADE_NORMAL_BLEND;
  vec3  groundN      = normalize(terrainNormalFromHeight(baseUv));
  vec3  objN         = normalize(vec3(evalMat.N));
  vec3  blendedN     = normalize(mix(objN, groundN, normalAmount));
  // Never bend through the geometric hemisphere: the underside of a stone is
  // not lit from above just because it is near the ground.
  if(dot(blendedN, vec3(hit.geonrm)) <= 0.0)
    return;
  evalMat.N = f16vec3(blendedN);
  vec3 newT, newB;
  localOrthonormalBasis(blendedN, newT, newB);
  evalMat.T = f16vec3(newT);
  evalMat.B = f16vec3(newB);
}

PbrMaterial getHitMaterial(vec3 rayDirection, HitState hit, PerInstanceIndexMetadata instanceIndexInfo, uint32_t rayDepth)
{
  Scene scene = SHIO_FIELD_LOAD(SceneBuffer, pc.scene);

  if((hit.surfaceFlags & HIT_FLAG_EMISSIVE_LIGHT) != 0u)
  {
    uint32_t lightIndex = instanceIndexInfo.partitionIndex_flags & 0x00FFFFFFu;

    PbrMaterial mat = defaultPbrMaterial();
    mat.N           = hit.nrm;
    mat.Ng          = hit.geonrm;
    mat.baseColor   = f16vec3(0.0, 0.0, 0.0);
    mat.metallic    = float16_t(0.0);
    mat.roughness   = f16vec2(1.0, 1.0);
    mat.opacity     = float16_t(1.0);
    mat.occlusion   = float16_t(1.0);

    if(lightIndex < LIGHT_GRID_CONFIG.lightCount && LIGHT_GRID_CONFIG.lights != 0)
    {
      LightRenderData light         = SHIO_LOAD(LightRenderDataBuffer, LIGHT_GRID_CONFIG.lights, lightIndex);
      vec3            lightColor    = getLightColor(light);
      float           intensity     = getLightIntensity(light);
      float           sphereRadius  = 0.5 * getLightSphereSize(light);  // sphereSize is the drawn diameter
      float           surfaceArea   = 4.0 * M_PI * sphereRadius * sphereRadius;
      float           emissiveScale = 1.0 / max(surfaceArea, 0.01);

      // Spell projectiles get the churning-plasma treatment; torches, magic
      // stones and fireflies keep the plain uniform sphere.
      //
      // Shrapnel and the impact flash are excluded: they read better as plain
      // hot white sparks than as tiny plasma orbs, and carry
      // TERRAIN_LIGHT_IS_SPARK.
      //
      // Flashlights and aircraft searchlights are projectile-typed spotlights:
      // their directionPacked holds the beam direction, not a fade, so they keep
      // the plain sphere too.
      bool isSpark      = (getLightFlags(light) & TERRAIN_LIGHT_IS_SPARK) != 0u;
      bool isProjectile = (getLightFlags(light) & TERRAIN_LIGHT_TYPE_MASK) == TERRAIN_LIGHT_PROJECTILE
                          && (getLightFlags(light) & TERRAIN_LIGHT_IS_SPOTLIGHT) == 0u;
      if(isProjectile && isSpark)
      {
        // Flat and blown out: every channel clips, so it reads as uniform
        // white. Still honors the death fade, though at this level most of the
        // visible fade-out is the sphere shrinking rather than the dimming.
        mat.emissive = lightColor * intensity * emissiveScale * getLightProjectileFade(light);
      }
      else if(isProjectile)
      {
        mat.emissive = spellOrbRadiance(lightColor, intensity * emissiveScale, getLightProjectileFade(light),
                                        float(hit.hitT), hit.pos, getLightPosition(light), rayDirection);
      }
      else
      {
        mat.emissive = lightColor * intensity * emissiveScale;
      }
    }
    else
    {
      GltfShadeMaterial gltfMat = loadSceneMaterialSafe(scene, hit.materialIndex);
      mat.emissive              = gltfMat.emissiveFactor;
    }
    return mat;
  }

  if((hit.surfaceFlags & HIT_FLAG_TERRAIN_WATER) != 0u)
  {
    // Authored water wears the same surface as standing water: a dielectric
    // with water's Fresnel, wind-driven gloss and ripples over a body that
    // darkens with depth.  The bed is a flat dark silt: the water material's own
    // maps describe a mirror, not a bottom, and the aerial map over a river holds
    // the river's own photographed glare.
    vec2 uv  = (hit.pos.xz - pc.terrainInstanceOffset) * pc.terrainPhysicalToTexture;
    vec3 bed = PUDDLE_OPEN_WATER_BED;

    vec3        waterN   = terrainWaterFaceRay(vec3(hit.nrm), rayDirection);
    PbrMaterial waterMat = defaultPbrMaterial();
    waterMat.N           = f16vec3(waterN);
    waterMat.Ng          = f16vec3(waterN);
    waterMat.T           = hit.tan;
    waterMat.B           = f16vec3(cross(waterN, vec3(hit.tan)));
    waterMat.baseColor   = f16vec3(bed);
    waterMat.metallic    = float16_t(0.0);
    waterMat.occlusion   = float16_t(1.0);
    waterMat.opacity     = float16_t(1.0);
    waterMat.emissive    = vec3(0.0, 0.0, 0.0);
#ifndef USE_SIMPLE_GLTF_MATERIAL
    // ior2 stays at the shared 1.5: the specular weight below converts its F0
    // to water's, the same way it does for every puddle.
    waterMat.specularColor = vec3(1.0, 1.0, 1.0);
    waterMat.transmission  = 0.0;
    waterMat.isThinWalled  = false;
#endif

    if(rayDepth == 0u)
    {
      float             pixelWorld = terrainPixelFootprint(vec3(hit.pos));
      TerrainWaterField f          = terrainWaterFieldAt(vec3(hit.pos), uv, vec3(0.0, 1.0, 0.0),
                                                         terrainSurfaceFootprint(vec3(hit.pos), vec3(hit.geonrm), pixelWorld));
      // Where the bake covers the cell its depth carries over, so the body
      // color stays continuous with the pond it is part of; elsewhere the cell
      // is open water of nominal depth.  Body size is always open water: depth
      // stands in for size only where the bake knows nothing else, and a river
      // a hand deep is not a puddle.
      if(f.coverage < 0.5)
        f.depth = PUDDLE_OPEN_WATER_DEPTH;
      f.coverage  = 1.0;
      f.surface   = 1.0;
      f.wetness   = 1.0;
      f.sizeScale = 1.0;
      applyTerrainWater(waterMat, f, rayDirection);
    }
    else
    {
      // Secondary bounces: the body color under a dead-calm gloss, no ripples
      // or foam.  A straight down-and-back column, as applyTerrainWaterSecondary.
      vec3 att           = exp(-PUDDLE_EXTINCTION * (2.0 * PUDDLE_OPEN_WATER_DEPTH));
      waterMat.baseColor = f16vec3(bed * PUDDLE_WET_DARKEN * att + PUDDLE_SCATTER * (1.0 - att));
      waterMat.roughness = f16vec2(sqrt(PUDDLE_MSS_FLOOR).xx);
      waterMat.specular  = PUDDLE_SPECULAR * terrainWaterFresnelRatio(dot(-rayDirection, vec3(hit.nrm)));
    }
    orthonormalizeShadingFrame(waterMat);
    return waterMat;
  }
  uint32_t materialFlags = loadSceneMaterialFlagsSafe(scene, hit.materialIndex);

  GltfShadeMaterial material = loadSceneMaterialSafe(scene, hit.materialIndex);

  if(pc.useTextures == 0)
    stripMaterialTextures(material);

  uint32_t lod = instanceIndexInfo.instanceWriteIndex_lod >> 24;

  MeshState meshState;

  // Ensure shading normal stays in the geometric hemisphere (view-independent).
  vec3 geoN   = normalize(vec3(hit.geonrm));
  vec3 shadeN = normalize(vec3(hit.nrm));
  if(dot(shadeN, geoN) < 0.0f)
    shadeN = -shadeN;
  hit.nrm = f16vec3(shadeN);

  vec3 normal  = vec3(hit.nrm);
  vec3 tangent = vec3(hit.tan);
  vec3 bitangent;
  computeBasis(normal, tangent, bitangent);

  // computeBasis always returns a right-handed frame, but a mirrored UV shell
  // needs the opposite bitangent. Without this the normal map is inverted
  // across every mirrored triangle. See HIT_FLAG_MIRRORED_UV.
  if((hit.surfaceFlags & HIT_FLAG_MIRRORED_UV) != 0u)
    bitangent = -bitangent;

  bool  isSecondaryRay         = rayDepth > 0u;
  float terrainLod             = 0.0;
  float terrainPixelWorld      = 0.0;
  float terrainWaterPixelWorld = 0.0;
  if((hit.surfaceFlags & HIT_FLAG_TERRAIN) != 0u)
  {
    float pixelWorld  = terrainPixelFootprint(vec3(hit.pos));
    terrainPixelWorld = pixelWorld;
    // The ripple fade needs the footprint measured along the surface.
    terrainWaterPixelWorld = terrainSurfaceFootprint(vec3(hit.pos), vec3(hit.geonrm), pixelWorld);
    terrainLod             = smoothstep(TERRAIN_LOD_FOOTPRINT_NEAR, TERRAIN_LOD_FOOTPRINT_FAR, pixelWorld);
  }
  g_triplanarState.enabled = (hit.surfaceFlags & HIT_FLAG_TERRAIN_TRIPLANAR) != 0u ? 1u : 0u;

  if(g_triplanarState.enabled != 0u)
  {
    if(isSecondaryRay)
    {
      // Secondary rays bypass triplanar entirely. getTexture falls back to a
      // single SampleGrad using hit.texCoord (physical XZ), matching the
      // dominant Y-axis triplanar projection for mostly-flat terrain.
      g_triplanarState.enabled = 0u;
    }
    else
    {
      vec2 snapSize             = vec2(TERRAIN_TRIPLANAR_SNAP_SCALE, TERRAIN_TRIPLANAR_SNAP_SCALE);
      vec2 localXZ              = hit.pos.xz - pc.terrainInstanceOffset;
      vec2 snappedLocalXZ       = floor(localXZ / snapSize + vec2(0.5, 0.5)) * snapSize;
      vec2 worldXZ              = snappedLocalXZ + pc.terrainInstanceOffset;
      vec3 triplanarPos         = vec3(worldXZ.x, hit.pos.y, worldXZ.y);
      g_triplanarState.position = triplanarPos;

      // Weights from the smooth displacement-aware normal, so cliff faces get
      // their X/Z projection and no per-triangle faceting. Every primary hit
      // takes the same multi-scale path at any distance: the mip chain fades the
      // detail, and a distance switch would show as a seam on cliff faces.
      g_triplanarState.normal = normalize(vec3(hit.nrm));
    }
  }
  else
  {
    g_triplanarState.position = vec3(0.0, 0.0, 0.0);
    g_triplanarState.normal   = vec3(0.0, 1.0, 0.0);
  }

  // Coarse plant LODs get the normal-distribution correction below. Non-plant
  // instances tag their metadata LOD byte with a sentinel (INSTANCE_LOD_*) and
  // must be excluded rather than read as very coarse plants: on a rock, whose
  // real normals are smooth, the pc.timeMs term would make the surface crawl.
  //
  // A stamped plant keeps the terrain instance's metadata (LOD byte 0xFE), so
  // HIT_FLAG_STAMPED_PLANT opts it back in: the stamp's quantized normal
  // (stampProxyFrameNormal) is identical across a slope, and without the
  // perturbation the stamped ground shades brighter and flatter than the
  // foliage beside it. STAMP_NORMAL_PERTURBATION 0 leaves stamped hits out
  // (the perturbation is animated, so it is the same per-frame normal profile
  // as the rock case).
  bool isCoarseFoliage = (lod >= 3u && lod < INSTANCE_LOD_SCATTERED && (hit.surfaceFlags & HIT_FLAG_TERRAIN) == 0u)
#if STAMP_NORMAL_PERTURBATION
                         || (hit.surfaceFlags & HIT_FLAG_STAMPED_PLANT) != 0u
#endif
      ;
  if(isCoarseFoliage)
  {
    vec3 randomVector =
        vec3(sin((wangHash(floatBitsToUint(hit.pos.x)) / float(~0u) + wangHash(floatBitsToUint(normal.x)) / float(~0u)
                  + (mod(pc.timeMs / 70.f, 100)) * .01f)
                 * 2.f * M_PI * 10.f),
             sin((wangHash(floatBitsToUint(hit.pos.y)) / float(~0u) + wangHash(floatBitsToUint(normal.y)) / float(~0u)
                  + (mod(10.f + pc.timeMs / 70.f, 100)) * .01f)
                 * 2.f * M_PI * 10.f),
             sin((wangHash(floatBitsToUint(hit.pos.z)) / float(~0u) + wangHash(floatBitsToUint(normal.z)) / float(~0u)
                  + (mod(30.f + pc.timeMs / 70.f, 100)) * .01f)
                 * 2.f * M_PI * 10.f));

    // Visible normals are not uniformly distributed but proportional to projected
    // triangle area. A uniform perturbation changes that distribution, increasing
    // the average angle between normal and incoming ray, which shows as a
    // brightness difference when the light direction aligns with the view. To
    // preserve the density, normals with a higher probability perturb less. The
    // scale is empirical, not fitted to a measured normal distribution.
    float perturbationScale = (1.f - abs(dot(rayDirection, normal)));
    randomVector            = perturbationScale * normalize(randomVector);

    hit.nrm = f16vec3(normalize(hit.nrm + randomVector));
  }

  meshState.N     = f16vec3(hit.nrm);
  meshState.T     = f16vec3(tangent);
  meshState.B     = f16vec3(bitangent);
  meshState.Ng    = ((hit.surfaceFlags & HIT_FLAG_TERRAIN) != 0u) ? hit.nrm : hit.geonrm;
  meshState.tc[0] = hit.texCoord;
#ifndef USE_SIMPLE_GLTF_MATERIAL
  meshState.tc[1]    = hit.texCoord;
  meshState.isInside = false;
#endif

  vec4 texDiff = vec4(float(hit.texGrad), 0.0, 0.0, float(hit.texGrad));

  // Terrain takes its material from the material map; primary hits also swap
  // in the bedded-rock variant.
  uint32_t materialTypeStable = 0u;
  float    bedShade           = 0.0;
  if((hit.surfaceFlags & HIT_FLAG_TERRAIN) != 0u)
  {
    vec2     uv     = (hit.pos.xz - pc.terrainInstanceOffset) * pc.terrainPhysicalToTexture;
    uint32_t flatId = terrainHitMaterialId(hit, uv, materialTypeStable);
    if(scene.terrainMaterialLayout != 0)
    {
      TerrainMaterialLayout matLayout = addrLoad<TerrainMaterialLayout>(scene.terrainMaterialLayout);
      if(matLayout.materialCount > 0u)
      {
        // A steep face keeps the texel's variant index (terrainHitMaterialId);
        // rock's strata variant is placed only by the bedding field below.
        if(materialTypeStable == TERRAIN_TYPE_ROCK && flatId == matLayout.strataMaterialIds[TERRAIN_TYPE_ROCK])
          flatId = matLayout.defaultMaterialIds[TERRAIN_TYPE_ROCK];

        // Bedded rock: where the bedding field says "bed", swap the whole
        // variant, so albedo, normal, roughness, AO and relief change together.
        if(!isSecondaryRay && materialTypeStable == TERRAIN_TYPE_ROCK
           && matLayout.strataMaterialIds[TERRAIN_TYPE_ROCK] != 0xFFFFFFFFu && terrainRockIsBed(vec3(hit.pos), bedShade))
        {
          flatId = matLayout.strataMaterialIds[TERRAIN_TYPE_ROCK];
        }

        TerrainMaterialEntry entry = addrLoad<TerrainMaterialEntry>(matLayout.materialEntries, flatId);

        material = loadSceneMaterialSafe(scene, entry.materialIndex);
        if(pc.useTextures == 0)
          stripMaterialTextures(material);
      }
    }
  }

  // One evaluateMaterial call site for primary and secondary hits: inlined, it
  // is the largest part of the raygen.
  GltfShadeMaterial materialEval = material;
  // Primary terrain hits replace the normal with the triplanar one below, so
  // evaluateMaterial skips the normal map.
  if(!isSecondaryRay && (hit.surfaceFlags & HIT_FLAG_TERRAIN_TRIPLANAR) != 0u)
    materialEval.normalTexture.index = -1;
  PbrMaterial evalMat = evaluateMaterial(materialEval, meshState, texDiff);
  applyDiffuseTextureColorTransform(materialEval, evalMat);

  // Secondary bounces: skip expensive terrain features (triplanar normals,
  // bark blending, albedo map tinting) to reduce i-cache pressure.
  // The visual impact on indirect lighting is negligible.
  if(isSecondaryRay)
  {
    if((materialFlags & (MATERIAL_FLAG_LEAF | MATERIAL_FLAG_NEEDLE)) != 0)
      applyLeafCuticle(evalMat);

    if((hit.surfaceFlags & HIT_FLAG_TERRAIN) != 0u)
    {
      vec3 smoothN     = normalize(vec3(hit.nrm));
      vec3 shadeNormal = normalize(vec3(evalMat.N));
      if(dot(shadeNormal, smoothN) < 0.0f)
        evalMat.N = f16vec3(-shadeNormal);

      applyTerrainWaterSecondary(evalMat, (hit.pos.xz - pc.terrainInstanceOffset) * pc.terrainPhysicalToTexture);
    }

    applyHitOcclusion(evalMat, hit);
    orthonormalizeShadingFrame(evalMat);
    return evalMat;
  }

  // Reuse one primary-hit macro sample for color and material response.
  bool  hasTerrainMacroAlbedo = (hit.surfaceFlags & HIT_FLAG_TERRAIN) != 0u && pc.terrainHasAlbedoMap != 0u;
  vec3  terrainMacroAlbedo    = vec3(1.0, 1.0, 1.0);
  float terrainMacroLum       = 1.0;
  if(hasTerrainMacroAlbedo)
  {
    vec2 baseUv        = (hit.pos.xz - pc.terrainInstanceOffset) * pc.terrainPhysicalToTexture;
    baseUv             = clamp(baseUv, vec2(0.0, 0.0), vec2(1.0, 1.0));
    terrainMacroAlbedo = HEAP_PAIR_TEX_SAMPLE_2D(TERRAIN_ALBEDO_MAP, baseUv).rgb;
    terrainMacroLum    = terrainMacroRelativeLuminance(terrainMacroAlbedo, terrainMacroAlbedoAverageLuminance());
  }

  if((materialFlags & (MATERIAL_FLAG_LEAF | MATERIAL_FLAG_NEEDLE)) != 0)
  {
    applyLeafCuticle(evalMat);

    vec3 noiseSeed = hit.pos * 50.0;
    vec3 microNrm  = normalize(vec3(sin(noiseSeed.x + noiseSeed.z * 0.7), sin(noiseSeed.y + noiseSeed.x * 0.3), 1.0));
    vec3 leafN     = normalize(vec3(evalMat.N));
    evalMat.N      = f16vec3(normalize(leafN + microNrm * 0.04));
  }

  if((hit.surfaceFlags & HIT_FLAG_TERRAIN_TRIPLANAR) != 0u && isTexturePresent(material.normalTexture))
  {
    // Primary hits take the counter-rotated triplanar normal at every distance;
    // its mip follows the pixel footprint (terrainNormalLodFromDistance).
    vec3  smoothN     = normalize(vec3(hit.nrm));
    float detailScale = terrainMaterialDetailScale(smoothN, terrainMacroLum);
    float lod         = terrainNormalLodFromDistance(hit.pos, material.normalTexture);
    vec3 triplanarNormal = sampleTriplanarNormalLod(material.normalTexture, meshState, lod, material.normalTextureScale);
    if(dot(triplanarNormal, smoothN) < 0.0f)
      triplanarNormal = -triplanarNormal;
    // UDN transfer: extract rock detail by subtracting the smooth
    // heightfield normal (continuous, no threshold edges) and add
    // the detail onto a tessellation-aware base normal.
    vec3  normalMapDetail = (triplanarNormal - smoothN) * detailScale;
    vec3  dispGeo         = normalize(vec3(hit.geonrm));
    float tessCoarseness  = clamp(float(hit.ao), 0.0, 1.0);
    vec3  base            = normalize(mix(dispGeo, smoothN, tessCoarseness));
    triplanarNormal       = normalize(base + normalMapDetail);
    evalMat.N             = f16vec3(triplanarNormal);
    vec3 evalT            = normalize(vec3(evalMat.T));
    vec3 evalB            = normalize(cross(triplanarNormal, evalT));
    // Never 0: sign() of a perpendicular pair would zero the tangent frame.
    float bitangentSign = dot(vec3(meshState.B), evalB) < 0.0 ? -1.0 : 1.0;
    evalB               = evalB * bitangentSign;
    evalT               = normalize(cross(evalB, triplanarNormal) * bitangentSign);
    evalMat.T           = f16vec3(evalT);
    evalMat.B           = f16vec3(evalB);
  }

  if((hit.surfaceFlags & HIT_FLAG_TERRAIN) != 0u)
  {
    vec3 smoothN     = normalize(vec3(hit.nrm));
    vec3 shadeNormal = normalize(vec3(evalMat.N));
    if(dot(shadeNormal, smoothN) < 0.0f)
      evalMat.N = f16vec3(-shadeNormal);
  }

  if(hasTerrainMacroAlbedo)
  {
    float macroFar = smoothstep(TERRAIN_MACRO_FAR_LOD_MIN, TERRAIN_MACRO_FAR_LOD_MAX, terrainLod);
    // The aerial map is indexed by world XZ, so a vertical face samples a point
    // rather than an area: it returns whatever sits directly above or below, which
    // on a wooded slope is canopy.  That shows as green staining running down
    // cliffs, and the far-field ramp above would amplify it precisely where the
    // data is least valid.  Fade the macro commitment out as the surface
    // approaches vertical and let the tiled rock material carry those faces --
    // its variants already hold the large-scale variation the macro map was
    // standing in for.
    float macroUp   = clamp(abs(normalize(vec3(hit.nrm)).y), 0.0, 1.0);
    float macroFlat = smoothstep(0.25, 0.62, macroUp);
    macroFar *= macroFlat;
    float macroChroma = mix(TERRAIN_MACRO_CHROMA_STRENGTH, TERRAIN_MACRO_CHROMA_STRENGTH_FAR, macroFar) * macroFlat;
    float macroLumStr = mix(TERRAIN_MACRO_LUMINANCE_STRENGTH, TERRAIN_MACRO_LUMINANCE_STRENGTH_FAR, macroFar) * macroFlat;
    evalMat.baseColor =
        f16vec3(mixTerrainAlbedo(terrainMacroAlbedo, evalMat.baseColor, macroChroma, terrainMacroLum, macroLumStr));

    if(materialTypeStable == TERRAIN_TYPE_ROCK)
    {
      float rockMacro = terrainRockMacroField(hit.pos, vec3(hit.nrm), material.displacementTexture);
      // Value only, and slightly warm on the lit side: a cliff varies mostly in
      // tone, and pushing hue here just tints the whole face.
      float bedTone = 1.0 - TERRAIN_ROCK_BED_SHADE * max(bedShade, 0.0) + TERRAIN_ROCK_BED_LIT * max(-bedShade, 0.0);
      float tone    = (1.0 + rockMacro * 2.0 * TERRAIN_ROCK_MACRO_TINT) * bedTone;
      evalMat.baseColor = f16vec3(clamp(vec3(evalMat.baseColor) * vec3(tone, tone * 0.985, tone * 0.96), 0.0, 1.0));
    }

    // With an aerial albedo map, every terrain type gets the shared break-up
    // field (water reads as ground here, see terrainHitMaterialId); see
    // terrainBreakupResponse for how each one expresses it.
    bool isVegType = materialTypeStable >= TERRAIN_TYPE_LOW_VEGETATION && materialTypeStable <= TERRAIN_TYPE_HIGH_VEGETATION;
    float nearField = 1.0 - smoothstep(0.65, 1.0, terrainLod);
    vec3  surfColor = vec3(evalMat.baseColor);
    if(isVegType)
      surfColor = reduceTerrainVegetationGreen(surfColor, 0.65 * nearField);

    // How vegetated this spot actually looks, from the macro map rather than
    // from the terrain type -- see TERRAIN_VEG_CLUMP_GREEN_GAIN.  Most of what
    // reads as grass on these slopes is classified `ground`, so the
    // classification alone would miss it.
    float greenExcess = terrainMacroAlbedo.g - max(terrainMacroAlbedo.r, terrainMacroAlbedo.b);
    float cover = clamp(greenExcess / max(luminance(terrainMacroAlbedo), 1e-3) * TERRAIN_VEG_CLUMP_GREEN_GAIN, 0.0, 1.0);

    float valueAmount, reliefAmount, tintAmount;
    vec3  raisedTint;
    terrainBreakupResponse(materialTypeStable, cover, valueAmount, reliefAmount, raisedTint, tintAmount);

    vec2  clumpGrad = vec2(0.0, 0.0);
    float clump     = terrainGroundClumpD(vec3(hit.pos), terrainPixelWorld, clumpGrad);

    surfColor *= 1.0 + clump * valueAmount;
    surfColor = mix(surfColor, surfColor * raisedTint, max(clump, 0.0) * tintAmount);

    // Tilt the shading normal down-gradient, so tufts, clods, ruts and drifts
    // catch the sun on one side and shade on the other.  This is what the
    // albedo term alone cannot do: a color pattern stays put when the light
    // moves, and at distance the read comes from that shading, not the color.
    // Projected onto the surface so it perturbs the normal without ever
    // flipping it through the tangent plane.
    vec3 surfN   = normalize(vec3(evalMat.N));
    vec3 gradW   = vec3(clumpGrad.x, 0.0, clumpGrad.y);
    vec3 gradTan = gradW - surfN * dot(gradW, surfN);
    evalMat.N    = f16vec3(normalize(surfN - gradTan * reliefAmount));

    evalMat.baseColor = f16vec3(clamp(surfColor, 0.0, 1.0));
  }
  else
  {
    // The coarsest-mip average luminance is shared by the albedo tint and
    // the bark ground blend below; fetch it at most once per hit.
    float macroAvgLum = -1.0f;

    uint32_t instanceFlags = instanceIndexInfo.partitionIndex_flags >> 24;
    if((instanceFlags & INSTANCE_FLAG_TERRAIN_ALBEDO_TINT) != 0u && pc.terrainHasAlbedoMap != 0u)
    {
      vec2 baseUv        = (hit.pos.xz - pc.terrainInstanceOffset) * pc.terrainPhysicalToTexture;
      baseUv             = clamp(baseUv, vec2(0.0, 0.0), vec2(1.0, 1.0));
      vec3 terrainAlbedo = HEAP_PAIR_TEX_SAMPLE_2D(TERRAIN_ALBEDO_MAP, baseUv).rgb;
      macroAvgLum        = terrainMacroAlbedoAverageLuminance();
      float terrainLum   = terrainMacroRelativeLuminance(terrainAlbedo, macroAvgLum);
      // Chroma strength shared with the terrain itself.
      //
      // TERRAIN_ALBEDO_MAP is the aerial photo, which over vegetated ground is
      // mostly green.  The ground a stone actually sits on is the TILED
      // material, which can be warm road or rock the other way.  Terrain
      // commits to the aerial map at TERRAIN_MACRO_CHROMA_STRENGTH; pulling
      // objects to it any harder makes them greener than the ground around
      // them and they read as stuck on.  Scattered objects follow the
      // terrain's distance ramp too, and blend into the ground at their base
      // and as they fade (applyScatterGroundBlend).
      if(lod == INSTANCE_LOD_SCATTERED)
        applyScatterGroundBlend(evalMat, scene, hit, instanceIndexInfo, materialEval, baseUv, terrainAlbedo, terrainLum);
      else
        evalMat.baseColor = f16vec3(mixTerrainAlbedo(terrainAlbedo, evalMat.baseColor, TERRAIN_MACRO_CHROMA_STRENGTH,
                                                     terrainLum, TERRAIN_MACRO_LUMINANCE_STRENGTH));
    }

    if((materialFlags & MATERIAL_FLAG_BARK) != 0u && pc.terrainHasAlbedoMap != 0u && pc.plantBaseBlendHeight > 0.0f)
    {
      vec3 treeBase = vec3(instanceIndexInfo.previousTransform.c[0].w, instanceIndexInfo.previousTransform.c[1].w,
                           instanceIndexInfo.previousTransform.c[2].w);
      vec2 treeUv   = (treeBase.xz - pc.terrainInstanceOffset) * pc.terrainPhysicalToTexture;
      treeUv        = clamp(treeUv, vec2(0.0, 0.0), vec2(1.0, 1.0));

      float terrainHeight = HEAP_PAIR_TEX_SAMPLE_2D(TERRAIN_HEIGHT_MAP, treeUv).r * pc.terrainHeightScale;
      float heightAbove   = max(hit.pos.y - terrainHeight, 0.0);
      // Linear blend, so the slider means what its label says -- the height at
      // which the blend reaches zero.  A cubic falloff would already be down to
      // 12% at half the slider's height, spending a 0.5 m setting in the bottom
      // 10-15 cm.
      float t = 1.0 - clamp(heightAbove / pc.plantBaseBlendHeight, 0.0, 1.0);
      if(t > 0.001)
      {
        vec3 groundColor = HEAP_PAIR_TEX_SAMPLE_2D(TERRAIN_ALBEDO_MAP, treeUv).rgb;
        if(macroAvgLum < 0.0f)
          macroAvgLum = terrainMacroAlbedoAverageLuminance();
        float groundLum = terrainMacroRelativeLuminance(groundColor, macroAvgLum);
        evalMat.baseColor =
            f16vec3(mixTerrainAlbedo(groundColor, vec3(evalMat.baseColor), t, groundLum, TERRAIN_MACRO_LUMINANCE_STRENGTH * t));

        vec3 terrainN = normalize(terrainNormalFromHeight(treeUv));
        vec3 barkN    = normalize(vec3(evalMat.N));
        vec3 blendedN = normalize(mix(barkN, terrainN, t));
        evalMat.N     = f16vec3(blendedN);
        vec3 newT, newB;
        localOrthonormalBasis(blendedN, newT, newB);
        evalMat.T = f16vec3(newT);
        evalMat.B = f16vec3(newB);
      }
    }
  }

  // Authored water returned its own material above, so this is dry or standing-water terrain.
  if((hit.surfaceFlags & HIT_FLAG_TERRAIN) != 0u)
  {
    // Apply the adjustment in perceptual roughness space.
    float flatness            = clamp(abs(normalize(vec3(hit.nrm)).y), 0.0, 1.0);
    float macroDarkness       = clamp((1.0 - terrainMacroLum) / 0.3, -1.0, 1.0);
    float roughnessOffset     = 0.06 * (flatness - 0.5) + 0.04 * macroDarkness;
    vec2  perceptualRoughness = sqrt(clamp(vec2(evalMat.roughness), vec2(0.0, 0.0), vec2(1.0, 1.0)));
    perceptualRoughness       = clamp(perceptualRoughness + roughnessOffset, vec2(0.04, 0.04), vec2(1.0, 1.0));
    evalMat.roughness         = f16vec2(perceptualRoughness * perceptualRoughness);

    // Surface water. Last thing to touch the terrain material: it overrides the
    // normal frame where standing water levels the surface out, so it has to run
    // after the break-up field has finished with it.
    vec2              waterUv = (hit.pos.xz - pc.terrainInstanceOffset) * pc.terrainPhysicalToTexture;
    TerrainWaterField waterField =
        // Ng, not N. The only thing the field wants a normal for is deciding
        // whether this is ground that could hold water, and N carries the
        // material's normal map -- rock and gravel detail that resolves as the
        // camera closes in and tips it far enough to fail that test, which
        // would strip the water off in facets close to the surface. Ng is the
        // geometry: flat where the surface has been clamped to the water
        // plane, steep on a cliff.
        terrainWaterFieldAt(vec3(hit.pos), waterUv, normalize(vec3(evalMat.Ng)), terrainWaterPixelWorld);
    applyTerrainWater(evalMat, waterField, rayDirection);
  }
  applyHitOcclusion(evalMat, hit);
  orthonormalizeShadingFrame(evalMat);

  return evalMat;
}

#endif
