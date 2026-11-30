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

#ifndef RAYTRACE_TERRAIN_UTILS_H
#define RAYTRACE_TERRAIN_UTILS_H

// Closest-hit helpers for terrain ray-tracing. Counterpart of
// `shaders/forest/raytrace_forest_utils.h` for terrain hits, used by the
// terrain closest-hit shaders. Provides:
//
//   * stochastic material-map sampling (anisotropic kernel, per-frame
//     jitter) and material selection (terrainSelectMaterialIndex),
//   * displacement-aware normal reconstruction at the hit point: a
//     smooth heightmap / displaced normal blended with the per-triangle
//     face normal based on triangle world size (large triangles fade to
//     smooth normals to hide faceting; small triangles keep the face
//     normal because the tessellation density hides the artifacts),
//   * water-cell handling (force a flat-up normal and a fixed +X tangent),
//   * shadow-terminator-corrected hit position (a normal-disagreement-driven
//     bias along the smooth heightfield normal).
//
// TESS_QUANTIZED_BOX changes the math significantly: when set, vertex
// positions are dequantized inside getHitState and physical->world is
// pure translation, so tangents/normals are not run through a 3x3
// transform on that path.
//
// The TERRAIN_RT_FAST_DISP_NORMALS path looks the four material-map
// cells up once and shares them across the four central-difference
// taps; the `idxFoo == idxBar` comparisons in
// `terrainSampleDisplacedHeightWorldMultiFast` dedupe displacement
// samples when neighboring cells share a material, which is the common
// case.

#ifdef __cplusplus
#include "glm/glm.hpp"
#include "glm/common.hpp"
using namespace glm;

#endif

#include "forest_compat.h"
#include "misc_utils.h"
#include "renderer/raytrace_utils.h"
#include "terrain/terrain_shaderio.h"
#include "terrain/terrain_material_utils.h"
#include "terrain/terrain_tessellation.h"

#ifndef TERRAIN_TRIPLANAR_TWO_SCALE
#define TERRAIN_TRIPLANAR_TWO_SCALE 0
#endif

#ifndef TERRAIN_RT_FAST_DISP_NORMALS
#define TERRAIN_RT_FAST_DISP_NORMALS 0
#endif

// Terrain maps reach this header through the heap `texSlot, samSlot` pair
// macros of raytrace_common.h: TERRAIN_HEIGHT_MAP, TERRAIN_MATERIAL_MAP,
// TERRAIN_NORMAL_MAP, WATER_SURFACE_HEIGHT_MAP and MAT_EVAL_TEXTURE(idx).

uint32_t terrainMaterialIndexRaw(vec3 pos, vec2 uv)
{
  ivec2 texSize = terrainMaterialMapSize();
  vec2  texel   = vec2(1.0, 1.0) / vec2(texSize);

  // Stable kernel shape per world position
  uint32_t shapeSeed = xxhash32(uvec3(floatBitsToUint(pos.x), floatBitsToUint(pos.z), 0x9e3779b9u));
  float    axisA     = mix(0.75f, 1.25f, rand(shapeSeed));
  float    axisB     = mix(0.75f, 1.25f, rand(shapeSeed));
  float    rot       = rand(shapeSeed) * (2.0f * M_PI);

  // Per-frame sample within the kernel
  uint32_t sampleSeed = xxhash32(uvec3(floatBitsToUint(pos.x), floatBitsToUint(pos.z), pc.frameIndex));
  float    u1         = rand(sampleSeed);
  float    u2         = rand(sampleSeed);
  float    r          = sqrt(u1);
  float    t          = 2.0f * M_PI * u2;
  vec2     d          = r * vec2(cos(t), sin(t));

  // Anisotropic, rotated kernel
  vec2  a      = d * vec2(axisA, axisB);
  float c      = cos(rot);
  float s      = sin(rot);
  vec2  jitter = vec2(a.x * c - a.y * s, a.x * s + a.y * c);
  jitter       = clamp(jitter, vec2(-1.5, -1.5), vec2(1.5, 1.5)) * texel;

  return terrainMaterialMapSample(uv + jitter);
}

#if TERRAIN_RT_DISP_NORMALS
// Rock coarse octave, read at the mip the TESSELLATOR uses.  The sibling below
// samples at TERRAIN_DISP_SAMPLE_LOD (0) while the tessellator displaces from
// TERRAIN_TESS_DISP_SAMPLE_LOD (5); that mismatch is tolerable for the fine octaves,
// which barely move a vertex, but this one moves geometry by meters, so reading a
// sharper mip here would reconstruct a surface the geometry does not have.
float terrainSampleRockMacroDisplacement(vec3 worldPos, vec3 worldNormal, GltfTextureInfo tinfo)
{
  if(tinfo.index < 0)
    return 0.0;

  vec3 p   = worldPos * TERRAIN_DISP_ROCK_MACRO_SCALE;
  vec3 w   = terrainTriplanarWeights(normalize(worldNormal));
  vec2 uvX = terrainApplyUvTransform(p.zy, tinfo);
  vec2 uvY = terrainApplyUvTransform(p.xz, tinfo);
  vec2 uvZ = terrainApplyUvTransform(p.xy, tinfo);

  float h = terrainMatEvalSampleLod(tinfo.index, uvX, TERRAIN_TESS_DISP_SAMPLE_LOD).r * w.x
            + terrainMatEvalSampleLod(tinfo.index, uvY, TERRAIN_TESS_DISP_SAMPLE_LOD).r * w.y
            + terrainMatEvalSampleLod(tinfo.index, uvZ, TERRAIN_TESS_DISP_SAMPLE_LOD).r * w.z;
  return TERRAIN_DISP_BASE_SCALE * (h - 0.5f);
}

// terrainMatEvalSampleLod through a slot pair resolved once with _matEvalTextureSlot.
vec4 terrainSampleLodFromSlots(uvec2 slots, vec2 uv, float lod)
{
  return HEAP_PAIR_TEX_SAMPLE_LOD_2D(MAT_EVAL_TEXTURE_FROM_SLOTS(slots), uv, lod);
}

// Same octaves and normalization as the tessellator
// (terrainSampleTriplanarDisplacementMultiForGeometry): the geometry carries
// this displacement, so the normal rebuilt from it must too.
// TERRAIN_TRIPLANAR_TWO_SCALE thins only the normal-map triplanar.
float terrainSampleTriplanarDisplacementMultiScale(vec3 worldPos, vec3 worldNormal, GltfTextureInfo tinfo)
{
  if(tinfo.index < 0)
    return 0.0;

  vec3        w                        = terrainTriplanarWeights(normalize(worldNormal));
  const float DISP_TRIPLANAR_THRESHOLD = 0.01;
  w.x                                  = w.x > DISP_TRIPLANAR_THRESHOLD ? w.x : 0.0;
  w.y                                  = w.y > DISP_TRIPLANAR_THRESHOLD ? w.y : 0.0;
  w.z                                  = w.z > DISP_TRIPLANAR_THRESHOLD ? w.z : 0.0;
  w /= max(w.x + w.y + w.z, 1e-6);

  const uvec2 slots = _matEvalTextureSlot(uint(tinfo.index));

#if TERRAIN_DISP_USE_FINE
  vec3 p0 = worldPos * TERRAIN_DISP_MS_SCALE0;
#endif
  vec3 p1 = worldPos * TERRAIN_DISP_MS_SCALE1;
  vec3 p2 = worldPos * TERRAIN_DISP_MS_SCALE2;

#if TERRAIN_DISP_USE_FINE
  float h0 = 0.0;
#endif
  float h1 = 0.0;
  float h2 = 0.0;

  if(w.x > 0.0)
  {
#if TERRAIN_DISP_USE_FINE
    h0 += terrainSampleLodFromSlots(slots, terrainApplyUvTransform(p0.zy, tinfo), TERRAIN_DISP_SAMPLE_LOD).r * w.x;
#endif
    h1 += terrainSampleLodFromSlots(slots, terrainApplyUvTransform(p1.zy, tinfo), TERRAIN_DISP_SAMPLE_LOD).r * w.x;
    h2 += terrainSampleLodFromSlots(slots, terrainApplyUvTransform(p2.zy, tinfo), TERRAIN_DISP_SAMPLE_LOD).r * w.x;
  }
  if(w.y > 0.0)
  {
#if TERRAIN_DISP_USE_FINE
    h0 += terrainSampleLodFromSlots(slots, terrainApplyUvTransform(p0.xz, tinfo), TERRAIN_DISP_SAMPLE_LOD).r * w.y;
#endif
    h1 += terrainSampleLodFromSlots(slots, terrainApplyUvTransform(p1.xz, tinfo), TERRAIN_DISP_SAMPLE_LOD).r * w.y;
    h2 += terrainSampleLodFromSlots(slots, terrainApplyUvTransform(p2.xz, tinfo), TERRAIN_DISP_SAMPLE_LOD).r * w.y;
  }
  if(w.z > 0.0)
  {
#if TERRAIN_DISP_USE_FINE
    h0 += terrainSampleLodFromSlots(slots, terrainApplyUvTransform(p0.xy, tinfo), TERRAIN_DISP_SAMPLE_LOD).r * w.z;
#endif
    h1 += terrainSampleLodFromSlots(slots, terrainApplyUvTransform(p1.xy, tinfo), TERRAIN_DISP_SAMPLE_LOD).r * w.z;
    h2 += terrainSampleLodFromSlots(slots, terrainApplyUvTransform(p2.xy, tinfo), TERRAIN_DISP_SAMPLE_LOD).r * w.z;
  }

#if TERRAIN_DISP_USE_FINE
  float hsum = (h0 - 0.5) * TERRAIN_DISP_MS_WEIGHT0 + (h1 - 0.5) * TERRAIN_DISP_MS_WEIGHT1 + (h2 - 0.5) * TERRAIN_DISP_MS_WEIGHT2;
  float wsum = TERRAIN_DISP_MS_WEIGHT0 + TERRAIN_DISP_MS_WEIGHT1 + TERRAIN_DISP_MS_WEIGHT2;
#else
  float hsum = (h1 - 0.5) * TERRAIN_DISP_MS_WEIGHT1 + (h2 - 0.5) * TERRAIN_DISP_MS_WEIGHT2;
  float wsum = TERRAIN_DISP_MS_WEIGHT1 + TERRAIN_DISP_MS_WEIGHT2;
#endif
  return TERRAIN_DISP_BASE_SCALE * hsum / max(wsum, 1e-6);
}

uint32_t terrainSelectMaterialIndexStableByType(uint32_t materialType, uint32_t baseMaterialIndex)
{
  materialType = min(materialType, uint32_t(TERRAIN_TYPE_COUNT - 1));
  Scene s      = addrLoad<Scene>(pc.scene);
  if(s.terrainMaterialLayout == 0)
    return baseMaterialIndex + materialType;

  TerrainMaterialLayout matLayout = addrLoad<TerrainMaterialLayout>(s.terrainMaterialLayout);
  uint32_t              flatId    = terrainDefaultMaterialId(s.terrainMaterialLayout, materialType);
  TerrainMaterialEntry  entry     = addrLoad<TerrainMaterialEntry>(matLayout.materialEntries, flatId);
  return safeSceneMaterialIndex(s, entry.materialIndex);
}

float terrainSampleTriplanarDisplacementMulti(vec3 worldPos, vec3 worldNormal, vec2 physicalToTexture, uint32_t baseMaterialIndex)
{
  Scene    s  = addrLoad<Scene>(pc.scene);
  vec2     uv = worldPos.xz * physicalToTexture;
  vec2     fracUV;
  uvec4    types    = terrainMaterialQuadTypes(uv, fracUV);
  uint32_t baseType = types.x;
  uint32_t typePosX = types.y;
  uint32_t typePosY = types.z;
  uint32_t typeDiag = types.w;

  uint32_t baseId = terrainSelectMaterialIndexStableByType(baseType, baseMaterialIndex);
  uint32_t idPosX = terrainSelectMaterialIndexStableByType(typePosX, baseMaterialIndex);
  uint32_t idPosY = terrainSelectMaterialIndexStableByType(typePosY, baseMaterialIndex);
  uint32_t idDiag = terrainSelectMaterialIndexStableByType(typeDiag, baseMaterialIndex);

  GltfShadeMaterial matBase = addrLoad<GltfShadeMaterial>(s.materials, baseId);
  GltfShadeMaterial matPosX = addrLoad<GltfShadeMaterial>(s.materials, idPosX);
  GltfShadeMaterial matPosY = addrLoad<GltfShadeMaterial>(s.materials, idPosY);
  GltfShadeMaterial matDiag = addrLoad<GltfShadeMaterial>(s.materials, idDiag);

  float dispBase = (baseType == TERRAIN_TYPE_WATER) ?
                       0.0 :
                       terrainSampleTriplanarDisplacementMultiScale(worldPos, worldNormal, matBase.displacementTexture);
  float dispPosX = (typePosX == TERRAIN_TYPE_WATER) ?
                       0.0 :
                       terrainSampleTriplanarDisplacementMultiScale(worldPos, worldNormal, matPosX.displacementTexture);
  float dispPosY = (typePosY == TERRAIN_TYPE_WATER) ?
                       0.0 :
                       terrainSampleTriplanarDisplacementMultiScale(worldPos, worldNormal, matPosY.displacementTexture);
  float dispDiag = (typeDiag == TERRAIN_TYPE_WATER) ?
                       0.0 :
                       terrainSampleTriplanarDisplacementMultiScale(worldPos, worldNormal, matDiag.displacementTexture);

  // Must match the tessellator: the geometry carries this gain, so shading that
  // reconstructs the surface without it lands on a different surface.  The
  // constant guard folds away when the octave is switched off.
  if(TERRAIN_DISP_ROCK_MACRO_GAIN > 0.0f)
  {
    float upAbs = abs(normalize(worldNormal).y);
    dispBase += terrainDispMacroGain(baseType, upAbs)
                * terrainSampleRockMacroDisplacement(worldPos, worldNormal, matBase.displacementTexture);
    dispPosX += terrainDispMacroGain(typePosX, upAbs)
                * terrainSampleRockMacroDisplacement(worldPos, worldNormal, matPosX.displacementTexture);
    dispPosY += terrainDispMacroGain(typePosY, upAbs)
                * terrainSampleRockMacroDisplacement(worldPos, worldNormal, matPosY.displacementTexture);
    dispDiag += terrainDispMacroGain(typeDiag, upAbs)
                * terrainSampleRockMacroDisplacement(worldPos, worldNormal, matDiag.displacementTexture);
  }

  float dispX0 = mix(dispBase, dispPosX, fracUV.x);
  float dispX1 = mix(dispPosY, dispDiag, fracUV.x);
  return terrainWaterDisplacementGain(uv, worldPos.y) * mix(dispX0, dispX1, fracUV.y);
}

// Frame constants of the water clamp and the water-level texture's heap slots,
// read once per normal reconstruction rather than at each of its height taps.
// The reconstruction's `worldXZ` arguments are terrain-local (the vertex frame,
// origin at the terrain corner); the wave adds instanceOffset to reach world XZ.
struct TerrainRtWaterClampInputs
{
  uvec2    levelSlots;
  uint64_t sources;
  uint32_t sourceCount;
  vec2     viewXZ;
  uint64_t windVelocity;
  uvec2    windResolution;
  uvec2    windGridSize;
  vec2     instanceOffset;
};

TerrainRtWaterClampInputs terrainRtWaterClampInputs(TerrainGeometry geometry)
{
  TerrainRtWaterClampInputs w;
  w.levelSlots     = uvec2(RTB.waterSurfaceTexSlot, RTB.waterSurfaceSamplerSlot);
  w.sources        = FRAME_INFO.windEmitters;
  w.sourceCount    = FRAME_INFO.windEmitterCount;
  w.viewXZ         = FRAME_INFO.viewPos.xz;
  w.windVelocity   = FRAME_INFO.windVelocity;
  w.windResolution = FRAME_INFO.windResolution;
  w.windGridSize   = FRAME_INFO.windGridSize;
  w.instanceOffset = geometry.instanceOffset;
  return w;
}

// terrainWaterLevel with the slots resolved by terrainRtWaterClampInputs.
float terrainRtWaterLevel(vec2 uv, TerrainRtWaterClampInputs w)
{
  return HEAP_TEX_SAMPLE_2D(w.levelSlots.x, w.levelSlots.y, uv).r;
}

// The wave at world XZ, where the tessellator evaluates it.
float terrainRtWaterClampToLevel(float surfaceY, float level, vec2 localXZ, TerrainRtWaterClampInputs w)
{
  return terrainWaterClampToLevel(surfaceY, level, localXZ + w.instanceOffset, pc.timeMs, w.sources, w.sourceCount,
                                  w.viewXZ, w.windVelocity, w.windResolution, w.windGridSize);
}

float terrainSampleDisplacedHeightWorldMulti(vec2 worldXZ, TerrainGeometry geometry, TerrainRtWaterClampInputs water)
{
  vec2  uv         = worldXZ * geometry.physicalToTexture;
  float baseHeight = geometry.heightScale * terrainHeightMapSample(uv);
  vec3  baseNormal = terrainHeightmapNormal(uv, geometry.physicalToTexture, geometry.heightScale);

  vec3 worldPos = vec3(worldXZ.x, baseHeight, worldXZ.y);
  float disp = terrainSampleTriplanarDisplacementMulti(worldPos, baseNormal, geometry.physicalToTexture, geometry.materialBaseIndex);
  // Same clamp the tessellator applies, or the reconstructed normal describes a
  // surface the geometry does not have.
  return terrainRtWaterClampToLevel(baseHeight + disp, terrainRtWaterLevel(uv, water), worldXZ, water);
}

// Applies the tessellator's water displacement gain and water clamp to a reconstructed displacement.
float terrainRtFinishDisplacedHeight(float baseHeight, float disp, vec2 uv, vec2 worldXZ, TerrainRtWaterClampInputs water)
{
  float level = terrainRtWaterLevel(uv, water);
  return terrainRtWaterClampToLevel(baseHeight + terrainWaterDisplacementGainAtLevel(level, baseHeight) * disp, level, worldXZ, water);
}

float terrainSampleDisplacedHeightWorldMultiFast(vec2                      worldXZ,
                                                 TerrainGeometry           geometry,
                                                 vec3                      sharedNormal,
                                                 GltfShadeMaterial         matBase,
                                                 GltfShadeMaterial         matPosX,
                                                 GltfShadeMaterial         matPosY,
                                                 GltfShadeMaterial         matDiag,
                                                 vec2                      fracUV,
                                                 uvec4                     cellTypes,
                                                 TerrainRtWaterClampInputs water)
{
  vec2  uv         = worldXZ * geometry.physicalToTexture;
  float baseHeight = geometry.heightScale * terrainHeightMapSample(uv);

  bool waterBase = (cellTypes.x == TERRAIN_TYPE_WATER);
  bool waterPosX = (cellTypes.y == TERRAIN_TYPE_WATER);
  bool waterPosY = (cellTypes.z == TERRAIN_TYPE_WATER);
  bool waterDiag = (cellTypes.w == TERRAIN_TYPE_WATER);

  if(waterBase && waterPosX && waterPosY && waterDiag)
    return terrainRtFinishDisplacedHeight(baseHeight, 0.0, uv, worldXZ, water);

  vec3 worldPos = vec3(worldXZ.x, baseHeight, worldXZ.y);

  int32_t idxBase = waterBase ? -1 : matBase.displacementTexture.index;
  int32_t idxPosX = waterPosX ? -1 : matPosX.displacementTexture.index;
  int32_t idxPosY = waterPosY ? -1 : matPosY.displacementTexture.index;
  int32_t idxDiag = waterDiag ? -1 : matDiag.displacementTexture.index;

  float dispBase = 0.0;
  if(idxBase >= 0)
    dispBase = terrainSampleTriplanarDisplacementMultiScale(worldPos, sharedNormal, matBase.displacementTexture);

  float dispPosX = 0.0;
  if(idxPosX == idxBase)
    dispPosX = dispBase;
  else if(idxPosX >= 0)
    dispPosX = terrainSampleTriplanarDisplacementMultiScale(worldPos, sharedNormal, matPosX.displacementTexture);

  float dispPosY = 0.0;
  if(idxPosY == idxBase)
    dispPosY = dispBase;
  else if(idxPosY == idxPosX)
    dispPosY = dispPosX;
  else if(idxPosY >= 0)
    dispPosY = terrainSampleTriplanarDisplacementMultiScale(worldPos, sharedNormal, matPosY.displacementTexture);

  float dispDiag = 0.0;
  if(idxDiag == idxBase)
    dispDiag = dispBase;
  else if(idxDiag == idxPosX)
    dispDiag = dispPosX;
  else if(idxDiag == idxPosY)
    dispDiag = dispPosY;
  else if(idxDiag >= 0)
    dispDiag = terrainSampleTriplanarDisplacementMultiScale(worldPos, sharedNormal, matDiag.displacementTexture);

  // Same per-corner gain as the tessellator and the sibling reconstruction above.
  if(TERRAIN_DISP_ROCK_MACRO_GAIN > 0.0f)
  {
    float upAbs2 = abs(normalize(sharedNormal).y);
    dispBase += terrainDispMacroGain(cellTypes.x, upAbs2)
                * terrainSampleRockMacroDisplacement(worldPos, sharedNormal, matBase.displacementTexture);
    dispPosX += terrainDispMacroGain(cellTypes.y, upAbs2)
                * terrainSampleRockMacroDisplacement(worldPos, sharedNormal, matPosX.displacementTexture);
    dispPosY += terrainDispMacroGain(cellTypes.z, upAbs2)
                * terrainSampleRockMacroDisplacement(worldPos, sharedNormal, matPosY.displacementTexture);
    dispDiag += terrainDispMacroGain(cellTypes.w, upAbs2)
                * terrainSampleRockMacroDisplacement(worldPos, sharedNormal, matDiag.displacementTexture);
  }

  float dispX0 = mix(dispBase, dispPosX, fracUV.x);
  float dispX1 = mix(dispPosY, dispDiag, fracUV.x);
  return terrainRtFinishDisplacedHeight(baseHeight, mix(dispX0, dispX1, fracUV.y), uv, worldXZ, water);
}

vec3 terrainNormalFromDisplacedHeightWorldMulti(vec2 worldXZ, TerrainGeometry geometry)
{
  vec2  texel      = vec2(1.0, 1.0) / vec2(terrainHeightMapSize());
  float worldStepX = texel.x / max(geometry.physicalToTexture.x, 1e-6);
  float worldStepZ = texel.y / max(geometry.physicalToTexture.y, 1e-6);

  float stepX = max(1e-4, worldStepX);
  float stepZ = max(1e-4, worldStepZ);

  const TerrainRtWaterClampInputs water = terrainRtWaterClampInputs(geometry);

#if TERRAIN_RT_FAST_DISP_NORMALS
  vec2  uv = worldXZ * geometry.physicalToTexture;
  vec2  fracUV;
  uvec4 cellTypes = terrainMaterialQuadTypes(uv, fracUV);

  uint32_t baseId = terrainSelectMaterialIndexStableByType(cellTypes.x, geometry.materialBaseIndex);
  uint32_t idPosX = terrainSelectMaterialIndexStableByType(cellTypes.y, geometry.materialBaseIndex);
  uint32_t idPosY = terrainSelectMaterialIndexStableByType(cellTypes.z, geometry.materialBaseIndex);
  uint32_t idDiag = terrainSelectMaterialIndexStableByType(cellTypes.w, geometry.materialBaseIndex);

  Scene             s       = addrLoad<Scene>(pc.scene);
  GltfShadeMaterial matBase = addrLoad<GltfShadeMaterial>(s.materials, baseId);
  GltfShadeMaterial matPosX = addrLoad<GltfShadeMaterial>(s.materials, idPosX);
  GltfShadeMaterial matPosY = addrLoad<GltfShadeMaterial>(s.materials, idPosY);
  GltfShadeMaterial matDiag = addrLoad<GltfShadeMaterial>(s.materials, idDiag);

  vec3 centerNormal = terrainHeightmapNormal(uv, geometry.physicalToTexture, geometry.heightScale);

  float hL = terrainSampleDisplacedHeightWorldMultiFast(worldXZ - vec2(stepX, 0.0), geometry, centerNormal, matBase,
                                                        matPosX, matPosY, matDiag, fracUV, cellTypes, water);
  float hR = terrainSampleDisplacedHeightWorldMultiFast(worldXZ + vec2(stepX, 0.0), geometry, centerNormal, matBase,
                                                        matPosX, matPosY, matDiag, fracUV, cellTypes, water);
  float hD = terrainSampleDisplacedHeightWorldMultiFast(worldXZ - vec2(0.0, stepZ), geometry, centerNormal, matBase,
                                                        matPosX, matPosY, matDiag, fracUV, cellTypes, water);
  float hU = terrainSampleDisplacedHeightWorldMultiFast(worldXZ + vec2(0.0, stepZ), geometry, centerNormal, matBase,
                                                        matPosX, matPosY, matDiag, fracUV, cellTypes, water);
#else
  float hL = terrainSampleDisplacedHeightWorldMulti(worldXZ - vec2(stepX, 0.0), geometry, water);
  float hR = terrainSampleDisplacedHeightWorldMulti(worldXZ + vec2(stepX, 0.0), geometry, water);
  float hD = terrainSampleDisplacedHeightWorldMulti(worldXZ - vec2(0.0, stepZ), geometry, water);
  float hU = terrainSampleDisplacedHeightWorldMulti(worldXZ + vec2(0.0, stepZ), geometry, water);
#endif

  float dHdX = (hR - hL) / max(2.0 * stepX, 1e-6);
  float dHdZ = (hU - hD) / max(2.0 * stepZ, 1e-6);
  return terrainNormalFromHeightGradient(dHdX, dHdZ);
}

#endif

// Return hit position and normal in world space
HitState getHitState(int32_t meshID, vec3 barycentrics, uint32_t instanceID, bool needPreviousPosition)
{
  Scene           scene    = addrLoad<Scene>(pc.scene);
  TerrainGeometry geometry = addrLoad<TerrainGeometry>(scene.terrainGeometries, meshID);

  HitState hit = (HitState)0;

  vec3 pos0, pos1, pos2;
  vec2 texCoord0, texCoord1, texCoord2;

  // Terrain keeps no vertex buffer for the hit shaders, so positions come from
  // the position fetch, which needs Shader Model 6.10. FOREST_NO_TRIFETCH
  // covers only the forest vertex buffers.
#if FOREST_HAS_SM_6_10
  pos0 = TriangleObjectPositions().p0;
  pos1 = TriangleObjectPositions().p1;
  pos2 = TriangleObjectPositions().p2;
#else
  // Without cluster support there are no cluster acceleration structures, so no terrain
  // hit reaches this; the zeros only keep the shader compiling.
  pos0 = vec3(0.0, 0.0, 0.0);
  pos1 = vec3(0.0, 0.0, 0.0);
  pos2 = vec3(0.0, 0.0, 0.0);
#endif

  mat4x3 objectToWorld = mat4x3FromObjectToWorld();

  vec3 objSpacePosition = pos0 * barycentrics.x + pos1 * barycentrics.y + pos2 * barycentrics.z;
  hit.pos               = matrixMultiplyFma(objectToWorld, vec4(objSpacePosition, 1.0));

  hit.hitT = RayTCurrent();

#if TESS_QUANTIZED_BOX
  pos0 = (pos0 - 0.5) * geometry.boxScale;
  pos1 = (pos1 - 0.5) * geometry.boxScale;
  pos2 = (pos2 - 0.5) * geometry.boxScale;
#endif

  texCoord0 = pos0.xz * geometry.physicalToTexture;
  texCoord1 = pos1.xz * geometry.physicalToTexture;
  texCoord2 = pos2.xz * geometry.physicalToTexture;

  vec3 position = pos0 * barycentrics.x + pos1 * barycentrics.y + pos2 * barycentrics.z;

  // Analytical ray differentials for texture LOD selection.
  // Terrain UVs are derived from world-space XZ positions, so the pixel
  // footprint in world space directly serves as the UV gradient.
  hit.texGrad = float16_t(textureWorldFootprintAtHit(RayTCurrent(), needPreviousPosition));

  if(needPreviousPosition)
  {
    // The water's own motion is left out: the swell moves sub-pixel per frame, the ripples
    // animate shading on still geometry, and per-pixel wave motion vectors would send
    // neighboring pixels to different places in the history and lose detail.
    hit.worldspaceMotion =
        hit.pos
        - matrixMultiplyFma(addrLoad<PerInstanceIndexMetadata>(scene.perInstanceIndexMetadata, instanceID).previousTransform,
                            vec4(objSpacePosition, 1.f));
  }

  // Tangent from the UV parameterization.
  vec3 edge1 = pos1 - pos0;
  vec3 edge2 = pos2 - pos0;

  const vec2 deltaUV1 = texCoord1 - texCoord0;
  const vec2 deltaUV2 = texCoord2 - texCoord0;

  // Geometric normal from the actual (already displaced) triangle. The length is
  // tested before normalizing: a degenerate cross product normalizes to NaN.
  vec3 geoNormal = cross(edge1, edge2);
  geoNormal      = (dot(geoNormal, geoNormal) > 1e-20) ? normalize(geoNormal) : vec3(0.0, 1.0, 0.0);

  // Only the sign of the UV determinant survives normalize(), so it is applied
  // as a sign (terrain UV deltas are tiny). Degenerate UVs fall back to the X
  // axis projected onto the normal plane.
  const float uvDet = deltaUV1.x * deltaUV2.y - deltaUV2.x * deltaUV1.y;
  vec3 geoTangent   = (uvDet != 0.0) ? (deltaUV2.y * edge1 - deltaUV1.y * edge2) * sign(uvDet) : vec3(0.0, 0.0, 0.0);
  if(dot(geoTangent, geoTangent) > 1e-20)
  {
    geoTangent = normalize(geoTangent);
  }
  else
  {
    vec3 axis  = (abs(geoNormal.x) < 0.9) ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0);
    geoTangent = normalize(axis - geoNormal * dot(axis, geoNormal));
  }

  // Smooth geometric normal that retains displacement detail even when
  // tessellation is coarse.  Without this, distant terrain loses the rocky
  // cliff lighting and pops flat when tessellation coarsens.
#if TERRAIN_RT_DISP_NORMALS
  // Derive from the fully-displaced height field at the hit point so that
  // material displacement (cliff rocks, etc.) is reflected in the normal.
  vec3 smoothGeom = terrainNormalFromDisplacedHeightWorldMulti(position.xz, geometry);
#else
  vec3 smoothGeom;
  if(pc.terrainHasNormalMap != 0u)
  {
    // Use the precomputed terrain normal map (5x5 kernel, BC5 with mipmaps)
    // for a smoother, higher-quality normal than runtime heightmap gradients.
    smoothGeom = terrainDecodeNormalMap(position.xz * geometry.physicalToTexture);
  }
  else
  {
    vec2  uvScale = geometry.physicalToTexture;
    float hScale  = geometry.heightScale;
    smoothGeom    = normalize(terrainHeightmapNormal(pos0.xz * uvScale, uvScale, hScale) * barycentrics.x
                              + terrainHeightmapNormal(pos1.xz * uvScale, uvScale, hScale) * barycentrics.y
                              + terrainHeightmapNormal(pos2.xz * uvScale, uvScale, hScale) * barycentrics.z);
  }
#endif

#if TESS_QUANTIZED_BOX
  // After dequantization, edges and normals are in physical space.
  // Physical-to-world is a pure translation, so no 3x3 transform needed.
  vec3 worldTangent    = geoTangent;
  vec3 worldFaceNormal = geoNormal;
#else
  mat4x3 worldToObject   = mat4x3FromWorldToObject();
  vec3   worldTangent    = mulMV(mat3Cols(objectToWorld.c[0], objectToWorld.c[1], objectToWorld.c[2]), geoTangent);
  vec3   worldFaceNormal = normalize(vec3(dot(geoNormal, worldToObject.c[0]), dot(geoNormal, worldToObject.c[1]),
                                          dot(geoNormal, worldToObject.c[2])));
#endif
  // Orient the face normal to match the smooth heightfield-derived normal.
  // The smooth normal always points "outward" from the terrain surface
  // (Y >= 0 enforced by the gradient computation).  Using it as reference
  // instead of the ray direction avoids a discontinuity on steep cliff faces
  // where dot(faceNormal, rayDir) crosses zero between adjacent triangles,
  // causing half the triangles to flip and creating bright diamond artifacts.
  if(dot(worldFaceNormal, smoothGeom) < 0.0)
    worldFaceNormal = -worldFaceNormal;

  // Blend face normal (displacement-accurate but per-triangle / faceted) with
  // the smooth displacement-aware normal based on the triangle's world-space size.
  // Large triangles (low tessellation, at distance) fade to smooth normals to
  // hide faceting; small triangles (high tessellation, up close) keep the face
  // normal because the triangle density hides the per-triangle artifacts.
  float triSize        = max(length(edge1), length(edge2));
  float cellSize       = max(geometry.gridToPhysical.x, geometry.gridToPhysical.y);
  float smoothBlend    = smoothstep(cellSize * 0.04, cellSize * 0.3, triSize);
  vec3  worldGeoNormal = normalize(mix(worldFaceNormal, smoothGeom, smoothBlend));

  worldTangent   = normalize(worldTangent);
  worldGeoNormal = normalize(worldGeoNormal);

  vec3 worldNormal;  // shading normal
  vec3 smoothGeoNormal;
  vec3 waterNormal     = vec3(0.0, 1.0, 0.0);
  vec2 waterFlowDir    = vec2(1.0, 0.0);
  bool useWaterNormal  = false;
  // How much the baked standing-water field levels this point out, 0..1. Kept
  // separate from useWaterNormal above, which belongs to authored water.
  float pondLeveling = 0.0;

  {
    vec2 uv = position.xz * geometry.physicalToTexture;

    // Encode tessellation coarseness into hit.ao so that getHitMaterial()
    // can exaggerate the material occlusion on flat, far-field triangles.
    // triSize / cellSize → 0 for highly-tessellated (close), 1 for the base grid (far).
    float tessCoarseness = smoothstep(cellSize * 0.05, cellSize * 0.8, triSize);
    hit.ao               = float16_t(tessCoarseness);

    // Shading normal = displacement-aware smooth normal.  This is continuous
    // across triangles (no diamond artifacts) and includes the cliff rock
    // shape from terrainNormalFromDisplacedHeightWorldMulti.  The fine
    // normal map detail is added later via UDN transfer in getHitMaterial(),
    // using this same smooth normal (hit.nrm) as reference so the coarse
    // displacement features already in smoothGeom aren't double-counted.
    smoothGeoNormal = smoothGeom;
    worldNormal     = smoothGeom;

    // Stochastic material lookup: the jittered sample decides the material for
    // this pixel, including whether it is water.  At water/ground boundaries the
    // jitter lands on different texels each frame, and the denoiser blends them
    // into a smooth transition -- same mechanism as every other material edge.
    uint32_t materialRaw = terrainMaterialIndexRaw(hit.pos, uv);
    bool     isWaterCell = (terrainDecodeType(materialRaw) == TERRAIN_TYPE_WATER);

    hit.materialIndex = terrainSelectMaterialIndex(scene, materialRaw, geometry.materialBaseIndex);

    // XZ texture coordinates: +v is world +Z, the direction the terrain normal
    // maps' green points (as the triplanar path reads them), so the
    // computed bitangent (-Z on flat ground) is flipped like a mirrored shell.
    hit.surfaceFlags = uint16_t(HIT_FLAG_TERRAIN_TRIPLANAR | HIT_FLAG_TERRAIN | HIT_FLAG_MIRRORED_UV);

    // Shadow-terminator mitigation (normal-disagreement shadow bias) is
    // applied below.

    if(isWaterCell)
    {
      hit.surfaceFlags |= uint16_t(HIT_FLAG_TERRAIN_WATER);
      waterNormal    = vec3(0.0, 1.0, 0.0);
      waterFlowDir   = vec2(1.0, 0.0);
      useWaterNormal = true;
    }

    // The baked standing-water field (terraingen::bakeTerrainWaterField) levels
    // the hit normal too: it never sets the water terrain type, and the path
    // tracer offsets rays and samples the environment along hit.nrm, which
    // applyTerrainWater's evalMat.N does not change. HIT_FLAG_TERRAIN_WATER stays
    // unset: it would swap in the authored-water material and skip
    // applyTerrainWater; STANDING_WATER gives the bounce the water treatment.
    {
      float bedY    = geometry.heightScale * terrainHeightMapSample(uv);
      float level   = terrainWaterLevel(uv);
      pondLeveling  = smoothstep(0.0, TERRAIN_WATER_NORMAL_FEATHER, level - bedY);
      // A mound standing proud of the surface keeps its own normal, the same
      // test the shading uses to decide the water is not covering it.
      pondLeveling *= 1.0 - smoothstep(0.0, 0.06, hit.pos.y - (level + TERRAIN_WATER_NORMAL_OVERHANG));
      // Only once the surface is wholly water's.  On the rim below that the
      // material still blends the ground's normal into the mirror, and a
      // mirror draw about a tilted normal aborts into the sky fallback.
      if(pondLeveling > 0.99)
        hit.surfaceFlags |= uint16_t(HIT_FLAG_TERRAIN_STANDING_WATER);
    }

    hit.texCoord = position.xz;
  }

  // Compute shadow-corrected position for terminator mitigation.
  // Terrain uses heightmap-derived normals which can differ significantly from
  // the triangle's geometric normal, especially on steep slopes and cliffs.
  // This causes harsh shadow lines along triangle edges (the "shadow terminator" artifact).
  // We use a terrain-specific offset that accounts for the normal disagreement.
  vec3 finalNormal     = worldNormal;
  vec3 finalGeoNormal  = worldGeoNormal;
  vec3 shadowGeoNormal = smoothGeoNormal;
  vec3 finalTangent    = worldTangent;
  if(useWaterNormal)
  {
    finalNormal      = waterNormal;
    finalGeoNormal   = waterNormal;
    vec3 flowTangent = normalize(vec3(waterFlowDir.x, 0.0, waterFlowDir.y));
    flowTangent      = normalize(flowTangent - waterNormal * dot(flowTangent, waterNormal));
    finalTangent     = flowTangent;
  }

  // Level the normal towards vertical over standing water. A blend rather than a
  // switch, so the waterline does not step.
  if(!useWaterNormal && pondLeveling > 0.0)
  {
    finalNormal    = normalize(mix(finalNormal, vec3(0.0, 1.0, 0.0), pondLeveling));
    finalGeoNormal = normalize(mix(finalGeoNormal, vec3(0.0, 1.0, 0.0), pondLeveling));
    finalTangent   = finalTangent - finalNormal * dot(finalTangent, finalNormal);
    finalTangent   = (dot(finalTangent, finalTangent) > 1e-8) ? normalize(finalTangent) :
                                                                normalize(cross(finalNormal, vec3(1.0, 0.0, 0.0)));
  }

  vec3 shadowPos = hit.pos;
  if(!useWaterNormal && pondLeveling < 0.5)
  {
    // Reduce terminator artifacts without overly biasing gentle slopes
    float normalDisagree = clamp(1.0 - dot(normalize(finalNormal), normalize(finalGeoNormal)), 0.0, 1.0);
    float shadowBias     = max(5e-6, cellSize * mix(0.0002, 0.0012, normalDisagree));
    shadowPos += shadowGeoNormal * shadowBias;
  }
  hit.shadowOffset = f16vec3(shadowPos - hit.pos);

  hit.geonrm = f16vec3(finalGeoNormal);
  hit.nrm    = f16vec3(finalNormal);
  hit.tan    = f16vec3(finalTangent);
  return hit;
}

#endif
