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

// Runtime tessellation helper bundle, included by every terrain compute
// shader that needs to decide how finely to subdivide. Exposes
// terrainViewDistance, terrainFrustumFactor, terrainTessFactor (the
// metric driving terrain_coarse_lod / terrain_fine_lod /
// terrain_triangle_split), terrainWorldPosition / terrainSampleHeightMap
// (heightmap plus stamp heights), the heightmap-gradient normal and the
// multi-scale triplanar displacement the instantiate passes build vertices
// from. The standing-water helpers at the top are shared with the
// ray-tracing side. The TESSELLATION_IMPLEMENTATION guard activates the
// tessellator bodies; MAT_EVAL_TEXTURE(idx) must resolve to a heap
// `texSlot, samSlot` pair (terrain_shaderio.h's TERRAIN_HEAP_PIPELINE block
// provides it).

#ifndef TERRAIN_TESSELLATION_H
#define TERRAIN_TESSELLATION_H

// clang-format off
#include "terrain/terrain_shaderio.h"
#include "terrain/terrain_material_utils.h"
#include "terrain/stamp_utils.h"

// Material-texture LOD sample through the includer's bindless slot pair
// (terrain_shaderio.h's TERRAIN_HEAP_PIPELINE block, raytrace_common.h).
#ifdef MAT_EVAL_TEXTURE
vec4 terrainMatEvalSampleLod(int32_t textureIndex, vec2 uv, float lod)
{
  return HEAP_PAIR_TEX_SAMPLE_LOD_2D(MAT_EVAL_TEXTURE(textureIndex), uv, lod);
}
// Size in texels of mip 0.
ivec2 terrainMatEvalSize(int32_t textureIndex)
{
  return HEAP_PAIR_TEX_SIZE_2D(MAT_EVAL_TEXTURE(textureIndex), 0);
}
#endif


// ---------------------------------------------------------------------------
// Standing-water field
// ---------------------------------------------------------------------------
// Deliberately outside the TESSELLATION_IMPLEMENTATION guard below: both the
// tessellator (which builds the terrain geometry) and the RT displacement
// reconstruction in raytrace_terrain_utils.h (which derives the shading normal
// from that same geometry) have to apply the identical gain, or surface shape
// and surface lighting disagree. Only the tessellator side sees
// TESSELLATION_IMPLEMENTATION.
//
// WATER_SURFACE_HEIGHT_MAP resolves to different push data in the two
// translation units, which is exactly why this is a macro rather than a
// parameter.
#ifndef __cplusplus

#ifdef WATER_SURFACE_HEIGHT_MAP
// World-space height of the water surface. An absolute datum, so a caller can
// clamp a surface to it without knowing the height scale or what else has been
// added to that surface.
float terrainWaterLevel(vec2 uv)
{
  return HEAP_PAIR_TEX_SAMPLE_2D(WATER_SURFACE_HEIGHT_MAP, uv).r;
}
#else
// Translation unit with no water field bound. Nothing there samples it, but the
// helpers below must still compile.
float terrainWaterLevel(vec2 uv)
{
  return -1e9;
}
#endif

// Fade the bed displacement out as water covers it.  Bed displacement is of the
// same order as the pool depth, so an un-faded bed pokes up through the water
// surface; at a grazing angle that reads as dunes of water rather than a flat
// pond, and flattening the shading normal cannot hide it because
// the bumps are real geometry occluding the hollows behind them.
//
// `bedY` must be the *undisplaced* terrain height at this point.  Testing
// against the displaced or already-clamped surface cannot work: once the
// surface has been clamped to the level, level - surface is zero everywhere it
// is flooded, which is indistinguishable from dry ground at the waterline.
float terrainWaterDisplacementGainAtLevel(float level, float bedY)
{
  return 1.0 - smoothstep(0.0, 0.05, level - bedY);
}

float terrainWaterDisplacementGain(vec2 uv, float bedY)
{
  return terrainWaterDisplacementGainAtLevel(terrainWaterLevel(uv), bedY);
}

// Clamp a finished surface height up to the water level, and carry the swell
// with it, so the rendered geometry *is* the water plane wherever water covers
// it.  Fading the procedural displacement is not enough on its own: the
// heightmap under a pool has relief of the same order as the pool is deep, so a
// de-displaced but un-lifted bed still gives the water surface the shape of the
// ground beneath.
//
// Apply this AFTER displacement, not before: displacement is added along the
// surface normal, and a bump that would poke through the water has to be
// clipped by the plane rather than carried up with it.
//
// Both the tessellator, which builds the geometry, and the RT displacement
// reconstruction, which derives the shading normal from that same geometry,
// call this -- so putting the wave here keeps shape and lighting consistent by
// construction rather than by two matching implementations.
float terrainWaterClampToLevel(float surfaceY, float level, vec2 worldXZ, float timeMs, uint64_t sources, uint32_t sourceCount, vec2 viewXZ, uint64_t windVel, uvec2 windRes, uvec2 windSize)
{
  // max(), not a branch on which side of the level the ground is.
  //
  // A branch makes this height field discontinuous at the waterline: on one side
  // it returns the ground, on the other the waved surface, and the two do not
  // meet.  That is invisible in the geometry but not in the shading: up close
  // the hit keeps the face normal of ever smaller tessellated triangles
  // (getHitState's smoothBlend), so the closer you stand, the steeper the facets
  // the step produces, until the normal shatters into facets along the
  // shoreline.
  //
  // The wave is already scaled by depth and bounded to a fraction of it, so it
  // vanishes as the ground rises to the level; taking the max is then continuous
  // everywhere and can never put the surface below the bed.
  float depth = max(level - surfaceY, 0.0);
  float wave  = terrainWaterWaveHeight(worldXZ, depth, timeMs, sources, sourceCount, viewXZ, windVel, windRes, windSize);
  return max(surfaceY, level + wave);
}

float terrainWaterClamp(float surfaceY, vec2 uv, vec2 worldXZ, float timeMs, uint64_t sources, uint32_t sourceCount, vec2 viewXZ, uint64_t windVel, uvec2 windRes, uvec2 windSize)
{
  return terrainWaterClampToLevel(surfaceY, terrainWaterLevel(uv), worldXZ, timeMs, sources, sourceCount, viewXZ,
                                  windVel, windRes, windSize);
}

#endif  // !__cplusplus

#ifdef TESSELLATION_IMPLEMENTATION

uint32_t terrainTessTemplateIndex(u16vec2 clusterSize)
{
  return TESSTABLE_QUAD_SIZE * (clusterSize.y - 1) + clusterSize.x - 1;
}

float terrainViewDistance(vec3 worldPos)
{
  return max(length(worldPos - TERRAIN_BUILD.viewPos), 0.01f); // 1 cm
}

uint32_t terrainMurmurHash(uint32_t h, uint32_t data)
{
  uint32_t m = 0x5bd1e995;
  uint32_t r = 24;
  uint32_t k = data;

  k *= m;
  k ^= (k >> r);
  k *= m;
  h *= m;
  h ^= k;

  return h;
}

// Frustum-awareness factor for a single vertex.
// Returns 1.0 when the point is inside (or near) the view frustum, dropping
// smoothly toward TESS_OFFSCREEN_FACTOR between NDC radii 1.3 and 2.5, and
// for points behind the camera.  Geometry outside the frustum is still needed
// for RT shadows / reflections / GI, but doesn't need pixel-density
// tessellation.
static const float TESS_ONSCREEN_FACTOR  = 1.0;
static const float TESS_OFFSCREEN_FACTOR = 0.2;   // 20 % of on-screen detail
static const float c_epsilon    = 1.2e-07f;

float terrainFrustumFactor(vec3 worldPos)
{
  vec4 clip = mulMV(TERRAIN_BUILD.viewProjMatrix, vec4(worldPos, 1.0));

  float dist = (1.f / clip.w) * sqrt(clip.x * clip.x + clip.y * clip.y);
  return mix(TESS_ONSCREEN_FACTOR, TESS_OFFSCREEN_FACTOR, clip.w < c_epsilon ? 1.f : smoothstep(1.3f, 2.5f, dist));
}

float terrainTessFactor(float edgeLength, float edgeDist, float frustumFactor, float minEdgeFactor, bool even)
{
  float physicalTileSize = TERRAIN_GEOMETRY(0).gridToPhysical.x * TESS_TILE_SIZE * 0.25;

  float distanceScale = smoothstep(physicalTileSize, physicalTileSize * 2, edgeDist);

  // Screen-space tessellation: edge_world / distance approximates the angular
  // size; scaled by tessRate to get the target number of segments.
  // The frustum factor concentrates triangles in the visible area.
  float screenTess = (edgeLength  / edgeDist) * TERRAIN_BUILD.tessRate * max(1 - distanceScale, frustumFactor);

  // World-space clamp: never produce edges shorter than build.minEdgeLength.
  // Prevents excessive foreground tessellation (e.g. 0.05 m = 5 cm).
  float maxWorldTess = edgeLength / max(TERRAIN_BUILD.minEdgeLength, 0.01);

  float factor = min(screenTess, maxWorldTess);
  factor = clamp(factor, minEdgeFactor, TESS_FINE_CELL_MAX_FACTOR);

  if (even)
    factor = roundEven(factor);
  else
    factor = round(factor);

  return factor;
}

uvec3 terrainTriangleTessFactors(vec3 worldPositions[3])
{
  float viewDistances[3];
  float edgeLengths[3];
  float frustumScale[3];

  viewDistances[0] = terrainViewDistance(worldPositions[0]);
  viewDistances[1] = terrainViewDistance(worldPositions[1]);
  viewDistances[2] = terrainViewDistance(worldPositions[2]);

  edgeLengths[0] = distance(worldPositions[0], worldPositions[1]);
  edgeLengths[1] = distance(worldPositions[1], worldPositions[2]);
  edgeLengths[2] = distance(worldPositions[2], worldPositions[0]);

  frustumScale[0] = terrainFrustumFactor(worldPositions[0]);
  frustumScale[1] = terrainFrustumFactor(worldPositions[1]);
  frustumScale[2] = terrainFrustumFactor(worldPositions[2]);

  vec3 tessFactors = vec3(
    terrainTessFactor(edgeLengths[0], min(viewDistances[0], viewDistances[1]), max(frustumScale[0], frustumScale[1]), 1.0, false),
    terrainTessFactor(edgeLengths[1], min(viewDistances[1], viewDistances[2]), max(frustumScale[1], frustumScale[2]), 1.0, false),
    terrainTessFactor(edgeLengths[2], min(viewDistances[2], viewDistances[0]), max(frustumScale[2], frustumScale[0]), 1.0, false)
  );
  return uvec3(tessFactors);
}


float terrainExtractStampHeight(uint32_t offset)
{
  uint32_t packed = SHIO_LOAD(U32Buffer, TERRAIN_BUILD.stampMap, offset);
  // Displacing gives the terrain the canopy's overall shape, which matters at grazing
  // angles. The baked field is smooth at clump scale, so from above it reads as
  // mounds that shadow each other under a low sun, which the real plants do not.
  return stampEntryHeightNormalized(packed) * (TERRAIN_BUILD.maxStampHeight / TERRAIN_BUILD.terrainHeightScale);
}

// Normalized base heightmap value at a physical (world XZ) position; the one
// shared TERRAIN_HEIGHT_MAP sampler serves every geometry.
float terrainHeightMapValue(vec2 physicalUV, vec2 physicalToTexture)
{
  vec2  mapUV = physicalUV * physicalToTexture;
  float h     = terrainHeightMapSample(mapUV);
  return h;
}

float terrainSampleHeightMap(vec2 physicalUV, vec2 physicalToTexture, float heightScale)
{
  float h = terrainHeightMapValue(physicalUV, physicalToTexture);

  // The bilinear stamp lookup reads a 2x2 footprint; a 1x1 map adds no height.
  if(TERRAIN_BUILD.stampMapSize > 1u && TERRAIN_BUILD.stampMap != 0)
  {
    vec2 mapUV = physicalUV * physicalToTexture;

    float x = mapUV.x * float(TERRAIN_BUILD.stampMapSize);
    float y = mapUV.y * float(TERRAIN_BUILD.stampMapSize);

    // -0.5 puts the bilinear taps on texel CENTERS, matching both the hardware
    // filtering of TERRAIN_HEIGHT_MAP above and the nearest lookup the promotion
    // path does (raytrace_beauty_gi_terrain.rchit uses ivec2(uv * size), i.e.
    // texel X spans uv [X, X+1)/size, so its center is at (X+0.5)/size -- which
    // is also the range bake_heightmap_delta traces its rays over). Without it,
    // the center of texel X would evaluate to 0.5*h[X] + 0.5*h[X+1], putting
    // the canopy mound half a texel off the foliage material that is supposed
    // to be growing on it, in +X and +Z.
    vec2 p = clamp(vec2(x, y) - 0.5, 0.0, float(TERRAIN_BUILD.stampMapSize) - 2.0);
    ivec2 iuv2 = ivec2(floor(p));

    uint32_t globalHeightMapOffset = iuv2.x + iuv2.y * TERRAIN_BUILD.stampMapSize;

    float h0 = terrainExtractStampHeight(globalHeightMapOffset + 0);
    float h1 = terrainExtractStampHeight(globalHeightMapOffset + 1);
    float h2 = terrainExtractStampHeight(globalHeightMapOffset + TERRAIN_BUILD.stampMapSize);
    float h3 = terrainExtractStampHeight(globalHeightMapOffset + TERRAIN_BUILD.stampMapSize + 1);

    vec2 f = p - floor(p);

    h += mix(mix(h0, h1, f.x), mix(h2, h3, f.x), f.y);
  }

  h *= heightScale;

  return h;
}

vec3 terrainWorldPosition(vec2 gridPos, TerrainGeometry geometry)
{
  float displacement = terrainSampleHeightMap(gridPos, geometry.gridToTexture, geometry.heightScale);
  vec3 pos = vec3(gridPos * geometry.gridToPhysical + geometry.instanceOffset, displacement).xzy;
  vec2 waterXZ = gridPos * geometry.gridToPhysical + geometry.instanceOffset;
  pos.y        = terrainWaterClamp(pos.y, gridPos * geometry.gridToTexture, waterXZ, TERRAIN_BUILD.timeMs,
                                   TERRAIN_BUILD.windEmitters, TERRAIN_BUILD.windEmitterCount,
                                   TERRAIN_BUILD.viewPos.xz, TERRAIN_BUILD.windVelocity,
                                   TERRAIN_BUILD.windResolution, TERRAIN_BUILD.windGridSize);

  return pos;
}

// Base-heightmap normal at a physical (world XZ) position: the direction the
// tessellator displaces along.  Uses the shared one-texel gradient
// (terrainHeightmapNormal in terrain_material_utils.h), so the RT hit shaders
// rebuild the surface from the same normal that shaped it.
vec3 terrainNormalFromHeightAtWorldPos(vec2 worldXZ, vec2 physicalToTexture, float heightScale)
{
  return terrainHeightmapNormal(worldXZ * physicalToTexture, physicalToTexture, heightScale);
}

// Default (first) material of a terrain type; the displacement lookup below is
// keyed on type rather than on the map's per-texel variant so that neighboring
// texels of the same type displace identically.
uint32_t terrainSelectMaterialIndexStableByTypeForGeometry(uint32_t materialType, uint32_t geometryID)
{
  materialType = min(materialType, uint32_t(TERRAIN_TYPE_COUNT - 1));
  Scene s = addrLoad<Scene>(TERRAIN_BUILD.scene);
  if(s.terrainMaterialLayout == 0)
    return TERRAIN_GEOMETRY(geometryID).materialBaseIndex + materialType;

  TerrainMaterialLayout matLayout = addrLoad<TerrainMaterialLayout>(s.terrainMaterialLayout);
  uint32_t              flatId    = terrainDefaultMaterialId(s.terrainMaterialLayout, materialType);
  TerrainMaterialEntry  entry     = addrLoad<TerrainMaterialEntry>(matLayout.materialEntries, flatId);
  return safeSceneMaterialIndex(s, entry.materialIndex);
}

// The displacement textures are read at TERRAIN_TESS_DISP_SAMPLE_LOD
// (terrain_shaderio.h, shared with the scatter writer, which reproduces this
// lookup) or coarser. Mip 5 keeps displacement to the macro shape and leaves finer
// detail to the normal maps: displacement finer than the triangle size shows up as
// faceting or crawling. The amplitude is set by TERRAIN_DISP_BASE_SCALE.

// Mip whose texels match `footprint`, the vertex spacing in the texture's
// projected coordinates (the displacement maps use the identity uvTransform).
float terrainDisplacementLod(GltfTextureInfo tinfo, float footprint)
{
  float texels = footprint * float(terrainMatEvalSize(tinfo.index).x);
  return max(TERRAIN_TESS_DISP_SAMPLE_LOD, log2(max(texels, 1e-6)));
}

// `footprint` is the vertex spacing in the units of worldPos.
float terrainSampleTriplanarDisplacementMaterial(vec3 worldPos, vec3 worldNormal, GltfShadeMaterial material, float footprint)
{
  if(material.displacementTexture.index < 0)
    return 0.0;
  float lod = terrainDisplacementLod(material.displacementTexture, footprint);

  vec3 w   = terrainTriplanarWeights(normalize(worldNormal));
  vec2 uvX = terrainApplyUvTransform(worldPos.zy, material.displacementTexture);
  vec2 uvY = terrainApplyUvTransform(worldPos.xz, material.displacementTexture);
  vec2 uvZ = terrainApplyUvTransform(worldPos.xy, material.displacementTexture);

  float dispX = terrainMatEvalSampleLod(material.displacementTexture.index, uvX, lod).r;
  float dispY = terrainMatEvalSampleLod(material.displacementTexture.index, uvY, lod).r;
  float dispZ = terrainMatEvalSampleLod(material.displacementTexture.index, uvZ, lod).r;
  float dispHeight = dispX * w.x + dispY * w.y + dispZ * w.z;
  return TERRAIN_DISP_BASE_SCALE * (dispHeight - 0.5f);
}

// Displacement of one material-map corner: the weighted octaves of its type's
// default material plus the rock macro octave. Water corners stay flat.
float terrainCornerDisplacement(Scene s, vec3 worldPos, vec3 worldNormal, uint32_t type, uint32_t geometryID, float footprint)
{
  uint32_t          materialId = terrainSelectMaterialIndexStableByTypeForGeometry(type, geometryID);
  GltfShadeMaterial mat        = addrLoad<GltfShadeMaterial>(s.materials, materialId);

  // Normalized by the weight sum, as the RT-side
  // terrainSampleTriplanarDisplacementMultiScale() does: the RT normal
  // reconstruction scales with the same TERRAIN_DISP_BASE_SCALE, so an
  // un-normalized sum would make surface shape and surface lighting disagree.
#if TERRAIN_DISP_USE_FINE
  const float wsumFine = TERRAIN_DISP_MS_WEIGHT0 + TERRAIN_DISP_MS_WEIGHT1 + TERRAIN_DISP_MS_WEIGHT2;
  float disp = (terrainSampleTriplanarDisplacementMaterial(worldPos * TERRAIN_DISP_MS_SCALE0, worldNormal, mat, footprint * TERRAIN_DISP_MS_SCALE0) * TERRAIN_DISP_MS_WEIGHT0
                + terrainSampleTriplanarDisplacementMaterial(worldPos * TERRAIN_DISP_MS_SCALE1, worldNormal, mat, footprint * TERRAIN_DISP_MS_SCALE1) * TERRAIN_DISP_MS_WEIGHT1
                + terrainSampleTriplanarDisplacementMaterial(worldPos * TERRAIN_DISP_MS_SCALE2, worldNormal, mat, footprint * TERRAIN_DISP_MS_SCALE2) * TERRAIN_DISP_MS_WEIGHT2)
               / max(wsumFine, 1e-6);
#else
  float wsum = TERRAIN_DISP_MS_WEIGHT1 + TERRAIN_DISP_MS_WEIGHT2;
  float disp = (terrainSampleTriplanarDisplacementMaterial(worldPos * TERRAIN_DISP_MS_SCALE1, worldNormal, mat, footprint * TERRAIN_DISP_MS_SCALE1) * TERRAIN_DISP_MS_WEIGHT1
                + terrainSampleTriplanarDisplacementMaterial(worldPos * TERRAIN_DISP_MS_SCALE2, worldNormal, mat, footprint * TERRAIN_DISP_MS_SCALE2) * TERRAIN_DISP_MS_WEIGHT2)
               / max(wsum, 1e-6);
#endif

  // Rock-only coarse octave, added per corner before the bilinear blend so a
  // rock/ground boundary ramps across the quad instead of stepping at it.  Uses
  // the same sampler as the octaves above, so it reads the same mip and the RT
  // reconstruction can reproduce it exactly.  The constant guard folds away
  // when the octave is switched off, so it costs no fetches then.
  if(TERRAIN_DISP_ROCK_MACRO_GAIN > 0.0f)
  {
    float upAbs = abs(normalize(worldNormal).y);
    disp += terrainDispMacroGain(type, upAbs)
            * terrainSampleTriplanarDisplacementMaterial(worldPos * TERRAIN_DISP_ROCK_MACRO_SCALE, worldNormal, mat,
                                                       footprint * TERRAIN_DISP_ROCK_MACRO_SCALE);
  }
  return type == TERRAIN_TYPE_WATER ? 0.0 : disp;
}

float terrainSampleTriplanarDisplacementMultiForGeometry(vec3 worldPos, vec3 worldNormal, vec2 physicalToTexture, uint32_t geometryID)
{
  Scene s  = addrLoad<Scene>(TERRAIN_BUILD.scene);
  vec2  uv = worldPos.xz * physicalToTexture;
  vec2  fracUV;
  uvec4 types = terrainMaterialQuadTypes(uv, fracUV);

  // Displacement is band-limited to the spacing of on-screen vertices here (an edge at
  // distance d gets d / tessRate long segments), so a change of the tessellation
  // resamples a smooth surface instead of making the detail between vertices crawl.
  vec2  offsetXZ  = TERRAIN_GEOMETRY(geometryID).instanceOffset;
  vec3  eyeDelta  = vec3(worldPos.x + offsetXZ.x, worldPos.y, worldPos.z + offsetXZ.y) - TERRAIN_BUILD.viewPos;
  float footprint = max(length(eyeDelta) / TERRAIN_BUILD.tessRate, TERRAIN_BUILD.minEdgeLength);

  // All four corners are evaluated without branching, so their texture
  // fetches issue together.
  float dispBase = terrainCornerDisplacement(s, worldPos, worldNormal, types.x, geometryID, footprint);
  float dispPosX = terrainCornerDisplacement(s, worldPos, worldNormal, types.y, geometryID, footprint);
  float dispPosY = terrainCornerDisplacement(s, worldPos, worldNormal, types.z, geometryID, footprint);
  float dispDiag = terrainCornerDisplacement(s, worldPos, worldNormal, types.w, geometryID, footprint);

  float dispX0 = mix(dispBase, dispPosX, fracUV.x);
  float dispX1 = mix(dispPosY, dispDiag, fracUV.x);
  return mix(dispX0, dispX1, fracUV.y) * terrainWaterDisplacementGain(uv, worldPos.y);
}


#endif  // TESSELLATION_IMPLEMENTATION

// clang-format on

#endif  // TERRAIN_TESSELLATION_H
