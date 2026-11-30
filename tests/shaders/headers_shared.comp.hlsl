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

// Compile-only check of the shared shader headers a compute shader can
// include: misc_utils.h, the nvpro/ shading helpers, the scene and renderer shader I/O
// headers and the fog / froxel helpers. One symbol per header is touched.
//   dxc -T cs_6_6 -E main -HV 2021 -enable-16bit-types -I shaders -I nvpro_core2 -DFOREST_HAS_SM_6_10=0 tests/shaders/headers_shared.comp.hlsl

#include "misc_utils.h"
#include "nvpro/constants.h"
#include "nvpro/random.h"
#include "nvpro/func.h"
#include "nvpro/ggx.h"
#include "nvpro/bsdf_structs.h"
#include "nvpro/pbr_mat_struct.h"
#include "nvpro/dh_scn_desc.h"
#include "nvpro/bsdf_functions.h"
#include "nvpro/pbr_mat_eval.h"
#include "nvpro/dh_sky.h"
#include "nvpro/dh_tonemap.h"
#include "scene/scene_shaderio.h"
#include "scene/light_shaderio.h"
#include "scene/wind_grid.h"
#include "scene/player_wake_shaderio.h"
#include "renderer/render_shaderio.h"
#include "renderer/froxel_shaderio.h"
#include "renderer/payload.h"
#include "renderer/sky_env_map.h"
#include "renderer/haze_guide.h"
#include "renderer/shadow_terminator.h"

struct HeadersPushData
{
  uint64_t froxelConfig;  // FroxelConfig
  uint64_t skyParams;     // PhysicalSkyParameters
  uint64_t scene;         // Scene
  uint64_t output;        // vec4 array
  uint32_t texSlot;
  uint32_t samSlot;
  uint32_t noiseTexSlot;
  uint32_t noiseSamSlot;
};
PUSH_DATA(HeadersPushData, pc);

// The fog integrator's context, as the fog march provides it.
static const FroxelConfig          FROXEL_CONFIG_ = addrLoad<FroxelConfig>(pc.froxelConfig);
static const PhysicalSkyParameters SKY_INFO_      = addrLoad<PhysicalSkyParameters>(pc.skyParams);
#define FROXEL_CONFIG FROXEL_CONFIG_
#define SKY_INFO SKY_INFO_
#define TEXTURE_NOISE_SAMPLE(_uvw) HEAP_TEX_SAMPLE_3D(pc.noiseTexSlot, pc.noiseSamSlot, _uvw)
#define FROXEL_SAMPLE_HEIGHTMAP_FOR_DUST(_uv) HEAP_TEX_SAMPLE_2D(pc.texSlot, pc.samSlot, _uv)
bool shadowRayVisibleVolume(vec3 pos, vec3 dir, float tMax)
{
  return true;
}
#include "renderer/texture_noise.h"
#include "renderer/froxel_sampling.h"
#include "renderer/fog_common.h"
#include "renderer/fog_march_segment.h"

// Byte sizes of the shared structs; tests/dx12_backend_test.cpp asserts the
// same numbers on the host.
_Static_assert(sizeof(FrameInfo) == 496, "FrameInfo");
_Static_assert(sizeof(RtBindings) == 152, "RtBindings");
_Static_assert(sizeof(BindlessTextureSlot) == 8, "BindlessTextureSlot");
_Static_assert(sizeof(PushConstant) == 232, "PushConstant");
_Static_assert(sizeof(TerrainShaderOutput) == 10152, "TerrainShaderOutput");
_Static_assert(sizeof(CompositingShaderIO) == 120, "CompositingShaderIO");
_Static_assert(sizeof(FogComputePushConstant) == 120, "FogComputePushConstant");
_Static_assert(sizeof(FroxelComputePushConstant) == 48, "FroxelComputePushConstant");
_Static_assert(sizeof(PlayerProbeShaderIO) == 40, "PlayerProbeShaderIO");
_Static_assert(sizeof(AircraftProbeShaderIO) == 40, "AircraftProbeShaderIO");
_Static_assert(sizeof(P010EncodeShaderIO) == 32, "P010EncodeShaderIO");
_Static_assert(sizeof(DlssGuideCleanupShaderIO) == 64, "DlssGuideCleanupShaderIO");
_Static_assert(sizeof(Scene) == 176, "Scene");
_Static_assert(sizeof(Geometry) == 48, "Geometry");
_Static_assert(sizeof(PerInstanceIndexMetadata) == 64, "PerInstanceIndexMetadata");
_Static_assert(sizeof(ZonePartitionInfo) == 8, "ZonePartitionInfo");
_Static_assert(sizeof(GltfShadeMaterial) == 124, "GltfShadeMaterial");
_Static_assert(sizeof(PhysicalSkyParameters) == 88, "PhysicalSkyParameters");
_Static_assert(sizeof(LightRenderData) == 32, "LightRenderData");
_Static_assert(sizeof(LightMetadata) == 32, "LightMetadata");
_Static_assert(sizeof(LightGridRenderData) == 64, "LightGridRenderData");
_Static_assert(sizeof(LightsShaderIO) == 128, "LightsShaderIO");
_Static_assert(sizeof(LightGridPush) == 32, "LightGridPush");
_Static_assert(sizeof(LightsPush) == 16, "LightsPush");
_Static_assert(sizeof(FroxelConfig) == 328, "FroxelConfig");
_Static_assert(sizeof(PlayerWakePoint) == 40, "PlayerWakePoint");
_Static_assert(sizeof(PlayerWake) == 1012, "PlayerWake");
_Static_assert(sizeof(SkyEnvMapPush) == 32, "SkyEnvMapPush");

COMPUTE_ENTRY(main, 64, 1, 1)
{
  uint  idx  = gl_GlobalInvocationID.x;
  uint  seed = xxhash32(uvec3(idx, 1u, 2u));
  float acc  = rand(seed);

  // nvpro/: material evaluation, BSDF sampling, sky, tone mapping.
  GltfShadeMaterial gltf = defaultGltfMaterial();
  MeshState         mesh;
  mesh.N     = f16vec3(0, 0, 1);
  mesh.T     = f16vec3(1, 0, 0);
  mesh.B     = f16vec3(0, 1, 0);
  mesh.Ng    = mesh.N;
  mesh.tc[0] = vec2(0.5, 0.5);
  PbrMaterial mat = evaluateMaterial(gltf, mesh, vec4(0, 0, 0, 0));
  BsdfSampleData sd;
  sd.k1 = vec3(0, 0, 1);
  sd.xi = vec3(rand(seed), rand(seed), rand(seed));
  bsdfSample(sd, mat);
  BsdfEvaluateData ed;
  ed.k1 = sd.k1;
  ed.k2 = sd.k2;
  ed.xi = sd.xi;
  bsdfEvaluate(ed, mat);
  vec3        tint  = mat.baseColor;
  LobeWeights lobes = computeLobeWeights(mat, 0.5, tint);
  acc += lobes.w[LOBE_DIFFUSE_REFLECTION] + luminance(ed.bsdf_diffuse) + thin_film_factor(0.5, 1.3, 1.5, 1.0, 0.7).x;

  SkySamplingResult skySample = samplePhysicalSky(SKY_INFO, vec2(0.3, 0.6), vec3(0, 1, 0));
  vec3 sky = evalPhysicalSky(SKY_INFO, skySample.direction) + sampleSkyEnvironmentMap(pc.texSlot, pc.samSlot, vec3(0, 1, 0));
  sky += applyTonemap(defaultTonemapper(), sky, vec2(0.5, 0.5)) + tonemapAgX(sky) + sampleBlur(pc.texSlot, pc.samSlot, vec2(0.5, 0.5), 1.0).rgb;

  // scene: packing helpers, zones, buffer references.
  Scene    scene   = SHIO_FIELD_LOAD(SceneBuffer, pc.scene);
  Geometry geom    = SHIO_LOAD(GeometryBuffer, scene.geometries, 0u);
  uint32_t packedN = compress_unit_vec(decompress_unit_vec(geom.triangleCount));
  OmmSparseData sparse = encodeOmmSparseData(vec2(0.5, 0.5), vec3(0, 0, 1), 1.0, 2u);
  vec2  uv;
  vec3  nrm;
  float ao;
  uint  matOffset;
  decodeOmmSparseData(sparse, uv, nrm, ao, matOffset);
  PerInstanceIndexMetadata removal = makeRemovalMetadata(INSTANCE_LOD_REMOVED << 24);
  uint zone = getParentZoneIndex(getChildZoneIndices(getLeafZoneIndex(scene.sceneSize, vec3(acc, 0, acc))).x);
  acc += float(packedN + matOffset + zone + removal.packedPixelCounters + PER_INSTANCE_INDEX_METADATA_PIXEL_COUNTERS_OFFSET);

  LightRenderData light;
  light.v0 = vec4(0, 1, 0, uintBitsToFloat(packHalf2x16(vec2(10.0, 0.2))));
  light.v1 = uvec4(0x00FFFFFFu, floatBitsToUint(2.0), compress_unit_vec(vec3(0, -1, 0)), TERRAIN_LIGHT_TORCH);
  uvec2 cell = getLightGridCell(vec2(acc, acc), vec2(1000, 1000), uvec2(10, 10));
  acc += lightEffectiveRange(light) * lightSpotConeFalloff(light, vec3(0, 1, 0)) + float(cell.x + windGridCellIndex(ivec2(cell), uvec2(16, 16)));

  PlayerWakePoint wp;
  wp.position   = vec3(0, 1, 0);
  wp.radius     = 0.5;
  wp.motion     = vec3(1, 0, 0);
  wp.speed      = 2.0;
  wp.age        = 0.1;
  wp.halfHeight = 1.0;
  PlayerWakeAccumulator wake = playerWakeAccumulate(playerWakeBegin(), wp, vec3(0, 0, 0), vec3(0, 2, 0), 0.8, 2.2, 0.5);
  acc += playerWakeResolve(wake).x;

  // renderer: jitter, probes, froxels, fog, haze, sky importance, offsets.
  acc += sampleDelta(idx, jitterSequenceFromFlags(LIGHTING_FLAG_HALTON_JITTER)).x + cloudNoiseRatioFromFlags(cloudNoiseRatioToFlags(0.5))
         + float(TERRAIN_SHADER_OUTPUT_TOUCHED_PARTITIONS_WRITTEN_OFFSET + PLAYER_PROBE_CELLS + AIRCRAFT_PROBE_RAYS);
  HitPayload payload = initPayload();
  payload.hitState.surfaceFlags = uint16_t(HIT_FLAG_TERRAIN);
  acc += float(payload.hitState.surfaceFlags) + getSliceDepthBounds(3u, 0.1, 1000.0, 64u).y + henyeyGreenstein(0.5, 0.3);

  vec3 rayDir  = normalize(vec3(acc, 0.2, 1.0));
  vec2 segment = fogMarchSegment(vec3(0, 10, 0), rayDir, 5000.0, false);
  float traversed;
  vec4  fog = fogIntegrate(vec3(0, 10, 0), rayDir, segment.x, segment.y, segment.y - segment.x, 32, sky, sky, false, ivec2(idx, 0), idx, seed, traversed);
  acc += fog.a + fogColumnMass(vec3(0, 10, 0), rayDir, segment.x, segment.y) + traversed;
  float dustFrac;
  acc += fogMediumDensity(vec3(0, 10, 0), 0.0, vec2(0, 0), dustFrac) + adaptiveFBM(vec3(acc, acc, acc), 4, 0.01).x;
  acc += sampleDirectLightContribution(vec3(0, 10, 0), rayDir, FROXEL_CONFIG).x;

  float guide = hazeGuideFromDistance(vec3(0, 10, 0), rayDir, 2000.0, hazeCoverageRamp(0.5, 1.0));
  sky = rayleighHazeComposite(sky, rayDir, hazeDistanceFromGuide(vec3(0, 10, 0), rayDir, guide, 1.0), vec3(0, 1, 0), sky,
                              hazeTransmittanceFromGuide(guide), 0.3, 1.0);
  acc += float(skyImportanceCellIndex(skyImportanceCellDirection(idx % SKY_IMPORTANCE_LEAF_COUNT, vec2(0.5, 0.5))));
  vec3 offsetPos = safeOffsetRay(pointOffset(vec3(acc, 0, 0), vec3(0, 0, 0), vec3(1, 0, 0), vec3(0, 1, 0), nrm, nrm, nrm, vec3(0.3, 0.3, 0.4)), nrm);

  // misc_utils: hashes, FMA transforms, pair accessors.
  mat3x4 bone = multiplyAs4x4(rotationMatrix3x4(vec3(0, 1, 0), 0.5), rotationMatrix3x4(vec3(1, 0, 0), 0.25));
  vec3   q    = matrixMultiplyFma(bone, vec4(offsetPos, 1.0)) + HsbToRgb(vec3(0.1, 0.5, 0.9)) + suppressFireflies(sky, 10.0);
  acc += float(wangHash(idx)) + roundEven(q.x) + luminance709(q);
#define HEADERS_TEST_PAIR pc.texSlot, pc.samSlot
  acc += HEAP_PAIR_TEX_SAMPLE_2D(HEADERS_TEST_PAIR, uv).x + HEAP_PAIR_TEX_SAMPLE_LOD_2D(HEADERS_TEST_PAIR, uv, 1.0).y
         + HEAP_PAIR_TEX_SAMPLE_GRAD_2D(HEADERS_TEST_PAIR, uv, vec2(0.001, 0), vec2(0, 0.001)).z + HEAP_PAIR_TEX_GATHER_2D(HEADERS_TEST_PAIR, uv).w
         + float(HEAP_PAIR_TEX_SIZE_2D(HEADERS_TEST_PAIR, 0).x + HEAP_PAIR_TEX_LEVELS_2D(HEADERS_TEST_PAIR))
         + HEAP_PAIR_TEX_FETCH_2D(HEADERS_TEST_PAIR, ivec2(0, 0), 0).x + HEAP_PAIR_TEX_SAMPLE_3D(HEADERS_TEST_PAIR, q).x
         + float(HEAP_PAIR_UTEX_FETCH_2D(HEADERS_TEST_PAIR, ivec2(0, 0)).x + HEAP_PAIR_UTEX_SIZE_2D(HEADERS_TEST_PAIR).x);

  addrStore(pc.output, idx, vec4(sky + q, acc));
}
