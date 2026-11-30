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

// Renderer shader I/O — every struct here is mapped 1:1 between GPU shaders
// and the CPU-side renderer/postprocess code. Authoritative producers live in:
//   - src/renderer/renderer.cpp                (FrameInfo, PushConstant, fog push
//                                               data, readback)
//   - src/renderer/renderer_pipelines.cpp      (RtBindings, BindlessTextureSlot)
//   - src/renderer/renderer_scene.cpp          (FroxelComputePushConstant)
//   - src/renderer/player_probe.cpp,
//     src/renderer/aircraft_probe.cpp          (probe push data)
//   - src/postprocess/*                        (compute push-data payloads)
// Push constant layouts here (PushConstant, CompositingShaderIO, etc.) are
// pushed as root push data from the same files.
#ifndef RENDER_SHADERIO_H
#define RENDER_SHADERIO_H

#ifndef __cplusplus
#include "rtas_shaderio.h"
#include "scene/scene_shaderio.h"
#define INLINE
#else
#include <cstddef>
#include <string>
#include <glm/glm.hpp>
#include <glm/detail/type_half.hpp>
using namespace glm;
#define INLINE inline
using float16_t = glm::detail::hdata;
namespace render_shaderio {
#endif

// If defined, output alpha is the render alpha instead of the primary-hit distance;
// fog reads that distance, so volumetric fog is disabled.
// #define OUTPUT_RENDER_ALPHA

struct FrameInfo
{
  mat4 projInv;
  mat4 viewInv;
  mat4 projView;
  mat4 previousProjView;

  uint32_t modeFlags;
  vec2     viewportf;

  vec3  viewPos;
  float farPlane;

  // The wind emitters, for the water surface.
  //
  // Not on Scene: that struct is uploaded once at scene build, before any
  // aircraft or blast registers an emitter. TerrainBuilding carries a copy for
  // the tessellation passes, but the ray-tracing closest-hit units cannot reach
  // it, so shading reads this per-frame copy.
  //
  // The count comes first so the address stays 8-byte aligned
  // without a padding field.
  uint32_t windEmitterCount;
  uint64_t windEmitters;

  // Integrated water disturbance, one float per wind cell. See the water
  // shading: this is the field with the memory in it.
  uint64_t waterDisturbance;

  // The same three fields as on TerrainBuilding; see the note there.
  uint64_t windVelocity;
  uvec2    windResolution;
  uvec2    windGridSize;

  // Selected-plant RT filter: when filter!=0 and index!=~0, rays use cull mask 0x80 (see raytrace_cull_mask.h).
  uint32_t selectedPlantFilter;
  uint32_t selectedPlantIndex;
  uint32_t selectedInstanceFilter;
  uint32_t selectedInstanceIndex;

  mat4 cameraToClip;
  mat4 cameraToPrevClip;

  // Analytic sun radiance used by the volumetric-cloud lighting
  // (cloud_density.h::renderVolumetricClouds). Pure function of the physical
  // sky parameters, so it is evaluated once per frame in
  // Renderer::updateFrameInfo instead of per miss-ray:
  //   sunDirZUp   = normalize(sunDir.x, sunDir.z, max(sunDir.y, 0.001))
  //   sunColor    = calcSunColor(sunDirZUp, max(2, 2 + haze))
  //               * rgbUnitConversion * multiplier * 100 * calcPhysicalScale().x
  //               / (pi * 200)
  //               * smoothstep(-0.1, 0.05, sunDir.y)   // horizon fade
  vec3 cloudSunColor;
  // Strength of the analytic indirect estimate used as a Russian-roulette
  // control variate (raytrace_beauty_gi.rgen.hlsl). 0 disables it, restoring
  // plain roulette.
  float giCompensationStrength;
  // How far the DLSS-RR diffuse-albedo guide is faded toward neutral where a
  // pixel no longer resolves the foliage (raytrace_beauty_gi.rgen.hlsl). 0
  // publishes the guide unmodified.
  float dlssGuideFlattenMax;
  // The step the animation clock took this frame; 0 when paused. Lives here, not
  // in the shared host-mapped RtBindings, because frames in flight differ.
  float deltaTimeMs;
};

#define MODE_HEATMAP_1 2
#define MODE_WIREFRAME 4
#define MODE_INSTANCE_ID 5
#define MODE_PARTITION_ID 9
#define MODE_ANIMATED_INSTANCE 10
#define MODE_LODS 11
#define MODE_GEOMETRY_ID 12
#define MODE_MINIMAL 13
#define MODE_BEAUTY_GI 14
#define MODE_PARTITION_HEATMAP 16
#define MODE_UPDATED_PARTITIONS 17

// Compositing shader uses 2D dispatch for better cache locality
#define COMPOSITING_BLOCK_SIZE_X 16
#define COMPOSITING_BLOCK_SIZE_Y 16

// Square workgroup of the two fog passes (fog_raymarch / fog_apply); the host
// derives its dispatch dimensions from the same value (Renderer::runFogCompute).
#define FOG_COMPUTE_GROUP_SIZE 16

// Square workgroups of the DLSS guide cleanup and the P010 encode passes,
// shared with the host dispatch math (GuideCleanup / P010Encode::dispatch).
#define DLSS_GUIDE_CLEANUP_GROUP_SIZE 16
#define P010_ENCODE_GROUP_SIZE 16

// Edge length of the baked 3D noise volume, texels.
#define NOISE_VOLUME_SIZE 128

// Bloom downscale factor (2 = 1/2 resolution = 1/4 pixels = 4x faster blur)
// Using 2 instead of 4 for better quality with minimal upsampling artifacts
#define BLOOM_DOWNSCALE 2

// Local-exposure base layer is filtered at 1/8 resolution. The downsample
// footprint rejects alpha-test/DLSS coverage noise while keeping the two
// separable blur passes well below one full-resolution texture read per frame.
#define LOCAL_EXPOSURE_DOWNSCALE 8
#define LOCAL_EXPOSURE_MIN_RADIUS_LOG2 4.0
#define LOCAL_EXPOSURE_MAX_RADIUS_LOG2 9.0

// Most blur passes per frame. Pass i taps int((i + 1) * bloomRadius) bloom
// pixels away; the default radius runs 5 passes and larger radii add passes
// (Renderer::fillCompositingShaderData).
#define KAWASE_BLUR_MAX_ITERATIONS 9

// Compositing pass ids (CompositingShaderData::passId). The host dispatches
// the single compositing kernel once per pass in this order and the kernel
// demuxes on the same constants, so both sides read them from here.
#define PASS_BLOOM_EXTRACT 0
#define PASS_KAWASE_BLUR_FIRST 1  // PASS_KAWASE_BLUR_FIRST + i for iteration i
#define PASS_KAWASE_BLUR_LAST (PASS_KAWASE_BLUR_FIRST + KAWASE_BLUR_MAX_ITERATIONS - 1)
#define PASS_TONEMAPPING (KAWASE_BLUR_MAX_ITERATIONS + 1)
#define PASS_ADAPTATION (KAWASE_BLUR_MAX_ITERATIONS + 2)
#define PASS_LUMA_WRITE (KAWASE_BLUR_MAX_ITERATIONS + 3)
#define PASS_LOCAL_BASE_DOWNSAMPLE (KAWASE_BLUR_MAX_ITERATIONS + 4)
#define PASS_LOCAL_BASE_BLUR_H (KAWASE_BLUR_MAX_ITERATIONS + 5)
#define PASS_LOCAL_BASE_BLUR_V (KAWASE_BLUR_MAX_ITERATIONS + 6)
#define PASS_LOCAL_BASE_TEMPORAL (KAWASE_BLUR_MAX_ITERATIONS + 7)

// Tone mapping curve selection
#define TM_CURVE_ACES 0
#define TM_CURVE_REINHARD 1
#define TM_CURVE_UCHIMURA 2

struct CompositingShaderData
{
  uint32_t localAdaptFrameIndex;
  uint32_t passId;  // One of the PASS_* ids above
  uint32_t frameIndex;
  uint32_t modeFlags;

  float exposure;
  float bloomIntensity;  // Bloom effect strength (0 = off)
  float    bloomThreshold;  // Luminance threshold for bloom (typical 1.0-2.5)
  uint32_t kawaseIterationCount;  // Blur passes this frame (1 to KAWASE_BLUR_MAX_ITERATIONS)

  uint64_t readback;
  float    visualAdaptationSpeed;
  float    bloomRadius;      // Tap spacing step of the blur passes, bloom pixels (0.8 to 4/3)
  uint32_t kawaseIteration;  // Current blur pass (0 to kawaseIterationCount - 1)

  uint32_t fullResWidth;   // Full resolution width for upsampling
  uint32_t fullResHeight;  // Full resolution height for upsampling
  uint32_t bloomWidth;     // Downscaled bloom buffer width
  uint32_t bloomHeight;    // Downscaled bloom buffer height

  // Post-DLSS visibility blur parameters
  float    fogBlur;           // Fog/cloud visibility blur strength (0 = disabled)
  uint32_t fogBlurHasFroxel;  // 1 when a valid fog/dust transmittance volume is available
  float    fogNearPlane;      // Froxel grid near plane
  float    fogFarPlane;       // Froxel grid far plane (fog max distance)

  // Resolution scaling for DLSS (depth buffer is at render resolution, color at output)
  uint32_t renderWidth;   // Pre-DLSS render resolution width
  uint32_t renderHeight;  // Pre-DLSS render resolution height

  uint32_t fogBlurEnabled;  // 1 if fog blur buffer is available and should be used
  uint32_t froxelTileSize;  // Froxel tile size in pixels

  // Froxel grid parameters for sampling optical depth
  uint32_t froxelGridX;  // Froxel grid resolution X
  uint32_t froxelGridY;  // Froxel grid resolution Y
  uint32_t froxelGridZ;  // Froxel grid resolution Z (depth slices)

  uint32_t hdrOutput;      // 0 = SDR (sRGB), 1 = linear scRGB, 2 = scRGB with the sRGB OETF
  float    hdrPaperWhite;  // SDR reference white in nits (e.g. 200.0)
  float    hdrPeakNits;    // Display peak brightness in nits (e.g. 1000.0)

  // Tone mapping / color grading (shared by SDR and HDR paths)
  float    tmExposure;     // Additional exposure for the tone curve (EV)
  float    tmTemperature;  // White balance color temperature (Kelvin)
  float    tmTint;         // Green-magenta tint shift
  float    tmSaturation;   // Color saturation multiplier
  float    tmVibrance;     // Vibrance (selective saturation of unsaturated colors)
  float    tmShadows;      // Shadow brightness bias
  float    tmMidtones;     // Midtone brightness bias
  float    tmHighlights;   // Highlight brightness bias
  float    tmCoolR;        // Split-toning shadow color R
  float    tmCoolG;        // Split-toning shadow color G
  float    tmCoolB;        // Split-toning shadow color B
  float    tmWarmR;        // Split-toning highlight color R
  float    tmWarmG;        // Split-toning highlight color G
  float    tmWarmB;        // Split-toning highlight color B
  float    tmBalance;      // Split-toning balance
  float    tmWhitePoint;   // Extended-Reinhard white point (sky highlights)
  uint32_t tmCurve;        // Tone curve (TM_CURVE_*)
  float    tmUchiP;        // Uchimura: max brightness
  float    tmUchiA;        // Uchimura: contrast
  float    tmUchiM;        // Uchimura: linear section start
  float    tmUchiL;        // Uchimura: linear section length
  float    tmUchiC;        // Uchimura: black tightness
  float    tmUchiB;        // Uchimura: black offset (pedestal)

  // Band-limited local contrast applied after the tone curve. Adds output
  // range over one luminance band (the sky) and gives it back immediately
  // either side, so content away from the band is unchanged.
  float tmBandContrast;  // Extra output range across the band, in EV (0 = off)
  float tmBandPivot;     // Band center, as a post-curve display luminance
  float tmBandWidth;     // Logistic width in EV; 10-90% transition is ~4.4x this

  // Local adaptive grading
  float localAdaptStrength;    // Blend: 0 = global-only adaptation, 1 = fully local
  float localAdaptRadiusLog2;  // log2 of the full-resolution filter radius in pixels

  // When non-zero, compositing writes final output to GBuffer::eAOImage so GBuffer::eOutImage is
  // preserved as HDR accumulation history for the fog pass; display/capture then uses eAOImage.
  uint32_t useAccumulation;

  uint32_t guideVizMode;  // 0 = off, see GUIDE_VIZ_* constants

  // Atmospheric haze is evaluated after DLSS so the upscaler sees the
  // unattenuated surface detail. Zero disables the post-DLSS haze.
  float atmosphericHaze;
  float cloudCoverDensity;
  float sunDirectionX;
  float sunDirectionY;
  float sunDirectionZ;

  // Upper bound on how much bloom a SINGLE source pixel may contribute, applied
  // after extraction and before the downsample average. 0 disables it.
  // Star brightness is not a usable control for this: auto-exposure renormalizes
  // the frame, so dimming the stars just raises the exposure that multiplies them
  // and they land back above the threshold. What separates a star from the moon
  // is angular size, and since total bloom energy scales with the number of
  // contributing pixels, a per-pixel cap leaves a large bright source blooming
  // while stopping a near-point source from turning into a blob.
  float bloomMaxLuminance;
};

#define GUIDE_VIZ_OFF 0
#define GUIDE_VIZ_DEPTH 1
#define GUIDE_VIZ_NORMALS 2
#define GUIDE_VIZ_ROUGHNESS 3
#define GUIDE_VIZ_MOTION_VECTORS 4
#define GUIDE_VIZ_DIFFUSE_ALBEDO 5
#define GUIDE_VIZ_SPECULAR_ALBEDO 6
// guideVizMode packs the mode in low bits and optional flags in high bits.
#define GUIDE_VIZ_MODE_MASK 0xFFu
// When set, depth guide visualizer interprets depth as linear camera depth.
#define GUIDE_VIZ_DEPTH_IS_LINEAR (1u << 31)

// Push-data block consumed by fp16_to_p010.comp.hlsl.  The P010 encoder
// is heap-only: its three images (the two P010 planes and the source
// color) travel as heap slot indices alongside the encode size: 4-byte
// fields packed back-to-back, 32 bytes in total.
struct P010EncodeShaderIO
{
  // Heap slots of the two P010 planes, each written through the pair UAV
  // (slot + 1): plane 0 viewed as R16_UNORM (encWidth x encHeight), plane 1
  // as R16G16_UNORM (encWidth/2 x encHeight/2, R = Cb, G = Cr). Created by
  // VideoCaptureSystem::initReadback.
  uint32_t lumaImageSlot;
  uint32_t chromaImageSlot;

  // Heap slot of the source fp16/fp32 color image (gBuffer.outImage /
  // gBuffer.aoImage / dlssOut.outImage); the UAV format comes from the
  // descriptor.
  uint32_t sourceImageSlot;

  // Encode parameters.
  uint32_t width;      // Actual render width
  uint32_t height;     // Actual render height
  uint32_t encWidth;   // 16-aligned encode width
  uint32_t encHeight;  // 16-aligned encode height
  uint32_t hdrLinear;  // 1 = input is linear scRGB, 0 = input has sRGB OETF
};


// Push-data block consumed by dlss_guide_cleanup.comp.hlsl.  Heap-only
// pipeline — the four storage images this pass edits in place (depth,
// normalRoughness, motionVector, specularAlbedo — all `main` g-buffer
// attachments) and the copies its neighborhood reads come from are picked
// from the heap via slot indices: 4-byte fields up front, then the seven
// slot indices packed back-to-back; 64 bytes in total.
struct DlssGuideCleanupShaderIO
{
  uint32_t width;
  uint32_t height;
  uint32_t filterFlags;  // Bitmask: bit 0 = depth quantization, bit 1 = normal median, bit 2 = MV dilation, bit 3 = roughness clamp, bit 4 = specular clamp, bit 5 = hardware depth guide
  float depthQuantSteps;       // Quantization levels per doubling of the depth metric (log2 spacing)
  float depthEdgeThreshold;    // Relative depth difference for edge detection (0.01 = 1%)
  float normalFilterStrength;  // Normal median/smooth blend (0 = off, 1 = full)
  float roughnessMin;          // Clamp roughness lower bound
  float roughnessMax;          // Clamp roughness upper bound
  float specularAlbedoMax;     // Clamp specular albedo luminance upper bound

  // Heap slots for the four guide images this pass edits in place.
  // All point at `gBuffer.main` attachments (their RenderTarget slots,
  // published by GBuffer::resizeMain).  Formats:
  // depthImage r32f, normalRoughness rgba16f, motionVector rg16f,
  // specularAlbedo rgba16f; the UAV format comes from the descriptor.
  uint32_t depthImageSlot;
  uint32_t normalRoughnessSlot;
  uint32_t motionVectorSlot;
  uint32_t specularAlbedoSlot;

  // Copies of the unfiltered depth / normal-roughness / motion-vector guides
  // the 3x3 neighborhoods are read from; set only for the filters that read
  // neighborhoods (normal median, MV dilation).
  uint32_t depthSourceSlot;
  uint32_t normalRoughnessSourceSlot;
  uint32_t motionVectorSourceSlot;
};

#define DLSS_CLEANUP_DEPTH_QUANTIZE (1u << 0)
#define DLSS_CLEANUP_NORMAL_MEDIAN (1u << 1)
#define DLSS_CLEANUP_MV_DILATION (1u << 2)
#define DLSS_CLEANUP_ROUGHNESS_CLAMP (1u << 3)
#define DLSS_CLEANUP_SPECULAR_CLAMP (1u << 4)
#define DLSS_CLEANUP_HW_DEPTH (1u << 5)  // the depth guide holds clip z / w (near 0, far 1), not a distance

// Push-data block consumed by compositing.comp.hlsl.  Heap-only
// pipeline: every image / sampler the pass touches is a heap slot below,
// and the per-pass `CompositingShaderData` is reached through an address.
//
// The host uploads `paramsBuffer` before every Compositing::dispatch call.
//
// Layout: the two 8-byte addresses first, then 4-byte slot indices packed
// back-to-back, and the 8-aligned eye-adaptation partials address last.
struct CompositingShaderIO
{
  // Address of the per-pass CompositingShaderData uniform buffer, uploaded
  // by the host immediately before each dispatch.
  uint64_t paramsAddress;
  uint64_t frameInfoAddress;

  // Input g-buffer slots (gBuffer.main), read both as UAVs
  // (HEAP_IMG_LOAD_RW) and as SRVs sampled with `guideSamplerSlot`.
  // Formats:
  //   depthImage          : r32f
  //   diffuseAlbedo       : rgb10_a2
  //   specularAlbedo      : rgba16f
  //   normalRoughness     : rgba16f
  //   motionVector        : rg16f
  uint32_t inDepthSlot;
  uint32_t inDiffuseAlbedoSlot;   // RGB = DLSS guide; A = sky mask (0 = miss, 1 = hit)
  uint32_t inSpecularAlbedoSlot;  // RGB = DLSS guide; A = primary cloud transmittance
  uint32_t inNormalRoughnessSlot;
  uint32_t inMotionVectorSlot;
  // Pre-DLSS color alpha: the haze guide fog_apply publishes (haze_guide.h);
  // sampleFogRayDistance recovers the primary-ray distance from it for the fog
  // blur. DLSS-RR reconstructs the same alpha into its color output.
  uint32_t inAtmosphereDistanceSlot;

  // Output g-buffer slots: either gBuffer.dlssOut (DLSS-on, single slot
  // covers both color and AO) or gBuffer.main.{outImage, aoImage}.
  // Format: rgba16f, rgba32f when accumulating (from the descriptor).
  uint32_t outImageSlot;
  uint32_t aoImageSlot;

  // Compositing-owned scratch: reduced-resolution bloom ping-pong,
  // full-resolution fog input, and the mip-0 local-luminance target.
  uint32_t bloomASlot;
  uint32_t bloomBSlot;
  uint32_t fogBlurSlot;
  uint32_t localLumaWriteSlot;

  // Sampled local-luminance mip chain used by the exposure downsample.
  uint32_t localLumaSampledSlot;
  uint32_t localLumaSamplerSlot;

  // R16F ping-pong scratch for the filtered local-exposure base layer.
  uint32_t localBaseScratchASlot;
  uint32_t localBaseScratchBSlot;

  // R16F ping-pong history for the temporally stabilized base layer. The
  // active slot is selected from CompositingShaderData::localAdaptFrameIndex.
  uint32_t localBaseHistoryASlot;
  uint32_t localBaseHistoryBSlot;

  // Froxel volumetrics 3D sampler: the heap slots Renderer::initFroxelVolumetrics
  // populates (lazily, from Renderer::dispatchFroxelVolumetrics).
  uint32_t froxelDataTexSlot;
  uint32_t froxelDataSamplerSlot;

  // Linear sampler shared by every guide-buffer visualization read.
  // One sampler slot suffices because all five guide buffers use it.
  uint32_t guideSamplerSlot;

  uint32_t skyEnvMapTexSlot;
  uint32_t skyEnvMapSamplerSlot;

  // Eye-adaptation partials of the tonemapping pass: one float2 (luminance
  // sum, wave max x wave size) per wave, `lumaPartialsPerGroup` slots per
  // workgroup, sized for the device's smallest wave. Compositing owns the
  // buffer and fills both fields in dispatch().
  uint32_t lumaPartialsPerGroup;
  uint64_t lumaPartialsAddress;
};

// Push-data block consumed by fog_raymarch.comp.hlsl and fog_apply.comp.hlsl.
// Heap-only dispatch, so every binding is ferried through this struct as
// either an address (uint64_t) or a heap slot index (uint32_t), addresses
// first (already 8-aligned), then 4-byte fields packed
// back-to-back.
struct FogComputePushConstant
{
  // Addresses of the three constant-buffer-style structures.
  uint64_t frameInfoAddress;
  uint64_t skyParamAddress;
  uint64_t froxelConfigAddress;

  // Heap slots of the sampled and read+write images touched by the two
  // dispatches. The albedo-guide slots are -1 (0xFFFFFFFF) until the G-buffer
  // allocates them; the apply pass guards on that (it reads their alphas for
  // the haze coverage every frame and fogs them when fogAlbedoGuides is set).
  // Samplers are deduplicated through dx12::SamplerPool, so two owners
  // requesting the same sampler description share a slot.
  uint32_t aoImageSlot;              // GBuffer eAOImage (read + write).
  uint32_t outImageSlot;             // GBuffer eOutImage (read + write).
  uint32_t skyEnvMapTexSlot;         // Lat-long sky env-map (sampled).
  uint32_t skyEnvMapSamplerSlot;     // WRAP U / CLAMP V sampler.
  uint32_t noiseTextureTexSlot;      // 3D noise volume.
  uint32_t noiseTextureSamplerSlot;  // WRAP all axes sampler.
  uint32_t heightMapTexSlot;         // Terrain heightmap (sampled).
  uint32_t heightMapSamplerSlot;     // Linear + clamp.
  // DLSS-RR albedo guides, fogged in place by the same per-pixel transmittance
  // used for the color composite (see fogAlbedoGuides). Formats are fixed and
  // do NOT follow the accumulation mode: rgb10_a2 for diffuse, rgba16f for specular.
  uint32_t diffuseAlbedoSlot;   // GBuffer eDiffuseAlbedo (read + write), rgb10_a2.
  uint32_t specularAlbedoSlot;  // GBuffer eSpecularAlbedo (read + write), rgba16f.

  // Per-frame flags and counters.
  uint32_t frameIndex;
  uint32_t useAccumulation;
  uint32_t progressiveRenderIndex;
  uint32_t modeFlags;
  uint32_t applyFog;          // 0 = only firefly + accumulation (no config reads); 1 = full fog
  uint32_t forceFullQuality;  // Disable alternating fog estimators for temporal upscalers.
  // 1 = also fog the DLSS-RR albedo guides in place:
  //       diffuse'  = mix(fogScatterAlbedo, diffuse, T)
  //       specular' = specular * T
  //     RR demodulates its input by the albedo guide, denoises, re-modulates.
  //     The color it receives is C = A*lighting*T + I, so with a BARE surface
  //     albedo the demodulated signal is lighting*T + I/A: the view-ray
  //     inscatter picks up the surface's texture and explodes on dark albedo.
  //     Fogging the guide makes A -> fogScatterAlbedo exactly where T -> 0, so
  //     the inscatter demodulates against the fog's own reflectance instead.
  // 0 = leave the guides alone (no RR to protect: accumulation / DLSS-off).
  uint32_t fogAlbedoGuides;

  // ---- Subsampled fog veil (see fog_ray_march.hpp) ----------------------
  // Pass 1 (fog_raymarch.comp.hlsl) marches one ray per VEIL texel into
  // `veilImageSlot` as (rgb = mean scattered radiance J, a = mean extinction
  // per meter of fog column mass); pass 2 (fog_apply.comp.hlsl) tent-upsamples
  // that veil and does the in-place composite + albedo-guide fogging at render
  // resolution.
  uint32_t veilImageSlot;  // FogRayMarch::veil (read + write), always rgba16f.
  // Render pixels per veil texel, per axis. Veil texel v marches the ray of
  // render pixel v*veilDivisor and uses THAT pixel's atmosphere-distance guide
  // to bound the march (an interpolated distance across a silhouette is
  // meaningless). 1 = one march per render pixel; used by the
  // Dlss::eOffAccumulation reference path, where pass 2
  // reads the veil 1:1 and the upsample is bypassed entirely.
  uint32_t veilDivisor;
  // Which sub-pixel of each veilDivisor x veilDivisor block the veil marches
  // this frame. Rotates on a 2x2 Bayer sequence so that over 4 frames every
  // render pixel is marched exactly once. A FIXED sub-pixel is a fixed sampling
  // lattice: in dense canopy, where the primary-hit distance swings wildly
  // between neighboring pixels, it permanently misses 3 of every 4 depth
  // samples, and when the camera turns the world content landing on those
  // lattice points changes abruptly -- stable when still, blotchy in motion.
  // No history buffer is needed to resolve the rotation: the fog is composited
  // BEFORE DLSS-RR, so RR's temporal accumulation does it. Forced to (0,0) at
  // veilDivisor == 1, where the march is already per-pixel.
  // BOTH dispatches (march and apply) must receive the SAME value in a frame,
  // or the tent upsample reconstructs from the wrong representative pixels.
  uint32_t veilSubOffsetX;
  uint32_t veilSubOffsetY;

  // ---- Temporal veil history ---------------------------------------------
  // The march is Monte Carlo (jittered steps, dithered dust lookups, cached
  // shadow offsets), so a single frame's veil is noisy. The veil is the MEDIUM
  // along a ray (direction-continuous, not tied to a depth), so last frame's
  // veil can be reprojected through previousProjView and blended in.
  // veilHistorySlot = the other ping-pong veil; veilHistoryWeight = 0 disables
  // the blend (first frame after a resize / fog toggle, progressive accumulation).
  uint32_t veilHistorySlot;
  float    veilHistoryWeight;
};

// Push-data block consumed by froxel_volumetrics.comp.hlsl. Every binding
// (config, storage images, sampled images, and samplers) rides in this
// struct as a buffer address or a heap slot index. The fog march reaches the
// light grid through FroxelConfig::lightGridConfigAddress; this pass reads
// only the density model. 8-byte fields first, then 4-byte fields packed
// back-to-back.
struct FroxelComputePushConstant
{
  // Address of the FroxelConfig buffer.
  uint64_t froxelConfigAddress;

  // Per-dispatch flags.  Pass 0 = extinction, 1 = transmittance integration
  // (see froxel_volumetrics.comp.hlsl).  frameIndex gates the temporal blend.
  uint32_t passId;
  uint32_t frameIndex;

  // Heap slots for every image and sampler the shader touches.  Samplers
  // are deduplicated through dx12::SamplerPool (two owners requesting the
  // same sampler description share one slot).
  uint32_t froxelDataImageSlot;        // 3D rgba16f storage image (R+W).
  uint32_t froxelDataPrevTexSlot;      // 3D rgba16f sampled image (R).
  uint32_t froxelDataPrevSamplerSlot;  // Clamp-to-edge linear sampler.
  uint32_t noiseTextureTexSlot;
  uint32_t noiseTextureSamplerSlot;
  uint32_t heightMapTexSlot;
  uint32_t heightMapSamplerSlot;
  uint32_t depthImageSlot;  // GBuffer eDepth, r32f storage (RO).
};

// PushConstant::lightingFlags bit layout. Packed into a single uint32_t;
// PushConstant's size is pinned (see the static_assert below).
#define LIGHTING_FLAG_ENABLE_LIGHTS (1u << 0)
// Debug / profiling: shade only primary rays from the sun center, skip all
// shadow rays, and skip GI bounce rays. The rgen still runs the primary trace
// and writes DLSS guides, so the pass cost is dominated by primary visibility.
#define LIGHTING_FLAG_PRIMARY_ONLY_NO_SHADOWS (1u << 1)
// Replace the stable world-space cloud-shadow dither with per-pixel/per-frame
// stratified jitter so DLSS-RR sees decorrelated residuals.
#define LIGHTING_FLAG_DECORRELATE_CLOUD_SHADOWS (1u << 2)
// Reuse the existing bitfield for DLSS/realtime primary-ray jitter selection
// so PushConstant (232 bytes, pinned by the static_assert below) does not grow.
#define LIGHTING_FLAG_HALTON_JITTER (1u << 3)
// Apply 8x8 screen-space ranked stratification to environment dimensions.
// When clear, sampling uses independent per-pixel rotations.
#define LIGHTING_FLAG_STRATIFIED_ENVIRONMENT (1u << 4)
// DLSS depth-guide mode: when set, shaders write linear depth (clip-space W).
#define LIGHTING_FLAG_DLSS_LINEAR_DEPTH (1u << 5)
// Multiply diffuse texture values by PI before shading/guide writes.
#define LIGHTING_FLAG_DIFFUSE_TEXTURES_TIMES_PI (1u << 6)
// Redistribute primary environment samples as 2 rays / 0 rays in alternating
// 8x4 screen tiles while preserving the average ray count. Coarse tiles keep
// neighboring RT invocations on the same path more often than a checkerboard.
#define LIGHTING_FLAG_CHECKERBOARD_ENVIRONMENT (1u << 7)
// Diffuse texture sRGB transform mode (2 bits packed in high flags field).
#define LIGHTING_FIELD_DIFFUSE_SRGB_TRANSFORM_SHIFT 24u
#define LIGHTING_FIELD_DIFFUSE_SRGB_TRANSFORM_MASK (0x3u << LIGHTING_FIELD_DIFFUSE_SRGB_TRANSFORM_SHIFT)
// Correlate only the coarse primary environment proposal within each 2x2
// screen quad. Per-pixel within-bin jitter remains independent.
#define LIGHTING_FLAG_GROUP_ENVIRONMENT_2X2 (1u << 26)
// Use the O(1) alias lookup appended to the sky-importance sum tree.
#define LIGHTING_FLAG_SKY_ALIAS_SAMPLING (1u << 27)
// Keep atmospheric haze out of the low-resolution DLSS input; compositing
// reapplies it at display resolution from the transmittance guide fog_apply
// encodes (haze_guide.h).
#define LIGHTING_FLAG_POST_DLSS_HAZE (1u << 28)
// Visibility-based partition update: raygen stamps per-pixel counters on a
// quarter-rate grid. Another non-lighting passenger in this word, like
// HALTON_JITTER.
#define LIGHTING_FLAG_PIXEL_COUNTERS (1u << 29)
// Exempt the first indirect bounce from Russian roulette. Costs bounce rays,
// so it is off by default; it exists as the reference the much cheaper
// control-variate compensation (FrameInfo::giCompensationStrength) is tuned
// against. See the roulette block in raytrace_beauty_gi.rgen.hlsl.
#define LIGHTING_FLAG_RR_DEFER_FIRST_BOUNCE (1u << 30)
// Diagnostic: shoot every primary ray through the exact pixel center. The host
// reports a jitter of (0,0) to NGX to match, so DLSS stays self-consistent --
// it simply has no sub-pixel variation left to reconstruct from. The image goes
// aliased and soft, and anything still moving frame to frame is by definition
// not caused by the jitter. See JITTER_SEQUENCE_NONE.
#define LIGHTING_FLAG_NO_JITTER (1u << 31)
static const uint32_t DIFFUSE_SRGB_TRANSFORM_NONE    = 0u;
static const uint32_t DIFFUSE_SRGB_TRANSFORM_FORWARD = 1u;
static const uint32_t DIFFUSE_SRGB_TRANSFORM_INVERSE = 2u;
static const uint32_t DIFFUSE_SRGB_TRANSFORM_COUNT   = 3u;
// lightingFlags also stores the scalar cloud jitter control in its high bits.
#define LIGHTING_FIELD_CLOUD_NOISE_RATIO_SHIFT 8u
#define LIGHTING_FIELD_CLOUD_NOISE_RATIO_MASK (0xFFu << LIGHTING_FIELD_CLOUD_NOISE_RATIO_SHIFT)
// Scalar multiplier for the DLSS diffuse albedo guide, quantized to 8 bits over [0, 8].
#define LIGHTING_FIELD_DIFFUSE_ALBEDO_MULTIPLIER_SHIFT 16u
#define LIGHTING_FIELD_DIFFUSE_ALBEDO_MULTIPLIER_MASK (0xFFu << LIGHTING_FIELD_DIFFUSE_ALBEDO_MULTIPLIER_SHIFT)

static const uint32_t JITTER_SEQUENCE_WANG_HASH        = 0u;
static const uint32_t JITTER_SEQUENCE_HALTON_UNCLIPPED = 1u;
// Diagnostic only -- not a rendering mode. Disables the sub-pixel offset
// entirely; see LIGHTING_FLAG_NO_JITTER.
static const uint32_t JITTER_SEQUENCE_NONE  = 2u;
static const uint32_t JITTER_SEQUENCE_COUNT = 3u;

// Every resource the ray-tracing pipeline consumes is ferried through
// this struct.  The host writes it into a host-visible buffer whenever a bound
// resource changes (Renderer::populateRtBindings), and refreshes tlasAddress every
// frame (Renderer::refreshPerFrameRtBindings); the address of that buffer
// travels through PushConstant::rtBindings.  RT shaders read it through the
// RTB macro of raytrace_common.h:
//
//   #define RTB SHIO_FIELD_LOAD(RtBindingsBuf, pc.rtBindings)
//
// and sample heap-bound textures through the slot pairs:
//
//   HEAP_TEX_SAMPLE_2D(RTB.terrainHeightMapTexSlot, RTB.terrainHeightMapSamplerSlot, uv)
//
// Fields are grouped addresses first to honor their 8-byte alignment;
// the host populates them in the same order.
struct RtBindings
{
  // ---- Addresses of buffer resources -------------------------------------
  // The TLAS lives here too (rather than in PushConstant) so every RT-side
  // resource handle is gathered in one place.  The fog march reaches the
  // TLAS through FroxelConfig::tlasAddress, so this grouping doesn't
  // constrain it.
  uint64_t tlasAddress;               // TLAS shader handle, ADDR_TLAS(RTB.tlasAddress)
  uint64_t frameInfoAddress;          // FrameInfo
  uint64_t skyParamAddress;           // PhysicalSkyParameters
  uint64_t skyImportanceTreeAddress;  // Equal-area luminance tree + alias tables
  uint64_t lightGridConfigAddress;    // LightGridRenderData

  // ---- Bindless texture indirection -------------------------------------
  // Address and size of the (imageSlot, samplerSlot) pair array. The RT
  // shaders read the copies in PushConstant (raytrace_common.h:
  // _matEvalLoadSlotPair, MAT_EVAL_SAFE_IDX); populateRtBindings keeps both
  // in step.
  uint64_t bindlessTextureSlots;
  uint32_t bindlessTextureCount;
  uint32_t _pad0;  // 8-byte alignment for the slot ints below

  // ---- G-buffer storage-image slots --------------------------------------
  // The formats are those of the GBuffer attachments (g_buffer.hpp); the UAV
  // format comes from the descriptor.
  uint32_t outImageSlot;         // rgba16f, rgba32f when accumulating
  uint32_t aoImageSlot;          // same format as outImage
  uint32_t depthImageSlot;       // r32f
  uint32_t diffuseAlbedoSlot;    // rgb10_a2
  uint32_t specularAlbedoSlot;   // rgba16f
  uint32_t normalRoughnessSlot;  // rgba16f
  uint32_t motionVectorSlot;     // rg16f
  uint32_t specularMotionVectorSlot;  // rg16f

  // ---- Sky env-map (lat-long texture + sampler slots) -------------------
  uint32_t skyEnvMapTexSlot;
  uint32_t skyEnvMapSamplerSlot;

  // ---- Noise volume (texture + sampler slots) ---------------------------
  uint32_t noiseTexture3DTexSlot;
  uint32_t noiseTexture3DSamplerSlot;
  uint32_t presummedNoiseTexSlot;  // two levels, see NoiseTexture::getPresummedImageSlot
  uint32_t presummedNoiseSamplerSlot;

  // ---- Terrain ----------------------------------------------------------
  uint32_t terrainHeightMapTexSlot;
  uint32_t terrainHeightMapSamplerSlot;
  uint32_t terrainMaterialMapTexSlot;
  uint32_t terrainMaterialMapSamplerSlot;
  uint32_t terrainNormalMapTexSlot;
  uint32_t terrainNormalMapSamplerSlot;
  uint32_t waterSurfaceTexSlot;
  uint32_t waterSurfaceSamplerSlot;
  uint32_t terrainAlbedoMapTexSlot;
  uint32_t terrainAlbedoMapSamplerSlot;
};

// One slot pair per bindless texture: `imageSlot` is the texture's SRV heap
// slot, `samplerSlot` its sampler heap slot.  Stored in an address-referenced
// array reached from PushConstant::bindlessTextureSlots.
struct BindlessTextureSlot
{
  uint32_t imageSlot;
  uint32_t samplerSlot;
};

struct PushConstant
{
  int32_t  maxDepth;
  uint32_t frameIndex;
  uint64_t scene;

  float    leafSpecularity;
  float    leafSubsurfaceStrength;
  uint32_t mouseX;

  // cloudOffset{X,Y,Z} is the cloud advection offset in noise units,
  // integrated on the host from the wind heading and strength so that wind
  // changes alter the clouds' speed without relocating them. Split into
  // three scalars (instead of a vec3) so each fills a 4-byte slot around the
  // 8-byte addresses `readback` and `rtBindings` below.
  float    cloudOffsetX;
  uint64_t readback;
  uint32_t mouseY;
  uint32_t useTextures;
  float    exposure;
  uint32_t partitionCount;
  uint64_t touchedPartitionsWritten;

  uint64_t touchedPartitionsUpdated;
  // Animation clock, milliseconds. Float: 1 ms steps after ~2.3 h of animation
  // time, 8 ms after ~19 h. getSwayWave (plant_sway.h) wraps it; the random-breeze
  // sway and the star twinkle use it raw and step coarsely in very long sessions.
  float    timeMs;
  float    cloudOffsetZ;  // See cloudOffsetX above.

  // Address of the RtBindings buffer that ferries every heap slot and
  // buffer address the RT pipeline reads (TLAS included). See RtBindings
  // above for the contents and when they are rewritten.
  uint64_t rtBindings;
  float    cloudOffsetY;  // See cloudOffsetX above.
  uint32_t showUpdates;

  // 232 bytes in total: every uint64_t sits on an 8-byte boundary and there
  // is no padding left, so any new field grows the struct (see the
  // static_assert below).
  float    giDistanceCutoff;
  float    fireflyClampLuminance;
  uint32_t progressiveRenderIndex;
  float    cloudCoverDensity;

  vec2     terrainPhysicalToTexture;
  vec2     terrainInstanceOffset;
  uint32_t terrainHasAlbedoMap;
  uint32_t terrainHasNormalMap;

  uint32_t useAccumulation;
  float    terrainHeightScale;
  float    cloudHeight;

  float cloudThickness;
  float cloudOpacity;
  float rayleighScatteringStrength;  // Atmospheric Rayleigh scattering intensity
  float worldSize;

  uint32_t lightCount;  // Host-side state (UI); shaders read LIGHT_GRID_CONFIG.lightCount
  // Bit-packed lighting toggles, one 32-bit word. See the LIGHTING_FLAG_*
  // macros above for the bit layout.
  uint32_t lightingFlags;
  uint32_t shadowRayBudget;  // Shadow rays at the primary hit (sky + lights); halved (min 1) on later bounces

  // Plant stamp map over the terrain: textureSize x textureSize packed entries
  // (terrain/stamp_utils.h), 0 when there is none.
  uint64_t stampMap;
  uint32_t textureSize;

  uint32_t useSkylight;
  float    starBrightness;  // Night-sky star intensity, read by the primary miss shader
  float    skyBrightness;   // Sky brightness multiplier (0-1)

  // Height (meters) over which plant bark blends from terrain albedo to its own
  // color. Linear falloff, so this is literally the height at which the blend
  // reaches zero. Only affects MATERIAL_FLAG_BARK surfaces, and only when
  // terrainHasAlbedoMap is set.
  float plantBaseBlendHeight;
  float cloudScattering;  // In-scattering multiplier for cloud lighting (0 = dark, 1 = default, higher = brighter)
  float cloudAbsorption;  // Extinction multiplier for cloud optical depth (0 = transparent, 1 = default, higher = denser)
  float heatMapScaling;   // Heatmap scale for aux MODE_HEATMAP_1

  uint32_t spp;

  // Bindless material texture slots, as in RtBindings. Pushed as well because
  // every material texture fetch resolves its slot through them, and push data
  // is read directly rather than through the RtBindings address per fetch.
  uint32_t bindlessTextureCount;
  uint64_t bindlessTextureSlots;
};

#ifdef __cplusplus
// The host pushes sizeof(PushConstant) and the shader reads the struct in
// natural layout, so the size is pinned: a change means the packing comments
// above have to be revisited.
static_assert(sizeof(PushConstant) == 232,
              "render_shaderio::PushConstant packing changed; re-check the uint64_t alignment and the comments above");
// The HLSL side reads these through addrLoad; tests/shaders/headers_shared.comp.hlsl asserts the same sizes.
static_assert(sizeof(FrameInfo) == 496, "render_shaderio::FrameInfo size");
static_assert(sizeof(RtBindings) == 152, "render_shaderio::RtBindings size");
#endif

// --- Player ground / collision probe --------------------------------------
//
// One downward ray query per grid cell, cast from PLAYER_PROBE_HEADROOM above
// the player's feet at a grid of XZ positions centered on the camera, against solid geometry only
// (RT_INSTANCE_VISIBILITY_SOLID_BIT). The result is a small local heightfield
// of "top of the nearest thing you could stand on", which is exactly the shape
// Player's walk physics already consumes -- so ground following, step-up,
// blocking and climbing all fall out of sampling it, with no per-feature query.
//
// 16x16 is one 16x16 workgroup and 256 rays per frame, which is nothing next to
// a frame of path tracing. Over PLAYER_PROBE_EXTENT meters that is a sample
// every 25 cm, fine enough that a boulder cannot fall between samples.
#define PLAYER_PROBE_GRID 16
#define PLAYER_PROBE_CELLS (PLAYER_PROBE_GRID * PLAYER_PROBE_GRID)
// Meters across, centered on the camera. At the locked run speed a frame covers
// ~8 cm, so a +/-2 m footprint is many frames of lookahead even though the data
// is one frame stale.
#define PLAYER_PROBE_EXTENT 4.0f
// Written into a cell whose ray hit nothing. Far below any terrain, so a
// consumer that forgets to test it falls back to "no support here" rather than
// to a plausible-looking height.
#define PLAYER_PROBE_NO_HIT (-1.0e9f)
// Written into a cell whose ray STARTED INSIDE solid geometry -- the cell is
// occupied at the player's own body height, which is a wall rather than a
// height. Distinct from NO_HIT because the two demand opposite responses: no
// hit means "nothing to stand on here", blocked means "you cannot be here".
// Positive and huge so a consumer that treats it as a height gets an
// impassable one rather than a walkable one.
#define PLAYER_PROBE_BLOCKED (1.0e9f)
// How far above the feet the rays start. Just past climb reach: high enough to
// see anything the player could step or mantle onto, and low enough to pass
// UNDER an overhang instead of committing on it. See the shader for why this
// cannot simply be raised to clear tall props.
#define PLAYER_PROBE_HEADROOM 2.2f

struct PlayerProbeShaderIO
{
  uint64_t tlasAddress;
  uint64_t readbackAddress;
  vec2     centerXZ;     // Grid center, world XZ (the camera)
  float    originY;      // World Y every ray starts from, above the player
  float    maxDistance;  // Ray length; originY - maxDistance is the lowest hit reported
  float    extent;       // PLAYER_PROBE_EXTENT, passed so the consumer cannot disagree
  uint32_t gridSize;     // PLAYER_PROBE_GRID, ditto
};

// --- Aircraft clearance probe ---------------------------------------------
//
// The aircraft equivalent of the player probe, and a different shape of query:
// walking is a heightfield problem, flying is not. This casts a sphere of rays
// OUTWARD from inside the hull and reports, per ray, the world position of the
// first surface met. The host collides the model's AABB against that point
// cloud in Aircraft::resolveClearance.
//
// Returning POINTS rather than distances is load-bearing twice over:
//   * the host never has to agree with the shader about the ray directions, so
//     the direction set can change without a silent CPU/GPU mismatch;
//   * the cloud is in WORLD space, so a frame of readback lag costs nothing --
//     the craft moves, the surfaces do not.
//
// Cull mask is RT_INSTANCE_VISIBILITY_BULKY_BIT: terrain, props and forest
// plants (trunk AND canopy), but not grass, not leaf-card scatter, and not
// aircraft -- including the one the rays start inside. See
// renderer/raytrace_cull_mask.h.
#define AIRCRAFT_PROBE_RAYS 512
#define AIRCRAFT_PROBE_LOCAL_SIZE 256

// Per-sample kind, in the w channel.
//
// Each lane runs TWO ray queries: one against RT_INSTANCE_VISIBILITY_BULKY_BIT
// for the obstacle itself, one against RT_INSTANCE_VISIBILITY_SOLID_BIT to
// decide which side of the world the hull is on. Facing alone cannot answer
// that -- foliage is two-sided cards, so half of all canopy hits are back faces
// with the craft nowhere near being inside anything.
#define AIRCRAFT_PROBE_MISS 0.0f
// xyz is an obstacle surface: the nearest bulky front face along this ray.
#define AIRCRAFT_PROBE_CONTACT 1.0f
// xyz is a solid front face: the nearest bulky hit is that solid surface, or the
// bulky hit was a back face (a leaf card seen from behind). The host's buried test
// counts it like INSIDE_SOLID: solid samples are taken by position, not facing.
#define AIRCRAFT_PROBE_CONTACT_SOLID 2.0f
// The solid query hit a back face: along this direction the hull is behind a
// solid surface, and xyz is the nearest way out through it. Overrides any bulky
// contact, which would be a surface on the far side of a wall we are inside.
#define AIRCRAFT_PROBE_INSIDE_SOLID (-1.0f)

struct AircraftProbeShaderIO
{
  uint64_t tlasAddress;
  uint64_t readbackAddress;
  vec3     originWS;     // Hull center the rays are cast from, world space
  float    maxDistance;  // Ray length: hull reach plus a lookahead, see Aircraft::getClearanceProbeRange
  uint32_t rayCount;     // AIRCRAFT_PROBE_RAYS, passed so the consumer cannot disagree
};

struct TerrainShaderOutput
{
  vec3     hitPosition;
  uint32_t hasHit;

  // Alt+click readback of the cursor pixel (writeMousePick, beauty and aux
  // raygens): hit position, instance, forest plant (~0u if none), terrain material.
  uint32_t pickInstanceId;
  uint32_t pickForestPlantIndex;
  // Raw terrain material byte under the cursor: low 4 bits = terrain type,
  // high nibble = variant index.  ~0u when the cursor is not on terrain.
  uint32_t pickTerrainMaterialRaw;

  uint32_t touchedPartitionsWritten;
  uint32_t touchedPartitionsUpdated;
  float    previousAverageRadiance;
  float    currentAverageRadiance;
  // Mean subgroup maxima provide a robust highlight statistic without a full
  // histogram pass. It limits auto exposure before the tone-curve shoulder.
  float previousHighlightLogLuminance;
  float currentHighlightLogLuminance;

  // Walk-mode ground probe, written once per frame by terrain_coarse_lod.
  // `probeGroundY` is the *displaced* terrain height under `probeXZ` -- the
  // surface terrain_quad_instantiate actually builds vertices from, which sits
  // up to TERRAIN_DISP_BASE_SCALE / 2 meters off the smooth heightmap the CPU
  // has. `probeXZ` is the world XZ it was sampled at, so the consumer can
  // reject a value that belongs to a pose it has since teleported away from.
  // Deliberately above the "reset after this" line: the probe must survive
  // frames where the terrain build is frozen or skipped.
  vec2     probeXZ;
  float    probeGroundY;
  uint32_t probeGroundValid;

  // Player collision/climb heightfield, written by player_probe.comp.hlsl.
  // probeGridY is indexed [z * PLAYER_PROBE_GRID + x] and holds the world Y of
  // the top of the nearest solid surface under that cell, PLAYER_PROBE_NO_HIT,
  // or PLAYER_PROBE_BLOCKED.
  // The center and extent travel with the grid so a consumer reading a frame
  // where the player teleported can tell that it no longer covers them.
  vec2     probeGridCenterXZ;
  float    probeGridExtent;
  uint32_t probeGridValid;
  float    probeGridY[PLAYER_PROBE_CELLS];

  // Aircraft clearance point cloud, written by aircraft_probe.comp.hlsl.
  // xyz = world position of the surface the ray hit, w = one of the
  // AIRCRAFT_PROBE_MISS / _CONTACT / _CONTACT_SOLID / _INSIDE_SOLID tags.
  // `aircraftProbeOriginWS` is the hull center the bundle was cast from, which
  // the host uses only to reject a cloud from a pose it has since teleported
  // away from -- the samples themselves are world space and need no correction
  // for the frame of lag.
  // Above the "reset after this" line for the same reason the player grid is:
  // the probe must survive frames where the terrain build is skipped.
  vec3     aircraftProbeOriginWS;
  uint32_t aircraftProbeValid;
  vec4     aircraftProbeHits[AIRCRAFT_PROBE_RAYS];

  // Fields below are zeroed every frame (Renderer fills from offsetof(numFineTiles)).
  // tessellation
  uint32_t numFineTiles;
  uint32_t numGenClusters;
  uint32_t numActualClusters;
  uint32_t numGenVertices;
  uint32_t numGenClasData;

  uint32_t numSplitTriangles;
  uint32_t numTriangleClusters;

  // Free slots for shader experiments: any shader can write them through the
  // readback and the UI shows them when DXFOREST_DEBUG_SHADER_VALUES is defined.
  uint64_t debugU64;

  int32_t  debugI;
  uint32_t debugUI;
  float    debugF;
  uint32_t _pad;

  vec4 debug;

  uint32_t debugA[64];
  uint32_t debugB[64];
  uint32_t debugC[64];
};

// Byte offsets of the TerrainShaderOutput members shaders write one at a time
// (SHIO_MEMBER_STORE / addrAtomic*); the C++ side pins each to the struct.
#ifdef __cplusplus
#define TERRAIN_SHADER_OUTPUT_OFFSET(member, NAME, value)                                                              \
  static_assert(offsetof(TerrainShaderOutput, member) == value, "TerrainShaderOutput::" #member " offset")
#else
#define TERRAIN_SHADER_OUTPUT_OFFSET(member, NAME, value) static const uint32_t TERRAIN_SHADER_OUTPUT_##NAME##_OFFSET = value
#endif
TERRAIN_SHADER_OUTPUT_OFFSET(hitPosition, HIT_POSITION, 0);
TERRAIN_SHADER_OUTPUT_OFFSET(hasHit, HAS_HIT, 12);
TERRAIN_SHADER_OUTPUT_OFFSET(pickInstanceId, PICK_INSTANCE_ID, 16);
TERRAIN_SHADER_OUTPUT_OFFSET(pickForestPlantIndex, PICK_FOREST_PLANT_INDEX, 20);
TERRAIN_SHADER_OUTPUT_OFFSET(pickTerrainMaterialRaw, PICK_TERRAIN_MATERIAL_RAW, 24);
TERRAIN_SHADER_OUTPUT_OFFSET(touchedPartitionsWritten, TOUCHED_PARTITIONS_WRITTEN, 28);
TERRAIN_SHADER_OUTPUT_OFFSET(touchedPartitionsUpdated, TOUCHED_PARTITIONS_UPDATED, 32);
TERRAIN_SHADER_OUTPUT_OFFSET(previousAverageRadiance, PREVIOUS_AVERAGE_RADIANCE, 36);
TERRAIN_SHADER_OUTPUT_OFFSET(currentAverageRadiance, CURRENT_AVERAGE_RADIANCE, 40);
TERRAIN_SHADER_OUTPUT_OFFSET(previousHighlightLogLuminance, PREVIOUS_HIGHLIGHT_LOG_LUMINANCE, 44);
TERRAIN_SHADER_OUTPUT_OFFSET(currentHighlightLogLuminance, CURRENT_HIGHLIGHT_LOG_LUMINANCE, 48);
TERRAIN_SHADER_OUTPUT_OFFSET(probeXZ, PROBE_XZ, 52);
TERRAIN_SHADER_OUTPUT_OFFSET(probeGroundY, PROBE_GROUND_Y, 60);
TERRAIN_SHADER_OUTPUT_OFFSET(probeGroundValid, PROBE_GROUND_VALID, 64);
TERRAIN_SHADER_OUTPUT_OFFSET(probeGridCenterXZ, PROBE_GRID_CENTER_XZ, 68);
TERRAIN_SHADER_OUTPUT_OFFSET(probeGridExtent, PROBE_GRID_EXTENT, 76);
TERRAIN_SHADER_OUTPUT_OFFSET(probeGridValid, PROBE_GRID_VALID, 80);
TERRAIN_SHADER_OUTPUT_OFFSET(probeGridY, PROBE_GRID_Y, 84);
TERRAIN_SHADER_OUTPUT_OFFSET(aircraftProbeOriginWS, AIRCRAFT_PROBE_ORIGIN_WS, 1108);
TERRAIN_SHADER_OUTPUT_OFFSET(aircraftProbeValid, AIRCRAFT_PROBE_VALID, 1120);
TERRAIN_SHADER_OUTPUT_OFFSET(aircraftProbeHits, AIRCRAFT_PROBE_HITS, 1124);
TERRAIN_SHADER_OUTPUT_OFFSET(numFineTiles, NUM_FINE_TILES, 9316);
TERRAIN_SHADER_OUTPUT_OFFSET(numGenClusters, NUM_GEN_CLUSTERS, 9320);
TERRAIN_SHADER_OUTPUT_OFFSET(numActualClusters, NUM_ACTUAL_CLUSTERS, 9324);
TERRAIN_SHADER_OUTPUT_OFFSET(numGenVertices, NUM_GEN_VERTICES, 9328);
TERRAIN_SHADER_OUTPUT_OFFSET(numGenClasData, NUM_GEN_CLAS_DATA, 9332);
TERRAIN_SHADER_OUTPUT_OFFSET(numSplitTriangles, NUM_SPLIT_TRIANGLES, 9336);
TERRAIN_SHADER_OUTPUT_OFFSET(numTriangleClusters, NUM_TRIANGLE_CLUSTERS, 9340);
TERRAIN_SHADER_OUTPUT_OFFSET(debugU64, DEBUG_U64, 9344);
TERRAIN_SHADER_OUTPUT_OFFSET(debugI, DEBUG_I, 9352);
TERRAIN_SHADER_OUTPUT_OFFSET(debugUI, DEBUG_UI, 9356);
TERRAIN_SHADER_OUTPUT_OFFSET(debugF, DEBUG_F, 9360);
TERRAIN_SHADER_OUTPUT_OFFSET(debug, DEBUG, 9368);
TERRAIN_SHADER_OUTPUT_OFFSET(debugA, DEBUG_A, 9384);
TERRAIN_SHADER_OUTPUT_OFFSET(debugB, DEBUG_B, 9640);
TERRAIN_SHADER_OUTPUT_OFFSET(debugC, DEBUG_C, 9896);
#undef TERRAIN_SHADER_OUTPUT_OFFSET
#ifdef __cplusplus
static_assert(sizeof(TerrainShaderOutput) == 10152, "TerrainShaderOutput size");
#endif

// Terrain lights shader I/O structures are in light_shaderio.h


#include "misc_utils.h"


INLINE vec2 sampleDeltaWangHash(uint32_t frameIndex)
{
  vec2 delta;
  delta.x = wangHash(frameIndex) / float(~0u);
  delta.y = wangHash(frameIndex * 2) / float(~0u);
  return delta - vec2(0.5f, 0.5f);
}

INLINE float haltonRadicalInverse(uint32_t index, uint32_t base)
{
  float inverseBase = 1.0f / float(base);
  float fraction    = inverseBase;
  float result      = 0.0f;

  while(index > 0u)
  {
    result += float(index % base) * fraction;
    index /= base;
    fraction *= inverseBase;
  }

  return result;
}

INLINE vec2 sampleDeltaHaltonUnclipped(uint32_t frameIndex)
{
  uint32_t sampleIndex = frameIndex + 1u;
  return vec2(haltonRadicalInverse(sampleIndex, 2u), haltonRadicalInverse(sampleIndex, 3u)) - vec2(0.5f, 0.5f);
}

INLINE vec2 sampleDelta(uint32_t frameIndex, uint32_t jitterSequence)
{
  if(jitterSequence == JITTER_SEQUENCE_NONE)
    return vec2(0.0f, 0.0f);
  return jitterSequence == JITTER_SEQUENCE_HALTON_UNCLIPPED ? sampleDeltaHaltonUnclipped(frameIndex) :
                                                              sampleDeltaWangHash(frameIndex);
}

INLINE uint32_t jitterSequenceFromFlags(uint32_t flags)
{
  if((flags & LIGHTING_FLAG_NO_JITTER) != 0u)
    return JITTER_SEQUENCE_NONE;
  return (flags & LIGHTING_FLAG_HALTON_JITTER) != 0u ? JITTER_SEQUENCE_HALTON_UNCLIPPED : JITTER_SEQUENCE_WANG_HASH;
}

INLINE bool multiplyDiffuseTexturesByPiFromFlags(uint32_t flags)
{
  return (flags & LIGHTING_FLAG_DIFFUSE_TEXTURES_TIMES_PI) != 0u;
}

INLINE uint32_t diffuseSrgbTransformToFlags(uint32_t mode)
{
  uint32_t clamped = mode < DIFFUSE_SRGB_TRANSFORM_COUNT ? mode : DIFFUSE_SRGB_TRANSFORM_NONE;
  return (clamped << LIGHTING_FIELD_DIFFUSE_SRGB_TRANSFORM_SHIFT) & LIGHTING_FIELD_DIFFUSE_SRGB_TRANSFORM_MASK;
}

INLINE uint32_t diffuseSrgbTransformFromFlags(uint32_t flags)
{
  return (flags & LIGHTING_FIELD_DIFFUSE_SRGB_TRANSFORM_MASK) >> LIGHTING_FIELD_DIFFUSE_SRGB_TRANSFORM_SHIFT;
}

INLINE uint32_t cloudNoiseRatioToFlags(float cloudNoiseRatio)
{
  uint32_t quantized = uint32_t(clamp(cloudNoiseRatio, 0.0f, 1.0f) * 255.0f + 0.5f);
  return (quantized << LIGHTING_FIELD_CLOUD_NOISE_RATIO_SHIFT) & LIGHTING_FIELD_CLOUD_NOISE_RATIO_MASK;
}

INLINE float cloudNoiseRatioFromFlags(uint32_t flags)
{
  uint32_t quantized = (flags & LIGHTING_FIELD_CLOUD_NOISE_RATIO_MASK) >> LIGHTING_FIELD_CLOUD_NOISE_RATIO_SHIFT;
  return float(quantized) * (1.0f / 255.0f);
}

INLINE uint32_t diffuseAlbedoMultiplierToFlags(float multiplier)
{
  uint32_t quantized = uint32_t(clamp(multiplier, 0.0f, 8.0f) * (255.0f / 8.0f) + 0.5f);
  return (quantized << LIGHTING_FIELD_DIFFUSE_ALBEDO_MULTIPLIER_SHIFT) & LIGHTING_FIELD_DIFFUSE_ALBEDO_MULTIPLIER_MASK;
}

INLINE float diffuseAlbedoMultiplierFromFlags(uint32_t flags)
{
  uint32_t quantized = (flags & LIGHTING_FIELD_DIFFUSE_ALBEDO_MULTIPLIER_MASK) >> LIGHTING_FIELD_DIFFUSE_ALBEDO_MULTIPLIER_SHIFT;
  return float(quantized) * (8.0f / 255.0f);
}

INLINE vec2 sampleDelta(uint32_t frameIndex)
{
  return sampleDeltaWangHash(frameIndex);
}


#ifdef __cplusplus
}  // namespace render_shaderio
#endif

#endif  // RENDER_SHADERIO_H
