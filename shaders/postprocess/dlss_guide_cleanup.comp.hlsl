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

/*
 * Pre-DLSS-RR guide stabilizer, at render resolution. Runs AFTER the fog
 * passes and IMMEDIATELY BEFORE the DLSS-RR (NGX denoise) call; skipped in
 * OFF / OFF_ACCUMULATION modes. Always BEFORE compositing and DLSS-G.
 *
 * Inputs/outputs (in-place; all gBuffer.main attachments, heap-bound):
 *   depthImage          (r32f, log-space depth quantization)
 *   normalRoughness     (rgba16f, 3x3 weighted-median normal + clamped
 *                        roughness)
 *   motionVector        (rg16f, 3x3 closest-depth MV dilation)
 *   specularAlbedo      (rgba16f, luminance clamp)
 *
 * The 3x3 neighborhoods are read from copies of the unfiltered depth,
 * normal-roughness and motion-vector guides (pc.*SourceSlot), taken by the
 * host right before the dispatch: neighboring pixels belong to other
 * threads and groups, which may already have written their filtered values
 * to the guides. Each thread only reads back its own pixel from the guides.
 *
 * Heap-only pipeline: the host pushes the storage-image heap slots and the
 * filter selection (pc.filterFlags) through DlssGuideCleanupShaderIO
 * (shaders/renderer/render_shaderio.h).
 *
 * Dispatched from src/postprocess/guide_cleanup.cpp :: GuideCleanup::dispatch
 * (called from Renderer::runDlssRayReconstruction, "DLSS Guide Cleanup"
 * profiler section).
 *
 * Why this exists: thin / high-frequency geometry (pine needles, grass
 * blades) produces noisy guide buffers that cause DLSS to discard temporal
 * history and over-blur the result.
 */

#include "renderer/render_shaderio.h"
#include "heap_resources.h"
#include "misc_utils.h"  // luminance709

#define BLOCK_SIZE DLSS_GUIDE_CLEANUP_GROUP_SIZE
#define TILE_PAD 1
#define TILE_SIZE (BLOCK_SIZE + 2 * TILE_PAD)

PUSH_DATA(DlssGuideCleanupShaderIO, pc);

// Slot aliases, so the call sites below stay readable.
#define DEPTH_SLOT pc.depthImageSlot
#define NORMAL_SLOT pc.normalRoughnessSlot
#define MOTION_SLOT pc.motionVectorSlot
#define SPECULAR_SLOT pc.specularAlbedoSlot
#define DEPTH_SOURCE_SLOT pc.depthSourceSlot
#define NORMAL_SOURCE_SLOT pc.normalRoughnessSourceSlot
#define MOTION_SOURCE_SLOT pc.motionVectorSourceSlot

// Shared memory tiles for neighborhood reads
groupshared float s_depth[TILE_SIZE][TILE_SIZE];
groupshared vec4  s_normalRoughness[TILE_SIZE][TILE_SIZE];

void loadTile(ivec2 baseCoord)
{
  ivec2 localId = ivec2(gl_LocalInvocationID.xy);
  ivec2 imgSize = ivec2(pc.width, pc.height);

  for(int32_t dy = int32_t(localId.y); dy < TILE_SIZE; dy += BLOCK_SIZE)
  {
    for(int32_t dx = int32_t(localId.x); dx < TILE_SIZE; dx += BLOCK_SIZE)
    {
      ivec2 coord               = baseCoord + ivec2(dx, dy) - TILE_PAD;
      coord                     = clamp(coord, ivec2(0, 0), imgSize - 1);
      s_depth[dy][dx]           = heapImageLoad2D_r(DEPTH_SOURCE_SLOT, coord);
      s_normalRoughness[dy][dx] = HEAP_IMG_LOAD_RW(0, NORMAL_SOURCE_SLOT, coord);
    }
  }
  barrier();
}


// The depth the filters reason about: the view distance of the linear guide,
// or 1 - z for the hardware guide (clip z / w, near 0 .. far 1), which falls
// off as 1 / distance, so log-spaced levels and relative thresholds apply to
// both. The mapping is its own inverse.
float depthMetric(float depth)
{
  return ((pc.filterFlags & DLSS_CLEANUP_HW_DEPTH) != 0u) ? 1.0 - depth : depth;
}

// ── Depth quantization ──────────────────────────────────────────────
// Snap depth to log-spaced quantization levels so nearby foliage fragments
// share the same depth value, giving DLSS stable history matching.
float quantizeDepth(float depth, float numSteps)
{
  float metric = depthMetric(depth);
  if(metric <= 0.0)
    return depth;
  float logD      = log2(metric);
  float quantized = round(logD * numSteps) / numSteps;
  return depthMetric(exp2(quantized));
}


// ── Normal median filter ────────────────────────────────────────────
// Weighted median of 3x3 normals: pick the normal whose dot product sum
// with all neighbors is highest (= most representative orientation).
// Depth-edge-aware: neighbors across a depth discontinuity are excluded.
vec3 medianNormal(ivec2 tilePos, float centerDepth, float edgeThresh)
{
  vec3  bestNormal = s_normalRoughness[tilePos.y][tilePos.x].rgb;
  float bestScore  = -1.0;

  for(int32_t dy = -1; dy <= 1; dy++)
  {
    for(int32_t dx = -1; dx <= 1; dx++)
    {
      ivec2 p = tilePos + ivec2(dx, dy);
      float d = depthMetric(s_depth[p.y][p.x]);
      if(abs(d - centerDepth) > edgeThresh * centerDepth)
        continue;

      vec3  n     = s_normalRoughness[p.y][p.x].rgb;
      float score = 0.0;

      for(int32_t sy = -1; sy <= 1; sy++)
      {
        for(int32_t sx = -1; sx <= 1; sx++)
        {
          ivec2 q  = tilePos + ivec2(sx, sy);
          float dq = depthMetric(s_depth[q.y][q.x]);
          if(abs(dq - centerDepth) > edgeThresh * centerDepth)
            continue;
          score += max(0.0, dot(n, s_normalRoughness[q.y][q.x].rgb));
        }
      }

      if(score > bestScore)
      {
        bestScore  = score;
        bestNormal = n;
      }
    }
  }
  return bestNormal;
}


// ── Motion vector dilation ──────────────────────────────────────────
// Take the motion vector of the nearest (smallest depth) fragment in a 3x3.
// Thin geometry often has partial coverage; dilating from the closest
// fragment keeps DLSS reprojection stable for partially-covered pixels.
vec2 dilateMotionVector(ivec2 pixelCoord, ivec2 tilePos, ivec2 imgSize)
{
  float minDepth  = 1e30;
  ivec2 bestCoord = pixelCoord;

  for(int32_t dy = -1; dy <= 1; dy++)
  {
    for(int32_t dx = -1; dx <= 1; dx++)
    {
      ivec2 p = tilePos + ivec2(dx, dy);
      float d = s_depth[p.y][p.x];
      if(d < minDepth && d > 0.0)
      {
        minDepth  = d;
        bestCoord = clamp(pixelCoord + ivec2(dx, dy), ivec2(0, 0), imgSize - 1);
      }
    }
  }
  return HEAP_IMG_LOAD_RW(0, MOTION_SOURCE_SLOT, bestCoord).rg;
}


COMPUTE_ENTRY(main, BLOCK_SIZE, BLOCK_SIZE, 1)
{
  ivec2 pixelCoord = ivec2(gl_GlobalInvocationID.xy);

  ivec2 baseCoord = ivec2(gl_WorkGroupID.xy) * BLOCK_SIZE;
  ivec2 tilePos   = ivec2(gl_LocalInvocationID.xy) + TILE_PAD;

  bool needTile = ((pc.filterFlags & DLSS_CLEANUP_NORMAL_MEDIAN) != 0u) || ((pc.filterFlags & DLSS_CLEANUP_MV_DILATION) != 0u);

  // All lanes in a workgroup must reach loadTile()'s barrier. Edge workgroups
  // include out-of-bounds lanes because dispatch is rounded up to BLOCK_SIZE;
  // those lanes still participate in the clamped tile load, then skip writes.
  if(needTile)
    loadTile(baseCoord);

  if(pixelCoord.x >= int32_t(pc.width) || pixelCoord.y >= int32_t(pc.height))
    return;

  // ── Depth quantization ──
  if((pc.filterFlags & DLSS_CLEANUP_DEPTH_QUANTIZE) != 0u)
  {
    float depth  = needTile ? s_depth[tilePos.y][tilePos.x] : heapImageLoad2D_r(DEPTH_SLOT, pixelCoord);
    float qDepth = quantizeDepth(depth, pc.depthQuantSteps);
    heapImageStore2D_r(DEPTH_SLOT, pixelCoord, qDepth);
  }

  // ── Normal median filter ──
  if((pc.filterFlags & DLSS_CLEANUP_NORMAL_MEDIAN) != 0u)
  {
    float centerDepth = depthMetric(s_depth[tilePos.y][tilePos.x]);
    vec4  origNR      = s_normalRoughness[tilePos.y][tilePos.x];
    vec3  filtered    = medianNormal(tilePos, centerDepth, pc.depthEdgeThreshold);
    // Opposite normals can mix to zero; keep the original then.
    vec3  mixed       = mix(origNR.rgb, filtered, pc.normalFilterStrength);
    vec3  blended     = dot(mixed, mixed) > 1e-8 ? normalize(mixed) : origNR.rgb;
    HEAP_IMG_STORE_RW(0, NORMAL_SLOT, pixelCoord, vec4(blended, origNR.a));
  }

  // ── Roughness clamping ──
  if((pc.filterFlags & DLSS_CLEANUP_ROUGHNESS_CLAMP) != 0u)
  {
    vec4 nr = HEAP_IMG_LOAD_RW(0, NORMAL_SLOT, pixelCoord);
    nr.a    = clamp(nr.a, pc.roughnessMin, pc.roughnessMax);
    HEAP_IMG_STORE_RW(0, NORMAL_SLOT, pixelCoord, nr);
  }

  // ── Specular albedo clamping ──
  if((pc.filterFlags & DLSS_CLEANUP_SPECULAR_CLAMP) != 0u)
  {
    vec4  spec = HEAP_IMG_LOAD_RW(0, SPECULAR_SLOT, pixelCoord);
    float lum  = luminance709(spec.rgb);
    if(lum > pc.specularAlbedoMax && lum > 0.0)
    {
      spec.rgb *= pc.specularAlbedoMax / lum;
    }
    HEAP_IMG_STORE_RW(0, SPECULAR_SLOT, pixelCoord, spec);
  }

  // ── Motion vector dilation ──
  if((pc.filterFlags & DLSS_CLEANUP_MV_DILATION) != 0u)
  {
    vec2 mv = dilateMotionVector(pixelCoord, tilePos, ivec2(pc.width, pc.height));
    HEAP_IMG_STORE_RW(0, MOTION_SLOT, pixelCoord, vec4(mv, 0.0, 0.0));
  }
}
