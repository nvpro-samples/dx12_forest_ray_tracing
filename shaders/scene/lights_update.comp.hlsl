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

// Update cadence: ONE dispatch per frame, BEFORE
//   light_geometry_write_instances.comp.hlsl and
//   scene_update_light_grid.comp.hlsl.
// Dispatcher: src/scene/light_dx12.cpp.
// Purpose: write every light's animated position (torch bobbing, firefly
//   wandering) into the LightRenderData buffer. The animation is evaluated
//   from LightMetadata::basePosition and the current time, never from the
//   position already in the buffer, so the static lights are uploaded once
//   and this kernel stays correct frame after frame. Geometry instance
//   writing reads the animated positions out of this buffer afterwards, so
//   this kernel must run first.

#include "scene/light_shaderio.h"
#include "heap_resources.h"

// The per-frame LightsShaderIO block is reached through the shader address in
// push data, and the terrain heightmap through heap slots ferried the same way.
PUSH_DATA(LightsPush, pc);

#define SHADER_IO addrLoad<LightsShaderIO>(pc.ioAddress)

// Animated position of one light. Torches and fireflies are evaluated from
// meta.basePosition so the result does not depend on what the buffer holds;
// magic stones are fixed and projectiles are positioned by the CPU, so both
// keep the buffer position.
vec3 getAnimatedPosition(LightRenderData light, LightMetadata meta, float time)
{
  vec3 pos = getLightPosition(light);

  uint32_t lightType = getLightFlags(light) & TERRAIN_LIGHT_TYPE_MASK;

  // Type 0: Torch - optional soft vertical bobbing around the anchor
  if(lightType == TERRAIN_LIGHT_TORCH)
  {
    pos = meta.basePosition;
    if(SHADER_IO.torchBobbingEnabled != 0u)
    {
      float amp   = SHADER_IO.torchBobbingAmplitude;
      float speed = SHADER_IO.torchBobbingSpeed;
      // `time` is in milliseconds; `speed` is rad/s (UI slider range 0.5-8.0),
      // so convert to seconds first.
      float timeSec = time * 0.001;
      pos.y += amp * sin(timeSec * speed + meta.animPhase);
    }
  }
  // Type 1: Magic Stone - fixed position
  else if(lightType == TERRAIN_LIGHT_MAGIC_STONE)
  {
    // No position change
  }
  // Type 2: Firefly - wander across entire scene, following terrain
  else if(lightType == TERRAIN_LIGHT_FIREFLY)
  {
    // meta.animSpeed comes from the km/h setting but acts as a relative rate: it scales
    // the frequency of the movement, not its amplitude.
    float speedRate = meta.animSpeed;

    // Per-firefly phases so the paths are decorrelated
    float phase1 = meta.animPhase;
    float phase2 = meta.animPhase * 1.618;
    float phase3 = meta.animPhase * 2.718;

    // `time` is in ms. Peak ground speed along each axis is about 27 * speedRate m/s.
    float speedScale = speedRate * 0.00013;

    // Large-scale wandering, up to ~400 m from the anchor whatever the scene size
    // Multiple frequencies create complex, natural-looking paths
    pos.x = meta.basePosition.x + sin(time * speedScale * 0.8 + phase1) * 200.0
            + sin(time * speedScale * 0.3 + phase2) * 120.0 + sin(time * speedScale * 0.15 + phase3) * 80.0;
    pos.z = meta.basePosition.z + cos(time * speedScale * 0.7 + phase1) * 200.0
            + cos(time * speedScale * 0.4 + phase2) * 120.0 + cos(time * speedScale * 0.2 + phase3) * 80.0;

    // Sample terrain height at current XZ position to follow terrain contours
    // Convert world space XZ to UV coordinates [0,1]
    vec2 uv = (pos.xz + SHADER_IO.terrainSize * 0.5) / SHADER_IO.terrainSize;

    // Sample heightmap and compute terrain height.  The heightmap lives
    // in the resource heap (sampled-image slot acquired by TerrainDx12);
    // the sampler is a separate dedup'd heap slot.  Both indices are
    // pushed in pc every dispatch.
    float sampledHeight = HEAP_TEX_SAMPLE_2D(pc.heightMapTexSlot, pc.heightMapSamplerSlot, uv).r;
    float terrainHeight = SHADER_IO.terrainHeightScale * sampledHeight;

    // Gentle height variation in [0, terrainHeightOffset] above the terrain
    float heightAboveTerrain = SHADER_IO.terrainHeightOffset
                               * (0.5f + (sin(time * speedScale * 0.5 + phase1) + sin(time * speedScale * 0.3 + phase2)) * 0.25f);

    // Set Y position to follow terrain + variable height
    pos.y = terrainHeight + heightAboveTerrain;
  }
  // Type 3: Projectile - physics-based (CPU updates velocity, GPU just uses position)
  // No extra animation needed, position is updated by CPU physics

  return pos;
}

COMPUTE_ENTRY(main, LIGHTS_WORKGROUP_SIZE, 1, 1)
{
  uint32_t threadIndex = gl_GlobalInvocationID.x;

  if(threadIndex >= SHADER_IO.lightCount)
    return;

  // Fetch light render data and metadata through the shader I/O array wrappers.
  LightRenderData light = SHIO_LOAD(LightRenderDataBuffer, SHADER_IO.lights, threadIndex);
  LightMetadata   meta  = SHIO_LOAD(LightMetadataBuffer, SHADER_IO.lightMetadata, threadIndex);

  // Compute animated position using both render data and metadata
  vec3 animatedPos = getAnimatedPosition(light, meta, SHADER_IO.currentTime);

  // Update position in render buffer (this is what ray tracing shaders read)
  setLightPosition(light, animatedPos);
  SHIO_STORE(LightRenderDataBuffer, SHADER_IO.lights, threadIndex, light);

  // Previous-frame position for the motion vectors. The CPU supplies it for the
  // lights it moves, which getAnimatedPosition leaves in place; the animated
  // ones replay their path at the previous frame's time.
  if((getLightFlags(light) & TERRAIN_LIGHT_TYPE_MASK) != TERRAIN_LIGHT_PROJECTILE)
  {
    meta.previousPosition = getAnimatedPosition(light, meta, SHADER_IO.previousTime);
    SHIO_STORE(LightMetadataBuffer, SHADER_IO.lightMetadata, threadIndex, meta);
  }
}
