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

// Wind velocity / dust / plant-deflection simulation shader I/O.
//
// CPU producer / dispatcher: src/scene/wind_dx12.cpp.
//   - Allocates the air-velocity / dust / plant-deflection / wind-LOD /
//     heights / water-disturbance buffers (and the previous-frame copies)
//     referenced by ShaderParameters below.
//   - Pushes wind-emitter and spell-trajectory data each frame.
//   - Dispatches shaders/scene/wind_update.comp.hlsl once per simulated frame.
//
// GPU consumers:
//   - shaders/scene/wind_update.comp.hlsl (the simulation step itself).
//   - shaders/scene/scattered_objects_write_instances.comp.hlsl
//     (foliage root-bone deflection sampling).
//   - shaders/forest/* (plant deflection sampled at each plant root, driving
//     the per-bone rotations).
//   - shaders/renderer/froxel_sampling.h (air velocity and dust density,
//     sampled by the fog march and the froxel extinction volume).
//   - the terrain water shading (water disturbance field).
#ifndef WIND_SHADERIO_H
#define WIND_SHADERIO_H

#ifndef __cplusplus
#include "scene/scene_shaderio.h"
#include "scene/wind_grid.h"
#else
#include <string>
#include <glm/glm.hpp>
#include "scene/scene_shaderio.h"
using namespace glm;

namespace wind_shaderio {
#endif

static const uint32_t workgroupSize = 256;

// Maximum number of dynamic wind emitters (aircrafts, explosions, etc.)
static const uint32_t MAX_WIND_EMITTERS = 64;

// Maximum number of spell trajectory points for wind disturbance
static const uint32_t MAX_SPELL_TRAJECTORY_POINTS = 32;

struct WindEmitter
{
  vec2  position;  // World XZ position
  float strength;  // Injected air speed (positive = push, negative = pull)
  float radius;    // Influence radius in world units

  float    frequency;  // Impulse emitters: peak strength, read by terrainWaterWaveHeight. Unused otherwise.
  float    phase;      // Impulse emitters: seconds since detonation (ring front). Unused otherwise.
  uint32_t flags;      // Emitter flags (active, type, etc.)

  float height;  // World Y position (altitude of emitter)
  vec2  _pad;    // keeps the 40-byte layout TerrainWaterSource mirrors
};

static const uint32_t EMITTER_FLAG_ACTIVE      = 0x1;
static const uint32_t EMITTER_FLAG_OSCILLATE   = 0x2;  // Tags aircraft downwash; no shader reads it
static const uint32_t EMITTER_FLAG_IMPULSE     = 0x4;  // One-shot impulse (explosion)
// Stirs the surface but does not displace it.  For a source whose own ripples
// are shorter than the water displacement can carry -- see the note in
// terrainWaterWaveHeight -- so its disturbance belongs in roughness and foam.
static const uint32_t EMITTER_FLAG_SURFACE_FINE = 0x10;

struct SpellTrajectoryPoint
{
  vec2  position;  // World XZ position
  float height;    // World Y position (altitude)
  float strength;  // Injected air speed
  float age;       // Unused (always 0)
  float radius;    // Effect radius (for varying spell sizes)
  vec2  _pad;      // Padding for alignment
};

struct WindParameters
{
  float terrainInfluence;    // Downhill pull, 0-1 (slopes still deflect and slow the wind at 0)
  float globalWindStrength;  // Base wind from one direction

  vec2 globalWindDirection;  // Normalized direction of base wind
};

struct ShaderParameters
{
  // Shader addresses (docs/DX12_PORTING_GUIDE.md section 2) of the simulation
  // grids.
  // Velocity field output (vec4 per cell: vx, vy, vz, unused)
  // vy is vertical component - air pushed down by rotors converts to horizontal at ground
  uint64_t velocity;

  // Dust density field (float per cell)
  // Dust is kicked up by wind, advects with wind, and settles over time
  uint64_t dustDensity;
  uint64_t waterDisturbance;

  // Copies of velocity, dustDensity and waterDisturbance taken before the
  // velocity pass, which reads every cell (its own and its neighbors') from
  // them: the neighbors are written by other groups of the same dispatch.
  uint64_t velocityPrevious;
  uint64_t dustDensityPrevious;
  uint64_t waterDisturbancePrevious;

  // Plant deflection state (vec4 per cell: deflectionX, deflectionZ, velocityX, velocityZ)
  // Provides inertia for plant animation - plants don't snap instantly to wind
  uint64_t plantDeflection;

  // Peak plant-deflection magnitude for LOD decisions (with slow decay)
  uint64_t windLodMagnitude;

  // Terrain height map for slope calculations
  uint64_t heights;

  // Emitter array address
  uint64_t emitters;

  // Spell trajectory points address
  uint64_t spellTrajectory;

  // Grid resolution
  uvec2 resolution;

  // World-space extent of the wind grid (meters)
  vec2 windGridSize;

  // Wind field parameters
  WindParameters windParams;

  // Frame timing
  uint32_t frameIndex;
  float    deltaTime;  // seconds, capped by the host
  float    timeSec;    // animation clock, seconds
  uint32_t passIndex;

  // Emitter counts
  uint32_t activeEmitterCount;
  uint32_t activeSpellPointCount;

  // Wind LOD magnitude decay rate (how fast peak wind decays)
  float windLodDecayRate;
  float breezeStrength;
  float _pad1;
  float _pad2;
};

struct ShaderIO
{
  ShaderParameters params;
};

#ifndef __cplusplus

#ifdef WIND_IMPLEMENTATION

PUSH_DATA(ShaderIO, shaderIO);

BUFFER_REF_DECL(WindEmitter);
BUFFER_REF_DECL(SpellTrajectoryPoint);

// Grid cell index from 2D coordinates.  The clamp to the grid is the shared one
// (windGridCellIndex, scene/wind_grid.h), so the readers of the output buffers
// address exactly the cell the solver wrote.
uint32_t getCellIndex(int32_t x, int32_t y)
{
  return windGridCellIndex(ivec2(x, y), shaderIO.params.resolution);
}

// Convert grid coordinates to world position
vec2 gridToWorld(int32_t x, int32_t y)
{
  vec2 uv = vec2(float(x) / float(shaderIO.params.resolution.x), float(y) / float(shaderIO.params.resolution.y));
  return (uv - 0.5) * shaderIO.params.windGridSize;
}

// Get cell size in world units
vec2 getCellSize()
{
  return shaderIO.params.windGridSize / vec2(shaderIO.params.resolution);
}

#endif  // WIND_IMPLEMENTATION
#endif  // !__cplusplus


#ifdef __cplusplus
}  // namespace wind_shaderio
#endif


#endif  // WIND_SHADERIO_H
