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

// Update cadence: one velocity pass per simulated frame (plus the init pass
// on a scene load and after each reset), before the RT and froxel passes; none
// under Random breeze or while paused, and with Continuous update off only
// after a reset or while a blast lives.
// Dispatcher: src/scene/wind_dx12.cpp :: WindDx12::update().
// Inputs/outputs: the air-velocity / dust / water-disturbance grids (read from
//   the previous-frame copies, written in place), the plant-deflection and
//   wind-LOD grids (updated in place), and the wind emitters and spell
//   trajectory points pushed each frame.
// Operations:
//   - Pass 0: advects the 3D air velocity field and adds emitter / spell /
//     slope terms (updateWindGrids). It reads velocity, dust and
//     water disturbance from copies taken before the dispatch, since
//     neighboring cells are written by other groups.
//   - Advects, diffuses and settles dust density; integrates water disturbance.
//   - Updates plant deflection via a per-cell spring-damper with inertia.
//   - Pass 1, on a scene load and after each reset, initializes the grids
//     (initializeGrids).

#define WIND_IMPLEMENTATION
#include "scene/wind_shaderio.h"

float getHeight(int32_t x, int32_t y)
{
  uint32_t idx = getCellIndex(x, y);
  return SHIO_LOAD(F32Buffer, shaderIO.params.heights, idx);
}

// Water disturbance accessors (clamped at the grid border)
float getWaterDisturbance(int32_t x, int32_t y)
{
  uint32_t idx = getCellIndex(x, y);
  return SHIO_LOAD(F32Buffer, shaderIO.params.waterDisturbancePrevious, idx);
}

void setWaterDisturbance(int32_t x, int32_t y, float v)
{
  uint32_t idx = getCellIndex(x, y);
  SHIO_STORE(F32Buffer, shaderIO.params.waterDisturbance, idx, v);
}

// Dust density accessors
float getDustDensity(int32_t x, int32_t y)
{
  uint32_t idx = getCellIndex(x, y);
  return SHIO_LOAD(F32Buffer, shaderIO.params.dustDensityPrevious, idx);
}

void setDustDensity(int32_t x, int32_t y, float d)
{
  if(x < 0 || x >= int32_t(shaderIO.params.resolution.x) || y < 0 || y >= int32_t(shaderIO.params.resolution.y))
    return;
  uint32_t idx = getCellIndex(x, y);
  SHIO_STORE(F32Buffer, shaderIO.params.dustDensity, idx, d);
}

// Get 3D velocity (vx, vy, vz) - vy is vertical (world Y axis)
vec3 getVelocity3D(int32_t x, int32_t y)
{
  uint32_t idx = getCellIndex(x, y);
  float    vx  = SHIO_LOAD(F32Buffer, shaderIO.params.velocityPrevious, 4 * idx + 0);
  float    vy  = SHIO_LOAD(F32Buffer, shaderIO.params.velocityPrevious, 4 * idx + 1);
  float    vz  = SHIO_LOAD(F32Buffer, shaderIO.params.velocityPrevious, 4 * idx + 2);
  return vec3(vx, vy, vz);
}

// Horizontal (XZ) velocity
vec2 getVelocity(int32_t x, int32_t y)
{
  vec3 v3 = getVelocity3D(x, y);
  return vec2(v3.x, v3.z);
}

void setVelocity3D(int32_t x, int32_t y, vec3 v)
{
  if(x < 0 || x >= int32_t(shaderIO.params.resolution.x) || y < 0 || y >= int32_t(shaderIO.params.resolution.y))
    return;
  uint32_t idx = getCellIndex(x, y);
  SHIO_STORE(F32Buffer, shaderIO.params.velocity, 4 * idx + 0, v.x);
  SHIO_STORE(F32Buffer, shaderIO.params.velocity, 4 * idx + 1, v.y);
  SHIO_STORE(F32Buffer, shaderIO.params.velocity, 4 * idx + 2, v.z);
  // idx + 3 is unused/padding
}

// Plant deflection state: vec4(deflectionX, deflectionZ, velocityX, velocityZ).
// Deflection = current bend; velocity = its rate of change (provides momentum).
vec4 getPlantDeflection(int32_t x, int32_t y)
{
  uint32_t idx = getCellIndex(x, y);
  return vec4(SHIO_LOAD(F32Buffer, shaderIO.params.plantDeflection, 4 * idx + 0),
              SHIO_LOAD(F32Buffer, shaderIO.params.plantDeflection, 4 * idx + 1),
              SHIO_LOAD(F32Buffer, shaderIO.params.plantDeflection, 4 * idx + 2),
              SHIO_LOAD(F32Buffer, shaderIO.params.plantDeflection, 4 * idx + 3));
}

void setPlantDeflection(int32_t x, int32_t y, vec4 state)
{
  if(x < 0 || x >= int32_t(shaderIO.params.resolution.x) || y < 0 || y >= int32_t(shaderIO.params.resolution.y))
    return;
  uint32_t idx = getCellIndex(x, y);
  SHIO_STORE(F32Buffer, shaderIO.params.plantDeflection, 4 * idx + 0, state.x);  // deflectionX
  SHIO_STORE(F32Buffer, shaderIO.params.plantDeflection, 4 * idx + 1, state.y);  // deflectionZ
  SHIO_STORE(F32Buffer, shaderIO.params.plantDeflection, 4 * idx + 2, state.z);  // velocityX
  SHIO_STORE(F32Buffer, shaderIO.params.plantDeflection, 4 * idx + 3, state.w);  // velocityZ
}

// Compute terrain gradient (slope) at a cell - returns dh/dx, dh/dz
vec2 getTerrainGradient(int32_t x, int32_t y)
{
  float hL = getHeight(x - 1, y);
  float hR = getHeight(x + 1, y);
  float hD = getHeight(x, y - 1);
  float hU = getHeight(x, y + 1);

  vec2 cellSize = getCellSize();
  return vec2((hR - hL) / (2.0 * cellSize.x), (hU - hD) / (2.0 * cellSize.y));
}

// Aircraft downwash reaching the ground at cell (x, y).  The wash spreads into
// a cone as the altitude above the local terrain grows (`heightScaledRadius`)
// and loses energy on the way down through geometric spreading and lateral /
// turbulent dissipation (`heightAttenuation`).
void emitterGroundInfluence(WindEmitter emitter, int32_t x, int32_t y, out float heightScaledRadius, out float heightAttenuation)
{
  // Get local terrain height for this grid cell
  float localTerrainHeight = getHeight(x, y);

  // Altitude above local terrain (emitter height minus local ground)
  float altitudeAboveGround = max(0.1, emitter.height - localTerrainHeight);

  // Height-based radius scaling: downwash cone spreads with altitude
  // Real aircraft downwash spreads at ~30-45 degrees as it descends
  // and turbulently mixes with surrounding air
  float coneSpreadFactor = 0.8;  // tan(~39 degrees) - wider spread
  heightScaledRadius     = emitter.radius + altitudeAboveGround * coneSpreadFactor;

  // Height-based strength attenuation. Downwash loses energy on the way
  // from rotor to ground through geometric spreading (the cone
  // cross-section grows with distance) and lateral / turbulent dissipation
  // into the surrounding air.

  // Reference height (rotor diameter)
  float refHeight = emitter.radius;

  // Geometric spreading: softened falloff for gameplay visibility
  float h                    = max(refHeight, altitudeAboveGround);
  float geometricAttenuation = refHeight / h;

  // Lateral + turbulent dissipation: exponential decay
  // ~20m characteristic length - slower decay so downwash stays visible
  float dissipationLength  = 20.0;
  float lateralDissipation = exp(-altitudeAboveGround / dissipationLength);

  // Combined: at 2x rotor height, about 0.3 for a 5 m rotor radius.
  heightAttenuation = geometricAttenuation * lateralDissipation;
}

// Ground effect of a spell flying at `spellHeight`: full up to the canopy,
// then decaying with a 15 m characteristic length, floored at 5% so very
// high spells still register.
float spellHeightFactor(float spellHeight, float canopyHeight)
{
  float heightAboveCanopy = spellHeight - canopyHeight;
  float heightFactor      = 1.0;
  if(heightAboveCanopy > 0.0)
  {
    heightFactor = exp(-heightAboveCanopy / 15.0);
    heightFactor = max(heightFactor, 0.05);
  }
  return heightFactor;
}

// 3D velocity: vertical air converts to horizontal at ground.
void updateWindGrids(int32_t x, int32_t y)
{
  int32_t width    = int32_t(shaderIO.params.resolution.x);
  int32_t height   = int32_t(shaderIO.params.resolution.y);
  vec2    worldPos = gridToWorld(x, y);

  // Get previous 3D velocity
  vec3  prevVelocity3D = getVelocity3D(x, y);
  vec2  prevVelocityH  = vec2(prevVelocity3D.x, prevVelocity3D.z);  // Horizontal
  float prevVelocityV  = prevVelocity3D.y;                          // Vertical (Y is up, negative = downward)

  // Global wind direction and speed, blended in everywhere further down.
  vec2  globalWindDir   = normalize(shaderIO.params.windParams.globalWindDirection + vec2(0.001, 0.001));
  float globalWindSpeed = shaderIO.params.windParams.globalWindStrength;

  // Start with zero - velocity comes from diffusion and emitters.  There is
  // no boundary inflow: the global wind is blended in everywhere further down
  // and the ambient breeze handles the general movement.
  vec2  targetVelocityH = vec2(0.0, 0.0);
  float targetVelocityV = 0.0;

  // === ADVECTION-DIFFUSION with proper energy decay ===

  if(x > 1 && x < width - 2 && y > 1 && y < height - 2)
  {
    // === ADVECTION: Semi-Lagrangian with accelerated time ===
    vec2 cellSize = getCellSize();
    // A fixed 1/3 s step per frame: 20x real time at 60 fps (more at higher
    // frame rates). Real wind would take minutes to cross terrain; we want seconds
    float dt = 20.0 / 60.0;

    vec2 srcPos = vec2(float(x), float(y)) - prevVelocityH * dt / cellSize;
    srcPos      = clamp(srcPos, vec2(1.0, 1.0), vec2(float(width - 2), float(height - 2)));

    ivec2 i0      = ivec2(floor(srcPos));
    vec2  fracPos = srcPos - vec2(i0);

    vec2 v00 = getVelocity(i0.x, i0.y);
    vec2 v10 = getVelocity(i0.x + 1, i0.y);
    vec2 v01 = getVelocity(i0.x, i0.y + 1);
    vec2 v11 = getVelocity(i0.x + 1, i0.y + 1);

    vec2 advectedVel = mix(mix(v00, v10, fracPos.x), mix(v01, v11, fracPos.x), fracPos.y);

    // === DIRECTION NOISE (ENERGY CONSERVING) ===
    // A smooth noise field turns the advected wind; it only REDIRECTS energy,
    // never creates it.
    float time = shaderIO.params.timeSec;

    // 2-octave noise for air density variation
    vec2  noisePos    = worldPos * 0.005;
    float octaveTime  = time * 0.0001;
    vec2  animatedPos = noisePos + vec2(octaveTime, octaveTime * 0.7);

    // First octave
    float fbmNoise =
        sin(animatedPos.x + sin(animatedPos.y * 1.1)) * 0.5 + sin(animatedPos.y * 0.9 - sin(animatedPos.x * 1.3)) * 0.3;
    // Second octave (higher frequency, lower amplitude)
    vec2 animatedPos2 = noisePos * 2.1 + vec2(octaveTime * 1.5, octaveTime);
    fbmNoise +=
        0.25 * (sin(animatedPos2.x + sin(animatedPos2.y * 1.1)) * 0.5 + sin(animatedPos2.y * 0.9 - sin(animatedPos2.x * 1.3)) * 0.3);

    // Not a gradient: the difference of two different noise functions (a
    // 1-octave field 1 m away minus the 2-octave one above), so the deflection
    // below lies along one world diagonal ((-X, +Z) / (+X, -Z)) with a smooth,
    // near-static sign field (it drifts about 2 cm/s), and turns the wind most
    // when it blows across that diagonal.
    vec2  densityGradient;
    float eps       = 1.0;
    vec2  noisePosX = (worldPos + vec2(eps, 0.0)) * 0.005;
    vec2  noisePosY = (worldPos + vec2(0.0, eps)) * 0.005;

    float noiseX    = sin(noisePosX.x + sin(noisePosX.y * 1.1) + time * 0.0001) * 0.5;
    float noiseY    = sin(noisePosY.x + sin(noisePosY.y * 1.1) + time * 0.0001) * 0.5;
    densityGradient = vec2(noiseX - fbmNoise, noiseY - fbmNoise) / eps;

    vec2 deflection = vec2(-densityGradient.y, densityGradient.x) * 1.5;

    // === TERRAIN-INFLUENCED PROPAGATION ===
    // Wind flows faster downhill, slower uphill, and deflects around terrain features
    vec2  terrainGrad = getTerrainGradient(x, y);
    float localHeight = getHeight(x, y);

    // Sample neighbor heights for local terrain roughness
    float hL              = getHeight(x - 1, y);
    float hR              = getHeight(x + 1, y);
    float hD              = getHeight(x, y - 1);
    float hU              = getHeight(x, y + 1);
    float heightVariation = abs(hL - hR) + abs(hD - hU);  // Local roughness

    // Terrain roughness adds friction (ONLY decreases energy, never adds). It
    // applies twice per step, to the advected wind and to the target below, so
    // a rough cell loses up to about 19%.
    float terrainFriction = 1.0 - clamp(heightVariation * 0.02, 0.0, 0.1);

    // === APPLY BILLOWING + TERRAIN EFFECTS (ENERGY CONSERVING) ===
    float currentSpeed = length(advectedVel);
    if(currentSpeed > 0.3)
    {
      vec2 currentDir = advectedVel / currentSpeed;

      // Add deflection from air density gradients (DIRECTION ONLY - preserves speed)
      float deflectionStrength = min(currentSpeed * 0.08, 0.8);
      vec2  perturbedDir       = normalize(currentDir + deflection * deflectionStrength);

      // Terrain gradient also deflects wind (flows around hills)
      float terrainDeflect = length(terrainGrad) * 0.3;
      vec2  terrainPerp    = vec2(-terrainGrad.y, terrainGrad.x);  // Perpendicular to slope
      if(length(terrainPerp) > 0.01)
      {
        terrainPerp  = normalize(terrainPerp);
        perturbedDir = normalize(perturbedDir + terrainPerp * terrainDeflect);
      }

      // Apply ONLY friction (energy loss, never gain)
      // Speed is preserved except for friction
      advectedVel = perturbedDir * currentSpeed * terrainFriction;
    }
    else
    {
      advectedVel *= terrainFriction;
    }

    // === MINIMAL SMOOTHING ===
    vec2 vL          = getVelocity(x - 1, y);
    vec2 vR          = getVelocity(x + 1, y);
    vec2 vD          = getVelocity(x, y - 1);
    vec2 vU          = getVelocity(x, y + 1);
    vec2 neighborAvg = (vL + vR + vD + vU) * 0.25;

    float viscosity = 0.01;
    targetVelocityH = mix(advectedVel, neighborAvg, viscosity);

    // Divergence-based decay: expanding flow loses velocity (mass conservation)
    // div(v) = dvx/dx + dvy/dy
    float divX       = (vR.x - vL.x) / (2.0 * cellSize.x);
    float divY       = (vU.y - vD.y) / (2.0 * cellSize.y);
    float divergence = divX + divY;

    // Positive divergence = expanding = velocity decreases
    // Negative divergence = converging = velocity could increase (but we clamp)
    float divDecay = 1.0 - clamp(divergence * 0.5, 0.0, 0.1);
    targetVelocityH *= divDecay;

    // Base ground friction + terrain roughness (very minimal to preserve wind)
    targetVelocityH *= 0.9995 * terrainFriction;
  }
  else
  {
    // Edge/outflow: mild decay toward zero
    targetVelocityH = prevVelocityH * 0.99;
  }

  // Convert vertical to horizontal (slope deflection) - only for aircraft downwash
  float downwardMag = max(0.0, -prevVelocityV);
  if(downwardMag > 0.5)  // Only significant downward flow
  {
    vec2  terrainGradLocal = getTerrainGradient(x, y);
    float slopeMag         = length(terrainGradLocal);
    if(slopeMag > 0.001)
    {
      // Force deflection to go downhill to avoid uphill bias on slopes
      vec2 downhillDir = -terrainGradLocal / slopeMag;
      targetVelocityH += downhillDir * downwardMag * 0.5;
    }
  }

  // Terrain slope influence - wind flows preferentially downhill (ENERGY CONSERVING)
  // Only changes DIRECTION, speed changes are friction-only (decreases)
  vec2  terrainGradLocal = getTerrainGradient(x, y);
  float slopeMagnitude   = length(terrainGradLocal);
  float currentSpeed     = length(targetVelocityH);

  if(slopeMagnitude > 0.02 && currentSpeed > 0.1)
  {
    vec2 downhillDir = -terrainGradLocal / slopeMagnitude;

    // Slope influence scales with terrain steepness
    float slopeInfluence = slopeMagnitude * shaderIO.params.windParams.terrainInfluence * 0.25;
    slopeInfluence       = min(slopeInfluence, 0.3);  // Max 30% direction change

    // Bias direction toward downhill (DIRECTION ONLY)
    vec2 currentDir = targetVelocityH / currentSpeed;
    vec2 biasedDir  = normalize(mix(currentDir, downhillDir, slopeInfluence));

    // Going uphill loses energy (friction), going downhill preserves it
    // But NEVER add energy - max speedMod is 1.0
    float flowAlignment = dot(currentDir, downhillDir);                            // +1 = downhill, -1 = uphill
    float speedMod      = 1.0 - max(0.0, -flowAlignment) * slopeMagnitude * 0.15;  // Uphill friction only
    speedMod            = clamp(speedMod, 0.7, 1.0);                               // Max 30% friction loss

    targetVelocityH = biasedDir * currentSpeed * speedMod;
  }

  // === PART 2: Direct emitter influence ===
  // Inject BOTH downward velocity AND radial horizontal spread
  // Direction comes from the emitter position (radially outward)
  for(uint32_t i = 0; i < shaderIO.params.activeEmitterCount; i++)
  {
    WindEmitter emitter = SHIO_LOAD(WindEmitterBuffer, shaderIO.params.emitters, i);
    if((emitter.flags & EMITTER_FLAG_ACTIVE) == 0)
      continue;

    vec2  toCell   = worldPos - emitter.position;
    float dist     = length(toCell);
    float safeDist = max(dist, 0.01);
    vec2  dir      = toCell / safeDist;  // Direction AWAY from emitter (safe near center)

    // Check if this is an impulse (explosion) - instant horizontal blast
    if((emitter.flags & EMITTER_FLAG_IMPULSE) != 0)
    {
      if(dist < emitter.radius)
      {
        float normalizedDist = dist / emitter.radius;
        // Stronger falloff for explosions - more impact close, still felt far
        float falloff = 1.0 / (normalizedDist * normalizedDist + 0.05);
        falloff       = min(falloff, 20.0);
        // Stronger multiplier for visible explosion effect
        targetVelocityH += dir * emitter.strength * falloff * 0.5;
      }
    }
    else
    {
      // Regular emitter (aircraft) - with realistic atmospheric physics
      float scaledRadius;
      float heightAtten;
      emitterGroundInfluence(emitter, x, y, scaledRadius, heightAtten);

      if(dist > scaledRadius * 1.5)
        continue;

      float normalizedDist = dist / scaledRadius;

      // Soft Gaussian falloff: about 61% of the peak at the radius.
      float falloff = exp(-normalizedDist * normalizedDist * 0.5);

      // Inject DOWNWARD velocity
      targetVelocityV += -emitter.strength * falloff * heightAtten * 3.0;

      // Radial horizontal velocity (avoid hard dead zone at center)
      if(dist > 0.001)
      {
        targetVelocityH += dir * emitter.strength * falloff * heightAtten * 5.0;
      }
    }
  }

  // === PART 3: Direct spell influence (with height attenuation) ===
  float terrainH = getHeight(x, y);
  float canopyH  = terrainH + 12.0;

  for(uint32_t i = 0; i < shaderIO.params.activeSpellPointCount; i++)
  {
    SpellTrajectoryPoint spell = SHIO_LOAD(SpellTrajectoryPointBuffer, shaderIO.params.spellTrajectory, i);

    vec2  toCell       = worldPos - spell.position;
    float dist         = length(toCell);
    float effectRadius = max(spell.radius, 12.0);

    if(dist < 0.5 || dist > effectRadius)
      continue;

    vec2  dir     = toCell / dist;
    float falloff = 1.0 - clamp(dist / effectRadius, 0.0, 1.0);
    falloff       = falloff * falloff;

    // Height attenuation similar to aircraft downwash
    // High-flying spells have much less ground effect
    float heightFactor = spellHeightFactor(spell.height, canopyH);

    // Spells push air horizontally
    targetVelocityH += dir * spell.strength * falloff * heightFactor * 0.15;
  }

  // Clamp target velocity magnitudes
  float targetMagH = length(targetVelocityH);
  if(targetMagH > 50.0)
    targetVelocityH = targetVelocityH / targetMagH * 50.0;
  targetVelocityV = clamp(targetVelocityV, -50.0, 10.0);  // Allow strong downward, weak upward

  // Temporal smoothing - balance between stability and responsiveness
  float smoothingH = 0.5;  // 50% blend with previous
  float smoothingV = 0.6;

  vec2  velocityH = mix(targetVelocityH, prevVelocityH, smoothingH);
  float velocityV = mix(targetVelocityV, prevVelocityV, smoothingV);

  // Global wind: gentle persistent background force everywhere.
  // Framerate-independent blend so emitter effects still dominate locally
  // while the user's wind parameter is always felt.
  float globalWindRate  = 1.0;  // ~1 s time-constant for convergence
  float globalWindBlend = 1.0 - exp(-shaderIO.params.deltaTime * globalWindRate);
  velocityH             = mix(velocityH, globalWindDir * globalWindSpeed, globalWindBlend);

  // Vertical velocity decays
  velocityV = velocityV * 0.98;

  // Store 3D velocity
  setVelocity3D(x, y, vec3(velocityH.x, velocityV, velocityH.y));

  // NOTE: LOD magnitude is updated AFTER plant deflection calculation (below)
  // to use deflection magnitude instead of raw wind velocity.
  // This ensures LOD decisions match the actual plant animation.
  uint32_t idx = getCellIndex(x, y);

  // === DUST SIMULATION ===
  // Dust is kicked up by wind, advects with wind, diffuses, and settles over time
  float prevDust     = getDustDensity(x, y);
  float verticalDown = max(0.0, -velocityV);
  float windSpeed    = length(velocityH) + verticalDown * 0.5;  // Include downwash for dust kickup

  // 1. Kick up dust when wind exceeds threshold (with smooth ramp)
  float kickupThreshold = 0.5;    // Lower threshold for gradual start
  float kickupRate      = 0.015;  // How fast dust is kicked up
  float kickup          = 0.0;
  if(windSpeed > kickupThreshold)
  {
    float excessWind = windSpeed - kickupThreshold;
    // Smooth ramp-up: starts gentle, increases with wind
    kickup = excessWind * excessWind * kickupRate;
  }

  // 2. Advection - dust moves with wind (sample upwind)
  vec2 cellSize     = getCellSize();
  vec2 upwindOffset = -velocityH * shaderIO.params.deltaTime / cellSize;

  // Bilinear sample from upwind position
  vec2  upwindPos  = vec2(float(x), float(y)) + upwindOffset;
  ivec2 upwindCell = ivec2(floor(upwindPos));
  vec2  fracPos    = upwindPos - vec2(upwindCell);

  float d00 = getDustDensity(upwindCell.x, upwindCell.y);
  float d10 = getDustDensity(upwindCell.x + 1, upwindCell.y);
  float d01 = getDustDensity(upwindCell.x, upwindCell.y + 1);
  float d11 = getDustDensity(upwindCell.x + 1, upwindCell.y + 1);

  float advectedDust = mix(mix(d00, d10, fracPos.x), mix(d01, d11, fracPos.x), fracPos.y);

  // 3. Diffusion - dust spreads to neighbors (smooths out harsh edges)
  float dL            = getDustDensity(x - 1, y);
  float dR            = getDustDensity(x + 1, y);
  float dD            = getDustDensity(x, y - 1);
  float dU            = getDustDensity(x, y + 1);
  float neighborAvg   = (dL + dR + dD + dU) * 0.25;
  float diffusionRate = 0.08;  // How fast dust spreads spatially
  float diffusedDust  = mix(advectedDust, neighborAvg, diffusionRate);

  // 4. Settling - dust slowly falls back to the ground, a fraction of the
  // density per frame (at 60 fps: thin dust in ~90 s, dense dust (4+) in ~30
  // s). Denser dust settles faster.
  float baseSettlingRate = 0.001;
  float heightFactor     = sqrt(max(0.0, prevDust));  // grows with the density
  float settlingRate     = baseSettlingRate * (1.0 + heightFactor * 2.5);

  // 5. Combine: diffused/advected dust + new kickup - settling
  float newDust = diffusedDust + kickup - prevDust * settlingRate;

  // Clamp to valid range
  newDust = clamp(newDust, 0.0, 20.0);

  setDustDensity(x, y, newDust);

  // === WATER DISTURBANCE ===
  //
  // Same shape as the dust above, and for the same reason: the water needs to
  // remember.  Fed by the horizontal divergence of the air rather than its
  // speed, because divergence is what says air is arriving at the surface here
  // -- ambient wind, however fast, is close to divergence-free, while a downwash
  // or a blast spreads radially and is not.  Speed alone has no spatial
  // structure to offer: a rotor's wash covers a whole pond as a near-uniform
  // plateau.
  //
  // Rises fast and falls slowly, which is what a stirred surface does.  The
  // decay is what gives a wake behind a moving craft and what stops a detonation
  // being a single frame of foam.
  {
    float prevStir = getWaterDisturbance(x, y);

    // Two central differences, one at each of two widths, averaged.  The noise
    // this rejects is in the divergence, so it is filtered here on the way in;
    // smoothing the stored field instead is a different operation, and not a
    // safe one -- see the note by kStirSpread.
    vec2  wxp  = getVelocity(x + 1, y);
    vec2  wxm  = getVelocity(x - 1, y);
    vec2  wyp  = getVelocity(x, y + 1);
    vec2  wym  = getVelocity(x, y - 1);
    vec2  wxp2 = getVelocity(x + 2, y);
    vec2  wxm2 = getVelocity(x - 2, y);
    vec2  wyp2 = getVelocity(x, y + 2);
    vec2  wym2 = getVelocity(x, y - 2);
    float div1 = (wxp.x - wxm.x) / max(2.0 * cellSize.x, 1e-3) + (wyp.y - wym.y) / max(2.0 * cellSize.y, 1e-3);
    float div2 = (wxp2.x - wxm2.x) / max(4.0 * cellSize.x, 1e-3) + (wyp2.y - wym2.y) / max(4.0 * cellSize.y, 1e-3);
    float divergence = 0.5 * (div1 + div2);

    // The fall is much slower than the rise.  A quick rise marks clear water
    // promptly as a craft flies into it; a fall of several seconds is what
    // leaves a wake behind a moving source rather than a disc stuck under it.
    const float kStirRise = 1.1;   // per second, toward the driven level
    const float kStirFall = 0.30;  // per second, back to still water

    // No ambient floor.  The field is already zero across a calm lake without
    // one, so a floor has nothing to remove and only subtracts from real
    // sources: divergence from a rotor or a detonation is smaller than it looks.
    // The gain is set against the measured field -- a 0.45-strength source peaks
    // near 0.09 1/s of divergence.
    float target  = clamp(max(divergence, 0.0) * 5.0, 0.0, 1.0);
    float rate    = (target > prevStir) ? kStirRise : kStirFall;
    float newStir = mix(prevStir, target, clamp(rate * shaderIO.params.deltaTime, 0.0, 1.0));

    // Spread it, the way the dust is diffused above.  The divergence coming out
    // of a diffusion solve is spatially noisy and integrating a noisy source
    // keeps the noise, which breaks the disturbance into scattered islands of
    // foam instead of one patch under the source.
    float stirL = getWaterDisturbance(x - 1, y);
    float stirR = getWaterDisturbance(x + 1, y);
    float stirD = getWaterDisturbance(x, y - 1);
    float stirU = getWaterDisturbance(x, y + 1);
    float neigh = 0.25 * (stirL + stirR + stirD + stirU);
    // An average, not a maximum: max() is a dilation, so the disturbance would
    // march outward every frame and fill the pond regardless of the source.
    //
    // And it must be a SMALL average.  This runs every frame on the stored
    // field, which makes it a diffusion rather than a filter -- the steady-state
    // spread is roughly cell * sqrt(rate * fps / kStirFall), so a rate of 0.35
    // at sixty frames a second reaches eight cells and more, flattening the
    // whole lake to a uniform value with no peak under the source.  At 0.02 the
    // same expression spreads the wash a couple of cells, which is what it is
    // for.
    const float kStirSpread = 0.02;
    newStir                 = mix(newStir, neigh, kStirSpread);

    setWaterDisturbance(x, y, clamp(newStir, 0.0, 1.0));
  }

  // === TREE DEFLECTION WITH INERTIA (Spring-Damper System) ===
  // Trees have mass and don't instantly follow wind changes.
  // We model this as a spring-damper where:
  // - Spring pulls deflection toward the target (current wind + ambient breeze)
  // - Damping prevents infinite oscillation
  // - Mass provides momentum (deflection continues after wind stops)
  //
  // This gives natural-looking plant sway with:
  // - Gradual response to wind changes
  // - Overshoot and oscillation during gusts
  // - Smooth settling to the ambient breeze (zero only at wind strength 0)

  vec4 deflState    = getPlantDeflection(x, y);
  vec2 currentDefl  = deflState.xy;  // Current plant bend direction/magnitude
  vec2 deflVelocity = deflState.zw;  // Rate of change of bend

  // === AMBIENT BREEZE ===
  // Simple constant direction - reuses globalWindDir defined earlier in this function
  vec2 ambientBreeze = globalWindDir * shaderIO.params.breezeStrength;

  // Target deflection = wind velocity + ambient breeze
  vec2 targetDefl = velocityH + ambientBreeze;

  // === SPRING-DAMPER === (mass = 1, so acceleration = force)
  vec2 displacement = targetDefl - currentDefl;

  // Use squared magnitude to avoid sqrt for threshold check
  float dispMagSq = dot(displacement, displacement);

  // Non-linear spring only for extreme cases (dispMag > 5.0 means dispMagSq > 25.0)
  float effectiveSpring = 3.0;  // springConstant
  if(dispMagSq > 25.0)
  {
    float dispMag   = sqrt(dispMagSq);
    effectiveSpring = 15.0 / dispMag;  // 3.0 * 5.0 / dispMag
  }

  // Spring + damping force (mass=1.0 so acceleration = force)
  vec2 acceleration = effectiveSpring * displacement - 1.8 * deflVelocity;

  // Integration (semi-implicit Euler)
  float dt     = shaderIO.params.deltaTime;
  deflVelocity = deflVelocity * 0.995 + acceleration * dt;  // Combined damping
  currentDefl += deflVelocity * dt;

  // Store updated state
  setPlantDeflection(x, y, vec4(currentDefl, deflVelocity));

  // Update peak magnitude for LOD decisions
  // Use squared magnitude comparison to avoid sqrt when possible
  float deflMagSq    = dot(currentDefl, currentDefl);
  float previousPeak = SHIO_LOAD(F32Buffer, shaderIO.params.windLodMagnitude, idx);
  float decayedPeakSq = previousPeak * previousPeak * shaderIO.params.windLodDecayRate * shaderIO.params.windLodDecayRate;

  // Only compute sqrt if we need to update (deflection larger than decayed peak)
  float newPeak = previousPeak * shaderIO.params.windLodDecayRate;
  if(deflMagSq > decayedPeakSq)
  {
    newPeak = sqrt(deflMagSq);
  }
  SHIO_STORE(F32Buffer, shaderIO.params.windLodMagnitude, idx, newPeak);
}

void initializeGrids(int32_t x, int32_t y)
{
  uint32_t idx = getCellIndex(x, y);

  // Get global wind parameters
  vec2  windDir   = normalize(shaderIO.params.windParams.globalWindDirection + vec2(0.001, 0.001));
  float windSpeed = shaderIO.params.windParams.globalWindStrength;

  // Initialize velocity to global wind everywhere
  vec2 initVelocity = windDir * windSpeed;
  setVelocity3D(x, y, vec3(initVelocity.x, 0.0, initVelocity.y));

  // Initialize dust density and water disturbance to zero
  setDustDensity(x, y, 0.0);
  setWaterDisturbance(x, y, 0.0);

  // Initialize plant deflection to include the ambient breeze, so plants do not
  // start from rest (they do at wind strength 0)
  vec2 initDeflection = initVelocity + windDir * shaderIO.params.breezeStrength;  // Add ambient in wind direction
  setPlantDeflection(x, y, vec4(initDeflection.x, initDeflection.y, 0.0, 0.0));

  // Initialize LOD magnitude to deflection magnitude (matches plant animation)
  SHIO_STORE(F32Buffer, shaderIO.params.windLodMagnitude, idx, length(initDeflection));
}

COMPUTE_ENTRY(main, workgroupSize, 1, 1)
{
  uint32_t threadIndex = gl_GlobalInvocationID.x;

  if(threadIndex >= shaderIO.params.resolution.x * shaderIO.params.resolution.y)
    return;

  int32_t x = int32_t(threadIndex % shaderIO.params.resolution.x);
  int32_t y = int32_t(threadIndex / shaderIO.params.resolution.x);

  // Pass 0: velocity, dust, water disturbance and plant deflection
  if(shaderIO.params.passIndex == 0)
  {
    updateWindGrids(x, y);
    return;
  }

  // Pass 1: grid initialization (scene load and each reset)
  if(shaderIO.params.passIndex == 1)
  {
    initializeGrids(x, y);
    return;
  }
}
