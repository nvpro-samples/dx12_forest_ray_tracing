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

#pragma once

#include <array>
#include <vector>

#include "resources.hpp"
#include "shaders/scene/wind_shaderio.h"
#include "terrain_generator.hpp"

// 2D wind solver running entirely on the GPU.
//
// Cadence:
//   - `init` once on scene load (velocity / dust / plant deflection /
//     LOD-magnitude buffers sized from the terrain extent).
//   - `update` once per frame; dispatches `shaders/scene/wind_update.comp.hlsl`
//     (the velocity pass, preceded by an init pass after a reset), advancing
//     the velocity, dust density, water disturbance, plant deflection and
//     peak-magnitude LOD buffers.  The buffers are read
//     by the forest BLAS-deformation, water and dust-marching shaders.
//
// Emitters: `addEmitter` / `addAircraftEmitter` / `addExplosionEmitter`
// register CPU-side records that are uploaded to `m_emitterBuffer` every
// frame (by `update`, or by `updateWithoutSolver` while the solver does not
// run).  Spells set via `setActiveSpells` populate
// `m_spellTrajectoryBuffer` (read by the same compute shader, which pushes
// air away from the trail).
class WindDx12
{
public:
  struct InitInfo
  {
    glm::uvec2           resolution;
    terraingen::Terrain* terrain;
    glm::vec2            windGridSize;  // World-space extent of the wind grid in meters
  };

  // Returns false when the wind compute pipeline could not be created.
  bool init(Resources& res, const InitInfo& info);

  void deinit(Resources& res);

  // Defaults are tuned for the forest demo.  The wind shader reads
  // terrainInfluence, globalWindStrength and globalWindDirection; the
  // turbulence pair only feeds the audio gust model
  // (ForestElement::updateAudio).  `globalWindStrength` follows
  // Renderer::m_windStrength every frame in both wind modes (the aircraft drag
  // and the wind bed read it).
  struct WindParams
  {
    float     terrainInfluence    = 0.3f;  // downhill pull, 0..1 (slopes still deflect and slow the wind at 0)
    float     globalWindStrength  = 2.0f;
    glm::vec2 globalWindDirection = {1.0f, 0.0f};  // unit length: Aircraft::ambientWindVelocity scales it by the strength
    float     turbulenceScale     = 0.05f;
    float     turbulenceStrength  = 0.1f;
  };

  // Returns the emitter ID, or -1 if `MAX_WIND_EMITTERS` is reached.
  int32_t addEmitter(glm::vec2 position, float strength, float radius, uint32_t flags = wind_shaderio::EMITTER_FLAG_ACTIVE);

  void updateEmitterWithPhase(int32_t id, glm::vec2 position, float strength, float radius, float height, float phase);

  void removeEmitter(int32_t id);

  // Aircraft drive downwash: a steady push at its position; the frequency and
  // phase are recorded but no shader reads them for a downwash.  Caller still
  // has to drive the position every frame.
  int32_t addAircraftEmitter(glm::vec2 position, float strength, float radius, float frequency);

  // Auto-decays via `updateExplosions`; caller does not have to free. A blast
  // reaches 40 m (kBlastRadius in wind_dx12.cpp).
  int32_t addExplosionEmitter(glm::vec2 position, float strength);

  void setFanEnabled(bool enabled);
  void setFanPosition(glm::vec2 position, float strength, float radius);

  struct ActiveSpell
  {
    glm::vec2 position;
    float     height;
    float     strength;
    float     radius;
  };

  // Replaces the per-frame spell trajectory list wholesale; call before
  // `update` so the compute shader sees this frame's spells.
  void setActiveSpells(const std::vector<ActiveSpell>& spells);

  void addSpellImpact(glm::vec2 position, float strength);

  struct UpdateInfo
  {
    float deltaTime    = 0.016f;
    float timeSec      = 0.0f;
    float windStrength = 0.3f;
  };

  // Per-frame entry point: uploads the emitter / spell-trajectory tables, then
  // dispatches `wind_update.comp.hlsl` for the velocity pass (plus a one-off
  // init pass after a reset).  While the field is still (no continuous update,
  // no blast) or the pipeline failed to compile, only the emitter table is
  // uploaded.
  void update(dx12::CommandList cmd, Resources& res, const UpdateInfo& info);

  // Uploads the emitter table and orders its readers after the copy. The water
  // rings (terrain build and ray tracing) read it in every wind mode, and the
  // aircraft keep moving their emitters while the solver does not run.
  void uploadEmitterTable(dx12::CommandList cmd, Resources& res);

  // Random breeze, where the solver does not run: blasts keep ageing out, the
  // dust and water-stir grids the fog and water read are cleared once, and the
  // emitter table is uploaded. The velocity, plant-deflection and wind-LOD grids
  // keep the solver's last state.
  void updateWithoutSolver(dx12::CommandList cmd, Resources& res, float deltaTime);

  // `solverRuns` is false under Random breeze: the solver controls are then
  // disabled, the audio gust pair (turbulenceScale / turbulenceStrength) is not.
  void onUIRender(bool solverRuns);

  dx12::Buffer getVelocityBuffer() const { return m_velocityBuffer; }
  // The water surface reads this directly to raise rings around whatever is
  // disturbing it. Only the address is needed: the emitters carry their own
  // active flag, so no count has to be kept in sync.
  dx12::Buffer getEmitterBuffer() const { return m_emitterBuffer; }
  // How many slots are worth scanning: the water surface walks this list per
  // vertex and per shaded pixel, so it must not scan all MAX_WIND_EMITTERS.
  uint32_t     getActiveEmitterCount() const { return m_activeEmitterCount; }
  dx12::Buffer getDustDensityBuffer() const { return m_dustDensityBuffer; }
  dx12::Buffer getWaterDisturbanceBuffer() const { return m_waterDisturbanceBuffer; }
  dx12::Buffer getPlantDeflectionBuffer() const { return m_plantDeflectionBuffer; }
  dx12::Buffer getWindLodMagnitudeBuffer() const { return m_windLodMagnitudeBuffer; }
  glm::uvec2   getResolution() const { return m_resolution; }

  // Get/Set wind field parameters
  WindParams&       getWindParams() { return m_windParams; }
  const WindParams& getWindParams() const { return m_windParams; }

  // Request a simulation reset
  void requestReset()
  {
    m_shaderIO.params.frameIndex = 0;
    m_requestUpdate              = true;
  }

  // Effect strength multipliers
  float getSpellTrajectoryStrength() const { return m_spellTrajectoryStrength; }

  // Hot-reload shader pipeline
  void recompilePipeline(Resources& res);

private:
  dx12::Buffer m_velocityBuffer;          // vec4 per cell: (vx, vy, vz, unused)
  dx12::Buffer m_dustDensityBuffer;       // float per cell, sampled by the dust ray-march shader
  dx12::Buffer m_waterDisturbanceBuffer;  // float per cell, how stirred the water is; see the water shading
  // Copies of the three grids above, taken before the velocity pass reads them
  // (see ShaderParameters::velocityPrevious).
  dx12::Buffer m_velocityPreviousBuffer;
  dx12::Buffer m_dustDensityPreviousBuffer;
  dx12::Buffer m_waterDisturbancePreviousBuffer;
  dx12::Buffer m_plantDeflectionBuffer;   // vec4 per cell: (deflection.xz, velocity.xz); read by the BLAS deformer
  dx12::Buffer m_windLodMagnitudeBuffer;  // peak plant-deflection magnitude per cell with `m_windLodDecayRate` decay; drives LOD switches
  dx12::Buffer m_heights;  // local copy of the terrain heights (cached so we don't depend on terrain ownership)
  dx12::Buffer m_emitterBuffer;
  dx12::Buffer m_spellTrajectoryBuffer;

  // Grid parameters
  glm::uvec2 m_resolution;
  glm::vec2  m_windGridSize;

  // Simulation parameters
  WindParams m_windParams;

  float m_spellTrajectoryStrength = 0.05f;
  float m_explosionStrength       = 0.01f;

  // Per-frame decay applied to `m_windLodMagnitudeBuffer`.  0.98 decays a
  // peak to under 10% in ~2 s at 60 fps, which is what the LOD switching is
  // tuned against — raising it keeps plants in the wind-deformed LOD longer.
  float m_windLodDecayRate = 0.98f;

  int32_t m_fanEmitterId = -1;
  bool    m_fanEnabled   = false;

  // Emitter management
  std::array<wind_shaderio::WindEmitter, wind_shaderio::MAX_WIND_EMITTERS>         m_emitters;
  uint32_t                                                                         m_activeEmitterCount = 0;

  // Spell trajectory
  std::vector<wind_shaderio::SpellTrajectoryPoint> m_spellTrajectoryPoints;

  // Explosion decay tracking
  struct ExplosionEmitter
  {
    int32_t id;
    float   initialStrength;
    float   age;
  };
  std::vector<ExplosionEmitter> m_explosionEmitters;

  // Pipeline state: the single wind_update.comp.hlsl pipeline (global root signature,
  // dispatched once per pass).
  dx12::ComPtr<ID3D12PipelineState> m_pipeline;

  [[nodiscard]] bool initPipelines(Resources& res);
  bool               deinitPipelines(Resources& res);

  // Update emitter buffer on GPU (inline upload through the context's ring)
  void uploadEmitters(dx12::CommandList cmd, Resources& res);

  // Update spell trajectory buffer on GPU
  void uploadSpellTrajectory(dx12::CommandList cmd, Resources& res);

  // Update explosion emitters (decay/remove)
  void updateExplosions(float deltaTime);

  bool m_requestUpdate    = false;
  bool m_continuousUpdate = true;
  // True once the solver wrote the dust / water-stir grids; updateWithoutSolver
  // clears them once.
  bool m_solverGridsLive = false;

  wind_shaderio::ShaderIO m_shaderIO = {};
};
