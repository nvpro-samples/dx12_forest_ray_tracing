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

#include <algorithm>
#include <cmath>
#include "wind_dx12.hpp"
#include "shaders/scene/wind_shaderio.h"
#include "scene_dx12.hpp"
#include <glm/gtc/constants.hpp>
#include <imgui.h>

// Wind compute shader path, shared by initPipelines and recompilePipeline.
static constexpr const char* kWindUpdateShaderPath = "scene/wind_update.comp.hlsl";

// Allocates every persistent buffer (velocity, dust, water disturbance,
// plant deflection, LOD magnitude, terrain heights, emitter table, spell
// trajectory) and compiles the wind compute pipeline.  The buffers exist even
// when the pipeline fails (false), so the scene can hold their addresses and a
// hot reload can bring the simulation up.
bool WindDx12::init(Resources& res, const InitInfo& info)
{
  m_resolution = info.resolution;
  m_windGridSize = info.windGridSize.x > 0 ? info.windGridSize : glm::vec2(info.terrain->size);

  m_shaderIO.params.frameIndex = 0;
  m_shaderIO.params.resolution   = info.resolution;
  m_shaderIO.params.windGridSize = m_windGridSize;

  for(auto& emitter : m_emitters)
  {
    emitter = {};
  }

  {
    const uint64_t bufferSize = sizeof(float) * info.resolution.x * info.resolution.y;

    // vec4 per cell: (vx, vy, vz, unused).  `vy` comes from the downward
    // emitters (aircraft, fan, walking wake); on sloped ground the wind
    // shader turns it into downhill flow, elsewhere it decays.
    NVDX12_CHECK(res.allocator->createBuffer(m_velocityBuffer, 4 * bufferSize));
    dx12::setDebugName(m_velocityBuffer.buffer.Get(), "Wind - air velocities");
    res.memoryTracker.addResource("Wind - air velocities", {MemoryTracker::eDeviceBuffer, 4 * bufferSize});

    NVDX12_CHECK(res.allocator->createBuffer(m_windLodMagnitudeBuffer, bufferSize));
    dx12::setDebugName(m_windLodMagnitudeBuffer.buffer.Get(), "Wind - LOD magnitude");
    res.memoryTracker.addResource("Wind - LOD magnitude", {MemoryTracker::eDeviceBuffer, bufferSize});

    NVDX12_CHECK(res.allocator->createBuffer(m_dustDensityBuffer, bufferSize));
    dx12::setDebugName(m_dustDensityBuffer.buffer.Get(), "Wind - dust density");
    res.memoryTracker.addResource("Wind - dust density", {MemoryTracker::eDeviceBuffer, bufferSize});

    // How stirred the water is, one float per cell, integrated exactly like the
    // dust above rather than read off the instantaneous divergence of the air.
    // The divergence is a statement about right now and has no memory: a wake
    // would vanish the moment a craft moved off it, and a blast would be a
    // single frame of foam. Water keeps moving after the thing that moved it has
    // gone, and that is a property of the field, not of the shading.
    NVDX12_CHECK(res.allocator->createBuffer(m_waterDisturbanceBuffer, bufferSize));
    dx12::setDebugName(m_waterDisturbanceBuffer.buffer.Get(), "Wind - water disturbance");
    res.memoryTracker.addResource("Wind - water disturbance", {MemoryTracker::eDeviceBuffer, bufferSize});

    // The velocity pass reads neighboring cells, which other groups of the
    // same dispatch write; it reads them from these copies instead.
    NVDX12_CHECK(res.allocator->createBuffer(m_velocityPreviousBuffer, m_velocityBuffer.bufferSize));
    dx12::setDebugName(m_velocityPreviousBuffer.buffer.Get(), "Wind - previous air velocities");
    NVDX12_CHECK(res.allocator->createBuffer(m_dustDensityPreviousBuffer, bufferSize));
    dx12::setDebugName(m_dustDensityPreviousBuffer.buffer.Get(), "Wind - previous dust density");
    NVDX12_CHECK(res.allocator->createBuffer(m_waterDisturbancePreviousBuffer, bufferSize));
    dx12::setDebugName(m_waterDisturbancePreviousBuffer.buffer.Get(), "Wind - previous water disturbance");
    res.memoryTracker.addResource("Wind - previous grids", {MemoryTracker::eDeviceBuffer, 6 * bufferSize});

    // vec4 per cell: (deflection.xz, velocity.xz).  Adds inertia so
    // plants do not snap to the new wind direction the instant the
    // velocity field changes — they overshoot and oscillate back.
    NVDX12_CHECK(res.allocator->createBuffer(m_plantDeflectionBuffer, 4 * bufferSize));
    dx12::setDebugName(m_plantDeflectionBuffer.buffer.Get(), "Wind - plant deflection");
    res.memoryTracker.addResource("Wind - plant deflection", {MemoryTracker::eDeviceBuffer, 4 * bufferSize});

    const uint64_t emitterBufferSize = sizeof(wind_shaderio::WindEmitter) * wind_shaderio::MAX_WIND_EMITTERS;
    NVDX12_CHECK(res.allocator->createBuffer(m_emitterBuffer, emitterBufferSize));
    dx12::setDebugName(m_emitterBuffer.buffer.Get(), "Wind - emitters");
    res.memoryTracker.addResource("Wind - emitters", {MemoryTracker::eDeviceBuffer, emitterBufferSize});

    const uint64_t spellBufferSize = sizeof(wind_shaderio::SpellTrajectoryPoint) * wind_shaderio::MAX_SPELL_TRAJECTORY_POINTS;
    NVDX12_CHECK(res.allocator->createBuffer(m_spellTrajectoryBuffer, spellBufferSize));
    dx12::setDebugName(m_spellTrajectoryBuffer.buffer.Get(), "Wind - spell trajectory");
    res.memoryTracker.addResource("Wind - spell trajectory", {MemoryTracker::eDeviceBuffer, spellBufferSize});
  }

  // Cache the terrain heights into a wind-grid-sized buffer.  We do
  // not own the source terrain, so we copy rather than referencing it
  // — keeps `WindDx12` independent of terrain re-allocation.
  {
    std::vector<float> heights(info.resolution.x * info.resolution.y);
    for(uint32_t y = 0; y < info.resolution.y; y++)
    {
      for(uint32_t x = 0; x < info.resolution.x; x++)
      {
        // Cell x sits at uv = x / resolution, as in `gridToWorld()`
        // (scene/wind_shaderio.h) and the bilinear readers
        // (windGridFootprint); this formula must match it exactly, otherwise
        // the wind solver and the terrain heights are off by half a cell.
        float uvX      = float(x) / float(info.resolution.x);
        float uvY      = float(y) / float(info.resolution.y);
        float terrainX = (uvX - 0.5f) * m_windGridSize.x;
        float terrainY = (uvY - 0.5f) * m_windGridSize.y;

        // Heights are meters above the terrain's lowest sample; the 0.1 m
        // floor only lifts the lowest cells.
        float height = std::max(0.1f, info.terrain->getFromAbsoluteCoordinates(terrainX, terrainY).height);
        heights[y * info.resolution.x + x] = height;
      }
    }

    dx12::ScopeCommandList cmd(*res.context);

    NVDX12_CHECK(res.allocator->createBuffer(m_heights, std::span(heights).size_bytes()));
    dx12::setDebugName(m_heights.buffer.Get(), "Wind - height map");
    NVDX12_CHECK(res.uploader->appendBuffer(m_heights, 0, std::span(heights)));
    res.flushUploads();
    res.memoryTracker.addResource("Wind - height map", {MemoryTracker::eDeviceBuffer, m_heights.bufferSize});

    // Only the custom-wind simulation's first pass seeds the grids, but the
    // water, fog and forest LOD passes read them in every wind mode: start from
    // zero. The emitter table too: the water rings read it while uploads stop
    // with the simulation.
    for(const dx12::Buffer* grid : {&m_velocityBuffer, &m_windLodMagnitudeBuffer, &m_dustDensityBuffer, &m_waterDisturbanceBuffer,
                                    &m_velocityPreviousBuffer, &m_dustDensityPreviousBuffer, &m_waterDisturbancePreviousBuffer,
                                    &m_plantDeflectionBuffer, &m_emitterBuffer, &m_spellTrajectoryBuffer})
    {
      dx12::cmdFillBuffer(cmd, *res.context, *grid, 0, ~0ull, 0u);
    }
  }

  return initPipelines(res);
}

void WindDx12::deinit(Resources& res)
{
  deinitPipelines(res);

  res.allocator->destroyBuffer(m_velocityBuffer);
  res.allocator->destroyBuffer(m_dustDensityBuffer);
  res.allocator->destroyBuffer(m_waterDisturbanceBuffer);
  res.allocator->destroyBuffer(m_velocityPreviousBuffer);
  res.allocator->destroyBuffer(m_dustDensityPreviousBuffer);
  res.allocator->destroyBuffer(m_waterDisturbancePreviousBuffer);
  res.allocator->destroyBuffer(m_plantDeflectionBuffer);
  res.allocator->destroyBuffer(m_windLodMagnitudeBuffer);
  res.allocator->destroyBuffer(m_heights);
  res.allocator->destroyBuffer(m_emitterBuffer);
  res.allocator->destroyBuffer(m_spellTrajectoryBuffer);

  m_shaderIO           = {};
  m_activeEmitterCount = 0;
  m_spellTrajectoryPoints.clear();
  m_explosionEmitters.clear();
}

int32_t WindDx12::addEmitter(glm::vec2 position, float strength, float radius, uint32_t flags)
{
  // Linear scan for a free slot.  The fixed-size array keeps the GPU
  // upload simple; if this becomes a hotspot, switch to a free-list.
  for(uint32_t i = 0; i < wind_shaderio::MAX_WIND_EMITTERS; i++)
  {
    if((m_emitters[i].flags & wind_shaderio::EMITTER_FLAG_ACTIVE) == 0)
    {
      m_emitters[i].position  = position;
      m_emitters[i].strength  = strength;
      m_emitters[i].radius    = radius;
      m_emitters[i].frequency = 0.0f;
      m_emitters[i].phase     = 0.0f;
      m_emitters[i].flags     = flags | wind_shaderio::EMITTER_FLAG_ACTIVE;
      m_emitters[i].height    = 0.0f;

      // Exclusive upper bound of the used slots; uploadEmitters and the
      // shader scan [0, m_activeEmitterCount).
      m_activeEmitterCount = std::max(m_activeEmitterCount, i + 1);
      return static_cast<int32_t>(i);
    }
  }
  return -1;
}

void WindDx12::updateEmitterWithPhase(int32_t id, glm::vec2 position, float strength, float radius, float height, float phase)
{
  if(id < 0 || id >= static_cast<int32_t>(wind_shaderio::MAX_WIND_EMITTERS))
    return;

  m_emitters[id].position = position;
  m_emitters[id].strength = strength;
  m_emitters[id].radius   = radius;
  m_emitters[id].height   = height;
  m_emitters[id].phase    = phase;
}

void WindDx12::removeEmitter(int32_t id)
{
  if(id < 0 || id >= static_cast<int32_t>(wind_shaderio::MAX_WIND_EMITTERS))
    return;

  m_emitters[id].flags = 0;

  // Update active count
  m_activeEmitterCount = 0;
  for(uint32_t i = 0; i < wind_shaderio::MAX_WIND_EMITTERS; i++)
  {
    if(m_emitters[i].flags & wind_shaderio::EMITTER_FLAG_ACTIVE)
      m_activeEmitterCount = i + 1;
  }
}

int32_t WindDx12::addAircraftEmitter(glm::vec2 position, float strength, float radius, float frequency)
{
  int32_t id = addEmitter(position, strength, radius, wind_shaderio::EMITTER_FLAG_ACTIVE | wind_shaderio::EMITTER_FLAG_OSCILLATE);
  if(id >= 0)
  {
    m_emitters[id].frequency = frequency;
    // Phase = (golden angle * id) mod 2π (2.39996... = 2π/φ²). Recorded with
    // the emitter; no shader reads frequency or phase for a downwash.
    float randomPhase    = std::fmod(float(id) * 2.39996323f + 0.7f, glm::two_pi<float>());
    m_emitters[id].phase = randomPhase;
  }
  return id;
}

// Reach of a blast in the air and on the water, meters.
static constexpr float kBlastRadius = 40.0f;

int32_t WindDx12::addExplosionEmitter(glm::vec2 position, float strength)
{
  int32_t id = addEmitter(position, strength, kBlastRadius, wind_shaderio::EMITTER_FLAG_ACTIVE | wind_shaderio::EMITTER_FLAG_IMPULSE);
  if(id >= 0)
  {
    m_explosionEmitters.push_back({id, strength, 0.0f});
  }
  return id;
}

void WindDx12::setFanEnabled(bool enabled)
{
  if(enabled && !m_fanEnabled)
  {
    m_fanEmitterId = addEmitter({0, 0}, 0.0f, 30.0f, wind_shaderio::EMITTER_FLAG_ACTIVE);
  }
  else if(!enabled && m_fanEnabled && m_fanEmitterId >= 0)
  {
    removeEmitter(m_fanEmitterId);
    m_fanEmitterId = -1;
  }
  m_fanEnabled = enabled;
}

void WindDx12::setFanPosition(glm::vec2 position, float strength, float radius)
{
  if(m_fanEmitterId >= 0 && m_fanEmitterId < static_cast<int32_t>(wind_shaderio::MAX_WIND_EMITTERS))
  {
    m_emitters[m_fanEmitterId].position = position;
    m_emitters[m_fanEmitterId].strength = strength;
    m_emitters[m_fanEmitterId].radius   = radius;
    // Ensure the emitter stays active
    m_emitters[m_fanEmitterId].flags |= wind_shaderio::EMITTER_FLAG_ACTIVE;
    // Update active count if needed
    m_activeEmitterCount = std::max(m_activeEmitterCount, static_cast<uint32_t>(m_fanEmitterId + 1));
  }
}

void WindDx12::setActiveSpells(const std::vector<ActiveSpell>& spells)
{
  // Clear and rebuild spell trajectory from active spells
  m_spellTrajectoryPoints.clear();

  for(const auto& spell : spells)
  {
    if(m_spellTrajectoryPoints.size() >= wind_shaderio::MAX_SPELL_TRAJECTORY_POINTS)
      break;

    wind_shaderio::SpellTrajectoryPoint point;
    point.position = spell.position;
    point.height   = spell.height;
    point.strength = spell.strength;
    point.age      = 0.0f;  // All active spells have age 0
    point.radius   = spell.radius;

    m_spellTrajectoryPoints.push_back(point);
  }
}

void WindDx12::addSpellImpact(glm::vec2 position, float strength)
{
  addExplosionEmitter(position, strength);
}

// Explosions are pure velocity impulses; the visible plant motion comes
// from the spring-damper deflection buffer, so the temporal envelope
// here is intentionally simple — no separate "decay tail", just a
// short sin-shaped burst followed by zero injection so the field
// diffuses on its own.
void WindDx12::updateExplosions(float deltaTime)
{
  const float blastDuration  = 0.15f;  // sharp impulse
  const float lingerDuration = 1.0f;   // at strength 0: the water ring keeps reading its phase
  const float totalDuration  = blastDuration + lingerDuration;

  for(auto it = m_explosionEmitters.begin(); it != m_explosionEmitters.end();)
  {
    it->age += deltaTime;

    if(it->age < blastDuration)
    {
      float t = it->age / blastDuration;

      // sin(πt) gives a 0→1→0 pulse without discontinuities.
      float envelope = std::sin(t * glm::pi<float>());

      float strength = it->initialStrength * m_explosionStrength * envelope;

      m_emitters[it->id].strength = strength;
      // Seconds since detonation, published for the water surface. `phase` is
      // only meaningful to oscillating emitters, and a blast is not one, so the
      // field is free. Without it the rings would be a steady-state pattern
      // switching on across the whole blast radius at once, rather than a wave
      // leaving the impact.
      m_emitters[it->id].phase = it->age;
      // Peak strength, published for the water. `frequency` only means anything
      // to an oscillating emitter, and a blast is not one, so the field is free.
      // The water needs an amplitude that survives into the linger, when
      // `strength` is deliberately zero.
      m_emitters[it->id].frequency = it->initialStrength * m_explosionStrength;
    }
    else if(it->age < totalDuration)
    {
      // No more velocity into the air solve -- the blast is a 0.15 s impulse and
      // the field diffuses on its own from here -- but the water still needs to
      // know about it. A surface wave outlives the bang that made it by a long
      // way; gated on `strength` the ring would die 0.15 s in, having expanded
      // about 1.5 m, and a spell landing in a lake would barely show.
      m_emitters[it->id].strength = 0.0f;
      m_emitters[it->id].phase    = it->age;
    }
    else
    {
      removeEmitter(it->id);
      it = m_explosionEmitters.erase(it);
      continue;
    }
    ++it;
  }
}

void WindDx12::uploadEmitters(dx12::CommandList cmd, Resources& res)
{
  if(m_activeEmitterCount == 0)
    return;

  const uint64_t size = sizeof(wind_shaderio::WindEmitter) * m_activeEmitterCount;
  dx12::cmdUpdateBuffer(cmd, *res.context, m_emitterBuffer, 0, size, m_emitters.data());
}

void WindDx12::uploadEmitterTable(dx12::CommandList cmd, Resources& res)
{
  uploadEmitters(cmd, res);
  memoryBarrier(cmd);
}

void WindDx12::updateWithoutSolver(dx12::CommandList cmd, Resources& res, float deltaTime)
{
  updateExplosions(std::min(0.5f, deltaTime));
  if(m_solverGridsLive)
  {
    for(const dx12::Buffer* grid :
        {&m_dustDensityBuffer, &m_waterDisturbanceBuffer, &m_dustDensityPreviousBuffer, &m_waterDisturbancePreviousBuffer})
      dx12::cmdFillBuffer(cmd, *res.context, *grid, 0, ~0ull, 0u);
    m_solverGridsLive = false;
  }
  uploadEmitterTable(cmd, res);
}

void WindDx12::uploadSpellTrajectory(dx12::CommandList cmd, Resources& res)
{
  if(m_spellTrajectoryPoints.empty())
    return;

  const uint64_t size = sizeof(wind_shaderio::SpellTrajectoryPoint) * m_spellTrajectoryPoints.size();
  dx12::cmdUpdateBuffer(cmd, *res.context, m_spellTrajectoryBuffer, 0, size, m_spellTrajectoryPoints.data());
}

// Per-frame entry point.  Records the wind compute dispatches (a one-off
// init pass when the field is reset, then the velocity pass) plus the
// pre-dispatch CPU bookkeeping for explosions, emitters and spell
// trajectories.  Bails out early when continuous updates are
// disabled and there is nothing to animate.
void WindDx12::update(dx12::CommandList cmd, Resources& res, const UpdateInfo& info)
{
  if(!m_pipeline || (!m_requestUpdate && !m_continuousUpdate && m_explosionEmitters.empty()))
  {
    // Blasts still age out (a failed wind pipeline would otherwise keep them,
    // and fill the emitter table).
    updateExplosions(std::min(0.5f, info.deltaTime));
    uploadEmitterTable(cmd, res);
    return;
  }

  // Cap dt at 0.5 s: the plant-deflection spring in wind_update.comp.hlsl
  // (k = 3, damping 1.8, semi-implicit Euler) diverges above dt ~0.70 s, and a
  // pause or minimized window makes the host frame delta arbitrarily large.
  float cappedDeltaTime = std::min(0.5f, info.deltaTime);

  updateExplosions(cappedDeltaTime);
  m_solverGridsLive                          = true;
  m_windParams.globalWindStrength            = info.windStrength;
  m_shaderIO.params.velocity         = m_velocityBuffer.address;
  m_shaderIO.params.dustDensity      = m_dustDensityBuffer.address;
  m_shaderIO.params.waterDisturbance = m_waterDisturbanceBuffer.address;
  m_shaderIO.params.velocityPrevious         = m_velocityPreviousBuffer.address;
  m_shaderIO.params.dustDensityPrevious      = m_dustDensityPreviousBuffer.address;
  m_shaderIO.params.waterDisturbancePrevious = m_waterDisturbancePreviousBuffer.address;
  m_shaderIO.params.plantDeflection  = m_plantDeflectionBuffer.address;
  m_shaderIO.params.windLodMagnitude = m_windLodMagnitudeBuffer.address;
  m_shaderIO.params.heights          = m_heights.address;
  m_shaderIO.params.emitters         = m_emitterBuffer.address;
  m_shaderIO.params.spellTrajectory  = m_spellTrajectoryBuffer.address;
  m_shaderIO.params.windLodDecayRate = m_windLodDecayRate;

  m_shaderIO.params.resolution   = m_resolution;
  m_shaderIO.params.windGridSize = m_windGridSize;

  m_shaderIO.params.windParams.terrainInfluence    = m_windParams.terrainInfluence;
  m_shaderIO.params.windParams.globalWindStrength  = m_windParams.globalWindStrength;
  m_shaderIO.params.windParams.globalWindDirection = m_windParams.globalWindDirection;

  m_shaderIO.params.deltaTime = cappedDeltaTime;
  m_shaderIO.params.timeSec   = info.timeSec;

  m_shaderIO.params.activeEmitterCount    = m_activeEmitterCount;
  m_shaderIO.params.activeSpellPointCount = static_cast<uint32_t>(m_spellTrajectoryPoints.size());

  m_shaderIO.params.breezeStrength = m_windParams.globalWindStrength * 0.15f;

  uploadEmitters(cmd, res);
  uploadSpellTrajectory(cmd, res);

  memoryBarrier(cmd);

  uint32_t groupCount =
      uint32_t((m_resolution.x * m_resolution.y + wind_shaderio::workgroupSize - 1) / wind_shaderio::workgroupSize);

  // Re-assert the heap binding before any dispatch this update issues:
  // earlier passes in the frame (ImGui, DLSS) can have changed the bound
  // descriptor heaps.
  if(res.resourceHeap != nullptr)
    res.resourceHeap->cmdBind(cmd);

  // Inline helper: push the live shaderIO as push data.
  auto pushShaderIO = [&]() { res.cmdPushData(cmd, m_shaderIO); };

  // Init (scene load or reset): pass 1 seeds the velocity, plant deflection
  // and wind-LOD peak with the global wind, and clears the dust and water
  // disturbance.
  if(m_shaderIO.params.frameIndex == 0)
  {
    cmd->SetPipelineState(m_pipeline.Get());

    m_shaderIO.params.passIndex = 1;
    pushShaderIO();
    cmd->Dispatch(groupCount, 1, 1);

    memoryBarrier(cmd);
    m_shaderIO.params.frameIndex++;
  }

  // A paused animation hands in a zero step.  The kernel's diffusion, smoothing
  // and settling advance per frame regardless, so the field would keep evolving
  // and the water -- whose ripple phase the local wind scales -- would keep
  // moving.  Hold the state instead; the first-frame pass above still runs.
  if(cappedDeltaTime <= 0.0f)
    return;

  // Pass 0: velocity, dust, water disturbance and plant deflection. It reads
  // neighboring cells, which other groups write, so it reads the three grids
  // from copies of their current state.
  {
    dx12::cmdCopyBuffer(cmd, m_velocityBuffer, m_velocityPreviousBuffer);
    dx12::cmdCopyBuffer(cmd, m_dustDensityBuffer, m_dustDensityPreviousBuffer);
    dx12::cmdCopyBuffer(cmd, m_waterDisturbanceBuffer, m_waterDisturbancePreviousBuffer);
    memoryBarrier(cmd);

    cmd->SetPipelineState(m_pipeline.Get());
    m_shaderIO.params.passIndex = 0;
    pushShaderIO();
    cmd->Dispatch(groupCount, 1, 1);
    memoryBarrier(cmd);
  }

  m_shaderIO.params.frameIndex++;

  m_requestUpdate = false;
}

void WindDx12::onUIRender(bool solverRuns)
{
  if(ImGui::CollapsingHeader("Wind simulation"))
  {
    ImGui::TextDisabled("Live tuning: not saved by Save parameters, not restored by Reset.");
    ImGui::BeginDisabled(!solverRuns);
    if(ImGui::Button("Reset simulation"))
      requestReset();
    ImGui::SetItemTooltip("Restart the wind field from the global wind");

    ImGui::SameLine();
    ImGui::Checkbox("Continuous update", &m_continuousUpdate);
    ImGui::SetItemTooltip("Off: the field only advances on a reset or while a blast is active");

    ImGui::Separator();
    ImGui::Text("Wind field parameters");

    ImGui::SliderFloat("Terrain influence", &m_windParams.terrainInfluence, 0.0f, 1.0f);
    ImGui::SetItemTooltip("How strongly the wind is pulled downhill (at 0 slopes still deflect and slow it)");
    ImGui::EndDisabled();

    ImGui::Separator();
    ImGui::Text("Turbulence (wind audio)");

    ImGui::SliderFloat("Turbulence scale", &m_windParams.turbulenceScale, 0.01f, 1.0f);
    if(ImGui::IsItemHovered())
      ImGui::SetTooltip("Gust rate");
    ImGui::SliderFloat("Turbulence strength", &m_windParams.turbulenceStrength, 0.0f, 1.0f);
    if(ImGui::IsItemHovered())
      ImGui::SetTooltip("Gust depth");

    ImGui::BeginDisabled(!solverRuns);
    ImGui::Separator();
    ImGui::Text("Spell & explosion effects");

    ImGui::SliderFloat("Spell trail strength", &m_spellTrajectoryStrength, 0.0f, 0.1f, "%.4f");
    if(ImGui::IsItemHovered())
      ImGui::SetTooltip("Strength of wind effect from flying spells");

    ImGui::SliderFloat("Explosion strength", &m_explosionStrength, 0.0f, 0.1f, "%.4f");
    if(ImGui::IsItemHovered())
      ImGui::SetTooltip("Strength of blast wave from spell impacts");

    ImGui::Separator();
    ImGui::Text("LOD wind inertia");

    ImGui::SliderFloat("Wind LOD decay rate", &m_windLodDecayRate, 0.9f, 0.999f, "%.3f /frame", ImGuiSliderFlags_AlwaysClamp);
    if(ImGui::IsItemHovered())
      ImGui::SetTooltip("How fast peak wind decays for LOD decisions.\nHigher = slower decay, more inertia.\nTime to fall to 10%% at 60 fps: 0.98 = ~2 s, 0.995 = ~8 s");

    ImGui::Separator();
    ImGui::Text("Emitter slots in use: %u", m_activeEmitterCount);
    if(m_fanEnabled && m_fanEmitterId >= 0)
    {
      const auto& fan = m_emitters[m_fanEmitterId];
      ImGui::Text("Fan: pos(%.1f, %.1f) str=%.2f rad=%.1f", fan.position.x, fan.position.y, fan.strength, fan.radius);
    }
    ImGui::Text("Spell trail points: %zu", m_spellTrajectoryPoints.size());
    ImGui::EndDisabled();
  }
}

bool WindDx12::initPipelines(Resources& res)
{
  // Global root signature; the whole wind ShaderIO travels as push data and
  // wind_update.comp.hlsl reaches its grids by address.
  return res.rebuildComputePipeline(m_pipeline, kWindUpdateShaderPath);
}

bool WindDx12::deinitPipelines(Resources& /*res*/)
{
  m_pipeline.Reset();
  return true;
}

// Hot reload: recompiles wind_update.comp.hlsl and swaps the pipeline in.
// On a compile or creation failure the previous pipeline stays in place.
void WindDx12::recompilePipeline(Resources& res)
{
  LOGI("Recompiling wind simulation pipeline\n");
  res.rebuildComputePipeline(m_pipeline, kWindUpdateShaderPath);
}
