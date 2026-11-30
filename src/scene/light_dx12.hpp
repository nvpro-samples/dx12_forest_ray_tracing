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

#pragma once

#include <string>
#include "resources.hpp"
#include "scene_dx12.hpp"
#include "light_generator.hpp"

// Number of light slots LightsDx12 reserves in the (P)TLAS and the per-instance
// metadata table.  The static light generator caps its output at this count
// and the renderer sizes `LightsDx12::InitInfo::maxLightCount` from it. The 30 m
// spacing keeps the static set below the cap on terrains up to roughly
// 100 km^2; beyond that the dynamic tail loses its sphere instances, because
// writeInstances clamps to maxLightCount rather than write past the slots.
constexpr uint32_t kMaxStaticLights = 100000;

// Visual / animation layer for the unified light system.
//
// `LightsDx12` owns the resources that turn the abstract lights stored in
// `SceneDx12::lights` into something the ray tracer and the compute pipelines
// can see:
//   - one shared sphere BLAS that gets instanced once per light into the
//     PTLAS / TLAS so the user can hit-test torches, magic stones and
//     fireflies (also the source of self-emission for those "lit ball"
//     visuals);
//   - the `light_geometry_write_instances.comp.hlsl` compute pass that
//     emits TLAS / PTLAS instance descriptors once per frame from
//     `SceneDx12::lightRenderBuffer` (which already merges static lights from
//     the light_generator with the dynamic tail (spells, flashlight,
//     searchlights) fed by the renderer);
//   - the `lights_update.comp.hlsl` compute pass that animates light
//     positions in place in `SceneDx12::lightRenderBuffer` (fireflies wander,
//     torches bob), reading per-light state from `lightMetadataBuffer`.
//
// Update cadence: every frame (`writeInstances` is called from the render
// loop).  The pipelines are built once at init (R does not reload them).  The sphere
// BLAS is created once during `init` and never refit.
class LightsDx12
{
public:
  struct InitInfo
  {
    uint32_t    baseInstanceIndex   = 0;
    uint32_t    uniqueInstanceStart = 0;                 // first slot in `perInstanceIndexMetadata` reserved for lights
    uint32_t    maxLightCount       = kMaxStaticLights;  // hard cap; writeInstances clamps to it
    float       sphereRadius        = 0.5f;              // shared ball radius; sphereSize (a diameter) scales it
    // The terrain heightmap is reached through the descriptor heap:
    // writeInstances queries res.terrainDx12's heap slots at dispatch time.
  };

  void init(Resources& res, const InitInfo& info, SceneDx12& scene);

  void deinit(Resources& res);

  struct InstanceUpdateInfo
  {
    float      currentTime;   // animation clock in milliseconds (shader converts), drives every periodic animation
    float      previousTime;  // the same clock at the previous frame, for the light motion vectors
    uint64_t   instanceWriteCountAddress;  // atomic counter shared with forest / terrain / aircraft writers
    uint64_t   instanceWrites;
    SceneDx12* scene;                            // unified light system lives in `scene->lights`
    const terraingen::Terrain* terrain;          // extent and height scale for the shader's heightmap lookup
    bool                       geometryEnabled;  // when false: active lights write removals (no visible spheres)
    bool                       lightsEnabled;    // when false: light count 0 (last frame's instances are removed)

    bool  torchBobbingEnabled   = false;
    float torchBobbingAmplitude = 0.15f;
    float torchBobbingSpeed     = 2.0f;

    uint64_t tlasInstanceDescriptors = 0;
    bool     useRegularTlas          = false;
  };

  // Dispatches `lights_update.comp.hlsl` (when there are lights) and then
  // `light_geometry_write_instances.comp.hlsl`.  The update pass rewrites
  // light positions in `SceneDx12::lightRenderBuffer`; everything else in the
  // light buffers is owned by `SceneDx12::uploadLightRenderData`.
  void writeInstances(dx12::CommandList cmd, Resources& res, const InstanceUpdateInfo& info);

  void setHitGroupIndex(uint32_t index) { m_hitGroupIndex = index; }

  inline uint32_t getMaxLightCount() const { return m_info.maxLightCount; }
  inline uint32_t getMaterialIndex() const { return m_materialIndex; }

private:
  InitInfo m_info;
  uint32_t m_hitGroupIndex = 0;
  uint32_t m_geometryIndex = 0;
  uint32_t m_materialIndex = 0;

  dx12::Buffer m_sphereVertexBuffer;
  dx12::Buffer m_sphereIndexBuffer;

  // Single BLAS reused for every light: instanced N times into the
  // (P)TLAS by the write_instances compute shader (`.gpuAddress` is the
  // address the shader copies into the instance records).
  dx12::AccelerationStructure m_sphereBlas;

  dx12::Buffer m_shaderIOBuffer;

  struct Pipelines
  {
    dx12::ComPtr<ID3D12PipelineState> computeWriteInstances;
    dx12::ComPtr<ID3D12PipelineState> computeLightUpdate;
  };

  Pipelines m_pipelines;
  // Both light compute pipelines run on the global root signature. Bindings
  // travel via push data (LightsPush in shaders/scene/light_shaderio.h) and
  // the terrain heightmap is reached through a heap slot owned by TerrainDx12.

  [[nodiscard]] bool initPipelines(Resources& res);
  bool               deinitPipelines(Resources& res);

  void initSphereGeometry(Resources& res, SceneDx12& scene);

  // Light count of the previous frame.  The write-instances dispatch covers
  // max(current, previous) so lights removed this frame get their stale
  // (P)TLAS instances overwritten.
  uint32_t m_previousLightCount = 0;
};
