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

#include <algorithm>
#include <string>
#include <vector>
#include "resources.hpp"
#include "scene_dx12.hpp"
#include "aircraft.hpp"
#include "gltf_loader.hpp"
#include "shaders/scene/aircraft_shaderio.h"

// GPU-side aircraft rendering: BLAS, materials, textures, and the
// per-frame instance writer.
//
// Cadence:
//   - `loadModel` is called once on scene load and goes
//     through `GltfLoader` to register one BLAS plus geometry / material
//     / texture entries into `SceneDx12`.  All mesh parts of the glTF are
//     merged into that single BLAS, so an aircraft is one (P)TLAS instance.
//   - `writeInstance` runs every frame for each aircraft while a model is
//     loaded and dispatches `shaders/scene/aircraft_write_instance.comp.hlsl`, which
//     writes the (P)TLAS instance descriptor of one aircraft from the
//     current `Aircraft` transform (read CPU-side and pushed as push
//     data — no per-aircraft GPU buffer).
//
// `m_instanceCount` is the number of (P)TLAS instances per aircraft and
// `m_instanceCapacity` the maximum number of distinct aircraft; their product
// sizes the PTLAS partition. `loadModel` and `createProceduralSphere` set
// `m_instanceCount` to 1.
class AircraftDx12
{
public:
  struct InitInfo
  {
    uint32_t hitGroupIndex = 0;  // shares the forest hit group by default
  };

  void init(Resources& res, const InitInfo& info);

  bool loadModel(Resources& res, SceneDx12& scene, const std::string& gltfPath);
  // Fallback model when no GLTF is available; mostly useful for testing.
  bool createProceduralSphere(Resources& res, SceneDx12& scene, float radius = 1.5f);
  void unloadModel(Resources& res);
  void deinit(Resources& res);

  bool               hasModel() const { return m_modelLoaded; }
  const std::string& getModelPath() const { return m_modelPath; }

  // Worst-case instance count contributed to the global PTLAS partition:
  // aircraft capacity x instances per aircraft. Added to the PTLAS
  // global-partition budget.
  uint32_t getMaxInstancesInGlobalPartition() const
  {
    uint32_t perAircraft = m_instanceCount > 0 ? m_instanceCount : 1;
    uint32_t count       = std::max(1u, m_instanceCapacity);
    return perAircraft * count;
  }

  void setInstanceCapacity(uint32_t capacity);

  struct InstanceWriteInfo
  {
    const Aircraft* aircraft;
    uint64_t        instanceWriteCountAddress;  // atomic counter, shared with forest / terrain / lights
    uint64_t        instanceWrites;       // (P)TLAS instance-descriptor buffer
    uint64_t        perInstanceIndexMetadata;
    bool            enabled;
    uint32_t        instanceId              = 0;
    uint64_t        tlasInstanceDescriptors = 0;
    bool            useRegularTlas          = false;
  };

  // Records one dispatch of `aircraft_write_instance.comp.hlsl`.  The
  // shader writes either a PTLAS instance or a regular TLAS descriptor
  // depending on `useRegularTlas`.
  void writeInstance(dx12::CommandList cmd, Resources& res, const InstanceWriteInfo& info);

  glm::vec3 getModelAABBMin() const { return m_loadResult.aabbMin; }
  glm::vec3 getModelAABBMax() const { return m_loadResult.aabbMax; }

private:
  [[nodiscard]] bool initPipelines(Resources& res);
  void               deinitPipelines(Resources& res);

  InitInfo m_info;

  bool        m_modelLoaded = false;
  std::string m_modelPath;
  bool        m_initialized   = false;
  uint32_t    m_instanceCount = 0;  // (P)TLAS instances per aircraft; see the class comment

  GltfLoader             m_loader;
  GltfLoader::LoadResult m_loadResult;

  // Per-aircraft previous-frame transforms feed motion vectors.
  // `m_hasPreviousTransforms` masks the first frame after a model load
  // when there is no valid history yet.
  std::vector<glm::mat4> m_previousTransforms;
  std::vector<bool>      m_hasPreviousTransforms;

  uint32_t m_instanceCapacity = 1;

  dx12::ComPtr<ID3D12PipelineState> m_pipeline;
};
