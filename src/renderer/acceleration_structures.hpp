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

#include <cstddef>
#include <cstdint>

#include "dx12/dx12_common.hpp"
#include "dx12/dx12_resources.hpp"
#include "shaders/rtas_shaderio.h"

#include "accel_tlas.hpp"
#include "accel_partitioned.hpp"

struct Resources;

// AccelerationStructures — owns the TLAS/PTLAS state the forest ray-tracing
// renderer uses every frame.
//
// The class holds two mutually-exclusive backends:
//
//   partitionedAS : the default, partitioned TLAS (PTLAS) used for
//                   forest / terrain / lights / aircraft / scattered geometry.
//                   State lives in PartitionedAccelerationStructure and a set
//                   of scratch/operation/write-info buffers sized up-front in
//                   allocatePtlasBuffers(). Per-partition instance writes are
//                   produced by the per-subsystem instance-writing compute
//                   passes (forest_6_write_instances, terrain_write_instances,
//                   light_geometry_write_instances, aircraft_write_instance,
//                   scattered_objects_write_instances). Forest plant geometry
//                   that supports OMMs has its OMM descriptors wired in by
//                   buildOmmDescsForGeometry() (src/forest/forest_dx12_accel.cpp).
//
//   topLevelAS    : a classic monolithic TLAS, used as a debug/reference
//                   fallback controlled by `useRegularTlas` (and the only
//                   backend on devices without PTLAS). Instance descriptors
//                   live in `instanceDescriptors` and are produced by the same
//                   per-subsystem compute passes the PTLAS path uses, but
//                   flattened into a single linear buffer.
//
// Only one set of buffers is ever live at a time; switching is done via
// rebuild(), which destroys the current set before allocating the new one.
// Both backends ultimately answer `tlasAddress()` so the RT pipeline
// binding only needs a single field.
//
// Scene-manager sizing inputs (SceneDx12 / ForestDx12 / TerrainDx12 / LightsDx12 /
// AircraftDx12 / ScatteredObjectsDx12) are read through the non-owning pointers
// published on Resources, so callers don't need to plumb each one through.
class AccelerationStructures
{
public:
  // Size-query results from the last allocate*Buffers() pass.  Surfaced by
  // the advanced UI panel (app_ui_advanced.cpp); the renderer itself doesn't
  // read them.
  struct Stats
  {
    size_t ptlasAccelerationStructureSize{0ull};
    size_t ptlasBuildScratchSize{0ull};
    size_t tlasAccelerationStructureSize{0ull};
    size_t tlasBuildScratchSize{0ull};
  };

  // First-time setup: initializes the wrappers, sizes the PTLAS / regular
  // TLAS buffers from the scene managers reachable via Resources, and
  // zero-fills the regular-TLAS instance buffer. The first PTLAS setup is
  // the first frame's.
  //
  // `maxInstancesPerZone` is the per-zone instance cap and also the
  // per-partition budget (raised to the terrain's global-partition count if
  // larger); it must match the value used by the forest registration passes.
  //
  // `forestMaxInstancesInGlobalPartition` is the worst-case forest contribution
  // to the PTLAS global partition (1 + #forest groups). Plumbed in as a plain
  // uint32_t so this module does not need forest_dx12.hpp, a heavy header
  // (compute pipelines, shader IO, ommlod) that does not belong on its
  // include surface.
  void create(Resources& res, uint32_t maxInstancesPerZone, uint32_t forestMaxInstancesInGlobalPartition);

  // Release all GPU buffers and the underlying wrappers. Safe to call on a
  // default-constructed instance. Order matters: per-backend buffer sets are
  // released before the wrapper itself is deinited.
  void deinit(Resources& res);

  // Release only the per-backend buffer sets without touching the wrappers
  // (deinit and rebuild).
  void releaseBuffers(Resources& res);

  // Tear down both TLAS/PTLAS buffer sets and rebuild them in-place on the
  // caller-provided command list.  Used when the TLAS/PTLAS mode or the
  // fast-trace/fast-build preference changes at runtime (UI toggle). The
  // `forestMaxInstancesInGlobalPartition` argument has the same meaning as
  // in create().
  void rebuild(Resources& res, dx12::CommandList cmd, uint32_t maxInstancesPerZone, uint32_t forestMaxInstancesInGlobalPartition);

  // Shader handle of the acceleration structure currently active under the
  // current mode: `uint64(srvSlot) << 32`, which the shaders turn into a
  // RaytracingAccelerationStructure through ResourceDescriptorHeap
  // (docs/DX12_PORTING_GUIDE.md section 2). Forest shaders bind this as
  // `tlasAddress` in render_shaderio / forest_shaderio / etc.
  [[nodiscard]] uint64_t tlasAddress() const
  {
    return m_useRegularTlas ? m_topLevelAS.m_buffers.accelerationStructure.shaderHandle() :
                              m_partitionedAS.getBuffers().accelerationStructure.shaderHandle();
  }

  // Shader addresses of the ArgCount fields of the per-frame PTLAS
  // operations, in the order Renderer::resetPtlasOpsIfNeeded writes them:
  // slot 0 = WRITE_INSTANCE, slot 1 = UPDATE_INSTANCE (FOREST_PTLAS_UPDATE_PATH
  // only). The instance-writing compute passes atomically increment them as
  // they append records, so these are shader addresses (raw UAV slot plus
  // byte offset), not GPU virtual addresses. PTLAS mode only; the
  // regular-TLAS path never reads them.
  [[nodiscard]] uint64_t instanceWriteArgCountAddress() const { return ptlasOperationArgCountAddress(0); }
#if FOREST_PTLAS_UPDATE_PATH
  [[nodiscard]] uint64_t instanceUpdateArgCountAddress() const { return ptlasOperationArgCountAddress(1); }
#endif

  // Backend selection.  Setters auto-flag `needRebuild` so that the next
  // Renderer::render() pre-render pass re-sizes and re-builds the TLAS/PTLAS
  // before any consumer reads `tlasAddress()`.  Idempotent assignments are
  // ignored, so the UI can fire setters unconditionally without forcing a
  // spurious rebuild.
  [[nodiscard]] bool useRegularTlas() const { return m_useRegularTlas; }
  [[nodiscard]] bool preferFastTrace() const { return m_preferFastTrace; }
  void               setUseRegularTlas(bool value)
  {
    // Without PTLAS support the partitioned TLAS cannot be built: the regular TLAS is
    // the only backend and requests to leave it are ignored.
    value = value || !m_ptlasAvailable;
    if(m_useRegularTlas != value)
    {
      m_useRegularTlas = value;
      m_needRebuild    = true;
    }
  }
  [[nodiscard]] bool ptlasAvailable() const { return m_ptlasAvailable; }
  void               setPreferFastTrace(bool value)
  {
    if(m_preferFastTrace != value)
    {
      m_preferFastTrace = value;
      m_needRebuild     = true;
    }
  }

  // Rebuild flag -- set by the setters above, cleared by create() and by
  // `clearRebuildRequest()` before rebuild().  Renderer reads it once per
  // frame to decide whether to call rebuild().
  [[nodiscard]] bool needRebuild() const { return m_needRebuild; }
  void               clearRebuildRequest() { m_needRebuild = false; }

  // Storage accessors. Build operations (upload, build) need a mutable
  // reference, hence the non-const overloads for the AS objects.  The
  // instance descriptors and count are read-only from outside the class.
  [[nodiscard]] const PartitionedAccelerationStructure& partitionedAS() const { return m_partitionedAS; }
  [[nodiscard]] PartitionedAccelerationStructure&       partitionedAS() { return m_partitionedAS; }
  [[nodiscard]] const TopLevelAccelerationStructure&    topLevelAS() const { return m_topLevelAS; }
  [[nodiscard]] TopLevelAccelerationStructure&          topLevelAS() { return m_topLevelAS; }
  [[nodiscard]] const dx12::Buffer&                     instanceDescriptors() const { return m_instanceDescriptors; }
  [[nodiscard]] uint32_t                                instanceCount() const { return m_instanceCount; }

  // Sizing stats from the last allocate*Buffers() pass.  Written only by
  // allocate{Ptlas,RegularTlas}Buffers().
  [[nodiscard]] const Stats& stats() const { return m_stats; }

private:
  // Backend storage — private so the build/teardown invariants (matching
  // m_useRegularTlas, paired tracker addResource/removeResource calls) stay
  // localized to this class.
  PartitionedAccelerationStructure m_partitionedAS;
  TopLevelAccelerationStructure    m_topLevelAS;

  // Regular-TLAS-only state.
  dx12::Buffer m_instanceDescriptors;
  uint32_t     m_instanceCount{0};

  Stats m_stats{};

  // Backend / build-flag state — written only through the setters above,
  // which flip `m_needRebuild` on whenever a value changes.
  bool m_useRegularTlas{false};
  bool m_ptlasAvailable{true};  // false when the device lacks PTLAS (set by create / rebuild)
  bool m_preferFastTrace{false};
  bool m_needRebuild{false};

  [[nodiscard]] uint64_t ptlasOperationArgCountAddress(uint32_t operationIndex) const
  {
    return m_partitionedAS.getBuffers().operationsInfo.address + offsetof(rtas_shaderio::PtlasOperation, argCount)
           + sizeof(rtas_shaderio::PtlasOperation) * operationIndex;
  }

  // Worst-case instance counts both backends are sized from. Computed the same
  // way by create() and rebuild() so a runtime backend switch never undersizes
  // the acceleration structure relative to the initial build.
  struct InstanceBudget
  {
    uint32_t maxInstanceCount{0};
    uint32_t maxInstancesPerPartition{0};
    uint32_t partitionCount{0};
  };
  // Reads the PTLAS capability and forces the regular TLAS when it is missing.
  void                  applyDeviceCapabilities(Resources& res);
  static InstanceBudget computeInstanceBudget(Resources& res, uint32_t maxInstancesPerZone);
  void allocateForCurrentMode(Resources& res, const InstanceBudget& budget, uint32_t forestMaxInstancesInGlobalPartition);

  void allocatePtlasBuffers(Resources& res,
                            uint32_t   maxInstanceCount,
                            uint32_t   maxInstancesPerPartition,
                            uint32_t   partitionCount,
                            uint32_t   forestMaxInstancesInGlobalPartition);
  void destroyPtlasBuffers(Resources& res);
  void allocateRegularTlasBuffers(Resources& res, uint32_t maxInstanceCount);
  void destroyRegularTlasBuffers(Resources& res);
};
