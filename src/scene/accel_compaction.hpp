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

// accel_compaction.hpp --- BLAS compaction helper.
//
// Kept separate from scene_dx12.hpp so that only the TU that compacts BLASes
// (forest_dx12_init.cpp) compiles its body; the many other consumers of
// scene_dx12.hpp do not pay for it.
//
// `CompactableAccel` is defined in scene_dx12.hpp: it is the element type of
// ForestDx12's m_elementAccelerationStructures container, so it must be
// visible wherever forest_dx12.hpp is.

#include <cassert>
#include <span>
#include <string>
#include <vector>

#include "nvutils/timers.hpp"

#include "dx12/dx12_accel.hpp"
#include "dx12/dx12_commands.hpp"
#include "accel_buildinfo.hpp"
#include "resources.hpp"
#include "scene_dx12.hpp"  // CompactableAccel

// Compacted-size queries, one UINT64 per acceleration structure. The GPU
// writes `sizes` (dx12::cmdEmitCompactedSizes); the same command list
// copies the range into `readback`, which is host-mapped for its lifetime,
// so the results are valid once that command list has completed.
struct CompactionQuery
{
  dx12::Buffer sizes;     // default heap, written by the emit call
  dx12::Buffer readback;  // readback heap mirror of `sizes`
  uint32_t     count{0};

  // Allocates both buffers for `queryCount` entries. Returns false when an
  // allocation failed; `count` is 0 then.
  bool init(Resources& res, uint32_t queryCount)
  {
    count = 0;
    if(queryCount == 0)
      return false;
    const uint64_t byteSize = uint64_t(queryCount) * sizeof(uint64_t);
    if(FAILED(res.allocator->createBuffer(sizes, byteSize)))
      return false;
    dx12::setDebugName(sizes.buffer.Get(), "BLAS compacted sizes");
    if(FAILED(res.allocator->createBuffer(readback, byteSize, D3D12_RESOURCE_FLAG_NONE, dx12::MemoryUsage::eHostReadback)))
    {
      res.allocator->destroyBuffer(sizes);
      return false;
    }
    dx12::setDebugName(readback.buffer.Get(), "BLAS compacted sizes readback");
    count = queryCount;
    return true;
  }

  void deinit(Resources& res)
  {
    res.allocator->destroyBuffer(sizes);
    res.allocator->destroyBuffer(readback);
    count = 0;
  }

  // Emits the compacted size of every structure in `sources` into the
  // entries starting at `first` and copies that range to `readback`.
  void cmdWriteCompactedSizes(dx12::CommandList cmd, std::span<const D3D12_GPU_VIRTUAL_ADDRESS> sources, uint32_t first)
  {
    assert(first + sources.size() <= count);
    if(sources.empty())
      return;
    const uint64_t offset   = uint64_t(first) * sizeof(uint64_t);
    const uint64_t byteSize = sources.size() * sizeof(uint64_t);
    dx12::cmdEmitCompactedSizes(cmd, sources, sizes.gpuAddress + offset);
    dx12::cmdMemoryBarrier(cmd);
    dx12::cmdCopyBuffer(cmd, sizes, offset, readback, offset, byteSize);
  }

  // Host view of the results starting at entry `first`.
  const uint64_t* results(uint32_t first) const
  {
    assert(first < count && readback.mapping != nullptr);
    return reinterpret_cast<const uint64_t*>(readback.mapping) + first;
  }
};

// Reads `querySize` compacted sizes from `query` starting at `queryIndex`,
// allocates a smaller AS for each entry, and copies (compacting) the
// original into it.  Returns the total compacted byte count for memory
// tracking.  The command list that wrote the query must have completed.
inline uint64_t compactAccelerationStructures(Resources&                     res,
                                              std::vector<CompactableAccel>& as,
                                              size_t                         querySize,
                                              const CompactionQuery&         query,
                                              uint32_t                       queryIndex,
                                              bool                           destroyOriginal = true)
{
  uint64_t             compactSizeTotal = 0;
  nvutils::ScopedTimer st("Compacting acceleration structures");
  if(querySize == 0)
    return 0;
  if(query.readback.mapping == nullptr || queryIndex + querySize > query.count)
  {
    // Without the sizes every BLAS would be "compacted" into a zero-byte copy.
    LOGE("Compacted-size query unavailable; keeping the uncompacted acceleration structures\n");
    return 0;
  }
  const uint64_t* compactSizes  = query.results(queryIndex);
  size_t          allocFailures = 0;
  {
    dx12::ScopeCommandList cmd(*res.context);
    size_t                 internalQueryIndex = 0;
    for(size_t i = 0; i < as.size(); i++)
    {
      if(!as[i].original)
      {
        continue;
      }
      if(internalQueryIndex >= querySize)
      {
        LOGE("More compactable BLASes than compacted-size queries (%zu); keeping the rest uncompacted\n", querySize);
        break;
      }
      const uint64_t compactSize = compactSizes[internalQueryIndex++];
      if(compactSize > 0)
      {
        // On failure `compacted` stays empty, so the original is kept below.
        if(FAILED(res.allocator->createAcceleration(
               as[i].compacted, {.type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL, .size = compactSize})))
        {
          allocFailures++;
        }
        else
        {
          dx12::setDebugName(as[i].compacted.buffer.buffer.Get(), as[i].memTrackerName);
          compactSizeTotal += compactSize;
          res.memoryTracker.addResource(as[i].memTrackerName, {MemoryTracker::eDeviceBuffer, compactSize, as[i].resourceCategory});

          // The copies are independent; the scope's submit-and-wait completes them all.
          dx12::cmdCopyCompacted(cmd, as[i].compacted.gpuAddress, as[i].original.gpuAddress);
        }
      }
      else
      {
        // A zero compacted size means the size query failed; keep the original
        // acceleration structure rather than creating a zero-sized copy.
        LOGE("Compacted size query returned 0 for BLAS %zu; keeping the uncompacted BLAS\n", i);
      }
    }
  }
  if(allocFailures > 0)
    LOGE("Could not allocate %zu compacted BLASes; keeping them uncompacted\n", allocFailures);
  if(destroyOriginal)
  {
    for(size_t i = 0; i < as.size(); i++)
    {
      // A BLAS whose compaction was skipped (zero size query, failed
      // allocation) lives on in `original`; only the ones that were copied can go.
      if(as[i].compacted)
        res.allocator->destroyAcceleration(as[i].original);
    }
  }
  return compactSizeTotal;
}
