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

// Buffers, images, acceleration structures and their allocator, from nvdx12
// (docs/DX12_PORTING_GUIDE.md section 2 describes the two address kinds).

#include <nvdx12/default_structs.hpp>
#include <nvdx12/descriptor_heap.hpp>
#include <nvdx12/formats.hpp>
#include <nvdx12/pipeline.hpp>
#include <nvdx12/resource_allocator.hpp>
#include <nvdx12/resources.hpp>

#include "dx12_common.hpp"

namespace dx12 {

class Context;

using nvdx12::AccelerationStructure;
using nvdx12::AccelerationStructureCreateInfo;
using nvdx12::Buffer;
using nvdx12::BufferTyped;
using nvdx12::Extent3D;
using nvdx12::Image;
using nvdx12::ImageSlot;
using nvdx12::kInvalidSlot;
using nvdx12::MemoryUsage;

using nvdx12::formatBytesPerPixel;
using nvdx12::imageSubresourceFootprint;
using nvdx12::SubresourceFootprint;

using DescriptorHeapManager = nvdx12::DescriptorHeap;

// The nvdx12 allocator bound to the application's context, so subsystems
// that only hold the allocator reach the device features and the queue.
class ResourceAllocator : public nvdx12::ResourceAllocator
{
public:
  bool init(Context* context, DescriptorHeapManager* heap);
  void deinit();

  Context*               context() const { return m_context; }
  DescriptorHeapManager* heap() const { return getDescriptorHeap(); }

private:
  Context* m_context{nullptr};
};

}  // namespace dx12
