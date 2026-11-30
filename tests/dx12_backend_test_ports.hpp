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

// Backend-test sections for the nvdx12 counterparts of nvvk classes
// (acceleration-structure builder, allocators, uploaders). Each section creates what it tests and
// releases it again: the backend test checks afterwards that every descriptor
// slot and allocator byte is back.

#pragma once

#include "dx12/dx12_context.hpp"
#include "dx12/dx12_descriptor_heap.hpp"
#include "dx12/dx12_resources.hpp"

struct PortTestEnv
{
  dx12::Context&               ctx;
  dx12::DescriptorHeapManager& heap;
  dx12::ResourceAllocator&     alloc;
  void (*check)(bool ok, const char* name);
};

// AccelerationStructureBuilder / AccelerationStructureHelper (dx12_backend_test_accel_builder.cpp).
void runAccelerationStructureBuilderTests(const PortTestEnv& env);
// ManagedCommandPools, BufferSubAllocator, BufferCircularAllocator (dx12_backend_test_allocators.cpp).
void runAllocatorTests(const PortTestEnv& env);
// UploaderInterface implementations: FrameUploader, AsyncUploader (dx12_backend_test_uploaders.cpp).
void runUploaderTests(const PortTestEnv& env);
