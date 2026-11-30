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

// accel_buildinfo.hpp
// One-shot triangle BLAS build shared by the small single-geometry meshes
// (light sphere, aircraft fallback sphere, glTF models).

#include "dx12/dx12_accel.hpp"
#include "resources.hpp"

// Builds one opaque PREFER_FAST_TRACE bottom-level acceleration structure (plus
// ALLOW_DATA_ACCESS with Shader Model 6.10)
// over `triangleCount` uint32-indexed triangles whose vec3 positions live at
// `vertexAddress` (tightly packed) and whose indices live at `indexAddress`.
// Both addresses are GPU virtual addresses (`dx12::Buffer::gpuAddress`).
// Synchronous: records and submits its own command list and frees the
// scratch buffer before returning.  The returned structure carries its
// address in `.gpuAddress`; release it with
// `res.allocator->destroyAcceleration`.  On failure the result is empty
// (`operator bool` is false).
dx12::AccelerationStructure buildTriangleBlas(Resources&                res,
                                              D3D12_GPU_VIRTUAL_ADDRESS vertexAddress,
                                              uint32_t                  vertexCount,
                                              D3D12_GPU_VIRTUAL_ADDRESS indexAddress,
                                              uint32_t                  triangleCount);
