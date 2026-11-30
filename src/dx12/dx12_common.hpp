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

// Common D3D12 includes and the names the application uses for the nvdx12
// helpers: namespace dx12 is the application's view of nvdx12
// (docs/DX12_PORTING_GUIDE.md section 1).

#include <cstdint>

#include <nvdx12/basic_types.hpp>
#include <nvdx12/check_error.hpp>
#include <nvdx12/debug_util.hpp>

// The preview Agility SDK headers (fetched by cmake/DirectX12Sdk.cmake) are
// first on the include path, so these resolve to the SDK copies rather than
// the Windows SDK ones. The partitioned TLAS and cluster API
// (ID3D12DeviceRaytracing2) comes from that SDK; an SDK without it fails to
// compile.
#include <d3d12sdklayers.h>
#include <dxgi1_6.h>
#include <d3dx12.h>


namespace dx12 {

using nvdx12::ComPtr;

// The command list every backend function records into. Enhanced barriers
// need ID3D12GraphicsCommandList7; ray tracing (SetPipelineState1,
// DispatchRays, BuildRaytracingAccelerationStructure) is on 4.
using CommandList = ID3D12GraphicsCommandList7*;

// Device interface the backend holds; the cluster / PTLAS feature query asks for
// ID3D12Device16 itself (Context::queryClustersAndPtlas).
using Device = ID3D12Device14;

using nvdx12::hresultToString;
using nvdx12::setDebugName;

}  // namespace dx12
