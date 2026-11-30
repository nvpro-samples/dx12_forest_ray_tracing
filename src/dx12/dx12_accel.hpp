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

// Acceleration structures (BLAS / TLAS), opacity micromap arrays and
// compaction, from nvdx12. Partitioned TLAS and clusters are in dx12_rtas.hpp.

#include <nvdx12/acceleration_structures.hpp>

#include "dx12_common.hpp"
#include "dx12_resources.hpp"

namespace dx12 {

using nvdx12::AccelerationStructureBuildData;
using nvdx12::cmdAccelerationStructureBarrier;
using nvdx12::cmdCopyCompacted;
using nvdx12::cmdEmitCompactedSizes;
using nvdx12::kScratchAlignment;
using nvdx12::makeOmmLinkage;
using nvdx12::makeTriangleGeometry;
using nvdx12::OpacityMicromapBuildData;
using nvdx12::toTransformMatrix;

}  // namespace dx12
