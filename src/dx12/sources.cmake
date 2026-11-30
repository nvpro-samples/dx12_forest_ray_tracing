# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# D3D12 backend: the application's names for the nvdx12 / nvdx12app helpers
# (namespaces dx12 and dxapp), the composed Context and the partitioned TLAS / cluster wrappers.
set(DX12_SOURCES
  src/dx12/dx12_common.hpp
  src/dx12/dx12_context.hpp             src/dx12/dx12_context.cpp
  src/dx12/dx12_resources.hpp           src/dx12/dx12_resources.cpp
  src/dx12/dx12_descriptor_heap.hpp
  src/dx12/dx12_commands.hpp            src/dx12/dx12_commands.cpp
  src/dx12/dx12_shaders.hpp
  src/dx12/dx12_pipelines.hpp           src/dx12/dx12_pipelines.cpp
  src/dx12/dx12_accel.hpp
  src/dx12/dx12_rtas.hpp                src/dx12/dx12_rtas.cpp
  src/dx12/dx12_profiler.hpp
  src/dx12/dx12_application.hpp
)
