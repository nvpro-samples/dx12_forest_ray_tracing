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

# The renderer module: the top-level Renderer class, the RenderSubsystems
# aggregator, every per-stage D3D12 helper, the shared Resources and the
# TLAS/PTLAS infrastructure.
set(RENDERER_SOURCES
  src/renderer/renderer.cpp                 src/renderer/renderer.hpp
  src/renderer/renderer_settings.hpp
  src/renderer/renderer_pipelines.cpp
  src/renderer/renderer_scene.cpp
  src/renderer/render_subsystems.hpp
  src/renderer/sky_env_map.cpp              src/renderer/sky_env_map.hpp
  src/renderer/g_buffer.cpp                 src/renderer/g_buffer.hpp
  src/renderer/acceleration_structures.cpp  src/renderer/acceleration_structures.hpp
  src/renderer/ray_tracing_pipeline.cpp     src/renderer/ray_tracing_pipeline.hpp
  src/renderer/player_probe.cpp             src/renderer/player_probe.hpp
  src/renderer/aircraft_probe.cpp           src/renderer/aircraft_probe.hpp
  src/renderer/shader_hit_groups.hpp
  src/renderer/accel_tlas.cpp               src/renderer/accel_tlas.hpp
  src/renderer/accel_partitioned.hpp
  src/renderer/resources.cpp                src/renderer/resources.hpp
)
