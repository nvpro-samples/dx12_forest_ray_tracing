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

# Everything that populates the world -- materials, lights, wind, aircraft,
# scattered objects -- both the loaders and their D3D12 glue.
set(SCENE_SOURCES
  src/scene/scene.hpp
  src/scene/accel_buildinfo.cpp                src/scene/accel_buildinfo.hpp
  src/scene/accel_compaction.hpp
  src/scene/cache_stream.hpp
  src/scene/worker_threads.hpp
  src/scene/scene_dx12.cpp                     src/scene/scene_dx12.hpp
  src/scene/scene_dx12_textures.cpp
  src/scene/scattered_objects_loader.cpp       src/scene/scattered_objects_loader.hpp
  src/scene/scattered_objects_dx12.cpp         src/scene/scattered_objects_dx12.hpp
  src/scene/gltf_loader.cpp                    src/scene/gltf_loader.hpp
  src/scene/tinygltf_impl.cpp
  src/scene/noise_texture.cpp                  src/scene/noise_texture.hpp
  src/scene/light_generator.cpp                src/scene/light_generator.hpp
  src/scene/light_dx12.cpp                     src/scene/light_dx12.hpp
  src/scene/wind_dx12.cpp                      src/scene/wind_dx12.hpp
  src/scene/player_wake.cpp                    src/scene/player_wake.hpp
  src/scene/aircraft.cpp                       src/scene/aircraft.hpp
  src/scene/aircraft_dx12.cpp                  src/scene/aircraft_dx12.hpp
)
