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

# Forest module: plant ingestion, LOD bake, caches, runtime cluster pipeline, OMM wiring.
set(FOREST_SOURCES
  src/forest/forest_generator.cpp               src/forest/forest_generator.hpp
  src/forest/forest_generator_cache.cpp
  src/forest/forest_loader.cpp                  src/forest/forest_loader.hpp
  src/forest/forest_loader_speedtree_xml.cpp
  src/forest/forest_lod_config.h
  src/forest/mesh_normals.hpp
  src/forest/forest_dx12.cpp                    src/forest/forest_dx12.hpp
  src/forest/forest_dx12_accel.cpp
  src/forest/forest_dx12_clusters.cpp
  src/forest/forest_dx12_init.cpp
  src/forest/forest_dx12_pipelines.cpp
  src/forest/forest_dx12_write_instances.cpp
)

set(FOREST_PLANT_LOD_SOURCES
  src/forest/plant_lod/plant_lod_types.hpp
  src/forest/plant_lod/plant_lod_internal.hpp
  src/forest/plant_lod/plant_lod_bone_fit.cpp
  src/forest/plant_lod/plant_lod_omm_proxy.cpp
  src/forest/plant_lod/plant_lod_bake.cpp
)
