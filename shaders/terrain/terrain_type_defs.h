/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// Terrain type IDs.  Single source of truth for both the shaders and C++.
// The C++ TerrainType enum in terrain_generator.hpp derives its values
// from these constants so they can never fall out of sync.
//
// This header is intentionally dependency-free so it can be included from
// lightweight C++ headers without pulling in the full shader IO chain.

#ifndef TERRAIN_TYPE_DEFS_H
#define TERRAIN_TYPE_DEFS_H

#ifndef TERRAIN_TYPE_COUNT
#define TERRAIN_TYPE_COUNT 9
#endif

static const uint32_t TERRAIN_TYPE_WATER           = 0;
static const uint32_t TERRAIN_TYPE_GROUND          = 1;
static const uint32_t TERRAIN_TYPE_LOW_VEGETATION  = 2;
static const uint32_t TERRAIN_TYPE_MED_VEGETATION  = 3;
static const uint32_t TERRAIN_TYPE_HIGH_VEGETATION = 4;
static const uint32_t TERRAIN_TYPE_ROAD            = 5;
static const uint32_t TERRAIN_TYPE_SNOW            = 6;
static const uint32_t TERRAIN_TYPE_SHORE           = 7;
static const uint32_t TERRAIN_TYPE_ROCK            = 8;

// Material-map byte: terrain type in the low TERRAIN_MATERIAL_TYPE_BITS bits,
// material variant in the bits above.
static const uint32_t TERRAIN_MATERIAL_TYPE_BITS = 4u;

#endif
