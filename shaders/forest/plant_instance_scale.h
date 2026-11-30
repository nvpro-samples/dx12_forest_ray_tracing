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

#ifndef PLANT_INSTANCE_SCALE_H
#define PLANT_INSTANCE_SCALE_H

// Per-instance uniform plant scale range, shared by getPlantScaleFactor
// (forest_shaderio.h) and its host twin forestgen::getPlantHashScale
// (src/forest/forest_generator.hpp), which agree bit for bit.
#define PLANT_INSTANCE_SCALE_MIN 0.8f
#define PLANT_INSTANCE_SCALE_RANGE 0.2f
#define PLANT_INSTANCE_SCALE_MAX 1.0f

#endif  // PLANT_INSTANCE_SCALE_H
