/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// forest_loader.hpp --- plant asset import surface used by forest_generator.cpp.
// Implementations live in forest_loader.cpp / forest_loader_speedtree_xml.cpp.
// The loader populates Forest::uniquePlants (geometry + skeleton + materials)
// from external assets; the caller (createForest) then runs the LOD baker over
// the unique plants.

#pragma once

#include "forest_generator.hpp"

// Top-level dispatcher: loads the SpeedTree XML files listed in Forest::createInfo.
// Returns false when a file could not be opened or read (e.g. locked by another
// tool; the others are still loaded): such a forest must not be cached.  A file
// whose content is unusable is logged and skipped, the same way on every run.
bool loadPlants(forestgen::Forest& forest);

// Same contract as loadPlants, for the SpeedTree XML files.
bool loadSpeedTreeXmlPlants(const std::vector<std::string>& filenames, forestgen::Forest& forest);

// The plant_categorization.json the SpeedTree loader reads: in the deepest
// folder shared by the SpeedTree XML files of `plantFilenames`; empty when
// there are none.
std::string getPlantCategorizationFilePath(const std::vector<std::string>& plantFilenames);

// Generates plant_categorization.json from the file paths when it does not
// exist yet.  Runs before the forest cache key is computed, which
// fingerprints the file.
void ensurePlantCategorizationFile(const std::vector<std::string>& plantFilenames);