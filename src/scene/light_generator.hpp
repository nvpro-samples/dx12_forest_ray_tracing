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

#pragma once

#include <vector>
#include <random>
#include <glm/glm.hpp>
#include "terrain_generator.hpp"

#include "shaders/scene/light_shaderio.h"

// CPU-only light placement, run once on scene load.  Produces the *static*
// half of `SceneDx12::lights` (torches on trails, magic stones on the
// ground, fireflies hovering above terrain).  The caller is expected to
// concatenate this with any dynamic lights (spells, dropped flashlight)
// before uploading to `SceneDx12::lightRenderBuffer`.  No GPU work happens
// here — the matching shaders that consume the placed lights live in
// `shaders/scene/lights_update.comp.hlsl` and the closest-hit emission paths.
namespace lightgen {

// Empirical scale that maps the UI's "intensity" slider (which is in the
// same units as the static-light intensities) to the per-light radiometric
// quantity expected by the shader. Tuned against the default tone mapper at
// 1.0 exposure to give a reasonable spotlight at ~30 m; should not need to
// change unless those defaults move.
//
// Shared by every place that converts a UI intensity to a shader-side
// intensity: the static lights here, the dynamic torch and spell lights in
// renderer_scene.cpp, and the handheld / fleet flashlights
// (Renderer::appendFlashlightLikeLight).
constexpr float kLightIntensityNormalizationFactor = 166.67f;

// Two parallel arrays sized exactly the same: `renderLights[i]` is the
// 32-byte GPU-side data, `metadata[i]` is the per-light animation state
// lights_update reads for the same light.  The split is intentional: the metadata is hot for
// the animation compute shader and cold for everything else, so it lives
// in its own buffer.
struct LightGenerationResult
{
  std::vector<light_shaderio::LightRenderData> renderLights;
  std::vector<light_shaderio::LightMetadata>   metadata;
};

struct LightCreateInfo
{
  glm::vec2 terrainSize{1000.0f, 1000.0f};
  float     lightDensity{0.01f};  // lights / m²; total = density * terrainSize.x * terrainSize.y
  uint32_t  seed{42};

  // The three proportions are normalized inside `generateLights`, so they
  // do not need to sum to exactly 1.0 — but anything close avoids surprise.
  float torchProportion{0.4f};       // type 0: torches placed on trails (queried via `isTorchLightPosition`)
  float magicStoneProportion{0.3f};  // type 1: stones on the ground
  float fireflyProportion{0.3f};     // type 2: animated fireflies, ticked by `lights_update.comp.hlsl`

  float     torchHeight{1.5f};
  float     torchIntensity{500.0f};
  float     torchSize{0.5f};
  glm::vec3 torchColorCool{1.0f, 0.5f, 0.2f};
  glm::vec3 torchColorHot{1.0f, 0.9f, 0.4f};

  float     magicStoneIntensity{500.0f};
  float     magicStoneSize{0.3f};
  glm::vec3 magicStoneColor1{0.5f, 2.8f, 2.6f};  // teal / blue-green (dinoflagellate)
  glm::vec3 magicStoneColor2{0.9f, 3.3f, 1.6f};  // green (foxfire fungus)
  glm::vec3 magicStoneColor3{0.5f, 2.3f, 3.0f};  // cyan (jellyfish / deep-sea)

  float     fireflyIntensity{500.0f};
  float     fireflySize{0.1f};
  float     fireflySpeedKmh{3.0f};
  glm::vec3 fireflyColor{2.5f, 2.7f, 1.0f};  // warm yellow-green (natural firefly glow)

  const terraingen::Terrain* terrain{nullptr};  // optional; if null, fireflies/torches placement falls back to flat ground

  bool operator==(const LightCreateInfo&) const = default;
};

// Predicate used by torch placement: samples the terrain at `pos` (requires
// ground type eGroundWithoutVegetation or eRoad) and runs a 3x3 flatness probe
// (8 height samples on a 2 m grid around the center).
// Dereferences info.terrain, so the caller must ensure it is non-null.
bool isTorchLightPosition(const LightCreateInfo& info, const glm::vec2& pos);

LightGenerationResult generateLights(const LightCreateInfo& info);

}  // namespace lightgen
