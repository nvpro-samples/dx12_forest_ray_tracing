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

#include <cstdint>

#include <glm/vec3.hpp>

// RendererSettings -- bundle of user-facing configuration knobs that the UI
// and the JSON config layer mutate directly on the renderer, reached through
// Renderer::settings(). Keeping them out of the Renderer class leaves its
// public surface to the per-subsystem owners and gives the renderer one place
// to validate config changes if it ever needs to.
//
// Convention: fields here are written either by the UI (`app_ui_*.cpp`) or
// by the config layer (`app_config.cpp`). The renderer reads them every
// frame from `m_settings`.
//
// The fields are public POD-style (no m_ prefix): plain data the UI binds
// its widgets to directly.
struct RendererSettings
{
  // ---- Light master toggles + densities + animation flags ------------------
  bool     enableLights{false};          // "Local lights": the generated torches, magic stones and fireflies only
  bool     enableTorches{true};          // Toggle for torch lights
  bool     enableMagicStones{true};      // Toggle for magic stone lights
  bool     enableFireflies{true};        // Toggle for firefly lights
  bool     enableLightAnimation{false};  // Toggle for animation (torch bobbing, firefly flight)
  uint32_t shadowRayBudget{1};           // Shadow rays at the primary hit; halved (min 1) on later bounces
  float    lightDensity{0.0007f};        // Lights per square meter

  // Distance past which a primary hit stops bouncing (meters), i.e. how far
  // GI reaches beyond the near field. 0 or less disables the cutoff entirely.
  float giDistanceCutoff{50.0f};
  // Upper bound on path throughput luminance, the firefly clamp. Lower values
  // eat real energy from bright specular paths.
  float fireflyClampLuminance{5.0f};

  // Debug / profiling: shade only primary rays from the sun center, with no
  // shadow rays and no GI bounces. Disabled by default. Useful as a baseline
  // when measuring or visualizing the cost of NEE / GI.
  bool primaryOnlyNoShadows{false};
  // Cloud shadows use per-pixel/per-frame stratified jitter instead of the
  // stable world-space dither (see LIGHTING_FLAG_DECORRELATE_CLOUD_SHADOWS).
  bool decorrelateCloudShadowSamples{false};
  // Stratify environment-direction dimensions across 8x8 screen tiles.
  // Disable to compare against plain per-pixel rotations.
  bool stratifiedEnvironmentSampling{true};
  // Trace twice as many primary environment rays in alternating 8x4 tiles
  // and none in the other tiles, preserving one ray per pixel on average.
  bool checkerboardEnvironmentSampling{false};
  // Share the coarse primary environment proposal across each 2x2 screen
  // quad, while retaining independent per-pixel jitter inside the chosen bin.
  bool groupEnvironmentDirections2x2{false};
  // Replace the importance-tree descent with an exact O(1) alias lookup.
  // The tree remains available so this can be disabled for A/B comparisons.
  bool useSkyAliasSampling{true};
  // Skip Russian roulette on the first indirect bounce so every shaded pixel
  // gets a real GI sample. Costs bounce rays, so it stays off: it is the
  // reference giCompensationStrength below is tuned against, not the shipping
  // path.
  bool deferRussianRouletteFirstBounce{false};
  // Strength of the analytic ambient control variate for Russian roulette;
  // 0 is plain roulette and any value is unbiased. Tuned against
  // deferRussianRouletteFirstBounce; the fit is view-dependent, so prefer undershooting.
  float giCompensationStrength{0.3f};
  // Ratio of per-step jitter in volumetric cloud ray marching.
  // 0 = fixed step size, 1 = fully randomized step length.
  float cloudNoiseRatio{0.5f};
  // JITTER_SEQUENCE_* (render_shaderio.h): 0 = Wang hash, 1 = unclipped Halton(2,3), 2 = none.
  uint32_t dlssJitterSequence{1u};
  // DLSS depth guide mode: true = hardware depth (NDC z/w), false = linear depth.
  bool dlssUseHwDepth{true};
  // Scale factor applied to diffuse albedo guide before writing for DLSS.
  float dlssDiffuseAlbedoMultiplier{4.0f};
  // Fade the diffuse albedo guide toward neutral where one pixel covers more
  // than a leaf (see the guide write in raytrace_beauty_gi.rgen.hlsl). Trades
  // canopy micro-contrast for temporal stability, a trade judged by eye.
  bool dlssFlattenAlbedoGuide{true};
  // Strength the toggle selects; the stability gain flattens out above ~0.75.
  static constexpr float kDlssGuideFlattenMax = 0.5f;
  // Multiply diffuse texture inputs by PI before shading (asset compatibility toggle).
  bool diffuseTexturesTimesPi{false};
  // 0=None, 1=Linear->sRGB (forward), 2=sRGB->Linear (inverse).
  uint32_t diffuseTextureSrgbTransform{0u};

  // ---- Light-type proportions (should sum to ~1.0) -------------------------
  float torchProportion{0.4f};
  float magicStoneProportion{0.3f};
  float fireflyProportion{0.3f};

  // ---- Per-light-type parameters: torch ------------------------------------
  float     torchHeight{1.5f};  // Height above terrain (meters)
  float     torchIntensity{1000.0f};
  float     torchSize{0.5f};                   // Sphere size (meters)
  glm::vec3 torchColorCool{1.0f, 0.5f, 0.2f};  // Cool end of fire-color gradient
  glm::vec3 torchColorHot{1.0f, 0.9f, 0.4f};   // Hot end of fire-color gradient
  bool      torchBobbing{true};
  float     torchBobbingAmplitude{0.15f};
  float     torchBobbingSpeed{2.0f};

  // ---- Per-light-type parameters: magic stones -----------------------------
  float magicStoneIntensity{60.0f};
  float magicStoneSize{0.3f};
  // Bioluminescence-inspired palette (cohesive ~equal magnitude so the three
  // variants stay balanced; overall brightness set by magicStoneIntensity):
  glm::vec3 magicStoneColor1{0.5f, 2.8f, 2.6f};  // teal / blue-green (dinoflagellate)
  glm::vec3 magicStoneColor2{0.9f, 3.3f, 1.6f};  // green (foxfire fungus)
  glm::vec3 magicStoneColor3{0.5f, 2.3f, 3.0f};  // cyan (jellyfish / deep-sea)

  // ---- Per-light-type parameters: fireflies --------------------------------
  float     fireflyIntensity{2000.0f};
  float     fireflySize{0.1f};
  float     fireflySpeedKmh{3.0f};
  glm::vec3 fireflyColor{2.5f, 2.7f, 1.0f};  // warm yellow-green (natural firefly glow)

  // ---- Spell parameters ----------------------------------------------------
  float     spellSpeed{50.0f};     // m/s
  float     spellDuration{30.0f};  // s
  float     spellIntensity{20000.0f};
  glm::vec3 spellColor{0.5f, 1.5f, 2.5f};  // blue magic

  // ---- Flashlight ----------------------------------------------------------
  bool      flashlightEnabled{false};
  bool      flashlightDropped{false};
  glm::vec3 droppedFlashlightPosition{0.0f};
  glm::vec3 droppedFlashlightDirection{0.0f, 0.0f, 1.0f};
  float     flashlightIntensity{1000.0f};
  float     flashlightRange{20.0f};      // authoritative handheld reach (spotlights honor radius, not brightness)
  float     flashlightConeAngle{75.0f};  // degrees
  glm::vec3 flashlightColor{1.0f, 0.95f, 0.9f};  // warm white

  // ---- Time of day / season (sun position) ---------------------------------
  float timeOfDay{12.0f};       // hours [0,24], 12 = noon
  float dayOfYear{172.0f};      // day [1,365], 172 = summer solstice
  float starBrightness{0.03f};  // [0,1]
  float skyBrightness{1.0f};    // [0,1]

  // ---- Wind / fan tweakables -----------------------------------------------
  float fanStrength{15.0f};  // Default chosen for visible effect
  float fanRadius{40.0f};
};
