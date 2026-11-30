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

// Wind sway rules shared by the forest bone animation (forest/forest_shaderio.h)
// and the scattered-object writer (scene/scattered_objects_write_instances.comp.hlsl).
// getWindInfluence is also compiled as C++ (forest_shaderio::getDefaultWindInfluence).
#ifndef PLANT_SWAY_H
#define PLANT_SWAY_H

// Wind animation modes: forest ShaderParameters::windMode and ScatteredObjectsShaderIO::windMode.
static const uint32_t WIND_MODE_RANDOM_BREEZE = 0u;
static const uint32_t WIND_MODE_SIMULATION    = 1u;

#ifdef __cplusplus
#define PLANT_SWAY_INLINE inline
#else
#define PLANT_SWAY_INLINE
#endif
// Wind magnitude (air-grid velocity units) to animation influence in [0, 1), half-way at 2.0.
PLANT_SWAY_INLINE float getWindInfluence(float windMagnitude)
{
  return windMagnitude / (windMagnitude + float(2.0));
}

#ifndef __cplusplus
// sin(2 pi t / period + phase) with t = timeMs / 1000 wrapped to a 1000 s cycle
// for float precision. The period is snapped so the cycle holds a whole number
// of periods; otherwise every plant's phase would jump at each wrap.
float getSwayWave(float timeMs, float period, float phase)
{
  float wrappedTime = mod(timeMs / 1000.0, 1000.0);
  float cycles      = max(round(1000.0 / max(period, 1e-3)), 1.0);
  return sin(wrappedTime * cycles * (6.28318530718 / 1000.0) + phase);
}
#endif

#endif  // PLANT_SWAY_H
