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

#include "light_generator.hpp"
#include "light_dx12.hpp"  // kMaxStaticLights: the slot count LightsDx12 reserves.
#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <glm/gtc/packing.hpp>
#include <glm/gtc/constants.hpp>

namespace lightgen {

namespace {

// Largest radius stored in the fp16 `LightRenderData::radius` field (the fp16
// maximum is 65504; this leaves rounding headroom).
constexpr float kMaxHalfFloatRadius = 65000.0f;

// Color magnitude = "intrinsic" intensity of the chosen palette entry; it is
// factored out so `light.colorR/G/B` only carry hue and `light.intensity`
// carries the user-visible scalar (`intensityScale`, already divided by
// kLightIntensityNormalizationFactor) times that magnitude.  This matches
// what the shader expects for HDR tone mapping.
void setLightColor(light_shaderio::LightRenderData& light, glm::vec3 color, float intensityScale)
{
  // A negative channel (an HDR color edit has no lower bound) adds no light.
  color                = glm::max(color, glm::vec3(0.0f));
  float colorMagnitude = glm::length(color);
  // A black (or non-finite) palette entry is an unlit light, not a division by zero.
  if(!(colorMagnitude > 0.0f) || !std::isfinite(colorMagnitude))
  {
    light.colorR = light.colorG = light.colorB = 0;
    light.intensity                            = 0.0f;
    return;
  }
  color = color / colorMagnitude;

  light.colorR = uint8_t(glm::clamp(color.x, 0.0f, 1.0f) * 255.0f);
  light.colorG = uint8_t(glm::clamp(color.y, 0.0f, 1.0f) * 255.0f);
  light.colorB = uint8_t(glm::clamp(color.z, 0.0f, 1.0f) * 255.0f);

  light.intensity = intensityScale * colorMagnitude;
}

}  // namespace

bool isTorchLightPosition(const LightCreateInfo& info, const glm::vec2& pos)
{
  terraingen::TerrainSample centerSample = info.terrain->getFromAbsoluteCoordinates(pos.x, pos.y);

  // Torches require open ground (trails or roads) so they don't end up clipping into trees.
  if(centerSample.terrainType != terraingen::TerrainType::eGroundWithoutVegetation
     && centerSample.terrainType != terraingen::TerrainType::eRoad)
  {
    return false;
  }

  // 3x3 flatness probe at 2m spacing.  The 2m height threshold is loose
  // intentionally — strict flatness yields almost no valid placements on
  // the procedural terrain; the look only needs "roughly flat".
  float       centerHeight  = centerSample.height;
  const float maxHeightDiff = 2.0f;

  for(int32_t x = -1; x <= 1; x++)
  {
    for(int32_t y = -1; y <= 1; y++)
    {
      if(x == 0 && y == 0)
        continue;

      float sampleX = pos.x + float(x) * 2.0f;
      float sampleY = pos.y + float(y) * 2.0f;

      terraingen::TerrainSample sample = info.terrain->getFromAbsoluteCoordinates(sampleX, sampleY);

      if(std::abs(sample.height - centerHeight) > maxHeightDiff)
      {
        return false;
      }
    }
  }

  return true;
}

LightGenerationResult generateLights(const LightCreateInfo& info)
{
  const double terrainArea     = double(info.terrainSize.x) * double(info.terrainSize.y);
  const double requestedLights = std::max(0.0, terrainArea * double(info.lightDensity));
  uint32_t     numLights       = 0;

  // Hard cap: the static lights must fit in the slots LightsDx12 reserves
  // (`kMaxStaticLights`, also the default of `LightsDx12::InitInfo::maxLightCount`).
  // Clamped in floating point so a huge density cannot overflow the cast.
  if(requestedLights > double(kMaxStaticLights))
  {
    LOGI("Lights: Capping requested %.0f lights to %u (density=%.6f)\n", requestedLights, kMaxStaticLights, info.lightDensity);
    numLights = kMaxStaticLights;
  }
  else
  {
    numLights = uint32_t(requestedLights);
  }

  // A density of 0 disables the static lights; the caller handles an empty set.
  if(numLights == 0)
    return {};

  // Normalize the three type proportions (the header documents this contract),
  // negative or NaN ones counting as 0. Otherwise config-loaded proportions make
  // targetTorches + targetMagicStones exceed numLights and the uint32 remainder
  // below underflows to a huge value, skewing everything toward fireflies.
  const float torchProportion   = std::max(0.f, info.torchProportion);
  const float stoneProportion   = std::max(0.f, info.magicStoneProportion);
  const float fireflyProportion = std::max(0.f, info.fireflyProportion);
  const float proportionSum     = torchProportion + stoneProportion + fireflyProportion;
  const float torchFraction     = proportionSum > 0.f ? torchProportion / proportionSum : (1.f / 3.f);
  const float stoneFraction     = proportionSum > 0.f ? stoneProportion / proportionSum : (1.f / 3.f);

  uint32_t targetTorches     = uint32_t(numLights * torchFraction);
  uint32_t targetMagicStones = uint32_t(numLights * stoneFraction);
  uint32_t targetFireflies   = numLights - targetTorches - targetMagicStones;  // Remainder

  nvutils::ScopedTimer st("Lights: Generating %u lights total (Torches: %u, Magic Stones: %u, Fireflies: %u)",
                          numLights, targetTorches, targetMagicStones, targetFireflies);

  LightGenerationResult result;
  result.renderLights.reserve(numLights);
  result.metadata.reserve(numLights);

  std::mt19937                          rng(info.seed);
  std::uniform_real_distribution<float> unitDist(0.0f, 1.0f);
  std::uniform_real_distribution<float> heightDist(1.0f, 4.0f);  // For fireflies

  uint32_t numTorches     = 0;
  uint32_t numMagicStones = 0;
  uint32_t numFireflies   = 0;

  uint32_t attempts = 0;
  // 10x oversampling: dense terrains can reject many torch placements due
  // to the flatness check, so we need slack to converge on the target count.
  uint32_t maxAttempts = numLights * 10;
  uint32_t skipped     = 0;

  // 30 m minimum XZ spacing between any two lights, whatever their type, so
  // torches do not cluster on the few trail cells and lights spread evenly.
  const float minDistance   = 30.0f;
  const float minDistanceSq = minDistance * minDistance;

  // Spatial hash for the min-spacing test. Accepted lights are bucketed by
  // their minDistance-sized XZ cell; a candidate then only compares against
  // the 3x3 cell neighborhood instead of every accepted light. Because the
  // cell size equals minDistance, any two points within minDistance fall in
  // the same or adjacent cells, so this is exact — the same accept/reject
  // decisions as an all-pairs scan — but O(n) amortized rather than O(n^2)
  // (matters at high light densities, up to kMaxStaticLights lights).
  std::unordered_map<int64_t, std::vector<glm::vec2>> spatialGrid;
  auto cellKey   = [](int32_t cx, int32_t cz) -> int64_t { return (int64_t(cx) << 32) | int64_t(uint32_t(cz)); };
  auto cellCoord = [minDistance](float v) -> int32_t { return int32_t(std::floor(v / minDistance)); };

  while(result.renderLights.size() < numLights && attempts < maxAttempts)
  {
    attempts++;

    // Probabilistic round-robin between the three light types so a hard-to-place
    // type (typically torches) does not exhaust all attempts before the others run.
    uint32_t remainingTorches   = (numTorches < targetTorches) ? (targetTorches - numTorches) : 0;
    uint32_t remainingStones    = (numMagicStones < targetMagicStones) ? (targetMagicStones - numMagicStones) : 0;
    uint32_t remainingFireflies = (numFireflies < targetFireflies) ? (targetFireflies - numFireflies) : 0;
    uint32_t totalRemaining     = remainingTorches + remainingStones + remainingFireflies;

    uint32_t lightType;
    if(totalRemaining == 0)
      break;

    float roll = unitDist(rng) * totalRemaining;
    if(roll < remainingTorches)
      lightType = TERRAIN_LIGHT_TORCH;
    else if(roll < remainingTorches + remainingStones)
      lightType = TERRAIN_LIGHT_MAGIC_STONE;
    else
      lightType = TERRAIN_LIGHT_FIREFLY;

    glm::vec2 pos{unitDist(rng) * info.terrainSize.x - info.terrainSize.x * 0.5f,
                  unitDist(rng) * info.terrainSize.y - info.terrainSize.y * 0.5f};

    light_shaderio::LightRenderData light{};
    light_shaderio::LightMetadata   data{};

    light.flags       = lightType & TERRAIN_LIGHT_TYPE_MASK;
    data.basePosition = glm::vec3(pos.x, 0.0f, pos.y);

    if(info.terrain != nullptr)
    {
      terraingen::TerrainSample sample = info.terrain->getFromAbsoluteCoordinates(pos.x, pos.y);

      if(lightType == TERRAIN_LIGHT_TORCH)
      {
        if(!isTorchLightPosition(info, pos))
        {
          skipped++;
          continue;
        }

        light.position   = glm::vec3(pos.x, sample.height + info.torchHeight, pos.y);
        light.radius     = glm::packHalf1x16(glm::clamp(20.0f + unitDist(rng) * 10.0f, 0.0f, kMaxHalfFloatRadius));
        light.sphereSize = glm::packHalf1x16(info.torchSize);
        // lights_update.comp.hlsl places torches at basePosition every frame (plus
        // the optional bobbing), so the anchor must carry the terrain height.
        data.basePosition = light.position;

        // Fire palette varies along the cool→hot axis to imply temperature variation between torches.
        float     temp  = unitDist(rng);
        glm::vec3 color = glm::mix(info.torchColorCool, info.torchColorHot, temp);

        setLightColor(light, color, info.torchIntensity / kLightIntensityNormalizationFactor);
        light.spotAnglePacked = 0;  // 0 → point light (no cone) for torches
        light.directionPacked = 0;

        data.animPhase = unitDist(rng) * glm::two_pi<float>();  // 2π — random bobbing phase
        data.animSpeed = 1.0f + unitDist(rng) * 0.5f;           // unused (global bobbing speed); keeps the RNG sequence
      }
      else if(lightType == TERRAIN_LIGHT_MAGIC_STONE)
      {
        if(sample.terrainType == terraingen::TerrainType::eWater)
        {
          skipped++;
          continue;
        }

        light.position   = glm::vec3(pos.x, sample.height + 0.2f, pos.y);
        light.radius     = glm::packHalf1x16(glm::clamp(15.0f + unitDist(rng) * 10.0f, 0.0f, kMaxHalfFloatRadius));
        light.sphereSize = glm::packHalf1x16(info.magicStoneSize);

        // Pick one of three palettes uniformly so the placement looks varied without explicit clustering logic.
        float     hue            = unitDist(rng);
        float     intensityScale = info.magicStoneIntensity / kLightIntensityNormalizationFactor;
        glm::vec3 color          = hue < 0.33f ? info.magicStoneColor1 :
                                   hue < 0.66f ? info.magicStoneColor2 :
                                                 info.magicStoneColor3;

        setLightColor(light, color, intensityScale);
        light.spotAnglePacked = 0;
        light.directionPacked = 0;

        data.basePosition = light.position;
        data.animPhase    = unitDist(rng) * glm::two_pi<float>();
        data.animSpeed    = 0.3f + unitDist(rng) * 0.2f;
      }
      else
      {
        if(sample.terrainType == terraingen::TerrainType::eWater)
        {
          skipped++;
          continue;
        }

        float flyHeight  = heightDist(rng);
        light.position   = glm::vec3(pos.x, sample.height + flyHeight, pos.y);
        light.radius     = glm::packHalf1x16(glm::clamp(12.0f + unitDist(rng) * 8.0f, 0.0f, kMaxHalfFloatRadius));
        light.sphereSize = glm::packHalf1x16(info.fireflySize);

        // Asymmetric channel offsets shift the hue slightly per firefly so a
        // crowd of them does not look monochromatic — green moves more than red,
        // blue moves opposite, producing greenish-yellow variation.
        float     hueOffset      = (unitDist(rng) - 0.5f) * 0.6f;
        float     intensityScale = info.fireflyIntensity / kLightIntensityNormalizationFactor;
        glm::vec3 color          = info.fireflyColor + glm::vec3(hueOffset * 0.5f, hueOffset * 0.8f, -hueOffset * 0.3f);

        setLightColor(light, color, intensityScale);
        light.spotAnglePacked = 0;
        light.directionPacked = 0;

        data.basePosition = light.position;
        data.animPhase    = unitDist(rng) * glm::two_pi<float>();
        // For fireflies `animSpeed` is the wander rate lights_update scales the
        // flight by: the km/h setting / 3.6, with ±50% jitter for variety.
        float baseSpeedMps = info.fireflySpeedKmh / 3.6f;
        data.animSpeed     = baseSpeedMps * (0.5f + unitDist(rng) * 1.0f);
      }

      // XZ spacing test against every accepted light of any type; only the
      // 3x3 cell neighborhood can hold one within minDistance (see spatialGrid).
      bool          tooClose = false;
      const int32_t cx       = cellCoord(light.position.x);
      const int32_t cz       = cellCoord(light.position.z);
      for(int32_t dz = -1; dz <= 1 && !tooClose; dz++)
      {
        for(int32_t dx = -1; dx <= 1 && !tooClose; dx++)
        {
          auto it = spatialGrid.find(cellKey(cx + dx, cz + dz));
          if(it == spatialGrid.end())
            continue;
          for(const glm::vec2& p : it->second)
          {
            float diffX  = light.position.x - p.x;
            float diffZ  = light.position.z - p.y;
            float distSq = diffX * diffX + diffZ * diffZ;
            if(distSq < minDistanceSq)
            {
              tooClose = true;
              break;
            }
          }
        }
      }

      if(tooClose)
      {
        skipped++;
        continue;
      }
    }
    else
    {
      // Default height if no terrain data
      light.position   = glm::vec3(pos.x, 2.0f, pos.y);
      light.radius     = glm::packHalf1x16(10.0f);
      light.sphereSize = glm::packHalf1x16(0.5f);
      light.colorR = light.colorG = light.colorB = 255;
      light.intensity                            = 1.0f;

      data.basePosition = light.position;
    }

    result.renderLights.push_back(light);
    result.metadata.push_back(data);

    // Register the accepted light in the spatial grid so later candidates can
    // spacing-test against it (mirrors result.renderLights; only read on the
    // terrain path above).
    spatialGrid[cellKey(cellCoord(light.position.x), cellCoord(light.position.z))].emplace_back(light.position.x,
                                                                                                light.position.z);

    // Increment counters
    if(lightType == TERRAIN_LIGHT_TORCH)
      numTorches++;
    else if(lightType == TERRAIN_LIGHT_MAGIC_STONE)
      numMagicStones++;
    else
      numFireflies++;
  }

  if(result.renderLights.size() < numLights)
  {
    LOGI("Lights: placed %zu of %u requested (%u torches, %u magic stones, %u fireflies); %u candidates rejected\n",
         result.renderLights.size(), numLights, numTorches, numMagicStones, numFireflies, skipped);
  }

  return result;
}

}  // namespace lightgen
