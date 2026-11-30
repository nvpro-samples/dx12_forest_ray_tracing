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

#include "scene/player_wake.hpp"

#include <algorithm>
#include <cfloat>

void PlayerWakeTracker::reset()
{
  m_count           = 0;
  m_hasLastPosition = false;
  m_hasOccupancy    = false;
}

PlayerWakeTracker::Contact PlayerWakeTracker::playerContact() const
{
  Contact c;
  c.radius           = radius;
  c.halfHeight       = halfHeight;
  c.centerOffset     = eyeToBodyCenter;
  c.referenceSpeed   = referenceSpeed;
  c.spacing          = kMinSpacing;
  c.teleportDistance = kTeleportDistance;
  return c;
}

void PlayerWakeTracker::update(const glm::vec3& position, float deltaTimeSeconds)
{
  update(position, deltaTimeSeconds, playerContact());
}

void PlayerWakeTracker::update(const glm::vec3& position, float deltaTimeSeconds, const Contact& contact)
{
  m_contact = contact;

  if(!enabled)
  {
    reset();
    return;
  }

  // Keep speed estimates bounded and let samples age during paused or invalid playback steps.
  const float dt = (deltaTimeSeconds > 1e-5f) ? std::min(deltaTimeSeconds, 0.25f) : (1.f / 60.f);

  if(!m_hasLastPosition)
  {
    m_lastPosition          = position;
    m_previousFramePosition = position;
    m_hasLastPosition       = true;
    return;
  }

  const glm::vec3 delta    = position - m_lastPosition;
  const float     distance = glm::length(delta);

  // Reset across camera cuts; each contact type supplies a threshold for its travel speed.
  if(distance > m_contact.teleportDistance)
  {
    reset();
    m_lastPosition          = position;
    m_previousFramePosition = position;
    m_hasLastPosition       = true;
    return;
  }

  // Measure velocity between frames, independently of trail-sample spacing.
  const glm::vec3 frameDelta    = position - m_previousFramePosition;
  const float     frameDistance = glm::length(frameDelta);
  const float     speed         = frameDistance / dt;
  const glm::vec3 heading       = (frameDistance > 1e-5f) ? (frameDelta / frameDistance) : glm::vec3(0.f);
  m_previousFramePosition       = position;

  // Refresh occupancy even while stationary, so foliage stays clear of the body.
  m_occupancy.position  = position;
  m_occupancy.age       = 0.f;
  m_occupancy.speed     = speed;
  m_occupancy.direction = heading;
  m_hasOccupancy        = true;

  // Age everything first, then drop what has expired. Samples are ordered
  // oldest-first, so the expired ones are always a prefix.
  for(uint32_t i = 0; i < m_count; i++)
  {
    m_samples[i].age += dt;
  }

  uint32_t firstAlive = 0;
  while(firstAlive < m_count && m_samples[firstAlive].age > lifetime)
  {
    firstAlive++;
  }
  if(firstAlive != 0)
  {
    for(uint32_t i = firstAlive; i < m_count; i++)
    {
      m_samples[i - firstAlive] = m_samples[i];
    }
    m_count -= firstAlive;
  }

  if(distance < m_contact.spacing)
  {
    // Existing samples keep aging until the next spacing interval.
    return;
  }

  // Retain speed and heading at the time the sample is laid down.
  Sample sample;
  sample.position  = position;
  sample.direction = (frameDistance > 1e-5f) ? heading : (delta / distance);
  sample.speed     = speed;
  sample.age       = 0.f;

  if(m_count == MAX_PLAYER_WAKE_POINTS)
  {
    // Keep the bounded sample array oldest-first.
    for(uint32_t i = 1; i < m_count; i++)
    {
      m_samples[i - 1] = m_samples[i];
    }
    m_count--;
  }

  m_samples[m_count++] = sample;
  m_lastPosition       = position;
}

player_wake_shaderio::PlayerWake PlayerWakeTracker::build() const
{
  player_wake_shaderio::PlayerWake wake{};

  wake.recoveryFrequency = recoveryFrequency;
  wake.recoveryDamping   = recoveryDamping;
  wake.maxPushAngle      = maxPushAngle;
  wake.depthExponent     = depthExponent;
  wake.strength          = enabled ? strength : 0.f;

  wake.overshoot = overshoot;

  if(!enabled || (m_count == 0 && !m_hasOccupancy) || strength <= 0.f)
  {
    wake.pointCount = 0;
    // Inverted bounds: the per-plant early-out is an AABB overlap test, so
    // this rejects every plant without needing a separate "off" branch there.
    wake.aabbMin = glm::vec3(FLT_MAX);
    wake.aabbMax = glm::vec3(-FLT_MAX);
    return wake;
  }

  glm::vec3 lo(FLT_MAX);
  glm::vec3 hi(-FLT_MAX);

  // Both forest and ground cover reject against this box; cover has the larger radius.
  const float     reach = m_contact.radius * std::max(1.f, groundCoverRadiusScale);
  const glm::vec3 extent(reach, m_contact.halfHeight, reach);

  // Normalize by contact type so the same response settings cover walking and aircraft.
  const float contactReferenceSpeed = std::max(m_contact.referenceSpeed, 0.01f);

  auto emitPoint = [&](uint32_t index, const Sample& s, float normalizedSpeed) {
    // Center the contact capsule below the camera eye.
    const glm::vec3 center = s.position - glm::vec3(0.f, m_contact.centerOffset, 0.f);

    player_wake_shaderio::PlayerWakePoint& p = wake.points[index];
    p.position                               = center;
    p.radius                                 = m_contact.radius;
    p.halfHeight                             = m_contact.halfHeight;
    p.motion                                 = s.direction;
    p.speed                                  = normalizedSpeed;
    p.age                                    = s.age;

    lo = glm::min(lo, center - extent);
    hi = glm::max(hi, center + extent);
  };

  for(uint32_t i = 0; i < m_count; i++)
  {
    emitPoint(i, m_samples[i], std::min(m_samples[i].speed / contactReferenceSpeed, 2.0f));
  }

  uint32_t count = m_count;

  // The occupancy point last, so it survives if the trail is full: it
  // replaces the newest trail sample, which sits beside it anyway.
  if(m_hasOccupancy)
  {
    if(count == MAX_PLAYER_WAKE_POINTS)
    {
      count--;
    }

    // Never weaker than the standing-still floor: the body is in the way
    // whether or not it is moving.
    emitPoint(count, m_occupancy, std::max(staticPush, std::min(m_occupancy.speed / contactReferenceSpeed, 2.0f)));
    count++;
  }

  wake.pointCount = count;
  wake.aabbMin    = lo;
  wake.aabbMax    = hi;
  return wake;
}
