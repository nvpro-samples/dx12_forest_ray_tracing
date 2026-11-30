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

#include <array>
#include <glm/glm.hpp>

#include "scene/player_wake_shaderio.h"

// PlayerWakeTracker -- CPU producer for the player wake (the trail of recent
// player positions that shoves branches aside as you walk through them).
//
// Owns a short oldest-first trail of samples of where the player has been, ages them, and
// packs them into the player_wake_shaderio::PlayerWake block that the forest
// and scattered-object instance-write passes read. See shaders/scene/player_wake_shaderio.h for why
// the effect does not go through the wind simulation, and
// computeLocalBoneTransform3x4 for what the GPU does with it.
//
// All the state lives here rather than on the GPU on purpose: the per-bone
// animation is a stateless analytic function, which is what lets it be shared
// across instanced skeletons and blended across LODs. Keeping the only state
// in this trail preserves that.
class PlayerWakeTracker
{
public:
  // The volume doing the pushing.
  //
  // The defaults describe a person: a standing capsule moving at a walking
  // pace. An aircraft is the same effect with every number an order of
  // magnitude out -- a hull tens of meters across, traveling tens of meters a
  // second -- so the dimensions travel with the source rather than living on
  // the tracker.
  //
  // One trail serves both because Walk and Aircraft are mutually exclusive
  // modes: whoever is active owns it, and the caller resets on the handover.
  //
  // Every field is filled by the source: playerContact() from the tunables
  // below, Renderer from the aircraft hull.  The zero defaults only keep the
  // struct default-constructible.
  struct Contact
  {
    float radius{};          // horizontal contact radius, meters
    float halfHeight{};      // vertical half-extent about the contact center
    float centerOffset{};    // how far BELOW `position` that center sits
    float referenceSpeed{};  // speed treated as a full-strength push, m/s
    float spacing{};         // trail sample spacing, meters
    float teleportDistance{};
  };

  // The player's own profile, assembled from the tunables below so the UI
  // stays the single place they are edited.
  Contact playerContact() const;

  // Advance ages and, if the source has moved far enough, append a sample.
  // `position` is the contact center reference (in walk mode this is the
  // camera; for an aircraft, the hull center).
  void update(const glm::vec3& position, float deltaTimeSeconds);
  void update(const glm::vec3& position, float deltaTimeSeconds, const Contact& contact);

  // Drop every sample. update() does this itself when the source jumps further
  // than Contact::teleportDistance (a camera cut or teleport); the renderer also
  // calls it when the trail changes hands between the player and the aircraft,
  // so one source's trail is never interpolated into the other's position.
  void reset();

  // Pack into the GPU block. Returns a wake with pointCount == 0 (and so a
  // degenerate AABB that rejects every plant) when the feature is off or
  // nothing is active.
  player_wake_shaderio::PlayerWake build() const;

  // The player's speed on the last update, m/s. Foliage contact is a level --
  // the wake holds branches aside for as long as someone stands in them -- so
  // anything wanting the *event* of brushing past has to pair it with this.
  float speed() const { return m_occupancy.speed; }

  // ---- Tunables, surfaced in the UI (see app_ui_advanced.cpp) ----

  // Master switch. Off leaves the whole feature costing one branch per node.
  bool enabled{true};

  // Global multiplier on the push angle.
  float strength{1.0f};

  // Horizontal contact radius in meters. Roughly "how far from my center line
  // do branches notice me" -- a bit wider than a body, because arms and
  // shoulders sweep.
  float radius{1.1f};

  // Vertical half-extent of the contact volume, and how far below the eye its
  // center sits: together a standing-person capsule rather than a ball at eye
  // level, which would never reach the ground cover at the player's feet.
  float halfHeight{1.1f};
  float eyeToBodyCenter{0.9f};

  // Seconds a sample stays in the wake. Past this it is dropped; combined with
  // the damping below this sets how long a branch takes to settle.
  float lifetime{1.4f};

  // Frequency and decay of the settle -- see playerWakeEnvelope.
  float recoveryFrequency{0.8f};
  float recoveryDamping{2.2f};

  // Per-bone cap on the push angle, radians. The animation clamps wind + wake
  // together to 0.3 rad, past which geometry separates from its bones; this
  // keeps the wake's own share under that.
  float maxPushAngle{0.22f};

  // relDepth is raised to this before scaling the push, which keeps the trunk
  // out of the effect. Per-bone rotations compose down the chain, so at 1 a
  // trunk bone would bend as readily as a twig and swing the whole tree.
  float depthExponent{2.5f};

  // Speed treated as "full strength", m/s. Walking is ~1.5, running ~5.
  float referenceSpeed{2.5f};

  // How hard the player displaces foliage just by standing in it, as a
  // fraction of a full-speed push. The trail alone is a disturbance that
  // passes, which is right for the branches behind you and wrong for the ones
  // you are still standing in: they would close back over a stationary player
  // within a third of a second. So the current position is re-emitted every
  // frame at age zero with at least this much strength.
  float staticPush{0.4f};

  // Scales the part of the springback that swings back past the rest pose.
  // See playerWakeEnvelope: at 1 the inward phase lasts twice as long as the
  // outward one, which reads as the foliage being attracted to the player.
  float overshoot{0.25f};

  // Extra multiplier on the push angle for scattered ground cover, which has
  // no skeleton: the whole clump pivots on one joint at its base where a tree
  // spreads the same bend over ten or more bones. Without it, identical
  // settings leave ground cover rigid next to visibly parting branches.
  float groundCoverScale{3.0f};

  // Horizontal reach multiplier for scattered ground cover: a walking person
  // sweeps a wider swath through low vegetation than their torso.
  //
  // It also has to clear the near plane of what is visible. At a 1.7 m eye and
  // a 60 deg FOV pitched ~17 deg down the ground does not enter frame until
  // ~1.6 m ahead, further than the 1.1 m body reach, so a torso-sized volume
  // only ever pushes grass that is nearer than the nearest visible ground.
  float groundCoverRadiusScale{2.0f};

  // Largest scattered-model footprint radius the wake will push, in model
  // units. Wider models are multi-plant patches, which a rigid rotation would
  // tilt like a board. The default sits between single plants and patches in
  // the shipped pack; raise it above the largest patch to push everything.
  float groundCoverMaxFootprint{0.58f};

private:
  // Minimum travel between samples, meters. Sampling every frame would pack
  // the trail into a few centimeters at high frame rates and make the wake's
  // length frame-rate dependent.
  static constexpr float kMinSpacing = 0.18f;

  // A jump larger than this between frames is a camera cut or a teleport for
  // a walking player (the aircraft scales its own off the hull).
  static constexpr float kTeleportDistance = 12.0f;

  // Whoever is currently driving the trail. Held rather than passed to build()
  // because the trail's samples were laid down by this source and have to be
  // sized as it, not as whatever is asking.
  Contact m_contact{};

  struct Sample
  {
    glm::vec3 position{0.f};
    glm::vec3 direction{0.f};
    float     speed{0.f};
    float     age{0.f};
  };

  std::array<Sample, MAX_PLAYER_WAKE_POINTS> m_samples{};
  uint32_t                                   m_count{0};  // valid trail entries, newest last
  glm::vec3                                  m_lastPosition{0.f};
  bool                                       m_hasLastPosition{false};

  // Where the player was on the *previous frame*, which is what the player's
  // velocity has to be measured against. m_lastPosition cannot serve: it only
  // moves when a sample is appended, so the distance to it is a constant while
  // standing still and dividing that by the frame time yields a push strength
  // that swings with the frame rate.
  glm::vec3 m_previousFramePosition{0.f};

  // Where the player is *now*, refreshed every frame and emitted as an
  // age-zero point on top of the trail. This is what holds foliage aside while
  // the player stands still; the trail behind them keeps aging and springs
  // back independently.
  Sample m_occupancy{};
  bool   m_hasOccupancy{false};
};
