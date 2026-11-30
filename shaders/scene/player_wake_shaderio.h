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

// Player wake -- the trail of recent player positions that shoves nearby
// branches aside.
//
// CPU producer: PlayerWakeTracker (src/scene/player_wake.hpp).
// GPU consumers: computeLocalBoneTransform3x4 (shaders/forest/forest_shaderio.h)
// and the isFoliage branch of scattered_objects_write_instances.comp.hlsl.
//
// Deliberately not routed through the wind simulation. A wind cell is several
// times wider than a body (Renderer::initWindSimulation), and
// plants sample it once at their root (computeWindSpeedAtRoot) -- a grid-borne
// push can only lean a whole plant, never express "the branches at my chest
// moved and the trunk did not".
//
// Stateless on the GPU: springback falls out of each point's `age` rather than
// being integrated, which keeps this compatible with the analytic sway -- that
// carries no per-bone state precisely so it can stay instanceable and blendable
// across LODs.
#ifndef PLAYER_WAKE_SHADERIO_H
#define PLAYER_WAKE_SHADERIO_H

// The math below is shared HLSL/C++ so it can also be evaluated on the host:
// define PLAYER_WAKE_HOST_MATH before including this to pull it in. Nothing in
// the app does, so a normal C++ build sees only the structs.
#ifdef __cplusplus
#include <cstddef>
#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
using namespace glm;
#define PW_OUT(_type) _type&
#define PW_TWO_PI glm::two_pi<float>()
namespace player_wake_shaderio {
#else
#include "misc_utils.h"  // M_PI
#define PW_OUT(_type) out _type
#define PW_TWO_PI (2.0 * M_PI)
#endif

// Length of the trail. PlayerWakeTracker appends a sample every
// Contact::spacing meters traveled, so 24 covers several meters -- enough for
// the wake to lag visibly behind a running player.
#define MAX_PLAYER_WAKE_POINTS 24

struct PlayerWakePoint
{
  vec3  position;  // World-space player center when this sample was taken
  float radius;    // Contact radius in meters; branches inside it get pushed

  vec3  motion;  // World-space direction the player was traveling (normalized)
  float speed;   // Speed / Contact::referenceSpeed (1 = full-strength push, capped at 2); drives push magnitude

  float age;  // Seconds since the sample was taken; drives decay + springback

  // Vertical half-extent of the player's body about `position`, in meters.
  // A person is a standing capsule, not a ball: modeling contact as a sphere
  // around one point either misses the ground cover at their feet or, widened
  // enough to reach it, starts shoving branches well above their head.
  float halfHeight;
};

struct PlayerWake
{
  // Bounds of every active point, expanded by the ground-cover reach
  // horizontally and by halfHeight vertically.
  // The per-plant early-out tests against this, so plants nowhere near the
  // player pay one AABB test per node and nothing else.
  vec3     aabbMin;
  float    strength;  // Global multiplier. 0 disables the feature entirely.
  vec3     aabbMax;
  uint32_t pointCount;

  // Springback shaping, see playerWakeEnvelope.
  float recoveryFrequency;  // Hz of the overshoot oscillation
  float recoveryDamping;    // 1/s decay of the envelope
  float maxPushAngle;       // Per-bone clamp in radians, before the global one
  float depthExponent;      // relDepth^this gates the trunk out of the effect

  // Scales the part of the springback that swings back *past* the rest pose.
  // 1 is a plain damped cosine, which spends longer pulling branches toward
  // the player than it ever spent pushing them away -- see playerWakeEnvelope.
  float overshoot;

  PlayerWakePoint points[MAX_PLAYER_WAKE_POINTS];
};

#ifdef __cplusplus
// Natural layout: every member is 4-byte aligned, so the HLSL side packs
// these with no padding and the host struct has to match exactly.
static_assert(sizeof(PlayerWakePoint) == 10 * sizeof(float), "PlayerWakePoint must stay tightly packed");
static_assert(offsetof(PlayerWake, points) + MAX_PLAYER_WAKE_POINTS * sizeof(PlayerWakePoint) == sizeof(PlayerWake),
              "PlayerWake must have no trailing padding");
#endif

#if !defined(__cplusplus) || defined(PLAYER_WAKE_HOST_MATH)

// Springback, evaluated from the sample's age rather than integrated: the same
// curve an underdamped spring would trace, without the per-bone state.
//
// `overshoot` scales the part that swings back past the rest pose. A plain
// damped cosine is badly lopsided here -- at 0.8 Hz and damping 2.2 it is
// positive for 0.31 s then negative for 0.63 s, reaching -0.27 -- and since
// every sample ages in lockstep that reads as the whole thicket swinging
// *toward* the player: branches that look attracted rather than pushed.
float playerWakeEnvelope(float age, float frequency, float damping, float overshoot)
{
  float e = exp(-damping * age) * cos(PW_TWO_PI * frequency * age);
  return (e >= 0.0f) ? e : (e * overshoot);
}

// Distance from `p` to the segment [a,b], returning the normalized position `t`
// of the closest point. Branches are tested as segments because a branch is
// meters long: its origin can sit inside the trunk while the part being brushed
// is at the far end.
float playerWakeDistanceToSegment(vec3 p, vec3 a, vec3 b, PW_OUT(float) t)
{
  vec3  ab = b - a;
  float d  = dot(ab, ab);
  // Degenerate segment (zero-length shaft): fall back to a point test.
  t = (d > 1e-8f) ? clamp(dot(p - a, ab) / d, 0.0f, 1.0f) : 0.0f;
  return length(p - (a + t * ab));
}

// Contribution of one wake sample to a bone whose shaft runs from `boneStart`
// to `boneEnd`. `dir` is the unit push direction, the return value the signed
// strength; both are zero when the bone is out of contact. Direction and
// strength stay separate because the caller combines samples as a weighted
// average -- see playerWakeAccumulate.
float playerWakePointPush(PlayerWakePoint wp, vec3 boneStart, vec3 boneEnd, float recoveryFrequency, float recoveryDamping, float overshoot, PW_OUT(vec3) dir)
{
  dir = vec3(0.0f, 0.0f, 0.0f);

  // Contact volume is a vertical ellipsoid, not a sphere: `radius` horizontal,
  // `halfHeight` vertical. Scaling Y turns it back into a sphere so the plain
  // segment-distance routine can do the work. A sphere centered on one point of
  // the player misses the ground cover at their feet entirely.
  float yScale  = wp.radius / max(wp.halfHeight, 1e-3f);
  vec3  scaledP = vec3(wp.position.x, wp.position.y * yScale, wp.position.z);
  vec3  scaledA = vec3(boneStart.x, boneStart.y * yScale, boneStart.z);
  vec3  scaledB = vec3(boneEnd.x, boneEnd.y * yScale, boneEnd.z);

  float t;
  float dist = playerWakeDistanceToSegment(scaledP, scaledA, scaledB, t);
  if(dist >= wp.radius)
  {
    return 0.0f;
  }

  // Direction is taken in world space, from the unscaled closest point.
  vec3 closest = mix(boneStart, boneEnd, t);

  // Smooth radial falloff. smoothstep rather than a linear ramp so a branch
  // entering the radius does not start moving with a visible velocity step.
  float falloff = 1.0f - smoothstep(0.0f, wp.radius, dist);

  // Push direction: away from the player, blended with the direction of
  // travel. Pure "away from the body" alone makes branches part symmetrically
  // like a bow wave, which reads as a force field; mixing in the travel
  // direction makes them get knocked forward and swept aside, which is what
  // brushing through foliage actually looks like.
  vec3  away    = closest - wp.position;
  float awayLen = length(away);
  vec3  awayDir = (awayLen > 1e-5f) ? away / awayLen : wp.motion;

  // How far to trust "away from the player" as a direction.
  //
  // It is the obvious way to push a branch, and it is ill-defined exactly where
  // the effect is strongest: for a branch sitting on the player's center line,
  // `away` is a near-zero vector whose direction swings through 180 degrees as
  // the player walks past. A branch 2 cm off the path swings 77 deg
  // in a single 5 cm step (24 deg at 10 cm, 3 deg at 80 cm), so the smallest
  // wobble in the player's path flips it between two poses.
  //
  // Inside that zone the direction of travel takes over instead, which is both
  // stable and what actually happens: a branch you walk straight into gets
  // carried along with you, not squeezed out sideways.
  float radialConfidence = smoothstep(0.0f, 0.35f * wp.radius, awayLen);

  vec3 blended = awayDir * radialConfidence + wp.motion * (0.5f * clamp(wp.speed, 0.0f, 1.0f));

  float blendLen = length(blended);
  if(blendLen < 1e-4f)
  {
    // Dead center and standing still: there is no direction to push in. Better
    // no push than an arbitrary one that flickers.
    return 0.0f;
  }

  dir = blended / blendLen;

  // Fade the strength out along with the confidence, so a branch crossing the
  // ambiguous zone eases through it rather than snapping to the travel
  // direction at full force.
  return falloff * wp.speed * min(blendLen, 1.0f) * playerWakeEnvelope(wp.age, recoveryFrequency, recoveryDamping, overshoot);
}


// Running total for combining several wake points against one branch.
//
// A weighted average, not a sum: the trail is sampled by distance traveled,
// so the number of points overlapping a branch tracks the player's speed
// rather than how hard they are pushing, and summing would make a slow walk
// shove harder than a run.
//
// Accumulate/resolve rather than one call taking the whole PlayerWake, so
// neither caller has to copy that ~1 kB block per bone and the scatter pass can
// widen each point's radius on the way through.
struct PlayerWakeAccumulator
{
  vec3  weightedDir;
  float weightSum;
  float peak;  // signed: the springback goes negative on the overshoot
};

PlayerWakeAccumulator playerWakeBegin()
{
  PlayerWakeAccumulator acc;
  acc.weightedDir = vec3(0.0f, 0.0f, 0.0f);
  acc.weightSum   = 0.0f;
  acc.peak        = 0.0f;
  return acc;
}

// Taken and returned by value rather than through an out parameter: HLSL `out`
// is undefined on entry, and the scalars are passed individually so neither
// caller has to copy the ~1 kB PlayerWake block into registers per bone.
PlayerWakeAccumulator playerWakeAccumulate(PlayerWakeAccumulator acc,
                                           PlayerWakePoint       wp,
                                           vec3                  boneStart,
                                           vec3                  boneEnd,
                                           float                 recoveryFrequency,
                                           float                 recoveryDamping,
                                           float                 overshoot)
{
  vec3  dir;
  float w = playerWakePointPush(wp, boneStart, boneEnd, recoveryFrequency, recoveryDamping, overshoot, dir);
  if(w != 0.0f)
  {
    acc.weightedDir += dir * w;
    acc.weightSum += abs(w);
    if(abs(w) > abs(acc.peak))
    {
      acc.peak = w;
    }
  }
  return acc;
}

// World-space shove, or zero if nothing was in contact. The averaged direction
// is shorter than unit when the points disagree, which is the cancellation we
// want; scaling it by the peak magnitude keeps the strength independent of how
// many points happened to overlap.
vec3 playerWakeResolve(PlayerWakeAccumulator acc)
{
  return (acc.weightSum < 1e-6f) ? vec3(0.0f, 0.0f, 0.0f) : (acc.weightedDir / acc.weightSum) * abs(acc.peak);
}

#endif  // !__cplusplus || PLAYER_WAKE_HOST_MATH

#ifdef __cplusplus
}  // namespace player_wake_shaderio
#endif

#endif  // PLAYER_WAKE_SHADERIO_H
