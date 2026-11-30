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

#include "aircraft.hpp"
#include "wind_dx12.hpp"
#include "nvutils/logger.hpp"
#include "shaders/renderer/render_shaderio.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <glm/gtc/constants.hpp>
#include <glm/gtx/quaternion.hpp>

// Airspeed at which gust buffeting reaches full strength, m/s. Low enough that
// ordinary flight sits well into the effect rather than at the bottom of it.
static constexpr double kGustFullAirspeed = 25.0;

// How long a contact keeps suppressing the tilt after it stops being reported.
//
// The probe samples the world with a ray bundle, so against canopy the contact
// set flickers -- whole frames come back empty while the craft is plainly still
// wedged. Read directly it gives a tilt that strobes; latched, it reads the
// same information as a state.
static constexpr double kBlockedHoldSeconds = 0.35;

// Speed along the thrust, as a fraction of top speed, at which the craft counts
// as traveling freely again and gets its lean back. Deliberately small: a
// craft grinding along a cliff face at walking pace is still stopped.
static constexpr double kBlockedSpeedFraction = 0.12;

// Minimum height of the chase / orbit / static camera above the ground or
// standing water (groundOrWaterHeightAt), meters.
static constexpr double kCameraTerrainClearance = 2.0;

// Wires up the aircraft to its camera, terrain reference (for ground
// clamping / altitude readouts) and optional wind sim.  Spawns one
// downwash emitter per slot in `m_windEmitterIds`.
void Aircraft::init(std::shared_ptr<nvutils::CameraManipulator> camera, const terraingen::Terrain* terrain, WindDx12* wind)
{
  m_camera  = camera;
  m_terrain = terrain;
  m_wind    = wind;

  if(camera)
  {
    m_position = camera->getEye();
  }

  if(m_terrain)
  {
    m_terrainHeight       = groundOrWaterHeightAt(m_position.x, m_position.z);
    m_altitudeAboveGround = m_position.y - m_terrainHeight;
  }

  m_chaseCameraPosition = chaseCameraTarget();
  if(m_wind)
  {
    glm::vec2 pos2D(float(m_position.x), float(m_position.z));
    for(int32_t i = 0; i < kNumDownwashEmitters; i++)
    {
      m_windEmitterIds[i] =
          m_wind->addAircraftEmitter(pos2D, 0.0f, float(config.downwashRadius), float(config.downwashFrequency));
    }
  }
}

glm::dvec3 Aircraft::ambientWindVelocity() const
{
  if(m_wind == nullptr)
    return glm::dvec3(0.0);

  const WindDx12::WindParams& params = m_wind->getWindParams();
  return glm::dvec3(params.globalWindDirection.x, 0.0, params.globalWindDirection.y) * double(params.globalWindStrength);
}

// Height of the world under a world XZ, as an AIRCRAFT sees it: the terrain
// heightmap, raised to the standing-water surface wherever there is any.
//
// The two differ by the whole depth of a pond. The heightmap is the bed, which
// is the right answer for a player wading; the drawn terrain is clamped up to
// the water plane, and the bed underneath is not built as geometry at all. A
// craft has to use the surface -- both as its altimeter datum and as the floor
// its backstop clamps to -- or it flies to the bottom of lakes.
double Aircraft::groundOrWaterHeightAt(double x, double z) const
{
  const double ground = double(m_terrain->getFromAbsoluteCoordinates(float(x), float(z)).height);
  return std::max(ground, double(m_terrain->standingWaterSurfaceAt(float(x), float(z))));
}

void Aircraft::configureFromBoundingBox(const glm::vec3& aabbMin, const glm::vec3& aabbMax)
{
  m_modelAABBMin = aabbMin;
  m_modelAABBMax = aabbMax;

  glm::vec3 size = aabbMax - aabbMin;

  float length = size.z;
  float height = size.y;
  float width  = size.x;
  float maxDim = std::max({length, height, width});

  config.chaseCameraDistance = maxDim * 2.0;

  // Camera height = half the distance + half the model height yields a
  // ~25° viewing angle, which frames anything from a small drone to a
  // medium-sized aircraft acceptably without per-model tuning.
  config.chaseCameraHeight = config.chaseCameraDistance * 0.5 + height * 0.5;

  // 0.8 × footprint diagonal: a single emitter wider than the footprint
  // produces the strong downwash core + soft edge gradient we want
  // visually, without adding more emitters (which produce standing-wave
  // artifacts).
  float footprintDiagonal = std::sqrt(width * width + length * length);
  config.downwashRadius   = footprintDiagonal * 0.8f;

  config.groundEffectHeight = maxDim * 1.5;
  m_orbitDistance           = maxDim * 2.0;
}

void Aircraft::setPosition(const glm::dvec3& pos)
{
  m_position            = pos;
  m_chaseCameraPosition = chaseCameraTarget();
}

void Aircraft::setOrientation(double yaw, double pitch, double roll)
{
  m_yaw         = yaw;
  m_visualPitch = pitch;
  m_visualRoll  = roll;
}

void Aircraft::haltMotion()
{
  m_velocity    = glm::dvec3(0.0);
  m_yawRate     = 0.0;
  m_tiltThrust  = glm::dvec3(0.0);
  m_blockedHold = 0.0;
}

glm::dmat4 Aircraft::getModelMatrix() const
{
  // Order: T * Yaw * VisualPitch * VisualRoll.  Pitch/roll are
  // cosmetic only (drone-style flight model) and applied last so they
  // do not affect the velocity / camera basis derived from `m_yaw`.
  glm::dmat4 mat = glm::translate(glm::dmat4(1.0), m_position);
  mat            = glm::rotate(mat, glm::radians(m_yaw), glm::dvec3(0.0, 1.0, 0.0));
  mat            = glm::rotate(mat, glm::radians(m_visualPitch), glm::dvec3(1.0, 0.0, 0.0));
  mat            = glm::rotate(mat, glm::radians(m_visualRoll), glm::dvec3(0.0, 0.0, 1.0));
  return mat;
}

glm::dvec3 Aircraft::getForward() const
{
  double yawRad = glm::radians(m_yaw);
  return glm::dvec3(-std::sin(yawRad), 0.0, -std::cos(yawRad));
}

glm::dvec3 Aircraft::getRight() const
{
  double yawRad = glm::radians(m_yaw);
  return glm::dvec3(std::cos(yawRad), 0.0, -std::sin(yawRad));
}

glm::dvec3 Aircraft::chaseCameraTarget() const
{
  return m_position - getForward() * config.chaseCameraDistance + glm::dvec3(0, config.chaseCameraHeight, 0);
}

// Two slightly mismatched frequencies so the pitch / roll wobble never lines
// up -- looks more natural.
glm::dvec2 Aircraft::idleSway() const
{
  double swayPitch = std::sin(m_swayTime * config.idleSwayPitchFreq * 2.0 * glm::pi<double>()) * config.idleSwayAmplitude;
  double swayRoll = std::sin(m_swayTime * config.idleSwayRollFreq * 2.0 * glm::pi<double>()) * config.idleSwayAmplitude;
  return glm::dvec2(swayPitch, swayRoll);
}

// Aim direction includes `m_visualPitch` so spells and the searchlight
// follow the tilt the player sees, even though the velocity model itself
// ignores pitch.
glm::dvec3 Aircraft::getAimDirection() const
{
  double yawRad   = glm::radians(m_yaw);
  double pitchRad = glm::radians(m_visualPitch);

  glm::dvec3 aim;
  aim.x = -std::sin(yawRad) * std::cos(pitchRad);
  aim.y = std::sin(pitchRad);
  aim.z = -std::cos(yawRad) * std::cos(pitchRad);

  return glm::normalize(aim);
}

void Aircraft::setCameraMode(AircraftCameraMode mode)
{
  if(mode == m_cameraMode)
    return;

  m_cameraMode = mode;

  // Initialize camera state for new mode
  switch(mode)
  {
    case AircraftCameraMode::Chase:
      // The chase camera eases in from wherever the camera is now.
      if(m_camera)
        m_chaseCameraPosition = m_camera->getEye();
      break;

    case AircraftCameraMode::DetachedFree:
      // Start detached camera at current camera position
      if(m_camera)
      {
        m_detachedCameraPosition = m_camera->getEye();

        // Movement speed is deliberately left alone.  The manipulator's speed
        // is shared with Fly mode, so detaching keeps whatever pace the user
        // last flew (or last scrolled to while detached) -- the aircraft's own
        // top speed is far too fast to look around with.
      }
      break;

    case AircraftCameraMode::DetachedOrbit:
      // Orbit starts behind the aircraft at the chase distance, 20 degrees up
      m_orbitDistance = config.chaseCameraDistance;
      m_orbitYaw      = m_yaw;  // behind the aircraft: the orbit offset (sin, cos) is -getForward()
      m_orbitPitch    = 20.0;
      break;

    case AircraftCameraMode::StaticDrone:
      // Camera stays at current position
      if(m_camera)
      {
        m_detachedCameraPosition = m_camera->getEye();
      }
      break;
  }
}

void Aircraft::update(const AircraftInput& input, double deltaTime)
{
  if(!m_camera || !m_terrain)
    return;

  // Handle mode toggles
  if(input.toggleCameraMode)
  {
    int32_t nextMode = (static_cast<int32_t>(m_cameraMode) + 1) % kAircraftCameraModeCount;
    setCameraMode(static_cast<AircraftCameraMode>(nextMode));
  }

  // Update physics (unless in free camera mode where aircraft is static)
  if(m_cameraMode != AircraftCameraMode::DetachedFree && m_cameraMode != AircraftCameraMode::DetachedOrbit)
  {
    updatePhysics(input, deltaTime);
  }
  else
  {
    // Still update idle sway animation even when physics is disabled
    updateIdleSway(deltaTime);

    // ...and still keep the hull out of the world. "Parked" is a statement
    // about velocity, not about a right to be inside a tree, so run the same
    // resolve the physics path runs.
    //
    // The motion state is scratch here -- nothing integrates it while detached
    // -- but resolveClearance writes the velocity, so clear all of it (velocity,
    // yaw rate, thrust tilt) rather than let the next mode inherit it.
    resolveClearance();
    clampToTerrain();
    haltMotion();
  }

  // Update camera. Skipped while something else owns the camera matrix
  // (recorded-path playback) -- see setCameraControlEnabled.
  if(m_cameraControlEnabled)
    updateCamera(input, deltaTime);

  // Update wind interaction
  updateDriveLoad();
  updateWindInteraction(deltaTime);
}

void Aircraft::updateExternalMotion(const glm::dvec3& position, const glm::dvec3& velocity, double yaw, double deltaTime, double yawRateDegPerSec)
{
  if(!m_terrain)
    return;

  m_position = position;
  m_velocity = velocity;
  m_yaw      = yaw;

  // Simple visual tilt from lateral motion (kept subtle for AI aircraft)
  double forwardSpeed = glm::dot(m_velocity, getForward());
  double rightSpeed   = glm::dot(m_velocity, getRight());
  // 0.3 deg per m/s: a cruising aircraft sits a few degrees nose-down at fleet
  // cruise speed.
  double targetPitch = glm::clamp(-forwardSpeed * 0.3, -config.maxTiltAngle, config.maxTiltAngle);

  // Coordinated-turn bank: tan(phi) = v * omega / g.  Without it the fleet turns
  // completely flat -- an externally driven aircraft flies along its own forward
  // axis by construction, so the lateral-slip term above is always ~0 and the
  // only cue that it is turning at all is the heading change itself.  Sign works
  // out directly: increasing yaw is a left turn, and positive visualRoll rotates
  // the right wing up, which is a left bank.
  constexpr double kGravity    = 9.81;
  double           groundSpeed = glm::length(glm::dvec2(m_velocity.x, m_velocity.z));
  double           bank        = glm::degrees(std::atan2(groundSpeed * glm::radians(yawRateDegPerSec), kGravity));

  double targetRoll = glm::clamp(-rightSpeed * 0.5 + bank, -config.maxTiltAngle, config.maxTiltAngle);

  // Smooth tilt to avoid abrupt changes
  double tiltRate = 4.0;  // Higher = faster response
  double tiltT    = 1.0 - std::exp(-tiltRate * deltaTime);
  m_visualPitch   = glm::mix(m_visualPitch, targetPitch, tiltT);
  m_visualRoll    = glm::mix(m_visualRoll, targetRoll, tiltT);

  // Update terrain-relative altitude for downwash attenuation
  m_terrainHeight       = groundOrWaterHeightAt(m_position.x, m_position.z);
  m_altitudeAboveGround = m_position.y - m_terrainHeight;

  // Drive wind emitters from this motion
  updateDriveLoad();
  if(m_wind)
    updateWindInteraction(deltaTime);
}

void Aircraft::deactivateWindEmitters()
{
  if(!m_wind)
    return;

  for(int32_t i = 0; i < kNumDownwashEmitters; i++)
  {
    if(m_windEmitterIds[i] >= 0)
    {
      glm::vec2 emitterPos(float(m_position.x), float(m_position.z));
      m_wind->updateEmitterWithPhase(m_windEmitterIds[i], emitterPos, 0.0f, float(config.downwashRadius),
                                     float(m_position.y), 0.0f);
    }
  }
}

// Drone-style four-axis flight model.  Yaw and vertical speed follow the
// stick (acceleration-limited, exponential decay on release); horizontal
// motion integrates stick thrust against drag on the airspeed, with a capped
// brake when the stick is centered.  Pitch / roll are visual only (they show
// the thrust).
void Aircraft::updatePhysics(const AircraftInput& input, double dt)
{
  m_terrainHeight       = groundOrWaterHeightAt(m_position.x, m_position.z);
  m_altitudeAboveGround = m_position.y - m_terrainHeight;

  // Basis of the yaw at frame start; the yaw integration below does not
  // feed back into this frame's thrust or tilt.
  const glm::dvec3 forward = getForward();
  const glm::dvec3 right   = getRight();

  // Decay the blocked latch that last frame's resolve may have armed.
  m_blockedHold = std::max(0.0, m_blockedHold - dt);

  // Mode 2 stick: left-X = yaw rate.
  double targetYawRate = input.yaw * config.maxYawRate;

  double yawRateDelta = targetYawRate - m_yawRate;
  double maxYawChange = config.yawAccel * dt;
  m_yawRate += glm::clamp(yawRateDelta, -maxYawChange, maxYawChange);

  // 0.1 stick deadzone — values below it are treated as "release", which
  // triggers exponential damping rather than linearly approaching zero.
  if(std::abs(input.yaw) < 0.1)
  {
    m_yawRate *= std::exp(-config.yawDamping * dt);
  }

  m_yaw += m_yawRate * dt;

  // Mode 2 stick: left-Y = vertical speed (auto-hover when released).
  double maxVertSpeed        = config.baseVerticalSpeed * config.speedMultiplier;
  double targetVerticalSpeed = input.throttle * maxVertSpeed;
  double verticalDelta       = targetVerticalSpeed - m_velocity.y;
  double maxVerticalChange   = config.verticalAccel * dt;
  m_velocity.y += glm::clamp(verticalDelta, -maxVerticalChange, maxVerticalChange);

  if(std::abs(input.throttle) < 0.1)
  {
    m_velocity.y *= std::exp(-config.verticalDamping * dt);
  }

  // Mode 2 stick: right-X/Y = lateral / longitudinal THRUST.
  //
  // The stick commands an acceleration, not a velocity: thrust from the stick,
  // drag opposing motion, and a brake when the stick is centered. Velocity is
  // whatever the three integrate to, so momentum carries through a maneuver
  // and a release settles to a hover rather than stopping dead.
  const double maxHorizSpeed = std::max(config.baseHorizontalSpeed * config.speedMultiplier, 0.001);

  glm::dvec3   stick    = forward * double(input.pitch) + right * double(input.roll);
  const double stickMag = glm::length(stick);
  // A stick pushed into a corner is still one stick: without this, diagonal
  // input commands sqrt(2) times the thrust of a cardinal one.
  if(stickMag > 1.0)
    stick /= stickMag;

  // Treated as exactly zero rather than as a small command, so the brake below
  // is never fighting a sliver of thrust it cannot overcome.
  constexpr double kStickDeadzone = 0.1;
  const bool       handsOff       = stickMag < kStickDeadzone;

  glm::dvec3 thrust = handsOff ? glm::dvec3(0.0) : stick * config.horizontalAccel;

  // Drag, split between a linear and a quadratic term whose SUM equals the
  // available thrust at exactly maxHorizSpeed. Solving for the split rather
  // than picking coefficients keeps the commanded top speed honest: it is the
  // speed at which thrust and drag cancel, whatever the multiplier is set to.
  const double share      = std::clamp(config.horizontalDragLinearShare, 0.0, 1.0);
  const double dragLinear = share * config.horizontalAccel / maxHorizSpeed;
  const double dragQuad   = (1.0 - share) * config.horizontalAccel / (maxHorizSpeed * maxHorizSpeed);

  glm::dvec3   horizontalVel = glm::dvec3(m_velocity.x, 0.0, m_velocity.z);
  const double speed         = glm::length(horizontalVel);

  // Drag acts on AIRSPEED, not ground speed: fly into a headwind and the same
  // thrust buys less ground speed, hover in a crosswind and the air pushes you
  // downwind until something pushes back.
  const glm::dvec3 windVel  = ambientWindVelocity();
  const glm::dvec3 airVel   = horizontalVel - windVel;
  const double     airSpeed = glm::length(airVel);
  const double     dragRate = dragLinear + dragQuad * airSpeed;

  // Brake to a hover. Folded into `thrust` rather than applied separately
  // because it IS thrust -- the craft tilts back and pushes the other way --
  // and the tilt further down reads this vector to know which way to lean.
  if(handsOff)
  {
    // Station keeping: cancel what the wind alone would do to a stationary
    // craft, so a hover in a crosswind sits tilted into it rather than sagging
    // downwind. The brake below can only react to drift that has already
    // happened, and by then there is barely any lean to show.
    //
    // Evaluated at zero ground velocity on purpose: that isolates the wind's
    // contribution from the drag that slows the craft after a release, which
    // the brake owns and this must not cancel.
    // windPush is what the air does TO a stationary craft, so it points
    // downwind; holding station means thrusting the other way.
    const double     windSpeed   = glm::length(windVel);
    const glm::dvec3 windPush    = windVel * (dragLinear + dragQuad * windSpeed);
    const double     windPushMag = glm::length(windPush);
    // Never more than the craft has: in a wind it genuinely cannot hold against,
    // it should lose ground rather than cheat.
    thrust -= (windPushMag > config.horizontalAccel) ? windPush * (config.horizontalAccel / windPushMag) : windPush;

    if(speed > 1e-4)
    {
      // Capped at what would exactly arrest the craft this frame, so the brake
      // can slow it to a stop but never drive it backwards.
      const double brake = std::min(config.horizontalBrakeAccel, speed / std::max(dt, 1e-6));
      thrust -= horizontalVel * (brake / speed);
    }
  }

  // Implicit in the drag: the explicit step v += (thrust - dragRate * airVel) * dt
  // diverges once dt * dragRate nears 2, which a low speed multiplier, a strong
  // wind and a low frame rate reach together.
  horizontalVel = windVel + (airVel + thrust * dt) / (1.0 + dragRate * dt);

  // Neither drag nor a capped brake reaches rest exactly, so a craft left alone
  // creeps at a few centimeters a second forever. Below walking pace with
  // nothing asked of it, call it stopped, or the hover drifts.
  if(handsOff && glm::length(horizontalVel) < 0.05)
    horizontalVel = glm::dvec3(0.0);

  m_velocity.x = horizontalVel.x;
  m_velocity.z = horizontalVel.z;

  // Visual tilt only — does NOT feed back into velocity.  Roll is
  // halved so banking turns look subtle compared to forward pitch.
  //
  // The tilt IS the thrust vector.
  //
  // A multirotor has no other way to push sideways: it leans so some of its
  // lift points where it wants to go, so the lean is the cause of the motion
  // rather than a reaction to it. Reverse at speed and the craft leans hard
  // AGAINST its direction of travel until the velocity is shed. Deriving the
  // tilt from velocity gets that backwards; from net acceleration would leave
  // it level at a steady cruise, where the lean holding the speed up is real
  // and the acceleration is zero.
  //
  // Exception: pressed against something the motors are at full thrust, so
  // honest physics leans the craft into a tree it cannot move. Gated below.
  const double blockedFade = (m_blockedHold > 0.0) ? std::clamp(m_blockedHold / kBlockedHoldSeconds, 0.0, 1.0) : 0.0;

  // How freely the craft travels along the direction it is pushing: near zero
  // while pinned, near one in open air. With the latch, this separates
  // "stopped by a cliff" from "flying past one".
  const double alongThrust =
      handsOff ? maxHorizSpeed :
                 glm::dot(glm::dvec3(m_velocity.x, 0.0, m_velocity.z), stick / std::max(glm::length(stick), 1e-6));
  const double moving    = std::clamp(alongThrust / (kBlockedSpeedFraction * maxHorizSpeed), 0.0, 1.0);
  const double authority = 1.0 - blockedFade * (1.0 - moving);

  // Smoothed: the latch is a step and the thrust flips instantly with the
  // stick, so without this the craft snaps between poses.
  // Normalized by the stick authority, so a full-stick lean is the full tilt
  // angle and the weaker brake pitches the craft back proportionally less.
  const glm::dvec3 tiltTarget = thrust * (authority / config.horizontalAccel);
  m_tiltThrust                = glm::mix(m_tiltThrust, tiltTarget, std::min(1.0, config.tiltResponse * dt));

  double targetPitch = -glm::dot(m_tiltThrust, forward) * config.maxTiltAngle;
  double targetRoll  = -glm::dot(m_tiltThrust, right) * config.maxTiltAngle * 0.5;

  m_swayTime += dt;

  const glm::dvec2 sway      = idleSway();
  double           swayPitch = sway.x;
  double           swayRoll  = sway.y;

  // `controlMagnitude * 2` so even a small stick input cuts the idle
  // sway in half — keeps the model from swaying while you steer.
  double controlMagnitude = std::sqrt(input.pitch * input.pitch + input.roll * input.roll
                                      + input.throttle * input.throttle + input.yaw * input.yaw);
  double swayBlend        = std::max(0.0, 1.0 - controlMagnitude * 2.0);

  targetPitch += swayPitch * swayBlend;
  targetRoll += swayRoll * swayBlend;

  // Gust buffeting. Deliberately NOT gated on swayBlend the way the idle sway
  // is: the sway is the craft idling and stops the moment it is flown, gusts
  // are the air and do not care. Two mismatched frequencies per axis, and the
  // axes on different ones again, so nothing lines up into a beat.
  //
  // Excited by AIRSPEED, not by the scene wind alone: a craft doing 40 m/s
  // through still air is buffeted as hard as one hovering in a 40 m/s gale,
  // and art configs are typically near-calm.
  m_gustTime += dt;
  const double buffeting = std::clamp((glm::length(m_velocity - ambientWindVelocity())) / kGustFullAirspeed, 0.0, 1.0);
  const double gustAmp   = config.gustTiltAmplitude * buffeting;
  if(gustAmp > 0.0)
  {
    constexpr double kTau = glm::two_pi<double>();
    targetPitch += (std::sin(m_gustTime * 0.37 * kTau) * 0.6 + std::sin(m_gustTime * 0.83 * kTau + 1.3) * 0.4) * gustAmp;
    targetRoll += (std::sin(m_gustTime * 0.29 * kTau + 2.1) * 0.6 + std::sin(m_gustTime * 0.61 * kTau + 0.7) * 0.4) * gustAmp;
  }

  double tiltBlend = std::min(1.0, config.tiltResponse * dt);
  m_visualPitch    = glm::mix(m_visualPitch, targetPitch, tiltBlend);
  m_visualRoll     = glm::mix(m_visualRoll, targetRoll, tiltBlend);

  m_position += m_velocity * dt;

  // Clearance first, heightmap backstop second: the probe is the authority on
  // where the world is, and clampToTerrain() only has to catch what it missed.
  resolveClearance();
  clampToTerrain();
}

void Aircraft::updateIdleSway(double dt)
{
  // Accumulate time for continuous sway motion
  m_swayTime += dt;

  // In detached modes, aircraft is idle so full sway
  const glm::dvec2 sway        = idleSway();
  double           targetPitch = sway.x;
  double           targetRoll  = sway.y;

  // Smooth the visual tilt
  double tiltBlend = std::min(1.0, config.tiltResponse * dt);
  m_visualPitch    = glm::mix(m_visualPitch, targetPitch, tiltBlend);
  m_visualRoll     = glm::mix(m_visualRoll, targetRoll, tiltBlend);
}

// ---- Clearance collision --------------------------------------------------
//
// Standoff kept between the hull box and anything it touches. Small on purpose:
// this is also the gap a landed aircraft sits at, so a generous value would
// leave every aircraft hovering a foot above its own skid marks. It is not a
// safety factor -- the safety factor is the hull box itself, which is the full
// model AABB including the rotor disc.
static constexpr double kHullMargin = 0.30;

// Floor on each hull half-extent: keeps a usable hull when no model AABB was
// configured (all zero) and for models under 2 m across.
static constexpr double kMinHullHalfExtent = 1.0;

// Travel time the probe rays reach beyond the hull. The point cloud is one
// frame old, so what matters is not that it covered the craft when it was cast
// but that it still covers where the craft has got to -- this is how far ahead
// that coverage is bought. Longer costs nothing but a longer ray.
static constexpr double kProbeLookaheadSeconds = 0.4;

// How far below the heightmap the backstop clamp is allowed to sit once the
// probe is authoritative. The two disagree by design: the drawn terrain is
// displaced off the smooth heightmap by up to TERRAIN_DISP_BASE_SCALE / 2 in
// EITHER direction, so a backstop at the heightmap exactly would lift the craft off
// ground that is genuinely lower than the CPU believes. Dropping it clear of
// the displacement band leaves it catching real burial and nothing else.
static constexpr double kHeightmapBackstopSlack = 3.0;

// Horizontal velocity retained per frame while resting on a ground-ish contact.
// The same 0.95 the heightmap clamp uses, and for the same reason: without it a
// landed aircraft skates across the terrain at full stick.
static constexpr double kGroundContactFriction = 0.95;

// A contact counts as ground for the friction above when its normal is within
// ~45 degrees of straight up.
static constexpr double kGroundNormalDotUp = 0.7;

// A contact counts as a WALL -- something to climb over rather than scrape
// along -- when its normal is more than ~60 degrees off vertical. Everything
// above this is a slope, and a slope already does the right thing: projecting
// the velocity onto it carries the craft up the hill, which is where the
// "climb like on hills" behavior comes from in the first place. A wall is the
// case where that projection yields pure sideways motion and nothing else.
static constexpr double kWallNormalMaxY = 0.5;

// Blocked speed converted into climb rate. 1.0 means a craft flown at a tree at
// 20 m/s tries to climb at 20 m/s: the energy it can no longer spend going
// forward goes into going up. Capped at the craft's own commanded vertical
// speed so it never out-climbs what the pilot could ask for by hand.
static constexpr double kClimbGain = 1.0;

// How far above horizontal a solid sample has to sit before it counts as being
// OVER the hull rather than beside it. Generous, because the consequence of
// missing one is being left underground.
static constexpr double kOverheadMinY = 0.5;

// True for AIRCRAFT_PROBE_INSIDE_SOLID and AIRCRAFT_PROBE_CONTACT_SOLID, the
// two tags the probe uses for solid-geometry samples. Solid samples are taken
// on position alone; only plant samples are taken on facing. The tags are
// whole numbers stored in a float, so compare against the midpoints.
static bool probeHitIsSolid(float tag)
{
  return tag < 0.5f * (AIRCRAFT_PROBE_INSIDE_SOLID + AIRCRAFT_PROBE_MISS)
         || tag > 0.5f * (AIRCRAFT_PROBE_CONTACT + AIRCRAFT_PROBE_CONTACT_SOLID);
}

// AIRCRAFT_PROBE_MISS: not a surface sample at all.
static bool probeHitIsMiss(float tag)
{
  return std::abs(tag - AIRCRAFT_PROBE_MISS) < 0.5f;
}

// Ceiling on a single frame of buried-escape. Being inside solid geometry is an
// invalid state, so the escape wants to be decisive -- dribbling out a meter at
// a time while the velocity is repeatedly clipped is what "stuck" feels like --
// but not so decisive that a spurious reading teleports the craft across the
// map.
static constexpr double kMaxBuriedEscape = 10.0;

glm::dvec3 Aircraft::getHullHalfExtents() const
{
  const glm::dvec3 half = 0.5 * glm::dvec3(m_modelAABBMax - m_modelAABBMin);
  return glm::max(half, glm::dvec3(kMinHullHalfExtent));
}

glm::dvec3 Aircraft::getHullCenter() const
{
  // The model matrix is T * Ry(yaw) * (cosmetic pitch/roll), so the hull sits at
  // the yaw rotation of the AABB center offset. The cosmetic tilt is left out on
  // purpose: it does not move the aircraft, and folding it in would make the
  // collision hull wobble along with the idle sway.
  const glm::dvec3 c = 0.5 * glm::dvec3(m_modelAABBMin + m_modelAABBMax);

  // Ry maps local +X to getRight() and local +Z to -getForward().
  return m_position + getRight() * c.x + glm::dvec3(0.0, c.y, 0.0) - getForward() * c.z;
}

double Aircraft::hullExtentAlong(const glm::dvec3& dirWorld) const
{
  const glm::dvec3 h = getHullHalfExtents();

  // Into the model frame. Only magnitudes are used, so the sign convention
  // between local +Z and getForward() does not matter here.
  const glm::dvec3 local(std::abs(glm::dot(dirWorld, getRight())), std::abs(dirWorld.y),
                         std::abs(glm::dot(dirWorld, getForward())));

  // Exit distance of a ray leaving the center of an axis-aligned box: the
  // NEAREST slab wins, hence min and not max.
  double t = std::numeric_limits<double>::max();
  if(local.x > 1e-9)
    t = std::min(t, h.x / local.x);
  if(local.y > 1e-9)
    t = std::min(t, h.y / local.y);
  if(local.z > 1e-9)
    t = std::min(t, h.z / local.z);

  return (t == std::numeric_limits<double>::max()) ? 0.0 : t;
}

float Aircraft::getClearanceProbeRange() const
{
  const double reach = glm::length(getHullHalfExtents()) + kHullMargin;
  return float(reach + glm::length(m_velocity) * kProbeLookaheadSeconds);
}

void Aircraft::setClearanceProbe(const glm::dvec3& originWS, const glm::vec4* hits, uint32_t count, bool valid)
{
  m_probeValid = false;
  if(!valid || hits == nullptr || count == 0)
  {
    m_probeHits.clear();
    return;
  }

  m_probeOrigin = originWS;
  m_probeHits.assign(hits, hits + count);
  m_probeValid = true;
}

// Collide the hull box against last frame's point cloud, then slide.
//
// Runs after integration and before clampToTerrain(). Positional push plus a
// velocity projection -- no impulses, no restitution -- so the craft never
// bounces off a tree; it stops against it and slides along.
void Aircraft::resolveClearance()
{
  m_contactCount = 0;
  m_hullBuried   = false;

  // Scratch: refilled by the contact pass below.
  m_contacts.clear();

  if(!m_collisionEnabled || !m_probeValid || m_probeHits.empty())
    return;

  const glm::dvec3 center = getHullCenter();

  // Reject a cloud belonging to a pose we are no longer near. Ordinary contacts
  // are world-space points and would simply produce none, but the buried test
  // is a tally over the whole bundle and would fling the craft after a
  // teleport or a camera-preset jump.
  if(glm::length(center - m_probeOrigin) > double(getClearanceProbeRange()))
    return;

  // Cap on how far one frame may move the aircraft. Never binds in normal
  // flight, where penetration is at most one frame of travel; it is for the
  // world appearing around a stationary craft (terrain LOD popping in, a model
  // swap), which resolved in one step would read as a teleport.
  const double maxPush = 1.5 + glm::length(m_velocity) * 0.05;

  // ---- Under the world? --------------------------------------------------
  //
  // Asked as a question about POSITION, not about facing: is there solid
  // geometry directly overhead, close enough to be inside the hull?
  //
  // Facing does not survive contact with the scene. Standing water is drawn as
  // the terrain mesh clamped up to the water plane, and those clamped triangles
  // present their BACK face to a ray coming down from above -- so a craft
  // hovering legitimately over a pond reads as buried and gets shoved into the
  // water, which the heightmap backstop then pushes it back out of, forever.
  // (Foliage is two-sided cards and just as ambiguous; the solid cull mask
  // already handles that one.)
  //
  // The solid set out here is terrain and props, and terrain does not arch over
  // anything, so solid geometry inside the hull and above its center means the
  // hull is under the ground. Recovery is always upward: that is the direction
  // the world runs out in, and the one the backstop agrees with.
  double ceilingY   = -std::numeric_limits<double>::max();
  double ceilingUpY = 0.0;
  for(const glm::vec4& hit : m_probeHits)
  {
    if(!probeHitIsSolid(hit.w))
      continue;
    const glm::dvec3 toSurface = glm::dvec3(hit) - center;
    const double     distance  = glm::length(toSurface);
    if(distance <= 1e-6)
      continue;
    const glm::dvec3 direction = toSurface / distance;
    if(direction.y < kOverheadMinY || distance > hullExtentAlong(direction) + kHullMargin)
      continue;
    if(double(hit.y) > ceilingY)
    {
      ceilingY   = double(hit.y);
      ceilingUpY = hullExtentAlong(glm::dvec3(0.0, 1.0, 0.0)) + kHullMargin;
    }
  }

  if(ceilingY > -std::numeric_limits<double>::max())
  {
    m_hullBuried = true;

    // Lift until the hull's underside clears the surface that was over it.
    const double rise = std::min((ceilingY + ceilingUpY) - center.y, kMaxBuriedEscape);
    if(rise > 0.0)
    {
      m_position.y += rise;
      m_velocity.y = std::max(m_velocity.y, 0.0);
      m_velocity.x *= kGroundContactFriction;
      m_velocity.z *= kGroundContactFriction;
    }
    m_contactCount = 1;
    return;
  }

  // ---- Ordinary clearance ------------------------------------------------
  //
  // Every solid sample counts as a surface, whichever way it is wound (see
  // above). Only plant samples are taken on facing, and the probe has already
  // discarded the back-facing ones of those.
  for(const glm::vec4& hit : m_probeHits)
  {
    if(probeHitIsMiss(hit.w))
      continue;

    const glm::dvec3 toSurface = glm::dvec3(hit) - center;
    const double     distance  = glm::length(toSurface);
    if(distance < 1e-6)
      continue;

    const glm::dvec3 outward     = toSurface / distance;
    const double     penetration = hullExtentAlong(outward) + kHullMargin - distance;
    if(penetration > 0.0)
      m_contacts.push_back({-outward, penetration});
  }

  m_contactCount = uint32_t(m_contacts.size());
  if(m_contacts.empty())
    return;

  // Arm the tilt latch. Refreshed on any frame with contacts and decayed in
  // updatePhysics, so a flickering contact set still reads as "still stuck".
  m_blockedHold = kBlockedHoldSeconds;

  // Deepest first, then one Gauss-Seidel sweep: each contact asks only for the
  // part of its penetration the accumulated push has not already resolved.
  // Summing outright would count a flat face once per ray that sampled it;
  // taking only the deepest would ignore the second wall of a corner.
  std::sort(m_contacts.begin(), m_contacts.end(),
            [](const Contact& a, const Contact& b) { return a.penetration > b.penetration; });

  glm::dvec3 push(0.0);
  for(const Contact& contact : m_contacts)
  {
    const double residual = contact.penetration - glm::dot(push, contact.normal);
    if(residual > 0.0)
      push += contact.normal * residual;
  }

  const double pushLength = glm::length(push);
  if(pushLength > maxPush)
    push *= maxPush / pushLength;
  m_position += push;

  // Remove the velocity heading into each contact. Repeated projection is what
  // makes a corner come out right: the second wall takes out what the first
  // left behind.
  //
  // On a SLOPE that is the whole answer -- the velocity slides up the incline
  // and the craft rides over. On a WALL the only direction left in the tangent
  // plane is sideways, which reads as being deflected rather than flown, so a
  // wall additionally converts the speed it absorbed into a climb demand.
  bool   onGround    = false;
  double climbDemand = 0.0;
  for(const Contact& contact : m_contacts)
  {
    const double into = glm::dot(m_velocity, contact.normal);
    if(into < 0.0)
    {
      m_velocity -= contact.normal * into;
      if(contact.normal.y < kWallNormalMaxY)
        climbDemand = std::max(climbDemand, -into * kClimbGain);
    }
    onGround = onGround || (contact.normal.y > kGroundNormalDotUp);
  }

  // Raise the floor on the climb rather than adding to it, so a pilot already
  // out-climbing the obstacle is left alone. Re-applied while the contact
  // persists; vertical damping takes it back down once clear, which is what
  // stops the craft ballooning over the top.
  if(climbDemand > 0.0)
  {
    const double maxClimb = config.baseVerticalSpeed * config.speedMultiplier;
    m_velocity.y          = std::max(m_velocity.y, std::min(climbDemand, maxClimb));
  }

  if(onGround)
  {
    m_velocity.x *= kGroundContactFriction;
    m_velocity.z *= kGroundContactFriction;
  }
}

// 5-point terrain probe (center + 4 oriented corners) keeps the AABB
// from clipping into a hill: a single-point check fails on slopes
// because the leading corner of the model can dip below the ground
// while the center is still well clear.
//
// Only a BACKSTOP while the clearance probe is running: the probe collides
// against the terrain that is actually drawn, this samples the smooth heightmap
// that terrain is displaced off, and where the two disagree the probe is right.
// See kHeightmapBackstopSlack.
void Aircraft::clampToTerrain()
{
  const glm::dvec3 forward = getForward();
  const glm::dvec3 right   = getRight();

  double halfWidth  = std::max(std::abs(m_modelAABBMin.x), std::abs(m_modelAABBMax.x));
  double halfLength = std::max(std::abs(m_modelAABBMin.z), std::abs(m_modelAABBMax.z));

  double bottomOffset = -m_modelAABBMin.y;

  double maxTerrainHeight = -1e30;

  glm::dvec2 sampleOffsets[5] = {
      {0.0, 0.0}, {halfWidth, halfLength}, {-halfWidth, halfLength}, {halfWidth, -halfLength}, {-halfWidth, -halfLength}};

  for(int32_t i = 0; i < 5; ++i)
  {
    glm::dvec3 worldOffset = right * sampleOffsets[i].x + forward * sampleOffsets[i].y;
    double     sampleX     = m_position.x + worldOffset.x;
    double     sampleZ     = m_position.z + worldOffset.z;

    // Water surface included: over a pond the flooded terrain is clamped up to
    // the water plane and the bed under it is not built at all, so the
    // heightmap alone would put the backstop ten meters below anything the
    // craft can see or the probe can hit.
    maxTerrainHeight = std::max(maxTerrainHeight, groundOrWaterHeightAt(sampleX, sampleZ));
  }

  // Center sample is for the altimeter readout only; the clamp uses
  // the max-corner so two metrics differ on slopes. Water counts here too: an
  // altimeter reading height above a lake BED is wrong for a craft hovering
  // over the lake, and the downwash emitter placed off the same number would
  // put its ground plane underneath the water.
  m_terrainHeight = groundOrWaterHeightAt(m_position.x, m_position.z);

  double minHeight = maxTerrainHeight + bottomOffset + config.minAltitude;

  // Give the probe room to hold the aircraft lower than the smooth heightmap
  // says, which is the correct answer wherever the displacement goes downward.
  if(m_collisionEnabled && m_probeValid)
    minHeight -= kHeightmapBackstopSlack;

  if(m_position.y < minHeight)
  {
    m_position.y = minHeight;

    if(m_velocity.y < 0)
    {
      m_velocity.y = 0;

      // kGroundContactFriction = aircraft stops over ~1s of contact at 60 fps;
      // tuned by feel rather than physical accuracy.
      m_velocity.x *= kGroundContactFriction;
      m_velocity.z *= kGroundContactFriction;
    }
  }

  m_altitudeAboveGround = m_position.y - m_terrainHeight;
}

void Aircraft::adjustSpeedMultiplier(double delta)
{
  config.speedMultiplier = glm::clamp(config.speedMultiplier + delta, config.minSpeedMultiplier, config.maxSpeedMultiplier);
}

double Aircraft::getFlyingSpeed() const
{
  return config.baseHorizontalSpeed * config.speedMultiplier;
}

double Aircraft::getDetachedCameraSpeed() const
{
  return m_camera ? m_camera->getSpeed() : 0.0;
}

void Aircraft::updateCamera(const AircraftInput& input, double dt)
{
  switch(m_cameraMode)
  {
    case AircraftCameraMode::Chase:
      updateChaseCamera(dt);
      break;
    case AircraftCameraMode::DetachedFree:
      updateDetachedFreeCamera(input, dt);
      break;
    case AircraftCameraMode::DetachedOrbit:
      updateDetachedOrbitCamera(input, dt);
      break;
    case AircraftCameraMode::StaticDrone:
      updateStaticDroneCamera(dt);
      break;
  }
}

void Aircraft::anchorToCameraPose()
{
  if(!isInitialized())
    return;

  glm::dvec3 eye, center, up;
  m_camera->getLookat(eye, center, up);

  glm::dvec3 forward = center - eye;
  forward.y          = 0.0;
  if(glm::length(forward) < 1e-6)
    forward = glm::dvec3(0.0, 0.0, -1.0);
  forward = glm::normalize(forward);

  // Inverse of updateChaseCamera: it puts the camera chaseCameraDistance behind
  // and chaseCameraHeight above the aircraft, so undo both to find the aircraft.
  glm::dvec3 pos = eye + forward * config.chaseCameraDistance - glm::dvec3(0.0, config.chaseCameraHeight, 0.0);

  // Floor on the underside of the HULL, not on the model's origin: aircraft
  // models usually put the origin at the skids or above, so clamping the
  // origin to the ground would bury the craft (clampToTerrain adds config.minAltitude on the next update).
  // Trees are not consulted: the probe still describes the previous position;
  // the resolve in update() lifts the craft clear over the following frames.
  const double bottomOffset = -double(m_modelAABBMin.y);
  const double floorY       = groundOrWaterHeightAt(pos.x, pos.z) + bottomOffset + kHullMargin;
  pos.y                     = std::max(pos.y, floorY);

  setPosition(pos);
  setOrientation(glm::degrees(std::atan2(-forward.x, -forward.z)));  // inverse of getForward()
  haltMotion();

  // Seed both smoothed camera positions at the preset eye so neither mode
  // lerps in from wherever it happened to be before, and the orbit at the
  // chase offset, which reproduces that eye.
  m_chaseCameraPosition    = eye;
  m_detachedCameraPosition = eye;
  m_orbitYaw               = m_yaw;
  m_orbitPitch             = glm::degrees(std::atan2(config.chaseCameraHeight, config.chaseCameraDistance));
  m_orbitDistance          = std::hypot(config.chaseCameraDistance, config.chaseCameraHeight);
}

void Aircraft::updateChaseCamera(double dt)
{
  // Target camera position: behind and above the aircraft
  glm::dvec3 targetPos = chaseCameraTarget();

  // Smooth interpolation
  double smoothFactor   = std::min(1.0, config.chaseCameraLag * dt);
  m_chaseCameraPosition = glm::mix(m_chaseCameraPosition, targetPos, smoothFactor);

  // Keep the camera above the ground or the water surface.
  const double camFloorHeight = groundOrWaterHeightAt(m_chaseCameraPosition.x, m_chaseCameraPosition.z);
  m_chaseCameraPosition.y     = std::max(m_chaseCameraPosition.y, camFloorHeight + kCameraTerrainClearance);

  // Look at aircraft center
  glm::dvec3 lookTarget = m_position;

  m_camera->setLookat(m_chaseCameraPosition, lookTarget, glm::dvec3(0, 1, 0));
}

void Aircraft::updateDetachedFreeCamera(const AircraftInput& input, double dt)
{
  // DetachedFree: Camera works like fly mode - left stick moves, right stick looks
  //
  // Just the timestep: keyMotion multiplies the Dolly / Pan delta by the
  // manipulator's speed itself, so scaling by getSpeed() here as well would
  // square it.  Fly mode integrates speed * dt, and this matches it.
  float moveSpeed = float(dt);

  // Forward/back movement (left stick Y)
  if(std::abs(input.cameraMove.y) > 0.01f)
    m_camera->keyMotion({input.cameraMove.y * moveSpeed, 0}, nvutils::CameraManipulator::Actions::Dolly);

  // Strafe movement (left stick X)
  if(std::abs(input.cameraMove.x) > 0.01f)
    m_camera->keyMotion({input.cameraMove.x * moveSpeed, 0}, nvutils::CameraManipulator::Actions::Pan);

  // Vertical movement (Shift/Ctrl or bumpers) along the world up, as in Fly.
  if(std::abs(input.cameraZoom) > 0.01f)
  {
    glm::dvec3 eye, center, up;
    m_camera->getLookat(eye, center, up);
    const glm::dvec3 lift(0.0, double(input.cameraZoom) * m_camera->getSpeed() * dt, 0.0);
    m_camera->setLookat(eye + lift, center + lift, up);
  }

  // Right-stick look is applied by Player::applyLook and mouse look by
  // ForestElement::updateCamera, as in Fly.

  // Clamp camera above the ground or the water surface; instantly, an animated
  // set would hand the camera to the manipulator's animation.
  glm::dvec3 eye, center, up;
  m_camera->getLookat(eye, center, up);
  const double floorHeight = groundOrWaterHeightAt(eye.x, eye.z);
  if(eye.y < floorHeight + 0.5)
  {
    double delta = floorHeight + 0.5 - eye.y;
    eye.y += delta;
    center.y += delta;
    m_camera->setLookat(eye, center, up);
  }
}

void Aircraft::updateDetachedOrbitCamera(const AircraftInput& input, double dt)
{
  // Orbit around the aircraft
  m_orbitYaw += input.cameraLook.x * 100.0 * dt;
  m_orbitPitch += input.cameraLook.y * 50.0 * dt;
  m_orbitPitch = glm::clamp(m_orbitPitch, -80.0, 80.0);

  // Adjust distance with zoom (min distance based on model size)
  double minOrbitDistance = config.chaseCameraDistance * 0.5;  // At least half the chase distance
  m_orbitDistance += input.cameraZoom * 20.0 * dt;
  m_orbitDistance = glm::clamp(m_orbitDistance, minOrbitDistance, 200.0);

  // Calculate camera position on sphere around aircraft
  double yawRad   = glm::radians(m_orbitYaw);
  double pitchRad = glm::radians(m_orbitPitch);

  glm::dvec3 offset;
  offset.x = std::cos(pitchRad) * std::sin(yawRad) * m_orbitDistance;
  offset.y = std::sin(pitchRad) * m_orbitDistance;
  offset.z = std::cos(pitchRad) * std::cos(yawRad) * m_orbitDistance;

  glm::dvec3 camPos = m_position + offset;

  // Keep the camera above the ground or the water surface.
  camPos.y = std::max(camPos.y, groundOrWaterHeightAt(camPos.x, camPos.z) + kCameraTerrainClearance);

  m_camera->setLookat(camPos, m_position, glm::dvec3(0, 1, 0));
}

void Aircraft::updateStaticDroneCamera(double dt)
{
  // Camera stays at fixed position, just looks at aircraft
  // Like watching a drone from a fixed observation point

  // Keep the camera above the ground or the water surface.
  const double camFloorHeight = groundOrWaterHeightAt(m_detachedCameraPosition.x, m_detachedCameraPosition.z);
  m_detachedCameraPosition.y  = std::max(m_detachedCameraPosition.y, camFloorHeight + kCameraTerrainClearance);

  m_camera->setLookat(m_detachedCameraPosition, m_position, glm::dvec3(0, 1, 0));
}

// Drive load, for the audio side. Kept out of updateWindInteraction, which
// returns early without a WindDx12: the load follows how the craft is flown,
// whether or not anything consumes its downwash.
void Aircraft::updateDriveLoad()
{
  const float horizontalSpeed = float(std::sqrt(m_velocity.x * m_velocity.x + m_velocity.z * m_velocity.z));
  const float verticalSpeed   = float(m_velocity.y);

  const float horizontalTop  = float(std::max(1.0, config.baseHorizontalSpeed * config.speedMultiplier));
  const float verticalTop    = float(std::max(1.0, config.baseVerticalSpeed * config.speedMultiplier));
  const float horizontalLoad = std::clamp(horizontalSpeed / horizontalTop, 0.0f, 1.0f);
  const float verticalLoad   = std::clamp(std::abs(verticalSpeed) / verticalTop, 0.0f, 1.0f);

  // Climbing costs more than descending at the same rate.
  const float climbBias = (verticalSpeed > 0.0f) ? 1.0f : 0.6f;
  const float demand    = std::max(horizontalLoad, verticalLoad * climbBias);

  // The floor is the point: hovering is not idling. Holding a heavy craft
  // stationary against gravity is most of the work its drives ever do, so a
  // hover has to sit well up the range rather than near zero -- otherwise the
  // sound dies exactly when the player is most likely to be listening to it.
  m_driveLoad = std::clamp(kHoverDriveLoad + (1.0f - kHoverDriveLoad) * demand, 0.0f, 1.0f);
}

// Drives the WindDx12 downwash emitter every frame.  The factors below are
// tuned by eye, not derived from rotor aerodynamics: stronger wash when
// climbing, fade with altitude, ground-effect bump near terrain.
void Aircraft::updateWindInteraction(double dt)
{
  if(!m_wind)
    return;

  // 0.02 m/s → strength scaling matches `WindDx12` defaults; changing how
  // the wind solver blends emitter velocity into the grid requires retuning
  // this.
  constexpr float windSpeedToStrength = 0.02f;
  float           baseStrength        = float(config.downwashSpeed) * windSpeedToStrength;

  float verticalVelocity = float(m_velocity.y);
  float verticalThrustFactor;
  if(verticalVelocity > 0.0f)
  {
    // Climbing: +3% downwash per m/s of climb rate.
    verticalThrustFactor = 1.0f + verticalVelocity * 0.03f;
  }
  else
  {
    // Descending: -2% per m/s, floored at 0.6 so autorotation still wakes the grass.
    verticalThrustFactor = std::max(0.6f, 1.0f + verticalVelocity * 0.02f);
  }

  // Forward flight tilts the rotor disc, so less of the wash hits the
  // ground beneath us.  -0.7%/m·s gets us a ~20% reduction at 30 m/s.
  float horizontalSpeed        = float(std::sqrt(m_velocity.x * m_velocity.x + m_velocity.z * m_velocity.z));
  float horizontalThrustFactor = std::max(0.8f, 1.0f - horizontalSpeed * 0.007f);

  float thrustFactor = verticalThrustFactor * horizontalThrustFactor;
  thrustFactor       = std::clamp(thrustFactor, 0.5f, 1.5f);

  // Two-stage altitude falloff: linear bump in the ground-effect zone,
  // exponential decay above.  Floor at 0.05 keeps a faint signal at
  // cruise altitude so dust trails do not just vanish.
  float altitudeFactor = 1.0f;
  if(m_altitudeAboveGround > 0)
  {
    if(m_altitudeAboveGround < config.groundEffectHeight)
    {
      altitudeFactor = 1.0f + 0.15f * float(1.0 - m_altitudeAboveGround / config.groundEffectHeight);
    }
    else
    {
      double heightAboveGE = m_altitudeAboveGround - config.groundEffectHeight;
      altitudeFactor       = std::exp(float(-heightAboveGE / (config.groundEffectHeight * 3.0)));
      altitudeFactor       = std::max(altitudeFactor, 0.05f);
    }
  }

  m_downwashStrength = baseStrength * altitudeFactor * thrustFactor;

  if(m_windEmitterIds[0] >= 0)
  {
    float     emitterStrength = m_downwashStrength;
    glm::vec2 emitterPos(float(m_position.x), float(m_position.z));

    // The phase is published with the emitter, but no shader reads it for a
    // downwash (only impulse emitters' phase drives the water rings).
    m_emitterPhaseTime += dt;
    float phase = float(m_emitterPhaseTime * 0.5);

    m_wind->updateEmitterWithPhase(m_windEmitterIds[0], emitterPos, emitterStrength, float(config.downwashRadius),
                                   float(m_position.y), phase);
  }
}
