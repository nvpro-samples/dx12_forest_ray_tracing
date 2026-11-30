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

// Player — implementation of the Fly/Walk/Aircraft FSM described in
// input_player.hpp. The per-mode update functions below are mutually
// exclusive: update() dispatches to exactly one of updateFlyMode(),
// updateWalkMode() or updateAircraftMode() per frame, after applying
// the inertia smoothing and consuming the mode-toggle pulses.

#include "input_player.hpp"
#include "camera_path.hpp"
#include "terrain_generator.hpp"
#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <cmath>

// PLAYER_PROBE_NO_HIT: the sentinel the probe compute shader writes into a
// grid cell whose ray found nothing.
#include "shaders/renderer/render_shaderio.h"

namespace {

// Rate, in meters per second, at which the eye height eases between
// config.standHeight and config.crouchHeight.
constexpr double kCrouchHeightRate = 5.0;

}  // namespace

void Player::init(std::shared_ptr<nvutils::CameraManipulator> camera,
                  const terraingen::Terrain*                  terrain,
                  WindDx12*                                   wind,
                  const forestgen::Forest*                    forest)
{
  m_camera        = camera;
  m_terrain       = terrain;
  m_forest        = forest;
  m_currentHeight = config.standHeight;

  m_aircraft.init(camera, terrain, wind);

  // Replay a mode requested before we had a camera (JSON `player.mode`).
  // Must be last: setMode(Aircraft) spawns the aircraft at the current
  // camera pose, which only exists now.
  if(m_hasPendingMode)
  {
    PlayerMode pending = m_pendingMode;
    m_hasPendingMode   = false;
    setMode(pending);
  }

  // ...and the optional startup pose, strictly after the mode: the
  // Aircraft branch of setMode() spawns the aircraft at the camera.
  if(m_hasPendingAircraftPose)
  {
    m_hasPendingAircraftPose = false;
    m_aircraft.setOrientation(m_pendingAircraftYaw);  // before setPosition, which seeds the chase camera from it
    m_aircraft.setPosition(m_pendingAircraftPos);
  }
}

void Player::setStartupAircraftPose(const glm::dvec3& position, double yawDegrees)
{
  m_pendingAircraftPos = position;
  m_pendingAircraftYaw = yawDegrees;

  if(isInitialized())
  {
    m_aircraft.setOrientation(yawDegrees);  // before setPosition, which seeds the chase camera from it
    m_aircraft.setPosition(position);
    m_aircraft.haltMotion();  // a teleport: the old velocity and rates do not carry over
    return;
  }
  m_hasPendingAircraftPose = true;
}

void Player::setCameraSpeed(double speed)
{
  if(!m_camera)
    return;
  m_camera->setSpeed(std::clamp(speed, config.minCameraSpeed, config.maxCameraSpeed));
}

void Player::returnTo(const nvutils::CameraManipulator::Camera& pose)
{
  if(!isInitialized())
    return;

  m_camera->setLookat(pose.eye, pose.ctr, pose.up);

  // Same state reset as the setMode() branches: no velocity or gait offset
  // survives a teleport, and Walk is left airborne so it settles onto whatever
  // is under the new eye.
  m_flyVelocity        = glm::dvec3(0.0);
  m_horizontalVelocity = glm::dvec2(0.0);
  m_verticalSpeed      = 0.0;
  m_isGrounded         = false;
  m_onSteepSlope       = false;
  m_gaitCameraOffset   = glm::dvec3(0.0);
  m_gaitStepLag        = 0.0;
  m_gaitBlend          = 0.0;
  m_gaitPhase          = 0.0;
  m_gaitFootfallPhase  = 0.0;
  m_gaitFootfallCount  = 0;
  m_gaitHasPrevGround  = false;
  // The pose above replaced the look target, so the head tilt it carried is
  // gone with it.
  resetTransientWalkState();

  if(m_mode == PlayerMode::Aircraft)
  {
    spawnAircraftAtCamera();
    m_aircraft.haltMotion();
  }
}

void Player::update(const PlayerInput& input, double deltaTime)
{
  if(!m_camera || !m_terrain)
    return;

  // Events describe THIS frame only. Cleared before anything can raise one,
  // so a caller that reads them after update() sees exactly what happened
  // between the two calls.
  m_audioEvents = AudioEvents{};

  // Crouch, as a fraction of the full stand-to-crouch travel. Reported every
  // frame because it is a level, not an event.
  {
    const double range = config.standHeight - config.crouchHeight;
    m_audioEvents.crouchAmount =
        (range > 1e-4) ? float(std::clamp((config.standHeight - m_currentHeight) / range, 0.0, 1.0)) : 0.0f;
  }

  // Air time, for the landing gate. Accumulated here rather than in the walk
  // physics so it survives every path that can put the player in the air.
  if(m_isGrounded)
    m_airborneTime = 0.0;
  else
    m_airborneTime += deltaTime;

  PlayerInput filtered = input;

  // Inertia smoothing: exponential low-pass on move/look/altitude with a
  // time constant scaled by the UI slider (m_cameraInertia in [0..1]).
  // Aircraft has its own physics so we skip smoothing in that mode.
  if(m_cameraInertia > 0.0 && (m_mode == PlayerMode::Fly || m_mode == PlayerMode::Walk))
  {
    double timeConstant = std::max(0.001, config.inertiaTime) * m_cameraInertia;
    double alpha        = 1.0 - std::exp(-deltaTime / timeConstant);

    m_smoothedMove     = glm::mix(m_smoothedMove, input.move, alpha);
    m_smoothedLook     = glm::mix(m_smoothedLook, input.look, alpha);
    m_smoothedAltitude = glm::mix(m_smoothedAltitude, input.altitude, alpha);

    filtered.move     = m_smoothedMove;
    filtered.look     = m_smoothedLook;
    filtered.altitude = m_smoothedAltitude;
  }
  else
  {
    m_smoothedMove     = input.move;
    m_smoothedLook     = input.look;
    m_smoothedAltitude = input.altitude;
  }

  // Mode changes. An edge-triggered pulse produced by the controllers;
  // consumed before dispatching to the per-mode update.
  //
  // One cycle rather than a pair of two-way toggles, and the same control on
  // both layers. Two toggles need two controls and neither layer has them to
  // spare: the keyboard has one mode key, and on the pad the face buttons
  // belong to jump and crouch. A two-way toggle on a single control would
  // strand the player in Fly <-> Aircraft with no way back to Walk.
  if(filtered.cycleMode)
  {
    switch(m_mode)
    {
      case PlayerMode::Walk:
        setMode(PlayerMode::Fly);
        break;
      case PlayerMode::Fly:
        setMode(PlayerMode::Aircraft);
        break;
      case PlayerMode::Aircraft:
        setMode(PlayerMode::Walk);
        break;
    }
  }

  // Trigger-driven speed change. The aircraft has its own multiplier, handled
  // in updateAircraftMode(); its detached free camera flies at the camera speed.
  const bool cameraSpeedTriggers = m_mode != PlayerMode::Aircraft || m_aircraft.getCameraMode() == AircraftCameraMode::DetachedFree;
  if(cameraSpeedTriggers && std::abs(filtered.speedChange) > 0.001)
  {
    // exp() keeps the factor positive: a fast trigger pull (speedChange <= -1)
    // must not collapse the speed to the floor.
    setCameraSpeed(m_camera->getSpeed() * std::exp(filtered.speedChange));
  }

  // Avoid stomping the camera while it is animating (preset transition)
  // or while the recorded path playback owns the matrix.
  //
  // Aircraft mode is the one mode whose update splits cleanly in two: the
  // physics / rotor-wash / searchlight-mount half never touches the camera,
  // only Aircraft::updateCamera does.  Keep the world half running so the
  // aircraft (and its searchlight, which the renderer reads off
  // getPosition()/getAimDirection()) is a live object in a recorded
  // fly-through instead of a frozen prop -- Fly and Walk have no such half,
  // their whole update *is* the camera, so they still bail out entirely.
  // Camera-mode cycling is suppressed too: DetachedFree/Orbit would move the
  // camera on the next frame the guard lifts, and the recording owns it.
  if(m_camera->isAnimated() || g_cameraPathPlugin->isPlaying() || m_recordingOwnsCamera)
  {
    if(m_mode == PlayerMode::Aircraft)
    {
      PlayerInput worldOnly          = filtered;
      worldOnly.toggleAircraftCamera = false;
      m_aircraft.setCameraControlEnabled(false);
      updateAircraftMode(worldOnly, deltaTime);
      m_aircraft.setCameraControlEnabled(true);
    }
    m_cameraWasExternallyDriven = true;
    return;
  }

  // A camera preset (or a recorded path) just finished placing the camera. In
  // Aircraft mode the chase camera would overwrite that pose on this very frame,
  // so move the aircraft to match the new view instead of losing it.
  if(m_cameraWasExternallyDriven)
  {
    m_cameraWasExternallyDriven = false;
    if(m_mode == PlayerMode::Aircraft)
      m_aircraft.anchorToCameraPose();
  }

  switch(m_mode)
  {
    case PlayerMode::Fly:
      // Keeps m_currentHeight current for the next Walk entry; Fly's terrain
      // floor is config.crouchHeight.
      animateCrouch(filtered.crouch, deltaTime);
      updateFlyMode(filtered, deltaTime);
      applyLook(filtered, deltaTime);
      break;

    case PlayerMode::Walk:
      // Pace. Consumed only here: Shift means ascend in Fly and throttle in
      // Aircraft, and walk mode is the one mode that ignores `altitude`.
      // A latch rather than a mirror of a held key -- see the binding site for
      // why Shift cannot be held for this.
      if(filtered.toggleRun)
        m_running = !m_running;
      animateCrouch(filtered.crouch, deltaTime);
      // A mantle owns the camera outright: no physics, no movement input.
      // Look is still live, so the player can look around while climbing.
      if(m_climbActive)
      {
        updateClimb(deltaTime);
        applyLook(filtered, deltaTime);
        break;
      }
      // Low obstacles are mantled on contact, no button. Stepping onto
      // something knee-to-waist high is not a decision anyone makes
      // consciously, so requiring a press for it reads as the world snagging
      // you. Gated on m_climbCandidateBlocking so only a move the collision
      // test actually REFUSED can trigger it -- the stationary look-probe sets
      // a candidate whenever the player faces a low rock, and auto-mantling off
      // that would climb scenery they were only looking at.
      m_climbCooldown = std::max(0.0, m_climbCooldown - deltaTime);
      if(m_groundMovementEnabled && m_isGrounded && m_climbCandidate && m_climbCandidateBlocking
         && m_climbCooldown <= 0.0 && m_climbCandidateRise <= config.climbAutoHeight)
      {
        startClimb();
        updateClimb(deltaTime);
        applyLook(filtered, deltaTime);
        break;
      }
      // Jump impulse: only consumed when grounded so spam-pressing
      // mid-air does not stack vertical speed.  With ground movement on, a
      // jump pressed while up against a taller ledge -- above climbAutoHeight,
      // below climbMaxHeight -- mantles it instead of hopping. Same button, and
      // which one you get is decided by whether there is anything in front of
      // you (applyGroundMovement sets the candidate).
      if(filtered.jump && m_isGrounded)
      {
        if(m_groundMovementEnabled && m_climbCandidate)
        {
          startClimb();
          updateClimb(deltaTime);
          applyLook(filtered, deltaTime);
          break;
        }
        m_verticalSpeed      = config.jumpSpeed;
        m_isGrounded         = false;
        m_audioEvents.jumped = true;
      }
      updateWalkMode(filtered, deltaTime);
      applyLook(filtered, deltaTime);
      break;

    case PlayerMode::Aircraft:
      updateAircraftMode(filtered, deltaTime);
      break;
  }
}

// Mode transition handler. Each branch resets only the state that the
// destination mode owns so re-entering an old mode (e.g. Aircraft ->
// Fly -> Aircraft) does not leave stale physics velocity behind.
void Player::setMode(PlayerMode mode)
{
  // ORDERING GUARD.  Config::applyPlayerSection runs from main() right after
  // the window is created; Player::init only runs once the terrain has been
  // generated (ForestElement::updateCamera), tens of seconds later.  Until
  // then m_camera is null and every branch below would dereference it, so a
  // `"player": {"mode": 1|2}` request from a JSON config is parked here and
  // replayed by init().
  if(!isInitialized())
  {
    m_pendingMode    = mode;
    m_hasPendingMode = true;
    return;
  }

  if(mode == m_mode)
    return;

  PlayerMode oldMode = m_mode;
  m_mode             = mode;

  // Leaving Aircraft mode: stop driving the rotor-wash emitter. Aircraft::update
  // (and therefore updateWindInteraction) only runs in Aircraft mode, so nothing
  // else re-zeroes the emitter, and the last frame's downwash strength would
  // stay in the WindDx12 emitter array with the dust and grass blowing in a circle
  // on the spot the aircraft was last hovering, mesh hidden or not.
  if(oldMode == PlayerMode::Aircraft)
  {
    m_aircraft.deactivateWindEmitters();
  }

  // Leaving Walk: retire the gait offset.  Fly and Aircraft read the camera
  // pose straight back, so a residual bob or step lag would be baked into
  // their starting position and never unwound.  The camera keeps whatever
  // pose it currently has -- at bob amplitudes of a few centimeters the
  // handover is invisible -- and the offset is simply forgotten.
  if(oldMode == PlayerMode::Walk)
  {
    m_gaitCameraOffset  = glm::dvec3(0.0);
    m_gaitStepLag       = 0.0;
    m_gaitBlend         = 0.0;
    m_gaitPhase         = 0.0;
    m_gaitFootfallPhase = 0.0;
    m_gaitFootfallCount = 0;
    m_gaitHasPrevGround = false;
    m_onSteepSlope      = false;
    // The head tilt only moved the look target; strip it so it is not baked
    // into the new mode's aim.
    if(m_landingTiltApplied != 0.0)
    {
      glm::dvec3 eye, center, up;
      m_camera->getLookat(eye, center, up);
      center.y -= m_landingTiltApplied;
      m_camera->setLookat(eye, center, up);
    }
    resetTransientWalkState();
  }

  switch(mode)
  {
    case PlayerMode::Fly:
      // Coming out of Aircraft the camera is left exactly where it is, so the
      // frame after the switch is drawn from the same eye as the frame before
      // it and only the thing being steered changes. Snapping to the aircraft
      // is not the smaller jump: the chase camera sits twelve meters behind
      // and above the model.
      //
      // updateIonDrive depends on this -- its fade-out is long enough that a
      // camera teleport mid-fade would be audible as a bang.
      if(oldMode == PlayerMode::Aircraft)
      {
        glm::dvec3 eye, center, up;
        m_camera->getLookat(eye, center, up);
        clampToTerrainExtents(eye, center);
        m_camera->setLookat(eye, center, up);
      }
      m_flyVelocity        = glm::dvec3(0.0);
      m_horizontalVelocity = glm::dvec2(0.0);
      break;

    case PlayerMode::Walk:
      // Same: keep the camera where it is and fall from there. m_isGrounded is
      // cleared below, so the player drops under walk-mode gravity and lands
      // where they were looking from -- rather than being teleported to the
      // aircraft's XZ, which may be a hundred meters off screen.
      if(oldMode == PlayerMode::Aircraft)
      {
        glm::dvec3 eye, center, up;
        m_camera->getLookat(eye, center, up);
        clampToTerrainExtents(eye, center);
        m_camera->setLookat(eye, center, up);
      }
      m_isGrounded         = false;
      m_verticalSpeed      = 0.0;
      m_horizontalVelocity = glm::dvec2(0.0);
      m_flyVelocity        = glm::dvec3(0.0);
      break;

    case PlayerMode::Aircraft:
      spawnAircraftAtCamera();
      m_aircraft.haltMotion();
      break;
  }

  // CameraManipulator carries its own Examine/Fly/Walk enum, which drives mouse
  // handling and the radio buttons in nvgui::CameraWidget. Player owns the mode,
  // so mirror into it from the one place that changes it, or the toolbar and the
  // Advanced panel end up disagreeing. Aircraft has no manipulator equivalent
  // and maps to Fly.
  m_camera->setMode(mode == PlayerMode::Walk ? nvutils::CameraManipulator::Modes::Walk : nvutils::CameraManipulator::Modes::Fly);
}

// Every detached camera mode keeps the camera where it is and looks at (or
// flies around) the aircraft, so spawning the aircraft *at* the eye would put
// the player inside their own aircraft on every aircraft -> fly -> aircraft
// round trip, since the camera mode survives the excursion.
// anchorToCameraPose inverts the chase camera instead, dropping the aircraft
// ahead of and below the eye, which is the pose the detached camera was
// framing before the excursion.
//
// Chase: hand the current camera pose to the aircraft so it spawns pointing
// where the player was looking.  The heading is set first: setPosition places
// the chase camera behind the craft along it, so the eye does not stay inside.
void Player::spawnAircraftAtCamera()
{
  if(m_aircraft.getCameraMode() != AircraftCameraMode::Chase)
  {
    m_aircraft.anchorToCameraPose();
    return;
  }

  glm::dvec3 viewDir = glm::normalize(m_camera->getCenter() - m_camera->getEye());
  // Inverse of Aircraft::getForward() = (-sin yaw, 0, -cos yaw).
  double yaw = glm::degrees(std::atan2(-viewDir.x, -viewDir.z));
  m_aircraft.setOrientation(yaw);
  m_aircraft.setPosition(m_camera->getEye());
}

void Player::animateCrouch(bool crouch, double dt)
{
  if(crouch)
    m_currentHeight = std::max(config.crouchHeight, m_currentHeight - dt * kCrouchHeightRate);
  else
    m_currentHeight = std::min(config.standHeight, m_currentHeight + dt * kCrouchHeightRate);
}

double Player::accelerationCap(double speed, double currentSpeed) const
{
  const double maxSpeed     = std::max(config.minCameraSpeed, speed);
  const double inertiaScale = std::clamp(1.0 - 0.05 * m_cameraInertia, 0.95, 1.0);
  const double accelCap     = config.maxAcceleration * (speed / maxSpeed) * inertiaScale;
  // Lets a mode whose top speed is ~0 still stop in ~1.5 s.
  const double minDecel = std::max(currentSpeed, speed) / 1.5;
  return std::clamp(std::max(accelCap, minDecel), 0.5, config.maxAcceleration);
}

template <typename Vec>
Vec Player::rateLimit(const Vec& current, const Vec& desired, double maxDelta)
{
  Vec          deltaVel = desired - current;
  const double deltaLen = glm::length(deltaVel);
  if(deltaLen > maxDelta && deltaLen > 0.0001)
    deltaVel = deltaVel * (maxDelta / deltaLen);
  return current + deltaVel;
}

// Synthesize a mouse delta from `input.look` and replay it through the
// CameraManipulator's LookAround path. Lets gamepad right-stick share
// the same orbit code as a real mouse drag (no parallel rotation
// implementation). The 200.0 multiplier is a per-second look speed
// tuned to match the keyboard/gamepad look feel.
void Player::applyLook(const PlayerInput& input, double dt)
{
  if(glm::length(input.look) < 0.001f)
    return;

  glm::dvec2 currentMouse = m_camera->getMousePosition();
  glm::dvec2 displacement(input.look.x * dt * 200.0, input.look.y * dt * 200.0);
  m_camera->setMousePosition(currentMouse);
  m_camera->motion(currentMouse + displacement, nvutils::CameraManipulator::Actions::LookAround);
}

void Player::clampToTerrainExtents(glm::dvec3& eye, glm::dvec3& center) const
{
  // Single choke point for every caller (fly, walk airborne, walk grounded and
  // the Aircraft -> Walk re-anchor), so the switch only has to be honored here.
  // Leaving eye untouched also means the callers' "did we hit the border?"
  // velocity-zeroing comparisons naturally do nothing.
  if(m_terrain == nullptr || !m_restrictToTerrainBounds)
    return;

  // Half a meter inside the border, so the height lookup still samples real
  // terrain rather than the outermost texel.
  const double margin = 0.5;
  const double halfX  = std::max(double(m_terrain->size.x) * 0.5 - margin, 0.0);
  const double halfZ  = std::max(double(m_terrain->size.y) * 0.5 - margin, 0.0);

  const glm::dvec3 clamped(std::clamp(eye.x, -halfX, halfX), eye.y, std::clamp(eye.z, -halfZ, halfZ));
  center += clamped - eye;
  eye = clamped;
}

// Free-camera (Fly) update. Builds a desired velocity from input,
// rate-limits the change by accelerationCap(), then advances eye/center and
// clamps below the terrain.
void Player::updateFlyMode(const PlayerInput& input, double dt)
{
  glm::dvec3 eye, center, up;
  m_camera->getLookat(eye, center, up);

  const double accelCap = accelerationCap(m_camera->getSpeed(), glm::length(m_flyVelocity));

  glm::dvec3 forward = center - eye;
  double     fwdLen  = glm::length(forward);
  if(fwdLen > 0.0001)
    forward /= fwdLen;
  else
    forward = glm::dvec3(0.0, 0.0, -1.0);

  // Looking straight along `up` leaves no right vector; strafing is then dropped.
  const glm::dvec3 rightRaw = glm::cross(forward, up);
  const double     rightLen = glm::length(rightRaw);
  glm::dvec3       right    = (rightLen > 1e-6) ? rightRaw / rightLen : glm::dvec3(0.0);
  glm::dvec3       upDir    = glm::normalize(up);

  glm::dvec3 desiredVel(0.0);
  if(glm::length(input.move) > 0.001f || std::abs(input.altitude) > 0.01f)
  {
    desiredVel = (forward * double(input.move.y) + right * double(input.move.x) + upDir * double(input.altitude))
                 * m_camera->getSpeed();
  }

  if(m_cameraInertia <= 0.0)
    m_flyVelocity = desiredVel;
  else
    m_flyVelocity = rateLimit(m_flyVelocity, desiredVel, accelCap * dt);

  glm::dvec3 move = m_flyVelocity * dt;
  eye += move;
  center += move;

  const glm::dvec3 preClampEye = eye;
  clampToTerrainExtents(eye, center);
  // Kill the velocity component that ran into the border, otherwise the camera
  // keeps accelerating into it and takes a moment to come back.
  if(eye.x != preClampEye.x)
    m_flyVelocity.x = 0.0;
  if(eye.z != preClampEye.z)
    m_flyVelocity.z = 0.0;

  // Same displaced-surface correction walk mode uses: without it a low fly-by
  // clips through every hump the tessellator raised above the heightmap.
  //
  // Raised to the water surface where there is standing water. The heightmap is
  // the lake BED -- deliberately, because walk mode wades through ponds and has
  // to stand on the bottom of them -- but the drawn terrain is clamped up to
  // the water plane, so a fly camera held at the bed sinks straight through the
  // surface it can see. Flying is not wading; the floor here is what you can
  // see, and that is the water.
  double terrainHeight =
      std::max(groundHeightAt(eye.x, eye.z), double(m_terrain->standingWaterSurfaceAt(float(eye.x), float(eye.z))));
  // The floor is the walk-mode crouch eye height: flying low then never
  // grazes the ground or the water surface. Off, the camera may go almost
  // down to the surface.
  double minHeight = terrainHeight + (m_preventBelowGround ? config.crouchHeight : 0.1);

  if(eye.y < minHeight)
  {
    center.y += minHeight - eye.y;
    eye.y = minHeight;
    if(m_flyVelocity.y < 0.0)
      m_flyVelocity.y = 0.0;
    m_camera->setLookat(eye, center, up);
  }
  else
  {
    m_camera->setLookat(eye, center, up);
  }
}

// Fold the GPU ground probe into a heightmap-relative bias.
//
// The probe reports the displaced surface height at the XZ the camera had when
// the frame was submitted, which is one frame stale and a step behind where the
// player is now. Subtracting the heightmap at that same XZ turns it into "how
// far the tessellated ground sits above the smooth one here", which is a
// slowly-varying field: carrying that forward to this frame's position is a far
// better approximation than carrying the absolute height forward would be.
//
// Clamped to the amplitude the tessellator can actually produce so a garbage
// readback -- an uninitialized buffer, a frame where the terrain build was
// skipped -- cannot launch the player into the air or bury them.
void Player::setGroundProbe(const glm::dvec2& probeXZ, double probeGroundY, bool valid)
{
  if(!valid || !m_terrain || !m_camera)
    return;

  // Reject a probe that does not belong to where we are. This covers a
  // readback left from an earlier pose (the field is never cleared) and camera
  // cuts, where last frame's probe describes a different hillside.
  // 8 m is far more than a frame of walking and far less than a teleport.
  const glm::dvec3 eye = m_camera->getEye();
  if(glm::length(glm::dvec2(eye.x, eye.z) - probeXZ) > 8.0)
    return;

  const double heightmapY = m_terrain->getFromAbsoluteCoordinates(float(probeXZ.x), float(probeXZ.y)).height;
  const double bias       = probeGroundY - heightmapY;

  // TERRAIN_DISP_BASE_SCALE is 1.4, i.e. +/-0.70 m, and the rock macro octave
  // can add a few meters more on cliffs. 4 m of headroom covers both without
  // being wide enough for a bad value to matter.
  constexpr double kMaxGroundProbeBias = 4.0;
  if(!std::isfinite(bias) || std::abs(bias) > kMaxGroundProbeBias)
    return;

  m_groundProbeBias = bias;
}

Player::GroundDebug Player::getGroundDebug() const
{
  GroundDebug d;
  if(!m_camera || !m_terrain)
    return d;

  const glm::dvec3 eye = m_camera->getEye();
  d.eyeY               = eye.y;
  d.heightmapY         = m_terrain->getFromAbsoluteCoordinates(float(eye.x), float(eye.z)).height;
  d.probeBias          = m_groundProbeBias;
  d.groundY            = d.heightmapY + d.probeBias;
  d.clearance          = d.eyeY - d.groundY;
  d.gaitOffsetY        = m_gaitCameraOffset.y;
  d.gaitStepLag        = m_gaitStepLag;
  d.gaitGroundSlope    = m_gaitGroundSlope;
  d.walkSpeed          = glm::length(m_horizontalVelocity);
  d.supportY           = supportHeightAt(eye.x, eye.z, /*conservative=*/false, eye.y - m_currentHeight);
  d.probeGridValid     = m_probeGridValid;
  d.climbCandidateRise = m_climbCandidate ? m_climbCandidateRise : 0.0;
  d.climbing           = m_climbActive;
  d.landingDip         = m_landingPhase * m_landingDipAmp;
  d.blockedRise        = m_blockedRise;
  d.blockedSlide       = m_blockedSlide;
  return d;
}

double Player::groundHeightAt(double x, double z) const
{
  return m_terrain->getFromAbsoluteCoordinates(float(x), float(z)).height + m_groundProbeBias;
}


// ============================================================================
// Ground movement: collision against solid geometry, and climbing.
//
// All of it rides on one idea: walk mode is already a heightfield walker. It
// asks the world a single question -- "how high can I stand at this XZ" -- and
// derives ground following, the step-up dead-band, the slope clamp and the
// steep-slope slide from the answer. So the probe does not return "collisions";
// it returns a better answer to that same question, one that includes props.
// Blocking then falls out as "the answer ahead is more than a step above the
// answer here", and climbing as "... but not by more than a chest".
// ============================================================================

// Far enough below anything real that a caller who forgets to test it gets "no
// support" rather than a plausible height.
static constexpr double kNoSupport = -1.0e30;

// Returned for a query that lands on geometry occupying the player's own body
// height. Huge and positive, so every "is this rise walkable / climbable" test
// against it fails and the cell is impassable rather than merely tall.
static constexpr double kBlockedSupport = 1.0e30;

// A grid cell that missed reads as PLAYER_PROBE_NO_HIT, and one whose ray began
// inside solid geometry reads as PLAYER_PROBE_BLOCKED. Both are compared
// against half their sentinel so float round-tripping through the readback
// cannot land on the wrong side of an exact equality test.
static bool probeCellBlocked(double h)
{
  return h > double(PLAYER_PROBE_BLOCKED) * 0.5;
}

static bool probeCellHit(double h)
{
  return h > double(PLAYER_PROBE_NO_HIT) * 0.5 && !probeCellBlocked(h);
}

void Player::setGroundProbeGrid(const glm::dvec2& centerXZ, double extent, const float* cells, uint32_t gridSize, bool valid)
{
  m_probeGridValid = false;

  if(!valid || cells == nullptr || gridSize == 0 || !m_groundMovementEnabled || !m_camera)
    return;

  // The readback region the grid lives in is deliberately never cleared after
  // creation -- it sits above the "everything reset after this" line so the
  // values survive a frame where the probe did not run. The price is that it
  // can hold a grid from an earlier pose. Everything below is that guard.
  //
  // It matters more here than for the scalar probe: supportHeightAt takes the
  // MAX of terrain and probe, so a garbage-high cell does not read as noise,
  // it reads as a ledge and launches the player onto it.
  if(!std::isfinite(extent) || extent <= 0.0 || extent > 100.0)
    return;
  if(!std::isfinite(centerXZ.x) || !std::isfinite(centerXZ.y))
    return;

  // A real grid is centered on where the camera was last frame. Garbage is not.
  const glm::dvec3 eye = m_camera->getEye();
  if(glm::length(glm::dvec2(eye.x, eye.z) - centerXZ) > extent)
    return;

  m_probeGrid.assign(cells, cells + size_t(gridSize) * size_t(gridSize));

  // Per-cell: anything not finite, and anything absurdly far from the terrain
  // under the player, is demoted to a miss so it falls back to the heightmap
  // rather than acting as support.
  const double terrainY = groundHeightAt(eye.x, eye.z);
  for(float& cell : m_probeGrid)
  {
    if(!std::isfinite(cell) || double(cell) > terrainY + 200.0 || double(cell) < terrainY - 200.0)
      cell = float(PLAYER_PROBE_NO_HIT);
  }

  m_probeGridSize   = gridSize;
  m_probeGridCenter = centerXZ;
  m_probeGridExtent = extent;
  m_probeGridValid  = true;
}

void Player::resetTransientWalkState()
{
  m_climbActive            = false;
  m_climbT                 = 0.0;
  m_climbCandidate         = false;
  m_climbCandidateBlocking = false;
  m_landingPhase           = 0.0;
  m_landingPhaseVel        = 0.0;
  m_landingTiltApplied     = 0.0;
}

void Player::setGroundMovementEnabled(bool enabled)
{
  if(m_groundMovementEnabled == enabled)
    return;

  m_groundMovementEnabled = enabled;

  // Drop anything that only means something while the feature is on. A mantle
  // left running would keep driving the camera with no way to finish, and a
  // stale climb candidate would fire on the next jump press.
  m_climbActive            = false;
  m_climbCandidate         = false;
  m_climbCandidateBlocking = false;
  m_trunkCacheValid        = false;
  if(!enabled)
  {
    m_probeGridValid = false;
    m_nearbyTrunks.clear();
  }
}

// World XZ to probe-grid cell-center coordinates; false when the grid is not live or the point is outside it.
bool Player::probeCellCoords(double x, double z, double& cx, double& cz) const
{
  if(!m_probeGridValid || m_probeGridSize == 0 || m_probeGridExtent <= 0.0)
    return false;

  const double gridN = double(m_probeGridSize);
  // Into cell-center space: cell i spans one pitch and its center sits at i.
  cx = ((x - m_probeGridCenter.x) / m_probeGridExtent + 0.5) * gridN - 0.5;
  cz = ((z - m_probeGridCenter.y) / m_probeGridExtent + 0.5) * gridN - 0.5;

  // Outside the footprint. Half a cell of tolerance at the border so the
  // outermost row stays usable instead of being a discontinuity.
  return !(cx < -0.5 || cz < -0.5 || cx > gridN - 0.5 || cz > gridN - 0.5);
}

// Conservative sampling uses the highest neighboring cell for obstacle checks.
// Support sampling blends neighbors within stepUpHeight of the nearest cell,
// preserving ledges without blending a vertical face into a walkable slope.
// Returns kNoSupport outside the grid or when all neighboring probes miss.
double Player::probeHeightAt(double x, double z, bool conservative) const
{
  double cx = 0.0;
  double cz = 0.0;
  if(!probeCellCoords(x, z, cx, cz))
    return kNoSupport;

  const int32_t i0 = int32_t(std::floor(cx));
  const int32_t j0 = int32_t(std::floor(cz));
  const double  fx = cx - double(i0);
  const double  fz = cz - double(j0);

  const int32_t maxIdx = int32_t(m_probeGridSize) - 1;
  double        h[4]{};
  double        w[4]{};
  for(int32_t k = 0; k < 4; ++k)
  {
    const int32_t i = std::clamp(i0 + (k & 1), 0, maxIdx);
    const int32_t j = std::clamp(j0 + (k >> 1), 0, maxIdx);
    h[k]            = double(m_probeGrid[size_t(j) * size_t(m_probeGridSize) + size_t(i)]);
    w[k]            = ((k & 1) ? fx : (1.0 - fx)) * ((k >> 1) ? fz : (1.0 - fz));
  }

  // BLOCKED beats everything for the conservative query. A cell whose ray began
  // inside solid geometry is occupied at body height, and no arithmetic on the
  // neighbors can soften that: something is there. Returning the sentinel
  // rather than a height means every rise test against it fails, which is the
  // intent -- the player cannot walk into it and cannot mantle it either.
  if(conservative)
  {
    for(int32_t k = 0; k < 4; ++k)
    {
      if(probeCellBlocked(h[k]))
        return kBlockedSupport;
    }
  }

  // A cell that missed contributes nothing either way: there is no surface
  // there to stand on or to be blocked by.
  bool   any  = false;
  double best = kNoSupport;
  for(int32_t k = 0; k < 4; ++k)
  {
    if(!probeCellHit(h[k]))
      continue;
    if(!any || h[k] > best)
      best = h[k];
    any = true;
  }
  if(!any)
    return kNoSupport;

  if(conservative)
    return best;

  // The nearest cell -- the one with the largest bilinear weight, i.e. the
  // surface actually under the query point. Not the lowest: on top of a boulder
  // near its rim the lowest cell is the ground beside it, and blending toward it
  // would sink the player into the rock.
  const int32_t nearest = (fx >= 0.5 ? 1 : 0) | (fz >= 0.5 ? 2 : 0);
  const double  href    = probeCellHit(h[nearest]) ? h[nearest] : best;

  double sum       = 0.0;
  double weightSum = 0.0;
  for(int32_t k = 0; k < 4; ++k)
  {
    if(!probeCellHit(h[k]))
      continue;
    if(std::abs(h[k] - href) > config.stepUpHeight)  // a different surface, not this one
      continue;
    sum += h[k] * w[k];
    weightSum += w[k];
  }
  // The reference cell is never dropped by its own test, so weightSum is zero
  // only if it happened to carry zero bilinear weight. Fall back to it rather
  // than divide by zero.
  return (weightSum > 1e-6) ? (sum / weightSum) : href;
}

bool Player::probeBlockedAt(double x, double z) const
{
  double cx = 0.0;
  double cz = 0.0;
  if(!probeCellCoords(x, z, cx, cz))
    return false;

  const int32_t maxIdx = int32_t(m_probeGridSize) - 1;
  const int32_t i      = std::clamp(int32_t(std::lround(cx)), 0, maxIdx);
  const int32_t j      = std::clamp(int32_t(std::lround(cz)), 0, maxIdx);
  return probeCellBlocked(double(m_probeGrid[size_t(j) * size_t(m_probeGridSize) + size_t(i)]));
}

double Player::supportHeightAt(double x, double z, bool conservative, double standableFromY) const
{
  const double terrain = groundHeightAt(x, z);
  if(!m_groundMovementEnabled)
    return terrain;

  const double probe = probeHeightAt(x, z, conservative);

  // Reachability guard for "what am I standing on" callers: the downward probe
  // reads an overhang's rock above the player, and nothing more than a climb
  // above the feet can be the standing surface, so the terrain is used instead.
  // Not applied to blocking tests, where that reading correctly stops the
  // player at the overhang's mouth (see player_probe.comp.hlsl).
  if(probe > standableFromY + config.climbMaxHeight)
    return terrain;

  // Terrain is the floor under everything: the probe can miss -- a cliff lip, a
  // cell that fell in a crack -- and must never be able to drop the player
  // through the ground when it does.
  return (probe > terrain) ? probe : terrain;
}

double Player::walkSpeed() const
{
  if(!m_groundMovementEnabled)
    return m_camera->getSpeed();
  return m_running ? config.runSpeed : config.walkPaceSpeed;
}

// Move, refusing anything that is not walkable, and slide along what refused.
//
// The slide is along the OBSTACLE's face, not along the world axes. The support
// field is a heightfield, so the face's outward direction is just the gradient
// of that field at the point that refused the move: uphill points into the
// obstacle. Removing the uphill component of the velocity leaves the tangential
// part, which is the slide.
//
// That falls out with the right behavior at both ends without special-casing
// either: hit a wall head-on and the velocity is entirely uphill, so all of it
// is removed and the player stops; graze it and only a sliver is uphill, so
// almost all the speed survives and they slip along the face. An axis-separated
// test cannot do this -- it slides along X or Z regardless of which way the
// obstacle actually faces, so a wall at 45 degrees to the world grid either
// stops you dead or shoots you sideways.
//
// Same shape as the steep-slope projection in updateWalkMode, deliberately: a
// prop too tall to step onto and terrain too steep to climb are the same
// problem, and the player should not be able to feel which one they are on.
void Player::applyGroundMovement(glm::dvec3& eye, const glm::dvec2& velocity, double dt)
{
  const glm::dvec2 step(velocity.x * dt, velocity.y * dt);

  // The reference height is last frame's settled footing (eye.y is the physics
  // pose here), not a re-sample: the blended and conservative samplers disagree
  // at a boulder's lip by design, and a re-sampled reference would read every
  // direction as a meter of rise.
  double here = eye.y - m_currentHeight;

  m_climbCandidate         = false;
  m_climbCandidateBlocking = false;

  // Recovery: a surface underfoot more than a step above the feet means the
  // player is inside something (mantle landing, teleport, mode switch, a prop
  // scattered onto them), so lift them onto it. Blended, not conservative, so
  // standing near a boulder does not launch them; no reachability guard,
  // because the question is "is there solid geometry over my feet".
  const double underfoot = supportHeightAt(eye.x, eye.z, /*conservative=*/false);

  // Standing in something climbable: step up onto it.
  if(underfoot - here > config.stepUpHeight && underfoot - here <= config.climbMaxHeight)
  {
    eye.y = underfoot + m_currentHeight;
    here  = underfoot;
  }
  // Inside solid geometry, where every direction reads as wall: let movement
  // through unchecked so the player can walk out. Only the occupied cell is
  // tested, so pressing against a face from outside still blocks normally.
  else if(probeBlockedAt(eye.x, eye.z))
  {
    eye.x += step.x;
    eye.z += step.y;
    m_blockedRise  = 0.0;
    m_blockedSlide = false;
    return;
  }

  const double stepLen = glm::length(step);
  if(stepLen < 1e-9)
    return;

  // Sample the player's leading edge (playerRadius along the travel direction)
  // with the nearest cell. A centered footprint would reach the rock in every
  // direction at once and trap a player standing next to it; the directional
  // offset lets stepping away always succeed.
  auto wallHeightAt = [&](double x, double z) {
    // A cell whose ray began inside geometry is a wall at body height; the
    // blended sampler deliberately ignores those, so ask separately.
    if(probeBlockedAt(x, z))
      return kBlockedSupport;
    return supportHeightAt(x, z, /*conservative=*/false);
  };

  auto riseAlong = [&](const glm::dvec2& delta) {
    const double     len = glm::length(delta);
    const glm::dvec2 dir = (len > 1e-9) ? (delta / len) : glm::dvec2(0.0);
    return wallHeightAt(eye.x + delta.x + dir.x * config.playerRadius, eye.z + delta.y + dir.y * config.playerRadius) - here;
  };

  auto walkable = [&](const glm::dvec2& delta) { return riseAlong(delta) <= config.stepUpHeight; };

  m_blockedRise  = 0.0;
  m_blockedSlide = false;

  if(walkable(step))
  {
    eye.x += step.x;
    eye.z += step.y;
    return;
  }

  // Blocked. Offer it as a mantle before trying to get around it.
  const double riseFull = riseAlong(step);
  m_blockedRise         = riseFull;
  noteClimbCandidate(eye, step / stepLen, here, riseFull, /*fromBlockedMove=*/true);

  // Face direction, from the wall-height gradient one cell either side of the
  // point that refused us. One cell is the smallest baseline that means
  // anything -- the field has no detail below its own pitch, and a shorter
  // baseline just amplifies quantization into a jittery normal.
  //
  // Sampled about the offset point, and WITHOUT the directional offset of its
  // own: this is measuring the shape of the obstacle, not probing a move, so it
  // wants a plain reading either side.
  const double     cell    = (m_probeGridSize > 0) ? (m_probeGridExtent / double(m_probeGridSize)) : 0.25;
  const glm::dvec2 dirUnit = step / stepLen;
  const double     bx      = eye.x + step.x + dirUnit.x * config.playerRadius;
  const double     bz      = eye.z + step.y + dirUnit.y * config.playerRadius;
  glm::dvec2       uphill(wallHeightAt(bx + cell, bz) - wallHeightAt(bx - cell, bz),
                          wallHeightAt(bx, bz + cell) - wallHeightAt(bx, bz - cell));

  const double uphillLen = glm::length(uphill);
  if(uphillLen > 1e-9)
  {
    uphill /= uphillLen;
    const double into = glm::dot(step, uphill);
    if(into > 0.0)
    {
      const glm::dvec2 slid = step - uphill * into;
      if(glm::length(slid) > 1e-9 && walkable(slid))
      {
        eye.x += slid.x;
        eye.z += slid.y;
        // Drop the same component from the stored velocity, or the acceleration
        // limiter keeps rebuilding momentum into the face and spends it the
        // moment the player turns away. Exactly the reasoning in updateWalkMode.
        const double storedInto = glm::dot(m_horizontalVelocity, uphill);
        if(storedInto > 0.0)
          m_horizontalVelocity -= uphill * storedInto;
        return;
      }
    }
  }

  m_blockedSlide = true;

  // The projected slide was refused too -- an inside corner, or a face whose
  // gradient is unreadable because the obstacle fills every sample. Fall back to
  // the axis-separated test, which still recovers a slide along a world-aligned
  // face, and stop on whichever axis stays blocked.
  if(walkable(glm::dvec2(step.x, 0.0)))
    eye.x += step.x;
  else
    m_horizontalVelocity.x = 0.0;

  if(walkable(glm::dvec2(0.0, step.y)))
    eye.z += step.y;
  else
    m_horizontalVelocity.y = 0.0;
}


// ============================================================================
// Trunk collision.
//
// Trunks cannot come from the probe heightfield: the probe casts DOWNWARD, so
// over a tree it commits on the canopy five meters up, never on the trunk. A
// downward heightfield can only ever see the top of a thing, and the part of a
// tree you walk into is its side.
//
// So trunks are done on the CPU instead, as vertical cylinders. Everything
// needed is already host-side -- Forest::plants holds every instance, Group
// holds the AABB its instances are packed against, and getPlantHashScale is the
// host counterpart of the GPU's per-instance scale -- so this needs no
// dispatch, no readback and no frame of latency: a trunk is solid on the frame
// you reach it rather than the frame after.
//
// Only trunks, deliberately. Leaves, fronds and twigs are not obstacles, and
// the radius floor below is what keeps a sapling from reading as a bollard.
// ============================================================================

// Trunk radius per unique plant, in model space, taken from the geometry of the
// level-0 branch element -- the trunk proper. Built once on first use rather
// than at load: a scene the player never walks in should not pay for it.
void Player::buildTrunkRadii()
{
  if(m_trunkRadiiBuilt || m_forest == nullptr)
    return;
  m_trunkRadiiBuilt = true;

  m_trunkRadiusPerUniquePlant.assign(m_forest->uniquePlants.size(), 0.0f);

  for(const forestgen::PlantElement& element : m_forest->elements)
  {
    // eBranch at branchLevel 0 is the trunk; every other element is a higher
    // branch or a leaf twig, and neither is something to walk into.
    if(element.type != forestgen::eBranch || element.branchLevel != 0)
      continue;
    if(element.uniquePlantIndex >= m_trunkRadiusPerUniquePlant.size())
      continue;

    const uint32_t geometryIndex = element.geometryIndex[0];
    if(geometryIndex >= m_forest->geometries.size())
      continue;

    const forestgen::PlantElementGeometry& geometry = m_forest->geometries[geometryIndex];

    // The trunk's own thickness, from the NARROWER of the two horizontal axes.
    //
    // Taking the wider one (or the max of the two) does not measure thickness
    // at all on any trunk that leans or curves: the bounding box then spans the
    // whole horizontal travel of the trunk over its height, which on a leaning
    // tree is several times its actual girth. The result is a collision
    // cylinder far wider than the tree, and a standoff the player reads as an
    // invisible wall around it.
    //
    // The narrow axis is barely affected by lean -- a trunk leaning along X
    // leaves the Z extent close to the true diameter -- so it is the better
    // estimator of the two, not merely the smaller one.
    const float radius = 0.5f * std::min(geometry.aabbMax.x - geometry.aabbMin.x, geometry.aabbMax.z - geometry.aabbMin.z);

    float& stored = m_trunkRadiusPerUniquePlant[element.uniquePlantIndex];
    stored        = std::max(stored, radius);
  }
}

// Collect the trunks close enough to matter into a flat list.
//
// Refreshed only when the player has left the slack radius, so the group scan
// happens a few times a second at walking pace rather than every frame. The
// search radius exceeds the slack by enough that a trunk cannot enter collision
// range between two refreshes.
void Player::refreshNearbyTrunks(const glm::dvec2& centerXZ)
{
  if(m_forest == nullptr)
    return;

  buildTrunkRadii();

  if(m_trunkCacheValid && glm::length(centerXZ - m_trunkCacheCenter) < config.trunkCacheSlack)
    return;

  m_trunkCacheCenter = centerXZ;
  m_trunkCacheValid  = true;
  m_nearbyTrunks.clear();

  const double searchRadius = config.trunkSearchRadius;
  const double searchSq     = searchRadius * searchRadius;

  for(const forestgen::Group& group : m_forest->groups)
  {
    // Group::plants is transient and rebuilt at runtime; an empty one means the
    // layout has not been populated, not that the group is empty, so there is
    // nothing to scan either way.
    if(group.plants.empty())
      continue;

    // Cheap reject on the group's own AABB before touching its instances.
    if(double(group.aabbMin.x) - searchRadius > centerXZ.x || double(group.aabbMax.x) + searchRadius < centerXZ.x
       || double(group.aabbMin.z) - searchRadius > centerXZ.y || double(group.aabbMax.z) + searchRadius < centerXZ.y)
      continue;

    for(uint32_t plantIndex : group.plants)
    {
      if(plantIndex >= m_forest->plants.size())
        continue;
      const forestgen::PlantInstance& plant = m_forest->plants[plantIndex];
      if(plant.uniquePlantIndex >= m_trunkRadiusPerUniquePlant.size())
        continue;

      const glm::vec2  xz = forestgen::getPlantWorldPositionXZ(plant, group);
      const glm::dvec2 trunkXZ(xz.x, xz.y);
      if(glm::dot(trunkXZ - centerXZ, trunkXZ - centerXZ) > searchSq)
        continue;

      const double radius = double(m_trunkRadiusPerUniquePlant[plant.uniquePlantIndex])
                            * double(forestgen::getPlantHashScale(plantIndex)) * config.trunkRadiusScale;
      // Saplings and shrubs have a trunk in the data but not in any sense the
      // player should feel. Below the floor they are scenery.
      if(radius < config.trunkMinRadius)
        continue;

      m_nearbyTrunks.push_back(glm::dvec3(trunkXZ.x, trunkXZ.y, radius));
    }
  }
}

// Push the player out of any trunk they have ended up inside.
//
// Radial push-out rather than a refuse-the-move test, because for a cylinder it
// gives the slide for free and gives it exactly right: walk at a tree head-on
// and the push is straight back along your motion, so you stop; clip its edge
// and the push is mostly sideways, so you skid around it and keep almost all
// your speed. There is no separate case for "glancing" -- it is the same
// equation, and the angle decides the outcome.
//
// Two passes so a player wedged between two trunks is resolved against both
// instead of being shuffled back into the first by the second.
void Player::resolveTrunkCollision(glm::dvec3& eye)
{
  if(m_nearbyTrunks.empty())
    return;

  glm::dvec2 pos(eye.x, eye.z);

  for(int32_t pass = 0; pass < 2; ++pass)
  {
    bool moved = false;
    for(const glm::dvec3& trunk : m_nearbyTrunks)
    {
      const glm::dvec2 center(trunk.x, trunk.y);
      const double     minDistance = trunk.z + config.playerRadius;

      glm::dvec2   delta    = pos - center;
      const double distance = glm::length(delta);
      if(distance >= minDistance)
        continue;

      // Dead center: no radial direction to push along, so pick one rather than
      // normalizing a zero vector. Only reachable by spawning inside a trunk.
      glm::dvec2 normal = (distance > 1e-6) ? (delta / distance) : glm::dvec2(1.0, 0.0);

      pos   = center + normal * minDistance;
      moved = true;

      // Kill the velocity heading into the trunk, or the acceleration limiter
      // rebuilds it every frame and the player buzzes against the bark. Same
      // reasoning as the slope and heightfield cases.
      const double into = glm::dot(m_horizontalVelocity, -normal);
      if(into > 0.0)
        m_horizontalVelocity += normal * into;
    }
    if(!moved)
      break;
  }

  eye.x = pos.x;
  eye.z = pos.y;
}

void Player::noteClimbCandidate(const glm::dvec3& eye, const glm::dvec2& direction, double footY, double blockedRise, bool fromBlockedMove)
{
  // Only things between a step and a chest are mantle-able: below is walked up
  // without asking, above is a wall.
  if(blockedRise <= config.stepUpHeight || blockedRise > config.climbMaxHeight)
    return;

  const glm::dvec2 landing(eye.x + direction.x * config.climbReach, eye.z + direction.y * config.climbReach);
  // CONSERVATIVE, i.e. the highest surface near the landing point.
  //
  // The blended sampler is wrong here even though this is where the player ends
  // up standing, and getting that backwards leaves the player stuck on the
  // boulder they just climbed. Blended resolves to the nearest cell's
  // surface, so a landing sampled just past the lip of a rock comes back as the
  // GROUND -- and the mantle then deposits the player at ground level inside
  // the rock's own footprint. From there the conservative test used for
  // movement sees a meter of rise in every direction, and they cannot walk out
  // of it in any direction at all.
  //
  // A mantle has to finish ON TOP of what it climbed. That is the max, always.
  const double landingY = supportHeightAt(landing.x, landing.y, /*conservative=*/true);
  const double rise     = landingY - footY;

  // The landing may legitimately be lower than the thing in the way -- that is
  // vaulting a wall rather than mantling a block -- but it may not be higher
  // than a mantle reaches.
  if(rise > config.climbMaxHeight)
    return;

  m_climbCandidate         = true;
  m_climbCandidateBlocking = fromBlockedMove;
  m_climbCandidateRise     = blockedRise;
  m_climbCandidateEnd      = glm::dvec3(landing.x, landingY + m_currentHeight, landing.y);
}

// Kick the landing spring.
//
// The spring is critically damped, so it compresses and returns without
// oscillating -- knees absorbing a landing, not a bobblehead. Started with a
// velocity rather than a displacement, which is what makes the compression
// happen over a few frames instead of snapping down on the impact frame.
//
// For a critically damped system released from rest with velocity v0, the peak
// displacement is exactly |v0| / (omega * e). Inverting that gives the kick
// needed for a chosen peak, so the amplitudes below are true peak meters rather
// than numbers that had to be dialed in by eye.
void Player::triggerLandingImpact(double fallHeight)
{
  if(fallHeight <= config.landingMinDrop)
    return;

  const double drop = fallHeight - config.landingMinDrop;

  m_landingDipAmp = std::min(config.landingDipMax, config.landingDipPerMeter * drop);

  // Ramp head tilt smoothly from zero at landingTiltDrop.
  const double tiltRamp =
      std::clamp((fallHeight - config.landingTiltDrop) / std::max(0.01, config.landingTiltRampDrop), 0.0, 1.0);
  // Stored in radians: every consumer wants trigonometry on it.
  m_landingTiltAmp = glm::radians(config.landingTiltMaxDegrees) * tiltRamp;

  const double omega = 1.0 / std::max(1e-3, config.landingRecoverTime);
  const double kick  = omega * glm::e<double>();

  // Take the harder of the in-flight landing and whatever is already running,
  // so a second landing mid-recovery cannot cancel the first.
  m_landingPhaseVel = std::min(m_landingPhaseVel, -kick);
}

void Player::startClimb()
{
  glm::dvec3 eye, center, up;
  m_camera->getLookat(eye, center, up);
  // Strip the gait offset: the mantle drives the physics pose, and the gait is
  // zeroed for its duration rather than fought with.
  eye -= m_gaitCameraOffset;

  m_climbActive = true;
  m_climbT      = 0.0;
  m_climbRise   = std::max(0.0, m_climbCandidateEnd.y - eye.y);
  // Announced only once the rise is known, and only if it is worth hearing:
  // auto-mantling triggers on every knee-high rock, and grunting at each one
  // makes the player sound perpetually out of breath.
  m_audioEvents.climbed = (m_climbRise >= kMinClimbRiseForEffort);
  m_climbDuration       = std::max(0.05, config.climbBaseTime + config.climbTimePerMeter * m_climbRise);
  m_climbStart          = eye;
  m_climbEnd            = m_climbCandidateEnd;

  // Right vector for the sway, taken once at the start so that looking around
  // mid-mantle does not swing the body sideways.
  glm::dvec3   forward(center.x - eye.x, 0.0, center.z - eye.z);
  const double forwardLen = glm::length(forward);
  m_climbRight = (forwardLen > 1e-3) ? glm::normalize(glm::cross(forward / forwardLen, glm::dvec3(0.0, 1.0, 0.0))) :
                                       glm::dvec3(1.0, 0.0, 0.0);

  m_climbCandidate         = false;
  m_climbCandidateBlocking = false;
  m_horizontalVelocity     = glm::dvec2(0.0);
  m_verticalSpeed          = 0.0;
  m_isGrounded             = false;
}

// Drive the scripted mantle.
//
// The shape is what sells it, and it is three terms:
//
//   * a load-up dip in the first fifth, so the push starts from a crouch rather
//     than from nowhere;
//   * a vertical rise that OVERSHOOTS the ledge and settles back, which is what
//     hauling on your arms actually does, and which is the single biggest
//     difference between this and an elevator;
//   * a horizontal pull that starts late, so the eye goes up the face first and
//     only then over the lip. Vertical-then-horizontal is the ordering; run
//     them together and it reads as a ramp.
//
// The look direction is carried through untouched -- the player keeps aiming
// wherever they were aiming, which is what stops a scripted move from feeling
// like a cutscene.
void Player::updateClimb(double dt)
{
  glm::dvec3 eye, center, up;
  m_camera->getLookat(eye, center, up);
  const glm::dvec3 lookOffset = center - eye;

  m_climbT += (m_climbDuration > 0.0) ? (dt / m_climbDuration) : 1.0;
  const double t = std::clamp(m_climbT, 0.0, 1.0);

  // easeOutBack on the vertical: rises past 1 and settles back to it.
  // climbOvershoot is the fraction of the rise it overshoots by, and c1 is the
  // standard parameterization of that (1.70158 gives the classic ~10%).
  const double vRaw = std::clamp(t / 0.72, 0.0, 1.0);
  const double c1   = config.climbOvershoot * (1.70158 / 0.10);
  const double c3   = c1 + 1.0;
  const double vT   = 1.0 + c3 * std::pow(vRaw - 1.0, 3.0) + c1 * std::pow(vRaw - 1.0, 2.0);

  // Horizontal: smoothstep over [0.28, 1].
  const double hRaw = std::clamp((t - 0.28) / 0.72, 0.0, 1.0);
  const double hT   = hRaw * hRaw * (3.0 - 2.0 * hRaw);

  // Load-up dip: a half sine over the first 22%, flat zero after.
  const double dipPhase = std::clamp(t / 0.22, 0.0, 1.0);
  const double dip      = -config.climbCrouchDip * std::sin(glm::pi<double>() * dipPhase);

  // One weight shift across the whole move.
  const double sway = config.climbSway * std::sin(glm::pi<double>() * t);

  glm::dvec3 pose;
  pose.x = glm::mix(m_climbStart.x, m_climbEnd.x, hT) + m_climbRight.x * sway;
  pose.z = glm::mix(m_climbStart.z, m_climbEnd.z, hT) + m_climbRight.z * sway;
  pose.y = glm::mix(m_climbStart.y, m_climbEnd.y, vT) + dip;

  // The gait owns no part of the camera during a mantle.
  m_gaitCameraOffset = glm::dvec3(0.0);
  m_gaitStepLag      = 0.0;
  m_gaitBlend        = 0.0;

  m_camera->setLookat(pose, pose + lookOffset, glm::dvec3(0.0, 1.0, 0.0));

  if(m_climbT >= 1.0)
  {
    m_climbActive        = false;
    m_climbCooldown      = config.climbAutoCooldown;
    m_isGrounded         = true;
    m_verticalSpeed      = 0.0;
    m_horizontalVelocity = glm::dvec2(0.0);
    // Re-seed the gait's ground reference at the new footing, or the first
    // frame back on the physics path reads the whole climb as one enormous
    // step and slams the step-lag into its clamp.
    m_gaitPrevGroundY   = pose.y;
    m_gaitHasPrevGround = true;
  }
}


// Walk gait: ground-height damping plus a stride bob, both applied as a
// cosmetic offset on top of the physics pose rather than as a change to it.
//
// The damping is the important half.  Walk mode plants the eye at
// `terrainHeight + m_currentHeight` every frame, so a 20 cm root or curb
// moves the camera 20 cm in one frame -- a hard vertical snap.  Here the
// camera keeps a lag behind the ground that decays exponentially, so the same
// step is absorbed over ~gaitStepDamping seconds.  The lag is clamped to
// gaitMaxStepLag so a cliff edge drags the camera along instead of leaving it
// hanging in the air, and it is dropped entirely when airborne: a jump or a
// fall is a real vertical move and should not be smoothed.
//
// The bob is driven by distance traveled, not by time, so it stays in step
// with the player at any speed and stops dead when they do.  Vertical travel
// is two footfalls per stride (cos of twice the phase); lateral sway is one
// per stride, which is what gives it a gait rather than a bounce.
glm::dvec3 Player::updateWalkGait(double groundEyeY, const glm::dvec2& horizontalVelocity, bool grounded, double dt)
{
  if(dt <= 0.0)
    return m_gaitCameraOffset;

  // --- Ground-height damping -------------------------------------------
  if(!m_gaitHasPrevGround)
  {
    m_gaitPrevGroundY   = groundEyeY;
    m_gaitHasPrevGround = true;
  }

  const double groundDelta = groundEyeY - m_gaitPrevGroundY;

  if(grounded)
  {
    // Absorb the ground movement a slope does not explain into the lag
    // (positive = the ground just rose), then decay it. Fed the raw delta, the
    // leaky integrator would sag the eye for a whole climb. The grade is
    // tracked per meter traveled, not per second, so its prediction drops to
    // zero the instant the player stops and does not depend on speed.
    const double traveled = glm::length(horizontalVelocity) * dt;
    if(traveled > 1e-3)
    {
      // Slope is clamped well past anything walkable (4.0 is ~76 degrees) so a
      // single frame where the physics teleported -- a bounds clamp, a mode
      // switch -- cannot poison the estimate.
      const double slope = std::clamp(groundDelta / traveled, -4.0, 4.0);
      // Smoothed over distance for the same reason it is measured over
      // distance. gaitSlopeTrendDistance is a couple of strides: long enough
      // that a single-frame step passes through almost untouched and still
      // gets its damping, short enough to have caught up early in a climb.
      const double slopeAlpha = 1.0 - std::exp(-traveled / std::max(1e-4, config.gaitSlopeTrendDistance));
      m_gaitGroundSlope += (slope - m_gaitGroundSlope) * slopeAlpha;
    }

    m_gaitStepLag -= groundDelta - m_gaitGroundSlope * traveled;
    m_gaitStepLag *= std::exp(-dt / std::max(1e-4, config.gaitStepDamping));
    m_gaitStepLag = std::clamp(m_gaitStepLag, -config.gaitMaxStepLag, config.gaitMaxStepLag);
  }
  else
  {
    // Airborne: the physics owns the vertical axis outright.
    m_gaitGroundSlope = 0.0;
    m_gaitStepLag *= std::exp(-dt / std::max(1e-4, config.gaitStepDamping));
  }
  m_gaitPrevGroundY = groundEyeY;

  // --- Stride bob -------------------------------------------------------
  const double speed      = glm::length(horizontalVelocity);
  const double speedRatio = std::clamp(speed / std::max(0.001, config.gaitFullSpeed), 0.0, 1.0);

  // Blend towards "walking" only while actually moving on the ground, and
  // ease back out otherwise so stopping settles the camera instead of
  // freezing it mid-bob.
  const double blendTarget = (grounded && speed > 0.05) ? speedRatio : 0.0;
  const double blendAlpha  = 1.0 - std::exp(-dt / std::max(1e-4, config.gaitBlendTime));
  m_gaitBlend += (blendTarget - m_gaitBlend) * blendAlpha;

  // Stretch the stride once the cadence ceiling is reached, so the cycle rate
  // saturates instead of tracking a camera speed that has nothing to do with
  // walking.
  if(grounded && config.gaitStrideLength > 0.001)
  {
    const double minStride = (config.gaitMaxCadence > 0.001) ? speed / config.gaitMaxCadence : config.gaitStrideLength;
    const double stride    = std::max(config.gaitStrideLength, minStride);
    const double advance   = (speed * dt / stride) * 2.0 * glm::pi<double>();
    m_gaitPhase += advance;
    m_gaitFootfallPhase += advance;
  }

  if(m_gaitPhase > 2.0 * glm::pi<double>())
    m_gaitPhase = std::fmod(m_gaitPhase, 2.0 * glm::pi<double>());

  // Footfalls. The bob below reaches its minimum -- the eye at its lowest,
  // which is the moment the weight lands -- wherever cos(2*phase) == -1, i.e.
  // at phase = pi/2 + k*pi. So the footfall index is just how many multiples
  // of pi the unwrapped phase has passed since the first half-stride, and a
  // change in that index is a foot hitting the ground.
  //
  // Deriving the event from the same phase that drives the visible bob is the
  // whole point: a separate timer would drift against the camera, and the ear
  // is unforgiving about a step you can see landing a frame before you hear
  // it.
  {
    const double   halfPi = 0.5 * glm::pi<double>();
    const uint32_t count =
        (m_gaitFootfallPhase >= halfPi) ? uint32_t(std::floor((m_gaitFootfallPhase - halfPi) / glm::pi<double>())) + 1u : 0u;
    if(count > m_gaitFootfallCount)
    {
      m_audioEvents.footfalls         = count - m_gaitFootfallCount;
      m_audioEvents.footfallIntensity = float(std::clamp(m_gaitBlend, 0.0, 1.0));
      m_gaitFootfallCount             = count;
    }
    // The accumulator is unbounded by construction; fold it (and the index
    // with it) once it is large enough that double precision on the fraction
    // starts to matter. 1e6 radians is ~160k strides, so this is insurance
    // rather than something that happens in a session.
    if(m_gaitFootfallPhase > 1.0e6)
    {
      m_gaitFootfallPhase -= double(m_gaitFootfallCount) * glm::pi<double>();
      m_gaitFootfallCount = 0;
    }
  }

  // A level rather than an event: whether the player is moving fast enough on
  // the ground to disturb whatever they are walking through. Player has no
  // idea what that is -- the caller pairs this with the terrain type under
  // the feet before deciding it means vegetation.
  m_audioEvents.brushingVegetation = grounded && speed > (config.walkPaceSpeed * 0.5);

  // --- Landing impact ---------------------------------------------------
  // Critically damped: x'' = -w^2 x - 2w x'. Integrated semi-implicitly
  // (velocity first, then position) because plain explicit Euler injects energy
  // and would let a "damped" spring ring. Sub-stepped so w*h stays well below
  // the scheme's stability limit (~0.83) at low frame rates.
  {
    const double omega    = 1.0 / std::max(1e-3, config.landingRecoverTime);
    const int    subSteps = std::max(1, int(std::ceil(omega * dt / 0.25)));
    const double h        = dt / subSteps;
    for(int s = 0; s < subSteps; ++s)
    {
      const double accel = -omega * omega * m_landingPhase - 2.0 * omega * m_landingPhaseVel;
      m_landingPhaseVel += accel * h;
      m_landingPhase += m_landingPhaseVel * h;
    }

    // Park it once it is visually done, so the amplitudes can be cleared and a
    // stale tilt cannot linger on the look target.
    if(std::abs(m_landingPhase) < 1e-4 && std::abs(m_landingPhaseVel) < 1e-3)
    {
      m_landingPhase    = 0.0;
      m_landingPhaseVel = 0.0;
    }
  }

  // Two footfalls per stride on the vertical axis, one sway per stride.
  // The vertical term is offset so a settled camera sits at zero rather than
  // at the bottom of a dip.
  const double bob  = -0.5 * config.gaitBobHeight * (1.0 - std::cos(2.0 * m_gaitPhase)) * m_gaitBlend;
  const double sway = config.gaitSwayWidth * std::sin(m_gaitPhase) * m_gaitBlend;

  // Sway rides the camera's right vector so it stays lateral as the player
  // turns.  Derived from the look direction rather than from the camera's
  // stored up, which walk mode pins to world up.
  glm::dvec3 eye, center, up;
  m_camera->getLookat(eye, center, up);
  glm::dvec3   forward(center.x - eye.x, 0.0, center.z - eye.z);
  glm::dvec3   right(0.0);
  const double forwardLen = glm::length(forward);
  if(forwardLen > 0.001)
    right = glm::normalize(glm::cross(forward / forwardLen, glm::dvec3(0.0, 1.0, 0.0)));

  // The knee bend is a pure vertical translation of the whole camera, so it
  // rides the gait offset: both ends move together and the look direction is
  // untouched.
  const double landingDip = m_landingPhase * m_landingDipAmp;

  // The hip fold pivots at the hip, so the eye swings on an arc of radius r
  // (eye-to-hip): forward = r * sin(lean), down = r * (1 - cos(lean)). Both are
  // camera translations riding the gait offset; the pitch is applied to the
  // look target in updateWalkMode.
  const double lean       = -m_landingPhase * m_landingTiltAmp;  // radians, positive = folding forward
  double       arcForward = 0.0;
  double       arcDown    = 0.0;
  if(std::abs(lean) > 1e-6)
  {
    const double pivotDistance = std::max(0.0, config.landingHipPivotFraction * config.standHeight);
    arcForward                 = pivotDistance * std::sin(lean);
    arcDown                    = -pivotDistance * (1.0 - std::cos(lean));
  }

  const glm::dvec3 forwardUnit = (forwardLen > 0.001) ? (forward / forwardLen) : glm::dvec3(0.0);

  m_gaitCameraOffset = glm::dvec3(right.x * sway + forwardUnit.x * arcForward, m_gaitStepLag + bob + landingDip + arcDown,
                                  right.z * sway + forwardUnit.z * arcForward);
  return m_gaitCameraOffset;
}

// Walk update — feet-on-terrain physics. Two branches:
//   inAir : projectile motion under gravity, carries horizontal
//           momentum, lands when eye drops to groundLevel.
//   onGround : input drives horizontal velocity, slope clamps movement
//              and forces a downhill slide above maxClimbAngle.
// `m_currentHeight` is the eye-above-feet offset (stand or crouch); it
// is animated in the caller.
void Player::updateWalkMode(const PlayerInput& input, double dt)
{
  glm::dvec3 eye, center, up;
  m_camera->getLookat(eye, center, up);

  // Strip last frame's gait offset so every test and integration below runs
  // on the physics pose.  Both ends move together, so the look direction --
  // and therefore eyeToCenterY -- is untouched.
  eye -= m_gaitCameraOffset;
  center -= m_gaitCameraOffset;
  // ...and last frame's head tilt, which moved the look target only. Stripping
  // it is what stops a transient tilt from being absorbed into the player's aim
  // and becoming permanent.
  center.y -= m_landingTiltApplied;
  m_landingTiltApplied = 0.0;

  const double accelCap = accelerationCap(walkSpeed(), glm::length(m_horizontalVelocity));

  double terrainHeight = supportHeightAt(eye.x, eye.z, /*conservative=*/false, eye.y - m_currentHeight);
  double groundLevel   = terrainHeight + m_currentHeight;
  double eyeToCenterY  = center.y - eye.y;

  // Airborne if jumping/falling, or if we have lifted further off the
  // ground than slopeSnapDist (the dead-band that prevents single-pixel
  // terrain bumps from forcing repeated landings).
  bool inAir = std::abs(m_verticalSpeed) > 0.01 || eye.y > groundLevel + config.slopeSnapDist;

  if(inAir)
  {
    m_isGrounded = false;
    m_verticalSpeed -= config.gravity * dt;

    glm::dvec2 lookDir(center.x - eye.x, center.z - eye.z);

    eye.x += m_horizontalVelocity.x * dt;
    eye.z += m_horizontalVelocity.y * dt;
    eye.y += m_verticalSpeed * dt;

    clampToTerrainExtents(eye, center);

    terrainHeight = supportHeightAt(eye.x, eye.z, /*conservative=*/false, eye.y - m_currentHeight);
    groundLevel   = terrainHeight + m_currentHeight;

    if(eye.y <= groundLevel && m_verticalSpeed <= 0)
    {
      // Report the landing BEFORE the speed is discarded -- this line is the
      // only place the impact magnitude exists.
      if(m_airborneTime >= kMinAirborneForLanding)
      {
        const double fallHeight = (config.gravity > 0.001) ? ((m_verticalSpeed * m_verticalSpeed) / (2.0 * config.gravity)) : 0.0;

        m_audioEvents.landed            = true;
        m_audioEvents.landingSpeed      = float(-m_verticalSpeed);
        m_audioEvents.landingFallHeight = float(fallHeight);

        // Same number the audio uses, deliberately: the grunt and the knee bend
        // should agree about how hard the landing was.
        triggerLandingImpact(fallHeight);
      }
      eye.y                = groundLevel;
      m_verticalSpeed      = 0.0;
      m_horizontalVelocity = glm::dvec2(0.0);
      m_isGrounded         = true;
    }

    center.x = eye.x + lookDir.x;
    center.z = eye.z + lookDir.y;
    center.y = eye.y + eyeToCenterY;
  }
  else
  {
    m_isGrounded    = true;
    m_verticalSpeed = 0.0;

    glm::dvec2 lookDir(center.x - eye.x, center.z - eye.z);
    double     lookLen = glm::length(lookDir);
    if(lookLen > 0.001)
      lookDir /= lookLen;

    glm::dvec2 slopeDir;
    double     slopeAngle;
    calculateTerrainSlope(eye, slopeDir, slopeAngle);

    // Latch the steep state with hysteresis: entering needs maxClimbAngle,
    // leaving needs steepSlopeHysteresis degrees below it.  A bare
    // `angle > maxClimbAngle` test flips every time the player crosses the
    // boundary, and the slide pushing them below it while their input pushes
    // them back above it closes that into a limit cycle.
    const double steepExitAngle = std::max(0.0, config.maxClimbAngle - config.steepSlopeHysteresis);
    m_onSteepSlope              = m_onSteepSlope ? (slopeAngle > steepExitAngle) : (slopeAngle > config.maxClimbAngle);
    bool onSteepSlope           = m_onSteepSlope;

    glm::dvec2 desiredVelocity(0.0);

    if(glm::length(input.move) > 0.001f)
    {
      // Rotate (forward, strafe) into world XZ using lookDir as the
      // forward basis; lookDir is unit length, so moveDir carries the stick
      // magnitude.
      glm::dvec2 moveDir;
      moveDir.x = lookDir.x * input.move.y - lookDir.y * input.move.x;
      moveDir.y = lookDir.y * input.move.y + lookDir.x * input.move.x;

      // On steep slopes: project out any uphill component so the player
      // cannot climb past the maxClimbAngle threshold.
      if(onSteepSlope && glm::dot(moveDir, slopeDir) < 0)
        moveDir -= slopeDir * glm::dot(moveDir, slopeDir);

      if(glm::length(moveDir) > 0.001)
      {
        desiredVelocity = moveDir * walkSpeed();
      }
    }

    if(m_cameraInertia <= 0.0)
      m_horizontalVelocity = desiredVelocity;
    else
      m_horizontalVelocity = rateLimit(m_horizontalVelocity, desiredVelocity, accelCap * dt);

    glm::dvec2 totalVelocity = m_horizontalVelocity;
    if(onSteepSlope)
    {
      totalVelocity += slopeDir * config.slideSpeed;  // forced downhill slide
      // Reported from here rather than from the latch, because this is the
      // line that actually carries the player: the latch can be set on a frame
      // where the move is refused outright, and there is no scrape without
      // motion.
      m_audioEvents.sliding    = true;
      m_audioEvents.slideSpeed = float(glm::length(totalVelocity));
    }

    // Refuse to step *into* terrain that is too steep, instead of stepping on
    // and being shoved back out next frame.  Probing the slope where this
    // frame's motion would land is what actually breaks the oscillation: the
    // uphill component is removed before the move, so the player slides along
    // the foot of the slope rather than crossing the boundary and bouncing.
    // The downhill slide survives, since it points the other way.
    if(glm::length(totalVelocity) > 0.001)
    {
      const glm::dvec3 probePos(eye.x + totalVelocity.x * dt, eye.y, eye.z + totalVelocity.y * dt);
      glm::dvec2       probeDownhill;
      double           probeAngle = 0.0;
      calculateTerrainSlope(probePos, probeDownhill, probeAngle);

      if(probeAngle > config.maxClimbAngle)
      {
        const double uphill = glm::dot(totalVelocity, probeDownhill);
        if(uphill < 0.0)
        {
          totalVelocity -= probeDownhill * uphill;
          // Drop the same component from the stored velocity too, or the
          // acceleration limiter keeps rebuilding momentum into the slope and
          // spends it the moment the player looks away.
          const double storedUphill = glm::dot(m_horizontalVelocity, probeDownhill);
          if(storedUphill < 0.0)
            m_horizontalVelocity -= probeDownhill * storedUphill;
        }
      }
    }

    // Collision against solid geometry. The support field already knows about
    // props, so an obstacle is a cell standing more than a step above the
    // current footing and resolving it is a matter of refusing the move --
    // no separate sweep, no second representation of the world.
    if(m_groundMovementEnabled)
    {
      applyGroundMovement(eye, totalVelocity, dt);

      // Standing still in front of a ledge is how people actually approach one:
      // walk up, stop, then decide to climb. applyGroundMovement only offers a
      // candidate when a move was refused, so with no move there is nothing to
      // refuse and jump would just hop on the spot. Probe along the look
      // direction to cover that.
      //
      // kStationaryReach is short on purpose. Anything that rises more than a
      // step within 45 cm is steeper than 45 degrees, which is past what the
      // walker treats as ground anyway -- so this cannot mistake a walkable
      // hillside for a ledge and turn a hill climb into a series of mantles.
      if(!m_climbCandidate && lookLen > 0.001)
      {
        constexpr double kStationaryReach = 0.45;
        // Actual footing, for the same reason applyGroundMovement uses it.
        const double here = eye.y - m_currentHeight;
        // Nearest-cell, matching the movement test: the 2x2 max reaches far
        // enough sideways that it would offer a mantle on a rock the player is
        // standing beside rather than facing.
        const double aheadX = eye.x + lookDir.x * kStationaryReach;
        const double aheadZ = eye.z + lookDir.y * kStationaryReach;
        const double ahead =
            probeBlockedAt(aheadX, aheadZ) ? kBlockedSupport : supportHeightAt(aheadX, aheadZ, /*conservative=*/false);
        noteClimbCandidate(eye, lookDir, here, ahead - here, /*fromBlockedMove=*/false);
      }
    }
    else
    {
      eye.x += totalVelocity.x * dt;
      eye.z += totalVelocity.y * dt;
    }

    const glm::dvec3 preClampEye = eye;
    clampToTerrainExtents(eye, center);
    if(eye.x != preClampEye.x)
      m_horizontalVelocity.x = 0.0;
    if(eye.z != preClampEye.z)
      m_horizontalVelocity.y = 0.0;

    center.x = eye.x + lookDir.x * lookLen;
    center.z = eye.z + lookDir.y * lookLen;

    terrainHeight = supportHeightAt(eye.x, eye.z, /*conservative=*/false, eye.y - m_currentHeight);
    eye.y         = terrainHeight + m_currentHeight;
    center.y      = eye.y + eyeToCenterY;
  }

  // Belt-and-braces terrain clamp regardless of branch above.
  double minHeight = supportHeightAt(eye.x, eye.z, /*conservative=*/false, eye.y - m_currentHeight) + 0.1;
  if(eye.y < minHeight)
  {
    center.y += minHeight - eye.y;
    eye.y = minHeight;
  }

  // Trunks, after the heightfield has had its say and in both the grounded and
  // airborne cases: a tree is solid whether you walk into it or jump into it.
  if(m_groundMovementEnabled)
  {
    refreshNearbyTrunks(glm::dvec2(eye.x, eye.z));
    resolveTrunkCollision(eye);
  }

  // The clamp above leaves the physics pose; the gait offset is layered on
  // afterwards so nothing downstream inherits it.
  const glm::dvec3 gait = updateWalkGait(eye.y, m_horizontalVelocity, m_isGrounded, dt);
  eye += gait;
  center += gait;

  // The gait must not push the eye through the ground on a downhill step.
  const double gaitMinHeight = supportHeightAt(eye.x, eye.z, /*conservative=*/false, eye.y - m_currentHeight) + 0.1;
  if(eye.y < gaitMinHeight)
  {
    const double lift = gaitMinHeight - eye.y;
    eye.y += lift;
    center.y += lift;
    m_gaitCameraOffset.y += lift;
  }

  // Head tilt, applied to the look target only so the eye stays where the
  // physics put it. Scaled by the eye-to-target distance so the resulting ANGLE
  // is independent of however long the look vector happens to be.
  if(m_landingTiltAmp > 0.0)
  {
    // The rotation half of the hip fold. Dropping the look target by
    // lookLength * tan(lean) pitches the view down by exactly `lean`, and
    // because it is a translation of the target it can be stripped back off
    // next frame without the drift that re-rotating a direction would
    // accumulate. The arc translation of the eye itself rides the gait offset.
    const double lookLength = glm::length(glm::dvec3(center - eye));
    const double lean       = -m_landingPhase * m_landingTiltAmp;
    m_landingTiltApplied    = -lookLength * std::tan(lean);
    center.y += m_landingTiltApplied;
  }

  m_camera->setLookat(eye, center, {0.0, 1.0, 0.0});
}

// Central-difference height gradient at `pos`. outSlopeDir points
// downhill (so it can be used as a slide vector directly); outAngle is
// in degrees. Returns a flat slope when the gradient magnitude is below
// the noise floor to avoid jittering on flat terrain.
void Player::calculateTerrainSlope(const glm::dvec3& pos, glm::dvec2& outSlopeDir, double& outAngle)
{
  const double sampleDist = 0.5;

  float hPosX = m_terrain->getFromAbsoluteCoordinates(float(pos.x + sampleDist), float(pos.z)).height;
  float hNegX = m_terrain->getFromAbsoluteCoordinates(float(pos.x - sampleDist), float(pos.z)).height;
  float hPosZ = m_terrain->getFromAbsoluteCoordinates(float(pos.x), float(pos.z + sampleDist)).height;
  float hNegZ = m_terrain->getFromAbsoluteCoordinates(float(pos.x), float(pos.z - sampleDist)).height;

  glm::dvec2 gradient((hPosX - hNegX) / (2.0 * sampleDist), (hPosZ - hNegZ) / (2.0 * sampleDist));

  double gradMag = glm::length(gradient);
  if(gradMag < 0.001)
  {
    outSlopeDir = glm::dvec2(0.0);
    outAngle    = 0.0;
    return;
  }

  outSlopeDir = -gradient / gradMag;
  outAngle    = glm::degrees(std::atan(gradMag));
}

// Aircraft update — translates the abstract PlayerInput into the
// AircraftInput vocabulary expected by the physics object.
//
// Two control profiles selected by the aircraft's current camera mode:
//
//   DetachedFree : the avatar stays put and the camera flies free
//                  (WASD/sticks reused as fly-mode movement). Maps
//                  PlayerInput.move/altitude to cameraMove/cameraZoom;
//                  look goes through applyLook, as in Fly.
//
//   Orbit       : the aircraft parks; mouse / right stick orbit the camera,
//                  Shift/Ctrl / left stick change the distance.
//
//   Chase / StaticDrone : "Mode 2" drone controls. Keyboard
//                  W/S = pitch, A/D = yaw, Shift/Ctrl = throttle,
//                  right-mouse drag = pitch/roll. Gamepad left stick =
//                  throttle/yaw, right stick = pitch/roll. See the
//                  Controls section of README.md.
//
// `castSpellBumper` (LB/RB) is not consumed here: ForestElement folds it into
// the cast decision, in Aircraft mode only.
void Player::updateAircraftMode(const PlayerInput& input, double dt)
{
  AircraftInput aircraftInput;

  bool isDetachedFree = (m_aircraft.getCameraMode() == AircraftCameraMode::DetachedFree);

  if(isDetachedFree)
  {
    // DetachedFree shares the fly-mode mapping; the keyboard/gamepad
    // layers already populated input.move/look/altitude accordingly
    // (the gamepad layer keys off Config::detachedFreeMode).
    aircraftInput.cameraMove = input.move;
    aircraftInput.cameraZoom = static_cast<float>(input.altitude);
    // Not while a recording or a camera path drives the camera.
    if(m_aircraft.isCameraControlEnabled())
      applyLook(input, dt);
  }
  else
  {
    // PlayerInput is double (it shares the camera's precision); AircraftInput
    // is float. The narrowing is intended (stick and key axes of a few units at
    // most), so spell it out rather than leave it implicit (C4244).
    aircraftInput.throttle = static_cast<float>(input.altitude);                    // Shift/Ctrl or LS-Y
    aircraftInput.yaw      = static_cast<float>(-input.move.x + input.yawControl);  // A/D or LS-X
    aircraftInput.pitch    = static_cast<float>(input.move.y - input.look.y);       // W/S or RS-Y
    aircraftInput.roll     = static_cast<float>(input.look.x);                      // RMB-drag X or RS-X

    // The camera inputs: Orbit reads look (orbit) and zoom (distance), Detached
    // free reads move and zoom (vertical); Chase and Static drone read none.
    aircraftInput.cameraLook = input.look;
    aircraftInput.cameraMove = input.move;
    aircraftInput.cameraZoom = static_cast<float>(input.altitude);
  }

  aircraftInput.toggleCameraMode = input.toggleAircraftCamera;

  if(std::abs(input.speedChange) > 0.001f && m_aircraft.getCameraMode() != AircraftCameraMode::DetachedFree)
  {
    m_aircraft.adjustSpeedMultiplier(double(input.speedChange));
  }

  m_aircraft.update(aircraftInput, dt);
}
