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

#include <memory>
#include <string>
#include <vector>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include "nvutils/camera_manipulator.hpp"
#include "terrain_generator.hpp"

class WindDx12;

// Per-frame stick state fed to `Aircraft::update`.
//
// "Mode 2" stick layout (industry standard for RC quadcopters):
//   Left stick  X = yaw,   Y = throttle (vertical speed)
//   Right stick X = roll,  Y = pitch    (horizontal motion)
struct AircraftInput
{
  // -1 to 1 from the keys; the gamepad sensitivities scale the stick axes past
  // that. update limits (pitch, roll) to a unit vector.
  // Left stick
  float throttle{0.0f};  // descend/ascend (left stick Y)
  float yaw{0.0f};       // rotate left/right (left stick X)

  // Right stick
  float pitch{0.0f};  // backward/forward (right stick Y, inverted)
  float roll{0.0f};   // strafe left/right (right stick X)

  // Camera controls (for detached/orbit modes)
  glm::vec2 cameraLook{0.0f};  // Camera rotation input
  glm::vec2 cameraMove{0.0f};  // Camera position input (detached mode)
  float     cameraZoom{0.0f};  // Orbit distance, or vertical motion in Detached free

  // Mode toggles
  bool toggleCameraMode{false};  // Switch between camera modes
};

enum class AircraftCameraMode
{
  Chase,          // Camera follows behind and above aircraft
  DetachedFree,   // Camera can move freely, aircraft static
  DetachedOrbit,  // Camera orbits around static aircraft
  StaticDrone     // Camera stays fixed while the controls fly the aircraft
};
// Number of AircraftCameraMode values; the toggle cycles through them in order.
constexpr int32_t kAircraftCameraModeCount = 4;

// Single-aircraft controller (player or AI).  Pure CPU; the GPU side
// (instances + BLAS) lives in `AircraftDx12`.  All physics happen in
// `update`, which integrates a drone-style flight model and writes
// downwash into `WindDx12` via `m_windEmitterIds`.  `Player` owns
// one of these for the player; the renderer's AI fleet owns one per entry.
class Aircraft
{
public:
  struct Config
  {
    // Top speed at multiplier 1, m/s. 40 m/s is 144 km/h.
    double baseHorizontalSpeed = 40.0;
    double baseVerticalSpeed   = 15.0;
    double maxYawRate          = 120.0;  // deg/s
    double speedMultiplier     = 1.0;

    // Bounds on the speed multiplier, which the mouse wheel and the gamepad
    // triggers adjust (adjustSpeedMultiplier). 0.1 is 4 m/s (14 km/h), a hover-taxi; 3.0 is 120 m/s
    // (432 km/h), about a fast military VTOL and the top end of defensible for
    // a craft this size -- anything faster no flight model makes look right.
    double minSpeedMultiplier = 0.1;
    double maxSpeedMultiplier = 3.0;

    // Thrust authority, m/s^2 (yaw: deg/s^2). This is what the stick commands:
    // the craft accelerates at (up to) this, it does not teleport to a velocity.
    double horizontalAccel = 22.0;
    double verticalAccel   = 25.0;
    double yawAccel        = 180.0;

    // Linear share of the horizontal drag that balances thrust at top speed
    // (the rest is quadratic). Quadratic sheds speed fast then drifts, linear
    // settles evenly but barely resists a fast run; half and half does both.
    double horizontalDragLinearShare = 0.5;

    // Braking thrust when the stick is centered, m/s^2. Drag vanishes near
    // rest, so a drone flies to a hover instead of coasting; kept below the
    // stick authority so a deliberate reversal still outruns a release.
    double horizontalBrakeAccel = 12.0;

    // Peak attitude wobble from gusts, degrees, at full buffeting. The wind
    // grid has no detail at the scale that shoves a hovering craft, so this
    // fakes that scale only; the rest of the wind response is real force.
    double gustTiltAmplitude = 3.0;

    // Vertical and yaw are velocity followers with exponential decay on
    // release -- the vertical one IS the auto-hover, and wants to hold altitude
    // rather than coast. Kept soft: a quicker decay stops dead and reads as the
    // craft having no mass at all.
    double verticalDamping = 2.0;
    double yawDamping      = 4.0;

    double maxTiltAngle = 35.0;
    double tiltResponse = 8.0;

    // Idle hover sway: two slightly mismatched frequencies so the
    // pitch / roll wobble never lines up — looks more natural.
    double idleSwayAmplitude = 1.5;
    double idleSwayPitchFreq = 0.15;
    double idleSwayRollFreq  = 0.23;

    double groundEffectHeight = 10.0;
    double minAltitude        = 0.0;  // extra clearance under the hull over the ground / water floor (clampToTerrain)

    double chaseCameraDistance = 12.0;
    double chaseCameraHeight   = 4.0;
    double chaseCameraLag      = 6.0;

    // Downwash drives `WindDx12` emitters; `downwashRadius` is normally
    // overwritten by `configureFromBoundingBox` so it tracks the actual model size.
    // Speeds: 15-25 m/s for light/recon, 30-45 m/s for heavy lift.
    double downwashRadius    = 5.0;
    double downwashSpeed     = 20.0;
    double downwashFrequency = 5.0;
  };

  // Engine load while hovering, as a fraction of full. A hovering craft is
  // holding its own weight up, which is most of the work its drives ever do;
  // this is the floor updateDriveLoad() maps flight demand on top of, and the
  // reason a hover is a presence rather than a silence.
  static constexpr float kHoverDriveLoad = 0.45f;

  Config config;

  // Derives the size-dependent settings (chase camera offset, downwash radius,
  // ground-effect height, orbit distance) from the model AABB (AircraftDx12
  // loads the model; ForestElement::updateCamera and Renderer::updateAircraftFleet
  // call this with its bounds).
  void configureFromBoundingBox(const glm::vec3& aabbMin, const glm::vec3& aabbMax);

  void init(std::shared_ptr<nvutils::CameraManipulator> camera, const terraingen::Terrain* terrain, WindDx12* wind = nullptr);


  void setPosition(const glm::dvec3& pos);
  void setOrientation(double yaw, double pitch = 0.0, double roll = 0.0);
  // Drops the linear velocity, the yaw rate and the thrust tilt; for teleports.
  void haltMotion();

  void update(const AircraftInput& input, double deltaTime);

  // Drives state from an externally computed trajectory (used by the
  // AI fleet path in `Renderer::updateAircraftFleet`).  Bypasses physics
  // integration but still updates wind emitters and visual tilt.
  // `yawRateDegPerSec` is the caller's current turn rate and only feeds the
  // cosmetic bank angle; pass 0 (the default) for a wings-level look.
  void updateExternalMotion(const glm::dvec3& position, const glm::dvec3& velocity, double yaw, double deltaTime, double yawRateDegPerSec = 0.0);
  void deactivateWindEmitters();

  bool isInitialized() const { return m_camera != nullptr && m_terrain != nullptr; }

  glm::dvec3 getPosition() const { return m_position; }
  glm::dvec3 getVelocity() const { return m_velocity; }
  glm::dmat4 getModelMatrix() const;
  glm::dvec3 getForward() const;
  glm::dvec3 getRight() const;
  glm::dvec3 getAimDirection() const;  // accounts for yaw and pitch tilt

  double getAltitudeAboveGround() const { return m_altitudeAboveGround; }

  // Ambient wind as a world-space velocity, m/s. Zero when no wind sim is
  // attached. Read from the solver's global parameters rather than its grid:
  // the craft needs the prevailing air it is flying through, and sampling the
  // field per frame would buy detail the flight model has no use for.
  glm::dvec3 ambientWindVelocity() const;

  // ---- Clearance collision -----------------------------------------------
  //
  // The aircraft collides through a GPU ray bundle (src/renderer/aircraft_probe.hpp):
  // the CPU heightmap is the smooth surface the drawn terrain is displaced off
  // (up to TERRAIN_DISP_BASE_SCALE / 2 either way) and knows nothing of trees. clampToTerrain()
  // is the backstop while the probe is off or has not run yet.

  // World-space center of the model AABB at the current pose: the point the ray
  // bundle is cast from, and the center of the box collided against.
  // Deliberately NOT getPosition(), which is the model's transform origin and
  // for most aircraft assets sits down at the skids -- casting from there
  // would put the origin on the hull surface, not inside it.
  glm::dvec3 getHullCenter() const;

  // Model-local half-extents of that box: x across, y up, z along the fuselage.
  // Floored at a meter, so a craft without a configured model AABB still has
  // a hull.
  glm::dvec3 getHullHalfExtents() const;

  // How far the probe rays must reach: past the furthest corner of the hull,
  // plus the margin, plus a travel-time lookahead. The lookahead is what keeps
  // the point cloud useful as the craft advances into it -- surfaces sampled
  // this frame are still in front of it next frame.
  float getClearanceProbeRange() const;

  // Hand over the point cloud the probe wrote LAST frame. `hits` is
  // AIRCRAFT_PROBE_RAYS vec4s straight out of the readback buffer (xyz = world
  // hit position, w = one of the AIRCRAFT_PROBE_* tags: MISS / CONTACT /
  // CONTACT_SOLID / INSIDE_SOLID). The samples are world space, so the frame of
  // lag needs no correction: the craft moved, the trees did not.
  void setClearanceProbe(const glm::dvec3& originWS, const glm::vec4* hits, uint32_t count, bool valid);

  // Mirrors AircraftProbe::enabled. With it off, resolveClearance() does
  // nothing and the aircraft falls back to the heightmap clamp alone.
  void setCollisionEnabled(bool enabled) { m_collisionEnabled = enabled; }

  // Diagnostics for the UI: how many samples the last resolve was actually in
  // contact with, and whether it decided the hull was buried.
  uint32_t getContactCount() const { return m_contactCount; }
  bool     isHullBuried() const { return m_hullBuried; }

  // Normalized engine load, [0,1] -- how hard the craft is being flown.
  //
  // NOT the downwash emitter strength: that is multiplied by an altitude
  // falloff, because downwash is about what reaches the GROUND. Engine effort
  // is not, and a drive that goes quiet at cruise height would be a bug.
  // getDownwashStrength() exposes the altitude-coupled value separately for
  // anything that genuinely wants it.
  //
  // Never drops below kHoverDriveLoad -- see updateDriveLoad.
  float  getDriveLoad() const { return m_driveLoad; }
  float  getDownwashStrength() const { return m_downwashStrength; }
  double getSpeed() const { return glm::length(m_velocity); }
  double getYaw() const { return m_yaw; }
  double getVerticalSpeed() const { return m_velocity.y; }
  double getSpeedMultiplier() const { return config.speedMultiplier; }
  void   adjustSpeedMultiplier(double delta);

  // Commanded horizontal top speed, m/s: what the aircraft flies at with the
  // stick fully forward.  Kept as a speed rather than a multiplier because
  // that is what the toolbar shows.
  double getFlyingSpeed() const;

  // Movement speed of the DetachedFree camera, m/s.  It lives on the camera
  // manipulator (shared with Fly mode, which is why detaching keeps the last
  // fly speed), not on the aircraft.
  double getDetachedCameraSpeed() const;

  AircraftCameraMode getCameraMode() const { return m_cameraMode; }
  void               setCameraMode(AircraftCameraMode mode);

  // Splits update() in two: the world half (physics, sway, rotor wash --
  // and therefore the searchlight mount, which the renderer reads off
  // getPosition()/getAimDirection()) always runs, the camera half only when
  // this is true.  Player::update turns it off while a recorded camera path
  // is playing so the aircraft stays alive without fighting the recording
  // for the camera matrix.  Defaults to true (interactive behavior).
  void setCameraControlEnabled(bool enabled) { m_cameraControlEnabled = enabled; }
  bool isCameraControlEnabled() const { return m_cameraControlEnabled; }

  // Move the aircraft to the pose implied by the camera's current position and
  // look direction, i.e. the inverse of the chase-camera offset. Player calls
  // this after a camera preset transition finishes in Aircraft mode, because
  // otherwise the chase camera reasserts its own pose on the next frame and the
  // preset is silently discarded.
  void anchorToCameraPose();

private:
  void updatePhysics(const AircraftInput& input, double dt);
  void clampToTerrain();

  // Push the hull out of anything the probe found inside it, and remove the
  // velocity heading into it. Runs after integration, before clampToTerrain().
  void resolveClearance();

  // Terrain height under a world XZ, raised to the standing-water surface.
  // See the definition: over a pond the two differ by the whole depth.
  double groundOrWaterHeightAt(double x, double z) const;

  // Distance from the hull center to the surface of the hull box along a world
  // direction. Exact for a box, which is what makes the response independent of
  // the model: a longer fuselage simply consumes more of the forward rays.
  double hullExtentAlong(const glm::dvec3& dirWorld) const;

  void updateCamera(const AircraftInput& input, double dt);
  void updateChaseCamera(double dt);
  void updateDetachedFreeCamera(const AircraftInput& input, double dt);
  void updateDetachedOrbitCamera(const AircraftInput& input, double dt);
  void updateStaticDroneCamera(double dt);

  // Where the chase camera wants to be for the current pose: behind and
  // above the aircraft by the configured distance / height.
  glm::dvec3 chaseCameraTarget() const;

  void updateIdleSway(double dt);
  // Idle hover sway angles (pitch, roll) in degrees at `m_swayTime`.
  glm::dvec2 idleSway() const;

  void updateWindInteraction(double dt);

  std::shared_ptr<nvutils::CameraManipulator> m_camera;
  const terraingen::Terrain*                  m_terrain = nullptr;
  WindDx12*                                   m_wind    = nullptr;

  glm::dvec3 m_position{0.0, 100.0, 0.0};
  glm::dvec3 m_velocity{0.0};
  double     m_yaw     = 0.0;
  double     m_yawRate = 0.0;

  // Cosmetic only — the aircraft does not actually rotate around these,
  // they exist to visually bank the model when accelerating.
  double m_visualPitch = 0.0;
  double m_visualRoll  = 0.0;
  double m_swayTime    = 0.0;

  // Free-running clock for the gust wobble. Separate from m_swayTime because
  // the idle sway is suppressed by stick input and this is not -- gusts do not
  // stop when the pilot starts flying.
  double m_gustTime = 0.0;

  // Seconds left on the "pressed against something" latch, and the thrust
  // direction the tilt is currently leaning on. See the tilt block in
  // updatePhysics.
  double     m_blockedHold = 0.0;
  glm::dvec3 m_tiltThrust{0.0};

  double m_altitudeAboveGround = 0.0;
  double m_terrainHeight       = 0.0;

  AircraftCameraMode m_cameraMode           = AircraftCameraMode::Chase;
  bool               m_cameraControlEnabled = true;
  glm::dvec3         m_chaseCameraPosition{0.0};
  glm::dvec3         m_detachedCameraPosition{0.0};
  double             m_orbitDistance = 20.0;
  double             m_orbitYaw      = 0.0;
  double             m_orbitPitch    = 20.0;

  void updateDriveLoad();

  // Cached outputs; see getDriveLoad().
  float m_driveLoad        = 0.0f;
  float m_downwashStrength = 0.0f;

  // A single centered downwash emitter: several emitters interfere into
  // standing-wave patterns that look worse than one source.
  static constexpr int32_t kNumDownwashEmitters                   = 1;
  int32_t                  m_windEmitterIds[kNumDownwashEmitters] = {-1};
  double                   m_emitterPhaseTime                     = 0.0;

  // ---- Clearance probe state (see setClearanceProbe) ---------------------
  bool                   m_collisionEnabled = true;
  bool                   m_probeValid       = false;
  bool                   m_hullBuried       = false;
  uint32_t               m_contactCount     = 0;
  glm::dvec3             m_probeOrigin{0.0};
  std::vector<glm::vec4> m_probeHits;

  // Scratch for resolveClearance(), a member purely so a per-frame resolve does
  // not allocate. One entry per sample in contact.
  struct Contact
  {
    glm::dvec3 normal;       // unit, pointing from the surface back at the hull
    double     penetration;  // meters the hull is inside the clearance envelope
  };
  std::vector<Contact> m_contacts;

  glm::vec3 m_modelAABBMin{0.0f};
  glm::vec3 m_modelAABBMax{0.0f};
};
