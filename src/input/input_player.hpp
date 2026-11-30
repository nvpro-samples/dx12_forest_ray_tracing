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

#include <limits>
#include <memory>
#include <string>
#include <vector>
#include <glm/glm.hpp>
#include "nvutils/camera_manipulator.hpp"
#include "terrain_generator.hpp"
#include "forest_generator.hpp"
#include "aircraft.hpp"

// Player — high-level avatar driven by the abstract PlayerInput struct
// produced by the keyboard and gamepad controllers (see
// input_mouse_keyboard / input_gamepad).
//
// Three mutually exclusive modes (a tiny FSM in setMode()):
//   Fly      — free 6-DoF camera, terrain-clamped from below.
//   Walk     — feet-on-terrain physics: gravity, jump, ground snap, slope
//              clamp, slide on >maxClimbAngle slopes, crouch/stand.
//   Aircraft — owns the Aircraft avatar ("Aircraft Mode" in the UI and the
//              README). The Aircraft subsystem owns its own camera modes
//              (Chase / DetachedFree / DetachedOrbit / StaticDrone, cycled
//              by V or D-pad Right).
//
// Mode transitions happen in setMode(): leaving Aircraft keeps the camera
// where it is (Fly and Walk alike), and entering Walk resets the ground
// physics.
//
// Camera inertia is a UI-controlled exponential smooth on `move`,
// `look` and `altitude`; only Fly/Walk use it (Aircraft has its own
// physics). `applyLook()` re-uses the CameraManipulator's mouse path by
// synthesizing a mouse delta from `input.look`, so look-stick motion
// shares the orbit/look-around code with the real mouse.

enum class PlayerMode
{
  Fly,
  Walk,
  Aircraft  // "Aircraft Mode" in the UI and the README; drone-style physics.
};

// Per-frame input: gamepad assigns first, then keyboard adds axes and combines actions.
// Movement axes and crouch are held states; other booleans are single-frame actions.
struct PlayerInput
{
  glm::dvec2 move{0.0};                // X=strafe, Y=forward/back (also drives aircraft pitch/yaw mapping)
  glm::dvec2 look{0.0};                // X=yaw, Y=pitch (also drives aircraft roll/pitch mapping)
  double     altitude{0.0};            // Fly: ascend/descend. Aircraft: throttle/collective.
  bool       jump{false};              // Walk mode (Space / A)
  bool       crouch{false};            // Walk mode (C / B, held)
  bool       castSpell{false};         // F / X / RT while walking — light projectile (all modes)
  bool       castSpellBumper{false};   // LB/RB; ForestElement honors it in Aircraft mode only (Fly uses the bumpers)
  bool       toggleFlashlight{false};  // E / D-pad Left (all modes)
  bool       dropFlashlight{false};    // X / Y button (all modes)
  bool       placeTorch{false};        // T / D-pad Down (all modes)
  bool       toggleRun{false};         // Walk: Shift / L3 toggles the running pace
  bool       cycleMode{false};         // M / D-pad Up: Walk -> Fly -> Aircraft -> Walk
  bool       toggleAircraftCamera{false};  // V / D-pad Right (cycle aircraft camera modes)
  bool       returnToStart{false};         // Home (keyboard only): teleport back to the startup camera
  double     speedChange{0.0};             // LT/RT travel — affects camera or aircraft speed multiplier
  double     yawControl{0.0};              // Aircraft pedals: gamepad LS-X (-1..1)
};

class WindDx12;

class Player
{
public:
  struct Config
  {
    double standHeight   = 2.0;
    double crouchHeight  = 0.8;
    double jumpSpeed     = 12.0;
    double gravity       = 35.0;
    double slopeSnapDist = 0.5;
    double maxClimbAngle = 55.0;  // Slopes steeper than this cannot be climbed
    // Degrees below maxClimbAngle the player must descend before the steep
    // latch releases.  Without it the latch flips on every boundary crossing,
    // and since the slide pushes the player below the boundary while their
    // input pushes them back above it, the two form a limit cycle that reads
    // as the position buzzing back and forth.
    double steepSlopeHysteresis = 6.0;
    double slideSpeed           = 5.0;  // Speed of automatic sliding on steep slopes (m/s)
    double minCameraSpeed       = 0.001;
    // Ceiling for the free camera in Fly and in the aircraft's Detached Free
    // camera: the speed of sound. Applied by setCameraSpeed(), the one entry
    // point every speed control (wheel, triggers, toolbar slider, the camera
    // widget's Speed field) goes through.
    double maxCameraSpeed  = 343.0;
    double inertiaTime     = 0.2;    // Seconds to reach target input (smaller = snappier)
    double maxAcceleration = 100.0;  // Max acceleration for camera movement (m/s^2)

    // --- Walk-mode gait (see Player::updateWalkGait) ---------------------
    // The camera does not sit rigidly on the terrain in walk mode: it lags
    // height changes so a curb-height step reads as a step-up rather than a
    // teleport, and it bobs on a stride cycle so walking looks like walking.
    // Set gaitBobHeight to 0 to disable the bob and keep only the damping.
    double gaitStepDamping = 0.12;  // Seconds for the camera to catch up to a ground-height change
    // Meters of travel over which the current gradient is estimated, so
    // gaitStepDamping only ever absorbs departures from it. Measured in
    // distance rather than time on purpose -- see updateWalkGait. A couple of
    // strides: long enough that a single-frame step passes through untouched,
    // short enough to have caught up early in a climb.
    double gaitSlopeTrendDistance = 3.0;
    double gaitMaxStepLag         = 0.6;  // Meters the camera may lag behind the ground before it is dragged along
    double gaitStrideLength       = 1.7;  // Meters of ground covered per full stride (two footfalls)
    // Cadence ceiling, strides per second.  With a fixed stride length the
    // cycle would track speed: about 2.6 strides a second at the 4.5 m/s run
    // pace, and about twelve at the camera speed Walk uses with Collision &
    // climbing off (20 m/s by default), which reads as a buzz rather than as
    // steps.  Past this cadence the stride
    // stretches instead, which is what people do too: cadence saturates
    // around two footfalls per second and further speed comes from longer
    // steps.
    double gaitMaxCadence = 1.1;
    double gaitBobHeight  = 0.13;   // Meters the eye dips below neutral at each footfall, at full amplitude
    double gaitSwayWidth  = 0.045;  // Meters, peak lateral sway at full amplitude
    // Speed at which the bob reaches full amplitude.  This is a walking pace,
    // not a fast one: the amplitude scales with speed/gaitFullSpeed, so
    // setting it above a walk means walking never gets the full bob.
    double gaitFullSpeed = 1.6;
    double gaitBlendTime = 0.18;  // Seconds to fade the bob in on starting and out on stopping

    // --- Ground movement: collision with solid geometry, and climbing ------
    // Off unless the "Collision & climbing" switch (Advanced > Scene &
    // capture > Player & aircraft) is on; see
    // setGroundMovementEnabled for why the two are one control.
    //
    // The two locked paces Shift toggles between. Walk mode otherwise inherits
    // the camera's fly speed, which is set for crossing the map -- tens of
    // meters per second -- and nothing about collision survives that: the
    // player crosses the whole probe footprint inside one frame, so there is
    // no frame on which the obstacle is both known and still ahead of them.
    // `walkPaceSpeed` is deliberately gaitFullSpeed: the stride bob is authored
    // to reach full amplitude at that speed, so walking looks like walking
    // rather than like a run played slowly.
    double walkPaceSpeed = 1.6;
    double runSpeed      = 4.5;
    // Rise the player walks up without reacting to it. Above this a surface is
    // an obstacle rather than ground: the move is refused and, if it is low
    // enough, a jump press mantles it instead.
    double stepUpHeight = 0.45;
    // Tallest obstacle the player mantles simply by walking into it, no button.
    // Three bands, and the two thresholds are what separate them:
    //   below stepUpHeight  -- walked up, no animation, you do not notice it
    //   below this          -- mantled on contact, because deciding to step
    //                          onto something knee-to-waist high is not a
    //                          decision anyone makes consciously
    //   below climbMaxHeight -- mantled only on a jump press, because hauling
    //                          yourself onto something chest-high is
    //   above climbMaxHeight -- a wall
    // Auto-mantling requires walking INTO the obstacle; see update() and
    // m_climbCandidateBlocking for why the stationary look-probe must not
    // trigger it.
    double climbAutoHeight = 1.0;
    // Dead time after a mantle during which another one cannot start ITSELF.
    // A jump press ignores it -- explicit input is never refused. This is
    // insurance rather than tuning: auto-mantling suspends movement input for
    // its duration, so anything that could retrigger it on landing would take
    // control away indefinitely. The cooldown bounds that failure at one extra
    // mantle instead of a loop.
    double climbAutoCooldown = 0.3;

    // --- Landing impact (see Player::triggerLandingImpact) ------------------
    // Landing bends the knees and, off a real drop, drops the head. Both ride
    // one critically damped spring so the two cannot drift out of phase; only
    // their amplitudes differ.
    //
    // Fall height comes from the same v^2/2g the landing audio uses, so "a 5 m
    // drop" means the same thing to the camera and to the sound.
    //
    // Drops below this are steps, not landings, and get nothing. Without a
    // floor, walking down a curb bobs the camera and reads as a stumble.
    double landingMinDrop = 0.7;
    // Meters of eye dip per meter fallen, and the ceiling on it. A dip deeper
    // than a real crouch reads as the player collapsing rather than absorbing.
    double landingDipPerMeter = 0.045;
    double landingDipMax      = 0.35;
    // Seconds-ish time constant of the spring. Settling takes roughly 4x this,
    // so 0.13 gives a landing that is done in about half a second.
    double landingRecoverTime = 0.13;
    // Drop above which the head tilts down as well as the knees bending. Below
    // it the tilt amplitude is zero, so there is no discontinuity at the
    // threshold -- it ramps in over landingTiltRampDrop meters beyond it.
    double landingTiltDrop     = 5.0;
    double landingTiltRampDrop = 5.0;
    // Peak forward lean at full tilt, in DEGREES. A real angle rather than a
    // tangent because the hip arc below needs the sine and cosine of it, not
    // just its tangent.
    double landingTiltMaxDegrees = 12.0;
    // Eye-to-hip distance, as a fraction of standHeight, giving the radius of
    // the arc the head swings through when the body folds. A hip sits at a bit
    // over half standing height and the eye near the top, so the eye is roughly
    // 0.45 of standing height above the pivot -- 0.9 m on a 2 m player. Tied to
    // standHeight rather than fixed so the player-height slider stays coherent.
    // Set to 0 to pivot about the eye instead, which is the wrong look but is
    // there for comparison.
    double landingHipPivotFraction = 0.45;
    // Tallest ledge a jump press will mantle. Chest height -- past this you are
    // not climbing, you are asking for a ladder.
    double climbMaxHeight = 1.8;
    // How far past the obstacle the mantle lands, so it finishes standing ON
    // the ledge rather than balanced on its lip.
    double climbReach = 0.9;
    // Mantle duration = base + perMeter * rise, so a curb is a hop and a
    // chest-high ledge is a haul. The base is deliberately short: auto-mantling
    // spends the whole duration with movement input suspended, and a knee-high
    // rock that costs half a second of control reads as snagging rather than as
    // climbing.
    double climbBaseTime     = 0.25;
    double climbTimePerMeter = 0.35;
    // Eye dip as the mantle loads, before the push. Small, and most of what
    // makes the move read as effort rather than as an elevator.
    double climbCrouchDip = 0.10;
    // Lateral sway across the mantle, on the camera's right vector: one weight
    // shift, peaking mid-move.
    double climbSway = 0.05;
    // Vertical overshoot as a fraction of the rise -- the push carries the eye
    // past the ledge height before it settles. 0 gives a pure ease-out.
    double climbOvershoot = 0.12;

    // --- Trunk collision (see Player::resolveTrunkCollision) ---------------
    // Radius of the player's own body: the standoff from trunk cylinders, and
    // the leading-edge offset of the prop heightfield samples in
    // applyGroundMovement.
    double playerRadius = 0.28;
    // Trunks thinner than this are saplings and shrub stems -- present in the
    // plant data, but not things a person walks into. Without a floor every
    // seedling in the forest becomes a bollard.
    double trunkMinRadius = 0.08;
    // Trim on the bounding-box trunk radius. Even the narrow axis overstates
    // girth, because the box spans the trunk's full HEIGHT and so is set by the
    // root flare rather than by the part of the tree the player actually walks
    // into. Nothing principled fixes that short of measuring the geometry at
    // chest height, so this is an honest fudge factor with an honest name.
    double trunkRadiusScale = 0.8;
    // How far out trunks are gathered, and how far the player may travel before
    // the gather is redone. The difference between them is the margin that
    // stops a trunk entering collision range between two refreshes, so keep
    // searchRadius comfortably above cacheSlack + playerRadius.
    double trunkSearchRadius = 5.0;
    double trunkCacheSlack   = 1.5;
  };

  Config config;

  // `forest` is optional and only used for trunk collision (see
  // resolveTrunkCollision); passing nullptr simply means trees are not solid.
  void init(std::shared_ptr<nvutils::CameraManipulator> camera,
            const terraingen::Terrain*                  terrain,
            WindDx12*                                   wind   = nullptr,
            const forestgen::Forest*                    forest = nullptr);
  void update(const PlayerInput& input, double deltaTime);

  // State queries
  bool isInitialized() const { return m_camera != nullptr && m_terrain != nullptr; }
  // getMode() reports the *requested* mode: before init() that is whatever a
  // JSON config asked for and init() will apply (see setMode()), afterwards it
  // is simply the live mode.  Reporting the request keeps the config
  // save/reset round-trip faithful even when the initial UI snapshot is taken
  // on the frame before the player is initialized.
  PlayerMode getMode() const { return m_hasPendingMode ? m_pendingMode : m_mode; }
  bool       isWalkMode() const { return getMode() == PlayerMode::Walk; }
  bool       isAircraftMode() const { return getMode() == PlayerMode::Aircraft; }
  bool       isGrounded() const { return m_isGrounded; }
  double     getVerticalSpeed() const { return m_verticalSpeed; }
  double     getCurrentHeight() const { return m_currentHeight; }

  // State setters
  void setMode(PlayerMode mode);
  void setPreventBelowGround(bool enabled) { m_preventBelowGround = enabled; }
  bool getPreventBelowGround() const { return m_preventBelowGround; }
  // Off lets Fly and Walk leave the terrain footprint entirely. Height lookups
  // saturate at the border, so out there the ground reads as the edge height
  // and the forest stops -- useful for inspecting the scene from outside,
  // wrong for normal navigation, hence on by default.
  void   setRestrictToTerrainBounds(bool enabled) { m_restrictToTerrainBounds = enabled; }
  bool   getRestrictToTerrainBounds() const { return m_restrictToTerrainBounds; }
  void   setCameraInertia(double amount) { m_cameraInertia = glm::clamp(amount, 0.0, 1.0); }
  double getCameraInertia() const { return m_cameraInertia; }

  // Free-camera speed in m/s, clamped to [config.minCameraSpeed,
  // config.maxCameraSpeed]. Shared by Fly and the aircraft's Detached Free
  // camera, which both integrate the manipulator's speed directly.
  void setCameraSpeed(double speed);

  // Teleport to `pose` and drop every velocity, whatever the active mode: Fly
  // and Walk move the camera (Walk then settles onto the ground under it),
  // Aircraft respawns the aircraft there the same way setMode() does. Bound
  // to Home with the startup camera as the pose.
  void returnTo(const nvutils::CameraManipulator::Camera& pose);

  // Optional startup pose for the aircraft (JSON `aircraft.position` /
  // `aircraft.yaw`).  Deferred for the same reason as setMode(), and applied
  // *after* it, because setMode(Aircraft) spawns the aircraft at the current
  // camera pose and would otherwise win.  Without this the aircraft spawns
  // wherever the camera happens to be when init() runs -- during `--play` that
  // is the app's default pose, not the recording's, which puts the aircraft
  // and its searchlight somewhere arbitrary.
  void setStartupAircraftPose(const glm::dvec3& position, double yawDegrees);

  // `--play` sets the camera from the recording every frame, and so does an
  // attached fleet aircraft in Fly and Walk; update() then leaves it alone as
  // it does for a camera path.
  void setRecordingOwnsCamera(bool owns) { m_recordingOwnsCamera = owns; }

  // GPU ground probe (written by terrain_coarse_lod.comp.hlsl, relayed by
  // ForestElement once per frame from the previous frame's readback).
  //
  // Everything this class knows about the ground comes from the CPU-side
  // heightmap, but the ground the player can see is the tessellated surface,
  // which terrain_quad_instantiate displaces off that heightmap by up to
  // +/-0.70 m (TERRAIN_DISP_BASE_SCALE) at a roughly meter-scale wavelength.
  // Standing on the heightmap therefore reads as anywhere between 1.3 m and
  // 2.7 m of eye height, changing as you walk. The probe closes that gap.
  //
  // Stored as a *bias* against the heightmap at the probe's own XZ rather than
  // as an absolute height, so the correction stays meaningful under the one
  // frame of readback latency and under the meter or so of travel between the
  // probe and its use.
  void setGroundProbe(const glm::dvec2& probeXZ, double probeGroundY, bool valid);

  // Diagnostics for the Debug panel: what the player believes it is standing
  // on, broken into its parts, so "the eye feels too low" can be settled with
  // a number instead of an impression. `clearance` is the one that matters --
  // it should sit at config.standHeight while grounded.
  struct GroundDebug
  {
    double eyeY       = 0.0;
    double heightmapY = 0.0;
    double probeBias  = 0.0;
    double groundY    = 0.0;
    double clearance  = 0.0;
    // Gait terms. `clearance` already contains gaitOffsetY, so these say how
    // much of any shortfall is cosmetic rather than physics.
    double gaitOffsetY     = 0.0;
    double gaitStepLag     = 0.0;
    double gaitGroundSlope = 0.0;
    double walkSpeed       = 0.0;
    // Ground-movement diagnostics. supportY includes props where the probe
    // found any, so supportY != groundY means the player is standing on
    // something that is not terrain.
    double supportY           = 0.0;
    bool   probeGridValid     = false;
    double climbCandidateRise = 0.0;
    bool   climbing           = false;
    double landingDip         = 0.0;
    // Last refused move: how much rise stopped it, and whether the projected
    // slide was refused too. Both zero/false while moving freely, so a nonzero
    // blockedRise with no obstacle in sight is the signature of the collision
    // test disagreeing with what is actually there.
    double blockedRise  = 0.0;
    bool   blockedSlide = false;
  };
  GroundDebug getGroundDebug() const;

  // ---- Audio events ------------------------------------------------------
  // Things that HAPPENED this frame, as opposed to the state queries above.
  // Player does not know audio exists; it just reports that a foot landed,
  // and ForestElement decides what that costs.
  //
  // Polling isGrounded() / getVerticalSpeed() would not work: the landing speed
  // is zeroed where m_isGrounded is set, and a footfall is a zero-crossing of a
  // phase that has already moved on, so both are captured where they occur.
  //
  // Cleared at the top of every update(), so a caller that skips a frame
  // misses events rather than replaying them.
  struct AudioEvents
  {
    // Footfalls that occurred this frame. Normally 0 or 1; can exceed 1 only
    // on a frame long enough to cover a whole half-stride, which is a hitch
    // rather than a run.
    uint32_t footfalls = 0;
    // [0,1], where the gait's own bob amplitude reaches full. Walk vs run.
    float footfallIntensity = 0.0f;
    // How crouched the player is: 0 standing, 1 fully down. Interpolated from
    // the live eye height rather than from the crouch key, so it follows the
    // 5 m/s transition between the two heights instead of snapping -- coming
    // out of a crouch mid-stride should sound like it.
    float crouchAmount = 0.0f;
    bool  jumped       = false;
    // Set on the frame the player regains ground contact after being
    // airborne. landingSpeed is the downward speed at contact, m/s, captured
    // before it is zeroed.
    // Only raised for a real fall: on broken ground the contact test flickers
    // many times a second, so a landing needs measurable air time first (see
    // kMinAirborneForLanding).
    bool  landed       = false;
    float landingSpeed = 0.0f;
    // The drop that produced that speed, in meters: v^2 / 2g, using the
    // player's own gravity.
    //
    // Reported alongside the speed because height is the unit a person
    // reasons in -- "grunt above three meters" is a sentence, "grunt above
    // 14.5 m/s" is not -- and because the conversion needs config.gravity,
    // which is 35 here rather than 9.81, so the two numbers are not related
    // by any constant a caller could guess.
    float landingFallHeight = 0.0f;
    // Set when a mantle STARTS (not each frame it runs).
    // Only for a mantle big enough to be worth a noise. Auto-mantling fires on
    // every curb-height rock the player walks into, and an effort grunt for
    // stepping over a twig is worse than no grunt at all -- see
    // kMinClimbRiseForEffort.
    bool climbed = false;
    // Forced downhill slide on terrain steeper than maxClimbAngle. A level,
    // like brushingVegetation: it persists for as long as the slope does, and
    // slideSpeed is how fast the player is actually being carried down it.
    bool  sliding    = false;
    float slideSpeed = 0.0f;

    // A level, not an event: true while the player is moving on the ground
    // fast enough to disturb whatever they are walking through. Player has no
    // idea what that is -- the caller pairs this with the terrain type under
    // the feet before deciding it means vegetation.
    bool brushingVegetation = false;
  };
  const AudioEvents& audioEvents() const { return m_audioEvents; }

  // Seconds off the ground before a touchdown counts as a landing. A jump
  // clears this comfortably; the sub-frame contact flicker of walking over
  // rough ground does not.
  static constexpr double kMinAirborneForLanding = 0.22;
  // Meters of rise before a mantle is worth an effort sound.
  static constexpr double kMinClimbRiseForEffort = 0.55;

  // --- Ground movement ---------------------------------------------------
  //
  // Relayed once per frame by ForestElement from the previous frame's readback:
  // a local heightfield of solid geometry around the player, cast by
  // shaders/scene/player_probe.comp.hlsl. `cells` is gridSize*gridSize floats
  // in row-major Z-major order, each the world Y of the top of the nearest
  // solid surface under that cell or PLAYER_PROBE_NO_HIT.
  void setGroundProbeGrid(const glm::dvec2& centerXZ, double extent, const float* cells, uint32_t gridSize, bool valid);

  // Master switch. One control rather than two because the parts do not work
  // apart: collision needs the probe (which costs a dispatch, hence the gate)
  // AND it needs the locked walk / run paces, since at fly speed the player crosses
  // the probe footprint within a single frame. With it off, walking inherits
  // the camera's fly speed and props are not solid.
  void setGroundMovementEnabled(bool enabled);

  // True while a mantle is playing. The camera is fully scripted during one --
  // movement input is ignored and physics is suspended -- so callers that
  // fight for the camera need to know.
  bool isClimbing() const { return m_climbActive; }

  // Current pace. Only meaningful while ground movement is on -- with it off,
  // walking inherits the camera's fly speed and the run input is inert.
  bool isRunning() const { return m_running; }

  // Drop the cached trunk list so the next frame re-gathers it. Needed after
  // changing trunkRadiusScale / trunkMinRadius, since the radii are baked in at
  // gather time and the gather otherwise only re-runs once the player has
  // walked trunkCacheSlack meters.
  void invalidateTrunkCache() { m_trunkCacheValid = false; }

  // Aircraft access (for UI, external control, etc.)
  Aircraft&       getAircraft() { return m_aircraft; }
  const Aircraft& getAircraft() const { return m_aircraft; }

private:
  void updateFlyMode(const PlayerInput& input, double dt);
  void updateWalkMode(const PlayerInput& input, double dt);
  void updateAircraftMode(const PlayerInput& input, double dt);
  // Eases m_currentHeight toward the crouch or stand height. Walk uses it as the
  // eye height; Fly only keeps it current for the next Walk entry.
  void animateCrouch(bool crouch, double dt);
  // Acceleration budget for the velocity rate limit in Fly and Walk:
  // config.maxAcceleration, trimmed by at most 5% at full inertia; only a top
  // speed near zero falls back to a deceleration that stops in ~1.5 s. The
  // inertia feel comes from the input low-pass in update().
  double accelerationCap(double speed, double currentSpeed) const;
  // `current` moved toward `desired` by at most `maxDelta`.
  template <typename Vec>
  static Vec rateLimit(const Vec& current, const Vec& desired, double maxDelta);
  // World XZ to probe-grid cell-center coordinates (cell i spans one pitch and
  // its center sits at i). False when the grid is not live or the point lies
  // outside its footprint, with half a cell of tolerance at the border so the
  // outermost row stays usable instead of being a discontinuity.
  bool probeCellCoords(double x, double z, double& cx, double& cz) const;
  // Places the aircraft for the current aircraft camera mode: at the eye for
  // Chase, ahead of and below it for the detached cameras.
  void spawnAircraftAtCamera();
  // Advances the walk gait and returns the offset to add to the camera pose.
  // `groundEyeY` is the rigid eye height the physics settled on this frame.
  glm::dvec3 updateWalkGait(double groundEyeY, const glm::dvec2& horizontalVelocity, bool grounded, double dt);
  void       applyLook(const PlayerInput& input, double dt);
  // Height of the surface the player stands on: the CPU heightmap plus the
  // displacement bias from the GPU probe (see setGroundProbe). Every walk-mode
  // ground test goes through here; slope tests deliberately do not, because
  // climbability is a property of the landform, not of the micro-relief laid
  // over it.
  double groundHeightAt(double x, double z) const;
  // Height of whatever the player can stand on at this XZ: the terrain above,
  // raised by any solid prop the probe grid found there. `conservative` takes
  // the highest of the surrounding cells instead of blending them -- see the
  // implementation for why the two sampling rules are not interchangeable.
  // `standableFromY` is the height the player would be standing FROM. Probe
  // readings further than climbMaxHeight above it are discarded in favor of
  // the terrain, because nothing that high is a surface this player can be
  // standing on -- see the implementation. Pass infinity (the default) to ask
  // what is physically there regardless of reachability, which is what the
  // blocking tests want.
  double supportHeightAt(double x, double z, bool conservative, double standableFromY = std::numeric_limits<double>::infinity()) const;
  double probeHeightAt(double x, double z, bool conservative) const;
  // True when the single cell the player is standing IN is occupied at body
  // height -- i.e. they are inside solid geometry, not merely beside it.
  // Nearest-cell, deliberately: the conservative 2x2 would also fire when
  // standing 25 cm from a rock face, and this gates the escape hatch that
  // releases collision.
  bool probeBlockedAt(double x, double z) const;
  // The pace walking actually happens at: the locked walk or run pace (Shift
  // toggles) while ground movement is on, and the camera's fly speed otherwise.
  double walkSpeed() const;
  // Advance `eye` by `velocity * dt`, refusing moves into anything that stands
  // more than stepUpHeight above the current footing and sliding along it
  // instead. Records a climb candidate when the thing in the way is low enough
  // to mantle.
  void applyGroundMovement(glm::dvec3& eye, const glm::dvec2& velocity, double dt);
  void noteClimbCandidate(const glm::dvec3& eye, const glm::dvec2& direction, double footY, double blockedRise, bool fromBlockedMove);
  // Kick the landing spring. `fallHeight` is the v^2/2g estimate the landing
  // audio also uses.
  void triggerLandingImpact(double fallHeight);
  void startClimb();
  void updateClimb(double dt);
  // Cancels a running mantle, the climb candidate and the landing spring, so
  // none of them carries over a teleport or a mode switch.
  void resetTransientWalkState();
  // Trunk collision. See the implementation for why trees cannot come out of
  // the probe heightfield the way props do.
  void buildTrunkRadii();
  void refreshNearbyTrunks(const glm::dvec2& centerXZ);
  void resolveTrunkCollision(glm::dvec3& eye);
  void calculateTerrainSlope(const glm::dvec3& pos, glm::dvec2& outSlopeDir, double& outAngle);

  // Keeps `eye` inside the terrain footprint, translating `center` by the same
  // amount so the view direction is preserved. Terrain height lookups saturate
  // at the border, so without this the player walks or flies off the map and
  // hovers over the void at the edge height.
  void clampToTerrainExtents(glm::dvec3& eye, glm::dvec3& center) const;

  std::shared_ptr<nvutils::CameraManipulator> m_camera;
  const terraingen::Terrain*                  m_terrain = nullptr;

  PlayerMode m_mode = PlayerMode::Fly;
  // ORDERING: the JSON config is applied to a fully-constructed but
  // *uninitialized* Player -- init() only runs once the terrain is ready, many
  // frames later (ForestElement::updateCamera).  Every setMode() branch needs
  // the camera, so a pre-init request is parked here and replayed by init().
  PlayerMode m_pendingMode    = PlayerMode::Fly;
  bool       m_hasPendingMode = false;
  // Same deferral, for the optional startup aircraft pose. See
  // setStartupAircraftPose().
  glm::dvec3 m_pendingAircraftPos     = {0.0, 0.0, 0.0};
  double     m_pendingAircraftYaw     = 0.0;
  bool       m_hasPendingAircraftPose = false;

  bool m_preventBelowGround      = true;
  bool m_restrictToTerrainBounds = true;
  bool m_isGrounded              = false;
  bool m_onSteepSlope            = false;  // Latched, with steepSlopeHysteresis of release margin
  // True while a preset transition or a recorded path owned the camera matrix,
  // so update() can react on the frame control comes back.
  bool       m_cameraWasExternallyDriven = false;
  bool       m_recordingOwnsCamera       = false;
  double     m_currentHeight             = 2.0;
  double     m_verticalSpeed             = 0.0;
  glm::dvec2 m_horizontalVelocity        = {0.0, 0.0};
  double     m_cameraInertia             = 0.0;
  glm::dvec2 m_smoothedMove              = {0.0, 0.0};
  glm::dvec2 m_smoothedLook              = {0.0, 0.0};
  double     m_smoothedAltitude          = 0.0;
  glm::dvec3 m_flyVelocity               = {0.0, 0.0, 0.0};

  // Walk-mode gait state.  m_gaitCameraOffset is what was last added to the
  // camera on top of the physics pose; it is subtracted back off at the top
  // of updateWalkMode so the physics never sees its own cosmetic offset.
  double m_gaitStepLag = 0.0;  // Meters the camera is currently behind the ground
  double m_gaitPhase   = 0.0;  // Stride cycle, radians; one stride = 2*pi
  // Unwrapped copy of m_gaitPhase, used only to detect footfalls. m_gaitPhase
  // is folded back into [0,2*pi) every stride, which destroys exactly the
  // information a crossing test needs; keeping a second accumulator is
  // cheaper and far less fragile than trying to detect the fold.
  double   m_gaitFootfallPhase = 0.0;
  uint32_t m_gaitFootfallCount = 0;    // footfalls so far: crossings of pi/2 + k*pi by m_gaitFootfallPhase
  double   m_gaitBlend         = 0.0;  // 0 = standing, 1 = walking at gaitFullSpeed
  // Seconds since ground contact was lost; reset on touchdown. Drives
  // kMinAirborneForLanding.
  double      m_airborneTime      = 0.0;
  AudioEvents m_audioEvents       = {};
  double      m_gaitPrevGroundY   = 0.0;
  double      m_gaitGroundSlope   = 0.0;  // Smoothed ground gradient, rise/run (see gaitSlopeTrendDistance)
  bool        m_gaitHasPrevGround = false;

  // See setGroundProbe(). Meters the tessellated surface sits above the
  // heightmap under the player; 0 until the first probe lands.
  double m_groundProbeBias = 0.0;

  // --- Ground-movement state --------------------------------------------
  bool m_groundMovementEnabled = false;
  // Pace latch, flipped by the Shift pulse. Starts at running so turning ground
  // movement on does not drop the player to a stroll they then have to cancel.
  bool m_running = true;

  // Probe heightfield, see setGroundProbeGrid(). Held as a vector so this
  // header does not have to pull in the shader I/O for one array bound.
  std::vector<float> m_probeGrid;
  uint32_t           m_probeGridSize   = 0;
  glm::dvec2         m_probeGridCenter = {0.0, 0.0};
  double             m_probeGridExtent = 0.0;
  bool               m_probeGridValid  = false;

  // Climb candidate, refreshed by applyGroundMovement every frame the player
  // is pushing into something mantle-able and cleared otherwise, so a jump
  // press only climbs while you are actually up against a ledge.
  bool m_climbCandidate = false;
  // True when the candidate came from a move the collision test actually
  // refused, as opposed to from the stationary look-probe. Only a refused move
  // may auto-mantle: the look-probe fires whenever the player happens to be
  // facing a low rock, and auto-mantling off that would climb things they were
  // merely looking at. A jump press accepts either.
  bool m_climbCandidateBlocking = false;
  // Landing impact. m_landingPhase is a normalized critically damped spring
  // that peaks at -1 on impact and settles to 0; the two amplitudes below scale
  // it into a knee bend and a head tilt. m_landingTiltApplied is what was last
  // added to the look target, stripped back off next frame the way the gait
  // offset is.
  double m_landingPhase       = 0.0;
  double m_landingPhaseVel    = 0.0;
  double m_landingDipAmp      = 0.0;
  double m_landingTiltAmp     = 0.0;
  double m_landingTiltApplied = 0.0;

  // m_blockedRise / m_blockedSlide are diagnostics only, see GroundDebug.
  double     m_blockedRise        = 0.0;
  bool       m_blockedSlide       = false;
  double     m_climbCooldown      = 0.0;  // Seconds left of config.climbAutoCooldown
  glm::dvec3 m_climbCandidateEnd  = {0.0, 0.0, 0.0};
  double     m_climbCandidateRise = 0.0;

  // Trunk collision state. m_nearbyTrunks holds (x, z, radius) for every trunk
  // within config.trunkSearchRadius of m_trunkCacheCenter.
  const forestgen::Forest* m_forest = nullptr;
  std::vector<float>       m_trunkRadiusPerUniquePlant;
  bool                     m_trunkRadiiBuilt = false;
  std::vector<glm::dvec3>  m_nearbyTrunks;
  glm::dvec2               m_trunkCacheCenter = {0.0, 0.0};
  bool                     m_trunkCacheValid  = false;

  // Active mantle. Physics is suspended for its duration and the eye is driven
  // along the curve in updateClimb().
  bool       m_climbActive   = false;
  double     m_climbT        = 0.0;
  double     m_climbDuration = 0.0;
  double     m_climbRise     = 0.0;
  glm::dvec3 m_climbStart    = {0.0, 0.0, 0.0};
  glm::dvec3 m_climbEnd      = {0.0, 0.0, 0.0};
  glm::dvec3 m_climbRight    = {1.0, 0.0, 0.0};

  glm::dvec3 m_gaitCameraOffset = {0.0, 0.0, 0.0};

  // Aircraft subsystem
  Aircraft m_aircraft;
};
