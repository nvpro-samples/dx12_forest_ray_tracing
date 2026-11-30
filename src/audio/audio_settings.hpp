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

// Scene audio settings, shared by the config parser and AudioSystem.
// Config::loadFromFile resolves clip paths relative to the .nvforest file;
// AudioSystem receives absolute paths. package.py copies the referenced clips.

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "shaders/terrain/terrain_type_defs.h"  // TERRAIN_TYPE_COUNT (= terraingen::eTerrainTypeCount)

namespace audio {

// Mixer buses. One slider per bus in the Quick controls panel, and one gain
// applied to every voice routed through it. eBusCount is the array bound, not a bus.
enum Bus : uint32_t
{
  eBusAmbience = 0,  // wind bed, canopy, birds
  eBusFootsteps,     // footfalls, by terrain type
  eBusPlayer,        // jump / land / climb effort
  eBusAircraft,      // the procedural ion drive
  eBusSpell,         // cast and impact
  eBusCount
};

inline constexpr const char* kBusNames[eBusCount] = {"Ambience", "Footsteps", "Player", "Aircraft", "Spell"};

// Default per-bus gains, linear. The ambience beds are distant field
// recordings with far less energy than a close-mic'd footstep, so an
// equal-looking slider position is nowhere near an equal-sounding level.
inline constexpr float kDefaultBusVolume[eBusCount] = {0.85f, 0.8f, 0.7f, 0.5f, 0.8f};
inline constexpr float kDefaultMasterVolume         = 0.7f;
// Wind speed, m/s, treated as a strong breeze: ForestElement normalizes the
// scene wind by it for AudioSystem::setWindState (clamped to 1), and the ion
// drive scales it back, so the drive hears at most this speed.
inline constexpr float kStrongWindMps = 12.0f;
// Lower bound of SpellSettings::rushMinDistance: the falloff divides by it.
inline constexpr float kMinRushDistance = 0.01f;

// Variants of one sound, chosen randomly without immediate repetition.
// Pitch varies within [1-pitchJitter, 1+pitchJitter]. Distinct sounds use separate sets.
struct ClipSet
{
  std::vector<std::string> files;                // absolute paths, resolved at load
  float                    volume      = 1.0f;   // linear, on top of the bus gain
  float                    pitchJitter = 0.06f;  // +/- fraction; 0 disables

  // Positive values play a window from a random position; zero plays the full clip.
  // Fades avoid clicks at window boundaries.
  float sliceSeconds = 0.0f;
  float fadeSeconds  = 0.08f;

  // Positive values override fadeSeconds as a fraction of the window.
  // The two fades are clamped so they cannot overlap.
  float fadeFraction = 0.0f;

  // Start windows at detected onsets (AudioSystem::analyzeClip), avoiding gaps
  // between events in recordings such as footsteps. Requires sliceSeconds > 0.
  bool onsetAligned = false;

  // Select the strongest onset instead of a random one when onsetAligned is set.
  bool onsetStrongest = false;

  // Target peak amplitude in [0,1]; zero preserves the authored level.
  // Peak normalization limits clipping; the runtime mixer has no limiter.
  float normalizePeak = 0.0f;

  // Distance attenuation for this set, in meters (inverse model): full level
  // within minDistance, falling as minDistance / distance beyond it, and held
  // from maxDistance on. A spell impact hundreds of meters downrange needs a
  // larger minDistance to be heard; a larger maxDistance makes it quieter.
  float minDistance = 1.5f;
  float maxDistance = 220.0f;

  bool empty() const { return files.empty(); }
};

// Indexed by terraingen::TerrainType. Missing sets use defaultSteps;
// an empty default leaves that terrain type silent.
struct FootstepSettings
{
  std::array<ClipSet, TERRAIN_TYPE_COUNT>            byTerrainType = {};
  ClipSet                                            defaultSteps  = {};

  // Gain and pitch at full crouch, interpolated by Player's crouchAmount.
  float crouchGain  = 0.35f;
  float crouchPitch = 0.9f;

  // Selected by baked water depth, independently of the terrain's material class.
  ClipSet waterShallow = {};
  ClipSet waterDeep    = {};

  // Below onset, play the terrain set. Between onset and deep, cross-fade water sets.
  float waterOnsetDepth = 0.02f;  // meters
  float waterDeepDepth  = 0.40f;  // meters
};

// The procedural ion drive. No clip: the sustained part of the aircraft is
// synthesized (see audio_ion_drive.hpp for why), and these are its knobs.
struct IonDriveSettings
{
  bool enabled = true;
  // Number of drive units, and how far apart in frequency they sit. Three
  // detuned bands beating against each other is what makes a craft sound
  // large; see IonDriveSource::driveCount.
  uint32_t driveCount = 3;
  float    detune     = 0.16f;
  // Band-pass corners at idle and full throttle; increased load broadens the band.
  float idleLowCutHz  = 45.0f;
  float idleHighCutHz = 260.0f;
  float fullLowCutHz  = 28.0f;
  float fullHighCutHz = 1400.0f;
  // Linear gain at zero and full drive load. The load never drops below
  // Aircraft::kHoverDriveLoad (0.45), so a hover plays 45% of the way from
  // idleGain to fullGain.
  float idleGain = 0.28f;
  float fullGain = 0.7f;
  // Depth of the amplitude pulse. Its rate is not configured here: it is
  // Aircraft::config.downwashFrequency. See AudioSystem::submitAircraft.
  float pulseDepth = 0.25f;

  // Gust response: each drive wanders independently (unlike the shared pulse
  // above), so a hover does not sound like a held pad. Driven by AIRSPEED (own
  // motion plus scene wind), not wind alone, and floored at rest because a
  // hovering craft recirculates its own downwash.
  float gustDepth = 0.6f;
  // Hz of the wander. Slow: this is weather, not vibrato.
  float gustRateHz = 0.3f;
  // Seconds for gain and cutoff to chase a throttle change. Long enough that
  // stick jitter does not chirp, short enough that a hard climb is audible as
  // it happens.
  float responseTime = 0.25f;
  // Distance attenuation, meters.
  float minDistance = 8.0f;
  float maxDistance = 900.0f;
};

// Ambient beds. Each is a single looping clip whose gain is driven from live
// scene state rather than being constant -- see AudioSystem::update.
struct AmbienceSettings
{
  // Bird calls fade with height above terrain and stop at birdSilentHeight.
  float birdFullHeight   = 40.0f;   // meters above ground; at or below this, full volume
  float birdSilentHeight = 160.0f;  // above this, no calls at all

  // Wind gain follows absolute altitude, so ridges remain windy near ground level.
  // Interpolate between the base and reference altitudes.
  float windAltitudeBase      = 0.0f;    // meters of absolute altitude where the ramp starts
  float windAltitudeReference = 600.0f;  // meters of absolute altitude for the full boost
  float windGroundGain        = 1.0f;    // gain multiplier at and below the base
  float windAltitudeBoost     = 1.8f;    // gain multiplier at and above the reference

  // Floor under the wind bed, as a fraction of its configured volume, so a calm
  // scene keeps some ambience no matter what the wind solver reports.
  float windFloor = 0.45f;

  // Minimum final wind-bed gain, after wind strength, altitude, gusting and downwash.
  float windMinGain = 0.38f;

  // Sample a ring around the listener so narrow paths retain nearby canopy ambience.
  float canopySampleRadius = 22.0f;  // meters
  // Weight given to the point underfoot versus the ring around it. Low: a
  // clearing you are standing in is mostly defined by its edges.
  float canopyCenterWeight = 0.25f;
  // Seconds for the canopy estimate to follow a change. Walking out of the
  // trees is a transition, not a switch, and the terrain classes have hard
  // edges that would otherwise step audibly.
  float canopySmoothTime = 1.5f;

  // Gust envelopes use the wind simulation's turbulence parameters and two
  // different rates to avoid an audible repeating period.
  float gustDepth     = 0.45f;  // fraction of the bed's gain the gusting swings over
  float gustRateScale = 1.0f;   // multiplies the rate derived from turbulenceScale

  // How much a nearby aircraft's downwash lifts the local wind. The craft
  // visibly flattens the grass underneath it; this is that, heard.
  float downwashWindGain   = 0.9f;
  float downwashWindRadius = 70.0f;  // meters

  // Gain transition duration; startup uses the shorter bedStartFadeSeconds ramp.
  float bedFadeSeconds      = 1.2f;
  float bedStartFadeSeconds = 0.35f;

  // Start each bed at a random point in its recording rather than at frame
  // zero. Field recordings routinely open with a few seconds of near-silence
  // before the take settles, which reads as the wind taking its time to
  // arrive; and starting two beds at their file start every single run makes
  // every session open identically.
  bool bedRandomStart = true;

  ClipSet windBed;     // gain follows WindDx12 globalWindStrength
  ClipSet canopyFar;   // gain follows canopy enclosure (see ForestElement::updateAudio)
  ClipSet leavesNear;  // one-shots, triggered by movement through vegetation
  ClipSet birds;       // one-shots at random points around the listener
  // Birds fire on a random interval inside this range, at a random point on a
  // ring around the listener. Nothing tracks individual birds: at forest
  // scale the illusion is carried entirely by direction and spacing.
  float birdMinInterval = 6.0f;
  float birdMaxInterval = 24.0f;
  float birdMinRadius   = 8.0f;
  float birdMaxRadius   = 45.0f;
  float birdMinHeight   = 3.0f;  // meters above the ground
  float birdMaxHeight   = 18.0f;
  // Birds go quiet at night. Hours, on the same [0,24] clock as the
  // environment's timeOfDay; outside the window the interval is stretched
  // (see kNightBirdIntervalScale) rather than silenced outright, so a night
  // walk is not sterile.
  float birdDawnHour = 4.5f;
  float birdDuskHour = 20.5f;
};

struct PlayerSettings
{
  ClipSet jump;       // takeoff grunt
  ClipSet land;       // soft landing
  ClipSet landHeavy;  // hard landing; selected on impact speed
  ClipSet climb;      // mantle effort
  // Vocal effort on a landing hard enough to hurt. Separate from `land` and
  // `landHeavy`, which are the impact of body on ground: this is the person
  // reacting to it, and both should be heard on a bad landing.
  ClipSet landGrunt;
  // Drop height, METERS, above which landGrunt fires. Height rather than
  // impact speed because it is the quantity anyone actually has an intuition
  // for, and because the conversion depends on Player::config.gravity, which
  // is 35 here rather than 9.81.
  float gruntFallHeight = 3.0f;
  // Vertical speed (m/s, magnitude) at touchdown above which landHeavy
  // replaces land. About half a meter of drop at the player's gravity (35 m/s^2).
  float heavyLandingSpeed = 6.0f;
};

// Downhill sliding plays overlapping clip windows; increasing speed increases
// grain density as well as gain.
struct SlideSettings
{
  bool enabled = true;
  // Onset-aligned grains per terrain type, with defaultClips as the fallback.
  // Empty terrain and default sets leave the slide silent.
  std::array<ClipSet, TERRAIN_TYPE_COUNT>            byTerrainType = {};
  ClipSet                                            defaultClips  = {};
  // Windows per second, at a crawl and at full speed. Density is most of what
  // separates a slow scrape from a fast one.
  float grainRateIdle = 7.0f;
  float grainRateFull = 20.0f;
  // Gain at a crawl and at full speed, on top of the ClipSet volume.
  float idleGain = 0.35f;
  float fullGain = 1.0f;
  // Slide speed, m/s, at which the scrape is at full tilt. Player::config
  // slideSpeed is 5 m/s by default and horizontal velocity adds to it.
  float speedReference = 6.0f;
};

struct SpellSettings
{
  ClipSet cast;    // understated: this fires as often as the player presses F
  ClipSet impact;  // wooshy explosion on ground contact
  // Generated air rush follows projectile speed without a looping seam.
  // Gain applies after band-energy compensation; 1.0 is roughly full scale.
  float rushVolume = 0.28f;
  // Custom gain = (minDistance / max(d, minDistance)) ^ falloffPower.
  // The engine attenuation is neutral (zero rolloff) so the falloff is not applied twice; panning and
  // doppler stay on.
  float rushMinDistance = 12.0f;
  // Above 1 falls off faster than inverse distance. A small object should stop
  // being an event quickly.
  float rushFalloffPower = 1.6f;
  // Band at rest and at full speed. Brighter and wider than the aircraft's: a
  // half-meter ball tearing through air is broadband, where a drive is a
  // resonant cavity.
  float rushLowCutIdleHz  = 380.0f;
  float rushHighCutIdleHz = 2200.0f;
  float rushLowCutFullHz  = 280.0f;
  float rushHighCutFullHz = 9000.0f;
  // Seconds for the band and gain to follow a speed change.
  float rushResponse = 0.12f;

  // Distance over which the rush is faded out by hand, on top of the
  // attenuation curve.
  //
  // A main spell gets no gravity, so fired level it flies straight for its full
  // 30-second lifetime -- roughly 1.5 km. Physically the sound should follow
  // it; dramatically, a rush that is still going twenty seconds after the shot
  // reads as a stuck note. This ends it at a distance the player can still
  // believe.
  float rushFadeStart = 160.0f;
  float rushFadeEnd   = 420.0f;

  // Seconds after launch at which the rush is gone, regardless of distance.
  // Zero disables the age fade and leaves distance as the only control.
  //
  // Distance alone is not enough. A spell lasts 30 s and travels in a straight
  // line, so with several in the air a few seconds of firing leaves a wall of
  // rush behind for half a minute. Beyond the first few seconds the projectile
  // is far away and has stopped being interesting; the rush is about the
  // launch and the pass-by, not about the whole flight.
  float rushMaxAge  = 5.0f;
  float rushAgeFade = 1.2f;  // seconds of fade-out ending at rushMaxAge
  // Voices for it. A spell lasts up to 30 s and F is not rate-limited, so
  // without a cap a determined player can have dozens in the air.
  uint32_t maxRushVoices = 6;

  // The rush is driven by the projectile's SPEED, not played flat.
  //
  // A half-meter ball at fifty meters a second does not hiss, it hurtles, and
  // the difference between those two words is mostly low-frequency energy and
  // level. Speed widens the band and lifts the gain, so a fast spell tears past
  // and a slow one only sighs.
  //
  // This is separate from doppler, which miniaudio applies from the velocity
  // vector -- that is the pitch bend as it passes, this is the character of the
  // sound at a given speed.
  float rushSpeedReference = 50.0f;  // m/s at which the rush is at full tilt
  float rushIdleGain       = 0.25f;  // fraction of the rush volume at zero speed
  // Impact gain scales with the projectile's speed at contact, normalized by
  // this. At or above it the explosion is at full volume.
  float impactReferenceSpeed = 60.0f;

  // A spell cast from the aircraft starts wherever the craft is, which in the
  // detached and orbit camera modes is a long way from the listener -- and
  // even in chase view it is further off than a spell cast on foot. Both the
  // gain and the near field (aircraftCastMinDistance) are lifted so the cast is
  // still an event rather than a rumor.
  ClipSet aircraftCast;  // falls back to `cast` when empty
  float   aircraftCastGain = 3.0f;
  // BOTH ends of the attenuation curve matter here, and the min is the one
  // that bites. miniaudio's inverse model is gain = min / (min + (d - min)),
  // so a 2 m minDistance is already down 14 dB at ten meters however much
  // gain is piled on top. A weapon on a large craft has to hold full level
  // across its whole near field, so the min is tens of meters, not two.
  float aircraftCastMinDistance = 45.0f;
  float aircraftCastMaxDistance = 1500.0f;
};

struct Settings
{
  bool enabled = true;
  // Master and per-bus gains. UI-mediated, so these are the only fields the
  // `audio` config section round-trips on save.
  float                        masterVolume = kDefaultMasterVolume;
  std::array<float, eBusCount> busVolume    = {kDefaultBusVolume[0], kDefaultBusVolume[1], kDefaultBusVolume[2],
                                               kDefaultBusVolume[3], kDefaultBusVolume[4]};

  FootstepSettings footsteps;
  AmbienceSettings ambience;
  PlayerSettings   player;
  SpellSettings    spell;
  SlideSettings    slide;
  IonDriveSettings ionDrive;

  // Doppler on the one-shots and the spell rush voices; 0 disables it. The
  // aircraft drives are generators that bypass the resampler, so they carry
  // none. Propagation delay is not modeled.
  float dopplerFactor = 1.0f;

  // True when the config named at least one clip. An `audio` section that
  // resolves to nothing at all is a content error worth logging once, not a
  // reason to fail the load.
  //
  // Defined in this header (below, after forEachClipSet) rather than in
  // audio_system.cpp because that translation unit is not built when
  // DXFOREST_ENABLE_AUDIO is off, and this header is.
  bool hasAnyClip() const;
};

// Visits every ClipSet in `settings`, in the order AudioSystem::init decodes
// them. init loads through this and hasAnyClip() looks through this, so a set
// added to Settings is seen by both or by neither -- the two cannot disagree
// about what counts as a clip. `SettingsT` is Settings or const Settings; `f`
// receives the matching ClipSet reference.
template <typename SettingsT, typename F>
void forEachClipSet(SettingsT& settings, F&& f)
{
  f(settings.footsteps.defaultSteps);
  for(auto& set : settings.footsteps.byTerrainType)
    f(set);
  f(settings.footsteps.waterShallow);
  f(settings.footsteps.waterDeep);
  f(settings.ambience.windBed);
  f(settings.ambience.canopyFar);
  f(settings.ambience.leavesNear);
  f(settings.ambience.birds);
  f(settings.player.jump);
  f(settings.player.land);
  f(settings.player.landHeavy);
  f(settings.player.climb);
  f(settings.player.landGrunt);
  f(settings.slide.defaultClips);
  for(auto& set : settings.slide.byTerrainType)
    f(set);
  f(settings.spell.cast);
  f(settings.spell.impact);
  f(settings.spell.aircraftCast);
}

inline bool Settings::hasAnyClip() const
{
  bool any = false;
  forEachClipSet(*this, [&any](const ClipSet& set) { any = any || !set.empty(); });
  return any;
}

}  // namespace audio
