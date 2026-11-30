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

// Owns the audio device, bus groups, decoded clips and bounded voice pools.
// ForestElement drives it once per frame on the application thread; miniaudio
// runs the mixer on its own thread. Teardown releases voices before their
// shared clip data, bus groups and engine.
//
// Clips are decoded into silent prototypes. One-shot voices share that PCM;
// wind/canopy beds loop. Aircraft drives and spell rush use generated audio.
// Missing clips or an unavailable device leave rendering unaffected.
//
// ForestElement skips initialization during playback, PNG-dump and bench sessions.
// Video capture records images only, without audio.

#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <unordered_map>
#include <vector>

#include <glm/glm.hpp>

#include "audio_settings.hpp"

struct ma_engine;
struct ma_sound;
// NOTE: miniaudio defines ma_sound_group as a TYPEDEF of ma_sound, not as a
// type of its own, so it cannot be forward-declared. The bus array below is
// therefore ma_sound*, which is what a group actually is.

namespace audio {

struct IonDriveSource;

// Night-time bird interval multiplier. Not silence: a forest at night still
// has the odd call, and cutting to nothing reads as the audio having broken.
inline constexpr float kNightBirdIntervalScale = 8.0f;

// Simultaneous generated aircraft drives, given to the nearest submitted craft
// (the flown one included; see endAircraftFrame). The pool holds as many spare
// voices, so a craft that takes over a drive gets a silent voice while the
// drives it replaces fade out (a stopped voice is not mixed). Four is a
// judgment call: past that they overlap into undifferentiated noise, and each
// one costs a full filter chain per drive unit on the audio thread.
inline constexpr size_t kMaxIonVoices = 4;

// Upper bound on SpellSettings::maxRushVoices, which comes from the config.
inline constexpr uint32_t kMaxRushVoices = 32;

// Simultaneous one-shot voices. Footsteps at a run are ~2/s and clips are
// under a second, so this is roughly an order of magnitude of headroom.
// Finished voices are freed on every update; a trigger that finds no free
// slot is dropped rather than growing the pool mid-frame.
inline constexpr size_t kMaxOneShotVoices = 48;

class AudioSystem
{
public:
  AudioSystem();
  ~AudioSystem();

  AudioSystem(const AudioSystem&)            = delete;
  AudioSystem& operator=(const AudioSystem&) = delete;

  // Opens the device and decodes configured clips. Returns false when disabled,
  // no sources are configured, or the device cannot open. Individual unavailable
  // clips are skipped; statusMessage() describes missing or unsupported files.
  // `noDevice` builds the engine without an output device (stereo, 48 kHz) for
  // offline tests: nothing plays until renderOffline mixes frames, and the
  // engine clock advances only with them.
  bool init(const Settings& settings, bool noDevice = false);
  void deinit();

  // With a `noDevice` engine: mixes `frameCount` stereo frames into
  // `interleaved` (two floats per frame). Returns the frames mixed; 0 with a
  // device, whose thread does the mixing.
  uint64_t renderOffline(float* interleaved, uint64_t frameCount);

  // True once the engine exists (with a device, or a `noDevice` one). Playback
  // and device operations are skipped while inactive; setters may retain state.
  bool isActive() const { return m_engine != nullptr; }
  // True when the drive voices exist: init creates them only when the scene
  // enables the ion drive.
  bool hasIonDriveVoices() const { return !m_ionVoices.empty(); }

  // ---- Per-frame ---------------------------------------------------------

  // Listener pose, in world space. `velocity` drives doppler and should be
  // the camera's own velocity (meters/second), not the player's input.
  void setListener(const glm::vec3& position, const glm::vec3& forward, const glm::vec3& up, const glm::vec3& velocity);

  // Advances the ambience state machine (bed gains, bird scheduling), reaps
  // finished voices, arms the slice fade-outs, settles the mute fades and
  // starts / stops the aircraft drives. `timeOfDayHours` is the environment
  // clock, used only to thin the birds at night.
  void update(float deltaTime, float timeOfDayHours);

  // ---- Events ------------------------------------------------------------

  // A footfall. `terrainType` is a terraingen::TerrainType; out-of-range
  // values and types with no configured clips fall back to the default set.
  // `intensity` in [0,1] scales gain -- a walk is not a run.
  // `crouchAmount` in [0,1] softens the step towards
  // FootstepSettings::crouchGain / crouchPitch.
  // `waterDepth` is meters of standing water under the foot, from
  // Terrain::standingWaterDepthAt. Zero on dry ground.
  void playFootstep(uint32_t terrainType, float waterDepth, float intensity, float crouchAmount, const glm::vec3& position);

  void playJump(const glm::vec3& position);
  // `impactSpeed` is the magnitude of the vertical speed at touchdown; it
  // both selects between the light and heavy clip and scales the gain.
  // `fallHeight` is the drop that produced it, in meters, and decides whether
  // the player also grunts -- see PlayerSettings::gruntFallHeight.
  void playLanding(float impactSpeed, float fallHeight, const glm::vec3& position);
  void playClimb(const glm::vec3& position);

  // Forced downhill slide on steep ground. A LEVEL, not an event: call every
  // frame with `active` false when the player is not sliding; grains already
  // playing finish on their own fades. `speed` is how fast they are being
  // carried, in m/s.
  void setSliding(bool active, float speed, uint32_t terrainType, const glm::vec3& position);
  // Vegetation brushing past. Rate-limited internally, so movement code can
  // call it every frame it is in contact without thinking about it.
  //
  // `intensity` is how much foliage is actually in the way, 0 to 1: pushing
  // through a thicket should not sound like clipping the edge of a bush.
  void playLeafBrush(const glm::vec3& position, float intensity);

  // `fromAircraft` lifts the gain and the near field (minDistance): the craft is
  // far from the listener in every camera mode, and further still in the
  // detached ones.
  void playSpellCast(const glm::vec3& position, bool fromAircraft);

  // Projectiles in flight, submitted per frame in the same shape as the
  // aircraft drives: begin, submit each, end. Nearest get a looping rush
  // voice; the rest are silent. `spellId` names the spell from frame to frame:
  // a spell keeps its voice while it stays among the nearest.
  void beginSpellFrame();
  void submitSpellInFlight(uint32_t spellId, const glm::vec3& position, const glm::vec3& velocity, float age);
  void endSpellFrame();

  // `impactSpeed` is the projectile's speed at contact; see
  // SpellSettings::impactReferenceSpeed.
  void playSpellImpact(const glm::vec3& position, float impactSpeed);

  // ---- Continuous state --------------------------------------------------

  // Aircraft drives, submitted per frame.
  //
  // Call beginAircraftFrame(), then submitAircraft() once for every craft in
  // the world -- the one the player is flying and every fleet member alike --
  // then endAircraftFrame(). The nearest kMaxIonVoices get a generator voice
  // and the rest stay silent, which is why this is a submit-then-resolve pass
  // rather than a setter: which craft deserve a voice is not knowable until
  // they have all been seen.
  //
  // `craftId` names the craft from frame to frame (any number unique to it): a
  // craft keeps its voice while it stays among the nearest.
  //
  // `load` is Aircraft::getDriveLoad(); `downwashFrequencyHz` comes straight
  // from Aircraft::config.downwashFrequency (the pulse rate; the downwash wind
  // itself does not pulse).
  // Submitting nothing is fine and fades every drive out.
  void beginAircraftFrame();
  void submitAircraft(uint32_t craftId, const glm::vec3& position, const glm::vec3& velocity, float load, float downwashFrequencyHz);
  void endAircraftFrame();

  // `windStrength` is WindDx12's globalWindStrength normalized to [0,1];
  // `canopyDensity` in [0,1] is how enclosed the listener is (0 = clearing).
  void setWindState(float windStrength, float canopyDensity);

  // The scene's audio gust parameters, stored on WindDx12::WindParams (no
  // shader reads them): rate and depth of the gust envelope on the bed.
  void setWindField(float turbulenceScale, float turbulenceStrength);

  // Extra local wind from a nearby aircraft's downwash, [0,1]. Additive on top
  // of the scene wind; the craft flattens the grass underneath it and this is
  // that, heard.
  void setDownwashWind(float amount);

  // Where the listener is vertically. `heightAboveGround` fades the birds out
  // as you climb away from the forest floor; `absoluteAltitude` (world Y)
  // drives the wind bed up as you gain height. Both in meters.
  void setListenerAltitude(float heightAboveGround, float absoluteAltitude);

  // ---- UI ----------------------------------------------------------------

  // Live settings. The Quick controls and Advanced panels edit them through here; bus
  // volume edits are followed by applyVolumes(), and everything else is read
  // as it is used.
  Settings&       settings() { return m_settings; }
  const Settings& settings() const { return m_settings; }
  void            applyVolumes();

  // Master mute, for the toolbar. Kept separate from masterVolume so muting
  // and unmuting does not lose the level the user had dialed in.
  void setMuted(bool muted);
  bool isMuted() const { return m_muted; }

  // Silences the buses like the mute, while the window is minimized: the
  // per-frame update that fades the generators does not run then.
  void setSuspended(bool suspended);
  bool isSuspended() const { return m_suspended; }

  // Diagnostics for the Advanced panel: what actually loaded.
  uint32_t loadedClipCount() const { return m_loadedClipCount; }
  // Live bed state, so "I cannot hear the wind" is a number rather than an
  // argument. `gain` is what is currently on the voice, before the bus.
  struct BedDebug
  {
    bool  valid      = false;
    float gain       = 0.0f;
    float clipVolume = 0.0f;
  };
  BedDebug windBedDebug() const { return {m_windBed.valid, m_windBed.currentGain, m_windBed.clipVolume}; }
  BedDebug canopyBedDebug() const { return {m_canopyBed.valid, m_canopyBed.currentGain, m_canopyBed.clipVolume}; }
  float    windStrengthDebug() const { return m_windStrength; }
  // Nearest in-flight projectile: distance in meters and the gain actually
  // handed to its generator (0 when it has no voice). -1 when nothing is in
  // flight.
  float    rushDistanceDebug() const { return m_rushDebugDistance; }
  float    rushGainDebug() const { return m_rushDebugGain; }
  bool     slidingDebug() const { return m_sliding; }
  float    slideSpeedDebug() const { return m_slideSpeed; }
  uint32_t slideGrainsDebug() const { return m_slideGrains; }
  float    canopyDensityDebug() const { return m_canopyDensity; }
  float    heightAboveGroundDebug() const { return m_heightAboveGround; }
  uint32_t activeVoiceCount() const;
  // Non-empty when init() failed or clips were skipped; shown in the UI so a
  // silent demo has a visible reason.
  const std::string& statusMessage() const { return m_status; }

private:
  // A decoded clip, kept silent and never started. Triggers copy it.
  struct Prototype
  {
    ma_sound* sound = nullptr;
    bool      valid = false;
    // Measured at load by analyzeClip(). `peak` drives ClipSet::normalizePeak;
    // both are logged for quiet clips so a clip that is quiet because it was
    // recorded quietly is distinguishable from one that is quiet because the
    // mix says so.
    float peak = 0.0f;
    float rms  = 0.0f;
    // Share of the clip's energy below roughly 120 Hz. A footstep has nothing
    // useful down there, and peak normalization lifts it along with everything
    // else, so a field recording with a stream or wind under it arrives as a
    // boom under each step.
    float lowFraction = 0.0f;
    // Frame offsets of detected transients, filled by analyzeClip() only for
    // clips referenced by an onset-aligned ClipSet. Empty otherwise.
    std::vector<uint64_t> onsets;
    // Flux magnitude at each onset, parallel to `onsets`. Only used to find
    // the strongest one; see ClipSet::onsetStrongest.
    std::vector<float> onsetStrength;
    uint64_t           lengthInFrames = 0;
  };

  // A playing one-shot.
  struct Voice
  {
    ma_sound* sound  = nullptr;
    bool      active = false;
    // A slice's fade-out (engine frames), armed by armSliceFadeOuts once the
    // fade-in has ended: miniaudio keeps one pending fade per sound. The stop
    // time itself is set at trigger time. sliceFadeOutFrames 0 = nothing pending.
    uint64_t sliceStopAt        = 0;
    uint64_t sliceFadeInFrames  = 0;
    uint64_t sliceFadeOutFrames = 0;
  };

  // A looping bed.
  struct Bed
  {
    ma_sound* sound = nullptr;
    bool      valid = false;
    // The ClipSet (in m_settings) and its decoded prototype. Beds are never
    // retriggered, so the set's volume and peak normalization are applied
    // every update rather than at play time; clipVolume is that factor.
    const ClipSet*   set         = nullptr;
    const Prototype* proto       = nullptr;
    float            clipVolume  = 1.0f;
    float            targetGain  = 0.0f;
    float            currentGain = 0.0f;
    // The first ramp after start uses the shorter fade; see
    // AmbienceSettings::bedStartFadeSeconds.
    bool hasFadedIn = false;
  };

  // Decode a supported file once per path. Failed loads are cached as invalid
  // prototypes so repeated references do not retry filesystem access or decoding.
  Prototype* acquirePrototype(const std::string& path);
  void       loadClipSet(const ClipSet& set);

  // Find the transients in an already-decoded clip, so a long continuous
  // recording can be triggered as individual hits. Decodes the file a second
  // time (mono, engine rate) rather than reading the prototype's own buffer:
  // the prototype's cursor belongs to miniaudio and walking it here would be
  // both fiddly and easy to get wrong under a format the decoder chose.
  //
  // Cheap enough to do at load: a minute of audio is a few million samples
  // and one pass of an RMS envelope.
  void analyzeClip(Prototype& proto, const std::string& path, bool wantOnsets);

  // Gain multiplier that brings `proto` to the set's target peak, or 1 when
  // normalization is off or the clip is silent.
  static float normalizationGain(const ClipSet& set, const Prototype& proto);

  // Pick a clip from `set` (avoiding an immediate repeat), copy it into a
  // free voice, position it and start it. `gain` multiplies the set's own
  // volume. Returns the index of the voice used, or -1 if the set is empty or
  // the pool is exhausted. `maxDistanceOverride` above zero replaces the set's
  // maxDistance (where the attenuation stops), for the handful of cases where
  // the same sound is heard from much further than usual.
  int32_t playClipSet(const ClipSet&   set,
                      Bus              bus,
                      const glm::vec3& position,
                      float            gain,
                      bool             spatialized,
                      float            maxDistanceOverride = 0.0f,
                      float            minDistanceOverride = 0.0f,
                      float            pitchScale          = 1.0f);

  // Narrows a voice, before it starts, to a window inside the recording;
  // armSliceFadeOuts schedules its fade-out.
  void applySliceWindow(Voice& voice, const ClipSet& set, const Prototype& proto, float pitch);
  void armSliceFadeOuts();

  bool startBed(Bed& bed, const ClipSet& set, Bus bus);
  void updateBed(Bed& bed, float deltaTime);
  void reapVoices();
  void updateBirds(float deltaTime, float timeOfDayHours);
  void updateIonDrive();

  Settings m_settings;

  ma_engine*                                 m_engine = nullptr;
  std::vector<ma_sound*>                     m_buses;  // groups, indexed by audio::Bus
  std::unordered_map<std::string, Prototype> m_prototypes;
  std::vector<Voice>                         m_voices;

  Bed m_windBed;
  Bed m_canopyBed;

  float m_heightAboveGround = 0.0f;
  float m_absoluteAltitude  = 0.0f;

  // Index into m_voices of the footstep currently sounding, or -1.
  //
  // Footsteps are the one category that must not overlap: they come from a
  // single pair of feet, so two at once is not a busier mix, it is a second
  // walker. Each new footfall stops the previous one.
  int32_t m_footstepVoice = -1;
  // Second footstep voice, used only while the two water sets cross-fade. One
  // footfall, two layers -- not two footfalls.
  int32_t m_footstepVoiceB = -1;

  // One generated drive. The source generates, the sound spatializes it.
  struct IonVoice
  {
    IonDriveSource* source = nullptr;
    ma_sound*       sound  = nullptr;
    bool            valid  = false;
    // What the resolve pass assigned this frame.
    bool  active  = false;
    float load    = 0.0f;
    float pulseHz = 5.0f;
    // Speed of the craft this voice was assigned, m/s. Feeds the gust
    // excitation; see updateIonDrive.
    float speed = 0.0f;
    // Band last sent to the generator. Held, not reset, when the voice goes
    // inactive -- see updateIonDrive.
    float lastLowCut  = 0.0f;
    float lastHighCut = 0.0f;
    // Gust depth last sent, held for the same reason and through the same fade.
    float lastGustDepth = 0.0f;
    // Tracks whether the ma_sound's own fade is currently up or down, so the
    // fade is issued once on each transition rather than every frame.
    bool audible = false;
    // Engine time at which the restart fade has run and the fader is set flat
    // (settleFader); 0 = nothing to settle.
    uint64_t fadeSettleAt = 0;
    // The craft (drives: submitAircraft's craftId) or spell (rush: spellId) the
    // voice follows; a drive keeps it through its stop fade, so its craft can
    // take the voice back.
    uint32_t ownerId = 0;
    // Drives: where the voice was last placed (its craft's position when last
    // voiced), i.e. where it fades out.
    glm::vec3 lastPosition{0.0f};
    // Rush voices: engine time and gain of the last release.
    uint64_t releasedAt   = 0;
    float    releasedGain = 0.0f;
  };
  std::vector<IonVoice> m_ionVoices;

  // Uninitializes and frees every voice in `voices`, then clears it.
  void uninitIonVoices(std::vector<IonVoice>& voices);

  // A craft submitted this frame, before voices are handed out.
  struct PendingCraft
  {
    uint32_t  id     = 0;
    bool      voiced = false;  // set by endAircraftFrame
    glm::vec3 position{0.0f};
    glm::vec3 velocity{0.0f};
    float     load       = 0.0f;
    float     pulseHz    = 5.0f;
    float     distanceSq = 0.0f;
  };
  std::vector<PendingCraft> m_pendingCraft;

  // Looping air rush on a projectile in flight. Same submit-then-resolve
  // shape as the drives, and for the same reason: how many spells are in the
  // air is not known until they have all been seen.
  // Generated, like the aircraft drives, so they reuse IonVoice (`load` holds
  // the rush gain; the band, gust, fade and position fields are the drives'
  // alone, releasedAt / releasedGain the rush's).
  std::vector<IonVoice> m_rushVoices;

  // Slide grains are ordinary one-shots out of the pool, fired on a timer
  // while the player is being carried downhill.
  bool  m_sliding    = false;
  float m_slideSpeed = 0.0f;
  float m_slideTimer = 0.0f;
  // Last frame's delta, stashed by update() so setSliding can schedule grains
  // without every caller having to pass it a second time.
  float m_lastDeltaTime = 0.0f;
  // Grains fired since the last slide started, for the Advanced readout: the
  // one number that says whether the event is reaching the audio system at
  // all.
  uint32_t m_slideGrains = 0;

  struct PendingSpell
  {
    uint32_t  id     = 0;
    bool      voiced = false;  // set by endSpellFrame
    glm::vec3 position{0.0f};
    glm::vec3 velocity{0.0f};
    float     speed      = 0.0f;
    float     age        = 0.0f;
    float     distanceSq = 0.0f;
    float     speedT     = 0.0f;  // endSpellFrame: speed over rushSpeedReference
    float     gain       = 0.0f;  // endSpellFrame: the rush gain
  };
  std::vector<PendingSpell> m_pendingSpells;
  float                     m_rushDebugDistance = -1.0f;
  float                     m_rushDebugGain     = 0.0f;

  // Ambience state.
  float m_windStrength       = 0.0f;
  float m_canopyDensity      = 0.0f;
  float m_turbulenceScale    = 0.1f;
  float m_turbulenceStrength = 0.5f;
  float m_downwashWind       = 0.0f;
  // Two mismatched gust oscillators; see AmbienceSettings::gustDepth.
  double m_gustPhaseA     = 0.0;
  double m_gustPhaseB     = 1.7;
  float  m_gustValue      = 1.0f;
  float  m_birdTimer      = 0.0f;
  float  m_leafBrushTimer = 0.0f;

  glm::vec3 m_listenerPos{0.0f};
  glm::vec3 m_listenerVelocity{0.0f};  // as handed to miniaudio (clampDopplerVelocity)

  // Index of the clip each ClipSet played last, so a re-roll can avoid it.
  // Keyed on the set's address: ClipSets live inside m_settings for the whole
  // run, so the pointer is stable.
  std::unordered_map<const ClipSet*, size_t> m_lastPicked;
  // Same idea one level down: which ONSET within the chosen file was used
  // last, for onset-aligned sets.
  std::unordered_map<const ClipSet*, size_t> m_lastOnset;

  std::mt19937 m_rng{0xA11D10u};

  // Fades every bus to the mute / suspend state (applyVolumes keeps the levels).
  void applySilence();
  // Sets the bus faders flat once applySilence's fade has run (see settleFader).
  void settleSilence();

  bool        m_muted           = false;
  bool        m_suspended       = false;
  uint64_t    m_silenceSettleAt = 0;  // engine time of settleSilence; 0 = settled
  uint32_t    m_loadedClipCount = 0;
  std::string m_status;
};

}  // namespace audio
