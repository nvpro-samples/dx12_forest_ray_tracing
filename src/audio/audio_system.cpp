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

#include "audio_system.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>

#include <glm/gtc/constants.hpp>
#include "nvutils/file_operations.hpp"
#include "nvutils/logger.hpp"

#include "audio_ion_drive.hpp"
#include "miniaudio.h"

namespace audio {

// Clip paths are native narrow strings; the log is UTF-8.
static std::string displayPath(const std::string& nativePath)
{
  return nvutils::utf8FromPath(std::filesystem::path(nativePath));
}

namespace {

// This build includes miniaudio's WAV, FLAC, and MP3 decoders.
// Reject unsupported containers before creating a voice.
bool isSupportedContainer(const std::filesystem::path& path)
{
  std::string ext = path.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
  return ext == ".wav" || ext == ".flac" || ext == ".mp3";
}

// Minimum seconds between vegetation brush one-shots. Movement code calls
// playLeafBrush every frame it is in contact.
constexpr float kLeafBrushInterval = 0.42f;

// NaN maps to 0 so it cannot reach the voice state.
float clamp01(float v)
{
  return !(v > 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
}

// Pick below count in one draw, excluding last when it is a valid index.
// last >= count selects from the full range for the first pick.
size_t pickAvoidingRepeat(size_t count, size_t last, std::mt19937& rng)
{
  if(count <= 1)
    return 0;

  std::uniform_int_distribution<size_t> pick(0, count - (last < count ? 2 : 1));
  size_t                                index = pick(rng);
  if(last < count && index >= last)
    ++index;
  return index;
}

}  // namespace

AudioSystem::AudioSystem() = default;

AudioSystem::~AudioSystem()
{
  deinit();
}

bool AudioSystem::init(const Settings& settings, bool noDevice)
{
  deinit();
  m_settings = settings;
  m_status.clear();

  if(!m_settings.enabled)
  {
    m_status = "Audio disabled by config";
    return false;
  }
  if(!m_settings.hasAnyClip() && !m_settings.ionDrive.enabled)
  {
    m_status = "No audio clips referenced by the scene config";
    LOGW("Audio: the config's `audio` section named no playable clips; running silent.\n");
    return false;
  }

  // Open the device. Failure here is entirely normal (no output device on a
  // build machine, a driver mid-update) and must not take the demo down.
  m_engine                = new ma_engine();
  ma_engine_config engCfg = ma_engine_config_init();
  engCfg.listenerCount    = 1;
  if(noDevice)
  {
    engCfg.noDevice   = MA_TRUE;
    engCfg.channels   = 2;
    engCfg.sampleRate = 48000;
  }
  if(ma_engine_init(&engCfg, m_engine) != MA_SUCCESS)
  {
    delete m_engine;
    m_engine = nullptr;
    m_status = "Could not open an audio device";
    LOGW("Audio: no output device could be opened; running silent.\n");
    return false;
  }

  // One group per bus, all children of the engine's implicit master.
  m_buses.resize(eBusCount, nullptr);
  for(uint32_t i = 0; i < eBusCount; ++i)
  {
    ma_sound_group* group = new ma_sound_group();
    if(ma_sound_group_init(m_engine, 0, nullptr, group) != MA_SUCCESS)
    {
      delete group;
      m_buses[i] = nullptr;
      LOGW("Audio: could not create the %s bus.\n", kBusNames[i]);
      continue;
    }
    m_buses[i] = group;
  }
  applySilence();

  m_voices.resize(kMaxOneShotVoices);

  // Decode everything up front. A footstep that has to hit the filesystem on
  // the frame the foot lands is a footstep that arrives late. forEachClipSet
  // is the one list of what a clip is; Settings::hasAnyClip walks the same one.
  forEachClipSet(m_settings, [this](const ClipSet& set) { loadClipSet(set); });
  // A clip that failed to load leaves its set, so a trigger picks among the clips
  // that play. An emptied set falls back where its trigger has a fallback (the
  // default steps or slide clips, the cast, the plain landing) and is silent
  // otherwise. The log names the missing files; a saved config keeps its lists.
  forEachClipSet(m_settings, [this](ClipSet& set) {
    set.files.erase(std::remove_if(set.files.begin(), set.files.end(),
                                   [this](const std::string& file) {
                                     auto it = m_prototypes.find(file);
                                     return it == m_prototypes.end() || !it->second.valid;
                                   }),
                    set.files.end());
  });

  startBed(m_windBed, m_settings.ambience.windBed, eBusAmbience);
  startBed(m_canopyBed, m_settings.ambience.canopyFar, eBusAmbience);

  // The generated drives. Built even when no aircraft is in the world: they
  // cost a few silent voices and remove a start-up hitch the first time the
  // player switches to Aircraft mode.
  if(m_settings.ionDrive.enabled)
  {
    m_ionVoices.resize(2 * kMaxIonVoices);
    for(IonVoice& voice : m_ionVoices)
    {
      voice.source = new IonDriveSource();
      if(voice.source->init(ma_engine_get_sample_rate(m_engine)) != MA_SUCCESS)
      {
        delete voice.source;
        voice.source = nullptr;
        continue;
      }
      voice.sound           = new ma_sound();
      const ma_uint32 flags = MA_SOUND_FLAG_NO_PITCH;  // pitch is meaningless on a generator
      if(ma_sound_init_from_data_source(m_engine, &voice.source->base, flags, m_buses[eBusAircraft], voice.sound) != MA_SUCCESS)
      {
        delete voice.sound;
        voice.sound = nullptr;
        voice.source->uninit();
        delete voice.source;
        voice.source = nullptr;
        LOGW("Audio: could not start an ion drive generator.\n");
        continue;
      }
      ma_sound_set_looping(voice.sound, MA_TRUE);
      ma_sound_set_spatialization_enabled(voice.sound, MA_TRUE);
      ma_sound_set_attenuation_model(voice.sound, ma_attenuation_model_inverse);
      ma_sound_set_min_distance(voice.sound, m_settings.ionDrive.minDistance);
      ma_sound_set_max_distance(voice.sound, m_settings.ionDrive.maxDistance);
      // No doppler: MA_SOUND_FLAG_NO_PITCH bypasses the resampler that applies it.
      // Deliberately NOT started here. A drive with no craft is not a silent
      // drive, it is no drive: updateIonDrive starts the voice on the frame a
      // craft is assigned to it and stops it again when the craft goes.
      voice.valid = true;
    }
  }

  // Rush voices for spells in flight. Generated rather than sampled -- see
  // SpellSettings::rushVolume for why a looped air recording could not work --
  // and built up front so casting never puts an init on the hot path.
  {
    // Clamped: each voice is a generator plus a sound, built up front.
    // One more than are voiced at a time, for the hand-over (see endSpellFrame).
    m_rushVoices.resize(std::clamp(m_settings.spell.maxRushVoices, 1u, kMaxRushVoices) + 1);
    for(IonVoice& voice : m_rushVoices)
    {
      voice.source = new IonDriveSource();
      if(voice.source->init(ma_engine_get_sample_rate(m_engine)) != MA_SUCCESS)
      {
        delete voice.source;
        voice.source = nullptr;
        continue;
      }
      voice.sound = new ma_sound();
      // Pitch deliberately NOT disabled here, unlike the aircraft drives:
      // doppler is applied as a pitch shift, and the bend as a projectile
      // passes is most of what sells its speed.
      if(ma_sound_init_from_data_source(m_engine, &voice.source->base, 0, m_buses[eBusSpell], voice.sound) != MA_SUCCESS)
      {
        delete voice.sound;
        voice.sound = nullptr;
        voice.source->uninit();
        delete voice.source;
        voice.source = nullptr;
        continue;
      }
      ma_sound_set_looping(voice.sound, MA_TRUE);
      ma_sound_set_spatialization_enabled(voice.sound, MA_TRUE);
      // No engine attenuation: the distance curve is computed by hand in
      // endSpellFrame so it can be predicted, tuned and read back. The inverse
      // model with zero rolloff has a gain of 1 at any distance and keeps the
      // spatializer running, so panning and doppler work
      // (ma_attenuation_model_none turns the whole spatializer off).
      ma_sound_set_attenuation_model(voice.sound, ma_attenuation_model_inverse);
      ma_sound_set_rolloff(voice.sound, 0.0f);
      ma_sound_set_doppler_factor(voice.sound, m_settings.dopplerFactor);
      ma_sound_start(voice.sound);
      voice.valid = true;
    }
  }

  // First bird between now and one interval away, rather than exactly one
  // interval: a fixed first call lands on the same second of every session.
  std::uniform_real_distribution<float> firstBird(0.0f, std::max(0.0f, m_settings.ambience.birdMaxInterval));
  m_birdTimer = firstBird(m_rng);

  LOGI("Audio: %u clips decoded across %u buses%s.\n", m_loadedClipCount, uint32_t(eBusCount),
       m_ionVoices.empty() ? "" : ", ion drives active");
  return true;
}

// Uninitializes and frees every voice, then empties the list. The init paths
// delete and null whatever failed to initialize, so a non-null sound or source
// here is always an initialized one.
void AudioSystem::uninitIonVoices(std::vector<IonVoice>& voices)
{
  for(IonVoice& voice : voices)
  {
    if(voice.sound)
    {
      ma_sound_uninit(voice.sound);
      delete voice.sound;
      voice.sound = nullptr;
    }
    if(voice.source)
    {
      voice.source->uninit();
      delete voice.source;
      voice.source = nullptr;
    }
    voice.valid = false;
  }
  voices.clear();
}

void AudioSystem::deinit()
{
  if(m_engine == nullptr)
  {
    // Still drop any half-built state from a failed init.
    m_prototypes.clear();
    m_voices.clear();
    m_buses.clear();
    return;
  }

  for(Voice& v : m_voices)
  {
    if(v.sound)
    {
      ma_sound_uninit(v.sound);
      delete v.sound;
      v.sound = nullptr;
    }
  }
  m_voices.clear();

  for(Bed* bed : {&m_windBed, &m_canopyBed})
  {
    if(bed->sound)
    {
      ma_sound_uninit(bed->sound);
      delete bed->sound;
      bed->sound = nullptr;
    }
    bed->valid = false;
  }

  uninitIonVoices(m_ionVoices);
  m_pendingCraft.clear();

  uninitIonVoices(m_rushVoices);
  m_pendingSpells.clear();

  for(auto& entry : m_prototypes)
  {
    if(entry.second.sound)
    {
      ma_sound_uninit(entry.second.sound);
      delete entry.second.sound;
      entry.second.sound = nullptr;
    }
  }
  m_prototypes.clear();

  for(ma_sound_group* group : m_buses)
  {
    if(group != nullptr)
    {
      ma_sound_group_uninit(group);
      delete group;
    }
  }
  m_buses.clear();

  ma_engine_uninit(m_engine);
  delete m_engine;
  m_engine          = nullptr;
  m_loadedClipCount = 0;
}

uint64_t AudioSystem::renderOffline(float* interleaved, uint64_t frameCount)
{
  if(m_engine == nullptr || ma_engine_get_device(m_engine) != nullptr)
    return 0;
  ma_uint64 framesRead = 0;
  ma_engine_read_pcm_frames(m_engine, interleaved, frameCount, &framesRead);
  return framesRead;
}

void AudioSystem::setMuted(bool muted)
{
  m_muted = muted;
  applySilence();
}

void AudioSystem::setSuspended(bool suspended)
{
  m_suspended = suspended;
  applySilence();
}

// Length of the fade that mutes or unmutes the mix: a step in the gain of a
// playing sound is a click.
static constexpr ma_uint64 kSilenceFadeMs = 20;

// A fader whose two ends differ stays engaged after its fade, and miniaudio
// then applies the end level WITH clipping to +-1 (ma_fader_process_pcm_frames):
// a bus would clip its summed input, a drive its generator output. Setting
// the fader flat (begin == end) once the fade has run removes the clip at 1
// and silences at once at 0, also on a node that had no input during the
// fade (an idle bus never advances its fade).
static void settleFader(ma_sound* sound, float level)
{
  ma_sound_set_fade_in_pcm_frames(sound, level, level, 0);
}

void AudioSystem::applySilence()
{
  if(m_engine == nullptr)
    return;
  const float level = (m_muted || m_suspended) ? 0.0f : 1.0f;
  for(uint32_t i = 0; i < eBusCount && i < m_buses.size(); ++i)
  {
    if(m_buses[i] != nullptr)
      ma_sound_group_set_fade_in_milliseconds(m_buses[i], -1.0f, level, kSilenceFadeMs);
  }
  // Twice the fade length: the fade starts when the audio thread next picks it up.
  m_silenceSettleAt =
      ma_engine_get_time_in_pcm_frames(m_engine) + (2 * kSilenceFadeMs * ma_engine_get_sample_rate(m_engine)) / 1000;
  applyVolumes();
}

void AudioSystem::settleSilence()
{
  if(m_silenceSettleAt == 0 || ma_engine_get_time_in_pcm_frames(m_engine) < m_silenceSettleAt)
    return;
  const float level = (m_muted || m_suspended) ? 0.0f : 1.0f;
  for(uint32_t i = 0; i < eBusCount && i < m_buses.size(); ++i)
  {
    if(m_buses[i] != nullptr)
      settleFader(m_buses[i], level);
  }
  m_silenceSettleAt = 0;
}

void AudioSystem::applyVolumes()
{
  if(m_engine == nullptr)
    return;
  // Mute and suspend are bus fades (applySilence), so the sliders keep their
  // values across a mute / unmute round trip. The engine volume steps; it
  // silences only sounds without a bus (one that failed to initialize).
  bool busMissing = false;
  for(uint32_t i = 0; i < eBusCount && i < m_buses.size(); ++i)
  {
    if(m_buses[i] != nullptr)
      ma_sound_group_set_volume(m_buses[i], clamp01(m_settings.busVolume[i]));
    else
      busMissing = true;
  }
  const bool silent = (m_muted || m_suspended) && busMissing;
  ma_engine_set_volume(m_engine, silent ? 0.0f : clamp01(m_settings.masterVolume));
}

AudioSystem::Prototype* AudioSystem::acquirePrototype(const std::string& path)
{
  auto it = m_prototypes.find(path);
  if(it != m_prototypes.end())
    return it->second.valid ? &it->second : nullptr;

  Prototype& proto = m_prototypes[path];  // inserted invalid; a failed decode is cached as such

  const std::filesystem::path fsPath(path);
  if(!isSupportedContainer(fsPath))
  {
    LOGW("Audio: '%s' is not a container this build decodes (wav/flac/mp3 only); skipped.\n", displayPath(path).c_str());
    if(m_status.empty())
      m_status = "Some clips use an unsupported container";
    return nullptr;
  }
  std::error_code fileError;
  if(!std::filesystem::exists(fsPath, fileError))
  {
    LOGW("Audio: '%s' %s; skipped.\n", displayPath(path).c_str(), fileError ? fileError.message().c_str() : "does not exist");
    if(m_status.empty())
      m_status = fileError ? "Some audio files cannot be accessed" : "Some clips are missing";
    return nullptr;
  }

  proto.sound = new ma_sound();
  // DECODE (not STREAM) so ma_sound_init_copy can share the PCM, and so no
  // trigger ever waits on I/O.
  const ma_uint32 flags = MA_SOUND_FLAG_DECODE;
  if(ma_sound_init_from_file(m_engine, path.c_str(), flags, nullptr, nullptr, proto.sound) != MA_SUCCESS)
  {
    LOGW("Audio: '%s' could not be decoded; skipped.\n", displayPath(path).c_str());
    delete proto.sound;
    proto.sound = nullptr;
    if(m_status.empty())
      m_status = "Some clips failed to decode";
    return nullptr;
  }

  ma_uint64 lengthInFrames = 0;
  if(ma_sound_get_length_in_pcm_frames(proto.sound, &lengthInFrames) == MA_SUCCESS)
    proto.lengthInFrames = lengthInFrames;

  proto.valid = true;
  ++m_loadedClipCount;
  return &proto;
}

void AudioSystem::analyzeClip(Prototype& proto, const std::string& path, bool wantOnsets)
{
  // One decode pass produces everything: peak, RMS, and optionally the
  // transient positions. Doing it twice for a long clip would be
  // noticeable at load, and the envelope is shared between the two anyway.
  const bool haveLoudness = (proto.peak > 0.0f);
  const bool haveOnsets   = !proto.onsets.empty();
  if(haveLoudness && (haveOnsets || !wantOnsets))
    return;  // already analyzed via another ClipSet

  const ma_uint32 sampleRate = ma_engine_get_sample_rate(m_engine);

  ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, 1, sampleRate);
  ma_decoder        decoder;
  if(ma_decoder_init_file(path.c_str(), &cfg, &decoder) != MA_SUCCESS)
    return;

  // 10 ms hops. Short enough to place a footfall inside its own attack, long
  // enough that the envelope is smooth rather than tracking the waveform.
  const size_t       hop = std::max<size_t>(1, sampleRate / 100);
  std::vector<float> block(hop);
  std::vector<float> envelope;
  envelope.reserve(4096);
  double totalSquared = 0.0;
  double totalSamples = 0.0;

  // How much of the clip is rumble.
  //
  // Peak normalization is uncapped and blind to spectrum, so a field recording
  // with wind or a stream under it gets that lifted by the same factor as the
  // sound you wanted -- and a footstep has nothing useful below about a hundred
  // hertz, so anything down there is the room rather than the foot. Measured as
  // the share of total energy a one-pole at 120 Hz keeps, which is coarse but
  // comparable between clips, and comparing is the whole point.
  const double lpCoeff    = 1.0 - std::exp(-2.0 * glm::pi<double>() * 120.0 / double(sampleRate));
  double       lpState    = 0.0;
  double       lowSquared = 0.0;

  for(;;)
  {
    ma_uint64 read = 0;
    if(ma_decoder_read_pcm_frames(&decoder, block.data(), hop, &read) != MA_SUCCESS || read == 0)
      break;
    double sum = 0.0;
    for(ma_uint64 i = 0; i < read; ++i)
    {
      const float sample = block[i];
      sum += double(sample) * double(sample);
      proto.peak = std::max(proto.peak, std::abs(sample));
      lpState += lpCoeff * (double(sample) - lpState);
      lowSquared += lpState * lpState;
    }
    totalSquared += sum;
    totalSamples += double(read);
    envelope.push_back(float(std::sqrt(sum / double(read))));
    if(read < hop)
      break;
  }
  ma_decoder_uninit(&decoder);

  if(totalSamples > 0.0)
  {
    proto.rms         = float(std::sqrt(totalSquared / totalSamples));
    proto.lowFraction = float(totalSquared > 0.0 ? lowSquared / totalSquared : 0.0);
  }

  // Worth saying out loud: a quiet or rumbly clip is the single most likely
  // reason for "I cannot hear it", and neither is something the mixer can be
  // blamed for.
  if(proto.peak < 0.2f)
    LOGI("Audio: '%s' is quiet (peak %.3f, rms %.4f).\n", displayPath(path).c_str(), proto.peak, proto.rms);
  if(proto.lowFraction > 0.4f)
    LOGI("Audio: '%s' is rumbly (%.0f%% of its energy below ~120 Hz).\n", displayPath(path).c_str(), 100.0f * proto.lowFraction);

  if(!wantOnsets || !proto.onsets.empty())
    return;

  if(envelope.size() < 8)
    return;

  // Positive envelope difference -- a crude spectral flux. Only rises matter:
  // a footfall is an attack, and the decay that follows is not a second step.
  std::vector<float> flux(envelope.size(), 0.0f);
  for(size_t i = 1; i < envelope.size(); ++i)
    flux[i] = std::max(0.0f, envelope[i] - envelope[i - 1]);

  double mean = 0.0;
  for(float f : flux)
    mean += f;
  mean /= double(flux.size());
  double variance = 0.0;
  for(float f : flux)
    variance += (f - mean) * (f - mean);
  variance /= double(flux.size());
  const float threshold = float(mean + 1.5 * std::sqrt(variance));

  // Minimum spacing between accepted onsets. Two footfalls closer together
  // than this are one footfall and its own reflection.
  const size_t minSpacing = std::max<size_t>(1, size_t(0.18 * 100.0));
  // Start the window slightly BEFORE the detected peak: the envelope crosses
  // threshold a hop or two into the attack, and cutting there clips the very
  // part of the transient that makes it read as an impact.
  const size_t preRoll = 2;

  size_t lastAccepted = 0;
  bool   haveAccepted = false;
  for(size_t i = 1; i + 1 < flux.size(); ++i)
  {
    if(flux[i] < threshold || flux[i] < flux[i - 1] || flux[i] < flux[i + 1])
      continue;
    if(haveAccepted && (i - lastAccepted) < minSpacing)
      continue;
    const size_t startHop = (i > preRoll) ? (i - preRoll) : 0;
    proto.onsets.push_back(uint64_t(startHop) * uint64_t(hop));
    proto.onsetStrength.push_back(flux[i]);
    lastAccepted = i;
    haveAccepted = true;
  }

  LOGI("Audio: %zu onsets detected in '%s' (peak %.3f, low %.0f%%).\n", proto.onsets.size(), displayPath(path).c_str(),
       proto.peak, 100.0f * proto.lowFraction);
}

void AudioSystem::loadClipSet(const ClipSet& set)
{
  for(const std::string& file : set.files)
  {
    Prototype* proto = acquirePrototype(file);
    if(proto != nullptr)
      analyzeClip(*proto, file, set.onsetAligned && set.sliceSeconds > 0.0f);
  }
}

float AudioSystem::normalizationGain(const ClipSet& set, const Prototype& proto)
{
  if(set.normalizePeak <= 0.0f || proto.peak <= 1e-4f)
    return 1.0f;
  // Uncapped on purpose: a recording 30 dB down needs a factor of about 30,
  // and refusing to apply it is the same as leaving it inaudible. Peak-based,
  // so the result still cannot clip however large the factor is.
  return set.normalizePeak / proto.peak;
}

// miniaudio's default speed of sound (ma_spatializer_listener_config), m/s.
static constexpr float kSpeedOfSound = 343.3f;

// Windowed playback. See ClipSet::sliceSeconds and ClipSet::onsetAligned.
//
// Mechanically it is a range on the copy's own data source -- the copy
// shares the decoded PCM but owns its cursor, so two triggers can be reading
// different parts of the same recording at once -- plus fades at both ends,
// because a cut into the middle of a waveform clicks.
void AudioSystem::applySliceWindow(Voice& voice, const ClipSet& set, const Prototype& proto, float pitch)
{
  ma_sound*       sound       = voice.sound;
  const ma_uint32 sampleRate  = ma_engine_get_sample_rate(m_engine);
  const ma_uint64 totalFrames = proto.lengthInFrames;
  const ma_uint64 sliceFrames = ma_uint64(double(set.sliceSeconds) * double(sampleRate));
  // Fades cannot overlap, so cap each at just under half the window.
  const ma_uint64 maxFade    = (sliceFrames > 4) ? (sliceFrames / 2 - sliceFrames / 20 - 1) : 0;
  ma_uint64       fadeFrames = (set.fadeFraction > 0.0f) ? ma_uint64(double(set.fadeFraction) * double(sliceFrames)) :
                                                           ma_uint64(double(set.fadeSeconds) * double(sampleRate));
  fadeFrames                 = std::min(fadeFrames, maxFade);

  if(sliceFrames > 0 && totalFrames > sliceFrames)
  {
    // With fades the source is read past the window by the doppler of a
    // listener closing in (see rangeEnd below): the start leaves room for it
    // at the listener's current speed, as far as the recording allows.
    ma_uint64 readFrames = sliceFrames;
    if(fadeFrames > 0)
    {
      const double dopplerBound =
          1.0 + double(m_settings.dopplerFactor) * double(glm::length(m_listenerVelocity)) / double(kSpeedOfSound);
      readFrames = std::clamp(ma_uint64(std::ceil(double(sliceFrames) * dopplerBound)), sliceFrames, totalFrames - 1);
    }
    const ma_uint64 lastBegin = totalFrames - readFrames - 1;

    ma_uint64 begin = 0;
    if(set.onsetAligned && set.onsetStrongest && !proto.onsets.empty())
    {
      // Always the biggest transient in the file. An explosion has exactly
      // one moment that matters and it is the same moment every time; the
      // swoosh the recording opens with is run-up, and starting there makes
      // the hit feel late.
      size_t best = 0;
      for(size_t k = 1; k < proto.onsetStrength.size(); ++k)
      {
        if(proto.onsetStrength[k] > proto.onsetStrength[best])
          best = k;
      }
      begin = std::min(proto.onsets[best], lastBegin);
    }
    else if(set.onsetAligned && !proto.onsets.empty())
    {
      // Start at a detected transient. Avoiding an immediate repeat matters
      // more here than for whole-file sets: consecutive footfalls are half a
      // second apart, and hearing the identical one twice in a row is the
      // single most obvious way a footstep bank gives itself away.
      const auto   lastIt = m_lastOnset.find(&set);
      const size_t last   = (lastIt != m_lastOnset.end()) ? lastIt->second : proto.onsets.size();
      const size_t pick   = pickAvoidingRepeat(proto.onsets.size(), last, m_rng);
      m_lastOnset[&set]   = pick;
      begin               = std::min(proto.onsets[pick], lastBegin);
    }
    else
    {
      std::uniform_int_distribution<ma_uint64> startPick(0, lastBegin);
      begin = startPick(m_rng);
    }

    // With fades, the window ends on the engine clock (the stop time and the
    // fade-out below), and the range runs to the end of the recording: the
    // source's own cursor runs faster than the window by the doppler of a
    // listener closing in, and a range that ran dry first would cut the sound
    // mid-waveform -- on continuous material, where the fade IS the envelope,
    // a click. Without fades the range is the window.
    const ma_uint64 rangeEnd = (fadeFrames > 0) ? totalFrames : std::min(begin + sliceFrames, totalFrames);

    ma_data_source* ds = ma_sound_get_data_source(sound);
    if(ds != nullptr)
    {
      ma_data_source_set_range_in_pcm_frames(ds, begin, rangeEnd);
      ma_data_source_seek_to_pcm_frame(ds, 0);  // relative to the range
    }
    if(fadeFrames > 0)
    {
      // The resampler reads `pitch` source frames per engine frame, so the
      // window and its fades last 1 / pitch as long in engine time.
      const double    enginePerSource = 1.0 / double(std::max(pitch, 0.01f));
      const ma_uint64 engineFade      = std::max<ma_uint64>(1, ma_uint64(double(fadeFrames) * enginePerSource));
      ma_sound_set_fade_in_pcm_frames(sound, 0.0f, 1.0f, engineFade);
      // Absolute engine time, so the window ends on the end of the window
      // rather than on the end of the whole recording. The stop time does not
      // use the fade slot; the fade-out does, so armSliceFadeOuts sets it once
      // the fade-in has ended.
      voice.sliceStopAt = ma_engine_get_time_in_pcm_frames(m_engine) + ma_uint64(double(sliceFrames) * enginePerSource);
      voice.sliceFadeInFrames  = engineFade;
      voice.sliceFadeOutFrames = engineFade;
      ma_sound_set_stop_time_in_pcm_frames(sound, voice.sliceStopAt);
    }
  }
}

int32_t AudioSystem::playClipSet(const ClipSet&   set,
                                 Bus              bus,
                                 const glm::vec3& position,
                                 float            gain,
                                 bool             spatialized,
                                 float            maxDistanceOverride,
                                 float            minDistanceOverride,
                                 float            pitchScale)
{
  if(m_engine == nullptr || set.empty() || gain <= 0.0f)
    return -1;

  // Pick a clip, avoiding an immediate repeat when there is a choice.
  const auto   lastPickIt = m_lastPicked.find(&set);
  const size_t lastPick   = (lastPickIt != m_lastPicked.end()) ? lastPickIt->second : set.files.size();
  const size_t index      = pickAvoidingRepeat(set.files.size(), lastPick, m_rng);
  m_lastPicked[&set]      = index;

  auto protoIt = m_prototypes.find(set.files[index]);
  if(protoIt == m_prototypes.end() || !protoIt->second.valid)
    return -1;

  // Find a free voice. reapVoices() has already cleared anything finished.
  Voice*  voice      = nullptr;
  int32_t voiceIndex = -1;
  for(size_t i = 0; i < m_voices.size(); ++i)
  {
    if(!m_voices[i].active)
    {
      voice      = &m_voices[i];
      voiceIndex = int32_t(i);
      break;
    }
  }
  if(voice == nullptr)
    return -1;  // pool exhausted; drop the trigger rather than grow mid-frame

  if(voice->sound)
  {
    ma_sound_uninit(voice->sound);
    delete voice->sound;
    voice->sound = nullptr;
  }
  voice->sound = new ma_sound();

  ma_sound_group* group = (bus < m_buses.size()) ? m_buses[bus] : nullptr;
  if(ma_sound_init_copy(m_engine, protoIt->second.sound, 0, group, voice->sound) != MA_SUCCESS)
  {
    delete voice->sound;
    voice->sound = nullptr;
    return -1;
  }

  ma_sound_set_volume(voice->sound, set.volume * gain * normalizationGain(set, protoIt->second));
  float pitch = pitchScale;
  if(set.pitchJitter > 0.0f || pitchScale != 1.0f)
  {
    if(set.pitchJitter > 0.0f)
    {
      std::uniform_real_distribution<float> jitter(1.0f - set.pitchJitter, 1.0f + set.pitchJitter);
      pitch *= jitter(m_rng);
    }
    ma_sound_set_pitch(voice->sound, pitch);
  }

  // A slice is a window into the middle of the recording rather than the
  // whole of it; the fades that make that seamless are the fiddly part.
  voice->sliceFadeOutFrames = 0;
  if(set.sliceSeconds > 0.0f)
    applySliceWindow(*voice, set, protoIt->second, pitch);

  if(spatialized)
  {
    ma_sound_set_spatialization_enabled(voice->sound, MA_TRUE);
    ma_sound_set_attenuation_model(voice->sound, ma_attenuation_model_inverse);
    // Per-set, not global: a footstep and a spell impact five hundred meters
    // downrange have nothing in common in how far they should carry.
    ma_sound_set_min_distance(voice->sound, (minDistanceOverride > 0.0f) ? minDistanceOverride : set.minDistance);
    ma_sound_set_max_distance(voice->sound, (maxDistanceOverride > 0.0f) ? maxDistanceOverride : set.maxDistance);
    ma_sound_set_doppler_factor(voice->sound, m_settings.dopplerFactor);
    ma_sound_set_position(voice->sound, position.x, position.y, position.z);
  }
  else
  {
    ma_sound_set_spatialization_enabled(voice->sound, MA_FALSE);
  }

  ma_sound_start(voice->sound);
  voice->active = true;
  return voiceIndex;
}

bool AudioSystem::startBed(Bed& bed, const ClipSet& set, Bus bus)
{
  bed.valid = false;
  if(m_engine == nullptr || set.empty())
    return false;

  auto protoIt = m_prototypes.find(set.files[0]);
  if(protoIt == m_prototypes.end() || !protoIt->second.valid)
  {
    LOGW("Audio: bed '%s' has no decoded prototype; it will be silent.\n", displayPath(set.files[0]).c_str());
    return false;
  }

  bed.sound             = new ma_sound();
  ma_sound_group* group = (bus < m_buses.size()) ? m_buses[bus] : nullptr;
  if(ma_sound_init_copy(m_engine, protoIt->second.sound, MA_SOUND_FLAG_NO_SPATIALIZATION, group, bed.sound) != MA_SUCCESS)
  {
    LOGW("Audio: bed '%s' could not be copied into a voice; it will be silent.\n", displayPath(set.files[0]).c_str());
    delete bed.sound;
    bed.sound = nullptr;
    return false;
  }

  bed.set        = &set;
  bed.proto      = &protoIt->second;
  bed.clipVolume = set.volume * normalizationGain(set, protoIt->second);
  ma_sound_set_looping(bed.sound, MA_TRUE);

  // Skip the lead-in. A field recording routinely opens with a few seconds of
  // near-silence before the take settles, and starting at frame zero every run
  // turns that into "the wind takes a while to arrive".
  if(m_settings.ambience.bedRandomStart && protoIt->second.lengthInFrames > 0)
  {
    ma_data_source* ds = ma_sound_get_data_source(bed.sound);
    if(ds != nullptr)
    {
      std::uniform_int_distribution<ma_uint64> pick(0, protoIt->second.lengthInFrames - 1);
      ma_data_source_seek_to_pcm_frame(ds, pick(m_rng));
    }
  }
  // Start silent: update() fades it in from whatever the scene state says on
  // the first frame, so loading into a still forest does not open with a gust.
  ma_sound_set_volume(bed.sound, 0.0f);
  ma_sound_start(bed.sound);
  bed.valid       = true;
  bed.currentGain = 0.0f;
  bed.targetGain  = 0.0f;
  LOGI("Audio: bed '%s' started (peak %.3f, clip volume %.2f after normalization).\n",
       displayPath(set.files[0]).c_str(), protoIt->second.peak, bed.clipVolume);
  return true;
}

void AudioSystem::updateBed(Bed& bed, float deltaTime)
{
  if(!bed.valid)
    return;
  // The first ramp is deliberately quicker than the rest: on load there is no
  // previous state to ease away from, so the slow fade reads as the audio
  // simply not working for the first several seconds.
  const float fadeTime = bed.hasFadedIn ? m_settings.ambience.bedFadeSeconds : m_settings.ambience.bedStartFadeSeconds;
  const float alpha    = 1.0f - std::exp(-deltaTime / std::max(0.02f, fadeTime));
  bed.currentGain += (bed.targetGain - bed.currentGain) * alpha;
  if(!bed.hasFadedIn && bed.currentGain > 0.9f * bed.targetGain)
    bed.hasFadedIn = true;
  // The bed's own ClipSet volume is applied here rather than folded into the
  // target, so the Advanced panel's volume and normalization take effect
  // immediately instead of waiting out a bed fade.
  bed.clipVolume = bed.set->volume * normalizationGain(*bed.set, *bed.proto);
  ma_sound_set_volume(bed.sound, bed.currentGain * bed.clipVolume);
}

// A slice's fade-in (applySliceWindow) holds miniaudio's single pending-fade
// slot until it has played out: the sound's own clock, which counts engine
// frames from its start, has passed the fade-in length. Only then is the
// fade-out scheduled, from the current level (-1) down to 0 at the stop time.
void AudioSystem::armSliceFadeOuts()
{
  const ma_uint64 now = ma_engine_get_time_in_pcm_frames(m_engine);
  for(Voice& v : m_voices)
  {
    if(!v.active || v.sound == nullptr || v.sliceFadeOutFrames == 0 || ma_sound_get_time_in_pcm_frames(v.sound) < v.sliceFadeInFrames)
      continue;
    const ma_uint64 fadeStart = v.sliceStopAt - v.sliceFadeOutFrames;
    if(now < fadeStart)
      ma_sound_set_fade_start_in_pcm_frames(v.sound, -1.0f, 0.0f, v.sliceFadeOutFrames, fadeStart);
    else  // late (a hitch): fade over what is left of the window
      ma_sound_set_fade_in_pcm_frames(v.sound, -1.0f, 0.0f, std::max<ma_uint64>(1, v.sliceStopAt > now ? v.sliceStopAt - now : 1));
    v.sliceFadeOutFrames = 0;
  }
}

void AudioSystem::reapVoices()
{
  for(Voice& v : m_voices)
  {
    if(!v.active || !v.sound)
      continue;
    // at_end is the signal for a sound that ran to completion. A sound stopped
    // early (see playFootstep) never reaches its end, so a stopped sound has to
    // count as finished too or its voice leaks out of the pool.
    if(ma_sound_at_end(v.sound) || !ma_sound_is_playing(v.sound))
    {
      ma_sound_uninit(v.sound);
      delete v.sound;
      v.sound            = nullptr;
      v.active           = false;
      const size_t index = size_t(&v - m_voices.data());
      if(m_footstepVoice >= 0 && size_t(m_footstepVoice) == index)
        m_footstepVoice = -1;
      if(m_footstepVoiceB >= 0 && size_t(m_footstepVoiceB) == index)
        m_footstepVoiceB = -1;
    }
  }
}

// miniaudio's doppler is (c - factor * v_listener) / (c - factor * v_source),
// c being the listener's speed of sound (343.3 m/s by default): a source at or
// above c / factor gets an infinite pitch ratio, a listener a zero one. Both
// velocities are held below 0.9 of that.
static glm::vec3 clampDopplerVelocity(const glm::vec3& velocity, float dopplerFactor)
{
  const float maxSpeed = 0.9f * kSpeedOfSound / std::max(dopplerFactor, 0.01f);
  const float speed    = glm::length(velocity);
  return (speed > maxSpeed) ? velocity * (maxSpeed / speed) : velocity;
}

void AudioSystem::setListener(const glm::vec3& position, const glm::vec3& forward, const glm::vec3& up, const glm::vec3& velocity)
{
  if(m_engine == nullptr)
    return;
  m_listenerPos = position;
  ma_engine_listener_set_position(m_engine, 0, position.x, position.y, position.z);
  ma_engine_listener_set_direction(m_engine, 0, forward.x, forward.y, forward.z);
  ma_engine_listener_set_world_up(m_engine, 0, up.x, up.y, up.z);
  m_listenerVelocity = clampDopplerVelocity(velocity, m_settings.dopplerFactor);
  ma_engine_listener_set_velocity(m_engine, 0, m_listenerVelocity.x, m_listenerVelocity.y, m_listenerVelocity.z);
}

void AudioSystem::update(float deltaTime, float timeOfDayHours)
{
  if(m_engine == nullptr)
    return;

  reapVoices();
  armSliceFadeOuts();
  settleSilence();
  m_lastDeltaTime = deltaTime;

  const AmbienceSettings& amb = m_settings.ambience;

  // Absolute altitude controls wind gain; proximity to terrain controls birds and canopy.
  const float altitudeT =
      clamp01((m_absoluteAltitude - amb.windAltitudeBase) / std::max(1.0f, amb.windAltitudeReference - amb.windAltitudeBase));
  const float altitudeGain = amb.windGroundGain + (amb.windAltitudeBoost - amb.windGroundGain) * altitudeT;

  // Gust rate from the turbulence scale, using two rates to avoid a short audible loop.
  // The phases grow without bound; their fractions are taken in double precision.
  const float gustRate = std::max(0.01f, m_turbulenceScale * 2.0f * amb.gustRateScale);
  m_gustPhaseA += double(gustRate) * double(deltaTime);
  m_gustPhaseB += double(gustRate) * 0.61803398875 * double(deltaTime);
  const float gustRaw = 0.5f
                        * (std::sin(float(m_gustPhaseA - std::floor(m_gustPhaseA)) * glm::two_pi<float>())
                           + std::sin(float(m_gustPhaseB - std::floor(m_gustPhaseB)) * glm::two_pi<float>()));
  // Depth scales with the turbulence strength: a calm scene should not gust
  // just because the oscillators are running.
  const float depth = clamp01(amb.gustDepth * clamp01(m_turbulenceStrength));
  m_gustValue       = 1.0f + depth * 0.5f * gustRaw;

  // Local wind = the scene's own, plus whatever a nearby craft is pushing down
  // on top of it.
  const float localWind = clamp01(m_windStrength + m_downwashWind * amb.downwashWindGain);

  // Apply windMinGain after all modifiers to preserve a minimum ambient level.
  m_windBed.targetGain =
      std::max(amb.windMinGain, (amb.windFloor + (1.0f - amb.windFloor) * localWind) * altitudeGain * m_gustValue);
  // Canopy rustle follows local enclosure and gusts, without the altitude boost.
  m_canopyBed.targetGain = m_canopyDensity * std::max(0.35f, localWind) * m_gustValue;
  updateBed(m_windBed, deltaTime);
  updateBed(m_canopyBed, deltaTime);

  updateBirds(deltaTime, timeOfDayHours);
  updateIonDrive();

  if(m_leafBrushTimer > 0.0f)
    m_leafBrushTimer -= deltaTime;
}

void AudioSystem::updateBirds(float deltaTime, float timeOfDayHours)
{
  const AmbienceSettings& amb = m_settings.ambience;
  if(amb.birds.empty())
    return;

  // Fade birds with height above terrain and stop scheduling beyond the audible range.
  const float heightFade =
      1.0f - clamp01((m_heightAboveGround - amb.birdFullHeight) / std::max(1.0f, amb.birdSilentHeight - amb.birdFullHeight));
  if(heightFade <= 0.0f)
    return;

  m_birdTimer -= deltaTime;
  if(m_birdTimer > 0.0f)
    return;

  const bool  daytime = (timeOfDayHours >= amb.birdDawnHour && timeOfDayHours <= amb.birdDuskHour);
  const float scale   = daytime ? 1.0f : kNightBirdIntervalScale;

  // The min/max pairs are independent sliders and config keys, so they can
  // cross; uniform_real_distribution requires min <= max.
  const auto orderedRange = [](float a, float b) {
    return std::uniform_real_distribution<float>(std::min(a, b), std::max(a, b));
  };
  std::uniform_real_distribution<float> interval = orderedRange(amb.birdMinInterval, amb.birdMaxInterval);
  // Floored: a zero interval would start a call every frame and fill the voice pool.
  m_birdTimer = std::max(interval(m_rng), 0.25f) * scale;

  // A point on a ring around the listener. No bird is tracked between calls:
  // at forest scale, direction and spacing carry the whole illusion.
  std::uniform_real_distribution<float> angle(0.0f, glm::two_pi<float>());
  std::uniform_real_distribution<float> radius = orderedRange(amb.birdMinRadius, amb.birdMaxRadius);
  std::uniform_real_distribution<float> height = orderedRange(amb.birdMinHeight, amb.birdMaxHeight);
  const float                           a = angle(m_rng);
  const float                           r = radius(m_rng);
  // Height is measured from the GROUND, not from the listener. Hanging birds
  // off the listener's own altitude would put them underfoot on a slope and
  // far overhead from a hilltop, so they would come and go with where you
  // happen to be standing.
  const float groundY = m_absoluteAltitude - m_heightAboveGround;
  const glm::vec3 pos = glm::vec3(m_listenerPos.x + std::cos(a) * r, groundY + height(m_rng), m_listenerPos.z + std::sin(a) * r);

  // Quieter with distance beyond the near ring, so a call at 45 m does not
  // arrive with the same presence as one overhead.
  const float minRadius    = std::min(amb.birdMinRadius, amb.birdMaxRadius);
  const float maxRadius    = std::max(amb.birdMinRadius, amb.birdMaxRadius);
  const float distanceFade = 1.0f - 0.5f * clamp01((r - minRadius) / std::max(1.0f, maxRadius - minRadius));
  playClipSet(amb.birds, eBusAmbience, pos, distanceFade * heightFade, true);
}

// How long a drive takes to fall silent once its craft is gone: a departure,
// not a cut. See the note at the stop call for what a fade this long relies on.
static constexpr uint32_t kIonDriveStopFadeMs = 900;
// The fade a drive starts (or resumes) with.
static constexpr uint32_t kIonDriveStartFadeMs = 120;
// How close a returning craft must be to its fading voice to take it back, m.
static constexpr float kIonDriveReclaimDistance = 5.0f;

// The slew is per-sample, inside the generator, so no frame time is needed.
void AudioSystem::updateIonDrive()
{
  const IonDriveSettings& ion = m_settings.ionDrive;

  for(IonVoice& voice : m_ionVoices)
  {
    if(!voice.valid || voice.source == nullptr)
      continue;

    const float t = clamp01(voice.active ? voice.load : 0.0f);

    float lowCut  = ion.idleLowCutHz + (ion.fullLowCutHz - ion.idleLowCutHz) * t;
    float highCut = ion.idleHighCutHz + (ion.fullHighCutHz - ion.idleHighCutHz) * t;
    float gain    = voice.active ? (ion.idleGain + (ion.fullGain - ion.idleGain) * t) : 0.0f;

    if(!voice.active)
    {
      // HOLD the band where it was rather than letting it snap to idle.
      //
      // A departing craft has nothing to say about timbre -- it is going to
      // silence, and the only thing that should move is the gain. Letting the
      // targets jump to the idle band would sweep the filters across a decade
      // while still audible, with the energy compensation chasing the sweep.
      // Freezing the band means the fade is a fade and nothing else changes
      // underneath it.
      if(voice.lastHighCut > 0.0f)
      {
        lowCut  = voice.lastLowCut;
        highCut = voice.lastHighCut;
      }
    }
    else
    {
      voice.lastLowCut  = lowCut;
      voice.lastHighCut = highCut;
    }

    // Airspeed drives the buffeting: the craft's own speed plus what the air is
    // doing. m_windStrength arrives normalized against kStrongWindMps and
    // clamped to 1, so this gets back to m/s, capped at kStrongWindMps.
    constexpr float kGustFullAirspeed = 25.0f;
    constexpr float kHoverTurbulence  = 0.25f;

    const float airspeed   = voice.speed + m_windStrength * kStrongWindMps;
    const float excitation = std::max(kHoverTurbulence, std::min(airspeed / kGustFullAirspeed, 1.0f));
    // A departing craft holds its last gust depth along with its band: the
    // wander is timbre, and everything except the gain freezes through the
    // fade-out.
    const float gustDepth = voice.active ? (ion.gustDepth * excitation) : voice.lastGustDepth;
    if(voice.active)
      voice.lastGustDepth = gustDepth;

    voice.source->setState({.lowCutHz     = lowCut,
                            .highCutHz    = highCut,
                            .gain         = gain,
                            .pulseRateHz  = voice.pulseHz,
                            .pulseDepth   = ion.pulseDepth,
                            .responseTime = ion.responseTime,
                            .driveCount   = ion.driveCount,
                            .detune       = ion.detune,
                            .gustDepth    = gustDepth,
                            .gustRateHz   = ion.gustRateHz});

    if(voice.sound)
    {
      // Both the generator's slew (responseTime) and this fade shape the
      // departure. The slew is a time constant, so it only ever approaches
      // zero -- a craft that left ten seconds ago is still technically making
      // noise -- whereas the fade reaches silence, and reaches it when it says
      // it will.
      //
      // The voice is then STOPPED, not left running at zero volume. A sound
      // held at zero is still in the graph: still generating, still
      // spatialized, and one gain change away from being audible again. A
      // stopped sound is not mixed at all.
      //
      // The fade in front of the stop can only be as long as
      // kIonDriveStopFadeMs because Player::setMode leaves the camera where it
      // is when aircraft mode ends. A camera that teleports mid-fade resolves
      // as a step in distance and pan, which is audible as a bang.
      if(voice.active && !voice.audible)
      {
        // Clear the scheduled stop BEFORE restarting.
        //
        // ma_sound_stop_with_fade_in_milliseconds does not just fade -- it
        // arms a stop time on the sound, and that schedule outlives the stop
        // itself. Calling ma_sound_start with it still armed starts a sound
        // that is already past its stop time, so it stops again immediately
        // and the drive never comes back. Setting the stop time to "never"
        // first is what makes the restart stick.
        ma_sound_set_stop_time_in_pcm_frames(voice.sound, ~(ma_uint64)0);
        ma_sound_start(voice.sound);
        // From the current level (-1): a voice still fading out does not jump
        // to silence first. Set flat once it has run (settleFader).
        ma_sound_set_fade_in_milliseconds(voice.sound, -1.0f, 1.0f, kIonDriveStartFadeMs);
        voice.fadeSettleAt = ma_engine_get_time_in_pcm_frames(m_engine)
                             + (2 * kIonDriveStartFadeMs * ma_engine_get_sample_rate(m_engine)) / 1000;
        voice.audible = true;
      }
      else if(!voice.active && voice.audible)
      {
        ma_sound_stop_with_fade_in_milliseconds(voice.sound, kIonDriveStopFadeMs);
        voice.fadeSettleAt = 0;
        voice.audible      = false;
      }
      else if(voice.audible && voice.fadeSettleAt != 0 && ma_engine_get_time_in_pcm_frames(m_engine) >= voice.fadeSettleAt)
      {
        settleFader(voice.sound, 1.0f);
        voice.fadeSettleAt = 0;
      }

      // Re-applied every frame so the Advanced panel's distance sliders are
      // live rather than load-time only.
      ma_sound_set_min_distance(voice.sound, ion.minDistance);
      ma_sound_set_max_distance(voice.sound, ion.maxDistance);
    }
  }
}

void AudioSystem::playFootstep(uint32_t terrainType, float waterDepth, float intensity, float crouchAmount, const glm::vec3& position)
{
  if(m_engine == nullptr)
    return;

  const FootstepSettings& fs = m_settings.footsteps;

  // Standing water overrides the surface, because it is one.
  //
  // The ponds here are a baked depth field over ordinary ground rather than a
  // terrain type, so asking byTerrainType about them gets the answer for the mud
  // underneath, and a footfall in a puddle would sound exactly like a footfall
  // beside it. Depth is the right question and it is also the interesting one:
  // the sound changes with it.
  const ClipSet* shallow = fs.waterShallow.empty() ? nullptr : &fs.waterShallow;
  const ClipSet* deep    = fs.waterDeep.empty() ? nullptr : &fs.waterDeep;
  // Either set alone still works -- it just stops being a cross-fade.
  if(shallow == nullptr)
    shallow = deep;
  if(deep == nullptr)
    deep = shallow;

  const bool inWater = (waterDepth > fs.waterOnsetDepth) && (shallow != nullptr);

  const ClipSet* set = nullptr;
  if(!inWater)
  {
    if(terrainType < TERRAIN_TYPE_COUNT && !fs.byTerrainType[terrainType].empty())
      set = &fs.byTerrainType[terrainType];
    else if(!fs.defaultSteps.empty())
      set = &fs.defaultSteps;

    if(set == nullptr)
      return;
  }

  // One pair of feet, one footstep voice. Stopping the previous one is not
  // just tidiness: with onset-aligned windows a fast run can trigger before
  // the last window has faded, and two overlapping footfalls read as a second
  // person walking beside you.
  for(int32_t* slot : {&m_footstepVoice, &m_footstepVoiceB})
  {
    if(*slot >= 0 && size_t(*slot) < m_voices.size())
    {
      Voice& previous = m_voices[size_t(*slot)];
      if(previous.active && previous.sound)
      {
        // A faded stop, not an instant one: cutting a decaying footstep dead
        // puts a step discontinuity in the signal, which is a click. It also
        // disarms the window's own fade-out.
        ma_sound_stop_with_fade_in_milliseconds(previous.sound, 12);
        previous.sliceFadeOutFrames = 0;
      }
    }
  }

  // A walk and a run differ by more than volume, but volume is most of it,
  // and the pitch jitter in the set covers the rest.
  float gain = 0.45f + 0.55f * clamp01(intensity);

  // Crouching softens and slightly darkens the step. Both terms interpolate
  // with the crouch rather than switching, so standing up mid-stride is heard
  // as it happens.
  const float crouch = clamp01(crouchAmount);
  const float pitch  = 1.0f + (fs.crouchPitch - 1.0f) * crouch;
  gain *= 1.0f + (fs.crouchGain - 1.0f) * crouch;

  if(!inWater)
  {
    m_footstepVoice  = playClipSet(*set, eBusFootsteps, position, gain, true, 0.0f, 0.0f, pitch);
    m_footstepVoiceB = -1;
    return;
  }

  // Cross-fade the two water sets by depth, equal-power.
  //
  // They are two recordings of the same event rather than one signal being
  // panned, so their sum is incoherent and a linear fade would dip by 3 dB in
  // the middle -- audible as the step going quiet at exactly the ankle depth a
  // player spends most of their time at. Square roots hold the power constant.
  const float span        = std::max(fs.waterDeepDepth - fs.waterOnsetDepth, 1e-3f);
  const float w           = clamp01((waterDepth - fs.waterOnsetDepth) / span);
  const float gainShallow = gain * std::sqrt(1.0f - w);
  const float gainDeep    = gain * std::sqrt(w);

  // Skip a layer that is inaudible rather than spending a voice on it, and skip
  // the second entirely when both sets resolve to the same clips -- playing one
  // recording against itself is a comb filter, not a cross-fade.
  const bool distinct = (shallow != deep);
  m_footstepVoice     = -1;
  m_footstepVoiceB    = -1;
  if(!distinct)
  {
    m_footstepVoice = playClipSet(*shallow, eBusFootsteps, position, gain, true, 0.0f, 0.0f, pitch);
    return;
  }
  if(gainShallow > 0.01f)
    m_footstepVoice = playClipSet(*shallow, eBusFootsteps, position, gainShallow, true, 0.0f, 0.0f, pitch);
  if(gainDeep > 0.01f)
    m_footstepVoiceB = playClipSet(*deep, eBusFootsteps, position, gainDeep, true, 0.0f, 0.0f, pitch);
}

void AudioSystem::playJump(const glm::vec3& position)
{
  playClipSet(m_settings.player.jump, eBusPlayer, position, 1.0f, true);
}

void AudioSystem::playLanding(float impactSpeed, float fallHeight, const glm::vec3& position)
{
  const PlayerSettings& ps    = m_settings.player;
  const bool            heavy = (impactSpeed >= ps.heavyLandingSpeed) && !ps.landHeavy.empty();
  const ClipSet&        set   = heavy ? ps.landHeavy : ps.land;
  // Below the heavy threshold the gain tracks the drop, so stepping off a
  // curb is not the same event as falling off a rock.
  const float gain = heavy ? 1.0f : (0.35f + 0.65f * clamp01(impactSpeed / std::max(0.01f, ps.heavyLandingSpeed)));
  playClipSet(set, eBusPlayer, position, gain, true);

  // A drop far enough to hurt gets a vocal reaction on top of the impact. The
  // two are different sounds -- body meeting ground, and the person objecting
  // to it -- so they layer rather than replace each other.
  if(fallHeight >= ps.gruntFallHeight && !ps.landGrunt.empty())
  {
    // Louder the further they fell, over the band from the threshold to twice
    // it, so a survivable drop and a nasty one are distinguishable.
    const float over      = clamp01((fallHeight - ps.gruntFallHeight) / std::max(0.5f, ps.gruntFallHeight));
    const float gruntGain = 0.6f + 0.4f * over;
    playClipSet(ps.landGrunt, eBusPlayer, position, gruntGain, true);
  }
}

void AudioSystem::playClimb(const glm::vec3& position)
{
  playClipSet(m_settings.player.climb, eBusPlayer, position, 1.0f, true);
}

void AudioSystem::setSliding(bool active, float speed, uint32_t terrainType, const glm::vec3& position)
{
  const SlideSettings& slide = m_settings.slide;

  // Same fallback shape as footsteps: the surface underfoot, else the default.
  const ClipSet* set = nullptr;
  if(terrainType < TERRAIN_TYPE_COUNT && !slide.byTerrainType[terrainType].empty())
    set = &slide.byTerrainType[terrainType];
  else if(!slide.defaultClips.empty())
    set = &slide.defaultClips;

  if(!active || !slide.enabled || set == nullptr)
  {
    // Nothing to stop: the grains already in flight fade out on their own
    // window envelopes, which is exactly the tail a slide should have. The
    // timer resets so the next slide fires on its first frame rather than
    // waiting out a stale interval.
    m_sliding    = false;
    m_slideSpeed = 0.0f;
    m_slideTimer = 0.0f;
    return;
  }

  if(!m_sliding)
    m_slideGrains = 0;
  m_sliding    = true;
  m_slideSpeed = speed;

  const float t = clamp01(speed / std::max(0.5f, slide.speedReference));
  // Density AND level rise with speed. Density is the important one: it is
  // what makes fast scree sound like more stones rather than louder ones.
  const float rate = slide.grainRateIdle + (slide.grainRateFull - slide.grainRateIdle) * t;
  const float gain = slide.idleGain + (slide.fullGain - slide.idleGain) * t;

  // The remainder carries over, so the grain rate holds at any frame rate; a
  // long frame plays a few grains at most and drops the rest.
  constexpr int kMaxGrainsPerFrame = 4;
  m_slideTimer -= m_lastDeltaTime;
  for(int grain = 0; grain < kMaxGrainsPerFrame && m_slideTimer <= 0.0f; ++grain)
  {
    m_slideTimer += 1.0f / std::max(1.0f, rate);
    if(playClipSet(*set, eBusFootsteps, position, gain, true) >= 0)
      ++m_slideGrains;
  }
  m_slideTimer = std::max(m_slideTimer, 0.0f);
}

void AudioSystem::playLeafBrush(const glm::vec3& position, float intensity)
{
  intensity = std::clamp(intensity, 0.0f, 1.0f);
  // Rate-limited as a floor under the stride rather than as the clock: at a
  // run the footfalls come faster than the brushes usefully can.
  if(m_leafBrushTimer > 0.0f)
    return;
  m_leafBrushTimer = kLeafBrushInterval;

  // Deliberately NOT exclusive, unlike footsteps.
  //
  // A footfall is a discrete impact and two at once is two walkers, so cutting
  // the previous one is right. A rustle is continuous material shaped into a
  // swell by its own fades, and at a run the next brush arrives before the
  // last has subsided -- stopping it there chops the tail off mid-fade, which
  // is precisely the abruptness this is meant to avoid. Letting the swells
  // overlap crossfades them instead, which is also what pushing through
  // undergrowth actually sounds like.
  //
  // Gain floored well above zero: the quietest real contact is still a rustle,
  // and fading the whole way to silence would make the swells pump as the
  // player moves between denser and thinner undergrowth.
  playClipSet(m_settings.ambience.leavesNear, eBusAmbience, position, 0.45f + 0.55f * intensity, true);
}

void AudioSystem::playSpellCast(const glm::vec3& position, bool fromAircraft)
{
  // Understated by design: on foot the cast fires on every press of F, and
  // anything with presence becomes irritating within a minute of play.
  //
  // From the aircraft it is the opposite problem. The spell leaves the craft,
  // and the craft is tens to hundreds of meters from the listener depending on
  // the camera mode, so the same gain arrives as nothing at all.
  const SpellSettings& spell = m_settings.spell;

  if(!fromAircraft)
  {
    playClipSet(spell.cast, eBusSpell, position, 0.55f, true);
    return;
  }

  // A weapon on a large craft is not a whispered incantation, so it gets its
  // own clip when one is configured -- and its own near field, see
  // SpellSettings::aircraftCastMinDistance.
  const ClipSet& set = spell.aircraftCast.empty() ? spell.cast : spell.aircraftCast;
  playClipSet(set, eBusSpell, position, 0.55f * spell.aircraftCastGain, true, spell.aircraftCastMaxDistance,
              spell.aircraftCastMinDistance);
}

void AudioSystem::beginSpellFrame()
{
  m_pendingSpells.clear();
}

void AudioSystem::submitSpellInFlight(uint32_t spellId, const glm::vec3& position, const glm::vec3& velocity, float age)
{
  if(m_engine == nullptr || m_rushVoices.empty())
    return;
  PendingSpell spell;
  spell.id          = spellId;
  spell.position    = position;
  spell.velocity    = velocity;
  spell.speed       = glm::length(velocity);
  spell.age         = age;
  const glm::vec3 d = position - m_listenerPos;
  spell.distanceSq  = glm::dot(d, d);
  m_pendingSpells.push_back(spell);
}

void AudioSystem::endSpellFrame()
{
  // Nothing in flight unless a spell is submitted below.
  m_rushDebugDistance = -1.0f;
  m_rushDebugGain     = 0.0f;

  if(m_engine == nullptr || m_rushVoices.empty())
    return;

  const SpellSettings& spell = m_settings.spell;
  for(PendingSpell& s : m_pendingSpells)
  {
    // Speed opens the band and lifts the level together: a half-meter ball
    // at fifty meters a second is broadband and loud, and at rest it is
    // neither.
    s.speedT = clamp01(s.speed / std::max(1.0f, spell.rushSpeedReference));

    // Hand-rolled falloff, because the engine's is neutral for this voice
    // (zero rolloff): full level inside minDistance, then (min/d)^power,
    // windowed to zero by rushFadeEnd. A main spell gets no gravity, so fired
    // level it flies straight for its whole lifetime; without the window the
    // rush is still audible twenty seconds later and reads as a stuck note.
    const float distance     = std::sqrt(s.distanceSq);
    const float minDistance  = std::max(spell.rushMinDistance, kMinRushDistance);
    const float nearDistance = std::max(minDistance, distance);
    const float inverse      = std::pow(minDistance / nearDistance, spell.rushFalloffPower);
    const float distanceT = clamp01((distance - spell.rushFadeStart) / std::max(1.0f, spell.rushFadeEnd - spell.rushFadeStart));
    const float distanceFade = inverse * (1.0f - distanceT);

    // Age fade -- see SpellSettings::rushMaxAge. rushMaxAge <= 0 disables it
    // and leaves distance as the only control; that guard has to be explicit,
    // because with a zero rushMaxAge the expression would evaluate to zero at
    // age zero and silence every rush from the instant it is cast.
    const float ageFade =
        (spell.rushMaxAge <= 0.0f) ?
            1.0f :
            1.0f - clamp01((s.age - (spell.rushMaxAge - spell.rushAgeFade)) / std::max(0.05f, spell.rushAgeFade));

    s.gain = spell.rushVolume * (spell.rushIdleGain + (1.0f - spell.rushIdleGain) * s.speedT) * distanceFade * ageFade;
  }

  // The audible spells, nearest first, are voiced: at most maxRushVoices, the
  // pool holds one voice more for the hand-over. A voice stays with its spell
  // (by id) while that spell is voiced, so a change in the distance order does
  // not move a voice, with its panning and doppler, to another spell
  // mid-sound. A released voice is driven to silence (the generator's slew
  // fades it) and goes to a new spell once what is left of it is far below
  // that spell's level, which masks the move.
  std::sort(m_pendingSpells.begin(), m_pendingSpells.end(), [](const PendingSpell& a, const PendingSpell& b) {
    if((a.gain > 0.0f) != (b.gain > 0.0f))
      return a.gain > 0.0f;
    return a.distanceSq < b.distanceSq;
  });
  const size_t audibleCount = size_t(std::count_if(m_pendingSpells.begin(), m_pendingSpells.end(),
                                                   [](const PendingSpell& s) { return s.gain > 0.0f; }));
  const size_t voicedCount  = std::min(audibleCount, m_rushVoices.size() - 1);

  const ma_uint64 now = ma_engine_get_time_in_pcm_frames(m_engine);
  // The generator's slew time constant.
  const double responseFrames = double(std::max(spell.rushResponse, 0.0f)) * double(ma_engine_get_sample_rate(m_engine));
  // What is left of a released voice: its gain, decayed by the slew.
  const auto releasedLevel = [&](const IonVoice& voice) {
    if(voice.releasedGain <= 0.0f || responseFrames <= 0.0)
      return 0.0f;
    return voice.releasedGain * float(std::exp(-double(now - voice.releasedAt) / responseFrames));
  };

  const auto drive = [&](IonVoice& voice, PendingSpell& s) {
    s.voiced      = true;
    voice.active  = true;
    voice.ownerId = s.id;
    voice.load    = s.gain;

    if(voice.sound)
    {
      ma_sound_set_position(voice.sound, s.position.x, s.position.y, s.position.z);
      const glm::vec3 velocity = clampDopplerVelocity(s.velocity, m_settings.dopplerFactor);
      ma_sound_set_velocity(voice.sound, velocity.x, velocity.y, velocity.z);
    }

    const float lowCut  = spell.rushLowCutIdleHz + (spell.rushLowCutFullHz - spell.rushLowCutIdleHz) * s.speedT;
    const float highCut = spell.rushHighCutIdleHz + (spell.rushHighCutFullHz - spell.rushHighCutIdleHz) * s.speedT;
    // A spell rush is one band of moving air, not a machine: no pulse, a
    // single drive unit, nothing to detune against and no engines to gust
    // independently.
    voice.source->setState({.lowCutHz     = lowCut,
                            .highCutHz    = highCut,
                            .gain         = s.gain,
                            .pulseRateHz  = 0.0f,
                            .pulseDepth   = 0.0f,
                            .responseTime = spell.rushResponse,
                            .driveCount   = 1,
                            .detune       = 0.0f,
                            .gustDepth    = 0.0f,
                            .gustRateHz   = 0.0f});
  };

  // Driven to silence every frame, not only on the active -> inactive edge, so
  // no generator can keep running at its last gain. Silenced rather than
  // stopped, so the generator's own slew fades it out instead of cutting.
  const auto release = [&](IonVoice& voice) {
    voice.source->setState({.lowCutHz     = spell.rushLowCutIdleHz,
                            .highCutHz    = spell.rushHighCutIdleHz,
                            .gain         = 0.0f,
                            .pulseRateHz  = 0.0f,
                            .pulseDepth   = 0.0f,
                            .responseTime = spell.rushResponse,
                            .driveCount   = 1,
                            .detune       = 0.0f,
                            .gustDepth    = 0.0f,
                            .gustRateHz   = 0.0f});
    if(voice.active)
    {
      voice.releasedAt   = now;
      voice.releasedGain = voice.load;
    }
    voice.active = false;
    voice.load   = 0.0f;
  };

  // Voices keep their spell, or are released.
  for(size_t v = 0; v < m_rushVoices.size(); ++v)
  {
    IonVoice& voice = m_rushVoices[v];
    if(!voice.valid || voice.source == nullptr)
      continue;
    PendingSpell* kept = nullptr;
    for(size_t c = 0; c < voicedCount && voice.active; ++c)
    {
      if(m_pendingSpells[c].id == voice.ownerId && !m_pendingSpells[c].voiced)
        kept = &m_pendingSpells[c];
    }
    if(kept != nullptr)
      drive(voice, *kept);
    else
      release(voice);
  }

  // Spells new to the voiced set take the quietest released voice whose
  // level is at most kRushHandOverShare of their own gain (-26 dB). A dropped
  // far spell is already 30-200x below a fresh cast, so a cast is heard at once
  // even while the pool is busy.
  constexpr float kRushHandOverShare = 0.05f;
  for(size_t c = 0; c < voicedCount; ++c)
  {
    if(m_pendingSpells[c].voiced)
      continue;
    const float maxLevel  = kRushHandOverShare * m_pendingSpells[c].gain;
    IonVoice*   best      = nullptr;
    float       bestLevel = 0.0f;
    for(size_t v = 0; v < m_rushVoices.size(); ++v)
    {
      IonVoice& voice = m_rushVoices[v];
      if(!voice.valid || voice.source == nullptr || voice.active)
        continue;
      const float level = releasedLevel(voice);
      if(level <= maxLevel && (best == nullptr || level < bestLevel))
      {
        best      = &voice;
        bestLevel = level;
      }
    }
    if(best != nullptr)
      drive(*best, m_pendingSpells[c]);
  }

  if(!m_pendingSpells.empty())
  {
    // The audible ones are sorted first: the nearest spell may be further down.
    const PendingSpell& nearest =
        *std::min_element(m_pendingSpells.begin(), m_pendingSpells.end(),
                          [](const PendingSpell& a, const PendingSpell& b) { return a.distanceSq < b.distanceSq; });
    m_rushDebugDistance = std::sqrt(nearest.distanceSq);
    m_rushDebugGain     = nearest.voiced ? nearest.gain : 0.0f;
  }
}

void AudioSystem::playSpellImpact(const glm::vec3& position, float impactSpeed)
{
  const float ref  = std::max(1.0f, m_settings.spell.impactReferenceSpeed);
  const float gain = 0.4f + 0.6f * clamp01(impactSpeed / ref);
  playClipSet(m_settings.spell.impact, eBusSpell, position, gain, true);
}

void AudioSystem::beginAircraftFrame()
{
  m_pendingCraft.clear();
}

void AudioSystem::submitAircraft(uint32_t craftId, const glm::vec3& position, const glm::vec3& velocity, float load, float downwashFrequencyHz)
{
  if(m_engine == nullptr || m_ionVoices.empty())
    return;
  PendingCraft craft;
  craft.id          = craftId;
  craft.position    = position;
  craft.velocity    = velocity;
  craft.load        = clamp01(load);
  craft.pulseHz     = (downwashFrequencyHz > 0.0f) ? downwashFrequencyHz : 5.0f;
  const glm::vec3 d = position - m_listenerPos;
  craft.distanceSq  = glm::dot(d, d);
  m_pendingCraft.push_back(craft);
}

void AudioSystem::endAircraftFrame()
{
  if(m_engine == nullptr || m_ionVoices.empty())
    return;

  // The nearest kMaxIonVoices craft are voiced. A voice stays with its craft
  // while that craft is voiced, so a craft that leaves (the flown one when
  // Aircraft mode ends, a fleet member past the count) fades out on its own
  // voice instead of handing it, mid-sound, to a craft at another distance.
  std::sort(m_pendingCraft.begin(), m_pendingCraft.end(),
            [](const PendingCraft& a, const PendingCraft& b) { return a.distanceSq < b.distanceSq; });
  // Disabling the drive at runtime releases every voice, which fades them out.
  const size_t voicedCount = m_settings.ionDrive.enabled ? std::min(m_pendingCraft.size(), kMaxIonVoices) : 0;

  const auto assign = [](IonVoice& voice, PendingCraft& craft) {
    craft.voiced       = true;
    voice.active       = true;
    voice.ownerId      = craft.id;
    voice.lastPosition = craft.position;
    voice.load         = craft.load;
    voice.pulseHz      = craft.pulseHz;
    voice.speed        = glm::length(craft.velocity);
    if(voice.sound)
      ma_sound_set_position(voice.sound, craft.position.x, craft.position.y, craft.position.z);
  };

  // Voices keep their craft, or are released. A craft back while its voice is
  // still fading out takes that voice again when it is near where the voice
  // fades (a re-placed craft would move a still audible sound); the restart
  // fades up from the current level. The active voices go first: a fading
  // voice can share its craft with the spare that voices it now, and must not
  // take the craft from it.
  const auto keepOrRelease = [&](IonVoice& voice) {
    const bool    following = voice.valid && (voice.active || ma_sound_is_playing(voice.sound));
    PendingCraft* craft     = nullptr;
    for(size_t c = 0; c < voicedCount && following; ++c)
    {
      const PendingCraft& candidate = m_pendingCraft[c];
      if(candidate.id == voice.ownerId && !candidate.voiced
         && (voice.active || glm::distance(candidate.position, voice.lastPosition) < kIonDriveReclaimDistance))
        craft = &m_pendingCraft[c];
    }
    if(craft != nullptr)
      assign(voice, *craft);
    else
    {
      voice.active = false;
      voice.load   = 0.0f;
    }
  };
  static_assert(2 * kMaxIonVoices <= 32, "one bit per drive voice");
  uint32_t activeVoices = 0;  // bit v: m_ionVoices[v] was active
  for(size_t v = 0; v < m_ionVoices.size(); ++v)
  {
    if(m_ionVoices[v].active)
    {
      activeVoices |= 1u << v;
      keepOrRelease(m_ionVoices[v]);
    }
  }
  for(size_t v = 0; v < m_ionVoices.size(); ++v)
  {
    if((activeVoices & (1u << v)) == 0u)
      keepOrRelease(m_ionVoices[v]);
  }

  // Craft new to the nearest set take a silent voice. A voice still fading out
  // is left to its craft; the spare voices cover the hand-overs, and otherwise
  // the craft is voiced once a fade has finished.
  for(size_t c = 0; c < voicedCount; ++c)
  {
    for(size_t v = 0; v < m_ionVoices.size() && !m_pendingCraft[c].voiced; ++v)
    {
      IonVoice& voice = m_ionVoices[v];
      if(voice.valid && !voice.active && !voice.audible && !ma_sound_is_playing(voice.sound))
        assign(voice, m_pendingCraft[c]);
    }
  }
}

void AudioSystem::setWindState(float windStrength, float canopyDensity)
{
  m_windStrength  = clamp01(windStrength);
  m_canopyDensity = clamp01(canopyDensity);
}

void AudioSystem::setWindField(float turbulenceScale, float turbulenceStrength)
{
  m_turbulenceScale    = turbulenceScale;
  m_turbulenceStrength = turbulenceStrength;
}

void AudioSystem::setDownwashWind(float amount)
{
  m_downwashWind = clamp01(amount);
}

void AudioSystem::setListenerAltitude(float heightAboveGround, float absoluteAltitude)
{
  m_heightAboveGround = std::max(0.0f, heightAboveGround);
  m_absoluteAltitude  = absoluteAltitude;
}

uint32_t AudioSystem::activeVoiceCount() const
{
  uint32_t count = 0;
  for(const Voice& v : m_voices)
  {
    if(v.active)
      ++count;
  }
  return count;
}

}  // namespace audio
