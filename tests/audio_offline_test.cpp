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

// Offline audio checks: AudioSystem on a miniaudio engine without a device. Each
// scenario drives the system the way ForestElement does (per-frame calls, then
// update) in 10 ms frames, renders the mix with renderOffline and measures it:
// peaks against a reference run (a hard clip at +-1 inside a bus), silence,
// slice envelopes and their timing, the end of a sound under doppler, and level
// steps on hand-overs. The clips are synthesized WAV files in a temp folder.
// Uses only AudioSystem's public API, so both apps can build it.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <system_error>
#include <vector>

#include "audio_system.hpp"

namespace {

constexpr uint32_t kRate        = 48000;  // AudioSystem::init with noDevice
constexpr uint32_t kFrameFrames = 480;    // one 10 ms app frame
constexpr float    kPi          = 3.14159265358979f;

int g_failures = 0;

void check(bool ok, const std::string& name)
{
  printf("%s: %s\n", ok ? "PASS" : "FAIL", name.c_str());
  if(!ok)
    ++g_failures;
}

std::string fmt(const char* format, double a, double b = 0.0, double c = 0.0)
{
  char text[256];
  snprintf(text, sizeof(text), format, a, b, c);
  return text;
}

// ---- Clips -----------------------------------------------------------------

void writeWav(const std::filesystem::path& path, const std::vector<float>& mono)
{
  std::ofstream  file(path, std::ios::binary);
  const auto     u32       = [&](uint32_t v) { file.write(reinterpret_cast<const char*>(&v), 4); };
  const auto     u16       = [&](uint16_t v) { file.write(reinterpret_cast<const char*>(&v), 2); };
  const uint32_t dataBytes = uint32_t(mono.size() * 2);
  file.write("RIFF", 4);
  u32(36 + dataBytes);
  file.write("WAVEfmt ", 8);
  u32(16);
  u16(1);  // PCM
  u16(1);  // mono
  u32(kRate);
  u32(kRate * 2);
  u16(2);
  u16(16);
  file.write("data", 4);
  u32(dataBytes);
  for(size_t i = 0; i < mono.size(); ++i)
  {
    const float v = std::clamp(mono[i], -1.0f, 1.0f);
    u16(uint16_t(int16_t(std::lround(v * 32767.0f))));
  }
}

std::vector<float> tone(float hz, float seconds, float amplitude, float edgeSeconds = 0.005f)
{
  std::vector<float> s(size_t(seconds * kRate));
  const size_t       edge = size_t(edgeSeconds * kRate);
  for(size_t i = 0; i < s.size(); ++i)
  {
    float gain = 1.0f;
    if(edge > 0)
      gain = std::min({1.0f, float(i) / float(edge), float(s.size() - 1 - i) / float(edge)});
    s[i] = amplitude * gain * std::sin(2.0f * kPi * hz * float(i) / float(kRate));
  }
  return s;
}

// A footfall-like burst: deterministic noise under a 2 ms attack and a decay.
std::vector<float> burst(float seconds, float amplitude)
{
  std::vector<float> s(size_t(seconds * kRate));
  uint32_t           state = 12345u;
  for(size_t i = 0; i < s.size(); ++i)
  {
    state            = state * 1664525u + 1013904223u;
    const float n    = float(state >> 8) / float(1u << 24) * 2.0f - 1.0f;
    const float t    = float(i) / float(kRate);
    const float gain = std::min(1.0f, t / 0.002f) * std::exp(-t / (seconds * 0.3f));
    s[i]             = amplitude * gain * n;
  }
  return s;
}

// ---- Rendering and measures ---------------------------------------------------

struct Mix
{
  std::vector<float> samples;  // interleaved stereo
  double             seconds() const { return double(samples.size() / 2) / kRate; }
};

// Renders `seconds` in 10 ms frames: `perFrame` (the app's calls), then update
// (skipped while the window is minimized), then one frame of mix.
void run(audio::AudioSystem& audioSystem, Mix& mix, double seconds, const std::function<void()>& perFrame = {}, bool update = true)
{
  const size_t       frames = size_t(seconds * kRate + 0.5);
  std::vector<float> buffer(kFrameFrames * 2);
  for(size_t done = 0; done < frames; done += kFrameFrames)
  {
    if(perFrame)
      perFrame();
    if(update)
      audioSystem.update(0.01f, 12.0f);
    const size_t   count = std::min<size_t>(kFrameFrames, frames - done);
    const uint64_t got   = audioSystem.renderOffline(buffer.data(), count);
    mix.samples.insert(mix.samples.end(), buffer.begin(), buffer.begin() + 2 * got);
    if(got < count)
      mix.samples.insert(mix.samples.end(), 2 * (count - got), 0.0f);
  }
}

size_t sampleIndex(const Mix& mix, double t)
{
  return std::min(mix.samples.size(), size_t(std::max(0.0, t) * kRate) * 2);
}

float peak(const Mix& mix, double t0, double t1)
{
  float p = 0.0f;
  for(size_t i = sampleIndex(mix, t0); i < sampleIndex(mix, t1); ++i)
    p = std::max(p, std::abs(mix.samples[i]));
  return p;
}

float rms(const Mix& mix, double t0, double t1)
{
  double       sum = 0.0;
  const size_t a = sampleIndex(mix, t0), b = sampleIndex(mix, t1);
  for(size_t i = a; i < b; ++i)
    sum += double(mix.samples[i]) * mix.samples[i];
  return b > a ? float(std::sqrt(sum / double(b - a))) : 0.0f;
}

// Samples at the window's peak magnitude: a clipped signal holds it for many
// samples, a band-limited one touches it once or twice.
size_t plateauCount(const Mix& mix, double t0, double t1)
{
  const float p     = peak(mix, t0, t1);
  size_t      count = 0;
  for(size_t i = sampleIndex(mix, t0); i < sampleIndex(mix, t1); ++i)
    count += std::abs(mix.samples[i]) >= 0.9995f * p ? 1 : 0;
  return count;
}

// Largest sample-to-sample change of either channel: a step in gain is a click.
float maxStep(const Mix& mix, double t0, double t1)
{
  float        step = 0.0f;
  const size_t a = std::max<size_t>(2, sampleIndex(mix, t0)), b = sampleIndex(mix, t1);
  for(size_t i = a; i < b; ++i)
    step = std::max(step, std::abs(mix.samples[i] - mix.samples[i - 2]));
  return step;
}

// Time of the last sample above `threshold`, or -1.
double lastAbove(const Mix& mix, float threshold)
{
  for(size_t i = mix.samples.size(); i-- > 0;)
    if(std::abs(mix.samples[i]) > threshold)
      return double(i / 2) / kRate;
  return -1.0;
}

// Positive-going zero crossings per second of the left channel.
double crossingRate(const Mix& mix, double t0, double t1)
{
  size_t       crossings = 0;
  const size_t a = sampleIndex(mix, t0) + 2, b = sampleIndex(mix, t1);
  for(size_t i = a; i < b; i += 2)
    crossings += (mix.samples[i - 2] <= 0.0f && mix.samples[i] > 0.0f) ? 1 : 0;
  return double(crossings) / std::max(1e-9, t1 - t0);
}

// ---- Scenarios ---------------------------------------------------------------

struct Clips
{
  std::filesystem::path loud, step, longTone, bed;
};

// Nothing plays unless a scenario configures it.
audio::Settings quietSettings()
{
  audio::Settings settings;
  settings.ionDrive.enabled = false;
  return settings;
}

void listenAtOrigin(audio::AudioSystem& audioSystem, const glm::vec3& velocity = glm::vec3(0.0f))
{
  audioSystem.setListener(glm::vec3(0.0f), glm::vec3(0.0f, 0.0f, -1.0f), glm::vec3(0.0f, 1.0f, 0.0f), velocity);
}

// A cast loud enough to sum above 1 inside the spell bus, after a mute /
// unmute: its peak must match a run without the mute (a fader left engaged
// after its fade clips at +-1 before the bus volume).
void testMuteThenLoudBus(const Clips& clips)
{
  audio::Settings settings          = quietSettings();
  settings.spell.cast.files         = {clips.loud.string()};
  settings.spell.cast.pitchJitter   = 0.0f;
  settings.spell.cast.normalizePeak = 0.95f;
  settings.spell.aircraftCastGain   = 6.0f;

  float peaks[2] = {};
  for(int muteCycle = 0; muteCycle < 2; ++muteCycle)
  {
    audio::AudioSystem audioSystem;
    if(!audioSystem.init(settings, true))
    {
      check(false, "mute then loud bus: init");
      return;
    }
    listenAtOrigin(audioSystem);
    Mix mix;
    run(audioSystem, mix, 0.2);
    if(muteCycle)
    {
      audioSystem.setMuted(true);
      run(audioSystem, mix, 0.2);
      audioSystem.setMuted(false);
      run(audioSystem, mix, 0.2);
    }
    const double start = mix.seconds();
    audioSystem.playSpellCast(glm::vec3(0.0f, 0.0f, -1.0f), true);
    run(audioSystem, mix, 0.6);
    peaks[muteCycle] = peak(mix, start, mix.seconds());
  }
  check(peaks[0] > 0.2f, fmt("mute then loud bus: the reference cast is loud (peak %.3f)", peaks[0]));
  check(peaks[1] >= 0.98f * peaks[0], fmt("mute then loud bus: after a mute / unmute the cast peaks at %.3f of the reference %.3f (no clip)",
                                          peaks[1] / peaks[0], peaks[0]));
}

// A mute while the footstep bus is idle, then a footstep 200 ms later: silent.
void testMuteIdleBus(const Clips& clips)
{
  audio::Settings settings                    = quietSettings();
  settings.footsteps.defaultSteps.files       = {clips.step.string()};
  settings.footsteps.defaultSteps.pitchJitter = 0.0f;

  float peaks[2] = {};
  for(int muted = 0; muted < 2; ++muted)
  {
    audio::AudioSystem audioSystem;
    if(!audioSystem.init(settings, true))
    {
      check(false, "mute on an idle bus: init");
      return;
    }
    listenAtOrigin(audioSystem);
    Mix mix;
    run(audioSystem, mix, 0.3);
    if(muted)
      audioSystem.setMuted(true);
    run(audioSystem, mix, 0.2);
    const double start = mix.seconds();
    audioSystem.playFootstep(0, 0.0f, 1.0f, 0.0f, glm::vec3(0.0f, -1.0f, -0.5f));
    run(audioSystem, mix, 0.3);
    peaks[muted] = peak(mix, start, mix.seconds());
  }
  check(peaks[0] > 0.05f, fmt("mute on an idle bus: an unmuted footstep is heard (peak %.3f)", peaks[0]));
  check(peaks[1] < 1e-4f, fmt("mute on an idle bus: a footstep 200 ms after the mute is silent (peak %.6f)", peaks[1]));
}

// A sliced one-shot of a steady tone: its envelope follows the fades.
void testSliceEnvelope(const Clips& clips)
{
  audio::Settings settings = quietSettings();
  audio::ClipSet& set      = settings.footsteps.defaultSteps;
  set.files                = {clips.longTone.string()};
  set.pitchJitter          = 0.0f;
  set.sliceSeconds         = 0.4f;
  set.fadeSeconds          = 0.05f;

  audio::AudioSystem audioSystem;
  if(!audioSystem.init(settings, true))
  {
    check(false, "slice envelope: init");
    return;
  }
  listenAtOrigin(audioSystem);
  Mix mix;
  run(audioSystem, mix, 0.1);
  const double t = mix.seconds();
  audioSystem.playFootstep(0, 0.0f, 1.0f, 0.0f, glm::vec3(0.0f, -1.0f, -0.5f));
  run(audioSystem, mix, 0.7);

  const float  plateau = rms(mix, t + 0.10, t + 0.30);
  const auto   level   = [&](double a, double b) { return rms(mix, t + a, t + b) / std::max(plateau, 1e-9f); };
  const double end     = lastAbove(mix, 0.01f * peak(mix, t + 0.1, t + 0.3)) - t;
  check(plateau > 0.01f, fmt("slice envelope: the slice is heard (plateau rms %.3f)", plateau));
  check(level(0.0, 0.005) < 0.2f,
        fmt("slice envelope: no jump at the start (first 5 ms at %.2f of the plateau)", level(0.0, 0.005)));
  check(level(0.020, 0.030) > 0.3f && level(0.020, 0.030) < 0.75f,
        fmt("slice envelope: halfway up the 50 ms fade-in at 20-30 ms (%.2f)", level(0.020, 0.030)));
  check(level(0.06, 0.34) > 0.9f && level(0.06, 0.34) < 1.1f,
        fmt("slice envelope: steady between the fades (%.2f)", level(0.06, 0.34)));
  check(level(0.370, 0.380) > 0.3f && level(0.370, 0.380) < 0.75f,
        fmt("slice envelope: halfway down the fade-out at 370-380 ms (%.2f)", level(0.370, 0.380)));
  check(end > 0.38 && end < 0.42, fmt("slice envelope: ends at %.3f s (window 0.4 s)", end));
}

// A drive's second start: same crest and no plateau at the peak, as on the first.
void testDriveSecondStart()
{
  audio::Settings settings  = quietSettings();
  settings.ionDrive.enabled = true;
  audio::AudioSystem audioSystem;
  if(!audioSystem.init(settings, true))
  {
    check(false, "drive second start: init");
    return;
  }
  listenAtOrigin(audioSystem);
  const auto flying = [&](bool present) {
    return [&audioSystem, present]() {
      audioSystem.beginAircraftFrame();
      if(present)
        audioSystem.submitAircraft(0, glm::vec3(0.0f, 0.0f, -12.0f), glm::vec3(0.0f), 1.0f, 5.0f);
      audioSystem.endAircraftFrame();
    };
  };
  Mix mix;
  run(audioSystem, mix, 1.5, flying(true));
  const double a0 = 0.8, a1 = 1.5;
  run(audioSystem, mix, 1.5, flying(false));
  const double restart = mix.seconds();
  run(audioSystem, mix, 1.5, flying(true));
  const double b0 = restart + 0.8, b1 = restart + 1.5;

  const float  crestA = peak(mix, a0, a1) / std::max(rms(mix, a0, a1), 1e-9f);
  const float  crestB = peak(mix, b0, b1) / std::max(rms(mix, b0, b1), 1e-9f);
  const size_t platA = plateauCount(mix, a0, a1), platB = plateauCount(mix, b0, b1);
  check(rms(mix, a0, a1) > 1e-3f, fmt("drive second start: the drive is heard (rms %.4f)", rms(mix, a0, a1)));
  check(rms(mix, restart - 0.3, restart) < 1e-4f,
        fmt("drive second start: silent after its stop (rms %.6f)", rms(mix, restart - 0.3, restart)));
  check(platB <= std::max<size_t>(4, 2 * platA) && crestB > 0.85f * crestA,
        fmt("drive second start: no clipping (crest %.2f vs %.2f first; peak plateau %.0f samples)", crestB, crestA, double(platB)));
}

// A sliced tone approached at 60 m/s: doppler reads the source faster, and the
// slice still ends on its fade, not on a data range that ran dry.
void testDopplerSlice(const Clips& clips)
{
  audio::Settings settings = quietSettings();
  audio::ClipSet& set      = settings.footsteps.defaultSteps;
  set.files                = {clips.longTone.string()};
  set.pitchJitter          = 0.0f;
  set.sliceSeconds         = 1.8f;
  set.fadeSeconds          = 0.025f;
  set.minDistance          = 5.0f;

  audio::AudioSystem audioSystem;
  if(!audioSystem.init(settings, true))
  {
    check(false, "doppler slice: init");
    return;
  }
  const auto approach = [&]() { listenAtOrigin(audioSystem, glm::vec3(0.0f, 0.0f, -60.0f)); };
  approach();
  // Several slices: each starts at a random point of the recording, and a start
  // without doppler headroom only runs dry for some draws.
  for(int draw = 0; draw < 12; ++draw)
  {
    Mix mix;
    run(audioSystem, mix, 0.1, approach);
    const double t = mix.seconds();
    audioSystem.playFootstep(0, 0.0f, 1.0f, 0.0f, glm::vec3(0.0f, 0.0f, -2.0f));
    run(audioSystem, mix, 2.2, approach);

    const float  steady = peak(mix, t + 0.5, t + 1.0);
    const double end    = lastAbove(mix, 0.01f * steady);
    const double pitch  = crossingRate(mix, t + 0.5, t + 1.0) / 600.0;
    check(pitch > 1.03, fmt("doppler slice %.0f: approaching raises the pitch (%.3f)", draw, pitch));
    check(end > 0.0 && peak(mix, end - 0.003, end + 0.001) < 0.35f * steady,
          fmt("doppler slice %.0f: the slice ends on its fade (last 3 ms peak at %.2f of the steady level, end %.3f s)",
              draw, peak(mix, end - 0.003, end + 0.001) / std::max(steady, 1e-9f), end - t));
  }
}

// The wind bed through a minimize / restore (update does not run while
// minimized) and a mute / unmute: fades, no clicks, back to its level.
void testSuspendAndMute(const Clips& clips)
{
  audio::Settings settings              = quietSettings();
  settings.ambience.windBed.files       = {clips.bed.string()};
  settings.ambience.windBed.pitchJitter = 0.0f;
  settings.ambience.bedRandomStart      = false;
  audio::AudioSystem audioSystem;
  if(!audioSystem.init(settings, true))
  {
    check(false, "minimize / mute: init");
    return;
  }
  listenAtOrigin(audioSystem);
  const auto wind = [&]() {
    audioSystem.setWindState(0.5f, 0.0f);
    audioSystem.setWindField(0.0f, 0.0f);
  };
  Mix mix;
  run(audioSystem, mix, 3.0, wind);
  const float level      = rms(mix, 2.5, 3.0);
  const float steadyStep = maxStep(mix, 2.5, 3.0);
  check(level > 1e-3f, fmt("minimize / mute: the bed is heard (rms %.4f)", level));

  const double minimized = mix.seconds();
  audioSystem.setSuspended(true);
  run(audioSystem, mix, 0.3, {}, false);
  check(rms(mix, minimized + 0.06, minimized + 0.3) < 1e-3f * level,
        fmt("minimize / mute: silent while minimized (rms %.2e of the level)", rms(mix, minimized + 0.06, minimized + 0.3) / level));
  check(maxStep(mix, minimized, minimized + 0.06) <= 1.5f * steadyStep,
        fmt("minimize / mute: no click on minimize (step %.2f of the steady maximum)",
            maxStep(mix, minimized, minimized + 0.06) / steadyStep));

  const double restored = mix.seconds();
  audioSystem.setSuspended(false);
  run(audioSystem, mix, 0.6, wind);
  check(std::abs(rms(mix, restored + 0.2, restored + 0.6) / level - 1.0f) < 0.1f,
        fmt("minimize / mute: back to its level after restore (%.3f)", rms(mix, restored + 0.2, restored + 0.6) / level));
  check(maxStep(mix, restored, restored + 0.06) <= 1.5f * steadyStep,
        fmt("minimize / mute: no click on restore (step %.2f)", maxStep(mix, restored, restored + 0.06) / steadyStep));

  const double muted = mix.seconds();
  audioSystem.setMuted(true);
  run(audioSystem, mix, 0.3, wind);
  audioSystem.setMuted(false);
  const double unmuted = mix.seconds();
  run(audioSystem, mix, 0.6, wind);
  check(rms(mix, muted + 0.06, muted + 0.3) < 1e-3f * level,
        fmt("minimize / mute: silent while muted (rms %.2e of the level)", rms(mix, muted + 0.06, muted + 0.3) / level));
  check(std::abs(rms(mix, unmuted + 0.2, unmuted + 0.6) / level - 1.0f) < 0.1f,
        fmt("minimize / mute: back to its level after unmute (%.3f)", rms(mix, unmuted + 0.2, unmuted + 0.6) / level));
  check(maxStep(mix, muted, muted + 0.06) <= 1.5f * steadyStep && maxStep(mix, unmuted, unmuted + 0.06) <= 1.5f * steadyStep,
        fmt("minimize / mute: no click on mute / unmute (steps %.2f / %.2f)",
            maxStep(mix, muted, muted + 0.06) / steadyStep, maxStep(mix, unmuted, unmuted + 0.06) / steadyStep));
}

// The flown craft near and four fleet craft far: the flown craft's drive fades
// out when it leaves, comes back when it returns, and a quick return to a new
// place does not jump.
void testFleetHandOver()
{
  audio::Settings settings  = quietSettings();
  settings.ionDrive.enabled = true;
  audio::AudioSystem audioSystem;
  if(!audioSystem.init(settings, true))
  {
    check(false, "fleet hand-over: init");
    return;
  }
  listenAtOrigin(audioSystem);
  bool       flown = true;
  glm::vec3  flownAt(0.0f, 0.0f, -12.0f);
  const auto frame = [&]() {
    audioSystem.beginAircraftFrame();
    if(flown)
      audioSystem.submitAircraft(0, flownAt, glm::vec3(0.0f), 1.0f, 5.0f);
    for(uint32_t i = 1; i <= 4; ++i)
      audioSystem.submitAircraft(i, glm::vec3(100.0f + 10.0f * float(i), 20.0f, -50.0f), glm::vec3(0.0f), 1.0f, 5.0f);
    audioSystem.endAircraftFrame();
  };
  Mix mix;
  run(audioSystem, mix, 1.5, frame);
  const float near = rms(mix, 1.0, 1.5);

  const double left = mix.seconds();
  flown             = false;
  run(audioSystem, mix, 1.5, frame);
  const float early = rms(mix, left + 0.02, left + 0.04) / near;
  const float late  = rms(mix, left + 1.2, left + 1.5) / near;
  check(early > 0.6f, fmt("fleet hand-over: the flown craft's drive fades out, not cut (%.2f of its level 20-40 ms later)", early));
  check(late < 0.4f && late > 0.005f, fmt("fleet hand-over: then only the fleet is heard (%.3f)", late));

  const double back = mix.seconds();
  flown             = true;
  run(audioSystem, mix, 1.0, frame);
  const float returned = rms(mix, back + 0.5, back + 1.0) / near;
  check(returned > 0.8f && returned < 1.25f, fmt("fleet hand-over: the flown craft is voiced again (%.2f)", returned));

  // A quick round trip from far to close: no level step while the old voice fades.
  flownAt = glm::vec3(0.0f, 0.0f, -40.0f);
  run(audioSystem, mix, 1.0, frame);
  flown = false;
  run(audioSystem, mix, 0.05, frame);
  const double quick = mix.seconds();
  flown              = true;
  flownAt            = glm::vec3(0.0f, 0.0f, -4.0f);
  run(audioSystem, mix, 0.5, frame);
  // A fade-in covers a small part of the rise in its first 20 ms; a voice
  // moved while audible covers most of it.
  const float before = rms(mix, quick - 0.02, quick);
  const float rising = rms(mix, quick + 0.01, quick + 0.02);
  const float after  = rms(mix, quick + 0.3, quick + 0.5);
  const float share  = (rising - before) / std::max(after - before, 1e-9f);
  check(after > 1.5f * before && share < 0.4f,
        fmt("fleet hand-over: a quick return elsewhere fades in (%.2f of the rise within 20 ms; level %.4f -> %.4f)",
            share, before, after));
}

// Six silent old spells hold the rush voices; a new cast close by is heard at once.
void testRushPool(const Clips& clips)
{
  audio::Settings settings              = quietSettings();
  settings.footsteps.defaultSteps.files = {clips.step.string()};  // init needs one clip
  audio::AudioSystem audioSystem;
  if(!audioSystem.init(settings, true))
  {
    check(false, "rush pool: init");
    return;
  }
  listenAtOrigin(audioSystem);
  bool       cast  = false;
  double     age   = 10.0;
  const auto frame = [&]() {
    audioSystem.beginSpellFrame();
    for(uint32_t i = 1; i <= 6; ++i)
      audioSystem.submitSpellInFlight(i, glm::vec3(30.0f * float(i), 0.0f, -100.0f), glm::vec3(0.0f, 0.0f, -50.0f), float(age));
    if(cast)
      audioSystem.submitSpellInFlight(7, glm::vec3(0.0f, 0.0f, -4.0f), glm::vec3(0.0f, 0.0f, -50.0f), 0.1f);
    audioSystem.endSpellFrame();
    age += 0.01;
  };
  Mix mix;
  run(audioSystem, mix, 1.0, frame);
  const double castAt = mix.seconds();
  cast                = true;
  run(audioSystem, mix, 1.0, frame);
  const float later = rms(mix, castAt + 0.6, castAt + 0.9);
  const float soon  = rms(mix, castAt + 0.1, castAt + 0.2);
  check(later > 1e-4f, fmt("rush pool: the new spell's rush is heard (rms %.5f)", later));
  check(soon > 0.5f * later, fmt("rush pool: within 100 ms of the cast (%.2f of its later level)", soon / std::max(later, 1e-9f)));
}

// A second, nearer cast 0.15 s after the first, with the pool idle before:
// it gets a voice of its own within 100 ms (the first spell keeps one voice and
// leaves the spare voices free).
void testRushSecondCast(const Clips& clips)
{
  audio::Settings settings              = quietSettings();
  settings.footsteps.defaultSteps.files = {clips.step.string()};  // init needs one clip
  audio::AudioSystem audioSystem;
  if(!audioSystem.init(settings, true))
  {
    check(false, "second cast: init");
    return;
  }
  listenAtOrigin(audioSystem);
  bool       second = false;
  double     waited = 0.0;  // seconds the second cast went without a voice
  bool       voiced = false;
  const auto frame  = [&]() {
    audioSystem.beginSpellFrame();
    audioSystem.submitSpellInFlight(1, glm::vec3(0.0f, 0.0f, -4.0f), glm::vec3(0.0f, 0.0f, -50.0f), 0.5f);
    if(second)
      audioSystem.submitSpellInFlight(2, glm::vec3(0.0f, 0.0f, -3.0f), glm::vec3(0.0f, 0.0f, -50.0f), 0.5f);
    audioSystem.endSpellFrame();
    if(second && !voiced)
    {
      voiced = audioSystem.rushGainDebug() > 0.0f;
      if(!voiced)
        waited += 0.01;
    }
  };
  Mix mix;
  run(audioSystem, mix, 0.15, frame);
  second = true;
  run(audioSystem, mix, 0.5, frame);
  check(voiced && waited <= 0.1, fmt("second cast: voiced within 100 ms (after %.2f s)", waited));
}

// Casting every 0.3 s, faster than a released rush voice fades out: once more
// spells are audible than there are voices, each cast still gets a voice
// within 100 ms (the nearest spell's rush gain is the readout).
void testRushSteadyCasting(const Clips& clips)
{
  audio::Settings settings              = quietSettings();
  settings.footsteps.defaultSteps.files = {clips.step.string()};  // init needs one clip
  audio::AudioSystem audioSystem;
  if(!audioSystem.init(settings, true))
  {
    check(false, "steady casting: init");
    return;
  }
  listenAtOrigin(audioSystem);
  std::vector<double> ages;  // one per spell cast so far, flying away from the listener at 50 m/s
  double              sinceCast = 1.0;
  double              waiting   = -1.0;  // seconds the newest cast has waited for a voice; -1 once voiced
  int                 lateCasts = 0;

  const auto frame = [&]() {
    if(sinceCast >= 0.3)
    {
      ages.push_back(0.0);
      sinceCast = 0.0;
      waiting   = 0.0;
    }
    audioSystem.beginSpellFrame();
    for(size_t i = 0; i < ages.size(); ++i)
      audioSystem.submitSpellInFlight(uint32_t(i + 1), glm::vec3(0.0f, 0.0f, -4.0f - 50.0f * float(ages[i])),
                                      glm::vec3(0.0f, 0.0f, -50.0f), float(ages[i]));
    audioSystem.endSpellFrame();
    if(waiting >= 0.0)
    {
      if(audioSystem.rushGainDebug() > 0.0f)
        waiting = -1.0;
      else if((waiting += 0.01) > 0.1 && ages.size() > settings.spell.maxRushVoices)
      {
        ++lateCasts;
        waiting = -1.0;
      }
    }
    for(double& age : ages)
      age += 0.01;
    sinceCast += 0.01;
  };
  Mix mix;
  run(audioSystem, mix, 4.0, frame);
  check(lateCasts == 0,
        fmt("steady casting: every cast voiced within 100 ms (%.0f late of %.0f)", lateCasts, double(ages.size())));
}

}  // namespace

int main()
{
  std::error_code             ec;
  const std::filesystem::path temp = std::filesystem::temp_directory_path(ec);
  if(ec)
  {
    printf("FAIL: no temp folder (%s)\n", ec.message().c_str());
    return 1;
  }
  // A folder per run: the VK and DX12 suites, or two configurations, may run at once.
  const std::filesystem::path folder =
      temp / ("audio_offline_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directories(folder, ec);
  Clips clips{folder / "loud.wav", folder / "step.wav", folder / "long_tone.wav", folder / "bed.wav"};
  writeWav(clips.loud, tone(300.0f, 0.4f, 0.95f));
  writeWav(clips.step, burst(0.2f, 0.8f));
  writeWav(clips.longTone, tone(600.0f, 3.0f, 0.5f));
  writeWav(clips.bed, tone(220.0f, 4.0f, 0.5f, 0.0f));

  testMuteThenLoudBus(clips);
  testMuteIdleBus(clips);
  testSliceEnvelope(clips);
  testDriveSecondStart();
  testDopplerSlice(clips);
  testSuspendAndMute(clips);
  testFleetHandOver();
  testRushPool(clips);
  testRushSteadyCasting(clips);
  testRushSecondCast(clips);

  for(const std::filesystem::path& clip : {clips.loud, clips.step, clips.longTone, clips.bed})
    std::filesystem::remove(clip, ec);
  std::filesystem::remove(folder, ec);

  printf("%d failure(s)\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
