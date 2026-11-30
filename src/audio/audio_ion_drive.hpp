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

// IonDriveSource -- the aircraft's sustained drive sound, synthesized rather
// than sampled.
//
// WHY NOT A CLIP
// --------------
// An ion drive is, physically, broadband noise shaped by a resonant cavity.
// A recording of that is a three-second window onto something the player
// hears for the whole session, and it fails in three ways a generator does
// not:
//
//   * the loop seam is audible precisely because the source is stationary --
//     there is no transient to hide the join;
//   * doppler is a pitch shift on a sample, which drags the whole spectrum
//     including the part that should stay put, so a fast pass reads as a
//     tape-speed change rather than as speed;
//   * throttle can only map onto gain and pitch, and "louder" is not what
//     more power sounds like.
//
// With a generator, throttle maps onto the two band edges and the gain
// together: the drive opens up as it works. The modulation rate is the
// aircraft's Aircraft::config.downwashFrequency (the downwash wind itself does
// not pulse).
//
// THREADING
// ---------
// read() runs on miniaudio's audio thread. Every parameter is a relaxed
// atomic written by the game thread and sampled ONCE per read() block, then
// slewed towards over the block. Relaxed is sufficient: these are
// independent scalars with no ordering relationship to each other, and a
// parameter arriving one 10 ms block late is inaudible. There is no lock on
// the audio path.

#include <atomic>
#include <cstdint>

#include "miniaudio.h"

namespace audio {

// Mono noise source, spatialized by the engine like any other sound.
struct IonDriveSource
{
  // MUST be first: miniaudio casts an IonDriveSource* to ma_data_source*.
  ma_data_source_base base = {};

  // ---- Parameters, written by the game thread ----------------------------
  // Band edges in Hz and output gain, all linear. Targets, not current
  // values: read() slews towards them so a step change in throttle does not
  // click.
  std::atomic<float> targetLowCutHz{120.0f};
  std::atomic<float> targetHighCutHz{900.0f};
  std::atomic<float> targetGain{0.0f};
  // Amplitude pulse. Rate comes from the aircraft's downwash frequency.
  std::atomic<float> pulseRateHz{5.0f};
  std::atomic<float> pulseDepth{0.25f};
  // Seconds for the slew to cover a parameter change
  // (IonDriveSettings::responseTime).
  std::atomic<float> responseTime{0.25f};

  // How many drives the craft has, and how far apart they sit.
  //
  // Three independent noise bands at slightly different center frequencies do
  // not sound like one band three times louder -- they beat against each
  // other, and that slow irregular interference is most of what makes a
  // multi-engine craft sound big rather than just loud. Each drive also runs
  // its pulse at a different phase, so the downwash throb never lines up into
  // a single hard chug.
  std::atomic<uint32_t> driveCount{3};
  std::atomic<float>    detune{0.16f};

  // ---- Audio-thread state ------------------------------------------------
  float  currentLowCutHz  = 120.0f;
  float  currentHighCutHz = 900.0f;
  float  currentGain      = 0.0f;
  double pulsePhase       = 0.0;

  // Per-drive filter state. Fixed size so read() never allocates.
  struct DriveState
  {
    float lp1 = 0.0f;  // two cascaded one-pole lowpasses: 12 dB/oct upper slope
    float lp2 = 0.0f;
    float hp  = 0.0f;  // one-pole highpass state, subtracted to make the band
  };
  static constexpr uint32_t kMaxDrives = 4;
  DriveState                drives[kMaxDrives];

  // Gust wander, see IonDriveSettings::gustDepth. Phase is advanced once per
  // sample and read at a different rate per drive, so the engines never line
  // up -- which is the entire point of the effect.
  std::atomic<float> gustDepth{0.0f};
  std::atomic<float> gustRateHz{0.3f};
  double             gustPhase = 0.0;

  uint32_t rngState   = 0x9E3779B9u;
  uint32_t sampleRate = 48000;

  // Initialize as a ma_data_source. Returns MA_SUCCESS or a miniaudio error.
  ma_result init(uint32_t sampleRateHz);
  void      uninit();

  // Every parameter, set in one call from the game thread. Field names match
  // the atomics above.
  struct State
  {
    float    lowCutHz;
    float    highCutHz;
    float    gain;
    float    pulseRateHz;
    float    pulseDepth;
    float    responseTime;
    uint32_t driveCount;  // clamped to [1, kMaxDrives]
    float    detune;
    float    gustDepth;
    float    gustRateHz;
  };
  void setState(const State& state);

  // True once init() has succeeded; guards uninit() and setState().
  bool initialized = false;
};

}  // namespace audio
