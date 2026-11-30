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

#include "audio_ion_drive.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <initializer_list>

#include <glm/gtc/constants.hpp>

namespace audio {

namespace {

// One-pole coefficient for a cutoff of fc Hz at sr samples/s.
// Clamped away from 1.0 so a cutoff above Nyquist degrades into "pass
// everything" instead of into a divide-by-zero-shaped instability.
inline float onePoleCoefficient(float fcHz, uint32_t sr)
{
  if(fcHz <= 0.0f || sr == 0)
    return 0.0f;
  const float x = 1.0f - std::exp(-2.0f * glm::pi<float>() * fcHz / float(sr));
  return (x < 0.0f) ? 0.0f : ((x > 0.999f) ? 0.999f : x);
}

// xorshift32. Deterministic, branch-free and good enough for noise; the
// audio thread must not touch the global RNG (which is neither thread-safe
// nor guaranteed lock-free) and must not allocate.
inline float nextWhiteSample(uint32_t& state)
{
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  // [0,2^32) -> [-1,1)
  return float(double(state) * (2.0 / 4294967296.0) - 1.0);
}

IonDriveSource* asSource(ma_data_source* pDataSource)
{
  return reinterpret_cast<IonDriveSource*>(pDataSource);
}

ma_result ionDriveRead(ma_data_source* pDataSource, void* pFramesOut, ma_uint64 frameCount, ma_uint64* pFramesRead)
{
  IonDriveSource* src = asSource(pDataSource);
  float*          out = static_cast<float*>(pFramesOut);

  if(pFramesRead != nullptr)
    *pFramesRead = 0;

  if(src == nullptr || out == nullptr)
    return MA_INVALID_ARGS;

  if(pFramesRead != nullptr)
    *pFramesRead = frameCount;

  // Sample the parameters once for the whole block. Reading them per-sample
  // would be correct but pointless: a block is ~10 ms and nothing upstream
  // updates faster than a frame.
  const float targetLow  = src->targetLowCutHz.load(std::memory_order_relaxed);
  const float targetHigh = src->targetHighCutHz.load(std::memory_order_relaxed);
  const float targetGain = src->targetGain.load(std::memory_order_relaxed);
  const float pulseHz    = src->pulseRateHz.load(std::memory_order_relaxed);
  const float depth      = src->pulseDepth.load(std::memory_order_relaxed);
  const float response   = src->responseTime.load(std::memory_order_relaxed);

  const float  sr = float(src->sampleRate);
  const double dt = (src->sampleRate > 0) ? 1.0 / double(src->sampleRate) : 0.0;
  // Per-sample slew factor for the parameter chase.
  const float slew = (response > 1e-4f) ? (1.0f - std::exp(-1.0f / (response * sr))) : 1.0f;

  const uint32_t driveCount = std::min(src->driveCount.load(std::memory_order_relaxed), IonDriveSource::kMaxDrives);
  const float    detune     = src->detune.load(std::memory_order_relaxed);
  const float    gustDepth  = src->gustDepth.load(std::memory_order_relaxed);
  const float    gustRate   = src->gustRateHz.load(std::memory_order_relaxed);
  const uint32_t drives     = (driveCount == 0) ? 1u : driveCount;

  // Summing N uncorrelated bands grows amplitude as sqrt(N), so normalize by
  // that rather than by N -- dividing by N would make three drives quieter
  // than one, which is the opposite of the point.
  const float driveNorm = 1.0f / std::sqrt(float(drives));

  // Band-energy compensation. White noise carries its power evenly across the
  // spectrum, so the amplitude surviving a band-pass scales with the square
  // root of the band's share; dividing that back out keeps the gain knob a
  // loudness control and the band knobs a timbre control.
  //
  // Derived from the CURRENT cutoffs, not the targets: the filters slew towards
  // the targets over responseTime, and a compensation computed from the targets
  // would correct for a band the signal does not have yet. A drive voice handed
  // to another craft, or a rush voice whose spell expired, moves its targets in
  // one frame while the filters are still wide open -- a step in gain on a loud
  // signal, i.e. a bang.
  //
  // Per block rather than per sample: the values move on a ~0.3 s time
  // constant, so the error inside one 10 ms block is negligible.
  const float nyquist   = sr * 0.5f;
  const float bandwidth = std::max(20.0f, src->currentHighCutHz - src->currentLowCutHz);
  // Capped: a pathologically narrow band would otherwise ask for an enormous
  // boost and turn filter ringing into the loudest thing in the mix.
  const float bandComp = std::min(28.0f, 1.0f / std::sqrt(std::max(1.0e-4f, bandwidth / nyquist)));

  for(ma_uint64 i = 0; i < frameCount; ++i)
  {
    // Chase the targets.
    src->currentLowCutHz += (targetLow - src->currentLowCutHz) * slew;
    src->currentHighCutHz += (targetHigh - src->currentHighCutHz) * slew;
    src->currentGain += (targetGain - src->currentGain) * slew;

    // Advance the shared pulse phase once; each drive reads it at its own
    // offset below.
    if(pulseHz > 0.0f)
    {
      src->pulsePhase += double(pulseHz) * dt;
      if(src->pulsePhase >= 1.0)
        src->pulsePhase -= std::floor(src->pulsePhase);
    }

    // ...and the gust phase, which is deliberately NOT wrapped: each drive reads
    // it at its own non-integer multiple below (wrapped there, in double
    // precision), so the wander does not repeat, steps nowhere, and the drives
    // never resynchronize.
    if(gustDepth > 0.0f && gustRate > 0.0f)
      src->gustPhase += double(gustRate) * dt;

    float mixed = 0.0f;
    for(uint32_t d = 0; d < drives; ++d)
    {
      // Spread the drives symmetrically about the configured band. With three
      // drives and detune 0.16 that is -16%, 0, +16% -- far enough apart to
      // beat audibly, close enough to still read as one machine.
      const float offset = (drives > 1) ? (float(d) - 0.5f * float(drives - 1)) / (0.5f * float(drives - 1)) : 0.0f;
      float       scale  = 1.0f + detune * offset;

      // Per-engine gust wander. Two incommensurate sines rather than one, so
      // the result is a wander rather than a wobble, and both the rate and the
      // phase differ per drive so no two engines are ever doing the same thing.
      float gust = 0.0f;
      if(gustDepth > 0.0f && gustRate > 0.0f)
      {
        const double p = src->gustPhase;
        const double a = p * (1.0 + 0.37 * double(d)) + 0.61 * double(d);
        const double b = p * (0.53 + 0.19 * double(d)) + 0.29 * double(d);
        gust           = 0.5f
               * (std::sin(float(a - std::floor(a)) * glm::two_pi<float>())
                  + std::sin(float(b - std::floor(b)) * glm::two_pi<float>()));
      }

      // A gust loads the engine: it works harder AND its band shifts, because
      // a drive fighting moving air is not just a louder drive. The band term
      // is a fraction of the amplitude one -- enough to hear as strain, not
      // enough to read as the craft changing size.
      const float gustGain = 1.0f + gustDepth * gust;
      scale *= 1.0f + gustDepth * 0.18f * gust;

      const float aLow  = onePoleCoefficient(src->currentHighCutHz * scale, src->sampleRate);  // upper edge
      const float aHigh = onePoleCoefficient(src->currentLowCutHz * scale, src->sampleRate);   // lower edge

      // White -> two cascaded lowpasses (steeper upper slope, so the drive
      // does not hiss) -> subtract a lowpass to remove everything below the
      // lower edge. What is left is a band of noise whose width IS the
      // throttle. Each drive draws its own noise, so the three are
      // uncorrelated and genuinely beat rather than reinforcing.
      IonDriveSource::DriveState& st    = src->drives[d];
      const float                 white = nextWhiteSample(src->rngState);
      st.lp1 += (white - st.lp1) * aLow;
      st.lp2 += (st.lp1 - st.lp2) * aLow;
      st.hp += (st.lp2 - st.hp) * aHigh;
      float sample = st.lp2 - st.hp;

      // Amplitude pulse at the downwash frequency, one drive out of phase
      // with the next. Three throbs at 120 degrees apart do not cancel, they
      // interleave -- which is what a multi-engine craft actually does.
      if(depth > 0.0f && pulseHz > 0.0f)
      {
        const double phase   = src->pulsePhase + double(d) / double(drives);
        const float  wrapped = float(phase - std::floor(phase));
        const float  pulse   = 1.0f - depth * 0.5f * (1.0f - std::cos(wrapped * glm::two_pi<float>()));
        sample *= pulse;
      }

      mixed += sample * gustGain;
    }

    out[i] = mixed * driveNorm * bandComp * src->currentGain;
  }

  return MA_SUCCESS;
}

// A generator has no timeline: seeking anywhere is trivially "already there".
ma_result ionDriveSeek(ma_data_source* pDataSource, ma_uint64 frameIndex)
{
  (void)pDataSource;
  (void)frameIndex;
  return MA_SUCCESS;
}

ma_result ionDriveGetDataFormat(ma_data_source* pDataSource,
                                ma_format*      pFormat,
                                ma_uint32*      pChannels,
                                ma_uint32*      pSampleRate,
                                ma_channel*     pChannelMap,
                                size_t          channelMapCap)
{
  IonDriveSource* src = asSource(pDataSource);
  if(pFormat != nullptr)
    *pFormat = ma_format_f32;
  if(pChannels != nullptr)
    *pChannels = 1;  // mono; the engine's spatializer pans it
  if(pSampleRate != nullptr)
    *pSampleRate = (src != nullptr) ? src->sampleRate : 48000;
  if(pChannelMap != nullptr && channelMapCap > 0)
    ma_channel_map_init_standard(ma_standard_channel_map_default, pChannelMap, channelMapCap, 1);
  return MA_SUCCESS;
}

ma_result ionDriveGetCursor(ma_data_source* pDataSource, ma_uint64* pCursor)
{
  (void)pDataSource;
  if(pCursor != nullptr)
    *pCursor = 0;
  return MA_SUCCESS;
}

// Reporting "not implemented" for length is what tells miniaudio this source
// is endless, which is exactly what we want -- it never reaches an end and so
// never stops itself.
ma_result ionDriveGetLength(ma_data_source* pDataSource, ma_uint64* pLength)
{
  (void)pDataSource;
  if(pLength != nullptr)
    *pLength = 0;
  return MA_NOT_IMPLEMENTED;
}

const ma_data_source_vtable kIonDriveVTable = {
    ionDriveRead, ionDriveSeek, ionDriveGetDataFormat, ionDriveGetCursor, ionDriveGetLength, nullptr, 0,
};

}  // namespace

ma_result IonDriveSource::init(uint32_t sampleRateHz)
{
  sampleRate = (sampleRateHz > 0) ? sampleRateHz : 48000;
  // A per-instance counter decorrelates the noise of simultaneous voices; the
  // xorshift state must never be zero (a fixed point).
  static std::atomic<uint32_t> s_instanceCounter{0};
  const uint32_t               instance = s_instanceCounter.fetch_add(1, std::memory_order_relaxed);
  rngState                              = 0x9E3779B9u ^ (sampleRate * 2654435761u) ^ ((instance + 1u) * 0x85EBCA6Bu);
  if(rngState == 0)
    rngState = 0x1234567u;

  ma_data_source_config cfg = ma_data_source_config_init();
  cfg.vtable                = &kIonDriveVTable;

  const ma_result result = ma_data_source_init(&cfg, &base);
  initialized            = (result == MA_SUCCESS);
  return result;
}

void IonDriveSource::uninit()
{
  if(!initialized)
    return;
  ma_data_source_uninit(&base);
  initialized = false;
}

void IonDriveSource::setState(const State& state)
{
  if(!initialized)
    return;
  // A non-finite value would stick in the filter and gain state for good.
  for(float v : {state.lowCutHz, state.highCutHz, state.gain, state.pulseRateHz, state.pulseDepth, state.responseTime,
                 state.detune, state.gustDepth, state.gustRateHz})
  {
    if(!std::isfinite(v))
      return;
  }
  targetLowCutHz.store(state.lowCutHz, std::memory_order_relaxed);
  targetHighCutHz.store(state.highCutHz, std::memory_order_relaxed);
  targetGain.store(state.gain, std::memory_order_relaxed);
  pulseRateHz.store(state.pulseRateHz, std::memory_order_relaxed);
  pulseDepth.store(state.pulseDepth, std::memory_order_relaxed);
  responseTime.store(state.responseTime, std::memory_order_relaxed);
  driveCount.store((state.driveCount == 0) ? 1u : ((state.driveCount > kMaxDrives) ? kMaxDrives : state.driveCount),
                   std::memory_order_relaxed);
  detune.store(state.detune, std::memory_order_relaxed);
  gustDepth.store(state.gustDepth, std::memory_order_relaxed);
  gustRateHz.store(state.gustRateHz, std::memory_order_relaxed);
}

}  // namespace audio
