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

// ProfilerGpuTimer result validity: a section reports a GPU time only once
// the resolve of its latest use completed, never the timestamps an older use
// left in the readback buffer.
//
// The provider checks call the time provider directly on a timeline that
// never queries by itself (configuration-change delay longer than the test),
// and control when each command list executes: before, after, or never. The
// timeline checks drive nvutils::ProfilerTimeline as an app does: the frame
// samples it accepts while the GPU falls behind, and an update section that
// reports once its held-back list executed.
//
// Durations are timing, not data: no RESULT lines.

#include "sync_test_util.hpp"

#include <cmath>
#include <string>
#include <vector>

#include <nvdx12/profiler_dx12.hpp>

namespace {

using synctest::ComPtr;
using FrameSectionID  = nvutils::ProfilerTimeline::FrameSectionID;
using AsyncSectionID  = nvutils::ProfilerTimeline::AsyncSectionID;
using UpdateSectionID = nvutils::ProfilerTimeline::UpdateSectionID;

// Exposes the time provider the timeline calls.
struct TimerProbe : nvdx12::ProfilerGpuTimer
{
  bool frameTime(FrameSectionID sec, double& time) { return m_timeProvider.frameFunction(sec, time); }
  bool asyncTime(AsyncSectionID sec, double& time) { return m_timeProvider.asyncFunction(sec, time); }
  bool updateTime(UpdateSectionID sec, double& time) { return m_timeProvider.updateFunction(sec, time); }
  bool tagged(D3D12_COMMAND_LIST_TYPE type) const { return (m_writeImmediateSupport & (1u << type)) != 0; }
};

// A direct command list that records now and executes when the test says.
struct List
{
  ComPtr<ID3D12CommandAllocator>     allocator;
  ComPtr<ID3D12GraphicsCommandList7> cmd;

  bool begin(const TestEnv& env)
  {
    return SUCCEEDED(env.ctx.getDevice()->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)))
           && SUCCEEDED(env.ctx.getDevice()->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(),
                                                               nullptr, IID_PPV_ARGS(&cmd)));
  }
  bool close() { return SUCCEEDED(cmd->Close()); }
  bool execute(const TestEnv& env)
  {
    return SUCCEEDED(env.directQueue.waitForValue(env.directQueue.submit(cmd.Get())));
  }
};

// GPU work inside a section, so that its two timestamps differ.
struct Work
{
  nvdx12::Buffer            src, dst;
  static constexpr uint64_t kSize = 4ull << 20;

  bool init(const TestEnv& env)
  {
    return synctest::makeBuffer(env, src, kSize, nvdx12::MemoryUsage::eDevice)
           && synctest::makeBuffer(env, dst, kSize, nvdx12::MemoryUsage::eDevice);
  }
  void record(ID3D12GraphicsCommandList* cmd) const
  {
    for(int i = 0; i < 4; i++)
      cmd->CopyBufferRegion(dst.buffer.Get(), 0, src.buffer.Get(), 0, kSize);
  }
  void deinit(const TestEnv& env)
  {
    synctest::destroy(env, src);
    synctest::destroy(env, dst);
  }
};

bool validDuration(double time)
{
  return std::isfinite(time) && time >= 0.0 && time < 10'000'000.0;
}

void testProvider(const TestEnv& env, nvutils::ProfilerManager& manager, const Work& work)
{
  auto              check  = env.check;
  const std::string prefix = "ProfilerGpuTimer: ";

  nvutils::ProfilerTimeline::CreateInfo info;
  info.name                           = "conformance provider";
  info.frameConfigDelay               = 1u << 30;  // the timeline never queries during the test
  nvutils::ProfilerTimeline* timeline = manager.createTimeline(info);
  TimerProbe                 timer;
  timer.init(timeline, env.ctx.getDevice(), env.directQueue.getQueue(), false);

  if(!timer.tagged(D3D12_COMMAND_LIST_TYPE_DIRECT))
  {
    env.skip(prefix + "resolve tags", "no WriteBufferImmediate on direct lists: untagged fallback");
  }
  else
  {
    // Every use of a frame section below lands on the same queries: section
    // 0 of a frame of the same sub-frame (4 frames apart).
    auto frameUse = [&](List& list, bool withWork) {
      for(uint32_t i = 0; i < nvutils::ProfilerTimeline::MAX_FRAME_DELAY; i++)
        timeline->frameAdvance();
      list.begin(env);
      FrameSectionID sec = timer.cmdFrameBeginSection(list.cmd.Get(), "section");
      if(withWork)
        work.record(list.cmd.Get());
      timer.cmdFrameEndSection(list.cmd.Get(), sec);
      list.close();
      return sec;
    };

    double         time = -1.0;
    List           pending;
    FrameSectionID sec = frameUse(pending, true);
    check(!timer.frameTime(sec, time), prefix + "a frame section whose list has not executed reports nothing");

    List resolved;
    sec                 = frameUse(resolved, true);
    const bool executed = resolved.execute(env);
    check(executed && timer.frameTime(sec, time) && validDuration(time) && time > 0.0,
          prefix + "a frame section reports a positive duration once its resolve completed");
    check(!timer.frameTime(sec, time), prefix + "a frame section result is read once");

    // Same queries, frame without the section: nothing, not the older frame's time.
    for(uint32_t i = 0; i < nvutils::ProfilerTimeline::MAX_FRAME_DELAY; i++)
      timeline->frameAdvance();
    check(!timer.frameTime(sec, time), prefix + "no stale value in a later frame where the section was skipped");

    // GPU behind: the previous use completed (unread), the new use has not executed.
    List older, newer;
    frameUse(older, true);
    older.execute(env);
    sec = frameUse(newer, true);
    check(!timer.frameTime(sec, time), prefix + "an older completed use is not reported for a use still in flight");
    newer.execute(env);

    // An empty section is valid at zero duration (no `t1 > t0` requirement).
    List empty;
    sec = frameUse(empty, false);
    empty.execute(env);
    check(timer.frameTime(sec, time) && validDuration(time), prefix + "an empty frame section reports a valid duration");

    // Async sections: unavailable while begun or in flight, then report the
    // latest completed use on every read.
    List asyncList;
    asyncList.begin(env);
    AsyncSectionID async = timer.cmdAsyncBeginSection(asyncList.cmd.Get(), "async");
    check(!timer.asyncTime(async, time), prefix + "an async section begun but not ended reports nothing");
    work.record(asyncList.cmd.Get());
    timer.cmdAsyncEndSection(asyncList.cmd.Get(), async);
    asyncList.close();
    check(!timer.asyncTime(async, time), prefix + "an async section whose list has not executed reports nothing");
    asyncList.execute(env);
    double first = -1.0, second = -1.0;
    check(timer.asyncTime(async, first) && timer.asyncTime(async, second) && first == second && validDuration(first) && first > 0.0,
          prefix + "a completed async section reports the same duration on every read");

    List asyncAgain;
    asyncAgain.begin(env);
    AsyncSectionID again = timer.cmdAsyncBeginSection(asyncAgain.cmd.Get(), "async");
    work.record(asyncAgain.cmd.Get());
    timer.cmdAsyncEndSection(asyncAgain.cmd.Get(), again);
    asyncAgain.close();
    check(again.id == async.id && !timer.asyncTime(again, time),
          prefix + "a new use of an async section hides the previous result until it completes");
    asyncAgain.execute(env);
    check(timer.asyncTime(again, time) && validDuration(time), prefix + "the new async use reports once completed");

    // Update sections: unavailable while in flight, then readable while the
    // timeline keeps asking (it stops once the section reported).
    List updateList;
    updateList.begin(env);
    UpdateSectionID update = timer.cmdUpdateBeginSection(updateList.cmd.Get(), "update");
    work.record(updateList.cmd.Get());
    timer.cmdUpdateEndSection(updateList.cmd.Get(), update);
    updateList.close();
    check(!timer.updateTime(update, time), prefix + "an update section whose list has not executed reports nothing");
    updateList.execute(env);
    first = second = -1.0;
    check(timer.updateTime(update, first) && timer.updateTime(update, second) && first == second && validDuration(first) && first > 0.0,
          prefix + "a completed update section reports on every read");
  }

  // Copy lists cannot write TIMESTAMP queries: their sections record none and report zero.
  {
    for(uint32_t i = 0; i < nvutils::ProfilerTimeline::MAX_FRAME_DELAY; i++)
      timeline->frameAdvance();
    FrameSectionID  frameSec{};
    AsyncSectionID  asyncSec{};
    UpdateSectionID updateSec{};
    const bool      executed =
        synctest::runOnce(env, env.copyQueue.queue.Get(), D3D12_COMMAND_LIST_TYPE_COPY, [&](ID3D12GraphicsCommandList7* cmd) {
          frameSec = timer.cmdFrameBeginSection(cmd, "copy frame");
          work.record(cmd);
          timer.cmdFrameEndSection(cmd, frameSec);
          asyncSec = timer.cmdAsyncBeginSection(cmd, "copy async");
          timer.cmdAsyncEndSection(cmd, asyncSec);
          updateSec = timer.cmdUpdateBeginSection(cmd, "copy update");
          timer.cmdUpdateEndSection(cmd, updateSec);
        });
    double frameTime = -1.0, asyncTime = -1.0, updateTime = -1.0;
    check(executed && timer.frameTime(frameSec, frameTime) && frameTime == 0.0 && timer.asyncTime(asyncSec, asyncTime)
              && asyncTime == 0.0 && timer.updateTime(updateSec, updateTime) && updateTime == 0.0,
          prefix + "sections on a copy list record no timestamps and report zero");
  }

  timeline->frameAdvance();
  timer.deinit();
  manager.destroyTimeline(timeline);
}

// The timeline as an app drives it: one section per frame, read 4 frames
// later. While the lists are held back (GPU behind), no sample is accepted.
void testTimeline(const TestEnv& env, nvutils::ProfilerManager& manager, const Work& work)
{
  auto              check  = env.check;
  const std::string prefix = "ProfilerGpuTimer + ProfilerTimeline: ";

  nvutils::ProfilerTimeline::CreateInfo info;
  info.name                           = "conformance timeline";
  info.frameConfigDelay               = 0;  // no warm-up reset: frame c's results are read at the end of frame c + 3
  nvutils::ProfilerTimeline* timeline = manager.createTimeline(info);
  TimerProbe                 timer;
  timer.init(timeline, env.ctx.getDevice(), env.directQueue.getQueue(), false);

  auto samples = [&]() {
    nvutils::ProfilerTimeline::TimerInfo timerInfo;
    std::string                          api;
    return timeline->getFrameTimerInfo("frame", timerInfo, api) ? timerInfo.numAveraged : 0u;
  };

  // The timeline starts in frame 0 (empty here). Frames 1..16 executed right
  // away: the timeline reads frame c - 3 at the end of frame c once more than
  // frameDelay frames ran, i.e. frames 2..13 at the ends of frames 5..16.
  for(uint32_t f = 0; f < 16; f++)
  {
    timeline->frameAdvance();
    List list;
    list.begin(env);
    {
      auto section = timer.cmdFrameSection(list.cmd.Get(), "frame");
      work.record(list.cmd.Get());
    }
    list.close();
    list.execute(env);
  }
  timeline->frameAdvance();  // ends frame 16
  const uint32_t executed = samples();

  // Frames 17..24 held back: the ends of frames 17..19 read the executed
  // frames 14..16, those of 20..24 read held-back frames and accept nothing.
  std::vector<List> held(8);
  for(List& list : held)
  {
    list.begin(env);
    {
      auto section = timer.cmdFrameSection(list.cmd.Get(), "frame");
      work.record(list.cmd.Get());
    }
    list.close();
    timeline->frameAdvance();
  }
  const uint32_t behind = samples();
  for(List& list : held)
    list.execute(env);

  check(executed == 12, prefix + "12 samples from 16 completed frames (frames 2..13), got " + std::to_string(executed));
  if(!timer.tagged(D3D12_COMMAND_LIST_TYPE_DIRECT))
    env.skip(prefix + "samples while the GPU is behind", "no WriteBufferImmediate on direct lists: untagged fallback");
  else
    check(behind - executed == 3, prefix + "only the 3 completed frames add samples while the GPU is behind (got "
                                      + std::to_string(behind - executed) + ")");

  timer.deinit();
  manager.destroyTimeline(timeline);
}

// An update section recorded once: while its list is held back the timeline
// keeps it pending, and it reports once the list ran.
void testUpdateTimeline(const TestEnv& env, nvutils::ProfilerManager& manager, const Work& work)
{
  auto              check  = env.check;
  const std::string prefix = "ProfilerGpuTimer + ProfilerTimeline: ";

  nvutils::ProfilerTimeline::CreateInfo info;
  info.name                           = "conformance update";
  info.updateResetWhenIdle            = false;  // the row keeps its last measurement
  nvutils::ProfilerTimeline* timeline = manager.createTimeline(info);
  TimerProbe                 timer;
  timer.init(timeline, env.ctx.getDevice(), env.directQueue.getQueue(), false);

  auto updateInfo = [&]() {
    nvutils::ProfilerTimeline::Snapshot snapshot;
    timeline->getUpdateSnapshot(snapshot);
    for(size_t i = 0; i < snapshot.timerNames.size(); i++)
    {
      if(snapshot.timerNames[i] == "update")
        return snapshot.timerInfos[i];
    }
    return nvutils::ProfilerTimeline::TimerInfo{};
  };

  // Recorded in frame 1, read at the end of frame 4, then again at the end of frame 8.
  timeline->frameAdvance();
  List list;
  list.begin(env);
  {
    auto section = timer.cmdUpdateSection(list.cmd.Get(), "update");
    work.record(list.cmd.Get());
  }
  list.close();
  for(uint32_t i = 0; i < nvutils::ProfilerTimeline::MAX_FRAME_DELAY; i++)
    timeline->frameAdvance();
  const uint32_t behind = updateInfo().emitCount;

  const bool executed = list.execute(env);
  for(uint32_t i = 0; i < nvutils::ProfilerTimeline::MAX_FRAME_DELAY; i++)
    timeline->frameAdvance();
  const nvutils::ProfilerTimeline::TimerInfo after = updateInfo();

  if(!timer.tagged(D3D12_COMMAND_LIST_TYPE_DIRECT))
    env.skip(prefix + "update section while the GPU is behind", "no WriteBufferImmediate on direct lists: untagged fallback");
  else
    check(behind == 0, prefix + "an update section in flight is not reported (got " + std::to_string(behind) + " measurements)");
  check(executed && after.emitCount == 1 && validDuration(after.gpu.last) && after.gpu.last > 0.0,
        prefix + "an update section held back reports once its list executed (got " + std::to_string(after.emitCount) + " measurements)");

  timer.deinit();
  manager.destroyTimeline(timeline);
}

}  // namespace

void runProfilerSuite(const TestEnv& env)
{
  Work work;
  if(!env.check(work.init(env), "ProfilerGpuTimer: work buffers"))
  {
    work.deinit(env);
    return;
  }
  nvutils::ProfilerManager manager;
  testProvider(env, manager, work);
  testTimeline(env, manager, work);
  testUpdateTimeline(env, manager, work);
  work.deinit(env);
}
