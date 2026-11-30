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

// =========================================================================
// LoadingScreen: full-window splash + log overlay used while the heavy
// renderer init progresses across frames.
//
// A plain helper rather than a dxapp::IAppElement, because the splash UI
// must:
//   * be drawable from inside ForestElement::onUIRender (so it can be hidden
//     deterministically the frame the renderer becomes ready), and
//   * mirror nvutils::Logger output even before any dxapp::IAppElement has
//     been created (the log callback is installed at the start of
//     runApplication()).
//
// Lifetime:
//   1) installLogCallback() is called as soon as runApplication() begins; it
//      points nvutils::Logger at the singleton's ring buffer so all LOG*
//      output -- including the Streamline / NGX / SwapChain init logs that
//      precede the GLFW window -- is captured.
//   2) loadSplashTexture(...) is called from ForestElement::onAttach with
//      the application's context and descriptor heap plus the in-memory
//      bytes of the embedded splash JPG (see
//      app_resources::getSplashJpg); we are still on the main thread before
//      Application::run() so there is no queue race.
//   3) drawFullscreen() is called every frame while the loader is pumping
//      its stages; once the last stage finishes we stop calling it and
//      destroySplashTexture() releases the GPU resources.
//
// The loading-overlay log is intentionally lock-protected and decoupled from
// the standalone log element: its draw body is private and the loading
// screen needs a specialized embedded view. Once loading completes, the app
// uses the standalone log window.
// =========================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <glm/glm.hpp>
#include <imgui/imgui.h>
#include <nvutils/logger.hpp>

#include "dx12/dx12_common.hpp"
#include "dx12/dx12_context.hpp"
#include "dx12/dx12_resources.hpp"
#include "dx12/dx12_descriptor_heap.hpp"

class LoadingScreen
{
public:
  // Singleton: the nvutils::Logger callback is installed before any ImGui
  // / D3D12 context exists, so we need a stable address to dispatch into.
  // The instance is constructed lazily on first access; destruction is
  // tied to program exit, after all elements (and the device) have been
  // torn down.
  static LoadingScreen& instance();

  // Forward all subsequent LOG* calls to the loading overlay and, when
  // supplied, a second sink such as the standalone log element. Call exactly
  // once at the start of runApplication() so startup logs are captured as well.
  static void installLogCallback(nvutils::Logger::LogCallback secondarySink = {});

  // Wall-clock reference for "how long did this application take to become
  // usable". markStartupBegin() is called at the top of runApplication(),
  // secondsSinceStartupBegin() when the loader finishes and the UI becomes
  // interactive. Lives here rather than in main.cpp because the two ends
  // are in different translation units, and LoadingScreen is already the
  // module that spans the whole startup (it owns the startup log sink).
  //
  // The reference is steady_clock, so it is immune to wall-clock jumps,
  // and it excludes anything before main() -- process creation, DLL load
  // and static init are not counted.
  //
  // excludeFromStartup() discounts a stretch that elapsed but was not the
  // application working: specifically the startup config dialog, which is
  // the user deciding and can be minutes. It accumulates rather than
  // resetting the reference, because on the interactive path the dialog
  // opens AFTER the D3D12 / Streamline bring-up -- resetting there would
  // throw away the several seconds that are the most interesting part of
  // the measurement.
  static void   markStartupBegin();
  static void   excludeFromStartup(double seconds);
  static double secondsSinceStartupBegin();

  // Decode an in-memory image blob (any format stb_image accepts:
  // JPG/PNG/etc.) into a D3D12 texture and write its SRV into an image
  // slot of `heap`, whose GPU handle is the ImGui texture id. The bytes
  // typically come from app_resources::getSplashJpg(), which returns the
  // JPG embedded in the executable via the .rc resource script --
  // decoupling this function from the resource lookup keeps LoadingScreen
  // free of the resource headers. `heap` must outlive the texture
  // (destroySplashTexture releases its slot). On failure
  // (zero-size buffer, decode error) returns false and emits LOGW;
  // drawFullscreen() then falls back to a flat dark background. Must be
  // called before drawFullscreen and before any concurrent submits on the
  // context's queue happen (the upload submits and waits on the direct queue).
  // `linearOutput`: the swapchain takes linear color (scRGB), so the texture
  // decodes sRGB on read; otherwise the bytes go to the display as they are.
  bool loadSplashTexture(dx12::Context& context, dx12::DescriptorHeapManager& heap, const void* imageData, size_t imageSize, bool linearOutput);

  // Tear down the splash texture and its heap slot. Safe to call multiple
  // times. Must be called BEFORE the device is destroyed.
  void destroySplashTexture();

  // Render the splash + 50%-opacity log overlay over the entire main
  // viewport. `stageLabel` and the progress bar (`progress01`, 0..1) go in a
  // banner centered on the viewport, with the cold-cache notice under them
  // once noteCacheRebuild() has fired. Both arguments may be null/negative;
  // the bar is hidden in that case.
  void drawFullscreen(const char* stageLabel, float progress01 = -1.0f);

  // Called by a loader that misses an on-disk cache and rebuilds it: adds a
  // sticky line under the progress bar saying why this run is slow, since a
  // cold-cache load several times longer than usual otherwise reads as a hang.
  // Thread-safe; the wording does not depend on which cache missed, so several
  // misses collapse into the one line, and it stays up until the splash goes.
  void noteCacheRebuild();

  // Append one log line to the ring buffer. Thread-safe.
  void addLog(uint32_t level, const std::string& msg);

  // Copy every captured log line to the system clipboard, joined by '\n'.
  // Useful for the "Copy log" menu-bar item shown while loading: lets the user paste a
  // full diagnostic transcript into a bug report without needing to
  // mouse-select 4000+ lines inside the standalone Log panel. Call from
  // the UI thread (ImGui's clipboard is not thread-safe); the lines are
  // snapshotted under the same mutex as addLog.
  void copyLogToClipboard() const;

  // During threaded startup, queue operations are handed back to the render
  // thread: workers record on their own command allocators, while the thread
  // driving the application owns queue submission and idle waits
  // (docs/DX12_PORTING_GUIDE.md section 11). dx12::Context::setMainThreadDispatch
  // routes dx12::ScopeCommandList submits through dispatchToMainThreadAndWait.
  void beginMainThreadDispatch();
  void endMainThreadDispatch();
  void dispatchToMainThreadAndWait(std::function<void()> function);
  bool pumpMainThreadDispatch();

  // Blocks the calling (render) thread until a worker hands off a task or
  // `timeout` elapses, whichever comes first.  This is what paces the splash:
  // without it the render loop spins as fast as the driver will take empty
  // submissions, and a wake-on-handoff wait costs the loader no latency
  // because a queued task returns immediately.
  void waitForMainThreadTask(std::chrono::milliseconds timeout);

private:
  LoadingScreen() = default;
  ~LoadingScreen();
  LoadingScreen(const LoadingScreen&)            = delete;
  LoadingScreen& operator=(const LoadingScreen&) = delete;

  // Renders the log child window.
  void drawLogBody();

  // Lazily resolve the per-level text colors. Must be called from a
  // place that has the ImGui context bound (inside drawFullscreen).
  void ensureColors();

  // D3D12 resources for the splash texture, owned by this class. A private
  // allocator rather than Renderer's, because the splash exists before the
  // renderer's init stages have run -- the very phase it covers; keeping the
  // allocation scope here makes that lifetime impossible to get wrong from
  // outside. The slot's GPU handle is the ImGui texture id (ImGui samples with
  // its own static sampler).
  dx12::ResourceAllocator      m_allocator;
  dx12::DescriptorHeapManager* m_heap{nullptr};
  dx12::Image                  m_image{};
  uint32_t                     m_imageSlot     = dx12::kInvalidSlot;
  glm::uvec2                   m_imageSize     = {0, 0};
  bool                         m_textureLoaded = false;

  // Log ring buffer. One entry per LOG* call; rendered as ImGui text.
  // We keep the level so the renderer can color-code it. Capped to
  // kMaxLines so a runaway loop during init can't blow up memory.
  struct Line
  {
    uint32_t    level;
    std::string text;
  };
  static constexpr size_t kMaxLines = 4096;

  // Set once by noteCacheRebuild(); read every frame by drawFullscreen().
  std::atomic<bool> m_cacheRebuild{false};

  mutable std::mutex m_logMutex;
  std::vector<Line>  m_lines;
  // True when the last logged fragment ended with '\n' (or there are no
  // lines yet).  Used by addLog to merge ScopedTimer's split fragments
  // ("| | header " + " -> N ms\n") into a single Line so the splash log
  // matches the console layout.  Guarded by m_logMutex.
  bool              m_lastLineComplete = true;
  ImVec4            m_levelColors[8] = {};
  bool              m_colorsReady    = false;

  struct MainThreadTask
  {
    std::function<void()>   function;
    std::mutex              mutex;
    std::condition_variable completion;
    bool                    done = false;
    std::exception_ptr      exception;
  };

  std::thread::id                             m_mainThreadId{};
  std::atomic<bool>                           m_mainThreadDispatchEnabled{false};
  std::mutex                                  m_mainThreadTaskMutex;
  std::condition_variable                     m_mainThreadTaskArrived;
  std::deque<std::shared_ptr<MainThreadTask>> m_mainThreadTasks;
};
