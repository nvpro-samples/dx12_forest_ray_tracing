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

#include "loading_screen.hpp"

#include <algorithm>
#include <cassert>
#include <cfloat>
#include <climits>
#include <cstdio>
#include <utility>

#include <stb/stb_image.h>

#include <imgui/imgui_internal.h>

#include <nvdx12/async_uploader.hpp>

#include "app_ui.hpp"
#include "dx12/dx12_commands.hpp"

LoadingScreen& LoadingScreen::instance()
{
  static LoadingScreen s;
  return s;
}

void LoadingScreen::beginMainThreadDispatch()
{
  m_mainThreadId = std::this_thread::get_id();
  m_mainThreadDispatchEnabled.store(true, std::memory_order_release);
}

void LoadingScreen::endMainThreadDispatch()
{
  m_mainThreadDispatchEnabled.store(false, std::memory_order_release);
  assert(m_mainThreadTasks.empty());
}

void LoadingScreen::dispatchToMainThreadAndWait(std::function<void()> function)
{
  if(!m_mainThreadDispatchEnabled.load(std::memory_order_acquire) || std::this_thread::get_id() == m_mainThreadId)
  {
    function();
    return;
  }

  auto task      = std::make_shared<MainThreadTask>();
  task->function = std::move(function);
  {
    std::lock_guard<std::mutex> lock(m_mainThreadTaskMutex);
    m_mainThreadTasks.push_back(task);
  }
  // Wake the render thread immediately: it parks in waitForMainThreadTask
  // between splash frames, so without this the handoff would sit in the queue
  // until the next frame tick.
  m_mainThreadTaskArrived.notify_all();

  std::unique_lock<std::mutex> lock(task->mutex);
  task->completion.wait(lock, [&task] { return task->done; });
  if(task->exception)
    std::rethrow_exception(task->exception);
}

bool LoadingScreen::pumpMainThreadDispatch()
{
  std::shared_ptr<MainThreadTask> task;
  {
    std::lock_guard<std::mutex> lock(m_mainThreadTaskMutex);
    if(m_mainThreadTasks.empty())
      return false;
    task = std::move(m_mainThreadTasks.front());
    m_mainThreadTasks.pop_front();
  }

  try
  {
    task->function();
  }
  catch(...)
  {
    task->exception = std::current_exception();
  }

  {
    std::lock_guard<std::mutex> lock(task->mutex);
    task->done = true;
  }
  task->completion.notify_one();
  return true;
}

void LoadingScreen::waitForMainThreadTask(std::chrono::milliseconds timeout)
{
  std::unique_lock<std::mutex> lock(m_mainThreadTaskMutex);
  m_mainThreadTaskArrived.wait_for(lock, timeout, [this] { return !m_mainThreadTasks.empty(); });
}

LoadingScreen::~LoadingScreen()
{
  // The owner is expected to call destroySplashTexture() before the device
  // dies. We assert here in DEBUG to catch missed teardowns; in release we
  // silently leak the D3D12 resource to avoid crashing during shutdown.
  assert(!m_textureLoaded && "destroySplashTexture() must be called before LoadingScreen is destroyed");
}

namespace {
// Set once by markStartupBegin(). Not atomic: every access runs on the main
// thread (runApplication's first statements, the config dialog, and the
// loader-finished frame in ForestElement::onUIRender).
std::chrono::steady_clock::time_point g_startupBegin{};
double                                g_startupExcludedSeconds = 0.0;
}  // namespace

void LoadingScreen::markStartupBegin()
{
  g_startupBegin           = std::chrono::steady_clock::now();
  g_startupExcludedSeconds = 0.0;
}

void LoadingScreen::excludeFromStartup(double seconds)
{
  if(seconds > 0.0)
    g_startupExcludedSeconds += seconds;
}

double LoadingScreen::secondsSinceStartupBegin()
{
  if(g_startupBegin == std::chrono::steady_clock::time_point{})
    return 0.0;  // markStartupBegin() was never called
  const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_startupBegin).count();
  return std::max(0.0, elapsed - g_startupExcludedSeconds);
}

void LoadingScreen::installLogCallback(nvutils::Logger::LogCallback secondarySink)
{
  // Keep the specialized loading overlay and the application's regular log
  // element fed by the same callback. runApplication clears the callback when
  // it returns, before the function-local singleton is destroyed.
  LoadingScreen& self = instance();
  nvutils::Logger::getInstance().setLogCallback(
      [&self, secondarySink = std::move(secondarySink)](nvutils::Logger::LogLevel lvl, const std::string& msg) {
        self.addLog(uint32_t(lvl), msg);
        if(secondarySink)
        {
          secondarySink(lvl, msg);
        }
      });
}

void LoadingScreen::addLog(uint32_t level, const std::string& msg)
{
  std::lock_guard<std::mutex> lock(m_logMutex);

  // ScopedTimer / printf-style logging emits a single "logical line" as
  // multiple LOGI fragments (e.g. "| | Loading scattered objects " then
  // " -> 31.350 ms\n").  nvutils::Logger preserves visual layout on the
  // console because writes don't insert newlines; we have to mirror
  // that behavior by appending each fragment to the last line until a
  // '\n' arrives.  Without this the splash log shows orphaned "-> N ms"
  // lines and breaks the indentation the user expects to see.
  if(!m_lines.empty() && !m_lastLineComplete)
  {
    m_lines.back().text += msg;
  }
  else
  {
    if(m_lines.size() >= kMaxLines)
    {
      // Drop the oldest line. The O(n) front erase is fine: kMaxLines bounds
      // it and addLog is not on a hot path.
      m_lines.erase(m_lines.begin(), m_lines.begin() + (m_lines.size() - kMaxLines + 1));
    }
    m_lines.push_back({level, msg});
  }
  // Strip the trailing '\n' once we've decided this fragment closes the
  // current line; ImGui::TextUnformatted draws each Line on its own row
  // so a literal newline at the end would render as a blank gap.
  if(!m_lines.empty() && !m_lines.back().text.empty() && m_lines.back().text.back() == '\n')
  {
    m_lines.back().text.pop_back();
    m_lastLineComplete = true;
  }
  else
  {
    m_lastLineComplete = false;
  }
}

bool LoadingScreen::loadSplashTexture(dx12::Context& context, dx12::DescriptorHeapManager& heap, const void* imageData, size_t imageSize, bool linearOutput)
{
  if(m_textureLoaded)
  {
    LOGW("LoadingScreen::loadSplashTexture called twice; ignoring second call.\n");
    return true;
  }

  if(imageData == nullptr || imageSize == 0)
  {
    LOGW("Splash image: empty resource buffer; flat-background fallback will be used.\n");
    return false;
  }

  // 1) Decode the in-memory blob. RGBA8 keeps the upload trivially aligned;
  // step 3 picks the sRGB view only for the linear scRGB swapchain.
  // stbi_load_from_memory takes an int32_t byte count, so guard against
  // > INT_MAX (would never happen for a splash image, but keeps the
  // cast honest).
  int32_t w = 0, h = 0, comp = 0;
  if(imageSize > size_t(INT_MAX))
  {
    LOGW("Splash image: buffer too large (%zu bytes) for stb_image; skipping.\n", imageSize);
    return false;
  }
  stbi_uc* pixels =
      stbi_load_from_memory(static_cast<const stbi_uc*>(imageData), static_cast<int32_t>(imageSize), &w, &h, &comp, 4);
  if(pixels == nullptr || w <= 0 || h <= 0)
  {
    LOGW("Splash image decode failed: %s\n", stbi_failure_reason() ? stbi_failure_reason() : "unknown error");
    if(pixels)
      stbi_image_free(pixels);
    return false;
  }
  m_imageSize = {uint32_t(w), uint32_t(h)};

  // 2) A private allocator on the application's heap, not Renderer::m_alloc:
  // the renderer is init'd during the phase this splash covers.
  if(!m_allocator.init(&context, &heap))
  {
    LOGW("Splash allocator creation failed; skipping splash texture\n");
    stbi_image_free(pixels);
    return false;
  }
  m_heap = &heap;

  // 3) Create the GPU texture. ImGui writes what it samples: an SDR swapchain
  // takes the sRGB bytes as they are, a linear (scRGB) one needs them decoded
  // on read by an sRGB format. The texture is only a copy destination and a
  // sampled image (no UAV).
  D3D12_RESOURCE_DESC1 imageDesc = DEFAULT_D3D12_RESOURCE_DESC1;
  imageDesc.Width                = m_imageSize.x;
  imageDesc.Height               = m_imageSize.y;
  imageDesc.Format               = linearOutput ? DXGI_FORMAT_R8G8B8A8_UNORM_SRGB : DXGI_FORMAT_R8G8B8A8_UNORM;
  imageDesc.Flags                = D3D12_RESOURCE_FLAG_NONE;

  HRESULT res = m_allocator.createImage(m_image, imageDesc);
  if(FAILED(res))
  {
    LOGW("Splash createImage failed (%s); skipping splash texture\n", dx12::hresultToString(res).c_str());
    stbi_image_free(pixels);
    destroySplashTexture();
    return false;
  }
  dx12::setDebugName(m_image.image.Get(), "Splash");

  // 4) Upload the pixels through a transient uploader on the direct queue.
  // This runs from ForestElement::onAttach, before Application::run(), so
  // the queue is not yet contended; the flush submits and the wait blocks here.
  // The block size gives the image's staging a dedicated block.
  const size_t            dataBytes = size_t(w) * size_t(h) * 4;
  const nvdx12::QueueInfo queue     = context.queueTimeline()->getQueueInfo();
  nvdx12::AsyncUploader   uploader;
  res = uploader.init(
      {.allocator = &m_allocator, .transferQueue = queue, .targetQueue = queue, .blockSize = dataBytes, .keepBlockCount = 0, .debugName = "Splash upload"});
  if(SUCCEEDED(res))
  {
    res = uploader.appendImage(m_image, dataBytes, pixels, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
  }
  if(SUCCEEDED(res))
  {
    res = uploader.flushPending();
  }
  if(SUCCEEDED(res))
  {
    res = uploader.waitForCompletion();
  }
  if(FAILED(res))
  {
    LOGW("Splash upload failed (%s); skipping splash texture\n", dx12::hresultToString(res).c_str());
    uploader.deinit();
    stbi_image_free(pixels);
    destroySplashTexture();
    return false;
  }
  uploader.deinit();

  stbi_image_free(pixels);

  // 5) Write the SRV into an image slot of the shared heap; its GPU handle
  // is the ImTextureID used inside Begin()/AddImage. ImGui samples with its
  // own static sampler (linear, clamp); the UV crop in drawFullscreen keeps
  // the coordinates inside [0, 1].
  m_imageSlot = heap.acquireSlots();
  if(m_imageSlot == dx12::kInvalidSlot || FAILED(heap.writeSampledImageDescriptor(m_imageSlot, m_image)))
  {
    LOGW("Splash descriptor creation failed; skipping splash texture\n");
    destroySplashTexture();
    return false;
  }

  m_textureLoaded = true;
  // Deliberately silent on success: the splash is purely cosmetic and
  // a "loaded N bytes" line just adds noise to the on-screen log that
  // mirrors the console (the user actually wants to see the loader's
  // progress, not the loader's own setup). Failures still log via the
  // LOGW paths above so a missing resource is still diagnosable.
  return true;
}

void LoadingScreen::destroySplashTexture()
{
  // Caller is responsible for draining the device before reaching here:
  // the splash descriptor was referenced by ImGui's draw list up to the
  // previous frame, and releasing the slot and the resource while that frame
  // may still sample them is a use-after-free on the GPU, so the
  // forest_element call site does the drain first.

  if(m_imageSlot != dx12::kInvalidSlot && m_heap != nullptr)
  {
    m_heap->releaseSlots(m_imageSlot);
  }
  m_imageSlot = dx12::kInvalidSlot;
  if(m_image)
  {
    m_allocator.destroyImage(m_image);
  }
  m_image = {};
  m_allocator.deinit();
  m_heap          = nullptr;
  m_textureLoaded = false;
  m_imageSize     = {0, 0};
}

void LoadingScreen::ensureColors()
{
  if(m_colorsReady)
    return;

  ImGuiContext& g                                    = *GImGui;
  m_levelColors[nvutils::Logger::LogLevel::eINFO]    = g.Style.Colors[ImGuiCol_Text];
  m_levelColors[nvutils::Logger::LogLevel::eWARNING] = app_ui::uiColor(1.0f, 0.5f, 0.0f);
  m_levelColors[nvutils::Logger::LogLevel::eERROR]   = app_ui::uiColor(1.0f, 0.0f, 0.0f);
  m_levelColors[nvutils::Logger::LogLevel::eDEBUG]   = app_ui::uiColor(0.5f, 0.5f, 1.0f);
  m_levelColors[nvutils::Logger::LogLevel::eSTATS]   = app_ui::uiColor(0.0f, 0.75f, 0.0f);
  m_levelColors[nvutils::Logger::LogLevel::eOK]      = app_ui::uiColor(0.0f, 1.0f, 0.0f);
  m_colorsReady                                      = true;
}

void LoadingScreen::drawLogBody()
{
  ensureColors();

  // Snapshot under the lock so the rendering side never sees a torn
  // string. Copy is cheap relative to actual frame time and avoids
  // holding the mutex during ImGui::TextUnformatted (which can be slow
  // on the first frame as the font atlas warms up).
  std::vector<Line> linesCopy;
  {
    std::lock_guard<std::mutex> lock(m_logMutex);
    linesCopy = m_lines;
  }

  // AlwaysVerticalScrollbar makes the scroll track visible even before
  // content overflows -- without it the user sees a borderless rectangle
  // of text and can't tell that the panel scrolls.  HorizontalScrollbar
  // keeps very long single lines (file paths, descriptor dumps) readable.
  ImGui::BeginChild("##log_body", ImVec2(0, 0), true, ImGuiWindowFlags_HorizontalScrollbar | ImGuiWindowFlags_AlwaysVerticalScrollbar);

  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0, 0));
  ImGuiContext& g                = *GImGui;
  const ImVec4  defaultTextColor = g.Style.Colors[ImGuiCol_Text];

  ImGuiListClipper clipper;
  clipper.Begin(int32_t(linesCopy.size()));
  while(clipper.Step())
  {
    for(int32_t i = clipper.DisplayStart; i < clipper.DisplayEnd; i++)
    {
      const Line&   ln              = linesCopy[size_t(i)];
      const int32_t level           = (ln.level < 8) ? int32_t(ln.level) : int32_t(nvutils::Logger::LogLevel::eINFO);
      g.Style.Colors[ImGuiCol_Text] = m_levelColors[level];
      ImGui::TextUnformatted(ln.text.c_str(), ln.text.c_str() + ln.text.size());
    }
  }
  clipper.End();
  g.Style.Colors[ImGuiCol_Text] = defaultTextColor;
  ImGui::PopStyleVar();

  if(ImGui::GetScrollY() >= ImGui::GetScrollMaxY())
    ImGui::SetScrollHereY(1.0f);

  ImGui::EndChild();
}

// The text of the cold-cache notice. Kept next to the drawing code rather
// than at the call sites so every cache (forest assets, layout, opacity
// micromaps, terrain height maps) says the same thing.
static constexpr const char* kCacheRebuildNotice =
    "First run with these settings: building cache data, so this load is much longer than usual. "
    "Later runs reuse it and start quickly.";

void LoadingScreen::noteCacheRebuild()
{
  // Log it once as well: the notice explains the wait on screen, but a user
  // sending us a startup transcript should be able to see the same thing.
  if(!m_cacheRebuild.exchange(true, std::memory_order_relaxed))
  {
    LOGI("%s\n", kCacheRebuildNotice);
  }
}

void LoadingScreen::drawFullscreen(const char* stageLabel, float progress01)
{
  ImGuiViewport* viewport = ImGui::GetMainViewport();

  // The splash image goes on the platform viewport's background draw
  // list: that paints behind every ImGui window but in front of the
  // dockspace's host window, so the picture shows through any docked
  // node that doesn't have an opaque child painted on it (e.g. the
  // empty central node). The log overlay below covers everything but the
  // menu bar.
  ImDrawList* bg = ImGui::GetBackgroundDrawList(viewport);
  if(m_textureLoaded && m_heap != nullptr && m_imageSize.x > 0 && m_imageSize.y > 0)
  {
    // CSS "background-size: cover" behavior: fill the viewport with
    // the splash while preserving its aspect ratio, cropping the
    // longer side if the viewport's aspect ratio doesn't match. We do
    // the crop in UV space (0..1) rather than by shrinking the
    // destination rect, so the image always fully covers the area
    // (no letterbox / pillarbox bars showing the dockspace through).
    const float imageAspect    = float(m_imageSize.x) / float(m_imageSize.y);
    const float viewportAspect = (viewport->Size.y > 0.0f) ? (viewport->Size.x / viewport->Size.y) : imageAspect;

    ImVec2 uvMin(0.0f, 0.0f);
    ImVec2 uvMax(1.0f, 1.0f);
    if(imageAspect > viewportAspect)
    {
      // Source image is wider than the viewport; crop left/right.
      const float visibleU = viewportAspect / imageAspect;
      const float uOffset  = 0.5f * (1.0f - visibleU);
      uvMin.x              = uOffset;
      uvMax.x              = 1.0f - uOffset;
    }
    else if(imageAspect < viewportAspect)
    {
      // Source image is taller than the viewport; crop top/bottom.
      const float visibleV = imageAspect / viewportAspect;
      const float vOffset  = 0.5f * (1.0f - visibleV);
      uvMin.y              = vOffset;
      uvMax.y              = 1.0f - vOffset;
    }

    bg->AddImage(ImTextureID(m_heap->gpuHandle(m_imageSlot).ptr), viewport->Pos,
                 ImVec2(viewport->Pos.x + viewport->Size.x, viewport->Pos.y + viewport->Size.y), uvMin, uvMax);
  }
  else
  {
    bg->AddRectFilled(viewport->Pos, ImVec2(viewport->Pos.x + viewport->Size.x, viewport->Pos.y + viewport->Size.y),
                      ImGui::GetColorU32(app_ui::uiColor(20.f / 255.f, 20.f / 255.f, 28.f / 255.f)));
  }

  // The log + banner overlay covers the host viewport's *work area* -- i.e.
  // everything except the platform-level menu bar -- and is forced above
  // every other ImGui window, so nothing but the loading log shows while
  // loading. Panels that still get their onUIRender ticks while loading
  // render *behind* the splash overlay and are therefore invisible (the
  // profiler and log elements are gated off in main.cpp). Covering the whole
  // work area also lands the log's vertical scrollbar at the host window's
  // right edge instead of at the central dockspace boundary, so it can't be
  // clipped by a panel sitting next to it.
  //
  // The menu bar strip stays outside the overlay (WorkPos starts below it), so
  // its loading-time "Copy log" item stays reachable and the first log lines
  // never render under it.
  const ImVec2 pos  = viewport->WorkPos;
  const ImVec2 size = viewport->WorkSize;

  // Foreground layer: a fullscreen window hosting the log child that
  // covers the entire work area.  The status banner is drawn afterwards
  // as a small overlay child near the bottom; because BeginChild with
  // border=true draws on top of the previous child, the banner sits
  // visibly over the log -- and crucially the log's vertical scrollbar
  // lives at the right edge of the work area instead of being hidden
  // by a banner column.
  ImGui::SetNextWindowPos(pos);
  ImGui::SetNextWindowSize(size);
  ImGui::SetNextWindowBgAlpha(0.0f);
  const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize
                                 | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus
                                 | ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoInputs;
  // Zero out the host window's padding so the inner log child can
  // reach all four edges of the work area (without this the default
  // 8 px padding would inset the log and push the scrollbar in by 8 px).
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
  ImGui::Begin("##splash_overlay", nullptr, flags);
  // Force the overlay window to the very top of the display z-order.
  // Without this, panels added before ForestElement (e.g.
  // ElementProfiler) keep their last-focused position in front and
  // paint over the splash's right edge, hiding the log's scrollbar
  // and the "Profile" panel column. Calling BringWindowToDisplayFront
  // every frame is cheap (a list-relink in ImGui's display-window
  // vector) and is the documented way to override z-order without
  // stealing focus -- contrast SetWindowFocus, which steals input
  // focus from anything the user might still be hovering.
  ImGui::BringWindowToDisplayFront(ImGui::GetCurrentWindow());
  ImGui::PopStyleVar();

  // Banner geometry: label line + ImGui's ItemSpacing gap + a progress bar
  // tall enough to fit centered "100%" overlay text, plus one more spacing
  // of slack at the bottom so the bar's lower edge doesn't get clipped by
  // the child's inner border.  Measured from the style's real ItemSpacing:
  // a hard-coded gap undercounts on the default style and crops the bar's
  // bottom row of pixels under the banner border.
  const ImGuiStyle& style       = ImGui::GetStyle();
  const float       fontSize    = ImGui::GetFontSize();
  const float       labelHeight = fontSize * 1.1f;  // matches PushFont scale below
  const float       barHeight   = fontSize + 6.0f;  // tall enough for centered "100%"
  const float       windowPadY  = 6.0f;             // matches PushStyleVar WindowPadding(8,6)
  const float       bannerWidth = std::min(size.x * 0.6f, 720.0f);

  // Cold-cache notice: an extra wrapped paragraph under the bar. Measure it
  // with the same wrap width the child will use (banner width minus its
  // WindowPadding on both sides and the 1 px border on both sides) so the
  // banner grows by exactly the number of lines that will be drawn.
  const bool  showNotice   = m_cacheRebuild.load(std::memory_order_relaxed);
  const float noticeWrapPx = std::max(1.0f, bannerWidth - 2.0f * 8.0f - 2.0f);
  const float noticeHeight =
      showNotice ? style.ItemSpacing.y + ImGui::CalcTextSize(kCacheRebuildNotice, nullptr, false, noticeWrapPx).y : 0.0f;
  const float bannerInner  = labelHeight + style.ItemSpacing.y + barHeight + style.ItemSpacing.y + noticeHeight;
  const float bannerHeight = bannerInner + 2.0f * windowPadY;

  // Log fills the full viewport (with our zeroed window padding the
  // inner border touches the edges, and the vertical scrollbar lands
  // exactly on the viewport's right edge).
  ImGui::SetCursorScreenPos(pos);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8, 6));
  ImGui::SetNextWindowBgAlpha(0.5f);
  ImGui::BeginChild("##splash_log_panel", size, true, ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus);
  drawLogBody();
  ImGui::EndChild();
  ImGui::PopStyleVar();

  // Banner overlay drawn after the log, centered both horizontally
  // AND vertically.  Higher opacity (0.85) than the log (0.5) so the
  // progress bar / stage label stay legible against busy splash
  // artwork and the log lines streaming behind it.
  if(stageLabel != nullptr && *stageLabel != '\0')
  {
    const ImVec2 bannerSize   = ImVec2(bannerWidth, bannerHeight);
    const ImVec2 bannerOrigin = ImVec2(pos.x + (size.x - bannerSize.x) * 0.5f, pos.y + (size.y - bannerSize.y) * 0.5f);
    ImGui::SetCursorScreenPos(bannerOrigin);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8, 6));
    ImGui::SetNextWindowBgAlpha(0.85f);
    ImGui::BeginChild("##splash_banner", bannerSize, true, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

    ImGui::PushFont(nullptr, fontSize * 1.1f);
    const float textWidth = ImGui::CalcTextSize(stageLabel).x;
    ImGui::SetCursorPosX((ImGui::GetContentRegionAvail().x - textWidth) * 0.5f);
    ImGui::TextUnformatted(stageLabel);
    ImGui::PopFont();

    if(progress01 >= 0.0f)
    {
      char overlayBuf[32];
      std::snprintf(overlayBuf, sizeof(overlayBuf), "%d%%", int32_t(progress01 * 100.0f + 0.5f));
      // ImGui's ItemSpacing.y between the label above and the bar
      // here (sized into bannerInner) is enough -- an extra Dummy
      // would push bannerInner over budget and clip the bar bottom.
      ImGui::ProgressBar(progress01, ImVec2(-FLT_MIN, barHeight), overlayBuf);
    }

    if(showNotice)
    {
      // Amber rather than the default gray: this is the one line in the
      // banner the user is meant to read, and it has to win against the
      // splash artwork showing through the 0.85 background.
      const float wrapWidth        = ImGui::GetContentRegionAvail().x;
      const float textWrappedWidth = ImGui::CalcTextSize(kCacheRebuildNotice, nullptr, false, wrapWidth).x;
      ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, (wrapWidth - textWrappedWidth) * 0.5f));
      ImGui::PushStyleColor(ImGuiCol_Text, app_ui::uiColor(1.0f, 0.82f, 0.35f));
      ImGui::PushTextWrapPos(0.0f);
      ImGui::TextUnformatted(kCacheRebuildNotice);
      ImGui::PopTextWrapPos();
      ImGui::PopStyleColor();
    }

    ImGui::EndChild();
    ImGui::PopStyleVar();
  }

  ImGui::End();
}

void LoadingScreen::copyLogToClipboard() const
{
  // Snapshot under the lock (matches addLog's contract) so a concurrent
  // log fragment can't tear the joined string. We pre-reserve based on
  // a single pass over the lines so the copy is one allocation in the
  // common case (a few thousand lines, ~0.5 MB).
  std::string blob;
  size_t      lineCount = 0;
  {
    std::lock_guard<std::mutex> lock(m_logMutex);
    size_t                      total = 0;
    for(const Line& ln : m_lines)
      total += ln.text.size() + 1;  // +1 for '\n'
    blob.reserve(total);
    for(const Line& ln : m_lines)
    {
      blob.append(ln.text);
      blob.push_back('\n');
    }
    lineCount = m_lines.size();
  }
  // ImGui::SetClipboardText routes through the platform backend that
  // ImGui_ImplGlfw set up at init time, so on Windows this hits the
  // OLE clipboard exactly like Ctrl+C in any other ImGui widget.
  ImGui::SetClipboardText(blob.c_str());
  LOGI("Copied %zu log lines (%zu bytes) to clipboard.\n", lineCount, blob.size());
}
