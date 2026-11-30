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

// dxapp::Application smoke test: one element logs its callbacks while the
// application runs 5 headless frames, then 30 windowed frames (closing itself
// from the element on the 30th) with a screenshot taken along the way. The
// windowed run switches the swapchain to FP16 / scRGB (screenshot from the
// FP16 back buffer), resizes the window and switches back to 8-bit sRGB.

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#include <nvutils/file_operations.hpp>
#include <nvutils/logger.hpp>

#include "fatal_error_log.hpp"
#include "dx12/dx12_application.hpp"
#include "dx12/dx12_commands.hpp"
#include "dx12/dx12_context.hpp"
#include "dx12/dx12_descriptor_heap.hpp"
#include "dx12/dx12_resources.hpp"

// After <windows.h>, which the D3D12 headers bring in.
#include <GLFW/glfw3.h>

extern "C" {
__declspec(dllexport) extern const UINT  D3D12SDKVersion = DXFOREST_D3D12_SDK_VERSION;
__declspec(dllexport) extern const char* D3D12SDKPath    = ".\\D3D12\\";
}

namespace {

// LOGE calls, including the debug layer's error messages, fail the run.
std::atomic<int> g_loggedErrors{0};

struct TestElement : dxapp::IAppElement
{
  dx12::ResourceAllocator* alloc{nullptr};
  uint32_t                 closeAtFrame{0};  // 0: never
  std::filesystem::path    screenshot;       // taken at frame 5 when set
  std::filesystem::path    hdrScreenshot;    // with `screenshot`: the swapchain changes, taken in FP16
  bool                     hdrSeen{false};   // FP16 / scRGB in effect at frame 15
  dxapp::Application*      app{nullptr};
  dx12::Image              image;
  dx12::ImageSlot          imageSlot;
  uint32_t                 renderCount{0};
  uint32_t                 uiCount{0};
  uint32_t                 resizeCount{0};
  bool                     lastHeadless{false};

  void onAttach(dxapp::Application* a) override
  {
    app = a;
    LOGI("onAttach\n");
    D3D12_RESOURCE_DESC1 desc = DEFAULT_D3D12_RESOURCE_DESC1;
    desc.Width                = 64;
    desc.Height               = 64;
    desc.Format               = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Flags                = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    NVDX12_FAIL_REPORT(alloc->createImage(image, desc));
    dx12::setDebugName(image.image.Get(), "test preview");
    imageSlot = alloc->heap()->acquireImageSlot();
    NVDX12_FAIL_REPORT(alloc->heap()->writeImageSlot(imageSlot, image));
  }
  void onDetach() override
  {
    LOGI("onDetach (render %u, ui %u, resize %u)\n", renderCount, uiCount, resizeCount);
    app->getQueueTimeline()->waitIdle();
    alloc->heap()->releaseImageSlot(imageSlot);
    alloc->destroyImage(image);
  }
  void onResize(dx12::CommandList, const glm::uvec2& size) override
  {
    resizeCount++;
    LOGI("onResize %u x %u\n", size.x, size.y);
    // A temporary list of our own while the application's resize list is
    // open: each call opens its own list, as in nvapp.
    ID3D12GraphicsCommandList7* temp = app->createTempCmdList();
    if(temp == nullptr)
    {
      LOGE("createTempCmdList failed inside onResize\n");
      return;
    }
    dx12::cmdMemoryBarrier(temp);
    app->submitAndWaitTempCmdList(temp);
  }
  void onUIMenu() override
  {
    if(ImGui::BeginMenu("Test"))
    {
      ImGui::MenuItem("Item");
      ImGui::EndMenu();
    }
  }
  void onUIRender() override
  {
    uiCount++;
    ImGui::Begin("Settings");
    ImGui::Text("Frame %llu", static_cast<unsigned long long>(app->getFrameNumber()));
    ImGui::End();
    ImGui::Begin("Viewport");
    ImGui::Image(app->imguiTexture(imageSlot.srv), ImVec2(64, 64));
    ImGui::End();
    app->registerImguiImage(&image);
  }
  void onPreRender() override
  {
    LOGI("onPreRender frame %llu\n", static_cast<unsigned long long>(app->getFrameNumber()));
  }
  void onRender(dx12::CommandList cmd) override
  {
    renderCount++;
    // Push data through the application's upload ring, as a block beyond the
    // root constants would travel.
    uint32_t pushed[64]{renderCount};
    app->cmdPushData(cmd, pushed, sizeof(pushed), nvdx12::BindPoint::eCompute);
    // Pretend to write the preview image; the application transitions it
    // back to SHADER_RESOURCE before ImGui samples it.
    dx12::cmdImageBarrier(cmd, image, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    const uint64_t frame = app->getFrameNumber();
    if(!screenshot.empty() && frame == 5)
    {
      app->requestScreenShot(screenshot);
    }
    if(!hdrScreenshot.empty())
    {
      if(frame == 10)
      {
        app->setPreferredSwapchainFormat(DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709);
      }
      else if(frame == 12)
      {
        app->requestScreenShot(hdrScreenshot);
      }
      else if(frame == 15)
      {
        hdrSeen = app->getSwapchainFormat() == DXGI_FORMAT_R16G16B16A16_FLOAT
                  && app->getSwapchainColorSpace() == DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709
                  && app->getCurrentBackBufferImage().format == DXGI_FORMAT_R16G16B16A16_FLOAT;
        glfwSetWindowSize(app->getWindowHandle(), 720, 540);
      }
      else if(frame == 20)
      {
        app->setPreferredSwapchainFormat(DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
      }
    }
    if(closeAtFrame != 0 && frame + 1 >= closeAtFrame)
    {
      LOGI("close() from frame %llu\n", static_cast<unsigned long long>(frame));
      app->close();
    }
  }
  void onLastHeadlessFrame() override
  {
    lastHeadless = true;
    LOGI("onLastHeadlessFrame\n");
  }
};

bool runOnce(dx12::Context& ctx, dx12::DescriptorHeapManager& heap, dx12::ResourceAllocator& alloc, bool headless)
{
  // Designated initializers, as the samples write them: the fields are direct members.
  dxapp::ApplicationCreateInfo info{.name               = headless ? "dx12_app_test (headless)" : "dx12_app_test",
                                    .windowSize         = {800, 600},
                                    .vSync              = false,
                                    .persistSettings    = false,
                                    .headless           = headless,
                                    .headlessFrameCount = 5,
                                    .framesInFlight     = 2};
  info.context        = ctx.core();
  info.queue          = ctx.queueTimeline();
  info.descriptorHeap = &heap;

  auto element          = std::make_shared<TestElement>();
  element->alloc        = &alloc;
  element->closeAtFrame = headless ? 0 : 30;
  if(!headless)
  {
    element->screenshot    = std::filesystem::temp_directory_path() / "dx12_app_test.png";
    element->hdrScreenshot = std::filesystem::temp_directory_path() / "dx12_app_test_fp16.png";
    std::error_code ec;
    std::filesystem::remove(element->screenshot, ec);
    std::filesystem::remove(element->hdrScreenshot, ec);
  }

  dxapp::Application app;
  if(FAILED(app.init(info)))
  {
    LOGE("Application init failed\n");
    return false;
  }
  app.addElement(element);
  app.run();

  bool ok = true;
  if(headless)
  {
    ok = element->renderCount == 5 && element->lastHeadless && element->resizeCount >= 1;
    if(!ok)
    {
      LOGE("headless: expected 5 rendered frames, got %u (last-frame callback %d)\n", element->renderCount,
           int(element->lastHeadless));
    }
  }
  else
  {
    ok = element->renderCount == 30 && element->resizeCount >= 1;
    if(!ok)
    {
      LOGE("windowed: expected 30 rendered frames, got %u\n", element->renderCount);
    }
    if(!std::filesystem::exists(element->screenshot) || !std::filesystem::exists(element->hdrScreenshot))
    {
      LOGE("windowed: screenshot %s or %s was not written\n", element->screenshot.string().c_str(),
           element->hdrScreenshot.string().c_str());
      ok = false;
    }
    if(!element->hdrSeen || app.getSwapchainFormat() != DXGI_FORMAT_R8G8B8A8_UNORM
       || app.getSwapchainColorSpace() != DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709)
    {
      LOGE("windowed: the swapchain did not switch to FP16 / scRGB and back to 8-bit sRGB\n");
      ok = false;
    }
  }
  if(FAILED(app.getFailure()))
  {
    LOGE("the application stopped on an error: %s\n", dx12::hresultToString(app.getFailure()).c_str());
    ok = false;
  }

  app.deinit();
  return ok;
}

}  // namespace

// nvgui caches the default ImFont* in a global, so a second ImGui context in
// the same process dereferences a stale font. The headless pass therefore
// runs in a child process (--headless); the parent runs the windowed pass.
int main(int argc, char** argv)
{
  // Logs a symbolized stack if the application crashes.
  fatalerrorlog::install();
  setvbuf(stdout, nullptr, _IONBF, 0);
  setvbuf(stderr, nullptr, _IONBF, 0);
  const bool headless = argc > 1 && std::string(argv[1]) == "--headless";
  nvutils::Logger::getInstance().setLogCallback([](nvutils::Logger::LogLevel level, const std::string&) {
    if(level == nvutils::Logger::LogLevel::eERROR)
      g_loggedErrors++;
  });
  bool childOk = true;
  if(!headless)
  {
    // std::system runs cmd /c, which strips the outer quotes of a line that holds
    // special characters; wrapping the whole command keeps the path quoted.
    const std::string command = "\"\"" + nvutils::getExecutablePath().string() + "\" --headless\"";
    childOk                   = std::system(command.c_str()) == 0;
    if(!childOk)
    {
      LOGE("headless child process failed\n");
    }
  }

  dx12::ContextInitInfo ctxInfo{};
  ctxInfo.enableDebugLayer = true;
  dx12::Context ctx;
  if(!ctx.init(ctxInfo))
  {
    LOGE("Context init failed\n");
    return 1;
  }
  dx12::DescriptorHeapManager heap;
  if(FAILED(heap.init(ctx.device())))
  {
    LOGE("Descriptor heap init failed\n");
    return 1;
  }
  heap.setRootSignature(ctx.globalRootSignature());
  dx12::ResourceAllocator alloc;
  if(!alloc.init(&ctx, &heap))
  {
    LOGE("Resource allocator init failed\n");
    heap.deinit();
    ctx.deinit();
    return 1;
  }

  bool ok = runOnce(ctx, heap, alloc, headless) && childOk;

  ctx.drainDebugMessages();
  alloc.deinit();
  heap.deinit();
  ctx.deinit();

  if(g_loggedErrors != 0)
  {
    LOGI("%d error(s) logged (debug layer or application)\n", g_loggedErrors.load());
    ok = false;
  }

  LOGI("dx12_app_test: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
