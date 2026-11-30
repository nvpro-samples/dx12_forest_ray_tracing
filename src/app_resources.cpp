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

#include "app_resources.hpp"
#include "app_resources.h"  // resource IDs shared with the .rc script

#include <nvutils/logger.hpp>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>

namespace app_resources {

Blob getSplashJpg()
{
  // The executable owns the resource memory for the process lifetime.
  static Blob cached = []() -> Blob {
    HMODULE hModule = ::GetModuleHandleW(nullptr);  // the running .exe
    // Keep the API and resource-ID aliases consistent in non-UNICODE builds.
    HRSRC hRes = ::FindResource(hModule, MAKEINTRESOURCE(IDR_SPLASH_JPG), RT_RCDATA);
    if(hRes == nullptr)
    {
      LOGW(
          "Embedded splash resource not found in executable (id=%d). "
          "Was app_resources.rc compiled into the build?\n",
          IDR_SPLASH_JPG);
      return {};
    }
    HGLOBAL hData = ::LoadResource(hModule, hRes);
    if(hData == nullptr)
      return {};
    DWORD bytes = ::SizeofResource(hModule, hRes);
    if(bytes == 0)
      return {};
    const void* ptr = ::LockResource(hData);
    if(ptr == nullptr)
      return {};
    return Blob{static_cast<const uint8_t*>(ptr), static_cast<size_t>(bytes)};
  }();
  return cached;
}

namespace {

// Only the application window is subclassed during loading.
WNDPROC g_originalWndProc = nullptr;
HWND    g_subclassedHwnd  = nullptr;

// Prevent swapchain resizing while the loader uses its resources.
// Window moves and close requests continue through GLFW.
LRESULT CALLBACK loadingFilterProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam)
{
  // Closing cancels loading at the next stage boundary. Block title-bar maximize.
  if(msg == WM_NCLBUTTONDBLCLK && wParam == HTCAPTION)
    return 0;
  if(msg == WM_SYSCOMMAND)
  {
    const WPARAM cmd = wParam & 0xFFF0;
    if(cmd == SC_SIZE || cmd == SC_MAXIMIZE)
      return 0;
  }
  return ::CallWindowProcW(g_originalWndProc, hwnd, msg, wParam, lParam);
}

}  // namespace

void applyWindowIcon(GLFWwindow* window)
{
  if(window == nullptr)
    return;

  HWND hwnd = ::glfwGetWin32Window(window);
  if(hwnd == nullptr)
  {
    LOGW("applyWindowIcon: glfwGetWin32Window returned NULL; skipping.\n");
    return;
  }

  HMODULE hModule = ::GetModuleHandleW(nullptr);

  // Load each system icon size separately. LR_SHARED leaves ownership with Windows.
  const int32_t bigW   = ::GetSystemMetrics(SM_CXICON);
  const int32_t bigH   = ::GetSystemMetrics(SM_CYICON);
  const int32_t smallW = ::GetSystemMetrics(SM_CXSMICON);
  const int32_t smallH = ::GetSystemMetrics(SM_CYSMICON);

  HICON hIconBig = static_cast<HICON>(::LoadImage(hModule, MAKEINTRESOURCE(IDI_APP_ICON), IMAGE_ICON, bigW, bigH, LR_SHARED));
  HICON hIconSmall =
      static_cast<HICON>(::LoadImage(hModule, MAKEINTRESOURCE(IDI_APP_ICON), IMAGE_ICON, smallW, smallH, LR_SHARED));

  if(hIconBig == nullptr && hIconSmall == nullptr)
  {
    LOGW(
        "applyWindowIcon: LoadImage failed for IDI_APP_ICON (id=%d, GetLastError=%lu). "
        "Was app_resources.rc compiled into the build with the ICON entry?\n",
        IDI_APP_ICON, ::GetLastError());
    return;
  }

  if(hIconBig)
    ::SendMessageW(hwnd, WM_SETICON, ICON_BIG, reinterpret_cast<LPARAM>(hIconBig));
  if(hIconSmall)
    ::SendMessageW(hwnd, WM_SETICON, ICON_SMALL, reinterpret_cast<LPARAM>(hIconSmall));
}

void setWindowChromeLoading(GLFWwindow* window, bool loading)
{
  if(window == nullptr)
    return;
  HWND hwnd = ::glfwGetWin32Window(window);
  if(hwnd == nullptr)
    return;

  if(loading)
  {
    // Install the filter once per loading interval.
    if(g_subclassedHwnd == nullptr)
    {
      g_subclassedHwnd = hwnd;
      g_originalWndProc =
          reinterpret_cast<WNDPROC>(::SetWindowLongPtrW(hwnd, GWLP_WNDPROC, reinterpret_cast<LONG_PTR>(loadingFilterProc)));
    }

    // Hide the resize border and Maximize button while loading.
    LONG_PTR style = ::GetWindowLongPtrW(hwnd, GWL_STYLE);
    ::SetWindowLongPtrW(hwnd, GWL_STYLE, style & ~(WS_THICKFRAME | WS_MAXIMIZEBOX));

    // Refresh the non-client area after changing its style.
    ::SetWindowPos(hwnd, nullptr, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED);
  }
  else
  {
    // Restore the original window procedure for this window.
    if(g_subclassedHwnd == hwnd && g_originalWndProc != nullptr)
    {
      ::SetWindowLongPtrW(hwnd, GWLP_WNDPROC, reinterpret_cast<LONG_PTR>(g_originalWndProc));
      g_originalWndProc = nullptr;
      g_subclassedHwnd  = nullptr;
    }

    LONG_PTR style = ::GetWindowLongPtrW(hwnd, GWL_STYLE);
    ::SetWindowLongPtrW(hwnd, GWL_STYLE, style | WS_THICKFRAME | WS_MAXIMIZEBOX);

    ::SetWindowPos(hwnd, nullptr, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED);
  }
}

void bringWindowToFront(GLFWwindow* window)
{
  if(window == nullptr)
    return;
  HWND hwnd = ::glfwGetWin32Window(window);
  if(hwnd == nullptr)
    return;

  // Temporarily share foreground input state while requesting focus.
  // Detach immediately so subsequent input is independent of the other thread.
  const HWND  foregroundHwnd   = ::GetForegroundWindow();
  const DWORD thisThread       = ::GetCurrentThreadId();
  const DWORD foregroundThread = (foregroundHwnd != nullptr) ? ::GetWindowThreadProcessId(foregroundHwnd, nullptr) : 0;
  const bool  attach           = (foregroundThread != 0) && (foregroundThread != thisThread);

  if(attach)
    ::AttachThreadInput(thisThread, foregroundThread, TRUE);

  // Restore launches from shortcuts configured to start minimized.
  ::ShowWindow(hwnd, ::IsIconic(hwnd) ? SW_RESTORE : SW_SHOW);

  // Raise once without making the window always on top.
  ::SetWindowPos(hwnd, HWND_TOP, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE);
  ::SetForegroundWindow(hwnd);
  ::SetActiveWindow(hwnd);
  ::SetFocus(hwnd);

  if(attach)
    ::AttachThreadInput(thisThread, foregroundThread, FALSE);
}

}  // namespace app_resources
