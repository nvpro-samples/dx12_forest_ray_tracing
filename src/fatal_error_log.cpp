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
// See fatal_error_log.hpp for the role of this file. The handlers run while the
// process is already on its way out, so they format into fixed buffers. A second
// failure inside a handler exits straight away rather than recursing; one on
// another thread first lets the running handler finish its report.

#include "fatal_error_log.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <thread>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <dbghelp.h>

#include "nvutils/file_operations.hpp"
#include "nvutils/logger.hpp"

namespace fatalerrorlog {
namespace {

// The thread writing the report; default-constructed while there is none.
std::atomic<std::thread::id> s_handlingThread{};

// True when this thread may write the report. A failure inside the handler
// (same thread) returns false at once; one on another thread first gives the
// running handler up to 10 s to write its report and end the process.
bool beginHandling()
{
  std::thread::id running{};
  if(s_handlingThread.compare_exchange_strong(running, std::this_thread::get_id()))
    return true;
  if(running != std::this_thread::get_id())
    std::this_thread::sleep_for(std::chrono::seconds(10));
  return false;
}

// nvutils::Logger's default file, resolved by install() so the handlers do not
// compute paths. Must match Logger::ensureLogFileIsOpen().
std::filesystem::path s_logPath;

// Names the in-flight exception, if there is one, as "<prefix>: <what()>".
// Returns false and leaves `out` alone when no exception is active.
bool describeCurrentException(char* out, size_t outSize, const char* prefix)
{
  std::exception_ptr active = std::current_exception();
  if(!active)
    return false;
  try
  {
    std::rethrow_exception(active);
  }
  catch(const std::exception& e)
  {
    snprintf(out, outSize, "%s: %s", prefix, e.what());
  }
  catch(...)
  {
    snprintf(out, outSize, "%s of a non-std type", prefix);
  }
  return true;
}

[[noreturn]] void logAndExit(const char* what)
{
  // Bypasses the logger: the failing thread may hold its mutex. install()
  // switched the logger to per-line flushing, so appending to its file keeps
  // the lines in order.
  if(beginHandling())
  {
    std::fprintf(stderr, "Error: %s\n", what);
    std::fflush(stderr);
    if(!s_logPath.empty())
    {
      std::ofstream logFile(s_logPath, std::ios::app);
      logFile << "Error: " << what << '\n';
    }
  }
  std::_Exit(3);
}

void onAbort(int)
{
  // Some standard libraries keep the terminate handler per thread, so an
  // exception escaping a worker thread goes through the default handler and
  // arrives here via abort(); it is still the current exception and can be
  // named.
  char what[512] = "abort() called";
  describeCurrentException(what, sizeof(what), "abort() after an uncaught C++ exception");
  logAndExit(what);
}

void onTerminate()
{
  char what[512] = "std::terminate() called without an active exception";
  describeCurrentException(what, sizeof(what), "Uncaught C++ exception");
  logAndExit(what);
}

// The filter installed before ours, the C runtime's: it turns an uncaught C++
// exception into std::terminate, where onTerminate can name it.
LPTOP_LEVEL_EXCEPTION_FILTER s_previousFilter = nullptr;

constexpr DWORD kMsvcCppExceptionCode = 0xE06D7363;

// One line of the crash report, to stderr and the log file. Bypasses the
// logger as logAndExit does: the faulting thread may hold its mutex.
void crashPrintf(FILE* logFile, const char* format, ...)
{
  va_list args;
  va_start(args, format);
  std::vfprintf(stderr, format, args);
  va_end(args);
  if(logFile != nullptr)
  {
    va_start(args, format);
    std::vfprintf(logFile, format, args);
    va_end(args);
  }
}

// Structured exceptions (access violations, illegal instructions, ...): the code,
// the faulting address and the symbolized stack of the faulting thread. The
// PDB next to the executable resolves the names; without it only addresses
// are printed.
LONG WINAPI onStructuredException(EXCEPTION_POINTERS* info)
{
  if(!beginHandling())
    std::_Exit(3);

  FILE* logFile = s_logPath.empty() ? nullptr : _wfopen(s_logPath.c_str(), L"a");

  const EXCEPTION_RECORD* record = info->ExceptionRecord;
  crashPrintf(logFile, "Unhandled exception 0x%08X at 0x%p\n", static_cast<unsigned>(record->ExceptionCode), record->ExceptionAddress);
  if(record->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && record->NumberParameters >= 2)
  {
    crashPrintf(logFile, "  %s address 0x%p\n", record->ExceptionInformation[0] == 0 ? "reading" : "writing",
                reinterpret_cast<void*>(record->ExceptionInformation[1]));
  }

  HANDLE process = GetCurrentProcess();
  SymSetOptions(SYMOPT_DEFERRED_LOADS | SYMOPT_LOAD_LINES | SYMOPT_UNDNAME);
  SymInitialize(process, nullptr, TRUE);

  STACKFRAME64 frame{};
  CONTEXT      context   = *info->ContextRecord;
  frame.AddrPC.Offset    = context.Rip;
  frame.AddrPC.Mode      = AddrModeFlat;
  frame.AddrFrame.Offset = context.Rbp;
  frame.AddrFrame.Mode   = AddrModeFlat;
  frame.AddrStack.Offset = context.Rsp;
  frame.AddrStack.Mode   = AddrModeFlat;

  alignas(SYMBOL_INFO) char symbolStorage[sizeof(SYMBOL_INFO) + 512]{};
  for(int depth = 0; depth < 48; depth++)
  {
    if(!StackWalk64(IMAGE_FILE_MACHINE_AMD64, process, GetCurrentThread(), &frame, &context, nullptr,
                    SymFunctionTableAccess64, SymGetModuleBase64, nullptr)
       || frame.AddrPC.Offset == 0)
    {
      break;
    }
    SYMBOL_INFO* symbol          = reinterpret_cast<SYMBOL_INFO*>(symbolStorage);
    symbol->SizeOfStruct         = sizeof(SYMBOL_INFO);
    symbol->MaxNameLen           = 511;
    DWORD64         displacement = 0;
    const char*     name = SymFromAddr(process, frame.AddrPC.Offset, &displacement, symbol) ? symbol->Name : "?";
    IMAGEHLP_LINE64 line{};
    line.SizeOfStruct      = sizeof(line);
    DWORD lineDisplacement = 0;
    if(SymGetLineFromAddr64(process, frame.AddrPC.Offset, &lineDisplacement, &line))
    {
      crashPrintf(logFile, "  #%02d %s (%s:%lu)\n", depth, name, line.FileName, line.LineNumber);
    }
    else
    {
      crashPrintf(logFile, "  #%02d %s + 0x%llx\n", depth, name, static_cast<unsigned long long>(displacement));
    }
  }
  std::fflush(stderr);
  if(logFile != nullptr)
    std::fclose(logFile);
  // An uncaught C++ exception: after its stack, the C runtime's filter makes it
  // current and calls std::terminate, where onTerminate logs its what().
  if(record->ExceptionCode == kMsvcCppExceptionCode && s_previousFilter != nullptr)
  {
    s_handlingThread.store(std::thread::id{});
    s_previousFilter(info);
  }
  std::_Exit(3);
}

}  // namespace

void install()
{
  nvutils::Logger::getInstance().setFileFlush(true);
  // Built as a path, never through std::string, so non-ANSI executable names keep working.
  const std::filesystem::path exePath  = nvutils::getExecutablePath();
  std::filesystem::path       fileName = "log_";
  fileName += exePath.stem();
  fileName += ".txt";
  s_logPath = exePath.parent_path() / fileName;
  std::signal(SIGABRT, onAbort);
  std::set_terminate(onTerminate);
  const LPTOP_LEVEL_EXCEPTION_FILTER previous = SetUnhandledExceptionFilter(onStructuredException);
  if(previous != onStructuredException)
    s_previousFilter = previous;
}

void fatal(const char* reason)
{
  logAndExit(reason != nullptr ? reason : "fatal error");
}

}  // namespace fatalerrorlog
