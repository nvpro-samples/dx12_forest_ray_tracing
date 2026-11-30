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

// worker_threads.hpp --- exception propagation for raw std::thread workers.
//
// An exception escaping a std::thread calls std::terminate, and a joinable
// std::thread destroyed during unwinding does too. Workers run their body
// through WorkerExceptions::run, the spawner owns a JoinThreadsOnExit, and
// after the join the first captured exception is rethrown on the caller.

#pragma once

#include <atomic>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace scene {

class WorkerExceptions
{
public:
  // Runs body, capturing (not propagating) anything it throws.
  template <typename Body>
  void run(Body&& body) noexcept
  {
    try
    {
      body();
    }
    catch(...)
    {
      std::lock_guard<std::mutex> lock(m_mutex);
      if(!m_first)
        m_first = std::current_exception();
      m_failed.store(true, std::memory_order_relaxed);
    }
  }

  // Lets the other workers stop picking up new items once one has failed.
  bool failed() const { return m_failed.load(std::memory_order_relaxed); }

  // Call only after every worker has joined.
  void rethrowFirst()
  {
    if(m_first)
      std::rethrow_exception(m_first);
  }

private:
  std::mutex         m_mutex;
  std::exception_ptr m_first;
  std::atomic<bool>  m_failed{false};
};

// Joins every joinable thread in the vector when the scope exits, on the
// normal path and during unwinding alike.
class JoinThreadsOnExit
{
public:
  explicit JoinThreadsOnExit(std::vector<std::thread>& threads)
      : m_threads(threads)
  {
  }
  ~JoinThreadsOnExit() { joinAll(); }
  void joinAll()
  {
    for(std::thread& thread : m_threads)
      if(thread.joinable())
        thread.join();
  }
  JoinThreadsOnExit(const JoinThreadsOnExit&)            = delete;
  JoinThreadsOnExit& operator=(const JoinThreadsOnExit&) = delete;

private:
  std::vector<std::thread>& m_threads;
};

}  // namespace scene
