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

// Conformance and stress tests of the nvdx12 helpers ported from nvvk.
//
// Each suite checks the contract of one helper (documented behavior, edge
// cases, error codes, nvvk parity) and, with --stress, runs randomized
// long-running workloads that verify every byte they produce. Suites report
// GPU-produced data through result(): the run on the hardware device and the
// run on WARP (--warp) must print identical RESULT lines.

#pragma once

#include <cstdint>
#include <random>
#include <string>

#include <nvdx12/context.hpp>
#include <nvdx12/descriptor_heap.hpp>
#include <nvdx12/queue.hpp>
#include <nvdx12/resource_allocator.hpp>

struct TestEnv
{
  nvdx12::Context&           ctx;
  nvdx12::DescriptorHeap&    heap;
  nvdx12::ResourceAllocator& alloc;
  nvdx12::QueueTimeline&     directQueue;   // on ctx.getQueueInfo(0), DIRECT
  nvdx12::QueueInfo          computeQueue;  // ctx.getQueueInfo(1), COMPUTE
  nvdx12::QueueInfo          copyQueue;     // ctx.getQueueInfo(2), COPY

  bool     warp{false};    // running on the WARP software device
  bool     stress{false};  // --stress: run the long randomized workloads
  uint32_t iterations{1};  // --iterations: multiplier for stress loop counts
  uint64_t seed{0x5eed};   // --seed: base seed of every random generator

  // Records one check; returns `ok` so callers can stop on a failed precondition.
  bool (*check)(bool ok, const std::string& name);
  // Records a check that cannot run on this device (missing feature).
  void (*skip)(const std::string& name, const char* reason);
  // Records a value derived from GPU results; it must match between devices.
  void (*result)(const std::string& name, uint64_t value);
  // Announces `count` errors the next calls are expected to log (misuse
  // detection tests): they are printed as EXPECTED ERROR and not counted by
  // the final "no errors logged" check. Returns the expected errors not
  // logged yet (before adding `count`), so expectLoggedErrors(0) after the
  // calls tells whether they all were.
  int (*expectLoggedErrors)(int count);
  // Random generator for a suite, seeded from `seed` and the suite name.
  std::mt19937_64 rng(const char* suite) const;
};

// FNV-1a over bytes, for result() checksums.
uint64_t hashBytes(const void* data, size_t size, uint64_t hash = 14695981039346656037ull);

// Suites (one source file each). They must release every resource, descriptor
// slot and queue submission they create: the harness checks afterwards that
// the allocator byte counters and the descriptor heap are back to their
// starting values and that no error was logged.
void runQueueSemaphoreSuite(const TestEnv& env);
void runCommandPoolSuite(const TestEnv& env);
void runAccelerationStructureSuite(const TestEnv& env);
void runSubAllocatorSuite(const TestEnv& env);
void runCircularAllocatorSuite(const TestEnv& env);
void runStagingSuite(const TestEnv& env);
void runFrameUploaderSuite(const TestEnv& env);
void runAsyncUploaderSuite(const TestEnv& env);
void runUploadRingSuite(const TestEnv& env);
void runDescriptorHeapSuite(const TestEnv& env);
void runProfilerSuite(const TestEnv& env);
void runBuiltinKernelsSuite(const TestEnv& env);
void runRenderTargetSuite(const TestEnv& env);
void runHelperContractsSuite(const TestEnv& env);
void runGlslCompatSuite(const TestEnv& env);
void runShadersHostSuite(const TestEnv& env);
