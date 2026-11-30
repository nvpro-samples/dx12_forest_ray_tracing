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

// Usage: dx12_conformance_test [--warp] [--stress] [--iterations N] [--seed S] [--filter substring]
//
// Prints PASS / FAIL / SKIP per check and RESULT lines for the GPU-produced
// data, then "<n> failure(s)"; the exit code is the failure count.

#include "conformance.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include <nvutils/logger.hpp>

// Agility SDK selection: D3D12Core.dll is copied to <exe>/D3D12 by the build.
extern "C" {
__declspec(dllexport) extern const UINT  D3D12SDKVersion = DXFOREST_D3D12_SDK_VERSION;
__declspec(dllexport) extern const char* D3D12SDKPath    = ".\\D3D12\\";
}

namespace {

std::mutex       g_printMutex;
int              g_failures = 0;
int              g_passes   = 0;
int              g_skips    = 0;
std::atomic<int> g_loggedErrors{0};
std::atomic<int> g_expectedErrors{0};  // announced by expectLoggedErrors, not logged yet

int expectLoggedErrors(int count)
{
  return g_expectedErrors.fetch_add(count);
}

bool check(bool ok, const std::string& name)
{
  std::lock_guard lock(g_printMutex);
  printf("%s: %s\n", ok ? "PASS" : "FAIL", name.c_str());
  ok ? g_passes++ : g_failures++;
  return ok;
}

void skip(const std::string& name, const char* reason)
{
  std::lock_guard lock(g_printMutex);
  printf("SKIP: %s (%s)\n", name.c_str(), reason);
  g_skips++;
}

void result(const std::string& name, uint64_t value)
{
  std::lock_guard lock(g_printMutex);
  printf("RESULT %s %016llx\n", name.c_str(), static_cast<unsigned long long>(value));
}

}  // namespace

std::mt19937_64 TestEnv::rng(const char* suite) const
{
  return std::mt19937_64(hashBytes(suite, strlen(suite), seed));
}

uint64_t hashBytes(const void* data, size_t size, uint64_t hash)
{
  const uint8_t* bytes = static_cast<const uint8_t*>(data);
  for(size_t i = 0; i < size; i++)
  {
    hash = (hash ^ bytes[i]) * 1099511628211ull;
  }
  return hash;
}

int main(int argc, char** argv)
{
  bool        warp       = false;
  bool        stress     = false;
  uint32_t    iterations = 1;
  uint64_t    seed       = 0x5eed;
  std::string filter;
  for(int i = 1; i < argc; i++)
  {
    const std::string arg = argv[i];
    if(arg == "--warp")
      warp = true;
    else if(arg == "--stress")
      stress = true;
    else if(arg == "--iterations" && i + 1 < argc)
      iterations = uint32_t(std::max(1, atoi(argv[++i])));
    else if(arg == "--seed" && i + 1 < argc)
      seed = strtoull(argv[++i], nullptr, 0);
    else if(arg == "--filter" && i + 1 < argc)
      filter = argv[++i];
    else
    {
      fprintf(stderr, "usage: %s [--warp] [--stress] [--iterations N] [--seed S] [--filter substring]\n", argv[0]);
      return 1;
    }
  }

  nvutils::Logger::getInstance().breakOnError(false);
  nvutils::Logger::getInstance().setLogCallback([](nvutils::Logger::LogLevel level, const std::string& text) {
    if(level == nvutils::Logger::LogLevel::eERROR)
    {
      int expected = g_expectedErrors.load();
      while(expected > 0 && !g_expectedErrors.compare_exchange_weak(expected, expected - 1))
      {
      }
      if(expected > 0)
      {
        std::lock_guard lock(g_printMutex);
        printf("EXPECTED ERROR: %s", text.c_str());
        return;
      }
      g_loggedErrors++;
      std::lock_guard lock(g_printMutex);
      printf("LOGGED ERROR: %s", text.c_str());
    }
  });

  nvdx12::ContextInitInfo contextInfo{};
  contextInfo.queues = {{D3D12_COMMAND_LIST_TYPE_DIRECT}, {D3D12_COMMAND_LIST_TYPE_COMPUTE}, {D3D12_COMMAND_LIST_TYPE_COPY}};
  contextInfo.useWarpDevice          = warp;
  contextInfo.enableValidationLayers = true;  // used when the D3D12 debug layer is installed
  contextInfo.breakOnError           = false;
  nvdx12::Context ctx;
  if(!check(SUCCEEDED(ctx.init(contextInfo)), "Context::init"))
  {
    return 1;
  }
  printf("Device: %s%s\n", ctx.getFeatures().adapterName.c_str(), warp ? " (WARP)" : "");
  {
    const nvdx12::DeviceFeatures& f = ctx.getFeatures();
    printf("Features: ray tracing tier %d, %s, enhanced barriers %d, GPU upload heap %d, OMM %d\n", int(f.raytracingTier),
           nvdx12::getShaderModelName(f.shaderModel), int(f.enhancedBarriers), int(f.gpuUploadHeap), int(f.opacityMicromaps));
  }

  nvdx12::DescriptorHeap heap;
  check(SUCCEEDED(heap.init(ctx.getDevice(), 1u << 16, 256)), "DescriptorHeap::init");
  nvdx12::ResourceAllocator alloc;
  check(SUCCEEDED(alloc.init({.pDevice = ctx.getDevice()}, &heap)), "ResourceAllocator::init");
  nvdx12::QueueTimeline directQueue;
  check(SUCCEEDED(directQueue.init(ctx.getDevice(), ctx.getQueueInfo(0), "conformance direct queue")), "QueueTimeline::init");

  const TestEnv env{.ctx                = ctx,
                    .heap               = heap,
                    .alloc              = alloc,
                    .directQueue        = directQueue,
                    .computeQueue       = ctx.getQueueInfo(1),
                    .copyQueue          = ctx.getQueueInfo(2),
                    .warp               = warp,
                    .stress             = stress,
                    .iterations         = iterations,
                    .seed               = seed,
                    .check              = &check,
                    .skip               = &skip,
                    .result             = &result,
                    .expectLoggedErrors = &expectLoggedErrors};

  const uint32_t baselineDescriptors = heap.usedResourceDescriptors();

  const std::pair<const char*, void (*)(const TestEnv&)> suites[] = {
      {"queue_semaphore", &runQueueSemaphoreSuite},
      {"command_pools", &runCommandPoolSuite},
      {"acceleration_structures", &runAccelerationStructureSuite},
      {"sub_allocator", &runSubAllocatorSuite},
      {"circular_allocator", &runCircularAllocatorSuite},
      {"staging", &runStagingSuite},
      {"frame_uploader", &runFrameUploaderSuite},
      {"async_uploader", &runAsyncUploaderSuite},
      {"upload_ring", &runUploadRingSuite},
      {"descriptor_heap", &runDescriptorHeapSuite},
      {"profiler", &runProfilerSuite},
      {"builtin_kernels", &runBuiltinKernelsSuite},
      {"render_target", &runRenderTargetSuite},
      {"helper_contracts", &runHelperContractsSuite},
      {"glsl_compat", &runGlslCompatSuite},
      {"shaders_host", &runShadersHostSuite},
  };
  for(const auto& [name, run] : suites)
  {
    if(!filter.empty() && std::string(name).find(filter) == std::string::npos)
    {
      continue;
    }
    printf("==== %s\n", name);
    const auto start = std::chrono::steady_clock::now();
    run(env);
    directQueue.waitIdle();
    check(alloc.allocatedBufferBytes() == 0 && alloc.allocatedImageBytes() == 0, std::string(name) + ": every allocation released");
    check(heap.usedResourceDescriptors() == baselineDescriptors, std::string(name) + ": every descriptor slot released");
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    printf("==== %s: %.2f s\n", name, seconds);
  }

  directQueue.deinit();
  alloc.deinit();
  heap.deinit();
  ctx.deinit();

  check(g_loggedErrors == 0, "no errors logged");
  printf("%d passed, %d skipped, %d failure(s)\n", g_passes, g_skips, g_failures);
  return g_failures;
}
