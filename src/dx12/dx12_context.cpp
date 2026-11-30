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

#include "dx12_context.hpp"

#include <cstdlib>
#include <filesystem>

#include <nvdx12/pipeline.hpp>
#include <nvutils/logger.hpp>

#include "dx12_shaders.hpp"

namespace dx12 {

// Set DXFOREST_SUBMIT_TRACE=1 to log every direct-queue submission (frame,
// temporary and single-use lists) with its fence value; the log order then
// attributes a device removal to the list that caused it. Upload batches run on
// the AsyncUploader's own timeline and are not traced. Same rule as
// app_common::envFlagSet; src/dx12/ does not include app headers.
static bool submitTraceEnabled()
{
  static const bool enabled = [] {
    const char* value = std::getenv("DXFOREST_SUBMIT_TRACE");
    return value != nullptr && value[0] != '\0' && value[0] != '0';
  }();
  return enabled;
}

//--------------------------------------------------------------------------------------------------

bool Context::init(const ContextInitInfo& info)
{
  nvdx12::ContextInitInfo core{};
  core.featureLevel             = D3D_FEATURE_LEVEL_12_1;
  core.enableValidationLayers   = info.enableDebugLayer || info.enableGpuValidation;
  core.enableGpuBasedValidation = info.enableGpuValidation;
  core.breakOnError             = info.breakOnError;
  core.enableDred               = info.enableDred;
  core.verbose                  = true;
  core.forceGPU                 = info.forceGPU;
  if(info.enableExperimentalFeatures)
  {
    core.experimentalFeatures.push_back(D3D12ExperimentalShaderModels);
    core.experimentalFeatures.push_back(D3D12RaytracingPreview);
  }
  // The renderer needs ray tracing tier 1.1 and Shader Model 6.6 on top of
  // the enhanced barriers nvdx12 requires.
  core.preSelectPhysicalDeviceCallback = [](IDXGIFactory6*, IDXGIAdapter4*, ID3D12Device* device) {
    D3D12_FEATURE_DATA_D3D12_OPTIONS5 options5{};
    device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &options5, sizeof(options5));
    // The query succeeds for any model the runtime knows and lowers HighestShaderModel
    // to what the device supports.
    D3D12_FEATURE_DATA_SHADER_MODEL sm{D3D_SHADER_MODEL_6_6};
    const bool sm66 = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm)))
                      && sm.HighestShaderModel >= D3D_SHADER_MODEL_6_6;
    return options5.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1 && sm66;
  };

  if(FAILED(m_core.init(core)))
  {
    LOGE("No adapter supports ray tracing tier 1.1, shader model 6.6 and enhanced barriers\n");
    return false;
  }
  // Every failure past this point releases what was created, core included.
  m_adapter = m_core.getAdapter();
  if(FAILED(NVDX12_FAIL_REPORT(m_core.getDevice()->QueryInterface(IID_PPV_ARGS(&m_device)))))
  {
    deinit();
    return false;
  }
  setDebugName(m_device.Get(), "dx12::Context device");
  if(FAILED(NVDX12_FAIL_REPORT(m_queue.init(m_device.Get(), m_core.getQueueInfo(0), "dx12::Context direct queue"))))
  {
    deinit();
    return false;
  }
  // Every submission resolves the deferred slot releases of the lists it
  // carried; the upload ring follows the queue's signals on its own.
  m_queue.addSubmitListener([this](std::span<ID3D12CommandList* const> lists, uint64_t value) {
    if(submitTraceEnabled())
    {
      const HRESULT removed = m_device->GetDeviceRemovedReason();
      LOGI("[submit %llu] %zu list(s), %s\n", static_cast<unsigned long long>(value), lists.size(),
           FAILED(removed) ? "DEVICE REMOVED" : "ok");
    }
    std::lock_guard lock(m_slotMutex);
    for(SlotRelease& release : m_slotReleases)
    {
      for(ID3D12CommandList* list : lists)
      {
        if(release.cmd == list)
        {
          release.cmd        = nullptr;
          release.fenceValue = value;
        }
      }
    }
  });

  static_cast<nvdx12::DeviceFeatures&>(m_features) = m_core.getFeatures();
  m_features.timestampFrequency                    = m_queue.getTimestampFrequency();
  queryClustersAndPtlas();

  if(FAILED(nvdx12::createBindlessRootSignature(m_globalRootSignature, m_device.Get()))
     || FAILED(nvdx12::createDispatchIndirectSignature(m_dispatchSignature, m_device.Get())))
  {
    deinit();
    return false;
  }
  setDebugName(m_globalRootSignature.Get(), "Global root signature");
  setDebugName(m_dispatchSignature.Get(), "Dispatch indirect signature");
  if(FAILED(NVDX12_FAIL_REPORT(m_uploadRing.init(m_queue, info.uploadRingBytes))))
  {
    deinit();
    return false;
  }
  if(!createBuiltinKernels())
  {
    deinit();
    return false;
  }

  LOGI("D3D12 renderer device: RT tier %d, SM %s, OMM %s, SER %s, clusters+PTLAS %s\n", int(m_features.raytracingTier),
       nvdx12::getShaderModelName(m_features.shaderModel), m_features.opacityMicromaps ? "yes" : "no",
       m_features.shaderExecutionReordering ? "yes" : "no", m_features.clustersAndPtlas ? "yes" : "no");
  return true;
}

void Context::deinit()
{
  if(m_queue.getQueue())
  {
    waitIdle();
  }
  // Slots of lists that never executed are safe to free now that the GPU is idle.
  if(m_heap)
  {
    for(const SlotRelease& release : m_slotReleases)
    {
      m_heap->releaseSlots(release.firstSlot, release.count);
    }
  }
  m_slotReleases.clear();
  m_heap            = nullptr;
  m_removalReported = false;

  m_kernels.deinit();
  m_uploadRing.deinit();
  m_dispatchSignature.Reset();
  m_globalRootSignature.Reset();
  m_queue.deinit();
  m_raytracing2Device.Reset();
  m_device.Reset();
  m_adapter.Reset();
  m_core.deinit();
  m_features = {};
}

//--------------------------------------------------------------------------------------------------

bool Context::queryClustersAndPtlas()
{
  m_features.clustersAndPtlas = false;
  // The cluster hit shaders need the Shader Model 6.10 intrinsics (ClusterID, TriangleObjectPositions); a device
  // without them runs the degraded path with shaders compiled without those intrinsics.
  m_features.shaderModel610 = m_features.shaderModel >= D3D_SHADER_MODEL_6_10;
  ComPtr<ID3D12Device16>                       device16;
  D3D12_FEATURE_DATA_D3D12_OPTIONS_RAYTRACING2 rt2{};
  if(m_features.shaderModel610 && SUCCEEDED(m_device.As(&device16))
     && SUCCEEDED(device16->CheckFeatureSupport1(D3D12_FEATURE_D3D12_OPTIONS_RAYTRACING2, &rt2, sizeof(rt2), D3D12_PREVIEW_SDK_VERSION))
     && rt2.ClustersAndPTLASSupported && SUCCEEDED(m_device.As(&m_raytracing2Device)))
  {
    m_features.clustersAndPtlas = true;
  }
  else
  {
    m_raytracing2Device.Reset();
    LOGW("Clusters and partitioned TLAS not supported by this device/runtime%s\n",
         m_features.shaderModel610 ? "" : " (needs Shader Model 6.10)");
  }
  return m_features.clustersAndPtlas;
}

ComPtr<ID3D12CommandListRaytracing2> Context::raytracing2CommandList(CommandList cmd) const
{
  ComPtr<ID3D12CommandListRaytracing2> result;
  if(hasClustersAndPtlas() && cmd)
  {
    if(FAILED(cmd->QueryInterface(IID_PPV_ARGS(&result))))
    {
      result.Reset();
    }
  }
  return result;
}

//--------------------------------------------------------------------------------------------------

void Context::waitIdle()
{
  m_queue.waitIdle();
  releaseCompletedSlots();
  checkDeviceRemoved();
}

uint64_t Context::submit(ID3D12CommandList* cmd)
{
  return m_queue.submit(cmd);
}

void Context::submitAndWait(ID3D12CommandList* cmd)
{
  const uint64_t value = submit(cmd);
  m_queue.waitForValue(value);
  releaseCompletedSlots();
  if(checkDeviceRemoved() && submitTraceEnabled())
  {
    LOGE("[submit %llu] the device was lost while executing this submission\n", static_cast<unsigned long long>(value));
  }
}

bool Context::checkDeviceRemoved() const
{
  if(m_removalReported.load())
    return true;
  if(!m_core.checkDeviceRemoved())
    return false;
  // nvdx12 logs the full removal report on every call; once is enough.
  m_removalReported = true;
  return true;
}

void Context::checkpoint(const char* name) const
{
  if(!submitTraceEnabled() || !m_device)
  {
    return;
  }
  const HRESULT removed = m_device->GetDeviceRemovedReason();
  LOGI("[checkpoint] %s: %s\n", name, FAILED(removed) ? "DEVICE REMOVED" : "ok");
}

//--------------------------------------------------------------------------------------------------

void Context::releaseCompletedSlots()
{
  const uint64_t  completed = completedValue();
  std::lock_guard lock(m_slotMutex);
  for(size_t i = 0; i < m_slotReleases.size();)
  {
    const SlotRelease& release = m_slotReleases[i];
    if(release.cmd == nullptr && release.fenceValue <= completed)
    {
      if(m_heap)
      {
        m_heap->releaseSlots(release.firstSlot, release.count);
      }
      m_slotReleases[i] = m_slotReleases.back();
      m_slotReleases.pop_back();
    }
    else
    {
      i++;
    }
  }
}

void Context::deferSlotRelease(ID3D12CommandList* cmd, uint32_t firstSlot, uint32_t count)
{
  if(count == 0)
  {
    return;
  }
  std::lock_guard lock(m_slotMutex);
  m_slotReleases.push_back({cmd, 0, firstSlot, count});
}

void Context::cmdPushData(CommandList cmd, const void* data, uint32_t size)
{
  m_uploadRing.cmdPushData(cmd, data, size, nvdx12::BindPoint::eCompute);
}

//--------------------------------------------------------------------------------------------------

bool Context::createBuiltinKernels()
{
  ShaderCompiler compiler;
  if(FAILED(compiler.init(std::filesystem::path())))
  {
    LOGE("Built-in kernels: dxcompiler.dll could not be loaded\n");
    return false;
  }
  compiler.setMaxShaderModel(m_features.shaderModel);

  nvdx12::BuiltinKernels::InitInfo kernels{};
  kernels.device                = m_device.Get();
  kernels.compiler              = &compiler;
  kernels.rootSignature         = m_globalRootSignature.Get();
  kernels.pushDataRootParameter = nvdx12::kRootParamPushData;
  kernels.descriptorHeap        = m_heap;  // usually registered later through setDescriptorHeap
  kernels.uploadRing            = &m_uploadRing;
  const bool ok                 = SUCCEEDED(NVDX12_FAIL_REPORT(m_kernels.init(kernels)));
  // Transient slots of the blit and mipmap kernels are freed once their list executed.
  m_kernels.setSlotReleaseCallback(
      [this](ID3D12CommandList* cmd, uint32_t first, uint32_t count) { deferSlotRelease(cmd, first, count); });
  compiler.deinit();
  return ok;
}

}  // namespace dx12
