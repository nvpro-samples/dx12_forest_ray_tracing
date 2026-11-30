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

#pragma once

// dx12::Context -- the device-level objects every pipeline shares, built
// from the nvdx12 pieces: the nvdx12::Context (factory, adapter, device,
// queue, feature table, DRED), a nvdx12::QueueTimeline on the direct queue,
// the upload ring that carries push data and inline buffer updates, the
// built-in compute kernels, the bindless root signature and the
// dispatch-indirect command signature. On top of those it holds what is
// specific to this application: the ID3D12DeviceRaytracing2 interfaces, the
// render-thread submission hook and the deferred descriptor releases.

#include <atomic>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include <nvdx12/builtin_kernels.hpp>
#include <nvdx12/context.hpp>
#include <nvdx12/queue.hpp>
#include <nvdx12/upload_ring.hpp>

#include "dx12_common.hpp"
#include "dx12_resources.hpp"

namespace dx12 {

struct ContextInitInfo
{
  bool     enableDebugLayer{false};     // the Agility SDK layers need Windows Developer Mode (or Graphics Tools)
  bool     enableGpuValidation{false};  // implies enableDebugLayer
  bool     breakOnError{false};         // info-queue break on ERROR / CORRUPTION when a debugger is attached
  bool     enableDred{true};            // breadcrumbs and page faults for checkDeviceRemoved(), debug layer or not
  int32_t  forceGPU{-1};  // != -1: adapter index in DXGI high-performance order (nvdx12::ContextInitInfo::forceGPU)
  // Enable D3D12ExperimentalShaderModels (SM 6.10 preview) and
  // D3D12RaytracingPreview. Required for partitioned TLAS and clusters;
  // harmless otherwise (the call fails and the context continues without it).
  bool enableExperimentalFeatures{true};
  // Size of the upload ring that backs cmdPushData / cmdUpdateBuffer.
  uint64_t uploadRingBytes{64ull << 20};
};

// The nvdx12 feature table plus what this application adds.
struct DeviceFeatures : nvdx12::DeviceFeatures
{
  bool     clustersAndPtlas{false};  // ID3D12DeviceRaytracing2 obtained and ClustersAndPTLASSupported
  bool     shaderModel610{false};    // Shader Model 6.10 device: ClusterID, TriangleObjectPositions
  uint64_t timestampFrequency{0};    // ticks per second on the direct queue
};

class Context
{
public:
  Context()                          = default;
  ~Context()                         = default;
  Context(const Context&)            = delete;
  Context& operator=(const Context&) = delete;

  // Creates the device, the direct queue, the feature table, the global
  // root signature, the command signature, the upload ring and the built-in
  // kernels. Returns false (after logging) when no adapter supports ray
  // tracing tier 1.1 with Shader Model 6.6 and enhanced barriers.
  bool init(const ContextInitInfo& info);
  void deinit();

  Device*                  device() const { return m_device.Get(); }
  nvdx12::Context*         core() { return &m_core; }            // the nvdx12 context
  nvdx12::QueueTimeline*   queueTimeline() { return &m_queue; }  // the direct queue and its fence
  IDXGIAdapter4*           adapter() const { return m_adapter.Get(); }
  ID3D12CommandQueue*      queue() const { return m_queue.getQueue(); }
  ID3D12DeviceRaytracing2* raytracing2Device() const { return m_raytracing2Device.Get(); }  // null without cluster / PTLAS support
  const DeviceFeatures&    features() const { return m_features; }
  bool                     hasClustersAndPtlas() const { return m_features.clustersAndPtlas; }

  // Obtains the ID3D12CommandListRaytracing2 interface for `cmd`; null without
  // cluster / PTLAS support.
  ComPtr<ID3D12CommandListRaytracing2> raytracing2CommandList(CommandList cmd) const;

  // ---- Fence -------------------------------------------------------------
  // The direct queue is only used from the render thread (docs/DX12_PORTING_GUIDE.md section 11).
  uint64_t lastSignaledValue() const { return m_queue.lastSignaledValue(); }
  uint64_t completedValue() const { return m_queue.completedValue(); }
  void     waitIdle();  // signal + wait, then releases the deferred slots

  // Submits one closed command list and returns the fence value that completes
  // it, or 0 when the queue rejects the signal (nvdx12::QueueTimeline::submit).
  uint64_t submit(ID3D12CommandList* cmd);
  // Submits and blocks until completion.
  void submitAndWait(ID3D12CommandList* cmd);

  // ---- Device-removed handling ---------------------------------------------
  // Returns true when the device has been lost. The first call that sees the
  // loss logs the removal reason and the DRED report; later calls stay quiet.
  bool checkDeviceRemoved() const;

  // ---- Shared pipeline objects --------------------------------------------
  // nvdx12's bindless root signature (nvdx12/pipeline.hpp): push data t0 and
  // root constants b0; shared by compute, graphics and RT pipelines.
  ID3D12RootSignature* globalRootSignature() const { return m_globalRootSignature.Get(); }
  // Command signature with a single DISPATCH argument (12 bytes).
  ID3D12CommandSignature* dispatchIndirectSignature() const { return m_dispatchSignature.Get(); }

  // ---- Upload ring --------------------------------------------------------
  // Thread-safe; the ring recycles its spans on every queue signal by itself.
  // Copies `size` bytes of push data into the ring and binds root parameter
  // 0 to it.
  void cmdPushData(CommandList cmd, const void* data, uint32_t size);

  // ---- Built-in kernels (fill, blit, mipmaps) -------------------------------
  nvdx12::BuiltinKernels& builtinKernels() { return m_kernels; }
  nvdx12::UploadRing&     uploadRing() { return m_uploadRing; }

  // ---- Main-thread dispatch -----------------------------------------------
  // Queue submission from worker threads goes through this hook so the
  // render thread stays the only submitter. The application installs
  // LoadingScreen::dispatchToMainThreadAndWait; the default runs the
  // function inline.
  using MainThreadDispatch = std::function<void(std::function<void()>)>;
  void                      setMainThreadDispatch(MainThreadDispatch fn) { m_mainThreadDispatch = std::move(fn); }
  const MainThreadDispatch& mainThreadDispatch() const { return m_mainThreadDispatch; }

  // ---- Descriptor heap hook ------------------------------------------------
  // The application sets the process heap once it exists; the built-in
  // kernels bind it and take transient slots from it. Not owned.
  void setDescriptorHeap(DescriptorHeapManager* heap)
  {
    m_heap = heap;
    m_kernels.setDescriptorHeap(heap);
  }
  DescriptorHeapManager* descriptorHeap() const { return m_heap; }

  // Releases `count` resource-heap slots once the command list they were
  // recorded into has executed: the queue's submit listener attaches the
  // fence value, releaseCompletedSlots frees them when it completes. Slots of
  // a list that is never submitted stay with the heap, whose deinit reclaims them.
  void deferSlotRelease(ID3D12CommandList* cmd, uint32_t firstSlot, uint32_t count);
  void deferSlotRelease(ID3D12CommandList* cmd, ImageSlot slot) { deferSlotRelease(cmd, slot.srv, 2); }
  // Frees the deferred slots whose list has executed (waitIdle and the frame loop).
  void releaseCompletedSlots();

  // Pulls pending debug-layer messages and forwards them to the logger.
  void drainDebugMessages() { m_core.drainDebugMessages(); }

  // Logs `name` with the device-removed state when DXFOREST_SUBMIT_TRACE is
  // set; placed between init phases to attribute a loss to one of them.
  void checkpoint(const char* name) const;

private:
  bool queryClustersAndPtlas();
  bool createBuiltinKernels();

  nvdx12::Context                 m_core;
  nvdx12::QueueTimeline           m_queue;
  ComPtr<IDXGIAdapter4>           m_adapter;
  ComPtr<Device>                  m_device;
  ComPtr<ID3D12DeviceRaytracing2> m_raytracing2Device;
  ComPtr<ID3D12RootSignature>     m_globalRootSignature;
  ComPtr<ID3D12CommandSignature>  m_dispatchSignature;
  nvdx12::UploadRing              m_uploadRing;
  nvdx12::BuiltinKernels          m_kernels;
  DeviceFeatures                  m_features{};
  MainThreadDispatch              m_mainThreadDispatch;
  mutable std::atomic<bool>       m_removalReported{false};
  DescriptorHeapManager*          m_heap{nullptr};

  // Deferred descriptor-slot releases (see deferSlotRelease).
  struct SlotRelease
  {
    ID3D12CommandList* cmd;         // list the descriptors were recorded into; null once submitted
    uint64_t           fenceValue;  // valid once submitted
    uint32_t           firstSlot;
    uint32_t           count;
  };
  std::vector<SlotRelease> m_slotReleases;
  mutable std::mutex       m_slotMutex;
};

}  // namespace dx12
