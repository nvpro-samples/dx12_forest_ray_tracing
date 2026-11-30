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

// Producer/consumer video encoder behind video capture (toolbar, Capture
// panel, --videocapture).
//
// The render thread calls `enqueueFrame` with raw pixels; a worker thread
// drains the queue and feeds Media Foundation: hardware-accelerated H.264 or
// H.265, including 10-bit P010 input for HDR / HEVC Main 10. All MF/COM calls
// stay on the worker thread, which initializes its own MTA apartment: the main
// thread's apartment varies (STA after the startup file dialog, MTA once the
// audio device is open).
// The first write failure is latched into `m_writeFailed` (see failWrite()),
// so a full disk or a removed drive surfaces through `writeFailed()` /
// `lastError()`.
//
// `getRecycledBuffer` exists because frames can be tens of MB at 4K; reusing
// std::vector<uint8_t> allocations across frames avoids heap churn that
// otherwise dominates the encode pipeline.

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

enum class VideoCodec
{
  eH264,
  eH265
};

class VideoCapture
{
public:
  VideoCapture() = default;
  ~VideoCapture();

  // bitrateMbps <= 0 means auto (resolution-dependent default).
  // When hdr=true, uses the HEVC Main 10 profile with BT.2100 PQ / BT.2020
  // color signaling (no mastering-display metadata); the enqueued
  // frames must then be P010 (10-bit YUV, GPU-converted) at the 16-pixel
  // aligned plane size (p010StorageWidth / Height). Otherwise they are RGBA8 at
  // width x height.
  bool start(const std::filesystem::path& filename,
             uint32_t                     width,
             uint32_t                     height,
             int32_t                      fps,
             float                        bitrateMbps = 0.f,
             VideoCodec                   codec       = VideoCodec::eH265,
             bool                         hdr         = false);
  void stop();

  bool isActive() const { return m_running.load(); }
  // Settings the running capture was started with (a later settings change
  // does not affect them): frame rate, codec (HEVC whenever HDR), bitrate in
  // Mbps (<= 0: auto) and HDR.
  int32_t            fps() const { return m_fps; }
  VideoCodec         codec() const { return m_codec; }
  float              bitrateMbps() const { return m_bitrateMbps; }
  bool               hdr() const { return m_hdr; }
  const std::string& lastError() const { return m_lastError; }
  // Frames refused because the encoder queue was full (the video skips time
  // there); reset by start().
  uint64_t droppedFrames() const
  {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_droppedFrames;
  }
  const std::filesystem::path& outputPath() const { return m_filename; }
  // True once a sample write or finalization fails. Sticky until the next start();
  // once set, lastError() is stable and can be read while capture is active.
  bool writeFailed() const { return m_writeFailed.load(std::memory_order_acquire); }

  void enqueueFrame(std::vector<uint8_t>&& pixels);

  // Get a recycled buffer (avoids a heap allocation per large frame).
  // Falls back to a fresh allocation if the recycle pool is empty.
  std::vector<uint8_t> getRecycledBuffer(size_t size);


private:
  // Latch the first write failure (m_writeFailed + m_lastError + one LOGE);
  // later failures of the same recording stay silent.
  void failWrite(const std::string& what);

  // Runs the encoder and releases MF/COM on the same worker thread,
  // including when initialization or encoding fails.
  void workerLoop();
  void runWorker();

  // Bring up Media Foundation on the worker thread and signal the main
  // thread via m_workerInitDone. Returns false if MF init failed; the caller
  // must return immediately.
  bool initializeMfBackend();
  // Finalize the MF sink writer and tear MF down on the thread that brought
  // it up.
  void finalizeMfBackend();
  // Hands one encoded-layout frame to MF. The first failure is latched through
  // failWrite(); later frames are dropped so stop() reports an incomplete file.
  bool writeMfFrame(const uint8_t* data, size_t size);
  // HDR path: P010 frames arrive pre-converted from the GPU. The dequeued
  // frame is moved into m_recycled only after writeFrame has copied its bytes
  // into an MF IMFMediaBuffer, so the recycle pool never aliases an in-flight
  // encoder buffer.
  void runHdrP010DirectLoop();

  // SDR path: dequeue raw RGBA frames, convert them inline to NV12 and feed
  // MF. Dequeued frames go back to the recycle pool.
  void runSdrEncodeLoop();

  std::atomic<bool>                m_running{false};
  bool                             m_stopRequested = false;
  std::thread                      m_worker;
  mutable std::mutex               m_mutex;
  std::condition_variable          m_cv;
  std::deque<std::vector<uint8_t>> m_queue;

  std::mutex                        m_recycleMutex;
  std::vector<std::vector<uint8_t>> m_recycled;

  uint32_t              m_width       = 0;
  uint32_t              m_height      = 0;
  int32_t               m_fps         = 60;
  float                 m_bitrateMbps = 0.f;  // <= 0 means auto
  VideoCodec            m_codec       = VideoCodec::eH265;
  bool                  m_hdr                = false;
  size_t                m_inputBytes  = 0;
  bool                  m_sizeMismatchLogged = false;  // a mismatched frame size is logged once until it matches again
  std::string           m_lastError;
  size_t                m_maxQueuedFrames = 30;
  uint64_t              m_droppedFrames   = 0;  // frames refused by enqueueFrame(); guarded by m_mutex
  std::filesystem::path m_filename;

  // Worker thread initialization result
  bool m_workerInitDone   = false;
  bool m_workerInitResult = false;

  // First write failure of the current recording; sticky until the next
  // start(). Frames are written only on the worker thread, so m_lastError has
  // a single writer: it is stored before the flag is released and never
  // touched afterwards.
  std::atomic<bool> m_writeFailed{false};

  int64_t m_frameIndex = 0;

  struct WinCapture;
  struct WinCaptureDeleter
  {
    void operator()(WinCapture* ptr) noexcept;
  };
  std::unique_ptr<WinCapture, WinCaptureDeleter> m_winCapture;
  uint32_t                                       m_encodeWidth  = 0;
  uint32_t                                       m_encodeHeight = 0;

  // Plane size of GPU-converted P010 frames: the capture size aligned to 16,
  // as allocated by VideoCaptureSystem and written by the P010 encode pass.
  uint32_t p010StorageWidth() const { return (m_width + 15) & ~15u; }
  uint32_t p010StorageHeight() const { return (m_height + 15) & ~15u; }
};
