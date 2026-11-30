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

// VideoCapture — Media Foundation encoder backend.
//
// A Media Foundation IMFSinkWriter driven from the worker thread. The MF
// input format is NV12 (SDR) or P010 (HDR / HEVC Main 10).
//
// HDR (MF + HEVC Main 10) frames arrive as P010 produced on the GPU by the
// renderer's compute shader in 16-pixel-aligned planes; runHdrP010DirectLoop()
// repacks them when the encode size differs. SDR frames arrive as RGBA8 and are
// converted to NV12 on the worker thread.

#include "capture_video.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#include "nvutils/logger.hpp"

#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <codecapi.h>
#include <wrl/client.h>
#pragma comment(lib, "mfplat.lib")
#pragma comment(lib, "mfreadwrite.lib")
#pragma comment(lib, "mfuuid.lib")
#pragma comment(lib, "mf.lib")

#ifndef MFVideoFormat_HEVC
// MFVideoFormat_HEVC is missing from older Windows SDK headers; define it
// from the documented MMSDK GUID so HEVC encoding still compiles there.
// GUID: {43564548-0000-0010-8000-00AA00389B71}
DEFINE_GUID(MFVideoFormat_HEVC, 0x43564548, 0x0000, 0x0010, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71);
#endif

VideoCapture::~VideoCapture()
{
  stop();
}

struct VideoCapture::WinCapture
{
  Microsoft::WRL::ComPtr<IMFSinkWriter> writer;
  DWORD                                 streamIndex   = 0;
  LONGLONG                              sampleTime    = 0;
  LONGLONG                              frameDuration = 0;
  uint32_t                              width         = 0;
  uint32_t                              height        = 0;
  bool                                  coInitialized = false;
  bool                                  mfStarted     = false;  // MFStartup succeeded; finish() must call MFShutdown
  bool                                  writing       = false;  // BeginWriting succeeded; finish() must Finalize

  // BT.709 limited-range signaling for SDR, matching convertRgbaToNv12(). The
  // encoders write it into the stream only when primaries, transfer, matrix and
  // range are all set; without it players guess the matrix from the resolution.
  static void setSdrColorAttributes(IMFMediaType* type)
  {
    type->SetUINT32(MF_MT_VIDEO_PRIMARIES, MFVideoPrimaries_BT709);
    type->SetUINT32(MF_MT_TRANSFER_FUNCTION, MFVideoTransFunc_709);
    type->SetUINT32(MF_MT_YUV_MATRIX, MFVideoTransferMatrix_BT709);
    type->SetUINT32(MF_MT_VIDEO_NOMINAL_RANGE, MFNominalRange_16_235);
  }

  // BT.2100 PQ signaling (transfer 2084, BT.2020 primaries and matrix) at the
  // limited range fp16_to_p010 writes, all four set as for SDR. Numeric
  // literals because the symbolic enums are missing on some shipped Windows
  // SDKs; values match mfobjects.h.
  static void setHdrColorAttributes(IMFMediaType* type)
  {
    type->SetUINT32(MF_MT_TRANSFER_FUNCTION, 15 /*MFVideoTransFunc_2084*/);
    type->SetUINT32(MF_MT_VIDEO_PRIMARIES, 9 /*MFVideoPrimaries_BT2020*/);
    type->SetUINT32(MF_MT_YUV_MATRIX, 4 /*MFVideoTransferMatrix_BT2020_10*/);
    type->SetUINT32(MF_MT_VIDEO_NOMINAL_RANGE, MFNominalRange_16_235);
  }

  static std::string hrToString(HRESULT hr)
  {
    char buffer[64];
    snprintf(buffer, sizeof(buffer), "0x%08X", uint32_t(hr));
    return buffer;
  }

  bool start(const std::filesystem::path& filename, uint32_t w, uint32_t h, int32_t fps, float bitrateMbps, VideoCodec codec, bool hdr, std::string& error)
  {
    width         = w;
    height        = h;
    frameDuration = LONGLONG(10000000.0 / double(fps));
    sampleTime    = 0;

    HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if(SUCCEEDED(hr))
      coInitialized = true;
    else if(hr != RPC_E_CHANGED_MODE)
    {
      error = "CoInitializeEx failed: " + hrToString(hr);
      return false;
    }

    hr = MFStartup(MF_VERSION);
    if(FAILED(hr))
    {
      error = "MFStartup failed: " + hrToString(hr);
      return false;
    }
    mfStarted = true;

    Microsoft::WRL::ComPtr<IMFAttributes> attrs;
    hr = MFCreateAttributes(&attrs, 3);
    if(FAILED(hr))
    {
      error = "MFCreateAttributes failed: " + hrToString(hr);
      return false;
    }
    attrs->SetUINT32(MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, TRUE);
    attrs->SetUINT32(MF_SINK_WRITER_DISABLE_THROTTLING, TRUE);
    attrs->SetGUID(MF_TRANSCODE_CONTAINERTYPE, MFTranscodeContainerType_MPEG4);

    std::wstring wpath = filename.native();
    hr                 = MFCreateSinkWriterFromURL(wpath.c_str(), nullptr, attrs.Get(), &writer);
    if(FAILED(hr))
    {
      error = "MFCreateSinkWriterFromURL failed: " + hrToString(hr);
      return false;
    }

    Microsoft::WRL::ComPtr<IMFMediaType> outType;
    hr = MFCreateMediaType(&outType);
    if(FAILED(hr))
    {
      error = "MFCreateMediaType failed: " + hrToString(hr);
      return false;
    }
    outType->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    if(codec == VideoCodec::eH265)
    {
      outType->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_HEVC);
      outType->SetUINT32(MF_MT_MPEG2_PROFILE, hdr ? eAVEncH265VProfile_Main_420_10 : eAVEncH265VProfile_Main_420_8);
    }
    else
    {
      outType->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_H264);
      outType->SetUINT32(MF_MT_MPEG2_PROFILE, eAVEncH264VProfile_High);
    }
    if(hdr)
      setHdrColorAttributes(outType.Get());
    else
      setSdrColorAttributes(outType.Get());
    // Auto bitrate: 8 bits per pixel per second (fps-independent), capped at
    // 80 Mbps; an explicit bitrateMbps is clamped to [1, 300] Mbps.
    const uint32_t bitrate = (bitrateMbps > 0.f) ?
                                 uint32_t(std::clamp(double(bitrateMbps) * 1'000'000.0, 1'000'000.0, 300'000'000.0)) :
                                 uint32_t(std::min(uint64_t(w) * uint64_t(h) * 8, uint64_t(80'000'000)));
    outType->SetUINT32(MF_MT_AVG_BITRATE, bitrate);
    outType->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
    MFSetAttributeSize(outType.Get(), MF_MT_FRAME_SIZE, w, h);
    MFSetAttributeRatio(outType.Get(), MF_MT_FRAME_RATE, fps, 1);
    MFSetAttributeRatio(outType.Get(), MF_MT_PIXEL_ASPECT_RATIO, 1, 1);

    hr = writer->AddStream(outType.Get(), &streamIndex);
    if(FAILED(hr))
    {
      error = "AddStream failed: " + hrToString(hr);
      return false;
    }

    Microsoft::WRL::ComPtr<IMFMediaType> inType;
    hr = MFCreateMediaType(&inType);
    if(FAILED(hr))
    {
      error = "MFCreateMediaType input failed: " + hrToString(hr);
      return false;
    }
    inType->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    inType->SetGUID(MF_MT_SUBTYPE, hdr ? MFVideoFormat_P010 : MFVideoFormat_NV12);
    inType->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
    MFSetAttributeSize(inType.Get(), MF_MT_FRAME_SIZE, w, h);
    MFSetAttributeRatio(inType.Get(), MF_MT_FRAME_RATE, fps, 1);
    MFSetAttributeRatio(inType.Get(), MF_MT_PIXEL_ASPECT_RATIO, 1, 1);
    if(hdr)
      setHdrColorAttributes(inType.Get());
    else
      setSdrColorAttributes(inType.Get());
    // Don't set MF_MT_FIXED_SIZE_SAMPLES / MF_MT_SAMPLE_SIZE / MF_MT_DEFAULT_STRIDE;
    // the encoder infers them from the subtype and dimensions. Specifying them explicitly
    // can trigger MF_E_INVALIDMEDIATYPE on some hardware encoders at high resolutions.

    hr = writer->SetInputMediaType(streamIndex, inType.Get(), nullptr);
    if(FAILED(hr))
    {
      error = "SetInputMediaType failed (" + std::to_string(w) + "x" + std::to_string(h) + " @ " + std::to_string(fps)
              + " fps, bitrate " + std::to_string(bitrate) + "): " + hrToString(hr);
      return false;
    }

    hr = writer->BeginWriting();
    if(FAILED(hr))
    {
      error = "BeginWriting failed: " + hrToString(hr);
      return false;
    }
    writing = true;

    return true;
  }

  bool writeFrame(const uint8_t* data, size_t size, std::string& error)
  {
    if(!writer)
      return false;

    Microsoft::WRL::ComPtr<IMFMediaBuffer> buffer;
    HRESULT                                hr = MFCreateMemoryBuffer(DWORD(size), &buffer);
    if(FAILED(hr))
    {
      error = "MFCreateMemoryBuffer failed: " + hrToString(hr);
      return false;
    }

    BYTE* dst    = nullptr;
    DWORD maxLen = 0;
    hr           = buffer->Lock(&dst, &maxLen, nullptr);
    if(FAILED(hr))
    {
      error = "Buffer Lock failed: " + hrToString(hr);
      return false;
    }
    memcpy(dst, data, size);
    buffer->Unlock();
    buffer->SetCurrentLength(DWORD(size));

    Microsoft::WRL::ComPtr<IMFSample> sample;
    hr = MFCreateSample(&sample);
    if(FAILED(hr))
    {
      error = "MFCreateSample failed: " + hrToString(hr);
      return false;
    }
    sample->AddBuffer(buffer.Get());
    sample->SetSampleTime(sampleTime);
    sample->SetSampleDuration(frameDuration);

    hr = writer->WriteSample(streamIndex, sample.Get());
    if(FAILED(hr))
    {
      error = "WriteSample failed: " + hrToString(hr);
      return false;
    }

    sampleTime += frameDuration;
    return true;
  }

  // Releases whatever start() acquired, including after a partial start()
  // failure. Must run on the thread that called start().
  HRESULT finish()
  {
    const HRESULT result = writer && writing ? writer->Finalize() : S_OK;
    writer.Reset();
    writing = false;
    if(mfStarted)
      MFShutdown();
    mfStarted = false;
    if(coInitialized)
      CoUninitialize();
    coInitialized = false;
    return result;
  }
};

void VideoCapture::WinCaptureDeleter::operator()(WinCapture* ptr) noexcept
{
  delete ptr;
}


bool VideoCapture::start(const std::filesystem::path& filename, uint32_t width, uint32_t height, int32_t fps, float bitrateMbps, VideoCodec codec, bool hdr)
{
  stop();

  if(width == 0 || height == 0)
  {
    m_lastError = "Invalid capture size";
    return false;
  }

  if(hdr && codec == VideoCodec::eH264)
  {
    LOGW("HDR video requires H.265; switching codec to HEVC\n");
    codec = VideoCodec::eH265;
  }

  m_filename    = filename;
  m_width       = width;
  m_height      = height;
  m_fps         = std::max(1, fps);
  m_bitrateMbps = bitrateMbps;
  m_codec       = codec;
  m_hdr         = hdr;
  m_frameIndex  = 0;
  m_lastError.clear();
  m_writeFailed.store(false, std::memory_order_relaxed);
  m_sizeMismatchLogged = false;
  {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_droppedFrames = 0;
  }

  // Media Foundation encoding (H.264 or H.265).
  // All MF/COM work is done on the worker thread to avoid COM apartment
  // issues (the main thread may be STA, so MF objects must be created and
  // used on the same MTA thread).
  // MF FRAME_SIZE is the capture size rounded up to even (NV12 / P010 need
  // even dimensions). The encoders pad to their block size internally and
  // signal the crop in the stream, so a 1080-row capture stays 1080 rows; an
  // aligned FRAME_SIZE would be encoded and displayed as-is (1088 rows).
  m_encodeWidth  = (m_width + 1) & ~1u;
  m_encodeHeight = (m_height + 1) & ~1u;
  if(!m_winCapture)
    m_winCapture.reset(new WinCapture());

  // RGBA8 frames arrive at the source size. The GPU P010 pass writes
  // 16-pixel-aligned planes (see p010StorageWidth()); runHdrP010DirectLoop()
  // repacks them to the encode size.
  m_inputBytes = hdr ? size_t(p010StorageWidth()) * size_t(p010StorageHeight()) * 3 : size_t(m_width) * size_t(m_height) * 4;
  m_stopRequested    = false;
  m_workerInitDone   = false;
  m_workerInitResult = false;
  m_running          = true;
  m_worker           = std::thread(&VideoCapture::workerLoop, this);

  // Wait for the worker thread to finish MF initialization
  {
    std::unique_lock<std::mutex> lock(m_mutex);
    m_cv.wait(lock, [this] { return m_workerInitDone; });
  }

  if(!m_workerInitResult)
  {
    {
      std::lock_guard<std::mutex> lock(m_mutex);
      m_stopRequested = true;
    }
    m_cv.notify_all();
    if(m_worker.joinable())
      m_worker.join();
    m_running = false;
    return false;
  }

  return true;
}

void VideoCapture::stop()
{
  if(!m_running.load())
    return;

  {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_stopRequested = true;
  }
  m_cv.notify_all();
  if(m_worker.joinable())
    m_worker.join();

  // The writer lifecycle (BeginWriting / Finalize) is owned by the worker
  // thread to keep all MF/COM calls in a single apartment; once it has been
  // joined the file is finalized and a failure it latched is visible here.

  {
    std::lock_guard<std::mutex> lock(m_mutex);
    if(m_droppedFrames > 0)
      LOGW("Video capture: %llu frames dropped because the encoder could not keep up\n",
           static_cast<unsigned long long>(m_droppedFrames));
  }

  m_running       = false;
  m_stopRequested = false;
  m_queue.clear();
  {
    std::lock_guard<std::mutex> lock(m_recycleMutex);
    m_recycled.clear();
  }
}

std::vector<uint8_t> VideoCapture::getRecycledBuffer(size_t size)
{
  {
    std::lock_guard<std::mutex> lock(m_recycleMutex);
    if(!m_recycled.empty())
    {
      std::vector<uint8_t> buf = std::move(m_recycled.back());
      m_recycled.pop_back();
      buf.resize(size);
      return buf;
    }
  }
  return std::vector<uint8_t>(size);
}

void VideoCapture::enqueueFrame(std::vector<uint8_t>&& pixels)
{
  if(!m_running.load() || pixels.empty())
    return;

  if(m_inputBytes != 0 && pixels.size() != m_inputBytes)
  {
    if(!m_sizeMismatchLogged)
      LOGW("Video capture: frame size mismatch (got %zu, expected %zu), dropping frames\n", pixels.size(), m_inputBytes);
    m_sizeMismatchLogged = true;
    return;
  }
  m_sizeMismatchLogged = false;

  {
    std::lock_guard<std::mutex> lock(m_mutex);
    if(m_queue.size() >= m_maxQueuedFrames)
    {
      // Encoder can't keep up: drop rather than block the render thread, and
      // report the total in stop() instead of logging every frame.
      m_droppedFrames++;
      return;
    }
    m_queue.emplace_back(std::move(pixels));
  }
  m_cv.notify_one();
}

// BT.709 RGBA8 -> NV12, limited range: Y' 16..235, CbCr 16..240, chroma
// averaged per 2x2 block. Full-res Y plane, then interleaved CbCr at half res.
// The destination may be one pixel larger than the source (NV12 needs even
// dimensions); reads past the source clamp to the last row/column.
static void convertRgbaToNv12(uint32_t                    sourceWidth,
                              uint32_t                    sourceHeight,
                              uint32_t                    encodeWidth,
                              uint32_t                    encodeHeight,
                              const std::vector<uint8_t>& frame,
                              std::vector<uint8_t>&       nv12Out)
{
  const uint32_t w  = sourceWidth;
  const uint32_t h  = sourceHeight;
  const uint32_t ew = encodeWidth;
  const uint32_t eh = encodeHeight;

  const uint8_t* src = frame.data();
  nv12Out.resize(size_t(ew) * size_t(eh) * 3 / 2);
  uint8_t* yPlane  = nv12Out.data();
  uint8_t* uvPlane = nv12Out.data() + size_t(ew) * size_t(eh);

  for(uint32_t y = 0; y < eh; y++)
  {
    const uint32_t sy  = std::min(y, h - 1);
    const uint8_t* row = src + size_t(sy) * size_t(w) * 4;
    for(uint32_t x = 0; x < ew; x++)
    {
      const uint32_t sx   = std::min(x, w - 1);
      const uint8_t  r    = row[sx * 4 + 0];
      const uint8_t  g    = row[sx * 4 + 1];
      const uint8_t  b    = row[sx * 4 + 2];
      int32_t        yVal = (47 * r + 157 * g + 16 * b + 128) >> 8;
      yVal += 16;
      yPlane[y * ew + x] = uint8_t(std::clamp(yVal, 0, 255));
    }
  }

  for(uint32_t y = 0; y < eh; y += 2)
  {
    const uint32_t sy0  = std::min(y, h - 1);
    const uint32_t sy1  = std::min(y + 1, h - 1);
    const uint8_t* row0 = src + size_t(sy0) * size_t(w) * 4;
    const uint8_t* row1 = src + size_t(sy1) * size_t(w) * 4;
    for(uint32_t x = 0; x < ew; x += 2)
    {
      uint32_t sx0 = std::min(x, w - 1);
      uint32_t sx1 = std::min(x + 1, w - 1);
      int32_t  r   = row0[sx0 * 4 + 0] + row0[sx1 * 4 + 0] + row1[sx0 * 4 + 0] + row1[sx1 * 4 + 0];
      int32_t  g   = row0[sx0 * 4 + 1] + row0[sx1 * 4 + 1] + row1[sx0 * 4 + 1] + row1[sx1 * 4 + 1];
      int32_t  b   = row0[sx0 * 4 + 2] + row0[sx1 * 4 + 2] + row1[sx0 * 4 + 2] + row1[sx1 * 4 + 2];
      r >>= 2;
      g >>= 2;
      b >>= 2;
      int32_t uVal = (-26 * r - 87 * g + 112 * b + 128) >> 8;
      int32_t vVal = (112 * r - 102 * g - 10 * b + 128) >> 8;
      uVal += 128;
      vVal += 128;
      size_t uvIndex       = (y / 2) * ew + x;
      uvPlane[uvIndex + 0] = uint8_t(std::clamp(uVal, 0, 255));
      uvPlane[uvIndex + 1] = uint8_t(std::clamp(vVal, 0, 255));
    }
  }
}

bool VideoCapture::initializeMfBackend()
{
  bool initOk = m_winCapture->start(m_filename, m_encodeWidth, m_encodeHeight, m_fps, m_bitrateMbps, m_codec, m_hdr, m_lastError);
  {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_workerInitResult = initOk;
    m_workerInitDone   = true;
  }
  m_cv.notify_all();

  if(!initOk)
  {
    LOGE("Video capture: MF initialization failed on worker thread: %s\n", m_lastError.c_str());
    return false;
  }
  LOGI("Video capture: MF writer initialized on worker thread (%ux%u)\n", m_encodeWidth, m_encodeHeight);
  return true;
}

void VideoCapture::finalizeMfBackend()
{
  LOGI("Video capture: finalizing, frames written %lld\n", (long long)m_frameIndex);
  const HRESULT result = m_winCapture->finish();
  if(FAILED(result))
    failWrite("Finalize failed (" + WinCapture::hrToString(result) + ")");
}

// A failed WriteSample (full disk, removed drive) is latched by failWrite(),
// so it surfaces through writeFailed(); the frames after it are dropped
// instead of failing and logging one by one.
bool VideoCapture::writeMfFrame(const uint8_t* data, size_t size)
{
  if(m_writeFailed.load(std::memory_order_relaxed))
    return false;
  std::string error;
  bool        written = false;
  try
  {
    written = m_winCapture->writeFrame(data, size, error);
  }
  catch(const std::exception& e)
  {
    error = e.what();
  }
  if(!written)
  {
    failWrite("WriteSample failed (" + error + ")");
    return false;
  }
  m_frameIndex++;
  return true;
}

void VideoCapture::runHdrP010DirectLoop()
{
  const uint32_t       storageWidth  = p010StorageWidth();
  const uint32_t       storageHeight = p010StorageHeight();
  std::vector<uint8_t> packed;
  while(true)
  {
    std::vector<uint8_t> frame;
    {
      std::unique_lock<std::mutex> lock(m_mutex);
      m_cv.wait(lock, [&] { return !m_queue.empty() || m_stopRequested; });
      if(m_stopRequested && m_queue.empty())
        break;
      frame = std::move(m_queue.front());
      m_queue.pop_front();
    }
    // writeFrame copies the bytes into an MF IMFMediaBuffer before returning,
    // so the buffer is safe to recycle as soon as the call completes. After a
    // write failure frames are only recycled, as in runSdrEncodeLoop.
    if(!m_writeFailed.load(std::memory_order_relaxed))
    {
      if(storageWidth == m_encodeWidth && storageHeight == m_encodeHeight)
      {
        writeMfFrame(frame.data(), frame.size());
      }
      else
      {
        // Repack the 16-aligned GPU planes to the encode size: Y rows, then
        // interleaved CbCr rows at half height, 2 bytes per sample.
        const size_t srcRowBytes = size_t(storageWidth) * 2;
        const size_t dstRowBytes = size_t(m_encodeWidth) * 2;
        packed.resize(dstRowBytes * m_encodeHeight * 3 / 2);
        const uint8_t* srcUv = frame.data() + srcRowBytes * storageHeight;
        uint8_t*       dstUv = packed.data() + dstRowBytes * m_encodeHeight;
        for(uint32_t y = 0; y < m_encodeHeight; y++)
          std::memcpy(packed.data() + y * dstRowBytes, frame.data() + y * srcRowBytes, dstRowBytes);
        for(uint32_t y = 0; y < m_encodeHeight / 2; y++)
          std::memcpy(dstUv + y * dstRowBytes, srcUv + y * srcRowBytes, dstRowBytes);
        writeMfFrame(packed.data(), packed.size());
      }
    }

    {
      std::lock_guard<std::mutex> lock(m_recycleMutex);
      m_recycled.push_back(std::move(frame));
    }
  }
}

void VideoCapture::runSdrEncodeLoop()
{
  std::vector<uint8_t> nv12;  // reused across frames
  while(true)
  {
    std::vector<uint8_t> frame;
    {
      std::unique_lock<std::mutex> lock(m_mutex);
      m_cv.wait(lock, [&] { return m_stopRequested || !m_queue.empty(); });

      if(m_stopRequested && m_queue.empty())
        break;

      frame = std::move(m_queue.front());
      m_queue.pop_front();
    }

    if(!m_writeFailed.load(std::memory_order_relaxed))
    {
      convertRgbaToNv12(m_width, m_height, m_encodeWidth, m_encodeHeight, frame, nv12);
      writeMfFrame(nv12.data(), nv12.size());
    }

    // Encoded or dropped, the frame's bytes are no longer needed.
    std::lock_guard<std::mutex> lock(m_recycleMutex);
    m_recycled.push_back(std::move(frame));
  }
}

void VideoCapture::workerLoop()
{
  // An exception escaping a std::thread terminates the process; latch it as a
  // write failure instead and release a start() still waiting for MF init.
  try
  {
    runWorker();
  }
  catch(const std::exception& e)
  {
    failWrite(std::string("encoder worker failed: ") + e.what());
  }
  catch(...)
  {
    failWrite("encoder worker failed with a non-standard exception");
  }
  // Release the writer and MF/COM on their owning thread, including failed starts and exceptions.
  finalizeMfBackend();
  {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_workerInitDone = true;
  }
  m_cv.notify_all();
}

void VideoCapture::runWorker()
{
  // Initialize COM and Media Foundation on this thread so all MF calls
  // happen in the same apartment (avoids STA/MTA cross-thread issues that
  // make WriteSample fail silently when the main thread is in STA).
  if(!initializeMfBackend())
    return;

  if(m_hdr)
  {
    runHdrP010DirectLoop();
  }
  else
  {
    // SDR path: a single converter+writer is enough since
    // RGBA8 -> NV12 is cheap relative to the encoder.
    runSdrEncodeLoop();
  }
}

// Latch the first write failure of this recording. Only the worker thread
// writes frames (see m_writeFailed in the header), so the flag doubles as a
// log-once guard: every later failure is a consequence of the same full /
// removed disk and stays silent.
void VideoCapture::failWrite(const std::string& what)
{
  if(m_writeFailed.load(std::memory_order_relaxed))
    return;
  m_lastError = what;
  LOGE("Video capture: %s -- the output file is incomplete\n", m_lastError.c_str());
  m_writeFailed.store(true, std::memory_order_release);
}
