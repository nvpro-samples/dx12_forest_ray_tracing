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

// Out-of-line Resources members: shader-cache directory bookkeeping, upload
// flushes, shader compilation and compute pipeline creation on the global
// root signature.

#include "resources.hpp"

#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <utility>

#include "nvutils/file_operations.hpp"
#include "nvutils/logger.hpp"

#include "../app_common.hpp"
#include "../fatal_error_log.hpp"

bool forestNoTrifetchEnv()
{
  static const bool enabled = app_common::envFlagSet("DXFOREST_NO_TRIFETCH");
  return enabled;
}

void Resources::initShaderCache(const std::filesystem::path& cacheDir)
{
  // The directory name carries a version tag so DXIL written by a build with
  // a different compile-argument set does not seed this one; bump it when the
  // shader interface changes incompatibly. The compiler keys every entry by
  // the hash of the preprocessed source and the compile arguments.
  m_shaderCachePath = cacheDir / "dxil_cache_v1";

  if(shaderCompiler == nullptr)
  {
    LOGW("Shader cache directory %s requested before the shader compiler exists; caching stays off\n",
         nvutils::utf8FromPath(m_shaderCachePath).c_str());
    return;
  }

  std::error_code fsError;
  std::filesystem::create_directories(m_shaderCachePath, fsError);
  if(fsError)
  {
    LOGW("Shader cache directory '%s' could not be created (%s); compiling without a cache\n",
         nvutils::utf8FromPath(m_shaderCachePath).c_str(), fsError.message().c_str());
    shaderCompiler->setCacheEnabled(false);
    return;
  }

  shaderCompiler->setCacheDir(m_shaderCachePath);
  shaderCompiler->setCacheEnabled(true);
  LOGI("Shader cache directory: %s\n", nvutils::utf8FromPath(m_shaderCachePath).c_str());
}

void Resources::deinitShaderCache()
{
  // DXIL entries are written as they are compiled; nothing is pending.
  if(shaderCompiler != nullptr && !m_shaderCachePath.empty())
  {
    LOGI("Shader cache: %u hits, %u misses\n", shaderCompiler->cacheHits(), shaderCompiler->cacheMisses());
  }
  m_shaderCachePath.clear();
}

void Resources::flushUploads() const
{
  // The render thread owns the queue (docs/DX12_PORTING_GUIDE.md section 11).
  const auto flush = [this]() { NVDX12_CHECK(uploader->flushPending()); };
  if(context->mainThreadDispatch())
    context->mainThreadDispatch()(flush);
  else
    flush();
}

void Resources::finishUploads() const
{
  flushUploads();
  NVDX12_CHECK(uploader->waitForCompletion());
}

// fatalerrorlog::fatal ends the process with _Exit(3), which is safe from any
// thread the pipelines are built on (the loader thread, the render thread).
void Resources::exitOnFatalShaderFailure(const std::string& message) const
{
  LOGE("%s\n", message.c_str());
  fatalerrorlog::fatal("Shader failures are fatal in headless runs; exiting");
}

dx12::ComPtr<ID3D12PipelineState> Resources::createComputePipeline(const dx12::ShaderBlob& blob, const char* debugName) const
{
  const char* name = debugName != nullptr ? debugName : "(unnamed)";
  if(!blob.valid())
  {
    if(shaderFailureIsFatal)
      exitOnFatalShaderFailure(std::string("Cannot create compute pipeline ") + name + ": the shader blob is empty");
    LOGE("Cannot create compute pipeline %s: the shader blob is empty\n", name);
    return nullptr;
  }
  dx12::ComPtr<ID3D12PipelineState> pipeline = dx12::createComputePipeline(*context, blob, debugName);
  if(pipeline == nullptr && shaderFailureIsFatal)
    exitOnFatalShaderFailure(std::string("Compute pipeline ") + name + " could not be created");
  return pipeline;
}

bool Resources::rebuildComputePipeline(dx12::ComPtr<ID3D12PipelineState>&  pipeline,
                                       const std::filesystem::path&        shaderPath,
                                       dx12::ShaderBlob*                   outCompiled,
                                       std::span<const dx12::ShaderDefine> defines)
{
  dx12::ShaderBlob compiled = compileShader(shaderPath, "cs_6_6", "main", defines);
  if(!compiled.valid())
  {
    LOGW("Keeping the previous pipeline: %s did not compile\n", nvutils::utf8FromPath(shaderPath).c_str());
    return false;
  }

  const std::string debugName = nvutils::utf8FromPath(shaderPath.filename());

  dx12::ComPtr<ID3D12PipelineState> replacement = createComputePipeline(compiled, debugName.c_str());
  if(replacement == nullptr)
    return false;

  // The previous PSO may still be referenced by a command list in flight;
  // releasing it is only safe once the queue has drained.
  if(pipeline != nullptr)
  {
    context->waitIdle();
  }
  pipeline = std::move(replacement);
  if(outCompiled != nullptr)
    *outCompiled = std::move(compiled);
  return true;
}

dx12::ShaderBlob Resources::compileShader(const std::filesystem::path&        filePath,
                                          const char*                         profile,
                                          const char*                         entryPoint,
                                          std::span<const dx12::ShaderDefine> defines) const
{
  dx12::ShaderBlob compiled = shaderCompiler->compileFile(filePath, profile, entryPoint, defines);
  if(!compiled.valid() && shaderFailureIsFatal)
    exitOnFatalShaderFailure("Shader " + nvutils::utf8FromPath(filePath) + " failed to compile:\n" + compiled.errors);
  // dxc diagnostics: warnings when the blob is valid, the error list otherwise.
  if(!compiled.errors.empty())
  {
    nvutils::Logger::getInstance().log(nvutils::Logger::LogLevel::eWARNING, "%s", compiled.errors.c_str());
  }
  return compiled;
}

std::vector<uint8_t> Resources::readBufferToHost(const dx12::Buffer& buffer)
{
  std::vector<uint8_t> data;
  if(!buffer || buffer.bufferSize == 0)
    return data;

  data.resize(static_cast<size_t>(buffer.bufferSize));
  // Upload and readback heap buffers stay mapped for their lifetime.
  if(buffer.mapping != nullptr)
  {
    std::memcpy(data.data(), buffer.mapping, data.size());
    return data;
  }

  dx12::Buffer hostReadback;
  if(FAILED(NVDX12_FAIL_REPORT(allocator->createBuffer(hostReadback, buffer.bufferSize, D3D12_RESOURCE_FLAG_NONE,
                                                       dx12::MemoryUsage::eHostReadback)))
     || hostReadback.mapping == nullptr)
  {
    allocator->destroyBuffer(hostReadback);
    return {};
  }
  dx12::setDebugName(hostReadback.buffer.Get(), "Buffer readback");
  {
    // The destructor submits the copy and waits for it to complete.
    dx12::ScopeCommandList cmd(*context);
    dx12::cmdCopyBuffer(cmd, buffer, 0, hostReadback, 0, buffer.bufferSize);
  }
  std::memcpy(data.data(), hostReadback.mapping, data.size());
  allocator->destroyBuffer(hostReadback);
  return data;
}

std::vector<uint8_t> Resources::readImageToHost(dx12::Image& image)
{
  std::vector<uint8_t> pixels;

  const uint32_t bpp = dx12::formatBytesPerPixel(image.format);
  if(bpp == 0)
  {
    LOGE("Unsupported format %d\n", int32_t(image.format));
    return pixels;
  }

  // Readback buffer laid out with the 256-byte aligned row pitch.
  const dx12::SubresourceFootprint footprint = dx12::imageSubresourceFootprint(image, 0, 0, 0);

  dx12::Buffer buffer;
  if(FAILED(NVDX12_FAIL_REPORT(allocator->createBuffer(buffer, footprint.totalBytes, D3D12_RESOURCE_FLAG_NONE,
                                                       dx12::MemoryUsage::eHostReadback))))
  {
    return pixels;
  }
  dx12::setDebugName(buffer.buffer.Get(), "Image readback");

  const D3D12_BARRIER_LAYOUT previousLayout = image.layout;
  {
    // The destructor submits and waits, so the mapping below sees the copy.
    dx12::ScopeCommandList tempCmd(*context);

    // Transitions the image to COPY_SOURCE itself.
    dx12::cmdCopyImageToBuffer(tempCmd, image, buffer, 0);

    if(previousLayout != D3D12_BARRIER_LAYOUT_UNDEFINED)
    {
      dx12::cmdImageBarrier(tempCmd, image, previousLayout);
    }
  }

  // Strip the row pitch into tightly packed pixels.
  if(buffer.mapping != nullptr)
  {
    const uint64_t rowBytes = footprint.rowSizeInBytes;
    const uint64_t rowPitch = footprint.footprint.Footprint.RowPitch;
    pixels.resize(size_t(rowBytes) * footprint.rowCount);
    for(uint32_t row = 0; row < footprint.rowCount; row++)
    {
      std::memcpy(pixels.data() + size_t(row) * rowBytes,
                  buffer.mapping + footprint.footprint.Offset + uint64_t(row) * rowPitch, size_t(rowBytes));
    }
  }
  allocator->destroyBuffer(buffer);
  return pixels;
}
