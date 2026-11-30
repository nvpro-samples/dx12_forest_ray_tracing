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

// RayTracingPipeline implementation.
//
// Per Kind we compile the stage libraries and pack them into one state
// object + SBT (see the header for the per-group layout). The shader
// filename derivation lives in getShaderFile() so it stays close to the
// StageIndices enum:
//
//   raytrace_minimal       (eMinimal)
//   raytrace_aux           (eAuxBuffers)
//   raytrace_beauty_gi     (eBeautyGlobalIllumination)
//
// Each is compiled in five flavors: rgen, rmiss, rchit (forest), rchit_terrain,
// rchit_lights. The hit group index baked into PTLAS instance descriptors
// must match the order in StageIndices (forest=0, terrain=1, lights=2). The
// minimal pass only reports barycentrics, so its three hit groups share one
// closest-hit source file, which exports all three closest-hit entry points.
//
// Every library exports the fixed entry names of docs/DX12_PORTING_GUIDE.md
// section 14 (RayGen, Miss, ClosestHit, ClosestHitTerrain, ClosestHitLights); the
// three state objects are separate, so the names recur across Kinds.

#include "ray_tracing_pipeline.hpp"
#include "terrain_dx12.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "nvutils/logger.hpp"
#include "nvutils/timers.hpp"

#include "resources.hpp"
#include "shaders/renderer/render_shaderio.h"  // float16_t alias payload.h relies on
#include "shaders/renderer/payload.h"

// Max recursion depth for the RT pipelines. Every trace is issued from a raygen
// (hit and miss shaders do not trace), so 1 suffices and is the limit every
// ray-tracing device supports.
static constexpr uint32_t kRtMaxRecursionDepth = 1;

// Payload sizes per Kind, from the structs in shaders/renderer/payload.h. The
// compiler reports the payload with the same natural layout the C++ side
// uses, so sizeof matches the size the state object is validated against.
// The aux variant prepends color, primary and primaryHitId to the hit state.
static constexpr uint32_t kBeautyPayloadBytes = uint32_t(sizeof(HitPayload));
static constexpr uint32_t kAuxPayloadBytes = kBeautyPayloadBytes + 2 * uint32_t(sizeof(glm::vec3)) + uint32_t(sizeof(uint32_t));
static constexpr uint32_t kMinimalPayloadBytes = uint32_t(sizeof(MinimalHitPayload));

// BuiltInTriangleIntersectionAttributes: two barycentric floats.
static constexpr uint32_t kAttributeBytes = 2 * sizeof(float);

static constexpr const wchar_t* kRaygenExport            = L"RayGen";
static constexpr const wchar_t* kMissExport              = L"Miss";
static constexpr const wchar_t* kClosestHitExport        = L"ClosestHit";
static constexpr const wchar_t* kClosestHitTerrainExport = L"ClosestHitTerrain";
static constexpr const wchar_t* kClosestHitLightsExport  = L"ClosestHitLights";
static constexpr const wchar_t* kHitGroupName            = L"HitGroup";
static constexpr const wchar_t* kHitGroupTerrainName     = L"HitGroupTerrain";
static constexpr const wchar_t* kHitGroupLightsName      = L"HitGroupLights";

static const char* getKindName(RayTracingPipeline::Kind kind)
{
  switch(kind)
  {
    case RayTracingPipeline::eMinimal:
      return "raytrace_minimal";
    case RayTracingPipeline::eAuxBuffers:
      return "raytrace_aux";
    case RayTracingPipeline::eBeautyGlobalIllumination:
      return "raytrace_beauty_gi";
    default:
      return "raytrace";
  }
}

// DXFOREST_DUMP_RT_STACK=<dir>: writes the stack size of each shader of the new
// state object, and the pipeline's, to <dir>/rt<kind>_stack.txt.
static void dumpRtStackSizes(RayTracingPipeline::Kind kind, ID3D12StateObject* stateObject)
{
  const char* dir = std::getenv("DXFOREST_DUMP_RT_STACK");
  if(dir == nullptr || dir[0] == '\0')
    return;
  dx12::ComPtr<ID3D12StateObjectProperties> properties;
  if(FAILED(stateObject->QueryInterface(IID_PPV_ARGS(&properties))))
    return;
  const std::string path = std::string(dir) + "/rt" + std::to_string(int(kind)) + "_stack.txt";
  FILE*             file = fopen(path.c_str(), "w");
  if(file == nullptr)
    return;
  const std::wstring shaders[] = {kRaygenExport, kMissExport, std::wstring(kHitGroupName) + L"::closesthit",
                                  std::wstring(kHitGroupTerrainName) + L"::closesthit",
                                  std::wstring(kHitGroupLightsName) + L"::closesthit"};
  for(const std::wstring& shader : shaders)
    fprintf(file, "%ls %llu\n", shader.c_str(), (unsigned long long)properties->GetShaderStackSize(shader.c_str()));
  fprintf(file, "pipeline %llu\n", (unsigned long long)properties->GetPipelineStackSize());
  fclose(file);
  LOGI("%s stack sizes written to %s\n", getKindName(kind), path.c_str());
}

static std::string getShaderFile(RayTracingPipeline::Kind kind, RayTracingPipeline::StageIndices index)
{
  std::string filename = std::string("renderer/") + getKindName(kind);

  const bool sharedMinimalHit = kind == RayTracingPipeline::eMinimal;

  switch(index)
  {
    case RayTracingPipeline::eRaygen:
      filename += ".rgen.hlsl";
      break;
    case RayTracingPipeline::eMiss:
      filename += ".rmiss.hlsl";
      break;
    case RayTracingPipeline::eClosestHit:
      filename += ".rchit.hlsl";
      break;
    case RayTracingPipeline::eClosestHitTerrain:
      filename += sharedMinimalHit ? ".rchit.hlsl" : "_terrain.rchit.hlsl";
      break;
    case RayTracingPipeline::eClosestHitLights:
      filename += sharedMinimalHit ? ".rchit.hlsl" : "_lights.rchit.hlsl";
      break;
    default:
      break;
  }
  return filename;
}

static const wchar_t* getExportName(RayTracingPipeline::StageIndices stage)
{
  switch(stage)
  {
    case RayTracingPipeline::eRaygen:
      return kRaygenExport;
    case RayTracingPipeline::eMiss:
      return kMissExport;
    case RayTracingPipeline::eClosestHit:
      return kClosestHitExport;
    case RayTracingPipeline::eClosestHitTerrain:
      return kClosestHitTerrainExport;
    case RayTracingPipeline::eClosestHitLights:
      return kClosestHitLightsExport;
    default:
      return L"";
  }
}

static uint32_t getPayloadBytes(RayTracingPipeline::Kind kind)
{
  switch(kind)
  {
    case RayTracingPipeline::eMinimal:
      return kMinimalPayloadBytes;
    case RayTracingPipeline::eAuxBuffers:
      return kAuxPayloadBytes;
    case RayTracingPipeline::eBeautyGlobalIllumination:
    default:
      return kBeautyPayloadBytes;
  }
}

// Record names of one SBT, in shader_hit_groups::Stage order.
static void setSbtRecords(dx12::SBTGenerator& sbt)
{
  sbt.reset();
  sbt.addRaygen(kRaygenExport);
  sbt.addMiss(kMissExport);
  sbt.addHitGroup(kHitGroupName);
  sbt.addHitGroup(kHitGroupTerrainName);
  sbt.addHitGroup(kHitGroupLightsName);
}


void RayTracingPipeline::init()
{
  for(uint32_t i = 0; i < eKindCount; i++)
  {
    setSbtRecords(sbt[i]);
  }
}


bool RayTracingPipeline::recompile(Kind kind, Resources& res, bool dlssOffAccumulation)
{
  std::vector<dx12::ShaderDefine> defines;
  // Terrain hit shaders must reconstruct displaced positions with the same
  // quantized-box convention the tessellation shaders were built with.
  defines.push_back({"TESS_QUANTIZED_BOX", kTerrainQuantizedBox ? "1" : "0"});
  // The G-buffer UAV format comes from the descriptor, so the define only
  // keys the DXIL cache entry to the accumulation mode, like the postprocess
  // pipelines (fog_ray_march.cpp / compositing.cpp) that share the images.
  if(dlssOffAccumulation)
    defines.push_back({"OUTPUT_IMAGE_RGBA32F", ""});
  // Adds the aux-visualization fields to HitPayload (payload.h).
  if(kind == eAuxBuffers)
    defines.push_back({"FOREST_AUX_SHADER", ""});

  // Cluster IDs and TriangleObjectPositions need Shader Model 6.10.
  const char* profile = res.context->features().shaderModel610 ? "lib_6_10" : "lib_6_9";
  // DXFOREST_RT_PROFILE overrides the library profile (diagnostic), e.g. lib_6_9.
  static const char* const profileOverride = std::getenv("DXFOREST_RT_PROFILE");
  if(profileOverride != nullptr && profileOverride[0] != '\0')
  {
    profile = profileOverride;
    LOGW("DXFOREST_RT_PROFILE set: ray-tracing libraries compile as %s\n", profile);
  }

  // The minimal kind compiles one closest-hit file exporting all three hit
  // entry points; the other kinds have one library per hit stage.
  const bool     sharedMinimalHit = kind == eMinimal;
  const uint32_t libraryCount     = sharedMinimalHit ? eClosestHit + 1 : eShaderGroupCount;

  std::array<dx12::ShaderBlob, eShaderGroupCount> blobs{};
  dx12::RayTracingPipelineCreateInfo              createInfo{};

  for(uint32_t i = 0; i < libraryCount; i++)
  {
    const StageIndices stage = StageIndices(i);

    // compileShader logs the compiler diagnostics.
    blobs[stage] = res.compileShader(getShaderFile(kind, stage), profile, nullptr, defines);
    if(!blobs[stage].valid())
    {
      return false;
    }

    dx12::RayTracingPipelineCreateInfo::Library library{};
    library.blob = &blobs[stage];
    library.exports.push_back(getExportName(stage));
    if(sharedMinimalHit && stage == eClosestHit)
    {
      library.exports.push_back(kClosestHitTerrainExport);
      library.exports.push_back(kClosestHitLightsExport);
    }
    createInfo.libraries.push_back(std::move(library));
  }

  // Triangle hit groups, in shader_hit_groups::Stage order: the hit-group
  // offset written into instance records is eClosestHit* - eClosestHit.
  createInfo.hitGroups.push_back({kHitGroupName, kClosestHitExport, L"", L""});
  createInfo.hitGroups.push_back({kHitGroupTerrainName, kClosestHitTerrainExport, L"", L""});
  createInfo.hitGroups.push_back({kHitGroupLightsName, kClosestHitLightsExport, L"", L""});

  createInfo.maxPipelineRayPayloadSize      = getPayloadBytes(kind);
  createInfo.maxPipelineRayHitAttributeSize = kAttributeBytes;
  createInfo.maxPipelineRayRecursionDepth   = kRtMaxRecursionDepth;
  // Forest plant geometry carries opacity micromaps and clusters where
  // the device supports them: dx12::createRayTracingPipeline adds the
  // ALLOW_OPACITY_MICROMAPS / ALLOW_CLUSTERED_GEOMETRY flags accordingly.

  // Global root signature only (push data in root parameter 0, heaps indexed
  // directly); bindings ride through the heap + push data populated by
  // Renderer::traceRays.
  dx12::ComPtr<ID3D12StateObject> replacement = dx12::createRayTracingPipeline(*res.context, createInfo, getKindName(kind));
  if(!replacement)
  {
    // State object creation failed (the runtime rejected it even though
    // every library compiled). Clear the "already-logged" flag so the next
    // render-loop early-out re-logs it for the user.
    if(res.shaderFailureIsFatal)
      res.exitOnFatalShaderFailure(std::string("Ray tracing state object ") + getKindName(kind) + " could not be created");
    invalidShaderNotified = false;
    return false;
  }

  // The new state object is valid; only now retire the previous one and its
  // SBT. Wait for in-flight frames to stop referencing them first — recompile
  // is a developer hot-reload, so a one-off device idle is acceptable. On
  // failure (above) the old pipeline + SBT are left intact and the renderer
  // keeps using the last good pipeline.
  res.context->waitIdle();

  pipelines[kind] = std::move(replacement);
  dumpRtStackSizes(kind, pipelines[kind].Get());

  // Rebuild the SBT: the records hold the new state object's identifiers.
  destroySbtBuffer(kind, res);
  const std::string sbtName = std::string(getKindName(kind)) + " SBT";
  if(FAILED(NVDX12_FAIL_REPORT(res.allocator->createBuffer(sbtBuffers[kind],
                                                           sbt[kind].calculateSBTBufferSize(pipelines[kind].Get()),
                                                           D3D12_RESOURCE_FLAG_NONE, dx12::MemoryUsage::eHostUpload)))
     || FAILED(NVDX12_FAIL_REPORT(sbt[kind].populateSBTBuffer(sbtBuffers[kind].gpuAddress, size_t(sbtBuffers[kind].bufferSize),
                                                              sbtBuffers[kind].mapping))))
  {
    // No SBT for the new state object: leave no pipeline behind for the
    // render loop to bind.
    destroySbtBuffer(kind, res);
    pipelines[kind].Reset();
    if(res.shaderFailureIsFatal)
      res.exitOnFatalShaderFailure("Shader binding table " + sbtName + " could not be built");
    invalidShaderNotified = false;
    return false;
  }
  dx12::setDebugName(sbtBuffers[kind].buffer.Get(), sbtName);
  res.memoryTracker.addResource("Shader binding tables", {MemoryTracker::eHostBuffer, sbtBuffers[kind].bufferSize});

  return true;
}


bool RayTracingPipeline::recompileAll(Resources& res, bool dlssOffAccumulation)
{
  nvutils::ScopedTimer st("Compiling raytracing pipelines");
  bool                 allOk = true;
  for(uint32_t i = 0; i < eKindCount; i++)
  {
    if(!recompile(Kind(i), res, dlssOffAccumulation))
    {
      allOk = false;
    }
  }
  // A clean rebuild clears the "shaders are broken" notice raised by an earlier failure.
  if(allOk)
    invalidShaderNotified = false;
  return allOk;
}


void RayTracingPipeline::destroySbtBuffer(Kind kind, Resources& res)
{
  if(!sbtBuffers[kind])
    return;
  res.memoryTracker.removeResource("Shader binding tables", sbtBuffers[kind].bufferSize);
  res.allocator->destroyBuffer(sbtBuffers[kind]);
  sbt[kind].resetBuffer();
}

void RayTracingPipeline::deinit(Resources& res)
{
  for(uint32_t i = 0; i < eKindCount; i++)
  {
    destroySbtBuffer(Kind(i), res);
    pipelines[i].Reset();
  }
}
