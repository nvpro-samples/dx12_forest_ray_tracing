/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// DLSS Ray Reconstruction (DLSS-RR / DLSS_D) integration via raw NGX on the
// D3D12 API (NVSDK_NGX_D3D12_*).
//
// This file owns NGX directly — see upscale_streamline.{hpp,cpp} for the
// separate Streamline (DLSS-G) path. Both can be live in the same process,
// in which case Streamline's interposer wraps the NGX entry points. The
// shutdown ordering between the two is load-bearing: release NGX features
// before slShutdown(), and treat NGX FAIL_NotInitialized in our own
// deinit() as soft success because SL has already torn NGX down for us.
//
// `NgxContext`            — per-app NGX init / parameter object.
// `DlssRayReconstruction` — the DLSS-RR feature, or DLSS Super Resolution when
//                           m_useRR is false (the `useRR` setting). The two share the same
//                           `cmdInit`/`cmdDenoise` plumbing; the bool flips
//                           which evaluate path runs and which input subset
//                           is required (RR needs normals/roughness/albedo;
//                           SR doesn't).
//
// NGX takes raw ID3D12Resource pointers: inputs are read as shader
// resources, the output is written as a UAV. The caller transitions the
// images (dx12::cmdImageBarrier) before cmdDenoise; NGX rebinds descriptor
// heaps and the root signature, so the caller re-binds the application
// heaps (DescriptorHeapManager::cmdBind) afterwards.

#include "dx12/dx12_common.hpp"
#include "dx12/dx12_resources.hpp"
#include "project_identity.hpp"

#include "nvsdk_ngx.h"
#include <nvsdk_ngx_defs.h>
#include <nvsdk_ngx_defs_dlssd.h>

#include <glm/glm.hpp>
#include <array>
#include <filesystem>
#include <vector>
#include <string>

class NgxContext
{
public:
  struct ApplicationInfo
  {
    std::string          engineVersion   = project_identity::kEngineVersion;
    std::string          projectId       = project_identity::kProjectId;
    std::filesystem::path applicationPath;
    NVSDK_NGX_EngineType engineType      = NVSDK_NGX_ENGINE_TYPE_CUSTOM;
  };

  struct InitInfo
  {
    ID3D12Device*           device       = nullptr;  // native device (not the Streamline proxy)
    NVSDK_NGX_Logging_Level loggingLevel = NVSDK_NGX_LOGGING_LEVEL_OFF;
    ApplicationInfo         appInfo      = {};
  };

  // NVSDK_NGX_D3D12_Init_with_ProjectID + NVSDK_NGX_D3D12_GetCapabilityParameters.
  [[nodiscard]] NVSDK_NGX_Result init(const InitInfo& info);

  // NVSDK_NGX_D3D12_DestroyParameters + NVSDK_NGX_D3D12_Shutdown1.
  NVSDK_NGX_Result deinit();

  const NVSDK_NGX_Parameter* getNgxParams() const { return m_ngxParams; }
  NVSDK_NGX_Parameter*       getNgxParams() { return m_ngxParams; }

private:
  InitInfo             m_initInfo  = {};
  NVSDK_NGX_Parameter* m_ngxParams = nullptr;
};


class DlssRayReconstruction
{
public:
  // NVSDK_NGX_D3D12_GetFeatureRequirements for DLSS-RR on `adapter`:
  // driver / OS minimums and whether the feature is supported.  D3D12
  // needs no device-creation input (no extensions or queues), so this is
  // informational and can run before or after device creation.
  static NVSDK_NGX_Result getFeatureRequirements(const NgxContext::ApplicationInfo& appInfo,
                                                 IDXGIAdapter*                      adapter,
                                                 NVSDK_NGX_FeatureRequirement&      requirements);

  enum ResourceType
  {
    eColorIn,
    eColorOut,
    eDiffuseAlbedo,
    eSpecularAlbedo,
    eSpecularMotionVector,
    eNormalRoughness,
    eRoughness,
    eMotionVector,
    eDepth,
    eResourceTypeCount
  };

  struct SupportedSizes
  {
    glm::uvec2 minSize{};
    glm::uvec2 maxSize{};
    glm::uvec2 optimalSize{};
  };

  static bool querySupport(const NgxContext& context);

  struct SupportedSizeInfo
  {
    glm::uvec2                  outputSize{};
    NVSDK_NGX_PerfQuality_Value perfQualityValue = NVSDK_NGX_PerfQuality_Value_MaxQuality;
  };

  NVSDK_NGX_Result querySupportedInputSizes(NgxContext& context, const SupportedSizeInfo& info, SupportedSizes* sizes);

  struct InitInfo
  {
    bool       packedNormalRoughness = true;
    bool       hardwareDepth         = true;
    glm::uvec2 inputSize{};
    glm::uvec2 outputSize{};
    // GPU node mask, change only if using a system with multiple GPUs
    uint32_t creationNodeMask   = 0x1;
    uint32_t visibilityNodeMask = 0x1;
  };

  // NGX_D3D12_CREATE_DLSSD_EXT (NGX_D3D12_CREATE_DLSS_EXT when !m_useRR)
  // recorded on `cmd`; the feature is usable once the list has executed.
  NVSDK_NGX_Result cmdInit(dx12::CommandList cmd, NgxContext& context, const InitInfo& info);

  NVSDK_NGX_Result deinit();
  // True when a feature exists that was created for the other depth type: NGX
  // reads InitInfo::hardwareDepth only at creation.
  bool featureDepthTypeDiffers(bool hardwareDepth) const
  {
    return (m_handleRR != nullptr || m_handleSR != nullptr) && m_initInfo.hardwareDepth != hardwareDepth;
  }


  struct Resource
  {
    ResourceType    type     = eColorIn;
    ID3D12Resource* resource = nullptr;  // the image's resource; its format is read from the resource desc
  };

  void setResource(const Resource& resource);
  // Registers `image.resource` for `type`.
  void setResource(ResourceType type, const dx12::Image& image) { setResource({type, image.image.Get()}); }

  struct DenoiseInfo
  {
    glm::vec2 jitter;
    glm::mat4 modelView;
    glm::mat4 projection;
    bool      reset = false;
  };

  // NGX_D3D12_EVALUATE_DLSSD_EXT (NGX_D3D12_EVALUATE_DLSS_EXT when !m_useRR)
  // over the registered resources.  Inputs must be in SHADER_RESOURCE
  // layout, eColorOut in UNORDERED_ACCESS; see the file comment for the
  // heap re-bind the caller owes afterwards.
  NVSDK_NGX_Result cmdDenoise(dx12::CommandList cmd, NgxContext& context, const DenoiseInfo& info);

  bool m_useRR = true;
  // Default RR preset used when the config/CLI does not override it. Preset F
  // is the RR2 default model in the bundled NGX SDK.
  NVSDK_NGX_RayReconstruction_Hint_Render_Preset m_preset = NVSDK_NGX_RayReconstruction_Hint_Render_Preset_F;

private:
  InitInfo                                        m_initInfo  = {};
  NVSDK_NGX_Handle*                               m_handleRR  = {};
  NVSDK_NGX_Handle*                               m_handleSR  = {};
  std::array<ID3D12Resource*, eResourceTypeCount> m_resources = {};  // non-owning
};
