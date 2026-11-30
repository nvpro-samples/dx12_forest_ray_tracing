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

#include "dx12_resources.hpp"

#include "dx12_context.hpp"

namespace dx12 {

bool ResourceAllocator::init(Context* context, DescriptorHeapManager* heap)
{
  if(context == nullptr || heap == nullptr)
  {
    return false;
  }
  m_context = context;
  return SUCCEEDED(NVDX12_FAIL_REPORT(nvdx12::ResourceAllocator::init({.pDevice = context->device()}, heap)));
}

void ResourceAllocator::deinit()
{
  nvdx12::ResourceAllocator::deinit();
  m_context = nullptr;
}

}  // namespace dx12
