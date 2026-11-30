# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# NGX_SDK_ROOT is set by the includer to the extracted DLSS SDK.
if(NOT EXISTS "${NGX_SDK_ROOT}/include")
  message(FATAL_ERROR "NGX_SDK_ROOT (${NGX_SDK_ROOT}) has no include/ directory")
endif()

set(NGX_USE_STATIC_MSVCRT OFF CACHE BOOL "Link the NGX static library built against the static VC runtime (/MT) instead of the dynamic one (/MD)")

add_library(ngx IMPORTED STATIC GLOBAL)

set_property(TARGET ngx APPEND PROPERTY IMPORTED_CONFIGURATIONS DEBUG)
set_property(TARGET ngx APPEND PROPERTY IMPORTED_CONFIGURATIONS RELEASE)
set_target_properties(ngx PROPERTIES
  MAP_IMPORTED_CONFIG_MINSIZEREL Release
  MAP_IMPORTED_CONFIG_RELWITHDEBINFO Release
)
if(NGX_USE_STATIC_MSVCRT)
  set_target_properties(ngx PROPERTIES IMPORTED_LOCATION_DEBUG ${NGX_SDK_ROOT}/lib/Windows_x86_64/x64/nvsdk_ngx_s_dbg.lib)
  set_target_properties(ngx PROPERTIES IMPORTED_LOCATION_RELEASE ${NGX_SDK_ROOT}/lib/Windows_x86_64/x64/nvsdk_ngx_s.lib)
else()
  set_target_properties(ngx PROPERTIES IMPORTED_LOCATION_DEBUG ${NGX_SDK_ROOT}/lib/Windows_x86_64/x64/nvsdk_ngx_d_dbg.lib)
  set_target_properties(ngx PROPERTIES IMPORTED_LOCATION_RELEASE ${NGX_SDK_ROOT}/lib/Windows_x86_64/x64/nvsdk_ngx_d.lib)
endif()

target_include_directories(ngx INTERFACE "${NGX_SDK_ROOT}/include")

# The runtime DLLs (nvngx_*.dll) are copied and installed by CMakeLists.txt.
