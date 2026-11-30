# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

# Fetches the Direct3D 12 SDK the project compiles against:
# Microsoft.Direct3D.D3D12 (the preview Agility SDK, which carries the
# partitioned TLAS and cluster API, 1.722.0-preview and later) and
# Microsoft.Direct3D.DXC from NuGet (the .nupkg is a zip), extracted into
# ${CMAKE_BINARY_DIR}/_deps/AgilitySDK-<version> and DXC-<version>.
# Configuring stops when the Agility SDK headers lack that API; there is no
# fallback. Self-contained: this runs before nvpro_core2 (and its
# download_package) is set up, because nvpro_core2's configure needs the DXC
# location.
#
# Outputs (parent scope):
#   AGILITY_SDK_DIR          extracted Agility SDK package
#   DX12_SDK_INCLUDE_DIRS    include directories, SDK first
#   DX12_SDK_RUNTIME_DLLS    D3D12Core.dll, d3d12SDKLayers.dll
#   DX12_SDK_VERSION_MACRO   header macro main.cpp and the tests export as D3D12SDKVersion
#   DXC_RUNTIME_DLLS         dxcompiler.dll, dxil.dll
#   DXC_EXECUTABLE           dxc.exe for build-time validation
#   dx12_sdk_copy_runtime(target)  post-build copy of the DLLs next to the target

# Downloads a NuGet package and extracts it into ${CMAKE_BINARY_DIR}/_deps/
# <NAME>-<VERSION>, unless that folder already exists; sets OUT_DIR to it. The
# package is extracted into a temporary folder renamed on success, so an
# interrupted extraction is redone on the next configure.
function(_dx12_sdk_fetch_nupkg NAME VERSION URL OUT_DIR)
  set(_dir "${CMAKE_BINARY_DIR}/_deps/${NAME}-${VERSION}")
  if(NOT IS_DIRECTORY "${_dir}")
    set(_archive "${CMAKE_BINARY_DIR}/_deps/${NAME}-${VERSION}.nupkg")
    message(STATUS "Downloading ${URL}")
    file(DOWNLOAD "${URL}" "${_archive}" STATUS _status TLS_VERIFY ON)
    list(GET _status 0 _code)
    if(NOT _code EQUAL 0)
      list(GET _status 1 _message)
      file(REMOVE "${_archive}")
      message(FATAL_ERROR "Downloading ${URL} failed: ${_message}")
    endif()
    set(_tmp_dir "${_dir}.tmp")
    file(REMOVE_RECURSE "${_tmp_dir}")
    file(ARCHIVE_EXTRACT INPUT "${_archive}" DESTINATION "${_tmp_dir}")
    file(RENAME "${_tmp_dir}" "${_dir}")
    file(REMOVE "${_archive}")
  endif()
  set(${OUT_DIR} "${_dir}" PARENT_SCOPE)
endfunction()

string(TOLOWER "${DXFOREST_AGILITY_SDK_VERSION}" _agility_lower)
_dx12_sdk_fetch_nupkg(AgilitySDK ${DXFOREST_AGILITY_SDK_VERSION}
  "https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.d3d12/${_agility_lower}/microsoft.direct3d.d3d12.${_agility_lower}.nupkg"
  AGILITY_SDK_DIR)
string(TOLOWER "${DXFOREST_DXC_VERSION}" _dxc_lower)
_dx12_sdk_fetch_nupkg(DXC ${DXFOREST_DXC_VERSION}
  "https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.dxc/${_dxc_lower}/microsoft.direct3d.dxc.${_dxc_lower}.nupkg"
  DXC_DIR)
set(_agility_native "${AGILITY_SDK_DIR}/build/native")
set(_dxc_native "${DXC_DIR}/build/native")
if(NOT EXISTS "${_agility_native}/include/d3d12.h")
  message(FATAL_ERROR "Agility SDK download at ${AGILITY_SDK_DIR} has no build/native/include/d3d12.h")
endif()
set(DX12_SDK_INCLUDE_DIRS
  "${_agility_native}/include"
  "${_agility_native}/include/d3dx12"
  "${_dxc_native}/include")
set(DX12_SDK_RUNTIME_DLLS
  "${_agility_native}/bin/x64/D3D12Core.dll"
  "${_agility_native}/bin/x64/d3d12SDKLayers.dll")
set(DXC_RUNTIME_DLLS
  "${_dxc_native}/bin/x64/dxcompiler.dll"
  "${_dxc_native}/bin/x64/dxil.dll")
set(DXC_EXECUTABLE "${_dxc_native}/bin/x64/dxc.exe")
# The NuGet preview package exposes D3D12_PREVIEW_SDK_VERSION for the
# preview features (SM 6.10, experimental shader models); exporting it
# selects the preview D3D12Core.dll behavior.
set(DX12_SDK_VERSION_MACRO "D3D12_PREVIEW_SDK_VERSION")
file(STRINGS "${_agility_native}/include/d3d12.h" _ptlas_declared LIMIT_COUNT 1
  REGEX "D3D12_RAYTRACING_PIPELINE_FLAG_ALLOW_CLUSTERED_GEOMETRY")
if(NOT _ptlas_declared)
  message(FATAL_ERROR
    "Agility SDK ${DXFOREST_AGILITY_SDK_VERSION} does not declare the partitioned TLAS and cluster API "
    "(1.722.0-preview or later is required). Set DXFOREST_AGILITY_SDK_VERSION to such a version.")
endif()
message(STATUS "D3D12 SDK: Agility ${DXFOREST_AGILITY_SDK_VERSION} + DXC ${DXFOREST_DXC_VERSION}")

# Reject incomplete SDK extracts during configure, before compilation or copying.
foreach(_runtime_file ${DX12_SDK_RUNTIME_DLLS} ${DXC_RUNTIME_DLLS} "${DXC_EXECUTABLE}")
  if(NOT EXISTS "${_runtime_file}")
    message(FATAL_ERROR
      "Required Direct3D SDK file is missing: ${_runtime_file}. "
      "Re-extract the selected SDK or use a fresh build directory to download it again.")
  endif()
endforeach()

function(dx12_sdk_copy_runtime TARGET_NAME)
  add_custom_command(TARGET ${TARGET_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${TARGET_NAME}>/D3D12"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${DX12_SDK_RUNTIME_DLLS} "$<TARGET_FILE_DIR:${TARGET_NAME}>/D3D12"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${DXC_RUNTIME_DLLS} "$<TARGET_FILE_DIR:${TARGET_NAME}>"
    VERBATIM)
endfunction()
