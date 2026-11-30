# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

cmake_minimum_required(VERSION 3.22...3.31)
project(dx12_forest_ray_tracing VERSION 2.0 LANGUAGES C CXX)

# The application uses C++20 (designated initializers, std::span); nvpro_core2
# requires the same standard.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT WIN32)
  message(FATAL_ERROR "dx12_forest_ray_tracing is a Direct3D 12 application and builds on Windows only.")
endif()

if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "The forest sample requires a 64-bit toolchain. Select an x64 compiler or generator platform.")
endif()

# Fail before downloading SDKs when a source archive lacks required submodules.
foreach(_required_file
    external/LASzip/CMakeLists.txt
    external/tinyxml2/tinyxml2.cpp
    external/cereal/include/cereal/cereal.hpp
    external/eigen/Eigen/Core)
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_required_file}")
    message(FATAL_ERROR
      "Missing ${_required_file}. From the repository root, run "
      "`git submodule update --init --recursive`, then configure again.")
  endif()
endforeach()

option(USE_STREAMLINE_FG "Enable NVIDIA Streamline DLSS Frame Generation integration" ON)
option(DXFOREST_ENABLE_AUDIO "Build the audio subsystem (miniaudio playback, procedural drives)" ON)
option(DXFOREST_BUILD_BACKEND_TEST "Build the dx12 test executables found under tests/" ON)
option(DXFOREST_BUILD_APP "Build the application executable (OFF builds only dx12_backend and the tests)" ON)
set(STREAMLINE_SDK_ROOT "" CACHE PATH "Path to NVIDIA Streamline SDK root")

# Agility SDK and DirectX Shader Compiler, fetched from NuGet (also provides
# d3dx12.h and the dxc runtime). The preview Agility SDK carries the
# partitioned TLAS and cluster API the renderer compiles against
# (1.722.0-preview and later; configuring stops with an older version).
set(DXFOREST_AGILITY_SDK_VERSION "1.722.0-preview" CACHE STRING "Microsoft.Direct3D.D3D12 NuGet version")
set(DXFOREST_DXC_VERSION "1.10.2605.37-preview" CACHE STRING "Microsoft.Direct3D.DXC NuGet version")

# Add the cmake folder to the module path
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# nvpro_core2 provides the API-agnostic utilities (nvutils, nvgui, nvapp), the
# D3D12 helpers (nvdx12, nvdx12app), Slang (nvslang; nvpro_core2's tone mapper
# and sky hosts below are Slang sources) and the vendored third-party libraries
# (imgui, glm, glfw, fmt, stb, zstd, tinygltf, ...). Only those targets are
# enabled; the Vulkan libraries are not built. nvpro_core2's own configure
# step still requires the Vulkan SDK headers to be installed.
set(NVPRO2_ENABLE_DEFAULT OFF)
set(NVPRO2_ENABLE_nvutils TRUE)
set(NVPRO2_ENABLE_nvgui TRUE)
set(NVPRO2_ENABLE_nvapp TRUE)
set(NVPRO2_ENABLE_nvdx12 TRUE)
set(NVPRO2_ENABLE_nvdx12app TRUE)
set(NVDX12_EXPORT_AGILITY_SDK OFF CACHE BOOL "The application exports the Agility SDK symbols" FORCE)
set(NVPRO2_ENABLE_nvslang TRUE)
set(NVPRO2_ENABLE_nvimageformats TRUE)
# nvpro_core2's tone mapper and sky as Direct3D 12 hosts, for the conformance
# test's shaders_host suite (the application uses its own shaders/nvpro/
# dh_tonemap.h and dh_sky.h); their DXIL comes from slangc with the
# dxcompiler.dll of the DXC package below.
include(DirectX12Sdk)   # cmake/DirectX12Sdk.cmake: sets DX12_SDK_INCLUDE_DIRS, DX12_SDK_RUNTIME_DLLS, DXC_* paths
set(NVPRO2_ENABLE_nvshaders_host TRUE)
set(NVPRO2_NVSHADERS_HOST_DX12 TRUE)
get_filename_component(NVPRO2_DXC_DIR "${DXC_EXECUTABLE}" DIRECTORY)
# nvdx12 compiles against the same SDK as the application (its find module
# accepts the flat preview layout); the application exports D3D12SDKVersion
# and D3D12SDKPath itself.
set(DX12AgilitySdk_ROOT "${AGILITY_SDK_DIR}/build/native" CACHE PATH "Agility SDK used by nvdx12" FORCE)
list(GET DX12_SDK_INCLUDE_DIRS 0 _d3d12_include)
file(STRINGS "${_d3d12_include}/d3d12.h" _sdk_version_line REGEX "define[ 	]+${DX12_SDK_VERSION_MACRO}[ 	]")
string(REGEX MATCH "${DX12_SDK_VERSION_MACRO}[^0-9]*([0-9]+)" _ "${_sdk_version_line}")
if(NOT CMAKE_MATCH_1)
  message(FATAL_ERROR
    "${_d3d12_include}/d3d12.h does not define ${DX12_SDK_VERSION_MACRO}. "
    "Restore the default DXFOREST_AGILITY_SDK_VERSION in a fresh build directory.")
endif()
set(DX12AgilitySdk_SDK_VERSION "${CMAKE_MATCH_1}" CACHE STRING "D3D12SDKVersion of the SDK nvdx12 compiles against" FORCE)
find_package(NvproCore2 REQUIRED)
# The nvpro_core2 checkout cmake/FindNvproCore2.cmake found (the submodule by
# default); it must provide nvdx12.
set(NVPRO_CORE2_DIR "${NvproCore2_ROOT}/nvpro_core2")
if(NOT EXISTS "${NVPRO_CORE2_DIR}/nvdx12/shaders/bindless.h")
  message(FATAL_ERROR "${NVPRO_CORE2_DIR} has no nvdx12; run `git submodule update --init nvpro_core2`.")
endif()

#------------------------------------------------------------------------------------------------------------------------------
# The target (and executable) is named after the checkout folder.
get_filename_component(PROJECT_NAME ${CMAKE_CURRENT_SOURCE_DIR} NAME)

#------------------------------------------------------------------------------
# Application sources, grouped per module so Visual Studio's Solution Explorer
# reflects the on-disk folder layout under src/. Each module keeps its own
# explicit list in src/<module>/sources.cmake (no file(GLOB)), so that adding
# or moving a file is a deliberate edit and CMake regenerates reliably.
#
# Folder/group mapping:
#   src/dx12/                  -> "dx12"       (D3D12 backend: namespaces dx12 and dxapp)
#   src/                       -> "app"        (entry point, config, UI, app state)
#   src/forest/                -> "forest"     (incl. plant_lod/ as a subgroup)
#   src/terrain/               -> "terrain"
#   src/scene/                 -> "scene"      (materials, lights, wind, aircraft, scattered objects)
#   src/postprocess/           -> "postprocess"
#   src/renderer/              -> "renderer"
#   src/input/                 -> "input"
#   src/audio/                 -> "audio"
#   src/auxiliary/             -> "auxiliary"  (capture / upscale / video capture)
# 'auxiliary' is spelled out instead of 'aux' because AUX is a reserved
# DOS device name on Windows, which makes git refuse to track the path.
#------------------------------------------------------------------------------
include(src/dx12/sources.cmake)
include(src/sources.cmake)
include(src/forest/sources.cmake)
include(src/terrain/sources.cmake)
include(src/scene/sources.cmake)
include(src/postprocess/sources.cmake)
include(src/renderer/sources.cmake)
include(src/input/sources.cmake)
include(src/audio/sources.cmake)
include(src/auxiliary/sources.cmake)

set(EXE_SOURCES
  ${APP_SOURCES}
  ${FOREST_SOURCES}
  ${FOREST_PLANT_LOD_SOURCES}
  ${TERRAIN_SOURCES}
  ${SCENE_SOURCES}
  ${POSTPROCESS_SOURCES}
  ${RENDERER_SOURCES}
  ${INPUT_SOURCES}
  ${AUDIO_SOURCES}
  ${AUXILIARY_SOURCES}
)

# Vendored third-party translation units compiled into the exe target
file(GLOB TINYXML2_SOURCES    "${CMAKE_CURRENT_SOURCE_DIR}/external/tinyxml2/tinyxml2.cpp")
set(TINYEXR_SOURCES           "${NVPRO_CORE2_DIR}/third_party/basis_universal/encoder/3rdparty/tinyexr.cpp")

# Solution Explorer grouping (one group per top-level src/ folder).
source_group("dx12"                 FILES ${DX12_SOURCES})
source_group("app"                  FILES ${APP_SOURCES})
source_group("forest"               FILES ${FOREST_SOURCES})
source_group("forest/plant_lod"     FILES ${FOREST_PLANT_LOD_SOURCES})
source_group("terrain"              FILES ${TERRAIN_SOURCES})
source_group("scene"                FILES ${SCENE_SOURCES})
source_group("postprocess"          FILES ${POSTPROCESS_SOURCES})
source_group("renderer"             FILES ${RENDERER_SOURCES})
source_group("input"                FILES ${INPUT_SOURCES})
source_group("audio"                FILES ${AUDIO_SOURCES})
source_group("auxiliary"            FILES ${AUXILIARY_SOURCES})
source_group("external/tinyXML2"      FILES ${TINYXML2_SOURCES})
source_group("external/tinyEXR"       FILES ${TINYEXR_SOURCES})

#------------------------------------------------------------------------------------------------------------------------------
# Add LASzip as a subdirectory
set(LASZIP_BUILD_STATIC ON CACHE INTERNAL "Build LASzip as static library")

# Save current warning flags
if(MSVC)
    set(SAVED_CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /W0")
else()
    set(SAVED_CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -w")
endif()

# LASzip requests cmake_minimum_required(VERSION 2.8.11), which CMake 4.x
# rejects; substitute a supported range while its subdirectory is processed.
# Defined once: redefining it would make _cmake_minimum_required recurse.
function(cmake_minimum_required)
    if(_DXFOREST_LASZIP_POLICY_RANGE)
        _cmake_minimum_required(VERSION 3.5...3.31)
    else()
        _cmake_minimum_required(${ARGV})
    endif()
endfunction()

# Suppress CMake warnings for LASzip; the user's settings are restored below.
set(_SAVED_CMAKE_WARN_DEPRECATED "$CACHE{CMAKE_WARN_DEPRECATED}")
set(_SAVED_CMAKE_SUPPRESS_DEVELOPER_WARNINGS "$CACHE{CMAKE_SUPPRESS_DEVELOPER_WARNINGS}")
set(CMAKE_WARN_DEPRECATED OFF CACHE BOOL "" FORCE)
set(CMAKE_SUPPRESS_DEVELOPER_WARNINGS ON CACHE BOOL "" FORCE)

# Set policies to avoid warnings
cmake_policy(PUSH)
cmake_policy(SET CMP0048 NEW)  # project() command manages VERSION variables
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)  # Set download timestamp
endif()

set(_DXFOREST_LASZIP_POLICY_RANGE ON)
add_subdirectory(external/LASzip EXCLUDE_FROM_ALL)
unset(_DXFOREST_LASZIP_POLICY_RANGE)

# Restore policies
cmake_policy(POP)

# Restore warning settings
foreach(_var CMAKE_WARN_DEPRECATED CMAKE_SUPPRESS_DEVELOPER_WARNINGS)
    if(_SAVED_${_var} STREQUAL "")
        unset(${_var} CACHE)
    else()
        set(${_var} "${_SAVED_${_var}}" CACHE BOOL "" FORCE)
    endif()
endforeach()
set(CMAKE_CXX_FLAGS "${SAVED_CMAKE_CXX_FLAGS}")

# Third-party code: silence its warnings and keep its per-configuration
# outputs apart.
if(TARGET laszip3)
    if(MSVC)
        target_compile_options(laszip3 PRIVATE /W0)
    else()
        target_compile_options(laszip3 PRIVATE -w)
    endif()

    if(WIN32)
        set_target_properties(laszip3 PROPERTIES
            ARCHIVE_OUTPUT_DIRECTORY_DEBUG "${CMAKE_BINARY_DIR}/external/LASzip/lib/Debug"
            ARCHIVE_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/external/LASzip/lib/Release"
            ARCHIVE_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_BINARY_DIR}/external/LASzip/lib/RelWithDebInfo"
            ARCHIVE_OUTPUT_DIRECTORY_MINSIZEREL "${CMAKE_BINARY_DIR}/external/LASzip/lib/MinSizeRel"
            LIBRARY_OUTPUT_DIRECTORY_DEBUG "${CMAKE_BINARY_DIR}/external/LASzip/bin/Debug"
            LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/external/LASzip/bin/Release"
            LIBRARY_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_BINARY_DIR}/external/LASzip/bin/RelWithDebInfo"
            LIBRARY_OUTPUT_DIRECTORY_MINSIZEREL "${CMAKE_BINARY_DIR}/external/LASzip/bin/MinSizeRel"
            RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_BINARY_DIR}/external/LASzip/bin/Debug"
            RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/external/LASzip/bin/Release"
            RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_BINARY_DIR}/external/LASzip/bin/RelWithDebInfo"
            RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${CMAKE_BINARY_DIR}/external/LASzip/bin/MinSizeRel"
        )
    endif()
endif()

#------------------------------------------------------------------------------------------------------------------------------
# ommlod library (CPU OMM/skeleton, header-only DX12 bake adapter, meshoptimizer). enable_testing() here lets `ctest`
# from the build root find its unit test.
enable_testing()
option(OMMLOD_BUILD_TESTS "Build the ommlod unit tests" ON)
add_subdirectory(libs/ommlod)

# Packaging checks need Python, but building the application does not.
find_package(Python3 3.10 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_package.py")
  add_test(NAME package_test
    COMMAND "${Python3_EXECUTABLE}" -B -m unittest discover
            -s "${CMAKE_CURRENT_SOURCE_DIR}/tests" -p test_package.py -v)
  set_tests_properties(package_test PROPERTIES LABELS cpu TIMEOUT 60)
endif()

# Screenshot encoding and file replacement use no GPU or scene content.
if(DXFOREST_BUILD_BACKEND_TEST AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/capture_image_test.cpp")
  add_executable(capture_image_test tests/capture_image_test.cpp src/auxiliary/capture_image.cpp)
  target_link_libraries(capture_image_test PRIVATE nvpro2::nvutils)
  target_include_directories(capture_image_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${NVPRO_CORE2_DIR}/third_party
    ${NVPRO_CORE2_DIR}/third_party/zstd/lib)
  set_target_properties(capture_image_test PROPERTIES FOLDER "tests")
  add_test(NAME capture_image_test COMMAND capture_image_test)
  set_tests_properties(capture_image_test PROPERTIES LABELS cpu TIMEOUT 30)
endif()

# The audio system on a miniaudio engine without a device: scenarios rendered
# offline and measured (clipping, fades, envelopes, hand-overs).
if(DXFOREST_BUILD_BACKEND_TEST AND DXFOREST_ENABLE_AUDIO AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/audio_offline_test.cpp")
  add_executable(audio_offline_test tests/audio_offline_test.cpp
    src/audio/audio_system.cpp src/audio/audio_ion_drive.cpp src/audio/audio_miniaudio_impl.cpp)
  target_link_libraries(audio_offline_test PRIVATE nvpro2::nvutils)
  target_include_directories(audio_offline_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/src/audio)
  target_include_directories(audio_offline_test SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/external/miniaudio)
  target_compile_definitions(audio_offline_test PRIVATE DXFOREST_ENABLE_AUDIO=1)
  set_target_properties(audio_offline_test PROPERTIES FOLDER "tests")
  add_test(NAME audio_offline_test COMMAND audio_offline_test)
  set_tests_properties(audio_offline_test PROPERTIES LABELS cpu TIMEOUT 120)
endif()

#------------------------------------------------------------------------------------------------------------------------------
# D3D12 backend library: the dx12 / dxapp names for the nvdx12 helpers, the
# composed dx12::Context and the partitioned TLAS / cluster wrappers. A static library so the smoke
# tests link it without the application.
add_library(dx12_backend STATIC ${DX12_SOURCES})
target_include_directories(dx12_backend
  PUBLIC
    ${DX12_SDK_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/src/dx12
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders
    ${NVPRO_CORE2_DIR}/third_party/imgui
    ${NVPRO_CORE2_DIR}/third_party/imgui/backends
)
target_link_libraries(dx12_backend
  PUBLIC
    nvpro2::nvutils
    nvpro2::nvgui
    nvpro2::nvapp
    nvpro2::nvdx12
    nvpro2::nvdx12app
    imgui
    glfw
    d3d12 dxgi dxguid
)
target_compile_definitions(dx12_backend PUBLIC
  DXFOREST_D3D12_SDK_VERSION=${DX12_SDK_VERSION_MACRO}
  NOMINMAX WIN32_LEAN_AND_MEAN
)
if(MSVC)
  target_compile_definitions(dx12_backend PUBLIC _CRT_SECURE_NO_WARNINGS)
  target_compile_options(dx12_backend PRIVATE /bigobj)
endif()
set_target_properties(dx12_backend PROPERTIES FOLDER "libs")

#------------------------------------------------------------------------------------------------------------------------------
# Test executables, built when tests/ is present. They run without scene
# content and get the Agility SDK and dxc runtimes copied next to them like
# the application.
#
# Backend: device bring-up, buffers, images, built-in kernels, runtime-compiled
# compute and graphics pipelines, cluster builds and a BLAS / TLAS /
# DispatchRays round trip.
if(DXFOREST_BUILD_BACKEND_TEST AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/dx12_backend_test.cpp")
  add_executable(dx12_backend_test tests/dx12_backend_test.cpp tests/dx12_backend_test_ports.hpp
                 tests/dx12_backend_test_accel_builder.cpp tests/dx12_backend_test_allocators.cpp
                 tests/dx12_backend_test_uploaders.cpp)
  target_link_libraries(dx12_backend_test PRIVATE dx12_backend)
  # shaders/ and cereal for the shared struct headers whose sizes the test pins.
  target_include_directories(dx12_backend_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/shaders
                                                       ${CMAKE_CURRENT_SOURCE_DIR}/external/cereal/include)
  target_compile_definitions(dx12_backend_test PRIVATE
    DXFOREST_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
    DXFOREST_TEST_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders"
    DXFOREST_NVPRO_CORE2_DIR="${NVPRO_CORE2_DIR}")
  set_target_properties(dx12_backend_test PROPERTIES FOLDER "tests")
  dx12_sdk_copy_runtime(dx12_backend_test)

  # dxapp::Application: headless frames, then a window with ImGui, a preview
  # image and a screenshot. ctest runs the headless pass; run dx12_app_test
  # without arguments for the windowed pass and the screenshot.
  add_executable(dx12_app_test tests/dx12_app_test.cpp src/fatal_error_log.cpp src/fatal_error_log.hpp)
  target_link_libraries(dx12_app_test PRIVATE dx12_backend dbghelp)
  target_include_directories(dx12_app_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  set_target_properties(dx12_app_test PROPERTIES FOLDER "tests")
  dx12_sdk_copy_runtime(dx12_app_test)
  add_test(NAME dx12_backend_test COMMAND dx12_backend_test)
  add_test(NAME dx12_app_test COMMAND dx12_app_test --headless)
  set_tests_properties(dx12_backend_test dx12_app_test PROPERTIES
    LABELS gpu RESOURCE_LOCK forest_gpu TIMEOUT 180)

  # Conformance and stress tests of the nvdx12 helpers ported from nvvk:
  # dx12_conformance_test [--warp] [--stress] [--iterations N] [--seed S] [--filter name].
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/conformance")
    file(GLOB DXFOREST_CONFORMANCE_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/conformance/*.cpp
         ${CMAKE_CURRENT_SOURCE_DIR}/tests/conformance/*.hpp)
    add_executable(dx12_conformance_test ${DXFOREST_CONFORMANCE_SOURCES})
    target_link_libraries(dx12_conformance_test PRIVATE dx12_backend nvpro2::nvshaders_host)
    target_include_directories(dx12_conformance_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(dx12_conformance_test PRIVATE
      DXFOREST_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
      DXFOREST_NVPRO_CORE2_DIR="${NVPRO_CORE2_DIR}")
    set_target_properties(dx12_conformance_test PROPERTIES FOLDER "tests")
    dx12_sdk_copy_runtime(dx12_conformance_test)
    add_test(NAME dx12_conformance_test COMMAND dx12_conformance_test)
    set_tests_properties(dx12_conformance_test PROPERTIES
      LABELS gpu RESOURCE_LOCK forest_gpu TIMEOUT 300)
  endif()
endif()

#------------------------------------------------------------------------------------------------------------------------------
# Every HLSL file, including the test shaders and the ommlod bake kernel,
# compiles with dxc as part of the build, so a broken shader or shared header
# fails the build instead of the run (the runtime compiles the shaders itself
# and does not consume these outputs).
set(_SHADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
file(GLOB_RECURSE SHADER_HLSL_FILES CONFIGURE_DEPENDS "${_SHADERS_DIR}/*.hlsl")
file(GLOB_RECURSE SHADER_H_FILES    CONFIGURE_DEPENDS "${_SHADERS_DIR}/*.h")

option(DXFOREST_VALIDATE_SHADERS "Compile every HLSL shader with dxc at build time (validation only)" ON)
if(DXFOREST_VALIDATE_SHADERS)
  include(ValidateHlsl)  # cmake/ValidateHlsl.cmake: adds the validate_shaders target
  file(GLOB TEST_SHADER_HLSL_FILES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/*.hlsl")
  file(GLOB VALIDATE_SHADER_HEADERS CONFIGURE_DEPENDS
       "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/*.h"
       "${CMAKE_CURRENT_SOURCE_DIR}/libs/ommlod/shaders/*.hlsli"
       "${CMAKE_CURRENT_SOURCE_DIR}/libs/ommlod/include/*.h"
       "${NVPRO_CORE2_DIR}/nvdx12/shaders/*.h")
  validate_hlsl_shaders("${_SHADERS_DIR};${NVPRO_CORE2_DIR};${CMAKE_CURRENT_SOURCE_DIR}/libs/ommlod/shaders;${CMAKE_CURRENT_SOURCE_DIR}/libs/ommlod/include"
                        "${SHADER_HLSL_FILES};${TEST_SHADER_HLSL_FILES};${CMAKE_CURRENT_SOURCE_DIR}/libs/ommlod/shaders/ommlod_omm_bake.hlsl"
                        "${SHADER_H_FILES};${VALIDATE_SHADER_HEADERS}")
endif()

if(NOT DXFOREST_BUILD_APP)
  message(STATUS "DXFOREST_BUILD_APP=OFF: only dx12_backend and the tests are built")
  return()
endif()

#------------------------------------------------------------------------------------------------------------------------------

# Add the executable
add_executable(${PROJECT_NAME} ${EXE_SOURCES} ${TINYXML2_SOURCES} ${TINYEXR_SOURCES})

# Link libraries and include directories
target_link_libraries(${PROJECT_NAME} PRIVATE
  dx12_backend
  dbghelp # fatal_error_log.cpp: symbolized crash stacks
  nvpro2::nvutils
  nvpro2::nvgui
  nvpro2::nvslang
  nvpro2::nvimageformats
  implot # Profiler window charts (nvapp::ElementProfiler)
  ommlod::ommlod
  stb      # stb_image / stb_image_write / stb_dxt (header-only)
  laszip3 # Link LASzip
  libzstd_static # Compressed forest/terrain asset caches (see cache_stream.hpp)
)

# zstd ships its headers next to the sources rather than in an interface target.
target_include_directories(${PROJECT_NAME} PRIVATE ${NVPRO_CORE2_DIR}/third_party/zstd/lib)

target_link_libraries(${PROJECT_NAME} PRIVATE mfplat mfreadwrite mfuuid mf)

#------------------------------------------------------------------------------
# Embed the splash JPG and the application icon (media/icon.ico) directly
# into the .exe via a Win32 resource script: rc.exe produces standard RCDATA /
# ICON entries without a large C++ array literal. The .rc is configured from
# a template so the absolute paths to the media files are baked in.
#------------------------------------------------------------------------------
set(_GENERATED_RC "${CMAKE_BINARY_DIR}/_autogen/app_resources.rc")
configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/src/app_resources.rc.in"
  "${_GENERATED_RC}"
  @ONLY
)
target_sources(${PROJECT_NAME} PRIVATE "${_GENERATED_RC}")
set_source_files_properties("${_GENERATED_RC}" PROPERTIES
  OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/media/splash.jpg;${CMAKE_CURRENT_SOURCE_DIR}/media/icon.ico"
)
source_group("app" FILES "${_GENERATED_RC}"
                         "${CMAKE_CURRENT_SOURCE_DIR}/src/app_resources.rc.in")
target_sources(${PROJECT_NAME} PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/app_resources.rc.in"
)
set_source_files_properties(
  "${CMAKE_CURRENT_SOURCE_DIR}/src/app_resources.rc.in"
  PROPERTIES HEADER_FILE_ONLY TRUE
)

# TARGET_NAME (the window title) and TARGET_EXE_TO_SOURCE_DIRECTORY, from
# nvpro_core2's Utilities.cmake.
add_project_definitions(${PROJECT_NAME})
# The nvpro_core2 checkout the build used; Renderer::initShaderCompiler resolves
# <nvdx12/shaders/bindless.h> against it.
target_compile_definitions(${PROJECT_NAME} PRIVATE DXFOREST_NVPRO_CORE2_DIR="${NVPRO_CORE2_DIR}")

if(MSVC)
    target_compile_definitions(${PROJECT_NAME} PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

# Include directories. Every src/ subfolder is on the include path, so sources
# include project headers by bare name (e.g. `#include "scene.hpp"`).
target_include_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_BINARY_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/dx12
    ${CMAKE_CURRENT_SOURCE_DIR}/src/forest
    ${CMAKE_CURRENT_SOURCE_DIR}/src/forest/plant_lod
    ${CMAKE_CURRENT_SOURCE_DIR}/src/terrain
    ${CMAKE_CURRENT_SOURCE_DIR}/src/scene
    ${CMAKE_CURRENT_SOURCE_DIR}/src/postprocess
    ${CMAKE_CURRENT_SOURCE_DIR}/src/renderer
    ${CMAKE_CURRENT_SOURCE_DIR}/src/input
    ${CMAKE_CURRENT_SOURCE_DIR}/src/audio
    ${CMAKE_CURRENT_SOURCE_DIR}/src/auxiliary
    ${CMAKE_CURRENT_SOURCE_DIR}/external/tinyxml2
    ${CMAKE_CURRENT_SOURCE_DIR}/external/cereal/include
    ${CMAKE_CURRENT_SOURCE_DIR}/external/eigen
    ${NVPRO_CORE2_DIR}/third_party/basis_universal/encoder/3rdparty
    ${CMAKE_CURRENT_SOURCE_DIR}/external/LASzip/include
)

if(DXFOREST_ENABLE_AUDIO)
  # miniaudio is a submodule (see .gitmodules); SYSTEM so its own warnings never
  # trip DXFOREST_STRICT_WARNINGS.
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/external/miniaudio/miniaudio.h")
    message(FATAL_ERROR
      "external/miniaudio is empty -- run `git submodule update --init external/miniaudio`, "
      "or configure with -DDXFOREST_ENABLE_AUDIO=OFF to build without audio.")
  endif()
  target_include_directories(${PROJECT_NAME} SYSTEM PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/external/miniaudio
  )
  target_compile_definitions(${PROJECT_NAME} PRIVATE DXFOREST_ENABLE_AUDIO=1)
  message(STATUS "Audio: enabled")
else()
  target_compile_definitions(${PROJECT_NAME} PRIVATE DXFOREST_ENABLE_AUDIO=0)
  message(STATUS "Audio: disabled (DXFOREST_ENABLE_AUDIO=OFF) -- audio call sites compiled out")
endif()

# Shadowing warnings are always on, independently of DXFOREST_STRICT_WARNINGS:
# an inner declaration hiding an outer one is a real bug class that is cheap to
# catch at build time.
if(MSVC)
    target_compile_options(${PROJECT_NAME} PRIVATE
        /w14456  # declaration of 'identifier' hides previous local declaration
        /w14457  # declaration of 'identifier' hides function parameter
        /w14458  # declaration of 'identifier' hides class member
        /w14459  # declaration of 'identifier' hides global declaration
        /bigobj
    )
else()
    target_compile_options(${PROJECT_NAME} PRIVATE -Wshadow)
endif()

# Full-strict warning level on the exe target only (submodules are left alone).
# Off by default because nvpro_core2 headers warn under /W4.
option(DXFOREST_STRICT_WARNINGS "Enable /W4 /permissive- on the exe target" OFF)
if(DXFOREST_STRICT_WARNINGS)
    if(MSVC)
        target_compile_options(${PROJECT_NAME} PRIVATE /W4 /permissive-
            # High-noise warnings that would bury real issues.
            /wd4100  # unreferenced formal parameter
            /wd4189  # local variable initialized but not referenced
            /wd4201  # nameless struct/union (used by GLM and the shader interop structs)
            /wd4324  # structure padded due to alignment (natural for the shader interop structs)
        )
    else()
        target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra
            -Wno-unused-parameter -Wno-unused-variable)
    endif()
endif()

#------------------------------------------------------------------------------------------------------------------------------
# Streamline (DLSS Frame Generation, Reflex, PCL) -- the D3D12 integration.
if(USE_STREAMLINE_FG)
  # Auto-download the Streamline SDK from GitHub if STREAMLINE_SDK_ROOT is not set or invalid.
  # Set STREAMLINE_SDK_ROOT to a local path to use a specific SDK version instead.
  set(STREAMLINE_SDK_VERSION "2.14.1" CACHE STRING "Streamline SDK version to auto-download from GitHub")
  if(NOT STREAMLINE_SDK_ROOT OR NOT EXISTS "${STREAMLINE_SDK_ROOT}/include/sl.h")
    message(STATUS "STREAMLINE_SDK_ROOT not set or invalid, downloading Streamline SDK v${STREAMLINE_SDK_VERSION}...")
    download_package(
      NAME Streamline
      URLS
        https://github.com/NVIDIA-RTX/Streamline/releases/download/v${STREAMLINE_SDK_VERSION}/streamline-sdk-v${STREAMLINE_SDK_VERSION}.zip
        https://github.com/NVIDIA-RTX/Streamline/archive/refs/tags/v${STREAMLINE_SDK_VERSION}.zip
      VERSION ${STREAMLINE_SDK_VERSION}
      LOCATION STREAMLINE_SOURCE_DIR
    )
    # Auto-detect SDK root: the release asset and source archive have different folder names.
    file(GLOB _SL_CANDIDATES "${STREAMLINE_SOURCE_DIR}/*/include/sl.h")
    if(_SL_CANDIDATES)
      list(GET _SL_CANDIDATES 0 _SL_HEADER)
      get_filename_component(_SL_HEADER "${_SL_HEADER}" DIRECTORY)
      get_filename_component(STREAMLINE_SDK_ROOT "${_SL_HEADER}" DIRECTORY)
    elseif(EXISTS "${STREAMLINE_SOURCE_DIR}/include/sl.h")
      set(STREAMLINE_SDK_ROOT "${STREAMLINE_SOURCE_DIR}")
    else()
      message(WARNING "Could not locate sl.h in downloaded Streamline SDK at ${STREAMLINE_SOURCE_DIR}")
    endif()
  endif()

  # If bin/x64/ is missing, the download was a source-only archive.
  # Run setup.bat + build.bat + package.bat to produce the pre-built binaries.
  if(STREAMLINE_SDK_ROOT AND NOT EXISTS "${STREAMLINE_SDK_ROOT}/bin/x64/sl.interposer.dll")
    if(EXISTS "${STREAMLINE_SDK_ROOT}/setup.bat")
      message(STATUS "Streamline SDK bin/x64/ not found -- running setup.bat + build.bat + package.bat ...")
      execute_process(
        COMMAND cmd /c setup.bat vs2022
        WORKING_DIRECTORY "${STREAMLINE_SDK_ROOT}"
        RESULT_VARIABLE _SL_SETUP_RESULT
      )
      if(_SL_SETUP_RESULT EQUAL 0 AND EXISTS "${STREAMLINE_SDK_ROOT}/build.bat")
        execute_process(
          COMMAND cmd /c build.bat -develop
          WORKING_DIRECTORY "${STREAMLINE_SDK_ROOT}"
          RESULT_VARIABLE _SL_BUILD_RESULT
        )
        if(_SL_BUILD_RESULT EQUAL 0 AND EXISTS "${STREAMLINE_SDK_ROOT}/package.bat")
          execute_process(
            COMMAND cmd /c package.bat -develop -dir "${STREAMLINE_SDK_ROOT}/_sdk"
            WORKING_DIRECTORY "${STREAMLINE_SDK_ROOT}"
            RESULT_VARIABLE _SL_PACKAGE_RESULT
          )
          if(_SL_PACKAGE_RESULT EQUAL 0 AND EXISTS "${STREAMLINE_SDK_ROOT}/_sdk/include/sl.h")
            set(STREAMLINE_SDK_ROOT "${STREAMLINE_SDK_ROOT}/_sdk")
            message(STATUS "Streamline SDK built and packaged to: ${STREAMLINE_SDK_ROOT}")
          endif()
        endif()
      endif()
    endif()
    if(NOT EXISTS "${STREAMLINE_SDK_ROOT}/bin/x64/sl.interposer.dll")
      message(WARNING "Streamline bin/x64/ still missing after build attempt. "
        "Set STREAMLINE_SDK_ROOT to a pre-built SDK path or build the SDK manually.")
    endif()
  endif()

  if(EXISTS "${STREAMLINE_SDK_ROOT}/include/sl.h")
    message(STATUS "Using Streamline SDK from: ${STREAMLINE_SDK_ROOT}")
    target_compile_definitions(${PROJECT_NAME} PRIVATE USE_STREAMLINE_FG)
    target_include_directories(${PROJECT_NAME} PRIVATE "${STREAMLINE_SDK_ROOT}/include")

    set(_STREAMLINE_DLL_NAMES
      sl.interposer.dll sl.common.dll sl.dlss.dll sl.dlss_d.dll sl.dlss_g.dll
      sl.reflex.dll sl.pcl.dll sl.nis.dll sl.directsr.dll
      sl.nvperf.dll nvngx_dlss.dll nvngx_dlssd.dll nvngx_dlssg.dll
    )
    set(STREAMLINE_DLLS "")
    foreach(_DLL ${_STREAMLINE_DLL_NAMES})
      if(EXISTS "${STREAMLINE_SDK_ROOT}/bin/x64/${_DLL}")
        list(APPEND STREAMLINE_DLLS "${STREAMLINE_SDK_ROOT}/bin/x64/${_DLL}")
      else()
        message(WARNING "Streamline DLL not found (will not be copied): ${STREAMLINE_SDK_ROOT}/bin/x64/${_DLL}")
      endif()
    endforeach()
    if(STREAMLINE_DLLS)
      add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${STREAMLINE_DLLS} $<TARGET_FILE_DIR:${PROJECT_NAME}> VERBATIM
      )
      install(FILES ${STREAMLINE_DLLS} DESTINATION .)
    endif()
  else()
    message(WARNING "USE_STREAMLINE_FG is ON, but Streamline SDK could not be found or downloaded. Building without Streamline FG.")
  endif()
endif()

#------------------------------------------------------------------------------------------------------------------------------
# Shaders
#
# The layout under shaders/ mirrors src/: files are grouped into forest/,
# terrain/, scene/, postprocess/, renderer/, and the cross-cutting headers
# (glsl_compat.h, shaderio_core.h, forest_compat.h, heap_resources.h,
# rtas_shaderio.h) sit at the shaders/ root. glsl_compat.h, the GLSL
# vocabulary every shader includes first, includes the nvdx12 shader contract
# from nvpro_core2 (`#include <nvdx12/shaders/bindless.h>`). shaders/,
# libs/ommlod/shaders and the nvpro_core2 root are the HLSL include path, so
# includes that cross module boundaries carry the subfolder (e.g.
# `#include "scene/scene_shaderio.h"`).
#
# Shaders are compiled at run time by dx12::ShaderCompiler (dxc), reading the
# .hlsl files from the source tree, or from the copies next to the executable
# in a package or install (see Renderer::initShaderCompiler). The
# validate_shaders step above (DXFOREST_VALIDATE_SHADERS) only checks them so
# errors show up in the IDE error list; its outputs are not consumed by the
# runtime.
#------------------------------------------------------------------------------------------------------------------------------
source_group(TREE ${_SHADERS_DIR} PREFIX "Shaders" FILES ${SHADER_HLSL_FILES} ${SHADER_H_FILES})
target_sources(${PROJECT_NAME} PRIVATE ${SHADER_HLSL_FILES} ${SHADER_H_FILES})
set_source_files_properties(${SHADER_HLSL_FILES} PROPERTIES HEADER_FILE_ONLY TRUE)


#------------------------------------------------------------------------------------------------------------------------------
# DLSS Ray Reconstruction (NGX, D3D12)
message(STATUS "Using DLSS-RR for denoising")
download_package(
  NAME DLSSRR
  URLS https://github.com/NVIDIA/DLSS/archive/refs/tags/v310.9.1.zip
  VERSION 310.9.1
  LOCATION DLSSRR_SOURCE_DIR
)
# Set NGX SDK root path
set(NGX_SDK_ROOT "${DLSSRR_SOURCE_DIR}/DLSS-310.9.1/")
message(STATUS " - DLSS path: " ${NGX_SDK_ROOT})
include(cmake/ngx.cmake)

target_link_libraries(${PROJECT_NAME} PRIVATE ngx)
target_compile_definitions(${PROJECT_NAME} PRIVATE USE_DLSS)

# The rel/ DLLs in every configuration, as nvpro_core2's FindNGX.cmake does;
# the dev/ ones add a debug overlay and must not be redistributed.
option(DLSS_USE_DEVELOP_LIBRARIES "Use the non-distributable dev/ DLSS DLLs (debug overlay: Ctrl-Alt-F12)" OFF)
if(DLSS_USE_DEVELOP_LIBRARIES)
  file(GLOB DLSS_DLLS "${NGX_SDK_ROOT}/lib/Windows_x86_64/dev/nvngx_*.dll")
else()
  file(GLOB DLSS_DLLS "${NGX_SDK_ROOT}/lib/Windows_x86_64/rel/nvngx_*.dll")
endif()
# An nvngx DLL the Streamline runtime also ships is taken from Streamline only,
# so the two copy steps do not overwrite each other; the others still come
# from the DLSS package.
foreach(_SL_DLL ${STREAMLINE_DLLS})
  get_filename_component(_SL_DLL_NAME "${_SL_DLL}" NAME)
  if(_SL_DLL_NAME MATCHES "^nvngx_")
    list(FILTER DLSS_DLLS EXCLUDE REGEX ".*[\\\\/]${_SL_DLL_NAME}$")
  endif()
endforeach()

if(DLSS_DLLS)
  add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different ${DLSS_DLLS} $<TARGET_FILE_DIR:${PROJECT_NAME}> VERBATIM
  )
  install(FILES ${DLSS_DLLS} DESTINATION .)
endif()

#------------------------------------------------------------------------------------------------------------------------------
# Agility SDK runtime in <exe dir>/D3D12/ (main.cpp exports D3D12SDKVersion /
# D3D12SDKPath to select it) and the dxc runtime next to the executable.
dx12_sdk_copy_runtime(${PROJECT_NAME})
install(FILES ${DX12_SDK_RUNTIME_DLLS} DESTINATION D3D12)
install(FILES ${DXC_RUNTIME_DLLS} DESTINATION .)

#------------------------------------------------------------------------------------------------------------------------------
# Installation and runtime DLL copies. The install folder has the layout of
# package.py's output without the licenses and assets: the shader trees go
# where Renderer::initShaderCompiler looks for them next to the executable,
# shaders/, libs/ommlod/{shaders,include} and nvdx12/shaders (bindless.h). They
# are installed only: the built executable reads the source tree.
copy_to_runtime_and_install(${PROJECT_NAME}
  DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
  AUTO
)
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/libs/ommlod/shaders" "${CMAKE_CURRENT_SOURCE_DIR}/libs/ommlod/include"
        DESTINATION libs/ommlod)
install(DIRECTORY "${NVPRO_CORE2_DIR}/nvdx12/shaders" DESTINATION nvdx12)

# Make Visual Studio use this project as the startup project
set_property(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY VS_STARTUP_PROJECT ${PROJECT_NAME})
