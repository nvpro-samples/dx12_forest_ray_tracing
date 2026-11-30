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

# ---------------------------------------------------------------------------
# This CMakeLists is dual-use:
#   * In-tree:    consumed via add_subdirectory(libs/ommlod) from a parent
#                 project that has already called cmake_minimum_required()
#                 and project(). Only project() is repeated here, so that
#                 PROJECT_VERSION is defined for the install/export rules.
#   * Standalone: `cmake -S libs/ommlod -B ...`. CMake requires both
#                 cmake_minimum_required() and project() at the top level,
#                 so both are emitted.
# The top-level test compares CMAKE_SOURCE_DIR with CMAKE_CURRENT_SOURCE_DIR
# rather than using PROJECT_IS_TOP_LEVEL, which only exists in CMake 3.21+.
# ---------------------------------------------------------------------------
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.16)
    project(ommlod
        VERSION 1.2.0
        LANGUAGES CXX
        DESCRIPTION "Plant LOD + OMM proxy + GPU OMM bake helpers"
    )
else()
    project(ommlod VERSION 1.2.0 LANGUAGES CXX)
endif()

# OMMLOD_VERSION in include/ommlod.h encodes the same version as project().
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/include/ommlod.h" _ommlod_version_line REGEX "^#define OMMLOD_VERSION ")
string(REGEX MATCH "[0-9]+" _ommlod_header_version "${_ommlod_version_line}")
math(EXPR _ommlod_project_version "${PROJECT_VERSION_MAJOR} * 10000 + ${PROJECT_VERSION_MINOR} * 100 + ${PROJECT_VERSION_PATCH}")
if(NOT _ommlod_header_version EQUAL _ommlod_project_version)
    message(FATAL_ERROR
        "ommlod: OMMLOD_VERSION ${_ommlod_header_version} in include/ommlod.h does not"
        " match project version ${PROJECT_VERSION} (${_ommlod_project_version}).")
endif()

# ---------------------------------------------------------------------------
# Core library (CPU-only, no GPU API dependency)
#
# This library encapsulates LOD generation (mesh simplification), OMM proxy
# generation (CPU), OMM GPU bake preparation (host-side helpers + the bake
# shader, shipped as Slang source for Vulkan and HLSL source for Direct3D 12)
# and an optional CPU bake. The header-only adapters ommlod_vk.h and
# ommlod_dx12.h wire the host-side helpers into each API.
#
# Designed to be used either:
#   1. In-tree:    add_subdirectory(libs/ommlod)
#   2. Standalone: build separately + install + find_package(ommlod CONFIG)
#                  in the consumer project.
# ---------------------------------------------------------------------------

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# ---------------------------------------------------------------------------
# External-dependency paths
#
# In-tree default values point at this repo's vendored copies. Standalone
# builds override these on the cmake command line.  The meshoptimizer copy
# must carry the NVIDIA collapse record patch of the repo's
# external/meshoptimizer (MESHOPT_NVIDIA_RECORD_VERSION 2 or later):
#     cmake -S libs/ommlod -B build/ommlod \
#           -DOMMLOD_MESHOPTIMIZER_SOURCE_DIR=/abs/path/to/meshoptimizer/src \
#           -DOMMLOD_EIGEN_INCLUDE_DIR=/abs/path/to/eigen
# Both must resolve to existing directories before configure succeeds.
# ---------------------------------------------------------------------------

set(_ommlod_default_meshoptimizer "${CMAKE_CURRENT_SOURCE_DIR}/../../external/meshoptimizer/src")
set(_ommlod_default_eigen         "${CMAKE_CURRENT_SOURCE_DIR}/../../external/eigen")

# A parent project's normal variable of the same name overrides these
# defaults whatever its cmake_minimum_required (CMP0126 is directory-scoped).
if(POLICY CMP0126)
    cmake_policy(SET CMP0126 NEW)
endif()

set(OMMLOD_MESHOPTIMIZER_SOURCE_DIR "${_ommlod_default_meshoptimizer}"
    CACHE PATH "Path to meshoptimizer/src (must contain simplifier.cpp etc.)")
set(OMMLOD_EIGEN_INCLUDE_DIR        "${_ommlod_default_eigen}"
    CACHE PATH "Path to Eigen's include root (must contain Eigen/Core)")

if(NOT EXISTS "${OMMLOD_MESHOPTIMIZER_SOURCE_DIR}/simplifier.cpp")
    message(FATAL_ERROR
        "ommlod: OMMLOD_MESHOPTIMIZER_SOURCE_DIR=${OMMLOD_MESHOPTIMIZER_SOURCE_DIR}"
        " does not contain simplifier.cpp. Set it to your meshoptimizer/src.")
endif()
file(STRINGS "${OMMLOD_MESHOPTIMIZER_SOURCE_DIR}/meshoptimizer.h" _ommlod_record_version_line
     REGEX "^#define MESHOPT_NVIDIA_RECORD_VERSION ")
string(REGEX MATCH "VERSION ([0-9]+)" _ommlod_record_version_match "${_ommlod_record_version_line}")
if(NOT _ommlod_record_version_match OR CMAKE_MATCH_1 LESS 2)
    message(FATAL_ERROR
        "ommlod: ${OMMLOD_MESHOPTIMIZER_SOURCE_DIR}/meshoptimizer.h does not define"
        " MESHOPT_NVIDIA_RECORD_VERSION 2 or later. ommlod needs the meshoptimizer copy"
        " in external/meshoptimizer/src, which adds the per-wedge collapse records to"
        " upstream meshoptimizer.")
endif()
if(NOT EXISTS "${OMMLOD_EIGEN_INCLUDE_DIR}/Eigen/Core")
    message(FATAL_ERROR
        "ommlod: OMMLOD_EIGEN_INCLUDE_DIR=${OMMLOD_EIGEN_INCLUDE_DIR}"
        " does not contain Eigen/Core. Set it to your Eigen include root.")
endif()

# ---------------------------------------------------------------------------
# Sources
#
# meshoptimizer: the sources compiled into ommlod (the app also uses its
# clusterizer through this copy), listed explicitly rather than globbed so
# that changes in meshoptimizer don't silently change the build.
# ---------------------------------------------------------------------------

set(MESHOPTIMIZER_SOURCES
    ${OMMLOD_MESHOPTIMIZER_SOURCE_DIR}/allocator.cpp
    ${OMMLOD_MESHOPTIMIZER_SOURCE_DIR}/clusterizer.cpp
    ${OMMLOD_MESHOPTIMIZER_SOURCE_DIR}/indexanalyzer.cpp
    ${OMMLOD_MESHOPTIMIZER_SOURCE_DIR}/indexcodec.cpp
    ${OMMLOD_MESHOPTIMIZER_SOURCE_DIR}/indexgenerator.cpp
    ${OMMLOD_MESHOPTIMIZER_SOURCE_DIR}/meshletcodec.cpp
    ${OMMLOD_MESHOPTIMIZER_SOURCE_DIR}/overdrawoptimizer.cpp
    ${OMMLOD_MESHOPTIMIZER_SOURCE_DIR}/partition.cpp
    ${OMMLOD_MESHOPTIMIZER_SOURCE_DIR}/quantization.cpp
    ${OMMLOD_MESHOPTIMIZER_SOURCE_DIR}/rasterizer.cpp
    ${OMMLOD_MESHOPTIMIZER_SOURCE_DIR}/simplifier.cpp
    ${OMMLOD_MESHOPTIMIZER_SOURCE_DIR}/spatialorder.cpp
    ${OMMLOD_MESHOPTIMIZER_SOURCE_DIR}/stripifier.cpp
    ${OMMLOD_MESHOPTIMIZER_SOURCE_DIR}/vcacheoptimizer.cpp
    ${OMMLOD_MESHOPTIMIZER_SOURCE_DIR}/vertexcodec.cpp
    ${OMMLOD_MESHOPTIMIZER_SOURCE_DIR}/vertexfilter.cpp
    ${OMMLOD_MESHOPTIMIZER_SOURCE_DIR}/vfetchoptimizer.cpp
)

# The CPU bake (ommlod_cpu_bake.h) runs the bake shader's algorithm on the
# host, for consumers without a GPU bake path.
option(OMMLOD_ENABLE_CPU_BAKE "Build the CPU OMM bake" ON)

set(OMMLOD_PUBLIC_HEADERS
    include/ommlod.h
    include/ommlod_gpu_types.h
    include/ommlod_vk.h
    include/ommlod_dx12.h
)

set(OMMLOD_SOURCES
    src/ommlod_internal.h
    src/ommlod_math.h
    src/ommlod_simplifier.cpp
    src/ommlod_omm.cpp
    src/ommlod_omm_bake.cpp
    src/ommlod_skeleton.cpp
)

if(OMMLOD_ENABLE_CPU_BAKE)
    list(APPEND OMMLOD_PUBLIC_HEADERS include/ommlod_cpu_bake.h)
    list(APPEND OMMLOD_SOURCES src/ommlod_omm_bake_cpu.cpp)
endif()

# One bake kernel per shading language; the HLSL port mirrors the Slang
# source line by line (see the header of ommlod_omm_bake.hlsl).
set(OMMLOD_SLANG_SHADERS
    shaders/ommlod_omm_bake.slang
    shaders/ommlod_omm_utils.slang
)
set(OMMLOD_HLSL_SHADERS
    shaders/ommlod_omm_bake.hlsl
    shaders/ommlod_omm_utils.hlsli
)
set(OMMLOD_SHADERS ${OMMLOD_SLANG_SHADERS} ${OMMLOD_HLSL_SHADERS})

# The consumer compiles the shaders at runtime; keep the Visual Studio
# generator from handing the .hlsl file to fxc.
set_source_files_properties(${OMMLOD_HLSL_SHADERS} PROPERTIES HEADER_FILE_ONLY TRUE)

# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------

add_library(ommlod STATIC
    ${OMMLOD_PUBLIC_HEADERS}
    ${OMMLOD_SOURCES}
    ${OMMLOD_SHADERS}
    ${MESHOPTIMIZER_SOURCES}
)

# Namespaced alias so downstream targets always link via ommlod::ommlod —
# both add_subdirectory consumers and find_package(ommlod CONFIG) consumers
# end up writing the same target name at every call site.
add_library(ommlod::ommlod ALIAS ommlod)

# The public headers are plain C; only the implementation needs C++17.
target_compile_features(ommlod PRIVATE cxx_std_17)

# Public headers are reachable through different paths at build time and
# install time. CMake's BUILD_INTERFACE / INSTALL_INTERFACE generator
# expressions paper over the difference; the alias target keeps the same
# spelling on both sides.
target_include_directories(ommlod
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

# meshoptimizer is compiled into ommlod; its include directory is exposed to
# in-tree consumers only (build interface). Eigen is an internal detail.
target_include_directories(ommlod SYSTEM PUBLIC
    $<BUILD_INTERFACE:${OMMLOD_MESHOPTIMIZER_SOURCE_DIR}>
)
target_include_directories(ommlod SYSTEM PRIVATE
    ${OMMLOD_EIGEN_INCLUDE_DIR}
)

# VS solution explorer folder grouping
source_group("include" FILES ${OMMLOD_PUBLIC_HEADERS})
source_group("src"     FILES ${OMMLOD_SOURCES})
source_group("shaders" FILES ${OMMLOD_SHADERS})
source_group(TREE ${OMMLOD_MESHOPTIMIZER_SOURCE_DIR} PREFIX "meshoptimizer" FILES ${MESHOPTIMIZER_SOURCES})

set_target_properties(ommlod PROPERTIES FOLDER "libs")

# Debug and release libraries install side by side: with MSVC a release
# ommlod.lib does not link into a debug consumer (runtime library mismatch).
set_target_properties(ommlod PROPERTIES DEBUG_POSTFIX d)

# ---------------------------------------------------------------------------
# Tests: ommlod_simplifier_test (simplifier contract, bake-helper error codes, proxy flags, cost
# tree, CPU bake, C compile of the public headers); run with ctest. ON for a standalone build,
# OFF under add_subdirectory.
# ---------------------------------------------------------------------------
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(_ommlod_install_default ON)
else()
    set(_ommlod_install_default OFF)
endif()
option(OMMLOD_BUILD_TESTS "Build the ommlod unit tests" ${_ommlod_install_default})
if(OMMLOD_BUILD_TESTS)
    enable_language(C)
    enable_testing()
    add_executable(ommlod_simplifier_test tests/ommlod_simplifier_test.cpp tests/ommlod_c_header_test.c)
    target_link_libraries(ommlod_simplifier_test PRIVATE ommlod::ommlod)
    # White-box checks of the private helpers in src/ommlod_internal.h.
    target_include_directories(ommlod_simplifier_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_features(ommlod_simplifier_test PRIVATE cxx_std_17)
    if(OMMLOD_ENABLE_CPU_BAKE)
        target_sources(ommlod_simplifier_test PRIVATE tests/ommlod_cpu_bake_test.cpp)
        target_compile_definitions(ommlod_simplifier_test PRIVATE OMMLOD_TEST_CPU_BAKE=1)
    endif()
    set_target_properties(ommlod_simplifier_test PROPERTIES FOLDER "tests")
    add_test(NAME ommlod_simplifier_test COMMAND ommlod_simplifier_test)
    add_test(NAME ommlod_shader_sync
             COMMAND ${CMAKE_COMMAND} -DSLANG=${CMAKE_CURRENT_SOURCE_DIR}/shaders/ommlod_omm_bake.slang
                     -DHLSL=${CMAKE_CURRENT_SOURCE_DIR}/shaders/ommlod_omm_bake.hlsl
                     -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/ommlodCheckShaderSync.cmake)
endif()

# ---------------------------------------------------------------------------
# Install + export
#
# Lays the library out so an integrator can:
#   1. cmake --install <build> --prefix <somewhere>
#   2. cmake -DCMAKE_PREFIX_PATH=<somewhere> ...
#   3. find_package(ommlod CONFIG REQUIRED)
#   4. target_link_libraries(my_target PRIVATE ommlod::ommlod)
# Shaders ship as source under share/ommlod/shaders (Slang for Vulkan, HLSL
# for Direct3D 12, each optional); the consumer adds that path to its runtime
# shader compiler's search paths (e.g. nvslang::SlangCompiler::addSearchPaths
# in nvpro_core2, or dxc -I; the path is also recorded as `ommlod_SHADER_DIR`
# in ommlodConfig.cmake).
# ---------------------------------------------------------------------------

# OMMLOD_INSTALL is ON by default for standalone builds and OFF when this
# CMakeLists is included as a subdirectory of a larger project that owns
# its own install layout. Override with -DOMMLOD_INSTALL=ON if you want a
# parent project to also export this target.
option(OMMLOD_INSTALL "Generate ommlod install + export rules" ${_ommlod_install_default})
option(OMMLOD_INSTALL_SLANG "Install the Slang bake shader (Vulkan)" ON)
option(OMMLOD_INSTALL_HLSL "Install the HLSL bake shader (Direct3D 12)" ON)

if(OMMLOD_INSTALL)
    set(OMMLOD_INSTALL_INCLUDEDIR  "${CMAKE_INSTALL_INCLUDEDIR}")
    set(OMMLOD_INSTALL_SHADERDIR   "${CMAKE_INSTALL_DATADIR}/ommlod/shaders")
    set(OMMLOD_INSTALL_CMAKEDIR    "${CMAKE_INSTALL_LIBDIR}/cmake/ommlod")

    install(TARGETS ommlod
        EXPORT ommlodTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
        INCLUDES DESTINATION "${OMMLOD_INSTALL_INCLUDEDIR}"
    )

    # The compile PDB of the static library: without it every debug consumer
    # links with LNK4099 warnings once the build tree is gone.
    if(MSVC)
        install(FILES "$<TARGET_FILE_DIR:ommlod>/$<TARGET_FILE_BASE_NAME:ommlod>.pdb"
            DESTINATION "${CMAKE_INSTALL_LIBDIR}"
            CONFIGURATIONS Debug RelWithDebInfo
            OPTIONAL
        )
    endif()

    install(FILES ${OMMLOD_PUBLIC_HEADERS}
        DESTINATION "${OMMLOD_INSTALL_INCLUDEDIR}"
    )
    # Apache-2.0 section 4(a): redistributions carry the license text.
    install(FILES LICENSE
        DESTINATION "${CMAKE_INSTALL_DOCDIR}"
    )

    set(_ommlod_installed_shaders)
    if(OMMLOD_INSTALL_SLANG)
        list(APPEND _ommlod_installed_shaders ${OMMLOD_SLANG_SHADERS})
    endif()
    if(OMMLOD_INSTALL_HLSL)
        list(APPEND _ommlod_installed_shaders ${OMMLOD_HLSL_SHADERS})
    endif()
    # Read by ommlodConfig.cmake.in: ommlod_SHADER_DIR exists only with shaders.
    if(_ommlod_installed_shaders)
        set(OMMLOD_HAS_SHADERS 1)
        install(FILES ${_ommlod_installed_shaders}
            DESTINATION "${OMMLOD_INSTALL_SHADERDIR}"
        )
    else()
        set(OMMLOD_HAS_SHADERS 0)
    endif()

    install(EXPORT ommlodTargets
        FILE ommlodTargets.cmake
        NAMESPACE ommlod::
        DESTINATION "${OMMLOD_INSTALL_CMAKEDIR}"
    )

    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ommlodConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/ommlodConfig.cmake"
        INSTALL_DESTINATION "${OMMLOD_INSTALL_CMAKEDIR}"
        PATH_VARS OMMLOD_INSTALL_INCLUDEDIR OMMLOD_INSTALL_SHADERDIR
    )
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/ommlodConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMinorVersion
    )
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/ommlodConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/ommlodConfigVersion.cmake"
        DESTINATION "${OMMLOD_INSTALL_CMAKEDIR}"
    )
endif()
