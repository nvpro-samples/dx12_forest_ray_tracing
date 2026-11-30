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

# Build-time HLSL validation with dxc, part of the default build. The runtime
# compiles the same files itself; this only surfaces errors at build time.
# INCLUDE_DIRS are the -I directories (shaders/, the nvpro_core2 root for
# <nvdx12/shaders/bindless.h>, libs/ommlod/shaders and libs/ommlod/include).
# The profile is derived from the file name:
# *.comp.hlsl and ommlod_omm_bake.hlsl -> cs_6_6 (cs_6_9 for
# bake_heightmap_delta, which traces against opacity micromaps),
# *.rgen/.rchit/.rmiss/.rahit.hlsl -> lib_6_10, plus the lib_6_9 /
# FOREST_HAS_SM_6_10=0 variant that devices without Shader Model 6.10
# compile; aux-pipeline files add FOREST_AUX_SHADER. Other
# .hlsl files are skipped. HEADER_FILES are the headers the shaders can
# include; editing any of them validates every shader again.
# Outputs go to ${CMAKE_BINARY_DIR}/_autogen.
function(validate_hlsl_shaders INCLUDE_DIRS SHADER_FILES HEADER_FILES)
  set(_includes)
  foreach(_dir ${INCLUDE_DIRS})
    list(APPEND _includes -I "${_dir}")
  endforeach()
  set(_out_dir "${CMAKE_BINARY_DIR}/_autogen/shaders")
  file(MAKE_DIRECTORY "${_out_dir}")
  set(_outputs)
  foreach(_shader ${SHADER_FILES})
    get_filename_component(_name "${_shader}" NAME)
    set(_rt_library FALSE)
    if(_name STREQUAL "bake_heightmap_delta.comp.hlsl")
      set(_args -T cs_6_9 -E main)  # ray query with opacity micromaps
    elseif(_name MATCHES "\\.comp\\.hlsl$" OR _name STREQUAL "ommlod_omm_bake.hlsl")
      set(_args -T cs_6_6 -E main)
    elseif(_name MATCHES "\\.(rgen|rchit|rmiss|rahit)\\.hlsl$")
      set(_args -T lib_6_10 -disable-payload-qualifiers)
      set(_rt_library TRUE)
    else()
      continue()
    endif()
    set(_defines -DFOREST_HAS_SM_6_10=1 -DFOREST_PTLAS_UPDATE_PATH=0)
    if(_name MATCHES "raytrace_aux")
      list(APPEND _defines -DFOREST_AUX_SHADER)
    endif()
    set(_output "${_out_dir}/${_name}.dxil")
    add_custom_command(
      OUTPUT "${_output}"
      COMMAND "${DXC_EXECUTABLE}" ${_args} -HV 2021 -enable-16bit-types ${_includes}
              ${_defines} -Fo "${_output}" "${_shader}"
      DEPENDS "${_shader}" ${HEADER_FILES}
      COMMENT "dxc ${_name}"
      VERBATIM)
    list(APPEND _outputs "${_output}")
    if(_rt_library)
      list(TRANSFORM _defines REPLACE "^-DFOREST_HAS_SM_6_10=.*" "-DFOREST_HAS_SM_6_10=0")
      set(_output "${_out_dir}/${_name}.sm69.dxil")
      add_custom_command(
        OUTPUT "${_output}"
        COMMAND "${DXC_EXECUTABLE}" -T lib_6_9 -disable-payload-qualifiers -HV 2021 -enable-16bit-types ${_includes}
                ${_defines} -Fo "${_output}" "${_shader}"
        DEPENDS "${_shader}" ${HEADER_FILES}
        COMMENT "dxc ${_name} (lib_6_9)"
        VERBATIM)
      list(APPEND _outputs "${_output}")
    endif()
  endforeach()
  add_custom_target(validate_shaders ALL DEPENDS ${_outputs})
  set_target_properties(validate_shaders PROPERTIES FOLDER "tests")
endfunction()
