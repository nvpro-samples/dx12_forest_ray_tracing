# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Checks that the hand-ported HLSL bake kernel declares the same tuning
# constants as the Slang one: every `static const` scalar and the softmax
# `beta`.  It does not compare the algorithm itself; see the header of
# shaders/ommlod_omm_bake.hlsl.  Also rejects `L` / `UL` hex literals in the
# HLSL sources: DXC types them as 32-bit and silently drops the high word.
# Usage: cmake -DSLANG=<.slang> -DHLSL=<.hlsl> -P ommlodCheckShaderSync.cmake

set(_ommlod_tuning_regex "^[ \t]*(static const (int32_t|uint32_t|float)|const float beta)[ \t]")

foreach(_ommlod_lang SLANG HLSL)
    file(STRINGS "${${_ommlod_lang}}" _ommlod_lines REGEX "${_ommlod_tuning_regex}")
    set(_ommlod_constants_${_ommlod_lang})
    foreach(_ommlod_line IN LISTS _ommlod_lines)
        # Drop the statement's ';', a list separator in CMake.
        string(REPLACE ";" "" _ommlod_line "${_ommlod_line}")
        string(STRIP "${_ommlod_line}" _ommlod_line)
        string(REGEX REPLACE "[ \t]+" " " _ommlod_line "${_ommlod_line}")
        list(APPEND _ommlod_constants_${_ommlod_lang} "${_ommlod_line}")
    endforeach()
endforeach()

if(NOT _ommlod_constants_SLANG)
    message(FATAL_ERROR "ommlod: no tuning constants found in ${SLANG}")
endif()
if(NOT _ommlod_constants_SLANG STREQUAL _ommlod_constants_HLSL)
    string(REPLACE ";" "\n  " _ommlod_slang_text "${_ommlod_constants_SLANG}")
    string(REPLACE ";" "\n  " _ommlod_hlsl_text "${_ommlod_constants_HLSL}")
    message(FATAL_ERROR "ommlod: the bake kernels disagree on their tuning constants.\n"
                        "Slang:\n  ${_ommlod_slang_text}\nHLSL:\n  ${_ommlod_hlsl_text}")
endif()

get_filename_component(_ommlod_hlsl_dir "${HLSL}" DIRECTORY)
file(GLOB _ommlod_hlsl_sources "${_ommlod_hlsl_dir}/*.hlsl" "${_ommlod_hlsl_dir}/*.hlsli")
foreach(_ommlod_source IN LISTS _ommlod_hlsl_sources)
    file(STRINGS "${_ommlod_source}" _ommlod_long_literals REGEX "0[xX][0-9a-fA-F]+[uU]?[lL]([^lL]|$)")
    if(_ommlod_long_literals)
        message(FATAL_ERROR "ommlod: ${_ommlod_source} has a hex literal with an `L` suffix, which DXC "
                            "truncates to 32 bits; spell 64-bit literals with `ull`:\n  ${_ommlod_long_literals}")
    endif()
endforeach()

list(LENGTH _ommlod_constants_SLANG _ommlod_count)
message(STATUS "ommlod: ${_ommlod_count} tuning constants match between the Slang and HLSL kernels")
