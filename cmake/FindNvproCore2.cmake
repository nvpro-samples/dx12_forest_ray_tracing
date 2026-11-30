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

# The nvpro_core2 submodule first, then a checkout next to this repository.
find_path(NvproCore2_ROOT
    NAMES nvpro_core2/cmake/Setup.cmake
    PATHS
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/..
    ${CMAKE_SOURCE_DIR}/../..
    NO_DEFAULT_PATH
)

if(NOT NvproCore2_ROOT)
    message(FATAL_ERROR "nvpro_core2 not found; run `git submodule update --init nvpro_core2`.")
endif()
set(NvproCore2_FOUND TRUE)
message(STATUS "Found nvpro_core2 at: ${NvproCore2_ROOT}")

# Include the setup file which will add all the necessary libraries
# and create the actual targets (nvpro2::nvutils etc)
include(${NvproCore2_ROOT}/nvpro_core2/cmake/Setup.cmake)
