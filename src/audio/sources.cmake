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

# audio = miniaudio device/voice management + the procedural ion drive.
# audio_miniaudio_impl.cpp is the single TU that compiles the miniaudio
# single-header library (a submodule); see the comment at its top.
# The two headers are always listed: app_config embeds audio::Settings and
# parses the audio section either way, so a scene config round-trips unchanged
# in a build without audio. The sources, and the miniaudio submodule they
# need, are conditional; the call sites carry matching DXFOREST_ENABLE_AUDIO
# guards.
set(AUDIO_SOURCES
  src/audio/audio_settings.hpp
  src/audio/audio_system.hpp
)
if(DXFOREST_ENABLE_AUDIO)
  list(APPEND AUDIO_SOURCES
    src/audio/audio_system.cpp
    src/audio/audio_ion_drive.cpp         src/audio/audio_ion_drive.hpp
    src/audio/audio_miniaudio_impl.cpp
  )
endif()
