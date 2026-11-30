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

# auxiliary = capture (image, recording, video) + upscale (DLSS + Streamline) +
# the video capture orchestrator + the benchmark mode (see CMakeLists.txt for
# why the folder is not called aux).
set(AUXILIARY_SOURCES
  src/auxiliary/bench_mode.cpp            src/auxiliary/bench_mode.hpp
  src/auxiliary/capture_image.cpp         src/auxiliary/capture_image.hpp
  src/auxiliary/capture_recording.cpp     src/auxiliary/capture_recording.hpp
  src/auxiliary/capture_video.cpp         src/auxiliary/capture_video.hpp
  src/auxiliary/upscale_dlss.cpp          src/auxiliary/upscale_dlss.hpp
  src/auxiliary/upscale_streamline.cpp    src/auxiliary/upscale_streamline.hpp
  src/auxiliary/video_capture_system.cpp  src/auxiliary/video_capture_system.hpp
)
