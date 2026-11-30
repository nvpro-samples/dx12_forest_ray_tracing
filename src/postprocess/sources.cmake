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

# Post-process chain: fog ray-march, DLSS guide cleanup, DLSS, compositing and
# P010 packing.
set(POSTPROCESS_SOURCES
  src/postprocess/postprocess.hpp
  src/postprocess/fog_ray_march.cpp      src/postprocess/fog_ray_march.hpp
  src/postprocess/compositing.cpp        src/postprocess/compositing.hpp
  src/postprocess/guide_cleanup.cpp      src/postprocess/guide_cleanup.hpp
  src/postprocess/p010_encode.cpp        src/postprocess/p010_encode.hpp
  src/postprocess/dlss.cpp               src/postprocess/dlss.hpp
)
