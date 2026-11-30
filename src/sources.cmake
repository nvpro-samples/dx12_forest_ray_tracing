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

# Application layer: entry point, config, UI, app state.
set(APP_SOURCES
  src/main.cpp
  src/app_common.hpp
  src/app_config.cpp            src/app_config.hpp
  src/app_resources.cpp         src/app_resources.hpp        src/app_resources.h
  src/app_ui.hpp
  src/app_ui_advanced.cpp
  src/app_ui_basic.cpp
  src/app_ui_file_dialog.cpp    src/app_ui_file_dialog.hpp
  src/app_ui_frame.cpp
  src/app_ui_keybinds.cpp
  src/camera_path.cpp           src/camera_path.hpp
  src/elem_fg_title.cpp         src/elem_fg_title.hpp
  src/fatal_error_log.cpp       src/fatal_error_log.hpp
  src/forest_element.cpp        src/forest_element.hpp
  src/loading_screen.cpp        src/loading_screen.hpp
  src/project_identity.hpp
)
