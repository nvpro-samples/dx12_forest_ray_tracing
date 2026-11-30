/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

// Plain C header consumed by both the .rc resource script and the C++ code
// that looks the embedded resources up at runtime, so both sides agree on the
// numeric IDs.

// Application icon. ID 1 on purpose: Explorer, the taskbar and Alt-Tab take
// the icon resource with the lowest numeric ID as the executable's primary
// icon, so nothing else may claim a lower one.
#define IDI_APP_ICON 1

#define IDR_SPLASH_JPG 1001
