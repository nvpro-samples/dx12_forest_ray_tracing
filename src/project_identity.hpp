/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// Application identity constants surfaced to NVIDIA's runtime SDKs (Streamline,
// NGX). The project ID is the GUID that Streamline matches against its
// per-application settings on disk and that NGX uses to attribute telemetry;
// the engine version is reported alongside it in `sl::Preferences`.
//
// A renamed fork needs its own GUID rather than reusing this one: Streamline
// keys per-application settings off the exact value, so two applications
// sharing it would share that configuration. The `streamline.projectId` key of
// a .nvforest file overrides this default for both Streamline and NGX at
// runtime (see src/main.cpp).
namespace project_identity {
inline constexpr const char* kProjectId     = "dddbee68-a452-4fab-9371-f9575480a154";
inline constexpr const char* kEngineVersion = "1.0.0";
}  // namespace project_identity
