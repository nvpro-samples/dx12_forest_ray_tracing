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

// The single translation unit that compiles miniaudio itself.
//
// miniaudio is a single-header library, brought in as a git submodule at
// external/miniaudio (see .gitmodules) rather than copied into the tree, so it
// updates and audits like every other third-party dependency here. Every other
// TU includes it for the declarations, and exactly one -- this one -- defines
// MINIAUDIO_IMPLEMENTATION to pull in the bodies. Keeping that in a file of its
// own means the ~4 MB of third-party source is compiled once and never
// re-parsed when audio_system.cpp changes.
//
// License: miniaudio is dual public-domain / MIT-0, so it carries no
// attribution obligation and needs no notice in the shipped binary. The exact
// version in use is whatever commit the submodule is pinned to; the header
// states it at the top.
//
// Build configuration, and why each one:
//   MA_NO_ENCODING     -- we only ever read audio, never write it.
//   MA_NO_CUSTOM       -- no custom backends are registered.
//   MA_NO_NULL         -- the null backend would let a machine with no output
//                         device "succeed" at opening one and then play into
//                         nothing. We would rather ma_engine_init fail
//                         honestly so AudioSystem reports it in the UI.
//
// Ogg Vorbis is deliberately NOT enabled: it needs stb_vorbis wired in as a
// custom decoding backend, and every clip the shipped scene references is
// MP3. AudioSystem::acquirePrototype rejects unsupported containers with a
// warning rather than failing silently -- see the note there.

#define MINIAUDIO_IMPLEMENTATION
#define MA_NO_ENCODING
#define MA_NO_CUSTOM
#define MA_NO_NULL

#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif

#include "miniaudio.h"

#if defined(_MSC_VER)
#pragma warning(pop)
#endif
