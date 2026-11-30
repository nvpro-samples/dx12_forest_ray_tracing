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

// Makes sure the log says why the process ended when it ended badly.
//
// An uncaught C++ exception reaches std::terminate, and abort() follows, with
// nothing written anywhere. install() hooks both, logs the exception's what()
// (or "abort() called"), and switches the logger to per-line flushing so the
// lines written just before the end are on disk rather than in a stream
// buffer. Win32 structured exceptions (access violations, ...) are logged the
// same way, with a symbolized stack of the faulting thread; for a C++
// exception escaping the main thread the stack is followed by its what(),
// through the C runtime's filter and std::terminate.
namespace fatalerrorlog {

// Call once, as early as possible, on the main thread.
void install();

// Logs `reason` and ends the process. For code that detected an unrecoverable
// state itself and has nothing sensible left to do.
[[noreturn]] void fatal(const char* reason);

}  // namespace fatalerrorlog
