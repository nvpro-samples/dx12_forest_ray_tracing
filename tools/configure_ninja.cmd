@echo off
rem SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
rem SPDX-License-Identifier: Apache-2.0
rem
rem Configures a Ninja RelWithDebInfo build in _build_ninja (fast incremental
rem compiles of single translation units). Pass extra -D options as arguments.
setlocal
cd /d "%~dp0\.."
call tools\vsenv.cmd cmake -S . -B _build_ninja -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl %*
