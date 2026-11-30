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

/* Compiles the public C headers as C and links one entry point from C, so the
   "plain C" contract is checked by the build.  The struct sizes are the layouts
   the C++ library and the Slang shader share. */

#include <ommlod.h>
#include <ommlod_gpu_types.h>
#if OMMLOD_TEST_CPU_BAKE
#include <ommlod_cpu_bake.h>
#endif

int ommlod_cHeaderCheck(void)
{
  struct ommlod_OmmOptions options  = ommlod_getDefaultOmmOptions();
  int                      failures = 0;
#if OMMLOD_TEST_CPU_BAKE
  struct ommlod_CpuOmmBakeResult result = {0};
  ommlod_destroyCpuOmmBakeResult(&result);
#endif

  if(sizeof(struct ommlod_GpuOmmTarget) != 96)
    failures++;
  if(sizeof(struct ommlod_GpuOmmBakeParams) != 128)
    failures++;
  if(sizeof(struct ommlod_GpuOmmBakeConstants) != 40)
    failures++;
  if(!(options.targetError > 0.f) || options.superSampleSubdivisionLevel != 2)
    failures++;
  return failures;
}
