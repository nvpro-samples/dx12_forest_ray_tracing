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

// Additions to the GLSL vocabulary of glsl_compat.h: the cluster id of
// the current hit, which needs Shader Model 6.10 (FOREST_HAS_SM_6_10).

#ifndef FOREST_COMPAT_H
#define FOREST_COMPAT_H

#include "glsl_compat.h"

#ifndef __cplusplus

#ifndef FOREST_HAS_SM_6_10
#define FOREST_HAS_SM_6_10 0
#endif

// Cluster id of the hit: the SM 6.10 intrinsic under FOREST_HAS_SM_6_10,
// invalid otherwise.
#define CLUSTER_ID_INVALID 0xFFFFFFFFu
#if FOREST_HAS_SM_6_10
#define forestClusterID() ClusterID()
#else
#define forestClusterID() CLUSTER_ID_INVALID
#endif

#endif  // !__cplusplus
#endif  // FOREST_COMPAT_H
