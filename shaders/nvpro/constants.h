/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */


#ifndef NVPRO_CONSTANTS_H
#define NVPRO_CONSTANTS_H

/* @DOC_START
Useful mathematical constants:
* `M_PI` (pi)
* `M_TWO_PI` (2*pi)
* `M_PI_2` (pi/2)
* `M_PI_4` (pi/4)
* `M_1_OVER_PI` (1/pi)
* `M_2_OVER_PI` (2/pi)
* `M_1_PI` (also 1/pi)
* `INFINITE` (infinity)
@DOC_END */

#ifndef __cplusplus
#include "glsl_compat.h"
#endif


#ifndef M_PI
static const float M_PI = 3.1415926535897F;  // PI
#endif

#ifndef M_TWO_PI
static const float M_TWO_PI = 6.2831853071795F;  // 2*PI
#endif

#ifndef M_PI_2
static const float M_PI_2 = 1.5707963267948F;  // PI/2
#endif

#ifndef M_PI_4
static const float M_PI_4 = 0.7853981633974F;  // PI/4
#endif

#ifndef M_1_OVER_PI
static const float M_1_OVER_PI = 0.3183098861837F;  // 1/PI
#endif

#ifndef M_2_OVER_PI
static const float M_2_OVER_PI = 0.6366197723675F;  // 2/PI
#endif

#ifndef M_1_PI
static const float M_1_PI = 0.3183098861837F;  // 1/PI
#endif

#ifndef INFINITE
static const float INFINITE = 1e32F;
#endif

#endif  // NVPRO_CONSTANTS_H