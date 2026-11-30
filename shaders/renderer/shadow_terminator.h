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

#ifndef SHADOW_TERMINATOR_H
#define SHADOW_TERMINATOR_H

/* @DOC_START
# Shadow Terminator Correction

This module provides shadow terminator correction techniques to mitigate the
visual artifacts that occur when shading normals differ from geometric normals.

The shadow terminator artifact appears as hard shadow lines along triangle edges
when:
- The shading normal (from normal maps or interpolation) indicates the surface
  faces the light
- But the geometric normal (from the actual triangle) places the surface in shadow
- Or vice versa - causing an abrupt transition at triangle boundaries

## References

- Johannes Hanika, "Hacking the Shadow Terminator" (2021)
  https://jo.dreggn.org/home/2021_terminator.pdf
- Carsten Wächter, Nikolaus Binder, "A Fast and Robust Method for Avoiding
  Self-Intersection", Ray Tracing Gems (2019)

## Terrain-Specific Considerations

Terrain rendering presents unique challenges for shadow terminator correction:
1. Normals are computed as gradients on the heightmap at shading time
2. Triangle meshes are often coarse relative to the height field detail
3. Large normal disagreement occurs on steep terrain (cliffs, slopes)
4. No per-vertex normals are available for the standard pointOffset technique

This module provides the standard pointOffset method and safeOffsetRay. Only
terrain hits apply a shadow-ray offset (computeDirectLighting); the terrain hit
shader corrects its own shadow-ray origin.
@DOC_END */


/* @DOC_START
# Function `pointOffset`
> Adjusts a position so that shadows match interpolated normals more closely.

This technique comes from "Hacking the shadow terminator" by Johannes Hanika.
It projects the hit point onto virtual planes defined by each vertex normal,
then blends using barycentric coordinates to create a shadow-safe position.

## Inputs
- `p`: Point of intersection on a triangle (object space)
- `pA`, `pB`, `pC`: Positions of the triangle vertices
- `na`, `nb`, `nc`: Normals at each vertex (shading normals)
- `bary`: Barycentric coordinates of the hit point

## Returns
The corrected shadow ray origin position (object space).
@DOC_END */
vec3 pointOffset(vec3 p, vec3 pA, vec3 pB, vec3 pC, vec3 na, vec3 nb, vec3 nc, vec3 bary)
{
  // Compute vectors from each vertex to the hit point
  vec3 tmpu = p - pA;
  vec3 tmpv = p - pB;
  vec3 tmpw = p - pC;

  // Project onto the tangent plane of each vertex normal.
  // Only consider projections that push the point "inside" (negative dot product)
  // to avoid pushing the point into the surface.
  float dotu = min(0.0f, dot(tmpu, na));
  float dotv = min(0.0f, dot(tmpv, nb));
  float dotw = min(0.0f, dot(tmpw, nc));

  // Apply the projection to get the offset at each vertex
  tmpu -= dotu * na;
  tmpv -= dotv * nb;
  tmpw -= dotw * nc;

  // Blend the three projections using barycentric weights
  vec3 pP = p + tmpu * bary.x + tmpv * bary.y + tmpw * bary.z;

  return pP;
}


/* @DOC_START
# Function `safeOffsetRay`
> Shifts a point on a surface so that a ray bouncing off the surface is unlikely
> to intersect with the triangle from which it originated when tMin = 0.0.

This uses the technique by Carsten Wächter and Nikolaus Binder from
"A Fast and Robust Method for Avoiding Self-Intersection" in Ray Tracing Gems.

The offset direction is typically the surface normal or its negation, depending
on whether the ray exits or enters the surface.

## Inputs
- `worldPosition`: The world-space position to offset
- `offsetDirection`: The direction to offset (typically geometric normal)

## Returns
An offset position safe from self-intersection.
@DOC_END */
// Ceiling on the self-intersection offset, in world meters.  See the clamp at
// the end of safeOffsetRay.
static const float SHADOW_RAY_OFFSET_MAX_METERS = 0.001f;

vec3 safeOffsetRay(vec3 worldPosition, vec3 offsetDirection)
{
  // Convert the offset direction to an integer offset
  const float scaleValue = 256.0f;
  const ivec3 scaleInt   = ivec3(scaleValue * offsetDirection);

  // Offset each component of worldPosition using its binary representation
  // Handle the sign bits correctly
  const vec3 offsetPosition =
      vec3(intBitsToFloat(floatBitsToInt(worldPosition.x) + ((worldPosition.x < 0.0f) ? -scaleInt.x : scaleInt.x)),
           intBitsToFloat(floatBitsToInt(worldPosition.y) + ((worldPosition.y < 0.0f) ? -scaleInt.y : scaleInt.y)),
           intBitsToFloat(floatBitsToInt(worldPosition.z) + ((worldPosition.z < 0.0f) ? -scaleInt.z : scaleInt.z)));

  // Use a floating-point offset instead for points near (0,0,0), the origin
  const float origin     = 1.0f / 32.0f;
  const float floatScale = 1.0f / 65536.0f;

  const vec3 result =
      vec3(abs(worldPosition.x) < origin ? worldPosition.x + floatScale * offsetDirection.x : offsetPosition.x,
           abs(worldPosition.y) < origin ? worldPosition.y + floatScale * offsetDirection.y : offsetPosition.y,
           abs(worldPosition.z) < origin ? worldPosition.z + floatScale * offsetDirection.z : offsetPosition.z);

  // The 256-ULP step above scales with the COORDINATE, which is right for
  // clearing float rounding error and wrong as a shading bias: this scene runs
  // out to a kilometer from the origin, where one ULP is 6e-5 m and 256 of them
  // is 1.6 cm.  At a grazing contact -- an object embedded in the ground -- that
  // lifts the shadow origin clear over the occluder, and the sun leaks through
  // as a thin lit line tracing the seam.
  //
  // Bounding it in world units keeps the ULP behavior near the origin, where it
  // is genuinely about precision, and stops it becoming a bias far away.  1 mm
  // is still ~16 ULP at 1 km, comfortably clear of rounding error, and small
  // enough that the seam does not leak.
  const vec3  delta = result - worldPosition;
  const float len   = length(delta);
  return (len > SHADOW_RAY_OFFSET_MAX_METERS) ? worldPosition + delta * (SHADOW_RAY_OFFSET_MAX_METERS / len) : result;
}


#endif  // SHADOW_TERMINATOR_H
