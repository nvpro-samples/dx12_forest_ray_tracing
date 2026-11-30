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

// ===========================================================================
// fog_march_segment.h -- which part of a primary ray the fog is integrated over,
// and how much fog that part holds.
//
// Both fog stages need both answers and they MUST agree:
//   * fog_raymarch.comp.hlsl integrates over the segment and divides its optical
//     depth by the segment's COLUMN MASS to publish the veil;
//   * fog_apply.comp.hlsl multiplies the veil's extinction by the column mass of
//     THIS pixel's own segment to rebuild its transmittance.
// They are shared through this header so the two passes cannot drift: a copy
// that drifts silently changes the fog by the ratio of the two.
//
// Requires FROXEL_CONFIG (the froxel config shaderIO macro) in scope.
// ===========================================================================

#ifndef FOG_MARCH_SEGMENT_H
#define FOG_MARCH_SEGMENT_H

// The absolute altitude above which NO medium this march integrates can exist.
// Everything above it is vacuum, so a ray -- or the upper part of one -- that
// is above it contributes exactly nothing and does not have to be walked.
//
// It is the UNION of the three media's own bounds, because the march is one
// interval and may not skip any of them:
//
//   * FOG follows exp(-3y / maxFogHeight) about y = 0 (fog_common.h), so
//     maxFogHeight * 4 is e^-12 of the ground density -- the same conservative
//     bound fogColumnMass below clamps its profile at.
//   * DUST is TERRAIN-RELATIVE: fog_common.h admits it only for
//     0 <= y - terrain <= dustMaxH, and dustMaxH is bounded by
//     dustHeight * 1.5 (it is min(simDust*6, dustHeight) scaled by
//     1 + noise*0.5, and the two-octave signed FBM is bounded by 0.825).
//     Terrain in turn is bounded by terrainHeightScale -- the heightmap is
//     normalized to [0,1] and scaled by it, see
//     froxel_sampling.h::sampleTerrainHeightForDust -- so the dust layer can
//     never reach above terrainHeightScale + dustHeight * 1.5 anywhere along
//     any ray. Conservative rather than exact: it is a global bound, not the
//     terrain under this particular ray.
//   * The WIND OVERLAY is likewise terrain-relative, capped at
//     windOverlayHeight.
//
// The union of every medium's ceiling, so the clip stays valid with dust or the
// wind overlay active (which is always: m_dustDensity defaults to non-zero) and
// sky rays do not march kilometers of vacuum to the fog far plane.
float fogMediaCeiling(bool hasWindOverlay)
{
  float ceiling = FROXEL_CONFIG.maxFogHeight * 4.0;

  if(FROXEL_CONFIG.dustDensity >= 0.0001)
    ceiling = max(ceiling, FROXEL_CONFIG.terrainHeightScale + FROXEL_CONFIG.dustHeight * 1.5);

  if(hasWindOverlay)
    ceiling = max(ceiling, FROXEL_CONFIG.terrainHeightScale + FROXEL_CONFIG.windOverlayHeight);

  return ceiling;
}

// Distance along the primary ray the fog extends to: the decoded primary-hit
// distance (0 on a miss), capped at the froxel far plane.
float fogHitDistanceFromGuide(float decodedDist)
{
  return (decodedDist > 0.0) ? min(decodedDist, FROXEL_CONFIG.farPlane) : FROXEL_CONFIG.farPlane;
}

// [start, end] along the ray, in meters, that carries integrable fog.
//
// `fogHitDistance` is the primary hit distance already clamped to the fog far
// plane (sky / miss rays pass the far plane itself).
//
// The clip is to fogMediaCeiling() above: nothing visible is lost, but an
// upward sky ray stops where the media stop instead of marching kilometers of
// vacuum to the far plane.
vec2 fogMarchSegment(vec3 rayOrigin, vec3 rayDirection, float fogHitDistance, bool hasWindOverlay)
{
  float marchStart = 0.0;
  float marchEnd   = fogHitDistance;

  float fogCeiling = fogMediaCeiling(hasWindOverlay);

  if(rayOrigin.y > fogCeiling)
  {
    // Above the media looking up: nothing to integrate. Looking down: skip to
    // where the ray re-enters.
    if(rayDirection.y >= 0.0)
      marchStart = marchEnd;
    else
      marchStart = min((rayOrigin.y - fogCeiling) / (-rayDirection.y), marchEnd);
  }
  if(rayDirection.y > 0.0)
  {
    float tUp = (fogCeiling - rayOrigin.y) / rayDirection.y;
    if(tUp > 0.0)
      marchEnd = min(marchEnd, tUp);
  }

  marchStart = clamp(marchStart, 0.0, fogHitDistance);
  marchEnd   = clamp(marchEnd, marchStart, fogHitDistance);

  return vec2(marchStart, marchEnd);
}

// How much fog a stretch [t0, t1] of the ray holds, in meters of
// ground-equivalent fog.
//
// This is the measure the veil's extinction is a mean over, and it exists
// because raw path length is the WRONG measure. The fog is not homogeneous: its
// density falls as exp(-3y / maxFogHeight) (fog_common.h), so `optical depth /
// meters marched` depends on where the ray happened to stop, and stopping
// distance is exactly what jumps across a silhouette.
//
// A clear-sky ray marching to the 20 km far plane and its neighbor stopping at
// a cloud 2.8 km away integrate essentially the SAME optical depth -- all of it
// lies in the first ~1.5 km -- yet differ 7x in length-normalized extinction.
// Smeared over a veil block by fog_apply's tent and multiplied by each pixel's
// own (correct) length, that step reconstructs a 5-10x too-high transmittance
// along every cloud outline: a bright rim tracing every silhouette.
//
// Normalizing by column mass removes the dependency instead of filtering around
// it: mass saturates once the ray leaves the layer, so the two rays above agree
// to 0.3% and the quantity the tent interpolates is continuous. The same holds,
// harder, for a leaf 5 m away against the sky behind it (~40x in length terms).
//
// The reference altitude is the GROUND, not the camera's: it is the one choice
// that is both endpoint-independent (a reference that moved with the segment
// would put the discontinuity straight back) and bounded, so the stored
// extinction stays around the fog's ground-level extinction whatever the camera
// is doing. That matters because the veil is fp16 -- a camera-referenced measure
// makes a downward ray from an aircraft 1e13 times heavier than the same ray at
// ground level and the quotient underflows to no fog at all.
//
// Altitude is clamped to [0, maxFogHeight*4]: below 0 the density model itself
// pins the profile (max(samplePos.y, 0)), and above the fog ceiling the profile
// is already e^-12 and is held there so that kilometers of empty sky cannot
// drive the measure to zero. Holding it also keeps the DUST layer measurable
// when it sits on terrain far above a shallow fog layer -- dust does not follow
// this profile at all, and without the cap its optical depth would be divided by
// an underflowed mass.
//
// It models the fog's main exponential only, not the height-fog term, the dust
// layer or the density noise. It does not have to be exact: it is a
// normalization, and any residual is absorbed into the stored mean. It only has
// to be CONTINUOUS in the ray's endpoint, which it is.
float fogColumnMass(vec3 rayOrigin, vec3 rayDirection, float t0, float t1)
{
  float len = max(t1 - t0, 0.0);
  if(len <= 0.0)
    return 0.0;

  float maxH = max(FROXEL_CONFIG.maxFogHeight, 1.0);
  float k    = 3.0 / maxH;
  float hCap = maxH * 4.0;
  float fCap = exp(-k * hCap);  // e^-12
  float dy   = rayDirection.y;

  // Horizontal ray: constant integrand, no crossings to find.
  if(abs(dy) < 1e-6)
    return len * exp(-k * clamp(rayOrigin.y, 0.0, hCap));

  // The stretch of [t0, t1] whose altitude lies inside the [0, hCap] band, where
  // the profile actually varies. ds = dh / |dy| there, so the integral of
  // exp(-k h) over it is closed form.
  float tZero = (0.0 - rayOrigin.y) / dy;
  float tCap  = (hCap - rayOrigin.y) / dy;
  float tLo   = min(tZero, tCap);
  float tHi   = max(tZero, tCap);

  float mass   = 0.0;
  float bandLo = max(t0, tLo);
  float bandHi = min(t1, tHi);
  if(bandHi > bandLo)
  {
    float yIn  = rayOrigin.y + dy * bandLo;
    float yOut = rayOrigin.y + dy * bandHi;
    mass += abs(exp(-k * yIn) - exp(-k * yOut)) / (k * abs(dy));
  }

  // What is left is on one side of the band or the other, at a constant clamped
  // factor: 1 below y = 0, fCap above the ceiling. Which end of the t interval
  // is which depends on the sign of dy.
  float loLen = max(0.0, min(t1, tLo) - t0);
  float hiLen = max(0.0, t1 - max(t0, tHi));
  mass += (dy > 0.0) ? (loLen * 1.0 + hiLen * fCap) : (loLen * fCap + hiLen * 1.0);

  return mass;
}

#endif  // FOG_MARCH_SEGMENT_H
