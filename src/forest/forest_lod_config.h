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

// forest_lod_config.h --- LOD distance / memory cost constants used by the baker
// and the runtime LOD selection.  Two groups of values live here:
//
//   1. getLodDistanceFactor : converts a screen-space pixel error budget into an
//      object-space distance threshold.  Driven by the reference viewport height
//      so LOD distances stay stable under window resizes.  Used by
//      plant_lod_bake.cpp's LOD error -> distance conversions, by
//      ForestDx12::computeGroupAabbs (forest_dx12_init.cpp) for the heightmap start
//      distance, and by Renderer (renderer.cpp) to rescale
//      lodSwitchDistanceFactor for the live viewport height and FOV.
//
//   2. averageXxxSizeInBytes : empirical cost-model coefficients (linear-regressed
//      against measured BLAS / CLAS / CBLAS / OMM allocations of a representative
//      forest) that the estimateXxx functions in plant_lod_bake.cpp combine to
//      compare candidate LOD solutions during createInstancesLods.  They are NOT
//      exact; they reflect the median driver allocation overhead.  Refit them
//      when the driver or acceleration-structure layout changes, with the
//      calibration loggers in forest_dx12_clusters.cpp and forest_dx12_init.cpp.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <glm/gtc/constants.hpp>

// Default vertical FOV for getLodDistanceFactor when the caller has none.
const float referenceViewportVerticalFov = (60.f / 180.f) * glm::pi<float>();

// Lower FOV clamp (degrees) for getLodDistanceFactor; deliberately well above
// nvutils::CameraConstants::MIN_FOV.
const float minLodVerticalFovDegrees = 3.f;

// Returns units of distance per unit of error, with the specified maximum error in screen pixels.
// referenceViewportHeightInPixels caps the effective viewport height for LOD decisions.
// When viewportHeightInPixels is 0 (default), the reference height is used directly.
inline float getLodDistanceFactor(float    errorThresholdInPixels,
                                  float    referenceViewportHeightInPixels,
                                  uint32_t viewportHeightInPixels = 0,
                                  float    viewportVerticalFov    = referenceViewportVerticalFov)
{
  if(viewportHeightInPixels == 0)
    viewportHeightInPixels = uint32_t(referenceViewportHeightInPixels);
  viewportHeightInPixels = std::min(uint32_t(referenceViewportHeightInPixels), viewportHeightInPixels);
  // The baker passes FOVs that never went through the camera manipulator's
  // clamp.  The factor grows as 1/tan(fov/2), so a sub-degree FOV would promote
  // the whole map to its finest LOD.
  viewportVerticalFov = std::clamp(viewportVerticalFov, minLodVerticalFovDegrees / 180.f * glm::pi<float>(),
                                   (179.f / 180.f) * glm::pi<float>());
  return viewportHeightInPixels / (2 * tanf(viewportVerticalFov / 2.f) * errorThresholdInPixels);
}

// When true, bake OMMs directly from source geometry (pending OMM baking geometry left empty; sourceGeometryIndices set to source).
// When false, create simplified geometry, bake OMMs from it, and store it as pending OMM baking geometry (sourceGeometryIndices set at commit).
const bool lodOmmBakeFromSource = false;

// Opacity is supersampled relative to shading micro triangles (fragments): each
// fragment keeps its 4^level opacity samples in one 32-bit mask
// (OMMLOD_MAX_SUPERSAMPLE_SUBDIVISION_LEVEL), so this cannot exceed 2.
const uint32_t lodOmmOpacitySuperSampleSubdivisionLevel = 2;

// Empirical bytes (PTLAS + meta data + etc) per instance.
const size_t averageElementSizeInBytes = 556;

// Empirical bytes in CBLAS per CLAS
const size_t averageClasPrimitiveSizeInBytes = 166;

// Empirical (linear regression) overhead per blas.
const size_t averageBlasHeaderSizeInBytes  = 384;
const size_t averageCblasHeaderSizeInBytes = 1024;

// Empirical (linear regression) bytes per triangle, including uvs, normals, material ids.
const size_t averageBlasTriangleSizeInBytes = 40;
const size_t averageBlasVertexSizeInBytes   = 8;

const size_t averageClasTriangleSizeInBytes = 42;
const size_t averageClasVertexSizeInBytes   = 0;

// Empirical (linear regression) bytes per triangle with OMM, including material ids
// OMM triangles have no normals and uvs, but also no vertex reuse.
const size_t averageBlasOmmTriangleSizeInBytes = 0;
const size_t averageBlasOmmVertexSizeInBytes   = 22;

const size_t averageClasOmmTriangleSizeInBytes = 62;
const size_t averageClasOmmVertexSizeInBytes   = 0;

// Empirical average triangles per clas.
const size_t averageTrianglesPerClas = 62;

// Empirical average bytes per micro triangle (1 shading micro triangle + supersampled opacity micro triangles).
const double averageShadingMicroTriangleSizeInBytes = 4.0;

// Empirical constant bytes overhead per micromap.
const size_t ommHeaderSizeInBytes = 28u;
