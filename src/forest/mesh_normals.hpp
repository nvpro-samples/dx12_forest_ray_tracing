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

// mesh_normals.hpp --- shading-normal derivation for the SpeedTree XML importer.
//
// SpeedTree XML never carries vertex normals, so the shading normals are derived
// from topology at load time.  The naive derivation has a defect that shows up
// on every branch and trunk -- see unifyNormalsAcrossSplitVertices.
//
// Header-only and glm-only on purpose: no dependency on the plant / geometry
// types or tinyxml2.

#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

#include <glm/glm.hpp>

namespace forestgen {

// Default smoothing angle for unifyNormalsAcrossSplitVertices.  A tube loop seam
// disagrees by the tube's facet angle (45 degrees for 8 sides, 60 for 6) while a
// cylinder cap meets its wall at 90, so the threshold must sit between the two;
// 60 clears the dominant 8-sided seams at essentially no cost to hard edges and
// higher values start rounding cap edges off.
inline constexpr float kDefaultNormalSeamAngleDegrees = 60.0f;

namespace detail {

// Exact float bits, with -0.0 collapsed onto 0.0 so the two compare equal.
inline uint32_t positionBits(float f)
{
  if(f == 0.0f)
    f = 0.0f;
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

struct PositionKey
{
  uint32_t x{0}, y{0}, z{0};
  bool     operator==(const PositionKey& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct PositionKeyHash
{
  size_t operator()(const PositionKey& k) const noexcept
  {
    auto mix = [](uint64_t seed, uint64_t value) {
      return seed ^ (value + 0x9e3779b97f4a7c15ull + (seed << 6) + (seed >> 2));
    };
    return size_t(mix(mix(k.x, k.y), k.z));
  }
};

// Reads a position out of an interleaved vertex array.
inline const glm::vec3& positionAt(const glm::vec3* positions, size_t strideBytes, size_t index)
{
  return *reinterpret_cast<const glm::vec3*>(reinterpret_cast<const uint8_t*>(positions) + strideBytes * index);
}

}  // namespace detail

// Smooth normals derived from mesh topology: every vertex takes the average of
// the face normals of the triangles referencing it.
//
// `positions` points at the first position of an interleaved vertex array with
// `positionStrideBytes` between consecutive vertices; `normals` is a tightly
// packed array of `vertexCount` entries and is fully overwritten.  Vertices no
// triangle touches (or whose faces cancel out exactly) come out as +Y so the
// caller never has to encode a zero-length normal.
//
// Face normals are normalized before accumulation, so this is unweighted rather
// than area-weighted -- a sliver counts as much as a large face.
inline void computeSmoothNormals(const glm::vec3*  positions,
                                 size_t            positionStrideBytes,
                                 const glm::uvec3* triangles,
                                 size_t            triangleCount,
                                 glm::vec3*        normals,
                                 size_t            vertexCount)
{
  for(size_t k = 0; k < vertexCount; ++k)
    normals[k] = glm::vec3(0.f);

  for(size_t k = 0; k < triangleCount; ++k)
  {
    const uint32_t v0 = triangles[k][0];
    const uint32_t v1 = triangles[k][1];
    const uint32_t v2 = triangles[k][2];
    if(v0 >= vertexCount || v1 >= vertexCount || v2 >= vertexCount)
      continue;

    const glm::vec3& p0 = detail::positionAt(positions, positionStrideBytes, v0);
    const glm::vec3& p1 = detail::positionAt(positions, positionStrideBytes, v1);
    const glm::vec3& p2 = detail::positionAt(positions, positionStrideBytes, v2);

    const glm::vec3 n = glm::normalize(glm::cross(p1 - p0, p2 - p0));
    if(!std::isnan(n.x + n.y + n.z))
    {
      normals[v0] += n;
      normals[v1] += n;
      normals[v2] += n;
    }
  }

  for(size_t k = 0; k < vertexCount; ++k)
  {
    if(normals[k] == glm::vec3(0.f))
      normals[k].y = 1.f;
    normals[k] = glm::normalize(normals[k]);
  }
}

// Average the shading normals of vertices that share a position but stay split
// for their UVs (the seam of a branch tube's UV wrap); otherwise each copy sees
// only its own side's faces and the seam shades as a crease.
//
// Normals more than `maxAngleDegrees` apart are kept as a hard edge (cylinder
// caps); 0 disables the pass.  Grouping uses exact position bits, since split
// copies come from one source vertex and are bit-identical.
//
// `normals` holds `vertexCount` unit vectors, rewritten in place; pass a single
// geometry only.  Returns the number of positions whose normals changed.
inline size_t unifyNormalsAcrossSplitVertices(const glm::vec3* positions,
                                              size_t           positionStrideBytes,
                                              glm::vec3*       normals,
                                              size_t           vertexCount,
                                              float            maxAngleDegrees = kDefaultNormalSeamAngleDegrees)
{
  if(vertexCount == 0 || maxAngleDegrees <= 0.0f)
    return 0;

  const float cosThreshold = std::cos(glm::radians(maxAngleDegrees));

  std::unordered_map<detail::PositionKey, std::vector<uint32_t>, detail::PositionKeyHash> groups;
  groups.reserve(vertexCount);
  for(uint32_t v = 0; v < uint32_t(vertexCount); ++v)
  {
    const glm::vec3& p = detail::positionAt(positions, positionStrideBytes, v);
    groups[{detail::positionBits(p.x), detail::positionBits(p.y), detail::positionBits(p.z)}].push_back(v);
  }

  size_t                 unified = 0;
  std::vector<glm::vec3> original;
  for(const auto& entry : groups)
  {
    const std::vector<uint32_t>& members = entry.second;
    if(members.size() < 2)
      continue;

    // Snapshot first: every member averages against the incoming normals, not
    // against normals a previous member already rewrote.  Reading the live
    // array would make the outcome depend on iteration order.
    original.clear();
    for(uint32_t v : members)
      original.push_back(normals[v]);

    bool changed = false;
    for(size_t i = 0; i < members.size(); ++i)
    {
      glm::vec3 sum(0.0f);
      size_t    folded = 0;
      for(size_t j = 0; j < members.size(); ++j)
      {
        // Only fold in normals on the same side of the surface.  A genuine hard
        // edge exceeds the threshold and keeps its own normal.
        if(glm::dot(original[i], original[j]) >= cosThreshold)
        {
          sum += original[j];
          folded++;
        }
      }

      if(folded < 2)
        continue;  // nothing but itself was compatible

      const float len = glm::length(sum);
      if(len > 1e-12f)
      {
        normals[members[i]] = sum / len;
        changed             = true;
      }
    }

    if(changed)
      unified++;
  }

  return unified;
}

// Convenience wrapper: derive smooth normals, then immediately reconcile the
// ones that were split across a UV seam.  This is the derivation the SpeedTree
// XML importer uses, as the format carries no authored normals.
inline void computeSmoothNormalsUnified(const glm::vec3*  positions,
                                        size_t            positionStrideBytes,
                                        const glm::uvec3* triangles,
                                        size_t            triangleCount,
                                        glm::vec3*        normals,
                                        size_t            vertexCount,
                                        float             maxAngleDegrees = kDefaultNormalSeamAngleDegrees)
{
  computeSmoothNormals(positions, positionStrideBytes, triangles, triangleCount, normals, vertexCount);
  unifyNormalsAcrossSplitVertices(positions, positionStrideBytes, normals, vertexCount, maxAngleDegrees);
}

}  // namespace forestgen
