/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// Host-only scene utilities shared by every Scene subsystem (CPU side).
// This header defines the canonical CPU-side `scene::Vertex` layout (aliased
// from the LOD baker so both layers see the same struct), the octahedral
// unit-vector codec used to pack normals into `VertexTexcoordNormal::octantNormal`
// on GPU, and the hashing / portable-path helpers that build the on-disk cache
// keys.  Pure values + inline helpers; no GPU resources live here — those go
// in `scene_dx12.hpp`.

#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include <glm/glm.hpp>
#include <iomanip>
#include <filesystem>
#include <system_error>

// `scene::Vertex` / `BoneWeight` are aliases for the types owned by the LOD
// baker so both layers share a single struct layout; the GPU-side mirror lives
// in `shaders/scene/scene_shaderio.h`.
#include "plant_lod/plant_lod_types.hpp"

namespace scene {

// Octahedron normal codec: pack a unit vector into 32 bits (two int16s) and
// recover it.  The `~0u` and `~0x1u` values are sentinels for invalid /
// edge-case directions so callers can detect a degenerate normal at decode
// time.  Reference: Engelhardt & Dachsbacher, "Octahedron Environment Maps".
// Must round-trip with the HLSL implementation in the shaders that consume
// `VertexTexcoordNormal::octantNormal`.
inline uint32_t compress_unit_vec(const glm::vec3& nv)
{
  if((nv.x < std::numeric_limits<float>::max()) && !glm::isinf(nv.x))
  {
    const float d = 32767.0f / (std::abs(nv.x) + std::abs(nv.y) + std::abs(nv.z));
    int32_t     x = int32_t(glm::roundEven(nv.x * d));
    int32_t     y = int32_t(glm::roundEven(nv.y * d));

    if(nv.z < 0.0f)
    {
      const int32_t maskx = x >> 31;
      const int32_t masky = y >> 31;
      const int32_t tmp   = 32767 + maskx + masky;
      const int32_t tmpx  = x;
      x                   = (tmp - (y ^ masky)) ^ maskx;
      y                   = (tmp - (tmpx ^ maskx)) ^ masky;
    }

    uint32_t packed = (uint32_t(y + 32767) << 16) | uint32_t(x + 32767);
    if(packed == ~0u)
      return ~0x1u;
    return packed;
  }
  else
  {
    return ~0u;
  }
}

// Linearly maps a 16-bit signed quantized value in [-32767, 32767] to [-1, 1].
inline float short_to_floatm11(const int32_t v)
{
  return (v >= 0) ? (glm::uintBitsToFloat(0x3F800000u | (uint32_t(v) << 8)) - 1.0f) :
                    (glm::uintBitsToFloat((0x80000000u | 0x3F800000u) | (uint32_t(-v) << 8)) + 1.0f);
}

inline glm::vec3 decompress_unit_vec(uint32_t packed)
{
  if(packed != ~0u)  // ~0u is the invalid-direction sentinel from compress_unit_vec
  {
    int32_t x = int32_t(packed & 0xFFFFu) - 32767;
    int32_t y = int32_t(packed >> 16) - 32767;

    const int32_t maskx = x >> 31;
    const int32_t masky = y >> 31;
    const int32_t tmp0  = 32767 + maskx + masky;
    const int32_t ymask = y ^ masky;
    const int32_t tmp1  = tmp0 - (x ^ maskx);
    const int32_t z     = tmp1 - ymask;
    float         zf;
    if(z < 0)
    {
      x  = (tmp0 - ymask) ^ maskx;
      y  = tmp1 ^ masky;
      zf = glm::uintBitsToFloat((0x80000000u | 0x3F800000u) | (uint32_t(-z) << 8)) + 1.0f;
    }
    else
    {
      zf = glm::uintBitsToFloat(0x3F800000u | (uint32_t(z) << 8)) - 1.0f;
    }

    return glm::normalize(glm::vec3(short_to_floatm11(x), short_to_floatm11(y), zf));
  }
  else
  {
    return glm::vec3(std::numeric_limits<float>::max());
  }
}

// Aliases for the LOD baker's vertex types: `scene::` and `plant_lod::` name
// the same structs.
using BoneWeight = plant_lod::BoneWeight;
using Vertex     = plant_lod::Vertex;

template <typename T>
inline std::string toHexString(const T& obj)
{
  static_assert(std::is_trivially_copyable<T>::value, "toHexString requires a trivially copyable type (unless specialized).");

  const unsigned char* bytes = reinterpret_cast<const unsigned char*>(&obj);
  std::ostringstream   oss;
  oss << std::hex << std::setfill('0');
  for(size_t i = 0; i < sizeof(T); ++i)
  {
    oss << std::setw(2) << static_cast<int32_t>(bytes[i]);
  }
  return oss.str();
}

inline std::string computeHash(const std::string& input)
{
  std::hash<std::string> hasher;
  std::size_t            hashValue = hasher(input);

  std::stringstream ss;
  ss << std::hex << std::setfill('0');
  ss << std::setw(16) << hashValue;
  return ss.str();
}

// ASCII lower-casing for the case-insensitive comparisons of config keys,
// file extensions and material names throughout the loaders.
inline std::string toLowerCopy(std::string s)
{
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
  return s;
}

// Inserts `suffix` before the file extension ("cache.bin" + "_omm" gives
// "cache_omm.bin"), or appends it when there is none. Derives the names of the
// side-car files that accompany a cache file.
inline std::string appendFileSuffix(const std::string& filename, const std::string& suffix)
{
  const size_t dot = filename.find_last_of('.');
  if(dot == std::string::npos)
    return filename + suffix;
  return filename.substr(0, dot) + suffix + filename.substr(dot);
}

// Cache keys hash the asset paths that feed a bake, and those paths arrive fully
// resolved. Hashing them raw ties every key to wherever the content happens to
// sit on disk, while only the layout *inside* a content pack influences the bake.
// Paths are therefore hashed relative to the config file.
//
// The base is the .nvforest's own directory. It stays empty for a bare
// --biome / --terrain run, which has no config file to be relative to.
namespace detail {
inline std::filesystem::path& assetPathHashBase()
{
  static std::filesystem::path base;
  return base;
}
}  // namespace detail

inline void setAssetPathHashBase(const std::filesystem::path& base)
{
  detail::assetPathHashBase() = base;
}

// Relative to the base when the path lives under it, absolute otherwise: a path
// outside the pack has nothing else to make it unique. Always '/'-separated, so
// a config authored with either separator yields the same key.
inline std::string hashPath(const std::string& path)
{
  const std::filesystem::path& base = detail::assetPathHashBase();
  if(base.empty() || path.empty())
  {
    return path;
  }

  // relative() consults the filesystem, hence the error_code overload: a path that
  // does not resolve on disk degrades to the absolute form instead of throwing mid-load.
  const std::filesystem::path absolute(path);
  std::error_code             ec;
  std::filesystem::path       rel = std::filesystem::relative(absolute, base, ec);
  if(ec || rel.empty())
  {
    rel = absolute.lexically_relative(base);
  }

  // No common root, or a leading ".." for an asset outside the pack: neither is a
  // stable key.
  if(rel.empty() || rel.begin()->string() == "..")
  {
    return path;
  }
  return rel.generic_string();
}

// Form in which asset paths are written to the on-disk caches: relative to the
// .nvforest directory when the asset lives inside the pack (same rule as
// hashPath), absolute otherwise.  This is what lets a pack -- config, assets
// and cache folder -- be moved or copied to another machine and still load
// from its cache instead of failing on the authoring machine's paths.
inline std::string toPortableAssetPath(const std::string& path)
{
  return hashPath(path);
}

// Inverse of toPortableAssetPath(): re-anchors a relative path read from a
// cache at the current .nvforest directory.  Absolute paths (assets outside
// the pack, or caches written by a config-less --biome/--terrain run) pass
// through unchanged.
inline std::string fromPortableAssetPath(const std::string& stored)
{
  const std::filesystem::path& base = detail::assetPathHashBase();
  if(base.empty() || stored.empty())
  {
    return stored;
  }
  const std::filesystem::path p(stored);
  if(p.is_absolute())
  {
    return stored;
  }
  return (base / p).lexically_normal().string();
}

inline std::vector<std::string> toPortableAssetPaths(const std::vector<std::string>& paths)
{
  std::vector<std::string> out;
  out.reserve(paths.size());
  for(const std::string& p : paths)
    out.push_back(toPortableAssetPath(p));
  return out;
}

inline void resolvePortableAssetPaths(std::vector<std::string>& paths)
{
  for(std::string& p : paths)
    p = fromPortableAssetPath(p);
}

}  // namespace scene
