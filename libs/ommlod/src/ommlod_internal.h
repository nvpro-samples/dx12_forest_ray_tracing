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

/*
 * PRIVATE HEADER for the library's .cpp files.  In the CMake build it is not
 * on the public include path (`target_include_directories(ommlod PRIVATE
 * src)` in libs/ommlod/CMakeLists.txt); a build that compiles the .cpp
 * files from its own wrapper translation units exposes src/ to them, but
 * consumers still use only the headers under include/.
 *
 * Contents:
 *   - `ommlod::allocArray<T>` / `ommlod::freeArray<T>`: the
 *     `std::malloc`/`std::free` helpers used to populate the pointer
 *     fields of `ommlod_OmmResult` and any other heap arrays the
 *     library returns to the caller.  There is deliberately no
 *     allocator hook (see the memory-ownership note in `ommlod.h`).
 *   - `ommlod::compressUnitVec` / `ommlod::decompressUnitVec`:
 *     32767-quantized octant-encoded normal packing, used for the
 *     per-vertex normals of the proxy mesh.  The bake shader has a
 *     parametric port (`compressUnitVecBits`).
 *   - `ommlod::resolveCollapseChains`: the collapse forest walk of the
 *     simplifier (ommlod_simplifier.cpp).
 */

#ifndef OMMLOD_INTERNAL_H_
#define OMMLOD_INTERNAL_H_

#include "ommlod.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cassert>
#include <cmath>

namespace ommlod {

/* ---- Heap helpers ----

   The library uses the C runtime heap (malloc/free) directly.  All pointer
   fields in caller-visible `ommlod_OmmResult` are allocated here and must
   be released via ommlod_destroyOmmResult.  Opaque handles (Simplifier /
   BoneMergeSchedule) are allocated with `new` / `delete` inside their .cpp
   files, which is fine because they are never freed across DLL boundaries
   (C API with pointer handles; callers only pass them back into ommlod_*).

   `allocArray<T>(0)` returning nullptr matters: it lets the caller treat
   "empty" the same as "missing" without a special case downstream, and
   `freeArray` is a no-op on nullptr so `destroy*` paths can blanket-free
   every member without per-field guards.  A count whose byte size overflows
   size_t also returns nullptr, like any other allocation failure. */

template <typename T>
inline T* allocArray(size_t count)
{
  if(count == 0 || count > SIZE_MAX / sizeof(T))
    return nullptr;
  return static_cast<T*>(std::malloc(count * sizeof(T)));
}

template <typename T>
inline void freeArray(T*& ptr)
{
  if(ptr)
  {
    std::free(ptr);
    ptr = nullptr;
  }
}

/* ---- Octant normal compression ----
 *
 * Pack a unit vector into a single 32-bit value via octant encoding,
 * 16 bits per component (32767 quantization steps).  Returns ~0u, the
 * "invalid" sentinel, for NaN/inf/zero input; real directions never encode to it.
 * The shader-side `compressUnitVecBits` is the parametric counterpart;
 * keep both in sync if either is touched.
 */

inline uint32_t compressUnitVec(float nx, float ny, float nz)
{
  const float sum = std::abs(nx) + std::abs(ny) + std::abs(nz);
  // NaN or infinite components make the sum non-finite; a zero vector has no
  // direction.  Both map to the invalid sentinel.
  if(sum > 0.0f && std::isfinite(sum))
  {
    const float d = 32767.0f / sum;
    int32_t     x = static_cast<int32_t>(std::nearbyint(nx * d));
    int32_t     y = static_cast<int32_t>(std::nearbyint(ny * d));

    if(nz < 0.0f)
    {
      const int32_t maskx = x >> 31;
      const int32_t masky = y >> 31;
      const int32_t tmp   = 32767 + maskx + masky;
      const int32_t tmpx  = x;
      x                   = (tmp - (y ^ masky)) ^ maskx;
      y                   = (tmp - (tmpx ^ maskx)) ^ masky;
    }

    return (static_cast<uint32_t>(y + 32767) << 16) | static_cast<uint32_t>(x + 32767);
  }
  return ~0u;
}

/* Inverse of compressUnitVec: decode an octant-encoded unit vector. */
inline void decompressUnitVec(uint32_t packed, float& nx, float& ny, float& nz)
{
  if(packed == ~0u)
  {
    nx = 0.f;
    ny = 1.f;
    nz = 0.f;
    return;
  }
  int32_t x = static_cast<int32_t>(packed & 0xFFFFu) - 32767;
  int32_t y = static_cast<int32_t>(packed >> 16) - 32767;
  int32_t z = 32767 - std::abs(x) - std::abs(y);
  if(z < 0)
  {
    int32_t signx = (x >= 0) ? 1 : -1;
    int32_t signy = (y >= 0) ? 1 : -1;
    int32_t tx    = signx * (32767 - std::abs(y));
    int32_t ty    = signy * (32767 - std::abs(x));
    x             = tx;
    y             = ty;
  }
  nx           = static_cast<float>(x);
  ny           = static_cast<float>(y);
  nz           = static_cast<float>(z);
  float invLen = 1.f / std::sqrt(nx * nx + ny * ny + nz * nz);
  nx *= invLen;
  ny *= invLen;
  nz *= invLen;
}

/* ---- Simplifier collapse chains ---- */

/* The vertex a vertex collapses onto (itself when it never collapses) and the
   error of that collapse. */
struct VertexCollapseRemap
{
  float    error;
  uint32_t target;
};

/* Where a vertex's collapse chain ends (`root`) and how many collapses lead
   there (`depth`, 0 for a root). */
struct VertexInfo
{
  uint32_t root;
  uint32_t depth;
};

/* Fill vertexInfo[vertexCount] from the collapse targets; false when the
   targets form a cycle.  May throw std::bad_alloc. */
bool resolveCollapseChains(const VertexCollapseRemap* vertexRemap, size_t vertexCount, VertexInfo* vertexInfo);

}  // namespace ommlod

#endif /* OMMLOD_INTERNAL_H_ */
