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

// shaders/ root utility header.
//
// Lives at shaders/ root (not in a module subfolder) because every per-module
// shader I/O header pulls it in to declare the buffer-reference types that
// have to match bit-for-bit between C++ and HLSL. It belongs to no single
// module.
//
// Include semantics: the build adds `-I${shaders}` to both the C++ compiler
// and the runtime dxc compiler, so any module shader (or host C++ unit) can
// pull this in by bare name:
//     #include "shaderio_core.h"
// Subfolder-prefixed includes are reserved for module headers.
//
// Contents:
//   - SHIO_BUFFER_REF / SHIO_BUFFER_REF_DECLARE[_ARRAY|_SIZE]: the C++/HLSL
//     bridging macros used by every shaderio header. A buffer reference is a
//     64-bit shader address on both sides (docs/DX12_PORTING_GUIDE.md §2);
//     the C++ branch emits static_asserts on alignment/size, the HLSL branch
//     declares the element type alias the access wrappers use.
//   - Common buffer-reference array typedefs (uint32s_in, uint64s_inout,
//     vec3s_inout, ...) plus DispatchIndirectCommand.
//   - BUFFER_REF_DECL plus U32Buffer / U64Buffer / F32Buffer, and
//     the SHIO_* access wrappers every shader uses to dereference buffer
//     references.
#ifndef SHADERIO_CORE_H
#define SHADERIO_CORE_H

#ifndef SUBGROUP_SIZE
#define SUBGROUP_SIZE 32
#endif

#ifdef __cplusplus
using namespace glm;
#define SHIO_BUFFER_REF(refname) uint64_t

#define SHIO_BUFFER_REF_DECLARE(refname, typ, keywords, alignment)                                                     \
  static_assert(alignof(typ) == alignment || (alignment > alignof(typ) && ((alignment % alignof(typ)) == 0)),          \
                "Alignment incompatible: " #refname)

#define SHIO_BUFFER_REF_DECLARE_ARRAY(refname, typ, keywords, alignment)                                               \
  static_assert(alignof(typ) == alignment || (alignment > alignof(typ) && ((alignment % alignof(typ)) == 0)),          \
                "Alignment incompatible: " #refname)

#define SHIO_BUFFER_REF_DECLARE_SIZE(sizename, typ, size)                                                              \
  static_assert(sizeof(typ) == size_t(size), "shader vs C++ size mismatch: " #typ)

#else  // HLSL

#include "glsl_compat.h"

// A reference is the 64-bit shader address itself.
#define SHIO_BUFFER_REF(refname) uint64_t

// Declares the element type of a reference: `refname##_t` is `typ`, so the
// access wrappers below can load it. `keywords` (readonly / coherent) are
// dropped; a shader that needs cross-group coherence defines
// ADDR_GLOBALLY_COHERENT before including glsl_compat.h.
#define SHIO_BUFFER_REF_DECLARE(refname, typ, keywords, alignment) typedef typ refname##_t
#define SHIO_BUFFER_REF_DECLARE_ARRAY(refname, typ, keywords, alignment) typedef typ refname##_t
#define SHIO_BUFFER_REF_DECLARE_SIZE(sizename, typ, size) static const uint32_t sizename = size

#endif

SHIO_BUFFER_REF_DECLARE_ARRAY(uint32s_in, uint32_t, readonly, 4);
SHIO_BUFFER_REF_DECLARE_ARRAY(uint32s_inout, uint32_t, , 4);
SHIO_BUFFER_REF_DECLARE_ARRAY(uint64s_in, uint64_t, readonly, 8);
SHIO_BUFFER_REF_DECLARE_ARRAY(uint64s_inout, uint64_t, , 8);
SHIO_BUFFER_REF_DECLARE_ARRAY(vec3s_inout, vec3, , 4);

struct DispatchIndirectCommand
{
  uint32_t gridX;
  uint32_t gridY;
  uint32_t gridZ;
};

// Buffer-reference helpers consumed by virtually every shader I/O header.

#ifdef __cplusplus
#define BUFFER_REF_DECL(_type)
#else
#define BUFFER_REF_DECL(_type) typedef _type _type##Buffer_t
#endif

#ifndef __cplusplus

BUFFER_REF_DECL(uint32_t);

typedef uint32_t U32Buffer_t;
typedef uint64_t U64Buffer_t;
typedef float    F32Buffer_t;

// -----------------------------------------------------------------------------
// Buffer access wrappers.
//
// Keep shader call sites on these forms instead of spelling raw heap
// accesses, so the expansion can be changed in one place. Raw buffers need
// separate load and store forms, so every wrapper exists twice.
//
// SHIO_LOAD / SHIO_STORE are the single wrappers for buffer-reference array
// indexing. Pass the generated buffer reference type:
//   BUFFER_REF_DECL(T) -> SHIO_LOAD(TBuffer, ref, idx) / SHIO_STORE(TBuffer, ref, idx, v)
//   SHIO_BUFFER_REF_DECLARE_ARRAY(refname, T, ...) -> SHIO_LOAD(refname, ref, idx)
//
// SHIO_BUFFER_REF fields inside structs are plain addresses and use:
//   SHIO_REF_LOAD(T, typed_ref, idx) / SHIO_REF_STORE(T, typed_ref, idx, v)
//
// Address helpers keep byte-offset math in one place for code that must pass
// subranges to APIs or other shader records.
// -----------------------------------------------------------------------------

#define SHIO_LOAD(_refname, _ref, _idx) addrLoad<_refname##_t>((_ref), (_idx))
#define SHIO_STORE(_refname, _ref, _idx, _val) addrStore<_refname##_t>((_ref), (_idx), (_val))
// Single struct behind a reference (SHIO_BUFFER_REF_DECLARE, non-array).
#define SHIO_FIELD_LOAD(_refname, _ref) addrLoad<_refname##_t>((_ref))
// Reads one member of a struct behind a reference without loading the whole
// struct; `_memberOffset` is a *_OFFSET constant declared next to the struct.
#define SHIO_MEMBER_LOAD(_type, _ref, _memberOffset) addrLoadAt<_type>((_ref), (_memberOffset))
#define SHIO_MEMBER_STORE(_type, _ref, _memberOffset, _val) addrStoreAt<_type>((_ref), (_memberOffset), (_val))

#define SHIO_REF_LOAD(_type, _typed_ref, _idx) addrLoad<_type>((_typed_ref), (_idx))
#define SHIO_REF_STORE(_type, _typed_ref, _idx, _val) addrStore<_type>((_typed_ref), (_idx), (_val))

#define SHIO_ADDR_OFFSET(_addr, _byte_offset) ((_addr) + uint64_t(_byte_offset))
#define SHIO_ELEM_ADDR(_type, _addr, _idx) addrElem(_type, (_addr), (_idx))

#endif  // !__cplusplus

#endif  // SHADERIO_CORE_H
