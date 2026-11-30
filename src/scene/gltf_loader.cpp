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

#include "gltf_loader.hpp"
#include "accel_buildinfo.hpp"  // buildTriangleBlas.
#include "nvutils/file_operations.hpp"
#include "nvutils/logger.hpp"
#include "shaders/scene/scene_shaderio.h"
#include "nvpro/dh_scn_desc.h"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>

#define TINYGLTF_NO_STB_IMAGE_WRITE
#define TINYGLTF_NO_EXTERNAL_IMAGE
#include <tinygltf/tiny_gltf.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <limits>
#include <system_error>

namespace {

// True for a ".glb" extension in any case. tinygltf has separate entry points
// for binary and ASCII files and rejects the wrong one rather than detecting.
bool isGlbPath(const std::string& filePath)
{
  std::string ext = std::filesystem::path(filePath).extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
  return ext == ".glb";
}

// Node transforms are stored as doubles by tinygltf and narrowed for GPU geometry.
bool fitsFiniteFloats(const std::vector<double>& values)
{
  for(double value : values)
  {
    if(!std::isfinite(value) || std::abs(value) > double(std::numeric_limits<float>::max()))
      return false;
  }
  return true;
}

// Convert a tinygltf node's local transform (matrix-form *or* T/R/S
// triple) into a glm::mat4. GLTF stores quaternions as (x, y, z, w)
// but glm::quat is constructed (w, x, y, z) — the explicit reorder
// below is load-bearing.
glm::mat4 computeNodeLocalTransform(const tinygltf::Node& node)
{
  glm::mat4 transform(1.0f);

  if(node.matrix.size() == 16)
  {
    for(int32_t i = 0; i < 4; ++i)
      for(int32_t j = 0; j < 4; ++j)
        transform[i][j] = static_cast<float>(node.matrix[i * 4 + j]);
  }
  else
  {
    glm::mat4 T(1.0f), R(1.0f), S(1.0f);

    if(node.translation.size() == 3)
    {
      T = glm::translate(glm::mat4(1.0f),
                         glm::vec3(static_cast<float>(node.translation[0]), static_cast<float>(node.translation[1]),
                                   static_cast<float>(node.translation[2])));
    }

    if(node.rotation.size() == 4)
    {
      glm::quat q(static_cast<float>(node.rotation[3]), static_cast<float>(node.rotation[0]),
                  static_cast<float>(node.rotation[1]), static_cast<float>(node.rotation[2]));
      R = glm::mat4_cast(q);
    }

    if(node.scale.size() == 3)
    {
      S = glm::scale(glm::mat4(1.0f), glm::vec3(static_cast<float>(node.scale[0]), static_cast<float>(node.scale[1]),
                                                static_cast<float>(node.scale[2])));
    }

    transform = T * R * S;
  }

  return transform;
}

// Recursive depth-first walk over GLTF node children. Reads
// `model.nodes` for parent->child edges and per-node TRS data; writes
// the resolved world matrix into `nodeWorldTransforms[nodeIdx]` and
// flips `nodeTransformComputed[nodeIdx]` to true, then recurses on
// `node.children` so a single root call covers the whole subtree.
glm::mat4 computeNodeWorldTransform(int32_t                 nodeIdx,
                                    const glm::mat4&        parentTransform,
                                    const tinygltf::Model&  model,
                                    std::vector<glm::mat4>& nodeWorldTransforms,
                                    std::vector<bool>&      nodeTransformComputed)
{
  if(nodeIdx < 0 || nodeIdx >= static_cast<int32_t>(model.nodes.size()))
    return parentTransform;

  // Cycle / shared-child guard: a well-formed glTF is a strict tree so each
  // node is reached once and this never fires, but a malformed cyclic graph
  // would otherwise recurse until the stack overflows.
  if(nodeTransformComputed[nodeIdx])
    return nodeWorldTransforms[nodeIdx];

  const tinygltf::Node& node           = model.nodes[nodeIdx];
  glm::mat4             localTransform = computeNodeLocalTransform(node);
  glm::mat4             worldTransform = parentTransform * localTransform;

  nodeWorldTransforms[nodeIdx]   = worldTransform;
  nodeTransformComputed[nodeIdx] = true;

  for(int32_t childIdx : node.children)
  {
    computeNodeWorldTransform(childIdx, worldTransform, model, nodeWorldTransforms, nodeTransformComputed);
  }

  return worldTransform;
}

// Attribute decoders append transformed values to the matching MeshData arrays.

// A dense accessor resolved to host memory: element 0, the stride between
// elements and the element count, all checked against the backing buffer.
struct AccessorView
{
  const uint8_t* data   = nullptr;
  size_t         stride = 0;
  size_t         count  = 0;
};

// Resolve a dense accessor with the requested type, aligned components and a bounded byte span.
// Sparse storage is unsupported; `what` names the attribute in diagnostics.
bool resolveAccessor(const tinygltf::Model&     model,
                     int                        accessorIndex,
                     int                        expectedType,
                     std::initializer_list<int> allowedComponentTypes,
                     const char*                what,
                     const std::string&         meshName,
                     AccessorView&              view)
{
  if(accessorIndex < 0 || accessorIndex >= static_cast<int>(model.accessors.size()))
  {
    LOGE("GltfLoader: %s: %s accessor index %d out of range\n", meshName.c_str(), what, accessorIndex);
    return false;
  }
  const tinygltf::Accessor& accessor = model.accessors[accessorIndex];
  if(accessor.sparse.isSparse)
  {
    LOGE("GltfLoader: %s: %s uses a sparse accessor, which this loader does not support\n", meshName.c_str(), what);
    return false;
  }
  if(accessor.bufferView < 0)
  {
    LOGE("GltfLoader: %s: %s has no buffer view (zero-filled accessor), which this loader does not support\n",
         meshName.c_str(), what);
    return false;
  }
  if(accessor.type != expectedType)
  {
    LOGE("GltfLoader: %s: %s has element type %d, expected %d\n", meshName.c_str(), what, accessor.type, expectedType);
    return false;
  }
  if(std::find(allowedComponentTypes.begin(), allowedComponentTypes.end(), accessor.componentType)
     == allowedComponentTypes.end())
  {
    LOGE("GltfLoader: %s: %s has unsupported component type %d\n", meshName.c_str(), what, accessor.componentType);
    return false;
  }
  if(accessor.bufferView >= static_cast<int>(model.bufferViews.size()))
  {
    LOGE("GltfLoader: %s: %s buffer view %d out of range\n", meshName.c_str(), what, accessor.bufferView);
    return false;
  }
  const tinygltf::BufferView& bufferView = model.bufferViews[accessor.bufferView];
  if(bufferView.buffer < 0 || bufferView.buffer >= static_cast<int>(model.buffers.size()))
  {
    LOGE("GltfLoader: %s: %s buffer %d out of range\n", meshName.c_str(), what, bufferView.buffer);
    return false;
  }
  const tinygltf::Buffer& buffer = model.buffers[bufferView.buffer];

  const size_t componentSize = size_t(tinygltf::GetComponentSizeInBytes(accessor.componentType));
  const size_t elementSize   = componentSize * size_t(tinygltf::GetNumComponentsInType(accessor.type));
  const size_t stride        = bufferView.byteStride ? bufferView.byteStride : elementSize;
  if(stride < elementSize)
  {
    LOGE("GltfLoader: %s: %s stride %zu is smaller than its %zu-byte elements\n", meshName.c_str(), what, stride, elementSize);
    return false;
  }
  // Check offsets before subtracting, and counts before multiplying: file values can span size_t.
  if(bufferView.byteOffset > buffer.data.size() || bufferView.byteLength > buffer.data.size() - bufferView.byteOffset
     || accessor.byteOffset > bufferView.byteLength)
  {
    LOGE("GltfLoader: %s: %s buffer view or accessor offset is out of range\n", meshName.c_str(), what);
    return false;
  }
  const size_t availableBytes = bufferView.byteLength - accessor.byteOffset;
  if(accessor.count == 0 || elementSize > availableBytes || accessor.count - 1 > (availableBytes - elementSize) / stride)
  {
    LOGE("GltfLoader: %s: %s has an empty or out-of-range element span\n", meshName.c_str(), what);
    return false;
  }
  if(bufferView.byteOffset % componentSize != 0 || accessor.byteOffset % componentSize != 0 || stride % componentSize != 0)
  {
    LOGE("GltfLoader: %s: %s offset or stride is not component-aligned\n", meshName.c_str(), what);
    return false;
  }

  view.data   = buffer.data.data() + bufferView.byteOffset + accessor.byteOffset;
  view.stride = stride;
  view.count  = accessor.count;
  return true;
}

// Read POSITION accessor, transform each vertex into world space, push
// to `mesh.positions`, and update `mesh.aabb*`.  Returns false when
// POSITION is unreadable or a transformed vertex is not finite, which fails
// the whole load; the caller skips primitives without POSITION.
bool extractPositions(const tinygltf::Primitive& primitive, const tinygltf::Model& model, const glm::mat4& worldTransform, GltfLoader::MeshData& mesh)
{
  if(!primitive.attributes.count("POSITION"))
    return false;

  AccessorView view;
  if(!resolveAccessor(model, primitive.attributes.at("POSITION"), TINYGLTF_TYPE_VEC3, {TINYGLTF_COMPONENT_TYPE_FLOAT},
                      "POSITION", mesh.name, view))
    return false;

  mesh.positions.reserve(view.count);
  for(size_t i = 0; i < view.count; ++i)
  {
    const float* data = reinterpret_cast<const float*>(view.data + i * view.stride);
    glm::vec3    localPos(data[0], data[1], data[2]);
    glm::vec3    pos = glm::vec3(worldTransform * glm::vec4(localPos, 1.0f));
    if(!std::isfinite(pos.x) || !std::isfinite(pos.y) || !std::isfinite(pos.z))
    {
      LOGE("GltfLoader: %s: vertex %zu has a nonfinite transformed position\n", mesh.name.c_str(), i);
      return false;
    }
    mesh.positions.push_back(pos);

    mesh.aabbMin = glm::min(mesh.aabbMin, pos);
    mesh.aabbMax = glm::max(mesh.aabbMax, pos);
  }
  return true;
}

// Read NORMAL accessor, transform each normal through `normalMatrix`
// (the transpose-inverse of the upper-left 3x3 of the world matrix),
// renormalize, and push to `mesh.normals`.  Returns true iff the
// accessor was present AND every entry was a finite, non-degenerate
// vector — the caller treats `false` as "regenerate from geometry".
bool extractNormals(const tinygltf::Primitive& primitive, const tinygltf::Model& model, const glm::mat3& normalMatrix, GltfLoader::MeshData& mesh)
{
  if(!primitive.attributes.count("NORMAL"))
    return false;

  AccessorView view;
  if(!resolveAccessor(model, primitive.attributes.at("NORMAL"), TINYGLTF_TYPE_VEC3, {TINYGLTF_COMPONENT_TYPE_FLOAT},
                      "NORMAL", mesh.name, view))
    return false;

  mesh.normals.reserve(view.count);
  bool allValid = true;
  for(size_t i = 0; i < view.count; ++i)
  {
    const float* data = reinterpret_cast<const float*>(view.data + i * view.stride);
    glm::vec3    localNormal(data[0], data[1], data[2]);

    float len = glm::length(localNormal);
    if(len > 0.0001f && std::isfinite(len))
    {
      localNormal /= len;
      const glm::vec3 transformedNormal        = glm::normalize(normalMatrix * localNormal);
      const float     transformedLengthSquared = glm::dot(transformedNormal, transformedNormal);
      if(transformedLengthSquared > 0.0f && std::isfinite(transformedLengthSquared))
      {
        mesh.normals.push_back(transformedNormal);
        continue;
      }
    }
    // Zero marks an unusable source normal or transform for geometry-based repair.
    mesh.normals.push_back(glm::vec3(0.0f));
    allValid = false;
  }
  // False if any normal was degenerate, so the caller repairs the zero entries.
  return allValid;
}

// Pick the one TEXCOORD_n attribute that all textures of the primitive sample.
// The base color texture's set wins when there is one; otherwise the highest set
// requested by the loaded textures. Occlusion is not loaded, so its set is ignored.
const char* pickTexcoordAttribute(const tinygltf::Primitive& primitive, const std::vector<GltfLoader::MaterialData>& materials, int32_t materialIndex)
{
  int32_t preferredTexcoordSet = 0;
  if(materialIndex >= 0 && materialIndex < static_cast<int32_t>(materials.size()))
  {
    const GltfLoader::MaterialData& mat = materials[materialIndex];
    preferredTexcoordSet                = mat.baseColorTextureIndex >= 0 ?
                                              mat.baseColorTexCoord :
                                              std::max({mat.metallicRoughnessTexCoord, mat.normalTexCoord, mat.emissiveTexCoord});
  }

  const char* texcoordAttr = preferredTexcoordSet == 1 ? "TEXCOORD_1" : "TEXCOORD_0";
  if(preferredTexcoordSet == 1 && !primitive.attributes.count(texcoordAttr) && primitive.attributes.count("TEXCOORD_0"))
  {
    texcoordAttr = "TEXCOORD_0";
  }
  return texcoordAttr;
}

// Decode the requested TEXCOORD_n accessor into `mesh.texCoords`.
// Handles all four glTF integer encodings (s/u 8/16) plus float32; integer
// texcoords are always treated as normalized.
void extractTexCoords(const tinygltf::Primitive& primitive, const tinygltf::Model& model, const char* texcoordAttr, GltfLoader::MeshData& mesh)
{
  if(!primitive.attributes.count(texcoordAttr))
    return;

  // An unreadable texcoord set is not fatal: the caller falls back to zero UVs.
  AccessorView view;
  if(!resolveAccessor(model, primitive.attributes.at(texcoordAttr), TINYGLTF_TYPE_VEC2,
                      {TINYGLTF_COMPONENT_TYPE_FLOAT, TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE, TINYGLTF_COMPONENT_TYPE_BYTE,
                       TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT, TINYGLTF_COMPONENT_TYPE_SHORT},
                      texcoordAttr, mesh.name, view))
    return;

  const tinygltf::Accessor& accessor = model.accessors[primitive.attributes.at(texcoordAttr)];

  mesh.texCoords.reserve(view.count);
  for(size_t i = 0; i < view.count; ++i)
  {
    const uint8_t* elemData = view.data + i * view.stride;
    glm::vec2      uv(0.0f);
    switch(accessor.componentType)
    {
      case TINYGLTF_COMPONENT_TYPE_FLOAT: {
        const float* data = reinterpret_cast<const float*>(elemData);
        uv                = glm::vec2(data[0], data[1]);
      }
      break;
      case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE: {
        const uint8_t* data = reinterpret_cast<const uint8_t*>(elemData);
        uv                  = glm::vec2(data[0], data[1]) * (1.0f / 255.0f);
      }
      break;
      case TINYGLTF_COMPONENT_TYPE_BYTE: {
        const int8_t* data = reinterpret_cast<const int8_t*>(elemData);
        uv = glm::clamp(glm::vec2(float(data[0]), float(data[1])) * (1.0f / 127.0f), glm::vec2(-1.0f), glm::vec2(1.0f));
      }
      break;
      case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT: {
        const uint16_t* data = reinterpret_cast<const uint16_t*>(elemData);
        uv                   = glm::vec2(data[0], data[1]) * (1.0f / 65535.0f);
      }
      break;
      case TINYGLTF_COMPONENT_TYPE_SHORT: {
        const int16_t* data = reinterpret_cast<const int16_t*>(elemData);
        uv = glm::clamp(glm::vec2(float(data[0]), float(data[1])) * (1.0f / 32767.0f), glm::vec2(-1.0f), glm::vec2(1.0f));
      }
      break;
      default:
        break;
    }
    mesh.texCoords.push_back(uv);
  }
}

// Either decode the index buffer or synthesize 0..N-1 for non-indexed
// primitives.  Downstream code always operates on `mesh.indices`, so
// the synthesis path keeps the rest of the pipeline format-uniform.
// Returns false when the index accessor is unreadable or does not hold
// whole triangles.
bool extractIndicesOrSynthesize(const tinygltf::Primitive& primitive, const tinygltf::Model& model, GltfLoader::MeshData& mesh)
{
  if(primitive.indices >= 0)
  {
    AccessorView view;
    if(!resolveAccessor(model, primitive.indices, TINYGLTF_TYPE_SCALAR,
                        {TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE, TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT, TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT},
                        "indices", mesh.name, view))
      return false;
    if(view.count % 3 != 0)
    {
      LOGE("GltfLoader: %s: %zu indices do not form whole triangles\n", mesh.name.c_str(), view.count);
      return false;
    }
    const tinygltf::Accessor& accessor = model.accessors[primitive.indices];

    mesh.indices.reserve(view.count);
    for(size_t i = 0; i < view.count; ++i)
    {
      const uint8_t* elemData = view.data + i * view.stride;
      uint32_t       index    = 0;
      switch(accessor.componentType)
      {
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE:
          index = *elemData;
          break;
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT:
          index = *reinterpret_cast<const uint16_t*>(elemData);
          break;
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT:
          index = *reinterpret_cast<const uint32_t*>(elemData);
          break;
      }
      mesh.indices.push_back(index);
    }
  }
  else
  {
    // Non-indexed primitive: synthesize 0..N-1 so the rest of the
    // pipeline can treat indexed and non-indexed geometry uniformly.
    if(mesh.positions.size() % 3 != 0)
    {
      LOGE("GltfLoader: %s: %zu non-indexed vertices do not form whole triangles\n", mesh.name.c_str(), mesh.positions.size());
      return false;
    }
    mesh.indices.reserve(mesh.positions.size());
    for(size_t i = 0; i < mesh.positions.size(); ++i)
      mesh.indices.push_back(static_cast<uint32_t>(i));
  }
  return true;
}

// Every index must address a vertex: an out-of-range index would reach the
// BLAS build as-is and turn an asset bug into a device loss, so the mesh is
// rejected here.  Logs the first few offenders.
bool validateIndices(const GltfLoader::MeshData& mesh)
{
  size_t bad = 0;
  for(uint32_t idx : mesh.indices)
  {
    if(idx >= mesh.positions.size())
    {
      if(bad < 8)
        LOGE("GltfLoader: %s: index %u out of range (%zu vertices)\n", mesh.name.c_str(), idx, mesh.positions.size());
      bad++;
    }
  }
  if(bad)
    LOGE("GltfLoader: %s: %zu out-of-range indices, mesh rejected\n", mesh.name.c_str(), bad);
  return bad == 0;
}

// Flatten one GLTF mesh's primitives into `GltfLoader::MeshData`
// records appended to `result.meshes`.  Positions are pre-multiplied
// by `worldTransform` and normals by the matching transpose-inverse
// normal matrix so downstream code can treat geometry as world-space.
// `meshIdx` indexes `model.meshes`; `nodeName` only feeds the
// per-primitive debug name.  A primitive without POSITION is skipped
// (glTF: it is not rendered).  Returns false
// when a primitive holds data that cannot be uploaded safely (unreadable
// accessor, out-of-range indices), which fails the whole load.
bool extractMeshWithTransform(int32_t                 meshIdx,
                              const glm::mat4&        worldTransform,
                              const std::string&      nodeName,
                              const tinygltf::Model&  model,
                              GltfLoader::LoadResult& result)
{
  if(meshIdx < 0 || meshIdx >= static_cast<int32_t>(model.meshes.size()))
    return true;

  const tinygltf::Mesh& gltfMesh = model.meshes[meshIdx];

  // Normals must go through this matrix (transpose-inverse of the
  // upper-left 3x3) since positions get pre-multiplied by the full
  // worldTransform — otherwise non-uniform / mirrored transforms would
  // shade incorrectly.
  glm::mat3 normalMatrix = glm::transpose(glm::inverse(glm::mat3(worldTransform)));

  for(size_t primIdx = 0; primIdx < gltfMesh.primitives.size(); ++primIdx)
  {
    const tinygltf::Primitive& primitive = gltfMesh.primitives[primIdx];

    if(primitive.mode != TINYGLTF_MODE_TRIANGLES)
    {
      LOGW("GltfLoader: Skipping non-triangle primitive (mode=%d)\n", primitive.mode);
      continue;
    }

    GltfLoader::MeshData mesh;
    mesh.name          = nodeName + "_" + gltfMesh.name + "_prim" + std::to_string(primIdx);
    mesh.materialIndex = primitive.material;

    if(!primitive.attributes.count("POSITION"))
    {
      LOGW("GltfLoader: Primitive has no POSITION attribute, skipping '%s'\n", mesh.name.c_str());
      continue;
    }
    if(!extractPositions(primitive, model, worldTransform, mesh))
      return false;

    const bool hasValidNormals = extractNormals(primitive, model, normalMatrix, mesh);

    const char* texcoordAttr = pickTexcoordAttribute(primitive, result.materials, mesh.materialIndex);
    extractTexCoords(primitive, model, texcoordAttr, mesh);

    // Indices must exist before either geometry-normal path (both iterate faces).
    if(!extractIndicesOrSynthesize(primitive, model, mesh) || !validateIndices(mesh))
      return false;

    if(mesh.normals.empty() || mesh.normals.size() != mesh.positions.size())
    {
      // No usable normals at all (absent, or count != vertex count): rebuild
      // the whole array from geometry.
      mesh.normals.resize(mesh.positions.size(), glm::vec3(0.0f, 1.0f, 0.0f));
      GltfLoader::generateNormalsFromGeometry(mesh);
      LOGI("GltfLoader: Generated normals from geometry for mesh '%s'\n", mesh.name.c_str());
    }
    else if(!hasValidNormals)
    {
      // Some authored normals were degenerate/NaN (left as zero sentinels by
      // extractNormals): replace only those from geometry, keeping the valid
      // authored normals intact.
      GltfLoader::validateAndFixNormals(mesh);
    }

    if(mesh.texCoords.empty() || mesh.texCoords.size() != mesh.positions.size())
    {
      mesh.texCoords.resize(mesh.positions.size(), glm::vec2(0.0f));
    }

    result.meshes.push_back(std::move(mesh));
  }
  return true;
}

}  // namespace

#if GLTF_LOADER_PROFILE
GltfLoaderProfile g_gltfLoaderProfile;
#endif

// CPU-only half of `load`: parse, geometry, materials, texture metadata.
// Touches nothing outside `result`, so a caller with many files can run this
// across threads.
bool GltfLoader::loadCpu(const std::string& filePath, LoadResult& result, const LoadOptions& options)
{
  result          = LoadResult{};
  result.filePath = filePath;

  {
    GLTF_LOADER_PROF_SCOPE(parseNs);
    if(!loadGltfFile(filePath, result))
      return false;
  }

  {
    GLTF_LOADER_PROF_SCOPE(geometryNs);
    if(!extractGeometry(result, options))
      return false;
  }

  {
    GLTF_LOADER_PROF_SCOPE(materialsNs);
    if(options.loadMaterials && !extractMaterials(result, options))
      return false;
  }

  return true;
}

std::vector<std::string> GltfLoader::collectExternalTexturePaths(const LoadResult& result)
{
  std::vector<std::string>    paths;
  const std::filesystem::path basePath = std::filesystem::absolute(std::filesystem::path(result.filePath)).parent_path();
  for(const TextureData& tex : result.textures)
  {
    // Embedded images carry their own pixels; only file-backed ones are worth
    // warming SceneDx12's decode cache with.
    if(!tex.embeddedData.empty() || tex.uri.empty())
      continue;
    // A name outside the system code page has no narrow path; loadTextures skips it.
    try
    {
      paths.push_back((basePath / nvutils::pathFromUtf8(tex.uri)).string());
    }
    catch(const std::system_error&)
    {
    }
  }
  return paths;
}

// Releases the GPU resources `result` owns, whichever of them exist, without
// waiting for the device: callers either waited already or know the resources
// were only used by command lists that have completed.
static void releaseGpuResources(Resources& res, GltfLoader::LoadResult& result)
{
  res.allocator->destroyAcceleration(result.blas);
  res.allocator->destroyBuffer(result.vertexBuffer);
  res.allocator->destroyBuffer(result.indexBuffer);
  res.allocator->destroyBuffer(result.texcoordNormalsBuffer);
  res.allocator->destroyBuffer(result.perTriangleMaterialBuffer);

  result.success     = false;
  result.blasAddress = 0;
}

// GPU half of `load`: everything that touches the device or SceneDx12, and therefore
// has to run on one thread.
bool GltfLoader::finishGpu(Resources& res, SceneDx12& scene, LoadResult& result, const LoadOptions& options)
{
  if(options.loadTextures)
  {
    GLTF_LOADER_PROF_SCOPE(texturesNs);
    const std::string basePath = std::filesystem::absolute(std::filesystem::path(result.filePath)).parent_path().string();
    loadTextures(res, scene, result, basePath, options);
  }

  // A failure past this point releases whatever GPU resources were created;
  // the caller drops the result without calling `unload`. Every upload below
  // is finished (finishUploads) and the BLAS build runs in a ScopeCommandList
  // that drains before returning, so no idle wait is needed (and this may run
  // on a loader thread).
  {
    GLTF_LOADER_PROF_SCOPE(gpuBuffersNs);
    if(!createGpuBuffers(res, result))
    {
      releaseGpuResources(res, result);
      return false;
    }
  }

  {
    GLTF_LOADER_PROF_SCOPE(blasNs);
    if(options.createBlas && !createBlas(res, result, options))
    {
      releaseGpuResources(res, result);
      return false;
    }
  }

  {
    GLTF_LOADER_PROF_SCOPE(registerNs);
    if(options.registerWithScene && !registerWithScene(res, scene, result, options))
    {
      releaseGpuResources(res, result);
      return false;
    }
  }

  computeBoundingBox(result);

  result.success = true;
  return true;
}

// Pipeline:
//   1. parse GLTF/GLB on disk via tinygltf,
//   2. flatten meshes into a single packed vertex / index stream,
//   3. extract / default materials,
//   4. upload textures (and route through `SceneDx12` BC compression
//      if `options.compressTextures` is set),
//   5. create GPU buffers,
//   6. build a single BLAS for the merged geometry,
//   7. register everything with `SceneDx12`.
// Step 4 is best-effort: if a texture is missing we warn and continue
// — the GLTF spec allows materials to fall back to factors-only.
bool GltfLoader::load(Resources& res, SceneDx12& scene, const std::string& filePath, LoadResult& result, const LoadOptions& options)
{
  if(!loadCpu(filePath, result, options))
    return false;
  return finishGpu(res, scene, result, options);
}

// `unload` waits idle and tears everything down synchronously.  Cheap
// for one-shot model swaps; do not call from the per-frame path.
// Safe on an empty or partially created result: only the resources that
// exist are released.
// Materials / texture entries registered with `SceneDx12` are *not*
// cleaned up here — they remain in the scene-global tables (the
// indices in `LoadResult` are forwarded as opaque tags).
void GltfLoader::unload(Resources& res, LoadResult& result)
{
  res.context->waitIdle();
  releaseGpuResources(res, result);
}

// Pre-flight: validates the path exists.  Actual tinygltf parsing
// happens later in `extractGeometry`; the split exists so callers can
// short-circuit on missing files without paying the parse cost.
bool GltfLoader::loadGltfFile(const std::string& filePath, LoadResult& result)
{
  if(filePath.empty())
  {
    result.errorMessage = "Empty file path";
    return false;
  }

  if(!std::filesystem::exists(filePath))
  {
    result.errorMessage = "File not found: " + filePath;
    LOGE("GltfLoader: %s\n", result.errorMessage.c_str());
    return false;
  }

  return true;
}

// Pipeline:
//   1. parse GLB/GLTF on disk via tinygltf,
//   2. compute world transforms for every node (graph walk),
//   3. extract materials (needed before mesh extraction so the texcoord
//      set selector can read material texture-coord indices),
//   4. flatten mesh primitives into `result.meshes` using the per-node
//      world transforms,
//   5. optionally recenter for scattering,
//   6. extract texture metadata (with sRGB inference from material usage).
// Order: 3 before 4 (texcoord selector) and 6 (sRGB inference reads the
// materials); 4 before 5 (recenter reads the mesh AABBs).
bool GltfLoader::extractGeometry(LoadResult& result, const LoadOptions& options)
{
  tinygltf::Model model;
  if(!parseGltfModel(result, model))
    return false;

  for(size_t i = 0; i < model.nodes.size(); ++i)
  {
    const tinygltf::Node& node = model.nodes[i];
    if(!fitsFiniteFloats(node.matrix) || !fitsFiniteFloats(node.translation) || !fitsFiniteFloats(node.rotation)
       || !fitsFiniteFloats(node.scale))
    {
      LOGE("GltfLoader: node %zu has a transform outside the finite float range\n", i);
      result.errorMessage = "GLTF contains an invalid node transform";
      return false;
    }
  }

  std::vector<glm::mat4> nodeWorldTransforms;
  std::vector<bool>      nodeReached;
  computeWorldTransforms(model, nodeWorldTransforms, nodeReached);

  extractMaterialsFromModel(model, result);
  if(!extractMeshesFromNodes(model, nodeWorldTransforms, nodeReached, result))
  {
    result.errorMessage = "GLTF contains geometry that cannot be loaded safely (see log)";
    return false;
  }
  recenterMeshesForScattering(result, options);
  extractTextureMetadata(model, result);

  result.totalMeshCount = static_cast<uint32_t>(result.meshes.size());

  if(result.meshes.empty())
  {
    result.errorMessage = "No valid meshes found in GLTF";
    return false;
  }

  return true;
}

// Step 1 — disk → tinygltf::Model.  Picks the GLB binary path vs the
// ASCII path by file extension; tinygltf rejects the wrong call rather
// than auto-detecting.
bool GltfLoader::parseGltfModel(LoadResult& result, tinygltf::Model& model)
{
  tinygltf::TinyGLTF loader;
  std::string        err;
  std::string        warn;

  // tinygltf decodes embedded images while parsing and fails the whole file on
  // one it cannot decode (WebP, KTX2); drop that image instead, so its material
  // keeps its factors like one whose texture file is missing.
  loader.SetImageLoader(
      [](tinygltf::Image* image, const int imageIndex, std::string* imageErr, std::string* imageWarn, int reqWidth,
         int reqHeight, const unsigned char* bytes, int size, void* userData) {
        if(tinygltf::LoadImageData(image, imageIndex, imageErr, imageWarn, reqWidth, reqHeight, bytes, size, userData))
          return true;
        if(imageWarn != nullptr)
          *imageWarn += "image[" + std::to_string(imageIndex) + "] could not be decoded and is skipped\n";
        image->image.clear();
        return true;
      },
      nullptr);

  // tinygltf reads paths as UTF-8 on Windows; the app's paths are in the system code page.
  const std::string utf8Path = nvutils::utf8FromPath(std::filesystem::path(result.filePath));
  bool              loaded   = false;
  if(isGlbPath(result.filePath))
    loaded = loader.LoadBinaryFromFile(&model, &err, &warn, utf8Path);
  else
    loaded = loader.LoadASCIIFromFile(&model, &err, &warn, utf8Path);

  if(!loaded)
  {
    result.errorMessage = "Failed to parse " + result.filePath;
    LOGE("GltfLoader: Failed to parse GLTF %s\nError(s): %s\nWarning(s): %s\n",  //
         result.filePath.c_str(), err.c_str(), warn.c_str());
    return false;
  }
  return true;
}

// Step 2 — graph walk from the root nodes of the default scene (scene 0 when
// the file names none), or, in a file without scenes, from every node no other
// node claims as a child.  The outputs are indexed by the source `model.nodes`
// index; nodes the walk does not reach stay at identity and are not drawn.
void GltfLoader::computeWorldTransforms(const tinygltf::Model&  model,
                                        std::vector<glm::mat4>& nodeWorldTransforms,
                                        std::vector<bool>&      nodeReached)
{
  nodeWorldTransforms.assign(model.nodes.size(), glm::mat4(1.0f));
  nodeReached.assign(model.nodes.size(), false);

  if(!model.scenes.empty())
  {
    const bool   hasDefault = model.defaultScene >= 0 && size_t(model.defaultScene) < model.scenes.size();
    const size_t sceneIndex = hasDefault ? size_t(model.defaultScene) : 0;
    for(int32_t rootIdx : model.scenes[sceneIndex].nodes)
      computeNodeWorldTransform(rootIdx, glm::mat4(1.0f), model, nodeWorldTransforms, nodeReached);
    return;
  }

  std::vector<bool> isChild(model.nodes.size(), false);
  for(const tinygltf::Node& node : model.nodes)
  {
    for(int32_t childIdx : node.children)
    {
      if(childIdx >= 0 && childIdx < static_cast<int32_t>(model.nodes.size()))
        isChild[childIdx] = true;
    }
  }

  for(size_t i = 0; i < model.nodes.size(); ++i)
  {
    if(!isChild[i])
    {
      computeNodeWorldTransform(static_cast<int32_t>(i), glm::mat4(1.0f), model, nodeWorldTransforms, nodeReached);
    }
  }
}

// Step 3 — material extraction.  This must run before mesh extraction
// so that `extractMeshWithTransform` can read material texcoord-set
// indices when picking which `TEXCOORD_n` attribute to sample.
void GltfLoader::extractMaterialsFromModel(const tinygltf::Model& model, LoadResult& result)
{
  result.materials.clear();
  result.materials.reserve(model.materials.size());

  for(size_t matIdx = 0; matIdx < model.materials.size(); ++matIdx)
  {
    const tinygltf::Material& gltfMat = model.materials[matIdx];
    MaterialData              mat;
    mat.name = gltfMat.name;

    if(gltfMat.pbrMetallicRoughness.baseColorFactor.size() == 4)
    {
      mat.baseColorFactor = glm::make_vec4<double>(gltfMat.pbrMetallicRoughness.baseColorFactor.data());
    }
    else
    {
      LOGW("GltfLoader: Material '%s' (#%zu) has a baseColorFactor with %zu components instead of 4, using white\n",
           gltfMat.name.c_str(), matIdx, gltfMat.pbrMetallicRoughness.baseColorFactor.size());
      mat.baseColorFactor = glm::vec4(1.0f);
    }
    mat.metallicFactor  = static_cast<float>(gltfMat.pbrMetallicRoughness.metallicFactor);
    mat.roughnessFactor = static_cast<float>(gltfMat.pbrMetallicRoughness.roughnessFactor);

    mat.emissiveFactor = glm::make_vec3<double>(gltfMat.emissiveFactor.data());

    // KHR_materials_emissive_strength: multiplies the emissive factor
    // for HDR-style emissives.  Stored as an extension on the material
    // (`extPBRValues`), not on the texture.
    auto emissiveStrengthExtIt = gltfMat.extensions.find("KHR_materials_emissive_strength");
    if(emissiveStrengthExtIt != gltfMat.extensions.end())
    {
      auto  emissiveStrengthValue = emissiveStrengthExtIt->second.Get("emissiveStrength");
      float emissiveStrength      = 1.0f;
      if(emissiveStrengthValue.IsNumber())
      {
        emissiveStrength = static_cast<float>(emissiveStrengthValue.GetNumberAsDouble());
      }
      else if(emissiveStrengthValue.IsArray())
      {
        emissiveStrength = static_cast<float>(emissiveStrengthValue.Get(0).GetNumberAsDouble());
      }

      if(emissiveStrength != 1.0f)
      {
        mat.emissiveFactor *= emissiveStrength;
      }
    }

    mat.baseColorTextureIndex         = gltfMat.pbrMetallicRoughness.baseColorTexture.index;
    mat.metallicRoughnessTextureIndex = gltfMat.pbrMetallicRoughness.metallicRoughnessTexture.index;
    mat.normalTextureIndex            = gltfMat.normalTexture.index;
    mat.emissiveTextureIndex          = gltfMat.emissiveTexture.index;

    mat.baseColorTexCoord         = gltfMat.pbrMetallicRoughness.baseColorTexture.texCoord;
    mat.metallicRoughnessTexCoord = gltfMat.pbrMetallicRoughness.metallicRoughnessTexture.texCoord;
    mat.normalTexCoord            = gltfMat.normalTexture.texCoord;
    mat.emissiveTexCoord          = gltfMat.emissiveTexture.texCoord;
    mat.occlusionTexCoord         = gltfMat.occlusionTexture.texCoord;
    mat.alphaCutoff               = gltfMat.alphaMode == "MASK" ? float(gltfMat.alphaCutoff) : 0.0f;

    result.materials.push_back(std::move(mat));
  }
}

// Step 4 — per-node mesh extraction.  Walk every reached node that has a
// mesh and forward to the anonymous-namespace `extractMeshWithTransform`
// (which handles all the per-primitive accessor decode).  Returns false
// when any mesh holds data that must not reach the GPU.
bool GltfLoader::extractMeshesFromNodes(const tinygltf::Model&        model,
                                        const std::vector<glm::mat4>& nodeWorldTransforms,
                                        const std::vector<bool>&      nodeReached,
                                        LoadResult&                   result)
{
  for(size_t nodeIdx = 0; nodeIdx < model.nodes.size(); ++nodeIdx)
  {
    const tinygltf::Node& node = model.nodes[nodeIdx];
    if(node.mesh >= 0 && nodeReached[nodeIdx])
    {
      if(!extractMeshWithTransform(node.mesh, nodeWorldTransforms[nodeIdx], node.name, model, result))
        return false;
    }
  }
  return true;
}

// Step 5 — recenter for scattering.  Scattering distributions assume
// the model origin is at the ground plane.  Recenter XZ to the AABB
// center, and Y so that `embedBelowGroundRatio` of the model height is
// below origin.  Without this, models authored with off-center pivots
// leak their offset into the scattering pattern.
void GltfLoader::recenterMeshesForScattering(LoadResult& result, const LoadOptions& options)
{
  if(!options.recenterForScattering || result.meshes.empty())
    return;

  glm::vec3 aabbMin(FLT_MAX);
  glm::vec3 aabbMax(-FLT_MAX);
  for(const MeshData& mesh : result.meshes)
  {
    aabbMin = glm::min(aabbMin, mesh.aabbMin);
    aabbMax = glm::max(aabbMax, mesh.aabbMax);
  }

  const glm::vec3 center     = 0.5f * (aabbMin + aabbMax);
  const float     height     = std::max(0.0f, aabbMax.y - aabbMin.y);
  const float     embedRatio = std::max(0.0f, options.embedBelowGroundRatio);
  const float     yOffset    = aabbMin.y + height * embedRatio;
  const glm::vec3 offset(center.x, yOffset, center.z);

  for(MeshData& mesh : result.meshes)
  {
    for(glm::vec3& pos : mesh.positions)
    {
      pos -= offset;
    }
    mesh.aabbMin -= offset;
    mesh.aabbMax -= offset;
  }
}

// Step 6 — texture metadata.  GLTF doesn't carry a colorspace tag, so
// we infer sRGB from material usage: a texture is sRGB iff at least one
// material uses it as baseColor or emissive (everything else — normal,
// metallicRoughness, occlusion — is linear data).  Materials must
// already be in `result.materials` (step 3) before calling this.
void GltfLoader::extractTextureMetadata(const tinygltf::Model& model, LoadResult& result)
{
  std::vector<bool> textureIsSrgb(model.textures.size(), false);
  std::vector<bool> textureUseAlphaWeightedColorMips(model.textures.size(), false);
  for(const MaterialData& mat : result.materials)
  {
    if(mat.baseColorTextureIndex >= 0 && mat.baseColorTextureIndex < static_cast<int32_t>(textureIsSrgb.size()))
    {
      textureIsSrgb[mat.baseColorTextureIndex]                    = true;
      textureUseAlphaWeightedColorMips[mat.baseColorTextureIndex] = true;
    }
    if(mat.emissiveTextureIndex >= 0 && mat.emissiveTextureIndex < static_cast<int32_t>(textureIsSrgb.size()))
      textureIsSrgb[mat.emissiveTextureIndex] = true;
  }

  for(size_t texIdx = 0; texIdx < model.textures.size(); ++texIdx)
  {
    const tinygltf::Texture& gltfTex = model.textures[texIdx];
    TextureData              tex;
    tex.srgb = texIdx < textureIsSrgb.size() ? textureIsSrgb[texIdx] : false;
    tex.alphaWeightedColorMips =
        texIdx < textureUseAlphaWeightedColorMips.size() ? textureUseAlphaWeightedColorMips[texIdx] : false;

    if(gltfTex.source >= 0 && gltfTex.source < static_cast<int32_t>(model.images.size()))
    {
      const tinygltf::Image& gltfImage = model.images[gltfTex.source];
      // TINYGLTF_NO_EXTERNAL_IMAGE keeps the URI percent-encoded ("My%20Bark.png").
      if(!tinygltf::URIDecode(gltfImage.uri, &tex.uri, nullptr))
        tex.uri = gltfImage.uri;

      // For embedded images (GLB), copy the decoded image data. The texture path takes
      // 8-bit channels, so 16-bit images keep the high byte of each channel.
      const size_t texelCount = size_t(std::max(gltfImage.width, 0)) * size_t(std::max(gltfImage.height, 0));
      if(!gltfImage.image.empty() && (gltfImage.component < 1 || gltfImage.component > 4))
      {
        LOGW("GltfLoader: Texture %zu has %d components; skipping\n", texIdx, gltfImage.component);
      }
      else if(!gltfImage.image.empty() && gltfImage.bits == 16)
      {
        const size_t channelCount = texelCount * size_t(gltfImage.component);
        if(gltfImage.image.size() < channelCount * 2)
        {
          LOGW("GltfLoader: Texture %zu has truncated 16-bit image data; skipping\n", texIdx);
        }
        else
        {
          tex.embeddedData.resize(channelCount);
          for(size_t c = 0; c < channelCount; ++c)
          {
            uint16_t value;
            std::memcpy(&value, &gltfImage.image[c * 2], sizeof(value));
            tex.embeddedData[c] = uint8_t(value >> 8);
          }
          tex.width      = gltfImage.width;
          tex.height     = gltfImage.height;
          tex.components = gltfImage.component;
        }
      }
      else if(!gltfImage.image.empty())
      {
        tex.embeddedData = gltfImage.image;
        tex.width        = gltfImage.width;
        tex.height       = gltfImage.height;
        tex.components   = gltfImage.component;
      }
      else if(tex.uri.empty())
      {
        LOGW("GltfLoader: Texture %zu has no data or URI\n", texIdx);
      }
    }

    result.textures.push_back(std::move(tex));
  }
}

// Material extraction proper happens in `extractMaterialsFromModel`
// (where the tinygltf model is already loaded).  This pass exists
// only to inject a fallback material for GLTFs that don't ship one,
// so the per-triangle material index always has a valid target.
bool GltfLoader::extractMaterials(LoadResult& result, const LoadOptions& options)
{
  if(result.materials.empty())
  {
    MaterialData defaultMat;
    defaultMat.name            = "default";
    defaultMat.baseColorFactor = options.defaultBaseColor;
    defaultMat.metallicFactor  = options.defaultMetallic;
    defaultMat.roughnessFactor = options.defaultRoughness;
    result.materials.push_back(defaultMat);
  }

  return true;
}

// Two paths share `SceneDx12`'s texture registry:
//   - embedded GLB images go through `loadTextureFromMemory` with a
//     deterministic name (file-hash + slot index) so texture caching
//     across multiple loads of the same GLB still works,
//   - external URIs fall through to `loadTexture(path)` which itself
//     deduplicates on the resolved file path.
void GltfLoader::loadTextures(Resources& res, SceneDx12& scene, LoadResult& result, const std::string& basePath, const LoadOptions& options)
{
  const size_t fileHash = std::hash<std::string>{}(result.filePath);
  for(size_t i = 0; i < result.textures.size(); ++i)
  {
    TextureData& tex      = result.textures[i];
    int32_t      texIndex = -1;

    if(!tex.embeddedData.empty())
    {
      std::string texName = "embedded_tex_" + std::to_string(fileHash) + "_" + std::to_string(i);
      texIndex = scene.loadTextureFromMemory(res, texName, tex.embeddedData.data(), tex.width, tex.height, tex.components,
                                             options.compressTextures, tex.srgb, tex.alphaWeightedColorMips, options.maxTextureSize);
      if(texIndex >= 0)
      {
        tex.sceneIndex = texIndex;
      }
      else
      {
        LOGW("GltfLoader: Failed to load embedded texture %zu\n", i);
      }
    }
    else if(!tex.uri.empty())
    {
      const std::filesystem::path texPath = std::filesystem::path(basePath) / nvutils::pathFromUtf8(tex.uri);
      std::string                 texPathString;
      try
      {
        texPathString = texPath.string();
      }
      catch(const std::system_error&)
      {
        LOGW("GltfLoader: Texture '%s' is outside the system code page; skipped\n", tex.uri.c_str());
        continue;
      }

      if(!std::filesystem::exists(texPath))
      {
        LOGW("GltfLoader: Texture file not found: '%s'\n", nvutils::utf8FromPath(texPath).c_str());
        continue;
      }

      texIndex = scene.loadTexture(res, texPathString.c_str(), options.compressTextures, tex.srgb,
                                   tex.alphaWeightedColorMips, {basePath}, options.maxTextureSize);

      if(texIndex >= 0)
      {
        tex.sceneIndex = texIndex;
      }
      else
      {
        LOGW("GltfLoader: Failed to load texture '%s'\n", tex.uri.c_str());
      }
    }
    else
    {
      LOGW("GltfLoader: Texture %zu has no data (empty URI and no embedded data)\n", i);
    }
  }
}

// Flattens every mesh primitive into one set of GPU buffers
// (positions, indices, texcoord+normal, per-triangle material index).
// One BLAS will be built over the merged geometry, so the indices are
// rebased per-mesh by `vertexOffset`.  Material indices remain
// *relative* to `result.materials` here; they are rebased to scene-
// global indices later in `registerWithScene`.
bool GltfLoader::createGpuBuffers(Resources& res, LoadResult& result)
{
  std::vector<glm::vec3>                            allPositions;
  std::vector<uint32_t>                             allIndices;
  std::vector<scene_shaderio::VertexTexcoordNormal> allTexcoordNormals;
  std::vector<int32_t>                              perTriangleMaterialIndex;

  for(const MeshData& mesh : result.meshes)
  {
    uint32_t vertexOffset  = static_cast<uint32_t>(allPositions.size());
    uint32_t triangleCount = static_cast<uint32_t>(mesh.indices.size() / 3);

    allPositions.insert(allPositions.end(), mesh.positions.begin(), mesh.positions.end());

    for(uint32_t idx : mesh.indices)
    {
      allIndices.push_back(idx + vertexOffset);
    }

    // -1 (mesh with no material) uses material 0: the file's first material,
    // or the default extractMaterials injects when the file defines none.
    int32_t matIdx = mesh.materialIndex >= 0 ? mesh.materialIndex : 0;
    for(uint32_t t = 0; t < triangleCount; ++t)
    {
      perTriangleMaterialIndex.push_back(matIdx);
    }

    for(size_t i = 0; i < mesh.positions.size(); ++i)
    {
      scene_shaderio::VertexTexcoordNormal vtxData;

      // Octahedron-pack the normal into 32 bits; texcoords go to
      // half2 (16:16).  Both must round-trip with the shader helpers
      // in `scene_shaderio.h` — see the header for the codec.
      glm::vec3 n          = glm::normalize(mesh.normals[i]);
      vtxData.octantNormal = scene_shaderio::compress_unit_vec(n);

      vtxData.texCoords = glm::packHalf2x16(mesh.texCoords[i]);

      allTexcoordNormals.push_back(vtxData);
    }
  }

  result.totalVertexCount   = static_cast<uint32_t>(allPositions.size());
  result.totalTriangleCount = static_cast<uint32_t>(allIndices.size() / 3);

  if(allPositions.empty() || allIndices.empty())
  {
    result.errorMessage = "No geometry data to upload";
    return false;
  }

  // Create the three buffers, then upload them all with one finishUploads:
  // each one submits and waits for the copies, so one call means one
  // submit+wait round-trip instead of three.
  if(FAILED(res.allocator->createBuffer(result.vertexBuffer, allPositions.size() * sizeof(glm::vec3)))
     || FAILED(res.allocator->createBuffer(result.indexBuffer, allIndices.size() * sizeof(uint32_t)))
     || FAILED(res.allocator->createBuffer(result.texcoordNormalsBuffer,
                                           allTexcoordNormals.size() * sizeof(scene_shaderio::VertexTexcoordNormal))))
  {
    result.errorMessage = "Failed to allocate the GPU geometry buffers";
    LOGE("GltfLoader: %s for '%s'\n", result.errorMessage.c_str(), result.filePath.c_str());
    return false;
  }
  dx12::setDebugName(result.vertexBuffer.buffer.Get(), "glTF vertex positions");
  dx12::setDebugName(result.indexBuffer.buffer.Get(), "glTF triangles");
  dx12::setDebugName(result.texcoordNormalsBuffer.buffer.Get(), "glTF tex coord and normals");

  {
    const bool uploadFailed =
        FAILED(NVDX12_FAIL_REPORT(res.uploader->appendBuffer(result.vertexBuffer, 0, std::span(allPositions))))
        || FAILED(NVDX12_FAIL_REPORT(res.uploader->appendBuffer(result.indexBuffer, 0, std::span(allIndices))))
        || FAILED(NVDX12_FAIL_REPORT(res.uploader->appendBuffer(result.texcoordNormalsBuffer, 0, std::span(allTexcoordNormals))));
    // Complete any queued copies before the caller releases these buffers on failure.
    res.finishUploads();
    if(uploadFailed)
    {
      result.errorMessage = "Failed to upload the GPU geometry buffers";
      return false;
    }
  }

  // Hold onto the relative indices; `registerWithScene` rewrites
  // them in-place into a scene-global buffer once the material
  // base index is known.
  result.perTriangleMaterialIndicesRelative = std::move(perTriangleMaterialIndex);

  return true;
}

// Single fast-trace BLAS over the merged geometry — instancing
// happens at the (P)TLAS level via the per-frame writer compute
// shaders.  No compaction here; aircraft / scattered models are
// usually small enough that the savings aren't worth a second
// submission and size readback.
bool GltfLoader::createBlas(Resources& res, LoadResult& result, const LoadOptions& options)
{
  // The build reads the buffers through their GPU virtual addresses; the
  // instance writers copy `blasAddress` verbatim into the instance records.
  result.blas        = buildTriangleBlas(res, result.vertexBuffer.gpuAddress, result.totalVertexCount,
                                         result.indexBuffer.gpuAddress, result.totalTriangleCount);
  result.blasAddress = result.blas.gpuAddress;

  return bool(result.blas);
}

// Splices the loaded geometry / materials into the scene-global
// arrays, rebases the per-triangle material indices to absolute,
// and reserves a unique instance ID for the model.  The per-triangle
// material buffer is allocated before the scene is touched, so a
// failed allocation leaves no materials or instance ID behind.
bool GltfLoader::registerWithScene(Resources& res, SceneDx12& scene, LoadResult& result, const LoadOptions& options)
{
  result.materialStartIndex = static_cast<uint32_t>(scene.materials.size());

  if(!result.perTriangleMaterialIndicesRelative.empty())
  {
    // Rebase relative -> absolute scene material indices.  Out-of-
    // range entries map to the asset's material 0 (its first material, or
    // the injected default) rather than into another asset's range.
    std::vector<uint32_t> absoluteMaterialIndices(result.perTriangleMaterialIndicesRelative.size());
    for(size_t i = 0; i < result.perTriangleMaterialIndicesRelative.size(); ++i)
    {
      int32_t relIdx = result.perTriangleMaterialIndicesRelative[i];
      if(relIdx < 0 || relIdx >= static_cast<int32_t>(result.materials.size()))
        relIdx = 0;
      absoluteMaterialIndices[i] = result.materialStartIndex + static_cast<uint32_t>(relIdx);
    }

    const uint64_t bufferSize = absoluteMaterialIndices.size() * sizeof(uint32_t);
    if(FAILED(res.allocator->createBuffer(result.perTriangleMaterialBuffer, bufferSize)))
    {
      result.errorMessage = "Failed to allocate the per-triangle material buffer";
      LOGE("GltfLoader: %s for '%s'\n", result.errorMessage.c_str(), result.filePath.c_str());
      return false;
    }
    dx12::setDebugName(result.perTriangleMaterialBuffer.buffer.Get(), "glTF per triangle material");

    const bool uploadFailed = FAILED(NVDX12_FAIL_REPORT(
        res.uploader->appendBuffer(result.perTriangleMaterialBuffer, 0, std::span(absoluteMaterialIndices))));
    res.finishUploads();
    if(uploadFailed)
    {
      result.errorMessage = "Failed to upload the per-triangle material buffer";
      return false;
    }
  }

  result.uniqueInstanceIndex = scene.reserveInstanceIds(1);

  for(const MaterialData& mat : result.materials)
  {
    nvpro_shaders::GltfShadeMaterial sceneMat = nvpro_shaders::defaultGltfMaterial();
    sceneMat.pbrBaseColorFactor               = mat.baseColorFactor;
    sceneMat.pbrMetallicFactor                = mat.metallicFactor;
    sceneMat.pbrRoughnessFactor               = mat.roughnessFactor;
    sceneMat.emissiveFactor                   = mat.emissiveFactor;
    // Forced double-sided: many glTF assets ship inconsistent winding,
    // so single-sided shading would show holes.
    sceneMat.doubleSided = 1;

    // Alpha cutout (glTF alphaMode=MASK) is not supported here: the renderer
    // defines USE_SIMPLE_GLTF_MATERIAL (dh_scn_desc.h), which compiles this block
    // out, so MASK materials load opaque. Foliage cutout uses opacity micromaps.
#ifndef USE_SIMPLE_GLTF_MATERIAL
    sceneMat.alphaMode   = mat.alphaCutoff > 0.0f ? 1 : 0;
    sceneMat.alphaCutoff = mat.alphaCutoff;
#endif

    // Map texture indices
    if(mat.baseColorTextureIndex >= 0 && mat.baseColorTextureIndex < static_cast<int32_t>(result.textures.size()))
    {
      sceneMat.pbrBaseColorTexture.index = result.textures[mat.baseColorTextureIndex].sceneIndex;
    }
    if(mat.normalTextureIndex >= 0 && mat.normalTextureIndex < static_cast<int32_t>(result.textures.size()))
    {
      sceneMat.normalTexture.index = result.textures[mat.normalTextureIndex].sceneIndex;
    }
    if(mat.metallicRoughnessTextureIndex >= 0
       && mat.metallicRoughnessTextureIndex < static_cast<int32_t>(result.textures.size()))
    {
      sceneMat.pbrMetallicRoughnessTexture.index = result.textures[mat.metallicRoughnessTextureIndex].sceneIndex;
    }
    if(mat.emissiveTextureIndex >= 0 && mat.emissiveTextureIndex < static_cast<int32_t>(result.textures.size()))
    {
      sceneMat.emissiveTexture.index = result.textures[mat.emissiveTextureIndex].sceneIndex;
    }

    scene.materials.push_back(sceneMat);
    scene.materialMetadata.push_back(scene_shaderio::MATERIAL_FLAG_NONE);  // No special material metadata for loaded models
  }

  // Store geometry index
  result.geometryIndex = static_cast<uint32_t>(scene.geometryAddresses.size());

  // Add geometry addresses to scene (GPU-visible struct)
  scene_shaderio::Geometry geomAddresses{};
  geomAddresses.triangleCount            = result.totalTriangleCount;
  geomAddresses.vertexCount              = result.totalVertexCount;
  geomAddresses.numNonOMMVertices        = result.totalVertexCount;
  geomAddresses.positions                = result.vertexBuffer.address;
  geomAddresses.texcoordNormals          = result.texcoordNormalsBuffer.address;
  geomAddresses.triangles                = result.indexBuffer.address;
  geomAddresses.perTriangleMaterialIndex = result.perTriangleMaterialBuffer.address;

  scene.geometryAddresses.push_back(geomAddresses);

  // Store instance index and add instance metadata
  result.instanceIndex = static_cast<uint32_t>(scene.instances.size());

  scene_shaderio::InstanceMetadata instance{};
  instance.geometryIndex = result.geometryIndex;
  instance.materialIndex = result.materialStartIndex;  // Use first material

  scene.instances.push_back(instance);

  return true;
}

// Area-weighted vertex normals from the triangle list: every face adds its
// un-normalized cross product (whose magnitude is 2x the triangle area) to
// its three vertices.  Degenerate vertices fall back to +Y.
static void computeAreaWeightedNormals(const std::vector<glm::vec3>& positions,
                                       const std::vector<uint32_t>&  indices,
                                       std::vector<glm::vec3>&       outNormals)
{
  outNormals.assign(positions.size(), glm::vec3(0.0f));

  for(size_t i = 0; i + 2 < indices.size(); i += 3)
  {
    uint32_t i0 = indices[i];
    uint32_t i1 = indices[i + 1];
    uint32_t i2 = indices[i + 2];

    if(i0 >= positions.size() || i1 >= positions.size() || i2 >= positions.size())
      continue;

    glm::vec3 faceNormal = glm::cross(positions[i1] - positions[i0], positions[i2] - positions[i0]);
    outNormals[i0] += faceNormal;
    outNormals[i1] += faceNormal;
    outNormals[i2] += faceNormal;
  }

  for(glm::vec3& n : outNormals)
  {
    float len = glm::length(n);
    if(len > 0.0001f && std::isfinite(len))
      n /= len;
    else
      n = glm::vec3(0.0f, 1.0f, 0.0f);
  }
}

void GltfLoader::generateNormalsFromGeometry(MeshData& mesh)
{
  if(mesh.positions.empty() || mesh.indices.empty())
    return;

  computeAreaWeightedNormals(mesh.positions, mesh.indices, mesh.normals);
}

void GltfLoader::validateAndFixNormals(MeshData& mesh)
{
  if(mesh.positions.empty() || mesh.indices.empty() || mesh.normals.empty())
    return;

  // First pass: expected normals from the geometry (area-weighted).
  std::vector<glm::vec3> expectedNormals;
  computeAreaWeightedNormals(mesh.positions, mesh.indices, expectedNormals);

  // Second pass: replace ONLY degenerate/NaN authored normals (marked as zero
  // sentinels by extractNormals) with the geometry-derived normal. Valid
  // authored normals are left untouched — we deliberately do NOT reorient
  // normals against geometry here, since smooth-shaded meshes legitimately
  // differ from face normals and the renderer already forces double-sided
  // materials.
  uint32_t fixedCount = 0;
  for(size_t i = 0; i < mesh.normals.size(); ++i)
  {
    float len = glm::length(mesh.normals[i]);
    if(len < 0.0001f || !std::isfinite(len))
    {
      mesh.normals[i] = expectedNormals[i];
      fixedCount++;
    }
  }

  if(fixedCount > 0)
  {
    LOGI("GltfLoader: Regenerated %u degenerate vertex normals in mesh '%s'\n", fixedCount, mesh.name.c_str());
  }
}

void GltfLoader::computeBoundingBox(LoadResult& result)
{
  result.aabbMin = glm::vec3(FLT_MAX);
  result.aabbMax = glm::vec3(-FLT_MAX);

  for(const MeshData& mesh : result.meshes)
  {
    result.aabbMin = glm::min(result.aabbMin, mesh.aabbMin);
    result.aabbMax = glm::max(result.aabbMax, mesh.aabbMax);
  }
}
