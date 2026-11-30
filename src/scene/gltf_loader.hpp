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

#pragma once

#include <cfloat>
#include <string>
#include <vector>
#include <memory>
#include <glm/glm.hpp>
#include "resources.hpp"
#include "scene_dx12.hpp"

// Forward-declared so the per-phase private helpers below can take
// `tinygltf::Model` references without dragging the (heavy) tiny_gltf.h
// include into every TU that consumes this header.  The full include
// only fires inside gltf_loader.cpp.
namespace tinygltf {
class Model;
}

// --- GltfLoader phase profiler ------------------------------------------
// Set to 1 to accumulate per-phase timings (parse, geometry, materials,
// textures, buffers, BLAS) across every load() / loadCpu() / finishGpu() call.
// Off by default: the counters are atomics on a once-per-model path.
#define GLTF_LOADER_PROFILE 0
#if GLTF_LOADER_PROFILE
#include <atomic>
#include <chrono>
struct GltfLoaderProfile
{
  std::atomic<uint64_t> parseNs{0}, geometryNs{0}, materialsNs{0}, texturesNs{0}, gpuBuffersNs{0}, blasNs{0}, registerNs{0};
};
extern GltfLoaderProfile g_gltfLoaderProfile;
struct GltfLoaderScope
{
  std::atomic<uint64_t>&                sink;
  std::chrono::steady_clock::time_point t0;
  explicit GltfLoaderScope(std::atomic<uint64_t>& s)
      : sink(s)
      , t0(std::chrono::steady_clock::now())
  {
  }
  ~GltfLoaderScope()
  {
    sink.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(),
                   std::memory_order_relaxed);
  }
};
#define GLTF_LOADER_PROF_CONCAT2(a, b) a##b
#define GLTF_LOADER_PROF_CONCAT(a, b) GLTF_LOADER_PROF_CONCAT2(a, b)
#define GLTF_LOADER_PROF_SCOPE(field)                                                                                  \
  GltfLoaderScope GLTF_LOADER_PROF_CONCAT(gltfProfScope_, __LINE__)(g_gltfLoaderProfile.field)
#else
#define GLTF_LOADER_PROF_SCOPE(field)
#endif

// Single-file GLTF / GLB importer driven by tinygltf.  Owns nothing
// long-term: each call to `load` populates a caller-provided
// `LoadResult` with CPU-side mesh / material / texture arrays plus the
// matching GPU buffers and a single BLAS, and (when
// `registerWithScene` is set) registers everything into `SceneDx12`.
//
// Cadence: invoked on scene load for the aircraft and the scattered-object
// models. No per-frame work happens here.
class GltfLoader
{
public:
  struct MeshData
  {
    std::string name;

    // Geometry
    std::vector<glm::vec3> positions;
    std::vector<glm::vec3> normals;
    std::vector<glm::vec2> texCoords;
    std::vector<uint32_t>  indices;

    // Material reference (index into materials array)
    int32_t materialIndex = -1;

    // Bounding box
    glm::vec3 aabbMin{FLT_MAX};
    glm::vec3 aabbMax{-FLT_MAX};
  };

  struct MaterialData
  {
    std::string name;

    // PBR properties
    glm::vec4 baseColorFactor{1.0f};
    float     metallicFactor  = 0.0f;
    float     roughnessFactor = 1.0f;
    glm::vec3 emissiveFactor{0.0f};
    float     alphaCutoff = 0.5f;

    // Texture indices (-1 if not present)
    int32_t baseColorTextureIndex         = -1;
    int32_t metallicRoughnessTextureIndex = -1;
    int32_t normalTextureIndex            = -1;
    int32_t emissiveTextureIndex          = -1;

    // Texture coordinate sets (default to TEXCOORD_0)
    int32_t baseColorTexCoord         = 0;
    int32_t metallicRoughnessTexCoord = 0;
    int32_t normalTexCoord            = 0;
    int32_t emissiveTexCoord          = 0;
    int32_t occlusionTexCoord         = 0;
  };

  struct TextureData
  {
    std::string uri;
    int32_t     sceneIndex             = -1;     // populated post-`loadTextures`; -1 means failed/skipped
    bool        srgb                   = false;  // true for albedo / emissive; false for data textures (normal, MR)
    bool        alphaWeightedColorMips = false;

    // Populated only for GLB-embedded images; URIs reference files on disk.
    std::vector<unsigned char> embeddedData;
    int32_t                    width      = 0;
    int32_t                    height     = 0;
    int32_t                    components = 0;
  };

  // The result struct is the only thing the caller needs to keep alive
  // once `load` returns successfully: it owns the geometry buffers and BLAS
  // created from this file (`unload` releases them); textures and materials
  // belong to SceneDx12.
  struct LoadResult
  {
    bool        success = false;
    std::string errorMessage;
    std::string filePath;

    std::vector<MeshData>     meshes;
    std::vector<MaterialData> materials;
    std::vector<TextureData>  textures;

    dx12::Buffer vertexBuffer;  // packed positions for all meshes
    dx12::Buffer indexBuffer;
    dx12::Buffer texcoordNormalsBuffer;      // normals + UVs packed in `VertexTexcoordNormal` layout
    dx12::Buffer perTriangleMaterialBuffer;  // post-registration: indices into `SceneDx12::materials`

    // Pre-registration scratch: indices into `result.materials`; only
    // used until `registerWithScene` rebases them into scene-global indices.
    std::vector<int32_t> perTriangleMaterialIndicesRelative;

    dx12::AccelerationStructure blas;
    uint64_t                    blasAddress = 0;

    uint32_t geometryIndex       = 0;
    uint32_t materialStartIndex  = 0;
    uint32_t instanceIndex       = 0;
    uint32_t uniqueInstanceIndex = 0;

    uint32_t totalVertexCount   = 0;
    uint32_t totalTriangleCount = 0;
    uint32_t totalMeshCount     = 0;

    glm::vec3 aabbMin{FLT_MAX};
    glm::vec3 aabbMax{-FLT_MAX};
  };

  struct LoadOptions
  {
    bool  loadMaterials         = true;
    bool  loadTextures          = true;
    bool  compressTextures      = true;  // route through `SceneDx12` BC1/BC3 compressor
    bool  createBlas            = true;
    bool  registerWithScene     = true;
    bool  recenterForScattering = false;  // shift XZ to origin so scattering distributions don't reproduce model offset
    float embedBelowGroundRatio = 0.0f;   // 0.0 = entire model above ground after recentering, 1.0 = fully below

    // Compressed textures larger than this many texels per side drop their top mips (0: no limit).
    uint32_t maxTextureSize = 0;

    glm::vec4 defaultBaseColor{0.8f, 0.8f, 0.8f, 1.0f};
    float     defaultMetallic  = 0.0f;
    float     defaultRoughness = 0.5f;
  };

  GltfLoader()  = default;
  ~GltfLoader() = default;

  bool load(Resources& res, SceneDx12& scene, const std::string& filePath, LoadResult& result, const LoadOptions& options = {});
  void unload(Resources& res, LoadResult& result);

  // State-free mesh utilities -- public so the anonymous-namespace helpers in
  // gltf_loader.cpp can call them too. They operate purely on their argument.
  // generateNormalsFromGeometry rebuilds the whole normal array from faces;
  // validateAndFixNormals replaces only degenerate/NaN entries (zero sentinels
  // from extractNormals) with geometry-derived normals, keeping valid ones.
  static void generateNormalsFromGeometry(MeshData& mesh);
  static void validateAndFixNormals(MeshData& mesh);

private:
  bool loadGltfFile(const std::string& filePath, LoadResult& result);
  bool extractGeometry(LoadResult& result, const LoadOptions& options);
  bool extractMaterials(LoadResult& result, const LoadOptions& options);
  // A texture that fails to load is logged and keeps sceneIndex -1.
  void loadTextures(Resources& res, SceneDx12& scene, LoadResult& result, const std::string& basePath, const LoadOptions& options);
  [[nodiscard]] bool createGpuBuffers(Resources& res, LoadResult& result);
  [[nodiscard]] bool createBlas(Resources& res, LoadResult& result, const LoadOptions& options);
  bool               registerWithScene(Resources& res, SceneDx12& scene, LoadResult& result, const LoadOptions& options);

public:
  // `load` split into the part that only touches CPU memory and the part that
  // talks to the GPU / SceneDx12.  loadCpu holds no loader state and works purely
  // on its own LoadResult, so callers with many models can run it across
  // threads and then drive finishGpu serially; load() runs the two back to
  // back.
  bool loadCpu(const std::string& filePath, LoadResult& result, const LoadOptions& options);
  bool finishGpu(Resources& res, SceneDx12& scene, LoadResult& result, const LoadOptions& options);

  // Resolved paths of the external texture files this result references, for
  // callers that want to warm SceneDx12's decode cache before finishGpu.
  static std::vector<std::string> collectExternalTexturePaths(const LoadResult& result);

private:
  void computeBoundingBox(LoadResult& result);

  // Per-phase helpers backing `extractGeometry`; these are the only
  // `tinygltf::Model` references in the header (hence the forward
  // declaration above).  Phases, in call order:
  //   1. parseGltfModel        — disk → in-memory tinygltf::Model
  //   2. computeWorldTransforms — graph walk from the default scene's roots,
  //                              fills the per-node mat4 array and reached flags
  //   3. extractMaterialsFromModel — flatten tinygltf materials into MaterialData
  //   4. extractMeshesFromNodes — per-mesh vertex/index decode (calls
  //                              the anonymous-namespace `extractMeshWithTransform`)
  //   5. recenterMeshesForScattering — XZ + partial-Y AABB recenter
  //   6. extractTextureMetadata — sRGB inference + per-texture metadata
  bool parseGltfModel(LoadResult& result, tinygltf::Model& model);
  void computeWorldTransforms(const tinygltf::Model& model, std::vector<glm::mat4>& nodeWorldTransforms, std::vector<bool>& nodeReached);
  void extractMaterialsFromModel(const tinygltf::Model& model, LoadResult& result);
  bool extractMeshesFromNodes(const tinygltf::Model&        model,
                              const std::vector<glm::mat4>& nodeWorldTransforms,
                              const std::vector<bool>&      nodeReached,
                              LoadResult&                   result);
  void recenterMeshesForScattering(LoadResult& result, const LoadOptions& options);
  void extractTextureMetadata(const tinygltf::Model& model, LoadResult& result);
};
