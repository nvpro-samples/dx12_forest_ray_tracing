/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef DH_SCN_DESC_H
#define DH_SCN_DESC_H 1

#define USE_SIMPLE_GLTF_MATERIAL

/* @DOC_START
Common structures used to store glTF scenes in GPU buffers.
@DOC_END */

#ifdef __cplusplus
#include <cereal/cereal.hpp>
#include <glm/glm.hpp>

#define INLINE inline
using namespace glm;
// Serialization for glm::vec3
namespace cereal {
template <class Archive>
void serialize(Archive& ar, glm::vec4& v)
{
  ar(v.x, v.y, v.z, v.w);
}

template <class Archive>
void serialize(Archive& ar, glm::vec3& v)
{
  ar(v.x, v.y, v.z);
}

template <class Archive>
void serialize(Archive& ar, glm::uvec2& v)
{
  ar(v.x, v.y);
}

template <class Archive>
void serialize(Archive& ar, glm::uvec3& v)
{
  ar(v.x, v.y, v.z);
}


template <class Archive>
void serialize(Archive& ar, glm::vec2& v)
{
  ar(v.x, v.y);
}


// Serialization for glm::mat4
template <class Archive>
void serialize(Archive& ar, glm::mat4& m)
{
  ar(m[0][0], m[0][1], m[0][2], m[0][3], m[1][0], m[1][1], m[1][2], m[1][3], m[2][0], m[2][1], m[2][2], m[2][3],
     m[3][0], m[3][1], m[3][2], m[3][3]);
}

template <class Archive>
void serialize(Archive& ar, glm::mat2x3& m)
{
  ar(m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2]);
}


}  // namespace cereal


namespace nvpro_shaders {
using mat4   = glm::mat4;
using mat3   = glm::mat3;
using mat2x3 = glm::mat2x3;
using vec4   = glm::vec4;
using vec3   = glm::vec3;
using vec2   = glm::vec2;
#else
#include "glsl_compat.h"
#define INLINE
#endif  // __cplusplus

// This is the GLTF Node structure, but flattened
struct RenderNode
{
  mat4 objectToWorld;
  mat4 worldToObject;
  int  materialID;
  int  renderPrimID;
};

// This is all the information about a vertex buffer
struct VertexBuffers
{
  uint64_t positionAddress;
  uint64_t normalAddress;
  uint64_t colorAddress;
  uint64_t tangentAddress;
  uint64_t texCoord0Address;
  uint64_t texCoord1Address;
};

// This is the GLTF Primitive structure
struct RenderPrimitive
{
  uint64_t      indexAddress;
  VertexBuffers vertexBuffer;
};


// The scene description is a pointer to the material, render node and render primitive
// The buffers are all arrays of the above structures
struct SceneDescription
{
  uint64_t materialAddress;
  uint64_t renderNodeAddress;
  uint64_t renderPrimitiveAddress;
  uint64_t lightAddress;
  int      numLights;  // number of punctual lights
};

// alphaMode
#define ALPHA_OPAQUE 0
#define ALPHA_MASK 1
#define ALPHA_BLEND 2
struct GltfTextureInfo
{
#ifndef USE_SIMPLE_GLTF_MATERIAL
  mat2x3 uvTransform;  // 24 bytes (2x3 matrix)
#endif
  int index;     // 4 bytes
  int texCoord;  // 4 bytes

#ifdef __cplusplus
  template <class Archive>
  void serialize(Archive& ar)
  {
    ar(
#ifndef USE_SIMPLE_GLTF_MATERIAL
        uvTransform,
#endif
        index, texCoord);
  }
#endif

};  // 32 bytes with uvTransform, 8 bytes under USE_SIMPLE_GLTF_MATERIAL

INLINE GltfTextureInfo defaultGltfTextureInfo()
{
  GltfTextureInfo t;
#ifndef USE_SIMPLE_GLTF_MATERIAL
  t.uvTransform = mat2x3(1);
#endif
  t.index    = -1;
  t.texCoord = 0;
  return t;
}

// Offsets are for the full material; this project compiles USE_SIMPLE_GLTF_MATERIAL
// (124 bytes, pinned in tests/shaders/headers_shared.comp.hlsl and tests/dx12_backend_test.cpp).
struct GltfShadeMaterial
{
  vec4 pbrBaseColorFactor;  // offset 0   - 16 bytes    - glTF Core

  vec3  emissiveFactor;      // offset 16  - 12 bytes
  float normalTextureScale;  // offset 28  - 4 bytes

  float pbrRoughnessFactor;  // offset 32  - 4 bytes
  float pbrMetallicFactor;   // offset 36  - 4 bytes
  float occlusionStrength;   // offset 40  - 4 bytes
#ifndef USE_SIMPLE_GLTF_MATERIAL
  int   alphaMode;           // offset 44  - 4 bytes
  float alphaCutoff;         // offset 48  - 4 bytes
  float transmissionFactor;  // offset 52  - 4 bytes    - KHR_materials_transmission
#endif
  float ior;  // offset 56  - 4 bytes    - KHR_materials_ior
#ifndef USE_SIMPLE_GLTF_MATERIAL
  vec3  attenuationColor;             // offset 60  - 12 bytes   - KHR_materials_volume
  float thicknessFactor;              // offset 72  - 4 bytes
  float attenuationDistance;          // offset 76  - 4 bytes
  float clearcoatFactor;              // offset 80  - 4 bytes    - KHR_materials_clearcoat
  float clearcoatRoughness;           // offset 84  - 4 bytes
  vec3  specularColorFactor;          // offset 88  - 12 bytes   - KHR_materials_specular
  float specularFactor;               // offset 100 - 4 bytes
  int   unlit;                        // offset 104 - 4 bytes    - KHR_materials_unlit
  float iridescenceFactor;            // offset 108 - 4 bytes    - KHR_materials_iridescence
  float iridescenceThicknessMaximum;  // offset 112 - 4 bytes
  float iridescenceThicknessMinimum;  // offset 116 - 4 bytes
  float iridescenceIor;               // offset 120 - 4 bytes
  float anisotropyStrength;           // offset 124 - 4 bytes    - KHR_materials_anisotropy
  vec2  anisotropyRotation;           // offset 128 - 8 bytes
  float sheenRoughnessFactor;         // offset 136 - 4 bytes    - KHR_materials_sheen
  vec3  sheenColorFactor;             // offset 140 - 12 bytes
  float dispersion;                   // offset 152 - 4 bytes    - KHR_materials_dispersion
  vec4  pbrDiffuseFactor;             // offset 156 - 16 bytes   - KHR_materials_pbrSpecularGlossiness
  vec3  pbrSpecularFactor;            // offset 172 - 12 bytes
  int   usePbrSpecularGlossiness;     // offset 184 - 4 bytes
  float pbrGlossinessFactor;          // offset 188 - 4 bytes
  vec3  diffuseTransmissionColor;     // offset 192 - 12 bytes   - KHR_materials_diffuse_transmission
  float diffuseTransmissionFactor;    // offset 204 - 4 bytes
#endif
  int doubleSided;  // offset 208 - 4 bytes

  int backsideMaterialIndex;
#ifdef USE_SIMPLE_GLTF_MATERIAL
  uvec3 pad;
#endif

  // Texture infos (32 bytes each, 8 under USE_SIMPLE_GLTF_MATERIAL)
  GltfTextureInfo pbrBaseColorTexture;

  GltfTextureInfo normalTexture;
  GltfTextureInfo pbrMetallicRoughnessTexture;

  GltfTextureInfo displacementTexture;
  GltfTextureInfo emissiveTexture;  // Always available for emissive materials

  GltfTextureInfo occlusionTexture;
  vec2            pad0;
#ifndef USE_SIMPLE_GLTF_MATERIAL
  GltfTextureInfo transmissionTexture;
  GltfTextureInfo thicknessTexture;
  GltfTextureInfo clearcoatTexture;
  GltfTextureInfo clearcoatRoughnessTexture;
  GltfTextureInfo clearcoatNormalTexture;
  GltfTextureInfo specularTexture;
  GltfTextureInfo specularColorTexture;
  GltfTextureInfo iridescenceTexture;
  GltfTextureInfo iridescenceThicknessTexture;
  GltfTextureInfo anisotropyTexture;
  GltfTextureInfo sheenColorTexture;
  GltfTextureInfo sheenRoughnessTexture;
  GltfTextureInfo pbrDiffuseTexture;
  GltfTextureInfo pbrSpecularGlossinessTexture;
  GltfTextureInfo diffuseTransmissionTexture;       //
  GltfTextureInfo diffuseTransmissionColorTexture;  //
#endif

#ifdef __cplusplus
  template <class Archive>
  void serialize(Archive& ar)
  {
    ar(pbrBaseColorFactor, emissiveFactor, normalTextureScale, pbrRoughnessFactor, pbrMetallicFactor, occlusionStrength,
#ifndef USE_SIMPLE_GLTF_MATERIAL
       alphaMode, alphaCutoff, transmissionFactor, ior, attenuationColor, thicknessFactor, attenuationDistance,
       clearcoatFactor, clearcoatRoughness, specularColorFactor, specularFactor, unlit, iridescenceFactor,
       iridescenceThicknessMaximum, iridescenceThicknessMinimum, iridescenceIor, anisotropyStrength, anisotropyRotation,
       sheenRoughnessFactor, sheenColorFactor, dispersion, usePbrSpecularGlossiness, pbrDiffuseFactor,
       pbrSpecularFactor, pbrGlossinessFactor, diffuseTransmissionColor, diffuseTransmissionFactor,
#endif
       doubleSided,
#ifdef USE_SIMPLE_GLTF_MATERIAL
       ior,
#endif
       backsideMaterialIndex, pbrBaseColorTexture, normalTexture, pbrMetallicRoughnessTexture, displacementTexture,
       emissiveTexture, occlusionTexture
#ifndef USE_SIMPLE_GLTF_MATERIAL
       ,
       transmissionTexture, thicknessTexture, clearcoatTexture, clearcoatRoughnessTexture, clearcoatNormalTexture, specularTexture,
       specularColorTexture, iridescenceTexture, iridescenceThicknessTexture, anisotropyTexture, sheenColorTexture,
       sheenRoughnessTexture, pbrDiffuseTexture, pbrSpecularGlossinessTexture, diffuseTransmissionTexture, diffuseTransmissionColorTexture
#endif
    );
  }
#endif
};

INLINE GltfShadeMaterial defaultGltfMaterial()
{
  GltfShadeMaterial m;
  m.pbrBaseColorFactor = vec4(1, 1, 1, 1);
  m.emissiveFactor     = vec3(0, 0, 0);
  m.normalTextureScale = 1;
  m.pbrRoughnessFactor = 1;
  m.pbrMetallicFactor  = 1;
  m.occlusionStrength  = 1;
  m.ior                = 1.5;  // serialized in both builds
#ifndef USE_SIMPLE_GLTF_MATERIAL
  m.alphaMode                   = ALPHA_OPAQUE;
  m.alphaCutoff                 = 0.5;
  m.transmissionFactor          = 0;
  m.attenuationColor            = vec3(1, 1, 1);
  m.thicknessFactor             = 0;
  m.attenuationDistance         = 0;
  m.clearcoatFactor             = 0;
  m.clearcoatRoughness          = 0;
  m.specularFactor              = 0;
  m.specularColorFactor         = vec3(1, 1, 1);
  m.unlit                       = 0;
  m.iridescenceFactor           = 0;
  m.iridescenceThicknessMaximum = 100;
  m.iridescenceThicknessMinimum = 400;
  m.iridescenceIor              = 1.3f;
  m.anisotropyStrength          = 0;
  m.anisotropyRotation          = vec2(0, 0);
  m.sheenRoughnessFactor        = 0;
  m.sheenColorFactor            = vec3(0, 0, 0);
  m.dispersion                  = 0;
  m.usePbrSpecularGlossiness    = 0;
  m.pbrDiffuseFactor            = vec4(1, 1, 1, 1);
  m.pbrSpecularFactor           = vec3(1, 1, 1);
  m.pbrGlossinessFactor         = 1;
  m.diffuseTransmissionColor    = vec3(1, 1, 1);
  m.diffuseTransmissionFactor   = 0;
#endif

  m.doubleSided           = 1;
  m.backsideMaterialIndex = -1;  // -1 means no backside material

  m.pbrBaseColorTexture         = defaultGltfTextureInfo();
  m.normalTexture               = defaultGltfTextureInfo();
  m.pbrMetallicRoughnessTexture = defaultGltfTextureInfo();
  m.displacementTexture         = defaultGltfTextureInfo();
  m.emissiveTexture             = defaultGltfTextureInfo();
  m.occlusionTexture            = defaultGltfTextureInfo();
#ifndef USE_SIMPLE_GLTF_MATERIAL
  m.transmissionTexture             = defaultGltfTextureInfo();
  m.thicknessTexture                = defaultGltfTextureInfo();
  m.clearcoatTexture                = defaultGltfTextureInfo();
  m.clearcoatRoughnessTexture       = defaultGltfTextureInfo();
  m.clearcoatNormalTexture          = defaultGltfTextureInfo();
  m.specularTexture                 = defaultGltfTextureInfo();
  m.specularColorTexture            = defaultGltfTextureInfo();
  m.iridescenceTexture              = defaultGltfTextureInfo();
  m.iridescenceThicknessTexture     = defaultGltfTextureInfo();
  m.anisotropyTexture               = defaultGltfTextureInfo();
  m.sheenColorTexture               = defaultGltfTextureInfo();
  m.sheenRoughnessTexture           = defaultGltfTextureInfo();
  m.pbrDiffuseTexture               = defaultGltfTextureInfo();
  m.pbrSpecularGlossinessTexture    = defaultGltfTextureInfo();
  m.diffuseTransmissionTexture      = defaultGltfTextureInfo();
  m.diffuseTransmissionColorTexture = defaultGltfTextureInfo();
#endif

  return m;
}


#ifdef __cplusplus
}  // namespace nvpro_shaders
#endif

#endif
