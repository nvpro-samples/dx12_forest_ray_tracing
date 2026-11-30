/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/// @DOC_SKIP

#ifndef NVPRO_PBR_MAT_STRUCT_H
#define NVPRO_PBR_MAT_STRUCT_H 1

#include "func.h"
#include "dh_scn_desc.h"

struct PbrMaterial
{
  f16vec3   baseColor;  // base color
  float16_t opacity;    // 1 = opaque, 0 = fully transparent
  f16vec2   roughness;  // GGX alpha (perceptual roughness squared): 0 = smooth, 1 = rough (anisotropic: x = U, y = V)
  float16_t metallic;   // 0 = dielectric, 1 = metallic
  vec3      emissive;   // emissive color
  float16_t occlusion;  // occlusion factor

  f16vec3 N;   // shading normal
  f16vec3 T;   // shading tangent
  f16vec3 B;   // shading bitangent
  f16vec3 Ng;  // geometric normal

#ifdef USE_SIMPLE_GLTF_MATERIAL
  // Weight of a white dielectric specular layer, 0..1. The simple model
  // otherwise has no way to express "dark diffuse body with a bright specular
  // reflection", because metallic makes both lobes share baseColor -- so water
  // could either show its bed or reflect the sky, never both. Defaults to 0,
  // i.e. a plain metal/diffuse model.
  float specular;
#endif

#ifndef USE_SIMPLE_GLTF_MATERIAL
  float ior1;  // index of refraction : current medium (i.e. air)
  float ior2;  // index of refraction : the other side (i.e. glass)

  float dispersion;  // KHR_materials_dispersion

  float specular;       // weight of the dielectric specular layer
  vec3  specularColor;  // color of the dielectric specular layer
  float transmission;   // KHR_materials_transmission

  vec3  attenuationColor;     // KHR_materials_volume
  float attenuationDistance;  //
  bool  isThinWalled;         // thicknessFactor == 0

  float clearcoat;           // KHR_materials_clearcoat
  float clearcoatRoughness;  //
  vec3  Nc;                  // clearcoat normal

  float iridescence;
  float iridescenceIor;
  float iridescenceThickness;

  vec3  sheenColor;
  float sheenRoughness;

  float diffuseTransmissionFactor;
  vec3  diffuseTransmissionColor;
#endif
};

PbrMaterial defaultPbrMaterial()
{
  PbrMaterial mat;
  mat.baseColor = f16vec3(1.0F, 1.0F, 1.0F);
  mat.opacity   = float16_t(1.0F);
  mat.roughness = f16vec2(1.0F, 1.0F);
  mat.metallic  = float16_t(1.0F);
  mat.emissive  = vec3(0.0F, 0.0F, 0.0F);

  mat.N  = f16vec3(0.0F, 0.0F, 1.0F);
  mat.Ng = f16vec3(0.0F, 0.0F, 1.0F);
  mat.T  = f16vec3(1.0F, 0.0F, 0.0F);
  mat.B  = f16vec3(0.0F, 1.0F, 0.0F);

#ifdef USE_SIMPLE_GLTF_MATERIAL
  mat.specular = 0.0F;  // opt-in; see the field declaration
#endif

#ifndef USE_SIMPLE_GLTF_MATERIAL
  mat.ior1       = 1.0F;
  mat.ior2       = 1.5F;
  mat.dispersion = 0.0F;

  mat.specular      = 1.0F;
  mat.specularColor = vec3(1.0F, 1.0F, 1.0F);
  mat.transmission  = 0.0F;

  mat.attenuationColor    = vec3(1.0F, 1.0F, 1.0F);
  mat.attenuationDistance = 1.0F;
  mat.isThinWalled        = true;

  mat.clearcoat          = 0.0F;
  mat.clearcoatRoughness = 0.01F;
  mat.Nc                 = vec3(0.0F, 0.0F, 1.0F);

  mat.iridescence          = 0.0F;
  mat.iridescenceIor       = 1.5F;
  mat.iridescenceThickness = 0.1F;

  mat.sheenColor     = vec3(0.0F, 0.0F, 0.0F);
  mat.sheenRoughness = 0.0F;

  mat.diffuseTransmissionFactor = 0.0F;
  mat.diffuseTransmissionColor  = vec3(1.0F, 1.0F, 1.0F);
#endif
  mat.occlusion = float16_t(1.0F);

  return mat;
}

PbrMaterial defaultPbrMaterial(f16vec3 baseColor, float16_t metallic, float16_t roughness, f16vec3 N, f16vec3 Ng)
{
  PbrMaterial mat = defaultPbrMaterial();
  mat.baseColor   = baseColor;
  mat.metallic    = metallic;
  float16_t alpha = roughness * roughness;
  mat.roughness   = f16vec2(alpha, alpha);
  mat.Ng          = Ng;
  mat.N           = N;
  orthonormalBasis(mat.N, mat.T, mat.B);

  return mat;
}
#endif  // NVPRO_PBR_MAT_STRUCT_H
