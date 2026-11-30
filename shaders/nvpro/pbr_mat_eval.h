/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* @DOC_START
This file takes the incoming `GltfShadeMaterial` (material uploaded in a buffer) and
evaluates it, basically sampling the textures, and returns the struct `PbrMaterial`
which is used by the BSDF functions to evaluate and sample the material.
@DOC_END */

// Customized copy of nvpro_core's nvvkhl/shaders/pbr_mat_eval.h (see README.md): adds the triplanar /
// stochastic-tiling code path used by the terrain shaders, and pulls in
// `terrain/terrain_shaderio.h` for the multi-scale displacement constants.

#ifndef MAT_EVAL_H
#define MAT_EVAL_H 1

#include "pbr_mat_struct.h"
#include "terrain/terrain_shaderio.h"

#ifdef __cplusplus
#include <glm/glm.hpp>
#include "dh_scn_desc.h"
using namespace glm;
using namespace nvpro_shaders;

#define out
#define in
#else
#include "heap_resources.h"
#include "misc_utils.h"  // HEAP_PAIR_* sampler-pair accessors
#endif

struct MeshState
{
  f16vec3 N;   // Normal
  f16vec3 T;   // Tangent
  f16vec3 B;   // Bitangent
  f16vec3 Ng;  // Geometric normal
#ifndef USE_SIMPLE_GLTF_MATERIAL
  vec2 tc[2];  // Texture coordinates
  bool isInside;
#else
  vec2 tc[1];  // Texture coordinates, only one set
#endif
};

#ifndef TRIPLANAR_STATE_DEFINED
#define TRIPLANAR_STATE_DEFINED 1
struct TriplanarState
{
  vec3 position;
  vec3 normal;
  uint enabled;
};

static TriplanarState g_triplanarState = {vec3(0.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), 0u};

bool useTriplanar()
{
  return g_triplanarState.enabled != 0u;
}

vec3 triplanarWeights(vec3 normal)
{
  vec3 w = abs(normal);
  w      = max(w, vec3(0.0001, 0.0001, 0.0001));
  w      = pow(w, vec3(4.0, 4.0, 4.0));
  return w / (w.x + w.y + w.z);
}

vec2 applyUvTransform(vec2 uv, GltfTextureInfo tinfo)
{
#ifndef USE_SIMPLE_GLTF_MATERIAL
  return vec2(vec3(uv, 1.0) * tinfo.uvTransform);
#else
  return uv;
#endif
}

/* @DOC_START
# `MAT_EVAL_TEXTURE` Define
> Function-like macro evaluating to the `(imageSlot, samplerSlot)` heap pair
> of a bindless texture index, consumed through the HEAP_PAIR_* accessors of
> misc_utils.h.  Descriptor-heap shaders (RT, terrain, forest, etc.) define it
> before the first include to resolve the pair from their own slot table; the
> default below names heap slot 0 and only keeps the header compilable alone.
>
> Every texture fetch in this file and in the project's material helpers goes
> through `MAT_EVAL_TEXTURE(idx)`, so swapping the slot table only requires
> redefining this macro.
@DOC_END */
#ifndef MAT_EVAL_TEXTURE
#define MAT_EVAL_TEXTURE(idx) 0u, 0u
#endif

// Defined before the texture-sampling helpers so each of them can guard
// against invalid material texture indices. Backends can override the
// definition to include their own bindless table bounds.
bool isTexturePresent(in GltfTextureInfo tinfo)
{
#ifdef MAT_EVAL_TEXTURE_PRESENT
  return MAT_EVAL_TEXTURE_PRESENT(tinfo);
#else
  return tinfo.index > -1;
#endif
}


#ifndef STOCHASTIC_TILING_CELL_SIZE
#define STOCHASTIC_TILING_CELL_SIZE 2.0
#endif

#ifndef TERRAIN_TRIPLANAR_FAST_STOCHASTIC
#define TERRAIN_TRIPLANAR_FAST_STOCHASTIC 1
#endif

// Triplanar axis weight threshold: axes with weight below this are skipped.
// With pow-4 weighting, 0.01 corresponds to a normal component of ~0.3 along
// that axis, contributing <1% visually.  Set to 0.0 to disable culling.
#ifndef TRIPLANAR_WEIGHT_THRESHOLD
#define TRIPLANAR_WEIGHT_THRESHOLD 0.01
#endif

// Stochastic tiling uses a non-axis-aligned simplex (triangular) grid with
// continuous per-vertex rotation. Falls back to plain textureGrad when 0,
// useful for A/B comparison against the simplex path.
#ifndef STOCHASTIC_USE_SIMPLEX_GRID
#define STOCHASTIC_USE_SIMPLEX_GRID 1
#endif

#if STOCHASTIC_HASH_USE_NOISE_TEXTURE

// Per-cell hash from a single noise-texture lookup. Returns
// (theta in [0, 2pi], offsetU in [0, 1], offsetV in [0, 1]). The including
// shader defines MAT_EVAL_NOISE_TEXTURE_3D as the slot pair of its noise volume.
vec3 _stochCellHash(vec2 cell, float seedOffset)
{
  vec3 uvw = fract(vec3(cell + seedOffset, dot(cell, vec2(1.7320508, 3.1415927))) * vec3(0.31830989, 0.22677568, 0.78539816));
  float h = HEAP_PAIR_TEX_SAMPLE_LOD_3D(MAT_EVAL_NOISE_TEXTURE_3D, uvw, 0.0).r * 0.5 + 0.5;
  return vec3(h * 6.2831853, fract(h * 7.461), fract(h * 13.91));
}

#else

// ALU fallback: integer-based (PCG-style) hashes, no texture dependency.
uint stochasticPcgHash(uint v)
{
  uint state = v * 747796405u + 2891336453u;
  uint word  = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

uint stochasticPcgHash2to1(uvec2 v)
{
  return stochasticPcgHash(v.x + stochasticPcgHash(v.y));
}

vec2 stochasticHash22(vec2 p)
{
  uvec2 u = uvec2(floatBitsToUint(p.x), floatBitsToUint(p.y));
  uint  h = stochasticPcgHash2to1(u);
  return vec2(float(h), float(stochasticPcgHash(h))) / 4294967295.0;
}

// Per-cell hash from two PCG taps. Returns
// (theta in [0, 2pi], offsetU in [0, 1], offsetV in [0, 1]).
vec3 _stochCellHash(vec2 cell, float seedOffset)
{
  vec2 h1 = stochasticHash22(cell + seedOffset);
  vec2 h2 = stochasticHash22(cell + 91.7 + seedOffset);
  return vec3(h1.x * 6.2831853, h1.y, h2.x);
}

#endif

#if STOCHASTIC_USE_SIMPLEX_GRID

// Fixed off-axis rotation applied to UV before computing the cell grid.
// ~22.5 deg, deliberately not aligned with world XZ axes or the 45 deg
// triplanar projections so cell seams don't land on world axes.
static const float STOCHASTIC_GRID_ROT_C = 0.92387953;  // cos(22.5 deg)
static const float STOCHASTIC_GRID_ROT_S = 0.38268343;  // sin(22.5 deg)

vec2 _stochGridPreRotate(vec2 uv)
{
  return vec2(uv.x * STOCHASTIC_GRID_ROT_C - uv.y * STOCHASTIC_GRID_ROT_S, uv.x * STOCHASTIC_GRID_ROT_S + uv.y * STOCHASTIC_GRID_ROT_C);
}

// Inverse rotation: brings a tangent-frame XY pair back to world UV axes
// after the per-sample _stochGridPreRotate. Used by normal-map decoding.
vec2 _stochGridPostRotate(vec2 xy)
{
  return vec2(xy.x * STOCHASTIC_GRID_ROT_C + xy.y * STOCHASTIC_GRID_ROT_S, -xy.x * STOCHASTIC_GRID_ROT_S + xy.y * STOCHASTIC_GRID_ROT_C);
}

// Perlin's simplex skew constants for a 2D triangular lattice.
static const float STOCH_SIMPLEX_F2 = 0.36602540378;  // 0.5 * (sqrt(3) - 1)
static const float STOCH_SIMPLEX_G2 = 0.21132486540;  // (3 - sqrt(3)) / 6

// Returns the 3 simplex vertex anchors (in original UV-cell space) that
// surround `scaledUv`, their integer hash keys (in skewed space), and
// smooth barycentric-style weights that sum to 1. Replaces the 4-tap
// axis-aligned bilinear grid with a 3-tap triangular grid.
void _stochSimplexVertices(vec2 scaledUv, out vec2 v0, out vec2 v1, out vec2 v2, out vec2 k0, out vec2 k1, out vec2 k2, out vec3 weights)
{
  vec2 s = scaledUv + (scaledUv.x + scaledUv.y) * STOCH_SIMPLEX_F2;
  vec2 i = floor(s);
  vec2 f = s - i;

  vec2 ij1 = (f.x > f.y) ? vec2(1.0, 0.0) : vec2(0.0, 1.0);

  k0 = i;
  k1 = i + ij1;
  k2 = i + 1.0;

  float t0 = (i.x + i.y) * STOCH_SIMPLEX_G2;
  v0       = k0 - t0;
  v1       = k1 - (t0 + STOCH_SIMPLEX_G2);
  v2       = k2 - (t0 + 2.0 * STOCH_SIMPLEX_G2);

  vec2 d0 = scaledUv - v0;
  vec2 d1 = scaledUv - v1;
  vec2 d2 = scaledUv - v2;

  float w0 = max(0.5 - dot(d0, d0), 0.0);
  float w1 = max(0.5 - dot(d1, d1), 0.0);
  float w2 = max(0.5 - dot(d2, d2), 0.0);
  w0 *= w0;
  w1 *= w1;
  w2 *= w2;
  float wsum = w0 + w1 + w2;
  weights    = vec3(w0, w1, w2) / max(wsum, 1e-6);
}

// Picks the simplex vertex (and its hash key) with the largest weight, i.e. the
// one closest to the sample point.
void _stochNearestVertex(vec3 w, vec2 v0, vec2 v1, vec2 v2, vec2 k0, vec2 k1, vec2 k2, out vec2 vBest, out vec2 kBest)
{
  vBest = v0;
  kBest = k0;
  if(w.y > w.x && w.y >= w.z)
  {
    vBest = v1;
    kBest = k1;
  }
  else if(w.z > w.x)
  {
    vBest = v2;
    kBest = k2;
  }
}

// Sample at one simplex vertex with continuous rotation + offset.
vec4 _stochSampleVertexGrad(in GltfTextureInfo tinfo, vec2 scaledUv, vec2 vertex, vec2 hashKey, float cellSize, float seedOffset, vec4 diff)
{
  // See the guard in sampleTriplanarTextureScale: a bindless dereference of
  // tinfo.index == -1 sporadically traps the SM on the LDG that feeds TXD.
  if(!isTexturePresent(tinfo))
    return vec4(0.0, 0.0, 0.0, 0.0);

  vec3  h        = _stochCellHash(hashKey, seedOffset);
  float cs       = cos(h.x);
  float sn       = sin(h.x);
  vec2  local    = scaledUv - vertex;
  vec2  rotated  = vec2(local.x * cs - local.y * sn, local.x * sn + local.y * cs);
  vec2  sampleUv = (vertex + rotated + vec2(h.y, h.z)) * cellSize;

  // Rotate the derivatives into the sampling frame.
  //
  // d(sampleUv)/d(uv) is R_cell * R_grid: the /cellSize and *cellSize cancel,
  // but the fixed grid pre-rotation and the random per-cell rotation (h.x, a
  // full 0..2pi) do not.  Handing textureGrad the unrotated screen-space
  // derivative leaves the anisotropic footprint pointing the wrong way -- and a
  // different wrong way in each of the three cells blended per sample.  The
  // hardware cannot track a footprint it has been misinformed about, so it
  // widens toward an isotropic kernel to avoid aliasing, and the texture comes
  // back over-blurred.  The error scales with anisotropy, so it is invisible
  // head-on and worst at grazing angles and distance -- which is where terrain
  // is viewed almost all of the time.
  vec2 gx = _stochGridPreRotate(diff.xy);
  vec2 gy = _stochGridPreRotate(diff.zw);
  gx      = vec2(gx.x * cs - gx.y * sn, gx.x * sn + gx.y * cs);
  gy      = vec2(gy.x * cs - gy.y * sn, gy.x * sn + gy.y * cs);
  return HEAP_PAIR_TEX_SAMPLE_GRAD_2D(MAT_EVAL_TEXTURE(tinfo.index), sampleUv, gx, gy);
}

vec4 sampleStochasticTextureGradLayer(in GltfTextureInfo tinfo, vec2 uv, vec4 diff, float cellSize, float seedOffset)
{
  vec2 rotated  = _stochGridPreRotate(uv);
  vec2 scaledUv = rotated / cellSize;

  vec2 v0, v1, v2, k0, k1, k2;
  vec3 w;
  _stochSimplexVertices(scaledUv, v0, v1, v2, k0, k1, k2, w);

  vec4 a0 = _stochSampleVertexGrad(tinfo, scaledUv, v0, k0, cellSize, seedOffset, diff);
  vec4 a1 = _stochSampleVertexGrad(tinfo, scaledUv, v1, k1, cellSize, seedOffset, diff);
  vec4 a2 = _stochSampleVertexGrad(tinfo, scaledUv, v2, k2, cellSize, seedOffset, diff);

  return a0 * w.x + a1 * w.y + a2 * w.z;
}

vec4 sampleStochasticTextureGradLayerFast(in GltfTextureInfo tinfo, vec2 uv, vec4 diff, float cellSize, float seedOffset)
{
  vec2 rotated  = _stochGridPreRotate(uv);
  vec2 scaledUv = rotated / cellSize;

  vec2 v0, v1, v2, k0, k1, k2;
  vec3 w;
  _stochSimplexVertices(scaledUv, v0, v1, v2, k0, k1, k2, w);

  vec2 vBest, kBest;
  _stochNearestVertex(w, v0, v1, v2, k0, k1, k2, vBest, kBest);

  return _stochSampleVertexGrad(tinfo, scaledUv, vBest, kBest, cellSize, seedOffset, diff);
}

#else  // !STOCHASTIC_USE_SIMPLEX_GRID

// Fallback: plain textureGrad (no stochastic randomization). Useful only
// for A/B comparison against the simplex path -- shows raw repeating texture.
vec4 sampleStochasticTextureGradLayer(in GltfTextureInfo tinfo, vec2 uv, vec4 diff, float cellSize, float seedOffset)
{
  if(!isTexturePresent(tinfo))
    return vec4(0.0, 0.0, 0.0, 0.0);
  return HEAP_PAIR_TEX_SAMPLE_GRAD_2D(MAT_EVAL_TEXTURE(tinfo.index), uv, diff.xy, diff.zw);
}

vec4 sampleStochasticTextureGradLayerFast(in GltfTextureInfo tinfo, vec2 uv, vec4 diff, float cellSize, float seedOffset)
{
  if(!isTexturePresent(tinfo))
    return vec4(0.0, 0.0, 0.0, 0.0);
  return HEAP_PAIR_TEX_SAMPLE_GRAD_2D(MAT_EVAL_TEXTURE(tinfo.index), uv, diff.xy, diff.zw);
}

#endif  // STOCHASTIC_USE_SIMPLEX_GRID

// Helper: sample one triplanar scale level, skipping axes with negligible weight.
vec4 sampleTriplanarTextureScale(in GltfTextureInfo tinfo, vec4 diff, vec3 w, vec3 pos, float seedOffset)
{
  // Defensive guard: defaultGltfTextureInfo() initializes index to -1 when no
  // texture is bound, and an unguarded bindless LDG at index -1 is OOB and
  // sporadically traps the SM on the LDG that feeds TXD. evaluateMaterial
  // guards its call sites, but inlined / divergent control flow can still leave
  // inactive lanes with index == -1 reaching this load, so re-check here to
  // make the helper safe in isolation.
  if(!isTexturePresent(tinfo))
    return vec4(0.0, 0.0, 0.0, 0.0);

  vec4 accum = vec4(0.0, 0.0, 0.0, 0.0);
  if(w.x > 0.0)
  {
    vec2 uvX   = applyUvTransform(pos.zy, tinfo);
    vec4 sampX = TERRAIN_TRIPLANAR_FAST_STOCHASTIC != 0 ?
                     sampleStochasticTextureGradLayerFast(tinfo, uvX, diff, STOCHASTIC_TILING_CELL_SIZE, seedOffset) :
                     sampleStochasticTextureGradLayer(tinfo, uvX, diff, STOCHASTIC_TILING_CELL_SIZE, seedOffset);
    accum += sampX * w.x;
  }
  if(w.y > 0.0)
  {
    vec2 uvY   = applyUvTransform(pos.xz, tinfo);
    vec4 sampY = TERRAIN_TRIPLANAR_FAST_STOCHASTIC != 0 ?
                     sampleStochasticTextureGradLayerFast(tinfo, uvY, diff, STOCHASTIC_TILING_CELL_SIZE, seedOffset) :
                     sampleStochasticTextureGradLayer(tinfo, uvY, diff, STOCHASTIC_TILING_CELL_SIZE, seedOffset);
    accum += sampY * w.y;
  }
  if(w.z > 0.0)
  {
    vec2 uvZ   = applyUvTransform(pos.xy, tinfo);
    vec4 sampZ = TERRAIN_TRIPLANAR_FAST_STOCHASTIC != 0 ?
                     sampleStochasticTextureGradLayerFast(tinfo, uvZ, diff, STOCHASTIC_TILING_CELL_SIZE, seedOffset) :
                     sampleStochasticTextureGradLayer(tinfo, uvZ, diff, STOCHASTIC_TILING_CELL_SIZE, seedOffset);
    accum += sampZ * w.z;
  }
  return accum;
}

// Scale count for the terrain ALBEDO triplanar, separate from the normal path's
// TERRAIN_TRIPLANAR_TWO_SCALE (raytrace_common.h sets two normal scales for the
// ray-tracing shaders): the third scale (16x stretch, 61% of the weight) smears
// the albedo's dark regions into meter-scale blobs on slopes.
#ifndef TERRAIN_ALBEDO_TRIPLANAR_TWO_SCALE
#define TERRAIN_ALBEDO_TRIPLANAR_TWO_SCALE 1
#endif
vec4 sampleTriplanarTexture(in GltfTextureInfo tinfo, vec4 diff)
{
  vec3 nrm = normalize(g_triplanarState.normal);
  vec3 w   = triplanarWeights(nrm);

  // Cull axes with negligible weight and renormalize.
  w.x = w.x > TRIPLANAR_WEIGHT_THRESHOLD ? w.x : 0.0;
  w.y = w.y > TRIPLANAR_WEIGHT_THRESHOLD ? w.y : 0.0;
  w.z = w.z > TRIPLANAR_WEIGHT_THRESHOLD ? w.z : 0.0;
  w /= max(w.x + w.y + w.z, 1e-6);

  // Each layer samples position * scale, so its UV gradient is the footprint
  // times the same scale; the unscaled `diff` would read the 4x-stretched
  // layer two mips too blurry (the normal path lowers its mip by log2(scale)).
  vec4 s0 = sampleTriplanarTextureScale(tinfo, diff * TERRAIN_DISP_MS_SCALE0, w,
                                        g_triplanarState.position * TERRAIN_DISP_MS_SCALE0, 0.0);
  vec4 s1 = sampleTriplanarTextureScale(tinfo, diff * TERRAIN_DISP_MS_SCALE1, w,
                                        g_triplanarState.position * TERRAIN_DISP_MS_SCALE1, 37.0);

#if !TERRAIN_ALBEDO_TRIPLANAR_TWO_SCALE
  vec4 s2 = sampleTriplanarTextureScale(tinfo, diff * TERRAIN_DISP_MS_SCALE2, w,
                                        g_triplanarState.position * TERRAIN_DISP_MS_SCALE2, 73.0);
#endif

  // Weighted average, NOT normalize(): this returns color data (base color,
  // metallic-roughness, occlusion), where the magnitude is the value. The
  // sampleTriplanarNormal* helpers in raytrace_forest_utils.h normalize because
  // a normal only carries direction; here it would darken every multi-scale
  // texel (alpha = 1 dominates the vec4 length).
// #if, not #ifdef: the macro is always defined (to 1 above when nothing set it),
// so #ifdef would make the two-scale branch unconditional.
#if TERRAIN_ALBEDO_TRIPLANAR_TWO_SCALE
  float wsum = TERRAIN_DISP_MS_WEIGHT0 + TERRAIN_DISP_MS_WEIGHT1;
  return (s0 * TERRAIN_DISP_MS_WEIGHT0 + s1 * TERRAIN_DISP_MS_WEIGHT1) / max(wsum, 1e-6);
#else
  // Normalize by the weight sum, as in the two-scale branch.
  float wsum = TERRAIN_DISP_MS_WEIGHT0 + TERRAIN_DISP_MS_WEIGHT1 + TERRAIN_DISP_MS_WEIGHT2;
  return (s0 * TERRAIN_DISP_MS_WEIGHT0 + s1 * TERRAIN_DISP_MS_WEIGHT1 + s2 * TERRAIN_DISP_MS_WEIGHT2) / max(wsum, 1e-6);
#endif
}

#endif


/* @DOC_START
# `NO_TEXTURES` Define
> Define this before including `pbr_mat_eval.h` to use a color of `vec4(1.0f)`
> for everything instead of reading textures.
@DOC_END */
#ifndef NO_TEXTURES
#define USE_TEXTURES
#endif


#ifndef USE_SIMPLE_GLTF_MATERIAL
vec4 getTexture(in GltfTextureInfo tinfo, in vec2 tc[2], vec4 diff)
{
#ifdef USE_TEXTURES
  // Guard against tinfo.index == -1: resolving that index reads past the
  // bindless slot table and the sample that follows can trap the SM.
  if(!isTexturePresent(tinfo))
  {
    return vec4(1.0F, 1.0F, 1.0F, 1.0F);
  }
  if(useTriplanar())
  {
    return sampleTriplanarTexture(tinfo, diff);
  }
  // KHR_texture_transform
  vec2 texCoord = vec2(vec3(tc[tinfo.texCoord], 1) * tinfo.uvTransform);

  return HEAP_PAIR_TEX_SAMPLE_GRAD_2D(MAT_EVAL_TEXTURE(tinfo.index), texCoord, diff.xy, diff.zw);
#else
  return vec4(1.0F, 1.0F, 1.0F, 1.0F);
#endif
}
#else
vec4 getTexture(in GltfTextureInfo tinfo, in vec2 tc[1], vec4 diff)
{
#ifdef USE_TEXTURES
  // Guard against tinfo.index == -1: resolving that index reads past the
  // bindless slot table and the sample that follows can trap the SM.
  if(!isTexturePresent(tinfo))
  {
    return vec4(1.0F, 1.0F, 1.0F, 1.0F);
  }

  if(useTriplanar())
  {
    return sampleTriplanarTexture(tinfo, diff);
  }

  vec2 texCoord = tc[0];
  return HEAP_PAIR_TEX_SAMPLE_GRAD_2D(MAT_EVAL_TEXTURE(tinfo.index), texCoord, diff.xy, diff.zw);
#else
  return vec4(1.0F, 1.0F, 1.0F, 1.0F);
#endif
}


#endif

/* @DOC_START
* Convert PBR specular glossiness to metallic-roughness
* @DOC_END */
vec3 convertSGToMR(vec3 diffuseColor, vec3 specularColor, float glossiness, out float metallic, out vec2 roughness)
{
  const float dielectricSpecular = 0.04f;  // F0 for dielectrics

  float specularIntensity = max(specularColor.r, max(specularColor.g, specularColor.b));
  float isMetal           = smoothstep(dielectricSpecular + 0.01f, dielectricSpecular + 0.05f, specularIntensity);
  metallic                = isMetal;

  vec3 baseColor;
  if(metallic > 0.0f)
  {
    // Metallic: Use specular as base color
    baseColor = specularColor;
  }
  else
  {
    // Non-metallic: Correct diffuse color for energy conservation
    baseColor = diffuseColor / (1.0f - dielectricSpecular * (1.0f - metallic));
    baseColor = clamp(baseColor, 0.0f, 1.0f);
  }

  float r   = 1.0f - glossiness;
  roughness = vec2(r * r, r * r);

  return baseColor;
}

/* @DOC_START
# `MICROFACET_MIN_ROUGHNESS` Define
> Minimum roughness for microfacet models.

This protects microfacet code from dividing by 0, as well as from numerical
instability around roughness == 0. However, it also means even roughness-0
surfaces will be rendered with a tiny amount of roughness.

This value is ad-hoc; it could probably be lowered without issue.
@DOC_END */
#define MICROFACET_MIN_ROUGHNESS 0.0014142f

/* @DOC_START
# Function `evaluateMaterial`
> From the incoming `material` and `mesh` info, return a `PbrMaterial` struct
> for the BSDF system.
@DOC_END */
PbrMaterial evaluateMaterial(in GltfShadeMaterial material, MeshState state, vec4 diff)
{
  // Default-constructed rather than declared bare: the body below assigns only
  // the fields the active material model uses, and a bare declaration leaves
  // everything else undefined.
  PbrMaterial pbrMat = defaultPbrMaterial();

#ifndef USE_SIMPLE_GLTF_MATERIAL
  if(material.usePbrSpecularGlossiness != 0)
  {
    // KHR_materials_pbrSpecularGlossiness: deprecated but still used in many places
    vec4  diffuse    = material.pbrDiffuseFactor;
    float glossiness = material.pbrGlossinessFactor;
    vec3  specular   = material.pbrSpecularFactor;

    if(isTexturePresent(material.pbrDiffuseTexture))
    {
      diffuse *= getTexture(material.pbrDiffuseTexture, state.tc, diff);
    }

    if(isTexturePresent(material.pbrSpecularGlossinessTexture))
    {
      vec4 specularGlossinessSample = getTexture(material.pbrSpecularGlossinessTexture, state.tc, diff);
      specular *= specularGlossinessSample.rgb;
      glossiness *= specularGlossinessSample.a;
    }

    pbrMat.baseColor = convertSGToMR(diffuse.rgb, specular, glossiness, pbrMat.metallic, pbrMat.roughness);
    pbrMat.opacity   = diffuse.a;
  }
  else
#endif
  {
    // Base Color/Albedo may be defined from a base texture or a flat color
    vec4 baseColor = material.pbrBaseColorFactor;
    if(isTexturePresent(material.pbrBaseColorTexture))
    {
      baseColor *= getTexture(material.pbrBaseColorTexture, state.tc, diff);
    }
    pbrMat.baseColor = f16vec3(baseColor.rgb);
    pbrMat.opacity   = float16_t(baseColor.a);

    // Metallic-Roughness
    float roughness = material.pbrRoughnessFactor;
    float metallic  = material.pbrMetallicFactor;
    if(isTexturePresent(material.pbrMetallicRoughnessTexture))
    {
      // Roughness is stored in the 'g' channel, metallic is stored in the 'b' channel.
      vec4 metallicRoughnessSample = getTexture(material.pbrMetallicRoughnessTexture, state.tc, diff);
      roughness *= metallicRoughnessSample.g;
      metallic *= metallicRoughnessSample.b;
    }
    roughness        = max(roughness, MICROFACET_MIN_ROUGHNESS);
    float16_t alpha  = float16_t(roughness * roughness);  // Square roughness for the microfacet model
    pbrMat.roughness = f16vec2(alpha, alpha);
    pbrMat.metallic  = float16_t(clamp(metallic, 0.0F, 1.0F));
  }


  // Occlusion Map
  pbrMat.occlusion = float16_t(material.occlusionStrength);
  if(isTexturePresent(material.occlusionTexture))
  {
    float occlusion       = getTexture(material.occlusionTexture, state.tc, diff).r;
    float occlusionFactor = 1.0 + material.occlusionStrength * (occlusion - 1.0);
    pbrMat.occlusion      = float16_t(occlusionFactor);
  }
  // Normal Map
  pbrMat.N                = state.N;
  pbrMat.T                = state.T;
  pbrMat.B                = state.B;
  pbrMat.Ng               = state.Ng;
  bool needsTangentUpdate = false;

  if(isTexturePresent(material.normalTexture))
  {
    vec3 normal_vector = getTexture(material.normalTexture, state.tc, diff).xyz;
    normal_vector      = normal_vector * 2.0F - 1.0F;
    normal_vector *= vec3(material.normalTextureScale, material.normalTextureScale, 1.0F);
    mat3 tbn          = mat3Cols(vec3(state.T), vec3(state.B), vec3(state.N));
    vec3 mappedNormal = normalize(mulMV(tbn, normal_vector));
    // Keep mapped normal in the geometric hemisphere to avoid flips.
    if(dot(mappedNormal, vec3(state.Ng)) < 0.0F)
      mappedNormal = -mappedNormal;
    pbrMat.N = f16vec3(mappedNormal);

    // Mark that we need to update T and B due to normal perturbation
    needsTangentUpdate = true;
  }

  // Emissive term
  pbrMat.emissive = material.emissiveFactor;
  if(isTexturePresent(material.emissiveTexture))
  {
    pbrMat.emissive *= getTexture(material.emissiveTexture, state.tc, diff).rgb;
  }
  pbrMat.emissive = max(vec3(0.0F, 0.0F, 0.0F), pbrMat.emissive);


#ifndef USE_SIMPLE_GLTF_MATERIAL
  // KHR_materials_specular
  // https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_materials_specular
  pbrMat.specularColor = material.specularColorFactor;
  if(isTexturePresent(material.specularColorTexture))
  {
    pbrMat.specularColor *= getTexture(material.specularColorTexture, state.tc, diff).rgb;
  }

  // KHR_materials_specular
  pbrMat.specular = material.specularFactor;
  if(isTexturePresent(material.specularTexture))
  {
    pbrMat.specular *= getTexture(material.specularTexture, state.tc, diff).a;
  }
#endif

#ifndef USE_SIMPLE_GLTF_MATERIAL
  // Dielectric Specular
  float ior1 = 1.0F;                                    // IOR of the current medium (e.g., air)
  float ior2 = material.ior;                            // IOR of the material
  if(state.isInside && (material.thicknessFactor > 0))  // If the material is thin-walled, we don't need to consider the inside IOR.
  {
    ior1 = material.ior;
    ior2 = 1.0F;
  }
  pbrMat.ior1 = ior1;
  pbrMat.ior2 = ior2;
#endif

#ifndef USE_SIMPLE_GLTF_MATERIAL
  // KHR_materials_transmission
  pbrMat.transmission = material.transmissionFactor;
  if(isTexturePresent(material.transmissionTexture))
  {
    pbrMat.transmission *= getTexture(material.transmissionTexture, state.tc, diff).r;
  }

  // KHR_materials_volume
  pbrMat.attenuationColor    = material.attenuationColor;
  pbrMat.attenuationDistance = material.attenuationDistance;
  pbrMat.isThinWalled        = (material.thicknessFactor == 0.0);

  // KHR_materials_clearcoat
  pbrMat.clearcoat          = material.clearcoatFactor;
  pbrMat.clearcoatRoughness = material.clearcoatRoughness;
  pbrMat.Nc                 = f16vec3(pbrMat.N);
  if(isTexturePresent(material.clearcoatTexture))
  {
    pbrMat.clearcoat *= getTexture(material.clearcoatTexture, state.tc, diff).r;
  }
  if(isTexturePresent(material.clearcoatRoughnessTexture))
  {
    pbrMat.clearcoatRoughness *= getTexture(material.clearcoatRoughnessTexture, state.tc, diff).g;
  }
  if(isTexturePresent(material.clearcoatNormalTexture))
  {
    mat3 tbn           = mat3Cols(vec3(pbrMat.T), vec3(pbrMat.B), pbrMat.Nc);
    vec3 normal_vector = getTexture(material.clearcoatNormalTexture, state.tc, diff).xyz;
    normal_vector      = normal_vector * 2.0F - 1.0F;
    pbrMat.Nc          = normalize(mulMV(tbn, normal_vector));
  }
  pbrMat.clearcoatRoughness = max(pbrMat.clearcoatRoughness, 0.001F);

  // KHR_materials_iridescence
  float iridescence          = material.iridescenceFactor;
  float iridescenceThickness = material.iridescenceThicknessMaximum;
  pbrMat.iridescenceIor      = material.iridescenceIor;
  if(isTexturePresent(material.iridescenceTexture))
  {
    iridescence *= getTexture(material.iridescenceTexture, state.tc, diff).x;
  }
  if(isTexturePresent(material.iridescenceThicknessTexture))
  {
    const float t        = getTexture(material.iridescenceThicknessTexture, state.tc, diff).y;
    iridescenceThickness = mix(material.iridescenceThicknessMinimum, material.iridescenceThicknessMaximum, t);
  }
  pbrMat.iridescence = (iridescenceThickness > 0.0f) ? iridescence : 0.0f;  // No iridescence when the thickness is zero.
  pbrMat.iridescenceThickness = iridescenceThickness;

  // KHR_materials_anisotropy
  float anisotropyStrength = material.anisotropyStrength;
  // If the anisotropyStrength == 0.0f (default), the roughness is isotropic.
  // No need to rotate the anisotropyDirection or tangent space.
  if(anisotropyStrength > 0.0F)
  {
    vec2 anisotropyDirection = vec2(1.0f, 0.0f);  // By default the anisotropy strength is along the tangent.
    if(isTexturePresent(material.anisotropyTexture))
    {
      const vec4 anisotropyTex = getTexture(material.anisotropyTexture, state.tc, diff);

      // .xy encodes the direction in (tangent, bitangent) space. Remap from [0, 1] to [-1, 1].
      anisotropyDirection = normalize(anisotropyTex.xy * 2.0f - 1.0f);
      // .z encodes the strength in range [0, 1].
      anisotropyStrength *= anisotropyTex.z;
    }

    // Adjust the roughness to account for anisotropy.
    pbrMat.roughness.x = mix(pbrMat.roughness.y, 1.0f, anisotropyStrength * anisotropyStrength);

    // Rotate the anisotropy direction in the tangent space.
    const float s = material.anisotropyRotation.x;  // Sin and Cos of the rotation angle.
    const float c = material.anisotropyRotation.y;
    anisotropyDirection =
        vec2(c * anisotropyDirection.x + s * anisotropyDirection.y, c * anisotropyDirection.y - s * anisotropyDirection.x);

    // Update the tangent to be along the anisotropy direction in tangent space.
    const vec3 T_aniso = pbrMat.T * anisotropyDirection.x + pbrMat.B * anisotropyDirection.y;

    pbrMat.T           = T_aniso;
    needsTangentUpdate = true;
  }

  // Perform tangent and bitangent updates if necessary
  if(needsTangentUpdate)
  {
    // Ensure T, B, and N are orthonormal
    pbrMat.B            = normalize(cross(pbrMat.N, pbrMat.T));
    float bitangentSign = sign(dot(state.B, pbrMat.B));
    pbrMat.B            = pbrMat.B * bitangentSign;
    pbrMat.T            = normalize(cross(pbrMat.B, pbrMat.N) * bitangentSign);
  }

  // KHR_materials_sheen
  pbrMat.sheenColor = material.sheenColorFactor;
  if(isTexturePresent(material.sheenColorTexture))
  {
    pbrMat.sheenColor *= vec3(getTexture(material.sheenColorTexture, state.tc, diff));  // sRGB
  }

  pbrMat.sheenRoughness = material.sheenRoughnessFactor;
  if(isTexturePresent(material.sheenRoughnessTexture))
  {
    pbrMat.sheenRoughness *= getTexture(material.sheenRoughnessTexture, state.tc, diff).w;
  }
  pbrMat.sheenRoughness = max(MICROFACET_MIN_ROUGHNESS, pbrMat.sheenRoughness);

  // KHR_materials_dispersion
  pbrMat.dispersion = material.dispersion;

  // KHR_materials_diffuse_transmission
  pbrMat.diffuseTransmissionFactor = material.diffuseTransmissionFactor;
  if(isTexturePresent(material.diffuseTransmissionTexture))
  {
    pbrMat.diffuseTransmissionFactor *= getTexture(material.diffuseTransmissionTexture, state.tc, diff).a;
  }
  pbrMat.diffuseTransmissionColor = material.diffuseTransmissionColor;
  if(isTexturePresent(material.diffuseTransmissionColorTexture))
  {
    pbrMat.diffuseTransmissionColor = getTexture(material.diffuseTransmissionColorTexture, state.tc, diff).rgb;
  }
#endif
  return pbrMat;
}

// Compatibility function
PbrMaterial evaluateMaterial(in GltfShadeMaterial material, in f16vec3 normal, in f16vec3 tangent, in f16vec3 bitangent, in vec2 texCoord)
{
#ifndef USE_SIMPLE_GLTF_MATERIAL
  vec2      tcoords[2] = {texCoord, vec2(0.0F, 0.0F)};
  MeshState mesh       = {normal, tangent, bitangent, normal, tcoords, false};
#else
  vec2      tcoords[1] = {texCoord};
  MeshState mesh       = {normal, tangent, bitangent, normal, tcoords};
#endif
  return evaluateMaterial(material, mesh, vec4(0, 0, 0, 0));
}

#endif  // MAT_EVAL_H
