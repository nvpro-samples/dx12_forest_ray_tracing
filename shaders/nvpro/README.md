# nvpro shading headers (local copies)

The headers in this folder are this project's HLSL/C++ polyglot ports of
nvpro_core's `nvvkhl/shaders` headers (BSDF, GGX, material evaluation, sky,
tone mapping, random). They live in-tree because `nvpro_core2` ships a
different set (`nvshaders`, in Slang) and because several of them are adapted
to this project (simple-material build, terrain material evaluation,
pre-baked sky environment map). Shaders include them as
`#include "nvpro/<file>.h"`; host code includes the same files where a
header is a polyglot. CMake picks them up with the shader header glob
(`SHADER_H_FILES`) under the `Shaders/nvpro` filter.

## Table of contents
- [Local modifications](#local-modifications)
- [bsdf_functions.h](#bsdf_functionsh)
- [bsdf_structs.h](#bsdf_structsh)
- [constants.h](#constantsh)
- [dh_scn_desc.h](#dh_scn_desch)
- [dh_sky.h](#dh_skyh)
- [dh_tonemap.h](#dh_tonemaph)
- [func.h](#funch)
- [ggx.h](#ggxh)
- [pbr_mat_eval.h](#pbr_mat_evalh)
- [pbr_mat_struct.h](#pbr_mat_structh)
- [random.h](#randomh)

## Local modifications

- **Simple material build.** `dh_scn_desc.h` defines `USE_SIMPLE_GLTF_MATERIAL`
  unconditionally, so `pbr_mat_struct.h`, `pbr_mat_eval.h` and
  `bsdf_functions.h` compile their reduced variants everywhere in this
  project: `GltfShadeMaterial` keeps the glTF core factors plus six texture
  slots, `GltfTextureInfo` has no UV transform, `PbrMaterial` drops the
  transmission / clearcoat / sheen / iridescence / volume fields and gains a
  `specular` weight for a white dielectric specular layer, and the BSDF has
  three lobes (`LOBE_DIFFUSE_REFLECTION`, `LOBE_METAL_REFLECTION`,
  `LOBE_SPECULAR_REFLECTION`, with `SIMPLE_DIELECTRIC_F0 = 0.04`). The
  `#ifndef USE_SIMPLE_GLTF_MATERIAL` blocks keep the upstream full-material
  code for reference only: it does not compile in HLSL (`GltfTextureInfo`'s
  `mat2x3` UV transform has no counterpart in `glsl_compat.h`).
- **Half-precision material state.** `PbrMaterial` and `MeshState` store
  colors, roughness, metallic and the shading frame as `f16vec3` /
  `float16_t`; `bsdf_functions.h` adds `dot(vec3, f16vec3)` overloads.
- **Terrain material evaluation** in `pbr_mat_eval.h`: a triplanar /
  stochastic-tiling sampling path driven by the global `TriplanarState
  g_triplanarState`, gradient-based (`textureGrad`) sampling through a
  `vec4 diff` argument, and `#include "terrain/terrain_shaderio.h"` for the
  multi-scale displacement constants.
- **Texture hooks.** All texture fetches go through `MAT_EVAL_TEXTURE(idx)`,
  which expands to a heap `texSlot, samSlot` pair read through the
  `HEAP_PAIR_*` accessors of `misc_utils.h`; the including shader defines it
  before the first include (`shaders/renderer/raytrace_common.h`,
  `shaders/forest/forest_shaderio.h` and the terrain pipeline block of
  `shaders/terrain/terrain_shaderio.h` do). `MAT_EVAL_TEXTURE_PRESENT(tinfo)`
  overrides `isTexturePresent()`.
- **Pre-baked sky.** `dh_sky.h` keeps only the physical sky model and adds
  `directionToLatLong()` / `sampleSkyEnvironmentMap()` for the
  latitude-longitude map baked by `shaders/renderer/sky_envmap.comp.hlsl`;
  `samplePhysicalSky()` returns a direction and PDF only. The simple sky
  model is absent.
- **Host-side serialization.** `dh_scn_desc.h` carries cereal `serialize`
  hooks for the glm vector/matrix types and for `GltfTextureInfo` /
  `GltfShadeMaterial`, used by the on-disk asset caches.
- **Half-precision helpers** in `func.h`: `orthonormalBasis()` /
  `makeFastTangent()` take and return `f16vec3` / `f16vec4`.
- **Kept alternatives.** `dh_sky.h` keeps an FMA / fastExp rewrite of
  `skyColorXyz()` and `skyLuminance()` in the `#else` branches of their
  `#if 1`, and `random.h` a faster `pcg()` the same way.

## bsdf_functions.h
> Implements bidirectional scattering distribution functions (BSDFs) for
> physically-based rendering systems.

When a ray hits a surface, create a `PbrMaterial` (see `pbr_mat_eval.h`),
then call `bsdfEvaluate()` to evaluate the scattering between two directions
or `bsdfSample()` to choose the next ray. Returned BSDF values include the
cosine term of the rendering equation (the Lambert lobe returns
`max(0, cos(N, k2)) / pi`).

The file is an HLSL/C++ polyglot; on the C++ side include glm first:

```cpp
#undef GLM_FORCE_XYZW_ONLY
#define GLM_FORCE_SWIZZLE
#include <glm/glm.hpp>
using namespace glm;

#include "nvpro/bsdf_functions.h"
```

### Technical notes

The model follows the glTF 2.0 specification and the NVIDIA MDL SDK's BSDF
implementations. The Fresnel term depends only on the view and normal vectors
rather than on the half vector, which lets lobe weights be computed
independently. All lobes are energy conserving and single-scattering; most use
a GGX NDF with the uncorrelated Smith shadowing-masking function, the diffuse
lobe is Lambert.

In this project's `USE_SIMPLE_GLTF_MATERIAL` build the lobe stack is: metal
(GGX-Smith, weight `metallic`), an optional dielectric specular layer (weight
`PbrMaterial::specular` times a Schlick Fresnel with `F0 = 0.04`), and diffuse
reflection with the remaining weight. Transmission, sheen, clearcoat and
iridescence code is compiled out.

### `DIRAC` Define
> Special PDF value returned by `bsdfSample()` to represent an infinite impulse
> or singularity.
### `LOBE_*` Defines
> Indices for lobe weights returned by `computeLobeWeights()`.
### Function `computeLobeWeights`
> Calculates the weights of the individual lobes inside the PBR material.

Returns a `LobeWeights` struct whose `w[]` is indexed by the `LOBE_*`
defines (HLSL functions cannot return arrays). `tint` is an in/out
parameter; pass a temporary rather than a material field.
### Function `findLobe`
> Calculates the lobe weights and randomly selects one lobe.
### Function `computeDispersedIOR`
> Calculates the IOR at a given wavelength (in nanometers) given the base IOR
> and glTF dispersion factor.
### Function `wavelengthToRGB`
> Given a wavelength of light, returns an approximation to the linear RGB
> color of a D65 illuminant sampled at that wavelength (CIE 2015 2-degree
> Standard Observer), normalized so the sum over the visible range is
> `vec3(1)`.
### Function `bsdfEvaluate`
> Evaluates the BSDF model for the given material and set of directions.

Provide `BsdfEvaluateData`'s `k1`, `k2` and `xi`. Evaluation is stochastic
(lobe selection depends on `xi`), which is valid in a Monte Carlo path tracer.
The diffuse and glossy contributions are returned in `data.bsdf_diffuse` /
`data.bsdf_glossy`, the sampling probability in `data.pdf`.
### Function `bsdfSample`
> Samples the BSDF model for the given material and input direction.

Provide `BsdfSampleData`'s `k1` and `xi`. Check `data.event_type ==
BSDF_EVENT_ABSORB` (path ends) and `data.pdf == DIRAC` (perfectly specular
lobe; treat the PDF as infinite in MIS weights).

### Simple BSDF model
`bsdfEvaluateSimple()` / `bsdfSampleSimple()` implement the metallic/roughness
BRDF of Appendix B of the glTF specification (diffuse, specular and metallic
lobes only) without random lobe selection.
### Function `bsdfEvaluateSimple`
> Evaluates the simple BSDF model using the given material and input and
> output directions. Requires `data.k1` and `data.k2`; `data.xi` is unused.
### Function `bsdfSampleSimple`
> Samples the simple BSDF model. Requires `data.k1` and `data.xi`; check
> `data.event_type` for `BSDF_EVENT_ABSORB` afterwards. Never returns a
> `DIRAC` PDF.
### Function `bsdfSimpleAverageReflectance`
> Returns the approximate average reflectance of the simple BSDF
> (`average_over_k2(f(k1, k2))`) ignoring GGX energy loss.

## bsdf_structs.h
### `BSDF_EVENT*` Defines
> Flags of the `BsdfSampleData::event_type` bitfield, which indicates the type
> of lobe that was sampled.

Terminology follows McGuire et al., "A Taxonomy of Bidirectional Scattering
Distribution Function Lobes for Rendering Engineers".
### struct `BsdfEvaluateData`
> Data structure for evaluating a BSDF. See the file for parameter documentation.
### struct `BsdfSampleData`
> Data structure for sampling a BSDF. See the file for parameter documentation.

## constants.h
Mathematical constants, each guarded by `#ifndef`:
* `M_PI` (pi)
* `M_TWO_PI` (2*pi)
* `M_PI_2` (pi/2)
* `M_PI_4` (pi/4)
* `M_1_OVER_PI` (1/pi)
* `M_2_OVER_PI` (2/pi)
* `M_1_PI` (also 1/pi)
* `INFINITE` (infinity)

## dh_scn_desc.h
Structures used to store glTF scenes in GPU buffers, shared between C++ and
HLSL: `RenderNode`, `VertexBuffers`, `RenderPrimitive`, `SceneDescription`,
`GltfTextureInfo` and `GltfShadeMaterial`, plus the `ALPHA_OPAQUE` /
`ALPHA_MASK` / `ALPHA_BLEND` defines and `defaultGltfTextureInfo()` /
`defaultGltfMaterial()`.

This file defines `USE_SIMPLE_GLTF_MATERIAL` at the top. In that build
`GltfShadeMaterial` holds `pbrBaseColorFactor`, `emissiveFactor`,
`normalTextureScale`, `pbrRoughnessFactor`, `pbrMetallicFactor`,
`occlusionStrength`, `ior`, `doubleSided`, `backsideMaterialIndex` and the
base color, normal, metallic-roughness, displacement, emissive and occlusion
`GltfTextureInfo` slots; `GltfTextureInfo` is `{ index, texCoord }`. Both
structs, and the glm types they use, have cereal `serialize` hooks on the C++
side.

## dh_sky.h
> Structures and functions for the procedural physical sky model (based on a
> model from Mental Ray, later modernized in the MDL SDK).

The expensive evaluation (`evalPhysicalSky()`) runs in the compute shader that
bakes the sky to a latitude-longitude texture
(`shaders/renderer/sky_envmap.comp.hlsl`) and on the host. The baked map omits the
sun disk and glow, so ray-tracing shaders read the sky through `rtSampleSkyEnv()`
(`shaders/renderer/raytrace_common.h`), which evaluates `evalPhysicalSky()` inside
the glow cone and samples the map elsewhere.

### Struct `SkySamplingResult`
> Direction, probability density and radiance from sampling the sky.
### Struct `PhysicalSkyParameters`
> Parameters for the physical sky model.
### Function `initPhysicalSkyParameters`
> Initializes `PhysicalSkyParameters` with default, realistic parameters.
### Function `calcSunColor`, `calcPhysicalScale`
> Sun radiance for a direction and turbidity, and the sun-disk / glow scale
> factors. Also used from host code to derive the cloud sun color.
### Function `evalPhysicalSky`
> Returns the radiance of the physical sky model in a given direction. Costly
> (atmospheric scattering with many trigonometric operations); used by the
> env-map bake, host code, and `rtSampleSkyEnv()` near the sun only.
### Function `physicalSkySunProbability`, `samplePhysicalSkyPDF`
> Probability of picking the sun disk, and the PDF of `samplePhysicalSky` for
> a given direction.
### Function `samplePhysicalSky`
> Samples the physical sky model using two random values and a hit normal,
> returning a `SkySamplingResult` whose `radiance` is left at zero; the caller
> evaluates it (`rtSampleSkyEnv(result.direction)` in the ray-tracing shaders).
### Function `directionToLatLong`
> Converts a direction to latitude-longitude UV coordinates for the
> environment map.
### Function `sampleSkyEnvironmentMap`
> Samples the pre-baked latitude-longitude environment map for a direction
> (shader only; takes the map's heap `texSlot, samSlot`, one texture lookup).

## dh_tonemap.h
> Tone mapping operators and color grading, shared between C++ and HLSL
> (namespace `nvpro_shaders` on the C++ side).

Operator selectors: `eTonemapFilmic`, `eTonemapUncharted2`, `eTonemapClip`,
`eTonemapACES`, `eTonemapAgX`, `eTonemapKhronosPBR`.
### Struct `Tonemapper`
> Tonemapper settings.
### Function `defaultTonemapper`
> Returns default tonemapper settings: filmic tone mapping, no additional
> color correction.
### Function `toSrgb`, `toLinear`
> Conversions between linear RGB and sRGB.
### Function `tonemapFilmic`
> Filmic operator by Jim Hejl and Richard Burgess-Dawson; sRGB correction is
> built in.
### Function `tonemapUncharted2`
> John Hable's Uncharted 2 operator; sRGB correction is built in.
### Function `tonemapACES`
> Stephen Hill's approximation to the ACES filmic curve.
### Function `tonemapAgX`
> Benjamin Wrensch's approximation to Troy Sobotka's AgX curve.
### Function `tonemapKhronosPBR`
> The Khronos PBR neutral tone mapper.
### Function `applyTonemap`
> Applies the selected tone mapper and color grading settings to a color. Takes
> the UV coordinate so it can apply vignetting.

## func.h
Utility functions for shaders (includes `constants.h`).
### Function `square`, `saturate`
> `x*x`, and clamp to [0,1] (float and `vec3` overloads).
### Function `luminance`
> Luminance of a linear RGB color, using Rec. 709 coefficients.
### Function `clampedDot`
> Dot product clamped to [0,1].
### Function `orthonormalBasis`
> Given only an `f16vec3` normal, returns a tangent and bitangent (Nelson
> Max, "Improved accuracy when building an orthonormal basis"). Has a small
> ring-shaped discontinuity at `normal.z == -0.99998796`.
### Function `makeFastTangent`
> Like `orthonormalBasis()`, but returns a tangent and tangent sign matching
> the glTF convention.
### Function `rotate`
> Rotates `v` around the unit direction `k` by `theta`.
### Function `getSphericalUv`
> Environment-map UV for a direction, spherical projection.
### Function `mixBary`
> Interpolates three values (`vec2`, `vec3` or `vec4`) with barycentric
> coordinates.
### Function `cosineSampleHemisphere`
> Cosine-weighted hemisphere sample oriented to +Z.
### Function `powerHeuristic`
> Power heuristic for multiple importance sampling, `beta = 2`.
### Function `sampleBlur`, `smoothHDRBlur`
> Shader only. Sample a texture (heap `texSlot, samSlot`) with a Gaussian blur
> kernel at one LOD level, or across multiple LOD levels.

## ggx.h
Lower-level microfacet math used by the BSDFs: GGX NDF evaluation and
visible-normal sampling, Smith and V-cavity shadowing-masking, Fresnel
(Schlick, dielectric, conductor, thin film), sheen distribution, and
half-vector / refraction helpers.
### Function `hvd_ggx_eval`
> Evaluates the anisotropic GGX distribution on the non-projected hemisphere
> (+z is up).
### Function `hvd_ggx_sample_vndf`
> Samples a visible (Smith-masked) half vector according to the anisotropic
> GGX distribution (Heitz, "A Simpler and Exact Sampling Routine for the GGX
> Distribution of Visible Normals"). Input and output are in local space.
### Function `ggx_smith_shadow_mask`
> The uncorrelated Smith shadowing-masking function.
### Function `ior_fresnel`
> Fresnel equation for an equal mix of polarization.
### Function `hvd_sheen_eval`, `hvd_sheen_sample`
> Evaluate and sample the anisotropic sheen half-vector distribution.
### Function `vcavities_shadow_mask`
> Cook-Torrance style V-cavities shadowing-masking term.

## pbr_mat_eval.h
Evaluates an incoming `GltfShadeMaterial` (sampling its textures) into the
`PbrMaterial` consumed by the BSDF functions. This copy adds the terrain
material path: when `g_triplanarState.enabled` is set (getHitMaterial in
forest/raytrace_forest_utils.h sets it for primary terrain hits) textures are
sampled triplanar in world space, with stochastic tiling on a simplex grid
(`sampleTriplanarTexture()`, `sampleTriplanarTextureScale()`,
`sampleStochasticTextureGradLayer()` / `...Fast()`), at two scales for albedo
(three with `TERRAIN_ALBEDO_TRIPLANAR_TWO_SCALE` 0). Tunables: `STOCHASTIC_TILING_CELL_SIZE`,
`TERRAIN_TRIPLANAR_FAST_STOCHASTIC`, `TRIPLANAR_WEIGHT_THRESHOLD`,
`STOCHASTIC_USE_SIMPLEX_GRID`, `TERRAIN_ALBEDO_TRIPLANAR_TWO_SCALE`.

### `MAT_EVAL_TEXTURE` Define
> Function-like macro evaluating to the heap `texSlot, samSlot` pair of a
> bindless texture index, consumed through the `HEAP_PAIR_*` accessors of
> `misc_utils.h`. The including shader defines it before this file to resolve
> the pair from its own slot table; the default names heap slot 0 and only
> keeps the header compilable on its own. Every texture fetch in this file and
> in the project's material helpers routes through it.
### `MAT_EVAL_TEXTURE_PRESENT` Define
> Optional override for `isTexturePresent(tinfo)`; the default tests
> `tinfo.index > -1`.
### `NO_TEXTURES` Define
> Define before including to use `vec4(1)` for every texture instead of
> reading textures.
### `MICROFACET_MIN_ROUGHNESS` Define
> Minimum roughness for microfacet models, protecting against division by
> zero and numerical instability near roughness 0.
### Struct `MeshState`
> Shading frame (`N`, `T`, `B`, `Ng` as `f16vec3`) and one UV set.
### Function `evaluateMaterial`
> `evaluateMaterial(material, MeshState, vec4 diff)` returns a `PbrMaterial`
> for the BSDF system; `diff` carries the UV derivatives used for
> `textureGrad`. A second overload takes normal, tangent, bitangent and a
> texture coordinate directly.

## pbr_mat_struct.h
### Struct `PbrMaterial`
> Evaluated material: `baseColor`, `opacity`, anisotropic `roughness`,
> `metallic`, `emissive`, `occlusion`, the shading frame `N` / `T` / `B` and
> geometric normal `Ng` (half precision), and in the simple build the
> `specular` layer weight (default 0).
### Function `defaultPbrMaterial`
> Returns a default material; the five-argument overload sets base color,
> metallic, roughness (squared), `N` and `Ng`, and builds the tangent frame
> with `orthonormalBasis()`.

## random.h
Random number generation functions.
### Function `xxhash32`
> High-quality hash of 96 bits to 32 bits, roughly twice as slow as `pcg`.
> Use it to seed a generator, for example with
> `uvec3(pixel.x, pixel.y, frame_number)`.
### Function `pcg`
> Fast, reasonably good hash that updates 32 bits of state and outputs 32
> bits (`pcg32i_random_t` with the `rxs_m_xs` output function). A faster,
> lower-quality variant sits in the `#else` branch of the `#if 1` around it.
### Function `rand`
> Generates a random float in [0, 1], updating an RNG state.
