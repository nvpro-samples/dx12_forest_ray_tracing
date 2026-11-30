/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef DH_SKY_H
#define DH_SKY_H 1

/* @DOC_START
> Structures and functions for the procedural physical sky model, based on a
model from Mental Ray and later modernized in the MDL SDK ([here](https://github.com/NVIDIA/MDL-SDK/blob/203d5140b1dee89de17b26e828c4333571878629/src/shaders/mdl/base/base.mdl#L1180)),
customized for nvpro-samples. The simple sky model is not part of this copy.
@DOC_END */

#ifdef __cplusplus
#define OUT_TYPE(T) T&
#define INOUT_TYPE(T) T&
#else
#define OUT_TYPE(T) out T
#define INOUT_TYPE(T) inout T
#endif

#ifndef M_PIf
#define M_PIf 3.1415926535f
#endif

#ifdef __cplusplus
namespace nvpro_shaders {
using glm::acos;
using glm::clamp;
using glm::degrees;
using glm::dot;
using glm::fract;
using glm::mat3;
using glm::mat4;
using glm::max;
using glm::min;
using glm::mix;
using glm::radians;
using glm::smoothstep;
using glm::vec2;
using glm::vec3;
using glm::vec4;
#else
#include "glsl_compat.h"
#include "heap_resources.h"
#endif  // __cplusplus

/* @DOC_START
# Struct `SkySamplingResult`
> Contains the resulting direction, probability density function, and radiance
> from sampling the procedural sky.
@DOC_END */
struct SkySamplingResult
{
  vec3  direction;  // Direction to the sampled light
  float pdf;        // Probability Density Function value
  vec3  radiance;   // Light intensity
};


////////////////////////////////////////////////////////////////////////
// Physical Sky
////////////////////////////////////////////////////////////////////////

/* @DOC_START
# Struct `PhysicalSkyParameters`
> Parameters for the physical sky model.
@DOC_END */
struct PhysicalSkyParameters
{
  vec3  rgbUnitConversion;
  float multiplier;

  float haze;
  float redblueshift;
  float saturation;
  float horizonHeight;

  vec3  groundColor;
  float horizonBlur;

  vec3  nightColor;
  float sunDiskIntensity;

  vec3  sunDirection;
  float sunDiskScale;

  float sunGlowIntensity;
  int   yIsUp;
};


/* @DOC_START
# Function `initPhysicalSkyParameters`
> Initializes `PhysicalSkyParameters` with default, realistic parameters.
@DOC_END */
inline PhysicalSkyParameters initPhysicalSkyParameters()
{
  PhysicalSkyParameters ss;

  // Default RGB unit conversion (assuming standard sRGB primaries)
  ss.rgbUnitConversion = vec3(1.0f / 80000.0f, 1.0f / 80000.0f, 1.0f / 80000.0f);

  // Default multiplier (overall intensity scaling)
  ss.multiplier = 0.3142f;

  // Default atmospheric conditions
  ss.haze         = 0.1f;
  ss.redblueshift = 0.1f;
  ss.saturation   = 1.0f;

  // Default horizon settings
  ss.horizonHeight = 0.0f;
  ss.horizonBlur   = 0.3f;

  // Default ground color (neutral gray)
  ss.groundColor = vec3(0.f, 0.f, 0.f);

  // Default night sky settings
  ss.nightColor = vec3(0.0f, 0.0f, 0.0f);

  // Default sun settings
  ss.sunDiskIntensity = 1.0f;
  ss.sunDiskScale     = 1.0f;
  ss.sunGlowIntensity = 1.0f;

  // Default sun direction (45 degrees above horizon, facing south)
  float elevation = radians(45.0f);
  ss.sunDirection = vec3(0.0f, sin(elevation), cos(elevation));

  // Default coordinate system (Y is up)
  ss.yIsUp = 1;

  return ss;
}


/*helper functions for sun_and_sky*/

// Function to calculate the luminance of an RGB color
inline float rgbLuminance(vec3 rgb)
{
  return 0.2126f * rgb.x + 0.7152f * rgb.y + 0.0722f * rgb.z;  // Rec. 709 luminance coefficients
}

// Function to transform local coordinates (x, y, z) to a direction vector aligned with in_main
inline vec3 localCoordsToDir(vec3 mainVec, float x, float y, float z)
{
  vec3 u =
      normalize(abs(mainVec.x) < abs(mainVec.y) ? vec3(0.0f, -mainVec.z, mainVec.y) : vec3(mainVec.z, 0.0f, -mainVec.x));
  vec3 v = cross(mainVec, u);
  return x * u + y * v + z * mainVec;
}

// Equal-area transformation of the square [0,1]^2 to the disk
// {(x, y) | x^2 + y^2 <= 1}.
inline vec2 squareToDisk(float inX, float inY)
{
  float localX = 2.0f * inX - 1.0f;
  float localY = 2.0f * inY - 1.0f;
  if(localX == 0.0f && localY == 0.0f)
    return vec2(0.0f, 0.0f);

  float r, phi;
  if(localX > -localY)
  {
    if(localX > localY)
    {
      r   = localX;
      phi = (M_PIf / 4.0f) * (1.0f + localY / localX);
    }
    else
    {
      r   = localY;
      phi = (M_PIf / 4.0f) * (3.0f - localX / localY);
    }
  }
  else
  {
    if(localX < localY)
    {
      r   = -localX;
      phi = (M_PIf / 4.0f) * (5.0f + localY / localX);
    }
    else
    {
      r   = -localY;
      phi = (M_PIf / 4.0f) * (7.0f - localX / localY);
    }
  }
  return vec2(r, phi);
}

// Function to calculate a diffuse reflection direction based on an input normal and sample
inline vec3 reflectionDirDiffuseX(vec3 inNormal, vec2 inSample)
{
  vec2  rPhi = squareToDisk(inSample.x, inSample.y);   // Map the 2D sample point to a disk
  float x    = rPhi.x * cos(rPhi.y);                   // Calculate the x component of the reflection direction
  float y    = rPhi.x * sin(rPhi.y);                   // Calculate the y component of the reflection direction
  float z    = sqrt(max(0.0f, 1.0f - x * x - y * y));  // Calculate the z component, ensuring it is non-negative
  return localCoordsToDir(inNormal, x, y, z);  // Convert the local direction to the world space direction using the normal
}

// Function to calculate the color of the sun based on its direction and atmospheric turbidity
inline vec3 calcSunColor(vec3 sunDir, float turbidity)
{
  if(sunDir.z <= 0.0f)
    return vec3(0.0f, 0.0f, 0.0f);

  vec3 ko         = vec3(12.0f, 8.5f, 0.9f);       // Optical depth constants for ozone
  vec3 wavelength = vec3(0.610f, 0.550f, 0.470f);  // Wavelength of light (in micrometers) for RGB channels
  vec3 solRad = vec3(1.0f, 0.992f, 0.911f) * (127500.0f / 0.9878f);  // Solar radiance adjusted for atmospheric effects

  float m = 1.0f / (sunDir.z + 0.15f * pow(93.885f - degrees(acos(clamp(sunDir.z, -1.0f, 1.0f))), -1.253f));  // Optical air mass calculation (simplified relative air mass formula)
  float beta = 0.04608f * turbidity - 0.04586f;  // Angstrom turbidity coefficient (aerosols) from the turbidity
  vec3 ta = exp(-m * beta * pow(wavelength, vec3(-1.3f, -1.3f, -1.3f)));  // Attenuation due to aerosol (Mie) scattering
  vec3 to = exp(-m * ko * 0.0035f);                                       // Attenuation due to ozone absorption
  vec3 tr = exp(-m * 0.008735f * pow(wavelength, vec3(-4.08f, -4.08f, -4.08f)));  // Attenuation due to Rayleigh scattering

  return tr * ta * to * solRad;  // Calculate the final sun color based on the combined effects
}
// skyColorXyz and skyLuminance each have an FMA / fastExp rewrite in the
// #else branch of their #if 1, kept as an alternative.
#if 1
// Function to calculate the color of the sky based on the sun's direction and atmospheric turbidity
inline vec3 skyColorXyz(vec3 inDir, vec3 inSunPos, float inTurbidity, float inLuminance, float thetaSun, float cosGamma, float gamma, float inSaturation)
{
  vec3  xyz;
  float A, B, C, D, E;
  float cosTheta    = inDir.z;
  float cosThetaSun = inSunPos.z;
  float t2          = inTurbidity * inTurbidity;
  float ts2         = thetaSun * thetaSun;
  float ts3         = ts2 * thetaSun;
  // determine x and y at zenith
  float zenithX = ((+0.001650f * ts3 - 0.003742f * ts2 + 0.002088f * thetaSun + 0) * t2
                   + (-0.029028f * ts3 + 0.063773f * ts2 - 0.032020f * thetaSun + 0.003948f) * inTurbidity
                   + (+0.116936f * ts3 - 0.211960f * ts2 + 0.060523f * thetaSun + 0.258852f));
  float zenithY = ((+0.002759f * ts3 - 0.006105f * ts2 + 0.003162f * thetaSun + 0) * t2
                   + (-0.042149f * ts3 + 0.089701f * ts2 - 0.041536f * thetaSun + 0.005158f) * inTurbidity
                   + (+0.153467f * ts3 - 0.267568f * ts2 + 0.066698f * thetaSun + 0.266881f));
  xyz.y         = inLuminance;

  // Perez coefficients, x chromaticity
  A = -0.019257f * inTurbidity - (0.29f - sqrt(cosThetaSun) * 0.09f);
  B = -0.066513f * inTurbidity + 0.000818f;
  C = -0.000417f * inTurbidity + 0.212479f;
  D = -0.064097f * inTurbidity - 0.898875f;
  E = -0.003251f * inTurbidity + 0.045178f;

  float x = (((1.f + A * exp(B / cosTheta)) * (1.f + C * exp(D * gamma) + E * cosGamma * cosGamma))
             / ((1 + A * exp(B / 1.0f)) * (1 + C * exp(D * thetaSun) + E * cosThetaSun * cosThetaSun)));

  // Perez coefficients, y chromaticity
  A = -0.016698f * inTurbidity - 0.260787f;
  B = -0.094958f * inTurbidity + 0.009213f;
  C = -0.007928f * inTurbidity + 0.210230f;
  D = -0.044050f * inTurbidity - 1.653694f;
  E = -0.010922f * inTurbidity + 0.052919f;

  float y = (((1 + A * exp(B / cosTheta)) * (1 + C * exp(D * gamma) + E * cosGamma * cosGamma))
             / ((1 + A * exp(B / 1.0f)) * (1 + C * exp(D * thetaSun) + E * cosThetaSun * cosThetaSun)));

  x = zenithX * ((x * inSaturation) + (1.0f - inSaturation));
  y = zenithY * ((y * inSaturation) + (1.0f - inSaturation));

  // convert chromaticities x and y to CIE
  xyz.x = (x / y) * xyz.y;
  xyz.z = ((1.0f - x - y) / y) * xyz.y;
  return xyz;
}
#else
// fastExp: approximate exp(x) via exp2(x * log2(e))
// log2(e) = 1.4426950408889634
// This is branchless and very cheap on GPUs that have fast exp2.
inline float fastExp(float x)
{
  return exp2(x * 1.4426950408889634);
}

// Branchless + FMA + fast-exp version of skyColorXyz
inline vec3 skyColorXyz(vec3  inDir,
                        vec3  inSunPos,
                        float T,          // turbidity
                        float luminance,  // Y
                        float thetaSun,
                        float cosGamma,
                        float gamma,
                        float inSaturation)
{
  // Precompute reused terms
  float cosTheta     = inDir.z;
  float cosThetaSun  = inSunPos.z;
  float cosGamma2    = cosGamma * cosGamma;
  float cosThetaSun2 = cosThetaSun * cosThetaSun;
  float invCosTheta  = 1.0 / cosTheta;  // shared by the x and y exp(B / cosTheta) terms

  float T2  = T * T;
  float ts2 = thetaSun * thetaSun;
  float ts3 = ts2 * thetaSun;

  // -------------------------
  // Zenith chromaticities (Horner form, computed with fma)
  // zenithX = (a*T2) + (b*T) + c  -> use ((a*T)+b)*T + c
  // -------------------------
  float aX = 0.001650 * ts3 - 0.003742 * ts2 + 0.002088 * thetaSun;
  float bX = -0.029028 * ts3 + 0.063773 * ts2 - 0.032020 * thetaSun + 0.003948;
  float cX = 0.116936 * ts3 - 0.211960 * ts2 + 0.060523 * thetaSun + 0.258852;
  // ((aX * T) + bX) * T + cX
  float zx = fma(aX, T, bX);
  zx       = fma(zx, T, cX);

  float aY = 0.002759 * ts3 - 0.006105 * ts2 + 0.003162 * thetaSun;
  float bY = -0.042149 * ts3 + 0.089701 * ts2 - 0.041536 * thetaSun + 0.005158;
  float cY = 0.153467 * ts3 - 0.267568 * ts2 + 0.066698 * thetaSun + 0.266881;
  float zy = fma(aY, T, bY);
  zy       = fma(zy, T, cY);

  // -------------------------
  // Perez coefficients X-channel (use fma everywhere)
  // -------------------------
  float AX = fma(-0.019257, T, -(0.29 - 0.09 * sqrt(cosThetaSun)));
  float BX = fma(-0.066513, T, 0.000818);
  float CX = fma(-0.000417, T, 0.212479);
  float DX = fma(-0.064097, T, -0.898875);
  float EX = fma(-0.003251, T, 0.045178);

  // numeratorX = (1 + AX*exp(BX / cosTheta)) * (1 + CX*exp(DX*gamma) + EX*cosGamma2)
  float t_expBX = fastExp(BX * invCosTheta);
  float term1X  = fma(AX, t_expBX, 1.0);  // 1 + AX * exp(BX/cosTheta)
  float t_expDX = fastExp(DX * gamma);
  float term2X  = fma(CX, t_expDX, 1.0);       // 1 + CX * exp(DX*gamma)
  term2X        = fma(EX, cosGamma2, term2X);  // + EX * cosGamma^2

  float numX = term1X * term2X;

  // denominatorX = (1 + AX*exp(BX)) * (1 + CX*exp(DX*thetaSun) + EX*cosThetaSun^2)
  float t_expBX_sun = fastExp(BX);
  float den1X       = fma(AX, t_expBX_sun, 1.0);

  float t_expDX_sun = fastExp(DX * thetaSun);
  float den2X       = fma(CX, t_expDX_sun, 1.0);
  den2X             = fma(EX, cosThetaSun2, den2X);

  float denX = den1X * den2X;

  float ratioX  = numX / denX;
  float chromaX = zx * (ratioX * inSaturation + (1.0f - inSaturation));

  // -------------------------
  // Perez coefficients Y-channel
  // -------------------------
  float AY = fma(-0.016698, T, -0.260787);
  float BY = fma(-0.094958, T, 0.009213);
  float CY = fma(-0.007928, T, 0.210230);
  float DY = fma(-0.044050, T, -1.653694);
  float EY = fma(-0.010922, T, 0.052919);

  float t_expBY = fastExp(BY * invCosTheta);
  float term1Y  = fma(AY, t_expBY, 1.0);
  float t_expDY = fastExp(DY * gamma);
  float term2Y  = fma(CY, t_expDY, 1.0);
  term2Y        = fma(EY, cosGamma2, term2Y);

  float numY = term1Y * term2Y;

  float t_expBY_sun = fastExp(BY);
  float den1Y       = fma(AY, t_expBY_sun, 1.0);
  float t_expDY_sun = fastExp(DY * thetaSun);
  float den2Y       = fma(CY, t_expDY_sun, 1.0);
  den2Y             = fma(EY, cosThetaSun2, den2Y);

  float denY = den1Y * den2Y;

  float ratioY  = numY / denY;
  float chromaY = zy * (ratioY * inSaturation + (1.0f - inSaturation));

  // -------------------------
  // Convert chromaticities (x,y) to XYZ (Y = luminance)
  // x = chromaX, y = chromaY are actually the x and y chromaticities
  // X = (x/y) * Y, Z = ((1-x-y)/y) * Y
  // -------------------------
  // Avoid division by zero in pathological cases: branchless safe-guard via max()
  // (max() compiles without flow control)
  float y_safe = max(chromaY, 1e-6);  // small epsilon to avoid inf/nan

  float Xc = chromaX / y_safe;
  float Zc = (1.0 - chromaX - chromaY) / y_safe;

  vec3 xyz;
  xyz.y = luminance;
  xyz.x = Xc * luminance;
  xyz.z = Zc * luminance;

  return xyz;
}


#endif

#if 1
inline float skyLuminance(vec3 inDir, vec3 inSunPos, float inTurbidity, float thetaSun, float cosGamma, float gamma)
{
  float cosTheta    = inDir.z;
  float cosThetaSun = inSunPos.z;

  float A = 0.178721f * inTurbidity - 1.463037f;
  float B = -0.355402f * inTurbidity + 0.427494f;
  float C = -0.022669f * inTurbidity + 5.325056f;
  float D = 0.120647f * inTurbidity - 2.577052f;
  float E = -0.066967f * inTurbidity + 0.370275f;

  return (((1 + A * exp(B / cosTheta)) * (1 + C * exp(D * gamma) + E * cosGamma * cosGamma))
          / ((1 + A * exp(B / 1.0f)) * (1 + C * exp(D * thetaSun) + E * cosThetaSun * cosThetaSun)));
}
#else

inline float skyLuminance(vec3  inDir,
                          vec3  inSunPos,
                          float T,  // turbidity
                          float thetaSun,
                          float cosGamma,
                          float gamma)
{
  float cosTheta    = inDir.z;
  float cosThetaSun = inSunPos.z;

  float cosGamma2    = cosGamma * cosGamma;
  float cosThetaSun2 = cosThetaSun * cosThetaSun;

  // Reciprocal for exp(B / cosTheta) as a multiply
  float invCosTheta = 1.0 / cosTheta;

  // Perez coefficients using FMA
  float A = fma(0.178721, T, -1.463037);
  float B = fma(-0.355402, T, 0.427494);
  float C = fma(-0.022669, T, 5.325056);
  float D = fma(0.120647, T, -2.577052);
  float E = fma(-0.066967, T, 0.370275);

  // -------- Numerator --------
  float exp_B_dir = fastExp(B * invCosTheta);
  float term1     = fma(A, exp_B_dir, 1.0);  // 1 + A * exp(B/cosTheta)

  float exp_D_gamma = fastExp(D * gamma);
  float term2       = fma(C, exp_D_gamma, 1.0);  // 1 + C * exp(D*gamma)
  term2             = fma(E, cosGamma2, term2);  // + E * cosGamma^2

  float numerator = term1 * term2;

  // -------- Denominator --------
  float exp_B_sun = fastExp(B);
  float den1      = fma(A, exp_B_sun, 1.0);  // 1 + A * exp(B)

  float exp_D_sun = fastExp(D * thetaSun);
  float den2      = fma(C, exp_D_sun, 1.0);
  den2            = fma(E, cosThetaSun2, den2);

  float denominator = den1 * den2;

  return numerator / denominator;
}

#endif

inline vec3 calcSkyColor(vec3 inSunDir, vec3 inDir, float inTurbidity, float inSaturation)
{
  float thetaSun  = acos(clamp(inSunDir.z, -1.0f, 1.0f));
  float chi       = (4.0f / 9.0f - inTurbidity / 120.0f) * (M_PIf - 2.0f * thetaSun);
  float luminance = 1000.0f * ((4.0453f * inTurbidity - 4.9710f) * tan(chi) - 0.2155f * inTurbidity + 2.4192f);

  float cosGamma = clamp(dot(inSunDir, inDir), 0.0f, 1.0f);
  float gamma    = acos(cosGamma);


  luminance *= skyLuminance(inDir, inSunDir, inTurbidity, thetaSun, cosGamma, gamma);

  vec3 xyz      = skyColorXyz(inDir, inSunDir, inTurbidity, luminance, thetaSun, cosGamma, gamma, inSaturation);
  vec3 envColor = vec3(3.2404542f * xyz.x - 1.5371385f * xyz.y - 0.4985314f * xyz.z,
                       -0.9692660f * xyz.x + 1.8760108f * xyz.y + 0.0415560f * xyz.z,
                       0.0556434f * xyz.x - 0.2040259f * xyz.y + 1.0572252f * xyz.z);
  return envColor * M_PIf;
}

inline vec3 calcSkyIrradiance(vec3 inDataSunDir, float inDataSunDirHaze)
{
  vec3 colSum        = vec3(0.0f, 0.0f, 0.0f);
  vec3 nuStateNormal = vec3(0.0f, 0.0f, 1.0f);

  for(float u = 0.1f; u < 1.0f; u += 0.2f)
  {
    for(float v = 0.1f; v < 1.0f; v += 0.2f)
    {
      vec3 diff = reflectionDirDiffuseX(nuStateNormal, vec2(u, v));
      colSum += calcSkyColor(inDataSunDir, diff, inDataSunDirHaze, 1.0f);
    }
  }
  return colSum / 25.0f;
}

inline float tweakSaturation(float inSaturation, float inHaze)
{
  if(inSaturation > 1.0f)
    return 1.0f;

  float lowSat    = inSaturation * inSaturation * inSaturation;  // Compute the low saturation value
  float localHaze = clamp((inHaze - 2.0f) / 15.0f, 0.0f, 1.0f);  // Normalize the local haze value
  localHaze *= localHaze * localHaze;                            // Adjust haze to the power of 3
  return mix(inSaturation, lowSat, localHaze);  // Blend the input saturation with the low saturation value based on local haze
}


inline vec3 tweakVector(vec3 dir, int yIsUp, float horizHeight)
{
  vec3 outDir = dir;
  if(yIsUp == 1)
  {
    outDir = vec3(dir.x, dir.z, dir.y);
  }
  if(horizHeight != 0)
  {
    outDir.z -= horizHeight;
    outDir = normalize(outDir);
  }
  return outDir;
}


inline vec3 tweakColor(vec3 tint, float saturation, float redness)
{
  float intensity = rgbLuminance(tint);
  vec3  gray      = vec3(intensity, intensity, intensity);
  vec3  outTint   = (saturation <= 0.0f) ? gray : mix(gray, tint, saturation);
  outTint *= vec3(1.0f + redness, 1.0f, 1.0f - redness);
  return max(outTint, vec3(0.0f, 0.0f, 0.0f));
}


inline vec2 calcPhysicalScale(float sunDiskScale, float sunGlowIntensity, float sunDiskIntensity)
{
  float sunAngularRadius = 0.00465f;
  float sunDiskRadius    = sunAngularRadius * sunDiskScale;
  float sunGlowRadius    = sunDiskRadius * 10.0f;

  /* We calculate the integral of the glow intensity function */
  float glowFuncIntegral = sunGlowIntensity
                           * ((4.0f * M_PIf) - (24.0f * M_PIf) / (sunGlowRadius * sunGlowRadius)
                              + (24.0f * M_PIf) * sin(sunGlowRadius) / (sunGlowRadius * sunGlowRadius * sunGlowRadius));


  /* Calculate the target sun disk intensity integral (the value towards which
    we must scale to attain a physically-scaled sun intensity */
  float targetSundiskIntegral = sunDiskIntensity * M_PIf;

  /* Subtract the glow integral from the target disk integral,
    limiting the glow power to 50% of the sun disk */
  float skySunglowScale = 1.0f;
  float maxGlowIntegral = 0.5f * targetSundiskIntegral;
  if(glowFuncIntegral > maxGlowIntegral)
  {
    skySunglowScale *= maxGlowIntegral / glowFuncIntegral;
    targetSundiskIntegral -= maxGlowIntegral;
  }
  else
  {
    targetSundiskIntegral -= glowFuncIntegral;
  }

  float sundiskArea            = 2 * M_PIf * (1 - cos(sunDiskRadius));
  float targetSundiskIntensity = targetSundiskIntegral / sundiskArea;

  /* Calculate the actual sun disk intensity, before scaling is applied */
  float actualSundiskIntegral = 1.0f * sundiskArea;
  /* approximation! needs to be re-calculated from the integral of the function */
  float actualSundiskIntensity = sunDiskIntensity * 100.0f * actualSundiskIntegral / sundiskArea;
  /* Apply the proper scaling to get to the target value */
  return vec2((targetSundiskIntensity == 0.0f) ? 0.0f : targetSundiskIntensity / actualSundiskIntensity, skySunglowScale);
}


inline float nightBrightnessAdjustment(vec3 sunDir)
{
  float lmt = 0.30901699437494742410229341718282f;  // ~ cos(72°) or 18° below the horizon
  if(sunDir.z <= -lmt)
    return 0.0f;
  float factor = (sunDir.z + lmt) / lmt;
  factor *= factor;
  factor *= factor;
  return factor;
}

/* @DOC_START
# Function `evalPhysicalSky`
> Returns the radiance of the physical sky model in a given direction.
>
> **Warning:** This function performs expensive atmospheric scattering calculations
> with 20+ trigonometric operations. The environment-map bake
> (`sky_envmap.comp.hlsl`) and C++ code call it; ray tracing shaders go through
> `rtSampleSkyEnv()` (`raytrace_common.h`), which reads the baked map and
> evaluates this function only inside the sun-glow cone the map leaves out.
@DOC_END */
inline vec3 evalPhysicalSky(PhysicalSkyParameters ss, vec3 inDirection)
{
  if(ss.multiplier <= 0.0f)
    return vec3(0.0f, 0.0f, 0.0f);


  vec3  result          = vec3(0.0f, 0.0f, 0.0f);
  float factor          = 1.0f;
  float nightFactor     = 1.0f;
  vec3  outColor        = vec3(0.0f, 0.0f, 0.0f);
  vec3  rgbScale        = ss.rgbUnitConversion * ss.multiplier;
  float heightAdjusted  = (ss.horizonHeight + ss.horizonBlur) / 10.0f;
  vec3  dir             = tweakVector(inDirection, ss.yIsUp, heightAdjusted);
  float localHaze       = max(2.0f, 2.0f + ss.haze);
  float localSaturation = tweakSaturation(ss.saturation, localHaze);

  // Calculate the "downness" of the direction (how much it points downward)
  float downness = dir.z;
  vec3  realDir  = dir;
  if(dir.z < 0.001f)
  {
    dir.z = 0.001f;
    dir   = normalize(dir);
  }

  // Adjust the sun direction similarly to the input direction
  vec3 sunDir     = ss.sunDirection;
  sunDir          = tweakVector(sunDir, ss.yIsUp, heightAdjusted);
  vec3 realSunDir = sunDir;
  if(sunDir.z < 0.001f)
  {
    // Adjust brightness for night time
    factor   = nightBrightnessAdjustment(sunDir);
    sunDir.z = 0.001f;
    sunDir   = normalize(sunDir);
  }

  // Calculate the sun and sky color
  vec3 tint = (factor > 0.0f) ? calcSkyColor(sunDir, dir, localHaze, localSaturation) * factor : vec3(0.0f, 0.0f, 0.0f);
  vec3 dataSunColor = calcSunColor(sunDir, (downness > 0) ? localHaze : 2.0f);

  // Add the sun disk and glow if enabled
  if(ss.sunDiskIntensity > 0.0f && ss.sunDiskScale > 0.0f)
  {
    float sunAngle   = acos(clamp(dot(realDir, realSunDir), -1.0f, 1.0f));
    float glowRadius = 0.00465f * ss.sunDiskScale * 10.0f;
    if(sunAngle < glowRadius)
    {
      vec2 scales = calcPhysicalScale(ss.sunDiskScale, ss.sunGlowIntensity, ss.sunDiskIntensity);
      // A value of 0 is at the edge of the glow disk; a value of 1 is in the
      // center of the sun.
      float centerProximity = (1.0f - sunAngle / glowRadius);
      float glowFactor      = pow(centerProximity, 3.0f) * 2.0f * ss.sunGlowIntensity * scales.y;
      float diskFactor =
          smoothstep(0.85f, 0.95f + (localHaze / 500.0f), centerProximity) * 100.0f * ss.sunDiskIntensity * scales.x;
      tint += dataSunColor * (glowFactor + diskFactor);
    }
  }
  outColor = tint * rgbScale;

  // Below the horizon: sample near-horizon sky atmosphere and converge toward
  // a uniform haze color. Physically, looking below the horizon from altitude
  // means looking through maximum atmospheric depth, so colors should tend
  // toward the horizon's scattering color rather than showing a flat ground slab.
  if(downness <= 0.0f)
  {
    float belowAmount = -downness;  // 0 at horizon, 1 at nadir

    // Compress the mirror angle: even steep downward views only sample
    // near-horizon sky (max ~5 degrees elevation). This prevents the deep
    // blue zenith from appearing below the horizon as an obvious mirror.
    float mirrorElev = mix(0.001f, 0.09f, smoothstep(0.0f, 0.5f, belowAmount));
    vec3  mirrorDir  = dir;
    mirrorDir.z      = mirrorElev;
    mirrorDir        = normalize(mirrorDir);
    vec3 mirrorSky =
        (factor > 0.0f) ? calcSkyColor(sunDir, mirrorDir, localHaze, localSaturation) * factor : vec3(0.0f, 0.0f, 0.0f);
    mirrorSky *= rgbScale;

    // Sample the horizon color itself (the color right at the horizon looking
    // toward the sun-side and away, averaged to remove strong directional bias)
    vec3 horizonDir = normalize(vec3(dir.x, dir.y, 0.002f));
    vec3 horizonColor =
        (factor > 0.0f) ? calcSkyColor(sunDir, horizonDir, localHaze, localSaturation) * factor : vec3(0.0f, 0.0f, 0.0f);
    horizonColor *= rgbScale;

    // Blend: near horizon uses mirrored sky, further below converges to
    // the uniform horizon haze color (simulating thick atmosphere)
    float hazeBlend  = smoothstep(0.0f, 0.4f, belowAmount);
    vec3  belowColor = mix(mirrorSky, horizonColor, hazeBlend);

    float horBlur    = ss.horizonBlur / 10.0f;
    float blendWidth = max(horBlur, 0.05f);
    float dness      = smoothstep(0.0f, 1.0f, belowAmount / blendWidth);

    outColor    = mix(outColor, belowColor, dness);
    nightFactor = 1.0f - dness;
  }

  // Attenuate the Preetham model's excessive horizon brightening symmetrically
  // around the horizon (both sky and ground sides) for a smooth transition
  float horizonProximity = 1.0f - smoothstep(0.0f, 0.15f, abs(downness));
  outColor *= mix(1.0f, 0.55f, horizonProximity);

  // Adjusting the color based on the saturation and red-blue shift
  outColor = tweakColor(outColor, localSaturation, ss.redblueshift);
  result   = outColor;

  // === Sunrise/Sunset Warm Glow ===
  // Extended atmospheric path at low sun angles scatters away short wavelengths,
  // warming the sky — strongest toward the sun and near the horizon
  {
    float sunElev = realSunDir.z;
    // Active when sun is between ~16° above and ~7° below the horizon
    float warmth = (1.0f - smoothstep(0.05f, 0.28f, sunElev)) * smoothstep(-0.13f, -0.01f, sunElev);
    if(warmth > 0.0f)
    {
      float sunViewCos      = dot(normalize(realDir), normalize(realSunDir));
      float sunGlow         = smoothstep(-0.3f, 1.0f, sunViewCos);
      float viewHorizonBand = 1.0f - smoothstep(0.0f, 0.35f, abs(downness));
      float warmIntensity   = warmth * (sunGlow * 0.5f + viewHorizonBand * 0.3f + 0.1f);
      vec3  warmTint        = vec3(1.5f, 0.65f, 0.3f);
      result                = mix(result, result * warmTint, warmIntensity);
    }
  }

  // === Twilight Blue Shift (Blue Hour) ===
  // Chappuis ozone absorption removes red/orange during civil/nautical twilight,
  // producing the characteristic deep blue sky
  {
    float sunElev = realSunDir.z;
    // Active when sun is between ~1° and ~20° below the horizon
    float blueness = (1.0f - smoothstep(-0.06f, 0.01f, sunElev)) * smoothstep(-0.35f, -0.15f, sunElev);
    if(blueness > 0.0f)
    {
      vec3  blueTint     = vec3(0.4f, 0.5f, 1.0f);
      float upperSky     = smoothstep(-0.05f, 0.3f, realDir.z);
      float tintStrength = blueness * mix(0.35f, 0.75f, upperSky);
      result             = mix(result, result * blueTint, tintStrength);

      // Additive twilight glow (the Preetham model fades to black, but the real
      // twilight sky retains visible blue luminance from ozone-filtered scattering)
      float skyUp = max(0.0f, realDir.z + 0.05f);
      result += vec3(0.12f, 0.18f, 0.55f) * (2000.0f * rgbScale.x * blueness * skyUp);
    }
  }

  // Adding the night sky color, scaled by how far below the horizon the sun is
  if(nightFactor > 0.0f)
  {
    vec3 night = ss.nightColor * nightFactor * (1.0f - factor);
    result += night;
  }

  return result;
}

// Uniformly samples a spherical cap: the part of the surface of a sphere
// where z ranges from z_min to 1. If randomSample.y is sampled in the closed
// interval [0,1], this samples z in [z_min, 1] and a closed cap will be sampled;
// if randomSample.y is sampled in the half-open interval [0,1), then z is in
// (z_min, 1] and an open cap will be sampled.
inline vec3 sampleSphericalCap(float z_min, vec2 xi)
{
  float z   = mix(1.F, z_min, xi.y);
  float r   = sqrt(max(0.F, 1.F - z * z));
  float phi = 2.0f * M_PIf * xi.x;
  float x   = r * cos(phi);
  float y   = r * sin(phi);
  return vec3(x, y, z);
}

// Probability that samplePhysicalSky samples the sun.
// If the sun is too small, we never sample it.
inline float physicalSkySunProbability(PhysicalSkyParameters ss, vec3 hitNormal)
{
  // PhysicalSkyParameters supports both Y-up and Z-up worlds; a hard-coded .z
  // would make the sun proposal depend on azimuth in a Y-up world and waste
  // night-time samples below the horizon.
  float sunElevation = (ss.yIsUp != 0) ? ss.sunDirection.y : ss.sunDirection.z;
  if(ss.sunDiskScale <= 1e-5f || sunElevation <= 0.0f)
    return 0.0f;

  return clamp(ss.sunDiskIntensity * sunElevation * 0.5f + 0.5f, 0.1f, 0.9f);
}

/* @DOC_START
# Function `samplePhysicalSkyPDF`
> Returns the probability that `samplePhysicalSky` samples a certain direction.
@DOC_END */
inline float samplePhysicalSkyPDF(PhysicalSkyParameters ss, vec3 inDirection, bool isSunSample, vec3 hitNormal)
{

  const float sunAngularRadius = 0.00465f * ss.sunDiskScale;
  // If we choose the sky, this is the probability of choosing a given direction:
  const float skyPdf = 1.0f / (2.0f * M_PIf);
  // This factor of 1.5f is because of the lower bound on the sun's
  // smoothstep when computing `diskFactor` in `evalPhysicalSky`.
  const float sunSampleAngularRadius = 1.5f * sunAngularRadius;
  // Use first-degree Taylor series expansion around 0 for better precision
  const float sunSampleSolidAngle = (sunSampleAngularRadius < 0.001f) ?
                                        M_PIf * sunSampleAngularRadius * sunSampleAngularRadius :
                                        2.0f * M_PIf * (1.0f - cos(sunSampleAngularRadius));
  // If we choose the sun, this is the probability of choosing a given direction:
  const float sunPdf = isSunSample ? 1.0f / sunSampleSolidAngle : 0.0f;
  return mix(skyPdf, sunPdf, physicalSkySunProbability(ss, hitNormal));
}

/* @DOC_START
# Function `samplePhysicalSky`
> Samples the physical sky model using two random values, returning a `SkySamplingResult`.
> 
> **IMPORTANT:** This function returns a sampling direction and PDF, but leaves 
> `result.radiance` as zero. The caller MUST evaluate radiance separately; the
> ray-tracing shaders use rtSampleSkyEnv() (renderer/raytrace_common.h), since the
> baked map omits the sun disk:
> ```hlsl
> SkySamplingResult result = samplePhysicalSky(skyInfo, randomSample, hitNormal);
> result.radiance = rtSampleSkyEnv(result.direction);
> ```
> 
> This design avoids expensive `evalPhysicalSky()` calls and allows the caller to
> use the pre-computed environment map for optimal performance.
@DOC_END  */
inline SkySamplingResult samplePhysicalSky(PhysicalSkyParameters ss, vec2 randomSample, vec3 hitNormal)
{
  SkySamplingResult result;

  // Decide whether to sample sun or sky
  float sunProb   = physicalSkySunProbability(ss, hitNormal);
  float z_min     = 0.0f;  // Minimum z-value of the spherical cap we'll sample
  bool  sampleSun = randomSample.x < sunProb;
  if(sampleSun)
  {
    // Adjust the range of the random value so we can use it again:
    randomSample.x = randomSample.x / sunProb;
    // Sample the sun by doing uniform spherical cap sampling around the +z
    // axis, then rotating the +z axis so that it points towards the sun.
    const float sunSampleAngularRadius = 1.5f * 0.00465f * ss.sunDiskScale;
    z_min                              = cos(sunSampleAngularRadius);
  }
  else
  {
    // Adjust the range of the random value so we can use it again:
    randomSample.x = (randomSample.x - sunProb) / (1.0f - sunProb);
  }

  result.direction = sampleSphericalCap(z_min, randomSample);

  // Rotate the +z-centered sample onto the sun or the hit normal. localCoordsToDir
  // stays valid when that axis is +-Z, where a cross product with +Z degenerates.
  const vec3 axis  = sampleSun ? ss.sunDirection : hitNormal;
  result.direction = localCoordsToDir(axis, result.direction.x, result.direction.y, result.direction.z);
  result.direction = normalize(result.direction);


  // NOTE: Radiance is intentionally left as zero here.
  // The caller MUST evaluate radiance after calling this function (rtSampleSkyEnv in the RT shaders).
  // This avoids the circular dependency where skyEnvMap is not in scope in dh_sky.h
  result.radiance = vec3(0.0f, 0.0f, 0.0f);

  result.pdf = samplePhysicalSkyPDF(ss, result.direction, sampleSun, hitNormal);
  return result;
}

////////////////////////////////////////////////////////////////////////
// Environment Map Sampling (Optimized for Ray Tracing)
////////////////////////////////////////////////////////////////////////

#ifndef __cplusplus  // HLSL only - texture sampling

/* @DOC_START
# Function `directionToLatLong`
> Converts a 3D direction vector to latitude-longitude UV coordinates for environment map sampling.
@DOC_END */
inline vec2 directionToLatLong(vec3 d)
{
  // atan is scale-invariant so normalization is unnecessary for azimuth.
  // For elevation, asin(y/|d|) == atan(y, length(d.xz)), also scale-invariant.
  float u = atan(d.x, d.z) * (0.5 / M_PIf) + 0.5;
  float v = atan(d.y, length(d.xz)) * (1.0 / M_PIf) + 0.5;
  return vec2(u, v);
}

/* @DOC_START
# Function `sampleSkyEnvironmentMap`
> Samples a pre-computed latitude-longitude environment map for a given direction:
> a single texture lookup instead of 20+ trigonometric operations.
>
> The environment map is re-baked by a compute shader (`sky_envmap.comp.hlsl`)
> whenever the sky parameters change. The ray tracing shaders sample it through
> `rtSampleSkyEnv()` (`raytrace_common.h`), which also covers the sun glow.
@DOC_END */
inline vec3 sampleSkyEnvironmentMap(uint texSlot, uint samSlot, vec3 direction)
{
  vec2 uv = directionToLatLong(direction);
  return HEAP_TEX_SAMPLE_LOD_2D(texSlot, samSlot, uv, 0.0).rgb;
}

#endif  // !__cplusplus

#ifdef __cplusplus
}  // namespace nvpro_shaders
#endif


#endif  // DH_SKY_H
