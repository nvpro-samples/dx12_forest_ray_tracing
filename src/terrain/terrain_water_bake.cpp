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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <vector>

#include "nvutils/parallel_work.hpp"
#include "nvutils/logger.hpp"

#include "terrain_generator.hpp"

namespace terraingen {

// -----------------------------------------------------------------------------
// Puddle / wetness reference-height bake
// -----------------------------------------------------------------------------
//
// Produces terrain.water: the absolute world-space water level per texel (and
// the standing depth derived from it). Runs last in createTerrain, after the
// height quantization the shader's heightmap also uses, and is cached with the
// Terrain; it reads only the sample heights, TERRAIN_ATTR_WET, maxHeight and size.
//
// The level is absolute because the renderer compares it with a different
// surface (full-resolution heightmap + stamp map + displacement); clamping to
// max(surface, level) cannot overshoot however those terms move the ground.
// Consumers derive d = level - terrainHeight, one continuous field:
//
//     d >  0          standing water, d is the depth in meters
//    -0.5 < d <= 0    damp ground (wet slopes, puddle fringe)
//     d <= -0.5       dry
//
// A height comparison rather than a painted mask keeps puddles level and their
// outline on the contour lines.
//
// The wet mask comes from the attribute bit, never the material map: the map's
// variant nibble is a random per-cell pick that can name a "wet" variant.
//
// The bake runs at half heightmap resolution, so it describes pools and channel
// floors; sub-meter puddle shape is procedural in the shader.
namespace {

// Fraction of a basin's texels that must be flagged wet in the source labeling
// before it is allowed to hold standing water.
//
// The acceptance test is per *basin*, not per texel, and that distinction is
// what keeps a pool's surface flat: neighboring cells of one pond cannot
// disagree, so the level never has to be reconstructed by filtering.  A basin is
// accepted or rejected whole, and if accepted every texel in it gets the same
// level.
constexpr float kPuddleBasinWetFraction = 0.18f;

// The shallow film: water following the terrain in open, sloping drainage that
// depression filling (closed basins only) cannot find. Its base thickness on flat wet
// ground is zero; the damp field shades wet ground, and only hollows and basins hold water.
constexpr float kPuddleFilmDepth = 0.0f;
// How deep the film may get in a hollow, and the radius the hollow is measured
// over.  A gully or a swale is not a closed basin, so the fill will never touch
// it, but it holds real standing water all the same.  On flat ground the hollow
// term is zero and the film stays a thin sheet.
//
// Bounded because a deep hollow is the one place the film can stand well above
// dry ground: the wetness mask can end inside a dip, putting a thick sheet next
// to bare soil at the same height.  Depth beyond this belongs to a basin, whose
// containment is guaranteed by construction.
constexpr float kPuddleFilmMaxDepth       = 0.45f;
constexpr float kPuddleHollowRadiusMeters = 9.0f;
// How far below its surroundings a texel must sit before it holds water.
constexpr float kPuddleHollowThreshold = 0.025f;
constexpr float kPuddleFilmSlopeSoft   = 0.07f;
constexpr float kPuddleFilmSlopeHard   = 0.16f;
// Blurred-wetness ramp of the film: no film below kPuddleFilmWetStart, full
// film weight kPuddleFilmWetRange above it.
constexpr float kPuddleFilmWetStart = 0.45f;
constexpr float kPuddleFilmWetRange = 0.50f;
// A cell counts as part of a filled basin once the fill raised it this far
// above its own ground; below that it is floor roughness, not water.
constexpr float kPuddleBasinEpsilon = 1e-3f;
// How far the ground may fall away from a texel, *beyond its own film depth*,
// before it gets no film.
//
// The film needs no spill logic, but it must not overhang: at the lip of a drop
// the flatness gate passes -- the lip itself is flat, the fall is one texel over
// -- and the sheet hangs a bright line out over the edge.  A rejection test
// rather than a continuous clamp, because basing the film on the lowest
// neighboring ground instead sinks it below its own ground almost everywhere:
// ordinary terrain roughness always offers some slightly lower neighbor.
constexpr float kPuddleFilmOverhang = 0.15f;
// The most the film's thickness may change between neighboring texels. The wetness
// and slope gates can end on level ground; bounding the gradient keeps the film from
// ending in a vertical face against dry soil.
constexpr float kPuddleFilmTaperPerTexel = 0.04f;
// Water never stands deeper than this in the puddle regime. Also the ceiling on the
// local relief a basin may have and still count as fillable, which stops a mis-detected
// rim flooding a hillside.
constexpr float kPuddleMaxDepth = 1.80f;
// Reference offsets for the two non-ponding cases.  Damp cells sit just below
// the surface so d lands at the top of the wetness ramp; dry cells sit far
// enough below that d clears the ramp even after blurring.
constexpr float kDampOffset = 0.02f;
constexpr float kDryOffset  = 0.60f;
// Blur radius for the damp field.  Produces the gradual damp-to-dry falloff
// around the drainage network instead of the hard 0.5-threshold edge that the
// material-variant swap gives on its own.
constexpr float kDampBlurMeters = 6.0f;
// Depression fill: the drain step that keeps flat basin floors sloping
// outward, and the sweep cap of the four-direction raster relaxation.
constexpr float    kFillEps       = 1e-4f;
constexpr uint32_t kFillMaxSweeps = 24;
// Sweeps of the film-taper relaxation.
constexpr uint32_t kFilmTaperSweeps = 8;

// The 4-connected neighborhood in the order the sweeps below visit it:
// -x, +x, -y, +y.
constexpr int32_t kFourNeighbors[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};

// Cell order of raster sweep number `sweep` over a pw x ph grid: bit 1 picks
// vertical over horizontal scan lines and bit 0 reverses the scan, so four
// consecutive sweeps cover all four directions. Calls fn(x, y, i) with i the
// linear cell index.
template <class Fn>
void forEachCellInSweep(uint32_t sweep, uint32_t pw, uint32_t ph, Fn&& fn)
{
  const bool    vertical = (sweep & 2u) != 0u;
  const bool    reverse  = (sweep & 1u) != 0u;
  const int32_t outerN   = int32_t(vertical ? pw : ph);
  const int32_t innerN   = int32_t(vertical ? ph : pw);
  for(int32_t o = 0; o < outerN; ++o)
  {
    for(int32_t k = 0; k < innerN; ++k)
    {
      const int32_t  u = reverse ? innerN - 1 - k : k;
      const uint32_t x = uint32_t(vertical ? o : u);
      const uint32_t y = uint32_t(vertical ? u : o);
      fn(x, y, size_t(y) * pw + x);
    }
  }
}

enum class BoxOp
{
  eMin,
  eMax,
  eMean
};

// One separable 1D pass of a box min / max / mean over `radius` cells.
void boxPass1D(const std::vector<float>& src, std::vector<float>& dst, uint32_t w, uint32_t h, int32_t radius, bool horizontal, BoxOp op, uint32_t numThreads)
{
  const uint32_t outerCount = horizontal ? h : w;
  const uint32_t innerCount = horizontal ? w : h;
  const size_t   innerStep  = horizontal ? size_t(1) : size_t(w);

  nvutils::parallel_batches(
      outerCount,
      [&](uint64_t outer) {
        const size_t base = horizontal ? size_t(outer) * w : size_t(outer);
        for(uint32_t i = 0; i < innerCount; ++i)
        {
          const int32_t lo  = std::max<int32_t>(0, int32_t(i) - radius);
          const int32_t hi  = std::min<int32_t>(int32_t(innerCount) - 1, int32_t(i) + radius);
          float         acc = (op == BoxOp::eMin) ? std::numeric_limits<float>::max() :
                              (op == BoxOp::eMax) ? -std::numeric_limits<float>::max() :
                                                    0.0f;
          for(int32_t k = lo; k <= hi; ++k)
          {
            const float v = src[base + size_t(k) * innerStep];
            if(op == BoxOp::eMin)
              acc = std::min(acc, v);
            else if(op == BoxOp::eMax)
              acc = std::max(acc, v);
            else
              acc += v;
          }
          if(op == BoxOp::eMean)
            acc /= float(hi - lo + 1);
          dst[base + size_t(i) * innerStep] = acc;
        }
      },
      numThreads);
}

// Full separable 2D pass.  `scratch` is reused by every call so the bake does
// not allocate a fresh full-resolution temporary per filter.
void boxFilter2D(std::vector<float>& field, std::vector<float>& scratch, uint32_t w, uint32_t h, int32_t radius, BoxOp op, uint32_t numThreads)
{
  if(radius <= 0)
    return;
  boxPass1D(field, scratch, w, h, radius, true, op, numThreads);
  boxPass1D(scratch, field, w, h, radius, false, op, numThreads);
}

}  // namespace

void bakeTerrainWaterField(Terrain& terrain, uint32_t numThreads)
{
  const uint32_t hw = terrain.samples.sizeX;
  const uint32_t hh = terrain.samples.sizeY;
  if(hw < 4 || hh < 4)
    return;

  const uint32_t pw    = std::max(2u, hw / 2u);
  const uint32_t ph    = std::max(2u, hh / 2u);
  const float    cellX = terrain.size.x / float(pw);
  const float    cellY = terrain.size.y / float(ph);
  const float    cell  = 0.5f * (cellX + cellY);
  const size_t   n     = size_t(pw) * ph;

  std::vector<float>& surface = terrain.water.surface;

  const auto worldHeight = [&](uint32_t x, uint32_t y) -> float {
    return terrain.samples.get(x, y).height * terrain.maxHeight;
  };

  // ---- Downsample.  The height must be the *mean* of the 2x2 block, not the
  // min: the shader reads the full-resolution heightmap with a linear filter,
  // so at this texel center it gets the mean.  Any other reducer shows up as a
  // constant bias in d, and on steep ground the min sits tens of centimeters
  // below the mean -- the same order as the puddle depths themselves.
  std::vector<float> height(n, 0.0f);
  // The *lowest* full-resolution sample in each block, kept alongside the mean.
  // The two answer different questions and the dry datum needs this one; see the
  // note where it is used.
  std::vector<float>   heightMin(n, 0.0f);
  std::vector<uint8_t> wet(n, 0u);
  std::atomic<size_t>  wetCount{0};

  // Pooled: the body uses an atomic, which par_unseq does not allow.
  nvutils::parallel_batches_pooled(
      n,
      [&](uint64_t i, uint32_t) {
        const uint32_t px = uint32_t(i) % pw;
        const uint32_t py = uint32_t(i) / pw;
        const uint32_t x0 = std::min(px * 2u, hw - 1u);
        const uint32_t y0 = std::min(py * 2u, hh - 1u);
        const uint32_t x1 = std::min(x0 + 1u, hw - 1u);
        const uint32_t y1 = std::min(y0 + 1u, hh - 1u);

        float    sumH   = 0.0f;
        float    minH   = std::numeric_limits<float>::max();
        uint32_t taps   = 0;
        bool     anyWet = false;
        for(uint32_t y = y0; y <= y1; ++y)
        {
          for(uint32_t x = x0; x <= x1; ++x)
          {
            const float wh = worldHeight(x, y);
            sumH += wh;
            minH = std::min(minH, wh);
            ++taps;
            if((terrain.samples.get(x, y).attributes & terraingen::TERRAIN_ATTR_WET) != 0)
              anyWet = true;
          }
        }
        height[i]    = sumH / float(taps);
        heightMin[i] = minH;
        wet[i]       = anyWet ? 1u : 0u;
        if(anyWet)
          wetCount.fetch_add(1, std::memory_order_relaxed);
      },
      numThreads);

  {
    // Raw (pre-2x2-OR) wet fraction, which bounds how much water this asset can produce.
    std::atomic<size_t> rawWet{0};
    nvutils::parallel_batches_pooled(
        size_t(hw) * hh,
        [&](uint64_t i, uint32_t) {
          if((terrain.samples.get(uint32_t(i % hw), uint32_t(i / hw)).attributes & terraingen::TERRAIN_ATTR_WET) != 0)
            rawWet.fetch_add(1, std::memory_order_relaxed);
        },
        numThreads);
    LOGI("Puddle bake: raw wet attribute on %.2f%% of heightmap cells\n", 100.0 * double(rawWet.load()) / double(size_t(hw) * hh));
  }

  if(wetCount.load() == 0)
  {
    LOGI("Puddle bake: no TERRAIN_ATTR_WET cells, skipping.\n");
    return;
  }

  // ---- Fill the depressions.
  //
  // Planchon-Darboux: flood the map, pin the border to the terrain and drain.
  // Each cell settles at the spill elevation of its basin, so water can never
  // stand above the ground around it (a morphological closing can: it reaches
  // across cliff lips). Raster sweeps in four alternating directions replace the
  // priority queue and converge in a handful of passes.
  std::vector<float> filled(n, 0.0f);
  {
    // Timed and sweep-counted in the log: this is the one loop here whose cost
    // depends on the terrain rather than on the map size, so a heightmap that
    // makes it iterate to the cap is visible in the load log.
    const auto  fillStart = std::chrono::steady_clock::now();
    const float kHigh     = 1e9f;
    nvutils::parallel_batches(
        n,
        [&](uint64_t i) {
          const uint32_t x      = uint32_t(i) % pw;
          const uint32_t y      = uint32_t(i) / pw;
          const bool     border = (x == 0 || y == 0 || x + 1 == pw || y + 1 == ph);
          filled[i]             = border ? height[i] : kHigh;
        },
        numThreads);

    uint32_t sweeps = 0;
    for(; sweeps < kFillMaxSweeps; ++sweeps)
    {
      uint64_t changed = 0;
      forEachCellInSweep(sweeps, pw, ph, [&](uint32_t x, uint32_t y, size_t i) {
        if(filled[i] <= height[i])
          return;
        for(int32_t d = 0; d < 4; ++d)
        {
          const int32_t nx = int32_t(x) + kFourNeighbors[d][0];
          const int32_t ny = int32_t(y) + kFourNeighbors[d][1];
          if(nx < 0 || ny < 0 || nx >= int32_t(pw) || ny >= int32_t(ph))
            continue;
          const size_t j = size_t(ny) * pw + uint32_t(nx);
          if(height[i] >= filled[j] + kFillEps)
          {
            filled[i] = height[i];  // drains straight out: this cell is dry
            ++changed;
            break;
          }
          if(filled[i] > filled[j] + kFillEps)
          {
            filled[i] = filled[j] + kFillEps;
            ++changed;
          }
        }
      });
      if(changed == 0)
        break;
    }
    const double fillMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fillStart).count();
    LOGI("Puddle bake: depression fill settled after %u sweeps (%.1f ms)\n", sweeps, fillMs);
    // Unconverged cells keep kHigh and later flood to kPuddleMaxDepth.
    if(sweeps == kFillMaxSweeps)
      LOGW("Puddle bake: depression fill did not converge in %u sweeps; some basins may be over-filled\n", kFillMaxSweeps);
  }

  // ---- Local relief fields for the film.
  //
  // hollow: how far each texel sits below the average ground around it.
  // Positive in a gully or a swale, zero on a plane, negative on a rise.
  std::vector<float> hollow = height;
  {
    const int32_t hollowRadius = std::max(1, int32_t(std::lround(kPuddleHollowRadiusMeters / std::max(cell, 1e-3f))));
    std::vector<float> scratchH(n, 0.0f);
    boxFilter2D(hollow, scratchH, pw, ph, hollowRadius, BoxOp::eMean, numThreads);
    nvutils::parallel_batches(n, [&](uint64_t i) { hollow[i] = std::max(0.0f, hollow[i] - height[i]); }, numThreads);
  }

  // slopeField: ground slope, which gates the film.  Basins do not need it: a
  // filled depression is flat by construction, so there is nothing to reject.
  // filmDrop: the largest drop from a texel to the ground beside it, for the
  // overhang test below.  On level ground this is centimeters; at the lip of a
  // cliff it is the height of the cliff.
  std::vector<float> filmDrop(n, 0.0f);
  std::vector<float> slopeField(n, 0.0f);
  nvutils::parallel_batches(
      n,
      [&](uint64_t i) {
        const uint32_t sx0 = uint32_t(i) % pw;
        const uint32_t sy0 = uint32_t(i) / pw;
        const uint32_t sxm = sx0 > 0 ? sx0 - 1 : sx0;
        const uint32_t sxp = std::min(sx0 + 1u, pw - 1u);
        const uint32_t sym = sy0 > 0 ? sy0 - 1 : sy0;
        const uint32_t syp = std::min(sy0 + 1u, ph - 1u);
        const float    gx =
            (height[size_t(sy0) * pw + sxp] - height[size_t(sy0) * pw + sxm]) / std::max(cellX * float(sxp - sxm), 1e-4f);
        const float gy =
            (height[size_t(syp) * pw + sx0] - height[size_t(sym) * pw + sx0]) / std::max(cellY * float(syp - sym), 1e-4f);
        slopeField[i] = std::sqrt(gx * gx + gy * gy);

        const float lowest = std::min(std::min(height[i], height[size_t(sy0) * pw + sxm]),
                                      std::min(std::min(height[size_t(sy0) * pw + sxp], height[size_t(sym) * pw + sx0]),
                                               height[size_t(syp) * pw + sx0]));
        filmDrop[i]        = height[i] - lowest;
      },
      numThreads);

  // ---- One level per basin.
  //
  // Every cell the fill raised belongs to some depression; the connected
  // components of that set are the basins.  Each is accepted or rejected whole
  // on how much of it the source labeling calls wet -- which keeps pools on the
  // drainage network rather than flooding every dimple -- and then assigned a
  // single level.  That single level is the point: the surface is flat because
  // it is one number, not because a filter happened to flatten it.
  //
  // The depth cap applies to that one number too, measured from the basin's
  // deepest point.  Capping per texel would make the level track the bed, a
  // meter-thick blanket following the terrain rather than a pond; capping the
  // level leaves a too-deep basin filled to the cap with its floor dry around
  // the edges, which is what a partly-filled hollow looks like.
  const float        kNoPool = -1e9f;
  std::vector<float> pool(n, kNoPool);
  {
    std::vector<uint8_t> visited(n, 0u);
    std::vector<size_t>  stack;
    std::vector<size_t>  cells;
    uint32_t             accepted = 0, rejected = 0;
    for(size_t seed = 0; seed < n; ++seed)
    {
      if(visited[seed] || filled[seed] <= height[seed] + kPuddleBasinEpsilon)
        continue;
      cells.clear();
      stack.clear();
      stack.push_back(seed);
      visited[seed]   = 1u;
      float    floorH = std::numeric_limits<float>::max();
      float    spill  = -std::numeric_limits<float>::max();
      uint64_t wetCnt = 0;
      while(!stack.empty())
      {
        const size_t i = stack.back();
        stack.pop_back();
        cells.push_back(i);
        floorH = std::min(floorH, height[i]);
        spill  = std::max(spill, filled[i]);
        wetCnt += wet[i] ? 1u : 0u;

        const uint32_t x = uint32_t(i) % pw;
        const uint32_t y = uint32_t(i) / pw;
        for(int32_t d = 0; d < 4; ++d)
        {
          const int32_t nx = int32_t(x) + kFourNeighbors[d][0];
          const int32_t ny = int32_t(y) + kFourNeighbors[d][1];
          if(nx < 0 || ny < 0 || nx >= int32_t(pw) || ny >= int32_t(ph))
            continue;
          const size_t j = size_t(ny) * pw + uint32_t(nx);
          if(visited[j] || filled[j] <= height[j] + kPuddleBasinEpsilon)
            continue;
          visited[j] = 1u;
          stack.push_back(j);
        }
      }
      if(float(wetCnt) < kPuddleBasinWetFraction * float(cells.size()))
      {
        ++rejected;
        continue;
      }
      ++accepted;
      const float level = std::min(spill, floorH + kPuddleMaxDepth);
      for(size_t i : cells)
      {
        if(height[i] < level)
          pool[i] = level;
      }
    }
    LOGI("Puddle bake: %u basins hold water, %u rejected as dry\n", accepted, rejected);
  }

  // ---- Damp field.  Blur the wetness *weight*, never an absolute height: a
  // blurred height field on a slope sits well above the terrain on the downhill
  // side, which would conjure standing water onto every hillside -- the exact
  // artifact this whole design exists to avoid.  Offsetting the local height by
  // a blurred weight instead keeps d strictly negative outside the pools while
  // still giving a smooth damp-to-dry falloff around the drainage network.
  std::vector<float> scratch(n, 0.0f);
  std::vector<float> dampWeight(n, 0.0f);
  nvutils::parallel_batches(n, [&](uint64_t i) { dampWeight[i] = wet[i] ? 1.0f : 0.0f; }, numThreads);
  const int32_t dampRadius = std::max(1, int32_t(std::lround(kDampBlurMeters / std::max(cell, 1e-3f))));
  boxFilter2D(dampWeight, scratch, pw, ph, dampRadius, BoxOp::eMean, numThreads);

  // ---- Film thickness as a field, so its gradient can be bounded.
  std::vector<float> filmDepthField(n, 0.0f);
  nvutils::parallel_batches(
      n,
      [&](uint64_t i) {
        const float w = std::clamp(dampWeight[i], 0.0f, 1.0f);
        const float t =
            std::clamp((slopeField[i] - kPuddleFilmSlopeSoft) / (kPuddleFilmSlopeHard - kPuddleFilmSlopeSoft), 0.0f, 1.0f);
        const float flat  = 1.0f - t * t * (3.0f - 2.0f * t);
        const float filmW = std::clamp((w - kPuddleFilmWetStart) / kPuddleFilmWetRange, 0.0f, 1.0f);
        if(filmW <= 0.0f || flat <= 0.0f || filmDrop[i] > kPuddleFilmOverhang)
          return;
        const float hollowDepth = std::max(0.0f, hollow[i] - kPuddleHollowThreshold);
        filmDepthField[i] = std::min(kPuddleFilmMaxDepth, kPuddleFilmDepth + hollowDepth) * flat * flat * filmW * filmW;
      },
      numThreads);

  // Grassfire relaxation: no texel may be thicker than its neighbor plus the
  // taper. Sweeps in alternating directions, so the limit propagates the length
  // of a shoreline in a handful of passes rather than one texel per pass.
  for(uint32_t sweep = 0; sweep < kFilmTaperSweeps; ++sweep)
  {
    forEachCellInSweep(sweep, pw, ph, [&](uint32_t x, uint32_t y, size_t i) {
      if(filmDepthField[i] <= 0.0f)
        return;
      float limit = filmDepthField[i];
      for(int32_t d = 0; d < 4; ++d)
      {
        const int32_t nx = int32_t(x) + kFourNeighbors[d][0];
        const int32_t ny = int32_t(y) + kFourNeighbors[d][1];
        if(nx < 0 || ny < 0 || nx >= int32_t(pw) || ny >= int32_t(ph))
          continue;
        limit = std::min(limit, filmDepthField[size_t(ny) * pw + uint32_t(nx)] + kPuddleFilmTaperPerTexel);
      }
      filmDepthField[i] = limit;
    });
  }

  // The dry / damp datum uses the block minimum, eroded by one texel for the
  // bilinear fetch, not the mean: the shader takes the bed from the full-res
  // heightmap, so this keeps d negative everywhere the texel covers, which the
  // sign-packed damp / deep channel relies on (on a rock face the mean would
  // put water on the wall). Pools and the film keep the mean: they need a
  // metric depth and only sit on flat ground.
  std::vector<float> dryDatum(n, 0.0f);
  nvutils::parallel_batches(
      n,
      [&](uint64_t i) {
        const uint32_t x = uint32_t(i) % pw;
        const uint32_t y = uint32_t(i) / pw;
        float          m = heightMin[i];
        // The full 3x3, diagonals included, is what makes this exact.  A bilinear
        // fetch inside this texel blends four adjacent texels; each carries the
        // minimum of its own 3x3, and every one of those neighborhoods contains
        // this texel's block.  So each of the four datums is already below the
        // lowest ground here, and so is any convex combination of them.  Without
        // the diagonals that no longer holds and water leaks onto a few texels.
        for(int32_t dy = -1; dy <= 1; ++dy)
        {
          for(int32_t dx = -1; dx <= 1; ++dx)
          {
            const int32_t nx = int32_t(x) + dx;
            const int32_t ny = int32_t(y) + dy;
            if(nx < 0 || ny < 0 || nx >= int32_t(pw) || ny >= int32_t(ph))
              continue;
            m = std::min(m, heightMin[size_t(ny) * pw + uint32_t(nx)]);
          }
        }
        dryDatum[i] = m;
      },
      numThreads);

  surface.resize(n);
  nvutils::parallel_batches(
      n,
      [&](uint64_t i) {
        // No sentinel value anywhere in this image: it is sampled with a linear
        // filter, and interpolating against a large negative would smear garbage
        // across every pool edge.  Dry texels carry a real (negative) depth.
        const float w    = std::clamp(dampWeight[i], 0.0f, 1.0f);
        const float damp = dryDatum[i] - (kDryOffset + w * (kDampOffset - kDryOffset));

        float level = damp;
        if(filmDepthField[i] > 0.0f)
          level = std::max(level, height[i] + filmDepthField[i]);
        if(pool[i] > 0.5f * kNoPool)
          level = std::max(level, pool[i]);
        surface[i] = level;
      },
      numThreads);

  terrain.water.width  = pw;
  terrain.water.height = ph;

  // Depth as well as the reference height.  The shading wants the absolute
  // level, but the forest generator and the footstep audio want meters of water
  // under a point, and deriving it here saves them re-deriving the bed.
  terrain.water.depth.resize(n);
  nvutils::parallel_batches(n, [&](uint64_t i) { terrain.water.depth[i] = std::max(0.0f, surface[i] - height[i]); }, numThreads);

  size_t flooded  = 0;
  double depthSum = 0.0;
  float  maxDepth = 0.0f;
  for(size_t i = 0; i < n; ++i)
  {
    const float d = surface[i] - height[i];
    if(d > 0.0f)
    {
      ++flooded;
      depthSum += d;
      maxDepth = std::max(maxDepth, d);
    }
  }
  // Where the water is, in world coordinates, so a camera can be pointed at a
  // puddle on a large terrain.  Coarse buckets, top few by flooded area.
  {
    const uint32_t        kBuckets = 48;
    std::vector<uint32_t> bucketCount(size_t(kBuckets) * kBuckets, 0u);
    std::vector<double>   bucketLevel(size_t(kBuckets) * kBuckets, 0.0);
    for(size_t i = 0; i < n; ++i)
    {
      if(surface[i] <= height[i])
        continue;
      const uint32_t bx = std::min(kBuckets - 1u, uint32_t(uint32_t(i % pw) * kBuckets / pw));
      const uint32_t by = std::min(kBuckets - 1u, uint32_t(uint32_t(i / pw) * kBuckets / ph));
      bucketCount[size_t(by) * kBuckets + bx] += 1u;
      bucketLevel[size_t(by) * kBuckets + bx] += double(surface[i]);
    }
    std::vector<uint32_t> order(bucketCount.size());
    for(uint32_t i = 0; i < order.size(); ++i)
      order[i] = i;
    std::partial_sort(order.begin(), order.begin() + std::min<size_t>(5, order.size()), order.end(),
                      [&](uint32_t a, uint32_t b) { return bucketCount[a] > bucketCount[b]; });

    const float halfX = terrain.size.x * 0.5f;
    const float halfZ = terrain.size.y * 0.5f;
    for(uint32_t k = 0; k < std::min<size_t>(5, order.size()); ++k)
    {
      const uint32_t b = order[k];
      if(bucketCount[b] == 0u)
        break;
      const float wx = (float(b % kBuckets) + 0.5f) / float(kBuckets) * terrain.size.x - halfX;
      const float wz = (float(b / kBuckets) + 0.5f) / float(kBuckets) * terrain.size.y - halfZ;
      LOGI("Puddle bake: pool cluster %u at world (%.1f, %.1f), level %.2f m, %u texels (%.0f m2)\n", k, wx, wz,
           bucketLevel[b] / double(bucketCount[b]), bucketCount[b], double(bucketCount[b]) * cellX * cellY);
    }
  }

  LOGI("Puddle bake: %ux%u (%.2f m/texel), wet %.2f%%, standing water %.2f%% (mean %.3f m, max %.3f m)\n", pw, ph, cell,
       100.0 * double(wetCount.load()) / double(n), 100.0 * double(flooded) / double(n),
       flooded ? depthSum / double(flooded) : 0.0, maxDepth);
}

// Hash of every tuning constant above, mixed into the terrain asset cache key
// so tuning one invalidates the cached field.  Algorithm changes (e.g. the 2x
// downsample) need a TERRAIN_ASSET_CACHE_VERSION bump instead.
uint64_t terrainWaterBakeParameterHash()
{
  const float params[] = {
      kPuddleBasinWetFraction,
      kPuddleFilmDepth,
      kPuddleFilmMaxDepth,
      kPuddleHollowRadiusMeters,
      kPuddleHollowThreshold,
      kPuddleFilmSlopeSoft,
      kPuddleFilmSlopeHard,
      kPuddleFilmOverhang,
      kPuddleFilmTaperPerTexel,
      kPuddleMaxDepth,
      kDampOffset,
      kDryOffset,
      kDampBlurMeters,
      kPuddleFilmWetStart,
      kPuddleFilmWetRange,
      kPuddleBasinEpsilon,
      kFillEps,
      float(kFillMaxSweeps),
      float(kFilmTaperSweeps),
  };

  uint64_t    h     = 1469598103934665603ull;  // FNV-1a
  const auto* bytes = reinterpret_cast<const unsigned char*>(params);
  for(size_t i = 0; i < sizeof(params); ++i)
  {
    h ^= bytes[i];
    h *= 1099511628211ull;
  }
  return h;
}

}  // namespace terraingen
