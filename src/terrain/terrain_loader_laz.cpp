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

// LAZ (compressed LAS) point cloud -> heightmap loader.
//
// Coordinate-system assumptions
//   - Input files are projected (e.g. UTM/EPSG:32618). LAS X grows east, Y grows
//     north, Z is vertical in meters. We do NOT consult any CRS metadata; the
//     caller is responsible for ensuring all tiles in a folder share one CRS.
//   - Output Terrain coordinates: terrain.samples is a regular grid laid out
//     in (X, Y) = (east, north) with origin at the combined-bbox min corner,
//     and TerrainSample::height is normalized to [0,1] over [combinedMinZ,
//     combinedMaxZ]. terrain.maxHeight stores that Z range in meters, so
//     height * maxHeight is the altitude above the lowest point of the cloud.
//   - targetSizeOverride / maxHeightOverride (the latter set from code only) crop the cloud to
//     [combinedMin, combinedMin + override] on each axis at true scale; points
//     outside the window are dropped (XY) or clamped to the top (Z).
//   - LAS classification codes (ASPRS 1.4) drive TerrainType through
//     getTerrainFromClassification(). Class 9 (water) is special-cased to
//     compute a single average water level used by all flood-fill / hole
//     filling steps.
//
// The pipeline is a fixed sequence of static phase helpers orchestrated by
// loadLazTerrain(); see its comment for the pass order.

#include <laszip/laszip_api.h>
#include <vector>
#include <algorithm>
#include <limits>
#include <cmath>
#include <cstring>
#include <thread>
#include <atomic>
#include <filesystem>
#include <system_error>
#include <glm/gtc/constants.hpp>

#include "terrain_loader.hpp"
#include "app_common.hpp"  // kTerrainTypeNames
#include "worker_threads.hpp"
#include "nvutils/file_operations.hpp"
#include "nvutils/logger.hpp"

namespace terraingen {

// Compact per-cell accumulator: only the lowest ground-classified Z and the
// highest non-ground Z are kept, which is all the downstream passes consume.
// Storing the points themselves would cost O(N) memory during ingest.
struct CellAccumulator
{
  float       groundHeight    = std::numeric_limits<float>::max();     // Lowest ground point
  float       nonGroundHeight = std::numeric_limits<float>::lowest();  // Highest non-ground point
  int8_t      priority        = -1;
  uint8_t     flags           = 0;  // bit 0: hasGround, bit 1: hasNonGround, bit 2: hasWater
  TerrainType terrainType     = eGroundWithoutVegetation;

  static constexpr uint8_t FLAG_HAS_GROUND     = 0x01;
  static constexpr uint8_t FLAG_HAS_NON_GROUND = 0x02;
  static constexpr uint8_t FLAG_HAS_WATER      = 0x04;

  bool hasGround() const { return (flags & FLAG_HAS_GROUND) != 0; }
  bool hasNonGround() const { return (flags & FLAG_HAS_NON_GROUND) != 0; }
  bool hasWater() const { return (flags & FLAG_HAS_WATER) != 0; }
};

// ASPRS LAS 1.4 point classification codes (table 17 of the specification).
// Only the codes the loader interprets are named individually; everything
// else falls through to the default case of getTerrainFromClassification().
// Also indexes the classNames table in snapshotPointGrid().
enum class LasClass : uint8_t
{
  eCreatedNeverClassified = 0,
  eUnclassified           = 1,
  eGround                 = 2,
  eLowVegetation          = 3,
  eMediumVegetation       = 4,
  eHighVegetation         = 5,
  eBuilding               = 6,
  eLowPoint               = 7,  // noise
  eModelKeyPoint          = 8,
  eWater                  = 9,
  eRail                   = 10,
  eRoadSurface            = 11,
  eReserved               = 12,
  eWireGuard              = 13,
  eWireConductor          = 14,
  eTransmissionTower      = 15,
  eWireStructureConnector = 16,
  eBridgeDeck             = 17,
  eHighNoise              = 18,
  eNamedCount
};

// ASPRS LAS classification -> (TerrainType, priority). The priority
// determines which class wins in a cell that received points of multiple
// classes: higher wins. Roads/rails win over buildings to keep them visible
// where they cross bridges; vegetation wins over plain ground; water has the
// lowest non-default priority because we already flood-fill water below and
// don't want a stray class-9 sample to overrule a confidently classified
// road/building cell.
static inline std::pair<TerrainType, int8_t> getTerrainFromClassification(uint8_t classification)
{
  switch(LasClass(classification))
  {
    case LasClass::eRail:
    case LasClass::eRoadSurface:
      return {eRoad, 5};
    case LasClass::eBuilding:
    case LasClass::eTransmissionTower:
    case LasClass::eBridgeDeck:
      return {eGroundWithoutVegetation, 4};
    case LasClass::eHighVegetation:
      return {eHighVegetation, 3};
    case LasClass::eMediumVegetation:
      return {eMediumVegetation, 3};
    case LasClass::eLowVegetation:
      return {eLowVegetation, 3};
    case LasClass::eGround:
    case LasClass::eModelKeyPoint:
      return {eGroundWithoutVegetation, 2};
    case LasClass::eWater:
      return {eWater, 1};
    default:
      return {eGroundWithoutVegetation, 1};
  }
}

// Classes that we trust to define the actual ground surface. Road surface is
// included so cells that only see road points still get a usable height
// instead of falling back to non-ground (canopy/buildings).
static inline bool isGroundClassification(uint8_t classification)
{
  const LasClass c = LasClass(classification);
  return c == LasClass::eGround || c == LasClass::eModelKeyPoint || c == LasClass::eRoadSurface;
}

// RAII wrapper around one laszip reader: create, open, fetch the header.
// valid() is false if any of the three steps failed; the destructor closes
// and destroys whatever was set up, so callers can just `continue`.
class LazReader
{
public:
  explicit LazReader(const std::string& filename)
  {
    if(laszip_create(&m_reader) != 0)
    {
      m_reader = nullptr;
      return;
    }

    // Only compressed .laz input is accepted; an uncompressed .las opens with
    // isCompressed == false and is skipped like an unreadable file.
    laszip_BOOL isCompressed = 0;
    if(laszip_open_reader(m_reader, filename.c_str(), &isCompressed) != 0 || !isCompressed)
      return;
    m_opened = true;

    if(laszip_get_header_pointer(m_reader, &m_header) != 0)
      m_header = nullptr;
  }

  ~LazReader()
  {
    if(m_opened)
      laszip_close_reader(m_reader);
    if(m_reader)
      laszip_destroy(m_reader);
  }

  LazReader(const LazReader&)            = delete;
  LazReader& operator=(const LazReader&) = delete;

  bool                 valid() const { return m_header != nullptr; }
  const laszip_header* header() const { return m_header; }

  // The reader-owned point record that readPoint() fills; nullptr on failure.
  laszip_point* pointPointer()
  {
    laszip_point* point = nullptr;
    if(laszip_get_point_pointer(m_reader, &point) != 0)
      return nullptr;
    return point;
  }

  bool readPoint() { return laszip_read_point(m_reader) == 0; }

private:
  laszip_POINTER m_reader = nullptr;
  laszip_header* m_header = nullptr;
  bool           m_opened = false;
};

// Cross-phase state for loadLazTerrain. Pure data: each ingestion / cleanup
// pass reads the prior phase's outputs and may mutate `isValidSample`.
struct LazContext
{
  // Per-tile metadata gathered from LAS headers in scanLazTilesAndPlanGrid().
  // We keep filename + bbox + point count so the parallel ingest can stream
  // each tile without re-reading the header.
  struct TileInfo
  {
    std::string filename;
    double      minX, minY, maxX, maxY;
    double      minZ, maxZ;
    uint32_t    pointCount;
  };

  // Filled by scanLazTilesAndPlanGrid().
  std::vector<TileInfo> tiles;
  // Tiles that could not be opened or streamed (scan and ingest); the terrain
  // then misses their points.
  uint32_t              unreadTiles    = 0;
  double                combinedMinX   = 0.0;  // World-space LAS bbox min corner.
  double                combinedMinY   = 0.0;
  double                combinedMinZ   = 0.0;
  double                combinedRangeX = 0.0;  // Extent covered by the grid (post-override).
  double                combinedRangeY = 0.0;
  double                combinedRangeZ = 0.0;
  uint32_t              gridSizeX      = 0;  // Terrain grid resolution.
  uint32_t              gridSizeY      = 0;
  uint32_t              totalCells     = 0;  // gridSizeX * gridSizeY.
  uint32_t              numThreads     = 1;  // Worker count for the per-row grid passes.
  // Horizontal size of one grid cell in meters (the larger of the two axes),
  // the run of every slope computed by the clean-up passes.
  float cellSize = 1.0f;

  // Filled by ingestAndSnapshotPoints().
  bool   hasWaterLevel     = false;  // Any class-9 points seen?
  double averageWaterLevel = 0.0;    // World-space; only valid when hasWaterLevel.
  // averageWaterLevel in normalized terrain height, the value every water-zone
  // cell and water-connected hole is snapped to. 0 when !hasWaterLevel.
  float normalizedWaterLevel = 0.0f;
  // 1 = real LiDAR-derived height in terrain.samples; 0 = hole. Mutated
  // through ingest -> water-fill -> hole-fill until every cell is 1.
  std::vector<uint8_t> isValidSample;
  // 1 if this cell received at least one class-9 (water) point during ingest.
  // Plain byte vector (snapshot of the atomic ingest grid) so the water flood
  // fill can run after the atomic grid has been freed.
  std::vector<uint8_t> hasWaterSampleSnapshot;

  // Filled by propagateAndFillWater(). True wherever the water flood-fill
  // reached, regardless of the cell's original classification.
  std::vector<bool> isWaterZone;
};

// Forward declarations of the phase helpers used by loadLazTerrain(). They
// are defined right after the orchestrator, in the same call order. Each
// helper records one logical phase of the LAZ -> Terrain pipeline; see
// the doc comment on loadLazTerrain() for the full ordering.
static bool scanLazTilesAndPlanGrid(const TerrainCreateInfo& info, const std::string& folderPath, LazContext& ctx, Terrain& terrain);
static void ingestAndSnapshotPoints(const TerrainCreateInfo& info, LazContext& ctx, Terrain& terrain);
static void propagateAndFillWater(LazContext& ctx, Terrain& terrain);
static void fillRemainingHoles(const TerrainCreateInfo& info, LazContext& ctx, Terrain& terrain);
static void cleanupHeightOutliers(const TerrainCreateInfo& info, LazContext& ctx, Terrain& terrain);
// Step 6 is split into six helpers; all but 6a are skipped together when
// TerrainCreateInfo::enableSpikeRemoval is off.
static void applyMedianAndBilateralFilters(LazContext& ctx, Terrain& terrain);
static void erodeThinPeaks(const TerrainCreateInfo& info, LazContext& ctx, Terrain& terrain);
static void clampSteepGradients(const TerrainCreateInfo& info, LazContext& ctx, Terrain& terrain);
static void softenCliffs(const TerrainCreateInfo& info, LazContext& ctx, Terrain& terrain);
static void suppressBroadPillars(const TerrainCreateInfo& info, LazContext& ctx, Terrain& terrain);
static void flattenSmallPlateaus(const TerrainCreateInfo& info, LazContext& ctx, Terrain& terrain);
static void enforceWaterAndBufferRules(const LazContext& ctx, Terrain& terrain);
static void logTerrainTypeDistribution(const LazContext& ctx, const Terrain& terrain);

// loadLazTerrain() converts a folder of LAZ tiles into a Terrain with a
// regular grid heightmap and per-cell TerrainType. The body is intentionally
// short: each step is a static helper defined below. Step ordering:
//   1. scanLazTilesAndPlanGrid    -- header scan, combined bbox, grid resolution,
//                                    Terrain initialization.
//   2. ingestAndSnapshotPoints    -- parallel point streaming + per-tile spike
//                                    rejection, atomic merge, snapshot to
//                                    Terrain layout, water-level computation,
//                                    classification distribution log.
//   3. propagateAndFillWater      -- flood-fill water zones from class-9 seeds
//                                    and fill any hole that touches water.
//   4. fillRemainingHoles         -- radius-based median, iterative growth,
//                                    nearest-neighbor fallback.
//   5. cleanupHeightOutliers      -- median/MAD outlier clamp, slope-based
//                                    rock reclassification of every
//                                    non-water, non-road cell.
//   6. (a) applyMedianAndBilateralFilters -- 5x5 median + edge-preserving
//          bilateral; smooths small noise without blurring real cliffs.
//      (b) erodeThinPeaks                 -- iteratively removes isolated
//          spikes that survived the filters above.
//      (c) clampSteepGradients            -- enforces a max slope of tan(60deg)
//          between a cell and its 8 neighbors.
//      (d) softenCliffs                   -- subtle blend on extreme slopes.
//      (e) suppressBroadPillars           -- median + MAD over a 7x7 window
//          to flatten "monolith" cells wider than 3 cells.
//      (f) flattenSmallPlateaus           -- snaps tiny flat islands to their
//          surrounding median.
//   7. enforceWaterAndBufferRules -- snap eWater cells to the average water
//                                    level, turn every cell at or below it
//                                    into water, add a one-cell
//                                    rock<->vegetation buffer.
//   8. logTerrainTypeDistribution -- final summary log only.
bool loadLazTerrain(const TerrainCreateInfo& info, const std::string& folderPath, Terrain& terrain, uint32_t& unreadTiles)
{
  // Cross-phase scratch state. Each phase reads/mutates this in turn.
  LazContext ctx;
  unreadTiles = 0;

  if(!scanLazTilesAndPlanGrid(info, folderPath, ctx, terrain))
    return false;

  ingestAndSnapshotPoints(info, ctx, terrain);
  unreadTiles = ctx.unreadTiles;

  // The hole fill grows from valid cells; with none (no ground-classified or
  // water points inside the grid) it has nothing to grow from, so fail and let
  // the caller fall back.
  if(!ctx.hasWaterLevel
     && std::find(ctx.isValidSample.begin(), ctx.isValidSample.end(), uint8_t(1)) == ctx.isValidSample.end())
  {
    LOGE("LAZ tiles hold no ground-classified (class 2, 8 or 11) points inside the terrain grid\n");
    return false;
  }

  propagateAndFillWater(ctx, terrain);

  fillRemainingHoles(info, ctx, terrain);

  cleanupHeightOutliers(info, ctx, terrain);

  applyMedianAndBilateralFilters(ctx, terrain);

  erodeThinPeaks(info, ctx, terrain);

  clampSteepGradients(info, ctx, terrain);

  softenCliffs(info, ctx, terrain);

  suppressBroadPillars(info, ctx, terrain);

  flattenSmallPlateaus(info, ctx, terrain);

  enforceWaterAndBufferRules(ctx, terrain);

  logTerrainTypeDistribution(ctx, terrain);

  return true;
}

// ---- loadLazTerrain phase helpers, in call order -----------------------------

// Step 1: enumerate the LAZ folder, read every tile's header, and choose the
// final terrain grid resolution. We do NOT stream points yet -- this is a
// quick header-only pass to get a tile inventory + the world bounding box.
// Returns false (with a logged error) if the folder is missing or contains no
// usable LAZ tiles. On success ctx.tiles, ctx.combined* and ctx.gridSize* are
// populated and terrain.samples is initialized.
static bool scanLazTilesAndPlanGrid(const TerrainCreateInfo& info, const std::string& folderPath, LazContext& ctx, Terrain& terrain)
{
  std::vector<std::string> filenames;

  // error_code overloads: a missing, unreadable or non-folder path is a loader
  // failure (flat-terrain fallback), not an exception.
  // folderPath is a native narrow path: app_config resolves config paths with
  // path::string(), and --terrain arrives through argv.
  const std::filesystem::path folder(folderPath);
  std::error_code             fsError;
  if(!std::filesystem::is_directory(folder, fsError))
  {
    LOGE("LAZ folder does not exist or is not a folder: %s\n", folderPath.c_str());
    return false;
  }

  for(std::filesystem::directory_iterator it(folder, fsError), end; !fsError && it != end; it.increment(fsError))
  {
    const std::filesystem::directory_entry& entry = *it;
    std::error_code                         entryError;
    if(!entry.is_regular_file(entryError) || scene::toLowerCopy(nvutils::utf8FromPath(entry.path().extension())) != ".laz")
      continue;
    // LASzip opens files with the ANSI fopen, so tiles keep their native narrow
    // name; path::string() throws for a name outside the ANSI code page.
    try
    {
      filenames.push_back(entry.path().string());
    }
    catch(const std::system_error&)
    {
      LOGW("Skipping LAZ tile with a name outside the ANSI code page: %s\n", nvutils::utf8FromPath(entry.path()).c_str());
      ctx.unreadTiles++;
    }
  }
  // A listing cut short would build, and cache, a terrain missing tiles.
  if(fsError)
  {
    LOGE("Failed to list LAZ folder %s: %s\n", folderPath.c_str(), fsError.message().c_str());
    return false;
  }

  if(filenames.empty())
  {
    LOGE("No LAZ files found in folder: %s\n", folderPath.c_str());
    return false;
  }

  LOGI("Found %zu LAZ files in folder: %s\n", filenames.size(), folderPath.c_str());

  double combinedMinX = std::numeric_limits<double>::max();
  double combinedMinY = std::numeric_limits<double>::max();
  double combinedMaxX = std::numeric_limits<double>::lowest();
  double combinedMaxY = std::numeric_limits<double>::lowest();
  double combinedMinZ = std::numeric_limits<double>::max();
  double combinedMaxZ = std::numeric_limits<double>::lowest();

  // Header-only pass. We only need bbox + point count per tile; the expensive
  // point streaming happens later in worker threads.
  for(const std::string& filename : filenames)
  {
    LazReader reader(filename);
    if(!reader.valid())
    {
      LOGW("Skipping unreadable or uncompressed LAZ tile '%s'\n", filename.c_str());
      ctx.unreadTiles++;
      continue;
    }
    const laszip_header* header = reader.header();

    // Inverted or non-finite bounds would wrap the per-tile grid extent in the ingest.
    const bool boundsValid = std::isfinite(header->min_x) && std::isfinite(header->max_x) && std::isfinite(header->min_y)
                             && std::isfinite(header->max_y) && std::isfinite(header->min_z)
                             && std::isfinite(header->max_z) && header->min_x <= header->max_x
                             && header->min_y <= header->max_y && header->min_z <= header->max_z;
    const bool scaleValid = std::isfinite(header->x_scale_factor) && std::isfinite(header->y_scale_factor)
                            && std::isfinite(header->z_scale_factor) && std::isfinite(header->x_offset)
                            && std::isfinite(header->y_offset) && std::isfinite(header->z_offset);
    if(!boundsValid || !scaleValid)
    {
      LOGW("Skipping LAZ tile '%s' with invalid header bounds or scale\n", filename.c_str());
      ctx.unreadTiles++;
      continue;
    }

    LazContext::TileInfo tile;
    tile.filename = filename;
    tile.minX     = header->min_x;
    tile.minY     = header->min_y;
    tile.maxX     = header->max_x;
    tile.maxY     = header->max_y;
    tile.minZ     = header->min_z;
    tile.maxZ     = header->max_z;
    // LAS 1.4 point formats 6-10 leave the legacy 32-bit count at 0 and store
    // the real count in the 64-bit extended field (e.g. USGS 3DEP PDRF 6/7/8).
    const uint64_t pointRecords = header->number_of_point_records != 0 ? header->number_of_point_records :
                                                                         header->extended_number_of_point_records;
    if(pointRecords > std::numeric_limits<uint32_t>::max())
    {
      LOGW("LAZ tile '%s' holds %llu points; only the first %u are read\n", filename.c_str(),
           static_cast<unsigned long long>(pointRecords), std::numeric_limits<uint32_t>::max());
    }
    tile.pointCount = static_cast<uint32_t>(std::min<uint64_t>(pointRecords, std::numeric_limits<uint32_t>::max()));

    ctx.tiles.push_back(tile);

    combinedMinX = std::min(combinedMinX, tile.minX);
    combinedMinY = std::min(combinedMinY, tile.minY);
    combinedMaxX = std::max(combinedMaxX, tile.maxX);
    combinedMaxY = std::max(combinedMaxY, tile.maxY);
    combinedMinZ = std::min(combinedMinZ, tile.minZ);
    combinedMaxZ = std::max(combinedMaxZ, tile.maxZ);
  }

  if(ctx.tiles.empty())
  {
    LOGE("No valid LAZ tiles found\n");
    return false;
  }

  double combinedRangeX = combinedMaxX - combinedMinX;
  double combinedRangeY = combinedMaxY - combinedMinY;
  double combinedRangeZ = combinedMaxZ - combinedMinZ;
  LOGI("Combined terrain: %.1f x %.1f units, height %.1f to %.1f m\n", combinedRangeX, combinedRangeY, combinedMinZ, combinedMaxZ);

  // User overrides (used when the source LAZ tiles describe a small area but
  // the renderer wants a larger / shorter terrain).
  if(info.targetSizeOverride.x > 0.f && info.targetSizeOverride.y > 0.f)
  {
    combinedRangeX = info.targetSizeOverride.x;
    combinedRangeY = info.targetSizeOverride.y;
    LOGI("Using target size override: %.1f x %.1f units\n", combinedRangeX, combinedRangeY);
  }
  if(info.maxHeightOverride > 0.f)
  {
    combinedRangeZ = info.maxHeightOverride;
    LOGI("Using max height override: %.1f meters\n", info.maxHeightOverride);
  }

  if(!(combinedRangeX > 0.0) || !(combinedRangeY > 0.0) || !std::isfinite(combinedRangeX) || !std::isfinite(combinedRangeY))
  {
    LOGE("LAZ tiles cover a degenerate area (%g x %g units)\n", combinedRangeX, combinedRangeY);
    return false;
  }
  // A perfectly flat cloud is legitimate; give it a 1 m range so the
  // normalization stays finite instead of dividing by zero.
  if(!(combinedRangeZ > 0.0) || !std::isfinite(combinedRangeZ))
  {
    LOGW("LAZ tiles have no vertical extent; using a 1 m height range\n");
    combinedRangeZ = 1.0;
  }

  // Same TILE_SIZE alignment as the flat path (see tileAlignedResolution).
  if(!terrainResolutionFits(glm::vec2(combinedRangeX, combinedRangeY), info.targetSampleDensity))
  {
    LOGE("LAZ tiles cover %g x %g units, which at %g samples/unit exceeds %g samples per axis\n", combinedRangeX,
         combinedRangeY, info.targetSampleDensity, kMaxTerrainSamplesPerAxis);
    return false;
  }
  const glm::uvec2 resolution = tileAlignedResolution(glm::vec2(combinedRangeX, combinedRangeY), info.targetSampleDensity);
  // Cell indices and every per-cell buffer below are 32-bit.
  if(uint64_t(resolution.x) * resolution.y > UINT32_MAX)
  {
    LOGE("LAZ terrain grid %ux%u exceeds 2^32 cells; lower the sample density\n", resolution.x, resolution.y);
    return false;
  }

  LOGI("Initializing %ux%u terrain grid...\n", resolution.x, resolution.y);
  terrain.samples.init(resolution.x, resolution.y);
  terrain.size = glm::vec2(combinedRangeX, combinedRangeY);
  // Every consumer reconstructs meters as height * maxHeight and the heights
  // are normalized over the Z range, so the range is the scale. Storing the
  // absolute max Z instead would stretch the relief by maxZ / rangeZ for any
  // survey that does not start at sea level.
  terrain.maxHeight = float(combinedRangeZ);

  ctx.combinedMinX   = combinedMinX;
  ctx.combinedMinY   = combinedMinY;
  ctx.combinedMinZ   = combinedMinZ;
  ctx.combinedRangeX = combinedRangeX;
  ctx.combinedRangeY = combinedRangeY;
  ctx.combinedRangeZ = combinedRangeZ;
  ctx.gridSizeX      = resolution.x;
  ctx.gridSizeY      = resolution.y;
  ctx.totalCells     = resolution.x * resolution.y;
  ctx.numThreads     = std::max<uint32_t>(1, std::thread::hardware_concurrency());
  ctx.cellSize =
      std::max(static_cast<float>(ctx.combinedRangeX) / ctx.gridSizeX, static_cast<float>(ctx.combinedRangeY) / ctx.gridSizeY);

  return true;
}

// Step 2 helpers: parallel point streaming. Each worker reads one tile at a
// time, accumulates its points into a per-tile local grid (so workers never
// thrash shared cache lines), runs a per-tile spike-rejection pass, then
// atomically merges the surviving cells into the shared ingest grid. After
// every worker has joined, the grid is snapshotted into terrain.samples and
// the water-level / classification stats are recorded on ctx. All atomics
// here use std::memory_order_relaxed: the merge only needs eventual
// visibility, and worker.join() is the barrier before any later phase reads
// the grid back.

// Shared per-cell ingest scratch state. Ground heights are stored as their
// fp32 bit pattern in atomic<uint32_t> so we can do CAS-min on them
// (std::atomic<float> has no portable comparison primitive). Priority and
// terrain type share one atomic (packCellPriorityType) so a seam cell's type
// always belongs to its winning priority. The ingest statistics that
// snapshotPointGrid() reports live here too, so the two phases share one
// object instead of a parameter list.
// Priority in the high byte (offset so -1 packs as 0), terrain type in the low
// byte: comparing packed values compares priorities first.
static inline uint16_t packCellPriorityType(int8_t priority, TerrainType terrainType)
{
  return uint16_t((uint16_t(priority + 1) << 8) | uint16_t(uint8_t(terrainType)));
}

struct IngestGrid
{
  std::vector<std::atomic<uint32_t>> cellGroundHeightBits;
  std::vector<std::atomic<uint8_t>>  cellFlags;
  std::vector<std::atomic<uint16_t>> cellPriorityType;
  std::vector<std::atomic<uint8_t>>  cellHasValidHeight;
  std::vector<std::atomic<uint8_t>>  hasWaterSample;

  // Ingest statistics, merged from the workers' thread-local counters.
  std::array<std::atomic<uint32_t>, 256> classificationCounts;  // Per-class point counts, indexed by LAS class code.
  std::atomic<double>                    waterHeightSum{0.0};   // Sum of the class-9 point heights (world space).
  std::atomic<uint32_t>                  waterPointCount{0};
  std::atomic<uint64_t>                  totalPointsProcessed{0};

  explicit IngestGrid(uint32_t totalCells)
      : cellGroundHeightBits(totalCells)
      , cellFlags(totalCells)
      , cellPriorityType(totalCells)
      , cellHasValidHeight(totalCells)
      , hasWaterSample(totalCells)
  {
    // 0x7F7FFFFF is FLT_MAX; seeding ground heights with FLT_MAX lets the
    // first CAS-min from any worker always win without a special-case path.
    // (Using +inf would also work but FLT_MAX keeps ordering trivial.)
    const uint32_t maxFloatBits = 0x7F7FFFFF;
    for(uint32_t i = 0; i < totalCells; ++i)
    {
      cellGroundHeightBits[i].store(maxFloatBits, std::memory_order_relaxed);
      cellFlags[i].store(0, std::memory_order_relaxed);
      cellPriorityType[i].store(packCellPriorityType(-1, eGroundWithoutVegetation), std::memory_order_relaxed);
      cellHasValidHeight[i].store(0, std::memory_order_relaxed);
    }
    for(std::atomic<uint32_t>& count : classificationCounts)
      count.store(0, std::memory_order_relaxed);
  }
};

// Per-tile second pass: reject spikes against the LOCAL accumulator (so
// seam effects from neighboring tiles do not bias rejection), then
// atomically merge the surviving cells into the shared IngestGrid.
static void mergeTileAccumulators(const std::vector<CellAccumulator>& localCells,
                                  uint32_t                            tileGridMinX,
                                  uint32_t                            tileGridMinY,
                                  uint32_t                            tileGridWidth,
                                  uint32_t                            tileGridHeight,
                                  uint32_t                            gridSizeX,
                                  double                              combinedMinZ,
                                  double                              invRangeZ,
                                  const TerrainCreateInfo&            info,
                                  IngestGrid&                         grid)
{
  // Scratch for the per-cell spike test, reused across cells.
  std::vector<float> neighborHeights;
  neighborHeights.reserve(49);

  for(uint32_t localY = 0; localY < tileGridHeight; ++localY)
  {
    for(uint32_t localX = 0; localX < tileGridWidth; ++localX)
    {
      uint32_t               localIdx = localX + localY * tileGridWidth;
      const CellAccumulator& cell     = localCells[localIdx];

      if(cell.priority < 0)
        continue;

      uint32_t gridX = localX + tileGridMinX;
      uint32_t gridY = localY + tileGridMinY;

      bool validGroundPoint = true;

      // Sanity check: a ground sample sitting more than 10 m above a
      // non-ground sample in the same cell is almost always
      // mis-classified (e.g. canopy point flagged as ground). Reject
      // it; the gap fill / median filter steps below will recover.
      if(cell.hasGround() && cell.hasNonGround())
      {
        if(cell.groundHeight > cell.nonGroundHeight + 10.0f)
          validGroundPoint = false;
      }

      // Spike detection within local tile
      if(cell.hasGround() && validGroundPoint && info.enableSpikeRemoval)
      {
        neighborHeights.clear();

        for(int32_t dy = -info.spikeNeighborhoodRadius; dy <= info.spikeNeighborhoodRadius; ++dy)
        {
          for(int32_t dx = -info.spikeNeighborhoodRadius; dx <= info.spikeNeighborhoodRadius; ++dx)
          {
            if(dx == 0 && dy == 0)
              continue;

            int32_t nx = static_cast<int32_t>(localX) + dx;
            int32_t ny = static_cast<int32_t>(localY) + dy;

            if(nx >= 0 && nx < static_cast<int32_t>(tileGridWidth) && ny >= 0 && ny < static_cast<int32_t>(tileGridHeight))
            {
              const CellAccumulator& neighbor = localCells[nx + ny * tileGridWidth];
              if(neighbor.hasGround())
                neighborHeights.push_back(neighbor.groundHeight);
            }
          }
        }

        if(neighborHeights.size() >= static_cast<size_t>(info.spikeMinNeighbors))
        {
          std::nth_element(neighborHeights.begin(), neighborHeights.begin() + neighborHeights.size() / 4,
                           neighborHeights.end());
          float percentile25 = neighborHeights[neighborHeights.size() / 4];

          float mean = 0.0f;
          for(float h : neighborHeights)
            mean += h;
          mean /= neighborHeights.size();

          int32_t closeNeighbors = 0;
          for(float h : neighborHeights)
            if(std::abs(cell.groundHeight - h) <= 1.0f)
              closeNeighbors++;

          if((cell.groundHeight - percentile25 > info.spikeHeightThreshold)
             || (cell.groundHeight - mean > info.spikeHeightThreshold * 0.75f) || (closeNeighbors < 2))
          {
            validGroundPoint = false;
          }
        }
        else if(!neighborHeights.empty())
        {
          float maxNeighbor = *std::max_element(neighborHeights.begin(), neighborHeights.end());
          if(cell.groundHeight - maxNeighbor > info.spikeHeightThreshold * 0.5f)
            validGroundPoint = false;
        }
      }

      // Write to shared grid using atomic operations
      uint32_t globalIdx = gridX + gridY * gridSizeX;

      // CAS-min on the bit pattern of a non-negative finite float works
      // because IEEE-754 positive floats compare like their bit pattern, hence
      // the clamp to [0,1] before the comparison. A non-finite height only
      // skips the height write: the cell's flags, class and water mark below
      // are still valid.
      const float normalizedHeight =
          std::min(1.0f, std::max(0.0f, static_cast<float>((cell.groundHeight - combinedMinZ) * invRangeZ)));
      if(cell.hasGround() && validGroundPoint && std::isfinite(normalizedHeight))
      {
        uint32_t heightBits;
        std::memcpy(&heightBits, &normalizedHeight, sizeof(float));

        uint32_t expected = grid.cellGroundHeightBits[globalIdx].load(std::memory_order_relaxed);
        while(heightBits < expected)
        {
          if(grid.cellGroundHeightBits[globalIdx].compare_exchange_weak(expected, heightBits, std::memory_order_relaxed,
                                                                        std::memory_order_relaxed))
          {
            // Mark this cell as having valid height data
            grid.cellHasValidHeight[globalIdx].store(1, std::memory_order_relaxed);
            break;
          }
        }
      }

      // Update flags
      grid.cellFlags[globalIdx].fetch_or(cell.flags, std::memory_order_relaxed);

      // Keep the higher priority. Equal priorities resolve to the larger type
      // value, so a seam cell does not depend on which tile merges first.
      const uint16_t packed  = packCellPriorityType(cell.priority, cell.terrainType);
      uint16_t       current = grid.cellPriorityType[globalIdx].load(std::memory_order_relaxed);
      while(packed > current)
      {
        if(grid.cellPriorityType[globalIdx].compare_exchange_weak(current, packed, std::memory_order_relaxed, std::memory_order_relaxed))
          break;
      }

      if(cell.hasWater())
        grid.hasWaterSample[globalIdx].store(1, std::memory_order_relaxed);
    }
  }
}

// Worker dispatch: spawn ctx.numThreads workers, hand them tiles from a
// shared atomic counter, and join. Each worker streams its tile's points
// into a per-tile local accumulator (cheap, no contention), then calls
// mergeTileAccumulators() to push surviving cells into the shared
// IngestGrid via atomics. Thread-local classification + water counters
// are merged into the shared atomics on grid on join.
// Returns the number of tiles that could not be opened or were cut short.
static uint32_t ingestTilesParallel(const TerrainCreateInfo& info, const LazContext& ctx, IngestGrid& grid)
{
  const auto& tiles = ctx.tiles;
  // Work is handed out per tile, so more workers than tiles would only idle.
  const uint32_t numThreads     = std::min<uint32_t>(ctx.numThreads, static_cast<uint32_t>(tiles.size()));
  const double   combinedMinX   = ctx.combinedMinX;
  const double   combinedMinY   = ctx.combinedMinY;
  const double   combinedMinZ   = ctx.combinedMinZ;
  const double   combinedRangeX = ctx.combinedRangeX;
  const double   combinedRangeY = ctx.combinedRangeY;
  const double   combinedRangeZ = ctx.combinedRangeZ;
  const uint32_t gridSizeX      = ctx.gridSizeX;
  const uint32_t gridSizeY      = ctx.gridSizeY;

  uint64_t totalExpectedPoints = 0;
  for(const auto& tile : tiles)
    totalExpectedPoints += tile.pointCount;

  LOGI("Processing tiles using %u threads...", numThreads);

  // Pre-calculate conversion constants
  const double   invRangeX = 1.0 / combinedRangeX;
  const double   invRangeY = 1.0 / combinedRangeY;
  const double   invRangeZ = 1.0 / combinedRangeZ;
  const uint32_t maxGridX  = gridSizeX - 1;
  const uint32_t maxGridY  = gridSizeY - 1;

  std::atomic<uint32_t>    tileIndex(0);
  std::atomic<uint32_t>    unreadTiles(0);
  std::vector<std::thread> workers;

  // Per-ingest progress gate, shared across THIS call's workers (captured by
  // [&] below). Must not be function-local static, or later loadLazTerrain
  // calls would inherit a high value and suppress their progress logs (and it
  // would race across concurrent loads).
  std::atomic<uint32_t> lastReportedPercent(0);

  scene::WorkerExceptions errors;
  auto                    ingestWorker = [&]() {
    // Thread-local classification counts
    uint32_t localClassCounts[256] = {};
    double   localWaterHeightSum   = 0.0;
    uint32_t localWaterCount       = 0;

    while(!errors.failed())
    {
      uint32_t currentTileIdx = tileIndex.fetch_add(1);
      if(currentTileIdx >= tiles.size())
        break;

      const auto& tile = tiles[currentTileIdx];

      LazReader reader(tile.filename);
      if(!reader.valid())
      {
        LOGW("Skipping unreadable LAZ tile '%s'\n", tile.filename.c_str());
        unreadTiles.fetch_add(1, std::memory_order_relaxed);
        continue;
      }
      const laszip_header* header = reader.header();

      // Calculate tile's grid bounds for local accumulator allocation. Clamp
      // the min index to maxGrid too (not just >= 0): a targetSizeOverride
      // smaller than the LAZ extent shrinks combinedRange while combinedMin
      // stays at the LAZ min, so a tile past the override window would
      // otherwise give tileGridMin > tileGridMax and underflow tileGridWidth
      // to ~4e9 (multi-GB localCells alloc / bad_alloc).
      uint32_t tileGridMinX =
          static_cast<uint32_t>(std::min(double(maxGridX), std::max(0.0, (tile.minX - combinedMinX) * invRangeX * maxGridX)));
      uint32_t tileGridMaxX =
          static_cast<uint32_t>(std::min(double(maxGridX), (tile.maxX - combinedMinX) * invRangeX * maxGridX + 1));
      uint32_t tileGridMinY =
          static_cast<uint32_t>(std::min(double(maxGridY), std::max(0.0, (tile.minY - combinedMinY) * invRangeY * maxGridY)));
      uint32_t tileGridMaxY =
          static_cast<uint32_t>(std::min(double(maxGridY), (tile.maxY - combinedMinY) * invRangeY * maxGridY + 1));

      uint32_t tileGridWidth  = tileGridMaxX - tileGridMinX + 1;
      uint32_t tileGridHeight = tileGridMaxY - tileGridMinY + 1;

      // Per-tile local accumulator: covers only this tile's slice of the
      // global grid. Without this we would touch the full grid from every
      // worker and invalidate cache lines across threads.
      std::vector<CellAccumulator> localCells(size_t(tileGridWidth) * size_t(tileGridHeight));

      const double xScale  = header->x_scale_factor;
      const double yScale  = header->y_scale_factor;
      const double zScale  = header->z_scale_factor;
      const double xOffset = header->x_offset;
      const double yOffset = header->y_offset;
      const double zOffset = header->z_offset;

      laszip_point* point = reader.pointPointer();
      if(point == nullptr)
      {
        unreadTiles.fetch_add(1, std::memory_order_relaxed);
        continue;
      }

      // First pass over the tile's points: accumulate into the per-tile
      // local grid only. We touch shared atomic state once per cell in the
      // second pass, not once per point.
      for(uint32_t i = 0; i < tile.pointCount; ++i)
      {
        if(!reader.readPoint())
        {
          LOGW("LAZ tile '%s' ended after %u of %u points\n", tile.filename.c_str(), i, tile.pointCount);
          unreadTiles.fetch_add(1, std::memory_order_relaxed);
          break;
        }

        double  worldX         = point->X * xScale + xOffset;
        double  worldY         = point->Y * yScale + yOffset;
        double  worldZ         = point->Z * zScale + zOffset;
        uint8_t classification = point->classification;

        localClassCounts[classification]++;

        // Convert to grid coordinates
        double normalizedX = (worldX - combinedMinX) * invRangeX;
        double normalizedY = (worldY - combinedMinY) * invRangeY;

        if(normalizedX < 0.0 || normalizedX > 1.0 || normalizedY < 0.0 || normalizedY > 1.0)
          continue;

        uint32_t gridX = static_cast<uint32_t>(normalizedX * maxGridX + 0.5);
        uint32_t gridY = static_cast<uint32_t>(normalizedY * maxGridY + 0.5);

        gridX = std::min(gridX, maxGridX);
        gridY = std::min(gridY, maxGridY);

        // Check if within tile's local grid bounds
        if(gridX < tileGridMinX || gridX > tileGridMaxX || gridY < tileGridMinY || gridY > tileGridMaxY)
          continue;

        // Local cell index
        uint32_t localX   = gridX - tileGridMinX;
        uint32_t localY   = gridY - tileGridMinY;
        uint32_t localIdx = localX + localY * tileGridWidth;

        CellAccumulator& cell = localCells[localIdx];

        float height                 = static_cast<float>(worldZ);
        auto [terrainType, priority] = getTerrainFromClassification(classification);

        // Update terrain type if higher priority
        if(priority > cell.priority)
        {
          cell.priority    = priority;
          cell.terrainType = terrainType;
        }

        // Track ground points
        if(isGroundClassification(classification))
        {
          cell.flags |= CellAccumulator::FLAG_HAS_GROUND;
          if(height < cell.groundHeight)
            cell.groundHeight = height;
        }
        else
        {
          cell.flags |= CellAccumulator::FLAG_HAS_NON_GROUND;
          if(height > cell.nonGroundHeight)
            cell.nonGroundHeight = height;
        }

        // Track water. The height sum / count are accumulated thread-locally
        // and merged after the tile loop; per cell only FLAG_HAS_WATER is kept.
        if(LasClass(classification) == LasClass::eWater)
        {
          cell.flags |= CellAccumulator::FLAG_HAS_WATER;
          localWaterHeightSum += worldZ;
          localWaterCount++;
        }
      }

      // Second pass: per-tile-local spike detection (avoids the seam bias
      // a global pass would have), then atomically merge surviving cells
      // into the shared grid.
      mergeTileAccumulators(localCells, tileGridMinX, tileGridMinY, tileGridWidth, tileGridHeight, gridSizeX,
                            combinedMinZ, invRangeZ, info, grid);

      grid.totalPointsProcessed.fetch_add(tile.pointCount, std::memory_order_relaxed);

      // Progress reporting
      uint64_t processed = grid.totalPointsProcessed.load(std::memory_order_relaxed);
      uint32_t percentage = (totalExpectedPoints > 0ull) ? static_cast<uint32_t>((processed * 100) / totalExpectedPoints) : 0u;
      uint32_t lastPercent = lastReportedPercent.load();
      if(percentage >= lastPercent + 10)
      {
        if(lastReportedPercent.compare_exchange_weak(lastPercent, percentage))
          LOGI("%u%%...", percentage);
      }
    }

    // Merge thread-local counts
    for(int32_t i = 0; i < 256; ++i)
      if(localClassCounts[i] > 0)
        grid.classificationCounts[i].fetch_add(localClassCounts[i], std::memory_order_relaxed);

    // Merge water stats
    if(localWaterCount > 0)
    {
      // Atomic double add via loop
      double expected = grid.waterHeightSum.load(std::memory_order_relaxed);
      while(!grid.waterHeightSum.compare_exchange_weak(expected, expected + localWaterHeightSum,
                                                       std::memory_order_relaxed, std::memory_order_relaxed))
      {
      }
      grid.waterPointCount.fetch_add(localWaterCount, std::memory_order_relaxed);
    }
  };

  {
    scene::JoinThreadsOnExit joinGuard(workers);
    for(uint32_t t = 0; t < numThreads; ++t)
      workers.emplace_back([&]() { errors.run(ingestWorker); });
  }
  errors.rethrowFirst();

  LOGI("100%%\n");
  return unreadTiles.load();
}

// Snapshot the atomic ingest grid into the regular Terrain layout, log the
// classification distribution, and hand the post-ingest results (water level,
// validity mask, water-sample mask) to LazContext for the later phases.
static void snapshotPointGrid(const IngestGrid& grid, LazContext& ctx, Terrain& terrain)
{
  const uint32_t totalCells = ctx.totalCells;

  std::vector<uint8_t> isValidSample(totalCells);
  for(uint32_t i = 0; i < totalCells; ++i)
  {
    TerrainSample& sample     = terrain.samples.data()[i];
    uint32_t       heightBits = grid.cellGroundHeightBits[i].load(std::memory_order_relaxed);

    if(grid.cellHasValidHeight[i].load(std::memory_order_relaxed))
    {
      std::memcpy(&sample.height, &heightBits, sizeof(float));
      if(!std::isfinite(sample.height) || sample.height < 0.0f || sample.height > 1.0f)
      {
        sample.height    = 0.0f;
        isValidSample[i] = 0;
      }
      else
      {
        isValidSample[i] = 1;
      }
    }
    else
    {
      sample.height    = 0.0f;
      isValidSample[i] = 0;
    }

    sample.terrainType = static_cast<TerrainType>(grid.cellPriorityType[i].load(std::memory_order_relaxed) & 0xFFu);
  }

  double   averageWaterLevel = 0.0;
  bool     hasWaterLevel     = false;
  uint32_t waterCount        = grid.waterPointCount.load();
  if(waterCount > 0)
  {
    averageWaterLevel = grid.waterHeightSum.load() / waterCount;
    hasWaterLevel     = true;
    LOGI("Found %u water points, average level: %.1f meters\n", waterCount, averageWaterLevel);
  }

  // Print classification distribution
  LOGI("Classification distribution:\n");
  uint64_t    actualPoints = grid.totalPointsProcessed.load();
  const char* classNames[] = {"Created, never classified",
                              "Unclassified",
                              "Ground",
                              "Low Vegetation",
                              "Medium Vegetation",
                              "High Vegetation",
                              "Building",
                              "Low Point (noise)",
                              "Model Key-point",
                              "Water",
                              "Rail",
                              "Road Surface",
                              "Reserved",
                              "Wire - Guard",
                              "Wire - Conductor",
                              "Transmission Tower",
                              "Wire-Structure Connector",
                              "Bridge Deck",
                              "High Noise"};
  static_assert(sizeof(classNames) / sizeof(classNames[0]) == size_t(LasClass::eNamedCount),
                "classNames must name every LasClass enumerator, in code order");

  const int32_t classNameCount = int32_t(sizeof(classNames) / sizeof(classNames[0]));
  for(int32_t code = 0; code < 256; ++code)
  {
    uint32_t count = grid.classificationCounts[code].load();
    if(count > 0)
    {
      double      percentage = (double)count / actualPoints * 100.0;
      const char* name       = (code < classNameCount) ? classNames[code] : "Unknown";
      LOGI("  Class %d (%s): %u points (%.1f%%)\n", code, name, count, percentage);
    }
  }

  // Hand off post-ingest results into LazContext so phase 3 onwards see only
  // the lock-free post-ingest state. The combined bbox / grid dimensions
  // were already filled in by scanLazTilesAndPlanGrid().
  ctx.hasWaterLevel     = hasWaterLevel;
  ctx.averageWaterLevel = averageWaterLevel;
  ctx.normalizedWaterLevel = hasWaterLevel ? static_cast<float>((averageWaterLevel - ctx.combinedMinZ) / ctx.combinedRangeZ) : 0.0f;
  ctx.isValidSample = std::move(isValidSample);
  ctx.hasWaterSampleSnapshot.resize(totalCells);
  for(uint32_t i = 0; i < totalCells; ++i)
    ctx.hasWaterSampleSnapshot[i] = grid.hasWaterSample[i].load(std::memory_order_relaxed);
}

// Step 2 orchestrator: thin wrapper that owns the cross-step atomic
// state, dispatches the parallel ingest, and snapshots the result back
// into terrain.samples / ctx.
static void ingestAndSnapshotPoints(const TerrainCreateInfo& info, LazContext& ctx, Terrain& terrain)
{
  IngestGrid grid(ctx.totalCells);
  ctx.unreadTiles += ingestTilesParallel(info, ctx, grid);
  snapshotPointGrid(grid, ctx, terrain);
}

// Step 3: identify water bodies and fill their holes. Three sub-passes:
//   * Flood-fill from any cell that received a class-9 (water) point. The
//     expansion follows existing eWater cells too, so a single class-9 point
//     in a lake propagates the water tag across the whole connected region.
//   * Snap every cell in the flood-fill result to the average water level and
//     mark it valid.
//   * For any remaining hole that borders water, also snap it to water level
//     (avoids jagged shorelines from missing LiDAR returns).
// Reads ctx.hasWaterSampleSnapshot, writes ctx.isWaterZone and ctx.isValidSample.
static void propagateAndFillWater(LazContext& ctx, Terrain& terrain)
{
  const uint32_t gridSizeX              = ctx.gridSizeX;
  const uint32_t gridSizeY              = ctx.gridSizeY;
  const uint32_t totalCells             = ctx.totalCells;
  const bool     hasWaterLevel          = ctx.hasWaterLevel;
  const float    normalizedWaterLevel   = ctx.normalizedWaterLevel;
  const auto&    hasWaterSampleSnapshot = ctx.hasWaterSampleSnapshot;
  auto&          isValidSample          = ctx.isValidSample;

  // -- (a) Water-zone flood fill ----------------------------------------
  LOGI("Identifying water zones...\n");
  ctx.isWaterZone.assign(totalCells, false);

  if(hasWaterLevel)
  {
    std::vector<bool>     visited(totalCells, false);
    std::vector<uint32_t> stack;
    stack.reserve(1024);

    for(uint32_t startIdx = 0; startIdx < totalCells; ++startIdx)
    {
      if(visited[startIdx] || !hasWaterSampleSnapshot[startIdx])
        continue;

      stack.push_back(startIdx);
      visited[startIdx] = true;

      while(!stack.empty())
      {
        uint32_t idx = stack.back();
        stack.pop_back();

        // Cells are marked visited at push time (below), so each is popped
        // exactly once and there are no duplicate stack entries to skip.
        ctx.isWaterZone[idx] = true;

        uint32_t x = idx % gridSizeX;
        uint32_t y = idx / gridSizeX;

        for(int32_t dy = -1; dy <= 1; ++dy)
        {
          for(int32_t dx = -1; dx <= 1; ++dx)
          {
            if(dx == 0 && dy == 0)
              continue;

            int32_t nx = static_cast<int32_t>(x) + dx;
            int32_t ny = static_cast<int32_t>(y) + dy;
            if(nx < 0 || nx >= static_cast<int32_t>(gridSizeX) || ny < 0 || ny >= static_cast<int32_t>(gridSizeY))
              continue;

            uint32_t nidx = nx + ny * gridSizeX;
            if(visited[nidx])
              continue;

            const TerrainSample& neighbor     = terrain.samples.data()[nidx];
            bool                 shouldExpand = hasWaterSampleSnapshot[nidx] || neighbor.terrainType == eWater;

            if(shouldExpand)
            {
              visited[nidx] = true;
              stack.push_back(nidx);
            }
          }
        }
      }
    }
  }

  // -- (b) Apply water level to flood-fill result -----------------------
  if(hasWaterLevel)
  {
    for(uint32_t i = 0; i < totalCells; ++i)
    {
      if(ctx.isWaterZone[i])
      {
        TerrainSample& sample = terrain.samples.data()[i];
        sample.height         = normalizedWaterLevel;
        sample.terrainType    = eWater;
        isValidSample[i]      = 1;
      }
    }
  }

  // -- (c) Fill holes that touch water at average water level -----------
  if(hasWaterLevel)
  {
    LOGI("Filling water-connected holes...\n");
    std::vector<uint8_t>  visited(totalCells, 0);
    std::vector<uint32_t> stack;
    std::vector<uint32_t> region;
    stack.reserve(1024);
    region.reserve(1024);

    for(uint32_t startIdx = 0; startIdx < totalCells; ++startIdx)
    {
      if(visited[startIdx] || isValidSample[startIdx])
        continue;

      region.clear();
      stack.push_back(startIdx);
      visited[startIdx] = 1;
      bool touchesWater = false;
      while(!stack.empty())
      {
        uint32_t idx = stack.back();
        stack.pop_back();
        region.push_back(idx);

        uint32_t x = idx % gridSizeX;
        uint32_t y = idx / gridSizeX;
        for(int32_t dy = -1; dy <= 1; ++dy)
        {
          for(int32_t dx = -1; dx <= 1; ++dx)
          {
            if(dx == 0 && dy == 0)
              continue;

            int32_t nx = static_cast<int32_t>(x) + dx;
            int32_t ny = static_cast<int32_t>(y) + dy;
            if(nx < 0 || nx >= static_cast<int32_t>(gridSizeX) || ny < 0 || ny >= static_cast<int32_t>(gridSizeY))
              continue;

            uint32_t nidx = static_cast<uint32_t>(nx) + static_cast<uint32_t>(ny) * gridSizeX;
            if(isValidSample[nidx])
            {
              if(terrain.samples.data()[nidx].terrainType == eWater)
                touchesWater = true;
              continue;
            }

            if(!visited[nidx])
            {
              visited[nidx] = 1;
              stack.push_back(nidx);
            }
          }
        }
      }

      if(touchesWater)
      {
        for(uint32_t idx : region)
        {
          TerrainSample& sample = terrain.samples.data()[idx];
          sample.height         = normalizedWaterLevel;
          sample.terrainType    = eWater;
          isValidSample[idx]    = 1;
        }
      }
    }
  }
}

// Step 4: fill every remaining hole left by ingest + water propagation. Two
// stages:
//   (a) Bounded-radius median: the per-cell median of valid neighbors within
//       up to spikeNeighborhoodRadius. Picks the dominant TerrainType in the
//       window. Per-row parallel.
//   (b) Iterative growth: for any cell still invalid, take a 3x3 neighbor
//       median if at least one is valid, then repeat until every cell is
//       filled. loadLazTerrain rejects a grid without valid cells, and growth
//       reaches every cell of the grid from any valid one.
// Reads/writes ctx.isValidSample throughout.

// Land/water statistics of the valid samples in a (2r+1)^2 neighborhood,
// shared by the gap-filling passes below.  Water neighbors are counted but
// contribute no height; land neighbors contribute their height to `heights`
// and their type to `typeCounts`.
struct FillNeighborStats
{
  int32_t                                waterNeighbors = 0;
  int32_t                                landNeighbors  = 0;
  std::array<int32_t, eTerrainTypeCount> typeCounts{};
};

static void gatherFillNeighbors(const Terrain&              terrain,
                                const std::vector<uint8_t>& isValidSample,
                                uint32_t                    gridSizeX,
                                uint32_t                    gridSizeY,
                                bool                        hasWaterLevel,
                                uint32_t                    x,
                                uint32_t                    y,
                                int32_t                     radius,
                                std::vector<float>&         heights,
                                FillNeighborStats&          stats)
{
  heights.clear();
  stats = {};
  for(int32_t dy = -radius; dy <= radius; ++dy)
  {
    for(int32_t dx = -radius; dx <= radius; ++dx)
    {
      int32_t nx = static_cast<int32_t>(x) + dx;
      int32_t ny = static_cast<int32_t>(y) + dy;
      if(nx < 0 || nx >= static_cast<int32_t>(gridSizeX) || ny < 0 || ny >= static_cast<int32_t>(gridSizeY))
        continue;

      uint32_t nidx = static_cast<uint32_t>(nx) + static_cast<uint32_t>(ny) * gridSizeX;
      if(!isValidSample[nidx])
        continue;

      const TerrainType nType = terrain.samples.data()[nidx].terrainType;
      if(hasWaterLevel && nType == eWater)
      {
        stats.waterNeighbors++;
      }
      else
      {
        heights.push_back(terrain.samples.data()[nidx].height);
        stats.landNeighbors++;
        if(nType != eWater)
          stats.typeCounts[static_cast<size_t>(nType)]++;
      }
    }
  }
}

// Most frequent land type in `typeCounts`; bare ground when there is none.
static TerrainType mostCommonLandType(const std::array<int32_t, eTerrainTypeCount>& typeCounts)
{
  TerrainType best      = eGroundWithoutVegetation;
  int32_t     bestCount = 0;
  for(size_t t = 0; t < typeCounts.size(); ++t)
  {
    if(typeCounts[t] > bestCount)
    {
      bestCount = typeCounts[t];
      best      = static_cast<TerrainType>(t);
    }
  }
  return best;
}

// Step 4 (a): Bounded-radius median fill. Per-row parallel; for each invalid
// cell, walk outwards by `radius` until we have at least gapFillMinNeighbors
// land samples (or we hit any water sample, which short-circuits to a water
// fill). Returns the number of cells still invalid after this pass.
static uint32_t fillHolesMedian(const TerrainCreateInfo& info, LazContext& ctx, Terrain& terrain)
{
  const uint32_t gridSizeX            = ctx.gridSizeX;
  const uint32_t gridSizeY            = ctx.gridSizeY;
  const uint32_t totalCells           = ctx.totalCells;
  const bool     hasWaterLevel        = ctx.hasWaterLevel;
  const float    normalizedWaterLevel = ctx.normalizedWaterLevel;
  auto&          isValidSample        = ctx.isValidSample;
  const auto&    isWaterZone          = ctx.isWaterZone;

  LOGI("Filling terrain gaps (radius-based median)...\n");

  const int32_t gapFillMaxRadius    = std::max(2, info.spikeNeighborhoodRadius);
  const int32_t gapFillMinNeighbors = 3;

  // Per-cell fill result, committed after the parallel pass so every cell's
  // neighbor search sees the pre-pass grid. Water fills write eWater into
  // filledTerrainType directly.
  std::vector<uint8_t> filledMask(totalCells, 0);
  std::vector<float>   filledHeights(totalCells, 0.0f);
  std::vector<uint8_t> filledTerrainType(totalCells, static_cast<uint8_t>(eGroundWithoutVegetation));

  std::atomic<uint32_t> filledCount(0);

  const int32_t maxNeighbors = (2 * gapFillMaxRadius + 1) * (2 * gapFillMaxRadius + 1);

  forEachRowParallel(gridSizeY, ctx.numThreads, [&](uint32_t y) {
    std::vector<float> neighbors;
    neighbors.reserve(maxNeighbors);

    for(uint32_t x = 0; x < gridSizeX; ++x)
    {
      uint32_t idx = x + y * gridSizeX;
      if(isValidSample[idx])
        continue;

      int32_t     bestCount       = 0;
      float       bestMedian      = 0.0f;
      bool        bestIsWaterFill = false;
      TerrainType bestLandType    = eGroundWithoutVegetation;

      if(hasWaterLevel && isWaterZone[idx])
      {
        filledHeights[idx]     = normalizedWaterLevel;
        filledTerrainType[idx] = static_cast<uint8_t>(eWater);
        filledMask[idx]        = 1;
        filledCount.fetch_add(1, std::memory_order_relaxed);
        continue;
      }

      for(int32_t radius = 1; radius <= gapFillMaxRadius; ++radius)
      {
        FillNeighborStats stats;
        gatherFillNeighbors(terrain, isValidSample, gridSizeX, gridSizeY, hasWaterLevel, x, y, radius, neighbors, stats);

        if(hasWaterLevel && stats.waterNeighbors > 0)
        {
          bestIsWaterFill = true;
          bestCount       = stats.waterNeighbors;
          break;
        }

        if(!neighbors.empty())
        {
          std::nth_element(neighbors.begin(), neighbors.begin() + neighbors.size() / 2, neighbors.end());
          bestMedian   = neighbors[neighbors.size() / 2];
          bestCount    = static_cast<int32_t>(neighbors.size());
          bestLandType = mostCommonLandType(stats.typeCounts);
        }

        if(bestCount >= gapFillMinNeighbors)
          break;
      }

      if(bestCount > 0)
      {
        if(bestIsWaterFill)
        {
          filledHeights[idx]     = normalizedWaterLevel;
          filledTerrainType[idx] = static_cast<uint8_t>(eWater);
        }
        else
        {
          filledHeights[idx]     = bestMedian;
          filledTerrainType[idx] = static_cast<uint8_t>(bestLandType);
        }

        filledMask[idx] = 1;
        filledCount.fetch_add(1, std::memory_order_relaxed);
      }
    }
  });

  for(uint32_t i = 0; i < totalCells; ++i)
  {
    if(filledMask[i])
    {
      terrain.samples.data()[i].height      = filledHeights[i];
      terrain.samples.data()[i].terrainType = static_cast<TerrainType>(filledTerrainType[i]);
      isValidSample[i]                      = 1;
    }
  }

  uint32_t remaining = 0;
  for(uint32_t i = 0; i < totalCells; ++i)
    if(!isValidSample[i])
      remaining++;

  LOGI("Gap filling: %u filled, %u remaining (max radius %d)\n", filledCount.load(), remaining, gapFillMaxRadius);
  return remaining;
}

// Step 4 (b): Iterative 3x3 growth from valid neighbors. Each iteration
// takes a snapshot of the grid, computes a per-row parallel 3x3 median for
// every still-invalid cell, then commits the result. Loops until nothing
// changes or all cells become valid. Returns the final invalid count.
static uint32_t fillHolesIterativeGrowth(LazContext& ctx, Terrain& terrain)
{
  const uint32_t gridSizeX            = ctx.gridSizeX;
  const uint32_t gridSizeY            = ctx.gridSizeY;
  const uint32_t totalCells           = ctx.totalCells;
  const bool     hasWaterLevel        = ctx.hasWaterLevel;
  const float    normalizedWaterLevel = ctx.normalizedWaterLevel;
  auto&          isValidSample        = ctx.isValidSample;
  const auto&    isWaterZone          = ctx.isWaterZone;

  LOGI("Filling remaining holes by growth...\n");

  // Snapshot of the grid that this iteration's fills are written into; a
  // water fill stores eWater in nextTerrainType directly.
  std::vector<uint8_t> nextValidSample(totalCells);
  std::vector<float>   nextHeight(totalCells);
  std::vector<uint8_t> nextTerrainType(totalCells);

  uint32_t iteration = 0;
  while(true)
  {
    uint32_t invalidCount = 0;
    for(uint32_t i = 0; i < totalCells; ++i)
      if(!isValidSample[i])
        invalidCount++;

    if(invalidCount == 0)
      break;

    std::memcpy(nextValidSample.data(), isValidSample.data(), totalCells);
    for(uint32_t i = 0; i < totalCells; ++i)
    {
      nextHeight[i]      = terrain.samples.data()[i].height;
      nextTerrainType[i] = static_cast<uint8_t>(terrain.samples.data()[i].terrainType);
    }

    std::atomic<uint32_t> filledThisIteration(0);

    forEachRowParallel(gridSizeY, ctx.numThreads, [&](uint32_t y) {
      std::vector<float> neighborHeights;
      neighborHeights.reserve(9);

      for(uint32_t x = 0; x < gridSizeX; ++x)
      {
        uint32_t idx = x + y * gridSizeX;
        if(isValidSample[idx])
          continue;

        if(hasWaterLevel && isWaterZone[idx])
        {
          nextHeight[idx]      = normalizedWaterLevel;
          nextTerrainType[idx] = static_cast<uint8_t>(eWater);
          nextValidSample[idx] = 1;
          filledThisIteration.fetch_add(1, std::memory_order_relaxed);
          continue;
        }

        // The 3x3 neighborhood; the center cell is invalid and therefore
        // skipped by the gather like any other hole.
        FillNeighborStats stats;
        gatherFillNeighbors(terrain, isValidSample, gridSizeX, gridSizeY, hasWaterLevel, x, y, 1, neighborHeights, stats);

        if(hasWaterLevel && stats.waterNeighbors > 0)
        {
          nextHeight[idx]      = normalizedWaterLevel;
          nextValidSample[idx] = 1;
          nextTerrainType[idx] = static_cast<uint8_t>(eWater);
          filledThisIteration.fetch_add(1, std::memory_order_relaxed);
          continue;
        }

        if(stats.landNeighbors > 0)
        {
          std::nth_element(neighborHeights.begin(), neighborHeights.begin() + neighborHeights.size() / 2,
                           neighborHeights.end());
          nextHeight[idx]      = neighborHeights[neighborHeights.size() / 2];
          nextValidSample[idx] = 1;
          nextTerrainType[idx] = static_cast<uint8_t>(mostCommonLandType(stats.typeCounts));
          filledThisIteration.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });

    uint32_t filled = filledThisIteration.load();
    if(filled == 0)
      break;

    for(uint32_t i = 0; i < totalCells; ++i)
    {
      if(nextValidSample[i] && !isValidSample[i])
      {
        terrain.samples.data()[i].height      = nextHeight[i];
        terrain.samples.data()[i].terrainType = static_cast<TerrainType>(nextTerrainType[i]);
        isValidSample[i]                      = 1;
      }
    }

    iteration++;
    if(iteration % 50 == 0)
      LOGI("  Growth iteration %u: %u remaining\n", iteration, invalidCount - filled);
  }

  uint32_t finalRemaining = 0;
  for(uint32_t i = 0; i < totalCells; ++i)
    if(!isValidSample[i])
      finalRemaining++;
  return finalRemaining;
}

// Step 4 orchestrator: the median pass, then growth for what it left.
static void fillRemainingHoles(const TerrainCreateInfo& info, LazContext& ctx, Terrain& terrain)
{
  if(fillHolesMedian(info, ctx, terrain) == 0)
    return;

  const uint32_t finalRemaining = fillHolesIterativeGrowth(ctx, terrain);
  if(finalRemaining != 0)
    LOGW("%u samples remain unfilled after growth (no valid sample to grow from)\n", finalRemaining);
}

// Step 5: clean up post-fill heightmap. Two independent sub-passes:
//   * Robust outlier clamp using local median + MAD over a 5x5 neighborhood.
//     A cell that deviates from the local median by more than 3*MAD (or the
//     user-supplied spike threshold, whichever is larger) is snapped down to
//     the median. Per-row parallel.
//   * Slope-based rock reclassification: every non-water, non-road cell whose
//     8-neighbor max slope exceeds tan(60deg) becomes eRock so no trees are
//     planted on cliffs. Bare ground is not spared here (unlike the map
//     loader's rockifySteepCells): eGroundWithoutVegetation is the default
//     class of ASPRS ground returns, which is what a scanned cliff face is.
//     Single-threaded (cheap).
static void cleanupHeightOutliers(const TerrainCreateInfo& info, LazContext& ctx, Terrain& terrain)
{
  // -- Outlier clamp -----------------------------------------------------
  if(info.enableSpikeRemoval)
  {
    LOGI("Clamping height outliers (median/MAD)...\n");
    std::vector<float> clampedHeights(ctx.totalCells);
    const float        spikeThresholdNormalized = info.spikeHeightThreshold / terrain.maxHeight;

    std::atomic<uint32_t> spikesClamped(0);

    const int32_t  clampRadius = 2;
    const uint32_t gridSizeX   = ctx.gridSizeX;
    const uint32_t gridSizeY   = ctx.gridSizeY;

    forEachRowParallel(gridSizeY, ctx.numThreads, [&](uint32_t y) {
      float neighbors[24];
      float deviations[24];

      for(uint32_t x = 0; x < gridSizeX; ++x)
      {
        uint32_t             idx    = x + y * gridSizeX;
        const TerrainSample& sample = terrain.samples.data()[idx];

        if(sample.terrainType == eWater)
        {
          clampedHeights[idx] = sample.height;
          continue;
        }

        int32_t neighborCount = 0;
        for(int32_t dy = -clampRadius; dy <= clampRadius; ++dy)
        {
          for(int32_t dx = -clampRadius; dx <= clampRadius; ++dx)
          {
            if(dx == 0 && dy == 0)
              continue;

            int32_t nx = static_cast<int32_t>(x) + dx;
            int32_t ny = static_cast<int32_t>(y) + dy;

            if(nx < 0 || nx >= static_cast<int32_t>(gridSizeX) || ny < 0 || ny >= static_cast<int32_t>(gridSizeY))
              continue;

            uint32_t nidx = static_cast<uint32_t>(nx) + static_cast<uint32_t>(ny) * gridSizeX;
            if(terrain.samples.data()[nidx].terrainType != eWater)
              neighbors[neighborCount++] = terrain.samples.data()[nidx].height;
          }
        }

        float currentHeight = sample.height;
        if(neighborCount < 5)
        {
          clampedHeights[idx] = currentHeight;
          continue;
        }

        std::nth_element(neighbors, neighbors + neighborCount / 2, neighbors + neighborCount);
        float median = neighbors[neighborCount / 2];

        for(int32_t i = 0; i < neighborCount; ++i)
          deviations[i] = std::abs(neighbors[i] - median);

        std::nth_element(deviations, deviations + neighborCount / 2, deviations + neighborCount);
        float mad = deviations[neighborCount / 2];

        float threshold = std::max(spikeThresholdNormalized, mad * 3.0f);
        if(std::abs(currentHeight - median) > threshold)
        {
          clampedHeights[idx] = median;
          spikesClamped.fetch_add(1, std::memory_order_relaxed);
        }
        else
        {
          clampedHeights[idx] = currentHeight;
        }
      }
    });

    commitHeights(terrain, clampedHeights);

    LOGI("Outlier clamp: %u cells adjusted\n", spikesClamped.load());
  }

  // -- Slope-based rock reclassification ---------------------------------
  for(uint32_t y = 0; y < ctx.gridSizeY; ++y)
  {
    for(uint32_t x = 0; x < ctx.gridSizeX; ++x)
    {
      TerrainSample& sample = terrain.samples.data()[x + y * ctx.gridSizeX];

      if(sample.terrainType == eWater || sample.terrainType == eRoad)
        continue;

      if(maxNeighborSlope(terrain, x, y, ctx.cellSize, terrain.maxHeight) > kRockSlopeTangent)
        sample.terrainType = eRock;
    }
  }
}

// Step 6a: smooth height noise. First a 5x5 median (handles small isolated
// outliers), then an edge-preserving bilateral pass (smooths gentle slopes
// without flattening real cliffs). sigmaRange is a height delta in normalized
// units; we scale it by terrain.maxHeight (the Z range) so behavior is
// independent of the terrain's vertical extent. The median runs over every
// cell; the bilateral pass skips eWater cells, and step 7 re-snaps all water to
// one level anyway.
static void applyMedianAndBilateralFilters(LazContext& ctx, Terrain& terrain)
{
  const uint32_t numThreads   = ctx.numThreads;
  const uint32_t sizeX        = terrain.samples.sizeX;
  const uint32_t sizeY        = terrain.samples.sizeY;
  const uint32_t totalSamples = sizeX * sizeY;

  // -- 5x5 median filter -------------------------------------------------
  LOGI("Applying 5x5 median filter (%u threads)...\n", numThreads);
  {
    std::vector<float> sourceHeights(totalSamples);
    for(uint32_t i = 0; i < totalSamples; ++i)
      sourceHeights[i] = terrain.samples.data()[i].height;

    std::vector<float> filteredHeights(totalSamples);
    medianFilter5x5(sizeX, sizeY, sourceHeights.data(), filteredHeights.data(), numThreads);
    commitHeights(terrain, filteredHeights);

    LOGI("Median filter applied to %u cells\n", totalSamples);
  }

  // -- Edge-preserving bilateral filter ---------------------------------
  LOGI("Applying bilateral filter (%u threads)...\n", numThreads);
  {
    const float heightScale = terrain.maxHeight;

    std::vector<float>   filteredHeights(totalSamples);
    const TerrainSample* srcData = terrain.samples.data();
    float*               dstData = filteredHeights.data();

    const float sigmaSpatial        = 1.0f;
    const float sigmaRange          = std::max(0.003f, 1.5f / std::max(1.0f, heightScale));
    const float invTwoSigmaSpatial2 = 1.0f / (2.0f * sigmaSpatial * sigmaSpatial);
    const float invTwoSigmaRange2   = 1.0f / (2.0f * sigmaRange * sigmaRange);

    forEachRowParallel(sizeY, numThreads, [&](uint32_t y) {
      for(uint32_t x = 0; x < sizeX; ++x)
      {
        uint32_t idx = x + y * sizeX;
        if(srcData[idx].terrainType == eWater)
        {
          dstData[idx] = srcData[idx].height;
          continue;
        }

        float centerHeight = srcData[idx].height;
        float weightSum    = 0.0f;
        float heightSum    = 0.0f;

        for(int32_t dy = -1; dy <= 1; ++dy)
        {
          for(int32_t dx = -1; dx <= 1; ++dx)
          {
            int32_t nx = static_cast<int32_t>(x) + dx;
            int32_t ny = static_cast<int32_t>(y) + dy;
            if(nx < 0 || nx >= static_cast<int32_t>(sizeX) || ny < 0 || ny >= static_cast<int32_t>(sizeY))
              continue;

            uint32_t nidx = static_cast<uint32_t>(nx) + static_cast<uint32_t>(ny) * sizeX;
            if(srcData[nidx].terrainType == eWater)
              continue;

            float dh            = srcData[nidx].height - centerHeight;
            float spatialWeight = std::exp(-(float)(dx * dx + dy * dy) * invTwoSigmaSpatial2);
            float rangeWeight   = std::exp(-(dh * dh) * invTwoSigmaRange2);
            float weight        = spatialWeight * rangeWeight;

            weightSum += weight;
            heightSum += srcData[nidx].height * weight;
          }
        }

        dstData[idx] = (weightSum > 0.0f) ? (heightSum / weightSum) : centerHeight;
      }
    });

    commitHeights(terrain, filteredHeights);
  }
}

// Step 6b: thin-peak erosion. After median + bilateral, isolated single-cell
// spikes can still survive (e.g. a chimney that was already taller than its
// 3x3 neighbors). Search a 7x7 neighborhood: if no neighbor is close to the
// peak height, snap down to the maximum neighbor. Up to 3 passes for
// convergence.
static void erodeThinPeaks(const TerrainCreateInfo& info, LazContext& ctx, Terrain& terrain)
{
  if(!info.enableSpikeRemoval)
    return;

  LOGI("Clamping remaining thin peaks...\n");
  const float   spikeThresholdNormalized = info.spikeHeightThreshold / terrain.maxHeight;
  const float   peakThreshold            = std::max(0.0005f, std::min(0.002f, spikeThresholdNormalized * 0.25f));
  const int32_t peakRadius               = 3;
  const int32_t maxPeakPasses            = 3;

  std::vector<float> peakClamped(ctx.totalCells);
  const uint32_t     gridSizeX = ctx.gridSizeX;
  const uint32_t     gridSizeY = ctx.gridSizeY;

  for(int32_t pass = 0; pass < maxPeakPasses; ++pass)
  {
    std::atomic<uint32_t> peaksClamped(0);

    forEachRowParallel(gridSizeY, ctx.numThreads, [&](uint32_t y) {
      float neighbors[48];

      for(uint32_t x = 0; x < gridSizeX; ++x)
      {
        uint32_t             idx    = x + y * gridSizeX;
        const TerrainSample& sample = terrain.samples.data()[idx];

        if(sample.terrainType == eWater)
        {
          peakClamped[idx] = sample.height;
          continue;
        }

        float   maxNeighbor      = -std::numeric_limits<float>::max();
        int32_t neighborCount    = 0;
        int32_t closeToPeakCount = 0;
        for(int32_t dy = -peakRadius; dy <= peakRadius; ++dy)
        {
          for(int32_t dx = -peakRadius; dx <= peakRadius; ++dx)
          {
            if(dx == 0 && dy == 0)
              continue;

            int32_t nx = static_cast<int32_t>(x) + dx;
            int32_t ny = static_cast<int32_t>(y) + dy;

            if(nx < 0 || nx >= static_cast<int32_t>(gridSizeX) || ny < 0 || ny >= static_cast<int32_t>(gridSizeY))
              continue;

            uint32_t nidx = static_cast<uint32_t>(nx) + static_cast<uint32_t>(ny) * gridSizeX;
            if(terrain.samples.data()[nidx].terrainType == eWater)
              continue;

            float h                    = terrain.samples.data()[nidx].height;
            neighbors[neighborCount++] = h;
            maxNeighbor                = std::max(maxNeighbor, h);
            if(std::abs(h - sample.height) <= peakThreshold * 0.5f)
              closeToPeakCount++;
          }
        }

        float currentHeight = sample.height;
        if(neighborCount < 5)
        {
          peakClamped[idx] = currentHeight;
          continue;
        }

        std::nth_element(neighbors, neighbors + neighborCount / 2, neighbors + neighborCount);
        float median = neighbors[neighborCount / 2];

        if(currentHeight > maxNeighbor + peakThreshold && closeToPeakCount <= 1)
        {
          peakClamped[idx] = maxNeighbor;
          peaksClamped.fetch_add(1, std::memory_order_relaxed);
        }
        else if(currentHeight > median + peakThreshold * 1.5f)
        {
          peakClamped[idx] = median;
          peaksClamped.fetch_add(1, std::memory_order_relaxed);
        }
        else
        {
          peakClamped[idx] = currentHeight;
        }
      }
    });

    commitHeights(terrain, peakClamped);

    uint32_t clamped = peaksClamped.load();
    LOGI("  Thin-peak pass %d: %u cells adjusted\n", pass + 1, clamped);
    if(clamped == 0)
      break;
  }
}

// Step 6c: clamp local height jumps to a max slope of tan(60deg) over one
// cell size, measured against the highest and lowest of the 8 non-water
// neighbors (the diagonal neighbors use the same cap as the axial ones). Up
// to 2 passes, exiting early once nothing more is clamped. Uses a soft halfway
// step (softDelta) when the original jump is more than 2x maxDelta so we
// don't paste a hard cliff at the cap.
static void clampSteepGradients(const TerrainCreateInfo& info, LazContext& ctx, Terrain& terrain)
{
  if(!info.enableSpikeRemoval)
    return;

  LOGI("Clamping extreme gradients...\n");

  std::vector<float> gradientClamped(ctx.totalCells);
  const int32_t      slopeClampPasses     = 2;
  const float        maxSlopeClampTangent = kRockSlopeTangent;
  const float        maxDelta             = maxSlopeClampTangent * ctx.cellSize / terrain.maxHeight;
  const float        softDelta            = maxDelta * 0.5f;

  const uint32_t gridSizeX = ctx.gridSizeX;
  const uint32_t gridSizeY = ctx.gridSizeY;

  for(int32_t pass = 0; pass < slopeClampPasses; ++pass)
  {
    std::atomic<uint32_t> gradientsClamped(0);

    forEachRowParallel(gridSizeY, ctx.numThreads, [&](uint32_t y) {
      for(uint32_t x = 0; x < gridSizeX; ++x)
      {
        uint32_t             idx    = x + y * gridSizeX;
        const TerrainSample& sample = terrain.samples.data()[idx];

        if(sample.terrainType == eWater)
        {
          gradientClamped[idx] = sample.height;
          continue;
        }

        float maxNeighbor = -std::numeric_limits<float>::max();
        float minNeighbor = std::numeric_limits<float>::max();
        for(int32_t dy = -1; dy <= 1; ++dy)
        {
          for(int32_t dx = -1; dx <= 1; ++dx)
          {
            if(dx == 0 && dy == 0)
              continue;

            int32_t nx = static_cast<int32_t>(x) + dx;
            int32_t ny = static_cast<int32_t>(y) + dy;

            if(nx < 0 || nx >= static_cast<int32_t>(gridSizeX) || ny < 0 || ny >= static_cast<int32_t>(gridSizeY))
              continue;

            uint32_t nidx = static_cast<uint32_t>(nx) + static_cast<uint32_t>(ny) * gridSizeX;
            if(terrain.samples.data()[nidx].terrainType == eWater)
              continue;

            float neighborHeight = terrain.samples.data()[nidx].height;
            maxNeighbor          = std::max(maxNeighbor, neighborHeight);
            minNeighbor          = std::min(minNeighbor, neighborHeight);
          }
        }

        float currentHeight = sample.height;
        if(maxNeighbor > -std::numeric_limits<float>::max() && currentHeight > maxNeighbor + maxDelta * 2.0f)
        {
          gradientClamped[idx] = maxNeighbor + softDelta;
          gradientsClamped.fetch_add(1, std::memory_order_relaxed);
        }
        else if(maxNeighbor > -std::numeric_limits<float>::max() && currentHeight > maxNeighbor + maxDelta)
        {
          gradientClamped[idx] = maxNeighbor + maxDelta;
          gradientsClamped.fetch_add(1, std::memory_order_relaxed);
        }
        else if(minNeighbor < std::numeric_limits<float>::max() && currentHeight < minNeighbor - maxDelta * 2.0f)
        {
          gradientClamped[idx] = minNeighbor - softDelta;
          gradientsClamped.fetch_add(1, std::memory_order_relaxed);
        }
        else if(minNeighbor < std::numeric_limits<float>::max() && currentHeight < minNeighbor - maxDelta)
        {
          gradientClamped[idx] = minNeighbor - maxDelta;
          gradientsClamped.fetch_add(1, std::memory_order_relaxed);
        }
        else
        {
          gradientClamped[idx] = currentHeight;
        }
      }
    });

    commitHeights(terrain, gradientClamped);

    LOGI("Gradient clamp pass %d: %u cells adjusted\n", pass + 1, gradientsClamped.load());
    if(gradientsClamped.load() == 0)
      break;
  }
}

// Step 6d: cliff softening. Where the local 8-neighbor slope exceeds
// tan(70deg) we blend 60% original / 40% neighbor mean. Subtle but breaks
// up the staircase artifacts that gradient clamping leaves behind on near-
// vertical faces. Cell size is in world units; height is normalized so we
// scale by terrain.maxHeight (the Z range) to compute slope.
static void softenCliffs(const TerrainCreateInfo& info, LazContext& ctx, Terrain& terrain)
{
  if(!info.enableSpikeRemoval)
    return;

  LOGI("Softening extreme cliffs...\n");
  const uint32_t sizeX          = terrain.samples.sizeX;
  const uint32_t sizeY          = terrain.samples.sizeY;
  const uint32_t totalSamples   = sizeX * sizeY;
  const float    heightScale    = terrain.maxHeight;
  const float    cellSize       = ctx.cellSize;
  const float    slopeThreshold = std::tan(70.0f * glm::pi<float>() / 180.0f);

  std::vector<float>   softenedHeights(totalSamples);
  const TerrainSample* srcData = terrain.samples.data();
  float*               dstData = softenedHeights.data();

  // Unlike maxNeighborSlope this pass skips water neighbors (and averages
  // the survivors), so it keeps its own neighborhood loop.
  forEachRowParallel(sizeY, ctx.numThreads, [&](uint32_t y) {
    for(uint32_t x = 0; x < sizeX; ++x)
    {
      uint32_t idx = x + y * sizeX;
      if(srcData[idx].terrainType == eWater)
      {
        dstData[idx] = srcData[idx].height;
        continue;
      }

      float centerHeight = srcData[idx].height * heightScale;
      float maxSlope     = 0.0f;

      float   sumHeights = 0.0f;
      int32_t count      = 0;

      for(int32_t dy = -1; dy <= 1; ++dy)
      {
        for(int32_t dx = -1; dx <= 1; ++dx)
        {
          if(dx == 0 && dy == 0)
            continue;

          int32_t nx = static_cast<int32_t>(x) + dx;
          int32_t ny = static_cast<int32_t>(y) + dy;
          if(nx < 0 || nx >= static_cast<int32_t>(sizeX) || ny < 0 || ny >= static_cast<int32_t>(sizeY))
            continue;

          uint32_t nidx = static_cast<uint32_t>(nx) + static_cast<uint32_t>(ny) * sizeX;
          if(srcData[nidx].terrainType == eWater)
            continue;

          float neighborHeight = srcData[nidx].height * heightScale;
          float heightDiff     = std::abs(centerHeight - neighborHeight);
          float horizDist      = (dx != 0 && dy != 0) ? cellSize * kDiagonalCellFactor : cellSize;
          maxSlope             = std::max(maxSlope, heightDiff / horizDist);

          sumHeights += srcData[nidx].height;
          count++;
        }
      }

      if(count == 0)
      {
        dstData[idx] = srcData[idx].height;
        continue;
      }

      if(maxSlope > slopeThreshold)
      {
        float neighborAvg = sumHeights / count;
        dstData[idx]      = srcData[idx].height * 0.6f + neighborAvg * 0.4f;
      }
      else
      {
        dstData[idx] = srcData[idx].height;
      }
    }
  });

  commitHeights(terrain, softenedHeights);
}

// Step 6e: suppress broad pillars (median + MAD over a 7x7 neighborhood).
// Surviving "monolith" cells that the local 3x3 filters could not flatten
// because the spike was wider than 3 cells. Per-row parallel.
static void suppressBroadPillars(const TerrainCreateInfo& info, LazContext& ctx, Terrain& terrain)
{
  if(!info.enableSpikeRemoval)
    return;

  LOGI("Suppressing remaining pillars...\n");
  const int32_t pillarRadius = 3;
  const float   minThreshold = 0.003f;  // ~0.3% of height range

  std::vector<float>    pillarClamped(ctx.totalCells);
  std::atomic<uint32_t> pillarsClamped(0);

  const uint32_t gridSizeX = ctx.gridSizeX;
  const uint32_t gridSizeY = ctx.gridSizeY;

  forEachRowParallel(gridSizeY, ctx.numThreads, [&](uint32_t y) {
    float neighbors[48];
    float deviations[48];

    for(uint32_t x = 0; x < gridSizeX; ++x)
    {
      uint32_t             idx    = x + y * gridSizeX;
      const TerrainSample& sample = terrain.samples.data()[idx];

      if(sample.terrainType == eWater)
      {
        pillarClamped[idx] = sample.height;
        continue;
      }

      int32_t neighborCount = 0;
      for(int32_t dy = -pillarRadius; dy <= pillarRadius; ++dy)
      {
        for(int32_t dx = -pillarRadius; dx <= pillarRadius; ++dx)
        {
          if(dx == 0 && dy == 0)
            continue;

          int32_t nx = static_cast<int32_t>(x) + dx;
          int32_t ny = static_cast<int32_t>(y) + dy;

          if(nx < 0 || nx >= static_cast<int32_t>(gridSizeX) || ny < 0 || ny >= static_cast<int32_t>(gridSizeY))
            continue;

          uint32_t nidx = static_cast<uint32_t>(nx) + static_cast<uint32_t>(ny) * gridSizeX;
          if(terrain.samples.data()[nidx].terrainType == eWater)
            continue;

          neighbors[neighborCount++] = terrain.samples.data()[nidx].height;
        }
      }

      float currentHeight = sample.height;
      if(neighborCount < 8)
      {
        pillarClamped[idx] = currentHeight;
        continue;
      }

      std::nth_element(neighbors, neighbors + neighborCount / 2, neighbors + neighborCount);
      float median = neighbors[neighborCount / 2];

      for(int32_t i = 0; i < neighborCount; ++i)
        deviations[i] = std::abs(neighbors[i] - median);

      std::nth_element(deviations, deviations + neighborCount / 2, deviations + neighborCount);
      float mad = deviations[neighborCount / 2];

      float threshold = std::max(minThreshold, mad * 2.5f);
      if(currentHeight > median + threshold || currentHeight < median - threshold)
      {
        pillarClamped[idx] = median;
        pillarsClamped.fetch_add(1, std::memory_order_relaxed);
      }
      else
      {
        pillarClamped[idx] = currentHeight;
      }
    }
  });

  commitHeights(terrain, pillarClamped);

  LOGI("Pillar suppression: %u cells adjusted\n", pillarsClamped.load());
}

// Step 6f: flatten small plateaus surrounded by cliffs. Tiny flat regions
// that border steep terrain on most sides are usually mis-classified
// vegetation tops; snapping them to the surrounding median removes the
// "floating slabs" effect. Bounded by maxPlateauSize so a real mesa is left
// alone.
static void flattenSmallPlateaus(const TerrainCreateInfo& info, LazContext& ctx, Terrain& terrain)
{
  if(!info.enableSpikeRemoval)
    return;

  LOGI("Flattening small plateaus...\n");
  const float    plateauEpsilon = std::max(0.0005f, info.spikeHeightThreshold / terrain.maxHeight * 0.2f);
  const float    cliffThreshold = std::max(0.003f, plateauEpsilon * 4.0f);
  const uint32_t maxPlateauSize = 64;

  std::vector<uint8_t>  visited(ctx.totalCells, 0);
  std::vector<uint32_t> stack;
  std::vector<uint32_t> region;
  std::vector<float>    boundaryHeights;
  region.reserve(maxPlateauSize * 2);
  boundaryHeights.reserve(128);

  uint32_t plateausFlattened = 0;

  for(uint32_t y = 0; y < ctx.gridSizeY; ++y)
  {
    for(uint32_t x = 0; x < ctx.gridSizeX; ++x)
    {
      uint32_t startIdx = x + y * ctx.gridSizeX;
      if(visited[startIdx])
        continue;
      if(terrain.samples.data()[startIdx].terrainType == eWater)
      {
        visited[startIdx] = 1;
        continue;
      }

      const float seedHeight = terrain.samples.data()[startIdx].height;
      region.clear();
      boundaryHeights.clear();

      stack.push_back(startIdx);
      visited[startIdx] = 1;

      while(!stack.empty())
      {
        uint32_t idx = stack.back();
        stack.pop_back();
        region.push_back(idx);

        uint32_t cx = idx % ctx.gridSizeX;
        uint32_t cy = idx / ctx.gridSizeX;

        for(int32_t dy = -1; dy <= 1; ++dy)
        {
          for(int32_t dx = -1; dx <= 1; ++dx)
          {
            if(dx == 0 && dy == 0)
              continue;

            int32_t nx = static_cast<int32_t>(cx) + dx;
            int32_t ny = static_cast<int32_t>(cy) + dy;
            if(nx < 0 || nx >= static_cast<int32_t>(ctx.gridSizeX) || ny < 0 || ny >= static_cast<int32_t>(ctx.gridSizeY))
              continue;

            uint32_t nidx = static_cast<uint32_t>(nx) + static_cast<uint32_t>(ny) * ctx.gridSizeX;
            if(terrain.samples.data()[nidx].terrainType == eWater)
            {
              boundaryHeights.push_back(terrain.samples.data()[nidx].height);
              continue;
            }

            float nh = terrain.samples.data()[nidx].height;
            if(std::abs(nh - seedHeight) <= plateauEpsilon)
            {
              if(!visited[nidx])
              {
                visited[nidx] = 1;
                stack.push_back(nidx);
              }
            }
            else
            {
              boundaryHeights.push_back(nh);
            }
          }
        }
      }

      if(region.size() <= maxPlateauSize && boundaryHeights.size() >= 4)
      {
        size_t steepCount = 0;
        for(float h : boundaryHeights)
        {
          if(std::abs(h - seedHeight) > cliffThreshold)
            steepCount++;
        }

        if(steepCount * 2 >= boundaryHeights.size())
        {
          std::nth_element(boundaryHeights.begin(), boundaryHeights.begin() + boundaryHeights.size() / 2,
                           boundaryHeights.end());
          float boundaryMedian = boundaryHeights[boundaryHeights.size() / 2];

          for(uint32_t idx : region)
            terrain.samples.data()[idx].height = boundaryMedian;

          plateausFlattened++;
        }
      }
    }
  }

  LOGI("Plateau flatten: %u regions adjusted\n", plateausFlattened);
}

// Step 7: enforce two final consistency rules:
//   * Water cells must all sit at the average water height (so a lake reads
//     flat); any non-water cell at or within about half a meter above that
//     level (waterEpsilon) is "drowned" into eWater so the shoreline stays
//     connected.
//   * Cells that border BOTH rock and vegetation become eGroundWithoutVegetation,
//     creating a one-cell buffer so trees do not spawn directly against
//     vertical cliffs.
static void enforceWaterAndBufferRules(const LazContext& ctx, Terrain& terrain)
{
  const float heightScale = terrain.maxHeight;

  // Water consistency pass.
  if(ctx.hasWaterLevel)
  {
    float    avgWaterHeight = 0.0f;
    uint32_t waterSamples   = 0;

    for(uint32_t i = 0; i < ctx.totalCells; ++i)
    {
      if(terrain.samples.data()[i].terrainType == eWater)
      {
        avgWaterHeight += terrain.samples.data()[i].height;
        waterSamples++;
      }
    }

    if(waterSamples > 0)
    {
      avgWaterHeight /= waterSamples;
      LOGI("Average water level: %.3f (normalized)\n", avgWaterHeight);

      const float waterEpsilon = std::max(0.001f, 0.5f / std::max(1.0f, heightScale));

      for(uint32_t i = 0; i < ctx.totalCells; ++i)
      {
        TerrainSample& sample = terrain.samples.data()[i];
        if(sample.terrainType == eWater)
          sample.height = avgWaterHeight;
        else if(sample.height <= avgWaterHeight + waterEpsilon)
        {
          sample.height      = avgWaterHeight;
          sample.terrainType = eWater;
        }
      }
    }
  }

  // Rock/vegetation buffer pass: tag cells bordering BOTH rock and vegetation
  // as bare ground (shared with the map loader).
  addRockToVegetationBuffer(terrain);
}

// Step 8: summarize the final TerrainType distribution. Pure logging; does
// not mutate the heightmap or the context.
static void logTerrainTypeDistribution(const LazContext& ctx, const Terrain& terrain)
{
  std::array<uint32_t, eTerrainTypeCount> typeCounts = {};
  for(uint32_t i = 0; i < ctx.totalCells; ++i)
    typeCounts[static_cast<uint32_t>(terrain.samples.data()[i].terrainType)]++;

  LOGI("Terrain grid analysis:\n");
  for(uint32_t t = 0; t < typeCounts.size(); ++t)
  {
    if(typeCounts[t] > 0)
    {
      double percentage = (double)typeCounts[t] / ctx.totalCells * 100.0;
      LOGI("  %s: %u cells (%.1f%%)\n", app_common::kTerrainTypeNames[t].displayName, typeCounts[t], percentage);
    }
  }
}

}  // namespace terraingen
