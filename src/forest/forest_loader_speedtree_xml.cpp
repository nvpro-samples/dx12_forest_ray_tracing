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

// forest_loader_speedtree_xml.cpp --- SpeedTree XML asset importer.
//
// SpeedTree exports a tree as XML metadata + companion texture files.  This
// loader walks the XML, builds branch / leaf elements, and converts them into
// forestgen::Plant entries (one root node, single-bone weights).  nlohmann::json is
// used for the optional plant_categorization.json next to the assets, which maps
// each file to a PlantType.
//
// Everything except the functions declared in forest_loader.hpp is internal to
// this TU.

#ifdef _MSC_VER
#pragma warning(disable : 4996)  // tinyxml2 uses deprecated POSIX names on MSVC
#endif

#include "tinyxml2.h"
#include "tinygltf/json.hpp"

#include "forest_loader.hpp"
#include "mesh_normals.hpp"
#include "scene.hpp"
#include "plant_lod/plant_lod_internal.hpp"  // parallelForDynamic

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <glm/gtc/matrix_transform.hpp>
#include "nvutils/file_operations.hpp"
#include "nvutils/logger.hpp"

// Scoped using-declarations for the forestgen:: / tinyxml2:: names this TU
// uses; everything else stays explicitly qualified.
using forestgen::eGroundCover;
using forestgen::Forest;
using forestgen::Plant;
using tinyxml2::XMLElement;

namespace {

struct Instance
{
  glm::mat4 m;
  int32_t   mesh;
  int32_t   boneId;
};

struct Texture
{
  std::string filename;
  std::string sourceFileName;
};

struct MaterialDesc
{
  glm::vec3 solidColor = {1.f, 1.f, 1.f};
  // Without a specular color importMaterials' roughness factor is 1, glTF's default.
  glm::vec3               specularColor = {0.f, 0.f, 0.f};
  float                   glossValue    = 0.f;
  Texture                 color;
  Texture                 normal;
  Texture                 ao;
  Texture                 gloss;
  Texture                 specular;
  Texture                 roughness;
  Texture                 metallic;
  forestgen::MaterialType type;
};

// Working state of one mesh during XML parsing.  (Named to avoid clashing with
// other `Mesh` types visible through the project headers.)
struct SpeedTreeXmlMesh
{
  std::string          name;
  int32_t              vertexOffset;  // offset into vertices[] in floats, 3 per vertex
  int32_t              indexOffset;
  int32_t              numIndices;
  int32_t              numVertices;
  bool                 isSkinned;
  std::vector<int32_t> instances;
  int32_t              material;
};

struct BoneDesc
{
  glm::mat4 transform;
  int32_t   parent;
  float     start[3];
  float     end[3];
};

struct SpeedTreeModel
{
  std::vector<SpeedTreeXmlMesh> meshes;
  std::vector<Instance>         instances;
  std::vector<MaterialDesc>     materials;
  std::vector<float>            vertices;
  std::vector<int32_t>          triangleVertexBoneIds;
  std::vector<uint32_t>         indices;
  std::vector<float>            texcoords;
  std::vector<BoneDesc>         bones;
};

// True when the three corners of a triangle coincide (identical x, y and z),
// i.e. it has no area and is dropped on import. `points` is the flat xyz array;
// i0..i2 index points, not floats.
static bool isDegenerateTriangle(const std::vector<float>& points, int32_t i0, int32_t i1, int32_t i2)
{
  return points[i0 * 3 + 0] == points[i1 * 3 + 0] && points[i1 * 3 + 0] == points[i2 * 3 + 0]
         && points[i0 * 3 + 1] == points[i1 * 3 + 1] && points[i1 * 3 + 1] == points[i2 * 3 + 1]
         && points[i0 * 3 + 2] == points[i1 * 3 + 2] && points[i1 * 3 + 2] == points[i2 * 3 + 2];
}

static glm::mat4 identityMatrix()
{
  glm::mat4 m(1.f);
  return m;
}

static inline glm::mat4 axisAngleRotation(const float degrees, const glm::vec3& axis)
{
  glm::mat4 m = identityMatrix();

  m = glm::rotate(m, glm::radians(degrees), glm::vec3(axis.x, axis.y, axis.z));
  return m;
}

namespace fs = std::filesystem;

std::string normalizeString(const std::string& str)
{
  std::string result;
  for(char c : str)
  {
    // <cctype> needs a value representable as unsigned char.
    const unsigned char uc = static_cast<unsigned char>(c);
    if(std::isalnum(uc))
    {
      result += char(std::tolower(uc));
    }
  }
  return result;
}

std::string getBaseName(const std::string& filename)
{
  fs::path p(filename);
  return p.stem().string();
}

std::string getFileName(const std::string& path)
{
  const size_t pos = path.find_last_of("/\\");
  return (pos == std::string::npos) ? path : path.substr(pos + 1);
}

// Calculate similarity with substring matching
int32_t calculateSimilarity(const std::string& s1, const std::string& s2)
{
  std::string norm1 = normalizeString(s1);
  std::string norm2 = normalizeString(s2);

  // Exact match
  if(norm1 == norm2)
    return 1000;

  // Check if one is a substring of the other
  if(norm1.find(norm2) != std::string::npos)
  {
    // s2 is contained in s1
    // Higher score if s2 is most of s1
    return int32_t(900 - (norm1.length() - norm2.length()) * 10);
  }

  if(norm2.find(norm1) != std::string::npos)
  {
    // s1 is contained in s2
    // Higher score if s1 is most of s2
    return int32_t(900 - (norm2.length() - norm1.length()) * 10);
  }

  // Check if they share a common prefix
  size_t commonPrefix = 0;
  for(size_t i = 0; i < std::min(norm1.length(), norm2.length()); i++)
  {
    if(norm1[i] == norm2[i])
    {
      commonPrefix++;
    }
    else
    {
      break;
    }
  }

  // Score based on common prefix length relative to total length
  if(commonPrefix > 3)
  {  // Minimum meaningful prefix
    int32_t avgLength = int32_t((norm1.length() + norm2.length()) / 2);
    return int32_t((commonPrefix * 100) / avgLength);
  }

  return 0;
}

// Image file extensions the texture lookups accept.
static const std::vector<std::string> kTextureExtensions = {".png", ".jpg",  ".jpeg", ".tga",
                                                            ".bmp", ".tiff", ".dds",  ".tif"};

static bool hasTextureExtension(const fs::path& path)
{
  std::string ext = path.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
  return std::find(kTextureExtensions.begin(), kTextureExtensions.end(), ext) != kTextureExtensions.end();
}

std::string findMostLikelyFile(const std::string& approximateName, int32_t minConfidence = 30)
{
  std::string targetBase = getBaseName(approximateName);

  // Fuzzy-match ONLY within the asset folder that approximateName lives in --
  // never the process CWD. Return a full path so the result is valid
  // regardless of the working directory.
  const fs::path  dir = fs::path(approximateName).parent_path();
  std::error_code ec;
  if(dir.empty() || !fs::is_directory(dir, ec))
    return "";

  struct Match
  {
    fs::path path;
    int32_t  score;
  };

  std::vector<Match> matches;

  const fs::path origPath(approximateName);
  for(fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec))
  {
    const fs::directory_entry& entry = *it;

    // A name outside the system code page has no narrow form: skip it.
    std::string fileName;
    try
    {
      if(!entry.is_regular_file() || !hasTextureExtension(entry.path()))
        continue;
      fileName = entry.path().filename().string();
    }
    catch(const std::system_error&)
    {
      continue;
    }

    int32_t score = calculateSimilarity(targetBase, getBaseName(fileName));
    if(score < minConfidence)
      continue;

    // The reference's extension breaks ties between similar names, and the
    // referenced file itself always wins over a name that only normalizes alike.
    if(origPath.has_extension() && origPath.extension() == entry.path().extension())
    {
      score += 50;
    }
    if(entry.path().filename() == origPath.filename())
    {
      score += 10000;
    }
    matches.push_back({entry.path(), score});
  }

  if(!matches.empty())
  {
    std::sort(matches.begin(), matches.end(), [](const Match& a, const Match& b) { return a.score > b.score; });
    return matches[0].path.string();
  }

  return "";
}

// SpeedTree assets don't always reference the exact name of the texture files;
// this is a best effort to find a likely match based on the input path.
//
// `allowFuzzyMatch` controls the findMostLikelyFile() pre-pass, which matches on
// the path as given and therefore ignores the suffix rewrite entirely. That is
// what you want when inputPath names the texture you are after and only the
// spelling is in doubt. It is exactly what you do NOT want when inputPath names
// a *different* map that happens to exist and the suffixes are how you get from
// it to the one you want -- the pre-pass would hand that other map straight
// back. Pass false there so the rewrite is what decides.
static std::string findTextureFile(const std::string& inputPath,
                                   const std::string& suffixToAdd     = "",
                                   const std::string& suffixToRemove  = "",
                                   bool               allowFuzzyMatch = true)
{
  if(allowFuzzyMatch)
  {
    std::string foundFile = findMostLikelyFile(inputPath);
    if(!foundFile.empty())
    {
      if(std::filesystem::path(foundFile).filename() != std::filesystem::path(inputPath).filename())
        LOGW("Texture '%s' not found, using '%s'\n", inputPath.c_str(), foundFile.c_str());
      return foundFile;
    }
  }

  namespace fs = std::filesystem;
  fs::path    path(inputPath);
  fs::path    dir  = path.parent_path();
  std::string stem = path.stem().string();
  std::string ext  = path.extension().string();

  // Handle suffix removal
  if(!suffixToRemove.empty())
  {
    if(stem.size() >= suffixToRemove.size())
    {
      if(stem.compare(stem.size() - suffixToRemove.size(), suffixToRemove.size(), suffixToRemove) == 0)
      {
        stem.erase(stem.size() - suffixToRemove.size());
      }
    }
  }

  // Handle suffix addition
  if(!suffixToAdd.empty())
  {
    stem += suffixToAdd;
  }

  const std::vector<std::string>& exts = kTextureExtensions;

  // First, try original extension with modified stem
  if(!ext.empty())
  {
    fs::path candidate = dir / (stem + ext);

    std::error_code ec;
    if(fs::exists(candidate, ec))
      return candidate.string();
  }

  for(const std::string& e : exts)
  {
    fs::path        candidate = dir / (stem + e);
    std::error_code ec;
    if(fs::exists(candidate, ec))
      return candidate.string();
  }

  return {};
}


std::string getFolderPath(const std::string& filePath)
{
  size_t slashPosition = filePath.find_last_of("/\\");
  if(slashPosition == std::string::npos)
  {
    // If there is no slash, return an empty string (no folder path in the input)
    return "";
  }
  // Extract the folder path
  return filePath.substr(0, slashPosition);
}


static inline void parseTriangles(XMLElement* elem, std::vector<int32_t>& triangles)
{
  const char* text = elem->GetText();
  if(!text || *text == '\0')
    return;

  size_t len = strlen(text);
  // Integers average ~3 characters each.
  triangles.reserve(triangles.size() + len / 3);

  const size_t startSize = triangles.size();
  const char*  p         = text;
  const char*  end       = text + len;

  while(p < end)
  {
    // One triangle (3 integers) at a time.
    int32_t triangle[3];
    int32_t parsed = 0;
    for(; parsed < 3; ++parsed)
    {
      while(p < end && (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r'))
        ++p;
      if(p >= end)
        break;
      std::from_chars_result res = std::from_chars(p, end, triangle[parsed]);
      if(res.ec != std::errc())
        break;
      p = res.ptr;
    }

    if(parsed < 3)
    {
      // Trailing whitespace ends the list; a partial triangle or a value that
      // is not an integer drops the rest of it.
      if(parsed > 0 || p < end)
        LOGW("SpeedTree XML: <%s> index list stops at an unparsable value or a partial triangle; %zu indices read\n",
             elem->Name(), triangles.size() - startSize);
      break;
    }
    triangles.push_back(triangle[0]);
    triangles.push_back(triangle[1]);
    triangles.push_back(triangle[2]);
  }
}

// True when `v` holds an integer that converts to int32_t without overflow.
static inline bool isInt32Value(float v)
{
  return std::isfinite(v) && v == std::floor(v) && v >= -2147483648.f && v < 2147483648.f;
}

// Parses a float attribute, accepting ',' as the decimal separator (SpeedTree
// exports with the system locale).  Returns 0 for a missing, unparsable or
// non-finite value.
static inline float parseFloatAttribute(const char* attr)
{
  if(!attr)
    return 0.0f;

  char   buffer[32];
  size_t len = strlen(attr);
  if(len >= sizeof(buffer))
    return 0.0f;

  // Copy and replace commas with dots
  for(size_t i = 0; i < len; ++i)
  {
    buffer[i] = (attr[i] == ',') ? '.' : attr[i];
  }
  buffer[len] = '\0';

  float                  value;
  std::from_chars_result result = std::from_chars(buffer, buffer + len, value);
  return (result.ec == std::errc() && std::isfinite(value)) ? value : 0.0f;
}

// Parses a whitespace-separated list of floats and appends them to `out`.
// SpeedTree exports with the system locale, so ',' is accepted as the decimal
// separator. An unparsable or non-finite token ("nan", "inf") reads as 0 so
// later values keep their index; returns the number of such tokens.
static size_t parseFloatList(const char* p, const char* end, std::vector<float>& out)
{
  size_t invalidCount = 0;
  out.reserve(out.size() + size_t(end - p) / 4);  // ~4 characters per number

  char buffer[32];
  while(p < end)
  {
    while(p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r'))
      ++p;
    if(p >= end)
      break;

    const char* numStart = p;
    while(p < end && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r')
      ++p;

    const size_t numLen = size_t(p - numStart);
    if(numLen >= sizeof(buffer))
    {
      out.push_back(0.0f);
      invalidCount++;
      continue;
    }

    for(size_t i = 0; i < numLen; ++i)
      buffer[i] = (numStart[i] == ',') ? '.' : numStart[i];

    float value;
    if(std::from_chars(buffer, buffer + numLen, value).ec == std::errc() && std::isfinite(value))
      out.push_back(value);
    else
    {
      out.push_back(0.0f);
      invalidCount++;
    }
  }
  return invalidCount;
}

static inline void parseValArray(XMLElement* elem, std::vector<float>& vs)
{
  const char* text = elem->GetText();
  if(!text || *text == '\0')
    return;
  const size_t invalidCount = parseFloatList(text, text + strlen(text), vs);
  if(invalidCount > 0)
    LOGW("SpeedTree XML: %zu unparsable values in <%s> read as 0\n", invalidCount, elem->Name());
}

// Parses the <X>/<Y>/<Z> float arrays under `elem` and appends them to `points`
// interleaved as xyz triples.
static inline void parseXYZ(XMLElement* elem, std::vector<float>& points)
{
  if(!elem)
  {
    LOGE("parseXYZ: Element is null\n");
    return;
  }
  auto* xElem = elem->FirstChildElement("X");
  auto* yElem = elem->FirstChildElement("Y");
  auto* zElem = elem->FirstChildElement("Z");

  if(!xElem || !yElem || !zElem)
  {
    LOGE("parseXYZ: Missing X, Y, or Z element\n");
    return;
  }

  // Parsed inline: parseXYZ already runs under the per-file async load, so
  // extra threads per call would only oversubscribe the cores.
  std::vector<float> xs, ys, zs;
  parseValArray(xElem, xs);
  parseValArray(yElem, ys);
  parseValArray(zElem, zs);

  if(xs.size() != ys.size() || xs.size() != zs.size())
  {
    LOGE("parseXYZ: Mismatched sizes for X, Y, Z arrays\n");
    return;
  }

  points.reserve(points.size() + xs.size() * 3);
  for(size_t i = 0; i < xs.size(); ++i)
  {
    points.push_back(xs[i]);
    points.push_back(ys[i]);
    points.push_back(zs[i]);
  }
}


// Vertex key for deduplication: source point index + texcoord.
struct VertexKey
{
  int32_t pointIndex;
  float   u, v;

  VertexKey(int32_t point, float texU, float texV) noexcept
      : pointIndex(point)
      , u(texU)
      , v(texV)
  {
  }

  bool operator==(const VertexKey& other) const noexcept
  {
    return pointIndex == other.pointIndex && u == other.u && v == other.v;
  }
};

// FNV-1a over the raw bits of the key.
struct VertexKeyHash
{
  std::size_t operator()(const VertexKey& key) const noexcept
  {
    uint32_t h1 = static_cast<uint32_t>(key.pointIndex);

    uint32_t h2, h3;
    std::memcpy(&h2, &key.u, sizeof(uint32_t));
    std::memcpy(&h3, &key.v, sizeof(uint32_t));

    uint64_t hash = 14695981039346656037ULL;  // FNV offset basis

    hash ^= h1;
    hash *= 1099511628211ULL;  // FNV prime

    hash ^= h2;
    hash *= 1099511628211ULL;

    hash ^= h3;
    hash *= 1099511628211ULL;

    return static_cast<std::size_t>(hash);
  }
};

// Read SpeedTree's per-Map filename / source-filename attributes into a
// Texture record. Both attributes are optional: the loader copies whichever
// is present and leaves the other empty for the caller to handle.
static void readMapTextureAttributes(const XMLElement* mapElem, Texture& tex)
{
  const char* file = nullptr;
  mapElem->QueryStringAttribute("File", &file);
  if(file)
    tex.filename = file;

  const char* source = nullptr;
  mapElem->QueryStringAttribute("Source", &source);
  if(source)
    tex.sourceFileName = source;
}

// Reads the optional ColorR/ColorG/ColorB attributes of a SpeedTree <Map>
// element into a glm::vec3.  Each attribute is independent; a missing component
// leaves the corresponding channel of `color` untouched.
static void readMapColorRGBAttributes(XMLElement* mapElem, glm::vec3& color)
{
  const char* const names[3] = {"ColorR", "ColorG", "ColorB"};
  for(int32_t c = 0; c < 3; ++c)
  {
    const char* text = nullptr;
    mapElem->QueryStringAttribute(names[c], &text);
    if(text)
      color[c] = parseFloatAttribute(text);
  }
}

bool importXmlMaterials(XMLElement*                           materialsElem,
                        const std::string&                    filename,
                        std::unordered_map<int32_t, int32_t>& materialIdMap,
                        SpeedTreeModel&                       model)
{
  for(auto* materialElem = materialsElem->FirstChildElement("Material"); materialElem;
      materialElem       = materialElem->NextSiblingElement("Material"))
  {
    int32_t id = -1;
    materialElem->QueryIntAttribute("ID", &id);
    if(id == -1)
    {
      LOGE("Material ID not found in SpeedTree XML file: %s\n", filename.c_str());
      return false;
    }

    if(materialIdMap.find(id) != materialIdMap.end())
    {
      LOGE("Duplicate material ID %d found in SpeedTree XML file: %s\n", id, filename.c_str());
      return false;
    }

    materialIdMap[id] = int32_t(model.materials.size());
    model.materials.emplace_back();

    const char* matName = nullptr;
    materialElem->QueryStringAttribute("Name", &matName);

    int32_t twoSided = -1;
    materialElem->QueryIntAttribute("TwoSided", &twoSided);
    if(twoSided == -1)
    {
      twoSided = 0;  // single sided when the attribute is absent
    }


    // Assume leaves are the only things being two sided since branches should be roughly closed meshes
    model.materials.back().type = (twoSided == 1) ? forestgen::eMaterialLeaf : forestgen::eMaterialBark;

    for(auto* mapElem = materialElem->FirstChildElement("Map"); mapElem; mapElem = mapElem->NextSiblingElement("Map"))
    {
      const char* name = nullptr;
      mapElem->QueryStringAttribute("Name", &name);
      if(!name)
      {
        LOGW("Material map without name found in SpeedTree XML file: %s\n", filename.c_str());
        continue;
      }

      MaterialDesc& currentMat = model.materials.back();

      if(std::string("Color") == name)
      {
        readMapTextureAttributes(mapElem, currentMat.color);
        readMapColorRGBAttributes(mapElem, currentMat.solidColor);
      }
      else if(std::string("Normal") == name)
      {
        readMapTextureAttributes(mapElem, currentMat.normal);
      }
      else if(std::string("AO") == name)
      {
        readMapTextureAttributes(mapElem, currentMat.ao);
      }
      else if(std::string("Gloss") == name)
      {
        readMapTextureAttributes(mapElem, currentMat.gloss);
        const char* colorR = nullptr;
        mapElem->QueryStringAttribute("ColorR", &colorR);
        if(colorR)
          currentMat.glossValue = parseFloatAttribute(colorR);
      }
      else if(std::string("Specular") == name)
      {
        readMapTextureAttributes(mapElem, currentMat.specular);
        readMapColorRGBAttributes(mapElem, currentMat.specularColor);
      }
      else if(std::string("Roughness") == name)
      {
        readMapTextureAttributes(mapElem, currentMat.roughness);
      }
      else if(std::string("Metallic") == name)
      {
        readMapTextureAttributes(mapElem, currentMat.metallic);
      }
    }

    std::string nameNorm = normalizeString(matName ? matName : "");
    std::string texNorm = normalizeString(model.materials.back().color.filename + " " + model.materials.back().color.sourceFileName);

    bool isNeedleMaterial = (nameNorm.find("needle") != std::string::npos) || (texNorm.find("needle") != std::string::npos);
    bool isLeafMaterial = (nameNorm.find("leaf") != std::string::npos) || (texNorm.find("leaf") != std::string::npos);

    if(isNeedleMaterial)
    {
      model.materials.back().type = forestgen::eMaterialNeedle;
    }
    else if(isLeafMaterial || twoSided == 1)
    {
      model.materials.back().type = forestgen::eMaterialLeaf;
    }
  }
  return true;
}

bool importXmlMeshes(XMLElement* root, const std::string& filename, std::unordered_map<int32_t, int32_t>& meshIdMap, SpeedTreeModel& model)
{
  // Exports without a <Meshes> section define all geometry in their objects.
  auto* meshesElem = root->FirstChildElement("Meshes");
  if(!meshesElem)
    return true;


  for(auto* meshElem = meshesElem->FirstChildElement("Mesh"); meshElem; meshElem = meshElem->NextSiblingElement("Mesh"))
  {

    const char* name = nullptr;
    meshElem->QueryStringAttribute("Name", &name);


    int32_t id = -1;
    meshElem->QueryIntAttribute("ID", &id);

    if(id == -1)
    {
      LOGE("Mesh ID not found in SpeedTree XML file: %s\n", filename.c_str());
      return false;
    }

    if(meshIdMap.find(id) != meshIdMap.end())
    {
      LOGE("Duplicate mesh ID %d found in SpeedTree XML file: %s\n", id, filename.c_str());
      return false;
    }

    for(auto* lodElem = meshElem->FirstChildElement("LOD"); lodElem; lodElem = lodElem->NextSiblingElement("LOD"))
    {
      std::vector<float>   points;
      std::vector<int32_t> triangles;

      int32_t level = -1;
      lodElem->QueryIntAttribute("Level", &level);

      if(level < 0)
      {
        LOGE("Invalid LOD level %d found in SpeedTree XML file: %s\n", level, filename.c_str());
        return false;
      }
      // Only LOD 0 is instantiated; the other levels are not parsed, so a
      // malformed one cannot fail the plant.
      if(level != 0)
        continue;

      auto* verticesElem = lodElem->FirstChildElement("Vertices");
      if(!verticesElem)
      {
        LOGE("No vertices found for mesh ID %d in SpeedTree XML file: %s\n", id, filename.c_str());
        continue;
      }

      if(verticesElem)
      {
        parseXYZ(verticesElem, points);

        auto* uElem = verticesElem->FirstChildElement("TexcoordU");
        if(!uElem)
        {
          LOGE("No TexcoordU found for mesh ID %d in SpeedTree XML file: %s\n", id, filename.c_str());
          continue;
        }

        auto* vElem = verticesElem->FirstChildElement("TexcoordV");
        if(!vElem)
        {
          LOGE("No TexcoordV found for mesh ID %d in SpeedTree XML file: %s\n", id, filename.c_str());
          continue;
        }


        std::vector<float> texCoordsU;
        std::vector<float> texCoordsV;

        parseValArray(uElem, texCoordsU);
        parseValArray(vElem, texCoordsV);

        if(points.size() % 3 != 0)
        {
          LOGE("Invalid vertex coordinate count in SpeedTree XML file: %s\n", filename.c_str());
          return false;
        }


        if(texCoordsU.size() != points.size() / 3)
        {
          LOGE("TexcoordU size does not match vertex count in SpeedTree XML file: %s\n", filename.c_str());
          return false;
        }

        if(texCoordsV.size() != points.size() / 3)
        {
          LOGE("TexcoordV size does not match vertex count in SpeedTree XML file: %s\n", filename.c_str());
          return false;
        }

        auto* trianglesElem = lodElem->FirstChildElement("TriangleIndices");
        if(!trianglesElem)
        {
          LOGE("No TriangleIndices found for mesh ID %d in SpeedTree XML file: %s\n", id, filename.c_str());
          continue;
        }

        parseTriangles(trianglesElem, triangles);

        if(triangles.size() % 3 != 0)
        {
          LOGE("Invalid triangle index count in SpeedTree XML file: %s\n", filename.c_str());
          return false;
        }

        SpeedTreeXmlMesh mesh;

        if(name)
        {
          mesh.name = name;
        }

        mesh.vertexOffset = int32_t(model.vertices.size());
        mesh.indexOffset  = int32_t(model.indices.size());
        mesh.numVertices  = int32_t(points.size() / 3);
        mesh.isSkinned    = false;
        mesh.material     = -1;

        model.vertices.reserve(model.vertices.size() + points.size());
        model.vertices.insert(model.vertices.end(), points.begin(), points.end());

        model.texcoords.reserve(model.texcoords.size() + 2 * texCoordsU.size());

        for(int32_t i = 0; i < texCoordsU.size(); ++i)
        {
          model.texcoords.push_back(texCoordsU[i]);
          model.texcoords.push_back(texCoordsV[i]);
        }

        // `triangles` holds one entry per index.
        model.indices.reserve(model.indices.size() + triangles.size());
        model.triangleVertexBoneIds.reserve(model.triangleVertexBoneIds.size() + triangles.size());
        for(int32_t i = 0; i < triangles.size(); i += 3)
        {
          for(uint32_t v = 0; v < 3; v++)
          {
            if(triangles[i + v] < 0 || triangles[i + v] >= points.size() / 3)
            {
              LOGE("Invalid triangle index %d in SpeedTree XML file: %s\n", triangles[i + v], filename.c_str());
              return false;
            }
          }

          if(isDegenerateTriangle(points, triangles[i + 0], triangles[i + 1], triangles[i + 2]))
          {
            continue;
          }

          for(uint32_t v = 0; v < 3; v++)
          {
            model.indices.push_back(triangles[i + v]);
            model.triangleVertexBoneIds.push_back(-1);
          }
        }

        // The mesh spans only the indices actually appended (degenerate triangles
        // were dropped above).
        mesh.numIndices = int32_t(model.indices.size()) - mesh.indexOffset;

        // Registered only once the mesh exists, so a skipped mesh ID never
        // aliases the next mesh pushed.
        meshIdMap[id] = int32_t(model.meshes.size());
        model.meshes.push_back(mesh);
      }
    }
  }
  return true;
}

bool importXmlBones(SpeedTreeModel& splitModel, XMLElement* root, const std::string& filename, std::unordered_map<int32_t, int32_t>& boneIdMap)
{

  splitModel.bones.emplace_back();
  splitModel.bones[0].transform = identityMatrix();
  splitModel.bones[0].parent    = -1;

  auto* bonesElem = root->FirstChildElement("Bones");
  if(!bonesElem)
  {
    LOGE("Could not find SpeedTree bones node in file: %s\n", filename.c_str());
    return false;
  }


  boneIdMap[-1] = 0;

  for(auto* boneElem = bonesElem->FirstChildElement("Bone"); boneElem; boneElem = boneElem->NextSiblingElement("Bone"))
  {
    int32_t id = -1;
    boneElem->QueryIntAttribute("ID", &id);
    if(id == -1)
    {
      LOGE("Bone ID not found in SpeedTree XML file: %s\n", filename.c_str());
      return false;
    }

    if(boneIdMap.find(id) != boneIdMap.end())
    {
      LOGE("Duplicate bone ID %d found in SpeedTree XML file: %s\n", id, filename.c_str());
      return false;
    }

    int32_t parentId = -2;
    boneElem->QueryIntAttribute("ParentID", &parentId);
    if(parentId == -2)
    {
      parentId = -1;  // Default to root if not specified
    }


    BoneDesc bone = {};

    bone.transform = identityMatrix();

    if(boneIdMap.find(parentId) == boneIdMap.end())
    {
      LOGE("Parent bone ID %d not found for bone ID %d in SpeedTree XML file: %s\n", parentId, id, filename.c_str());
      return false;
    }


    bone.parent = boneIdMap[parentId];

    bone.start[0] = parseFloatAttribute(boneElem->Attribute("StartX"));
    bone.start[1] = parseFloatAttribute(boneElem->Attribute("StartY"));
    bone.start[2] = parseFloatAttribute(boneElem->Attribute("StartZ"));
    bone.end[0]   = parseFloatAttribute(boneElem->Attribute("EndX"));
    bone.end[1]   = parseFloatAttribute(boneElem->Attribute("EndY"));
    bone.end[2]   = parseFloatAttribute(boneElem->Attribute("EndZ"));

    boneIdMap[id] = int32_t(splitModel.bones.size());
    splitModel.bones.push_back(bone);
  }

  return true;
}

// Process one <LeafReferences> element: parse position / rotation / scale /
// mesh-ID / bone-ID arrays, build the per-instance transforms, and append
// each instance to model.instances under the right host mesh entry. Errors
// log + return early; the parent loop in importXmlObjects() then moves on
// to the next <Object>.
static void processLeafObject(XMLElement*                           leafReferencesElem,
                              const std::string&                    filename,
                              std::unordered_map<int32_t, int32_t>& materialIdMap,
                              SpeedTreeModel&                       model,
                              std::unordered_map<int32_t, int32_t>& meshIdMap,
                              std::unordered_map<int32_t, int32_t>& boneIdMap)
{
  int32_t materialId = -1;
  leafReferencesElem->QueryIntAttribute("Material", &materialId);
  if(materialId == -1)
  {
    LOGE("LeafReferences without Material ID found in SpeedTree XML file: %s\n", filename.c_str());
    return;
  }

  if(materialIdMap.find(materialId) == materialIdMap.end())
  {
    LOGE("Material ID %d not found in SpeedTree XML file: %s\n", materialId, filename.c_str());
    return;
  }

  std::vector<float> positionsX;
  std::vector<float> positionsY;
  std::vector<float> positionsZ;

  auto* XElem = leafReferencesElem->FirstChildElement("X");
  auto* YElem = leafReferencesElem->FirstChildElement("Y");
  auto* ZElem = leafReferencesElem->FirstChildElement("Z");

  if(!XElem || !YElem || !ZElem)
  {
    LOGE("LeafReferences without X, Y or Z elements found in SpeedTree XML file: %s\n", filename.c_str());
    return;
  }

  parseValArray(XElem, positionsX);
  parseValArray(YElem, positionsY);
  parseValArray(ZElem, positionsZ);

  if(positionsX.size() != positionsY.size() || positionsY.size() != positionsZ.size())
  {
    LOGE("LeafReferences X, Y, Z sizes do not match in SpeedTree XML file: %s\n", filename.c_str());
    return;
  }


  auto* scaleElem    = leafReferencesElem->FirstChildElement("Scale");
  auto* rotAxisXElem = leafReferencesElem->FirstChildElement("RotAxisX");
  auto* rotAxisYElem = leafReferencesElem->FirstChildElement("RotAxisY");
  auto* rotAxisZElem = leafReferencesElem->FirstChildElement("RotAxisZ");
  auto* rotAngleElem = leafReferencesElem->FirstChildElement("RotAngle");
  auto* meshIDElem   = leafReferencesElem->FirstChildElement("MeshID");
  auto* boneIDElem   = leafReferencesElem->FirstChildElement("BoneID");

  if(!scaleElem || !rotAxisXElem || !rotAxisYElem || !rotAxisZElem || !rotAngleElem || !meshIDElem || !boneIDElem)
  {
    LOGE("LeafReferences missing Scale, RotAxisX, RotAxisY, RotAxisZ, RotAngle, MeshID or BoneID in SpeedTree XML file: %s\n",
         filename.c_str());
    return;
  }

  std::vector<float> scale;
  std::vector<float> rotAxisX;
  std::vector<float> rotAxisY;
  std::vector<float> rotAxisZ;
  std::vector<float> rotAngle;

  // meshID/boneID are integer indices; they are parsed as floats because
  // parseValArray() reads float arrays, and cast to int32_t when consumed.
  std::vector<float> meshID;
  std::vector<float> boneID;

  parseValArray(scaleElem, scale);
  parseValArray(rotAxisXElem, rotAxisX);
  parseValArray(rotAxisYElem, rotAxisY);
  parseValArray(rotAxisZElem, rotAxisZ);
  parseValArray(rotAngleElem, rotAngle);
  parseValArray(meshIDElem, meshID);
  parseValArray(boneIDElem, boneID);

  if(scale.size() != positionsX.size() || scale.size() != positionsY.size() || scale.size() != positionsZ.size()
     || scale.size() != rotAxisX.size() || scale.size() != rotAxisY.size() || scale.size() != rotAxisZ.size()
     || scale.size() != rotAngle.size() || scale.size() != meshID.size() || scale.size() != boneID.size())
  {
    LOGE("LeafReferences Scale, RotAxisX, RotAxisY, RotAxisZ, RotAngle, MeshID or BoneID sizes do not match in SpeedTree XML file: %s\n",
         filename.c_str());
    return;
  }


  std::vector<glm::mat4> matrices;

  for(int32_t i = 0; i < rotAngle.size(); ++i)
  {
    glm::mat4 m = rotAngle[i] != 0.f ? axisAngleRotation(rotAngle[i], glm::vec3{rotAxisX[i], rotAxisY[i], rotAxisZ[i]}) :
                                       glm::mat4(1.f);
    m[3] = glm::vec4(positionsX[i], positionsY[i], positionsZ[i], 1.f);
    m    = glm::scale(m, glm::vec3(scale[i], scale[i], scale[i]));
    matrices.push_back(m);
  }

  for(int32_t i = 0; i < matrices.size(); ++i)
  {
    // A zero scale or a zero rotation axis with a nonzero angle (normalized to
    // NaN) would carry a singular or NaN transform into the bake and the BLAS.
    bool finite = true;
    for(int32_t c = 0; c < 4; ++c)
      for(int32_t r = 0; r < 4; ++r)
        finite = finite && std::isfinite(matrices[i][c][r]);
    if(scale[i] == 0.f || !finite)
    {
      LOGE("Leaf reference %d has a zero scale or an invalid rotation in SpeedTree XML file: %s\n", i, filename.c_str());
      continue;
    }

    // Checked before the int32_t casts, which are undefined for NaN or out-of-range values.
    if(!isInt32Value(meshID[i]))
    {
      LOGE("Mesh ID %g does not match expected type in SpeedTree XML file: %s\n", meshID[i], filename.c_str());
      continue;
    }

    if(!isInt32Value(boneID[i]))
    {
      LOGE("Bone ID %g does not match expected type in SpeedTree XML file: %s\n", boneID[i], filename.c_str());
      continue;
    }


    const auto meshIt = meshIdMap.find((int32_t)meshID[i]);
    if(meshIt == meshIdMap.end())
    {
      LOGE("Mesh ID %d not found in SpeedTree XML file: %s\n", (int32_t)meshID[i], filename.c_str());
      continue;
    }
    if(meshIt->second < 0 || meshIt->second >= (int32_t)model.meshes.size())
    {
      LOGE("Mesh ID %d maps to an out-of-range mesh in SpeedTree XML file: %s\n", (int32_t)meshID[i], filename.c_str());
      continue;
    }
    SpeedTreeXmlMesh& mesh = model.meshes[meshIt->second];

    if(boneIdMap.find(int32_t(boneID[i])) == boneIdMap.end())
    {
      LOGW("Bone ID %d not found in SpeedTree XML file: %s\n", (int32_t)boneID[i], filename.c_str());
      boneID[i] = -1;  // Force to root
    }

    if(mesh.material != -1 && mesh.material != materialIdMap[materialId])
    {
      LOGE("Mesh ID %d has conflicting material IDs in SpeedTree XML file: %s\n", (int32_t)meshID[i], filename.c_str());
      continue;
    }

    mesh.material = materialIdMap[materialId];

    // The mesh records the instance index only once the instance is actually appended.
    mesh.instances.push_back(int32_t(model.instances.size()));
    model.instances.push_back(Instance{.m = matrices[i], .mesh = meshIt->second, .boneId = boneIdMap[int32_t(boneID[i])]});
  }
}

// Process one <Object> with a <Points>+<Vertices>+<Triangles> mesh body:
// parse the per-vertex bone-IDs, geometry types, and texcoords, then walk
// the triangle index lists to build a deduplicated SpeedTreeXmlMesh whose
// triangle bone-IDs are recorded in model.triangleVertexBoneIds (consumed
// by the bone-based mesh-split phase in loadSpeedTreeXml). Errors log +
// return early; the parent loop then moves on to the next <Object>.
static void processMeshObject(XMLElement*                           objectElem,
                              XMLElement*                           pointsElem,
                              const std::string&                    filename,
                              std::unordered_map<int32_t, int32_t>& materialIdMap,
                              SpeedTreeModel&                       model,
                              std::unordered_set<int32_t>&          geometryTypes)
{
  std::vector<float> points;
  parseXYZ(pointsElem, points);

  auto* verticesElem = objectElem->FirstChildElement("Vertices");
  if(!verticesElem)
  {
    LOGE("No vertices found for object in SpeedTree XML file: %s\n", filename.c_str());
    return;
  }


  std::vector<float> boneID;
  auto*              boneIDElem = verticesElem->FirstChildElement("BoneID");
  if(!boneIDElem)
  {
    LOGE("No BoneID found for object in SpeedTree XML file: %s\n", filename.c_str());
    return;
  }
  parseValArray(boneIDElem, boneID);

  std::vector<float> geometryType;
  auto*              geometryTypeElem = verticesElem->FirstChildElement("GeometryType");
  if(!geometryTypeElem)
  {
    LOGE("No GeometryType found for object in SpeedTree XML file: %s\n", filename.c_str());
    return;
  }
  parseValArray(geometryTypeElem, geometryType);

  // GeometryType is required by the format; the values are collected but not used.
  for(float gt : geometryType)
  {
    if(!isInt32Value(gt))
    {
      LOGE("Invalid GeometryType %f found in SpeedTree XML file: %s\n", gt, filename.c_str());
      continue;
    }
    geometryTypes.insert((int32_t)gt);
  }

  std::vector<float> texCoordsU;
  std::vector<float> texCoordsV;
  auto*              uElem = verticesElem->FirstChildElement("TexcoordU");
  auto*              vElem = verticesElem->FirstChildElement("TexcoordV");
  if(!uElem || !vElem)
  {
    LOGE("No TexcoordU or TexcoordV found for object in SpeedTree XML file: %s\n", filename.c_str());
    return;
  }
  parseValArray(uElem, texCoordsU);
  parseValArray(vElem, texCoordsV);

  if(texCoordsU.size() != boneID.size() || texCoordsV.size() != boneID.size())
  {
    LOGE("TexcoordU or TexcoordV size does not match BoneID count in SpeedTree XML file: %s\n", filename.c_str());
    return;
  }

  auto* trianglesElem = objectElem->FirstChildElement("Triangles");
  if(!trianglesElem)
  {
    LOGE("No Triangles found for object in SpeedTree XML file: %s\n", filename.c_str());
    return;
  }


  int32_t material_id = -1;
  trianglesElem->QueryIntAttribute("Material", &material_id);
  if(material_id == -1)
  {
    LOGE("Triangles without Material ID found in SpeedTree XML file: %s\n", filename.c_str());
    return;
  }

  if(materialIdMap.find(material_id) == materialIdMap.end())
  {
    LOGE("Material ID %d not found in SpeedTree XML file: %s\n", material_id, filename.c_str());
    return;
  }

  auto* pointIndicesElem = trianglesElem->FirstChildElement("PointIndices");
  if(!pointIndicesElem)
  {
    LOGE("No PointIndices found for object in SpeedTree XML file: %s\n", filename.c_str());
    return;
  }


  auto* vertexIndicesElem = trianglesElem->FirstChildElement("VertexIndices");
  if(!vertexIndicesElem)
  {
    LOGE("No VertexIndices found for object in SpeedTree XML file: %s\n", filename.c_str());
    return;
  }

  std::vector<int32_t> trianglePoints;
  std::vector<int32_t> triangleVertices;

  parseTriangles(pointIndicesElem, trianglePoints);
  parseTriangles(vertexIndicesElem, triangleVertices);

  if(trianglePoints.size() != triangleVertices.size())
  {
    LOGE("Triangle points and vertices size mismatch in SpeedTree XML file: %s\n", filename.c_str());
    return;
  }

  if(trianglePoints.size() % 3 != 0)
  {
    LOGE("Triangle points size is not a multiple of 3 in SpeedTree XML file: %s\n", filename.c_str());
    return;
  }

  SpeedTreeXmlMesh mesh;
  mesh.instances.push_back(int32_t(model.instances.size()));

  model.instances.push_back({.m = identityMatrix(), .mesh = int32_t(model.meshes.size()), .boneId = -1});


  mesh.vertexOffset = int32_t(model.vertices.size());
  mesh.indexOffset  = int32_t(model.indices.size());
  mesh.numVertices  = 0;
  mesh.isSkinned    = true;
  mesh.material     = materialIdMap[material_id];

  std::unordered_map<VertexKey, int32_t, VertexKeyHash> remap;

  // A damaged array fails every corner: report the first few per object.
  uint32_t   cornerErrors = 0;
  const auto reportCorner = [&]() {
    if(++cornerErrors == 4)
      LOGE("Further invalid triangle corners of this object are not reported (SpeedTree XML file: %s)\n", filename.c_str());
    return cornerErrors < 4;
  };
  for(int32_t j = 0; j < int32_t(trianglePoints.size()); j += 3)
  {
    // Every index and bone ID of the triangle is checked before anything reads
    // through it, and a bad corner drops the whole triangle, so the mesh only
    // ever holds whole triangles.
    bool cornersValid = true;
    for(int32_t k = 0; k < 3; ++k)
    {
      const int32_t i = j + k;
      if(trianglePoints[i] < 0 || size_t(trianglePoints[i]) >= points.size() / 3)
      {
        if(reportCorner())
          LOGE("Invalid triangle point index %d in SpeedTree XML file: %s\n", trianglePoints[i], filename.c_str());
        cornersValid = false;
      }
      if(triangleVertices[i] < 0 || size_t(triangleVertices[i]) >= boneID.size()
         || size_t(triangleVertices[i]) >= texCoordsU.size() || size_t(triangleVertices[i]) >= texCoordsV.size())
      {
        if(reportCorner())
          LOGE("Invalid triangle vertex index %d in SpeedTree XML file: %s\n", triangleVertices[i], filename.c_str());
        cornersValid = false;
        continue;
      }
      // Integer IDs >= -1 (-1: no bone); also keeps the int32_t casts below defined.
      const float boneId = boneID[triangleVertices[i]];
      if(!isInt32Value(boneId) || boneId < -1.f)
      {
        if(reportCorner())
          LOGE("Invalid bone ID %g for triangle vertex %d in SpeedTree XML file: %s\n", boneId, triangleVertices[i],
               filename.c_str());
        cornersValid = false;
      }
    }
    if(!cornersValid)
      continue;

    if(isDegenerateTriangle(points, trianglePoints[j + 0], trianglePoints[j + 1], trianglePoints[j + 2]))
    {
      continue;
    }

    for(int32_t k = 0; k < 3; ++k)
    {
      const int32_t i = j + k;

      // Split according to texcoords
      const float u = texCoordsU[triangleVertices[i]];
      const float v = texCoordsV[triangleVertices[i]];

      const VertexKey key(trianglePoints[i], u, v);
      const auto      it = remap.find(key);

      if(it != remap.end())
        model.indices.push_back(it->second);
      else
      {
        if(model.vertices.size() % 3 != 0)
        {
          LOGE("Invalid vertex coordinate count in SpeedTree XML file: %s\n", filename.c_str());
          continue;
        }


        const int32_t index = int32_t((model.vertices.size() - mesh.vertexOffset) / 3);

        if(model.texcoords.size() / 2 != model.vertices.size() / 3)
        {
          LOGE("Invalid texcoord count in SpeedTree XML file: %s\n", filename.c_str());
          continue;
        }

        model.vertices.push_back(points[trianglePoints[i] * 3 + 0]);
        model.vertices.push_back(points[trianglePoints[i] * 3 + 1]);
        model.vertices.push_back(points[trianglePoints[i] * 3 + 2]);
        model.texcoords.push_back(u);
        model.texcoords.push_back(v);
        model.indices.push_back(index);
        remap[key] = index;
        mesh.numVertices++;
      }

      model.triangleVertexBoneIds.push_back((int32_t)boneID[triangleVertices[i]]);
    }
  }

  // Degenerate/invalid triangles were dropped above, so the mesh spans only the
  // indices actually appended, not the pre-cull triangle-index count.
  mesh.numIndices = int32_t(model.indices.size()) - mesh.indexOffset;

  model.meshes.push_back(mesh);
}

// Iterates the <Objects> XML node and dispatches each <Object> to the
// right per-object helper. Pure orchestration; all per-object error
// handling lives in the helpers and is treated as "skip this Object".
bool importXmlObjects(XMLElement*                           root,
                      const std::string&                    filename,
                      std::unordered_map<int32_t, int32_t>& materialIdMap,
                      SpeedTreeModel&                       model,
                      std::unordered_map<int32_t, int32_t>& meshIdMap,
                      std::unordered_map<int32_t, int32_t>& boneIdMap,
                      std::unordered_set<int32_t>&          geometryTypes)
{
  auto* objectsElem = root->FirstChildElement("Objects");
  if(!objectsElem)
  {
    LOGE("Could not find SpeedTree objects node in file: %s\n", filename.c_str());
    return false;
  }

  for(auto* objectElem = objectsElem->FirstChildElement("Object"); objectElem; objectElem = objectElem->NextSiblingElement("Object"))
  {
    auto* leafReferencesElem = objectElem->FirstChildElement("LeafReferences");
    auto* pointsElem         = objectElem->FirstChildElement("Points");

    if(leafReferencesElem)
      processLeafObject(leafReferencesElem, filename, materialIdMap, model, meshIdMap, boneIdMap);
    else if(pointsElem)
      processMeshObject(objectElem, pointsElem, filename, materialIdMap, model, geometryTypes);
  }
  return true;
}

// File-loading phase: open the SpeedTree .xml file and locate its root
// <SpeedTreeRaw> node. The XMLDocument lifetime stays with the caller so
// the returned root pointer remains valid for the rest of loadSpeedTreeXml.
// `unreadable` tells a file that could not be opened or read from one that
// does not parse.
static bool openSpeedTreeXmlDocument(const std::string& filename, tinyxml2::XMLDocument& doc, XMLElement*& root, bool& unreadable)
{
  const tinyxml2::XMLError loadResult = doc.LoadFile(filename.c_str());
  if(loadResult != tinyxml2::XML_SUCCESS)
  {
    unreadable = loadResult == tinyxml2::XML_ERROR_FILE_NOT_FOUND || loadResult == tinyxml2::XML_ERROR_FILE_COULD_NOT_BE_OPENED
                 || loadResult == tinyxml2::XML_ERROR_FILE_READ_ERROR;
    LOGE("Could not %s SpeedTree XML file: %s\n", unreadable ? "read" : "parse", filename.c_str());
    return false;
  }

  root = doc.FirstChildElement("SpeedTreeRaw");
  if(!root)
  {
    LOGE("Could not find SpeedTree root node in file: %s\n", filename.c_str());
    return false;
  }
  return true;
}

// Model-validation phase: confirm that bone weights stayed in sync with the
// triangle index buffer, and that every skinned mesh has at most 2 unique
// bones per triangle (a content check on the export; the bone-based split
// below handles 3). Returns false (with logged error) on the first violation.
static bool validateSkinnedMeshBones(const SpeedTreeModel& model, const std::string& filename)
{
  if(model.indices.size() != model.triangleVertexBoneIds.size())
  {
    LOGE("Indices and triangle vertex bone IDs size mismatch in SpeedTree XML file: %s\n", filename.c_str());
    return false;
  }

  for(const SpeedTreeXmlMesh& mesh : model.meshes)
  {
    if(!mesh.isSkinned)
      continue;
    if(mesh.numIndices % 3 != 0)
    {
      LOGE("Mesh %d holds a partial triangle in SpeedTree XML file: %s\n", int32_t(&mesh - &model.meshes[0]), filename.c_str());
      return false;
    }

    std::vector<std::vector<int32_t>> triangleBones(mesh.numIndices / 3);
    size_t                            maxUniqueTriangleBones = 0;
    for(size_t i = 0; i < mesh.numIndices / 3; ++i)
    {
      triangleBones[i].reserve(3);
    }

    for(size_t i = 0; i < mesh.numIndices; ++i)
    {
      const int32_t boneId      = model.triangleVertexBoneIds[mesh.indexOffset + i];
      const int32_t triangleIdx = int32_t(i / 3);

      if(std::find(triangleBones[triangleIdx].begin(), triangleBones[triangleIdx].end(), boneId)
         == triangleBones[triangleIdx].end())
      {
        triangleBones[triangleIdx].push_back(boneId);
        maxUniqueTriangleBones = std::max(maxUniqueTriangleBones, triangleBones[triangleIdx].size());
      }
    }

    if(maxUniqueTriangleBones > 2)
    {
      LOGE("Mesh %d has more than 2 unique bones per triangle in SpeedTree XML file: %s\n",
           int32_t(&mesh - &model.meshes[0]), filename.c_str());
      return false;
    }
  }
  return true;
}

// Copies one source vertex of `inMesh` (position + texcoord) into `splitModel`
// the first time `sourceVertex` is seen, and appends its remapped index.
static void appendRemappedVertex(const SpeedTreeModel&                 model,
                                 const SpeedTreeXmlMesh&               inMesh,
                                 int32_t                               sourceVertex,
                                 std::unordered_map<int32_t, int32_t>& remap,
                                 SpeedTreeModel&                       splitModel,
                                 SpeedTreeXmlMesh&                     mesh)
{
  if(remap.find(sourceVertex) == remap.end())
  {
    remap[sourceVertex] = int32_t((splitModel.vertices.size() - mesh.vertexOffset) / 3);
    splitModel.vertices.push_back(model.vertices[inMesh.vertexOffset + sourceVertex * 3 + 0]);
    splitModel.vertices.push_back(model.vertices[inMesh.vertexOffset + sourceVertex * 3 + 1]);
    splitModel.vertices.push_back(model.vertices[inMesh.vertexOffset + sourceVertex * 3 + 2]);
    splitModel.texcoords.push_back(model.texcoords[(inMesh.vertexOffset / 3) * 2 + sourceVertex * 2 + 0]);
    splitModel.texcoords.push_back(model.texcoords[(inMesh.vertexOffset / 3) * 2 + sourceVertex * 2 + 1]);
    mesh.numVertices++;
  }

  splitModel.indices.push_back(remap[sourceVertex]);
}

// Bone-based mesh-split phase: produce `splitModel` from `model` by
// splitting each skinned mesh into per-bone submeshes (every resulting
// submesh has exactly one bone, which the renderer requires; a triangle
// whose corners belong to two or three bones goes into each of their
// submeshes) and copying unskinned meshes verbatim. Vertex / texcoord arrays are
// remapped into the splitModel layout. Reads boneIdMap to translate raw
// SpeedTree bone IDs into the dense splitModel.bones index space.
static bool splitMeshesByBoneId(const SpeedTreeModel&                       model,
                                SpeedTreeModel&                             splitModel,
                                const std::unordered_map<int32_t, int32_t>& boneIdMap,
                                const std::string&                          filename)
{
  splitModel.materials = model.materials;

  // Split according to bone ID
  for(const SpeedTreeXmlMesh& inMesh : model.meshes)
  {
    if(inMesh.instances.empty())
      continue;  // A mesh no object instantiates contributes nothing.

    if(inMesh.numIndices == 0)
    {
      LOGW("Mesh %d has no valid triangle; skipped in SpeedTree XML file: %s\n", int32_t(&inMesh - &model.meshes[0]),
           filename.c_str());
      continue;
    }
    if(inMesh.numIndices % 3 != 0 || inMesh.numIndices < 0)
    {
      LOGE("Mesh %d has invalid number of indices (%d) in SpeedTree XML file: %s\n",
           int32_t(&inMesh - &model.meshes[0]), inMesh.numIndices, filename.c_str());
      return false;
    }

    if(inMesh.isSkinned)
    {
      std::unordered_map<int32_t, std::vector<int32_t>> boneIdToSubmesh;
      boneIdToSubmesh.reserve(32);

      for(size_t i = 0; i < inMesh.numIndices; i += 3)
      {
        // Bones missing from <Bones> map to the root (-1) before the
        // deduplication, so two of them do not emit the triangle twice.
        int32_t triangleBones[3];
        for(int32_t k = 0; k < 3; ++k)
        {
          const int32_t boneId = model.triangleVertexBoneIds[inMesh.indexOffset + i + k];
          triangleBones[k]     = boneIdMap.find(boneId) != boneIdMap.end() ? boneId : -1;
        }

        // Deduplicate the (at most 3) bones of this triangle.
        int32_t uniqueBones[3];
        int32_t numUnique = 0;

        for(int32_t k = 0; k < 3; ++k)
        {
          bool found = false;
          for(int32_t l = 0; l < numUnique; ++l)
          {
            if(uniqueBones[l] == triangleBones[k])
            {
              found = true;
              break;
            }
          }
          if(!found)
          {
            uniqueBones[numUnique++] = triangleBones[k];
          }
        }

        for(int32_t k = 0; k < numUnique; ++k)
        {
          // No reserve per bone: a mesh skinned to many bones would reserve
          // its whole index count once per bone.
          std::vector<int32_t>& submeshIndices = boneIdToSubmesh[uniqueBones[k]];
          submeshIndices.push_back(model.indices[inMesh.indexOffset + i + 0]);
          submeshIndices.push_back(model.indices[inMesh.indexOffset + i + 1]);
          submeshIndices.push_back(model.indices[inMesh.indexOffset + i + 2]);
        }
      }

      for(const auto& [boneId, indices] : boneIdToSubmesh)
      {
        SpeedTreeXmlMesh mesh;
        mesh.name         = inMesh.name;
        mesh.vertexOffset = int32_t(splitModel.vertices.size());
        mesh.numVertices  = 0;

        mesh.indexOffset = int32_t(splitModel.indices.size());
        mesh.numIndices  = int32_t(indices.size());

        mesh.material = inMesh.material;

        std::unordered_map<int32_t, int32_t> remap;

        for(size_t j = 0; j < indices.size(); ++j)
        {
          appendRemappedVertex(model, inMesh, indices[j], remap, splitModel, mesh);
        }

        for(size_t j = 0; j < inMesh.instances.size(); ++j)
        {
          Instance instance;

          instance.m    = model.instances[inMesh.instances[j]].m;
          instance.mesh = int32_t(splitModel.meshes.size());

          if(boneIdMap.find(boneId) == boneIdMap.end())
          {
            LOGE("Bone ID %d not found in SpeedTree XML file: %s\n", boneId, filename.c_str());
            continue;
          }


          instance.boneId = boneIdMap.at(boneId);

          mesh.instances.push_back(int32_t(splitModel.instances.size()));
          splitModel.instances.push_back(instance);
        }

        splitModel.meshes.push_back(mesh);
      }
    }
    else
    {
      SpeedTreeXmlMesh mesh;
      mesh.name         = inMesh.name;
      mesh.vertexOffset = int32_t(splitModel.vertices.size());
      mesh.numVertices  = 0;

      mesh.indexOffset = int32_t(splitModel.indices.size());
      mesh.numIndices  = inMesh.numIndices;

      mesh.material = inMesh.material;

      std::unordered_map<int32_t, int32_t> remap;

      for(int32_t j = 0; j < inMesh.numIndices; ++j)
      {
        appendRemappedVertex(model, inMesh, int32_t(model.indices[inMesh.indexOffset + j]), remap, splitModel, mesh);
      }

      for(int32_t j = 0; j < inMesh.instances.size(); ++j)
      {
        Instance instance = model.instances[inMesh.instances[j]];
        instance.mesh     = int32_t(splitModel.meshes.size());
        mesh.instances.push_back(int32_t(splitModel.instances.size()));
        splitModel.instances.push_back(instance);
      }

      splitModel.meshes.push_back(mesh);
    }
  }
  return true;
}

// Top-level orchestrator: load the SpeedTree .xml, run each per-section
// importer, validate the resulting model, and split skinned meshes by
// bone-ID into the caller's `splitModel`. All non-trivial logic lives in
// the helpers above. `unreadable` is set when the file could not be opened or
// read; every other failure is about its content.
bool loadSpeedTreeXml(const std::string& filename, SpeedTreeModel& splitModel, bool& unreadable)
{
  SpeedTreeModel model;

  tinyxml2::XMLDocument doc;
  XMLElement*           root = nullptr;
  if(!openSpeedTreeXmlDocument(filename, doc, root, unreadable))
    return false;

  auto* materialsElem = root->FirstChildElement("Materials");
  if(!materialsElem)
  {
    LOGE("Could not find SpeedTree materials node in file: %s\n", filename.c_str());
    return false;
  }

  std::unordered_map<int32_t, int32_t> materialIdMap;
  if(!importXmlMaterials(materialsElem, filename, materialIdMap, model))
    return false;

  // Many SpeedTree exports omit the meshes section, which importXmlMeshes
  // accepts; model.meshes then stays empty until the objects fill it in.
  std::unordered_map<int32_t, int32_t> meshIdMap;
  if(!importXmlMeshes(root, filename, meshIdMap, model))
    return false;

  std::unordered_map<int32_t, int32_t> boneIdMap;
  if(!importXmlBones(splitModel, root, filename, boneIdMap))
    return false;

  std::unordered_set<int32_t> geometryTypes;
  if(!importXmlObjects(root, filename, materialIdMap, model, meshIdMap, boneIdMap, geometryTypes))
    return false;

  if(!validateSkinnedMeshBones(model, filename))
    return false;

  if(!splitMeshesByBoneId(model, splitModel, boneIdMap, filename))
    return false;

  // Every object skipped (missing material, no valid triangle): the plant would
  // have no geometry and an empty bounding box.
  if(splitModel.instances.empty())
  {
    LOGE("No usable object in SpeedTree XML file: %s\n", filename.c_str());
    return false;
  }
  return true;
}


void importSkeleton(Plant& plant, SpeedTreeModel& xmlModel)
{
  plant.skeletons[0].bones.resize(xmlModel.bones.size());
  plant.skeletons[0].rootIndex            = 0;
  plant.skeletons[0].bones[0].parentIndex = ~0u;

  for(size_t i = 0; i < xmlModel.bones.size(); i++)
  {
    plant.skeletons[0].bones[i].transform = xmlModel.bones[i].transform;


    plant.skeletons[0].bones[i].parentIndex = xmlModel.bones[i].parent;
    plant.skeletons[0].bones[i].transform[3] =
        glm::vec4{xmlModel.bones[i].start[0], xmlModel.bones[i].start[1], xmlModel.bones[i].start[2], 1.0f};
    if(xmlModel.bones[i].parent > -1)
    {
      plant.skeletons[0].bones[i].transform[3] -=
          glm::vec4{xmlModel.bones[xmlModel.bones[i].parent].start[0], xmlModel.bones[xmlModel.bones[i].parent].start[1],
                    xmlModel.bones[xmlModel.bones[i].parent].start[2], 0.0f};
    }
  }

  // Children in ascending bone order, one pass over the bones.
  for(size_t j = 0; j < xmlModel.bones.size(); j++)
  {
    const int32_t parent = xmlModel.bones[j].parent;
    if(parent >= 0 && size_t(parent) < xmlModel.bones.size())
      plant.skeletons[0].bones[parent].childrenIndices.push_back(uint32_t(j));
  }


  for(size_t i = 0; i < plant.skeletons[0].bones.size(); i++)
  {
    uint32_t parentIndex = plant.skeletons[0].bones[i].parentIndex;
    while(parentIndex != ~0u)
    {
      plant.skeletons[0].bones[i].depth++;
      parentIndex = plant.skeletons[0].bones[parentIndex].parentIndex;
    }
  }
}

void importMeshes(Forest&                                                                 forest,
                  SpeedTreeModel&                                                         xmlModel,
                  std::unordered_map<std::string, std::pair<uint32_t, SpeedTreeXmlMesh>>& meshNameMap,
                  std::unordered_map<uint32_t, std::pair<uint32_t, SpeedTreeXmlMesh>>&    meshRemap)
{

  for(size_t i = 0; i < xmlModel.meshes.size(); i++)
  {
    const SpeedTreeXmlMesh& mesh = xmlModel.meshes[i];

    auto it = meshNameMap.find(mesh.name);
    if(forest.createInfo.shareMeshesBetweenAssets && !mesh.name.empty() && it != meshNameMap.end())
    {
      uint32_t storedTriangles = uint32_t(forest.geometries[it->second.first].triangles.size());
      uint32_t storedVertices  = uint32_t(forest.geometries[it->second.first].vertices.size());

      if(mesh.numIndices == 3 * storedTriangles && mesh.numVertices == storedVertices)
      {
        // Remap to shared geometry but keep current plant's mesh for material index (material order can differ between plants)
        meshRemap[uint32_t(i)] = {it->second.first, mesh};
        continue;
      }
      else
      {
        LOGW("Found duplicate mesh name %s with inconsistent vertex/index counts (t=%d, v=%d) != (t=%d, v=%d)\n",
             mesh.name.c_str(), storedTriangles, storedVertices, mesh.numIndices / 3, mesh.numVertices);
      }
    }


    if(mesh.numIndices < 3 || mesh.numVertices <= 0)
    {
      LOGE("No triangles or vertices found in mesh %zu in SpeedTree XML file.\n", i);
      continue;
    }

    if(!mesh.name.empty())
    {
      meshNameMap[mesh.name] = {uint32_t(forest.geometries.size()), mesh};
    }
    meshRemap[uint32_t(i)] = {uint32_t(forest.geometries.size()), mesh};


    forestgen::PlantElementGeometry& geo = forest.geometries.emplace_back();


    geo.vertices.resize(mesh.numVertices);
    geo.triangles.resize(mesh.numIndices / 3);

    geo.aabbMax     = glm::vec3(-FLT_MAX);
    geo.aabbMin     = glm::vec3(FLT_MAX);
    geo.geometryLod = 0;

    // SpeedTree XML import assigns each mesh to the skeleton stored on the
    // unique plant being built; bones attach to whole meshes, never to vertices.
    geo.skeletonIndex = uint32_t(forest.uniquePlants.size() - 1);

    for(size_t j = 0; j < mesh.numVertices; ++j)
    {
      geo.vertices[j].position.x = xmlModel.vertices[mesh.vertexOffset + j * 3 + 0];
      geo.vertices[j].position.y = xmlModel.vertices[mesh.vertexOffset + j * 3 + 1];
      geo.vertices[j].position.z = xmlModel.vertices[mesh.vertexOffset + j * 3 + 2];
      geo.aabbMax                = glm::max(geo.aabbMax, geo.vertices[j].position);
      geo.aabbMin                = glm::min(geo.aabbMin, geo.vertices[j].position);
      geo.vertices[j].texCoord.x = xmlModel.texcoords[(mesh.vertexOffset / 3) * 2 + j * 2 + 0];
      geo.vertices[j].texCoord.y = 1.f - xmlModel.texcoords[(mesh.vertexOffset / 3) * 2 + j * 2 + 1];
    }
    for(size_t j = 0; j < mesh.numIndices; j += 3)
    {
      glm::uvec3& triangle = geo.triangles[j / 3];
      triangle[0]          = xmlModel.indices[mesh.indexOffset + j + 0];
      triangle[1]          = xmlModel.indices[mesh.indexOffset + j + 1];
      triangle[2]          = xmlModel.indices[mesh.indexOffset + j + 2];
    }


    // SpeedTree XML stores positions, UVs, indices and bones but no normals, so
    // the shading normals are derived from the topology here.  Deriving them
    // naively creases every branch and trunk lengthwise: a tube UV wrap has a
    // seam, the two vertices at that seam sit at the same position but must
    // stay split (u=0 vs u=1), and each only sees the faces on its own side.
    // computeSmoothNormalsUnified reconciles that pair.  It runs on the
    // full-precision vectors because compress_unit_vec below is a lossy
    // octahedral encode -- unifying afterwards would mean decoding, averaging
    // and re-encoding, adding error for no reason.
    std::vector<glm::vec3> normals(geo.vertices.size());
    forestgen::computeSmoothNormalsUnified(&geo.vertices[0].position, sizeof(geo.vertices[0]), geo.triangles.data(),
                                           geo.triangles.size(), normals.data(), normals.size());

    for(size_t k = 0; k < geo.vertices.size(); k++)
    {
      geo.vertices[k].octantNormal = scene::compress_unit_vec(normals[k]);
    }
  }
}


// Bind a Forest::materialTextures entry to a glTF texture slot. The slot
// index is the position the new path will occupy after the push_back, so
// the order of read-then-push matters: callers rely on the index pointing
// at the path they pass in.
static void assignForestTextureSlot(Forest& forest, nvpro_shaders::GltfTextureInfo& slot, const std::string& path)
{
  slot.index    = int32_t(forest.materialTextures.size());
  slot.texCoord = 0;
  forest.materialTextures.push_back(path);
}

// Warns about a referenced map that no lookup found.
static void warnTextureNotFound(const char* kind, const Texture& tex)
{
  if(!tex.filename.empty() || !tex.sourceFileName.empty())
    LOGW("Could not find %s texture File = %s, Source = %s\n", kind, tex.filename.c_str(), tex.sourceFileName.c_str());
}

// A file name from the XML (UTF-8) in the native narrow form of the folder
// path it is joined onto; "" with a warning for a name outside the system
// code page.
static std::string nativeFileName(const std::string& utf8)
{
  const std::filesystem::path path = nvutils::pathFromUtf8(utf8);
  try
  {
    return path.string();
  }
  catch(const std::system_error&)
  {
    LOGW("Texture name '%s' is outside the system code page; ignored\n", utf8.c_str());
    return {};
  }
}

// SpeedTree's <Map> tags carry both an explicit file name (`tex.filename`) and
// a hint to the original DCC source path (`tex.sourceFileName`).  Both are
// resolved against the asset folder, optionally with a SpeedTree suffix
// convention applied (e.g. _D for diffuse, _NAR for normal).
static std::string findSpeedTreeTextureFile(const std::string& folderPath,
                                            const Texture&     tex,
                                            const std::string& suffixToAdd     = "",
                                            const std::string& suffixToRemove  = "",
                                            bool               allowFuzzyMatch = true)
{
  const std::string fileName = nativeFileName(tex.filename);
  if(!fileName.empty())
  {
    std::string path = findTextureFile(folderPath + "/" + fileName, suffixToAdd, suffixToRemove, allowFuzzyMatch);
    if(!path.empty())
      return path;
  }
  const std::string srcName = nativeFileName(getFileName(tex.sourceFileName));
  if(!srcName.empty())
  {
    std::string path = findTextureFile(folderPath + "/" + srcName, suffixToAdd, suffixToRemove, allowFuzzyMatch);
    if(!path.empty())
      return path;
  }
  return {};
}

void importMaterials(Forest& forest, SpeedTreeModel& xmlModel, const std::string& folderPath, uint32_t& materialOffset)
{

  materialOffset = uint32_t(forest.materials.size());
  for(size_t i = 0; i < xmlModel.materials.size(); i++)
  {
    const MaterialDesc&  mat      = xmlModel.materials[i];
    forestgen::Material& material = forest.materials.emplace_back();

    material.type                        = mat.type;
    material.material                    = nvpro_shaders::defaultGltfMaterial();
    material.material.pbrBaseColorFactor = glm::vec4(mat.solidColor, 1.f);
    material.material.pbrMetallicFactor  = mat.glossValue;
    float specLuminance = 0.2126f * mat.specularColor.x + 0.7152f * mat.specularColor.y + 0.0722f * mat.specularColor.z;
    material.material.pbrRoughnessFactor = 1.f - std::sqrt(std::clamp(specLuminance, 0.f, 1.f));

    // Base color texture
    std::string baseColorPath = findSpeedTreeTextureFile(folderPath, mat.color, "_D");
    if(baseColorPath.empty() && !mat.color.sourceFileName.empty())
      baseColorPath = findSpeedTreeTextureFile(folderPath, mat.color);
    if(!baseColorPath.empty())
      assignForestTextureSlot(forest, material.material.pbrBaseColorTexture, baseColorPath);
    else
      warnTextureNotFound("base color", mat.color);

    // Normal texture: prefer explicit Normal map, else derive the SpeedTree
    // "<color stem minus _n>_NAR" name. The fuzzy pre-pass stays off here: it
    // would return the color file itself and bind the albedo as a normal map.
    // The other maps are found by their exact names only: a fuzzy match would
    // bind a sibling of another type (an AO or color map as the normal map).
    std::string normalPath = findSpeedTreeTextureFile(folderPath, mat.normal, "", "", /*allowFuzzyMatch=*/false);
    if(normalPath.empty() && !mat.color.filename.empty())
    {
      const std::string colorFileName = nativeFileName(mat.color.filename);
      if(!colorFileName.empty())
        normalPath = findTextureFile(folderPath + "/" + colorFileName, "_NAR", "_n", /*allowFuzzyMatch=*/false);
    }
    if(!normalPath.empty())
      assignForestTextureSlot(forest, material.material.normalTexture, normalPath);
    else
      warnTextureNotFound("normal", mat.normal);

    // Ambient occlusion texture
    std::string aoPath = findSpeedTreeTextureFile(folderPath, mat.ao, "", "", /*allowFuzzyMatch=*/false);
    if(!aoPath.empty())
      assignForestTextureSlot(forest, material.material.occlusionTexture, aoPath);
    else
      warnTextureNotFound("ambient occlusion", mat.ao);

    // Metallic-roughness: SpeedTree's Roughness map is an ORM or ORS pack with
    // roughness in G, as glTF reads the slot; a Metallic map is the same ORM file
    // with metallic in B (an ORS holds specular there, so metallic stays 0).
    std::string roughnessPath = findSpeedTreeTextureFile(folderPath, mat.roughness, "", "", /*allowFuzzyMatch=*/false);
    if(!roughnessPath.empty())
    {
      assignForestTextureSlot(forest, material.material.pbrMetallicRoughnessTexture, roughnessPath);
      material.material.pbrRoughnessFactor = 1.f;
      std::string metallicPath;
      if(!mat.metallic.filename.empty() || !mat.metallic.sourceFileName.empty())
      {
        metallicPath = findSpeedTreeTextureFile(folderPath, mat.metallic, "", "", /*allowFuzzyMatch=*/false);
        if(metallicPath.empty())
          warnTextureNotFound("metallic", mat.metallic);
      }
      if(!metallicPath.empty() && metallicPath != roughnessPath)
        LOGW("Metallic map %s is not the Roughness map %s; metallic taken as 0\n", metallicPath.c_str(), roughnessPath.c_str());
      material.material.pbrMetallicFactor = (!metallicPath.empty() && metallicPath == roughnessPath) ? 1.f : 0.f;
    }
    else
    {
      warnTextureNotFound("roughness", mat.roughness);

      // Without a Roughness map, a Gloss or Specular map takes the slot.
      std::string glossPath = findSpeedTreeTextureFile(folderPath, mat.gloss, "", "", /*allowFuzzyMatch=*/false);
      if(!glossPath.empty())
        assignForestTextureSlot(forest, material.material.pbrMetallicRoughnessTexture, glossPath);
      else
        warnTextureNotFound("gloss", mat.gloss);

      std::string specularPath = findSpeedTreeTextureFile(folderPath, mat.specular, "", "", /*allowFuzzyMatch=*/false);
      if(!specularPath.empty())
        assignForestTextureSlot(forest, material.material.pbrMetallicRoughnessTexture, specularPath);
      else
        warnTextureNotFound("specular", mat.specular);
    }
  }
}


void importInstances(Forest&                                                                    forest,
                     Plant&                                                                     plant,
                     SpeedTreeModel&                                                            xmlModel,
                     uint32_t                                                                   materialOffset,
                     uint32_t                                                                   uniquePlantIndex,
                     const std::unordered_map<uint32_t, std::pair<uint32_t, SpeedTreeXmlMesh>>& meshRemap)
{

  plant.lods[0].elementIndices.reserve(xmlModel.instances.size());
  for(size_t i = 0; i < xmlModel.instances.size(); i++)
  {
    const Instance& instance = xmlModel.instances[i];
    // Skip instances whose mesh was not imported.
    const auto meshIt = meshRemap.find(uint32_t(instance.mesh));
    if(meshIt == meshRemap.end())
      continue;
    uint32_t                meshIndex = meshIt->second.first;
    const SpeedTreeXmlMesh& mesh      = meshIt->second.second;

    plant.lods[0].elementIndices.push_back(uint32_t(forest.elements.size()));
    forestgen::PlantElement& inst = forest.elements.emplace_back();
    for(size_t li = 0; li < PLANT_GEOMETRY_LODS; ++li)
      inst.geometryIndex[li] = meshIndex;
    inst.boneWeights.resize(1);
    inst.boneWeights[0].boneIndex = instance.boneId;
    inst.boneWeights[0].weight    = 1.0f;
    inst.transform                = instance.m;
    inst.lod                      = 0;
    inst.branchLevel              = 0;
    inst.materialIndex            = materialOffset + mesh.material;
    inst.uniquePlantIndex         = uniquePlantIndex;
    // In SpeedTree assets the leaf twigs are instantiated, while the vertices of the branches themselves are
    // directly represented in the full plant space, with identity transform
    inst.type = (inst.transform != glm::mat4(1)) ? forestgen::eLeafTwig : forestgen::eBranch;

    if(plant.type == eGroundCover)
    {
      inst.type = forestgen::eLeafTwig;
    }
  }

  plant.aabbMin = glm::vec3(FLT_MAX);
  plant.aabbMax = glm::vec3(-FLT_MAX);
  for(size_t i = 0; i < plant.lods[0].elementIndices.size(); i++)
  {
    uint32_t geometryIndex = forest.elements[plant.lods[0].elementIndices[i]].geometryIndex[0];
    if(geometryIndex >= forest.geometries.size())
    {
      LOGE("Invalid geometry index %u in instance %zu in SpeedTree XML file.\n", geometryIndex, i);
      continue;
    }
    const glm::mat4& xform  = forest.elements[plant.lods[0].elementIndices[i]].transform;
    const glm::vec3& geoMin = forest.geometries[geometryIndex].aabbMin;
    const glm::vec3& geoMax = forest.geometries[geometryIndex].aabbMax;
    for(int32_t c = 0; c < 8; ++c)
    {
      glm::vec3 corner((c & 1) ? geoMax.x : geoMin.x, (c & 2) ? geoMax.y : geoMin.y, (c & 4) ? geoMax.z : geoMin.z);
      glm::vec3 transformed = glm::vec3(xform * glm::vec4(corner, 1.f));
      plant.aabbMin         = glm::min(plant.aabbMin, transformed);
      plant.aabbMax         = glm::max(plant.aabbMax, transformed);
    }
  }
}

bool containsIgnoreCase(const std::string& str, const std::string& substr)
{
  return std::search(str.begin(), str.end(), substr.begin(), substr.end(),
                     [](char a, char b) {
                       return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
                     })
         != str.end();
}


forestgen::PlantType inferPlantType(const std::string& filename)
{
  if(containsIgnoreCase(filename, "groundcover"))
  {
    return forestgen::eGroundCover;
  }

  if(containsIgnoreCase(filename, "small"))
  {
    return forestgen::eSmall;
  }


  if(containsIgnoreCase(filename, "med"))
  {
    return forestgen::eMedium;
  }
  return forestgen::eLarge;
}


std::string longestCommonPrefix(const std::vector<std::string>& strings)
{
  if(strings.empty())
  {
    return "";
  }

  // Start with the first string as the initial prefix
  std::string prefix = strings[0];

  // Compare with each subsequent string
  for(size_t i = 1; i < strings.size(); ++i)
  {
    // Reduce prefix length until it matches the current string
    while(!strings[i].starts_with(prefix))
    {
      prefix.pop_back();
      if(prefix.empty())
      {
        return "";
      }
    }
  }

  return prefix;
}

// The deepest folder shared by every file, separator included: a
// per-character prefix can end mid-name ("Ash/" and "Aspen/" share "As").
std::string getBiomeFolder(const std::vector<std::string>& filenames)
{
  const std::string prefix        = longestCommonPrefix(filenames);
  const size_t      lastSeparator = prefix.find_last_of("/\\");
  return (lastSeparator == std::string::npos) ? std::string() : prefix.substr(0, lastSeparator + 1);
}

// Structure to hold plant categorization data
struct PlantCategorization
{
  std::map<std::string, forestgen::PlantType> relativePathToType;
  bool                                        isValid    = false;
  bool                                        unreadable = false;  // exists but could not be opened
};

// Convert plant type enum to string for JSON storage
std::string plantTypeToString(forestgen::PlantType type)
{
  switch(type)
  {
    case forestgen::eLarge:
      return "large";
    case forestgen::eMedium:
      return "medium";
    case forestgen::eSmall:
      return "small";
    case forestgen::eGroundCover:
      return "groundcover";
    default:
      return "large";
  }
}

// Convert string to plant type enum
forestgen::PlantType stringToPlantType(const std::string& str)
{
  if(str == "large")
    return forestgen::eLarge;
  if(str == "medium")
    return forestgen::eMedium;
  if(str == "small")
    return forestgen::eSmall;
  if(str == "groundcover")
    return forestgen::eGroundCover;
  return forestgen::eLarge;  // Default fallback
}

// Load plant categorization from JSON file
PlantCategorization loadPlantCategorization(const std::string& jsonFilePath)
{
  PlantCategorization categorization;
  const auto          reportUnreadable = [&]() {
    LOGE("Could not read plant categorization file %s - inferring plant types from file paths; caches not written\n",
                  jsonFilePath.c_str());
    categorization.unreadable = true;
    return categorization;
  };

  const std::filesystem::path path(jsonFilePath);
  std::ifstream               file(path, std::ios::binary);
  if(!file.is_open())
  {
    std::error_code ec;
    if(std::filesystem::exists(path, ec))
      return reportUnreadable();
    LOGI("Plant categorization file not found: %s - inferring plant type from file paths\n", jsonFilePath.c_str());
    return categorization;
  }

  // Read entire file content. A file that opens but cannot be read in full
  // (a byte-range lock) reads short; it blocks the caches like a failed open.
  std::string jsonContent((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  file.close();
  std::error_code sizeError;
  const auto      fileSize = std::filesystem::file_size(path, sizeError);
  if(!sizeError && jsonContent.size() != fileSize)
    return reportUnreadable();

  // Parse JSON
  nlohmann::json jsonValue;
  try
  {
    jsonValue = nlohmann::json::parse(jsonContent,  // input
                                      nullptr,      // callback
                                      true,         // allow_exceptions
                                      true);        // ignore comments
  }
  catch(const std::exception& e)
  {
    LOGE("Failed to parse plant categorization JSON: %s\n", e.what());
    return categorization;
  }

  if(!jsonValue.is_object())
  {
    LOGE("Plant categorization JSON root is not an object\n");
    return categorization;
  }

  auto it = jsonValue.find("plant_categories");
  if(it == jsonValue.end() || !it->is_object())
  {
    LOGE("Plant categorization JSON missing 'plant_categories' object\n");
    return categorization;
  }

  const nlohmann::json& categories = *it;

  // Parse each category
  for(const auto& category : categories.items())
  {
    const std::string&   categoryName = category.key();
    forestgen::PlantType plantType    = stringToPlantType(categoryName);
    if(categoryName != plantTypeToString(plantType))
      LOGW("Plant categorization: unknown category '%s', its plants are typed large\n", categoryName.c_str());

    if(!category.value().is_array())
    {
      LOGW("Category '%s' is not an array, skipping\n", categoryName.c_str());
      continue;
    }

    for(const nlohmann::json& fileValue : category.value())
    {
      if(fileValue.is_string())
      {
        std::string relativePath                        = fileValue.get<std::string>();
        categorization.relativePathToType[relativePath] = plantType;
      }
    }
  }

  categorization.isValid = true;
  LOGI("Successfully loaded plant categorization with %zu entries\n", categorization.relativePathToType.size());
  return categorization;
}

// Generate plant categorization JSON file based on current inference
void generatePlantCategorizationFile(const std::string& jsonFilePath, const std::vector<std::string>& filenames, const std::string& commonPrefix)
{
  // Categorize files using existing inference logic
  std::map<forestgen::PlantType, std::vector<std::string>> typeToFiles;

  for(const std::string& filename : filenames)
  {
    // Use relative filename for categorization (remove common prefix)
    std::string relativeFilename = filename.substr(commonPrefix.length());
    // Remove leading path separators
    while(relativeFilename.starts_with("/") || relativeFilename.starts_with("\\"))
    {
      relativeFilename = relativeFilename.substr(1);
    }

    forestgen::PlantType type = inferPlantType(relativeFilename.empty() ? commonPrefix : relativeFilename);

    // Store the relative path from JSON file location to XML file, as UTF-8 (JSON text).
    typeToFiles[type].push_back(nvutils::utf8FromPath(std::filesystem::path(relativeFilename)));
  }

  // Build JSON structure
  nlohmann::json root       = {};
  nlohmann::json categories = {};

  for(const auto& pair : typeToFiles)
  {
    forestgen::PlantType plantType    = pair.first;
    std::string          categoryName = plantTypeToString(plantType);

    nlohmann::json fileArray = pair.second;
    categories[categoryName] = std::move(fileArray);
  }

  root["plant_categories"] = std::move(categories);
  const std::string text   = root.dump(2);  // before the file is truncated

  // Write to file
  std::ofstream file(jsonFilePath);
  if(!file.is_open())
  {
    LOGE("Failed to create plant categorization file: %s\n", jsonFilePath.c_str());
    return;
  }

  file << text;
  file.close();

  LOGI("Saved plant categorization file %s with %zu categories\n", jsonFilePath.c_str(), typeToFiles.size());
}

// Look up plant type from categorization data
forestgen::PlantType lookupPlantType(const PlantCategorization& categorization, const std::string& filename, const std::string& commonPrefix)
{
  if(!categorization.isValid)
  {
    return inferPlantType(filename.substr(commonPrefix.length()));
  }

  // Calculate relative path from JSON file location to the XML file
  std::string relativeFilename = filename.substr(commonPrefix.length());
  // Remove leading path separators
  while(relativeFilename.starts_with("/") || relativeFilename.starts_with("\\"))
  {
    relativeFilename = relativeFilename.substr(1);
  }

  auto it = categorization.relativePathToType.find(nvutils::utf8FromPath(std::filesystem::path(relativeFilename)));
  if(it != categorization.relativePathToType.end())
  {
    return it->second;
  }

  LOGI("Plant categorization lists no '%s'; its type is inferred from the path\n", relativeFilename.c_str());
  return inferPlantType(relativeFilename);
}

}  // namespace

// The SpeedTree XML files among `plantFilenames`, sorted: the files the
// categorization covers.
static std::vector<std::string> speedTreeXmlFilenames(const std::vector<std::string>& plantFilenames)
{
  std::vector<std::string> filenames;
  for(const std::string& filename : plantFilenames)
  {
    if(!filename.empty() && scene::toLowerCopy(std::filesystem::path(filename).extension().string()) == ".xml")
      filenames.push_back(filename);
  }
  std::sort(filenames.begin(), filenames.end());
  return filenames;
}

std::string getPlantCategorizationFilePath(const std::vector<std::string>& plantFilenames)
{
  const std::vector<std::string> filenames = speedTreeXmlFilenames(plantFilenames);
  return filenames.empty() ? std::string() : getBiomeFolder(filenames) + "plant_categorization.json";
}

void ensurePlantCategorizationFile(const std::vector<std::string>& plantFilenames)
{
  const std::vector<std::string> filenames = speedTreeXmlFilenames(plantFilenames);
  if(filenames.empty())
    return;

  // An existing file is left alone even when invalid: the loader reports it
  // and infers plant types from the paths until the user fixes it.
  const std::string categorizationFilePath = getPlantCategorizationFilePath(filenames);
  std::error_code   ec;
  if(std::filesystem::exists(categorizationFilePath, ec))
    return;

  LOGI("Plant categorization file not found, generating: %s\n", categorizationFilePath.c_str());
  generatePlantCategorizationFile(categorizationFilePath, filenames, getBiomeFolder(filenames));
}

bool loadSpeedTreeXmlPlants(const std::vector<std::string>& inputFilenames, forestgen::Forest& forest)
{
  if(inputFilenames.empty())
  {
    LOGE("No SpeedTree XML files provided for import.\n");
    return false;
  }
  std::vector<std::string> filenames = inputFilenames;
  std::sort(filenames.begin(), filenames.end());

  std::vector<SpeedTreeModel> xmlModels(filenames.size());

  for(const std::string& f : filenames)
  {
    LOGI("Loading SpeedTree XML file: %s\n", f.c_str());
  }
  bool allRead = true;
  // Parse the XML files in parallel; status[i] keeps the file order.
  enum : uint8_t
  {
    eUnusable,
    eLoaded,
    eUnreadable,
  };
  std::vector<uint8_t> status(filenames.size(), eUnusable);
  const size_t         threadCount = std::max(size_t(1), size_t(std::thread::hardware_concurrency()));
  plant_lod::parallelForDynamic(filenames.size(), threadCount, [&](size_t i) {
    bool unreadable = false;
    status[i] = loadSpeedTreeXml(filenames[i], xmlModels[i], unreadable) ? eLoaded : (unreadable ? eUnreadable : eUnusable);
  });

  // ensurePlantCategorizationFile() generated the file before the cache key
  // was computed; an invalid one leaves the types inferred from the paths.
  const std::string         biomeFolder    = getBiomeFolder(filenames);
  const PlantCategorization categorization = loadPlantCategorization(getPlantCategorizationFilePath(filenames));
  // An unreadable file keys the cache as unreadable and leaves the types
  // inferred from the paths; the forest is then not cached, as for an
  // unreadable plant file.
  if(categorization.unreadable)
    allRead = false;

  std::string currentFolderPath = getFolderPath(filenames[0]);

  std::unordered_map<std::string, std::pair<uint32_t, SpeedTreeXmlMesh>> meshNameMap;

  for(size_t i = 0; i < filenames.size(); i++)
  {
    if(status[i] == eUnreadable)
    {
      LOGE("Failed to load SpeedTree XML file: %s\n", filenames[i].c_str());
      allRead = false;
      continue;
    }
    if(status[i] == eUnusable)
    {
      LOGE("Skipping SpeedTree XML file %s: no usable plant in it (put \"ignore\" in its name to leave it out)\n",
           filenames[i].c_str());
      continue;
    }

    std::string folderPath = getFolderPath(filenames[i]);

    // Allow instantiation only within the same folder, that's supposed to hold plants from a same species
    if(folderPath != currentFolderPath)
    {
      meshNameMap.clear();
      currentFolderPath = folderPath;
    }

    uint32_t materialOffset = 0u;

    uint32_t uniquePlantIndex = uint32_t(forest.uniquePlants.size());

    Plant& plant = forest.uniquePlants.emplace_back();

    plant.type = lookupPlantType(categorization, filenames[i], biomeFolder);

    plant.transform = glm::identity<glm::mat4>();
    std::swap(plant.transform[1], plant.transform[2]);  // Swap Y and Z

    importSkeleton(plant, xmlModels[i]);


    std::unordered_map<uint32_t, std::pair<uint32_t, SpeedTreeXmlMesh>> meshRemap;
    importMeshes(forest, xmlModels[i], meshNameMap, meshRemap);

    importMaterials(forest, xmlModels[i], folderPath, materialOffset);

    importInstances(forest, plant, xmlModels[i], materialOffset, uniquePlantIndex, meshRemap);
  }

  return allRead;
}
