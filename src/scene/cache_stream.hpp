/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// cache_stream.hpp --- zstd-compressed std::streambuf pair for the on-disk
// asset caches (forest assets, forest bake inputs, terrain samples).
//
// The caches are large vertex, index and heightmap blobs that compress well;
// wrapping the stream keeps the callers' serialization code unchanged and
// usually loads faster than reading the uncompressed bytes. Level 3 balances
// ratio against the one-shot write time.
//
// Format: a 24-byte header (magic, version, compressed length, FNV-1a of the
// compressed bytes) followed by zstd frames. The hashed filename only retires
// stale caches; the header is verified before any byte reaches the decoder, so
// a truncated or corrupt file becomes a cache miss instead of a crash inside
// cereal. A file without the magic is a miss too.
//
// cacheInputFingerprint() at the bottom feeds the cache keys with what is on
// disk behind an input path, not just the path itself.

#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <istream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <algorithm>
#include <ostream>
#include <streambuf>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include <zstd.h>

#include "nvutils/file_operations.hpp"
#include "nvutils/logger.hpp"

namespace scene {

inline constexpr int kCacheCompressionLevel = 3;

// ---- compressed-cache container header -------------------------------------
//
// Guards the payload against truncation and bit-rot; see the file header for
// why the check has to run before the decompressor rather than after it.
inline constexpr uint32_t kCacheMagic         = 0x53434e56u;  // 'NVCS'
inline constexpr uint32_t kCacheHeaderVersion = 1u;

struct CacheStreamHeader
{
  uint32_t magic        = kCacheMagic;
  uint32_t version      = kCacheHeaderVersion;
  uint64_t payloadBytes = 0;  // compressed bytes following this header
  uint64_t payloadHash  = 0;  // FNV-1a over those bytes
};
static_assert(sizeof(CacheStreamHeader) == 24, "cache header must stay 24 bytes");

// Same header in front of an uncompressed payload (the OMM data and stamp
// caches, whose packed GPU words gain nothing from zstd).  A different magic keeps the two
// container kinds from being opened with the wrong reader.
inline constexpr uint32_t kRawCacheMagic = 0x52434e56u;  // 'NVCR'

// FNV-1a. Chosen for being dependency-free and single-pass; this is a
// corruption check, not a security boundary.
inline uint64_t cacheHashInit()
{
  return 1469598103934665603ull;
}
inline uint64_t cacheHashUpdate(uint64_t h, const char* data, size_t size)
{
  for(size_t i = 0; i < size; ++i)
  {
    h ^= uint8_t(data[i]);
    h *= 1099511628211ull;
  }
  return h;
}

// Checks a cache container with the given magic: header present, magic and
// version right, the payload length equal to the rest of the file and its
// FNV-1a hash matching. Leaves `file` positioned on the first payload byte when
// it returns true; otherwise `error` names the reason. One linear pass.
inline bool verifyCacheHeader(std::istream& file, uint32_t expectedMagic, const char** error)
{
  file.seekg(0, std::ios::end);
  const std::streamoff fileSize = file.tellg();
  file.seekg(0, std::ios::beg);

  CacheStreamHeader header{};
  file.read(reinterpret_cast<char*>(&header), sizeof(header));
  if(file.gcount() != std::streamsize(sizeof(header)))
  {
    *error = "file is smaller than the cache header";
    return false;
  }
  if(header.magic != expectedMagic)
  {
    *error = "invalid cache data (no cache header)";
    return false;
  }
  if(header.version != kCacheHeaderVersion)
  {
    *error = "cache header version mismatch";
    return false;
  }
  if(fileSize < std::streamoff(sizeof(header)) || header.payloadBytes != uint64_t(fileSize) - sizeof(header))
  {
    *error = "payload length does not match the file size (truncated or extended)";
    return false;
  }

  uint64_t          hash = cacheHashInit();
  std::vector<char> chunk(1 << 20);
  uint64_t          left = header.payloadBytes;
  while(left > 0)
  {
    const std::streamsize want = std::streamsize(std::min<uint64_t>(left, chunk.size()));
    file.read(chunk.data(), want);
    if(file.gcount() != want)
    {
      *error = "payload is shorter than its recorded length";
      return false;
    }
    hash = cacheHashUpdate(hash, chunk.data(), size_t(want));
    left -= uint64_t(want);
  }
  if(hash != header.payloadHash)
  {
    *error = "payload hash mismatch (corrupt)";
    return false;
  }

  file.clear();
  file.seekg(std::streamoff(sizeof(header)), std::ios::beg);
  return true;
}

// Raw (uncompressed) container writer: the constructor reserves the header, write() streams
// payload bytes and folds them into the hash, finish() stamps the real header.  A write that
// fails before finish() leaves a zeroed header, which verifyCacheHeader rejects.
class RawCacheWriter
{
public:
  explicit RawCacheWriter(std::ostream& file)
      : m_file(file)
      , m_headerPos(file.tellp())
  {
    const CacheStreamHeader placeholder{0, 0, 0, 0};
    m_file.write(reinterpret_cast<const char*>(&placeholder), sizeof(placeholder));
  }

  void write(const void* data, size_t size)
  {
    m_file.write(static_cast<const char*>(data), std::streamsize(size));
    m_payloadHash = cacheHashUpdate(m_payloadHash, static_cast<const char*>(data), size);
    m_payloadBytes += size;
  }

  void finish()
  {
    CacheStreamHeader header{};
    header.magic        = kRawCacheMagic;
    header.payloadBytes = m_payloadBytes;
    header.payloadHash  = m_payloadHash;
    const auto endPos   = m_file.tellp();
    m_file.seekp(m_headerPos);
    m_file.write(reinterpret_cast<const char*>(&header), sizeof(header));
    m_file.seekp(endPos);
  }

private:
  std::ostream&          m_file;
  std::ostream::pos_type m_headerPos;
  uint64_t               m_payloadBytes = 0;
  uint64_t               m_payloadHash  = cacheHashInit();
};

// The form of `path` to hand to file APIs. On Windows, an absolute path with
// the \\?\ prefix, which lifts the MAX_PATH (260 characters) limit that a deep
// cachePath plus a hashed cache file name exceeds. Log the original path.
inline std::filesystem::path extendedLengthPath(const std::filesystem::path& path)
{
#ifdef _WIN32
  std::error_code             ec;
  const std::filesystem::path absolute = std::filesystem::absolute(path, ec);
  if(ec)
    return path;
  const std::wstring native = absolute.lexically_normal().make_preferred().native();
  if(native.starts_with(L"\\\\?\\"))
    return native;
  if(native.starts_with(L"\\\\"))
    return L"\\\\?\\UNC\\" + native.substr(2);
  return L"\\\\?\\" + native;
#else
  return path;
#endif
}

// Writes a cache file through a temporary next to it, unique per writer, and
// renames it into place once every byte is written: a failed, interrupted or
// concurrent write never leaves a truncated file under the name a later run loads.
// Standard serialization and I/O failures return false, preserving any existing file.
template <typename WriteFn>
bool writeCacheFile(const std::filesystem::path& fileName, const char* what, WriteFn&& write)
{
  // Thread id and clock tick: concurrent writers of one cache get distinct temporaries.
  const uint64_t writerTag = uint64_t(std::hash<std::thread::id>{}(std::this_thread::get_id()))
                             ^ uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
  std::filesystem::path tempFileName = fileName;
  tempFileName += "." + std::to_string(writerTag) + ".tmp";
  const std::filesystem::path tempFilePath = extendedLengthPath(tempFileName);
  std::error_code             ec;
  {
    std::ofstream ofs(tempFilePath, std::ios::binary);
    if(!ofs.is_open())
    {
      LOGE("Failed to open %s file for writing: %s\n", what, nvutils::utf8FromPath(tempFileName).c_str());
      return false;
    }
    // A throwing writer (serializer, allocation) must not leave its temporary behind.
    try
    {
      write(ofs);
    }
    catch(const std::exception& e)
    {
      LOGE("Failed to write %s file %s: %s\n", what, nvutils::utf8FromPath(tempFileName).c_str(), e.what());
      ofs.close();
      std::filesystem::remove(tempFilePath, ec);
      return false;
    }
    catch(...)
    {
      ofs.close();
      std::filesystem::remove(tempFilePath, ec);
      throw;
    }
    ofs.close();
    if(ofs.fail())
    {
      LOGE("Failed to write %s file %s\n", what, nvutils::utf8FromPath(tempFileName).c_str());
      std::filesystem::remove(tempFilePath, ec);
      return false;
    }
  }
  std::filesystem::rename(tempFilePath, extendedLengthPath(fileName), ec);
  if(ec)
  {
    LOGE("Failed to move %s file into place as %s: %s\n", what, nvutils::utf8FromPath(fileName).c_str(), ec.message().c_str());
    std::filesystem::remove(tempFilePath, ec);
    return false;
  }
  return true;
}

// Compresses everything written to it into `sink`.  Must be flushed (or
// destroyed) before the sink is closed so the final zstd frame is emitted.
class ZstdOutputStreamBuf : public std::streambuf
{
public:
  explicit ZstdOutputStreamBuf(std::ostream& sink)
      : m_sink(sink)
      , m_cctx(ZSTD_createCCtx())
      , m_inBuffer(ZSTD_CStreamInSize())
      , m_outBuffer(ZSTD_CStreamOutSize())
  {
    if(m_cctx)
    {
      ZSTD_CCtx_setParameter(m_cctx, ZSTD_c_compressionLevel, kCacheCompressionLevel);
      // The caches are written once from a single thread on a machine that has
      // just finished a heavily threaded bake; a couple of worker threads here
      // hide most of the compression cost behind the file write.
      ZSTD_CCtx_setParameter(m_cctx, ZSTD_c_nbWorkers, 2);
    }
    setp(m_inBuffer.data(), m_inBuffer.data() + m_inBuffer.size());
  }

  ~ZstdOutputStreamBuf() override
  {
    finish();
    if(m_cctx)
      ZSTD_freeCCtx(m_cctx);
  }

  ZstdOutputStreamBuf(const ZstdOutputStreamBuf&)            = delete;
  ZstdOutputStreamBuf& operator=(const ZstdOutputStreamBuf&) = delete;

  // Emits the zstd epilogue.  Idempotent.
  void finish()
  {
    if(m_finished || failed())
      return;
    compressPending(ZSTD_e_end);
    m_finished = true;
  }

  // True once the payload is incomplete: no compression context, a zstd error,
  // or a failed write to the sink.  Every later write fails too.
  bool failed() const { return m_failed || !m_cctx || !m_sink; }

protected:
  int_type overflow(int_type ch) override
  {
    if(failed())
      return traits_type::eof();
    compressPending(ZSTD_e_continue);
    if(failed())
      return traits_type::eof();
    if(!traits_type::eq_int_type(ch, traits_type::eof()))
    {
      *pptr() = traits_type::to_char_type(ch);
      pbump(1);
    }
    return traits_type::not_eof(ch);
  }

  int sync() override
  {
    if(failed())
      return -1;
    compressPending(ZSTD_e_flush);
    return failed() ? -1 : 0;
  }

private:
  // Drains the staging area through the compressor at the requested end mode.
  void compressPending(ZSTD_EndDirective mode)
  {
    ZSTD_inBuffer in{m_inBuffer.data(), size_t(pptr() - pbase()), 0};
    size_t        remaining = 0;
    do
    {
      ZSTD_outBuffer out{m_outBuffer.data(), m_outBuffer.size(), 0};
      remaining = ZSTD_compressStream2(m_cctx, &out, &in, mode);
      if(ZSTD_isError(remaining))
      {
        m_failed = true;
        break;
      }
      if(out.pos > 0)
      {
        m_sink.write(static_cast<const char*>(out.dst), std::streamsize(out.pos));
        m_payloadBytes += out.pos;
        m_payloadHash = cacheHashUpdate(m_payloadHash, static_cast<const char*>(out.dst), out.pos);
      }
      // e_continue is done once the input is consumed; the flush/end modes also
      // have to run until zstd reports no bytes left to emit.
    } while(in.pos < in.size || (mode != ZSTD_e_continue && remaining != 0));

    setp(m_inBuffer.data(), m_inBuffer.data() + m_inBuffer.size());
  }

public:
  uint64_t payloadBytes() const { return m_payloadBytes; }
  uint64_t payloadHash() const { return m_payloadHash; }

private:
  std::ostream&     m_sink;
  ZSTD_CCtx*        m_cctx = nullptr;
  std::vector<char> m_inBuffer;
  std::vector<char> m_outBuffer;
  bool              m_finished     = false;
  bool              m_failed       = false;
  uint64_t          m_payloadBytes = 0;
  uint64_t          m_payloadHash  = cacheHashInit();
};

// Decompresses from `source` on demand.
class ZstdInputStreamBuf : public std::streambuf
{
public:
  explicit ZstdInputStreamBuf(std::istream& source)
      : m_source(source)
      , m_dctx(ZSTD_createDCtx())
      , m_inBuffer(ZSTD_DStreamInSize())
      , m_outBuffer(ZSTD_DStreamOutSize())
  {
    setg(m_outBuffer.data(), m_outBuffer.data(), m_outBuffer.data());
  }

  ~ZstdInputStreamBuf() override
  {
    if(m_dctx)
      ZSTD_freeDCtx(m_dctx);
  }

  ZstdInputStreamBuf(const ZstdInputStreamBuf&)            = delete;
  ZstdInputStreamBuf& operator=(const ZstdInputStreamBuf&) = delete;

protected:
  int_type underflow() override
  {
    if(!m_dctx)
      return traits_type::eof();
    if(gptr() < egptr())
      return traits_type::to_int_type(*gptr());

    ZSTD_outBuffer out{m_outBuffer.data(), m_outBuffer.size(), 0};
    while(out.pos == 0)
    {
      if(m_in.pos == m_in.size)
      {
        m_source.read(m_inBuffer.data(), std::streamsize(m_inBuffer.size()));
        const std::streamsize got = m_source.gcount();
        if(got <= 0)
          return traits_type::eof();
        m_in = ZSTD_inBuffer{m_inBuffer.data(), size_t(got), 0};
      }

      const size_t status = ZSTD_decompressStream(m_dctx, &out, &m_in);
      if(ZSTD_isError(status))
        return traits_type::eof();
    }

    setg(m_outBuffer.data(), m_outBuffer.data(), m_outBuffer.data() + out.pos);
    return traits_type::to_int_type(*gptr());
  }

private:
  std::istream&     m_source;
  ZSTD_DCtx*        m_dctx = nullptr;
  std::vector<char> m_inBuffer;
  std::vector<char> m_outBuffer;
  ZSTD_inBuffer     m_in{nullptr, 0, 0};
};

// Convenience wrappers: construct one of these around an already-open binary
// file stream and hand the `stream()` to cereal (or write to it directly).
class CompressedCacheWriter
{
public:
  explicit CompressedCacheWriter(std::ostream& file)
      : m_file(file)
      , m_headerPos(file.tellp())
      , m_buf(file)
      , m_stream(&m_buf)
  {
    // Reserve the header; finish() seeks back and fills in the payload length
    // and hash once the compressor has emitted everything.
    const CacheStreamHeader placeholder{};
    m_file.write(reinterpret_cast<const char*>(&placeholder), sizeof(placeholder));
  }
  std::ostream& stream() { return m_stream; }
  // Finish compression and stamp the header before closing the file.
  // A compression or write failure leaves the header unfinished and marks the file failed.
  void finish()
  {
    if(m_finished)
      return;
    m_finished = true;
    m_stream.flush();
    m_buf.finish();
    if(m_buf.failed() || !m_stream || !m_file)
    {
      m_file.setstate(std::ios::failbit);
      return;
    }

    CacheStreamHeader header{};
    header.payloadBytes = m_buf.payloadBytes();
    header.payloadHash  = m_buf.payloadHash();

    const auto endPos = m_file.tellp();
    m_file.seekp(m_headerPos);
    m_file.write(reinterpret_cast<const char*>(&header), sizeof(header));
    m_file.seekp(endPos);
  }

private:
  std::ostream&          m_file;
  std::ostream::pos_type m_headerPos{};
  ZstdOutputStreamBuf    m_buf;
  std::ostream           m_stream;
  bool                   m_finished = false;
};

class CompressedCacheReader
{
public:
  explicit CompressedCacheReader(std::istream& file)
      : m_file(file)
  {
    m_valid = verify();
    if(m_valid)
    {
      m_buf    = std::make_unique<ZstdInputStreamBuf>(m_file);
      m_stream = std::make_unique<std::istream>(m_buf.get());
    }
    else
    {
      // Give callers a stream that is immediately at EOF rather than a null
      // reference, so a missed valid() check degrades to a deserialization
      // error instead of a crash.
      m_stream = std::make_unique<std::istream>(nullptr);
      m_stream->setstate(std::ios::badbit);
    }
  }

  // False when the payload is absent, truncated, over-long, or does not match
  // its recorded hash.  Callers must treat it as a cache miss and rebuild.
  bool          valid() const { return m_valid; }
  const char*   error() const { return m_error; }
  std::istream& stream() { return *m_stream; }

private:
  // One linear pass over the compressed bytes, before the decompressor sees
  // any of them.
  bool verify() { return verifyCacheHeader(m_file, kCacheMagic, &m_error); }

  std::istream&                       m_file;
  std::unique_ptr<ZstdInputStreamBuf> m_buf;
  std::unique_ptr<std::istream>       m_stream;
  bool                                m_valid = false;
  const char*                         m_error = "";
};

// ---- cache-key fingerprints of input files ---------------------------------
//
// The cache keys hash the *paths* of their inputs, which alone keeps serving a
// stale cache after an input is edited, renamed or removed in place.  This adds
// what is on disk behind a path: for a file its size, for a directory the name
// and size of every regular file directly inside it (sorted, so iteration
// order does not matter), "-" when the path does not exist.  Sizes rather than
// contents: hashing gigabytes of point clouds and textures on every start would
// cost more than the cache saves, and timestamps change on a plain copy.
// Memoized per path for the life of the process, so every key computed during
// a run (load attempt, save, side-car names) agrees.
inline std::string cacheInputFingerprint(const std::string& path)
{
  if(path.empty())
    return {};

  static std::mutex                         s_mutex;
  static std::map<std::string, std::string> s_fingerprints;
  {
    std::lock_guard<std::mutex> lock(s_mutex);
    const auto                  it = s_fingerprints.find(path);
    if(it != s_fingerprints.end())
      return it->second;
  }

  namespace fs              = std::filesystem;
  const fs::path  inputPath(path);  // native narrow, like hashPath
  std::error_code ec;
  std::string     description;
  if(fs::is_directory(inputPath, ec))
  {
    std::vector<std::string> entries;
    for(const fs::directory_entry& entry : fs::directory_iterator(inputPath, ec))
    {
      std::error_code entryError;
      if(!entry.is_regular_file(entryError))
        continue;
      entries.push_back(nvutils::utf8FromPath(entry.path().filename()) + ':' + std::to_string(entry.file_size(entryError)));
    }
    std::sort(entries.begin(), entries.end());
    for(const std::string& entry : entries)
      description += entry + '/';
  }
  else
  {
    const uintmax_t size = fs::file_size(inputPath, ec);
    description          = ec ? std::string("-") : std::to_string(size);
  }

  char fingerprint[17];
  std::snprintf(fingerprint, sizeof(fingerprint), "%016llx", static_cast<unsigned long long>(std::hash<std::string>{}(description)));

  std::lock_guard<std::mutex> lock(s_mutex);
  return s_fingerprints.emplace(path, fingerprint).first->second;
}

// The same for a small text input whose meaning can change without its size
// (plant_categorization.json moving a plant between categories): the hash of
// its bytes, "-" when it cannot be read. Memoized like cacheInputFingerprint.
inline std::string cacheInputContentFingerprint(const std::string& path)
{
  if(path.empty())
    return {};

  static std::mutex                         s_mutex;
  static std::map<std::string, std::string> s_fingerprints;
  {
    std::lock_guard<std::mutex> lock(s_mutex);
    const auto                  it = s_fingerprints.find(path);
    if(it != s_fingerprints.end())
      return it->second;
  }

  std::string   description = "-";
  std::ifstream file(std::filesystem::path(path), std::ios::binary);
  if(file)
    description.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());

  char fingerprint[17];
  std::snprintf(fingerprint, sizeof(fingerprint), "%016llx", static_cast<unsigned long long>(std::hash<std::string>{}(description)));

  std::lock_guard<std::mutex> lock(s_mutex);
  return s_fingerprints.emplace(path, fingerprint).first->second;
}

}  // namespace scene
