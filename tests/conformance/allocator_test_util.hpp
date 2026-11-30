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

// Helpers shared by the sub-allocator, circular-allocator and upload-ring
// suites: command lists kept in flight, data patterns, interval models and a
// compute kernel that writes patterns through shader addresses / push data.

#pragma once

#include "conformance.hpp"

#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include <nvdx12/barriers.hpp>
#include <nvdx12/commands.hpp>
#include <nvdx12/pipeline.hpp>
#include <nvdx12/queue.hpp>
#include <nvdx12/resources.hpp>

namespace alloctest {

using nvdx12::ComPtr;

// Suite-prefixed checks.
struct Checker
{
  const TestEnv& env;
  std::string    prefix;
  bool           operator()(bool ok, const std::string& name) const { return env.check(ok, prefix + name); }
  void           skip(const std::string& name, const char* reason) const { env.skip(prefix + name, reason); }
  // RESULT names have no spaces: "suite: " becomes "suite."
  void result(const std::string& name, uint64_t value) const
  {
    const size_t colon = prefix.find(':');
    env.result((colon == std::string::npos ? prefix : prefix.substr(0, colon) + ".") + name, value);
  }
};

// 32-bit pattern word `i` of the pattern `seed` (identical in kPatternShader, allocator_test_util.cpp).
inline uint32_t patternWord(uint32_t seed, uint32_t i)
{
  uint32_t x = seed ^ (i * 0x9E3779B1u);
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

// Byte `i` of the pattern: byte (i % 4) of word (i / 4).
inline uint8_t patternByte(uint32_t seed, size_t i)
{
  return uint8_t(patternWord(seed, uint32_t(i / 4)) >> ((i % 4) * 8));
}

inline void fillPattern(uint8_t* dst, size_t size, uint32_t seed)
{
  size_t i = 0;
  for(; i + 4 <= size; i += 4)
  {
    const uint32_t w = patternWord(seed, uint32_t(i / 4));
    memcpy(dst + i, &w, 4);
  }
  for(; i < size; i++)
    dst[i] = patternByte(seed, i);
}

inline bool checkPattern(const uint8_t* src, size_t size, uint32_t seed)
{
  size_t i = 0;
  for(; i + 4 <= size; i += 4)
  {
    uint32_t w;
    memcpy(&w, src + i, 4);
    if(w != patternWord(seed, uint32_t(i / 4)))
      return false;
  }
  for(; i < size; i++)
    if(src[i] != patternByte(seed, i))
      return false;
  return true;
}

// A non-zero 32-bit seed derived from an allocation id.
inline uint32_t seedOf(uint64_t id, uint32_t salt = 0)
{
  uint64_t h = hashBytes(&id, sizeof(id), 0x9e3779b97f4a7c15ull ^ salt);
  return uint32_t(h ^ (h >> 32)) | 1u;
}

// Disjoint half-open byte intervals per block (the CPU model of live ranges).
class IntervalModel
{
public:
  // false when [begin, end) overlaps a live interval of `block`
  bool insert(uint32_t block, uint64_t begin, uint64_t end)
  {
    auto& m  = m_blocks[block];
    auto  it = m.lower_bound(begin);
    if(it != m.end() && it->first < end)
      return false;
    if(it != m.begin())
    {
      auto prev = std::prev(it);
      if(prev->second > begin)
        return false;
    }
    m.emplace(begin, end);
    return true;
  }
  bool erase(uint32_t block, uint64_t begin)
  {
    auto bit = m_blocks.find(block);
    if(bit == m_blocks.end())
      return false;
    if(bit->second.erase(begin) != 1)
      return false;
    if(bit->second.empty())
      m_blocks.erase(bit);
    return true;
  }
  size_t liveIn(uint32_t block) const
  {
    auto it = m_blocks.find(block);
    return it == m_blocks.end() ? 0 : it->second.size();
  }
  bool empty() const { return m_blocks.empty(); }

private:
  std::map<uint32_t, std::map<uint64_t, uint64_t>> m_blocks;
};

// Direct command lists with their allocators, reused once their submission completed.
class CommandRing
{
public:
  bool init(const TestEnv& env, uint32_t count);
  void deinit();
  // Waits for the slot's previous submission, resets its list and binds the heap.
  ID3D12GraphicsCommandList7* begin(uint32_t slot);
  // Closes and submits the slot's list on the direct timeline; returns the fence
  // value, 0 when the list does not close or the signal fails.
  uint64_t submit(uint32_t slot);
  uint64_t fenceValue(uint32_t slot) const { return m_slots[slot].fenceValue; }
  uint32_t size() const { return uint32_t(m_slots.size()); }

private:
  struct Slot
  {
    ComPtr<ID3D12CommandAllocator>     allocator;
    ComPtr<ID3D12GraphicsCommandList7> list;
    uint64_t                           fenceValue{0};
  };
  const TestEnv*    m_env{nullptr};
  std::vector<Slot> m_slots;
};

// Records with `record` on a fresh direct list, submits it on the direct
// timeline and waits.
bool runOnce(const TestEnv& env, const std::function<void(ID3D12GraphicsCommandList7*)>& record);

// Compute kernel writing patternWord(seed, i) for i < wordCount at a shader
// address ((slot << 32) | byteOffset, the low part 4-byte aligned), with its
// arguments in root constants (cmdFill) or in push data through an
// UploadRing (dispatch after UploadRing::cmdPushData, see upload_ring.cpp:
// the push data holds {addrLo, addrHi, wordCount, seed, payload words...};
// seed 0 stores the payload words instead of the pattern).
class PatternKernel
{
public:
  bool init(const TestEnv& env);
  void deinit();
  bool valid() const { return m_rootConstantsPso != nullptr; }

  // Binds the heap, root signature and pipeline (root-constant variant).
  void cmdBind(ID3D12GraphicsCommandList7* cmd) const;
  void cmdFill(ID3D12GraphicsCommandList7* cmd, uint64_t address, uint32_t wordCount, uint32_t seed) const;

  // Push-data variant: bind, then per dispatch UploadRing::cmdPushData + cmdDispatchPushData.
  bool                 hasPushData() const { return m_pushDataPso != nullptr; }
  void                 cmdBindPushData(ID3D12GraphicsCommandList7* cmd) const;
  void                 cmdDispatchPushData(ID3D12GraphicsCommandList7* cmd, uint32_t wordCount) const;
  ID3D12RootSignature* rootSignature() const { return m_rootSignature.Get(); }

private:
  const TestEnv*              m_env{nullptr};
  ComPtr<ID3D12RootSignature> m_rootSignature;
  ComPtr<ID3D12PipelineState> m_rootConstantsPso;
  ComPtr<ID3D12PipelineState> m_pushDataPso;
};

}  // namespace alloctest
