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

// StagingCopyBatch: its copies and layout barriers (pre / post transitions,
// the queue-transfer acquire, dropped and re-added transitions), its argument
// checks, and every image format of uptest::imageSpecs with all mips
// through a FrameUploader built on it, verified texel-exact by readback.

#include "upload_test_util.hpp"

#include <cstring>

#include <nvdx12/frame_uploader.hpp>
#include <nvdx12/staging.hpp>

namespace {

using namespace uptest;
using nvdx12::SemaphoreState;

constexpr D3D12_BARRIER_LAYOUT kUndefined = D3D12_BARRIER_LAYOUT_UNDEFINED;
constexpr D3D12_BARRIER_LAYOUT kSR        = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
constexpr D3D12_BARRIER_LAYOUT kCopyDest  = D3D12_BARRIER_LAYOUT_COPY_DEST;

std::string name(const std::string& text)
{
  return std::string("staging: ") + text;
}

// Records `record`, submits on the direct queue and waits.
template <class F>
bool runAndWait(Direct& d, F&& record)
{
  SemaphoreState              state;
  ID3D12GraphicsCommandList7* cmd = d.begin(state);
  if(!cmd)
  {
    return false;
  }
  record(cmd);
  return d.submit(cmd, state);
}

// Upload memory the batch copies from, bump-allocated at 512-byte aligned offsets.
struct StagingArena
{
  const TestEnv& env;
  nvdx12::Buffer buffer;
  uint64_t       used{0};

  bool init(uint64_t size) { return createBuffer(env, buffer, size, nvdx12::MemoryUsage::eHostUpload); }
  void deinit() { env.alloc.destroyBuffer(buffer); }

  nvdx12::BufferRange acquire(uint64_t size, const void* data = nullptr)
  {
    const nvdx12::BufferRange range = nvdx12::makeBufferRange(buffer, used, size);
    if(data != nullptr)
    {
      memcpy(range.mapping, data, size);
    }
    used = alignUp(used + size, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    return range;
  }
};

//--------------------------------------------------------------------------------------------------
// Every format of imageSpecs, every mip and layer, through a FrameUploader:
// the batch's footprints, block rows and layer copies

void testImageFormats(const TestEnv& env, Direct& d, std::mt19937_64& rng)
{
  nvdx12::FrameUploader up;
  if(!env.check(SUCCEEDED(up.init({.allocator = &env.alloc, .debugName = "staging conformance"})), name("FrameUploader::init")))
  {
    return;
  }
  nvdx12::UploaderInterface& iface = up;
  for(const ImageSpec& spec : imageSpecs())
  {
    nvdx12::Image     image;
    nvdx12::Buffer    rb;
    const std::string prefix = std::string("staging: ") + spec.name + ": ";
    if(!env.check(createImage(env, image, spec.dimension, spec.format, spec.width, spec.height, spec.depthOrLayers, 0)
                      && createBuffer(env, rb, imageReadbackSize(image), nvdx12::MemoryUsage::eHostReadback),
                  prefix + "resources"))
    {
      env.alloc.destroyImage(image);
      env.alloc.destroyBuffer(rb);
      continue;
    }
    ImageModel model;
    model.init(image);

    // full upload of every subresource: appendImage for (0, 0), then alternating
    // appendImageSub (data) and appendImageSubMappings (a footprint written in place)
    bool appended = true;
    for(uint32_t layer = 0; layer < image.arrayLayers; layer++)
    {
      for(uint32_t mip = 0; mip < image.mipLevels; mip++)
      {
        const nvdx12::Extent3D     extent = model.fullExtent(mip);
        const std::vector<uint8_t> data   = randomBytes(rng, model.regionSize(extent));
        model.write(mip, layer, {}, extent, data.data());
        if(mip == 0 && layer == 0)
        {
          appended = appended && iface.appendImage(image, std::span(data), kSR) == S_OK;
        }
        else if((mip + layer) % 2 == 0)
        {
          appended =
              appended
              && iface.appendImageSub(image, {}, extent, {.mipLevel = mip, .baseArrayLayer = layer}, std::span(data), kSR) == S_OK;
        }
        else
        {
          const nvdx12::ImageSubFootprint          footprint = nvdx12::makeImageSubFootprint(image.format, extent);
          nvdx12::BufferRange                      space;
          nvdx12::UploaderInterface::MappingHandle handle;
          appended = appended && iface.acquireMapping(footprint.size, space, handle) == S_OK;
          if(appended)
          {
            nvdx12::writeImageSubFootprint(footprint, space.mapping, data.data());
            const nvdx12::UploaderInterface::MappedImageSubs sub{
                .extent = extent, .subresource = {.mipLevel = mip, .baseArrayLayer = layer}, .mappingSpace = space};
            appended = iface.appendImageSubMappings(image, 1, &sub, handle, true, kSR) == S_OK;
          }
        }
      }
    }
    env.check(appended, prefix + "every mip and layer appended");
    std::vector<SubCheck> checks;
    D3D12_BARRIER_LAYOUT  afterUpload = kUndefined;
    bool                  ran         = runAndWait(d, [&](ID3D12GraphicsCommandList7* cmd) {
      up.cmdUploadAppended(cmd);
      afterUpload = image.layout;
      recordImageReadback(cmd, image, rb, 0, checks);
    });
    env.check(afterUpload == kSR, prefix + "the image ends in SHADER_RESOURCE");
    uint64_t hash = hashBytes(nullptr, 0);
    env.check(ran && compareImageReadback(rb, model, checks, &hash), prefix + "every mip / layer reads back texel-exact");
    env.result(std::string("staging.format.") + spec.name, hash);
    up.releaseCompletedAllocations();

    // random block-aligned sub regions of random mips / layers, one or several layers per append
    std::vector<BlockBox> boxes;
    appended = true;
    for(int i = 0; i < 24; i++)
    {
      const uint32_t   mip = randRange(rng, 0, image.mipLevels - 1);
      nvdx12::Offset3D offset;
      nvdx12::Extent3D extent;
      model.randomRegion(rng, mip, offset, extent, 8);
      const uint32_t layer = randRange(rng, 0, image.arrayLayers - 1);
      const uint32_t count = randRange(rng, 1, image.arrayLayers - layer);
      bool           clash = false;
      for(uint32_t l = layer; l < layer + count; l++)
      {
        const BlockBox box = blockBox(model, mip, l, offset, extent);
        clash = clash || std::any_of(boxes.begin(), boxes.end(), [&](const BlockBox& b) { return b.overlaps(box); });
      }
      if(clash)
      {
        continue;  // copies of one batch are unordered: keep them disjoint
      }
      const uint64_t             layerSize = model.regionSize(extent);
      const std::vector<uint8_t> data      = randomBytes(rng, layerSize * count);
      for(uint32_t l = 0; l < count; l++)
      {
        boxes.push_back(blockBox(model, mip, layer + l, offset, extent));
        model.write(mip, layer + l, offset, extent, data.data() + layerSize * l);
      }
      if(i % 2 == 0)
      {
        for(uint32_t l = 0; l < count; l++)
        {
          appended = appended
                     && iface.appendImageSub(image, offset, extent, {.mipLevel = mip, .baseArrayLayer = layer + l},
                                             layerSize, data.data() + layerSize * l)
                            == S_OK;
        }
      }
      else
      {
        appended = appended
                   && iface.appendImageSub(image, offset, extent, {.mipLevel = mip, .baseArrayLayer = layer, .layerCount = count},
                                           data.size(), data.data())
                          == S_OK;
      }
    }
    env.check(appended, prefix + "random sub regions appended");
    ran  = runAndWait(d, [&](ID3D12GraphicsCommandList7* cmd) {
      up.cmdUploadAppended(cmd);
      recordImageReadback(cmd, image, rb, 0, checks);
    });
    hash = hashBytes(nullptr, 0);
    env.check(ran && compareImageReadback(rb, model, checks, &hash), prefix + "sub-region updates read back texel-exact");
    env.result(std::string("staging.format.") + spec.name + ".sub", hash);
    up.releaseCompletedAllocations();

    env.alloc.destroyImage(image);
    env.alloc.destroyBuffer(rb);
  }
  up.deinit();
}

//--------------------------------------------------------------------------------------------------
// StagingCopyBatch

void testCopyBatch(const TestEnv& env, Direct& d, std::mt19937_64& rng)
{
  StagingArena   staging{env};
  nvdx12::Image  p, q, r, s;
  nvdx12::Buffer dev, rb;
  bool           ok = staging.init(1u << 16)
            && createImage(env, p, D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 16, 16, 1, 1)
            && createImage(env, q, D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_BC7_UNORM, 8, 8, 2, 0)
            && createImage(env, r, D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, 1, kSR)
            && createImage(env, s, D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, 1)
            && createBuffer(env, dev, 1024) && createBuffer(env, rb, 1u << 16, nvdx12::MemoryUsage::eHostReadback);
  if(env.check(ok, name("StagingCopyBatch test resources")))
  {
    ImageModel mp, mq, ms;
    mp.init(p);
    mq.init(q);
    ms.init(s);
    std::vector<uint8_t> bufData = randomBytes(rng, 1024);

    // staging holding the footprints
    auto stage = [&](ImageModel& m, uint32_t mip, uint32_t layer, uint32_t layers, const nvdx12::Offset3D& offset,
                     const nvdx12::Extent3D& extent, nvdx12::BufferRange& space) {
      const nvdx12::ImageSubFootprint fp   = nvdx12::makeImageSubFootprint(m.image->format, extent, layers);
      const std::vector<uint8_t>      data = randomBytes(rng, fp.tightSize);
      for(uint32_t l = 0; l < layers; l++)
      {
        m.write(mip, layer + l, offset, extent, data.data() + fp.tightSize / layers * l);
      }
      space = staging.acquire(fp.size);
      nvdx12::writeImageSubFootprint(fp, space.mapping, data.data(), layers);
      return fp.size;
    };

    nvdx12::StagingCopyBatch batch;
    batch.enableLayoutBarriers = true;
    env.check(batch.isAppendedEmpty() && !batch.checkAppendedSize(0), name("StagingCopyBatch: empty after construction"));
    const nvdx12::BufferRange bufSpace = staging.acquire(1024, bufData.data());
    batch.addBufferCopy(bufSpace.buffer, bufSpace.offset, dev.buffer.Get(), 0, 1024);
    env.check(!batch.isAppendedEmpty() && batch.stagingSize == 1024 && batch.checkAppendedSize(1023) && !batch.checkAppendedSize(1024),
              name("StagingCopyBatch: addBufferCopy counts stagingSize"));

    nvdx12::BufferRange sp1, sp2, sp3, sp4, sq;
    const uint64_t      size1 = stage(mp, 0, 0, 1, {0, 0, 0}, {16, 4, 1}, sp1);
    env.check(batch.addImageCopy(sp1.buffer, sp1.offset, p, kSR, size1, {}, {0, 0, 0}, {16, 4, 1}) == S_OK
                  && batch.pre.imageBarriers.size() == 1 && batch.post.imageBarriers.size() == 1 && p.layout == kSR,
              name("StagingCopyBatch: first image copy adds a pre and a post transition, tracks the final layout"));
    env.check(batch.pre.imageBarriers[0].LayoutBefore == kUndefined && batch.pre.imageBarriers[0].LayoutAfter == kCopyDest
                  && (batch.pre.imageBarriers[0].Flags & D3D12_TEXTURE_BARRIER_FLAG_DISCARD) != 0,
              name("StagingCopyBatch: pre transition UNDEFINED -> COPY_DEST discards"));
    const uint64_t sizeQ = stage(mq, 0, 0, 2, {}, {8, 8, 1}, sq);
    env.check(batch.addImageCopy(sq.buffer, sq.offset, q, kSR, sizeQ, {0, 0, 2}, {}, {8, 8, 1}) == S_OK
                  && batch.copyBufferImageRegions.size() == 3 && batch.post.imageBarriers.size() == 2,
              name("StagingCopyBatch: a two-layer copy adds one copy per layer and one transition per image"));
    const uint64_t size2 = stage(mp, 0, 0, 1, {0, 4, 0}, {16, 4, 1}, sp2);
    env.check(batch.addImageCopy(sp2.buffer, sp2.offset, p, kUndefined, size2, {}, {0, 4, 0}, {16, 4, 1}) == S_OK
                  && batch.pre.imageBarriers.size() == 2 && batch.post.imageBarriers.size() == 2
                  && batch.post.imageBarriers[0].LayoutAfter == kSR,
              name("StagingCopyBatch: a later UNDEFINED copy keeps the image's final layout"));
    const uint64_t size3 = stage(mp, 0, 0, 1, {0, 8, 0}, {16, 4, 1}, sp3);
    env.check(batch.addImageCopy(sp3.buffer, sp3.offset, p, kCopyDest, size3, {}, {0, 8, 0}, {16, 4, 1}) == S_OK
                  && batch.post.imageBarriers.size() == 1 && batch.post.imageBarriers[0].pResource == q.image.Get()
                  && p.layout == kCopyDest,
              name("StagingCopyBatch: newLayout COPY_DEST drops the image's post transition"));
    nvdx12::BufferRange sq2;
    const uint64_t      sizeQ2 = stage(mq, 1, 1, 1, {}, {4, 4, 1}, sq2);
    env.check(batch.addImageCopy(sq2.buffer, sq2.offset, q, D3D12_BARRIER_LAYOUT_COMMON, sizeQ2, {1, 1, 1}, {}, {4, 4, 1}) == S_OK
                  && batch.post.imageBarriers.size() == 1 && batch.post.imageBarriers[0].pResource == q.image.Get()
                  && batch.post.imageBarriers[0].LayoutAfter == D3D12_BARRIER_LAYOUT_COMMON,
              name("StagingCopyBatch: transition indices stay right after a drop"));
    const uint64_t size4 = stage(mp, 0, 0, 1, {0, 12, 0}, {16, 4, 1}, sp4);
    env.check(batch.addImageCopy(sp4.buffer, sp4.offset, p, kSR, size4, {}, {0, 12, 0}, {16, 4, 1}) == S_OK
                  && batch.post.imageBarriers.size() == 2 && p.layout == kSR,
              name("StagingCopyBatch: a new final layout re-adds the transition"));
    // errors leave the batch unchanged
    const size_t copies = batch.copyBufferImageRegions.size();
    {
      ExpectedErrors quiet;
      env.check(batch.addImageCopy(sp4.buffer, sp4.offset + 16, p, kSR, size4, {}, {0, 12, 0}, {16, 4, 1}) == E_INVALIDARG,
                name("StagingCopyBatch: staging offset not 512-byte aligned -> E_INVALIDARG"));
      env.check(batch.addImageCopy(sp4.buffer, sp4.offset, p, kSR, size4 - 1, {}, {0, 12, 0}, {16, 4, 1}) == E_INVALIDARG,
                name("StagingCopyBatch: staging smaller than the footprint -> E_INVALIDARG"));
      env.check(batch.addImageCopy(sp4.buffer, sp4.offset, p, kSR, size4, {}, {0, 13, 0}, {16, 4, 1}) == E_INVALIDARG,
                name("StagingCopyBatch: region outside the image -> E_INVALIDARG"));
      env.check(batch.addImageCopy(sq.buffer, sq.offset, q, kSR, sizeQ, {0, 1, 2}, {}, {8, 8, 1}) == E_INVALIDARG,
                name("StagingCopyBatch: layers past arrayLayers -> E_INVALIDARG"));
      env.check(batch.addImageCopy(sq.buffer, sq.offset, q, kSR, sizeQ, {0, 0, 1}, {2, 0, 0}, {4, 4, 1}) == E_INVALIDARG,
                name("StagingCopyBatch: BC offset not block aligned -> E_INVALIDARG"));
    }
    env.check(batch.copyBufferImageRegions.size() == copies && p.layout == kSR, name("StagingCopyBatch: failed adds change nothing"));

    // queue transfer mode: COMMON copies, transitions in `acquire`
    nvdx12::StagingCopyBatch transfer;
    transfer.enableLayoutBarriers = true;
    transfer.enableQueueTransfer  = true;
    nvdx12::BufferRange ss;
    const uint64_t      sizeS = stage(ms, 0, 0, 1, {}, {8, 8, 1}, ss);
    {
      ExpectedErrors quiet;
      env.check(transfer.checkImageCopy(r, {}, {}, {8, 8, 1}) == E_INVALIDARG,
                name("StagingCopyBatch transfer: an image in SHADER_RESOURCE is rejected"));
    }
    env.check(transfer.addImageCopy(ss.buffer, ss.offset, s, kSR, sizeS, {}, {}, {8, 8, 1}) == S_OK
                  && transfer.pre.imageBarriers.size() == 1 && transfer.pre.imageBarriers[0].LayoutAfter == D3D12_BARRIER_LAYOUT_COMMON
                  && transfer.post.imageBarriers.empty() && transfer.acquire.imageBarriers.size() == 1
                  && transfer.acquire.imageBarriers[0].LayoutBefore == D3D12_BARRIER_LAYOUT_COMMON
                  && transfer.acquire.imageBarriers[0].LayoutAfter == kSR && s.layout == kSR,
              name("StagingCopyBatch transfer: UNDEFINED -> COMMON before, COMMON -> newLayout in acquire"));

    // record both batches; in place of the transfer's acquire (its SyncBefore NONE
    // needs a fence wait in between) a COMMON -> COPY_SOURCE barrier; read back
    std::vector<SubCheck> cp, cq, cs;
    const bool            ran  = runAndWait(d, [&](ID3D12GraphicsCommandList7* cmd) {
      batch.cmdCopyAppended(cmd);
      transfer.cmdCopyAppended(cmd);
      env.check(batch.isAppendedEmpty() && batch.stagingSize == 0 && batch.pre.imageBarriers.empty()
                    && batch.post.imageBarriers.empty() && transfer.acquire.imageBarriers.empty(),
                name("StagingCopyBatch: cmdCopyAppended resets the batch"));
      nvdx12::BarrierContainer acquire;
      acquire.imageBarriers.push_back({.SyncBefore   = D3D12_BARRIER_SYNC_COPY,
                                       .SyncAfter    = D3D12_BARRIER_SYNC_COPY,
                                       .AccessBefore = D3D12_BARRIER_ACCESS_COPY_DEST,
                                       .AccessAfter  = D3D12_BARRIER_ACCESS_COPY_SOURCE,
                                       .LayoutBefore = D3D12_BARRIER_LAYOUT_COMMON,
                                       .LayoutAfter  = D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                                       .pResource    = s.image.Get(),
                                       .Subresources = DEFAULT_D3D12_BARRIER_SUBRESOURCE_RANGE});
      acquire.cmdPipelineBarrier(cmd);
      s.layout = D3D12_BARRIER_LAYOUT_COPY_SOURCE;
      copyToCopyBarrier(cmd);
      recordBufferReadback(cmd, dev, 0, rb, 0, 1024);
      uint64_t offset = 1024;
      offset += recordImageReadback(cmd, p, rb, offset, cp);
      offset += recordImageReadback(cmd, q, rb, offset, cq);
      recordImageReadback(cmd, s, rb, offset, cs);
    });
    uint64_t              hash = hashBytes(rb.mapping, 1024);
    bool                  same = ran && memcmp(rb.mapping, bufData.data(), 1024) == 0;
    same                       = compareImageReadback(rb, mp, cp, &hash) && same;
    same                       = compareImageReadback(rb, mq, cq, &hash) && same;
    same                       = compareImageReadback(rb, ms, cs, &hash) && same;
    env.check(same, name("StagingCopyBatch: buffer, RGBA8, BC7 two-layer and COMMON copies read back exact"));
    env.result("staging.copy_batch", hash);

    // no barriers at all
    nvdx12::StagingCopyBatch   plain;
    nvdx12::BufferRange        sp5;
    const uint64_t             size5  = stage(mp, 0, 0, 1, {}, {16, 4, 1}, sp5);
    const D3D12_BARRIER_LAYOUT before = p.layout;
    env.check(plain.addImageCopy(sp5.buffer, sp5.offset, p, kSR, size5, {}, {}, {16, 4, 1}) == S_OK
                  && plain.pre.imageBarriers.empty() && plain.post.imageBarriers.empty() && p.layout == before,
              name("StagingCopyBatch: without layout barriers nothing is transitioned"));
    plain.reset();
    env.check(plain.isAppendedEmpty() && plain.stagingSize == 0, name("StagingCopyBatch: reset clears the batch"));
  }
  staging.deinit();
  env.alloc.destroyImage(p);
  env.alloc.destroyImage(q);
  env.alloc.destroyImage(r);
  env.alloc.destroyImage(s);
  env.alloc.destroyBuffer(dev);
  env.alloc.destroyBuffer(rb);
}

}  // namespace

void runStagingSuite(const TestEnv& env)
{
  std::mt19937_64 rng = env.rng("staging");
  Direct          d(env);
  if(!env.check(d.init(), name("direct command pools")))
  {
    return;
  }
  testImageFormats(env, d, rng);
  testCopyBatch(env, d, rng);
  d.deinit();
}
