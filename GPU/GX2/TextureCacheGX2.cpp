// Copyright (c) 2026- PPSSPP Project.
// Licensed under GPL 2.0 or later, see the other GPU backends.

#include <algorithm>
#include <atomic>
#include <cstring>

#include <coreinit/cache.h>
#include <coreinit/event.h>
#include <coreinit/thread.h>
#include <gx2/mem.h>
#include "Common/GPU/GX2/GX2CmdQueue.h"
#include <gx2/texture.h>

#include "Common/GPU/thin3d.h"
#include "Common/Log.h"
#include "Common/MemoryUtil.h"
#include "Common/TimeUtil.h"
#include "Core/System.h"
#include "GPU/GPUState.h"
#include "GPU/Common/DrawEngineCommon.h"
#include "GPU/GX2/TextureCacheGX2.h"
#include "GPU/GX2/FramebufferManagerGX2.h"

static inline void Expand4To8BitsFast(u8 *dest, const u8 *src, int srcWidth) {
	int i = 0;
	const int pairs = (srcWidth + 1) / 2;
	while (i + 4 <= pairs) {
		u8 b0 = src[i + 0];
		u8 b1 = src[i + 1];
		u8 b2 = src[i + 2];
		u8 b3 = src[i + 3];
		dest[0] = b0 & 0xF;
		dest[1] = b0 >> 4;
		dest[2] = b1 & 0xF;
		dest[3] = b1 >> 4;
		dest[4] = b2 & 0xF;
		dest[5] = b2 >> 4;
		dest[6] = b3 & 0xF;
		dest[7] = b3 >> 4;
		dest += 8;
		i += 4;
	}
	for (; i < pairs; i++) {
		u8 b = src[i];
		dest[0] = b & 0xF;
		dest[1] = b >> 4;
		dest += 2;
	}
}

namespace {

struct TexDecodeJob {
	const u8 *src = nullptr;
	u8 *dstBase = nullptr;
	u32 dstPitch = 0;
	u32 rowSrcBytes = 0;
	int w = 0;
	int bufw = 0;
	bool swizzled = false;
	const int *bandIndices = nullptr;
	int bandCount = 0;
};

struct WiiUTexWorkerPool {
	static constexpr int kNumWorkers = 2;
	static constexpr uint32_t kStackSize = 16384;

	OSThread threads[kNumWorkers]{};
	alignas(16) uint8_t stacks[kNumWorkers][kStackSize]{};
	OSEvent wakeEvents[kNumWorkers]{};
	std::atomic<int> doneFlags[kNumWorkers]{};
	std::atomic<bool> stop{ false };
	bool initialized = false;

	TexDecodeJob jobs[kNumWorkers]{};
	int ranges[kNumWorkers][2]{};
	std::vector<u8> unswizzleTmps[kNumWorkers];

	void Init() {
		if (initialized)
			return;
		stop.store(false, std::memory_order_relaxed);
		static const OSThreadAttributes attrs[kNumWorkers] = {
			OS_THREAD_ATTRIB_AFFINITY_CPU0,
			OS_THREAD_ATTRIB_AFFINITY_CPU2,
		};
		for (int i = 0; i < kNumWorkers; i++) {
			OSInitEvent(&wakeEvents[i], FALSE, OS_EVENT_MODE_AUTO);
			doneFlags[i].store(1, std::memory_order_relaxed);
			unswizzleTmps[i].resize(16384);
			uintptr_t arg = (uintptr_t)this | (uintptr_t)i;
			OSCreateThread(&threads[i], WorkerEntry, (int32_t)arg, (void *)(uintptr_t)i,
				stacks[i] + kStackSize, kStackSize, 15, attrs[i]);
			OSResumeThread(&threads[i]);
		}
		initialized = true;
	}

	void Shutdown() {
		if (!initialized)
			return;
		stop.store(true, std::memory_order_release);
		for (int i = 0; i < kNumWorkers; i++) {
			OSSignalEvent(&wakeEvents[i]);
			int ret = 0;
			OSJoinThread(&threads[i], &ret);
		}
		initialized = false;
	}

	static void RunSlice(const TexDecodeJob &job, int idxStart, int idxEnd, std::vector<u8> &tmp) {
		const u32 bandSrcBytes = job.rowSrcBytes * 8;
		if (job.swizzled && tmp.size() < bandSrcBytes)
			tmp.resize(bandSrcBytes);
		for (int idx = idxStart; idx < idxEnd; idx++) {
			const int b = job.bandIndices ? job.bandIndices[idx] : idx;
			const u8 *bandSrc = job.src + (u32)b * bandSrcBytes;
			const u8 *linearBand = bandSrc;
			if (job.swizzled) {
				TextureCacheGX2::UnswizzleBand((u32 *)tmp.data(), job.rowSrcBytes, bandSrc, job.bufw);
				linearBand = tmp.data();
			}
			const int copyW = std::min(job.w, job.bufw);
			const int yBase = b * 8;
			for (int r = 0; r < 8; r++) {
				Expand4To8BitsFast(job.dstBase + (yBase + r) * job.dstPitch, linearBand + r * job.rowSrcBytes, copyW);
			}
			DCStoreRangeNoSync(job.dstBase + (u32)yBase * job.dstPitch, 8u * job.dstPitch);
		}
	}

	static int WorkerEntry(int argc, void *argv) {
		WiiUTexWorkerPool *self = (WiiUTexWorkerPool *)((uintptr_t)argc & ~3ULL);
		int id = (int)((uintptr_t)argv & 3);
		for (;;) {
			OSWaitEvent(&self->wakeEvents[id]);
			if (self->stop.load(std::memory_order_acquire))
				break;
			RunSlice(self->jobs[id], self->ranges[id][0], self->ranges[id][1], self->unswizzleTmps[id]);
			__asm__ volatile("sync" ::: "memory");
			self->doneFlags[id].store(1, std::memory_order_release);
		}
		return 0;
	}

	void Dispatch(const TexDecodeJob &job, std::vector<u8> &mainTmp) {
		Init();
		const int total = job.bandCount;
		const int s0 = total / 3;
		const int s1 = (total * 2) / 3;

		jobs[0] = job;
		ranges[0][0] = 0;
		ranges[0][1] = s0;
		doneFlags[0].store(0, std::memory_order_relaxed);

		jobs[1] = job;
		ranges[1][0] = s0;
		ranges[1][1] = s1;
		doneFlags[1].store(0, std::memory_order_relaxed);

		__sync_synchronize();
		OSSignalEvent(&wakeEvents[0]);
		OSSignalEvent(&wakeEvents[1]);

		RunSlice(job, s1, total, mainTmp);

		while (doneFlags[0].load(std::memory_order_acquire) == 0 ||
			doneFlags[1].load(std::memory_order_acquire) == 0) {
			__asm__ volatile("" ::: "memory");
		}
	}
};

static WiiUTexWorkerPool g_texWorkerPool;

}  // namespace

TextureCacheGX2::TextureCacheGX2(Draw::DrawContext *draw, Draw2D *draw2D)
	: TextureCacheCommon(draw, draw2D) {
}

TextureCacheGX2::~TextureCacheGX2() {
	g_texWorkerPool.Shutdown();
	Clear(true);
	DestroyDynamicTextures();
	DestroySamplers();
}

void TextureCacheGX2::DestroyDynamicTextures() {
	for (auto &[_, slot] : dynamicTexCache_) {
		if (slot.tex[0]) slot.tex[0]->Release();
		if (slot.tex[1]) slot.tex[1]->Release();
	}
	dynamicTexCache_.clear();
}

void TextureCacheGX2::DestroySamplers() {
	for (auto &[_, s] : samplerCache_)
		s->Release();
	samplerCache_.clear();
	lastSamplerKeyValid_ = false;
	lastSamplerState_ = nullptr;
	if (samplerPointClamp_) samplerPointClamp_->Release();
	if (samplerLinearClamp_) samplerLinearClamp_->Release();
	samplerPointClamp_ = nullptr;
	samplerLinearClamp_ = nullptr;
}

void TextureCacheGX2::DeviceLost() {
	g_texWorkerPool.Shutdown();
	TextureCacheCommon::DeviceLost();
	DestroyDynamicTextures();
	DestroySamplers();
	draw_ = nullptr;
}

void TextureCacheGX2::DeviceRestore(Draw::DrawContext *draw) {
	TextureCacheCommon::DeviceRestore(draw);
}

void TextureCacheGX2::SetFramebufferManager(FramebufferManagerGX2 *fbManager) {
	framebufferManager_ = fbManager;
}

void TextureCacheGX2::ReleaseTexture(TexCacheEntry *entry, bool delete_them) {
	Draw::Texture *tex = (Draw::Texture *)entry->texturePtr;
	if (tex) {
		tex->Release();
		entry->texturePtr = nullptr;
	}
}

void TextureCacheGX2::ForgetLastTexture() {
	Draw::Texture *none = nullptr;
	draw_->BindTextures(0, 1, &none);
}

void TextureCacheGX2::Unbind() {
	ForgetLastTexture();
}

void TextureCacheGX2::BindTexture(TexCacheEntry *entry) {
	Draw::Texture *tex = entry ? (Draw::Texture *)entry->texturePtr : nullptr;
	draw_->BindTextures(TEX_SLOT_PSP_TEXTURE, 1, &tex);
}

void TextureCacheGX2::BindAsClutTexture(Draw::Texture *tex, bool smooth) {
	if (!samplerPointClamp_) {
		Draw::SamplerStateDesc desc{};
		desc.wrapU = desc.wrapV = desc.wrapW = Draw::TextureAddressMode::CLAMP_TO_EDGE;
		desc.magFilter = desc.minFilter = desc.mipFilter = Draw::TextureFilter::NEAREST;
		samplerPointClamp_ = draw_->CreateSamplerState(desc);
		desc.magFilter = desc.minFilter = Draw::TextureFilter::LINEAR;
		samplerLinearClamp_ = draw_->CreateSamplerState(desc);
	}
	draw_->BindTextures(TEX_SLOT_CLUT, 1, &tex);
	Draw::SamplerState *s = smooth ? samplerLinearClamp_ : samplerPointClamp_;
	draw_->BindSamplerStates(TEX_SLOT_CLUT, 1, &s);
}

void TextureCacheGX2::ApplySamplerByKey(const SamplerCacheKey &key) {
	Draw::SamplerState *state;
	if (lastSamplerKeyValid_ && key.fullKey == lastSamplerKey_.fullKey) {
		state = lastSamplerState_;
	} else {
		auto iter = samplerCache_.find(key);
		if (iter != samplerCache_.end()) {
			state = iter->second;
		} else {
			Draw::SamplerStateDesc desc{};
			desc.wrapU = key.sClamp ? Draw::TextureAddressMode::CLAMP_TO_EDGE : Draw::TextureAddressMode::REPEAT;
			desc.wrapV = key.tClamp ? Draw::TextureAddressMode::CLAMP_TO_EDGE : Draw::TextureAddressMode::REPEAT;
			desc.wrapW = Draw::TextureAddressMode::CLAMP_TO_EDGE;
			desc.magFilter = key.magFilt ? Draw::TextureFilter::LINEAR : Draw::TextureFilter::NEAREST;
			desc.minFilter = key.minFilt ? Draw::TextureFilter::LINEAR : Draw::TextureFilter::NEAREST;
			desc.mipFilter = key.mipFilt ? Draw::TextureFilter::LINEAR : Draw::TextureFilter::NEAREST;
			desc.maxAniso = key.aniso ? (float)(1 << key.anisoLevel) : 1.0f;
			state = draw_->CreateSamplerState(desc);
			samplerCache_[key] = state;
		}
		lastSamplerKey_ = key;
		lastSamplerState_ = state;
		lastSamplerKeyValid_ = true;
	}
	draw_->BindSamplerStates(TEX_SLOT_PSP_TEXTURE, 1, &state);
}

void *TextureCacheGX2::GetNativeTextureView(const TexCacheEntry *entry, bool flat) const {
	// What thin3d's BindNativeTexture takes: the GX2Texture.
	return (void *)(uintptr_t)draw_->GetNativeObject(Draw::NativeObject::TEXTURE_VIEW, entry->texturePtr);
}

void TextureCacheGX2::BuildTexture(TexCacheEntry *const entry) {
	static uint32_t s_buildCalls = 0, s_dynHits = 0, s_dynSameFlip = 0, s_dynDirtyBands = 0, s_dynTotalBands = 0;
	static double s_prepSec = 0.0, s_loadSec = 0.0, s_createSec = 0.0;
	static double s_lastLog = 0.0;
	const double bt0 = time_now_d();
	BuildTexturePlan plan;
	if (!PrepareBuildTexture(plan, entry)) {
		return;
	}
	const double bt1 = time_now_d();

	Draw::DataFormat dstFmt = plan.decodeToClut8 && !plan.doReplace ? Draw::DataFormat::R8_UNORM : Draw::DataFormat::R8G8B8A8_UNORM;
	const int bpp = dstFmt == Draw::DataFormat::R8_UNORM ? 1 : 4;

	// The top level only, for now.
	int w, h;
	plan.GetMipSize(0, &w, &h);

	// Fast path for frequently updated large CLUT4 textures (e.g. dynamic font atlases):
	// double-buffer two R8_UNORM GX2 textures and incrementally decode/invalidate only changed 8-row bands.
	const int srcLevel = plan.baseLevelSrc;
	const bool swizzled = gstate.isTextureSwizzled();
	const int bufw = GetTextureBufw(srcLevel, entry->addr, (GETextureFormat)entry->format);
	const u32 rowSrcBytes = (u32)(bufw / 2);
	const int curFlip = gpuStats.totals.numFlips;
	const bool canDynamicInc = (dstFmt == Draw::DataFormat::R8_UNORM) &&
		entry->format == GE_TFMT_CLUT4 && !plan.doReplace &&
		w >= 256 && h >= 32 && (h & 7) == 0 && (bufw > 0) && Memory::IsValidAddress(entry->addr);

	if (canDynamicInc) {
		auto &slot = dynamicTexCache_[entry->addr];
		const int numBands = h >> 3;
		const u32 bandSrcBytes = rowSrcBytes * 8;
		const u32 totalSrcBytes = bandSrcBytes * numBands;
		const u8 *src = Memory::GetPointerUnchecked(entry->addr);

		bool needInit = !slot.tex[0] || !slot.tex[1] ||
			slot.w != w || slot.h != h || slot.bufw != bufw || slot.swizzled != swizzled;
		if (!needInit && slot.lastUpdatedFlip == curFlip) {
			// Same texture modified twice in the same flip: fall back to standard allocation so earlier draws aren't overwritten.
			s_dynSameFlip++;
			needInit = false;
		} else {
			if (needInit) {
				if (slot.tex[0]) { slot.tex[0]->Release(); slot.tex[0] = nullptr; }
				if (slot.tex[1]) { slot.tex[1]->Release(); slot.tex[1] = nullptr; }
				slot.w = w;
				slot.h = h;
				slot.bufw = bufw;
				slot.swizzled = swizzled;
				slot.curIdx = 0;
				slot.srcSnap.resize(totalSrcBytes);
				memcpy(slot.srcSnap.data(), src, totalSrcBytes);
				slot.dirtyBands[0].assign(numBands, 1);
				slot.dirtyBands[1].assign(numBands, 1);
				if (swizzled)
					slot.unswizzleTmp.resize(bandSrcBytes);

				Draw::TextureDesc desc{};
				desc.type = Draw::TextureType::LINEAR2D;
				desc.format = dstFmt;
				desc.width = w;
				desc.height = h;
				desc.depth = 1;
				desc.mipLevels = 1;
				desc.tag = "game_dyn";
				slot.tex[0] = draw_->CreateTexture(desc);
				slot.tex[1] = draw_->CreateTexture(desc);
				if (bufw < w) {
					for (int k = 0; k < 2; k++) {
						if (slot.tex[k]) {
							GX2Texture *gt = (GX2Texture *)draw_->GetNativeObject(Draw::NativeObject::TEXTURE_VIEW, slot.tex[k]);
							if (gt && gt->surface.image) {
								DCZeroRange(gt->surface.image, gt->surface.imageSize);
							}
						}
					}
				}
			} else {
				for (int b = 0; b < numBands; b++) {
					const u32 off = (u32)b * bandSrcBytes;
					if (memcmp(src + off, slot.srcSnap.data() + off, bandSrcBytes) != 0) {
						memcpy(slot.srcSnap.data() + off, src + off, bandSrcBytes);
						slot.dirtyBands[0][b] = 1;
						slot.dirtyBands[1][b] = 1;
					}
				}
				slot.curIdx ^= 1;
			}

			Draw::Texture *tex = slot.tex[slot.curIdx];
			if (tex) {
				GX2Texture *gxTex = (GX2Texture *)draw_->GetNativeObject(Draw::NativeObject::TEXTURE_VIEW, tex);
				u8 *dstBase = (u8 *)gxTex->surface.image;
				const u32 dstPitch = gxTex->surface.pitch;
				auto &dirty = slot.dirtyBands[slot.curIdx];

				int dirtyList[128];
				int dirtyCount = 0;
				for (int b = 0; b < numBands; b++) {
					if (dirty[b]) {
						if (dirtyCount < 128)
							dirtyList[dirtyCount++] = b;
						dirty[b] = 0;
					}
				}
				if (dirtyCount >= 6) {
					TexDecodeJob job{};
					job.src = src;
					job.dstBase = dstBase;
					job.dstPitch = dstPitch;
					job.rowSrcBytes = rowSrcBytes;
					job.w = w;
					job.bufw = bufw;
					job.swizzled = swizzled;
					job.bandIndices = dirtyList;
					job.bandCount = dirtyCount;
					g_texWorkerPool.Dispatch(job, slot.unswizzleTmp);
					GX2Q_Invalidate(GX2_INVALIDATE_MODE_TEXTURE, dstBase, gxTex->surface.imageSize);
				} else if (dirtyCount > 0) {
					TexDecodeJob job{};
					job.src = src;
					job.dstBase = dstBase;
					job.dstPitch = dstPitch;
					job.rowSrcBytes = rowSrcBytes;
					job.w = w;
					job.bufw = bufw;
					job.swizzled = swizzled;
					job.bandIndices = dirtyList;
					job.bandCount = dirtyCount;
					WiiUTexWorkerPool::RunSlice(job, 0, dirtyCount, slot.unswizzleTmp);
					GX2Q_Invalidate(GX2_INVALIDATE_MODE_TEXTURE, dstBase, gxTex->surface.imageSize);
				}

				slot.lastUpdatedFlip = curFlip;
				tex->AddRef();
				entry->texturePtr = tex;
				entry->status |= TexStatus::NO_MIPS;
				s_dynHits++;
				s_dynDirtyBands += dirtyCount;
				s_dynTotalBands += numBands;
				s_buildCalls++;
				s_prepSec += bt1 - bt0;
				s_createSec += time_now_d() - bt1;
				double now = time_now_d();
				if (now - s_lastLog >= 2.0) {
					NOTICE_LOG(Log::G3D, "GX2 BuildTexture: %u calls (dyn=%u sameFlip=%u bands=%u/%u), %.2f ms (prep %.2f, load %.2f, create %.2f, last %dx%d fmt=%d)",
						s_buildCalls, s_dynHits, s_dynSameFlip, s_dynDirtyBands, s_dynTotalBands,
						(s_prepSec + s_loadSec + s_createSec) * 1000.0,
						s_prepSec * 1000.0, s_loadSec * 1000.0, s_createSec * 1000.0,
						w, h, (int)entry->format);
					s_buildCalls = s_dynHits = s_dynSameFlip = s_dynDirtyBands = s_dynTotalBands = 0;
					s_prepSec = s_loadSec = s_createSec = 0.0;
					s_lastLog = now;
				}
				return;
			}
		}
	}

	const double bt2 = time_now_d();

	Draw::TextureDesc desc{};
	desc.type = Draw::TextureType::LINEAR2D;
	desc.format = dstFmt;
	desc.width = w;
	desc.height = h;
	desc.depth = 1;
	desc.mipLevels = 1;
	desc.tag = "game";
	desc.initDataCallback = [&](uint8_t *dst, const uint8_t *src, int cw, int ch, int cd, int dstByteStride, int dstSliceByteStride) -> bool {
		LoadTextureLevel(*entry, dst, 0, dstByteStride, plan, plan.baseLevelSrc, dstFmt, TexDecodeFlags{});
		return true;
	};
	Draw::Texture *tex = draw_->CreateTexture(desc);
	if (!tex) {
		return;
	}
	const double bt3 = time_now_d();

	entry->texturePtr = tex;
	entry->status |= TexStatus::NO_MIPS;
	if (plan.doReplace) {
		entry->SetAlphaStatus(plan.replaced->AlphaStatus());
	}
	static int s_512Log = 0;
	if (entry->format == GE_TFMT_CLUT4 && w >= 256 && s_512Log < 25) {
		s_512Log++;
		NOTICE_LOG(Log::G3D, "GX2 BigCLUT4 #%d: addr=%08x %dx%d clut=%08x hash=%08x ms=%.2f",
			s_512Log, entry->addr, w, h, entry->cluthash, entry->fullhash, (bt3 - bt0) * 1000.0);
	}
	s_buildCalls++;
	s_prepSec += bt1 - bt0;
	s_loadSec += bt2 - bt1;
	s_createSec += bt3 - bt2;
	double now = time_now_d();
	if (now - s_lastLog >= 2.0) {
		NOTICE_LOG(Log::G3D, "GX2 BuildTexture: %u calls (dyn=%u sameFlip=%u bands=%u/%u), %.2f ms (prep %.2f, load %.2f, create %.2f, last %dx%d fmt=%d)",
			s_buildCalls, s_dynHits, s_dynSameFlip, s_dynDirtyBands, s_dynTotalBands,
			(s_prepSec + s_loadSec + s_createSec) * 1000.0,
			s_prepSec * 1000.0, s_loadSec * 1000.0, s_createSec * 1000.0,
			w, h, (int)entry->format);
		s_buildCalls = s_dynHits = s_dynSameFlip = s_dynDirtyBands = s_dynTotalBands = 0;
		s_prepSec = s_loadSec = s_createSec = 0.0;
		s_lastLog = now;
	}
}
