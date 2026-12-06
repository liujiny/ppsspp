// Copyright (c) 2026- PPSSPP Project.
// Licensed under GPL 2.0 or later, see the other GPU backends.

#pragma once

#include <map>
#include <unordered_map>
#include <vector>

#include "GPU/GPU.h"
#include "GPU/Common/TextureCacheCommon.h"

class FramebufferManagerGX2;

// Textures are thin3d textures, bound through thin3d like the framebuffers, so the draw engine
// finds everything in thin3d's texture slots (GX2NativeContext::BoundTexture).
// For now: RGBA8888 only (no 16-bit formats), the top mip level only.
class TextureCacheGX2 : public TextureCacheCommon {
public:
	TextureCacheGX2(Draw::DrawContext *draw, Draw2D *draw2D);
	~TextureCacheGX2();

	void SetFramebufferManager(FramebufferManagerGX2 *fbManager);
	void ForgetLastTexture() override;

	void DeviceLost() override;
	void DeviceRestore(Draw::DrawContext *draw) override;
	static void UnswizzleBand(u32 *dest, u32 destPitch, const u8 *texptr, u32 bufw) {
		UnswizzleFromMem(dest, destPitch, texptr, bufw, 8, 0);
	}

protected:
	void BindTexture(TexCacheEntry *entry) override;
	void Unbind() override;
	void ReleaseTexture(TexCacheEntry *entry, bool delete_them) override;
	void BindAsClutTexture(Draw::Texture *tex, bool smooth) override;
	void ApplySamplerByKey(const SamplerCacheKey &key) override;
	void *GetNativeTextureView(const TexCacheEntry *entry, bool flat) const override;

private:
	void BuildTexture(TexCacheEntry *const entry) override;
	void DestroySamplers();
	void DestroyDynamicTextures();

	struct DynamicTexSlot {
		Draw::Texture *tex[2]{};
		int curIdx = 0;
		int w = 0, h = 0, bufw = 0;
		bool swizzled = false;
		int lastUpdatedFlip = -1;
		std::vector<u8> srcSnap;
		std::vector<u8> dirtyBands[2];
		std::vector<u8> unswizzleTmp;
	};
	std::unordered_map<u32, DynamicTexSlot> dynamicTexCache_;

	std::map<SamplerCacheKey, Draw::SamplerState *> samplerCache_;
	bool lastSamplerKeyValid_ = false;
	SamplerCacheKey lastSamplerKey_{};
	Draw::SamplerState *lastSamplerState_ = nullptr;
	Draw::SamplerState *samplerPointClamp_ = nullptr;
	Draw::SamplerState *samplerLinearClamp_ = nullptr;
};
