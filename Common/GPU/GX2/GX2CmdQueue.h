#pragma once

#include "ppsspp_config.h"

#if PPSSPP_API(GX2)

#include <cstdint>
#include <mutex>
#include <vector>
#include <coreinit/cache.h>
#include <gx2/clear.h>
#include <gx2/context.h>
#include <gx2/draw.h>
#include <gx2/mem.h>
#include <gx2/registers.h>
#include <gx2/sampler.h>
#include <gx2/shaders.h>
#include <gx2/surface.h>
#include <gx2/texture.h>

enum class GX2CmdOp : uint8_t {
	SetContextState,
	SetColorBuffer,
	SetDepthBuffer,
	SetViewport,
	SetScissor,
	ClearColor,
	ClearDepthStencilEx,
	CopySurfaceEx,
	SetShaderMode,
	SetFetchShader,
	SetVertexShader,
	SetPixelShader,
	SetBlendControl,
	SetColorControl,
	SetTargetChannelMasks,
	SetBlendConstantColor,
	SetAlphaTest,
	SetDepthStencilControl,
	SetStencilMask,
	SetCullOnlyControl,
	SetRasterizerClipControlEx,
	SetPixelTexture,
	SetPixelSampler,
	SetVertexUniformBlock,
	SetPixelUniformBlock,
	SetAttribBuffer,
	DrawEx,
	DrawIndexedEx,
	Invalidate,
};

struct GX2CmdCopySurf {
	GX2Surface *src;
	uint32_t srcLvl;
	GX2Surface *dst;
	uint32_t dstLvl;
	GX2Rect rect;
	GX2Point point;
};

struct GX2Cmd {
	GX2CmdOp op;
	union {
		struct { GX2ContextState *ctx; } setCtx;
		struct { GX2ColorBuffer *cb; GX2RenderTarget rt; } setColorBuf;
		struct { GX2DepthBuffer *db; } setDepthBuf;
		struct { float x, y, w, h, minZ, maxZ; } setViewport;
		struct { uint32_t x, y, w, h; } setScissor;
		struct { GX2ColorBuffer *cb; float r, g, b, a; } clearColor;
		struct { GX2DepthBuffer *db; float depth; uint8_t stencil; uint8_t flags; } clearDS;
		struct { uint32_t idx; } copySurf;
		struct { GX2ShaderMode mode; } setShaderMode;
		struct { const GX2FetchShader *fs; } setFetch;
		struct { const GX2VertexShader *vs; } setVS;
		struct { const GX2PixelShader *ps; } setPS;
		struct {
			uint8_t rt;
			uint8_t srcC, dstC, eqC;
			uint8_t sepA;
			uint8_t srcA, dstA, eqA;
		} setBlend;
		struct { uint8_t logicOp; uint8_t blendMask; uint8_t multiWrite; uint8_t colorBuf; } setColorCtrl;
		struct { uint8_t m0; } setChannelMasks;
		struct { float r, g, b, a; } setBlendConst;
		struct { uint8_t enable; uint8_t func; float ref; } setAlphaTest;
		struct {
			uint8_t dt, dw, df, st, bf;
			uint8_t sf, sp, szf, sfail;
			uint8_t bsf, bsp, bszf, bsfail;
		} setDS;
		struct { uint8_t fm, fw, fr, bm, bw, br; } setStencilMask;
		struct { uint8_t ff; uint8_t cullFront, cullBack; } setCull;
		struct { uint8_t raster, zclip, halfZ; } setClipCtrl;
		struct { uint32_t texIdx; uint32_t loc; } setTex;
		struct { uint32_t samplerIdx; uint32_t loc; } setSampler;
		struct { uint32_t loc, size; const void *ptr; } setUB;
		struct { uint32_t idx, size, stride; const void *ptr; } setAttrib;
		struct { uint32_t prim; uint32_t count, offset, numInst; } draw;
		struct { uint32_t prim; uint32_t count; uint32_t idxType; const void *inds; uint32_t baseVert, numInst; } drawIdx;
		struct { uint32_t mode; void *addr; uint32_t size; } invalidate;
	};
};

struct GX2CmdBatch {
	std::vector<GX2Cmd> cmds;
	std::vector<GX2Texture> texs;
	std::vector<GX2Sampler> samplers;
	std::vector<GX2CmdCopySurf> copySurfs;
};

inline bool g_gx2QueueRecording = false;
inline GX2CmdBatch g_gx2RecBatch;
inline std::mutex g_gx2BatchMutex;
inline std::vector<GX2CmdBatch> g_gx2ReadyBatches;
inline std::vector<GX2CmdBatch> g_gx2FreeBatches;

inline void GX2CmdQueueReplayBatch(const GX2CmdBatch &b) {
	for (const GX2Cmd &c : b.cmds) {
		switch (c.op) {
		case GX2CmdOp::SetContextState:
			GX2SetContextState(c.setCtx.ctx);
			break;
		case GX2CmdOp::SetColorBuffer:
			GX2SetColorBuffer(c.setColorBuf.cb, c.setColorBuf.rt);
			break;
		case GX2CmdOp::SetDepthBuffer:
			GX2SetDepthBuffer(c.setDepthBuf.db);
			break;
		case GX2CmdOp::SetViewport:
			GX2SetViewport(c.setViewport.x, c.setViewport.y, c.setViewport.w, c.setViewport.h, c.setViewport.minZ, c.setViewport.maxZ);
			break;
		case GX2CmdOp::SetScissor:
			GX2SetScissor(c.setScissor.x, c.setScissor.y, c.setScissor.w, c.setScissor.h);
			break;
		case GX2CmdOp::ClearColor:
			GX2ClearColor(c.clearColor.cb, c.clearColor.r, c.clearColor.g, c.clearColor.b, c.clearColor.a);
			break;
		case GX2CmdOp::ClearDepthStencilEx:
			GX2ClearDepthStencilEx(c.clearDS.db, c.clearDS.depth, c.clearDS.stencil, (GX2ClearFlags)c.clearDS.flags);
			break;
		case GX2CmdOp::CopySurfaceEx: {
			const GX2CmdCopySurf &cs = b.copySurfs[c.copySurf.idx];
			GX2Rect r = cs.rect;
			GX2Point p = cs.point;
			GX2CopySurfaceEx(cs.src, cs.srcLvl, 0, cs.dst, cs.dstLvl, 0, 1, &r, &p);
			break;
		}
		case GX2CmdOp::SetShaderMode:
			GX2SetShaderMode(c.setShaderMode.mode);
			break;
		case GX2CmdOp::SetFetchShader:
			GX2SetFetchShader(c.setFetch.fs);
			break;
		case GX2CmdOp::SetVertexShader:
			GX2SetVertexShader(c.setVS.vs);
			break;
		case GX2CmdOp::SetPixelShader:
			GX2SetPixelShader(c.setPS.ps);
			break;
		case GX2CmdOp::SetBlendControl:
			GX2SetBlendControl((GX2RenderTarget)c.setBlend.rt, (GX2BlendMode)c.setBlend.srcC, (GX2BlendMode)c.setBlend.dstC, (GX2BlendCombineMode)c.setBlend.eqC,
				(BOOL)c.setBlend.sepA, (GX2BlendMode)c.setBlend.srcA, (GX2BlendMode)c.setBlend.dstA, (GX2BlendCombineMode)c.setBlend.eqA);
			break;
		case GX2CmdOp::SetColorControl:
			GX2SetColorControl((GX2LogicOp)c.setColorCtrl.logicOp, c.setColorCtrl.blendMask, (BOOL)c.setColorCtrl.multiWrite, (BOOL)c.setColorCtrl.colorBuf);
			break;
		case GX2CmdOp::SetTargetChannelMasks:
			GX2SetTargetChannelMasks((GX2ChannelMask)c.setChannelMasks.m0, (GX2ChannelMask)0, (GX2ChannelMask)0, (GX2ChannelMask)0,
				(GX2ChannelMask)0, (GX2ChannelMask)0, (GX2ChannelMask)0, (GX2ChannelMask)0);
			break;
		case GX2CmdOp::SetBlendConstantColor:
			GX2SetBlendConstantColor(c.setBlendConst.r, c.setBlendConst.g, c.setBlendConst.b, c.setBlendConst.a);
			break;
		case GX2CmdOp::SetAlphaTest:
			GX2SetAlphaTest((BOOL)c.setAlphaTest.enable, (GX2CompareFunction)c.setAlphaTest.func, c.setAlphaTest.ref);
			break;
		case GX2CmdOp::SetDepthStencilControl:
			GX2SetDepthStencilControl((BOOL)c.setDS.dt, (BOOL)c.setDS.dw, (GX2CompareFunction)c.setDS.df, (BOOL)c.setDS.st, (BOOL)c.setDS.bf,
				(GX2CompareFunction)c.setDS.sf, (GX2StencilFunction)c.setDS.sp, (GX2StencilFunction)c.setDS.szf, (GX2StencilFunction)c.setDS.sfail,
				(GX2CompareFunction)c.setDS.bsf, (GX2StencilFunction)c.setDS.bsp, (GX2StencilFunction)c.setDS.bszf, (GX2StencilFunction)c.setDS.bsfail);
			break;
		case GX2CmdOp::SetStencilMask:
			GX2SetStencilMask(c.setStencilMask.fm, c.setStencilMask.fw, c.setStencilMask.fr, c.setStencilMask.bm, c.setStencilMask.bw, c.setStencilMask.br);
			break;
		case GX2CmdOp::SetCullOnlyControl:
			GX2SetCullOnlyControl((GX2FrontFace)c.setCull.ff, (BOOL)c.setCull.cullFront, (BOOL)c.setCull.cullBack);
			break;
		case GX2CmdOp::SetRasterizerClipControlEx:
			GX2SetRasterizerClipControlEx((BOOL)c.setClipCtrl.raster, (BOOL)c.setClipCtrl.zclip, (BOOL)c.setClipCtrl.halfZ);
			break;
		case GX2CmdOp::SetPixelTexture:
			GX2SetPixelTexture(&b.texs[c.setTex.texIdx], c.setTex.loc);
			break;
		case GX2CmdOp::SetPixelSampler:
			GX2SetPixelSampler(&b.samplers[c.setSampler.samplerIdx], c.setSampler.loc);
			break;
		case GX2CmdOp::SetVertexUniformBlock:
			GX2SetVertexUniformBlock(c.setUB.loc, c.setUB.size, c.setUB.ptr);
			break;
		case GX2CmdOp::SetPixelUniformBlock:
			GX2SetPixelUniformBlock(c.setUB.loc, c.setUB.size, c.setUB.ptr);
			break;
		case GX2CmdOp::SetAttribBuffer:
			GX2SetAttribBuffer(c.setAttrib.idx, c.setAttrib.size, c.setAttrib.stride, c.setAttrib.ptr);
			break;
		case GX2CmdOp::DrawEx:
			GX2DrawEx((GX2PrimitiveMode)c.draw.prim, c.draw.count, c.draw.offset, c.draw.numInst);
			break;
		case GX2CmdOp::DrawIndexedEx:
			GX2DrawIndexedEx((GX2PrimitiveMode)c.drawIdx.prim, c.drawIdx.count, (GX2IndexType)c.drawIdx.idxType, c.drawIdx.inds, c.drawIdx.baseVert, c.drawIdx.numInst);
			break;
		case GX2CmdOp::Invalidate:
			GX2Invalidate((GX2InvalidateMode)c.invalidate.mode, c.invalidate.addr, c.invalidate.size);
			break;
		}
	}
}

// Called on Core 2 to publish accumulated commands for Core 1 streaming replay.
inline void GX2CmdQueuePublishBatch() {
	if (g_gx2RecBatch.cmds.empty())
		return;
	__asm__ volatile("sync" ::: "memory");
	GX2CmdBatch next;
	{
		std::lock_guard<std::mutex> lock(g_gx2BatchMutex);
		if (!g_gx2FreeBatches.empty()) {
			next = std::move(g_gx2FreeBatches.back());
			g_gx2FreeBatches.pop_back();
		}
		g_gx2ReadyBatches.push_back(std::move(g_gx2RecBatch));
	}
	next.cmds.clear();
	next.texs.clear();
	next.samplers.clear();
	next.copySurfs.clear();
	if (next.cmds.capacity() < 512) next.cmds.reserve(512);
	if (next.texs.capacity() < 128) next.texs.reserve(128);
	if (next.samplers.capacity() < 64) next.samplers.reserve(64);
	g_gx2RecBatch = std::move(next);
}

inline void GX2CmdQueueBegin() {
	if (g_gx2RecBatch.cmds.capacity() < 512) g_gx2RecBatch.cmds.reserve(512);
	if (g_gx2RecBatch.texs.capacity() < 128) g_gx2RecBatch.texs.reserve(128);
	if (g_gx2RecBatch.samplers.capacity() < 64) g_gx2RecBatch.samplers.reserve(64);
	g_gx2RecBatch.cmds.clear();
	g_gx2RecBatch.texs.clear();
	g_gx2RecBatch.samplers.clear();
	g_gx2RecBatch.copySurfs.clear();
	g_gx2QueueRecording = true;
}

inline void GX2CmdQueueEnd() {
	g_gx2QueueRecording = false;
	GX2CmdQueuePublishBatch();
}

// Called on Core 1 to drain and replay any ready batches (safe while Core 2 is still recording!).
inline bool GX2CmdQueueDrainReady() {
	std::vector<GX2CmdBatch> local;
	{
		std::lock_guard<std::mutex> lock(g_gx2BatchMutex);
		if (g_gx2ReadyBatches.empty())
			return false;
		local.swap(g_gx2ReadyBatches);
	}
	for (auto &b : local) {
		GX2CmdQueueReplayBatch(b);
		b.cmds.clear();
		b.texs.clear();
		b.samplers.clear();
		b.copySurfs.clear();
	}
	{
		std::lock_guard<std::mutex> lock(g_gx2BatchMutex);
		for (auto &b : local) {
			if (g_gx2FreeBatches.size() < 16)
				g_gx2FreeBatches.push_back(std::move(b));
		}
	}
	return true;
}

inline void GX2CmdQueueFlush() {
	GX2CmdQueueDrainReady();
}

inline void GX2Q_MaybePublish() {
	if (g_gx2RecBatch.cmds.size() >= 256) {
		GX2CmdQueuePublishBatch();
	}
}

inline GX2Cmd &GX2Q_Push(GX2CmdOp op) {
	g_gx2RecBatch.cmds.emplace_back();
	GX2Cmd &c = g_gx2RecBatch.cmds.back();
	c.op = op;
	return c;
}

inline void GX2Q_SetContextState(GX2ContextState *ctx) {
	if (!g_gx2QueueRecording) { GX2SetContextState(ctx); return; }
	GX2Q_Push(GX2CmdOp::SetContextState).setCtx = { ctx };
}
inline void GX2Q_SetColorBuffer(GX2ColorBuffer *cb, GX2RenderTarget rt) {
	if (!g_gx2QueueRecording) { GX2SetColorBuffer(cb, rt); return; }
	GX2Q_Push(GX2CmdOp::SetColorBuffer).setColorBuf = { cb, rt };
}
inline void GX2Q_SetDepthBuffer(GX2DepthBuffer *db) {
	if (!g_gx2QueueRecording) { GX2SetDepthBuffer(db); return; }
	GX2Q_Push(GX2CmdOp::SetDepthBuffer).setDepthBuf = { db };
}
inline void GX2Q_SetViewport(float x, float y, float w, float h, float minZ, float maxZ) {
	if (!g_gx2QueueRecording) { GX2SetViewport(x, y, w, h, minZ, maxZ); return; }
	GX2Q_Push(GX2CmdOp::SetViewport).setViewport = { x, y, w, h, minZ, maxZ };
}
inline void GX2Q_SetScissor(uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
	if (!g_gx2QueueRecording) { GX2SetScissor(x, y, w, h); return; }
	GX2Q_Push(GX2CmdOp::SetScissor).setScissor = { x, y, w, h };
}
inline void GX2Q_ClearColor(GX2ColorBuffer *cb, float r, float g, float b, float a) {
	if (!g_gx2QueueRecording) { GX2ClearColor(cb, r, g, b, a); return; }
	GX2Q_Push(GX2CmdOp::ClearColor).clearColor = { cb, r, g, b, a };
}
inline void GX2Q_ClearDepthStencilEx(GX2DepthBuffer *db, float depth, uint8_t stencil, GX2ClearFlags flags) {
	if (!g_gx2QueueRecording) { GX2ClearDepthStencilEx(db, depth, stencil, flags); return; }
	GX2Q_Push(GX2CmdOp::ClearDepthStencilEx).clearDS = { db, depth, stencil, (uint8_t)flags };
}
inline void GX2Q_CopySurfaceEx(GX2Surface *src, uint32_t srcLvl, uint32_t srcSlice, GX2Surface *dst, uint32_t dstLvl, uint32_t dstSlice, uint32_t numRects, GX2Rect *rect, GX2Point *point) {
	if (!g_gx2QueueRecording) { GX2CopySurfaceEx(src, srcLvl, srcSlice, dst, dstLvl, dstSlice, numRects, rect, point); return; }
	uint32_t idx = (uint32_t)g_gx2RecBatch.copySurfs.size();
	g_gx2RecBatch.copySurfs.push_back({ src, srcLvl, dst, dstLvl, *rect, *point });
	GX2Q_Push(GX2CmdOp::CopySurfaceEx).copySurf = { idx };
}
inline void GX2Q_SetShaderMode(GX2ShaderMode mode) {
	if (!g_gx2QueueRecording) { GX2SetShaderMode(mode); return; }
	GX2Q_Push(GX2CmdOp::SetShaderMode).setShaderMode = { mode };
}
inline void GX2Q_SetFetchShader(const GX2FetchShader *fs) {
	if (!g_gx2QueueRecording) { GX2SetFetchShader(fs); return; }
	GX2Q_Push(GX2CmdOp::SetFetchShader).setFetch = { fs };
}
inline void GX2Q_SetVertexShader(const GX2VertexShader *vs) {
	if (!g_gx2QueueRecording) { GX2SetVertexShader(vs); return; }
	GX2Q_Push(GX2CmdOp::SetVertexShader).setVS = { vs };
}
inline void GX2Q_SetPixelShader(const GX2PixelShader *ps) {
	if (!g_gx2QueueRecording) { GX2SetPixelShader(ps); return; }
	GX2Q_Push(GX2CmdOp::SetPixelShader).setPS = { ps };
}
inline void GX2Q_SetBlendControl(GX2RenderTarget rt, GX2BlendMode srcC, GX2BlendMode dstC, GX2BlendCombineMode eqC, BOOL sepA, GX2BlendMode srcA, GX2BlendMode dstA, GX2BlendCombineMode eqA) {
	if (!g_gx2QueueRecording) { GX2SetBlendControl(rt, srcC, dstC, eqC, sepA, srcA, dstA, eqA); return; }
	GX2Q_Push(GX2CmdOp::SetBlendControl).setBlend = { (uint8_t)rt, (uint8_t)srcC, (uint8_t)dstC, (uint8_t)eqC, (uint8_t)sepA, (uint8_t)srcA, (uint8_t)dstA, (uint8_t)eqA };
}
inline void GX2Q_SetColorControl(GX2LogicOp logicOp, uint8_t blendMask, BOOL multiWrite, BOOL colorBuf) {
	if (!g_gx2QueueRecording) { GX2SetColorControl(logicOp, blendMask, multiWrite, colorBuf); return; }
	GX2Q_Push(GX2CmdOp::SetColorControl).setColorCtrl = { (uint8_t)logicOp, blendMask, (uint8_t)multiWrite, (uint8_t)colorBuf };
}
inline void GX2Q_SetTargetChannelMasks(GX2ChannelMask m0, GX2ChannelMask, GX2ChannelMask, GX2ChannelMask, GX2ChannelMask, GX2ChannelMask, GX2ChannelMask, GX2ChannelMask) {
	if (!g_gx2QueueRecording) {
		GX2SetTargetChannelMasks(m0, (GX2ChannelMask)0, (GX2ChannelMask)0, (GX2ChannelMask)0,
			(GX2ChannelMask)0, (GX2ChannelMask)0, (GX2ChannelMask)0, (GX2ChannelMask)0);
		return;
	}
	GX2Q_Push(GX2CmdOp::SetTargetChannelMasks).setChannelMasks = { (uint8_t)m0 };
}
inline void GX2Q_SetBlendConstantColor(float r, float g, float b, float a) {
	if (!g_gx2QueueRecording) { GX2SetBlendConstantColor(r, g, b, a); return; }
	GX2Q_Push(GX2CmdOp::SetBlendConstantColor).setBlendConst = { r, g, b, a };
}
inline void GX2Q_SetAlphaTest(BOOL enable, GX2CompareFunction func, float ref) {
	if (!g_gx2QueueRecording) { GX2SetAlphaTest(enable, func, ref); return; }
	GX2Q_Push(GX2CmdOp::SetAlphaTest).setAlphaTest = { (uint8_t)enable, (uint8_t)func, ref };
}
inline void GX2Q_SetDepthStencilControl(BOOL dt, BOOL dw, GX2CompareFunction df, BOOL st, BOOL bf,
	GX2CompareFunction sf, GX2StencilFunction sp, GX2StencilFunction szf, GX2StencilFunction sfail,
	GX2CompareFunction bsf, GX2StencilFunction bsp, GX2StencilFunction bszf, GX2StencilFunction bsfail) {
	if (!g_gx2QueueRecording) {
		GX2SetDepthStencilControl(dt, dw, df, st, bf, sf, sp, szf, sfail, bsf, bsp, bszf, bsfail);
		return;
	}
	GX2Q_Push(GX2CmdOp::SetDepthStencilControl).setDS = {
		(uint8_t)dt, (uint8_t)dw, (uint8_t)df, (uint8_t)st, (uint8_t)bf,
		(uint8_t)sf, (uint8_t)sp, (uint8_t)szf, (uint8_t)sfail,
		(uint8_t)bsf, (uint8_t)bsp, (uint8_t)bszf, (uint8_t)bsfail
	};
}
inline void GX2Q_SetStencilMask(uint8_t fm, uint8_t fw, uint8_t fr, uint8_t bm, uint8_t bw, uint8_t br) {
	if (!g_gx2QueueRecording) { GX2SetStencilMask(fm, fw, fr, bm, bw, br); return; }
	GX2Q_Push(GX2CmdOp::SetStencilMask).setStencilMask = { fm, fw, fr, bm, bw, br };
}
inline void GX2Q_SetCullOnlyControl(GX2FrontFace ff, BOOL cullFront, BOOL cullBack) {
	if (!g_gx2QueueRecording) { GX2SetCullOnlyControl(ff, cullFront, cullBack); return; }
	GX2Q_Push(GX2CmdOp::SetCullOnlyControl).setCull = { (uint8_t)ff, (uint8_t)cullFront, (uint8_t)cullBack };
}
inline void GX2Q_SetRasterizerClipControlEx(BOOL raster, BOOL zclip, BOOL halfZ) {
	if (!g_gx2QueueRecording) { GX2SetRasterizerClipControlEx(raster, zclip, halfZ); return; }
	GX2Q_Push(GX2CmdOp::SetRasterizerClipControlEx).setClipCtrl = { (uint8_t)raster, (uint8_t)zclip, (uint8_t)halfZ };
}
inline void GX2Q_SetPixelTexture(const GX2Texture *tex, uint32_t loc) {
	if (!g_gx2QueueRecording) { GX2SetPixelTexture(tex, loc); return; }
	uint32_t idx = (uint32_t)g_gx2RecBatch.texs.size();
	g_gx2RecBatch.texs.push_back(*tex);
	GX2Q_Push(GX2CmdOp::SetPixelTexture).setTex = { idx, loc };
}
inline void GX2Q_SetPixelSampler(const GX2Sampler *sampler, uint32_t loc) {
	if (!g_gx2QueueRecording) { GX2SetPixelSampler(sampler, loc); return; }
	uint32_t idx = (uint32_t)g_gx2RecBatch.samplers.size();
	g_gx2RecBatch.samplers.push_back(*sampler);
	GX2Q_Push(GX2CmdOp::SetPixelSampler).setSampler = { idx, loc };
}
inline void GX2Q_SetVertexUniformBlock(uint32_t loc, uint32_t size, const void *ptr) {
	if (!g_gx2QueueRecording) { GX2SetVertexUniformBlock(loc, size, ptr); return; }
	GX2Q_Push(GX2CmdOp::SetVertexUniformBlock).setUB = { loc, size, ptr };
}
inline void GX2Q_SetPixelUniformBlock(uint32_t loc, uint32_t size, const void *ptr) {
	if (!g_gx2QueueRecording) { GX2SetPixelUniformBlock(loc, size, ptr); return; }
	GX2Q_Push(GX2CmdOp::SetPixelUniformBlock).setUB = { loc, size, ptr };
}
inline void GX2Q_SetAttribBuffer(uint32_t idx, uint32_t size, uint32_t stride, const void *ptr) {
	if (!g_gx2QueueRecording) { GX2SetAttribBuffer(idx, size, stride, ptr); return; }
	GX2Q_Push(GX2CmdOp::SetAttribBuffer).setAttrib = { idx, size, stride, ptr };
}
inline void GX2Q_DrawEx(GX2PrimitiveMode prim, uint32_t count, uint32_t offset, uint32_t numInst) {
	if (!g_gx2QueueRecording) { GX2DrawEx(prim, count, offset, numInst); return; }
	GX2Q_Push(GX2CmdOp::DrawEx).draw = { (uint32_t)prim, count, offset, numInst };
	GX2Q_MaybePublish();
}
inline void GX2Q_DrawIndexedEx(GX2PrimitiveMode prim, uint32_t count, GX2IndexType idxType, const void *inds, uint32_t baseVert, uint32_t numInst) {
	if (!g_gx2QueueRecording) { GX2DrawIndexedEx(prim, count, idxType, inds, baseVert, numInst); return; }
	GX2Q_Push(GX2CmdOp::DrawIndexedEx).drawIdx = { (uint32_t)prim, count, (uint32_t)idxType, inds, baseVert, numInst };
	GX2Q_MaybePublish();
}
inline void GX2Q_Invalidate(GX2InvalidateMode mode, void *addr, uint32_t size) {
	if (!g_gx2QueueRecording) { GX2Invalidate(mode, addr, size); return; }
	if (mode & GX2_INVALIDATE_MODE_CPU) {
		DCFlushRange(addr, size);
	}
	uint32_t gpuBits = (uint32_t)mode & ~(uint32_t)GX2_INVALIDATE_MODE_CPU;
	if (gpuBits) {
		GX2Q_Push(GX2CmdOp::Invalidate).invalidate = { gpuBits, addr, size };
	}
}

#endif  // PPSSPP_API(GX2)
