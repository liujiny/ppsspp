#pragma once
#include <atomic>

#include <libretro.h>
#include "Common/GPU/GraphicsContext.h"
#include "Common/GPU/thin3d_create.h"

#include "Common/CommonTypes.h"
#include "Core/Config.h"
#include "Core/System.h"
#include "GPU/GPUState.h"
#include "GPU/Software/SoftGpu.h"
#include "headless/Compare.h"
#include "Common/Data/Convert/ColorConv.h"

#define NATIVEWIDTH  480
#define NATIVEHEIGHT 272
#define SOFT_BMP_SIZE NATIVEWIDTH * NATIVEHEIGHT * 4

namespace Libretro {
void OrbisDiag(const char *fmt, ...);
}

class LibretroGraphicsContext : public GraphicsContext {
public:
	LibretroGraphicsContext() {}
	~LibretroGraphicsContext() override { ShutdownAPI(); }

	virtual void SetRenderTarget() {}
	virtual GPUCore GetGPUCore() = 0;
	virtual const char *Ident() = 0;

	void ShutdownAPI() override {
		DestroyDrawContext();
	}
	virtual void SwapBuffers() = 0;
	void Resize() override {}

	virtual void GotBackbuffer();
	virtual void LostBackbuffer();

	virtual void CreateDrawContext() {}
	virtual void DestroyDrawContext() {
		if (!draw_) {
			return;
		}
		delete draw_;
		draw_ = nullptr;
	}
	Draw::DrawContext *GetDrawContext() override { return draw_; }

	static LibretroGraphicsContext *CreateGraphicsContext();

	static retro_video_refresh_t video_cb;

protected:
	Draw::DrawContext *draw_ = nullptr;
};

class LibretroHWRenderContext : public LibretroGraphicsContext {
public:
	LibretroHWRenderContext(retro_hw_context_type context_type, unsigned version_major = 0, unsigned version_minor = 0);
	bool InitHW(bool cache_context);
	void SetRenderTarget() override {}
	void SwapBuffers() override {
		video_cb(RETRO_HW_FRAME_BUFFER_VALID, PSP_CoreParameter().pixelWidth, PSP_CoreParameter().pixelHeight, 0);
	}
	virtual void ContextReset();
	virtual void ContextDestroy();

protected:
	retro_hw_render_callback hw_render_ = {};
};

std::vector<u32> ConvertFramebufferForLibretro(const GPUDebugBuffer *buffer, u32 stride, u32 h);

class LibretroSoftwareContext : public LibretroGraphicsContext {
public:
	LibretroSoftwareContext() {}
	void SwapBuffers() override {
		static unsigned diag_count = 0;
		GPUDebugBuffer buf;
		u16 w = NATIVEWIDTH;
		u16 h = NATIVEHEIGHT;
		if (gpu) {
			bool valid = gpu->GetOutputFramebuffer(buf);
			if (diag_count < 20) {
				unsigned first = 0;
				if (valid && buf.GetData())
					first = *reinterpret_cast<const unsigned *>(buf.GetData());
				Libretro::OrbisDiag("[PPSSPP ORBIS] video valid=%d data=%p stride=%d height=%d first=%08x\n", valid ? 1 : 0, buf.GetData(), buf.GetStride(), buf.GetHeight(), first);
				diag_count++;
			}
			if (!valid || !buf.GetData() || !buf.GetStride() || !buf.GetHeight()) {
				if (video_cb)
					video_cb(soft_bmp, w, h, w << 2);
				return;
			}
			const std::vector<u32> pixels = ConvertFramebufferForLibretro(&buf, w, h);
			if (pixels.size() != (size_t)w * h) {
				if (video_cb)
					video_cb(soft_bmp, w, h, w << 2);
				return;
			}
			memcpy(soft_bmp, pixels.data(), SOFT_BMP_SIZE);
		}
		u32 offset = g_Config.bDisplayCropTo16x9 ? w << 1 : 0;
		h -= g_Config.bDisplayCropTo16x9 ? 2 : 0;
		if (video_cb)
			video_cb(soft_bmp + offset, w, h, w << 2);
    }
	GPUCore GetGPUCore() override { return GPUCORE_SOFTWARE; }
	const char *Ident() override { return "Software"; }

	u16 soft_bmp[SOFT_BMP_SIZE] = {0};
};

namespace Libretro {
extern LibretroGraphicsContext *ctx;
extern retro_environment_t environ_cb;
extern retro_hw_context_type backend;

enum class EmuThreadState {
	DISABLED,
	RUNNING,
	PAUSE_REQUESTED,
	PAUSED,
	QUIT_REQUESTED,
	STOPPED,
};
extern bool useEmuThread;
extern std::atomic<EmuThreadState> emuThreadState;
void EmuThreadStart();
void EmuThreadStop();
void EmuThreadPause();
} // namespace Libretro
