#include "Common/GPU/OpenGL/GLFeatures.h"

GLExtensions gl_extensions{};

bool GLExtensions::VersionGEThan(int major, int minor, int sub) {
	if (ver[0] != major)
		return ver[0] > major;
	if (ver[1] != minor)
		return ver[1] > minor;
	return ver[2] >= sub;
}

int GLExtensions::GLSLVersion() {
	// The Orbis libretro target has no GL context.  Keep shader translation's
	// fallback deterministic if generic software-renderer code queries this.
	return 330;
}
#if defined(__ORBIS__) || defined(ORBIS)
extern "C" __attribute__((visibility("hidden"))) void *__dso_handle = nullptr;
#endif
