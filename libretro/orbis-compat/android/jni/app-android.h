#pragma once

/* Use the upstream non-Android stubs.  This wrapper avoids JNI while retaining
 * portable declarations such as Android_IsContentUri(). */
#include "../../../../android/jni/app-android.h"
