#pragma once

/* The Orbis libc headers intentionally expose a small C math surface and do
 * not declare the integer abs family before libc++'s <cmath> imports it. */
#ifdef __cplusplus
extern "C" {
#endif
int abs(int);
long labs(long);
long long llabs(long long);
#ifdef __cplusplus
}
#endif

/* OpenOrbis currently omits the FreeBSD FIONREAD ioctl constant. */
#ifndef FIONREAD
#define FIONREAD 0x4004667fUL
#endif

/* FreeBSD socket option used by the portable postoffice transport. */
#ifndef SO_NOSIGPIPE
#define SO_NOSIGPIPE 0x0800
#endif
