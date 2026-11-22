// include/basalt/kernels/dp4a.hpp - the byte-wise dot product and the doorbell pause the kernels share.
#pragma once

#include <cstdint>
#if defined(__HIP_PLATFORM_AMD__)
#include <cuda_runtime.h>
#endif

#if defined(__HIP_PLATFORM_AMD__)
#if defined(__gfx1200__) || defined(__gfx1201__)
#define DP4A(a, b, c) __builtin_amdgcn_sudot4(true, (a), true, (b), (c), false)
#else
#define DP4A(a, b, c) __dp4a((a), (b), (c))
#endif
#else
#define DP4A(a, b, c) __dp4a((a), (b), (c))
#endif

/// Yield the thread while a doorbell flag is being polled.  The length of the pause is a backoff hint, not a
/// contract.
__device__ __forceinline__ void spin_pause() {
    __nanosleep(100);
}
