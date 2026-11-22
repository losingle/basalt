// include/basalt/hip_shim/cuda_fp16.h - CUDA half compatibility shim for ROCm/HIP builds.
#pragma once

#if !defined(__HIP_PLATFORM_AMD__)
#define __HIP_PLATFORM_AMD__ 1
#endif

#include <hip/hip_fp16.h>

#if !defined(__HIP__)
inline unsigned short __half_as_ushort(__half x) {
    unsigned short out;
    __builtin_memcpy(&out, &x, sizeof(out));
    return out;
}

inline __half __ushort_as_half(unsigned short x) {
    __half_raw r;
    r.x = x;
    return __half(r);
}
#endif

#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
__device__ __forceinline__ __half2 __hmax2(const __half2 a, const __half2 b) {
    const __half al = __low2half(a), ah = __high2half(a);
    const __half bl = __low2half(b), bh = __high2half(b);
    return __halves2half2(__hgt(al, bl) ? al : bl, __hgt(ah, bh) ? ah : bh);
}
#endif
