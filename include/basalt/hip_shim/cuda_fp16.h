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
