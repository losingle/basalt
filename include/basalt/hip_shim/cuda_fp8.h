// include/basalt/hip_shim/cuda_fp8.h - CUDA OCP FP8 E4M3 compatibility shim for ROCm/HIP builds (gfx1201 native OCP).
#pragma once

#if !defined(__HIP_PLATFORM_AMD__)
#define __HIP_PLATFORM_AMD__ 1
#endif

#include <hip/hip_fp8.h>
#include <hip/hip_fp16.h>

using __nv_fp8_storage_t = __hip_fp8_storage_t;
using __nv_fp8x2_storage_t = __hip_fp8x2_storage_t;
using __nv_fp8_e4m3 = __hip_fp8_e4m3;
using __nv_fp8x2_e4m3 = __hip_fp8x2_e4m3;

#define __NV_E4M3 __HIP_E4M3
#define __NV_SATFINITE __HIP_SATFINITE

#define __nv_cvt_float_to_fp8 __hip_cvt_float_to_fp8
#define __nv_cvt_float2_to_fp8x2 __hip_cvt_float2_to_fp8x2

#if defined(__HIP__)
#define __nv_cvt_fp8_to_halfraw __hip_cvt_fp8_to_halfraw
#define __nv_cvt_fp8x2_to_halfraw2 __hip_cvt_fp8x2_to_halfraw2
#else
// ROCm 7.2's host __hip_cvt_fp8_to_halfraw narrows _Float16 into __half_raw::x (unsigned short).
template <typename F8>
inline float _basalt_f8_to_float(const __hip_fp8_storage_t x) {
    F8 q;
    q.__x = x;
    return static_cast<float>(q);
}

inline __half_raw _basalt_cvt_fp8_to_halfraw(const __hip_fp8_storage_t x,
                                             const __hip_fp8_interpretation_t interp) {
    float f = 0.0f;
    if (interp == __HIP_E4M3) f = _basalt_f8_to_float<__hip_fp8_e4m3>(x);
    else if (interp == __HIP_E5M2) f = _basalt_f8_to_float<__hip_fp8_e5m2>(x);
    else if (interp == __HIP_E4M3_FNUZ) f = _basalt_f8_to_float<__hip_fp8_e4m3_fnuz>(x);
    else f = _basalt_f8_to_float<__hip_fp8_e5m2_fnuz>(x);
    return static_cast<__half_raw>(__float2half(f));
}

inline __half2_raw _basalt_cvt_fp8x2_to_halfraw2(const __hip_fp8x2_storage_t x,
                                                const __hip_fp8_interpretation_t interp) {
    const __half_raw lo = _basalt_cvt_fp8_to_halfraw(static_cast<__hip_fp8_storage_t>(x & 0xffu), interp);
    const __half_raw hi = _basalt_cvt_fp8_to_halfraw(static_cast<__hip_fp8_storage_t>(x >> 8), interp);
    return __half2_raw{lo.x, hi.x};
}

#define __nv_cvt_fp8_to_halfraw _basalt_cvt_fp8_to_halfraw
#define __nv_cvt_fp8x2_to_halfraw2 _basalt_cvt_fp8x2_to_halfraw2
#endif
