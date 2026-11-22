// include/basalt/hip_shim/cuda_fp8.h - CUDA OCP FP8 E4M3 compatibility shim for ROCm/HIP builds (gfx1201 native OCP).
#pragma once

#if !defined(__HIP_PLATFORM_AMD__)
#define __HIP_PLATFORM_AMD__ 1
#endif

#include <hip/hip_fp8.h>

using __nv_fp8_storage_t = __hip_fp8_storage_t;
using __nv_fp8x2_storage_t = __hip_fp8x2_storage_t;
using __nv_fp8_e4m3 = __hip_fp8_e4m3;
using __nv_fp8x2_e4m3 = __hip_fp8x2_e4m3;

#define __NV_E4M3 __HIP_E4M3
#define __NV_SATFINITE __HIP_SATFINITE

#define __nv_cvt_float_to_fp8 __hip_cvt_float_to_fp8
#define __nv_cvt_float2_to_fp8x2 __hip_cvt_float2_to_fp8x2
#define __nv_cvt_fp8_to_halfraw __hip_cvt_fp8_to_halfraw
#define __nv_cvt_fp8x2_to_halfraw2 __hip_cvt_fp8x2_to_halfraw2
