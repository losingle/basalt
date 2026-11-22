// include/basalt/hip_shim/cuda_bf16.h - CUDA bfloat16 compatibility shim for ROCm/HIP builds.
#pragma once

#if !defined(__HIP_PLATFORM_AMD__)
#define __HIP_PLATFORM_AMD__ 1
#endif

#include <hip/hip_bf16.h>

using __nv_bfloat16 = __hip_bfloat16;
using __nv_bfloat162 = __hip_bfloat162;
using nv_bfloat16 = __hip_bfloat16;
using nv_bfloat162 = __hip_bfloat162;

__BF16_HOST_DEVICE_STATIC__ __hip_bfloat16 __float2bfloat16_rn(float f) {
    return __float2bfloat16(f);
}

__BF16_HOST_DEVICE_STATIC__ __hip_bfloat162 __floats2bfloat162_rn(float lo, float hi) {
    return __hip_bfloat162{__float2bfloat16(lo), __float2bfloat16(hi)};
}
