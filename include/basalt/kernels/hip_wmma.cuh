// include/basalt/kernels/hip_wmma.cuh - RDNA4 (gfx1201) wave32 WMMA drop-in helpers matching NVIDIA m16n8 MMA/ldmatrix fragments.
#pragma once

#if defined(__HIP_PLATFORM_AMD__) && (defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__))
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace basalt::kernels::hip_wmma {

using i32x2_t = int __attribute__((ext_vector_type(2)));
using i32x8_t = int __attribute__((ext_vector_type(8)));
using f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using bf16x8_t = short __attribute__((ext_vector_type(8)));
using f32x8_t = float __attribute__((ext_vector_type(8)));

// Unpack transposed C^T (16x16 in wC with duplicated 8-col B) into NVIDIA m16n8 C layout:
// d[0]=(g,2t), d[1]=(g,2t+1), d[2]=(g+8,2t), d[3]=(g+8,2t+1), where g = lane>>2, t = lane&3.
template <typename T, typename VecT>
__device__ __forceinline__ void accumulate_transposed_c(T d[4], const VecT& wC, int lane) {
    const int g = lane >> 2;
    const int t = lane & 3;
    const int hi = lane >> 4;
    const T p0 = hi ? wC[2] : wC[0];
    const T p1 = hi ? wC[3] : wC[1];
    const T q0 = hi ? wC[6] : wC[4];
    const T q1 = hi ? wC[7] : wC[5];
    // Sender lanes 0..15 hold hi=0 (wC[0,1,4,5]); lanes 16..31 hold hi=1 (wC[2,3,6,7]), matching (s_lo >> 4) == (t & 1).
    const int s_lo = g + ((t & 1) << 4);
    const int s_hi = s_lo + 8;
    const T ap0 = ::__shfl(p0, s_lo, 32);
    const T ap1 = ::__shfl(p1, s_lo, 32);
    const T aq0 = ::__shfl(q0, s_lo, 32);
    const T aq1 = ::__shfl(q1, s_lo, 32);
    const T bp0 = ::__shfl(p0, s_hi, 32);
    const T bp1 = ::__shfl(p1, s_hi, 32);
    const T bq0 = ::__shfl(q0, s_hi, 32);
    const T bq1 = ::__shfl(q1, s_hi, 32);
    d[0] += (t & 2) ? aq0 : ap0;
    d[1] += (t & 2) ? aq1 : ap1;
    d[2] += (t & 2) ? bq0 : bp0;
    d[3] += (t & 2) ? bq1 : bp1;
}

__device__ __forceinline__ void accumulate_transposed_c_i32(int d[4], const i32x8_t& wC, int lane) {
    accumulate_transposed_c(d, wC, lane);
}

__device__ __forceinline__ void accumulate_transposed_c_f32(float d[4], const f32x8_t& wC, int lane) {
    accumulate_transposed_c(d, wC, lane);
}

// Shuffle every fragment candidate before choosing r<8 / hk so sender lanes never branch on the receiver's lane index.
__device__ __forceinline__ void gather_s8_16x16(int a0, int a1, int b0, int lane, i32x2_t& wA, i32x2_t& wB) {
    const int r = lane & 15;
    const int hk = lane >> 4;
    const int src_a = ((r & 7) << 2) | (hk << 1);
    const int lo0 = ::__shfl(a0, src_a, 32);
    const int lo1 = ::__shfl(a0, src_a + 1, 32);
    const int hi0 = ::__shfl(a1, src_a, 32);
    const int hi1 = ::__shfl(a1, src_a + 1, 32);
    wB[0] = (r < 8) ? lo0 : hi0;
    wB[1] = (r < 8) ? lo1 : hi1;
    const int src_b = ((lane & 7) << 2) | (hk << 1);
    wA[0] = ::__shfl(b0, src_b, 32);
    wA[1] = ::__shfl(b0, src_b + 1, 32);
}

__device__ __forceinline__ void mma_m16n8k16_s8(int d[4], int a0, int a1, int b0) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    i32x2_t wA, wB;
    gather_s8_16x16(a0, a1, b0, lane, wA, wB);
    i32x8_t wC = {0, 0, 0, 0, 0, 0, 0, 0};
    wC = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, wA, true, wB, wC, false);
    accumulate_transposed_c(d, wC, lane);
}

template <bool SignA, bool SignB>
__device__ __forceinline__ void mma_m16n8k32_i8(int d[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                unsigned b0, unsigned b1) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    i32x2_t wA0, wB0, wA1, wB1;
    gather_s8_16x16(static_cast<int>(a0), static_cast<int>(a1), static_cast<int>(b0), lane, wA0, wB0);
    gather_s8_16x16(static_cast<int>(a2), static_cast<int>(a3), static_cast<int>(b1), lane, wA1, wB1);
    i32x8_t wC = {0, 0, 0, 0, 0, 0, 0, 0};
    wC = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(SignB, wA0, SignA, wB0, wC, false);
    wC = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(SignB, wA1, SignA, wB1, wC, false);
    accumulate_transposed_c(d, wC, lane);
}

__device__ __forceinline__ void mma_m16n8k32_s8(int d[4], int a0, int a1, int a2, int a3, int b0, int b1) {
    mma_m16n8k32_i8<true, true>(d, static_cast<unsigned>(a0), static_cast<unsigned>(a1), static_cast<unsigned>(a2),
                                static_cast<unsigned>(a3), static_cast<unsigned>(b0), static_cast<unsigned>(b1));
}

__device__ __forceinline__ void mma_m16n8k32_u8s8(int d[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                  unsigned b0, unsigned b1) {
    mma_m16n8k32_i8<false, true>(d, a0, a1, a2, a3, b0, b1);
}

template <typename VecT, bool IsBf16>
__device__ __forceinline__ void mma_m16n8k16_fp16_impl(float d[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                       unsigned b0, unsigned b1) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = lane & 15;
    const int hk = lane >> 4;
    const int g_a = (r & 7) << 2;
    const int g_b = (lane & 7) << 2;
    uint32_t vb[4], va[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const unsigned sa0 = ::__shfl(a0, g_a + t, 32);
        const unsigned sa1 = ::__shfl(a1, g_a + t, 32);
        const unsigned sa2 = ::__shfl(a2, g_a + t, 32);
        const unsigned sa3 = ::__shfl(a3, g_a + t, 32);
        vb[t] = (r < 8) ? (hk ? sa2 : sa0) : (hk ? sa3 : sa1);
        const unsigned sb0 = ::__shfl(b0, g_b + t, 32);
        const unsigned sb1 = ::__shfl(b1, g_b + t, 32);
        va[t] = hk ? sb1 : sb0;
    }
    const VecT wB = __builtin_bit_cast(VecT, vb);
    const VecT wA = __builtin_bit_cast(VecT, va);
    f32x8_t wC = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if constexpr (IsBf16) {
        wC = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(wA, wB, wC);
    } else {
        wC = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wA, wB, wC);
    }
    accumulate_transposed_c(d, wC, lane);
}

__device__ __forceinline__ void mma_m16n8k16_f16(float d[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                 unsigned b0, unsigned b1) {
    mma_m16n8k16_fp16_impl<f16x8_t, false>(d, a0, a1, a2, a3, b0, b1);
}

__device__ __forceinline__ void mma_m16n8k16_f16_h(unsigned c[2], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                   unsigned b0, unsigned b1) {
    const float2 e0 = __half22float2(__builtin_bit_cast(__half2, c[0]));
    const float2 e1 = __half22float2(__builtin_bit_cast(__half2, c[1]));
    float tmp[4] = {e0.x, e0.y, e1.x, e1.y};
    mma_m16n8k16_f16(tmp, a0, a1, a2, a3, b0, b1);
    const __half2 r0 = __floats2half2_rn(tmp[0], tmp[1]);
    const __half2 r1 = __floats2half2_rn(tmp[2], tmp[3]);
    c[0] = __builtin_bit_cast(unsigned, r0);
    c[1] = __builtin_bit_cast(unsigned, r1);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float d[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                  unsigned b0, unsigned b1) {
    mma_m16n8k16_fp16_impl<bf16x8_t, true>(d, a0, a1, a2, a3, b0, b1);
}

__device__ __forceinline__ unsigned ldsm_row_u32(unsigned long long addr, int row_lane, int word_idx) {
    const uint32_t* ptr = reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(::__shfl(addr, row_lane, 32)));
    return ptr[word_idx];
}

__device__ __forceinline__ unsigned ldsm_pair_t_u32(unsigned long long addr, int base_row, int g, int t) {
    const uint16_t* row0 =
        reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(::__shfl(addr, base_row + 2 * t, 32)));
    const uint16_t* row1 =
        reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(::__shfl(addr, base_row + 2 * t + 1, 32)));
    return static_cast<unsigned>(row0[g]) | (static_cast<unsigned>(row1[g]) << 16);
}

__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, const void* p) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const unsigned long long addr = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(p));
    r0 = ldsm_row_u32(addr, g, t);
    r1 = ldsm_row_u32(addr, 8 + g, t);
}

__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const unsigned long long addr = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(p));
    r0 = ldsm_row_u32(addr, g, t);
    r1 = ldsm_row_u32(addr, 8 + g, t);
    r2 = ldsm_row_u32(addr, 16 + g, t);
    r3 = ldsm_row_u32(addr, 24 + g, t);
}

__device__ __forceinline__ void ldsm_x2_t(unsigned& r0, unsigned& r1, const void* p) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const unsigned long long addr = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(p));
    r0 = ldsm_pair_t_u32(addr, 0, g, t);
    r1 = ldsm_pair_t_u32(addr, 8, g, t);
}

__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const unsigned long long addr = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(p));
    r0 = ldsm_pair_t_u32(addr, 0, g, t);
    r1 = ldsm_pair_t_u32(addr, 8, g, t);
    r2 = ldsm_pair_t_u32(addr, 16, g, t);
    r3 = ldsm_pair_t_u32(addr, 24, g, t);
}

}  // namespace basalt::kernels::hip_wmma
#endif
