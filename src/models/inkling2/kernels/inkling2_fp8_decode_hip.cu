// src/models/inkling2/kernels/inkling2_fp8_decode_hip.cu - Zero-baggage gfx1201 resident FP8 shadow decode kernels
// for Inkling-2-Mini (E=2304, F=1152, 1-GPU & TP2):
//   1. fp8_qkv_prep_decode_hip: Dense QKV (`proj_fp8`) + fused decode_prepare epilogue (0 global atomics, 0 HBM Q reload)
//   2. fp8_out_decode_hip: Dense OUT (`out_fp8`) + optional #6B direct P2P push into `pa1_in[peer][slot]`
//   3. fp8_moe_coda_decode_hip: 4 Coda MoE layers (`experts_fp8`, fixed scale 1/16, fused GU+SwiGLU + DN)
#include "basalt/models/inkling2/fp8_decode_hip.hpp"

#if defined(BASALT_HIP)

#include "basalt/log.hpp"
#include "prep.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace basalt::models::inkling2 {
namespace {

using f32x2_t = float __attribute__((ext_vector_type(2)));
using f32x4_t = float __attribute__((ext_vector_type(4)));
using f32x8_t = float __attribute__((ext_vector_type(8)));
using i32x2_t = int __attribute__((ext_vector_type(2)));
using fp16x2_t = _Float16 __attribute__((ext_vector_type(2)));
using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
using gptr_u8 = const uint8_t __attribute__((address_space(1)))*;
using gptr_u8_mut = uint8_t __attribute__((address_space(1)))*;

constexpr int kE = kWidth;          // 2304
constexpr int kF = 1152;
constexpr float kMoeFp8Scale = 1.0f / 16.0f;   // Fixed experts_fp8 weight scale (q8_0_hip.cu kWInvScale)

inline int fp8_wmma_min_t() {
    static const int min_t = []() {
        if (const char* e = std::getenv("BASALT_FP8_WMMA_MIN_T")) {
            char* end = nullptr;
            const long v = std::strtol(e, &end, 10);
            if (end != e && v >= 1) {
                return (v > 9) ? 9 : static_cast<int>(v);
            }
        }
        return 2;
    }();
    return min_t;
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "inkling2 fp8 decode hip: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ void lds_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait 0xffff" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void wait_storecnt() {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
    __threadfence();
#endif
}

inline bool fp8_sys_wb_enabled() {
    static const bool v = []() {
        if (const char* e = std::getenv("BASALT_TP2_SYS_WB")) {
            return e[0] != '\0' && !(e[0] == '0' && e[1] == '\0');
        }
#if defined(__HIP_PLATFORM_AMD__)
        return false;
#else
        return true;
#endif
    }();
    return v;
}

__device__ __forceinline__ void sys_wb_fence(bool sys_wb) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    if (sys_wb) {
        asm volatile("global_wb scope:SCOPE_SYS\n\ts_wait_storecnt 0x0" ::: "memory");
    } else {
        asm volatile("s_wait_storecnt 0x0" ::: "memory");
    }
#else
    (void) sys_wb;
    __threadfence_system();
#endif
}

__device__ __forceinline__ gptr_u8 uniform_gptr(uint64_t addr) {
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr >> 32));
    return reinterpret_cast<gptr_u8>(static_cast<uintptr_t>((static_cast<uint64_t>(hi) << 32) | lo));
}

__device__ __forceinline__ gptr_u8 uniform_gptr(const void* p) {
    return uniform_gptr(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p)));
}

__device__ __forceinline__ gptr_u8_mut uniform_gptr_mut(void* p) {
    const uint64_t addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr >> 32));
    return reinterpret_cast<gptr_u8_mut>(static_cast<uintptr_t>((static_cast<uint64_t>(hi) << 32) | lo));
}

__device__ __forceinline__ u32x4_t load_u4_saddr(gptr_u8 base, uint32_t voff, uint32_t imm = 0u) {
    return *reinterpret_cast<const u32x4_t __attribute__((address_space(1)))*>(
        base + static_cast<size_t>(voff) + static_cast<size_t>(imm));
}

__device__ __forceinline__ f32x4_t load_f4_saddr(gptr_u8 base, uint32_t voff, uint32_t imm = 0u) {
    return *reinterpret_cast<const f32x4_t __attribute__((address_space(1)))*>(
        base + static_cast<size_t>(voff) + static_cast<size_t>(imm));
}

__device__ __forceinline__ void store_f32_saddr(gptr_u8_mut base, uint32_t voff, float val) {
    asm("" : "+v"(voff));
    *reinterpret_cast<float __attribute__((address_space(1)))*>(base + static_cast<size_t>(voff)) = val;
}

__device__ __forceinline__ void store_f32x4_saddr(gptr_u8_mut base, uint32_t voff, f32x4_t val) {
    asm("" : "+v"(voff));
    *reinterpret_cast<f32x4_t __attribute__((address_space(1)))*>(base + static_cast<size_t>(voff)) = val;
}

__device__ __forceinline__ float fast_tanhf_hip(float x) {
    const float ax = fabsf(x);
    const float x2 = x * x;
    const float t_small = x * fmaf(-x2, fmaf(-x2, 2.0f / 15.0f, 1.0f / 3.0f), 1.0f);
    const float xc = fminf(ax, 9.0f);
    const float e = __expf(-2.0f * xc);
    const float t_large = copysignf((1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e), x);
    return (ax < 0.125f) ? t_small : t_large;
}

template <int XOR_MASK>
__device__ __forceinline__ float swizzle_xor_f32(float v) {
    const int bits = __builtin_bit_cast(int, v);
    const int res = __builtin_amdgcn_ds_swizzle(bits, ((XOR_MASK & 31) << 10) | 0x1F);
    return __builtin_bit_cast(float, res);
}

__device__ __forceinline__ float sub8_sum(float v) {
    v += swizzle_xor_f32<4>(v);
    v += swizzle_xor_f32<2>(v);
    v += swizzle_xor_f32<1>(v);
    return v;
}

__device__ __forceinline__ float sub8_max(float v) {
    v = fmaxf(v, swizzle_xor_f32<4>(v));
    v = fmaxf(v, swizzle_xor_f32<2>(v));
    v = fmaxf(v, swizzle_xor_f32<1>(v));
    return v;
}

__device__ __forceinline__ float sub16_sum(float v) {
    v += swizzle_xor_f32<8>(v);
    v += swizzle_xor_f32<4>(v);
    v += swizzle_xor_f32<2>(v);
    v += swizzle_xor_f32<1>(v);
    return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ uint32_t pk2_fp16_clamped(float a, float b) {
    const fp16x2_t h = {
        static_cast<_Float16>(fminf(fmaxf(a, -65504.0f), 65504.0f)),
        static_cast<_Float16>(fminf(fmaxf(b, -65504.0f), 65504.0f))
    };
    return __builtin_bit_cast(uint32_t, h);
}

__device__ __forceinline__ int swz8_b8(int row, int k8) {
    return ((k8 ^ ((row >> 1) & 7)) << 3);
}

__device__ __forceinline__ i32x2_t load_lds_fp8x8_swz(const uint8_t* row_ptr, int row, int k8) {
    const uint2 u = *reinterpret_cast<const uint2*>(row_ptr + swz8_b8(row, k8));
    return i32x2_t{static_cast<int>(u.x), static_cast<int>(u.y)};
}

// Low-VGPR 16-weight FP8 dot helpers.
struct F4x4 {
    f32x4_t x0, x1, x2, x3;
};

__device__ __forceinline__ F4x4 load_f4x4_saddr(gptr_u8 x_row, uint32_t voff_x) {
    F4x4 r;
    r.x0 = load_f4_saddr(x_row, voff_x, 0u);
    r.x1 = load_f4_saddr(x_row, voff_x, 16u);
    r.x2 = load_f4_saddr(x_row, voff_x, 32u);
    r.x3 = load_f4_saddr(x_row, voff_x, 48u);
    return r;
}

__device__ __forceinline__ F4x4 load_f4x4_lds(const float4* __restrict__ s_x4, int idx4) {
    F4x4 r;
    const float4 a0 = s_x4[idx4 + 0];
    const float4 a1 = s_x4[idx4 + 1];
    const float4 a2 = s_x4[idx4 + 2];
    const float4 a3 = s_x4[idx4 + 3];
    r.x0 = {a0.x, a0.y, a0.z, a0.w};
    r.x1 = {a1.x, a1.y, a1.z, a1.w};
    r.x2 = {a2.x, a2.y, a2.z, a2.w};
    r.x3 = {a3.x, a3.y, a3.z, a3.w};
    return r;
}

__device__ __forceinline__ float fma4_fp8(uint32_t w4, f32x4_t xv, float acc) {
    const f32x2_t a0 = __builtin_amdgcn_cvt_pk_f32_fp8(w4, false);
    const f32x2_t a1 = __builtin_amdgcn_cvt_pk_f32_fp8(w4, true);
    acc = fmaf(a0[0], xv[0], acc);
    acc = fmaf(a0[1], xv[1], acc);
    acc = fmaf(a1[0], xv[2], acc);
    acc = fmaf(a1[1], xv[3], acc);
    return acc;
}

__device__ __forceinline__ float dot16_fp8_f4x4(u32x4_t w16, const F4x4& x, float acc) {
    acc = fma4_fp8(w16[0], x.x0, acc);
    acc = fma4_fp8(w16[1], x.x1, acc);
    acc = fma4_fp8(w16[2], x.x2, acc);
    acc = fma4_fp8(w16[3], x.x3, acc);
    return acc;
}

__device__ __forceinline__ void dot16_fp8_gu_f4x4(u32x4_t wg16, u32x4_t wu16, const F4x4& x,
                                                  float& acc_g, float& acc_u) {
    acc_g = fma4_fp8(wg16[0], x.x0, acc_g);
    acc_u = fma4_fp8(wu16[0], x.x0, acc_u);
    __builtin_amdgcn_sched_barrier(0);
    acc_g = fma4_fp8(wg16[1], x.x1, acc_g);
    acc_u = fma4_fp8(wu16[1], x.x1, acc_u);
    __builtin_amdgcn_sched_barrier(0);
    acc_g = fma4_fp8(wg16[2], x.x2, acc_g);
    acc_u = fma4_fp8(wu16[2], x.x2, acc_u);
    __builtin_amdgcn_sched_barrier(0);
    acc_g = fma4_fp8(wg16[3], x.x3, acc_g);
    acc_u = fma4_fp8(wu16[3], x.x3, acc_u);
}

__device__ __forceinline__ void dot16_fp8_gu_f4x4_dual(u32x4_t wg16, u32x4_t wu16, const F4x4& x,
                                                       float& ag0, float& ag1, float& au0, float& au1) {
    ag0 = fma4_fp8(wg16[0], x.x0, ag0);
    au0 = fma4_fp8(wu16[0], x.x0, au0);
    ag1 = fma4_fp8(wg16[1], x.x1, ag1);
    au1 = fma4_fp8(wu16[1], x.x1, au1);
    __builtin_amdgcn_sched_barrier(0);
    ag0 = fma4_fp8(wg16[2], x.x2, ag0);
    au0 = fma4_fp8(wu16[2], x.x2, au0);
    ag1 = fma4_fp8(wg16[3], x.x3, ag1);
    au1 = fma4_fp8(wu16[3], x.x3, au1);
}

// Per-row batched FP8 x FP32 dot (zero intra-row sched_barrier) for scalar fallback / dtaps.
template <int RMAX>
__device__ __forceinline__ void dot4_fp8_strided(uint32_t w4, const float4* __restrict__ x_base,
                                                 int stride4, int f4_idx, float (&acc)[RMAX]) {
    const f32x2_t a0 = __builtin_amdgcn_cvt_pk_f32_fp8(w4, false);
    const f32x2_t a1 = __builtin_amdgcn_cvt_pk_f32_fp8(w4, true);
#pragma unroll
    for (int r = 0; r < RMAX; ++r) {
        const float4 xv = x_base[(size_t) r * stride4 + f4_idx];
        acc[r] = fmaf(a0[0], xv.x, acc[r]);
        acc[r] = fmaf(a0[1], xv.y, acc[r]);
        acc[r] = fmaf(a1[0], xv.z, acc[r]);
        acc[r] = fmaf(a1[1], xv.w, acc[r]);
    }
}

template <int RMAX>
__device__ __forceinline__ void dot16_fp8_strided(uint4 w16, const float4* __restrict__ x_base,
                                                  int stride4, int chunk16, float (&acc)[RMAX]) {
    const int base = chunk16 * 4;
    dot4_fp8_strided<RMAX>(w16.x, x_base, stride4, base + 0, acc);
    dot4_fp8_strided<RMAX>(w16.y, x_base, stride4, base + 1, acc);
    dot4_fp8_strided<RMAX>(w16.z, x_base, stride4, base + 2, acc);
    dot4_fp8_strided<RMAX>(w16.w, x_base, stride4, base + 3, acc);
}

// ---- Cooperative Per-32 Dynamic FP8 Quantization Helpers for WMMA ----------------------------------------------

template <int RMAX, int K_TILE, int THREADS>
struct XPrefetch {
    static constexpr int kNBlk32 = K_TILE / 32;
    static constexpr int kTotalItems = RMAX * kNBlk32 * 8;
    static constexpr int kPasses = (kTotalItems + THREADS - 1) / THREADS;
    float4 xv[kPasses];

    __device__ __forceinline__ void load(const float* __restrict__ x_src, int stride_x, int k_off, int tid) {
#pragma unroll
        for (int p = 0; p < kPasses; ++p) {
            const int idx = p * THREADS + tid;
            if (idx < kTotalItems) {
                const int b_all = idx >> 3;
                const int s8 = idx & 7;
                const int r = b_all / kNBlk32;
                const int b = b_all - r * kNBlk32;
                xv[p] = *reinterpret_cast<const float4*>(x_src + (size_t) r * stride_x + k_off + b * 32 + s8 * 4);
            }
        }
    }

    template <int X_STRIDE, int XD_STRIDE>
    __device__ __forceinline__ void quantize_store(uint8_t (&s_x)[RMAX][X_STRIDE],
                                                   float (&s_xd)[RMAX][XD_STRIDE], int tid) const {
#pragma unroll
        for (int p = 0; p < kPasses; ++p) {
            const int idx = p * THREADS + tid;
            if (idx < kTotalItems) {
                const int b_all = idx >> 3;
                const int s8 = idx & 7;
                const int r = b_all / kNBlk32;
                const int b = b_all - r * kNBlk32;
                const float4 v = xv[p];
                float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                amax = sub8_max(amax);
                const float inv_d = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
                const float x0 = fminf(fmaxf(v.x * inv_d, -448.0f), 448.0f);
                const float x1 = fminf(fmaxf(v.y * inv_d, -448.0f), 448.0f);
                const float x2 = fminf(fmaxf(v.z * inv_d, -448.0f), 448.0f);
                const float x3 = fminf(fmaxf(v.w * inv_d, -448.0f), 448.0f);
                uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(x0, x1, 0u, false);
                pk = __builtin_amdgcn_cvt_pk_fp8_f32(x2, x3, pk, true);
                const int k8 = b * 4 + (s8 >> 1);
                const int off = swz8_b8(r, k8) + (s8 & 1) * 4;
                *reinterpret_cast<uint32_t*>(&s_x[r][off]) = pk;
                if (s8 == 0) s_xd[r][b] = amax * (1.0f / 448.0f);
            }
        }
    }
};

template <int K_TILE, int W_ROWS>
__device__ __forceinline__ void stage_w_swz(uint8_t (&s_w)[W_ROWS][K_TILE], int row, int k8_0, u32x4_t wv) {
    *reinterpret_cast<uint2*>(&s_w[row][swz8_b8(row, k8_0 + 0)]) = make_uint2(wv[0], wv[1]);
    *reinterpret_cast<uint2*>(&s_w[row][swz8_b8(row, k8_0 + 1)]) = make_uint2(wv[2], wv[3]);
}

// ---- 1. Dense QKV + Fused decode_prepare Epilogue --------------------------------------------------------------

// Inline 4-row dynamic tap GEMV for full-attention K or V head (`4` rows x `2304` FP8 = 9 KB, L2 hot).
// Runs ONCE per K/V head (8x less work than 8-CTA split) using 4 warps (1 warp per tap row 0..3).
template <int RMAX, bool X_IN_LDS>
__device__ __forceinline__ void qkv_full_dtaps_inline(
        const uint8_t* __restrict__ proj_fp8, const float* __restrict__ proj_scale,
        const float* __restrict__ x_src, const float* __restrict__ s_x_lds,
        int tap_row0, int warp, int lane, float (&s_dtaps)[RMAX][kConv]) {
    if (warp < kConv) {
        const int row_idx = tap_row0 + warp;
        const uint2* __restrict__ wrow = reinterpret_cast<const uint2*>(proj_fp8 + (size_t) row_idx * kE);
        const float w_scale = proj_scale[row_idx];
        const float4* __restrict__ x_base = reinterpret_cast<const float4*>(X_IN_LDS ? s_x_lds : x_src);
        constexpr int stride4 = kE / 4;
        float acc[RMAX];
#pragma unroll
        for (int r = 0; r < RMAX; ++r) acc[r] = 0.0f;

        uint2 w0 = wrow[lane];
#pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            const uint2 w1 = wrow[(k + 1) * 32 + lane];
            __builtin_amdgcn_sched_barrier(0);
            const int col8 = k * 32 + lane;
            dot4_fp8_strided<RMAX>(w0.x, x_base, stride4, col8 * 2 + 0, acc);
            dot4_fp8_strided<RMAX>(w0.y, x_base, stride4, col8 * 2 + 1, acc);
            w0 = w1;
        }
        const int col8 = 8 * 32 + lane;
        dot4_fp8_strided<RMAX>(w0.x, x_base, stride4, col8 * 2 + 0, acc);
        dot4_fp8_strided<RMAX>(w0.y, x_base, stride4, col8 * 2 + 1, acc);

#pragma unroll
        for (int r = 0; r < RMAX; ++r) {
            const float v = warp_sum_f32(acc[r]) * w_scale;
            if (lane == 0) s_dtaps[r][warp] = v;
        }
    }
}

// Helper for Q/K/V scalar fallback (`fuse_prep == false`, 16 rows/CTA, 128 threads = 8 lanes/row).
template <int RMAX>
__device__ __forceinline__ void qkv_gemv_row16_scalar(
        const uint8_t* __restrict__ proj_fp8, const float* __restrict__ proj_scale,
        const float* __restrict__ x_src, int row_idx, int sl, float (&out)[RMAX]) {
    const float4* __restrict__ x_base = reinterpret_cast<const float4*>(x_src);
    const uint4* __restrict__ wrow = reinterpret_cast<const uint4*>(proj_fp8 + (size_t) row_idx * kE);
    const float w_scale = proj_scale[row_idx];
    float acc[RMAX];
#pragma unroll
    for (int r = 0; r < RMAX; ++r) acc[r] = 0.0f;

    uint4 w_cur = wrow[sl];
#pragma unroll 1
    for (int k = 0; k < 17; ++k) {
        const int j = k * 8 + sl;
        const uint4 w_nxt = wrow[j + 8];
        __builtin_amdgcn_sched_barrier(0);
        dot16_fp8_strided<RMAX>(w_cur, x_base, kE / 4, j, acc);
        w_cur = w_nxt;
    }
    dot16_fp8_strided<RMAX>(w_cur, x_base, kE / 4, 17 * 8 + sl, acc);
#pragma unroll
    for (int r = 0; r < RMAX; ++r) {
        out[r] = sub8_sum(acc[r]) * w_scale;
    }
}

// Helper for 16-row FP8 WMMA (`Block=128`, 4 warps x 32 K = 128 K_TILE, double-buffered 6.4 KB LDS).
template <int RMAX, int THREADS>
union Fp8Wmma16Smem {
    struct {
        __align__(16) uint8_t s_w[2][16][128];
        __align__(16) uint8_t s_x[2][RMAX][128];
        __align__(16) float s_xd[2][RMAX][4];
    } k;
    struct {
        __align__(16) float s_part[RMAX][16][4];
        __align__(16) float s_out[RMAX][16];
    } e;
};

template <int RMAX>
__device__ __forceinline__ void fp8_wmma_row16_k128(
        const uint8_t* __restrict__ w_fp8, const float* __restrict__ w_scale,
        const float* __restrict__ x_src, int n_in, int w_row0, int w_row_clamped,
        int w_row_max, int tid, Fp8Wmma16Smem<RMAX, 128>& sm) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi_l = lane >> 4;
    const int ld_r = tid >> 3;   // 0..15
    const int ld_c = tid & 7;    // 0..7
    const int n_steps = n_in >> 7;

    const gptr_u8 s_w_base = uniform_gptr(w_fp8 + (size_t) w_row0 * n_in);
    const uint32_t voff_w0 = static_cast<uint32_t>((w_row_clamped - w_row0) * n_in + ld_c * 16);
    uint32_t voff_w = voff_w0;

    {
        const u32x4_t w0 = load_u4_saddr(s_w_base, voff_w);
        XPrefetch<RMAX, 128, 128> xp;
        xp.load(x_src, n_in, 0, tid);
        stage_w_swz<128, 16>(sm.k.s_w[0], ld_r, ld_c * 2, w0);
        xp.quantize_store(sm.k.s_x[0], sm.k.s_xd[0], tid);
    }
    lds_barrier();

    constexpr int kAccRows = (RMAX <= 8) ? RMAX : 8;
    float acc[kAccRows];
#pragma unroll
    for (int r = 0; r < kAccRows; ++r) acc[r] = 0.0f;

    int buf = 0;
#pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
        u32x4_t w_nxt{};
        XPrefetch<RMAX, 128, 128> xp_nxt;
        const bool has_next = (step + 1 < n_steps);
        if (has_next) {
            voff_w += 128u;
            w_nxt = load_u4_saddr(s_w_base, voff_w);
            xp_nxt.load(x_src, n_in, (step + 1) * 128, tid);
            __builtin_amdgcn_sched_barrier(0);
        }

        f32x8_t c_blk = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const int k8_base = warp * 4;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int k8 = k8_base + s * 2 + hi_l;
            const i32x2_t a = (l16 < RMAX) ? load_lds_fp8x8_swz(sm.k.s_x[buf][l16], l16, k8) : i32x2_t{0, 0};
            const i32x2_t bw = load_lds_fp8x8_swz(sm.k.s_w[buf][l16], l16, k8);
            c_blk = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, bw, c_blk);
        }
        if constexpr (RMAX <= 8) {
            if (hi_l == 0) {
#pragma unroll
                for (int r = 0; r < RMAX; ++r) {
                    acc[r] = fmaf(sm.k.s_xd[buf][r][warp], c_blk[r], acc[r]);
                }
            }
        } else {
            const int r_base = hi_l * 8;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int r = r_base + q;
                if (r < RMAX) {
                    acc[q] = fmaf(sm.k.s_xd[buf][r][warp], c_blk[q], acc[q]);
                }
            }
        }

        if (has_next) {
            const int nbuf = buf ^ 1;
            stage_w_swz<128, 16>(sm.k.s_w[nbuf], ld_r, ld_c * 2, w_nxt);
            xp_nxt.quantize_store(sm.k.s_x[nbuf], sm.k.s_xd[nbuf], tid);
            buf = nbuf;
            lds_barrier();
        }
    }

    lds_barrier();
    if constexpr (RMAX <= 8) {
        if (hi_l == 0) {
#pragma unroll
            for (int r = 0; r < RMAX; ++r) {
                sm.e.s_part[r][l16][warp] = acc[r];
            }
        }
    } else {
        const int r_base = hi_l * 8;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int r = r_base + q;
            if (r < RMAX) {
                sm.e.s_part[r][l16][warp] = acc[q];
            }
        }
    }
    lds_barrier();

    for (int idx = tid; idx < RMAX * 16; idx += 128) {
        const int r = idx >> 4;
        const int row = idx & 15;
        const float ws = w_scale[min(w_row0 + row, w_row_max)];
        const float v = (sm.e.s_part[r][row][0] + sm.e.s_part[r][row][1] +
                         sm.e.s_part[r][row][2] + sm.e.s_part[r][row][3]) * ws;
        sm.e.s_out[r][row] = v;
    }
    lds_barrier();
}

// Raw QKV projection (`fuse_prep == false`) using FP8 WMMA (`16` rows/CTA, `128` threads).
template <int RMAX>
__global__ void __launch_bounds__(128, 4) fp8_qkv_raw_wmma_hip_kernel(
        const uint8_t* __restrict__ proj_fp8,
        const float* __restrict__ proj_scale,
        const float* __restrict__ x0,
        const float* __restrict__ x1,
        const float* __restrict__ x2,
        bool seg_inputs,
        AttnPrep ap) {
    __shared__ __align__(16) Fp8Wmma16Smem<RMAX, 128> sm;
    const int tid = (int) threadIdx.x;
    const int bx = (int) blockIdx.x;
    const int ld_r = tid >> 3;

    const int kvh = ap.kv_heads;
    const int nh = kvh * 3;
    const int proj_q = nh * (kHeadDim * 2 + kRel + 1);
    const int proj_kv = kvh * (kHeadDim + kConv);
    const int n_q_ctas = (proj_q + 15) / 16;
    const int n_kv_ctas = (proj_kv + 15) / 16;

    int seg_row0 = 0, seg_len = 0, mat_row0 = 0;
    const float* x_src = x0;
    float* y_dst = const_cast<float*>(ap.yq);
    int64_t y_ld = ap.ldq;
    if (bx < n_q_ctas) {
        seg_row0 = bx * 16;
        seg_len = proj_q;
        mat_row0 = 0;
    } else if (bx < n_q_ctas + n_kv_ctas) {
        seg_row0 = (bx - n_q_ctas) * 16;
        seg_len = proj_kv;
        mat_row0 = proj_q;
        x_src = seg_inputs ? x1 : x0;
        y_dst = const_cast<float*>(ap.yk);
        y_ld = ap.ldk;
    } else {
        seg_row0 = (bx - n_q_ctas - n_kv_ctas) * 16;
        seg_len = proj_kv;
        mat_row0 = proj_q + proj_kv;
        x_src = seg_inputs ? x2 : x0;
        y_dst = const_cast<float*>(ap.yv);
        y_ld = ap.ldv;
    }

    const int w_row0 = mat_row0 + seg_row0;
    const int w_row_clamped = mat_row0 + min(seg_row0 + ld_r, seg_len - 1);
    fp8_wmma_row16_k128<RMAX>(proj_fp8, proj_scale, x_src, kE, w_row0, w_row_clamped,
                              mat_row0 + seg_len - 1, tid, sm);

    for (int idx = tid; idx < RMAX * 16; idx += 128) {
        const int r = idx >> 4;
        const int row = idx & 15;
        if (seg_row0 + row < seg_len) {
            y_dst[(size_t) r * y_ld + seg_row0 + row] = sm.e.s_out[r][row];
        }
    }
}

// Raw QKV projection (`fuse_prep == false`) scalar fallback (`RMAX < fp8_wmma_min_t()`, `16` rows/CTA, `128` threads).
template <int RMAX>
__global__ void __launch_bounds__(128, 8) fp8_qkv_raw_scalar_hip_kernel(
        const uint8_t* __restrict__ proj_fp8,
        const float* __restrict__ proj_scale,
        const float* __restrict__ x0,
        const float* __restrict__ x1,
        const float* __restrict__ x2,
        bool seg_inputs,
        AttnPrep ap) {
    const int tid = (int) threadIdx.x;
    const int local_row = tid >> 3;
    const int sl = tid & 7;
    const int bx = (int) blockIdx.x;

    const int kvh = ap.kv_heads;
    const int nh = kvh * 3;
    const int proj_q = nh * (kHeadDim * 2 + kRel + 1);
    const int proj_kv = kvh * (kHeadDim + kConv);
    const int n_q_ctas = (proj_q + 15) / 16;
    const int n_kv_ctas = (proj_kv + 15) / 16;

    int seg_row = 0, seg_len = 0, mat_row0 = 0;
    const float* x_src = x0;
    float* y_dst = const_cast<float*>(ap.yq);
    int64_t y_ld = ap.ldq;
    if (bx < n_q_ctas) {
        seg_row = bx * 16 + local_row;
        seg_len = proj_q;
        mat_row0 = 0;
    } else if (bx < n_q_ctas + n_kv_ctas) {
        seg_row = (bx - n_q_ctas) * 16 + local_row;
        seg_len = proj_kv;
        mat_row0 = proj_q;
        x_src = seg_inputs ? x1 : x0;
        y_dst = const_cast<float*>(ap.yk);
        y_ld = ap.ldk;
    } else {
        seg_row = (bx - n_q_ctas - n_kv_ctas) * 16 + local_row;
        seg_len = proj_kv;
        mat_row0 = proj_q + proj_kv;
        x_src = seg_inputs ? x2 : x0;
        y_dst = const_cast<float*>(ap.yv);
        y_ld = ap.ldv;
    }

    const int clamped_row = mat_row0 + min(seg_row, seg_len - 1);
    float val[RMAX];
    qkv_gemv_row16_scalar<RMAX>(proj_fp8, proj_scale, x_src, clamped_row, sl, val);
    if (sl == 0 && seg_row < seg_len) {
#pragma unroll
        for (int r = 0; r < RMAX; ++r) y_dst[(size_t) r * y_ld + seg_row] = val[r];
    }
}

// Fused QKV + decode_prepare (`fuse_prep == true`) for T = 1 (or < fp8_wmma_min_t()):
// Zero global atomics, zero HBM Q reload, zero scratch:
//   - Q (nh CTAs), K (kvh CTAs), V (kvh CTAs): 1 CTA per 128-ch head (256 threads, 4 rows/group, s_x in LDS!)
//   - Gate (nh*4 CTAs): 32 rows/CTA (256 threads, 1 row/group, s_x in LDS!)
//   - R (nh CTAs): 16 rows/CTA (256 threads, 16 lanes/row, s_x in LDS!)
//   - Sink ((nh+15)/16 CTAs): 16 rows/CTA (256 threads, 16 lanes/row, s_x in LDS!)
template <int RMAX, bool FULL>
__global__ void __launch_bounds__(256, 4) fp8_qkv_prep_scalar_hip_kernel(
        const uint8_t* __restrict__ proj_fp8,
        const float* __restrict__ proj_scale,
        const float* __restrict__ x0,
        const float* __restrict__ x1,
        const float* __restrict__ x2,
        bool seg_inputs,
        AttnPrep ap) {
    __shared__ __align__(16) float s_x[RMAX][kE];
    __shared__ __align__(16) float s_ep[RMAX][128];
    __shared__ float s_red[RMAX][4];
    __shared__ float s_dtaps[FULL ? RMAX : 1][kConv];
    __shared__ float s_tau[FULL ? RMAX : 1];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bx = (int) blockIdx.x;

    const int kvh = ap.kv_heads;
    const int nh = kvh * 3;
    const int off_r = nh * kHeadDim;
    const int off_gate = off_r + nh * kRel;
    const int off_sink = off_gate + nh * kHeadDim;
    const int proj_q = off_sink + nh;
    const int proj_kv = kvh * (kHeadDim + kConv);
    const int row_k = proj_q;
    const int row_v = proj_q + proj_kv;
    const int ring_w = kvh * kHeadDim;

    const int q_end = nh;
    const int k_end = q_end + kvh;
    const int v_end = k_end + kvh;
    const int g_end = v_end + nh * 4;
    const int r_end = g_end + nh;

    const float* x_src = x0;
    if (bx >= q_end && bx < k_end) {
        x_src = seg_inputs ? x1 : x0;
    } else if (bx >= k_end && bx < v_end) {
        x_src = seg_inputs ? x2 : x0;
    }

    // Stage RMAX rows of FP32 activation into LDS once (zero K-loop global x loads).
    float4* s_x4 = reinterpret_cast<float4*>(&s_x[0][0]);
    const float4* x4 = reinterpret_cast<const float4*>(x_src);
    constexpr int kTotalF4 = RMAX * (kE / 4);
    for (int i = tid; i < kTotalF4; i += 256) {
        s_x4[i] = x4[i];
    }
    if constexpr (FULL) {
        if (tid < RMAX && (bx < q_end || (bx >= g_end && bx < r_end))) {
            s_tau[tid] = prep::tau_of(ap.pos[tid], ap.log_floor, ap.log_alpha);
        }
    }
    lds_barrier();

    if (bx < v_end) {
        // ---- Q (bx < nh), K (nh..nh+kvh-1), V (nh+kvh..nh+2*kvh-1): 128 rows/CTA, 32 groups x 8 lanes x 4 chunks ----
        const bool is_q = (bx < q_end);
        const bool is_v = (bx >= k_end);
        const int h_or_g = is_q ? bx : (is_v ? (bx - k_end) : (bx - q_end));
        const int mat_base = is_q ? (h_or_g * kHeadDim) : ((is_v ? row_v : row_k) + h_or_g * kHeadDim);

        if constexpr (FULL) {
            if (!is_q) {
                const int tap_base = (is_v ? row_v : row_k) + ring_w + h_or_g * kConv;
                qkv_full_dtaps_inline<RMAX, true>(proj_fp8, proj_scale, nullptr, &s_x[0][0],
                                                  tap_base, warp, lane, s_dtaps);
            }
        }

        const int grp = tid >> 3;   // 0..31
        const int sl = tid & 7;     // 0..7
        const gptr_u8 w_base = uniform_gptr(proj_fp8 + (size_t) mat_base * kE);
        float ws[4];
        float acc[4][RMAX];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int d = grp + c * 32;
            ws[c] = proj_scale[mat_base + d];
#pragma unroll
            for (int r = 0; r < RMAX; ++r) acc[c][r] = 0.0f;
        }

        u32x4_t w0 = load_u4_saddr(w_base, static_cast<uint32_t>((grp + 0 * 32) * kE + sl * 16));
        u32x4_t w1 = load_u4_saddr(w_base, static_cast<uint32_t>((grp + 1 * 32) * kE + sl * 16));
        u32x4_t w2 = load_u4_saddr(w_base, static_cast<uint32_t>((grp + 2 * 32) * kE + sl * 16));
        u32x4_t w3 = load_u4_saddr(w_base, static_cast<uint32_t>((grp + 3 * 32) * kE + sl * 16));

#pragma unroll 1
        for (int k = 0; k < 18; ++k) {
            const int j = k * 8 + sl;
            u32x4_t nw0{}, nw1{}, nw2{}, nw3{};
            if (k < 17) {
                const uint32_t next_x_off = static_cast<uint32_t>((j + 8) * 16);
                nw0 = load_u4_saddr(w_base, static_cast<uint32_t>((grp + 0 * 32) * kE) + next_x_off);
                nw1 = load_u4_saddr(w_base, static_cast<uint32_t>((grp + 1 * 32) * kE) + next_x_off);
                nw2 = load_u4_saddr(w_base, static_cast<uint32_t>((grp + 2 * 32) * kE) + next_x_off);
                nw3 = load_u4_saddr(w_base, static_cast<uint32_t>((grp + 3 * 32) * kE) + next_x_off);
            }
#pragma unroll
            for (int r = 0; r < RMAX; ++r) {
                const F4x4 xr = load_f4x4_lds(reinterpret_cast<const float4*>(&s_x[r][0]), j * 4);
                acc[0][r] = dot16_fp8_f4x4(w0, xr, acc[0][r]);
                acc[1][r] = dot16_fp8_f4x4(w1, xr, acc[1][r]);
                acc[2][r] = dot16_fp8_f4x4(w2, xr, acc[2][r]);
                acc[3][r] = dot16_fp8_f4x4(w3, xr, acc[3][r]);
            }
            w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
        }

        if (is_q) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int d = grp + c * 32;
                const float qs = ap.q_scale[h_or_g * kHeadDim + d];
#pragma unroll
                for (int r = 0; r < RMAX; ++r) {
                    const float qv = sub8_sum(acc[c][r]) * ws[c] * qs;
                    if (sl == 0) s_ep[r][d] = qv;
                }
            }
            lds_barrier();
            if (tid < kHeadDim) {
#pragma unroll
                for (int r = 0; r < RMAX; ++r) {
                    const float qv = s_ep[r][tid];
                    const float ws_ss = warp_sum_f32(qv * qv);
                    if (lane == 0) s_red[r][warp] = ws_ss;
                }
            }
            lds_barrier();
            if (tid < kHeadDim) {
#pragma unroll
                for (int r = 0; r < RMAX; ++r) {
                    const float ss = s_red[r][0] + s_red[r][1] + s_red[r][2] + s_red[r][3];
                    const float tau = FULL ? s_tau[r] : 1.0f;
                    const float f = fminf(ap.qk_clip / (sqrtf(ss) + 1e-6f), 1.0f) * tau;
                    ap.q[((size_t) r * nh + h_or_g) * kHeadDim + tid] = s_ep[r][tid] * f;
                }
            }
            return;
        }

        // K or V epilogue: 4-tap conv + ring update + single-pass LDS norm/clip -> store_kv ONCE!
        if constexpr (FULL) lds_barrier();
        float* __restrict__ ring = is_v ? ap.v_ring : ap.k_ring;
        const float* __restrict__ taps = is_v ? ap.v_conv : ap.k_conv;
        const int p0 = ap.pos[0];
        const float inv_k = FULL ? (1.0f / 3.0f) : rsqrtf((float) kConv + 1.0f);

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int d = grp + c * 32;
            const int c_chan = h_or_g * kHeadDim + d;
            float raw[RMAX];
#pragma unroll
            for (int r = 0; r < RMAX; ++r) raw[r] = sub8_sum(acc[c][r]) * ws[c];
            if (sl == 0) {
                float hist[3];
#pragma unroll
                for (int j = 0; j < 3; ++j) {
                    const int pj = p0 - 1 - j;
                    hist[j] = (pj >= 0) ? ring[(size_t) (pj % kConvRing) * ring_w + c_chan] : 0.0f;
                }
                float wt[kConv];
#pragma unroll
                for (int j = 0; j < kConv; ++j) {
                    wt[j] = taps[c_chan * kConv + (kConv - 1 - j)];
                }
#pragma unroll
                for (int r = 0; r < RMAX; ++r) {
                    float conv_acc = 0.0f;
#pragma unroll
                    for (int j = 0; j < kConv; ++j) {
                        const float x_in = (r - j >= 0) ? raw[r - j] : hist[j - r - 1];
                        float t = wt[j];
                        if constexpr (FULL) t += s_dtaps[r][j];
                        conv_acc = fmaf(t, x_in, conv_acc);
                    }
                    const float v_conv = (conv_acc + raw[r]) * inv_k;
                    ring[(size_t) (ap.pos[r] % kConvRing) * ring_w + c_chan] = raw[r];
                    s_ep[r][d] = v_conv;
                }
            }
        }
        lds_barrier();
        if (tid < kHeadDim) {
#pragma unroll
            for (int r = 0; r < RMAX; ++r) {
                const float vc = s_ep[r][tid];
                const float ws_ss = warp_sum_f32(vc * vc);
                if (lane == 0) s_red[r][warp] = ws_ss;
            }
        }
        lds_barrier();
        if (tid < kHeadDim) {
            void* cache = is_v ? ap.v_cache : ap.k_cache;
#pragma unroll
            for (int r = 0; r < RMAX; ++r) {
                const float ss = s_red[r][0] + s_red[r][1] + s_red[r][2] + s_red[r][3];
                const float f = is_v ? rsqrtf(ss / (float) kHeadDim + ap.eps)
                                     : fminf(ap.qk_clip / (sqrtf(ss) + 1e-6f), 1.0f);
                const size_t cell = ((size_t) (ap.pos[r] % ap.cap) * kvh + h_or_g) * kHeadDim + tid;
                prep::store_kv(cache, ap.fp8, cell, s_ep[r][tid] * f);
            }
        }
        return;
    }

    if (bx < g_end) {
        // ---- Gate CTA: 32 rows/CTA, 32 groups x 8 lanes ----
        const int g_row = (bx - v_end) * 32 + (tid >> 3);
        const int sl = tid & 7;
        const int mat_row = off_gate + g_row;
        const gptr_u8 w_base = uniform_gptr(proj_fp8 + (size_t) (off_gate + (bx - v_end) * 32) * kE);
        const float ws = proj_scale[mat_row];
        float acc[RMAX];
#pragma unroll
        for (int r = 0; r < RMAX; ++r) acc[r] = 0.0f;

        uint32_t voff_w = static_cast<uint32_t>((tid >> 3) * kE + sl * 16);
        u32x4_t w_cur = load_u4_saddr(w_base, voff_w);
#pragma unroll 1
        for (int k = 0; k < 18; ++k) {
            const int j = k * 8 + sl;
            u32x4_t w_nxt{};
            if (k < 17) {
                voff_w += 128u;
                w_nxt = load_u4_saddr(w_base, voff_w);
            }
#pragma unroll
            for (int r = 0; r < RMAX; ++r) {
                const F4x4 xr = load_f4x4_lds(reinterpret_cast<const float4*>(&s_x[r][0]), j * 4);
                acc[r] = dot16_fp8_f4x4(w_cur, xr, acc[r]);
            }
            w_cur = w_nxt;
        }
        float* yq = const_cast<float*>(ap.yq);
#pragma unroll
        for (int r = 0; r < RMAX; ++r) {
            const float v = sub8_sum(acc[r]) * ws;
            if (sl == 0) yq[(size_t) r * ap.ldq + off_gate + g_row] = v;
        }
        return;
    }

    // ---- R (16 rows/CTA) or Sink (<= 16 rows/CTA): 16 rows x 16 lanes/row ----
    const bool is_r = (bx < r_end);
    const int blk_idx = is_r ? (bx - g_end) : (bx - r_end);
    const int local_row = tid >> 4;   // 0..15
    const int sl = tid & 15;          // 0..15
    const int mat_row = is_r ? (off_r + blk_idx * kRel + local_row)
                             : (off_sink + min(blk_idx * 16 + local_row, nh - 1));
    const uint4* __restrict__ wrow = reinterpret_cast<const uint4*>(proj_fp8 + (size_t) mat_row * kE);
    const float ws = proj_scale[mat_row];
    float acc[RMAX];
#pragma unroll
    for (int r = 0; r < RMAX; ++r) acc[r] = 0.0f;

    uint4 w_cur = wrow[sl];
#pragma unroll 1
    for (int k = 0; k < 9; ++k) {
        const int j = k * 16 + sl;
        uint4 w_nxt{};
        if (k < 8) w_nxt = wrow[j + 16];
#pragma unroll
        for (int r = 0; r < RMAX; ++r) {
            const F4x4 xr = load_f4x4_lds(reinterpret_cast<const float4*>(&s_x[r][0]), j * 4);
            acc[r] = dot16_fp8_f4x4(u32x4_t{w_cur.x, w_cur.y, w_cur.z, w_cur.w}, xr, acc[r]);
        }
        w_cur = w_nxt;
    }

    if (is_r) {
        const float rs_w = ap.r_scale[blk_idx * kRel + local_row];
#pragma unroll
        for (int r = 0; r < RMAX; ++r) {
            const float rv = sub16_sum(acc[r]) * ws * rs_w;
            if (sl == 0) s_ep[r][local_row] = rv;
        }
        lds_barrier();
        if (sl == 0) {
#pragma unroll
            for (int r = 0; r < RMAX; ++r) {
                float rs = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) rs += s_ep[r][i] * s_ep[r][i];
                const float tau = FULL ? s_tau[r] : 1.0f;
                const float fr = fminf(ap.rel_clip / (sqrtf(rs) + 1e-6f), 1.0f) * tau;
                ap.r[((size_t) r * nh + blk_idx) * kRel + local_row] = s_ep[r][local_row] * fr;
            }
        }
        return;
    }

    const int h = blk_idx * 16 + local_row;
#pragma unroll
    for (int r = 0; r < RMAX; ++r) {
        const float sv = sub16_sum(acc[r]) * ws;
        if (sl == 0 && h < nh) ap.sink[(size_t) r * nh + h] = sv;
    }
}

// Fused QKV + decode_prepare (`fuse_prep == true`) for T = 2..8 using native gfx1201 FP8 WMMA:
//   - Q/K/V (1 CTA per 128-ch head, 8 warps x 16 rows, K_TILE=64, 0 split-K, 0 global atomics, 0 HBM Q reload)
//   - Gate (32 rows/CTA, 2 warps M x 4-way split-K, K_TILE=128)
//   - R / Sink (16 rows/CTA, 1 warp M x 8-way split-K, K_TILE=256)
template <int RMAX, bool FULL>
__global__ void __launch_bounds__(256, (RMAX <= 4) ? 3 : 2) fp8_qkv_prep_wmma_hip_kernel(
        const uint8_t* __restrict__ proj_fp8,
        const float* __restrict__ proj_scale,
        const float* __restrict__ x0,
        const float* __restrict__ x1,
        const float* __restrict__ x2,
        bool seg_inputs,
        AttnPrep ap) {
    union SmemQkvWmma {
        struct {
            __align__(16) uint8_t s_w[2][128][64];
            __align__(16) uint8_t s_x[2][RMAX][64];
            __align__(16) float s_xd[2][RMAX][2];
        } qkv;
        struct {
            __align__(16) uint8_t s_w[2][32][128];
            __align__(16) uint8_t s_x[2][RMAX][128];
            __align__(16) float s_xd[2][RMAX][4];
        } gate;
        struct {
            __align__(16) uint8_t s_w[2][16][256];
            __align__(16) uint8_t s_x[2][RMAX][256];
            __align__(16) float s_xd[2][RMAX][8];
        } rs;
        struct {
            __align__(16) float s_ep[RMAX][128];
            __align__(16) float s_red[RMAX][4];
        } ep;
        __align__(16) float s_part_g[RMAX][32][4];
        __align__(16) float s_part_rs[RMAX][16][8];
    };
    __shared__ __align__(16) SmemQkvWmma sm;
    __shared__ float s_dtaps[FULL ? RMAX : 1][kConv];
    __shared__ float s_tau[FULL ? RMAX : 1];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi_l = lane >> 4;
    const int bx = (int) blockIdx.x;

    const int kvh = ap.kv_heads;
    const int nh = kvh * 3;
    const int off_r = nh * kHeadDim;
    const int off_gate = off_r + nh * kRel;
    const int off_sink = off_gate + nh * kHeadDim;
    const int proj_q = off_sink + nh;
    const int proj_kv = kvh * (kHeadDim + kConv);
    const int row_k = proj_q;
    const int row_v = proj_q + proj_kv;
    const int ring_w = kvh * kHeadDim;

    const int q_end = nh;
    const int k_end = q_end + kvh;
    const int v_end = k_end + kvh;
    const int g_end = v_end + nh * 4;
    const int r_end = g_end + nh;

    const float* x_src = x0;
    if (bx >= q_end && bx < k_end) {
        x_src = seg_inputs ? x1 : x0;
    } else if (bx >= k_end && bx < v_end) {
        x_src = seg_inputs ? x2 : x0;
    }

    if constexpr (FULL) {
        if (tid < RMAX && (bx < q_end || (bx >= g_end && bx < r_end))) {
            s_tau[tid] = prep::tau_of(ap.pos[tid], ap.log_floor, ap.log_alpha);
        }
    }

    if (bx < v_end) {
        // ---- Q, K, V: 128 rows/CTA, 8 warps x 16 rows, K_TILE = 64 (36 steps) ----
        const bool is_q = (bx < q_end);
        const bool is_v = (bx >= k_end);
        const int h_or_g = is_q ? bx : (is_v ? (bx - k_end) : (bx - q_end));
        const int mat_base = is_q ? (h_or_g * kHeadDim) : ((is_v ? row_v : row_k) + h_or_g * kHeadDim);

        if constexpr (FULL) {
            if (!is_q) {
                const int tap_base = (is_v ? row_v : row_k) + ring_w + h_or_g * kConv;
                qkv_full_dtaps_inline<RMAX, false>(proj_fp8, proj_scale, x_src, nullptr,
                                                   tap_base, warp, lane, s_dtaps);
            }
        }

        const int ld_r = tid >> 2;   // 0..63
        const int ld_c = tid & 3;    // 0..3
        const gptr_u8 s_w_base = uniform_gptr(proj_fp8 + (size_t) mat_base * kE);
        uint32_t voff_w0 = static_cast<uint32_t>(ld_r * kE + ld_c * 16);
        uint32_t voff_w1 = voff_w0 + static_cast<uint32_t>(64 * kE);

        {
            const u32x4_t w0 = load_u4_saddr(s_w_base, voff_w0);
            const u32x4_t w1 = load_u4_saddr(s_w_base, voff_w1);
            XPrefetch<RMAX, 64, 256> xp;
            xp.load(x_src, kE, 0, tid);
            stage_w_swz<64, 128>(sm.qkv.s_w[0], ld_r, ld_c * 2, w0);
            stage_w_swz<64, 128>(sm.qkv.s_w[0], ld_r + 64, ld_c * 2, w1);
            xp.quantize_store(sm.qkv.s_x[0], sm.qkv.s_xd[0], tid);
        }
        lds_barrier();

        constexpr int kAccRows = (RMAX <= 8) ? RMAX : 8;
        float acc[kAccRows];
#pragma unroll
        for (int r = 0; r < kAccRows; ++r) acc[r] = 0.0f;

        const int rw = warp * 16 + l16;
        int buf = 0;
        constexpr int kSteps = kE / 64;   // 36
#pragma unroll 1
        for (int step = 0; step < kSteps; ++step) {
            u32x4_t nw0{}, nw1{};
            XPrefetch<RMAX, 64, 256> xp_nxt;
            const bool has_next = (step + 1 < kSteps);
            if (has_next) {
                voff_w0 += 64u;
                voff_w1 += 64u;
                nw0 = load_u4_saddr(s_w_base, voff_w0);
                nw1 = load_u4_saddr(s_w_base, voff_w1);
                xp_nxt.load(x_src, kE, (step + 1) * 64, tid);
                __builtin_amdgcn_sched_barrier(0);
            }

#pragma unroll
            for (int b = 0; b < 2; ++b) {
                f32x8_t c_blk = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int sb = b * 2 + s;
                    const int k8 = sb * 2 + hi_l;
                    const i32x2_t a = (l16 < RMAX)
                        ? load_lds_fp8x8_swz(sm.qkv.s_x[buf][l16], l16, k8)
                        : i32x2_t{0, 0};
                    const i32x2_t bw = load_lds_fp8x8_swz(sm.qkv.s_w[buf][rw], rw, k8);
                    c_blk = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, bw, c_blk);
                }
                if constexpr (RMAX <= 8) {
                    if (hi_l == 0) {
#pragma unroll
                        for (int r = 0; r < RMAX; ++r) {
                            acc[r] = fmaf(sm.qkv.s_xd[buf][r][b], c_blk[r], acc[r]);
                        }
                    }
                } else {
                    const int r_base = hi_l * 8;
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const int r = r_base + q;
                        if (r < RMAX) {
                            acc[q] = fmaf(sm.qkv.s_xd[buf][r][b], c_blk[q], acc[q]);
                        }
                    }
                }
            }

            if (has_next) {
                const int nbuf = buf ^ 1;
                stage_w_swz<64, 128>(sm.qkv.s_w[nbuf], ld_r, ld_c * 2, nw0);
                stage_w_swz<64, 128>(sm.qkv.s_w[nbuf], ld_r + 64, ld_c * 2, nw1);
                xp_nxt.quantize_store(sm.qkv.s_x[nbuf], sm.qkv.s_xd[nbuf], tid);
                buf = nbuf;
                lds_barrier();
            }
        }

        lds_barrier();   // Protect sm.qkv before reusing union as sm.ep (+ wait for dtaps on FULL K/V).
        const int d = warp * 16 + l16;
        if (is_q) {
            const float ws = proj_scale[mat_base + d];
            const float qs = ap.q_scale[h_or_g * kHeadDim + d];
            const float wqs = ws * qs;
            if constexpr (RMAX <= 8) {
                if (hi_l == 0) {
#pragma unroll
                    for (int r = 0; r < RMAX; ++r) sm.ep.s_ep[r][d] = acc[r] * wqs;
                }
            } else {
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int r = hi_l * 8 + q;
                    if (r < RMAX) sm.ep.s_ep[r][d] = acc[q] * wqs;
                }
            }
            lds_barrier();
            if (tid < kHeadDim) {
#pragma unroll
                for (int r = 0; r < RMAX; ++r) {
                    const float qv = sm.ep.s_ep[r][tid];
                    const float ws_ss = warp_sum_f32(qv * qv);
                    if (lane == 0) sm.ep.s_red[r][warp] = ws_ss;
                }
            }
            lds_barrier();
            if (tid < kHeadDim) {
#pragma unroll
                for (int r = 0; r < RMAX; ++r) {
                    const float ss = sm.ep.s_red[r][0] + sm.ep.s_red[r][1] + sm.ep.s_red[r][2] + sm.ep.s_red[r][3];
                    const float tau = FULL ? s_tau[r] : 1.0f;
                    const float f = fminf(ap.qk_clip / (sqrtf(ss) + 1e-6f), 1.0f) * tau;
                    ap.q[((size_t) r * nh + h_or_g) * kHeadDim + tid] = sm.ep.s_ep[r][tid] * f;
                }
            }
            return;
        }

        // K or V epilogue: 128 lanes (`hi_l == 0`) or 256 lanes (`RMAX > 8`) -> conv + ring -> LDS norm/clip.
        if constexpr (RMAX <= 8) {
            if (hi_l == 0) {
                const float ws = proj_scale[mat_base + d];
                const int c_chan = h_or_g * kHeadDim + d;
                float* __restrict__ ring = is_v ? ap.v_ring : ap.k_ring;
                const float* __restrict__ taps = is_v ? ap.v_conv : ap.k_conv;
                const int p0 = ap.pos[0];
                float hist[3];
#pragma unroll
                for (int j = 0; j < 3; ++j) {
                    const int pj = p0 - 1 - j;
                    hist[j] = (pj >= 0) ? ring[(size_t) (pj % kConvRing) * ring_w + c_chan] : 0.0f;
                }
                float wt[kConv];
#pragma unroll
                for (int j = 0; j < kConv; ++j) {
                    wt[j] = taps[c_chan * kConv + (kConv - 1 - j)];
                }
                float raw[RMAX];
#pragma unroll
                for (int r = 0; r < RMAX; ++r) raw[r] = acc[r] * ws;
                const float inv_k = FULL ? (1.0f / 3.0f) : rsqrtf((float) kConv + 1.0f);
#pragma unroll
                for (int r = 0; r < RMAX; ++r) {
                    float conv_acc = 0.0f;
#pragma unroll
                    for (int j = 0; j < kConv; ++j) {
                        const float x_in = (r - j >= 0) ? raw[r - j] : hist[j - r - 1];
                        float t = wt[j];
                        if constexpr (FULL) t += s_dtaps[r][j];
                        conv_acc = fmaf(t, x_in, conv_acc);
                    }
                    const float v_conv = (conv_acc + raw[r]) * inv_k;
                    ring[(size_t) (ap.pos[r] % kConvRing) * ring_w + c_chan] = raw[r];
                    sm.ep.s_ep[r][d] = v_conv;
                }
            }
            lds_barrier();
        } else {
            const float ws = proj_scale[mat_base + d];
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int r = hi_l * 8 + q;
                if (r < RMAX) sm.ep.s_ep[r][d] = acc[q] * ws;
            }
            lds_barrier();
            const int c_chan = h_or_g * kHeadDim + d;
            float* __restrict__ ring = is_v ? ap.v_ring : ap.k_ring;
            const float* __restrict__ taps = is_v ? ap.v_conv : ap.k_conv;
            const int p0 = ap.pos[0];
            const float h0 = (hi_l == 0 && p0 - 1 >= 0) ? ring[(size_t) ((p0 - 1) % kConvRing) * ring_w + c_chan] : 0.0f;
            const float h1 = (hi_l == 0 && p0 - 2 >= 0) ? ring[(size_t) ((p0 - 2) % kConvRing) * ring_w + c_chan] : 0.0f;
            const float h2 = (hi_l == 0 && p0 - 3 >= 0) ? ring[(size_t) ((p0 - 3) % kConvRing) * ring_w + c_chan] : 0.0f;
            float wt[kConv];
#pragma unroll
            for (int j = 0; j < kConv; ++j) {
                wt[j] = taps[c_chan * kConv + (kConv - 1 - j)];
            }
            const float inv_k = FULL ? (1.0f / 3.0f) : rsqrtf((float) kConv + 1.0f);
            float conv_res[8];
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int r = hi_l * 8 + q;
                if (r < RMAX) {
                    float conv_acc = 0.0f;
#pragma unroll
                    for (int j = 0; j < kConv; ++j) {
                        float x_in;
                        if (hi_l == 0) {
                            if (q - j >= 0) {
                                x_in = sm.ep.s_ep[q - j][d];
                            } else {
                                const int hi_idx = j - q - 1;
                                x_in = (hi_idx == 0) ? h0 : ((hi_idx == 1) ? h1 : h2);
                            }
                        } else {
                            x_in = sm.ep.s_ep[8 + q - j][d];
                        }
                        float t = wt[j];
                        if constexpr (FULL) t += s_dtaps[r][j];
                        conv_acc = fmaf(t, x_in, conv_acc);
                    }
                    const float raw_r = sm.ep.s_ep[r][d];
                    conv_res[q] = (conv_acc + raw_r) * inv_k;
                    ring[(size_t) (ap.pos[r] % kConvRing) * ring_w + c_chan] = raw_r;
                }
            }
            lds_barrier();
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int r = hi_l * 8 + q;
                if (r < RMAX) sm.ep.s_ep[r][d] = conv_res[q];
            }
            lds_barrier();
        }
        if (tid < kHeadDim) {
#pragma unroll
            for (int r = 0; r < RMAX; ++r) {
                const float vc = sm.ep.s_ep[r][tid];
                const float ws_ss = warp_sum_f32(vc * vc);
                if (lane == 0) sm.ep.s_red[r][warp] = ws_ss;
            }
        }
        lds_barrier();
        if (tid < kHeadDim) {
            void* cache = is_v ? ap.v_cache : ap.k_cache;
#pragma unroll
            for (int r = 0; r < RMAX; ++r) {
                const float ss = sm.ep.s_red[r][0] + sm.ep.s_red[r][1] + sm.ep.s_red[r][2] + sm.ep.s_red[r][3];
                const float f = is_v ? rsqrtf(ss / (float) kHeadDim + ap.eps)
                                     : fminf(ap.qk_clip / (sqrtf(ss) + 1e-6f), 1.0f);
                const size_t cell = ((size_t) (ap.pos[r] % ap.cap) * kvh + h_or_g) * kHeadDim + tid;
                prep::store_kv(cache, ap.fp8, cell, sm.ep.s_ep[r][tid] * f);
            }
        }
        return;
    }

    if (bx < g_end) {
        // ---- Gate: 32 rows/CTA, 2 warps M x 4-way split-K, K_TILE = 128 (18 steps) ----
        const int g_row0 = (bx - v_end) * 32;
        const int mat_row0 = off_gate + g_row0;
        const int wm = warp >> 2;    // 0..1
        const int wk = warp & 3;     // 0..3
        const int ld_r = tid >> 3;   // 0..31
        const int ld_c = tid & 7;    // 0..7
        const gptr_u8 s_w_base = uniform_gptr(proj_fp8 + (size_t) mat_row0 * kE);
        uint32_t voff_w = static_cast<uint32_t>(ld_r * kE + ld_c * 16);

        {
            const u32x4_t w0 = load_u4_saddr(s_w_base, voff_w);
            XPrefetch<RMAX, 128, 256> xp;
            xp.load(x_src, kE, 0, tid);
            stage_w_swz<128, 32>(sm.gate.s_w[0], ld_r, ld_c * 2, w0);
            xp.quantize_store(sm.gate.s_x[0], sm.gate.s_xd[0], tid);
        }
        lds_barrier();

        constexpr int kAccRowsG = (RMAX <= 8) ? RMAX : 8;
        float acc[kAccRowsG];
#pragma unroll
        for (int r = 0; r < kAccRowsG; ++r) acc[r] = 0.0f;

        const int rw = wm * 16 + l16;
        const int k8_base = wk * 4;
        int buf = 0;
        constexpr int kSteps = kE / 128;   // 18
#pragma unroll 1
        for (int step = 0; step < kSteps; ++step) {
            u32x4_t w_nxt{};
            XPrefetch<RMAX, 128, 256> xp_nxt;
            const bool has_next = (step + 1 < kSteps);
            if (has_next) {
                voff_w += 128u;
                w_nxt = load_u4_saddr(s_w_base, voff_w);
                xp_nxt.load(x_src, kE, (step + 1) * 128, tid);
                __builtin_amdgcn_sched_barrier(0);
            }

            f32x8_t c_blk = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int k8 = k8_base + s * 2 + hi_l;
                const i32x2_t a = (l16 < RMAX)
                    ? load_lds_fp8x8_swz(sm.gate.s_x[buf][l16], l16, k8)
                    : i32x2_t{0, 0};
                const i32x2_t bw = load_lds_fp8x8_swz(sm.gate.s_w[buf][rw], rw, k8);
                c_blk = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, bw, c_blk);
            }
            if constexpr (RMAX <= 8) {
                if (hi_l == 0) {
#pragma unroll
                    for (int r = 0; r < RMAX; ++r) {
                        acc[r] = fmaf(sm.gate.s_xd[buf][r][wk], c_blk[r], acc[r]);
                    }
                }
            } else {
                const int r_base = hi_l * 8;
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int r = r_base + q;
                    if (r < RMAX) {
                        acc[q] = fmaf(sm.gate.s_xd[buf][r][wk], c_blk[q], acc[q]);
                    }
                }
            }

            if (has_next) {
                const int nbuf = buf ^ 1;
                stage_w_swz<128, 32>(sm.gate.s_w[nbuf], ld_r, ld_c * 2, w_nxt);
                xp_nxt.quantize_store(sm.gate.s_x[nbuf], sm.gate.s_xd[nbuf], tid);
                buf = nbuf;
                lds_barrier();
            }
        }

        lds_barrier();
        if constexpr (RMAX <= 8) {
            if (hi_l == 0) {
#pragma unroll
                for (int r = 0; r < RMAX; ++r) sm.s_part_g[r][rw][wk] = acc[r];
            }
        } else {
            const int r_base = hi_l * 8;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int r = r_base + q;
                if (r < RMAX) sm.s_part_g[r][rw][wk] = acc[q];
            }
        }
        lds_barrier();
        for (int idx = tid; idx < RMAX * 32; idx += 256) {
            const int r = idx >> 5;
            const int row = idx & 31;
            const float ws = proj_scale[mat_row0 + row];
            const float v = (sm.s_part_g[r][row][0] + sm.s_part_g[r][row][1] +
                             sm.s_part_g[r][row][2] + sm.s_part_g[r][row][3]) * ws;
            float* yq = const_cast<float*>(ap.yq);
            yq[(size_t) r * ap.ldq + off_gate + g_row0 + row] = v;
        }
        return;
    }

    // ---- R (16 rows/CTA) or Sink (<= 16 rows/CTA): 8-way split-K, K_TILE = 256 (9 steps) ----
    const bool is_r = (bx < r_end);
    const int blk_idx = is_r ? (bx - g_end) : (bx - r_end);
    const int seg_row0 = blk_idx * 16;
    const int seg_len = is_r ? (nh * kRel) : nh;
    const int mat_base = is_r ? off_r : off_sink;
    const int ld_r = tid >> 4;    // 0..15
    const int ld_c = tid & 15;    // 0..15
    const int clamped_row = mat_base + min(seg_row0 + ld_r, seg_len - 1);
    const gptr_u8 s_w_base = uniform_gptr(proj_fp8 + (size_t) (mat_base + seg_row0) * kE);
    uint32_t voff_w = static_cast<uint32_t>((clamped_row - (mat_base + seg_row0)) * kE + ld_c * 16);

    {
        const u32x4_t w0 = load_u4_saddr(s_w_base, voff_w);
        XPrefetch<RMAX, 256, 256> xp;
        xp.load(x_src, kE, 0, tid);
        stage_w_swz<256, 16>(sm.rs.s_w[0], ld_r, ld_c * 2, w0);
        xp.quantize_store(sm.rs.s_x[0], sm.rs.s_xd[0], tid);
    }
    lds_barrier();

    constexpr int kAccRowsRS = (RMAX <= 8) ? RMAX : 8;
    float acc[kAccRowsRS];
#pragma unroll
    for (int r = 0; r < kAccRowsRS; ++r) acc[r] = 0.0f;

    const int k8_base = warp * 4;
    int buf = 0;
    constexpr int kSteps = kE / 256;   // 9
#pragma unroll 1
    for (int step = 0; step < kSteps; ++step) {
        u32x4_t w_nxt{};
        XPrefetch<RMAX, 256, 256> xp_nxt;
        const bool has_next = (step + 1 < kSteps);
        if (has_next) {
            voff_w += 256u;
            w_nxt = load_u4_saddr(s_w_base, voff_w);
            xp_nxt.load(x_src, kE, (step + 1) * 256, tid);
            __builtin_amdgcn_sched_barrier(0);
        }

        f32x8_t c_blk = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int k8 = k8_base + s * 2 + hi_l;
            const i32x2_t a = (l16 < RMAX)
                ? load_lds_fp8x8_swz(sm.rs.s_x[buf][l16], l16, k8)
                : i32x2_t{0, 0};
            const i32x2_t bw = load_lds_fp8x8_swz(sm.rs.s_w[buf][l16], l16, k8);
            c_blk = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, bw, c_blk);
        }
        if constexpr (RMAX <= 8) {
            if (hi_l == 0) {
#pragma unroll
                for (int r = 0; r < RMAX; ++r) {
                    acc[r] = fmaf(sm.rs.s_xd[buf][r][warp], c_blk[r], acc[r]);
                }
            }
        } else {
            const int r_base = hi_l * 8;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int r = r_base + q;
                if (r < RMAX) {
                    acc[q] = fmaf(sm.rs.s_xd[buf][r][warp], c_blk[q], acc[q]);
                }
            }
        }

        if (has_next) {
            const int nbuf = buf ^ 1;
            stage_w_swz<256, 16>(sm.rs.s_w[nbuf], ld_r, ld_c * 2, w_nxt);
            xp_nxt.quantize_store(sm.rs.s_x[nbuf], sm.rs.s_xd[nbuf], tid);
            buf = nbuf;
            lds_barrier();
        }
    }

    lds_barrier();
    if constexpr (RMAX <= 8) {
        if (hi_l == 0) {
#pragma unroll
            for (int r = 0; r < RMAX; ++r) sm.s_part_rs[r][l16][warp] = acc[r];
        }
    } else {
        const int r_base = hi_l * 8;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int r = r_base + q;
            if (r < RMAX) sm.s_part_rs[r][l16][warp] = acc[q];
        }
    }
    lds_barrier();

    if (tid < RMAX * 16) {
        const int r = tid >> 4;
        const int d = tid & 15;
        const int row_idx = mat_base + min(seg_row0 + d, seg_len - 1);
        float sum8 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum8 += sm.s_part_rs[r][d][w];
        const float val = sum8 * proj_scale[row_idx];
        if (is_r) {
            const float rv = val * ap.r_scale[blk_idx * kRel + d];
            const float rs = sub16_sum(rv * rv);
            const float tau = FULL ? s_tau[r] : 1.0f;
            const float fr = fminf(ap.rel_clip / (sqrtf(rs) + 1e-6f), 1.0f) * tau;
            ap.r[((size_t) r * nh + blk_idx) * kRel + d] = rv * fr;
        } else if (seg_row0 + d < nh) {
            ap.sink[(size_t) r * nh + seg_row0 + d] = val;
        }
    }
}

// ---- 2. Dense OUT (`out_fp8`) + Optional #6B Direct P2P Push ---------------------------------------------------

struct P2pSlots4 {
    float* slots[4];
};

// Scalar OUT path for T = 1 (or < fp8_wmma_min_t()): Grid = (192, 1, 1), Block = (192, 1, 1), 12 rows/CTA, 16 lanes/row.
template <int RMAX, bool DIRECT_PUSH, bool PUSH_FP16>
__global__ void __launch_bounds__(192, 5) fp8_out_decode_scalar_hip_kernel(
        const uint8_t* __restrict__ out_fp8,
        const float* __restrict__ out_scale,
        const float* __restrict__ xo_f32,
        float* __restrict__ o_out,
        int out_cols,
        P2pSlots4 peer_slots,
        uint32_t* __restrict__ seq_d,
        uint32_t* __restrict__ done_d,
        uint32_t* __restrict__ peer_flag,
        bool sys_wb) {
    __shared__ __align__(16) float s_out[RMAX][12];
    __shared__ uint32_t sh_s;

    const int tid = (int) threadIdx.x;
    const int local_row = tid >> 4;   // 0..11
    const int sl = tid & 15;          // 0..15
    const int row = (int) blockIdx.x * 12 + local_row;

    const float4* __restrict__ x_base = reinterpret_cast<const float4*>(xo_f32);
    const int stride4 = out_cols >> 2;
    const uint4* __restrict__ wrow = reinterpret_cast<const uint4*>(out_fp8 + (size_t) row * out_cols);
    const float w_scale = out_scale[row];
    const int n_steps = out_cols >> 8;   // 6 (TP2: 1536) or 12 (1-GPU: 3072)

    if constexpr (DIRECT_PUSH) {
        if (tid == 0) {
            sh_s = __hip_atomic_load(seq_d, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        }
    }

    float acc[RMAX];
#pragma unroll
    for (int r = 0; r < RMAX; ++r) acc[r] = 0.0f;

    uint4 w_cur = wrow[sl];
#pragma unroll 1
    for (int k = 0; k < n_steps - 1; ++k) {
        const int j = k * 16 + sl;
        const uint4 w_nxt = wrow[j + 16];
        __builtin_amdgcn_sched_barrier(0);
        dot16_fp8_strided<RMAX>(w_cur, x_base, stride4, j, acc);
        w_cur = w_nxt;
    }
    dot16_fp8_strided<RMAX>(w_cur, x_base, stride4, (n_steps - 1) * 16 + sl, acc);

#pragma unroll
    for (int r = 0; r < RMAX; ++r) {
        const float v = sub16_sum(acc[r]) * w_scale;
        if (sl == 0) s_out[r][local_row] = v;
    }
    lds_barrier();

    constexpr int n_vec = RMAX * 3;
    if (tid < n_vec) {
        const int r = tid / 3;
        const int q4 = tid - r * 3;
        const int col = (int) blockIdx.x * 12 + q4 * 4;
        const float4 v = *reinterpret_cast<const float4*>(&s_out[r][q4 * 4]);
        *reinterpret_cast<float4*>(o_out + (size_t) r * kE + col) = v;
        if constexpr (DIRECT_PUSH) {
            const int slot = static_cast<int>(sh_s & 3u);
            if constexpr (PUSH_FP16) {
                uint16_t* __restrict__ pdst16 =
                    reinterpret_cast<uint16_t*>(peer_slots.slots[slot]) + (size_t) r * kE + col;
                *reinterpret_cast<uint2*>(pdst16) =
                    make_uint2(pk2_fp16_clamped(v.x, v.y), pk2_fp16_clamped(v.z, v.w));
            } else {
                *reinterpret_cast<float4*>(peer_slots.slots[slot] + (size_t) r * kE + col) = v;
            }
        }
    }

    if constexpr (DIRECT_PUSH) {
        wait_storecnt();
        lds_barrier();
        if (tid == 0) {
            const uint32_t s = sh_s;
            const uint32_t done = __hip_atomic_fetch_add(done_d, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (done == 191u) {
                __hip_atomic_store(done_d, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(seq_d, s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                sys_wb_fence(sys_wb);
                const int slot = static_cast<int>(s & 3u);
                if constexpr (PUSH_FP16) {
                    const uint16_t* __restrict__ tail16 =
                        reinterpret_cast<const uint16_t*>(peer_slots.slots[slot]) + (size_t) (RMAX - 1) * kE;
                    const uint32_t ack = __hip_atomic_load(
                        reinterpret_cast<const uint32_t*>(tail16 + kE - 2),
                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    asm volatile("" : : "r"(ack) : "memory");
                } else {
                    const float* __restrict__ tail32 =
                        peer_slots.slots[slot] + (size_t) (RMAX - 1) * kE;
                    const uint32_t ack = __hip_atomic_load(
                        reinterpret_cast<const uint32_t*>(tail32 + kE - 1),
                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    asm volatile("" : : "r"(ack) : "memory");
                }
                __hip_atomic_store(peer_flag, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    }
}

// Native gfx1201 FP8 WMMA Dense OUT path (T = 2..8):
// Grid = (144, 1, 1), Block = (128, 1, 1): 16 rows/CTA, 4 warps, K_TILE=128, double-buffered 6.4 KB LDS.
template <int RMAX, bool DIRECT_PUSH, bool PUSH_FP16>
__global__ void __launch_bounds__(128, 4) fp8_out_decode_wmma_hip_kernel(
        const uint8_t* __restrict__ out_fp8,
        const float* __restrict__ out_scale,
        const float* __restrict__ xo_f32,
        float* __restrict__ o_out,
        int out_cols,
        P2pSlots4 peer_slots,
        uint32_t* __restrict__ seq_d,
        uint32_t* __restrict__ done_d,
        uint32_t* __restrict__ peer_flag,
        bool sys_wb) {
    __shared__ __align__(16) Fp8Wmma16Smem<RMAX, 128> sm;
    __shared__ uint32_t sh_s;

    const int tid = (int) threadIdx.x;
    const int row0 = (int) blockIdx.x * 16;
    const int ld_r = tid >> 3;

    if constexpr (DIRECT_PUSH) {
        if (tid == 0) {
            sh_s = __hip_atomic_load(seq_d, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        }
    }

    fp8_wmma_row16_k128<RMAX>(out_fp8, out_scale, xo_f32, out_cols, row0, row0 + ld_r, kE - 1, tid, sm);

    constexpr int n_vec = RMAX * 4;
    if (tid < n_vec) {
        const int r = tid >> 2;
        const int q4 = tid & 3;
        const int col = row0 + q4 * 4;
        const float4 v = *reinterpret_cast<const float4*>(&sm.e.s_out[r][q4 * 4]);
        *reinterpret_cast<float4*>(o_out + (size_t) r * kE + col) = v;
        if constexpr (DIRECT_PUSH) {
            const int slot = static_cast<int>(sh_s & 3u);
            if constexpr (PUSH_FP16) {
                uint16_t* __restrict__ pdst16 =
                    reinterpret_cast<uint16_t*>(peer_slots.slots[slot]) + (size_t) r * kE + col;
                *reinterpret_cast<uint2*>(pdst16) =
                    make_uint2(pk2_fp16_clamped(v.x, v.y), pk2_fp16_clamped(v.z, v.w));
            } else {
                *reinterpret_cast<float4*>(peer_slots.slots[slot] + (size_t) r * kE + col) = v;
            }
        }
    }

    if constexpr (DIRECT_PUSH) {
        wait_storecnt();
        lds_barrier();
        if (tid == 0) {
            const uint32_t s = sh_s;
            const uint32_t done = __hip_atomic_fetch_add(done_d, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (done == 143u) {
                __hip_atomic_store(done_d, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(seq_d, s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                sys_wb_fence(sys_wb);
                const int slot = static_cast<int>(s & 3u);
                if constexpr (PUSH_FP16) {
                    const uint16_t* __restrict__ tail16 =
                        reinterpret_cast<const uint16_t*>(peer_slots.slots[slot]) + (size_t) (RMAX - 1) * kE;
                    const uint32_t ack = __hip_atomic_load(
                        reinterpret_cast<const uint32_t*>(tail16 + kE - 2),
                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    asm volatile("" : : "r"(ack) : "memory");
                } else {
                    const float* __restrict__ tail32 =
                        peer_slots.slots[slot] + (size_t) (RMAX - 1) * kE;
                    const uint32_t ack = __hip_atomic_load(
                        reinterpret_cast<const uint32_t*>(tail32 + kE - 1),
                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    asm volatile("" : : "r"(ack) : "memory");
                }
                __hip_atomic_store(peer_flag, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    }
}

// ---- 3. 4 Coda MoE Layers (`experts_fp8`, fixed scale 1/16, fused GU+SwiGLU + DN, vgpr <= 64, SADDR) -----------

template <int NC>
__device__ __forceinline__ void fp8_moe_gu_kloop_nc(
        gptr_u8 s_wg_base, gptr_u8 s_wu_base, uint32_t voff_w0,
        const gptr_u8 (&xp)[NC], int sl,
        float (&acc_g)[NC], float (&acc_u)[NC]) {
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc_g[c] = 0.0f;
        acc_u[c] = 0.0f;
    }
    uint32_t voff_w = voff_w0;
    asm("" : "+v"(voff_w));
    u32x4_t wg_cur = load_u4_saddr(s_wg_base, voff_w);
    u32x4_t wu_cur = load_u4_saddr(s_wu_base, voff_w);
    voff_w += 256u;
    uint32_t voff_x = static_cast<uint32_t>(sl * 64);

    // k = 0..7: opaque voff barrier preserves native SADDR; in-place barrier between c prevents
    // LLVM CSE of 32 FP32 decoded weight VGPRs and multi-c F4x4 hoisting (keeping vgpr <= 64, 8 blk/WGP!).
#pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        asm("" : "+v"(voff_w), "+v"(voff_x));
#pragma unroll
        for (int c = 0; c < NC - 1; ++c) {
            const F4x4 x = load_f4x4_saddr(xp[c], voff_x);
            dot16_fp8_gu_f4x4(wg_cur, wu_cur, x, acc_g[c], acc_u[c]);
            asm volatile("" : "+v"(voff_x), "+v"(wg_cur), "+v"(wu_cur), "+v"(acc_g[c]), "+v"(acc_u[c]));
        }
        const F4x4 xl = load_f4x4_saddr(xp[NC - 1], voff_x);
        __builtin_amdgcn_sched_barrier(0);
        const u32x4_t wg_nxt = load_u4_saddr(s_wg_base, voff_w);
        const u32x4_t wu_nxt = load_u4_saddr(s_wu_base, voff_w);
        __builtin_amdgcn_sched_barrier(0);
        dot16_fp8_gu_f4x4(wg_cur, wu_cur, xl, acc_g[NC - 1], acc_u[NC - 1]);
        wg_cur = wg_nxt;
        wu_cur = wu_nxt;
        voff_w += 256u;
        voff_x += 1024u;
    }

    // Peeled k = 8: no prefetch.
    asm("" : "+v"(voff_x));
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const F4x4 x = load_f4x4_saddr(xp[c], voff_x);
        dot16_fp8_gu_f4x4(wg_cur, wu_cur, x, acc_g[c], acc_u[c]);
        if (c + 1 < NC) {
            asm volatile("" : "+v"(voff_x), "+v"(wg_cur), "+v"(wu_cur), "+v"(acc_g[c]), "+v"(acc_u[c]));
        }
    }
}

__device__ __forceinline__ float apply_swiglu_f32(float g, float u, float gate_softcap, float up_softcap,
                                                  float inv_gc, float inv_uc) {
    if (gate_softcap > 0.0f) {
        const float gc = gate_softcap * fast_tanhf_hip(g * inv_gc);
        const float uc = up_softcap * fast_tanhf_hip(u * inv_uc);
        return __fmul_rn(__fmul_rn(gc, __builtin_amdgcn_rcpf(1.0f + __expf(-g))), uc);
    }
    return __fmul_rn(__fmul_rn(g, __builtin_amdgcn_rcpf(1.0f + __expf(-g))), u);
}

// Grid = (144, cap_groups, 1), Block = (128, 1, 1): 8 paired (Gate, Up) rows/CTA, 16 lanes/row, 9 uint4/lane, 0 LDS.
__global__ void __launch_bounds__(128, 8) fp8_moe_gu_swiglu_decode_hip_kernel(
        const unsigned long long* __restrict__ grp_ptr_fp8,
        const int32_t* __restrict__ grp_start,
        const int32_t* __restrict__ n_groups,
        const int32_t* __restrict__ ent_tok,
        const float* __restrict__ x_f32,
        float* __restrict__ h_f32,
        float gate_softcap,
        float up_softcap,
        float inv_gc,
        float inv_uc) {
    const int ng = *n_groups;
    const int cta_row0 = (int) blockIdx.x * 8;
    const int tid = (int) threadIdx.x;
    const int local_row = tid >> 4;           // 0..7
    const int sl = tid & 15;                  // 0..15
    constexpr size_t kUpOff = (size_t) kF * kE;
    const size_t cta_g_off = (size_t) cta_row0 * kE;
    const size_t cta_u_off = kUpOff + cta_g_off;
    const uint32_t voff_w0 = static_cast<uint32_t>(local_row * kE + sl * 16);
    const uint32_t voff_out = static_cast<uint32_t>(local_row * 4);

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const uint64_t blob = static_cast<uint64_t>(grp_ptr_fp8[g]);
        if (blob == 0ull) continue;
        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];
        const int cnt = e1 - e0;
        if (cnt <= 0) continue;

        const gptr_u8 s_wg_base = uniform_gptr(blob + cta_g_off);
        const gptr_u8 s_wu_base = uniform_gptr(blob + cta_u_off);

        if (cnt == 1) {
            const gptr_u8 xp[1] = {uniform_gptr(x_f32 + (size_t) ent_tok[e0] * kE)};
            float ag[1], au[1];
            fp8_moe_gu_kloop_nc<1>(s_wg_base, s_wu_base, voff_w0, xp, sl, ag, au);
            const float gv = sub16_sum(ag[0]) * kMoeFp8Scale;
            const float uv = sub16_sum(au[0]) * kMoeFp8Scale;
            if (sl == 0) {
                store_f32_saddr(uniform_gptr_mut(h_f32 + (size_t) e0 * kF + cta_row0), voff_out,
                                apply_swiglu_f32(gv, uv, gate_softcap, up_softcap, inv_gc, inv_uc));
            }
        } else if (cnt == 2) {
            const gptr_u8 xp[2] = {
                uniform_gptr(x_f32 + (size_t) ent_tok[e0 + 0] * kE),
                uniform_gptr(x_f32 + (size_t) ent_tok[e0 + 1] * kE)
            };
            float ag[2], au[2];
            fp8_moe_gu_kloop_nc<2>(s_wg_base, s_wu_base, voff_w0, xp, sl, ag, au);
            const float gv0 = sub16_sum(ag[0]) * kMoeFp8Scale, uv0 = sub16_sum(au[0]) * kMoeFp8Scale;
            const float gv1 = sub16_sum(ag[1]) * kMoeFp8Scale, uv1 = sub16_sum(au[1]) * kMoeFp8Scale;
            if (sl == 0) {
                store_f32_saddr(uniform_gptr_mut(h_f32 + (size_t) (e0 + 0) * kF + cta_row0), voff_out,
                                apply_swiglu_f32(gv0, uv0, gate_softcap, up_softcap, inv_gc, inv_uc));
                store_f32_saddr(uniform_gptr_mut(h_f32 + (size_t) (e0 + 1) * kF + cta_row0), voff_out,
                                apply_swiglu_f32(gv1, uv1, gate_softcap, up_softcap, inv_gc, inv_uc));
            }
        } else if (cnt == 3) {
            const gptr_u8 xp[3] = {
                uniform_gptr(x_f32 + (size_t) ent_tok[e0 + 0] * kE),
                uniform_gptr(x_f32 + (size_t) ent_tok[e0 + 1] * kE),
                uniform_gptr(x_f32 + (size_t) ent_tok[e0 + 2] * kE)
            };
            float ag[3], au[3];
            fp8_moe_gu_kloop_nc<3>(s_wg_base, s_wu_base, voff_w0, xp, sl, ag, au);
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const float gv = sub16_sum(ag[c]) * kMoeFp8Scale;
                const float uv = sub16_sum(au[c]) * kMoeFp8Scale;
                if (sl == 0) {
                    store_f32_saddr(uniform_gptr_mut(h_f32 + (size_t) (e0 + c) * kF + cta_row0), voff_out,
                                    apply_swiglu_f32(gv, uv, gate_softcap, up_softcap, inv_gc, inv_uc));
                }
            }
        } else {
            for (int base = e0; base < e1; base += 4) {
                const int n = min(4, e1 - base);
                const gptr_u8 xp[4] = {
                    uniform_gptr(x_f32 + (size_t) ent_tok[base + 0] * kE),
                    uniform_gptr(x_f32 + (size_t) ent_tok[base + min(1, n - 1)] * kE),
                    uniform_gptr(x_f32 + (size_t) ent_tok[base + min(2, n - 1)] * kE),
                    uniform_gptr(x_f32 + (size_t) ent_tok[base + min(3, n - 1)] * kE)
                };
                float ag[4], au[4];
                fp8_moe_gu_kloop_nc<4>(s_wg_base, s_wu_base, voff_w0, xp, sl, ag, au);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float gv = sub16_sum(ag[c]) * kMoeFp8Scale;
                    const float uv = sub16_sum(au[c]) * kMoeFp8Scale;
                    if (sl == 0 && c < n) {
                        store_f32_saddr(uniform_gptr_mut(h_f32 + (size_t) (base + c) * kF + cta_row0), voff_out,
                                        apply_swiglu_f32(gv, uv, gate_softcap, up_softcap, inv_gc, inv_uc));
                    }
                }
            }
        }
    }
}

template <int NC>
__device__ __forceinline__ void fp8_moe_dn_kloop_nc(
        gptr_u8 s_wd_base, uint32_t voff_w0,
        const gptr_u8 (&hp)[NC], int sl,
        float (&acc)[NC]) {
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    uint32_t voff_w = voff_w0;
    asm("" : "+v"(voff_w));
    u32x4_t w_cur = load_u4_saddr(s_wd_base, voff_w);
    voff_w += 128u;
    uint32_t voff_h = static_cast<uint32_t>(sl * 64);

    // k = 0..7: opaque voff barrier preserves native SADDR; in-place barrier between c prevents
    // LLVM CSE of 16 FP32 decoded weight VGPRs and multi-c F4x4 hoisting (keeping vgpr <= 56, 8 blk/WGP!).
#pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        asm("" : "+v"(voff_w), "+v"(voff_h));
#pragma unroll
        for (int c = 0; c < NC - 1; ++c) {
            const F4x4 h = load_f4x4_saddr(hp[c], voff_h);
            acc[c] = dot16_fp8_f4x4(w_cur, h, acc[c]);
            asm volatile("" : "+v"(voff_h), "+v"(w_cur), "+v"(acc[c]));
        }
        const F4x4 hl = load_f4x4_saddr(hp[NC - 1], voff_h);
        __builtin_amdgcn_sched_barrier(0);
        const u32x4_t w_nxt = load_u4_saddr(s_wd_base, voff_w);
        __builtin_amdgcn_sched_barrier(0);
        acc[NC - 1] = dot16_fp8_f4x4(w_cur, hl, acc[NC - 1]);
        w_cur = w_nxt;
        voff_w += 128u;
        voff_h += 512u;
    }

    // Peeled k = 8: no prefetch.
    asm("" : "+v"(voff_h));
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const F4x4 h = load_f4x4_saddr(hp[c], voff_h);
        acc[c] = dot16_fp8_f4x4(w_cur, h, acc[c]);
        if (c + 1 < NC) {
            asm volatile("" : "+v"(voff_h), "+v"(w_cur), "+v"(acc[c]));
        }
    }
}

// Grid = (144, cap_groups, 1), Block = (128, 1, 1): 16 rows/CTA, 8 lanes/row, 9 uint4/lane, 0 LDS.
__global__ void __launch_bounds__(128, 8) fp8_moe_dn_decode_hip_kernel(
        const unsigned long long* __restrict__ grp_ptr_fp8,
        const int32_t* __restrict__ grp_start,
        const int32_t* __restrict__ n_groups,
        const int32_t* __restrict__ ent_dst,
        const float* __restrict__ h_f32,
        float* __restrict__ out) {
    const int ng = *n_groups;
    const int cta_row0 = (int) blockIdx.x * 16;
    const int tid = (int) threadIdx.x;
    const int local_row = tid >> 3;           // 0..15
    const int sl = tid & 7;                   // 0..7
    constexpr size_t kDownOff = (size_t) 2 * kF * kE;
    const size_t cta_d_off = kDownOff + (size_t) cta_row0 * kF;
    const uint32_t voff_w0 = static_cast<uint32_t>(local_row * kF + sl * 16);
    const uint32_t voff_out = static_cast<uint32_t>(local_row * 4);

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const uint64_t blob = static_cast<uint64_t>(grp_ptr_fp8[g]);
        if (blob == 0ull) continue;
        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];
        const int cnt = e1 - e0;
        if (cnt <= 0) continue;

        const gptr_u8 s_wd_base = uniform_gptr(blob + cta_d_off);

        if (cnt == 1) {
            const gptr_u8 hp[1] = {uniform_gptr(h_f32 + (size_t) e0 * kF)};
            float acc[1];
            fp8_moe_dn_kloop_nc<1>(s_wd_base, voff_w0, hp, sl, acc);
            const float v = sub8_sum(acc[0]) * kMoeFp8Scale;
            if (sl == 0) {
                store_f32_saddr(uniform_gptr_mut(out + (size_t) ent_dst[e0] * kE + cta_row0), voff_out, v);
            }
        } else if (cnt == 2) {
            const gptr_u8 hp[2] = {
                uniform_gptr(h_f32 + (size_t) (e0 + 0) * kF),
                uniform_gptr(h_f32 + (size_t) (e0 + 1) * kF)
            };
            float acc[2];
            fp8_moe_dn_kloop_nc<2>(s_wd_base, voff_w0, hp, sl, acc);
            const float v0 = sub8_sum(acc[0]) * kMoeFp8Scale;
            const float v1 = sub8_sum(acc[1]) * kMoeFp8Scale;
            if (sl == 0) {
                store_f32_saddr(uniform_gptr_mut(out + (size_t) ent_dst[e0 + 0] * kE + cta_row0), voff_out, v0);
                store_f32_saddr(uniform_gptr_mut(out + (size_t) ent_dst[e0 + 1] * kE + cta_row0), voff_out, v1);
            }
        } else if (cnt == 3) {
            const gptr_u8 hp[3] = {
                uniform_gptr(h_f32 + (size_t) (e0 + 0) * kF),
                uniform_gptr(h_f32 + (size_t) (e0 + 1) * kF),
                uniform_gptr(h_f32 + (size_t) (e0 + 2) * kF)
            };
            float acc[3];
            fp8_moe_dn_kloop_nc<3>(s_wd_base, voff_w0, hp, sl, acc);
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const float v = sub8_sum(acc[c]) * kMoeFp8Scale;
                if (sl == 0) {
                    store_f32_saddr(uniform_gptr_mut(out + (size_t) ent_dst[e0 + c] * kE + cta_row0), voff_out, v);
                }
            }
        } else {
            for (int base = e0; base < e1; base += 4) {
                const int n = min(4, e1 - base);
                const gptr_u8 hp[4] = {
                    uniform_gptr(h_f32 + (size_t) (base + 0) * kF),
                    uniform_gptr(h_f32 + (size_t) (base + min(1, n - 1)) * kF),
                    uniform_gptr(h_f32 + (size_t) (base + min(2, n - 1)) * kF),
                    uniform_gptr(h_f32 + (size_t) (base + min(3, n - 1)) * kF)
                };
                float acc[4];
                fp8_moe_dn_kloop_nc<4>(s_wd_base, voff_w0, hp, sl, acc);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float v = sub8_sum(acc[c]) * kMoeFp8Scale;
                    if (sl == 0 && c < n) {
                        store_f32_saddr(uniform_gptr_mut(out + (size_t) ent_dst[base + c] * kE + cta_row0), voff_out, v);
                    }
                }
            }
        }
    }
}

// V2 Coda FP8 MoE kernels (`BASALT_FP8_MOE_V2=1` default):
//   - GU+SwiGLU: Block=256 (16 rows/CTA, grid=72), early weight prefetch at c=0, dual accumulators (NC<=3),
//     256 B LDS + 4-wave parallel coalesced float4 store (`store_f32x4_saddr`).
//   - DN: Block=256 (32 rows/CTA, grid=72), conflict-free LDS h_f32 staging (`s_h[4][9][4][8]`), dual accumulators,
//     early weight prefetch before c=0, 512 B LDS + 4-wave parallel coalesced float4 store (`store_f32x4_saddr`).

template <int NC>
__device__ __forceinline__ void fp8_moe_gu_v2_kloop_nc(
        gptr_u8 s_wg_base, gptr_u8 s_wu_base, uint32_t voff_w0,
        const gptr_u8 (&xp)[NC], int sl,
        float (&acc_g)[NC], float (&acc_u)[NC]) {
    uint32_t voff_w = voff_w0;
    asm("" : "+v"(voff_w));
    u32x4_t wg_cur = load_u4_saddr(s_wg_base, voff_w);
    u32x4_t wu_cur = load_u4_saddr(s_wu_base, voff_w);
    voff_w += 256u;
    uint32_t voff_x = static_cast<uint32_t>(sl * 64);

    if constexpr (NC <= 3) {
        float ag0[NC], ag1[NC], au0[NC], au1[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            ag0[c] = 0.0f;
            ag1[c] = 0.0f;
            au0[c] = 0.0f;
            au1[c] = 0.0f;
        }
#pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            asm("" : "+v"(voff_w), "+v"(voff_x));
            const F4x4 x0 = load_f4x4_saddr(xp[0], voff_x);
            __builtin_amdgcn_sched_barrier(0);
            const u32x4_t wg_nxt = load_u4_saddr(s_wg_base, voff_w);
            const u32x4_t wu_nxt = load_u4_saddr(s_wu_base, voff_w);
            __builtin_amdgcn_sched_barrier(0);
            dot16_fp8_gu_f4x4_dual(wg_cur, wu_cur, x0, ag0[0], ag1[0], au0[0], au1[0]);
            if constexpr (NC > 1) {
                asm volatile("" : "+v"(voff_x), "+v"(wg_cur), "+v"(wu_cur),
                             "+v"(ag0[0]), "+v"(ag1[0]), "+v"(au0[0]), "+v"(au1[0]));
#pragma unroll
                for (int c = 1; c < NC; ++c) {
                    const F4x4 xc = load_f4x4_saddr(xp[c], voff_x);
                    dot16_fp8_gu_f4x4_dual(wg_cur, wu_cur, xc, ag0[c], ag1[c], au0[c], au1[c]);
                    if (c + 1 < NC) {
                        asm volatile("" : "+v"(voff_x), "+v"(wg_cur), "+v"(wu_cur),
                                     "+v"(ag0[c]), "+v"(ag1[c]), "+v"(au0[c]), "+v"(au1[c]));
                    }
                }
            }
            wg_cur = wg_nxt;
            wu_cur = wu_nxt;
            voff_w += 256u;
            voff_x += 1024u;
        }
        asm("" : "+v"(voff_x));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const F4x4 x = load_f4x4_saddr(xp[c], voff_x);
            dot16_fp8_gu_f4x4_dual(wg_cur, wu_cur, x, ag0[c], ag1[c], au0[c], au1[c]);
            if (c + 1 < NC) {
                asm volatile("" : "+v"(voff_x), "+v"(wg_cur), "+v"(wu_cur),
                             "+v"(ag0[c]), "+v"(ag1[c]), "+v"(au0[c]), "+v"(au1[c]));
            }
            acc_g[c] = ag0[c] + ag1[c];
            acc_u[c] = au0[c] + au1[c];
        }
    } else {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            acc_g[c] = 0.0f;
            acc_u[c] = 0.0f;
        }
#pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            asm("" : "+v"(voff_w), "+v"(voff_x));
            const F4x4 x0 = load_f4x4_saddr(xp[0], voff_x);
            __builtin_amdgcn_sched_barrier(0);
            const u32x4_t wg_nxt = load_u4_saddr(s_wg_base, voff_w);
            const u32x4_t wu_nxt = load_u4_saddr(s_wu_base, voff_w);
            __builtin_amdgcn_sched_barrier(0);
            dot16_fp8_gu_f4x4(wg_cur, wu_cur, x0, acc_g[0], acc_u[0]);
            asm volatile("" : "+v"(voff_x), "+v"(wg_cur), "+v"(wu_cur), "+v"(acc_g[0]), "+v"(acc_u[0]));
#pragma unroll
            for (int c = 1; c < NC; ++c) {
                const F4x4 xc = load_f4x4_saddr(xp[c], voff_x);
                dot16_fp8_gu_f4x4(wg_cur, wu_cur, xc, acc_g[c], acc_u[c]);
                if (c + 1 < NC) {
                    asm volatile("" : "+v"(voff_x), "+v"(wg_cur), "+v"(wu_cur), "+v"(acc_g[c]), "+v"(acc_u[c]));
                }
            }
            wg_cur = wg_nxt;
            wu_cur = wu_nxt;
            voff_w += 256u;
            voff_x += 1024u;
        }
        asm("" : "+v"(voff_x));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const F4x4 x = load_f4x4_saddr(xp[c], voff_x);
            dot16_fp8_gu_f4x4(wg_cur, wu_cur, x, acc_g[c], acc_u[c]);
            if (c + 1 < NC) {
                asm volatile("" : "+v"(voff_x), "+v"(wg_cur), "+v"(wu_cur), "+v"(acc_g[c]), "+v"(acc_u[c]));
            }
        }
    }
}

template <int NC>
__device__ __forceinline__ void fp8_moe_gu_v2_step_nc(
        gptr_u8 s_wg_base, gptr_u8 s_wu_base, uint32_t voff_w0,
        const gptr_u8 (&xp)[NC], int base, int n_valid, int cta_row0,
        int local_row, int sl,
        float gate_softcap, float up_softcap, float inv_gc, float inv_uc,
        float (&s_out)[4][16], bool& s_out_dirty, float* __restrict__ h_f32) {
    float ag[NC], au[NC];
    fp8_moe_gu_v2_kloop_nc<NC>(s_wg_base, s_wu_base, voff_w0, xp, sl, ag, au);
    __builtin_amdgcn_sched_barrier(0);
    if (s_out_dirty) {
        lds_barrier();
        s_out_dirty = false;
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float gv = sub16_sum(ag[c]) * kMoeFp8Scale;
        const float uv = sub16_sum(au[c]) * kMoeFp8Scale;
        if (sl == 0 && c < n_valid) {
            s_out[c][local_row] = apply_swiglu_f32(gv, uv, gate_softcap, up_softcap, inv_gc, inv_uc);
        }
    }
    lds_barrier();
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int wave = tid >> 5;
        const int lane = tid & 31;
        if (wave < n_valid && lane < 4) {
            const f32x4_t v = *reinterpret_cast<const f32x4_t*>(&s_out[wave][lane * 4]);
            store_f32x4_saddr(uniform_gptr_mut(h_f32 + (size_t) (base + wave) * kF + cta_row0),
                              static_cast<uint32_t>(lane * 16), v);
        }
    }
    s_out_dirty = true;
}

// Grid = (72, cap_groups, 1), Block = (256, 1, 1): 16 paired (Gate, Up) rows/CTA, 16 lanes/row, 256 B LDS coalesced float4 store.
__global__ void __launch_bounds__(256, 4) fp8_moe_gu_swiglu_v2_hip_kernel(
        const unsigned long long* __restrict__ grp_ptr_fp8,
        const int32_t* __restrict__ grp_start,
        const int32_t* __restrict__ n_groups,
        const int32_t* __restrict__ ent_tok,
        const float* __restrict__ x_f32,
        float* __restrict__ h_f32,
        float gate_softcap,
        float up_softcap,
        float inv_gc,
        float inv_uc) {
    __shared__ __align__(16) float s_out[4][16];          // 256 B

    const int ng = *n_groups;
    const int cta_row0 = (int) blockIdx.x * 16;
    const int tid = (int) threadIdx.x;
    const int local_row = tid >> 4;           // 0..15
    const int sl = tid & 15;                  // 0..15
    constexpr size_t kUpOff = (size_t) kF * kE;
    const size_t cta_g_off = (size_t) cta_row0 * kE;
    const size_t cta_u_off = kUpOff + cta_g_off;
    const uint32_t voff_w0 = static_cast<uint32_t>(local_row * kE + sl * 16);
    bool s_out_dirty = false;

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const uint64_t blob_raw = static_cast<uint64_t>(grp_ptr_fp8[g]);
        if (blob_raw == 0ull) continue;
        const uint32_t blob_lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(blob_raw));
        const uint32_t blob_hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(blob_raw >> 32));
        const uint64_t blob = (static_cast<uint64_t>(blob_hi) << 32) | blob_lo;
        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];
        const int cnt = e1 - e0;
        if (cnt <= 0) continue;

        const gptr_u8 s_wg_base = uniform_gptr(blob + cta_g_off);
        const gptr_u8 s_wu_base = uniform_gptr(blob + cta_u_off);

        if (cnt == 1) {
            const gptr_u8 xp[1] = {uniform_gptr(x_f32 + (size_t) ent_tok[e0] * kE)};
            fp8_moe_gu_v2_step_nc<1>(s_wg_base, s_wu_base, voff_w0, xp, e0, 1, cta_row0,
                                     local_row, sl, gate_softcap, up_softcap, inv_gc, inv_uc,
                                     s_out, s_out_dirty, h_f32);
        } else if (cnt == 2) {
            const gptr_u8 xp[2] = {
                uniform_gptr(x_f32 + (size_t) ent_tok[e0 + 0] * kE),
                uniform_gptr(x_f32 + (size_t) ent_tok[e0 + 1] * kE)
            };
            fp8_moe_gu_v2_step_nc<2>(s_wg_base, s_wu_base, voff_w0, xp, e0, 2, cta_row0,
                                     local_row, sl, gate_softcap, up_softcap, inv_gc, inv_uc,
                                     s_out, s_out_dirty, h_f32);
        } else if (cnt == 3) {
            const gptr_u8 xp[3] = {
                uniform_gptr(x_f32 + (size_t) ent_tok[e0 + 0] * kE),
                uniform_gptr(x_f32 + (size_t) ent_tok[e0 + 1] * kE),
                uniform_gptr(x_f32 + (size_t) ent_tok[e0 + 2] * kE)
            };
            fp8_moe_gu_v2_step_nc<3>(s_wg_base, s_wu_base, voff_w0, xp, e0, 3, cta_row0,
                                     local_row, sl, gate_softcap, up_softcap, inv_gc, inv_uc,
                                     s_out, s_out_dirty, h_f32);
        } else {
            for (int base = e0; base < e1; base += 4) {
                const int n = min(4, e1 - base);
                const int i1 = base + min(1, n - 1);
                const int i2 = base + min(2, n - 1);
                const int i3 = base + min(3, n - 1);
                const gptr_u8 xp[4] = {
                    uniform_gptr(x_f32 + (size_t) ent_tok[base + 0] * kE),
                    uniform_gptr(x_f32 + (size_t) ent_tok[i1] * kE),
                    uniform_gptr(x_f32 + (size_t) ent_tok[i2] * kE),
                    uniform_gptr(x_f32 + (size_t) ent_tok[i3] * kE)
                };
                fp8_moe_gu_v2_step_nc<4>(s_wg_base, s_wu_base, voff_w0, xp, base, n, cta_row0,
                                         local_row, sl, gate_softcap, up_softcap, inv_gc, inv_uc,
                                         s_out, s_out_dirty, h_f32);
            }
        }
    }
}

template <int NC>
__device__ __forceinline__ void fp8_moe_dn_v2_kloop_nc(
        gptr_u8 s_wd_base, uint32_t voff_w0,
        const f32x4_t (&s_h)[4][9][4][8], int sl, int n_valid,
        float (&acc)[NC]) {
    float acc0[NC], acc1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc0[c] = 0.0f;
        acc1[c] = 0.0f;
    }
    uint32_t voff_w = voff_w0;
    asm("" : "+v"(voff_w));
    u32x4_t w_cur = load_u4_saddr(s_wd_base, voff_w);
    voff_w += 128u;

#pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        asm("" : "+v"(voff_w));
        const u32x4_t w_nxt = load_u4_saddr(s_wd_base, voff_w);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (NC < 4 || c < n_valid) {
                acc0[c] = fma4_fp8(w_cur[0], s_h[c][k][0][sl], acc0[c]);
                acc1[c] = fma4_fp8(w_cur[1], s_h[c][k][1][sl], acc1[c]);
                __builtin_amdgcn_sched_barrier(0);
                acc0[c] = fma4_fp8(w_cur[2], s_h[c][k][2][sl], acc0[c]);
                acc1[c] = fma4_fp8(w_cur[3], s_h[c][k][3][sl], acc1[c]);
                if (c + 1 < NC) {
                    asm volatile("" : "+v"(w_cur), "+v"(acc0[c]), "+v"(acc1[c]));
                }
            }
        }
        w_cur = w_nxt;
        voff_w += 128u;
    }

#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (NC < 4 || c < n_valid) {
            acc0[c] = fma4_fp8(w_cur[0], s_h[c][8][0][sl], acc0[c]);
            acc1[c] = fma4_fp8(w_cur[1], s_h[c][8][1][sl], acc1[c]);
            __builtin_amdgcn_sched_barrier(0);
            acc0[c] = fma4_fp8(w_cur[2], s_h[c][8][2][sl], acc0[c]);
            acc1[c] = fma4_fp8(w_cur[3], s_h[c][8][3][sl], acc1[c]);
            if (c + 1 < NC) {
                asm volatile("" : "+v"(w_cur), "+v"(acc0[c]), "+v"(acc1[c]));
            }
        }
        acc[c] = acc0[c] + acc1[c];
    }
}

template <int NC>
__device__ __forceinline__ void fp8_moe_dn_v2_step_nc(
        gptr_u8 s_wd_base, uint32_t voff_w0,
        const gptr_u8 (&hp)[NC],
        const int32_t* __restrict__ ent_dst, int base, int n_valid, int cta_row0,
        int local_row, int sl,
        f32x4_t (&s_h)[4][9][4][8], float (&s_out)[4][32], float* __restrict__ out) {
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int k_ld = tid >> 5;            // 0..7
        const int q_ld = (tid >> 3) & 3;      // 0..3
        const int sl_ld = tid & 7;            // 0..7
        const uint32_t voff_h0 = static_cast<uint32_t>((k_ld * 32 + sl_ld * 4 + q_ld) * 16);
        const uint32_t voff_h8 = static_cast<uint32_t>((8 * 32 + sl_ld * 4 + q_ld) * 16);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < n_valid) {
                s_h[c][k_ld][q_ld][sl_ld] = load_f4_saddr(hp[c], voff_h0);
                if (tid < 32) {
                    s_h[c][8][q_ld][sl_ld] = load_f4_saddr(hp[c], voff_h8);
                }
            }
        }
    }
    lds_barrier();

    float acc[NC];
    fp8_moe_dn_v2_kloop_nc<NC>(s_wd_base, voff_w0, s_h, sl, n_valid, acc);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = sub8_sum(acc[c]) * kMoeFp8Scale;
        if (sl == 0 && c < n_valid) {
            s_out[c][local_row] = v;
        }
    }
    lds_barrier();
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int wave = tid >> 5;
        const int lane = tid & 31;
        if (wave < n_valid && lane < 8) {
            const f32x4_t v = *reinterpret_cast<const f32x4_t*>(&s_out[wave][lane * 4]);
            store_f32x4_saddr(uniform_gptr_mut(out + (size_t) ent_dst[base + wave] * kE + cta_row0),
                              static_cast<uint32_t>(lane * 16), v);
        }
    }
}

// Grid = (72, cap_groups, 1), Block = (256, 1, 1): 32 rows/CTA, 8 lanes/row, conflict-free LDS h_f32 + 512 B LDS float4 store.
__global__ void __launch_bounds__(256, 4) fp8_moe_dn_v2_hip_kernel(
        const unsigned long long* __restrict__ grp_ptr_fp8,
        const int32_t* __restrict__ grp_start,
        const int32_t* __restrict__ n_groups,
        const int32_t* __restrict__ ent_dst,
        const float* __restrict__ h_f32,
        float* __restrict__ out) {
    __shared__ __align__(16) f32x4_t s_h[4][9][4][8];    // 18,432 B (conflict-free 32-bank layout)
    __shared__ __align__(16) float s_out[4][32];          //    512 B

    const int ng = *n_groups;
    const int cta_row0 = (int) blockIdx.x * 32;
    const int tid = (int) threadIdx.x;
    const int local_row = tid >> 3;           // 0..31
    const int sl = tid & 7;                   // 0..7
    constexpr size_t kDownOff = (size_t) 2 * kF * kE;
    const size_t cta_d_off = kDownOff + (size_t) cta_row0 * kF;
    const uint32_t voff_w0 = static_cast<uint32_t>(local_row * kF + sl * 16);

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const uint64_t blob_raw = static_cast<uint64_t>(grp_ptr_fp8[g]);
        if (blob_raw == 0ull) continue;
        const uint32_t blob_lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(blob_raw));
        const uint32_t blob_hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(blob_raw >> 32));
        const uint64_t blob = (static_cast<uint64_t>(blob_hi) << 32) | blob_lo;
        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];
        const int cnt = e1 - e0;
        if (cnt <= 0) continue;

        const gptr_u8 s_wd_base = uniform_gptr(blob + cta_d_off);

        if (cnt == 1) {
            const gptr_u8 hp[1] = {uniform_gptr(h_f32 + (size_t) e0 * kF)};
            fp8_moe_dn_v2_step_nc<1>(s_wd_base, voff_w0, hp, ent_dst, e0, 1, cta_row0,
                                     local_row, sl, s_h, s_out, out);
        } else if (cnt == 2) {
            const gptr_u8 hp[2] = {
                uniform_gptr(h_f32 + (size_t) (e0 + 0) * kF),
                uniform_gptr(h_f32 + (size_t) (e0 + 1) * kF)
            };
            fp8_moe_dn_v2_step_nc<2>(s_wd_base, voff_w0, hp, ent_dst, e0, 2, cta_row0,
                                     local_row, sl, s_h, s_out, out);
        } else if (cnt == 3) {
            const gptr_u8 hp[3] = {
                uniform_gptr(h_f32 + (size_t) (e0 + 0) * kF),
                uniform_gptr(h_f32 + (size_t) (e0 + 1) * kF),
                uniform_gptr(h_f32 + (size_t) (e0 + 2) * kF)
            };
            fp8_moe_dn_v2_step_nc<3>(s_wd_base, voff_w0, hp, ent_dst, e0, 3, cta_row0,
                                     local_row, sl, s_h, s_out, out);
        } else {
            for (int base = e0; base < e1; base += 4) {
                const int n = min(4, e1 - base);
                const int i1 = base + min(1, n - 1);
                const int i2 = base + min(2, n - 1);
                const int i3 = base + min(3, n - 1);
                const gptr_u8 hp[4] = {
                    uniform_gptr(h_f32 + (size_t) (base + 0) * kF),
                    uniform_gptr(h_f32 + (size_t) i1 * kF),
                    uniform_gptr(h_f32 + (size_t) i2 * kF),
                    uniform_gptr(h_f32 + (size_t) i3 * kF)
                };
                fp8_moe_dn_v2_step_nc<4>(s_wd_base, voff_w0, hp, ent_dst, base, n, cta_row0,
                                         local_row, sl, s_h, s_out, out);
            }
        }
    }
}

template <int RMAX>
void launch_qkv_prep(const uint8_t* proj_fp8, const float* proj_fp8_scale,
                     const float* x0, const float* x1, const float* x2, bool seg_inputs,
                     const AttnPrep& ap, bool fuse_prep, cudaStream_t s) {
    const int kvh = ap.kv_heads;
    const int nh = kvh * 3;
    const bool use_wmma = (RMAX >= 5) || (RMAX >= fp8_wmma_min_t());
    if (fuse_prep) {
        const unsigned grid_x = static_cast<unsigned>(nh + 2 * kvh + nh * 5 + ((nh + 15) / 16));
        if constexpr (RMAX <= 4) {
            if (!use_wmma) {
                if (ap.full) {
                    fp8_qkv_prep_scalar_hip_kernel<RMAX, true><<<grid_x, 256, 0, s>>>(
                        proj_fp8, proj_fp8_scale, x0, x1, x2, seg_inputs, ap);
                    ck(cudaGetLastError(), "fp8_qkv_prep_scalar_hip_kernel<full>");
                } else {
                    fp8_qkv_prep_scalar_hip_kernel<RMAX, false><<<grid_x, 256, 0, s>>>(
                        proj_fp8, proj_fp8_scale, x0, x1, x2, seg_inputs, ap);
                    ck(cudaGetLastError(), "fp8_qkv_prep_scalar_hip_kernel<swa>");
                }
                return;
            }
        }
        if (ap.full) {
            fp8_qkv_prep_wmma_hip_kernel<RMAX, true><<<grid_x, 256, 0, s>>>(
                proj_fp8, proj_fp8_scale, x0, x1, x2, seg_inputs, ap);
            ck(cudaGetLastError(), "fp8_qkv_prep_wmma_hip_kernel<full>");
        } else {
            fp8_qkv_prep_wmma_hip_kernel<RMAX, false><<<grid_x, 256, 0, s>>>(
                proj_fp8, proj_fp8_scale, x0, x1, x2, seg_inputs, ap);
            ck(cudaGetLastError(), "fp8_qkv_prep_wmma_hip_kernel<swa>");
        }
    } else {
        const int proj_q = nh * (kHeadDim * 2 + kRel + 1);
        const int proj_kv = kvh * (kHeadDim + kConv);
        const unsigned grid_x = static_cast<unsigned>((proj_q + 15) / 16 + 2 * ((proj_kv + 15) / 16));
        if constexpr (RMAX <= 4) {
            if (!use_wmma) {
                fp8_qkv_raw_scalar_hip_kernel<RMAX><<<grid_x, 128, 0, s>>>(
                    proj_fp8, proj_fp8_scale, x0, x1, x2, seg_inputs, ap);
                ck(cudaGetLastError(), "fp8_qkv_raw_scalar_hip_kernel");
                return;
            }
        }
        fp8_qkv_raw_wmma_hip_kernel<RMAX><<<grid_x, 128, 0, s>>>(
            proj_fp8, proj_fp8_scale, x0, x1, x2, seg_inputs, ap);
        ck(cudaGetLastError(), "fp8_qkv_raw_wmma_hip_kernel");
    }
}

template <int RMAX>
void launch_out_decode(const uint8_t* out_fp8, const float* out_fp8_scale,
                       const float* xo_f32, float* o_out, int out_cols,
                       const Fp8OutDirectPush& push, cudaStream_t s) {
    P2pSlots4 ps{};
    const bool use_wmma = (RMAX >= fp8_wmma_min_t()) || (RMAX > 8);
    if (use_wmma) {
        if (push.enabled) {
            const bool sys_wb = fp8_sys_wb_enabled();
            for (int i = 0; i < 4; ++i) ps.slots[i] = push.peer_slots[i];
            const bool fp16_payload = (RMAX >= 2) && push.use_fp16;
            if (fp16_payload) {
                fp8_out_decode_wmma_hip_kernel<RMAX, true, true><<<144u, 128, 0, s>>>(
                    out_fp8, out_fp8_scale, xo_f32, o_out, out_cols,
                    ps, push.seq_d, push.done_d, push.peer_flag, sys_wb);
                ck(cudaGetLastError(), "fp8_out_decode_wmma_hip_kernel<push,fp16>");
            } else {
                fp8_out_decode_wmma_hip_kernel<RMAX, true, false><<<144u, 128, 0, s>>>(
                    out_fp8, out_fp8_scale, xo_f32, o_out, out_cols,
                    ps, push.seq_d, push.done_d, push.peer_flag, sys_wb);
                ck(cudaGetLastError(), "fp8_out_decode_wmma_hip_kernel<push,fp32>");
            }
        } else {
            fp8_out_decode_wmma_hip_kernel<RMAX, false, false><<<144u, 128, 0, s>>>(
                out_fp8, out_fp8_scale, xo_f32, o_out, out_cols,
                ps, nullptr, nullptr, nullptr, false);
            ck(cudaGetLastError(), "fp8_out_decode_wmma_hip_kernel<local>");
        }
        return;
    }

    if constexpr (RMAX <= 8) {
        if (push.enabled) {
            const bool sys_wb = fp8_sys_wb_enabled();
            for (int i = 0; i < 4; ++i) ps.slots[i] = push.peer_slots[i];
            const bool fp16_payload = (RMAX >= 2) && push.use_fp16;
            if (fp16_payload) {
                fp8_out_decode_scalar_hip_kernel<RMAX, true, true><<<192u, 192, 0, s>>>(
                    out_fp8, out_fp8_scale, xo_f32, o_out, out_cols,
                    ps, push.seq_d, push.done_d, push.peer_flag, sys_wb);
                ck(cudaGetLastError(), "fp8_out_decode_scalar_hip_kernel<push,fp16>");
            } else {
                fp8_out_decode_scalar_hip_kernel<RMAX, true, false><<<192u, 192, 0, s>>>(
                    out_fp8, out_fp8_scale, xo_f32, o_out, out_cols,
                    ps, push.seq_d, push.done_d, push.peer_flag, sys_wb);
                ck(cudaGetLastError(), "fp8_out_decode_scalar_hip_kernel<push,fp32>");
            }
        } else {
            fp8_out_decode_scalar_hip_kernel<RMAX, false, false><<<192u, 192, 0, s>>>(
                out_fp8, out_fp8_scale, xo_f32, o_out, out_cols,
                ps, nullptr, nullptr, nullptr, false);
            ck(cudaGetLastError(), "fp8_out_decode_scalar_hip_kernel<local>");
        }
    }
}

}  // namespace

size_t fp8_qkv_prep_scratch_bytes() {
    return 256u;
}

void fp8_qkv_prep_decode_hip(const uint8_t* proj_fp8, const float* proj_fp8_scale,
                             const float* x0, const float* x1, const float* x2, bool seg_inputs,
                             const AttnPrep& ap, int rows, bool fuse_prep, void* prep_scr, void* stream) {
    (void) prep_scr;
    if (rows <= 0) return;
    if (rows > kDecodeRows || (ap.kv_heads != 4 && ap.kv_heads != 8)) {
        basalt::log::error("basalt", "fp8_qkv_prep_decode_hip: invalid args (rows=%d kvh=%d fuse=%d)",
                           rows, ap.kv_heads, (int) fuse_prep);
        std::exit(1);
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    switch (rows) {
        case 1: launch_qkv_prep<1>(proj_fp8, proj_fp8_scale, x0, x1, x2, seg_inputs, ap, fuse_prep, s); break;
        case 2: launch_qkv_prep<2>(proj_fp8, proj_fp8_scale, x0, x1, x2, seg_inputs, ap, fuse_prep, s); break;
        case 3: launch_qkv_prep<3>(proj_fp8, proj_fp8_scale, x0, x1, x2, seg_inputs, ap, fuse_prep, s); break;
        case 4: launch_qkv_prep<4>(proj_fp8, proj_fp8_scale, x0, x1, x2, seg_inputs, ap, fuse_prep, s); break;
        case 5: launch_qkv_prep<5>(proj_fp8, proj_fp8_scale, x0, x1, x2, seg_inputs, ap, fuse_prep, s); break;
        case 6: launch_qkv_prep<6>(proj_fp8, proj_fp8_scale, x0, x1, x2, seg_inputs, ap, fuse_prep, s); break;
        case 7: launch_qkv_prep<7>(proj_fp8, proj_fp8_scale, x0, x1, x2, seg_inputs, ap, fuse_prep, s); break;
        case 8: launch_qkv_prep<8>(proj_fp8, proj_fp8_scale, x0, x1, x2, seg_inputs, ap, fuse_prep, s); break;
        case 9: launch_qkv_prep<9>(proj_fp8, proj_fp8_scale, x0, x1, x2, seg_inputs, ap, fuse_prep, s); break;
        case 10: launch_qkv_prep<10>(proj_fp8, proj_fp8_scale, x0, x1, x2, seg_inputs, ap, fuse_prep, s); break;
        case 11: launch_qkv_prep<11>(proj_fp8, proj_fp8_scale, x0, x1, x2, seg_inputs, ap, fuse_prep, s); break;
        case 12: launch_qkv_prep<12>(proj_fp8, proj_fp8_scale, x0, x1, x2, seg_inputs, ap, fuse_prep, s); break;
        case 13: launch_qkv_prep<13>(proj_fp8, proj_fp8_scale, x0, x1, x2, seg_inputs, ap, fuse_prep, s); break;
        case 14: launch_qkv_prep<14>(proj_fp8, proj_fp8_scale, x0, x1, x2, seg_inputs, ap, fuse_prep, s); break;
        case 15: launch_qkv_prep<15>(proj_fp8, proj_fp8_scale, x0, x1, x2, seg_inputs, ap, fuse_prep, s); break;
        default: launch_qkv_prep<16>(proj_fp8, proj_fp8_scale, x0, x1, x2, seg_inputs, ap, fuse_prep, s); break;
    }
}

void fp8_out_decode_hip(const uint8_t* out_fp8, const float* out_fp8_scale,
                        const float* xo_f32, float* o_out, int out_cols, int rows,
                        const Fp8OutDirectPush& push, void* stream) {
    if (rows <= 0) return;
    if (rows > kDecodeRows || (out_cols != 1536 && out_cols != 3072)) {
        basalt::log::error("basalt", "fp8_out_decode_hip: invalid args (rows=%d out_cols=%d)", rows, out_cols);
        std::exit(1);
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    switch (rows) {
        case 1: launch_out_decode<1>(out_fp8, out_fp8_scale, xo_f32, o_out, out_cols, push, s); break;
        case 2: launch_out_decode<2>(out_fp8, out_fp8_scale, xo_f32, o_out, out_cols, push, s); break;
        case 3: launch_out_decode<3>(out_fp8, out_fp8_scale, xo_f32, o_out, out_cols, push, s); break;
        case 4: launch_out_decode<4>(out_fp8, out_fp8_scale, xo_f32, o_out, out_cols, push, s); break;
        case 5: launch_out_decode<5>(out_fp8, out_fp8_scale, xo_f32, o_out, out_cols, push, s); break;
        case 6: launch_out_decode<6>(out_fp8, out_fp8_scale, xo_f32, o_out, out_cols, push, s); break;
        case 7: launch_out_decode<7>(out_fp8, out_fp8_scale, xo_f32, o_out, out_cols, push, s); break;
        case 8: launch_out_decode<8>(out_fp8, out_fp8_scale, xo_f32, o_out, out_cols, push, s); break;
        case 9: launch_out_decode<9>(out_fp8, out_fp8_scale, xo_f32, o_out, out_cols, push, s); break;
        case 10: launch_out_decode<10>(out_fp8, out_fp8_scale, xo_f32, o_out, out_cols, push, s); break;
        case 11: launch_out_decode<11>(out_fp8, out_fp8_scale, xo_f32, o_out, out_cols, push, s); break;
        case 12: launch_out_decode<12>(out_fp8, out_fp8_scale, xo_f32, o_out, out_cols, push, s); break;
        case 13: launch_out_decode<13>(out_fp8, out_fp8_scale, xo_f32, o_out, out_cols, push, s); break;
        case 14: launch_out_decode<14>(out_fp8, out_fp8_scale, xo_f32, o_out, out_cols, push, s); break;
        case 15: launch_out_decode<15>(out_fp8, out_fp8_scale, xo_f32, o_out, out_cols, push, s); break;
        default: launch_out_decode<16>(out_fp8, out_fp8_scale, xo_f32, o_out, out_cols, push, s); break;
    }
}

void fp8_moe_coda_decode_hip(const unsigned long long* grp_ptr_fp8, const int32_t* grp_start,
                             const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                             int cap_groups, int cap_entries, const float* x_f32, void* scratch,
                             float* out, float gate_softcap, float up_softcap, void* stream) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    static const bool use_v2 = []() {
        if (const char* e = std::getenv("BASALT_FP8_MOE_V2")) {
            return !(e[0] == '0' && e[1] == '\0');
        }
        return true;
    }();
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    float* h_f32 = static_cast<float*>(scratch);

    const float inv_gc = (gate_softcap > 0.0f) ? (1.0f / gate_softcap) : 0.0f;
    const float inv_uc = (up_softcap > 0.0f) ? (1.0f / up_softcap) : 0.0f;

    if (use_v2) {
        const dim3 grid(72u, static_cast<unsigned>(cap_groups), 1u);
        fp8_moe_gu_swiglu_v2_hip_kernel<<<grid, 256, 0, s>>>(
            grp_ptr_fp8, grp_start, n_groups, ent_tok, x_f32, h_f32, gate_softcap, up_softcap, inv_gc, inv_uc);
        ck(cudaGetLastError(), "fp8_moe_gu_swiglu_v2_hip_kernel");

        fp8_moe_dn_v2_hip_kernel<<<grid, 256, 0, s>>>(
            grp_ptr_fp8, grp_start, n_groups, ent_dst, h_f32, out);
        ck(cudaGetLastError(), "fp8_moe_dn_v2_hip_kernel");
    } else {
        const dim3 g_gu(144u, static_cast<unsigned>(cap_groups), 1u);
        fp8_moe_gu_swiglu_decode_hip_kernel<<<g_gu, 128, 0, s>>>(
            grp_ptr_fp8, grp_start, n_groups, ent_tok, x_f32, h_f32, gate_softcap, up_softcap, inv_gc, inv_uc);
        ck(cudaGetLastError(), "fp8_moe_gu_swiglu_decode_hip_kernel");

        const dim3 g_dn(144u, static_cast<unsigned>(cap_groups), 1u);
        fp8_moe_dn_decode_hip_kernel<<<g_dn, 128, 0, s>>>(
            grp_ptr_fp8, grp_start, n_groups, ent_dst, h_f32, out);
        ck(cudaGetLastError(), "fp8_moe_dn_decode_hip_kernel");
    }
}

}  // namespace basalt::models::inkling2

#endif  // defined(BASALT_HIP)
