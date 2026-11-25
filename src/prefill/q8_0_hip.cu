// src/prefill/q8_0_hip.cu - Native RDNA4 (gfx1201) Magic-FP16 WMMA Q8_0 dense GEMM and fused MoE path.
// Uses aligned 4-byte loads via __builtin_amdgcn_alignbyte on paired Q8_0 blocks (68 B), exact branchless
// s8 -> FP16 magic conversion (v_perm_b32 + v_pk_add_f16 + v_pk_mul_f16), XOR-swizzled LDS, and 16x16x16 FP16 WMMA.
#include "basalt/prefill/q8_0_hip.hpp"

#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace basalt::prefill::q8hip {
namespace {

using fp16x2_t = _Float16 __attribute__((ext_vector_type(2)));
using fp16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using f32x8_t = float __attribute__((ext_vector_type(8)));
using i32x2_t = int __attribute__((ext_vector_type(2)));
using i32x8_t = int __attribute__((ext_vector_type(8)));

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill q8 hip: %s: %s", what, cudaGetErrorString(e));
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

__device__ __forceinline__ uint16_t f32_to_fp16_clamped(float a) {
    a = fminf(fmaxf(a, -65504.0f), 65504.0f);
    return __builtin_bit_cast(uint16_t, static_cast<_Float16>(a));
}

__device__ __forceinline__ uint32_t f32x2_to_fp16x2_clamped(float a, float b) {
    a = fminf(fmaxf(a, -65504.0f), 65504.0f);
    b = fminf(fmaxf(b, -65504.0f), 65504.0f);
    const fp16x2_t h = {static_cast<_Float16>(a), static_cast<_Float16>(b)};
    return __builtin_bit_cast(uint32_t, h);
}

__device__ __forceinline__ float fast_tanhf(float x) {
    const float ax = fabsf(x);
    const float x2 = x * x;
    const float t_small = x * fmaf(-x2, fmaf(-x2, 2.0f / 15.0f, 1.0f / 3.0f), 1.0f);
    const float xc = fminf(ax, 9.0f);
    const float e = __expf(-2.0f * xc);
    const float t_large = copysignf((1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e), x);
    return (ax < 0.125f) ? t_small : t_large;
}

// XOR swizzle for 64-element row of 16-bit values (8-element = 16-byte chunks).
__device__ __forceinline__ int swz8(int row, int k_chunk8) {
    return (k_chunk8 ^ (row & 7)) << 3;
}

struct RawQ8Fast {
    uint32_t d_bits;
    uint4 q0, q1;
};

// Loads block `b32` (0 or 1) from a 68-byte pair of Q8_0 blocks using 4-byte-aligned loads + v_alignbyte_b32.
__device__ __forceinline__ RawQ8Fast load_q8_half_pair(const uint8_t* p68, int b32) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(p68);
    RawQ8Fast r;
    if (b32 == 0) {
        const uint32_t a0 = p[0], a1 = p[1], a2 = p[2], a3 = p[3], a4 = p[4];
        const uint32_t a5 = p[5], a6 = p[6], a7 = p[7], a8 = p[8];
        r.d_bits = a0 & 0xFFFFu;
        r.q0.x = __builtin_amdgcn_alignbyte(a1, a0, 2);
        r.q0.y = __builtin_amdgcn_alignbyte(a2, a1, 2);
        r.q0.z = __builtin_amdgcn_alignbyte(a3, a2, 2);
        r.q0.w = __builtin_amdgcn_alignbyte(a4, a3, 2);
        r.q1.x = __builtin_amdgcn_alignbyte(a5, a4, 2);
        r.q1.y = __builtin_amdgcn_alignbyte(a6, a5, 2);
        r.q1.z = __builtin_amdgcn_alignbyte(a7, a6, 2);
        r.q1.w = __builtin_amdgcn_alignbyte(a8, a7, 2);
    } else {
        r.d_bits = p[8] >> 16;
        r.q0 = make_uint4(p[9], p[10], p[11], p[12]);
        r.q1 = make_uint4(p[13], p[14], p[15], p[16]);
    }
    return r;
}

// Exact branchless s8x8 -> scaled fp16x8 via (s8 ^ 0x80) | 0x6400 + (-1152.0_h2) * d_h2.
__device__ __forceinline__ void decode_s8x8_to_fp16(uint32_t q0, uint32_t q1, fp16x2_t d2, uint4& out) {
    const fp16x2_t bias = {static_cast<_Float16>(-1152.0f), static_cast<_Float16>(-1152.0f)};
    auto dec4 = [&](uint32_t q, uint32_t& o01, uint32_t& o23) {
        const uint32_t ux = q ^ 0x80808080u;
        const uint32_t p01 = __builtin_amdgcn_perm(0x00006464u, ux, 0x04010400u);
        const uint32_t p23 = __builtin_amdgcn_perm(0x00006464u, ux, 0x04030402u);
        o01 = __builtin_bit_cast(uint32_t, (__builtin_bit_cast(fp16x2_t, p01) + bias) * d2);
        o23 = __builtin_bit_cast(uint32_t, (__builtin_bit_cast(fp16x2_t, p23) + bias) * d2);
    };
    dec4(q0, out.x, out.y);
    dec4(q1, out.z, out.w);
}

__global__ void __launch_bounds__(256) q8_f32_to_fp16_kernel(
        const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n_floats) {
    const int64_t idx4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t base = idx4 * 4;
    if (base + 4 <= n_floats) {
        const float4 v = *reinterpret_cast<const float4*>(src + base);
        *reinterpret_cast<uint2*>(dst + base) =
            make_uint2(f32x2_to_fp16x2_clamped(v.x, v.y), f32x2_to_fp16x2_clamped(v.z, v.w));
    } else if (base < n_floats) {
        for (int q = 0; q < 4 && base + q < n_floats; ++q) {
            dst[base + q] = f32_to_fp16_clamped(src[base + q]);
        }
    }
}

// Mode: 0 = Single GEMM, 1 = SplitQKV (1 shared x), 2 = SegQKV (3 independent x segments in 1 launch).
template <int Mode>
__global__ void __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)))
q8_0_gemm_fp16_128x128_kernel(
        const uint16_t* __restrict__ x0, const uint16_t* __restrict__ x1, const uint16_t* __restrict__ x2,
        const uint8_t* __restrict__ w_q8,
        float* __restrict__ y, float* __restrict__ yk, float* __restrict__ yv,
        int M, int nq, int nk, int nv, int K) {
    constexpr int BM = 128, BN = 128, BK = 64;
    __shared__ __align__(16) uint16_t sA[BM][BK], sW[BN][BK];

    int n0, seg_N, w_row0;
    const uint16_t* cur_x;
    float* cur_y;
    if constexpr (Mode == 2) {
        const int g0 = (nq + BN - 1) / BN;
        const int g1 = (nk + BN - 1) / BN;
        const int bx = (int) blockIdx.x;
        if (bx < g0) {
            n0 = bx * BN; seg_N = nq; w_row0 = 0; cur_x = x0; cur_y = y;
        } else if (bx < g0 + g1) {
            n0 = (bx - g0) * BN; seg_N = nk; w_row0 = nq; cur_x = x1; cur_y = yk;
        } else {
            n0 = (bx - g0 - g1) * BN; seg_N = nv; w_row0 = nq + nk; cur_x = x2; cur_y = yv;
        }
    } else if constexpr (Mode == 1) {
        n0 = (int) blockIdx.x * BN;
        seg_N = nq + nk + nv;
        w_row0 = 0;
        cur_x = x0;
        cur_y = nullptr;
    } else {
        n0 = (int) blockIdx.x * BN;
        seg_N = nq;
        w_row0 = 0;
        cur_x = x0;
        cur_y = y;
    }

    const int m0 = (int) blockIdx.y * BM;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int wm = warp >> 2, wn = warp & 3;
    f32x8_t c00 = {}, c01 = {}, c10 = {}, c11 = {};
    f32x8_t c20 = {}, c21 = {}, c30 = {}, c31 = {};

    const int rr = tid >> 1, b32 = tid & 1;
    const int c0 = b32 * 4, c1 = c0 + 1, c2 = c0 + 2, c3 = c0 + 3;
    const int sc0 = swz8(rr, c0), sc1 = swz8(rr, c1), sc2 = swz8(rr, c2), sc3 = swz8(rr, c3);
    const int nb = K >> 5, n_k64 = K >> 6;
    const size_t w_row_bytes = (size_t) nb * 34;
    const bool m_ok = (m0 + rr) < M, n_ok = (n0 + rr) < seg_N;
    const uint16_t* x_ptr = cur_x + (size_t) (m0 + rr) * K;
    const uint8_t* w_ptr = w_q8 + (size_t) (w_row0 + n0 + rr) * w_row_bytes;
    const int rA0 = wm * 64 + l16, rA1 = rA0 + 16, rA2 = rA0 + 32, rA3 = rA0 + 48;
    const int rW0 = wn * 32 + l16, rW1 = rW0 + 16;

    RawQ8Fast rw = n_ok ? load_q8_half_pair(w_ptr, b32) : RawQ8Fast{0u, make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};

    auto run_wmma = [&]() {
        if (m0 + wm * 64 >= M) return;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kc = ks * 2 + hi_l;
            const fp16x8_t b0 = __builtin_bit_cast(fp16x8_t, *reinterpret_cast<const uint4*>(&sW[rW0][swz8(rW0, kc)]));
            const fp16x8_t b1 = __builtin_bit_cast(fp16x8_t, *reinterpret_cast<const uint4*>(&sW[rW1][swz8(rW1, kc)]));
            const fp16x8_t a0 = __builtin_bit_cast(fp16x8_t, *reinterpret_cast<const uint4*>(&sA[rA0][swz8(rA0, kc)]));
            c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b1, c01);
            const fp16x8_t a1 = __builtin_bit_cast(fp16x8_t, *reinterpret_cast<const uint4*>(&sA[rA1][swz8(rA1, kc)]));
            c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, c10);
            c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, c11);
            const fp16x8_t a2 = __builtin_bit_cast(fp16x8_t, *reinterpret_cast<const uint4*>(&sA[rA2][swz8(rA2, kc)]));
            c20 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a2, b0, c20);
            c21 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a2, b1, c21);
            const fp16x8_t a3 = __builtin_bit_cast(fp16x8_t, *reinterpret_cast<const uint4*>(&sA[rA3][swz8(rA3, kc)]));
            c30 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a3, b0, c30);
            c31 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a3, b1, c31);
        }
    };

    auto stage_tile = [&](int k0) {
        if (m_ok) {
            *reinterpret_cast<uint4*>(&sA[rr][sc0]) = *reinterpret_cast<const uint4*>(x_ptr + k0 + c0 * 8);
            *reinterpret_cast<uint4*>(&sA[rr][sc1]) = *reinterpret_cast<const uint4*>(x_ptr + k0 + c1 * 8);
            *reinterpret_cast<uint4*>(&sA[rr][sc2]) = *reinterpret_cast<const uint4*>(x_ptr + k0 + c2 * 8);
            *reinterpret_cast<uint4*>(&sA[rr][sc3]) = *reinterpret_cast<const uint4*>(x_ptr + k0 + c3 * 8);
        } else {
            *reinterpret_cast<uint4*>(&sA[rr][sc0]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sA[rr][sc1]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sA[rr][sc2]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sA[rr][sc3]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (n_ok) {
            const fp16x2_t d2 = __builtin_bit_cast(fp16x2_t, rw.d_bits | (rw.d_bits << 16));
            uint4 o0, o1, o2, o3;
            decode_s8x8_to_fp16(rw.q0.x, rw.q0.y, d2, o0);
            decode_s8x8_to_fp16(rw.q0.z, rw.q0.w, d2, o1);
            decode_s8x8_to_fp16(rw.q1.x, rw.q1.y, d2, o2);
            decode_s8x8_to_fp16(rw.q1.z, rw.q1.w, d2, o3);
            *reinterpret_cast<uint4*>(&sW[rr][sc0]) = o0;
            *reinterpret_cast<uint4*>(&sW[rr][sc1]) = o1;
            *reinterpret_cast<uint4*>(&sW[rr][sc2]) = o2;
            *reinterpret_cast<uint4*>(&sW[rr][sc3]) = o3;
        } else {
            *reinterpret_cast<uint4*>(&sW[rr][sc0]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sW[rr][sc1]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sW[rr][sc2]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sW[rr][sc3]) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    for (int k64 = 0; k64 < n_k64 - 1; ++k64) {
        stage_tile(k64 << 6);
        __syncthreads();
        if (n_ok) rw = load_q8_half_pair(w_ptr + (size_t) (k64 + 1) * 68, b32);
        run_wmma();
        __syncthreads();
    }
    stage_tile((n_k64 - 1) << 6);
    __syncthreads();
    run_wmma();

    const int gn0 = n0 + wn * 32 + l16, gn1 = gn0 + 16;
    auto write_col = [&](int gm, int gn, float val) {
        if constexpr (Mode != 1) {
            cur_y[(size_t) gm * seg_N + gn] = val;
        } else {
            if (gn < nq) y[(size_t) gm * nq + gn] = val;
            else if (gn < nq + nk) yk[(size_t) gm * nk + (gn - nq)] = val;
            else yv[(size_t) gm * nv + (gn - nq - nk)] = val;
        }
    };
    auto store = [&](int m_off, f32x8_t t0, f32x8_t t1) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int gm = m0 + m_off + hi_l * 8 + q;
            if (gm < M) {
                if (gn0 < seg_N) write_col(gm, gn0, t0[q]);
                if (gn1 < seg_N) write_col(gm, gn1, t1[q]);
            }
        }
    };
    store(wm * 64 + 0, c00, c01);
    store(wm * 64 + 16, c10, c11);
    store(wm * 64 + 32, c20, c21);
    store(wm * 64 + 48, c30, c31);
}

__global__ void __launch_bounds__(256, 2) q8_0_gemm_fp16_64x64_kernel(
        const uint16_t* __restrict__ x_fp16, const uint8_t* __restrict__ w_q8, float* __restrict__ y,
        int M, int N, int K) {
    constexpr int BM = 64, BN = 64, BK = 64;
    __shared__ __align__(16) uint16_t sA[BM][BK], sW[BN][BK];

    const int m0 = (int) blockIdx.y * BM, n0 = (int) blockIdx.x * BN;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int wm = warp >> 1, wn = warp & 1;   // 4 warps on M (16 rows), 2 warps on N (32 cols)
    f32x8_t c0 = {}, c1 = {};

    const int ra = tid >> 2, c4 = tid & 3;
    const int ca0 = c4 * 2, ca1 = ca0 + 1;
    const int sca0 = swz8(ra, ca0), sca1 = swz8(ra, ca1);
    const bool m_ok = (m0 + ra) < M;
    const uint16_t* x_ptr = x_fp16 + (size_t) (m0 + ra) * K;

    const int rw_w = tid >> 1, b32 = tid & 1;
    const int cw0 = b32 * 4, cw1 = cw0 + 1, cw2 = cw0 + 2, cw3 = cw0 + 3;
    const int nb = K >> 5, n_k64 = K >> 6;
    const size_t w_row_bytes = (size_t) nb * 34;
    const bool w_tid = tid < 128;
    const bool n_ok = w_tid && (n0 + rw_w) < N;
    const uint8_t* w_ptr = w_q8 + (size_t) (n0 + (w_tid ? rw_w : 0)) * w_row_bytes;
    const int rA = wm * 16 + l16, rW0 = wn * 32 + l16, rW1 = rW0 + 16;

    RawQ8Fast rw = n_ok ? load_q8_half_pair(w_ptr, b32) : RawQ8Fast{0u, make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};

    auto stage_tile = [&](int k0) {
        if (m_ok) {
            *reinterpret_cast<uint4*>(&sA[ra][sca0]) = *reinterpret_cast<const uint4*>(x_ptr + k0 + ca0 * 8);
            *reinterpret_cast<uint4*>(&sA[ra][sca1]) = *reinterpret_cast<const uint4*>(x_ptr + k0 + ca1 * 8);
        } else {
            *reinterpret_cast<uint4*>(&sA[ra][sca0]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sA[ra][sca1]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (w_tid) {
            const int scw0 = swz8(rw_w, cw0), scw1 = swz8(rw_w, cw1), scw2 = swz8(rw_w, cw2), scw3 = swz8(rw_w, cw3);
            if (n_ok) {
                const fp16x2_t d2 = __builtin_bit_cast(fp16x2_t, rw.d_bits | (rw.d_bits << 16));
                uint4 o0, o1, o2, o3;
                decode_s8x8_to_fp16(rw.q0.x, rw.q0.y, d2, o0);
                decode_s8x8_to_fp16(rw.q0.z, rw.q0.w, d2, o1);
                decode_s8x8_to_fp16(rw.q1.x, rw.q1.y, d2, o2);
                decode_s8x8_to_fp16(rw.q1.z, rw.q1.w, d2, o3);
                *reinterpret_cast<uint4*>(&sW[rw_w][scw0]) = o0;
                *reinterpret_cast<uint4*>(&sW[rw_w][scw1]) = o1;
                *reinterpret_cast<uint4*>(&sW[rw_w][scw2]) = o2;
                *reinterpret_cast<uint4*>(&sW[rw_w][scw3]) = o3;
            } else {
                *reinterpret_cast<uint4*>(&sW[rw_w][scw0]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sW[rw_w][scw1]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sW[rw_w][scw2]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sW[rw_w][scw3]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto run_wmma = [&]() {
        if (m0 + wm * 16 >= M) return;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kc = ks * 2 + hi_l;
            const fp16x8_t a = __builtin_bit_cast(fp16x8_t, *reinterpret_cast<const uint4*>(&sA[rA][swz8(rA, kc)]));
            const fp16x8_t b0 = __builtin_bit_cast(fp16x8_t, *reinterpret_cast<const uint4*>(&sW[rW0][swz8(rW0, kc)]));
            const fp16x8_t b1 = __builtin_bit_cast(fp16x8_t, *reinterpret_cast<const uint4*>(&sW[rW1][swz8(rW1, kc)]));
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b0, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b1, c1);
        }
    };

    for (int k64 = 0; k64 < n_k64 - 1; ++k64) {
        stage_tile(k64 << 6);
        __syncthreads();
        if (n_ok) rw = load_q8_half_pair(w_ptr + (size_t) (k64 + 1) * 68, b32);
        run_wmma();
        __syncthreads();
    }
    stage_tile((n_k64 - 1) << 6);
    __syncthreads();
    run_wmma();

    const int gn0 = n0 + wn * 32 + l16, gn1 = gn0 + 16;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int gm = m0 + wm * 16 + hi_l * 8 + q;
        if (gm < M) {
            if (gn0 < N) y[(size_t) gm * N + gn0] = c0[q];
            if (gn1 < N) y[(size_t) gm * N + gn1] = c1[q];
        }
    }
}

__global__ void __launch_bounds__(1024) hip_q8_plan_blocks128_kernel(
        const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ blk_off) {
    __shared__ int32_t wsum[32];
    const int j = (int) threadIdx.x;
    const int warp = j >> 5, lane = j & 31;
    const int cnt = j < n ? (bounds[j + 1] - bounds[j]) : 0;
    const int32_t val = (cnt + 127) >> 7;
    int32_t inc = val;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int32_t t = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += t;
    }
    if (lane == 31) wsum[warp] = inc;
    lds_barrier();
    int32_t prefix = (lane < warp) ? wsum[lane] : 0;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) prefix += __shfl_xor_sync(0xffffffffu, prefix, o);
    if (j < n) blk_off[j + 1] = prefix + inc;
    if (j == 0) blk_off[0] = 0;
}

__global__ void __launch_bounds__(1024) hip_q8_plan_blocks64_kernel(
        const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ blk_off) {
    __shared__ int32_t wsum[32];
    const int j = (int) threadIdx.x;
    const int warp = j >> 5, lane = j & 31;
    const int cnt = j < n ? (bounds[j + 1] - bounds[j]) : 0;
    const int32_t val = (cnt + 63) >> 6;
    int32_t inc = val;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int32_t t = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += t;
    }
    if (lane == 31) wsum[warp] = inc;
    lds_barrier();
    int32_t prefix = (lane < warp) ? wsum[lane] : 0;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) prefix += __shfl_xor_sync(0xffffffffu, prefix, o);
    if (j < n) blk_off[j + 1] = prefix + inc;
    if (j == 0) blk_off[0] = 0;
}

__global__ void __launch_bounds__(256, 2) q8_0_moe_gu_swiglu_fp16_kernel(
        const uint8_t* __restrict__ base, size_t stride, size_t up_off,
        int n_expert, int E, int F,
        const int32_t* __restrict__ bounds, const int32_t* __restrict__ blk_off,
        const int32_t* __restrict__ tok, const uint16_t* __restrict__ x_fp16,
        uint16_t* __restrict__ h_fp16, float gate_softcap, float up_softcap) {
    constexpr int BM = 128, BN = 64, BK = 64;
    __shared__ __align__(16) uint16_t sA[BM][BK], sG[BN][BK], sU[BN][BK];

    const int by = (int) blockIdx.y;
    if (by >= blk_off[n_expert]) return;

    int lo = 0, hi = n_expert;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (blk_off[mid] <= by) lo = mid; else hi = mid;
    }
    const int e = lo;
    const int row_base = bounds[e] + (by - blk_off[e]) * BM;
    const int valid_rows = min(BM, bounds[e + 1] - row_base);
    if (valid_rows <= 0) return;

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int wm = warp >> 1, wn = warp & 1;
    const int n0 = (int) blockIdx.x * BN;
    const uint8_t* blob = base + (size_t) e * stride;
    const int nb = E >> 5, n_k64 = E >> 6;
    const size_t gu_row = (size_t) nb * 34;

    f32x8_t g00 = {}, g01 = {}, g10 = {}, g11 = {};
    f32x8_t u00 = {}, u01 = {}, u10 = {}, u11 = {};

    const int ra = tid >> 1, b32a = tid & 1;
    const int ca0 = b32a * 4, ca1 = ca0 + 1, ca2 = ca0 + 2, ca3 = ca0 + 3;
    const int sca0 = swz8(ra, ca0), sca1 = swz8(ra, ca1), sca2 = swz8(ra, ca2), sca3 = swz8(ra, ca3);
    const bool ra_ok = ra < valid_rows;
    const int tok_r = ra_ok ? (tok ? tok[row_base + ra] : (row_base + ra)) : 0;
    const uint16_t* x_ptr = x_fp16 + (size_t) tok_r * E;

    const int is_u = tid >> 7, rw = (tid & 127) >> 1, b32w = tid & 1;
    const int cw0 = b32w * 4, cw1 = cw0 + 1, cw2 = cw0 + 2, cw3 = cw0 + 3;
    const int scw0 = swz8(rw, cw0), scw1 = swz8(rw, cw1), scw2 = swz8(rw, cw2), scw3 = swz8(rw, cw3);
    const bool nw_ok = (n0 + rw) < F;
    const uint8_t* w_ptr = blob + (is_u ? up_off : 0) + (size_t) (n0 + rw) * gu_row;

    const int rA0 = wm * 32 + l16, rA1 = rA0 + 16;
    const int rW0 = wn * 32 + l16, rW1 = rW0 + 16;

    RawQ8Fast raw_w = nw_ok ? load_q8_half_pair(w_ptr, b32w) : RawQ8Fast{0u, make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};

    auto stage_tile = [&](int k0) {
        if (ra_ok) {
            *reinterpret_cast<uint4*>(&sA[ra][sca0]) = *reinterpret_cast<const uint4*>(x_ptr + k0 + ca0 * 8);
            *reinterpret_cast<uint4*>(&sA[ra][sca1]) = *reinterpret_cast<const uint4*>(x_ptr + k0 + ca1 * 8);
            *reinterpret_cast<uint4*>(&sA[ra][sca2]) = *reinterpret_cast<const uint4*>(x_ptr + k0 + ca2 * 8);
            *reinterpret_cast<uint4*>(&sA[ra][sca3]) = *reinterpret_cast<const uint4*>(x_ptr + k0 + ca3 * 8);
        } else {
            *reinterpret_cast<uint4*>(&sA[ra][sca0]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sA[ra][sca1]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sA[ra][sca2]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sA[ra][sca3]) = make_uint4(0u, 0u, 0u, 0u);
        }
        uint4 o0 = make_uint4(0u, 0u, 0u, 0u), o1 = make_uint4(0u, 0u, 0u, 0u),
              o2 = make_uint4(0u, 0u, 0u, 0u), o3 = make_uint4(0u, 0u, 0u, 0u);
        if (nw_ok) {
            const fp16x2_t d2 = __builtin_bit_cast(fp16x2_t, raw_w.d_bits | (raw_w.d_bits << 16));
            decode_s8x8_to_fp16(raw_w.q0.x, raw_w.q0.y, d2, o0);
            decode_s8x8_to_fp16(raw_w.q0.z, raw_w.q0.w, d2, o1);
            decode_s8x8_to_fp16(raw_w.q1.x, raw_w.q1.y, d2, o2);
            decode_s8x8_to_fp16(raw_w.q1.z, raw_w.q1.w, d2, o3);
        }
        if (is_u == 0) {
            *reinterpret_cast<uint4*>(&sG[rw][scw0]) = o0;
            *reinterpret_cast<uint4*>(&sG[rw][scw1]) = o1;
            *reinterpret_cast<uint4*>(&sG[rw][scw2]) = o2;
            *reinterpret_cast<uint4*>(&sG[rw][scw3]) = o3;
        } else {
            *reinterpret_cast<uint4*>(&sU[rw][scw0]) = o0;
            *reinterpret_cast<uint4*>(&sU[rw][scw1]) = o1;
            *reinterpret_cast<uint4*>(&sU[rw][scw2]) = o2;
            *reinterpret_cast<uint4*>(&sU[rw][scw3]) = o3;
        }
    };

    auto run_wmma = [&]() {
        if (wm * 32 < valid_rows) {
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kc = ks * 2 + hi_l;
                const fp16x8_t a0 = __builtin_bit_cast(fp16x8_t, *reinterpret_cast<const uint4*>(&sA[rA0][swz8(rA0, kc)]));
                const fp16x8_t a1 = __builtin_bit_cast(fp16x8_t, *reinterpret_cast<const uint4*>(&sA[rA1][swz8(rA1, kc)]));
                const fp16x8_t bg0 = __builtin_bit_cast(fp16x8_t, *reinterpret_cast<const uint4*>(&sG[rW0][swz8(rW0, kc)]));
                const fp16x8_t bu0 = __builtin_bit_cast(fp16x8_t, *reinterpret_cast<const uint4*>(&sU[rW0][swz8(rW0, kc)]));
                g00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bg0, g00);
                u00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bu0, u00);
                g10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bg0, g10);
                u10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bu0, u10);
                const fp16x8_t bg1 = __builtin_bit_cast(fp16x8_t, *reinterpret_cast<const uint4*>(&sG[rW1][swz8(rW1, kc)]));
                const fp16x8_t bu1 = __builtin_bit_cast(fp16x8_t, *reinterpret_cast<const uint4*>(&sU[rW1][swz8(rW1, kc)]));
                g01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bg1, g01);
                u01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bu1, u01);
                g11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bg1, g11);
                u11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bu1, u11);
            }
        }
    };

    for (int k64 = 0; k64 < n_k64 - 1; ++k64) {
        stage_tile(k64 << 6);
        __syncthreads();
        if (nw_ok) raw_w = load_q8_half_pair(w_ptr + (size_t) (k64 + 1) * 68, b32w);
        run_wmma();
        __syncthreads();
    }
    stage_tile((n_k64 - 1) << 6);
    __syncthreads();
    run_wmma();

    const float inv_gc = (gate_softcap > 0.0f) ? (1.0f / gate_softcap) : 0.0f;
    const float inv_uc = (up_softcap > 0.0f) ? (1.0f / up_softcap) : 0.0f;
    const int gn0 = n0 + wn * 32 + l16, gn1 = gn0 + 16;
    auto swiglu_inline = [&](float g, float u) -> uint16_t {
        float hv;
        if (gate_softcap > 0.0f) {
            hv = (gate_softcap * fast_tanhf(g * inv_gc)) * (1.0f / (1.0f + __expf(-g))) *
                 (up_softcap * fast_tanhf(u * inv_uc));
        } else {
            hv = g / (1.0f + __expf(-g)) * u;
        }
        return f32_to_fp16_clamped(hv);
    };
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int rm0 = wm * 32 + hi_l * 8 + q;
        if (rm0 < valid_rows) {
            if (gn0 < F) h_fp16[(size_t) (row_base + rm0) * F + gn0] = swiglu_inline(g00[q], u00[q]);
            if (gn1 < F) h_fp16[(size_t) (row_base + rm0) * F + gn1] = swiglu_inline(g01[q], u01[q]);
        }
        const int rm1 = rm0 + 16;
        if (rm1 < valid_rows) {
            if (gn0 < F) h_fp16[(size_t) (row_base + rm1) * F + gn0] = swiglu_inline(g10[q], u10[q]);
            if (gn1 < F) h_fp16[(size_t) (row_base + rm1) * F + gn1] = swiglu_inline(g11[q], u11[q]);
        }
    }
}

template <bool OutFp16>
__global__ void __launch_bounds__(256, 2) q8_0_moe_down_fp16_kernel(
        const uint8_t* __restrict__ base, size_t stride, size_t down_off,
        int n_expert, int E, int F,
        const int32_t* __restrict__ bounds, const int32_t* __restrict__ blk_off,
        const int32_t* __restrict__ dst_ids, const uint16_t* __restrict__ h_fp16,
        float* __restrict__ out, uint16_t* __restrict__ out_fp16) {
    constexpr int BM = 128, BN = 128, BK = 64;
    __shared__ __align__(16) uint16_t sA[BM][BK], sW[BN][BK];

    const int by = (int) blockIdx.y;
    if (by >= blk_off[n_expert]) return;

    int lo = 0, hi = n_expert;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (blk_off[mid] <= by) lo = mid; else hi = mid;
    }
    const int e = lo;
    const int row_base = bounds[e] + (by - blk_off[e]) * BM;
    const int valid_rows = min(BM, bounds[e + 1] - row_base);
    if (valid_rows <= 0) return;

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int wm = warp >> 2, wn = warp & 3;
    const int n0 = (int) blockIdx.x * BN;
    const uint8_t* w_down_base = base + (size_t) e * stride + down_off;
    const int nb = F >> 5, n_k64 = F >> 6;
    const size_t d_row = (size_t) nb * 34;

    f32x8_t c00 = {}, c01 = {}, c10 = {}, c11 = {};
    f32x8_t c20 = {}, c21 = {}, c30 = {}, c31 = {};

    const int rr = tid >> 1, b32 = tid & 1;
    const int c0 = b32 * 4, c1 = c0 + 1, c2 = c0 + 2, c3 = c0 + 3;
    const int sc0 = swz8(rr, c0), sc1 = swz8(rr, c1), sc2 = swz8(rr, c2), sc3 = swz8(rr, c3);
    const bool r_ok = rr < valid_rows, n_ok = (n0 + rr) < E;
    const uint16_t* h_ptr = h_fp16 + (size_t) (row_base + rr) * F;
    const uint8_t* w_ptr = w_down_base + (size_t) (n0 + rr) * d_row;
    const int rA0 = wm * 64 + l16, rA1 = rA0 + 16, rA2 = rA0 + 32, rA3 = rA0 + 48;
    const int rW0 = wn * 32 + l16, rW1 = rW0 + 16;

    RawQ8Fast rw = n_ok ? load_q8_half_pair(w_ptr, b32) : RawQ8Fast{0u, make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};

    auto stage_tile = [&](int k0) {
        if (r_ok) {
            *reinterpret_cast<uint4*>(&sA[rr][sc0]) = *reinterpret_cast<const uint4*>(h_ptr + k0 + c0 * 8);
            *reinterpret_cast<uint4*>(&sA[rr][sc1]) = *reinterpret_cast<const uint4*>(h_ptr + k0 + c1 * 8);
            *reinterpret_cast<uint4*>(&sA[rr][sc2]) = *reinterpret_cast<const uint4*>(h_ptr + k0 + c2 * 8);
            *reinterpret_cast<uint4*>(&sA[rr][sc3]) = *reinterpret_cast<const uint4*>(h_ptr + k0 + c3 * 8);
        } else {
            *reinterpret_cast<uint4*>(&sA[rr][sc0]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sA[rr][sc1]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sA[rr][sc2]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sA[rr][sc3]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (n_ok) {
            const fp16x2_t d2 = __builtin_bit_cast(fp16x2_t, rw.d_bits | (rw.d_bits << 16));
            uint4 o0, o1, o2, o3;
            decode_s8x8_to_fp16(rw.q0.x, rw.q0.y, d2, o0);
            decode_s8x8_to_fp16(rw.q0.z, rw.q0.w, d2, o1);
            decode_s8x8_to_fp16(rw.q1.x, rw.q1.y, d2, o2);
            decode_s8x8_to_fp16(rw.q1.z, rw.q1.w, d2, o3);
            *reinterpret_cast<uint4*>(&sW[rr][sc0]) = o0;
            *reinterpret_cast<uint4*>(&sW[rr][sc1]) = o1;
            *reinterpret_cast<uint4*>(&sW[rr][sc2]) = o2;
            *reinterpret_cast<uint4*>(&sW[rr][sc3]) = o3;
        } else {
            *reinterpret_cast<uint4*>(&sW[rr][sc0]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sW[rr][sc1]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sW[rr][sc2]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sW[rr][sc3]) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto run_wmma = [&]() {
        if (wm * 64 < valid_rows) {
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kc = ks * 2 + hi_l;
                const fp16x8_t b0 = __builtin_bit_cast(fp16x8_t, *reinterpret_cast<const uint4*>(&sW[rW0][swz8(rW0, kc)]));
                const fp16x8_t b1 = __builtin_bit_cast(fp16x8_t, *reinterpret_cast<const uint4*>(&sW[rW1][swz8(rW1, kc)]));
                const fp16x8_t a0 = __builtin_bit_cast(fp16x8_t, *reinterpret_cast<const uint4*>(&sA[rA0][swz8(rA0, kc)]));
                c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, c00);
                c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b1, c01);
                const fp16x8_t a1 = __builtin_bit_cast(fp16x8_t, *reinterpret_cast<const uint4*>(&sA[rA1][swz8(rA1, kc)]));
                c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, c10);
                c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, c11);
                const fp16x8_t a2 = __builtin_bit_cast(fp16x8_t, *reinterpret_cast<const uint4*>(&sA[rA2][swz8(rA2, kc)]));
                c20 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a2, b0, c20);
                c21 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a2, b1, c21);
                const fp16x8_t a3 = __builtin_bit_cast(fp16x8_t, *reinterpret_cast<const uint4*>(&sA[rA3][swz8(rA3, kc)]));
                c30 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a3, b0, c30);
                c31 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a3, b1, c31);
            }
        }
    };

    for (int k64 = 0; k64 < n_k64 - 1; ++k64) {
        stage_tile(k64 << 6);
        __syncthreads();
        if (n_ok) rw = load_q8_half_pair(w_ptr + (size_t) (k64 + 1) * 68, b32);
        run_wmma();
        __syncthreads();
    }
    stage_tile((n_k64 - 1) << 6);
    __syncthreads();
    run_wmma();

    const int gn0 = n0 + wn * 32 + l16, gn1 = gn0 + 16;
    auto store_tile = [&](int m_off, f32x8_t t0, f32x8_t t1) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int rm = m_off + hi_l * 8 + q;
            if (rm < valid_rows) {
                const int dr = dst_ids ? dst_ids[row_base + rm] : (row_base + rm);
                if constexpr (OutFp16) {
                    if (gn0 < E) out_fp16[(size_t) dr * E + gn0] = f32_to_fp16_clamped(t0[q]);
                    if (gn1 < E) out_fp16[(size_t) dr * E + gn1] = f32_to_fp16_clamped(t1[q]);
                } else {
                    if (gn0 < E) out[(size_t) dr * E + gn0] = t0[q];
                    if (gn1 < E) out[(size_t) dr * E + gn1] = t1[q];
                }
            }
        }
    };
    store_tile(wm * 64 + 0, c00, c01);
    store_tile(wm * 64 + 16, c10, c11);
    store_tile(wm * 64 + 32, c20, c21);
    store_tile(wm * 64 + 48, c30, c31);
}

// ---- Wave 3B: Native gfx1201 INT8 WMMA Q8_0 Dense GEMM & MoE ----

__device__ __forceinline__ int swz8_b8(int row, int k8) {
    return (k8 ^ (row & 7)) << 3;
}

__device__ __forceinline__ i32x2_t load_lds_i8x8_swz(const int8_t* row_ptr, int row, int k16, int hi_l) {
    const uint2 u = *reinterpret_cast<const uint2*>(row_ptr + swz8_b8(row, k16 * 2 + hi_l));
    return i32x2_t{static_cast<int>(u.x), static_cast<int>(u.y)};
}

__device__ __forceinline__ uint32_t pack_q8x4(const float4 v, float inv_d) {
    auto q1 = [&](float x) -> uint32_t {
        const int q = min(127, max(-127, __float2int_rn(x * inv_d)));
        return static_cast<uint32_t>(static_cast<int8_t>(q)) & 0xFFu;
    };
    return q1(v.x) | (q1(v.y) << 8) | (q1(v.z) << 16) | (q1(v.w) << 24);
}

__device__ __forceinline__ void fma_si_dpk(f32x8_t& acc, const i32x8_t& si, const uint4& dpk, float dw) {
    const uint32_t words[4] = {dpk.x, dpk.y, dpk.z, dpk.w};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const fp16x2_t h = __builtin_bit_cast(fp16x2_t, words[p]);
        acc[p * 2 + 0] = fmaf(static_cast<float>(si[p * 2 + 0]), static_cast<float>(h[0]) * dw, acc[p * 2 + 0]);
        acc[p * 2 + 1] = fmaf(static_cast<float>(si[p * 2 + 1]), static_cast<float>(h[1]) * dw, acc[p * 2 + 1]);
    }
}

__global__ void __launch_bounds__(256) f32_to_q8_soa_kernel(
        const float* __restrict__ src, int8_t* __restrict__ dst_q, uint16_t* __restrict__ dst_d, int n_blk) {
    const int blk = (int) blockIdx.x * 32 + ((int) threadIdx.x >> 3);
    if (blk >= n_blk) return;
    const int sub = (int) threadIdx.x & 7;
    const int elem0 = blk * 32 + sub * 4;
    const float4 v = *reinterpret_cast<const float4*>(src + elem0);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    *reinterpret_cast<uint32_t*>(dst_q + elem0) = pack_q8x4(v, inv_d);
    if (sub == 0) dst_d[blk] = f32_to_fp16_clamped(amax / 127.0f);
}

// Mode: 0 = Single GEMM, 1 = SplitQKV (1 shared x), 2 = SegQKV (3 independent x segments in 1 launch).
template <int Mode>
__global__ void __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(12, 16)))
q8_0_gemm_i8_64x128_kernel(
        const int8_t* __restrict__ xq0, const uint16_t* __restrict__ xd0,
        const int8_t* __restrict__ xq1, const uint16_t* __restrict__ xd1,
        const int8_t* __restrict__ xq2, const uint16_t* __restrict__ xd2,
        const uint8_t* __restrict__ w_q8,
        float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
        int M, int nq, int nk, int nv, int K) {
    constexpr int BM = 64, BN = 128, BK = 64;
    __shared__ __align__(16) int8_t sA[BM][BK], sW[BN][BK];
    __shared__ __align__(16) uint16_t sAd[2][BM];
    __shared__ uint16_t sWd[BN][2];

    int n0, seg_N, w_row0;
    const int8_t* cur_xq;
    const uint16_t* cur_xd;
    float* cur_y;
    if constexpr (Mode == 2) {
        const int g0 = (nq + BN - 1) / BN;
        const int g1 = (nk + BN - 1) / BN;
        const int bx = (int) blockIdx.x;
        if (bx < g0) {
            n0 = bx * BN; seg_N = nq; w_row0 = 0; cur_xq = xq0; cur_xd = xd0; cur_y = yq;
        } else if (bx < g0 + g1) {
            n0 = (bx - g0) * BN; seg_N = nk; w_row0 = nq; cur_xq = xq1; cur_xd = xd1; cur_y = yk;
        } else {
            n0 = (bx - g0 - g1) * BN; seg_N = nv; w_row0 = nq + nk; cur_xq = xq2; cur_xd = xd2; cur_y = yv;
        }
    } else if constexpr (Mode == 1) {
        n0 = (int) blockIdx.x * BN;
        seg_N = nq + nk + nv;
        w_row0 = 0;
        cur_xq = xq0;
        cur_xd = xd0;
        cur_y = nullptr;
    } else {
        n0 = (int) blockIdx.x * BN;
        seg_N = nq;
        w_row0 = 0;
        cur_xq = xq0;
        cur_xd = xd0;
        cur_y = yq;
    }

    const int m0 = (int) blockIdx.y * BM;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int wm = warp >> 1, wn = warp & 1;   // 4 warps M (16 rows), 2 warps N (64 cols)
    f32x8_t c[4] = {};

    const int ra = tid >> 2, c4 = tid & 3, rw_w = tid >> 1, b32 = tid & 1;
    const int nb = K >> 5, n_k64 = K >> 6;
    const size_t w_row_bytes = (size_t) nb * 34;
    const bool m_ok = (m0 + ra) < M, n_ok = (n0 + rw_w) < seg_N;
    const int8_t* x_ptr = cur_xq + (size_t) (m0 + (m_ok ? ra : 0)) * K + c4 * 16;
    const uint16_t* xd_ptr = cur_xd + (size_t) (m0 + (m_ok ? ra : 0)) * nb;
    const uint8_t* w_ptr = w_q8 + (size_t) (w_row0 + n0 + (n_ok ? rw_w : 0)) * w_row_bytes;

    RawQ8Fast rw = n_ok ? load_q8_half_pair(w_ptr, b32) : RawQ8Fast{0u, make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};

#pragma unroll 1
    for (int k64 = 0; k64 < n_k64; ++k64) {
        if (m_ok) {
            const uint4 v = *reinterpret_cast<const uint4*>(x_ptr + (k64 << 6));
            *reinterpret_cast<uint2*>(&sA[ra][swz8_b8(ra, c4 * 2 + 0)]) = make_uint2(v.x, v.y);
            *reinterpret_cast<uint2*>(&sA[ra][swz8_b8(ra, c4 * 2 + 1)]) = make_uint2(v.z, v.w);
            if (c4 < 2) sAd[c4][ra] = xd_ptr[(k64 << 1) + c4];
        } else {
            *reinterpret_cast<uint2*>(&sA[ra][swz8_b8(ra, c4 * 2 + 0)]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sA[ra][swz8_b8(ra, c4 * 2 + 1)]) = make_uint2(0u, 0u);
            if (c4 < 2) sAd[c4][ra] = 0u;
        }
        if (n_ok) {
            *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 0)]) = make_uint2(rw.q0.x, rw.q0.y);
            *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 1)]) = make_uint2(rw.q0.z, rw.q0.w);
            *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 2)]) = make_uint2(rw.q1.x, rw.q1.y);
            *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 3)]) = make_uint2(rw.q1.z, rw.q1.w);
            sWd[rw_w][b32] = static_cast<uint16_t>(rw.d_bits);
        } else {
            *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 0)]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 1)]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 2)]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 3)]) = make_uint2(0u, 0u);
            sWd[rw_w][b32] = 0u;
        }
        __syncthreads();
        if (k64 + 1 < n_k64 && n_ok) rw = load_q8_half_pair(w_ptr + (size_t) (k64 + 1) * 68, b32);
        if (m0 + wm * 16 < M) {
            const int rA = wm * 16 + l16, rW0 = wn * 64 + l16;
#pragma unroll 1
            for (int b = 0; b < 2; ++b) {
                const i32x2_t a0 = load_lds_i8x8_swz(sA[rA], rA, b * 2 + 0, hi_l);
                const i32x2_t a1 = load_lds_i8x8_swz(sA[rA], rA, b * 2 + 1, hi_l);
                const uint4 d_pk = *reinterpret_cast<const uint4*>(&sAd[b][wm * 16 + hi_l * 8]);
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int rw_row = rW0 + ni * 16;
                    const i32x2_t b0 = load_lds_i8x8_swz(sW[rw_row], rw_row, b * 2 + 0, hi_l);
                    const i32x2_t b1 = load_lds_i8x8_swz(sW[rw_row], rw_row, b * 2 + 1, hi_l);
                    const float dw = static_cast<float>(__builtin_bit_cast(_Float16, sWd[rw_row][b]));
                    i32x8_t si = {0, 0, 0, 0, 0, 0, 0, 0};
                    si = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, si, false);
                    si = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, si, false);
                    fma_si_dpk(c[ni], si, d_pk, dw);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int gm = m0 + wm * 16 + hi_l * 8 + q;
        if (gm < M) {
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int gn = n0 + wn * 64 + ni * 16 + l16;
                if (gn < seg_N) {
                    const float val = c[ni][q];
                    if constexpr (Mode == 1) {
                        if (gn < nq) yq[(size_t) gm * nq + gn] = val;
                        else if (gn < nq + nk) yk[(size_t) gm * nk + (gn - nq)] = val;
                        else yv[(size_t) gm * nv + (gn - nq - nk)] = val;
                    } else {
                        cur_y[(size_t) gm * seg_N + gn] = val;
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) q8_0_gemm_i8_64x64_kernel(
        const int8_t* __restrict__ x_q, const uint16_t* __restrict__ x_d,
        const uint8_t* __restrict__ w_q8, float* __restrict__ y, int M, int N, int K) {
    constexpr int BM = 64, BN = 64, BK = 64;
    __shared__ __align__(16) int8_t sA[BM][BK], sW[BN][BK];
    __shared__ __align__(16) uint16_t sAd[2][BM];
    __shared__ uint16_t sWd[BN][2];

    const int m0 = (int) blockIdx.y * BM, n0 = (int) blockIdx.x * BN;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int wm = warp >> 1, wn = warp & 1;   // 4 warps M (16 rows), 2 warps N (32 cols)
    f32x8_t c0 = {}, c1 = {};

    const int ra = tid >> 2, c4 = tid & 3;
    const int nb = K >> 5, n_k64 = K >> 6;
    const size_t w_row_bytes = (size_t) nb * 34;
    const bool m_ok = (m0 + ra) < M;
    const int8_t* x_ptr = x_q + (size_t) (m0 + (m_ok ? ra : 0)) * K + c4 * 16;
    const uint16_t* xd_ptr = x_d + (size_t) (m0 + (m_ok ? ra : 0)) * nb;

    const int rw_w = tid >> 1, b32 = tid & 1;
    const bool w_tid = tid < 128;
    const bool n_ok = w_tid && (n0 + rw_w) < N;
    const uint8_t* w_ptr = w_q8 + (size_t) (n0 + (n_ok ? rw_w : 0)) * w_row_bytes;

    RawQ8Fast rw = n_ok ? load_q8_half_pair(w_ptr, b32) : RawQ8Fast{0u, make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};

    auto stage_tile = [&](int k64) {
        if (m_ok) {
            const uint4 v = *reinterpret_cast<const uint4*>(x_ptr + (k64 << 6));
            *reinterpret_cast<uint2*>(&sA[ra][swz8_b8(ra, c4 * 2 + 0)]) = make_uint2(v.x, v.y);
            *reinterpret_cast<uint2*>(&sA[ra][swz8_b8(ra, c4 * 2 + 1)]) = make_uint2(v.z, v.w);
            if (c4 < 2) sAd[c4][ra] = xd_ptr[(k64 << 1) + c4];
        } else {
            *reinterpret_cast<uint2*>(&sA[ra][swz8_b8(ra, c4 * 2 + 0)]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sA[ra][swz8_b8(ra, c4 * 2 + 1)]) = make_uint2(0u, 0u);
            if (c4 < 2) sAd[c4][ra] = 0u;
        }
        if (w_tid) {
            if (n_ok) {
                *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 0)]) = make_uint2(rw.q0.x, rw.q0.y);
                *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 1)]) = make_uint2(rw.q0.z, rw.q0.w);
                *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 2)]) = make_uint2(rw.q1.x, rw.q1.y);
                *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 3)]) = make_uint2(rw.q1.z, rw.q1.w);
                sWd[rw_w][b32] = static_cast<uint16_t>(rw.d_bits);
            } else {
                *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 0)]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 1)]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 2)]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 3)]) = make_uint2(0u, 0u);
                sWd[rw_w][b32] = 0u;
            }
        }
    };

    auto run_wmma = [&]() {
        if (m0 + wm * 16 >= M) return;
        const int rA = wm * 16 + l16, rW0 = wn * 32 + l16, rW1 = rW0 + 16;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const i32x2_t a_lo = load_lds_i8x8_swz(sA[rA], rA, b * 2 + 0, hi_l);
            const i32x2_t a_hi = load_lds_i8x8_swz(sA[rA], rA, b * 2 + 1, hi_l);
            const uint4 d_pk = *reinterpret_cast<const uint4*>(&sAd[b][wm * 16 + hi_l * 8]);
            {
                const i32x2_t b0 = load_lds_i8x8_swz(sW[rW0], rW0, b * 2 + 0, hi_l);
                const i32x2_t b1 = load_lds_i8x8_swz(sW[rW0], rW0, b * 2 + 1, hi_l);
                const float dw = static_cast<float>(__builtin_bit_cast(_Float16, sWd[rW0][b]));
                i32x8_t si = {0, 0, 0, 0, 0, 0, 0, 0};
                si = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_lo, true, b0, si, false);
                si = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_hi, true, b1, si, false);
                fma_si_dpk(c0, si, d_pk, dw);
            }
            {
                const i32x2_t b0 = load_lds_i8x8_swz(sW[rW1], rW1, b * 2 + 0, hi_l);
                const i32x2_t b1 = load_lds_i8x8_swz(sW[rW1], rW1, b * 2 + 1, hi_l);
                const float dw = static_cast<float>(__builtin_bit_cast(_Float16, sWd[rW1][b]));
                i32x8_t si = {0, 0, 0, 0, 0, 0, 0, 0};
                si = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_lo, true, b0, si, false);
                si = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_hi, true, b1, si, false);
                fma_si_dpk(c1, si, d_pk, dw);
            }
        }
    };

#pragma unroll 1
    for (int k64 = 0; k64 < n_k64 - 1; ++k64) {
        stage_tile(k64);
        __syncthreads();
        if (n_ok) rw = load_q8_half_pair(w_ptr + (size_t) (k64 + 1) * 68, b32);
        run_wmma();
        __syncthreads();
    }
    stage_tile(n_k64 - 1);
    __syncthreads();
    run_wmma();

    const int gn0 = n0 + wn * 32 + l16, gn1 = gn0 + 16;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int gm = m0 + wm * 16 + hi_l * 8 + q;
        if (gm < M) {
            if (gn0 < N) y[(size_t) gm * N + gn0] = c0[q];
            if (gn1 < N) y[(size_t) gm * N + gn1] = c1[q];
        }
    }
}

__global__ void __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(12, 16)))
q8_0_moe_gu_swiglu_i8_kernel(
        const uint8_t* __restrict__ base, size_t stride, size_t up_off,
        int n_expert, int E, int F,
        const int32_t* __restrict__ bounds, const int32_t* __restrict__ blk_off,
        const int32_t* __restrict__ tok, const int8_t* __restrict__ x_q8, const uint16_t* __restrict__ x_d,
        int8_t* __restrict__ h_q8, uint16_t* __restrict__ h_d, float gate_softcap, float up_softcap) {
    constexpr int BM = 64, BN = 64, BK = 64;
    __shared__ __align__(16) int8_t sA[BM][BK], sG[BN][BK], sU[BN][BK];
    __shared__ __align__(16) uint16_t sAd[2][BM];
    __shared__ uint16_t sGd[BN][2], sUd[BN][2];

    const int by = (int) blockIdx.y;
    if (by >= blk_off[n_expert]) return;

    int lo = 0, hi = n_expert;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (blk_off[mid] <= by) lo = mid; else hi = mid;
    }
    const int e = lo;
    const int row_base = bounds[e] + (by - blk_off[e]) * BM;
    const int valid_rows = min(BM, bounds[e + 1] - row_base);
    if (valid_rows <= 0) return;

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int wm = warp >> 1, wn = warp & 1;   // 4 warps M (16), 2 warps N (32 cols = 1 Q8 block/warp)
    const int n0 = (int) blockIdx.x * BN;
    const uint8_t* blob = base + (size_t) e * stride;
    const int nb = E >> 5, n_k64 = E >> 6;
    const size_t gu_row = (size_t) nb * 34;

    f32x8_t g[2] = {}, u[2] = {};

    const int ra = tid >> 2, c4 = tid & 3;
    const bool ra_ok = ra < valid_rows;
    const int tk = ra_ok ? (tok ? tok[row_base + ra] : (row_base + ra)) : 0;
    const int8_t* x_ptr = x_q8 + (size_t) tk * E + c4 * 16;
    const uint16_t* xd_ptr = x_d + (size_t) tk * nb;

    const int is_u = tid >> 7, rw = (tid & 127) >> 1, b32w = tid & 1;
    const bool nw_ok = (n0 + rw) < F;
    const uint8_t* w_ptr = blob + (is_u ? up_off : 0) + (size_t) (n0 + (nw_ok ? rw : 0)) * gu_row;

    RawQ8Fast raw_w = nw_ok ? load_q8_half_pair(w_ptr, b32w) : RawQ8Fast{0u, make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};

#pragma unroll 1
    for (int k64 = 0; k64 < n_k64; ++k64) {
        if (ra_ok) {
            const uint4 v = *reinterpret_cast<const uint4*>(x_ptr + (k64 << 6));
            *reinterpret_cast<uint2*>(&sA[ra][swz8_b8(ra, c4 * 2 + 0)]) = make_uint2(v.x, v.y);
            *reinterpret_cast<uint2*>(&sA[ra][swz8_b8(ra, c4 * 2 + 1)]) = make_uint2(v.z, v.w);
            if (c4 < 2) sAd[c4][ra] = xd_ptr[(k64 << 1) + c4];
        } else {
            *reinterpret_cast<uint2*>(&sA[ra][swz8_b8(ra, c4 * 2 + 0)]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sA[ra][swz8_b8(ra, c4 * 2 + 1)]) = make_uint2(0u, 0u);
            if (c4 < 2) sAd[c4][ra] = 0u;
        }
        int8_t (*dstW)[BK] = (is_u == 0) ? sG : sU;
        uint16_t (*dstWd)[2] = (is_u == 0) ? sGd : sUd;
        if (nw_ok) {
            *reinterpret_cast<uint2*>(&dstW[rw][swz8_b8(rw, b32w * 4 + 0)]) = make_uint2(raw_w.q0.x, raw_w.q0.y);
            *reinterpret_cast<uint2*>(&dstW[rw][swz8_b8(rw, b32w * 4 + 1)]) = make_uint2(raw_w.q0.z, raw_w.q0.w);
            *reinterpret_cast<uint2*>(&dstW[rw][swz8_b8(rw, b32w * 4 + 2)]) = make_uint2(raw_w.q1.x, raw_w.q1.y);
            *reinterpret_cast<uint2*>(&dstW[rw][swz8_b8(rw, b32w * 4 + 3)]) = make_uint2(raw_w.q1.z, raw_w.q1.w);
            dstWd[rw][b32w] = static_cast<uint16_t>(raw_w.d_bits);
        } else {
            *reinterpret_cast<uint2*>(&dstW[rw][swz8_b8(rw, b32w * 4 + 0)]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&dstW[rw][swz8_b8(rw, b32w * 4 + 1)]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&dstW[rw][swz8_b8(rw, b32w * 4 + 2)]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&dstW[rw][swz8_b8(rw, b32w * 4 + 3)]) = make_uint2(0u, 0u);
            dstWd[rw][b32w] = 0u;
        }
        __syncthreads();
        if (k64 + 1 < n_k64 && nw_ok) raw_w = load_q8_half_pair(w_ptr + (size_t) (k64 + 1) * 68, b32w);
        if (wm * 16 < valid_rows) {
            const int rA = wm * 16 + l16, rW0 = wn * 32 + l16, rW1 = rW0 + 16;
#pragma unroll 1
            for (int b = 0; b < 2; ++b) {
                const i32x2_t a0 = load_lds_i8x8_swz(sA[rA], rA, b * 2 + 0, hi_l);
                const i32x2_t a1 = load_lds_i8x8_swz(sA[rA], rA, b * 2 + 1, hi_l);
                const uint4 d_pk = *reinterpret_cast<const uint4*>(&sAd[b][wm * 16 + hi_l * 8]);
                auto do_half = [&](const int8_t (*w_mat)[BK], const uint16_t (*wd_mat)[2], f32x8_t (&acc)[2]) {
#pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        const int rw_row = (ni == 0) ? rW0 : rW1;
                        const i32x2_t b0 = load_lds_i8x8_swz(w_mat[rw_row], rw_row, b * 2 + 0, hi_l);
                        const i32x2_t b1 = load_lds_i8x8_swz(w_mat[rw_row], rw_row, b * 2 + 1, hi_l);
                        const float dw = static_cast<float>(__builtin_bit_cast(_Float16, wd_mat[rw_row][b]));
                        i32x8_t si = {0, 0, 0, 0, 0, 0, 0, 0};
                        si = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, si, false);
                        si = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, si, false);
                        fma_si_dpk(acc[ni], si, d_pk, dw);
                    }
                };
                do_half(sG, sGd, g);
                do_half(sU, sUd, u);
            }
        }
        __syncthreads();
    }

    const float inv_gc = (gate_softcap > 0.0f) ? (1.0f / gate_softcap) : 0.0f;
    const float inv_uc = (up_softcap > 0.0f) ? (1.0f / up_softcap) : 0.0f;
    const int col_base = n0 + wn * 32;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int rm = wm * 16 + hi_l * 8 + q;
        if (rm < valid_rows) {
            auto act = [&](float gv, float uv) -> float {
                if (gate_softcap > 0.0f) {
                    return (gate_softcap * fast_tanhf(gv * inv_gc)) * (1.0f / (1.0f + __expf(-gv))) *
                           (up_softcap * fast_tanhf(uv * inv_uc));
                }
                return gv / (1.0f + __expf(-gv)) * uv;
            };
            const float hv0 = act(g[0][q], u[0][q]);
            const float hv1 = act(g[1][q], u[1][q]);
            float amax = fmaxf(fabsf(hv0), fabsf(hv1));
#pragma unroll
            for (int m = 8; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
            const float d = amax / 127.0f;
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int row_idx = row_base + rm;
            if (col_base < F) {
                h_q8[(size_t) row_idx * F + col_base + l16] =
                    static_cast<int8_t>(min(127, max(-127, __float2int_rn(hv0 * inv_d))));
                h_q8[(size_t) row_idx * F + col_base + 16 + l16] =
                    static_cast<int8_t>(min(127, max(-127, __float2int_rn(hv1 * inv_d))));
                if (l16 == 0) h_d[((size_t) row_idx * F + col_base) >> 5] = f32_to_fp16_clamped(d);
            }
        }
    }
}

__global__ void __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(12, 16)))
q8_0_moe_down_i8_kernel(
        const uint8_t* __restrict__ base, size_t stride, size_t down_off,
        int n_expert, int E, int F,
        const int32_t* __restrict__ bounds, const int32_t* __restrict__ blk_off,
        const int32_t* __restrict__ dst_ids, const int8_t* __restrict__ h_q8, const uint16_t* __restrict__ h_d,
        float* __restrict__ out) {
    constexpr int BM = 64, BN = 128, BK = 64;
    __shared__ __align__(16) int8_t sA[BM][BK], sW[BN][BK];
    __shared__ __align__(16) uint16_t sAd[2][BM];
    __shared__ uint16_t sWd[BN][2];

    const int by = (int) blockIdx.y;
    if (by >= blk_off[n_expert]) return;

    int lo = 0, hi = n_expert;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (blk_off[mid] <= by) lo = mid; else hi = mid;
    }
    const int e = lo;
    const int row_base = bounds[e] + (by - blk_off[e]) * BM;
    const int valid_rows = min(BM, bounds[e + 1] - row_base);
    if (valid_rows <= 0) return;

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int wm = warp >> 1, wn = warp & 1;   // 4 warps M (16), 2 warps N (64)
    const int n0 = (int) blockIdx.x * BN;
    const uint8_t* w_down_base = base + (size_t) e * stride + down_off;
    const int nb = F >> 5, n_k64 = F >> 6;
    const size_t d_row = (size_t) nb * 34;

    f32x8_t c[4] = {};

    const int ra = tid >> 2, c4 = tid & 3, rw_w = tid >> 1, b32 = tid & 1;
    const bool r_ok = ra < valid_rows, n_ok = (n0 + rw_w) < E;
    const int8_t* h_ptr = h_q8 + (size_t) (row_base + (r_ok ? ra : 0)) * F + c4 * 16;
    const uint16_t* hd_ptr = h_d + (size_t) (row_base + (r_ok ? ra : 0)) * nb;
    const uint8_t* w_ptr = w_down_base + (size_t) (n0 + (n_ok ? rw_w : 0)) * d_row;

    RawQ8Fast rw = n_ok ? load_q8_half_pair(w_ptr, b32) : RawQ8Fast{0u, make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};

#pragma unroll 1
    for (int k64 = 0; k64 < n_k64; ++k64) {
        if (r_ok) {
            const uint4 v = *reinterpret_cast<const uint4*>(h_ptr + (k64 << 6));
            *reinterpret_cast<uint2*>(&sA[ra][swz8_b8(ra, c4 * 2 + 0)]) = make_uint2(v.x, v.y);
            *reinterpret_cast<uint2*>(&sA[ra][swz8_b8(ra, c4 * 2 + 1)]) = make_uint2(v.z, v.w);
            if (c4 < 2) sAd[c4][ra] = hd_ptr[(k64 << 1) + c4];
        } else {
            *reinterpret_cast<uint2*>(&sA[ra][swz8_b8(ra, c4 * 2 + 0)]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sA[ra][swz8_b8(ra, c4 * 2 + 1)]) = make_uint2(0u, 0u);
            if (c4 < 2) sAd[c4][ra] = 0u;
        }
        if (n_ok) {
            *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 0)]) = make_uint2(rw.q0.x, rw.q0.y);
            *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 1)]) = make_uint2(rw.q0.z, rw.q0.w);
            *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 2)]) = make_uint2(rw.q1.x, rw.q1.y);
            *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 3)]) = make_uint2(rw.q1.z, rw.q1.w);
            sWd[rw_w][b32] = static_cast<uint16_t>(rw.d_bits);
        } else {
            *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 0)]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 1)]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 2)]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sW[rw_w][swz8_b8(rw_w, b32 * 4 + 3)]) = make_uint2(0u, 0u);
            sWd[rw_w][b32] = 0u;
        }
        __syncthreads();
        if (k64 + 1 < n_k64 && n_ok) rw = load_q8_half_pair(w_ptr + (size_t) (k64 + 1) * 68, b32);
        if (wm * 16 < valid_rows) {
            const int rA = wm * 16 + l16, rW0 = wn * 64 + l16;
#pragma unroll 1
            for (int b = 0; b < 2; ++b) {
                const i32x2_t a0 = load_lds_i8x8_swz(sA[rA], rA, b * 2 + 0, hi_l);
                const i32x2_t a1 = load_lds_i8x8_swz(sA[rA], rA, b * 2 + 1, hi_l);
                const uint4 d_pk = *reinterpret_cast<const uint4*>(&sAd[b][wm * 16 + hi_l * 8]);
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int rw_row = rW0 + ni * 16;
                    const i32x2_t b0 = load_lds_i8x8_swz(sW[rw_row], rw_row, b * 2 + 0, hi_l);
                    const i32x2_t b1 = load_lds_i8x8_swz(sW[rw_row], rw_row, b * 2 + 1, hi_l);
                    const float dw = static_cast<float>(__builtin_bit_cast(_Float16, sWd[rw_row][b]));
                    i32x8_t si = {0, 0, 0, 0, 0, 0, 0, 0};
                    si = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, si, false);
                    si = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, si, false);
                    fma_si_dpk(c[ni], si, d_pk, dw);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int rm = wm * 16 + hi_l * 8 + q;
        if (rm < valid_rows) {
            const int dr = dst_ids ? dst_ids[row_base + rm] : (row_base + rm);
            float* yr = out + (size_t) dr * E;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int gn = n0 + wn * 64 + ni * 16 + l16;
                if (gn < E) yr[gn] = c[ni][q];
            }
        }
    }
}

}  // namespace

void f32_to_fp16(const float* src, uint16_t* dst, int64_t n_floats, void* stream) {
    if (n_floats <= 0) return;
    const unsigned qblocks = static_cast<unsigned>(((n_floats + 3) / 4 + 255) / 256);
    q8_f32_to_fp16_kernel<<<qblocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(src, dst, n_floats);
    ck(cudaGetLastError(), "q8_f32_to_fp16");
}

void gemm(const uint16_t* x_fp16, const uint8_t* w_q8_0, float* y, int64_t M, int64_t N, int64_t K, void* stream) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0 || (K % 64) != 0) {
        basalt::log::error("basalt", "prefill q8 hip: invalid K=%lld", (long long) K);
        std::exit(1);
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int64_t tiles_128 = ((M + 127) / 128) * ((N + 127) / 128);
    if (tiles_128 < 64) {
        const dim3 g(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        q8_0_gemm_fp16_64x64_kernel<<<g, 256, 0, s>>>(x_fp16, w_q8_0, y, (int) M, (int) N, (int) K);
        ck(cudaGetLastError(), "q8_0_gemm_fp16_64x64");
    } else {
        const dim3 g(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 127) / 128));
        q8_0_gemm_fp16_128x128_kernel<0><<<g, 256, 0, s>>>(
            x_fp16, nullptr, nullptr, w_q8_0, y, nullptr, nullptr, (int) M, (int) N, 0, 0, (int) K);
        ck(cudaGetLastError(), "q8_0_gemm_fp16_128x128");
    }
}

void gemm_qkv_split(const uint16_t* x_fp16, const uint8_t* w_q8_0, float* yq, float* yk, float* yv,
                    int64_t M, int64_t nq, int64_t nk, int64_t nv, int64_t K, void* stream) {
    if (M <= 0) return;
    const int64_t n_tot = nq + nk + nv;
    if (n_tot <= 0) return;
    if (K <= 0 || (K % 64) != 0) {
        basalt::log::error("basalt", "prefill q8 hip: gemm_qkv_split invalid K=%lld", (long long) K);
        std::exit(1);
    }
    const int64_t tiles_128 = ((M + 127) / 128) * ((n_tot + 127) / 128);
    if (M < 128 || n_tot < 256 || tiles_128 < 64) {
        const size_t rb = (size_t) (K >> 5) * 34;
        gemm(x_fp16, w_q8_0, yq, M, nq, K, stream);
        gemm(x_fp16, w_q8_0 + (size_t) nq * rb, yk, M, nk, K, stream);
        gemm(x_fp16, w_q8_0 + (size_t) (nq + nk) * rb, yv, M, nv, K, stream);
        return;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const dim3 g(static_cast<unsigned>((n_tot + 127) / 128), static_cast<unsigned>((M + 127) / 128));
    q8_0_gemm_fp16_128x128_kernel<1><<<g, 256, 0, s>>>(
        x_fp16, nullptr, nullptr, w_q8_0, yq, yk, yv, (int) M, (int) nq, (int) nk, (int) nv, (int) K);
    ck(cudaGetLastError(), "q8_0_gemm_qkv_split_fp16_128x128");
}

void gemm_qkv_seg(const uint16_t* x0, const uint16_t* x1, const uint16_t* x2, const uint8_t* w_q8_0,
                  float* yq, float* yk, float* yv, int64_t M, int64_t nq, int64_t nk, int64_t nv, int64_t K,
                  void* stream) {
    if (M <= 0 || (nq + nk + nv) <= 0) return;
    if (K <= 0 || (K % 64) != 0) {
        basalt::log::error("basalt", "prefill q8 hip: gemm_qkv_seg invalid K=%lld", (long long) K);
        std::exit(1);
    }
    const int64_t g0 = (nq + 127) / 128;
    const int64_t g1 = (nk + 127) / 128;
    const int64_t g2 = (nv + 127) / 128;
    const int64_t tiles_128 = ((M + 127) / 128) * (g0 + g1 + g2);
    if (M < 128 || tiles_128 < 64) {
        const size_t rb = (size_t) (K >> 5) * 34;
        gemm(x0, w_q8_0, yq, M, nq, K, stream);
        gemm(x1, w_q8_0 + (size_t) nq * rb, yk, M, nk, K, stream);
        gemm(x2, w_q8_0 + (size_t) (nq + nk) * rb, yv, M, nv, K, stream);
        return;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const dim3 g(static_cast<unsigned>(g0 + g1 + g2), static_cast<unsigned>((M + 127) / 128));
    q8_0_gemm_fp16_128x128_kernel<2><<<g, 256, 0, s>>>(
        x0, x1, x2, w_q8_0, yq, yk, yv, (int) M, (int) nq, (int) nk, (int) nv, (int) K);
    ck(cudaGetLastError(), "q8_0_gemm_qkv_seg_fp16_128x128");
}

void run_moe(const HipQ8Moe& m, void* stream) {
    if (m.rows <= 0 || m.pairs <= 0 || m.n <= 0) return;
    if (m.n > 1024 || m.E <= 0 || m.F <= 0 || (m.E % 64) != 0 || (m.F % 64) != 0) {
        basalt::log::error("basalt", "prefill q8 hip moe: invalid geometry n=%lld E=%lld F=%lld",
                           (long long) m.n, (long long) m.E, (long long) m.F);
        std::exit(1);
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    hip_q8_plan_blocks128_kernel<<<1, 1024, 0, s>>>(m.bounds, (int) m.n, m.blk_off);
    ck(cudaGetLastError(), "hip_q8_plan_blocks128");

    const int64_t eff_pairs = (m.active_pairs_ub > 0 && m.active_pairs_ub < m.pairs) ? m.active_pairs_ub : m.pairs;
    const unsigned max_blocks128 = static_cast<unsigned>((eff_pairs + 127) / 128 + m.n);
    if (!m.x_fp16_ready) f32_to_fp16(m.x, m.x_fp16, m.rows * m.E, stream);

    const dim3 g_gu(static_cast<unsigned>((m.F + 63) / 64), max_blocks128);
    q8_0_moe_gu_swiglu_fp16_kernel<<<g_gu, 256, 0, s>>>(
        m.base, m.stride, m.up_off, (int) m.n, (int) m.E, (int) m.F,
        m.bounds, m.blk_off, m.tok, m.x_fp16, m.h_fp16, m.gate_softcap, m.up_softcap);
    ck(cudaGetLastError(), "q8_0_moe_gu_swiglu_fp16");

    const dim3 g_dn(static_cast<unsigned>((m.E + 127) / 128), max_blocks128);
    if (m.out_fp16 != nullptr) {
        q8_0_moe_down_fp16_kernel<true><<<g_dn, 256, 0, s>>>(
            m.base, m.stride, m.down_off, (int) m.n, (int) m.E, (int) m.F,
            m.bounds, m.blk_off, m.dst, m.h_fp16, m.out, m.out_fp16);
        ck(cudaGetLastError(), "q8_0_moe_down_fp16_out16");
    } else {
        q8_0_moe_down_fp16_kernel<false><<<g_dn, 256, 0, s>>>(
            m.base, m.stride, m.down_off, (int) m.n, (int) m.E, (int) m.F,
            m.bounds, m.blk_off, m.dst, m.h_fp16, m.out, nullptr);
        ck(cudaGetLastError(), "q8_0_moe_down_fp16");
    }
}

void f32_to_q8_soa(const float* src, int8_t* dst_q, uint16_t* dst_d, int64_t rows, int64_t K, void* stream) {
    if (rows <= 0 || K <= 0) return;
    if ((K % 64) != 0) {
        basalt::log::error("basalt", "prefill q8 hip i8: f32_to_q8_soa invalid K=%lld", (long long) K);
        std::exit(1);
    }
    const int64_t n_blk = (rows * K) >> 5;
    const unsigned blocks = static_cast<unsigned>((n_blk + 31) / 32);
    f32_to_q8_soa_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(src, dst_q, dst_d, (int) n_blk);
    ck(cudaGetLastError(), "f32_to_q8_soa");
}

void gemm_q8(const int8_t* x_q, const uint16_t* x_d, const uint8_t* w_q8_0, float* y, int64_t M, int64_t N, int64_t K,
             void* stream) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0 || (K % 64) != 0) {
        basalt::log::error("basalt", "prefill q8 hip i8: invalid K=%lld", (long long) K);
        std::exit(1);
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int64_t tiles_64x128 = ((M + 63) / 64) * ((N + 127) / 128);
    if (tiles_64x128 < 64) {
        const dim3 g(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        q8_0_gemm_i8_64x64_kernel<<<g, 256, 0, s>>>(x_q, x_d, w_q8_0, y, (int) M, (int) N, (int) K);
        ck(cudaGetLastError(), "q8_0_gemm_i8_64x64");
    } else {
        const dim3 g(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 63) / 64));
        q8_0_gemm_i8_64x128_kernel<0><<<g, 256, 0, s>>>(
            x_q, x_d, nullptr, nullptr, nullptr, nullptr, w_q8_0, y, nullptr, nullptr, (int) M, (int) N, 0, 0, (int) K);
        ck(cudaGetLastError(), "q8_0_gemm_i8_64x128");
    }
}

void gemm_qkv_split_q8(const int8_t* x_q, const uint16_t* x_d, const uint8_t* w_q8_0, float* yq, float* yk, float* yv,
                       int64_t M, int64_t nq, int64_t nk, int64_t nv, int64_t K, void* stream) {
    if (M <= 0) return;
    const int64_t n_tot = nq + nk + nv;
    if (n_tot <= 0) return;
    if (K <= 0 || (K % 64) != 0) {
        basalt::log::error("basalt", "prefill q8 hip i8: gemm_qkv_split_q8 invalid K=%lld", (long long) K);
        std::exit(1);
    }
    const int64_t tiles_64x128 = ((M + 63) / 64) * ((n_tot + 127) / 128);
    if (M < 64 || n_tot < 256 || tiles_64x128 < 64) {
        const size_t rb = (size_t) (K >> 5) * 34;
        gemm_q8(x_q, x_d, w_q8_0, yq, M, nq, K, stream);
        gemm_q8(x_q, x_d, w_q8_0 + (size_t) nq * rb, yk, M, nk, K, stream);
        gemm_q8(x_q, x_d, w_q8_0 + (size_t) (nq + nk) * rb, yv, M, nv, K, stream);
        return;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const dim3 g(static_cast<unsigned>((n_tot + 127) / 128), static_cast<unsigned>((M + 63) / 64));
    q8_0_gemm_i8_64x128_kernel<1><<<g, 256, 0, s>>>(
        x_q, x_d, nullptr, nullptr, nullptr, nullptr, w_q8_0, yq, yk, yv, (int) M, (int) nq, (int) nk, (int) nv, (int) K);
    ck(cudaGetLastError(), "q8_0_gemm_qkv_split_i8_64x128");
}

void gemm_qkv_seg_q8(const int8_t* xq0, const uint16_t* xd0, const int8_t* xq1, const uint16_t* xd1,
                     const int8_t* xq2, const uint16_t* xd2, const uint8_t* w_q8_0, float* yq, float* yk, float* yv,
                     int64_t M, int64_t nq, int64_t nk, int64_t nv, int64_t K, void* stream) {
    if (M <= 0 || (nq + nk + nv) <= 0) return;
    if (K <= 0 || (K % 64) != 0) {
        basalt::log::error("basalt", "prefill q8 hip i8: gemm_qkv_seg_q8 invalid K=%lld", (long long) K);
        std::exit(1);
    }
    const int64_t g0 = (nq + 127) / 128;
    const int64_t g1 = (nk + 127) / 128;
    const int64_t g2 = (nv + 127) / 128;
    const int64_t tiles_64x128 = ((M + 63) / 64) * (g0 + g1 + g2);
    if (M < 64 || tiles_64x128 < 64) {
        const size_t rb = (size_t) (K >> 5) * 34;
        gemm_q8(xq0, xd0, w_q8_0, yq, M, nq, K, stream);
        gemm_q8(xq1, xd1, w_q8_0 + (size_t) nq * rb, yk, M, nk, K, stream);
        gemm_q8(xq2, xd2, w_q8_0 + (size_t) (nq + nk) * rb, yv, M, nv, K, stream);
        return;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const dim3 g(static_cast<unsigned>(g0 + g1 + g2), static_cast<unsigned>((M + 63) / 64));
    q8_0_gemm_i8_64x128_kernel<2><<<g, 256, 0, s>>>(
        xq0, xd0, xq1, xd1, xq2, xd2, w_q8_0, yq, yk, yv, (int) M, (int) nq, (int) nk, (int) nv, (int) K);
    ck(cudaGetLastError(), "q8_0_gemm_qkv_seg_i8_64x128");
}

void run_moe_i8(const HipQ8Moe& m, void* stream) {
    if (m.rows <= 0 || m.pairs <= 0 || m.n <= 0) return;
    if (m.n > 1024 || m.E <= 0 || m.F <= 0 || (m.E % 64) != 0 || (m.F % 64) != 0) {
        basalt::log::error("basalt", "prefill q8 hip moe i8: invalid geometry n=%lld E=%lld F=%lld",
                           (long long) m.n, (long long) m.E, (long long) m.F);
        std::exit(1);
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    hip_q8_plan_blocks64_kernel<<<1, 1024, 0, s>>>(m.bounds, (int) m.n, m.blk_off);
    ck(cudaGetLastError(), "hip_q8_plan_blocks64_i8");

    int8_t* x_q8 = reinterpret_cast<int8_t*>(m.x_fp16);
    uint16_t* x_d = reinterpret_cast<uint16_t*>(
        reinterpret_cast<uint8_t*>(x_q8) + (((size_t) m.rows * m.E + 15u) & ~static_cast<size_t>(15u)));
    if (!m.x_fp16_ready) f32_to_q8_soa(m.x, x_q8, x_d, m.rows, m.E, stream);

    int8_t* h_q8 = reinterpret_cast<int8_t*>(m.h_fp16);
    uint16_t* h_d = reinterpret_cast<uint16_t*>(
        reinterpret_cast<uint8_t*>(h_q8) + (((size_t) m.pairs * m.F + 15u) & ~static_cast<size_t>(15u)));

    const unsigned max_blocks64 = static_cast<unsigned>((m.pairs + 63) / 64 + m.n);
    const dim3 g_gu(static_cast<unsigned>((m.F + 63) / 64), max_blocks64);
    q8_0_moe_gu_swiglu_i8_kernel<<<g_gu, 256, 0, s>>>(
        m.base, m.stride, m.up_off, (int) m.n, (int) m.E, (int) m.F,
        m.bounds, m.blk_off, m.tok, x_q8, x_d, h_q8, h_d, m.gate_softcap, m.up_softcap);
    ck(cudaGetLastError(), "q8_0_moe_gu_swiglu_i8");

    const dim3 g_dn(static_cast<unsigned>((m.E + 127) / 128), max_blocks64);
    q8_0_moe_down_i8_kernel<<<g_dn, 256, 0, s>>>(
        m.base, m.stride, m.down_off, (int) m.n, (int) m.E, (int) m.F,
        m.bounds, m.blk_off, m.dst, h_q8, h_d, m.out);
    ck(cudaGetLastError(), "q8_0_moe_down_i8");
}

namespace {

__device__ __forceinline__ int swz8_b8_cf(int row, int k8) {
    return ((k8 ^ ((row >> 1) & 7)) << 3);
}

__device__ __forceinline__ i32x2_t load_lds_fp8x8_cf(const uint8_t* row_ptr, int row, int sb, int hi_l) {
    const uint2 u = *reinterpret_cast<const uint2*>(row_ptr + swz8_b8_cf(row, sb * 2 + hi_l));
    return i32x2_t{static_cast<int>(u.x), static_cast<int>(u.y)};
}

__global__ void __launch_bounds__(256) q8_0_to_fp8_rows_kernel(
        const uint8_t* __restrict__ w_q8, uint8_t* __restrict__ w_fp8, float* __restrict__ w_scale, int K) {
    __shared__ float red[8];
    const int r = (int) blockIdx.x, tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int nb = K >> 5;
    const size_t row_bytes = (size_t) nb * 34;
    const uint8_t* wr = w_q8 + (size_t) r * row_bytes;
    uint8_t* wo = w_fp8 + (size_t) r * K;

    float amax = 0.0f;
    for (int b = warp; b < nb; b += 8) {
        const uint8_t* blk = wr + (size_t) b * 34;
        const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const float d = static_cast<float>(__builtin_bit_cast(_Float16, d_bits));
        const float val = d * static_cast<float>(static_cast<int8_t>(blk[2 + lane]));
        amax = fmaxf(amax, fabsf(val));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (lane == 0) red[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        float gmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) gmax = fmaxf(gmax, red[i]);
        red[0] = gmax;
        w_scale[r] = gmax / 448.0f;
    }
    __syncthreads();
    const float gmax = red[0];
    const float inv_d = (gmax > 0.0f) ? (448.0f / gmax) : 0.0f;
    for (int b = warp; b < nb; b += 8) {
        const uint8_t* blk = wr + (size_t) b * 34;
        const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const float d = static_cast<float>(__builtin_bit_cast(_Float16, d_bits));
        const float val = d * static_cast<float>(static_cast<int8_t>(blk[2 + lane]));
        const float yc = fminf(fmaxf(val * inv_d, -448.0f), 448.0f);
        wo[(size_t) b * 32 + lane] =
            static_cast<uint8_t>(__builtin_amdgcn_cvt_pk_fp8_f32(yc, 0.0f, 0u, false) & 0xFFu);
    }
}

// Mode: 0 = Single GEMM, 1 = SplitQKV (1 shared x), 2 = SegQKV (3 independent x segments in 1 launch).
template <int Mode, bool DoubleBuf>
__global__ void __launch_bounds__(256, DoubleBuf ? 8 : 12)
fp8_gemm_128x128_kernel(
        const uint8_t* __restrict__ x0, const float* __restrict__ xd0,
        const uint8_t* __restrict__ x1, const float* __restrict__ xd1,
        const uint8_t* __restrict__ x2, const float* __restrict__ xd2,
        const uint8_t* __restrict__ w_fp8, const float* __restrict__ w_scale,
        float* __restrict__ y, float* __restrict__ yk, float* __restrict__ yv,
        int M, int nq, int nk, int nv, int K) {
    constexpr int BM = 128, BN = 128, BK = 64;
    constexpr int kStages = DoubleBuf ? 2 : 1;
    constexpr int kEpiRows = DoubleBuf ? 64 : 32;
    union SmemFp8Gemm {
        struct {
            uint8_t sA[kStages][BM][BK];
            uint8_t sW[kStages][BN][BK];
        } k;
        float sEpi[kEpiRows][BN];
    };
    static_assert(sizeof(SmemFp8Gemm) == (DoubleBuf ? 32768 : 16384), "SmemFp8Gemm LDS budget");
    __shared__ __align__(16) SmemFp8Gemm sm;

    constexpr int kGrpM = 8;
    const int n_tiles = (int) gridDim.x;
    const int m_tiles = (int) gridDim.y;
    const int linear = (int) blockIdx.y * n_tiles + (int) blockIdx.x;
    const int grp_idx = linear / (kGrpM * n_tiles);
    const int m_grp0 = grp_idx * kGrpM;
    const int grp_h = min(kGrpM, m_tiles - m_grp0);
    const int in_grp = linear - grp_idx * (kGrpM * n_tiles);
    const int bx = in_grp / grp_h;
    const int by = m_grp0 + (in_grp - bx * grp_h);

    int n0, seg_N, w_row0;
    const uint8_t* cur_x;
    const float* cur_xd;
    float* cur_y;
    if constexpr (Mode == 2) {
        const int g0 = (nq + BN - 1) / BN;
        const int g1 = (nk + BN - 1) / BN;
        if (bx < g0) {
            n0 = bx * BN; seg_N = nq; w_row0 = 0; cur_x = x0; cur_xd = xd0; cur_y = y;
        } else if (bx < g0 + g1) {
            n0 = (bx - g0) * BN; seg_N = nk; w_row0 = nq; cur_x = x1; cur_xd = xd1; cur_y = yk;
        } else {
            n0 = (bx - g0 - g1) * BN; seg_N = nv; w_row0 = nq + nk; cur_x = x2; cur_xd = xd2; cur_y = yv;
        }
    } else if constexpr (Mode == 1) {
        n0 = bx * BN;
        seg_N = nq + nk + nv;
        w_row0 = 0;
        cur_x = x0;
        cur_xd = xd0;
        cur_y = nullptr;
    } else {
        n0 = bx * BN;
        seg_N = nq;
        w_row0 = 0;
        cur_x = x0;
        cur_xd = xd0;
        cur_y = y;
    }

    const int m0 = by * BM;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int wm = warp >> 2, wn = warp & 3;
    f32x8_t c00 = {}, c01 = {}, c10 = {}, c11 = {};
    f32x8_t c20 = {}, c21 = {}, c30 = {}, c31 = {};

    const int ra = tid >> 2, c16 = tid & 3;
    const int n_k64 = K >> 6;
    const bool has_hi_rows = __builtin_amdgcn_readfirstlane((m0 + 64) < M) != 0;
    const bool has_hi_n = __builtin_amdgcn_readfirstlane((n0 + 64) < seg_N) != 0;
    const bool m0_ok = (m0 + ra) < M, m1_ok = (m0 + ra + 64) < M;
    const bool n0_ok = (n0 + ra) < seg_N, n1_ok = (n0 + ra + 64) < seg_N;
    const uint8_t* xp0 = cur_x + (size_t) (m0 + (m0_ok ? ra : 0)) * K + c16 * 16;
    const uint8_t* xp1 = cur_x + (size_t) (m0 + (m1_ok ? (ra + 64) : 0)) * K + c16 * 16;
    const uint8_t* wp0 = w_fp8 + (size_t) (w_row0 + n0 + (n0_ok ? ra : 0)) * K + c16 * 16;
    const uint8_t* wp1 = w_fp8 + (size_t) (w_row0 + n0 + (n1_ok ? (ra + 64) : 0)) * K + c16 * 16;

    const int sc_a0 = swz8_b8_cf(ra, c16 * 2 + 0), sc_a1 = swz8_b8_cf(ra, c16 * 2 + 1);

    const int rA0 = wm * 64 + l16, rA1 = rA0 + 16, rA2 = rA0 + 32, rA3 = rA0 + 48;
    const int rW0 = wn * 32 + l16, rW1 = rW0 + 16;
    const bool has_m_tile = m0 + wm * 64 < M;

    auto stage_to = [&](int st, const uint4& a0, const uint4& a1, const uint4& w0, const uint4& w1) {
        *reinterpret_cast<uint2*>(&sm.k.sA[st][ra][sc_a0]) = make_uint2(a0.x, a0.y);
        *reinterpret_cast<uint2*>(&sm.k.sA[st][ra][sc_a1]) = make_uint2(a0.z, a0.w);
        if (has_hi_rows) {
            *reinterpret_cast<uint2*>(&sm.k.sA[st][ra + 64][sc_a0]) = make_uint2(a1.x, a1.y);
            *reinterpret_cast<uint2*>(&sm.k.sA[st][ra + 64][sc_a1]) = make_uint2(a1.z, a1.w);
        }
        *reinterpret_cast<uint2*>(&sm.k.sW[st][ra][sc_a0]) = make_uint2(w0.x, w0.y);
        *reinterpret_cast<uint2*>(&sm.k.sW[st][ra][sc_a1]) = make_uint2(w0.z, w0.w);
        *reinterpret_cast<uint2*>(&sm.k.sW[st][ra + 64][sc_a0]) = make_uint2(w1.x, w1.y);
        *reinterpret_cast<uint2*>(&sm.k.sW[st][ra + 64][sc_a1]) = make_uint2(w1.z, w1.w);
    };

    {
        const uint4 pa0 = m0_ok ? *reinterpret_cast<const uint4*>(xp0) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 pa1 = (has_hi_rows && m1_ok) ? *reinterpret_cast<const uint4*>(xp1) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 pw0 = n0_ok ? *reinterpret_cast<const uint4*>(wp0) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 pw1 = (has_hi_n && n1_ok) ? *reinterpret_cast<const uint4*>(wp1) : make_uint4(0u, 0u, 0u, 0u);
        stage_to(0, pa0, pa1, pw0, pw1);
    }
    lds_barrier();

#pragma unroll 1
    for (int k64 = 0; k64 < n_k64; ++k64) {
        const int cur = DoubleBuf ? (k64 & 1) : 0;
        const bool has_next = __builtin_amdgcn_readfirstlane((k64 + 1) < n_k64) != 0;
        uint4 pa0, pa1, pw0, pw1;
        if (has_next) {
            const int nk0 = (k64 + 1) << 6;
            pa0 = m0_ok ? *reinterpret_cast<const uint4*>(xp0 + nk0) : make_uint4(0u, 0u, 0u, 0u);
            pa1 = (has_hi_rows && m1_ok) ? *reinterpret_cast<const uint4*>(xp1 + nk0) : make_uint4(0u, 0u, 0u, 0u);
            pw0 = n0_ok ? *reinterpret_cast<const uint4*>(wp0 + nk0) : make_uint4(0u, 0u, 0u, 0u);
            pw1 = (has_hi_n && n1_ok) ? *reinterpret_cast<const uint4*>(wp1 + nk0) : make_uint4(0u, 0u, 0u, 0u);
            __builtin_amdgcn_sched_barrier(0);
        }
        if (has_m_tile) {
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const i32x2_t b0 = load_lds_fp8x8_cf(sm.k.sW[cur][rW0], rW0, sb, hi_l);
                const i32x2_t b1 = load_lds_fp8x8_cf(sm.k.sW[cur][rW1], rW1, sb, hi_l);
                const i32x2_t a0 = load_lds_fp8x8_cf(sm.k.sA[cur][rA0], rA0, sb, hi_l);
                c00 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, c00);
                c01 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1, c01);
                const i32x2_t a1 = load_lds_fp8x8_cf(sm.k.sA[cur][rA1], rA1, sb, hi_l);
                c10 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, c10);
                c11 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, c11);
                const i32x2_t a2 = load_lds_fp8x8_cf(sm.k.sA[cur][rA2], rA2, sb, hi_l);
                c20 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a2, b0, c20);
                c21 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a2, b1, c21);
                const i32x2_t a3 = load_lds_fp8x8_cf(sm.k.sA[cur][rA3], rA3, sb, hi_l);
                c30 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a3, b0, c30);
                c31 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a3, b1, c31);
                if constexpr (!DoubleBuf) __builtin_amdgcn_sched_barrier(0);
            }
        }
        if (has_next) {
            if constexpr (!DoubleBuf) lds_barrier();
            stage_to(DoubleBuf ? (cur ^ 1) : 0, pa0, pa1, pw0, pw1);
            lds_barrier();
        }
    }

    const int gn0 = n0 + wn * 32 + l16, gn1 = gn0 + 16;
    const float wd0 = (gn0 < seg_N) ? w_scale[w_row0 + gn0] : 0.0f;
    const float wd1 = (gn1 < seg_N) ? w_scale[w_row0 + gn1] : 0.0f;
    const bool vec4_ok = __builtin_amdgcn_readfirstlane(((seg_N & 3) == 0) && (Mode != 1 || (((nq | nk | nv) & 3) == 0))) != 0;
    auto resolve_col = [&](int gcol, float*& dst, int& ld) {
        dst = nullptr;
        ld = 0;
        if (gcol >= seg_N) return;
        if constexpr (Mode != 1) {
            dst = cur_y + gcol;
            ld = seg_N;
        } else if (gcol < nq) {
            dst = y + gcol;
            ld = nq;
        } else if (gcol < nq + nk) {
            dst = yk + (gcol - nq);
            ld = nk;
        } else {
            dst = yv + (gcol - nq - nk);
            ld = nv;
        }
    };
    if (vec4_ok) {
        const int cn0 = wn * 32 + l16, cn1 = cn0 + 16;
        const int col = n0 + lane * 4;
        float* dst_col = nullptr;
        int dst_ld = 0;
        resolve_col(col, dst_col, dst_ld);
        auto write_epi_16 = [&](int base_r_loc, int gm_base, f32x8_t t0, f32x8_t t1) {
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int r_loc = base_r_loc + hi_l * 8 + q;
                const int gm = gm_base + hi_l * 8 + q;
                if (gm < M) {
                    const float xd = cur_xd[gm];
                    const int swz_bit = ((r_loc >> 3) & 1) << 4;
                    sm.sEpi[r_loc][cn0 ^ swz_bit] = t0[q] * (xd * wd0);
                    sm.sEpi[r_loc][cn1 ^ swz_bit] = t1[q] * (xd * wd1);
                }
            }
        };
        auto flush_epi = [&](int r_off) {
            lds_barrier();
            const int rows_valid = min(kEpiRows, M - (m0 + r_off));
            if (dst_col != nullptr) {
                for (int r = warp; r < rows_valid; r += 8) {
                    const int col_swz = (lane * 4) ^ (((r >> 3) & 1) << 4);
                    *reinterpret_cast<float4*>(dst_col + (size_t) (m0 + r_off + r) * dst_ld) =
                        *reinterpret_cast<const float4*>(&sm.sEpi[r][col_swz]);
                }
            }
        };
        if constexpr (DoubleBuf) {
            lds_barrier();
            if (wm == 0) {
                write_epi_16(0, m0 + 0, c00, c01);
                write_epi_16(16, m0 + 16, c10, c11);
                write_epi_16(32, m0 + 32, c20, c21);
                write_epi_16(48, m0 + 48, c30, c31);
            }
            flush_epi(0);
            if (has_hi_rows) {
                lds_barrier();
                if (wm == 1) {
                    write_epi_16(0, m0 + 64, c00, c01);
                    write_epi_16(16, m0 + 80, c10, c11);
                    write_epi_16(32, m0 + 96, c20, c21);
                    write_epi_16(48, m0 + 112, c30, c31);
                }
                flush_epi(64);
            }
        } else {
            lds_barrier();
            if (wm == 0) {
                write_epi_16(0, m0 + 0, c00, c01);
                write_epi_16(16, m0 + 16, c10, c11);
            }
            flush_epi(0);
            if (__builtin_amdgcn_readfirstlane((m0 + 32) < M) != 0) {
                lds_barrier();
                if (wm == 0) {
                    write_epi_16(0, m0 + 32, c20, c21);
                    write_epi_16(16, m0 + 48, c30, c31);
                }
                flush_epi(32);
            }
            if (has_hi_rows) {
                lds_barrier();
                if (wm == 1) {
                    write_epi_16(0, m0 + 64, c00, c01);
                    write_epi_16(16, m0 + 80, c10, c11);
                }
                flush_epi(64);
            }
            if (__builtin_amdgcn_readfirstlane((m0 + 96) < M) != 0) {
                lds_barrier();
                if (wm == 1) {
                    write_epi_16(0, m0 + 96, c20, c21);
                    write_epi_16(16, m0 + 112, c30, c31);
                }
                flush_epi(96);
            }
        }
        return;
    }

    float* dst0 = nullptr;
    float* dst1 = nullptr;
    int ld0 = 0, ld1 = 0;
    resolve_col(gn0, dst0, ld0);
    resolve_col(gn1, dst1, ld1);
    auto store = [&](int m_off, f32x8_t t0, f32x8_t t1) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int gm = m0 + m_off + hi_l * 8 + q;
            if (gm < M) {
                const float xd = cur_xd[gm];
                if (dst0) dst0[(size_t) gm * ld0] = t0[q] * (xd * wd0);
                if (dst1) dst1[(size_t) gm * ld1] = t1[q] * (xd * wd1);
            }
        }
    };
    store(wm * 64 + 0, c00, c01);
    store(wm * 64 + 16, c10, c11);
    store(wm * 64 + 32, c20, c21);
    store(wm * 64 + 48, c30, c31);
}

__global__ void __launch_bounds__(256, 2) fp8_gemm_64x64_kernel(
        const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_scale,
        const uint8_t* __restrict__ w_fp8, const float* __restrict__ w_scale,
        float* __restrict__ y, int M, int N, int K) {
    constexpr int BM = 64, BN = 64, BK = 64;
    __shared__ __align__(16) uint8_t sA[BM][BK], sW[BN][BK];
    __shared__ float sAd[BM];

    const int m0 = (int) blockIdx.y * BM, n0 = (int) blockIdx.x * BN;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int wm = warp >> 1, wn = warp & 1;   // 4 warps M (16 rows), 2 warps N (32 cols)
    f32x8_t c0 = {}, c1 = {};

    const int rr = tid >> 2, c16 = tid & 3;
    const int sc0 = swz8_b8_cf(rr, c16 * 2 + 0), sc1 = swz8_b8_cf(rr, c16 * 2 + 1);
    const int n_k64 = K >> 6;
    const bool m_ok = (m0 + rr) < M, n_ok = (n0 + rr) < N;
    const uint8_t* x_ptr = x_fp8 + (size_t) (m0 + (m_ok ? rr : 0)) * K + c16 * 16;
    const uint8_t* w_ptr = w_fp8 + (size_t) (n0 + (n_ok ? rr : 0)) * K + c16 * 16;
    const int rA = wm * 16 + l16, rW0 = wn * 32 + l16, rW1 = rW0 + 16;

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pa = m_ok ? *reinterpret_cast<const uint4*>(x_ptr) : zero4;
    uint4 pw = n_ok ? *reinterpret_cast<const uint4*>(w_ptr) : zero4;

    auto stage_prefetched = [&]() {
        *reinterpret_cast<uint2*>(&sA[rr][sc0]) = make_uint2(pa.x, pa.y);
        *reinterpret_cast<uint2*>(&sA[rr][sc1]) = make_uint2(pa.z, pa.w);
        *reinterpret_cast<uint2*>(&sW[rr][sc0]) = make_uint2(pw.x, pw.y);
        *reinterpret_cast<uint2*>(&sW[rr][sc1]) = make_uint2(pw.z, pw.w);
    };
    auto run_wmma = [&]() {
        if (m0 + wm * 16 >= M) return;
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const i32x2_t a = load_lds_fp8x8_cf(sA[rA], rA, sb, hi_l);
            const i32x2_t b0 = load_lds_fp8x8_cf(sW[rW0], rW0, sb, hi_l);
            const i32x2_t b1 = load_lds_fp8x8_cf(sW[rW1], rW1, sb, hi_l);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b0, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b1, c1);
        }
    };

#pragma unroll 1
    for (int k64 = 0; k64 < n_k64 - 1; ++k64) {
        stage_prefetched();
        __syncthreads();
        const int nk0 = (k64 + 1) << 6;
        pa = m_ok ? *reinterpret_cast<const uint4*>(x_ptr + nk0) : zero4;
        pw = n_ok ? *reinterpret_cast<const uint4*>(w_ptr + nk0) : zero4;
        run_wmma();
        __syncthreads();
    }
    stage_prefetched();
    if (tid < BM) sAd[tid] = (m0 + tid < M) ? x_scale[m0 + tid] : 0.0f;
    __syncthreads();
    run_wmma();

    const int gn0 = n0 + wn * 32 + l16, gn1 = gn0 + 16;
    const float wd0 = (gn0 < N) ? w_scale[gn0] : 0.0f;
    const float wd1 = (gn1 < N) ? w_scale[gn1] : 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int lm = wm * 16 + hi_l * 8 + q;
        const int gm = m0 + lm;
        if (gm < M) {
            const float xd = sAd[lm];
            if (gn0 < N) y[(size_t) gm * N + gn0] = c0[q] * (xd * wd0);
            if (gn1 < N) y[(size_t) gm * N + gn1] = c1[q] * (xd * wd1);
        }
    }
}

template <int Mode>
void launch_fp8_gemm_128x128(dim3 g, cudaStream_t s,
                             const uint8_t* x0, const float* xd0,
                             const uint8_t* x1, const float* xd1,
                             const uint8_t* x2, const float* xd2,
                             const uint8_t* w_fp8, const float* w_scale,
                             float* y, float* yk, float* yv,
                             int M, int nq, int nk, int nv, int K) {
    static const bool kFp8GemmSbuf = []() {
        const char* e = std::getenv("BASALT_FP8_GEMM_SBUF");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    if (kFp8GemmSbuf) {
        fp8_gemm_128x128_kernel<Mode, false><<<g, 256, 0, s>>>(
            x0, xd0, x1, xd1, x2, xd2, w_fp8, w_scale, y, yk, yv, M, nq, nk, nv, K);
    } else {
        fp8_gemm_128x128_kernel<Mode, true><<<g, 256, 0, s>>>(
            x0, xd0, x1, xd1, x2, xd2, w_fp8, w_scale, y, yk, yv, M, nq, nk, nv, K);
    }
}

}  // namespace

void q8_0_to_fp8_rows(const uint8_t* w_q8_0, uint8_t* w_fp8, float* w_scale, int64_t rows, int64_t K, void* stream) {
    if (rows <= 0 || K <= 0) return;
    if ((K % 32) != 0) {
        basalt::log::error("basalt", "prefill q8 hip fp8: invalid K=%lld", (long long) K);
        std::exit(1);
    }
    q8_0_to_fp8_rows_kernel<<<static_cast<unsigned>(rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        w_q8_0, w_fp8, w_scale, (int) K);
    ck(cudaGetLastError(), "q8_0_to_fp8_rows");
}

void gemm_fp8(const uint8_t* x_fp8, const float* x_scale, const uint8_t* w_fp8, const float* w_scale, float* y,
              int64_t M, int64_t N, int64_t K, void* stream) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0 || (K % 64) != 0) {
        basalt::log::error("basalt", "prefill q8 hip fp8: invalid K=%lld", (long long) K);
        std::exit(1);
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int64_t tiles_128 = ((M + 127) / 128) * ((N + 127) / 128);
    if (tiles_128 < 64) {
        const dim3 g(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        fp8_gemm_64x64_kernel<<<g, 256, 0, s>>>(x_fp8, x_scale, w_fp8, w_scale, y, (int) M, (int) N, (int) K);
        ck(cudaGetLastError(), "fp8_gemm_64x64");
    } else {
        const dim3 g(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 127) / 128));
        launch_fp8_gemm_128x128<0>(
            g, s, x_fp8, x_scale, nullptr, nullptr, nullptr, nullptr, w_fp8, w_scale, y, nullptr, nullptr,
            (int) M, (int) N, 0, 0, (int) K);
        ck(cudaGetLastError(), "fp8_gemm_128x128");
    }
}

void gemm_qkv_split_fp8(const uint8_t* x_fp8, const float* x_scale, const uint8_t* w_fp8, const float* w_scale,
                        float* yq, float* yk, float* yv, int64_t M, int64_t nq, int64_t nk, int64_t nv, int64_t K,
                        void* stream) {
    if (M <= 0) return;
    const int64_t n_tot = nq + nk + nv;
    if (n_tot <= 0) return;
    if (K <= 0 || (K % 64) != 0) {
        basalt::log::error("basalt", "prefill q8 hip fp8: gemm_qkv_split_fp8 invalid K=%lld", (long long) K);
        std::exit(1);
    }
    const int64_t tiles_128 = ((M + 127) / 128) * ((n_tot + 127) / 128);
    if (M < 128 || n_tot < 256 || tiles_128 < 64) {
        gemm_fp8(x_fp8, x_scale, w_fp8, w_scale, yq, M, nq, K, stream);
        gemm_fp8(x_fp8, x_scale, w_fp8 + (size_t) nq * K, w_scale + nq, yk, M, nk, K, stream);
        gemm_fp8(x_fp8, x_scale, w_fp8 + (size_t) (nq + nk) * K, w_scale + nq + nk, yv, M, nv, K, stream);
        return;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const dim3 g(static_cast<unsigned>((n_tot + 127) / 128), static_cast<unsigned>((M + 127) / 128));
    launch_fp8_gemm_128x128<1>(
        g, s, x_fp8, x_scale, nullptr, nullptr, nullptr, nullptr, w_fp8, w_scale, yq, yk, yv,
        (int) M, (int) nq, (int) nk, (int) nv, (int) K);
    ck(cudaGetLastError(), "fp8_gemm_qkv_split_128x128");
}

void gemm_qkv_seg_fp8(const uint8_t* x0, const float* xd0, const uint8_t* x1, const float* xd1,
                      const uint8_t* x2, const float* xd2, const uint8_t* w_fp8, const float* w_scale,
                      float* yq, float* yk, float* yv, int64_t M, int64_t nq, int64_t nk, int64_t nv, int64_t K,
                      void* stream) {
    if (M <= 0 || (nq + nk + nv) <= 0) return;
    if (K <= 0 || (K % 64) != 0) {
        basalt::log::error("basalt", "prefill q8 hip fp8: gemm_qkv_seg_fp8 invalid K=%lld", (long long) K);
        std::exit(1);
    }
    const int64_t g0 = (nq + 127) / 128;
    const int64_t g1 = (nk + 127) / 128;
    const int64_t g2 = (nv + 127) / 128;
    const int64_t tiles_128 = ((M + 127) / 128) * (g0 + g1 + g2);
    if (M < 128 || tiles_128 < 64) {
        gemm_fp8(x0, xd0, w_fp8, w_scale, yq, M, nq, K, stream);
        gemm_fp8(x1, xd1, w_fp8 + (size_t) nq * K, w_scale + nq, yk, M, nk, K, stream);
        gemm_fp8(x2, xd2, w_fp8 + (size_t) (nq + nk) * K, w_scale + nq + nk, yv, M, nv, K, stream);
        return;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const dim3 g(static_cast<unsigned>(g0 + g1 + g2), static_cast<unsigned>((M + 127) / 128));
    launch_fp8_gemm_128x128<2>(
        g, s, x0, xd0, x1, xd1, x2, xd2, w_fp8, w_scale, yq, yk, yv, (int) M, (int) nq, (int) nk, (int) nv, (int) K);
    ck(cudaGetLastError(), "fp8_gemm_qkv_seg_128x128");
}

namespace {

__global__ void __launch_bounds__(256) quantize_f32_to_fp8_row_q8_kernel(
        const float* __restrict__ src, uint8_t* __restrict__ dst_q, float* __restrict__ dst_scale, int cols) {
    __shared__ float red[8];
    const int r = (int) blockIdx.x, tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const float* sr = src + (size_t) r * cols;
    float amax = 0.0f;
    for (int c = tid * 4; c < cols; c += 256 * 4) {
        const float4 v = *reinterpret_cast<const float4*>(sr + c);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    if (lane == 0) red[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        float g = 0.0f;
        for (int i = 0; i < 8; ++i) g = fmaxf(g, red[i]);
        red[0] = g;
        dst_scale[r] = g / 448.0f;
    }
    __syncthreads();
    const float gmax = red[0];
    const float inv_d = (gmax > 0.0f) ? (448.0f / gmax) : 0.0f;
    uint32_t* dr = reinterpret_cast<uint32_t*>(dst_q + (size_t) r * cols);
    for (int c = tid * 4; c < cols; c += 256 * 4) {
        const float4 v = *reinterpret_cast<const float4*>(sr + c);
        const float x0 = fminf(fmaxf(v.x * inv_d, -448.0f), 448.0f);
        const float x1 = fminf(fmaxf(v.y * inv_d, -448.0f), 448.0f);
        const float x2 = fminf(fmaxf(v.z * inv_d, -448.0f), 448.0f);
        const float x3 = fminf(fmaxf(v.w * inv_d, -448.0f), 448.0f);
        uint32_t p = __builtin_amdgcn_cvt_pk_fp8_f32(x0, x1, 0u, false);
        p = __builtin_amdgcn_cvt_pk_fp8_f32(x2, x3, p, true);
        dr[c >> 2] = p;
    }
}

struct Fp8x32Pack {
    uint2 x0, x1, x2, x3;
};

__device__ __forceinline__ Fp8x32Pack decode_q8_32_to_fp8x32(const RawQ8Fast& r, float scale_mul) {
    const float d = static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(r.d_bits))) * scale_mul;
    auto pack4 = [&](uint32_t w) -> uint32_t {
        const float x0 = fminf(fmaxf(static_cast<float>(static_cast<int8_t>(w & 0xFFu)) * d, -448.0f), 448.0f);
        const float x1 = fminf(fmaxf(static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)) * d, -448.0f), 448.0f);
        const float x2 = fminf(fmaxf(static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)) * d, -448.0f), 448.0f);
        const float x3 = fminf(fmaxf(static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)) * d, -448.0f), 448.0f);
        const uint32_t p = __builtin_amdgcn_cvt_pk_fp8_f32(x0, x1, 0u, false);
        return __builtin_amdgcn_cvt_pk_fp8_f32(x2, x3, p, true);
    };
    return Fp8x32Pack{
        make_uint2(pack4(r.q0.x), pack4(r.q0.y)),
        make_uint2(pack4(r.q0.z), pack4(r.q0.w)),
        make_uint2(pack4(r.q1.x), pack4(r.q1.y)),
        make_uint2(pack4(r.q1.z), pack4(r.q1.w)),
    };
}

__global__ void __launch_bounds__(256) q8_0_experts_to_fp8_mat_kernel(
        const uint8_t* __restrict__ src_base, size_t src_stride, size_t src_off,
        uint8_t* __restrict__ dst_base, size_t dst_stride, size_t dst_off,
        int n_expert, int rows, int cols) {
    const int e = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int r = (int) blockIdx.x * 8 + warp;
    if (e >= n_expert || r >= rows) return;
    const int n_pairs = cols >> 6;
    const int n_hp = n_pairs << 1;
    const size_t src_row = (size_t) n_pairs * 68;
    const uint8_t* sr = src_base + (size_t) e * src_stride + src_off + (size_t) r * src_row;
    uint8_t* dr = dst_base + (size_t) e * dst_stride + dst_off + (size_t) r * cols;
    for (int hp = lane; hp < n_hp; hp += 32) {
        const RawQ8Fast rw = load_q8_half_pair(sr + (size_t) (hp >> 1) * 68, hp & 1);
        const Fp8x32Pack fp = decode_q8_32_to_fp8x32(rw, 16.0f);
        *reinterpret_cast<uint4*>(dr + (size_t) hp * 32) = make_uint4(fp.x0.x, fp.x0.y, fp.x1.x, fp.x1.y);
        *reinterpret_cast<uint4*>(dr + (size_t) hp * 32 + 16) = make_uint4(fp.x2.x, fp.x2.y, fp.x3.x, fp.x3.y);
    }
}

template <bool DoubleBuf>
__global__ void __launch_bounds__(256, DoubleBuf ? 8 : 12) fp8_moe_gu_swiglu_kernel(
        const uint8_t* __restrict__ base, size_t stride, size_t up_off,
        int n_expert, int E, int F,
        const int32_t* __restrict__ bounds, const int32_t* __restrict__ blk_off,
        const int32_t* __restrict__ tok, const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_scale,
        uint8_t* __restrict__ h_fp8, float gate_softcap, float up_softcap) {
    constexpr int BM = 128, BN = 64, BK = 64;
    constexpr int kStages = DoubleBuf ? 2 : 1;
    union SmemFp8Gu {
        struct {
            uint8_t sA[kStages][BM][BK];
            uint8_t sG[kStages][BN][BK];
            uint8_t sU[kStages][BN][BK];
        } k;
        struct {
            float sA_d[BM];
            uint8_t sEpi[BM][BN];
        } e;
    };
    static_assert(sizeof(SmemFp8Gu) == (DoubleBuf ? 32768 : 16384), "SmemFp8Gu LDS budget");
    __shared__ __align__(16) SmemFp8Gu sm;

    const int by = (int) blockIdx.y;
    if (by >= blk_off[n_expert]) return;

    int lo = 0, hi = n_expert;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (blk_off[mid] <= by) lo = mid; else hi = mid;
    }
    const int e = lo;
    const int row_base = bounds[e] + (by - blk_off[e]) * BM;
    const int valid_rows = min(BM, bounds[e + 1] - row_base);
    if (valid_rows <= 0) return;

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int wm = warp >> 1, wn = warp & 1;
    const int n0 = (int) blockIdx.x * BN;
    if (n0 >= F) return;
    const uint8_t* blob = base + (size_t) e * stride;
    const int n_k64 = E >> 6;
    const bool has_hi_rows = __builtin_amdgcn_readfirstlane(valid_rows > 64) != 0;

    const int ra0 = tid >> 2, ra1 = 64 + ra0, k16 = tid & 3;
    const bool ra0_ok = ra0 < valid_rows, ra1_ok = ra1 < valid_rows;
    const int tk0 = ra0_ok ? (tok ? tok[row_base + ra0] : (row_base + ra0)) : 0;
    const int tk1 = ra1_ok ? (tok ? tok[row_base + ra1] : (row_base + ra1)) : 0;
    const uint8_t* x_ptr0 = x_fp8 + (size_t) tk0 * E + k16 * 16;
    const uint8_t* x_ptr1 = x_fp8 + (size_t) tk1 * E + k16 * 16;
    const int sc_a0_0 = swz8_b8_cf(ra0, k16 * 2 + 0), sc_a0_1 = swz8_b8_cf(ra0, k16 * 2 + 1);

    const uint8_t* g_ptr = blob + (size_t) (n0 + ra0) * E + k16 * 16;
    const uint8_t* u_ptr = g_ptr + up_off;

    auto stage_to = [&](int st, const uint4& va0, const uint4& va1, const uint4& vg, const uint4& vu) {
        *reinterpret_cast<uint2*>(&sm.k.sA[st][ra0][sc_a0_0]) = make_uint2(va0.x, va0.y);
        *reinterpret_cast<uint2*>(&sm.k.sA[st][ra0][sc_a0_1]) = make_uint2(va0.z, va0.w);
        if (has_hi_rows) {
            *reinterpret_cast<uint2*>(&sm.k.sA[st][ra1][sc_a0_0]) = make_uint2(va1.x, va1.y);
            *reinterpret_cast<uint2*>(&sm.k.sA[st][ra1][sc_a0_1]) = make_uint2(va1.z, va1.w);
        }
        *reinterpret_cast<uint2*>(&sm.k.sG[st][ra0][sc_a0_0]) = make_uint2(vg.x, vg.y);
        *reinterpret_cast<uint2*>(&sm.k.sG[st][ra0][sc_a0_1]) = make_uint2(vg.z, vg.w);
        *reinterpret_cast<uint2*>(&sm.k.sU[st][ra0][sc_a0_0]) = make_uint2(vu.x, vu.y);
        *reinterpret_cast<uint2*>(&sm.k.sU[st][ra0][sc_a0_1]) = make_uint2(vu.z, vu.w);
    };

    {
        const uint4 va0 = ra0_ok ? *reinterpret_cast<const uint4*>(x_ptr0) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 va1 = (has_hi_rows && ra1_ok) ? *reinterpret_cast<const uint4*>(x_ptr1) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 vg0 = *reinterpret_cast<const uint4*>(g_ptr);
        const uint4 vu0 = *reinterpret_cast<const uint4*>(u_ptr);
        stage_to(0, va0, va1, vg0, vu0);
    }
    lds_barrier();

    f32x8_t g[2][2] = {}, u[2][2] = {};
    const int rW0 = wn * 32 + l16, rW1 = rW0 + 16;
    const int rA0 = wm * 32 + l16, rA1 = rA0 + 16;
    const bool has_m0 = wm * 32 < valid_rows;

#pragma unroll 1
    for (int k64 = 0; k64 < n_k64; ++k64) {
        const int cur = DoubleBuf ? (k64 & 1) : 0;
        const bool has_next = __builtin_amdgcn_readfirstlane((k64 + 1) < n_k64) != 0;
        uint4 pa0, pa1, pg, pu;
        if (has_next) {
            const size_t nk0 = (size_t) (k64 + 1) << 6;
            pa0 = ra0_ok ? *reinterpret_cast<const uint4*>(x_ptr0 + nk0) : make_uint4(0u, 0u, 0u, 0u);
            pa1 = (has_hi_rows && ra1_ok) ? *reinterpret_cast<const uint4*>(x_ptr1 + nk0) : make_uint4(0u, 0u, 0u, 0u);
            pg = *reinterpret_cast<const uint4*>(g_ptr + nk0);
            pu = *reinterpret_cast<const uint4*>(u_ptr + nk0);
            __builtin_amdgcn_sched_barrier(0);
        }
        if (has_m0) {
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const i32x2_t a0 = load_lds_fp8x8_cf(sm.k.sA[cur][rA0], rA0, sb, hi_l);
                const i32x2_t a1 = load_lds_fp8x8_cf(sm.k.sA[cur][rA1], rA1, sb, hi_l);
                const i32x2_t bg0 = load_lds_fp8x8_cf(sm.k.sG[cur][rW0], rW0, sb, hi_l);
                const i32x2_t bu0 = load_lds_fp8x8_cf(sm.k.sU[cur][rW0], rW0, sb, hi_l);
                g[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bg0, g[0][0]);
                u[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bu0, u[0][0]);
                g[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bg0, g[1][0]);
                u[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bu0, u[1][0]);
                const i32x2_t bg1 = load_lds_fp8x8_cf(sm.k.sG[cur][rW1], rW1, sb, hi_l);
                const i32x2_t bu1 = load_lds_fp8x8_cf(sm.k.sU[cur][rW1], rW1, sb, hi_l);
                g[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bg1, g[0][1]);
                u[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bu1, u[0][1]);
                g[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bg1, g[1][1]);
                u[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bu1, u[1][1]);
                if constexpr (!DoubleBuf) __builtin_amdgcn_sched_barrier(0);
            }
        }
        if (has_next) {
            if constexpr (!DoubleBuf) lds_barrier();
            stage_to(DoubleBuf ? (cur ^ 1) : 0, pa0, pa1, pg, pu);
            lds_barrier();
        }
    }

    lds_barrier();
    if (tid < BM) {
        const bool ok = tid < valid_rows;
        const int tk = ok ? (tok ? tok[row_base + tid] : (row_base + tid)) : 0;
        sm.e.sA_d[tid] = ok ? x_scale[tk] : 0.0f;
    }
    lds_barrier();

    const float inv_gc = 1.0f / gate_softcap;
    const float inv_uc = 1.0f / up_softcap;
    const float out_scale = gate_softcap * up_softcap * 4.0f;
    const int cn0 = wn * 32 + l16, cn1 = cn0 + 16;
    constexpr float kWInvScale = 1.0f / 16.0f;
    if (has_m0) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int rm = wm * 32 + mi * 16 + hi_l * 8 + q;
                if (rm < valid_rows) {
                    const float xd = sm.e.sA_d[rm] * kWInvScale;
                    const float gv0 = g[mi][0][q] * xd, uv0 = u[mi][0][q] * xd;
                    const float gv1 = g[mi][1][q] * xd, uv1 = u[mi][1][q] * xd;
                    const float hv0 = (fast_tanhf(gv0 * inv_gc) * __builtin_amdgcn_rcpf(1.0f + __expf(-gv0))) *
                                      (fast_tanhf(uv0 * inv_uc) * out_scale);
                    const float hv1 = (fast_tanhf(gv1 * inv_gc) * __builtin_amdgcn_rcpf(1.0f + __expf(-gv1))) *
                                      (fast_tanhf(uv1 * inv_uc) * out_scale);
                    const uint32_t pf = __builtin_amdgcn_cvt_pk_fp8_f32(hv0, hv1, 0u, false);
                    sm.e.sEpi[rm][cn0] = static_cast<uint8_t>(pf & 0xFFu);
                    sm.e.sEpi[rm][cn1] = static_cast<uint8_t>((pf >> 8) & 0xFFu);
                }
            }
        }
    }
    lds_barrier();

    const int er0 = tid >> 2, ec16 = (tid & 3) * 16;
    if (er0 < valid_rows) {
        *reinterpret_cast<uint4*>(h_fp8 + (size_t) (row_base + er0) * F + n0 + ec16) =
            *reinterpret_cast<const uint4*>(&sm.e.sEpi[er0][ec16]);
    }
    const int er1 = er0 + 64;
    if (er1 < valid_rows) {
        *reinterpret_cast<uint4*>(h_fp8 + (size_t) (row_base + er1) * F + n0 + ec16) =
            *reinterpret_cast<const uint4*>(&sm.e.sEpi[er1][ec16]);
    }
}

template <bool OutFp16, bool DoubleBuf>
__global__ void __launch_bounds__(256, DoubleBuf ? 8 : 12) fp8_moe_down_kernel(
        const uint8_t* __restrict__ base, size_t stride, size_t down_off,
        int n_expert, int E, int F,
        const int32_t* __restrict__ bounds, const int32_t* __restrict__ blk_off,
        const int32_t* __restrict__ dst_ids, const uint8_t* __restrict__ h_fp8,
        float* __restrict__ out, uint16_t* __restrict__ out_fp16) {
    constexpr int BM = 128, BN = 128, BK = 64;
    constexpr int kStages = DoubleBuf ? 2 : 1;
    constexpr int kEpiRows = DoubleBuf ? 128 : 64;
    union SmemFp8Down {
        struct {
            uint8_t sA[kStages][BM][BK];
            uint8_t sW[kStages][BN][BK];
        } k;
        uint16_t sEpi[kEpiRows][BN];
    };
    static_assert(sizeof(SmemFp8Down) == (DoubleBuf ? 32768 : 16384), "SmemFp8Down LDS budget");
    __shared__ __align__(16) SmemFp8Down sm;

    const int by = (int) blockIdx.y;
    if (by >= blk_off[n_expert]) return;

    int lo = 0, hi = n_expert;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (blk_off[mid] <= by) lo = mid; else hi = mid;
    }
    const int e = lo;
    const int row_base = bounds[e] + (by - blk_off[e]) * BM;
    const int valid_rows = min(BM, bounds[e + 1] - row_base);
    if (valid_rows <= 0) return;

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int wm = warp >> 1, wn = warp & 1;
    const int n0 = (int) blockIdx.x * BN;
    if (n0 >= E) return;
    const uint8_t* w_down_base = base + (size_t) e * stride + down_off;
    const int n_k64 = F >> 6;
    const bool has_hi_rows = __builtin_amdgcn_readfirstlane(valid_rows > 64) != 0;

    const int ra0 = tid >> 2, ra1 = 64 + ra0, k16 = tid & 3;
    const bool ra0_ok = ra0 < valid_rows, ra1_ok = ra1 < valid_rows;
    const int r_safe0 = ra0_ok ? (row_base + ra0) : 0;
    const int r_safe1 = ra1_ok ? (row_base + ra1) : 0;
    const uint8_t* h_ptr0 = h_fp8 + (size_t) r_safe0 * F + k16 * 16;
    const uint8_t* h_ptr1 = h_fp8 + (size_t) r_safe1 * F + k16 * 16;
    const int sc_a0_0 = swz8_b8_cf(ra0, k16 * 2 + 0), sc_a0_1 = swz8_b8_cf(ra0, k16 * 2 + 1);

    const bool n1_ok = __builtin_amdgcn_readfirstlane((n0 + 64) < E) != 0;
    const uint8_t* w_ptr0 = w_down_base + (size_t) (n0 + ra0) * F + k16 * 16;
    const uint8_t* w_ptr1 = w_down_base + (size_t) (n0 + (n1_ok ? ra1 : ra0)) * F + k16 * 16;

    auto stage_to = [&](int st, const uint4& va0, const uint4& va1, const uint4& vw0, const uint4& vw1) {
        *reinterpret_cast<uint2*>(&sm.k.sA[st][ra0][sc_a0_0]) = make_uint2(va0.x, va0.y);
        *reinterpret_cast<uint2*>(&sm.k.sA[st][ra0][sc_a0_1]) = make_uint2(va0.z, va0.w);
        if (has_hi_rows) {
            *reinterpret_cast<uint2*>(&sm.k.sA[st][ra1][sc_a0_0]) = make_uint2(va1.x, va1.y);
            *reinterpret_cast<uint2*>(&sm.k.sA[st][ra1][sc_a0_1]) = make_uint2(va1.z, va1.w);
        }
        *reinterpret_cast<uint2*>(&sm.k.sW[st][ra0][sc_a0_0]) = make_uint2(vw0.x, vw0.y);
        *reinterpret_cast<uint2*>(&sm.k.sW[st][ra0][sc_a0_1]) = make_uint2(vw0.z, vw0.w);
        *reinterpret_cast<uint2*>(&sm.k.sW[st][ra1][sc_a0_0]) = make_uint2(vw1.x, vw1.y);
        *reinterpret_cast<uint2*>(&sm.k.sW[st][ra1][sc_a0_1]) = make_uint2(vw1.z, vw1.w);
    };

    {
        const uint4 va0 = ra0_ok ? *reinterpret_cast<const uint4*>(h_ptr0) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 va1 = (has_hi_rows && ra1_ok) ? *reinterpret_cast<const uint4*>(h_ptr1) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 vw0 = *reinterpret_cast<const uint4*>(w_ptr0);
        const uint4 vw1 = n1_ok ? *reinterpret_cast<const uint4*>(w_ptr1) : make_uint4(0u, 0u, 0u, 0u);
        stage_to(0, va0, va1, vw0, vw1);
    }
    lds_barrier();

    f32x8_t c[2][4] = {};
    const int rW0 = wn * 64 + l16;
    const int rA0 = wm * 32 + l16, rA1 = rA0 + 16;
    const bool has_m0 = wm * 32 < valid_rows;

#pragma unroll 1
    for (int k64 = 0; k64 < n_k64; ++k64) {
        const int cur = DoubleBuf ? (k64 & 1) : 0;
        const bool has_next = __builtin_amdgcn_readfirstlane((k64 + 1) < n_k64) != 0;
        uint4 pa0, pa1, pw0, pw1;
        if (has_next) {
            const size_t nk0 = (size_t) (k64 + 1) << 6;
            pa0 = ra0_ok ? *reinterpret_cast<const uint4*>(h_ptr0 + nk0) : make_uint4(0u, 0u, 0u, 0u);
            pa1 = (has_hi_rows && ra1_ok) ? *reinterpret_cast<const uint4*>(h_ptr1 + nk0) : make_uint4(0u, 0u, 0u, 0u);
            pw0 = *reinterpret_cast<const uint4*>(w_ptr0 + nk0);
            pw1 = n1_ok ? *reinterpret_cast<const uint4*>(w_ptr1 + nk0) : make_uint4(0u, 0u, 0u, 0u);
            __builtin_amdgcn_sched_barrier(0);
        }
        if (has_m0) {
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const i32x2_t a0 = load_lds_fp8x8_cf(sm.k.sA[cur][rA0], rA0, sb, hi_l);
                const i32x2_t a1 = load_lds_fp8x8_cf(sm.k.sA[cur][rA1], rA1, sb, hi_l);
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int rw = rW0 + ni * 16;
                    const i32x2_t b = load_lds_fp8x8_cf(sm.k.sW[cur][rw], rw, sb, hi_l);
                    c[0][ni] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b, c[0][ni]);
                    c[1][ni] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b, c[1][ni]);
                }
                if constexpr (!DoubleBuf) __builtin_amdgcn_sched_barrier(0);
            }
        }
        if (has_next) {
            if constexpr (!DoubleBuf) lds_barrier();
            stage_to(DoubleBuf ? (cur ^ 1) : 0, pa0, pa1, pw0, pw1);
            lds_barrier();
        }
    }

    constexpr float kDownScale = 1.0f / 64.0f;
    if constexpr (OutFp16) {
        const int cn0 = wn * 64 + l16, cn1 = cn0 + 16, cn2 = cn0 + 32, cn3 = cn0 + 48;
        const int ec8 = (tid & 15) * 8;
        const int r_lane = tid >> 4;
        if constexpr (DoubleBuf) {
            lds_barrier();
            if (has_m0) {
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const int rm = wm * 32 + mi * 16 + hi_l * 8 + q;
                        if (rm < valid_rows) {
                            sm.sEpi[rm][cn0] = f32_to_fp16_clamped(c[mi][0][q] * kDownScale);
                            sm.sEpi[rm][cn1] = f32_to_fp16_clamped(c[mi][1][q] * kDownScale);
                            sm.sEpi[rm][cn2] = f32_to_fp16_clamped(c[mi][2][q] * kDownScale);
                            sm.sEpi[rm][cn3] = f32_to_fp16_clamped(c[mi][3][q] * kDownScale);
                        }
                    }
                }
            }
            lds_barrier();
            if (n0 + ec8 < E) {
                for (int r0 = r_lane; r0 < valid_rows; r0 += 16) {
                    const int dr = dst_ids ? dst_ids[row_base + r0] : (row_base + r0);
                    *reinterpret_cast<uint4*>(out_fp16 + (size_t) dr * E + n0 + ec8) =
                        *reinterpret_cast<const uint4*>(&sm.sEpi[r0][ec8]);
                }
            }
        } else {
            lds_barrier();
            if (has_m0 && wm < 2) {
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const int rm = wm * 32 + mi * 16 + hi_l * 8 + q;
                        if (rm < valid_rows) {
                            sm.sEpi[rm][cn0] = f32_to_fp16_clamped(c[mi][0][q] * kDownScale);
                            sm.sEpi[rm][cn1] = f32_to_fp16_clamped(c[mi][1][q] * kDownScale);
                            sm.sEpi[rm][cn2] = f32_to_fp16_clamped(c[mi][2][q] * kDownScale);
                            sm.sEpi[rm][cn3] = f32_to_fp16_clamped(c[mi][3][q] * kDownScale);
                        }
                    }
                }
            }
            lds_barrier();
            const int top_rows = min(64, valid_rows);
            if (n0 + ec8 < E) {
                for (int r0 = r_lane; r0 < top_rows; r0 += 16) {
                    const int dr = dst_ids ? dst_ids[row_base + r0] : (row_base + r0);
                    *reinterpret_cast<uint4*>(out_fp16 + (size_t) dr * E + n0 + ec8) =
                        *reinterpret_cast<const uint4*>(&sm.sEpi[r0][ec8]);
                }
            }
            if (has_hi_rows) {
                lds_barrier();
                if (has_m0 && wm >= 2) {
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                        for (int q = 0; q < 8; ++q) {
                            const int rm = wm * 32 + mi * 16 + hi_l * 8 + q;
                            if (rm < valid_rows) {
                                sm.sEpi[rm - 64][cn0] = f32_to_fp16_clamped(c[mi][0][q] * kDownScale);
                                sm.sEpi[rm - 64][cn1] = f32_to_fp16_clamped(c[mi][1][q] * kDownScale);
                                sm.sEpi[rm - 64][cn2] = f32_to_fp16_clamped(c[mi][2][q] * kDownScale);
                                sm.sEpi[rm - 64][cn3] = f32_to_fp16_clamped(c[mi][3][q] * kDownScale);
                            }
                        }
                    }
                }
                lds_barrier();
                const int bot_rows = valid_rows - 64;
                if (n0 + ec8 < E) {
                    for (int r0 = r_lane; r0 < bot_rows; r0 += 16) {
                        const int dr = dst_ids ? dst_ids[row_base + 64 + r0] : (row_base + 64 + r0);
                        *reinterpret_cast<uint4*>(out_fp16 + (size_t) dr * E + n0 + ec8) =
                            *reinterpret_cast<const uint4*>(&sm.sEpi[r0][ec8]);
                    }
                }
            }
        }
        return;
    }

    const int gn0 = n0 + wn * 64 + l16, gn1 = gn0 + 16, gn2 = gn0 + 32, gn3 = gn0 + 48;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int rm = wm * 32 + mi * 16 + hi_l * 8 + q;
            if (rm < valid_rows) {
                const int dr = dst_ids ? dst_ids[row_base + rm] : (row_base + rm);
                float* yr = out + (size_t) dr * E;
                if (gn0 < E) yr[gn0] = c[mi][0][q] * kDownScale;
                if (gn1 < E) yr[gn1] = c[mi][1][q] * kDownScale;
                if (gn2 < E) yr[gn2] = c[mi][2][q] * kDownScale;
                if (gn3 < E) yr[gn3] = c[mi][3][q] * kDownScale;
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) q8_0_moe_gu_swiglu_fp8_kernel(
        const uint8_t* __restrict__ base, size_t stride, size_t up_off,
        int n_expert, int E, int F,
        const int32_t* __restrict__ bounds, const int32_t* __restrict__ blk_off,
        const int32_t* __restrict__ tok, const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_scale,
        uint8_t* __restrict__ h_fp8, float gate_softcap, float up_softcap) {
    constexpr int BM = 128, BN = 64, BK = 64;
    union SmemQ8Gu {
        struct {
            uint8_t sA[2][BM][BK];
            uint8_t sG[2][BN][BK];
            uint8_t sU[2][BN][BK];
        } k;
        struct {
            float sA_d[BM];
            uint8_t sEpi[BM][BN];
        } e;
    };
    static_assert(sizeof(SmemQ8Gu) == 32768, "SmemQ8Gu fits 2 CTAs/CU");
    __shared__ __align__(16) SmemQ8Gu sm;

    const int by = (int) blockIdx.y;
    if (by >= blk_off[n_expert]) return;

    int lo = 0, hi = n_expert;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (blk_off[mid] <= by) lo = mid; else hi = mid;
    }
    const int e = lo;
    const int row_base = bounds[e] + (by - blk_off[e]) * BM;
    const int valid_rows = min(BM, bounds[e + 1] - row_base);
    if (valid_rows <= 0) return;

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int wm = warp >> 1, wn = warp & 1;   // 4 warps M (32), 2 warps N (32)
    const int n0 = (int) blockIdx.x * BN;
    const uint8_t* blob = base + (size_t) e * stride;
    const int n_k64 = E >> 6;
    const size_t gu_row = (size_t) (E >> 5) * 34;

    const int ra0 = tid >> 2, ra1 = 64 + ra0, k16 = tid & 3;
    const bool ra0_ok = ra0 < valid_rows, ra1_ok = ra1 < valid_rows;
    const int tk0 = ra0_ok ? (tok ? tok[row_base + ra0] : (row_base + ra0)) : 0;
    const int tk1 = ra1_ok ? (tok ? tok[row_base + ra1] : (row_base + ra1)) : 0;
    const uint8_t* x_ptr0 = x_fp8 + (size_t) tk0 * E + k16 * 16;
    const uint8_t* x_ptr1 = x_fp8 + (size_t) tk1 * E + k16 * 16;
    const int sc_a0_0 = swz8_b8_cf(ra0, k16 * 2 + 0), sc_a0_1 = swz8_b8_cf(ra0, k16 * 2 + 1);
    const int sc_a1_0 = swz8_b8_cf(ra1, k16 * 2 + 0), sc_a1_1 = swz8_b8_cf(ra1, k16 * 2 + 1);

    const int is_up = tid >> 7, rr_w = (tid & 127) >> 1, b32 = tid & 1;
    const bool nw_ok = (n0 + rr_w) < F;
    const uint8_t* w_ptr = blob + (is_up ? up_off : 0) + (size_t) (n0 + rr_w) * gu_row;
    const int cw0 = swz8_b8_cf(rr_w, b32 * 4 + 0), cw1 = swz8_b8_cf(rr_w, b32 * 4 + 1),
              cw2 = swz8_b8_cf(rr_w, b32 * 4 + 2), cw3 = swz8_b8_cf(rr_w, b32 * 4 + 3);

    auto stage_to = [&](int st, const uint4& va0, const uint4& va1, const RawQ8Fast& rw) {
        *reinterpret_cast<uint2*>(&sm.k.sA[st][ra0][sc_a0_0]) = make_uint2(va0.x, va0.y);
        *reinterpret_cast<uint2*>(&sm.k.sA[st][ra0][sc_a0_1]) = make_uint2(va0.z, va0.w);
        *reinterpret_cast<uint2*>(&sm.k.sA[st][ra1][sc_a1_0]) = make_uint2(va1.x, va1.y);
        *reinterpret_cast<uint2*>(&sm.k.sA[st][ra1][sc_a1_1]) = make_uint2(va1.z, va1.w);
        const Fp8x32Pack w_out =
            nw_ok ? decode_q8_32_to_fp8x32(rw, 16.0f)
                  : Fp8x32Pack{make_uint2(0u, 0u), make_uint2(0u, 0u), make_uint2(0u, 0u), make_uint2(0u, 0u)};
        if (is_up == 0) {
            *reinterpret_cast<uint2*>(&sm.k.sG[st][rr_w][cw0]) = w_out.x0;
            *reinterpret_cast<uint2*>(&sm.k.sG[st][rr_w][cw1]) = w_out.x1;
            *reinterpret_cast<uint2*>(&sm.k.sG[st][rr_w][cw2]) = w_out.x2;
            *reinterpret_cast<uint2*>(&sm.k.sG[st][rr_w][cw3]) = w_out.x3;
        } else {
            *reinterpret_cast<uint2*>(&sm.k.sU[st][rr_w][cw0]) = w_out.x0;
            *reinterpret_cast<uint2*>(&sm.k.sU[st][rr_w][cw1]) = w_out.x1;
            *reinterpret_cast<uint2*>(&sm.k.sU[st][rr_w][cw2]) = w_out.x2;
            *reinterpret_cast<uint2*>(&sm.k.sU[st][rr_w][cw3]) = w_out.x3;
        }
    };

    {
        const uint4 va0 = ra0_ok ? *reinterpret_cast<const uint4*>(x_ptr0) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 va1 = ra1_ok ? *reinterpret_cast<const uint4*>(x_ptr1) : make_uint4(0u, 0u, 0u, 0u);
        const RawQ8Fast rw0 =
            nw_ok ? load_q8_half_pair(w_ptr, b32)
                  : RawQ8Fast{0u, make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
        stage_to(0, va0, va1, rw0);
    }
    lds_barrier();

    f32x8_t g[2][2] = {}, u[2][2] = {};
    const int rW0 = wn * 32 + l16, rW1 = rW0 + 16;
    const int rA0 = wm * 32 + l16, rA1 = rA0 + 16;
    const bool has_m0 = wm * 32 < valid_rows;

#pragma unroll 1
    for (int k64 = 0; k64 < n_k64; ++k64) {
        const int cur = k64 & 1;
        const bool has_next = (k64 + 1) < n_k64;
        uint4 pa0, pa1;
        RawQ8Fast rw_n;
        if (has_next) {
            const int nk64 = k64 + 1;
            const int nk0 = nk64 << 6;
            pa0 = ra0_ok ? *reinterpret_cast<const uint4*>(x_ptr0 + nk0) : make_uint4(0u, 0u, 0u, 0u);
            pa1 = ra1_ok ? *reinterpret_cast<const uint4*>(x_ptr1 + nk0) : make_uint4(0u, 0u, 0u, 0u);
            rw_n = nw_ok ? load_q8_half_pair(w_ptr + (size_t) nk64 * 68, b32)
                         : RawQ8Fast{0u, make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
        }
        if (has_m0) {
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const i32x2_t a0 = load_lds_fp8x8_cf(sm.k.sA[cur][rA0], rA0, sb, hi_l);
                const i32x2_t a1 = load_lds_fp8x8_cf(sm.k.sA[cur][rA1], rA1, sb, hi_l);
                const i32x2_t bg0 = load_lds_fp8x8_cf(sm.k.sG[cur][rW0], rW0, sb, hi_l);
                const i32x2_t bu0 = load_lds_fp8x8_cf(sm.k.sU[cur][rW0], rW0, sb, hi_l);
                g[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bg0, g[0][0]);
                u[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bu0, u[0][0]);
                g[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bg0, g[1][0]);
                u[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bu0, u[1][0]);
                const i32x2_t bg1 = load_lds_fp8x8_cf(sm.k.sG[cur][rW1], rW1, sb, hi_l);
                const i32x2_t bu1 = load_lds_fp8x8_cf(sm.k.sU[cur][rW1], rW1, sb, hi_l);
                g[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bg1, g[0][1]);
                u[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bu1, u[0][1]);
                g[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bg1, g[1][1]);
                u[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bu1, u[1][1]);
            }
        }
        if (has_next) {
            stage_to(cur ^ 1, pa0, pa1, rw_n);
            lds_barrier();
        }
    }

    lds_barrier();
    if (tid < BM) {
        const bool ok = tid < valid_rows;
        const int tk = ok ? (tok ? tok[row_base + tid] : (row_base + tid)) : 0;
        sm.e.sA_d[tid] = ok ? x_scale[tk] : 0.0f;
    }
    lds_barrier();

    const float inv_gc = 1.0f / gate_softcap;
    const float inv_uc = 1.0f / up_softcap;
    const int cn0 = wn * 32 + l16, cn1 = cn0 + 16;
    constexpr float kWInvScale = 1.0f / 16.0f;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int rm = wm * 32 + mi * 16 + hi_l * 8 + q;
            if (rm < valid_rows) {
                const float xd = sm.e.sA_d[rm] * kWInvScale;
                auto act_fp8 = [&](float gr, float ur) -> uint8_t {
                    const float gv = gr * xd, uv = ur * xd;
                    const float hv = (gate_softcap * fast_tanhf(gv * inv_gc)) * __builtin_amdgcn_rcpf(1.0f + __expf(-gv)) *
                                     (up_softcap * fast_tanhf(uv * inv_uc));
                    const uint32_t pf = __builtin_amdgcn_cvt_pk_fp8_f32(hv * 4.0f, 0.0f, 0u, false);
                    return static_cast<uint8_t>(pf & 0xFFu);
                };
                sm.e.sEpi[rm][cn0] = act_fp8(g[mi][0][q], u[mi][0][q]);
                sm.e.sEpi[rm][cn1] = act_fp8(g[mi][1][q], u[mi][1][q]);
            }
        }
    }
    lds_barrier();

    const int er0 = tid >> 2, ec16 = (tid & 3) * 16;
    if (er0 < valid_rows) {
        *reinterpret_cast<uint4*>(h_fp8 + (size_t) (row_base + er0) * F + n0 + ec16) =
            *reinterpret_cast<const uint4*>(&sm.e.sEpi[er0][ec16]);
    }
    const int er1 = er0 + 64;
    if (er1 < valid_rows) {
        *reinterpret_cast<uint4*>(h_fp8 + (size_t) (row_base + er1) * F + n0 + ec16) =
            *reinterpret_cast<const uint4*>(&sm.e.sEpi[er1][ec16]);
    }
}

template <bool OutFp16>
__global__ void __launch_bounds__(256, 2) q8_0_moe_down_fp8_kernel(
        const uint8_t* __restrict__ base, size_t stride, size_t down_off,
        int n_expert, int E, int F,
        const int32_t* __restrict__ bounds, const int32_t* __restrict__ blk_off,
        const int32_t* __restrict__ dst_ids, const uint8_t* __restrict__ h_fp8,
        float* __restrict__ out, uint16_t* __restrict__ out_fp16) {
    constexpr int BM = 128, BN = 128, BK = 64;
    union SmemQ8Down {
        struct {
            uint8_t sA[2][BM][BK];
            uint8_t sW[2][BN][BK];
        } k;
        uint16_t sEpi[BM][BN];
    };
    static_assert(sizeof(SmemQ8Down) == 32768, "SmemQ8Down fits 2 CTAs/CU");
    __shared__ __align__(16) SmemQ8Down sm;

    const int by = (int) blockIdx.y;
    if (by >= blk_off[n_expert]) return;

    int lo = 0, hi = n_expert;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (blk_off[mid] <= by) lo = mid; else hi = mid;
    }
    const int e = lo;
    const int row_base = bounds[e] + (by - blk_off[e]) * BM;
    const int valid_rows = min(BM, bounds[e + 1] - row_base);
    if (valid_rows <= 0) return;

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int wm = warp >> 1, wn = warp & 1;   // 4 warps M (32), 2 warps N (64)
    const int n0 = (int) blockIdx.x * BN;
    const uint8_t* w_down_base = base + (size_t) e * stride + down_off;
    const int n_k64 = F >> 6;
    const size_t d_row = (size_t) (F >> 5) * 34;

    const int ra0 = tid >> 2, ra1 = 64 + ra0, k16 = tid & 3;
    const bool ra0_ok = ra0 < valid_rows, ra1_ok = ra1 < valid_rows;
    const uint8_t* h_ptr0 = h_fp8 + (size_t) (row_base + ra0) * F + k16 * 16;
    const uint8_t* h_ptr1 = h_fp8 + (size_t) (row_base + ra1) * F + k16 * 16;
    const int sc_a0_0 = swz8_b8_cf(ra0, k16 * 2 + 0), sc_a0_1 = swz8_b8_cf(ra0, k16 * 2 + 1);
    const int sc_a1_0 = swz8_b8_cf(ra1, k16 * 2 + 0), sc_a1_1 = swz8_b8_cf(ra1, k16 * 2 + 1);

    const int rr_w = tid >> 1, b32 = tid & 1;
    const bool nw_ok = (n0 + rr_w) < E;
    const uint8_t* w_ptr = w_down_base + (size_t) (n0 + rr_w) * d_row;
    const int cw0 = swz8_b8_cf(rr_w, b32 * 4 + 0), cw1 = swz8_b8_cf(rr_w, b32 * 4 + 1),
              cw2 = swz8_b8_cf(rr_w, b32 * 4 + 2), cw3 = swz8_b8_cf(rr_w, b32 * 4 + 3);

    auto stage_to = [&](int st, const uint4& va0, const uint4& va1, const RawQ8Fast& rw) {
        *reinterpret_cast<uint2*>(&sm.k.sA[st][ra0][sc_a0_0]) = make_uint2(va0.x, va0.y);
        *reinterpret_cast<uint2*>(&sm.k.sA[st][ra0][sc_a0_1]) = make_uint2(va0.z, va0.w);
        *reinterpret_cast<uint2*>(&sm.k.sA[st][ra1][sc_a1_0]) = make_uint2(va1.x, va1.y);
        *reinterpret_cast<uint2*>(&sm.k.sA[st][ra1][sc_a1_1]) = make_uint2(va1.z, va1.w);
        const Fp8x32Pack w_out =
            nw_ok ? decode_q8_32_to_fp8x32(rw, 16.0f)
                  : Fp8x32Pack{make_uint2(0u, 0u), make_uint2(0u, 0u), make_uint2(0u, 0u), make_uint2(0u, 0u)};
        *reinterpret_cast<uint2*>(&sm.k.sW[st][rr_w][cw0]) = w_out.x0;
        *reinterpret_cast<uint2*>(&sm.k.sW[st][rr_w][cw1]) = w_out.x1;
        *reinterpret_cast<uint2*>(&sm.k.sW[st][rr_w][cw2]) = w_out.x2;
        *reinterpret_cast<uint2*>(&sm.k.sW[st][rr_w][cw3]) = w_out.x3;
    };

    {
        const uint4 va0 = ra0_ok ? *reinterpret_cast<const uint4*>(h_ptr0) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 va1 = ra1_ok ? *reinterpret_cast<const uint4*>(h_ptr1) : make_uint4(0u, 0u, 0u, 0u);
        const RawQ8Fast rw0 =
            nw_ok ? load_q8_half_pair(w_ptr, b32)
                  : RawQ8Fast{0u, make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
        stage_to(0, va0, va1, rw0);
    }
    lds_barrier();

    f32x8_t c[2][4] = {};
    const int rW0 = wn * 64 + l16;
    const int rA0 = wm * 32 + l16, rA1 = rA0 + 16;
    const bool has_m0 = wm * 32 < valid_rows;

#pragma unroll 1
    for (int k64 = 0; k64 < n_k64; ++k64) {
        const int cur = k64 & 1;
        const bool has_next = (k64 + 1) < n_k64;
        uint4 pa0, pa1;
        RawQ8Fast rw_n;
        if (has_next) {
            const int nk64 = k64 + 1;
            const int nk0 = nk64 << 6;
            pa0 = ra0_ok ? *reinterpret_cast<const uint4*>(h_ptr0 + nk0) : make_uint4(0u, 0u, 0u, 0u);
            pa1 = ra1_ok ? *reinterpret_cast<const uint4*>(h_ptr1 + nk0) : make_uint4(0u, 0u, 0u, 0u);
            rw_n = nw_ok ? load_q8_half_pair(w_ptr + (size_t) nk64 * 68, b32)
                         : RawQ8Fast{0u, make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
        }
        if (has_m0) {
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const i32x2_t a0 = load_lds_fp8x8_cf(sm.k.sA[cur][rA0], rA0, sb, hi_l);
                const i32x2_t a1 = load_lds_fp8x8_cf(sm.k.sA[cur][rA1], rA1, sb, hi_l);
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int rw = rW0 + ni * 16;
                    const i32x2_t b = load_lds_fp8x8_cf(sm.k.sW[cur][rw], rw, sb, hi_l);
                    c[0][ni] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b, c[0][ni]);
                    c[1][ni] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b, c[1][ni]);
                }
            }
        }
        if (has_next) {
            stage_to(cur ^ 1, pa0, pa1, rw_n);
            lds_barrier();
        }
    }

    constexpr float kDownScale = 1.0f / 64.0f;
    if constexpr (OutFp16) {
        const int cn0 = wn * 64 + l16, cn1 = cn0 + 16, cn2 = cn0 + 32, cn3 = cn0 + 48;
        lds_barrier();
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int rm = wm * 32 + mi * 16 + hi_l * 8 + q;
                if (rm < valid_rows) {
                    sm.sEpi[rm][cn0] = f32_to_fp16_clamped(c[mi][0][q] * kDownScale);
                    sm.sEpi[rm][cn1] = f32_to_fp16_clamped(c[mi][1][q] * kDownScale);
                    sm.sEpi[rm][cn2] = f32_to_fp16_clamped(c[mi][2][q] * kDownScale);
                    sm.sEpi[rm][cn3] = f32_to_fp16_clamped(c[mi][3][q] * kDownScale);
                }
            }
        }
        lds_barrier();
        const int ec8 = (tid & 15) * 8;
        const int r_lane = tid >> 4;
        if (n0 + ec8 < E) {
            for (int r0 = r_lane; r0 < valid_rows; r0 += 16) {
                const int dr = dst_ids ? dst_ids[row_base + r0] : (row_base + r0);
                *reinterpret_cast<uint4*>(out_fp16 + (size_t) dr * E + n0 + ec8) =
                    *reinterpret_cast<const uint4*>(&sm.sEpi[r0][ec8]);
            }
        }
        return;
    }

    const int gn0 = n0 + wn * 64 + l16, gn1 = gn0 + 16, gn2 = gn0 + 32, gn3 = gn0 + 48;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int rm = wm * 32 + mi * 16 + hi_l * 8 + q;
            if (rm < valid_rows) {
                const int dr = dst_ids ? dst_ids[row_base + rm] : (row_base + rm);
                float* yr = out + (size_t) dr * E;
                if (gn0 < E) yr[gn0] = c[mi][0][q] * kDownScale;
                if (gn1 < E) yr[gn1] = c[mi][1][q] * kDownScale;
                if (gn2 < E) yr[gn2] = c[mi][2][q] * kDownScale;
                if (gn3 < E) yr[gn3] = c[mi][3][q] * kDownScale;
            }
        }
    }
}

}  // namespace

void q8_0_experts_to_fp8(const uint8_t* src_base, size_t src_stride, size_t src_up_off, size_t src_down_off,
                         uint8_t* dst_base, size_t dst_stride, int64_t n_expert, int64_t E, int64_t F, void* stream) {
    if (n_expert <= 0 || E <= 0 || F <= 0) return;
    if ((E % 64) != 0 || (F % 64) != 0) {
        basalt::log::error("basalt", "prefill q8 hip fp8 experts: invalid E=%lld F=%lld", (long long) E, (long long) F);
        std::exit(1);
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const size_t fe = (size_t) F * (size_t) E;
    q8_0_experts_to_fp8_mat_kernel<<<dim3(static_cast<unsigned>((F + 7) / 8), static_cast<unsigned>(n_expert)), 256, 0, s>>>(
        src_base, src_stride, 0, dst_base, dst_stride, 0, (int) n_expert, (int) F, (int) E);
    ck(cudaGetLastError(), "q8_0_experts_to_fp8_gate");
    q8_0_experts_to_fp8_mat_kernel<<<dim3(static_cast<unsigned>((F + 7) / 8), static_cast<unsigned>(n_expert)), 256, 0, s>>>(
        src_base, src_stride, src_up_off, dst_base, dst_stride, fe, (int) n_expert, (int) F, (int) E);
    ck(cudaGetLastError(), "q8_0_experts_to_fp8_up");
    q8_0_experts_to_fp8_mat_kernel<<<dim3(static_cast<unsigned>((E + 7) / 8), static_cast<unsigned>(n_expert)), 256, 0, s>>>(
        src_base, src_stride, src_down_off, dst_base, dst_stride, 2 * fe, (int) n_expert, (int) E, (int) F);
    ck(cudaGetLastError(), "q8_0_experts_to_fp8_down");
}

void run_moe_fp8(const HipQ8Moe& m, void* stream) {
    if (m.rows <= 0 || m.pairs <= 0 || m.n <= 0) return;
    if (m.n > 1024 || m.E <= 0 || m.F <= 0 || (m.E % 64) != 0 || (m.F % 64) != 0) {
        basalt::log::error("basalt", "prefill q8 hip moe fp8: invalid geometry n=%lld E=%lld F=%lld",
                           (long long) m.n, (long long) m.E, (long long) m.F);
        std::exit(1);
    }
    if (!(m.gate_softcap > 0.0f && m.up_softcap > 0.0f && m.gate_softcap * m.up_softcap <= 112.0f)) {
        run_moe(m, stream);
        return;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    hip_q8_plan_blocks128_kernel<<<1, 1024, 0, s>>>(m.bounds, (int) m.n, m.blk_off);
    ck(cudaGetLastError(), "hip_q8_plan_blocks128_fp8");

    uint8_t* x_fp8 = reinterpret_cast<uint8_t*>(m.x_fp16);
    const size_t x_scale_off = (((size_t) m.rows * m.E) + 255u) & ~static_cast<size_t>(255u);
    float* x_scale = reinterpret_cast<float*>(x_fp8 + x_scale_off);
    uint8_t* h_fp8 = reinterpret_cast<uint8_t*>(m.h_fp16);

    if (!m.x_fp8_ready) {
        quantize_f32_to_fp8_row_q8_kernel<<<static_cast<unsigned>(m.rows), 256, 0, s>>>(
            m.x, x_fp8, x_scale, (int) m.E);
        ck(cudaGetLastError(), "quantize_f32_to_fp8_row_q8");
    }

    const int64_t eff_pairs = (m.active_pairs_ub > 0 && m.active_pairs_ub < m.pairs) ? m.active_pairs_ub : m.pairs;
    const unsigned max_blocks128 = static_cast<unsigned>((eff_pairs + 127) / 128 + m.n);
    const dim3 g_gu(static_cast<unsigned>((m.F + 63) / 64), max_blocks128);
    const dim3 g_dn(static_cast<unsigned>((m.E + 127) / 128), max_blocks128);
    if (m.weights_fp8) {
        static const bool kFp8MoeSbuf = []() {
            const char* e = std::getenv("BASALT_FP8_MOE_SBUF");
            return e && e[0] == '1' && e[1] == '\0';
        }();
        auto launch_fp8_moe = [&](auto tag) {
            constexpr bool DoubleBuf = decltype(tag)::value;
            fp8_moe_gu_swiglu_kernel<DoubleBuf><<<g_gu, 256, 0, s>>>(
                m.base, m.stride, m.up_off, (int) m.n, (int) m.E, (int) m.F,
                m.bounds, m.blk_off, m.tok, x_fp8, x_scale, h_fp8, m.gate_softcap, m.up_softcap);
            ck(cudaGetLastError(), "fp8_moe_gu_swiglu");
            if (m.out_fp16 != nullptr) {
                fp8_moe_down_kernel<true, DoubleBuf><<<g_dn, 256, 0, s>>>(
                    m.base, m.stride, m.down_off, (int) m.n, (int) m.E, (int) m.F,
                    m.bounds, m.blk_off, m.dst, h_fp8, m.out, m.out_fp16);
                ck(cudaGetLastError(), "fp8_moe_down_out16");
            } else {
                fp8_moe_down_kernel<false, DoubleBuf><<<g_dn, 256, 0, s>>>(
                    m.base, m.stride, m.down_off, (int) m.n, (int) m.E, (int) m.F,
                    m.bounds, m.blk_off, m.dst, h_fp8, m.out, nullptr);
                ck(cudaGetLastError(), "fp8_moe_down");
            }
        };
        if (kFp8MoeSbuf) {
            launch_fp8_moe(std::integral_constant<bool, false>{});
        } else {
            launch_fp8_moe(std::integral_constant<bool, true>{});
        }
        return;
    }
    q8_0_moe_gu_swiglu_fp8_kernel<<<g_gu, 256, 0, s>>>(
        m.base, m.stride, m.up_off, (int) m.n, (int) m.E, (int) m.F,
        m.bounds, m.blk_off, m.tok, x_fp8, x_scale, h_fp8, m.gate_softcap, m.up_softcap);
    ck(cudaGetLastError(), "q8_0_moe_gu_swiglu_fp8");

    if (m.out_fp16 != nullptr) {
        q8_0_moe_down_fp8_kernel<true><<<g_dn, 256, 0, s>>>(
            m.base, m.stride, m.down_off, (int) m.n, (int) m.E, (int) m.F,
            m.bounds, m.blk_off, m.dst, h_fp8, m.out, m.out_fp16);
        ck(cudaGetLastError(), "q8_0_moe_down_fp8_out16");
    } else {
        q8_0_moe_down_fp8_kernel<false><<<g_dn, 256, 0, s>>>(
            m.base, m.stride, m.down_off, (int) m.n, (int) m.E, (int) m.F,
            m.bounds, m.blk_off, m.dst, h_fp8, m.out, nullptr);
        ck(cudaGetLastError(), "q8_0_moe_down_fp8");
    }
}

}  // namespace basalt::prefill::q8hip
