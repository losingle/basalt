// src/prefill/q8_0_hip.cu - Native RDNA4 (gfx1201) Magic-FP16 WMMA Q8_0 dense GEMM and fused MoE path.
// Uses aligned 4-byte loads via __builtin_amdgcn_alignbyte on paired Q8_0 blocks (68 B), exact branchless
// s8 -> FP16 magic conversion (v_perm_b32 + v_pk_add_f16 + v_pk_mul_f16), XOR-swizzled LDS, and 16x16x16 FP16 WMMA.
#include "basalt/prefill/q8_0_hip.hpp"

#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace basalt::prefill::q8hip {
namespace {

using fp16x2_t = _Float16 __attribute__((ext_vector_type(2)));
using fp16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using f32x8_t = float __attribute__((ext_vector_type(8)));

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill q8 hip: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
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
    if (ax < 0.125f) {
        const float x2 = x * x;
        return x * (1.0f - x2 * (1.0f / 3.0f - x2 * (2.0f / 15.0f)));
    }
    const float xc = fminf(ax, 9.0f);
    const float e = __expf(-2.0f * xc);
    return copysignf((1.0f - e) / (1.0f + e), x);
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

__global__ void __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)))
q8_0_gemm_fp16_128x128_kernel(
        const uint16_t* __restrict__ x_fp16, const uint8_t* __restrict__ w_q8, float* __restrict__ y,
        int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 64;
    __shared__ __align__(16) uint16_t sA[BM][BK], sW[BN][BK];

    const int m0 = (int) blockIdx.y * BM, n0 = (int) blockIdx.x * BN;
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
    const bool m_ok = (m0 + rr) < M, n_ok = (n0 + rr) < N;
    const uint16_t* x_ptr = x_fp16 + (size_t) (m0 + rr) * K;
    const uint8_t* w_ptr = w_q8 + (size_t) (n0 + rr) * w_row_bytes;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const int rA0 = wm * 64 + l16, rA1 = rA0 + 16, rA2 = rA0 + 32, rA3 = rA0 + 48;
    const int rW0 = wn * 32 + l16, rW1 = rW0 + 16;

    RawQ8Fast rw = n_ok ? load_q8_half_pair(w_ptr, b32) : RawQ8Fast{0u, zero4, zero4};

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
            *reinterpret_cast<uint4*>(&sA[rr][sc0]) = zero4;
            *reinterpret_cast<uint4*>(&sA[rr][sc1]) = zero4;
            *reinterpret_cast<uint4*>(&sA[rr][sc2]) = zero4;
            *reinterpret_cast<uint4*>(&sA[rr][sc3]) = zero4;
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
            *reinterpret_cast<uint4*>(&sW[rr][sc0]) = zero4;
            *reinterpret_cast<uint4*>(&sW[rr][sc1]) = zero4;
            *reinterpret_cast<uint4*>(&sW[rr][sc2]) = zero4;
            *reinterpret_cast<uint4*>(&sW[rr][sc3]) = zero4;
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
    auto store = [&](int m_off, f32x8_t t0, f32x8_t t1) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int gm = m0 + m_off + hi_l * 8 + q;
            if (gm < M) {
                if (gn0 < N) y[(size_t) gm * N + gn0] = t0[q];
                if (gn1 < N) y[(size_t) gm * N + gn1] = t1[q];
            }
        }
    };
    store(wm * 64 + 0, c00, c01);
    store(wm * 64 + 16, c10, c11);
    store(wm * 64 + 32, c20, c21);
    store(wm * 64 + 48, c30, c31);
}

__global__ void __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)))
q8_0_gemm_fp16_64x64_kernel(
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
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const int rA = wm * 16 + l16, rW0 = wn * 32 + l16, rW1 = rW0 + 16;

    RawQ8Fast rw = n_ok ? load_q8_half_pair(w_ptr, b32) : RawQ8Fast{0u, zero4, zero4};

    auto stage_tile = [&](int k0) {
        if (m_ok) {
            *reinterpret_cast<uint4*>(&sA[ra][sca0]) = *reinterpret_cast<const uint4*>(x_ptr + k0 + ca0 * 8);
            *reinterpret_cast<uint4*>(&sA[ra][sca1]) = *reinterpret_cast<const uint4*>(x_ptr + k0 + ca1 * 8);
        } else {
            *reinterpret_cast<uint4*>(&sA[ra][sca0]) = zero4;
            *reinterpret_cast<uint4*>(&sA[ra][sca1]) = zero4;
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
                *reinterpret_cast<uint4*>(&sW[rw_w][scw0]) = zero4;
                *reinterpret_cast<uint4*>(&sW[rw_w][scw1]) = zero4;
                *reinterpret_cast<uint4*>(&sW[rw_w][scw2]) = zero4;
                *reinterpret_cast<uint4*>(&sW[rw_w][scw3]) = zero4;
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
    __shared__ int32_t bs[1024];
    const int j = (int) threadIdx.x;
    const int cnt = j < n ? (bounds[j + 1] - bounds[j]) : 0;
    bs[j] = (cnt + 127) >> 7;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
        const int32_t v = j >= o ? bs[j - o] : 0;
        __syncthreads();
        bs[j] += v;
        __syncthreads();
    }
    if (j < n) blk_off[j + 1] = bs[j];
    if (j == 0) blk_off[0] = 0;
}

__global__ void __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)))
q8_0_moe_gu_swiglu_fp16_kernel(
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

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const int rA0 = wm * 32 + l16, rA1 = rA0 + 16;
    const int rW0 = wn * 32 + l16, rW1 = rW0 + 16;

    RawQ8Fast raw_w = nw_ok ? load_q8_half_pair(w_ptr, b32w) : RawQ8Fast{0u, zero4, zero4};

    auto stage_tile = [&](int k0) {
        if (ra_ok) {
            *reinterpret_cast<uint4*>(&sA[ra][sca0]) = *reinterpret_cast<const uint4*>(x_ptr + k0 + ca0 * 8);
            *reinterpret_cast<uint4*>(&sA[ra][sca1]) = *reinterpret_cast<const uint4*>(x_ptr + k0 + ca1 * 8);
            *reinterpret_cast<uint4*>(&sA[ra][sca2]) = *reinterpret_cast<const uint4*>(x_ptr + k0 + ca2 * 8);
            *reinterpret_cast<uint4*>(&sA[ra][sca3]) = *reinterpret_cast<const uint4*>(x_ptr + k0 + ca3 * 8);
        } else {
            *reinterpret_cast<uint4*>(&sA[ra][sca0]) = zero4;
            *reinterpret_cast<uint4*>(&sA[ra][sca1]) = zero4;
            *reinterpret_cast<uint4*>(&sA[ra][sca2]) = zero4;
            *reinterpret_cast<uint4*>(&sA[ra][sca3]) = zero4;
        }
        uint4 o0 = zero4, o1 = zero4, o2 = zero4, o3 = zero4;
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

__global__ void __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)))
q8_0_moe_down_fp16_kernel(
        const uint8_t* __restrict__ base, size_t stride, size_t down_off,
        int n_expert, int E, int F,
        const int32_t* __restrict__ bounds, const int32_t* __restrict__ blk_off,
        const int32_t* __restrict__ dst_ids, const uint16_t* __restrict__ h_fp16,
        float* __restrict__ out) {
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
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const int rA0 = wm * 64 + l16, rA1 = rA0 + 16, rA2 = rA0 + 32, rA3 = rA0 + 48;
    const int rW0 = wn * 32 + l16, rW1 = rW0 + 16;

    RawQ8Fast rw = n_ok ? load_q8_half_pair(w_ptr, b32) : RawQ8Fast{0u, zero4, zero4};

    auto stage_tile = [&](int k0) {
        if (r_ok) {
            *reinterpret_cast<uint4*>(&sA[rr][sc0]) = *reinterpret_cast<const uint4*>(h_ptr + k0 + c0 * 8);
            *reinterpret_cast<uint4*>(&sA[rr][sc1]) = *reinterpret_cast<const uint4*>(h_ptr + k0 + c1 * 8);
            *reinterpret_cast<uint4*>(&sA[rr][sc2]) = *reinterpret_cast<const uint4*>(h_ptr + k0 + c2 * 8);
            *reinterpret_cast<uint4*>(&sA[rr][sc3]) = *reinterpret_cast<const uint4*>(h_ptr + k0 + c3 * 8);
        } else {
            *reinterpret_cast<uint4*>(&sA[rr][sc0]) = zero4;
            *reinterpret_cast<uint4*>(&sA[rr][sc1]) = zero4;
            *reinterpret_cast<uint4*>(&sA[rr][sc2]) = zero4;
            *reinterpret_cast<uint4*>(&sA[rr][sc3]) = zero4;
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
            *reinterpret_cast<uint4*>(&sW[rr][sc0]) = zero4;
            *reinterpret_cast<uint4*>(&sW[rr][sc1]) = zero4;
            *reinterpret_cast<uint4*>(&sW[rr][sc2]) = zero4;
            *reinterpret_cast<uint4*>(&sW[rr][sc3]) = zero4;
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
                if (gn0 < E) out[(size_t) dr * E + gn0] = t0[q];
                if (gn1 < E) out[(size_t) dr * E + gn1] = t1[q];
            }
        }
    };
    store_tile(wm * 64 + 0, c00, c01);
    store_tile(wm * 64 + 16, c10, c11);
    store_tile(wm * 64 + 32, c20, c21);
    store_tile(wm * 64 + 48, c30, c31);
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
        q8_0_gemm_fp16_128x128_kernel<<<g, 256, 0, s>>>(x_fp16, w_q8_0, y, (int) M, (int) N, (int) K);
        ck(cudaGetLastError(), "q8_0_gemm_fp16_128x128");
    }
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

    f32_to_fp16(m.x, m.x_fp16, m.rows * m.E, stream);

    const unsigned max_blocks128 = static_cast<unsigned>((m.pairs + 127) / 128 + m.n);
    const dim3 g_gu(static_cast<unsigned>((m.F + 63) / 64), max_blocks128);
    q8_0_moe_gu_swiglu_fp16_kernel<<<g_gu, 256, 0, s>>>(
        m.base, m.stride, m.up_off, (int) m.n, (int) m.E, (int) m.F,
        m.bounds, m.blk_off, m.tok, m.x_fp16, m.h_fp16, m.gate_softcap, m.up_softcap);
    ck(cudaGetLastError(), "q8_0_moe_gu_swiglu_fp16");

    const dim3 g_dn(static_cast<unsigned>((m.E + 127) / 128), max_blocks128);
    q8_0_moe_down_fp16_kernel<<<g_dn, 256, 0, s>>>(
        m.base, m.stride, m.down_off, (int) m.n, (int) m.E, (int) m.F,
        m.bounds, m.blk_off, m.dst, m.h_fp16, m.out);
    ck(cudaGetLastError(), "q8_0_moe_down_fp16");
}

}  // namespace basalt::prefill::q8hip
