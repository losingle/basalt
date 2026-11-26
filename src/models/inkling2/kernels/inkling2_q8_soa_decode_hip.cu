// src/models/inkling2/kernels/inkling2_q8_soa_decode_hip.cu - Zero-KLD gfx1201 SoA Q8_0 dense decode specialist
// kernels for Inkling-2-Mini (E=2304, kHeads=24 (12/card), kKvHeads=8 (4/card), kHeadDim=128):
//   1. q8_0_repack_soa_hip: lossless load-time AoS Q8_0 (34 B/32) -> SoA (qs[n_out][n_in] + fp16 d[n_out][n_in/32])
//   2. q8_soa_qkv_prep_decode_hip: Dense QKV (proj_q8_soa x block_q8_1 xq[0..2]) + fused decode_prepare epilogue (0 global atomics)
//   3. q8_soa_out_decode_hip: Dense OUT (out_q8_soa x block_q8_1 xo) + optional #6B direct P2P push (DP4A / INT8-WMMA)
//   4. q8_soa_head_scatter_decode_hip: LM Head decode + fused softcap + coalesced scatter (DP4A 1-col / INT8-WMMA 2..8-col)
#include "basalt/models/inkling2/q8_soa_decode_hip.hpp"

#if defined(BASALT_HIP)

#include "basalt/kernels/dp4a.hpp"
#include "basalt/log.hpp"
#include "prep.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace basalt::models::inkling2 {
namespace {

using fp16x2_t = _Float16 __attribute__((ext_vector_type(2)));
using i32x2_t = int __attribute__((ext_vector_type(2)));
using i32x8_t = int __attribute__((ext_vector_type(8)));

struct alignas(4) Q81 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36 && alignof(Q81) == 4 && offsetof(Q81, qs) == 4, "Q81 layout mismatch");

constexpr int kE = kWidth;          // 2304
constexpr int kEBlk32 = kE / 32;    // 72

inline int q8_soa_wmma_min_t() {
    static const int min_t = []() {
        if (const char* e = std::getenv("BASALT_Q8_SOA_WMMA_MIN_T")) {
            char* end = nullptr;
            const long v = std::strtol(e, &end, 10);
            if (end != e && v >= 2) {
                return (v > 9) ? 9 : static_cast<int>(v);
            }
        }
        return 5;
    }();
    return min_t;
}

inline int q80_mma_hip_max_grid() {
    static const int max_g = []() {
        if (const char* e = std::getenv("BASALT_Q80_MMA_MAX_GRID")) {
            char* end = nullptr;
            const long v = std::strtol(e, &end, 10);
            if (end != e && v >= 0) return static_cast<int>(v);
        }
        return 512;
    }();
    return max_g;
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "inkling2 q8 soa decode hip: %s: %s", what, cudaGetErrorString(e));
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

inline bool q8_soa_sys_wb_enabled() {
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

// System-scope writeback fence without unnecessary L0 invalidation (`ginv=0`); paired with a
// subsequent non-posted `SCOPE_SYS` load ack before releasing `peer_flag`.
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

__device__ __forceinline__ float sub8_sum(float v) {
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

__device__ __forceinline__ float sub16_sum(float v) {
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor(v, m);
    return v;
}

__device__ __forceinline__ uint32_t pk2_fp16_clamped(float a, float b) {
    const fp16x2_t h = {
        static_cast<_Float16>(fminf(fmaxf(a, -65504.0f), 65504.0f)),
        static_cast<_Float16>(fminf(fmaxf(b, -65504.0f), 65504.0f))
    };
    return __builtin_bit_cast(uint32_t, h);
}

__device__ __forceinline__ float fp16_from_u32_shifted(uint32_t d_pair, uint32_t shift_bits) {
    const uint16_t h16 = static_cast<uint16_t>(d_pair >> shift_bits);
    return static_cast<float>(__builtin_bit_cast(_Float16, h16));
}

__device__ __forceinline__ int swz8_b8(int row, int k8) {
    return ((k8 ^ ((row >> 1) & 7)) << 3);
}

__device__ __forceinline__ i32x2_t load_lds_i8x8_swz(const uint8_t* row_ptr, int row, int k8) {
    const uint2 u = *reinterpret_cast<const uint2*>(row_ptr + swz8_b8(row, k8));
    return i32x2_t{static_cast<int>(u.x), static_cast<int>(u.y)};
}

template <int W_BYTES, int W_ROWS>
__device__ __forceinline__ void stage_w_swz(uint8_t (&s_w)[W_ROWS][W_BYTES], int row, int k8_0, uint4 wv) {
    *reinterpret_cast<uint2*>(&s_w[row][swz8_b8(row, k8_0 + 0)]) = make_uint2(wv.x, wv.y);
    *reinterpret_cast<uint2*>(&s_w[row][swz8_b8(row, k8_0 + 1)]) = make_uint2(wv.z, wv.w);
}

// Branchless low-VGPR fast tanhf (degree-7 Taylor for |x| < 0.0625, __expf(-2|x|) elsewhere; zero libm calls).
__device__ __forceinline__ float fast_tanhf(float x) {
    const uint32_t ux = __builtin_bit_cast(uint32_t, x);
    const uint32_t sign = ux & 0x80000000u;
    const float ax = __builtin_bit_cast(float, ux & 0x7FFFFFFFu);
    const float x2 = ax * ax;
    const float p = ax + ax * x2 * fmaf(x2, fmaf(x2, -17.0f / 315.0f, 2.0f / 15.0f), -1.0f / 3.0f);
    const float t = __expf(-2.0f * ax);
    const float e = (1.0f - t) / (1.0f + t);
    const float mag = (ax < 0.0625f) ? p : e;
    return __builtin_bit_cast(float, __builtin_bit_cast(uint32_t, mag) | sign);
}

// ---- 1. Load-Time Lossless AoS Q8_0 -> SoA Repack --------------------------------------------------------------

// Fast path when `src_q8_0` is 4-byte aligned: each thread repacks 1 pair of Q8_0 blocks (68 B -> 64 B qs + 4 B d).
__global__ void __launch_bounds__(256) q8_0_repack_soa_pair_kernel(
        const uint8_t* __restrict__ src_q8_0,
        int8_t* __restrict__ dst_qs,
        uint16_t* __restrict__ dst_d,
        int64_t total_blocks) {
    const int64_t total_pairs = total_blocks >> 1;
    const int64_t p = (int64_t) blockIdx.x * 256 + (int64_t) threadIdx.x;
    if (p < total_pairs) {
        const uint32_t* __restrict__ sp = reinterpret_cast<const uint32_t*>(src_q8_0 + (size_t) p * 68u);
        const uint32_t a0 = sp[0], a1 = sp[1], a2 = sp[2], a3 = sp[3], a4 = sp[4];
        const uint32_t a5 = sp[5], a6 = sp[6], a7 = sp[7], a8 = sp[8];
        const uint32_t d0 = a0 & 0xFFFFu;
        const uint32_t d1 = a8 >> 16;

        uint4 q0, q1;
        q0.x = __builtin_amdgcn_alignbyte(a1, a0, 2);
        q0.y = __builtin_amdgcn_alignbyte(a2, a1, 2);
        q0.z = __builtin_amdgcn_alignbyte(a3, a2, 2);
        q0.w = __builtin_amdgcn_alignbyte(a4, a3, 2);
        q1.x = __builtin_amdgcn_alignbyte(a5, a4, 2);
        q1.y = __builtin_amdgcn_alignbyte(a6, a5, 2);
        q1.z = __builtin_amdgcn_alignbyte(a7, a6, 2);
        q1.w = __builtin_amdgcn_alignbyte(a8, a7, 2);

        const uint4 q2 = make_uint4(sp[9], sp[10], sp[11], sp[12]);
        const uint4 q3 = make_uint4(sp[13], sp[14], sp[15], sp[16]);

        uint4* __restrict__ dp_qs = reinterpret_cast<uint4*>(dst_qs + (size_t) p * 64u);
        dp_qs[0] = q0;
        dp_qs[1] = q1;
        dp_qs[2] = q2;
        dp_qs[3] = q3;
        reinterpret_cast<uint32_t*>(dst_d)[p] = d0 | (d1 << 16);
    } else if (p == total_pairs && (total_blocks & 1)) {
        const int64_t blk = total_blocks - 1;
        const uint16_t* __restrict__ sp16 = reinterpret_cast<const uint16_t*>(src_q8_0 + (size_t) blk * 34u);
        dst_d[blk] = sp16[0];
        uint16_t* __restrict__ dq16 = reinterpret_cast<uint16_t*>(dst_qs + (size_t) blk * 32u);
#pragma unroll
        for (int i = 0; i < 16; ++i) dq16[i] = sp16[1 + i];
    }
}

// Generic 2-byte aligned fallback repack (1 thread per block).
__global__ void __launch_bounds__(256) q8_0_repack_soa_u16_kernel(
        const uint8_t* __restrict__ src_q8_0,
        int8_t* __restrict__ dst_qs,
        uint16_t* __restrict__ dst_d,
        int64_t total_blocks) {
    const int64_t blk = (int64_t) blockIdx.x * 256 + (int64_t) threadIdx.x;
    if (blk >= total_blocks) return;
    const uint16_t* __restrict__ sp16 = reinterpret_cast<const uint16_t*>(src_q8_0 + (size_t) blk * 34u);
    dst_d[blk] = sp16[0];
    uint16_t* __restrict__ dq16 = reinterpret_cast<uint16_t*>(dst_qs + (size_t) blk * 32u);
#pragma unroll
    for (int i = 0; i < 16; ++i) dq16[i] = sp16[1 + i];
}

// ---- Shared Cooperative Q8_1 -> LDS Staging & Core v_dot4 Step -------------------------------------------------

// Strided bank-conflict-free staging of RMAX rows x NB block_q8_1 into s_xq[RMAX][XQ_STRIDE], s_xd[RMAX][XD_STRIDE].
template <int BLOCK_THREADS, int RMAX, int NB, int XQ_STRIDE, int XD_STRIDE>
__device__ __forceinline__ void stage_q8_1_lds_strided(
        const Q81* __restrict__ x_q8_1, int tid,
        uint32_t (&s_xq)[RMAX][XQ_STRIDE], float (&s_xd)[RMAX][XD_STRIDE]) {
    constexpr int kTotalBlks = RMAX * NB;
    constexpr int kBlkStep = BLOCK_THREADS >> 2;
    const int g4 = tid >> 2;
    const int q = tid & 3;
#pragma unroll 1
    for (int blk = g4; blk < kTotalBlks; blk += kBlkStep) {
        const int r = blk / NB;
        const int b = blk - r * NB;
        const Q81* __restrict__ xb = x_q8_1 + blk;
        const uint32_t* __restrict__ qp = reinterpret_cast<const uint32_t*>(xb->qs);
        const uint32_t v0 = qp[q * 2 + 0];
        const uint32_t v1 = qp[q * 2 + 1];
        *reinterpret_cast<uint2*>(&s_xq[r][b * 8 + q * 2]) = make_uint2(v0, v1);
        if (q == 0) {
            s_xd[r][b] = __low2float(xb->ds);
        }
    }
}

// Cooperative prefetch & swizzled LDS staging of RMAX rows x K_TILE of Q8_1 for INT8-WMMA.
template <int RMAX, int K_TILE, int THREADS>
struct Q81Prefetch {
    static constexpr int kNBlk32 = K_TILE / 32;
    static constexpr int kTotalItems = RMAX * kNBlk32 * 8;
    static constexpr int kPasses = (kTotalItems + THREADS - 1) / THREADS;
    uint32_t qv[kPasses];
    float dx[kPasses];

    __device__ __forceinline__ void load(const Q81* __restrict__ x_q8_1, int nb, int b_off, int tid) {
#pragma unroll
        for (int p = 0; p < kPasses; ++p) {
            const int idx = p * THREADS + tid;
            if (idx < kTotalItems) {
                const int b_all = idx >> 3;
                const int s8 = idx & 7;
                const int r = b_all / kNBlk32;
                const int b = b_all - r * kNBlk32;
                const Q81* __restrict__ xb = x_q8_1 + (size_t) r * nb + b_off + b;
                qv[p] = reinterpret_cast<const uint32_t*>(xb->qs)[s8];
                if (s8 == 0) dx[p] = __low2float(xb->ds);
            }
        }
    }

    template <int X_STRIDE, int XD_STRIDE>
    __device__ __forceinline__ void store(uint8_t (&s_x)[RMAX][X_STRIDE],
                                          float (&s_xd)[RMAX][XD_STRIDE], int tid) const {
#pragma unroll
        for (int p = 0; p < kPasses; ++p) {
            const int idx = p * THREADS + tid;
            if (idx < kTotalItems) {
                const int b_all = idx >> 3;
                const int s8 = idx & 7;
                const int r = b_all / kNBlk32;
                const int b = b_all - r * kNBlk32;
                const int k8 = b * 4 + (s8 >> 1);
                const int off = swz8_b8(r, k8) + (s8 & 1) * 4;
                *reinterpret_cast<uint32_t*>(&s_x[r][off]) = qv[p];
                if (s8 == 0) s_xd[r][b] = dx[p];
            }
        }
    }
};

// 8-slot butterfly reduction for 8-warp INT8 WMMA partial sums (`s_part[(r * 16 + row) * 9 + 0..7]`).
__device__ __forceinline__ float reduce_part8(const float* __restrict__ s_part, int tid) {
    const int r = tid >> 4;
    const int row = tid & 15;
    const float* __restrict__ p = s_part + (r * 16 + row) * 9;
    float r4[4];
#pragma unroll
    for (int L = 0; L < 4; ++L) r4[L] = p[L] + p[L + 4];
    const float r2a = r4[0] + r4[2], r2b = r4[1] + r4[3];
    return r2a + r2b;
}

template <int RMAX>
union WmmaSoaSmem {
    struct {
        __align__(16) uint32_t s_w[2][16][65];   // 8,320 B (+1 pad avoids bank conflicts)
        __align__(16) uint32_t s_d[2][16][4];    // 512 B (8 fp16 scales = 4 uint32_t per block tile)
    } w;
    // Disjoint s_part + s_out fits in 5,120 B (<= 8,832 B), saving a barrier in OUT & head_scatter epilogues.
    struct {
        __align__(16) float s_part[RMAX * 16 * 9];
        union {
            __align__(16) float s_out[RMAX * 16];
            __align__(16) float s_out_2d[RMAX][16];
        };
    } e;
};

// 8-warp (`Block=256`), 16-row/CTA, 0-LDS-X, coalesced double-buffered LDS-W INT8-WMMA helper for gfx1201:
// - Batches both `a_lo` and `a_hi` Q8_1 loads before `si_lo`, uses `hi == 0` / `hi == 1` K-halves on rows `l16 < RMAX`
//   (eliminating `shfl_xor(..., 16)` at the end and adding `si_lo[q] + si_hi[q]` in int32 before float FMA).
template <int RMAX>
__device__ __forceinline__ void wmma_gemv_row16_soa_w8(
        const int8_t* __restrict__ w_qs,
        const uint16_t* __restrict__ w_d,
        const Q81* __restrict__ x_q8_1,
        int n_in, int load_row, int tid,
        WmmaSoaSmem<RMAX>& sm) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const bool active_a = (l16 < RMAX);
    const int k_off = hi * 2;
    const int ld_r = tid >> 4;
    const int ld_c = tid & 15;
    const int nb = n_in >> 5;
    const int kSteps = n_in >> 8;

    const uint4* __restrict__ qs_ld = reinterpret_cast<const uint4*>(w_qs + (size_t) load_row * n_in);
    const uint4* __restrict__ d_ld = reinterpret_cast<const uint4*>(w_d + (size_t) load_row * nb);

    uint4 w0 = qs_ld[ld_c];
    uint4 d0{};
    if (ld_c == 0) d0 = d_ld[0];
    sm.w.s_w[0][ld_r][ld_c * 4 + 0] = w0.x;
    sm.w.s_w[0][ld_r][ld_c * 4 + 1] = w0.y;
    sm.w.s_w[0][ld_r][ld_c * 4 + 2] = w0.z;
    sm.w.s_w[0][ld_r][ld_c * 4 + 3] = w0.w;
    if (ld_c == 0) {
        sm.w.s_d[0][ld_r][0] = d0.x;
        sm.w.s_d[0][ld_r][1] = d0.y;
        sm.w.s_d[0][ld_r][2] = d0.z;
        sm.w.s_d[0][ld_r][3] = d0.w;
    }
    lds_barrier();

    constexpr int kAccRows = (RMAX <= 8) ? RMAX : 8;
    float acc[kAccRows];
#pragma unroll
    for (int r = 0; r < kAccRows; ++r) acc[r] = 0.0f;

    int buf = 0;
#pragma unroll 1
    for (int s = 0; s < kSteps; ++s) {
        uint4 nxt_w{};
        uint4 nxt_d{};
        if (s + 1 < kSteps) {
            nxt_w = qs_ld[(s + 1) * 16 + ld_c];
            if (ld_c == 0) nxt_d = d_ld[s + 1];
        }
        const int kbx = s * 8 + warp;
        const float dw = fp16_from_u32_shifted(sm.w.s_d[buf][l16][warp >> 1], (warp & 1) ? 16u : 0u);
        const float my_dx = (lane < RMAX)
            ? __low2float(x_q8_1[(size_t) lane * nb + kbx].ds)
            : 0.0f;
        i32x2_t a_lo = {0, 0};
        i32x2_t a_hi = {0, 0};
        if (active_a) {
            const int* __restrict__ xp = reinterpret_cast<const int*>(x_q8_1[(size_t) l16 * nb + kbx].qs);
            a_lo = {xp[k_off], xp[k_off + 1]};
            a_hi = {xp[4 + k_off], xp[5 + k_off]};
        }
        const i32x2_t b_lo = {
            static_cast<int>(sm.w.s_w[buf][l16][warp * 8 + hi * 2]),
            static_cast<int>(sm.w.s_w[buf][l16][warp * 8 + hi * 2 + 1])
        };
        const i32x2_t b_hi = {
            static_cast<int>(sm.w.s_w[buf][l16][warp * 8 + 4 + hi * 2]),
            static_cast<int>(sm.w.s_w[buf][l16][warp * 8 + 4 + hi * 2 + 1])
        };
        const i32x8_t zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
        const i32x8_t si_lo =
            __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_lo, true, b_lo, zero8, false);
        const i32x8_t si_hi =
            __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_hi, true, b_hi, zero8, false);
        if constexpr (RMAX <= 8) {
            if (hi == 0) {
#pragma unroll
                for (int q = 0; q < RMAX; ++q) {
                    const float dx = __shfl(my_dx, q);
                    acc[q] = fmaf(dw * dx, static_cast<float>(si_lo[q] + si_hi[q]), acc[q]);
                }
            }
        } else {
            const int r_base = hi * 8;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int r = r_base + q;
                if (r < RMAX) {
                    const float dx = __shfl(my_dx, r);
                    acc[q] = fmaf(dw * dx, static_cast<float>(si_lo[q] + si_hi[q]), acc[q]);
                }
            }
        }
        if (s + 1 < kSteps) {
            const int nbuf = buf ^ 1;
            sm.w.s_w[nbuf][ld_r][ld_c * 4 + 0] = nxt_w.x;
            sm.w.s_w[nbuf][ld_r][ld_c * 4 + 1] = nxt_w.y;
            sm.w.s_w[nbuf][ld_r][ld_c * 4 + 2] = nxt_w.z;
            sm.w.s_w[nbuf][ld_r][ld_c * 4 + 3] = nxt_w.w;
            if (ld_c == 0) {
                sm.w.s_d[nbuf][ld_r][0] = nxt_d.x;
                sm.w.s_d[nbuf][ld_r][1] = nxt_d.y;
                sm.w.s_d[nbuf][ld_r][2] = nxt_d.z;
                sm.w.s_d[nbuf][ld_r][3] = nxt_d.w;
            }
            buf = nbuf;
            lds_barrier();
        }
    }

    lds_barrier();
    if constexpr (RMAX <= 8) {
        if (hi == 0) {
#pragma unroll
            for (int r = 0; r < RMAX; ++r) {
                sm.e.s_part[(r * 16 + l16) * 9 + warp] = acc[r];
            }
        }
    } else {
        const int r_base = hi * 8;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int r = r_base + q;
            if (r < RMAX) {
                sm.e.s_part[(r * 16 + l16) * 9 + warp] = acc[q];
            }
        }
    }
    lds_barrier();
}

// Accumulates 16 int8 weights (uint4 wq) + FP16 weight scale (from d_pair >> d_shift) against RMAX rows in LDS.
// Batched ds_read_b128 (zero per-row sched_barrier) with strided bank-conflict-free s_xq.
template <int RMAX, int XQ_STRIDE, int XD_STRIDE>
__device__ __forceinline__ void dot16_q8_lds_step(
        uint4 wq, uint32_t dp, uint32_t d_shift,
        const uint32_t (&s_xq)[RMAX][XQ_STRIDE],
        const float (&s_xd)[RMAX][XD_STRIDE],
        int chunk16, int blk, float (&acc)[RMAX]) {
    const float dw = fp16_from_u32_shifted(dp, d_shift);
    const int xw_off = chunk16 * 4;
#pragma unroll
    for (int r = 0; r < RMAX; ++r) {
        const uint4 xq = *reinterpret_cast<const uint4*>(&s_xq[r][xw_off]);
        const float dx = s_xd[r][blk];
        int sumi = 0;
        sumi = DP4A(static_cast<int>(wq.x), static_cast<int>(xq.x), sumi);
        sumi = DP4A(static_cast<int>(wq.y), static_cast<int>(xq.y), sumi);
        sumi = DP4A(static_cast<int>(wq.z), static_cast<int>(xq.z), sumi);
        sumi = DP4A(static_cast<int>(wq.w), static_cast<int>(xq.w), sumi);
        acc[r] = fmaf(dw * dx, static_cast<float>(sumi), acc[r]);
    }
}

// ---- 2. Dense QKV + Fused decode_prepare Epilogue --------------------------------------------------------------

// Computes 16 rows of SoA Q8_0 [row][2304] against LDS-staged RMAX rows of Q8_1 (8 lanes/row, 18 exact steps).
template <int RMAX, int XQ_STRIDE, int XD_STRIDE>
__device__ __forceinline__ void qkv_gemv_row16_soa(
        const int8_t* __restrict__ proj_qs,
        const uint16_t* __restrict__ proj_d,
        const uint32_t (&s_xq)[RMAX][XQ_STRIDE],
        const float (&s_xd)[RMAX][XD_STRIDE],
        int row_idx, int sl, float (&out)[RMAX]) {
    const uint4* __restrict__ qs_row = reinterpret_cast<const uint4*>(proj_qs + (size_t) row_idx * kE);
    const uint32_t* __restrict__ d_row_u32 = reinterpret_cast<const uint32_t*>(proj_d + (size_t) row_idx * kEBlk32);
    const uint32_t d_shift = static_cast<uint32_t>((sl & 2) << 3);
    const int d_lane = sl >> 2;
    const int b_sub = sl >> 1;

    float acc[RMAX];
#pragma unroll
    for (int r = 0; r < RMAX; ++r) acc[r] = 0.0f;

    uint4 wq0 = qs_row[sl];
    uint32_t dp0 = d_row_u32[d_lane];
#pragma unroll 1
    for (int k = 0; k < 16; k += 2) {
        const uint4 wq1 = qs_row[(k + 1) * 8 + sl];
        const uint32_t dp1 = d_row_u32[(k + 1) * 2 + d_lane];
        __builtin_amdgcn_sched_barrier(0);
        dot16_q8_lds_step<RMAX, XQ_STRIDE, XD_STRIDE>(wq0, dp0, d_shift, s_xq, s_xd,
                                                      k * 8 + sl, k * 4 + b_sub, acc);
        wq0 = qs_row[(k + 2) * 8 + sl];
        dp0 = d_row_u32[(k + 2) * 2 + d_lane];
        __builtin_amdgcn_sched_barrier(0);
        dot16_q8_lds_step<RMAX, XQ_STRIDE, XD_STRIDE>(wq1, dp1, d_shift, s_xq, s_xd,
                                                      (k + 1) * 8 + sl, (k + 1) * 4 + b_sub, acc);
    }
    const uint4 wq1 = qs_row[17 * 8 + sl];
    const uint32_t dp1 = d_row_u32[17 * 2 + d_lane];
    __builtin_amdgcn_sched_barrier(0);
    dot16_q8_lds_step<RMAX, XQ_STRIDE, XD_STRIDE>(wq0, dp0, d_shift, s_xq, s_xd,
                                                  16 * 8 + sl, 16 * 4 + b_sub, acc);
    __builtin_amdgcn_sched_barrier(0);
    dot16_q8_lds_step<RMAX, XQ_STRIDE, XD_STRIDE>(wq1, dp1, d_shift, s_xq, s_xd,
                                                  17 * 8 + sl, 17 * 4 + b_sub, acc);
    __builtin_amdgcn_sched_barrier(0);

#pragma unroll
    for (int r = 0; r < RMAX; ++r) {
        out[r] = sub8_sum(acc[r]);
    }
}

// Inline 4-row dynamic tap GEMV for full-attention K or V head (4 rows x 2304 SoA Q8_0).
// Runs ONCE per K/V head (8x less work than 8-CTA split) using 4 warps.
template <int RMAX, bool USE_LDS_X = true, int XQ_STRIDE = kE / 4 + 4, int XD_STRIDE = kEBlk32>
__device__ __forceinline__ void qkv_full_dtaps_soa_inline(
        const int8_t* __restrict__ proj_qs,
        const uint16_t* __restrict__ proj_d,
        const uint32_t* __restrict__ s_xq_flat,
        const float* __restrict__ s_xd_flat,
        const Q81* __restrict__ x_q8_1,
        int tap_row0, int warp, int lane,
        float (&s_dtaps)[RMAX][kConv]) {
    if (warp < kConv) {
        const int row_idx = tap_row0 + warp;
        const uint2* __restrict__ qs_row = reinterpret_cast<const uint2*>(proj_qs + (size_t) row_idx * kE);
        const uint32_t* __restrict__ d_row_u32 = reinterpret_cast<const uint32_t*>(proj_d + (size_t) row_idx * kEBlk32);
        const uint32_t d_shift = static_cast<uint32_t>((lane & 4) << 2);
        const int d_lane = lane >> 3;
        const int b_sub = lane >> 2;

        float acc[RMAX];
#pragma unroll
        for (int r = 0; r < RMAX; ++r) acc[r] = 0.0f;

        auto step8 = [&](uint2 wq, uint32_t dp, int k) {
            const float dw = fp16_from_u32_shifted(dp, d_shift);
            const int chunk8 = k * 32 + lane;
            const int blk = k * 8 + b_sub;
#pragma unroll
            for (int r = 0; r < RMAX; ++r) {
                uint2 xq;
                float dx;
                if constexpr (USE_LDS_X) {
                    xq = *reinterpret_cast<const uint2*>(&s_xq_flat[r * XQ_STRIDE + chunk8 * 2]);
                    dx = s_xd_flat[r * XD_STRIDE + blk];
                } else {
                    const Q81* __restrict__ xb = x_q8_1 + (size_t) r * kEBlk32 + blk;
                    const int* __restrict__ xp = reinterpret_cast<const int*>(xb->qs);
                    const int off = (lane & 3) * 2;
                    xq = make_uint2(static_cast<uint32_t>(xp[off]), static_cast<uint32_t>(xp[off + 1]));
                    dx = __low2float(xb->ds);
                }
                int sumi = DP4A(static_cast<int>(wq.x), static_cast<int>(xq.x), 0);
                sumi = DP4A(static_cast<int>(wq.y), static_cast<int>(xq.y), sumi);
                acc[r] = fmaf(dw * dx, static_cast<float>(sumi), acc[r]);
            }
        };

        uint2 wq0 = qs_row[lane];
        uint32_t dp0 = d_row_u32[d_lane];
#pragma unroll 1
        for (int k = 0; k < 8; k += 2) {
            const uint2 wq1 = qs_row[(k + 1) * 32 + lane];
            const uint32_t dp1 = d_row_u32[(k + 1) * 4 + d_lane];
            __builtin_amdgcn_sched_barrier(0);
            step8(wq0, dp0, k);
            wq0 = qs_row[(k + 2) * 32 + lane];
            dp0 = d_row_u32[(k + 2) * 4 + d_lane];
            __builtin_amdgcn_sched_barrier(0);
            step8(wq1, dp1, k + 1);
        }
        step8(wq0, dp0, 8);

#pragma unroll
        for (int r = 0; r < RMAX; ++r) {
            const float v = warp_sum_f32(acc[r]);
            if (lane == 0) s_dtaps[r][warp] = v;
        }
    }
}

// Raw QKV projection (`fuse_prep == false`) DP4A (`Block=128`, 16 rows/CTA).
template <int RMAX>
__global__ void __launch_bounds__(128, 6) q8_soa_qkv_raw_dp4a_hip_kernel(
        const int8_t* __restrict__ proj_qs,
        const uint16_t* __restrict__ proj_d,
        const Q81* __restrict__ xq0,
        const Q81* __restrict__ xq1,
        const Q81* __restrict__ xq2,
        bool seg_inputs,
        AttnPrep ap) {
    constexpr int kXqStride = kE / 4 + 4;
    __shared__ __align__(16) uint32_t s_xq[RMAX][kXqStride];
    __shared__ __align__(16) float s_xd[RMAX][kEBlk32];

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
    const Q81* x_src = xq0;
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
        x_src = seg_inputs ? xq1 : xq0;
        y_dst = const_cast<float*>(ap.yk);
        y_ld = ap.ldk;
    } else {
        seg_row = (bx - n_q_ctas - n_kv_ctas) * 16 + local_row;
        seg_len = proj_kv;
        mat_row0 = proj_q + proj_kv;
        x_src = seg_inputs ? xq2 : xq0;
        y_dst = const_cast<float*>(ap.yv);
        y_ld = ap.ldv;
    }
    stage_q8_1_lds_strided<128, RMAX, kEBlk32, kXqStride, kEBlk32>(x_src, tid, s_xq, s_xd);
    lds_barrier();

    const int clamped_row = mat_row0 + min(seg_row, seg_len - 1);
    float val[RMAX];
    qkv_gemv_row16_soa<RMAX, kXqStride, kEBlk32>(proj_qs, proj_d, s_xq, s_xd, clamped_row, sl, val);
    if (sl == 0 && seg_row < seg_len) {
#pragma unroll
        for (int r = 0; r < RMAX; ++r) y_dst[(size_t) r * y_ld + seg_row] = val[r];
    }
}

// Fused QKV + decode_prepare (`fuse_prep == true`) DP4A (T=1..4, Block=256, 0 global atomics, 0 HBM Q reload):
//   - Q (nh CTAs), K (kvh CTAs), V (kvh CTAs): 1 CTA per 128-ch head (4 rows/group simultaneously -> 4x s_xq reuse!)
//   - Gate (nh*4 CTAs): 32 rows/CTA
//   - R (nh CTAs) & Sink ((nh+15)/16 CTAs): 16 rows/CTA
template <int RMAX, bool FULL>
__global__ void __launch_bounds__(256, 4) q8_soa_qkv_prep_hip_kernel(
        const int8_t* __restrict__ proj_qs,
        const uint16_t* __restrict__ proj_d,
        const Q81* __restrict__ xq0,
        const Q81* __restrict__ xq1,
        const Q81* __restrict__ xq2,
        bool seg_inputs,
        AttnPrep ap) {
    constexpr int kXqStride = kE / 4 + 4;
    union SmemDp4aPrep {
        struct {
            __align__(16) uint32_t s_xq[RMAX][kXqStride];
            __align__(16) float s_xd[RMAX][kEBlk32];
        } k;
        struct {
            __align__(16) float s_ep[RMAX][128];
            __align__(16) float s_red[RMAX][4];
        } e;
    };
    __shared__ __align__(16) SmemDp4aPrep sm;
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

    const Q81* x_src = xq0;
    if (bx >= q_end && bx < k_end) {
        x_src = seg_inputs ? xq1 : xq0;
    } else if (bx >= k_end && bx < v_end) {
        x_src = seg_inputs ? xq2 : xq0;
    }

    stage_q8_1_lds_strided<256, RMAX, kEBlk32, kXqStride, kEBlk32>(x_src, tid, sm.k.s_xq, sm.k.s_xd);
    if constexpr (FULL) {
        if (tid < RMAX && (bx < q_end || (bx >= g_end && bx < r_end))) {
            s_tau[tid] = prep::tau_of(ap.pos[tid], ap.log_floor, ap.log_alpha);
        }
    }
    lds_barrier();

    if (bx < v_end) {
        // ---- Q, K, V: 128 rows/CTA, 32 groups x 8 lanes x 4 chunks (4x s_xq LDS reuse!) ----
        const bool is_q = (bx < q_end);
        const bool is_v = (bx >= k_end);
        const int h_or_g = is_q ? bx : (is_v ? (bx - k_end) : (bx - q_end));
        const int mat_base = is_q ? (h_or_g * kHeadDim) : ((is_v ? row_v : row_k) + h_or_g * kHeadDim);

        if constexpr (FULL) {
            if (!is_q) {
                const int tap_base = (is_v ? row_v : row_k) + ring_w + h_or_g * kConv;
                qkv_full_dtaps_soa_inline<RMAX, true, kXqStride, kEBlk32>(
                    proj_qs, proj_d, &sm.k.s_xq[0][0], &sm.k.s_xd[0][0], nullptr,
                    tap_base, warp, lane, s_dtaps);
            }
        }

        const int grp = tid >> 3;   // 0..31
        const int sl = tid & 7;     // 0..7
        const uint32_t d_shift = static_cast<uint32_t>((sl & 2) << 3);
        const int d_lane = sl >> 2;
        const int b_sub = sl >> 1;

        const uint4* __restrict__ qs0 = reinterpret_cast<const uint4*>(proj_qs + (size_t) (mat_base + grp + 0 * 32) * kE);
        const uint4* __restrict__ qs1 = reinterpret_cast<const uint4*>(proj_qs + (size_t) (mat_base + grp + 1 * 32) * kE);
        const uint4* __restrict__ qs2 = reinterpret_cast<const uint4*>(proj_qs + (size_t) (mat_base + grp + 2 * 32) * kE);
        const uint4* __restrict__ qs3 = reinterpret_cast<const uint4*>(proj_qs + (size_t) (mat_base + grp + 3 * 32) * kE);
        const uint32_t* __restrict__ d0 = reinterpret_cast<const uint32_t*>(proj_d + (size_t) (mat_base + grp + 0 * 32) * kEBlk32);
        const uint32_t* __restrict__ d1 = reinterpret_cast<const uint32_t*>(proj_d + (size_t) (mat_base + grp + 1 * 32) * kEBlk32);
        const uint32_t* __restrict__ d2 = reinterpret_cast<const uint32_t*>(proj_d + (size_t) (mat_base + grp + 2 * 32) * kEBlk32);
        const uint32_t* __restrict__ d3 = reinterpret_cast<const uint32_t*>(proj_d + (size_t) (mat_base + grp + 3 * 32) * kEBlk32);

        float acc[4][RMAX];
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int r = 0; r < RMAX; ++r) acc[c][r] = 0.0f;

        uint4 w0 = qs0[sl], w1 = qs1[sl], w2 = qs2[sl], w3 = qs3[sl];
        uint32_t dp0 = d0[d_lane], dp1 = d1[d_lane], dp2 = d2[d_lane], dp3 = d3[d_lane];

#pragma unroll 1
        for (int k = 0; k < 18; ++k) {
            uint4 nw0{}, nw1{}, nw2{}, nw3{};
            uint32_t nd0 = 0, nd1 = 0, nd2 = 0, nd3 = 0;
            if (k < 17) {
                const int n_qs = (k + 1) * 8 + sl;
                const int n_dl = (k + 1) * 2 + d_lane;
                nw0 = qs0[n_qs]; nw1 = qs1[n_qs]; nw2 = qs2[n_qs]; nw3 = qs3[n_qs];
                nd0 = d0[n_dl]; nd1 = d1[n_dl]; nd2 = d2[n_dl]; nd3 = d3[n_dl];
                __builtin_amdgcn_sched_barrier(0);
            }
            const float dw0 = fp16_from_u32_shifted(dp0, d_shift);
            const float dw1 = fp16_from_u32_shifted(dp1, d_shift);
            const float dw2 = fp16_from_u32_shifted(dp2, d_shift);
            const float dw3 = fp16_from_u32_shifted(dp3, d_shift);
            const int xw_off = (k * 8 + sl) * 4;
            const int blk = k * 4 + b_sub;
#pragma unroll
            for (int r = 0; r < RMAX; ++r) {
                const uint4 xq = *reinterpret_cast<const uint4*>(&sm.k.s_xq[r][xw_off]);
                const float dx = sm.k.s_xd[r][blk];
                int s0 = DP4A(static_cast<int>(w0.x), static_cast<int>(xq.x), 0);
                s0 = DP4A(static_cast<int>(w0.y), static_cast<int>(xq.y), s0);
                s0 = DP4A(static_cast<int>(w0.z), static_cast<int>(xq.z), s0);
                s0 = DP4A(static_cast<int>(w0.w), static_cast<int>(xq.w), s0);
                acc[0][r] = fmaf(dw0 * dx, static_cast<float>(s0), acc[0][r]);

                int s1 = DP4A(static_cast<int>(w1.x), static_cast<int>(xq.x), 0);
                s1 = DP4A(static_cast<int>(w1.y), static_cast<int>(xq.y), s1);
                s1 = DP4A(static_cast<int>(w1.z), static_cast<int>(xq.z), s1);
                s1 = DP4A(static_cast<int>(w1.w), static_cast<int>(xq.w), s1);
                acc[1][r] = fmaf(dw1 * dx, static_cast<float>(s1), acc[1][r]);

                int s2 = DP4A(static_cast<int>(w2.x), static_cast<int>(xq.x), 0);
                s2 = DP4A(static_cast<int>(w2.y), static_cast<int>(xq.y), s2);
                s2 = DP4A(static_cast<int>(w2.z), static_cast<int>(xq.z), s2);
                s2 = DP4A(static_cast<int>(w2.w), static_cast<int>(xq.w), s2);
                acc[2][r] = fmaf(dw2 * dx, static_cast<float>(s2), acc[2][r]);

                int s3 = DP4A(static_cast<int>(w3.x), static_cast<int>(xq.x), 0);
                s3 = DP4A(static_cast<int>(w3.y), static_cast<int>(xq.y), s3);
                s3 = DP4A(static_cast<int>(w3.z), static_cast<int>(xq.z), s3);
                s3 = DP4A(static_cast<int>(w3.w), static_cast<int>(xq.w), s3);
                acc[3][r] = fmaf(dw3 * dx, static_cast<float>(s3), acc[3][r]);
            }
            w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
            dp0 = nd0; dp1 = nd1; dp2 = nd2; dp3 = nd3;
        }

        lds_barrier();   // Protect sm.k before reusing union as sm.e (+ wait for dtaps on FULL K/V).
        if (is_q) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int d = grp + c * 32;
                const float qs = ap.q_scale[h_or_g * kHeadDim + d];
#pragma unroll
                for (int r = 0; r < RMAX; ++r) {
                    const float qv = sub8_sum(acc[c][r]) * qs;
                    if (sl == 0) sm.e.s_ep[r][d] = qv;
                }
            }
            lds_barrier();
            if (tid < kHeadDim) {
#pragma unroll
                for (int r = 0; r < RMAX; ++r) {
                    const float qv = sm.e.s_ep[r][tid];
                    const float ws_ss = warp_sum_f32(qv * qv);
                    if (lane == 0) sm.e.s_red[r][warp] = ws_ss;
                }
            }
            lds_barrier();
            if (tid < kHeadDim) {
#pragma unroll
                for (int r = 0; r < RMAX; ++r) {
                    const float ss = sm.e.s_red[r][0] + sm.e.s_red[r][1] + sm.e.s_red[r][2] + sm.e.s_red[r][3];
                    const float tau = FULL ? s_tau[r] : 1.0f;
                    const float f = fminf(ap.qk_clip / (sqrtf(ss) + 1e-6f), 1.0f) * tau;
                    ap.q[((size_t) r * nh + h_or_g) * kHeadDim + tid] = sm.e.s_ep[r][tid] * f;
                }
            }
            return;
        }

        // K or V epilogue: 4-tap conv + ring update + single-pass LDS norm/clip -> store_kv ONCE!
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
            for (int r = 0; r < RMAX; ++r) raw[r] = sub8_sum(acc[c][r]);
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
                    sm.e.s_ep[r][d] = v_conv;
                }
            }
        }
        lds_barrier();
        if (tid < kHeadDim) {
#pragma unroll
            for (int r = 0; r < RMAX; ++r) {
                const float vc = sm.e.s_ep[r][tid];
                const float ws_ss = warp_sum_f32(vc * vc);
                if (lane == 0) sm.e.s_red[r][warp] = ws_ss;
            }
        }
        lds_barrier();
        if (tid < kHeadDim) {
            void* cache = is_v ? ap.v_cache : ap.k_cache;
#pragma unroll
            for (int r = 0; r < RMAX; ++r) {
                const float ss = sm.e.s_red[r][0] + sm.e.s_red[r][1] + sm.e.s_red[r][2] + sm.e.s_red[r][3];
                const float f = is_v ? rsqrtf(ss / (float) kHeadDim + ap.eps)
                                     : fminf(ap.qk_clip / (sqrtf(ss) + 1e-6f), 1.0f);
                const size_t cell = ((size_t) (ap.pos[r] % ap.cap) * kvh + h_or_g) * kHeadDim + tid;
                prep::store_kv(cache, ap.fp8, cell, sm.e.s_ep[r][tid] * f);
            }
        }
        return;
    }

    if (bx < g_end) {
        // ---- Gate: 32 rows/CTA, 32 groups x 8 lanes ----
        const int g_row = (bx - v_end) * 32 + (tid >> 3);
        const int sl = tid & 7;
        float val[RMAX];
        qkv_gemv_row16_soa<RMAX, kXqStride, kEBlk32>(proj_qs, proj_d, sm.k.s_xq, sm.k.s_xd, off_gate + g_row, sl, val);
        if (sl == 0) {
            float* yq = const_cast<float*>(ap.yq);
#pragma unroll
            for (int r = 0; r < RMAX; ++r) yq[(size_t) r * ap.ldq + off_gate + g_row] = val[r];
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
    const uint4* __restrict__ qs_row = reinterpret_cast<const uint4*>(proj_qs + (size_t) mat_row * kE);
    const uint32_t* __restrict__ d_row_u32 = reinterpret_cast<const uint32_t*>(proj_d + (size_t) mat_row * kEBlk32);
    const uint32_t d_shift = static_cast<uint32_t>((sl & 2) << 3);
    const int d_lane = sl >> 2;
    const int b_sub = sl >> 1;

    float acc[RMAX];
#pragma unroll
    for (int r = 0; r < RMAX; ++r) acc[r] = 0.0f;

    uint4 wq0 = qs_row[sl];
    uint32_t dp0 = d_row_u32[d_lane];
#pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        const uint4 wq1 = qs_row[(k + 1) * 16 + sl];
        const uint32_t dp1 = d_row_u32[(k + 1) * 4 + d_lane];
        __builtin_amdgcn_sched_barrier(0);
        dot16_q8_lds_step<RMAX, kXqStride, kEBlk32>(wq0, dp0, d_shift, sm.k.s_xq, sm.k.s_xd,
                                                      k * 16 + sl, k * 8 + b_sub, acc);
        wq0 = wq1;
        dp0 = dp1;
    }
    dot16_q8_lds_step<RMAX, kXqStride, kEBlk32>(wq0, dp0, d_shift, sm.k.s_xq, sm.k.s_xd,
                                                  8 * 16 + sl, 8 * 8 + b_sub, acc);

    if (is_r) {
        lds_barrier();
        const float rs_w = ap.r_scale[blk_idx * kRel + local_row];
#pragma unroll
        for (int r = 0; r < RMAX; ++r) {
            const float rv = sub16_sum(acc[r]) * rs_w;
            if (sl == 0) sm.e.s_ep[r][local_row] = rv;
        }
        lds_barrier();
        if (sl == 0) {
#pragma unroll
            for (int r = 0; r < RMAX; ++r) {
                float rs = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) rs += sm.e.s_ep[r][i] * sm.e.s_ep[r][i];
                const float tau = FULL ? s_tau[r] : 1.0f;
                const float fr = fminf(ap.rel_clip / (sqrtf(rs) + 1e-6f), 1.0f) * tau;
                ap.r[((size_t) r * nh + blk_idx) * kRel + local_row] = sm.e.s_ep[r][local_row] * fr;
            }
        }
        return;
    }

    const int h = blk_idx * 16 + local_row;
#pragma unroll
    for (int r = 0; r < RMAX; ++r) {
        const float sv = sub16_sum(acc[r]);
        if (sl == 0 && h < nh) ap.sink[(size_t) r * nh + h] = sv;
    }
}

// Raw QKV projection (`fuse_prep == false`) INT8-WMMA (`Block=256`, 16 rows/CTA).
template <int RMAX>
__global__ void __launch_bounds__(256, 4) q8_soa_wmma_qkv_raw_hip_kernel(
        const int8_t* __restrict__ proj_qs,
        const uint16_t* __restrict__ proj_d,
        const Q81* __restrict__ xq0,
        const Q81* __restrict__ xq1,
        const Q81* __restrict__ xq2,
        bool seg_inputs,
        AttnPrep ap) {
    __shared__ __align__(16) WmmaSoaSmem<RMAX> sm;

    const int tid = (int) threadIdx.x;
    const int ld_r = tid >> 4;
    const int r = tid >> 4;
    const int row = tid & 15;
    const bool has_out = (tid < 16 * RMAX);
    const int bx = (int) blockIdx.x;

    const int kvh = ap.kv_heads;
    const int nh = kvh * 3;
    const int proj_q = nh * (kHeadDim * 2 + kRel + 1);
    const int proj_kv = kvh * (kHeadDim + kConv);
    const int n_q_ctas = (proj_q + 15) / 16;
    const int n_kv_ctas = (proj_kv + 15) / 16;

    int seg_row0 = 0, seg_len = 0, mat_row0 = 0;
    const Q81* x_src = xq0;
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
        x_src = seg_inputs ? xq1 : xq0;
        y_dst = const_cast<float*>(ap.yk);
        y_ld = ap.ldk;
    } else {
        seg_row0 = (bx - n_q_ctas - n_kv_ctas) * 16;
        seg_len = proj_kv;
        mat_row0 = proj_q + proj_kv;
        x_src = seg_inputs ? xq2 : xq0;
        y_dst = const_cast<float*>(ap.yv);
        y_ld = ap.ldv;
    }

    const int clamped_row = mat_row0 + min(seg_row0 + ld_r, seg_len - 1);
    wmma_gemv_row16_soa_w8<RMAX>(proj_qs, proj_d, x_src, kE, clamped_row, tid, sm);
    if (has_out && (seg_row0 + row) < seg_len) {
        y_dst[(size_t) r * y_ld + seg_row0 + row] = reduce_part8(sm.e.s_part, tid);
    }
}

// Fused QKV + decode_prepare (`fuse_prep == true`) INT8-WMMA (T=5..8, Block=256, 0 global atomics, 0 HBM Q reload):
//   - Q/K/V (1 CTA per 128-ch head, 8 warps x 16 rows, K_TILE=64, 0 split-K)
//   - Gate (32 rows/CTA, 2 warps M x 4-way split-K, K_TILE=128)
//   - R / Sink (16 rows/CTA, 1 warp M x 8-way split-K, K_TILE=256)
template <int RMAX, bool FULL>
__global__ void __launch_bounds__(256, 3) q8_soa_wmma_qkv_prep_hip_kernel(
        const int8_t* __restrict__ proj_qs,
        const uint16_t* __restrict__ proj_d,
        const Q81* __restrict__ xq0,
        const Q81* __restrict__ xq1,
        const Q81* __restrict__ xq2,
        bool seg_inputs,
        AttnPrep ap) {
    union SmemQkvI8Wmma {
        struct {
            __align__(16) uint8_t s_w[2][128][64];
            __align__(16) uint32_t s_d[2][128];
            __align__(16) uint8_t s_x[2][RMAX][64];
            __align__(16) float s_xd[2][RMAX][2];
        } qkv;
        struct {
            __align__(16) uint8_t s_w[2][32][128];
            __align__(16) uint2 s_d[2][32];
            __align__(16) uint8_t s_x[2][RMAX][128];
            __align__(16) float s_xd[2][RMAX][4];
        } gate;
        struct {
            __align__(16) uint8_t s_w[2][16][256];
            __align__(16) uint4 s_d[2][16];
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
    __shared__ __align__(16) SmemQkvI8Wmma sm;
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

    const Q81* x_src = xq0;
    if (bx >= q_end && bx < k_end) {
        x_src = seg_inputs ? xq1 : xq0;
    } else if (bx >= k_end && bx < v_end) {
        x_src = seg_inputs ? xq2 : xq0;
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
                qkv_full_dtaps_soa_inline<RMAX, false, 1, 1>(
                    proj_qs, proj_d, nullptr, nullptr, x_src, tap_base, warp, lane, s_dtaps);
            }
        }

        const int ld_r = tid >> 2;   // 0..63
        const int ld_c = tid & 3;    // 0..3
        const uint4* __restrict__ qs_ld0 = reinterpret_cast<const uint4*>(proj_qs + (size_t) (mat_base + ld_r) * kE);
        const uint4* __restrict__ qs_ld1 = reinterpret_cast<const uint4*>(proj_qs + (size_t) (mat_base + 64 + ld_r) * kE);
        const uint32_t* __restrict__ d_ld =
            (tid < 128) ? reinterpret_cast<const uint32_t*>(proj_d + (size_t) (mat_base + tid) * kEBlk32) : nullptr;

        {
            const uint4 w0 = qs_ld0[ld_c];
            const uint4 w1 = qs_ld1[ld_c];
            const uint32_t d0 = (tid < 128) ? d_ld[0] : 0u;
            Q81Prefetch<RMAX, 64, 256> xp;
            xp.load(x_src, kEBlk32, 0, tid);
            stage_w_swz<64, 128>(sm.qkv.s_w[0], ld_r, ld_c * 2, w0);
            stage_w_swz<64, 128>(sm.qkv.s_w[0], ld_r + 64, ld_c * 2, w1);
            if (tid < 128) sm.qkv.s_d[0][tid] = d0;
            xp.store(sm.qkv.s_x[0], sm.qkv.s_xd[0], tid);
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
            uint4 nw0{}, nw1{};
            uint32_t nd0 = 0u;
            Q81Prefetch<RMAX, 64, 256> xp_nxt;
            const bool has_next = (step + 1 < kSteps);
            if (has_next) {
                const int ns = step + 1;
                nw0 = qs_ld0[ns * 4 + ld_c];
                nw1 = qs_ld1[ns * 4 + ld_c];
                if (tid < 128) nd0 = d_ld[ns];
                xp_nxt.load(x_src, kEBlk32, ns * 2, tid);
                __builtin_amdgcn_sched_barrier(0);
            }

            const uint32_t dp = sm.qkv.s_d[buf][rw];
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const float dw = fp16_from_u32_shifted(dp, b ? 16u : 0u);
                const int k8_lo = b * 4 + hi_l;
                const int k8_hi = b * 4 + 2 + hi_l;
                const i32x2_t a_lo = (l16 < RMAX) ? load_lds_i8x8_swz(sm.qkv.s_x[buf][l16], l16, k8_lo) : i32x2_t{0, 0};
                const i32x2_t a_hi = (l16 < RMAX) ? load_lds_i8x8_swz(sm.qkv.s_x[buf][l16], l16, k8_hi) : i32x2_t{0, 0};
                const i32x2_t b_lo = load_lds_i8x8_swz(sm.qkv.s_w[buf][rw], rw, k8_lo);
                const i32x2_t b_hi = load_lds_i8x8_swz(sm.qkv.s_w[buf][rw], rw, k8_hi);
                const i32x8_t zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
                const i32x8_t si_lo =
                    __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_lo, true, b_lo, zero8, false);
                const i32x8_t si_hi =
                    __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_hi, true, b_hi, zero8, false);
                if constexpr (RMAX <= 8) {
                    if (hi_l == 0) {
#pragma unroll
                        for (int r = 0; r < RMAX; ++r) {
                            acc[r] = fmaf(dw * sm.qkv.s_xd[buf][r][b], static_cast<float>(si_lo[r] + si_hi[r]), acc[r]);
                        }
                    }
                } else {
                    const int r_base = hi_l * 8;
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const int r = r_base + q;
                        if (r < RMAX) {
                            acc[q] = fmaf(dw * sm.qkv.s_xd[buf][r][b],
                                          static_cast<float>(si_lo[q] + si_hi[q]), acc[q]);
                        }
                    }
                }
            }

            if (has_next) {
                const int nbuf = buf ^ 1;
                stage_w_swz<64, 128>(sm.qkv.s_w[nbuf], ld_r, ld_c * 2, nw0);
                stage_w_swz<64, 128>(sm.qkv.s_w[nbuf], ld_r + 64, ld_c * 2, nw1);
                if (tid < 128) sm.qkv.s_d[nbuf][tid] = nd0;
                xp_nxt.store(sm.qkv.s_x[nbuf], sm.qkv.s_xd[nbuf], tid);
                buf = nbuf;
                lds_barrier();
            }
        }

        lds_barrier();
        const int d = warp * 16 + l16;
        if (is_q) {
            const float qs = ap.q_scale[h_or_g * kHeadDim + d];
            if constexpr (RMAX <= 8) {
                if (hi_l == 0) {
#pragma unroll
                    for (int r = 0; r < RMAX; ++r) sm.ep.s_ep[r][d] = acc[r] * qs;
                }
            } else {
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int r = hi_l * 8 + q;
                    if (r < RMAX) sm.ep.s_ep[r][d] = acc[q] * qs;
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

        if constexpr (RMAX <= 8) {
            if (hi_l == 0) {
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
                const float inv_k = FULL ? (1.0f / 3.0f) : rsqrtf((float) kConv + 1.0f);
#pragma unroll
                for (int r = 0; r < RMAX; ++r) {
                    float conv_acc = 0.0f;
#pragma unroll
                    for (int j = 0; j < kConv; ++j) {
                        const float x_in = (r - j >= 0) ? acc[r - j] : hist[j - r - 1];
                        float t = wt[j];
                        if constexpr (FULL) t += s_dtaps[r][j];
                        conv_acc = fmaf(t, x_in, conv_acc);
                    }
                    const float v_conv = (conv_acc + acc[r]) * inv_k;
                    ring[(size_t) (ap.pos[r] % kConvRing) * ring_w + c_chan] = acc[r];
                    sm.ep.s_ep[r][d] = v_conv;
                }
            }
            lds_barrier();
        } else {
            // RMAX = 9..16: stage raw acc[0..RMAX-1] in sm.ep.s_ep first so hi_l=1 reads r-j across hi_l=0 safely.
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int r = hi_l * 8 + q;
                if (r < RMAX) sm.ep.s_ep[r][d] = acc[q];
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
        const int wm = warp >> 2;
        const int wk = warp & 3;
        const int ld_r = tid >> 3;   // 0..31
        const int ld_c = tid & 7;    // 0..7
        const uint4* __restrict__ qs_ld = reinterpret_cast<const uint4*>(proj_qs + (size_t) (mat_row0 + ld_r) * kE);
        const uint2* __restrict__ d_ld =
            (tid < 32) ? reinterpret_cast<const uint2*>(proj_d + (size_t) (mat_row0 + tid) * kEBlk32) : nullptr;

        {
            const uint4 w0 = qs_ld[ld_c];
            const uint2 d0 = (tid < 32) ? d_ld[0] : make_uint2(0u, 0u);
            Q81Prefetch<RMAX, 128, 256> xp;
            xp.load(x_src, kEBlk32, 0, tid);
            stage_w_swz<128, 32>(sm.gate.s_w[0], ld_r, ld_c * 2, w0);
            if (tid < 32) sm.gate.s_d[0][tid] = d0;
            xp.store(sm.gate.s_x[0], sm.gate.s_xd[0], tid);
        }
        lds_barrier();

        constexpr int kAccRowsG = (RMAX <= 8) ? RMAX : 8;
        float acc[kAccRowsG];
#pragma unroll
        for (int r = 0; r < kAccRowsG; ++r) acc[r] = 0.0f;

        const int rw = wm * 16 + l16;
        int buf = 0;
        constexpr int kSteps = kE / 128;   // 18
#pragma unroll 1
        for (int step = 0; step < kSteps; ++step) {
            uint4 nw{};
            uint2 nd = make_uint2(0u, 0u);
            Q81Prefetch<RMAX, 128, 256> xp_nxt;
            const bool has_next = (step + 1 < kSteps);
            if (has_next) {
                const int ns = step + 1;
                nw = qs_ld[ns * 8 + ld_c];
                if (tid < 32) nd = d_ld[ns];
                xp_nxt.load(x_src, kEBlk32, ns * 4, tid);
                __builtin_amdgcn_sched_barrier(0);
            }

            const uint2 dp = sm.gate.s_d[buf][rw];
            const uint32_t d_pair = (wk >> 1) ? dp.y : dp.x;
            const float dw = fp16_from_u32_shifted(d_pair, (wk & 1) ? 16u : 0u);
            const int k8_lo = wk * 4 + hi_l;
            const int k8_hi = wk * 4 + 2 + hi_l;
            const i32x2_t a_lo = (l16 < RMAX) ? load_lds_i8x8_swz(sm.gate.s_x[buf][l16], l16, k8_lo) : i32x2_t{0, 0};
            const i32x2_t a_hi = (l16 < RMAX) ? load_lds_i8x8_swz(sm.gate.s_x[buf][l16], l16, k8_hi) : i32x2_t{0, 0};
            const i32x2_t b_lo = load_lds_i8x8_swz(sm.gate.s_w[buf][rw], rw, k8_lo);
            const i32x2_t b_hi = load_lds_i8x8_swz(sm.gate.s_w[buf][rw], rw, k8_hi);
            const i32x8_t zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
            const i32x8_t si_lo =
                __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_lo, true, b_lo, zero8, false);
            const i32x8_t si_hi =
                __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_hi, true, b_hi, zero8, false);
            if constexpr (RMAX <= 8) {
                if (hi_l == 0) {
#pragma unroll
                    for (int r = 0; r < RMAX; ++r) {
                        acc[r] = fmaf(dw * sm.gate.s_xd[buf][r][wk], static_cast<float>(si_lo[r] + si_hi[r]), acc[r]);
                    }
                }
            } else {
                const int r_base = hi_l * 8;
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int r = r_base + q;
                    if (r < RMAX) {
                        acc[q] = fmaf(dw * sm.gate.s_xd[buf][r][wk],
                                      static_cast<float>(si_lo[q] + si_hi[q]), acc[q]);
                    }
                }
            }

            if (has_next) {
                const int nbuf = buf ^ 1;
                stage_w_swz<128, 32>(sm.gate.s_w[nbuf], ld_r, ld_c * 2, nw);
                if (tid < 32) sm.gate.s_d[nbuf][tid] = nd;
                xp_nxt.store(sm.gate.s_x[nbuf], sm.gate.s_xd[nbuf], tid);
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
            const float v = sm.s_part_g[r][row][0] + sm.s_part_g[r][row][1] +
                            sm.s_part_g[r][row][2] + sm.s_part_g[r][row][3];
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
    const int ld_r = tid >> 4;
    const int ld_c = tid & 15;
    const int clamped_row = mat_base + min(seg_row0 + ld_r, seg_len - 1);
    const uint4* __restrict__ qs_ld = reinterpret_cast<const uint4*>(proj_qs + (size_t) clamped_row * kE);
    const uint4* __restrict__ d_ld = (tid < 16)
        ? reinterpret_cast<const uint4*>(proj_d + (size_t) (mat_base + min(seg_row0 + tid, seg_len - 1)) * kEBlk32)
        : nullptr;

    {
        const uint4 w0 = qs_ld[ld_c];
        const uint4 d0 = (tid < 16) ? d_ld[0] : make_uint4(0u, 0u, 0u, 0u);
        Q81Prefetch<RMAX, 256, 256> xp;
        xp.load(x_src, kEBlk32, 0, tid);
        stage_w_swz<256, 16>(sm.rs.s_w[0], ld_r, ld_c * 2, w0);
        if (tid < 16) sm.rs.s_d[0][tid] = d0;
        xp.store(sm.rs.s_x[0], sm.rs.s_xd[0], tid);
    }
    lds_barrier();

    constexpr int kAccRowsRS = (RMAX <= 8) ? RMAX : 8;
    float acc[kAccRowsRS];
#pragma unroll
    for (int r = 0; r < kAccRowsRS; ++r) acc[r] = 0.0f;

    int buf = 0;
    constexpr int kSteps = kE / 256;   // 9
#pragma unroll 1
    for (int step = 0; step < kSteps; ++step) {
        uint4 nw{};
        uint4 nd = make_uint4(0u, 0u, 0u, 0u);
        Q81Prefetch<RMAX, 256, 256> xp_nxt;
        const bool has_next = (step + 1 < kSteps);
        if (has_next) {
            const int ns = step + 1;
            nw = qs_ld[ns * 16 + ld_c];
            if (tid < 16) nd = d_ld[ns];
            xp_nxt.load(x_src, kEBlk32, ns * 8, tid);
            __builtin_amdgcn_sched_barrier(0);
        }

        const uint4 dp4 = sm.rs.s_d[buf][l16];
        const uint32_t dp_arr[4] = {dp4.x, dp4.y, dp4.z, dp4.w};
        const float dw = fp16_from_u32_shifted(dp_arr[warp >> 1], (warp & 1) ? 16u : 0u);
        const int k8_lo = warp * 4 + hi_l;
        const int k8_hi = warp * 4 + 2 + hi_l;
        const i32x2_t a_lo = (l16 < RMAX) ? load_lds_i8x8_swz(sm.rs.s_x[buf][l16], l16, k8_lo) : i32x2_t{0, 0};
        const i32x2_t a_hi = (l16 < RMAX) ? load_lds_i8x8_swz(sm.rs.s_x[buf][l16], l16, k8_hi) : i32x2_t{0, 0};
        const i32x2_t b_lo = load_lds_i8x8_swz(sm.rs.s_w[buf][l16], l16, k8_lo);
        const i32x2_t b_hi = load_lds_i8x8_swz(sm.rs.s_w[buf][l16], l16, k8_hi);
        const i32x8_t zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
        const i32x8_t si_lo =
            __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_lo, true, b_lo, zero8, false);
        const i32x8_t si_hi =
            __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_hi, true, b_hi, zero8, false);
        if constexpr (RMAX <= 8) {
            if (hi_l == 0) {
#pragma unroll
                for (int r = 0; r < RMAX; ++r) {
                    acc[r] = fmaf(dw * sm.rs.s_xd[buf][r][warp], static_cast<float>(si_lo[r] + si_hi[r]), acc[r]);
                }
            }
        } else {
            const int r_base = hi_l * 8;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int r = r_base + q;
                if (r < RMAX) {
                    acc[q] = fmaf(dw * sm.rs.s_xd[buf][r][warp],
                                  static_cast<float>(si_lo[q] + si_hi[q]), acc[q]);
                }
            }
        }

        if (has_next) {
            const int nbuf = buf ^ 1;
            stage_w_swz<256, 16>(sm.rs.s_w[nbuf], ld_r, ld_c * 2, nw);
            if (tid < 16) sm.rs.s_d[nbuf][tid] = nd;
            xp_nxt.store(sm.rs.s_x[nbuf], sm.rs.s_xd[nbuf], tid);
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
        float sum8 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum8 += sm.s_part_rs[r][d][w];
        if (is_r) {
            const float rv = sum8 * ap.r_scale[blk_idx * kRel + d];
            const float rs = sub16_sum(rv * rv);
            const float tau = FULL ? s_tau[r] : 1.0f;
            const float fr = fminf(ap.rel_clip / (sqrtf(rs) + 1e-6f), 1.0f) * tau;
            ap.r[((size_t) r * nh + blk_idx) * kRel + d] = rv * fr;
        } else if (seg_row0 + d < nh) {
            ap.sink[(size_t) r * nh + seg_row0 + d] = sum8;
        }
    }
}

// ---- 3. Dense OUT (`out_q8_soa`) + Optional #6B Direct P2P Push ------------------------------------------------

struct P2pSlots4 {
    float* slots[4];
};

struct P2pTails4 {
    const uint32_t* tails[4];
    bool sys_wb;
};

// Grid = (192, 1, 1), Block = (192, 1, 1): 12 rows/CTA, 16 lanes/row, exact 3.00 waves on 64 CUs, 0 tail wave.
template <int RMAX, bool DIRECT_PUSH, bool PUSH_FP16, int K_COLS>
__global__ void __attribute__((
    amdgpu_flat_work_group_size(192, 192),
    amdgpu_waves_per_eu(6, 12)))
q8_soa_out_decode_hip_kernel(
        const int8_t* __restrict__ out_qs,
        const uint16_t* __restrict__ out_d,
        const Q81* __restrict__ xo_q8_1,
        float* __restrict__ o_out,
        P2pSlots4 peer_slots,
        P2pTails4 peer_tails,
        uint32_t* __restrict__ seq_d,
        uint32_t* __restrict__ done_d,
        uint32_t* __restrict__ peer_flag) {
    constexpr int kNb = K_COLS / 32;        // 48 (TP2) or 96 (1-GPU)
    constexpr int kSteps = K_COLS / 256;    // 6 (TP2) or 12 (1-GPU), even
    constexpr int kXqStride = K_COLS / 4 + 4;
    static_assert((kSteps & 1) == 0 && kSteps >= 2, "kSteps must be even >= 2");
    __shared__ __align__(16) uint32_t s_xq[RMAX][kXqStride];
    __shared__ __align__(16) float s_xd[RMAX][kNb];
    __shared__ __align__(16) float s_out[RMAX][12];
    __shared__ uint32_t sh_s;

    const int tid = (int) threadIdx.x;
    const int local_row = tid >> 4;   // 0..11
    const int sl = tid & 15;          // 0..15
    const int row = (int) blockIdx.x * 12 + local_row;

    stage_q8_1_lds_strided<192, RMAX, kNb, kXqStride, kNb>(xo_q8_1, tid, s_xq, s_xd);
    if constexpr (DIRECT_PUSH) {
        if (tid == 0) {
            sh_s = __hip_atomic_load(seq_d, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        }
    }
    lds_barrier();

    const uint4* __restrict__ qs_row = reinterpret_cast<const uint4*>(out_qs + (size_t) row * K_COLS);
    const uint32_t* __restrict__ d_row_u32 = reinterpret_cast<const uint32_t*>(out_d + (size_t) row * kNb);
    const uint32_t d_shift = static_cast<uint32_t>((sl & 2) << 3);
    const int d_lane = sl >> 2;
    const int b_sub = sl >> 1;

    float acc[RMAX];
#pragma unroll
    for (int r = 0; r < RMAX; ++r) acc[r] = 0.0f;

    uint4 wq0 = qs_row[sl];
    uint32_t dp0 = d_row_u32[d_lane];
#pragma unroll 1
    for (int k = 0; k < kSteps - 2; k += 2) {
        const uint4 wq1 = qs_row[(k + 1) * 16 + sl];
        const uint32_t dp1 = d_row_u32[(k + 1) * 4 + d_lane];
        __builtin_amdgcn_sched_barrier(0);
        dot16_q8_lds_step<RMAX, kXqStride, kNb>(wq0, dp0, d_shift, s_xq, s_xd,
                                                k * 16 + sl, k * 8 + b_sub, acc);
        wq0 = qs_row[(k + 2) * 16 + sl];
        dp0 = d_row_u32[(k + 2) * 4 + d_lane];
        __builtin_amdgcn_sched_barrier(0);
        dot16_q8_lds_step<RMAX, kXqStride, kNb>(wq1, dp1, d_shift, s_xq, s_xd,
                                                (k + 1) * 16 + sl, (k + 1) * 8 + b_sub, acc);
    }
    const uint4 wq1 = qs_row[(kSteps - 1) * 16 + sl];
    const uint32_t dp1 = d_row_u32[(kSteps - 1) * 4 + d_lane];
    __builtin_amdgcn_sched_barrier(0);
    dot16_q8_lds_step<RMAX, kXqStride, kNb>(wq0, dp0, d_shift, s_xq, s_xd,
                                            (kSteps - 2) * 16 + sl, (kSteps - 2) * 8 + b_sub, acc);
    __builtin_amdgcn_sched_barrier(0);
    dot16_q8_lds_step<RMAX, kXqStride, kNb>(wq1, dp1, d_shift, s_xq, s_xd,
                                            (kSteps - 1) * 16 + sl, (kSteps - 1) * 8 + b_sub, acc);
    __builtin_amdgcn_sched_barrier(0);

    if constexpr (!DIRECT_PUSH && RMAX == 1) {
        const float v = sub16_sum(acc[0]);
        if (sl == 0) o_out[row] = v;
        return;
    }

#pragma unroll 1
    for (int r = 0; r < RMAX; ++r) {
        const float v = sub16_sum(acc[r]);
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
                sys_wb_fence(peer_tails.sys_wb);
                const int slot = static_cast<int>(s & 3u);
                const uint32_t* ack_ptr = peer_tails.tails[slot];
                if (!ack_ptr) {
                    if constexpr (PUSH_FP16) {
                        ack_ptr = reinterpret_cast<const uint32_t*>(
                            reinterpret_cast<const uint16_t*>(peer_slots.slots[slot]) + (size_t) RMAX * kE - 2);
                    } else {
                        ack_ptr = reinterpret_cast<const uint32_t*>(
                            peer_slots.slots[slot] + (size_t) RMAX * kE - 1);
                    }
                }
                const uint32_t ack = __hip_atomic_load(ack_ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                asm volatile("" : : "r"(ack) : "memory");
                __hip_atomic_store(peer_flag, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    }
}

// Grid = (144, 1, 1), Block = (256, 1, 1): 16 rows/CTA, 8-warp 0-LDS-X INT8-WMMA SoA Dense OUT + optional #6B direct push.
template <int RMAX, bool DIRECT_PUSH, bool PUSH_FP16, int K_COLS>
__global__ void __launch_bounds__(256, 4)
q8_soa_wmma_out_decode_hip_kernel(
        const int8_t* __restrict__ out_qs,
        const uint16_t* __restrict__ out_d,
        const Q81* __restrict__ xo_q8_1,
        float* __restrict__ o_out,
        P2pSlots4 peer_slots,
        P2pTails4 peer_tails,
        uint32_t* __restrict__ seq_d,
        uint32_t* __restrict__ done_d,
        uint32_t* __restrict__ peer_flag) {
    __shared__ __align__(16) WmmaSoaSmem<RMAX> sm;
    __shared__ uint32_t sh_s;

    const int tid = (int) threadIdx.x;
    const int ld_r = tid >> 4;
    const int load_row = (int) blockIdx.x * 16 + ld_r;

    if constexpr (DIRECT_PUSH) {
        if (tid == 0) {
            sh_s = __hip_atomic_load(seq_d, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        }
    }

    wmma_gemv_row16_soa_w8<RMAX>(out_qs, out_d, xo_q8_1, K_COLS, load_row, tid, sm);

    // Disjoint sm.e.s_part and sm.e.s_out_2d saves a barrier before s_out_2d write.
    if (tid < 16 * RMAX) {
        sm.e.s_out_2d[tid >> 4][tid & 15] = reduce_part8(sm.e.s_part, tid);
    }
    lds_barrier();

    constexpr int n_vec = RMAX * 4;
    if (tid < n_vec) {
        const int r = tid >> 2;
        const int q4 = tid & 3;
        const int col = (int) blockIdx.x * 16 + q4 * 4;
        const float4 v = *reinterpret_cast<const float4*>(&sm.e.s_out_2d[r][q4 * 4]);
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
                sys_wb_fence(peer_tails.sys_wb);
                const int slot = static_cast<int>(s & 3u);
                const uint32_t* ack_ptr = peer_tails.tails[slot];
                if (!ack_ptr) {
                    if constexpr (PUSH_FP16) {
                        ack_ptr = reinterpret_cast<const uint32_t*>(
                            reinterpret_cast<const uint16_t*>(peer_slots.slots[slot]) + (size_t) RMAX * kE - 2);
                    } else {
                        ack_ptr = reinterpret_cast<const uint32_t*>(
                            peer_slots.slots[slot] + (size_t) RMAX * kE - 1);
                    }
                }
                const uint32_t ack = __hip_atomic_load(ack_ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                asm volatile("" : : "r"(ack) : "memory");
                __hip_atomic_store(peer_flag, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    }
}

// ---- 4. SoA LM Head Decode + Fused Softcap + Coalesced Scatter -------------------------------------------------

// 1-column fast DP4A SoA LM Head kernel: Block=256 (8 warps = 8 rows/CTA), grid-stride capped by BASALT_Q80_MMA_MAX_GRID.
template <int FIXED_NIN>
__global__ void __launch_bounds__(256, 4) q8_soa_head_scatter_dp4a_1col_kernel(
        const int8_t* __restrict__ head_qs,
        const uint16_t* __restrict__ head_d,
        const Q81* __restrict__ x_q8_1,
        float* __restrict__ dst,
        int n_in, int n_out, float softcap, int dst_off) {
    constexpr bool kUseLdsX = (FIXED_NIN > 0);
    constexpr int kNbFixed = kUseLdsX ? (FIXED_NIN / 32) : 1;
    constexpr int kXqStride = kUseLdsX ? (FIXED_NIN / 4 + 4) : 1;
    constexpr int kXdStride = kUseLdsX ? (kNbFixed + 2) : 1;
    __shared__ __align__(16) uint32_t s_xq[1][kXqStride];
    __shared__ __align__(16) float s_xd[1][kXdStride];
    __shared__ __align__(16) float s_out[8];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d_lane = lane >> 3;
    const int b_sub = lane >> 2;
    const int k_in = kUseLdsX ? FIXED_NIN : n_in;
    const int nb = k_in >> 5;
    const int kSteps = k_in >> 8;
    const int n_blocks = (n_out + 7) >> 3;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    if constexpr (kUseLdsX) {
        stage_q8_1_lds_strided<256, 1, kNbFixed, kXqStride, kXdStride>(x_q8_1, tid, s_xq, s_xd);
        lds_barrier();
    }

    for (int blk_g = (int) blockIdx.x; blk_g < n_blocks; blk_g += (int) gridDim.x) {
        const int row0 = blk_g * 8;
        const int row_idx = min(row0 + warp, n_out - 1);
        const uint2* __restrict__ qs_row = reinterpret_cast<const uint2*>(head_qs + (size_t) row_idx * k_in);
        const uint32_t* __restrict__ d_row_u32 = reinterpret_cast<const uint32_t*>(head_d + (size_t) row_idx * nb);
        const uint32_t d_shift = static_cast<uint32_t>((lane & 4) << 2);

        float acc = 0.0f;
        auto step8 = [&](uint2 wq, uint32_t dp, int k) {
            const float dw = fp16_from_u32_shifted(dp, d_shift);
            const int chunk8 = k * 32 + lane;
            const int blk = k * 8 + b_sub;
            uint2 xq;
            float dx;
            if constexpr (kUseLdsX) {
                xq = *reinterpret_cast<const uint2*>(&s_xq[0][chunk8 * 2]);
                dx = s_xd[0][blk];
            } else {
                const Q81* __restrict__ xb = x_q8_1 + blk;
                const int* __restrict__ xp = reinterpret_cast<const int*>(xb->qs);
                const int off = (lane & 3) * 2;
                xq = make_uint2(static_cast<uint32_t>(xp[off]), static_cast<uint32_t>(xp[off + 1]));
                dx = __low2float(xb->ds);
            }
            int sumi = DP4A(static_cast<int>(wq.x), static_cast<int>(xq.x), 0);
            sumi = DP4A(static_cast<int>(wq.y), static_cast<int>(xq.y), sumi);
            acc = fmaf(dw * dx, static_cast<float>(sumi), acc);
        };

        uint2 wq0 = qs_row[lane];
        uint32_t dp0 = d_row_u32[d_lane];
        int k = 0;
#pragma unroll 1
        for (; k + 1 < kSteps; k += 2) {
            const uint2 wq1 = qs_row[(k + 1) * 32 + lane];
            const uint32_t dp1 = d_row_u32[(k + 1) * 4 + d_lane];
            __builtin_amdgcn_sched_barrier(0);
            step8(wq0, dp0, k);
            if (k + 2 < kSteps) {
                wq0 = qs_row[(k + 2) * 32 + lane];
                dp0 = d_row_u32[(k + 2) * 4 + d_lane];
            }
            __builtin_amdgcn_sched_barrier(0);
            step8(wq1, dp1, k + 1);
        }
        if (k < kSteps) {
            step8(wq0, dp0, k);
        }

        float v = warp_sum_f32(acc);
        if (softcap > 0.0f) {
            v = softcap * fast_tanhf(v * inv_cap);
        }
        lds_barrier();
        if (lane == 0) s_out[warp] = v;
        lds_barrier();

        const uintptr_t base_addr = reinterpret_cast<uintptr_t>(dst + dst_off + row0);
        const bool aligned16 = (row0 + 8 <= n_out) && ((base_addr & 15u) == 0u);
        const bool aligned8 = ((base_addr & 7u) == 0u);
        if (aligned16) {
            if (tid < 2) {
                const float* sp = s_out + tid * 4;
                *reinterpret_cast<float4*>(dst + dst_off + row0 + tid * 4) = make_float4(sp[0], sp[1], sp[2], sp[3]);
            }
        } else if (aligned8) {
            if (tid < 4) {
                const int r = row0 + tid * 2;
                if (r + 2 <= n_out) {
                    const float* sp = s_out + tid * 2;
                    *reinterpret_cast<float2*>(dst + dst_off + r) = make_float2(sp[0], sp[1]);
                } else if (r < n_out) {
                    dst[dst_off + r] = s_out[tid * 2];
                }
            }
        } else if (tid < 8) {
            if (row0 + tid < n_out) dst[dst_off + row0 + tid] = s_out[tid];
        }
    }
}

// Multi-column (ncols = 2..8) 8-warp 0-LDS-X INT8-WMMA SoA LM Head kernel: Block=256, 16 rows/CTA, grid-stride loop.
template <int RMAX, int FIXED_NIN>
__global__ void __launch_bounds__(256, 4) q8_soa_wmma_head_scatter_hip_kernel(
        const int8_t* __restrict__ head_qs,
        const uint16_t* __restrict__ head_d,
        const Q81* __restrict__ x_q8_1,
        float* __restrict__ dst,
        int n_in, int n_out, float softcap, int dst_stride, int dst_off) {
    __shared__ __align__(16) WmmaSoaSmem<RMAX> sm;

    const int tid = (int) threadIdx.x;
    const int ld_r = tid >> 4;
    const int k_in = (FIXED_NIN > 0) ? FIXED_NIN : n_in;
    const int n_blocks = (n_out + 15) >> 4;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

#pragma unroll 1
    for (int blk = (int) blockIdx.x; blk < n_blocks; blk += (int) gridDim.x) {
        const int row0 = blk * 16;
        const int load_row = min(row0 + ld_r, n_out - 1);
        wmma_gemv_row16_soa_w8<RMAX>(head_qs, head_d, x_q8_1, k_in, load_row, tid, sm);

        // Disjoint sm.e.s_part and sm.e.s_out avoids an extra barrier before writing sm.e.s_out.
        if (tid < 16 * RMAX) {
            float out_v = reduce_part8(sm.e.s_part, tid);
            if (softcap > 0.0f) {
                out_v = softcap * fast_tanhf(out_v * inv_cap);
            }
            sm.e.s_out[tid] = out_v;
        }
        lds_barrier();

        const uintptr_t base_addr = reinterpret_cast<uintptr_t>(dst + dst_off + row0);
        const bool aligned16 = (row0 + 16 <= n_out) && ((base_addr & 15u) == 0u) && ((dst_stride & 3) == 0);
        const bool aligned8 = ((base_addr & 7u) == 0u) && ((dst_stride & 1) == 0);
        if (aligned16) {
            if (tid < 4 * RMAX) {
                const int q = tid & 3;
                const int c = tid >> 2;
                const float* sp = sm.e.s_out + c * 16 + q * 4;
                float* dp = dst + (size_t) c * dst_stride + dst_off + row0 + q * 4;
                *reinterpret_cast<float4*>(dp) = make_float4(sp[0], sp[1], sp[2], sp[3]);
            }
        } else if (aligned8) {
            if (tid < 8 * RMAX) {
                const int q = tid & 7;
                const int c = tid >> 3;
                const int r = row0 + q * 2;
                if (r + 2 <= n_out) {
                    const float* sp = sm.e.s_out + c * 16 + q * 2;
                    float* dp = dst + (size_t) c * dst_stride + dst_off + r;
                    *reinterpret_cast<float2*>(dp) = make_float2(sp[0], sp[1]);
                } else if (r < n_out) {
                    dst[(size_t) c * dst_stride + dst_off + r] = sm.e.s_out[c * 16 + q * 2];
                }
            }
        } else if (tid < 16 * RMAX) {
            const int row = tid & 15;
            const int c = tid >> 4;
            if (row0 + row < n_out) {
                dst[(size_t) c * dst_stride + dst_off + row0 + row] = sm.e.s_out[tid];
            }
        }
        if (blk + (int) gridDim.x < n_blocks) {
            lds_barrier();
        }
    }
}

// ---- Launch Dispatchers ----------------------------------------------------------------------------------------

template <int RMAX>
void launch_qkv_prep(const int8_t* proj_qs, const uint16_t* proj_d,
                     const Q81* xq0, const Q81* xq1, const Q81* xq2, bool seg_inputs,
                     const AttnPrep& ap, bool fuse_prep, cudaStream_t s) {
    const int kvh = ap.kv_heads;
    const int nh = kvh * 3;
    if constexpr (RMAX >= 2) {
        if (RMAX > 8 || RMAX >= q8_soa_wmma_min_t()) {
            if (fuse_prep) {
                const unsigned grid_x = static_cast<unsigned>(nh + 2 * kvh + nh * 5 + ((nh + 15) / 16));
                if (ap.full) {
                    q8_soa_wmma_qkv_prep_hip_kernel<RMAX, true><<<grid_x, 256, 0, s>>>(
                        proj_qs, proj_d, xq0, xq1, xq2, seg_inputs, ap);
                    ck(cudaGetLastError(), "q8_soa_wmma_qkv_prep_hip_kernel<full>");
                } else {
                    q8_soa_wmma_qkv_prep_hip_kernel<RMAX, false><<<grid_x, 256, 0, s>>>(
                        proj_qs, proj_d, xq0, xq1, xq2, seg_inputs, ap);
                    ck(cudaGetLastError(), "q8_soa_wmma_qkv_prep_hip_kernel<swa>");
                }
            } else {
                const int proj_q = nh * (kHeadDim * 2 + kRel + 1);
                const int proj_kv = kvh * (kHeadDim + kConv);
                const unsigned grid_x = static_cast<unsigned>((proj_q + 15) / 16 + 2 * ((proj_kv + 15) / 16));
                q8_soa_wmma_qkv_raw_hip_kernel<RMAX><<<grid_x, 256, 0, s>>>(
                    proj_qs, proj_d, xq0, xq1, xq2, seg_inputs, ap);
                ck(cudaGetLastError(), "q8_soa_wmma_qkv_raw_hip_kernel");
            }
            return;
        }
    }
    if constexpr (RMAX <= 8) {
        if (fuse_prep) {
            const unsigned grid_x = static_cast<unsigned>(nh + 2 * kvh + nh * 5 + ((nh + 15) / 16));
            if (ap.full) {
                q8_soa_qkv_prep_hip_kernel<RMAX, true><<<grid_x, 256, 0, s>>>(
                    proj_qs, proj_d, xq0, xq1, xq2, seg_inputs, ap);
                ck(cudaGetLastError(), "q8_soa_qkv_prep_hip_kernel<full>");
            } else {
                q8_soa_qkv_prep_hip_kernel<RMAX, false><<<grid_x, 256, 0, s>>>(
                    proj_qs, proj_d, xq0, xq1, xq2, seg_inputs, ap);
                ck(cudaGetLastError(), "q8_soa_qkv_prep_hip_kernel<swa>");
            }
        } else {
            const int proj_q = nh * (kHeadDim * 2 + kRel + 1);
            const int proj_kv = kvh * (kHeadDim + kConv);
            const unsigned grid_x = static_cast<unsigned>((proj_q + 15) / 16 + 2 * ((proj_kv + 15) / 16));
            q8_soa_qkv_raw_dp4a_hip_kernel<RMAX><<<grid_x, 128, 0, s>>>(
                proj_qs, proj_d, xq0, xq1, xq2, seg_inputs, ap);
            ck(cudaGetLastError(), "q8_soa_qkv_raw_dp4a_hip_kernel");
        }
    }
}

template <int RMAX, int K_COLS>
void launch_out_decode_k(const int8_t* out_qs, const uint16_t* out_d,
                         const Q81* xo_q8_1, float* o_out,
                         const Q8SoaOutDirectPush& push, cudaStream_t s) {
    P2pSlots4 ps{};
    P2pTails4 pt{};
    if constexpr (RMAX >= 2) {
        if (RMAX > 8 || RMAX >= q8_soa_wmma_min_t()) {
            if constexpr (K_COLS == 1536) {
                if (push.enabled) {
                    pt.sys_wb = q8_soa_sys_wb_enabled();
                    for (int i = 0; i < 4; ++i) {
                        ps.slots[i] = push.peer_pa1_in[i];
                        pt.tails[i] = push.peer_tail[i];
                    }
                    if (push.decode_fp16) {
                        q8_soa_wmma_out_decode_hip_kernel<RMAX, true, true, 1536><<<144u, 256, 0, s>>>(
                            out_qs, out_d, xo_q8_1, o_out, ps, pt,
                            push.pa1_seq_d, push.pa1_done_d, push.peer_pa1_flag);
                        ck(cudaGetLastError(), "q8_soa_wmma_out_decode_hip_kernel<1536,push,fp16>");
                        return;
                    }
                    q8_soa_wmma_out_decode_hip_kernel<RMAX, true, false, 1536><<<144u, 256, 0, s>>>(
                        out_qs, out_d, xo_q8_1, o_out, ps, pt,
                        push.pa1_seq_d, push.pa1_done_d, push.peer_pa1_flag);
                    ck(cudaGetLastError(), "q8_soa_wmma_out_decode_hip_kernel<1536,push,fp32>");
                    return;
                }
            }
            q8_soa_wmma_out_decode_hip_kernel<RMAX, false, false, K_COLS><<<144u, 256, 0, s>>>(
                out_qs, out_d, xo_q8_1, o_out, ps, pt, nullptr, nullptr, nullptr);
            ck(cudaGetLastError(), "q8_soa_wmma_out_decode_hip_kernel<local>");
            return;
        }
    }
    if constexpr (RMAX <= 8) {
        if constexpr (K_COLS == 1536) {
            if (push.enabled) {
                pt.sys_wb = q8_soa_sys_wb_enabled();
                for (int i = 0; i < 4; ++i) {
                    ps.slots[i] = push.peer_pa1_in[i];
                    pt.tails[i] = push.peer_tail[i];
                }
                if constexpr (RMAX >= 2) {
                    if (push.decode_fp16) {
                        q8_soa_out_decode_hip_kernel<RMAX, true, true, 1536><<<192u, 192, 0, s>>>(
                            out_qs, out_d, xo_q8_1, o_out, ps, pt,
                            push.pa1_seq_d, push.pa1_done_d, push.peer_pa1_flag);
                        ck(cudaGetLastError(), "q8_soa_out_decode_hip_kernel<1536,push,fp16>");
                        return;
                    }
                }
                q8_soa_out_decode_hip_kernel<RMAX, true, false, 1536><<<192u, 192, 0, s>>>(
                    out_qs, out_d, xo_q8_1, o_out, ps, pt,
                    push.pa1_seq_d, push.pa1_done_d, push.peer_pa1_flag);
                ck(cudaGetLastError(), "q8_soa_out_decode_hip_kernel<1536,push,fp32>");
                return;
            }
        }
        q8_soa_out_decode_hip_kernel<RMAX, false, false, K_COLS><<<192u, 192, 0, s>>>(
            out_qs, out_d, xo_q8_1, o_out, ps, pt, nullptr, nullptr, nullptr);
        ck(cudaGetLastError(), "q8_soa_out_decode_hip_kernel<local>");
    }
}

template <int RMAX>
void launch_out_decode(const int8_t* out_qs, const uint16_t* out_d,
                       const Q81* xo_q8_1, float* o_out, int out_cols,
                       const Q8SoaOutDirectPush& push, cudaStream_t s) {
    if (out_cols == 1536) {
        launch_out_decode_k<RMAX, 1536>(out_qs, out_d, xo_q8_1, o_out, push, s);
    } else {
        launch_out_decode_k<RMAX, 3072>(out_qs, out_d, xo_q8_1, o_out, push, s);
    }
}

template <int FIXED_NIN>
void launch_head_scatter(const int8_t* head_qs, const uint16_t* head_d,
                         const Q81* x_q8_1, float* dst, int n_in, int n_out,
                         int ncols, float softcap, int dst_stride, int dst_off, cudaStream_t s) {
    const int max_g = q80_mma_hip_max_grid();
    if (ncols == 1) {
        const int n_blocks = (n_out + 7) / 8;
        const unsigned grid_x = static_cast<unsigned>((max_g > 0 && n_blocks > max_g) ? max_g : n_blocks);
        q8_soa_head_scatter_dp4a_1col_kernel<FIXED_NIN><<<grid_x, 256, 0, s>>>(
            head_qs, head_d, x_q8_1, dst, n_in, n_out, softcap, dst_off);
        ck(cudaGetLastError(), "q8_soa_head_scatter_dp4a_1col_kernel");
        return;
    }
    const int n_blocks = (n_out + 15) / 16;
    const unsigned grid_x = static_cast<unsigned>((max_g > 0 && n_blocks > max_g) ? max_g : n_blocks);
    switch (ncols) {
        case 2:
            q8_soa_wmma_head_scatter_hip_kernel<2, FIXED_NIN><<<grid_x, 256, 0, s>>>(
                head_qs, head_d, x_q8_1, dst, n_in, n_out, softcap, dst_stride, dst_off);
            break;
        case 3:
            q8_soa_wmma_head_scatter_hip_kernel<3, FIXED_NIN><<<grid_x, 256, 0, s>>>(
                head_qs, head_d, x_q8_1, dst, n_in, n_out, softcap, dst_stride, dst_off);
            break;
        case 4:
            q8_soa_wmma_head_scatter_hip_kernel<4, FIXED_NIN><<<grid_x, 256, 0, s>>>(
                head_qs, head_d, x_q8_1, dst, n_in, n_out, softcap, dst_stride, dst_off);
            break;
        case 5:
            q8_soa_wmma_head_scatter_hip_kernel<5, FIXED_NIN><<<grid_x, 256, 0, s>>>(
                head_qs, head_d, x_q8_1, dst, n_in, n_out, softcap, dst_stride, dst_off);
            break;
        case 6:
            q8_soa_wmma_head_scatter_hip_kernel<6, FIXED_NIN><<<grid_x, 256, 0, s>>>(
                head_qs, head_d, x_q8_1, dst, n_in, n_out, softcap, dst_stride, dst_off);
            break;
        case 7:
            q8_soa_wmma_head_scatter_hip_kernel<7, FIXED_NIN><<<grid_x, 256, 0, s>>>(
                head_qs, head_d, x_q8_1, dst, n_in, n_out, softcap, dst_stride, dst_off);
            break;
        case 8:
            q8_soa_wmma_head_scatter_hip_kernel<8, FIXED_NIN><<<grid_x, 256, 0, s>>>(
                head_qs, head_d, x_q8_1, dst, n_in, n_out, softcap, dst_stride, dst_off);
            break;
        case 9:
            q8_soa_wmma_head_scatter_hip_kernel<9, FIXED_NIN><<<grid_x, 256, 0, s>>>(
                head_qs, head_d, x_q8_1, dst, n_in, n_out, softcap, dst_stride, dst_off);
            break;
        case 10:
            q8_soa_wmma_head_scatter_hip_kernel<10, FIXED_NIN><<<grid_x, 256, 0, s>>>(
                head_qs, head_d, x_q8_1, dst, n_in, n_out, softcap, dst_stride, dst_off);
            break;
        case 11:
            q8_soa_wmma_head_scatter_hip_kernel<11, FIXED_NIN><<<grid_x, 256, 0, s>>>(
                head_qs, head_d, x_q8_1, dst, n_in, n_out, softcap, dst_stride, dst_off);
            break;
        case 12:
            q8_soa_wmma_head_scatter_hip_kernel<12, FIXED_NIN><<<grid_x, 256, 0, s>>>(
                head_qs, head_d, x_q8_1, dst, n_in, n_out, softcap, dst_stride, dst_off);
            break;
        case 13:
            q8_soa_wmma_head_scatter_hip_kernel<13, FIXED_NIN><<<grid_x, 256, 0, s>>>(
                head_qs, head_d, x_q8_1, dst, n_in, n_out, softcap, dst_stride, dst_off);
            break;
        case 14:
            q8_soa_wmma_head_scatter_hip_kernel<14, FIXED_NIN><<<grid_x, 256, 0, s>>>(
                head_qs, head_d, x_q8_1, dst, n_in, n_out, softcap, dst_stride, dst_off);
            break;
        case 15:
            q8_soa_wmma_head_scatter_hip_kernel<15, FIXED_NIN><<<grid_x, 256, 0, s>>>(
                head_qs, head_d, x_q8_1, dst, n_in, n_out, softcap, dst_stride, dst_off);
            break;
        default:
            q8_soa_wmma_head_scatter_hip_kernel<16, FIXED_NIN><<<grid_x, 256, 0, s>>>(
                head_qs, head_d, x_q8_1, dst, n_in, n_out, softcap, dst_stride, dst_off);
            break;
    }
    ck(cudaGetLastError(), "q8_soa_wmma_head_scatter_hip_kernel");
}

// ---- 5. Lossless Two-Stage Bit-Plane LM Head + Opt-In Flash 2-Bit Screened LM Head ----------------------------

inline size_t align256_sz(size_t b) {
    return (b + 255u) & ~static_cast<size_t>(255u);
}

struct alignas(16) XMeta {
    float dx;
    int32_t sum_qx;
    int32_t neg3_qx;
    int32_t pos3_qx;
};

__device__ __forceinline__ uint32_t to_sortable_u32(float v) {
    if (isnan(v)) v = -INFINITY;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ float from_sortable_u32(uint32_t u) {
    if (u <= 0x00800000u) return -INFINITY;
    if (u >= 0xFF800000u) return INFINITY;
    const uint32_t b = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u;
    return __uint_as_float(b);
}

// Shared exact 2-level 1024-bin histogram k-th largest threshold finder (1 CTA/col, 1024 threads, 4 KiB LDS).
__global__ void __launch_bounds__(1024) head_kth_threshold_kernel(
        const float* __restrict__ score_buf, int n_out, int k_keep, float margin,
        float* __restrict__ thresh_out, int32_t* __restrict__ cand_count) {
    __shared__ uint32_t sh_hist[1024];
    __shared__ uint32_t sh_meta[3];   // [0]: b_coarse, [1]: cum_above, [2]: cut_u32

    const int col = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (col == 0 && tid == 0 && cand_count) *cand_count = 0;

    if (n_out <= k_keep) {
        if (tid == 0) thresh_out[col] = -INFINITY;
        return;
    }

    const float* __restrict__ sc = score_buf + static_cast<size_t>(col) * static_cast<size_t>(n_out);
    sh_hist[tid] = 0u;
    __syncthreads();

    for (int r = tid; r < n_out; r += 1024) {
        const uint32_t u = to_sortable_u32(sc[r]);
        atomicAdd(&sh_hist[u >> 22], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        int cum = 0;
        int b_cut = 0;
        int above = 0;
        for (int b = 1023; b >= 0; --b) {
            const int cnt = static_cast<int>(sh_hist[b]);
            if (cum + cnt >= k_keep) {
                b_cut = b;
                above = cum;
                break;
            }
            cum += cnt;
        }
        sh_meta[0] = static_cast<uint32_t>(b_cut);
        sh_meta[1] = static_cast<uint32_t>(above);
    }
    __syncthreads();

    const uint32_t b_coarse = sh_meta[0];
    const int need_in_bin = k_keep - static_cast<int>(sh_meta[1]);
    sh_hist[tid] = 0u;
    __syncthreads();

    for (int r = tid; r < n_out; r += 1024) {
        const uint32_t u = to_sortable_u32(sc[r]);
        if ((u >> 22) == b_coarse) {
            atomicAdd(&sh_hist[(u >> 12) & 1023u], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int cum = 0;
        int b_fine = 0;
        for (int b = 1023; b >= 0; --b) {
            cum += static_cast<int>(sh_hist[b]);
            if (cum >= need_in_bin) {
                b_fine = b;
                break;
            }
        }
        const uint32_t u_lo = (b_coarse << 22) | (static_cast<uint32_t>(b_fine) << 12);
        const float kth_lo = from_sortable_u32(u_lo);
        thresh_out[col] = isfinite(kth_lo) ? (kth_lo - margin) : kth_lo;
    }
}

template <bool WRITE_NEG_INF>
__global__ void __launch_bounds__(256) head_build_candidates_kernel(
        const float* __restrict__ test_buf, const float* __restrict__ thresh,
        int n_out, int ncols, float softcap, float* __restrict__ dst, int dst_stride, int dst_off,
        int32_t* __restrict__ active_rows, uint16_t* __restrict__ active_masks, int32_t* __restrict__ cand_count) {
    __shared__ float sh_thresh[16];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < ncols) sh_thresh[tid] = thresh[tid];
    __syncthreads();

    const int lane = tid & 31;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    for (int row = static_cast<int>(blockIdx.x) * 256 + tid; row < n_out; row += static_cast<int>(gridDim.x) * 256) {
        uint32_t mask = 0u;
        for (int c = 0; c < ncols; ++c) {
            const float v = test_buf[static_cast<size_t>(c) * static_cast<size_t>(n_out) + static_cast<size_t>(row)];
            if (v >= sh_thresh[c]) {
                mask |= (1u << c);
            } else if constexpr (WRITE_NEG_INF) {
                dst[static_cast<size_t>(c) * static_cast<size_t>(dst_stride) + static_cast<size_t>(dst_off) +
                    static_cast<size_t>(row)] = -INFINITY;
            } else {
                const float out_v = (softcap > 0.0f) ? (softcap * fast_tanhf(v * inv_cap)) : v;
                dst[static_cast<size_t>(c) * static_cast<size_t>(dst_stride) + static_cast<size_t>(dst_off) +
                    static_cast<size_t>(row)] = out_v;
            }
        }
        const bool keep = (mask != 0u);
        const uint64_t ballot = __ballot(keep);
        const int warp_cnt = __popcll(ballot);
        if (warp_cnt > 0) {
            int base_idx = 0;
            if (lane == 0) base_idx = atomicAdd(cand_count, warp_cnt);
            base_idx = __shfl(base_idx, 0);
            if (keep) {
                const uint64_t lower_mask = (1ull << lane) - 1ull;
                const int slot = base_idx + __popcll(ballot & lower_mask);
                active_rows[slot] = row;
                active_masks[slot] = static_cast<uint16_t>(mask);
            }
        }
    }
}

__global__ void __launch_bounds__(256) q8_0_pack_bitplane_kernel(
        const int8_t* __restrict__ src_qs, const uint16_t* __restrict__ src_d,
        uint8_t* __restrict__ dst_nib, uint8_t* __restrict__ dst_top2, uint8_t* __restrict__ dst_low2,
        uint16_t* __restrict__ dst_d, int n_out, int n_in) {
    const int nb = n_in >> 5;
    const int64_t total_blks = static_cast<int64_t>(n_out) * static_cast<int64_t>(nb);
    const int64_t blk = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    if (blk >= total_blks) return;

    const int64_t row = blk / nb;
    const int64_t kb = blk - row * nb;
    dst_d[blk] = src_d[blk];

    const uint32_t* __restrict__ qp =
        reinterpret_cast<const uint32_t*>(src_qs + row * static_cast<int64_t>(n_in) + kb * 32);
    uint32_t nib_out[4] = {0u, 0u, 0u, 0u};
    uint32_t top2_out[2] = {0u, 0u};
    uint32_t low2_out[2] = {0u, 0u};

#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint32_t qw = qp[w] ^ 0x80808080u;
        uint32_t nb16 = 0u;
        uint32_t tp8 = 0u;
        uint32_t lw8 = 0u;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t u = (qw >> (8 * b)) & 0xFFu;
            nb16 |= (u >> 4) << (4 * b);
            tp8 |= ((u >> 2) & 3u) << (2 * b);
            lw8 |= (u & 3u) << (2 * b);
        }
        nib_out[w >> 1] |= nb16 << ((w & 1) * 16);
        top2_out[w >> 2] |= tp8 << ((w & 3) * 8);
        low2_out[w >> 2] |= lw8 << ((w & 3) * 8);
    }

    *reinterpret_cast<uint4*>(dst_nib + row * (n_in >> 1) + kb * 16) =
        make_uint4(nib_out[0], nib_out[1], nib_out[2], nib_out[3]);
    *reinterpret_cast<uint2*>(dst_top2 + row * (n_in >> 2) + kb * 8) = make_uint2(top2_out[0], top2_out[1]);
    *reinterpret_cast<uint2*>(dst_low2 + row * (n_in >> 2) + kb * 8) = make_uint2(low2_out[0], low2_out[1]);
}

__global__ void __launch_bounds__(256) prep_x_meta_kernel(
        const Q81* __restrict__ x_q8_1, int ncols, int nb, XMeta* __restrict__ out) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= ncols * nb) return;
    const Q81& xb = x_q8_1[idx];
    int32_t s = 0, p = 0, ng = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int q = static_cast<int>(xb.qs[j]);
        s += q;
        if (q > 0) p += q;
        else ng += q;
    }
    out[idx] = XMeta{__low2float(xb.ds), s, 3 * ng, 3 * p};
}

__device__ __forceinline__ int decode_hi6_u4_byte_word(uint32_t nib16, uint32_t top2_8) {
    const uint32_t n4 = (nib16 & 0x000Fu) | ((nib16 & 0x00F0u) << 4) |
                        ((nib16 & 0x0F00u) << 8) | ((nib16 & 0xF000u) << 12);
    const uint32_t t4 = (top2_8 & 0x03u) | ((top2_8 & 0x0Cu) << 6) |
                        ((top2_8 & 0x30u) << 12) | ((top2_8 & 0xC0u) << 18);
    return static_cast<int>((n4 << 2) | t4);
}

__device__ __forceinline__ int decode_2bit_u_byte_word(uint32_t code8) {
    return static_cast<int>((code8 & 0x03u) | ((code8 & 0x0Cu) << 6) |
                            ((code8 & 0x30u) << 12) | ((code8 & 0xC0u) << 18));
}

template <int NC, int LAUNCH_OCC>
__global__ void __launch_bounds__(256, LAUNCH_OCC) q8_p_head_stage1_kernel(
        const uint8_t* __restrict__ nib, const uint8_t* __restrict__ top2, const uint16_t* __restrict__ d_w,
        const Q81* __restrict__ x_q8_1, const XMeta* __restrict__ x_meta,
        int n_in, int n_out, float* __restrict__ dot_floor, float* __restrict__ lo_buf, float* __restrict__ hi_buf) {
    const int tid = static_cast<int>(threadIdx.x);
    const int sl = tid & 7;
    const int local_row = tid >> 3;
    const int nb = n_in >> 5;
    const int n_blocks = (n_out + 31) >> 5;

    for (int blk = static_cast<int>(blockIdx.x); blk < n_blocks; blk += static_cast<int>(gridDim.x)) {
        const int row = blk * 32 + local_row;
        const int safe_row = min(row, n_out - 1);
        const uint8_t* __restrict__ nib_row = nib + static_cast<size_t>(safe_row) * (n_in >> 1);
        const uint8_t* __restrict__ top_row = top2 + static_cast<size_t>(safe_row) * (n_in >> 2);
        const uint16_t* __restrict__ d_row = d_w + static_cast<size_t>(safe_row) * nb;

        float df[NC];
        float el[NC];
        float eh[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            df[c] = 0.0f;
            el[c] = 0.0f;
            eh[c] = 0.0f;
        }

        for (int k_base = 0; k_base < nb; k_base += 8) {
            const int kb = k_base + sl;
            const float dw = static_cast<float>(__builtin_bit_cast(_Float16, d_row[kb]));
            const uint4 nb4 = *reinterpret_cast<const uint4*>(nib_row + kb * 16);
            const uint2 tp2 = *reinterpret_cast<const uint2*>(top_row + kb * 8);

            int w6[8];
            w6[0] = decode_hi6_u4_byte_word(nb4.x & 0xFFFFu, tp2.x & 0xFFu);
            w6[1] = decode_hi6_u4_byte_word(nb4.x >> 16, (tp2.x >> 8) & 0xFFu);
            w6[2] = decode_hi6_u4_byte_word(nb4.y & 0xFFFFu, (tp2.x >> 16) & 0xFFu);
            w6[3] = decode_hi6_u4_byte_word(nb4.y >> 16, tp2.x >> 24);
            w6[4] = decode_hi6_u4_byte_word(nb4.z & 0xFFFFu, tp2.y & 0xFFu);
            w6[5] = decode_hi6_u4_byte_word(nb4.z >> 16, (tp2.y >> 8) & 0xFFu);
            w6[6] = decode_hi6_u4_byte_word(nb4.w & 0xFFFFu, (tp2.y >> 16) & 0xFFu);
            w6[7] = decode_hi6_u4_byte_word(nb4.w >> 16, tp2.y >> 24);

#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int x_idx = c * nb + kb;
                const int* __restrict__ xp = reinterpret_cast<const int*>(x_q8_1[x_idx].qs);
                const XMeta xm = x_meta[x_idx];
                int i_hi6 = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) i_hi6 = __dp4a(w6[j], xp[j], i_hi6);
                const int i_floor = (i_hi6 << 2) - (xm.sum_qx << 7);
                const float sc = dw * xm.dx;
                df[c] = fmaf(sc, static_cast<float>(i_floor), df[c]);
                el[c] = fmaf(sc, static_cast<float>(sc >= 0.0f ? xm.neg3_qx : xm.pos3_qx), el[c]);
                eh[c] = fmaf(sc, static_cast<float>(sc >= 0.0f ? xm.pos3_qx : xm.neg3_qx), eh[c]);
            }
        }

#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float d_sum = sub8_sum(df[c]);
            const float l_sum = sub8_sum(el[c]);
            const float h_sum = sub8_sum(eh[c]);
            if (sl == 0 && row < n_out) {
                const size_t idx = static_cast<size_t>(c) * static_cast<size_t>(n_out) + static_cast<size_t>(row);
                dot_floor[idx] = d_sum;
                lo_buf[idx] = d_sum + l_sum;
                hi_buf[idx] = d_sum + h_sum;
            }
        }
    }
}

__global__ void __launch_bounds__(256) q8_p_head_stage2_rescore_kernel(
        const uint8_t* __restrict__ low2, const uint16_t* __restrict__ d_w, const Q81* __restrict__ x_q8_1,
        const float* __restrict__ dot_floor, const int32_t* __restrict__ active_rows,
        const uint16_t* __restrict__ active_masks, const int32_t* __restrict__ cand_count,
        float* __restrict__ dst, int n_in, int n_out, float softcap, int dst_stride, int dst_off) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = n_in >> 5;
    const int n_cand = *cand_count;
    const int total_warps = static_cast<int>(gridDim.x) * 8;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < n_cand; idx += total_warps) {
        const int row = active_rows[idx];
        uint32_t mask = static_cast<uint32_t>(active_masks[idx]);
        const uint8_t* __restrict__ l2_row = low2 + static_cast<size_t>(row) * (n_in >> 2);
        const uint16_t* __restrict__ d_row = d_w + static_cast<size_t>(row) * nb;

        if (nb <= 96) {
            uint2 l2_reg[3];
            float dw_reg[3];
#pragma unroll
            for (int k_it = 0; k_it < 3; ++k_it) {
                const int kb = k_it * 32 + lane;
                if (kb < nb) {
                    l2_reg[k_it] = *reinterpret_cast<const uint2*>(l2_row + kb * 8);
                    dw_reg[k_it] = static_cast<float>(__builtin_bit_cast(_Float16, d_row[kb]));
                } else {
                    l2_reg[k_it] = make_uint2(0u, 0u);
                    dw_reg[k_it] = 0.0f;
                }
            }
            while (mask) {
                const int c = __ffs(static_cast<int>(mask)) - 1;
                mask &= mask - 1u;
                float d_low = 0.0f;
#pragma unroll
                for (int k_it = 0; k_it < 3; ++k_it) {
                    const int kb = k_it * 32 + lane;
                    if (kb < nb) {
                        const Q81& xb = x_q8_1[c * nb + kb];
                        const int* __restrict__ xp = reinterpret_cast<const int*>(xb.qs);
                        const uint2 l2 = l2_reg[k_it];
                        int il = 0;
                        il = __dp4a(decode_2bit_u_byte_word(l2.x & 0xFFu), xp[0], il);
                        il = __dp4a(decode_2bit_u_byte_word((l2.x >> 8) & 0xFFu), xp[1], il);
                        il = __dp4a(decode_2bit_u_byte_word((l2.x >> 16) & 0xFFu), xp[2], il);
                        il = __dp4a(decode_2bit_u_byte_word(l2.x >> 24), xp[3], il);
                        il = __dp4a(decode_2bit_u_byte_word(l2.y & 0xFFu), xp[4], il);
                        il = __dp4a(decode_2bit_u_byte_word((l2.y >> 8) & 0xFFu), xp[5], il);
                        il = __dp4a(decode_2bit_u_byte_word((l2.y >> 16) & 0xFFu), xp[6], il);
                        il = __dp4a(decode_2bit_u_byte_word(l2.y >> 24), xp[7], il);
                        d_low = fmaf(dw_reg[k_it] * __low2float(xb.ds), static_cast<float>(il), d_low);
                    }
                }
                d_low = warp_sum_f32(d_low);
                if (lane == 0) {
                    float z = dot_floor[static_cast<size_t>(c) * static_cast<size_t>(n_out) +
                                        static_cast<size_t>(row)] + d_low;
                    if (softcap > 0.0f) z = softcap * fast_tanhf(z * inv_cap);
                    dst[static_cast<size_t>(c) * static_cast<size_t>(dst_stride) + static_cast<size_t>(dst_off) +
                        static_cast<size_t>(row)] = z;
                }
            }
        } else {
            while (mask) {
                const int c = __ffs(static_cast<int>(mask)) - 1;
                mask &= mask - 1u;
                float d_low = 0.0f;
                for (int kb = lane; kb < nb; kb += 32) {
                    const uint2 l2 = *reinterpret_cast<const uint2*>(l2_row + kb * 8);
                    const float dw = static_cast<float>(__builtin_bit_cast(_Float16, d_row[kb]));
                    const Q81& xb = x_q8_1[c * nb + kb];
                    const int* __restrict__ xp = reinterpret_cast<const int*>(xb.qs);
                    int il = 0;
                    il = __dp4a(decode_2bit_u_byte_word(l2.x & 0xFFu), xp[0], il);
                    il = __dp4a(decode_2bit_u_byte_word((l2.x >> 8) & 0xFFu), xp[1], il);
                    il = __dp4a(decode_2bit_u_byte_word((l2.x >> 16) & 0xFFu), xp[2], il);
                    il = __dp4a(decode_2bit_u_byte_word(l2.x >> 24), xp[3], il);
                    il = __dp4a(decode_2bit_u_byte_word(l2.y & 0xFFu), xp[4], il);
                    il = __dp4a(decode_2bit_u_byte_word((l2.y >> 8) & 0xFFu), xp[5], il);
                    il = __dp4a(decode_2bit_u_byte_word((l2.y >> 16) & 0xFFu), xp[6], il);
                    il = __dp4a(decode_2bit_u_byte_word(l2.y >> 24), xp[7], il);
                    d_low = fmaf(dw * __low2float(xb.ds), static_cast<float>(il), d_low);
                }
                d_low = warp_sum_f32(d_low);
                if (lane == 0) {
                    float z = dot_floor[static_cast<size_t>(c) * static_cast<size_t>(n_out) +
                                        static_cast<size_t>(row)] + d_low;
                    if (softcap > 0.0f) z = softcap * fast_tanhf(z * inv_cap);
                    dst[static_cast<size_t>(c) * static_cast<size_t>(dst_stride) + static_cast<size_t>(dst_off) +
                        static_cast<size_t>(row)] = z;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) q8_0_pack_screen_2bit_kernel(
        const int8_t* __restrict__ src_qs, const uint16_t* __restrict__ src_d,
        uint8_t* __restrict__ dst_codes, uint16_t* __restrict__ dst_d2, int n_out, int n_in) {
    const int nb = n_in >> 5;
    const int64_t total_blks = static_cast<int64_t>(n_out) * static_cast<int64_t>(nb);
    const int64_t blk = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    if (blk >= total_blks) return;

    const int64_t row = blk / nb;
    const int64_t kb = blk - row * nb;
    const float dw = static_cast<float>(__builtin_bit_cast(_Float16, src_d[blk]));
    const int8_t* __restrict__ qptr = src_qs + row * static_cast<int64_t>(n_in) + kb * 32;

    int sum_abs = 0, amax = 0;
    float qv[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int qi = static_cast<int>(qptr[j]);
        const int aq = qi < 0 ? -qi : qi;
        sum_abs += aq;
        if (aq > amax) amax = aq;
        qv[j] = static_cast<float>(qi);
    }
    const float mean_abs = static_cast<float>(sum_abs) * (1.0f / 32.0f);
    float alpha = fmaxf(0.624f * mean_abs, static_cast<float>(amax) * 0.25f);
    if (alpha > 0.0f) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const float t2_it = 2.0f * alpha;
            float num = 0.0f, den = 0.0f;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const float v = qv[j];
                const float q2 = (v < -t2_it) ? -3.0f : (v < 0.0f) ? -1.0f : (v < t2_it) ? 1.0f : 3.0f;
                num += v * q2;
                den += q2 * q2;
            }
            if (den > 0.0f) alpha = fmaxf(num / den, 1e-6f);
        }
    }
    const float d2 = (alpha > 0.0f && isfinite(dw)) ? (dw * alpha) : 0.0f;
    dst_d2[blk] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(d2));

    const float t2 = 2.0f * alpha;
    uint32_t out_w[2] = {0u, 0u};
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float v = qv[j];
        const uint32_t c = (v < -t2) ? 0u : (v < 0.0f) ? 1u : (v < t2) ? 2u : 3u;
        out_w[j >> 4] |= c << ((j & 15) * 2);
    }
    *reinterpret_cast<uint2*>(dst_codes + row * (n_in >> 2) + kb * 8) = make_uint2(out_w[0], out_w[1]);
}

__device__ __forceinline__ int decode_2bit_s3_byte(uint32_t code8) {
    const uint32_t sel = (code8 & 0x03u) | ((code8 & 0x0Cu) << 6) |
                         ((code8 & 0x30u) << 12) | ((code8 & 0xC0u) << 18);
    return static_cast<int>(__builtin_amdgcn_perm(0u, 0x0301FFFDu, sel));
}

template <int NC, int LAUNCH_OCC>
__global__ void __launch_bounds__(256, LAUNCH_OCC) q8_2bit_screen_score_kernel(
        const uint8_t* __restrict__ codes, const uint16_t* __restrict__ d2_w, const Q81* __restrict__ x_q8_1,
        float* __restrict__ approx_buf, int n_in, int n_out) {
    const int tid = static_cast<int>(threadIdx.x);
    const int sl = tid & 7;
    const int local_row = tid >> 3;
    const int nb = n_in >> 5;
    const int n_blocks = (n_out + 31) >> 5;

    for (int blk = static_cast<int>(blockIdx.x); blk < n_blocks; blk += static_cast<int>(gridDim.x)) {
        const int row = blk * 32 + local_row;
        const int safe_row = min(row, n_out - 1);
        const uint8_t* __restrict__ c_row = codes + static_cast<size_t>(safe_row) * (n_in >> 2);
        const uint16_t* __restrict__ d_row = d2_w + static_cast<size_t>(safe_row) * nb;

        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        for (int k_base = 0; k_base < nb; k_base += 8) {
            const int kb = k_base + sl;
            const float dw2 = static_cast<float>(__builtin_bit_cast(_Float16, d_row[kb]));
            const uint2 c2 = *reinterpret_cast<const uint2*>(c_row + kb * 8);
            int w8[8];
            w8[0] = decode_2bit_s3_byte(c2.x & 0xFFu);
            w8[1] = decode_2bit_s3_byte((c2.x >> 8) & 0xFFu);
            w8[2] = decode_2bit_s3_byte((c2.x >> 16) & 0xFFu);
            w8[3] = decode_2bit_s3_byte(c2.x >> 24);
            w8[4] = decode_2bit_s3_byte(c2.y & 0xFFu);
            w8[5] = decode_2bit_s3_byte((c2.y >> 8) & 0xFFu);
            w8[6] = decode_2bit_s3_byte((c2.y >> 16) & 0xFFu);
            w8[7] = decode_2bit_s3_byte(c2.y >> 24);

#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81& xb = x_q8_1[c * nb + kb];
                const int* __restrict__ xp = reinterpret_cast<const int*>(xb.qs);
                int idot = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) idot = __dp4a(w8[j], xp[j], idot);
                acc[c] = fmaf(dw2 * __low2float(xb.ds), static_cast<float>(idot), acc[c]);
            }
        }

#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float raw_v = sub8_sum(acc[c]);
            if (sl == 0 && row < n_out) {
                approx_buf[static_cast<size_t>(c) * static_cast<size_t>(n_out) + static_cast<size_t>(row)] = raw_v;
            }
        }
    }
}

__global__ void __launch_bounds__(256) q8_soa_head_rescore_cands_kernel(
        const int8_t* __restrict__ head_qs, const uint16_t* __restrict__ head_d, const Q81* __restrict__ x_q8_1,
        const int32_t* __restrict__ active_rows, const uint16_t* __restrict__ active_masks,
        const int32_t* __restrict__ cand_count, float* __restrict__ dst,
        int n_in, float softcap, int dst_stride, int dst_off) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = n_in >> 5;
    const int n_cand = *cand_count;
    const int total_warps = static_cast<int>(gridDim.x) * 8;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < n_cand; idx += total_warps) {
        const int row = active_rows[idx];
        uint32_t mask = static_cast<uint32_t>(active_masks[idx]);
        const int8_t* __restrict__ q_row = head_qs + static_cast<size_t>(row) * static_cast<size_t>(n_in);
        const uint16_t* __restrict__ d_row = head_d + static_cast<size_t>(row) * static_cast<size_t>(nb);

        if (nb <= 96) {
            int4 q_reg_a[3], q_reg_b[3];
            float dw_reg[3];
#pragma unroll
            for (int k_it = 0; k_it < 3; ++k_it) {
                const int kb = k_it * 32 + lane;
                if (kb < nb) {
                    q_reg_a[k_it] = *reinterpret_cast<const int4*>(q_row + kb * 32);
                    q_reg_b[k_it] = *reinterpret_cast<const int4*>(q_row + kb * 32 + 16);
                    dw_reg[k_it] = static_cast<float>(__builtin_bit_cast(_Float16, d_row[kb]));
                } else {
                    q_reg_a[k_it] = make_int4(0, 0, 0, 0);
                    q_reg_b[k_it] = make_int4(0, 0, 0, 0);
                    dw_reg[k_it] = 0.0f;
                }
            }
            while (mask) {
                const int c = __ffs(static_cast<int>(mask)) - 1;
                mask &= mask - 1u;
                float acc = 0.0f;
#pragma unroll
                for (int k_it = 0; k_it < 3; ++k_it) {
                    const int kb = k_it * 32 + lane;
                    if (kb < nb) {
                        const Q81& xb = x_q8_1[c * nb + kb];
                        const int* __restrict__ xp = reinterpret_cast<const int*>(xb.qs);
                        int idot = 0;
                        idot = __dp4a(q_reg_a[k_it].x, xp[0], idot);
                        idot = __dp4a(q_reg_a[k_it].y, xp[1], idot);
                        idot = __dp4a(q_reg_a[k_it].z, xp[2], idot);
                        idot = __dp4a(q_reg_a[k_it].w, xp[3], idot);
                        idot = __dp4a(q_reg_b[k_it].x, xp[4], idot);
                        idot = __dp4a(q_reg_b[k_it].y, xp[5], idot);
                        idot = __dp4a(q_reg_b[k_it].z, xp[6], idot);
                        idot = __dp4a(q_reg_b[k_it].w, xp[7], idot);
                        acc = fmaf(dw_reg[k_it] * __low2float(xb.ds), static_cast<float>(idot), acc);
                    }
                }
                acc = warp_sum_f32(acc);
                if (lane == 0) {
                    float out_v = acc;
                    if (softcap > 0.0f) out_v = softcap * fast_tanhf(acc * inv_cap);
                    dst[static_cast<size_t>(c) * static_cast<size_t>(dst_stride) + static_cast<size_t>(dst_off) +
                        static_cast<size_t>(row)] = out_v;
                }
            }
        } else {
            while (mask) {
                const int c = __ffs(static_cast<int>(mask)) - 1;
                mask &= mask - 1u;
                float acc = 0.0f;
                for (int kb = lane; kb < nb; kb += 32) {
                    const int4 qa = *reinterpret_cast<const int4*>(q_row + kb * 32);
                    const int4 qb = *reinterpret_cast<const int4*>(q_row + kb * 32 + 16);
                    const float dw = static_cast<float>(__builtin_bit_cast(_Float16, d_row[kb]));
                    const Q81& xb = x_q8_1[c * nb + kb];
                    const int* __restrict__ xp = reinterpret_cast<const int*>(xb.qs);
                    int idot = 0;
                    idot = __dp4a(qa.x, xp[0], idot);
                    idot = __dp4a(qa.y, xp[1], idot);
                    idot = __dp4a(qa.z, xp[2], idot);
                    idot = __dp4a(qa.w, xp[3], idot);
                    idot = __dp4a(qb.x, xp[4], idot);
                    idot = __dp4a(qb.y, xp[5], idot);
                    idot = __dp4a(qb.z, xp[6], idot);
                    idot = __dp4a(qb.w, xp[7], idot);
                    acc = fmaf(dw * __low2float(xb.ds), static_cast<float>(idot), acc);
                }
                acc = warp_sum_f32(acc);
                if (lane == 0) {
                    float out_v = acc;
                    if (softcap > 0.0f) out_v = softcap * fast_tanhf(acc * inv_cap);
                    dst[static_cast<size_t>(c) * static_cast<size_t>(dst_stride) + static_cast<size_t>(dst_off) +
                        static_cast<size_t>(row)] = out_v;
                }
            }
        }
    }
}

template <int NC>
void launch_p_stage1(const uint8_t* nib, const uint8_t* top2, const uint16_t* d_w,
                     const Q81* x_q8_1, const XMeta* x_meta, int n_in, int n_out,
                     float* dot_floor, float* lo_buf, float* hi_buf, unsigned grid_x, cudaStream_t s) {
    constexpr int kOcc = (NC <= 8) ? 4 : 2;
    q8_p_head_stage1_kernel<NC, kOcc><<<grid_x, 256, 0, s>>>(
        nib, top2, d_w, x_q8_1, x_meta, n_in, n_out, dot_floor, lo_buf, hi_buf);
    ck(cudaGetLastError(), "q8_p_head_stage1_kernel");
}

template <int NC>
void launch_2bit_screen(const uint8_t* codes, const uint16_t* d2_w, const Q81* x_q8_1,
                        float* approx_buf, int n_in, int n_out, unsigned grid_x, cudaStream_t s) {
    constexpr int kOcc = (NC <= 8) ? 4 : 2;
    q8_2bit_screen_score_kernel<NC, kOcc><<<grid_x, 256, 0, s>>>(
        codes, d2_w, x_q8_1, approx_buf, n_in, n_out);
    ck(cudaGetLastError(), "q8_2bit_screen_score_kernel");
}

}  // namespace

void q8_0_repack_soa_hip(const void* src_q8_0, void* dst_soa, int n_out, int n_in, void* stream) {
    if (!src_q8_0 || !dst_soa || n_out <= 0 || n_in <= 0 || (n_in % 32) != 0) {
        basalt::log::error("basalt", "q8_0_repack_soa_hip: invalid args (n_out=%d n_in=%d)", n_out, n_in);
        std::exit(1);
    }
    const int64_t nb = n_in / 32;
    const int64_t total_blocks = (int64_t) n_out * nb;
    const uint8_t* src = static_cast<const uint8_t*>(src_q8_0);
    int8_t* dst_qs = static_cast<int8_t*>(dst_soa);
    uint16_t* dst_d = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(dst_soa) + q8_0_soa_d_offset(n_out, n_in));
    const cudaStream_t s = static_cast<cudaStream_t>(stream);

    if (((reinterpret_cast<uintptr_t>(src) & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(dst_qs) & 15u) == 0u)) {
        const int64_t work_items = (total_blocks + 1) >> 1;
        const unsigned grid_x = static_cast<unsigned>((work_items + 255) / 256);
        q8_0_repack_soa_pair_kernel<<<grid_x, 256, 0, s>>>(src, dst_qs, dst_d, total_blocks);
        ck(cudaGetLastError(), "q8_0_repack_soa_pair_kernel");
    } else {
        const unsigned grid_x = static_cast<unsigned>((total_blocks + 255) / 256);
        q8_0_repack_soa_u16_kernel<<<grid_x, 256, 0, s>>>(src, dst_qs, dst_d, total_blocks);
        ck(cudaGetLastError(), "q8_0_repack_soa_u16_kernel");
    }
}

size_t q8_soa_qkv_prep_scratch_bytes() {
    return 256u;
}

void q8_soa_qkv_prep_decode_hip(const void* proj_q8_soa,
                                const void* xq0, const void* xq1, const void* xq2, bool seg_inputs,
                                const AttnPrep& ap, int rows, bool fuse_prep, void* prep_scr, void* stream) {
    (void) prep_scr;
    if (rows <= 0) return;
    if (!proj_q8_soa || !xq0 || rows > kDecodeRows || (ap.kv_heads != 4 && ap.kv_heads != 8) ||
        (seg_inputs && (!xq1 || !xq2))) {
        basalt::log::error("basalt", "q8_soa_qkv_prep_decode_hip: invalid args (rows=%d kvh=%d fuse=%d seg=%d)",
                           rows, ap.kv_heads, (int) fuse_prep, (int) seg_inputs);
        std::exit(1);
    }
    const int kvh = ap.kv_heads;
    const int nh = kvh * 3;
    const int n_out = nh * (kHeadDim * 2 + kRel + 1) + 2 * kvh * (kHeadDim + kConv);
    const int8_t* proj_qs = static_cast<const int8_t*>(proj_q8_soa);
    const uint16_t* proj_d = reinterpret_cast<const uint16_t*>(
        static_cast<const uint8_t*>(proj_q8_soa) + q8_0_soa_d_offset(n_out, kE));
    const Q81* p0 = static_cast<const Q81*>(xq0);
    const Q81* p1 = static_cast<const Q81*>(seg_inputs ? xq1 : xq0);
    const Q81* p2 = static_cast<const Q81*>(seg_inputs ? xq2 : xq0);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);

    switch (rows) {
        case 1: launch_qkv_prep<1>(proj_qs, proj_d, p0, p1, p2, seg_inputs, ap, fuse_prep, s); break;
        case 2: launch_qkv_prep<2>(proj_qs, proj_d, p0, p1, p2, seg_inputs, ap, fuse_prep, s); break;
        case 3: launch_qkv_prep<3>(proj_qs, proj_d, p0, p1, p2, seg_inputs, ap, fuse_prep, s); break;
        case 4: launch_qkv_prep<4>(proj_qs, proj_d, p0, p1, p2, seg_inputs, ap, fuse_prep, s); break;
        case 5: launch_qkv_prep<5>(proj_qs, proj_d, p0, p1, p2, seg_inputs, ap, fuse_prep, s); break;
        case 6: launch_qkv_prep<6>(proj_qs, proj_d, p0, p1, p2, seg_inputs, ap, fuse_prep, s); break;
        case 7: launch_qkv_prep<7>(proj_qs, proj_d, p0, p1, p2, seg_inputs, ap, fuse_prep, s); break;
        case 8: launch_qkv_prep<8>(proj_qs, proj_d, p0, p1, p2, seg_inputs, ap, fuse_prep, s); break;
        case 9: launch_qkv_prep<9>(proj_qs, proj_d, p0, p1, p2, seg_inputs, ap, fuse_prep, s); break;
        case 10: launch_qkv_prep<10>(proj_qs, proj_d, p0, p1, p2, seg_inputs, ap, fuse_prep, s); break;
        case 11: launch_qkv_prep<11>(proj_qs, proj_d, p0, p1, p2, seg_inputs, ap, fuse_prep, s); break;
        case 12: launch_qkv_prep<12>(proj_qs, proj_d, p0, p1, p2, seg_inputs, ap, fuse_prep, s); break;
        case 13: launch_qkv_prep<13>(proj_qs, proj_d, p0, p1, p2, seg_inputs, ap, fuse_prep, s); break;
        case 14: launch_qkv_prep<14>(proj_qs, proj_d, p0, p1, p2, seg_inputs, ap, fuse_prep, s); break;
        case 15: launch_qkv_prep<15>(proj_qs, proj_d, p0, p1, p2, seg_inputs, ap, fuse_prep, s); break;
        default: launch_qkv_prep<16>(proj_qs, proj_d, p0, p1, p2, seg_inputs, ap, fuse_prep, s); break;
    }
}

void q8_soa_out_decode_hip(const void* out_q8_soa, const void* xo_q8_1, float* o_out,
                           int out_cols, int rows, const Q8SoaOutDirectPush& push, void* stream) {
    if (rows <= 0) return;
    if (!out_q8_soa || !xo_q8_1 || !o_out || rows > kDecodeRows || (out_cols != 1536 && out_cols != 3072) ||
        (push.enabled && out_cols != 1536)) {
        basalt::log::error("basalt", "q8_soa_out_decode_hip: invalid args (rows=%d out_cols=%d push=%d)",
                           rows, out_cols, (int) push.enabled);
        std::exit(1);
    }
    const int8_t* out_qs = static_cast<const int8_t*>(out_q8_soa);
    const uint16_t* out_d = reinterpret_cast<const uint16_t*>(
        static_cast<const uint8_t*>(out_q8_soa) + q8_0_soa_d_offset(kE, out_cols));
    const Q81* xo = static_cast<const Q81*>(xo_q8_1);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);

    switch (rows) {
        case 1: launch_out_decode<1>(out_qs, out_d, xo, o_out, out_cols, push, s); break;
        case 2: launch_out_decode<2>(out_qs, out_d, xo, o_out, out_cols, push, s); break;
        case 3: launch_out_decode<3>(out_qs, out_d, xo, o_out, out_cols, push, s); break;
        case 4: launch_out_decode<4>(out_qs, out_d, xo, o_out, out_cols, push, s); break;
        case 5: launch_out_decode<5>(out_qs, out_d, xo, o_out, out_cols, push, s); break;
        case 6: launch_out_decode<6>(out_qs, out_d, xo, o_out, out_cols, push, s); break;
        case 7: launch_out_decode<7>(out_qs, out_d, xo, o_out, out_cols, push, s); break;
        case 8: launch_out_decode<8>(out_qs, out_d, xo, o_out, out_cols, push, s); break;
        case 9: launch_out_decode<9>(out_qs, out_d, xo, o_out, out_cols, push, s); break;
        case 10: launch_out_decode<10>(out_qs, out_d, xo, o_out, out_cols, push, s); break;
        case 11: launch_out_decode<11>(out_qs, out_d, xo, o_out, out_cols, push, s); break;
        case 12: launch_out_decode<12>(out_qs, out_d, xo, o_out, out_cols, push, s); break;
        case 13: launch_out_decode<13>(out_qs, out_d, xo, o_out, out_cols, push, s); break;
        case 14: launch_out_decode<14>(out_qs, out_d, xo, o_out, out_cols, push, s); break;
        case 15: launch_out_decode<15>(out_qs, out_d, xo, o_out, out_cols, push, s); break;
        default: launch_out_decode<16>(out_qs, out_d, xo, o_out, out_cols, push, s); break;
    }
}

void q8_soa_head_scatter_decode_hip(const void* head_q8_soa, const void* x_q8_1, float* dst,
                                    int n_in, int n_out, int ncols, float softcap,
                                    int dst_stride, int dst_off, void* stream) {
    if (!head_q8_soa || !x_q8_1 || !dst || n_in <= 0 || (n_in % 256) != 0 || n_out <= 0 ||
        ncols < 1 || ncols > kDecodeRows || dst_off < 0 || dst_stride < dst_off + n_out) {
        basalt::log::error("basalt",
                           "q8_soa_head_scatter_decode_hip: invalid args (n_in=%d n_out=%d ncols=%d stride=%d off=%d)",
                           n_in, n_out, ncols, dst_stride, dst_off);
        std::exit(1);
    }
    const int8_t* head_qs = static_cast<const int8_t*>(head_q8_soa);
    const uint16_t* head_d = reinterpret_cast<const uint16_t*>(
        static_cast<const uint8_t*>(head_q8_soa) + q8_0_soa_d_offset(n_out, n_in));
    const Q81* x = static_cast<const Q81*>(x_q8_1);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);

    if (n_in == kE) {
        launch_head_scatter<kE>(head_qs, head_d, x, dst, n_in, n_out, ncols, softcap, dst_stride, dst_off, s);
    } else {
        launch_head_scatter<0>(head_qs, head_d, x, dst, n_in, n_out, ncols, softcap, dst_stride, dst_off, s);
    }
}

void q8_0_pack_bitplane_hip(const void* head_q8_soa, void* dst_q8_p, int n_out, int n_in, void* stream) {
    if (!head_q8_soa || !dst_q8_p || n_out <= 0 || n_in <= 0 || (n_in % 256) != 0) {
        basalt::log::error("basalt", "q8_0_pack_bitplane_hip: invalid args (n_out=%d n_in=%d)", n_out, n_in);
        std::exit(1);
    }
    const int8_t* src_qs = static_cast<const int8_t*>(head_q8_soa);
    const uint16_t* src_d = reinterpret_cast<const uint16_t*>(
        static_cast<const uint8_t*>(head_q8_soa) + q8_0_soa_d_offset(n_out, n_in));
    uint8_t* base = static_cast<uint8_t*>(dst_q8_p);
    const size_t n = static_cast<size_t>(n_out);
    const size_t k = static_cast<size_t>(n_in);
    const size_t o_top2 = align256_sz(n * (k / 2u));
    const size_t o_low2 = o_top2 + align256_sz(n * (k / 4u));
    const size_t o_d = o_low2 + align256_sz(n * (k / 4u));
    uint8_t* dst_nib = base;
    uint8_t* dst_top2 = base + o_top2;
    uint8_t* dst_low2 = base + o_low2;
    uint16_t* dst_d = reinterpret_cast<uint16_t*>(base + o_d);

    const int64_t total_blks = static_cast<int64_t>(n_out) * static_cast<int64_t>(n_in >> 5);
    const unsigned grid_x = static_cast<unsigned>((total_blks + 255) / 256);
    q8_0_pack_bitplane_kernel<<<grid_x, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_qs, src_d, dst_nib, dst_top2, dst_low2, dst_d, n_out, n_in);
    ck(cudaGetLastError(), "q8_0_pack_bitplane_kernel");
}

size_t q8_soa_head_two_stage_scratch_bytes(int n_out, int n_in, int max_cols) {
    const size_t n = static_cast<size_t>(n_out > 0 ? n_out : 1);
    const size_t nb = static_cast<size_t>(n_in > 0 ? (n_in >> 5) : 72);
    const size_t mc = static_cast<size_t>(max_cols > 0 ? max_cols : 1);
    return align256_sz(mc * nb * sizeof(XMeta)) + 3u * align256_sz(mc * n * sizeof(float)) +
           align256_sz(16u * sizeof(float)) + align256_sz(sizeof(int32_t)) +
           align256_sz(n * sizeof(int32_t)) + align256_sz(n * sizeof(uint16_t));
}

void q8_soa_head_two_stage_decode_hip(const void* head_q8_p, const void* head_q8_soa, const void* x_q8_1,
                                      float* dst, int n_in, int n_out, int ncols, int top_k, float softcap,
                                      int dst_stride, int dst_off, void* scratch, void* stream) {
    if (top_k <= 0 || top_k > 64 || !head_q8_p || !scratch) {
        q8_soa_head_scatter_decode_hip(head_q8_soa, x_q8_1, dst, n_in, n_out, ncols, softcap, dst_stride, dst_off,
                                       stream);
        return;
    }
    if (!x_q8_1 || !dst || n_in <= 0 || (n_in % 256) != 0 || n_out <= 0 || ncols < 1 || ncols > kDecodeRows ||
        dst_off < 0 || dst_stride < dst_off + n_out) {
        basalt::log::error("basalt",
                           "q8_soa_head_two_stage_decode_hip: invalid args (n_in=%d n_out=%d ncols=%d stride=%d off=%d)",
                           n_in, n_out, ncols, dst_stride, dst_off);
        std::exit(1);
    }

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int nb = n_in >> 5;
    const size_t n = static_cast<size_t>(n_out);
    const size_t k = static_cast<size_t>(n_in);
    const uint8_t* p_base = static_cast<const uint8_t*>(head_q8_p);
    const size_t o_top2 = align256_sz(n * (k / 2u));
    const size_t o_low2 = o_top2 + align256_sz(n * (k / 4u));
    const size_t o_d = o_low2 + align256_sz(n * (k / 4u));
    const uint8_t* nib = p_base;
    const uint8_t* top2 = p_base + o_top2;
    const uint8_t* low2 = p_base + o_low2;
    const uint16_t* d_w = reinterpret_cast<const uint16_t*>(p_base + o_d);

    uint8_t* sb = static_cast<uint8_t*>(scratch);
    const size_t b_xm = align256_sz(static_cast<size_t>(ncols) * static_cast<size_t>(nb) * sizeof(XMeta));
    const size_t b_vec = align256_sz(static_cast<size_t>(ncols) * n * sizeof(float));
    XMeta* x_meta = reinterpret_cast<XMeta*>(sb);
    float* dot_floor = reinterpret_cast<float*>(sb + b_xm);
    float* lo_buf = reinterpret_cast<float*>(sb + b_xm + b_vec);
    float* hi_buf = reinterpret_cast<float*>(sb + b_xm + 2u * b_vec);
    float* thresh = reinterpret_cast<float*>(sb + b_xm + 3u * b_vec);
    int32_t* cand_count = reinterpret_cast<int32_t*>(sb + b_xm + 3u * b_vec + align256_sz(16u * sizeof(float)));
    int32_t* active_rows = reinterpret_cast<int32_t*>(
        sb + b_xm + 3u * b_vec + align256_sz(16u * sizeof(float)) + align256_sz(sizeof(int32_t)));
    uint16_t* active_masks = reinterpret_cast<uint16_t*>(
        sb + b_xm + 3u * b_vec + align256_sz(16u * sizeof(float)) + align256_sz(sizeof(int32_t)) +
        align256_sz(n * sizeof(int32_t)));

    const Q81* x = static_cast<const Q81*>(x_q8_1);
    const unsigned g_xm = static_cast<unsigned>((ncols * nb + 255) / 256);
    prep_x_meta_kernel<<<g_xm, 256, 0, s>>>(x, ncols, nb, x_meta);
    ck(cudaGetLastError(), "prep_x_meta_kernel");

    const int max_g = q80_mma_hip_max_grid();
    const int n_blocks = (n_out + 31) / 32;
    const unsigned g_s1 = static_cast<unsigned>((max_g > 0 && n_blocks > max_g) ? max_g : n_blocks);
    switch (ncols) {
        case 1: launch_p_stage1<1>(nib, top2, d_w, x, x_meta, n_in, n_out, dot_floor, lo_buf, hi_buf, g_s1, s); break;
        case 2: launch_p_stage1<2>(nib, top2, d_w, x, x_meta, n_in, n_out, dot_floor, lo_buf, hi_buf, g_s1, s); break;
        case 3: launch_p_stage1<3>(nib, top2, d_w, x, x_meta, n_in, n_out, dot_floor, lo_buf, hi_buf, g_s1, s); break;
        case 4: launch_p_stage1<4>(nib, top2, d_w, x, x_meta, n_in, n_out, dot_floor, lo_buf, hi_buf, g_s1, s); break;
        case 5: launch_p_stage1<5>(nib, top2, d_w, x, x_meta, n_in, n_out, dot_floor, lo_buf, hi_buf, g_s1, s); break;
        case 6: launch_p_stage1<6>(nib, top2, d_w, x, x_meta, n_in, n_out, dot_floor, lo_buf, hi_buf, g_s1, s); break;
        case 7: launch_p_stage1<7>(nib, top2, d_w, x, x_meta, n_in, n_out, dot_floor, lo_buf, hi_buf, g_s1, s); break;
        case 8: launch_p_stage1<8>(nib, top2, d_w, x, x_meta, n_in, n_out, dot_floor, lo_buf, hi_buf, g_s1, s); break;
        case 9: launch_p_stage1<9>(nib, top2, d_w, x, x_meta, n_in, n_out, dot_floor, lo_buf, hi_buf, g_s1, s); break;
        case 10: launch_p_stage1<10>(nib, top2, d_w, x, x_meta, n_in, n_out, dot_floor, lo_buf, hi_buf, g_s1, s); break;
        case 11: launch_p_stage1<11>(nib, top2, d_w, x, x_meta, n_in, n_out, dot_floor, lo_buf, hi_buf, g_s1, s); break;
        case 12: launch_p_stage1<12>(nib, top2, d_w, x, x_meta, n_in, n_out, dot_floor, lo_buf, hi_buf, g_s1, s); break;
        case 13: launch_p_stage1<13>(nib, top2, d_w, x, x_meta, n_in, n_out, dot_floor, lo_buf, hi_buf, g_s1, s); break;
        case 14: launch_p_stage1<14>(nib, top2, d_w, x, x_meta, n_in, n_out, dot_floor, lo_buf, hi_buf, g_s1, s); break;
        case 15: launch_p_stage1<15>(nib, top2, d_w, x, x_meta, n_in, n_out, dot_floor, lo_buf, hi_buf, g_s1, s); break;
        default: launch_p_stage1<16>(nib, top2, d_w, x, x_meta, n_in, n_out, dot_floor, lo_buf, hi_buf, g_s1, s); break;
    }

    head_kth_threshold_kernel<<<static_cast<unsigned>(ncols), 1024, 0, s>>>(
        lo_buf, n_out, top_k, 1e-3f, thresh, cand_count);
    ck(cudaGetLastError(), "head_kth_threshold_kernel<two_stage>");

    const int n_cand_blocks = (n_out + 255) / 256;
    const unsigned g_filt = static_cast<unsigned>((max_g > 0 && n_cand_blocks > max_g) ? max_g : n_cand_blocks);
    head_build_candidates_kernel<true><<<g_filt, 256, 0, s>>>(
        hi_buf, thresh, n_out, ncols, 0.0f, dst, dst_stride, dst_off, active_rows, active_masks, cand_count);
    ck(cudaGetLastError(), "head_build_candidates_kernel<two_stage>");

    const int s2_blocks = std::max(1, std::min(256, (n_out + 7) / 8));
    q8_p_head_stage2_rescore_kernel<<<static_cast<unsigned>(s2_blocks), 256, 0, s>>>(
        low2, d_w, x, dot_floor, active_rows, active_masks, cand_count, dst, n_in, n_out, softcap, dst_stride, dst_off);
    ck(cudaGetLastError(), "q8_p_head_stage2_rescore_kernel");
}

void q8_0_pack_screen_2bit_hip(const void* head_q8_soa, void* dst_2bit, int n_out, int n_in, void* stream) {
    if (!head_q8_soa || !dst_2bit || n_out <= 0 || n_in <= 0 || (n_in % 256) != 0) {
        basalt::log::error("basalt", "q8_0_pack_screen_2bit_hip: invalid args (n_out=%d n_in=%d)", n_out, n_in);
        std::exit(1);
    }
    const int8_t* src_qs = static_cast<const int8_t*>(head_q8_soa);
    const uint16_t* src_d = reinterpret_cast<const uint16_t*>(
        static_cast<const uint8_t*>(head_q8_soa) + q8_0_soa_d_offset(n_out, n_in));
    uint8_t* base = static_cast<uint8_t*>(dst_2bit);
    const size_t o_d2 = align256_sz(static_cast<size_t>(n_out) * static_cast<size_t>(n_in >> 2));
    uint8_t* dst_codes = base;
    uint16_t* dst_d2 = reinterpret_cast<uint16_t*>(base + o_d2);
    const int64_t total_blks = static_cast<int64_t>(n_out) * static_cast<int64_t>(n_in >> 5);
    const unsigned grid_x = static_cast<unsigned>((total_blks + 255) / 256);
    q8_0_pack_screen_2bit_kernel<<<grid_x, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_qs, src_d, dst_codes, dst_d2, n_out, n_in);
    ck(cudaGetLastError(), "q8_0_pack_screen_2bit_kernel");
}

size_t q8_soa_head_screen_scratch_bytes(int n_out, int n_in, int max_cols) {
    (void) n_in;
    const size_t n = static_cast<size_t>(n_out > 0 ? n_out : 1);
    const size_t mc = static_cast<size_t>(max_cols > 0 ? max_cols : 1);
    return align256_sz(mc * n * sizeof(float)) + align256_sz(16u * sizeof(float)) + align256_sz(sizeof(int32_t)) +
           align256_sz(n * sizeof(int32_t)) + align256_sz(n * sizeof(uint16_t));
}

void q8_soa_head_screen_decode_hip(const void* head_2bit, const void* head_q8_soa, const void* x_q8_1,
                                   float* dst, int n_in, int n_out, int ncols, int top_k, float margin,
                                   float softcap, int dst_stride, int dst_off, void* scratch, void* stream) {
    if (!head_2bit || !head_q8_soa || !x_q8_1 || !dst || !scratch || n_in <= 0 || (n_in % 256) != 0 ||
        n_out <= 0 || ncols < 1 || ncols > kDecodeRows || dst_off < 0 || dst_stride < dst_off + n_out) {
        basalt::log::error("basalt",
                           "q8_soa_head_screen_decode_hip: invalid args (n_in=%d n_out=%d ncols=%d stride=%d off=%d)",
                           n_in, n_out, ncols, dst_stride, dst_off);
        std::exit(1);
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    int min_cols = 2;
    if (const char* env = std::getenv("BASALT_FLASH_SCREEN_MIN_COLS")) {
        min_cols = std::clamp(std::atoi(env), 1, kDecodeRows);
    }
    if (ncols < min_cols) {
        q8_soa_head_scatter_decode_hip(head_q8_soa, x_q8_1, dst, n_in, n_out, ncols, softcap, dst_stride, dst_off, s);
        return;
    }
    const int k_keep = (top_k > 0 && top_k <= 64) ? top_k : 64;
    const float use_margin = (margin >= 0.0f) ? margin : 4.0f;

    const uint8_t* codes = static_cast<const uint8_t*>(head_2bit);
    const size_t o_d2 = align256_sz(static_cast<size_t>(n_out) * static_cast<size_t>(n_in >> 2));
    const uint16_t* d2_w = reinterpret_cast<const uint16_t*>(codes + o_d2);
    const int8_t* head_qs = static_cast<const int8_t*>(head_q8_soa);
    const uint16_t* head_d = reinterpret_cast<const uint16_t*>(
        static_cast<const uint8_t*>(head_q8_soa) + q8_0_soa_d_offset(n_out, n_in));
    const Q81* x = static_cast<const Q81*>(x_q8_1);

    const size_t n = static_cast<size_t>(n_out);
    const size_t b_vec = align256_sz(static_cast<size_t>(ncols) * n * sizeof(float));
    uint8_t* sb = static_cast<uint8_t*>(scratch);
    float* approx_buf = reinterpret_cast<float*>(sb);
    float* thresh = reinterpret_cast<float*>(sb + b_vec);
    int32_t* cand_count = reinterpret_cast<int32_t*>(sb + b_vec + align256_sz(16u * sizeof(float)));
    int32_t* active_rows = reinterpret_cast<int32_t*>(
        sb + b_vec + align256_sz(16u * sizeof(float)) + align256_sz(sizeof(int32_t)));
    uint16_t* active_masks = reinterpret_cast<uint16_t*>(
        sb + b_vec + align256_sz(16u * sizeof(float)) + align256_sz(sizeof(int32_t)) +
        align256_sz(n * sizeof(int32_t)));

    const int max_g = q80_mma_hip_max_grid();
    const int n_blocks = (n_out + 31) / 32;
    const unsigned g_s1 = static_cast<unsigned>((max_g > 0 && n_blocks > max_g) ? max_g : n_blocks);
    switch (ncols) {
        case 1: launch_2bit_screen<1>(codes, d2_w, x, approx_buf, n_in, n_out, g_s1, s); break;
        case 2: launch_2bit_screen<2>(codes, d2_w, x, approx_buf, n_in, n_out, g_s1, s); break;
        case 3: launch_2bit_screen<3>(codes, d2_w, x, approx_buf, n_in, n_out, g_s1, s); break;
        case 4: launch_2bit_screen<4>(codes, d2_w, x, approx_buf, n_in, n_out, g_s1, s); break;
        case 5: launch_2bit_screen<5>(codes, d2_w, x, approx_buf, n_in, n_out, g_s1, s); break;
        case 6: launch_2bit_screen<6>(codes, d2_w, x, approx_buf, n_in, n_out, g_s1, s); break;
        case 7: launch_2bit_screen<7>(codes, d2_w, x, approx_buf, n_in, n_out, g_s1, s); break;
        case 8: launch_2bit_screen<8>(codes, d2_w, x, approx_buf, n_in, n_out, g_s1, s); break;
        case 9: launch_2bit_screen<9>(codes, d2_w, x, approx_buf, n_in, n_out, g_s1, s); break;
        case 10: launch_2bit_screen<10>(codes, d2_w, x, approx_buf, n_in, n_out, g_s1, s); break;
        case 11: launch_2bit_screen<11>(codes, d2_w, x, approx_buf, n_in, n_out, g_s1, s); break;
        case 12: launch_2bit_screen<12>(codes, d2_w, x, approx_buf, n_in, n_out, g_s1, s); break;
        case 13: launch_2bit_screen<13>(codes, d2_w, x, approx_buf, n_in, n_out, g_s1, s); break;
        case 14: launch_2bit_screen<14>(codes, d2_w, x, approx_buf, n_in, n_out, g_s1, s); break;
        case 15: launch_2bit_screen<15>(codes, d2_w, x, approx_buf, n_in, n_out, g_s1, s); break;
        default: launch_2bit_screen<16>(codes, d2_w, x, approx_buf, n_in, n_out, g_s1, s); break;
    }

    head_kth_threshold_kernel<<<static_cast<unsigned>(ncols), 1024, 0, s>>>(
        approx_buf, n_out, k_keep, use_margin, thresh, cand_count);
    ck(cudaGetLastError(), "head_kth_threshold_kernel<screen_2bit>");

    const int n_cand_blocks = (n_out + 255) / 256;
    const unsigned g_filt = static_cast<unsigned>((max_g > 0 && n_cand_blocks > max_g) ? max_g : n_cand_blocks);
    head_build_candidates_kernel<false><<<g_filt, 256, 0, s>>>(
        approx_buf, thresh, n_out, ncols, softcap, dst, dst_stride, dst_off, active_rows, active_masks, cand_count);
    ck(cudaGetLastError(), "head_build_candidates_kernel<screen_2bit>");

    const int s2_blocks = std::max(1, std::min(512, (n_out + 7) / 8));
    q8_soa_head_rescore_cands_kernel<<<static_cast<unsigned>(s2_blocks), 256, 0, s>>>(
        head_qs, head_d, x, active_rows, active_masks, cand_count, dst, n_in, softcap, dst_stride, dst_off);
    ck(cudaGetLastError(), "q8_soa_head_rescore_cands_kernel");
}

}  // namespace basalt::models::inkling2

#endif  // defined(BASALT_HIP)
