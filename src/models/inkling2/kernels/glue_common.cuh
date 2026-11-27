// src/models/inkling2/kernels/glue_common.cuh - shared Q8_1 block packing, warp reductions, block-residual mix,
// and RMS norm helpers used by kernels/glue.cu and kernels/tp2_comm.cu.
#pragma once

#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/models/inkling2/kernels.hpp"

#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#include <cmath>
#include <cstdlib>

namespace basalt::models::inkling2::glue_common {

namespace bk = basalt::kernels;

static_assert(kDecodeRows + kConv - 1 <= kConvRing, "a window's rows and the positions they read fit the ring");

constexpr int kThreads = 768;
constexpr int kWarpsB = kThreads / 32;
constexpr int kPer = kWidth / kThreads;   // 3 values a thread: thread t holds t, t + 768, t + 1536
static_assert(kWidth % kThreads == 0, "the width splits evenly over a block");

struct Q81 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36, "a q8_1 block is 36 bytes");

__device__ __forceinline__ void lds_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait 0xffff" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
#if defined(__HIP_PLATFORM_AMD__)
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor(v, m);
#else
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
#endif
    return v;
}

#if defined(__HIP_PLATFORM_AMD__)
template <typename T>
__device__ __forceinline__ T shfl_xor_full(T v, int m) {
    return __shfl_xor(v, m);
}
template <typename T>
__device__ __forceinline__ T shfl_full(T v, int src) {
    return __shfl(v, src);
}
template <typename T>
__device__ __forceinline__ T shfl_up_full(T v, unsigned d) {
    return __shfl_up(v, d);
}
__device__ __forceinline__ uint32_t ballot_full(bool pred) {
    return static_cast<uint32_t>(__ballot(pred));
}
#else
template <typename T>
__device__ __forceinline__ T shfl_xor_full(T v, int m) {
    return __shfl_xor_sync(0xffffffffu, v, m);
}
template <typename T>
__device__ __forceinline__ T shfl_full(T v, int src) {
    return __shfl_sync(0xffffffffu, v, src);
}
template <typename T>
__device__ __forceinline__ T shfl_up_full(T v, unsigned d) {
    return __shfl_up_sync(0xffffffffu, v, d);
}
__device__ __forceinline__ uint32_t ballot_full(bool pred) {
    return static_cast<uint32_t>(__ballot_sync(0xffffffffu, pred));
}
#endif

// The warp's totals of the 12 values each lane holds, each summed by warp_sum's tree (lanes 16, 8, 4, 2, then 1 apart
// added pairwise): at each step a lane adds, from its partner, only the values its side of the pair goes on with, so the
// warp shuffles 13 times for the 12 totals. Every lane ends with the total of value 6 b4 + 3 b3 + (b2 ? 2 : b1), b the bits of
// its lane index; every lane holding a value holds warp_sum's bits of it.
__device__ __forceinline__ float warp_totals12(const float (&p)[12], int lane) {
    const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4, b1 = lane & 2;
    float q[6], r[3];
#pragma unroll
    for (int k = 0; k < 6; ++k) q[k] = (b4 ? p[6 + k] : p[k]) + shfl_xor_full(b4 ? p[k] : p[6 + k], 16);
#pragma unroll
    for (int k = 0; k < 3; ++k) r[k] = (b3 ? q[3 + k] : q[k]) + shfl_xor_full(b3 ? q[k] : q[3 + k], 8);
    // lanes 4 apart: the side with b2 clear goes on with values 0 and 1 of its three, the other side with value 2
    const float g1 = shfl_xor_full(b2 ? r[0] : r[2], 4), g2 = shfl_xor_full(r[1], 4);
    const float t0 = (b2 ? r[2] : r[0]) + g1, t1 = r[1] + g2;
    // lanes 2 apart: with b2 clear each side goes on with value b1 of its two
    const float u = (b2 || !b1 ? t0 : t1) + shfl_xor_full(b2 || b1 ? t0 : t1, 2);
    return u + shfl_xor_full(u, 1);
}

// The q8_1 blocks w, w + 24 and w + 48 of a row (warp w: lane l holds value l of each, y[k] for block w + 24 k): each
// block's amax and sum reduced together across the warp as warp_totals12 does (the lanes with b4 set take the maxima,
// exact in any order; the others the sums, by warp_sum's tree), 8 shuffles, then the maxima handed to every lane (3); d =
// amax / 127, the sum stored by the lane that holds it.
__device__ __forceinline__ void q8_store3(const float (&y)[kPer], Q81* row, int w, int lane) {
    static_assert(kPer == 3, "a lane holds one value of each of three blocks");
    const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
    float a[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const float o = __shfl_xor_sync(0xffffffffu, b4 ? y[k] : fabsf(y[k]), 16);
        a[k] = b4 ? fmaxf(fabsf(y[k]), o) : y[k] + o;
    }
    // lanes 8 apart: the side with b3 clear goes on with blocks 0 and 1, the other side with block 2
    const float g1 = __shfl_xor_sync(0xffffffffu, b3 ? a[0] : a[2], 8), g2 = __shfl_xor_sync(0xffffffffu, a[1], 8);
    const float s0 = b3 ? a[2] : a[0];
    const float t0 = b4 ? fmaxf(s0, g1) : s0 + g1, t1 = b4 ? fmaxf(a[1], g2) : a[1] + g2;
    // lanes 4 apart: with b3 clear each side goes on with block b2 of its two
    const float k3 = b3 || !b2 ? t0 : t1, o3 = __shfl_xor_sync(0xffffffffu, b3 || b2 ? t0 : t1, 4);
    float u = b4 ? fmaxf(k3, o3) : k3 + o3;
    const float o4 = __shfl_xor_sync(0xffffffffu, u, 2);
    u = b4 ? fmaxf(u, o4) : u + o4;
    const float o5 = __shfl_xor_sync(0xffffffffu, u, 1);
    u = b4 ? fmaxf(u, o5) : u + o5;
    // block k's amax at lane 16 + 4 k (k < 2) or 24, its sum at lane 4 k or 8
    const float amax[3] = {__shfl_sync(0xffffffffu, u, 16), __shfl_sync(0xffffffffu, u, 20), __shfl_sync(0xffffffffu, u, 24)};
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const float d = bk::q8_1_finite(amax[k] / 127.0f);
        Q81& b = row[w + kWarpsB * k];
#if defined(__HIP_PLATFORM_AMD__)
        const uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(bk::q8_1_quant(y[k], d, amax[k])));
        const uint32_t q1 = __shfl_xor_sync(0xffffffffu, q0, 1);
        const uint32_t q2 = __shfl_xor_sync(0xffffffffu, q0, 2);
        const uint32_t q3 = __shfl_xor_sync(0xffffffffu, q1, 2);
        if ((lane & 3) == 0) {
            *reinterpret_cast<uint32_t*>(&b.qs[lane]) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
#else
        b.qs[lane] = bk::q8_1_quant(y[k], d, amax[k]);
#endif
        if (lane == (k < 2 ? 4 * k : 8)) b.ds = bk::q8_1_ds(d, u);
    }
}

// The block-residual mix of the n states v[i] (thread-held values) scored by the query qv (thread-held values, loaded
// before the kernel's pdl_wait): scores q . s / sqrt(kWidth) over the RMS-normed states (eps 1e-6), softmax, the weighted
// sum of the normed states. A state's sum of squares and score are each warp's total, then the warps' added in warp order
// by warp 0, which takes the norms and the softmax once for the block and hands them over in shared memory (`red`:
// 2 kMaxMix (kWarpsB + 1) floats).
__device__ __forceinline__ void mix_rows(const float (&v)[kMaxMix][kPer], int n, const float (&qv)[kPer], float (&mixed)[kPer],
                                         float* red) {
    static_assert(2 * kMaxMix == 12, "a state's two sums, every state's in one warp_totals12");
    float part[2 * kMaxMix];
#pragma unroll
    for (int i = 0; i < 2 * kMaxMix; ++i) part[i] = 0.f;
#pragma unroll
    for (int i = 0; i < kMaxMix; ++i) {
        if (i >= n) break;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const float x = v[i][j];
            part[2 * i] = fmaf(x, x, part[2 * i]);
            part[2 * i + 1] = fmaf(qv[j], x, part[2 * i + 1]);
        }
    }
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float tot = warp_totals12(part, lane);
    if (!(lane & 1) && (!(lane & 4) || !(lane & 2)))   // one lane of each value
        red[(6 * ((lane >> 4) & 1) + 3 * ((lane >> 3) & 1) + ((lane & 4) ? 2 : (lane >> 1) & 1)) * kWarpsB + w] = tot;
    lds_barrier();
    float* hand = red + 2 * kMaxMix * kWarpsB;   // [kMaxMix] the softmax weights, then [kMaxMix] the norms
    if (w == 0) {
        float s = 0.f;   // lane 2 i: state i's sum of squares, lane 2 i + 1: its score
        if (lane < 2 * kMaxMix)
#pragma unroll
            for (int j = 0; j < kWarpsB; ++j) s += red[lane * kWarpsB + j];
        const float inv_l = rsqrtf(s / (float) kWidth + 1e-6f);
        // lane i (< n) takes state i: its norm and score, then the softmax over the lanes (the maximum is exact in any
        // order; the sum in state order)
        const int i2 = 2 * (lane % kMaxMix);
        const float ii = __shfl_sync(0xffffffffu, inv_l, i2), dot = __shfl_sync(0xffffffffu, s, i2 + 1);
        const bool mine = lane < n;
        const float inv = mine ? ii : 0.f;
        const float sc = mine ? dot * inv * rsqrtf((float) kWidth) : -INFINITY;
        float m = sc;
#pragma unroll
        for (int o = 4; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));   // lanes 0..7: states, then -inf
        m = __shfl_sync(0xffffffffu, m, 0);
        const float e = mine ? expf(sc - m) : 0.f;
        float den = 0.f;
#pragma unroll
        for (int i = 0; i < kMaxMix; ++i) den += __shfl_sync(0xffffffffu, e, i);
        if (lane < kMaxMix) {
            hand[lane] = e / den;
            hand[kMaxMix + lane] = inv;
        }
    }
    lds_barrier();
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < kMaxMix; ++i)
            if (i < n) acc = fmaf(hand[i], v[i][j] * hand[kMaxMix + i], acc);
        mixed[j] = acc;
    }
}

// Thread t's kPer values of a kWidth vector (t, t + 768, t + 1536): a kernel loads its weights so before its pdl_wait.
__device__ __forceinline__ void load_row(const float* __restrict__ p, float (&x)[kPer]) {
#pragma unroll
    for (int j = 0; j < kPer; ++j) x[j] = p[threadIdx.x + j * kThreads];
}

// RMS norm of the thread-held row x with the thread-held weights w, into q8_1 (and fp32 when `f32` is set): the sum of
// squares each warp's, then the warps' in warp order. The kernel's last use of `red` (kWarpsB + 1 floats).
__device__ __forceinline__ void norm_q8(const float (&x)[kPer], const float (&w)[kPer], float eps, void* q8, float* f32,
                                        int r, float* red) {
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kPer; ++j) ss = fmaf(x[j], x[j], ss);
    ss = warp_sum(ss);
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) red[wp] = ss;
    lds_barrier();
    if (threadIdx.x == 0) {
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < kWarpsB; ++j) s += red[j];
        red[kWarpsB] = s;
    }
    lds_barrier();
    const float inv = rsqrtf(red[kWarpsB] / (float) kWidth + eps);
    float y[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        y[j] = x[j] * inv * w[j];
        if (f32) f32[(size_t) r * kWidth + threadIdx.x + j * kThreads] = y[j];
    }
    if (q8) {
        Q81* row = reinterpret_cast<Q81*>(q8) + (size_t) r * (kWidth / 32);
        q8_store3(y, row, wp, lane);
    }
}

#if defined(__HIP_PLATFORM_AMD__)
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

inline bool router_bf16_enabled() {
    static const bool v = []() {
        if (const char* e = std::getenv("BASALT_ROUTER_BF16")) {
            return e[0] != '\0' && !(e[0] == '0' && e[1] == '\0');
        }
        return true;
    }();
    return v;
}

// Single-warp q8_1 store for 1 block of 32 channels (lane 0..31 holds one channel each).
__device__ __forceinline__ void q8_store1_hip(float y, Q81* blk, int lane) {
    float amax = fabsf(y), sum = y;
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        amax = fmaxf(amax, shfl_xor_full(amax, m));
        sum += shfl_xor_full(sum, m);
    }
    const float d = bk::q8_1_finite(amax / 127.0f);
    const uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(bk::q8_1_quant(y, d, amax)));
    const uint32_t q1 = shfl_xor_full(q0, 1);
    const uint32_t q2 = shfl_xor_full(q0, 2);
    const uint32_t q3 = shfl_xor_full(q1, 2);
    if ((lane & 3) == 0) {
        *reinterpret_cast<uint32_t*>(&blk->qs[lane]) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
    if (lane == 0) blk->ds = bk::q8_1_ds(d, sum);
}

// Shared LDS workspace for fused 64-CTA 128-expert router + EP1/EP2 LPT MoE planner (<= 3,840 B for RMAX=8).
template <int RMAX>
struct RouterStageShmem {
    int is_last;
    union {
        float red[RMAX * 4 * 4];
        struct {
            unsigned long long blob[128];
            unsigned long long gblob[kAheadExperts];
            float sh_bias[128];
            uint32_t sh_ebits[128][RMAX == 1 ? 1 : (RMAX <= 8 ? 4 : 8)];
            int wsum[4][2];
            uint32_t sh_mask[4];
            uint32_t sh_bucket[RMAX][4];
            int groups;
        } last;
    };
};

__device__ __forceinline__ void router_wait_store_and_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_storecnt 0x0\n\ts_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait 0xffff" ::: "memory");
#else
    __threadfence();
    __syncthreads();
#endif
}

// Preload 2 router weight rows (experts e0 and e0+1, width 2304 = 256 * 8 + 64 * 4) into VGPRs for all 256 threads.
__device__ __forceinline__ void router_load_weights_256(const float* __restrict__ gate, int e0, int tid,
                                                        float4 (&w0)[3], float4 (&w1)[3]) {
    const float4* ge0 = reinterpret_cast<const float4*>(gate + (size_t) e0 * kWidth);
    const float4* ge1 = reinterpret_cast<const float4*>(gate + (size_t) (e0 + 1) * kWidth);
    w0[0] = ge0[tid];
    w0[1] = ge0[256 + tid];
    w1[0] = ge1[tid];
    w1[1] = ge1[256 + tid];
    if (tid < 64) {
        w0[2] = ge0[512 + tid];
        w1[2] = ge1[512 + tid];
    }
}

inline void resolve_router_moe_params(RouterFuseArgs& rf) {
    if (rf.moe_tail_tau <= 0.f) {
        static const float env_tau = []() {
            if (const char* e = std::getenv("BASALT_FLASH_MOE_TAIL_TAU")) {
                char* end = nullptr;
                const float v = std::strtof(e, &end);
                if (end != e && v > 0.f && v <= 1.f) return v;
            }
            return 0.f;
        }();
        rf.moe_tail_tau = env_tau;
    }
    if (rf.moe_tail_rank == 5) {
        static const int env_rank = []() {
            if (const char* e = std::getenv("BASALT_FLASH_MOE_TAIL_RANK")) {
                char* end = nullptr;
                const long v = std::strtol(e, &end, 10);
                if (end != e && v >= 1 && v <= 8) return (int) v;
            }
            return 5;
        }();
        rf.moe_tail_rank = env_rank;
    }
    rf.moe_tail_rank = (rf.moe_tail_rank < 1) ? 1 : (rf.moe_tail_rank > rf.k ? rf.k : rf.moe_tail_rank);
    if (rf.moe_singleton_tau <= 0.f) {
        static const float env_stau = []() {
            if (const char* e = std::getenv("BASALT_FLASH_MOE_SINGLETON_TAU")) {
                char* end = nullptr;
                const float v = std::strtof(e, &end);
                if (end != e && v > 0.f && v <= 1.f) return v;
            }
            return 0.f;
        }();
        rf.moe_singleton_tau = env_stau;
    }
    if (rf.gate_bf16 && !router_bf16_enabled()) {
        rf.gate_bf16 = nullptr;
    }
}

// Exact last-CTA Top-K (expf sigmoid + bias, tie-break ex < li) + EP2 LPT (cost = 1024 + cv) / EP1 planner.
// Supports NTHREADS == 128 (4 warps) and NTHREADS == 256 (8 warps); zero global_inv (GL2-coherent logits loads).
template <int RMAX, int NTHREADS, bool EP2>
__device__ __forceinline__ void router_ep_finish_last_cta(const RouterFuseArgs& rf, int rows, int bias_pct, int tid,
                                                          RouterStageShmem<RMAX>& sh) {
    static_assert(NTHREADS == 128 || NTHREADS == 256, "router_ep_finish_last_cta supports 128 or 256 threads");
    constexpr int kWarps = NTHREADS >> 5;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int k = rf.k;
    const int n = rows * k;
    const int tail_rank = (rf.moe_tail_rank < 1) ? 1 : (rf.moe_tail_rank > k ? k : rf.moe_tail_rank);
    const bool defer_norm = (RMAX > 1) && (rf.moe_singleton_tau > 0.f) && (rows >= 2);

    if (tid < 128) {
        sh.last.blob[tid] = rf.blobs[tid];
        sh.last.sh_bias[tid] = rf.bias ? rf.bias[tid] : 0.f;
        sh.last.sh_ebits[tid][0] = 0u;
        if constexpr (RMAX > 1) {
            if (n > 32) sh.last.sh_ebits[tid][1] = 0u;
            if (n > 64) {
                sh.last.sh_ebits[tid][2] = 0u;
                sh.last.sh_ebits[tid][3] = 0u;
            }
            if constexpr (RMAX > 8) {
                if (n > 128) {
                    sh.last.sh_ebits[tid][4] = 0u;
                    sh.last.sh_ebits[tid][5] = 0u;
                    sh.last.sh_ebits[tid][6] = 0u;
                    sh.last.sh_ebits[tid][7] = 0u;
                }
            }
        }
    }
    lds_barrier();

    for (int t = warp; t < rows; t += kWarps) {
        const float* lg = rf.logits + (size_t) t * 128;
        float s[4], b[4];
        uint32_t picked = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ex = lane + 32 * j;
            const float lv_raw = __hip_atomic_load(lg + ex, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const float si = 1.f / (1.f + expf(-lv_raw));
            s[j] = si;
            b[j] = si + sh.last.sh_bias[ex];
        }
        int32_t* out_ids = rf.ids + (size_t) t * k;
        float* out_w = rf.rw + (size_t) t * k;
        int my_id = 0;
        float my_sel = 0.f;
        for (int pick = 0; pick < k; ++pick) {
            float lv = -INFINITY, ls = 0.f;
            int li = 0x7FFFFFFF;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (!((picked >> j) & 1u)) {
                    const int ex = lane + 32 * j;
                    const float v = b[j];
                    if (v > lv || (v == lv && ex < li)) {
                        lv = v;
                        li = ex;
                        ls = s[j];
                    }
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = shfl_xor_full(lv, o);
                const int oidx = shfl_xor_full(li, o);
                const float os = shfl_xor_full(ls, o);
                if (ov > lv || (ov == lv && oidx < li)) {
                    lv = ov;
                    li = oidx;
                    ls = os;
                }
            }
            if ((li & 31) == lane) picked |= (1u << (li >> 5));
            if (lane == pick) {
                my_id = li;
                my_sel = ls;
            }
        }
        const float w0 = shfl_full(my_sel, 0);
        if (rf.moe_tail_tau > 0.f && lane >= tail_rank && lane < k && my_sel < rf.moe_tail_tau * w0) {
            my_id = -1;
            my_sel = 0.f;
        }
        if (defer_norm) {
            if (lane < k) {
                out_ids[lane] = my_id;
                out_w[lane] = (my_id >= 0) ? my_sel : 0.f;
                if (my_id >= 0) {
                    const int idx = t * k + lane;
                    atomicOr(&sh.last.sh_ebits[my_id][idx >> 5], 1u << (idx & 31));
                }
            }
        } else {
            float sum = 0.f;
            for (int pick = 0; pick < k; ++pick) sum += shfl_full(my_sel, pick);
            if (lane < k) {
                out_ids[lane] = my_id;
                out_w[lane] = (my_id >= 0) ? (my_sel / (sum + 1e-20f) * rf.weight_scale) : 0.f;
                if (my_id >= 0) {
                    const int idx = t * k + lane;
                    if constexpr (RMAX == 1) {
                        atomicOr(&sh.last.sh_ebits[my_id][0], 1u << (idx & 31));
                    } else {
                        atomicOr(&sh.last.sh_ebits[my_id][idx >> 5], 1u << (idx & 31));
                    }
                }
            }
        }
    }
    lds_barrier();
    if constexpr (RMAX > 1) {
        if (defer_norm) {
            for (int t = warp; t < rows; t += kWarps) {
                int32_t* out_ids = rf.ids + (size_t) t * k;
                float* out_w = rf.rw + (size_t) t * k;
                int my_id = (lane < k) ? out_ids[lane] : -1;
                float my_sel = (lane < k && my_id >= 0) ? out_w[lane] : 0.f;
                const float w0 = shfl_full(my_sel, 0);
                if (lane >= tail_rank && lane < k && my_id >= 0 && my_sel < rf.moe_singleton_tau * w0) {
                    int total_cnt = __popc(sh.last.sh_ebits[my_id][0]);
                    if (n > 32) total_cnt += __popc(sh.last.sh_ebits[my_id][1]);
                    if (n > 64) {
                        total_cnt += __popc(sh.last.sh_ebits[my_id][2]);
                        total_cnt += __popc(sh.last.sh_ebits[my_id][3]);
                    }
                    if constexpr (RMAX > 8) {
                        if (n > 128) {
                            total_cnt += __popc(sh.last.sh_ebits[my_id][4]);
                            total_cnt += __popc(sh.last.sh_ebits[my_id][5]);
                            total_cnt += __popc(sh.last.sh_ebits[my_id][6]);
                            total_cnt += __popc(sh.last.sh_ebits[my_id][7]);
                        }
                    }
                    if (total_cnt == 1) {
                        const int idx = t * k + lane;
                        atomicAnd(&sh.last.sh_ebits[my_id][idx >> 5], ~(1u << (idx & 31)));
                        my_id = -1;
                        my_sel = 0.f;
                        out_ids[lane] = -1;
                    }
                }
                float sum = 0.f;
                for (int pick = 0; pick < k; ++pick) sum += shfl_full(my_sel, pick);
                if (lane < k) {
                    out_w[lane] = (my_id >= 0) ? (my_sel / (sum + 1e-20f) * rf.weight_scale) : 0.f;
                }
            }
            lds_barrier();
        }
    }

    uint32_t m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
    uint32_t m4 = 0u, m5 = 0u, m6 = 0u, m7 = 0u;
    int ci = 0;
    if (tid < 128) {
        m0 = sh.last.sh_ebits[tid][0];
        if constexpr (RMAX > 1) {
            if (n > 32) m1 = sh.last.sh_ebits[tid][1];
            if (n > 64) {
                m2 = sh.last.sh_ebits[tid][2];
                m3 = sh.last.sh_ebits[tid][3];
            }
            if constexpr (RMAX > 8) {
                if (n > 128) {
                    m4 = sh.last.sh_ebits[tid][4];
                    m5 = sh.last.sh_ebits[tid][5];
                    m6 = sh.last.sh_ebits[tid][6];
                    m7 = sh.last.sh_ebits[tid][7];
                }
            }
            if (sh.last.blob[tid]) {
                ci = __popc(m0) + __popc(m1) + __popc(m2) + __popc(m3);
                if constexpr (RMAX > 8) {
                    if (n > 128) ci += __popc(m4) + __popc(m5) + __popc(m6) + __popc(m7);
                }
            }
        } else {
            if (sh.last.blob[tid]) ci = __popc(m0);
        }
    }
    bool mine = false;
    if constexpr (EP2) {
        if (warp < 4) {
#pragma unroll
            for (int cv = 1; cv <= RMAX; ++cv) {
                if (cv > rows) break;
                const uint32_t bm = ballot_full(ci == cv);
                if (lane == 0) sh.last.sh_bucket[cv - 1][warp] = bm;
            }
        }
        lds_barrier();
        if (tid == 0) {
            uint32_t sm[4] = {0u, 0u, 0u, 0u};
            int load0 = 0, load1 = 0;
            for (int cv = rows; cv >= 1; --cv) {
                const uint32_t b0 = sh.last.sh_bucket[cv - 1][0];
                const uint32_t b1 = sh.last.sh_bucket[cv - 1][1];
                const uint32_t b2 = sh.last.sh_bucket[cv - 1][2];
                const uint32_t b3 = sh.last.sh_bucket[cv - 1][3];
                if ((b0 | b1 | b2 | b3) == 0u) continue;
                const int32_t cost = 1024 + cv;
                const uint32_t bms[4] = {b0, b1, b2, b3};
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    uint32_t bm = bms[wi];
                    while (bm) {
                        const int bit = __builtin_ctz(bm);
                        bm &= bm - 1;
                        if (load0 * 100 <= load1 * bias_pct) {
                            load0 += cost;
                        } else {
                            load1 += cost;
                            sm[wi] |= (1u << bit);
                        }
                    }
                }
            }
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) sh.last.sh_mask[wi] = sm[wi];
        }
        lds_barrier();
        if (rf.owner_mask && tid < 16) rf.owner_mask[tid] = (tid < 4) ? sh.last.sh_mask[tid] : 0u;
        mine = (tid < 128) && (ci > 0) && (((sh.last.sh_mask[warp] >> lane) & 1u) == (uint32_t) rf.rank);
    } else {
        mine = (tid < 128) && (ci > 0);
    }
    const int c = mine ? ci : 0;
    int s = c, used = c > 0;
    if (warp < 4) {
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int t_s = shfl_up_full(s, o);
            const int t_u = shfl_up_full(used, o);
            if (lane >= o) {
                s += t_s;
                used += t_u;
            }
        }
        if (lane == 31) {
            sh.last.wsum[warp][0] = s;
            sh.last.wsum[warp][1] = used;
        }
    }
    lds_barrier();
    if (warp < 4) {
        int at = 0, g = 0;
        for (int j = 0; j < warp; ++j) {
            at += sh.last.wsum[j][0];
            g += sh.last.wsum[j][1];
        }
        if (c > 0) {
            const int grp = g + used - 1;
            const int p0 = at + s - c;
            const unsigned long long baddr = sh.last.blob[tid];
            if (rf.rec_blobs && grp < kAheadExperts) sh.last.gblob[grp] = baddr;
            rf.ptr[grp] = baddr;
            rf.start[grp] = p0;
            if (rf.tally) atomicAdd(&rf.tally[tid], (uint32_t) c);
            int p = p0;
            auto emit_word = [&](uint32_t m, int base) {
                while (m) {
                    const int idx = base + __builtin_ctz(m);
                    m &= m - 1;
                    rf.dst[p] = idx;
                    rf.tok[p] = (k == 8) ? (idx >> 3) : (idx / k);
                    ++p;
                }
            };
            emit_word(m0, 0);
            if constexpr (RMAX > 1) {
                if (n > 32) emit_word(m1, 32);
                if (n > 64) {
                    emit_word(m2, 64);
                    emit_word(m3, 96);
                }
                if constexpr (RMAX > 8) {
                    if (n > 128) {
                        emit_word(m4, 128);
                        emit_word(m5, 160);
                        emit_word(m6, 192);
                        emit_word(m7, 224);
                    }
                }
            }
        }
        if (tid == 127) {
            rf.start[g + used] = at + s;
            rf.start[g + used + 1] = at + s;
            *rf.n_groups = g + used;
            if (rf.rec_blobs) sh.last.groups = g + used;
        }
    }
    if (rf.rec_blobs) {
        lds_barrier();
        if (tid < kAheadExperts) {
            const int ng = sh.last.groups;
            rf.rec_blobs[tid] = tid < ng ? sh.last.gblob[tid] : 0ull;
            if (tid == 0 && rf.rec_n) *rf.rec_n = ng < kAheadExperts ? ng : kAheadExperts;
        }
    }
}

// 256-thread fused router GEMV + last-CTA planner using preloaded w0/w1 (64 CTAs, 2 experts/CTA, GL2-coherent x loads).
template <int RMAX, bool EP2, bool RESET_NRM_DONE>
__device__ __forceinline__ void router_ep_stage_256_hip(const float* __restrict__ x,
                                                        const float4 (&w0)[3],
                                                        const float4 (&w1)[3],
                                                        const RouterFuseArgs& rf,
                                                        int rows, int bias_pct, int e0, int tid,
                                                        RouterStageShmem<RMAX>& sh) {
    constexpr int kGemvWarps = 8;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    auto load_x4_agent = [](const float* __restrict__ p) -> float4 {
        const uint64_t* __restrict__ p64 = reinterpret_cast<const uint64_t*>(p);
        const uint64_t u0 = __hip_atomic_load(p64 + 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const uint64_t u1 = __hip_atomic_load(p64 + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const float2 f0 = __builtin_bit_cast(float2, u0);
        const float2 f1 = __builtin_bit_cast(float2, u1);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    };

    auto eval_row = [&](int t) {
        const float* __restrict__ xt = x + (size_t) t * kWidth;
        const float4 a0 = load_x4_agent(xt + (size_t) tid * 4);
        const float4 a1 = load_x4_agent(xt + (size_t) (256 + tid) * 4);
        float4 a2{};
        if (tid < 64) a2 = load_x4_agent(xt + (size_t) (512 + tid) * 4);
        float acc0 = fmaf(w0[0].x, a0.x, 0.f);
        acc0 = fmaf(w0[0].y, a0.y, acc0);
        acc0 = fmaf(w0[0].z, a0.z, acc0);
        acc0 = fmaf(w0[0].w, a0.w, acc0);
        acc0 = fmaf(w0[1].x, a1.x, acc0);
        acc0 = fmaf(w0[1].y, a1.y, acc0);
        acc0 = fmaf(w0[1].z, a1.z, acc0);
        acc0 = fmaf(w0[1].w, a1.w, acc0);
        float acc1 = fmaf(w1[0].x, a0.x, 0.f);
        acc1 = fmaf(w1[0].y, a0.y, acc1);
        acc1 = fmaf(w1[0].z, a0.z, acc1);
        acc1 = fmaf(w1[0].w, a0.w, acc1);
        acc1 = fmaf(w1[1].x, a1.x, acc1);
        acc1 = fmaf(w1[1].y, a1.y, acc1);
        acc1 = fmaf(w1[1].z, a1.z, acc1);
        acc1 = fmaf(w1[1].w, a1.w, acc1);
        if (tid < 64) {
            acc0 = fmaf(w0[2].x, a2.x, acc0);
            acc0 = fmaf(w0[2].y, a2.y, acc0);
            acc0 = fmaf(w0[2].z, a2.z, acc0);
            acc0 = fmaf(w0[2].w, a2.w, acc0);
            acc1 = fmaf(w1[2].x, a2.x, acc1);
            acc1 = fmaf(w1[2].y, a2.y, acc1);
            acc1 = fmaf(w1[2].z, a2.z, acc1);
            acc1 = fmaf(w1[2].w, a2.w, acc1);
        }
        const float s0 = warp_sum(acc0);
        const float s1 = warp_sum(acc1);
        if (lane == 0) {
            sh.red[(t * 2 + 0) * kGemvWarps + warp] = s0;
            sh.red[(t * 2 + 1) * kGemvWarps + warp] = s1;
        }
    };

    if constexpr (RMAX == 1) {
        eval_row(0);
    } else {
#pragma clang loop unroll(disable)
        for (int t = 0; t < rows; ++t) eval_row(t);
    }
    lds_barrier();
    if (tid < rows * 2) {
        const int t = tid >> 1;
        const int ei = tid & 1;
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < kGemvWarps; ++i) s += sh.red[tid * kGemvWarps + i];
        __hip_atomic_store(rf.logits + (size_t) t * 128 + (e0 + ei), s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    router_wait_store_and_barrier();
    if (tid == 0) {
        const int done = __hip_atomic_fetch_add(rf.done_cnt, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        const bool last = (done == 63);
        sh.is_last = last ? 1 : 0;
        if (last) {
            __hip_atomic_store(rf.done_cnt, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if constexpr (RESET_NRM_DONE) {
                __hip_atomic_store(rf.done_cnt + 1, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
    lds_barrier();
    if (!sh.is_last) return;
    router_ep_finish_last_cta<RMAX, 256, EP2>(rf, rows, bias_pct, tid, sh);
}

// 128-thread fused router GEMV + last-CTA planner for ctrl_all_hip_kernel Stage 4 (CTAs 0..63, 4 warps, vectorized float4/BF16).
template <int RMAX, bool EP2>
__device__ __forceinline__ void router_ep_stage_128_hip(const float* __restrict__ x,
                                                        const RouterFuseArgs& rf,
                                                        int rows, int bias_pct, int e0, int tid,
                                                        RouterStageShmem<RMAX>& sh) {
    constexpr int kGemvThreads = 128;
    constexpr int kGemvWarps = 4;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    auto load_x4_agent = [](const float* __restrict__ p) -> float4 {
        const uint64_t* __restrict__ p64 = reinterpret_cast<const uint64_t*>(p);
        const uint64_t u0 = __hip_atomic_load(p64 + 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const uint64_t u1 = __hip_atomic_load(p64 + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const float2 f0 = __builtin_bit_cast(float2, u0);
        const float2 f1 = __builtin_bit_cast(float2, u1);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    };
    auto load_x2_agent = [](const float* __restrict__ p) -> float2 {
        const uint64_t u0 = __hip_atomic_load(reinterpret_cast<const uint64_t*>(p), __ATOMIC_RELAXED,
                                              __HIP_MEMORY_SCOPE_AGENT);
        return __builtin_bit_cast(float2, u0);
    };

    if (rf.gate_bf16) {
        const uint4* __restrict__ ge0 = reinterpret_cast<const uint4*>(rf.gate_bf16 + (size_t) e0 * kWidth);
        const uint4* __restrict__ ge1 = reinterpret_cast<const uint4*>(rf.gate_bf16 + (size_t) (e0 + 1) * kWidth);
        const uint4 w0a = ge0[tid], w0b = ge0[128 + tid];
        const uint4 w1a = ge1[tid], w1b = ge1[128 + tid];
        const uint2 w0t = reinterpret_cast<const uint2*>(rf.gate_bf16 + (size_t) e0 * kWidth + 2048)[tid & 63];
        const uint2 w1t = reinterpret_cast<const uint2*>(rf.gate_bf16 + (size_t) (e0 + 1) * kWidth + 2048)[tid & 63];
        auto fma_u32_bf16 = [](uint32_t u, float2 x2, float acc) -> float {
            const float w_lo = __uint_as_float(u << 16);
            const float w_hi = __uint_as_float(u & 0xffff0000u);
            return fmaf(w_hi, x2.y, fmaf(w_lo, x2.x, acc));
        };
        auto dot_row_bf16 = [&](int t) {
            const float* __restrict__ xt = x + (size_t) t * kWidth;
            const float4 xa0 = load_x4_agent(xt + (size_t) tid * 8 + 0);
            const float4 xa1 = load_x4_agent(xt + (size_t) tid * 8 + 4);
            const float4 xb0 = load_x4_agent(xt + 1024 + (size_t) tid * 8 + 0);
            const float4 xb1 = load_x4_agent(xt + 1024 + (size_t) tid * 8 + 4);
            float acc0 = fma_u32_bf16(w0a.x, make_float2(xa0.x, xa0.y), 0.f);
            acc0 = fma_u32_bf16(w0a.y, make_float2(xa0.z, xa0.w), acc0);
            acc0 = fma_u32_bf16(w0a.z, make_float2(xa1.x, xa1.y), acc0);
            acc0 = fma_u32_bf16(w0a.w, make_float2(xa1.z, xa1.w), acc0);
            acc0 = fma_u32_bf16(w0b.x, make_float2(xb0.x, xb0.y), acc0);
            acc0 = fma_u32_bf16(w0b.y, make_float2(xb0.z, xb0.w), acc0);
            acc0 = fma_u32_bf16(w0b.z, make_float2(xb1.x, xb1.y), acc0);
            acc0 = fma_u32_bf16(w0b.w, make_float2(xb1.z, xb1.w), acc0);
            float acc1 = fma_u32_bf16(w1a.x, make_float2(xa0.x, xa0.y), 0.f);
            acc1 = fma_u32_bf16(w1a.y, make_float2(xa0.z, xa0.w), acc1);
            acc1 = fma_u32_bf16(w1a.z, make_float2(xa1.x, xa1.y), acc1);
            acc1 = fma_u32_bf16(w1a.w, make_float2(xa1.z, xa1.w), acc1);
            acc1 = fma_u32_bf16(w1b.x, make_float2(xb0.x, xb0.y), acc1);
            acc1 = fma_u32_bf16(w1b.y, make_float2(xb0.z, xb0.w), acc1);
            acc1 = fma_u32_bf16(w1b.z, make_float2(xb1.x, xb1.y), acc1);
            acc1 = fma_u32_bf16(w1b.w, make_float2(xb1.z, xb1.w), acc1);
            if (tid < 64) {
                const float4 xt4 = load_x4_agent(xt + 2048 + (size_t) tid * 4);
                acc0 = fma_u32_bf16(w0t.x, make_float2(xt4.x, xt4.y), acc0);
                acc0 = fma_u32_bf16(w0t.y, make_float2(xt4.z, xt4.w), acc0);
                acc1 = fma_u32_bf16(w1t.x, make_float2(xt4.x, xt4.y), acc1);
                acc1 = fma_u32_bf16(w1t.y, make_float2(xt4.z, xt4.w), acc1);
            }
            const float s0 = warp_sum(acc0);
            const float s1 = warp_sum(acc1);
            if (lane == 0) {
                sh.red[(t * 2 + 0) * kGemvWarps + warp] = s0;
                sh.red[(t * 2 + 1) * kGemvWarps + warp] = s1;
            }
        };
        if constexpr (RMAX == 1) {
            dot_row_bf16(0);
        } else {
#pragma clang loop unroll(disable)
            for (int t = 0; t < rows; ++t) dot_row_bf16(t);
        }
    } else {
        const float4* __restrict__ ge0 = reinterpret_cast<const float4*>(rf.gate + (size_t) e0 * kWidth);
        const float4* __restrict__ ge1 = reinterpret_cast<const float4*>(rf.gate + (size_t) (e0 + 1) * kWidth);
        float4 w0[4], w1[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) w0[c] = ge0[tid + c * kGemvThreads];
#pragma unroll
        for (int c = 0; c < 4; ++c) w1[c] = ge1[tid + c * kGemvThreads];
        const float2 w0t = reinterpret_cast<const float2*>(rf.gate + (size_t) e0 * kWidth + 2048)[tid];
        const float2 w1t = reinterpret_cast<const float2*>(rf.gate + (size_t) (e0 + 1) * kWidth + 2048)[tid];

        auto dot_row = [&](int t) {
            const float* __restrict__ xt = x + (size_t) t * kWidth;
            float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 xv = load_x4_agent(xt + (size_t) (tid + c * kGemvThreads) * 4);
                acc0 = fmaf(w0[c].x, xv.x, acc0);
                acc0 = fmaf(w0[c].y, xv.y, acc0);
                acc0 = fmaf(w0[c].z, xv.z, acc0);
                acc0 = fmaf(w0[c].w, xv.w, acc0);
                acc1 = fmaf(w1[c].x, xv.x, acc1);
                acc1 = fmaf(w1[c].y, xv.y, acc1);
                acc1 = fmaf(w1[c].z, xv.z, acc1);
                acc1 = fmaf(w1[c].w, xv.w, acc1);
            }
            const float2 xt2 = load_x2_agent(xt + 2048 + (size_t) tid * 2);
            acc0 = fmaf(w0t.x, xt2.x, acc0);
            acc0 = fmaf(w0t.y, xt2.y, acc0);
            acc1 = fmaf(w1t.x, xt2.x, acc1);
            acc1 = fmaf(w1t.y, xt2.y, acc1);
            const float s0 = warp_sum(acc0);
            const float s1 = warp_sum(acc1);
            if (lane == 0) {
                sh.red[(t * 2 + 0) * kGemvWarps + warp] = s0;
                sh.red[(t * 2 + 1) * kGemvWarps + warp] = s1;
            }
        };

        if constexpr (RMAX == 1) {
            dot_row(0);
        } else {
#pragma clang loop unroll(disable)
            for (int t = 0; t < rows; ++t) dot_row(t);
        }
    }
    lds_barrier();
    if (tid < rows * 2) {
        const int t = tid >> 1;
        const int ei = tid & 1;
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < kGemvWarps; ++i) s += sh.red[tid * kGemvWarps + i];
        __hip_atomic_store(rf.logits + (size_t) t * 128 + (e0 + ei), s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    router_wait_store_and_barrier();
    if (tid == 0) {
        const int done = __hip_atomic_fetch_add(rf.done_cnt, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        const bool last = (done == 63);
        sh.is_last = last ? 1 : 0;
        if (last) __hip_atomic_store(rf.done_cnt, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    lds_barrier();
    if (!sh.is_last) return;
    router_ep_finish_last_cta<RMAX, 128, EP2>(rf, rows, bias_pct, tid, sh);
}

// 128-thread 32-CTA (4 experts/CTA) fused router GEMV + last-CTA planner for 36-CTA ctrl_all_wmma_36_hip_kernel Stage 4.
template <int RMAX, bool EP2>
__device__ __forceinline__ void router_ep_stage_128_4exp_hip(const float* __restrict__ x,
                                                             const RouterFuseArgs& rf,
                                                             int rows, int bias_pct, int e0, int tid,
                                                             RouterStageShmem<RMAX>& sh) {
    constexpr int kGemvThreads = 128;
    constexpr int kGemvWarps = 4;
    constexpr int kNV2 = kWidth / (kGemvThreads * 2);   // 9 float2s/thread
    static_assert(kNV2 == 9, "router_ep_stage_128_4exp_hip expects kWidth == 2304");
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if constexpr (RMAX <= 8) {
        const float2* __restrict__ ge0 = reinterpret_cast<const float2*>(rf.gate + (size_t) (e0 + 0) * kWidth);
        const float2* __restrict__ ge1 = reinterpret_cast<const float2*>(rf.gate + (size_t) (e0 + 1) * kWidth);
        const float2* __restrict__ ge2 = reinterpret_cast<const float2*>(rf.gate + (size_t) (e0 + 2) * kWidth);
        const float2* __restrict__ ge3 = reinterpret_cast<const float2*>(rf.gate + (size_t) (e0 + 3) * kWidth);
        float2 w0[kNV2], w1[kNV2], w2[kNV2], w3[kNV2];
#pragma unroll
        for (int c = 0; c < kNV2; ++c) w0[c] = ge0[tid + c * kGemvThreads];
#pragma unroll
        for (int c = 0; c < kNV2; ++c) w1[c] = ge1[tid + c * kGemvThreads];
#pragma unroll
        for (int c = 0; c < kNV2; ++c) w2[c] = ge2[tid + c * kGemvThreads];
#pragma unroll
        for (int c = 0; c < kNV2; ++c) w3[c] = ge3[tid + c * kGemvThreads];

        auto dot_row4 = [&](int t) {
            const uint64_t* __restrict__ x64 = reinterpret_cast<const uint64_t*>(x + (size_t) t * kWidth);
            float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
#pragma unroll
            for (int b = 0; b < 3; ++b) {
                const uint64_t u0 = __hip_atomic_load(x64 + tid + (b * 3 + 0) * kGemvThreads, __ATOMIC_RELAXED,
                                                      __HIP_MEMORY_SCOPE_AGENT);
                const uint64_t u1 = __hip_atomic_load(x64 + tid + (b * 3 + 1) * kGemvThreads, __ATOMIC_RELAXED,
                                                      __HIP_MEMORY_SCOPE_AGENT);
                const uint64_t u2 = __hip_atomic_load(x64 + tid + (b * 3 + 2) * kGemvThreads, __ATOMIC_RELAXED,
                                                      __HIP_MEMORY_SCOPE_AGENT);
                const float2 xv0 = __builtin_bit_cast(float2, u0);
                const float2 xv1 = __builtin_bit_cast(float2, u1);
                const float2 xv2 = __builtin_bit_cast(float2, u2);
                acc0 = fmaf(w0[b * 3 + 0].x, xv0.x, acc0);
                acc0 = fmaf(w0[b * 3 + 0].y, xv0.y, acc0);
                acc1 = fmaf(w1[b * 3 + 0].x, xv0.x, acc1);
                acc1 = fmaf(w1[b * 3 + 0].y, xv0.y, acc1);
                acc2 = fmaf(w2[b * 3 + 0].x, xv0.x, acc2);
                acc2 = fmaf(w2[b * 3 + 0].y, xv0.y, acc2);
                acc3 = fmaf(w3[b * 3 + 0].x, xv0.x, acc3);
                acc3 = fmaf(w3[b * 3 + 0].y, xv0.y, acc3);
                acc0 = fmaf(w0[b * 3 + 1].x, xv1.x, acc0);
                acc0 = fmaf(w0[b * 3 + 1].y, xv1.y, acc0);
                acc1 = fmaf(w1[b * 3 + 1].x, xv1.x, acc1);
                acc1 = fmaf(w1[b * 3 + 1].y, xv1.y, acc1);
                acc2 = fmaf(w2[b * 3 + 1].x, xv1.x, acc2);
                acc2 = fmaf(w2[b * 3 + 1].y, xv1.y, acc2);
                acc3 = fmaf(w3[b * 3 + 1].x, xv1.x, acc3);
                acc3 = fmaf(w3[b * 3 + 1].y, xv1.y, acc3);
                acc0 = fmaf(w0[b * 3 + 2].x, xv2.x, acc0);
                acc0 = fmaf(w0[b * 3 + 2].y, xv2.y, acc0);
                acc1 = fmaf(w1[b * 3 + 2].x, xv2.x, acc1);
                acc1 = fmaf(w1[b * 3 + 2].y, xv2.y, acc1);
                acc2 = fmaf(w2[b * 3 + 2].x, xv2.x, acc2);
                acc2 = fmaf(w2[b * 3 + 2].y, xv2.y, acc2);
                acc3 = fmaf(w3[b * 3 + 2].x, xv2.x, acc3);
                acc3 = fmaf(w3[b * 3 + 2].y, xv2.y, acc3);
                __builtin_amdgcn_sched_barrier(0);
            }
            const float s0 = warp_sum(acc0);
            const float s1 = warp_sum(acc1);
            const float s2 = warp_sum(acc2);
            const float s3 = warp_sum(acc3);
            if (lane == 0) {
                sh.red[(t * 4 + 0) * kGemvWarps + warp] = s0;
                sh.red[(t * 4 + 1) * kGemvWarps + warp] = s1;
                sh.red[(t * 4 + 2) * kGemvWarps + warp] = s2;
                sh.red[(t * 4 + 3) * kGemvWarps + warp] = s3;
            }
        };

        if constexpr (RMAX == 1) {
            dot_row4(0);
        } else {
#pragma clang loop unroll(disable)
            for (int t = 0; t < rows; ++t) dot_row4(t);
        }
        lds_barrier();
        if (tid < rows * 4) {
            const int t = tid >> 2;
            const int ei = tid & 3;
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < kGemvWarps; ++i) s += sh.red[tid * kGemvWarps + i];
            __hip_atomic_store(rf.logits + (size_t) t * 128 + (e0 + ei), s, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
        }
    } else {
        auto run_pair = [&](int e_pair) {
            const float2* __restrict__ ge0 = reinterpret_cast<const float2*>(rf.gate + (size_t) e_pair * kWidth);
            const float2* __restrict__ ge1 = reinterpret_cast<const float2*>(rf.gate + (size_t) (e_pair + 1) * kWidth);
            float2 w0[kNV2], w1[kNV2];
#pragma unroll
            for (int c = 0; c < kNV2; ++c) w0[c] = ge0[tid + c * kGemvThreads];
#pragma unroll
            for (int c = 0; c < kNV2; ++c) w1[c] = ge1[tid + c * kGemvThreads];

            auto dot_row = [&](int t) {
                const uint64_t* __restrict__ x64 = reinterpret_cast<const uint64_t*>(x + (size_t) t * kWidth);
                float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
                for (int b = 0; b < 3; ++b) {
                    const uint64_t u0 = __hip_atomic_load(x64 + tid + (b * 3 + 0) * kGemvThreads, __ATOMIC_RELAXED,
                                                          __HIP_MEMORY_SCOPE_AGENT);
                    const uint64_t u1 = __hip_atomic_load(x64 + tid + (b * 3 + 1) * kGemvThreads, __ATOMIC_RELAXED,
                                                          __HIP_MEMORY_SCOPE_AGENT);
                    const uint64_t u2 = __hip_atomic_load(x64 + tid + (b * 3 + 2) * kGemvThreads, __ATOMIC_RELAXED,
                                                          __HIP_MEMORY_SCOPE_AGENT);
                    const float2 xv0 = __builtin_bit_cast(float2, u0);
                    const float2 xv1 = __builtin_bit_cast(float2, u1);
                    const float2 xv2 = __builtin_bit_cast(float2, u2);
                    acc0 = fmaf(w0[b * 3 + 0].x, xv0.x, acc0);
                    acc0 = fmaf(w0[b * 3 + 0].y, xv0.y, acc0);
                    acc1 = fmaf(w1[b * 3 + 0].x, xv0.x, acc1);
                    acc1 = fmaf(w1[b * 3 + 0].y, xv0.y, acc1);
                    acc0 = fmaf(w0[b * 3 + 1].x, xv1.x, acc0);
                    acc0 = fmaf(w0[b * 3 + 1].y, xv1.y, acc0);
                    acc1 = fmaf(w1[b * 3 + 1].x, xv1.x, acc1);
                    acc1 = fmaf(w1[b * 3 + 1].y, xv1.y, acc1);
                    acc0 = fmaf(w0[b * 3 + 2].x, xv2.x, acc0);
                    acc0 = fmaf(w0[b * 3 + 2].y, xv2.y, acc0);
                    acc1 = fmaf(w1[b * 3 + 2].x, xv2.x, acc1);
                    acc1 = fmaf(w1[b * 3 + 2].y, xv2.y, acc1);
                    __builtin_amdgcn_sched_barrier(0);
                }
                const float s0 = warp_sum(acc0);
                const float s1 = warp_sum(acc1);
                if (lane == 0) {
                    sh.red[(t * 2 + 0) * kGemvWarps + warp] = s0;
                    sh.red[(t * 2 + 1) * kGemvWarps + warp] = s1;
                }
            };

#pragma clang loop unroll(disable)
            for (int t = 0; t < rows; ++t) dot_row(t);
            lds_barrier();
            if (tid < rows * 2) {
                const int t = tid >> 1;
                const int ei = tid & 1;
                float s = 0.f;
#pragma unroll
                for (int i = 0; i < kGemvWarps; ++i) s += sh.red[tid * kGemvWarps + i];
                __hip_atomic_store(rf.logits + (size_t) t * 128 + (e_pair + ei), s, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
            }
        };

        run_pair(e0);
        lds_barrier();
        run_pair(e0 + 2);
    }
    router_wait_store_and_barrier();
    if (tid == 0) {
        const int done = __hip_atomic_fetch_add(rf.done_cnt, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        const bool last = (done == 31);
        sh.is_last = last ? 1 : 0;
        if (last) __hip_atomic_store(rf.done_cnt, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    lds_barrier();
    if (!sh.is_last) return;
    router_ep_finish_last_cta<RMAX, 128, EP2>(rf, rows, bias_pct, tid, sh);
}

// 256-thread (8 warps, kPer = 9) block-residual mix completion + RMSNorm -> SCOPE_AGENT norm_out + optional Q8_1.
// `part[0..2*n-1]` must already contain each state's partial (ss, dot) across this thread's 9 channels (tid + j*256).
// `red` needs 2 * kMaxMix * (8 + 1) = 108 floats in LDS.
__device__ __forceinline__ void post_attn_mix_norm_256_hip(const PostAttn& a, int r, int nb, int tid,
                                                           const float (&res)[9], float (&part)[2 * kMaxMix],
                                                           float* red) {
    constexpr int kWarps256 = 8;
    const int n = nb + 1;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const float tot = warp_totals12(part, lane);
    if (!(lane & 1) && (!(lane & 4) || !(lane & 2))) {
        red[(6 * ((lane >> 4) & 1) + 3 * ((lane >> 3) & 1) + ((lane & 4) ? 2 : (lane >> 1) & 1)) * kWarps256 + w] = tot;
    }
    lds_barrier();
    float* hand = red + 2 * kMaxMix * kWarps256;
    if (w == 0) {
        float s = 0.f;
        if (lane < 2 * kMaxMix) {
#pragma unroll
            for (int j = 0; j < kWarps256; ++j) s += red[lane * kWarps256 + j];
        }
        const float inv_l = rsqrtf(s / (float) kWidth + 1e-6f);
        const int i2 = 2 * (lane % kMaxMix);
        const float ii = shfl_full(inv_l, i2);
        const float dot = shfl_full(s, i2 + 1);
        const bool mine = lane < n;
        const float inv = mine ? ii : 0.f;
        const float sc = mine ? dot * inv * rsqrtf((float) kWidth) : -INFINITY;
        float m = sc;
#pragma unroll
        for (int o = 4; o; o >>= 1) m = fmaxf(m, shfl_xor_full(m, o));
        m = shfl_full(m, 0);
        const float e = mine ? expf(sc - m) : 0.f;
        float den = 0.f;
#pragma unroll
        for (int i = 0; i < kMaxMix; ++i) den += shfl_full(e, i);
        if (lane < kMaxMix) {
            hand[lane] = e / den;
            hand[kMaxMix + lane] = inv;
        }
    }
    lds_barrier();

    float mixed[9];
#pragma unroll
    for (int j = 0; j < 9; ++j) mixed[j] = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float* st = (i < a.n_blocks ? a.blocks[i] : a.hid) + (size_t) r * kWidth;
        const float wi = hand[i];
        const float invi = hand[kMaxMix + i];
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            mixed[j] = fmaf(wi, st[tid + j * 256] * invi, mixed[j]);
        }
    }
    {
        const float w_res = hand[nb];
        const float inv_res = hand[kMaxMix + nb];
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            mixed[j] = fmaf(w_res, res[j] * inv_res, mixed[j]);
        }
    }

    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 9; ++j) ss = fmaf(mixed[j], mixed[j], ss);
    ss = warp_sum(ss);
    if (lane == 0) red[w] = ss;
    lds_barrier();
    if (tid == 0) {
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < kWarps256; ++j) s += red[j];
        red[kWarps256] = s;
    }
    lds_barrier();
    const float inv = rsqrtf(red[kWarps256] / (float) kWidth + a.eps);
    float* const out_row = a.norm_out + (size_t) r * kWidth;
    Q81* const q8_row = a.q8 ? (reinterpret_cast<Q81*>(a.q8) + (size_t) r * (kWidth / 32)) : nullptr;
#pragma clang loop unroll(disable)
    for (int j = 0; j < 9; ++j) {
        const int c = tid + j * 256;
        const float y = mixed[j] * inv * a.norm[c];
        __hip_atomic_store(out_row + c, y, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (q8_row) {
            q8_store1_hip(y, q8_row + (w + 8 * j), lane);
        }
    }
}
#endif

}  // namespace basalt::models::inkling2::glue_common
