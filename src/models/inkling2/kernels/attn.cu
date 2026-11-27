// src/models/inkling2/kernels/attn.cu - Inkling 2's decode attention: a query head's scores take a per-query relative bias
// over the last kExtent positions, and a per-query sink logit sits in the softmax's denominator.
//
// A row's keys split in slices whose size comes from the row's own key count alone (whole tiles of the block's four warps,
// at most kMaxSplits slices), so a row's bits do not depend on the other rows of its call or on the launch's bound. A block
// takes one row, one key/value head (its three query heads) and one slice; each warp walks its tiles of 32 keys with a lane
// a key: the lane loads its key's row and scores it in registers, puts its value row in shared memory, and the lanes then
// sum the values with four channels a lane. A second kernel merges a row's slices with the sink, gates the heads and rounds
// them to the q8_1 blocks of the output projection.
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "prep.cuh"
#include "slices.hpp"

#if !defined(__HIP_PLATFORM_AMD__)
#include <cooperative_groups.h>
#endif
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>

namespace basalt::models::inkling2 {
namespace {

namespace bk = basalt::kernels;

constexpr int kWarps = 4;
constexpr int kTile = 32;
constexpr int kUnit = kWarps * kTile;        // keys of one pass of the block's warps
constexpr int kGroup = kHeads / kKvHeads;    // 3 query heads a key/value head
#if defined(__HIP_PLATFORM_AMD__)
constexpr int kMaxSplits = 256;
#else
constexpr int kMaxSplits = 64;
#endif
constexpr int kVStride = kHeadDim / 2 + 4;   // words a value row takes in shared memory (the lanes' stores do not collide)

struct Q81 {
    half2 ds;
    int8_t qs[32];
};

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("inkling2 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__))
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), (16 << 10) | 0x1F));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), (8 << 10) | 0x1F));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), (4 << 10) | 0x1F));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), (2 << 10) | 0x1F));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), (1 << 10) | 0x1F));
    return v;
#else
#pragma unroll
    for (int m = 16; m; m >>= 1) {
#if defined(__HIP_PLATFORM_AMD__)
        v += __shfl_xor(v, m);
#else
        v += __shfl_xor_sync(0xffffffffu, v, m);
#endif
    }
    return v;
#endif
}
__device__ __forceinline__ float warp_max(float v) {
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__))
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), (16 << 10) | 0x1F)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), (8 << 10) | 0x1F)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), (4 << 10) | 0x1F)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), (2 << 10) | 0x1F)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), (1 << 10) | 0x1F)));
    return v;
#else
#pragma unroll
    for (int m = 16; m; m >>= 1) {
#if defined(__HIP_PLATFORM_AMD__)
        v = fmaxf(v, __shfl_xor(v, m));
#else
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
#endif
    }
    return v;
#endif
}

#if !defined(__HIP_PLATFORM_AMD__)
// The keys a slice of a row with n keys covers: whole passes of the block, at most kMaxSplits slices.
__host__ __device__ __forceinline__ int span_of(int n) {
    const int units = (n + kUnit * kMaxSplits - 1) / (kUnit * kMaxSplits);
    return (units > 1 ? units : 1) * kUnit;
}
#endif

#if defined(__HIP_PLATFORM_AMD__)
constexpr float kLog2e = 1.4426950408889634074f;

__device__ __forceinline__ void lds_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait 0xffff" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float fast_exp2f(float x) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    float r;
    asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
#else
    return exp2f(x);
#endif
}

// Aligned split span depending ONLY on a row's own (n, window, short_span, long_splits) (row-independent & launch-bound-independent):
// When short_span is true: 16 for n <= 240, 32 for n <= 512, 64 for n <= 4096 (full) / 4032 (SWA),
// and multiples of 64 above 4096/4032, always <= 64 (or `long_splits` up to kMaxSplits when n >= 32768 && window == 0).
__host__ __device__ __forceinline__ int hip_max_splits_for(int64_t keys, int window, int long_splits) {
    if (window != 0) return 63;
    if (keys >= 32768 && long_splits > 64) return (long_splits <= kMaxSplits) ? long_splits : kMaxSplits;
    return 64;
}

__host__ __device__ __forceinline__ int hip_aligned_span_of(
    int n, int window = 0, bool short_span = false, int long_splits = 64) {
    if (short_span) {
        if (n <= 240) return 16;
        if (n <= 512) return 32;
    }
    const int max_s = hip_max_splits_for(n, window, long_splits);
    if (n <= 64 * max_s) return 64;
    int units = (n + 64 * max_s - 1) / (64 * max_s);
    if (window == 0 && max_s >= 64 && units >= 16 && (units & 1) == 0) ++units;
    return units * 64;
}
#endif

template <class ArgsT>
__device__ __forceinline__ void row_keys(const ArgsT& a, int r, int& p, int& lo, int& n) {
    p = a.pos[r];
    lo = a.window > 0 ? max(0, p - a.window + 1) : 0;
    n = p + 1 - lo;
}

#if !defined(__HIP_PLATFORM_AMD__)
// 8 cache values as fp32 from 16 bytes of fp16 (or the first 8 of 16 bytes of E4M3, `hi` picking the other 8)
__device__ __forceinline__ void unpack8_f16(const uint4 u, float (&f)[8]) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 t = __half22float2(*reinterpret_cast<const __half2*>(&w[i]));
        f[2 * i] = t.x;
        f[2 * i + 1] = t.y;
    }
}
__device__ __forceinline__ void unpack16_fp8(const uint4 u, float (&f)[16]) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#if defined(__HIP_PLATFORM_AMD__)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto a = __builtin_amdgcn_cvt_pk_f32_fp8(w[i], false);
        const auto b = __builtin_amdgcn_cvt_pk_f32_fp8(w[i], true);
        f[4 * i] = a[0];
        f[4 * i + 1] = a[1];
        f[4 * i + 2] = b[0];
        f[4 * i + 3] = b[1];
    }
#else
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_fp8x2_e4m3 lo, hi;
        lo.__x = (__nv_fp8x2_storage_t) (w[i] & 0xFFFF);
        hi.__x = (__nv_fp8x2_storage_t) (w[i] >> 16);
        const float2 a = (float2) lo, b = (float2) hi;
        f[4 * i] = a.x;
        f[4 * i + 1] = a.y;
        f[4 * i + 2] = b.x;
        f[4 * i + 3] = b.y;
    }
#endif
}

struct Smem {
    float q[kGroup][kHeadDim];
    float rs[kGroup][kRel];
    uint32_t v[kWarps][kTile][kVStride];   // a tile's value rows as fp16 pairs
    float m[kWarps][kGroup], l[kWarps][kGroup];
    float acc[kWarps][kGroup][kHeadDim];
};

template <bool FP8>
__global__ void __launch_bounds__(kWarps * 32) attn_split_kernel(AttnArgs a, int z, float* __restrict__ part_ml,
                                                                 float* __restrict__ part_acc) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
    const int r = blockIdx.x, g = blockIdx.y, s = blockIdx.z;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kvh = a.kv_heads, nh = kvh * kGroup;
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    int p, lo, n;
    row_keys(a, r, p, lo, n);
    const int span = span_of(n);
    if (s * span >= n) return;   // past this row's slices
    const int s_lo = lo + s * span, s_hi = min(p + 1, s_lo + span);
    constexpr int kRowBytes = FP8 ? kHeadDim : kHeadDim * 2;
    constexpr int kLoads = kRowBytes / 16;
    const uint8_t* kbase = static_cast<const uint8_t*>(a.k_cache) + (size_t) g * kRowBytes;
    const uint8_t* vbase = static_cast<const uint8_t*>(a.v_cache) + (size_t) g * kRowBytes;
#if defined(__HIP_PLATFORM_AMD__)
    const int t_first = s_lo + w * kTile;
    for (int i = threadIdx.x; i < kGroup * kHeadDim; i += blockDim.x)
        sm.q[i / kHeadDim][i % kHeadDim] = a.q[((size_t) r * nh + g * kGroup) * kHeadDim + i];
    for (int i = threadIdx.x; i < kGroup * kRel; i += blockDim.x)
        sm.rs[i / kRel][i % kRel] = a.r[((size_t) r * nh + g * kGroup) * kRel + i];
    __syncthreads();
    float m[kGroup], l[kGroup], acc[kGroup][4];
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        m[h] = -INFINITY;
        l[h] = 0.f;
#pragma unroll
        for (int u = 0; u < 4; ++u) acc[h][u] = 0.f;
    }
    for (int t0 = t_first; t0 < s_hi; t0 += kUnit) {
        const int key = t0 + lane;
        const bool valid = key < s_hi;
        const size_t cell = valid ? (size_t) (key % a.cap) * kvh * kRowBytes : 0;
        const uint4* kp = reinterpret_cast<const uint4*>(kbase + cell);
        const uint4* vp = reinterpret_cast<const uint4*>(vbase + cell);
        // the lane's key scored for the three heads, streaming one 16-byte piece at a time to avoid register spills
        float sc[kGroup] = {0.f, 0.f, 0.f};
        uint4 ku = valid ? kp[0] : make_uint4(0, 0, 0, 0);
#pragma clang loop unroll(disable)
        for (int i = 0; i < kLoads; ++i) {
            const uint4 kn = (valid && i + 1 < kLoads) ? kp[i + 1] : make_uint4(0, 0, 0, 0);
            if constexpr (FP8) {
                float f[16];
                unpack16_fp8(ku, f);
#pragma unroll
                for (int u = 0; u < 4; ++u) {
#pragma unroll
                    for (int h = 0; h < kGroup; ++h) {
                        const float4 qv = *reinterpret_cast<const float4*>(&sm.q[h][16 * i + 4 * u]);
                        sc[h] = fmaf(qv.x, f[4 * u + 0], sc[h]);
                        sc[h] = fmaf(qv.y, f[4 * u + 1], sc[h]);
                        sc[h] = fmaf(qv.z, f[4 * u + 2], sc[h]);
                        sc[h] = fmaf(qv.w, f[4 * u + 3], sc[h]);
                    }
                }
            } else {
                float f[8];
                unpack8_f16(ku, f);
#pragma unroll
                for (int u = 0; u < 2; ++u) {
#pragma unroll
                    for (int h = 0; h < kGroup; ++h) {
                        const float4 qv = *reinterpret_cast<const float4*>(&sm.q[h][8 * i + 4 * u]);
                        sc[h] = fmaf(qv.x, f[4 * u + 0], sc[h]);
                        sc[h] = fmaf(qv.y, f[4 * u + 1], sc[h]);
                        sc[h] = fmaf(qv.z, f[4 * u + 2], sc[h]);
                        sc[h] = fmaf(qv.w, f[4 * u + 3], sc[h]);
                    }
                }
            }
            ku = kn;
        }
        const int dist = p - key;
        float b[kGroup] = {0.f, 0.f, 0.f};
        if (valid && dist < kExtent) {
#pragma clang loop unroll(disable)
            for (int i = 0; i < kRel; ++i) {
                const float tv = a.rel_table[i * kExtent + dist];
#pragma unroll
                for (int h = 0; h < kGroup; ++h) b[h] = fmaf(sm.rs[h][i], tv, b[h]);
            }
        }
#pragma unroll
        for (int h = 0; h < kGroup; ++h) sc[h] = valid ? sc[h] * a.scale + b[h] : -INFINITY;
        // the lane's value row into shared memory as fp16 pairs (E4M3 is exact in fp16), streamed one piece at a time
        uint32_t* vrow = sm.v[w][lane];
        uint4 vu = valid ? vp[0] : make_uint4(0, 0, 0, 0);
#pragma clang loop unroll(disable)
        for (int i = 0; i < kLoads; ++i) {
            const uint4 vn = (valid && i + 1 < kLoads) ? vp[i + 1] : make_uint4(0, 0, 0, 0);
            if constexpr (FP8) {
                float f[16];
                unpack16_fp8(vu, f);
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    const __half2 hv = __floats2half2_rn(f[2 * d], f[2 * d + 1]);
                    vrow[8 * i + d] = *reinterpret_cast<const uint32_t*>(&hv);
                }
            } else {
                *reinterpret_cast<uint4*>(vrow + 4 * i) = vu;
            }
            vu = vn;
        }
#else
    // a tile's key and value rows, the lane's key's (zero past the slice); the warp's first tile is loaded with the queries
    const auto load_tile = [&](int t0, uint4 (&kr)[kLoads], uint4 (&vr)[kLoads]) {
        const int key = t0 + lane;
        if (key < s_hi) {
            const size_t cell = (size_t) (key % a.cap) * kvh * kRowBytes;
            const uint4* kp = reinterpret_cast<const uint4*>(kbase + cell);
            const uint4* vp = reinterpret_cast<const uint4*>(vbase + cell);
#pragma unroll
            for (int i = 0; i < kLoads; ++i) kr[i] = kp[i];
#pragma unroll
            for (int i = 0; i < kLoads; ++i) vr[i] = vp[i];
        } else {
#pragma unroll
            for (int i = 0; i < kLoads; ++i) kr[i] = vr[i] = make_uint4(0, 0, 0, 0);
        }
    };
    const int t_first = s_lo + w * kTile;
    uint4 kr[kLoads], vr[kLoads];
    if (t_first < s_hi) load_tile(t_first, kr, vr);
    for (int i = threadIdx.x; i < kGroup * kHeadDim; i += blockDim.x)
        sm.q[i / kHeadDim][i % kHeadDim] = a.q[((size_t) r * nh + g * kGroup) * kHeadDim + i];
    for (int i = threadIdx.x; i < kGroup * kRel; i += blockDim.x)
        sm.rs[i / kRel][i % kRel] = a.r[((size_t) r * nh + g * kGroup) * kRel + i];
    __syncthreads();
    float m[kGroup], l[kGroup], acc[kGroup][4];
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        m[h] = -INFINITY;
        l[h] = 0.f;
#pragma unroll
        for (int u = 0; u < 4; ++u) acc[h][u] = 0.f;
    }
    for (int t0 = t_first; t0 < s_hi; t0 += kUnit) {
        const int key = t0 + lane;
        const bool valid = key < s_hi;
        if (t0 != t_first) load_tile(t0, kr, vr);
        // the lane's key scored for the three heads
        float sc[kGroup] = {0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            if constexpr (FP8) {
                float f[16];
                unpack16_fp8(kr[i], f);
#pragma unroll
                for (int d = 0; d < 16; ++d)
#pragma unroll
                    for (int h = 0; h < kGroup; ++h) sc[h] = fmaf(sm.q[h][16 * i + d], f[d], sc[h]);
            } else {
                float f[8];
                unpack8_f16(kr[i], f);
#pragma unroll
                for (int d = 0; d < 8; ++d)
#pragma unroll
                    for (int h = 0; h < kGroup; ++h) sc[h] = fmaf(sm.q[h][8 * i + d], f[d], sc[h]);
            }
        }
        const int dist = p - key;
        float tv[kRel];
#pragma unroll
        for (int i = 0; i < kRel; ++i) tv[i] = valid && dist < kExtent ? a.rel_table[i * kExtent + dist] : 0.f;
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
            float b = 0.f;
#pragma unroll
            for (int i = 0; i < kRel; ++i) b = fmaf(sm.rs[h][i], tv[i], b);
            sc[h] = valid ? sc[h] * a.scale + b : -INFINITY;
        }
        // the lane's value row into shared memory as fp16 pairs (E4M3 is exact in fp16)
        uint32_t* vrow = sm.v[w][lane];
        if constexpr (FP8) {
#pragma unroll
            for (int i = 0; i < kLoads; ++i) {
                float f[16];
                unpack16_fp8(vr[i], f);
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    const __half2 hv = __floats2half2_rn(f[2 * d], f[2 * d + 1]);
                    vrow[8 * i + d] = *reinterpret_cast<const uint32_t*>(&hv);
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < kLoads; ++i) *reinterpret_cast<uint4*>(vrow + 4 * i) = vr[i];
        }
#endif
        // the online softmax over the tile
        float pr[kGroup];
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
            const float mt = warp_max(sc[h]);
            const float mn = fmaxf(m[h], mt);
            const float corr = m[h] == -INFINITY ? 0.f : expf(m[h] - mn);
            pr[h] = sc[h] == -INFINITY ? 0.f : expf(sc[h] - mn);
            l[h] = l[h] * corr + warp_sum(pr[h]);
#pragma unroll
            for (int u = 0; u < 4; ++u) acc[h][u] *= corr;
            m[h] = mn;
        }
        __syncwarp();
        for (int j = 0; j < kTile; ++j) {
            const uint2 u = *reinterpret_cast<const uint2*>(&sm.v[w][j][lane * 2]);
            const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
            const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                const float pj = __shfl_sync(0xffffffffu, pr[h], j);
                acc[h][0] = fmaf(pj, v01.x, acc[h][0]);
                acc[h][1] = fmaf(pj, v01.y, acc[h][1]);
                acc[h][2] = fmaf(pj, v23.x, acc[h][2]);
                acc[h][3] = fmaf(pj, v23.y, acc[h][3]);
            }
        }
        __syncwarp();
    }
    // the four warps' parts of this slice, merged in warp order
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        if (lane == 0) {
            sm.m[w][h] = m[h];
            sm.l[w][h] = l[h];
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) sm.acc[w][h][lane * 4 + u] = acc[h][u];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < kGroup * kHeadDim; i += blockDim.x) {
        const int h = i / kHeadDim, d = i % kHeadDim;
        float mm = -INFINITY;
        for (int ww = 0; ww < kWarps; ++ww) mm = fmaxf(mm, sm.m[ww][h]);
        float ll = 0.f, aa = 0.f;
        for (int ww = 0; ww < kWarps; ++ww) {
            if (sm.m[ww][h] == -INFINITY) continue;
            const float f = expf(sm.m[ww][h] - mm);
            ll = fmaf(sm.l[ww][h], f, ll);
            aa = fmaf(sm.acc[ww][h][d], f, aa);
        }
        const size_t slot = ((size_t) r * nh + g * kGroup + h) * z + s;
        part_acc[slot * kHeadDim + d] = aa;
        if (d == 0) {
            part_ml[slot * 2] = mm;
            part_ml[slot * 2 + 1] = ll;
        }
    }
}
#endif

// A block per (row, head), a thread a channel: the row's slices merged with the sink, gated, written in fp32 and/or as
// q8_1 (a warp a block of 32 channels).
#if defined(__HIP_PLATFORM_AMD__)
using u32x4_v = uint32_t __attribute__((__vector_size__(16)));

template <class T>
__device__ __forceinline__ const T __attribute__((address_space(1)))* as_gptr(const T* p) {
    return (const T __attribute__((address_space(1)))*) p;
}
template <class T>
__device__ __forceinline__ T __attribute__((address_space(1)))* as_gptr(T* p) {
    return (T __attribute__((address_space(1)))*) p;
}

// Per-(slot, KV-head) BSS zero-initialized self-resetting sync state: [0] = arrival counter, [1] = generation.
__device__ uint32_t g_attn_sync[kDecodeRows * kKvHeads][2] = {};

__device__ __forceinline__ void attn_head_barrier_hip(
    int sync_idx, int sync_cnt, uint32_t& sync_gen, int tid, bool arrive = true) {
    ++sync_gen;
    if (tid == 0) {
        auto* sync_g = as_gptr(&g_attn_sync[sync_idx][0]);
        if (arrive &&
            __hip_atomic_fetch_add(sync_g, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT) ==
                (uint32_t) (sync_cnt - 1)) {
            __hip_atomic_store(sync_g, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(sync_g + 1, sync_gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while ((int32_t) (__hip_atomic_load(sync_g + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) - sync_gen) <
                   0) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
                asm volatile("s_sleep 1" ::: "memory");
#else
                asm volatile("" ::: "memory");
#endif
            }
        }
    }
    lds_barrier();
}

// Compact HIP kernel argument structs (minimizes kernarg SGPR footprint and keeps combine/WMMA lean).
struct DecodeAttnArgsHip {
    const float* q;
    const float* r;
    const float* rel_table;
    const int32_t* pos;
    const void* k_cache;
    const void* v_cache;
    float scale;
    int32_t cap;
    uint32_t cap_mul;
    uint32_t cap_sh;
    int32_t window;
    int32_t kv_heads;
    int32_t long_splits;
};

struct CombineAttnArgsHip {
    const float* sink;
    const int32_t* pos;
    const float* gate;
    void* q8;
    float* out;
    int32_t gate_ld;
    int32_t window;
    int32_t kv_heads;
    int32_t short_span;
    int32_t long_splits;
};

__device__ __forceinline__ void store_combined_channel_hip(const CombineAttnArgsHip& ca, int r, int h, int d, float o) {
    const int nh = ca.kv_heads * kGroup;
    const int lane = d & 31;
    const int c = h * kHeadDim + d;
    if (ca.gate) o *= 1.f / (1.f + expf(-ca.gate[(size_t) r * (size_t) ca.gate_ld + c]));
    if (ca.out) ca.out[(size_t) r * nh * kHeadDim + c] = o;
    if (ca.q8) {
        const float amax = warp_max(fabsf(o));
        const float sum = warp_sum(o);
        const float dq = bk::q8_1_finite(amax / 127.0f);
        Q81& b = reinterpret_cast<Q81*>(ca.q8)[(size_t) r * (nh * kHeadDim / 32) + c / 32];
        const uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(bk::q8_1_quant(o, dq, amax)));
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
        const uint32_t q1 = static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(q0), (1 << 10) | 0x1F));
        const uint32_t q2 = static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(q0), (2 << 10) | 0x1F));
        const uint32_t q3 = static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(q1), (2 << 10) | 0x1F));
#else
        const uint32_t q1 = __shfl_xor(q0, 1);
        const uint32_t q2 = __shfl_xor(q0, 2);
        const uint32_t q3 = __shfl_xor(q1, 2);
#endif
        if ((lane & 3) == 0) {
            *reinterpret_cast<uint32_t*>(&b.qs[lane]) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        if (lane == 0) b.ds = bk::q8_1_ds(dq, sum);
    }
}

// Precomputes Granlund-Montgomery unsigned fast-divmod constants for `d >= 1` (`sh == 0` encodes `d <= 1` -> rem 0).
__host__ __device__ __forceinline__ void prepare_fastdiv_u32(uint32_t d, uint32_t& mul, uint32_t& sh) {
    if (d <= 1u) {
        mul = 0u;
        sh = 0u;
        return;
    }
    uint32_t l = 1u;
    while ((1ULL << l) < (uint64_t) d) ++l;
    const uint64_t m = ((1ULL << 32) * ((1ULL << l) - (uint64_t) d)) / (uint64_t) d + 1ULL;
    mul = (uint32_t) m;
    sh = l;
}

__device__ __forceinline__ uint32_t fastmod_u32(uint32_t n, uint32_t d, uint32_t mul, uint32_t sh) {
    if (sh == 0u) return 0u;
    const uint32_t t = __umulhi(mul, n);
    const uint32_t q = (t + ((n - t) >> 1)) >> (sh - 1u);
    return n - q * d;
}

// Computes validity and byte offset for a row in a 16-key tile without runtime integer division:
// when `cap_u >= 16` (all real linear and ring caches), uses SGPR-tracked `t0_slot` + single conditional subtract.
__device__ __forceinline__ bool kv16_cell_offset_hip(
    int t0, uint32_t t0_slot, uint32_t cap_u, uint32_t cap_mul, uint32_t cap_sh,
    size_t kv_stride_bytes, int lo_min, int hi_max, int k_ld_row, size_t& cell_ld) {
    const int key_ld = t0 + k_ld_row;
    if (key_ld < lo_min || key_ld >= hi_max) {
        cell_ld = 0;
        return false;
    }
    uint32_t slot;
    if (cap_u >= 16u) {
        const uint32_t raw = t0_slot + (uint32_t) k_ld_row;
        slot = (raw >= cap_u) ? (raw - cap_u) : raw;
    } else {
        slot = fastmod_u32((uint32_t) key_ld, cap_u, cap_mul, cap_sh);
    }
    cell_ld = (size_t) slot * kv_stride_bytes;
    return true;
}

template <bool NT>
__device__ __forceinline__ u32x4_v attn_load_u32x4_hip(const void* ptr, int idx) {
    const auto* p = reinterpret_cast<const u32x4_v*>(ptr) + idx;
    if constexpr (NT) {
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__))
        return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
    } else {
        return *p;
    }
}

using u32x2_v = uint32_t __attribute__((__vector_size__(2 * sizeof(uint32_t))));

template <bool NT>
__device__ __forceinline__ u32x2_v attn_load_u64_hip(const void* ptr, int idx) {
    const auto* p = reinterpret_cast<const u32x2_v*>(ptr) + idx;
    if constexpr (NT) {
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__))
        return __builtin_nontemporal_load(p);
#else
        return *p;
#endif
    } else {
        return *p;
    }
}

__device__ __forceinline__ void store_fp8_8_to_lds_hip(
    u32x2_v uval, int k_ld_row, int k_ld_col, _Float16 (&s_dst)[16][kHeadDim + 8]) {
    const uint32_t w0 = uval[0];
    const uint32_t w1 = uval[1];
    const auto a0 = __builtin_amdgcn_cvt_pk_f32_fp8(w0, false);
    const auto b0 = __builtin_amdgcn_cvt_pk_f32_fp8(w0, true);
    const auto a1 = __builtin_amdgcn_cvt_pk_f32_fp8(w1, false);
    const auto b1 = __builtin_amdgcn_cvt_pk_f32_fp8(w1, true);
    const auto h0 = __builtin_amdgcn_cvt_pkrtz(a0[0], a0[1]);
    const auto h1 = __builtin_amdgcn_cvt_pkrtz(b0[0], b0[1]);
    const auto h2 = __builtin_amdgcn_cvt_pkrtz(a1[0], a1[1]);
    const auto h3 = __builtin_amdgcn_cvt_pkrtz(b1[0], b1[1]);
    const u32x4_v out = {
        *reinterpret_cast<const uint32_t*>(&h0),
        *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2),
        *reinterpret_cast<const uint32_t*>(&h3),
    };
    *reinterpret_cast<u32x4_v*>(&s_dst[k_ld_row][k_ld_col * 8]) = out;
}

// Stores 16 E4M3 FP8 elements (16 bytes) converted to FP16 into padded LDS (`+8` avoids gfx1201 bank conflicts).
// Note: Clang 22 limits __builtin_amdgcn_cvt_pk_f16_fp8 to gfx1250-insts, so gfx1201 uses hardware
// v_cvt_pk_f32_fp8 + v_cvt_pkrtz_f16_f32 packed into 2x ds_store_b128 (u32x4_v).
__device__ __forceinline__ void store_fp8_16_to_lds_hip(
    u32x4_v uval, int k_ld_row, int k_ld_col, _Float16 (&s_dst)[16][kHeadDim + 8]) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const uint32_t w0 = uval[p * 2 + 0];
        const uint32_t w1 = uval[p * 2 + 1];
        const auto a0 = __builtin_amdgcn_cvt_pk_f32_fp8(w0, false);
        const auto b0 = __builtin_amdgcn_cvt_pk_f32_fp8(w0, true);
        const auto a1 = __builtin_amdgcn_cvt_pk_f32_fp8(w1, false);
        const auto b1 = __builtin_amdgcn_cvt_pk_f32_fp8(w1, true);
        const auto h0 = __builtin_amdgcn_cvt_pkrtz(a0[0], a0[1]);
        const auto h1 = __builtin_amdgcn_cvt_pkrtz(b0[0], b0[1]);
        const auto h2 = __builtin_amdgcn_cvt_pkrtz(a1[0], a1[1]);
        const auto h3 = __builtin_amdgcn_cvt_pkrtz(b1[0], b1[1]);
        const u32x4_v out = {
            *reinterpret_cast<const uint32_t*>(&h0),
            *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2),
            *reinterpret_cast<const uint32_t*>(&h3),
        };
        *reinterpret_cast<u32x4_v*>(&s_dst[k_ld_row][k_ld_col * 16 + p * 8]) = out;
    }
}

// High-occupancy gfx1201 FP16-WMMA split decode attention kernel:
// - LDS budgets strictly clear gfx1201 64 KiB/CU cliffs:
//     MTILES=1 <= 16,384 B (4 CTAs/CU, +33% occupancy), MTILES=2 <= 21,504 B (3 CTAs/CU, +50% occupancy).
// - VGPR budgets strictly hit <= 96 VGPRs (MTILES=1) and <= 120 VGPRs (MTILES=2) with 0 spills.
// - Zero __threadfence() / global_inv (ginv=0), zero atomics (2-kernel) or self-resetting SCOPE_AGENT combine (FUSE_COMBINE=true).
template <bool B, class T, class F>
struct AttnCondT {
    using type = T;
};
template <class T, class F>
struct AttnCondT<false, T, F> {
    using type = F;
};

template <bool FP8, int MTILES, bool FUSE_COMBINE, bool FP8_WMMA = false, bool FP8_PV = false>
__device__ __forceinline__ void attn_wmma_hip_impl(
    DecodeAttnArgsHip a, CombineAttnArgsHip ca, uint32_t packed_dims,
    float* __restrict__ part_ml, float* __restrict__ part_acc, int sync_idx) {
    static_assert(kRel == 16, "attn_wmma_hip_kernel expects kRel == 16");
    constexpr int kM = MTILES * 16;
    constexpr int kActiveM = (MTILES == 1) ? 16 : 24;   // rows <= 8, kGroup = 3 -> M_cur <= 24
    constexpr int kQktStride = (MTILES == 2) ? 17 : 16;
    constexpr int kRowBytes = FP8 ? kHeadDim : kHeadDim * 2;
    using f16x8_v = _Float16 __attribute__((__vector_size__(8 * sizeof(_Float16))));
    using f32x8_v = float __attribute__((__vector_size__(8 * sizeof(float))));
    using i32x2_v = int __attribute__((__vector_size__(2 * sizeof(int))));

    const int rows = (int) (packed_dims & 0xffu);
    const int z_scr = FUSE_COMBINE
        ? (int) ((packed_dims >> 8) & 0xffu)
        : (int) (((packed_dims >> 8) & 0xffu) | (((packed_dims >> 27) & 1u) << 8));
    const int z_grid = FUSE_COMBINE
        ? (int) ((packed_dims >> 16) & 0xffu)
        : (int) (((packed_dims >> 16) & 0xffu) | (((packed_dims >> 28) & 1u) << 8));
    const bool short_span = ((packed_dims >> 24) & 1u) != 0;
    const bool helper_combine = ((packed_dims >> 25) & 1u) != 0;
    const bool long_opt = !FUSE_COMBINE && (((packed_dims >> 26) & 1u) != 0);
    constexpr bool fp8_wmma = !FUSE_COMBINE && FP8 && FP8_WMMA;
    constexpr bool fp8_pv = fp8_wmma && FP8_PV;
    (void) helper_combine;

    __shared__ union {
        _Float16 q[kM][kHeadDim];
        uint8_t q_fp8[kM][kHeadDim];
        float qkt[4][kActiveM][kQktStride];
        struct {
            float m[64];
            float l[64];
        } comb;
    } q_or_qkt;
    __shared__ alignas(16) union {
        struct {
            _Float16 k[16][kHeadDim + 8];
            _Float16 v[16][kHeadDim + 8];
        } kv;
        struct {
            uint8_t k[16][kHeadDim];
            float q_scale[kActiveM];
            float p_scale[kM];
            uint8_t pad_[sizeof(_Float16) * 16 * (kHeadDim + 8) - 16 * kHeadDim - sizeof(float) * (kActiveM + kM)];
            union {
                _Float16 v[16][kHeadDim + 8];
                uint8_t v_fp8[16][kHeadDim + 16];
            };
        } kv_fp8;
        float single_out[16][kHeadDim];
    } kv_or_out;
    __shared__ float s_rs[kActiveM][kRel];
    __shared__ _Float16 s_p[kM][16];
    __shared__ float s_corr[kM];
    __shared__ float s_m[kActiveM];
    __shared__ float s_l[kActiveM];
    __shared__ float s_rel[kRel][24];
    __shared__ int s_pr[8], s_lor[8], s_hir[8], s_blo[8], s_bhi[8], s_span[8];

    const int g = (int) blockIdx.x, z_idx = (int) blockIdx.y;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m_lane = lane & 15, k_half = lane >> 4;
    const int kvh = a.kv_heads, nh = kvh * kGroup;
    const int d0 = warp * 32;

    // Sample sync_gen at kernel entry before any participating CTA can complete QK^T+PV and advance g_attn_sync[sync_idx][1].
    uint32_t sync_gen = 0u;
    if constexpr (FUSE_COMBINE) {
        sync_gen = __builtin_amdgcn_readfirstlane(__hip_atomic_load(
            as_gptr(&g_attn_sync[sync_idx][1]), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
    }
    (void) sync_gen;

    if (tid < rows) {
        int p, lo, n;
        row_keys(a, tid, p, lo, n);
        const int sp = FUSE_COMBINE
            ? hip_aligned_span_of(n, a.window, short_span)
            : hip_aligned_span_of(n, a.window, short_span, a.long_splits);
        s_pr[tid] = p;
        s_lor[tid] = lo;
        s_hir[tid] = p + 1;
        s_blo[tid] = lo / sp;
        s_bhi[tid] = (p + 1 + sp - 1) / sp;
        s_span[tid] = sp;
    }
    lds_barrier();

    // Promote workgroup-uniform LDS metadata to SGPRs via readfirstlane so t0/s_lo/s_hi/lo_cur/hi_cur/
    // pmin_cur/pmax_cur/M_cur/blk_id/d_base stay in SGPRs instead of consuming ~25 VGPRs across the K-loop.
    const int span0 = __builtin_amdgcn_readfirstlane(s_span[0]);
    int B_lo = 0x7fffffff, B_hi = -1, p_min = 0x7fffffff, p_max = -1, lo_min = 0x7fffffff, hi_max = -1;
    int lo_max = -1, hi_min = 0x7fffffff;
    bool same_span = true;
    for (int r = 0; r < rows; ++r) {
        const int sr = __builtin_amdgcn_readfirstlane(s_span[r]);
        const int blo_r = __builtin_amdgcn_readfirstlane(s_blo[r]);
        const int bhi_r = __builtin_amdgcn_readfirstlane(s_bhi[r]);
        const int pr_r = __builtin_amdgcn_readfirstlane(s_pr[r]);
        const int lor_r = __builtin_amdgcn_readfirstlane(s_lor[r]);
        const int hir_r = __builtin_amdgcn_readfirstlane(s_hir[r]);
        if (sr != span0) same_span = false;
        if (blo_r < B_lo) B_lo = blo_r;
        if (bhi_r > B_hi) B_hi = bhi_r;
        if (pr_r < p_min) p_min = pr_r;
        if (pr_r > p_max) p_max = pr_r;
        if (lor_r < lo_min) lo_min = lor_r;
        if (hir_r > hi_max) hi_max = hir_r;
        if constexpr (!FUSE_COMBINE) {
            if (lor_r > lo_max) lo_max = lor_r;
            if (hir_r < hi_min) hi_min = hir_r;
        }
    }
    const bool fast_ok = same_span && ((B_hi - B_lo) <= z_grid) && ((p_max - p_min) <= 7);
    const int z_act_fast = B_hi - B_lo;
    const int z_comb_fast = (FUSE_COMBINE && helper_combine && z_act_fast > 1)
        ? min(z_grid, max(z_act_fast, rows * kGroup))
        : z_act_fast;

    // Early exit for idle CTAs on the fast path before loading Q/R or touching scratch/sync.
    if (fast_ok && z_idx >= z_comb_fast) return;

    const int n_passes = fast_ok ? 1 : rows;
    const float scale_log2 = __fmul_rn(a.scale, kLog2e);
    const uint8_t* kbase = static_cast<const uint8_t*>(a.k_cache) + (size_t) g * kRowBytes;
    const uint8_t* vbase = static_cast<const uint8_t*>(a.v_cache) + (size_t) g * kRowBytes;

#pragma clang loop unroll(disable)
    for (int pass = 0; pass < n_passes; ++pass) {
        const int r_base = fast_ok ? 0 : pass;
        const int r_cnt = fast_ok ? rows : 1;
        const int M_cur = r_cnt * kGroup;
        const int sp_cur = fast_ok ? span0 : __builtin_amdgcn_readfirstlane(s_span[pass]);
        const int blo_cur = fast_ok ? B_lo : __builtin_amdgcn_readfirstlane(s_blo[pass]);
        const int bhi_cur = fast_ok ? B_hi : __builtin_amdgcn_readfirstlane(s_bhi[pass]);
        const int z_act_cur = bhi_cur - blo_cur;
        if constexpr (!FUSE_COMBINE) {
            if (z_idx >= z_act_cur) continue;
        }
        const bool single_split = FUSE_COMBINE && (fast_ok ? (z_act_cur == 1) : (z_grid == 1));

        if (z_idx < z_act_cur) {
            const int blk_id = blo_cur + z_idx;
            const int s_lo = blk_id * sp_cur, s_hi = s_lo + sp_cur;

            // Vectorized Q load: 4 warps stride across m=0..kM-1, 32 lanes load float4 -> uint2 (4x _Float16) or E4M3 FP8 to LDS.
            for (int m = warp; m < kM; m += 4) {
                if (m < M_cur) {
                    const int r = r_base + m / kGroup, h = m % kGroup;
                    const float4 qf = *reinterpret_cast<const float4*>(
                        a.q + ((size_t) r * nh + g * kGroup + h) * kHeadDim + lane * 4);
                    if constexpr (fp8_wmma) {
                        float amax = fmaxf(fmaxf(fabsf(qf.x), fabsf(qf.y)), fmaxf(fabsf(qf.z), fabsf(qf.w)));
                        amax = warp_max(amax);
                        const float qs = amax * (1.0f / 448.0f);
                        const float inv_q = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
                        uint32_t pk = 0u;
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
                        pk = __builtin_amdgcn_cvt_pk_fp8_f32(
                            fminf(fmaxf(qf.x * inv_q, -448.f), 448.f),
                            fminf(fmaxf(qf.y * inv_q, -448.f), 448.f), 0u, false);
                        pk = __builtin_amdgcn_cvt_pk_fp8_f32(
                            fminf(fmaxf(qf.z * inv_q, -448.f), 448.f),
                            fminf(fmaxf(qf.w * inv_q, -448.f), 448.f), pk, true);
#else
                        (void) inv_q;
#endif
                        *reinterpret_cast<uint32_t*>(&q_or_qkt.q_fp8[m][lane * 4]) = pk;
                        if (lane == 0 && m < kActiveM) kv_or_out.kv_fp8.q_scale[m] = __fmul_rn(qs, scale_log2);
                    } else {
                        const __half2 qh0 = __float22half2_rn(make_float2(qf.x, qf.y));
                        const __half2 qh1 = __float22half2_rn(make_float2(qf.z, qf.w));
                        *reinterpret_cast<__half2*>(&q_or_qkt.q[m][lane * 4 + 0]) = qh0;
                        *reinterpret_cast<__half2*>(&q_or_qkt.q[m][lane * 4 + 2]) = qh1;
                    }
                } else {
                    if constexpr (fp8_wmma) {
                        *reinterpret_cast<uint32_t*>(&q_or_qkt.q_fp8[m][lane * 4]) = 0u;
                    } else {
                        *reinterpret_cast<uint2*>(&q_or_qkt.q[m][lane * 4]) = make_uint2(0u, 0u);
                    }
                }
            }
            // Coalesced s_rs load (16 lanes per row, 8 rows per pass).
            for (int m_base = 0; m_base < M_cur; m_base += 8) {
                const int m = m_base + (tid >> 4);
                if (m < M_cur) {
                    const int r = r_base + m / kGroup, h = m % kGroup;
                    s_rs[m][tid & 15] = __fmul_rn(a.r[((size_t) r * nh + g * kGroup + h) * kRel + (tid & 15)], kLog2e);
                }
            }
            if (tid < kActiveM) {
                s_m[tid] = -INFINITY;
                s_l[tid] = 0.f;
            }
            if (tid < kM) {
                s_corr[tid] = 0.f;
            }
            for (int i = tid; i < kM * 8; i += 128) {
                *reinterpret_cast<uint32_t*>(&s_p[i >> 3][(i & 7) * 2]) = 0u;
            }
            lds_barrier();

            using q_reg_t = typename AttnCondT<fp8_wmma, i32x2_v, f16x8_v>::type;
            q_reg_t q_reg[MTILES][2];
#pragma unroll
            for (int mt = 0; mt < MTILES; ++mt) {
                const int mr = mt * 16 + m_lane;
                if constexpr (fp8_wmma) {
                    q_reg[mt][0] = *reinterpret_cast<const i32x2_v*>(&q_or_qkt.q_fp8[mr][d0 + k_half * 8]);
                    q_reg[mt][1] = *reinterpret_cast<const i32x2_v*>(&q_or_qkt.q_fp8[mr][d0 + 16 + k_half * 8]);
                } else {
                    q_reg[mt][0] = *reinterpret_cast<const f16x8_v*>(&q_or_qkt.q[mr][d0 + k_half * 8]);
                    q_reg[mt][1] = *reinterpret_cast<const f16x8_v*>(&q_or_qkt.q[mr][d0 + 16 + k_half * 8]);
                }
            }

            f32x8_v o_acc[MTILES][2];
#pragma unroll
            for (int mt = 0; mt < MTILES; ++mt) {
                o_acc[mt][0] = f32x8_v{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                o_acc[mt][1] = f32x8_v{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            }

            const int lo_cur = fast_ok ? lo_min : __builtin_amdgcn_readfirstlane(s_lor[pass]);
            const int lo_max_cur = (!FUSE_COMBINE && fast_ok) ? lo_max : lo_cur;
            const int hi_cur = fast_ok ? hi_max : __builtin_amdgcn_readfirstlane(s_hir[pass]);
            const int hi_min_cur = (!FUSE_COMBINE && fast_ok) ? hi_min : hi_cur;
            const int pmin_cur = fast_ok ? p_min : __builtin_amdgcn_readfirstlane(s_pr[pass]);
            const int pmax_cur = fast_ok ? p_max : __builtin_amdgcn_readfirstlane(s_pr[pass]);
            const int m_loop_end = (M_cur + 7) & ~7;

            const int t0_start = (lo_cur > s_lo) ? (s_lo + ((lo_cur - s_lo) & ~15)) : s_lo;
            const int t0_end = min(s_hi, hi_cur);
            if (t0_start < t0_end) {
                const uint32_t cap_u = (uint32_t) a.cap;
                const size_t kv_stride_bytes = (size_t) kvh * kRowBytes;
                const int k_ld_row = tid >> 3;
                const int k_ld_col = tid & 7;

                if constexpr (FUSE_COMBINE) {
                    uint32_t t0_slot = (t0_start < a.cap)
                        ? (uint32_t) t0_start
                        : fastmod_u32((uint32_t) t0_start, cap_u, a.cap_mul, a.cap_sh);

                    size_t cell_cur = 0;
                    bool kv_valid_cur = kv16_cell_offset_hip(
                        t0_start, t0_slot, cap_u, a.cap_mul, a.cap_sh, kv_stride_bytes,
                        lo_cur, hi_cur, k_ld_row, cell_cur);

                    u32x4_v ku = u32x4_v{0u, 0u, 0u, 0u};
                    u32x4_v k0 = u32x4_v{0u, 0u, 0u, 0u}, k1 = u32x4_v{0u, 0u, 0u, 0u};
                    if constexpr (FP8) {
                        if (kv_valid_cur) ku = reinterpret_cast<const u32x4_v*>(kbase + cell_cur)[k_ld_col];
                    } else {
                        if (kv_valid_cur) {
                            const auto* kp = reinterpret_cast<const u32x4_v*>(kbase + cell_cur);
                            k0 = kp[k_ld_col];
                            k1 = kp[k_ld_col + 8];
                        }
                    }

                    for (int t0 = t0_start; t0 < t0_end; t0 += 16) {
                        if constexpr (FP8) {
                            store_fp8_16_to_lds_hip(ku, k_ld_row, k_ld_col, kv_or_out.kv.k);
                        } else {
                            *reinterpret_cast<u32x4_v*>(&kv_or_out.kv.k[k_ld_row][k_ld_col * 8]) = k0;
                            *reinterpret_cast<u32x4_v*>(&kv_or_out.kv.k[k_ld_row][(k_ld_col + 8) * 8]) = k1;
                        }

                        u32x4_v vu = u32x4_v{0u, 0u, 0u, 0u};
                        u32x4_v v0 = u32x4_v{0u, 0u, 0u, 0u}, v1 = u32x4_v{0u, 0u, 0u, 0u};
                        if constexpr (FP8) {
                            if (kv_valid_cur) vu = reinterpret_cast<const u32x4_v*>(vbase + cell_cur)[k_ld_col];
                        } else {
                            if (kv_valid_cur) {
                                const auto* vp = reinterpret_cast<const u32x4_v*>(vbase + cell_cur);
                                v0 = vp[k_ld_col];
                                v1 = vp[k_ld_col + 8];
                            }
                        }

                        const bool need_rel = (pmin_cur - (t0 + 15) < kExtent) && (pmax_cur >= t0);
                        const int d_base = pmin_cur - (t0 + 15);
                        if (need_rel) {
                            if (lane < 24) {
                                const int dist = d_base + lane;
                                const bool ok_d = (dist >= 0 && dist < kExtent);
#pragma unroll
                                for (int ri = warp; ri < kRel; ri += 4) {
                                    s_rel[ri][lane] = ok_d ? a.rel_table[(size_t) ri * kExtent + dist] : 0.f;
                                }
                            }
                        }
                        lds_barrier();

                        const f16x8_v kb0 = *reinterpret_cast<const f16x8_v*>(&kv_or_out.kv.k[m_lane][d0 + k_half * 8]);
                        const f16x8_v k_b1 = *reinterpret_cast<const f16x8_v*>(&kv_or_out.kv.k[m_lane][d0 + 16 + k_half * 8]);
#pragma unroll
                        for (int mt = 0; mt < MTILES; ++mt) {
                            f32x8_v c = f32x8_v{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                            c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[mt][0], kb0, c);
                            c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[mt][1], k_b1, c);
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const int qkt_m = mt * 16 + k_half * 8 + i;
                                if (qkt_m < kActiveM) {
                                    const int sm_m = (MTILES == 1) ? (qkt_m ^ ((qkt_m >> 3) & 1)) : qkt_m;
                                    q_or_qkt.qkt[warp][sm_m][m_lane] = c[i];
                                }
                            }
                            if constexpr (MTILES > 1) {
                                if (mt + 1 < MTILES) __builtin_amdgcn_sched_barrier(0);
                            }
                        }
                        lds_barrier();

                        const int j = tid & 15, grp = tid >> 4;
#pragma clang loop unroll(disable)
                        for (int m_base = 0; m_base < m_loop_end; m_base += 8) {
                            const int m = m_base + grp;
                            const int sm_m = (MTILES == 1) ? (m ^ ((m >> 3) & 1)) : m;
                            float sc = -INFINITY;
                            if (m < M_cur) {
                                const int r = r_base + m / kGroup;
                                const int key = t0 + j;
                                if (key >= s_lor[r] && key < s_hir[r]) {
                                    sc = (q_or_qkt.qkt[0][sm_m][j] + q_or_qkt.qkt[1][sm_m][j] +
                                          q_or_qkt.qkt[2][sm_m][j] + q_or_qkt.qkt[3][sm_m][j]) * scale_log2;
                                    if (need_rel) {
                                        const int dist = s_pr[r] - key;
                                        if (dist >= 0 && dist < kExtent) {
                                            const int dj = dist - d_base;
                                            float b = 0.f;
#pragma unroll 4
                                            for (int ri = 0; ri < kRel; ++ri) b = fmaf(s_rs[m][ri], s_rel[ri][dj], b);
                                            sc += b;
                                        }
                                    }
                                }
                            }
                            float mt_v = sc;
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
                            mt_v = fmaxf(mt_v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, mt_v), (8 << 10) | 0x1F)));
                            mt_v = fmaxf(mt_v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, mt_v), (4 << 10) | 0x1F)));
                            mt_v = fmaxf(mt_v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, mt_v), (2 << 10) | 0x1F)));
                            mt_v = fmaxf(mt_v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, mt_v), (1 << 10) | 0x1F)));
#else
#pragma unroll
                            for (int o = 8; o > 0; o >>= 1) mt_v = fmaxf(mt_v, __shfl_xor(mt_v, o, 16));
#endif
                            const float m_old = s_m[m];
                            const float mn = fmaxf(m_old, mt_v);
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
                            const float corr = fast_exp2f((m_old == -INFINITY || mn == -INFINITY) ? -1000.f : (m_old - mn));
                            const float wp = fast_exp2f((sc == -INFINITY) ? -1000.f : (sc - mn));
#else
                            const float corr = (m_old == -INFINITY || mn == -INFINITY) ? 0.f : fast_exp2f(m_old - mn);
                            const float wp = (sc == -INFINITY) ? 0.f : fast_exp2f(sc - mn);
#endif
                            float ls = wp;
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
                            ls += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, ls), (8 << 10) | 0x1F));
                            ls += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, ls), (4 << 10) | 0x1F));
                            ls += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, ls), (2 << 10) | 0x1F));
                            ls += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, ls), (1 << 10) | 0x1F));
#else
#pragma unroll
                            for (int o = 8; o > 0; o >>= 1) ls += __shfl_xor(ls, o, 16);
#endif
                            s_p[m][j] = static_cast<_Float16>(wp);
                            if (j == 0) {
                                s_corr[m] = corr;
                                s_m[m] = mn;
                                s_l[m] = fmaf(s_l[m], corr, ls);
                            }
                        }

                        if constexpr (FP8) {
                            store_fp8_16_to_lds_hip(vu, k_ld_row, k_ld_col, kv_or_out.kv.v);
                        } else {
                            *reinterpret_cast<u32x4_v*>(&kv_or_out.kv.v[k_ld_row][k_ld_col * 8]) = v0;
                            *reinterpret_cast<u32x4_v*>(&kv_or_out.kv.v[k_ld_row][(k_ld_col + 8) * 8]) = v1;
                        }
                        lds_barrier();

                        const int t0_next = t0 + 16;
                        if (t0_next < t0_end) {
                            t0_slot += 16u;
                            if (cap_u >= 16u && t0_slot >= cap_u) t0_slot -= cap_u;
                            kv_valid_cur = kv16_cell_offset_hip(
                                t0_next, t0_slot, cap_u, a.cap_mul, a.cap_sh, kv_stride_bytes,
                                lo_cur, hi_cur, k_ld_row, cell_cur);
                            if constexpr (FP8) {
                                ku = kv_valid_cur ? reinterpret_cast<const u32x4_v*>(kbase + cell_cur)[k_ld_col]
                                                  : u32x4_v{0u, 0u, 0u, 0u};
                            } else {
                                if (kv_valid_cur) {
                                    const auto* kp = reinterpret_cast<const u32x4_v*>(kbase + cell_cur);
                                    k0 = kp[k_ld_col];
                                    k1 = kp[k_ld_col + 8];
                                } else {
                                    k0 = u32x4_v{0u, 0u, 0u, 0u};
                                    k1 = u32x4_v{0u, 0u, 0u, 0u};
                                }
                            }
                        }
                        __builtin_amdgcn_sched_barrier(0);

                        f16x8_v vb0, vb1;
#pragma unroll
                        for (int kk = 0; kk < 8; ++kk) {
                            vb0[kk] = kv_or_out.kv.v[k_half * 8 + kk][d0 + m_lane];
                            vb1[kk] = kv_or_out.kv.v[k_half * 8 + kk][d0 + 16 + m_lane];
                        }
#pragma unroll
                        for (int mt = 0; mt < MTILES; ++mt) {
                            const f16x8_v pa_m = *reinterpret_cast<const f16x8_v*>(&s_p[mt * 16 + m_lane][k_half * 8]);
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const float cf = s_corr[mt * 16 + k_half * 8 + i];
                                o_acc[mt][0][i] *= cf;
                                o_acc[mt][1][i] *= cf;
                            }
                            o_acc[mt][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pa_m, vb0, o_acc[mt][0]);
                            o_acc[mt][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pa_m, vb1, o_acc[mt][1]);
                            if constexpr (MTILES > 1) {
                                if (mt + 1 < MTILES) __builtin_amdgcn_sched_barrier(0);
                            }
                        }
                    }
                    lds_barrier();
                } else {
                    const bool linear_kv = long_opt && (a.window == 0) && (hi_cur <= a.cap);
                    const bool nt_kv = linear_kv && (((packed_dims >> 31) & 1u) != 0);
                    const bool need_rel_split = long_opt
                        ? ((pmin_cur - (t0_end - 1) < kExtent) && (pmax_cur >= t0_start))
                        : true;
                    const int j = tid & 15, grp = tid >> 4;
                    const uint32_t row_off = (uint32_t) k_ld_row * (uint32_t) kv_stride_bytes;
                    auto ld_kv_lin = [&](const void* ptr, int col) __attribute__((always_inline)) {
                        return nt_kv ? attn_load_u32x4_hip<true>(ptr, col) : attn_load_u32x4_hip<false>(ptr, col);
                    };

                    const auto qk_softmax_step = [&](int t0) {
                        const bool need_rel = need_rel_split && (pmin_cur - (t0 + 15) < kExtent) && (pmax_cur >= t0);
                        const int d_base = pmin_cur - (t0 + 15);
                        if (need_rel) {
                            if (lane < 24) {
                                const int dist = d_base + lane;
                                const bool ok_d = (dist >= 0 && dist < kExtent);
#pragma unroll
                                for (int ri = warp; ri < kRel; ri += 4) {
                                    s_rel[ri][lane] = ok_d ? a.rel_table[(size_t) ri * kExtent + dist] : 0.f;
                                }
                            }
                        }
                        lds_barrier();

                        if constexpr (fp8_wmma) {
                            const int c0 = (warp * 2 + 0) ^ (m_lane & 7);
                            const int c1 = (warp * 2 + 1) ^ (m_lane & 7);
                            const i32x2_v kb0 = *reinterpret_cast<const i32x2_v*>(
                                &kv_or_out.kv_fp8.k[m_lane][c0 * 16 + k_half * 8]);
                            const i32x2_v kb1 = *reinterpret_cast<const i32x2_v*>(
                                &kv_or_out.kv_fp8.k[m_lane][c1 * 16 + k_half * 8]);
#pragma unroll
                            for (int mt = 0; mt < MTILES; ++mt) {
                                f32x8_v c = f32x8_v{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
                                c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(q_reg[mt][0], kb0, c);
                                c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(q_reg[mt][1], kb1, c);
#else
                                (void) q_reg;
                                (void) kb0;
                                (void) kb1;
#endif
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    const int qkt_m = mt * 16 + k_half * 8 + i;
                                    if (qkt_m < kActiveM) {
                                        const int sm_m = (MTILES == 1) ? (qkt_m ^ ((qkt_m >> 3) & 1)) : qkt_m;
                                        q_or_qkt.qkt[warp][sm_m][m_lane] = c[i];
                                    }
                                }
                                if constexpr (MTILES > 1) {
                                    if (mt + 1 < MTILES) __builtin_amdgcn_sched_barrier(0);
                                }
                            }
                        } else {
                            const f16x8_v kb0 = *reinterpret_cast<const f16x8_v*>(&kv_or_out.kv.k[m_lane][d0 + k_half * 8]);
                            const f16x8_v k_b1 = *reinterpret_cast<const f16x8_v*>(&kv_or_out.kv.k[m_lane][d0 + 16 + k_half * 8]);
#pragma unroll
                            for (int mt = 0; mt < MTILES; ++mt) {
                                f32x8_v c = f32x8_v{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                                c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[mt][0], kb0, c);
                                c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[mt][1], k_b1, c);
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    const int qkt_m = mt * 16 + k_half * 8 + i;
                                    if (qkt_m < kActiveM) {
                                        const int sm_m = (MTILES == 1) ? (qkt_m ^ ((qkt_m >> 3) & 1)) : qkt_m;
                                        q_or_qkt.qkt[warp][sm_m][m_lane] = c[i];
                                    }
                                }
                                if constexpr (MTILES > 1) {
                                    if (mt + 1 < MTILES) __builtin_amdgcn_sched_barrier(0);
                                }
                            }
                        }
                        lds_barrier();

                        const bool all_in_range = long_opt && (t0 >= lo_max_cur) && (t0 + 15 < hi_min_cur);
#pragma clang loop unroll(disable)
                        for (int m_base = 0; m_base < m_loop_end; m_base += 8) {
                            const int m = m_base + grp;
                            const int sm_m = (MTILES == 1) ? (m ^ ((m >> 3) & 1)) : m;
                            float sc = -INFINITY;
                            if (m < M_cur) {
                                const int r = r_base + m / kGroup;
                                const int key = t0 + j;
                                if (all_in_range || (key >= s_lor[r] && key < s_hir[r])) {
                                    const float row_scale = fp8_wmma ? kv_or_out.kv_fp8.q_scale[m] : scale_log2;
                                    sc = (q_or_qkt.qkt[0][sm_m][j] + q_or_qkt.qkt[1][sm_m][j] +
                                          q_or_qkt.qkt[2][sm_m][j] + q_or_qkt.qkt[3][sm_m][j]) * row_scale;
                                    if (need_rel) {
                                        const int dist = s_pr[r] - key;
                                        if (dist >= 0 && dist < kExtent) {
                                            const int dj = dist - d_base;
                                            float b = 0.f;
#pragma unroll 4
                                            for (int ri = 0; ri < kRel; ++ri) b = fmaf(s_rs[m][ri], s_rel[ri][dj], b);
                                            sc += b;
                                        }
                                    }
                                }
                            }
                            float mt_v = sc;
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
                            mt_v = fmaxf(mt_v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, mt_v), (8 << 10) | 0x1F)));
                            mt_v = fmaxf(mt_v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, mt_v), (4 << 10) | 0x1F)));
                            mt_v = fmaxf(mt_v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, mt_v), (2 << 10) | 0x1F)));
                            mt_v = fmaxf(mt_v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, mt_v), (1 << 10) | 0x1F)));
#else
#pragma unroll
                            for (int o = 8; o > 0; o >>= 1) mt_v = fmaxf(mt_v, __shfl_xor(mt_v, o, 16));
#endif
                            const float m_old = s_m[m];
                            const float mn = fmaxf(m_old, mt_v);
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
                            const float corr = fast_exp2f((m_old == -INFINITY || mn == -INFINITY) ? -1000.f : (m_old - mn));
                            const float wp = fast_exp2f((sc == -INFINITY) ? -1000.f : (sc - mn));
#else
                            const float corr = (m_old == -INFINITY || mn == -INFINITY) ? 0.f : fast_exp2f(m_old - mn);
                            const float wp = (sc == -INFINITY) ? 0.f : fast_exp2f(sc - mn);
#endif
                            float ls = wp;
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
                            ls += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, ls), (8 << 10) | 0x1F));
                            ls += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, ls), (4 << 10) | 0x1F));
                            ls += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, ls), (2 << 10) | 0x1F));
                            ls += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, ls), (1 << 10) | 0x1F));
#else
#pragma unroll
                            for (int o = 8; o > 0; o >>= 1) ls += __shfl_xor(ls, o, 16);
#endif
                            if constexpr (fp8_pv) {
                                const float p_tile_max = (mt_v == -INFINITY || mn == -INFINITY) ? 0.f : fast_exp2f(mt_v - mn);
                                const float p_sc = p_tile_max * (1.0f / 448.0f);
                                const float inv_p = (p_tile_max > 0.f) ? (448.0f / p_tile_max) : 0.f;
                                uint32_t pk = 0u;
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
                                pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(wp * inv_p, 448.f), 0.f, 0u, false);
#else
                                (void) inv_p;
#endif
                                reinterpret_cast<uint8_t*>(&s_p[m][0])[j] = static_cast<uint8_t>(pk & 0xffu);
                                if (j == 0) {
                                    kv_or_out.kv_fp8.p_scale[m] = p_sc;
                                    s_corr[m] = corr;
                                    s_m[m] = mn;
                                    s_l[m] = fmaf(s_l[m], corr, ls);
                                }
                            } else {
                                s_p[m][j] = static_cast<_Float16>(wp);
                                if (j == 0) {
                                    s_corr[m] = corr;
                                    s_m[m] = mn;
                                    s_l[m] = fmaf(s_l[m], corr, ls);
                                }
                            }
                        }
                    };

                    const auto pv_wmma_step = [&]() {
                        if constexpr (fp8_pv) {
                            uint32_t b0_lo = 0u, b0_hi = 0u, b1_lo = 0u, b1_hi = 0u;
#pragma unroll
                            for (int kk = 0; kk < 4; ++kk) {
                                b0_lo |= (uint32_t) kv_or_out.kv_fp8.v_fp8[k_half * 8 + kk][d0 + m_lane] << (kk * 8);
                                b0_hi |= (uint32_t) kv_or_out.kv_fp8.v_fp8[k_half * 8 + 4 + kk][d0 + m_lane] << (kk * 8);
                                b1_lo |= (uint32_t) kv_or_out.kv_fp8.v_fp8[k_half * 8 + kk][d0 + 16 + m_lane] << (kk * 8);
                                b1_hi |= (uint32_t) kv_or_out.kv_fp8.v_fp8[k_half * 8 + 4 + kk][d0 + 16 + m_lane] << (kk * 8);
                            }
                            const i32x2_v vb0_fp8 = {static_cast<int>(b0_lo), static_cast<int>(b0_hi)};
                            const i32x2_v vb1_fp8 = {static_cast<int>(b1_lo), static_cast<int>(b1_hi)};
#pragma unroll
                            for (int mt = 0; mt < MTILES; ++mt) {
                                const i32x2_v pa_fp8 = *reinterpret_cast<const i32x2_v*>(
                                    &reinterpret_cast<const uint8_t*>(&s_p[mt * 16 + m_lane][0])[k_half * 8]);
                                f32x8_v t0 = f32x8_v{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                                f32x8_v t1 = f32x8_v{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
                                t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(pa_fp8, vb0_fp8, t0);
                                t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(pa_fp8, vb1_fp8, t1);
#else
                                (void) pa_fp8;
                                (void) vb0_fp8;
                                (void) vb1_fp8;
#endif
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    const float cf = s_corr[mt * 16 + k_half * 8 + i];
                                    const float ps = kv_or_out.kv_fp8.p_scale[mt * 16 + k_half * 8 + i];
                                    o_acc[mt][0][i] = fmaf(t0[i], ps, o_acc[mt][0][i] * cf);
                                    o_acc[mt][1][i] = fmaf(t1[i], ps, o_acc[mt][1][i] * cf);
                                }
                                if constexpr (MTILES > 1) {
                                    if (mt + 1 < MTILES) __builtin_amdgcn_sched_barrier(0);
                                }
                            }
                        } else {
                            f16x8_v vb0, vb1;
#pragma unroll
                            for (int kk = 0; kk < 8; ++kk) {
                                vb0[kk] = kv_or_out.kv.v[k_half * 8 + kk][d0 + m_lane];
                                vb1[kk] = kv_or_out.kv.v[k_half * 8 + kk][d0 + 16 + m_lane];
                            }
#pragma unroll
                            for (int mt = 0; mt < MTILES; ++mt) {
                                const f16x8_v pa_m = *reinterpret_cast<const f16x8_v*>(&s_p[mt * 16 + m_lane][k_half * 8]);
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    const float cf = s_corr[mt * 16 + k_half * 8 + i];
                                    o_acc[mt][0][i] *= cf;
                                    o_acc[mt][1][i] *= cf;
                                }
                                o_acc[mt][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pa_m, vb0, o_acc[mt][0]);
                                o_acc[mt][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pa_m, vb1, o_acc[mt][1]);
                                if constexpr (MTILES > 1) {
                                    if (mt + 1 < MTILES) __builtin_amdgcn_sched_barrier(0);
                                }
                            }
                        }
                    };

                    if constexpr (FP8) {
                        auto store_k_lds = [&](u32x4_v ku) __attribute__((always_inline)) {
                            if constexpr (fp8_wmma) {
                                *reinterpret_cast<u32x4_v*>(
                                    &kv_or_out.kv_fp8.k[k_ld_row][(k_ld_col ^ (k_ld_row & 7)) * 16]) = ku;
                            } else {
                                store_fp8_16_to_lds_hip(ku, k_ld_row, k_ld_col, kv_or_out.kv.k);
                            }
                        };
                        auto store_v_lds = [&](u32x4_v vu) __attribute__((always_inline)) {
                            if constexpr (fp8_pv) {
                                *reinterpret_cast<u32x4_v*>(
                                    &kv_or_out.kv_fp8.v_fp8[k_ld_row][k_ld_col * 16]) = vu;
                            } else {
                                store_fp8_16_to_lds_hip(vu, k_ld_row, k_ld_col, kv_or_out.kv.v);
                            }
                        };
                        if (long_opt) {
                            const u32x4_v zero4 = u32x4_v{0u, 0u, 0u, 0u};
                            const int t0_1_init = t0_start + 16;
                            const bool has_1_init = (t0_1_init < t0_end);
                            size_t t0_off = linear_kv ? (size_t) t0_start * kv_stride_bytes : 0;
                            size_t cell_0 = 0, cell_1 = 0;
                            bool valid_0 = false, valid_1 = false;
                            uint32_t slot_0 = 0, slot_1 = 0;
                            if (linear_kv) {
                                valid_0 = (t0_start + 15 < hi_cur) ? true : ((t0_start + k_ld_row) < hi_cur);
                                if (has_1_init) {
                                    valid_1 = (t0_1_init + 15 < hi_cur) ? true : ((t0_1_init + k_ld_row) < hi_cur);
                                }
                            } else {
                                slot_0 = (t0_start < a.cap)
                                    ? (uint32_t) t0_start
                                    : fastmod_u32((uint32_t) t0_start, cap_u, a.cap_mul, a.cap_sh);
                                valid_0 = kv16_cell_offset_hip(
                                    t0_start, slot_0, cap_u, a.cap_mul, a.cap_sh, kv_stride_bytes,
                                    lo_cur, hi_cur, k_ld_row, cell_0);
                                if (has_1_init) {
                                    slot_1 = slot_0 + 16u;
                                    if (cap_u >= 16u && slot_1 >= cap_u) slot_1 -= cap_u;
                                    valid_1 = kv16_cell_offset_hip(
                                        t0_1_init, slot_1, cap_u, a.cap_mul, a.cap_sh, kv_stride_bytes,
                                        lo_cur, hi_cur, k_ld_row, cell_1);
                                }
                            }
                            u32x4_v ku0 = valid_0
                                ? (linear_kv ? ld_kv_lin(kbase + t0_off + row_off, k_ld_col)
                                             : reinterpret_cast<const u32x4_v*>(kbase + cell_0)[k_ld_col])
                                : zero4;
                            u32x4_v ku1 = valid_1
                                ? (linear_kv ? ld_kv_lin(kbase + t0_off + row_off + 16 * kv_stride_bytes, k_ld_col)
                                             : reinterpret_cast<const u32x4_v*>(kbase + cell_1)[k_ld_col])
                                : zero4;

                            for (int t0 = t0_start; t0 < t0_end; t0 += 32) {
                                const int t0_hi = t0 + 16;
                                const bool has_hi = (t0_hi < t0_end);

                                store_k_lds(ku0);
                                const u32x4_v vu0 = valid_0
                                    ? (linear_kv ? ld_kv_lin(vbase + t0_off + row_off, k_ld_col)
                                                 : reinterpret_cast<const u32x4_v*>(vbase + cell_0)[k_ld_col])
                                    : zero4;
                                qk_softmax_step(t0);
                                store_v_lds(vu0);
                                lds_barrier();
                                __builtin_amdgcn_sched_barrier(0);
                                pv_wmma_step();
                                if (!has_hi) break;

                                store_k_lds(ku1);
                                const u32x4_v vu1 = valid_1
                                    ? (linear_kv ? ld_kv_lin(vbase + t0_off + row_off + 16 * kv_stride_bytes, k_ld_col)
                                                 : reinterpret_cast<const u32x4_v*>(vbase + cell_1)[k_ld_col])
                                    : zero4;
                                const int t0_n0 = t0 + 32;
                                if (t0_n0 < t0_end) {
                                    const int t0_n1 = t0 + 48;
                                    const bool has_n1 = (t0_n1 < t0_end);
                                    if (linear_kv) {
                                        t0_off += 32 * kv_stride_bytes;
                                        valid_0 = (t0_n0 + 15 < hi_cur) ? true : ((t0_n0 + k_ld_row) < hi_cur);
                                        ku0 = valid_0 ? ld_kv_lin(kbase + t0_off + row_off, k_ld_col) : zero4;
                                        if (has_n1) {
                                            valid_1 = (t0_n1 + 15 < hi_cur) ? true : ((t0_n1 + k_ld_row) < hi_cur);
                                            ku1 = valid_1 ? ld_kv_lin(kbase + t0_off + row_off + 16 * kv_stride_bytes, k_ld_col) : zero4;
                                        } else {
                                            valid_1 = false;
                                            ku1 = zero4;
                                        }
                                    } else {
                                        slot_0 = slot_1 + 16u;
                                        if (cap_u >= 16u && slot_0 >= cap_u) slot_0 -= cap_u;
                                        valid_0 = kv16_cell_offset_hip(
                                            t0_n0, slot_0, cap_u, a.cap_mul, a.cap_sh, kv_stride_bytes,
                                            lo_cur, hi_cur, k_ld_row, cell_0);
                                        ku0 = valid_0 ? reinterpret_cast<const u32x4_v*>(kbase + cell_0)[k_ld_col] : zero4;
                                        if (has_n1) {
                                            slot_1 = slot_0 + 16u;
                                            if (cap_u >= 16u && slot_1 >= cap_u) slot_1 -= cap_u;
                                            valid_1 = kv16_cell_offset_hip(
                                                t0_n1, slot_1, cap_u, a.cap_mul, a.cap_sh, kv_stride_bytes,
                                                lo_cur, hi_cur, k_ld_row, cell_1);
                                            ku1 = valid_1 ? reinterpret_cast<const u32x4_v*>(kbase + cell_1)[k_ld_col] : zero4;
                                        } else {
                                            valid_1 = false;
                                            ku1 = zero4;
                                        }
                                    }
                                }
                                qk_softmax_step(t0_hi);
                                store_v_lds(vu1);
                                lds_barrier();
                                __builtin_amdgcn_sched_barrier(0);
                                pv_wmma_step();
                            }
                        } else {
                            uint32_t t0_slot = (t0_start < a.cap)
                                ? (uint32_t) t0_start
                                : fastmod_u32((uint32_t) t0_start, cap_u, a.cap_mul, a.cap_sh);
                            size_t cell_cur = 0;
                            bool kv_valid_cur = kv16_cell_offset_hip(
                                t0_start, t0_slot, cap_u, a.cap_mul, a.cap_sh, kv_stride_bytes,
                                lo_cur, hi_cur, k_ld_row, cell_cur);
                            u32x4_v ku = kv_valid_cur ? reinterpret_cast<const u32x4_v*>(kbase + cell_cur)[k_ld_col]
                                                      : u32x4_v{0u, 0u, 0u, 0u};
                            for (int t0 = t0_start; t0 < t0_end; t0 += 16) {
                                store_k_lds(ku);
                                const u32x4_v vu = kv_valid_cur ? reinterpret_cast<const u32x4_v*>(vbase + cell_cur)[k_ld_col]
                                                                : u32x4_v{0u, 0u, 0u, 0u};
                                qk_softmax_step(t0);
                                store_v_lds(vu);
                                lds_barrier();
                                const int t0_next = t0 + 16;
                                if (t0_next < t0_end) {
                                    t0_slot += 16u;
                                    if (cap_u >= 16u && t0_slot >= cap_u) t0_slot -= cap_u;
                                    kv_valid_cur = kv16_cell_offset_hip(
                                        t0_next, t0_slot, cap_u, a.cap_mul, a.cap_sh, kv_stride_bytes,
                                        lo_cur, hi_cur, k_ld_row, cell_cur);
                                    ku = kv_valid_cur ? reinterpret_cast<const u32x4_v*>(kbase + cell_cur)[k_ld_col]
                                                      : u32x4_v{0u, 0u, 0u, 0u};
                                }
                                __builtin_amdgcn_sched_barrier(0);
                                pv_wmma_step();
                            }
                        }
                    } else {
                        uint32_t t0_slot = linear_kv ? 0u : ((t0_start < a.cap)
                            ? (uint32_t) t0_start
                            : fastmod_u32((uint32_t) t0_start, cap_u, a.cap_mul, a.cap_sh));
                        size_t t0_off = linear_kv ? (size_t) t0_start * kv_stride_bytes : 0;
                        size_t cell_cur = 0;
                        bool kv_valid_cur = linear_kv
                            ? ((t0_start + 15 < hi_cur) ? true : ((t0_start + k_ld_row) < hi_cur))
                            : kv16_cell_offset_hip(
                                t0_start, t0_slot, cap_u, a.cap_mul, a.cap_sh, kv_stride_bytes,
                                lo_cur, hi_cur, k_ld_row, cell_cur);

                        u32x4_v k0 = u32x4_v{0u, 0u, 0u, 0u}, k1 = u32x4_v{0u, 0u, 0u, 0u};
                        if (kv_valid_cur) {
                            k0 = linear_kv ? ld_kv_lin(kbase + t0_off + row_off, k_ld_col)
                                           : reinterpret_cast<const u32x4_v*>(kbase + cell_cur)[k_ld_col];
                            k1 = linear_kv ? ld_kv_lin(kbase + t0_off + row_off, k_ld_col + 8)
                                           : reinterpret_cast<const u32x4_v*>(kbase + cell_cur)[k_ld_col + 8];
                        }

                        for (int t0 = t0_start; t0 < t0_end; t0 += 16) {
                            *reinterpret_cast<u32x4_v*>(&kv_or_out.kv.k[k_ld_row][k_ld_col * 8]) = k0;
                            *reinterpret_cast<u32x4_v*>(&kv_or_out.kv.k[k_ld_row][(k_ld_col + 8) * 8]) = k1;

                            u32x4_v v0 = u32x4_v{0u, 0u, 0u, 0u}, v1 = u32x4_v{0u, 0u, 0u, 0u};
                            if (kv_valid_cur) {
                                v0 = linear_kv ? ld_kv_lin(vbase + t0_off + row_off, k_ld_col)
                                               : reinterpret_cast<const u32x4_v*>(vbase + cell_cur)[k_ld_col];
                                v1 = linear_kv ? ld_kv_lin(vbase + t0_off + row_off, k_ld_col + 8)
                                               : reinterpret_cast<const u32x4_v*>(vbase + cell_cur)[k_ld_col + 8];
                            }

                            qk_softmax_step(t0);

                            *reinterpret_cast<u32x4_v*>(&kv_or_out.kv.v[k_ld_row][k_ld_col * 8]) = v0;
                            *reinterpret_cast<u32x4_v*>(&kv_or_out.kv.v[k_ld_row][(k_ld_col + 8) * 8]) = v1;
                            lds_barrier();

                            const int t0_next = t0 + 16;
                            if (t0_next < t0_end) {
                                if (linear_kv) {
                                    t0_off += 16 * kv_stride_bytes;
                                    kv_valid_cur = (t0_next + 15 < hi_cur) ? true : ((t0_next + k_ld_row) < hi_cur);
                                } else {
                                    t0_slot += 16u;
                                    if (cap_u >= 16u && t0_slot >= cap_u) t0_slot -= cap_u;
                                    kv_valid_cur = kv16_cell_offset_hip(
                                        t0_next, t0_slot, cap_u, a.cap_mul, a.cap_sh, kv_stride_bytes,
                                        lo_cur, hi_cur, k_ld_row, cell_cur);
                                }
                                if (kv_valid_cur) {
                                    k0 = linear_kv ? ld_kv_lin(kbase + t0_off + row_off, k_ld_col)
                                                   : reinterpret_cast<const u32x4_v*>(kbase + cell_cur)[k_ld_col];
                                    k1 = linear_kv ? ld_kv_lin(kbase + t0_off + row_off, k_ld_col + 8)
                                                   : reinterpret_cast<const u32x4_v*>(kbase + cell_cur)[k_ld_col + 8];
                                } else {
                                    k0 = u32x4_v{0u, 0u, 0u, 0u};
                                    k1 = u32x4_v{0u, 0u, 0u, 0u};
                                }
                            }
                            __builtin_amdgcn_sched_barrier(0);

                            pv_wmma_step();
                        }
                    }
                    lds_barrier();
                }
            }

            __builtin_amdgcn_sched_barrier(0);

            // Coalesced LDS-staged store via dead kv_or_out.single_out[16][128].
#pragma clang loop unroll(disable)
            for (int mt = 0; mt < MTILES; ++mt) {
                const int m_start = mt * 16;
                const int m_end = min(M_cur, m_start + 16);
                if (m_start >= m_end) break;
                const f32x8_v oa0 = (mt == 0) ? o_acc[0][0] : o_acc[MTILES - 1][0];
                const f32x8_v oa1 = (mt == 0) ? o_acc[0][1] : o_acc[MTILES - 1][1];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int lr = k_half * 8 + i;
                    kv_or_out.single_out[lr][d0 + m_lane] = oa0[i];
                    kv_or_out.single_out[lr][d0 + 16 + m_lane] = oa1[i];
                }
                lds_barrier();
                if (single_split) {
#pragma clang loop unroll(disable)
                    for (int m = m_start; m < m_end; ++m) {
                        const int r = r_base + m / kGroup, h = g * kGroup + (m % kGroup);
                        const float t = __fmul_rn(ca.sink[(size_t) r * nh + h], kLog2e);
                        const float m0 = s_m[m];
                        const float l0 = s_l[m];
                        const float mm = fmaxf(t, m0);
                        const float w0 = (m0 == -INFINITY) ? 0.f : fast_exp2f(m0 - mm);
                        const float ll = fast_exp2f(t - mm) + fmaf(l0, w0, 0.f);
                        const float aa = fmaf(kv_or_out.single_out[m - m_start][tid], w0, 0.f);
                        store_combined_channel_hip(ca, r, h, tid, aa / ll);
                    }
                    if (mt + 1 < MTILES || !fast_ok) lds_barrier();
                } else {
#pragma clang loop unroll(disable)
                    for (int m = m_start; m < m_end; ++m) {
                        const int r = r_base + m / kGroup, h = m % kGroup;
                        if (blk_id >= s_blo[r] && blk_id < s_bhi[r]) {
                            const int s_row = blk_id - s_blo[r];
                            const size_t sl = ((size_t) r * nh + g * kGroup + h) * z_scr + s_row;
                            if constexpr (FUSE_COMBINE) {
                                __hip_atomic_store(as_gptr(&part_acc[sl * kHeadDim + tid]),
                                                   kv_or_out.single_out[m - m_start][tid],
                                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                                if (tid == 0) {
                                    const uint64_t ml_u64 =
                                        static_cast<uint64_t>(__builtin_bit_cast(uint32_t, s_m[m])) |
                                        (static_cast<uint64_t>(__builtin_bit_cast(uint32_t, s_l[m])) << 32);
                                    __hip_atomic_store(
                                        as_gptr(reinterpret_cast<uint64_t*>(&part_ml[sl * 2])),
                                        ml_u64, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                                }
                            } else {
                                part_acc[sl * kHeadDim + tid] = kv_or_out.single_out[m - m_start][tid];
                                if (tid == 0) {
                                    part_ml[sl * 2 + 0] = s_m[m];
                                    part_ml[sl * 2 + 1] = s_l[m];
                                }
                            }
                        }
                    }
                    if (mt + 1 < MTILES || !fast_ok) lds_barrier();
                }
            }
        }

        if constexpr (FUSE_COMBINE) {
            if (!single_split) {
                if (z_idx < z_act_cur) {
                    asm volatile("s_wait_storecnt 0x0" ::: "memory");
                    lds_barrier();
                }
                const int comb_cnt = fast_ok ? z_comb_fast : z_grid;
                attn_head_barrier_hip(sync_idx, comb_cnt, sync_gen, tid, true);
#pragma clang loop unroll(disable)
                for (int m = z_idx; m < M_cur; m += comb_cnt) {
                    const int r = r_base + m / kGroup;
                    const int h = g * kGroup + (m % kGroup);
                    const int splits = s_bhi[r] - s_blo[r];
                    const size_t base = ((size_t) r * nh + h) * z_scr;
                    const float t = __fmul_rn(ca.sink[(size_t) r * nh + h], kLog2e);
                    if (tid < splits) {
                        const uint64_t ml_u64 = __hip_atomic_load(
                            as_gptr(reinterpret_cast<const uint64_t*>(&part_ml[(base + tid) * 2])),
                            __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        q_or_qkt.comb.m[tid] = __builtin_bit_cast(float, static_cast<uint32_t>(ml_u64));
                        q_or_qkt.comb.l[tid] = __builtin_bit_cast(float, static_cast<uint32_t>(ml_u64 >> 32));
                    }
                    lds_barrier();
                    const float m0 = (lane < splits) ? q_or_qkt.comb.m[lane] : -INFINITY;
                    const float l0 = (lane < splits) ? q_or_qkt.comb.l[lane] : 0.f;
                    const float m1 = (lane + 32 < splits) ? q_or_qkt.comb.m[lane + 32] : -INFINITY;
                    const float l1 = (lane + 32 < splits) ? q_or_qkt.comb.l[lane + 32] : 0.f;
                    const float mm = warp_max(fmaxf(t, fmaxf(m0, m1)));
                    const float w0 = (m0 == -INFINITY) ? 0.f : fast_exp2f(m0 - mm);
                    const float w1 = (m1 == -INFINITY) ? 0.f : fast_exp2f(m1 - mm);
                    const float ll = fast_exp2f(t - mm) + warp_sum(fmaf(l0, w0, l1 * w1));
                    float aa = 0.f;
                    const float* pa_row = part_acc + base * kHeadDim + tid;
                    const int s_lo_cnt = (splits < 32) ? splits : 32;
                    for (int s = 0; s < s_lo_cnt; ++s) {
                        const float pv = __hip_atomic_load(
                            as_gptr(&pa_row[(size_t) s * kHeadDim]),
                            __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        aa = fmaf(pv, __shfl(w0, s), aa);
                    }
                    for (int s = 32; s < splits; ++s) {
                        const float pv = __hip_atomic_load(
                            as_gptr(&pa_row[(size_t) s * kHeadDim]),
                            __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        aa = fmaf(pv, __shfl(w1, s - 32), aa);
                    }
                    store_combined_channel_hip(ca, r, h, tid, aa / ll);
                    if (m + comb_cnt < M_cur) lds_barrier();
                }
                if (!fast_ok && pass + 1 < n_passes) lds_barrier();
            }
        }
    }
}

template <bool FP8, int MTILES, bool FUSE_COMBINE, bool FP8_WMMA = false, bool FP8_PV = false>
__global__ void __launch_bounds__(128, MTILES == 1 ? 8 : 6)
attn_wmma_hip_kernel(DecodeAttnArgsHip a, CombineAttnArgsHip ca, uint32_t packed_dims,
                     float* __restrict__ part_ml, float* __restrict__ part_acc) {
    attn_wmma_hip_impl<FP8, MTILES, FUSE_COMBINE, FP8_WMMA, FP8_PV>(
        a, ca, packed_dims, part_ml, part_acc, (int) blockIdx.x);
}

struct BatchAttnArgsHip {
    DecodeAttnArgsHip base;
    CombineAttnArgsHip ca_base;
    const void* k_cache[kDecodeRows] = {};
    const void* v_cache[kDecodeRows] = {};
    int32_t cap[kDecodeRows] = {};
    uint32_t cap_mul[kDecodeRows] = {};
    uint32_t slot_meta[kDecodeRows] = {};  // slot_off | (slot_rows << 8) | (cap_sh << 16)
};

template <bool FP8, int MTILES, bool FUSE_COMBINE = true>
__global__ void __launch_bounds__(128, MTILES == 1 ? 8 : 6)
attn_wmma_batch_hip_kernel(BatchAttnArgsHip ba, uint32_t packed_base,
                           float* __restrict__ part_ml, float* __restrict__ part_acc) {
    const int s = (int) blockIdx.z;
    const int g = (int) blockIdx.x;
    const uint32_t meta = ba.slot_meta[s];
    const int off = (int) (meta & 0xffu);
    const int rows = (int) ((meta >> 8) & 0xffu);
    if (rows <= 0) return;
    const int kvh = ba.base.kv_heads;
    const int nh = kvh * kGroup;
    const int z_scr = FUSE_COMBINE
        ? (int) ((packed_base >> 8) & 0xffu)
        : (int) (((packed_base >> 8) & 0xffu) | (((packed_base >> 27) & 1u) << 8));

    DecodeAttnArgsHip a = ba.base;
    a.q = ba.base.q + (size_t) off * nh * kHeadDim;
    a.r = ba.base.r + (size_t) off * nh * kRel;
    a.pos = ba.base.pos + off;
    a.k_cache = ba.k_cache[s];
    a.v_cache = ba.v_cache[s];
    a.cap = ba.cap[s];
    a.cap_mul = ba.cap_mul[s];
    a.cap_sh = (meta >> 16) & 0xffu;

    CombineAttnArgsHip ca = ba.ca_base;
    ca.sink = ba.ca_base.sink + (size_t) off * nh;
    ca.pos = a.pos;
    ca.gate = ba.ca_base.gate ? (ba.ca_base.gate + (size_t) off * (size_t) ba.ca_base.gate_ld) : nullptr;
    ca.q8 = ba.ca_base.q8
        ? (static_cast<uint8_t*>(ba.ca_base.q8) + (size_t) off * ((size_t) nh * kHeadDim / 32 * 36))
        : nullptr;
    ca.out = ba.ca_base.out ? (ba.ca_base.out + (size_t) off * nh * kHeadDim) : nullptr;

    float* ml_s = part_ml + (size_t) off * nh * z_scr * 2;
    float* acc_s = part_acc + (size_t) off * nh * z_scr * kHeadDim;
    const uint32_t packed_dims = (packed_base & ~0xffu) | (uint32_t) rows;
    attn_wmma_hip_impl<FP8, MTILES, FUSE_COMBINE>(a, ca, packed_dims, ml_s, acc_s, s * kKvHeads + g);
}

// 8-warp (256-thread, 16-dim/warp) long-context split decode attention kernel for >= 32K full-attention (!FUSE_COMBINE).
// Each warp owns only 16 output dims (`d0 = warp * 16`) -> halves q_reg/o_acc/prefetch VGPRs to <= 96 VGPRs with 0 spills,
// enabling high occupancy on gfx1201 while streaming linear FP8/FP16 KV loads (`NT_LOAD` toggled via BASALT_ATTN_NT=0/1).
template <bool FP8, int MTILES, bool NT_LOAD>
__global__ void __launch_bounds__(256, 4)
attn_wmma_long256_hip_kernel(DecodeAttnArgsHip a, uint32_t packed_dims,
                             float* __restrict__ part_ml, float* __restrict__ part_acc) {
    static_assert(kRel == 16, "attn_wmma_long256_hip_kernel expects kRel == 16");
    constexpr int kM = MTILES * 16;
    constexpr int kActiveM = (MTILES == 1) ? 16 : 24;
    constexpr int kQktStride = (MTILES == 2) ? 17 : 16;
    constexpr int kRowBytes = FP8 ? kHeadDim : kHeadDim * 2;
    using f16x8_v = _Float16 __attribute__((__vector_size__(8 * sizeof(_Float16))));
    using f32x8_v = float __attribute__((__vector_size__(8 * sizeof(float))));

    const int rows = (int) (packed_dims & 0xffu);
    const int z_scr = (int) (((packed_dims >> 8) & 0xffu) | (((packed_dims >> 27) & 1u) << 8));
    const int z_grid = (int) (((packed_dims >> 16) & 0xffu) | (((packed_dims >> 28) & 1u) << 8));
    const bool short_span = ((packed_dims >> 24) & 1u) != 0;

    __shared__ union {
        _Float16 q[kM][kHeadDim];
        float qkt[8][kActiveM][kQktStride];
    } q_or_qkt;
    __shared__ alignas(16) union {
        struct {
            _Float16 k[16][kHeadDim + 8];
            _Float16 v[16][kHeadDim + 8];
        } kv;
        float single_out[16][kHeadDim];
    } kv_or_out;
    __shared__ float s_rs[kActiveM][kRel];
    __shared__ _Float16 s_p[kM][16];
    __shared__ float s_corr[kM];
    __shared__ float s_m[kActiveM];
    __shared__ float s_l[kActiveM];
    __shared__ float s_rel[kRel][24];
    __shared__ int s_pr[8], s_lor[8], s_hir[8], s_blo[8], s_bhi[8], s_span[8];

    const int g = (int) blockIdx.x, z_idx = (int) blockIdx.y;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m_lane = lane & 15, k_half = lane >> 4;
    const int kvh = a.kv_heads, nh = kvh * kGroup;
    const int d0 = warp * 16;

    if (tid < rows) {
        int p, lo, n;
        row_keys(a, tid, p, lo, n);
        const int sp = hip_aligned_span_of(n, a.window, short_span, a.long_splits);
        s_pr[tid] = p;
        s_lor[tid] = lo;
        s_hir[tid] = p + 1;
        s_blo[tid] = lo / sp;
        s_bhi[tid] = (p + 1 + sp - 1) / sp;
        s_span[tid] = sp;
    }
    lds_barrier();

    const int span0 = __builtin_amdgcn_readfirstlane(s_span[0]);
    int B_lo = 0x7fffffff, B_hi = -1, p_min = 0x7fffffff, p_max = -1, lo_min = 0x7fffffff, hi_max = -1;
    int lo_max = -1, hi_min = 0x7fffffff;
    bool same_span = true;
    for (int r = 0; r < rows; ++r) {
        const int sr = __builtin_amdgcn_readfirstlane(s_span[r]);
        const int blo_r = __builtin_amdgcn_readfirstlane(s_blo[r]);
        const int bhi_r = __builtin_amdgcn_readfirstlane(s_bhi[r]);
        const int pr_r = __builtin_amdgcn_readfirstlane(s_pr[r]);
        const int lor_r = __builtin_amdgcn_readfirstlane(s_lor[r]);
        const int hir_r = __builtin_amdgcn_readfirstlane(s_hir[r]);
        if (sr != span0) same_span = false;
        if (blo_r < B_lo) B_lo = blo_r;
        if (bhi_r > B_hi) B_hi = bhi_r;
        if (pr_r < p_min) p_min = pr_r;
        if (pr_r > p_max) p_max = pr_r;
        if (lor_r < lo_min) lo_min = lor_r;
        if (hir_r > hi_max) hi_max = hir_r;
        if (lor_r > lo_max) lo_max = lor_r;
        if (hir_r < hi_min) hi_min = hir_r;
    }
    const bool fast_ok = same_span && ((B_hi - B_lo) <= z_grid) && ((p_max - p_min) <= 7);
    const int z_act_fast = B_hi - B_lo;
    if (fast_ok && z_idx >= z_act_fast) return;

    const int n_passes = fast_ok ? 1 : rows;
    const float scale_log2 = __fmul_rn(a.scale, kLog2e);
    const uint8_t* kbase = static_cast<const uint8_t*>(a.k_cache) + (size_t) g * kRowBytes;
    const uint8_t* vbase = static_cast<const uint8_t*>(a.v_cache) + (size_t) g * kRowBytes;

#pragma clang loop unroll(disable)
    for (int pass = 0; pass < n_passes; ++pass) {
        const int r_base = fast_ok ? 0 : pass;
        const int r_cnt = fast_ok ? rows : 1;
        const int M_cur = r_cnt * kGroup;
        const int sp_cur = fast_ok ? span0 : __builtin_amdgcn_readfirstlane(s_span[pass]);
        const int blo_cur = fast_ok ? B_lo : __builtin_amdgcn_readfirstlane(s_blo[pass]);
        const int bhi_cur = fast_ok ? B_hi : __builtin_amdgcn_readfirstlane(s_bhi[pass]);
        const int z_act_cur = bhi_cur - blo_cur;
        if (z_idx >= z_act_cur) continue;

        const int blk_id = blo_cur + z_idx;
        const int s_lo = blk_id * sp_cur, s_hi = s_lo + sp_cur;

        for (int m = warp; m < kM; m += 8) {
            if (m < M_cur) {
                const int r = r_base + m / kGroup, h = m % kGroup;
                const float4 qf = *reinterpret_cast<const float4*>(
                    a.q + ((size_t) r * nh + g * kGroup + h) * kHeadDim + lane * 4);
                const __half2 qh0 = __float22half2_rn(make_float2(qf.x, qf.y));
                const __half2 qh1 = __float22half2_rn(make_float2(qf.z, qf.w));
                *reinterpret_cast<__half2*>(&q_or_qkt.q[m][lane * 4 + 0]) = qh0;
                *reinterpret_cast<__half2*>(&q_or_qkt.q[m][lane * 4 + 2]) = qh1;
            } else {
                *reinterpret_cast<uint2*>(&q_or_qkt.q[m][lane * 4]) = make_uint2(0u, 0u);
            }
        }
        {
            const int j = tid & 15, grp = tid >> 4;
            for (int m_base = 0; m_base < M_cur; m_base += 16) {
                const int m = m_base + grp;
                if (m < M_cur) {
                    const int r = r_base + m / kGroup, h = m % kGroup;
                    s_rs[m][j] = __fmul_rn(a.r[((size_t) r * nh + g * kGroup + h) * kRel + j], kLog2e);
                }
            }
        }
        if (tid < kActiveM) {
            s_m[tid] = -INFINITY;
            s_l[tid] = 0.f;
        }
        if (tid < kM) {
            s_corr[tid] = 0.f;
        }
        for (int i = tid; i < kM * 8; i += 256) {
            *reinterpret_cast<uint32_t*>(&s_p[i >> 3][(i & 7) * 2]) = 0u;
        }
        lds_barrier();

        f16x8_v q_reg[MTILES];
        f32x8_v o_acc[MTILES];
#pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            const int mr = mt * 16 + m_lane;
            q_reg[mt] = *reinterpret_cast<const f16x8_v*>(&q_or_qkt.q[mr][d0 + k_half * 8]);
            o_acc[mt] = f32x8_v{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }

        const int lo_cur = fast_ok ? lo_min : __builtin_amdgcn_readfirstlane(s_lor[pass]);
        const int lo_max_cur = fast_ok ? lo_max : lo_cur;
        const int hi_cur = fast_ok ? hi_max : __builtin_amdgcn_readfirstlane(s_hir[pass]);
        const int hi_min_cur = fast_ok ? hi_min : hi_cur;
        const int pmin_cur = fast_ok ? p_min : __builtin_amdgcn_readfirstlane(s_pr[pass]);
        const int pmax_cur = fast_ok ? p_max : __builtin_amdgcn_readfirstlane(s_pr[pass]);
        const int m_loop_end = (M_cur + 15) & ~15;

        const int t0_start = (lo_cur > s_lo) ? (s_lo + ((lo_cur - s_lo) & ~15)) : s_lo;
        const int t0_end = min(s_hi, hi_cur);
        if (t0_start < t0_end) {
            const size_t kv_stride_bytes = (size_t) kvh * kRowBytes;
            const int k_ld_row = tid >> 4;
            const int k_ld_col = tid & 15;
            const uint32_t row_off = (uint32_t) k_ld_row * (uint32_t) kv_stride_bytes;
            const bool need_rel_split = (pmin_cur - (t0_end - 1) < kExtent) && (pmax_cur >= t0_start);
            const int j = tid & 15, grp = tid >> 4;

            size_t t0_off = (size_t) t0_start * kv_stride_bytes;
            bool kv_valid_cur = (t0_start + 15 < hi_cur) ? true : ((t0_start + k_ld_row) < hi_cur);

            u32x2_v ku_fp8 = {0u, 0u};
            u32x4_v k0_f16 = {0u, 0u, 0u, 0u};
            if constexpr (FP8) {
                if (kv_valid_cur) ku_fp8 = attn_load_u64_hip<NT_LOAD>(kbase + t0_off + row_off, k_ld_col);
            } else {
                if (kv_valid_cur) k0_f16 = attn_load_u32x4_hip<NT_LOAD>(kbase + t0_off + row_off, k_ld_col);
            }

            for (int t0 = t0_start; t0 < t0_end; t0 += 16) {
                if constexpr (FP8) {
                    store_fp8_8_to_lds_hip(ku_fp8, k_ld_row, k_ld_col, kv_or_out.kv.k);
                } else {
                    *reinterpret_cast<u32x4_v*>(&kv_or_out.kv.k[k_ld_row][k_ld_col * 8]) = k0_f16;
                }

                u32x2_v vu_fp8 = {0u, 0u};
                u32x4_v v0_f16 = {0u, 0u, 0u, 0u};
                if constexpr (FP8) {
                    if (kv_valid_cur) vu_fp8 = attn_load_u64_hip<NT_LOAD>(vbase + t0_off + row_off, k_ld_col);
                } else {
                    if (kv_valid_cur) v0_f16 = attn_load_u32x4_hip<NT_LOAD>(vbase + t0_off + row_off, k_ld_col);
                }

                const bool need_rel = need_rel_split && (pmin_cur - (t0 + 15) < kExtent) && (pmax_cur >= t0);
                const int d_base = pmin_cur - (t0 + 15);
                if (need_rel && lane < 24) {
                    const int dist = d_base + lane;
                    const bool ok_d = (dist >= 0 && dist < kExtent);
#pragma unroll
                    for (int ri = warp; ri < kRel; ri += 8) {
                        s_rel[ri][lane] = ok_d ? a.rel_table[(size_t) ri * kExtent + dist] : 0.f;
                    }
                }
                lds_barrier();

                const f16x8_v kb0 = *reinterpret_cast<const f16x8_v*>(&kv_or_out.kv.k[m_lane][d0 + k_half * 8]);
#pragma unroll
                for (int mt = 0; mt < MTILES; ++mt) {
                    f32x8_v c = f32x8_v{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[mt], kb0, c);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int qkt_m = mt * 16 + k_half * 8 + i;
                        if (qkt_m < kActiveM) {
                            const int sm_m = (MTILES == 1) ? (qkt_m ^ ((qkt_m >> 3) & 1)) : qkt_m;
                            q_or_qkt.qkt[warp][sm_m][m_lane] = c[i];
                        }
                    }
                    if constexpr (MTILES > 1) {
                        if (mt + 1 < MTILES) __builtin_amdgcn_sched_barrier(0);
                    }
                }
                lds_barrier();

                const bool all_in_range = (t0 >= lo_max_cur) && (t0 + 15 < hi_min_cur);
#pragma clang loop unroll(disable)
                for (int m_base = 0; m_base < m_loop_end; m_base += 16) {
                    const int m = m_base + grp;
                    const int sm_m = (MTILES == 1) ? (m ^ ((m >> 3) & 1)) : m;
                    float sc = -INFINITY;
                    if (m < M_cur) {
                        const int r = r_base + m / kGroup;
                        const int key = t0 + j;
                        if (all_in_range || (key >= s_lor[r] && key < s_hir[r])) {
                            sc = (q_or_qkt.qkt[0][sm_m][j] + q_or_qkt.qkt[1][sm_m][j] +
                                  q_or_qkt.qkt[2][sm_m][j] + q_or_qkt.qkt[3][sm_m][j] +
                                  q_or_qkt.qkt[4][sm_m][j] + q_or_qkt.qkt[5][sm_m][j] +
                                  q_or_qkt.qkt[6][sm_m][j] + q_or_qkt.qkt[7][sm_m][j]) * scale_log2;
                            if (need_rel) {
                                const int dist = s_pr[r] - key;
                                if (dist >= 0 && dist < kExtent) {
                                    const int dj = dist - d_base;
                                    float b = 0.f;
#pragma unroll 4
                                    for (int ri = 0; ri < kRel; ++ri) b = fmaf(s_rs[m][ri], s_rel[ri][dj], b);
                                    sc += b;
                                }
                            }
                        }
                    }
                    float mt_v = sc;
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
                    mt_v = fmaxf(mt_v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, mt_v), (8 << 10) | 0x1F)));
                    mt_v = fmaxf(mt_v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, mt_v), (4 << 10) | 0x1F)));
                    mt_v = fmaxf(mt_v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, mt_v), (2 << 10) | 0x1F)));
                    mt_v = fmaxf(mt_v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, mt_v), (1 << 10) | 0x1F)));
#else
#pragma unroll
                    for (int o = 8; o > 0; o >>= 1) mt_v = fmaxf(mt_v, __shfl_xor(mt_v, o, 16));
#endif
                    const float m_old = (m < kActiveM) ? s_m[m] : -INFINITY;
                    const float mn = fmaxf(m_old, mt_v);
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
                    const float corr = fast_exp2f((m_old == -INFINITY || mn == -INFINITY) ? -1000.f : (m_old - mn));
                    const float wp = fast_exp2f((sc == -INFINITY) ? -1000.f : (sc - mn));
#else
                    const float corr = (m_old == -INFINITY || mn == -INFINITY) ? 0.f : fast_exp2f(m_old - mn);
                    const float wp = (sc == -INFINITY) ? 0.f : fast_exp2f(sc - mn);
#endif
                    float ls = wp;
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
                    ls += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, ls), (8 << 10) | 0x1F));
                    ls += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, ls), (4 << 10) | 0x1F));
                    ls += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, ls), (2 << 10) | 0x1F));
                    ls += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, ls), (1 << 10) | 0x1F));
#else
#pragma unroll
                    for (int o = 8; o > 0; o >>= 1) ls += __shfl_xor(ls, o, 16);
#endif
                    if (m < kActiveM) {
                        s_p[m][j] = static_cast<_Float16>(wp);
                        if (j == 0) {
                            s_corr[m] = corr;
                            s_m[m] = mn;
                            s_l[m] = fmaf(s_l[m], corr, ls);
                        }
                    }
                }

                if constexpr (FP8) {
                    store_fp8_8_to_lds_hip(vu_fp8, k_ld_row, k_ld_col, kv_or_out.kv.v);
                } else {
                    *reinterpret_cast<u32x4_v*>(&kv_or_out.kv.v[k_ld_row][k_ld_col * 8]) = v0_f16;
                }
                lds_barrier();

                const int t0_next = t0 + 16;
                if (t0_next < t0_end) {
                    t0_off += 16 * kv_stride_bytes;
                    kv_valid_cur = (t0_next + 15 < hi_cur) ? true : ((t0_next + k_ld_row) < hi_cur);
                    if constexpr (FP8) {
                        ku_fp8 = kv_valid_cur ? attn_load_u64_hip<NT_LOAD>(kbase + t0_off + row_off, k_ld_col)
                                              : u32x2_v{0u, 0u};
                    } else {
                        k0_f16 = kv_valid_cur ? attn_load_u32x4_hip<NT_LOAD>(kbase + t0_off + row_off, k_ld_col)
                                              : u32x4_v{0u, 0u, 0u, 0u};
                    }
                }
                __builtin_amdgcn_sched_barrier(0);

                f16x8_v vb0;
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    vb0[kk] = kv_or_out.kv.v[k_half * 8 + kk][d0 + m_lane];
                }
#pragma unroll
                for (int mt = 0; mt < MTILES; ++mt) {
                    const f16x8_v pa_m = *reinterpret_cast<const f16x8_v*>(&s_p[mt * 16 + m_lane][k_half * 8]);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        o_acc[mt][i] *= s_corr[mt * 16 + k_half * 8 + i];
                    }
                    o_acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pa_m, vb0, o_acc[mt]);
                    if constexpr (MTILES > 1) {
                        if (mt + 1 < MTILES) __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
            lds_barrier();
        }

        __builtin_amdgcn_sched_barrier(0);

        const int ch = tid & 127;
        const int row_half = tid >> 7;
#pragma clang loop unroll(disable)
        for (int mt = 0; mt < MTILES; ++mt) {
            const int m_start = mt * 16;
            const int m_end = min(M_cur, m_start + 16);
            if (m_start >= m_end) break;
            const f32x8_v oa = (mt == 0) ? o_acc[0] : o_acc[MTILES - 1];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                kv_or_out.single_out[k_half * 8 + i][d0 + m_lane] = oa[i];
            }
            lds_barrier();
#pragma clang loop unroll(disable)
            for (int m = m_start + row_half; m < m_end; m += 2) {
                const int r = r_base + m / kGroup, h = m % kGroup;
                if (blk_id >= s_blo[r] && blk_id < s_bhi[r]) {
                    const int s_row = blk_id - s_blo[r];
                    const size_t sl = ((size_t) r * nh + g * kGroup + h) * z_scr + s_row;
                    part_acc[sl * kHeadDim + ch] = kv_or_out.single_out[m - m_start][ch];
                    if (ch == 0) {
                        part_ml[sl * 2 + 0] = s_m[m];
                        part_ml[sl * 2 + 1] = s_l[m];
                    }
                }
            }
            if (mt + 1 < MTILES || !fast_ok) lds_barrier();
        }
        if (!fast_ok && pass + 1 < n_passes) lds_barrier();
    }
}

// Parallel per-(row, head) combine kernel on HIP:
// - Coalesced float2 load of part_ml into LDS, parallel warp max + fast_exp2f (v_exp_f32) weights + ll,
// - Pure FMA reduction over part_acc, exact expf gate, and packed uint32_t q8_1 stores.
__global__ void __launch_bounds__(kHeadDim, 4)
attn_combine_hip_kernel(CombineAttnArgsHip a, int z, const float* __restrict__ part_ml,
                        const float* __restrict__ part_acc) {
    __shared__ float s_m[kMaxSplits];
    __shared__ float s_w[kMaxSplits];
    __shared__ float s_ll;

    const int r = (int) blockIdx.x, h = (int) blockIdx.y, d = (int) threadIdx.x;
    const int nh = a.kv_heads * kGroup;
    int p, lo, n;
    row_keys(a, r, p, lo, n);
    const int span = hip_aligned_span_of(n, a.window, a.short_span != 0, a.long_splits);
    const int splits = (p + 1 + span - 1) / span - (lo / span);
    const size_t base = ((size_t) r * nh + h) * z;
    const float t = __fmul_rn(a.sink[(size_t) r * nh + h], kLog2e);

    for (int s = d; s < splits; s += kHeadDim) {
        const float2 ml = *reinterpret_cast<const float2*>(&part_ml[(base + s) * 2]);
        s_m[s] = ml.x;
        s_w[s] = ml.y;
    }
    lds_barrier();

    if (d < 32) {
        float m_max = t;
        for (int s = d; s < splits; s += 32) {
            m_max = fmaxf(m_max, s_m[s]);
        }
        const float mm = warp_max(m_max);
        float l_acc = 0.f;
        for (int s = d; s < splits; s += 32) {
            const float ms = s_m[s];
            const float ls = s_w[s];
            const float ws = (ms == -INFINITY) ? 0.f : fast_exp2f(ms - mm);
            s_w[s] = ws;
            l_acc = fmaf(ls, ws, l_acc);
        }
        const float lsum = warp_sum(l_acc);
        if (d == 0) s_ll = fast_exp2f(t - mm) + lsum;
    }
    lds_barrier();

    float aa = 0.f;
    const float* pa_row = part_acc + base * kHeadDim + d;
#pragma unroll 4
    for (int s = 0; s < splits; ++s) {
        aa = fmaf(pa_row[(size_t) s * kHeadDim], s_w[s], aa);
    }
    store_combined_channel_hip(a, r, h, d, aa / s_ll);
}
#endif

#if !defined(__HIP_PLATFORM_AMD__)
// A block per (row, head), a thread a channel: the row's slices merged with the sink, gated, written in fp32 and/or as
// q8_1 (a warp a block of 32 channels).
__global__ void __launch_bounds__(kHeadDim) attn_combine_kernel(AttnArgs a, int z, const float* __restrict__ part_ml,
                                                                const float* __restrict__ part_acc, float* __restrict__ out) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int nh = a.kv_heads * kGroup;
    int p, lo, n;
    row_keys(a, r, p, lo, n);
#if defined(__HIP_PLATFORM_AMD__)
    const int span = hip_aligned_span_of(n), splits = (p + 1 + span - 1) / span - (lo / span);
#else
    const int span = span_of(n), splits = (n + span - 1) / span;
#endif
    const size_t base = ((size_t) r * nh + h) * z;
    const float t = a.sink[(size_t) r * nh + h];
    float mm = t;
    for (int s = 0; s < splits; ++s) mm = fmaxf(mm, part_ml[(base + s) * 2]);
    float ll = expf(t - mm), aa = 0.f;
    for (int s = 0; s < splits; ++s) {
        const float f = expf(part_ml[(base + s) * 2] - mm);
        ll = fmaf(part_ml[(base + s) * 2 + 1], f, ll);
        aa = fmaf(part_acc[(base + s) * kHeadDim + d], f, aa);
    }
    float o = aa / ll;
    const int c = h * kHeadDim + d;
    if (a.gate) o *= 1.f / (1.f + expf(-a.gate[(size_t) r * a.gate_ld + c]));
    if (out) out[(size_t) r * nh * kHeadDim + c] = o;
    if (a.q8) {
        const float amax = warp_max(fabsf(o));
        const float sum = warp_sum(o);
        const float dq = bk::q8_1_finite(amax / 127.0f);
        Q81& b = reinterpret_cast<Q81*>(a.q8)[(size_t) r * (nh * kHeadDim / 32) + c / 32];
        b.qs[c % 32] = bk::q8_1_quant(o, dq, amax);
        if ((c & 31) == 0) b.ds = bk::q8_1_ds(dq, sum);
    }
}
#endif

// ---- the fused window attention ----------------------------------------------------------------------------------------
//
// A window of up to kFusedRows rows whose keys split in at most kClusterSplits slices of kUnit keys (every sliding-window
// visit; a full visit up to 1024 keys) runs its preparation, its slices and their merge in one kernel: a cluster of
// kClusterSplits blocks per (row, key/value head), block s taking slice s with one tile of kTile keys a warp. Before its
// wait a block reads what no kernel of the window writes: its tile's keys and values of the positions before the window
// (the cache holds them from earlier windows) and their relative-bias rows. It prepares what it reads (prep.cuh) in place
// of prepare_kernel: its three query heads' queries, relative states and sinks, and the keys and values of the window's
// rows whose positions fall in its slice, rounded as the cache stores them and read from its own shared memory; the block
// whose slice holds its own row's position writes that row's into the cache and the rings. The slice then runs as
// attn_split_kernel, and blocks 0..2 of the cluster merge one head each from the slices' shared memory as
// attn_combine_kernel does: the same arithmetic in the same order as the three kernels. A longer window keeps the three:
// each block would prepare up to all of its rows, and a cluster holds its idle slices' blocks.
#if !defined(__HIP_PLATFORM_AMD__)
constexpr int kClusterSplits = 8;
constexpr int kFusedRows = 3;

// ROWS: the window rows a block may prepare (2 for windows of 1-2 rows, 3 for 3)
template <int ROWS>
struct FusedSmem {
    Smem s;
    alignas(16) uint8_t kw[ROWS][kHeadDim * 2];   // the window's rows' keys in the cache's format (fp16 or E4M3)
    alignas(16) uint8_t vw[ROWS][kHeadDim * 2];
    float pm[kGroup], pl[kGroup];                 // the slice's merged maximum and sum of each head
    float pacc[kGroup][kHeadDim];
};

template <bool FP8, int ROWS>
__global__ void __cluster_dims__(1, 1, kClusterSplits) __launch_bounds__(kWarps * 32) attn_fused_kernel(AttnPrep pa, AttnArgs a) {
    namespace cg = cooperative_groups;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    FusedSmem<ROWS>& fs = *reinterpret_cast<FusedSmem<ROWS>*>(smem_raw);
    Smem& sm = fs.s;
    const int r = blockIdx.x, g = blockIdx.y, s = blockIdx.z;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    constexpr int kRowBytes = FP8 ? kHeadDim : kHeadDim * 2;
    constexpr int kLoads = kRowBytes / 16;
    // before the wait: the positions (staged before the window), the slice, the warp's tile and what of it is older than
    // the window, and the weights
    int p, lo, n;
    row_keys(a, r, p, lo, n);
    const int span = span_of(n, INT8 ? c_slices : kMaxSplits), splits = (n + span - 1) / span;
    const bool active = s < splits;
    const int s_lo = lo + s * span, s_hi = min(p + 1, s_lo + span);
    const int p0 = a.pos[0];   // the window's first position: keys from it on are the window's rows (consecutive positions)
    const int key = s_lo + w * kTile + lane;
    const bool valid = active && key < s_hi;
    const uint8_t* kbase = static_cast<const uint8_t*>(a.k_cache) + (size_t) g * kRowBytes;
    const uint8_t* vbase = static_cast<const uint8_t*>(a.v_cache) + (size_t) g * kRowBytes;
    uint4 kr[kLoads], vr[kLoads];
    if (valid && key < p0) {
        const size_t cell = (size_t) (key % a.cap) * kKvHeads * kRowBytes;
#pragma unroll
        for (int i = 0; i < kLoads; ++i) kr[i] = reinterpret_cast<const uint4*>(kbase + cell)[i];
#pragma unroll
        for (int i = 0; i < kLoads; ++i) vr[i] = reinterpret_cast<const uint4*>(vbase + cell)[i];
    } else {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) kr[i] = vr[i] = make_uint4(0, 0, 0, 0);
    }
    const int dist = p - key;
    float tv[kRel];
#pragma unroll
    for (int i = 0; i < kRel; ++i) tv[i] = valid && dist < kExtent ? a.rel_table[i * kExtent + dist] : 0.f;
    float wt[4][kConv];
    prep::load_weights(pa, g, w, lane, wt);
    bk::pdl_wait();
    // the merging blocks' sink and gate, read early
    float sink = 0.f, gate = 0.f;
    if (s < kGroup) {
        const int h = g * kGroup + s;
        sink = pa.yq[(size_t) r * pa.ldq + kOffSink + h];   // prepare_kernel's sink: the projection as it is
        if (a.gate) gate = a.gate[(size_t) r * a.gate_ld + h * kHeadDim + threadIdx.x];
    }
    if (active) {
        if (w >= 2) {
            float s3[kGroup];
            prep::q_heads(pa, r, p, g, w, lane, wt, &sm.q[0][0], &sm.rs[0][0], s3);
        } else {
            // the window's rows of this slice up to the block's own: both prepared from one round of loads
            const int rr0 = max(0, s_lo - p0), nr = min(r, s_hi - 1 - p0) - rr0 + 1;
            if (nr > 0) {
                float val[ROWS][4], raw[ROWS][4], f[ROWS];
                prep::kv_rows<ROWS>(pa, rr0, nr, p0 + rr0, g, w, lane, wt, val, raw, f);
#pragma unroll
                for (int k = 0; k < ROWS; ++k) {
                    if (k >= nr) break;
                    const int rr = rr0 + k;
                    uint8_t* row = w ? fs.vw[rr] : fs.kw[rr];
#pragma unroll
                    for (int u = 0; u < 4; ++u) prep::store_kv(row, FP8, (size_t) lane * 4 + u, val[k][u] * f[k]);
                    if (rr == r) {   // the block's own row: into the cache and the ring
                        void* cache = w ? pa.v_cache : pa.k_cache;
                        const size_t cell = ((size_t) (p % pa.cap) * kKvHeads + g) * kHeadDim + lane * 4;
#pragma unroll
                        for (int u = 0; u < 4; ++u) prep::store_kv(cache, FP8, cell + u, val[k][u] * f[k]);
                        float* ring = w ? pa.v_ring : pa.k_ring;
                        *reinterpret_cast<float4*>(ring + (size_t) (p % kConvRing) * (kKvHeads * kHeadDim) + g * kHeadDim + lane * 4) =
                            make_float4(raw[k][0], raw[k][1], raw[k][2], raw[k][3]);
                    }
                }
            }
        }
    }
    __syncthreads();
    // the dependents in only now: post_attn and the output projection read their weights before their waits, and
    // started at the wait they put those reads in front of the preparation's (2-3x its time in the window)
    bk::pdl_launch_dependents();
    if (active) {
        if (valid && key >= p0) {   // a row of this window, as prepared above
            const uint4* kp = reinterpret_cast<const uint4*>(fs.kw[key - p0]);
            const uint4* vp = reinterpret_cast<const uint4*>(fs.vw[key - p0]);
#pragma unroll
            for (int i = 0; i < kLoads; ++i) kr[i] = kp[i];
#pragma unroll
            for (int i = 0; i < kLoads; ++i) vr[i] = vp[i];
        }
        float m[kGroup], l[kGroup], acc[kGroup][4];
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
            m[h] = -INFINITY;
            l[h] = 0.f;
#pragma unroll
            for (int u = 0; u < 4; ++u) acc[h][u] = 0.f;
        }
        if (s_lo + w * kTile < s_hi) {   // the warp's tile (attn_split_kernel's loop body, once: a slice is kUnit keys)
            float sc[kGroup] = {0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < kLoads; ++i) {
                if constexpr (FP8) {
                    float f[16];
                    unpack16_fp8(kr[i], f);
#pragma unroll
                    for (int d = 0; d < 16; ++d)
#pragma unroll
                        for (int h = 0; h < kGroup; ++h) sc[h] = fmaf(sm.q[h][16 * i + d], f[d], sc[h]);
                } else {
                    float f[8];
                    unpack8_f16(kr[i], f);
#pragma unroll
                    for (int d = 0; d < 8; ++d)
#pragma unroll
                        for (int h = 0; h < kGroup; ++h) sc[h] = fmaf(sm.q[h][8 * i + d], f[d], sc[h]);
                }
            }
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                float b = 0.f;
#pragma unroll
                for (int i = 0; i < kRel; ++i) b = fmaf(sm.rs[h][i], tv[i], b);
                sc[h] = valid ? sc[h] * a.scale + b : -INFINITY;
            }
            uint32_t* vrow = sm.v[w][lane];
            if constexpr (FP8) {
#pragma unroll
                for (int i = 0; i < kLoads; ++i) {
                    float f[16];
                    unpack16_fp8(vr[i], f);
#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        const __half2 hv = __floats2half2_rn(f[2 * d], f[2 * d + 1]);
                        vrow[8 * i + d] = *reinterpret_cast<const uint32_t*>(&hv);
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < kLoads; ++i) *reinterpret_cast<uint4*>(vrow + 4 * i) = vr[i];
            }
            float pr[kGroup];
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                const float mt = warp_max(sc[h]);
                const float mn = fmaxf(m[h], mt);
                const float corr = m[h] == -INFINITY ? 0.f : expf(m[h] - mn);
                pr[h] = sc[h] == -INFINITY ? 0.f : expf(sc[h] - mn);
                l[h] = l[h] * corr + warp_sum(pr[h]);
#pragma unroll
                for (int u = 0; u < 4; ++u) acc[h][u] *= corr;
                m[h] = mn;
            }
            __syncwarp();
            for (int j = 0; j < kTile; ++j) {
                const uint2 u = *reinterpret_cast<const uint2*>(&sm.v[w][j][lane * 2]);
                const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
#pragma unroll
                for (int h = 0; h < kGroup; ++h) {
                    const float pj = __shfl_sync(0xffffffffu, pr[h], j);
                    acc[h][0] = fmaf(pj, v01.x, acc[h][0]);
                    acc[h][1] = fmaf(pj, v01.y, acc[h][1]);
                    acc[h][2] = fmaf(pj, v23.x, acc[h][2]);
                    acc[h][3] = fmaf(pj, v23.y, acc[h][3]);
                }
            }
            __syncwarp();
        }
        // the four warps' parts of this slice, merged in warp order
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
            if (lane == 0) {
                sm.m[w][h] = m[h];
                sm.l[w][h] = l[h];
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) sm.acc[w][h][lane * 4 + u] = acc[h][u];
        }
        __syncthreads();
        for (int i = threadIdx.x; i < kGroup * kHeadDim; i += blockDim.x) {
            const int h = i / kHeadDim, d = i % kHeadDim;
            float mm = -INFINITY;
            for (int ww = 0; ww < kWarps; ++ww) mm = fmaxf(mm, sm.m[ww][h]);
            float ll = 0.f, aa = 0.f;
            for (int ww = 0; ww < kWarps; ++ww) {
                if (sm.m[ww][h] == -INFINITY) continue;
                const float f = expf(sm.m[ww][h] - mm);
                ll = fmaf(sm.l[ww][h], f, ll);
                aa = fmaf(sm.acc[ww][h][d], f, aa);
            }
            fs.pacc[h][d] = aa;
            if (d == 0) {
                fs.pm[h] = mm;
                fs.pl[h] = ll;
            }
        }
    }
    // the slices' shared memory to the merging blocks: a release and an acquire of shared memory only (a cluster-wide
    // release of every state space is a GPU-scope fence that waits for the cache and ring stores; no block of the cluster
    // reads those)
    asm volatile("fence.release.sync_restrict::shared::cta.cluster;\n\tbarrier.cluster.arrive.relaxed.aligned;\n\t"
                 "barrier.cluster.wait.aligned;\n\tfence.acquire.sync_restrict::shared::cluster.cluster;" ::: "memory");
    if (s < kGroup) {   // head g * 3 + s: the row's slices merged with the sink, gated, rounded to q8_1 (a warp a block of 32)
        const int h = s, d = threadIdx.x;
        cg::cluster_group cluster = cg::this_cluster();
        // every slice's maximum, sum and value read at once, then merged in slice order
        float pm[kClusterSplits], pl[kClusterSplits], pv[kClusterSplits];
#pragma unroll
        for (int q = 0; q < kClusterSplits; ++q)
            if (q < splits) {
                const FusedSmem<ROWS>* part = cluster.map_shared_rank(&fs, q);
                pm[q] = part->pm[h];
                pl[q] = part->pl[h];
                pv[q] = part->pacc[h][d];
            }
        float mm = sink;
#pragma unroll
        for (int q = 0; q < kClusterSplits; ++q)
            if (q < splits) mm = fmaxf(mm, pm[q]);
        float ll = expf(sink - mm), aa = 0.f;
#pragma unroll
        for (int q = 0; q < kClusterSplits; ++q)
            if (q < splits) {
                const float f = expf(pm[q] - mm);
                ll = fmaf(pl[q], f, ll);
                aa = fmaf(pv[q], f, aa);
            }
        float o = aa / ll;
        const int c = (g * kGroup + h) * kHeadDim + d;
        if (a.gate) o *= 1.f / (1.f + expf(-gate));
        const float amax = warp_max(fabsf(o));
        const float sum = warp_sum(o);
        const float dq = bk::q8_1_finite(amax / 127.0f);
        Q81& b = reinterpret_cast<Q81*>(a.q8)[(size_t) r * (kHeads * kHeadDim / 32) + c / 32];
        b.qs[c % 32] = bk::q8_1_quant(o, dq, amax);
        if ((c & 31) == 0) b.ds = bk::q8_1_ds(dq, sum);
    }
    // no block leaves while the merging blocks still read its slice: an arrival without release semantics (a release
    // here is a GPU-scope fence that waits for the q8_1 stores to be acknowledged); the merging blocks' remote loads
    // are complete, their values are in the stores above
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.aligned;" ::: "memory");
}
#endif

int launch_splits(int64_t max_keys, bool short_span = false, int window = 0, int long_splits = 64) {
#if defined(__HIP_PLATFORM_AMD__)
    // Monotonically non-decreasing upper bound on a single row's aligned splits (bhi - blo) for any n <= max_keys,
    // matching hip_aligned_span_of(n, window, short_span, long_splits).
    if (max_keys <= 0) return 1;
    const int max_s = hip_max_splits_for(max_keys, window, long_splits);
    if (short_span) {
        if (max_keys <= 240) return (int) ((max_keys + 30) / 16);
        if (max_keys <= 512) return (int) std::max<int64_t>(16, (max_keys + 62) / 32);
        if (max_keys <= 4032) return (int) std::min<int64_t>(max_s, std::max<int64_t>(17, (max_keys + 63) / 64 + 1));
        return max_s;
    }
    if (max_keys <= 4032) return (int) std::min<int64_t>(max_s, std::max<int64_t>(1, (max_keys + 63) / 64 + 1));
    return max_s;
#else
    (void) short_span;
    (void) window;
    (void) long_splits;
    return (int) std::min<int64_t>(kMaxSplits, std::max<int64_t>(1, (max_keys + kUnit - 1) / kUnit));
#endif
}

#if defined(__HIP_PLATFORM_AMD__)
int attn_fuse_combine_mode() {
    static const int v = [] {
        if (const char* e = std::getenv("BASALT_ATTN_FUSE_COMBINE")) {
            char* end = nullptr;
            const long m = std::strtol(e, &end, 10);
            if (end != e && *end == '\0' && m >= 0 && m <= 5) return (int) m;
        }
        return 2;
    }();
    return v;
}

bool attn_short_span_enabled() {
    static const bool v = [] {
        const char* e = std::getenv("BASALT_ATTN_SHORT_SPAN");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return v;
}

bool attn_helper_combine_enabled() {
    static const bool v = [] {
        const char* e = std::getenv("BASALT_ATTN_HELPER_COMBINE");
#if defined(__HIP_PLATFORM_AMD__)
        return !(e && e[0] == '0' && e[1] == '\0');
#else
        return (e && e[0] == '1' && e[1] == '\0');
#endif
    }();
    return v;
}

bool attn_long_opt_enabled() {
    static const bool v = [] {
        const char* e = std::getenv("BASALT_ATTN_LONG_OPT");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return v;
}

int attn_long_splits_limit() {
    static const int v = [] {
        if (const char* e = std::getenv("BASALT_ATTN_LONG_SPLITS")) {
            char* end = nullptr;
            const long m = std::strtol(e, &end, 10);
            if (end != e && *end == '\0' && m >= 64 && m <= kMaxSplits) return (int) m;
        }
        return 128;
    }();
    return v;
}

int attn_fp8_wmma_mode() {
    static const int v = [] {
        if (const char* e = std::getenv("BASALT_ATTN_FP8_WMMA")) {
            if (e[0] == '1' && e[1] == '\0') return 1;
        }
        return 0;
    }();
    return v;
}

bool attn_nt_enabled() {
    static const bool v = [] {
        const char* e = std::getenv("BASALT_ATTN_NT");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    return v;
}

int attn_long_256t_enabled() {
    static const int v = [] {
        const char* e = std::getenv("BASALT_ATTN_LONG_256T");
        if (!e) return -1;
        if (e[0] == '0' && e[1] == '\0') return 0;
        return 1;
    }();
    return v;
}

bool attn_fp8_pv_enabled() {
    static const bool v = [] {
        const char* e = std::getenv("BASALT_ATTN_FP8_PV");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    return v;
}

struct HipAttnResidency {
    bool init = false;
    int resident[2][2] = {};         // [fp8][mtiles - 1]
    int batch_resident[2][2] = {};   // [fp8][mtiles - 1]
};

HipAttnResidency& hip_attn_residency(int dev) {
    static HipAttnResidency cache[16];
    return cache[dev];
}

int hip_grid_splits(int64_t max_keys, int window, int rows, int z_scr, bool short_span, int long_splits) {
    if (window == 0) {
        // Full attention starts at lo = 0 (blo = 0), so no unaligned-start extra split CTA is needed.
        if (max_keys <= 0) return 1;
        const int max_s = hip_max_splits_for(max_keys, 0, long_splits);
        if (short_span) {
            if (max_keys <= 240) return (int) ((max_keys + 15) / 16);
            if (max_keys <= 512) return (int) std::max<int64_t>(15, (max_keys + 31) / 32);
            if (max_keys <= 4096) return (int) std::max<int64_t>(16, (max_keys + 63) / 64);
            return max_s;
        }
        if (max_keys <= 4096) return (int) std::max<int64_t>(1, (max_keys + 63) / 64);
        return max_s;
    }
    return std::min<int>(64, z_scr + (rows > 1 ? 1 : 0));
}
#endif

}  // namespace

size_t attention_decode_scratch(int rows, int64_t max_keys, int kv_heads) {
#if defined(__HIP_PLATFORM_AMD__)
    // Always size for kMaxSplits on HIP so power-of-2 bucketed max_keys (e.g. 16384 for ctx=8320) can never
    // overflow att_scr_ (~3.2 MiB on TP2, ~6.4 MiB on 1-GPU for kMaxRows=8).
    (void) max_keys;
    const size_t slots = (size_t) rows * (size_t) (kv_heads * kGroup) * (size_t) kMaxSplits;
#else
    const size_t slots = (size_t) rows * (size_t) (kv_heads * kGroup) * (size_t) launch_splits(max_keys);
#endif
    return slots * (2 + kHeadDim) * sizeof(float);
}

void attention_decode_init_device() {
#if defined(__HIP_PLATFORM_AMD__)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    if (dev < 0 || dev >= 16) return;
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    HipAttnResidency& r = hip_attn_residency(dev);
    if (r.init) return;
    int mp = 0;
    if (cudaDeviceGetAttribute(&mp, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || mp <= 0) {
        (void) cudaGetLastError();
        r.init = true;
        return;
    }
    const void* fns[2][2] = {
        {reinterpret_cast<const void*>(attn_wmma_hip_kernel<false, 1, true>),
         reinterpret_cast<const void*>(attn_wmma_hip_kernel<false, 2, true>)},
        {reinterpret_cast<const void*>(attn_wmma_hip_kernel<true, 1, true>),
         reinterpret_cast<const void*>(attn_wmma_hip_kernel<true, 2, true>)},
    };
    const void* batch_fns[2][2] = {
        {reinterpret_cast<const void*>(attn_wmma_batch_hip_kernel<false, 1>),
         reinterpret_cast<const void*>(attn_wmma_batch_hip_kernel<false, 2>)},
        {reinterpret_cast<const void*>(attn_wmma_batch_hip_kernel<true, 1>),
         reinterpret_cast<const void*>(attn_wmma_batch_hip_kernel<true, 2>)},
    };
    for (int fp8 = 0; fp8 < 2; ++fp8) {
        for (int mt = 0; mt < 2; ++mt) {
            int blks = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, fns[fp8][mt], 128, 0) == cudaSuccess && blks > 0) {
                r.resident[fp8][mt] = blks * mp;
            } else {
                (void) cudaGetLastError();
                r.resident[fp8][mt] = 0;
            }
            int bblks = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bblks, batch_fns[fp8][mt], 128, 0) == cudaSuccess &&
                bblks > 0) {
                r.batch_resident[fp8][mt] = bblks * mp;
            } else {
                (void) cudaGetLastError();
                r.batch_resident[fp8][mt] = 0;
            }
        }
    }
    r.init = true;
#else
    static bool attr[8] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 8 && !attr[dev]) {
        cudaFuncSetAttribute(attn_split_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem));
        cudaFuncSetAttribute(attn_split_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem));
        attr[dev] = true;
    }
#endif
}

void attention_decode(const AttnArgs& a, int rows, int64_t max_keys, void* scratch, float* out, void* stream) {
    if (rows <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
#if defined(__HIP_PLATFORM_AMD__)
    const bool short_span = attn_short_span_enabled();
    const bool long_opt = attn_long_opt_enabled();
    const int long_splits = attn_long_splits_limit();
    const int z = launch_splits(max_keys, short_span, a.window, long_splits);
#else
    const int z = launch_splits(max_keys);
#endif
    const int nh = a.kv_heads * kGroup;
    float* part_ml = static_cast<float*>(scratch);
    float* part_acc = part_ml + (size_t) rows * nh * z * 2;
    attention_decode_init_device();
#if defined(__HIP_PLATFORM_AMD__)
    CombineAttnArgsHip ca{};
    ca.sink = a.sink;
    ca.pos = a.pos;
    ca.gate = a.gate;
    ca.q8 = a.q8;
    ca.out = out;
    ca.gate_ld = (int32_t) a.gate_ld;
    ca.window = a.window;
    ca.kv_heads = a.kv_heads;
    ca.short_span = short_span ? 1 : 0;
    ca.long_splits = long_splits;
    const bool helper_combine = attn_helper_combine_enabled();
    const int fuse_mode = attn_fuse_combine_mode();
    uint32_t cap_mul = 0u, cap_sh = 0u;
    prepare_fastdiv_u32((uint32_t) a.cap, cap_mul, cap_sh);
    const bool want_fuse = (fuse_mode == 1) ||
                           (fuse_mode == 2 && max_keys <= 2048) ||
                           (fuse_mode == 3 && (rows <= 5 || max_keys >= 1024)) ||
                           (fuse_mode == 4 && rows <= 5) ||
                           (fuse_mode == 5 && (rows <= 5 || max_keys == 1024));

    if (want_fuse && rows <= 8 && a.kv_heads > 0 && a.kv_heads <= kKvHeads) {
        const int z_grid = hip_grid_splits(max_keys, a.window, rows, z, short_span, long_splits);
        const int min_z_fuse = std::min(rows * kGroup, 8);
        if (!(z_grid < min_z_fuse && max_keys > 64)) {
            const int mt_idx = (rows <= 5) ? 0 : 1;
            int dev = 0;
            int resident = 0;
            if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16) {
                resident = hip_attn_residency(dev).resident[a.fp8 ? 1 : 0][mt_idx];
            } else {
                (void) cudaGetLastError();
            }
            int z_launch = z_grid;
            if (helper_combine && z_grid > 1 && z_grid < rows * kGroup) {
                const int want_z = std::min(kMaxSplits, rows * kGroup);
                if (resident >= a.kv_heads * want_z) z_launch = want_z;
            }
            if (resident >= a.kv_heads * z_launch && z_launch <= 64) {
                DecodeAttnArgsHip sub{};
                sub.q = a.q;
                sub.r = a.r;
                sub.rel_table = a.rel_table;
                sub.pos = a.pos;
                sub.k_cache = a.k_cache;
                sub.v_cache = a.v_cache;
                sub.scale = a.scale;
                sub.cap = (int32_t) a.cap;
                sub.cap_mul = cap_mul;
                sub.cap_sh = cap_sh;
                sub.window = a.window;
                sub.kv_heads = a.kv_heads;
                sub.long_splits = long_splits;
                const uint32_t packed_dims = (uint32_t) rows | ((uint32_t) z << 8) | ((uint32_t) z_launch << 16) |
                                             (short_span ? (1u << 24) : 0u) | (helper_combine ? (1u << 25) : 0u) |
                                             (long_opt ? (1u << 26) : 0u);
                const dim3 grid((unsigned) a.kv_heads, (unsigned) z_launch);
                if (a.fp8) {
                    if (rows <= 5) bk::launch_pdl(attn_wmma_hip_kernel<true, 1, true>, grid, dim3(128), 0, s, sub, ca, packed_dims, part_ml, part_acc);
                    else           bk::launch_pdl(attn_wmma_hip_kernel<true, 2, true>, grid, dim3(128), 0, s, sub, ca, packed_dims, part_ml, part_acc);
                } else {
                    if (rows <= 5) bk::launch_pdl(attn_wmma_hip_kernel<false, 1, true>, grid, dim3(128), 0, s, sub, ca, packed_dims, part_ml, part_acc);
                    else           bk::launch_pdl(attn_wmma_hip_kernel<false, 2, true>, grid, dim3(128), 0, s, sub, ca, packed_dims, part_ml, part_acc);
                }
                check("attention_decode/fused");
                return;
            }
        }
    }

    const int fp8_wmma_mode = attn_fp8_wmma_mode();
    const bool use_fp8_wmma = a.fp8 && long_opt && (fp8_wmma_mode == 1);
    const bool use_fp8_pv = use_fp8_wmma && attn_fp8_pv_enabled();
    const bool use_nt_load = attn_nt_enabled();
    const int long_256t_mode = attn_long_256t_enabled();
    const bool use_long_256t = long_opt && !use_fp8_wmma &&
                               (long_256t_mode > 0 || (long_256t_mode < 0 && !a.fp8)) &&
                               (a.window == 0) && (a.cap >= 32768) && (max_keys >= 32768) && (max_keys <= a.cap);
    for (int r0 = 0; r0 < rows; r0 += 8) {
        const int chunk = std::min(8, rows - r0);
        const int z_grid = hip_grid_splits(max_keys, a.window, chunk, z, short_span, long_splits);
        DecodeAttnArgsHip sub{};
        sub.q = a.q + (size_t) r0 * nh * kHeadDim;
        sub.r = a.r + (size_t) r0 * nh * kRel;
        sub.rel_table = a.rel_table;
        sub.pos = a.pos + r0;
        sub.k_cache = a.k_cache;
        sub.v_cache = a.v_cache;
        sub.scale = a.scale;
        sub.cap = (int32_t) a.cap;
        sub.cap_mul = cap_mul;
        sub.cap_sh = cap_sh;
        sub.window = a.window;
        sub.kv_heads = a.kv_heads;
        sub.long_splits = long_splits;
        float* ml_sub = part_ml + (size_t) r0 * nh * z * 2;
        float* acc_sub = part_acc + (size_t) r0 * nh * z * kHeadDim;
        const uint32_t packed_dims = (uint32_t) chunk | ((uint32_t) (z & 0xff) << 8) |
                                     ((uint32_t) (z_grid & 0xff) << 16) |
                                     (short_span ? (1u << 24) : 0u) | (long_opt ? (1u << 26) : 0u) |
                                     (((uint32_t) z & 0x100u) ? (1u << 27) : 0u) |
                                     (((uint32_t) z_grid & 0x100u) ? (1u << 28) : 0u) |
                                     (use_fp8_wmma ? (1u << 29) : 0u) |
                                     (use_fp8_pv ? (1u << 30) : 0u) |
                                     (use_nt_load ? (1u << 31) : 0u);
        const dim3 grid((unsigned) a.kv_heads, (unsigned) z_grid);
        if (use_long_256t) {
            if (a.fp8) {
                if (use_nt_load) {
                    if (chunk <= 5) bk::launch_pdl(attn_wmma_long256_hip_kernel<true, 1, true>, grid, dim3(256), 0, s, sub, packed_dims, ml_sub, acc_sub);
                    else            bk::launch_pdl(attn_wmma_long256_hip_kernel<true, 2, true>, grid, dim3(256), 0, s, sub, packed_dims, ml_sub, acc_sub);
                } else {
                    if (chunk <= 5) bk::launch_pdl(attn_wmma_long256_hip_kernel<true, 1, false>, grid, dim3(256), 0, s, sub, packed_dims, ml_sub, acc_sub);
                    else            bk::launch_pdl(attn_wmma_long256_hip_kernel<true, 2, false>, grid, dim3(256), 0, s, sub, packed_dims, ml_sub, acc_sub);
                }
            } else {
                if (use_nt_load) {
                    if (chunk <= 5) bk::launch_pdl(attn_wmma_long256_hip_kernel<false, 1, true>, grid, dim3(256), 0, s, sub, packed_dims, ml_sub, acc_sub);
                    else            bk::launch_pdl(attn_wmma_long256_hip_kernel<false, 2, true>, grid, dim3(256), 0, s, sub, packed_dims, ml_sub, acc_sub);
                } else {
                    if (chunk <= 5) bk::launch_pdl(attn_wmma_long256_hip_kernel<false, 1, false>, grid, dim3(256), 0, s, sub, packed_dims, ml_sub, acc_sub);
                    else            bk::launch_pdl(attn_wmma_long256_hip_kernel<false, 2, false>, grid, dim3(256), 0, s, sub, packed_dims, ml_sub, acc_sub);
                }
            }
        } else if (a.fp8) {
            if (use_fp8_pv) {
                if (chunk <= 5) bk::launch_pdl(attn_wmma_hip_kernel<true, 1, false, true, true>, grid, dim3(128), 0, s, sub, ca, packed_dims, ml_sub, acc_sub);
                else            bk::launch_pdl(attn_wmma_hip_kernel<true, 2, false, true, true>, grid, dim3(128), 0, s, sub, ca, packed_dims, ml_sub, acc_sub);
            } else if (use_fp8_wmma) {
                if (chunk <= 5) bk::launch_pdl(attn_wmma_hip_kernel<true, 1, false, true, false>, grid, dim3(128), 0, s, sub, ca, packed_dims, ml_sub, acc_sub);
                else            bk::launch_pdl(attn_wmma_hip_kernel<true, 2, false, true, false>, grid, dim3(128), 0, s, sub, ca, packed_dims, ml_sub, acc_sub);
            } else {
                if (chunk <= 5) bk::launch_pdl(attn_wmma_hip_kernel<true, 1, false, false, false>, grid, dim3(128), 0, s, sub, ca, packed_dims, ml_sub, acc_sub);
                else            bk::launch_pdl(attn_wmma_hip_kernel<true, 2, false, false, false>, grid, dim3(128), 0, s, sub, ca, packed_dims, ml_sub, acc_sub);
            }
        } else {
            if (chunk <= 5) bk::launch_pdl(attn_wmma_hip_kernel<false, 1, false>, grid, dim3(128), 0, s, sub, ca, packed_dims, ml_sub, acc_sub);
            else            bk::launch_pdl(attn_wmma_hip_kernel<false, 2, false>, grid, dim3(128), 0, s, sub, ca, packed_dims, ml_sub, acc_sub);
        }
    }
    check("attention_decode");
    bk::launch_pdl(attn_combine_hip_kernel, dim3((unsigned) rows, (unsigned) nh), dim3(kHeadDim), 0, s, ca, z, (const float*) part_ml, (const float*) part_acc);
    check("attention_decode/combine");
#else
    {
        const dim3 grid((unsigned) rows, (unsigned) a.kv_heads, (unsigned) z);
        if (a.fp8) bk::launch_pdl(attn_split_kernel<true>, grid, dim3(kWarps * 32), sizeof(Smem), s, a, z, part_ml, part_acc);
        else bk::launch_pdl(attn_split_kernel<false>, grid, dim3(kWarps * 32), sizeof(Smem), s, a, z, part_ml, part_acc);
    }
    check("attention_decode");
    bk::launch_pdl(attn_combine_kernel, dim3((unsigned) rows, (unsigned) nh), dim3(kHeadDim), 0, s, a, z, (const float*) part_ml, (const float*) part_acc, out);
    check("attention_decode/combine");
#endif
}

#if defined(BASALT_HIP)
void attention_decode_batch(const BatchAttnArgs& ba, int total_rows, void* scratch, float* out, void* stream) {
    if (total_rows <= 0 || ba.n_slots <= 0) return;
    int max_slot_rows = 0;
    int64_t max_keys_all = 0;
    for (int s = 0; s < ba.n_slots; ++s) {
        max_slot_rows = std::max(max_slot_rows, (int) ba.slot_rows[s]);
        max_keys_all = std::max(max_keys_all, ba.max_keys[s]);
    }
    const bool short_span = attn_short_span_enabled();
    const bool long_opt = attn_long_opt_enabled();
    const int long_splits = attn_long_splits_limit();
    const bool helper_combine = attn_helper_combine_enabled();
    const int fuse_mode = attn_fuse_combine_mode();
    const int nh = ba.base.kv_heads * kGroup;
    attention_decode_init_device();

    if (ba.n_slots >= 1 && ba.n_slots <= kDecodeRows &&
        max_slot_rows >= 1 && max_slot_rows <= 8 &&
        ba.base.kv_heads > 0 && ba.base.kv_heads <= kKvHeads) {
        const int64_t mk = std::max<int64_t>(1, max_keys_all);
        const int z_scr = launch_splits(mk, short_span, ba.base.window, long_splits);
        const int z_grid = hip_grid_splits(mk, ba.base.window, max_slot_rows, z_scr, short_span, long_splits);
        int z_launch = z_grid;
        bool use_fused = false;
        if (fuse_mode != 0 && max_keys_all <= 2048) {
            const int mt_idx = (max_slot_rows <= 5) ? 0 : 1;
            int dev = 0, resident = 0;
            if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16) {
                resident = hip_attn_residency(dev).batch_resident[ba.base.fp8 ? 1 : 0][mt_idx];
            } else {
                (void) cudaGetLastError();
            }
            if (helper_combine && z_grid > 1 && z_grid < max_slot_rows * kGroup) {
                const int want_z = std::min(kMaxSplits, max_slot_rows * kGroup);
                if (want_z <= 64 && resident >= ba.n_slots * ba.base.kv_heads * want_z) z_launch = want_z;
            }
            use_fused = (z_launch <= 64 && resident >= ba.n_slots * ba.base.kv_heads * z_launch);
        }
        const bool use_2kernel = !use_fused && ba.n_slots >= 2 && max_keys_all < 32768 && z_scr <= kMaxSplits;
        if (use_fused || use_2kernel) {
            BatchAttnArgsHip bh{};
            bh.base.q = ba.base.q;
            bh.base.r = ba.base.r;
            bh.base.rel_table = ba.base.rel_table;
            bh.base.pos = ba.base.pos;
            bh.base.scale = ba.base.scale;
            bh.base.window = ba.base.window;
            bh.base.kv_heads = ba.base.kv_heads;
            bh.base.long_splits = long_splits;

            bh.ca_base.sink = ba.base.sink;
            bh.ca_base.pos = ba.base.pos;
            bh.ca_base.gate = ba.base.gate;
            bh.ca_base.q8 = ba.base.q8;
            bh.ca_base.out = out;
            bh.ca_base.gate_ld = (int32_t) ba.base.gate_ld;
            bh.ca_base.window = ba.base.window;
            bh.ca_base.kv_heads = ba.base.kv_heads;
            bh.ca_base.short_span = short_span ? 1 : 0;
            bh.ca_base.long_splits = long_splits;

            for (int s = 0; s < ba.n_slots; ++s) {
                bh.k_cache[s] = ba.k_cache[s];
                bh.v_cache[s] = ba.v_cache[s];
                bh.cap[s] = (int32_t) ba.cap[s];
                uint32_t cm = 0u, cs = 0u;
                prepare_fastdiv_u32((uint32_t) ba.cap[s], cm, cs);
                bh.cap_mul[s] = cm;
                bh.slot_meta[s] = (uint32_t) ba.slot_off[s] | ((uint32_t) ba.slot_rows[s] << 8) | ((cs & 0xffu) << 16);
            }

            float* part_ml = static_cast<float*>(scratch);
            float* part_acc = part_ml + (size_t) total_rows * nh * z_scr * 2;
            cudaStream_t st = (cudaStream_t) stream;
            if (use_fused) {
                const uint32_t packed_base = ((uint32_t) z_scr << 8) | ((uint32_t) z_launch << 16) |
                                             (short_span ? (1u << 24) : 0u) | (helper_combine ? (1u << 25) : 0u) |
                                             (long_opt ? (1u << 26) : 0u);
                const dim3 grid((unsigned) ba.base.kv_heads, (unsigned) z_launch, (unsigned) ba.n_slots);
                if (ba.base.fp8) {
                    if (max_slot_rows <= 5) bk::launch_pdl(attn_wmma_batch_hip_kernel<true, 1, true>, grid, dim3(128), 0, st, bh, packed_base, part_ml, part_acc);
                    else                    bk::launch_pdl(attn_wmma_batch_hip_kernel<true, 2, true>, grid, dim3(128), 0, st, bh, packed_base, part_ml, part_acc);
                } else {
                    if (max_slot_rows <= 5) bk::launch_pdl(attn_wmma_batch_hip_kernel<false, 1, true>, grid, dim3(128), 0, st, bh, packed_base, part_ml, part_acc);
                    else                    bk::launch_pdl(attn_wmma_batch_hip_kernel<false, 2, true>, grid, dim3(128), 0, st, bh, packed_base, part_ml, part_acc);
                }
                check("attention_decode_batch/fused");
            } else {
                const uint32_t packed_base = (((uint32_t) z_scr & 0xffu) << 8) |
                                             (((uint32_t) z_grid & 0xffu) << 16) |
                                             (short_span ? (1u << 24) : 0u) | (long_opt ? (1u << 26) : 0u) |
                                             (((uint32_t) z_scr & 0x100u) ? (1u << 27) : 0u) |
                                             (((uint32_t) z_grid & 0x100u) ? (1u << 28) : 0u);
                const dim3 grid((unsigned) ba.base.kv_heads, (unsigned) z_grid, (unsigned) ba.n_slots);
                if (ba.base.fp8) {
                    if (max_slot_rows <= 5) bk::launch_pdl(attn_wmma_batch_hip_kernel<true, 1, false>, grid, dim3(128), 0, st, bh, packed_base, part_ml, part_acc);
                    else                    bk::launch_pdl(attn_wmma_batch_hip_kernel<true, 2, false>, grid, dim3(128), 0, st, bh, packed_base, part_ml, part_acc);
                } else {
                    if (max_slot_rows <= 5) bk::launch_pdl(attn_wmma_batch_hip_kernel<false, 1, false>, grid, dim3(128), 0, st, bh, packed_base, part_ml, part_acc);
                    else                    bk::launch_pdl(attn_wmma_batch_hip_kernel<false, 2, false>, grid, dim3(128), 0, st, bh, packed_base, part_ml, part_acc);
                }
                check("attention_decode_batch");
                bk::launch_pdl(attn_combine_hip_kernel, dim3((unsigned) total_rows, (unsigned) nh), dim3(kHeadDim), 0, st,
                               bh.ca_base, z_scr, (const float*) part_ml, (const float*) part_acc);
                check("attention_decode_batch/combine");
            }
            return;
        }
    }

    const size_t q8_stride = (size_t) nh * kHeadDim / 32 * 36;
    for (int s = 0; s < ba.n_slots; ++s) {
        const int rows_s = (int) ba.slot_rows[s];
        if (rows_s <= 0) continue;
        const int off = (int) ba.slot_off[s];
        AttnArgs aai = ba.base;
        aai.q = ba.base.q + (size_t) off * nh * kHeadDim;
        aai.r = ba.base.r + (size_t) off * nh * kRel;
        aai.sink = ba.base.sink + (size_t) off * nh;
        aai.pos = ba.base.pos + off;
        aai.k_cache = ba.k_cache[s];
        aai.v_cache = ba.v_cache[s];
        aai.cap = ba.cap[s];
        aai.gate = ba.base.gate ? (ba.base.gate + (size_t) off * ba.base.gate_ld) : nullptr;
        aai.q8 = ba.base.q8 ? (static_cast<uint8_t*>(ba.base.q8) + (size_t) off * q8_stride) : nullptr;
        float* out_s = out ? (out + (size_t) off * nh * kHeadDim) : nullptr;
        attention_decode(aai, rows_s, ba.max_keys[s], scratch, out_s, stream);
    }
}
#endif

#if !defined(__HIP_PLATFORM_AMD__)
int attention_decode_int8_slices() { return mma_device(opt_in_device()).slices; }

void attention_decode_int8_test_set_slices(int slices) {
    if (slices < kWindowMmaSplits || slices > kMaxSplits) throw std::invalid_argument("inkling2: test slice count out of range");
    MmaDevice& d = probed_device(opt_in_device());
    d.slices = slices;
    check_mma_probe(cudaMemcpyToSymbol(c_slices, &d.slices, sizeof(int)));
}
#endif

void attention_window(const AttnPrep& pa, const AttnArgs& a, int rows, int64_t max_keys, void* scratch, void* stream) {
    if (rows <= 0) return;
#if defined(__HIP_PLATFORM_AMD__)
    // Keep prepare (rows*kv_heads parallel CTAs), WMMA split attention, and parallel combine (rows*nh CTAs) separate
    // on gfx1201 (no cluster DSM), avoiding multi-row serialization and redundant split prep.
    decode_prepare(pa, rows, stream);
    attention_decode(a, rows, max_keys, scratch, nullptr, stream);
    return;
#else
    if (rows > kFusedRows || launch_splits(max_keys) > kClusterSplits || a.q8 == nullptr) {
        decode_prepare(pa, rows, stream);
        attention_decode(a, rows, max_keys, scratch, nullptr, stream);
        return;
    }
    // 1-2 rows, a block an SM: each block asks for more than half of an SM's shared memory (it uses sizeof(FusedSmem)), so
    // a cluster's blocks spread over as many SMs instead of sharing them two by two through the preparation and the tile,
    // while the products' small blocks still fit beside one; 3 rows, two blocks an SM, so the 3 x 8 x 8 blocks take one wave
    static size_t smem = 0;
    if (!smem) {
        int dev = 0, per_sm = 0, reserved = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
        cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, dev);
        smem = std::max(sizeof(FusedSmem<2>), (size_t) std::max(0, per_sm / 2 - reserved + 128));
        cudaFuncSetAttribute(attn_fused_kernel<false, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        cudaFuncSetAttribute(attn_fused_kernel<true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        cudaFuncSetAttribute(attn_fused_kernel<false, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(FusedSmem<3>));
        cudaFuncSetAttribute(attn_fused_kernel<true, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(FusedSmem<3>));
    }
    const dim3 grid((unsigned) rows, kKvHeads, kClusterSplits);
    cudaStream_t s = (cudaStream_t) stream;
    if (rows <= 2) {
        if (a.fp8) bk::launch_pdl(attn_fused_kernel<true, 2>, grid, dim3(kWarps * 32), smem, s, pa, a);
        else bk::launch_pdl(attn_fused_kernel<false, 2>, grid, dim3(kWarps * 32), smem, s, pa, a);
    } else {
        if (a.fp8) bk::launch_pdl(attn_fused_kernel<true, 3>, grid, dim3(kWarps * 32), sizeof(FusedSmem<3>), s, pa, a);
        else bk::launch_pdl(attn_fused_kernel<false, 3>, grid, dim3(kWarps * 32), sizeof(FusedSmem<3>), s, pa, a);
    }
    check("attention_window");
#endif
}

}  // namespace basalt::models::inkling2
