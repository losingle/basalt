// src/models/inkling2/kernels/dspark.cu - the DSpark drafter's own kernels (basalt/models/inkling2/dspark_kernels.hpp).
#include "basalt/models/inkling2/dspark_kernels.hpp"

#include "basalt/kernels/head_proxy.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>

namespace basalt::models::inkling2 {
namespace {

namespace px = basalt::kernels::px;
using basalt::kernels::launch_pdl;
using basalt::kernels::pdl_launch_dependents;
using basalt::kernels::pdl_wait;

constexpr int kThreads = 256;
constexpr int kPer = kWidth / kThreads;   // 9
constexpr int kQ8Block = 34;              // ggml's block_q8_0: an fp16 scale, then 32 codes
constexpr int kQ8Row = kWidth / 32 * kQ8Block;
static_assert(kWidth % kThreads == 0, "the width splits evenly over a block");

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("inkling2 dspark ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float bf16f(uint16_t u) { return __uint_as_float((uint32_t) u << 16); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) {
#if defined(__HIP_PLATFORM_AMD__)
        v += __shfl_xor(v, m);
#else
        v += __shfl_xor_sync(0xffffffffu, v, m);
#endif
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) {
#if defined(__HIP_PLATFORM_AMD__)
        v = fmaxf(v, __shfl_xor(v, m));
#else
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
#endif
    }
    return v;
}

__device__ __forceinline__ void lds_barrier() {
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__))
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait 0xffff" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void ds_spin_backoff() {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_sleep 1" ::: "memory");
#elif defined(__HIP_PLATFORM_AMD__)
    __builtin_amdgcn_s_sleep(1);
#endif
}

// The sum of one value per thread over a block of kThreads, in a fixed order; every thread gets it.
__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) red[w] = v;
    lds_barrier();
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < kThreads / 32; ++j) s += red[j];
    lds_barrier();
    return s;
}

// ---- the mixes of the target's features -------------------------------------------------------------------------------

// Row r's mix j.
__device__ __forceinline__ void mix_stage(int r, int j, const DsTapPtrs& taps, const DsMixArgs& a,
                                          float* __restrict__ out, int64_t out_stride, const int32_t* __restrict__ pos,
                                          float* __restrict__ fr, int fr_cap, int32_t* __restrict__ pos3, float* red) {
    float al[kDsTargets];
#pragma unroll
    for (int k = 0; k < kDsTargets; ++k) al[k] = a.alpha[j * kDsTargets + k];
    float v[kPer];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = threadIdx.x + i * kThreads;
        float m = 0.f;
#pragma unroll
        for (int k = 0; k < kDsTargets; ++k) m += al[k] * taps.p[k][(int64_t) r * kWidth + c];
        v[i] = m;
        ss += m * m;
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float) kWidth + a.eps);
    const int32_t p = pos[r];
    float* dst = j < kDsMixes - 1 ? out + j * out_stride + (int64_t) r * kWidth : fr + (int64_t) (p % fr_cap) * kWidth;
    const float* w = a.norm[j];
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = threadIdx.x + i * kThreads;
        dst[c] = v[i] * inv * w[c];
    }
    if (pos3 && j == 0 && threadIdx.x < 3) pos3[r * 3 + threadIdx.x] = p;
}

__global__ void __launch_bounds__(kThreads) mix_kernel(DsTapPtrs taps, DsMixArgs a,
                                                       float* __restrict__ out, int64_t out_stride,
                                                       const int32_t* __restrict__ pos, float* __restrict__ fr, int fr_cap,
                                                       int32_t* __restrict__ pos3) {
    if ((int) blockIdx.y == kDsMixes - 1 && (int) blockIdx.x + fr_cap < (int) gridDim.x) return;
    __shared__ float red[kThreads / 32];
    mix_stage((int) blockIdx.x, (int) blockIdx.y, taps, a, out, out_stride, pos, fr, fr_cap, pos3, red);
}

struct DsRopeFreq {
    float inv_freq[kHeadDim / 2];
};

__device__ __forceinline__ float block_sum_128(float v, float* red) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) red[w] = v;
    lds_barrier();
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) s += red[j];
    lds_barrier();
    return s;
}

__device__ __forceinline__ float block_max_128(float v, float* red) {
    v = warp_max(v);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) red[w] = v;
    lds_barrier();
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) m = fmaxf(m, red[j]);
    lds_barrier();
    return m;
}

__device__ __forceinline__ uint8_t ds_cvt_fp8_e4m3(float v) {
    const float vc = fminf(fmaxf(v, -448.0f), 448.0f);
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__))
    return static_cast<uint8_t>(__builtin_amdgcn_cvt_pk_fp8_f32(vc, 0.0f, 0u, false) & 0xFFu);
#else
    __nv_fp8_e4m3 q(vc);
    return *reinterpret_cast<const uint8_t*>(&q);
#endif
}

template <bool FP8, bool HAS_PEER>
__global__ void __launch_bounds__(kHeadDim) dspark_qk_prepare_kernel(DsQkPrepArgs a, DsRopeFreq rf) {
    __shared__ float red[4], red2[4], xs[kHeadDim];
    const int64_t t = blockIdx.x;
    const int j = (int) blockIdx.y, d = (int) threadIdx.x;
    const bool is_q = j < a.n_head;
    const int head = is_q ? j : (j - a.n_head);
    const float x = is_q ? a.q[(t * a.n_head + head) * kHeadDim + d] : a.k[(t * a.n_kv + head) * kHeadDim + d];
    const float inv = rsqrtf(block_sum_128(x * x, red) / (float) kHeadDim + a.eps);
    float y = x * inv * (is_q ? a.q_norm[d] : a.k_norm[d]);
    constexpr int kHalf = kHeadDim / 2;
    xs[d] = y;
    lds_barrier();
    {
        const int i = d < kHalf ? d : (d - kHalf);
        const float ang = (float) a.pos[t * 3] * rf.inv_freq[i];
        float sn, cs;
        sincosf(ang, &sn, &cs);
        y = d < kHalf ? (y * cs - xs[d + kHalf] * sn) : (y * cs + xs[d - kHalf] * sn);
    }
    if (is_q) {
        a.q_out[(t * a.n_head + head) * kHeadDim + d] = y;
        return;
    }
    const int64_t c0 = a.cell0_dev ? (int64_t) *a.cell0_dev : a.cell0;
    const int64_t cell = a.cap > 0 ? (c0 + t) % a.cap : (c0 + t);
    const float vv = a.v[(t * a.n_kv + head) * kHeadDim + d];
    const bool is_peer = HAS_PEER && (head >= a.kv_heads0);
    const int local_nkv = is_peer ? (a.n_kv - a.kv_heads0) : a.kv_heads0;
    const int local_h = is_peer ? (head - a.kv_heads0) : head;
    const int64_t dst_cell = (is_peer && a.peer_local_stage) ? t : cell;
    const int64_t dst_cap = (is_peer && a.peer_local_stage) ? a.T : a.cap;
    const int64_t row = dst_cell * local_nkv + local_h;
    const int64_t at = row * kHeadDim + d;
    if constexpr (!FP8) {
        __half* kdst = static_cast<__half*>(is_peer ? a.k_cache1 : a.k_cache0);
        __half* vdst = static_cast<__half*>(is_peer ? a.v_cache1 : a.v_cache0);
        kdst[at] = __float2half_rn(y);
        vdst[at] = __float2half_rn(vv);
    } else {
        const float ak = block_max_128(fabsf(y), red);
        const float av = block_max_128(fabsf(vv), red2);
        const __half hk = __float2half_rn(ak / 448.0f);
        const __half hv = __float2half_rn(av / 448.0f);
        const float sk = __half2float(hk);
        const float sv = __half2float(hv);
        const float ik = sk > 0.0f ? (1.0f / sk) : 0.0f;
        const float iv = sv > 0.0f ? (1.0f / sv) : 0.0f;
        uint8_t* kdst = static_cast<uint8_t*>(is_peer ? a.k_cache1 : a.k_cache0);
        uint8_t* vdst = static_cast<uint8_t*>(is_peer ? a.v_cache1 : a.v_cache0);
        kdst[at] = ds_cvt_fp8_e4m3(y * ik);
        vdst[at] = ds_cvt_fp8_e4m3(vv * iv);
        if (d == 0) {
            uint16_t* ksc = is_peer ? a.k_scale1 : a.k_scale0;
            uint16_t* vsc = is_peer ? a.v_scale1 : a.v_scale0;
            const int64_t sc_idx = (int64_t) local_h * dst_cap + dst_cell;
            ksc[sc_idx] = __half_as_ushort(hk);
            vsc[sc_idx] = __half_as_ushort(hv);
        }
    }
    if constexpr (HAS_PEER) {
        if (is_peer && !a.peer_local_stage) {
            __syncthreads();
            if (d == 0) __threadfence_system();
        }
    }
}

#if defined(BASALT_HIP)
__global__ void __launch_bounds__(256) dspark_tp2_attn_prep_push_kernel(
    const float* __restrict__ qr_full, const int32_t* __restrict__ pos_d, int rows,
    float* __restrict__ q_lo, float* __restrict__ peer_qr, int32_t* __restrict__ peer_pos,
    uint32_t* __restrict__ seq_d, uint32_t* __restrict__ peer_flag) {
    const int tid = (int) threadIdx.x;
    constexpr int kHalfRow4 = (kHeads / 2) * kHeadDim / 4;   // 12 * 32 = 384 float4s
    constexpr int kFullRow4 = kHeads * kHeadDim / 4;         // 24 * 32 = 768 float4s
    const int total4 = rows * kHalfRow4;
    const float4* src4 = reinterpret_cast<const float4*>(qr_full);
    float4* lo4 = reinterpret_cast<float4*>(q_lo);
    float4* hi4 = reinterpret_cast<float4*>(peer_qr);
    for (int idx = tid; idx < total4; idx += 256) {
        const int r = idx / kHalfRow4;
        const int c = idx - r * kHalfRow4;
        lo4[idx] = src4[r * kFullRow4 + c];
        hi4[idx] = src4[r * kFullRow4 + kHalfRow4 + c];
    }
    if (tid == 0) *peer_pos = *pos_d;
    __syncthreads();
    __threadfence_system();
    if (tid == 0) {
        const int32_t ack = __hip_atomic_load(peer_pos, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        asm volatile("" : : "r"(ack) : "memory");
        const uint32_t s = ++(*seq_d);
        __hip_atomic_store(peer_flag, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ void __launch_bounds__(256) dspark_tp2_attn_wait_gather_kernel(
    uint32_t* __restrict__ seq_d, const uint32_t* __restrict__ my_flag,
    const float* __restrict__ attn_lo, const float* __restrict__ attn_hi_recv,
    float* __restrict__ attn_out, int rows) {
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        const uint32_t s = ++(*seq_d);
        while (__hip_atomic_load(my_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < s) {
            ds_spin_backoff();
        }
    }
    __syncthreads();
    constexpr int kHalfRow4 = (kHeads / 2) * kHeadDim / 4;
    constexpr int kFullRow4 = kHeads * kHeadDim / 4;
    const int total4 = rows * kHalfRow4;
    const float4* lo4 = reinterpret_cast<const float4*>(attn_lo);
    const float4* hi4 = reinterpret_cast<const float4*>(attn_hi_recv);
    float4* out4 = reinterpret_cast<float4*>(attn_out);
    for (int idx = tid; idx < total4; idx += 256) {
        const int r = idx / kHalfRow4;
        const int c = idx - r * kHalfRow4;
        out4[r * kFullRow4 + c] = lo4[idx];
        out4[r * kFullRow4 + kHalfRow4 + c] = hi4[idx];
    }
}
#endif

// ---- the block's inputs -------------------------------------------------------------------------------------------------

// Block row t: the anchor's normed embedding (row 0) or the mask row. Row 2's block also copies the Markov head's context
// of position pos0 - 1 out of its ring.
__device__ __forceinline__ void block_inputs_stage(int t, const uint16_t* __restrict__ emb, const int32_t* __restrict__ meta,
                                                   const float* __restrict__ norm, float eps, const float* __restrict__ mask,
                                                   float* __restrict__ x, int32_t* __restrict__ pos3, int32_t* __restrict__ prev,
                                                   float* __restrict__ state, const float* __restrict__ fr, int fr_cap,
                                                   float* __restrict__ fr_out, const uint16_t* __restrict__ w1,
                                                   uint16_t* __restrict__ w1_row, float* red) {
    const int32_t anchor = meta[0], pos0 = meta[1];
    float* row = x + (int64_t) t * kWidth;
    if (pos3 && threadIdx.x < 3) pos3[t * 3 + threadIdx.x] = pos0 + t;
    if (t == 1) {   // the Markov head's start and context (a block has at least one mask)
        if (threadIdx.x == 0) *prev = anchor;
        for (int i = threadIdx.x; i < kDsRank; i += kThreads) state[i] = 0.f;
        if (threadIdx.x < kDsRank / 8)
            reinterpret_cast<uint4*>(w1_row)[threadIdx.x] = reinterpret_cast<const uint4*>(w1 + (int64_t) anchor * kDsRank)[threadIdx.x];
        const float* src = fr + (int64_t) ((pos0 - 1) % fr_cap) * kWidth;
#pragma unroll
        for (int i = 0; i < kPer; ++i) fr_out[threadIdx.x + i * kThreads] = src[threadIdx.x + i * kThreads];
    }
    if (t > 0) {
#pragma unroll
        for (int i = 0; i < kPer; ++i) row[threadIdx.x + i * kThreads] = mask[threadIdx.x + i * kThreads];
        return;
    }
    const uint16_t* e = emb + (int64_t) anchor * kWidth;
    float v[kPer];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        v[i] = bf16f(e[threadIdx.x + i * kThreads]);
        ss += v[i] * v[i];
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float) kWidth + eps);
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = threadIdx.x + i * kThreads;
        row[c] = v[i] * inv * norm[c];
    }
}

__global__ void __launch_bounds__(kThreads) block_inputs_kernel(const uint16_t* __restrict__ emb, const int32_t* __restrict__ meta,
                                                                const float* __restrict__ norm, float eps,
                                                                const float* __restrict__ mask, float* __restrict__ x,
                                                                int32_t* __restrict__ pos3, int32_t* __restrict__ prev,
                                                                float* __restrict__ state, const float* __restrict__ fr, int fr_cap,
                                                                float* __restrict__ fr_out, const uint16_t* __restrict__ w1,
                                                                uint16_t* __restrict__ w1_row) {
    __shared__ float red[kThreads / 32];
    block_inputs_stage((int) blockIdx.x, emb, meta, norm, eps, mask, x, pos3, prev, state, fr, fr_cap, fr_out, w1, w1_row, red);
}

// ---- the Markov head's recurrence ---------------------------------------------------------------------------------------

constexpr int kStepWarps = 32;                     // a warp per recurrence index
constexpr int kStepBlocks = kDsRank / kStepWarps;  // 8

// Block b: recurrence indices 32 b .. 32 b + 31, each with its gate, candidate and latent rows.
__device__ __forceinline__ void markov_step_stage(int b, const float* __restrict__ ctx_h, const float* __restrict__ ctx_f,
                                                  const float* __restrict__ bias, const uint16_t* __restrict__ w_sp,
                                                  const uint16_t* __restrict__ w1_row, const float* __restrict__ state_in,
                                                  float* __restrict__ state_out, float* __restrict__ latent, float* xs) {
    for (int i = threadIdx.x; i < 2 * kDsRank; i += kStepWarps * 32)
        xs[i] = i < kDsRank ? state_in[i] : bf16f(w1_row[i - kDsRank]);
    lds_barrier();
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = b * kStepWarps + w;
    float raw[3];
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int o = g * kDsRank + j;
        const uint32_t* row = reinterpret_cast<const uint32_t*>(w_sp + (int64_t) o * 2 * kDsRank);   // pairs of BF16
        float acc = 0.f;
#pragma unroll
        for (int k = lane; k < kDsRank; k += 32) {
            const uint32_t u = row[k];
            acc += __uint_as_float(u << 16) * xs[2 * k] + __uint_as_float(u & 0xffff0000u) * xs[2 * k + 1];
        }
        raw[g] = warp_sum(acc) + ctx_h[o] + ctx_f[o] + bias[o];
    }
    if (lane == 0) {
        const float gate = 1.f / (1.f + expf(-raw[0]));
        state_out[j] = gate * xs[j] + (1.f - gate) * tanhf(raw[1]);
        latent[j] = tanhf(raw[2]);
    }
}

__global__ void __launch_bounds__(kStepWarps * 32) markov_step_kernel(const float* __restrict__ ctx_h, const float* __restrict__ ctx_f,
                                                                      const float* __restrict__ bias, const uint16_t* __restrict__ w_sp,
                                                                      const uint16_t* __restrict__ w1_row,
                                                                      const float* __restrict__ state_in, float* __restrict__ state_out,
                                                                      float* __restrict__ latent) {
    __shared__ float xs[2 * kDsRank];
    markov_step_stage((int) blockIdx.x, ctx_h, ctx_f, bias, w_sp, w1_row, state_in, state_out, latent, xs);
}

// ---- the head, screened ------------------------------------------------------------------------------------------------
//
// Draft i's logits are l[v] = cap tanh((head_v . h + fold_v . lat_i + fold_b[v]) / cap), h = block row i + 1 and lat_i
// the recurrence's latent, both as q8_1. The screen (basalt/kernels/head_proxy.cuh) scores every row approximately from
// 2-bit copies of the head and the fold: the head term once for all the block's rows (one pass over the copy), the fold
// term per draft; then the rows near the best are scored exactly (exact_logit) and the exact best is the pick. The
// reference (dspark_head_exact) scores every row with the same exact_logit, so a pick is the full head's whenever the full
// head's best is among the rescored rows.
//
// The copies hold the tokens transposed: copy row r (tile r / 32, lane r % 32) is token (r % 32) T + r / 32, T the tiles.
// A tile keeps only its best kPer rows, and a tokenizer's frequent tokens sit together (punctuation among the first
// ids): in token order a tile of them can hold the best five, and the fifth is lost. Transposed, a tile's tokens are T
// apart.

constexpr int kHeadNb = kWidth / 32;    // 72 q8_1 blocks of a row
constexpr int kFoldNb = kDsRank / 32;   // 8
constexpr int kFoldRow = kFoldNb * kQ8Block;
constexpr int kTilesPerBlock = 4;       // the fold pass: a warp per tile of 32 rows

struct Q81 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36, "ggml's block_q8_1");

#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ float fast_tanhf_hip(float x) {
    const float ax = fabsf(x);
    if (ax < 0.125f) {
        const float x2 = x * x;
        return x * (1.0f - x2 * (1.0f / 3.0f - x2 * (2.0f / 15.0f)));
    }
    const float e = __expf(-2.0f * ax);
    return copysignf((1.0f - e) / (1.0f + e), x);
}
__device__ __forceinline__ float capf(float x, float cap) { return cap * fast_tanhf_hip(x / cap); }
#else
__device__ __forceinline__ float capf(float x, float cap) { return cap * tanhf(x / cap); }
#endif

// The token of copy row r over `tiles` tiles.
__host__ __device__ __forceinline__ int64_t token_of(int64_t r, int64_t tiles) { return (r & 31) * tiles + (r >> 5); }

// A Q8_0 word of a block's codes (the blocks are 2-byte aligned).
__device__ __forceinline__ int q80_word(const uint8_t* qs, int i32) {
#if defined(__HIP_PLATFORM_AMD__)
    const auto* x = (const uint16_t __attribute__((address_space(1)))*) qs;
#else
    const auto* x = reinterpret_cast<const uint16_t*>(qs);
#endif
    return (int) x[2 * i32] | ((int) x[2 * i32 + 1] << 16);
}

// One Q8_0 row (nb blocks) by a q8_1 row on a warp: lane L takes words 2 (L % 4), +1 of blocks L / 4 + 8 j, in j order.
__device__ __forceinline__ float q80_dot(const uint8_t* __restrict__ w, const Q81* x, int nb, int lane) {
    const int k = 2 * (lane & 3);
    float s = 0.f;
    for (int b = lane >> 2; b < nb; b += 8) {
        const uint8_t* blk = w + (size_t) b * kQ8Block;
        const int* xq = reinterpret_cast<const int*>(x[b].qs);
        int sumi = __dp4a(q80_word(blk + 2, k), xq[k], 0);
        sumi = __dp4a(q80_word(blk + 2, k + 1), xq[k + 1], sumi);
#if defined(__HIP_PLATFORM_AMD__)
        const uint16_t d_u = *(const uint16_t __attribute__((address_space(1)))*) blk;
        s += __half2float(__ushort_as_half(d_u)) * __low2float(x[b].ds) * (float) sumi;
#else
        s += __half2float(*reinterpret_cast<const __half*>(blk)) * __low2float(x[b].ds) * (float) sumi;
#endif
    }
    return warp_sum(s);
}

// One q8_planes row (n_in = nb * 32) by a q8_1 row on a warp (16-byte aligned int4 codes + fp16 scales).
__device__ __forceinline__ float q8p_dot(const void* __restrict__ planes, int64_t n_vocab, int64_t v, const Q81* x, int nb, int lane) {
    const int n_in = nb * 32;
    const int8_t* codes = static_cast<const int8_t*>(planes) + v * n_in;
    const __half* scales = reinterpret_cast<const __half*>(static_cast<const int8_t*>(planes) + n_vocab * n_in) + v * nb;
    const int half_b = lane & 1;
    float s = 0.f;
    for (int b = lane >> 1; b < nb; b += 16) {
        const int4 q = __ldg(reinterpret_cast<const int4*>(codes + b * 32 + half_b * 16));
        const int* xq = reinterpret_cast<const int*>(x[b].qs) + half_b * 4;
        int sumi = __dp4a(q.x, xq[0], 0);
        sumi = __dp4a(q.y, xq[1], sumi);
        sumi = __dp4a(q.z, xq[2], sumi);
        sumi = __dp4a(q.w, xq[3], sumi);
        s += __half2float(__ldg(scales + b)) * __low2float(x[b].ds) * (float) sumi;
    }
    return warp_sum(s);
}

// Row v's exact logit (every lane gets it).
__device__ __forceinline__ float exact_logit(const DsHead& h, int64_t v, const Q81* xh, const Q81* xl, int lane) {
    const float a = h.head_planes
                        ? q8p_dot(h.head, h.n_vocab, v, xh, kHeadNb, lane)
                        : q80_dot(static_cast<const uint8_t*>(h.head) + v * kQ8Row, xh, kHeadNb, lane);
    const float b = q80_dot(static_cast<const uint8_t*>(h.fold) + v * kFoldRow, xl, kFoldNb, lane);
#if defined(__HIP_PLATFORM_AMD__)
    const float fb = *((const float __attribute__((address_space(1)))*) h.fold_b + v);
    return capf(a + b + fb, h.cap);
#else
    return capf(a + b + h.fold_b[v], h.cap);
#endif
}

// One thread per 32-weight group of a copy row: its token's group into the 2-bit copy (q80_screen.cu's packing).
template <int N_IN>
__global__ void screen_pack_kernel(const uint8_t* __restrict__ q8, int64_t n_rows, uint4* __restrict__ wq, uint16_t* __restrict__ sc) {
    constexpr int NB = N_IN / 32;
    const int64_t tiles = px::tiles(n_rows);
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tiles * 32 * NB) return;
    const int64_t row = i / NB, tok = token_of(row, tiles);
    const int g = (int) (i % NB);
    if (tok >= n_rows) return;   // past the vocabulary: zeros, masked when scored
    const uint8_t* b = q8 + (tok * NB + g) * kQ8Block;
    const float d = __half2float(*reinterpret_cast<const __half*>(b));
    float w[32];
    for (int l = 0; l < 32; ++l) w[l] = d * (float) (int8_t) b[2 + l];
    px::pack_group<N_IN, true>(w, row, g, wq, sc);
}

// The copy's approximate score of a row (a lane each) over this thread's uint4 words j0 .. j0 + NW - 1: the group sums of
// head_proxy.cuh's score_tile.
template <int NW>
__device__ __forceinline__ float screen_acc(const uint4 (&w)[NW], const uint32_t (&s)[NW], int j0, const int* xi, const float* xs,
                                            const float* xdd) {
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        const int w4 = j0 + j;
        const uint32_t ww[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int g = 2 * w4 + hh;
            int P = 0;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint32_t v = ww[2 * hh + c];
                const int4 x0 = *reinterpret_cast<const int4*>(&xi[g * 8 + c * 4]);
                P = __dp4a((int) (v & 0x03030303u), x0.x, P);
                P = __dp4a((int) ((v >> 2) & 0x03030303u), x0.y, P);
                P = __dp4a((int) ((v >> 4) & 0x03030303u), x0.z, P);
                P = __dp4a((int) ((v >> 6) & 0x03030303u), x0.w, P);
            }
            const float sg = __half2float(__ushort_as_half((unsigned short) (hh ? (s[j] >> 16) : (s[j] & 0xffff))));
            acc += sg * (xdd[g] * (float) P - 1.5f * xs[g]);
        }
    }
    return acc;
}

// q8_1 blocks into the scoring layout: the codes as ints, each block's scale and scaled code sum.
__device__ __forceinline__ void screen_x(const Q81* __restrict__ x, int nb, int* xi, float* xs, float* xdd, int tid, int nthreads) {
    for (int i = tid; i < nb * 8; i += nthreads) xi[i] = reinterpret_cast<const int*>(x[i / 8].qs)[i % 8];
    for (int b = tid; b < nb; b += nthreads) {
        const int* q = reinterpret_cast<const int*>(x[b].qs);
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum = __dp4a(0x01010101, q[i], sum);
        const float d8 = __low2float(x[b].ds);
        xdd[b] = d8;
        xs[b] = d8 * (float) sum;
    }
}

#if defined(__HIP_PLATFORM_AMD__)
struct alignas(16) DsHeadActRowPod {
    int32_t xi[kWidth / 4];
    float xdxs[kHeadNb * 2];
};
static_assert(sizeof(DsHeadActRowPod) == 2880, "DsHeadActRowPod layout mismatch");

template <class T>
__device__ __forceinline__ const T __attribute__((address_space(1)))* as_gptr(const T* p) {
    return (const T __attribute__((address_space(1)))*) p;
}
template <class T>
__device__ __forceinline__ T __attribute__((address_space(1)))* as_gptr(T* p) {
    return (T __attribute__((address_space(1)))*) p;
}
template <class T>
__device__ __forceinline__ const T __attribute__((address_space(4)))* as_cptr(const T* p) {
    return (const T __attribute__((address_space(4)))*) p;
}

// Wave B5 4B: Fused FP32 -> Q8_1 + pre-unpacked DsHeadActRowPod + optional direct PCIe dual-push to GPU 1.
// Eliminates both standalone native_quantize_q8_1 + dspark_p2p_push_signal and 3,126x redundant screen_x!
__global__ void __launch_bounds__(256)
quantize_unpack_hq_hip_kernel(const float* __restrict__ hd, int rows, Q81* __restrict__ hq,
                              DsHeadActRowPod* __restrict__ hq_act, DsHeadActRowPod* __restrict__ hq_act_peer,
                              int32_t* __restrict__ ticket_0to1, uint32_t* __restrict__ seq_0_sig,
                              uint32_t* __restrict__ flag_0to1) {
    __shared__ Q81 sh_q[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int bid = (int) blockIdx.x;
    const int r = bid / 9;
    const int b = (bid - r * 9) * 8 + warp;   // 0..71

    const float xv = *as_gptr(hd + (size_t) r * kWidth + b * 32 + lane);
    const float amax = warp_max(fabsf(xv));
    const float sum = warp_sum(xv);
    const float d = basalt::kernels::q8_1_finite(amax / 127.0f);
    const int8_t q = basalt::kernels::q8_1_quant(xv, d, amax);
    const half2 ds = basalt::kernels::q8_1_ds(d, sum);

    int isum = (int) q;
#pragma unroll
    for (int m = 16; m; m >>= 1) isum += __shfl_xor_sync(0xffffffffu, isum, m);

    sh_q[warp].qs[lane] = q;
    if (lane == 0) sh_q[warp].ds = ds;
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
#else
    __syncwarp();
#endif

    if (lane < 9) {
        const uint32_t word = reinterpret_cast<const uint32_t*>(&sh_q[warp])[lane];
        *as_gptr(reinterpret_cast<uint32_t*>(hq + (size_t) r * kHeadNb + b) + lane) = word;
    }
    if (lane < 8) {
        const int32_t wq_i = reinterpret_cast<const int32_t*>(sh_q[warp].qs)[lane];
        *as_gptr(&hq_act[r].xi[b * 8 + lane]) = wq_i;
        if (hq_act_peer) *as_gptr(&hq_act_peer[r].xi[b * 8 + lane]) = wq_i;
    }
    if (lane == 0) {
        using f32x2_v = float __attribute__((__vector_size__(8)));
        const float d8 = __low2float(ds);
        const f32x2_v xdxs = f32x2_v{d8, d8 * (float) isum};
        *as_gptr(reinterpret_cast<f32x2_v*>(&hq_act[r].xdxs[b * 2])) = xdxs;
        if (hq_act_peer) *as_gptr(reinterpret_cast<f32x2_v*>(&hq_act_peer[r].xdxs[b * 2])) = xdxs;
    }

    if (hq_act_peer) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
        asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
        lds_barrier();
        if (tid == 0) {
            __threadfence_system();
            if (atomicAdd(ticket_0to1, 1) == (int) gridDim.x - 1) {
                *ticket_0to1 = 0;
                const uint32_t* tail = reinterpret_cast<const uint32_t*>(hq_act_peer + rows) - 1;
                const uint32_t ack = __hip_atomic_load(tail, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                asm volatile("" : : "r"(ack) : "memory");
                const uint32_t s = ++(*seq_0_sig);
                __hip_atomic_store(flag_0to1, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    }
}

// Wave B5 4B: Zero-LDS, Zero-Barrier, Scalar-Cache head_base (1 warp/tile, 4 tiles/CTA, vgpr <= 48).
// Reads wave-uniform pre-unpacked DsHeadActRowPod via constant address_space(4) -> s_load_b128/s_load_b64
// directly into SGPR operands of v_dot4_i32_iu8 (0 LDS, 0 barriers, 100% exact screen bits!).
template <int ROWS, bool PRE_UNPACKED>
__global__ void __launch_bounds__(128, 8)
head_base_sload_hip_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                           const void* __restrict__ x_void, int n_local_tiles, int64_t n_pad,
                           float* __restrict__ approx) {
    constexpr int kNw4 = kWidth / 64;   // 36
    using i32x4_v = int32_t __attribute__((__vector_size__(16)));
    using f32x2_v = float __attribute__((__vector_size__(8)));
    using u32x4_v = uint32_t __attribute__((__vector_size__(16)));

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int tile = (int) blockIdx.x * 4 + warp;
    if (tile >= n_local_tiles) return;

    const auto* wq_g = as_gptr(reinterpret_cast<const u32x4_v*>(wq));
    const auto* sc_g = as_gptr(sc);
    const size_t base = (size_t) tile * kNw4 * 32 + lane;
    pdl_wait();

    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;

    u32x4_v w_cur = wq_g[base];
    uint32_t s_cur = sc_g[base];

#pragma clang loop unroll(disable)
    for (int w4 = 0; w4 < kNw4; ++w4) {
        u32x4_v w_nxt = u32x4_v{0u, 0u, 0u, 0u};
        uint32_t s_nxt = 0u;
        if (w4 + 1 < kNw4) {
            w_nxt = wq_g[base + (size_t) (w4 + 1) * 32];
            s_nxt = sc_g[base + (size_t) (w4 + 1) * 32];
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int g = 2 * w4 + hh;
            const float sg = __half2float(__ushort_as_half((unsigned short) (hh ? (s_cur >> 16) : (s_cur & 0xffff))));
            const uint32_t v0 = hh ? w_cur[2] : w_cur[0];
            const uint32_t v1 = hh ? w_cur[3] : w_cur[1];
            const int q00 = (int) (v0 & 0x03030303u);
            const int q01 = (int) ((v0 >> 2) & 0x03030303u);
            const int q02 = (int) ((v0 >> 4) & 0x03030303u);
            const int q03 = (int) ((v0 >> 6) & 0x03030303u);
            const int q10 = (int) (v1 & 0x03030303u);
            const int q11 = (int) ((v1 >> 2) & 0x03030303u);
            const int q12 = (int) ((v1 >> 4) & 0x03030303u);
            const int q13 = (int) ((v1 >> 6) & 0x03030303u);
            if constexpr (PRE_UNPACKED) {
                const auto* act_c = as_cptr(static_cast<const DsHeadActRowPod*>(x_void));
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const i32x4_v x0 = *reinterpret_cast<const i32x4_v __attribute__((address_space(4)))*>(&act_c[r].xi[g * 8]);
                    const i32x4_v x1 = *reinterpret_cast<const i32x4_v __attribute__((address_space(4)))*>(&act_c[r].xi[g * 8 + 4]);
                    const f32x2_v xd = *reinterpret_cast<const f32x2_v __attribute__((address_space(4)))*>(&act_c[r].xdxs[g * 2]);
                    int P = 0;
                    P = DP4A(q00, x0[0], P);
                    P = DP4A(q01, x0[1], P);
                    P = DP4A(q02, x0[2], P);
                    P = DP4A(q03, x0[3], P);
                    P = DP4A(q10, x1[0], P);
                    P = DP4A(q11, x1[1], P);
                    P = DP4A(q12, x1[2], P);
                    P = DP4A(q13, x1[3], P);
                    acc[r] += sg * (xd[0] * (float) P - 1.5f * xd[1]);
                }
            } else {
                const auto* x_c = as_cptr(static_cast<const Q81*>(x_void));
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const auto* blk = &x_c[(size_t) r * kHeadNb + g];
                    const auto* qp = reinterpret_cast<const int32_t __attribute__((address_space(4)))*>(blk->qs);
                    const int x00 = qp[0], x01 = qp[1], x02 = qp[2], x03 = qp[3];
                    const int x10 = qp[4], x11 = qp[5], x12 = qp[6], x13 = qp[7];
                    int P = 0;
                    P = DP4A(q00, x00, P);
                    P = DP4A(q01, x01, P);
                    P = DP4A(q02, x02, P);
                    P = DP4A(q03, x03, P);
                    P = DP4A(q10, x10, P);
                    P = DP4A(q11, x11, P);
                    P = DP4A(q12, x12, P);
                    P = DP4A(q13, x13, P);
                    int isum = 0;
                    isum = DP4A(0x01010101, x00, isum);
                    isum = DP4A(0x01010101, x01, isum);
                    isum = DP4A(0x01010101, x02, isum);
                    isum = DP4A(0x01010101, x03, isum);
                    isum = DP4A(0x01010101, x10, isum);
                    isum = DP4A(0x01010101, x11, isum);
                    isum = DP4A(0x01010101, x12, isum);
                    isum = DP4A(0x01010101, x13, isum);
                    const uint32_t ds_u = *reinterpret_cast<const uint32_t __attribute__((address_space(4)))*>(&blk->ds);
                    const float d8 = __half2float(__ushort_as_half((unsigned short) (ds_u & 0xffffu)));
                    acc[r] += sg * (d8 * (float) P - 1.5f * (d8 * (float) isum));
                }
            }
        }
        __builtin_amdgcn_sched_barrier(0);
        w_cur = w_nxt;
        s_cur = s_nxt;
    }

    auto* approx_g = as_gptr(approx);
    const int64_t row = (int64_t) tile * 32 + lane;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) approx_g[(int64_t) r * n_pad + row] = acc[r];
}
#else
// Tile `tile`: approx[r][row] = the head copy's score of q8_1 row r (r < rows) for its 32 copy rows. Four warps split the row
// length, lane = row; the copy is read once for all the rows.
__global__ void __launch_bounds__(128) head_base_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                                                        const Q81* __restrict__ x, int rows, int64_t n_pad,
                                                        float* __restrict__ approx) {
    constexpr int kNw4 = kWidth / 64, NW = kNw4 / 4;
    __shared__ __align__(16) int xi[kDsDrafts][kWidth / 4];
    __shared__ float xs[kDsDrafts][kHeadNb], xdd[kDsDrafts][kHeadNb];
    __shared__ float red[kDsDrafts][4][32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int64_t tile = blockIdx.x;
    const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;
    uint4 w[NW];
    uint32_t s[NW];
#pragma unroll
    for (int j = 0; j < NW; ++j) {   // constant data: read before the wait
        w[j] = __ldcs(wq + base + (size_t) j * 32);
        s[j] = __ldcs(sc + base + (size_t) j * 32);
    }
    pdl_wait();
    for (int r = 0; r < rows; ++r) screen_x(x + (size_t) r * kHeadNb, kHeadNb, xi[r], xs[r], xdd[r], tid, 128);
    __syncthreads();
#pragma unroll
    for (int r = 0; r < kDsDrafts; ++r)
        if (r < rows) red[r][warp][lane] = screen_acc<NW>(w, s, warp * NW, xi[r], xs[r], xdd[r]);
    __syncthreads();
    const int64_t row = tile * 32 + lane;
    for (int r = warp; r < rows; r += 4)
        approx[r * n_pad + row] = red[r][0][lane] + red[r][1][lane] + red[r][2][lane] + red[r][3][lane];
}
#endif

// A warp per tile of 32 copy rows (lane = row): the fold copy's score of the latent plus the head term and the bias (in
// copy order), capped;
// then the tile's softmax partial and its best kPer rows (head_proxy.cuh's score_tile tail).
__global__ void __launch_bounds__(32 * kTilesPerBlock) head_step_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                                                                        const Q81* __restrict__ lat, const float* __restrict__ approx,
                                                                        const float* __restrict__ fold_bp, float cap, int64_t n_rows,
                                                                        int n_tiles, float2* __restrict__ cand, float2* __restrict__ part) {
    constexpr int kNw4 = kDsRank / 64;
    __shared__ __align__(16) int xi[kDsRank / 4];
    __shared__ float xs[kFoldNb], xdd[kFoldNb];
    const int tid = threadIdx.x, lane = tid & 31;
    const int tile = (int) blockIdx.x * kTilesPerBlock + (tid >> 5);
    const int64_t row = (int64_t) tile * 32 + lane;
    const bool live = tile < n_tiles, real = live && token_of(row, n_tiles) < n_rows;
    uint4 w[kNw4];
    uint32_t s[kNw4];
    float fb = 0.f;
#pragma unroll
    for (int j = 0; j < kNw4; ++j) {   // constant data: read before the wait
        const size_t at = ((size_t) (live ? tile : 0) * kNw4 + j) * 32 + lane;
        w[j] = __ldcs(wq + at);
        s[j] = __ldcs(sc + at);
    }
    if (live) fb = __ldg(fold_bp + row);
    pdl_wait();
    screen_x(lat, kFoldNb, xi, xs, xdd, tid, 32 * kTilesPerBlock);
    lds_barrier();
    if (!live) return;
    const float ninf = __int_as_float(0xff800000);
    float v = ninf;
    if (real) v = capf(approx[row] + screen_acc<kNw4>(w, s, 0, xi, xs, xdd) + fb, cap);
    float m = v;
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float e = v > ninf ? __expf(v - m) : 0.0f;
#pragma unroll
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if (lane == 0) part[tile] = make_float2(m, e);
    for (int k = 0; k < px::kPer; ++k) {
        float bv = v;
        int bi = lane;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) cand[tile * px::kPer + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
        if (lane == bi) v = ninf;
    }
}

// The activations of draft i's exact logits into shared memory: block row i + 1's q8_1 row and the latent's.
__device__ __forceinline__ void exact_x(const Q81* __restrict__ xh_g, const Q81* __restrict__ xl_g, Q81* xh, Q81* xl, int tid,
                                        int nthreads) {
    for (int k = tid; k < (kHeadNb + kFoldNb) * 9; k += nthreads) {   // nine words a block
        const int b = k / 9, j = k % 9;
        const int* src = reinterpret_cast<const int*>(b < kHeadNb ? xh_g + b : xl_g + (b - kHeadNb));
        int* dst = reinterpret_cast<int*>(b < kHeadNb ? xh + b : xl + (b - kHeadNb));
        dst[j] = src[j];
    }
}

// px::collect<false, true> from the tiles' maxima: a tile's softmax partial holds its best score (part[t].x, the score
// of its first candidate), so the best is the tiles' best and only a tile whose best is within kDelta of it can hold a
// listed candidate; the list is the same, read from a quarter of the scores. More than kMaxCand: px::collect's radix
// select over every candidate.
__device__ __forceinline__ int collect_tiles(px::Final& f, int n_tiles, const float2* __restrict__ cand,
                                             const float2* __restrict__ part, int* __restrict__ out_id,
                                             float* __restrict__ out_prob) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float ninf = __int_as_float(0xff800000);
    float m = ninf;
    for (int t = tid; t < n_tiles; t += 512) m = fmaxf(m, __ldcg(&part[t].x));
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) f.wmax[warp] = m;
    lds_barrier();
    m = f.wmax[0];
    for (int w = 1; w < 16; ++w) m = fmaxf(m, f.wmax[w]);
    if (m == ninf) {   // every row is masked
        if (tid == 0) {
            *out_id = 0;
            *out_prob = 1.0f;
        }
        return 0;
    }
    for (int t = tid; t < n_tiles; t += 512) {
        const float tm = __ldcg(&part[t].x);
        if (!(tm > ninf && tm >= m - px::kDelta)) continue;
        for (int k = 0; k < px::kPer; ++k) {
            const float2 c = __ldcg(&cand[t * px::kPer + k]);
            if (c.x > ninf && c.x >= m - px::kDelta) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < px::kMaxCand) { f.list[p] = __float_as_int(c.y); f.lp[p] = c.x; }
            }
        }
    }
    lds_barrier();
    const int total = f.cnt;
    if (total > px::kMaxCand) {
        const int nc = n_tiles * px::kPer;
        const unsigned long long kth = px::kth_key(f, nc, cand, m);
        if (tid == 0) f.cnt = 0;
        lds_barrier();
        for (int i = tid; i < nc; i += 512) {
            const float2 c = __ldcg(&cand[i]);
            if (c.x > ninf && c.x >= m - px::kDelta && px::cand_key(c) >= kth) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < px::kMaxCand) { f.list[p] = __float_as_int(c.y); f.lp[p] = c.x; }
            }
        }
        lds_barrier();
    }
    const int n = total < px::kMaxCand ? total : px::kMaxCand;
    int row = 0, rank = 0;
    float lp = 0.0f;
    if (tid < n) {
        row = f.list[tid];
        lp = f.lp[tid];
        for (int j = 0; j < n; ++j) rank += f.list[j] < row;
    }
    lds_barrier();
    if (tid < n) { f.list[rank] = row; f.lp[rank] = lp; }
    lds_barrier();
    return n;
}

#if defined(BASALT_HIP)
__global__ void __launch_bounds__(32 * kTilesPerBlock) head_step_shard_kernel(
    const uint4* __restrict__ wq, const uint32_t* __restrict__ sc, const Q81* __restrict__ lat,
    const float* __restrict__ approx_shard, const float* __restrict__ fold_bp_shard, float cap, int64_t n_rows,
    int n_tiles_total, int tile_offset, int n_local_tiles, float2* __restrict__ cand, float2* __restrict__ part) {
    constexpr int kNw4 = kDsRank / 64;
    __shared__ __align__(16) int xi[kDsRank / 4];
    __shared__ float xs[kFoldNb], xdd[kFoldNb];
    const int tid = threadIdx.x, lane = tid & 31;
    const int lt = (int) blockIdx.x * kTilesPerBlock + (tid >> 5);
    const int tile = tile_offset + lt;
    const int64_t local_row = (int64_t) lt * 32 + lane;
    const int64_t global_row = (int64_t) tile * 32 + lane;
    const bool live = lt < n_local_tiles, real = live && token_of(global_row, n_tiles_total) < n_rows;
    uint4 w[kNw4];
    uint32_t s[kNw4];
    float fb = 0.f;
#pragma unroll
    for (int j = 0; j < kNw4; ++j) {
        const size_t at = ((size_t) (live ? lt : 0) * kNw4 + j) * 32 + lane;
        w[j] = __ldcs(wq + at);
        s[j] = __ldcs(sc + at);
    }
    if (live) fb = __ldg(fold_bp_shard + local_row);
    pdl_wait();
    screen_x(lat, kFoldNb, xi, xs, xdd, tid, 32 * kTilesPerBlock);
    lds_barrier();
    if (!live) return;
    const float ninf = __int_as_float(0xff800000);
    float v = ninf;
    if (real) v = capf(approx_shard[local_row] + screen_acc<kNw4>(w, s, 0, xi, xs, xdd) + fb, cap);
    float m = v;
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float e = v > ninf ? __expf(v - m) : 0.0f;
#pragma unroll
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if (lane == 0) part[tile] = make_float2(m, e);
    for (int k = 0; k < px::kPer; ++k) {
        float bv = v;
        int bi = lane;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) cand[tile * px::kPer + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
        if (lane == bi) v = ninf;
    }
}

inline bool dspark_p2p_sys_wb_enabled() {
    static const bool v = []() {
        if (const char* e = std::getenv("BASALT_DSPARK_SYS_WB")) {
            return e[0] != '\0' && !(e[0] == '0' && e[1] == '\0');
        }
        if (const char* e = std::getenv("BASALT_TP2_SYS_WB")) {
            return e[0] != '\0' && !(e[0] == '0' && e[1] == '\0');
        }
        return false;
    }();
    return v;
}

__device__ __forceinline__ void p2p_sys_wb_fence(bool sys_wb) {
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

__global__ void __launch_bounds__(128) dspark_p2p_push_signal_kernel(const void* __restrict__ src,
                                                                     void* __restrict__ peer_dst, size_t bytes,
                                                                     uint32_t* __restrict__ seq_d,
                                                                     uint32_t* __restrict__ peer_flag,
                                                                     bool sys_wb) {
    const int tid = threadIdx.x;
    const size_t n4 = bytes / 16;
    const uint4* s4 = static_cast<const uint4*>(src);
    uint4* d4 = static_cast<uint4*>(peer_dst);
    for (size_t i = (size_t) tid; i < n4; i += 128) d4[i] = s4[i];
    const size_t tail0 = n4 * 16;
    for (size_t b = tail0 + tid; b < bytes; b += 128) static_cast<uint8_t*>(peer_dst)[b] = static_cast<const uint8_t*>(src)[b];
    p2p_sys_wb_fence(sys_wb);
    __syncthreads();
    if (tid == 0) {
        if (bytes >= 4) {
            const uint32_t* tail = reinterpret_cast<const uint32_t*>(
                static_cast<const uint8_t*>(peer_dst) + ((bytes - 4) & ~size_t(3)));
            const uint32_t ack = __hip_atomic_load(tail, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            asm volatile("" : : "r"(ack) : "memory");
        }
        const uint32_t s = ++(*seq_d);
        __hip_atomic_store(peer_flag, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ void __launch_bounds__(64) dspark_p2p_signal_done_kernel(const void* __restrict__ peer_tail,
                                                                    uint32_t* __restrict__ seq_d,
                                                                    uint32_t* __restrict__ peer_flag,
                                                                    bool sys_wb) {
    if (threadIdx.x == 0) {
        p2p_sys_wb_fence(sys_wb);
        if (peer_tail) {
            const uint32_t ack = __hip_atomic_load(static_cast<const uint32_t*>(peer_tail),
                                                   __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            asm volatile("" : : "r"(ack) : "memory");
        }
        const uint32_t s = ++(*seq_d);
        __hip_atomic_store(peer_flag, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ void __launch_bounds__(64) dspark_p2p_wait_kernel(uint32_t* __restrict__ seq_d,
                                                             const uint32_t* __restrict__ my_flag) {
    if (threadIdx.x == 0) {
        const uint32_t s = ++(*seq_d);
        while (__hip_atomic_load(my_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < s) {
            ds_spin_backoff();
        }
        __threadfence();
    }
}

__global__ void __launch_bounds__(128) dspark_p2p_wait_copy_kernel(uint32_t* __restrict__ seq_d,
                                                                   const uint32_t* __restrict__ my_flag,
                                                                   const void* __restrict__ src_uncached,
                                                                   void* __restrict__ dst_cached, size_t bytes) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        const uint32_t s = ++(*seq_d);
        while (__hip_atomic_load(my_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < s) {
            ds_spin_backoff();
        }
    }
    __syncthreads();
    const size_t n4 = bytes / 16;
    const uint4* s4 = static_cast<const uint4*>(src_uncached);
    uint4* d4 = static_cast<uint4*>(dst_cached);
    for (size_t i = (size_t) tid; i < n4; i += 128) d4[i] = s4[i];
    const size_t tail0 = n4 * 16;
    for (size_t b = tail0 + (size_t) tid; b < bytes; b += 128)
        static_cast<uint8_t*>(dst_cached)[b] = static_cast<const uint8_t*>(src_uncached)[b];
}
#endif

// One block: the rows near the best approximate logit scored exactly (a warp per row); the exact best is draft i:
// *prev = ids[i] = it, conf[i] = its probability (the tiles' softmax sums with the rescored rows made exact), w1_row = its
// row of w1: each rescored row's is read (host memory) while the row is scored, the pick's then copied out.
constexpr int kW1Words = kDsRank * 2 / 16;   // uint4 of a w1 row: a lane each
static_assert(kW1Words == 32, "a w1 row is a warp's uint4");
__global__ void __launch_bounds__(512) head_final_kernel(DsHead h, const Q81* __restrict__ xh_g, const Q81* __restrict__ xl_g,
                                                         int n_tiles, const float2* __restrict__ cand, const float2* __restrict__ part,
                                                         int32_t* __restrict__ prev, int32_t* __restrict__ ids,
                                                         float* __restrict__ conf, int i, const uint16_t* __restrict__ w1,
                                                         uint16_t* __restrict__ w1_row) {
    __shared__ Q81 xh[kHeadNb], xl[kFoldNb];
    __shared__ px::Final f;
#if !defined(__HIP_PLATFORM_AMD__)
    __shared__ uint4 wr[px::kMaxCand][kW1Words];
#endif
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    pdl_wait();
    if (tid == 0) f.cnt = 0;
    exact_x(xh_g, xl_g, xh, xl, tid, 512);
    const int n = collect_tiles(f, n_tiles, cand, part, prev, conf + i);
    if (n == 0) {   // never: the vocabulary has rows
        if (tid == 0) ids[i] = *prev;
        if (warp == 0) reinterpret_cast<uint4*>(w1_row)[lane] = reinterpret_cast<const uint4*>(w1 + (int64_t) *prev * kDsRank)[lane];
        return;
    }
    for (int c = warp; c < n; c += 16) {   // by token from here: the pick's tie goes to the lower token
        const int64_t tok = token_of(f.list[c], n_tiles);
#if !defined(__HIP_PLATFORM_AMD__)
        wr[c][lane] = reinterpret_cast<const uint4*>(w1 + tok * kDsRank)[lane];
#endif
        const float y = exact_logit(h, tok, xh, xl, lane);
        if (lane == 0) {
            f.ex[c] = y;
            f.list[c] = (int) tok;
        }
    }
    lds_barrier();
    px::pick_block<false>(f, n, n_tiles, nullptr, part, prev, conf + i);
    lds_barrier();
    const int pick = *prev;
    if (tid == 0) ids[i] = pick;
#if defined(__HIP_PLATFORM_AMD__)
    if (warp == 0) reinterpret_cast<uint4*>(w1_row)[lane] = reinterpret_cast<const uint4*>(w1 + (int64_t) pick * kDsRank)[lane];
#else
    for (int c = warp; c < n; c += 16)
        if (f.list[c] == pick) reinterpret_cast<uint4*>(w1_row)[lane] = wr[c][lane];
#endif
}

// ---- Wave B3: Fused Markov+Quant+P2P-Push, 528B Peer Head Reduce, Fused Final & Early-Stop ----

struct alignas(16) DsPeerTop64Pod {
    float2 cand[64];
    float2 part;
    int32_t cnt;
    int32_t pad;
};

__global__ void __launch_bounds__(kStepWarps * 32)
markov_step_quant_kernel(const float* __restrict__ ctx_h, const float* __restrict__ ctx_f,
                         const float* __restrict__ bias, const uint16_t* __restrict__ w_sp,
                         const uint16_t* __restrict__ w1_row, const float* __restrict__ state_in,
                         float* __restrict__ state_out, float* __restrict__ latent,
                         Q81* __restrict__ lat_q, Q81* __restrict__ peer_lat_q,
                         int32_t* __restrict__ ticket_0to1, uint32_t* __restrict__ seq_0_sig,
                         uint32_t* __restrict__ flag_0to1, const int32_t* __restrict__ stop_flag) {
    if (stop_flag && *stop_flag) {
#if defined(BASALT_HIP)
        if (peer_lat_q && blockIdx.x == 0 && threadIdx.x == 0) {
            __hip_atomic_store(flag_0to1 + 1, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            __threadfence_system();
            const uint32_t ack = __hip_atomic_load(flag_0to1 + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            asm volatile("" : : "r"(ack) : "memory");
            const uint32_t s = ++(*seq_0_sig);
            __hip_atomic_store(flag_0to1, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
#endif
        return;
    }
    __shared__ float xs[2 * kDsRank];
    __shared__ float sh_lat[32];
    __shared__ Q81 sh_q;
    for (int i = threadIdx.x; i < 2 * kDsRank; i += kStepWarps * 32)
        xs[i] = i < kDsRank ? state_in[i] : bf16f(w1_row[i - kDsRank]);
    lds_barrier();
    const int b = (int) blockIdx.x;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = b * kStepWarps + w;
    float raw[3];
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int o = g * kDsRank + j;
        const uint32_t* row = reinterpret_cast<const uint32_t*>(w_sp + (int64_t) o * 2 * kDsRank);
        float acc = 0.f;
#pragma unroll
        for (int k = lane; k < kDsRank; k += 32) {
            const uint32_t u = row[k];
            acc += __uint_as_float(u << 16) * xs[2 * k] + __uint_as_float(u & 0xffff0000u) * xs[2 * k + 1];
        }
        raw[g] = warp_sum(acc) + ctx_h[o] + ctx_f[o] + bias[o];
    }
    if (lane == 0) {
        const float gate = 1.f / (1.f + expf(-raw[0]));
        state_out[j] = gate * xs[j] + (1.f - gate) * tanhf(raw[1]);
        const float lv = tanhf(raw[2]);
        latent[j] = lv;
        sh_lat[w] = lv;
    }
    lds_barrier();
    if (w == 0) {
        const float lv = sh_lat[lane];
        const float amax = warp_max(fabsf(lv));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const int8_t qv = (int8_t) roundf(lv * id);
        const float orig_sum = warp_sum(lv);
        sh_q.qs[lane] = qv;
        if (lane == 0) sh_q.ds = __halves2half2(__float2half(d), __float2half(orig_sum));
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__))
        asm volatile("s_wait_dscnt 0x0" ::: "memory");
#else
        __syncwarp();
#endif
        if (lane < 9) {
            const uint32_t word = reinterpret_cast<const uint32_t*>(&sh_q)[lane];
            reinterpret_cast<uint32_t*>(lat_q + b)[lane] = word;
#if defined(BASALT_HIP)
            if (peer_lat_q) reinterpret_cast<uint32_t*>(peer_lat_q + b)[lane] = word;
#endif
        }
#if defined(BASALT_HIP)
        if (peer_lat_q && lane == 0) {
            __threadfence_system();
            if (atomicAdd(ticket_0to1, 1) == kStepBlocks - 1) {
                *ticket_0to1 = 0;
                __hip_atomic_store(flag_0to1 + 1, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                __threadfence_system();
                const uint32_t* tail = reinterpret_cast<const uint32_t*>(peer_lat_q + kStepBlocks) - 1;
                const uint32_t ack = __hip_atomic_load(tail, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                asm volatile("" : : "r"(ack) : "memory");
                const uint32_t s = ++(*seq_0_sig);
                __hip_atomic_store(flag_0to1, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
#endif
    }
}

__global__ void __launch_bounds__(32 * kTilesPerBlock) head_step_es_kernel(
    const uint4* __restrict__ wq, const uint32_t* __restrict__ sc, const Q81* __restrict__ lat,
    const float* __restrict__ approx, const float* __restrict__ fold_bp, float cap, int64_t n_rows,
    int n_tiles, float2* __restrict__ cand, float2* __restrict__ part, const int32_t* __restrict__ stop_flag) {
    if (stop_flag && *stop_flag) return;
    constexpr int kNw4 = kDsRank / 64;
    __shared__ __align__(16) int xi[kDsRank / 4];
    __shared__ float xs[kFoldNb], xdd[kFoldNb];
    const int tid = threadIdx.x, lane = tid & 31;
    const int tile = (int) blockIdx.x * kTilesPerBlock + (tid >> 5);
    const int64_t row = (int64_t) tile * 32 + lane;
    const bool live = tile < n_tiles, real = live && token_of(row, n_tiles) < n_rows;
    uint4 w[kNw4];
    uint32_t s[kNw4];
    float fb = 0.f;
#pragma unroll
    for (int j = 0; j < kNw4; ++j) {
        const size_t at = ((size_t) (live ? tile : 0) * kNw4 + j) * 32 + lane;
        w[j] = __ldcs(wq + at);
        s[j] = __ldcs(sc + at);
    }
    if (live) fb = __ldg(fold_bp + row);
    pdl_wait();
    screen_x(lat, kFoldNb, xi, xs, xdd, tid, 32 * kTilesPerBlock);
    lds_barrier();
    if (!live) return;
    const float ninf = __int_as_float(0xff800000);
    float v = ninf;
    if (real) v = capf(approx[row] + screen_acc<kNw4>(w, s, 0, xi, xs, xdd) + fb, cap);
    float m = v;
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float e = v > ninf ? __expf(v - m) : 0.0f;
#pragma unroll
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if (lane == 0) part[tile] = make_float2(m, e);
    for (int k = 0; k < px::kPer; ++k) {
        float bv = v;
        int bi = lane;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) cand[tile * px::kPer + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
        if (lane == bi) v = ninf;
    }
}

__global__ void __launch_bounds__(512) head_final_es_kernel(
    DsHead h, const Q81* __restrict__ xh_g, const Q81* __restrict__ xl_g, int n_tiles,
    const float2* __restrict__ cand, const float2* __restrict__ part, int32_t* __restrict__ prev,
    int32_t* __restrict__ ids, float* __restrict__ conf, int i, int n_drafts,
    const uint16_t* __restrict__ w1, uint16_t* __restrict__ w1_row,
    int32_t* __restrict__ stop_flag, int32_t* __restrict__ made, const float* __restrict__ cutoff) {
    if (stop_flag && *stop_flag) return;
    __shared__ Q81 xh[kHeadNb], xl[kFoldNb];
    __shared__ px::Final f;
#if !defined(__HIP_PLATFORM_AMD__)
    __shared__ uint4 wr[px::kMaxCand][kW1Words];
#endif
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    pdl_wait();
    if (tid == 0) f.cnt = 0;
    exact_x(xh_g, xl_g, xh, xl, tid, 512);
    const int n = collect_tiles(f, n_tiles, cand, part, prev, conf + i);
    if (n == 0) {
        if (tid == 0) {
            ids[i] = *prev;
            if (made) *made = i + 1;
        }
        if (warp == 0) reinterpret_cast<uint4*>(w1_row)[lane] = reinterpret_cast<const uint4*>(w1 + (int64_t) *prev * kDsRank)[lane];
        return;
    }
    for (int c = warp; c < n; c += 16) {
        const int64_t tok = token_of(f.list[c], n_tiles);
#if !defined(__HIP_PLATFORM_AMD__)
        wr[c][lane] = reinterpret_cast<const uint4*>(w1 + tok * kDsRank)[lane];
#endif
        const float y = exact_logit(h, tok, xh, xl, lane);
        if (lane == 0) {
            f.ex[c] = y;
            f.list[c] = (int) tok;
        }
    }
    lds_barrier();
    px::pick_block<false>(f, n, n_tiles, nullptr, part, prev, conf + i);
    lds_barrier();
    const int pick = *prev;
    if (tid == 0) {
        ids[i] = pick;
        if (made) *made = i + 1;
        if (stop_flag && cutoff && i + 1 < n_drafts && conf[i] < cutoff[i]) *stop_flag = 1;
    }
#if defined(__HIP_PLATFORM_AMD__)
    if (warp == 0) reinterpret_cast<uint4*>(w1_row)[lane] = reinterpret_cast<const uint4*>(w1 + (int64_t) pick * kDsRank)[lane];
#else
    for (int c = warp; c < n; c += 16)
        if (f.list[c] == pick) reinterpret_cast<uint4*>(w1_row)[lane] = wr[c][lane];
#endif
}

#if defined(BASALT_HIP)
__global__ void __launch_bounds__(32 * kTilesPerBlock) head_step_shard_es_kernel(
    const uint4* __restrict__ wq, const uint32_t* __restrict__ sc, const Q81* __restrict__ lat,
    const float* __restrict__ approx_shard, const float* __restrict__ fold_bp_shard, float cap, int64_t n_rows,
    int n_tiles_total, int tile_offset, int n_local_tiles, float2* __restrict__ cand, float2* __restrict__ part,
    const int32_t* __restrict__ stop_flag) {
    if (stop_flag && *stop_flag) return;
    constexpr int kNw4 = kDsRank / 64;
    __shared__ __align__(16) int xi[kDsRank / 4];
    __shared__ float xs[kFoldNb], xdd[kFoldNb];
    const int tid = threadIdx.x, lane = tid & 31;
    const int lt = (int) blockIdx.x * kTilesPerBlock + (tid >> 5);
    const int tile = tile_offset + lt;
    const int64_t local_row = (int64_t) lt * 32 + lane;
    const int64_t global_row = (int64_t) tile * 32 + lane;
    const bool live = lt < n_local_tiles, real = live && token_of(global_row, n_tiles_total) < n_rows;
    uint4 w[kNw4];
    uint32_t s[kNw4];
    float fb = 0.f;
#pragma unroll
    for (int j = 0; j < kNw4; ++j) {
        const size_t at = ((size_t) (live ? lt : 0) * kNw4 + j) * 32 + lane;
        w[j] = __ldcs(wq + at);
        s[j] = __ldcs(sc + at);
    }
    if (live) fb = __ldg(fold_bp_shard + local_row);
    pdl_wait();
    screen_x(lat, kFoldNb, xi, xs, xdd, tid, 32 * kTilesPerBlock);
    lds_barrier();
    if (!live) return;
    const float ninf = __int_as_float(0xff800000);
    float v = ninf;
    if (real) v = capf(approx_shard[local_row] + screen_acc<kNw4>(w, s, 0, xi, xs, xdd) + fb, cap);
    float m = v;
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float e = v > ninf ? __expf(v - m) : 0.0f;
#pragma unroll
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if (lane == 0) part[lt] = make_float2(m, e);
    for (int k = 0; k < px::kPer; ++k) {
        float bv = v;
        int bi = lane;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) cand[lt * px::kPer + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
        if (lane == bi) v = ninf;
    }
}

__global__ void __launch_bounds__(512) head_step_peer_fused_kernel(
    const uint4* __restrict__ wq, const uint32_t* __restrict__ sc, const Q81* __restrict__ lat_peer,
    Q81* __restrict__ lat_cached, uint32_t* __restrict__ lat_cached_seq,
    const float* __restrict__ approx_shard, const float* __restrict__ fold_bp_shard, float cap, int64_t n_rows,
    int n_tiles_total, int tile_offset, int n_local_tiles, float2* __restrict__ cand_local,
    float2* __restrict__ part_local, DsPeerTop64Pod* __restrict__ peer_top64_dst,
    int32_t* __restrict__ ticket_1, uint32_t* __restrict__ seq_1_wait, const uint32_t* __restrict__ flag_0to1,
    uint32_t* __restrict__ seq_1_sig, uint32_t* __restrict__ flag_1to0) {
    constexpr int kNw4 = kDsRank / 64;
    __shared__ __align__(16) Q81 sh_lat[kFoldNb];
    __shared__ __align__(16) int xi[kDsRank / 4];
    __shared__ float xs[kFoldNb], xdd[kFoldNb];
    __shared__ uint32_t sh_s, sh_stop, sh_use_cached;
    __shared__ int sh_last;
    __shared__ px::Final f;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid == 0) {
        const uint32_t s = *seq_1_wait + 1u;
        while (__hip_atomic_load(flag_0to1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < s) {
            ds_spin_backoff();
        }
        sh_s = s;
        sh_stop = __hip_atomic_load(flag_0to1 + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        const uint32_t cseq = __hip_atomic_load(lat_cached_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        sh_use_cached = ((int32_t) (cseq - s) >= 0) ? 1u : 0u;
    }
    lds_barrier();

    if (sh_stop != 0u) {
        if (tid == 0 && atomicAdd(ticket_1, 1) == (int) gridDim.x - 1) {
            *ticket_1 = 0;
            *seq_1_wait = sh_s;
            const uint32_t s1 = ++(*seq_1_sig);
            __hip_atomic_store(flag_1to0, s1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        return;
    }

    // Stage the 288-byte latent once (from L2-cached lat_cached once published by block 0, else uncached lat_peer).
    constexpr int kLatWords = (kFoldNb * sizeof(Q81)) / sizeof(uint32_t);   // 72 words
    if (tid < kLatWords) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(sh_use_cached ? lat_cached : lat_peer);
        const uint32_t w_lat = src[tid];
        reinterpret_cast<uint32_t*>(sh_lat)[tid] = w_lat;
        if (blockIdx.x == 0 && !sh_use_cached) reinterpret_cast<uint32_t*>(lat_cached)[tid] = w_lat;
    }
    if (blockIdx.x == 0 && !sh_use_cached) {
        __syncthreads();
        __threadfence();
        if (tid == 0) __hip_atomic_store(lat_cached_seq, sh_s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
        lds_barrier();
    }
    screen_x(sh_lat, kFoldNb, xi, xs, xdd, tid, 512);
    lds_barrier();

    const float ninf = __int_as_float(0xff800000);
    const int stride_tiles = (int) gridDim.x * 16;
#pragma unroll 1
    for (int lt = (int) blockIdx.x * 16 + warp; lt < n_local_tiles; lt += stride_tiles) {
        const int tile = tile_offset + lt;
        const int64_t local_row = (int64_t) lt * 32 + lane;
        const int64_t global_row = (int64_t) tile * 32 + lane;
        const bool real = token_of(global_row, n_tiles_total) < n_rows;
        const float fb = __ldg(fold_bp_shard + local_row);
        float v = ninf;
        if (real) {
            float acc = approx_shard[local_row] + fb;
#pragma unroll 1
            for (int j = 0; j < kNw4; ++j) {
                const size_t at = ((size_t) lt * kNw4 + j) * 32 + lane;
                const uint4 wj = __ldcs(wq + at);
                const uint32_t sj = __ldcs(sc + at);
                const uint32_t ww[4] = {wj.x, wj.y, wj.z, wj.w};
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int g = 2 * j + hh;
                    int P = 0;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const uint32_t vw = ww[2 * hh + c];
                        const int4 x0 = *reinterpret_cast<const int4*>(&xi[g * 8 + c * 4]);
                        P = __dp4a((int) (vw & 0x03030303u), x0.x, P);
                        P = __dp4a((int) ((vw >> 2) & 0x03030303u), x0.y, P);
                        P = __dp4a((int) ((vw >> 4) & 0x03030303u), x0.z, P);
                        P = __dp4a((int) ((vw >> 6) & 0x03030303u), x0.w, P);
                    }
                    const float sg = __half2float(__ushort_as_half((unsigned short) (hh ? (sj >> 16) : (sj & 0xffff))));
                    acc += sg * (xdd[g] * (float) P - 1.5f * xs[g]);
                }
            }
            v = capf(acc, cap);
        }
        float m = v;
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float e = v > ninf ? __expf(v - m) : 0.0f;
#pragma unroll
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if (lane == 0) part_local[lt] = make_float2(m, e);
#pragma unroll 1
        for (int k = 0; k < px::kPer; ++k) {
            float bv = v;
            int bi = lane;
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) cand_local[lt * px::kPer + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
            if (lane == bi) v = ninf;
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) sh_last = (atomicAdd(ticket_1, 1) == (int) gridDim.x - 1);
    lds_barrier();
    if (!sh_last) return;
    __syncthreads();   // uniform CTA L0 invalidate so L2 reads see all blocks' local partials
    if (tid == 0) {
        *ticket_1 = 0;
        *seq_1_wait = sh_s;
        f.cnt = 0;
    }
    lds_barrier();

    float m1 = ninf;
    for (int lt = tid; lt < n_local_tiles; lt += 512) m1 = fmaxf(m1, __ldcg(&part_local[lt].x));
#pragma unroll
    for (int o = 16; o; o >>= 1) m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
    if (lane == 0) f.wmax[warp] = m1;
    lds_barrier();
    m1 = f.wmax[0];
    for (int w = 1; w < 16; ++w) m1 = fmaxf(m1, f.wmax[w]);

    float e1 = 0.0f;
    if (m1 > ninf) {
        for (int lt = tid; lt < n_local_tiles; lt += 512) {
            const float2 p = __ldcg(&part_local[lt]);
            if (p.y > 0.0f) e1 += p.y * __expf(p.x - m1);
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) e1 += __shfl_xor_sync(0xffffffffu, e1, o);
    lds_barrier();
    if (lane == 0) f.wmax[warp] = e1;
    lds_barrier();
    if (tid == 0) {
        float es = 0.0f;
        for (int w = 0; w < 16; ++w) es += f.wmax[w];
        f.wmax[0] = es;
    }

    int cnt1 = 0;
    if (m1 > ninf) {
        for (int lt = tid; lt < n_local_tiles; lt += 512) {
            const float tm = __ldcg(&part_local[lt].x);
            if (!(tm > ninf && tm >= m1 - px::kDelta)) continue;
            for (int k = 0; k < px::kPer; ++k) {
                const float2 c = __ldcg(&cand_local[lt * px::kPer + k]);
                if (c.x > ninf && c.x >= m1 - px::kDelta) {
                    const int p = atomicAdd(&f.cnt, 1);
                    if (p < px::kMaxCand) { f.list[p] = __float_as_int(c.y); f.lp[p] = c.x; }
                }
            }
        }
        lds_barrier();
        const int total = f.cnt;
        if (total > px::kMaxCand) {
            const int nc = n_local_tiles * px::kPer;
            const unsigned long long kth = px::kth_key(f, nc, cand_local, m1);
            if (tid == 0) f.cnt = 0;
            lds_barrier();
            for (int i = tid; i < nc; i += 512) {
                const float2 c = __ldcg(&cand_local[i]);
                if (c.x > ninf && c.x >= m1 - px::kDelta && px::cand_key(c) >= kth) {
                    const int p = atomicAdd(&f.cnt, 1);
                    if (p < px::kMaxCand) { f.list[p] = __float_as_int(c.y); f.lp[p] = c.x; }
                }
            }
            lds_barrier();
        }
        cnt1 = total < px::kMaxCand ? total : px::kMaxCand;
    }

    if (tid < cnt1) peer_top64_dst->cand[tid] = make_float2(f.lp[tid], __int_as_float(f.list[tid]));
    if (tid == 0) {
        peer_top64_dst->part = make_float2(m1, f.wmax[0]);
        peer_top64_dst->cnt = cnt1;
        peer_top64_dst->pad = 0;
    }
    __syncthreads();
    __threadfence_system();
    if (tid == 0) {
        const uint32_t ack = __hip_atomic_load(reinterpret_cast<const uint32_t*>(&peer_top64_dst->cnt),
                                               __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        asm volatile("" : : "r"(ack) : "memory");
        const uint32_t s1 = ++(*seq_1_sig);
        __hip_atomic_store(flag_1to0, s1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__device__ __forceinline__ unsigned long long kth_key_with_peer(px::Final& f, int nc0, const float2* __restrict__ cand0,
                                                                int cnt1, const float2* __restrict__ cand1, float m) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float ninf = __int_as_float(0xff800000);
    if (tid == 0) { f.want = 0ull; f.need = px::kMaxCand; }
    unsigned long long mask = 0ull;
    for (int shift = 56; shift >= 0; shift -= 8) {
        if (tid < 256) f.hist[tid] = 0;
        lds_barrier();
        const unsigned long long want = f.want;
        for (int i = tid; i < nc0; i += 512) {
            const float2 c = __ldcg(&cand0[i]);
            if (!(c.x > ninf && c.x >= m - px::kDelta)) continue;
            const unsigned long long k = px::cand_key(c);
            if ((k & mask) == want) atomicAdd(&f.hist[(int) ((k >> shift) & 255u)], 1);
        }
        if (tid < cnt1) {
            const float2 c = cand1[tid];
            if (c.x > ninf && c.x >= m - px::kDelta) {
                const unsigned long long k = px::cand_key(c);
                if ((k & mask) == want) atomicAdd(&f.hist[(int) ((k >> shift) & 255u)], 1);
            }
        }
        lds_barrier();
        if (warp == 0) {
            int b[8], s = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) { b[j] = f.hist[255 - 8 * lane - j]; s += b[j]; }
            int incl = s;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_up(incl, o);
                if (lane >= o) incl += v;
            }
            const int need = f.need, excl = incl - s;
            if (excl < need && incl >= need) {
                int acc = excl, j = 0;
                while (acc + b[j] < need) acc += b[j++];
                f.want = want | ((unsigned long long) (255 - 8 * lane - j) << shift);
                f.need = need - acc;
            }
        }
        mask |= 255ull << shift;
        lds_barrier();
    }
    return f.want;
}

__global__ void __launch_bounds__(512) head_final_peer_fused_kernel(
    DsHead h, const Q81* __restrict__ xh_g, const Q81* __restrict__ xl_g, int n_tiles_total, int tiles0,
    const float2* __restrict__ cand0, const float2* __restrict__ part0, const DsPeerTop64Pod* __restrict__ peer_top64,
    uint32_t* __restrict__ seq_0_wait, const uint32_t* __restrict__ flag_1to0, int32_t* __restrict__ prev,
    int32_t* __restrict__ ids, float* __restrict__ conf, int i, int n_drafts, const uint16_t* __restrict__ w1,
    uint16_t* __restrict__ w1_row, int32_t* __restrict__ stop_flag, int32_t* __restrict__ made,
    const float* __restrict__ cutoff) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (stop_flag && *stop_flag) {
        if (tid == 0) {
            const uint32_t s1 = ++(*seq_0_wait);
            while (__hip_atomic_load(flag_1to0, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < s1) {
                ds_spin_backoff();
            }
        }
        return;
    }
    __shared__ Q81 xh[kHeadNb], xl[kFoldNb];
    __shared__ px::Final f;
    __shared__ float2 sh_p1;
    __shared__ int sh_cnt1;

    pdl_wait();
    if (tid == 0) f.cnt = 0;
    // Overlap exact_x LDS load + GPU 0 local max m0 while GPU 1 finishes & pushes 528B peer_top64.
    exact_x(xh_g, xl_g, xh, xl, tid, 512);
    const float ninf = __int_as_float(0xff800000);
    float m0 = ninf;
    for (int t = tid; t < tiles0; t += 512) m0 = fmaxf(m0, __ldcg(&part0[t].x));
#pragma unroll
    for (int o = 16; o; o >>= 1) m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
    if (lane == 0) f.wmax[warp] = m0;

    if (tid == 0) {
        const uint32_t s1 = ++(*seq_0_wait);
        while (__hip_atomic_load(flag_1to0, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < s1) {
            ds_spin_backoff();
        }
        sh_p1 = peer_top64->part;
        sh_cnt1 = peer_top64->cnt;
    }
    __syncthreads();

    float m = f.wmax[0];
    for (int w = 1; w < 16; ++w) m = fmaxf(m, f.wmax[w]);
    const float m1 = sh_p1.x, e1 = sh_p1.y;
    const int cnt1 = sh_cnt1;
    m = fmaxf(m, m1);

    if (m == ninf) {
        if (tid == 0) {
            *prev = 0;
            ids[i] = 0;
            conf[i] = 1.0f;
            if (made) *made = i + 1;
        }
        if (warp == 0) reinterpret_cast<uint4*>(w1_row)[lane] = reinterpret_cast<const uint4*>(w1)[lane];
        return;
    }

    for (int t = tid; t < tiles0; t += 512) {
        const float tm = __ldcg(&part0[t].x);
        if (!(tm > ninf && tm >= m - px::kDelta)) continue;
        for (int k = 0; k < px::kPer; ++k) {
            const float2 c = __ldcg(&cand0[t * px::kPer + k]);
            if (c.x > ninf && c.x >= m - px::kDelta) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < px::kMaxCand) { f.list[p] = __float_as_int(c.y); f.lp[p] = c.x; }
            }
        }
    }
    if (tid < cnt1) {
        const float2 c = peer_top64->cand[tid];
        if (c.x > ninf && c.x >= m - px::kDelta) {
            const int p = atomicAdd(&f.cnt, 1);
            if (p < px::kMaxCand) { f.list[p] = __float_as_int(c.y); f.lp[p] = c.x; }
        }
    }
    lds_barrier();
    const int total = f.cnt;
    if (total > px::kMaxCand) {
        const int nc0 = tiles0 * px::kPer;
        const unsigned long long kth = kth_key_with_peer(f, nc0, cand0, cnt1, peer_top64->cand, m);
        if (tid == 0) f.cnt = 0;
        lds_barrier();
        for (int idx = tid; idx < nc0; idx += 512) {
            const float2 c = __ldcg(&cand0[idx]);
            if (c.x > ninf && c.x >= m - px::kDelta && px::cand_key(c) >= kth) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < px::kMaxCand) { f.list[p] = __float_as_int(c.y); f.lp[p] = c.x; }
            }
        }
        if (tid < cnt1) {
            const float2 c = peer_top64->cand[tid];
            if (c.x > ninf && c.x >= m - px::kDelta && px::cand_key(c) >= kth) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < px::kMaxCand) { f.list[p] = __float_as_int(c.y); f.lp[p] = c.x; }
            }
        }
        lds_barrier();
    }
    const int n = total < px::kMaxCand ? total : px::kMaxCand;
    int row = 0, rank = 0;
    float lp = 0.0f;
    if (tid < n) {
        row = f.list[tid];
        lp = f.lp[tid];
        for (int j = 0; j < n; ++j) rank += f.list[j] < row;
    }
    lds_barrier();
    if (tid < n) { f.list[rank] = row; f.lp[rank] = lp; }
    lds_barrier();

    for (int c = warp; c < n; c += 16) {
        const int64_t tok = token_of(f.list[c], n_tiles_total);
        const float y = exact_logit(h, tok, xh, xl, lane);
        if (lane == 0) {
            f.ex[c] = y;
            f.list[c] = (int) tok;
        }
    }
    lds_barrier();

    // Pick exact argmax and combine GPU 0 tile sums + GPU 1 collapsed (m1, e1) + exact swap.
    if (warp == 0) {
        float bv = ninf;
        int bi = 0x7fffffff;
        for (int c = lane; c < n; c += 32)
            if (f.ex[c] > bv || (f.ex[c] == bv && f.list[c] < bi)) { bv = f.ex[c]; bi = f.list[c]; }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { f.wmax[0] = bv; f.cnt = bi; }
    }
    lds_barrier();
    const float bv = f.wmax[0];
    const int bi = f.cnt;
    float sum = 0.0f;
    for (int t = tid; t < tiles0; t += 512) {
        const float2 p = __ldcg(&part0[t]);
        if (p.y > 0.0f) sum += p.y * __expf(p.x - bv);
    }
    if (tid == 0 && e1 > 0.0f) sum += e1 * __expf(m1 - bv);
    for (int c = tid; c < n; c += 512) sum += __expf(f.ex[c] - bv) - __expf(f.lp[c] - bv);
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    lds_barrier();
    if (lane == 0) f.wmax[warp] = sum;
    lds_barrier();
    const int pick = bi < 0x7fffffff ? bi : 0;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 16; ++w) tot += f.wmax[w];
        float one = 0.0f;
        for (int c = 0; c < n; ++c) if (f.list[c] == bi) one = 1.0f;
        const float prob = 1.0f / fmaxf(tot, one);
        *prev = pick;
        ids[i] = pick;
        conf[i] = prob;
        if (made) *made = i + 1;
        if (stop_flag && cutoff && i + 1 < n_drafts && prob < cutoff[i]) *stop_flag = 1;
    }
    if (warp == 0) reinterpret_cast<uint4*>(w1_row)[lane] = reinterpret_cast<const uint4*>(w1 + (int64_t) pick * kDsRank)[lane];
}

// ---- Wave B5 4C: Persistent 64-CTA Draft Loop (DEV0 & DEV1, 21->1 and 7->1 launches, ginv=0) ----

__device__ __forceinline__ void store_u32_agent(uint32_t* p, uint32_t v) {
    __hip_atomic_store(as_gptr(p), v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ uint32_t load_u32_agent(const uint32_t* p) {
    return __hip_atomic_load(as_gptr(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ void store_f32_agent(float* p, float v) {
    store_u32_agent(reinterpret_cast<uint32_t*>(p), __float_as_uint(v));
}
__device__ __forceinline__ float load_f32_agent(const float* p) {
    return __uint_as_float(load_u32_agent(reinterpret_cast<const uint32_t*>(p)));
}

__device__ __forceinline__ void grid_barrier_agent(uint32_t* bar, uint32_t& gen, int grid_size) {
    auto* bar_g = as_gptr(bar);
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
    __threadfence();
#endif
    lds_barrier();
    ++gen;
    if (threadIdx.x == 0) {
        if (__hip_atomic_fetch_add(bar_g, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT) == (uint32_t) (grid_size - 1)) {
            __hip_atomic_store(bar_g, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(bar_g + 1, gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while ((int32_t) (__hip_atomic_load(bar_g + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) - gen) < 0) {
                ds_spin_backoff();
            }
        }
    }
    lds_barrier();
}

// In-LDS radix select over 512 tile candidates when a single CTA has > kMaxCand candidates within m_b - kDelta.
__device__ __forceinline__ unsigned long long kth_key_lds512(px::Final& f, const float2* sh_cand, float m) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float ninf = __int_as_float(0xff800000);
    if (tid == 0) { f.want = 0ull; f.need = px::kMaxCand; }
    unsigned long long mask = 0ull;
    const float2 c = sh_cand[tid];
    const bool ok = (c.x > ninf && c.x >= m - px::kDelta);
    const unsigned long long k = ok ? px::cand_key(c) : 0ull;
    for (int shift = 56; shift >= 0; shift -= 8) {
        if (tid < 256) f.hist[tid] = 0;
        lds_barrier();
        const unsigned long long want = f.want;
        if (ok && (k & mask) == want) atomicAdd(&f.hist[(int) ((k >> shift) & 255u)], 1);
        lds_barrier();
        if (warp == 0) {
            int b[8], s = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) { b[j] = f.hist[255 - 8 * lane - j]; s += b[j]; }
            int incl = s;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_up(incl, o);
                if (lane >= o) incl += v;
            }
            const int need = f.need, excl = incl - s;
            if (excl < need && incl >= need) {
                int acc = excl, j = 0;
                while (acc + b[j] < need) acc += b[j++];
                f.want = want | ((unsigned long long) (255 - 8 * lane - j) << shift);
                f.need = need - acc;
            }
        }
        mask |= 255ull << shift;
        lds_barrier();
    }
    return f.want;
}

// Radix select over G CTA summaries (<= 64 cands each, GL2 SCOPE_AGENT) + optional peer top-64 in LDS.
__device__ __forceinline__ unsigned long long kth_key_summaries_agent(
    px::Final& f, int G, const DsPeerTop64Pod* summaries, const float2* sh_cta_part, const int32_t* sh_cta_cnt,
    int cnt1, const float2* sh_peer_cand, float m) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float ninf = __int_as_float(0xff800000);
    if (tid == 0) { f.want = 0ull; f.need = px::kMaxCand; }
    unsigned long long mask = 0ull;
    for (int shift = 56; shift >= 0; shift -= 8) {
        if (tid < 256) f.hist[tid] = 0;
        lds_barrier();
        const unsigned long long want = f.want;
        for (int b = 0; b < G; ++b) {
            if (!(sh_cta_part[b].x > ninf && sh_cta_part[b].x >= m - px::kDelta)) continue;
            const int cb = sh_cta_cnt[b];
            if (tid < cb) {
                const float cx = load_f32_agent(&summaries[b].cand[tid].x);
                const float cy = load_f32_agent(&summaries[b].cand[tid].y);
                if (cx > ninf && cx >= m - px::kDelta) {
                    const unsigned long long k = px::cand_key(make_float2(cx, cy));
                    if ((k & mask) == want) atomicAdd(&f.hist[(int) ((k >> shift) & 255u)], 1);
                }
            }
        }
        if (tid < cnt1) {
            const float2 c = sh_peer_cand[tid];
            if (c.x > ninf && c.x >= m - px::kDelta) {
                const unsigned long long k = px::cand_key(c);
                if ((k & mask) == want) atomicAdd(&f.hist[(int) ((k >> shift) & 255u)], 1);
            }
        }
        lds_barrier();
        if (warp == 0) {
            int b[8], s = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) { b[j] = f.hist[255 - 8 * lane - j]; s += b[j]; }
            int incl = s;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_up(incl, o);
                if (lane >= o) incl += v;
            }
            const int need = f.need, excl = incl - s;
            if (excl < need && incl >= need) {
                int acc = excl, j = 0;
                while (acc + b[j] < need) acc += b[j++];
                f.want = want | ((unsigned long long) (255 - 8 * lane - j) << shift);
                f.need = need - acc;
            }
        }
        mask |= 255ull << shift;
        lds_barrier();
    }
    return f.want;
}

// Each CTA b of G (<= 64) scores its strided fold_sc tiles and emits 1 compact DsPeerTop64Pod summary via SCOPE_AGENT.
__device__ __forceinline__ void cta_fold_summarize_hip(
    const uint4* __restrict__ wq, const uint32_t* __restrict__ sc, const float* __restrict__ approx_i,
    const float* __restrict__ fold_bp_shard, float cap, int64_t n_rows, int n_tiles_total, int tile_offset,
    int n_local_tiles, int b, int G, const int* xi, const float* xs, const float* xdd,
    float2* sh_tile_cand, float2* sh_wpart, px::Final& f, DsPeerTop64Pod* summary_dst) {
    constexpr int kNw4 = kDsRank / 64;   // 4
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float ninf = __int_as_float(0xff800000);

    sh_tile_cand[tid] = make_float2(ninf, 0.0f);
    lds_barrier();

    float m_w = ninf, e_w = 0.0f;
    const int tile_step = G * 16;
    int k_tile = 0;
#pragma unroll 1
    for (int lt = b * 16 + warp; lt < n_local_tiles; lt += tile_step, ++k_tile) {
        const int tile = tile_offset + lt;
        const int64_t local_row = (int64_t) lt * 32 + lane;
        const int64_t global_row = (int64_t) tile * 32 + lane;
        const bool real = token_of(global_row, n_tiles_total) < n_rows;
        const float fb = *as_gptr(fold_bp_shard + local_row);
        float v = ninf;
        if (real) {
            float acc = *as_gptr(approx_i + local_row) + fb;
#pragma unroll 1
            for (int j = 0; j < kNw4; ++j) {
                using u32x4_v = uint32_t __attribute__((__vector_size__(16)));
                const size_t at = ((size_t) lt * kNw4 + j) * 32 + lane;
                const u32x4_v wj = *as_gptr(reinterpret_cast<const u32x4_v*>(wq + at));
                const uint32_t sj = *as_gptr(sc + at);
                const uint32_t ww[4] = {wj[0], wj[1], wj[2], wj[3]};
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int g = 2 * j + hh;
                    int P = 0;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const uint32_t vw = ww[2 * hh + c];
                        const int4 x0 = *reinterpret_cast<const int4*>(&xi[g * 8 + c * 4]);
                        P = DP4A((int) (vw & 0x03030303u), x0.x, P);
                        P = DP4A((int) ((vw >> 2) & 0x03030303u), x0.y, P);
                        P = DP4A((int) ((vw >> 4) & 0x03030303u), x0.z, P);
                        P = DP4A((int) ((vw >> 6) & 0x03030303u), x0.w, P);
                    }
                    const float sg = __half2float(__ushort_as_half((unsigned short) (hh ? (sj >> 16) : (sj & 0xffff))));
                    acc += sg * (xdd[g] * (float) P - 1.5f * xs[g]);
                }
            }
            v = capf(acc, cap);
        }
        float mt = v;
#pragma unroll
        for (int o = 16; o; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
        float et = v > ninf ? __expf(v - mt) : 0.0f;
#pragma unroll
        for (int o = 16; o; o >>= 1) et += __shfl_xor_sync(0xffffffffu, et, o);
        if (lane == 0 && mt > ninf) {
            if (m_w == ninf) { m_w = mt; e_w = et; }
            else if (mt > m_w) { e_w = e_w * __expf(m_w - mt) + et; m_w = mt; }
            else { e_w += et * __expf(mt - m_w); }
        }
        const int slot_base = (k_tile * 16 + warp) * px::kPer;
#pragma unroll 1
        for (int k = 0; k < px::kPer; ++k) {
            float bv = v;
            int bi = lane;
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) sh_tile_cand[slot_base + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
            if (lane == bi) v = ninf;
        }
    }

    if (lane == 0) sh_wpart[warp] = make_float2(m_w, e_w);
    if (tid == 0) f.cnt = 0;
    lds_barrier();

    if (tid == 0) {
        float mb = ninf;
        for (int w = 0; w < 16; ++w) mb = fmaxf(mb, sh_wpart[w].x);
        float eb = 0.0f;
        if (mb > ninf) {
            for (int w = 0; w < 16; ++w) {
                if (sh_wpart[w].y > 0.0f) eb += sh_wpart[w].y * __expf(sh_wpart[w].x - mb);
            }
        }
        f.wmax[0] = mb;
        f.wmax[1] = eb;
    }
    lds_barrier();

    const float mb = f.wmax[0];
    const float eb = f.wmax[1];
    int cnt_b = 0;
    if (mb > ninf) {
        const float2 c = sh_tile_cand[tid];
        if (c.x > ninf && c.x >= mb - px::kDelta) {
            const int p = atomicAdd(&f.cnt, 1);
            if (p < px::kMaxCand) { f.list[p] = __float_as_int(c.y); f.lp[p] = c.x; }
        }
        lds_barrier();
        const int total = f.cnt;
        if (total > px::kMaxCand) {
            const unsigned long long kth = kth_key_lds512(f, sh_tile_cand, mb);
            if (tid == 0) f.cnt = 0;
            lds_barrier();
            if (c.x > ninf && c.x >= mb - px::kDelta && px::cand_key(c) >= kth) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < px::kMaxCand) { f.list[p] = __float_as_int(c.y); f.lp[p] = c.x; }
            }
            lds_barrier();
        }
        cnt_b = total < px::kMaxCand ? total : px::kMaxCand;
    }

    if (tid < cnt_b) {
        store_f32_agent(&summary_dst->cand[tid].x, f.lp[tid]);
        store_u32_agent(reinterpret_cast<uint32_t*>(&summary_dst->cand[tid].y), (uint32_t) f.list[tid]);
    }
    if (tid == 0) {
        store_f32_agent(&summary_dst->part.x, mb);
        store_f32_agent(&summary_dst->part.y, eb);
        store_u32_agent(reinterpret_cast<uint32_t*>(&summary_dst->cnt), (uint32_t) cnt_b);
        store_u32_agent(reinterpret_cast<uint32_t*>(&summary_dst->pad), 0u);
    }
}

struct DsDraftLoopArgs {
    const void* head;
    const void* fold;
    const float* fold_b;
    const float* fold_bp;
    const void* head_sc;
    const void* fold_sc;
    int64_t n_vocab;
    float cap;
    const float* ctx_h;
    const float* ctx_f;
    const float* bias;
    const uint16_t* w_sp;
    const uint16_t* w1;
    uint16_t* w1_row;
    float* state;
    float* latent;
    const Q81* hq;
    Q81* lat_q;
    Q81* peer_lat_q;
    const float* approx;
    int n_drafts;
    int n_tiles_total;
    int tiles0;
    DsPeerTop64Pod* cta_summary;
    uint32_t* persist_bar;
    const DsPeerTop64Pod* peer_top64;
    int32_t* ticket_0to1;
    uint32_t* seq_0_sig;
    uint32_t* flag_0to1;
    uint32_t* seq_0_wait;
    const uint32_t* flag_1to0;
    int32_t* prev;
    int32_t* ids;
    float* conf;
    int32_t* stop_flag;
    int32_t* made;
    const float* cutoff;
};

// Persistent 64-CTA draft loop on DEV0 (1-GPU & 2-GPU): collapses 3*n -> 1 launch!
__global__ void __launch_bounds__(512, 2)
dspark_draft_loop_fused_kernel(const DsDraftLoopArgs a) {
    // Union stage-disjoint LDS buffers so total static LDS stays ~7 KiB (< 8 KiB).
    __shared__ __align__(16) union {
        struct {
            float xs[2 * kDsRank];   // 2048 B
            float lat_f[32];         // 128 B
            Q81 q_one;               // 36 B
        } mk;
        float2 tile_cand[512];       // 4096 B
        struct {
            Q81 xh[kHeadNb];         // 2592 B
            Q81 xl[kFoldNb];         // 288 B
            float2 cta_part[64];     // 512 B
            int32_t cta_cnt[64];     // 256 B
            float2 peer_cand[64];    // 512 B
        } fin;                       // 4160 B
    } u;
    __shared__ __align__(16) Q81 sh_lat[kFoldNb];
    __shared__ __align__(16) int sh_xi[kDsRank / 4];
    __shared__ float sh_xs[kFoldNb], sh_xdd[kFoldNb];
    __shared__ float2 sh_wpart[16];
    __shared__ px::Final f;
    __shared__ uint32_t sh_gen0, sh_stop_chk;
    __shared__ float2 sh_p1;
    __shared__ int sh_cnt1;
    // Stage rarely-used pointers in LDS (240 B) so SGPR pressure stays well below 106 (ssp=0!).
    __shared__ DsDraftLoopArgs sa;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid == 0) sa = a;
    lds_barrier();

    const int b = (int) blockIdx.x;
    const int G = (int) gridDim.x;
    const bool use_peer = (sa.peer_lat_q != nullptr);
    const int n_drafts = sa.n_drafts;
    const int n_tiles_total = sa.n_tiles_total;
    const int tiles0 = sa.tiles0;
    const float ninf = __int_as_float(0xff800000);

    if (tid == 0) sh_gen0 = __hip_atomic_load(as_gptr(sa.persist_bar + 1), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    lds_barrier();
    uint32_t bar_gen = sh_gen0;

    for (int i = 0; i < n_drafts; ++i) {
        if (i > 0) {
            if (tid == 0) sh_stop_chk = sa.stop_flag ? load_u32_agent(reinterpret_cast<const uint32_t*>(sa.stop_flag)) : 0u;
            lds_barrier();
            if (sh_stop_chk != 0u) break;
        }

        Q81* const lat_q_i = sa.lat_q + (size_t) i * kFoldNb;
        Q81* const peer_lat_q_i = use_peer ? (sa.peer_lat_q + (size_t) i * kFoldNb) : nullptr;

        // ---- Stage 1: CTAs 0..7 run Markov recurrence + Q8_1 quantize + direct PCIe push ----
        if (b < kStepBlocks) {
            const float* const state_in = sa.state + (i & 1) * kDsRank;
            float* const state_out = sa.state + ((i + 1) & 1) * kDsRank;
            const float* const ctx_h_i = sa.ctx_h + (size_t) i * kDsRnn;
            const float* const ctx_f_p = sa.ctx_f;
            const float* const bias_p = sa.bias;
            const uint16_t* const w_sp_p = sa.w_sp;
            if (tid < kDsRank) {
                u.mk.xs[tid] = load_f32_agent(state_in + tid);
            } else {
                const int idx = tid - kDsRank;
                const uint32_t pair = load_u32_agent(reinterpret_cast<const uint32_t*>(sa.w1_row) + (idx >> 1));
                u.mk.xs[tid] = bf16f((uint16_t) ((idx & 1) ? (pair >> 16) : (pair & 0xffffu)));
            }
            lds_barrier();
#pragma unroll 1
            for (int sub = 0; sub < 2; ++sub) {
                const int j_loc = sub * 16 + warp;
                const int j = b * 32 + j_loc;
                float raw[3];
#pragma unroll 1
                for (int g = 0; g < 3; ++g) {
                    const int o = g * kDsRank + j;
                    const uint32_t* row = reinterpret_cast<const uint32_t*>(w_sp_p + (int64_t) o * 2 * kDsRank);
                    float acc = 0.f;
#pragma unroll 2
                    for (int k = lane; k < kDsRank; k += 32) {
                        const uint32_t uw = *as_gptr(row + k);
                        acc += __uint_as_float(uw << 16) * u.mk.xs[2 * k] + __uint_as_float(uw & 0xffff0000u) * u.mk.xs[2 * k + 1];
                    }
                    raw[g] = warp_sum(acc) + *as_gptr(ctx_h_i + o) + *as_gptr(ctx_f_p + o) + *as_gptr(bias_p + o);
                }
                if (lane == 0) {
                    const float gate = 1.f / (1.f + expf(-raw[0]));
                    store_f32_agent(state_out + j, gate * u.mk.xs[j] + (1.f - gate) * tanhf(raw[1]));
                    const float lv = tanhf(raw[2]);
                    *as_gptr(sa.latent + j) = lv;
                    u.mk.lat_f[j_loc] = lv;
                }
            }
            lds_barrier();
            if (warp == 0) {
                const float lv = u.mk.lat_f[lane];
                const float amax = warp_max(fabsf(lv));
                const float d = amax / 127.0f;
                const float id = d != 0.0f ? 1.0f / d : 0.0f;
                const int8_t qv = (int8_t) roundf(lv * id);
                const float orig_sum = warp_sum(lv);
                u.mk.q_one.qs[lane] = qv;
                if (lane == 0) u.mk.q_one.ds = __halves2half2(__float2half(d), __float2half(orig_sum));
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
                asm volatile("s_wait_dscnt 0x0" ::: "memory");
#else
                __syncwarp();
#endif
                if (lane < 9) {
                    const uint32_t word = reinterpret_cast<const uint32_t*>(&u.mk.q_one)[lane];
                    store_u32_agent(reinterpret_cast<uint32_t*>(lat_q_i + b) + lane, word);
                    if (peer_lat_q_i) *as_gptr(reinterpret_cast<uint32_t*>(peer_lat_q_i + b) + lane) = word;
                }
                if (peer_lat_q_i && lane == 0) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
                    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
                    __threadfence_system();
                    if (__hip_atomic_fetch_add(as_gptr(sa.ticket_0to1), 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == kStepBlocks - 1) {
                        *as_gptr(sa.ticket_0to1) = 0;
                        __hip_atomic_store(as_gptr(sa.flag_0to1 + 1), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                        __threadfence_system();
                        const uint32_t* tail = reinterpret_cast<const uint32_t*>(peer_lat_q_i + kStepBlocks) - 1;
                        const uint32_t ack = __hip_atomic_load(as_gptr(tail), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                        asm volatile("" : : "r"(ack) : "memory");
                        const uint32_t s = ++(*as_gptr(sa.seq_0_sig));
                        __hip_atomic_store(as_gptr(sa.flag_0to1), s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    }
                }
            }
        }

        // Barrier A: lat_q_i (all 8 blocks) visible in GL2 to all G CTAs.
        grid_barrier_agent(sa.persist_bar, bar_gen, G);

        // ---- Stage 2: All G CTAs score fold_sc and emit G compact summaries ----
        constexpr int kLatWords = (kFoldNb * sizeof(Q81)) / sizeof(uint32_t);   // 72
        if (tid < kLatWords) {
            reinterpret_cast<uint32_t*>(sh_lat)[tid] = load_u32_agent(reinterpret_cast<const uint32_t*>(lat_q_i) + tid);
        }
        lds_barrier();
        screen_x(sh_lat, kFoldNb, sh_xi, sh_xs, sh_xdd, tid, 512);
        lds_barrier();

        const uint4* const fold_wq = (const uint4*) sa.fold_sc;
        const uint32_t* const fold_sc = reinterpret_cast<const uint32_t*>(
            static_cast<const char*>(sa.fold_sc) + (size_t) n_tiles_total * (kDsRank / 64) * 32 * 16);
        cta_fold_summarize_hip(fold_wq, fold_sc, sa.approx + (size_t) i * tiles0 * 32, sa.fold_bp, sa.cap, sa.n_vocab,
                               n_tiles_total, 0, tiles0, b, G, sh_xi, sh_xs, sh_xdd, u.tile_cand, sh_wpart, f,
                               sa.cta_summary + b);

        // Barrier B: all G CTA summaries visible in GL2 to CTA 0.
        grid_barrier_agent(sa.persist_bar, bar_gen, G);

        // ---- Stage 3: CTA 0 merges G summaries (+ peer_top64) + exact_logit + pick + stop_flag ----
        if (b == 0) {
            DsPeerTop64Pod* const cta_sum = sa.cta_summary;
            if (tid == 0) f.cnt = 0;
            // Overlap xh/xl LDS load + G CTA summary headers with GPU 1's PCIe push.
            const Q81* const xh_g = sa.hq + (size_t) i * kHeadNb;
            for (int k = tid; k < kHeadNb * 9; k += 512) {
                const int blk = k / 9, wj = k % 9;
                reinterpret_cast<int*>(u.fin.xh + blk)[wj] = *as_gptr(reinterpret_cast<const int*>(xh_g + blk) + wj);
            }
            if (tid < kLatWords) {
                reinterpret_cast<uint32_t*>(u.fin.xl)[tid] = reinterpret_cast<const uint32_t*>(sh_lat)[tid];
            }
            if (tid < G) {
                u.fin.cta_part[tid] = make_float2(load_f32_agent(&cta_sum[tid].part.x),
                                                  load_f32_agent(&cta_sum[tid].part.y));
                u.fin.cta_cnt[tid] = (int32_t) load_u32_agent(reinterpret_cast<const uint32_t*>(&cta_sum[tid].cnt));
            }
            if (use_peer) {
                const DsPeerTop64Pod* const pt = sa.peer_top64 + i;
                if (tid == 0) {
                    const uint32_t s1 = ++(*as_gptr(sa.seq_0_wait));
                    while (__hip_atomic_load(as_gptr(sa.flag_1to0), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < s1) {
                        ds_spin_backoff();
                    }
                    sh_p1 = make_float2(*as_gptr(&pt->part.x), *as_gptr(&pt->part.y));
                    sh_cnt1 = *as_gptr(&pt->cnt);
                }
                lds_barrier();
                if (tid < sh_cnt1) {
                    u.fin.peer_cand[tid] = make_float2(*as_gptr(&pt->cand[tid].x), *as_gptr(&pt->cand[tid].y));
                }
            } else if (tid == 0) {
                sh_p1 = make_float2(ninf, 0.0f);
                sh_cnt1 = 0;
            }
            lds_barrier();

            float m = sh_p1.x;
            for (int c = 0; c < G; ++c) m = fmaxf(m, u.fin.cta_part[c].x);
            const float m1 = sh_p1.x, e1 = sh_p1.y;
            const int cnt1 = sh_cnt1;

            if (m == ninf) {
                if (tid == 0) {
                    *as_gptr(sa.prev) = 0;
                    *as_gptr(sa.ids + i) = 0;
                    *as_gptr(sa.conf + i) = 1.0f;
                    if (sa.made) *as_gptr(sa.made) = i + 1;
                }
                if (tid < 128) {
                    store_u32_agent(reinterpret_cast<uint32_t*>(sa.w1_row) + tid,
                                    *as_gptr(reinterpret_cast<const uint32_t*>(sa.w1) + tid));
                }
            } else {
                for (int c = 0; c < G; ++c) {
                    if (!(u.fin.cta_part[c].x > ninf && u.fin.cta_part[c].x >= m - px::kDelta)) continue;
                    const int cb = u.fin.cta_cnt[c];
                    if (tid < cb) {
                        const float cx = load_f32_agent(&cta_sum[c].cand[tid].x);
                        const uint32_t cy_u = load_u32_agent(reinterpret_cast<const uint32_t*>(&cta_sum[c].cand[tid].y));
                        if (cx > ninf && cx >= m - px::kDelta) {
                            const int p = atomicAdd(&f.cnt, 1);
                            if (p < px::kMaxCand) { f.list[p] = (int) cy_u; f.lp[p] = cx; }
                        }
                    }
                }
                if (tid < cnt1) {
                    const float2 pc = u.fin.peer_cand[tid];
                    if (pc.x > ninf && pc.x >= m - px::kDelta) {
                        const int p = atomicAdd(&f.cnt, 1);
                        if (p < px::kMaxCand) { f.list[p] = __float_as_int(pc.y); f.lp[p] = pc.x; }
                    }
                }
                lds_barrier();
                const int total = f.cnt;
                if (total > px::kMaxCand) {
                    const unsigned long long kth = kth_key_summaries_agent(
                        f, G, cta_sum, u.fin.cta_part, u.fin.cta_cnt, cnt1, u.fin.peer_cand, m);
                    if (tid == 0) f.cnt = 0;
                    lds_barrier();
                    for (int c = 0; c < G; ++c) {
                        if (!(u.fin.cta_part[c].x > ninf && u.fin.cta_part[c].x >= m - px::kDelta)) continue;
                        const int cb = u.fin.cta_cnt[c];
                        if (tid < cb) {
                            const float cx = load_f32_agent(&cta_sum[c].cand[tid].x);
                            const uint32_t cy_u = load_u32_agent(reinterpret_cast<const uint32_t*>(&cta_sum[c].cand[tid].y));
                            const float2 cand_v = make_float2(cx, __int_as_float((int) cy_u));
                            if (cx > ninf && cx >= m - px::kDelta && px::cand_key(cand_v) >= kth) {
                                const int p = atomicAdd(&f.cnt, 1);
                                if (p < px::kMaxCand) { f.list[p] = (int) cy_u; f.lp[p] = cx; }
                            }
                        }
                    }
                    if (tid < cnt1) {
                        const float2 pc = u.fin.peer_cand[tid];
                        if (pc.x > ninf && pc.x >= m - px::kDelta && px::cand_key(pc) >= kth) {
                            const int p = atomicAdd(&f.cnt, 1);
                            if (p < px::kMaxCand) { f.list[p] = __float_as_int(pc.y); f.lp[p] = pc.x; }
                        }
                    }
                    lds_barrier();
                }
                const int n = total < px::kMaxCand ? total : px::kMaxCand;
                int row = 0, rank = 0;
                float lp = 0.0f;
                if (tid < n) {
                    row = f.list[tid];
                    lp = f.lp[tid];
                    for (int j = 0; j < n; ++j) rank += f.list[j] < row;
                }
                lds_barrier();
                if (tid < n) { f.list[rank] = row; f.lp[rank] = lp; }
                lds_barrier();

                DsHead hd_loc;
                hd_loc.head = sa.head;
                hd_loc.fold = sa.fold;
                hd_loc.fold_b = sa.fold_b;
                hd_loc.fold_bp = sa.fold_bp;
                hd_loc.head_sc = sa.head_sc;
                hd_loc.fold_sc = sa.fold_sc;
                hd_loc.n_vocab = sa.n_vocab;
                hd_loc.cap = sa.cap;
                for (int c = warp; c < n; c += 16) {
                    const int64_t tok = token_of(f.list[c], n_tiles_total);
                    const float y = exact_logit(hd_loc, tok, u.fin.xh, u.fin.xl, lane);
                    if (lane == 0) {
                        f.ex[c] = y;
                        f.list[c] = (int) tok;
                    }
                }
                lds_barrier();

                if (warp == 0) {
                    float bv = ninf;
                    int bi = 0x7fffffff;
                    for (int c = lane; c < n; c += 32)
                        if (f.ex[c] > bv || (f.ex[c] == bv && f.list[c] < bi)) { bv = f.ex[c]; bi = f.list[c]; }
#pragma unroll
                    for (int o = 16; o; o >>= 1) {
                        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    }
                    if (lane == 0) { f.wmax[0] = bv; f.cnt = bi; }
                }
                lds_barrier();
                const float bv = f.wmax[0];
                const int bi = f.cnt;
                float sum = 0.0f;
                if (tid < G) {
                    const float2 p = u.fin.cta_part[tid];
                    if (p.y > 0.0f) sum += p.y * __expf(p.x - bv);
                }
                if (tid == 0 && e1 > 0.0f) sum += e1 * __expf(m1 - bv);
                if (tid < n) sum += __expf(f.ex[tid] - bv) - __expf(f.lp[tid] - bv);
#pragma unroll
                for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                lds_barrier();
                if (lane == 0) f.wmax[warp] = sum;
                lds_barrier();
                const int pick = bi < 0x7fffffff ? bi : 0;
                if (tid == 0) {
                    float tot = 0.0f;
                    for (int w = 0; w < 16; ++w) tot += f.wmax[w];
                    float one = 0.0f;
                    for (int c = 0; c < n; ++c) if (f.list[c] == bi) one = 1.0f;
                    const float prob = 1.0f / fmaxf(tot, one);
                    *as_gptr(sa.prev) = pick;
                    *as_gptr(sa.ids + i) = pick;
                    *as_gptr(sa.conf + i) = prob;
                    if (sa.made) *as_gptr(sa.made) = i + 1;
                    if (sa.stop_flag && sa.cutoff && i + 1 < n_drafts && prob < *as_gptr(sa.cutoff + i)) {
                        store_u32_agent(reinterpret_cast<uint32_t*>(sa.stop_flag), 1u);
                        if (use_peer) {
                            __hip_atomic_store(as_gptr(sa.flag_0to1 + 1), 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                            __threadfence_system();
                            const uint32_t ack = __hip_atomic_load(as_gptr(sa.flag_0to1 + 1), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                            asm volatile("" : : "r"(ack) : "memory");
                            const uint32_t s = ++(*as_gptr(sa.seq_0_sig));
                            __hip_atomic_store(as_gptr(sa.flag_0to1), s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                            const uint32_t s1 = ++(*as_gptr(sa.seq_0_wait));
                            while (__hip_atomic_load(as_gptr(sa.flag_1to0), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < s1) {
                                ds_spin_backoff();
                            }
                        }
                    }
                }
                if (tid < 128) {
                    store_u32_agent(reinterpret_cast<uint32_t*>(sa.w1_row) + tid,
                                    *as_gptr(reinterpret_cast<const uint32_t*>(sa.w1 + (int64_t) pick * kDsRank) + tid));
                }
            }
        }

        if (i + 1 < n_drafts) {
            // Barrier C: w1_row and stop_flag visible in GL2 to all G CTAs before iter i+1.
            grid_barrier_agent(sa.persist_bar, bar_gen, G);
        }
    }
}

// Persistent 64-CTA draft loop on DEV1 (2-GPU): collapses n -> 1 launch!
__global__ void __launch_bounds__(512, 1)
dspark_draft_loop_peer_fused_kernel(
    const uint4* __restrict__ wq, const uint32_t* __restrict__ sc, const Q81* __restrict__ lat_peer,
    Q81* __restrict__ lat_cached, const float* __restrict__ approx_shard, const float* __restrict__ fold_bp_shard,
    float cap, int64_t n_rows, int n_drafts, int n_tiles_total, int tile_offset, int n_local_tiles,
    DsPeerTop64Pod* __restrict__ cta_summary_peer, uint32_t* __restrict__ persist_bar_peer,
    DsPeerTop64Pod* __restrict__ peer_top64_dst, uint32_t* __restrict__ seq_1_wait, const uint32_t* __restrict__ flag_0to1,
    uint32_t* __restrict__ seq_1_sig, uint32_t* __restrict__ flag_1to0) {
    __shared__ __align__(16) union {
        float2 tile_cand[512];   // 4096 B
        struct {
            float2 cta_part[64];
            int32_t cta_cnt[64];
        } mrg;
    } u;
    __shared__ __align__(16) Q81 sh_lat[kFoldNb];
    __shared__ __align__(16) int sh_xi[kDsRank / 4];
    __shared__ float sh_xs[kFoldNb], sh_xdd[kFoldNb];
    __shared__ float2 sh_wpart[16];
    __shared__ px::Final f;
    __shared__ uint32_t sh_gen0, sh_stop;

    const int tid = threadIdx.x;
    const int b = (int) blockIdx.x;
    const int G = (int) gridDim.x;
    const float ninf = __int_as_float(0xff800000);
    constexpr int kLatWords = (kFoldNb * sizeof(Q81)) / sizeof(uint32_t);   // 72

    if (tid == 0) sh_gen0 = __hip_atomic_load(persist_bar_peer + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    lds_barrier();
    uint32_t bar_gen = sh_gen0;

    for (int i = 0; i < n_drafts; ++i) {
        // ---- Stage 0: CTA 0 waits on DEV0's flag_0to1 and stages 288B latent into cached VRAM ----
        if (b == 0) {
            if (tid == 0) {
                const uint32_t s = ++(*seq_1_wait);
                while (__hip_atomic_load(flag_0to1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < s) {
                    ds_spin_backoff();
                }
                sh_stop = __hip_atomic_load(flag_0to1 + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                store_u32_agent(persist_bar_peer + 2, sh_stop);
            }
            lds_barrier();
            if (sh_stop == 0u && tid < kLatWords) {
                const uint32_t w_lat = reinterpret_cast<const uint32_t*>(lat_peer + (size_t) i * kFoldNb)[tid];
                store_u32_agent(reinterpret_cast<uint32_t*>(lat_cached + (size_t) i * kFoldNb) + tid, w_lat);
            }
        }

        // Barrier 1: stop flag and cached lat_cached[i] visible to all G CTAs on DEV1.
        grid_barrier_agent(persist_bar_peer, bar_gen, G);

        if (tid == 0) sh_stop = load_u32_agent(persist_bar_peer + 2);
        lds_barrier();
        if (sh_stop != 0u) {
            if (b == 0 && tid == 0) {
                const uint32_t s1 = ++(*seq_1_sig);
                __hip_atomic_store(flag_1to0, s1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            break;
        }

        // ---- Stage 1: All G CTAs score DEV1's fold_sc shard and emit G summaries ----
        if (tid < kLatWords) {
            reinterpret_cast<uint32_t*>(sh_lat)[tid] =
                load_u32_agent(reinterpret_cast<const uint32_t*>(lat_cached + (size_t) i * kFoldNb) + tid);
        }
        lds_barrier();
        screen_x(sh_lat, kFoldNb, sh_xi, sh_xs, sh_xdd, tid, 512);
        lds_barrier();

        cta_fold_summarize_hip(wq, sc, approx_shard + (size_t) i * n_local_tiles * 32, fold_bp_shard, cap, n_rows,
                               n_tiles_total, tile_offset, n_local_tiles, b, G, sh_xi, sh_xs, sh_xdd, u.tile_cand,
                               sh_wpart, f, cta_summary_peer + b);

        // Barrier 2: all G CTA summaries visible to CTA 0 on DEV1.
        grid_barrier_agent(persist_bar_peer, bar_gen, G);

        // ---- Stage 2: CTA 0 merges G summaries -> peer_top64_dst[i] + signals DEV0 ----
        if (b == 0) {
            if (tid == 0) f.cnt = 0;
            if (tid < G) {
                u.mrg.cta_part[tid] = make_float2(load_f32_agent(&cta_summary_peer[tid].part.x),
                                                  load_f32_agent(&cta_summary_peer[tid].part.y));
                u.mrg.cta_cnt[tid] = (int32_t) load_u32_agent(reinterpret_cast<const uint32_t*>(&cta_summary_peer[tid].cnt));
            }
            lds_barrier();

            float m1 = ninf;
            for (int c = 0; c < G; ++c) m1 = fmaxf(m1, u.mrg.cta_part[c].x);
            float e1 = 0.0f;
            if (m1 > ninf) {
                for (int c = 0; c < G; ++c) {
                    if (u.mrg.cta_part[c].y > 0.0f) e1 += u.mrg.cta_part[c].y * __expf(u.mrg.cta_part[c].x - m1);
                }
            }

            int cnt1 = 0;
            if (m1 > ninf) {
                for (int c = 0; c < G; ++c) {
                    if (!(u.mrg.cta_part[c].x > ninf && u.mrg.cta_part[c].x >= m1 - px::kDelta)) continue;
                    const int cb = u.mrg.cta_cnt[c];
                    if (tid < cb) {
                        const float cx = load_f32_agent(&cta_summary_peer[c].cand[tid].x);
                        const uint32_t cy_u = load_u32_agent(reinterpret_cast<const uint32_t*>(&cta_summary_peer[c].cand[tid].y));
                        if (cx > ninf && cx >= m1 - px::kDelta) {
                            const int p = atomicAdd(&f.cnt, 1);
                            if (p < px::kMaxCand) { f.list[p] = (int) cy_u; f.lp[p] = cx; }
                        }
                    }
                }
                lds_barrier();
                const int total = f.cnt;
                if (total > px::kMaxCand) {
                    const unsigned long long kth = kth_key_summaries_agent(
                        f, G, cta_summary_peer, u.mrg.cta_part, u.mrg.cta_cnt, 0, nullptr, m1);
                    if (tid == 0) f.cnt = 0;
                    lds_barrier();
                    for (int c = 0; c < G; ++c) {
                        if (!(u.mrg.cta_part[c].x > ninf && u.mrg.cta_part[c].x >= m1 - px::kDelta)) continue;
                        const int cb = u.mrg.cta_cnt[c];
                        if (tid < cb) {
                            const float cx = load_f32_agent(&cta_summary_peer[c].cand[tid].x);
                            const uint32_t cy_u = load_u32_agent(reinterpret_cast<const uint32_t*>(&cta_summary_peer[c].cand[tid].y));
                            const float2 cand_v = make_float2(cx, __int_as_float((int) cy_u));
                            if (cx > ninf && cx >= m1 - px::kDelta && px::cand_key(cand_v) >= kth) {
                                const int p = atomicAdd(&f.cnt, 1);
                                if (p < px::kMaxCand) { f.list[p] = (int) cy_u; f.lp[p] = cx; }
                            }
                        }
                    }
                    lds_barrier();
                }
                cnt1 = total < px::kMaxCand ? total : px::kMaxCand;
            }

            DsPeerTop64Pod* const dst = peer_top64_dst + i;
            if (tid < cnt1) dst->cand[tid] = make_float2(f.lp[tid], __int_as_float(f.list[tid]));
            if (tid == 0) {
                dst->part = make_float2(m1, e1);
                dst->cnt = cnt1;
                dst->pad = 0;
            }
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
            asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
            lds_barrier();
            if (tid == 0) {
                __threadfence_system();
                const uint32_t ack = __hip_atomic_load(reinterpret_cast<const uint32_t*>(&dst->cnt),
                                                       __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                asm volatile("" : : "r"(ack) : "memory");
                const uint32_t s1 = ++(*seq_1_sig);
                __hip_atomic_store(flag_1to0, s1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    }
}

// ---- Wave B6: Default PERSIST=0 Specialist Kernels (gfx1201 SADDR, 128-CTA SoA Top-64, Fused Norm/Ctx/Markov) ----

struct alignas(16) DsFoldActPod {
    int32_t xi[kDsRank / 4];          // 64 int32s = 256 B
    float xdxs[(kDsRank / 32) * 2];   // 16 floats = 64 B
};
static_assert(sizeof(DsFoldActPod) == 320, "DsFoldActPod layout mismatch");

constexpr int kHeadReduceMaxG = 128;
struct alignas(128) DsHeadSoaPod {
    float2 part[kHeadReduceMaxG];           // 1024 B
    int32_t cnt[kHeadReduceMaxG];           // 512 B
    int32_t pad[32];                        // 128 B -> 1664 B (128-byte aligned)
    float2 cand[kHeadReduceMaxG * 64];      // 65536 B -> 67200 B
};
static_assert(sizeof(DsHeadSoaPod) <= 73728, "DsHeadSoaPod exceeds head_scr allocation floor");

template <class T>
__device__ __forceinline__ const T __attribute__((address_space(1)))* make_uniform_gptr(const T* p) {
    const uint64_t u = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32));
    return (const T __attribute__((address_space(1)))*) ((static_cast<uint64_t>(hi) << 32) | lo);
}

__device__ __forceinline__ uint16_t ds_fp16_bits(float v) {
    return __half_as_ushort(__float2half(fminf(fmaxf(v, -65504.0f), 65504.0f)));
}

__device__ __forceinline__ uint32_t half2_as_u32(half2 h) {
    uint32_t u;
    __builtin_memcpy(&u, &h, sizeof(u));
    return u;
}

__device__ __forceinline__ int warp_sum_i32(int v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor(v, m);
    return v;
}

inline bool dspark_sys_wb_enabled() {
    static const bool v = []() {
        if (const char* e = std::getenv("BASALT_DSPARK_SYS_WB")) {
            return e[0] != '\0' && !(e[0] == '0' && e[1] == '\0');
        }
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

__device__ __forceinline__ void ds_sys_wb_fence(bool sys_wb) {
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

__device__ uint32_t g_ds_step_final_sync[16] = {};

__device__ __forceinline__ float2 load_f2_g(const float2* p) {
    using f32x2_v = float __attribute__((__vector_size__(8)));
    const f32x2_v v = *as_gptr(reinterpret_cast<const f32x2_v*>(p));
    return make_float2(v[0], v[1]);
}

__device__ __forceinline__ void store_f2_g(float2* p, float2 v) {
    using f32x2_v = float __attribute__((__vector_size__(8)));
    *as_gptr(reinterpret_cast<f32x2_v*>(p)) = f32x2_v{v.x, v.y};
}

// Kernel 1: Fused block_inputs + Layer 0 attn_norm -> FP16 act_a_ (kills standalone norm_pack_f16 launch #1).
__global__ void __launch_bounds__(kThreads)
block_inputs_norm_f16_hip_kernel(const uint16_t* __restrict__ emb, const int32_t* __restrict__ meta,
                                 const float* __restrict__ norm, float eps, const float* __restrict__ mask,
                                 float* __restrict__ x, int32_t* __restrict__ pos3, int32_t* __restrict__ prev,
                                 float* __restrict__ state, const float* __restrict__ fr, int fr_cap,
                                 float* __restrict__ fr_out, const uint16_t* __restrict__ w1,
                                 uint16_t* __restrict__ w1_row, const float* __restrict__ attn_norm0,
                                 uint16_t* __restrict__ act_a_f16) {
    __shared__ float red[kThreads / 32];
    const int tid = threadIdx.x;
    const int t = (int) blockIdx.x;
    const int32_t anchor = *as_gptr(meta);
    const int32_t pos0 = *as_gptr(meta + 1);
    float* const row = x + (int64_t) t * kWidth;
    if (tid < 3) *as_gptr(pos3 + t * 3 + tid) = pos0 + t;
    if (t == 1) {
        if (tid == 0) *as_gptr(prev) = anchor;
        for (int i = tid; i < kDsRank; i += kThreads) *as_gptr(state + i) = 0.0f;
        if (tid < kDsRank / 8) {
            using u32x4_v = uint32_t __attribute__((__vector_size__(16)));
            *as_gptr(reinterpret_cast<u32x4_v*>(w1_row) + tid) =
                *as_gptr(reinterpret_cast<const u32x4_v*>(w1 + (int64_t) anchor * kDsRank) + tid);
        }
    }
    if (t == 2) {
        const float* const src = fr + (int64_t) ((pos0 - 1) % fr_cap) * kWidth;
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int c = tid + i * kThreads;
            *as_gptr(fr_out + c) = *as_gptr(src + c);
        }
    }
    float xval[kPer];
    if (t > 0) {
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int c = tid + i * kThreads;
            const float v = *as_gptr(mask + c);
            xval[i] = v;
            *as_gptr(row + c) = v;
        }
    } else {
        const uint16_t* const e = emb + (int64_t) anchor * kWidth;
        float v[kPer];
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            v[i] = bf16f(*as_gptr(e + tid + i * kThreads));
            ss = fmaf(v[i], v[i], ss);
        }
        const float inv = rsqrtf(block_sum(ss, red) / (float) kWidth + eps);
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int c = tid + i * kThreads;
            const float nv = v[i] * inv * (*as_gptr(norm + c));
            xval[i] = nv;
            *as_gptr(row + c) = nv;
        }
    }
    float ss2 = 0.0f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) ss2 = fmaf(xval[i], xval[i], ss2);
    const float inv2 = rsqrtf(block_sum(ss2, red) / (float) kWidth + eps);
    uint16_t* const out_row = act_a_f16 + (int64_t) t * kWidth;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = tid + i * kThreads;
        *as_gptr(out_row + c) = ds_fp16_bits(xval[i] * inv2 * (*as_gptr(attn_norm0 + c)));
    }
}

// Kernel 2: Fused final RMS norm + Q8_1 quant + pre-unpacked DsHeadActRowPod + coalesced uint4 PCIe dual-push.
// Eliminates standalone rms_norm_rows launch and cuts PCIe write transactions 4x (2x uint4 vs 8x uint32).
__global__ void __launch_bounds__(256)
final_norm_quant_hq_hip_kernel(const float* __restrict__ x, const float* __restrict__ norm_w, float eps, int rows,
                               float* __restrict__ h, Q81* __restrict__ hq, DsHeadActRowPod* __restrict__ hq_act,
                               DsHeadActRowPod* __restrict__ hq_act_peer, int32_t* __restrict__ ticket_0to1,
                               uint32_t* __restrict__ seq_0_sig, uint32_t* __restrict__ flag_0to1) {
    using u32x4_v = uint32_t __attribute__((__vector_size__(16)));
    using f32x2_v = float __attribute__((__vector_size__(8)));
    __shared__ float red[8];
    __shared__ __align__(16) float sh_row[kWidth];
    __shared__ __align__(16) int8_t sh_qs[8][32];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = (int) blockIdx.x;   // draft row 0..rows-1 corresponds to block row r + 1
    const float* const xr = x + (size_t) (r + 1) * kWidth;
    float* const hr = h + (size_t) (r + 1) * kWidth;

    float xv[kPer];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = tid + i * 256;
        const float v = *as_gptr(xr + c);
        xv[i] = v;
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float) kWidth + eps);
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = tid + i * 256;
        const float hv = xv[i] * inv * (*as_gptr(norm_w + c));
        *as_gptr(hr + c) = hv;
        sh_row[c] = hv;
    }
    lds_barrier();

#pragma unroll 1
    for (int step = 0; step < 9; ++step) {
        const int b = warp * 9 + step;   // 0..71
        const float v = sh_row[b * 32 + lane];
        const float amax = warp_max(fabsf(v));
        const float sum = warp_sum(v);
        const float d = basalt::kernels::q8_1_finite(amax / 127.0f);
        const int8_t q = basalt::kernels::q8_1_quant(v, d, amax);
        const half2 ds = basalt::kernels::q8_1_ds(d, sum);
        const int isum = warp_sum_i32((int) q);

        sh_qs[warp][lane] = q;
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
        asm volatile("s_wait_dscnt 0x0" ::: "memory");
#else
        __syncwarp();
#endif
        if (lane < 9) {
            const uint32_t word = (lane == 0) ? half2_as_u32(ds)
                                              : reinterpret_cast<const uint32_t*>(sh_qs[warp])[lane - 1];
            *as_gptr(reinterpret_cast<uint32_t*>(hq + (size_t) r * kHeadNb + b) + lane) = word;
        }
        if (lane < 2) {
            const u32x4_v v4 = reinterpret_cast<const u32x4_v*>(sh_qs[warp])[lane];
            *as_gptr(reinterpret_cast<u32x4_v*>(&hq_act[r].xi[b * 8]) + lane) = v4;
            if (hq_act_peer) *as_gptr(reinterpret_cast<u32x4_v*>(&hq_act_peer[r].xi[b * 8]) + lane) = v4;
        }
        if (lane == 0) {
            const float d8 = __low2float(ds);
            const f32x2_v xdxs = f32x2_v{d8, d8 * (float) isum};
            *as_gptr(reinterpret_cast<f32x2_v*>(&hq_act[r].xdxs[b * 2])) = xdxs;
            if (hq_act_peer) *as_gptr(reinterpret_cast<f32x2_v*>(&hq_act_peer[r].xdxs[b * 2])) = xdxs;
        }
    }

    if (hq_act_peer) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
        asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
        lds_barrier();
        if (tid == 0) {
            __threadfence_system();
            if (__hip_atomic_fetch_add(as_gptr(ticket_0to1), 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == rows - 1) {
                *as_gptr(ticket_0to1) = 0;
                const uint32_t* tail = reinterpret_cast<const uint32_t*>(hq_act_peer + rows) - 1;
                const uint32_t ack = __hip_atomic_load(as_gptr(tail), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                asm volatile("" : : "r"(ack) : "memory");
                const uint32_t s = ++(*as_gptr(seq_0_sig));
                __hip_atomic_store(as_gptr(flag_0to1), s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    }
}

// Kernel 3: Fused w_h (ROWS x 768 x 2304) + w_f (1 x 768 x 2304) BF16 GEMV.
// 256 CTAs x 64 threads (2 warps/CTA, 3 output rows/warp -> 256 warps/matrix = 768 rows exact).
// 0 LDS, 0 barriers, 0 global_inv, native SADDR global_load_b128 (uint4 = 8 BF16s/iter x 9 iters = 2304).
template <int ROWS>
__global__ void __launch_bounds__(64, 16)
markov_ctx_fused_hip_kernel(const float* __restrict__ hd, const float* __restrict__ frc,
                            const uint16_t* __restrict__ w_h, const uint16_t* __restrict__ w_f,
                            float* __restrict__ ctx_h, float* __restrict__ ctx_f) {
    using u32x4_v = uint32_t __attribute__((__vector_size__(16)));
    using f32x4_v = float __attribute__((__vector_size__(16)));
    constexpr int kIters = kWidth / 256;   // 9 exact iters (32 lanes x 8 BF16s = 256)
    static_assert(kWidth % 256 == 0, "kWidth must be a multiple of 256");

    const int bid = (int) blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool is_f = (bid >= 128);
    const int o0 = ((bid & 127) * 2 + warp) * 3;   // 0, 3, ..., 765 (wave-uniform!)

    const uint16_t* const W = is_f ? w_f : w_h;
    const auto* w0_g = make_uniform_gptr(reinterpret_cast<const u32x4_v*>(W + (int64_t) o0 * kWidth));
    const auto* w1_g = make_uniform_gptr(reinterpret_cast<const u32x4_v*>(W + (int64_t) (o0 + 1) * kWidth));
    const auto* w2_g = make_uniform_gptr(reinterpret_cast<const u32x4_v*>(W + (int64_t) (o0 + 2) * kWidth));

    auto dot8 = [](u32x4_v wv, f32x4_v xlo, f32x4_v xhi, float acc) -> float {
        acc = fmaf(__uint_as_float(wv[0] << 16), xlo[0], acc);
        acc = fmaf(__uint_as_float(wv[0] & 0xffff0000u), xlo[1], acc);
        acc = fmaf(__uint_as_float(wv[1] << 16), xlo[2], acc);
        acc = fmaf(__uint_as_float(wv[1] & 0xffff0000u), xlo[3], acc);
        acc = fmaf(__uint_as_float(wv[2] << 16), xhi[0], acc);
        acc = fmaf(__uint_as_float(wv[2] & 0xffff0000u), xhi[1], acc);
        acc = fmaf(__uint_as_float(wv[3] << 16), xhi[2], acc);
        acc = fmaf(__uint_as_float(wv[3] & 0xffff0000u), xhi[3], acc);
        return acc;
    };

    if (is_f) {
        const auto* xf_g = make_uniform_gptr(reinterpret_cast<const f32x4_v*>(frc));
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
#pragma clang loop unroll(disable)
        for (int it = 0; it < kIters; ++it) {
            const u32x4_v w0 = w0_g[it * 32 + lane];
            const u32x4_v w1 = w1_g[it * 32 + lane];
            const u32x4_v w2 = w2_g[it * 32 + lane];
            const f32x4_v xlo = xf_g[it * 64 + lane * 2];
            const f32x4_v xhi = xf_g[it * 64 + lane * 2 + 1];
            __builtin_amdgcn_sched_barrier(0);
            a0 = dot8(w0, xlo, xhi, a0);
            a1 = dot8(w1, xlo, xhi, a1);
            a2 = dot8(w2, xlo, xhi, a2);
            __builtin_amdgcn_sched_barrier(0);
        }
        a0 = warp_sum(a0);
        a1 = warp_sum(a1);
        a2 = warp_sum(a2);
        if (lane == 0) {
            *as_gptr(ctx_f + o0) = a0;
            *as_gptr(ctx_f + o0 + 1) = a1;
            *as_gptr(ctx_f + o0 + 2) = a2;
        }
        return;
    }

    float acc[ROWS][3];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        acc[r][0] = 0.0f;
        acc[r][1] = 0.0f;
        acc[r][2] = 0.0f;
    }
    const auto* xh_g = make_uniform_gptr(reinterpret_cast<const f32x4_v*>(hd));
#pragma clang loop unroll(disable)
    for (int it = 0; it < kIters; ++it) {
        const u32x4_v w0 = w0_g[it * 32 + lane];
        const u32x4_v w1 = w1_g[it * 32 + lane];
        const u32x4_v w2 = w2_g[it * 32 + lane];
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int xoff = r * (kWidth / 4) + it * 64 + lane * 2;
            const f32x4_v xlo = xh_g[xoff];
            const f32x4_v xhi = xh_g[xoff + 1];
            __builtin_amdgcn_sched_barrier(0);
            acc[r][0] = dot8(w0, xlo, xhi, acc[r][0]);
            acc[r][1] = dot8(w1, xlo, xhi, acc[r][1]);
            acc[r][2] = dot8(w2, xlo, xhi, acc[r][2]);
            __builtin_amdgcn_sched_barrier(0);
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const float s0 = warp_sum(acc[r][0]);
        const float s1 = warp_sum(acc[r][1]);
        const float s2 = warp_sum(acc[r][2]);
        if (lane == 0) {
            float* const out = ctx_h + (size_t) r * kDsRnn + o0;
            *as_gptr(out) = s0;
            *as_gptr(out + 1) = s1;
            *as_gptr(out + 2) = s2;
        }
    }
}

// Kernel 4 (Stage + Standalone): 8 CTAs x 512 threads (16 lanes/index, 4x uint4 SADDR loads, fused Q8_1 + DsFoldActPod
// + uint4 PCIe dual-push). Reusable both standalone (draft 0) and fused inside 8-CTA head_final_reduce_hip_kernel!
template <bool AGENT_W1>
__device__ __forceinline__ void markov_step_quant_hip_stage(
    int b, const float* __restrict__ ctx_h, const float* __restrict__ ctx_f, const float* __restrict__ bias,
    const uint16_t* __restrict__ w_sp, const uint16_t* __restrict__ w1_row, const float* __restrict__ state_in,
    float* __restrict__ state_out, float* __restrict__ latent, Q81* __restrict__ lat_q,
    DsFoldActPod* __restrict__ lat_act, DsFoldActPod* __restrict__ peer_lat_act, int32_t* __restrict__ ticket_0to1,
    uint32_t* __restrict__ seq_0_sig, uint32_t* __restrict__ flag_0to1,
    float* xs, float* sh_lat, int8_t* sh_qs, bool sys_wb) {
    using u32x4_v = uint32_t __attribute__((__vector_size__(16)));
    using f32x2_v = float __attribute__((__vector_size__(8)));
    using f32x4_v = float __attribute__((__vector_size__(16)));

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int sub = tid & 15;
    const int j_loc = tid >> 4;   // 0..31
    const int j = b * 32 + j_loc;

    if (tid < kDsRank) {
        xs[tid] = *as_gptr(state_in + tid);
    } else {
        const int idx = tid - kDsRank;
        if constexpr (AGENT_W1) {
            const uint32_t pair = load_u32_agent(reinterpret_cast<const uint32_t*>(w1_row) + (idx >> 1));
            xs[tid] = bf16f((uint16_t) ((idx & 1) ? (pair >> 16) : (pair & 0xffffu)));
        } else {
            xs[tid] = bf16f(*as_gptr(w1_row + idx));
        }
    }
    lds_barrier();

    // Within each wave32, lanes 0..15 own row (b*32 + warp*2) and lanes 16..31 own row (b*32 + warp*2 + 1).
    // Row stride = 2*kDsRank BF16s = 64 uint4s (1024 B). Base is wave-uniform -> pure SADDR global_load_b128!
    const int lane_row_u4 = (lane >> 4) * 64 + sub;
    float raw[3];
#pragma clang loop unroll(disable)
    for (int g = 0; g < 3; ++g) {
        const int o_wave = g * kDsRank + b * 32 + warp * 2;
        const auto* row_g = make_uniform_gptr(reinterpret_cast<const u32x4_v*>(w_sp + (int64_t) o_wave * 2 * kDsRank));
        const u32x4_v w0 = row_g[lane_row_u4];
        const u32x4_v w1 = row_g[lane_row_u4 + 16];
        const u32x4_v w2 = row_g[lane_row_u4 + 32];
        const u32x4_v w3 = row_g[lane_row_u4 + 48];
        __builtin_amdgcn_sched_barrier(0);
        const u32x4_v ws[4] = {w0, w1, w2, w3};
        float acc = 0.0f;
#pragma unroll
        for (int k4 = 0; k4 < 4; ++k4) {
            const int xoff = (k4 * 16 + sub) * 8;
            const f32x4_v xlo = *reinterpret_cast<const f32x4_v*>(xs + xoff);
            const f32x4_v xhi = *reinterpret_cast<const f32x4_v*>(xs + xoff + 4);
            const u32x4_v wv = ws[k4];
            acc = fmaf(__uint_as_float(wv[0] << 16), xlo[0], acc);
            acc = fmaf(__uint_as_float(wv[0] & 0xffff0000u), xlo[1], acc);
            acc = fmaf(__uint_as_float(wv[1] << 16), xlo[2], acc);
            acc = fmaf(__uint_as_float(wv[1] & 0xffff0000u), xlo[3], acc);
            acc = fmaf(__uint_as_float(wv[2] << 16), xhi[0], acc);
            acc = fmaf(__uint_as_float(wv[2] & 0xffff0000u), xhi[1], acc);
            acc = fmaf(__uint_as_float(wv[3] << 16), xhi[2], acc);
            acc = fmaf(__uint_as_float(wv[3] & 0xffff0000u), xhi[3], acc);
            __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int m = 8; m; m >>= 1) acc += __shfl_xor(acc, m);
        const int o = g * kDsRank + j;
        raw[g] = acc + *as_gptr(ctx_h + o) + *as_gptr(ctx_f + o) + *as_gptr(bias + o);
        __builtin_amdgcn_sched_barrier(0);
    }

    if (sub == 0) {
        const float gate = 1.0f / (1.0f + __expf(-raw[0]));
        *as_gptr(state_out + j) = gate * xs[j] + (1.0f - gate) * fast_tanhf_hip(raw[1]);
        const float lv = fast_tanhf_hip(raw[2]);
        *as_gptr(latent + j) = lv;
        sh_lat[j_loc] = lv;
    }
    lds_barrier();

    if (warp == 0) {
        const float lv = sh_lat[lane];
        const float amax = warp_max(fabsf(lv));
        const float sum = warp_sum(lv);
        const float d = basalt::kernels::q8_1_finite(amax / 127.0f);
        const int8_t qv = basalt::kernels::q8_1_quant(lv, d, amax);
        const half2 ds = basalt::kernels::q8_1_ds(d, sum);
        const int isum = warp_sum_i32((int) qv);

        sh_qs[lane] = qv;
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
        asm volatile("s_wait_dscnt 0x0" ::: "memory");
#else
        __syncwarp();
#endif
        if (lane < 9) {
            const uint32_t word = (lane == 0) ? half2_as_u32(ds)
                                              : reinterpret_cast<const uint32_t*>(sh_qs)[lane - 1];
            *as_gptr(reinterpret_cast<uint32_t*>(lat_q + b) + lane) = word;
        }
        if (lane < 2) {
            const u32x4_v v4 = reinterpret_cast<const u32x4_v*>(sh_qs)[lane];
            *as_gptr(reinterpret_cast<u32x4_v*>(&lat_act->xi[b * 8]) + lane) = v4;
            if (peer_lat_act) *as_gptr(reinterpret_cast<u32x4_v*>(&peer_lat_act->xi[b * 8]) + lane) = v4;
        }
        if (lane == 0) {
            const float d8 = __low2float(ds);
            const f32x2_v xdxs = f32x2_v{d8, d8 * (float) isum};
            *as_gptr(reinterpret_cast<f32x2_v*>(&lat_act->xdxs[b * 2])) = xdxs;
            if (peer_lat_act) *as_gptr(reinterpret_cast<f32x2_v*>(&peer_lat_act->xdxs[b * 2])) = xdxs;
        }
        if (peer_lat_act) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
            asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
            if (lane == 0) {
                ds_sys_wb_fence(sys_wb);
                if (__hip_atomic_fetch_add(as_gptr(ticket_0to1), 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT) == kStepBlocks - 1) {
                    *as_gptr(ticket_0to1) = 0;
                    __hip_atomic_store(as_gptr(flag_0to1 + 1), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    ds_sys_wb_fence(sys_wb);
                    const uint32_t* tail = reinterpret_cast<const uint32_t*>(peer_lat_act + 1) - 1;
                    const uint32_t ack = __hip_atomic_load(as_gptr(tail), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    asm volatile("" : : "r"(ack) : "memory");
                    const uint32_t s = ++(*as_gptr(seq_0_sig));
                    __hip_atomic_store(as_gptr(flag_0to1), s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(512)
markov_step_quant_hip_kernel(const float* __restrict__ ctx_h, const float* __restrict__ ctx_f,
                             const float* __restrict__ bias, const uint16_t* __restrict__ w_sp,
                             const uint16_t* __restrict__ w1_row, const float* __restrict__ state_in,
                             float* __restrict__ state_out, float* __restrict__ latent,
                             Q81* __restrict__ lat_q, DsFoldActPod* __restrict__ lat_act,
                             DsFoldActPod* __restrict__ peer_lat_act, int32_t* __restrict__ ticket_0to1,
                             uint32_t* __restrict__ seq_0_sig, uint32_t* __restrict__ flag_0to1,
                             const int32_t* __restrict__ stop_flag, bool sys_wb) {
    if (stop_flag && *as_gptr(stop_flag)) {
        if (peer_lat_act && blockIdx.x == 0 && threadIdx.x == 0) {
            __hip_atomic_store(as_gptr(flag_0to1 + 1), 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            ds_sys_wb_fence(sys_wb);
            const uint32_t ack = __hip_atomic_load(as_gptr(flag_0to1 + 1), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            asm volatile("" : : "r"(ack) : "memory");
            const uint32_t s = ++(*as_gptr(seq_0_sig));
            __hip_atomic_store(as_gptr(flag_0to1), s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        return;
    }
    __shared__ __align__(16) float xs[2 * kDsRank];
    __shared__ float sh_lat[32];
    __shared__ __align__(16) int8_t sh_qs[32];
    markov_step_quant_hip_stage<false>((int) blockIdx.x, ctx_h, ctx_f, bias, w_sp, w1_row, state_in, state_out,
                                       latent, lat_q, lat_act, peer_lat_act, ticket_0to1, seq_0_sig, flag_0to1,
                                       xs, sh_lat, sh_qs, sys_wb);
}

// Fast 8-group parallel radix select over G SoA CTA summaries (<= 128 CTAs x <= 64 cands) + optional peer top-64.
template <bool AGENT_LOAD>
__device__ __forceinline__ unsigned long long kth_key_soa_hip(
    px::Final& f, int G, const DsHeadSoaPod* __restrict__ soa, const float2* sh_part, const int32_t* sh_cnt,
    int cnt1, const float2* sh_peer_cand, float m) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int grp = tid >> 6, sub = tid & 63;
    const float ninf = __int_as_float(0xff800000);
    if (tid == 0) { f.want = 0ull; f.need = px::kMaxCand; }
    unsigned long long mask = 0ull;
    for (int shift = 56; shift >= 0; shift -= 8) {
        if (tid < 256) f.hist[tid] = 0;
        lds_barrier();
        const unsigned long long want = f.want;
        for (int c = grp; c < G; c += 8) {
            if (!(sh_part[c].x > ninf && sh_part[c].x >= m - px::kDelta)) continue;
            if (sub < sh_cnt[c]) {
                float2 cv;
                if constexpr (AGENT_LOAD) {
                    const float cx = load_f32_agent(&soa->cand[c * 64 + sub].x);
                    const uint32_t cy = load_u32_agent(reinterpret_cast<const uint32_t*>(&soa->cand[c * 64 + sub].y));
                    cv = make_float2(cx, __int_as_float((int) cy));
                } else {
                    cv = load_f2_g(&soa->cand[c * 64 + sub]);
                }
                if (cv.x > ninf && cv.x >= m - px::kDelta) {
                    const unsigned long long k = px::cand_key(cv);
                    if ((k & mask) == want) atomicAdd(&f.hist[(int) ((k >> shift) & 255u)], 1);
                }
            }
        }
        if (tid < cnt1) {
            const float2 cv = sh_peer_cand[tid];
            if (cv.x > ninf && cv.x >= m - px::kDelta) {
                const unsigned long long k = px::cand_key(cv);
                if ((k & mask) == want) atomicAdd(&f.hist[(int) ((k >> shift) & 255u)], 1);
            }
        }
        lds_barrier();
        if (warp == 0) {
            int b[8], s = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) { b[j] = f.hist[255 - 8 * lane - j]; s += b[j]; }
            int incl = s;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_up(incl, o);
                if (lane >= o) incl += v;
            }
            const int need = f.need, excl = incl - s;
            if (excl < need && incl >= need) {
                int acc = excl, j = 0;
                while (acc + b[j] < need) acc += b[j++];
                f.want = want | ((unsigned long long) (255 - 8 * lane - j) << shift);
                f.need = need - acc;
            }
        }
        mask |= 255ull << shift;
        lds_barrier();
    }
    return f.want;
}

// Shared unrolled SADDR fold scorer + in-CTA top-64 + (M_b, E_b) reduction.
// ACT_SCALAR=true: reads DsFoldActPod from constant scalar cache (as_cptr, DEV0); false: reads from LDS (DEV1).
// AGENT_STORE=true: writes DsHeadSoaPod via SCOPE_AGENT (DEV1 last-CTA merge); false: normal global stores (DEV0).
template <bool ACT_SCALAR, bool AGENT_STORE>
__device__ __forceinline__ void head_step_soa_cta_hip(
    const uint4* __restrict__ wq, const uint32_t* __restrict__ sc, const DsFoldActPod* act_ptr,
    const float* __restrict__ approx_shard, const float* __restrict__ fold_bp_shard, float cap, int64_t n_rows,
    int n_tiles_total, int tile_offset, int n_local_tiles, int b, int G,
    float2* sh_tile_cand, float2* sh_wpart, px::Final& f, DsHeadSoaPod* __restrict__ soa_dst) {
    constexpr int kNw4 = kDsRank / 64;   // 4
    using i32x4_v = int32_t __attribute__((__vector_size__(16)));
    using f32x2_v = float __attribute__((__vector_size__(8)));
    using u32x4_v = uint32_t __attribute__((__vector_size__(16)));

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float ninf = __int_as_float(0xff800000);

    sh_tile_cand[tid] = make_float2(ninf, 0.0f);
    lds_barrier();

    float m_w = ninf, e_w = 0.0f;
    const int tile_step = G * 16;
    int k_tile = 0;
#pragma unroll 1
    for (int lt = b * 16 + warp; lt < n_local_tiles; lt += tile_step, ++k_tile) {
        const int tile = tile_offset + lt;
        const int64_t global_row = (int64_t) tile * 32 + lane;
        const bool real = token_of(global_row, n_tiles_total) < n_rows;

        // Wave-uniform SADDR bases + 2-stage software-pipelined j=0..3 (full MLP, vgpr <= 64, 2 CTAs/CU!).
        const auto* wq_t = make_uniform_gptr(reinterpret_cast<const u32x4_v*>(wq) + (size_t) lt * kNw4 * 32);
        const auto* sc_t = make_uniform_gptr(sc + (size_t) lt * kNw4 * 32);
        const auto* ap_t = make_uniform_gptr(approx_shard + (size_t) lt * 32);
        const auto* fb_t = make_uniform_gptr(fold_bp_shard + (size_t) lt * 32);

        u32x4_v w_cur = wq_t[lane];
        uint32_t s_cur = sc_t[lane];
        const float apv = ap_t[lane];
        const float fbv = fb_t[lane];
        float acc = apv + fbv;

#pragma clang loop unroll(disable)
        for (int j = 0; j < kNw4; ++j) {
            u32x4_v w_nxt = u32x4_v{0u, 0u, 0u, 0u};
            uint32_t s_nxt = 0u;
            if (j + 1 < kNw4) {
                w_nxt = wq_t[(j + 1) * 32 + lane];
                s_nxt = sc_t[(j + 1) * 32 + lane];
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int g = 2 * j + hh;
                i32x4_v x0, x1;
                f32x2_v xd;
                if constexpr (ACT_SCALAR) {
                    const auto* ac = as_cptr(act_ptr);
                    x0 = *reinterpret_cast<const i32x4_v __attribute__((address_space(4)))*>(&ac->xi[g * 8]);
                    x1 = *reinterpret_cast<const i32x4_v __attribute__((address_space(4)))*>(&ac->xi[g * 8 + 4]);
                    xd = *reinterpret_cast<const f32x2_v __attribute__((address_space(4)))*>(&ac->xdxs[g * 2]);
                } else {
                    x0 = *reinterpret_cast<const i32x4_v*>(&act_ptr->xi[g * 8]);
                    x1 = *reinterpret_cast<const i32x4_v*>(&act_ptr->xi[g * 8 + 4]);
                    xd = *reinterpret_cast<const f32x2_v*>(&act_ptr->xdxs[g * 2]);
                }
                const uint32_t v0 = hh ? w_cur[2] : w_cur[0];
                const uint32_t v1 = hh ? w_cur[3] : w_cur[1];
                int P = 0;
                P = DP4A((int) (v0 & 0x03030303u), x0[0], P);
                P = DP4A((int) ((v0 >> 2) & 0x03030303u), x0[1], P);
                P = DP4A((int) ((v0 >> 4) & 0x03030303u), x0[2], P);
                P = DP4A((int) ((v0 >> 6) & 0x03030303u), x0[3], P);
                P = DP4A((int) (v1 & 0x03030303u), x1[0], P);
                P = DP4A((int) ((v1 >> 2) & 0x03030303u), x1[1], P);
                P = DP4A((int) ((v1 >> 4) & 0x03030303u), x1[2], P);
                P = DP4A((int) ((v1 >> 6) & 0x03030303u), x1[3], P);
                const float sg = __half2float(__ushort_as_half((unsigned short) (hh ? (s_cur >> 16) : (s_cur & 0xffffu))));
                acc += sg * (xd[0] * (float) P - 1.5f * xd[1]);
            }
            __builtin_amdgcn_sched_barrier(0);
            w_cur = w_nxt;
            s_cur = s_nxt;
        }
        float v = real ? capf(acc, cap) : ninf;
        float mt = v;
#pragma unroll
        for (int o = 16; o; o >>= 1) mt = fmaxf(mt, __shfl_xor(mt, o));
        float et = v > ninf ? __expf(v - mt) : 0.0f;
#pragma unroll
        for (int o = 16; o; o >>= 1) et += __shfl_xor(et, o);
        if (lane == 0 && mt > ninf) {
            if (m_w == ninf) { m_w = mt; e_w = et; }
            else if (mt > m_w) { e_w = e_w * __expf(m_w - mt) + et; m_w = mt; }
            else { e_w += et * __expf(mt - m_w); }
        }
        const int slot_base = (k_tile * 16 + warp) * px::kPer;
#pragma unroll 1
        for (int k = 0; k < px::kPer; ++k) {
            float bv = v;
            int bi = lane;
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor(bv, o);
                const int oi = __shfl_xor(bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) sh_tile_cand[slot_base + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
            if (lane == bi) v = ninf;
        }
    }

    if (lane == 0) sh_wpart[warp] = make_float2(m_w, e_w);
    if (tid == 0) f.cnt = 0;
    lds_barrier();

    if (warp == 0) {
        const float wm = (lane < 16) ? sh_wpart[lane].x : ninf;
        const float we = (lane < 16) ? sh_wpart[lane].y : 0.0f;
        float mb = wm;
#pragma unroll
        for (int o = 8; o; o >>= 1) mb = fmaxf(mb, __shfl_xor(mb, o));
        float eb = (lane < 16 && we > 0.0f && mb > ninf) ? (we * __expf(wm - mb)) : 0.0f;
#pragma unroll
        for (int o = 8; o; o >>= 1) eb += __shfl_xor(eb, o);
        if (lane == 0) { f.wmax[0] = mb; f.wmax[1] = eb; }
    }
    lds_barrier();

    const float mb = f.wmax[0];
    const float eb = f.wmax[1];
    int cnt_b = 0;
    if (mb > ninf) {
        const float2 c = sh_tile_cand[tid];
        if (c.x > ninf && c.x >= mb - px::kDelta) {
            const int p = atomicAdd(&f.cnt, 1);
            if (p < px::kMaxCand) { f.list[p] = __float_as_int(c.y); f.lp[p] = c.x; }
        }
        lds_barrier();
        const int total = f.cnt;
        if (total > px::kMaxCand) {
            const unsigned long long kth = kth_key_lds512(f, sh_tile_cand, mb);
            if (tid == 0) f.cnt = 0;
            lds_barrier();
            if (c.x > ninf && c.x >= mb - px::kDelta && px::cand_key(c) >= kth) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < px::kMaxCand) { f.list[p] = __float_as_int(c.y); f.lp[p] = c.x; }
            }
            lds_barrier();
        }
        cnt_b = total < px::kMaxCand ? total : px::kMaxCand;
    }

    if constexpr (AGENT_STORE) {
        if (tid < cnt_b) {
            store_f32_agent(&soa_dst->cand[b * 64 + tid].x, f.lp[tid]);
            store_u32_agent(reinterpret_cast<uint32_t*>(&soa_dst->cand[b * 64 + tid].y), (uint32_t) f.list[tid]);
        }
        if (tid == 0) {
            store_f32_agent(&soa_dst->part[b].x, mb);
            store_f32_agent(&soa_dst->part[b].y, eb);
            store_u32_agent(reinterpret_cast<uint32_t*>(&soa_dst->cnt[b]), (uint32_t) cnt_b);
        }
    } else {
        if (tid < cnt_b) {
            store_f2_g(&soa_dst->cand[b * 64 + tid], make_float2(f.lp[tid], __int_as_float(f.list[tid])));
        }
        if (tid == 0) {
            store_f2_g(&soa_dst->part[b], make_float2(mb, eb));
            *as_gptr(&soa_dst->cnt[b]) = cnt_b;
        }
    }
}

// Kernel 5: DEV0 128-CTA SoA local top-64 + (M_b, E_b) reduction (BOTH 1-GPU & 2-GPU, 0 global_inv, 0 screen_x!).
__global__ void __launch_bounds__(512, 2)
head_step_reduce_hip_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                            const DsFoldActPod* __restrict__ lat_act, const float* __restrict__ approx_shard,
                            const float* __restrict__ fold_bp_shard, float cap, int64_t n_rows, int n_tiles_total,
                            int tile_offset, int n_local_tiles, DsHeadSoaPod* __restrict__ head_soa_dst,
                            const int32_t* __restrict__ stop_flag) {
    if (stop_flag && *as_gptr(stop_flag)) return;
    __shared__ __align__(16) float2 sh_tile_cand[512];
    __shared__ float2 sh_wpart[16];
    __shared__ px::Final f;
    head_step_soa_cta_hip<true, false>(wq, sc, lat_act, approx_shard, fold_bp_shard, cap, n_rows, n_tiles_total,
                                       tile_offset, n_local_tiles, (int) blockIdx.x, (int) gridDim.x,
                                       sh_tile_cand, sh_wpart, f, head_soa_dst);
}

// 1-CTA wait + copy kernel on DEV1: polls SCOPE_SYS flag_0to1 with 1 CU (and s_sleep backoff) and stages DsFoldActPod into GL2.
__global__ void __launch_bounds__(128)
head_step_peer_wait_copy_hip_kernel(const DsFoldActPod* __restrict__ lat_act_peer,
                                     DsFoldActPod* __restrict__ lat_act_cached,
                                     uint32_t* __restrict__ lat_cached_seq,
                                     uint32_t* __restrict__ seq_1_wait,
                                     const uint32_t* __restrict__ flag_0to1,
                                     uint32_t* __restrict__ seq_1_sig,
                                     uint32_t* __restrict__ flag_1to0) {
    __shared__ uint32_t sh_stop;
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        const uint32_t s = *as_gptr(seq_1_wait) + 1u;
        while (__hip_atomic_load(as_gptr(flag_0to1), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < s) {
            ds_spin_backoff();
        }
        const uint32_t stop = __hip_atomic_load(as_gptr(flag_0to1 + 1), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        *as_gptr(seq_1_wait) = s;
        __hip_atomic_store(as_gptr(lat_cached_seq + 1), stop, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        sh_stop = stop;
        if (stop != 0u) {
            const uint32_t s1 = ++(*as_gptr(seq_1_sig));
            __hip_atomic_store(as_gptr(flag_1to0), s1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
    lds_barrier();
    if (sh_stop != 0u) return;
    constexpr int kActWords = (int) (sizeof(DsFoldActPod) / sizeof(uint32_t));   // 80 words
    if (tid < kActWords) {
        store_u32_agent(reinterpret_cast<uint32_t*>(lat_act_cached) + tid,
                        *as_gptr(reinterpret_cast<const uint32_t*>(lat_act_peer) + tid));
    }
}

// Kernel 6: DEV1 128-CTA SoA local top-64 + last-CTA 8-group parallel merge -> 528B peer_top64_dst (0 local ginv!).
__global__ void __launch_bounds__(512, 2)
head_step_peer_reduce_hip_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                                 const DsFoldActPod* __restrict__ lat_act_cached,
                                 const uint32_t* __restrict__ lat_cached_seq, const float* __restrict__ approx_shard,
                                 const float* __restrict__ fold_bp_shard, float cap, int64_t n_rows, int n_tiles_total,
                                 int tile_offset, int n_local_tiles, DsHeadSoaPod* __restrict__ head_soa_local,
                                 DsPeerTop64Pod* __restrict__ peer_top64_dst, int32_t* __restrict__ ticket_1,
                                 uint32_t* __restrict__ seq_1_sig, uint32_t* __restrict__ flag_1to0) {
    __shared__ __align__(16) union {
        float2 tile_cand[512];   // 4096 B
        struct {
            float2 part[kHeadReduceMaxG];
            int32_t cnt[kHeadReduceMaxG];
        } mrg;                   // 1536 B
    } u;
    __shared__ __align__(16) DsFoldActPod sh_act;
    __shared__ float2 sh_wpart[16];
    __shared__ px::Final f;
    __shared__ uint32_t sh_stop;
    __shared__ int sh_last;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int b = (int) blockIdx.x;
    const int G = (int) gridDim.x;
    const float ninf = __int_as_float(0xff800000);

    if (tid == 0) {
        sh_stop = __hip_atomic_load(as_gptr(lat_cached_seq + 1), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    }
    lds_barrier();
    if (sh_stop != 0u) return;

    constexpr int kActWords = (int) (sizeof(DsFoldActPod) / sizeof(uint32_t));   // 80 words
    if (tid < kActWords) {
        reinterpret_cast<uint32_t*>(&sh_act)[tid] =
            load_u32_agent(reinterpret_cast<const uint32_t*>(lat_act_cached) + tid);
    }
    lds_barrier();

    head_step_soa_cta_hip<false, true>(wq, sc, &sh_act, approx_shard, fold_bp_shard, cap, n_rows, n_tiles_total,
                                       tile_offset, n_local_tiles, b, G, u.tile_cand, sh_wpart, f, head_soa_local);

#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
    lds_barrier();
    if (tid == 0) sh_last = (__hip_atomic_fetch_add(as_gptr(ticket_1), 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == G - 1);
    lds_barrier();
    if (!sh_last) return;

    if (tid == 0) {
        *as_gptr(ticket_1) = 0;
        f.cnt = 0;
    }
    if (tid < G) {
        u.mrg.part[tid] = make_float2(load_f32_agent(&head_soa_local->part[tid].x),
                                      load_f32_agent(&head_soa_local->part[tid].y));
        u.mrg.cnt[tid] = (int32_t) load_u32_agent(reinterpret_cast<const uint32_t*>(&head_soa_local->cnt[tid]));
    }
    lds_barrier();

    float mv = (tid < G) ? u.mrg.part[tid].x : ninf;
#pragma unroll
    for (int o = 16; o; o >>= 1) mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, o));
    if (lane == 0 && warp < 4) f.wmax[warp] = mv;
    lds_barrier();
    float m1 = f.wmax[0];
#pragma unroll
    for (int w = 1; w < 4; ++w) m1 = fmaxf(m1, f.wmax[w]);

    float ev = (tid < G && m1 > ninf && u.mrg.part[tid].y > 0.0f) ? (u.mrg.part[tid].y * __expf(u.mrg.part[tid].x - m1)) : 0.0f;
#pragma unroll
    for (int o = 16; o; o >>= 1) ev += __shfl_xor_sync(0xffffffffu, ev, o);
    lds_barrier();
    if (lane == 0 && warp < 4) f.wmax[warp] = ev;
    lds_barrier();
    const float e1 = f.wmax[0] + f.wmax[1] + f.wmax[2] + f.wmax[3];

    int cnt1 = 0;
    if (m1 > ninf) {
        const int grp = tid >> 6, sub = tid & 63;
        for (int c = grp; c < G; c += 8) {
            if (!(u.mrg.part[c].x > ninf && u.mrg.part[c].x >= m1 - px::kDelta)) continue;
            if (sub < u.mrg.cnt[c]) {
                const float cx = load_f32_agent(&head_soa_local->cand[c * 64 + sub].x);
                const uint32_t cy = load_u32_agent(reinterpret_cast<const uint32_t*>(&head_soa_local->cand[c * 64 + sub].y));
                if (cx > ninf && cx >= m1 - px::kDelta) {
                    const int p = atomicAdd(&f.cnt, 1);
                    if (p < px::kMaxCand) { f.list[p] = (int) cy; f.lp[p] = cx; }
                }
            }
        }
        lds_barrier();
        const int total = f.cnt;
        if (total > px::kMaxCand) {
            const unsigned long long kth = kth_key_soa_hip<true>(f, G, head_soa_local, u.mrg.part, u.mrg.cnt, 0, nullptr, m1);
            if (tid == 0) f.cnt = 0;
            lds_barrier();
            for (int c = grp; c < G; c += 8) {
                if (!(u.mrg.part[c].x > ninf && u.mrg.part[c].x >= m1 - px::kDelta)) continue;
                if (sub < u.mrg.cnt[c]) {
                    const float cx = load_f32_agent(&head_soa_local->cand[c * 64 + sub].x);
                    const uint32_t cy = load_u32_agent(reinterpret_cast<const uint32_t*>(&head_soa_local->cand[c * 64 + sub].y));
                    const float2 cv = make_float2(cx, __int_as_float((int) cy));
                    if (cx > ninf && cx >= m1 - px::kDelta && px::cand_key(cv) >= kth) {
                        const int p = atomicAdd(&f.cnt, 1);
                        if (p < px::kMaxCand) { f.list[p] = (int) cy; f.lp[p] = cx; }
                    }
                }
            }
            lds_barrier();
        }
        cnt1 = total < px::kMaxCand ? total : px::kMaxCand;
    }

    if (tid < cnt1) store_f2_g(&peer_top64_dst->cand[tid], make_float2(f.lp[tid], __int_as_float(f.list[tid])));
    if (tid == 0) {
        store_f2_g(&peer_top64_dst->part, make_float2(m1, e1));
        *as_gptr(&peer_top64_dst->cnt) = cnt1;
        *as_gptr(&peer_top64_dst->pad) = 0;
    }
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
    lds_barrier();
    if (tid == 0) {
        __threadfence_system();
        const uint32_t ack = __hip_atomic_load(as_gptr(reinterpret_cast<const uint32_t*>(&peer_top64_dst->cnt)),
                                               __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        asm volatile("" : : "r"(ack) : "memory");
        const uint32_t s1 = ++(*as_gptr(seq_1_sig));
        __hip_atomic_store(as_gptr(flag_1to0), s1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// Unrolled Q8_0 . Q8_1 exact dot product (zero flat ops, 3x load pipelining on 72-block head!).
template <int NB, int UNROLL>
__device__ __forceinline__ float q80_dot_hip(const uint8_t* __restrict__ w, const Q81* x, int lane) {
    const int k = 2 * (lane & 3);
    float s = 0.0f;
#pragma unroll UNROLL
    for (int it = 0; it < NB / 8; ++it) {
        const int b = (lane >> 2) + it * 8;
        const uint8_t* const blk = w + (size_t) b * kQ8Block;
        const auto* qp = as_gptr(reinterpret_cast<const uint16_t*>(blk + 2));
        const int w0 = (int) qp[2 * k] | ((int) qp[2 * k + 1] << 16);
        const int w1 = (int) qp[2 * k + 2] | ((int) qp[2 * k + 3] << 16);
        const uint16_t d_u = *as_gptr(reinterpret_cast<const uint16_t*>(blk));
        const int* const xq = reinterpret_cast<const int*>(x[b].qs);
        int sumi = DP4A(w0, xq[k], 0);
        sumi = DP4A(w1, xq[k + 1], sumi);
        s = fmaf(__half2float(__ushort_as_half(d_u)) * __low2float(x[b].ds), (float) sumi, s);
    }
    return warp_sum(s);
}

__device__ __forceinline__ float exact_logit_hip(const DsHead& h, int64_t v, const Q81* xh, const Q81* xl, int lane) {
    const float a = q80_dot_hip<kHeadNb, 3>(static_cast<const uint8_t*>(h.head) + v * kQ8Row, xh, lane);
    const float b = q80_dot_hip<kFoldNb, 1>(static_cast<const uint8_t*>(h.fold) + v * kFoldRow, xl, lane);
    const float fb = *as_gptr(h.fold_b + v);
    return capf(a + b + fb, h.cap);
}

struct DsHeadFinalReduceArgs {
    DsHead h;
    const Q81* xh_g;
    const Q81* xl_g;
    int i;
    int n_drafts;
    int n_tiles_total;
    int grid_g;
    const DsHeadSoaPod* head_soa;
    const DsPeerTop64Pod* peer_top64;
    uint32_t* seq_0_wait;
    const uint32_t* flag_1to0;
    int32_t* prev;
    int32_t* ids;
    float* conf;
    const uint16_t* w1;
    uint16_t* w1_row;
    int32_t* stop_flag;
    int32_t* made;
    const float* cutoff;
    const float* next_ctx_h;
    const float* ctx_f;
    const float* rnn_b;
    const uint16_t* w_sp;
    const float* next_state_in;
    float* next_state_out;
    float* latent;
    Q81* next_lat_q;
    DsFoldActPod* next_lat_act;
    DsFoldActPod* next_peer_lat_act;
    int32_t* ticket_0to1;
    uint32_t* seq_0_sig;
    uint32_t* flag_0to1;
    uint32_t* pick_bar;
    bool sys_wb;
};

struct DsHeadStepFinalArgs {
    const uint4* fold_wq;
    const uint32_t* fold_sc;
    const DsFoldActPod* lat_act;
    const float* approx_shard;
    const float* fold_bp_shard;
    int tile_offset;
    int n_local_tiles;
    DsHeadSoaPod* head_soa_mut;
    DsHeadFinalReduceArgs fin;
};

struct DsFinSmem {
    Q81 xh[kHeadNb];                   // 2592 B
    Q81 xl[kFoldNb];                   //  288 B
    float2 cta_part[kHeadReduceMaxG];  // 1024 B
    int32_t cta_cnt[kHeadReduceMaxG];  //  512 B
    float2 peer_cand[64];              //  512 B
    px::Final f;                       // 2144 B
};

struct DsMkSmem {
    float xs[2 * kDsRank];             // 2048 B
    float sh_lat[32];                  //  128 B
    int8_t sh_qs[32];                  //   32 B
};

template <bool FUSE_NEXT_MARKOV>
__device__ __forceinline__ void head_final_early_stop_hip(const DsHeadFinalReduceArgs& a, int b, int tid) {
    const bool use_peer = (a.peer_top64 != nullptr);
    if (b == 0 && tid == 0) {
        if (use_peer) {
            const uint32_t s1 = ++(*as_gptr(a.seq_0_wait));
            while (__hip_atomic_load(as_gptr(a.flag_1to0), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < s1) {
                ds_spin_backoff();
            }
        }
        if constexpr (FUSE_NEXT_MARKOV) {
            if (use_peer) {
                __hip_atomic_store(as_gptr(a.flag_0to1 + 1), 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                ds_sys_wb_fence(a.sys_wb);
                const uint32_t ack = __hip_atomic_load(as_gptr(a.flag_0to1 + 1), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                asm volatile("" : : "r"(ack) : "memory");
                const uint32_t s = ++(*as_gptr(a.seq_0_sig));
                __hip_atomic_store(as_gptr(a.flag_0to1), s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    }
}

template <bool FUSE_NEXT_MARKOV, bool AGENT_SOA>
__device__ __forceinline__ bool head_final_cta0_hip(
    const DsHeadFinalReduceArgs& a, DsFinSmem& fin, float2& sh_p1, int& sh_cnt1) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bool use_peer = (a.peer_top64 != nullptr);
    const float ninf = __int_as_float(0xff800000);
    const int G = a.grid_g;
    bool trigger_stop = false;

    if (tid == 0) fin.f.cnt = 0;
    for (int k = tid; k < (kHeadNb + kFoldNb) * 9; k += 512) {
        const int blk = k / 9, wj = k % 9;
        const int* src = reinterpret_cast<const int*>(blk < kHeadNb ? a.xh_g + blk : a.xl_g + (blk - kHeadNb));
        int* dst = reinterpret_cast<int*>(blk < kHeadNb ? fin.xh + blk : fin.xl + (blk - kHeadNb));
        dst[wj] = *as_gptr(src + wj);
    }
    if (tid < G) {
        if constexpr (AGENT_SOA) {
            fin.cta_part[tid] = make_float2(load_f32_agent(&a.head_soa->part[tid].x),
                                            load_f32_agent(&a.head_soa->part[tid].y));
            fin.cta_cnt[tid] = (int32_t) load_u32_agent(reinterpret_cast<const uint32_t*>(&a.head_soa->cnt[tid]));
        } else {
            fin.cta_part[tid] = load_f2_g(&a.head_soa->part[tid]);
            fin.cta_cnt[tid] = *as_gptr(&a.head_soa->cnt[tid]);
        }
    }
    if (use_peer) {
        if (tid == 0) {
            const uint32_t s1 = ++(*as_gptr(a.seq_0_wait));
            while (__hip_atomic_load(as_gptr(a.flag_1to0), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < s1) {
                ds_spin_backoff();
            }
            sh_p1 = load_f2_g(&a.peer_top64->part);
            sh_cnt1 = *as_gptr(&a.peer_top64->cnt);
        }
        lds_barrier();
        if (tid < sh_cnt1) fin.peer_cand[tid] = load_f2_g(&a.peer_top64->cand[tid]);
    } else if (tid == 0) {
        sh_p1 = make_float2(ninf, 0.0f);
        sh_cnt1 = 0;
    }
    lds_barrier();

    const float m1 = sh_p1.x, e1 = sh_p1.y;
    const int cnt1 = sh_cnt1;
    float mv = (tid < G) ? fin.cta_part[tid].x : ninf;
    if (tid == 0) mv = fmaxf(mv, m1);
#pragma unroll
    for (int o = 16; o; o >>= 1) mv = fmaxf(mv, __shfl_xor(mv, o));
    if (lane == 0 && warp < 4) fin.f.wmax[warp] = mv;
    lds_barrier();
    float m = fin.f.wmax[0];
#pragma unroll
    for (int w = 1; w < 4; ++w) m = fmaxf(m, fin.f.wmax[w]);

    if (m == ninf) {
        if (tid == 0) {
            *as_gptr(a.prev) = 0;
            *as_gptr(a.ids + a.i) = 0;
            *as_gptr(a.conf + a.i) = 1.0f;
            if (a.made) *as_gptr(a.made) = a.i + 1;
            if (a.stop_flag && a.cutoff && a.i + 1 < a.n_drafts && 1.0f < *as_gptr(a.cutoff + a.i)) {
                if constexpr (!FUSE_NEXT_MARKOV) *as_gptr(a.stop_flag) = 1;
                trigger_stop = true;
            }
        }
        if constexpr (FUSE_NEXT_MARKOV) {
            if (tid < 128) {
                store_u32_agent(reinterpret_cast<uint32_t*>(a.w1_row) + tid,
                                *as_gptr(reinterpret_cast<const uint32_t*>(a.w1) + tid));
            }
        } else {
            if (warp == 0) {
                using u32x4_v = uint32_t __attribute__((__vector_size__(16)));
                *as_gptr(reinterpret_cast<u32x4_v*>(a.w1_row) + lane) =
                    *as_gptr(reinterpret_cast<const u32x4_v*>(a.w1) + lane);
            }
        }
        return trigger_stop;
    }

    auto load_cand = [&](int c, int sub) -> float2 {
        if constexpr (AGENT_SOA) {
            const float cx = load_f32_agent(&a.head_soa->cand[c * 64 + sub].x);
            const uint32_t cy = load_u32_agent(reinterpret_cast<const uint32_t*>(&a.head_soa->cand[c * 64 + sub].y));
            return make_float2(cx, __int_as_float((int) cy));
        } else {
            return load_f2_g(&a.head_soa->cand[c * 64 + sub]);
        }
    };

    const int grp = tid >> 6, sub = tid & 63;
    for (int c = grp; c < G; c += 8) {
        if (!(fin.cta_part[c].x > ninf && fin.cta_part[c].x >= m - px::kDelta)) continue;
        if (sub < fin.cta_cnt[c]) {
            const float2 cv = load_cand(c, sub);
            if (cv.x > ninf && cv.x >= m - px::kDelta) {
                const int p = atomicAdd(&fin.f.cnt, 1);
                if (p < px::kMaxCand) { fin.f.list[p] = __float_as_int(cv.y); fin.f.lp[p] = cv.x; }
            }
        }
    }
    if (tid < cnt1) {
        const float2 pc = fin.peer_cand[tid];
        if (pc.x > ninf && pc.x >= m - px::kDelta) {
            const int p = atomicAdd(&fin.f.cnt, 1);
            if (p < px::kMaxCand) { fin.f.list[p] = __float_as_int(pc.y); fin.f.lp[p] = pc.x; }
        }
    }
    lds_barrier();
    const int total = fin.f.cnt;
    if (total > px::kMaxCand) {
        const unsigned long long kth = kth_key_soa_hip<AGENT_SOA>(
            fin.f, G, a.head_soa, fin.cta_part, fin.cta_cnt, cnt1, fin.peer_cand, m);
        if (tid == 0) fin.f.cnt = 0;
        lds_barrier();
        for (int c = grp; c < G; c += 8) {
            if (!(fin.cta_part[c].x > ninf && fin.cta_part[c].x >= m - px::kDelta)) continue;
            if (sub < fin.cta_cnt[c]) {
                const float2 cv = load_cand(c, sub);
                if (cv.x > ninf && cv.x >= m - px::kDelta && px::cand_key(cv) >= kth) {
                    const int p = atomicAdd(&fin.f.cnt, 1);
                    if (p < px::kMaxCand) { fin.f.list[p] = __float_as_int(cv.y); fin.f.lp[p] = cv.x; }
                }
            }
        }
        if (tid < cnt1) {
            const float2 pc = fin.peer_cand[tid];
            if (pc.x > ninf && pc.x >= m - px::kDelta && px::cand_key(pc) >= kth) {
                const int p = atomicAdd(&fin.f.cnt, 1);
                if (p < px::kMaxCand) { fin.f.list[p] = __float_as_int(pc.y); fin.f.lp[p] = pc.x; }
            }
        }
        lds_barrier();
    }

    const int n = total < px::kMaxCand ? total : px::kMaxCand;
    int row = 0, rank = 0;
    float lp = 0.0f;
    if (tid < n) {
        row = fin.f.list[tid];
        lp = fin.f.lp[tid];
        for (int j = 0; j < n; ++j) rank += fin.f.list[j] < row;
    }
    lds_barrier();
    if (tid < n) { fin.f.list[rank] = row; fin.f.lp[rank] = lp; }
    lds_barrier();

    for (int c = warp; c < n; c += 16) {
        const int64_t tok = token_of(fin.f.list[c], a.n_tiles_total);
        const float y = exact_logit_hip(a.h, tok, fin.xh, fin.xl, lane);
        if (lane == 0) {
            fin.f.ex[c] = y;
            fin.f.list[c] = (int) tok;
        }
    }
    lds_barrier();

    if (warp == 0) {
        float bv = ninf;
        int bi = 0x7fffffff;
        for (int c = lane; c < n; c += 32)
            if (fin.f.ex[c] > bv || (fin.f.ex[c] == bv && fin.f.list[c] < bi)) {
                bv = fin.f.ex[c];
                bi = fin.f.list[c];
            }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor(bv, o);
            const int oi = __shfl_xor(bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { fin.f.wmax[0] = bv; fin.f.cnt = bi; }
    }
    lds_barrier();
    const float bv = fin.f.wmax[0];
    const int bi = fin.f.cnt;

    float sum = 0.0f;
    if (tid < G) {
        const float2 p = fin.cta_part[tid];
        if (p.y > 0.0f) sum += p.y * __expf(p.x - bv);
    }
    if (tid == 0 && e1 > 0.0f) sum += e1 * __expf(m1 - bv);
    if (tid < n) sum += __expf(fin.f.ex[tid] - bv) - __expf(fin.f.lp[tid] - bv);
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor(sum, o);
    lds_barrier();
    if (lane == 0 && warp < 4) fin.f.wmax[warp] = sum;
    lds_barrier();

    const int pick = bi < 0x7fffffff ? bi : 0;
    if (tid == 0) {
        const float tot = fin.f.wmax[0] + fin.f.wmax[1] + fin.f.wmax[2] + fin.f.wmax[3];
        float one = 0.0f;
        for (int c = 0; c < n; ++c) if (fin.f.list[c] == bi) one = 1.0f;
        const float prob = 1.0f / fmaxf(tot, one);
        *as_gptr(a.prev) = pick;
        *as_gptr(a.ids + a.i) = pick;
        *as_gptr(a.conf + a.i) = prob;
        if (a.made) *as_gptr(a.made) = a.i + 1;
        if (a.stop_flag && a.cutoff && a.i + 1 < a.n_drafts && prob < *as_gptr(a.cutoff + a.i)) {
            if constexpr (!FUSE_NEXT_MARKOV) *as_gptr(a.stop_flag) = 1;
            trigger_stop = true;
        }
    }
    if constexpr (FUSE_NEXT_MARKOV) {
        if (tid < 128) {
            store_u32_agent(reinterpret_cast<uint32_t*>(a.w1_row) + tid,
                            *as_gptr(reinterpret_cast<const uint32_t*>(a.w1 + (int64_t) pick * kDsRank) + tid));
        }
    } else {
        if (warp == 0) {
            using u32x4_v = uint32_t __attribute__((__vector_size__(16)));
            *as_gptr(reinterpret_cast<u32x4_v*>(a.w1_row) + lane) =
                *as_gptr(reinterpret_cast<const u32x4_v*>(a.w1 + (int64_t) pick * kDsRank) + lane);
        }
    }
    return trigger_stop;
}

__device__ __forceinline__ void head_final_markov_tail_hip(
    int b, const DsHeadFinalReduceArgs& a, DsMkSmem& mk, bool trigger_stop, uint32_t& sh_state) {
    const int tid = threadIdx.x;
    const bool use_peer = (a.peer_top64 != nullptr);
    if (b == 0) {
        if (trigger_stop && use_peer && tid == 0) {
            __hip_atomic_store(as_gptr(a.flag_0to1 + 1), 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            ds_sys_wb_fence(a.sys_wb);
            const uint32_t ack = __hip_atomic_load(as_gptr(a.flag_0to1 + 1), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            asm volatile("" : : "r"(ack) : "memory");
            const uint32_t s = ++(*as_gptr(a.seq_0_sig));
            __hip_atomic_store(as_gptr(a.flag_0to1), s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        asm volatile("s_wait_storecnt 0x0" ::: "memory");
        lds_barrier();
        if (tid == 0) {
            const uint32_t st = trigger_stop ? 2u : 1u;
            sh_state = st;
            __hip_atomic_store(as_gptr(a.pick_bar), st, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else {
        if (tid == 0) {
            uint32_t st;
            while ((st = __hip_atomic_load(as_gptr(a.pick_bar), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) == 0u) {
                ds_spin_backoff();
            }
            sh_state = st;
        }
    }
    lds_barrier();
    if (sh_state == 1u) {
        markov_step_quant_hip_stage<true>(
            b, a.next_ctx_h, a.ctx_f, a.rnn_b, a.w_sp, a.w1_row, a.next_state_in, a.next_state_out, a.latent,
            a.next_lat_q, a.next_lat_act, a.next_peer_lat_act, a.ticket_0to1, a.seq_0_sig, a.flag_0to1,
            mk.xs, mk.sh_lat, mk.sh_qs, a.sys_wb);
    }
    lds_barrier();
    if (tid == 0 &&
        __hip_atomic_fetch_add(as_gptr(a.pick_bar + 1), 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT) == 7u) {
        __hip_atomic_store(as_gptr(a.pick_bar), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(as_gptr(a.pick_bar + 1), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        // Defer *stop_flag = 1 until ALL 8 CTAs have passed the entry check & completed pick_bar!
        if (sh_state == 2u && a.stop_flag) *as_gptr(a.stop_flag) = 1;
    }
}

// Kernel 7: DEV0 SoA Head Final (merges ONLY G <= 128 summaries + optional 528B peer_top64; eliminates 3,126-tile
// 1-CTA scan!) + optional 8-CTA fused markov_step_quant(i+1) (kills 6 standalone markov launches at T=8!).
template <bool FUSE_NEXT_MARKOV>
__global__ void __launch_bounds__(512)
head_final_reduce_hip_kernel(const DsHeadFinalReduceArgs a) {
    const int tid = threadIdx.x;
    const int b = (int) blockIdx.x;

    if (a.stop_flag && *as_gptr(a.stop_flag)) {
        head_final_early_stop_hip<FUSE_NEXT_MARKOV>(a, b, tid);
        return;
    }

    __shared__ __align__(16) union {
        DsFinSmem fin;   // 7072 B
        DsMkSmem mk;     // 2208 B
    } u;
    __shared__ float2 sh_p1;
    __shared__ int sh_cnt1;
    __shared__ uint32_t sh_state;

    bool trigger_stop = false;
    if (b == 0) {
        trigger_stop = head_final_cta0_hip<FUSE_NEXT_MARKOV, false>(a, u.fin, sh_p1, sh_cnt1);
    }
    if constexpr (FUSE_NEXT_MARKOV) {
        head_final_markov_tail_hip(b, a, u.mk, trigger_stop, sh_state);
    }
}

// Kernel 8 (Wave B7): Cooperative 64-CTA head_step_reduce + head_final_reduce<FUSE_NEXT_MARKOV> (0 ginv, 0 strap).
template <bool FUSE_NEXT_MARKOV>
__global__ void __launch_bounds__(512, 2)
head_step_final_reduce_hip_kernel(const DsHeadStepFinalArgs a) {
    const int tid = threadIdx.x;
    const int b = (int) blockIdx.x;
    const int G = (int) gridDim.x;

    if (a.fin.stop_flag && *as_gptr(a.fin.stop_flag)) {
        head_final_early_stop_hip<FUSE_NEXT_MARKOV>(a.fin, b, tid);
        return;
    }

    __shared__ __align__(16) union {
        struct {
            float2 tile_cand[512];   // 4096 B
            float2 sh_wpart[16];     //  128 B
            px::Final f;             // 1868 B
        } step;                      // 6092 B
        DsFinSmem fin;               // 6796 B
        DsMkSmem mk;                 // 2208 B
    } u;
    __shared__ float2 sh_p1;
    __shared__ int sh_cnt1;
    __shared__ uint32_t sh_state;
    __shared__ uint32_t sh_gen;

    if (tid == 0) {
        sh_gen = __hip_atomic_load(as_gptr(&g_ds_step_final_sync[1]), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    lds_barrier();

    head_step_soa_cta_hip<true, true>(
        a.fold_wq, a.fold_sc, a.lat_act, a.approx_shard, a.fold_bp_shard, a.fin.h.cap, a.fin.h.n_vocab,
        a.fin.n_tiles_total, a.tile_offset, a.n_local_tiles, b, G, u.step.tile_cand, u.step.sh_wpart,
        u.step.f, a.head_soa_mut);

    asm volatile("s_wait_storecnt 0x0" ::: "memory");
    lds_barrier();
    const uint32_t next_gen = sh_gen + 1u;
    if (tid == 0) {
        auto* sync_g = as_gptr(&g_ds_step_final_sync[0]);
        if (__hip_atomic_fetch_add(sync_g, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT) == (uint32_t) (G - 1)) {
            __hip_atomic_store(sync_g, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(sync_g + 1, next_gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while ((int32_t) (__hip_atomic_load(sync_g + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - next_gen) < 0) {
                ds_spin_backoff();
            }
        }
    }
    lds_barrier();
    if (b >= (FUSE_NEXT_MARKOV ? kStepBlocks : 1)) return;

    __builtin_amdgcn_sched_barrier(0);
    bool trigger_stop = false;
    if (b == 0) {
        trigger_stop = head_final_cta0_hip<FUSE_NEXT_MARKOV, true>(a.fin, u.fin, sh_p1, sh_cnt1);
    }
    if constexpr (FUSE_NEXT_MARKOV) {
        __builtin_amdgcn_sched_barrier(0);
        head_final_markov_tail_hip(b, a.fin, u.mk, trigger_stop, sh_state);
    }
}

struct HipDsStepFinalResidency {
    bool init = false;
    int resident[2] = {};
};

HipDsStepFinalResidency& hip_ds_step_final_residency(int dev) {
    static HipDsStepFinalResidency cache[16];
    return cache[dev];
}

int query_ds_step_final_resident(int dev, bool fuse_next_markov) {
    if (dev < 0 || dev >= 16) return 0;
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    HipDsStepFinalResidency& r = hip_ds_step_final_residency(dev);
    if (!r.init) {
        int mp = 0;
        if (cudaDeviceGetAttribute(&mp, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && mp > 0) {
            const void* fns[2] = {
                reinterpret_cast<const void*>(head_step_final_reduce_hip_kernel<false>),
                reinterpret_cast<const void*>(head_step_final_reduce_hip_kernel<true>),
            };
            for (int f = 0; f < 2; ++f) {
                int blks = 0;
                if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, fns[f], 512, 0) == cudaSuccess && blks > 0) {
                    r.resident[f] = blks * mp;
                } else {
                    (void) cudaGetLastError();
                    r.resident[f] = 0;
                }
            }
        } else {
            (void) cudaGetLastError();
        }
        r.init = true;
    }
    return r.resident[fuse_next_markov ? 1 : 0];
}
#endif

// by_row[r] = by_token[token_of(r)] (0 past the vocabulary).
__global__ void screen_rows_kernel(const float* __restrict__ by_token, int64_t n, int64_t tiles, float* __restrict__ by_row) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= tiles * 32) return;
    const int64_t tok = token_of(r, tiles);
    by_row[r] = tok < n ? by_token[tok] : 0.f;
}

// The reference: every row's exact logit, a warp per row.
__global__ void __launch_bounds__(256) head_exact_kernel(DsHead h, const Q81* __restrict__ xh_g, const Q81* __restrict__ xl_g,
                                                         float* __restrict__ logits) {
    __shared__ Q81 xh[kHeadNb], xl[kFoldNb];
    exact_x(xh_g, xl_g, xh, xl, threadIdx.x, 256);
    lds_barrier();
    const int64_t v = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (v >= h.n_vocab) return;
    const float y = exact_logit(h, v, xh, xl, threadIdx.x & 31);
    if ((threadIdx.x & 31) == 0) logits[v] = y;
}

// ---- the folds, once at load ---------------------------------------------------------------------------------------------

constexpr int kFoldRows = 32;   // head rows of a block
constexpr int kFoldK = 64;      // the width a step stages

// Block b: head rows 32 b .. 32 b + 31 times w; thread t is column t of the rank. Each warp's 32 columns of a row are one
// Q8_0 block of the output.
__device__ __forceinline__ void fold_stage(int b, const uint8_t* __restrict__ head, int64_t n_rows, const uint16_t* __restrict__ w,
                                           uint8_t* __restrict__ fold, float (*hs)[kFoldK]) {
    const int64_t r0 = (int64_t) b * kFoldRows;
    const int t = threadIdx.x;
    float acc[kFoldRows];
#pragma unroll
    for (int r = 0; r < kFoldRows; ++r) acc[r] = 0.f;
    for (int e0 = 0; e0 < kWidth; e0 += kFoldK) {
        for (int idx = t; idx < kFoldRows * kFoldK; idx += kDsRank) {
            const int rr = idx / kFoldK, e = e0 + idx % kFoldK;
            const int64_t row = r0 + rr;
            float val = 0.f;
            if (row < n_rows) {
                const uint8_t* blk = head + row * kQ8Row + (int64_t) (e / 32) * kQ8Block;
                val = __half2float(*reinterpret_cast<const __half*>(blk)) * (float) (int8_t) blk[2 + e % 32];
            }
            hs[rr][idx % kFoldK] = val;
        }
        lds_barrier();
        float wv[kFoldK];
#pragma unroll
        for (int e = 0; e < kFoldK; ++e) wv[e] = bf16f(w[(int64_t) (e0 + e) * kDsRank + t]);
#pragma unroll
        for (int r = 0; r < kFoldRows; ++r) {
            float a = acc[r];
#pragma unroll
            for (int e = 0; e < kFoldK; ++e) a += hs[r][e] * wv[e];
            acc[r] = a;
        }
        lds_barrier();
    }
    const int lane = t & 31, wb = t >> 5;
#pragma unroll
    for (int r = 0; r < kFoldRows; ++r) {
        const int64_t row = r0 + r;
        if (row >= n_rows) break;
        const float x = acc[r];
        const float d = warp_max(fabsf(x)) / 127.f;   // ggml's quantize_row_q8_0_ref
        const float id = d != 0.f ? 1.f / d : 0.f;
        uint8_t* blk = fold + row * (kDsRank / 32 * kQ8Block) + (int64_t) wb * kQ8Block;
        blk[2 + lane] = (uint8_t) (int8_t) roundf(x * id);
        if (lane == 0) *reinterpret_cast<__half*>(blk) = __float2half(d);
    }
}

__global__ void __launch_bounds__(kDsRank) fold_kernel(const uint8_t* __restrict__ head, int64_t n_rows,
                                                       const uint16_t* __restrict__ w, uint8_t* __restrict__ fold) {
    __shared__ float hs[kFoldRows][kFoldK];
    fold_stage((int) blockIdx.x, head, n_rows, w, fold, hs);
}

// A warp per head row: fold_b[row] = head[row] . b.
__global__ void __launch_bounds__(256) fold_b_kernel(const uint8_t* __restrict__ head, int64_t n_rows, const float* __restrict__ b,
                                                     float* __restrict__ out) {
    const int64_t row = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= n_rows) return;
    const uint8_t* r = head + row * kQ8Row;
    float acc = 0.f;
    for (int k = 0; k < kWidth / 32; ++k) {
        const uint8_t* blk = r + (int64_t) k * kQ8Block;
        acc += __half2float(*reinterpret_cast<const __half*>(blk)) * (float) (int8_t) blk[2 + lane] * b[k * 32 + lane];
    }
    acc = warp_sum(acc);
    if (lane == 0) out[row] = acc;
}

__global__ void __launch_bounds__(256) split_rnn_kernel(const uint16_t* __restrict__ w, uint16_t* __restrict__ w_sp,
                                                        uint16_t* __restrict__ w_h, uint16_t* __restrict__ w_f) {
    constexpr int kIn = 2 * kDsRank + 2 * kWidth;
    const int64_t o = blockIdx.x;
    const uint16_t* src = w + o * kIn;
    for (int c = threadIdx.x; c < kIn; c += 256) {
        const uint16_t v = src[c];
        if (c < 2 * kDsRank) w_sp[o * 2 * kDsRank + c] = v;
        else if (c < 2 * kDsRank + kWidth) w_h[o * kWidth + c - 2 * kDsRank] = v;
        else w_f[o * kWidth + c - 2 * kDsRank - kWidth] = v;
    }
}

}  // namespace

void dspark_mix(const float* tap, int64_t tap_stride, int rows, const DsMixArgs& a, float* out, int64_t out_stride,
                const int32_t* pos, float* fr, int fr_cap, int32_t* pos3, void* stream) {
    if (rows <= 0) return;
    DsTapPtrs taps;
    for (int k = 0; k < kDsTargets; ++k) taps.p[k] = tap + (int64_t) k * tap_stride;
    mix_kernel<<<dim3((unsigned) rows, kDsMixes), kThreads, 0, (cudaStream_t) stream>>>(taps, a, out, out_stride, pos, fr,
                                                                                         fr_cap, pos3);
    check("mix");
}

void dspark_mix_ptrs(const DsTapPtrs& taps, int rows, const DsMixArgs& a, float* out, int64_t out_stride,
                     const int32_t* pos, float* fr, int fr_cap, int32_t* pos3, void* stream) {
    if (rows <= 0) return;
    mix_kernel<<<dim3((unsigned) rows, kDsMixes), kThreads, 0, (cudaStream_t) stream>>>(taps, a, out, out_stride, pos, fr,
                                                                                         fr_cap, pos3);
    check("mix ptrs");
}

void dspark_qk_prepare(const DsQkPrepArgs& a, void* stream) {
    if (a.T <= 0) return;
    DsRopeFreq rf{};
    for (int i = 0; i < kHeadDim / 2; ++i) rf.inv_freq[i] = (float) std::pow((double) a.rope_base, -2.0 * (double) i / (double) kHeadDim);
    const dim3 grid((unsigned) a.T, (unsigned) (a.n_head + a.n_kv));
    const cudaStream_t s = (cudaStream_t) stream;
    const bool has_peer = a.k_cache1 != nullptr && a.v_cache1 != nullptr && a.kv_heads0 < a.n_kv;
    if (a.fp8) {
        if (has_peer) launch_pdl(dspark_qk_prepare_kernel<true, true>, grid, dim3(kHeadDim), 0, s, a, rf);
        else launch_pdl(dspark_qk_prepare_kernel<true, false>, grid, dim3(kHeadDim), 0, s, a, rf);
    } else {
        if (has_peer) launch_pdl(dspark_qk_prepare_kernel<false, true>, grid, dim3(kHeadDim), 0, s, a, rf);
        else launch_pdl(dspark_qk_prepare_kernel<false, false>, grid, dim3(kHeadDim), 0, s, a, rf);
    }
    check("qk prepare");
}

#if defined(BASALT_HIP)
void dspark_tp2_attn_prep_push(const float* qr_full, const int32_t* pos_d, int rows, float* q_lo, float* peer_qr,
                                int32_t* peer_pos, uint32_t* seq_d, uint32_t* peer_flag, void* stream) {
    dspark_tp2_attn_prep_push_kernel<<<dim3(1), dim3(256), 0, (cudaStream_t) stream>>>(
        qr_full, pos_d, rows, q_lo, peer_qr, peer_pos, seq_d, peer_flag);
    check("tp2 attn prep push");
}

void dspark_tp2_attn_wait_gather(uint32_t* seq_d, const uint32_t* my_flag, const float* attn_lo,
                                  const float* attn_hi_recv, float* attn_out, int rows, void* stream) {
    dspark_tp2_attn_wait_gather_kernel<<<dim3(1), dim3(256), 0, (cudaStream_t) stream>>>(
        seq_d, my_flag, attn_lo, attn_hi_recv, attn_out, rows);
    check("tp2 attn wait gather");
}
#endif

void dspark_block_inputs(const uint16_t* embedding, const int32_t* meta, const float* embed_norm, float eps, const float* mask,
                         int block, float* x, int32_t* pos3, int32_t* prev, float* state, const float* fr, int fr_cap, float* fr_out,
                         const uint16_t* w1, uint16_t* w1_row, void* stream) {
    if (block < 3) throw std::runtime_error("inkling2 dspark block inputs: a block of at least three rows");
    block_inputs_kernel<<<(unsigned) block, kThreads, 0, (cudaStream_t) stream>>>(embedding, meta, embed_norm, eps, mask, x, pos3, prev,
                                                                                    state, fr, fr_cap, fr_out, w1, w1_row);
    check("block inputs");
}

void dspark_markov_step(const float* ctx_h, const float* ctx_f, const float* bias, const uint16_t* w_sp, const uint16_t* w1_row,
                        const float* state_in, float* state_out, float* latent, void* stream) {
    markov_step_kernel<<<kStepBlocks, kStepWarps * 32, 0, (cudaStream_t) stream>>>(ctx_h, ctx_f, bias, w_sp, w1_row, state_in,
                                                                                    state_out, latent);
    check("Markov step");
}

void dspark_markov_step_quant(const float* ctx_h, const float* ctx_f, const float* bias, const uint16_t* w_sp,
                              const uint16_t* w1_row, const float* state_in, float* state_out, float* latent,
                              void* lat_q, void* peer_lat_q, int32_t* ticket_0to1, uint32_t* seq_0_sig,
                              uint32_t* flag_0to1, const int32_t* stop_flag, void* stream) {
    markov_step_quant_kernel<<<kStepBlocks, kStepWarps * 32, 0, (cudaStream_t) stream>>>(
        ctx_h, ctx_f, bias, w_sp, w1_row, state_in, state_out, latent, static_cast<Q81*>(lat_q),
        static_cast<Q81*>(peer_lat_q), ticket_0to1, seq_0_sig, flag_0to1, stop_flag);
    check("Markov step quant");
}

void dspark_head_pick_es(const DsHead& h, const void* hq, const void* latq, const float* approx, int i, int n_drafts,
                         void* scratch, int32_t* prev, int32_t* ids, float* conf, const uint16_t* w1,
                         uint16_t* w1_row, int32_t* stop_flag, int32_t* made, const float* cutoff, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    const int tiles = (int) px::tiles(h.n_vocab);
    float2* cand = (float2*) scratch;
    float2* part = cand + (size_t) tiles * px::kPer;
    launch_pdl(head_step_es_kernel, dim3((unsigned) ((tiles + kTilesPerBlock - 1) / kTilesPerBlock)),
               dim3(32 * kTilesPerBlock), 0, s, (const uint4*) h.fold_sc,
               (const uint32_t*) px::scales(const_cast<void*>(h.fold_sc), h.n_vocab, kDsRank),
               (const Q81*) latq, approx + (size_t) i * dspark_screen_rows(h.n_vocab), h.fold_bp, h.cap, h.n_vocab,
               tiles, cand, part, stop_flag);
    launch_pdl(head_final_es_kernel, dim3(1), dim3(512), 0, s, h, (const Q81*) hq + (size_t) i * kHeadNb,
               (const Q81*) latq, tiles, (const float2*) cand, (const float2*) part, prev, ids, conf, i, n_drafts,
               w1, w1_row, stop_flag, made, cutoff);
    check("head pick es");
}

size_t dspark_screen_bytes(int n_in, int64_t n_rows) { return px::bytes(n_rows, n_in); }

void dspark_screen_pack(const void* q8_0, int n_in, int64_t n_rows, void* screen, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    (void) cudaMemsetAsync(screen, 0, px::bytes(n_rows, n_in), s);   // the last tile's rows past n_rows score as zeros
    const int64_t total = px::tiles(n_rows) * 32 * (n_in / 32);
    const unsigned grid = (unsigned) ((total + 127) / 128);
    uint16_t* sc = px::scales(screen, n_rows, n_in);
    if (n_in == kWidth)
        screen_pack_kernel<kWidth><<<grid, 128, 0, s>>>(static_cast<const uint8_t*>(q8_0), n_rows, (uint4*) screen, sc);
    else if (n_in == kDsRank)
        screen_pack_kernel<kDsRank><<<grid, 128, 0, s>>>(static_cast<const uint8_t*>(q8_0), n_rows, (uint4*) screen, sc);
    else
        throw std::runtime_error("inkling2 dspark screen: rows of " + std::to_string(n_in) + " values");
    check("screen pack");
}

int64_t dspark_screen_rows(int64_t n_vocab) { return px::tiles(n_vocab) * 32; }

void dspark_screen_order(const float* by_token, int64_t n_vocab, float* by_row, void* stream) {
    const int64_t n = dspark_screen_rows(n_vocab);
    screen_rows_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(by_token, n_vocab, px::tiles(n_vocab), by_row);
    check("screen order");
}

size_t dspark_head_scratch_bytes(int64_t n_vocab) { return px::scratch_bytes(n_vocab); }

void dspark_head_base(const DsHead& h, const void* hq, int rows, float* approx, void* stream) {
    if (rows < 1 || rows > kDsDrafts) throw std::runtime_error("inkling2 dspark head: 1 to 7 rows");
#if defined(__HIP_PLATFORM_AMD__)
    const int n_tiles = (int) px::tiles(h.n_vocab);
    const auto grid = dim3((unsigned) ((n_tiles + 3) / 4));
    const auto* wq = (const uint4*) h.head_sc;
    const auto* sc = (const uint32_t*) px::scales(const_cast<void*>(h.head_sc), h.n_vocab, kWidth);
    const int64_t n_pad = dspark_screen_rows(h.n_vocab);
    const auto s = (cudaStream_t) stream;
    switch (rows) {
        case 1: launch_pdl(head_base_sload_hip_kernel<1, false>, grid, dim3(128), 0, s, wq, sc, hq, n_tiles, n_pad, approx); break;
        case 2: launch_pdl(head_base_sload_hip_kernel<2, false>, grid, dim3(128), 0, s, wq, sc, hq, n_tiles, n_pad, approx); break;
        case 3: launch_pdl(head_base_sload_hip_kernel<3, false>, grid, dim3(128), 0, s, wq, sc, hq, n_tiles, n_pad, approx); break;
        case 4: launch_pdl(head_base_sload_hip_kernel<4, false>, grid, dim3(128), 0, s, wq, sc, hq, n_tiles, n_pad, approx); break;
        case 5: launch_pdl(head_base_sload_hip_kernel<5, false>, grid, dim3(128), 0, s, wq, sc, hq, n_tiles, n_pad, approx); break;
        case 6: launch_pdl(head_base_sload_hip_kernel<6, false>, grid, dim3(128), 0, s, wq, sc, hq, n_tiles, n_pad, approx); break;
        default: launch_pdl(head_base_sload_hip_kernel<7, false>, grid, dim3(128), 0, s, wq, sc, hq, n_tiles, n_pad, approx); break;
    }
#else
    launch_pdl(head_base_kernel, dim3((unsigned) px::tiles(h.n_vocab)), dim3(128), 0, (cudaStream_t) stream, (const uint4*) h.head_sc,
               (const uint32_t*) px::scales(const_cast<void*>(h.head_sc), h.n_vocab, kWidth), (const Q81*) hq, rows,
               dspark_screen_rows(h.n_vocab), approx);
#endif
    check("head base");
}

#if defined(BASALT_HIP)
void dspark_quantize_unpack_hq(const float* hd, int rows, void* hq, void* hq_act, void* hq_act_peer,
                               int32_t* ticket_0to1, uint32_t* seq_0_sig, uint32_t* flag_0to1, void* stream) {
    if (rows < 1 || rows > kDsDrafts) throw std::runtime_error("inkling2 dspark quantize unpack hq: 1 to 7 rows");
    quantize_unpack_hq_hip_kernel<<<dim3((unsigned) (rows * 9)), dim3(256), 0, (cudaStream_t) stream>>>(
        hd, rows, static_cast<Q81*>(hq), static_cast<DsHeadActRowPod*>(hq_act),
        static_cast<DsHeadActRowPod*>(hq_act_peer), ticket_0to1, seq_0_sig, flag_0to1);
    check("quantize unpack hq");
}

void dspark_head_base_prepacked(const void* head_sc, int64_t layout_n_rows, const void* hq_act, int rows,
                                int n_local_tiles, float* approx, void* stream) {
    if (rows < 1 || rows > kDsDrafts || n_local_tiles <= 0)
        throw std::runtime_error("inkling2 dspark head base prepacked: invalid shape");
    const auto grid = dim3((unsigned) ((n_local_tiles + 3) / 4));
    const auto* wq = (const uint4*) head_sc;
    const auto* sc = (const uint32_t*) px::scales(const_cast<void*>(head_sc), layout_n_rows, kWidth);
    const int64_t n_pad = (int64_t) n_local_tiles * 32;
    const auto s = (cudaStream_t) stream;
    switch (rows) {
        case 1: launch_pdl(head_base_sload_hip_kernel<1, true>, grid, dim3(128), 0, s, wq, sc, hq_act, n_local_tiles, n_pad, approx); break;
        case 2: launch_pdl(head_base_sload_hip_kernel<2, true>, grid, dim3(128), 0, s, wq, sc, hq_act, n_local_tiles, n_pad, approx); break;
        case 3: launch_pdl(head_base_sload_hip_kernel<3, true>, grid, dim3(128), 0, s, wq, sc, hq_act, n_local_tiles, n_pad, approx); break;
        case 4: launch_pdl(head_base_sload_hip_kernel<4, true>, grid, dim3(128), 0, s, wq, sc, hq_act, n_local_tiles, n_pad, approx); break;
        case 5: launch_pdl(head_base_sload_hip_kernel<5, true>, grid, dim3(128), 0, s, wq, sc, hq_act, n_local_tiles, n_pad, approx); break;
        case 6: launch_pdl(head_base_sload_hip_kernel<6, true>, grid, dim3(128), 0, s, wq, sc, hq_act, n_local_tiles, n_pad, approx); break;
        default: launch_pdl(head_base_sload_hip_kernel<7, true>, grid, dim3(128), 0, s, wq, sc, hq_act, n_local_tiles, n_pad, approx); break;
    }
    check("head base prepacked");
}

void dspark_draft_loop_fused(const DsHead& h, const float* ctx_h, const float* ctx_f, const float* rnn_b,
                             const uint16_t* w_sp, const uint16_t* w1, uint16_t* w1_row, float* state, float* latent,
                             const void* hq, void* lat_q, void* peer_lat_q, const float* approx, int n_drafts,
                             int tiles0, void* cta_summary, uint32_t* persist_bar, const void* peer_top64,
                             int32_t* ticket_0to1, uint32_t* seq_0_sig, uint32_t* flag_0to1, uint32_t* seq_0_wait,
                             const uint32_t* flag_1to0, int32_t* prev, int32_t* ids, float* conf,
                             int32_t* stop_flag, int32_t* made, const float* cutoff, int grid_ctas, void* stream) {
    DsDraftLoopArgs a{};
    a.head = h.head;
    a.fold = h.fold;
    a.fold_b = h.fold_b;
    a.fold_bp = h.fold_bp;
    a.head_sc = h.head_sc;
    a.fold_sc = h.fold_sc;
    a.n_vocab = h.n_vocab;
    a.cap = h.cap;
    a.ctx_h = ctx_h;
    a.ctx_f = ctx_f;
    a.bias = rnn_b;
    a.w_sp = w_sp;
    a.w1 = w1;
    a.w1_row = w1_row;
    a.state = state;
    a.latent = latent;
    a.hq = static_cast<const Q81*>(hq);
    a.lat_q = static_cast<Q81*>(lat_q);
    a.peer_lat_q = static_cast<Q81*>(peer_lat_q);
    a.approx = approx;
    a.n_drafts = n_drafts;
    a.n_tiles_total = (int) px::tiles(h.n_vocab);
    a.tiles0 = tiles0;
    a.cta_summary = static_cast<DsPeerTop64Pod*>(cta_summary);
    a.persist_bar = persist_bar;
    a.peer_top64 = static_cast<const DsPeerTop64Pod*>(peer_top64);
    a.ticket_0to1 = ticket_0to1;
    a.seq_0_sig = seq_0_sig;
    a.flag_0to1 = flag_0to1;
    a.seq_0_wait = seq_0_wait;
    a.flag_1to0 = flag_1to0;
    a.prev = prev;
    a.ids = ids;
    a.conf = conf;
    a.stop_flag = stop_flag;
    a.made = made;
    a.cutoff = cutoff;
    dspark_draft_loop_fused_kernel<<<dim3((unsigned) grid_ctas), dim3(512), 0, (cudaStream_t) stream>>>(a);
    check("draft loop fused");
}

void dspark_draft_loop_peer_fused(const void* fold_sc, int64_t layout_n_rows, const float* fold_bp_shard,
                                  const void* latq_peer, void* latq_cached, const float* approx_shard, float cap,
                                  int64_t n_vocab, int n_drafts, int tile_offset, int n_local_tiles,
                                  void* cta_summary_peer, uint32_t* persist_bar_peer, void* peer_top64_dst,
                                  uint32_t* seq_1_wait, const uint32_t* flag_0to1, uint32_t* seq_1_sig,
                                  uint32_t* flag_1to0, int grid_ctas, void* stream) {
    const int n_tiles_total = (int) px::tiles(n_vocab);
    dspark_draft_loop_peer_fused_kernel<<<dim3((unsigned) grid_ctas), dim3(512), 0, (cudaStream_t) stream>>>(
        (const uint4*) fold_sc, (const uint32_t*) px::scales(const_cast<void*>(fold_sc), layout_n_rows, kDsRank),
        static_cast<const Q81*>(latq_peer), static_cast<Q81*>(latq_cached), approx_shard, fold_bp_shard, cap, n_vocab,
        n_drafts, n_tiles_total, tile_offset, n_local_tiles, static_cast<DsPeerTop64Pod*>(cta_summary_peer),
        persist_bar_peer, static_cast<DsPeerTop64Pod*>(peer_top64_dst), seq_1_wait, flag_0to1, seq_1_sig, flag_1to0);
    check("draft loop peer fused");
}

void dspark_screen_split_offsets(int n_in, int64_t n_rows, int tile0, int n_local_tiles, size_t& wq_src_off,
                                 size_t& wq_bytes, size_t& sc_src_off, size_t& sc_dst_off, size_t& sc_bytes) {
    const size_t tile_wq = (size_t) px::nw4(n_in) * 32 * 16;
    const size_t tile_sc = (size_t) px::nw4(n_in) * 32 * 4;
    const size_t n_tiles = (size_t) px::tiles(n_rows);
    wq_src_off = (size_t) tile0 * tile_wq;
    wq_bytes = (size_t) n_local_tiles * tile_wq;
    sc_src_off = n_tiles * tile_wq + (size_t) tile0 * tile_sc;
    sc_dst_off = (size_t) n_local_tiles * tile_wq;
    sc_bytes = (size_t) n_local_tiles * tile_sc;
}

void dspark_head_base_shard(const void* head_sc, int64_t layout_n_rows, const void* hq, int rows, int n_local_tiles,
                            float* approx, void* stream) {
    if (rows < 1 || rows > kDsDrafts || n_local_tiles <= 0)
        throw std::runtime_error("inkling2 dspark head base shard: invalid shape");
    const auto grid = dim3((unsigned) ((n_local_tiles + 3) / 4));
    const auto* wq = (const uint4*) head_sc;
    const auto* sc = (const uint32_t*) px::scales(const_cast<void*>(head_sc), layout_n_rows, kWidth);
    const int64_t n_pad = (int64_t) n_local_tiles * 32;
    const auto s = (cudaStream_t) stream;
    switch (rows) {
        case 1: launch_pdl(head_base_sload_hip_kernel<1, false>, grid, dim3(128), 0, s, wq, sc, hq, n_local_tiles, n_pad, approx); break;
        case 2: launch_pdl(head_base_sload_hip_kernel<2, false>, grid, dim3(128), 0, s, wq, sc, hq, n_local_tiles, n_pad, approx); break;
        case 3: launch_pdl(head_base_sload_hip_kernel<3, false>, grid, dim3(128), 0, s, wq, sc, hq, n_local_tiles, n_pad, approx); break;
        case 4: launch_pdl(head_base_sload_hip_kernel<4, false>, grid, dim3(128), 0, s, wq, sc, hq, n_local_tiles, n_pad, approx); break;
        case 5: launch_pdl(head_base_sload_hip_kernel<5, false>, grid, dim3(128), 0, s, wq, sc, hq, n_local_tiles, n_pad, approx); break;
        case 6: launch_pdl(head_base_sload_hip_kernel<6, false>, grid, dim3(128), 0, s, wq, sc, hq, n_local_tiles, n_pad, approx); break;
        default: launch_pdl(head_base_sload_hip_kernel<7, false>, grid, dim3(128), 0, s, wq, sc, hq, n_local_tiles, n_pad, approx); break;
    }
    check("head base shard");
}

void dspark_head_step_shard(const void* fold_sc, int64_t layout_n_rows, const float* fold_bp_shard, const void* latq,
                            const float* approx_shard, float cap, int64_t n_vocab, int tile_offset, int n_local_tiles,
                            void* head_scr_dst, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    const int n_tiles_total = (int) px::tiles(n_vocab);
    float2* cand = (float2*) head_scr_dst;
    float2* part = cand + (size_t) n_tiles_total * px::kPer;
    launch_pdl(head_step_shard_kernel, dim3((unsigned) ((n_local_tiles + kTilesPerBlock - 1) / kTilesPerBlock)),
               dim3(32 * kTilesPerBlock), 0, s, (const uint4*) fold_sc,
               (const uint32_t*) px::scales(const_cast<void*>(fold_sc), layout_n_rows, kDsRank),
               (const Q81*) latq, approx_shard, fold_bp_shard, cap, n_vocab, n_tiles_total, tile_offset,
               n_local_tiles, cand, part);
    check("head step shard");
}

void dspark_head_final_only(const DsHead& h, const void* hq, const void* latq, int i, void* scratch, int32_t* prev,
                            int32_t* ids, float* conf, const uint16_t* w1, uint16_t* w1_row, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    const int tiles = (int) px::tiles(h.n_vocab);
    const float2* cand = (const float2*) scratch;
    const float2* part = cand + (size_t) tiles * px::kPer;
    launch_pdl(head_final_kernel, dim3(1), dim3(512), 0, s, h, (const Q81*) hq + (size_t) i * kHeadNb,
               (const Q81*) latq, tiles, cand, part, prev, ids, conf, i, w1, w1_row);
    check("head final only");
}

void dspark_p2p_push_signal(const void* src, void* peer_dst, size_t bytes, uint32_t* seq_d, uint32_t* peer_flag,
                            void* stream) {
#if defined(BASALT_HIP)
    dspark_p2p_push_signal_kernel<<<dim3(1), dim3(128), 0, (cudaStream_t) stream>>>(
        src, peer_dst, bytes, seq_d, peer_flag, dspark_p2p_sys_wb_enabled());
#else
    dspark_p2p_push_signal_kernel<<<dim3(1), dim3(128), 0, (cudaStream_t) stream>>>(
        src, peer_dst, bytes, seq_d, peer_flag);
#endif
    check("p2p push signal");
}

void dspark_p2p_signal_done(const void* peer_tail, uint32_t* seq_d, uint32_t* peer_flag, void* stream) {
#if defined(BASALT_HIP)
    dspark_p2p_signal_done_kernel<<<dim3(1), dim3(64), 0, (cudaStream_t) stream>>>(
        peer_tail, seq_d, peer_flag, dspark_p2p_sys_wb_enabled());
#else
    dspark_p2p_signal_done_kernel<<<dim3(1), dim3(64), 0, (cudaStream_t) stream>>>(peer_tail, seq_d, peer_flag);
#endif
    check("p2p signal done");
}

void dspark_p2p_wait(uint32_t* seq_d, const uint32_t* my_flag, void* stream) {
    dspark_p2p_wait_kernel<<<dim3(1), dim3(64), 0, (cudaStream_t) stream>>>(seq_d, my_flag);
    check("p2p wait");
}

void dspark_p2p_wait_copy(uint32_t* seq_d, const uint32_t* my_flag, const void* src_uncached, void* dst_cached,
                          size_t bytes, void* stream) {
    dspark_p2p_wait_copy_kernel<<<dim3(1), dim3(128), 0, (cudaStream_t) stream>>>(
        seq_d, my_flag, src_uncached, dst_cached, bytes);
    check("p2p wait copy");
}

void dspark_head_step_shard_es(const void* fold_sc, int64_t layout_n_rows, const float* fold_bp_shard,
                               const void* latq, const float* approx_shard, float cap, int64_t n_vocab,
                               int tile_offset, int n_local_tiles, void* head_scr_dst,
                               const int32_t* stop_flag, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    const int n_tiles_total = (int) px::tiles(n_vocab);
    float2* cand = (float2*) head_scr_dst;
    float2* part = cand + (size_t) n_local_tiles * px::kPer;
    launch_pdl(head_step_shard_es_kernel, dim3((unsigned) ((n_local_tiles + kTilesPerBlock - 1) / kTilesPerBlock)),
               dim3(32 * kTilesPerBlock), 0, s, (const uint4*) fold_sc,
               (const uint32_t*) px::scales(const_cast<void*>(fold_sc), layout_n_rows, kDsRank),
               (const Q81*) latq, approx_shard, fold_bp_shard, cap, n_vocab, n_tiles_total, tile_offset,
               n_local_tiles, cand, part, stop_flag);
    check("head step shard es");
}

void dspark_head_step_peer_fused(const void* fold_sc, int64_t layout_n_rows, const float* fold_bp_shard,
                                 const void* latq_peer, void* latq_cached, uint32_t* lat_cached_seq,
                                 const float* approx_shard, float cap, int64_t n_vocab,
                                 int tile_offset, int n_local_tiles, void* head_scr_local, void* peer_top64_dst,
                                 int32_t* ticket_1, uint32_t* seq_1_wait, const uint32_t* flag_0to1,
                                 uint32_t* seq_1_sig, uint32_t* flag_1to0, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    const int n_tiles_total = (int) px::tiles(n_vocab);
    float2* cand_local = (float2*) head_scr_local;
    float2* part_local = cand_local + (size_t) n_local_tiles * px::kPer;
    const unsigned grid_x = (unsigned) ((n_local_tiles + 15) / 16 < 128 ? (n_local_tiles + 15) / 16 : 128);
    head_step_peer_fused_kernel<<<dim3(grid_x), dim3(512), 0, s>>>(
        (const uint4*) fold_sc, (const uint32_t*) px::scales(const_cast<void*>(fold_sc), layout_n_rows, kDsRank),
        (const Q81*) latq_peer, static_cast<Q81*>(latq_cached), lat_cached_seq,
        approx_shard, fold_bp_shard, cap, n_vocab, n_tiles_total, tile_offset, n_local_tiles,
        cand_local, part_local, static_cast<DsPeerTop64Pod*>(peer_top64_dst), ticket_1, seq_1_wait, flag_0to1,
        seq_1_sig, flag_1to0);
    check("head step peer fused");
}

void dspark_head_final_peer_fused(const DsHead& h, const void* hq, const void* latq, int i, int n_drafts,
                                  int tiles0, const void* scratch0, const void* peer_top64,
                                  uint32_t* seq_0_wait, const uint32_t* flag_1to0, int32_t* prev,
                                  int32_t* ids, float* conf, const uint16_t* w1, uint16_t* w1_row,
                                  int32_t* stop_flag, int32_t* made, const float* cutoff, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    const int n_tiles_total = (int) px::tiles(h.n_vocab);
    const float2* cand0 = (const float2*) scratch0;
    const float2* part0 = cand0 + (size_t) tiles0 * px::kPer;
    launch_pdl(head_final_peer_fused_kernel, dim3(1), dim3(512), 0, s, h, (const Q81*) hq + (size_t) i * kHeadNb,
               (const Q81*) latq, n_tiles_total, tiles0, cand0, part0, static_cast<const DsPeerTop64Pod*>(peer_top64),
               seq_0_wait, flag_1to0, prev, ids, conf, i, n_drafts, w1, w1_row, stop_flag, made, cutoff);
    check("head final peer fused");
}

void dspark_block_inputs_norm_f16(const uint16_t* embedding, const int32_t* meta, const float* embed_norm, float eps,
                                  const float* mask, int block, float* x, int32_t* pos3, int32_t* prev, float* state,
                                  const float* fr, int fr_cap, float* fr_out, const uint16_t* w1, uint16_t* w1_row,
                                  const float* attn_norm0, void* act_a_f16, void* stream) {
    if (block < 3) throw std::runtime_error("inkling2 dspark block inputs norm f16: block < 3");
    block_inputs_norm_f16_hip_kernel<<<(unsigned) block, kThreads, 0, (cudaStream_t) stream>>>(
        embedding, meta, embed_norm, eps, mask, x, pos3, prev, state, fr, fr_cap, fr_out, w1, w1_row,
        attn_norm0, static_cast<uint16_t*>(act_a_f16));
    check("block inputs norm f16");
}

void dspark_final_norm_quant_hq(const float* x, const float* norm_w, float eps, int rows, float* h, void* hq,
                                void* hq_act, void* hq_act_peer, int32_t* ticket_0to1, uint32_t* seq_0_sig,
                                uint32_t* flag_0to1, void* stream) {
    if (rows < 1 || rows > kDsDrafts) throw std::runtime_error("inkling2 dspark final norm quant hq: 1 to 7 rows");
    final_norm_quant_hq_hip_kernel<<<dim3((unsigned) rows), dim3(256), 0, (cudaStream_t) stream>>>(
        x, norm_w, eps, rows, h, static_cast<Q81*>(hq), static_cast<DsHeadActRowPod*>(hq_act),
        static_cast<DsHeadActRowPod*>(hq_act_peer), ticket_0to1, seq_0_sig, flag_0to1);
    check("final norm quant hq");
}

void dspark_markov_ctx_fused(const float* hd, const float* frc, const uint16_t* w_h, const uint16_t* w_f,
                             float* ctx_h, float* ctx_f, int n_rows, void* stream) {
    if (n_rows < 1 || n_rows > kDsDrafts) throw std::runtime_error("inkling2 dspark markov ctx fused: 1 to 7 rows");
    const cudaStream_t s = (cudaStream_t) stream;
    switch (n_rows) {
        case 1: markov_ctx_fused_hip_kernel<1><<<dim3(256), dim3(64), 0, s>>>(hd, frc, w_h, w_f, ctx_h, ctx_f); break;
        case 2: markov_ctx_fused_hip_kernel<2><<<dim3(256), dim3(64), 0, s>>>(hd, frc, w_h, w_f, ctx_h, ctx_f); break;
        case 3: markov_ctx_fused_hip_kernel<3><<<dim3(256), dim3(64), 0, s>>>(hd, frc, w_h, w_f, ctx_h, ctx_f); break;
        case 4: markov_ctx_fused_hip_kernel<4><<<dim3(256), dim3(64), 0, s>>>(hd, frc, w_h, w_f, ctx_h, ctx_f); break;
        case 5: markov_ctx_fused_hip_kernel<5><<<dim3(256), dim3(64), 0, s>>>(hd, frc, w_h, w_f, ctx_h, ctx_f); break;
        case 6: markov_ctx_fused_hip_kernel<6><<<dim3(256), dim3(64), 0, s>>>(hd, frc, w_h, w_f, ctx_h, ctx_f); break;
        default: markov_ctx_fused_hip_kernel<7><<<dim3(256), dim3(64), 0, s>>>(hd, frc, w_h, w_f, ctx_h, ctx_f); break;
    }
    check("markov ctx fused");
}

void dspark_markov_step_quant_hip(const float* ctx_h, const float* ctx_f, const float* bias, const uint16_t* w_sp,
                                  const uint16_t* w1_row, const float* state_in, float* state_out, float* latent,
                                  void* lat_q, void* lat_act, void* peer_lat_act, int32_t* ticket_0to1,
                                  uint32_t* seq_0_sig, uint32_t* flag_0to1, const int32_t* stop_flag, void* stream) {
    markov_step_quant_hip_kernel<<<dim3(kStepBlocks), dim3(512), 0, (cudaStream_t) stream>>>(
        ctx_h, ctx_f, bias, w_sp, w1_row, state_in, state_out, latent, static_cast<Q81*>(lat_q),
        static_cast<DsFoldActPod*>(lat_act), static_cast<DsFoldActPod*>(peer_lat_act), ticket_0to1, seq_0_sig,
        flag_0to1, stop_flag, dspark_sys_wb_enabled());
    check("markov step quant hip");
}

void dspark_head_step_reduce_hip(const void* fold_sc, int64_t layout_n_rows, const float* fold_bp_shard,
                                 const void* lat_act, const float* approx_shard, float cap, int64_t n_vocab,
                                 int tile_offset, int n_local_tiles, void* head_soa_dst, const int32_t* stop_flag,
                                 int& out_grid_g, void* stream) {
    if (n_local_tiles <= 0 || n_local_tiles > kHeadReduceMaxG * 16 * 8)
        throw std::runtime_error("inkling2 dspark head step reduce hip: invalid tile count");
    const int n_tiles_total = (int) px::tiles(n_vocab);
    const int g = (n_local_tiles + 15) / 16 < kHeadReduceMaxG ? (n_local_tiles + 15) / 16 : kHeadReduceMaxG;
    out_grid_g = g;
    head_step_reduce_hip_kernel<<<dim3((unsigned) g), dim3(512), 0, (cudaStream_t) stream>>>(
        (const uint4*) fold_sc, (const uint32_t*) px::scales(const_cast<void*>(fold_sc), layout_n_rows, kDsRank),
        static_cast<const DsFoldActPod*>(lat_act), approx_shard, fold_bp_shard, cap, n_vocab, n_tiles_total,
        tile_offset, n_local_tiles, static_cast<DsHeadSoaPod*>(head_soa_dst), stop_flag);
    check("head step reduce hip");
}

void dspark_head_step_peer_reduce_hip(const void* fold_sc, int64_t layout_n_rows, const float* fold_bp_shard,
                                      const void* lat_act_peer, void* lat_act_cached, uint32_t* lat_cached_seq,
                                      const float* approx_shard, float cap, int64_t n_vocab, int tile_offset,
                                      int n_local_tiles, void* head_soa_local, void* peer_top64_dst,
                                      int32_t* ticket_1, uint32_t* seq_1_wait, const uint32_t* flag_0to1,
                                      uint32_t* seq_1_sig, uint32_t* flag_1to0, void* stream) {
    if (n_local_tiles <= 0 || n_local_tiles > kHeadReduceMaxG * 16 * 8)
        throw std::runtime_error("inkling2 dspark head step peer reduce hip: invalid tile count");
    const int n_tiles_total = (int) px::tiles(n_vocab);
    const int g = (n_local_tiles + 15) / 16 < kHeadReduceMaxG ? (n_local_tiles + 15) / 16 : kHeadReduceMaxG;
    const cudaStream_t s = (cudaStream_t) stream;
    head_step_peer_wait_copy_hip_kernel<<<dim3(1), dim3(128), 0, s>>>(
        static_cast<const DsFoldActPod*>(lat_act_peer), static_cast<DsFoldActPod*>(lat_act_cached), lat_cached_seq,
        seq_1_wait, flag_0to1, seq_1_sig, flag_1to0);
    head_step_peer_reduce_hip_kernel<<<dim3((unsigned) g), dim3(512), 0, s>>>(
        (const uint4*) fold_sc, (const uint32_t*) px::scales(const_cast<void*>(fold_sc), layout_n_rows, kDsRank),
        static_cast<const DsFoldActPod*>(lat_act_cached), lat_cached_seq, approx_shard, fold_bp_shard, cap, n_vocab,
        n_tiles_total, tile_offset, n_local_tiles, static_cast<DsHeadSoaPod*>(head_soa_local),
        static_cast<DsPeerTop64Pod*>(peer_top64_dst), ticket_1, seq_1_sig, flag_1to0);
    check("head step peer reduce hip");
}

void dspark_head_final_reduce_hip(const DsHead& h, const void* hq, const void* latq, int i, int n_drafts,
                                  int grid_g, const void* head_soa, const void* peer_top64, uint32_t* seq_0_wait,
                                  const uint32_t* flag_1to0, int32_t* prev, int32_t* ids, float* conf,
                                  const uint16_t* w1, uint16_t* w1_row, int32_t* stop_flag, int32_t* made,
                                  const float* cutoff, bool fuse_next_markov, const float* next_ctx_h,
                                  const float* ctx_f, const float* rnn_b, const uint16_t* w_sp,
                                  const float* next_state_in, float* next_state_out, float* latent, void* next_lat_q,
                                  void* next_lat_act, void* next_peer_lat_act, int32_t* ticket_0to1,
                                  uint32_t* seq_0_sig, uint32_t* flag_0to1, uint32_t* pick_bar, void* stream) {
    DsHeadFinalReduceArgs a{};
    a.h = h;
    a.xh_g = static_cast<const Q81*>(hq) + (size_t) i * kHeadNb;
    a.xl_g = static_cast<const Q81*>(latq);
    a.i = i;
    a.n_drafts = n_drafts;
    a.n_tiles_total = (int) px::tiles(h.n_vocab);
    a.grid_g = grid_g;
    a.head_soa = static_cast<const DsHeadSoaPod*>(head_soa);
    a.peer_top64 = static_cast<const DsPeerTop64Pod*>(peer_top64);
    a.seq_0_wait = seq_0_wait;
    a.flag_1to0 = flag_1to0;
    a.prev = prev;
    a.ids = ids;
    a.conf = conf;
    a.w1 = w1;
    a.w1_row = w1_row;
    a.stop_flag = stop_flag;
    a.made = made;
    a.cutoff = cutoff;
    a.next_ctx_h = next_ctx_h;
    a.ctx_f = ctx_f;
    a.rnn_b = rnn_b;
    a.w_sp = w_sp;
    a.next_state_in = next_state_in;
    a.next_state_out = next_state_out;
    a.latent = latent;
    a.next_lat_q = static_cast<Q81*>(next_lat_q);
    a.next_lat_act = static_cast<DsFoldActPod*>(next_lat_act);
    a.next_peer_lat_act = static_cast<DsFoldActPod*>(next_peer_lat_act);
    a.ticket_0to1 = ticket_0to1;
    a.seq_0_sig = seq_0_sig;
    a.flag_0to1 = flag_0to1;
    a.pick_bar = pick_bar;
    a.sys_wb = dspark_sys_wb_enabled();
    const cudaStream_t s = (cudaStream_t) stream;
    if (fuse_next_markov) {
        head_final_reduce_hip_kernel<true><<<dim3(kStepBlocks), dim3(512), 0, s>>>(a);
    } else {
        head_final_reduce_hip_kernel<false><<<dim3(1), dim3(512), 0, s>>>(a);
    }
    check("head final reduce hip");
}

bool dspark_head_step_final_reduce_hip(
    const void* fold_sc, int64_t layout_n_rows, const float* fold_bp_shard, const void* lat_act,
    const float* approx_shard, int tile_offset, int n_local_tiles, void* head_soa_scratch,
    const DsHead& h, const void* hq, const void* latq, int i, int n_drafts, const void* peer_top64,
    uint32_t* seq_0_wait, const uint32_t* flag_1to0, int32_t* prev, int32_t* ids, float* conf,
    const uint16_t* w1, uint16_t* w1_row, int32_t* stop_flag, int32_t* made, const float* cutoff,
    bool fuse_next_markov, const float* next_ctx_h, const float* ctx_f, const float* rnn_b,
    const uint16_t* w_sp, const float* next_state_in, float* next_state_out, float* latent,
    void* next_lat_q, void* next_lat_act, void* next_peer_lat_act, int32_t* ticket_0to1,
    uint32_t* seq_0_sig, uint32_t* flag_0to1, uint32_t* pick_bar, void* stream) {
    if (n_local_tiles <= 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const int resident = query_ds_step_final_resident(dev, fuse_next_markov);
    const int min_g = fuse_next_markov ? kStepBlocks : 1;
    const int want_g = (n_local_tiles + 15) / 16;
    const int max_g = resident < kHeadReduceMaxG ? resident : kHeadReduceMaxG;
    const int clamped_want = want_g < min_g ? min_g : want_g;
    const int grid_g = max_g < clamped_want ? max_g : clamped_want;
    constexpr int kMaxTilesPerCta = 512 / px::kPer;
    if (resident < min_g || grid_g < min_g || grid_g > resident || n_local_tiles > grid_g * kMaxTilesPerCta) {
        return false;
    }

    DsHeadStepFinalArgs a{};
    a.fold_wq = (const uint4*) fold_sc;
    a.fold_sc = (const uint32_t*) px::scales(const_cast<void*>(fold_sc), layout_n_rows, kDsRank);
    a.lat_act = static_cast<const DsFoldActPod*>(lat_act);
    a.approx_shard = approx_shard;
    a.fold_bp_shard = fold_bp_shard;
    a.tile_offset = tile_offset;
    a.n_local_tiles = n_local_tiles;
    a.head_soa_mut = static_cast<DsHeadSoaPod*>(head_soa_scratch);

    a.fin.h = h;
    a.fin.xh_g = static_cast<const Q81*>(hq) + (size_t) i * kHeadNb;
    a.fin.xl_g = static_cast<const Q81*>(latq);
    a.fin.i = i;
    a.fin.n_drafts = n_drafts;
    a.fin.n_tiles_total = (int) px::tiles(h.n_vocab);
    a.fin.grid_g = grid_g;
    a.fin.head_soa = static_cast<const DsHeadSoaPod*>(head_soa_scratch);
    a.fin.peer_top64 = static_cast<const DsPeerTop64Pod*>(peer_top64);
    a.fin.seq_0_wait = seq_0_wait;
    a.fin.flag_1to0 = flag_1to0;
    a.fin.prev = prev;
    a.fin.ids = ids;
    a.fin.conf = conf;
    a.fin.w1 = w1;
    a.fin.w1_row = w1_row;
    a.fin.stop_flag = stop_flag;
    a.fin.made = made;
    a.fin.cutoff = cutoff;
    a.fin.next_ctx_h = next_ctx_h;
    a.fin.ctx_f = ctx_f;
    a.fin.rnn_b = rnn_b;
    a.fin.w_sp = w_sp;
    a.fin.next_state_in = next_state_in;
    a.fin.next_state_out = next_state_out;
    a.fin.latent = latent;
    a.fin.next_lat_q = static_cast<Q81*>(next_lat_q);
    a.fin.next_lat_act = static_cast<DsFoldActPod*>(next_lat_act);
    a.fin.next_peer_lat_act = static_cast<DsFoldActPod*>(next_peer_lat_act);
    a.fin.ticket_0to1 = ticket_0to1;
    a.fin.seq_0_sig = seq_0_sig;
    a.fin.flag_0to1 = flag_0to1;
    a.fin.pick_bar = pick_bar;
    a.fin.sys_wb = dspark_sys_wb_enabled();

    const cudaStream_t s = (cudaStream_t) stream;
    if (fuse_next_markov) {
        head_step_final_reduce_hip_kernel<true><<<dim3((unsigned) grid_g), dim3(512), 0, s>>>(a);
    } else {
        head_step_final_reduce_hip_kernel<false><<<dim3((unsigned) grid_g), dim3(512), 0, s>>>(a);
    }
    check("head step final reduce hip");
    return true;
}
#endif

void dspark_head_pick(const DsHead& h, const void* hq, const void* latq, const float* approx, int i, void* scratch, int32_t* prev,
                      int32_t* ids, float* conf, const uint16_t* w1, uint16_t* w1_row, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    const int tiles = (int) px::tiles(h.n_vocab);
    float2* cand = (float2*) scratch;
    float2* part = cand + (size_t) tiles * px::kPer;
    launch_pdl(head_step_kernel, dim3((unsigned) ((tiles + kTilesPerBlock - 1) / kTilesPerBlock)), dim3(32 * kTilesPerBlock), 0, s,
               (const uint4*) h.fold_sc, (const uint32_t*) px::scales(const_cast<void*>(h.fold_sc), h.n_vocab, kDsRank),
               (const Q81*) latq, approx + (size_t) i * dspark_screen_rows(h.n_vocab), h.fold_bp, h.cap, h.n_vocab, tiles, cand,
               part);
    launch_pdl(head_final_kernel, dim3(1), dim3(512), 0, s, h, (const Q81*) hq + (size_t) i * kHeadNb, (const Q81*) latq, tiles,
               (const float2*) cand, (const float2*) part, prev, ids, conf, i, w1, w1_row);
    check("head pick");
}

void dspark_head_exact(const DsHead& h, const void* hq, const void* latq, int i, float* logits, void* stream) {
    head_exact_kernel<<<(unsigned) ((h.n_vocab + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
        h, (const Q81*) hq + (size_t) i * kHeadNb, (const Q81*) latq, logits);
    check("head exact");
}

void dspark_fold(const void* head_q8_0, int64_t n_rows, const uint16_t* w, const float* b, void* fold_q8_0, float* fold_b,
                 void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    fold_kernel<<<(unsigned) ((n_rows + kFoldRows - 1) / kFoldRows), kDsRank, 0, s>>>(
        static_cast<const uint8_t*>(head_q8_0), n_rows, w, static_cast<uint8_t*>(fold_q8_0));
    check("fold");
    fold_b_kernel<<<(unsigned) ((n_rows + 7) / 8), 256, 0, s>>>(static_cast<const uint8_t*>(head_q8_0), n_rows, b, fold_b);
    check("fold bias");
}

void dspark_split_rnn(const uint16_t* w, uint16_t* w_sp, uint16_t* w_h, uint16_t* w_f, void* stream) {
    split_rnn_kernel<<<kDsRnn, 256, 0, (cudaStream_t) stream>>>(w, w_sp, w_h, w_f);
    check("split");
}

// ---- batched multi-session commit & draft kernels -----------------------------------------------------------------------

namespace {

DsRopeFreq make_ds_rope(float base) {
    DsRopeFreq f{};
    for (int i = 0; i < kHeadDim / 2; ++i)
        f.inv_freq[i] = (float) std::pow((double) base, -2.0 * (double) i / (double) kHeadDim);
    return f;
}

// Thread d of a kHeadDim-thread block writes dim d of a cell's K and V row of one head: fp16, or with `ks` set the int8
// cache's rule (attn_qk_prepare's: per 64 values, scale amax / 127 stored fp16, codes rounded to nearest against the stored
// scale; a group is two warps). Every thread of the block calls it.
__device__ __forceinline__ void store_kv_row(int64_t row, int d, float k, float v, uint16_t* kc, uint16_t* vc, uint16_t* ks,
                                             uint16_t* vs) {
    const int64_t at = row * kHeadDim + d;
    if (!ks) {
        reinterpret_cast<__half*>(kc)[at] = __float2half_rn(k);
        reinterpret_cast<__half*>(vc)[at] = __float2half_rn(v);
        return;
    }
    __shared__ float mk[kHeadDim / 32], mv[kHeadDim / 32];
    float ak = fabsf(k), av = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, o));
        av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, o));
    }
    if ((d & 31) == 0) {
        mk[d >> 5] = ak;
        mv[d >> 5] = av;
    }
    __syncthreads();
    const int w0 = (d >> 5) & ~1;
    ak = fmaxf(mk[w0], mk[w0 + 1]);
    av = fmaxf(mv[w0], mv[w0 + 1]);
    const __half hk = __float2half_rn(ak / 127.0f), hv = __float2half_rn(av / 127.0f);
    const float sk = __half2float(hk), sv = __half2float(hv);
    const float qk = sk > 0.0f ? rintf(k / sk) : 0.0f, qv = sv > 0.0f ? rintf(v / sv) : 0.0f;
    reinterpret_cast<int8_t*>(kc)[at] = (int8_t) fmaxf(-127.0f, fminf(127.0f, qk));
    reinterpret_cast<int8_t*>(vc)[at] = (int8_t) fmaxf(-127.0f, fminf(127.0f, qv));
    if ((d & 63) == 0) {
        ks[row * (kHeadDim / 64) + d / 64] = __half_as_ushort(hk);
        vs[row * (kHeadDim / 64) + d / 64] = __half_as_ushort(hv);
    }
}
__global__ void __launch_bounds__(kThreads) mix_batch_kernel(const float* tap, int64_t tap_stride, DsMixArgs a,
                                                             float* __restrict__ out, int64_t out_stride,
                                                             const int32_t* pos, DsCommitSegs segs, int fr_cap) {
    pdl_wait();
    __shared__ float red[kThreads / 32];
    const int r = (int) blockIdx.x, j = (int) blockIdx.y;
    const int sk = segs.at_d ? basalt::kernels::seg_of(*segs.at_d, r) : 0;
    DsTapPtrs taps;
    for (int k = 0; k < kDsTargets; ++k) taps.p[k] = tap + (int64_t) k * tap_stride;
    mix_stage(r, j, taps, a, out, out_stride, pos, segs.fr[sk], fr_cap, nullptr, red);
}

__global__ void __launch_bounds__(kHeadDim) kv_commit_batch_kernel(const float* kb, const float* vb,
                                                                   const float* __restrict__ k_norm, float eps,
                                                                   DsRopeFreq rope, const int32_t* pos, DsCommitSegs segs,
                                                                   int64_t cap) {
    pdl_wait();
    __shared__ float red[kHeadDim / 32];
    __shared__ float xs[kHeadDim];
    const int t = (int) blockIdx.x, head = (int) blockIdx.y, d = (int) threadIdx.x;
    const float x = kb[((int64_t) t * kKvHeads + head) * kHeadDim + d];
    const float inv = rsqrtf(block_sum_128(x * x, red) / (float) kHeadDim + eps);
    float y = x * inv * k_norm[d];
    xs[d] = y;
    __syncthreads();
    constexpr int half = kHeadDim / 2;
    const int i = d < half ? d : d - half;
    const int32_t p = pos[t];
    float sn, cs;
    sincosf((float) p * rope.inv_freq[i], &sn, &cs);
    y = d < half ? y * cs - xs[d + half] * sn : y * cs + xs[d - half] * sn;
    const int sk = segs.at_d ? basalt::kernels::seg_of(*segs.at_d, t) : 0;
    const int64_t cell = cap > 0 ? (int64_t) p % cap : (int64_t) p;
    store_kv_row(cell * kKvHeads + head, d, y, vb[((int64_t) t * kKvHeads + head) * kHeadDim + d], segs.k[sk], segs.v[sk],
                 segs.ks[sk], segs.vs[sk]);
}

__global__ void __launch_bounds__(kThreads) block_inputs_batch_kernel(const uint16_t* __restrict__ emb,
                                                                      const int32_t* meta,
                                                                      const float* __restrict__ norm, float eps,
                                                                      const float* __restrict__ mask, int block,
                                                                      float* __restrict__ x, int32_t* __restrict__ prev,
                                                                      float* __restrict__ state, DsBatchFr frs, int fr_cap,
                                                                      float* __restrict__ fr_out,
                                                                      const uint16_t* __restrict__ w1,
                                                                      uint16_t* __restrict__ w1_row) {
    __shared__ float red[kThreads / 32];
    const int t = (int) blockIdx.x, b = (int) blockIdx.y;
    block_inputs_stage(t, emb, meta + 2 * b, norm, eps, mask, x + (int64_t) b * block * kWidth, nullptr, prev + b,
                       state + (int64_t) b * 2 * kDsRank, frs.fr[b], fr_cap, fr_out + (int64_t) b * kWidth, w1,
                       w1_row + (int64_t) b * kDsRank, red);
}

__global__ void __launch_bounds__(kHeadDim) block_qk_prep_batch_kernel(const float* q, const float* kb, const float* vb,
                                                                       const float* __restrict__ q_norm,
                                                                       const float* __restrict__ k_norm, float eps,
                                                                       DsRopeFreq rope, const int32_t* meta,
                                                                       int block, float* q_out, DsBatchKv kv, int64_t cap) {
    pdl_wait();
    __shared__ float red[kHeadDim / 32];
    __shared__ float xs[kHeadDim];
    const int row = (int) blockIdx.x, j = (int) blockIdx.y, d = (int) threadIdx.x;
    const int b = row / block, t = row - b * block;
    const bool is_q = j < kHeads;
    const int head = is_q ? j : j - kHeads;
    const float x = is_q ? q[((int64_t) row * kHeads + head) * kHeadDim + d]
                         : kb[((int64_t) row * kKvHeads + head) * kHeadDim + d];
    const float inv = rsqrtf(block_sum_128(x * x, red) / (float) kHeadDim + eps);
    float y = x * inv * (is_q ? q_norm[d] : k_norm[d]);
    xs[d] = y;
    __syncthreads();
    constexpr int half = kHeadDim / 2;
    const int i = d < half ? d : d - half;
    const int32_t p = meta[2 * b + 1] + t;
    float sn, cs;
    sincosf((float) p * rope.inv_freq[i], &sn, &cs);
    y = d < half ? y * cs - xs[d + half] * sn : y * cs + xs[d - half] * sn;
    if (is_q) {
        q_out[((int64_t) row * kHeads + head) * kHeadDim + d] = y;
        return;
    }
    const int64_t cell = cap > 0 ? (int64_t) p % cap : (int64_t) p;
    store_kv_row(cell * kKvHeads + head, d, y, vb[((int64_t) row * kKvHeads + head) * kHeadDim + d], kv.k[b], kv.v[b], kv.ks[b],
                 kv.vs[b]);
}

__global__ void __launch_bounds__(256) pack_draft_rows_kernel(const float* h_chunk, int block, int slot0,
                                                              int n_max, float* __restrict__ hd_all) {
    pdl_wait();
    const int row = (int) blockIdx.x;
    const int c = row / n_max, i = row - c * n_max;
    const float4* src = reinterpret_cast<const float4*>(h_chunk + ((int64_t) c * block + 1 + i) * kWidth);
    float4* dst = reinterpret_cast<float4*>(hd_all + ((int64_t) (slot0 + c) * n_max + i) * kWidth);
    for (int j = threadIdx.x; j < kWidth / 4; j += 256) dst[j] = src[j];
}

#if !defined(BASALT_HIP)
// A copy's columns (q8_1 rows of NB blocks) in the layout the tensor-core screens read: for group g and column c,
// the eight code words in the order a B fragment's thread t takes them (words t and 4 + t), and for a column pair the scales
// {d, d', 1.5 s, 1.5 s'} (s = d times the code sum, screen_x's terms). Columns past `cols` up to the next kMmaCols are zeros.
template <int NB>
__global__ void __launch_bounds__(256) screen_cols_kernel(const Q81* __restrict__ x, int cols, int cols_pad,
                                                          int* __restrict__ xq, float* __restrict__ xm) {
    pdl_wait();
    const int i = (int) blockIdx.x * 256 + threadIdx.x;
    if (i >= NB * cols_pad) return;
    const int g = i / cols_pad, c = i - g * cols_pad;
    int q[8] = {};
    float d = 0.f, s15 = 0.f;
    if (c < cols) {
        const Q81& b = x[(size_t) c * NB + g];
        const int* qs = reinterpret_cast<const int*>(b.qs);
        int sum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q[k] = qs[k];
            sum = __dp4a(0x01010101, q[k], sum);
        }
        d = __low2float(b.ds);
        s15 = __fmul_rn(__fmul_rn(d, (float) sum), 1.5f);
    }
    int4* dq = reinterpret_cast<int4*>(xq + (size_t) i * 8);
    dq[0] = make_int4(q[0], q[4], q[1], q[5]);
    dq[1] = make_int4(q[2], q[6], q[3], q[7]);
    float* dm = xm + ((size_t) g * (cols_pad / 2) + c / 2) * 4 + (c & 1);
    dm[0] = d;
    dm[2] = s15;
}

__device__ __forceinline__ void screen_mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src)
                 : "memory");
}

// head_base_kernel's scores for any number of columns on int8 tensor cores, bit for bit: a group's integer dot (its 32 2-bit levels times the
// column's codes) is exact in int32 whichever instruction computes it, so mma.sync m16n8k32 takes it for 16 copy rows x 8
// columns. A word's levels at shift 2 t are a B fragment thread t's codes (screen_acc pairs them so), so lane t's A
// registers are the words shifted by 2 t. The float terms follow screen_acc's order: each quarter of the row (18 groups,
// one reference warp's) is summed from zero in group order as fma(scale, fma(d, P, -1.5 s), acc), and the quarters are
// added in warp order. A block takes four tiles (128 copy rows, a warp 16 of them) against every column, kMmaCols columns
// at a time; a step is one word of the rows (two groups): the rows' words and scales and the columns' codes and scales
// for it are copied into a ring of shared memory kMmaStages - 1 steps ahead.
constexpr int kMmaTiles = 4;
constexpr int kMmaThreads = 32 * 2 * kMmaTiles;
constexpr int kMmaCols = 32;
constexpr int kMmaStages = 4;
struct MmaStage {
    uint4 w[kMmaTiles][32];             // the rows' word of the step
    uint32_t s[kMmaTiles][32];          // their two groups' scales
    int q[2][kMmaCols * 8];             // the columns' codes (screen_cols_kernel's order), a group each
    float4 m[2][kMmaCols / 2];          // the columns' scales
};
constexpr int kMmaPieces = (int) sizeof(MmaStage) / 16;
constexpr int kMmaCopies = (kMmaPieces + kMmaThreads - 1) / kMmaThreads;   // a thread's 16-byte copies of a stage

__global__ void __launch_bounds__(kMmaThreads, 2) head_base_mma_kernel(const uint4* __restrict__ wq,
                                                                       const uint32_t* __restrict__ sc,
                                                                       const int* __restrict__ xq,
                                                                       const float4* __restrict__ xm, int cols,
                                                                       int cols_pad, int64_t n_tiles, int64_t n_pad,
                                                                       float* __restrict__ approx) {
    constexpr int kNw4 = kWidth / 64, kQuarter = kNw4 / 4;
    constexpr int kW = kMmaTiles * 32, kS = kMmaTiles * 8, kQ = 2 * kMmaCols * 2;   // pieces: words, scales, codes
    __shared__ MmaStage ring[kMmaStages];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int64_t tile0 = (int64_t) blockIdx.x * kMmaTiles;
    const int n_here = (int) (n_tiles - tile0 < kMmaTiles ? n_tiles - tile0 : kMmaTiles);
    const int steps = cols_pad / kMmaCols * kNw4;
    // this thread's pieces of a stage (16-byte copies): its k-th piece of step s (word w4 of chunk c) is copied from
    // src[k] + w4 * w_step[k] + c * c_step[k] (the rows' parts are constant data, the columns' are not)
    const char* src[kMmaCopies];
    int w_step[kMmaCopies], c_step[kMmaCopies];
#pragma unroll
    for (int k = 0; k < kMmaCopies; ++k) {
        const int p = tid + k * kMmaThreads;
        if (p < kW) {
            const int t = min(p >> 5, n_here - 1);
            src[k] = reinterpret_cast<const char*>(wq + (size_t) (tile0 + t) * kNw4 * 32 + (p & 31));
            w_step[k] = 32 * 16, c_step[k] = 0;
        } else if (p < kW + kS) {
            const int i = p - kW, t = min(i >> 3, n_here - 1);
            src[k] = reinterpret_cast<const char*>(sc + (size_t) (tile0 + t) * kNw4 * 32 + (i & 7) * 4);
            w_step[k] = 32 * 4, c_step[k] = 0;
        } else if (p < kW + kS + kQ) {
            const int i = p - kW - kS, h = i / (kQ / 2), j = i - h * (kQ / 2);
            src[k] = reinterpret_cast<const char*>(xq + (size_t) h * cols_pad * 8 + j * 4);
            w_step[k] = 2 * cols_pad * 32, c_step[k] = kMmaCols * 32;
        } else {
            const int i = p - kW - kS - kQ, h = i / (kMmaCols / 2), j = i - h * (kMmaCols / 2);
            src[k] = reinterpret_cast<const char*>(xm + (size_t) h * (cols_pad / 2) + (p < kMmaPieces ? j : 0));
            w_step[k] = cols_pad * 16, c_step[k] = kMmaCols * 8;
        }
    }
    auto stage = [&](int s) {
        if (s < steps) {
            char* dst = reinterpret_cast<char*>(&ring[s % kMmaStages]);
            const int w4 = s % kNw4, c = s / kNw4;
#pragma unroll
            for (int k = 0; k < kMmaCopies; ++k)
                if (tid + k * kMmaThreads < kMmaPieces)
                    cp16(dst + (tid + k * kMmaThreads) * 16, src[k] + w4 * w_step[k] + c * c_step[k]);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    pdl_wait();
#pragma unroll
    for (int s = 0; s < kMmaStages - 1; ++s) stage(s);
    const int tl = warp >> 1, l0 = (warp & 1) * 16 + gid, sh = 2 * tig;
    const int64_t row0 = (tile0 + tl) * 32 + l0;
    const bool live = tl < n_here;
    float acc[kMmaCols / 8][4], tot[kMmaCols / 8][4];
    for (int s = 0; s < steps; ++s) {
        const int w4 = s % kNw4;
        asm volatile("cp.async.wait_group %0;\n" ::"n"(kMmaStages - 2) : "memory");
        __syncthreads();
        stage(s + kMmaStages - 1);
        if (w4 == 0) {
#pragma unroll
            for (int t = 0; t < kMmaCols / 8; ++t)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[t][e] = 0.f, tot[t][e] = 0.f;
        }
        const MmaStage& st = ring[s % kMmaStages];
        const uint4 wa = st.w[tl][l0], wb = st.w[tl][l0 + 8];
        const uint32_t sa = st.s[tl][l0], sb = st.s[tl][l0 + 8];
        const uint32_t va[4] = {wa.x, wa.y, wa.z, wa.w}, vb[4] = {wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const uint32_t a[4] = {(va[2 * hh] >> sh) & 0x03030303u, (vb[2 * hh] >> sh) & 0x03030303u,
                                   (va[2 * hh + 1] >> sh) & 0x03030303u, (vb[2 * hh + 1] >> sh) & 0x03030303u};
            const float sga = __half2float(__ushort_as_half((unsigned short) (hh ? (sa >> 16) : (sa & 0xffff))));
            const float sgb = __half2float(__ushort_as_half((unsigned short) (hh ? (sb >> 16) : (sb & 0xffff))));
#pragma unroll
            for (int t = 0; t < kMmaCols / 8; ++t) {
                const int2 bq = *reinterpret_cast<const int2*>(&st.q[hh][(t * 8 + gid) * 8 + 2 * tig]);
                const float4 m = st.m[hh][t * 4 + tig];
                int p[4];
                screen_mma(p, a, (uint32_t) bq.x, (uint32_t) bq.y);
                acc[t][0] = __fmaf_rn(sga, __fmaf_rn(m.x, (float) p[0], -m.z), acc[t][0]);
                acc[t][1] = __fmaf_rn(sga, __fmaf_rn(m.y, (float) p[1], -m.w), acc[t][1]);
                acc[t][2] = __fmaf_rn(sgb, __fmaf_rn(m.x, (float) p[2], -m.z), acc[t][2]);
                acc[t][3] = __fmaf_rn(sgb, __fmaf_rn(m.y, (float) p[3], -m.w), acc[t][3]);
            }
        }
        if (w4 % kQuarter == kQuarter - 1) {
#pragma unroll
            for (int t = 0; t < kMmaCols / 8; ++t)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    tot[t][e] = w4 < kQuarter ? acc[t][e] : __fadd_rn(tot[t][e], acc[t][e]);
                    acc[t][e] = 0.f;
                }
        }
        if (w4 == kNw4 - 1 && live) {
            const int c0 = s / kNw4 * kMmaCols;
#pragma unroll
            for (int t = 0; t < kMmaCols / 8; ++t) {
                const int c = c0 + t * 8 + 2 * tig;
                if (c < cols) {
                    approx[(size_t) c * n_pad + row0] = tot[t][0];
                    approx[(size_t) c * n_pad + row0 + 8] = tot[t][2];
                }
                if (c + 1 < cols) {
                    approx[(size_t) (c + 1) * n_pad + row0] = tot[t][1];
                    approx[(size_t) (c + 1) * n_pad + row0 + 8] = tot[t][3];
                }
            }
        }
    }
}
#endif  // !defined(BASALT_HIP)

#if defined(BASALT_HIP)
__global__ void __launch_bounds__(128, 8)
head_base_batch_hip_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                           const Q81* __restrict__ x, int cols, int n_tiles, int64_t n_pad,
                           float* __restrict__ approx) {
    constexpr int kNw4 = kWidth / 64;   // 36
    using i32x4_v = int32_t __attribute__((__vector_size__(16)));
    using u32x4_v = uint32_t __attribute__((__vector_size__(16)));

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int tile = (int) blockIdx.x * 4 + warp;
    if (tile >= n_tiles) return;

    const auto* wq_g = as_gptr(reinterpret_cast<const u32x4_v*>(wq));
    const auto* sc_g = as_gptr(sc);
    auto* approx_g = as_gptr(approx);
    const size_t base = (size_t) tile * kNw4 * 32 + lane;
    const int64_t row = (int64_t) tile * 32 + lane;
    pdl_wait();

    for (int c0 = 0; c0 < cols; c0 += kDsDrafts) {
        const int cn = (cols - c0) < kDsDrafts ? (cols - c0) : kDsDrafts;
        float acc[kDsDrafts];
#pragma unroll
        for (int r = 0; r < kDsDrafts; ++r) acc[r] = 0.0f;

        u32x4_v w_cur = wq_g[base];
        uint32_t s_cur = sc_g[base];
        const auto* x_c = as_cptr(x + (size_t) c0 * kHeadNb);

#pragma clang loop unroll(disable)
        for (int w4 = 0; w4 < kNw4; ++w4) {
            u32x4_v w_nxt = u32x4_v{0u, 0u, 0u, 0u};
            uint32_t s_nxt = 0u;
            if (w4 + 1 < kNw4) {
                w_nxt = wq_g[base + (size_t) (w4 + 1) * 32];
                s_nxt = sc_g[base + (size_t) (w4 + 1) * 32];
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int g = 2 * w4 + hh;
                const float sg = __half2float(__ushort_as_half((unsigned short) (hh ? (s_cur >> 16) : (s_cur & 0xffff))));
                const uint32_t v0 = hh ? w_cur[2] : w_cur[0];
                const uint32_t v1 = hh ? w_cur[3] : w_cur[1];
                const int q00 = (int) (v0 & 0x03030303u);
                const int q01 = (int) ((v0 >> 2) & 0x03030303u);
                const int q02 = (int) ((v0 >> 4) & 0x03030303u);
                const int q03 = (int) ((v0 >> 6) & 0x03030303u);
                const int q10 = (int) (v1 & 0x03030303u);
                const int q11 = (int) ((v1 >> 2) & 0x03030303u);
                const int q12 = (int) ((v1 >> 4) & 0x03030303u);
                const int q13 = (int) ((v1 >> 6) & 0x03030303u);
#pragma unroll
                for (int r = 0; r < kDsDrafts; ++r) {
                    if (r >= cn) break;
                    const auto* blk = &x_c[(size_t) r * kHeadNb + g];
                    const auto* qp = reinterpret_cast<const int32_t __attribute__((address_space(4)))*>(blk->qs);
                    const int x00 = qp[0], x01 = qp[1], x02 = qp[2], x03 = qp[3];
                    const int x10 = qp[4], x11 = qp[5], x12 = qp[6], x13 = qp[7];
                    int P = 0;
                    P = DP4A(q00, x00, P);
                    P = DP4A(q01, x01, P);
                    P = DP4A(q02, x02, P);
                    P = DP4A(q03, x03, P);
                    P = DP4A(q10, x10, P);
                    P = DP4A(q11, x11, P);
                    P = DP4A(q12, x12, P);
                    P = DP4A(q13, x13, P);
                    int isum = 0;
                    isum = DP4A(0x01010101, x00, isum);
                    isum = DP4A(0x01010101, x01, isum);
                    isum = DP4A(0x01010101, x02, isum);
                    isum = DP4A(0x01010101, x03, isum);
                    isum = DP4A(0x01010101, x10, isum);
                    isum = DP4A(0x01010101, x11, isum);
                    isum = DP4A(0x01010101, x12, isum);
                    isum = DP4A(0x01010101, x13, isum);
                    const uint32_t ds_u = *reinterpret_cast<const uint32_t __attribute__((address_space(4)))*>(&blk->ds);
                    const float d8 = __half2float(__ushort_as_half((unsigned short) (ds_u & 0xffffu)));
                    acc[r] += sg * (d8 * (float) P - 1.5f * (d8 * (float) isum));
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            w_cur = w_nxt;
            s_cur = s_nxt;
        }
#pragma unroll
        for (int r = 0; r < kDsDrafts; ++r) {
            if (r >= cn) break;
            approx_g[(int64_t) (c0 + r) * n_pad + row] = acc[r];
        }
    }
}
#else
// Reads the 2-bit head screen once into registers and scores all `count` sessions' `n_max` draft rows.
__global__ void __launch_bounds__(128) head_base_batch_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                                                              const Q81* x, int count, int n_max,
                                                              int64_t n_pad, float* __restrict__ approx) {
    constexpr int kNw4 = kWidth / 64, NW = kNw4 / 4;
    __shared__ __align__(16) int xi[kDsDrafts][kWidth / 4];
    __shared__ float xs[kDsDrafts][kHeadNb], xdd[kDsDrafts][kHeadNb];
    __shared__ float red[kDsDrafts][4][32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int64_t tile = blockIdx.x;
    const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;
    uint4 w[NW];
    uint32_t s[NW];
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        w[j] = __ldcs(wq + base + (size_t) j * 32);
        s[j] = __ldcs(sc + base + (size_t) j * 32);
    }
    pdl_wait();
    const int64_t row = tile * 32 + lane;
    for (int b = 0; b < count; ++b) {
        if (b > 0) __syncthreads();
        const Q81* xb = x + (size_t) b * n_max * kHeadNb;
        for (int r = 0; r < n_max; ++r) screen_x(xb + (size_t) r * kHeadNb, kHeadNb, xi[r], xs[r], xdd[r], tid, 128);
        __syncthreads();
#pragma unroll
        for (int r = 0; r < kDsDrafts; ++r)
            if (r < n_max) red[r][warp][lane] = screen_acc<NW>(w, s, warp * NW, xi[r], xs[r], xdd[r]);
        __syncthreads();
        float* apb = approx + (size_t) b * n_max * n_pad;
        for (int r = warp; r < n_max; r += 4)
            apb[r * n_pad + row] = red[r][0][lane] + red[r][1][lane] + red[r][2][lane] + red[r][3][lane];
    }
}
#endif

__global__ void __launch_bounds__(kStepWarps * 32) markov_step_batch_kernel(const float* ctx_h,
                                                                            const float* ctx_f,
                                                                            const float* __restrict__ bias,
                                                                            const uint16_t* __restrict__ w_sp,
                                                                            const uint16_t* w1_row,
                                                                            float* state, int step_i,
                                                                            int n_max, float* __restrict__ latent) {
    pdl_wait();
    __shared__ float xs[2 * kDsRank];
    const int blk = (int) blockIdx.x, b = (int) blockIdx.y;
    const float* st_in = state + ((size_t) b * 2 + (step_i & 1)) * kDsRank;
    float* st_out = state + ((size_t) b * 2 + ((step_i + 1) & 1)) * kDsRank;
    markov_step_stage(blk, ctx_h + ((size_t) b * n_max + step_i) * kDsRnn, ctx_f + (size_t) b * kDsRnn, bias, w_sp,
                      w1_row + (size_t) b * kDsRank, st_in, st_out, latent + (size_t) b * kDsRank, xs);
}

#if !defined(BASALT_HIP)
// head_step_batch's scores and tile summaries for every slot of a call at once, bit for bit: the fold copy's group dots
// on int8 tensor cores (as head_base_mma_kernel: exact int32, then screen_acc's float terms in group order), the score
// capf(approx + dot + bias, cap) into shared memory, then a warp per tile takes each slot's softmax partial and best kPer
// rows with head_step_kernel's code. A block takes kStepTiles tiles (a warp 16 rows) and the slots' latents
// (screen_cols_kernel's layout); the copy is read once for all the slots.
constexpr int kStepTiles = 2;
constexpr int kStepThreads = 32 * 2 * kStepTiles;
constexpr int kStepSlotsMax = 64;
struct StepSmem {
    float v[kStepTiles][kStepSlotsMax][32];
};
__global__ void __launch_bounds__(kStepThreads) head_step_mma_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                                                                     const int* xq, const float4* xm, const float* approx,
                                                                     const float* __restrict__ fold_bp, float cap, int64_t n_rows,
                                                                     int n_tiles, int step_i, int n_max, int64_t n_pad, int count,
                                                                     uint8_t* __restrict__ scratch, size_t scratch_stride) {
    constexpr int kNw4 = kDsRank / 64;
    extern __shared__ __align__(16) uint8_t step_smem[];
    StepSmem& sm = *reinterpret_cast<StepSmem*>(step_smem);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int tile0 = (int) blockIdx.x * kStepTiles, tl = warp >> 1, tile = tile0 + tl;
    const int l0 = (warp & 1) * 16 + gid, sh = 2 * tig;
    const bool live = tile < n_tiles;
    uint4 wa[kNw4], wb[kNw4];
    uint32_t sa[kNw4], sb[kNw4];
#pragma unroll
    for (int j = 0; j < kNw4; ++j) {   // constant data: read before the wait
        const size_t at = ((size_t) (live ? tile : 0) * kNw4 + j) * 32 + l0;
        wa[j] = __ldcs(wq + at);
        wb[j] = __ldcs(wq + at + 8);
        sa[j] = __ldcs(sc + at);
        sb[j] = __ldcs(sc + at + 8);
    }
    const int64_t row0 = (int64_t) tile * 32 + l0;
    const float fba = live ? __ldg(fold_bp + row0) : 0.f, fbb = live ? __ldg(fold_bp + row0 + 8) : 0.f;
    const bool reala = live && token_of(row0, n_tiles) < n_rows, realb = live && token_of(row0 + 8, n_tiles) < n_rows;
    pdl_wait();
    pdl_launch_dependents();
    const int cols8 = (count + 7) / 8 * 8;
    const float ninf = __int_as_float(0xff800000);
    for (int t = 0; t < cols8 / 8; ++t) {
        float ap[4];   // the head terms, requested before the dots
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int c = t * 8 + 2 * tig + (e & 1);
            const bool hi = e >= 2;
            ap[e] = c < count && (hi ? realb : reala) ? approx[((size_t) c * n_max + step_i) * n_pad + row0 + (hi ? 8 : 0)] : 0.f;
        }
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int j = 0; j < kNw4; ++j) {
            const uint32_t va[4] = {wa[j].x, wa[j].y, wa[j].z, wa[j].w}, vb[4] = {wb[j].x, wb[j].y, wb[j].z, wb[j].w};
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int g = 2 * j + hh;
                const uint32_t a[4] = {(va[2 * hh] >> sh) & 0x03030303u, (vb[2 * hh] >> sh) & 0x03030303u,
                                       (va[2 * hh + 1] >> sh) & 0x03030303u, (vb[2 * hh + 1] >> sh) & 0x03030303u};
                const float sga = __half2float(__ushort_as_half((unsigned short) (hh ? (sa[j] >> 16) : (sa[j] & 0xffff))));
                const float sgb = __half2float(__ushort_as_half((unsigned short) (hh ? (sb[j] >> 16) : (sb[j] & 0xffff))));
                const int2 bq = __ldg(reinterpret_cast<const int2*>(xq + ((size_t) g * cols8 + t * 8 + gid) * 8) + tig);
                const float4 m = __ldg(xm + (size_t) g * (cols8 / 2) + t * 4 + tig);
                int p[4];
                screen_mma(p, a, (uint32_t) bq.x, (uint32_t) bq.y);
                acc[0] = __fmaf_rn(sga, __fmaf_rn(m.x, (float) p[0], -m.z), acc[0]);
                acc[1] = __fmaf_rn(sga, __fmaf_rn(m.y, (float) p[1], -m.w), acc[1]);
                acc[2] = __fmaf_rn(sgb, __fmaf_rn(m.x, (float) p[2], -m.z), acc[2]);
                acc[3] = __fmaf_rn(sgb, __fmaf_rn(m.y, (float) p[3], -m.w), acc[3]);
            }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int c = t * 8 + 2 * tig + (e & 1);
            const bool hi = e >= 2;
            if (c < count) {
                float v = ninf;
                if (hi ? realb : reala) v = capf(ap[e] + acc[e] + (hi ? fbb : fba), cap);
                sm.v[tl][c][l0 + (hi ? 8 : 0)] = v;
            }
        }
    }
    __syncthreads();
    // a warp per tile and half the slots, kSumm slots at a time side by side: head_step_kernel's warp code (lane = row)
    constexpr int kSumm = 4;
    const int ptile = tile0 + tl;
    if (ptile >= n_tiles) return;
    const int half = (count + 1) / 2, b0 = (warp & 1) * half, b1 = min(count, b0 + half);
    for (int bs = b0; bs < b1; bs += kSumm) {
        float v[kSumm], m[kSumm], e[kSumm];
#pragma unroll
        for (int u = 0; u < kSumm; ++u) v[u] = bs + u < b1 ? sm.v[tl][bs + u][lane] : ninf;
#pragma unroll
        for (int u = 0; u < kSumm; ++u) m[u] = v[u];
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int u = 0; u < kSumm; ++u) m[u] = fmaxf(m[u], __shfl_xor_sync(0xffffffffu, m[u], o));
#pragma unroll
        for (int u = 0; u < kSumm; ++u) e[u] = v[u] > ninf ? __expf(v[u] - m[u]) : 0.0f;
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int u = 0; u < kSumm; ++u) e[u] += __shfl_xor_sync(0xffffffffu, e[u], o);
#pragma unroll
        for (int u = 0; u < kSumm; ++u)
            if (lane == 0 && bs + u < b1)
                reinterpret_cast<float2*>(scratch + (size_t) (bs + u) * scratch_stride)[(size_t) n_tiles * px::kPer + ptile] =
                    make_float2(m[u], e[u]);
        for (int k = 0; k < px::kPer; ++k) {
            float bv[kSumm];
            int bi[kSumm];
#pragma unroll
            for (int u = 0; u < kSumm; ++u) bv[u] = v[u], bi[u] = lane;
#pragma unroll
            for (int o = 16; o; o >>= 1)
#pragma unroll
                for (int u = 0; u < kSumm; ++u) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv[u], o);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi[u], o);
                    if (ov > bv[u] || (ov == bv[u] && oi < bi[u])) { bv[u] = ov; bi[u] = oi; }
                }
#pragma unroll
            for (int u = 0; u < kSumm; ++u) {
                if (lane == 0 && bs + u < b1)
                    reinterpret_cast<float2*>(scratch + (size_t) (bs + u) * scratch_stride)[ptile * px::kPer + k] =
                        make_float2(bv[u], __int_as_float(ptile * 32 + bi[u]));
                if (lane == bi[u]) v[u] = ninf;
            }
        }
    }
}
#else
__global__ void __launch_bounds__(32 * kTilesPerBlock) head_step_batch_kernel(const uint4* __restrict__ wq,
                                                                              const uint32_t* __restrict__ sc,
                                                                              const Q81* lat_step,
                                                                              const float* approx,
                                                                              const float* __restrict__ fold_bp, float cap,
                                                                              int64_t n_rows, int n_tiles, int step_i,
                                                                              int n_max, int64_t n_pad,
                                                                              uint8_t* __restrict__ scratch,
                                                                              size_t scratch_stride) {
    constexpr int kNw4 = kDsRank / 64;
    __shared__ __align__(16) int xi[kDsRank / 4];
    __shared__ float xs[kFoldNb], xdd[kFoldNb];
    const int tid = threadIdx.x, lane = tid & 31, b = (int) blockIdx.y;
    const int tile = (int) blockIdx.x * kTilesPerBlock + (tid >> 5);
    const int64_t row = (int64_t) tile * 32 + lane;
    const bool live = tile < n_tiles, real = live && token_of(row, n_tiles) < n_rows;
    uint4 w[kNw4];
    uint32_t s[kNw4];
    float fb = 0.f;
#pragma unroll
    for (int j = 0; j < kNw4; ++j) {
        const size_t at = ((size_t) (live ? tile : 0) * kNw4 + j) * 32 + lane;
        w[j] = __ldcs(wq + at);
        s[j] = __ldcs(sc + at);
    }
    if (live) fb = __ldg(fold_bp + row);
    pdl_wait();
    pdl_launch_dependents();
    screen_x(lat_step + (size_t) b * kFoldNb, kFoldNb, xi, xs, xdd, tid, 32 * kTilesPerBlock);
    __syncthreads();
    if (!live) return;
    float2* cand = reinterpret_cast<float2*>(scratch + (size_t) b * scratch_stride);
    float2* part = cand + (size_t) n_tiles * px::kPer;
    const float* ap = approx + ((size_t) b * n_max + step_i) * n_pad;
    const float ninf = __int_as_float(0xff800000);
    float v = ninf;
    if (real) v = capf(ap[row] + screen_acc<kNw4>(w, s, 0, xi, xs, xdd) + fb, cap);
    float m = v;
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float e = v > ninf ? __expf(v - m) : 0.0f;
#pragma unroll
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if (lane == 0) part[tile] = make_float2(m, e);
    for (int k = 0; k < px::kPer; ++k) {
        float bv = v;
        int bi = lane;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) cand[tile * px::kPer + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
        if (lane == bi) v = ninf;
    }
}
#endif

__global__ void __launch_bounds__(512) head_final_batch_kernel(DsHead h, const Q81* __restrict__ hq,
                                                               const Q81* __restrict__ lat_step, int n_tiles, int step_i,
                                                               int n_max, const uint8_t* __restrict__ scratch,
                                                               size_t scratch_stride, int32_t* __restrict__ prev,
                                                               int32_t* __restrict__ ids, float* __restrict__ conf,
                                                               const uint16_t* __restrict__ w1,
                                                               uint16_t* __restrict__ w1_row) {
    __shared__ Q81 xh[kHeadNb], xl[kFoldNb];
    __shared__ px::Final f;
    __shared__ uint4 wr[px::kMaxCand][kW1Words];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, b = (int) blockIdx.x;
    pdl_wait();
    pdl_launch_dependents();
    if (tid == 0) f.cnt = 0;
    const Q81* xh_g = hq + ((size_t) b * n_max + step_i) * kHeadNb;
    const Q81* xl_g = lat_step + (size_t) b * kFoldNb;
    exact_x(xh_g, xl_g, xh, xl, tid, 512);
    const float2* cand = reinterpret_cast<const float2*>(scratch + (size_t) b * scratch_stride);
    const float2* part = cand + (size_t) n_tiles * px::kPer;
    int32_t* prev_b = prev + b;
    int32_t* ids_b = ids + (size_t) b * kDsBlock;
    float* conf_b = conf + (size_t) b * kDsBlock;
    uint16_t* w1_b = w1_row + (size_t) b * kDsRank;
    const int n = collect_tiles(f, n_tiles, cand, part, prev_b, conf_b + step_i);
    if (n == 0) {
        if (tid == 0) ids_b[step_i] = *prev_b;
        if (warp == 0) reinterpret_cast<uint4*>(w1_b)[lane] = reinterpret_cast<const uint4*>(w1 + (int64_t) *prev_b * kDsRank)[lane];
        return;
    }
    for (int c = warp; c < n; c += 16) {
        const int64_t tok = token_of(f.list[c], n_tiles);
        wr[c][lane] = reinterpret_cast<const uint4*>(w1 + tok * kDsRank)[lane];
        const float y = exact_logit(h, tok, xh, xl, lane);
        if (lane == 0) {
            f.ex[c] = y;
            f.list[c] = (int) tok;
        }
    }
    __syncthreads();
    px::pick_block<false>(f, n, n_tiles, nullptr, part, prev_b, conf_b + step_i);
    __syncthreads();
    const int pick = *prev_b;
    if (tid == 0) ids_b[step_i] = pick;
    for (int c = warp; c < n; c += 16)
        if (f.list[c] == pick) reinterpret_cast<uint4*>(w1_b)[lane] = wr[c][lane];
}

}  // namespace

void dspark_mix_batch(const float* tap, int64_t tap_stride, int rows, const DsMixArgs& a, float* out, int64_t out_stride,
                      const int32_t* pos, const DsCommitSegs& segs, int fr_cap, void* stream) {
    if (rows <= 0) return;
    launch_pdl(mix_batch_kernel, dim3((unsigned) rows, kDsMixes), dim3(kThreads), 0, (cudaStream_t) stream, tap, tap_stride, a,
               out, out_stride, pos, segs, fr_cap);
    check("mix batch");
}

void dspark_kv_commit_batch(const float* kb, const float* vb, const float* k_norm, float eps, float rope_base,
                            const int32_t* pos, int rows, const DsCommitSegs& segs, int64_t cap, void* stream) {
    if (rows <= 0) return;
    launch_pdl(kv_commit_batch_kernel, dim3((unsigned) rows, kKvHeads), dim3(kHeadDim), 0, (cudaStream_t) stream, kb, vb,
               k_norm, eps, make_ds_rope(rope_base), pos, segs, cap);
    check("kv commit batch");
}

void dspark_block_inputs_batch(const uint16_t* embedding, const int32_t* meta, const float* embed_norm, float eps,
                               const float* mask, int block, int count, float* x, int32_t* prev, float* state,
                               const DsBatchFr& frs, int fr_cap, float* fr_out, const uint16_t* w1, uint16_t* w1_row,
                               void* stream) {
    if (count <= 0) return;
    block_inputs_batch_kernel<<<dim3((unsigned) block, (unsigned) count), kThreads, 0, (cudaStream_t) stream>>>(
        embedding, meta, embed_norm, eps, mask, block, x, prev, state, frs, fr_cap, fr_out, w1, w1_row);
    check("block inputs batch");
}

void dspark_block_qk_prep_batch(const float* q, const float* kb, const float* vb, const float* q_norm, const float* k_norm,
                                float eps, float rope_base, const int32_t* meta, int block, int count, float* q_out,
                                const DsBatchKv& kv, int64_t cap, void* stream) {
    if (count <= 0) return;
    launch_pdl(block_qk_prep_batch_kernel, dim3((unsigned) (count * block), kHeads + kKvHeads), dim3(kHeadDim), 0,
               (cudaStream_t) stream, q, kb, vb, q_norm, k_norm, eps, make_ds_rope(rope_base), meta, block, q_out, kv, cap);
    check("block qk prep batch");
}

void dspark_pack_draft_rows(const float* h_chunk, int block, int count_chunk, int slot0, int n_max, float* hd_all,
                            void* stream) {
    if (count_chunk <= 0 || n_max <= 0) return;
    launch_pdl(pack_draft_rows_kernel, dim3((unsigned) (count_chunk * n_max)), dim3(256), 0, (cudaStream_t) stream, h_chunk,
               block, slot0, n_max, hd_all);
    check("pack draft rows");
}

size_t dspark_head_base_cols_bytes(int cols) {
#if defined(BASALT_HIP)
    (void) cols;
    return 16;
#else
    const size_t cols_pad = (size_t) (cols + kMmaCols - 1) / kMmaCols * kMmaCols;
    return cols_pad * kHeadNb * (8 * sizeof(int) + 2 * sizeof(float));
#endif
}

void dspark_head_base_batch(const DsHead& h, const void* hq, int count, int n_max, void* cols_scratch, float* approx,
                            void* stream) {
    if (count <= 0 || n_max < 1 || n_max > kDsDrafts) return;
#if defined(BASALT_HIP)
    (void) cols_scratch;
    const int n_tiles = (int) px::tiles(h.n_vocab);
    launch_pdl(head_base_batch_hip_kernel, dim3((unsigned) ((n_tiles + 3) / 4)), dim3(128), 0, (cudaStream_t) stream,
               (const uint4*) h.head_sc, (const uint32_t*) px::scales(const_cast<void*>(h.head_sc), h.n_vocab, kWidth),
               (const Q81*) hq, count * n_max, n_tiles, dspark_screen_rows(h.n_vocab), approx);
#else
    const cudaStream_t s = (cudaStream_t) stream;
    const int cols = count * n_max, cols_pad = (cols + kMmaCols - 1) / kMmaCols * kMmaCols;
    int* xq = (int*) cols_scratch;
    float* xm = (float*) (xq + (size_t) cols_pad * kHeadNb * 8);
    launch_pdl(screen_cols_kernel<kHeadNb>, dim3((unsigned) ((kHeadNb * cols_pad + 255) / 256)), dim3(256), 0, s, (const Q81*) hq, cols,
               cols_pad, xq, xm);
    const int64_t n_tiles = px::tiles(h.n_vocab);
    launch_pdl(head_base_mma_kernel, dim3((unsigned) ((n_tiles + kMmaTiles - 1) / kMmaTiles)), dim3(kMmaThreads), 0, s,
               (const uint4*) h.head_sc, (const uint32_t*) px::scales(const_cast<void*>(h.head_sc), h.n_vocab, kWidth),
               (const int*) xq, (const float4*) xm, cols, cols_pad, n_tiles, dspark_screen_rows(h.n_vocab), approx);
#endif
    check("head base batch");
}

void dspark_markov_step_batch(const float* ctx_h, const float* ctx_f, const float* bias, const uint16_t* w_sp,
                              const uint16_t* w1_row, float* state, int step_i, int n_max, int count, float* latent,
                              void* stream) {
    if (count <= 0) return;
    launch_pdl(markov_step_batch_kernel, dim3(kStepBlocks, (unsigned) count), dim3(kStepWarps * 32), 0, (cudaStream_t) stream,
               ctx_h, ctx_f, bias, w_sp, w1_row, state, step_i, n_max, latent);
    check("Markov step batch");
}

size_t dspark_head_step_cols_bytes(int count) {
#if defined(BASALT_HIP)
    (void) count;
    return 16;
#else
    return (size_t) (count + 7) / 8 * 8 * kFoldNb * (8 * sizeof(int) + 2 * sizeof(float));
#endif
}

void dspark_head_pick_batch(const DsHead& h, const void* hq, const void* latq_step, const float* approx, int step_i,
                            int n_max, int count, void* cols_scratch, void* scratch, size_t scratch_stride, int32_t* prev,
                            int32_t* ids, float* conf, const uint16_t* w1, uint16_t* w1_row, void* stream) {
    if (count <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const int tiles = (int) px::tiles(h.n_vocab);
    const int64_t n_pad = dspark_screen_rows(h.n_vocab);
#if defined(BASALT_HIP)
    (void) cols_scratch;
    launch_pdl(head_step_batch_kernel, dim3((unsigned) ((tiles + kTilesPerBlock - 1) / kTilesPerBlock), (unsigned) count),
               dim3(32 * kTilesPerBlock), 0, s, (const uint4*) h.fold_sc,
               (const uint32_t*) px::scales(const_cast<void*>(h.fold_sc), h.n_vocab, kDsRank), (const Q81*) latq_step,
               approx, h.fold_bp, h.cap, h.n_vocab, tiles, step_i, n_max, n_pad, (uint8_t*) scratch, scratch_stride);
#else
    if (count > kStepSlotsMax) throw std::runtime_error("inkling2 dspark head pick batch: more slots than a call takes");
    static bool smem_set[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (!smem_set[dev] && cudaFuncSetAttribute(head_step_mma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               (int) sizeof(StepSmem)) != cudaSuccess)
        throw std::runtime_error("inkling2 dspark head pick batch: shared memory");
    smem_set[dev] = true;
    const int cols8 = (count + 7) / 8 * 8;
    int* xq = (int*) cols_scratch;
    float* xm = (float*) (xq + (size_t) cols8 * kFoldNb * 8);
    launch_pdl(screen_cols_kernel<kFoldNb>, dim3((unsigned) ((kFoldNb * cols8 + 255) / 256)), dim3(256), 0, s, (const Q81*) latq_step,
               count, cols8, xq, xm);
    launch_pdl(head_step_mma_kernel, dim3((unsigned) ((tiles + kStepTiles - 1) / kStepTiles)), dim3(kStepThreads), sizeof(StepSmem), s,
               (const uint4*) h.fold_sc, (const uint32_t*) px::scales(const_cast<void*>(h.fold_sc), h.n_vocab, kDsRank),
               (const int*) xq, (const float4*) xm, approx, h.fold_bp, h.cap, h.n_vocab, tiles, step_i, n_max, n_pad, count, (uint8_t*) scratch,
               scratch_stride);
#endif
    launch_pdl(head_final_batch_kernel, dim3((unsigned) count), dim3(512), 0, s, h, (const Q81*) hq, (const Q81*) latq_step,
               tiles, step_i, n_max, (const uint8_t*) scratch, scratch_stride, prev, ids, conf, w1, w1_row);
    check("head pick batch");
}

}  // namespace basalt::models::inkling2
