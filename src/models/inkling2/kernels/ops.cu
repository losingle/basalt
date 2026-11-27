// src/models/inkling2/kernels/ops.cu - Inkling 2's block-residual mixes, loop-controller glue, attention preparation
// (short convolutions, clips, cache writes), output gate, post-sublayer convolutions, expert plan and sum, and softcap.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

namespace basalt::models::inkling2 {
namespace {

namespace bk = basalt::kernels;

constexpr int kThreads = 256;
constexpr int kPerThread = kWidth / kThreads;   // 9
static_assert(kWidth % kThreads == 0, "the width splits evenly over a block");

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("inkling2 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ void lds_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait 0xffff" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// Sums of N values per thread over a block of BlockThreads, in a fixed order; every thread gets the N results.
template <int N, int BlockThreads = kThreads>
__device__ __forceinline__ void block_sums(float (&v)[N], float* red) {
    constexpr int kWarps = BlockThreads / 32;
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = warp_sum(v[i]);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0)
#pragma unroll
        for (int i = 0; i < N; ++i) red[i * kWarps + w] = v[i];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; ++i) {
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < kWarps; ++j) s += red[i * kWarps + j];
        v[i] = s;
    }
    __syncthreads();
}

template <int N, int BlockThreads = kThreads>
__device__ __forceinline__ void block_sums_lds(float (&v)[N], float* red) {
    constexpr int kWarps = BlockThreads / 32;
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = warp_sum(v[i]);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0)
#pragma unroll
        for (int i = 0; i < N; ++i) red[i * kWarps + w] = v[i];
    lds_barrier();
#pragma unroll
    for (int i = 0; i < N; ++i) {
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < kWarps; ++j) s += red[i * kWarps + j];
        v[i] = s;
    }
    lds_barrier();
}

__device__ __forceinline__ float sigmoidf_(float v) { return 1.f / (1.f + expf(-v)); }
__device__ __forceinline__ float fast_sigmoidf(float v) {
#if defined(__HIP_PLATFORM_AMD__)
    return __builtin_amdgcn_rcpf(1.0f + __expf(-v));
#else
    return 1.f / (1.f + expf(-v));
#endif
}

// ---- block residuals ---------------------------------------------------------------------------------------------------

template <int NQ>
__global__ void __launch_bounds__(kThreads) attnres_mix_kernel(MixStates st, const float* __restrict__ queries, float eps,
                                                               float* __restrict__ out, int64_t out_stride) {
#if defined(__HIP_PLATFORM_AMD__)
    __shared__ float red[kMaxMix * (NQ + 1) * (kThreads / 32)];
    __shared__ float wq_sh[NQ][kMaxMix];
    __shared__ float inv_sh[kMaxMix];
    const int r = blockIdx.x, n = st.n;
    float part[kMaxMix * (NQ + 1)];
#pragma unroll
    for (int i = 0; i < kMaxMix * (NQ + 1); ++i) part[i] = 0.f;
#pragma unroll
    for (int i = 0; i < kMaxMix; ++i) {
        if (i >= n) break;
        const float* s = st.s[i] + (size_t) r * kWidth;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const int c = threadIdx.x + j * kThreads;
            const float x = s[c];
            part[i * (NQ + 1)] = fmaf(x, x, part[i * (NQ + 1)]);
#pragma unroll
            for (int q = 0; q < NQ; ++q)
                part[i * (NQ + 1) + 1 + q] = fmaf(queries[q * kWidth + c], x, part[i * (NQ + 1) + 1 + q]);
        }
    }
    block_sums<kMaxMix * (NQ + 1)>(part, red);
    if (threadIdx.x < kMaxMix) {
        const int i = threadIdx.x;
        inv_sh[i] = i < n ? rsqrtf(part[i * (NQ + 1)] / (float) kWidth + eps) : 0.f;
    }
    __syncthreads();
    if (threadIdx.x < NQ) {
        const int q = threadIdx.x;
        const float scale = rsqrtf((float) kWidth);
        float sc[kMaxMix], m = -INFINITY;
#pragma unroll
        for (int i = 0; i < kMaxMix; ++i) {
            sc[i] = i < n ? part[i * (NQ + 1) + 1 + q] * inv_sh[i] * scale : -INFINITY;
            m = fmaxf(m, sc[i]);
        }
        float den = 0.f;
#pragma unroll
        for (int i = 0; i < kMaxMix; ++i) {
            sc[i] = i < n ? expf(sc[i] - m) : 0.f;
            den += sc[i];
        }
#pragma unroll
        for (int i = 0; i < kMaxMix; ++i) wq_sh[q][i] = i < n ? sc[i] / den : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float acc[kPerThread];
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) acc[j] = 0.f;
#pragma unroll
        for (int i = 0; i < kMaxMix; ++i) {
            if (i >= n) break;
            const float* s = st.s[i] + (size_t) r * kWidth;
            const float w = wq_sh[q][i];
            const float iv = inv_sh[i];
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) {
                const int c = threadIdx.x + j * kThreads;
                acc[j] = fmaf(w, s[c] * iv, acc[j]);
            }
        }
        float* o = out + (size_t) q * out_stride + (size_t) r * kWidth;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) o[threadIdx.x + j * kThreads] = acc[j];
    }
#else
    __shared__ float red[kMaxMix * (NQ + 1) * (kThreads / 32)];
    const int r = blockIdx.x, n = st.n;
    float v[kMaxMix][kPerThread];
    float part[kMaxMix * (NQ + 1)];
#pragma unroll
    for (int i = 0; i < kMaxMix * (NQ + 1); ++i) part[i] = 0.f;
#pragma unroll
    for (int i = 0; i < kMaxMix; ++i) {
        if (i >= n) break;
        const float* s = st.s[i] + (size_t) r * kWidth;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const int c = threadIdx.x + j * kThreads;
            const float x = s[c];
            v[i][j] = x;
            part[i * (NQ + 1)] = fmaf(x, x, part[i * (NQ + 1)]);
#pragma unroll
            for (int q = 0; q < NQ; ++q) part[i * (NQ + 1) + 1 + q] = fmaf(queries[q * kWidth + c], x, part[i * (NQ + 1) + 1 + q]);
        }
    }
    block_sums<kMaxMix * (NQ + 1)>(part, red);
    float inv[kMaxMix];
#pragma unroll
    for (int i = 0; i < kMaxMix; ++i) inv[i] = i < n ? rsqrtf(part[i * (NQ + 1)] / (float) kWidth + eps) : 0.f;
    const float scale = rsqrtf((float) kWidth);
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float sc[kMaxMix], m = -INFINITY;
#pragma unroll
        for (int i = 0; i < kMaxMix; ++i) {
            sc[i] = i < n ? part[i * (NQ + 1) + 1 + q] * inv[i] * scale : -INFINITY;
            m = fmaxf(m, sc[i]);
        }
        float den = 0.f;
#pragma unroll
        for (int i = 0; i < kMaxMix; ++i) {
            sc[i] = i < n ? expf(sc[i] - m) : 0.f;
            den += sc[i];
        }
        float* o = out + (size_t) q * out_stride + (size_t) r * kWidth;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            float acc = 0.f;
#pragma unroll
            for (int i = 0; i < kMaxMix; ++i)
                if (i < n) acc = fmaf(sc[i] / den, v[i][j] * inv[i], acc);
            o[threadIdx.x + j * kThreads] = acc;
        }
    }
#endif
}

// ---- loop controllers --------------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(kThreads) ctrl_pair_norm_kernel(const float* __restrict__ dest, const float* __restrict__ msg,
                                                                  float* __restrict__ pair) {
    __shared__ float red[2 * (kThreads / 32)];
    const int r = blockIdx.x;
    float a[kPerThread], b[kPerThread], ss[2] = {0.f, 0.f};
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const int c = threadIdx.x + j * kThreads;
        a[j] = dest[(size_t) r * kWidth + c];
        b[j] = msg[(size_t) r * kWidth + c];
        ss[0] = fmaf(a[j], a[j], ss[0]);
        ss[1] = fmaf(b[j], b[j], ss[1]);
    }
    block_sums<2>(ss, red);
    const float ia = rsqrtf(ss[0] / (float) kWidth + 1e-6f), ib = rsqrtf(ss[1] / (float) kWidth + 1e-6f);
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const int c = threadIdx.x + j * kThreads;
        pair[(size_t) r * 2 * kWidth + c] = a[j] * ia;
        pair[(size_t) r * 2 * kWidth + kWidth + c] = b[j] * ib;
    }
}

__global__ void ctrl_blend_kernel(const float* __restrict__ dest, const float* __restrict__ msg, const float* __restrict__ gf,
                                  int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int r = i / kWidth, c = i - r * kWidth;
    const float g = tanhf(gf[(size_t) r * 2 * kWidth + c]), f = tanhf(gf[(size_t) r * 2 * kWidth + kWidth + c]);
    out[i] = (1.f - f) * dest[i] + g * msg[i];
}

// ---- attention preparation ---------------------------------------------------------------------------------------------

__device__ __forceinline__ float tau_of(int p, float floor_, float alpha) {
    return 1.f + alpha * logf(fmaxf((float) (p + 1) / floor_, 1.f));
}

// The convolution input of channel c at position pos[r] - j: a row of the window, the ring, or zero before position 0.
__device__ __forceinline__ float conv_in(const float* __restrict__ y, int ld, int off, const float* __restrict__ ring,
                                         int ring_w, const int32_t* __restrict__ pos, int r, int j, int c) {
    if (r - j >= 0) return y[(size_t) (r - j) * ld + off + c];
    const int p = pos[r] - j;
    if (p < 0) return 0.f;
    return ring[(size_t) (p % kConvRing) * ring_w + c];
}

__device__ __forceinline__ void store_kv(void* cache, bool fp8, size_t idx, float v) {
    if (fp8) {
        __nv_fp8_e4m3 q(v);
        static_cast<uint8_t*>(cache)[idx] = *reinterpret_cast<uint8_t*>(&q);
    } else {
        static_cast<__half*>(cache)[idx] = __float2half_rn(v);
    }
}

#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ void store_kv4(void* cache, bool fp8, size_t idx4, const float (&v)[4]) {
    if (fp8) {
        __nv_fp8_e4m3 q0(v[0]), q1(v[1]), q2(v[2]), q3(v[3]);
        const uint32_t u = (uint32_t) (*reinterpret_cast<const uint8_t*>(&q0)) |
                           ((uint32_t) (*reinterpret_cast<const uint8_t*>(&q1)) << 8) |
                           ((uint32_t) (*reinterpret_cast<const uint8_t*>(&q2)) << 16) |
                           ((uint32_t) (*reinterpret_cast<const uint8_t*>(&q3)) << 24);
        *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(cache) + idx4) = u;
    } else {
        const __half2 h0 = __floats2half2_rn(v[0], v[1]);
        const __half2 h1 = __floats2half2_rn(v[2], v[3]);
        *reinterpret_cast<uint2*>(static_cast<__half*>(cache) + idx4) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
}
#endif

// A block per row: warp w holds kv head w's 128 key and value channels (4 a lane), then three query heads and their
// relative states.
__global__ void __launch_bounds__(kThreads) attn_prepare_kernel(AttnPrep a) {
    const int r = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kvh = a.kv_heads, nh = kvh * 3;
    const int off_taps = kvh * kHeadDim;
    const int off_r = nh * kHeadDim;
    const int off_sink = off_r + nh * kRel + nh * kHeadDim;
    const float* yq = a.yq + (size_t) r * a.ldq;
    const int p = a.pos[r];
    const float inv_k = a.full ? (1.f / 3.f) : rsqrtf((float) kConv + 1.f);
    const float tau = a.full ? tau_of(p, a.log_floor, a.log_alpha) : 1.f;
#if defined(__HIP_PLATFORM_AMD__)
    static_assert(kConv == 4, "attn_prepare_kernel HIP path expects kConv == 4");
    const bool split = (a.k_cache_hi != nullptr);
    const int half_kvh = split ? (kvh >> 1) : kvh;
    const bool hi = split && (w >= half_kvh);
    const int loc_w = hi ? (w - half_kvh) : w;
    const int ring_w = half_kvh * kHeadDim;
    const int loc_c4 = loc_w * kHeadDim + lane * 4;
    const int c4_full = w * kHeadDim + lane * 4;
    // keys and values
#pragma unroll
    for (int which = 0; which < 2; ++which) {
        const float* yall = which ? a.yv : a.yk;
        const int64_t ld = which ? a.ldv : a.ldk;
        const float* y = yall + (size_t) r * ld;
        const float* taps = which ? a.v_conv : a.k_conv;
        const float* ring = which ? (hi ? a.v_ring_hi : a.v_ring) : (hi ? a.k_ring_hi : a.k_ring);
        float4 x_taps[kConv];
#pragma unroll
        for (int j = 0; j < kConv; ++j) {
            if (r - j >= 0) {
                x_taps[j] = *reinterpret_cast<const float4*>(yall + (size_t) (r - j) * ld + c4_full);
            } else {
                const int pj = p - j;
                x_taps[j] = pj < 0 ? make_float4(0.f, 0.f, 0.f, 0.f)
                                   : *reinterpret_cast<const float4*>(ring + (size_t) (pj % kConvRing) * ring_w + loc_c4);
            }
        }
        const float xv[kConv][4] = {
            {x_taps[0].x, x_taps[0].y, x_taps[0].z, x_taps[0].w},
            {x_taps[1].x, x_taps[1].y, x_taps[1].z, x_taps[1].w},
            {x_taps[2].x, x_taps[2].y, x_taps[2].z, x_taps[2].w},
            {x_taps[3].x, x_taps[3].y, x_taps[3].z, x_taps[3].w},
        };
        float dyn_t[kConv] = {};
        if (a.full) {
#pragma unroll
            for (int j = 0; j < kConv; ++j) dyn_t[j] = y[off_taps + w * kConv + j];
        }
        float val[4], ss = 0.f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int c = c4_full + u;
            float acc = 0.f;
#pragma unroll
            for (int j = 0; j < kConv; ++j) {
                float t = taps[c * kConv + (kConv - 1 - j)];
                if (a.full) t += dyn_t[j];
                acc = fmaf(t, xv[j][u], acc);
            }
            val[u] = (acc + xv[0][u]) * inv_k;
            ss = fmaf(val[u], val[u], ss);
        }
        ss = warp_sum(ss);
        const float f = which == 0 ? fminf(a.qk_clip / (sqrtf(ss) + 1e-6f), 1.f) : rsqrtf(ss / (float) kHeadDim + a.eps);
#pragma unroll
        for (int u = 0; u < 4; ++u) val[u] *= f;
        const int64_t cell = p % a.cap;
        void* cache = which ? (hi ? a.v_cache_hi : a.v_cache) : (hi ? a.k_cache_hi : a.k_cache);
        store_kv4(cache, a.fp8, ((size_t) cell * half_kvh + loc_w) * kHeadDim + lane * 4, val);
    }
    // queries: warp w takes heads 3w .. 3w + 2
    for (int h = w * 3; h < w * 3 + 3; ++h) {
        const float4 yq4 = *reinterpret_cast<const float4*>(yq + kOffQ + h * kHeadDim + lane * 4);
        const float4 qs4 = *reinterpret_cast<const float4*>(a.q_scale + h * kHeadDim + lane * 4);
        const float4 q4 = make_float4(yq4.x * qs4.x, yq4.y * qs4.y, yq4.z * qs4.z, yq4.w * qs4.w);
        float ss = fmaf(q4.x, q4.x, fmaf(q4.y, q4.y, fmaf(q4.z, q4.z, q4.w * q4.w)));
        ss = warp_sum(ss);
        const float f = fminf(a.qk_clip / (sqrtf(ss) + 1e-6f), 1.f) * tau;
        *reinterpret_cast<float4*>(a.q + ((size_t) r * nh + h) * kHeadDim + lane * 4) =
            make_float4(q4.x * f, q4.y * f, q4.z * f, q4.w * f);
        // the relative state: 16 values, lanes 0..15
        const float rv = lane < kRel ? yq[off_r + h * kRel + lane] * a.r_scale[h * kRel + lane] : 0.f;
        const float rs = warp_sum(rv * rv);
        const float fr = fminf(a.rel_clip / (sqrtf(rs) + 1e-6f), 1.f) * tau;
        if (lane < kRel) a.r[((size_t) r * nh + h) * kRel + lane] = rv * fr;
        if (lane == 0) a.sink[(size_t) r * nh + h] = yq[off_sink + h];
    }
#else
    // keys and values
#pragma unroll
    for (int which = 0; which < 2; ++which) {
        const float* yall = which ? a.yv : a.yk;
        const int64_t ld = which ? a.ldv : a.ldk;
        const float* y = yall + (size_t) r * ld;
        const float* taps = which ? a.v_conv : a.k_conv;
        const float* ring = which ? a.v_ring : a.k_ring;
        float val[4], ss = 0.f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int c = w * kHeadDim + lane * 4 + u;
            float acc = 0.f, x0 = 0.f;
#pragma unroll
            for (int j = 0; j < kConv; ++j) {
                const float x = conv_in(yall, (int) ld, 0, ring, kvh * kHeadDim, a.pos, r, j, c);
                if (j == 0) x0 = x;
                float t = taps[c * kConv + (kConv - 1 - j)];
                if (a.full) t += y[off_taps + w * kConv + j];
                acc = fmaf(t, x, acc);
            }
            val[u] = (acc + x0) * inv_k;
            ss = fmaf(val[u], val[u], ss);
        }
        ss = warp_sum(ss);
        const float f = which == 0 ? fminf(a.qk_clip / (sqrtf(ss) + 1e-6f), 1.f) : rsqrtf(ss / (float) kHeadDim + a.eps);
        const int64_t cell = p % a.cap;
        void* cache = which ? a.v_cache : a.k_cache;
#pragma unroll
        for (int u = 0; u < 4; ++u)
            store_kv(cache, a.fp8, ((size_t) cell * kvh + w) * kHeadDim + lane * 4 + u, val[u] * f);
    }
    // queries: warp w takes heads 3w .. 3w + 2
    for (int h = w * 3; h < w * 3 + 3; ++h) {
        float q[4], ss = 0.f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = lane * 4 + u;
            q[u] = yq[kOffQ + h * kHeadDim + i] * a.q_scale[h * kHeadDim + i];
            ss = fmaf(q[u], q[u], ss);
        }
        ss = warp_sum(ss);
        const float f = fminf(a.qk_clip / (sqrtf(ss) + 1e-6f), 1.f) * tau;
#pragma unroll
        for (int u = 0; u < 4; ++u) a.q[((size_t) r * nh + h) * kHeadDim + lane * 4 + u] = q[u] * f;
        // the relative state: 16 values, lanes 0..15
        const float rv = lane < kRel ? yq[off_r + h * kRel + lane] * a.r_scale[h * kRel + lane] : 0.f;
        const float rs = warp_sum(rv * rv);
        const float fr = fminf(a.rel_clip / (sqrtf(rs) + 1e-6f), 1.f) * tau;
        if (lane < kRel) a.r[((size_t) r * nh + h) * kRel + lane] = rv * fr;
        if (lane == 0) a.sink[(size_t) r * nh + h] = yq[off_sink + h];
    }
#endif
}

// The rings take the inputs of the window's last positions (after every row read the positions before the window).
__global__ void ring_store_kernel(const float* __restrict__ x, int ld, int off, int width, const int32_t* __restrict__ pos,
                                  int rows, float* __restrict__ ring) {
    const int first = rows > kConvRing ? rows - kConvRing : 0;
    const int r = first + blockIdx.y;
    if (r >= rows) return;
    float* dst = ring + (size_t) (pos[r] % kConvRing) * width;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < width; c += gridDim.x * blockDim.x)
        dst[c] = x[(size_t) r * ld + off + c];
}

void ring_store(const float* x, int ld, int off, int width, const int32_t* pos, int rows, float* ring, cudaStream_t s) {
    const int n = rows < kConvRing ? rows : kConvRing;
    ring_store_kernel<<<dim3((unsigned) ((width + 255) / 256), (unsigned) n), 256, 0, s>>>(x, ld, off, width, pos, rows, ring);
}

__global__ void attn_gate_kernel(const float* __restrict__ attn, const float* __restrict__ yq, int n, int out_dim, int proj_q,
                                 int off_gate, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int r = i / out_dim, c = i - r * out_dim;
    out[i] = attn[i] * sigmoidf_(yq[(size_t) r * proj_q + off_gate + c]);
}

__global__ void post_conv_kernel(const float* __restrict__ x, const int32_t* __restrict__ pos, const float* __restrict__ taps,
                                 const float* __restrict__ ring, const float* __restrict__ add, int rows, float* __restrict__ out) {
    const int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kWidth) return;
    float acc = 0.f, x0 = 0.f;
#pragma unroll
    for (int j = 0; j < kConv; ++j) {
        const float v = conv_in(x, kWidth, 0, ring, kWidth, pos, r, j, c);
        if (j == 0) x0 = v;
        acc = fmaf(taps[c * kConv + (kConv - 1 - j)], v, acc);
    }
    const float conv = (acc + x0) * rsqrtf((float) kConv + 1.f);
    const size_t i = (size_t) r * kWidth + c;
    out[i] = add ? conv + add[i] : conv;
}

#if defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(192) post_conv_tiled_f4_kernel(
        const float* __restrict__ x, const int32_t* __restrict__ pos, const float* __restrict__ taps,
        const float* __restrict__ ring, const float* __restrict__ add, int rows, float* __restrict__ out) {
    static_assert(kConv == 4, "post_conv_tiled_f4_kernel expects kConv == 4");
    constexpr int kTile = 32;
    constexpr int kWidth4 = kWidth / 4;   // 576 float4 columns (3 * 192 = 576 exact)
    const int c4 = (int) blockIdx.x * 192 + (int) threadIdx.x;
    const int c = c4 * 4;
    const int r0 = (int) blockIdx.y * kTile;
    if (r0 >= rows) return;
    const int r_end = min(rows, r0 + kTile);

    float t0[4], t1[4], t2[4], t3[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const float* tp = taps + (size_t) (c + u) * kConv;
        t3[u] = tp[0];
        t2[u] = tp[1];
        t1[u] = tp[2];
        t0[u] = tp[3];
    }

    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* ring4 = reinterpret_cast<const float4*>(ring);
    const float4* add4 = add ? reinterpret_cast<const float4*>(add) : nullptr;
    float4* out4 = reinterpret_cast<float4*>(out);

    const int p0 = pos[r0];
    auto halo = [&](int j) -> float4 {
        if (r0 - j >= 0) return x4[(size_t) (r0 - j) * kWidth4 + c4];
        const int pj = p0 - j;
        return pj < 0 ? make_float4(0.f, 0.f, 0.f, 0.f) : ring4[(size_t) (pj % kConvRing) * kWidth4 + c4];
    };
    float4 v1 = halo(1), v2 = halo(2), v3 = halo(3);
    const float inv_norm = rsqrtf((float) kConv + 1.f);

    for (int r = r0; r < r_end; ++r) {
        const size_t idx4 = (size_t) r * kWidth4 + c4;
        const float4 v0 = x4[idx4];
        float4 conv;
        conv.x = __fmul_rn(fmaf(t3[0], v3.x, fmaf(t2[0], v2.x, fmaf(t1[0], v1.x, fmaf(t0[0], v0.x, 0.f)))) + v0.x, inv_norm);
        conv.y = __fmul_rn(fmaf(t3[1], v3.y, fmaf(t2[1], v2.y, fmaf(t1[1], v1.y, fmaf(t0[1], v0.y, 0.f)))) + v0.y, inv_norm);
        conv.z = __fmul_rn(fmaf(t3[2], v3.z, fmaf(t2[2], v2.z, fmaf(t1[2], v1.z, fmaf(t0[2], v0.z, 0.f)))) + v0.z, inv_norm);
        conv.w = __fmul_rn(fmaf(t3[3], v3.w, fmaf(t2[3], v2.w, fmaf(t1[3], v1.w, fmaf(t0[3], v0.w, 0.f)))) + v0.w, inv_norm);
        if (add4) {
            const float4 a4 = add4[idx4];
            conv.x += a4.x;
            conv.y += a4.y;
            conv.z += a4.z;
            conv.w += a4.w;
        }
        out4[idx4] = conv;
        v3 = v2;
        v2 = v1;
        v1 = v0;
    }
}
#endif

// ---- experts -----------------------------------------------------------------------------------------------------------

// One block of kPlanThreads, a thread an expert: the (row, slot) pairs counted by expert (the experts on the card); every
// warp scans its experts' counts at once and adds the warps' before it, giving each used expert its group and first entry;
// each pair then takes its place in its group after the pairs before it that chose the same expert (plan_entries). The
// blob table (constant) is staged in shared memory before pdl_wait, the pairs' choices after it.
constexpr int kPlanThreads = 256;

// The entries of the pairs sid[0..n) whose expert has a blob: pair i takes first[x] plus the pairs before it on the same
// expert x (dst = i, tok = i / k). NT pairs at a time: a warp finds its pairs on one expert with __match_any_sync and adds the
// counts of the warps before it (wcnt [NT / 32][n_expert], zero on entry and on return); first[] advances past each chunk.
template<int NT>
__device__ __forceinline__ void plan_entries(const int32_t* sid, int n, int k, int n_expert, const unsigned long long* blob,
                                             int32_t* first, int32_t* wcnt, int32_t* __restrict__ dst, int32_t* __restrict__ tok) {
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    for (int base = 0; base < n; base += NT) {
        const int i = base + tid;
        int x = i < n ? sid[i] : -1;
        if (x >= 0 && !blob[x]) x = -1;
        const unsigned m = __match_any_sync(0xffffffffu, x);
        const int lower = __popc(m & ((1u << lane) - 1u));
        if (x >= 0 && lower == 0) wcnt[w * n_expert + x] = __popc(m);
        __syncthreads();
        if (x >= 0) {
            int p = first[x] + lower;
            for (int v = 0; v < w; ++v) p += wcnt[v * n_expert + x];
            dst[p] = i;
            tok[p] = i / k;
        }
        __syncthreads();
        for (int e = tid; e < n_expert; e += NT) {
            int t = 0;
            for (int v = 0; v < NT / 32; ++v) {
                t += wcnt[v * n_expert + e];
                wcnt[v * n_expert + e] = 0;
            }
            first[e] += t;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(kPlanThreads) moe_plan_kernel(const int32_t* __restrict__ ids, int n, int n_expert,
                                                                 const unsigned long long* __restrict__ blobs, unsigned long long* __restrict__ ptr,
                                                                 int32_t* __restrict__ start, int32_t* __restrict__ n_groups,
                                                                 int32_t* __restrict__ dst, int32_t* __restrict__ tok, int k,
                                                                 uint32_t* __restrict__ tally, unsigned long long* __restrict__ rec_blobs,
                                                                 int32_t* __restrict__ rec_n) {
    extern __shared__ unsigned long long smb[];
    unsigned long long* blob = smb;                                // [n_expert]
    unsigned long long* gblob = smb + n_expert;                    // [n_expert]: group g's blob
    int32_t* count = reinterpret_cast<int32_t*>(smb + 2 * n_expert);   // [n_expert]
    int32_t* first = count + n_expert;                             // [n_expert]: the expert's first entry
    int32_t* wcnt = first + n_expert;                              // [kPlanThreads / 32][n_expert]: plan_entries' counts
    int32_t* sid = wcnt + kPlanThreads / 32 * n_expert;            // [n]: the pairs' experts
    __shared__ int wsum[kPlanThreads / 32][2];                     // each warp's entries and groups
    __shared__ int groups;
    const int e = threadIdx.x, w = e >> 5, lane = e & 31;
    if (e < n_expert) {
        blob[e] = blobs[e];
        count[e] = 0;
    }
    for (int j = e; j < kPlanThreads / 32 * n_expert; j += kPlanThreads) wcnt[j] = 0;
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int x = ids[i];
        sid[i] = x;
        if (x >= 0 && blob[x]) atomicAdd(&count[x], 1);
    }
    __syncthreads();
    const int c = e < n_expert ? count[e] : 0;
    int s = c, used = c > 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, s, o), u = __shfl_up_sync(0xffffffffu, used, o);
        if (lane >= o) {
            s += t;
            used += u;
        }
    }
    if (lane == 31) {
        wsum[w][0] = s;
        wsum[w][1] = used;
    }
    __syncthreads();
    int at = 0, g = 0;
    for (int j = 0; j < w; ++j) {
        at += wsum[j][0];
        g += wsum[j][1];
    }
    if (e < n_expert) first[e] = at + s - c;
    if (c > 0) {
        gblob[g + used - 1] = blob[e];
        ptr[g + used - 1] = blob[e];
        start[g + used - 1] = at + s - c;
    }
    if (e == kPlanThreads - 1) {   // the totals
        start[g + used] = at + s;
        start[g + used + 1] = at + s;
        *n_groups = g + used;
        groups = g + used;
    }
    __syncthreads();
    if (rec_blobs && e < kAheadExperts) {   // the window's first groups, for the next window's read-ahead
        const int ng = groups;
        rec_blobs[e] = e < ng ? gblob[e] : 0ull;
        if (e == 0) *rec_n = ng < kAheadExperts ? ng : kAheadExperts;
    }
    if (tally && c)   // a reduction (its result unused), so no thread waits on the load a plain add would make
        atomicAdd(&tally[e], (uint32_t) c);
    plan_entries<kPlanThreads>(sid, n, k, n_expert, blob, first, wcnt, dst, tok);
}

#if !defined(BASALT_HIP)
// One block classifies rows before touching the sequence or mapped memory. A RAM visit reserves a ticket even if
// aborted, so its merge cannot match an earlier visit's completion.
constexpr int kRingThreads = 256;
constexpr int kRingWords = (kBatchRows + 63) / 64;
static_assert(kRingWords <= 32, "a visit's rows' mask words fit a warp");
__global__ void __launch_bounds__(kRingThreads) moe_cpu_ring_kernel(const int32_t* __restrict__ ids, int rows, int k,
                                                                    const unsigned long long* __restrict__ blobs, int layer,
                                                                    int32_t* ids_m, CpuBell* bell, uint32_t* seq) {
    __shared__ unsigned long long ram_rows[kRingWords];
    __shared__ uint32_t stopped;
    const int n = rows * k;
    if (threadIdx.x < kRingWords) ram_rows[threadIdx.x] = 0ull;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += kRingThreads) {
        if (!blobs[ids[i]]) {
            const int r = i / k;
            atomicOr(&ram_rows[r >> 6], 1ull << (r & 63));
        }
    }
    __syncthreads();
    unsigned long long any = 0ull;
#pragma unroll
    for (int j = 0; j < kRingWords; ++j) any |= ram_rows[j];
    if (!any) return;
    uint32_t ticket = 0;
    if (threadIdx.x == 0) {
        ticket = *seq + 1;
        if (!ticket) ticket = 1;
        *seq = ticket;
        stopped = bk::doorbell_load_acquire(&bell->abort);
    }
    __syncthreads();
    if (stopped) return;
    for (int i = threadIdx.x; i < n; i += kRingThreads) ids_m[i] = ids[i];
    if (threadIdx.x == 0) {
        bk::doorbell_store_relaxed(&bell->ticket, ticket);
        bk::doorbell_store_relaxed(&bell->ring_rows, seq[1]);
    }
    __threadfence_system();   // every writer's payload before the barrier, so the release below covers it
    __syncthreads();
    if (threadIdx.x == 0) bk::doorbell_store_release(&bell->ring, 1u | (uint32_t) layer << 8 | (uint32_t) rows << 16);
}

// The rows go to the host beside the router, so its quantization is done when the choices come. The buffer is the host's
// until it acknowledges the publication before, so a visit the host has not finished reading is never overwritten.
__global__ void __launch_bounds__(kRingThreads) moe_cpu_rows_kernel(const float* __restrict__ x, int rows, int layer, float* x_m,
                                                                    CpuBell* bell, uint32_t* seq) {
    // The host's last read of the buffer happens before its release of rows_ack, which happens before the acquire of it
    // here (or the spin's acquire fence), which the barriers order before this block's writes to the buffer.
    __shared__ uint32_t pub, stopped, acked, prev;
    if (threadIdx.x == 0) stopped = bk::doorbell_load_acquire(&bell->abort);   // three warps, in parallel
    if (threadIdx.x == 32) acked = bk::doorbell_load_acquire(&bell->rows_ack);
    if (threadIdx.x == 64) {
        prev = seq[1];
        seq[1] = prev + 1 ? prev + 1 : 1;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        bool go = !stopped;
        if (go && prev && acked != prev) go = bk::doorbell_spin(&bell->rows_ack, prev, &bell->abort, 8);
        pub = go ? (prev + 1 ? prev + 1 : 1) : 0;
        if (go) bk::doorbell_store_relaxed(&bell->rows_shape, 1u | (uint32_t) layer << 8 | (uint32_t) rows << 16);
    }
    __syncthreads();
    if (!pub) return;
    constexpr int kVecs = kWidth / 4;
    for (int i = threadIdx.x; i < rows * kVecs; i += kRingThreads)
        reinterpret_cast<float4*>(x_m)[i] = reinterpret_cast<const float4*>(x)[i];
    __threadfence_system();   // every writer's rows and the shape before the barrier, so the release below covers them
    __syncthreads();
    if (threadIdx.x == 0) bk::doorbell_store_release(&bell->rows, pub);
}

constexpr int kMergeThreads = 256;
__global__ void __launch_bounds__(kMergeThreads) moe_cpu_merge_kernel(const int32_t* __restrict__ ids,
                                                                      const unsigned long long* __restrict__ blobs,
                                                                      const float* cpu, float* __restrict__ output,
                                                                      uint32_t* __restrict__ tally, CpuBell* bell,
                                                                      const uint32_t* seq) {
    const int p = blockIdx.x, e = ids[p];
    if (blobs[e]) return;
    if (bell) {   // the pool's rows land in mapped memory while this waits
        __shared__ uint32_t taken;
        if (threadIdx.x == 0) {
            const uint32_t ticket = *seq;
            taken = bk::doorbell_spin(&bell->done, ticket, &bell->abort, 8);
        }
        __syncthreads();
        if (!taken) return;
    }
    for (int c = threadIdx.x; c < kWidth; c += kMergeThreads) output[(size_t) p * kWidth + c] = __ldcv(cpu + (size_t) p * kWidth + c);
    if (threadIdx.x == 0 && tally) atomicAdd(tally + e, 1u);
}
#endif

#if defined(BASALT_HIP)
__global__ void __launch_bounds__(kPlanThreads) moe_plan_ep2_balanced_kernel(
    const int32_t* __restrict__ ids, int n, int n_expert, const unsigned long long* __restrict__ blobs, int rank,
    unsigned long long* __restrict__ ptr, int32_t* __restrict__ start, int32_t* __restrict__ n_groups,
    int32_t* __restrict__ dst, int32_t* __restrict__ tok, int k, uint32_t* __restrict__ owner_mask,
    uint32_t* __restrict__ tally, unsigned long long* __restrict__ rec_blobs, int32_t* __restrict__ rec_n,
    int bias_pct) {
    extern __shared__ unsigned long long smb[];
    unsigned long long* blob = smb;                                // [n_expert]
    unsigned long long* gblob = smb + n_expert;                    // [n_expert]: group g's blob
    int32_t* count = reinterpret_cast<int32_t*>(smb + 2 * n_expert);   // [n_expert]
    int32_t* first = count + n_expert;                             // [n_expert]: the expert's first entry
    int32_t* sid = first + n_expert;                               // [n]: the pairs' experts
    __shared__ int wsum[kPlanThreads / 32][2];                     // each warp's entries and groups
    __shared__ int groups;
    __shared__ int32_t sh_idx[kPlanThreads];
    __shared__ int32_t sh_cnt[kPlanThreads];
    __shared__ uint32_t sh_mask[16];
    __shared__ uint32_t sh_bucket[8][8];
    __shared__ int sh_over8;
    const int e = threadIdx.x, w = e >> 5, lane = e & 31;
    if (e < n_expert) {
        blob[e] = blobs[e];
        count[e] = 0;
    }
    if (e < 16) sh_mask[e] = 0u;
    if (e == 0) sh_over8 = 0;
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    lds_barrier();
    for (int i = e; i < n; i += blockDim.x) {
        const int x = ids[i];
        sid[i] = x;
        if (x >= 0 && blob[x]) atomicAdd(&count[x], 1);
    }
    lds_barrier();
    if (n_expert <= 256) {
        const int ci = (e < n_expert && blob[e]) ? count[e] : 0;
        if (ci > 8) sh_over8 = 1;
#pragma unroll
        for (int cv = 1; cv <= 8; ++cv) {
            const uint32_t bm = static_cast<uint32_t>(__ballot_sync(0xffffffffu, ci == cv));
            if (lane == 0) sh_bucket[cv - 1][w] = bm;
        }
    }
    lds_barrier();
    if (e == 0) {
        if (n_expert <= 256 && sh_over8 == 0) {
            const int n_words = (n_expert + 31) >> 5;
            int load0 = 0, load1 = 0;
            for (int cv = 8; cv >= 1; --cv) {
                const int32_t cost = 1024 + cv;
                for (int wi = 0; wi < n_words; ++wi) {
                    uint32_t bm = sh_bucket[cv - 1][wi];
                    while (bm) {
                        const int bit = __builtin_ctz(bm);
                        bm &= bm - 1;
                        if (load0 * 100 <= load1 * bias_pct) {
                            load0 += cost;
                        } else {
                            load1 += cost;
                            sh_mask[wi] |= (1u << bit);
                        }
                    }
                }
            }
        } else {
            int m = 0;
            for (int i = 0; i < n_expert; ++i) {
                const int ci = count[i];
                if (ci > 0 && blob[i]) {
                    sh_idx[m] = i;
                    sh_cnt[m] = ci;
                    ++m;
                }
            }
            for (int i = 1; i < m; ++i) {
                const int32_t ke = sh_idx[i];
                const int32_t kc = sh_cnt[i];
                int j = i - 1;
                while (j >= 0 && (sh_cnt[j] < kc || (sh_cnt[j] == kc && sh_idx[j] > ke))) {
                    sh_idx[j + 1] = sh_idx[j];
                    sh_cnt[j + 1] = sh_cnt[j];
                    --j;
                }
                sh_idx[j + 1] = ke;
                sh_cnt[j + 1] = kc;
            }
            int load0 = 0, load1 = 0;
            for (int i = 0; i < m; ++i) {
                const int32_t ke = sh_idx[i];
                const int32_t cost = 1024 + sh_cnt[i];
                if (load0 * 100 <= load1 * bias_pct) {
                    load0 += cost;
                } else {
                    load1 += cost;
                    sh_mask[ke >> 5] |= (1u << (ke & 31));
                }
            }
        }
    }
    lds_barrier();
    if (e < 16) owner_mask[e] = sh_mask[e];
    const bool mine = (e < n_expert) && blob[e] && (((sh_mask[e >> 5] >> (e & 31)) & 1u) == (uint32_t) rank);
    const int c = mine ? count[e] : 0;
    int s = c, used = c > 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, s, o), u = __shfl_up_sync(0xffffffffu, used, o);
        if (lane >= o) {
            s += t;
            used += u;
        }
    }
    if (lane == 31) {
        wsum[w][0] = s;
        wsum[w][1] = used;
    }
    lds_barrier();
    int at = 0, g = 0;
    for (int j = 0; j < w; ++j) {
        at += wsum[j][0];
        g += wsum[j][1];
    }
    if (mine) first[e] = at + s - c;
    if (c > 0) {
        gblob[g + used - 1] = blob[e];
        ptr[g + used - 1] = blob[e];
        start[g + used - 1] = at + s - c;
    }
    if (e == kPlanThreads - 1) {
        start[g + used] = at + s;
        start[g + used + 1] = at + s;
        *n_groups = g + used;
        groups = g + used;
    }
    lds_barrier();
    if (rec_blobs && e < kAheadExperts) {
        const int ng = groups;
        rec_blobs[e] = e < ng ? gblob[e] : 0ull;
        if (e == 0 && rec_n) *rec_n = ng < kAheadExperts ? ng : kAheadExperts;
    }
    if (tally && c) atomicAdd(&tally[e], (uint32_t) c);
    for (int i = e; i < n; i += blockDim.x) {
        const int x = sid[i];
        if (!blob[x] || (((sh_mask[x >> 5] >> (x & 31)) & 1u) != (uint32_t) rank)) continue;
        int before = 0;
        for (int j = 0; j < i; ++j) before += sid[j] == x;
        const int p = first[x] + before;
        dst[p] = i;
        tok[p] = (k == 8) ? (i >> 3) : (i / k);
    }
}

template <int RMAX, int EBIT_WORDS>
__device__ __forceinline__ void router_ep_token_store_scatter(
    int t, int k, float weight_scale, float moe_tail_tau, int tail_rank, bool defer_norm,
    int lane, int my_id, float my_sel, int32_t* __restrict__ ids, float* __restrict__ rw,
    uint32_t (&sh_ebits)[128][EBIT_WORDS]) {
    int32_t* out_ids = ids + (size_t) t * k;
    float* out_w = rw + (size_t) t * k;
    const float w0 = __shfl_sync(0xffffffffu, my_sel, 0);
    if (moe_tail_tau > 0.f && lane >= tail_rank && lane < k && my_sel < moe_tail_tau * w0) {
        my_id = -1;
        my_sel = 0.f;
    }
    if (defer_norm) {
        if (lane < k) {
            out_ids[lane] = my_id;
            out_w[lane] = (my_id >= 0) ? my_sel : 0.f;
            if (my_id >= 0) {
                const int idx = t * k + lane;
                atomicOr(&sh_ebits[my_id][idx >> 5], 1u << (idx & 31));
            }
        }
    } else {
        float sum = 0.f;
        for (int pick = 0; pick < k; ++pick) sum += __shfl_sync(0xffffffffu, my_sel, pick);
        if (lane < k) {
            out_ids[lane] = my_id;
            out_w[lane] = (my_id >= 0) ? (my_sel / (sum + 1e-20f) * weight_scale) : 0.f;
            if (my_id >= 0) {
                const int idx = t * k + lane;
                if constexpr (RMAX == 1) {
                    atomicOr(&sh_ebits[my_id][0], 1u << (idx & 31));
                } else {
                    atomicOr(&sh_ebits[my_id][idx >> 5], 1u << (idx & 31));
                }
            }
        }
    }
}

template <int RMAX, int KWARPS, int EBIT_WORDS>
__device__ __forceinline__ void router_ep_prune_singletons(
    int rows, int k, int n, float weight_scale, int tail_rank, float moe_singleton_tau,
    int warp, int lane, int32_t* __restrict__ ids, float* __restrict__ rw,
    uint32_t (&sh_ebits)[128][EBIT_WORDS]) {
    if constexpr (RMAX > 1) {
        if (moe_singleton_tau <= 0.f || rows < 2) return;
        for (int t = warp; t < rows; t += KWARPS) {
            int32_t* out_ids = ids + (size_t) t * k;
            float* out_w = rw + (size_t) t * k;
            int my_id = (lane < k) ? out_ids[lane] : -1;
            float my_sel = (lane < k && my_id >= 0) ? out_w[lane] : 0.f;
            const float w0 = __shfl_sync(0xffffffffu, my_sel, 0);
            if (lane >= tail_rank && lane < k && my_id >= 0 && my_sel < moe_singleton_tau * w0) {
                int total_cnt = __popc(sh_ebits[my_id][0]);
                if (n > 32) total_cnt += __popc(sh_ebits[my_id][1]);
                if (n > 64) {
                    total_cnt += __popc(sh_ebits[my_id][2]);
                    total_cnt += __popc(sh_ebits[my_id][3]);
                }
                if constexpr (RMAX > 8) {
                    if (n > 128) {
                        total_cnt += __popc(sh_ebits[my_id][4]);
                        total_cnt += __popc(sh_ebits[my_id][5]);
                        total_cnt += __popc(sh_ebits[my_id][6]);
                        total_cnt += __popc(sh_ebits[my_id][7]);
                    }
                }
                if (total_cnt == 1) {
                    const int idx = t * k + lane;
                    atomicAnd(&sh_ebits[my_id][idx >> 5], ~(1u << (idx & 31)));
                    my_id = -1;
                    my_sel = 0.f;
                    out_ids[lane] = -1;
                }
            }
            float sum = 0.f;
            for (int pick = 0; pick < k; ++pick) sum += __shfl_sync(0xffffffffu, my_sel, pick);
            if (lane < k) {
                out_w[lane] = (my_id >= 0) ? (my_sel / (sum + 1e-20f) * weight_scale) : 0.f;
            }
        }
        lds_barrier();
    }
}

template <int RMAX, bool EP2, bool USE_BF16 = false>
__global__ void __launch_bounds__(256) router_moe_plan_ep2_balanced_kernel(
    const float* __restrict__ x, const float* __restrict__ gate, const uint16_t* __restrict__ gate_bf16,
    const float* __restrict__ bias, int rows, int k, float weight_scale, const unsigned long long* __restrict__ blobs,
    int rank, float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ rw,
    unsigned long long* __restrict__ ptr, int32_t* __restrict__ start, int32_t* __restrict__ n_groups,
    int32_t* __restrict__ dst, int32_t* __restrict__ tok, uint32_t* __restrict__ owner_mask,
    uint32_t* __restrict__ tally, unsigned long long* __restrict__ rec_blobs, int32_t* __restrict__ rec_n,
    int32_t* __restrict__ done_cnt, int bias_pct, float moe_tail_tau, int moe_tail_rank, float moe_singleton_tau) {
    constexpr int kRtrBlocks = 64;
    constexpr int kGemvWarps = 8;
    __shared__ float red[RMAX * 2 * kGemvWarps];
    __shared__ bool is_last;
    __shared__ unsigned long long blob[128], gblob[128];
    __shared__ float sh_bias[128];
    __shared__ uint32_t sh_ebits[128][RMAX == 1 ? 1 : (RMAX <= 8 ? 4 : 8)];
    __shared__ int wsum[4][2], groups;
    __shared__ uint32_t sh_mask[4], sh_bucket[RMAX][4];

    const int e0 = (int) blockIdx.x * 2;
    const int e1 = e0 + 1;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if constexpr (USE_BF16) {
        const uint4* ge0 = reinterpret_cast<const uint4*>(gate_bf16 + (size_t) e0 * 2304);
        const uint4* ge1 = reinterpret_cast<const uint4*>(gate_bf16 + (size_t) e1 * 2304);
        const uint4 w0_0 = ge0[tid];
        const uint4 w1_0 = ge1[tid];
        uint4 w0_1{}, w1_1{};
        if (tid < 32) {
            w0_1 = ge0[tid + 256];
            w1_1 = ge1[tid + 256];
        }
        bk::pdl_wait();

        auto fma_u4 = [&](uint4 w, float4 a_lo, float4 a_hi, float& acc) {
            acc = fmaf(__uint_as_float((w.x & 0xffffu) << 16), a_lo.x, acc);
            acc = fmaf(__uint_as_float(w.x & 0xffff0000u), a_lo.y, acc);
            acc = fmaf(__uint_as_float((w.y & 0xffffu) << 16), a_lo.z, acc);
            acc = fmaf(__uint_as_float(w.y & 0xffff0000u), a_lo.w, acc);
            acc = fmaf(__uint_as_float((w.z & 0xffffu) << 16), a_hi.x, acc);
            acc = fmaf(__uint_as_float(w.z & 0xffff0000u), a_hi.y, acc);
            acc = fmaf(__uint_as_float((w.w & 0xffffu) << 16), a_hi.z, acc);
            acc = fmaf(__uint_as_float(w.w & 0xffff0000u), a_hi.w, acc);
        };
        auto run_row = [&](int t) {
            const float4* xv = reinterpret_cast<const float4*>(x + (size_t) t * 2304);
            const float4 a_lo = xv[tid * 2];
            const float4 a_hi = xv[tid * 2 + 1];
            float4 t_lo{}, t_hi{};
            if (tid < 32) {
                t_lo = xv[tid * 2 + 512];
                t_hi = xv[tid * 2 + 513];
            }
            float acc0 = 0.f, acc1 = 0.f;
            fma_u4(w0_0, a_lo, a_hi, acc0);
            fma_u4(w1_0, a_lo, a_hi, acc1);
            if (tid < 32) {
                fma_u4(w0_1, t_lo, t_hi, acc0);
                fma_u4(w1_1, t_lo, t_hi, acc1);
            }
            const float s0 = warp_sum(acc0);
            const float s1 = warp_sum(acc1);
            if (lane == 0) {
                red[(t * 2 + 0) * kGemvWarps + warp] = s0;
                red[(t * 2 + 1) * kGemvWarps + warp] = s1;
            }
        };

        if constexpr (RMAX == 1) {
            run_row(0);
        } else {
            for (int t = 0; t + 1 < rows; t += 2) {
                const float4* xv0 = reinterpret_cast<const float4*>(x + (size_t) t * 2304);
                const float4* xv1 = reinterpret_cast<const float4*>(x + (size_t) (t + 1) * 2304);
                const float4 a0_lo = xv0[tid * 2];
                const float4 a0_hi = xv0[tid * 2 + 1];
                const float4 a1_lo = xv1[tid * 2];
                const float4 a1_hi = xv1[tid * 2 + 1];
                float4 t0_lo{}, t0_hi{}, t1_lo{}, t1_hi{};
                if (tid < 32) {
                    t0_lo = xv0[tid * 2 + 512];
                    t0_hi = xv0[tid * 2 + 513];
                    t1_lo = xv1[tid * 2 + 512];
                    t1_hi = xv1[tid * 2 + 513];
                }
                float acc00 = 0.f, acc01 = 0.f, acc10 = 0.f, acc11 = 0.f;
                fma_u4(w0_0, a0_lo, a0_hi, acc00);
                fma_u4(w1_0, a0_lo, a0_hi, acc01);
                fma_u4(w0_0, a1_lo, a1_hi, acc10);
                fma_u4(w1_0, a1_lo, a1_hi, acc11);
                if (tid < 32) {
                    fma_u4(w0_1, t0_lo, t0_hi, acc00);
                    fma_u4(w1_1, t0_lo, t0_hi, acc01);
                    fma_u4(w0_1, t1_lo, t1_hi, acc10);
                    fma_u4(w1_1, t1_lo, t1_hi, acc11);
                }
                const float s00 = warp_sum(acc00);
                const float s01 = warp_sum(acc01);
                const float s10 = warp_sum(acc10);
                const float s11 = warp_sum(acc11);
                if (lane == 0) {
                    red[(t * 2 + 0) * kGemvWarps + warp] = s00;
                    red[(t * 2 + 1) * kGemvWarps + warp] = s01;
                    red[((t + 1) * 2 + 0) * kGemvWarps + warp] = s10;
                    red[((t + 1) * 2 + 1) * kGemvWarps + warp] = s11;
                }
            }
            if (rows & 1) run_row(rows - 1);
        }
    } else {
        const float4* ge0 = reinterpret_cast<const float4*>(gate + (size_t) e0 * 2304);
        const float4* ge1 = reinterpret_cast<const float4*>(gate + (size_t) e1 * 2304);
        const float4 w0_0 = ge0[tid];
        const float4 w0_1 = ge0[tid + 256];
        const float4 w1_0 = ge1[tid];
        const float4 w1_1 = ge1[tid + 256];
        float4 w0_2{}, w1_2{};
        if (tid < 64) {
            w0_2 = ge0[tid + 512];
            w1_2 = ge1[tid + 512];
        }
        bk::pdl_wait();

        auto fma_f4 = [&](float4 w, float4 a, float& acc) {
            acc = fmaf(w.x, a.x, acc);
            acc = fmaf(w.y, a.y, acc);
            acc = fmaf(w.z, a.z, acc);
            acc = fmaf(w.w, a.w, acc);
        };
        auto run_row = [&](int t) {
            const float4* xv = reinterpret_cast<const float4*>(x + (size_t) t * 2304);
            const float4 a0 = xv[tid];
            const float4 a1 = xv[tid + 256];
            float4 a2{};
            if (tid < 64) a2 = xv[tid + 512];
            float acc0 = 0.f, acc1 = 0.f;
            fma_f4(w0_0, a0, acc0);
            fma_f4(w0_1, a1, acc0);
            fma_f4(w1_0, a0, acc1);
            fma_f4(w1_1, a1, acc1);
            if (tid < 64) {
                fma_f4(w0_2, a2, acc0);
                fma_f4(w1_2, a2, acc1);
            }
            const float s0 = warp_sum(acc0);
            const float s1 = warp_sum(acc1);
            if (lane == 0) {
                red[(t * 2 + 0) * kGemvWarps + warp] = s0;
                red[(t * 2 + 1) * kGemvWarps + warp] = s1;
            }
        };

        if constexpr (RMAX == 1) {
            run_row(0);
        } else {
            for (int t = 0; t + 1 < rows; t += 2) {
                const float4* xv0 = reinterpret_cast<const float4*>(x + (size_t) t * 2304);
                const float4* xv1 = reinterpret_cast<const float4*>(x + (size_t) (t + 1) * 2304);
                const float4 a00 = xv0[tid];
                const float4 a01 = xv0[tid + 256];
                const float4 a10 = xv1[tid];
                const float4 a11 = xv1[tid + 256];
                float4 a02{}, a12{};
                if (tid < 64) {
                    a02 = xv0[tid + 512];
                    a12 = xv1[tid + 512];
                }
                float acc00 = 0.f, acc01 = 0.f, acc10 = 0.f, acc11 = 0.f;
                fma_f4(w0_0, a00, acc00);
                fma_f4(w0_1, a01, acc00);
                fma_f4(w1_0, a00, acc01);
                fma_f4(w1_1, a01, acc01);
                fma_f4(w0_0, a10, acc10);
                fma_f4(w0_1, a11, acc10);
                fma_f4(w1_0, a10, acc11);
                fma_f4(w1_1, a11, acc11);
                if (tid < 64) {
                    fma_f4(w0_2, a02, acc00);
                    fma_f4(w1_2, a02, acc01);
                    fma_f4(w0_2, a12, acc10);
                    fma_f4(w1_2, a12, acc11);
                }
                const float s00 = warp_sum(acc00);
                const float s01 = warp_sum(acc01);
                const float s10 = warp_sum(acc10);
                const float s11 = warp_sum(acc11);
                if (lane == 0) {
                    red[(t * 2 + 0) * kGemvWarps + warp] = s00;
                    red[(t * 2 + 1) * kGemvWarps + warp] = s01;
                    red[((t + 1) * 2 + 0) * kGemvWarps + warp] = s10;
                    red[((t + 1) * 2 + 1) * kGemvWarps + warp] = s11;
                }
            }
            if (rows & 1) run_row(rows - 1);
        }
    }
    lds_barrier();
    if (tid < rows * 2) {
        const int t = tid >> 1;
        const int ei = tid & 1;
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < kGemvWarps; ++i) s += red[tid * kGemvWarps + i];
#if defined(__HIP_PLATFORM_AMD__)
        __hip_atomic_store(logits + (size_t) t * 128 + (e0 + ei), s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
        logits[(size_t) t * 128 + (e0 + ei)] = s;
#endif
    }
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_storecnt 0x0\n\ts_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait 0xffff" ::: "memory");
#else
    __threadfence();
    __syncthreads();
#endif
    if (tid == 0) {
#if defined(__HIP_PLATFORM_AMD__)
        const int done = __hip_atomic_fetch_add(done_cnt, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        is_last = (done == kRtrBlocks - 1);
        if (is_last) __hip_atomic_store(done_cnt, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
        const int done = atomicAdd(done_cnt, 1);
        is_last = (done == kRtrBlocks - 1);
        if (is_last) *done_cnt = 0;
#endif
    }
    lds_barrier();
    if (!is_last) return;

    const int n = rows * k;
    if (tid < 128) {
        blob[tid] = blobs[tid];
        sh_bias[tid] = bias ? bias[tid] : 0.f;
        sh_ebits[tid][0] = 0u;
        if constexpr (RMAX > 1) {
            if (n > 32) sh_ebits[tid][1] = 0u;
            if (n > 64) {
                sh_ebits[tid][2] = 0u;
                sh_ebits[tid][3] = 0u;
            }
            if constexpr (RMAX > 8) {
                if (n > 128) {
                    sh_ebits[tid][4] = 0u;
                    sh_ebits[tid][5] = 0u;
                    sh_ebits[tid][6] = 0u;
                    sh_ebits[tid][7] = 0u;
                }
            }
        }
    }
    lds_barrier();

    const int tail_rank = (moe_tail_rank < 1) ? 1 : (moe_tail_rank > k ? k : moe_tail_rank);
    const bool defer_norm = (RMAX > 1) && (moe_singleton_tau > 0.f) && (rows >= 2);

    // All 8 warps = 1 full 32-lane warp per token across T = 1..16 (4 experts/lane, GL2-coherent loads).
    for (int t = warp; t < rows; t += 8) {
        const float* lg = logits + (size_t) t * 128;
        float s[4], b[4];
        uint32_t picked = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ex = lane + 32 * j;
#if defined(__HIP_PLATFORM_AMD__)
            const float lv_raw = __hip_atomic_load(lg + ex, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
            const float lv_raw = lg[ex];
#endif
            const float si = 1.f / (1.f + expf(-lv_raw));
            s[j] = si;
            b[j] = si + sh_bias[ex];
        }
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
                const float ov = __shfl_xor_sync(0xffffffffu, lv, o);
                const int oidx = __shfl_xor_sync(0xffffffffu, li, o);
                const float os = __shfl_xor_sync(0xffffffffu, ls, o);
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
        router_ep_token_store_scatter<RMAX>(t, k, weight_scale, moe_tail_tau, tail_rank, defer_norm, lane, my_id,
                                            my_sel, ids, rw, sh_ebits);
    }
    lds_barrier();
    router_ep_prune_singletons<RMAX, 8>(rows, k, n, weight_scale, tail_rank, moe_singleton_tau, warp, lane, ids, rw,
                                        sh_ebits);

    uint32_t m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
    uint32_t m4 = 0u, m5 = 0u, m6 = 0u, m7 = 0u;
    int ci = 0;
    if (tid < 128) {
        m0 = sh_ebits[tid][0];
        if constexpr (RMAX > 1) {
            if (n > 32) m1 = sh_ebits[tid][1];
            if (n > 64) {
                m2 = sh_ebits[tid][2];
                m3 = sh_ebits[tid][3];
            }
            if constexpr (RMAX > 8) {
                if (n > 128) {
                    m4 = sh_ebits[tid][4];
                    m5 = sh_ebits[tid][5];
                    m6 = sh_ebits[tid][6];
                    m7 = sh_ebits[tid][7];
                }
            }
            if (blob[tid]) {
                ci = __popc(m0) + __popc(m1) + __popc(m2) + __popc(m3);
                if constexpr (RMAX > 8) {
                    if (n > 128) ci += __popc(m4) + __popc(m5) + __popc(m6) + __popc(m7);
                }
            }
        } else {
            if (blob[tid]) ci = __popc(m0);
        }
    }
    bool mine = false;
    if constexpr (EP2) {
        if (warp < 4) {
#pragma unroll
            for (int cv = 1; cv <= RMAX; ++cv) {
                if (cv > rows) break;
                const uint32_t bm = static_cast<uint32_t>(__ballot_sync(0xffffffffu, ci == cv));
                if (lane == 0) sh_bucket[cv - 1][warp] = bm;
            }
        }
        lds_barrier();
        if (tid == 0) {
            uint32_t sm[4] = {0u, 0u, 0u, 0u};
            int load0 = 0, load1 = 0;
            for (int cv = rows; cv >= 1; --cv) {
                const uint32_t b0 = sh_bucket[cv - 1][0], b1 = sh_bucket[cv - 1][1],
                               b2 = sh_bucket[cv - 1][2], b3 = sh_bucket[cv - 1][3];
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
            for (int wi = 0; wi < 4; ++wi) sh_mask[wi] = sm[wi];
        }
        lds_barrier();
        if (owner_mask && tid < 16) owner_mask[tid] = (tid < 4) ? sh_mask[tid] : 0u;
        mine = (tid < 128) && (ci > 0) && (((sh_mask[warp] >> lane) & 1u) == (uint32_t) rank);
    } else {
        mine = (tid < 128) && (ci > 0);
    }
    const int c = mine ? ci : 0;
    int s = c, used = c > 0;
    if (warp < 4) {
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int t_s = __shfl_up_sync(0xffffffffu, s, o);
            const int t_u = __shfl_up_sync(0xffffffffu, used, o);
            if (lane >= o) {
                s += t_s;
                used += t_u;
            }
        }
        if (lane == 31) {
            wsum[warp][0] = s;
            wsum[warp][1] = used;
        }
    }
    lds_barrier();
    if (warp < 4) {
        int at = 0, g = 0;
        for (int j = 0; j < warp; ++j) {
            at += wsum[j][0];
            g += wsum[j][1];
        }
        if (c > 0) {
            const int grp = g + used - 1;
            const int p0 = at + s - c;
            const unsigned long long baddr = blob[tid];
            if (rec_blobs) gblob[grp] = baddr;
            ptr[grp] = baddr;
            start[grp] = p0;
            if (tally) atomicAdd(&tally[tid], (uint32_t) c);
            int p = p0;
            auto emit_word = [&](uint32_t m, int base) {
                while (m) {
                    const int idx = base + __builtin_ctz(m);
                    m &= m - 1;
                    dst[p] = idx;
                    tok[p] = (k == 8) ? (idx >> 3) : (idx / k);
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
            start[g + used] = at + s;
            start[g + used + 1] = at + s;
            *n_groups = g + used;
            if (rec_blobs) groups = g + used;
        }
    }
    if (rec_blobs) {
        lds_barrier();
        if (tid < kAheadExperts) {
            const int ng = groups;
            rec_blobs[tid] = tid < ng ? gblob[tid] : 0ull;
            if (tid == 0 && rec_n) *rec_n = ng < kAheadExperts ? ng : kAheadExperts;
        }
    }
}

template <int RMAX, bool EP2>
__global__ void __launch_bounds__(192) router_moe_plan_ep2_balanced_128cta_kernel(
    const float* __restrict__ x, const float* __restrict__ gate, const float* __restrict__ bias,
    int rows, int k, float weight_scale, const unsigned long long* __restrict__ blobs, int rank,
    float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ rw,
    unsigned long long* __restrict__ ptr, int32_t* __restrict__ start, int32_t* __restrict__ n_groups,
    int32_t* __restrict__ dst, int32_t* __restrict__ tok, uint32_t* __restrict__ owner_mask,
    uint32_t* __restrict__ tally, unsigned long long* __restrict__ rec_blobs, int32_t* __restrict__ rec_n,
    int32_t* __restrict__ done_cnt, int bias_pct, float moe_tail_tau,
    int moe_tail_rank, float moe_singleton_tau) {
    constexpr int kRtrBlocks = 128;
    constexpr int kGemvThreads = 192;
    constexpr int kGemvWarps = 6;
    constexpr int kNV = 3;
    __shared__ float red[RMAX * kGemvWarps];
    __shared__ bool is_last;
    __shared__ unsigned long long blob[128], gblob[128];
    __shared__ float sh_bias[128];
    __shared__ uint32_t sh_ebits[128][RMAX == 1 ? 1 : (RMAX <= 8 ? 4 : 8)];
    __shared__ int wsum[4][2], groups;
    __shared__ uint32_t sh_mask[4], sh_bucket[RMAX][4];

    const int e = (int) blockIdx.x;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    {
        float4 w0[kNV];
        const float4* ge = reinterpret_cast<const float4*>(gate + (size_t) e * 2304);
#pragma unroll
        for (int c = 0; c < kNV; ++c) w0[c] = ge[tid + c * kGemvThreads];
        bk::pdl_wait();

        if constexpr (RMAX == 1) {
            const float4* xv = reinterpret_cast<const float4*>(x);
            float4 a0[kNV];
#pragma unroll
            for (int c = 0; c < kNV; ++c) a0[c] = xv[tid + c * kGemvThreads];
            float acc = 0.f;
#pragma unroll
            for (int c = 0; c < kNV; ++c) {
                acc = fmaf(w0[c].x, a0[c].x, acc);
                acc = fmaf(w0[c].y, a0[c].y, acc);
                acc = fmaf(w0[c].z, a0[c].z, acc);
                acc = fmaf(w0[c].w, a0[c].w, acc);
            }
            const float s0 = warp_sum(acc);
            if (lane == 0) red[warp] = s0;
        } else {
#pragma clang loop unroll(disable)
            for (int t = 0; t < rows; ++t) {
                const float4* xv = reinterpret_cast<const float4*>(x + (size_t) t * 2304);
                float4 a0[kNV];
#pragma unroll
                for (int c = 0; c < kNV; ++c) a0[c] = xv[tid + c * kGemvThreads];
                float acc = 0.f;
#pragma unroll
                for (int c = 0; c < kNV; ++c) {
                    acc = fmaf(w0[c].x, a0[c].x, acc);
                    acc = fmaf(w0[c].y, a0[c].y, acc);
                    acc = fmaf(w0[c].z, a0[c].z, acc);
                    acc = fmaf(w0[c].w, a0[c].w, acc);
                }
                const float s0 = warp_sum(acc);
                if (lane == 0) red[t * kGemvWarps + warp] = s0;
            }
        }
    }
    lds_barrier();
    if (tid < rows) {
        const int t = tid;
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < kGemvWarps; ++i) s += red[t * kGemvWarps + i];
#if defined(__HIP_PLATFORM_AMD__)
        __hip_atomic_store(logits + (size_t) t * 128 + e, s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
        logits[(size_t) t * 128 + e] = s;
#endif
    }
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_storecnt 0x0\n\ts_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait 0xffff" ::: "memory");
#else
    __threadfence();
    __syncthreads();
#endif
    if (tid == 0) {
#if defined(__HIP_PLATFORM_AMD__)
        const int done = __hip_atomic_fetch_add(done_cnt, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        is_last = (done == kRtrBlocks - 1);
        if (is_last) __hip_atomic_store(done_cnt, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
        const int done = atomicAdd(done_cnt, 1);
        is_last = (done == kRtrBlocks - 1);
        if (is_last) *done_cnt = 0;
#endif
    }
    lds_barrier();
    if (!is_last) return;

    const int n = rows * k;
    if (tid < 128) {
        blob[tid] = blobs[tid];
        sh_bias[tid] = bias ? bias[tid] : 0.f;
        sh_ebits[tid][0] = 0u;
        if constexpr (RMAX > 1) {
            if (n > 32) sh_ebits[tid][1] = 0u;
            if (n > 64) {
                sh_ebits[tid][2] = 0u;
                sh_ebits[tid][3] = 0u;
            }
            if constexpr (RMAX > 8) {
                if (n > 128) {
                    sh_ebits[tid][4] = 0u;
                    sh_ebits[tid][5] = 0u;
                    sh_ebits[tid][6] = 0u;
                    sh_ebits[tid][7] = 0u;
                }
            }
        }
    }
    lds_barrier();

    const int tail_rank = (moe_tail_rank < 1) ? 1 : (moe_tail_rank > k ? k : moe_tail_rank);
    const bool defer_norm = (RMAX > 1) && (moe_singleton_tau > 0.f) && (rows >= 2);

    for (int t = warp; t < rows; t += kGemvWarps) {
        const float* lg = logits + (size_t) t * 128;
        float s[4], b[4];
        uint32_t picked = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ex = lane + 32 * j;
#if defined(__HIP_PLATFORM_AMD__)
            const float lv_raw = __hip_atomic_load(lg + ex, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const float si = 1.f / (1.f + __expf(-lv_raw));
#else
            const float lv_raw = lg[ex];
            const float si = 1.f / (1.f + expf(-lv_raw));
#endif
            s[j] = si;
            b[j] = si + sh_bias[ex];
        }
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
                const float ov = __shfl_xor_sync(0xffffffffu, lv, o);
                const int oidx = __shfl_xor_sync(0xffffffffu, li, o);
                const float os = __shfl_xor_sync(0xffffffffu, ls, o);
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
        router_ep_token_store_scatter<RMAX>(t, k, weight_scale, moe_tail_tau, tail_rank, defer_norm, lane, my_id,
                                            my_sel, ids, rw, sh_ebits);
    }
    lds_barrier();
    router_ep_prune_singletons<RMAX, kGemvWarps>(rows, k, n, weight_scale, tail_rank, moe_singleton_tau, warp, lane,
                                                ids, rw, sh_ebits);

    uint32_t m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
    uint32_t m4 = 0u, m5 = 0u, m6 = 0u, m7 = 0u;
    int ci = 0;
    if (tid < 128) {
        m0 = sh_ebits[tid][0];
        if constexpr (RMAX > 1) {
            if (n > 32) m1 = sh_ebits[tid][1];
            if (n > 64) {
                m2 = sh_ebits[tid][2];
                m3 = sh_ebits[tid][3];
            }
            if constexpr (RMAX > 8) {
                if (n > 128) {
                    m4 = sh_ebits[tid][4];
                    m5 = sh_ebits[tid][5];
                    m6 = sh_ebits[tid][6];
                    m7 = sh_ebits[tid][7];
                }
            }
            if (blob[tid]) {
                ci = __popc(m0) + __popc(m1) + __popc(m2) + __popc(m3);
                if constexpr (RMAX > 8) {
                    if (n > 128) ci += __popc(m4) + __popc(m5) + __popc(m6) + __popc(m7);
                }
            }
        } else {
            if (blob[tid]) ci = __popc(m0);
        }
    }
    bool mine = false;
    if constexpr (EP2) {
        if (warp < 4) {
#pragma unroll
            for (int cv = 1; cv <= RMAX; ++cv) {
                if (cv > rows) break;
                const uint32_t bm = static_cast<uint32_t>(__ballot_sync(0xffffffffu, ci == cv));
                if (lane == 0) sh_bucket[cv - 1][warp] = bm;
            }
        }
        lds_barrier();
        if (tid == 0) {
            uint32_t sm[4] = {0u, 0u, 0u, 0u};
            int load0 = 0, load1 = 0;
            for (int cv = rows; cv >= 1; --cv) {
                const uint32_t b0 = sh_bucket[cv - 1][0], b1 = sh_bucket[cv - 1][1],
                               b2 = sh_bucket[cv - 1][2], b3 = sh_bucket[cv - 1][3];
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
            for (int wi = 0; wi < 4; ++wi) sh_mask[wi] = sm[wi];
        }
        lds_barrier();
        if (owner_mask && tid < 16) owner_mask[tid] = (tid < 4) ? sh_mask[tid] : 0u;
        mine = (tid < 128) && (ci > 0) && (((sh_mask[warp] >> lane) & 1u) == (uint32_t) rank);
    } else {
        mine = (tid < 128) && (ci > 0);
    }
    const int c = mine ? ci : 0;
    int s = c, used = c > 0;
    if (warp < 4) {
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int t_s = __shfl_up_sync(0xffffffffu, s, o);
            const int t_u = __shfl_up_sync(0xffffffffu, used, o);
            if (lane >= o) {
                s += t_s;
                used += t_u;
            }
        }
        if (lane == 31) {
            wsum[warp][0] = s;
            wsum[warp][1] = used;
        }
    }
    lds_barrier();
    if (warp < 4) {
        int at = 0, g = 0;
        for (int j = 0; j < warp; ++j) {
            at += wsum[j][0];
            g += wsum[j][1];
        }
        if (c > 0) {
            const int grp = g + used - 1;
            const int p0 = at + s - c;
            const unsigned long long baddr = blob[tid];
            if (rec_blobs) gblob[grp] = baddr;
            ptr[grp] = baddr;
            start[grp] = p0;
            if (tally) atomicAdd(&tally[tid], (uint32_t) c);
            int p = p0;
            auto emit_word = [&](uint32_t m, int base) {
                while (m) {
                    const int idx = base + __builtin_ctz(m);
                    m &= m - 1;
                    dst[p] = idx;
                    tok[p] = (k == 8) ? (idx >> 3) : (idx / k);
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
            start[g + used] = at + s;
            start[g + used + 1] = at + s;
            *n_groups = g + used;
            if (rec_blobs) groups = g + used;
        }
    }
    if (rec_blobs) {
        lds_barrier();
        if (tid < kAheadExperts) {
            const int ng = groups;
            rec_blobs[tid] = tid < ng ? gblob[tid] : 0ull;
            if (tid == 0 && rec_n) *rec_n = ng < kAheadExperts ? ng : kAheadExperts;
        }
    }
}

template <int RMAX, bool EP2>
__global__ void __launch_bounds__(192) router_moe_plan_ep2_balanced_32cta_kernel(
    const float* __restrict__ x, const float* __restrict__ gate, const float* __restrict__ bias,
    int rows, int k, float weight_scale, const unsigned long long* __restrict__ blobs, int rank,
    float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ rw,
    unsigned long long* __restrict__ ptr, int32_t* __restrict__ start, int32_t* __restrict__ n_groups,
    int32_t* __restrict__ dst, int32_t* __restrict__ tok, uint32_t* __restrict__ owner_mask,
    uint32_t* __restrict__ tally, unsigned long long* __restrict__ rec_blobs, int32_t* __restrict__ rec_n,
    int32_t* __restrict__ done_cnt, int bias_pct, float moe_tail_tau,
    int moe_tail_rank, float moe_singleton_tau) {
    constexpr int kRtrBlocks = 32;
    constexpr int kGemvThreads = 192;
    constexpr int kGemvWarps = 6;
    constexpr int kNV = 3;
    __shared__ bool is_last;
    __shared__ union {
        float red[RMAX * 4 * kGemvWarps];
        struct {
            unsigned long long blob[128], gblob[128];
            float sh_bias[128];
            uint32_t sh_ebits[128][RMAX == 1 ? 1 : (RMAX <= 8 ? 4 : 8)];
            int wsum[4][2], groups;
            uint32_t sh_mask[4], sh_bucket[RMAX][4];
        } last;
    } sh;

    const int e0 = (int) blockIdx.x * 4;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    {
        float4 w0[kNV], w1[kNV], w2[kNV], w3[kNV];
        const float4* ge0 = reinterpret_cast<const float4*>(gate + (size_t) (e0 + 0) * 2304);
        const float4* ge1 = reinterpret_cast<const float4*>(gate + (size_t) (e0 + 1) * 2304);
        const float4* ge2 = reinterpret_cast<const float4*>(gate + (size_t) (e0 + 2) * 2304);
        const float4* ge3 = reinterpret_cast<const float4*>(gate + (size_t) (e0 + 3) * 2304);
#pragma unroll
        for (int c = 0; c < kNV; ++c) w0[c] = ge0[tid + c * kGemvThreads];
#pragma unroll
        for (int c = 0; c < kNV; ++c) w1[c] = ge1[tid + c * kGemvThreads];
#pragma unroll
        for (int c = 0; c < kNV; ++c) w2[c] = ge2[tid + c * kGemvThreads];
#pragma unroll
        for (int c = 0; c < kNV; ++c) w3[c] = ge3[tid + c * kGemvThreads];
        bk::pdl_wait();

        auto eval_row = [&](int t) {
            const float4* xv = reinterpret_cast<const float4*>(x + (size_t) t * 2304);
            float4 a0[kNV];
#pragma unroll
            for (int c = 0; c < kNV; ++c) a0[c] = xv[tid + c * kGemvThreads];
            float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
#pragma unroll
            for (int c = 0; c < kNV; ++c) {
                acc0 = fmaf(w0[c].x, a0[c].x, acc0);
                acc0 = fmaf(w0[c].y, a0[c].y, acc0);
                acc0 = fmaf(w0[c].z, a0[c].z, acc0);
                acc0 = fmaf(w0[c].w, a0[c].w, acc0);
                acc1 = fmaf(w1[c].x, a0[c].x, acc1);
                acc1 = fmaf(w1[c].y, a0[c].y, acc1);
                acc1 = fmaf(w1[c].z, a0[c].z, acc1);
                acc1 = fmaf(w1[c].w, a0[c].w, acc1);
                acc2 = fmaf(w2[c].x, a0[c].x, acc2);
                acc2 = fmaf(w2[c].y, a0[c].y, acc2);
                acc2 = fmaf(w2[c].z, a0[c].z, acc2);
                acc2 = fmaf(w2[c].w, a0[c].w, acc2);
                acc3 = fmaf(w3[c].x, a0[c].x, acc3);
                acc3 = fmaf(w3[c].y, a0[c].y, acc3);
                acc3 = fmaf(w3[c].z, a0[c].z, acc3);
                acc3 = fmaf(w3[c].w, a0[c].w, acc3);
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
            eval_row(0);
        } else {
#pragma clang loop unroll(disable)
            for (int t = 0; t < rows; ++t) eval_row(t);
        }
    }
    lds_barrier();
    if (tid < rows * 4) {
        const int t = tid >> 2;
        const int ei = tid & 3;
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < kGemvWarps; ++i) s += sh.red[tid * kGemvWarps + i];
#if defined(__HIP_PLATFORM_AMD__)
        __hip_atomic_store(logits + (size_t) t * 128 + (e0 + ei), s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
        logits[(size_t) t * 128 + (e0 + ei)] = s;
#endif
    }
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_storecnt 0x0\n\ts_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait 0xffff" ::: "memory");
#else
    __threadfence();
    __syncthreads();
#endif
    if (tid == 0) {
#if defined(__HIP_PLATFORM_AMD__)
        const int done = __hip_atomic_fetch_add(done_cnt, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        is_last = (done == kRtrBlocks - 1);
        if (is_last) __hip_atomic_store(done_cnt, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
        const int done = atomicAdd(done_cnt, 1);
        is_last = (done == kRtrBlocks - 1);
        if (is_last) *done_cnt = 0;
#endif
    }
    lds_barrier();
    if (!is_last) return;

    const int n = rows * k;
    if (tid < 128) {
        sh.last.blob[tid] = blobs[tid];
        sh.last.sh_bias[tid] = bias ? bias[tid] : 0.f;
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

    const int tail_rank = (moe_tail_rank < 1) ? 1 : (moe_tail_rank > k ? k : moe_tail_rank);
    const bool defer_norm = (RMAX > 1) && (moe_singleton_tau > 0.f) && (rows >= 2);

    for (int t = warp; t < rows; t += kGemvWarps) {
        const float* lg = logits + (size_t) t * 128;
        float s[4], b[4];
        uint32_t picked = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ex = lane + 32 * j;
#if defined(__HIP_PLATFORM_AMD__)
            const float lv_raw = __hip_atomic_load(lg + ex, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
            const float lv_raw = lg[ex];
#endif
            const float si = 1.f / (1.f + expf(-lv_raw));
            s[j] = si;
            b[j] = si + sh.last.sh_bias[ex];
        }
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
                const float ov = __shfl_xor_sync(0xffffffffu, lv, o);
                const int oidx = __shfl_xor_sync(0xffffffffu, li, o);
                const float os = __shfl_xor_sync(0xffffffffu, ls, o);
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
        router_ep_token_store_scatter<RMAX>(t, k, weight_scale, moe_tail_tau, tail_rank, defer_norm, lane, my_id,
                                            my_sel, ids, rw, sh.last.sh_ebits);
    }
    lds_barrier();
    router_ep_prune_singletons<RMAX, kGemvWarps>(rows, k, n, weight_scale, tail_rank, moe_singleton_tau, warp, lane,
                                                ids, rw, sh.last.sh_ebits);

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
                const uint32_t bm = static_cast<uint32_t>(__ballot_sync(0xffffffffu, ci == cv));
                if (lane == 0) sh.last.sh_bucket[cv - 1][warp] = bm;
            }
        }
        lds_barrier();
        if (tid == 0) {
            uint32_t sm[4] = {0u, 0u, 0u, 0u};
            int load0 = 0, load1 = 0;
            for (int cv = rows; cv >= 1; --cv) {
                const int32_t cost = 1024 + cv;
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    uint32_t bm = sh.last.sh_bucket[cv - 1][wi];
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
        if (owner_mask && tid < 16) owner_mask[tid] = (tid < 4) ? sh.last.sh_mask[tid] : 0u;
        mine = (tid < 128) && (ci > 0) && (((sh.last.sh_mask[warp] >> lane) & 1u) == (uint32_t) rank);
    } else {
        mine = (tid < 128) && (ci > 0);
    }
    const int c = mine ? ci : 0;
    int s = c, used = c > 0;
    if (warp < 4) {
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int t_s = __shfl_up_sync(0xffffffffu, s, o);
            const int t_u = __shfl_up_sync(0xffffffffu, used, o);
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
            if (rec_blobs) sh.last.gblob[grp] = baddr;
            ptr[grp] = baddr;
            start[grp] = p0;
            if (tally) atomicAdd(&tally[tid], (uint32_t) c);
            int p = p0;
            auto emit_word = [&](uint32_t m, int base) {
                while (m) {
                    const int idx = base + __builtin_ctz(m);
                    m &= m - 1;
                    dst[p] = idx;
                    tok[p] = (k == 8) ? (idx >> 3) : (idx / k);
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
            start[g + used] = at + s;
            start[g + used + 1] = at + s;
            *n_groups = g + used;
            if (rec_blobs) sh.last.groups = g + used;
        }
    }
    if (rec_blobs) {
        lds_barrier();
        if (tid < kAheadExperts) {
            const int ng = sh.last.groups;
            rec_blobs[tid] = tid < ng ? sh.last.gblob[tid] : 0ull;
            if (tid == 0 && rec_n) *rec_n = ng < kAheadExperts ? ng : kAheadExperts;
        }
    }
}
#endif

constexpr int kAheadBlocks = 32;
constexpr uint64_t kAheadStep = 128 << 10;
// Block b requests steps b, b + blocks, ... of the blobs' first `bytes` laid end to end, 32 KiB at a time, then reads the
// step's last 16 bytes, so each block keeps one step in flight.
__global__ void __launch_bounds__(32) expert_read_ahead_kernel(const unsigned long long* __restrict__ blobs, const int32_t* __restrict__ n,
                                                               uint64_t bytes) {
    if (threadIdx.x != 0) return;
    const uint64_t total = (uint64_t) *n * bytes;
    uint32_t acc = 0;
    for (uint64_t o0 = (uint64_t) blockIdx.x * kAheadStep; o0 < total; o0 += (uint64_t) gridDim.x * kAheadStep) {
        const uint64_t o1 = min(o0 + kAheadStep, total);
        const char* last = nullptr;
        for (uint64_t o = o0; o < o1;) {
            const uint64_t i = o / bytes, ro = o - i * bytes;
            const uint64_t take = min(min(o1 - o, bytes - ro), (uint64_t) 32768);
            const char* src = (const char*) blobs[i] + ro;
#if !defined(__HIP_PLATFORM_AMD__)
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"((unsigned) take) : "memory");
#endif
            last = src + take - 16;
            o += take;
        }
        const uint4 w = __ldcg((const uint4*) last);
        acc ^= w.x ^ w.y ^ w.z ^ w.w;
    }
    if (acc == 0x9e3779b9u && total == 1) asm volatile("" ::"r"(acc));   // keeps the reads
}

// Every block loads its share of the experts' first `bytes`, 16 bytes a thread at a time, four loads in flight.
constexpr int kPrefetchBlocks = 170, kPrefetchThreads = 256, kPrefetchMax = 16;
__global__ void __launch_bounds__(kPrefetchThreads) expert_prefetch_kernel(const int32_t* __restrict__ ids, int n,
                                                                            const unsigned long long* __restrict__ blobs, uint64_t bytes,
                                                                            uint32_t* __restrict__ sink) {
    __shared__ unsigned long long addr[kPrefetchMax];
    __shared__ int nu;
    if (threadIdx.x == 0) {   // the distinct experts
        int m = 0;
        for (int i = 0; i < n; ++i) {
            bool seen = false;
            for (int j = 0; j < i; ++j) seen |= ids[j] == ids[i];
            if (!seen) addr[m++] = blobs[ids[i]];
        }
        nu = m;
    }
    __syncthreads();
    const uint64_t n16 = bytes / 16, total = (uint64_t) nu * n16, T = (uint64_t) gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (uint64_t c = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; c < total; c += 4 * T) {
        uint4 v[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint64_t i = c + u * T;
            v[u] = i < total ? __ldcg(reinterpret_cast<const uint4*>((const char*) addr[i / n16] + (i % n16) * 16)) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    if (acc == 0x9e3779b9u) *sink = acc;   // so the loads are not dropped as unused
}

__global__ void moe_combine_kernel(const float* __restrict__ out, const float* __restrict__ w, int k, float* __restrict__ y) {
    const int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kWidth) return;
    float acc = 0.f;
    for (int s = 0; s < k; ++s) {
        const float ws = w[r * k + s];
        if (ws != 0.f) acc = fmaf(ws, out[((size_t) r * k + s) * kWidth + c], acc);
    }
    y[(size_t) r * kWidth + c] = acc;
}

__global__ void moe_combine_ep2_kernel(const float* __restrict__ out, const float* __restrict__ w,
                                       const int32_t* __restrict__ ids, int k, int rank,
                                       const uint32_t* __restrict__ owner_mask, float* __restrict__ y) {
    const int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kWidth) return;
    float acc = 0.f;
    for (int s = 0; s < k; ++s) {
        const int32_t eid = ids[r * k + s];
        if (eid < 0) continue;
        const bool mine = owner_mask ? (((owner_mask[eid >> 5] >> (eid & 31)) & 1u) == (uint32_t) rank)
                                     : ((eid & 1) == rank);
        const float ws = w[r * k + s];
        if (mine && ws != 0.f)
            acc = fmaf(ws, out[((size_t) r * k + s) * kWidth + c], acc);
    }
    y[(size_t) r * kWidth + c] = acc;
}

__global__ void softcap_kernel(float* __restrict__ x, int n, int64_t ld, float cap) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = blockIdx.y;
    const float inv = 1.f / cap;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float& v = x[(size_t) r * ld + i];
        v = cap * tanhf(v * inv);
    }
}

#if defined(BASALT_HIP)
__device__ __forceinline__ uint16_t f32_to_fp16_clamped(float a) {
    a = fminf(fmaxf(a, -65504.0f), 65504.0f);
    return __builtin_bit_cast(uint16_t, static_cast<_Float16>(a));
}

__global__ void __launch_bounds__(kThreads) msg_mix_all4_inv_kernel(const float* __restrict__ s0,
                                                                    const float* __restrict__ s1,
                                                                    const float* __restrict__ queries, float eps,
                                                                    float* __restrict__ out, int64_t out_stride,
                                                                    float* __restrict__ inv_out, int64_t inv_stride) {
    __shared__ float red[10 * (kThreads / 32)];
    __shared__ float w0_sh[4], w1_sh[4];
    const int r = blockIdx.x;
    const float* p0 = s0 + (size_t) r * kWidth;
    const float* p1 = s1 + (size_t) r * kWidth;
    float a[kPerThread], b[kPerThread];
    float part[10];
#pragma unroll
    for (int i = 0; i < 10; ++i) part[i] = 0.f;
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const int c = threadIdx.x + j * kThreads;
        const float va = p0[c];
        const float vb = p1[c];
        a[j] = va;
        b[j] = vb;
        part[0] = fmaf(va, va, part[0]);
        part[1] = fmaf(vb, vb, part[1]);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float qv = queries[(size_t) q * kWidth + c];
            part[2 + q] = fmaf(qv, va, part[2 + q]);
            part[6 + q] = fmaf(qv, vb, part[6 + q]);
        }
    }
    block_sums<10>(part, red);
    if (threadIdx.x < 4) {
        const int q = threadIdx.x;
        const float inv0 = rsqrtf(part[0] / (float) kWidth + eps);
        const float inv1 = rsqrtf(part[1] / (float) kWidth + eps);
        const float scale = rsqrtf((float) kWidth);
        const float sc0 = part[2 + q] * inv0 * scale;
        const float sc1 = part[6 + q] * inv1 * scale;
        const float m = fmaxf(sc0, sc1);
        const float e0 = expf(sc0 - m);
        const float e1 = expf(sc1 - m);
        const float den = e0 + e1;
        w0_sh[q] = (e0 / den) * inv0;
        w1_sh[q] = (e1 / den) * inv1;
    }
    __syncthreads();
    float w0[4], w1[4], ss[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        w0[q] = w0_sh[q];
        w1[q] = w1_sh[q];
    }
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const int c = threadIdx.x + j * kThreads;
        const float va = a[j], vb = b[j];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float val = fmaf(w0[q], va, w1[q] * vb);
            out[(size_t) q * out_stride + (size_t) r * kWidth + c] = val;
            ss[q] = fmaf(val, val, ss[q]);
        }
    }
    block_sums<4>(ss, red);
    if (threadIdx.x < 4) {
        inv_out[(size_t) threadIdx.x * inv_stride + r] = rsqrtf(ss[threadIdx.x] / (float) kWidth + 1e-6f);
    }
}

constexpr int kVecThreads = 192;
constexpr int kVecWarps = kVecThreads / 32;            // 6
constexpr int kVecPer4 = (kWidth / 4) / kVecThreads;   // 3 (192 * 3 * 4 = 2304)
static_assert(kWidth == kVecThreads * kVecPer4 * 4, "the width must split evenly over 192 float4 threads");

__device__ __forceinline__ uint2 pack_fp16x4(float4 v) {
    using h2 = _Float16 __attribute__((ext_vector_type(2)));
    auto cvt = [](float x) { return static_cast<_Float16>(fminf(fmaxf(x, -65504.f), 65504.f)); };
    return make_uint2(__builtin_bit_cast(uint32_t, h2{cvt(v.x), cvt(v.y)}),
                      __builtin_bit_cast(uint32_t, h2{cvt(v.z), cvt(v.w)}));
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

template <int Threads>
__device__ __forceinline__ float block_max_t(float v, float* red) {
    v = warp_max(v);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) red[w] = v;
    __syncthreads();
    float g = 0.f;
#pragma unroll
    for (int j = 0; j < Threads / 32; ++j) g = fmaxf(g, red[j]);
    __syncthreads();
    return g;
}

template <int Threads>
__device__ __forceinline__ float block_max_t_lds(float v, float* red) {
    v = warp_max(v);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) red[w] = v;
    lds_barrier();
    float g = 0.f;
#pragma unroll
    for (int j = 0; j < Threads / 32; ++j) g = fmaxf(g, red[j]);
    lds_barrier();
    return g;
}

template <int NQ>
__global__ void __launch_bounds__(kVecThreads) attnres_mix_inv_kernel(MixStates st, const float* __restrict__ queries,
                                                                      float eps, float* __restrict__ out,
                                                                      int64_t out_stride, float* __restrict__ inv_out,
                                                                      int64_t inv_stride) {
    static_assert(kMaxMix * (NQ + 1) <= 32, "kMaxMix * (NQ + 1) must fit in one warp");
    __shared__ float red[kMaxMix * (NQ + 1) * kVecWarps];
    __shared__ float sum_sh[kMaxMix * (NQ + 1)];
    __shared__ float inv_sh[kMaxMix];
    __shared__ float weff_sh[NQ][kMaxMix];
    const int r = blockIdx.x, n = st.n;
    const int tid = (int) threadIdx.x, w = tid >> 5, lane = tid & 31;

    constexpr int kCacheN = (NQ == 1) ? 5 : 3;
    float4 xv_cache[kCacheN][kVecPer4];

    {
        const bool fast_q = (((uintptr_t) queries & 15u) == 0u);
        float4 qv[NQ][kVecPer4];
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            const float* qr = queries + (size_t) q * kWidth;
#pragma unroll
            for (int j = 0; j < kVecPer4; ++j) {
                const int c = (j * kVecThreads + tid) * 4;
                qv[q][j] = fast_q ? *reinterpret_cast<const float4*>(qr + c)
                                  : make_float4(qr[c], qr[c + 1], qr[c + 2], qr[c + 3]);
            }
        }
#pragma unroll
        for (int i = 0; i < kMaxMix; ++i) {
            if (i >= n) break;
            const float* s = st.s[i] + (size_t) r * kWidth;
            const bool fast_s = (((uintptr_t) s & 15u) == 0u);
            float ss_i = 0.f;
            float dq[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) dq[q] = 0.f;
#pragma unroll
            for (int j = 0; j < kVecPer4; ++j) {
                const int c = (j * kVecThreads + tid) * 4;
                const float4 xv = fast_s ? *reinterpret_cast<const float4*>(s + c)
                                         : make_float4(s[c], s[c + 1], s[c + 2], s[c + 3]);
                if (i < kCacheN) xv_cache[i][j] = xv;
                ss_i = fmaf(xv.x, xv.x, ss_i);
                ss_i = fmaf(xv.y, xv.y, ss_i);
                ss_i = fmaf(xv.z, xv.z, ss_i);
                ss_i = fmaf(xv.w, xv.w, ss_i);
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    const float4 q4 = qv[q][j];
                    dq[q] = fmaf(q4.x, xv.x, dq[q]);
                    dq[q] = fmaf(q4.y, xv.y, dq[q]);
                    dq[q] = fmaf(q4.z, xv.z, dq[q]);
                    dq[q] = fmaf(q4.w, xv.w, dq[q]);
                }
            }
            ss_i = warp_sum(ss_i);
            if (lane == 0) red[(i * (NQ + 1)) * kVecWarps + w] = ss_i;
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float dv = warp_sum(dq[q]);
                if (lane == 0) red[(i * (NQ + 1) + 1 + q) * kVecWarps + w] = dv;
            }
        }
    }
    lds_barrier();
    if (w == 0) {
        if (lane < n * (NQ + 1)) {
            float s = 0.f;
#pragma unroll
            for (int wi = 0; wi < kVecWarps; ++wi) s += red[lane * kVecWarps + wi];
            sum_sh[lane] = s;
        }
        __syncwarp();
        if (lane < n) {
            inv_sh[lane] = rsqrtf(sum_sh[lane * (NQ + 1)] / (float) kWidth + eps);
        }
        __syncwarp();
        if (lane < NQ) {
            const int q = lane;
            const float scale = rsqrtf((float) kWidth);
            float sc[kMaxMix], m = -INFINITY;
#pragma unroll
            for (int i = 0; i < kMaxMix; ++i) {
                sc[i] = i < n ? sum_sh[i * (NQ + 1) + 1 + q] * inv_sh[i] * scale : -INFINITY;
                m = fmaxf(m, sc[i]);
            }
            float den = 0.f;
#pragma unroll
            for (int i = 0; i < kMaxMix; ++i) {
                sc[i] = i < n ? expf(sc[i] - m) : 0.f;
                den += sc[i];
            }
#pragma unroll
            for (int i = 0; i < kMaxMix; ++i) weff_sh[q][i] = i < n ? (sc[i] / den) * inv_sh[i] : 0.f;
        }
    }
    lds_barrier();

    float4 acc[NQ][kVecPer4] = {};
#pragma unroll
    for (int i = 0; i < kMaxMix; ++i) {
        if (i >= n) break;
        const float* s = st.s[i] + (size_t) r * kWidth;
        const bool fast_s = (((uintptr_t) s & 15u) == 0u);
        float wi[NQ];
#pragma unroll
        for (int q = 0; q < NQ; ++q) wi[q] = weff_sh[q][i];
#pragma unroll
        for (int j = 0; j < kVecPer4; ++j) {
            const int c = (j * kVecThreads + tid) * 4;
            float4 xv;
            if (i < kCacheN) {
                xv = xv_cache[i][j];
            } else {
                xv = fast_s ? *reinterpret_cast<const float4*>(s + c)
                            : make_float4(s[c], s[c + 1], s[c + 2], s[c + 3]);
            }
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float wq = wi[q];
                acc[q][j].x = fmaf(wq, xv.x, acc[q][j].x);
                acc[q][j].y = fmaf(wq, xv.y, acc[q][j].y);
                acc[q][j].z = fmaf(wq, xv.z, acc[q][j].z);
                acc[q][j].w = fmaf(wq, xv.w, acc[q][j].w);
            }
        }
    }

#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float* o = out + (size_t) q * out_stride + (size_t) r * kWidth;
        const bool fast_o = (((uintptr_t) o & 15u) == 0u);
        float ssq = 0.f;
#pragma unroll
        for (int j = 0; j < kVecPer4; ++j) {
            const int c = (j * kVecThreads + tid) * 4;
            const float4 v = acc[q][j];
            if (fast_o) {
                *reinterpret_cast<float4*>(o + c) = v;
            } else {
                o[c + 0] = v.x; o[c + 1] = v.y; o[c + 2] = v.z; o[c + 3] = v.w;
            }
            ssq = fmaf(v.x, v.x, ssq);
            ssq = fmaf(v.y, v.y, ssq);
            ssq = fmaf(v.z, v.z, ssq);
            ssq = fmaf(v.w, v.w, ssq);
        }
        ssq = warp_sum(ssq);
        if (lane == 0) red[q * kVecWarps + w] = ssq;
    }
    lds_barrier();
    if (tid < NQ) {
        float tot = 0.f;
#pragma unroll
        for (int wi = 0; wi < kVecWarps; ++wi) tot += red[tid * kVecWarps + wi];
        inv_out[(size_t) tid * inv_stride + r] = rsqrtf(tot / (float) kWidth + 1e-6f);
    }
}

template <int NQ>
__global__ void __launch_bounds__(kVecThreads) attnres_mix_norm_fp16_kernel(
    MixStates st, const float* __restrict__ queries, const float* __restrict__ n0, const float* __restrict__ n1,
    const float* __restrict__ n2, float norm_eps, uint16_t* __restrict__ xh_out, int64_t fp16_stride,
    float* __restrict__ f32_out) {
    static_assert(kMaxMix * (NQ + 1) <= 32, "kMaxMix * (NQ + 1) must fit in one warp");
    __shared__ float red[kMaxMix * (NQ + 1) * kVecWarps];
    __shared__ float sum_sh[kMaxMix * (NQ + 1)];
    __shared__ float inv_sh[kMaxMix];
    __shared__ float weff_sh[NQ][kMaxMix];
    const int r = blockIdx.x, n = st.n;
    const int tid = (int) threadIdx.x, w = tid >> 5, lane = tid & 31;

    {
        const bool fast_q = (((uintptr_t) queries & 15u) == 0u);
        float4 qv[NQ][kVecPer4];
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            const float* qr = queries + (size_t) q * kWidth;
#pragma unroll
            for (int j = 0; j < kVecPer4; ++j) {
                const int c = (j * kVecThreads + tid) * 4;
                qv[q][j] = fast_q ? *reinterpret_cast<const float4*>(qr + c)
                                  : make_float4(qr[c], qr[c + 1], qr[c + 2], qr[c + 3]);
            }
        }
#pragma unroll
        for (int i = 0; i < kMaxMix; ++i) {
            if (i >= n) break;
            const float* s = st.s[i] + (size_t) r * kWidth;
            const bool fast_s = (((uintptr_t) s & 15u) == 0u);
            float ss_i = 0.f;
            float dq[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) dq[q] = 0.f;
#pragma unroll
            for (int j = 0; j < kVecPer4; ++j) {
                const int c = (j * kVecThreads + tid) * 4;
                const float4 xv = fast_s ? *reinterpret_cast<const float4*>(s + c)
                                         : make_float4(s[c], s[c + 1], s[c + 2], s[c + 3]);
                ss_i = fmaf(xv.x, xv.x, ss_i);
                ss_i = fmaf(xv.y, xv.y, ss_i);
                ss_i = fmaf(xv.z, xv.z, ss_i);
                ss_i = fmaf(xv.w, xv.w, ss_i);
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    const float4 q4 = qv[q][j];
                    dq[q] = fmaf(q4.x, xv.x, dq[q]);
                    dq[q] = fmaf(q4.y, xv.y, dq[q]);
                    dq[q] = fmaf(q4.z, xv.z, dq[q]);
                    dq[q] = fmaf(q4.w, xv.w, dq[q]);
                }
            }
            ss_i = warp_sum(ss_i);
            if (lane == 0) red[(i * (NQ + 1)) * kVecWarps + w] = ss_i;
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float dv = warp_sum(dq[q]);
                if (lane == 0) red[(i * (NQ + 1) + 1 + q) * kVecWarps + w] = dv;
            }
        }
    }
    __syncthreads();
    if (w == 0) {
        if (lane < n * (NQ + 1)) {
            float s = 0.f;
#pragma unroll
            for (int wi = 0; wi < kVecWarps; ++wi) s += red[lane * kVecWarps + wi];
            sum_sh[lane] = s;
        }
        __syncwarp();
        if (lane < n) {
            inv_sh[lane] = rsqrtf(sum_sh[lane * (NQ + 1)] / (float) kWidth + 1e-6f);
        }
        __syncwarp();
        if (lane < NQ) {
            const int q = lane;
            const float scale = rsqrtf((float) kWidth);
            float sc[kMaxMix], m = -INFINITY;
#pragma unroll
            for (int i = 0; i < kMaxMix; ++i) {
                sc[i] = i < n ? sum_sh[i * (NQ + 1) + 1 + q] * inv_sh[i] * scale : -INFINITY;
                m = fmaxf(m, sc[i]);
            }
            float den = 0.f;
#pragma unroll
            for (int i = 0; i < kMaxMix; ++i) {
                sc[i] = i < n ? expf(sc[i] - m) : 0.f;
                den += sc[i];
            }
#pragma unroll
            for (int i = 0; i < kMaxMix; ++i) weff_sh[q][i] = i < n ? (sc[i] / den) * inv_sh[i] : 0.f;
        }
    }
    __syncthreads();

    float4 acc[NQ][kVecPer4] = {};
#pragma unroll
    for (int i = 0; i < kMaxMix; ++i) {
        if (i >= n) break;
        const float* s = st.s[i] + (size_t) r * kWidth;
        const bool fast_s = (((uintptr_t) s & 15u) == 0u);
        float wi[NQ];
#pragma unroll
        for (int q = 0; q < NQ; ++q) wi[q] = weff_sh[q][i];
#pragma unroll
        for (int j = 0; j < kVecPer4; ++j) {
            const int c = (j * kVecThreads + tid) * 4;
            const float4 xv = fast_s ? *reinterpret_cast<const float4*>(s + c)
                                     : make_float4(s[c], s[c + 1], s[c + 2], s[c + 3]);
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float wq = wi[q];
                acc[q][j].x = fmaf(wq, xv.x, acc[q][j].x);
                acc[q][j].y = fmaf(wq, xv.y, acc[q][j].y);
                acc[q][j].z = fmaf(wq, xv.z, acc[q][j].z);
                acc[q][j].w = fmaf(wq, xv.w, acc[q][j].w);
            }
        }
    }

#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float ssq = 0.f;
#pragma unroll
        for (int j = 0; j < kVecPer4; ++j) {
            const float4 v = acc[q][j];
            ssq = fmaf(v.x, v.x, ssq);
            ssq = fmaf(v.y, v.y, ssq);
            ssq = fmaf(v.z, v.z, ssq);
            ssq = fmaf(v.w, v.w, ssq);
        }
        ssq = warp_sum(ssq);
        if (lane == 0) red[q * kVecWarps + w] = ssq;
    }
    __syncthreads();
    if (tid < NQ) {
        float tot = 0.f;
#pragma unroll
        for (int wi = 0; wi < kVecWarps; ++wi) tot += red[tid * kVecWarps + wi];
        sum_sh[tid] = rsqrtf(tot / (float) kWidth + norm_eps);
    }
    __syncthreads();

#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const float scale = sum_sh[q];
        const float* nw = (q == 0) ? n0 : ((q == 1) ? n1 : n2);
        const bool fast_nw = (((uintptr_t) nw & 15u) == 0u);
        uint16_t* xo = xh_out + (size_t) q * fp16_stride + (size_t) r * kWidth;
        float* fo = f32_out ? (f32_out + (size_t) q * fp16_stride + (size_t) r * kWidth) : nullptr;
        const bool fast_xo = (((uintptr_t) xo & 7u) == 0u);
        const bool fast_fo = fo && (((uintptr_t) fo & 15u) == 0u);
#pragma unroll
        for (int j = 0; j < kVecPer4; ++j) {
            const int c = (j * kVecThreads + tid) * 4;
            const float4 nw4 = fast_nw ? *reinterpret_cast<const float4*>(nw + c)
                                       : make_float4(nw[c], nw[c + 1], nw[c + 2], nw[c + 3]);
            const float4 v = acc[q][j];
            const float4 y = make_float4(v.x * scale * nw4.x, v.y * scale * nw4.y,
                                         v.z * scale * nw4.z, v.w * scale * nw4.w);
            if (fast_xo) {
                *reinterpret_cast<uint2*>(xo + c) = pack_fp16x4(y);
            } else {
                xo[c + 0] = f32_to_fp16_clamped(y.x);
                xo[c + 1] = f32_to_fp16_clamped(y.y);
                xo[c + 2] = f32_to_fp16_clamped(y.z);
                xo[c + 3] = f32_to_fp16_clamped(y.w);
            }
            if (fo) {
                if (fast_fo) {
                    *reinterpret_cast<float4*>(fo + c) = y;
                } else {
                    fo[c + 0] = y.x; fo[c + 1] = y.y; fo[c + 2] = y.z; fo[c + 3] = y.w;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(kVecThreads) rms_norm_to_fp16_kernel(const float* __restrict__ x,
                                                                       const float* __restrict__ norm_w, float eps,
                                                                       uint16_t* __restrict__ xh_out,
                                                                       float* __restrict__ f32_out) {
    __shared__ float red[kVecWarps];
    __shared__ float scale_sh;
    const int r = blockIdx.x, tid = (int) threadIdx.x, w = tid >> 5, lane = tid & 31;
    const float* xr = x + (size_t) r * kWidth;
    const bool fast_x = (((uintptr_t) xr & 15u) == 0u);
    const bool fast_nw = (((uintptr_t) norm_w & 15u) == 0u);
    float4 v[kVecPer4];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kVecPer4; ++j) {
        const int c = (j * kVecThreads + tid) * 4;
        const float4 xv = fast_x ? *reinterpret_cast<const float4*>(xr + c)
                                 : make_float4(xr[c], xr[c + 1], xr[c + 2], xr[c + 3]);
        v[j] = xv;
        ss = fmaf(xv.x, xv.x, ss);
        ss = fmaf(xv.y, xv.y, ss);
        ss = fmaf(xv.z, xv.z, ss);
        ss = fmaf(xv.w, xv.w, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) red[w] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
#pragma unroll
        for (int wi = 0; wi < kVecWarps; ++wi) tot += red[wi];
        scale_sh = rsqrtf(tot / (float) kWidth + eps);
    }
    __syncthreads();
    const float scale = scale_sh;
    uint16_t* xo = xh_out + (size_t) r * kWidth;
    float* fo = f32_out ? (f32_out + (size_t) r * kWidth) : nullptr;
    const bool fast_xo = (((uintptr_t) xo & 7u) == 0u);
    const bool fast_fo = fo && (((uintptr_t) fo & 15u) == 0u);
#pragma unroll
    for (int j = 0; j < kVecPer4; ++j) {
        const int c = (j * kVecThreads + tid) * 4;
        const float4 nw4 = fast_nw ? *reinterpret_cast<const float4*>(norm_w + c)
                                   : make_float4(norm_w[c], norm_w[c + 1], norm_w[c + 2], norm_w[c + 3]);
        const float4 y = make_float4(v[j].x * scale * nw4.x, v[j].y * scale * nw4.y,
                                     v[j].z * scale * nw4.z, v[j].w * scale * nw4.w);
        if (fast_xo) {
            *reinterpret_cast<uint2*>(xo + c) = pack_fp16x4(y);
        } else {
            xo[c + 0] = f32_to_fp16_clamped(y.x);
            xo[c + 1] = f32_to_fp16_clamped(y.y);
            xo[c + 2] = f32_to_fp16_clamped(y.z);
            xo[c + 3] = f32_to_fp16_clamped(y.w);
        }
        if (fo) {
            if (fast_fo) {
                *reinterpret_cast<float4*>(fo + c) = y;
            } else {
                fo[c + 0] = y.x; fo[c + 1] = y.y; fo[c + 2] = y.z; fo[c + 3] = y.w;
            }
        }
    }
}

template <int NQ>
__global__ void __launch_bounds__(kThreads) attnres_mix_norm_q8_kernel(
    MixStates st, const float* __restrict__ queries, const float* __restrict__ n0, const float* __restrict__ n1,
    const float* __restrict__ n2, float norm_eps, int8_t* __restrict__ xq_out, int64_t q_stride,
    uint16_t* __restrict__ xd_out, int64_t d_stride, float* __restrict__ f32_out) {
    __shared__ float red[kMaxMix * (NQ + 1) * (kThreads / 32)];
    __shared__ float wq_sh[NQ][kMaxMix];
    __shared__ float inv_sh[kMaxMix];
    const int r = blockIdx.x, n = st.n, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float part[kMaxMix * (NQ + 1)];
#pragma unroll
    for (int i = 0; i < kMaxMix * (NQ + 1); ++i) part[i] = 0.f;
#pragma unroll
    for (int i = 0; i < kMaxMix; ++i) {
        if (i >= n) break;
        const float* s = st.s[i] + (size_t) r * kWidth;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const int c = j * kThreads + threadIdx.x;
            const float x = s[c];
            part[i * (NQ + 1)] = fmaf(x, x, part[i * (NQ + 1)]);
#pragma unroll
            for (int q = 0; q < NQ; ++q)
                part[i * (NQ + 1) + 1 + q] = fmaf(queries[q * kWidth + c], x, part[i * (NQ + 1) + 1 + q]);
        }
    }
    block_sums<kMaxMix * (NQ + 1)>(part, red);
    if (threadIdx.x < kMaxMix) {
        const int i = threadIdx.x;
        inv_sh[i] = i < n ? rsqrtf(part[i * (NQ + 1)] / (float) kWidth + 1e-6f) : 0.f;
    }
    __syncthreads();
    if (threadIdx.x < NQ) {
        const int q = threadIdx.x;
        const float scale = rsqrtf((float) kWidth);
        float sc[kMaxMix], m = -INFINITY;
#pragma unroll
        for (int i = 0; i < kMaxMix; ++i) {
            sc[i] = i < n ? part[i * (NQ + 1) + 1 + q] * inv_sh[i] * scale : -INFINITY;
            m = fmaxf(m, sc[i]);
        }
        float den = 0.f;
#pragma unroll
        for (int i = 0; i < kMaxMix; ++i) {
            sc[i] = i < n ? expf(sc[i] - m) : 0.f;
            den += sc[i];
        }
#pragma unroll
        for (int i = 0; i < kMaxMix; ++i) wq_sh[q][i] = i < n ? sc[i] / den : 0.f;
    }
    __syncthreads();
    for (int q = 0; q < NQ; ++q) {
        float acc[kPerThread];
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) acc[j] = 0.f;
#pragma unroll
        for (int i = 0; i < kMaxMix; ++i) {
            if (i >= n) break;
            const float* s = st.s[i] + (size_t) r * kWidth;
            const float wq = wq_sh[q][i];
            const float iv = inv_sh[i];
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) {
                const int c = j * kThreads + threadIdx.x;
                acc[j] = fmaf(wq, s[c] * iv, acc[j]);
            }
        }
        float ss[1] = {0.f};
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) ss[0] = fmaf(acc[j], acc[j], ss[0]);
        block_sums<1>(ss, red);
        const float scale = rsqrtf(ss[0] / (float) kWidth + norm_eps);
        const float* nw = (q == 0) ? n0 : ((q == 1) ? n1 : n2);
        int8_t* xo = xq_out + (size_t) q * q_stride + (size_t) r * kWidth;
        uint16_t* xd = xd_out + (size_t) q * d_stride + (size_t) r * (kWidth >> 5);
        float* fo = f32_out ? (f32_out + (size_t) q * q_stride + (size_t) r * kWidth) : nullptr;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const int c = j * kThreads + threadIdx.x;
            const float y = acc[j] * scale * nw[c];
            if (fo) fo[c] = y;
            float amax = fabsf(y);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float inv_d = (amax > 0.f) ? (127.f / amax) : 0.f;
            xo[c] = static_cast<int8_t>(min(127, max(-127, __float2int_rn(y * inv_d))));
            if (lane == 0) xd[j * 8 + w] = f32_to_fp16_clamped(amax / 127.f);
        }
    }
}

__global__ void __launch_bounds__(kThreads) rms_norm_to_q8_kernel(const float* __restrict__ x,
                                                                  const float* __restrict__ norm_w, float eps,
                                                                  int8_t* __restrict__ xq_out, uint16_t* __restrict__ xd_out,
                                                                  float* __restrict__ f32_out) {
    __shared__ float red[kThreads / 32];
    const int r = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* xr = x + (size_t) r * kWidth;
    float v[kPerThread];
    float ss[1] = {0.f};
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const int c = j * kThreads + threadIdx.x;
        v[j] = xr[c];
        ss[0] = fmaf(v[j], v[j], ss[0]);
    }
    block_sums<1>(ss, red);
    const float scale = rsqrtf(ss[0] / (float) kWidth + eps);
    int8_t* xo = xq_out + (size_t) r * kWidth;
    uint16_t* xd = xd_out + (size_t) r * (kWidth >> 5);
    float* fo = f32_out ? (f32_out + (size_t) r * kWidth) : nullptr;
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const int c = j * kThreads + threadIdx.x;
        const float y = v[j] * scale * norm_w[c];
        if (fo) fo[c] = y;
        float amax = fabsf(y);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float inv_d = (amax > 0.f) ? (127.f / amax) : 0.f;
        xo[c] = static_cast<int8_t>(min(127, max(-127, __float2int_rn(y * inv_d))));
        if (lane == 0) xd[j * 8 + w] = f32_to_fp16_clamped(amax / 127.f);
    }
}

template <int NQ>
__global__ void __launch_bounds__(kVecThreads) attnres_mix_norm_fp8_kernel(
    MixStates st, const float* __restrict__ queries, const float* __restrict__ n0, const float* __restrict__ n1,
    const float* __restrict__ n2, float norm_eps, uint8_t* __restrict__ x_fp8, int64_t fp8_stride,
    float* __restrict__ x_scale, int64_t scale_stride, float* __restrict__ f32_out) {
    static_assert(kMaxMix * (NQ + 1) <= 32, "kMaxMix * (NQ + 1) must fit in one warp");
    __shared__ float red[kMaxMix * (NQ + 1) * kVecWarps];
    __shared__ float sum_sh[kMaxMix * (NQ + 1)];
    __shared__ float inv_sh[kMaxMix];
    __shared__ float weff_sh[NQ][kMaxMix];
    const int r = blockIdx.x, n = st.n;
    const int tid = (int) threadIdx.x, w = tid >> 5, lane = tid & 31;

    constexpr int kCacheN = (NQ == 1) ? 5 : 3;
    float4 xv_cache[kCacheN][kVecPer4];

    {
        const bool fast_q = (((uintptr_t) queries & 15u) == 0u);
        float4 qv[NQ][kVecPer4];
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            const float* qr = queries + (size_t) q * kWidth;
#pragma unroll
            for (int j = 0; j < kVecPer4; ++j) {
                const int c = (j * kVecThreads + tid) * 4;
                qv[q][j] = fast_q ? *reinterpret_cast<const float4*>(qr + c)
                                  : make_float4(qr[c], qr[c + 1], qr[c + 2], qr[c + 3]);
            }
        }
#pragma unroll
        for (int i = 0; i < kMaxMix; ++i) {
            if (i >= n) break;
            const float* s = st.s[i] + (size_t) r * kWidth;
            const bool fast_s = (((uintptr_t) s & 15u) == 0u);
            float ss_i = 0.f;
            float dq[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) dq[q] = 0.f;
#pragma unroll
            for (int j = 0; j < kVecPer4; ++j) {
                const int c = (j * kVecThreads + tid) * 4;
                const float4 xv = fast_s ? *reinterpret_cast<const float4*>(s + c)
                                         : make_float4(s[c], s[c + 1], s[c + 2], s[c + 3]);
                if (i < kCacheN) xv_cache[i][j] = xv;
                ss_i = fmaf(xv.x, xv.x, ss_i);
                ss_i = fmaf(xv.y, xv.y, ss_i);
                ss_i = fmaf(xv.z, xv.z, ss_i);
                ss_i = fmaf(xv.w, xv.w, ss_i);
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    const float4 q4 = qv[q][j];
                    dq[q] = fmaf(q4.x, xv.x, dq[q]);
                    dq[q] = fmaf(q4.y, xv.y, dq[q]);
                    dq[q] = fmaf(q4.z, xv.z, dq[q]);
                    dq[q] = fmaf(q4.w, xv.w, dq[q]);
                }
            }
            ss_i = warp_sum(ss_i);
            if (lane == 0) red[(i * (NQ + 1)) * kVecWarps + w] = ss_i;
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float dv = warp_sum(dq[q]);
                if (lane == 0) red[(i * (NQ + 1) + 1 + q) * kVecWarps + w] = dv;
            }
        }
    }
    lds_barrier();
    if (w == 0) {
        if (lane < n * (NQ + 1)) {
            float s = 0.f;
#pragma unroll
            for (int wi = 0; wi < kVecWarps; ++wi) s += red[lane * kVecWarps + wi];
            sum_sh[lane] = s;
        }
        __syncwarp();
        if (lane < n) {
            inv_sh[lane] = rsqrtf(sum_sh[lane * (NQ + 1)] / (float) kWidth + 1e-6f);
        }
        __syncwarp();
        if (lane < NQ) {
            const int q = lane;
            const float scale = rsqrtf((float) kWidth);
            float sc[kMaxMix], m = -INFINITY;
#pragma unroll
            for (int i = 0; i < kMaxMix; ++i) {
                sc[i] = i < n ? sum_sh[i * (NQ + 1) + 1 + q] * inv_sh[i] * scale : -INFINITY;
                m = fmaxf(m, sc[i]);
            }
            float den = 0.f;
#pragma unroll
            for (int i = 0; i < kMaxMix; ++i) {
                sc[i] = i < n ? expf(sc[i] - m) : 0.f;
                den += sc[i];
            }
#pragma unroll
            for (int i = 0; i < kMaxMix; ++i) weff_sh[q][i] = i < n ? (sc[i] / den) * inv_sh[i] : 0.f;
        }
    }
    lds_barrier();

    float4 acc[NQ][kVecPer4] = {};
#pragma unroll
    for (int i = 0; i < kMaxMix; ++i) {
        if (i >= n) break;
        const float* s = st.s[i] + (size_t) r * kWidth;
        const bool fast_s = (((uintptr_t) s & 15u) == 0u);
        float wi[NQ];
#pragma unroll
        for (int q = 0; q < NQ; ++q) wi[q] = weff_sh[q][i];
#pragma unroll
        for (int j = 0; j < kVecPer4; ++j) {
            const int c = (j * kVecThreads + tid) * 4;
            float4 xv;
            if (i < kCacheN) {
                xv = xv_cache[i][j];
            } else {
                xv = fast_s ? *reinterpret_cast<const float4*>(s + c)
                            : make_float4(s[c], s[c + 1], s[c + 2], s[c + 3]);
            }
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float wq = wi[q];
                acc[q][j].x = fmaf(wq, xv.x, acc[q][j].x);
                acc[q][j].y = fmaf(wq, xv.y, acc[q][j].y);
                acc[q][j].z = fmaf(wq, xv.z, acc[q][j].z);
                acc[q][j].w = fmaf(wq, xv.w, acc[q][j].w);
            }
        }
    }

#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float ssq = 0.f;
#pragma unroll
        for (int j = 0; j < kVecPer4; ++j) {
            const float4 v = acc[q][j];
            ssq = fmaf(v.x, v.x, ssq);
            ssq = fmaf(v.y, v.y, ssq);
            ssq = fmaf(v.z, v.z, ssq);
            ssq = fmaf(v.w, v.w, ssq);
        }
        ssq = warp_sum(ssq);
        if (lane == 0) red[q * kVecWarps + w] = ssq;
    }
    lds_barrier();
    if (tid < NQ) {
        float tot = 0.f;
#pragma unroll
        for (int wi = 0; wi < kVecWarps; ++wi) tot += red[tid * kVecWarps + wi];
        sum_sh[tid] = rsqrtf(tot / (float) kWidth + norm_eps);
    }
    lds_barrier();

#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const float scale = sum_sh[q];
        const float* nw = (q == 0) ? n0 : ((q == 1) ? n1 : n2);
        const bool fast_nw = (((uintptr_t) nw & 15u) == 0u);
        float* fo = f32_out ? (f32_out + (size_t) q * fp8_stride + (size_t) r * kWidth) : nullptr;
        const bool fast_fo = fo && (((uintptr_t) fo & 15u) == 0u);
        float amax = 0.f;
#pragma unroll
        for (int j = 0; j < kVecPer4; ++j) {
            const int c = (j * kVecThreads + tid) * 4;
            const float4 nw4 = fast_nw ? *reinterpret_cast<const float4*>(nw + c)
                                       : make_float4(nw[c], nw[c + 1], nw[c + 2], nw[c + 3]);
            const float4 v = acc[q][j];
            const float4 y = make_float4(v.x * scale * nw4.x, v.y * scale * nw4.y,
                                         v.z * scale * nw4.z, v.w * scale * nw4.w);
            acc[q][j] = y;
            if (fo) {
                if (fast_fo) {
                    *reinterpret_cast<float4*>(fo + c) = y;
                } else {
                    fo[c + 0] = y.x; fo[c + 1] = y.y; fo[c + 2] = y.z; fo[c + 3] = y.w;
                }
            }
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
        }
        amax = warp_max(amax);
        if (lane == 0) red[q * kVecWarps + w] = amax;
    }
    lds_barrier();
    if (tid < NQ) {
        float gmax = 0.f;
#pragma unroll
        for (int wi = 0; wi < kVecWarps; ++wi) gmax = fmaxf(gmax, red[tid * kVecWarps + wi]);
        x_scale[(size_t) tid * scale_stride + r] = gmax / 448.f;
        sum_sh[tid] = (gmax > 0.f) ? (448.f / gmax) : 0.f;
    }
    lds_barrier();
#if defined(__HIP_PLATFORM_AMD__)
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const float inv_d = sum_sh[q];
        uint8_t* xo = x_fp8 + (size_t) q * fp8_stride + (size_t) r * kWidth;
        const bool fast_xo = (((uintptr_t) xo & 3u) == 0u);
#pragma unroll
        for (int j = 0; j < kVecPer4; ++j) {
            const int c = (j * kVecThreads + tid) * 4;
            const float4 y = acc[q][j];
            const float x0 = fminf(fmaxf(y.x * inv_d, -448.f), 448.f);
            const float x1 = fminf(fmaxf(y.y * inv_d, -448.f), 448.f);
            const float x2 = fminf(fmaxf(y.z * inv_d, -448.f), 448.f);
            const float x3 = fminf(fmaxf(y.w * inv_d, -448.f), 448.f);
            uint32_t p = __builtin_amdgcn_cvt_pk_fp8_f32(x0, x1, 0u, false);
            p = __builtin_amdgcn_cvt_pk_fp8_f32(x2, x3, p, true);
            if (fast_xo) {
                *reinterpret_cast<uint32_t*>(xo + c) = p;
            } else {
                xo[c + 0] = static_cast<uint8_t>(p & 0xFFu);
                xo[c + 1] = static_cast<uint8_t>((p >> 8) & 0xFFu);
                xo[c + 2] = static_cast<uint8_t>((p >> 16) & 0xFFu);
                xo[c + 3] = static_cast<uint8_t>((p >> 24) & 0xFFu);
            }
        }
    }
#endif
}

__global__ void __launch_bounds__(kVecThreads) rms_norm_to_fp8_kernel(const float* __restrict__ x,
                                                                      const float* __restrict__ norm_w, float eps,
                                                                      uint8_t* __restrict__ x_fp8,
                                                                      float* __restrict__ x_scale,
                                                                      float* __restrict__ f32_out) {
    __shared__ float red[kVecWarps];
    __shared__ float scale_sh;
    const int r = blockIdx.x, tid = (int) threadIdx.x, w = tid >> 5, lane = tid & 31;
    const float* xr = x + (size_t) r * kWidth;
    const bool fast_x = (((uintptr_t) xr & 15u) == 0u);
    const bool fast_nw = (((uintptr_t) norm_w & 15u) == 0u);
    float4 v[kVecPer4];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kVecPer4; ++j) {
        const int c = (j * kVecThreads + tid) * 4;
        const float4 xv = fast_x ? *reinterpret_cast<const float4*>(xr + c)
                                 : make_float4(xr[c], xr[c + 1], xr[c + 2], xr[c + 3]);
        v[j] = xv;
        ss = fmaf(xv.x, xv.x, ss);
        ss = fmaf(xv.y, xv.y, ss);
        ss = fmaf(xv.z, xv.z, ss);
        ss = fmaf(xv.w, xv.w, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) red[w] = ss;
    lds_barrier();
    if (tid == 0) {
        float tot = 0.f;
#pragma unroll
        for (int wi = 0; wi < kVecWarps; ++wi) tot += red[wi];
        scale_sh = rsqrtf(tot / (float) kWidth + eps);
    }
    lds_barrier();
    const float scale = scale_sh;
    float* fo = f32_out ? (f32_out + (size_t) r * kWidth) : nullptr;
    const bool fast_fo = fo && (((uintptr_t) fo & 15u) == 0u);
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < kVecPer4; ++j) {
        const int c = (j * kVecThreads + tid) * 4;
        const float4 nw4 = fast_nw ? *reinterpret_cast<const float4*>(norm_w + c)
                                   : make_float4(norm_w[c], norm_w[c + 1], norm_w[c + 2], norm_w[c + 3]);
        const float4 y = make_float4(v[j].x * scale * nw4.x, v[j].y * scale * nw4.y,
                                     v[j].z * scale * nw4.z, v[j].w * scale * nw4.w);
        v[j] = y;
        if (fo) {
            if (fast_fo) {
                *reinterpret_cast<float4*>(fo + c) = y;
            } else {
                fo[c + 0] = y.x; fo[c + 1] = y.y; fo[c + 2] = y.z; fo[c + 3] = y.w;
            }
        }
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
    }
    amax = warp_max(amax);
    if (lane == 0) red[w] = amax;
    lds_barrier();
    if (tid == 0) {
        float gmax = 0.f;
#pragma unroll
        for (int wi = 0; wi < kVecWarps; ++wi) gmax = fmaxf(gmax, red[wi]);
        x_scale[r] = gmax / 448.f;
        scale_sh = (gmax > 0.f) ? (448.f / gmax) : 0.f;
    }
    lds_barrier();
    const float inv_d = scale_sh;
    uint8_t* xo = x_fp8 + (size_t) r * kWidth;
    const bool fast_xo = (((uintptr_t) xo & 3u) == 0u);
#if defined(__HIP_PLATFORM_AMD__)
#pragma unroll
    for (int j = 0; j < kVecPer4; ++j) {
        const int c = (j * kVecThreads + tid) * 4;
        const float4 y = v[j];
        const float x0 = fminf(fmaxf(y.x * inv_d, -448.f), 448.f);
        const float x1 = fminf(fmaxf(y.y * inv_d, -448.f), 448.f);
        const float x2 = fminf(fmaxf(y.z * inv_d, -448.f), 448.f);
        const float x3 = fminf(fmaxf(y.w * inv_d, -448.f), 448.f);
        uint32_t p = __builtin_amdgcn_cvt_pk_fp8_f32(x0, x1, 0u, false);
        p = __builtin_amdgcn_cvt_pk_fp8_f32(x2, x3, p, true);
        if (fast_xo) {
            *reinterpret_cast<uint32_t*>(xo + c) = p;
        } else {
            xo[c + 0] = static_cast<uint8_t>(p & 0xFFu);
            xo[c + 1] = static_cast<uint8_t>((p >> 8) & 0xFFu);
            xo[c + 2] = static_cast<uint8_t>((p >> 16) & 0xFFu);
            xo[c + 3] = static_cast<uint8_t>((p >> 24) & 0xFFu);
        }
    }
#endif
}

__global__ void __launch_bounds__(256) attn_gate_to_fp16_kernel(const float* __restrict__ attn,
                                                                  const float* __restrict__ yq, int out_dim, int proj_q,
                                                                  int off_gate, uint16_t* __restrict__ xh_out) {
    const int r = (int) blockIdx.y;
    const float* ar = attn + (size_t) r * out_dim;
    const float* gr = yq + (size_t) r * proj_q + off_gate;
    uint16_t* xr = xh_out + (size_t) r * out_dim;
    if ((out_dim & 3) == 0 && (proj_q & 3) == 0 && (off_gate & 3) == 0) {
        const int c4 = (int) blockIdx.x * 256 + (int) threadIdx.x;
        const int col = c4 << 2;
        if (col >= out_dim) return;
        const float4 va = *reinterpret_cast<const float4*>(ar + col);
        const float4 vg = *reinterpret_cast<const float4*>(gr + col);
        auto pk2 = [](float a, float b) -> uint32_t {
            using h2 = _Float16 __attribute__((ext_vector_type(2)));
            const _Float16 fa = static_cast<_Float16>(fminf(fmaxf(a, -65504.f), 65504.f));
            const _Float16 fb = static_cast<_Float16>(fminf(fmaxf(b, -65504.f), 65504.f));
            return __builtin_bit_cast(uint32_t, h2{fa, fb});
        };
        const float y0 = va.x * sigmoidf_(vg.x);
        const float y1 = va.y * sigmoidf_(vg.y);
        const float y2 = va.z * sigmoidf_(vg.z);
        const float y3 = va.w * sigmoidf_(vg.w);
        *reinterpret_cast<uint2*>(xr + col) = make_uint2(pk2(y0, y1), pk2(y2, y3));
    } else {
        const int c = (int) blockIdx.x * 256 + (int) threadIdx.x;
        if (c >= out_dim) return;
        xr[c] = f32_to_fp16_clamped(ar[c] * sigmoidf_(gr[c]));
    }
}

__global__ void __launch_bounds__(256) attn_gate_to_q8_kernel(const float* __restrict__ attn,
                                                                const float* __restrict__ yq, int out_dim, int proj_q,
                                                                int off_gate, int8_t* __restrict__ xq_out,
                                                                uint16_t* __restrict__ xd_out) {
    const int r = (int) blockIdx.y;
    const int c = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (c >= out_dim) return;
    const float y = attn[(size_t) r * out_dim + c] * sigmoidf_(yq[(size_t) r * proj_q + off_gate + c]);
    float amax = fabsf(y);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float inv_d = (amax > 0.f) ? (127.f / amax) : 0.f;
    xq_out[(size_t) r * out_dim + c] = static_cast<int8_t>(min(127, max(-127, __float2int_rn(y * inv_d))));
    if ((threadIdx.x & 31) == 0) xd_out[((size_t) r * out_dim + c) >> 5] = f32_to_fp16_clamped(amax / 127.f);
}

__global__ void __launch_bounds__(256) attn_gate_to_fp8_kernel(const float* __restrict__ attn,
                                                                 const float* __restrict__ yq, int out_dim, int proj_q,
                                                                 int off_gate, uint8_t* __restrict__ x_fp8,
                                                                 float* __restrict__ x_scale) {
    __shared__ float red[8];
    const int r = (int) blockIdx.x, tid = (int) threadIdx.x;
    const float* ar = attn + (size_t) r * out_dim;
    const float* gr = yq + (size_t) r * proj_q + off_gate;
    uint8_t* xr = x_fp8 + (size_t) r * out_dim;
    const int n4 = out_dim >> 2;
    float4 yv[3];
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int c4 = k * 256 + tid;
        if (c4 < n4) {
            const float4 va = *reinterpret_cast<const float4*>(ar + (c4 << 2));
            const float4 vg = *reinterpret_cast<const float4*>(gr + (c4 << 2));
            const float y0 = va.x * fast_sigmoidf(vg.x);
            const float y1 = va.y * fast_sigmoidf(vg.y);
            const float y2 = va.z * fast_sigmoidf(vg.z);
            const float y3 = va.w * fast_sigmoidf(vg.w);
            yv[k] = make_float4(y0, y1, y2, y3);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
        }
    }
    const float gmax = block_max_t_lds<256>(amax, red);
    const float inv_d = (gmax > 0.f) ? (448.f / gmax) : 0.f;
    if (tid == 0) x_scale[r] = gmax / 448.f;
#if defined(__HIP_PLATFORM_AMD__)
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int c4 = k * 256 + tid;
        if (c4 < n4) {
            const float4 v = yv[k];
            const float x0 = fminf(fmaxf(v.x * inv_d, -448.f), 448.f);
            const float x1 = fminf(fmaxf(v.y * inv_d, -448.f), 448.f);
            const float x2 = fminf(fmaxf(v.z * inv_d, -448.f), 448.f);
            const float x3 = fminf(fmaxf(v.w * inv_d, -448.f), 448.f);
            uint32_t p = __builtin_amdgcn_cvt_pk_fp8_f32(x0, x1, 0u, false);
            p = __builtin_amdgcn_cvt_pk_fp8_f32(x2, x3, p, true);
            *reinterpret_cast<uint32_t*>(xr + (c4 << 2)) = p;
        }
    }
#endif
}

__global__ void __launch_bounds__(256) attn_gate_to_fp8_generic_kernel(const float* __restrict__ attn,
                                                                         const float* __restrict__ yq, int out_dim,
                                                                         int proj_q, int off_gate,
                                                                         uint8_t* __restrict__ x_fp8,
                                                                         float* __restrict__ x_scale) {
    __shared__ float red[8];
    const int r = (int) blockIdx.x, tid = (int) threadIdx.x;
    const float* ar = attn + (size_t) r * out_dim;
    const float* gr = yq + (size_t) r * proj_q + off_gate;
    uint8_t* xr = x_fp8 + (size_t) r * out_dim;
    float amax = 0.0f;
    for (int c = tid; c < out_dim; c += 256) amax = fmaxf(amax, fabsf(ar[c] * fast_sigmoidf(gr[c])));
    const float gmax = block_max_t_lds<256>(amax, red);
    const float inv_d = (gmax > 0.f) ? (448.f / gmax) : 0.f;
    if (tid == 0) x_scale[r] = gmax / 448.f;
#if defined(__HIP_PLATFORM_AMD__)
    for (int c = tid; c < out_dim; c += 256) {
        const float yc = fminf(fmaxf(ar[c] * fast_sigmoidf(gr[c]) * inv_d, -448.f), 448.f);
        xr[c] = static_cast<uint8_t>(__builtin_amdgcn_cvt_pk_fp8_f32(yc, 0.f, 0u, false) & 0xFFu);
    }
#endif
}

__device__ __forceinline__ float fast_tanhf(float x) {
    const float ax = fabsf(x);
    const float x2 = x * x;
    const float t_small = x * fmaf(-x2, fmaf(-x2, 2.0f / 15.0f, 1.0f / 3.0f), 1.0f);
    const float xc = fminf(ax, 9.0f);
    const float e = __expf(-2.0f * xc);
#if defined(__HIP_PLATFORM_AMD__)
    const float t_large = copysignf((1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e), x);
#else
    const float t_large = copysignf(__fdividef(1.0f - e, 1.0f + e), x);
#endif
    return (ax < 0.125f) ? t_small : t_large;
}

__device__ __forceinline__ int ctrl_swz8(int row, int k8) {
    return (k8 ^ (row & 7)) << 3;
}

__device__ __forceinline__ int ctrl_swz4(int row, int k4) {
    return (k4 ^ (row & 3)) << 3;
}

__device__ __forceinline__ float4 ctrl_load_f4(const float* p, bool fast_p) {
    if (fast_p) return *reinterpret_cast<const float4*>(p);
    return make_float4(p[0], p[1], p[2], p[3]);
}

__device__ __forceinline__ uint4 ctrl_load_w4(const uint16_t* p, bool fast_w) {
    if (fast_w) return *reinterpret_cast<const uint4*>(p);
    auto pack2 = [&](int off) { return static_cast<uint32_t>(p[off]) | (static_cast<uint32_t>(p[off + 1]) << 16); };
    return make_uint4(pack2(0), pack2(2), pack2(4), pack2(6));
}

__device__ __forceinline__ uint4 ctrl_mask_u4(bool ok, uint4 v) {
    return make_uint4(ok ? v.x : 0u, ok ? v.y : 0u, ok ? v.z : 0u, ok ? v.w : 0u);
}

__device__ __forceinline__ uint2 ctrl_pack_bf16x4(float a, float b, float c, float d) {
    return make_uint2(
        static_cast<uint32_t>(bk::bf16_from_f32(a)) | (static_cast<uint32_t>(bk::bf16_from_f32(b)) << 16),
        static_cast<uint32_t>(bk::bf16_from_f32(c)) | (static_cast<uint32_t>(bk::bf16_from_f32(d)) << 16));
}

__global__ void __launch_bounds__(256, 2) ctrl_down_pair_wmma_kernel(const float* __restrict__ dest,
                                                                      const float* __restrict__ msg,
                                                                      const float* __restrict__ inv_d,
                                                                      const float* __restrict__ inv_m,
                                                                      const uint16_t* __restrict__ down_w,
                                                                      float* __restrict__ hid, int rows, int rank) {
    if (rows <= 0 || rank <= 0) return;
    using bf16x8_t = short __attribute__((ext_vector_type(8)));
    using f32x8_t = float __attribute__((ext_vector_type(8)));
    constexpr int BM = 32, BN = 64, BK = 64;
    static_assert(kWidth % BK == 0 && kWidth >= BK, "kWidth must be a multiple of 64");
    constexpr int kHalfSteps = kWidth / BK;
    constexpr int kTotalSteps = 2 * kHalfSteps;

    __shared__ __align__(16) uint16_t x_hi[2][BM][BK], w[2][BN][BK];
    __shared__ float sm_inv[2][BM];

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int wm = warp >> 2, wn = warp & 3;
    const int t0 = (int) blockIdx.x * BM, n0 = (int) blockIdx.y * BN;

    if (tid < BM) {
        const int gr = t0 + tid;
        sm_inv[0][tid] = gr < rows ? inv_d[gr] : 0.f;
        sm_inv[1][tid] = gr < rows ? inv_m[gr] : 0.f;
    }
    lds_barrier();

    const bool fast_d = (((uintptr_t) dest & 15u) == 0u);
    const bool fast_m = (((uintptr_t) msg & 15u) == 0u);
    const bool fast_w = (((uintptr_t) down_w & 15u) == 0u);
    const int64_t wk_stride = (int64_t) 2 * kWidth;

    const int rx0 = tid >> 4, colx0 = (tid & 15) << 2;
    const int rx1 = (256 + tid) >> 4, colx1 = ((256 + tid) & 15) << 2;
    const int sx0 = ctrl_swz8(rx0, colx0 >> 3) + (colx0 & 4);
    const int sx1 = ctrl_swz8(rx1, colx1 >> 3) + (colx1 & 4);
    const int rw0 = tid >> 3, kw0 = tid & 7, colw0 = kw0 << 3;
    const int rw1 = (256 + tid) >> 3, kw1 = (256 + tid) & 7, colw1 = kw1 << 3;
    const int sw0 = ctrl_swz8(rw0, kw0), sw1 = ctrl_swz8(rw1, kw1);

    const bool rx0_ok = (t0 + rx0) < rows, rx1_ok = (t0 + rx1) < rows;
    const bool rw0_ok = (n0 + rw0) < rank, rw1_ok = (n0 + rw1) < rank;
    const size_t rx0_off = (size_t) min(t0 + rx0, rows - 1) * kWidth;
    const size_t rx1_off = (size_t) min(t0 + rx1, rows - 1) * kWidth;
    const size_t rw0_off = (size_t) min(n0 + rw0, rank - 1) * wk_stride;
    const size_t rw1_off = (size_t) min(n0 + rw1, rank - 1) * wk_stride;

    auto pack_and_stage = [&](int st, int which, float4 x0, float4 x1, uint4 w0, uint4 w1) {
        const float sc0 = sm_inv[which][rx0];
        const float sc1 = sm_inv[which][rx1];
        uint2 h0 = make_uint2(0u, 0u), h1 = make_uint2(0u, 0u);
        if (rx0_ok) h0 = ctrl_pack_bf16x4(x0.x * sc0, x0.y * sc0, x0.z * sc0, x0.w * sc0);
        if (rx1_ok) h1 = ctrl_pack_bf16x4(x1.x * sc1, x1.y * sc1, x1.z * sc1, x1.w * sc1);
        *reinterpret_cast<uint2*>(&x_hi[st][rx0][sx0]) = h0;
        *reinterpret_cast<uint2*>(&x_hi[st][rx1][sx1]) = h1;
        *reinterpret_cast<uint4*>(&w[st][rw0][sw0]) = ctrl_mask_u4(rw0_ok, w0);
        *reinterpret_cast<uint4*>(&w[st][rw1][sw1]) = ctrl_mask_u4(rw1_ok, w1);
    };

    {
        const float4 x0 = ctrl_load_f4(dest + rx0_off + colx0, fast_d);
        const float4 x1 = ctrl_load_f4(dest + rx1_off + colx1, fast_d);
        const uint4 w0 = ctrl_load_w4(down_w + rw0_off + colw0, fast_w);
        const uint4 w1 = ctrl_load_w4(down_w + rw1_off + colw1, fast_w);
        pack_and_stage(0, 0, x0, x1, w0, w1);
    }
    lds_barrier();

    f32x8_t acc{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int rxm = wm * 16 + l16;
    const int rwn = wn * 16 + l16;
    auto run_wmma = [&](int cur) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k8 = ks * 2 + hi_l;
            const bf16x8_t af = __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(&x_hi[cur][rxm][ctrl_swz8(rxm, k8)]));
            const bf16x8_t bf = __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(&w[cur][rwn][ctrl_swz8(rwn, k8)]));
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, acc);
        }
    };

#pragma unroll 1
    for (int step = 0; step < kHalfSteps - 1; ++step) {
        const int cur = step & 1;
        const int64_t n_off = (int64_t) (step + 1) * BK;
        const float4 nx0 = ctrl_load_f4(dest + rx0_off + n_off + colx0, fast_d);
        const float4 nx1 = ctrl_load_f4(dest + rx1_off + n_off + colx1, fast_d);
        const uint4 nw0 = ctrl_load_w4(down_w + rw0_off + n_off + colw0, fast_w);
        const uint4 nw1 = ctrl_load_w4(down_w + rw1_off + n_off + colw1, fast_w);
        __builtin_amdgcn_sched_barrier(0);
        run_wmma(cur);
        pack_and_stage(cur ^ 1, 0, nx0, nx1, nw0, nw1);
        lds_barrier();
    }

    {
        constexpr int kTransCur = (kHalfSteps - 1) & 1;
        constexpr int64_t wk_off = (int64_t) kHalfSteps * BK;
        const float4 nx0 = ctrl_load_f4(msg + rx0_off + colx0, fast_m);
        const float4 nx1 = ctrl_load_f4(msg + rx1_off + colx1, fast_m);
        const uint4 nw0 = ctrl_load_w4(down_w + rw0_off + wk_off + colw0, fast_w);
        const uint4 nw1 = ctrl_load_w4(down_w + rw1_off + wk_off + colw1, fast_w);
        __builtin_amdgcn_sched_barrier(0);
        run_wmma(kTransCur);
        pack_and_stage(kTransCur ^ 1, 1, nx0, nx1, nw0, nw1);
        lds_barrier();
    }

#pragma unroll 1
    for (int step = kHalfSteps; step < kTotalSteps; ++step) {
        const int cur = step & 1;
        const bool has_next = __builtin_amdgcn_readfirstlane((step + 1) < kTotalSteps) != 0;
        float4 nx0, nx1;
        uint4 nw0, nw1;
        if (has_next) {
            const int64_t ks_off = (int64_t) (step + 1 - kHalfSteps) * BK;
            const int64_t wk_off = (int64_t) (step + 1) * BK;
            nx0 = ctrl_load_f4(msg + rx0_off + ks_off + colx0, fast_m);
            nx1 = ctrl_load_f4(msg + rx1_off + ks_off + colx1, fast_m);
            nw0 = ctrl_load_w4(down_w + rw0_off + wk_off + colw0, fast_w);
            nw1 = ctrl_load_w4(down_w + rw1_off + wk_off + colw1, fast_w);
            __builtin_amdgcn_sched_barrier(0);
        }
        run_wmma(cur);
        if (has_next) {
            pack_and_stage(cur ^ 1, 1, nx0, nx1, nw0, nw1);
            lds_barrier();
        }
    }

    const int gn = n0 + wn * 16 + l16;
    if (gn < rank) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int gm = t0 + wm * 16 + hi_l * 8 + e;
            if (gm < rows) hid[(size_t) gm * rank + gn] = acc[e];
        }
    }
}

__global__ void __launch_bounds__(256, 2) ctrl_up_blend_kernel(const float* __restrict__ hid,
                                                                const uint16_t* __restrict__ gf_w,
                                                                const float* __restrict__ dest,
                                                                const float* __restrict__ msg, float* __restrict__ out,
                                                                int rows, int rank) {
    using bf16x8_t = short __attribute__((ext_vector_type(8)));
    using f32x8_t = float __attribute__((ext_vector_type(8)));
    constexpr int BM = 64, BC = 64, BK = 64;
    __shared__ __align__(16) uint16_t sX_hi[BM][BK], sWg[BC][BK], sWf[BC][BK];

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int wm = warp >> 1, wn = warp & 1;
    const int t0 = (int) blockIdx.x * BM, c0 = (int) blockIdx.y * BC;
    const bool fast_x = (((uintptr_t) hid & 15u) == 0u) && ((rank & 3) == 0);
    const bool fast_w = (((uintptr_t) gf_w & 15u) == 0u) && ((rank & 7) == 0);

    f32x8_t acc_g0{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32x8_t acc_g1{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32x8_t acc_f0{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32x8_t acc_f1{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int k0 = 0; k0 < rank; k0 += BK) {
#pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            const int idx4 = c * 256 + tid;
            const int r = idx4 >> 4, col4 = (idx4 & 15) << 2;
            const int gr = t0 + r, gk = k0 + col4;
            float xv[4] = {0.f, 0.f, 0.f, 0.f};
            if (fast_x && gr < rows && gk + 4 <= rank) {
                const float4 v4 = *reinterpret_cast<const float4*>(hid + (size_t) gr * rank + gk);
                xv[0] = v4.x;
                xv[1] = v4.y;
                xv[2] = v4.z;
                xv[3] = v4.w;
            } else if (gr < rows && gk < rank) {
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    if (gk + q < rank) xv[q] = hid[(size_t) gr * rank + gk + q];
            }
            uint16_t hq[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                hq[q] = bk::bf16_from_f32(xv[q]);
            }
            const int scol = ctrl_swz8(r, col4 >> 3) + (col4 & 4);
            *reinterpret_cast<uint2*>(&sX_hi[r][scol]) = *reinterpret_cast<const uint2*>(hq);
        }
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int idx8 = c * 256 + tid;
            const int r = idx8 >> 3, k8 = idx8 & 7, col8 = k8 << 3;
            const int gc = c0 + r, gk = k0 + col8;
            uint4 wg = make_uint4(0u, 0u, 0u, 0u);
            uint4 wf = make_uint4(0u, 0u, 0u, 0u);
            if (fast_w && gc < kWidth && gk + 8 <= rank) {
                wg = *reinterpret_cast<const uint4*>(gf_w + (size_t) gc * rank + gk);
                wf = *reinterpret_cast<const uint4*>(gf_w + (size_t) (kWidth + gc) * rank + gk);
            } else if (gc < kWidth && gk < rank) {
                uint16_t wtg[8] = {}, wtf[8] = {};
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    if (gk + q < rank) {
                        wtg[q] = gf_w[(size_t) gc * rank + gk + q];
                        wtf[q] = gf_w[(size_t) (kWidth + gc) * rank + gk + q];
                    }
                }
                wg = *reinterpret_cast<const uint4*>(wtg);
                wf = *reinterpret_cast<const uint4*>(wtf);
            }
            const int scol = ctrl_swz8(r, k8);
            *reinterpret_cast<uint4*>(&sWg[r][scol]) = wg;
            *reinterpret_cast<uint4*>(&sWf[r][scol]) = wf;
        }
        __syncthreads();
        const int rowX = wm * 16 + l16, rowW0 = wn * 32 + l16, rowW1 = rowW0 + 16;
#pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            const int k8 = ks * 2 + hi_l;
            const bf16x8_t af_hi = __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(&sX_hi[rowX][ctrl_swz8(rowX, k8)]));
            {
                const bf16x8_t bg0 = __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(&sWg[rowW0][ctrl_swz8(rowW0, k8)]));
                const bf16x8_t bf0 = __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(&sWf[rowW0][ctrl_swz8(rowW0, k8)]));
                acc_g0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af_hi, bg0, acc_g0);
                acc_f0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af_hi, bf0, acc_f0);
            }
            {
                const bf16x8_t bg1 = __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(&sWg[rowW1][ctrl_swz8(rowW1, k8)]));
                const bf16x8_t bf1 = __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(&sWf[rowW1][ctrl_swz8(rowW1, k8)]));
                acc_g1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af_hi, bg1, acc_g1);
                acc_f1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af_hi, bf1, acc_f1);
            }
        }
        __syncthreads();
    }

    const int gc0 = c0 + wn * 32 + l16, gc1 = gc0 + 16;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int gm = t0 + wm * 16 + hi_l * 8 + e;
        if (gm < rows) {
            if (gc0 < kWidth) {
                const size_t idx = (size_t) gm * kWidth + gc0;
                const float g = fast_tanhf(acc_g0[e]);
                const float f = fast_tanhf(acc_f0[e]);
                out[idx] = (1.f - f) * dest[idx] + g * msg[idx];
            }
            if (gc1 < kWidth) {
                const size_t idx = (size_t) gm * kWidth + gc1;
                const float g = fast_tanhf(acc_g1[e]);
                const float f = fast_tanhf(acc_f1[e]);
                out[idx] = (1.f - f) * dest[idx] + g * msg[idx];
            }
        }
    }
}

template <bool Ep2>
__global__ void __launch_bounds__(192)
moe_combine_fp16_kernel(const uint16_t* __restrict__ out_fp16, const float* __restrict__ w,
                        const int32_t* __restrict__ ids, int k, int rank,
                        const uint32_t* __restrict__ owner_mask, float* __restrict__ y) {
    __shared__ float sh_w[16];
    __shared__ uint8_t sh_mine[16];
    const int tid = (int) threadIdx.x;
    const int r = (int) blockIdx.x;
    if (tid < k && tid < 16) {
        if constexpr (Ep2) {
            const int32_t eid = ids[r * k + tid];
            const bool mine = (eid >= 0) &&
                              (owner_mask ? (((owner_mask[eid >> 5] >> (eid & 31u)) & 1u) == (uint32_t) rank)
                                          : ((eid & 1) == rank));
            const float ws = w[r * k + tid];
            sh_mine[tid] = (mine && ws != 0.f) ? 1u : 0u;
            sh_w[tid] = (mine && ws != 0.f) ? ws : 0.f;
        } else {
            const float ws = w[r * k + tid];
            sh_mine[tid] = (ws != 0.f) ? 1u : 0u;
            sh_w[tid] = ws;
        }
    }
    lds_barrier();

    float4 acc[3] = {make_float4(0.f, 0.f, 0.f, 0.f),
                     make_float4(0.f, 0.f, 0.f, 0.f),
                     make_float4(0.f, 0.f, 0.f, 0.f)};
    using h2 = _Float16 __attribute__((ext_vector_type(2)));
    if (k == 8) {
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (sh_mine[s]) {
                const float ws = sh_w[s];
                const uint16_t* row_s = out_fp16 + ((size_t) r * 8 + s) * kWidth;
#pragma unroll
                for (int j = 0; j < 3; ++j) {
                    const int c0 = (j * 192 + tid) * 4;
                    const uint2 raw = *reinterpret_cast<const uint2*>(row_s + c0);
                    const h2 h0 = __builtin_bit_cast(h2, raw.x);
                    const h2 h1 = __builtin_bit_cast(h2, raw.y);
                    acc[j].x = fmaf(ws, static_cast<float>(h0[0]), acc[j].x);
                    acc[j].y = fmaf(ws, static_cast<float>(h0[1]), acc[j].y);
                    acc[j].z = fmaf(ws, static_cast<float>(h1[0]), acc[j].z);
                    acc[j].w = fmaf(ws, static_cast<float>(h1[1]), acc[j].w);
                }
            }
        }
    } else {
        for (int s = 0; s < k; ++s) {
            if (!Ep2 || sh_mine[s]) {
                const float ws = sh_w[s];
                const uint16_t* row_s = out_fp16 + ((size_t) r * k + s) * kWidth;
#pragma unroll
                for (int j = 0; j < 3; ++j) {
                    const int c0 = (j * 192 + tid) * 4;
                    const uint2 raw = *reinterpret_cast<const uint2*>(row_s + c0);
                    const h2 h0 = __builtin_bit_cast(h2, raw.x);
                    const h2 h1 = __builtin_bit_cast(h2, raw.y);
                    acc[j].x = fmaf(ws, static_cast<float>(h0[0]), acc[j].x);
                    acc[j].y = fmaf(ws, static_cast<float>(h0[1]), acc[j].y);
                    acc[j].z = fmaf(ws, static_cast<float>(h1[0]), acc[j].z);
                    acc[j].w = fmaf(ws, static_cast<float>(h1[1]), acc[j].w);
                }
            }
        }
    }
    float* yr = y + (size_t) r * kWidth;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int c0 = (j * 192 + tid) * 4;
        *reinterpret_cast<float4*>(yr + c0) = acc[j];
    }
}

__global__ void __launch_bounds__(192)
msg_mix_weights_s3_kernel(const float* __restrict__ s0, const float* __restrict__ s1,
                          const float* __restrict__ queries, float eps,
                          float* __restrict__ w_out, int64_t w_stride,
                          float* __restrict__ inv_out, int64_t inv_stride,
                          float* __restrict__ msg3_out) {
    constexpr int kMsgThreads = 192;
    constexpr int kMsgWarps = kMsgThreads / 32;
    constexpr int kVecPerThread = (kWidth / 4) / kMsgThreads;  // 3
    static_assert(kWidth % (4 * kMsgThreads) == 0, "kWidth splits into 192 float4s evenly");
    __shared__ float red[11 * kMsgWarps];
    __shared__ float sh_w3[2];
    const int r = blockIdx.x, tid = threadIdx.x;
    const float* p0 = s0 + (size_t) r * kWidth;
    const float* p1 = s1 + (size_t) r * kWidth;
    float* dst3 = msg3_out + (size_t) r * kWidth;
    const bool aligned4 = (((uintptr_t) s0 | (uintptr_t) s1 | (uintptr_t) queries | (uintptr_t) msg3_out) & 15u) == 0u;

    float4 a[kVecPerThread], b[kVecPerThread];
    float part[11];
#pragma unroll
    for (int i = 0; i < 11; ++i) part[i] = 0.f;
#pragma unroll
    for (int j = 0; j < kVecPerThread; ++j) {
        const int c = (tid + j * kMsgThreads) << 2;
        const float4 va = aligned4 ? *reinterpret_cast<const float4*>(p0 + c)
                                   : make_float4(p0[c], p0[c + 1], p0[c + 2], p0[c + 3]);
        const float4 vb = aligned4 ? *reinterpret_cast<const float4*>(p1 + c)
                                   : make_float4(p1[c], p1[c + 1], p1[c + 2], p1[c + 3]);
        a[j] = va;
        b[j] = vb;
        part[0] = fmaf(va.x, va.x, fmaf(va.y, va.y, fmaf(va.z, va.z, fmaf(va.w, va.w, part[0]))));
        part[1] = fmaf(vb.x, vb.x, fmaf(vb.y, vb.y, fmaf(vb.z, vb.z, fmaf(vb.w, vb.w, part[1]))));
        part[2] = fmaf(va.x, vb.x, fmaf(va.y, vb.y, fmaf(va.z, vb.z, fmaf(va.w, vb.w, part[2]))));
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float* qp = queries + (size_t) q * kWidth + c;
            const float4 qv = aligned4 ? *reinterpret_cast<const float4*>(qp)
                                       : make_float4(qp[0], qp[1], qp[2], qp[3]);
            part[3 + 2 * q] = fmaf(qv.x, va.x, fmaf(qv.y, va.y, fmaf(qv.z, va.z, fmaf(qv.w, va.w, part[3 + 2 * q]))));
            part[4 + 2 * q] = fmaf(qv.x, vb.x, fmaf(qv.y, vb.y, fmaf(qv.z, vb.z, fmaf(qv.w, vb.w, part[4 + 2 * q]))));
        }
    }
    block_sums_lds<11, kMsgThreads>(part, red);
    if (tid < 4) {
        const int q = tid;
        const float ss0 = part[0], ss1 = part[1], d01 = part[2];
        const float inv0 = rsqrtf(ss0 / (float) kWidth + eps);
        const float inv1 = rsqrtf(ss1 / (float) kWidth + eps);
        const float scale = rsqrtf((float) kWidth);
        const float sc0 = part[3 + 2 * q] * inv0 * scale;
        const float sc1 = part[4 + 2 * q] * inv1 * scale;
        const float m = fmaxf(sc0, sc1);
        const float e0 = expf(sc0 - m);
        const float e1 = expf(sc1 - m);
        const float den = e0 + e1;
        const float w0 = (e0 / den) * inv0;
        const float w1 = (e1 / den) * inv1;
        const float ssq = fmaxf(w0 * w0 * ss0 + 2.0f * w0 * w1 * d01 + w1 * w1 * ss1, 0.f);
        w_out[(size_t) q * w_stride + r] = w0;
        w_out[(size_t) (4 + q) * w_stride + r] = w1;
        inv_out[(size_t) q * inv_stride + r] = rsqrtf(ssq / (float) kWidth + 1e-6f);
        if (q == 3) {
            sh_w3[0] = w0;
            sh_w3[1] = w1;
        }
    }
    lds_barrier();
    const float w0_3 = sh_w3[0], w1_3 = sh_w3[1];
#pragma unroll
    for (int j = 0; j < kVecPerThread; ++j) {
        const int c = (tid + j * kMsgThreads) << 2;
        const float4 out4 = make_float4(
            fmaf(w0_3, a[j].x, w1_3 * b[j].x), fmaf(w0_3, a[j].y, w1_3 * b[j].y),
            fmaf(w0_3, a[j].z, w1_3 * b[j].z), fmaf(w0_3, a[j].w, w1_3 * b[j].w));
        if (aligned4) {
            *reinterpret_cast<float4*>(dst3 + c) = out4;
        } else {
            dst3[c + 0] = out4.x; dst3[c + 1] = out4.y; dst3[c + 2] = out4.z; dst3[c + 3] = out4.w;
        }
    }
}

template <bool SameDest>
__global__ void __launch_bounds__(256, 2)
ctrl_down_3stream_wmma_kernel(const float* __restrict__ dest0, const float* __restrict__ dest1,
                              const float* __restrict__ dest2, const float* __restrict__ bank0,
                              const float* __restrict__ bank1, const float* __restrict__ inv_d, int64_t inv_d_stride,
                              const float* __restrict__ w_msg, int64_t w_stride, const float* __restrict__ inv_m,
                              int64_t inv_m_stride, const uint16_t* __restrict__ down_w0,
                              const uint16_t* __restrict__ down_w1, const uint16_t* __restrict__ down_w2,
                              float* __restrict__ hid_out, int64_t hid_stride, int rows, int rank) {
    if (rows <= 0 || rank <= 0) return;
    using bf16x8_t = short __attribute__((ext_vector_type(8)));
    using f32x8_t = float __attribute__((ext_vector_type(8)));
    constexpr int BM = 32, BN = 64, BK = 64;
    static_assert(kWidth % BK == 0, "kWidth must be a multiple of 64");
    constexpr int kHalfSteps = kWidth / BK;
    constexpr int kTotalSteps = 2 * kHalfSteps;

    __shared__ __align__(16) uint16_t x_hi[2][BM][BK], w[2][BN][BK];
    __shared__ float sm_inv_d[BM], sm_w0[BM], sm_w1[BM], sm_inv_m[BM];

    const int j = (int) blockIdx.x;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int wm = warp >> 2, wn = warp & 3;
    const int t0 = (int) blockIdx.y * BM, n0 = (int) blockIdx.z * BN;

    const float* dest = SameDest ? dest0 : ((j == 0) ? dest0 : ((j == 1) ? dest1 : dest2));
    const float* inv_d_p = SameDest ? inv_d : (inv_d + (size_t) j * inv_d_stride);
    const uint16_t* dw = (j == 0) ? down_w0 : ((j == 1) ? down_w1 : down_w2);
    float* ho = hid_out + (size_t) j * hid_stride;

    if (tid < BM) {
        const int gr = t0 + tid;
        sm_inv_d[tid] = gr < rows ? inv_d_p[gr] : 0.f;
        sm_w0[tid] = gr < rows ? w_msg[(size_t) j * w_stride + gr] : 0.f;
        sm_w1[tid] = gr < rows ? w_msg[(size_t) (4 + j) * w_stride + gr] : 0.f;
        sm_inv_m[tid] = gr < rows ? inv_m[(size_t) j * inv_m_stride + gr] : 0.f;
    }
    lds_barrier();

    const bool fast_dest = (((uintptr_t) dest & 15u) == 0u);
    const bool fast_b0 = (((uintptr_t) bank0 & 15u) == 0u);
    const bool fast_b1 = (((uintptr_t) bank1 & 15u) == 0u);
    const bool fast_w = (((uintptr_t) dw & 15u) == 0u);
    const int64_t wk_stride = (int64_t) 2 * kWidth;

    const int rx0 = tid >> 4, colx0 = (tid & 15) << 2;
    const int rx1 = (256 + tid) >> 4, colx1 = ((256 + tid) & 15) << 2;
    const int sx0 = ctrl_swz8(rx0, colx0 >> 3) + (colx0 & 4);
    const int sx1 = ctrl_swz8(rx1, colx1 >> 3) + (colx1 & 4);
    const int rw0 = tid >> 3, kw0 = tid & 7, colw0 = kw0 << 3;
    const int rw1 = (256 + tid) >> 3, kw1 = (256 + tid) & 7, colw1 = kw1 << 3;
    const int sw0 = ctrl_swz8(rw0, kw0), sw1 = ctrl_swz8(rw1, kw1);

    const bool rx0_ok = (t0 + rx0) < rows, rx1_ok = (t0 + rx1) < rows;
    const bool rw0_ok = (n0 + rw0) < rank, rw1_ok = (n0 + rw1) < rank;
    const size_t rx0_off = (size_t) min(t0 + rx0, rows - 1) * kWidth;
    const size_t rx1_off = (size_t) min(t0 + rx1, rows - 1) * kWidth;
    const size_t rw0_off = (size_t) min(n0 + rw0, rank - 1) * wk_stride;
    const size_t rw1_off = (size_t) min(n0 + rw1, rank - 1) * wk_stride;

    auto pack_dest_and_stage = [&](int st, float4 x0, float4 x1, uint4 w0, uint4 w1) {
        uint2 h0 = make_uint2(0u, 0u), h1 = make_uint2(0u, 0u);
        if (rx0_ok) {
            const float sc = sm_inv_d[rx0];
            h0 = ctrl_pack_bf16x4(x0.x * sc, x0.y * sc, x0.z * sc, x0.w * sc);
        }
        if (rx1_ok) {
            const float sc = sm_inv_d[rx1];
            h1 = ctrl_pack_bf16x4(x1.x * sc, x1.y * sc, x1.z * sc, x1.w * sc);
        }
        *reinterpret_cast<uint2*>(&x_hi[st][rx0][sx0]) = h0;
        *reinterpret_cast<uint2*>(&x_hi[st][rx1][sx1]) = h1;
        *reinterpret_cast<uint4*>(&w[st][rw0][sw0]) = ctrl_mask_u4(rw0_ok, w0);
        *reinterpret_cast<uint4*>(&w[st][rw1][sw1]) = ctrl_mask_u4(rw1_ok, w1);
    };

    auto pack_msg_and_stage = [&](int st, float4 x0, float4 x1, float4 b0, float4 b1, uint4 w0, uint4 w1) {
        uint2 h0 = make_uint2(0u, 0u), h1 = make_uint2(0u, 0u);
        if (rx0_ok) {
            const float cw0 = sm_w0[rx0], cw1 = sm_w1[rx0], sc = sm_inv_m[rx0];
            h0 = ctrl_pack_bf16x4(fmaf(cw0, x0.x, cw1 * b0.x) * sc,
                                  fmaf(cw0, x0.y, cw1 * b0.y) * sc,
                                  fmaf(cw0, x0.z, cw1 * b0.z) * sc,
                                  fmaf(cw0, x0.w, cw1 * b0.w) * sc);
        }
        if (rx1_ok) {
            const float cw0 = sm_w0[rx1], cw1 = sm_w1[rx1], sc = sm_inv_m[rx1];
            h1 = ctrl_pack_bf16x4(fmaf(cw0, x1.x, cw1 * b1.x) * sc,
                                  fmaf(cw0, x1.y, cw1 * b1.y) * sc,
                                  fmaf(cw0, x1.z, cw1 * b1.z) * sc,
                                  fmaf(cw0, x1.w, cw1 * b1.w) * sc);
        }
        *reinterpret_cast<uint2*>(&x_hi[st][rx0][sx0]) = h0;
        *reinterpret_cast<uint2*>(&x_hi[st][rx1][sx1]) = h1;
        *reinterpret_cast<uint4*>(&w[st][rw0][sw0]) = ctrl_mask_u4(rw0_ok, w0);
        *reinterpret_cast<uint4*>(&w[st][rw1][sw1]) = ctrl_mask_u4(rw1_ok, w1);
    };

    {
        const float4 x0 = ctrl_load_f4(dest + rx0_off + colx0, fast_dest);
        const float4 x1 = ctrl_load_f4(dest + rx1_off + colx1, fast_dest);
        const uint4 w0 = ctrl_load_w4(dw + rw0_off + colw0, fast_w);
        const uint4 w1 = ctrl_load_w4(dw + rw1_off + colw1, fast_w);
        pack_dest_and_stage(0, x0, x1, w0, w1);
    }
    lds_barrier();

    f32x8_t acc{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int rxm = wm * 16 + l16;
    const int rwn = wn * 16 + l16;
    auto run_wmma = [&](int cur) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k8 = ks * 2 + hi_l;
            const bf16x8_t af = __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(&x_hi[cur][rxm][ctrl_swz8(rxm, k8)]));
            const bf16x8_t bf = __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(&w[cur][rwn][ctrl_swz8(rwn, k8)]));
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, acc);
        }
    };

#pragma unroll 1
    for (int step = 0; step < kHalfSteps - 1; ++step) {
        const int cur = step & 1;
        const int64_t n_off = (int64_t) (step + 1) * BK;
        const float4 nx0 = ctrl_load_f4(dest + rx0_off + n_off + colx0, fast_dest);
        const float4 nx1 = ctrl_load_f4(dest + rx1_off + n_off + colx1, fast_dest);
        const uint4 nw0 = ctrl_load_w4(dw + rw0_off + n_off + colw0, fast_w);
        const uint4 nw1 = ctrl_load_w4(dw + rw1_off + n_off + colw1, fast_w);
        __builtin_amdgcn_sched_barrier(0);
        run_wmma(cur);
        pack_dest_and_stage(cur ^ 1, nx0, nx1, nw0, nw1);
        lds_barrier();
    }

    {
        constexpr int kTransCur = (kHalfSteps - 1) & 1;
        constexpr int64_t wk_off = (int64_t) kHalfSteps * BK;
        const float4 nx0 = ctrl_load_f4(bank0 + rx0_off + colx0, fast_b0);
        const float4 nx1 = ctrl_load_f4(bank0 + rx1_off + colx1, fast_b0);
        const float4 nb0 = ctrl_load_f4(bank1 + rx0_off + colx0, fast_b1);
        const float4 nb1 = ctrl_load_f4(bank1 + rx1_off + colx1, fast_b1);
        const uint4 nw0 = ctrl_load_w4(dw + rw0_off + wk_off + colw0, fast_w);
        const uint4 nw1 = ctrl_load_w4(dw + rw1_off + wk_off + colw1, fast_w);
        __builtin_amdgcn_sched_barrier(0);
        run_wmma(kTransCur);
        pack_msg_and_stage(kTransCur ^ 1, nx0, nx1, nb0, nb1, nw0, nw1);
        lds_barrier();
    }

#pragma unroll 1
    for (int step = kHalfSteps; step < kTotalSteps; ++step) {
        const int cur = step & 1;
        const bool has_next = __builtin_amdgcn_readfirstlane((step + 1) < kTotalSteps) != 0;
        float4 nx0, nx1, nb0, nb1;
        uint4 nw0, nw1;
        if (has_next) {
            const int64_t ks_off = (int64_t) (step + 1 - kHalfSteps) * BK;
            const int64_t wk_off = (int64_t) (step + 1) * BK;
            nx0 = ctrl_load_f4(bank0 + rx0_off + ks_off + colx0, fast_b0);
            nx1 = ctrl_load_f4(bank0 + rx1_off + ks_off + colx1, fast_b0);
            nb0 = ctrl_load_f4(bank1 + rx0_off + ks_off + colx0, fast_b1);
            nb1 = ctrl_load_f4(bank1 + rx1_off + ks_off + colx1, fast_b1);
            nw0 = ctrl_load_w4(dw + rw0_off + wk_off + colw0, fast_w);
            nw1 = ctrl_load_w4(dw + rw1_off + wk_off + colw1, fast_w);
            __builtin_amdgcn_sched_barrier(0);
        }
        run_wmma(cur);
        if (has_next) {
            pack_msg_and_stage(cur ^ 1, nx0, nx1, nb0, nb1, nw0, nw1);
            lds_barrier();
        }
    }

    const int gn = n0 + wn * 16 + l16;
    if (gn < rank) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int gm = t0 + wm * 16 + hi_l * 8 + e;
            if (gm < rows) ho[(size_t) gm * rank + gn] = acc[e];
        }
    }
}

template <bool SameDest, bool FastRank64, bool OutFp8>
__global__ void __launch_bounds__(768, 1)
ctrl_up_blend_norm_3stream_kernel(const float* __restrict__ hid, int64_t hid_stride,
                                  const uint16_t* __restrict__ gf_w0, const uint16_t* __restrict__ gf_w1,
                                  const uint16_t* __restrict__ gf_w2, const float* __restrict__ dest0,
                                  const float* __restrict__ dest1, const float* __restrict__ dest2,
                                  const float* __restrict__ bank0, const float* __restrict__ bank1,
                                  const float* __restrict__ w_msg, int64_t w_stride,
                                  const float* __restrict__ wn0, const float* __restrict__ wn1,
                                  const float* __restrict__ wn2, float eps, void* __restrict__ x_out,
                                  int64_t x_stride, float* __restrict__ x_scale, int64_t scale_stride,
                                  int rows, int rank) {
    using bf16x8_t = short __attribute__((ext_vector_type(8)));
    using f32x8_t = float __attribute__((ext_vector_type(8)));
    constexpr int BM = 16;
    union SharedCtrlUp {
        uint16_t sW[24][16][64];
        float sGF[24][16][2][16];
    };
    struct EmptyCtrlUp {
        uint16_t sW[1][16][32];
    };
    struct RedFast {
        float v[BM][48];
    };
    struct RedSlow {
        float v[BM][24];
    };
    __shared__ __align__(16) uint16_t sH[BM][64];
    __shared__ __align__(16) std::conditional_t<FastRank64, SharedCtrlUp, EmptyCtrlUp> sh;
    __shared__ std::conditional_t<FastRank64, RedFast, RedSlow> sm_red;
    __shared__ float sm_w0[BM], sm_w1[BM], sm_inv[BM];
    static_assert(sizeof(sH) + sizeof(sh) + sizeof(sm_red) + sizeof(sm_w0) + sizeof(sm_w1) + sizeof(sm_inv) <= 65536,
                  "ctrl_up_blend_norm_3stream_kernel LDS must fit 64 KiB");

    const int j = (int) blockIdx.x;
    const int tid = (int) threadIdx.x, w = __builtin_amdgcn_readfirstlane(tid >> 5), lane = tid & 31;
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int t0 = (int) blockIdx.y * BM;

    if (tid < BM) {
        const int gr = t0 + tid;
        sm_w0[tid] = gr < rows ? w_msg[(size_t) j * w_stride + gr] : 0.f;
        sm_w1[tid] = gr < rows ? w_msg[(size_t) (4 + j) * w_stride + gr] : 0.f;
    }

    const float* h_src = hid + (size_t) j * hid_stride;
    const uint16_t* gf_w = (j == 0) ? gf_w0 : ((j == 1) ? gf_w1 : gf_w2);
    const float* dest = SameDest ? dest0 : ((j == 0) ? dest0 : ((j == 1) ? dest1 : dest2));
    const float* wn = (j == 0) ? wn0 : ((j == 1) ? wn1 : wn2);

    if constexpr (FastRank64) {
        if (tid < 256) {
            const int r = tid >> 4, col4 = (tid & 15) << 2;
            const int gr = t0 + r;
            const float4 v4 = (gr < rows) ? *reinterpret_cast<const float4*>(h_src + (size_t) gr * 64 + col4)
                                          : make_float4(0.f, 0.f, 0.f, 0.f);
            uint16_t hq[4] = {bk::bf16_from_f32(v4.x), bk::bf16_from_f32(v4.y),
                              bk::bf16_from_f32(v4.z), bk::bf16_from_f32(v4.w)};
            const int scol = ctrl_swz8(r, col4 >> 3) + (col4 & 4);
            *reinterpret_cast<uint2*>(&sH[r][scol]) = *reinterpret_cast<const uint2*>(hq);
        }
        lds_barrier();

        const int r_c = tid / 48, c4 = tid - r_c * 48;
        const int gm_c = t0 + r_c;
        const bool ok_c = (gm_c < rows);
        const int w_rd = c4 >> 1, half_c = (c4 & 1) << 3;
        const int slot_g = r_c >> 3, slot_omf = slot_g ^ 1;
        const float w0_c = sm_w0[r_c], w1_c = sm_w1[r_c];

        auto load_sW_full_regs = [&](const uint16_t* base_row_ptr, uint4& r0, uint4& r1, uint4& r2, uint4& r3) {
            const int k8 = lane & 7;
            const int lane_r = lane >> 3;
            r0 = *reinterpret_cast<const uint4*>(base_row_ptr + (size_t) (0 * 4 + lane_r) * 64 + (k8 << 3));
            r1 = *reinterpret_cast<const uint4*>(base_row_ptr + (size_t) (1 * 4 + lane_r) * 64 + (k8 << 3));
            r2 = *reinterpret_cast<const uint4*>(base_row_ptr + (size_t) (2 * 4 + lane_r) * 64 + (k8 << 3));
            r3 = *reinterpret_cast<const uint4*>(base_row_ptr + (size_t) (3 * 4 + lane_r) * 64 + (k8 << 3));
        };
        auto store_sW_full = [&](const uint4& r0, const uint4& r1, const uint4& r2, const uint4& r3) {
            const int k8 = lane & 7;
            const int lane_r = lane >> 3;
            *reinterpret_cast<uint4*>(&sh.sW[w][0 * 4 + lane_r][ctrl_swz8(0 * 4 + lane_r, k8)]) = r0;
            *reinterpret_cast<uint4*>(&sh.sW[w][1 * 4 + lane_r][ctrl_swz8(1 * 4 + lane_r, k8)]) = r1;
            *reinterpret_cast<uint4*>(&sh.sW[w][2 * 4 + lane_r][ctrl_swz8(2 * 4 + lane_r, k8)]) = r2;
            *reinterpret_cast<uint4*>(&sh.sW[w][3 * 4 + lane_r][ctrl_swz8(3 * 4 + lane_r, k8)]) = r3;
        };

        float4 y0[6], y1[6];
        float ss = 0.f;

#pragma unroll
        for (int step = 0; step < 6; ++step) {
            const int c_base = step * 384 + w * 16;
            uint4 wr0, wr1, wr2, wr3;
            load_sW_full_regs(gf_w + (size_t) c_base * 64, wr0, wr1, wr2, wr3);
            store_sW_full(wr0, wr1, wr2, wr3);
            __syncwarp();
            load_sW_full_regs(gf_w + (size_t) (kWidth + c_base) * 64, wr0, wr1, wr2, wr3);

            f32x8_t ag = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k8 = ks * 2 + hi_l;
                const bf16x8_t ah = __builtin_bit_cast(
                    bf16x8_t, *reinterpret_cast<const uint4*>(&sH[l16][ctrl_swz8(l16, k8)]));
                const bf16x8_t bg = __builtin_bit_cast(
                    bf16x8_t, *reinterpret_cast<const uint4*>(&sh.sW[w][l16][ctrl_swz8(l16, k8)]));
                ag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, bg, ag);
                if ((ks & 1) == 1) asm volatile("" : "+v"(ag) :: "memory");
            }
            __syncwarp();
            store_sW_full(wr0, wr1, wr2, wr3);
            __syncwarp();

            f32x8_t af = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k8 = ks * 2 + hi_l;
                const bf16x8_t ah = __builtin_bit_cast(
                    bf16x8_t, *reinterpret_cast<const uint4*>(&sH[l16][ctrl_swz8(l16, k8)]));
                const bf16x8_t bf = __builtin_bit_cast(
                    bf16x8_t, *reinterpret_cast<const uint4*>(&sh.sW[w][l16][ctrl_swz8(l16, k8)]));
                af = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, bf, af);
                if ((ks & 1) == 1) asm volatile("" : "+v"(af) :: "memory");
            }
            __syncwarp();

#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int lr = hi_l * 8 + e;
                sh.sGF[w][lr][hi_l][l16] = fast_tanhf(ag[e]);
                sh.sGF[w][lr][hi_l ^ 1][l16] = 1.0f - fast_tanhf(af[e]);
            }
            lds_barrier();

            const size_t idx = (size_t) gm_c * kWidth + step * 384 + c4 * 8;
            const float4 g0 = *reinterpret_cast<const float4*>(&sh.sGF[w_rd][r_c][slot_g][half_c]);
            const float4 f0 = *reinterpret_cast<const float4*>(&sh.sGF[w_rd][r_c][slot_omf][half_c]);
            const float4 g1 = *reinterpret_cast<const float4*>(&sh.sGF[w_rd][r_c][slot_g][half_c + 4]);
            const float4 f1 = *reinterpret_cast<const float4*>(&sh.sGF[w_rd][r_c][slot_omf][half_c + 4]);
            if (ok_c) {
                const float4 d0 = *reinterpret_cast<const float4*>(dest + idx);
                const float4 d1 = *reinterpret_cast<const float4*>(dest + idx + 4);
                const float4 b00 = *reinterpret_cast<const float4*>(bank0 + idx);
                const float4 b01 = *reinterpret_cast<const float4*>(bank0 + idx + 4);
                const float4 b10 = *reinterpret_cast<const float4*>(bank1 + idx);
                const float4 b11 = *reinterpret_cast<const float4*>(bank1 + idx + 4);
                const float4 m0 = make_float4(fmaf(w0_c, b00.x, w1_c * b10.x), fmaf(w0_c, b00.y, w1_c * b10.y),
                                              fmaf(w0_c, b00.z, w1_c * b10.z), fmaf(w0_c, b00.w, w1_c * b10.w));
                const float4 m1 = make_float4(fmaf(w0_c, b01.x, w1_c * b11.x), fmaf(w0_c, b01.y, w1_c * b11.y),
                                              fmaf(w0_c, b01.z, w1_c * b11.z), fmaf(w0_c, b01.w, w1_c * b11.w));
                const float4 v0 = make_float4(fmaf(f0.x, d0.x, g0.x * m0.x), fmaf(f0.y, d0.y, g0.y * m0.y),
                                              fmaf(f0.z, d0.z, g0.z * m0.z), fmaf(f0.w, d0.w, g0.w * m0.w));
                const float4 v1 = make_float4(fmaf(f1.x, d1.x, g1.x * m1.x), fmaf(f1.y, d1.y, g1.y * m1.y),
                                              fmaf(f1.z, d1.z, g1.z * m1.z), fmaf(f1.w, d1.w, g1.w * m1.w));
                y0[step] = v0;
                y1[step] = v1;
                ss = fmaf(v0.x, v0.x, ss);
                ss = fmaf(v0.y, v0.y, ss);
                ss = fmaf(v0.z, v0.z, ss);
                ss = fmaf(v0.w, v0.w, ss);
                ss = fmaf(v1.x, v1.x, ss);
                ss = fmaf(v1.y, v1.y, ss);
                ss = fmaf(v1.z, v1.z, ss);
                ss = fmaf(v1.w, v1.w, ss);
            }
            if (step < 5) lds_barrier();
        }

        sm_red.v[r_c][c4] = ss;
        lds_barrier();
        if (tid < BM) {
            float tot = 0.f;
#pragma unroll
            for (int k = 0; k < 48; ++k) tot += sm_red.v[tid][k];
            sm_inv[tid] = rsqrtf(tot / (float) kWidth + eps);
        }
        lds_barrier();

        const float r_inv = sm_inv[r_c];
        if constexpr (!OutFp8) {
            uint16_t* xo = reinterpret_cast<uint16_t*>(x_out) + (size_t) j * x_stride;
#pragma unroll
            for (int step = 0; step < 6; ++step) {
                if (ok_c) {
                    const int col = step * 384 + c4 * 8;
                    const float4 wn0v = *reinterpret_cast<const float4*>(wn + col);
                    const float4 wn1v = *reinterpret_cast<const float4*>(wn + col + 4);
                    const float4 v0 = y0[step], v1 = y1[step];
                    const float4 s0v = make_float4(v0.x * r_inv * wn0v.x, v0.y * r_inv * wn0v.y,
                                                   v0.z * r_inv * wn0v.z, v0.w * r_inv * wn0v.w);
                    const float4 s1v = make_float4(v1.x * r_inv * wn1v.x, v1.y * r_inv * wn1v.y,
                                                   v1.z * r_inv * wn1v.z, v1.w * r_inv * wn1v.w);
                    const uint2 p0 = pack_fp16x4(s0v);
                    const uint2 p1 = pack_fp16x4(s1v);
                    *reinterpret_cast<uint4*>(xo + (size_t) gm_c * kWidth + col) = make_uint4(p0.x, p0.y, p1.x, p1.y);
                }
            }
        } else {
            float amax = 0.f;
#pragma unroll
            for (int step = 0; step < 6; ++step) {
                if (ok_c) {
                    const int col = step * 384 + c4 * 8;
                    const float4 wn0v = *reinterpret_cast<const float4*>(wn + col);
                    const float4 wn1v = *reinterpret_cast<const float4*>(wn + col + 4);
                    const float4 v0 = y0[step], v1 = y1[step];
                    const float4 s0v = make_float4(v0.x * r_inv * wn0v.x, v0.y * r_inv * wn0v.y,
                                                   v0.z * r_inv * wn0v.z, v0.w * r_inv * wn0v.w);
                    const float4 s1v = make_float4(v1.x * r_inv * wn1v.x, v1.y * r_inv * wn1v.y,
                                                   v1.z * r_inv * wn1v.z, v1.w * r_inv * wn1v.w);
                    y0[step] = s0v;
                    y1[step] = s1v;
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(s0v.x), fabsf(s0v.y)), fmaxf(fabsf(s0v.z), fabsf(s0v.w))));
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(s1v.x), fabsf(s1v.y)), fmaxf(fabsf(s1v.z), fabsf(s1v.w))));
                }
                asm volatile("" : "+v"(amax) :: "memory");
            }
            sm_red.v[r_c][c4] = amax;
            lds_barrier();
            if (tid < BM) {
                const int gm = t0 + tid;
                if (gm < rows) {
                    float gmax = 0.f;
#pragma unroll
                    for (int k = 0; k < 48; ++k) gmax = fmaxf(gmax, sm_red.v[tid][k]);
                    x_scale[(size_t) j * scale_stride + gm] = gmax / 448.f;
                    sm_inv[tid] = (gmax > 0.f) ? (448.f / gmax) : 0.f;
                }
            }
            lds_barrier();
            const float q_inv = sm_inv[r_c];
            uint8_t* xo = reinterpret_cast<uint8_t*>(x_out) + (size_t) j * x_stride;
#if defined(__HIP_PLATFORM_AMD__)
#pragma unroll
            for (int step = 0; step < 6; ++step) {
                if (ok_c) {
                    const int col = step * 384 + c4 * 8;
                    const float4 v0 = y0[step], v1 = y1[step];
                    uint32_t p0 = __builtin_amdgcn_cvt_pk_fp8_f32(
                        fminf(fmaxf(v0.x * q_inv, -448.f), 448.f),
                        fminf(fmaxf(v0.y * q_inv, -448.f), 448.f), 0u, false);
                    p0 = __builtin_amdgcn_cvt_pk_fp8_f32(
                        fminf(fmaxf(v0.z * q_inv, -448.f), 448.f),
                        fminf(fmaxf(v0.w * q_inv, -448.f), 448.f), p0, true);
                    uint32_t p1 = __builtin_amdgcn_cvt_pk_fp8_f32(
                        fminf(fmaxf(v1.x * q_inv, -448.f), 448.f),
                        fminf(fmaxf(v1.y * q_inv, -448.f), 448.f), 0u, false);
                    p1 = __builtin_amdgcn_cvt_pk_fp8_f32(
                        fminf(fmaxf(v1.z * q_inv, -448.f), 448.f),
                        fminf(fmaxf(v1.w * q_inv, -448.f), 448.f), p1, true);
                    *reinterpret_cast<uint2*>(xo + (size_t) gm_c * kWidth + col) = make_uint2(p0, p1);
                }
                asm volatile("" ::: "memory");
            }
#endif
        }
        return;
    }

    lds_barrier();
    float y[6][8];
    float ss[8] = {};
    {
        const bool fast_w = (((uintptr_t) gf_w & 15u) == 0u) && ((rank & 7) == 0);
        auto load_sH = [&](int k0) {
            if (tid < 256) {
                const int r = tid >> 4, col4 = (tid & 15) << 2;
                const int gr = t0 + r, gk = k0 + col4;
                float xv[4] = {0.f, 0.f, 0.f, 0.f};
                if (gr < rows && gk < rank) {
                    if ((((uintptr_t) h_src & 15u) == 0u) && ((rank & 3) == 0) && gk + 4 <= rank) {
                        const float4 v4 = *reinterpret_cast<const float4*>(h_src + (size_t) gr * rank + gk);
                        xv[0] = v4.x; xv[1] = v4.y; xv[2] = v4.z; xv[3] = v4.w;
                    } else {
#pragma unroll
                        for (int q = 0; q < 4; ++q)
                            if (gk + q < rank) xv[q] = h_src[(size_t) gr * rank + gk + q];
                    }
                }
                uint16_t hq[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) hq[q] = bk::bf16_from_f32(xv[q]);
                const int scol = ctrl_swz8(r, col4 >> 3) + (col4 & 4);
                *reinterpret_cast<uint2*>(&sH[r][scol]) = *reinterpret_cast<const uint2*>(hq);
            }
            lds_barrier();
        };
        auto load_w_frag = [&](int row_w, int gk) -> bf16x8_t {
            if (fast_w && gk + 8 <= rank) {
                return __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(gf_w + (size_t) row_w * rank + gk));
            }
            uint16_t wt[8] = {};
#pragma unroll
            for (int q = 0; q < 8; ++q)
                if (gk + q < rank) wt[q] = gf_w[(size_t) row_w * rank + gk + q];
            return __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(wt));
        };
        if (rank <= 64) {
            load_sH(0);
#pragma unroll
            for (int step = 0; step < 6; ++step) {
                const int col = step * 384 + w * 16 + l16;
                f32x8_t ag = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                f32x8_t af = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    if (ks * 16 < rank) {
                        const int k8 = ks * 2 + hi_l;
                        const int gk = k8 * 8;
                        const bf16x8_t ah = __builtin_bit_cast(
                            bf16x8_t, *reinterpret_cast<const uint4*>(&sH[l16][ctrl_swz8(l16, k8)]));
                        const bf16x8_t bg = load_w_frag(col, gk);
                        const bf16x8_t bf = load_w_frag(kWidth + col, gk);
                        ag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, bg, ag);
                        af = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, bf, af);
                    }
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int lr = hi_l * 8 + e, gm = t0 + lr;
                    if (gm < rows) {
                        const size_t idx = (size_t) gm * kWidth + col;
                        const float d = dest[idx];
                        const float m = fmaf(sm_w0[lr], bank0[idx], sm_w1[lr] * bank1[idx]);
                        const float yv = (1.f - fast_tanhf(af[e])) * d + fast_tanhf(ag[e]) * m;
                        y[step][e] = yv;
                        ss[e] = fmaf(yv, yv, ss[e]);
                    } else {
                        y[step][e] = 0.f;
                    }
                }
            }
        } else {
#pragma unroll
            for (int step = 0; step < 6; ++step) {
                const int col = step * 384 + w * 16 + l16;
                f32x8_t ag = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                f32x8_t af = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                for (int k0 = 0; k0 < rank; k0 += 64) {
                    load_sH(k0);
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        if (k0 + ks * 16 < rank) {
                            const int k8 = ks * 2 + hi_l;
                            const int gk = k0 + k8 * 8;
                            const bf16x8_t ah = __builtin_bit_cast(
                                bf16x8_t, *reinterpret_cast<const uint4*>(&sH[l16][ctrl_swz8(l16, k8)]));
                            const bf16x8_t bg = load_w_frag(col, gk);
                            const bf16x8_t bf = load_w_frag(kWidth + col, gk);
                            ag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, bg, ag);
                            af = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, bf, af);
                        }
                    }
                    lds_barrier();
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int lr = hi_l * 8 + e, gm = t0 + lr;
                    if (gm < rows) {
                        const size_t idx = (size_t) gm * kWidth + col;
                        const float d = dest[idx];
                        const float m = fmaf(sm_w0[lr], bank0[idx], sm_w1[lr] * bank1[idx]);
                        const float yv = (1.f - fast_tanhf(af[e])) * d + fast_tanhf(ag[e]) * m;
                        y[step][e] = yv;
                        ss[e] = fmaf(yv, yv, ss[e]);
                    } else {
                        y[step][e] = 0.f;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int e = 0; e < 8; ++e) {
        float s = ss[e];
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (l16 == 0) sm_red.v[hi_l * 8 + e][w] = s;
    }
    lds_barrier();
    if (tid < BM) {
        float tot = 0.f;
#pragma unroll
        for (int wi = 0; wi < 24; ++wi) tot += sm_red.v[tid][wi];
        sm_inv[tid] = rsqrtf(tot / (float) kWidth + eps);
    }
    lds_barrier();
    if constexpr (!OutFp8) {
        uint16_t* xo = reinterpret_cast<uint16_t*>(x_out) + (size_t) j * x_stride;
#pragma unroll
        for (int step = 0; step < 6; ++step) {
            const int col = step * 384 + w * 16 + l16;
            const float wval = wn[col];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int lr = hi_l * 8 + e, gm = t0 + lr;
                if (gm < rows) xo[(size_t) gm * kWidth + col] = f32_to_fp16_clamped(y[step][e] * sm_inv[lr] * wval);
            }
        }
    } else {
        float amax[8] = {};
#pragma unroll
        for (int step = 0; step < 6; ++step) {
            const int col = step * 384 + w * 16 + l16;
            const float wval = wn[col];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int lr = hi_l * 8 + e, gm = t0 + lr;
                if (gm < rows) {
                    const float yn = y[step][e] * sm_inv[lr] * wval;
                    y[step][e] = yn;
                    amax[e] = fmaxf(amax[e], fabsf(yn));
                }
            }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float am = amax[e];
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            if (l16 == 0) sm_red.v[hi_l * 8 + e][w] = am;
        }
        lds_barrier();
        if (tid < BM) {
            const int gm = t0 + tid;
            if (gm < rows) {
                float gmax = 0.f;
#pragma unroll
                for (int wi = 0; wi < 24; ++wi) gmax = fmaxf(gmax, sm_red.v[tid][wi]);
                x_scale[(size_t) j * scale_stride + gm] = gmax / 448.f;
                sm_inv[tid] = (gmax > 0.f) ? (448.f / gmax) : 0.f;
            }
        }
        lds_barrier();
        uint8_t* xo = reinterpret_cast<uint8_t*>(x_out) + (size_t) j * x_stride;
#if defined(__HIP_PLATFORM_AMD__)
#pragma unroll
        for (int step = 0; step < 6; ++step) {
            const int col = step * 384 + w * 16 + l16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int lr = hi_l * 8 + e, gm = t0 + lr;
                if (gm < rows) {
                    const float yc = fminf(fmaxf(y[step][e] * sm_inv[lr], -448.f), 448.f);
                    xo[(size_t) gm * kWidth + col] =
                        static_cast<uint8_t>(__builtin_amdgcn_cvt_pk_fp8_f32(yc, 0.f, 0u, false) & 0xFFu);
                }
            }
        }
#endif
    }
}

template <bool FastRank64>
__global__ void __launch_bounds__(768, 1)
ctrl_up_blend_norm_fp8_kernel(const float* __restrict__ hid, const uint16_t* __restrict__ gf_w,
                              const float* __restrict__ dest, const float* __restrict__ msg,
                              const float* __restrict__ norm_w, float eps,
                              uint8_t* __restrict__ x_fp8, float* __restrict__ x_scale,
                              float* __restrict__ f32_out, int rows, int rank) {
    using bf16x8_t = short __attribute__((ext_vector_type(8)));
    using f32x8_t = float __attribute__((ext_vector_type(8)));
    constexpr int BM = 16;
    union SharedCtrlUp {
        uint16_t sW[24][16][64];
        float sGF[24][16][2][16];
    };
    struct EmptyCtrlUp {
        uint16_t sW[1][16][32];
    };
    struct RedFast {
        float v[BM][48];
    };
    struct RedSlow {
        float v[BM][24];
    };
    __shared__ __align__(16) uint16_t sH[BM][64];
    __shared__ __align__(16) std::conditional_t<FastRank64, SharedCtrlUp, EmptyCtrlUp> sh;
    __shared__ std::conditional_t<FastRank64, RedFast, RedSlow> sm_red;
    __shared__ float sm_inv[BM];
    static_assert(sizeof(sH) + sizeof(sh) + sizeof(sm_red) + sizeof(sm_inv) <= 65536,
                  "ctrl_up_blend_norm_fp8_kernel LDS must fit 64 KiB");

    const int tid = (int) threadIdx.x, w = __builtin_amdgcn_readfirstlane(tid >> 5), lane = tid & 31;
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int t0 = (int) blockIdx.x * BM;

    if constexpr (FastRank64) {
        if (tid < 256) {
            const int r = tid >> 4, col4 = (tid & 15) << 2;
            const int gr = t0 + r;
            const float4 v4 = (gr < rows) ? *reinterpret_cast<const float4*>(hid + (size_t) gr * 64 + col4)
                                          : make_float4(0.f, 0.f, 0.f, 0.f);
            uint16_t hq[4] = {bk::bf16_from_f32(v4.x), bk::bf16_from_f32(v4.y),
                              bk::bf16_from_f32(v4.z), bk::bf16_from_f32(v4.w)};
            const int scol = ctrl_swz8(r, col4 >> 3) + (col4 & 4);
            *reinterpret_cast<uint2*>(&sH[r][scol]) = *reinterpret_cast<const uint2*>(hq);
        }
        lds_barrier();

        const int r_c = tid / 48, c4 = tid - r_c * 48;
        const int gm_c = t0 + r_c;
        const bool ok_c = (gm_c < rows);
        const int w_rd = c4 >> 1, half_c = (c4 & 1) << 3;
        const int slot_g = r_c >> 3, slot_omf = slot_g ^ 1;

        auto load_sW_full_regs = [&](const uint16_t* base_row_ptr, uint4& r0, uint4& r1, uint4& r2, uint4& r3) {
            const int k8 = lane & 7;
            const int lane_r = lane >> 3;
            r0 = *reinterpret_cast<const uint4*>(base_row_ptr + (size_t) (0 * 4 + lane_r) * 64 + (k8 << 3));
            r1 = *reinterpret_cast<const uint4*>(base_row_ptr + (size_t) (1 * 4 + lane_r) * 64 + (k8 << 3));
            r2 = *reinterpret_cast<const uint4*>(base_row_ptr + (size_t) (2 * 4 + lane_r) * 64 + (k8 << 3));
            r3 = *reinterpret_cast<const uint4*>(base_row_ptr + (size_t) (3 * 4 + lane_r) * 64 + (k8 << 3));
        };
        auto store_sW_full = [&](const uint4& r0, const uint4& r1, const uint4& r2, const uint4& r3) {
            const int k8 = lane & 7;
            const int lane_r = lane >> 3;
            *reinterpret_cast<uint4*>(&sh.sW[w][0 * 4 + lane_r][ctrl_swz8(0 * 4 + lane_r, k8)]) = r0;
            *reinterpret_cast<uint4*>(&sh.sW[w][1 * 4 + lane_r][ctrl_swz8(1 * 4 + lane_r, k8)]) = r1;
            *reinterpret_cast<uint4*>(&sh.sW[w][2 * 4 + lane_r][ctrl_swz8(2 * 4 + lane_r, k8)]) = r2;
            *reinterpret_cast<uint4*>(&sh.sW[w][3 * 4 + lane_r][ctrl_swz8(3 * 4 + lane_r, k8)]) = r3;
        };

        float4 y0[6], y1[6];
        float ss = 0.f;

#pragma unroll
        for (int step = 0; step < 6; ++step) {
            const int c_base = step * 384 + w * 16;
            uint4 wr0, wr1, wr2, wr3;
            load_sW_full_regs(gf_w + (size_t) c_base * 64, wr0, wr1, wr2, wr3);
            store_sW_full(wr0, wr1, wr2, wr3);
            __syncwarp();
            load_sW_full_regs(gf_w + (size_t) (kWidth + c_base) * 64, wr0, wr1, wr2, wr3);

            f32x8_t ag = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k8 = ks * 2 + hi_l;
                const bf16x8_t ah = __builtin_bit_cast(
                    bf16x8_t, *reinterpret_cast<const uint4*>(&sH[l16][ctrl_swz8(l16, k8)]));
                const bf16x8_t bg = __builtin_bit_cast(
                    bf16x8_t, *reinterpret_cast<const uint4*>(&sh.sW[w][l16][ctrl_swz8(l16, k8)]));
                ag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, bg, ag);
                if ((ks & 1) == 1) asm volatile("" : "+v"(ag) :: "memory");
            }
            __syncwarp();
            store_sW_full(wr0, wr1, wr2, wr3);
            __syncwarp();

            f32x8_t af = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k8 = ks * 2 + hi_l;
                const bf16x8_t ah = __builtin_bit_cast(
                    bf16x8_t, *reinterpret_cast<const uint4*>(&sH[l16][ctrl_swz8(l16, k8)]));
                const bf16x8_t bf = __builtin_bit_cast(
                    bf16x8_t, *reinterpret_cast<const uint4*>(&sh.sW[w][l16][ctrl_swz8(l16, k8)]));
                af = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, bf, af);
                if ((ks & 1) == 1) asm volatile("" : "+v"(af) :: "memory");
            }
            __syncwarp();

#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int lr = hi_l * 8 + e;
                sh.sGF[w][lr][hi_l][l16] = fast_tanhf(ag[e]);
                sh.sGF[w][lr][hi_l ^ 1][l16] = 1.0f - fast_tanhf(af[e]);
            }
            lds_barrier();

            const size_t idx = (size_t) gm_c * kWidth + step * 384 + c4 * 8;
            const float4 g0 = *reinterpret_cast<const float4*>(&sh.sGF[w_rd][r_c][slot_g][half_c]);
            const float4 f0 = *reinterpret_cast<const float4*>(&sh.sGF[w_rd][r_c][slot_omf][half_c]);
            const float4 g1 = *reinterpret_cast<const float4*>(&sh.sGF[w_rd][r_c][slot_g][half_c + 4]);
            const float4 f1 = *reinterpret_cast<const float4*>(&sh.sGF[w_rd][r_c][slot_omf][half_c + 4]);
            if (ok_c) {
                const float4 d0 = *reinterpret_cast<const float4*>(dest + idx);
                const float4 d1 = *reinterpret_cast<const float4*>(dest + idx + 4);
                const float4 m0 = *reinterpret_cast<const float4*>(msg + idx);
                const float4 m1 = *reinterpret_cast<const float4*>(msg + idx + 4);
                const float4 v0 = make_float4(fmaf(f0.x, d0.x, g0.x * m0.x), fmaf(f0.y, d0.y, g0.y * m0.y),
                                              fmaf(f0.z, d0.z, g0.z * m0.z), fmaf(f0.w, d0.w, g0.w * m0.w));
                const float4 v1 = make_float4(fmaf(f1.x, d1.x, g1.x * m1.x), fmaf(f1.y, d1.y, g1.y * m1.y),
                                              fmaf(f1.z, d1.z, g1.z * m1.z), fmaf(f1.w, d1.w, g1.w * m1.w));
                y0[step] = v0;
                y1[step] = v1;
                ss = fmaf(v0.x, v0.x, ss);
                ss = fmaf(v0.y, v0.y, ss);
                ss = fmaf(v0.z, v0.z, ss);
                ss = fmaf(v0.w, v0.w, ss);
                ss = fmaf(v1.x, v1.x, ss);
                ss = fmaf(v1.y, v1.y, ss);
                ss = fmaf(v1.z, v1.z, ss);
                ss = fmaf(v1.w, v1.w, ss);
            }
            if (step < 5) lds_barrier();
        }

        sm_red.v[r_c][c4] = ss;
        lds_barrier();
        if (tid < BM) {
            float tot = 0.f;
#pragma unroll
            for (int k = 0; k < 48; ++k) tot += sm_red.v[tid][k];
            sm_inv[tid] = rsqrtf(tot / (float) kWidth + eps);
        }
        lds_barrier();

        const float r_inv = sm_inv[r_c];
        float amax = 0.f;
#pragma unroll
        for (int step = 0; step < 6; ++step) {
            if (ok_c) {
                const int col = step * 384 + c4 * 8;
                const size_t idx = (size_t) gm_c * kWidth + col;
                const float4 wn0v = *reinterpret_cast<const float4*>(norm_w + col);
                const float4 wn1v = *reinterpret_cast<const float4*>(norm_w + col + 4);
                const float4 v0 = y0[step], v1 = y1[step];
                const float4 s0v = make_float4(v0.x * r_inv * wn0v.x, v0.y * r_inv * wn0v.y,
                                               v0.z * r_inv * wn0v.z, v0.w * r_inv * wn0v.w);
                const float4 s1v = make_float4(v1.x * r_inv * wn1v.x, v1.y * r_inv * wn1v.y,
                                               v1.z * r_inv * wn1v.z, v1.w * r_inv * wn1v.w);
                y0[step] = s0v;
                y1[step] = s1v;
                if (f32_out) {
                    *reinterpret_cast<float4*>(f32_out + idx) = s0v;
                    *reinterpret_cast<float4*>(f32_out + idx + 4) = s1v;
                }
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(s0v.x), fabsf(s0v.y)), fmaxf(fabsf(s0v.z), fabsf(s0v.w))));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(s1v.x), fabsf(s1v.y)), fmaxf(fabsf(s1v.z), fabsf(s1v.w))));
            }
            asm volatile("" : "+v"(amax) :: "memory");
        }
        sm_red.v[r_c][c4] = amax;
        lds_barrier();
        if (tid < BM) {
            const int gm = t0 + tid;
            if (gm < rows) {
                float gmax = 0.f;
#pragma unroll
                for (int k = 0; k < 48; ++k) gmax = fmaxf(gmax, sm_red.v[tid][k]);
                x_scale[gm] = gmax / 448.f;
                sm_inv[tid] = (gmax > 0.f) ? (448.f / gmax) : 0.f;
            }
        }
        lds_barrier();
        const float q_inv = sm_inv[r_c];
#if defined(__HIP_PLATFORM_AMD__)
#pragma unroll
        for (int step = 0; step < 6; ++step) {
            if (ok_c) {
                const int col = step * 384 + c4 * 8;
                const float4 v0 = y0[step], v1 = y1[step];
                uint32_t p0 = __builtin_amdgcn_cvt_pk_fp8_f32(
                    fminf(fmaxf(v0.x * q_inv, -448.f), 448.f),
                    fminf(fmaxf(v0.y * q_inv, -448.f), 448.f), 0u, false);
                p0 = __builtin_amdgcn_cvt_pk_fp8_f32(
                    fminf(fmaxf(v0.z * q_inv, -448.f), 448.f),
                    fminf(fmaxf(v0.w * q_inv, -448.f), 448.f), p0, true);
                uint32_t p1 = __builtin_amdgcn_cvt_pk_fp8_f32(
                    fminf(fmaxf(v1.x * q_inv, -448.f), 448.f),
                    fminf(fmaxf(v1.y * q_inv, -448.f), 448.f), 0u, false);
                p1 = __builtin_amdgcn_cvt_pk_fp8_f32(
                    fminf(fmaxf(v1.z * q_inv, -448.f), 448.f),
                    fminf(fmaxf(v1.w * q_inv, -448.f), 448.f), p1, true);
                *reinterpret_cast<uint2*>(x_fp8 + (size_t) gm_c * kWidth + col) = make_uint2(p0, p1);
            }
            asm volatile("" ::: "memory");
        }
#endif
        return;
    }

    float y[6][8];
    float ss[8] = {};
    {
        const bool fast_w = (((uintptr_t) gf_w & 15u) == 0u) && ((rank & 7) == 0);
        auto load_sH = [&](int k0) {
            if (tid < 256) {
                const int r = tid >> 4, col4 = (tid & 15) << 2;
                const int gr = t0 + r, gk = k0 + col4;
                float xv[4] = {0.f, 0.f, 0.f, 0.f};
                if (gr < rows && gk < rank) {
                    if ((((uintptr_t) hid & 15u) == 0u) && ((rank & 3) == 0) && gk + 4 <= rank) {
                        const float4 v4 = *reinterpret_cast<const float4*>(hid + (size_t) gr * rank + gk);
                        xv[0] = v4.x; xv[1] = v4.y; xv[2] = v4.z; xv[3] = v4.w;
                    } else {
#pragma unroll
                        for (int q = 0; q < 4; ++q)
                            if (gk + q < rank) xv[q] = hid[(size_t) gr * rank + gk + q];
                    }
                }
                uint16_t hq[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) hq[q] = bk::bf16_from_f32(xv[q]);
                const int scol = ctrl_swz8(r, col4 >> 3) + (col4 & 4);
                *reinterpret_cast<uint2*>(&sH[r][scol]) = *reinterpret_cast<const uint2*>(hq);
            }
            lds_barrier();
        };
        auto load_w_frag = [&](int row_w, int gk) -> bf16x8_t {
            if (fast_w && gk + 8 <= rank) {
                return __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(gf_w + (size_t) row_w * rank + gk));
            }
            uint16_t wt[8] = {};
#pragma unroll
            for (int q = 0; q < 8; ++q)
                if (gk + q < rank) wt[q] = gf_w[(size_t) row_w * rank + gk + q];
            return __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(wt));
        };
        if (rank <= 64) {
            load_sH(0);
#pragma unroll
            for (int step = 0; step < 6; ++step) {
                const int col = step * 384 + w * 16 + l16;
                f32x8_t ag = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                f32x8_t af = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    if (ks * 16 < rank) {
                        const int k8 = ks * 2 + hi_l;
                        const int gk = k8 * 8;
                        const bf16x8_t ah = __builtin_bit_cast(
                            bf16x8_t, *reinterpret_cast<const uint4*>(&sH[l16][ctrl_swz8(l16, k8)]));
                        const bf16x8_t bg = load_w_frag(col, gk);
                        const bf16x8_t bf = load_w_frag(kWidth + col, gk);
                        ag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, bg, ag);
                        af = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, bf, af);
                    }
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int lr = hi_l * 8 + e, gm = t0 + lr;
                    if (gm < rows) {
                        const size_t idx = (size_t) gm * kWidth + col;
                        const float yv = (1.f - fast_tanhf(af[e])) * dest[idx] + fast_tanhf(ag[e]) * msg[idx];
                        y[step][e] = yv;
                        ss[e] = fmaf(yv, yv, ss[e]);
                    } else {
                        y[step][e] = 0.f;
                    }
                }
            }
        } else {
#pragma unroll
            for (int step = 0; step < 6; ++step) {
                const int col = step * 384 + w * 16 + l16;
                f32x8_t ag = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                f32x8_t af = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                for (int k0 = 0; k0 < rank; k0 += 64) {
                    load_sH(k0);
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        if (k0 + ks * 16 < rank) {
                            const int k8 = ks * 2 + hi_l;
                            const int gk = k0 + k8 * 8;
                            const bf16x8_t ah = __builtin_bit_cast(
                                bf16x8_t, *reinterpret_cast<const uint4*>(&sH[l16][ctrl_swz8(l16, k8)]));
                            const bf16x8_t bg = load_w_frag(col, gk);
                            const bf16x8_t bf = load_w_frag(kWidth + col, gk);
                            ag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, bg, ag);
                            af = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, bf, af);
                        }
                    }
                    lds_barrier();
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int lr = hi_l * 8 + e, gm = t0 + lr;
                    if (gm < rows) {
                        const size_t idx = (size_t) gm * kWidth + col;
                        const float yv = (1.f - fast_tanhf(af[e])) * dest[idx] + fast_tanhf(ag[e]) * msg[idx];
                        y[step][e] = yv;
                        ss[e] = fmaf(yv, yv, ss[e]);
                    } else {
                        y[step][e] = 0.f;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int e = 0; e < 8; ++e) {
        float s = ss[e];
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (l16 == 0) sm_red.v[hi_l * 8 + e][w] = s;
    }
    lds_barrier();
    if (tid < BM) {
        float tot = 0.f;
#pragma unroll
        for (int wi = 0; wi < 24; ++wi) tot += sm_red.v[tid][wi];
        sm_inv[tid] = rsqrtf(tot / (float) kWidth + eps);
    }
    lds_barrier();

    float amax[8] = {};
#pragma unroll
    for (int step = 0; step < 6; ++step) {
        const int col = step * 384 + w * 16 + l16;
        const float wval = norm_w[col];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int lr = hi_l * 8 + e, gm = t0 + lr;
            if (gm < rows) {
                const float yn = y[step][e] * sm_inv[lr] * wval;
                y[step][e] = yn;
                if (f32_out) f32_out[(size_t) gm * kWidth + col] = yn;
                amax[e] = fmaxf(amax[e], fabsf(yn));
            }
        }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        float am = amax[e];
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if (l16 == 0) sm_red.v[hi_l * 8 + e][w] = am;
    }
    lds_barrier();
    if (tid < BM) {
        const int gm = t0 + tid;
        if (gm < rows) {
            float gmax = 0.f;
#pragma unroll
            for (int wi = 0; wi < 24; ++wi) gmax = fmaxf(gmax, sm_red.v[tid][wi]);
            x_scale[gm] = gmax / 448.f;
            sm_inv[tid] = (gmax > 0.f) ? (448.f / gmax) : 0.f;
        }
    }
    lds_barrier();
#pragma unroll
    for (int step = 0; step < 6; ++step) {
        const int col = step * 384 + w * 16 + l16;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int lr = hi_l * 8 + e, gm = t0 + lr;
            if (gm < rows) {
                const float yc = fminf(fmaxf(y[step][e] * sm_inv[lr], -448.f), 448.f);
                x_fp8[(size_t) gm * kWidth + col] =
                    static_cast<uint8_t>(__builtin_amdgcn_cvt_pk_fp8_f32(yc, 0.f, 0u, false) & 0xFFu);
            }
        }
    }
}
#endif

}  // namespace

void attnres_mix(const MixStates& st, const float* queries, int n_q, int rows, float eps, float* out, int64_t out_stride,
                 void* stream) {
    if (rows <= 0) return;
    if (st.n < 1 || st.n > kMaxMix) throw std::runtime_error("inkling2 attnres_mix: state count");
    cudaStream_t s = (cudaStream_t) stream;
    switch (n_q) {
        case 1: attnres_mix_kernel<1><<<rows, kThreads, 0, s>>>(st, queries, eps, out, out_stride); break;
        case 3: attnres_mix_kernel<3><<<rows, kThreads, 0, s>>>(st, queries, eps, out, out_stride); break;
        case 4: attnres_mix_kernel<4><<<rows, kThreads, 0, s>>>(st, queries, eps, out, out_stride); break;
        default: throw std::runtime_error("inkling2 attnres_mix: query count");
    }
    check("attnres_mix");
}

void ctrl_pair_norm(const float* dest, const float* msg, int rows, float* pair, void* stream) {
    if (rows <= 0) return;
    ctrl_pair_norm_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(dest, msg, pair);
    check("ctrl_pair_norm");
}

void ctrl_blend(const float* dest, const float* msg, const float* gf, int rows, float* out, void* stream) {
    const int n = rows * kWidth;
    if (n <= 0) return;
    ctrl_blend_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(dest, msg, gf, n, out);
    check("ctrl_blend");
}

void attn_prepare(const AttnPrep& a, int rows, void* stream) {
    if (rows <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
    attn_prepare_kernel<<<rows, a.kv_heads * 32, 0, s>>>(a);
    check("attn_prepare");
#if defined(BASALT_HIP)
    if (a.k_ring_hi) {
        const int half_w = (a.kv_heads >> 1) * kHeadDim;
        ring_store(a.yk, (int) a.ldk, 0, half_w, a.pos, rows, a.k_ring, s);
        ring_store(a.yk, (int) a.ldk, half_w, half_w, a.pos, rows, a.k_ring_hi, s);
        ring_store(a.yv, (int) a.ldv, 0, half_w, a.pos, rows, a.v_ring, s);
        ring_store(a.yv, (int) a.ldv, half_w, half_w, a.pos, rows, a.v_ring_hi, s);
        check("attn_prepare/rings");
        return;
    }
#endif
    ring_store(a.yk, (int) a.ldk, 0, a.kv_heads * kHeadDim, a.pos, rows, a.k_ring, s);
    ring_store(a.yv, (int) a.ldv, 0, a.kv_heads * kHeadDim, a.pos, rows, a.v_ring, s);
    check("attn_prepare/rings");
}

void attn_gate(const float* attn, const float* yq, int rows, float* out, void* stream, int kv_heads) {
    const int nh = kv_heads * 3;
    const int out_dim = nh * kHeadDim;
    const int proj_q = nh * (kHeadDim * 2 + kRel + 1);
    const int off_gate = nh * (kHeadDim + kRel);
    const int n = rows * out_dim;
    if (n <= 0) return;
    attn_gate_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(attn, yq, n, out_dim, proj_q, off_gate, out);
    check("attn_gate");
}

void post_conv(const float* x, const int32_t* pos, const float* taps, float* ring, const float* add, int rows, float* out,
               void* stream) {
    if (rows <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
#if defined(BASALT_HIP)
    if (rows >= 32 && (((uintptr_t) x & 15u) == 0u) && (((uintptr_t) ring & 15u) == 0u) &&
        (((uintptr_t) out & 15u) == 0u) && (!add || (((uintptr_t) add & 15u) == 0u))) {
        post_conv_tiled_f4_kernel<<<dim3(3u, (unsigned) ((rows + 31) / 32)), 192, 0, s>>>(x, pos, taps, ring, add, rows, out);
    } else {
        post_conv_kernel<<<dim3((kWidth + 255) / 256, (unsigned) rows), 256, 0, s>>>(x, pos, taps, ring, add, rows, out);
    }
#else
    post_conv_kernel<<<dim3((kWidth + 255) / 256, (unsigned) rows), 256, 0, s>>>(x, pos, taps, ring, add, rows, out);
#endif
    check("post_conv");
    ring_store(x, kWidth, 0, kWidth, pos, rows, ring, s);
    check("post_conv/ring");
}

#if !defined(BASALT_HIP)
__global__ void heat_fold_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ layer, int row_stride, int rows,
                                 int k, int n_expert, uint32_t* __restrict__ tally) {
    const int v = blockIdx.x;
    const int32_t* vid = ids + (size_t) v * row_stride * k;
    uint32_t* t = tally + (size_t) layer[v] * n_expert;
    for (int i = threadIdx.x; i < rows * k; i += blockDim.x) atomicAdd(t + vid[i], 1u);
}

void heat_fold(const int32_t* ids, const int32_t* layer, int visits, int row_stride, int rows, int k, int n_expert,
               uint32_t* tally, void* stream) {
    if (visits <= 0 || rows <= 0) return;
    heat_fold_kernel<<<visits, 64, 0, (cudaStream_t) stream>>>(ids, layer, row_stride, rows, k, n_expert, tally);
    check("heat_fold");
}

void moe_cpu_rows(const float* x, int rows, int layer, float* x_m, CpuBell* bell, uint32_t* seq, void* stream) {
    if (rows <= 0) return;
    if (rows > kBatchRows || layer < 0 || layer > 0xff) throw std::runtime_error("inkling2 moe_cpu_rows: rows or layer");
    moe_cpu_rows_kernel<<<1, kRingThreads, 0, (cudaStream_t) stream>>>(x, rows, layer, x_m, bell, seq);
    check("moe_cpu_rows");
}

void moe_cpu_ring(const int32_t* ids, int rows, int k, const unsigned long long* blobs, int layer, int32_t* ids_m, CpuBell* bell,
                  uint32_t* seq, void* stream) {
    if (rows <= 0) return;
    if (rows > kBatchRows || rows * k > kMaxPairs || layer < 0 || layer > 0xff)
        throw std::runtime_error("inkling2 moe_cpu_ring: rows, pairs or layer");
    moe_cpu_ring_kernel<<<1, kRingThreads, 0, (cudaStream_t) stream>>>(ids, rows, k, blobs, layer, ids_m, bell, seq);
    check("moe_cpu_ring");
}

void moe_cpu_merge(const int32_t* ids, int rows, int k, const unsigned long long* blobs, const float* cpu, float* output,
                   uint32_t* tally, void* stream, CpuBell* bell, const uint32_t* seq) {
    if (rows <= 0) return;
    moe_cpu_merge_kernel<<<rows * k, kMergeThreads, 0, (cudaStream_t) stream>>>(ids, blobs, cpu, output, tally, bell, seq);
    check("moe_cpu_merge");
}
#endif
void expert_read_ahead(const unsigned long long* blobs, const int32_t* n, uint64_t bytes, void* stream) {
    if (bytes == 0 || bytes % 16) throw std::runtime_error("inkling2 expert_read_ahead: bytes");
    expert_read_ahead_kernel<<<kAheadBlocks, 32, 0, (cudaStream_t) stream>>>(blobs, n, bytes);
    check("expert_read_ahead");
}

void expert_prefetch(const int32_t* ids, int n, const unsigned long long* blobs, uint64_t bytes, uint32_t* sink, void* stream) {
    if (n <= 0) return;
    if (n > kPrefetchMax || bytes == 0 || bytes % 16) throw std::runtime_error("inkling2 expert_prefetch: experts or bytes");
    expert_prefetch_kernel<<<kPrefetchBlocks, kPrefetchThreads, 0, (cudaStream_t) stream>>>(ids, n, blobs, bytes, sink);
    check("expert_prefetch");
}

#if !defined(BASALT_HIP)
// Fused sigmoid router_select + moe_plan for single-token decode (rows == 1, n_expert == 128) in one 128-thread block.
// Eliminates router_select launch, 128-way shared atomicAdd, count atomicAdd, and ids HBM round-trip (bitwise match).
__global__ void __launch_bounds__(128)
router_select_plan_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int k,
                          float weight_scale, int32_t* __restrict__ ids, float* __restrict__ weights,
                          const unsigned long long* __restrict__ blobs, unsigned long long* __restrict__ ptr,
                          int32_t* __restrict__ start, int32_t* __restrict__ n_groups, int32_t* __restrict__ dst,
                          int32_t* __restrict__ tok, uint32_t* __restrict__ tally,
                          unsigned long long* __restrict__ rec_blobs, int32_t* __restrict__ rec_n) {
    constexpr int NE = 128;
    __shared__ unsigned long long blob[NE];
    __shared__ unsigned long long gblob[NE];
    __shared__ float sb[NE];
    __shared__ float sel[16];
    __shared__ int32_t first[NE];
    __shared__ int32_t sid[16];
    __shared__ int wsum[4][2];
    __shared__ int groups;
    const int e = threadIdx.x, w = e >> 5, lane = e & 31;
    const unsigned long long my_blob = blobs[e];
    blob[e] = my_blob;
    const float my_bias = bias[e];
    bk::pdl_wait();
    bk::pdl_launch_dependents();

    const float sc = 1.f / (1.f + expf(-logits[e]));
    const float b = sc + my_bias;
    sb[e] = b;
    __syncthreads();

    int rank = 0;
#pragma unroll 8
    for (int j = 0; j < NE; ++j) {
        const float bj = sb[j];
        rank += (bj > b) | ((bj == b) & (j < e));
    }
    int c = 0;
    if (rank < k) {
        sel[rank] = sc;
        ids[rank] = e;
        sid[rank] = e;
        if (my_blob) c = 1;
    }
    __syncthreads();

    if (e == 0) {
        float sum = 0.f;
        for (int r = 0; r < k; ++r) sum += sel[r];
        const float denom = sum + 1e-20f;
        for (int r = 0; r < k; ++r) weights[r] = sel[r] / denom * weight_scale;
    }

    int sv = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int tv = __shfl_up_sync(0xffffffffu, sv, o);
        if (lane >= o) sv += tv;
    }
    if (lane == 31) wsum[w][0] = sv;
    __syncthreads();

    int at = 0;
    for (int j = 0; j < w; ++j) at += wsum[j][0];
    first[e] = at + sv - c;
    if (c > 0) {
        gblob[at + sv - 1] = my_blob;
        ptr[at + sv - 1] = my_blob;
        start[at + sv - 1] = at + sv - 1;
    }
    if (e == NE - 1) {
        start[at + sv] = at + sv;
        start[at + sv + 1] = at + sv;
        *n_groups = at + sv;
        groups = at + sv;
    }
    __syncthreads();

    if (rec_blobs && e < kAheadExperts) {
        const int ng = groups;
        rec_blobs[e] = e < ng ? gblob[e] : 0ull;
        if (e == 0) *rec_n = ng < kAheadExperts ? ng : kAheadExperts;
    }
    if (tally && c) atomicAdd(&tally[e], 1u);
    if (e < k) {
        const int x = sid[e];
        if (blob[x]) {
            const int pos = first[x];
            dst[pos] = e;
            tok[pos] = 0;
        }
    }
}

// Fused sigmoid router_select + moe_plan for multi-row windows (rows = 2..kBatchRows, n_expert == 128, k <= 16).
// Eight warps select Top-k per row in registers (zero per-row barriers), then build the exact moe_plan group tables.
__global__ void __launch_bounds__(256)
router_select_plan_multi_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int rows, int k,
                                float weight_scale, int32_t* __restrict__ ids, float* __restrict__ weights,
                                const unsigned long long* __restrict__ blobs, unsigned long long* __restrict__ ptr,
                                int32_t* __restrict__ start, int32_t* __restrict__ n_groups, int32_t* __restrict__ dst,
                                int32_t* __restrict__ tok, uint32_t* __restrict__ tally,
                                unsigned long long* __restrict__ rec_blobs, int32_t* __restrict__ rec_n) {
    constexpr int NE = 128;
    __shared__ unsigned long long blob[NE];
    __shared__ unsigned long long gblob[NE];
    __shared__ float sbias[NE];
    __shared__ int32_t count[NE];
    __shared__ int32_t first[NE];
    __shared__ int32_t sid[kMaxPairs];
    __shared__ int32_t wcnt[8 * NE];
    __shared__ int wsum[4][2];
    __shared__ int groups;

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (tid < NE) {
        blob[tid] = blobs[tid];
        sbias[tid] = bias[tid];
        count[tid] = 0;
    }
    for (int j = tid; j < 8 * NE; j += 256) wcnt[j] = 0;
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    __syncthreads();

    float bias_reg[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) bias_reg[j] = sbias[lane + 32 * j];

    for (int r = w; r < rows; r += 8) {
        const float* rl = logits + (size_t) r * NE;
        float sc[4], b[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float lg = rl[lane + 32 * j];
            sc[j] = 1.f / (1.f + expf(-lg));
            b[j] = sc[j] + bias_reg[j];
        }
        int sel_id = 0;
        float sel_s = 0.f;
        for (int rank = 0; rank < k; ++rank) {
            float bv = b[0], bs = sc[0];
            int bi = lane;
#pragma unroll
            for (int j = 1; j < 4; ++j) {
                const int idx = lane + 32 * j;
                if (b[j] > bv || (b[j] == bv && idx < bi)) {
                    bv = b[j];
                    bi = idx;
                    bs = sc[j];
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                const float os = __shfl_xor_sync(0xffffffffu, bs, o);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                    bs = os;
                }
            }
            if (lane == rank) {
                sel_id = bi;
                sel_s = bs;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (bi == lane + 32 * j) b[j] = -INFINITY;
        }
        float sum = 0.f;
        for (int rank = 0; rank < k; ++rank) sum += __shfl_sync(0xffffffffu, sel_s, rank);
        if (lane < k) {
            const int i = r * k + lane;
            ids[i] = sel_id;
            sid[i] = sel_id;
            weights[i] = sel_s / (sum + 1e-20f) * weight_scale;
            if (blob[sel_id]) atomicAdd(&count[sel_id], 1);
        }
    }
    __syncthreads();

    if (tid < NE) {
        const int c = count[tid];
        int s = c, used = c > 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int t = __shfl_up_sync(0xffffffffu, s, o), u = __shfl_up_sync(0xffffffffu, used, o);
            if (lane >= o) {
                s += t;
                used += u;
            }
        }
        if (lane == 31) {
            wsum[w][0] = s;
            wsum[w][1] = used;
        }
    }
    __syncthreads();

    if (tid < NE) {
        const int c = count[tid];
        int s = c, used = c > 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int t = __shfl_up_sync(0xffffffffu, s, o), u = __shfl_up_sync(0xffffffffu, used, o);
            if (lane >= o) {
                s += t;
                used += u;
            }
        }
        int at = 0, g = 0;
        for (int j = 0; j < w; ++j) {
            at += wsum[j][0];
            g += wsum[j][1];
        }
        first[tid] = at + s - c;
        if (c > 0) {
            gblob[g + used - 1] = blob[tid];
            ptr[g + used - 1] = blob[tid];
            start[g + used - 1] = at + s - c;
        }
        if (tid == NE - 1) {
            start[g + used] = at + s;
            start[g + used + 1] = at + s;
            *n_groups = g + used;
            groups = g + used;
        }
        if (tally && c) atomicAdd(&tally[tid], (uint32_t) c);
    }
    __syncthreads();

    if (rec_blobs && tid < kAheadExperts) {
        const int ng = groups;
        rec_blobs[tid] = tid < ng ? gblob[tid] : 0ull;
        if (tid == 0) *rec_n = ng < kAheadExperts ? ng : kAheadExperts;
    }
    plan_entries<256>(sid, rows * k, k, NE, blob, first, wcnt, dst, tok);
}

void router_select_plan(const float* logits, const float* bias, int rows, int k, int n_expert, float weight_scale,
                        int32_t* ids, float* weights, const unsigned long long* blobs, unsigned long long* ptr,
                        int32_t* start, int32_t* n_groups, int32_t* dst, int32_t* tok, void* stream,
                        uint32_t* tally, unsigned long long* rec_blobs, int32_t* rec_n) {
    if (rows <= 0) return;
    if (n_expert != 128 || rows * k > kMaxPairs || k > 16)
        throw std::runtime_error("inkling2 router_select_plan: unsupported geometry");
    if (rows == 1) {
        bk::launch_pdl(router_select_plan_kernel, dim3(1), dim3(128), 0, (cudaStream_t) stream, logits, bias, k,
                       weight_scale, ids, weights, blobs, ptr, start, n_groups, dst, tok, tally, rec_blobs, rec_n);
    } else {
        bk::launch_pdl(router_select_plan_multi_kernel, dim3(1), dim3(256), 0, (cudaStream_t) stream, logits, bias, rows, k,
                       weight_scale, ids, weights, blobs, ptr, start, n_groups, dst, tok, tally, rec_blobs, rec_n);
    }
    check("router_select_plan");
}
#endif
void moe_plan(const int32_t* ids, int rows, int k, int n_expert, const unsigned long long* blobs, unsigned long long* ptr,
              int32_t* start, int32_t* n_groups, int32_t* dst, int32_t* tok, void* stream, uint32_t* tally,
              unsigned long long* rec_blobs, int32_t* rec_n) {
    const int n = rows * k;
    if (n <= 0) return;
    if (n > kMaxPairs) throw std::runtime_error("inkling2 moe_plan: more pairs than a batch visit has");
    if (n_expert > kPlanThreads) throw std::runtime_error("inkling2 moe_plan: more experts than a block's threads");
    bk::launch_pdl(moe_plan_kernel, dim3(1), dim3(kPlanThreads),
                   (size_t) n_expert * (2 * sizeof(unsigned long long) + (2 + kPlanThreads / 32) * sizeof(int32_t)) + (size_t) n * sizeof(int32_t),
                   (cudaStream_t) stream,
                   ids, n, n_expert, blobs, ptr, start, n_groups, dst, tok, k, tally, rec_blobs, rec_n);
    check("moe_plan");
}

void moe_combine(const float* out, const float* w, int rows, int k, float* y, void* stream) {
    if (rows <= 0) return;
    moe_combine_kernel<<<dim3((kWidth + 255) / 256, (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(out, w, k, y);
    check("moe_combine");
}

void moe_combine_ep2(const float* out, const float* w, const int32_t* ids, int rows, int k, int rank, float* y, void* stream,
                     const uint32_t* owner_mask) {
    if (rows <= 0) return;
    moe_combine_ep2_kernel<<<dim3((kWidth + 255) / 256, (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(out, w, ids, k, rank, owner_mask, y);
    check("moe_combine_ep2");
}

void softcap(float* x, int rows, int n, int64_t ld, float cap, void* stream) {
    if (rows <= 0 || n <= 0) return;
    bk::launch_pdl(softcap_kernel, dim3(256, (unsigned) rows), dim3(256), 0, (cudaStream_t) stream, x, n, ld, cap);
    check("softcap");
}

#if defined(BASALT_HIP)
int ep2_bias_pct() {
    static const int v = []() {
        if (const char* e = std::getenv("BASALT_EP2_BIAS_PCT")) {
            char* end = nullptr;
            const long val = std::strtol(e, &end, 10);
            if (end != e && val >= 50 && val <= 200) return (int) val;
        }
        return 100;
    }();
    return v;
}

void msg_mix_all4_inv(const float* s0, const float* s1, const float* queries, int rows, float eps, float* out,
                      int64_t out_stride, float* inv_out, int64_t inv_stride, void* stream) {
    if (rows <= 0) return;
    msg_mix_all4_inv_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(s0, s1, queries, eps, out, out_stride, inv_out,
                                                                          inv_stride);
    check("msg_mix_all4_inv");
}

void attnres_mix_inv(const MixStates& st, const float* queries, int n_q, int rows, float eps, float* out,
                     int64_t out_stride, float* inv_out, int64_t inv_stride, void* stream) {
    if (rows <= 0) return;
    if (st.n < 1 || st.n > kMaxMix) throw std::runtime_error("inkling2 attnres_mix_inv: state count");
    cudaStream_t s = (cudaStream_t) stream;
    switch (n_q) {
        case 1: attnres_mix_inv_kernel<1><<<rows, kVecThreads, 0, s>>>(st, queries, eps, out, out_stride, inv_out, inv_stride); break;
        case 3: attnres_mix_inv_kernel<3><<<rows, kVecThreads, 0, s>>>(st, queries, eps, out, out_stride, inv_out, inv_stride); break;
        default: throw std::runtime_error("inkling2 attnres_mix_inv: query count");
    }
    check("attnres_mix_inv");
}

void attnres_mix_norm_fp16(const MixStates& st, const float* queries, int n_q, const float* n0, const float* n1,
                           const float* n2, int rows, float eps, uint16_t* xh_out, int64_t fp16_stride,
                           float* f32_out, void* stream) {
    if (rows <= 0) return;
    if (st.n < 1 || st.n > kMaxMix) throw std::runtime_error("inkling2 attnres_mix_norm_fp16: state count");
    cudaStream_t s = (cudaStream_t) stream;
    switch (n_q) {
        case 1:
            attnres_mix_norm_fp16_kernel<1><<<rows, kVecThreads, 0, s>>>(st, queries, n0, n1, n2, eps, xh_out, fp16_stride, f32_out);
            break;
        case 3:
            attnres_mix_norm_fp16_kernel<3><<<rows, kVecThreads, 0, s>>>(st, queries, n0, n1, n2, eps, xh_out, fp16_stride, f32_out);
            break;
        default: throw std::runtime_error("inkling2 attnres_mix_norm_fp16: query count");
    }
    check("attnres_mix_norm_fp16");
}

void rms_norm_to_fp16(const float* x, const float* norm_w, int rows, float eps, uint16_t* xh_out, float* f32_out,
                      void* stream) {
    if (rows <= 0) return;
    rms_norm_to_fp16_kernel<<<rows, kVecThreads, 0, (cudaStream_t) stream>>>(x, norm_w, eps, xh_out, f32_out);
    check("rms_norm_to_fp16");
}

void attnres_mix_norm_q8(const MixStates& st, const float* queries, int n_q, const float* n0, const float* n1,
                         const float* n2, int rows, float eps, int8_t* xq_out, int64_t q_stride, uint16_t* xd_out,
                         int64_t d_stride, float* f32_out, void* stream) {
    if (rows <= 0) return;
    if (st.n < 1 || st.n > kMaxMix) throw std::runtime_error("inkling2 attnres_mix_norm_q8: state count");
    cudaStream_t s = (cudaStream_t) stream;
    switch (n_q) {
        case 1:
            attnres_mix_norm_q8_kernel<1><<<rows, kThreads, 0, s>>>(
                st, queries, n0, n1, n2, eps, xq_out, q_stride, xd_out, d_stride, f32_out);
            break;
        case 3:
            attnres_mix_norm_q8_kernel<3><<<rows, kThreads, 0, s>>>(
                st, queries, n0, n1, n2, eps, xq_out, q_stride, xd_out, d_stride, f32_out);
            break;
        default: throw std::runtime_error("inkling2 attnres_mix_norm_q8: query count");
    }
    check("attnres_mix_norm_q8");
}

void rms_norm_to_q8(const float* x, const float* norm_w, int rows, float eps, int8_t* xq_out, uint16_t* xd_out,
                    float* f32_out, void* stream) {
    if (rows <= 0) return;
    rms_norm_to_q8_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, norm_w, eps, xq_out, xd_out, f32_out);
    check("rms_norm_to_q8");
}

void attn_gate_to_fp16(const float* attn, const float* yq, int rows, uint16_t* xh_out, void* stream, int kv_heads) {
    if (rows <= 0) return;
    const int nh = kv_heads * 3;
    const int out_dim = nh * kHeadDim;
    const int proj_q = nh * (kHeadDim * 2 + kRel + 1);
    const int off_gate = nh * (kHeadDim + kRel);
    const int n_work = ((out_dim & 3) == 0 && (proj_q & 3) == 0 && (off_gate & 3) == 0) ? (out_dim >> 2) : out_dim;
    attn_gate_to_fp16_kernel<<<dim3((unsigned) ((n_work + 255) / 256), (unsigned) rows), 256, 0,
                               (cudaStream_t) stream>>>(attn, yq, out_dim, proj_q, off_gate, xh_out);
    check("attn_gate_to_fp16");
}

void attn_gate_to_q8(const float* attn, const float* yq, int rows, int8_t* xq_out, uint16_t* xd_out, void* stream,
                     int kv_heads) {
    if (rows <= 0) return;
    const int nh = kv_heads * 3;
    const int out_dim = nh * kHeadDim;
    const int proj_q = nh * (kHeadDim * 2 + kRel + 1);
    const int off_gate = nh * (kHeadDim + kRel);
    attn_gate_to_q8_kernel<<<dim3((unsigned) ((out_dim + 255) / 256), (unsigned) rows), 256, 0,
                             (cudaStream_t) stream>>>(attn, yq, out_dim, proj_q, off_gate, xq_out, xd_out);
    check("attn_gate_to_q8");
}

void attnres_mix_norm_fp8(const MixStates& st, const float* queries, int n_q, const float* n0, const float* n1,
                          const float* n2, int rows, float eps, uint8_t* x_fp8, int64_t fp8_stride,
                          float* x_scale, int64_t scale_stride, float* f32_out, void* stream) {
    if (rows <= 0) return;
    if (st.n < 1 || st.n > kMaxMix) throw std::runtime_error("inkling2 attnres_mix_norm_fp8: state count");
    cudaStream_t s = (cudaStream_t) stream;
    switch (n_q) {
        case 1:
            attnres_mix_norm_fp8_kernel<1><<<rows, kVecThreads, 0, s>>>(
                st, queries, n0, n1, n2, eps, x_fp8, fp8_stride, x_scale, scale_stride, f32_out);
            break;
        case 3:
            attnres_mix_norm_fp8_kernel<3><<<rows, kVecThreads, 0, s>>>(
                st, queries, n0, n1, n2, eps, x_fp8, fp8_stride, x_scale, scale_stride, f32_out);
            break;
        default: throw std::runtime_error("inkling2 attnres_mix_norm_fp8: query count");
    }
    check("attnres_mix_norm_fp8");
}

void attnres_mix_norm_fp8(const MixStates& st, const float* queries, const float* norm_w, int rows, float eps,
                          uint8_t* x_fp8, float* x_scale, float* f32_out, void* stream) {
    attnres_mix_norm_fp8(st, queries, 1, norm_w, nullptr, nullptr, rows, eps, x_fp8, 0, x_scale, 0, f32_out, stream);
}

void rms_norm_to_fp8(const float* x, const float* norm_w, int rows, float eps, uint8_t* x_fp8, float* x_scale,
                     float* f32_out, void* stream) {
    if (rows <= 0) return;
    rms_norm_to_fp8_kernel<<<rows, kVecThreads, 0, (cudaStream_t) stream>>>(x, norm_w, eps, x_fp8, x_scale, f32_out);
    check("rms_norm_to_fp8");
}

void attn_gate_to_fp8(const float* attn, const float* yq, int rows, uint8_t* x_fp8, float* x_scale, void* stream,
                      int kv_heads) {
    if (rows <= 0) return;
    const int nh = kv_heads * 3;
    const int out_dim = nh * kHeadDim;
    const int proj_q = nh * (kHeadDim * 2 + kRel + 1);
    const int off_gate = nh * (kHeadDim + kRel);
    const cudaStream_t s = (cudaStream_t) stream;
    if (out_dim <= 3072 && (out_dim & 3) == 0 && (proj_q & 3) == 0 && (off_gate & 3) == 0) {
        attn_gate_to_fp8_kernel<<<(unsigned) rows, 256, 0, s>>>(attn, yq, out_dim, proj_q, off_gate, x_fp8, x_scale);
    } else {
        attn_gate_to_fp8_generic_kernel<<<(unsigned) rows, 256, 0, s>>>(
            attn, yq, out_dim, proj_q, off_gate, x_fp8, x_scale);
    }
    check("attn_gate_to_fp8");
}

void ctrl_down_pair_wmma(const float* dest, const float* msg, const float* inv_d, const float* inv_m,
                         const uint16_t* down_w, float* hid, int rows, int rank, void* stream) {
    if (rows <= 0 || rank <= 0) return;
    ctrl_down_pair_wmma_kernel<<<dim3((unsigned) ((rows + 31) / 32), (unsigned) ((rank + 63) / 64)), 256, 0,
                                 (cudaStream_t) stream>>>(dest, msg, inv_d, inv_m, down_w, hid, rows, rank);
    check("ctrl_down_pair_wmma");
}

void ctrl_up_blend(const float* hid, const uint16_t* gf_w, const float* dest, const float* msg, float* out,
                   int rows, int rank, void* stream) {
    if (rows <= 0 || rank <= 0) return;
    ctrl_up_blend_kernel<<<dim3((unsigned) ((rows + 63) / 64), (unsigned) ((kWidth + 63) / 64)), 256, 0,
                           (cudaStream_t) stream>>>(hid, gf_w, dest, msg, out, rows, rank);
    check("ctrl_up_blend");
}

void moe_combine_fp16(const uint16_t* out_fp16, const float* w, int rows, int k, float* y, void* stream) {
    if (rows <= 0) return;
    moe_combine_fp16_kernel<false><<<(unsigned) rows, 192, 0,
                                     (cudaStream_t) stream>>>(out_fp16, w, nullptr, k, 0, nullptr, y);
    check("moe_combine_fp16");
}

void moe_combine_ep2_fp16(const uint16_t* out_fp16, const float* w, const int32_t* ids, int rows, int k, int rank,
                          float* y, void* stream, const uint32_t* owner_mask) {
    if (rows <= 0) return;
    moe_combine_fp16_kernel<true><<<(unsigned) rows, 192, 0,
                                    (cudaStream_t) stream>>>(out_fp16, w, ids, k, rank, owner_mask, y);
    check("moe_combine_ep2_fp16");
}

void msg_mix_weights_s3(const float* s0, const float* s1, const float* queries, int rows, float eps, float* w_out,
                        int64_t w_stride, float* inv_out, int64_t inv_stride, float* msg3_out, void* stream) {
    if (rows <= 0) return;
    msg_mix_weights_s3_kernel<<<rows, 192, 0, (cudaStream_t) stream>>>(
        s0, s1, queries, eps, w_out, w_stride, inv_out, inv_stride, msg3_out);
    check("msg_mix_weights_s3");
}

void ctrl_down_3stream_wmma(const float* dest0, const float* dest1, const float* dest2, bool same_dest,
                            const float* bank0, const float* bank1, const float* inv_d, int64_t inv_d_stride,
                            const float* w_msg, int64_t w_stride, const float* inv_m, int64_t inv_m_stride,
                            const uint16_t* down_w0, const uint16_t* down_w1, const uint16_t* down_w2, float* hid_out,
                            int64_t hid_stride, int rows, int rank, void* stream) {
    if (rows <= 0 || rank <= 0) return;
    const dim3 g(3, (unsigned) ((rows + 31) / 32), (unsigned) ((rank + 63) / 64));
    cudaStream_t s = (cudaStream_t) stream;
    if (same_dest) {
        ctrl_down_3stream_wmma_kernel<true><<<g, 256, 0, s>>>(
            dest0, dest1, dest2, bank0, bank1, inv_d, inv_d_stride, w_msg, w_stride, inv_m, inv_m_stride,
            down_w0, down_w1, down_w2, hid_out, hid_stride, rows, rank);
    } else {
        ctrl_down_3stream_wmma_kernel<false><<<g, 256, 0, s>>>(
            dest0, dest1, dest2, bank0, bank1, inv_d, inv_d_stride, w_msg, w_stride, inv_m, inv_m_stride,
            down_w0, down_w1, down_w2, hid_out, hid_stride, rows, rank);
    }
    check("ctrl_down_3stream_wmma");
}

template <bool OutFp8>
void launch_ctrl_up_blend_norm_3stream(const float* hid, int64_t hid_stride, const uint16_t* gf_w0,
                                       const uint16_t* gf_w1, const uint16_t* gf_w2, const float* dest0,
                                       const float* dest1, const float* dest2, bool same_dest, const float* bank0,
                                       const float* bank1, const float* w_msg, int64_t w_stride, const float* wn0,
                                       const float* wn1, const float* wn2, float eps, void* x_out, int64_t x_stride,
                                       float* x_scale, int64_t scale_stride, int rows, int rank, void* stream) {
    if (rows <= 0 || rank <= 0) return;
    const dim3 g(3, (unsigned) ((rows + 15) / 16));
    cudaStream_t s = (cudaStream_t) stream;
    const bool fast64 = (rank == 64) && (((uintptr_t) hid & 15u) == 0u) && ((hid_stride & 3) == 0) &&
                        (((uintptr_t) gf_w0 & 15u) == 0u) && (((uintptr_t) gf_w1 & 15u) == 0u) &&
                        (((uintptr_t) gf_w2 & 15u) == 0u) && (((uintptr_t) dest0 & 15u) == 0u) &&
                        (same_dest || ((((uintptr_t) dest1 & 15u) == 0u) && (((uintptr_t) dest2 & 15u) == 0u))) &&
                        (((uintptr_t) bank0 & 15u) == 0u) && (((uintptr_t) bank1 & 15u) == 0u) &&
                        (((uintptr_t) wn0 & 15u) == 0u) && (((uintptr_t) wn1 & 15u) == 0u) &&
                        (((uintptr_t) wn2 & 15u) == 0u) &&
                        (OutFp8 ? ((((uintptr_t) x_out & 7u) == 0u) && ((x_stride & 7) == 0))
                                : ((((uintptr_t) x_out & 15u) == 0u) && ((x_stride & 7) == 0)));
    auto go = [&](auto same_tag, auto fast_tag) {
        ctrl_up_blend_norm_3stream_kernel<decltype(same_tag)::value, decltype(fast_tag)::value, OutFp8><<<g, 768, 0, s>>>(
            hid, hid_stride, gf_w0, gf_w1, gf_w2, dest0, dest1, dest2, bank0, bank1, w_msg, w_stride, wn0, wn1, wn2,
            eps, x_out, x_stride, x_scale, scale_stride, rows, rank);
    };
    if (same_dest) {
        if (fast64) go(std::true_type{}, std::true_type{});
        else go(std::true_type{}, std::false_type{});
    } else {
        if (fast64) go(std::false_type{}, std::true_type{});
        else go(std::false_type{}, std::false_type{});
    }
    check(OutFp8 ? "ctrl_up_blend_norm_3stream_fp8" : "ctrl_up_blend_norm_3stream_fp16");
}

void ctrl_up_blend_norm_3stream_fp16(const float* hid, int64_t hid_stride, const uint16_t* gf_w0,
                                     const uint16_t* gf_w1, const uint16_t* gf_w2, const float* dest0,
                                     const float* dest1, const float* dest2, bool same_dest, const float* bank0,
                                     const float* bank1, const float* w_msg, int64_t w_stride, const float* wn0,
                                     const float* wn1, const float* wn2, float eps, uint16_t* xh_out,
                                     int64_t xh_stride, int rows, int rank, void* stream) {
    launch_ctrl_up_blend_norm_3stream<false>(hid, hid_stride, gf_w0, gf_w1, gf_w2, dest0, dest1, dest2, same_dest,
                                             bank0, bank1, w_msg, w_stride, wn0, wn1, wn2, eps, xh_out, xh_stride,
                                             nullptr, 0, rows, rank, stream);
}

void ctrl_up_blend_norm_3stream_fp8(const float* hid, int64_t hid_stride, const uint16_t* gf_w0,
                                    const uint16_t* gf_w1, const uint16_t* gf_w2, const float* dest0,
                                    const float* dest1, const float* dest2, bool same_dest, const float* bank0,
                                    const float* bank1, const float* w_msg, int64_t w_stride, const float* wn0,
                                    const float* wn1, const float* wn2, float eps, uint8_t* x_fp8,
                                    int64_t fp8_stride, float* x_scale, int64_t scale_stride, int rows,
                                    int rank, void* stream) {
    launch_ctrl_up_blend_norm_3stream<true>(hid, hid_stride, gf_w0, gf_w1, gf_w2, dest0, dest1, dest2, same_dest,
                                            bank0, bank1, w_msg, w_stride, wn0, wn1, wn2, eps, x_fp8, fp8_stride,
                                            x_scale, scale_stride, rows, rank, stream);
}

void ctrl_up_blend_norm_fp8(const float* hid, const uint16_t* gf_w, const float* dest, const float* msg,
                            const float* norm_w, float eps, uint8_t* x_fp8, float* x_scale, float* f32_out,
                            int rows, int rank, void* stream) {
    if (rows <= 0 || rank <= 0) return;
    const dim3 g((unsigned) ((rows + 15) / 16));
    cudaStream_t s = (cudaStream_t) stream;
    const bool fast64 = (rank == 64) && (((uintptr_t) hid & 15u) == 0u) && (((uintptr_t) gf_w & 15u) == 0u) &&
                        (((uintptr_t) dest & 15u) == 0u) && (((uintptr_t) msg & 15u) == 0u) &&
                        (((uintptr_t) norm_w & 15u) == 0u) && (((uintptr_t) x_fp8 & 7u) == 0u) &&
                        (!f32_out || (((uintptr_t) f32_out & 15u) == 0u));
    if (fast64) {
        ctrl_up_blend_norm_fp8_kernel<true><<<g, 768, 0, s>>>(
            hid, gf_w, dest, msg, norm_w, eps, x_fp8, x_scale, f32_out, rows, rank);
    } else {
        ctrl_up_blend_norm_fp8_kernel<false><<<g, 768, 0, s>>>(
            hid, gf_w, dest, msg, norm_w, eps, x_fp8, x_scale, f32_out, rows, rank);
    }
    check("ctrl_up_blend_norm_fp8");
}

void moe_plan_ep2_balanced(const int32_t* ids, int rows, int k, int n_expert, const unsigned long long* blobs, int rank,
                           unsigned long long* ptr, int32_t* start, int32_t* n_groups, int32_t* dst, int32_t* tok,
                           uint32_t* owner_mask, void* stream, uint32_t* tally,
                           unsigned long long* rec_blobs, int32_t* rec_n) {
    const int n = rows * k;
    if (n <= 0) return;
    if (n > 1024) throw std::runtime_error("inkling2 moe_plan_ep2_balanced: more than 1024 pairs");
    if (n_expert > kPlanThreads)
        throw std::runtime_error("inkling2 moe_plan_ep2_balanced: more experts than a block's threads");
    bk::launch_pdl(moe_plan_ep2_balanced_kernel, dim3(1), dim3(kPlanThreads),
                   (size_t) n_expert * (2 * sizeof(unsigned long long) + 2 * sizeof(int32_t)) +
                       (size_t) n * sizeof(int32_t),
                   (cudaStream_t) stream, ids, n, n_expert, blobs, rank, ptr, start, n_groups, dst, tok, k,
                   owner_mask, tally, rec_blobs, rec_n, ep2_bias_pct());
    check("moe_plan_ep2_balanced");
}

bool router_128cta_enabled() {
    static const bool v = []() {
        if (const char* e = std::getenv("BASALT_ROUTER_128CTA")) {
            return e[0] != '\0' && !(e[0] == '0' && e[1] == '\0');
        }
        return false;
    }();
    return v;
}

bool router_64cta_enabled() {
    static const bool v = []() {
        if (const char* e = std::getenv("BASALT_ROUTER_64CTA")) {
            if (e[0] != '\0') return !(e[0] == '0' && e[1] == '\0');
        }
        return true;
    }();
    return v;
}

bool router_bf16_enabled() {
    static const bool v = []() {
        if (const char* e = std::getenv("BASALT_ROUTER_BF16")) {
            if (e[0] != '\0') return !(e[0] == '0' && e[1] == '\0');
        }
        return true;
    }();
    return v;
}

__global__ void __launch_bounds__(256) router_pack_bf16_kernel(const float* __restrict__ src,
                                                                 uint16_t* __restrict__ dst, size_t n) {
    const size_t idx = (size_t) blockIdx.x * 256 + threadIdx.x;
    const size_t base = idx * 4;
    if (base + 3 < n) {
        const float4 v = reinterpret_cast<const float4*>(src)[idx];
        uint2 out;
        out.x = (uint32_t) bk::bf16_from_f32(v.x) | ((uint32_t) bk::bf16_from_f32(v.y) << 16);
        out.y = (uint32_t) bk::bf16_from_f32(v.z) | ((uint32_t) bk::bf16_from_f32(v.w) << 16);
        reinterpret_cast<uint2*>(dst)[idx] = out;
        return;
    }
    for (int i = 0; i < 4; ++i) {
        if (base + i < n) dst[base + i] = bk::bf16_from_f32(src[base + i]);
    }
}

inline float effective_moe_tail_tau(float arg_tau) {
    if (arg_tau > 0.f) return arg_tau;
    static const float env_tau = []() {
        if (const char* e = std::getenv("BASALT_FLASH_MOE_TAIL_TAU")) {
            char* end = nullptr;
            const float v = std::strtof(e, &end);
            if (end != e && v > 0.f && v <= 1.f) return v;
        }
        return 0.f;
    }();
    return env_tau;
}

inline int effective_moe_tail_rank(int arg_rank, int k) {
    if (arg_rank != 5) return std::max(1, std::min(k, arg_rank));
    static const int env_rank = []() {
        if (const char* e = std::getenv("BASALT_FLASH_MOE_TAIL_RANK")) {
            char* end = nullptr;
            const long v = std::strtol(e, &end, 10);
            if (end != e && v >= 1 && v <= 8) return (int) v;
        }
        return 5;
    }();
    return std::max(1, std::min(k, env_rank));
}

inline float effective_moe_singleton_tau(float arg_stau) {
    if (arg_stau > 0.f) return arg_stau;
    static const float env_stau = []() {
        if (const char* e = std::getenv("BASALT_FLASH_MOE_SINGLETON_TAU")) {
            char* end = nullptr;
            const float v = std::strtof(e, &end);
            if (end != e && v > 0.f && v <= 1.f) return v;
        }
        return 0.f;
    }();
    return env_stau;
}

void router_pack_bf16_hip(const float* gate_f32, uint16_t* gate_bf16, int n_expert, int n_embd, void* stream) {
    if (!gate_f32 || !gate_bf16 || n_expert <= 0 || n_embd <= 0) return;
    const size_t n = (size_t) n_expert * (size_t) n_embd;
    const size_t n4 = (n + 3) / 4;
    const unsigned blocks = (unsigned) ((n4 + 255) / 256);
    bk::launch_pdl(router_pack_bf16_kernel, dim3(blocks), dim3(256), 0, (cudaStream_t) stream, gate_f32, gate_bf16, n);
    check("router_pack_bf16_hip");
}

void router_moe_plan_ep2_balanced(const float* x, const float* gate, const float* bias, int rows, int k, int n_expert,
                                  float weight_scale, const unsigned long long* blobs, int rank, float* logits,
                                  int32_t* ids, float* rw, unsigned long long* ptr, int32_t* start, int32_t* n_groups,
                                  int32_t* dst, int32_t* tok, uint32_t* owner_mask, int32_t* done_cnt, void* stream,
                                  uint32_t* tally, unsigned long long* rec_blobs, int32_t* rec_n, float moe_tail_tau,
                                  int moe_tail_rank, float moe_singleton_tau, const uint16_t* gate_bf16) {
    if (rows <= 0 || k <= 0) return;
    if (rows > kDecodeRows || k > 16 || n_expert != 128)
        throw std::runtime_error("inkling2 router_moe_plan_ep2_balanced: unsupported geometry");
    const bool ep2 = (rank >= 0);
    const int bpct = ep2 ? ep2_bias_pct() : 100;
    const float tail_tau = effective_moe_tail_tau(moe_tail_tau);
    const int tail_rank = effective_moe_tail_rank(moe_tail_rank, k);
    const float singleton_tau = effective_moe_singleton_tau(moe_singleton_tau);
    const bool use_128 = router_128cta_enabled();
    const bool use_64 = !use_128 && router_64cta_enabled();
    const uint16_t* eff_bf16 = router_bf16_enabled() ? gate_bf16 : nullptr;
    auto launch = [&](auto ep2_tag) {
        constexpr bool kEp2 = decltype(ep2_tag)::value;
        if (use_128) {
            if (rows == 1) {
                bk::launch_pdl(router_moe_plan_ep2_balanced_128cta_kernel<1, kEp2>, dim3(128), dim3(192), 0,
                               (cudaStream_t) stream, x, gate, bias, rows, k, weight_scale, blobs, rank, logits, ids,
                               rw, ptr, start, n_groups, dst, tok, owner_mask, tally, rec_blobs, rec_n, done_cnt,
                               bpct, tail_tau, tail_rank, singleton_tau);
            } else if (rows <= 4) {
                bk::launch_pdl(router_moe_plan_ep2_balanced_128cta_kernel<4, kEp2>, dim3(128), dim3(192), 0,
                               (cudaStream_t) stream, x, gate, bias, rows, k, weight_scale, blobs, rank, logits, ids,
                               rw, ptr, start, n_groups, dst, tok, owner_mask, tally, rec_blobs, rec_n, done_cnt,
                               bpct, tail_tau, tail_rank, singleton_tau);
            } else if (rows <= 8) {
                bk::launch_pdl(router_moe_plan_ep2_balanced_128cta_kernel<8, kEp2>, dim3(128), dim3(192), 0,
                               (cudaStream_t) stream, x, gate, bias, rows, k, weight_scale, blobs, rank, logits, ids,
                               rw, ptr, start, n_groups, dst, tok, owner_mask, tally, rec_blobs, rec_n, done_cnt,
                               bpct, tail_tau, tail_rank, singleton_tau);
            } else {
                bk::launch_pdl(router_moe_plan_ep2_balanced_128cta_kernel<16, kEp2>, dim3(128), dim3(192), 0,
                               (cudaStream_t) stream, x, gate, bias, rows, k, weight_scale, blobs, rank, logits, ids,
                               rw, ptr, start, n_groups, dst, tok, owner_mask, tally, rec_blobs, rec_n, done_cnt,
                               bpct, tail_tau, tail_rank, singleton_tau);
            }
        } else if (use_64) {
            auto launch_64 = [&](auto bf16_tag) {
                constexpr bool kBf16 = decltype(bf16_tag)::value;
                if (rows == 1) {
                    bk::launch_pdl(router_moe_plan_ep2_balanced_kernel<1, kEp2, kBf16>, dim3(64), dim3(256), 0,
                                   (cudaStream_t) stream, x, gate, eff_bf16, bias, rows, k, weight_scale, blobs, rank,
                                   logits, ids, rw, ptr, start, n_groups, dst, tok, owner_mask, tally, rec_blobs,
                                   rec_n, done_cnt, bpct, tail_tau, tail_rank, singleton_tau);
                } else if (rows <= 4) {
                    bk::launch_pdl(router_moe_plan_ep2_balanced_kernel<4, kEp2, kBf16>, dim3(64), dim3(256), 0,
                                   (cudaStream_t) stream, x, gate, eff_bf16, bias, rows, k, weight_scale, blobs, rank,
                                   logits, ids, rw, ptr, start, n_groups, dst, tok, owner_mask, tally, rec_blobs,
                                   rec_n, done_cnt, bpct, tail_tau, tail_rank, singleton_tau);
                } else if (rows <= 8) {
                    bk::launch_pdl(router_moe_plan_ep2_balanced_kernel<8, kEp2, kBf16>, dim3(64), dim3(256), 0,
                                   (cudaStream_t) stream, x, gate, eff_bf16, bias, rows, k, weight_scale, blobs, rank,
                                   logits, ids, rw, ptr, start, n_groups, dst, tok, owner_mask, tally, rec_blobs,
                                   rec_n, done_cnt, bpct, tail_tau, tail_rank, singleton_tau);
                } else {
                    bk::launch_pdl(router_moe_plan_ep2_balanced_kernel<16, kEp2, kBf16>, dim3(64), dim3(256), 0,
                                   (cudaStream_t) stream, x, gate, eff_bf16, bias, rows, k, weight_scale, blobs, rank,
                                   logits, ids, rw, ptr, start, n_groups, dst, tok, owner_mask, tally, rec_blobs,
                                   rec_n, done_cnt, bpct, tail_tau, tail_rank, singleton_tau);
                }
            };
            if (eff_bf16) {
                launch_64(std::true_type{});
            } else {
                launch_64(std::false_type{});
            }
        } else {
            if (rows == 1) {
                bk::launch_pdl(router_moe_plan_ep2_balanced_32cta_kernel<1, kEp2>, dim3(32), dim3(192), 0,
                               (cudaStream_t) stream, x, gate, bias, rows, k, weight_scale, blobs, rank, logits, ids,
                               rw, ptr, start, n_groups, dst, tok, owner_mask, tally, rec_blobs, rec_n, done_cnt,
                               bpct, tail_tau, tail_rank, singleton_tau);
            } else if (rows <= 4) {
                bk::launch_pdl(router_moe_plan_ep2_balanced_32cta_kernel<4, kEp2>, dim3(32), dim3(192), 0,
                               (cudaStream_t) stream, x, gate, bias, rows, k, weight_scale, blobs, rank, logits, ids,
                               rw, ptr, start, n_groups, dst, tok, owner_mask, tally, rec_blobs, rec_n, done_cnt,
                               bpct, tail_tau, tail_rank, singleton_tau);
            } else if (rows <= 8) {
                bk::launch_pdl(router_moe_plan_ep2_balanced_32cta_kernel<8, kEp2>, dim3(32), dim3(192), 0,
                               (cudaStream_t) stream, x, gate, bias, rows, k, weight_scale, blobs, rank, logits, ids,
                               rw, ptr, start, n_groups, dst, tok, owner_mask, tally, rec_blobs, rec_n, done_cnt,
                               bpct, tail_tau, tail_rank, singleton_tau);
            } else {
                bk::launch_pdl(router_moe_plan_ep2_balanced_32cta_kernel<16, kEp2>, dim3(32), dim3(192), 0,
                               (cudaStream_t) stream, x, gate, bias, rows, k, weight_scale, blobs, rank, logits, ids,
                               rw, ptr, start, n_groups, dst, tok, owner_mask, tally, rec_blobs, rec_n, done_cnt,
                               bpct, tail_tau, tail_rank, singleton_tau);
            }
        }
    };
    if (ep2) {
        launch(std::true_type{});
    } else {
        launch(std::false_type{});
    }
    check("router_moe_plan_ep2_balanced");
}
#endif

}  // namespace basalt::models::inkling2
