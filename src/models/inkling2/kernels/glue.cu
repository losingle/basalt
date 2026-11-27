// src/models/inkling2/kernels/glue.cu - Inkling 2's fused glue for a decode window: the block-residual mixes with the norm
// and the q8_1 rounding of the products' inputs, the loop controllers (down, up, blend, norm and rounding), the attention
// preparation a key/value head a block, and the attention output's convolution with the residual and the MLP's mix
// (into the experts' activation rows).
//
// A block takes one row (or one row and head, or one stream and row), and no row's arithmetic reads another row's partial
// sums, so a row's bits do not depend on the rows beside it. A window's convolutions read the rows before them in the
// window and the ring for the positions before the window, and each row writes its own ring slot: a window of at most
// kDecodeRows rows touches distinct slots, and none of the kConv - 1 its rows read before it (kDecodeRows + kConv - 1 <=
// kConvRing).
#include "basalt/kernels/bf16_bits.hpp"
#if !defined(BASALT_HIP)
#include "basalt/kernels/expert_rows.hpp"
#endif
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "glue_common.cuh"
#include "prep.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace basalt::models::inkling2 {
namespace {

namespace bk = basalt::kernels;
using namespace glue_common;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("inkling2 ") + what + ": " + cudaGetErrorString(e));
}

#if !defined(__HIP_PLATFORM_AMD__)
// RMS norm of the thread-held row x with the thread-held weights w, into q8_1, or the experts' activation rows when `xh`
// is set (f16, or bf16 with `bf16`, at xh_pos), and fp32 when `f32` is set: the sum of squares each warp's, then the
// warps' in warp order. The kernel's last use of `red` (kWarpsB + 1 floats).
__device__ __forceinline__ void norm_out(const float (&x)[kPer], const float (&w)[kPer], float eps, void* q8, void* xh, bool bf16,
                                         float* f32, int r, float* red) {
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kPer; ++j) ss = fmaf(x[j], x[j], ss);
    ss = warp_sum(ss);
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) red[wp] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < kWarpsB; ++j) s += red[j];
        red[kWarpsB] = s;
    }
    __syncthreads();
    const float inv = rsqrtf(red[kWarpsB] / (float) kWidth + eps);
    float y[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        y[j] = x[j] * inv * w[j];
        if (f32) f32[(size_t) r * kWidth + threadIdx.x + j * kThreads] = y[j];
    }
    if (xh) {
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const size_t at = (size_t) r * kWidth + bk::xt::xh_pos(threadIdx.x + j * kThreads);
            if (bf16) static_cast<uint16_t*>(xh)[at] = __bfloat16_as_ushort(__float2bfloat16_rn(y[j]));
            else static_cast<uint16_t*>(xh)[at] = __half_as_ushort(__float2half_rn(y[j]));
        }
        return;
    }
    q8_store3(y, reinterpret_cast<Q81*>(q8) + (size_t) r * (kWidth / 32), wp, lane);
}
#endif
using prep::conv_in;

// ---- mixes -------------------------------------------------------------------------------------------------------------

// Block (row, output q): the mix scored by query q (or the last state), then its norm into q8_1, or the mix as it is.
// The older key/value cells of a visit's attention into L2 (MixNorm's kv_*), by a block of its own after the rows' that
// exits before the wait (so the rows' blocks reach their wait at once): its threads request 32 KiB pieces of the one or
// two runs (the ring may wrap) of the keys and of the values. Up to kKvAheadCells positions: a longer run does
// not stay in L2 through the projections and is read twice.
constexpr int kKvAheadCells = 256;
__device__ __forceinline__ void kv_read_ahead(const MixNorm& a) {
    const int p0 = a.kv_pos[0];
    if (a.ring_k && threadIdx.x < 3 * 3) {   // ring entry j = 1..3 positions back of the key, value and output rings
        const int j = threadIdx.x % 3 + 1, which = threadIdx.x / 3;
        const int pj = p0 - j;
        if (pj >= 0) {
            const int w = which == 2 ? kWidth : kKvHeads * kHeadDim;
            const float* ring = which == 0 ? a.ring_k : which == 1 ? a.ring_v : a.ring_a;
#if !defined(__HIP_PLATFORM_AMD__)
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(ring + (size_t) (pj % kConvRing) * w), "r"((unsigned) (w * 4))
                         : "memory");
#endif
        }
    }
    const int lo = a.kv_window > 0 ? max(0, p0 - a.kv_window + 1) : 0;
    const int n = p0 - lo;
    if (n <= 0 || n > kKvAheadCells) return;
    const int64_t c0 = lo % a.kv_cap, run1 = min((int64_t) n, a.kv_cap - c0), run2 = n - run1;
    const uint64_t b1 = (uint64_t) run1 * a.kv_cell, b2 = (uint64_t) run2 * a.kv_cell;
    constexpr uint64_t kPiece = 32768;
    const uint64_t n1 = (b1 + kPiece - 1) / kPiece, n2 = (b2 + kPiece - 1) / kPiece;
    for (uint64_t j = threadIdx.x; j < 2 * (n1 + n2); j += blockDim.x) {
        const char* base = (const char*) (j < n1 + n2 ? a.kv_k : a.kv_v);
        const uint64_t i = j % (n1 + n2);
        const uint64_t start = i < n1 ? (uint64_t) c0 * a.kv_cell + i * kPiece : (i - n1) * kPiece;
        const uint64_t end = i < n1 ? (uint64_t) c0 * a.kv_cell + b1 : b2;
        const uint64_t take = min(kPiece, end - start);
#if !defined(__HIP_PLATFORM_AMD__)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(base + start), "r"((unsigned) take) : "memory");
#endif
    }
}

__global__ void __launch_bounds__(kThreads) mix_norm_kernel(MixNorm a) {
    const int r = blockIdx.x, q = blockIdx.y, n = a.st.n;
    if (a.kv_k && r == (int) gridDim.x - 1) {   // the read-ahead's block: constant through the window, no wait
        if (q == 0) kv_read_ahead(a);
        return;
    }
    float qv[kPer], nw[kPer];   // the weights, read while the kernel before finishes
    if (a.queries) load_row(a.queries + (size_t) q * kWidth, qv);
    if (!a.mix_out) load_row(a.norm[q], nw);
    // and every state but the last: only the last one may be the kernel before's
    float v[kMaxMix][kPer];
#pragma unroll
    for (int i = 0; i < kMaxMix; ++i) {
        if (i >= n - 1) break;
#pragma unroll
        for (int j = 0; j < kPer; ++j) v[i][j] = a.st.s[i][(size_t) r * kWidth + threadIdx.x + j * kThreads];
    }
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    __shared__ float red[kMaxMix * 2 * (kWarpsB + 1)];
#pragma unroll
    for (int i = 0; i < kMaxMix; ++i)
        if (i == n - 1)
#pragma unroll
            for (int j = 0; j < kPer; ++j) v[i][j] = a.st.s[i][(size_t) r * kWidth + threadIdx.x + j * kThreads];
    float mixed[kPer];
    if (a.queries == nullptr) {   // the last state as it is (one output)
#pragma unroll
        for (int i = 0; i < kMaxMix; ++i)
            if (i == n - 1)
#pragma unroll
                for (int j = 0; j < kPer; ++j) mixed[j] = v[i][j];
    } else {
        mix_rows(v, n, qv, mixed, red);
    }
    if (a.mix_out) {
#pragma unroll
        for (int j = 0; j < kPer; ++j)
            a.mix_out[(size_t) q * a.out_stride + (size_t) r * kWidth + threadIdx.x + j * kThreads] = mixed[j];
        return;
    }
#if defined(__HIP_PLATFORM_AMD__)
    float* const f32 = a.norm_out_arr[q] ? a.norm_out_arr[q] : (q == 0 ? a.norm_out : nullptr);
    norm_q8(mixed, nw, a.eps, a.q8[q], f32, r, red);
#else
    norm_out(mixed, nw, a.eps, a.q8[q], nullptr, false, q == 0 ? a.norm_out : nullptr, r, red);
#endif
}

// ---- loop controllers --------------------------------------------------------------------------------------------------

// hid[s][r][o] = down_s[o] . [rms(dest_s[r]) | rms(msg_s[r])]: block (o0 / O, s) takes the O outputs o0.., warp w a
// slice of the 2 kWidth inputs (the first half of the warps dest's, the second msg's); each warp's dots and sums of squares
// over its slice, then the halves' sums in warp order, each half's dot scaled by its row's norm. A window's inputs are read
// once for O outputs; each output's sums are added in the same order whatever O is, so every O gives the same bits.
constexpr int kDownWarps = 8;
constexpr int kSlice = 2 * kWidth / kDownWarps;   // 576 inputs a warp
static_assert(kWidth % (kSlice / 2) == 0 && kSlice % 64 == 0, "a slice is whole pairs of every lane, inside one half");
// RMAX: the rows a launch takes at most (2, 4 or kDecodeRows). A lane loads all of its input pairs of up to 4 rows before
// their first sum; 8 rows take two such passes (registers).
template<int O, int RMAX>
__global__ void __launch_bounds__(kDownWarps * 32) ctrl_down_kernel(CtrlArgs a, int rows) {
    __shared__ float part[kDownWarps][O][RMAX][2];
    const int o0 = blockIdx.x * O, s = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool second = w >= kDownWarps / 2;
    const int c0 = (w % (kDownWarps / 2)) * kSlice;   // the slice's first channel in its half
    const float* in = second ? a.msg[s] : a.dest[s];
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(a.down[s] + (size_t) o0 * 2 * kWidth + (second ? kWidth : 0) + c0);
    // kIn of a lane's input pairs of every row are loaded before their sums, so the loads overlap instead of each waiting
    // for the one before it (a window's 8 rows were 72 loads in a row); the sums are added in the same order as one at a
    // time. The lane's weights are all read before pdl_wait, while the kernel before finishes.
    constexpr int kIn = 9;
    constexpr int kPass = RMAX < 4 ? RMAX : 4;   // rows whose inputs are loaded together
    constexpr int kIters = kSlice / 2 / (32 * kIn);
    static_assert((kSlice / 2) % (32 * kIn) == 0, "a lane's pairs split into whole batches");
    uint32_t wu[kIters][kIn][O];
#pragma unroll
    for (int it = 0; it < kIters; ++it)
#pragma unroll
        for (int b = 0; b < kIn; ++b)
#pragma unroll
            for (int j = 0; j < O; ++j) wu[it][b][j] = wr[(size_t) j * kWidth + lane + 32 * (it * kIn + b)];   // output o0 + j: 2 kWidth bf16, kWidth words
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    float dot[O][RMAX], sq[RMAX];
#pragma unroll
    for (int t = 0; t < RMAX; ++t) {
        sq[t] = 0.f;
#pragma unroll
        for (int j = 0; j < O; ++j) dot[j][t] = 0.f;
    }
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int i0 = lane + it * 32 * kIn;
#pragma unroll
        for (int h = 0; h < RMAX; h += kPass) {   // rows h.. h + kPass: their batch of inputs loaded, then summed
            float2 x[kIn][kPass];
#pragma unroll
            for (int b = 0; b < kIn; ++b)
#pragma unroll
                for (int t = 0; t < kPass; ++t)
                    if (h + t < rows) x[b][t] = reinterpret_cast<const float2*>(in + (size_t) (h + t) * kWidth + c0)[i0 + 32 * b];
#pragma unroll
            for (int b = 0; b < kIn; ++b) {
                float w0[O], w1[O];
#pragma unroll
                for (int j = 0; j < O; ++j) {
                    const uint32_t u = wu[it][b][j];
                    w0[j] = __uint_as_float(u << 16);
                    w1[j] = __uint_as_float(u & 0xffff0000u);
                }
#pragma unroll
                for (int t = 0; t < kPass; ++t) {
                    if (h + t < rows) {
#pragma unroll
                        for (int j = 0; j < O; ++j) dot[j][h + t] = fmaf(w1[j], x[b][t].y, fmaf(w0[j], x[b][t].x, dot[j][h + t]));
                        sq[h + t] = fmaf(x[b][t].y, x[b][t].y, fmaf(x[b][t].x, x[b][t].x, sq[h + t]));
                    }
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < RMAX; ++t) {
        if (t >= rows) break;
        const float q = warp_sum(sq[t]);
#pragma unroll
        for (int j = 0; j < O; ++j) {
            const float d = warp_sum(dot[j][t]);
            if (lane == 0) {
                part[w][j][t][0] = d;
                part[w][j][t][1] = q;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < rows * O) {
        const int t = threadIdx.x % rows, j = threadIdx.x / rows;
        float dd = 0.f, sd = 0.f, dm = 0.f, sm = 0.f;
#pragma unroll
        for (int k = 0; k < kDownWarps / 2; ++k) {
            dd += part[k][j][t][0];
            sd += part[k][j][t][1];
            dm += part[kDownWarps / 2 + k][j][t][0];
            sm += part[kDownWarps / 2 + k][j][t][1];
        }
        a.scratch[((size_t) s * kDecodeRows + t) * a.rank + o0 + j] =
            dd * rsqrtf(sd / (float) kWidth + 1e-6f) + dm * rsqrtf(sm / (float) kWidth + 1e-6f);
    }
}

// One level of warp_sum's butterfly (mask M) over a lane's L values, keeping half: the lane with bit M set keeps the upper
// half, its partner the lower, each adding the other's copy (a + b is b + a: warp_sum's bits for every value it keeps).
template <int L, int M, int N>
__device__ __forceinline__ void butterfly_halve(float (&v)[N], int lane) {
    static_assert(L % 2 == 0 && L <= N);
    const bool up = lane & M;
#pragma unroll
    for (int i = 0; i < L / 2; ++i) {
        const float lo = v[i], hi = v[i + L / 2];
        const float send = up ? lo : hi, keep = up ? hi : lo;
        v[i] = keep + __shfl_xor_sync(0xffffffffu, send, M);
    }
}

// ctrl_down_kernel's sums for a wide window: block (o0 / O, s, r0 / RMAX) holds its O outputs' weights in shared memory, so
// a window's inputs are read once for O outputs instead of 2 (the inputs, not the dots, bound the wide windows). Each lane,
// warp and output adds the same products in the same order as ctrl_down_kernel: the same bits.
template<int O, int RMAX>
__global__ void __launch_bounds__(kDownWarps * 32) ctrl_down_wide_kernel(CtrlArgs a, int rows_all) {
    extern __shared__ uint32_t sw[];   // [O][kWidth]: output o0 + j's 2 kWidth bf16
    __shared__ float part[kDownWarps][O][RMAX][2];
    const int r0 = (int) blockIdx.z * RMAX;
    const int rows = min(RMAX, rows_all - r0);
    const int o0 = blockIdx.x * O, s = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool second = w >= kDownWarps / 2;
    const int c0 = (w % (kDownWarps / 2)) * kSlice;
    {   // the weights, before pdl_wait (constant)
        const uint4* src = reinterpret_cast<const uint4*>(a.down[s] + (size_t) o0 * 2 * kWidth);
        uint4* dst = reinterpret_cast<uint4*>(sw);
        for (int i = threadIdx.x; i < O * kWidth / 4; i += kDownWarps * 32) dst[i] = src[i];
    }
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    __syncthreads();
    const float* in = (second ? a.msg[s] : a.dest[s]) + (size_t) r0 * kWidth;
    const uint32_t* wr = sw + ((second ? kWidth : 0) + c0) / 2;
    constexpr int kIn = 9;
    constexpr int kPass = RMAX < 4 ? RMAX : 4;
    static_assert(kSlice / 2 == 32 * kIn, "a lane's pairs are one batch");
    if constexpr (RMAX == 16) {
        if (rows == RMAX) {
            // every row present: the same chains unpredicated, row t's O dots and its square sum at v[t (O + 1)..], then
            // warp_sum's levels 16, 8, 4, 2 each keeping half the values (one row's in the end, row bits 3..0 = lane bits
            // 4..1) and level 1 whole
            constexpr int V = O + 1;
            float v[RMAX * V];
#pragma unroll
            for (int i = 0; i < RMAX * V; ++i) v[i] = 0.f;
#pragma unroll
            for (int h = 0; h < RMAX; h += kPass) {
                float2 x[kIn][kPass];
#pragma unroll
                for (int b = 0; b < kIn; ++b)
#pragma unroll
                    for (int t = 0; t < kPass; ++t) x[b][t] = reinterpret_cast<const float2*>(in + (size_t) (h + t) * kWidth + c0)[lane + 32 * b];
#pragma unroll
                for (int b = 0; b < kIn; ++b) {
#pragma unroll
                    for (int t = 0; t < kPass; ++t)
                        v[(h + t) * V + O] = fmaf(x[b][t].y, x[b][t].y, fmaf(x[b][t].x, x[b][t].x, v[(h + t) * V + O]));
#pragma unroll
                    for (int j = 0; j < O; ++j) {
                        const uint32_t u = wr[(size_t) j * kWidth + lane + 32 * b];
                        const float w0 = __uint_as_float(u << 16), w1 = __uint_as_float(u & 0xffff0000u);
#pragma unroll
                        for (int t = 0; t < kPass; ++t)
                            v[(h + t) * V + j] = fmaf(w1, x[b][t].y, fmaf(w0, x[b][t].x, v[(h + t) * V + j]));
                    }
                }
            }
            butterfly_halve<RMAX * V, 16>(v, lane);
            butterfly_halve<RMAX * V / 2, 8>(v, lane);
            butterfly_halve<RMAX * V / 4, 4>(v, lane);
            butterfly_halve<RMAX * V / 8, 2>(v, lane);
#pragma unroll
            for (int i = 0; i < V; ++i) v[i] += __shfl_xor_sync(0xffffffffu, v[i], 1);
            if (!(lane & 1)) {
                const int t = (lane & 16 ? 8 : 0) + (lane & 8 ? 4 : 0) + (lane & 4 ? 2 : 0) + (lane & 2 ? 1 : 0);
#pragma unroll
                for (int j = 0; j < O; ++j) {
                    part[w][j][t][0] = v[j];
                    part[w][j][t][1] = v[O];
                }
            }
            __syncthreads();
            for (int i = threadIdx.x; i < rows * O; i += kDownWarps * 32) {
                const int t = i % rows, j = i / rows;
                float dd = 0.f, sd = 0.f, dm = 0.f, sm = 0.f;
#pragma unroll
                for (int k = 0; k < kDownWarps / 2; ++k) {
                    dd += part[k][j][t][0];
                    sd += part[k][j][t][1];
                    dm += part[kDownWarps / 2 + k][j][t][0];
                    sm += part[kDownWarps / 2 + k][j][t][1];
                }
                a.scratch[((size_t) s * kBatchRows + r0 + t) * a.rank + o0 + j] =
                    dd * rsqrtf(sd / (float) kWidth + 1e-6f) + dm * rsqrtf(sm / (float) kWidth + 1e-6f);
            }
            return;
        }
    }
    float dot[O][RMAX], sq[RMAX];
#pragma unroll
    for (int t = 0; t < RMAX; ++t) {
        sq[t] = 0.f;
#pragma unroll
        for (int j = 0; j < O; ++j) dot[j][t] = 0.f;
    }
#pragma unroll
    for (int h = 0; h < RMAX; h += kPass) {
        float2 x[kIn][kPass];
#pragma unroll
        for (int b = 0; b < kIn; ++b)
#pragma unroll
            for (int t = 0; t < kPass; ++t)
                if (h + t < rows) x[b][t] = reinterpret_cast<const float2*>(in + (size_t) (h + t) * kWidth + c0)[lane + 32 * b];
#pragma unroll
        for (int b = 0; b < kIn; ++b) {
#pragma unroll
            for (int t = 0; t < kPass; ++t)
                if (h + t < rows) sq[h + t] = fmaf(x[b][t].y, x[b][t].y, fmaf(x[b][t].x, x[b][t].x, sq[h + t]));
#pragma unroll
            for (int j = 0; j < O; ++j) {
                const uint32_t u = wr[(size_t) j * kWidth + lane + 32 * b];
                const float w0 = __uint_as_float(u << 16), w1 = __uint_as_float(u & 0xffff0000u);
#pragma unroll
                for (int t = 0; t < kPass; ++t)
                    if (h + t < rows) dot[j][h + t] = fmaf(w1, x[b][t].y, fmaf(w0, x[b][t].x, dot[j][h + t]));
            }
        }
    }
#pragma unroll
    for (int t = 0; t < RMAX; ++t) {
        if (t >= rows) break;
        const float q = warp_sum(sq[t]);
#pragma unroll
        for (int j = 0; j < O; ++j) {
            const float d = warp_sum(dot[j][t]);
            if (lane == 0) {
                part[w][j][t][0] = d;
                part[w][j][t][1] = q;
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < rows * O; i += kDownWarps * 32) {
        const int t = i % rows, j = i / rows;
        float dd = 0.f, sd = 0.f, dm = 0.f, sm = 0.f;
#pragma unroll
        for (int k = 0; k < kDownWarps / 2; ++k) {
            dd += part[k][j][t][0];
            sd += part[k][j][t][1];
            dm += part[kDownWarps / 2 + k][j][t][0];
            sm += part[kDownWarps / 2 + k][j][t][1];
        }
        a.scratch[((size_t) s * kBatchRows + r0 + t) * a.rank + o0 + j] =
            dd * rsqrtf(sd / (float) kWidth + 1e-6f) + dm * rsqrtf(sm / (float) kWidth + 1e-6f);
    }
}

// gf[s][r][i] = up_s[i] . hid[s][r] for the 2 kWidth rows of up_s: eight lanes a row (rank / 8 values each), 32 rows a
// block.
#if defined(__HIP_PLATFORM_AMD__)
template<int O, int RMAX>
__global__ void __launch_bounds__(kDownWarps * 32) ctrl_down_hip_kernel(CtrlArgs a, int rows) {
    static_assert(kSlice == 576, "ctrl_down_hip_kernel expects kSlice == 576 (512 + 64)");
    __shared__ float part[kDownWarps][O][RMAX][2];
    const int o0 = (int) blockIdx.x * O, s = (int) blockIdx.y, w = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31;
    const bool second = w >= kDownWarps / 2;
    const int c0 = (w % (kDownWarps / 2)) * kSlice;
    const float* in = second ? a.msg[s] : a.dest[s];
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(a.down[s] + (size_t) o0 * 2 * kWidth + (second ? kWidth : 0) + c0);
    // Vectorized weight pre-load: 4 x uint2 (16 bf16s = 512 elems/warp) + 1 x uint32_t (2 bf16s = 64 elems/warp) = 576.
    uint2 wu4[4][O];
    uint32_t wut[O];
#pragma unroll
    for (int j = 0; j < O; ++j) {
        const uint32_t* wrj = wr + (size_t) j * kWidth;
        const uint2* wrj2 = reinterpret_cast<const uint2*>(wrj);
#pragma unroll
        for (int k = 0; k < 4; ++k) wu4[k][j] = wrj2[k * 32 + lane];
        wut[j] = wrj[256 + lane];
    }
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    float dot[O][RMAX], sq[RMAX];
#pragma unroll
    for (int t = 0; t < RMAX; ++t) {
        sq[t] = 0.f;
#pragma unroll
        for (int j = 0; j < O; ++j) dot[j][t] = 0.f;
    }
#pragma unroll
    for (int t = 0; t < RMAX; ++t) {
        if (t >= rows) break;
        const float* row_in = in + (size_t) t * kWidth + c0;
        const float4* xp4 = reinterpret_cast<const float4*>(row_in);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 xv = xp4[k * 32 + lane];
            sq[t] = fmaf(xv.w, xv.w, fmaf(xv.z, xv.z, fmaf(xv.y, xv.y, fmaf(xv.x, xv.x, sq[t]))));
#pragma unroll
            for (int j = 0; j < O; ++j) {
                const uint2 u = wu4[k][j];
                const float w0 = __uint_as_float(u.x << 16);
                const float w1 = __uint_as_float(u.x & 0xffff0000u);
                const float w2 = __uint_as_float(u.y << 16);
                const float w3 = __uint_as_float(u.y & 0xffff0000u);
                dot[j][t] = fmaf(w3, xv.w, fmaf(w2, xv.z, fmaf(w1, xv.y, fmaf(w0, xv.x, dot[j][t]))));
            }
        }
        const float2 xt = reinterpret_cast<const float2*>(row_in)[256 + lane];
        sq[t] = fmaf(xt.y, xt.y, fmaf(xt.x, xt.x, sq[t]));
#pragma unroll
        for (int j = 0; j < O; ++j) {
            const uint32_t u = wut[j];
            const float w0 = __uint_as_float(u << 16);
            const float w1 = __uint_as_float(u & 0xffff0000u);
            dot[j][t] = fmaf(w1, xt.y, fmaf(w0, xt.x, dot[j][t]));
        }
    }
#pragma unroll
    for (int t = 0; t < RMAX; ++t) {
        if (t >= rows) break;
        const float q = warp_sum(sq[t]);
#pragma unroll
        for (int j = 0; j < O; ++j) {
            const float d = warp_sum(dot[j][t]);
            if (lane == 0) {
                part[w][j][t][0] = d;
                part[w][j][t][1] = q;
            }
        }
    }
    lds_barrier();
    if ((int) threadIdx.x < rows * O) {
        const int t = (int) threadIdx.x % rows, j = (int) threadIdx.x / rows;
        float dd = 0.f, sd = 0.f, dm = 0.f, sm = 0.f;
#pragma unroll
        for (int k = 0; k < kDownWarps / 2; ++k) {
            dd += part[k][j][t][0];
            sd += part[k][j][t][1];
            dm += part[kDownWarps / 2 + k][j][t][0];
            sm += part[kDownWarps / 2 + k][j][t][1];
        }
        a.scratch[((size_t) s * kDecodeRows + t) * a.rank + o0 + j] =
            dd * rsqrtf(sd / (float) kWidth + 1e-6f) + dm * rsqrtf(sm / (float) kWidth + 1e-6f);
    }
}

template<int RANK, int RMAX>
__global__ void __launch_bounds__(256) ctrl_up_hip_kernel(CtrlArgs a, int rows) {
    static_assert(RANK == 64 || RANK == 128, "ctrl_up_hip_kernel: rank 64 or 128");
    constexpr int kPer = RANK / 8;
    constexpr int kWords = kPer / 2;
    constexpr int kStride = kPer + 2;   // even (10 or 18): 8-byte aligned for ds_load_b64, 0 bank conflicts
    __shared__ __align__(16) float hs[RMAX][8 * kStride];
    __shared__ __align__(16) float out_s[RMAX][32];
    const int s = (int) blockIdx.y;
    const int local_row = (int) threadIdx.x >> 3;
    const int row = (int) blockIdx.x * 32 + local_row, part = (int) threadIdx.x & 7;
    const uint4* ur4 = reinterpret_cast<const uint4*>(a.up[s] + (size_t) row * RANK + part * kPer);
    uint32_t w[kWords];
    const uint4 w0 = row < 2 * kWidth ? ur4[0] : make_uint4(0u, 0u, 0u, 0u);
    w[0] = w0.x;
    w[1] = w0.y;
    w[2] = w0.z;
    w[3] = w0.w;
    if constexpr (RANK == 128) {
        const uint4 w1 = row < 2 * kWidth ? ur4[1] : make_uint4(0u, 0u, 0u, 0u);
        w[4] = w1.x;
        w[5] = w1.y;
        w[6] = w1.z;
        w[7] = w1.w;
    }
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const float* hid = a.scratch + (size_t) s * kDecodeRows * RANK;
    for (int i = (int) threadIdx.x; i < rows * RANK; i += 256) {
        const int t = i / RANK, idx = i % RANK, p = idx / kPer, q = idx % kPer;
        hs[t][p * kStride + q] = hid[i];
    }
    lds_barrier();
    float acc[RMAX];
#pragma unroll
    for (int t = 0; t < RMAX; ++t) acc[t] = 0.f;
    if (row < 2 * kWidth) {
#pragma unroll
        for (int k = 0; k < kWords; ++k) {
            const uint32_t u = w[k];
            const float u0 = __uint_as_float(u << 16), u1 = __uint_as_float(u & 0xffff0000u);
            const int kk = part * kStride + 2 * k;
#pragma unroll
            for (int t = 0; t < RMAX; ++t) {
                if (t >= rows) break;
                const float2 hv = *reinterpret_cast<const float2*>(&hs[t][kk]);
                acc[t] = fmaf(u1, hv.y, fmaf(u0, hv.x, acc[t]));
            }
        }
    }
#pragma unroll
    for (int t = 0; t < RMAX; ++t) {
        if (t >= rows) break;
        float v = acc[t];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        if (part == 0) out_s[t][local_row] = v;
    }
    lds_barrier();
    float* gf = a.scratch + (size_t) kMaxStreams * kDecodeRows * RANK;
    const int base_row = (int) blockIdx.x * 32;
    if ((int) threadIdx.x < rows * 8) {
        const int t = (int) threadIdx.x >> 3;
        const int q4 = (int) threadIdx.x & 7;
        *reinterpret_cast<float4*>(&gf[((size_t) s * kDecodeRows + t) * 2 * kWidth + base_row + q4 * 4]) =
            *reinterpret_cast<const float4*>(&out_s[t][q4 * 4]);
    }
}

// Per-device BSS zero-initialized per-stream arrival + generation counters for ctrl_all_hip_kernel.
// Padded to 64 B per stream to avoid cross-stream false sharing; self-resetting on every barrier so
// hipGraph replays and arbitrary call sequences never hang or drift.
constexpr int kCtrlAllBlocks = kWidth / 32;   // 72 exact Q8_1 blocks per stream
static_assert(kCtrlAllBlocks == 72, "ctrl_all_hip_kernel expects kWidth == 2304 (72 blocks)");
__device__ uint32_t g_ctrl_sync[kMaxStreams][16];

template<int NBLOCKS = kCtrlAllBlocks>
__device__ __forceinline__ void ctrl_stream_barrier(int s) {
    // Drain ALL warps' SCOPE_DEV global stores (hid_base / ss_base) to GL2 BEFORE workgroup barrier!
    // All cross-CTA consumers read via SCOPE_AGENT (GL2-coherent, L0/L1-bypass), so zero global_inv is needed (ginv=0).
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_storecnt 0x0\n\ts_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait 0xffff" ::: "memory");
#else
    __threadfence();
    __syncthreads();
#endif
    if (threadIdx.x == 0) {
        uint32_t* const arr_ptr = &g_ctrl_sync[s][0];
        uint32_t* const gen_ptr = &g_ctrl_sync[s][1];
        const uint32_t g = __hip_atomic_load(gen_ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const uint32_t prev = __hip_atomic_fetch_add(arr_ptr, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u == (uint32_t) NBLOCKS) {
            __hip_atomic_store(arr_ptr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(gen_ptr, g + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while (__hip_atomic_load(gen_ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == g) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
                asm volatile("s_sleep 1" ::: "memory");
#endif
            }
        }
    }
    lds_barrier();
}

// Single-launch co-resident fused controller kernel on gfx1201 (rank == 64):
//   grid = (72, streams, 1), block = (128, 1, 1) -> 72 CTAs (streams=1) or 216 CTAs (streams=3),
//   strictly <= 96 VGPRs & <= 4.5 KiB LDS -> guaranteed co-resident on 64 CUs (up to 256+ CTAs), ginv=0.
// Stage 1 (CTAs 0..63): ctrl_down with pipelined uint4/float4 loads -> a.scratch[hid].
// Stage 2 (CTAs 0..71): ctrl_up (32 channels = 1 Q8_1 block) + tanh blend (in-register y) -> deterministic partial ss.
// Stage 3 (CTAs 0..71): deterministic 72-block ss sum -> RMSNorm + optional FP32 norm_out_arr & packed uint32_t Q8_1 store.
// Stage 4 (optional, streams == 1 && FUSE_ROUTER): ctrl_stream_barrier(0) + CTAs 0..63 fused 128-expert router & EP1/EP2 planner.
// Row-independent and bitwise-identical across rows = 1..8.
template<int RMAX, bool FUSE_ROUTER = false, bool EP2 = false>
__global__ void __launch_bounds__(128, 4) ctrl_all_hip_kernel(CtrlArgs a, int rows, int bias_pct = 100) {
    constexpr int kRank = 64;
    constexpr int kHalfSlice = kWidth / 2;   // 1152 channels per warp (2 warps for dest, 2 for msg)
    static_assert(kHalfSlice == 1152, "ctrl_all_hip_kernel expects kWidth == 2304");

    constexpr int kTileRows = (RMAX <= 8) ? RMAX : 8;
    struct Stage123Shmem {
        union {
            float part[4][kTileRows][2];       // Stage 1: 4 warps x <=8 rows x (dot, sq) = 256 B
            float hs[kTileRows][kRank];        // Stage 2: cached hid[<=8][64] = 2048 B
        } u;
        float sh_g[kTileRows][32];             // Stage 2: 1024 B
        float sh_f[kTileRows][32];             // Stage 2: 1024 B
    };
    struct DummyRtr { char pad; };
    using RtrShmemT = typename std::conditional<FUSE_ROUTER, RouterStageShmem<RMAX>, DummyRtr>::type;
    __shared__ __align__(16) union {
        Stage123Shmem s123;
        RtrShmemT rtr;
    } sh;
    auto& u = sh.s123.u;
    auto& sh_g = sh.s123.sh_g;
    auto& sh_f = sh.s123.sh_f;

    const int b = (int) blockIdx.x;          // 0..71
    const int s = (int) blockIdx.y;          // 0..streams-1
    const int tid = (int) threadIdx.x;       // 0..127
    const int w = tid >> 5;                  // 0..3
    const int lane = tid & 31;               // 0..31
    const int c_base = b * 32;

    static_assert(kCtrlAllBlocks <= 2 * kWidth, "ss_buf fits in ctrl_scratch_floats");
    float* const hid_base = a.scratch + (size_t) s * kDecodeRows * kRank;
    float* const ss_base = a.scratch + (size_t) kMaxStreams * kDecodeRows * kRank +
                           (size_t) s * kDecodeRows * kCtrlAllBlocks;
    float* const f32_out = a.norm_out_arr[s] ? a.norm_out_arr[s] : (s == 0 ? a.norm_out : nullptr);
    const float nw = a.norm[s][c_base + lane];   // pre-load norm weight once into 1 VGPR

    for (int r_off = 0; r_off < rows; r_off += 8) {
        const int c_rows = (RMAX <= 8) ? rows : ((rows - r_off < 8) ? (rows - r_off) : 8);

        // ---- Stage 1: ctrl_down (CTAs 0..63 compute 1 rank dim each) ----
        if (b < kRank) {
            const bool second = (w >= 2);
            const int c0 = (w & 1) * kHalfSlice;
            const float* const in_ptr = (second ? a.msg[s] : a.dest[s]) + (size_t) r_off * kWidth;
            const uint32_t* const wr = reinterpret_cast<const uint32_t*>(
                a.down[s] + (size_t) b * (2 * kWidth) + (second ? kWidth : 0) + c0);
            const uint2* const wr2 = reinterpret_cast<const uint2*>(wr);
            uint2 wu[9];
#pragma unroll
            for (int j = 0; j < 9; ++j) wu[j] = wr2[j * 32 + lane];

#pragma clang loop unroll(disable)
            for (int t = 0; t < c_rows; ++t) {
                const float4* const xp4 = reinterpret_cast<const float4*>(in_ptr + (size_t) t * kWidth + c0);
                const float4 x0 = xp4[0 * 32 + lane];
                const float4 x1 = xp4[1 * 32 + lane];
                const float4 x2 = xp4[2 * 32 + lane];
                const float4 x3 = xp4[3 * 32 + lane];
                float sq = 0.f, dot = 0.f;
                auto acc4 = [&](const float4& xv, const uint2& wv) {
                    sq = fmaf(xv.w, xv.w, fmaf(xv.z, xv.z, fmaf(xv.y, xv.y, fmaf(xv.x, xv.x, sq))));
                    dot = fmaf(__uint_as_float(wv.y & 0xffff0000u), xv.w,
                          fmaf(__uint_as_float(wv.y << 16),         xv.z,
                          fmaf(__uint_as_float(wv.x & 0xffff0000u), xv.y,
                          fmaf(__uint_as_float(wv.x << 16),         xv.x, dot))));
                };
                acc4(x0, wu[0]);
                acc4(x1, wu[1]);
                const float4 x4 = xp4[4 * 32 + lane];
                const float4 x5 = xp4[5 * 32 + lane];
                const float4 x6 = xp4[6 * 32 + lane];
                const float4 x7 = xp4[7 * 32 + lane];
                const float4 x8 = xp4[8 * 32 + lane];
                acc4(x2, wu[2]);
                acc4(x3, wu[3]);
                acc4(x4, wu[4]);
                acc4(x5, wu[5]);
                acc4(x6, wu[6]);
                acc4(x7, wu[7]);
                acc4(x8, wu[8]);

                const float qsum = warp_sum(sq);
                const float dsum = warp_sum(dot);
                if (lane == 0) {
                    u.part[w][t][0] = dsum;
                    u.part[w][t][1] = qsum;
                }
            }
            lds_barrier();
            if (tid < c_rows) {
                const float dd = u.part[0][tid][0] + u.part[1][tid][0];
                const float sd = u.part[0][tid][1] + u.part[1][tid][1];
                const float dm = u.part[2][tid][0] + u.part[3][tid][0];
                const float sm = u.part[2][tid][1] + u.part[3][tid][1];
                const float hv =
                    dd * rsqrtf(sd / (float) kWidth + 1e-6f) + dm * rsqrtf(sm / (float) kWidth + 1e-6f);
                __hip_atomic_store(&hid_base[(size_t) tid * kRank + b], hv, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }

        ctrl_stream_barrier(s);

        // ---- Stage 2a: ctrl_up for 32 channels (c_base..c_base+31), gain then forget ----
        for (int i = tid; i < c_rows * kRank; i += 128) {
            u.hs[i >> 6][i & 63] = __hip_atomic_load(&hid_base[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        lds_barrier();

        const int ch = tid >> 2;
        const int part = tid & 3;
        {
            const uint4* const ug4 = reinterpret_cast<const uint4*>(
                a.up[s] + (size_t) (c_base + ch) * kRank + part * 16);
            const uint4 g0 = ug4[0];
            const uint4 g1 = ug4[1];
            const uint32_t gw[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
            float acc[kTileRows];
#pragma unroll
            for (int t = 0; t < kTileRows; ++t) acc[t] = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float w0 = __uint_as_float(gw[k] << 16);
                const float w1 = __uint_as_float(gw[k] & 0xffff0000u);
                const int kk = part * 16 + 2 * k;
#pragma unroll
                for (int t = 0; t < kTileRows; ++t) {
                    if (t >= c_rows) break;
                    const float2 hv = *reinterpret_cast<const float2*>(&u.hs[t][kk]);
                    acc[t] = fmaf(w1, hv.y, fmaf(w0, hv.x, acc[t]));
                }
            }
#pragma unroll
            for (int t = 0; t < kTileRows; ++t) {
                if (t >= c_rows) break;
                float v = acc[t];
                v += shfl_xor_full(v, 1);
                v += shfl_xor_full(v, 2);
                if (part == 0) sh_g[t][ch] = v;
            }
        }
        {
            const uint4* const uf4 = reinterpret_cast<const uint4*>(
                a.up[s] + (size_t) (kWidth + c_base + ch) * kRank + part * 16);
            const uint4 f0 = uf4[0];
            const uint4 f1 = uf4[1];
            const uint32_t fw[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
            float acc[kTileRows];
#pragma unroll
            for (int t = 0; t < kTileRows; ++t) acc[t] = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float w0 = __uint_as_float(fw[k] << 16);
                const float w1 = __uint_as_float(fw[k] & 0xffff0000u);
                const int kk = part * 16 + 2 * k;
#pragma unroll
                for (int t = 0; t < kTileRows; ++t) {
                    if (t >= c_rows) break;
                    const float2 hv = *reinterpret_cast<const float2*>(&u.hs[t][kk]);
                    acc[t] = fmaf(w1, hv.y, fmaf(w0, hv.x, acc[t]));
                }
            }
#pragma unroll
            for (int t = 0; t < kTileRows; ++t) {
                if (t >= c_rows) break;
                float v = acc[t];
                v += shfl_xor_full(v, 1);
                v += shfl_xor_full(v, 2);
                if (part == 0) sh_f[t][ch] = v;
            }
        }
        lds_barrier();

        // ---- Stage 2b: Blend in registers (4 warps split rows t = w, w + 4) + deterministic partial ss ----
        constexpr int kRowsPerWarp = (RMAX <= 4) ? 1 : 2;
        float y_reg[kRowsPerWarp];
#pragma unroll
        for (int ri = 0; ri < kRowsPerWarp; ++ri) {
            const int t = w + ri * 4;
            if (t < c_rows) {
                const float de = a.dest[s][(size_t) (r_off + t) * kWidth + c_base + lane];
                const float ms = a.msg[s][(size_t) (r_off + t) * kWidth + c_base + lane];
                const float g = tanhf(sh_g[t][lane]);
                const float f = tanhf(sh_f[t][lane]);
                const float yv = (1.f - f) * de + g * ms;
                y_reg[ri] = yv;
                const float pss = warp_sum(yv * yv);
                if (lane == 0) {
                    __hip_atomic_store(&ss_base[(size_t) t * kCtrlAllBlocks + b], pss, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
        }

        ctrl_stream_barrier(s);

        // ---- Stage 3: Deterministic 72-block ss sum -> RMSNorm + Q8_1 store directly from y_reg ----
#pragma unroll
        for (int ri = 0; ri < kRowsPerWarp; ++ri) {
            const int t = w + ri * 4;
            if (t < c_rows) {
                const float* const ss_row = ss_base + (size_t) t * kCtrlAllBlocks;
                float s0 = __hip_atomic_load(&ss_row[lane],      __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                float s1 = __hip_atomic_load(&ss_row[lane + 32], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                float s2 = (lane < 8)
                    ? __hip_atomic_load(&ss_row[lane + 64], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)
                    : 0.f;
                const float total_ss = warp_sum((s0 + s1) + s2);
                const float inv = rsqrtf(total_ss / (float) kWidth + a.eps);
                const float yn = y_reg[ri] * inv * nw;
                if (f32_out) {
                    if constexpr (FUSE_ROUTER) {
                        __hip_atomic_store(&f32_out[(size_t) (r_off + t) * kWidth + c_base + lane], yn,
                                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    } else {
                        f32_out[(size_t) (r_off + t) * kWidth + c_base + lane] = yn;
                    }
                }
                if (a.q8[s]) {
                    Q81* const blk = reinterpret_cast<Q81*>(a.q8[s]) + (size_t) (r_off + t) * kCtrlAllBlocks + b;
                    q8_store1_hip(yn, blk, lane);
                }
            }
        }
        if constexpr (RMAX <= 8) {
            break;
        } else if (r_off + 8 < rows) {
            ctrl_stream_barrier(s);
            lds_barrier();
        }
    }

    // ---- Stage 4 (optional, streams == 1): Fused 64-CTA 128-expert router + EP1/EP2 planner ----
    if constexpr (FUSE_ROUTER) {
        ctrl_stream_barrier(0);
        if (b >= 64) return;
        router_ep_stage_128_hip<RMAX, EP2>(f32_out, a.router, rows, bias_pct, b * 2, tid, sh.rtr);
    }
}

__device__ __forceinline__ void f32_to_bf16_pair(float v, uint16_t& hi, uint16_t& lo) {
    hi = bk::bf16_from_f32(v);
    const float v_hi = __uint_as_float(static_cast<uint32_t>(hi) << 16);
    lo = bk::bf16_from_f32(v - v_hi);
}

// Single-launch co-resident BF16 WMMA fused controller kernel on gfx1201 (rank == 64):
//   grid = (72, streams, 1), block = (128, 1, 1), __launch_bounds__(128, 6).
// TWO_TERM=true uses 2-term BF16 residual split (x_hi + x_lo) reusing the already-loaded BF16 weights in VGPRs
// for FP32-grade accuracy (<2e-5) with 0 extra weight HBM reads; TWO_TERM=false uses 1-term BF16 for A/B.
// Stage 1 (all 72 CTAs active): half = b/36 (0=dest, 1=msg), o_grp = (b%36)&3, ks = (b%36)>>2 (c0 = ks*256).
//   Coalesced 8-lanes-per-row (512B/burst) weight preloads overlap activation conversion & barrier latency.
// Stage 2a (all 72 CTAs): reduce 9 sq_part + 9 dot_part for both halves -> s_hs_hi / s_hs_lo, then 4 parallel
//   BF16 WMMAs (w=0,1 gain; w=2,3 forget) -> out_sh.gf.g / out_sh.gf.f.
// Stages 2b, 3, and 4 (Router): identical to ctrl_all_hip_kernel.
template<int RMAX, bool FUSE_ROUTER = false, bool EP2 = false, bool TWO_TERM = true>
__global__ void __launch_bounds__(128, 6) ctrl_all_wmma_hip_kernel(CtrlArgs a, int rows, int bias_pct = 100) {
    using bf16x8_t = short __attribute__((ext_vector_type(8)));
    using f32x8_t = float __attribute__((ext_vector_type(8)));
    constexpr int kRank = 64;
    constexpr int kKSlices = kWidth / 128;   // 18 slices of 128 channels (1 pass/warp, 2 o_groups)
    static_assert(kWidth == 2304 && kKSlices == 18 && kCtrlAllBlocks == 72,
                  "ctrl_all_wmma_hip_kernel expects kWidth == 2304");

    constexpr size_t kSqPerStream = (size_t) 2 * kDecodeRows * kKSlices;
    constexpr size_t kDotPerStream = (size_t) 2 * kDecodeRows * kKSlices * kRank;
    constexpr size_t kSsPerStream = (size_t) kDecodeRows * kCtrlAllBlocks;
    static_assert(kMaxStreams * (kSqPerStream + kDotPerStream + kSsPerStream) <=
                      (size_t) kMaxStreams * kDecodeRows * (kRank + 2 * kWidth),
                  "ctrl_all_wmma_hip_kernel scratch exceeds ctrl_scratch_floats");

    constexpr int kTileRows = (RMAX <= 8) ? RMAX : 8;
    struct Stage123WmmaShmem {
        union {
            struct {
                uint16_t hi[4][kTileRows][40];                      // 2,560 B (stride 40 u16 = 80 B, 16B aligned, 0 bank conflicts)
                uint16_t lo[TWO_TERM ? 4 : 1][TWO_TERM ? kTileRows : 1][TWO_TERM ? 40 : 1];   // 2,560 B (or 2 B)
            } sx;
            struct {
                float part[4][kTileRows][32];                       // 4,096 B
            } red1;
            struct {
                float s_inv[2][kTileRows];                          // 64 B
                uint16_t s_hs_hi[kTileRows][72];                    // 1,152 B
                uint16_t s_hs_lo[TWO_TERM ? kTileRows : 1][TWO_TERM ? 72 : 1];   // 1,152 B (or 2 B)
            } s2a;
        } u;
        float sq_sh[4][kTileRows];    // 128 B
        struct {
            float g[kTileRows][32];    // 1,024 B
            float f[kTileRows][32];    // 1,024 B
        } gf;
        uint4 tbuf[4][16][2];          // 2,048 B (separate from gf -> saves Stage 2a barrier)
    };
    static_assert(sizeof(Stage123WmmaShmem) <= 10240,
                  "Stage123WmmaShmem must stay <= 10 KiB for >= 6 CTAs/WGP co-residency");
    struct DummyRtr { char pad; };
    using RtrShmemT = typename std::conditional<FUSE_ROUTER, RouterStageShmem<RMAX>, DummyRtr>::type;
    __shared__ __align__(16) union {
        Stage123WmmaShmem s123;
        RtrShmemT rtr;
    } sh;
    auto& u = sh.s123.u;
    auto& sh_g = sh.s123.gf.g;
    auto& sh_f = sh.s123.gf.f;

    const int b = (int) blockIdx.x;          // 0..71
    const int s = (int) blockIdx.y;          // 0..streams-1
    const int tid = (int) threadIdx.x;       // 0..127
    const int w = tid >> 5;                  // 0..3
    const int lane = tid & 31;               // 0..31
    const int m_lane = lane & 15;            // 0..15
    const int k_half = lane >> 4;            // 0..1
    const int r_sub = lane >> 3;             // 0..3
    const int k_chk = lane & 7;              // 0..7
    const int c_base = b * 32;

    float* const sq_part = a.scratch + (size_t) s * kSqPerStream;
    float* const dot_part = a.scratch + (size_t) kMaxStreams * kSqPerStream + (size_t) s * kDotPerStream;
    float* const ss_base = a.scratch + (size_t) kMaxStreams * (kSqPerStream + kDotPerStream) + (size_t) s * kSsPerStream;
    float* const f32_out = a.norm_out_arr[s] ? a.norm_out_arr[s] : (s == 0 ? a.norm_out : nullptr);

    auto load_f4_agent = [](const float* __restrict__ p) -> float4 {
        const uint64_t* __restrict__ p64 = reinterpret_cast<const uint64_t*>(p);
        const uint64_t u0 = __hip_atomic_load(p64 + 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const uint64_t u1 = __hip_atomic_load(p64 + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const float2 f0 = __builtin_bit_cast(float2, u0);
        const float2 f1 = __builtin_bit_cast(float2, u1);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    };

    for (int r_off = 0; r_off < rows; r_off += 8) {
        const int c_rows = (RMAX <= 8) ? rows : ((rows - r_off < 8) ? (rows - r_off) : 8);

        // ---- Stage 1: ctrl_down (all 72 CTAs active: 2 halves x 18 k-slices x 2 o_groups, single 32-ch pass) ----
        {
            const int half = b / 36;        // 0 = dest, 1 = msg
            const int rem = b % 36;         // 0..35
            const int o_grp2 = rem & 1;     // 0 -> rank 0..31, 1 -> rank 32..63
            const int ks = rem >> 1;        // 0..17 -> 128 channels
            const int c_w = ks * 128 + w * 32;
            const int r_sub4 = lane >> 2;   // 0..7
            const int k_chk4 = lane & 3;    // 0..3
            const float* const in_ptr = (half == 0 ? a.dest[s] : a.msg[s]) + (size_t) r_off * kWidth;
            const uint16_t* const w_base =
                a.down[s] + (size_t) (o_grp2 * 32 + r_sub4) * (2 * kWidth) + (half ? kWidth : 0) + c_w + k_chk4 * 8;
            const uint4 wa = *reinterpret_cast<const uint4*>(w_base + (size_t) 0 * (2 * kWidth));
            const uint4 wb = *reinterpret_cast<const uint4*>(w_base + (size_t) 8 * (2 * kWidth));
            const uint4 wc = *reinterpret_cast<const uint4*>(w_base + (size_t) 16 * (2 * kWidth));
            const uint4 wd = *reinterpret_cast<const uint4*>(w_base + (size_t) 24 * (2 * kWidth));
            f32x8_t acc0{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            f32x8_t acc1{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma clang loop unroll(disable)
            for (int t = 0; t < c_rows; ++t) {
                const float xv = in_ptr[(size_t) t * kWidth + c_w + lane];
                if (o_grp2 == 0) {
                    const float qsum = warp_sum(xv * xv);
                    if (lane == 0) sh.s123.sq_sh[w][t] = qsum;
                }
                if constexpr (TWO_TERM) {
                    uint16_t hi16, lo16;
                    f32_to_bf16_pair(xv, hi16, lo16);
                    u.sx.hi[w][t][lane] = hi16;
                    u.sx.lo[w][t][lane] = lo16;
                } else {
                    u.sx.hi[w][t][lane] = bk::bf16_from_f32(xv);
                }
            }
            __syncwarp();

#pragma clang loop unroll(disable)
            for (int kt = 0; kt < 2; ++kt) {
                const int loc_off = kt * 16 + k_half * 8;
                if ((lane & 2) == 2 * kt) {
                    const int kh = lane & 1;
                    sh.s123.tbuf[w][r_sub4][kh] = wa;
                    sh.s123.tbuf[w][8 + r_sub4][kh] = wb;
                }
                __syncwarp();
                {
                    const bf16x8_t bx0 = __builtin_bit_cast(bf16x8_t, sh.s123.tbuf[w][m_lane][k_half]);
                    bf16x8_t ax_hi{};
                    if (m_lane < c_rows) {
                        ax_hi = __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(&u.sx.hi[w][m_lane][loc_off]));
                    }
                    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ax_hi, bx0, acc0);
                    if constexpr (TWO_TERM) {
                        __builtin_amdgcn_sched_barrier(0);
                        bf16x8_t ax_lo{};
                        if (m_lane < c_rows) {
                            ax_lo = __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(&u.sx.lo[w][m_lane][loc_off]));
                        }
                        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ax_lo, bx0, acc0);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);

                if ((lane & 2) == 2 * kt) {
                    const int kh = lane & 1;
                    sh.s123.tbuf[w][r_sub4][kh] = wc;
                    sh.s123.tbuf[w][8 + r_sub4][kh] = wd;
                }
                __syncwarp();
                {
                    const bf16x8_t bx1 = __builtin_bit_cast(bf16x8_t, sh.s123.tbuf[w][m_lane][k_half]);
                    bf16x8_t ax_hi{};
                    if (m_lane < c_rows) {
                        ax_hi = __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(&u.sx.hi[w][m_lane][loc_off]));
                    }
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ax_hi, bx1, acc1);
                    if constexpr (TWO_TERM) {
                        __builtin_amdgcn_sched_barrier(0);
                        bf16x8_t ax_lo{};
                        if (m_lane < c_rows) {
                            ax_lo = __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(&u.sx.lo[w][m_lane][loc_off]));
                        }
                        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ax_lo, bx1, acc1);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }

            lds_barrier();
            if (k_half == 0) {
#pragma unroll
                for (int t = 0; t < kTileRows; ++t) {
                    if (t < c_rows) {
                        u.red1.part[w][t][m_lane] = acc0[t];
                        u.red1.part[w][t][16 + m_lane] = acc1[t];
                    }
                }
            }
            lds_barrier();

            for (int i = tid; i < c_rows * 32; i += 128) {
                const int t = i >> 5;
                const int o_in = i & 31;
                const float dp = (u.red1.part[0][t][o_in] + u.red1.part[1][t][o_in]) +
                                 (u.red1.part[2][t][o_in] + u.red1.part[3][t][o_in]);
                __hip_atomic_store(
                    &dot_part[((size_t) half * kDecodeRows + t) * (kKSlices * kRank) + ks * kRank + o_grp2 * 32 + o_in],
                    dp, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            if (o_grp2 == 0 && tid < c_rows) {
                const float sqp = (sh.s123.sq_sh[0][tid] + sh.s123.sq_sh[1][tid]) +
                                  (sh.s123.sq_sh[2][tid] + sh.s123.sq_sh[3][tid]);
                __hip_atomic_store(&sq_part[((size_t) half * kDecodeRows + tid) * kKSlices + ks],
                                   sqp, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }

        const int is_forget = w >> 1;
        const int ch_grp = w & 1;
        const uint16_t* const up_coal_ptr =
            a.up[s] + (size_t) ((is_forget ? kWidth : 0) + c_base + ch_grp * 16 + r_sub) * kRank + k_chk * 8;
        const uint4 wu0 = *reinterpret_cast<const uint4*>(up_coal_ptr + (size_t) 0 * kRank);
        const uint4 wu1 = *reinterpret_cast<const uint4*>(up_coal_ptr + (size_t) 4 * kRank);
        const uint4 wu2 = *reinterpret_cast<const uint4*>(up_coal_ptr + (size_t) 8 * kRank);
        const uint4 wu3 = *reinterpret_cast<const uint4*>(up_coal_ptr + (size_t) 12 * kRank);
        const float nw = a.norm[s][c_base + lane];

        ctrl_stream_barrier(s);

        // ---- Stage 2a: overlap 18 sq_part + 18 float4 dot_part loads -> s_hs_hi/lo[8][72] -> 4 parallel WMMAs ----
        if (tid < 16) {
            const int half = tid >> 3;
            const int t = tid & 7;
            if (t < c_rows) {
                float sq_tot = 0.f;
#pragma unroll
                for (int ks = 0; ks < kKSlices; ++ks) {
                    sq_tot += __hip_atomic_load(&sq_part[((size_t) half * kDecodeRows + t) * kKSlices + ks],
                                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                u.s2a.s_inv[half][t] = rsqrtf(sq_tot / (float) kWidth + 1e-6f);
            }
        }
        float4 dd4 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 dm4 = make_float4(0.f, 0.f, 0.f, 0.f);
        const int t_d = tid >> 4;
        const int o4 = (tid & 15) * 4;
        if (t_d < c_rows) {
#pragma unroll
            for (int ks = 0; ks < kKSlices; ++ks) {
                const float4 a4 = load_f4_agent(&dot_part[((size_t) 0 * kDecodeRows + t_d) * (kKSlices * kRank) + ks * kRank + o4]);
                const float4 b4 = load_f4_agent(&dot_part[((size_t) 1 * kDecodeRows + t_d) * (kKSlices * kRank) + ks * kRank + o4]);
                dd4.x += a4.x; dd4.y += a4.y; dd4.z += a4.z; dd4.w += a4.w;
                dm4.x += b4.x; dm4.y += b4.y; dm4.z += b4.z; dm4.w += b4.w;
            }
        }
        lds_barrier();

        if (t_d < c_rows) {
            const float inv0 = u.s2a.s_inv[0][t_d];
            const float inv1 = u.s2a.s_inv[1][t_d];
            const float hv0 = dd4.x * inv0 + dm4.x * inv1;
            const float hv1 = dd4.y * inv0 + dm4.y * inv1;
            const float hv2 = dd4.z * inv0 + dm4.z * inv1;
            const float hv3 = dd4.w * inv0 + dm4.w * inv1;
            if constexpr (TWO_TERM) {
                uint16_t h0, l0, h1, l1, h2, l2, h3, l3;
                f32_to_bf16_pair(hv0, h0, l0);
                f32_to_bf16_pair(hv1, h1, l1);
                f32_to_bf16_pair(hv2, h2, l2);
                f32_to_bf16_pair(hv3, h3, l3);
                *reinterpret_cast<uint2*>(&u.s2a.s_hs_hi[t_d][o4]) = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16),
                                                                                 (uint32_t) h2 | ((uint32_t) h3 << 16));
                *reinterpret_cast<uint2*>(&u.s2a.s_hs_lo[t_d][o4]) = make_uint2((uint32_t) l0 | ((uint32_t) l1 << 16),
                                                                                 (uint32_t) l2 | ((uint32_t) l3 << 16));
            } else {
                const uint16_t h0 = bk::bf16_from_f32(hv0);
                const uint16_t h1 = bk::bf16_from_f32(hv1);
                const uint16_t h2 = bk::bf16_from_f32(hv2);
                const uint16_t h3 = bk::bf16_from_f32(hv3);
                *reinterpret_cast<uint2*>(&u.s2a.s_hs_hi[t_d][o4]) = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16),
                                                                                 (uint32_t) h2 | ((uint32_t) h3 << 16));
            }
        }
        lds_barrier();

        {
            f32x8_t acc{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma clang loop unroll(disable)
            for (int kt = 0; kt < 4; ++kt) {
                if ((lane & 6) == 2 * kt) {
                    const int kh = lane & 1;
                    sh.s123.tbuf[w][0 + r_sub][kh] = wu0;
                    sh.s123.tbuf[w][4 + r_sub][kh] = wu1;
                    sh.s123.tbuf[w][8 + r_sub][kh] = wu2;
                    sh.s123.tbuf[w][12 + r_sub][kh] = wu3;
                }
                __syncwarp();
                const int k_off = kt * 16 + k_half * 8;
                const bf16x8_t bx = __builtin_bit_cast(bf16x8_t, sh.s123.tbuf[w][m_lane][k_half]);
                bf16x8_t ax_hi{};
                if (m_lane < c_rows) {
                    ax_hi = __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(&u.s2a.s_hs_hi[m_lane][k_off]));
                }
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ax_hi, bx, acc);
                if constexpr (TWO_TERM) {
                    __builtin_amdgcn_sched_barrier(0);
                    bf16x8_t ax_lo{};
                    if (m_lane < c_rows) {
                        ax_lo = __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(&u.s2a.s_hs_lo[m_lane][k_off]));
                    }
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ax_lo, bx, acc);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            if (k_half == 0) {
                float (*const dst_sh)[32] = is_forget ? sh_f : sh_g;
                const int ch_out = ch_grp * 16 + m_lane;
#pragma unroll
                for (int t = 0; t < kTileRows; ++t) {
                    if (t < c_rows) dst_sh[t][ch_out] = acc[t];
                }
            }
        }
        lds_barrier();

        // ---- Stage 2b: Blend in registers (4 warps split rows t = w, w + 4) + deterministic partial ss ----
        constexpr int kRowsPerWarp = (RMAX <= 4) ? 1 : 2;
        float y_reg[kRowsPerWarp];
#pragma unroll
        for (int ri = 0; ri < kRowsPerWarp; ++ri) {
            const int t = w + ri * 4;
            if (t < c_rows) {
                const float de = a.dest[s][(size_t) (r_off + t) * kWidth + c_base + lane];
                const float ms = a.msg[s][(size_t) (r_off + t) * kWidth + c_base + lane];
                const float g = fast_tanhf(sh_g[t][lane]);
                const float f = fast_tanhf(sh_f[t][lane]);
                const float yv = (1.f - f) * de + g * ms;
                y_reg[ri] = yv;
                const float pss = warp_sum(yv * yv);
                if (lane == 0) {
                    __hip_atomic_store(&ss_base[(size_t) t * kCtrlAllBlocks + b], pss,
                                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
        }

        ctrl_stream_barrier(s);

        // ---- Stage 3: Deterministic 72-block ss sum -> RMSNorm + Q8_1 store directly from y_reg ----
#pragma unroll
        for (int ri = 0; ri < kRowsPerWarp; ++ri) {
            const int t = w + ri * 4;
            if (t < c_rows) {
                const float* const ss_row = ss_base + (size_t) t * kCtrlAllBlocks;
                float s0 = __hip_atomic_load(&ss_row[lane],      __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                float s1 = __hip_atomic_load(&ss_row[lane + 32], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                float s2 = (lane < 8)
                    ? __hip_atomic_load(&ss_row[lane + 64], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)
                    : 0.f;
                const float total_ss = warp_sum((s0 + s1) + s2);
                const float inv = rsqrtf(total_ss / (float) kWidth + a.eps);
                const float yn = y_reg[ri] * inv * nw;
                if (f32_out) {
                    if constexpr (FUSE_ROUTER) {
                        __hip_atomic_store(&f32_out[(size_t) (r_off + t) * kWidth + c_base + lane], yn,
                                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    } else {
                        f32_out[(size_t) (r_off + t) * kWidth + c_base + lane] = yn;
                    }
                }
                if (a.q8[s]) {
                    Q81* const blk = reinterpret_cast<Q81*>(a.q8[s]) + (size_t) (r_off + t) * kCtrlAllBlocks + b;
                    q8_store1_hip(yn, blk, lane);
                }
            }
        }
        if constexpr (RMAX <= 8) {
            break;
        } else if (r_off + 8 < rows) {
            ctrl_stream_barrier(s);
            lds_barrier();
        }
    }

    // ---- Stage 4 (optional, streams == 1): Fused 64-CTA 128-expert router + EP1/EP2 planner ----
    if constexpr (FUSE_ROUTER) {
        ctrl_stream_barrier(0);
        if (b >= 64) return;
        router_ep_stage_128_hip<RMAX, EP2>(f32_out, a.router, rows, bias_pct, b * 2, tid, sh.rtr);
    }
}

// 36-CTA/stream co-resident BF16 WMMA fused controller kernel on gfx1201 (rank == 64):
//   grid = (36, streams, 1), block = (128, 1, 1) -> 36 CTAs (streams=1) or 108 CTAs (streams=3).
//   Halves CTA count, input activation loads (2x reuse across 32 rank dims), barrier participants (36 vs 72),
//   and ss_base atomics (36 vs 72), while Stage 4 (optional, streams==1) runs 32-CTA 4-expert/CTA router.
template<int RMAX, bool FUSE_ROUTER = false, bool EP2 = false, bool TWO_TERM = true>
__global__ void __launch_bounds__(128, 6) ctrl_all_wmma_36_hip_kernel(CtrlArgs a, int rows, int bias_pct = 100) {
    using bf16x8_t = short __attribute__((ext_vector_type(8)));
    using f32x8_t = float __attribute__((ext_vector_type(8)));
    constexpr int kGridBlocks = 36;
    constexpr int kRank = 64;
    constexpr int kKSlices = kWidth / 256;   // 9 slices of 256 channels
    static_assert(kWidth == 2304 && kKSlices == 9 && kCtrlAllBlocks == 72,
                  "ctrl_all_wmma_36_hip_kernel expects kWidth == 2304");

    constexpr size_t kSqPerStream = (size_t) 2 * kDecodeRows * kKSlices;
    constexpr size_t kDotPerStream = (size_t) 2 * kDecodeRows * kKSlices * kRank;
    constexpr size_t kSsPerStream = (size_t) kDecodeRows * kGridBlocks;

    constexpr int kTileRows = (RMAX <= 8) ? RMAX : 8;
    struct Stage123Wmma36Shmem {
        union {
            struct {
                uint16_t hi[4][kTileRows][40];                      // 2,560 B
                uint16_t lo[TWO_TERM ? 4 : 1][TWO_TERM ? kTileRows : 1][TWO_TERM ? 40 : 1];   // 2,560 B (or 2 B)
            } sx;
            struct {
                float part[4][kTileRows][32];                       // 4,096 B
            } red1;
            struct {
                float s_inv[2][kTileRows];                          // 64 B
                uint16_t s_hs_hi[kTileRows][72];                    // 1,152 B
                uint16_t s_hs_lo[TWO_TERM ? kTileRows : 1][TWO_TERM ? 72 : 1];   // 1,152 B (or 2 B)
            } s2a;
        } u;
        float sq_sh[4][kTileRows];    // 128 B
        struct {
            float g[kTileRows][64];    // 2,048 B
            union {
                float f[kTileRows][64];    // 2,048 B
                uint4 tbuf[4][16][2];      // 2,048 B
            } f_or_tbuf;
        } out_sh;
    };
    static_assert(sizeof(Stage123Wmma36Shmem) <= 10240,
                  "Stage123Wmma36Shmem must stay <= 10 KiB for >= 6 CTAs/WGP co-residency");
    struct DummyRtr { char pad; };
    using RtrShmemT = typename std::conditional<FUSE_ROUTER, RouterStageShmem<RMAX>, DummyRtr>::type;
    __shared__ __align__(16) union {
        Stage123Wmma36Shmem s123;
        RtrShmemT rtr;
    } sh;
    auto& u = sh.s123.u;

    const int b = (int) blockIdx.x;          // 0..35
    const int s = (int) blockIdx.y;          // 0..streams-1
    const int tid = (int) threadIdx.x;       // 0..127
    const int w = tid >> 5;                  // 0..3
    const int lane = tid & 31;               // 0..31
    const int m_lane = lane & 15;            // 0..15
    const int k_half = lane >> 4;            // 0..1
    const int c_base = b * 64;

    float* const sq_part = a.scratch + (size_t) s * kSqPerStream;
    float* const dot_part = a.scratch + (size_t) kMaxStreams * kSqPerStream + (size_t) s * kDotPerStream;
    float* const ss_base = a.scratch + (size_t) kMaxStreams * (kSqPerStream + kDotPerStream) + (size_t) s * kSsPerStream;
    float* const f32_out = a.norm_out_arr[s] ? a.norm_out_arr[s] : (s == 0 ? a.norm_out : nullptr);

    for (int r_off = 0; r_off < rows; r_off += 8) {
        const int c_rows = (RMAX <= 8) ? rows : ((rows - r_off < 8) ? (rows - r_off) : 8);

        // ---- Stage 1: ctrl_down (all 36 CTAs active: 2 halves x 9 k-slices x 2 o_groups2, 2x32-ch passes) ----
        {
            const int half = b / 18;        // 0 = dest, 1 = msg
            const int rem = b % 18;         // 0..17
            const int o_grp2 = rem & 1;     // 0 -> rank 0..31, 1 -> rank 32..63
            const int ks = rem >> 1;        // 0..8 -> 256 channels
            const int c_w = ks * 256 + w * 64;
            const int r_sub4 = lane >> 2;   // 0..7
            const int k_chk4 = lane & 3;    // 0..3
            const float* const in_ptr = (half == 0 ? a.dest[s] : a.msg[s]) + (size_t) r_off * kWidth;
            const uint16_t* const w_base =
                a.down[s] + (size_t) (o_grp2 * 32 + r_sub4) * (2 * kWidth) + (half ? kWidth : 0) + c_w + k_chk4 * 8;
            f32x8_t acc0{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            f32x8_t acc1{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma clang loop unroll(disable)
            for (int p = 0; p < 2; ++p) {
                const int c_p = c_w + p * 32;
                const uint16_t* const w_p_ptr = w_base + p * 32;
                const uint4 wa = *reinterpret_cast<const uint4*>(w_p_ptr + (size_t) 0 * (2 * kWidth));
                const uint4 wb = *reinterpret_cast<const uint4*>(w_p_ptr + (size_t) 8 * (2 * kWidth));
                const uint4 wc = *reinterpret_cast<const uint4*>(w_p_ptr + (size_t) 16 * (2 * kWidth));
                const uint4 wd = *reinterpret_cast<const uint4*>(w_p_ptr + (size_t) 24 * (2 * kWidth));
#pragma clang loop unroll(disable)
                for (int t = 0; t < c_rows; ++t) {
                    const float xv = in_ptr[(size_t) t * kWidth + c_p + lane];
                    if (o_grp2 == 0) {
                        const float qsum = warp_sum(xv * xv);
                        if (lane == 0) {
                            if (p == 0) sh.s123.sq_sh[w][t] = qsum;
                            else sh.s123.sq_sh[w][t] += qsum;
                        }
                    }
                    if constexpr (TWO_TERM) {
                        uint16_t hi16, lo16;
                        f32_to_bf16_pair(xv, hi16, lo16);
                        u.sx.hi[w][t][lane] = hi16;
                        u.sx.lo[w][t][lane] = lo16;
                    } else {
                        u.sx.hi[w][t][lane] = bk::bf16_from_f32(xv);
                    }
                }
                __syncwarp();

#pragma clang loop unroll(disable)
                for (int kt = 0; kt < 2; ++kt) {
                    const int loc_off = kt * 16 + k_half * 8;
                    if ((lane & 2) == 2 * kt) {
                        const int kh = lane & 1;
                        sh.s123.out_sh.f_or_tbuf.tbuf[w][r_sub4][kh] = wa;
                        sh.s123.out_sh.f_or_tbuf.tbuf[w][8 + r_sub4][kh] = wb;
                    }
                    __syncwarp();
                    {
                        const bf16x8_t bx0 = __builtin_bit_cast(bf16x8_t, sh.s123.out_sh.f_or_tbuf.tbuf[w][m_lane][k_half]);
                        bf16x8_t ax_hi{};
                        if (m_lane < c_rows) {
                            ax_hi = __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(&u.sx.hi[w][m_lane][loc_off]));
                        }
                        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ax_hi, bx0, acc0);
                        if constexpr (TWO_TERM) {
                            __builtin_amdgcn_sched_barrier(0);
                            bf16x8_t ax_lo{};
                            if (m_lane < c_rows) {
                                ax_lo = __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(&u.sx.lo[w][m_lane][loc_off]));
                            }
                            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ax_lo, bx0, acc0);
                        }
                    }
                    __builtin_amdgcn_sched_barrier(0);

                    if ((lane & 2) == 2 * kt) {
                        const int kh = lane & 1;
                        sh.s123.out_sh.f_or_tbuf.tbuf[w][r_sub4][kh] = wc;
                        sh.s123.out_sh.f_or_tbuf.tbuf[w][8 + r_sub4][kh] = wd;
                    }
                    __syncwarp();
                    {
                        const bf16x8_t bx1 = __builtin_bit_cast(bf16x8_t, sh.s123.out_sh.f_or_tbuf.tbuf[w][m_lane][k_half]);
                        bf16x8_t ax_hi{};
                        if (m_lane < c_rows) {
                            ax_hi = __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(&u.sx.hi[w][m_lane][loc_off]));
                        }
                        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ax_hi, bx1, acc1);
                        if constexpr (TWO_TERM) {
                            __builtin_amdgcn_sched_barrier(0);
                            bf16x8_t ax_lo{};
                            if (m_lane < c_rows) {
                                ax_lo = __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(&u.sx.lo[w][m_lane][loc_off]));
                            }
                            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ax_lo, bx1, acc1);
                        }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
                if (p == 0) __syncwarp();
            }

            lds_barrier();
            if (k_half == 0) {
#pragma unroll
                for (int t = 0; t < kTileRows; ++t) {
                    if (t < c_rows) {
                        u.red1.part[w][t][m_lane] = acc0[t];
                        u.red1.part[w][t][16 + m_lane] = acc1[t];
                    }
                }
            }
            lds_barrier();
            for (int i = tid; i < c_rows * 32; i += 128) {
                const int t = i >> 5;
                const int o_in = i & 31;
                const float dp = (u.red1.part[0][t][o_in] + u.red1.part[1][t][o_in]) +
                                 (u.red1.part[2][t][o_in] + u.red1.part[3][t][o_in]);
                __hip_atomic_store(
                    &dot_part[((size_t) half * kDecodeRows + t) * (kKSlices * kRank) + ks * kRank +
                              o_grp2 * 32 + o_in],
                    dp, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            if (o_grp2 == 0 && tid < c_rows) {
                const float sqp = (sh.s123.sq_sh[0][tid] + sh.s123.sq_sh[1][tid]) +
                                  (sh.s123.sq_sh[2][tid] + sh.s123.sq_sh[3][tid]);
                __hip_atomic_store(&sq_part[((size_t) half * kDecodeRows + tid) * kKSlices + ks],
                                   sqp, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }

        const int r_sub = lane >> 3;
        const int k_chk = lane & 7;
        const int c_w_up = c_base + w * 16;
        const uint16_t* const up_g_ptr = a.up[s] + (size_t) (c_w_up + r_sub) * kRank + k_chk * 8;
        const uint16_t* const up_f_ptr = a.up[s] + (size_t) (kWidth + c_w_up + r_sub) * kRank + k_chk * 8;
        uint4 wu0 = *reinterpret_cast<const uint4*>(up_g_ptr + (size_t) 0 * kRank);
        uint4 wu1 = *reinterpret_cast<const uint4*>(up_g_ptr + (size_t) 4 * kRank);
        uint4 wu2 = *reinterpret_cast<const uint4*>(up_g_ptr + (size_t) 8 * kRank);
        uint4 wu3 = *reinterpret_cast<const uint4*>(up_g_ptr + (size_t) 12 * kRank);
        const int c_blk_base = c_base + (w >> 1) * 32;
        const float nw = a.norm[s][c_blk_base + lane];

        ctrl_stream_barrier<kGridBlocks>(s);

        // ---- Stage 2a: overlap 9 sq_part + 9 float4 dot_part loads -> s_hs_hi/lo[8][72], then gain & forget WMMAs ----
        if (tid < 16) {
            const int half = tid >> 3;
            const int t = tid & 7;
            if (t < c_rows) {
                float sq_tot = 0.f;
#pragma unroll
                for (int ks = 0; ks < kKSlices; ++ks) {
                    sq_tot += __hip_atomic_load(&sq_part[((size_t) half * kDecodeRows + t) * kKSlices + ks],
                                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                u.s2a.s_inv[half][t] = rsqrtf(sq_tot / (float) kWidth + 1e-6f);
            }
        }
        auto load_f4_agent_36 = [](const float* __restrict__ p) -> float4 {
            const uint64_t* __restrict__ p64 = reinterpret_cast<const uint64_t*>(p);
            const uint64_t u0 = __hip_atomic_load(p64 + 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const uint64_t u1 = __hip_atomic_load(p64 + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const float2 f0 = __builtin_bit_cast(float2, u0);
            const float2 f1 = __builtin_bit_cast(float2, u1);
            return make_float4(f0.x, f0.y, f1.x, f1.y);
        };
        float4 dd4 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 dm4 = make_float4(0.f, 0.f, 0.f, 0.f);
        const int t_d = tid >> 4;
        const int o4 = (tid & 15) * 4;
        if (t_d < c_rows) {
#pragma unroll
            for (int ks = 0; ks < kKSlices; ++ks) {
                const float4 a4 = load_f4_agent_36(&dot_part[((size_t) 0 * kDecodeRows + t_d) * (kKSlices * kRank) + ks * kRank + o4]);
                const float4 b4 = load_f4_agent_36(&dot_part[((size_t) 1 * kDecodeRows + t_d) * (kKSlices * kRank) + ks * kRank + o4]);
                dd4.x += a4.x; dd4.y += a4.y; dd4.z += a4.z; dd4.w += a4.w;
                dm4.x += b4.x; dm4.y += b4.y; dm4.z += b4.z; dm4.w += b4.w;
            }
        }
        lds_barrier();

        if (t_d < c_rows) {
            const float inv0 = u.s2a.s_inv[0][t_d];
            const float inv1 = u.s2a.s_inv[1][t_d];
            const float hv0 = dd4.x * inv0 + dm4.x * inv1;
            const float hv1 = dd4.y * inv0 + dm4.y * inv1;
            const float hv2 = dd4.z * inv0 + dm4.z * inv1;
            const float hv3 = dd4.w * inv0 + dm4.w * inv1;
            if constexpr (TWO_TERM) {
                uint16_t h0, l0, h1, l1, h2, l2, h3, l3;
                f32_to_bf16_pair(hv0, h0, l0);
                f32_to_bf16_pair(hv1, h1, l1);
                f32_to_bf16_pair(hv2, h2, l2);
                f32_to_bf16_pair(hv3, h3, l3);
                *reinterpret_cast<uint2*>(&u.s2a.s_hs_hi[t_d][o4]) = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16),
                                                                                 (uint32_t) h2 | ((uint32_t) h3 << 16));
                *reinterpret_cast<uint2*>(&u.s2a.s_hs_lo[t_d][o4]) = make_uint2((uint32_t) l0 | ((uint32_t) l1 << 16),
                                                                                 (uint32_t) l2 | ((uint32_t) l3 << 16));
            } else {
                const uint16_t h0 = bk::bf16_from_f32(hv0);
                const uint16_t h1 = bk::bf16_from_f32(hv1);
                const uint16_t h2 = bk::bf16_from_f32(hv2);
                const uint16_t h3 = bk::bf16_from_f32(hv3);
                *reinterpret_cast<uint2*>(&u.s2a.s_hs_hi[t_d][o4]) = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16),
                                                                                 (uint32_t) h2 | ((uint32_t) h3 << 16));
            }
        }
        lds_barrier();

        {
            f32x8_t acc_g{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma clang loop unroll(disable)
            for (int kt = 0; kt < 4; ++kt) {
                if ((lane & 6) == 2 * kt) {
                    const int kh = lane & 1;
                    sh.s123.out_sh.f_or_tbuf.tbuf[w][0 + r_sub][kh] = wu0;
                    sh.s123.out_sh.f_or_tbuf.tbuf[w][4 + r_sub][kh] = wu1;
                    sh.s123.out_sh.f_or_tbuf.tbuf[w][8 + r_sub][kh] = wu2;
                    sh.s123.out_sh.f_or_tbuf.tbuf[w][12 + r_sub][kh] = wu3;
                }
                __syncwarp();
                const int k_off = kt * 16 + k_half * 8;
                const bf16x8_t bx = __builtin_bit_cast(bf16x8_t, sh.s123.out_sh.f_or_tbuf.tbuf[w][m_lane][k_half]);
                bf16x8_t ax_hi{};
                if (m_lane < c_rows) {
                    ax_hi = __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(&u.s2a.s_hs_hi[m_lane][k_off]));
                }
                acc_g = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ax_hi, bx, acc_g);
                if constexpr (TWO_TERM) {
                    __builtin_amdgcn_sched_barrier(0);
                    bf16x8_t ax_lo{};
                    if (m_lane < c_rows) {
                        ax_lo = __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(&u.s2a.s_hs_lo[m_lane][k_off]));
                    }
                    acc_g = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ax_lo, bx, acc_g);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            wu0 = *reinterpret_cast<const uint4*>(up_f_ptr + (size_t) 0 * kRank);
            wu1 = *reinterpret_cast<const uint4*>(up_f_ptr + (size_t) 4 * kRank);
            wu2 = *reinterpret_cast<const uint4*>(up_f_ptr + (size_t) 8 * kRank);
            wu3 = *reinterpret_cast<const uint4*>(up_f_ptr + (size_t) 12 * kRank);
            if (k_half == 0) {
                const int ch_out = w * 16 + m_lane;
#pragma unroll
                for (int t = 0; t < kTileRows; ++t) {
                    if (t < c_rows) sh.s123.out_sh.g[t][ch_out] = acc_g[t];
                }
            }
        }
        {
            f32x8_t acc_f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma clang loop unroll(disable)
            for (int kt = 0; kt < 4; ++kt) {
                if ((lane & 6) == 2 * kt) {
                    const int kh = lane & 1;
                    sh.s123.out_sh.f_or_tbuf.tbuf[w][0 + r_sub][kh] = wu0;
                    sh.s123.out_sh.f_or_tbuf.tbuf[w][4 + r_sub][kh] = wu1;
                    sh.s123.out_sh.f_or_tbuf.tbuf[w][8 + r_sub][kh] = wu2;
                    sh.s123.out_sh.f_or_tbuf.tbuf[w][12 + r_sub][kh] = wu3;
                }
                __syncwarp();
                const int k_off = kt * 16 + k_half * 8;
                const bf16x8_t bx = __builtin_bit_cast(bf16x8_t, sh.s123.out_sh.f_or_tbuf.tbuf[w][m_lane][k_half]);
                bf16x8_t ax_hi{};
                if (m_lane < c_rows) {
                    ax_hi = __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(&u.s2a.s_hs_hi[m_lane][k_off]));
                }
                acc_f = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ax_hi, bx, acc_f);
                if constexpr (TWO_TERM) {
                    __builtin_amdgcn_sched_barrier(0);
                    bf16x8_t ax_lo{};
                    if (m_lane < c_rows) {
                        ax_lo = __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const uint4*>(&u.s2a.s_hs_lo[m_lane][k_off]));
                    }
                    acc_f = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ax_lo, bx, acc_f);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            lds_barrier();
            if (k_half == 0) {
                const int ch_out = w * 16 + m_lane;
#pragma unroll
                for (int t = 0; t < kTileRows; ++t) {
                    if (t < c_rows) sh.s123.out_sh.f_or_tbuf.f[t][ch_out] = acc_f[t];
                }
            }
        }
        lds_barrier();

        // ---- Stage 2b: Blend in registers (4 warps split across c_rows) + 36-CTA partial ss ----
        constexpr int kRowsPerWarp = (RMAX <= 2) ? 1 : (RMAX <= 4) ? 2 : 4;
        const int w_pair = w & 1;
        const int ch_local = (w >> 1) * 32 + lane;
        float y_reg[kRowsPerWarp];
#pragma unroll
        for (int ri = 0; ri < kRowsPerWarp; ++ri) {
            const int t = w_pair + ri * 2;
            if (t < c_rows) {
                const float de = a.dest[s][(size_t) (r_off + t) * kWidth + c_blk_base + lane];
                const float ms = a.msg[s][(size_t) (r_off + t) * kWidth + c_blk_base + lane];
                const float g = fast_tanhf(sh.s123.out_sh.g[t][ch_local]);
                const float f = fast_tanhf(sh.s123.out_sh.f_or_tbuf.f[t][ch_local]);
                const float yv = (1.f - f) * de + g * ms;
                y_reg[ri] = yv;
                const float pss = warp_sum(yv * yv);
                if (lane == 0) sh.s123.sq_sh[w][t] = pss;
            }
        }
        lds_barrier();
        if (tid < c_rows) {
            const int wp_t = tid & 1;
            const float cta_ss = sh.s123.sq_sh[wp_t][tid] + sh.s123.sq_sh[2 + wp_t][tid];
            __hip_atomic_store(&ss_base[(size_t) tid * kGridBlocks + b], cta_ss,
                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }

        ctrl_stream_barrier<kGridBlocks>(s);

        // ---- Stage 3: Deterministic 36-CTA ss sum -> RMSNorm + Q8_1 store directly from y_reg ----
#pragma unroll
        for (int ri = 0; ri < kRowsPerWarp; ++ri) {
            const int t = w_pair + ri * 2;
            if (t < c_rows) {
                const float* const ss_row = ss_base + (size_t) t * kGridBlocks;
                const float s0 = __hip_atomic_load(&ss_row[lane], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                const float s1 = (lane < 4)
                    ? __hip_atomic_load(&ss_row[lane + 32], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)
                    : 0.f;
                const float total_ss = warp_sum(s0 + s1);
                const float inv = rsqrtf(total_ss / (float) kWidth + a.eps);
                const float yn = y_reg[ri] * inv * nw;
                if (f32_out) {
                    if constexpr (FUSE_ROUTER) {
                        __hip_atomic_store(&f32_out[(size_t) (r_off + t) * kWidth + c_blk_base + lane], yn,
                                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    } else {
                        f32_out[(size_t) (r_off + t) * kWidth + c_blk_base + lane] = yn;
                    }
                }
                if (a.q8[s]) {
                    Q81* const blk = reinterpret_cast<Q81*>(a.q8[s]) + (size_t) (r_off + t) * kCtrlAllBlocks + (b * 2 + (w >> 1));
                    q8_store1_hip(yn, blk, lane);
                }
            }
        }
        if constexpr (RMAX <= 8) {
            break;
        } else if (r_off + 8 < rows) {
            ctrl_stream_barrier<kGridBlocks>(s);
            lds_barrier();
        }
    }

    // ---- Stage 4 (optional, streams == 1): Fused 32-CTA 4-expert/CTA 128-expert router + EP1/EP2 planner ----
    if constexpr (FUSE_ROUTER) {
        ctrl_stream_barrier<kGridBlocks>(0);
        if (b >= 32) return;
        router_ep_stage_128_4exp_hip<RMAX, EP2>(f32_out, a.router, rows, bias_pct, b * 4, tid, sh.rtr);
    }
}

inline int ctrl_wmma_mode() {
    static const int mode = []() {
        if (const char* e = std::getenv("BASALT_CTRL_WMMA")) {
            if (e[0] == '0' && e[1] == '\0') return 0;
            if (e[0] == '1' && e[1] == '\0') return 1;
            if (e[0] == '2' && e[1] == '\0') return 2;
            if (e[0] == '3' && e[1] == '\0') return 3;
        }
        return 1;
    }();
    return mode;
}

inline int ctrl_grid36_mode() {
    static const int mode = []() {
        if (const char* e = std::getenv("BASALT_CTRL_GRID36")) {
            if (e[0] == '0' && e[1] == '\0') return 0;
            if (e[0] == '1' && e[1] == '\0') return 1;
            if (e[0] == '2' && e[1] == '\0') return 2;
        }
        return 2;
    }();
    return mode;
}

template<int RMAX, bool FUSE_ROUTER = false, bool EP2 = false, int WMMA_KIND = 0, bool GRID36 = false>
int64_t hip_ctrl_all_resident_cached() {
    static_assert(WMMA_KIND >= 0 && WMMA_KIND <= 2, "WMMA_KIND: 0=scalar, 1=2-term WMMA, 2=1-term WMMA");
    static_assert(!GRID36 || WMMA_KIND != 0, "GRID36 requires WMMA_KIND != 0");
    static int64_t res_by_dev[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 0;
    if (res_by_dev[dev] == 0) {
        int mps = 0, max_blks = 0;
        auto* const fn = GRID36
            ? ((WMMA_KIND == 1) ? ctrl_all_wmma_36_hip_kernel<RMAX, FUSE_ROUTER, EP2, true>
                                : ctrl_all_wmma_36_hip_kernel<RMAX, FUSE_ROUTER, EP2, false>)
            : ((WMMA_KIND == 1) ? ctrl_all_wmma_hip_kernel<RMAX, FUSE_ROUTER, EP2, true>
             : (WMMA_KIND == 2) ? ctrl_all_wmma_hip_kernel<RMAX, FUSE_ROUTER, EP2, false>
                                : ctrl_all_hip_kernel<RMAX, FUSE_ROUTER, EP2>);
        if (cudaDeviceGetAttribute(&mps, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && mps > 0 &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, fn, 128, 0) == cudaSuccess &&
            max_blks > 0) {
            res_by_dev[dev] = (int64_t) max_blks * (int64_t) mps;
        } else {
            res_by_dev[dev] = -1;
        }
    }
    return res_by_dev[dev];
}

template<int RMAX, bool FUSE_ROUTER, bool EP2>
int64_t hip_ctrl_all_resident_for_kind(int wmma_kind, bool grid36 = false) {
    if (grid36 && wmma_kind != 0) {
        if (wmma_kind == 1) return hip_ctrl_all_resident_cached<RMAX, FUSE_ROUTER, EP2, 1, true>();
        return hip_ctrl_all_resident_cached<RMAX, FUSE_ROUTER, EP2, 2, true>();
    }
    if (wmma_kind == 1) return hip_ctrl_all_resident_cached<RMAX, FUSE_ROUTER, EP2, 1, false>();
    if (wmma_kind == 2) return hip_ctrl_all_resident_cached<RMAX, FUSE_ROUTER, EP2, 2, false>();
    return hip_ctrl_all_resident_cached<RMAX, FUSE_ROUTER, EP2, 0, false>();
}

template<int RMAX, bool EP2>
void launch_ctrl_all_router_hip(int wmma_kind, bool grid36, dim3 gall, cudaStream_t s, const CtrlArgs& ca, int rows,
                                int bpct) {
    if (grid36 && wmma_kind != 0) {
        if (wmma_kind == 1) {
            bk::launch_pdl(ctrl_all_wmma_36_hip_kernel<RMAX, true, EP2, true>, gall, dim3(128), 0, s, ca, rows, bpct);
            check("controllers/all_wmma2_36_router");
        } else {
            bk::launch_pdl(ctrl_all_wmma_36_hip_kernel<RMAX, true, EP2, false>, gall, dim3(128), 0, s, ca, rows, bpct);
            check("controllers/all_wmma1_36_router");
        }
        return;
    }
    if (wmma_kind == 1) {
        bk::launch_pdl(ctrl_all_wmma_hip_kernel<RMAX, true, EP2, true>, gall, dim3(128), 0, s, ca, rows, bpct);
        check("controllers/all_wmma2_router");
    } else if (wmma_kind == 2) {
        bk::launch_pdl(ctrl_all_wmma_hip_kernel<RMAX, true, EP2, false>, gall, dim3(128), 0, s, ca, rows, bpct);
        check("controllers/all_wmma1_router");
    } else {
        bk::launch_pdl(ctrl_all_hip_kernel<RMAX, true, EP2>, gall, dim3(128), 0, s, ca, rows, bpct);
        check("controllers/all_router");
    }
}

template<int RMAX>
void launch_ctrl_all_hip(int wmma_kind, bool grid36, dim3 gall, cudaStream_t s, const CtrlArgs& ca, int rows) {
    if (grid36 && wmma_kind != 0) {
        if (wmma_kind == 1) {
            bk::launch_pdl(ctrl_all_wmma_36_hip_kernel<RMAX, false, false, true>, gall, dim3(128), 0, s, ca, rows, 100);
            check("controllers/all_wmma2_36");
        } else {
            bk::launch_pdl(ctrl_all_wmma_36_hip_kernel<RMAX, false, false, false>, gall, dim3(128), 0, s, ca, rows, 100);
            check("controllers/all_wmma1_36");
        }
        return;
    }
    if (wmma_kind == 1) {
        bk::launch_pdl(ctrl_all_wmma_hip_kernel<RMAX, false, false, true>, gall, dim3(128), 0, s, ca, rows, 100);
        check("controllers/all_wmma2");
    } else if (wmma_kind == 2) {
        bk::launch_pdl(ctrl_all_wmma_hip_kernel<RMAX, false, false, false>, gall, dim3(128), 0, s, ca, rows, 100);
        check("controllers/all_wmma1");
    } else {
        bk::launch_pdl(ctrl_all_hip_kernel<RMAX, false, false>, gall, dim3(128), 0, s, ca, rows, 100);
        check("controllers/all");
    }
}
#endif

constexpr int kUpWords = 8;   // a lane's first weight words, read before pdl_wait (all of them up to rank 128)
__global__ void __launch_bounds__(256) ctrl_up_kernel(CtrlArgs a, int rows) {
    extern __shared__ float hs[];   // [rows][rank]
    const int s = blockIdx.y;
    const int row = blockIdx.x * 32 + (threadIdx.x >> 3), part = threadIdx.x & 7;
    const int per = a.rank / 8;
    const uint32_t* ur = reinterpret_cast<const uint32_t*>(a.up[s] + (size_t) row * a.rank + part * per);
    uint32_t u0w[kUpWords];
#pragma unroll
    for (int k = 0; k < kUpWords; ++k) u0w[k] = row < 2 * kWidth && k < per / 2 ? ur[k] : 0u;
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const float* hid = a.scratch + (size_t) s * kDecodeRows * a.rank;
    for (int i = threadIdx.x; i < rows * a.rank; i += blockDim.x) hs[i] = hid[i];
    __syncthreads();
    float acc[kDecodeRows];
#pragma unroll
    for (int t = 0; t < kDecodeRows; ++t) acc[t] = 0.f;
    if (row < 2 * kWidth) {
#pragma unroll
        for (int k = 0; k < kUpWords; ++k) {
            if (k >= per / 2) break;
            const uint32_t u = u0w[k];
            const float u0 = __uint_as_float(u << 16), u1 = __uint_as_float(u & 0xffff0000u);
            const int kk = part * per + 2 * k;
#pragma unroll
            for (int t = 0; t < kDecodeRows; ++t) {
                if (t >= rows) break;
                acc[t] = fmaf(u1, hs[t * a.rank + kk + 1], fmaf(u0, hs[t * a.rank + kk], acc[t]));
            }
        }
        for (int k = kUpWords; k < per / 2; ++k) {
            const uint32_t u = ur[k];
            const float u0 = __uint_as_float(u << 16), u1 = __uint_as_float(u & 0xffff0000u);
            const int kk = part * per + 2 * k;
#pragma unroll
            for (int t = 0; t < kDecodeRows; ++t) {
                if (t >= rows) break;
                acc[t] = fmaf(u1, hs[t * a.rank + kk + 1], fmaf(u0, hs[t * a.rank + kk], acc[t]));
            }
        }
    }
    float* gf = a.scratch + (size_t) kMaxStreams * kDecodeRows * a.rank;
#pragma unroll
    for (int t = 0; t < kDecodeRows; ++t) {
        if (t >= rows) break;
        float v = acc[t];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        if (part == 0 && row < 2 * kWidth) gf[((size_t) s * kDecodeRows + t) * 2 * kWidth + row] = v;
    }
}

// The blend of stream s and row r, then its norm into q8_1.
#if !defined(__HIP_PLATFORM_AMD__)
// ctrl_up_kernel for a rank known at compile time: a thread holds one of the 2 kWidth rows' weights in registers and
// forms that row's gate and filter for 2 of the block's 16 rows whole: the 8 parts' chains ctrl_up_kernel's eight lanes
// form (part p: weights p rank / 8 .. in order), added in its butterfly's tree (a + b is b + a), so the same bits
// without shuffles; warp w takes rows 2 w and 2 w + 1, lane l output row 32 blockIdx.x + l.
template <int RANK>
__global__ void __launch_bounds__(256) ctrl_up_rows_kernel(CtrlArgs a, int rows_all) {
    constexpr int kParts = 8, kPer = RANK / kParts, kT = 2, kWords = RANK / 2;
    static_assert(RANK % 16 == 0 && kT * 8 == kDecodeRows, "parts of whole words; 8 warps of kT rows");
    __shared__ __align__(16) float hs[kDecodeRows][RANK];
    const int r0 = (int) blockIdx.z * kDecodeRows;
    const int rows = min(kDecodeRows, rows_all - r0);
    const int s = blockIdx.y;
    const int row = blockIdx.x * 32 + (threadIdx.x & 31), t0 = (threadIdx.x >> 5) * kT;
    uint32_t ug[kWords], uf[kWords];
    {
        const uint4* pg = reinterpret_cast<const uint4*>(a.up[s] + (size_t) row * RANK);
        const uint4* pf = reinterpret_cast<const uint4*>(a.up[s] + (size_t) (row + kWidth) * RANK);
#pragma unroll
        for (int i = 0; i < kWords / 4; ++i) {
            const uint4 g = pg[i], f = pf[i];
            ug[4 * i] = g.x, ug[4 * i + 1] = g.y, ug[4 * i + 2] = g.z, ug[4 * i + 3] = g.w;
            uf[4 * i] = f.x, uf[4 * i + 1] = f.y, uf[4 * i + 2] = f.z, uf[4 * i + 3] = f.w;
        }
    }
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const float* hid = a.scratch + ((size_t) s * kBatchRows + r0) * RANK;
    for (int i = threadIdx.x; i < rows * RANK; i += blockDim.x) hs[i / RANK][i % RANK] = hid[i];
    __syncthreads();
    float pg[kT][kParts], pf[kT][kParts];
#pragma unroll
    for (int t = 0; t < kT; ++t)
#pragma unroll
        for (int p = 0; p < kParts; ++p) pg[t][p] = pf[t][p] = 0.f;
#pragma unroll
    for (int p = 0; p < kParts; ++p)
#pragma unroll
        for (int k = 0; k < kPer / 2; ++k) {
            const int w = p * kPer / 2 + k, kk = 2 * w;
            const float g0 = __uint_as_float(ug[w] << 16), g1 = __uint_as_float(ug[w] & 0xffff0000u);
            const float f0 = __uint_as_float(uf[w] << 16), f1 = __uint_as_float(uf[w] & 0xffff0000u);
#pragma unroll
            for (int t = 0; t < kT; ++t) {
                const float2 h = *reinterpret_cast<const float2*>(&hs[t0 + t][kk]);
                pg[t][p] = fmaf(g1, h.y, fmaf(g0, h.x, pg[t][p]));
                pf[t][p] = fmaf(f1, h.y, fmaf(f0, h.x, pf[t][p]));
            }
        }
    float* yb = a.scratch + (size_t) kMaxStreams * kBatchRows * a.rank;
#pragma unroll
    for (int tt = 0; tt < kT; ++tt) {
        const int t = t0 + tt;
        if (t >= rows) break;
        const float vg = ((pg[tt][0] + pg[tt][1]) + (pg[tt][2] + pg[tt][3])) + ((pg[tt][4] + pg[tt][5]) + (pg[tt][6] + pg[tt][7]));
        const float vf = ((pf[tt][0] + pf[tt][1]) + (pf[tt][2] + pf[tt][3])) + ((pf[tt][4] + pf[tt][5]) + (pf[tt][6] + pf[tt][7]));
        float g, f;
        asm("tanh.approx.f32 %0, %1;" : "=f"(g) : "f"(vg));
        asm("tanh.approx.f32 %0, %1;" : "=f"(f) : "f"(vf));
        const size_t idx = (size_t) (r0 + t) * kWidth + row;
        yb[((size_t) s * kBatchRows + r0 + t) * kWidth + row] = (1.f - f) * a.dest[s][idx] + g * a.msg[s][idx];
    }
}
#endif

// The norm into q8_1 (stream 0: or the experts' rows) of stream s and row r's blended controller state.
__global__ void __launch_bounds__(kThreads) ctrl_blend_kernel(CtrlArgs a) {
    const int r = blockIdx.x, s = blockIdx.y;
    float nw[kPer];
    load_row(a.norm[s], nw);
#if defined(__HIP_PLATFORM_AMD__)
    float de[kPer], ms[kPer];
    load_row(a.dest[s] + (size_t) r * kWidth, de);
    load_row(a.msg[s] + (size_t) r * kWidth, ms);
#endif
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    __shared__ float red[kWarpsB + 1];
    float y[kPer];
#if defined(__HIP_PLATFORM_AMD__)
    const float* gf = a.scratch + (size_t) kMaxStreams * kDecodeRows * a.rank + ((size_t) s * kDecodeRows + r) * 2 * kWidth;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int c = threadIdx.x + j * kThreads;
        const float g = tanhf(gf[c]), f = tanhf(gf[kWidth + c]);
        y[j] = (1.f - f) * de[j] + g * ms[j];
    }
    float* const f32 = a.norm_out_arr[s] ? a.norm_out_arr[s] : (s == 0 ? a.norm_out : nullptr);
    norm_q8(y, nw, a.eps, a.q8[s], f32, r, red);
#else
    const float* yb = a.scratch + (size_t) kMaxStreams * kBatchRows * a.rank + ((size_t) s * kBatchRows + r) * kWidth;
    load_row(yb, y);
    norm_out(y, nw, a.eps, a.q8[s], s == 0 ? a.xh : nullptr, a.xh_bf16, s == 0 ? a.norm_out : nullptr, r, red);
#endif
}

// ---- attention preparation ---------------------------------------------------------------------------------------------

// Block (row, key/value head g), four warps: warp 0 the head's keys (convolved, clipped, cached; the raw inputs into the
// ring), warp 1 its values (normed), warps 2 and 3 its three query heads, their relative states and sinks (prep.cuh).
__global__ void __launch_bounds__(128) prepare_kernel(AttnPrep a) {
    const int r = blockIdx.x, g = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
#if defined(__HIP_PLATFORM_AMD__)
    const int p = a.pos[r];
    const int kvh = a.kv_heads;
    const int ring_w = kvh * kHeadDim;
    const int nh = kvh * 3;
    if (w < 2) {
        float wt[4][kConv];
        prep::load_weights(a, g, w, lane, wt);
        float val[4], raw[4], f;
        prep::kv_row(a, r, p, g, w, lane, wt, val, raw, f);
        void* cache = w ? a.v_cache : a.k_cache;
        const size_t cell = ((size_t) (p % a.cap) * kvh + g) * kHeadDim + lane * 4;
#pragma unroll
        for (int u = 0; u < 4; ++u) prep::store_kv(cache, a.fp8, cell + u, val[u] * f);
        float* ring = w ? a.v_ring : a.k_ring;
        *reinterpret_cast<float4*>(ring + (size_t) (p % kConvRing) * ring_w + g * kHeadDim + lane * 4) =
            make_float4(raw[0], raw[1], raw[2], raw[3]);
        return;
    }
    float wt[4][kConv];
    prep::load_weights(a, g, w, lane, wt);
    prep::q_heads(a, r, p, g, w, lane, wt, a.q + ((size_t) r * nh + g * 3) * kHeadDim, a.r + ((size_t) r * nh + g * 3) * kRel,
                  a.sink + (size_t) r * nh + g * 3);
#else
    float wt[4][kConv];   // the weights, read while the kernel before finishes
    prep::load_weights(a, g, w, lane, wt);
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int p = a.pos[r];
    const int kvh = a.kv_heads;
    const int ring_w = kvh * kHeadDim;
    const int nh = kvh * 3;
    if (w < 2) {
        float val[4], raw[4], f;
        prep::kv_row(a, r, p, g, w, lane, wt, val, raw, f);
        void* cache = w ? a.v_cache : a.k_cache;
        const size_t cell = ((size_t) (p % a.cap) * kvh + g) * kHeadDim + lane * 4;
#pragma unroll
        for (int u = 0; u < 4; ++u) prep::store_kv(cache, a.fp8, cell + u, val[u] * f);
        float* ring = w ? a.v_ring : a.k_ring;
        *reinterpret_cast<float4*>(ring + (size_t) (p % kConvRing) * ring_w + g * kHeadDim + lane * 4) =
            make_float4(raw[0], raw[1], raw[2], raw[3]);
        return;
    }
    prep::q_heads(a, r, p, g, w, lane, wt, a.q + ((size_t) r * nh + g * 3) * kHeadDim, a.r + ((size_t) r * nh + g * 3) * kRel,
                  a.sink + (size_t) r * nh + g * 3);
#endif
}

#if defined(BASALT_HIP)
struct BatchAttnPrepHip {
    AttnPrep base;
    float* k_ring[kDecodeRows] = {};
    float* v_ring[kDecodeRows] = {};
    void* k_cache[kDecodeRows] = {};
    void* v_cache[kDecodeRows] = {};
    int64_t cap[kDecodeRows] = {};
    uint32_t row_meta[kDecodeRows] = {};  // slot_of | (slot_off << 8) | (row_in_slot << 16)
};

__global__ void __launch_bounds__(128) prepare_batch_kernel(BatchAttnPrepHip bp) {
    const int r = (int) blockIdx.x, g = (int) blockIdx.y, w = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31;
    const uint32_t meta = bp.row_meta[r];
    const int s = (int) (meta & 0xffu);
    const int off = (int) ((meta >> 8) & 0xffu);
    const int r_loc = (int) ((meta >> 16) & 0xffu);
    const int kvh = bp.base.kv_heads;
    const int ring_w = kvh * kHeadDim;
    const int nh = kvh * 3;
    AttnPrep ar = bp.base;
    ar.yq = bp.base.yq + (size_t) off * bp.base.ldq;
    ar.yk = bp.base.yk + (size_t) off * bp.base.ldk;
    ar.yv = bp.base.yv + (size_t) off * bp.base.ldv;
    ar.pos = bp.base.pos + off;
    ar.k_ring = bp.k_ring[s];
    ar.v_ring = bp.v_ring[s];
    ar.k_cache = bp.k_cache[s];
    ar.v_cache = bp.v_cache[s];
    ar.cap = bp.cap[s];
    ar.q = bp.base.q + (size_t) off * (nh * kHeadDim);
    ar.r = bp.base.r + (size_t) off * (nh * kRel);
    ar.sink = bp.base.sink + (size_t) off * nh;

    const int p = ar.pos[r_loc];
    if (w < 2) {
        float wt[4][kConv];
        prep::load_weights(ar, g, w, lane, wt);
        float val[4], raw[4], f;
        prep::kv_row(ar, r_loc, p, g, w, lane, wt, val, raw, f);
        void* cache = w ? ar.v_cache : ar.k_cache;
        const size_t cell = ((size_t) (p % ar.cap) * kvh + g) * kHeadDim + lane * 4;
#pragma unroll
        for (int u = 0; u < 4; ++u) prep::store_kv(cache, ar.fp8, cell + u, val[u] * f);
        float* ring = w ? ar.v_ring : ar.k_ring;
        *reinterpret_cast<float4*>(ring + (size_t) (p % kConvRing) * ring_w + g * kHeadDim + lane * 4) =
            make_float4(raw[0], raw[1], raw[2], raw[3]);
        return;
    }
    float wt[4][kConv];
    prep::load_weights(ar, g, w, lane, wt);
    prep::q_heads(ar, r_loc, p, g, w, lane, wt,
                  ar.q + ((size_t) r_loc * nh + g * 3) * kHeadDim,
                  ar.r + ((size_t) r_loc * nh + g * 3) * kRel,
                  ar.sink + (size_t) r_loc * nh + g * 3);
}
#endif

// ---- after the attention -----------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(kThreads) post_attn_kernel(PostAttn a) {
    float taps[kPer][kConv], qv[kPer], nw[kPer];   // the weights, read while the kernel before finishes
#pragma unroll
    for (int j = 0; j < kPer; ++j)
#pragma unroll
        for (int k = 0; k < kConv; ++k) taps[j][k] = a.taps[(threadIdx.x + j * kThreads) * kConv + (kConv - 1 - k)];
    load_row(a.query, qv);
    if (!a.mix_out) load_row(a.norm, nw);
    // also before the wait, what no kernel since the attention's projections writes (the kernels since have passed their
    // waits before this one starts): the finished blocks, the layer's input, the ring's entries of the positions before
    // the window; every input is read before the first store (the ring is one of them)
    const int r = blockIdx.x, pr = a.pos[r];
    float v[kMaxMix][kPer];
    const int nb = a.n_blocks + (a.boundary ? 1 : 0), n = nb + 1;
#pragma unroll
    for (int i = 0; i < kMaxMix - 1; ++i) {
        if (i >= nb) break;
        const float* s = i < a.n_blocks ? a.blocks[i] : a.hid;
#pragma unroll
        for (int j = 0; j < kPer; ++j) v[i][j] = s[(size_t) r * kWidth + threadIdx.x + j * kThreads];
    }
    float xin[kPer][kConv], hres[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int c = threadIdx.x + j * kThreads;
#pragma unroll
        for (int k = 1; k < kConv; ++k)
            if (r - k < 0) xin[j][k] = prep::conv_ring(a.ring, kWidth, pr - k, c);
        hres[j] = a.boundary ? 0.f : a.hid[(size_t) r * kWidth + c];
    }
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    __shared__ float red[kMaxMix * 2 * (kWarpsB + 1)];
    // the convolution's rows of the output projection: this row's and the window's rows before it
#pragma unroll
    for (int j = 0; j < kPer; ++j)
#pragma unroll
        for (int k = 0; k < kConv; ++k)
            if (r - k >= 0) xin[j][k] = a.o[(size_t) (r - k) * kWidth + threadIdx.x + j * kThreads];
    const int slot = pr % kConvRing;
    float res[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int c = threadIdx.x + j * kThreads;
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < kConv; ++k) acc = fmaf(taps[j][k], xin[j][k], acc);
        const float conv = __fmul_rn(acc + xin[j][0], rsqrtf((float) kConv + 1.f));
        res[j] = a.boundary ? conv : conv + hres[j];
        a.resid[(size_t) r * kWidth + c] = res[j];
        a.ring[(size_t) slot * kWidth + c] = xin[j][0];
    }
#pragma unroll
    for (int i = 0; i < kMaxMix; ++i)
        if (i == nb)
#pragma unroll
            for (int j = 0; j < kPer; ++j) v[i][j] = res[j];
    float mixed[kPer];
    mix_rows(v, n, qv, mixed, red);
    if (a.mix_out) {
#pragma unroll
        for (int j = 0; j < kPer; ++j) a.mix_out[(size_t) r * kWidth + threadIdx.x + j * kThreads] = mixed[j];
        return;
    }
#if defined(__HIP_PLATFORM_AMD__)
    norm_q8(mixed, nw, a.eps, a.q8, a.norm_out, r, red);
#else
    norm_out(mixed, nw, a.eps, nullptr, a.xh, a.xh_bf16, a.norm_out, r, red);
#endif
}

#if defined(__HIP_PLATFORM_AMD__)
// Single-GPU 64-CTA x 256-thread fused post_attn + 128-expert router + EP1 moe_plan (0 global_inv, 100% co-resident).
// CTAs 0..rows-1 compute exact 4-tap post-conv + resid + ring + mix + RMSNorm -> SCOPE_AGENT a.norm_out + optional a.q8,
// while CTAs rows..63 preload their 2 router rows into VGPRs; then all 64 CTAs compute router GEMV + last-CTA EP1 plan.
template<int RMAX>
__global__ void __launch_bounds__(256, 2) post_attn_router_hip_kernel(PostAttn a, RouterFuseArgs rf, int rows) {
    __shared__ __align__(16) union {
        float red[kMaxMix * 2 * (8 + 1)];
        RouterStageShmem<RMAX> rtr;
    } sh;

    const int bx = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int e0 = bx * 2;
    float4 w0[3], w1[3];

    if (bx >= rows) {
        router_load_weights_256(rf.gate, e0, tid, w0, w1);
        if (tid == 0) {
            while (__hip_atomic_load(rf.done_cnt + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < rows) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
                asm volatile("s_sleep 1" ::: "memory");
#endif
            }
        }
        lds_barrier();
    } else {
        const int r = bx;
        const int pr = a.pos[r];
        const int nb = a.n_blocks + (a.boundary ? 1 : 0);
        const float inv_norm = rsqrtf((float) kConv + 1.f);

        float qv[9];
#pragma unroll
        for (int j = 0; j < 9; ++j) qv[j] = a.query[tid + j * 256];

        float part[2 * kMaxMix];
#pragma unroll
        for (int i = 0; i < 2 * kMaxMix; ++i) part[i] = 0.f;
        for (int i = 0; i < nb; ++i) {
            const float* st = (i < a.n_blocks ? a.blocks[i] : a.hid) + (size_t) r * kWidth;
#pragma unroll
            for (int j = 0; j < 9; ++j) {
                const float x = st[tid + j * 256];
                part[2 * i] = fmaf(x, x, part[2 * i]);
                part[2 * i + 1] = fmaf(qv[j], x, part[2 * i + 1]);
            }
        }

        const float* src_tap[kConv];
#pragma unroll
        for (int k = 0; k < kConv; ++k) {
            if (r - k >= 0) {
                src_tap[k] = a.o + (size_t) (r - k) * kWidth;
            } else {
                const int pk = pr - k;
                src_tap[k] = (pk >= 0) ? (a.ring + (size_t) (pk % kConvRing) * kWidth) : nullptr;
            }
        }
        const float* const hrow = a.boundary ? nullptr : (a.hid + (size_t) r * kWidth);
        const int ring_slot = pr % kConvRing;
        float res[9];
#pragma clang loop unroll(disable)
        for (int j = 0; j < 9; ++j) {
            const int c = tid + j * 256;
            const float4 tp = *reinterpret_cast<const float4*>(a.taps + (size_t) c * kConv);
            const float x0 = src_tap[0][c];
            float acc = fmaf(tp.w, x0, 0.f);
            if (src_tap[1]) acc = fmaf(tp.z, src_tap[1][c], acc);
            if (src_tap[2]) acc = fmaf(tp.y, src_tap[2][c], acc);
            if (src_tap[3]) acc = fmaf(tp.x, src_tap[3][c], acc);
            const float conv = __fmul_rn(acc + x0, inv_norm);
            const float rv = a.boundary ? conv : conv + hrow[c];
            res[j] = rv;
            a.resid[(size_t) r * kWidth + c] = rv;
            a.ring[(size_t) ring_slot * kWidth + c] = x0;
            part[2 * nb] = fmaf(rv, rv, part[2 * nb]);
            part[2 * nb + 1] = fmaf(qv[j], rv, part[2 * nb + 1]);
        }

        post_attn_mix_norm_256_hip(a, r, nb, tid, res, part, sh.red);
        router_wait_store_and_barrier();
        if (tid == 0) {
            __hip_atomic_fetch_add(rf.done_cnt + 1, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
        router_load_weights_256(rf.gate, e0, tid, w0, w1);
        if constexpr (RMAX > 1) {
            if (rows > 1) {
                if (tid == 0) {
                    while (__hip_atomic_load(rf.done_cnt + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < rows) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
                        asm volatile("s_sleep 1" ::: "memory");
#endif
                    }
                }
            }
        }
        lds_barrier();
    }

    router_ep_stage_256_hip<RMAX, false, true>(a.norm_out, w0, w1, rf, rows, 100, e0, tid, sh.rtr);
}

template<int RMAX>
int64_t hip_post_attn_router_resident_cached() {
    static int64_t res_by_dev[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 0;
    if (res_by_dev[dev] == 0) {
        int mps = 0, max_blks = 0;
        if (cudaDeviceGetAttribute(&mps, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && mps > 0 &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, post_attn_router_hip_kernel<RMAX>,
                                                          256, 0) == cudaSuccess &&
            max_blks > 0) {
            res_by_dev[dev] = (int64_t) max_blks * (int64_t) mps;
        } else {
            res_by_dev[dev] = -1;
        }
    }
    return res_by_dev[dev];
}
#endif

// ---- experts -----------------------------------------------------------------------------------------------------------

// Block (row, 256 channels), a thread a channel: the experts' weighted sums of this row and the rows before it in the
// window that its convolution reads, the ring for the positions before the window, plus the residual; the ring takes this
// row's sum.
__global__ void __launch_bounds__(256) moe_finish_kernel(MoeFinish a) {
    const int r = blockIdx.x;
    const int c = blockIdx.y * 256 + threadIdx.x;
    float taps[kConv];   // read while the kernel before finishes
#pragma unroll
    for (int j = 0; j < kConv; ++j) taps[j] = a.taps[c * kConv + (kConv - 1 - j)];
#if !defined(__HIP_PLATFORM_AMD__)
    if (threadIdx.x < kConv - 1) {   // the block's ring entries of the three positions before this row into L2
        const int pj = a.pos[r] - 1 - (int) threadIdx.x;
        if (pj >= 0)
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(a.ring + (size_t) (pj % kConvRing) * kWidth + blockIdx.y * 256),
                         "r"(256u * 4u) : "memory");
    }
#endif
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    {
        float acc = 0.f, x0 = 0.f;
#pragma unroll
        for (int j = 0; j < kConv; ++j) {
            float x;
            if (r - j >= 0) {
                x = 0.f;
                for (int s = 0; s < a.k; ++s) {
                    const float ws = a.w[(r - j) * a.k + s];
                    if (ws != 0.f) x = fmaf(ws, a.rows[((size_t) (r - j) * a.k + s) * kWidth + c], x);
                }
            } else {
                const int p = a.pos[r] - j;
                x = p < 0 ? 0.f : a.ring[(size_t) (p % kConvRing) * kWidth + c];
            }
            if (j == 0) x0 = x;
            acc = fmaf(taps[j], x, acc);
        }
        const size_t i = (size_t) r * kWidth + c;
        const float y = __fmul_rn(acc + x0, rsqrtf((float) kConv + 1.f)) + a.resid[i];
        a.out[i] = y;
        if (a.tap) a.tap[i] = y;
        a.ring[(size_t) (a.pos[r] % kConvRing) * kWidth + c] = x0;
    }
}

#if defined(__HIP_PLATFORM_AMD__)
// Single-GPU fused moe_finish + next-visit mix_norm: 1 CTA per row, 768 threads (kPer = 3 channels/thread).
// Computes exact moe_finish in registers (writing mf.out, mf.tap, mf.ring), substitutes in-register y directly for any
// mn.st.s[i] matching mf.out/mf.tap (zero HBM re-read), then runs exact mix_rows + norm_q8 for q = 0..n_out-1.
__global__ void __launch_bounds__(kThreads) moe_finish_mix_norm_hip_kernel(MoeFinish mf, MixNorm mn, int n_out) {
    const int r = (int) blockIdx.x;
    const int n = mn.st.n;
    const int pr = mf.pos[r];
    const int slot = pr % kConvRing;

    float taps[kPer][kConv];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int c = (int) threadIdx.x + j * kThreads;
#pragma unroll
        for (int k = 0; k < kConv; ++k) taps[j][k] = mf.taps[c * kConv + (kConv - 1 - k)];
    }

    float v[kMaxMix][kPer];
#pragma unroll
    for (int i = 0; i < kMaxMix; ++i) {
        if (i >= n) break;
        const float* const sp = mn.st.s[i];
        if (sp == mf.out || (mf.tap && sp == mf.tap)) continue;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            v[i][j] = sp[(size_t) r * kWidth + threadIdx.x + j * kThreads];
        }
    }

    float y[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int c = (int) threadIdx.x + j * kThreads;
        float acc = 0.f, x0 = 0.f;
#pragma unroll
        for (int k = 0; k < kConv; ++k) {
            float x;
            if (r - k >= 0) {
                x = 0.f;
                for (int s = 0; s < mf.k; ++s) {
                    const float ws = mf.w[(r - k) * mf.k + s];
                    if (ws != 0.f) x = fmaf(ws, mf.rows[((size_t) (r - k) * mf.k + s) * kWidth + c], x);
                }
            } else {
                const int p = pr - k;
                x = p < 0 ? 0.f : mf.ring[(size_t) (p % kConvRing) * kWidth + c];
            }
            if (k == 0) x0 = x;
            acc = fmaf(taps[j][k], x, acc);
        }
        const size_t idx = (size_t) r * kWidth + c;
        y[j] = __fmul_rn(acc + x0, rsqrtf((float) kConv + 1.f)) + mf.resid[idx];
        mf.out[idx] = y[j];
        if (mf.tap) mf.tap[idx] = y[j];
        mf.ring[(size_t) slot * kWidth + c] = x0;
    }

#pragma unroll
    for (int i = 0; i < kMaxMix; ++i) {
        if (i >= n) break;
        const float* const sp = mn.st.s[i];
        if (sp == mf.out || (mf.tap && sp == mf.tap)) {
#pragma unroll
            for (int j = 0; j < kPer; ++j) v[i][j] = y[j];
        }
    }

    __shared__ float red[kMaxMix * 2 * (kWarpsB + 1)];
    for (int q = 0; q < n_out; ++q) {
        float mixed[kPer];
        if (mn.queries == nullptr) {
#pragma unroll
            for (int i = 0; i < kMaxMix; ++i)
                if (i == n - 1)
#pragma unroll
                    for (int j = 0; j < kPer; ++j) mixed[j] = v[i][j];
        } else {
            float qv[kPer];
            load_row(mn.queries + (size_t) q * kWidth, qv);
            mix_rows(v, n, qv, mixed, red);
        }
        if (mn.mix_out) {
#pragma unroll
            for (int j = 0; j < kPer; ++j) {
                mn.mix_out[(size_t) q * mn.out_stride + (size_t) r * kWidth + threadIdx.x + j * kThreads] = mixed[j];
            }
        } else {
            float nw[kPer];
            load_row(mn.norm[q], nw);
            float* const f32 = mn.norm_out_arr[q] ? mn.norm_out_arr[q] : (q == 0 ? mn.norm_out : nullptr);
            norm_q8(mixed, nw, mn.eps, mn.q8[q], f32, r, red);
        }
        if (q + 1 < n_out) lds_barrier();
    }
}
#endif

__global__ void __launch_bounds__(256) moe_post_conv_decode_kernel(
        const float* __restrict__ moe_full, const int32_t* __restrict__ pos, const float* __restrict__ taps,
        float* __restrict__ ring, const float* __restrict__ resid, int rows, float* __restrict__ out,
        float* __restrict__ tap) {
    const int r = blockIdx.x;
    const int c = blockIdx.y * 256 + threadIdx.x;
    if (c >= kWidth) return;
    float conv_taps[kConv];
#pragma unroll
    for (int j = 0; j < kConv; ++j) conv_taps[j] = taps[c * kConv + (kConv - 1 - j)];
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    {
        float acc = 0.f, x0 = 0.f;
#pragma unroll
        for (int j = 0; j < kConv; ++j) {
            float x;
            if (r - j >= 0) {
                x = moe_full[(size_t) (r - j) * kWidth + c];
            } else {
                const int p = pos[r] - j;
                x = p < 0 ? 0.f : ring[(size_t) (p % kConvRing) * kWidth + c];
            }
            if (j == 0) x0 = x;
            acc = fmaf(conv_taps[j], x, acc);
        }
        const size_t i = (size_t) r * kWidth + c;
        const float y = __fmul_rn(acc + x0, rsqrtf((float) kConv + 1.f)) + resid[i];
        out[i] = y;
        if (tap) tap[i] = y;
        ring[(size_t) (pos[r] % kConvRing) * kWidth + c] = x0;
    }
}

void check_rows(int rows, const char* what) {
#if defined(__HIP_PLATFORM_AMD__)
    if (rows > kDecodeRows) throw std::runtime_error(std::string("inkling2 ") + what + ": more rows than a decode window");
#else
    if (rows > kBatchRows) throw std::runtime_error(std::string("inkling2 ") + what + ": more rows than a batch window");
#endif
}

}  // namespace

void mix_norm(const MixNorm& a, int n_out, int rows, void* stream) {
    if (rows <= 0) return;
    check_rows(rows, "mix_norm");
    if (a.st.n < 1 || a.st.n > kMaxMix || n_out < 1 || (!a.mix_out && n_out > 3))
        throw std::runtime_error("inkling2 mix_norm: states or outputs");
    bk::launch_pdl(mix_norm_kernel, dim3((unsigned) (rows + (a.kv_k ? 1 : 0)), (unsigned) n_out), dim3(kThreads), 0, (cudaStream_t) stream,
                   a);
    check("mix_norm");
}

size_t ctrl_scratch_floats(int rank) {
#if defined(__HIP_PLATFORM_AMD__)
    return (size_t) kMaxStreams * kDecodeRows * ((size_t) rank + 2 * kWidth);
#else
    return (size_t) kMaxStreams * kBatchRows * ((size_t) rank + 2 * kWidth);
#endif
}

void controllers(const CtrlArgs& a, int streams, int rows, void* stream) {
    if (rows <= 0) return;
    check_rows(rows, "controllers");
    if (streams < 1 || streams > kMaxStreams || a.rank <= 0 || a.rank % 16) throw std::runtime_error("inkling2 controllers: streams or rank");
    CtrlArgs ca = a;
    int mix_n_in = ca.mix_n_in;
    if (ca.fuse_mix) {
        if (mix_n_in <= 0) mix_n_in = (streams > 1 && ca.dest[1] == ca.dest[0]) ? 1 : streams;
        if (ca.mix_in.st.n < 1 || ca.mix_in.st.n > kMaxMix || mix_n_in < 1 || mix_n_in > streams)
            throw std::runtime_error("inkling2 controllers: fuse_mix states or mix_n_in");
        if (ca.mix_in.mix_out) {
            for (int st = 0; st < streams; ++st) {
                if (ca.dest[st] == nullptr) {
                    ca.dest[st] = ca.mix_in.mix_out + (size_t) (mix_n_in == 1 ? 0 : st) * ca.mix_in.out_stride;
                }
            }
        }
    }
    if (ca.fuse_mix) {
        mix_norm(ca.mix_in, mix_n_in, rows, stream);
    }
    cudaStream_t s = (cudaStream_t) stream;
#if defined(__HIP_PLATFORM_AMD__)
    const int wmma_mode = ctrl_wmma_mode();
    const int wmma_kind = (wmma_mode == 3) ? 2
                        : ((wmma_mode == 1) || (wmma_mode == 2 && rows >= 5)) ? 1
                                                                              : 0;
    const int grid36_mode = ctrl_grid36_mode();
    const bool use_grid36 = (wmma_kind != 0) && (grid36_mode == 1 || (grid36_mode == 2 && streams > 1));
    const int cta_per_stream = use_grid36 ? 36 : kCtrlAllBlocks;
    const bool want_router = ca.fuse_router && streams == 1 && ca.router.gate && ca.router.done_cnt &&
                             ca.router.k > 0 && ca.router.k <= 16 && (ca.norm_out_arr[0] || ca.norm_out);
    if (want_router) {
        resolve_router_moe_params(ca.router);
        const bool ep2 = (ca.router.rank >= 0);
        const int bpct = ep2 ? ((ca.router.bias_pct >= 50 && ca.router.bias_pct <= 200) ? ca.router.bias_pct
                                                                                         : ep2_bias_pct())
                             : 100;
        const int64_t resident = ep2
            ? ((rows == 1)  ? hip_ctrl_all_resident_for_kind<1, true, true>(wmma_kind, use_grid36)
               : (rows <= 4) ? hip_ctrl_all_resident_for_kind<4, true, true>(wmma_kind, use_grid36)
               : (rows <= 8) ? hip_ctrl_all_resident_for_kind<8, true, true>(wmma_kind, use_grid36)
                             : hip_ctrl_all_resident_for_kind<kDecodeRows, true, true>(wmma_kind, use_grid36))
            : ((rows == 1)  ? hip_ctrl_all_resident_for_kind<1, true, false>(wmma_kind, use_grid36)
               : (rows <= 4) ? hip_ctrl_all_resident_for_kind<4, true, false>(wmma_kind, use_grid36)
               : (rows <= 8) ? hip_ctrl_all_resident_for_kind<8, true, false>(wmma_kind, use_grid36)
                             : hip_ctrl_all_resident_for_kind<kDecodeRows, true, false>(wmma_kind, use_grid36));
        if (ca.rank == 64 && ca.norm[0] != nullptr && resident >= (int64_t) cta_per_stream) {
            const dim3 gall((unsigned) cta_per_stream, 1u);
            if (ep2) {
                if (rows == 1) launch_ctrl_all_router_hip<1, true>(wmma_kind, use_grid36, gall, s, ca, rows, bpct);
                else if (rows <= 4) launch_ctrl_all_router_hip<4, true>(wmma_kind, use_grid36, gall, s, ca, rows, bpct);
                else if (rows <= 8) launch_ctrl_all_router_hip<8, true>(wmma_kind, use_grid36, gall, s, ca, rows, bpct);
                else launch_ctrl_all_router_hip<kDecodeRows, true>(wmma_kind, use_grid36, gall, s, ca, rows, bpct);
            } else {
                if (rows == 1) launch_ctrl_all_router_hip<1, false>(wmma_kind, use_grid36, gall, s, ca, rows, bpct);
                else if (rows <= 4) launch_ctrl_all_router_hip<4, false>(wmma_kind, use_grid36, gall, s, ca, rows, bpct);
                else if (rows <= 8) launch_ctrl_all_router_hip<8, false>(wmma_kind, use_grid36, gall, s, ca, rows, bpct);
                else launch_ctrl_all_router_hip<kDecodeRows, false>(wmma_kind, use_grid36, gall, s, ca, rows, bpct);
            }
            return;
        }
    }
    // Co-resident single-launch fused controller (rank == 64): 36 or 72 CTAs/stream x 128 threads (4 waves/CTA, ginv=0).
    // Uses exact hardware residency (max_blks_per_mp * mp_count; on gfx1201 mp_count=32 WGPs, max_blks>=6 -> >=192 >= 108).
    const int64_t resident = (rows <= 2) ? hip_ctrl_all_resident_for_kind<2, false, false>(wmma_kind, use_grid36)
                           : (rows <= 4) ? hip_ctrl_all_resident_for_kind<4, false, false>(wmma_kind, use_grid36)
                           : (rows <= 8) ? hip_ctrl_all_resident_for_kind<8, false, false>(wmma_kind, use_grid36)
                                         : hip_ctrl_all_resident_for_kind<kDecodeRows, false, false>(wmma_kind, use_grid36);
    bool fused_ok = (ca.rank == 64) && (resident >= (int64_t) cta_per_stream * streams);
    for (int st = 0; fused_ok && st < streams; ++st) {
        if (ca.norm[st] == nullptr) fused_ok = false;
    }
    if (fused_ok) {
        const dim3 gall((unsigned) cta_per_stream, (unsigned) streams);
        if (rows <= 2) launch_ctrl_all_hip<2>(wmma_kind, use_grid36, gall, s, ca, rows);
        else if (rows <= 4) launch_ctrl_all_hip<4>(wmma_kind, use_grid36, gall, s, ca, rows);
        else if (rows <= 8) launch_ctrl_all_hip<8>(wmma_kind, use_grid36, gall, s, ca, rows);
        else launch_ctrl_all_hip<kDecodeRows>(wmma_kind, use_grid36, gall, s, ca, rows);
        if (want_router) {
            float* const f32 = ca.norm_out_arr[0] ? ca.norm_out_arr[0] : ca.norm_out;
            router_moe_plan_ep2_balanced(f32, ca.router.gate, ca.router.bias, rows, ca.router.k, 128,
                                         ca.router.weight_scale, ca.router.blobs, ca.router.rank, ca.router.logits,
                                         ca.router.ids, ca.router.rw, ca.router.ptr, ca.router.start,
                                         ca.router.n_groups, ca.router.dst, ca.router.tok, ca.router.owner_mask,
                                         ca.router.done_cnt, stream, ca.router.tally, ca.router.rec_blobs,
                                         ca.router.rec_n, ca.router.moe_tail_tau, ca.router.moe_tail_rank,
                                         ca.router.moe_singleton_tau);
        }
        return;
    }
    // Fallback for rank != 64 or tiny GPUs where 72 * streams cannot co-reside.
    // O=1 gives 64 CTAs (1.0 wave on 64 CUs) for streams=1 and 192 CTAs (3.0 waves) for streams=3, keeping VGPRs ~45.
    if (rows <= 2) bk::launch_pdl(ctrl_down_hip_kernel<1, 2>, dim3((unsigned) ca.rank, (unsigned) streams), dim3(kDownWarps * 32), 0, s, ca, rows);
    else if (rows <= 4) bk::launch_pdl(ctrl_down_hip_kernel<1, 4>, dim3((unsigned) ca.rank, (unsigned) streams), dim3(kDownWarps * 32), 0, s, ca, rows);
    else if (rows <= 8) bk::launch_pdl(ctrl_down_hip_kernel<1, 8>, dim3((unsigned) ca.rank, (unsigned) streams), dim3(kDownWarps * 32), 0, s, ca, rows);
    else bk::launch_pdl(ctrl_down_hip_kernel<1, kDecodeRows>, dim3((unsigned) ca.rank, (unsigned) streams), dim3(kDownWarps * 32), 0, s, ca, rows);
    check("controllers/down");
    const dim3 gup((unsigned) (2 * kWidth / 32), (unsigned) streams);
    if (ca.rank == 64) {
        if (rows == 1) bk::launch_pdl(ctrl_up_hip_kernel<64, 1>, gup, dim3(256), 0, s, ca, rows);
        else if (rows == 2) bk::launch_pdl(ctrl_up_hip_kernel<64, 2>, gup, dim3(256), 0, s, ca, rows);
        else if (rows <= 4) bk::launch_pdl(ctrl_up_hip_kernel<64, 4>, gup, dim3(256), 0, s, ca, rows);
        else if (rows <= 8) bk::launch_pdl(ctrl_up_hip_kernel<64, 8>, gup, dim3(256), 0, s, ca, rows);
        else bk::launch_pdl(ctrl_up_hip_kernel<64, kDecodeRows>, gup, dim3(256), 0, s, ca, rows);
    } else if (ca.rank == 128) {
        if (rows == 1) bk::launch_pdl(ctrl_up_hip_kernel<128, 1>, gup, dim3(256), 0, s, ca, rows);
        else if (rows == 2) bk::launch_pdl(ctrl_up_hip_kernel<128, 2>, gup, dim3(256), 0, s, ca, rows);
        else if (rows <= 4) bk::launch_pdl(ctrl_up_hip_kernel<128, 4>, gup, dim3(256), 0, s, ca, rows);
        else if (rows <= 8) bk::launch_pdl(ctrl_up_hip_kernel<128, 8>, gup, dim3(256), 0, s, ca, rows);
        else bk::launch_pdl(ctrl_up_hip_kernel<128, kDecodeRows>, gup, dim3(256), 0, s, ca, rows);
    } else {
        bk::launch_pdl(ctrl_up_kernel, gup, dim3(256), (size_t) rows * ca.rank * 4, s, ca, rows);
    }
    check("controllers/up");
    bk::launch_pdl(ctrl_blend_kernel, dim3((unsigned) rows, (unsigned) streams), dim3(kThreads), 0, s, ca);
    check("controllers/blend");
    if (want_router) {
        float* const f32 = ca.norm_out_arr[0] ? ca.norm_out_arr[0] : ca.norm_out;
        router_moe_plan_ep2_balanced(f32, ca.router.gate, ca.router.bias, rows, ca.router.k, 128,
                                     ca.router.weight_scale, ca.router.blobs, ca.router.rank, ca.router.logits,
                                     ca.router.ids, ca.router.rw, ca.router.ptr, ca.router.start, ca.router.n_groups,
                                     ca.router.dst, ca.router.tok, ca.router.owner_mask, ca.router.done_cnt, stream,
                                     ca.router.tally, ca.router.rec_blobs, ca.router.rec_n, ca.router.moe_tail_tau,
                                     ca.router.moe_tail_rank, ca.router.moe_singleton_tau);
    }
#else
    const unsigned z = (unsigned) ((rows + kDecodeRows - 1) / kDecodeRows);
    const int up_rows = std::min(rows, kDecodeRows);
    // 3-4 rows read their inputs once for 4 outputs (they are 8 rows x 18 KB), 5+ rows once for 2 (twice the blocks, half
    // the dots and sums on each one's chain), a lone row keeps rank blocks
    if (rows > kDecodeRows) {   // a batch window
        constexpr int O = 8, RM = kDecodeRows;   // 8 outputs' weights are 72 KB of shared memory
        auto* k = ctrl_down_wide_kernel<O, RM>;
        const size_t sm = (size_t) O * kWidth * 4;
        static thread_local int set_dev = -1;
        int dev = 0;
        cudaGetDevice(&dev);
        if (set_dev != dev) {
            cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm);
            set_dev = dev;
        }
        if (ca.rank % O) throw std::runtime_error("inkling2 controllers: rank");
        bk::launch_pdl(k, dim3((unsigned) (ca.rank / O), (unsigned) streams, (unsigned) ((rows + RM - 1) / RM)), dim3(kDownWarps * 32), sm, s, ca, rows);
    } else if (rows >= 9) bk::launch_pdl(ctrl_down_kernel<2, kDecodeRows>, dim3((unsigned) ca.rank / 2, (unsigned) streams, z), dim3(kDownWarps * 32), 0, s, ca, rows);
    else if (rows >= 5) bk::launch_pdl(ctrl_down_kernel<2, 8>, dim3((unsigned) ca.rank / 2, (unsigned) streams, 1u), dim3(kDownWarps * 32), 0, s, ca, rows);
    else if (rows >= 3) bk::launch_pdl(ctrl_down_kernel<4, 4>, dim3((unsigned) ca.rank / 4, (unsigned) streams, 1u), dim3(kDownWarps * 32), 0, s, ca, rows);
    else bk::launch_pdl(ctrl_down_kernel<1, 2>, dim3((unsigned) ca.rank, (unsigned) streams, 1u), dim3(kDownWarps * 32), 0, s, ca, rows);
    check("controllers/down");
    if (ca.rank == 64) bk::launch_pdl(ctrl_up_rows_kernel<64>, dim3((unsigned) (kWidth / 32), (unsigned) streams, z), dim3(256), 0, s, ca, rows);
    else bk::launch_pdl(ctrl_up_kernel, dim3((unsigned) (2 * kWidth / 32), (unsigned) streams, z), dim3(256), (size_t) up_rows * ca.rank * 4, s, ca, rows);
    check("controllers/up");
    bk::launch_pdl(ctrl_blend_kernel, dim3((unsigned) rows, (unsigned) streams), dim3(kThreads), 0, s, ca);
    check("controllers/blend");
#endif
}

void decode_prepare(const AttnPrep& a, int rows, void* stream) {
    if (rows <= 0) return;
    check_rows(rows, "decode_prepare");
    bk::launch_pdl(prepare_kernel, dim3((unsigned) rows, (unsigned) a.kv_heads), dim3(128), 0, (cudaStream_t) stream, a);
    check("decode_prepare");
}

#if defined(BASALT_HIP)
void decode_prepare_batch(const BatchAttnPrep& bp, int total_rows, void* stream) {
    if (total_rows <= 0) return;
    check_rows(total_rows, "decode_prepare_batch");
    BatchAttnPrepHip bh{};
    bh.base = bp.base;
    for (int i = 0; i < kDecodeRows; ++i) {
        bh.k_ring[i] = bp.k_ring[i];
        bh.v_ring[i] = bp.v_ring[i];
        bh.k_cache[i] = bp.k_cache[i];
        bh.v_cache[i] = bp.v_cache[i];
        bh.cap[i] = bp.cap[i];
    }
    for (int r = 0; r < total_rows; ++r) {
        const uint32_t s = (uint32_t) bp.slot_of[r];
        const uint32_t off = (uint32_t) bp.slot_off[s];
        const uint32_t r_loc = (uint32_t) bp.row_in_slot[r];
        bh.row_meta[r] = s | (off << 8) | (r_loc << 16);
    }
    bk::launch_pdl(prepare_batch_kernel, dim3((unsigned) total_rows, (unsigned) bp.base.kv_heads), dim3(128), 0,
                   (cudaStream_t) stream, bh);
    check("decode_prepare_batch");
}
#endif

void post_attn(const PostAttn& a, int rows, void* stream) {
    if (rows <= 0) return;
    check_rows(rows, "post_attn");
    if (a.n_blocks + (a.boundary ? 1 : 0) + 1 > kMaxMix) throw std::runtime_error("inkling2 post_attn: blocks");
    bk::launch_pdl(post_attn_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, a);
    check("post_attn");
}

#if defined(BASALT_HIP)
void post_attn_router_hip(const PostAttn& a, const RouterFuseArgs& r, int rows, void* stream) {
    if (rows <= 0) return;
    check_rows(rows, "post_attn_router_hip");
    if (a.n_blocks + (a.boundary ? 1 : 0) + 1 > kMaxMix)
        throw std::runtime_error("inkling2 post_attn_router_hip: blocks");
    RouterFuseArgs rf = r;
    resolve_router_moe_params(rf);
    const int64_t resident = (rows == 1)  ? hip_post_attn_router_resident_cached<1>()
                           : (rows <= 4) ? hip_post_attn_router_resident_cached<4>()
                           : (rows <= 8) ? hip_post_attn_router_resident_cached<8>()
                                         : hip_post_attn_router_resident_cached<kDecodeRows>();
    if (!a.mix_out && a.norm_out && rf.gate && rf.done_cnt && rf.k > 0 && rf.k <= 16 && resident >= 64) {
        cudaStream_t s = (cudaStream_t) stream;
        if (rows == 1) bk::launch_pdl(post_attn_router_hip_kernel<1>, dim3(64), dim3(256), 0, s, a, rf, rows);
        else if (rows <= 4) bk::launch_pdl(post_attn_router_hip_kernel<4>, dim3(64), dim3(256), 0, s, a, rf, rows);
        else if (rows <= 8) bk::launch_pdl(post_attn_router_hip_kernel<8>, dim3(64), dim3(256), 0, s, a, rf, rows);
        else bk::launch_pdl(post_attn_router_hip_kernel<kDecodeRows>, dim3(64), dim3(256), 0, s, a, rf, rows);
        check("post_attn_router_hip");
        return;
    }
    post_attn(a, rows, stream);
    if (!a.mix_out && a.norm_out && rf.gate && rf.done_cnt) {
        router_moe_plan_ep2_balanced(a.norm_out, rf.gate, rf.bias, rows, rf.k, 128, rf.weight_scale, rf.blobs, rf.rank,
                                     rf.logits, rf.ids, rf.rw, rf.ptr, rf.start, rf.n_groups, rf.dst, rf.tok,
                                     rf.owner_mask, rf.done_cnt, stream, rf.tally, rf.rec_blobs, rf.rec_n,
                                     rf.moe_tail_tau, rf.moe_tail_rank, rf.moe_singleton_tau);
    }
}
#endif

void moe_finish(const MoeFinish& a, int rows, void* stream) {
    if (rows <= 0) return;
    check_rows(rows, "moe_finish");
    bk::launch_pdl(moe_finish_kernel, dim3((unsigned) rows, kWidth / 256), dim3(256), 0, (cudaStream_t) stream, a);
    check("moe_finish");
}

#if defined(BASALT_HIP)
void moe_finish_mix_norm_hip(const MoeFinish& mf, const MixNorm& mn, int n_out, int rows, void* stream) {
    if (rows <= 0) return;
    check_rows(rows, "moe_finish_mix_norm_hip");
    if (mn.st.n < 1 || mn.st.n > kMaxMix || n_out < 1 || n_out > 3)
        throw std::runtime_error("inkling2 moe_finish_mix_norm_hip: states or outputs");
    bk::launch_pdl(moe_finish_mix_norm_hip_kernel, dim3((unsigned) rows, 1), dim3(kThreads), 0, (cudaStream_t) stream,
                   mf, mn, n_out);
    check("moe_finish_mix_norm_hip");
}
#endif

void moe_post_conv_decode(const float* moe_full, const int32_t* pos, const float* taps, float* ring, const float* resid,
                          int rows, float* out, float* tap, void* stream) {
    if (rows <= 0) return;
    check_rows(rows, "moe_post_conv_decode");
    bk::launch_pdl(moe_post_conv_decode_kernel, dim3((unsigned) rows, kWidth / 256), dim3(256), 0, (cudaStream_t) stream,
                   moe_full, pos, taps, ring, resid, rows, out, tap);
    check("moe_post_conv_decode");
}

}  // namespace basalt::models::inkling2
