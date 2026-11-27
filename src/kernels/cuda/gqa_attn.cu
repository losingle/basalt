// src/kernels/cuda/gqa_attn.cu - see include/basalt/kernels/gqa_attn.hpp.
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"
#if defined(__HIP_PLATFORM_AMD__)
#include "basalt/kernels/hip_wmma.cuh"
#endif

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <type_traits>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int GMAX = 8;               // query heads per KV head
constexpr int CHUNK = 32;             // cells per decode chunk
constexpr int kDecSplits = 64;        // a decode row's blocks per KV head (its chunks dealt round robin)
constexpr int kManySegs = 16;         // segments of a decode launch that fill the card with few splits
constexpr int HD = 256;              // the prompt kernel's head width
constexpr float kScaleLog2 = 0.0625f * 1.4426950408889634f;   // 1/sqrt(256) * log2(e)
constexpr float kNeg = -1e30f;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e)); std::exit(1); }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ---------------------------------------------------------------- decode
// Row t of a window sees positions [lo_t, hi_t): hi_t = pos0 + t + 1 (causal) or `hi`, lo_t = pos0 + t - window + 1 (a
// sliding window; pos0 - window + 1 for every row of a block's shared window; else 0); position p sits in cache cell p % cap.  Cells are split in CHUNK-position chunks from chunk
// `base`; block b of a row takes chunks b, b + gx, ... (gx from the capacity alone) and folds them in order, so a row's
// sums depend on its own range only, never on the window's rows or where the first cell is read from.
#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ void lds_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait 0xffff" ::: "memory");
#else
    __syncthreads();
#endif
}
__device__ __forceinline__ float fast_exp2f_hip(float x) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    float r;
    asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
#else
    return __builtin_amdgcn_exp2f(x);
#endif
}
#endif

struct Range {
    int64_t pos0 = 0, hi = 0, window = 0, cap = 0;
    int causal = 1, base = 0, block = 0, hi_rel = 0;
    const int32_t* pos_dev = nullptr;   // pos0 read from the device (a captured window)
};
__device__ __forceinline__ int64_t row_pos0(const Range& r) { return r.pos_dev ? (int64_t) *r.pos_dev : r.pos0; }
__device__ __forceinline__ int range_base(const Range& r) {
    if (r.pos_dev && r.window > 0) {
        const int64_t lo = max((int64_t) 0, row_pos0(r) - r.window + 1);
        return (int) (lo / CHUNK);
    }
    return r.base;
}
// A split cache (KvFar): true when cell c lives in the far buffers, `c` then its row there
__device__ __forceinline__ bool kv_far(const KvFar& f, int64_t& c) {
    if (c < f.at) return false;
    c -= f.at;
    return true;
}

// The windows one launch takes: segment k is rows [row0[k], row0[k + 1]) of q, the partials and the output, its 16-row
// tiles of (row, head) pairs [tile0[k], tile0[k + 1]) of the grid, with its own cache and range.  Each block and each
// merged row computes exactly what a launch of its segment alone would.
constexpr int kMaxSegs = kWindowSegsMax;
struct DecSegs {
    int n = 1;
    int row0[kMaxSegs + 1] = {};
    int tile0[kMaxSegs + 1] = {};
    const __half* kc[kMaxSegs] = {};
    const __half* vc[kMaxSegs] = {};
    const uint16_t* ks[kMaxSegs] = {};
    const uint16_t* vs[kMaxSegs] = {};
    KvInt8 q8[kMaxSegs] = {};
    KvFar far_kv[kMaxSegs] = {};
    Range r[kMaxSegs];
};
struct MergeSegs {
    int n = 1;
    int row0[kMaxSegs + 1] = {};
    Range r[kMaxSegs];
};
static_assert(sizeof(DecSegs) <= 32764, "the segments fit a launch's parameters");
static_assert(sizeof(MergeSegs) <= 32764, "the merge segments fit a launch's parameters");
#if defined(__HIP_PLATFORM_AMD__)
struct FastDec1 {
    const void* kc = nullptr;
    const void* vc = nullptr;
    const uint16_t* ks = nullptr;
    const uint16_t* vs = nullptr;
    Range r;
    int T = 0;
    bool nt_load = false;
};

inline bool gqa_nt_load_enabled() {
    static const bool v = [] {
        const char* e = std::getenv("BASALT_GQA_NT");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    return v;
}
#endif
__device__ __forceinline__ int seg_of(const int* first, int n, int i) {
    int k = 0;
    while (k + 1 < n && i >= first[k + 1]) ++k;
    return k;
}
__device__ __forceinline__ int64_t row_hi(const Range& r, int t) {
    if (r.causal) return row_pos0(r) + t + 1;
    return r.hi_rel ? row_pos0(r) + r.hi : r.hi;
}
__device__ __forceinline__ int64_t row_lo(const Range& r, int t) {
    return r.window > 0 ? max((int64_t) 0, row_pos0(r) + (r.block ? 0 : t) - r.window + 1) : 0;
}

template <int HD>
__device__ __forceinline__ void decode_merge_body(const float* part, int n_head, int gx, float* out, const float* gate_q,
                                                  uint16_t* gated16, int h, int row, int d, const Range& r, int t,
                                                  uint16_t* out_bf16 = nullptr) {
    const float* p = part + ((int64_t) row * n_head + h) * gx * (HD + 2);
    const int64_t chunks = (row_hi(r, t) + CHUNK - 1) / CHUNK - range_base(r);   // the row's chunks from the first split's
    const int used = (int) max((int64_t) 1, min((int64_t) gx, chunks));
    float m = kNeg;
    for (int b = 0; b < used; ++b) m = fmaxf(m, p[(int64_t) b * (HD + 2)]);
    float l = 0.0f, a = 0.0f;
    for (int b = 0; b < used; ++b) {
        const float* pb = p + (int64_t) b * (HD + 2);
#if defined(__HIP_PLATFORM_AMD__)
        const float w = fast_exp2f_hip(pb[0] - m);
#else
        const float w = exp2f(pb[0] - m);
#endif
        l = fmaf(pb[1], w, l);
        a = fmaf(pb[2 + d], w, a);
    }
    const float o = a / l;
    const int64_t i = ((int64_t) row * n_head + h) * HD + d;
    if (out) out[i] = o;
    if (out_bf16) out_bf16[i] = __bfloat16_as_ushort(__float2bfloat16_rn(o));
    if (gated16) {
        const float g = gate_q[((int64_t) row * n_head + h) * 2 * HD + HD + d];
#if defined(__HIP_PLATFORM_AMD__)
        gated16[i] = __bfloat16_as_ushort(__float2bfloat16_rn(o / (1.0f + fast_exp2f_hip(-g * 1.4426950408889634f))));
#else
        gated16[i] = __bfloat16_as_ushort(__float2bfloat16_rn(o / (1.0f + expf(-g))));
#endif
    }
}

// Block (query head, row t), one thread per dim: the row's splits merged in order.  Splits past the row's last chunk
// saw no cell of it ({max kNeg, sum 0, zeros}: every term they add is an exact zero), so the merge stops at the last
// split that holds one of its cells; the sums and their order are those of the full loop.
template <int HD>
__global__ void __launch_bounds__(HD) decode_merge_single_kernel(const float* part, int n_head, int gx, float* out,
                                                                 const float* gate_q, uint16_t* gated16, const Range r,
                                                                 uint16_t* out_bf16 = nullptr) {
    pdl_launch_dependents();
    pdl_wait();
    const int h = blockIdx.x, row = blockIdx.y, d = threadIdx.x;
    decode_merge_body<HD>(part, n_head, gx, out, gate_q, gated16, h, row, d, r, row, out_bf16);
}

template <int HD>
__global__ void __launch_bounds__(HD) decode_merge_kernel(const float* part, int n_head, int gx, float* out, const float* gate_q,
                                                          uint16_t* gated16, const MergeSegs segs,
                                                          uint16_t* out_bf16 = nullptr) {
    pdl_launch_dependents();
    pdl_wait();
    const int h = blockIdx.x, row = blockIdx.y, d = threadIdx.x;   // row: of the launch, t: of its segment
    const int k = seg_of(segs.row0, segs.n, row), t = row - segs.row0[k];
    decode_merge_body<HD>(part, n_head, gx, out, gate_q, gated16, h, row, d, segs.r[k], t, out_bf16);
}

// the splits a row's chunks go to: from the capacity's chunks alone
int decode_splits(int64_t n_chunks) { return (int) std::max<int64_t>(1, std::min<int64_t>(kDecSplits, n_chunks)); }

// ---------------------------------------------------------------- prompt: shared helpers
#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, const void* p) {
    basalt::kernels::hip_wmma::ldsm_x2(r0, r1, p);
}
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    basalt::kernels::hip_wmma::ldsm_x4(r0, r1, r2, r3, p);
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    basalt::kernels::hip_wmma::ldsm_x4_t(r0, r1, r2, r3, p);
}
__device__ __forceinline__ void mma16816(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    basalt::kernels::hip_wmma::mma_m16n8k16_f16(c, a0, a1, a2, a3, b0, b1);
}
__device__ __forceinline__ void mma16816_h(unsigned (&c)[2], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                           unsigned b1) {
    basalt::kernels::hip_wmma::mma_m16n8k16_f16_h(c, a0, a1, a2, a3, b0, b1);
}
__device__ __forceinline__ void mma16832_s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                            unsigned b1) {
    basalt::kernels::hip_wmma::mma_m16n8k32_s8(c, static_cast<int>(a0), static_cast<int>(a1), static_cast<int>(a2),
                                                static_cast<int>(a3), static_cast<int>(b0), static_cast<int>(b1));
}
__device__ __forceinline__ void ldsm_x2_t(unsigned& r0, unsigned& r1, const void* p) {
    basalt::kernels::hip_wmma::ldsm_x2_t(r0, r1, p);
}
#else
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma16816(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816_h(unsigned (&c)[2], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                           unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16832_s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                            unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldsm_x2_t(unsigned& r0, unsigned& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}
#endif

// ---------------------------------------------------------------- decode on the tensor cores
// Block (split b, KV head, NTL tiles of 16 query rows): the rows are the window's (row, head) pairs of the KV group,
// m = t G + h.  Its chunks b, b + gx, ... of CHUNK cells: K and V decoded to fp16 in shared memory once for every tile,
// S = Q K^T on mma m16n8k16 (fp16 in, fp32 accumulate), an online softmax per row over its cells, O = O alpha + P V (P in
// fp16) on mma; the rows' partials {max, sum, O} go to the merge.  A tile stops at its own rows' last chunk.  Every row's
// arithmetic is its own (mma columns and rows never meet, a row keeps its place in its tile), the chunks follow positions
// and the splits the capacity, so a row's bits are the same at any window width and any NTL.
template <int HD, bool I8, bool F4, int NTL, bool FP8_SC = false>
// Two tiles: warp w takes tile w / 2 and the dims (w % 2) HD / 2 .. of its P V; S, the softmax and P of the tile's rows
// stay in its registers (the tile's two warps compute them alike), each row's sum taken in the order of the one-tile
// path's warp sum over the cell index, so a chunk needs two block barriers and the bits are the one-tile path's.
// (launched through launch_pdl: q and the cache come from the kernels before, read after pdl_wait, so not __restrict__;
// three blocks an SM at head width 128)
// F4 (with I8): the quantized cache is NVFP4 (KvInt8::fp4), each 8 values from 4 code bytes and their group's scale byte
__global__ void __launch_bounds__(128, HD == 128 ? 3 : 1)
    decode_mma_kernel(const float* q_all, int n_head, int n_kv, const DecSegs segs, int n_chunks, float scale, float* part_all) {
    constexpr int LD = HD + 8;          // padded rows (halves): ldmatrix without bank conflicts
    constexpr int NT = HD / 32;         // P V: a warp's 8-dim tiles
    constexpr int R = 16 * NTL;         // the block's rows
    constexpr int PL = CHUNK + 8;       // a probability row (halves): 16-byte aligned rows, ldmatrix without bank conflicts
    __shared__ __align__(16) __half qs[R][LD];
    __shared__ __align__(16) __half ks[CHUNK][LD];
    __shared__ __align__(16) __half vs[CHUNK][LD];
    __shared__ float ss[R][CHUNK + 1];
    // the chunk's fp16 probabilities, rows of PL, written over its K tile once every warp's S = Q K^T is done (the next
    // chunk's K is staged after the chunk's last barrier)
    __half* const ps = &ks[0][0];
    static_assert(R * PL <= CHUNK * LD, "decode attention: the probabilities fit the K tile");
    __shared__ float rm[R], rl[R], ra[R];
    __shared__ int64_t rlo[R], rhi[R];
    pdl_launch_dependents();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int kvh = blockIdx.y, gx = gridDim.x, G = n_head / n_kv;
    const int sk = seg_of(segs.tile0, segs.n, (int) blockIdx.z), row0 = segs.row0[sk], T = segs.row0[sk + 1] - row0;
    const Range r = segs.r[sk];
    const __half* kc = segs.kc[sk];
    const __half* vc = segs.vc[sk];
    const uint16_t* ksc = segs.ks[sk];
    const uint16_t* vsc = segs.vs[sk];
    const KvInt8 q8 = segs.q8[sk];
    const KvFar fr = segs.far_kv[sk];
    const float* q = q_all + (int64_t) row0 * n_head * HD;
    float* part = part_all + (int64_t) row0 * n_head * gx * (HD + 2);
    const int M = T * G, m0 = ((int) blockIdx.z - segs.tile0[sk]) * R;
    const auto fp8_to_u4 = [&](uint2 u, float sc) -> uint4 {
        __half2 h[4];
        const uint8_t* b = reinterpret_cast<const uint8_t*>(&u);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            __nv_fp8_e4m3 q0, q1;
            q0.__x = b[2 * e];
            q1.__x = b[2 * e + 1];
            h[e] = __floats2half2_rn((float) q0 * sc, (float) q1 * sc);
        }
        return *reinterpret_cast<uint4*>(h);
    };
    // the chunk's cells [from, to) of K and V as fp16 (int8: code x scale, fp8: code x per-head scale), zero past the last row's cells
    const auto load_kv = [&](int64_t c0, int64_t hi_max, int from, int to) {
        const int64_t cell0 = c0 % r.cap;
        for (int idx = tid; idx < CHUNK * HD / 8; idx += 128) {
            const int cell = idx / (HD / 8), d8 = (idx - cell * (HD / 8)) * 8;
            if (cell < from || cell >= to) continue;
            uint4 kw = make_uint4(0, 0, 0, 0), vw = make_uint4(0, 0, 0, 0);
            if (c0 + cell < hi_max) {
                int64_t ce = cell0 + cell;
                if (ce >= r.cap) ce -= r.cap;
                const bool far_kv = kv_far(fr, ce);
                const int64_t row = ce * n_kv + kvh;
                if constexpr (FP8_SC) {
                    const int64_t sc_idx = (int64_t) kvh * r.cap + ce;
                    const float sk = __half2float(__ushort_as_half(ksc[sc_idx]));
                    const float sv = __half2float(__ushort_as_half(vsc[sc_idx]));
                    const uint2 ku = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(kc) + row * HD + d8);
                    const uint2 vu = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(vc) + row * HD + d8);
                    kw = fp8_to_u4(ku, sk);
                    vw = fp8_to_u4(vu, sv);
                } else if constexpr (F4) {
                    const KvInt8& c8 = far_kv ? fr.q8 : q8;
                    const uint8_t* kb = reinterpret_cast<const uint8_t*>(c8.k) + row * (HD / 2) + d8 / 2;
                    const uint8_t* vb = reinterpret_cast<const uint8_t*>(c8.v) + row * (HD / 2) + d8 / 2;
                    kw = kv4_decode8(*reinterpret_cast<const uint32_t*>(kb),
                                     reinterpret_cast<const uint8_t*>(c8.ks)[row * (HD / 16) + d8 / 16]);
                    vw = kv4_decode8(*reinterpret_cast<const uint32_t*>(vb),
                                     reinterpret_cast<const uint8_t*>(c8.vs)[row * (HD / 16) + d8 / 16]);
                } else if constexpr (I8) {
                    const KvInt8& c8 = far_kv ? fr.q8 : q8;
                    const float sk = __half2float(__ushort_as_half(c8.ks[row * (HD / 64) + d8 / 64]));
                    const float sv = __half2float(__ushort_as_half(c8.vs[row * (HD / 64) + d8 / 64]));
                    int8_t kb[8], vb[8];
                    *reinterpret_cast<int2*>(kb) = *reinterpret_cast<const int2*>(c8.k + row * HD + d8);
                    *reinterpret_cast<int2*>(vb) = *reinterpret_cast<const int2*>(c8.v + row * HD + d8);
                    __half2 kh[4], vh[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        kh[e] = __floats2half2_rn((float) kb[2 * e] * sk, (float) kb[2 * e + 1] * sk);
                        vh[e] = __floats2half2_rn((float) vb[2 * e] * sv, (float) vb[2 * e + 1] * sv);
                    }
                    kw = *reinterpret_cast<uint4*>(kh);
                    vw = *reinterpret_cast<uint4*>(vh);
                } else {
                    kw = *reinterpret_cast<const uint4*>((far_kv ? (const __half*) fr.k : kc) + row * HD + d8);
                    vw = *reinterpret_cast<const uint4*>((far_kv ? (const __half*) fr.v : vc) + row * HD + d8);
                }
            }
            *reinterpret_cast<uint4*>(&ks[cell][d8]) = kw;
            *reinterpret_cast<uint4*>(&vs[cell][d8]) = vw;
        }
    };
    // the next chunk's cells are fetched into registers while this one is computed (the same values, the same order of
    // arithmetic: only when the loads are issued changes); an int8 cache's codes take the first two words
    constexpr int NI = CHUNK * HD / 8 / 128;
    using Word = std::conditional_t<I8 || FP8_SC, uint2, uint4>;
    Word pk[NI], pv[NI];
    uint16_t psk[NI], psv[NI];
    unsigned pmask = 0;
    const auto fetch = [&](int64_t c0, int64_t hi_max) {
        const int64_t cell0 = c0 % r.cap;
        pmask = 0;
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int idx = tid + j * 128, cell = idx / (HD / 8), d8 = (idx - cell * (HD / 8)) * 8;
            if (c0 + cell < hi_max) {
                int64_t ce = cell0 + cell;
                if (ce >= r.cap) ce -= r.cap;
                const bool far_kv = kv_far(fr, ce);
                const int64_t row = ce * n_kv + kvh;
                if constexpr (FP8_SC) {
                    const int64_t sc_idx = (int64_t) kvh * r.cap + ce;
                    psk[j] = ksc[sc_idx];
                    psv[j] = vsc[sc_idx];
                    pk[j] = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(kc) + row * HD + d8);
                    pv[j] = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(vc) + row * HD + d8);
                } else if constexpr (F4) {
                    const KvInt8& c8 = far_kv ? fr.q8 : q8;
                    psk[j] = reinterpret_cast<const uint8_t*>(c8.ks)[row * (HD / 16) + d8 / 16];
                    psv[j] = reinterpret_cast<const uint8_t*>(c8.vs)[row * (HD / 16) + d8 / 16];
                    pk[j].x = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(c8.k) + row * (HD / 2) + d8 / 2);
                    pv[j].x = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(c8.v) + row * (HD / 2) + d8 / 2);
                } else if constexpr (I8) {
                    const KvInt8& c8 = far_kv ? fr.q8 : q8;
                    psk[j] = c8.ks[row * (HD / 64) + d8 / 64];
                    psv[j] = c8.vs[row * (HD / 64) + d8 / 64];
                    pk[j] = *reinterpret_cast<const uint2*>(c8.k + row * HD + d8);
                    pv[j] = *reinterpret_cast<const uint2*>(c8.v + row * HD + d8);
                } else {
                    pk[j] = *reinterpret_cast<const uint4*>((far_kv ? (const __half*) fr.k : kc) + row * HD + d8);
                    pv[j] = *reinterpret_cast<const uint4*>((far_kv ? (const __half*) fr.v : vc) + row * HD + d8);
                }
                pmask |= 1u << j;
            }
        }
    };
    const auto commit = [&]() {
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int idx = tid + j * 128, cell = idx / (HD / 8), d8 = (idx - cell * (HD / 8)) * 8;
            uint4 kw = make_uint4(0, 0, 0, 0), vw = make_uint4(0, 0, 0, 0);
            if ((pmask >> j) & 1u) {
                if constexpr (FP8_SC) {
                    kw = fp8_to_u4(pk[j], __half2float(__ushort_as_half(psk[j])));
                    vw = fp8_to_u4(pv[j], __half2float(__ushort_as_half(psv[j])));
                } else if constexpr (F4) {
                    kw = kv4_decode8(pk[j].x, psk[j]);
                    vw = kv4_decode8(pv[j].x, psv[j]);
                } else if constexpr (I8) {
                    const float sk = __half2float(__ushort_as_half(psk[j]));
                    const float sv = __half2float(__ushort_as_half(psv[j]));
                    int8_t kb[8], vb[8];
                    *reinterpret_cast<uint2*>(kb) = pk[j];
                    *reinterpret_cast<uint2*>(vb) = pv[j];
                    __half2 kh[4], vh[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        kh[e] = __floats2half2_rn((float) kb[2 * e] * sk, (float) kb[2 * e + 1] * sk);
                        vh[e] = __floats2half2_rn((float) vb[2 * e] * sv, (float) vb[2 * e + 1] * sv);
                    }
                    kw = *reinterpret_cast<uint4*>(kh);
                    vw = *reinterpret_cast<uint4*>(vh);
                } else {
                    kw = pk[j];
                    vw = pv[j];
                }
            }
            *reinterpret_cast<uint4*>(&ks[cell][d8]) = kw;
            *reinterpret_cast<uint4*>(&vs[cell][d8]) = vw;
        }
    };
    bool staged = false;
    // before the wait: the rows' ranges (positions come from the host) and, of the block's first chunk, the cells below
    // the window's first position, which earlier windows wrote; the window's own cells and the queries come after it
    if (tid < R) {
        const int m = m0 + tid;
        rlo[tid] = m < M ? row_lo(r, m / G) : 0;
        rhi[tid] = m < M ? row_hi(r, m / G) : 0;
        rm[tid] = kNeg;
        rl[tid] = 0.0f;
    }
    __syncthreads();
    int64_t hi_max = 0, tile_hi[NTL];   // past every row's cells, past each tile's
#pragma unroll
    for (int j = 0; j < NTL; ++j) {
        tile_hi[j] = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) tile_hi[j] = max(tile_hi[j], rhi[16 * j + i]);
        hi_max = max(hi_max, tile_hi[j]);
    }
    const int r_base = range_base(r);
    const int64_t first_c0 = (int64_t) (r_base + blockIdx.x) * CHUNK;
    const int64_t own = row_pos0(r);   // cells from the window's first position on are this window's (written just before)
    const int pre = (int) max((int64_t) 0, min((int64_t) CHUNK, own - first_c0));
    if ((int) blockIdx.x < n_chunks && first_c0 < hi_max && pre > 0) load_kv(first_c0, hi_max, 0, pre);
    pdl_wait();
    for (int idx = tid; idx < R * HD; idx += 128) {
        const int i = idx / HD, d = idx - i * HD, m = m0 + i;
        const float v = m < M ? q[((int64_t) (m / G) * n_head + kvh * G + m % G) * HD + d] * scale : 0.0f;
        qs[i][d] = __float2half_rn(v);
    }
    float acc[NTL][NT][4];
#pragma unroll
    for (int j = 0; j < NTL; ++j)
#pragma unroll
        for (int n = 0; n < NT; ++n) acc[j][n][0] = acc[j][n][1] = acc[j][n][2] = acc[j][n][3] = 0.0f;
    float acc2[HD / 16][4], rmr[2] = {kNeg, kNeg}, rlr[2] = {0.0f, 0.0f};   // two tiles: a warp's rows g, g + 8 of its tile
#pragma unroll
    for (int n = 0; n < HD / 16; ++n) acc2[n][0] = acc2[n][1] = acc2[n][2] = acc2[n][3] = 0.0f;
    for (int chunk = blockIdx.x; chunk < n_chunks; chunk += gx) {
        const int64_t c0 = (int64_t) (r_base + chunk) * CHUNK;
        if (c0 >= hi_max) break;   // past every row's cells
        if (staged) commit();
        else load_kv(c0, hi_max, chunk == (int) blockIdx.x ? pre : 0, CHUNK);   // the first chunk's earlier cells are in
        staged = false;
        __syncthreads();
        if (chunk + gx < n_chunks) {   // the chunk after this one, in flight while this one is computed
            const int64_t c02 = (int64_t) (r_base + chunk + gx) * CHUNK;
            if (c02 < hi_max) {
                fetch(c02, hi_max);
                staged = true;
            }
        }
        if constexpr (NTL == 2) {
            const int j = warp >> 1, dh = warp & 1;
            if (c0 < tile_hi[j]) {
                // S of the tile's 16 rows and the chunk's 32 cells: s[nc] the cells nc 8 .. nc 8 + 7
                float s[CHUNK / 8][4];
#pragma unroll
                for (int nc = 0; nc < CHUNK / 8; ++nc) s[nc][0] = s[nc][1] = s[nc][2] = s[nc][3] = 0.0f;
#pragma unroll
                for (int k = 0; k < HD; k += 16) {
                    unsigned a0, a1, a2, a3;
                    ldsm_x4(a0, a1, a2, a3, &qs[16 * j + (lane & 15)][k + (lane >> 4) * 8]);
#pragma unroll
                    for (int nc = 0; nc < CHUNK / 8; ++nc) {
                        unsigned b0, b1;
                        ldsm_x2(b0, b1, &ks[nc * 8 + (lane & 7)][k + ((lane >> 3) & 1) * 8]);
                        mma16816(s[nc], a0, a1, a2, a3, b0, b1);
                    }
                }
                // rows ia (s[..][0..1]) and ib (s[..][2..3]), cell nc 8 + 2 c + e; a row's cells are its quad's
                const int ia = 16 * j + g, ib = ia + 8;
                float mxa = kNeg, mxb = kNeg;
#pragma unroll
                for (int nc = 0; nc < CHUNK / 8; ++nc)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int64_t pos = c0 + nc * 8 + 2 * c + e;
                        s[nc][e] = pos >= rlo[ia] && pos < rhi[ia] ? s[nc][e] : -INFINITY;
                        s[nc][2 + e] = pos >= rlo[ib] && pos < rhi[ib] ? s[nc][2 + e] : -INFINITY;
                        mxa = fmaxf(mxa, s[nc][e]);
                        mxb = fmaxf(mxb, s[nc][2 + e]);
                    }
#pragma unroll
                for (int o = 1; o <= 2; o <<= 1) {
                    mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, o));
                    mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, o));
                }
                const float mna = fmaxf(rmr[0], mxa), mnb = fmaxf(rmr[1], mxb);
#pragma unroll
                for (int nc = 0; nc < CHUNK / 8; ++nc)
#pragma unroll
                    for (int q4 = 0; q4 < 4; ++q4)
                        s[nc][q4] = s[nc][q4] == -INFINITY ? 0.0f : exp2f(s[nc][q4] - (q4 < 2 ? mna : mnb));
                // each row's sum over the cell index's bits 4, 3 (the n blocks), 2, 1 (the quad), 0 (the pair)
                float l[2];
#pragma unroll
                for (int hr = 0; hr < 2; ++hr) {
                    float w[2];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float u0 = s[0][2 * hr + e] + s[2][2 * hr + e], u1 = s[1][2 * hr + e] + s[3][2 * hr + e];
                        w[e] = u0 + u1;
                        w[e] += __shfl_xor_sync(0xffffffffu, w[e], 2);
                        w[e] += __shfl_xor_sync(0xffffffffu, w[e], 1);
                    }
                    l[hr] = w[0] + w[1];
                }
                const float ala = exp2f(rmr[0] - mna), alb = exp2f(rmr[1] - mnb);
                rlr[0] = fmaf(rlr[0], ala, l[0]);
                rlr[1] = fmaf(rlr[1], alb, l[1]);
                rmr[0] = mna;
                rmr[1] = mnb;
#pragma unroll
                for (int n = 0; n < HD / 16; ++n) {
                    acc2[n][0] *= ala;
                    acc2[n][1] *= ala;
                    acc2[n][2] *= alb;
                    acc2[n][3] *= alb;
                }
                // O = O alpha + P V: P as the A fragments (k step kk the cells 16 kk ..), the warp's half of the dims
                const auto h2 = [](float lo, float hi) {
                    const __half2 h = __floats2half2_rn(lo, hi);
                    return *reinterpret_cast<const unsigned*>(&h);
                };
#pragma unroll
                for (int kk = 0; kk < CHUNK / 16; ++kk) {
                    const unsigned a0 = h2(s[2 * kk][0], s[2 * kk][1]), a1 = h2(s[2 * kk][2], s[2 * kk][3]);
                    const unsigned a2 = h2(s[2 * kk + 1][0], s[2 * kk + 1][1]), a3 = h2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
                    for (int n = 0; n < HD / 16; ++n) {
                        unsigned b0, b1;
                        ldsm_x2_t(b0, b1, &vs[kk * 16 + (lane & 15)][dh * (HD / 2) + n * 8]);
                        mma16816(acc2[n], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
        } else {
            // S = Q K^T: warp w the cells 8w .. 8w + 7 of each tile
#pragma unroll
            for (int job = warp; job < NTL * (CHUNK / 8); job += 4) {
                const int j = job / (CHUNK / 8), nc = job - j * (CHUNK / 8);
                if (c0 >= tile_hi[j]) continue;
                float s4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int k = 0; k < HD; k += 16) {
                    unsigned a0, a1, a2, a3, b0, b1;
                    ldsm_x4(a0, a1, a2, a3, &qs[16 * j + (lane & 15)][k + (lane >> 4) * 8]);
                    ldsm_x2(b0, b1, &ks[nc * 8 + (lane & 7)][k + ((lane >> 3) & 1) * 8]);
                    mma16816(s4, a0, a1, a2, a3, b0, b1);
                }
                ss[16 * j + g][nc * 8 + 2 * c] = s4[0];
                ss[16 * j + g][nc * 8 + 2 * c + 1] = s4[1];
                ss[16 * j + g + 8][nc * 8 + 2 * c] = s4[2];
                ss[16 * j + g + 8][nc * 8 + 2 * c + 1] = s4[3];
            }
            __syncthreads();
            // each row: the chunk's max over its cells, p = exp2(s - max') there (0 elsewhere), the running {max, sum}
            for (int i = warp; i < R; i += 4) {
                if (c0 >= tile_hi[i / 16]) continue;
                float pv[CHUNK / 32], mx = kNeg;
#pragma unroll
                for (int u = 0; u < CHUNK / 32; ++u) {
                    const int cc = lane + 32 * u;
                    const int64_t pos = c0 + cc;
                    pv[u] = pos >= rlo[i] && pos < rhi[i] ? ss[i][cc] : -INFINITY;
                    mx = fmaxf(mx, pv[u]);
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float mold = rm[i], mnew = fmaxf(mold, mx);
                __syncwarp();   // every lane has read rm[i] before lane 0 writes it
                float l = 0.0f;
#pragma unroll
                for (int u = 0; u < CHUNK / 32; ++u) {
                    const float p = pv[u] == -INFINITY ? 0.0f : exp2f(pv[u] - mnew);
                    ps[i * PL + lane + 32 * u] = __float2half_rn(p);
                    l += p;
                }
                l = warp_sum(l);
                if (lane == 0) {
                    const float alpha = exp2f(mold - mnew);
                    ra[i] = alpha;
                    rl[i] = fmaf(rl[i], alpha, l);
                    rm[i] = mnew;
                }
            }
            __syncthreads();
            // O = O alpha + P V: warp w the dims w HD / 4 .. of each tile, a V fragment loaded once for every tile
            {
                bool on[NTL];
#pragma unroll
                for (int j = 0; j < NTL; ++j) {
                    on[j] = c0 < tile_hi[j];
                    if (!on[j]) continue;
                    const float ag = ra[16 * j + g], ag8 = ra[16 * j + g + 8];
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        acc[j][n][0] *= ag;
                        acc[j][n][1] *= ag;
                        acc[j][n][2] *= ag8;
                        acc[j][n][3] *= ag8;
                    }
                }
#pragma unroll
                for (int kk = 0; kk < CHUNK; kk += 16) {
                    unsigned a[NTL][4];
#pragma unroll
                    for (int j = 0; j < NTL; ++j)
                        if (on[j])
                            ldsm_x4(a[j][0], a[j][1], a[j][2], a[j][3], &ps[(16 * j + (lane & 15)) * PL + kk + (lane >> 4) * 8]);
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        unsigned b0, b1;
                        ldsm_x2_t(b0, b1, &vs[kk + (lane & 15)][warp * (HD / 4) + n * 8]);
#pragma unroll
                        for (int j = 0; j < NTL; ++j)
                            if (on[j]) mma16816(acc[j][n], a[j][0], a[j][1], a[j][2], a[j][3], b0, b1);
                    }
                }
            }
        }
        __syncthreads();   // the shared tiles are free for the next chunk
    }
    if constexpr (NTL == 2) {
        const int j = warp >> 1, dh = warp & 1;
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int m = m0 + 16 * j + g + 8 * hr;
            if (m >= M) continue;
            float* out = part + (((int64_t) (m / G) * n_head + (int64_t) kvh * G + m % G) * gx + blockIdx.x) * (HD + 2);
            if (dh == 0 && c == 0) {
                out[0] = rmr[hr];
                out[1] = rlr[hr];
            }
#pragma unroll
            for (int n = 0; n < HD / 16; ++n) {
                const int d = dh * (HD / 2) + n * 8 + 2 * c;
                out[2 + d] = acc2[n][2 * hr];
                out[3 + d] = acc2[n][2 * hr + 1];
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < NTL; ++j)
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                const int i = 16 * j + g + 8 * hr, m = m0 + i;
                if (m >= M) continue;
                float* out = part + (((int64_t) (m / G) * n_head + (int64_t) kvh * G + m % G) * gx + blockIdx.x) * (HD + 2);
                if (warp == 0 && c == 0) {
                    out[0] = rm[i];
                    out[1] = rl[i];
                }
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int d = warp * (HD / 4) + n * 8 + 2 * c;
                    out[2 + d] = acc[j][n][2 * hr];
                    out[3 + d] = acc[j][n][2 * hr + 1];
                }
            }
    }
}

#if defined(__HIP_PLATFORM_AMD__)
template <class T>
__device__ __forceinline__ const T __attribute__((address_space(1)))* gqa_as_gptr(const T* p) {
    return (const T __attribute__((address_space(1)))*) p;
}
template <class T>
__device__ __forceinline__ T __attribute__((address_space(1)))* gqa_as_gptr(T* p) {
    return (T __attribute__((address_space(1)))*) p;
}

template <bool NT>
__device__ __forceinline__ uint32_t __attribute__((__vector_size__(16))) gqa_load_u32x4(
    const uint32_t __attribute__((__vector_size__(16))) __attribute__((address_space(1)))* p) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    if constexpr (NT) return __builtin_nontemporal_load(p);
#endif
    return *p;
}

template <bool SCALE>
__device__ __forceinline__ void gqa_unpack_fp8_16_to_lds(
    uint32_t __attribute__((__vector_size__(16))) uval, float scale, int k_ld_row, int k_ld_col,
    _Float16 (&s_dst)[16][128 + 8]) {
    using u32x4_v = uint32_t __attribute__((__vector_size__(16)));
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const uint32_t w0 = uval[p * 2 + 0];
        const uint32_t w1 = uval[p * 2 + 1];
        auto a0 = __builtin_amdgcn_cvt_pk_f32_fp8(w0, false);
        auto b0 = __builtin_amdgcn_cvt_pk_f32_fp8(w0, true);
        auto a1 = __builtin_amdgcn_cvt_pk_f32_fp8(w1, false);
        auto b1 = __builtin_amdgcn_cvt_pk_f32_fp8(w1, true);
        if constexpr (SCALE) {
            a0 *= scale;
            b0 *= scale;
            a1 *= scale;
            b1 *= scale;
        }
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
#else
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&uval);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        __nv_fp8_e4m3 q;
        q.__x = bytes[i];
        const float v = SCALE ? ((float) q * scale) : (float) q;
        s_dst[k_ld_row][k_ld_col * 16 + i] = static_cast<_Float16>(v);
    }
#endif
}

template <int MTILES, bool FP8_KV = false>
__device__ __forceinline__ void decode_wmma_fast_hd128_body(
    const float* q, int n_head, int n_kv, const void* kc, const void* vc, const uint16_t* ksc, const uint16_t* vsc,
    const Range r, int T, bool nt_load_cfg, int n_chunks, float scale, float* part, float* out_all,
    uint16_t* out_bf16_all = nullptr) {
    constexpr int kHD = 128;
    constexpr int kM = MTILES * 16;
    using f16x8_v = _Float16 __attribute__((__vector_size__(8 * sizeof(_Float16))));
    using f32x8_v = float __attribute__((__vector_size__(8 * sizeof(float))));
    using u32x4_v = uint32_t __attribute__((__vector_size__(16)));

    __shared__ union {
        _Float16 q[kM][kHD];
        float qkt[4][kM][16];
    } u;
    __shared__ _Float16 s_k[16][kHD + 8];
    __shared__ _Float16 s_v[16][kHD + 8];
    __shared__ _Float16 s_p[kM][16];
    __shared__ float s_ks[16];
    __shared__ float s_vs[16];
    __shared__ float s_corr[kM];
    __shared__ float s_m[kM];
    __shared__ float s_l[kM];
    __shared__ int64_t rlo[kM], rhi[kM];

    pdl_launch_dependents();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m_lane = lane & 15, k_half = lane >> 4;
    const int kvh = (int) blockIdx.y, gx = (int) gridDim.x, G = n_head / n_kv;
    const int M = T * G;
    const int r_base = range_base(r);

    if (tid < kM) {
        rlo[tid] = tid < M ? row_lo(r, tid / G) : 0;
        rhi[tid] = tid < M ? row_hi(r, tid / G) : 0;
        s_m[tid] = kNeg;
        s_l[tid] = 0.0f;
        s_corr[tid] = 0.0f;
    }
    for (int i = tid; i < kM * 16; i += 128) s_p[i >> 4][i & 15] = static_cast<_Float16>(0.f);
    lds_barrier();
    pdl_wait();

    int64_t lo_min = rlo[0], lo_max = rlo[0], hi_min = rhi[0], hi_max = rhi[0];
#pragma unroll
    for (int i = 1; i < kM; ++i) {
        if (i < M) {
            lo_min = min(lo_min, rlo[i]);
            lo_max = max(lo_max, rlo[i]);
            hi_min = min(hi_min, rhi[i]);
            hi_max = max(hi_max, rhi[i]);
        }
    }

    for (int idx = tid; idx < kM * kHD; idx += 128) {
        const int m = idx >> 7, d = idx & 127;
        const float v = m < M ? (*gqa_as_gptr(q + ((int64_t) (m / G) * n_head + kvh * G + m % G) * kHD + d)) * scale : 0.0f;
        u.q[m][d] = static_cast<_Float16>(v);
    }
    lds_barrier();

    const int d0 = warp * 32;
    f16x8_v q_reg[MTILES][2];
#pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
        const int mr = mt * 16 + m_lane;
        q_reg[mt][0] = *reinterpret_cast<const f16x8_v*>(&u.q[mr][d0 + k_half * 8]);
        q_reg[mt][1] = *reinterpret_cast<const f16x8_v*>(&u.q[mr][d0 + 16 + k_half * 8]);
    }
    lds_barrier();

    f32x8_v o_acc[MTILES][2];
#pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
        o_acc[mt][0] = f32x8_v{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        o_acc[mt][1] = f32x8_v{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    const int k_ld_row = tid >> 3, k_ld_col = tid & 7;
    const int j = tid & 15, grp = tid >> 4;
    const int m_loop_end = (M + 7) & ~7;
    const u32x4_v zero4 = u32x4_v{0u, 0u, 0u, 0u};
    const bool linear_kv = (r.window == 0) && (hi_max <= r.cap);
    const bool nt_load = linear_kv && nt_load_cfg;

    const auto load_kv16 = [&](const void* ptr, const uint16_t* sc_ptr, int64_t t0,
                               u32x4_v& out0, u32x4_v& out1, float& out_sc) {
        const int64_t pos_ld = t0 + k_ld_row;
        const bool ok = linear_kv
            ? ((t0 + 15 < hi_max) || (pos_ld < hi_max))
            : (pos_ld >= lo_min && pos_ld < hi_max);
        if (ok) {
            int64_t ce_ld;
            if (linear_kv) {
                ce_ld = pos_ld;
            } else {
                const int64_t t0_cell = (t0 < r.cap) ? t0 : (t0 % r.cap);
                ce_ld = t0_cell + k_ld_row;
                if (ce_ld >= r.cap) {
                    ce_ld -= r.cap;
                    if (ce_ld >= r.cap) ce_ld %= r.cap;
                }
            }
            const int64_t row_ld = ce_ld * n_kv + kvh;
            if constexpr (FP8_KV) {
                const auto* p = gqa_as_gptr(reinterpret_cast<const u32x4_v*>(
                    static_cast<const uint8_t*>(ptr) + row_ld * kHD + k_ld_col * 16));
                out0 = nt_load ? gqa_load_u32x4<true>(p) : gqa_load_u32x4<false>(p);
                out1 = zero4;
                if (k_ld_col == 0) {
                    const int64_t sc_idx = (int64_t) kvh * r.cap + ce_ld;
                    out_sc = __half2float(__ushort_as_half(*gqa_as_gptr(sc_ptr + sc_idx)));
                } else {
                    out_sc = 0.0f;
                }
            } else {
                const auto* p = gqa_as_gptr(reinterpret_cast<const u32x4_v*>(
                    static_cast<const __half*>(ptr) + row_ld * kHD + k_ld_col * 8));
                out0 = nt_load ? gqa_load_u32x4<true>(p) : gqa_load_u32x4<false>(p);
                out1 = nt_load ? gqa_load_u32x4<true>(p + 8) : gqa_load_u32x4<false>(p + 8);
                out_sc = 0.0f;
            }
        } else {
            out0 = zero4;
            out1 = zero4;
            out_sc = 0.0f;
        }
        if constexpr (FP8_KV) {
            out_sc = __shfl(out_sc, lane & 24);
        }
    };

    int ch = (int) blockIdx.x, sb = 0;
    const auto advance_t0 = [&](int64_t& t0_out) -> bool {
        while (ch < n_chunks) {
            const int64_t c0 = (int64_t) (r_base + ch) * CHUNK;
            if (c0 >= hi_max) return false;
            const int64_t t0 = c0 + sb * 16;
            if (sb == 0) {
                sb = 1;
            } else {
                sb = 0;
                ch += gx;
            }
            if (t0 < hi_max && t0 + 16 > lo_min) {
                t0_out = t0;
                return true;
            }
        }
        return false;
    };

    int64_t t0_cur = 0;
    bool has_cur = advance_t0(t0_cur);
    u32x4_v rk0 = zero4, rk1 = zero4;
    float rk_sc = 0.0f;
    if (has_cur) load_kv16(kc, ksc, t0_cur, rk0, rk1, rk_sc);

    while (has_cur) {
        if constexpr (FP8_KV) {
            gqa_unpack_fp8_16_to_lds<false>(rk0, 1.0f, k_ld_row, k_ld_col, s_k);
            if (k_ld_col == 0) s_ks[k_ld_row] = rk_sc;
        } else {
            *reinterpret_cast<u32x4_v*>(&s_k[k_ld_row][k_ld_col * 8]) = rk0;
            *reinterpret_cast<u32x4_v*>(&s_k[k_ld_row][(k_ld_col + 8) * 8]) = rk1;
        }
        u32x4_v rv0, rv1;
        float rv_sc = 0.0f;
        load_kv16(vc, vsc, t0_cur, rv0, rv1, rv_sc);
        if constexpr (FP8_KV) {
            if (k_ld_col == 0) s_vs[k_ld_row] = rv_sc;
        }
        lds_barrier();

        const f16x8_v kb0 = *reinterpret_cast<const f16x8_v*>(&s_k[m_lane][d0 + k_half * 8]);
        const f16x8_v kb1 = *reinterpret_cast<const f16x8_v*>(&s_k[m_lane][d0 + 16 + k_half * 8]);
#pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            f32x8_v c = f32x8_v{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[mt][0], kb0, c);
            c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[mt][1], kb1, c);
#pragma unroll
            for (int i = 0; i < 8; ++i) u.qkt[warp][mt * 16 + k_half * 8 + i][m_lane] = c[i];
            if constexpr (MTILES > 1) {
                if (mt + 1 < MTILES) __builtin_amdgcn_sched_barrier(0);
            }
        }
        lds_barrier();

        const bool all_in_range = (t0_cur >= lo_max) && (t0_cur + 15 < hi_min);
        for (int m_base = 0; m_base < m_loop_end; m_base += 8) {
            const int m = m_base + grp;
            float sc = -INFINITY;
            if (m < M) {
                const int64_t pos = t0_cur + j;
                if (all_in_range || (pos >= rlo[m] && pos < rhi[m])) {
                    sc = u.qkt[0][m][j] + u.qkt[1][m][j] + u.qkt[2][m][j] + u.qkt[3][m][j];
                    if constexpr (FP8_KV) sc *= s_ks[j];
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
            const float corr = fast_exp2f_hip(m_old - mn);
            const float wp = (sc == -INFINITY) ? 0.0f : fast_exp2f_hip(sc - mn);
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
            s_p[m][j] = static_cast<_Float16>(FP8_KV ? (wp * s_vs[j]) : wp);
            if (j == 0) {
                s_corr[m] = corr;
                s_m[m] = mn;
                s_l[m] = fmaf(s_l[m], corr, ls);
            }
        }

        if constexpr (FP8_KV) {
            gqa_unpack_fp8_16_to_lds<false>(rv0, 1.0f, k_ld_row, k_ld_col, s_v);
        } else {
            *reinterpret_cast<u32x4_v*>(&s_v[k_ld_row][k_ld_col * 8]) = rv0;
            *reinterpret_cast<u32x4_v*>(&s_v[k_ld_row][(k_ld_col + 8) * 8]) = rv1;
        }
        lds_barrier();

        int64_t t0_next = 0;
        const bool has_next = advance_t0(t0_next);
        if (has_next) load_kv16(kc, ksc, t0_next, rk0, rk1, rk_sc);
        __builtin_amdgcn_sched_barrier(0);

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int d_col = d0 + nt * 16 + m_lane;
            f16x8_v vb;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) vb[kk] = s_v[k_half * 8 + kk][d_col];
#pragma unroll
            for (int mt = 0; mt < MTILES; ++mt) {
                const f16x8_v pa = *reinterpret_cast<const f16x8_v*>(&s_p[mt * 16 + m_lane][k_half * 8]);
#pragma unroll
                for (int i = 0; i < 8; ++i) o_acc[mt][nt][i] *= s_corr[mt * 16 + k_half * 8 + i];
                o_acc[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pa, vb, o_acc[mt][nt]);
            }
        }

        t0_cur = t0_next;
        has_cur = has_next;
    }

    // Fast single-split path: write normalized output directly without scratch or decode_merge_kernel.
    if (gx == 1 && (out_all || out_bf16_all)) {
        if (tid < M) s_l[tid] = 1.0f / s_l[tid];
        lds_barrier();
#pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = mt * 16 + k_half * 8 + i;
                if (m >= M) continue;
                const float inv_l = s_l[m];
                const int row = m / G;
                const int h = kvh * G + (m % G);
                const int64_t base_i = ((int64_t) row * n_head + h) * kHD;
                const float v0 = o_acc[mt][0][i] * inv_l;
                const float v1 = o_acc[mt][1][i] * inv_l;
                if (out_all) {
                    *gqa_as_gptr(out_all + base_i + d0 + m_lane) = v0;
                    *gqa_as_gptr(out_all + base_i + d0 + 16 + m_lane) = v1;
                }
                if (out_bf16_all) {
                    *gqa_as_gptr(out_bf16_all + base_i + d0 + m_lane) = __bfloat16_as_ushort(__float2bfloat16_rn(v0));
                    *gqa_as_gptr(out_bf16_all + base_i + d0 + 16 + m_lane) = __bfloat16_as_ushort(__float2bfloat16_rn(v1));
                }
            }
        }
        return;
    }

#pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = mt * 16 + k_half * 8 + i;
            if (m >= M) continue;
            float* out = part + (((int64_t) (m / G) * n_head + (int64_t) kvh * G + m % G) * gx + (int64_t) blockIdx.x) * (kHD + 2);
            *gqa_as_gptr(out + 2 + d0 + m_lane) = o_acc[mt][0][i];
            *gqa_as_gptr(out + 2 + d0 + 16 + m_lane) = o_acc[mt][1][i];
            if (warp == 0 && m_lane == 0) {
                *gqa_as_gptr(out + 0) = s_m[m];
                *gqa_as_gptr(out + 1) = s_l[m];
            }
        }
    }
}

template <int MTILES, bool FP8_KV = false>
__global__ void __launch_bounds__(128) decode_wmma_fast_hd128_hip_kernel(
    const float* q_all, int n_head, int n_kv, const FastDec1 seg, int n_chunks, float scale, float* part_all,
    float* out_all, uint16_t* out_bf16_all = nullptr) {
    decode_wmma_fast_hd128_body<MTILES, FP8_KV>(q_all, n_head, n_kv, seg.kc, seg.vc, seg.ks, seg.vs, seg.r, seg.T,
                                                seg.nt_load, n_chunks, scale, part_all, out_all, out_bf16_all);
}

template <int MTILES, bool FP8_KV = false>
__global__ void __launch_bounds__(128) decode_wmma_fast_hd128_segs_hip_kernel(
    const float* q_all, int n_head, int n_kv, const DecSegs segs, bool nt_load_cfg, int n_chunks, float scale,
    float* part_all, float* out_all, uint16_t* out_bf16_all = nullptr) {
    const int k = (int) blockIdx.z;
    const int row0 = segs.row0[k];
    const int T = segs.row0[k + 1] - row0;
    const int gx = (int) gridDim.x;
    decode_wmma_fast_hd128_body<MTILES, FP8_KV>(
        q_all + (int64_t) row0 * n_head * 128, n_head, n_kv, segs.kc[k], segs.vc[k], segs.ks[k], segs.vs[k],
        segs.r[k], T, nt_load_cfg, n_chunks, scale, part_all + (int64_t) row0 * n_head * gx * (128 + 2),
        out_all ? out_all + (int64_t) row0 * n_head * 128 : nullptr,
        out_bf16_all ? out_bf16_all + (int64_t) row0 * n_head * 128 : nullptr);
}
#endif

// segs.n and segs.row0 set: the blocks' tiles from the rows, then both kernels over every segment.  At head width 128 a
// block takes two tiles of a segment (K and V staged once for 32 rows) when its split holds at least 4 chunks: below
// that the second tile's latency costs more than the reads it saves.  At 256 one tile (the static shared-memory budget).
// `wide` (a drafter's call, whose rows need not match a lone segment's bits): many segments fill the card by themselves,
// so a split then takes four chunks at least and a block both tiles of a segment's rows, reading their keys once.
template <int HD>
void launch_segs(const float* q, int n_head, int n_kv, DecSegs& segs, float* scratch, int n_chunks, float* out, cudaStream_t s,
                 const float* gate_q = nullptr, uint16_t* gated16 = nullptr, bool wide = false,
                 int splits_override = 0, int32_t* tickets = nullptr, uint16_t* out_bf16 = nullptr) {
    (void) tickets;
    const float scale = 1.4426950408889634f / sqrtf((float) HD);
    const bool many = wide && segs.n >= kManySegs;
    const int max_gx = decode_splits(many ? std::max(1, n_chunks / 4) : n_chunks);
    const int gx = splits_override > 0 ? std::min(max_gx, splits_override) : max_gx;
#if defined(__HIP_PLATFORM_AMD__)
    if constexpr (HD == 128) {
        if (segs.n == 1 && !gated16) {
            const int m = (segs.row0[1] - segs.row0[0]) * (n_head / n_kv);
            if (!segs.q8[0].k && !segs.far_kv[0].k && !segs.far_kv[0].q8.k && m > 0 && m <= 32) {
                FastDec1 seg1;
                seg1.kc = segs.kc[0];
                seg1.vc = segs.vc[0];
                seg1.ks = segs.ks[0];
                seg1.vs = segs.vs[0];
                seg1.r = segs.r[0];
                seg1.T = segs.row0[1] - segs.row0[0];
                seg1.nt_load = gqa_nt_load_enabled();
                const dim3 grid_f((unsigned) gx, (unsigned) n_kv, 1u);
                const bool direct_out = (gx == 1);
                const bool fp8_sc = (seg1.ks != nullptr && seg1.vs != nullptr);
                if (fp8_sc) {
                    if (m <= 16)
                        launch_pdl(decode_wmma_fast_hd128_hip_kernel<1, true>, grid_f, dim3(128), 0, s, q, n_head, n_kv, seg1,
                                   n_chunks, scale, scratch, direct_out ? out : nullptr, direct_out ? out_bf16 : nullptr);
                    else
                        launch_pdl(decode_wmma_fast_hd128_hip_kernel<2, true>, grid_f, dim3(128), 0, s, q, n_head, n_kv, seg1,
                                   n_chunks, scale, scratch, direct_out ? out : nullptr, direct_out ? out_bf16 : nullptr);
                } else {
                    if (m <= 16)
                        launch_pdl(decode_wmma_fast_hd128_hip_kernel<1, false>, grid_f, dim3(128), 0, s, q, n_head, n_kv, seg1,
                                   n_chunks, scale, scratch, direct_out ? out : nullptr, direct_out ? out_bf16 : nullptr);
                    else
                        launch_pdl(decode_wmma_fast_hd128_hip_kernel<2, false>, grid_f, dim3(128), 0, s, q, n_head, n_kv, seg1,
                                   n_chunks, scale, scratch, direct_out ? out : nullptr, direct_out ? out_bf16 : nullptr);
                }
                check("gqa decode attention");
                if (!direct_out) {
                    launch_pdl(decode_merge_single_kernel<HD>, dim3((unsigned) n_head, (unsigned) seg1.T), dim3(HD), 0,
                               s, (const float*) scratch, n_head, gx, out, gate_q, gated16, seg1.r, out_bf16);
                    check("gqa decode attention/merge");
                }
                return;
            }
        }
        if (segs.n > 1 && !gated16) {
            bool all_fast = true, same_fp8 = true, fp8_sc = false;
            int max_m = 0;
            for (int k = 0; k < segs.n; ++k) {
                const int mk = (segs.row0[k + 1] - segs.row0[k]) * (n_head / n_kv);
                const bool fp8_k = (segs.ks[k] != nullptr && segs.vs[k] != nullptr);
                if (k == 0) fp8_sc = fp8_k;
                else if (fp8_k != fp8_sc) same_fp8 = false;
                if (segs.q8[k].k || segs.far_kv[k].k || segs.far_kv[k].q8.k || mk <= 0 || mk > 32) {
                    all_fast = false;
                    break;
                }
                max_m = std::max(max_m, mk);
            }
            if (all_fast && same_fp8) {
                const bool nt_load = gqa_nt_load_enabled();
                const dim3 grid_f((unsigned) gx, (unsigned) n_kv, (unsigned) segs.n);
                const bool direct_out = (gx == 1);
                if (fp8_sc) {
                    if (max_m <= 16)
                        launch_pdl(decode_wmma_fast_hd128_segs_hip_kernel<1, true>, grid_f, dim3(128), 0, s, q, n_head,
                                   n_kv, segs, nt_load, n_chunks, scale, scratch, direct_out ? out : nullptr,
                                   direct_out ? out_bf16 : nullptr);
                    else
                        launch_pdl(decode_wmma_fast_hd128_segs_hip_kernel<2, true>, grid_f, dim3(128), 0, s, q, n_head,
                                   n_kv, segs, nt_load, n_chunks, scale, scratch, direct_out ? out : nullptr,
                                   direct_out ? out_bf16 : nullptr);
                } else {
                    if (max_m <= 16)
                        launch_pdl(decode_wmma_fast_hd128_segs_hip_kernel<1, false>, grid_f, dim3(128), 0, s, q, n_head,
                                   n_kv, segs, nt_load, n_chunks, scale, scratch, direct_out ? out : nullptr,
                                   direct_out ? out_bf16 : nullptr);
                    else
                        launch_pdl(decode_wmma_fast_hd128_segs_hip_kernel<2, false>, grid_f, dim3(128), 0, s, q, n_head,
                                   n_kv, segs, nt_load, n_chunks, scale, scratch, direct_out ? out : nullptr,
                                   direct_out ? out_bf16 : nullptr);
                }
                check("gqa decode attention");
                if (!direct_out) {
                    MergeSegs mseg;
                    mseg.n = segs.n;
                    for (int k = 0; k <= segs.n; ++k) mseg.row0[k] = segs.row0[k];
                    for (int k = 0; k < segs.n; ++k) mseg.r[k] = segs.r[k];
                    launch_pdl(decode_merge_kernel<HD>, dim3((unsigned) n_head, (unsigned) segs.row0[segs.n]), dim3(HD),
                               0, s, (const float*) scratch, n_head, gx, out, gate_q, gated16, mseg, out_bf16);
                    check("gqa decode attention/merge");
                }
                return;
            }
        }
    }
#endif
    int tiles_max = 0;
    for (int k = 0; k < segs.n; ++k)
        tiles_max = std::max(tiles_max, ((segs.row0[k + 1] - segs.row0[k]) * (n_head / n_kv) + 15) / 16);
    const int ntl = HD == 128 && tiles_max > 1 && (many || n_chunks >= 4 * gx) ? 2 : 1;
    for (int k = 0; k < segs.n; ++k) {
        const int tiles = ((segs.row0[k + 1] - segs.row0[k]) * (n_head / n_kv) + 15) / 16;
        segs.tile0[k + 1] = segs.tile0[k] + (tiles + ntl - 1) / ntl;
    }
    const dim3 grid((unsigned) gx, (unsigned) n_kv, (unsigned) segs.tile0[segs.n]);
    const auto run = [&](auto kernel) {
        launch_pdl(kernel, grid, dim3(128), 0, s, q, n_head, n_kv, segs, n_chunks, scale, scratch);
    };
    const bool i8 = segs.q8[0].k != nullptr, f4 = i8 && segs.q8[0].fp4;
    const bool fp8_sc = segs.ks[0] != nullptr && segs.vs[0] != nullptr;
    if constexpr (HD == 128) {
        if (ntl == 2) {
            if (fp8_sc) run(decode_mma_kernel<HD, false, false, 2, true>);
            else if (f4) run(decode_mma_kernel<HD, true, true, 2>);
            else if (i8) run(decode_mma_kernel<HD, true, false, 2>);
            else run(decode_mma_kernel<HD, false, false, 2>);
        }
    }
    if (ntl == 1) {
        if (fp8_sc) run(decode_mma_kernel<HD, false, false, 1, true>);
        else if (f4) run(decode_mma_kernel<HD, true, true, 1>);
        else if (i8) run(decode_mma_kernel<HD, true, false, 1>);
        else run(decode_mma_kernel<HD, false, false, 1>);
    }
    check("gqa decode attention");
    if (segs.n == 1) {
        launch_pdl(decode_merge_single_kernel<HD>, dim3((unsigned) n_head, (unsigned) segs.row0[1]), dim3(HD), 0, s,
                   (const float*) scratch, n_head, gx, out, gate_q, gated16, segs.r[0], out_bf16);
    } else {
        MergeSegs mseg;
        mseg.n = segs.n;
        for (int k = 0; k <= segs.n; ++k) mseg.row0[k] = segs.row0[k];
        for (int k = 0; k < segs.n; ++k) mseg.r[k] = segs.r[k];
        launch_pdl(decode_merge_kernel<HD>, dim3((unsigned) n_head, (unsigned) segs.row0[segs.n]), dim3(HD), 0, s,
                   (const float*) scratch, n_head, gx, out, gate_q, gated16, mseg, out_bf16);
    }
    check("gqa decode attention/merge");
}

template <int HD>
void launch_window(const float* q, const uint16_t* kc, const uint16_t* vc, int n_head, int n_kv, const Range& r, int T,
                   float* scratch, int n_chunks, float* out, cudaStream_t s, KvInt8 q8 = {}, const float* gate_q = nullptr,
                   uint16_t* gated16 = nullptr, KvFar far_kv = {}, int splits_override = 0, int32_t* tickets = nullptr,
                   const uint16_t* ks = nullptr, const uint16_t* vs = nullptr, uint16_t* out_bf16 = nullptr) {
    DecSegs segs;
    segs.row0[1] = T;
    segs.kc[0] = (const __half*) kc;
    segs.vc[0] = (const __half*) vc;
    segs.ks[0] = ks;
    segs.vs[0] = vs;
    segs.q8[0] = q8;
    segs.far_kv[0] = far_kv;
    segs.r[0] = r;
    launch_segs<HD>(q, n_head, n_kv, segs, scratch, n_chunks, out, s, gate_q, gated16, false,
                    splits_override, tickets, out_bf16);
}

#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ void mma16832_u8s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                              unsigned b1) {
    basalt::kernels::hip_wmma::mma_m16n8k32_u8s8(c, a0, a1, a2, a3, b0, b1);
}
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    *reinterpret_cast<uint4*>(dst) = ok ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
}
__device__ __forceinline__ void cp8(void* dst, const void* src, bool ok) {
    *reinterpret_cast<uint2*>(dst) = ok ? *reinterpret_cast<const uint2*>(src) : make_uint2(0u, 0u);
}
__device__ __forceinline__ float h2f(uint16_t u) { return __half2float(__ushort_as_half(u)); }
__device__ __forceinline__ float ex2(float x) { return exp2f(x); }
#else
__device__ __forceinline__ void mma16832_u8s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                              unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp8(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 8 : 0));
}
__device__ __forceinline__ float h2f(uint16_t u) { return __half2float(__ushort_as_half(u)); }
__device__ __forceinline__ float ex2(float x) {   // 2^x, -inf -> 0
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
#endif
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

// ---------------------------------------------------------------- prompt, fp16 cache
// Block (query tile, KV head): its rows are the tile's positions times the KV group's query heads (head fastest), so
// a K/V tile is read once for every head of the group.  Warp w owns rows 16 w .. 16 w + 15.  Cells stream in tiles of
// 32.  QK^T on fp16 tensor cores with fp32 accumulation; P V on fp16 tensor cores accumulating each 32-cell tile in
// fp16, added to the fp32 output.  Online softmax in fp32.
#if defined(__HIP_PLATFORM_AMD__)
constexpr int PNW = 3, PROWS = 16 * PNW, PBN = 32;  // 59,136 B <= 64 KiB LDS; 48 divisible by G in {1,2,3,4,6,8}
#else
constexpr int PNW = 6, PROWS = 16 * PNW, PBN = 32;
#endif
constexpr int LDH = HD + 8;    // padded fp16 row (halves)

struct PromptSmem16 {
    __half q[PROWS][LDH];
    __half k[PBN][LDH];
    __half v[PBN][LDH];
};

__global__ void __launch_bounds__(PNW * 32) prompt_f16_kernel(const float* __restrict__ q, const __half* __restrict__ kc,
                                                              const __half* __restrict__ vc, int n_head, int n_kv,
                                                              int64_t pos0, int64_t T, float* __restrict__ out, KvFar far_kv) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    PromptSmem16& sm = *reinterpret_cast<PromptSmem16*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int G = n_head / n_kv, PB = PROWS / G;   // query heads per KV head, positions per tile
    const int kvh = blockIdx.y;
    const int64_t q0 = (int64_t) (gridDim.x - 1 - blockIdx.x) * PB;   // the longest tiles first
    const int64_t last_pos = min(T, q0 + PB) - 1;
    const int64_t cells = pos0 + last_pos + 1;
    const int g = lane >> 2, tq = lane & 3;
    const int ra = warp * 16 + g, rb = ra + 8;                         // this thread's two rows
    const int64_t pos_a = q0 + ra / G, pos_b = q0 + rb / G;
    const int head_a = kvh * G + ra % G, head_b = kvh * G + rb % G;

    for (int i = tid; i < PROWS * HD / 4; i += PNW * 32) {
        const int r = i / (HD / 4), c = (i % (HD / 4)) * 4;
        const int64_t pos = q0 + r / G;
        const int head = kvh * G + r % G;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (pos < T) v = *reinterpret_cast<const float4*>(q + (pos * n_head + head) * HD + c);
        *reinterpret_cast<__half2*>(&sm.q[r][c]) = __floats2half2_rn(v.x, v.y);
        *reinterpret_cast<__half2*>(&sm.q[r][c + 2]) = __floats2half2_rn(v.z, v.w);
    }

    float o[HD / 8][4];
#pragma unroll
    for (int n = 0; n < HD / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float m_a = kNeg, m_b = kNeg, l_a = 0.0f, l_b = 0.0f;
    const int n_tiles = (int) ((cells + PBN - 1) / PBN);

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int64_t c0 = (int64_t) ti * PBN;
        __syncthreads();   // the previous tile is consumed (and the query tile is written)
        for (int i = tid; i < PBN * HD / 8; i += PNW * 32) {
            const int r = i / (HD / 8), c = (i % (HD / 8)) * 8;
            const bool ok = c0 + r < cells;
            int64_t cell = ok ? c0 + r : 0;
            const bool fa = kv_far(far_kv, cell);
            const int64_t row = cell * n_kv + kvh;
            cp16(&sm.k[r][c], (fa ? (const __half*) far_kv.k : kc) + row * HD + c, ok);
            cp16(&sm.v[r][c], (fa ? (const __half*) far_kv.v : vc) + row * HD + c, ok);
        }
#if !defined(__HIP_PLATFORM_AMD__)
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
#endif
        __syncthreads();

        // S = Q K^T for the warp's 16 rows and the tile's 32 cells (four 8-cell tiles)
        float s[PBN / 8][4];
#pragma unroll
        for (int n = 0; n < PBN / 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
        for (int k = 0; k < HD; k += 16) {
            unsigned a0, a1, a2, a3;
            ldsm_x4(a0, a1, a2, a3, &sm.q[warp * 16 + (lane & 15)][k + (lane >> 4) * 8]);
#pragma unroll
            for (int n = 0; n < PBN / 8; n += 2) {
                unsigned b0, b1, b2, b3;
                ldsm_x4(b0, b1, b2, b3, &sm.k[n * 8 + (lane & 7) + ((lane >> 4) << 3)][k + ((lane >> 3) & 1) * 8]);
                mma16816(s[n], a0, a1, a2, a3, b0, b1);
                mma16816(s[n + 1], a0, a1, a2, a3, b2, b3);
            }
        }
        // mask and online softmax: thread holds rows ra (s[n][0..1]) and rb (s[n][2..3])
        float mx_a = m_a, mx_b = m_b;
#pragma unroll
        for (int n = 0; n < PBN / 8; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int64_t cell = c0 + n * 8 + tq * 2 + (i & 1);
                const int64_t pos = i < 2 ? pos_a : pos_b;
                const bool vis = cell <= pos0 + pos && cell < cells;
                s[n][i] = vis ? s[n][i] * kScaleLog2 : kNeg;
                if (i < 2) mx_a = fmaxf(mx_a, s[n][i]);
                else mx_b = fmaxf(mx_b, s[n][i]);
            }
        mx_a = quad_max(mx_a);
        mx_b = quad_max(mx_b);
        const float sc_a = exp2f(m_a - mx_a), sc_b = exp2f(m_b - mx_b);
        m_a = mx_a;
        m_b = mx_b;
        float ps_a = 0.0f, ps_b = 0.0f;
#pragma unroll
        for (int n = 0; n < PBN / 8; ++n) {
            s[n][0] = s[n][0] <= kNeg ? 0.0f : exp2f(s[n][0] - m_a);
            s[n][1] = s[n][1] <= kNeg ? 0.0f : exp2f(s[n][1] - m_a);
            s[n][2] = s[n][2] <= kNeg ? 0.0f : exp2f(s[n][2] - m_b);
            s[n][3] = s[n][3] <= kNeg ? 0.0f : exp2f(s[n][3] - m_b);
            ps_a += s[n][0] + s[n][1];
            ps_b += s[n][2] + s[n][3];
        }
        l_a = l_a * sc_a + ps_a;
        l_b = l_b * sc_b + ps_b;
        // O = O * scale + P V, the tile's P V summed in fp16 on the tensor cores
        unsigned pa[PBN / 16][4];
#pragma unroll
        for (int j = 0; j < PBN / 16; ++j) {
            pa[j][0] = pack_h2(s[2 * j][0], s[2 * j][1]);
            pa[j][1] = pack_h2(s[2 * j][2], s[2 * j][3]);
            pa[j][2] = pack_h2(s[2 * j + 1][0], s[2 * j + 1][1]);
            pa[j][3] = pack_h2(s[2 * j + 1][2], s[2 * j + 1][3]);
        }
#pragma unroll
        for (int n = 0; n < HD / 8; n += 2) {
            unsigned d0[2] = {0u, 0u}, d1[2] = {0u, 0u};
#pragma unroll
            for (int j = 0; j < PBN / 16; ++j) {
                unsigned b0, b1, b2, b3;
                // V rows are cells (k), columns dims (n): transposed loads give the col-major B of dims n*8.., n*8+8..
                ldsm_x4_t(b0, b1, b2, b3, &sm.v[j * 16 + (lane & 15)][n * 8 + (lane >> 4) * 8]);
                mma16816_h(d0, pa[j][0], pa[j][1], pa[j][2], pa[j][3], b0, b1);
                mma16816_h(d1, pa[j][0], pa[j][1], pa[j][2], pa[j][3], b2, b3);
            }
            const float2 e0 = __half22float2(*reinterpret_cast<const __half2*>(&d0[0]));
            const float2 e1 = __half22float2(*reinterpret_cast<const __half2*>(&d0[1]));
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d1[0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d1[1]));
            o[n][0] = fmaf(o[n][0], sc_a, e0.x); o[n][1] = fmaf(o[n][1], sc_a, e0.y);
            o[n][2] = fmaf(o[n][2], sc_b, e1.x); o[n][3] = fmaf(o[n][3], sc_b, e1.y);
            o[n + 1][0] = fmaf(o[n + 1][0], sc_a, f0.x); o[n + 1][1] = fmaf(o[n + 1][1], sc_a, f0.y);
            o[n + 1][2] = fmaf(o[n + 1][2], sc_b, f1.x); o[n + 1][3] = fmaf(o[n + 1][3], sc_b, f1.y);
        }
    }
    l_a = quad_sum(l_a);
    l_b = quad_sum(l_b);
    const float ia = l_a > 0.0f ? 1.0f / l_a : 0.0f, ib = l_b > 0.0f ? 1.0f / l_b : 0.0f;
#pragma unroll
    for (int n = 0; n < HD / 8; ++n) {
        const int col = n * 8 + tq * 2;
        if (pos_a < T) *reinterpret_cast<float2*>(out + (pos_a * n_head + head_a) * HD + col) = make_float2(o[n][0] * ia, o[n][1] * ia);
        if (pos_b < T) *reinterpret_cast<float2*>(out + (pos_b * n_head + head_b) * HD + col) = make_float2(o[n][2] * ib, o[n][3] * ib);
    }
}

// ---------------------------------------------------------------- prompt, int8 cache
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.  The structure follows
// Infernix's fast int8 prompt kernel (src/ops/softmax_attention/dense/causal_cache/int8/fast_tiled_mma.cuh); Basalt's
// cache is unrotated and unpaged, so the queries are rounded to int8 per 64 dims directly and a key tile is gathered
// cell by cell.
//
// Block (query tile, query head), longest tiles first: warp w owns the tile's positions 16 w .. 16 w + 15 of one head
// for the whole sweep, so scores, probabilities and the 256-wide output stay in registers and the only block barrier
// publishes a key tile.  Keys stream in tiles of 64 cells, K and V double-buffered as raw int8 codes with their scales
// (16-byte pieces XOR-swizzled by the row).  QK^T: int8 tensor cores, each 64-dim group's integer sum times the query's
// and the cell's scales in fp32.  P V in 8 bits (Infernix's prompt-pv8): per 64-dim V group, each probability times
// its cell's group scale, rounded to u8 against its row's largest product over the tile (255 = that maximum); u8 x s8
// tensor cores sum the stored V codes exactly in int32, and the partial times the row's step joins the fp32 output.
// Online softmax in fp32.
//
// A split launch (gridDim.z > 1) gives each block a contiguous run of its key tiles; the block writes its rows
// normalized by its own sum with their (max, sum) and prompt_i8_merge_kernel combines the splits.
constexpr int I8BC = 64;                                   // cells per key tile
constexpr int I8_TILE = I8BC * HD;                         // bytes of one tile's K (or V) codes
constexpr int I8_STAGE = 2 * I8_TILE + 2 * I8BC * 4 * 2;   // K, V codes and their fp16 scales

#if defined(__HIP_PLATFORM_AMD__)
template <int W> constexpr int i8_smem() { return W * 16 * HD + I8_STAGE; }   // W=4 -> 50,176 B <= 64 KiB LDS
#else
template <int W> constexpr int i8_smem() { return W * 16 * HD + 2 * I8_STAGE; }
#endif

// IO: the queries and the output rows in FP32 or BF16 (the prompt chunk's)
__device__ __forceinline__ float io_ld(const float* p) { return *p; }
__device__ __forceinline__ float io_ld(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ void io_st4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }
__device__ __forceinline__ void io_st4(__nv_bfloat16* p, float4 v) {
    const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
    *reinterpret_cast<uint2*>(p) = make_uint2(*reinterpret_cast<const unsigned*>(&a), *reinterpret_cast<const unsigned*>(&b));
}
__device__ __forceinline__ void io_st1(float* p, float v) { *p = v; }
__device__ __forceinline__ void io_st1(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }

template <int W, bool Split, class IO = float>
__global__ void __launch_bounds__(W * 32, 1) prompt_i8_kernel(const IO* __restrict__ q, int n_head, int n_kv, int pos0,
                                                              int T, IO* __restrict__ out, KvInt8 q8,
                                                              float* __restrict__ part_rows, float2* __restrict__ part_stats,
                                                              KvFar far_kv) {
    constexpr int Threads = W * 32, Br = W * 16;
    constexpr int G4 = HD / 64;           // scale groups per row
    constexpr int NT = I8BC / 8;          // score n8 tiles per key tile
    constexpr int KS = I8BC / 16;         // P V k-steps per key tile
    constexpr int DB = HD / 16;           // 16-dim output blocks
    static_assert(I8_TILE / 16 % Threads == 0 && 2 * I8BC <= Threads, "int8 prompt attention: tile copy split");
    extern __shared__ __align__(16) unsigned char smem_raw[];
    int8_t* q_s = reinterpret_cast<int8_t*>(smem_raw);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int linear = blockIdx.x + blockIdx.y * gridDim.x;   // the first n_head blocks take every head's last tile
    const int head = linear % n_head;
    const int q0 = ((int) gridDim.x - 1 - linear / n_head) * Br;
    const int kvh = head / (n_head / n_kv);
    const int rows = min(Br, T - q0);
    const int max_qabs = pos0 + q0 + rows - 1;
    const int key_tiles = max_qabs / I8BC + 1;
    const int split = Split ? (int) blockIdx.z : 0;
    const int per_split = Split ? (key_tiles + (int) gridDim.z - 1) / (int) gridDim.z : 0;
    const int kb_begin = Split ? min(key_tiles, split * per_split) : 0;
    const int kb_end = Split ? min(key_tiles, kb_begin + per_split) : key_tiles;

    // each warp rounds its own 16 rows to int8 per 64 dims (amax / 127); a thread keeps the scales of its two C rows
    float qsr[2][G4];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int row = warp * 16 + r;
        const bool valid = row < rows;
        const IO* src = q + ((int64_t) (q0 + row) * n_head + head) * HD;
        float x[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] = valid ? io_ld(src + lane + 32 * k) : 0.0f;
#pragma unroll
        for (int grp = 0; grp < G4; ++grp) {
            const float amax = warp_max(fmaxf(fabsf(x[2 * grp]), fabsf(x[2 * grp + 1])));
            const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int d = grp * 64 + h * 32 + lane;
                const int c = max(-127, min(127, __float2int_rn(x[2 * grp + h] * inv)));
                q_s[row * HD + (((d >> 4) ^ (row & 7)) << 4) + (d & 15)] = (int8_t) c;
            }
            if (g == (r & 7)) qsr[r >> 3][grp] = amax / 127.0f;
        }
    }

    // a key tile: 256-byte K and V rows per cell (the cache interleaves the KV heads), cells past the block's last
    // visible one zero-filled so masked columns stay finite
    const auto issue_tile = [&](int kb) {
#if defined(__HIP_PLATFORM_AMD__)
        unsigned char* base = smem_raw + Br * HD;
#else
        unsigned char* base = smem_raw + Br * HD + (kb & 1) * I8_STAGE;
#endif
        int8_t* k_s = reinterpret_cast<int8_t*>(base);
        int8_t* v_s = k_s + I8_TILE;
        uint16_t* ks_s = reinterpret_cast<uint16_t*>(v_s + I8_TILE);
        uint16_t* vs_s = ks_s + I8BC * G4;
        const int valid = min(I8BC, max_qabs + 1 - kb * I8BC);
#pragma unroll
        for (int i = 0; i < I8_TILE / 16 / Threads; ++i) {
            const int chunk = tid + i * Threads;
            const int key = chunk >> 4, c = chunk & 15;
            const bool ok = key < valid;
            int64_t cell = (int64_t) kb * I8BC + (ok ? key : 0);
            const KvInt8& c8 = kv_far(far_kv, cell) ? far_kv.q8 : q8;
            const int64_t src = (cell * n_kv + kvh) * HD + c * 16;
            const int dst = key * HD + ((c ^ (key & 7)) << 4);
            cp16(k_s + dst, c8.k + src, ok);
            cp16(v_s + dst, c8.v + src, ok);
        }
        if (tid < 2 * I8BC) {
            const int key = tid & (I8BC - 1);
            const bool ok = key < valid;
            int64_t cell = (int64_t) kb * I8BC + (ok ? key : 0);
            const KvInt8& c8 = kv_far(far_kv, cell) ? far_kv.q8 : q8;
            const int64_t src = (cell * n_kv + kvh) * G4;
            if (tid < I8BC) cp8(ks_s + key * G4, c8.ks + src, ok);
            else cp8(vs_s + key * G4, c8.vs + src, ok);
        }
#if !defined(__HIP_PLATFORM_AMD__)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    const int a_mat = lane >> 3, a_rin = lane & 7;
    const int a_row = warp * 16 + a_rin + ((a_mat & 1) << 3);
    const int a_chunk = a_mat >> 1;        // 16-byte piece within a 32-byte k step
    const int b_chunk = (lane >> 3) & 1;
    const int row0 = warp * 16 + g, row1 = row0 + 8;
    const bool warp_active = warp * 16 < rows;
    const int warp_min_qabs = pos0 + q0 + warp * 16;
    const int warp_max_qabs = pos0 + q0 + min(warp * 16 + 15, rows - 1);
    const int qabs0 = row0 < rows ? pos0 + q0 + row0 : -1;
    const int qabs1 = row1 < rows ? pos0 + q0 + row1 : -1;

    float acc[DB][2][4];
#pragma unroll
    for (int b = 0; b < DB; ++b)
#pragma unroll
        for (int p = 0; p < 2; ++p) acc[b][p][0] = acc[b][p][1] = acc[b][p][2] = acc[b][p][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

#if defined(__HIP_PLATFORM_AMD__)
#pragma unroll 1
    for (int kb = kb_begin; kb < kb_end; ++kb) {
        __syncthreads();
        issue_tile(kb);
        __syncthreads();
        const int k0 = kb * I8BC;
        if (!warp_active || k0 > warp_max_qabs) continue;
        const unsigned char* base = smem_raw + Br * HD;
#else
    if (kb_begin < kb_end) issue_tile(kb_begin);
#pragma unroll 1
    for (int kb = kb_begin; kb < kb_end; ++kb) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();   // tile kb is in, and every warp is done with the other stage
        if (kb + 1 < kb_end) issue_tile(kb + 1);
        const int k0 = kb * I8BC;
        if (!warp_active || k0 > warp_max_qabs) continue;
        const unsigned char* base = smem_raw + Br * HD + (kb & 1) * I8_STAGE;
#endif
        const int8_t* k_s = reinterpret_cast<const int8_t*>(base);
        const int8_t* v_s = k_s + I8_TILE;
        const uint16_t* ks_s = reinterpret_cast<const uint16_t*>(v_s + I8_TILE);
        const uint16_t* vs_s = ks_s + I8BC * G4;

        // S = Q K^T: 16 rows x 64 cells
        float s[NT][4];
#pragma unroll
        for (int n = 0; n < NT; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
        for (int grp = 0; grp < G4; ++grp) {
            unsigned af[2][4];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int ch = (grp * 2 + kk) * 2 + a_chunk;
                ldsm_x4(af[kk][0], af[kk][1], af[kk][2], af[kk][3], q_s + a_row * HD + ((ch ^ (a_row & 7)) << 4));
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                int c[4] = {0, 0, 0, 0};
                const int key = n * 8 + a_rin;
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int ch = (grp * 2 + kk) * 2 + b_chunk;
                    unsigned b0, b1;
                    ldsm_x2(b0, b1, k_s + key * HD + ((ch ^ (key & 7)) << 4));
                    mma16832_s8(c, af[kk][0], af[kk][1], af[kk][2], af[kk][3], b0, b1);
                }
                const int ka = n * 8 + 2 * tq;
                const float ks0 = h2f(ks_s[ka * G4 + grp]), ks1 = h2f(ks_s[(ka + 1) * G4 + grp]);
                s[n][0] = fmaf(qsr[0][grp] * ks0, (float) c[0], s[n][0]);
                s[n][1] = fmaf(qsr[0][grp] * ks1, (float) c[1], s[n][1]);
                s[n][2] = fmaf(qsr[1][grp] * ks0, (float) c[2], s[n][2]);
                s[n][3] = fmaf(qsr[1][grp] * ks1, (float) c[3], s[n][3]);
            }
        }

        // mask (only tiles crossing the warp's diagonal) and online softmax, scores kept unscaled
        const bool full = k0 + I8BC - 1 <= warp_min_qabs;
        float bm0 = -INFINITY, bm1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            if (!full) {
                const int c0 = k0 + n * 8 + 2 * tq, c1 = c0 + 1;
                s[n][0] = c0 <= qabs0 ? s[n][0] : -INFINITY;
                s[n][1] = c1 <= qabs0 ? s[n][1] : -INFINITY;
                s[n][2] = c0 <= qabs1 ? s[n][2] : -INFINITY;
                s[n][3] = c1 <= qabs1 ? s[n][3] : -INFINITY;
            }
            bm0 = fmaxf(bm0, fmaxf(s[n][0], s[n][1]));
            bm1 = fmaxf(bm1, fmaxf(s[n][2], s[n][3]));
        }
        const float nm0 = fmaxf(m0, quad_max(bm0)), nm1 = fmaxf(m1, quad_max(bm1));
        const float ns0 = nm0 == -INFINITY ? 0.0f : nm0 * kScaleLog2;
        const float ns1 = nm1 == -INFINITY ? 0.0f : nm1 * kScaleLog2;
        const float al0 = m0 == -INFINITY ? 0.0f : ex2(m0 * kScaleLog2 - ns0);
        const float al1 = m1 == -INFINITY ? 0.0f : ex2(m1 * kScaleLog2 - ns1);
        m0 = nm0;
        m1 = nm1;
        // the probabilities become the P V A fragments: k step j covers cells 16 j .. 16 j + 15 (score tiles 2 j, 2 j + 1)
        unsigned pa[KS][4];
        float bl0 = 0.0f, bl1 = 0.0f;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const float p00 = ex2(fmaf(s[n][0], kScaleLog2, -ns0)), p01 = ex2(fmaf(s[n][1], kScaleLog2, -ns0));
            const float p10 = ex2(fmaf(s[n][2], kScaleLog2, -ns1)), p11 = ex2(fmaf(s[n][3], kScaleLog2, -ns1));
            bl0 += p00 + p01;
            bl1 += p10 + p11;
            pa[n >> 1][(n & 1) * 2] = pack_h2(p00, p01);
            pa[n >> 1][(n & 1) * 2 + 1] = pack_h2(p10, p11);
        }
        l0 = fmaf(l0, al0, bl0);   // lane-partial; the quad is summed after the sweep
        l1 = fmaf(l1, al1, bl1);

        // 8-bit P V (Infernix's prompt-pv8, fast_tiled_mma.cuh): per 64-dim V group, each probability times its
        // cell's group scale, rounded to u8 against its row's largest product over the tile (255 = that maximum);
        // u8 x s8 tensor cores sum the stored V codes exactly in int32, and the partial times the row's step joins the
        // fp32 output.  A k32 step takes the lane's own cells {2t, 2t+1, 8+2t, 9+2t} (+16), as pa holds them.
        const __half2 origin = __float2half2_rn(1024.0f);
#pragma unroll
        for (int grp = 0; grp < G4; ++grp) {
            __half2 prod[KS][4];
            __half2 mx0 = __float2half2_rn(0.0f), mx1 = mx0;
#pragma unroll
            for (int j = 0; j < KS; ++j) {
                const int key = j * 16 + 2 * tq;
                const __half2 lo = __halves2half2(__ushort_as_half(vs_s[key * G4 + grp]), __ushort_as_half(vs_s[(key + 1) * G4 + grp]));
                const __half2 hi = __halves2half2(__ushort_as_half(vs_s[(key + 8) * G4 + grp]),
                                                  __ushort_as_half(vs_s[(key + 9) * G4 + grp]));
                prod[j][0] = __hmul2(*reinterpret_cast<const __half2*>(&pa[j][0]), lo);
                prod[j][1] = __hmul2(*reinterpret_cast<const __half2*>(&pa[j][1]), lo);
                prod[j][2] = __hmul2(*reinterpret_cast<const __half2*>(&pa[j][2]), hi);
                prod[j][3] = __hmul2(*reinterpret_cast<const __half2*>(&pa[j][3]), hi);
                mx0 = __hmax2(mx0, __hmax2(prod[j][0], prod[j][2]));
                mx1 = __hmax2(mx1, __hmax2(prod[j][1], prod[j][3]));
            }
            const float rm0 = quad_max(fmaxf(__low2float(mx0), __high2float(mx0)));
            const float rm1 = quad_max(fmaxf(__low2float(mx1), __high2float(mx1)));
            // codes rint(product * inverse), the fp16 inverse rounded down so none passes 255; the step is its reciprocal
            const __half inv0 = __float2half_rd(rm0 > 0.0f ? 255.0f / rm0 : 0.0f);
            const __half inv1 = __float2half_rd(rm1 > 0.0f ? 255.0f / rm1 : 0.0f);
            const float step0 = __hgt(inv0, __float2half(0.0f)) ? 1.0f / __half2float(inv0) : 0.0f;
            const float step1 = __hgt(inv1, __float2half(0.0f)) ? 1.0f / __half2float(inv1) : 0.0f;
            const __half2 i02 = __half2half2(inv0), i12 = __half2half2(inv1);
            unsigned a8[2][4];   // fp16 1024 + n holds n in its low byte
#pragma unroll
            for (int st = 0; st < 2; ++st) {
                unsigned qv[2][4];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int j = 2 * st + h;
                    const __half2 c0 = __hfma2(prod[j][0], i02, origin), c1 = __hfma2(prod[j][1], i12, origin);
                    const __half2 c2 = __hfma2(prod[j][2], i02, origin), c3 = __hfma2(prod[j][3], i12, origin);
                    qv[h][0] = *reinterpret_cast<const unsigned*>(&c0);
                    qv[h][1] = *reinterpret_cast<const unsigned*>(&c1);
                    qv[h][2] = *reinterpret_cast<const unsigned*>(&c2);
                    qv[h][3] = *reinterpret_cast<const unsigned*>(&c3);
                }
                a8[st][0] = __byte_perm(qv[0][0], qv[0][2], 0x6420);
                a8[st][1] = __byte_perm(qv[0][1], qv[0][3], 0x6420);
                a8[st][2] = __byte_perm(qv[1][0], qv[1][2], 0x6420);
                a8[st][3] = __byte_perm(qv[1][1], qv[1][3], 0x6420);
            }
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int db = grp * 4 + b;
                int ev[4] = {0, 0, 0, 0}, od[4] = {0, 0, 0, 0};
#pragma unroll
                for (int st = 0; st < 2; ++st) {
                    // matrices: cells 32 st + 0..7, 8..15, 16..23, 24..31 of d block db; lane (g, t) gets cells
                    // {2t, 2t+1} at dims {2g, 2g+1}
                    const int key = st * 32 + (a_mat << 3) + a_rin;
                    unsigned r[4];
                    ldsm_x4_t(r[0], r[1], r[2], r[3], v_s + key * HD + ((db ^ (key & 7)) << 4));
                    mma16832_u8s8(ev, a8[st][0], a8[st][1], a8[st][2], a8[st][3], __byte_perm(r[0], r[1], 0x6420),
                                  __byte_perm(r[2], r[3], 0x6420));
                    mma16832_u8s8(od, a8[st][0], a8[st][1], a8[st][2], a8[st][3], __byte_perm(r[0], r[1], 0x7531),
                                  __byte_perm(r[2], r[3], 0x7531));
                }
                float (&e)[4] = acc[db][0];
                float (&o)[4] = acc[db][1];
                e[0] = fmaf(e[0], al0, step0 * (float) ev[0]);
                e[1] = fmaf(e[1], al0, step0 * (float) ev[1]);
                e[2] = fmaf(e[2], al1, step1 * (float) ev[2]);
                e[3] = fmaf(e[3], al1, step1 * (float) ev[3]);
                o[0] = fmaf(o[0], al0, step0 * (float) od[0]);
                o[1] = fmaf(o[1], al0, step0 * (float) od[1]);
                o[2] = fmaf(o[2], al1, step1 * (float) od[2]);
                o[3] = fmaf(o[3], al1, step1 * (float) od[3]);
            }
        }
    }

    l0 = quad_sum(l0);
    l1 = quad_sum(l1);
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    // even n8 tiles hold dims 16 b + 2 n, odd ones 16 b + 2 n + 1: lane (g, tq) owns dims 16 b + 4 tq .. + 3 of its rows
    const auto store = [&](int row, int e, float m, float l, float inv) {
        if (row >= rows) return;
        const int64_t idx = Split ? ((int64_t) split * T + q0 + row) * n_head + head : (int64_t) (q0 + row) * n_head + head;
        if (Split && tq == 0) part_stats[idx] = make_float2(m, l);
#pragma unroll
        for (int b = 0; b < DB; ++b) {
            const float4 v = make_float4(acc[b][0][e] * inv, acc[b][1][e] * inv, acc[b][0][e + 1] * inv, acc[b][1][e + 1] * inv);
            if (Split) io_st4(part_rows + idx * HD + b * 16 + 4 * tq, v);   // the splits' rows stay FP32
            else io_st4(out + idx * HD + b * 16 + 4 * tq, v);
        }
    };
    store(row0, 0, m0, l0, i0);
    store(row1, 2, m1, l1, i1);
}

// Block (row, query head), one thread per dim: the splits' rows weighted by sum_s 2^((m_s - M) scale).
template <class IO>
__global__ void __launch_bounds__(HD) prompt_i8_merge_kernel(const float* __restrict__ part_rows,
                                                             const float2* __restrict__ part_stats, int n_head, int T,
                                                             int splits, IO* __restrict__ out) {
    const int t = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    float mx = -INFINITY;
    for (int s = 0; s < splits; ++s) {
        const float2 st = part_stats[((int64_t) s * T + t) * n_head + head];
        if (st.y > 0.0f) mx = fmaxf(mx, st.x);
    }
    float num = 0.0f, den = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const int64_t idx = ((int64_t) s * T + t) * n_head + head;
        const float2 st = part_stats[idx];
        if (st.y > 0.0f) {
            const float w = st.y * exp2f((st.x - mx) * kScaleLog2);
            num = fmaf(w, part_rows[idx * HD + d], num);
            den += w;
        }
    }
    io_st1(out + ((int64_t) t * n_head + head) * HD + d, den > 0.0f ? num / den : 0.0f);
}

// the current device, for a per-device shared-memory opt-in
int opt_in_device() {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) {
        basalt::log::error("basalt", "gqa_prompt_attn: device %d out of range", dev);
        std::exit(1);
    }
    return dev;
}

template <int W, bool Split, class IO = float>
void launch_prompt_i8(const IO* q, int n_head, int n_kv, int pos0, int T, IO* out, KvInt8 q8, int splits,
                      float* scratch, cudaStream_t st, KvFar far_kv) {
    static std::atomic<bool> raised[64];   // the shared-memory opt-in is per device
    const int dev = opt_in_device();
    if (!raised[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(prompt_i8_kernel<W, Split, IO>, cudaFuncAttributeMaxDynamicSharedMemorySize, i8_smem<W>()) !=
            cudaSuccess) {
            basalt::log::error("basalt", "gqa_prompt_attn: shared-memory opt-in failed");
            std::exit(1);
        }
        raised[dev].store(true, std::memory_order_release);
    }
    float* rows = scratch;
    float2* stats = reinterpret_cast<float2*>(scratch + (size_t) splits * T * n_head * HD);
    const dim3 grid((unsigned) ((T + W * 16 - 1) / (W * 16)), (unsigned) n_head, (unsigned) splits);
    prompt_i8_kernel<W, Split, IO><<<grid, W * 32, i8_smem<W>(), st>>>(q, n_head, n_kv, pos0, T, out, q8, rows, stats, far_kv);
    if (Split) {
        check("gqa_prompt_attn");
        prompt_i8_merge_kernel<IO><<<dim3((unsigned) T, (unsigned) n_head), HD, 0, st>>>(rows, stats, n_head, T, splits, out);
    }
}

// The int8 launch's block shape and key splits, as Infernix plans them (int8_fast_prompt_plan): a launch takes about
// (waves) x (visible cells / splits) sweeps of one cell by an 8-warp block; a 4-warp block covers half the rows in 0.8 of
// that time, unsplit; a split launch also writes and merges every split's rows, about half a cell's sweep per row, split
// and head over 24 heads.  Infernix measured this within 0.14 % of the fastest choice on average, 3.8 % at worst.
struct I8Plan {
    int warps = 8, splits = 1;
};
std::atomic<int> plan_device{-1};   // gqa_prompt_plan_device
I8Plan plan_prompt_i8(int n_head, int64_t T, int64_t cells, size_t split_floats) {
    constexpr int kMaxSplits = 8;
    int dev = plan_device.load(std::memory_order_relaxed), sms = 0;
    if (dev < 0) cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    sms = std::max(sms, 1);
    const auto waves = [&](int64_t blocks) { return (double) ((blocks + sms - 1) / sms); };
    const double keys = (double) cells;
#if defined(__HIP_PLATFORM_AMD__)
    const int64_t blocks4 = (T + 63) / 64 * n_head;
    I8Plan best{4, 1};
    double best_cost = waves(blocks4) * keys;
    for (int s = 2; s <= kMaxSplits; ++s) {
        if (gqa_prompt_split_floats(T, n_head, s) > split_floats) break;
        const double cost = waves(blocks4 * s) * keys / s + 0.5 / 24.0 * (double) T * s * n_head;
        if (cost < best_cost) {
            best_cost = cost;
            best = {4, s};
        }
    }
    return best;
#else
    I8Plan best{4, 1};
    double best_cost = waves((T + 63) / 64 * n_head) * 0.8 * keys;
    const int64_t blocks = (T + 127) / 128 * n_head;
    for (int s = 1; s <= kMaxSplits; ++s) {
        if (s > 1 && gqa_prompt_split_floats(T, n_head, s) > split_floats) break;
        double cost = waves(blocks * s) * keys / s;
        if (s > 1) cost += 0.5 / 24.0 * (double) T * s * n_head;
        if (cost < best_cost) {
            best_cost = cost;
            best = {8, s};
        }
    }
    return best;
#endif
}

// A thread per 16-value NVFP4 group, four threads per int8 group of 64: the decoded values (code x scale, exact in fp32)
// rounded by the int8 cache's write rule.  K and V alike.
__global__ void __launch_bounds__(256) kv4_to_int8_kernel(KvInt8 f4, KvInt8 o, int64_t groups) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const bool ok = i < groups;   // groups is a multiple of 4: a quad is whole or past the end
    const int64_t at = ok ? i : 0;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const uint2 c = *reinterpret_cast<const uint2*>((t ? f4.v : f4.k) + at * 8);
        const float s = kv4_e4m3_value(reinterpret_cast<const uint8_t*>(t ? f4.vs : f4.ks)[at]) * 16384.0f;
        float x[16], a = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint32_t w = j < 8 ? c.x : c.y;
            x[j] = kv4_e2m1_value14((w >> (4 * (j & 7))) & 15u) * s;
            a = fmaxf(a, fabsf(x[j]));
        }
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
        const __half h = __float2half_rn(a / 127.0f);
        const float sc = __half2float(h);
        uint32_t q[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t w = 0;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float r = sc > 0.0f ? fmaxf(-127.0f, fminf(127.0f, rintf(x[4 * j + e] / sc))) : 0.0f;
                w |= ((uint32_t) (int32_t) r & 0xffu) << (8 * e);
            }
            q[j] = w;
        }
        if (!ok) continue;
        *reinterpret_cast<uint4*>((t ? o.v : o.k) + i * 16) = make_uint4(q[0], q[1], q[2], q[3]);
        if ((i & 3) == 0) (t ? o.vs : o.ks)[i >> 2] = __half_as_ushort(h);
    }
}

}  // namespace

void kv4_to_int8(const KvInt8& f4, const KvInt8& out, int64_t cells, int n_kv, void* stream) {
    const int64_t groups = cells * n_kv * (HD / 16);
    if (groups <= 0) return;
    kv4_to_int8_kernel<<<(unsigned) ((groups + 255) / 256), 256, 0, (cudaStream_t) stream>>>(f4, out, groups);
    check("kv4_to_int8");
}

size_t gqa_decode_scratch_floats(int64_t max_cells, int T, int n_head, int head_dim) {
    const int64_t chunks = (max_cells + CHUNK - 1) / CHUNK + 1;
    return (size_t) T * n_head * decode_splits(chunks) * (head_dim + 2);
}

void gqa_decode_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int n_head, int n_kv,
                     int64_t pos0, int T, float* scratch, int64_t max_cells, float* out, void* stream,
                     const int32_t* pos_dev, KvInt8 q8, const float* gate_q, uint16_t* gated16, KvFar far_kv) {
    if (T < 1 || T > kGqaMaxWindow || n_kv < 1 || n_head % n_kv || n_head / n_kv > GMAX || pos0 + T > max_cells) {
        basalt::log::error("basalt", "gqa_decode_attn: invalid arguments");
        std::exit(1);
    }
    Range r;
    r.pos0 = pos0;
    r.cap = max_cells;
    r.pos_dev = pos_dev;
    const int n_chunks = (int) ((max_cells + CHUNK - 1) / CHUNK);
    launch_window<256>(q, k_cache, v_cache, n_head, n_kv, r, T, scratch, n_chunks, out, (cudaStream_t) stream, q8, gate_q, gated16,
                       far_kv);
}

void gqa_decode_attn_segs(const float* q, int n_head, int n_kv, const GqaSeg* segs, int n_seg, float* scratch,
                          int64_t max_cells, float* out, void* stream, const float* gate_q, uint16_t* gated16) {
    if (n_seg < 1 || n_seg > kMaxSegs || n_kv < 1 || n_head % n_kv || n_head / n_kv > GMAX) {
        basalt::log::error("basalt", "gqa_decode_attn_segs: invalid arguments");
        std::exit(1);
    }
    DecSegs d;
    d.n = n_seg;
    for (int k = 0; k < n_seg; ++k) {
        const GqaSeg& g = segs[k];
        if (g.T < 1 || g.pos0 + g.T > max_cells || d.row0[k] + g.T > kGqaMaxWindow) {
            basalt::log::error("basalt", "gqa_decode_attn_segs: invalid segment");
            std::exit(1);
        }
        d.row0[k + 1] = d.row0[k] + g.T;
        d.kc[k] = (const __half*) g.k_cache;
        d.vc[k] = (const __half*) g.v_cache;
        d.q8[k] = g.q8;
        d.far_kv[k] = g.far_kv;
        d.r[k].pos0 = g.pos0;
        d.r[k].cap = max_cells;
        d.r[k].pos_dev = g.pos_dev;
    }
    const int n_chunks = (int) ((max_cells + CHUNK - 1) / CHUNK);
    launch_segs<256>(q, n_head, n_kv, d, scratch, n_chunks, out, (cudaStream_t) stream, gate_q, gated16);
}

void gqa_window_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int n_head, int n_kv, int head_dim,
                     int64_t pos0, int T, int64_t hi, int64_t window, int64_t cap, float* scratch, int64_t scratch_cells,
                     float* out, void* stream, bool block, KvInt8 q8, uint16_t* out_bf16) {
    if (T < 1 || T > kGqaMaxWindow || n_kv < 1 || n_head % n_kv || n_head / n_kv > GMAX || window <= 0 ||
        (head_dim != 128 && head_dim != 256) || hi < pos0 + T || q8.fp4) {
        basalt::log::error("basalt", "gqa_window_attn: invalid arguments");
        std::exit(1);
    }
    Range r;
    r.pos0 = pos0;
    r.hi = hi;
    r.window = window;
    r.cap = cap;
    r.causal = 0;
    r.block = block ? 1 : 0;
    const int64_t lo = std::max<int64_t>(0, pos0 - window + 1);
    r.base = (int) (lo / CHUNK);
    const int used = (int) ((hi + CHUNK - 1) / CHUNK) - r.base;
    const int n_chunks = (int) ((scratch_cells + CHUNK - 1) / CHUNK) + 1;
    if (used > n_chunks) {
        basalt::log::error("basalt", "gqa_window_attn: the window passes its scratch");
        std::exit(1);
    }
    if (head_dim == 128)
        launch_window<128>(q, k_cache, v_cache, n_head, n_kv, r, T, scratch, n_chunks, out, (cudaStream_t) stream, q8,
                           nullptr, nullptr, {}, 0, nullptr, nullptr, nullptr, out_bf16);
    else
        launch_window<256>(q, k_cache, v_cache, n_head, n_kv, r, T, scratch, n_chunks, out, (cudaStream_t) stream, q8,
                           nullptr, nullptr, {}, 0, nullptr, nullptr, nullptr, out_bf16);
}

void gqa_window_attn_dev(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int n_head, int n_kv, int head_dim,
                         const int32_t* pos_dev, int T, int64_t window, int64_t cap, float* scratch, int64_t scratch_cells,
                         int splits_override, int32_t* tickets, float* out, void* stream, bool block,
                         const uint16_t* k_scale, const uint16_t* v_scale, uint16_t* out_bf16) {
    if (T < 1 || T > kGqaMaxWindow || n_kv < 1 || n_head % n_kv || n_head / n_kv > GMAX ||
        (head_dim != 128 && head_dim != 256) || !pos_dev) {
        basalt::log::error("basalt", "gqa_window_attn_dev: invalid arguments");
        std::exit(1);
    }
    Range r;
    r.pos0 = 0;
    r.hi = T;
    r.window = window;   // 0 for full attention ([0, pos + T)), >0 for sliding window ([max(0, pos - window + 1), pos + T))
    r.cap = cap;
    r.causal = 0;
    r.base = 0;
    r.block = block ? 1 : 0;
    r.hi_rel = 1;
    r.pos_dev = pos_dev;
    const int n_chunks = (int) ((scratch_cells + CHUNK - 1) / CHUNK) + 1;
    if (head_dim == 128)
        launch_window<128>(q, k_cache, v_cache, n_head, n_kv, r, T, scratch, n_chunks, out, (cudaStream_t) stream, {}, nullptr,
                           nullptr, {}, splits_override, tickets, k_scale, v_scale, out_bf16);
    else
        launch_window<256>(q, k_cache, v_cache, n_head, n_kv, r, T, scratch, n_chunks, out, (cudaStream_t) stream, {}, nullptr,
                           nullptr, {}, splits_override, tickets, k_scale, v_scale, out_bf16);
}

void gqa_window_attn_segs(const float* q, int n_head, int n_kv, int head_dim, const GqaWindowSeg* segs, int n_seg,
                          float* scratch, int64_t scratch_cells, float* out, void* stream, bool wide,
                          int splits_override, uint16_t* out_bf16) {
    if (n_seg < 1 || n_seg > kMaxSegs || n_kv < 1 || n_head % n_kv || n_head / n_kv > GMAX ||
        (head_dim != 128 && head_dim != 256)) {
        basalt::log::error("basalt", "gqa_window_attn_segs: invalid arguments");
        std::exit(1);
    }
    const int n_chunks = (int) ((scratch_cells + CHUNK - 1) / CHUNK) + 1;
    DecSegs d;
    d.n = n_seg;
    for (int k = 0; k < n_seg; ++k) {
        const GqaWindowSeg& g = segs[k];
        if (g.T < 1 || g.window <= 0 || (!g.pos_dev && g.hi < g.pos0 + g.T) || g.q8.fp4 ||
            (g.q8.k != nullptr) != (segs[0].q8.k != nullptr)) {
            basalt::log::error("basalt", "gqa_window_attn_segs: invalid segment");
            std::exit(1);
        }
        d.row0[k + 1] = d.row0[k] + g.T;
        d.kc[k] = (const __half*) g.k_cache;
        d.vc[k] = (const __half*) g.v_cache;
        d.q8[k] = g.q8;
        Range& r = d.r[k];
        r.window = g.window;
        r.cap = g.cap;
        r.causal = 0;
        r.block = g.block ? 1 : 0;
        if (g.pos_dev) {
            r.pos0 = 0;
            r.hi = g.T;
            r.base = 0;
            r.hi_rel = 1;
            r.pos_dev = g.pos_dev;
        } else {
            r.pos0 = g.pos0;
            r.hi = g.hi;
            const int64_t lo = std::max<int64_t>(0, g.pos0 - g.window + 1);
            r.base = (int) (lo / CHUNK);
            const int used = (int) ((g.hi + CHUNK - 1) / CHUNK) - r.base;
            if (used > n_chunks) {
                basalt::log::error("basalt", "gqa_window_attn_segs: the window passes its scratch");
                std::exit(1);
            }
        }
    }
    const cudaStream_t s = (cudaStream_t) stream;
    if (head_dim == 128)
        launch_segs<128>(q, n_head, n_kv, d, scratch, n_chunks, out, s, nullptr, nullptr, wide, splits_override, nullptr,
                         out_bf16);
    else
        launch_segs<256>(q, n_head, n_kv, d, scratch, n_chunks, out, s, nullptr, nullptr, wide, splits_override, nullptr,
                         out_bf16);
}

void gqa_prompt_plan_device(int device) { plan_device.store(device, std::memory_order_relaxed); }

size_t gqa_prompt_split_floats(int64_t T, int n_head, int splits) {
    return (size_t) splits * T * n_head * (HD + 2);   // the splits' rows, then their (max, sum) pairs
}

void gqa_prompt_attn_bf16(const uint16_t* q, int n_head, int n_kv, int64_t pos0, int64_t T, uint16_t* out, void* stream,
                          KvInt8 q8, float* split_scratch, size_t split_floats, KvFar far_kv) {
    if (T <= 0) return;
    if (!q8.k || q8.fp4 || n_kv < 1 || n_head % n_kv || pos0 + T > INT32_MAX) {
        basalt::log::error("basalt", "gqa_prompt_attn_bf16: an int8 cache and a supported head layout");
        std::exit(1);
    }
    const cudaStream_t st = (cudaStream_t) stream;
    const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(q);
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(out);
    const I8Plan p = plan_prompt_i8(n_head, T, pos0 + T, split_scratch ? split_floats : 0);
#if defined(__HIP_PLATFORM_AMD__)
    if (p.splits > 1) launch_prompt_i8<4, true>(qb, n_head, n_kv, (int) pos0, (int) T, ob, q8, p.splits, split_scratch, st, far_kv);
    else launch_prompt_i8<4, false>(qb, n_head, n_kv, (int) pos0, (int) T, ob, q8, 1, nullptr, st, far_kv);
#else
    if (p.warps == 4) launch_prompt_i8<4, false>(qb, n_head, n_kv, (int) pos0, (int) T, ob, q8, 1, nullptr, st, far_kv);
    else if (p.splits == 1) launch_prompt_i8<8, false>(qb, n_head, n_kv, (int) pos0, (int) T, ob, q8, 1, nullptr, st, far_kv);
    else launch_prompt_i8<8, true>(qb, n_head, n_kv, (int) pos0, (int) T, ob, q8, p.splits, split_scratch, st, far_kv);
#endif
    check("gqa_prompt_attn_bf16");
}

void gqa_prompt_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int n_head, int n_kv,
                     int64_t pos0, int64_t T, float* out, void* stream, KvInt8 q8, float* split_scratch, size_t split_floats,
                     KvFar far_kv) {
    if (T <= 0) return;
    if (n_kv < 1 || n_head % n_kv || (!q8.k && PROWS % (n_head / n_kv)) || pos0 + T > INT32_MAX || q8.fp4) {
        basalt::log::error("basalt", "gqa_prompt_attn: unsupported head layout or cell count (an NVFP4 cache: kv4_to_int8 first)");
        std::exit(1);
    }
    const cudaStream_t st = (cudaStream_t) stream;
    if (q8.k) {
        const I8Plan p = plan_prompt_i8(n_head, T, pos0 + T, split_scratch ? split_floats : 0);
#if defined(__HIP_PLATFORM_AMD__)
        if (p.splits > 1) launch_prompt_i8<4, true>(q, n_head, n_kv, (int) pos0, (int) T, out, q8, p.splits, split_scratch, st, far_kv);
        else launch_prompt_i8<4, false>(q, n_head, n_kv, (int) pos0, (int) T, out, q8, 1, nullptr, st, far_kv);
#else
        if (p.warps == 4) launch_prompt_i8<4, false>(q, n_head, n_kv, (int) pos0, (int) T, out, q8, 1, nullptr, st, far_kv);
        else if (p.splits == 1) launch_prompt_i8<8, false>(q, n_head, n_kv, (int) pos0, (int) T, out, q8, 1, nullptr, st, far_kv);
        else launch_prompt_i8<8, true>(q, n_head, n_kv, (int) pos0, (int) T, out, q8, p.splits, split_scratch, st, far_kv);
#endif
    } else {
        static std::atomic<bool> raised[64];   // the shared-memory opt-in is per device
        const int dev = opt_in_device();
        if (!raised[dev].load(std::memory_order_acquire)) {
            if (cudaFuncSetAttribute(prompt_f16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(PromptSmem16)) !=
                cudaSuccess) {
                basalt::log::error("basalt", "gqa_prompt_attn: shared-memory opt-in failed");
                std::exit(1);
            }
            raised[dev].store(true, std::memory_order_release);
        }
        const int pb = PROWS / (n_head / n_kv);
        const dim3 grid((unsigned) ((T + pb - 1) / pb), (unsigned) n_kv);
        prompt_f16_kernel<<<grid, PNW * 32, sizeof(PromptSmem16), st>>>(q, (const __half*) k_cache, (const __half*) v_cache,
                                                                         n_head, n_kv, pos0, T, out, far_kv);
    }
    check("gqa_prompt_attn");
}

}  // namespace basalt::kernels
