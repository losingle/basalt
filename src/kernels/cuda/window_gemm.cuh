// src/kernels/cuda/window_gemm.cuh - the decode window products' kernel for NVFP4, BF16 and Q8 matrices (see
// include/basalt/kernels/window_gemm.hpp; FP8 runs window_gemm_sliced.cuh).  No kernel is instantiated here.
//
// A work item is RS rows of each of NM matrices (NM 2: a SwiGLU pair, gate rows in the first warps, up rows in the
// others) over one slice of K; a warp owns 16 MW rows.  The grid is at most one wave of blocks, each taking items
// blockIdx.x, + gridDim.x, ...: their chunks of CH values stream in order through shared memory as one sequence (cp.async,
// ST stages, the first ones issued before the PDL wait since weights are constant), and each warp runs its rows over them on mma m16n8k16 with the window's rows as the columns, NT tiles of 8.  Thread (g, c) holds weight rows
// g and g + 8 of its warp and activation column g of each tile; in every 64-value block of K it takes values
// 16c .. 16c + 15 (for NVFP4 exactly one UE4M3 group per row), step s's k-slots {2c, 2c+1} values 16c + 4s, +1 and
// {2c+8, 2c+9} values 16c + 4s + 2, +3, and multiplies the same values of its activation column, so the sums are plain
// dot products.  With several slices each block writes its sums to the workspace, and the last block of a row tile to
// finish (a ticket) adds them in slice order and applies the epilogue.  The slice count depends on the call's shapes and
// the device only, never on T: a column's bits are the same at any T and any NT.
//
// Adapts the launch protocol of Infernix's decode products (Apache-2.0, by Ian Ranson and the Infernix contributors;
// see THIRD_PARTY_LICENSES): weights staged before the PDL wait, dependents started once the weights are read.
#pragma once

#include "basalt/kernels/narrow_bf16.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#if defined(__HIP_PLATFORM_AMD__)
#include "basalt/kernels/hip_wmma.cuh"
#endif

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::kernels::wgemm::detail {

struct Args {
    const uint8_t* w[kMaxMatrices];
    const uint8_t* sp[kMaxMatrices];   // NVFP4 scale planes
    int64_t rows[kMaxMatrices];
    const float* scale[kMaxMatrices];
    const float* row_scales[kMaxMatrices];   // F8: a scale per row, or null
    float* y[kMaxMatrices];
    uint16_t* y16[kMaxMatrices];
    int64_t ld_y[kMaxMatrices];
    int64_t row_off[kMaxMatrices];   // the matrix's first row in the workspace's rows
    int tile0[kMaxMatrices + 1];     // the matrix's first tile (tile0[n]: all tiles)
    int n;
    int64_t K, part_rows;
    int T, tiles, ks, cps, nchunks, epi;
    int groups;            // kRows-row groups of the T rows: group j is rows 64j .. 64j + 63, with its own workspace part
    const uint16_t* act;   // bf16 rows
    uint16_t* act_out;     // SwiGLU: h as the next product's bf16 rows ([16][rows]), or null
    float* partial;
    int32_t* tickets;
#if defined(__HIP_PLATFORM_AMD__)
    const float* norm_w;
    uint16_t* norm_act_out;
    float* norm_ss;
    int32_t* norm_done;
    float norm_eps;
#endif
};

template <int F, int RS, int NM, int CH, int ST>
struct Cfg {
    static constexpr int kThreads = 32 * NM * RS / 16;   // with one 16-row tile per warp
    static constexpr int CB = F == (int) Format::Q8 ? CH : F == (int) Format::Bf16 ? 2 * CH : CH / 2;   // weight bytes per row per chunk
    static constexpr int P = CB / 16;                                        // 16-byte pieces per row per chunk
    static constexpr int SB = F == (int) Format::Nvfp4 ? (CH / 64) * RS * 4 : F == (int) Format::Q8 ? RS * (CH / 16) : 0;   // scale bytes per matrix per chunk
    static constexpr int MB = RS * CB + SB;                                  // bytes per matrix per stage
    static constexpr int kStage = NM * MB;
    static constexpr int kSmem = ST * kStage;
    static constexpr int kScalePiece = RS / 8;                               // a scale tile line's bytes for RS rows
    static_assert(RS % 16 == 0 && CH % 64 == 0, "window gemm: tile shape");
    static_assert(F != (int) Format::Nvfp4 || (RS == 32 || RS == 64 || RS == 128), "window gemm: NVFP4 rows per block");
};

// the piece a row's 16-byte piece q lands on in shared memory (bank spread for the reads below)
template <int F, int P> __device__ __forceinline__ int swz(int r) {
    if constexpr (F == (int) Format::Q8) return P >= 8 ? (r & 1) << 2 : 0;
    else if constexpr (F == (int) Format::Bf16) return P >= 16 ? (r & 1) << 3 : 0;
    else if constexpr (P >= 8) return (r & 3) << 1;
    else if constexpr (P == 4) return ((r >> 1) & 1) << 1;
    else return 0;
}

#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ void lds_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait 0xffff" ::: "memory");
#else
    __syncthreads();
#endif
}
template <int N> __device__ __forceinline__ void cp_async(void* smem, const void* gmem) {
    if constexpr (N == 16) *reinterpret_cast<uint4*>(smem) = *reinterpret_cast<const uint4*>(gmem);
    else if constexpr (N == 8) *reinterpret_cast<uint2*>(smem) = *reinterpret_cast<const uint2*>(gmem);
    else if constexpr (N == 4) *reinterpret_cast<uint32_t*>(smem) = *reinterpret_cast<const uint32_t*>(gmem);
    else
        for (int i = 0; i < N; ++i) static_cast<uint8_t*>(smem)[i] = static_cast<const uint8_t*>(gmem)[i];
}
__device__ __forceinline__ void cp_commit() {}
template <int N> __device__ __forceinline__ void cp_wait() {}

__device__ __forceinline__ void mma(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                    unsigned b1) {
    basalt::kernels::hip_wmma::mma_m16n8k16_bf16(d, a0, a1, a2, a3, b0, b1);
}
// two int8 (the low 16 bits of x, the low byte the lower half) as bf16x2, exact
__device__ __forceinline__ unsigned s8x2_bf16(unsigned x) {
    const float f0 = __int_as_float(0x4B000000 | ((x ^ 0x80u) & 0xffu)) - 8388736.0f;
    const float f1 = __int_as_float(0x4B000000 | (((x >> 8) ^ 0x80u) & 0xffu)) - 8388736.0f;
    return ::basalt::kernels::pack_bf16x2(__floats2bfloat162_rn(f0, f1));
}
__device__ __forceinline__ unsigned bf16x2_mul(unsigned a, unsigned b) {
    return ::basalt::kernels::bf16x2_mul(a, b);
}
__device__ __forceinline__ uint4 ld_nc16(const void* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint16_t e4m3_to_fp16_hip(unsigned x) {
    const unsigned sign = (x & 0x80u) << 8;
    const unsigned v = x & 0x7Fu;
    const unsigned sub_hi = __builtin_amdgcn_perm(0x23222120u, 0x1E1C1800u, v & 7u) & 0xFFu;
    const unsigned norm = (v + 64u) << 7;
    const unsigned val = (v == 0x7Fu) ? 0x7E00u : ((v < 8u) ? (sub_hi << 8) : norm);
    return static_cast<uint16_t>(sign | val);
}
__device__ __forceinline__ void e2m1x8_bf16x2_scaled_from_e4m3_hip(unsigned w, unsigned s_e4m3, unsigned (&h)[4]) {
    using fp16x2_hip = _Float16 __attribute__((ext_vector_type(2)));
    const uint16_t s16 = e4m3_to_fp16_hip(s_e4m3);
    const fp16x2_hip sc2 = __builtin_bit_cast(fp16x2_hip, static_cast<uint32_t>(s16) | (static_cast<uint32_t>(s16) << 16));
    auto nib4 = [](unsigned nibs) -> unsigned {
        const unsigned mag = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, nibs & 0x07070707u);
        return mag | ((nibs & 0x08080808u) << 4);
    };
    const unsigned lo_hi = nib4(w);
    const unsigned hi_hi = nib4(w >> 4);
    const unsigned sel[4] = {0x040c000cu, 0x050c010cu, 0x060c020cu, 0x070c030cu};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned p16 = __builtin_amdgcn_perm(hi_hi, lo_hi, sel[i]);
        const fp16x2_hip prod = __builtin_bit_cast(fp16x2_hip, p16) * sc2;
        const float f0 = static_cast<float>(prod[0]);
        const float f1 = static_cast<float>(prod[1]);
        h[i] = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
    }
}
#else
template <int N> __device__ __forceinline__ void cp_async(void* smem, const void* gmem) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem);
    if constexpr (N == 16) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
    else asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(s), "l"(gmem), "n"(N));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void mma(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                    unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// two int8 (the low 16 bits of x, the low byte the lower half) as bf16x2, exact
__device__ __forceinline__ unsigned s8x2_bf16(unsigned x) {
    const float f0 = __int_as_float(0x4B000000 | ((x ^ 0x80u) & 0xffu)) - 8388736.0f;
    const float f1 = __int_as_float(0x4B000000 | (((x >> 8) ^ 0x80u) & 0xffu)) - 8388736.0f;
    unsigned h;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(f1), "f"(f0));
    return h;
}
__device__ __forceinline__ unsigned bf16x2_mul(unsigned a, unsigned b) {
    unsigned d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}
__device__ __forceinline__ uint4 ld_nc16(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
#endif

template <int F, int RS, int NM, int CH, int ST, int NT, int MW>
__global__ void __launch_bounds__((Cfg<F, RS, NM, CH, ST>::kThreads / MW), 1) wgemm_kernel(const Args a) {
    using C = Cfg<F, RS, NM, CH, ST>;
    constexpr bool kBf16 = F == (int) Format::Bf16, kQ8 = F == (int) Format::Q8;
    constexpr int KB = CH / 64;                       // 64-value blocks per chunk
    constexpr int kWarpsPerM = RS / (16 * MW);        // warps per matrix
    constexpr int kThreads = 32 * NM * kWarpsPerM;
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ int last;
    __shared__ float xchg[NM == 2 ? RS * kRows : 1];   // SwiGLU: the up rows for the gate warps
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    // an item of the grid is (row tile, K slice, row group), the group fastest: the blocks that run together read the
    // same weights, so a call of several groups reads each weight tile once from memory
    const int ks = a.ks, groups = a.groups, items = a.tiles * ks * groups, G = gridDim.x;
    const int64_t row_bytes = kQ8 ? a.K : kBf16 ? 2 * a.K : a.K / 2;

    // a work item is (row tile, K slice); a block takes items blockIdx.x, + G, ... and streams their chunks as one
    // sequence through the stages
    auto matrix_of = [&](int tile) {
        int mi = 0;
        if constexpr (NM == 1)
            while (mi + 1 < a.n && tile >= a.tile0[mi + 1]) ++mi;
        return mi;
    };
    auto chunks_of = [&](int item) { return min(a.cps, a.nchunks - ((item / groups) % ks) * a.cps); };
    auto issue = [&](int item, int i, int stage) {
        item /= groups;
        const int tile = item / ks, mi = matrix_of(tile);
        const int64_t row0 = (int64_t) (tile - a.tile0[mi]) * RS;
        const int64_t kc = (int64_t) ((item % ks) * a.cps + i);   // chunk index along K
        uint8_t* st = smem + stage * C::kStage;
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            const int mat = NM == 1 ? mi : m;
            const uint8_t* W = a.w[mat];
            const int64_t rows = a.rows[mat];
            uint8_t* sm = st + m * C::MB;
            for (int p = threadIdx.x; p < RS * C::P; p += kThreads) {
                const int r = p / C::P, q = p - r * C::P;
                const int64_t row = min(row0 + r, rows - 1);   // rows past the last read the last (not written)
                cp_async<16>(sm + r * C::CB + ((q ^ swz<F, C::P>(r)) << 4), W + row * row_bytes + kc * C::CB + q * 16);
            }
            if constexpr (kQ8) {   // each row's CH / 32 fp16 scales of the chunk
                const uint8_t* S = a.sp[mat];
                for (int r = threadIdx.x; r < RS; r += kThreads) {
                    const int64_t row = min(row0 + r, rows - 1);
                    cp_async<CH / 16>(sm + RS * C::CB + r * (CH / 16), S + row * (a.K / 16) + kc * (CH / 16));
                }
            }
            if constexpr (F == (int) Format::Nvfp4) {
                const uint8_t* S = a.sp[mat];
                const int64_t tbase = (row0 >> 7) * (a.K / 64);
                const int quart = (int) ((row0 & 127) >> 5) * 4;
                for (int p = threadIdx.x; p < KB * 32; p += kThreads) {
                    const int kb = p >> 5, l = p & 31;
                    cp_async<C::kScalePiece>(sm + RS * C::CB + kb * RS * 4 + l * C::kScalePiece,
                                             S + (tbase + kc * KB + kb) * 512 + l * 16 + quart);
                }
            }
        }
    };
    int iss_item = blockIdx.x, iss_c = 0, iss_q = 0;
    int iss_n = iss_item < items ? chunks_of(iss_item) : 0;
    auto issue_next = [&]() {
        if (iss_item < items) {
            issue(iss_item, iss_c, iss_q % ST);
            ++iss_q;
            if (++iss_c == iss_n) {
                iss_c = 0;
                iss_item += G;
                if (iss_item < items) iss_n = chunks_of(iss_item);
            }
        }
        cp_commit();
    };

#pragma unroll
    for (int i = 0; i < ST - 1; ++i) issue_next();
    pdl_wait();   // the activations and the workspace come from the kernels before this one
    // the next kernel may take SM room as blocks finish and stage its weights meanwhile; only after the wait, since a
    // dependent may read what the kernel before this one wrote before its own wait
    pdl_launch_dependents();

    const int wm = NM == 1 ? 0 : warp / kWarpsPerM;   // this warp's matrix slot in the stage
    const int rw = warp % kWarpsPerM;
    int q = 0;   // chunks consumed
    for (int item = blockIdx.x; item < items; item += G) {
        const int grp = item % groups, wi = item / groups;
        const int tile = wi / ks, slice = wi % ks, mi = matrix_of(tile);
        const int T = min(kRows, a.T - grp * kRows), c0 = grp * kRows;   // the group's rows and its first row
        bool live[NT];
        const uint16_t* xcol[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            live[t] = t * 8 + g < T;
            xcol[t] = a.act + (int64_t) (c0 + t * 8 + g) * a.K + 16 * c;
        }
        const int64_t row0 = (int64_t) (tile - a.tile0[mi]) * RS;
        const int n = chunks_of(item);
        const int64_t k0 = (int64_t) slice * a.cps * CH;
        float acc[MW][NT][4];
#pragma unroll
        for (int mt = 0; mt < MW; ++mt)
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[mt][t][0] = acc[mt][t][1] = acc[mt][t][2] = acc[mt][t][3] = 0.0f;

        // the activations of chunk i + 1 load while chunk i computes (not at NT 4: no registers to spare)
#if defined(__HIP_PLATFORM_AMD__)
        for (int i = 0; i < n; ++i, ++q) {
            issue_next();
            cp_wait<ST - 1>();
            lds_barrier();
            const uint8_t* sm = smem + (q % ST) * C::kStage + wm * C::MB;
#pragma unroll
            for (int mt = 0; mt < MW; ++mt) {
                const int r0l = (rw * MW + mt) * 16 + g, r1l = r0l + 8;
                const uint8_t* q0 = sm + r0l * C::CB;
                const uint8_t* q1 = sm + r1l * C::CB;
#pragma clang loop unroll(disable)
                for (int b = 0; b < KB; ++b) {
                    uint4 xa[NT], xb[NT];
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const uint16_t* xp = xcol[t] + k0 + i * CH + b * 64;
                        xa[t] = live[t] ? ld_nc16(xp) : make_uint4(0, 0, 0, 0);
                        xb[t] = live[t] ? ld_nc16(xp + 8) : make_uint4(0, 0, 0, 0);
                    }
                    unsigned a0[4], a1[4], a2[4], a3[4];   // step s: rows g, g + 8 at k-slots 2c.., then 2c + 8..
                    if constexpr (kBf16) {   // values 16c .. 16c + 15 as eight bf16 pairs, two 16-byte pieces
                        const int pc = 8 * b + 2 * c;
                        const uint4 p0 = *(const uint4*) (q0 + ((pc ^ swz<F, C::P>(r0l)) << 4));
                        const uint4 p1 = *(const uint4*) (q0 + (((pc + 1) ^ swz<F, C::P>(r0l)) << 4));
                        const uint4 p2 = *(const uint4*) (q1 + ((pc ^ swz<F, C::P>(r1l)) << 4));
                        const uint4 p3 = *(const uint4*) (q1 + (((pc + 1) ^ swz<F, C::P>(r1l)) << 4));
                        const unsigned w0[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
                        const unsigned w1[8] = {p2.x, p2.y, p2.z, p2.w, p3.x, p3.y, p3.z, p3.w};
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            a0[s] = w0[2 * s];
                            a1[s] = w1[2 * s];
                            a2[s] = w0[2 * s + 1];
                            a3[s] = w1[2 * s + 1];
                        }
                    } else if constexpr (kQ8) {   // values 16c .. 16c + 15: half of 32-value block 2b + c / 2
                        const int pc = 4 * b + c;
                        const uint4 w0 = *(const uint4*) (q0 + ((pc ^ swz<F, C::P>(r0l)) << 4));
                        const uint4 w1 = *(const uint4*) (q1 + ((pc ^ swz<F, C::P>(r1l)) << 4));
                        const __half* ss = (const __half*) (sm + RS * C::CB);
                        const int jb = 2 * b + (c >> 1);
                        const unsigned short s0 = __bfloat16_as_ushort(__float2bfloat16_rn(__half2float(ss[r0l * (CH / 32) + jb])));
                        const unsigned short s1 = __bfloat16_as_ushort(__float2bfloat16_rn(__half2float(ss[r1l * (CH / 32) + jb])));
                        const unsigned sc0 = s0 | ((unsigned) s0 << 16), sc1 = s1 | ((unsigned) s1 << 16);
                        const unsigned u0[4] = {w0.x, w0.y, w0.z, w0.w}, u1[4] = {w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            a0[s] = bf16x2_mul(s8x2_bf16(u0[s]), sc0);
                            a1[s] = bf16x2_mul(s8x2_bf16(u1[s]), sc1);
                            a2[s] = bf16x2_mul(s8x2_bf16(u0[s] >> 16), sc0);
                            a3[s] = bf16x2_mul(s8x2_bf16(u1[s] >> 16), sc1);
                        }
                    } else {
                        const int pc = 2 * b + (c >> 1), half = (c & 1) * 8;
                        const uint2 w0 = *(const uint2*) (q0 + ((pc ^ swz<F, C::P>(r0l)) << 4) + half);
                        const uint2 w1 = *(const uint2*) (q1 + ((pc ^ swz<F, C::P>(r1l)) << 4) + half);
                        const uint8_t* ss = sm + RS * C::CB + b * RS * 4;
                        const unsigned s0 = ss[(r0l & 31) * C::kScalePiece + (r0l >> 5) * 4 + c];
                        const unsigned s1 = ss[(r1l & 31) * C::kScalePiece + (r1l >> 5) * 4 + c];
                        unsigned h0[8], h1[8];
                        e2m1x8_bf16x2_scaled_from_e4m3_hip(w0.x, s0, *reinterpret_cast<unsigned(*)[4]>(h0));
                        e2m1x8_bf16x2_scaled_from_e4m3_hip(w0.y, s0, *reinterpret_cast<unsigned(*)[4]>(h0 + 4));
                        e2m1x8_bf16x2_scaled_from_e4m3_hip(w1.x, s1, *reinterpret_cast<unsigned(*)[4]>(h1));
                        e2m1x8_bf16x2_scaled_from_e4m3_hip(w1.y, s1, *reinterpret_cast<unsigned(*)[4]>(h1 + 4));
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            a0[s] = h0[2 * s];
                            a1[s] = h1[2 * s];
                            a2[s] = h0[2 * s + 1];
                            a3[s] = h1[2 * s + 1];
                        }
                    }
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const unsigned xw[8] = {xa[t].x, xa[t].y, xa[t].z, xa[t].w,
                                                xb[t].x, xb[t].y, xb[t].z, xb[t].w};
#pragma unroll
                        for (int s = 0; s < 4; ++s) mma(acc[mt][t], a0[s], a1[s], a2[s], a3[s], xw[2 * s], xw[2 * s + 1]);
                    }
                }
            }
            lds_barrier();
        }
#else
        // the activations of chunk i + 1 load while chunk i computes (NT <= 2), per-chunk (NT == 4), or per-subchunk (NT == 8)
        constexpr bool kAhead = NT <= 2;
        constexpr int kHoldB = NT <= 4 ? KB : 1;
        uint4 na[kHoldB][NT], nb[kHoldB][NT];
        auto load_x = [&](int i) {
#pragma unroll
            for (int b = 0; b < kHoldB; ++b)
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const uint16_t* xp = xcol[t] + k0 + i * CH + b * 64;
                    na[b][t] = live[t] ? ld_nc16(xp) : make_uint4(0, 0, 0, 0);
                    nb[b][t] = live[t] ? ld_nc16(xp + 8) : make_uint4(0, 0, 0, 0);
                }
        };
        if constexpr (kAhead) load_x(0);
        for (int i = 0; i < n; ++i, ++q) {
            issue_next();
            if constexpr (!kAhead && NT <= 4) load_x(i);
            uint4 xa[kHoldB][NT], xb[kHoldB][NT];
            if constexpr (NT <= 4) {
#pragma unroll
                for (int b = 0; b < kHoldB; ++b)
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        xa[b][t] = na[b][t];
                        xb[b][t] = nb[b][t];
                    }
            }
            if (kAhead && i + 1 < n) load_x(i + 1);
            cp_wait<ST - 1>();
            __syncthreads();
            const uint8_t* sm = smem + (q % ST) * C::kStage + wm * C::MB;
#pragma unroll
            for (int mt = 0; mt < MW; ++mt) {
                const int r0l = (rw * MW + mt) * 16 + g, r1l = r0l + 8;
                const uint8_t* q0 = sm + r0l * C::CB;
                const uint8_t* q1 = sm + r1l * C::CB;
#pragma unroll
                for (int b = 0; b < KB; ++b) {
                    unsigned a0[4], a1[4], a2[4], a3[4];   // step s: rows g, g + 8 at k-slots 2c.., then 2c + 8..
                    if constexpr (kBf16) {   // values 16c .. 16c + 15 as eight bf16 pairs, two 16-byte pieces
                        const int pc = 8 * b + 2 * c;
                        const uint4 p0 = *(const uint4*) (q0 + ((pc ^ swz<F, C::P>(r0l)) << 4));
                        const uint4 p1 = *(const uint4*) (q0 + (((pc + 1) ^ swz<F, C::P>(r0l)) << 4));
                        const uint4 p2 = *(const uint4*) (q1 + ((pc ^ swz<F, C::P>(r1l)) << 4));
                        const uint4 p3 = *(const uint4*) (q1 + (((pc + 1) ^ swz<F, C::P>(r1l)) << 4));
                        const unsigned w0[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
                        const unsigned w1[8] = {p2.x, p2.y, p2.z, p2.w, p3.x, p3.y, p3.z, p3.w};
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            a0[s] = w0[2 * s];
                            a1[s] = w1[2 * s];
                            a2[s] = w0[2 * s + 1];
                            a3[s] = w1[2 * s + 1];
                        }
                    } else if constexpr (kQ8) {   // values 16c .. 16c + 15: half of 32-value block 2b + c / 2
                        const int pc = 4 * b + c;
                        const uint4 w0 = *(const uint4*) (q0 + ((pc ^ swz<F, C::P>(r0l)) << 4));
                        const uint4 w1 = *(const uint4*) (q1 + ((pc ^ swz<F, C::P>(r1l)) << 4));
                        const __half* ss = (const __half*) (sm + RS * C::CB);
                        const int jb = 2 * b + (c >> 1);
                        const unsigned short s0 = __bfloat16_as_ushort(__float2bfloat16_rn(__half2float(ss[r0l * (CH / 32) + jb])));
                        const unsigned short s1 = __bfloat16_as_ushort(__float2bfloat16_rn(__half2float(ss[r1l * (CH / 32) + jb])));
                        const unsigned sc0 = s0 | ((unsigned) s0 << 16), sc1 = s1 | ((unsigned) s1 << 16);
                        const unsigned u0[4] = {w0.x, w0.y, w0.z, w0.w}, u1[4] = {w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            a0[s] = bf16x2_mul(s8x2_bf16(u0[s]), sc0);
                            a1[s] = bf16x2_mul(s8x2_bf16(u1[s]), sc1);
                            a2[s] = bf16x2_mul(s8x2_bf16(u0[s] >> 16), sc0);
                            a3[s] = bf16x2_mul(s8x2_bf16(u1[s] >> 16), sc1);
                        }
                    } else {
                        const int pc = 2 * b + (c >> 1), half = (c & 1) * 8;
                        const uint2 w0 = *(const uint2*) (q0 + ((pc ^ swz<F, C::P>(r0l)) << 4) + half);
                        const uint2 w1 = *(const uint2*) (q1 + ((pc ^ swz<F, C::P>(r1l)) << 4) + half);
                        const uint8_t* ss = sm + RS * C::CB + b * RS * 4;
                        const unsigned s0 = ss[(r0l & 31) * C::kScalePiece + (r0l >> 5) * 4 + c];
                        const unsigned s1 = ss[(r1l & 31) * C::kScalePiece + (r1l >> 5) * 4 + c];
                        const unsigned sc0 = e4m3x2_bf16x2(s0 | (s0 << 8)), sc1 = e4m3x2_bf16x2(s1 | (s1 << 8));
                        unsigned h0[8], h1[8];
                        e2m1x8_bf16x2_scaled(w0.x, sc0, *reinterpret_cast<unsigned(*)[4]>(h0));
                        e2m1x8_bf16x2_scaled(w0.y, sc0, *reinterpret_cast<unsigned(*)[4]>(h0 + 4));
                        e2m1x8_bf16x2_scaled(w1.x, sc1, *reinterpret_cast<unsigned(*)[4]>(h1));
                        e2m1x8_bf16x2_scaled(w1.y, sc1, *reinterpret_cast<unsigned(*)[4]>(h1 + 4));
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            a0[s] = h0[2 * s];
                            a1[s] = h1[2 * s];
                            a2[s] = h0[2 * s + 1];
                            a3[s] = h1[2 * s + 1];
                        }
                    }
                    if constexpr (NT > 4) {
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            const uint16_t* xp = xcol[t] + k0 + i * CH + b * 64;
                            xa[0][t] = live[t] ? ld_nc16(xp) : make_uint4(0, 0, 0, 0);
                            xb[0][t] = live[t] ? ld_nc16(xp + 8) : make_uint4(0, 0, 0, 0);
                        }
                    }
                    const int bi = NT <= 4 ? b : 0;
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const unsigned xw[8] = {xa[bi][t].x, xa[bi][t].y, xa[bi][t].z, xa[bi][t].w,
                                                xb[bi][t].x, xb[bi][t].y, xb[bi][t].z, xb[bi][t].w};
#pragma unroll
                        for (int s = 0; s < 4; ++s) mma(acc[mt][t], a0[s], a1[s], a2[s], a3[s], xw[2 * s], xw[2 * s + 1]);
                    }
                }
            }
            __syncthreads();
        }
#endif
        // (dependents were started at the top: see the trigger before the wait)

        // ---- the item's epilogue: its slice's sums to the workspace, the last slice of the tile adds them in order
        const int mat = NM == 1 ? mi : wm;
        const int64_t rows = a.rows[mat];
        bool final_block = true;
        if (ks > 1) {
            float* const gpart = a.partial + (int64_t) grp * ks * kRows * a.part_rows;
            int32_t* const gtick = a.tickets + (int64_t) grp * a.tiles;
            float* part = gpart + (int64_t) slice * kRows * a.part_rows + a.row_off[mat];
#pragma unroll
            for (int mt = 0; mt < MW; ++mt)
#pragma unroll
                for (int t = 0; t < NT; ++t)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = t * 8 + 2 * c + (j & 1);
                        const int64_t r = row0 + (rw * MW + mt) * 16 + g + 8 * (j >> 1);
                        if (col < T && r < rows) part[col * a.part_rows + r] = acc[mt][t][j];
                    }
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) last = atomicAdd(gtick + tile, 1) == ks - 1;
            __syncthreads();
            final_block = last;
            if (final_block) {
                __threadfence();
                const float* base = gpart + a.row_off[mat];
                // slice by slice, every element's load of a slice issued together (each element still sums its
                // slices in order from 0)
#pragma unroll
                for (int mt = 0; mt < MW; ++mt)
#pragma unroll
                    for (int t = 0; t < NT; ++t)
#pragma unroll
                        for (int j = 0; j < 4; ++j) acc[mt][t][j] = 0.0f;
                for (int k = 0; k < ks; ++k) {
                    const float* bk = base + (int64_t) k * kRows * a.part_rows;
#pragma unroll
                    for (int mt = 0; mt < MW; ++mt)
#pragma unroll
                        for (int t = 0; t < NT; ++t)
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int col = t * 8 + 2 * c + (j & 1);
                                const int64_t r = row0 + (rw * MW + mt) * 16 + g + 8 * (j >> 1);
                                if (col < T && r < rows) acc[mt][t][j] += __ldcg(bk + (int64_t) col * a.part_rows + r);
                            }
                }
                if (threadIdx.x == 0) gtick[tile] = 0;
            }
        }
        if (!final_block) continue;
        if constexpr (NM == 2) {
            // SwiGLU: the up warps hand their rows to the gate warps
            const float su = a.scale[1] ? *a.scale[1] : 1.0f, sg = a.scale[0] ? *a.scale[0] : 1.0f;
            if (wm == 1)
#pragma unroll
                for (int mt = 0; mt < MW; ++mt)
#pragma unroll
                    for (int t = 0; t < NT; ++t)
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int col = t * 8 + 2 * c + (j & 1);
                            const int rl = (rw * MW + mt) * 16 + g + 8 * (j >> 1);
                            if (col < T) xchg[rl * kRows + col] = acc[mt][t][j] * su;
                        }
            __syncthreads();
            if (wm == 0)
#pragma unroll
                for (int mt = 0; mt < MW; ++mt)
#pragma unroll
                    for (int t = 0; t < NT; ++t)
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int col = t * 8 + 2 * c + (j & 1);
                            const int rl = (rw * MW + mt) * 16 + g + 8 * (j >> 1);
                            if (col >= T || row0 + rl >= rows) continue;
                            const float gv = acc[mt][t][j] * sg, uv = xchg[rl * kRows + col];
                            const float hv = gv / (1.0f + expf(-gv)) * uv;
                            const int64_t cg = c0 + col;
                            if (a.y[0]) a.y[0][cg * a.ld_y[0] + row0 + rl] = hv;
                            if (a.act_out) a.act_out[cg * rows + row0 + rl] = __bfloat16_as_ushort(__float2bfloat16_rn(hv));
                        }
            __syncthreads();   // xchg is free for the next item
        } else {
            const float sc = a.scale[mat] ? *a.scale[mat] : 1.0f;
            float* y = a.y[mat];
            const int64_t ld = a.ld_y[mat];
#pragma unroll
            for (int mt = 0; mt < MW; ++mt)
#pragma unroll
                for (int t = 0; t < NT; ++t)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = t * 8 + 2 * c + (j & 1);
                        const int64_t r = row0 + (rw * MW + mt) * 16 + g + 8 * (j >> 1);
                        if (col >= T || r >= rows) continue;
                        const float v = acc[mt][t][j] * sc;
                        const int64_t cg = c0 + col;
                        if (a.epi == (int) Epilogue::AddBf16) {
                            uint16_t* d16 = a.y16[mat] + cg * ld + r;
                            // the product rounded as Store leaves it (no fma into the add), then one add, one rounding
                            *d16 = __bfloat16_as_ushort(__float2bfloat16_rn(
                                __fadd_rn(__bfloat162float(__ushort_as_bfloat16(*d16)), __fmul_rn(acc[mt][t][j], sc))));
                            continue;
                        }
                        float* dst = y + cg * ld + r;
                        if (a.epi == (int) Epilogue::Add) *dst += v;
                        else *dst = v;
                    }
        }
    }
    cp_wait<0>();
}

/// A kernel instantiation as the host dispatch sees it.
struct Kernel {
    void (*fn)(Args) = nullptr;
    int threads = 0, smem = 0, rs = 0, ch = 0, nm = 1;
};

#if defined(__HIP_PLATFORM_AMD__)
const Kernel& nvfp4_f16(int nt);
const Kernel& nvfp4_swiglu_f16(int nt);
const Kernel& nvfp4_f32(int nt);
const Kernel& nvfp4_f16_splitk(int nt);
const Kernel& nvfp4_f32_splitk(int nt);
const Kernel& nvfp4_f16_splitk_norm(int nt);
const Kernel& nvfp4_f32_splitk_norm(int nt);

template <class T>
__device__ __forceinline__ const T __attribute__((address_space(1)))* as_gptr(const T* p) {
    return (const T __attribute__((address_space(1)))*) p;
}
template <class T>
__device__ __forceinline__ T __attribute__((address_space(1)))* as_gptr(T* p) {
    return (T __attribute__((address_space(1)))*) p;
}
__device__ __forceinline__ const uint8_t __attribute__((address_space(1)))*
make_uniform_gptr(const uint8_t* p) {
    const uint64_t u = reinterpret_cast<uintptr_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane((uint32_t) u);
    const uint32_t hi = __builtin_amdgcn_readfirstlane((uint32_t) (u >> 32));
    return (const uint8_t __attribute__((address_space(1)))*) (((uint64_t) hi << 32) | (uint64_t) lo);
}
__device__ __forceinline__ void wgemm_store_f32_agent(float* p, float v) {
    __hip_atomic_store(as_gptr(reinterpret_cast<uint32_t*>(p)), __float_as_uint(v),
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ float wgemm_load_f32_agent(const float* p) {
    return __uint_as_float(__hip_atomic_load(as_gptr(reinterpret_cast<const uint32_t*>(p)),
                                             __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
}
__device__ __forceinline__ uint64_t wgemm_load_u64_agent(const uint64_t* p) {
    return __hip_atomic_load(as_gptr(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ _Float16 __attribute__((ext_vector_type(8)))
e2m1x8_f16x8_scaled_hip(unsigned w, _Float16 sc_h) {
    using f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
    using fp16x2_t = _Float16 __attribute__((ext_vector_type(2)));
    const fp16x2_t sc2 = {sc_h, sc_h};
    auto nib4 = [](unsigned nibs) -> unsigned {
        const unsigned mag = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, nibs & 0x07070707u);
        return mag | ((nibs & 0x08080808u) << 4);
    };
    const unsigned lo_hi = nib4(w);
    const unsigned hi_hi = nib4(w >> 4);
    const unsigned sel[4] = {0x040c000cu, 0x050c010cu, 0x060c020cu, 0x070c030cu};
    uint32_t out[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned p16 = __builtin_amdgcn_perm(hi_hi, lo_hi, sel[i]);
        const fp16x2_t prod = __builtin_bit_cast(fp16x2_t, p16) * sc2;
        out[i] = __builtin_bit_cast(uint32_t, prod);
    }
    return __builtin_bit_cast(f16x8_t, out);
}

__device__ __forceinline__ _Float16 __attribute__((ext_vector_type(8)))
bf16x8_to_f16x8_hip(uint32_t __attribute__((__vector_size__(16))) raw) {
    using f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
    uint32_t h_out[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t pair = raw[q];
        float f0 = __uint_as_float(pair << 16);
        float f1 = __uint_as_float(pair & 0xFFFF0000u);
        f0 = fminf(fmaxf(f0, -65504.0f), 65504.0f);
        f1 = fminf(fmaxf(f1, -65504.0f), 65504.0f);
        const __half2 h2 = __floats2half2_rn(f0, f1);
        h_out[q] = __builtin_bit_cast(uint32_t, h2);
    }
    return __builtin_bit_cast(f16x8_t, h_out);
}

__device__ __forceinline__ _Float16 __attribute__((ext_vector_type(8)))
f32x8_to_f16x8_hip(float __attribute__((__vector_size__(16))) lo,
                   float __attribute__((__vector_size__(16))) hi) {
    using f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
    auto c = [](float v) { return fminf(fmaxf(v, -65504.0f), 65504.0f); };
    uint32_t h_out[4];
    h_out[0] = __builtin_bit_cast(uint32_t, __floats2half2_rn(c(lo[0]), c(lo[1])));
    h_out[1] = __builtin_bit_cast(uint32_t, __floats2half2_rn(c(lo[2]), c(lo[3])));
    h_out[2] = __builtin_bit_cast(uint32_t, __floats2half2_rn(c(hi[0]), c(hi[1])));
    h_out[3] = __builtin_bit_cast(uint32_t, __floats2half2_rn(c(hi[2]), c(hi[3])));
    return __builtin_bit_cast(f16x8_t, h_out);
}

// Wave B6: Zero-LDS-Weight, Native-SADDR, 1-Barrier NVFP4 WMMA kernel for gfx1201, with optional zero-ginv
// SCOPE_AGENT split-K (for 144-tile O & DN -> 576 CTAs = 9.0 exact waves!) and fused RMS-norm + FP16 pack epilogue.
// RS=16, 128 threads (4 warps):
//   NM=1: 4 warps split K by 4 -> 1 single 2 KB (NT=1) LDS warp-reduce at end of K.
//   NM=2: warps 0,1 = gate K-split-2, warps 2,3 = up K-split-2 -> 1 single 2 KB LDS reduce + SwiGLU.
// ACT_MODE: 0 = BF16 uint16_t*, 1 = FP16 uint16_t*, 2 = FP32 float* (inlined pack_f16).
template <int RS, int NM, int NT, int ACT_MODE = 0, bool SPLIT_K = false, bool FUSE_NORM = false>
__global__ void __launch_bounds__(128, (NT == 1 ? 6 : (NT == 2 ? 4 : 2)))
wgemm_nvfp4_rs16_k4_hip_kernel(const Args a) {
    static_assert(RS == 16 && (NM == 1 || NM == 2), "wgemm_nvfp4_rs16_k4_hip_kernel expects RS == 16, NM in {1, 2}");
    static_assert(!FUSE_NORM || (NM == 1 && NT == 1), "FUSE_NORM requires NM == 1 and NT == 1");
    using f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
    using f32x8_t = float __attribute__((ext_vector_type(8)));
    using u32x4_v = uint32_t __attribute__((__vector_size__(16)));
    using f32x4_v = float __attribute__((__vector_size__(16)));
    constexpr int kKW = (NM == 1) ? 4 : 2;
    constexpr int kCols = NT * 8;
    constexpr int kGrps = (NT > 2) ? 2 : 1;
    constexpr int kHalfOut = (NT == 1) ? 1 : 2;
    constexpr int kActElemBytes = (ACT_MODE == 2) ? 4 : 2;
    constexpr bool kDeferF32Cvt = (ACT_MODE == 2 && NT == 1);

    // Only static LDS in the entire kernel: 2 KB (NT=1), 4 KB (NT=2), 8 KB (NT=4) for final warp-reduce.
    __shared__ __align__(16) float s_red[4][kCols][16];
    __shared__ int sh_last;
    __shared__ int sh_norm_last;

    const int item = (int) blockIdx.x;
    const int tile = __builtin_amdgcn_readfirstlane(SPLIT_K ? (item / a.ks) : item);
    const int slice = __builtin_amdgcn_readfirstlane(SPLIT_K ? (item - tile * a.ks) : 0);
    if (tile >= a.tiles) return;

    const int tid = threadIdx.x;
    const int warp = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int l16 = lane & 15, hi = lane >> 4;
    const int wm = (NM == 1) ? 0 : (warp >> 1);
    const int kw = (NM == 1) ? warp : (warp & 1);

    int mi = 0;
    if constexpr (NM == 1) {
        if (a.n > 1 && tile >= a.tile0[1]) mi = 1;
        if (a.n > 2 && tile >= a.tile0[2]) mi = 2;
    }
    const int64_t rows = (NM == 1) ? ((mi == 0) ? a.rows[0] : (mi == 1 ? a.rows[1] : a.rows[2])) : a.rows[0];
    const int tile0_mi = (NM == 1) ? ((mi == 0) ? a.tile0[0] : (mi == 1 ? a.tile0[1] : a.tile0[2])) : a.tile0[0];
    const uint8_t* const w_base =
        (NM == 1) ? ((mi == 0) ? a.w[0] : (mi == 1 ? a.w[1] : a.w[2])) : ((wm == 0) ? a.w[0] : a.w[1]);
    const uint8_t* const s_base =
        (NM == 1) ? ((mi == 0) ? a.sp[0] : (mi == 1 ? a.sp[1] : a.sp[2])) : ((wm == 0) ? a.sp[0] : a.sp[1]);

    const int64_t row0 = (int64_t) (tile - tile0_mi) * 16;
    const int K_i = __builtin_amdgcn_readfirstlane((int) a.K);
    const int T_i = __builtin_amdgcn_readfirstlane(a.T);
    const int total_kb = K_i >> 6;
    const int row_bytes = K_i >> 1;
    const int kb_begin = SPLIT_K ? (slice * a.cps) : 0;
    const int kb_end = SPLIT_K ? min(total_kb, kb_begin + a.cps) : total_kb;
    const int kb0 = kb_begin + kw;

    const int l_row = (int) min((int64_t) l16, (rows - 1) - row0);
    // Constant 32-bit per-lane VGPR offsets + uniform SGPR bases -> native gfx1201 SADDR, zero v_add_co in K-loop!
    const uint32_t w_voff = (uint32_t) l_row * (uint32_t) row_bytes + (uint32_t) hi * 16u;
    const uint32_t s_voff = (uint32_t) ((((int) row0) & 16) + l_row) * 16u;
    const uint8_t __attribute__((address_space(1)))* w_sbase =
        make_uniform_gptr(w_base + row0 * (int64_t) row_bytes + (int64_t) kb0 * 32);
    const uint8_t __attribute__((address_space(1)))* s_sbase =
        make_uniform_gptr(s_base + ((row0 >> 7) * (int64_t) total_kb + (int64_t) kb0) * 512 + ((row0 & 127) >> 5) * 4);

    // Stage first weight + scale block before PDL wait (weights are constant).
    u32x4_v w_cur = u32x4_v{0u, 0u, 0u, 0u};
    uint32_t s_cur = 0u;
    if (kb0 < kb_end) {
        w_cur = *reinterpret_cast<const u32x4_v __attribute__((address_space(1)))*>(w_sbase + w_voff);
        s_cur = *reinterpret_cast<const uint32_t __attribute__((address_space(1)))*>(s_sbase + s_voff);
    }

    pdl_wait();
    pdl_launch_dependents();

    const uint8_t __attribute__((address_space(1)))* act_sbase =
        make_uniform_gptr(reinterpret_cast<const uint8_t*>(a.act) + (int64_t) kb0 * (64 * kActElemBytes));
    uint32_t act_voff[kGrps];
#pragma unroll
    for (int cg = 0; cg < kGrps; ++cg) {
        const int a_col = cg * 16 + l16;
        const int t_act = (a_col < T_i) ? a_col : 0;
        act_voff[cg] = (uint32_t) ((int64_t) t_act * K_i + hi * 8) * (uint32_t) kActElemBytes;
    }

    f32x8_t wC[kGrps];
#pragma unroll
    for (int cg = 0; cg < kGrps; ++cg) wC[cg] = f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto run_kb_body = [&](const u32x4_v& w_in, uint32_t s_in,
                           const u32x4_v (&act_raw)[kGrps][4], const f16x8_t (&act_f32_h)[kGrps][4],
                           const f32x4_v (&act_lo)[kGrps][4], const f32x4_v (&act_hi)[kGrps][4]) {
        const uint32_t send0 = hi ? w_in[0] : w_in[1];
        const uint32_t send1 = hi ? w_in[2] : w_in[3];
        const uint32_t recv0 = __shfl_xor_sync(0xffffffffu, send0, 16);
        const uint32_t recv1 = __shfl_xor_sync(0xffffffffu, send1, 16);

        const auto sf01 = __builtin_amdgcn_cvt_pk_f32_fp8(s_in, false);
        const auto sf23 = __builtin_amdgcn_cvt_pk_f32_fp8(s_in, true);
        const _Float16 sh[4] = {
            static_cast<_Float16>(sf01[0]), static_cast<_Float16>(sf01[1]),
            static_cast<_Float16>(sf23[0]), static_cast<_Float16>(sf23[1])
        };

#pragma unroll
        for (int step = 0; step < 4; ++step) {
            const uint32_t ww = (step == 0) ? (hi ? recv0 : w_in[0]) :
                                (step == 1) ? (hi ? recv1 : w_in[2]) :
                                (step == 2) ? (hi ? w_in[1] : recv0) :
                                              (hi ? w_in[3] : recv1);
            const f16x8_t wB = e2m1x8_f16x8_scaled_hip(ww, sh[step]);
#pragma unroll
            for (int cg = 0; cg < kGrps; ++cg) {
                f16x8_t wA;
                if constexpr (ACT_MODE == 1) {
                    wA = __builtin_bit_cast(f16x8_t, act_raw[cg][step]);
                } else if constexpr (ACT_MODE == 0) {
                    wA = bf16x8_to_f16x8_hip(act_raw[cg][step]);
                } else if constexpr (kDeferF32Cvt) {
                    wA = f32x8_to_f16x8_hip(act_lo[cg][step], act_hi[cg][step]);
                } else {
                    wA = act_f32_h[cg][step];
                }
                wC[cg] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wA, wB, wC[cg]);
            }
        }
    };

    auto load_kb_act = [&](const uint8_t __attribute__((address_space(1)))* abase,
                           u32x4_v (&act_raw)[kGrps][4], f16x8_t (&act_f32_h)[kGrps][4],
                           f32x4_v (&act_lo)[kGrps][4], f32x4_v (&act_hi)[kGrps][4]) {
        if constexpr (ACT_MODE == 2) {
#pragma unroll
            for (int cg = 0; cg < kGrps; ++cg) {
#pragma unroll
                for (int step = 0; step < 4; ++step) {
                    const uint32_t off = act_voff[cg] + (uint32_t) (step * 64);
                    const f32x4_v lo = *reinterpret_cast<const f32x4_v __attribute__((address_space(1)))*>(abase + off);
                    const f32x4_v hi4 = *reinterpret_cast<const f32x4_v __attribute__((address_space(1)))*>(abase + off + 16);
                    if constexpr (kDeferF32Cvt) {
                        act_lo[cg][step] = lo;
                        act_hi[cg][step] = hi4;
                    } else {
                        act_f32_h[cg][step] = f32x8_to_f16x8_hip(lo, hi4);
                    }
                }
            }
        } else {
#pragma unroll
            for (int cg = 0; cg < kGrps; ++cg) {
#pragma unroll
                for (int step = 0; step < 4; ++step) {
                    act_raw[cg][step] = *reinterpret_cast<const u32x4_v __attribute__((address_space(1)))*>(
                        abase + act_voff[cg] + (uint32_t) (step * 32));
                }
            }
        }
    };

    if (kb0 < kb_end) {
        int kb = kb0;
        // Branchless steady-state loop: uniform SGPR bases step in SALU (zero v_add_co!), w_nxt/s_nxt stay 100%
        // in flight across all 4 dequant + v_wmma steps (and f32->f16 conversion for ACT_MODE==2, NT==1).
#pragma clang loop unroll(disable)
        for (; kb + kKW < kb_end; kb += kKW) {
            u32x4_v act_raw[kGrps][4];
            f16x8_t act_f32_h[kGrps][4];
            f32x4_v act_lo[kGrps][4], act_hi[kGrps][4];
            load_kb_act(act_sbase, act_raw, act_f32_h, act_lo, act_hi);
            __builtin_amdgcn_sched_barrier(0);
            w_sbase += (size_t) kKW * 32;
            s_sbase += (size_t) kKW * 512;
            act_sbase += (size_t) kKW * (64 * kActElemBytes);
            const u32x4_v w_nxt = *reinterpret_cast<const u32x4_v __attribute__((address_space(1)))*>(w_sbase + w_voff);
            const uint32_t s_nxt = *reinterpret_cast<const uint32_t __attribute__((address_space(1)))*>(s_sbase + s_voff);
            __builtin_amdgcn_sched_barrier(0);
            run_kb_body(w_cur, s_cur, act_raw, act_f32_h, act_lo, act_hi);
            __builtin_amdgcn_sched_barrier(0);
            w_cur = w_nxt;
            s_cur = s_nxt;
        }
        // Final peeled iteration (no next prefetch).
        u32x4_v act_raw[kGrps][4];
        f16x8_t act_f32_h[kGrps][4];
        f32x4_v act_lo[kGrps][4], act_hi[kGrps][4];
        load_kb_act(act_sbase, act_raw, act_f32_h, act_lo, act_hi);
        __builtin_amdgcn_sched_barrier(0);
        run_kb_body(w_cur, s_cur, act_raw, act_f32_h, act_lo, act_hi);
    }

    // Single end-of-K warp-reduce via 2 KB (NT=1) / 4 KB (NT=2) / 8 KB (NT=4) LDS.
    if (hi < kHalfOut) {
#pragma unroll
        for (int cg = 0; cg < kGrps; ++cg) {
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int col = cg * 16 + hi * 8 + q;
                s_red[warp][col][l16] = wC[cg][q];
            }
        }
    }
    lds_barrier();

    const int r_l = tid & 15;
    const int c0 = tid >> 4;   // 0..7
    const int64_t r = row0 + r_l;

    if constexpr (NM == 2) {
        if (r >= rows) return;
        const float sg = a.scale[0] ? *as_gptr(a.scale[0]) : 1.0f;
        const float su = a.scale[1] ? *as_gptr(a.scale[1]) : 1.0f;
        auto y0 = as_gptr(a.y[0]);
        const int64_t ld0 = a.ld_y[0];
        auto act_out = as_gptr(a.act_out);
#pragma unroll
        for (int cb = 0; cb < NT; ++cb) {
            const int col = cb * 8 + c0;
            if (col >= T_i) continue;
            const float g_sum = s_red[0][col][r_l] + s_red[1][col][r_l];
            const float u_sum = s_red[2][col][r_l] + s_red[3][col][r_l];
            const float gv = g_sum * sg;
            const float uv = u_sum * su;
            const float hv = gv / (1.0f + expf(-gv)) * uv;
            if (a.y[0]) y0[(int64_t) col * ld0 + r] = hv;
            if (a.act_out) {
                if constexpr (ACT_MODE == 1) {
                    const float hc = fminf(fmaxf(hv, -65504.0f), 65504.0f);
                    act_out[(int64_t) col * rows + r] = __half_as_ushort(__float2half_rn(hc));
                } else {
                    act_out[(int64_t) col * rows + r] = __bfloat16_as_ushort(__float2bfloat16_rn(hv));
                }
            }
        }
        return;
    }

    const float* sc_p = (mi == 0) ? a.scale[0] : (mi == 1 ? a.scale[1] : a.scale[2]);
    const float sc = sc_p ? *as_gptr(sc_p) : 1.0f;
    float* y_p = (mi == 0) ? a.y[0] : (mi == 1 ? a.y[1] : a.y[2]);
    uint16_t* y16_p = (mi == 0) ? a.y16[0] : (mi == 1 ? a.y16[1] : a.y16[2]);
    const int64_t ld = (mi == 0) ? a.ld_y[0] : (mi == 1 ? a.ld_y[1] : a.ld_y[2]);
    const int64_t row_off_m = (mi == 0) ? a.row_off[0] : (mi == 1 ? a.row_off[1] : a.row_off[2]);
    auto y_g = as_gptr(y_p);
    auto y16_g = as_gptr(y16_p);
    const int epi_v = a.epi;

    if constexpr (SPLIT_K) {
        float my_sq = 0.0f;
        if (a.ks > 1) {
            float* part_s = a.partial + (int64_t) slice * kRows * a.part_rows + row_off_m;
#pragma unroll
            for (int cb = 0; cb < NT; ++cb) {
                const int col = cb * 8 + c0;
                if (col < T_i && r < rows) {
                    const float sum = ((s_red[0][col][r_l] + s_red[1][col][r_l]) + s_red[2][col][r_l]) + s_red[3][col][r_l];
                    wgemm_store_f32_agent(part_s + (int64_t) col * a.part_rows + r, sum);
                }
            }
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
            asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
            __threadfence();
#endif
            lds_barrier();
            if (tid == 0) {
                sh_last = (__hip_atomic_fetch_add(as_gptr(a.tickets + tile), 1, __ATOMIC_ACQ_REL,
                                                  __HIP_MEMORY_SCOPE_AGENT) == a.ks - 1);
            }
            lds_barrier();
            if (!sh_last) return;
            if (tid == 0) *as_gptr(a.tickets + tile) = 0;

            const float* part_base = a.partial + row_off_m;
#pragma unroll
            for (int cb = 0; cb < NT; ++cb) {
                const int col = cb * 8 + c0;
                if (col >= T_i || r >= rows) continue;
                float sum = 0.0f;
                const float* pcol = part_base + (int64_t) col * a.part_rows + r;
                for (int s = 0; s < a.ks; ++s) {
                    sum += wgemm_load_f32_agent(pcol + (int64_t) s * kRows * a.part_rows);
                }
                if constexpr (FUSE_NORM) {
                    const float yv = *as_gptr(y_p + (int64_t) col * ld + r) + sum * sc;
                    wgemm_store_f32_agent(y_p + (int64_t) col * ld + r, yv);
                    my_sq = yv * yv;
                } else if (epi_v == (int) Epilogue::AddBf16) {
                    auto d16 = y16_g + (int64_t) col * ld + r;
                    *d16 = __bfloat16_as_ushort(__float2bfloat16_rn(
                        __fadd_rn(__bfloat162float(__ushort_as_bfloat16(*d16)), __fmul_rn(sum, sc))));
                } else {
                    const float v = sum * sc;
                    auto dst = y_g + (int64_t) col * ld + r;
                    if (epi_v == (int) Epilogue::Add) *dst += v;
                    else *dst = v;
                }
            }
        } else {
#pragma unroll
            for (int cb = 0; cb < NT; ++cb) {
                const int col = cb * 8 + c0;
                if (col >= T_i || r >= rows) continue;
                const float sum = ((s_red[0][col][r_l] + s_red[1][col][r_l]) + s_red[2][col][r_l]) + s_red[3][col][r_l];
                if constexpr (FUSE_NORM) {
                    const float yv = *as_gptr(y_p + (int64_t) col * ld + r) + sum * sc;
                    wgemm_store_f32_agent(y_p + (int64_t) col * ld + r, yv);
                    my_sq = yv * yv;
                } else if (epi_v == (int) Epilogue::AddBf16) {
                    auto d16 = y16_g + (int64_t) col * ld + r;
                    *d16 = __bfloat16_as_ushort(__float2bfloat16_rn(
                        __fadd_rn(__bfloat162float(__ushort_as_bfloat16(*d16)), __fmul_rn(sum, sc))));
                } else {
                    const float v = sum * sc;
                    auto dst = y_g + (int64_t) col * ld + r;
                    if (epi_v == (int) Epilogue::Add) *dst += v;
                    else *dst = v;
                }
            }
        }

        if constexpr (FUSE_NORM) {
            // Each tile's 16 threads per column c0 form a contiguous half-warp -> 4-step shuffle sum-of-squares!
            float sq = my_sq;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if (r_l == 0 && c0 < T_i) {
                wgemm_store_f32_agent(a.norm_ss + (int64_t) tile * 8 + c0, sq);
            }
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
            asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
            __threadfence();
#endif
            lds_barrier();
            if (tid == 0) {
                sh_norm_last = (__hip_atomic_fetch_add(as_gptr(a.norm_done), 1, __ATOMIC_ACQ_REL,
                                                       __HIP_MEMORY_SCOPE_AGENT) == a.tiles - 1);
            }
            lds_barrier();
            if (!sh_norm_last) return;
            if (tid == 0) *as_gptr(a.norm_done) = 0;

            // Last arriving tile reduces tile partial sum-of-squares in exact order and packs FP16 norm_act_out!
            float ss_tot = 0.0f;
            if (c0 < T_i) {
                for (int tl = r_l; tl < a.tiles; tl += 16) {
                    ss_tot += wgemm_load_f32_agent(a.norm_ss + (int64_t) tl * 8 + c0);
                }
            }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) ss_tot += __shfl_xor_sync(0xffffffffu, ss_tot, o);
            if (r_l == 0 && c0 < T_i) {
                s_red[0][0][c0] = rsqrtf(ss_tot / (float) rows + a.norm_eps);
            }
            lds_barrier();

            const int n4 = (int) (rows >> 2);
            using f32x4_v = float __attribute__((__vector_size__(16)));
            using u32x2_v = uint32_t __attribute__((__vector_size__(8)));
            auto clamp_h = [](float v) { return fminf(fmaxf(v, -65504.0f), 65504.0f); };
            for (int i4 = tid; i4 < n4; i4 += 128) {
                const int c = i4 * 4;
                const f32x4_v w4 = *as_gptr(reinterpret_cast<const f32x4_v*>(a.norm_w + c));
                for (int col = 0; col < T_i; ++col) {
                    const float inv_c = s_red[0][0][col];
                    const float* xr = y_p + (int64_t) col * ld + c;
                    const uint64_t x01 = wgemm_load_u64_agent(reinterpret_cast<const uint64_t*>(xr));
                    const uint64_t x23 = wgemm_load_u64_agent(reinterpret_cast<const uint64_t*>(xr + 2));
                    const float x0 = __uint_as_float((uint32_t) x01);
                    const float x1 = __uint_as_float((uint32_t) (x01 >> 32));
                    const float x2 = __uint_as_float((uint32_t) x23);
                    const float x3 = __uint_as_float((uint32_t) (x23 >> 32));
                    const __half2 h01 = __floats2half2_rn(clamp_h(x0 * inv_c * w4[0]), clamp_h(x1 * inv_c * w4[1]));
                    const __half2 h23 = __floats2half2_rn(clamp_h(x2 * inv_c * w4[2]), clamp_h(x3 * inv_c * w4[3]));
                    uint32_t* out_h2 = reinterpret_cast<uint32_t*>(a.norm_act_out + (int64_t) col * rows);
                    *as_gptr(reinterpret_cast<u32x2_v*>(out_h2 + i4 * 2)) =
                        u32x2_v{__builtin_bit_cast(uint32_t, h01), __builtin_bit_cast(uint32_t, h23)};
                }
            }
        }
        return;
    }

    if (r >= rows) return;
#pragma unroll
    for (int cb = 0; cb < NT; ++cb) {
        const int col = cb * 8 + c0;
        if (col >= T_i) continue;
        const float sum = ((s_red[0][col][r_l] + s_red[1][col][r_l]) + s_red[2][col][r_l]) + s_red[3][col][r_l];
        if (epi_v == (int) Epilogue::AddBf16) {
            auto d16 = y16_g + (int64_t) col * ld + r;
            *d16 = __bfloat16_as_ushort(__float2bfloat16_rn(
                __fadd_rn(__bfloat162float(__ushort_as_bfloat16(*d16)), __fmul_rn(sum, sc))));
            continue;
        }
        const float v = sum * sc;
        auto dst = y_g + (int64_t) col * ld + r;
        if (epi_v == (int) Epilogue::Add) *dst += v;
        else *dst = v;
    }
}
#endif

}  // namespace basalt::kernels::wgemm::detail
