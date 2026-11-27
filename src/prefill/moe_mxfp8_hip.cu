// src/prefill/moe_mxfp8_hip.cu - Native RDNA4 (gfx1201) OCP FP8 WMMA implementation of prefill::mxfp8.
// Reads block_mxfp8 weights (4 UE8M0 scales + 128 E4M3 codes = 132 bytes) in place and computes grouped
// MoE GEMM / fused softcapped SwiGLU via __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12.
#include "basalt/prefill/moe_mxfp8.hpp"

#include "basalt/log.hpp"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace basalt::prefill::mxfp8 {
namespace {

using fp16x2_t = _Float16 __attribute__((ext_vector_type(2)));
using f32x8_t = float __attribute__((ext_vector_type(8)));
using i32x2_t = int __attribute__((ext_vector_type(2)));
using u32x4_a4 = uint32_t __attribute__((ext_vector_type(4), aligned(4)));

constexpr int kBT = 128;          // tokens per CTA
constexpr int kBR = 128;          // weight rows per CTA (64 gate + 64 up when SWIGLU)
constexpr int kBK = 128;          // K per stage (= 1 block_mxfp8 = 4 sub-blocks of 32)
constexpr int kThreads = 256;     // 8 wave32s
constexpr int kBlockBytes = 132;  // sizeof(block_mxfp8): 4 UE8M0 + 128 E4M3

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill mxfp8 hip: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

size_t scale_off(int64_t rows, int64_t cols) {
    return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15;
}

__device__ __forceinline__ void lds_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait 0xffff" ::: "memory");
#else
    __syncthreads();
#endif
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

__device__ __forceinline__ float fast_sigmoid(float x) {
    return __builtin_amdgcn_rcpf(1.0f + __expf(-x));
}

__device__ __forceinline__ float ue8m0_f32(uint32_t u) {
    const uint32_t bits = (u == 0xFFu) ? 0u : ((u == 0u) ? 0x00400000u : (u << 23));
    return __builtin_bit_cast(float, bits);
}

__device__ __forceinline__ uint16_t f32_to_fp16_clamped(float a) {
    a = fminf(fmaxf(a, -65504.0f), 65504.0f);
    return __builtin_bit_cast(uint16_t, static_cast<_Float16>(a));
}

// Conflict-free 8-byte XOR swizzle for 128-byte LDS rows.
__device__ __forceinline__ int swz16_b8(int row, int k8) {
    return (k8 ^ (row & 15)) << 3;
}

__device__ __forceinline__ i32x2_t load_lds_fp8x8(
        const uint8_t* row_ptr, int row, int sb, int k16_in_sb, int hi_l) {
    const int k8 = (sb << 2) | (k16_in_sb << 1) | hi_l;
    const uint2 u = *reinterpret_cast<const uint2*>(row_ptr + swz16_b8(row, k8));
    return i32x2_t{static_cast<int>(u.x), static_cast<int>(u.y)};
}

// ---------------------------------------------------------------------------------------- planning & quantizer

__global__ void plan_blocks_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ blk_off) {
    __shared__ int32_t bs[1024];
    const int j = (int) threadIdx.x;
    const int cnt = j < n ? bounds[j + 1] - bounds[j] : 0;
    bs[j] = (cnt + kBT - 1) / kBT;
    __syncthreads();
    for (int o = 1; o < (int) blockDim.x; o <<= 1) {
        const int32_t v = j >= o ? bs[j - o] : 0;
        __syncthreads();
        bs[j] += v;
        __syncthreads();
    }
    if (j < n) blk_off[j + 1] = bs[j];
    if (j == 0) blk_off[0] = 0;
}

// One wave32 processes 128 contiguous elements (4 MXFP8 32-element sub-blocks): 4 elements per lane.
template <typename T>
__global__ void quantize_mxfp8_kernel(const T* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                      uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
    const int gpr = (int) (cols >> 7);
    const int64_t r = (int64_t) blockIdx.x;
    const int g = (int) blockIdx.y * ((int) blockDim.x >> 5) + ((int) threadIdx.x >> 5);
    if (r >= rows || g >= gpr) return;
    const int lane = (int) threadIdx.x & 31;
    const int col = (g << 7) + (lane << 2);

    float4 v;
    if constexpr (sizeof(T) == 4) {
        v = *reinterpret_cast<const float4*>(x + r * ld + col);
    } else {
        const uint2 raw = *reinterpret_cast<const uint2*>(x + r * ld + col);
        const fp16x2_t h0 = __builtin_bit_cast(fp16x2_t, raw.x);
        const fp16x2_t h1 = __builtin_bit_cast(fp16x2_t, raw.y);
        v = make_float4(static_cast<float>(h0[0]), static_cast<float>(h0[1]),
                        static_cast<float>(h1[0]), static_cast<float>(h1[1]));
    }

    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));

    uint8_t sb = 0u;
    float inv = 0.0f;
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __builtin_bit_cast(uint32_t, ratio);
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        if (e < -127) e = -127;
        if (e > 127) e = 127;
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __builtin_bit_cast(float, 0x7F000000u)
                       : __builtin_bit_cast(float, (uint32_t) (254 - sb) << 23);
    }

    // Clamp explicitly before __nv_cvt_float2_to_fp8x2 to avoid ROCm 7.2 fast-path saturation bug.
    auto clamp_f8 = [](float val) -> float { return fminf(fmaxf(val, -448.0f), 448.0f); };
    const uint16_t p0 = (uint16_t) __nv_cvt_float2_to_fp8x2(
        make_float2(clamp_f8(v.x * inv), clamp_f8(v.y * inv)), __NV_SATFINITE, __NV_E4M3);
    const uint16_t p1 = (uint16_t) __nv_cvt_float2_to_fp8x2(
        make_float2(clamp_f8(v.z * inv), clamp_f8(v.w * inv)), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint32_t*>(codes + r * cols + col) = (uint32_t) p0 | ((uint32_t) p1 << 16);

    const uint32_t s0 = __shfl_sync(0xffffffffu, (uint32_t) sb, 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, (uint32_t) sb, 8);
    const uint32_t s2 = __shfl_sync(0xffffffffu, (uint32_t) sb, 16);
    const uint32_t s3 = __shfl_sync(0xffffffffu, (uint32_t) sb, 24);
    if (lane == 0) {
        *reinterpret_cast<uint32_t*>(scales + r * (cols >> 5) + (g << 2)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// ---------------------------------------------------------------------------------------- GEMM

struct GemmArgs {
    const uint8_t* base;
    size_t stride, w_off;
    const uint8_t* a_codes;
    const uint8_t* a_scales;
    const int32_t *bounds, *blk_off, *ids, *dst_ids;
    float* dst;
    uint16_t* dst_f16;
    int64_t ld_dst;
    int n, w_cols, half;
    float gate_softcap, up_softcap;
};

template <bool SWIGLU>
__device__ __forceinline__ int b_row(int rb, int sr, int half) {
    return SWIGLU ? (sr < 64 ? rb * 64 + sr : half + rb * 64 + (sr - 64)) : rb * kBR + sr;
}

template <bool SWIGLU>
__device__ __forceinline__ int b_tile_row(int wn, int ni) {
    if constexpr (SWIGLU) {
        return (ni < 2) ? (wn * 32 + ni * 16) : (64 + wn * 32 + (ni - 2) * 16);
    } else {
        return wn * 64 + ni * 16;
    }
}

template <bool GATHER, bool SWIGLU>
__global__ void __launch_bounds__(kThreads, 1) gemm_kernel(const GemmArgs a) {
    union SmemMxfp8 {
        struct {
            uint8_t sA_codes[kBT][kBK];
            uint8_t sB_codes[kBR][kBK];
            uint32_t sA_scales[kBT];
            uint32_t sB_scales[kBR];
        } k;
        uint16_t sEpi16[kBT][kBR];
        float sEpi32[64][kBR];
    };
    static_assert(sizeof(SmemMxfp8) == 33792, "SmemMxfp8 size");
    __shared__ __align__(16) SmemMxfp8 sm;
    __shared__ int32_t tok_s[kBT];

    const int by = (int) blockIdx.y;
    if (by >= a.blk_off[a.n]) return;

    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] <= by) lo = mid; else hi = mid;
    }
    const int j = lo;
    const int tp = by - a.blk_off[j];
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kBT;
    if (first >= cnt) return;

    const int valid_rows = min(kBT, cnt - first);
    const int rb = (int) blockIdx.x;
    const int nkt = a.w_cols / kBK;
    const size_t row_bytes = (size_t) nkt * kBlockBytes;
    const uint8_t* w_src = a.base + (size_t) j * a.stride + a.w_off;
    const int brow0 = a.bounds[j] + first;
    const int tid = (int) threadIdx.x;

    if constexpr (GATHER) {
        if (tid < kBT) {
            tok_s[tid] = (tid < valid_rows) ? a.ids[brow0 + tid] : -1;
        }
        lds_barrier();
    }

    const int r_base = tid >> 3;
    const int k16_g = tid & 7;
    const int sc0 = swz16_b8(r_base, k16_g * 2 + 0);
    const int sc1 = swz16_b8(r_base, k16_g * 2 + 1);

    const uint8_t* ap[4];
    const uint8_t* bp[4];
#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int r = r_base + iter * 32;
        const bool r_ok = r < valid_rows;
        const int src_row = r_ok ? (GATHER ? tok_s[r] : (brow0 + r)) : -1;
        ap[iter] = (r_ok && src_row >= 0)
            ? (a.a_codes + (size_t) src_row * (size_t) a.w_cols + (size_t) (k16_g << 4))
            : nullptr;
        const int wr = b_row<SWIGLU>(rb, r, a.half);
        bp[iter] = w_src + (size_t) wr * row_bytes + (size_t) (k16_g << 4);
    }

    const uint8_t* sa_ptr = nullptr;
    const uint8_t* sb_ptr = nullptr;
    if (tid < kBT) {
        const bool r_ok = tid < valid_rows;
        const int src_row = r_ok ? (GATHER ? tok_s[tid] : (brow0 + tid)) : -1;
        if (r_ok && src_row >= 0) {
            sa_ptr = a.a_scales + (size_t) src_row * (size_t) (a.w_cols >> 5);
        }
        const int wr = b_row<SWIGLU>(rb, tid, a.half);
        sb_ptr = w_src + (size_t) wr * row_bytes;
    }

    auto load_global = [&](int kt, uint4 (&pa)[4], u32x4_a4 (&pb)[4], uint32_t& psa, uint32_t& psb) {
        const size_t a_off = (size_t) kt * kBK;
        const size_t b_off = (size_t) kt * kBlockBytes;
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            pa[iter] = ap[iter] ? *reinterpret_cast<const uint4*>(ap[iter] + a_off) : make_uint4(0u, 0u, 0u, 0u);
            pb[iter] = *reinterpret_cast<const u32x4_a4*>(bp[iter] + b_off + 4);
        }
        psa = sa_ptr ? *reinterpret_cast<const uint32_t*>(sa_ptr + (size_t) kt * 4) : 0xFFFFFFFFu;
        psb = sb_ptr ? *reinterpret_cast<const uint32_t*>(sb_ptr + b_off) : 0xFFFFFFFFu;
    };

    auto stage_to_lds = [&](const uint4 (&pa)[4], const u32x4_a4 (&pb)[4], uint32_t psa, uint32_t psb) {
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int r = r_base + iter * 32;
            *reinterpret_cast<uint2*>(&sm.k.sA_codes[r][sc0]) = make_uint2(pa[iter].x, pa[iter].y);
            *reinterpret_cast<uint2*>(&sm.k.sA_codes[r][sc1]) = make_uint2(pa[iter].z, pa[iter].w);
            *reinterpret_cast<uint2*>(&sm.k.sB_codes[r][sc0]) = make_uint2(pb[iter][0], pb[iter][1]);
            *reinterpret_cast<uint2*>(&sm.k.sB_codes[r][sc1]) = make_uint2(pb[iter][2], pb[iter][3]);
        }
        if (tid < kBT) {
            sm.k.sA_scales[tid] = psa;
            sm.k.sB_scales[tid] = psb;
        }
    };

    if (nkt > 0) {
        uint4 pa0[4];
        u32x4_a4 pb0[4];
        uint32_t psa0, psb0;
        load_global(0, pa0, pb0, psa0, psb0);
        stage_to_lds(pa0, pb0, psa0, psb0);
        lds_barrier();
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi_l = lane >> 4;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const bool has_m0 = __builtin_amdgcn_readfirstlane(wm * 32 < valid_rows) != 0;

    const int rA0 = wm * 32 + l16;
    const int rA1 = rA0 + 16;
    const int rB0 = b_tile_row<SWIGLU>(wn, 0) + l16;
    const int rB1 = b_tile_row<SWIGLU>(wn, 1) + l16;
    const int rB2 = b_tile_row<SWIGLU>(wn, 2) + l16;
    const int rB3 = b_tile_row<SWIGLU>(wn, 3) + l16;
    const int sfa_base0 = wm * 32 + hi_l * 8;
    const int sfa_base1 = wm * 32 + 16 + hi_l * 8;

    f32x8_t acc[2][4] = {};

#pragma unroll 1
    for (int kt = 0; kt < nkt; ++kt) {
        const bool has_next = __builtin_amdgcn_readfirstlane((kt + 1) < nkt) != 0;
        uint4 pa_n[4];
        u32x4_a4 pb_n[4];
        uint32_t psa_n, psb_n;
        if (has_next) {
            load_global(kt + 1, pa_n, pb_n, psa_n, psb_n);
            __builtin_amdgcn_sched_barrier(0);
        }

        if (has_m0) {
            uint32_t sfa[2][8];
            *reinterpret_cast<uint4*>(&sfa[0][0]) = *reinterpret_cast<const uint4*>(&sm.k.sA_scales[sfa_base0]);
            *reinterpret_cast<uint4*>(&sfa[0][4]) = *reinterpret_cast<const uint4*>(&sm.k.sA_scales[sfa_base0 + 4]);
            *reinterpret_cast<uint4*>(&sfa[1][0]) = *reinterpret_cast<const uint4*>(&sm.k.sA_scales[sfa_base1]);
            *reinterpret_cast<uint4*>(&sfa[1][4]) = *reinterpret_cast<const uint4*>(&sm.k.sA_scales[sfa_base1 + 4]);

            uint32_t sfb[4];
            sfb[0] = sm.k.sB_scales[rB0];
            sfb[1] = sm.k.sB_scales[rB1];
            sfb[2] = sm.k.sB_scales[rB2];
            sfb[3] = sm.k.sB_scales[rB3];

            const int rBs[4] = {rB0, rB1, rB2, rB3};

#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const i32x2_t a0_0 = load_lds_fp8x8(sm.k.sA_codes[rA0], rA0, sb, 0, hi_l);
                const i32x2_t a0_1 = load_lds_fp8x8(sm.k.sA_codes[rA0], rA0, sb, 1, hi_l);
                const i32x2_t a1_0 = load_lds_fp8x8(sm.k.sA_codes[rA1], rA1, sb, 0, hi_l);
                const i32x2_t a1_1 = load_lds_fp8x8(sm.k.sA_codes[rA1], rA1, sb, 1, hi_l);

#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int rb_row = rBs[ni];
                    const i32x2_t b0 = load_lds_fp8x8(sm.k.sB_codes[rb_row], rb_row, sb, 0, hi_l);
                    const i32x2_t b1 = load_lds_fp8x8(sm.k.sB_codes[rb_row], rb_row, sb, 1, hi_l);

                    f32x8_t sub_c0 = {};
                    f32x8_t sub_c1 = {};
                    sub_c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0_0, b0, sub_c0);
                    sub_c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1_0, b0, sub_c1);
                    sub_c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0_1, b1, sub_c0);
                    sub_c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1_1, b1, sub_c1);

                    const float sb_w = ue8m0_f32((sfb[ni] >> (sb * 8)) & 0xFFu);
                    if (sb_w != 0.0f) {
#pragma unroll
                        for (int q = 0; q < 8; ++q) {
                            const float sa0 = ue8m0_f32((sfa[0][q] >> (sb * 8)) & 0xFFu);
                            const float s0 = sa0 * sb_w;
                            if (s0 != 0.0f) acc[0][ni][q] = fmaf(sub_c0[q], s0, acc[0][ni][q]);
                            const float sa1 = ue8m0_f32((sfa[1][q] >> (sb * 8)) & 0xFFu);
                            const float s1 = sa1 * sb_w;
                            if (s1 != 0.0f) acc[1][ni][q] = fmaf(sub_c1[q], s1, acc[1][ni][q]);
                        }
                    }
                }
            }
        }

        if (has_next) {
            lds_barrier();
            stage_to_lds(pa_n, pb_n, psa_n, psb_n);
            lds_barrier();
        }
    }

    lds_barrier();

    constexpr int kOutCols = SWIGLU ? 64 : 128;
    const int col0 = rb * kOutCols;

    auto eval_out = [&](int mi, int ni, int q) -> float {
        if constexpr (SWIGLU) {
            const float g = acc[mi][ni][q];
            const float u = acc[mi][ni + 2][q];
            const float gv = (a.gate_softcap > 0.0f)
                ? (a.gate_softcap * fast_tanhf(g * (1.0f / a.gate_softcap)))
                : g;
            const float uv = (a.up_softcap > 0.0f)
                ? (a.up_softcap * fast_tanhf(u * (1.0f / a.up_softcap)))
                : u;
            return (gv * fast_sigmoid(g)) * uv;
        } else {
            return acc[mi][ni][q];
        }
    };

    if (a.dst_f16 != nullptr) {
        if (has_m0) {
            constexpr int kOutTiles = SWIGLU ? 2 : 4;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int rm = wm * 32 + mi * 16 + hi_l * 8 + q;
                    if (rm < valid_rows) {
#pragma unroll
                        for (int ni = 0; ni < kOutTiles; ++ni) {
                            const int col_loc = wn * (SWIGLU ? 32 : 64) + ni * 16 + l16;
                            sm.sEpi16[rm][col_loc] = f32_to_fp16_clamped(eval_out(mi, ni, q));
                        }
                    }
                }
            }
        }
        lds_barrier();

        const bool vec16_ok = __builtin_amdgcn_readfirstlane(
            ((a.ld_dst & 7) == 0) && ((reinterpret_cast<uintptr_t>(a.dst_f16 + col0) & 15u) == 0u)) != 0;
        if (vec16_ok) {
            const int c8 = (tid & (SWIGLU ? 7 : 15)) * 8;
            const int r0 = tid >> (SWIGLU ? 3 : 4);
            const int step = SWIGLU ? 32 : 16;
            for (int r = r0; r < valid_rows; r += step) {
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + r] : (int64_t) (brow0 + r);
                *reinterpret_cast<uint4*>(a.dst_f16 + out_row * a.ld_dst + col0 + c8) =
                    *reinterpret_cast<const uint4*>(&sm.sEpi16[r][c8]);
            }
        } else {
            for (int i = tid; i < valid_rows * kOutCols; i += kThreads) {
                const int r = i / kOutCols;
                const int c = i - r * kOutCols;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + r] : (int64_t) (brow0 + r);
                a.dst_f16[out_row * a.ld_dst + col0 + c] = sm.sEpi16[r][c];
            }
        }
        return;
    }

    const bool vec16_ok = __builtin_amdgcn_readfirstlane(
        ((a.ld_dst & 3) == 0) && ((reinterpret_cast<uintptr_t>(a.dst + col0) & 15u) == 0u)) != 0;
    const int n_passes = valid_rows > 64 ? 2 : 1;
    for (int pass = 0; pass < n_passes; ++pass) {
        const int row_off = pass * 64;
        const int pass_rows = min(64, valid_rows - row_off);
        if ((wm >> 1) == pass && has_m0) {
            constexpr int kOutTiles = SWIGLU ? 2 : 4;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int r_loc = (wm & 1) * 32 + mi * 16 + hi_l * 8 + q;
                    if (r_loc < pass_rows) {
#pragma unroll
                        for (int ni = 0; ni < kOutTiles; ++ni) {
                            const int col_loc = wn * (SWIGLU ? 32 : 64) + ni * 16 + l16;
                            sm.sEpi32[r_loc][col_loc] = eval_out(mi, ni, q);
                        }
                    }
                }
            }
        }
        lds_barrier();

        if (vec16_ok) {
            const int c4 = (tid & (SWIGLU ? 15 : 31)) * 4;
            const int r0 = tid >> (SWIGLU ? 4 : 5);
            const int step = SWIGLU ? 16 : 8;
            for (int r = r0; r < pass_rows; r += step) {
                const int64_t out_row =
                    a.dst_ids ? (int64_t) a.dst_ids[brow0 + row_off + r] : (int64_t) (brow0 + row_off + r);
                *reinterpret_cast<float4*>(a.dst + out_row * a.ld_dst + col0 + c4) =
                    *reinterpret_cast<const float4*>(&sm.sEpi32[r][c4]);
            }
        } else {
            for (int i = tid; i < pass_rows * kOutCols; i += kThreads) {
                const int r = i / kOutCols;
                const int c = i - r * kOutCols;
                const int64_t out_row =
                    a.dst_ids ? (int64_t) a.dst_ids[brow0 + row_off + r] : (int64_t) (brow0 + row_off + r);
                a.dst[out_row * a.ld_dst + col0 + c] = sm.sEpi32[r][c];
            }
        }
        if (pass + 1 < n_passes) lds_barrier();
    }
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    return scale_off(rows, cols) + (size_t) rows * (size_t) (cols >> 5);
}

void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    if (n <= 0 || n > 1024) {
        basalt::log::error("basalt", "prefill mxfp8 hip: plan_blocks n=%d", n);
        std::exit(1);
    }
    int p2 = 1;
    while (p2 < n) p2 <<= 1;
    plan_blocks_kernel<<<1, p2, 0, static_cast<cudaStream_t>(stream)>>>(bounds, n, blk_off);
    ck("plan_blocks");
}

void quantize_tokens(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols <= 0 || cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8 hip: quantize_tokens cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<float><<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        x, rows, cols, ld, codes, codes + scale_off(rows, cols));
    ck("quantize_tokens");
}

void quantize_f16(const uint16_t* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols <= 0 || cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8 hip: quantize_f16 cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<uint16_t><<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        x, rows, cols, ld, codes, codes + scale_off(rows, cols));
    ck("quantize_f16");
}

void run(const Product& p, void* stream) {
    if (p.blocks <= 0 || p.n <= 0) return;
    if (p.w_rows <= 0 || p.w_cols <= 0 || p.w_rows % kBR != 0 || p.w_cols % kBK != 0 || p.n > 1024) {
        basalt::log::error("basalt", "prefill mxfp8 hip: bad shape [%lld x %lld] n=%d",
                           (long long) p.w_rows, (long long) p.w_cols, p.n);
        std::exit(1);
    }
    GemmArgs a{};
    a.base = p.base;
    a.stride = p.stride;
    a.w_off = p.w_off;
    a.a_codes = static_cast<const uint8_t*>(p.act);
    a.a_scales = a.a_codes + scale_off(p.act_rows, p.w_cols);
    a.bounds = p.bounds;
    a.blk_off = p.blk_off;
    a.ids = p.ids;
    a.dst_ids = p.dst_ids;
    a.dst = p.dst;
    a.dst_f16 = p.dst_f16;
    a.ld_dst = p.ld_dst;
    a.n = p.n;
    a.w_cols = (int) p.w_cols;
    a.half = (int) (p.w_rows / 2);
    a.gate_softcap = p.gate_softcap;
    a.up_softcap = p.up_softcap;
    const dim3 grid((unsigned) (p.w_rows / kBR), (unsigned) p.blocks);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (p.ids && p.swiglu)       gemm_kernel<true, true><<<grid, kThreads, 0, s>>>(a);
    else if (!p.ids && p.swiglu) gemm_kernel<false, true><<<grid, kThreads, 0, s>>>(a);
    else if (p.ids && !p.swiglu) gemm_kernel<true, false><<<grid, kThreads, 0, s>>>(a);
    else                         gemm_kernel<false, false><<<grid, kThreads, 0, s>>>(a);
    ck("run");
}

}  // namespace basalt::prefill::mxfp8
