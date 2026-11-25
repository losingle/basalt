// src/prefill/moe_fp4_hip.cu - Native RDNA4 (gfx1201) FP16 WMMA fused NVFP4 MoE prefill path.
// Converts token activations to FP16 once, then runs fused gate/up + tail-scaled softcapped SwiGLU and
// NVFP4 down projections by decoding 16-value NVFP4 sub-blocks bitwise-exact into FP16 inside XOR-swizzled LDS
// via v_perm_b32 + v_pk_mul_f16 and computing 16x16x16 FP16 WMMA tiles with FP32 accumulation.
#include "basalt/prefill/moe_fp4.hpp"

#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <type_traits>

namespace basalt::prefill::fp4 {
namespace {

using fp16x2_t = _Float16 __attribute__((ext_vector_type(2)));
using fp16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using f32x8_t = float __attribute__((ext_vector_type(8)));
using i32x2_t = int __attribute__((ext_vector_type(2)));

constexpr int kNvfp4BlockBytes = 36;   // block_nvfp4: 4-byte UE4M3 scale + 32-byte E2M1 codes (4-byte aligned)

__device__ __forceinline__ void lds_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait 0xffff" ::: "memory");
#else
    __syncthreads();
#endif
}

struct EmptyLut {};
struct ActiveLut { uint2 lut[128]; };
template <typename SmemT, bool UseLut>
struct SmemWithLut {
    SmemT sm;
    [[no_unique_address]] std::conditional_t<UseLut, ActiveLut, EmptyLut> lut_box;
};

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill fp4 hip: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// Branchless exact UE4M3 -> IEEE FP16 bit pattern (bit7 ignored; 0 and 0x7F map to 0).
__device__ __forceinline__ uint16_t ue4m3_to_fp16(uint32_t x) {
    const uint32_t v = x & 0x7Fu;
    const uint32_t norm = (v + 64u) << 7;
    const uint32_t sub_hi = __builtin_amdgcn_perm(0x23222120u, 0x1E1C1800u, v & 7u) & 0xFFu;
    const uint32_t val = (v < 8u) ? (sub_hi << 8) : norm;
    return static_cast<uint16_t>((v == 0x7Fu) ? 0u : val);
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

// Branchless inline tanh avoiding libm bloat and small-|x| cancellation (< 1 ULP everywhere).
__device__ __forceinline__ float fast_tanhf(float x) {
    const float ax = fabsf(x);
    const float x2 = x * x;
    const float t_small = x * fmaf(-x2, fmaf(-x2, 2.0f / 15.0f, 1.0f / 3.0f), 1.0f);
    const float xc = fminf(ax, 9.0f);
    const float e = __expf(-2.0f * xc);
    const float t_large = copysignf((1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e), x);
    return (ax < 0.125f) ? t_small : t_large;
}

struct RawSubblock {
    uint32_t sc4;
    uint2 q;
};

__device__ __forceinline__ RawSubblock load_raw_subblock(const uint8_t* blk, int sb) {
    const uint32_t sc4 = *reinterpret_cast<const uint32_t*>(blk);
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(blk + 4 + 8 * sb);
    return RawSubblock{sc4, make_uint2(qp[0], qp[1])};
}

__device__ __forceinline__ RawSubblock load_raw_subblock_soa(
        const uint8_t* qs_row, const uint8_t* d_row, int kb, int sb) {
    const uint32_t sc4 = *reinterpret_cast<const uint32_t*>(d_row + (size_t) kb * 4);
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(qs_row + (size_t) kb * 32 + 8 * sb);
    return RawSubblock{sc4, make_uint2(qp[0], qp[1])};
}

// 4-byte-aligned 2x uint32 vector so gfx1201 emits a single global_load_b64 without UB on 4B/8B-aligned d rows.
using u32x2_a4 = uint32_t __attribute__((ext_vector_type(2), aligned(4)));

// Coalesced 8-kb (32B/row) SoA scale cache across the 4 adjacent lanes (sb_w = 0..3) sharing one weight row.
// Reloaded once every 8 K-blocks via SADDR global_load_b64, then broadcast per kb via ds_bpermute_b32 (__shfl).
struct SoaDPack8 {
    u32x2_a4 v;

    __device__ __forceinline__ static SoaDPack8 zero() { return {{0u, 0u}}; }

    __device__ __forceinline__ static SoaDPack8 load_fast(const uint8_t* d_base, uint32_t doff) {
        return {*reinterpret_cast<const u32x2_a4*>(d_base + doff)};
    }

    __device__ __forceinline__ static SoaDPack8 load_tail(
            const uint8_t* d_base, uint32_t doff, int kb_base, int n_kb, int sb_w) {
        const int idx0 = kb_base + sb_w * 2;
        u32x2_a4 r = {0u, 0u};
        if (idx0 < n_kb) r[0] = *reinterpret_cast<const uint32_t*>(d_base + doff);
        if (idx0 + 1 < n_kb) r[1] = *reinterpret_cast<const uint32_t*>(d_base + (doff + 4u));
        return {r};
    }

    __device__ __forceinline__ uint32_t get(int kb, int lane) const {
        const int off = __builtin_amdgcn_readfirstlane(kb & 7);
        const uint32_t w = (off & 1) ? v[1] : v[0];
        return __shfl(w, (lane & ~3) | (off >> 1));
    }
};

// Bitwise-exact dequantization of 16 NVFP4 values (sub-block sb of block_nvfp4) into 16 contiguous FP16 values.
__device__ __forceinline__ void decode_raw_to_fp16(const RawSubblock& r, int sb, uint4& out0, uint4& out1) {
    const uint32_t sc16 = ue4m3_to_fp16((r.sc4 >> (sb << 3)) & 0xFFu);
    const fp16x2_t sc2 = __builtin_bit_cast(fp16x2_t, sc16 | (sc16 << 16));
    const uint32_t q0 = r.q.x, q1 = r.q.y;

    auto dec4 = [&](uint32_t nibs, uint32_t& o01, uint32_t& o23) {
        // High bytes of positive IEEE FP16 E2M1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6}; low byte is always 0x00.
        const uint32_t mag = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, nibs & 0x07070707u);
        const uint32_t hi = mag | ((nibs & 0x08080808u) << 4);
        const uint32_t p01 = __builtin_amdgcn_perm(0u, hi, 0x010c000cu);
        const uint32_t p23 = __builtin_amdgcn_perm(0u, hi, 0x030c020cu);
        o01 = __builtin_bit_cast(uint32_t, __builtin_bit_cast(fp16x2_t, p01) * sc2);
        o23 = __builtin_bit_cast(uint32_t, __builtin_bit_cast(fp16x2_t, p23) * sc2);
    };

    dec4(q0, out0.x, out0.y);
    dec4(q1, out0.z, out0.w);
    dec4(q0 >> 4, out1.x, out1.y);
    dec4(q1 >> 4, out1.z, out1.w);
}

// XOR swizzle for 64-element row of 16-bit values (8-element = 16-byte chunks).
__device__ __forceinline__ int swz8(int row, int k_chunk8) {
    return (k_chunk8 ^ (row & 7)) << 3;
}

__global__ void __launch_bounds__(1024) hip_plan_blocks128_kernel(
        const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ blk_off) {
    __shared__ int32_t wsum[32];
    const int j = (int) threadIdx.x;
    const int warp = j >> 5, lane = j & 31;
    const int cnt = j < n ? (bounds[j + 1] - bounds[j]) : 0;
    const int32_t val = (cnt + 127) >> 7;
    int32_t inc = val;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int32_t t = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += t;
    }
    if (lane == 31) wsum[warp] = inc;
    lds_barrier();
    int32_t prefix = (lane < warp) ? wsum[lane] : 0;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) prefix += __shfl_xor_sync(0xffffffffu, prefix, o);
    if (j < n) blk_off[j + 1] = prefix + inc;
    if (j == 0) blk_off[0] = 0;
}

__global__ void __launch_bounds__(256) f32_to_fp16_kernel(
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

template <bool Soa>
__global__ void __launch_bounds__(256, 2) nvfp4_moe_gu_swiglu_fp16_kernel(
        const uint8_t* __restrict__ base, size_t stride, size_t up_off, size_t tail_off,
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
    const int gu_row = (E >> 6) * kNvfp4BlockBytes;

    f32x8_t g00 = {}, g01 = {}, g10 = {}, g11 = {};
    f32x8_t u00 = {}, u01 = {}, u10 = {}, u11 = {};

    const int rr = tid >> 2, sb = tid & 3;
    const int c0 = sb * 2, c1 = sb * 2 + 1;
    const int sc0 = swz8(rr, c0), sc1 = swz8(rr, c1);
    const bool r0_ok = rr < valid_rows;
    const bool r1_ok = (rr + 64) < valid_rows;
    const bool n_ok = (n0 + rr) < F;
    const int tok0 = r0_ok ? (tok ? tok[row_base + rr] : (row_base + rr)) : 0;
    const int tok1 = r1_ok ? (tok ? tok[row_base + rr + 64] : (row_base + rr + 64)) : 0;
    const uint16_t* x_ptr0 = x_fp16 + (size_t) tok0 * E;
    const uint16_t* x_ptr1 = x_fp16 + (size_t) tok1 * E;
    const uint8_t* g_row_ptr = blob + (size_t) (n0 + rr) * gu_row;
    const uint8_t* u_row_ptr = g_row_ptr + up_off;
    const size_t qs_mat_bytes = (size_t) F * (size_t) (E >> 1);
    const uint8_t* g_qs_row = blob + (size_t) (n0 + rr) * (size_t) (E >> 1);
    const uint8_t* g_d_row = blob + qs_mat_bytes + (size_t) (n0 + rr) * (size_t) (E >> 4);
    const uint8_t* u_qs_row = g_qs_row + up_off;
    const uint8_t* u_d_row = g_d_row + up_off;
    const int n_kb = E >> 6;
    const int rA0 = wm * 32 + l16, rA1 = rA0 + 16;
    const int rW0 = wn * 32 + l16, rW1 = rW0 + 16;

    auto load_g = [&](int kb) -> RawSubblock {
        if constexpr (Soa) return load_raw_subblock_soa(g_qs_row, g_d_row, kb, sb);
        else return load_raw_subblock(g_row_ptr + (size_t) kb * kNvfp4BlockBytes, sb);
    };
    auto load_u = [&](int kb) -> RawSubblock {
        if constexpr (Soa) return load_raw_subblock_soa(u_qs_row, u_d_row, kb, sb);
        else return load_raw_subblock(u_row_ptr + (size_t) kb * kNvfp4BlockBytes, sb);
    };

    RawSubblock rg = n_ok ? load_g(0) : RawSubblock{0u, make_uint2(0u, 0u)};
    RawSubblock ru = n_ok ? load_u(0) : RawSubblock{0u, make_uint2(0u, 0u)};

    auto stage_tile = [&](int k0) {
        if (r0_ok) {
            *reinterpret_cast<uint4*>(&sA[rr][sc0]) = *reinterpret_cast<const uint4*>(x_ptr0 + k0 + c0 * 8);
            *reinterpret_cast<uint4*>(&sA[rr][sc1]) = *reinterpret_cast<const uint4*>(x_ptr0 + k0 + c1 * 8);
        } else {
            *reinterpret_cast<uint4*>(&sA[rr][sc0]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sA[rr][sc1]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (r1_ok) {
            *reinterpret_cast<uint4*>(&sA[rr + 64][sc0]) = *reinterpret_cast<const uint4*>(x_ptr1 + k0 + c0 * 8);
            *reinterpret_cast<uint4*>(&sA[rr + 64][sc1]) = *reinterpret_cast<const uint4*>(x_ptr1 + k0 + c1 * 8);
        } else {
            *reinterpret_cast<uint4*>(&sA[rr + 64][sc0]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sA[rr + 64][sc1]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (n_ok) {
            uint4 o0, o1;
            decode_raw_to_fp16(rg, sb, o0, o1);
            *reinterpret_cast<uint4*>(&sG[rr][sc0]) = o0;
            *reinterpret_cast<uint4*>(&sG[rr][sc1]) = o1;
            decode_raw_to_fp16(ru, sb, o0, o1);
            *reinterpret_cast<uint4*>(&sU[rr][sc0]) = o0;
            *reinterpret_cast<uint4*>(&sU[rr][sc1]) = o1;
        } else {
            *reinterpret_cast<uint4*>(&sG[rr][sc0]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sG[rr][sc1]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sU[rr][sc0]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sU[rr][sc1]) = make_uint4(0u, 0u, 0u, 0u);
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

#pragma unroll 1
    for (int kb = 0; kb < n_kb; ++kb) {
        stage_tile(kb << 6);
        __syncthreads();
        if (kb + 1 < n_kb && n_ok) {
            const int nkb = kb + 1;
            rg = load_g(nkb);
            ru = load_u(nkb);
        }
        run_wmma();
        __syncthreads();
    }

    const float* tp = reinterpret_cast<const float*>(blob + tail_off);
    const float sg = tp[0], su = tp[1], sd = tp[2];
    const float inv_gc = (gate_softcap > 0.0f) ? (1.0f / gate_softcap) : 0.0f;
    const float inv_uc = (up_softcap > 0.0f) ? (1.0f / up_softcap) : 0.0f;
    const int gn0 = n0 + wn * 32 + l16, gn1 = gn0 + 16;
    auto swiglu_inline = [&](float g_raw, float u_raw) -> uint16_t {
        const float g = g_raw * sg;
        const float u = u_raw * su;
        float hv;
        if (gate_softcap > 0.0f) {
            hv = (gate_softcap * fast_tanhf(g * inv_gc)) * (1.0f / (1.0f + __expf(-g))) *
                 (up_softcap * fast_tanhf(u * inv_uc)) * sd;
        } else {
            hv = g / (1.0f + __expf(-g)) * u * sd;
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

template <bool Soa>
__global__ void __launch_bounds__(256, 2) nvfp4_moe_down_fp16_kernel(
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
    const int d_row = (F >> 6) * kNvfp4BlockBytes;

    f32x8_t c00 = {}, c01 = {}, c10 = {}, c11 = {};
    f32x8_t c20 = {}, c21 = {}, c30 = {}, c31 = {};

    const int rr = tid >> 2, sb = tid & 3;
    const int c0 = sb * 2, c1 = sb * 2 + 1;
    const int sc0 = swz8(rr, c0), sc1 = swz8(rr, c1);
    const bool r0_ok = rr < valid_rows;
    const bool r1_ok = (rr + 64) < valid_rows;
    const bool n0_ok = (n0 + rr) < E;
    const bool n1_ok = (n0 + rr + 64) < E;
    const uint16_t* h_ptr0 = h_fp16 + (size_t) (row_base + rr) * F;
    const uint16_t* h_ptr1 = h_fp16 + (size_t) (row_base + rr + 64) * F;
    const uint8_t* w_ptr0 = w_down_base + (size_t) (n0 + rr) * d_row;
    const uint8_t* w_ptr1 = w_down_base + (size_t) (n0 + rr + 64) * d_row;
    const size_t qs_mat_bytes = (size_t) E * (size_t) (F >> 1);
    const uint8_t* w0_qs = w_down_base + (size_t) (n0 + rr) * (size_t) (F >> 1);
    const uint8_t* w0_d = w_down_base + qs_mat_bytes + (size_t) (n0 + rr) * (size_t) (F >> 4);
    const uint8_t* w1_qs = w_down_base + (size_t) (n0 + rr + 64) * (size_t) (F >> 1);
    const uint8_t* w1_d = w_down_base + qs_mat_bytes + (size_t) (n0 + rr + 64) * (size_t) (F >> 4);
    const int n_kb = F >> 6;
    const int rA0 = wm * 64 + l16, rA1 = rA0 + 16, rA2 = rA0 + 32, rA3 = rA0 + 48;
    const int rW0 = wn * 32 + l16, rW1 = rW0 + 16;

    auto load_w0 = [&](int kb) -> RawSubblock {
        if constexpr (Soa) return load_raw_subblock_soa(w0_qs, w0_d, kb, sb);
        else return load_raw_subblock(w_ptr0 + (size_t) kb * kNvfp4BlockBytes, sb);
    };
    auto load_w1 = [&](int kb) -> RawSubblock {
        if constexpr (Soa) return load_raw_subblock_soa(w1_qs, w1_d, kb, sb);
        else return load_raw_subblock(w_ptr1 + (size_t) kb * kNvfp4BlockBytes, sb);
    };

    RawSubblock rw0 = n0_ok ? load_w0(0) : RawSubblock{0u, make_uint2(0u, 0u)};
    RawSubblock rw1 = n1_ok ? load_w1(0) : RawSubblock{0u, make_uint2(0u, 0u)};

    auto stage_tile = [&](int k0) {
        if (r0_ok) {
            *reinterpret_cast<uint4*>(&sA[rr][sc0]) = *reinterpret_cast<const uint4*>(h_ptr0 + k0 + c0 * 8);
            *reinterpret_cast<uint4*>(&sA[rr][sc1]) = *reinterpret_cast<const uint4*>(h_ptr0 + k0 + c1 * 8);
        } else {
            *reinterpret_cast<uint4*>(&sA[rr][sc0]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sA[rr][sc1]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (r1_ok) {
            *reinterpret_cast<uint4*>(&sA[rr + 64][sc0]) = *reinterpret_cast<const uint4*>(h_ptr1 + k0 + c0 * 8);
            *reinterpret_cast<uint4*>(&sA[rr + 64][sc1]) = *reinterpret_cast<const uint4*>(h_ptr1 + k0 + c1 * 8);
        } else {
            *reinterpret_cast<uint4*>(&sA[rr + 64][sc0]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sA[rr + 64][sc1]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (n0_ok) {
            uint4 o0, o1;
            decode_raw_to_fp16(rw0, sb, o0, o1);
            *reinterpret_cast<uint4*>(&sW[rr][sc0]) = o0;
            *reinterpret_cast<uint4*>(&sW[rr][sc1]) = o1;
        } else {
            *reinterpret_cast<uint4*>(&sW[rr][sc0]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sW[rr][sc1]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (n1_ok) {
            uint4 o0, o1;
            decode_raw_to_fp16(rw1, sb, o0, o1);
            *reinterpret_cast<uint4*>(&sW[rr + 64][sc0]) = o0;
            *reinterpret_cast<uint4*>(&sW[rr + 64][sc1]) = o1;
        } else {
            *reinterpret_cast<uint4*>(&sW[rr + 64][sc0]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sW[rr + 64][sc1]) = make_uint4(0u, 0u, 0u, 0u);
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

#pragma unroll 1
    for (int kb = 0; kb < n_kb; ++kb) {
        stage_tile(kb << 6);
        __syncthreads();
        if (kb + 1 < n_kb) {
            const int nkb = kb + 1;
            if (n0_ok) rw0 = load_w0(nkb);
            if (n1_ok) rw1 = load_w1(nkb);
        }
        run_wmma();
        __syncthreads();
    }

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

// 8-byte conflict-free XOR swizzle over 64-byte rows (chunks k8 = 0..7) for FP8 WMMA LDS tiles.
__device__ __forceinline__ int swz8_b8(int row, int k8) {
    return ((k8 ^ ((row >> 1) & 7)) << 3);
}

__device__ __forceinline__ i32x2_t load_lds_fp8x8_swz(const uint8_t* row_ptr, int row, int sb, int hi_l) {
    const uint2 u = *reinterpret_cast<const uint2*>(row_ptr + swz8_b8(row, sb * 2 + hi_l));
    return i32x2_t{static_cast<int>(u.x), static_cast<int>(u.y)};
}

// Decode 16 NVFP4 values (scaled by 0.125 so max |6 * 0.125 * 448| = 336 <= 448) into two 8-byte OCP E4M3 chunks using pure ALU.
__device__ __forceinline__ void decode_raw_to_fp8x16(const RawSubblock& r, int sb, uint2& out0, uint2& out1) {
    const uint32_t v = (r.sc4 >> (sb << 3)) & 0x7Fu;
    const float s = (v == 0x7Fu) ? 0.0f : (__builtin_amdgcn_cvt_pk_f32_fp8(v, false)[0] * 0.125f);
    uint32_t lo = __builtin_amdgcn_cvt_pk_fp8_f32(0.0f, s * 0.5f, 0u, false);
    lo = __builtin_amdgcn_cvt_pk_fp8_f32(s, s * 1.5f, lo, true);
    uint32_t hi = __builtin_amdgcn_cvt_pk_fp8_f32(s * 2.0f, s * 3.0f, 0u, false);
    hi = __builtin_amdgcn_cvt_pk_fp8_f32(s * 4.0f, s * 6.0f, hi, true);
    auto dec4_fp8 = [&](uint32_t nibs) -> uint32_t {
        return __builtin_amdgcn_perm(hi, lo, nibs & 0x07070707u) | ((nibs & 0x08080808u) << 4);
    };
    out0 = make_uint2(dec4_fp8(r.q.x), dec4_fp8(r.q.y));
    out1 = make_uint2(dec4_fp8(r.q.x >> 4), dec4_fp8(r.q.y >> 4));
}

__device__ __forceinline__ void init_fp4_lut_lds(uint2* sLut, int tid) {
    if (tid < 128) {
        const float s = (tid == 127) ? 0.0f : (__builtin_amdgcn_cvt_pk_f32_fp8((uint32_t) tid, false)[0] * 0.125f);
        uint32_t lo = __builtin_amdgcn_cvt_pk_fp8_f32(0.0f, s * 0.5f, 0u, false);
        lo = __builtin_amdgcn_cvt_pk_fp8_f32(s, s * 1.5f, lo, true);
        uint32_t hi = __builtin_amdgcn_cvt_pk_fp8_f32(s * 2.0f, s * 3.0f, 0u, false);
        hi = __builtin_amdgcn_cvt_pk_fp8_f32(s * 4.0f, s * 6.0f, hi, true);
        sLut[tid] = make_uint2(lo, hi);
    }
}

__global__ void __launch_bounds__(128) init_global_fp4_lut_kernel(uint2* __restrict__ g_lut) {
    init_fp4_lut_lds(g_lut, (int) threadIdx.x);
}

const uint2* get_fp4_fp8_lut(cudaStream_t s) {
    int dev = 0;
    ck(cudaGetDevice(&dev), "get_fp4_fp8_lut cudaGetDevice");
    static std::mutex mu;
    static std::array<uint2*, 16> per_dev{};
    if (dev >= 0 && dev < (int) per_dev.size()) {
        uint2* p = __atomic_load_n(&per_dev[(size_t) dev], __ATOMIC_ACQUIRE);
        if (p) return p;
        std::lock_guard<std::mutex> lk(mu);
        if (!per_dev[(size_t) dev]) {
            uint2* d = nullptr;
            ck(cudaMalloc(&d, 128 * sizeof(uint2)), "get_fp4_fp8_lut cudaMalloc");
            init_global_fp4_lut_kernel<<<1, 128, 0, s>>>(d);
            ck(cudaGetLastError(), "init_global_fp4_lut");
            ck(cudaStreamSynchronize(s), "init_global_fp4_lut sync");
            __atomic_store_n(&per_dev[(size_t) dev], d, __ATOMIC_RELEASE);
        }
        return per_dev[(size_t) dev];
    }
    return nullptr;
}

__device__ __forceinline__ void decode_raw_to_fp8x16_from_lut(
        const RawSubblock& r, const uint2& lut, uint2& out0, uint2& out1) {
    auto dec4_fp8 = [&](uint32_t nibs) -> uint32_t {
        return __builtin_amdgcn_perm(lut.y, lut.x, nibs & 0x07070707u) | ((nibs & 0x08080808u) << 4);
    };
    out0 = make_uint2(dec4_fp8(r.q.x), dec4_fp8(r.q.y));
    out1 = make_uint2(dec4_fp8(r.q.x >> 4), dec4_fp8(r.q.y >> 4));
}

__device__ __forceinline__ void decode_raw_to_fp8x16_lut(
        const RawSubblock& r, int sb, const uint2* __restrict__ sLut, uint2& out0, uint2& out1) {
    const uint2 lut = sLut[(r.sc4 >> (sb << 3)) & 0x7Fu];
    decode_raw_to_fp8x16_from_lut(r, lut, out0, out1);
}

__global__ void __launch_bounds__(256) quantize_f32_to_fp8_row_kernel(
        const float* __restrict__ src, uint8_t* __restrict__ dst_q, float* __restrict__ dst_scale, int cols) {
    __shared__ float red[8];
    const int r = (int) blockIdx.x, tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const float* sr = src + (size_t) r * cols;
    float amax = 0.0f;
    for (int c = tid * 4; c < cols; c += 256 * 4) {
        const float4 v = *reinterpret_cast<const float4*>(sr + c);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    if (lane == 0) red[warp] = amax;
    lds_barrier();
    if (tid == 0) {
        float g = 0.0f;
        for (int i = 0; i < 8; ++i) g = fmaxf(g, red[i]);
        red[0] = g;
    }
    lds_barrier();
    const float gmax = red[0];
    const float inv_d = (gmax > 0.0f) ? (448.0f / gmax) : 0.0f;
    if (tid == 0) dst_scale[r] = gmax / 448.0f;
    uint32_t* dr = reinterpret_cast<uint32_t*>(dst_q + (size_t) r * cols);
    for (int c = tid * 4; c < cols; c += 256 * 4) {
        const float4 v = *reinterpret_cast<const float4*>(sr + c);
        const float x0 = fminf(fmaxf(v.x * inv_d, -448.0f), 448.0f);
        const float x1 = fminf(fmaxf(v.y * inv_d, -448.0f), 448.0f);
        const float x2 = fminf(fmaxf(v.z * inv_d, -448.0f), 448.0f);
        const float x3 = fminf(fmaxf(v.w * inv_d, -448.0f), 448.0f);
        uint32_t p = __builtin_amdgcn_cvt_pk_fp8_f32(x0, x1, 0u, false);
        p = __builtin_amdgcn_cvt_pk_fp8_f32(x2, x3, p, true);
        dr[c >> 2] = p;
    }
}

template <bool DoubleBuf, bool Soa>
__global__ void __launch_bounds__(256, DoubleBuf ? 8 : 12) nvfp4_moe_gu_swiglu_fp8_kernel(
        const uint8_t* __restrict__ base, size_t stride, size_t up_off, size_t tail_off,
        int n_expert, int E, int F,
        const int32_t* __restrict__ bounds, const int32_t* __restrict__ blk_off,
        const int32_t* __restrict__ tok, const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_scale,
        const uint2* __restrict__ g_lut, uint8_t* __restrict__ h_fp8, float gate_softcap, float up_softcap) {
    constexpr int BM = 128, BN = 64, BK = 64;
    constexpr int kStages = DoubleBuf ? 2 : 1;
    union SmemGu {
        struct {
            uint8_t sA[kStages][BM][BK];
            uint8_t sG[kStages][BN][BK];
            uint8_t sU[kStages][BN][BK];
        } k;
        struct {
            float sA_d[BM];
            uint8_t sEpi[BM][BN];
        } e;
    };
    static_assert(sizeof(SmemGu) == (DoubleBuf ? 32768 : 16384), "SmemGu LDS budget");
    using SharedGu = SmemWithLut<SmemGu, !DoubleBuf>;
    static_assert(sizeof(SharedGu) == (DoubleBuf ? 32768 : 17408), "SharedGu LDS budget");
    __shared__ __align__(16) SharedGu shared_gu;
    SmemGu& sm = shared_gu.sm;

    const int by = (int) blockIdx.y;
    if (by >= blk_off[n_expert]) return;

    int lo = 0, hi = n_expert;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (blk_off[mid] <= by) lo = mid; else hi = mid;
    }
    const int e = __builtin_amdgcn_readfirstlane(lo);
    const int row_base = bounds[e] + (by - blk_off[e]) * BM;
    const int valid_rows = min(BM, bounds[e + 1] - row_base);
    if (valid_rows <= 0) return;

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int wm = warp >> 1, wn = warp & 1;   // 4 warps M (32 rows), 2 warps N (32 cols)
    const int n0 = (int) blockIdx.x * BN;
    if (n0 >= F) return;
    const uint8_t* blob = base + (size_t) e * stride;
    const int gu_row = (E >> 6) * kNvfp4BlockBytes;
    const int n_kb = E >> 6;
    const bool has_hi_rows = __builtin_amdgcn_readfirstlane(valid_rows > 64) != 0;

    const int ra0 = tid >> 2, ra1 = 64 + ra0, k16 = tid & 3;
    const bool ra0_ok = ra0 < valid_rows, ra1_ok = ra1 < valid_rows;
    const int tk0 = ra0_ok ? (tok ? tok[row_base + ra0] : (row_base + ra0)) : 0;
    const int tk1 = ra1_ok ? (tok ? tok[row_base + ra1] : (row_base + ra1)) : 0;
    const uint8_t* x_ptr0 = x_fp8 + (size_t) tk0 * E + k16 * 16;
    const uint8_t* x_ptr1 = x_fp8 + (size_t) tk1 * E + k16 * 16;
    const int sc_a0_0 = swz8_b8(ra0, k16 * 2 + 0), sc_a0_1 = swz8_b8(ra0, k16 * 2 + 1);

    const int rr_w = tid >> 2, sb_w = tid & 3;
    const uint8_t* g_row_ptr = blob + (size_t) (n0 + rr_w) * gu_row;
    const uint8_t* u_row_ptr = g_row_ptr + up_off;
    const size_t qs_mat_bytes = (size_t) F * (size_t) (E >> 1);
    const uint8_t* g_qs_base = blob + (size_t) n0 * (size_t) (E >> 1);
    const uint8_t* u_qs_base = g_qs_base + up_off;
    const uint8_t* g_d_base = blob + qs_mat_bytes + (size_t) n0 * (size_t) (E >> 4);
    const uint8_t* u_d_base = g_d_base + up_off;
    const uint32_t qs_voff0 = (uint32_t) rr_w * (uint32_t) (E >> 1) + (uint32_t) (sb_w * 8);
    const uint32_t d_voff0 = (uint32_t) rr_w * (uint32_t) (E >> 4) + (uint32_t) (sb_w * 8);
    const int sc_w0 = swz8_b8(rr_w, sb_w * 2 + 0), sc_w1 = swz8_b8(rr_w, sb_w * 2 + 1);

    auto load_g = [&](int kb) -> RawSubblock {
        return load_raw_subblock(g_row_ptr + (size_t) kb * kNvfp4BlockBytes, sb_w);
    };
    auto load_u = [&](int kb) -> RawSubblock {
        return load_raw_subblock(u_row_ptr + (size_t) kb * kNvfp4BlockBytes, sb_w);
    };
    auto load_g_qs = [&](uint32_t qoff) -> uint2 {
        return *reinterpret_cast<const uint2*>(g_qs_base + qoff);
    };
    auto load_u_qs = [&](uint32_t qoff) -> uint2 {
        return *reinterpret_cast<const uint2*>(u_qs_base + qoff);
    };

    if constexpr (!DoubleBuf) {
        init_fp4_lut_lds(shared_gu.lut_box.lut, tid);
        lds_barrier();
    }
    auto decode_fp4_blk = [&](const RawSubblock& r, uint2& o0, uint2& o1) {
        if constexpr (!DoubleBuf) {
            decode_raw_to_fp8x16_lut(r, sb_w, shared_gu.lut_box.lut, o0, o1);
        } else {
            decode_raw_to_fp8x16_lut(r, sb_w, g_lut, o0, o1);
        }
    };

    auto stage_decoded = [&](int st, const uint4& va0, const uint4& va1,
                             const uint2& g0, const uint2& g1, const uint2& u0, const uint2& u1) {
        *reinterpret_cast<uint2*>(&sm.k.sA[st][ra0][sc_a0_0]) = make_uint2(va0.x, va0.y);
        *reinterpret_cast<uint2*>(&sm.k.sA[st][ra0][sc_a0_1]) = make_uint2(va0.z, va0.w);
        if (has_hi_rows) {
            *reinterpret_cast<uint2*>(&sm.k.sA[st][ra1][sc_a0_0]) = make_uint2(va1.x, va1.y);
            *reinterpret_cast<uint2*>(&sm.k.sA[st][ra1][sc_a0_1]) = make_uint2(va1.z, va1.w);
        }
        *reinterpret_cast<uint2*>(&sm.k.sG[st][rr_w][sc_w0]) = g0;
        *reinterpret_cast<uint2*>(&sm.k.sG[st][rr_w][sc_w1]) = g1;
        *reinterpret_cast<uint2*>(&sm.k.sU[st][rr_w][sc_w0]) = u0;
        *reinterpret_cast<uint2*>(&sm.k.sU[st][rr_w][sc_w1]) = u1;
    };

    SoaDPack8 gd_pack = SoaDPack8::zero();
    SoaDPack8 ud_pack = SoaDPack8::zero();
    auto load_gu_d = [&](int kb_base, uint32_t doff) {
        if (__builtin_amdgcn_readfirstlane(kb_base + 8 <= n_kb)) {
            gd_pack = SoaDPack8::load_fast(g_d_base, doff);
            ud_pack = SoaDPack8::load_fast(u_d_base, doff);
        } else {
            gd_pack = SoaDPack8::load_tail(g_d_base, doff, kb_base, n_kb, sb_w);
            ud_pack = SoaDPack8::load_tail(u_d_base, doff, kb_base, n_kb, sb_w);
        }
    };

    {
        const uint4 va0 = ra0_ok ? *reinterpret_cast<const uint4*>(x_ptr0) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 va1 = (has_hi_rows && ra1_ok) ? *reinterpret_cast<const uint4*>(x_ptr1) : make_uint4(0u, 0u, 0u, 0u);
        RawSubblock rg0, ru0;
        if constexpr (Soa) {
            const uint2 gq0 = load_g_qs(qs_voff0);
            const uint2 uq0 = load_u_qs(qs_voff0);
            load_gu_d(0, d_voff0);
            rg0 = RawSubblock{gd_pack.get(0, lane), gq0};
            ru0 = RawSubblock{ud_pack.get(0, lane), uq0};
        } else {
            rg0 = load_g(0);
            ru0 = load_u(0);
        }
        uint2 g0, g1, u0, u1;
        decode_fp4_blk(rg0, g0, g1);
        decode_fp4_blk(ru0, u0, u1);
        stage_decoded(0, va0, va1, g0, g1, u0, u1);
    }
    lds_barrier();

    f32x8_t g[2][2] = {}, u[2][2] = {};
    const int rW0 = wn * 32 + l16, rW1 = rW0 + 16;
    const int rA0 = wm * 32 + l16, rA1 = rA0 + 16;
    const bool has_m0 = wm * 32 < valid_rows;

#pragma unroll 1
    for (int kb = 0; kb < n_kb; ++kb) {
        const int cur = DoubleBuf ? (kb & 1) : 0;
        const bool has_next = __builtin_amdgcn_readfirstlane((kb + 1) < n_kb) != 0;
        uint4 pa0, pa1;
        RawSubblock rg_n, ru_n;
        uint2 gq_n, uq_n;
        if (has_next) {
            const int nkb = kb + 1;
            const int nk0 = nkb << 6;
            if constexpr (Soa) {
                const uint32_t qoff = qs_voff0 + (uint32_t) nkb * 32u;
                gq_n = load_g_qs(qoff);
                uq_n = load_u_qs(qoff);
                if (__builtin_amdgcn_readfirstlane((nkb & 7) == 0)) {
                    load_gu_d(nkb, d_voff0 + (uint32_t) nkb * 4u);
                }
                pa0 = ra0_ok ? *reinterpret_cast<const uint4*>(x_ptr0 + nk0) : make_uint4(0u, 0u, 0u, 0u);
                pa1 = (has_hi_rows && ra1_ok) ? *reinterpret_cast<const uint4*>(x_ptr1 + nk0) : make_uint4(0u, 0u, 0u, 0u);
            } else {
                pa0 = ra0_ok ? *reinterpret_cast<const uint4*>(x_ptr0 + nk0) : make_uint4(0u, 0u, 0u, 0u);
                pa1 = (has_hi_rows && ra1_ok) ? *reinterpret_cast<const uint4*>(x_ptr1 + nk0) : make_uint4(0u, 0u, 0u, 0u);
                rg_n = load_g(nkb);
                ru_n = load_u(nkb);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if (has_m0) {
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const i32x2_t a0 = load_lds_fp8x8_swz(sm.k.sA[cur][rA0], rA0, sb, hi_l);
                const i32x2_t a1 = load_lds_fp8x8_swz(sm.k.sA[cur][rA1], rA1, sb, hi_l);
                const i32x2_t bg0 = load_lds_fp8x8_swz(sm.k.sG[cur][rW0], rW0, sb, hi_l);
                const i32x2_t bu0 = load_lds_fp8x8_swz(sm.k.sU[cur][rW0], rW0, sb, hi_l);
                const i32x2_t bg1 = load_lds_fp8x8_swz(sm.k.sG[cur][rW1], rW1, sb, hi_l);
                const i32x2_t bu1 = load_lds_fp8x8_swz(sm.k.sU[cur][rW1], rW1, sb, hi_l);
                g[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bg0, g[0][0]);
                u[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bu0, u[0][0]);
                g[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bg0, g[1][0]);
                u[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bu0, u[1][0]);
                g[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bg1, g[0][1]);
                u[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bu1, u[0][1]);
                g[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bg1, g[1][1]);
                u[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bu1, u[1][1]);
            }
        }
        if (has_next) {
            uint2 g0, g1, u0, u1;
            if constexpr (Soa) {
                const int nkb = kb + 1;
                decode_fp4_blk(RawSubblock{gd_pack.get(nkb, lane), gq_n}, g0, g1);
                decode_fp4_blk(RawSubblock{ud_pack.get(nkb, lane), uq_n}, u0, u1);
            } else {
                decode_fp4_blk(rg_n, g0, g1);
                decode_fp4_blk(ru_n, u0, u1);
            }
            if constexpr (!DoubleBuf) lds_barrier();
            stage_decoded(DoubleBuf ? (cur ^ 1) : 0, pa0, pa1, g0, g1, u0, u1);
            lds_barrier();
        }
    }

    lds_barrier();
    if (tid < BM) {
        const bool ok = tid < valid_rows;
        const int tk = ok ? (tok ? tok[row_base + tid] : (row_base + tid)) : 0;
        sm.e.sA_d[tid] = ok ? x_scale[tk] : 0.0f;
    }
    lds_barrier();

    const float* tp = reinterpret_cast<const float*>(blob + tail_off);
    const float sg = tp[0] * 8.0f, su = tp[1] * 8.0f;
    const float inv_gc = 1.0f / gate_softcap;
    const float inv_uc = 1.0f / up_softcap;
    const float out_scale = gate_softcap * up_softcap * 4.0f;
    const int cn0 = wn * 32 + l16, cn1 = cn0 + 16;
    if (has_m0) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int rm = wm * 32 + mi * 16 + hi_l * 8 + q;
                if (rm < valid_rows) {
                    const float xd = sm.e.sA_d[rm];
                    const float gv0 = g[mi][0][q] * xd * sg, uv0 = u[mi][0][q] * xd * su;
                    const float gv1 = g[mi][1][q] * xd * sg, uv1 = u[mi][1][q] * xd * su;
                    const float hv0 = (fast_tanhf(gv0 * inv_gc) * __builtin_amdgcn_rcpf(1.0f + __expf(-gv0))) *
                                      (fast_tanhf(uv0 * inv_uc) * out_scale);
                    const float hv1 = (fast_tanhf(gv1 * inv_gc) * __builtin_amdgcn_rcpf(1.0f + __expf(-gv1))) *
                                      (fast_tanhf(uv1 * inv_uc) * out_scale);
                    const uint32_t pf = __builtin_amdgcn_cvt_pk_fp8_f32(hv0, hv1, 0u, false);
                    sm.e.sEpi[rm][cn0] = static_cast<uint8_t>(pf & 0xFFu);
                    sm.e.sEpi[rm][cn1] = static_cast<uint8_t>((pf >> 8) & 0xFFu);
                }
            }
        }
    }
    lds_barrier();

    const int er0 = tid >> 2, ec16 = (tid & 3) * 16;
    if (er0 < valid_rows) {
        *reinterpret_cast<uint4*>(h_fp8 + (size_t) (row_base + er0) * F + n0 + ec16) =
            *reinterpret_cast<const uint4*>(&sm.e.sEpi[er0][ec16]);
    }
    const int er1 = er0 + 64;
    if (er1 < valid_rows) {
        *reinterpret_cast<uint4*>(h_fp8 + (size_t) (row_base + er1) * F + n0 + ec16) =
            *reinterpret_cast<const uint4*>(&sm.e.sEpi[er1][ec16]);
    }
}

template <bool OutFp16, bool DoubleBuf, bool Soa>
__global__ void __launch_bounds__(256, DoubleBuf ? 8 : 12) nvfp4_moe_down_fp8_kernel(
        const uint8_t* __restrict__ base, size_t stride, size_t down_off, size_t tail_off,
        int n_expert, int E, int F,
        const int32_t* __restrict__ bounds, const int32_t* __restrict__ blk_off,
        const int32_t* __restrict__ dst_ids, const uint8_t* __restrict__ h_fp8,
        const uint2* __restrict__ g_lut, float* __restrict__ out, uint16_t* __restrict__ out_fp16) {
    constexpr int BM = 128, BN = 128, BK = 64;
    constexpr int kStages = DoubleBuf ? 2 : 1;
    constexpr int kEpiRows = DoubleBuf ? 128 : 64;
    union SmemDown {
        struct {
            uint8_t sA[kStages][BM][BK];
            uint8_t sW[kStages][BN][BK];
        } k;
        uint16_t sEpi[kEpiRows][BN];
    };
    static_assert(sizeof(SmemDown) == (DoubleBuf ? 32768 : 16384), "SmemDown LDS budget");
    using SharedDown = SmemWithLut<SmemDown, !DoubleBuf>;
    static_assert(sizeof(SharedDown) == (DoubleBuf ? 32768 : 17408), "SharedDown LDS budget");
    __shared__ __align__(16) SharedDown shared_down;
    SmemDown& sm = shared_down.sm;

    const int by = (int) blockIdx.y;
    if (by >= blk_off[n_expert]) return;

    int lo = 0, hi = n_expert;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (blk_off[mid] <= by) lo = mid; else hi = mid;
    }
    const int e = __builtin_amdgcn_readfirstlane(lo);
    const int row_base = bounds[e] + (by - blk_off[e]) * BM;
    const int valid_rows = min(BM, bounds[e + 1] - row_base);
    if (valid_rows <= 0) return;

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int wm = warp >> 1, wn = warp & 1;   // 4 warps M (32), 2 warps N (64)
    const int n0 = (int) blockIdx.x * BN;
    if (n0 >= E) return;
    const uint8_t* w_down_base = base + (size_t) e * stride + down_off;
    const int d_row = (F >> 6) * kNvfp4BlockBytes;
    const int n_kb = F >> 6;

    const int ra0 = tid >> 2, ra1 = 64 + ra0, k16 = tid & 3;
    const bool ra0_ok = ra0 < valid_rows, ra1_ok = ra1 < valid_rows;
    const uint8_t* h_ptr0 = h_fp8 + (size_t) (row_base + ra0) * F + k16 * 16;
    const uint8_t* h_ptr1 = h_fp8 + (size_t) (row_base + ra1) * F + k16 * 16;
    const int sc_a0_0 = swz8_b8(ra0, k16 * 2 + 0), sc_a0_1 = swz8_b8(ra0, k16 * 2 + 1);

    const int rw_idx = tid >> 2, sb_w = tid & 3;
    const bool n1_ok = __builtin_amdgcn_readfirstlane((n0 + 64) < E) != 0;
    const uint8_t* w_ptr0 = w_down_base + (size_t) (n0 + rw_idx) * d_row;
    const uint8_t* w_ptr1 = w_down_base + (size_t) (n0 + rw_idx + 64) * d_row;
    const size_t qs_mat_bytes = (size_t) E * (size_t) (F >> 1);
    const uint8_t* w0_qs_base = w_down_base + (size_t) n0 * (size_t) (F >> 1);
    const uint8_t* w1_qs_base = w0_qs_base + (size_t) 64 * (size_t) (F >> 1);
    const uint8_t* w0_d_base = w_down_base + qs_mat_bytes + (size_t) n0 * (size_t) (F >> 4);
    const uint8_t* w1_d_base = w0_d_base + (size_t) 64 * (size_t) (F >> 4);
    const uint32_t qs_voff0 = (uint32_t) rw_idx * (uint32_t) (F >> 1) + (uint32_t) (sb_w * 8);
    const uint32_t d_voff0 = (uint32_t) rw_idx * (uint32_t) (F >> 4) + (uint32_t) (sb_w * 8);
    const int sc_w0_0 = swz8_b8(rw_idx, sb_w * 2 + 0), sc_w0_1 = swz8_b8(rw_idx, sb_w * 2 + 1);

    auto load_w0 = [&](int kb) -> RawSubblock {
        return load_raw_subblock(w_ptr0 + (size_t) kb * kNvfp4BlockBytes, sb_w);
    };
    auto load_w1 = [&](int kb) -> RawSubblock {
        return load_raw_subblock(w_ptr1 + (size_t) kb * kNvfp4BlockBytes, sb_w);
    };
    auto load_w0_qs = [&](uint32_t qoff) -> uint2 {
        return *reinterpret_cast<const uint2*>(w0_qs_base + qoff);
    };
    auto load_w1_qs = [&](uint32_t qoff) -> uint2 {
        return *reinterpret_cast<const uint2*>(w1_qs_base + qoff);
    };

    if constexpr (!DoubleBuf) {
        init_fp4_lut_lds(shared_down.lut_box.lut, tid);
        lds_barrier();
    }
    auto decode_fp4_blk = [&](const RawSubblock& r, uint2& o0, uint2& o1) {
        if constexpr (!DoubleBuf) {
            decode_raw_to_fp8x16_lut(r, sb_w, shared_down.lut_box.lut, o0, o1);
        } else {
            decode_raw_to_fp8x16_lut(r, sb_w, g_lut, o0, o1);
        }
    };

    auto stage_decoded = [&](int st, const uint4& va0, const uint4& va1,
                             const uint2& w00, const uint2& w01, const uint2& w10, const uint2& w11) {
        *reinterpret_cast<uint2*>(&sm.k.sA[st][ra0][sc_a0_0]) = make_uint2(va0.x, va0.y);
        *reinterpret_cast<uint2*>(&sm.k.sA[st][ra0][sc_a0_1]) = make_uint2(va0.z, va0.w);
        *reinterpret_cast<uint2*>(&sm.k.sA[st][ra1][sc_a0_0]) = make_uint2(va1.x, va1.y);
        *reinterpret_cast<uint2*>(&sm.k.sA[st][ra1][sc_a0_1]) = make_uint2(va1.z, va1.w);
        *reinterpret_cast<uint2*>(&sm.k.sW[st][rw_idx][sc_w0_0]) = w00;
        *reinterpret_cast<uint2*>(&sm.k.sW[st][rw_idx][sc_w0_1]) = w01;
        *reinterpret_cast<uint2*>(&sm.k.sW[st][rw_idx + 64][sc_w0_0]) = w10;
        *reinterpret_cast<uint2*>(&sm.k.sW[st][rw_idx + 64][sc_w0_1]) = w11;
    };

    SoaDPack8 wd0_pack = SoaDPack8::zero();
    SoaDPack8 wd1_pack = SoaDPack8::zero();
    auto load_dn_d = [&](int kb_base, uint32_t doff) {
        if (__builtin_amdgcn_readfirstlane(kb_base + 8 <= n_kb)) {
            wd0_pack = SoaDPack8::load_fast(w0_d_base, doff);
            if (n1_ok) wd1_pack = SoaDPack8::load_fast(w1_d_base, doff);
        } else {
            wd0_pack = SoaDPack8::load_tail(w0_d_base, doff, kb_base, n_kb, sb_w);
            if (n1_ok) wd1_pack = SoaDPack8::load_tail(w1_d_base, doff, kb_base, n_kb, sb_w);
        }
    };

    {
        const uint4 va0 = ra0_ok ? *reinterpret_cast<const uint4*>(h_ptr0) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 va1 = ra1_ok ? *reinterpret_cast<const uint4*>(h_ptr1) : make_uint4(0u, 0u, 0u, 0u);
        RawSubblock rw0, rw1;
        if constexpr (Soa) {
            const uint2 wq0 = load_w0_qs(qs_voff0);
            const uint2 wq1 = n1_ok ? load_w1_qs(qs_voff0) : make_uint2(0u, 0u);
            load_dn_d(0, d_voff0);
            rw0 = RawSubblock{wd0_pack.get(0, lane), wq0};
            rw1 = n1_ok ? RawSubblock{wd1_pack.get(0, lane), wq1} : RawSubblock{0u, make_uint2(0u, 0u)};
        } else {
            rw0 = load_w0(0);
            rw1 = n1_ok ? load_w1(0) : RawSubblock{0u, make_uint2(0u, 0u)};
        }
        uint2 d00, d01, d10 = make_uint2(0u, 0u), d11 = make_uint2(0u, 0u);
        decode_fp4_blk(rw0, d00, d01);
        if (n1_ok) decode_fp4_blk(rw1, d10, d11);
        stage_decoded(0, va0, va1, d00, d01, d10, d11);
    }
    lds_barrier();

    f32x8_t c[2][4] = {};
    const int rW0 = wn * 64 + l16;
    const int rA0 = wm * 32 + l16, rA1 = rA0 + 16;
    const bool has_m0 = wm * 32 < valid_rows;

#pragma unroll 1
    for (int kb = 0; kb < n_kb; ++kb) {
        const int cur = DoubleBuf ? (kb & 1) : 0;
        const bool has_next = __builtin_amdgcn_readfirstlane((kb + 1) < n_kb) != 0;
        uint4 pa0, pa1;
        RawSubblock rw0_n, rw1_n;
        uint2 wq0_n, wq1_n;
        if (has_next) {
            const int nkb = kb + 1;
            const int nk0 = nkb << 6;
            if constexpr (Soa) {
                const uint32_t qoff = qs_voff0 + (uint32_t) nkb * 32u;
                wq0_n = load_w0_qs(qoff);
                if (n1_ok) wq1_n = load_w1_qs(qoff);
                if (__builtin_amdgcn_readfirstlane((nkb & 7) == 0)) {
                    load_dn_d(nkb, d_voff0 + (uint32_t) nkb * 4u);
                }
                pa0 = ra0_ok ? *reinterpret_cast<const uint4*>(h_ptr0 + nk0) : make_uint4(0u, 0u, 0u, 0u);
                pa1 = ra1_ok ? *reinterpret_cast<const uint4*>(h_ptr1 + nk0) : make_uint4(0u, 0u, 0u, 0u);
                __builtin_amdgcn_sched_barrier(0);
            } else {
                pa0 = ra0_ok ? *reinterpret_cast<const uint4*>(h_ptr0 + nk0) : make_uint4(0u, 0u, 0u, 0u);
                pa1 = ra1_ok ? *reinterpret_cast<const uint4*>(h_ptr1 + nk0) : make_uint4(0u, 0u, 0u, 0u);
                rw0_n = load_w0(nkb);
                rw1_n = n1_ok ? load_w1(nkb) : RawSubblock{0u, make_uint2(0u, 0u)};
            }
        }
        if (has_m0) {
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const i32x2_t a0 = load_lds_fp8x8_swz(sm.k.sA[cur][rA0], rA0, sb, hi_l);
                const i32x2_t a1 = load_lds_fp8x8_swz(sm.k.sA[cur][rA1], rA1, sb, hi_l);
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int rw = rW0 + ni * 16;
                    const i32x2_t b = load_lds_fp8x8_swz(sm.k.sW[cur][rw], rw, sb, hi_l);
                    c[0][ni] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b, c[0][ni]);
                    c[1][ni] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b, c[1][ni]);
                }
                if constexpr (!DoubleBuf) __builtin_amdgcn_sched_barrier(0);
            }
        }
        if (has_next) {
            uint2 d00, d01, d10 = make_uint2(0u, 0u), d11 = make_uint2(0u, 0u);
            if constexpr (Soa) {
                const int nkb = kb + 1;
                decode_fp4_blk(RawSubblock{wd0_pack.get(nkb, lane), wq0_n}, d00, d01);
                if (n1_ok) decode_fp4_blk(RawSubblock{wd1_pack.get(nkb, lane), wq1_n}, d10, d11);
            } else {
                decode_fp4_blk(rw0_n, d00, d01);
                if (n1_ok) decode_fp4_blk(rw1_n, d10, d11);
            }
            if constexpr (!DoubleBuf) lds_barrier();
            stage_decoded(DoubleBuf ? (cur ^ 1) : 0, pa0, pa1, d00, d01, d10, d11);
            lds_barrier();
        }
    }

    const float sc = reinterpret_cast<const float*>(base + (size_t) e * stride + tail_off)[2] * 2.0f;
    int tid_e = tid;
    asm volatile("" : "+v"(tid_e));
    const int e_warp = tid_e >> 5, e_lane = tid_e & 31;
    const int e_l16 = e_lane & 15, e_hi_l = e_lane >> 4;
    const int e_wm = e_warp >> 1, e_wn = e_warp & 1;
    const bool e_has_m0 = (e_wm * 32) < valid_rows;
    if constexpr (OutFp16) {
        const int cn0 = e_wn * 64 + e_l16, cn1 = cn0 + 16, cn2 = cn0 + 32, cn3 = cn0 + 48;
        const int ec8 = (tid_e & 15) * 8;
        const int r_lane = tid_e >> 4;
        if constexpr (DoubleBuf) {
            lds_barrier();
            if (e_has_m0) {
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const int rm = e_wm * 32 + mi * 16 + e_hi_l * 8 + q;
                        if (rm < valid_rows) {
                            sm.sEpi[rm][cn0] = f32_to_fp16_clamped(c[mi][0][q] * sc);
                            sm.sEpi[rm][cn1] = f32_to_fp16_clamped(c[mi][1][q] * sc);
                            sm.sEpi[rm][cn2] = f32_to_fp16_clamped(c[mi][2][q] * sc);
                            sm.sEpi[rm][cn3] = f32_to_fp16_clamped(c[mi][3][q] * sc);
                        }
                    }
                }
            }
            lds_barrier();
            if (n0 + ec8 < E) {
                for (int r0 = r_lane; r0 < valid_rows; r0 += 16) {
                    const int dr = dst_ids ? dst_ids[row_base + r0] : (row_base + r0);
                    *reinterpret_cast<uint4*>(out_fp16 + (size_t) dr * E + n0 + ec8) =
                        *reinterpret_cast<const uint4*>(&sm.sEpi[r0][ec8]);
                }
            }
        } else {
            lds_barrier();
            if (e_has_m0 && e_wm < 2) {
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const int rm = e_wm * 32 + mi * 16 + e_hi_l * 8 + q;
                        if (rm < valid_rows) {
                            sm.sEpi[rm][cn0] = f32_to_fp16_clamped(c[mi][0][q] * sc);
                            sm.sEpi[rm][cn1] = f32_to_fp16_clamped(c[mi][1][q] * sc);
                            sm.sEpi[rm][cn2] = f32_to_fp16_clamped(c[mi][2][q] * sc);
                            sm.sEpi[rm][cn3] = f32_to_fp16_clamped(c[mi][3][q] * sc);
                        }
                    }
                }
            }
            lds_barrier();
            const int top_rows = min(64, valid_rows);
            if (n0 + ec8 < E) {
                for (int r0 = r_lane; r0 < top_rows; r0 += 16) {
                    const int dr = dst_ids ? dst_ids[row_base + r0] : (row_base + r0);
                    *reinterpret_cast<uint4*>(out_fp16 + (size_t) dr * E + n0 + ec8) =
                        *reinterpret_cast<const uint4*>(&sm.sEpi[r0][ec8]);
                }
            }
            if (valid_rows > 64) {
                lds_barrier();
                if (e_has_m0 && e_wm >= 2) {
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                        for (int q = 0; q < 8; ++q) {
                            const int rm = e_wm * 32 + mi * 16 + e_hi_l * 8 + q;
                            if (rm < valid_rows) {
                                sm.sEpi[rm - 64][cn0] = f32_to_fp16_clamped(c[mi][0][q] * sc);
                                sm.sEpi[rm - 64][cn1] = f32_to_fp16_clamped(c[mi][1][q] * sc);
                                sm.sEpi[rm - 64][cn2] = f32_to_fp16_clamped(c[mi][2][q] * sc);
                                sm.sEpi[rm - 64][cn3] = f32_to_fp16_clamped(c[mi][3][q] * sc);
                            }
                        }
                    }
                }
                lds_barrier();
                const int bot_rows = valid_rows - 64;
                if (n0 + ec8 < E) {
                    for (int r0 = r_lane; r0 < bot_rows; r0 += 16) {
                        const int dr = dst_ids ? dst_ids[row_base + 64 + r0] : (row_base + 64 + r0);
                        *reinterpret_cast<uint4*>(out_fp16 + (size_t) dr * E + n0 + ec8) =
                            *reinterpret_cast<const uint4*>(&sm.sEpi[r0][ec8]);
                    }
                }
            }
        }
        return;
    }

    const int gn0 = n0 + e_wn * 64 + e_l16, gn1 = gn0 + 16, gn2 = gn0 + 32, gn3 = gn0 + 48;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int rm = e_wm * 32 + mi * 16 + e_hi_l * 8 + q;
            if (rm < valid_rows) {
                const int dr = dst_ids ? dst_ids[row_base + rm] : (row_base + rm);
                float* yr = out + (size_t) dr * E;
                if (gn0 < E) yr[gn0] = c[mi][0][q] * sc;
                if (gn1 < E) yr[gn1] = c[mi][1][q] * sc;
                if (gn2 < E) yr[gn2] = c[mi][2][q] * sc;
                if (gn3 < E) yr[gn3] = c[mi][3][q] * sc;
            }
        }
    }
}

template <bool DoubleBuf, bool Soa>
void run_nvfp4_moe_fp8_impl(const HipNvfp4Moe& m, cudaStream_t s, const uint8_t* x_fp8, const float* x_scale,
                            uint8_t* h_fp8, unsigned max_blocks128) {
    const uint2* g_lut = DoubleBuf ? get_fp4_fp8_lut(s) : nullptr;
    const dim3 g_gu(static_cast<unsigned>((m.F + 63) / 64), max_blocks128);
    nvfp4_moe_gu_swiglu_fp8_kernel<DoubleBuf, Soa><<<g_gu, 256, 0, s>>>(
        m.base, m.stride, m.up_off, m.tail_off, (int) m.n, (int) m.E, (int) m.F,
        m.bounds, m.blk_off, m.tok, x_fp8, x_scale, g_lut, h_fp8, m.gate_softcap, m.up_softcap);
    ck(cudaGetLastError(), "nvfp4_moe_gu_swiglu_fp8");

    const dim3 g_dn(static_cast<unsigned>((m.E + 127) / 128), max_blocks128);
    if (m.out_fp16 != nullptr) {
        nvfp4_moe_down_fp8_kernel<true, DoubleBuf, Soa><<<g_dn, 256, 0, s>>>(
            m.base, m.stride, m.down_off, m.tail_off, (int) m.n, (int) m.E, (int) m.F,
            m.bounds, m.blk_off, m.dst, h_fp8, g_lut, m.out, m.out_fp16);
        ck(cudaGetLastError(), "nvfp4_moe_down_fp8_fp16");
    } else {
        nvfp4_moe_down_fp8_kernel<false, DoubleBuf, Soa><<<g_dn, 256, 0, s>>>(
            m.base, m.stride, m.down_off, m.tail_off, (int) m.n, (int) m.E, (int) m.F,
            m.bounds, m.blk_off, m.dst, h_fp8, g_lut, m.out, nullptr);
        ck(cudaGetLastError(), "nvfp4_moe_down_fp8");
    }
}

}  // namespace

void hip_run_nvfp4_moe(const HipNvfp4Moe& m, void* stream) {
    if (m.rows <= 0 || m.pairs <= 0 || m.n <= 0) return;
    if (m.n > 1024 || m.E <= 0 || m.F <= 0 || (m.E % 64) != 0 || (m.F % 64) != 0) {
        basalt::log::error("basalt", "prefill fp4 hip: invalid geometry n=%lld E=%lld F=%lld",
                           (long long) m.n, (long long) m.E, (long long) m.F);
        std::exit(1);
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    hip_plan_blocks128_kernel<<<1, 1024, 0, s>>>(m.bounds, (int) m.n, m.blk_off);
    ck(cudaGetLastError(), "hip_plan_blocks128");

    const unsigned max_blocks128 = static_cast<unsigned>((m.pairs + 127) / 128 + m.n);
    if (!m.x_fp16_ready) {
        const int64_t n_floats = m.rows * m.E;
        const unsigned qblocks = static_cast<unsigned>(((n_floats + 3) / 4 + 255) / 256);
        f32_to_fp16_kernel<<<qblocks, 256, 0, s>>>(m.x, m.x_fp16, n_floats);
        ck(cudaGetLastError(), "f32_to_fp16");
    }

    const dim3 g_gu(static_cast<unsigned>((m.F + 63) / 64), max_blocks128);
    const dim3 g_dn(static_cast<unsigned>((m.E + 127) / 128), max_blocks128);
    if (m.soa_repacked) {
        nvfp4_moe_gu_swiglu_fp16_kernel<true><<<g_gu, 256, 0, s>>>(
            m.base, m.stride, m.up_off, m.tail_off, (int) m.n, (int) m.E, (int) m.F,
            m.bounds, m.blk_off, m.tok, m.x_fp16, m.h_fp16, m.gate_softcap, m.up_softcap);
        ck(cudaGetLastError(), "nvfp4_moe_gu_swiglu_fp16_soa");
        nvfp4_moe_down_fp16_kernel<true><<<g_dn, 256, 0, s>>>(
            m.base, m.stride, m.down_off, (int) m.n, (int) m.E, (int) m.F,
            m.bounds, m.blk_off, m.dst, m.h_fp16, m.out);
        ck(cudaGetLastError(), "nvfp4_moe_down_fp16_soa");
    } else {
        nvfp4_moe_gu_swiglu_fp16_kernel<false><<<g_gu, 256, 0, s>>>(
            m.base, m.stride, m.up_off, m.tail_off, (int) m.n, (int) m.E, (int) m.F,
            m.bounds, m.blk_off, m.tok, m.x_fp16, m.h_fp16, m.gate_softcap, m.up_softcap);
        ck(cudaGetLastError(), "nvfp4_moe_gu_swiglu_fp16");
        nvfp4_moe_down_fp16_kernel<false><<<g_dn, 256, 0, s>>>(
            m.base, m.stride, m.down_off, (int) m.n, (int) m.E, (int) m.F,
            m.bounds, m.blk_off, m.dst, m.h_fp16, m.out);
        ck(cudaGetLastError(), "nvfp4_moe_down_fp16");
    }
}

void hip_run_nvfp4_moe_fp8(const HipNvfp4Moe& m, void* stream) {
    if (m.rows <= 0 || m.pairs <= 0 || m.n <= 0) return;
    if (m.n > 1024 || m.E <= 0 || m.F <= 0 || (m.E % 64) != 0 || (m.F % 64) != 0) {
        basalt::log::error("basalt", "prefill fp4 hip fp8: invalid geometry n=%lld E=%lld F=%lld",
                           (long long) m.n, (long long) m.E, (long long) m.F);
        std::exit(1);
    }
    if (!(m.gate_softcap > 0.0f && m.up_softcap > 0.0f && m.gate_softcap * m.up_softcap <= 112.0f)) {
        hip_run_nvfp4_moe(m, stream);
        return;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    hip_plan_blocks128_kernel<<<1, 1024, 0, s>>>(m.bounds, (int) m.n, m.blk_off);
    ck(cudaGetLastError(), "hip_plan_blocks128_fp8");

    uint8_t* x_fp8 = reinterpret_cast<uint8_t*>(m.x_fp16);
    const size_t x_scale_off = (((size_t) m.rows * m.E) + 255u) & ~static_cast<size_t>(255u);
    float* x_scale = reinterpret_cast<float*>(x_fp8 + x_scale_off);
    uint8_t* h_fp8 = reinterpret_cast<uint8_t*>(m.h_fp16);

    if (!m.x_fp8_ready) {
        quantize_f32_to_fp8_row_kernel<<<static_cast<unsigned>(m.rows), 256, 0, s>>>(
            m.x, x_fp8, x_scale, (int) m.E);
        ck(cudaGetLastError(), "quantize_f32_to_fp8_row");
    }

    const int64_t p_ub = (m.active_pairs_ub > 0 && m.active_pairs_ub < m.pairs) ? m.active_pairs_ub : m.pairs;
    const unsigned max_blocks128 = static_cast<unsigned>((p_ub + 127) / 128 + m.n);
    static const bool kFp4MoEDbuf = []() {
        const char* e = std::getenv("BASALT_FP4_MOE_DBUF");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    if (kFp4MoEDbuf) {
        if (m.soa_repacked) run_nvfp4_moe_fp8_impl<true, true>(m, s, x_fp8, x_scale, h_fp8, max_blocks128);
        else run_nvfp4_moe_fp8_impl<true, false>(m, s, x_fp8, x_scale, h_fp8, max_blocks128);
    } else {
        if (m.soa_repacked) run_nvfp4_moe_fp8_impl<false, true>(m, s, x_fp8, x_scale, h_fp8, max_blocks128);
        else run_nvfp4_moe_fp8_impl<false, false>(m, s, x_fp8, x_scale, h_fp8, max_blocks128);
    }
}

}  // namespace basalt::prefill::fp4
