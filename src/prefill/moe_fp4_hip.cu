// src/prefill/moe_fp4_hip.cu - Native RDNA4 (gfx1201) FP16 WMMA fused NVFP4 MoE prefill path.
// Converts token activations to FP16 once, then runs fused gate/up + tail-scaled softcapped SwiGLU and
// NVFP4 down projections by decoding 16-value NVFP4 sub-blocks bitwise-exact into FP16 inside XOR-swizzled LDS
// via v_perm_b32 + v_pk_mul_f16 and computing 16x16x16 FP16 WMMA tiles with FP32 accumulation.
#include "basalt/prefill/moe_fp4.hpp"

#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace basalt::prefill::fp4 {
namespace {

using fp16x2_t = _Float16 __attribute__((ext_vector_type(2)));
using fp16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using f32x8_t = float __attribute__((ext_vector_type(8)));

constexpr int kNvfp4BlockBytes = 36;   // block_nvfp4: 4-byte UE4M3 scale + 32-byte E2M1 codes (4-byte aligned)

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

// Compact inline tanh avoiding libm call/code bloat while keeping < 1 ULP accuracy everywhere.
__device__ __forceinline__ float fast_tanhf(float x) {
    const float ax = fabsf(x);
    if (ax < 0.125f) {
        const float x2 = x * x;
        return x * (1.0f - x2 * (1.0f / 3.0f - x2 * (2.0f / 15.0f)));
    }
    const float xc = fminf(ax, 9.0f);
    const float e = __expf(-2.0f * xc);
    return copysignf((1.0f - e) / (1.0f + e), x);
}

struct RawSubblock {
    uint32_t sc_byte;
    uint2 q;
};

__device__ __forceinline__ RawSubblock load_raw_subblock(const uint8_t* blk, int sb) {
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(blk + 4 + 8 * sb);
    return RawSubblock{blk[sb], make_uint2(qp[0], qp[1])};
}

// Bitwise-exact dequantization of 16 NVFP4 values (sub-block sb of block_nvfp4) into 16 contiguous FP16 values.
__device__ __forceinline__ void decode_raw_to_fp16(const RawSubblock& r, uint4& out0, uint4& out1) {
    const uint32_t sc16 = ue4m3_to_fp16(r.sc_byte);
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
    __shared__ int32_t bs[1024];
    const int j = (int) threadIdx.x;
    const int cnt = j < n ? (bounds[j + 1] - bounds[j]) : 0;
    bs[j] = (cnt + 127) >> 7;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
        const int32_t v = j >= o ? bs[j - o] : 0;
        __syncthreads();
        bs[j] += v;
        __syncthreads();
    }
    if (j < n) blk_off[j + 1] = bs[j];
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

__global__ void __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)))
nvfp4_moe_gu_swiglu_fp16_kernel(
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
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const int n_kb = E >> 6;
    const int rA0 = wm * 32 + l16, rA1 = rA0 + 16;
    const int rW0 = wn * 32 + l16, rW1 = rW0 + 16;

    uint4 xa00 = r0_ok ? *reinterpret_cast<const uint4*>(x_ptr0 + c0 * 8) : zero4;
    uint4 xa01 = r0_ok ? *reinterpret_cast<const uint4*>(x_ptr0 + c1 * 8) : zero4;
    uint4 xa10 = r1_ok ? *reinterpret_cast<const uint4*>(x_ptr1 + c0 * 8) : zero4;
    uint4 xa11 = r1_ok ? *reinterpret_cast<const uint4*>(x_ptr1 + c1 * 8) : zero4;
    RawSubblock rg = n_ok ? load_raw_subblock(g_row_ptr, sb) : RawSubblock{0u, make_uint2(0u, 0u)};
    RawSubblock ru = n_ok ? load_raw_subblock(u_row_ptr, sb) : RawSubblock{0u, make_uint2(0u, 0u)};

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

    for (int kb = 0; kb < n_kb - 1; ++kb) {
        *reinterpret_cast<uint4*>(&sA[rr][sc0]) = xa00;
        *reinterpret_cast<uint4*>(&sA[rr][sc1]) = xa01;
        *reinterpret_cast<uint4*>(&sA[rr + 64][sc0]) = xa10;
        *reinterpret_cast<uint4*>(&sA[rr + 64][sc1]) = xa11;
        if (n_ok) {
            uint4 o0, o1;
            decode_raw_to_fp16(rg, o0, o1);
            *reinterpret_cast<uint4*>(&sG[rr][sc0]) = o0;
            *reinterpret_cast<uint4*>(&sG[rr][sc1]) = o1;
            decode_raw_to_fp16(ru, o0, o1);
            *reinterpret_cast<uint4*>(&sU[rr][sc0]) = o0;
            *reinterpret_cast<uint4*>(&sU[rr][sc1]) = o1;
        } else {
            *reinterpret_cast<uint4*>(&sG[rr][sc0]) = zero4;
            *reinterpret_cast<uint4*>(&sG[rr][sc1]) = zero4;
            *reinterpret_cast<uint4*>(&sU[rr][sc0]) = zero4;
            *reinterpret_cast<uint4*>(&sU[rr][sc1]) = zero4;
        }
        __syncthreads();

        const int nkb = kb + 1;
        const int nk0 = nkb << 6;
        if (r0_ok) {
            xa00 = *reinterpret_cast<const uint4*>(x_ptr0 + nk0 + c0 * 8);
            xa01 = *reinterpret_cast<const uint4*>(x_ptr0 + nk0 + c1 * 8);
        }
        if (r1_ok) {
            xa10 = *reinterpret_cast<const uint4*>(x_ptr1 + nk0 + c0 * 8);
            xa11 = *reinterpret_cast<const uint4*>(x_ptr1 + nk0 + c1 * 8);
        }
        if (n_ok) {
            rg = load_raw_subblock(g_row_ptr + (size_t) nkb * kNvfp4BlockBytes, sb);
            ru = load_raw_subblock(u_row_ptr + (size_t) nkb * kNvfp4BlockBytes, sb);
        }
        run_wmma();
        __syncthreads();
    }

    *reinterpret_cast<uint4*>(&sA[rr][sc0]) = xa00;
    *reinterpret_cast<uint4*>(&sA[rr][sc1]) = xa01;
    *reinterpret_cast<uint4*>(&sA[rr + 64][sc0]) = xa10;
    *reinterpret_cast<uint4*>(&sA[rr + 64][sc1]) = xa11;
    if (n_ok) {
        uint4 o0, o1;
        decode_raw_to_fp16(rg, o0, o1);
        *reinterpret_cast<uint4*>(&sG[rr][sc0]) = o0;
        *reinterpret_cast<uint4*>(&sG[rr][sc1]) = o1;
        decode_raw_to_fp16(ru, o0, o1);
        *reinterpret_cast<uint4*>(&sU[rr][sc0]) = o0;
        *reinterpret_cast<uint4*>(&sU[rr][sc1]) = o1;
    } else {
        *reinterpret_cast<uint4*>(&sG[rr][sc0]) = zero4;
        *reinterpret_cast<uint4*>(&sG[rr][sc1]) = zero4;
        *reinterpret_cast<uint4*>(&sU[rr][sc0]) = zero4;
        *reinterpret_cast<uint4*>(&sU[rr][sc1]) = zero4;
    }
    __syncthreads();
    run_wmma();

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

__global__ void __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)))
nvfp4_moe_down_fp16_kernel(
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
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const int n_kb = F >> 6;
    const int rA0 = wm * 64 + l16, rA1 = rA0 + 16, rA2 = rA0 + 32, rA3 = rA0 + 48;
    const int rW0 = wn * 32 + l16, rW1 = rW0 + 16;

    uint4 ha00 = r0_ok ? *reinterpret_cast<const uint4*>(h_ptr0 + c0 * 8) : zero4;
    uint4 ha01 = r0_ok ? *reinterpret_cast<const uint4*>(h_ptr0 + c1 * 8) : zero4;
    uint4 ha10 = r1_ok ? *reinterpret_cast<const uint4*>(h_ptr1 + c0 * 8) : zero4;
    uint4 ha11 = r1_ok ? *reinterpret_cast<const uint4*>(h_ptr1 + c1 * 8) : zero4;
    RawSubblock rw0 = n0_ok ? load_raw_subblock(w_ptr0, sb) : RawSubblock{0u, make_uint2(0u, 0u)};
    RawSubblock rw1 = n1_ok ? load_raw_subblock(w_ptr1, sb) : RawSubblock{0u, make_uint2(0u, 0u)};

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

    for (int kb = 0; kb < n_kb - 1; ++kb) {
        *reinterpret_cast<uint4*>(&sA[rr][sc0]) = ha00;
        *reinterpret_cast<uint4*>(&sA[rr][sc1]) = ha01;
        *reinterpret_cast<uint4*>(&sA[rr + 64][sc0]) = ha10;
        *reinterpret_cast<uint4*>(&sA[rr + 64][sc1]) = ha11;
        if (n0_ok) {
            uint4 o0, o1;
            decode_raw_to_fp16(rw0, o0, o1);
            *reinterpret_cast<uint4*>(&sW[rr][sc0]) = o0;
            *reinterpret_cast<uint4*>(&sW[rr][sc1]) = o1;
        } else {
            *reinterpret_cast<uint4*>(&sW[rr][sc0]) = zero4;
            *reinterpret_cast<uint4*>(&sW[rr][sc1]) = zero4;
        }
        if (n1_ok) {
            uint4 o0, o1;
            decode_raw_to_fp16(rw1, o0, o1);
            *reinterpret_cast<uint4*>(&sW[rr + 64][sc0]) = o0;
            *reinterpret_cast<uint4*>(&sW[rr + 64][sc1]) = o1;
        } else {
            *reinterpret_cast<uint4*>(&sW[rr + 64][sc0]) = zero4;
            *reinterpret_cast<uint4*>(&sW[rr + 64][sc1]) = zero4;
        }
        __syncthreads();

        const int nkb = kb + 1;
        const int nk0 = nkb << 6;
        if (r0_ok) {
            ha00 = *reinterpret_cast<const uint4*>(h_ptr0 + nk0 + c0 * 8);
            ha01 = *reinterpret_cast<const uint4*>(h_ptr0 + nk0 + c1 * 8);
        }
        if (r1_ok) {
            ha10 = *reinterpret_cast<const uint4*>(h_ptr1 + nk0 + c0 * 8);
            ha11 = *reinterpret_cast<const uint4*>(h_ptr1 + nk0 + c1 * 8);
        }
        if (n0_ok) rw0 = load_raw_subblock(w_ptr0 + (size_t) nkb * kNvfp4BlockBytes, sb);
        if (n1_ok) rw1 = load_raw_subblock(w_ptr1 + (size_t) nkb * kNvfp4BlockBytes, sb);
        run_wmma();
        __syncthreads();
    }

    *reinterpret_cast<uint4*>(&sA[rr][sc0]) = ha00;
    *reinterpret_cast<uint4*>(&sA[rr][sc1]) = ha01;
    *reinterpret_cast<uint4*>(&sA[rr + 64][sc0]) = ha10;
    *reinterpret_cast<uint4*>(&sA[rr + 64][sc1]) = ha11;
    if (n0_ok) {
        uint4 o0, o1;
        decode_raw_to_fp16(rw0, o0, o1);
        *reinterpret_cast<uint4*>(&sW[rr][sc0]) = o0;
        *reinterpret_cast<uint4*>(&sW[rr][sc1]) = o1;
    } else {
        *reinterpret_cast<uint4*>(&sW[rr][sc0]) = zero4;
        *reinterpret_cast<uint4*>(&sW[rr][sc1]) = zero4;
    }
    if (n1_ok) {
        uint4 o0, o1;
        decode_raw_to_fp16(rw1, o0, o1);
        *reinterpret_cast<uint4*>(&sW[rr + 64][sc0]) = o0;
        *reinterpret_cast<uint4*>(&sW[rr + 64][sc1]) = o1;
    } else {
        *reinterpret_cast<uint4*>(&sW[rr + 64][sc0]) = zero4;
        *reinterpret_cast<uint4*>(&sW[rr + 64][sc1]) = zero4;
    }
    __syncthreads();
    run_wmma();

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

    const int64_t n_floats = m.rows * m.E;
    const unsigned qblocks = static_cast<unsigned>(((n_floats + 3) / 4 + 255) / 256);
    f32_to_fp16_kernel<<<qblocks, 256, 0, s>>>(m.x, m.x_fp16, n_floats);
    ck(cudaGetLastError(), "f32_to_fp16");

    const unsigned max_blocks128 = static_cast<unsigned>((m.pairs + 127) / 128 + m.n);
    const dim3 g_gu(static_cast<unsigned>((m.F + 63) / 64), max_blocks128);
    nvfp4_moe_gu_swiglu_fp16_kernel<<<g_gu, 256, 0, s>>>(
        m.base, m.stride, m.up_off, m.tail_off, (int) m.n, (int) m.E, (int) m.F,
        m.bounds, m.blk_off, m.tok, m.x_fp16, m.h_fp16, m.gate_softcap, m.up_softcap);
    ck(cudaGetLastError(), "nvfp4_moe_gu_swiglu_fp16");

    const dim3 g_dn(static_cast<unsigned>((m.E + 127) / 128), max_blocks128);
    nvfp4_moe_down_fp16_kernel<<<g_dn, 256, 0, s>>>(
        m.base, m.stride, m.down_off, (int) m.n, (int) m.E, (int) m.F,
        m.bounds, m.blk_off, m.dst, m.h_fp16, m.out);
    ck(cudaGetLastError(), "nvfp4_moe_down_fp16");
}

}  // namespace basalt::prefill::fp4
