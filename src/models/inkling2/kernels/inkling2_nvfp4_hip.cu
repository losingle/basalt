// src/models/inkling2/kernels/inkling2_nvfp4_hip.cu - Zero-baggage gfx1201 in-place SoA NVFP4 repack and
// Inkling-2-Mini (E=2304, F=1152) decode MoE specialist kernels (0-LDS sub8 SADDR GU + vectorized SwiGLU + 0-LDS sub8 SADDR DN).
#include "basalt/models/inkling2/nvfp4_decode_hip.hpp"

#if defined(BASALT_HIP)

#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace basalt::models::inkling2 {
namespace {

using f32x2_t = float __attribute__((ext_vector_type(2)));
using f32x4_t = float __attribute__((ext_vector_type(4)));
using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
using u32x4_a4 = uint32_t __attribute__((ext_vector_type(4), aligned(4)));
using u32x2_a8 = uint32_t __attribute__((ext_vector_type(2), aligned(8)));
using gptr_u8 = const uint8_t __attribute__((address_space(1)))*;
using gptr_u8_mut = uint8_t __attribute__((address_space(1)))*;

struct alignas(4) Q81 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36, "Q81 layout mismatch");

constexpr int kE = kNvfp4Width;          // 2304
constexpr int kF = kNvfp4FF;             // 1152
constexpr int kEBlk64 = kE / 64;         // 36 block_nvfp4 / Gate or Up row
constexpr int kEBlk32 = kE / 32;         // 72 Q81 / Gate or Up row
constexpr int kFBlk32 = kF / 32;         // 36 Q81 / Down row
constexpr int kMatBlocks = kF * kEBlk64; // 41472 block_nvfp4 per matrix (Gate, Up, Down each)

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "inkling2 nvfp4 hip: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ gptr_u8 uniform_gptr(uint64_t addr) {
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr >> 32));
    return reinterpret_cast<gptr_u8>(static_cast<uintptr_t>((static_cast<uint64_t>(hi) << 32) | lo));
}

__device__ __forceinline__ gptr_u8 uniform_gptr(const void* p) {
    return uniform_gptr(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p)));
}

__device__ __forceinline__ gptr_u8_mut uniform_gptr_mut(void* p) {
    const uint64_t addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr >> 32));
    return reinterpret_cast<gptr_u8_mut>(static_cast<uintptr_t>((static_cast<uint64_t>(hi) << 32) | lo));
}

__device__ __forceinline__ u32x4_t load_u4_saddr(gptr_u8 base, uint32_t voff, uint32_t imm = 0u) {
    return *reinterpret_cast<const u32x4_t __attribute__((address_space(1)))*>(
        base + static_cast<size_t>(voff) + static_cast<size_t>(imm));
}

__device__ __forceinline__ u32x4_t load_u4_a4_saddr(gptr_u8 base, uint32_t voff, uint32_t imm = 0u) {
    const u32x4_a4 v = *reinterpret_cast<const u32x4_a4 __attribute__((address_space(1)))*>(
        base + static_cast<size_t>(voff) + static_cast<size_t>(imm));
    return {v[0], v[1], v[2], v[3]};
}

__device__ __forceinline__ u32x2_a8 load_u2_saddr(gptr_u8 base, uint32_t voff, uint32_t imm = 0u) {
    return *reinterpret_cast<const u32x2_a8 __attribute__((address_space(1)))*>(
        base + static_cast<size_t>(voff) + static_cast<size_t>(imm));
}

__device__ __forceinline__ uint32_t load_u32_saddr(gptr_u8 base, uint32_t voff, uint32_t imm = 0u) {
    return *reinterpret_cast<const uint32_t __attribute__((address_space(1)))*>(
        base + static_cast<size_t>(voff) + static_cast<size_t>(imm));
}

__device__ __forceinline__ float load_f32_saddr(gptr_u8 base, uint32_t voff, uint32_t imm = 0u) {
    return *reinterpret_cast<const float __attribute__((address_space(1)))*>(
        base + static_cast<size_t>(voff) + static_cast<size_t>(imm));
}

__device__ __forceinline__ uint16_t load_u16_saddr(gptr_u8 base, uint32_t voff, uint32_t imm = 0u) {
    return *reinterpret_cast<const uint16_t __attribute__((address_space(1)))*>(
        base + static_cast<size_t>(voff) + static_cast<size_t>(imm));
}

__device__ __forceinline__ void store_f32_saddr(gptr_u8_mut base, uint32_t voff, float val) {
    asm("" : "+v"(voff));
    *reinterpret_cast<float __attribute__((address_space(1)))*>(base + static_cast<size_t>(voff)) = val;
}

__device__ __forceinline__ void store_u32_saddr(gptr_u8_mut base, uint32_t voff, uint32_t val) {
    *reinterpret_cast<uint32_t __attribute__((address_space(1)))*>(base + static_cast<size_t>(voff)) = val;
}

__device__ __forceinline__ void store_f32x4_saddr(gptr_u8_mut base, uint32_t voff, f32x4_t val) {
    asm("" : "+v"(voff));
    *reinterpret_cast<f32x4_t __attribute__((address_space(1)))*>(base + static_cast<size_t>(voff)) = val;
}

__device__ __forceinline__ void lds_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait 0xffff" ::: "memory");
#else
    __syncthreads();
#endif
}

template <int XOR_MASK>
__device__ __forceinline__ float swizzle_xor_f32(float v) {
    const int bits = __builtin_bit_cast(int, v);
    const int res = __builtin_amdgcn_ds_swizzle(bits, ((XOR_MASK & 31) << 10) | 0x1F);
    return __builtin_bit_cast(float, res);
}

template <int XOR_MASK>
__device__ __forceinline__ uint32_t swizzle_xor_u32(uint32_t v) {
    const int res = __builtin_amdgcn_ds_swizzle(static_cast<int>(v), ((XOR_MASK & 31) << 10) | 0x1F);
    return static_cast<uint32_t>(res);
}

__device__ __forceinline__ float sub8_sum(float v) {
    v += swizzle_xor_f32<4>(v);
    v += swizzle_xor_f32<2>(v);
    v += swizzle_xor_f32<1>(v);
    return v;
}

__device__ __forceinline__ float sub8_max(float v) {
    v = fmaxf(v, swizzle_xor_f32<4>(v));
    v = fmaxf(v, swizzle_xor_f32<2>(v));
    v = fmaxf(v, swizzle_xor_f32<1>(v));
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    v = fmaxf(v, swizzle_xor_f32<16>(v));
    v = fmaxf(v, swizzle_xor_f32<8>(v));
    v = fmaxf(v, swizzle_xor_f32<4>(v));
    v = fmaxf(v, swizzle_xor_f32<2>(v));
    v = fmaxf(v, swizzle_xor_f32<1>(v));
    return v;
}

__device__ __forceinline__ int nvfp4_decode_4nibs(uint32_t uq) {
    const uint32_t idx = uq & 0x07070707u;
    const uint32_t p0 = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, idx);
    const uint32_t p1 = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, idx);
    const uint32_t m = ((uq >> 3) & 0x01010101u) * 0xFFu;
    return static_cast<int>((p0 & ~m) | (p1 & m));
}

__device__ __forceinline__ void decode_nvfp4_u4_to_i8(u32x4_t wq, int (&v)[8]) {
    v[0] = nvfp4_decode_4nibs(wq[0]);
    v[1] = nvfp4_decode_4nibs(wq[1]);
    v[2] = nvfp4_decode_4nibs(wq[0] >> 4);
    v[3] = nvfp4_decode_4nibs(wq[1] >> 4);
    v[4] = nvfp4_decode_4nibs(wq[2]);
    v[5] = nvfp4_decode_4nibs(wq[3]);
    v[6] = nvfp4_decode_4nibs(wq[2] >> 4);
    v[7] = nvfp4_decode_4nibs(wq[3] >> 4);
}

// Extracts sanitized UE4M3 scale pair `d[k4 * 8 + sl]` (k4 in 0..3) from 8-lane packed `d64` (`64 B` = 32 uint16_t).
// Lane `p` in the 8-lane row holds `{d[4*p+0], d[4*p+1]}` in `d64[0]` and `{d[4*p+2], d[4*p+3]}` in `d64[1]`.
__device__ __forceinline__ f32x2_t unpack_d64_scale(u32x2_a8 d64, int k4, int row_lane0, int sl) {
    const int src_lane = row_lane0 | (k4 * 2 + (sl >> 2));
    const uint32_t wx = __builtin_amdgcn_ds_bpermute(src_lane << 2, static_cast<int>(d64[0]));
    const uint32_t wy = __builtin_amdgcn_ds_bpermute(src_lane << 2, static_cast<int>(d64[1]));
    const uint32_t w = (sl & 2) ? wy : wx;
    const uint32_t wd = w >> ((sl & 1) << 4);
    return __builtin_amdgcn_cvt_pk_f32_fp8(wd, false);
}

__device__ __forceinline__ uint32_t sanitize_ue4m3x4(uint32_t d4) {
    uint32_t out = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t b = (d4 >> (i * 8)) & 0x7Fu;
        if (b == 0x7Fu) b = 0u;
        out |= (b << (i * 8));
    }
    return out;
}

// Branchless bit-exact match to iq_kernels.cu::fast_tanhf_hip (IEEE division, 0 ULP drift, 0 exec-mask divergence).
__device__ __forceinline__ float fast_tanhf_exact(float x) {
    const float ax = fabsf(x);
    const float x2 = x * x;
    const float t_small = x * (1.0f - x2 * (1.0f / 3.0f - x2 * (2.0f / 15.0f)));
    const float e = __expf(-2.0f * ax);
    const float t_large = copysignf((1.0f - e) / (1.0f + e), x);
    return (ax < 0.125f) ? t_small : t_large;
}

// ---- 1. In-Place SoA Repack Kernel -----------------------------------------------------------------------------

// Repacks `batch` experts (`E=2304, F=1152`) from AoS `src` into SoA `dst`.
// Copies the 16-byte scale tail verbatim so AoS & SoA prefill share identical tail arithmetic.
// Grid = (486, batch, 1), Block = (256, 1, 1) -> 124,416 threads/expert = 1 thread per block_nvfp4 across Gate/Up/Down.
__global__ void __launch_bounds__(256) nvfp4_repack_experts_soa_kernel(
        const uint8_t* __restrict__ src_base, uint8_t* __restrict__ dst_base,
        size_t expert_stride) {
    const int e = (int) blockIdx.y;
    const int tid_g = (int) blockIdx.x * 256 + (int) threadIdx.x;
    const uint8_t* __restrict__ src = src_base + (size_t) e * expert_stride;
    uint8_t* __restrict__ dst = dst_base + (size_t) e * expert_stride;

    const int mat = tid_g / kMatBlocks;   // 0: Gate, 1: Up, 2: Down
    const int rem = tid_g - mat * kMatBlocks;
    const size_t mat_off = (size_t) mat * kNvfp4MatrixBytes;

    // AoS block offset is identical in flat block order: rem * 36.
    const uint32_t* __restrict__ sblk = reinterpret_cast<const uint32_t*>(src + mat_off + (size_t) rem * 36u);
    const uint32_t d4 = sanitize_ue4m3x4(sblk[0]);
    const uint4 q0 = make_uint4(sblk[1], sblk[2], sblk[3], sblk[4]);
    const uint4 q1 = make_uint4(sblk[5], sblk[6], sblk[7], sblk[8]);

    // SoA layout: contiguous qs [M][NB*32] at mat_off, contiguous sanitized d [M][NB*4] at mat_off + kNvfp4QsBytes.
    uint4* __restrict__ d_qs = reinterpret_cast<uint4*>(dst + mat_off + (size_t) rem * 32u);
    d_qs[0] = q0;
    d_qs[1] = q1;
    *reinterpret_cast<uint32_t*>(dst + mat_off + kNvfp4QsBytes + (size_t) rem * 4u) = d4;

    if (tid_g == 0) {
        *reinterpret_cast<uint4*>(dst + kNvfp4TailOff) = *reinterpret_cast<const uint4*>(src + kNvfp4TailOff);
        for (size_t off = kNvfp4BlobBytes; off < expert_stride; off += 4) {
            *reinterpret_cast<uint32_t*>(dst + off) = 0u;
        }
    }
}

// ---- 1b. Q8_0 -> Official NVFP4 SoA Quantization Kernels (Coda Layers) ------------------------------------------

__device__ __forceinline__ float ue4m3_fn_to_f32(uint8_t c) {
    const uint32_t v = c & 0x7Fu;
    if (v == 0u || v == 0x7Fu) return 0.0f;
    const uint32_t e = v >> 3;
    const uint32_t m = v & 7u;
    if (e == 0u) return ldexpf(static_cast<float>(m) * 0.125f, -6);
    return ldexpf(1.0f + static_cast<float>(m) * 0.125f, static_cast<int>(e) - 7);
}

__device__ __forceinline__ uint8_t f32_to_ue4m3_fn(float x) {
    if (!(x > 0.0f)) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    const uint32_t u = __float_as_uint(x);
    const int exp_f = static_cast<int>((u >> 23) & 0xFFu) - 127;
    if (exp_f < -6) {
        const int q = __float2int_rn(x * 512.0f);
        return static_cast<uint8_t>(q <= 0 ? 0 : (q >= 8 ? 8 : q));
    }
    const uint32_t mant = u & 0x7FFFFFu;
    const uint32_t m3 = mant >> 20;
    const uint32_t rem = mant & 0xFFFFFu;
    uint32_t code = (static_cast<uint32_t>(exp_f + 7) << 3) | m3;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u) != 0u)) {
        ++code;
    }
    return static_cast<uint8_t>(code >= 0x7Fu ? 0x7Eu : code);
}

__device__ __forceinline__ uint32_t f32_to_e2m1_ties_even(float x) {
    const float a = fabsf(x);
    const uint32_t c = (a <= 0.25f) ? 0u
                     : (a < 0.75f)  ? 1u
                     : (a <= 1.25f) ? 2u
                     : (a < 1.75f)  ? 3u
                     : (a <= 2.5f)  ? 4u
                     : (a < 3.5f)   ? 5u
                     : (a <= 5.0f)  ? 6u
                                    : 7u;
    return c | ((x < 0.0f && c != 0u) ? 8u : 0u);
}

// Grid = (3, n_expert, 1), Block = (256, 1, 1): computes per-matrix FP32 global scale s_mat = amax / (6 * 448).
__global__ void __launch_bounds__(256) q8_0_experts_nvfp4_amax_kernel(
        const uint8_t* __restrict__ src_base, size_t src_stride, size_t src_up_off, size_t src_down_off,
        uint8_t* __restrict__ dst_base, size_t dst_stride) {
    __shared__ float warp_max[8];
    const int m = static_cast<int>(blockIdx.x);   // 0=gate, 1=up, 2=down
    const int e = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const size_t src_off = (m == 0) ? 0u : (m == 1 ? src_up_off : src_down_off);
    const uint8_t* __restrict__ src_mat = src_base + static_cast<size_t>(e) * src_stride + src_off;
    uint8_t* __restrict__ dst_e = dst_base + static_cast<size_t>(e) * dst_stride;

    constexpr int kQ8MatBlocks = kMatBlocks * 2;   // 82,944 Q8_0 blocks per matrix
    float local_amax = 0.0f;
    for (int b = tid; b < kQ8MatBlocks; b += 256) {
        const uint8_t* blk = src_mat + static_cast<size_t>(b) * 34u;
        const uint16_t dh_u16 = *reinterpret_cast<const uint16_t*>(blk);
        const float d = fabsf(__half2float(__builtin_bit_cast(half, dh_u16)));
        if (isfinite(d) && d > 0.0f) {
            int qmax = 0;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint16_t pair = *reinterpret_cast<const uint16_t*>(blk + 2 + j * 2);
                const int q0 = static_cast<int>(static_cast<int8_t>(pair & 0xFFu));
                const int q1 = static_cast<int>(static_cast<int8_t>(pair >> 8));
                qmax = max(qmax, max(abs(q0), abs(q1)));
            }
            local_amax = fmaxf(local_amax, d * static_cast<float>(qmax));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor(local_amax, off));
    }
    if ((tid & 31) == 0) warp_max[tid >> 5] = local_amax;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? warp_max[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor(v, off));
        }
        if (tid == 0) {
            float* tail = reinterpret_cast<float*>(dst_e + kNvfp4TailOff);
            tail[m] = (v > 0.0f) ? (v / (6.0f * 448.0f)) : 1.0f;
            if (m == 0) {
                tail[3] = 0.0f;
                for (size_t off = kNvfp4BlobBytes; off < dst_stride; off += 4) {
                    *reinterpret_cast<uint32_t*>(dst_e + off) = 0u;
                }
            }
        }
    }
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t u) {
    const uint32_t bits = (u == 0xFFu) ? 0u : ((u == 0u) ? 0x00400000u : (static_cast<uint32_t>(u) << 23));
    return __builtin_bit_cast(float, bits);
}

__device__ __forceinline__ float e4m3fn_to_f32(uint8_t c) {
    const uint32_t e = (c >> 3) & 0xFu;
    const uint32_t m = c & 7u;
    if (e == 0u) {
        if (m == 0u) return 0.0f;
        const float mag = static_cast<float>(m) * (1.0f / 512.0f);
        return (c & 0x80u) ? -mag : mag;
    }
    if (e == 15u && m == 7u) return 0.0f;
    const uint32_t s = static_cast<uint32_t>(c & 0x80u) << 24;
    return __builtin_bit_cast(float, s | ((e + 120u) << 23) | (m << 20));
}

template <int QUANT_MODE>
__device__ __forceinline__ uint8_t pack_nvfp4_16(const float* vp, float gs, uint2& out_w) {
    float mabs = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) mabs = fmaxf(mabs, fabsf(vp[j]));
    uint8_t sb_byte = 0u;
    if (mabs > 0.0f && gs > 0.0f) {
        const uint8_t sb_rtn = f32_to_ue4m3_fn(mabs / (6.0f * gs));
        if constexpr (QUANT_MODE == 0) {
            sb_byte = (sb_rtn > 0u) ? sb_rtn : 1u;
        } else if constexpr (QUANT_MODE == 1) {
            uint8_t sb_ceil = sb_rtn;
            if (ue4m3_fn_to_f32(sb_ceil) * (6.0f * gs) < mabs && sb_ceil < 0x7Eu) {
                ++sb_ceil;
            }
            sb_byte = (sb_ceil > 0u) ? sb_ceil : 1u;
        } else {
            static constexpr float kE2M1Mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
            const int lo_c = (sb_rtn > 1u) ? static_cast<int>(sb_rtn) : 1;
            const int hi_c = (sb_rtn < 0x7Eu) ? static_cast<int>(sb_rtn) + 1 : 0x7E;
            uint8_t best_c = (sb_rtn > 0u) ? sb_rtn : 1u;
            float best_err = 1e30f;
            for (int cand = lo_c; cand <= hi_c; ++cand) {
                const float sc_c = ue4m3_fn_to_f32(static_cast<uint8_t>(cand)) * gs;
                const float inv_c = 1.0f / sc_c;
                float err = 0.0f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint32_t q = f32_to_e2m1_ties_even(vp[j] * inv_c);
                    const float mag = kE2M1Mag[q & 7u];
                    const float dq = (q & 8u) ? (-mag * sc_c) : (mag * sc_c);
                    const float d = vp[j] - dq;
                    err = fmaf(d, d, err);
                }
                if (err < best_err) {
                    best_err = err;
                    best_c = static_cast<uint8_t>(cand);
                }
            }
            sb_byte = best_c;
        }
    }
    const float sd = ue4m3_fn_to_f32(sb_byte);
    const float inv = (sd > 0.0f && gs > 0.0f) ? (1.0f / (sd * gs)) : 0.0f;
    uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t b0 = f32_to_e2m1_ties_even(vp[j] * inv) |
                            (f32_to_e2m1_ties_even(vp[j + 8] * inv) << 4);
        const uint32_t b1 = f32_to_e2m1_ties_even(vp[j + 4] * inv) |
                            (f32_to_e2m1_ties_even(vp[j + 12] * inv) << 4);
        w0 |= b0 << (8 * j);
        w1 |= b1 << (8 * j);
    }
    out_w = make_uint2(w0, w1);
    return sb_byte;
}

// Grid = (486, n_expert, 1), Block = (256, 1, 1): 1 thread per 64-weight NVFP4 SoA block across Gate/Up/Down.
// QUANT_MODE: 0 = pure UE4M3 RTN (no clipping), 1 = ceiling UE4M3 (zero clipping), 2 = non-clipping 2-cand MSE.
template <int QUANT_MODE>
__global__ void __launch_bounds__(256) q8_0_experts_to_nvfp4_soa_kernel(
        const uint8_t* __restrict__ src_base, size_t src_stride, size_t src_up_off, size_t src_down_off,
        uint8_t* __restrict__ dst_base, size_t dst_stride) {
    const int e = static_cast<int>(blockIdx.y);
    const int tid_g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int m = tid_g / kMatBlocks;   // 0=gate, 1=up, 2=down
    const int rem = tid_g - m * kMatBlocks;

    const size_t src_off = (m == 0) ? 0u : (m == 1 ? src_up_off : src_down_off);
    const uint8_t* __restrict__ src_mat = src_base + static_cast<size_t>(e) * src_stride + src_off;
    uint8_t* __restrict__ dst_e = dst_base + static_cast<size_t>(e) * dst_stride;
    const size_t dst_mat_off = static_cast<size_t>(m) * kNvfp4MatrixBytes;
    const float gs = reinterpret_cast<const float*>(dst_e + kNvfp4TailOff)[m];

    uint32_t d4 = 0u;
#pragma unroll
    for (int half_i = 0; half_i < 2; ++half_i) {
        const int q_idx = rem * 2 + half_i;
        const uint8_t* blk = src_mat + static_cast<size_t>(q_idx) * 34u;
        const uint16_t dh_u16 = *reinterpret_cast<const uint16_t*>(blk);
        const float d_q8_raw = __half2float(__builtin_bit_cast(half, dh_u16));
        const float d_q8 = isfinite(d_q8_raw) ? d_q8_raw : 0.0f;

        float vals[32];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint16_t pair = *reinterpret_cast<const uint16_t*>(blk + 2 + j * 2);
            vals[2 * j + 0] = d_q8 * static_cast<float>(static_cast<int8_t>(pair & 0xFFu));
            vals[2 * j + 1] = d_q8 * static_cast<float>(static_cast<int8_t>(pair >> 8));
        }

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int sb = half_i * 2 + sub;
            uint2 w_out{};
            const uint8_t sb_byte = pack_nvfp4_16<QUANT_MODE>(vals + sub * 16, gs, w_out);
            d4 |= static_cast<uint32_t>(sb_byte) << (8 * sb);
            *reinterpret_cast<uint2*>(dst_e + dst_mat_off + static_cast<size_t>(rem) * 32u + sb * 8) = w_out;
        }
    }
    *reinterpret_cast<uint32_t*>(dst_e + dst_mat_off + kNvfp4QsBytes + static_cast<size_t>(rem) * 4u) = d4;
}

// Grid = (3, n_expert, 1), Block = (256, 1, 1): computes per-matrix FP32 global scale s_mat = amax / (6 * 448) from MXFP8.
__global__ void __launch_bounds__(256) mxfp8_experts_nvfp4_amax_kernel(
        const uint8_t* __restrict__ src_base, size_t src_stride, size_t src_up_off, size_t src_down_off,
        uint8_t* __restrict__ dst_base, size_t dst_stride) {
    __shared__ float warp_max[8];
    const int m = static_cast<int>(blockIdx.x);   // 0=gate, 1=up, 2=down
    const int e = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const size_t src_off = (m == 0) ? 0u : (m == 1 ? src_up_off : src_down_off);
    const uint8_t* __restrict__ src_mat = src_base + static_cast<size_t>(e) * src_stride + src_off;
    uint8_t* __restrict__ dst_e = dst_base + static_cast<size_t>(e) * dst_stride;

    constexpr int kMxfp8MatBlocks = kMatBlocks / 2;   // 20,736 MXFP8 (128-weight) blocks per matrix
    float local_amax = 0.0f;
    for (int b = tid; b < kMxfp8MatBlocks; b += 256) {
        const uint8_t* blk = src_mat + static_cast<size_t>(b) * 132u;
        const uint32_t d4 = *reinterpret_cast<const uint32_t*>(blk);
        const uint8_t* qs = blk + 4;
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const float d = ue8m0_to_f32(static_cast<uint8_t>((d4 >> (8 * sb)) & 0xFFu));
            if (d > 0.0f) {
                float qmax = 0.0f;
                const uint32_t* q4 = reinterpret_cast<const uint32_t*>(qs + sb * 32);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t w = q4[j];
                    qmax = fmaxf(qmax, fabsf(e4m3fn_to_f32(static_cast<uint8_t>(w & 0xFFu))));
                    qmax = fmaxf(qmax, fabsf(e4m3fn_to_f32(static_cast<uint8_t>((w >> 8) & 0xFFu))));
                    qmax = fmaxf(qmax, fabsf(e4m3fn_to_f32(static_cast<uint8_t>((w >> 16) & 0xFFu))));
                    qmax = fmaxf(qmax, fabsf(e4m3fn_to_f32(static_cast<uint8_t>((w >> 24) & 0xFFu))));
                }
                local_amax = fmaxf(local_amax, d * qmax);
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor(local_amax, off));
    }
    if ((tid & 31) == 0) warp_max[tid >> 5] = local_amax;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? warp_max[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor(v, off));
        }
        if (tid == 0) {
            float* tail = reinterpret_cast<float*>(dst_e + kNvfp4TailOff);
            tail[m] = (v > 0.0f) ? (v / (6.0f * 448.0f)) : 1.0f;
            if (m == 0) {
                tail[3] = 0.0f;
                for (size_t off = kNvfp4BlobBytes; off < dst_stride; off += 4) {
                    *reinterpret_cast<uint32_t*>(dst_e + off) = 0u;
                }
            }
        }
    }
}

// Grid = (486, n_expert, 1), Block = (256, 1, 1): 1 thread per 64-weight NVFP4 SoA block from MXFP8 (132B/128w).
template <int QUANT_MODE>
__global__ void __launch_bounds__(256) mxfp8_experts_to_nvfp4_soa_kernel(
        const uint8_t* __restrict__ src_base, size_t src_stride, size_t src_up_off, size_t src_down_off,
        uint8_t* __restrict__ dst_base, size_t dst_stride) {
    const int e = static_cast<int>(blockIdx.y);
    const int tid_g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int m = tid_g / kMatBlocks;   // 0=gate, 1=up, 2=down
    const int rem = tid_g - m * kMatBlocks;

    const size_t src_off = (m == 0) ? 0u : (m == 1 ? src_up_off : src_down_off);
    const uint8_t* __restrict__ src_mat = src_base + static_cast<size_t>(e) * src_stride + src_off;
    uint8_t* __restrict__ dst_e = dst_base + static_cast<size_t>(e) * dst_stride;
    const size_t dst_mat_off = static_cast<size_t>(m) * kNvfp4MatrixBytes;
    const float gs = reinterpret_cast<const float*>(dst_e + kNvfp4TailOff)[m];

    const int mx_idx = rem >> 1;
    const int half_i = rem & 1;
    const uint8_t* blk = src_mat + static_cast<size_t>(mx_idx) * 132u;
    const uint32_t d4_mx = *reinterpret_cast<const uint32_t*>(blk);

    uint32_t d4 = 0u;
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int sb_mx = half_i * 2 + sub;
        const float d_mx = ue8m0_to_f32(static_cast<uint8_t>((d4_mx >> (8 * sb_mx)) & 0xFFu));
        const uint32_t* q4 = reinterpret_cast<const uint32_t*>(blk + 4 + sb_mx * 32);
        float vals[32];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t w = q4[j];
            vals[4 * j + 0] = d_mx * e4m3fn_to_f32(static_cast<uint8_t>(w & 0xFFu));
            vals[4 * j + 1] = d_mx * e4m3fn_to_f32(static_cast<uint8_t>((w >> 8) & 0xFFu));
            vals[4 * j + 2] = d_mx * e4m3fn_to_f32(static_cast<uint8_t>((w >> 16) & 0xFFu));
            vals[4 * j + 3] = d_mx * e4m3fn_to_f32(static_cast<uint8_t>((w >> 24) & 0xFFu));
        }
#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
            const int sb = sub * 2 + h16;
            uint2 w_out{};
            const uint8_t sb_byte = pack_nvfp4_16<QUANT_MODE>(vals + h16 * 16, gs, w_out);
            d4 |= static_cast<uint32_t>(sb_byte) << (8 * sb);
            *reinterpret_cast<uint2*>(dst_e + dst_mat_off + static_cast<size_t>(rem) * 32u + sb * 8) = w_out;
        }
    }
    *reinterpret_cast<uint32_t*>(dst_e + dst_mat_off + kNvfp4QsBytes + static_cast<size_t>(rem) * 4u) = d4;
}

// ---- 2. SoA NVFP4 Grouped GU Decode Kernel (0 LDS, sub8, native SADDR, d64 pack, peeled k=8) -------------------

struct Q81Raw {
    u32x4_t b0;   // [ds, qs0, qs1, qs2]
    u32x4_t b1;   // [qs3, qs4, qs5, qs6]
    uint32_t b2;  // [qs7]
};

__device__ __forceinline__ Q81Raw load_q81_saddr(gptr_u8 xp, uint32_t voff_x) {
    Q81Raw r;
    r.b0 = load_u4_a4_saddr(xp, voff_x, 0u);
    r.b1 = load_u4_a4_saddr(xp, voff_x, 16u);
    r.b2 = load_u32_saddr(xp, voff_x, 32u);
    return r;
}

__device__ __forceinline__ float dot32_i8_q81_raw(const int (&v)[8], f32x2_t d2, const Q81Raw& r, float acc) {
    const float dy = __low2float(__builtin_bit_cast(half2, r.b0[0]));
    int s0 = 0, s1 = 0;
    s0 = __dp4a(v[0], static_cast<int>(r.b0[1]), s0);
    s0 = __dp4a(v[1], static_cast<int>(r.b0[2]), s0);
    s0 = __dp4a(v[2], static_cast<int>(r.b0[3]), s0);
    s0 = __dp4a(v[3], static_cast<int>(r.b1[0]), s0);
    s1 = __dp4a(v[4], static_cast<int>(r.b1[1]), s1);
    s1 = __dp4a(v[5], static_cast<int>(r.b1[2]), s1);
    s1 = __dp4a(v[6], static_cast<int>(r.b1[3]), s1);
    s1 = __dp4a(v[7], static_cast<int>(r.b2), s1);
    return fmaf(dy, fmaf(d2[0], static_cast<float>(s0), d2[1] * static_cast<float>(s1)), acc);
}

template <int NC>
__device__ __forceinline__ void gu_kloop_nc(
        gptr_u8 s_qs_base, uint32_t voff_qs0,
        u32x2_a8 d_lo, u32x2_a8 d_hi, uint32_t d_last,
        const gptr_u8 (&xp)[NC],
        int row_lane0, int sl, float (&acc)[NC]) {
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    uint32_t voff_qs = voff_qs0;
    asm("" : "+v"(voff_qs));
    u32x4_t wq_cur = load_u4_saddr(s_qs_base, voff_qs);
    voff_qs += 128u;
    uint32_t voff_x = static_cast<uint32_t>(sl * 36);

    // k = 0..7: opaque voff barrier preserves native SADDR (0 VGPR ptrs, 0 v_add_co);
    // xr0 overlaps wq_cur decode, and unconditional wq_nxt prefetch overlaps final c dot + next unpack.
#pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        asm("" : "+v"(voff_qs), "+v"(voff_x));
        const u32x2_a8 d_use = (k < 4) ? d_lo : d_hi;
        const f32x2_t d2 = unpack_d64_scale(d_use, k & 3, row_lane0, sl);

        if constexpr (NC == 1) {
            const Q81Raw xr0 = load_q81_saddr(xp[0], voff_x);
            __builtin_amdgcn_sched_barrier(0);
            const u32x4_t wq_nxt = load_u4_saddr(s_qs_base, voff_qs);
            __builtin_amdgcn_sched_barrier(0);
            int v[8];
            decode_nvfp4_u4_to_i8(wq_cur, v);
            acc[0] = dot32_i8_q81_raw(v, d2, xr0, acc[0]);
            wq_cur = wq_nxt;
        } else {
            const Q81Raw xr0 = load_q81_saddr(xp[0], voff_x);
            __builtin_amdgcn_sched_barrier(0);
            int v[8];
            decode_nvfp4_u4_to_i8(wq_cur, v);
            acc[0] = dot32_i8_q81_raw(v, d2, xr0, acc[0]);
            asm volatile("" : "+v"(voff_x), "+v"(acc[0]));
#pragma unroll
            for (int c = 1; c < NC - 1; ++c) {
                const Q81Raw xrc = load_q81_saddr(xp[c], voff_x);
                acc[c] = dot32_i8_q81_raw(v, d2, xrc, acc[c]);
                asm volatile("" : "+v"(voff_x), "+v"(acc[c]));
            }
            const Q81Raw xrl = load_q81_saddr(xp[NC - 1], voff_x);
            __builtin_amdgcn_sched_barrier(0);
            const u32x4_t wq_nxt = load_u4_saddr(s_qs_base, voff_qs);
            __builtin_amdgcn_sched_barrier(0);
            acc[NC - 1] = dot32_i8_q81_raw(v, d2, xrl, acc[NC - 1]);
            wq_cur = wq_nxt;
        }
        voff_qs += 128u;
        voff_x += 288u;
    }

    // Peeled k = 8: no prefetch, uses preloaded d_last directly.
    {
        asm("" : "+v"(voff_x));
        const Q81Raw xr0 = load_q81_saddr(xp[0], voff_x);
        int v[8];
        decode_nvfp4_u4_to_i8(wq_cur, v);
        const f32x2_t d2 = __builtin_amdgcn_cvt_pk_f32_fp8(d_last, false);
        acc[0] = dot32_i8_q81_raw(v, d2, xr0, acc[0]);
        if constexpr (NC > 1) {
            asm volatile("" : "+v"(voff_x), "+v"(acc[0]));
#pragma unroll
            for (int c = 1; c < NC; ++c) {
                const Q81Raw xrc = load_q81_saddr(xp[c], voff_x);
                acc[c] = dot32_i8_q81_raw(v, d2, xrc, acc[c]);
                if constexpr (NC >= 4) asm volatile("" : "+v"(voff_x), "+v"(acc[c]));
            }
        }
    }
}

// Grid = (144, cap_groups, 1), Block = (128, 1, 1) -> 16 rows/CTA, 8 lanes/row, 0 LDS, 0 barriers.
__global__ void __launch_bounds__(128, 8) nvfp4_soa_gu_hip_kernel(
        const unsigned long long* __restrict__ grp_ptr,
        const int32_t* __restrict__ grp_start,
        const int32_t* __restrict__ n_groups,
        const int32_t* __restrict__ ent_tok,
        const Q81* __restrict__ x_q8_1,
        float* __restrict__ gate_out,
        float* __restrict__ up_out) {
    const int ng = *n_groups;
    const int bx = (int) blockIdx.x;
    const int is_up = (bx >= 72) ? 1 : 0;
    const int cta_row0 = (is_up ? (bx - 72) : bx) * 16;
    const int tid = (int) threadIdx.x;
    const int local_row = tid >> 3;           // 0..15
    const int sl = tid & 7;                   // 0..7
    const int row_lane0 = (tid & 31) & ~7;
    const size_t mat_off = is_up ? kNvfp4UpOff : 0u;
    const size_t cta_qs_off = mat_off + (size_t) cta_row0 * (size_t) (kE / 2);
    const size_t cta_d_off = mat_off + kNvfp4QsBytes + (size_t) cta_row0 * (size_t) (kE / 16);
    float* __restrict__ dst_mat = is_up ? up_out : gate_out;
    const uint32_t voff_qs0 = static_cast<uint32_t>(local_row * (kE / 2) + sl * 16);
    const uint32_t voff_d64 = static_cast<uint32_t>(local_row * (kE / 16) + sl * 8);
    const uint32_t voff_dlast = static_cast<uint32_t>(local_row * (kE / 16) + 128 + sl * 2);
    const uint32_t voff_out = static_cast<uint32_t>(local_row * 4);

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const uint64_t blob = static_cast<uint64_t>(grp_ptr[g]);
        if (blob == 0ull) continue;
        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];
        const int cnt = e1 - e0;
        if (cnt <= 0) continue;

        const gptr_u8 s_tail = uniform_gptr(blob + kNvfp4TailOff + (size_t) is_up * 4u);
        const float sc = (*reinterpret_cast<const float __attribute__((address_space(1)))*>(s_tail)) * 0.5f;
        const gptr_u8 s_qs_base = uniform_gptr(blob + cta_qs_off);
        const gptr_u8 s_d_base = uniform_gptr(blob + cta_d_off);

        // Load all 144 B of row scales ONCE per group (2 x 64B full cacheline + 16B tail, native SADDR).
        uint32_t vd64 = voff_d64;
        uint32_t vdlast = voff_dlast;
        asm("" : "+v"(vd64), "+v"(vdlast));
        const u32x2_a8 d_lo = load_u2_saddr(s_d_base, vd64, 0u);
        const u32x2_a8 d_hi = load_u2_saddr(s_d_base, vd64, 64u);
        const uint32_t d_last = static_cast<uint32_t>(load_u16_saddr(s_d_base, vdlast, 0u));

        if (cnt == 1) {
            const gptr_u8 xp[1] = {uniform_gptr(x_q8_1 + (size_t) ent_tok[e0] * kEBlk32)};
            float acc[1];
            gu_kloop_nc<1>(s_qs_base, voff_qs0, d_lo, d_hi, d_last, xp, row_lane0, sl, acc);
            const float v = sub8_sum(acc[0]) * sc;
            if (sl == 0) {
                store_f32_saddr(uniform_gptr_mut(dst_mat + (size_t) e0 * kF + cta_row0), voff_out, v);
            }
        } else if (cnt == 2) {
            const gptr_u8 xp[2] = {
                uniform_gptr(x_q8_1 + (size_t) ent_tok[e0 + 0] * kEBlk32),
                uniform_gptr(x_q8_1 + (size_t) ent_tok[e0 + 1] * kEBlk32)
            };
            float acc[2];
            gu_kloop_nc<2>(s_qs_base, voff_qs0, d_lo, d_hi, d_last, xp, row_lane0, sl, acc);
            const float v0 = sub8_sum(acc[0]) * sc;
            const float v1 = sub8_sum(acc[1]) * sc;
            if (sl == 0) {
                store_f32_saddr(uniform_gptr_mut(dst_mat + (size_t) (e0 + 0) * kF + cta_row0), voff_out, v0);
                store_f32_saddr(uniform_gptr_mut(dst_mat + (size_t) (e0 + 1) * kF + cta_row0), voff_out, v1);
            }
        } else {
            for (int base = e0; base < e1; base += 4) {
                const int n = min(4, e1 - base);
                const gptr_u8 xp[4] = {
                    uniform_gptr(x_q8_1 + (size_t) ent_tok[base + 0] * kEBlk32),
                    uniform_gptr(x_q8_1 + (size_t) ent_tok[base + min(1, n - 1)] * kEBlk32),
                    uniform_gptr(x_q8_1 + (size_t) ent_tok[base + min(2, n - 1)] * kEBlk32),
                    uniform_gptr(x_q8_1 + (size_t) ent_tok[base + min(3, n - 1)] * kEBlk32)
                };
                float acc[4];
                gu_kloop_nc<4>(s_qs_base, voff_qs0, d_lo, d_hi, d_last, xp, row_lane0, sl, acc);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float v = sub8_sum(acc[c]) * sc;
                    if (sl == 0 && c < n) {
                        store_f32_saddr(uniform_gptr_mut(dst_mat + (size_t) (base + c) * kF + cta_row0), voff_out, v);
                    }
                }
            }
        }
    }
}

// ---- 3. Vectorized 1x-per-Entry Softcapped SwiGLU + SoA q8_1 Kernel (Bit-Exact to iq_kernels.cu) ---------------

__device__ __forceinline__ float swiglu_softcap_scalar(float g, float u, float cg, float cu, bool use_cap) {
    if (use_cap) {
        return __fmul_rn(__fmul_rn(cg * fast_tanhf_exact(g / cg), 1.0f / (1.0f + __expf(-g))),
                         cu * fast_tanhf_exact(u / cu));
    }
    return __fmul_rn(g / (1.0f + __expf(-g)), u);
}

__device__ __forceinline__ void swiglu_softcap_q8_1_soa_body(
        uint32_t blocks_per_cta,
        const float* __restrict__ gate,
        const float* __restrict__ up,
        const int32_t* __restrict__ grp_start,
        const int32_t* __restrict__ n_groups,
        float cg,
        float cu,
        int8_t* __restrict__ hq,
        float* __restrict__ hd) {
    const uint32_t lo_blk = static_cast<uint32_t>(grp_start[0] * kFBlk32);
    const uint32_t hi_blk = static_cast<uint32_t>(grp_start[*n_groups] * kFBlk32);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t blk = lo_blk + static_cast<uint32_t>(blockIdx.x) * blocks_per_cta + (tid >> 3);
    if (blk >= hi_blk) return;

    const uint32_t sl = tid & 7u;
    const uint32_t vec_idx = blk * 8u + sl;         // float4 index
    const uint32_t f4_voff = vec_idx * 16u;
    const gptr_u8 g_base = uniform_gptr(gate);
    const gptr_u8 u_base = uniform_gptr(up);

    const f32x4_t gv = *reinterpret_cast<const f32x4_t __attribute__((address_space(1)))*>(g_base + f4_voff);
    const f32x4_t uv = *reinterpret_cast<const f32x4_t __attribute__((address_space(1)))*>(u_base + f4_voff);

    const bool use_cap = (cg > 0.0f);
    const float h0 = swiglu_softcap_scalar(gv[0], uv[0], cg, cu, use_cap);
    const float h1 = swiglu_softcap_scalar(gv[1], uv[1], cg, cu, use_cap);
    const float h2 = swiglu_softcap_scalar(gv[2], uv[2], cg, cu, use_cap);
    const float h3 = swiglu_softcap_scalar(gv[3], uv[3], cg, cu, use_cap);

    float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
    amax = sub8_max(amax);

    const float d = basalt::kernels::q8_1_finite(amax / 127.0f);
    const uint32_t q0 = static_cast<uint8_t>(basalt::kernels::q8_1_quant(h0, d, amax));
    const uint32_t q1 = static_cast<uint8_t>(basalt::kernels::q8_1_quant(h1, d, amax));
    const uint32_t q2 = static_cast<uint8_t>(basalt::kernels::q8_1_quant(h2, d, amax));
    const uint32_t q3 = static_cast<uint8_t>(basalt::kernels::q8_1_quant(h3, d, amax));
    const uint32_t packed = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);

    store_u32_saddr(uniform_gptr_mut(hq), vec_idx * 4u, packed);
    if (sl == 0u) {
        store_f32_saddr(uniform_gptr_mut(hd), blk * 4u, __half2float(__float2half(d)));
    }
}

// Grid = (cap_entries * 9, 1, 1), Block = (32, 1, 1): 4 q8_1 blocks/CTA, 8 lanes/block (4 floats/lane = float4).
// 128B full-cacheline float4 loads, 4x ILP on divisions, 3-step ds_swizzle_b32 amax, packed uint32_t store (0 b8 stores).
__global__ void __launch_bounds__(32, 16) swiglu_softcap_q8_1_soa_kernel(
        const float* __restrict__ gate,
        const float* __restrict__ up,
        const int32_t* __restrict__ grp_start,
        const int32_t* __restrict__ n_groups,
        float cg,
        float cu,
        int8_t* __restrict__ hq,
        float* __restrict__ hd) {
    swiglu_softcap_q8_1_soa_body(4u, gate, up, grp_start, n_groups, cg, cu, hq, hd);
}

// Grid = ((cap_entries * 9 + 3) / 4, 1, 1), Block = (128, 1, 1): 16 q8_1 blocks/CTA, 8 lanes/block (4 floats/lane = float4).
__global__ void __launch_bounds__(128, 8) swiglu_softcap_q8_1_soa_b128_kernel(
        const float* __restrict__ gate,
        const float* __restrict__ up,
        const int32_t* __restrict__ grp_start,
        const int32_t* __restrict__ n_groups,
        float cg,
        float cu,
        int8_t* __restrict__ hq,
        float* __restrict__ hd) {
    swiglu_softcap_q8_1_soa_body(16u, gate, up, grp_start, n_groups, cg, cu, hq, hd);
}

// ---- 4. 0-LDS sub8 SADDR SoA NVFP4 DN Decode Kernel (128B full-cacheline, d64 pack, peeled k=4) ----------------

struct HqRaw {
    u32x4_t q0;
    u32x4_t q1;
    float dy;
};

__device__ __forceinline__ HqRaw load_hq_saddr(gptr_u8 hqp, gptr_u8 hdp, uint32_t voff_hq, uint32_t voff_hd) {
    HqRaw r;
    r.q0 = load_u4_saddr(hqp, voff_hq, 0u);
    r.q1 = load_u4_saddr(hqp, voff_hq, 16u);
    r.dy = load_f32_saddr(hdp, voff_hd, 0u);
    return r;
}

__device__ __forceinline__ float dot32_i8_hq_raw(const int (&v)[8], f32x2_t d2, const HqRaw& r, float acc) {
    int s0 = 0, s1 = 0;
    s0 = __dp4a(v[0], static_cast<int>(r.q0[0]), s0);
    s0 = __dp4a(v[1], static_cast<int>(r.q0[1]), s0);
    s0 = __dp4a(v[2], static_cast<int>(r.q0[2]), s0);
    s0 = __dp4a(v[3], static_cast<int>(r.q0[3]), s0);
    s1 = __dp4a(v[4], static_cast<int>(r.q1[0]), s1);
    s1 = __dp4a(v[5], static_cast<int>(r.q1[1]), s1);
    s1 = __dp4a(v[6], static_cast<int>(r.q1[2]), s1);
    s1 = __dp4a(v[7], static_cast<int>(r.q1[3]), s1);
    return fmaf(r.dy, fmaf(d2[0], static_cast<float>(s0), d2[1] * static_cast<float>(s1)), acc);
}

template <int NC>
__device__ __forceinline__ void dn_kloop_nc(
        gptr_u8 s_qs_base, uint32_t voff_qs0,
        u32x2_a8 d64, uint32_t d_last,
        const gptr_u8 (&hqp)[NC], const gptr_u8 (&hdp)[NC],
        int row_lane0, int sl, float (&acc)[NC]) {
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    uint32_t voff_qs = voff_qs0;
    asm("" : "+v"(voff_qs));
    u32x4_t wq_cur = load_u4_saddr(s_qs_base, voff_qs);
    voff_qs += 128u;
    uint32_t voff_hq = static_cast<uint32_t>(sl * 32);
    uint32_t voff_hd = static_cast<uint32_t>(sl * 4);
    const uint32_t q4_sub = static_cast<uint32_t>((sl & 4) << 4);

    // k = 0..3 (j = 0..31): all 8 lanes active, 128B full-cacheline SADDR qs loads, unconditional prefetch incl. k=4.
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
        asm("" : "+v"(voff_qs), "+v"(voff_hq), "+v"(voff_hd));
        const f32x2_t d2 = unpack_d64_scale(d64, k, row_lane0, sl);
        const uint32_t nxt_qoff = (k == 3) ? (voff_qs - q4_sub) : voff_qs;

        if constexpr (NC == 1) {
            const HqRaw hr0 = load_hq_saddr(hqp[0], hdp[0], voff_hq, voff_hd);
            __builtin_amdgcn_sched_barrier(0);
            const u32x4_t wq_nxt = load_u4_saddr(s_qs_base, nxt_qoff);
            __builtin_amdgcn_sched_barrier(0);
            int v[8];
            decode_nvfp4_u4_to_i8(wq_cur, v);
            acc[0] = dot32_i8_hq_raw(v, d2, hr0, acc[0]);
            wq_cur = wq_nxt;
        } else {
            const HqRaw hr0 = load_hq_saddr(hqp[0], hdp[0], voff_hq, voff_hd);
            __builtin_amdgcn_sched_barrier(0);
            int v[8];
            decode_nvfp4_u4_to_i8(wq_cur, v);
            acc[0] = dot32_i8_hq_raw(v, d2, hr0, acc[0]);
            asm volatile("" : "+v"(voff_hq), "+v"(voff_hd), "+v"(acc[0]));
#pragma unroll
            for (int c = 1; c < NC - 1; ++c) {
                const HqRaw hrc = load_hq_saddr(hqp[c], hdp[c], voff_hq, voff_hd);
                acc[c] = dot32_i8_hq_raw(v, d2, hrc, acc[c]);
                asm volatile("" : "+v"(voff_hq), "+v"(voff_hd), "+v"(acc[c]));
            }
            const HqRaw hrl = load_hq_saddr(hqp[NC - 1], hdp[NC - 1], voff_hq, voff_hd);
            __builtin_amdgcn_sched_barrier(0);
            const u32x4_t wq_nxt = load_u4_saddr(s_qs_base, nxt_qoff);
            __builtin_amdgcn_sched_barrier(0);
            acc[NC - 1] = dot32_i8_hq_raw(v, d2, hrl, acc[NC - 1]);
            wq_cur = wq_nxt;
        }
        voff_qs += 128u;
        voff_hq += 256u;
        voff_hd += 32u;
    }

    // Peeled k = 4 (j = 32..35): only lanes sl < 4 hold blocks 32..35; wq_cur and d_last are already prefetched.
    if (sl < 4) {
        asm("" : "+v"(voff_hq), "+v"(voff_hd));
        const HqRaw hr0 = load_hq_saddr(hqp[0], hdp[0], voff_hq, voff_hd);
        int v[8];
        decode_nvfp4_u4_to_i8(wq_cur, v);
        const f32x2_t d2 = __builtin_amdgcn_cvt_pk_f32_fp8(d_last, false);
        acc[0] = dot32_i8_hq_raw(v, d2, hr0, acc[0]);
        if constexpr (NC > 1) {
            asm volatile("" : "+v"(voff_hq), "+v"(voff_hd), "+v"(acc[0]));
#pragma unroll
            for (int c = 1; c < NC; ++c) {
                const HqRaw hrc = load_hq_saddr(hqp[c], hdp[c], voff_hq, voff_hd);
                acc[c] = dot32_i8_hq_raw(v, d2, hrc, acc[c]);
                if constexpr (NC >= 4) asm volatile("" : "+v"(voff_hq), "+v"(voff_hd), "+v"(acc[c]));
            }
        }
    }
}

// Grid = (144, cap_groups, 1), Block = (128, 1, 1) -> 16 rows/CTA, 8 lanes/row, 0 LDS, 0 barriers.
__global__ void __launch_bounds__(128, 8) nvfp4_soa_dn_hip_kernel(
        const unsigned long long* __restrict__ grp_ptr,
        const int32_t* __restrict__ grp_start,
        const int32_t* __restrict__ n_groups,
        const int32_t* __restrict__ ent_dst,
        const int8_t* __restrict__ hq,
        const float* __restrict__ hd,
        float* __restrict__ out) {
    const int ng = *n_groups;
    const int cta_row0 = (int) blockIdx.x * 16;
    const int tid = (int) threadIdx.x;
    const int local_row = tid >> 3;           // 0..15
    const int sl = tid & 7;                   // 0..7
    const int row_lane0 = (tid & 31) & ~7;
    const size_t cta_qs_off = kNvfp4DownOff + (size_t) cta_row0 * (size_t) (kF / 2);
    const size_t cta_d_off = kNvfp4DownOff + kNvfp4QsBytes + (size_t) cta_row0 * (size_t) (kF / 16);
    const uint32_t voff_qs0 = static_cast<uint32_t>(local_row * (kF / 2) + sl * 16);
    const uint32_t voff_d64 = static_cast<uint32_t>(local_row * (kF / 16) + sl * 8);
    const uint32_t voff_dlast = static_cast<uint32_t>(local_row * (kF / 16) + 64 + (sl & 3) * 2);
    const uint32_t voff_out = static_cast<uint32_t>(local_row * 4);

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const uint64_t blob = static_cast<uint64_t>(grp_ptr[g]);
        if (blob == 0ull) continue;
        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];
        const int cnt = e1 - e0;
        if (cnt <= 0) continue;

        const gptr_u8 s_tail = uniform_gptr(blob + kNvfp4TailOff + 8u);
        const float sc = (*reinterpret_cast<const float __attribute__((address_space(1)))*>(s_tail)) * 0.5f;
        const gptr_u8 s_qs_base = uniform_gptr(blob + cta_qs_off);
        const gptr_u8 s_d_base = uniform_gptr(blob + cta_d_off);

        // Load all 72 B of row scales ONCE per group (64B coalesced + 8B tail, native SADDR).
        uint32_t vd64 = voff_d64;
        uint32_t vdlast = voff_dlast;
        asm("" : "+v"(vd64), "+v"(vdlast));
        const u32x2_a8 d64 = load_u2_saddr(s_d_base, vd64, 0u);
        const uint32_t d_last = static_cast<uint32_t>(load_u16_saddr(s_d_base, vdlast, 0u));

        if (cnt == 1) {
            const gptr_u8 hqp[1] = {uniform_gptr(hq + (size_t) e0 * kF)};
            const gptr_u8 hdp[1] = {uniform_gptr(hd + (size_t) e0 * kFBlk32)};
            float acc[1];
            dn_kloop_nc<1>(s_qs_base, voff_qs0, d64, d_last, hqp, hdp, row_lane0, sl, acc);
            const float v = sub8_sum(acc[0]) * sc;
            if (sl == 0) {
                store_f32_saddr(uniform_gptr_mut(out + (size_t) ent_dst[e0] * kE + cta_row0), voff_out, v);
            }
        } else if (cnt == 2) {
            const gptr_u8 hqp[2] = {
                uniform_gptr(hq + (size_t) (e0 + 0) * kF),
                uniform_gptr(hq + (size_t) (e0 + 1) * kF)
            };
            const gptr_u8 hdp[2] = {
                uniform_gptr(hd + (size_t) (e0 + 0) * kFBlk32),
                uniform_gptr(hd + (size_t) (e0 + 1) * kFBlk32)
            };
            float acc[2];
            dn_kloop_nc<2>(s_qs_base, voff_qs0, d64, d_last, hqp, hdp, row_lane0, sl, acc);
            const float v0 = sub8_sum(acc[0]) * sc;
            const float v1 = sub8_sum(acc[1]) * sc;
            if (sl == 0) {
                store_f32_saddr(uniform_gptr_mut(out + (size_t) ent_dst[e0 + 0] * kE + cta_row0), voff_out, v0);
                store_f32_saddr(uniform_gptr_mut(out + (size_t) ent_dst[e0 + 1] * kE + cta_row0), voff_out, v1);
            }
        } else if (cnt == 3) {
            const gptr_u8 hqp[3] = {
                uniform_gptr(hq + (size_t) (e0 + 0) * kF),
                uniform_gptr(hq + (size_t) (e0 + 1) * kF),
                uniform_gptr(hq + (size_t) (e0 + 2) * kF)
            };
            const gptr_u8 hdp[3] = {
                uniform_gptr(hd + (size_t) (e0 + 0) * kFBlk32),
                uniform_gptr(hd + (size_t) (e0 + 1) * kFBlk32),
                uniform_gptr(hd + (size_t) (e0 + 2) * kFBlk32)
            };
            float acc[3];
            dn_kloop_nc<3>(s_qs_base, voff_qs0, d64, d_last, hqp, hdp, row_lane0, sl, acc);
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const float v = sub8_sum(acc[c]) * sc;
                if (sl == 0) {
                    store_f32_saddr(uniform_gptr_mut(out + (size_t) ent_dst[e0 + c] * kE + cta_row0), voff_out, v);
                }
            }
        } else {
            for (int base = e0; base < e1; base += 4) {
                const int n = min(4, e1 - base);
                const int i1 = base + min(1, n - 1);
                const int i2 = base + min(2, n - 1);
                const int i3 = base + min(3, n - 1);
                const gptr_u8 hqp[4] = {
                    uniform_gptr(hq + (size_t) base * kF),
                    uniform_gptr(hq + (size_t) i1 * kF),
                    uniform_gptr(hq + (size_t) i2 * kF),
                    uniform_gptr(hq + (size_t) i3 * kF)
                };
                const gptr_u8 hdp[4] = {
                    uniform_gptr(hd + (size_t) base * kFBlk32),
                    uniform_gptr(hd + (size_t) i1 * kFBlk32),
                    uniform_gptr(hd + (size_t) i2 * kFBlk32),
                    uniform_gptr(hd + (size_t) i3 * kFBlk32)
                };
                float acc[4];
                dn_kloop_nc<4>(s_qs_base, voff_qs0, d64, d_last, hqp, hdp, row_lane0, sl, acc);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float v = sub8_sum(acc[c]) * sc;
                    if (sl == 0 && c < n) {
                        store_f32_saddr(uniform_gptr_mut(out + (size_t) ent_dst[base + c] * kE + cta_row0), voff_out, v);
                    }
                }
            }
        }
    }
}

// ---- 5. Fused 0-LDS-X SoA NVFP4 GU + SwiGLU + q8_1 Kernel (Block=256, 32 rows/CTA, 1024 B s_gate LDS) -----

template <int NC>
__device__ __forceinline__ void gu_swiglu_step_nc(
        uint64_t blob,
        const gptr_u8 (&xp)[NC], int base, int n_valid,
        int blk_f, float cg, float cu,
        float (&s_gate)[8][32], bool& s_gate_dirty,
        int8_t* __restrict__ hq, float* __restrict__ hd) {
    const uint32_t cta_row0 = static_cast<uint32_t>(blk_f) * 32u;
    const int tid_in = static_cast<int>(threadIdx.x);
    const int local_row = tid_in >> 3;                        // 0..31
    const int sl = tid_in & 7;                                // 0..7
    const int row_lane0 = tid_in & 24;
    const uint32_t voff_qs0 = static_cast<uint32_t>(local_row * (kE / 2) + sl * 16);
    const bool use_cap = (cg > 0.0f);

    // 2-pass Gate + Up loop (non-unrolled to share I-cache and halve SGPR pressure, 0 SGPR-to-VGPR spills).
    size_t mat_off = 0u;
#pragma clang loop unroll(disable)
    for (int pass = 0; pass < 2; ++pass) {
        const size_t cta_qs_off = mat_off + static_cast<size_t>(cta_row0) * static_cast<size_t>(kE / 2);
        const size_t cta_d_off = mat_off + kNvfp4QsBytes + static_cast<size_t>(cta_row0) * static_cast<size_t>(kE / 16);
        const gptr_u8 s_d = uniform_gptr(blob + cta_d_off);
        uint32_t vd64 = static_cast<uint32_t>(local_row * (kE / 16) + sl * 8);
        uint32_t vdlast = static_cast<uint32_t>(local_row * (kE / 16) + 128 + sl * 2);
        asm("" : "+v"(vd64), "+v"(vdlast));
        const u32x2_a8 d_lo = load_u2_saddr(s_d, vd64, 0u);
        const u32x2_a8 d_hi = load_u2_saddr(s_d, vd64, 64u);
        const uint32_t d_last = static_cast<uint32_t>(load_u16_saddr(s_d, vdlast, 0u));
        const gptr_u8 s_qs = uniform_gptr(blob + cta_qs_off);
        const gptr_u8 s_tail = uniform_gptr(blob + kNvfp4TailOff + static_cast<size_t>(pass) * 4u);
        const float sc = (*reinterpret_cast<const float __attribute__((address_space(1)))*>(s_tail)) * 0.5f;
        float acc[NC];
        gu_kloop_nc<NC>(s_qs, voff_qs0, d_lo, d_hi, d_last, xp, row_lane0, sl, acc);
        if (pass == 0) {
            if (s_gate_dirty) {
                lds_barrier();
                s_gate_dirty = false;
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float g_val = sub8_sum(acc[c]) * sc;
                if (sl == 0 && c < n_valid) {
                    s_gate[c][local_row] = g_val;
                }
            }
        } else {
#pragma clang loop unroll(disable)
            for (int c = 0; c < NC; ++c) {
                const float u_val = sub8_sum(acc[c]) * sc;
                if (sl == 0 && c < n_valid) {
                    s_gate[c][local_row] = swiglu_softcap_scalar(s_gate[c][local_row], u_val, cg, cu, use_cap);
                }
            }
        }
        mat_off = kNvfp4UpOff;
    }
    lds_barrier();

    // 3. Parallel multi-warp Q8_1 quantization: warps 0..n_valid-1 process columns in parallel
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        if (warp < n_valid) {
            const int lane = tid & 31;
            const float hv = s_gate[warp][lane];
            const float amax = warp_max_f32(fabsf(hv));
            const float d = basalt::kernels::q8_1_finite(amax / 127.0f);
            const uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(basalt::kernels::q8_1_quant(hv, d, amax)));
            const uint32_t q1 = swizzle_xor_u32<1>(q0);
            const uint32_t q2 = swizzle_xor_u32<2>(q0);
            const uint32_t q3 = swizzle_xor_u32<2>(q1);
            const int e_idx = base + warp;
            if ((lane & 3) == 0) {
                const uint32_t packed = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                store_u32_saddr(uniform_gptr_mut(hq + (size_t) e_idx * kF),
                                static_cast<uint32_t>(blk_f * 32 + lane), packed);
            }
            if (lane == 0) {
                store_f32_saddr(uniform_gptr_mut(hd + (size_t) e_idx * kFBlk32),
                                static_cast<uint32_t>(blk_f * 4), __half2float(__float2half(d)));
            }
        }
    }
    s_gate_dirty = true;
}

// Grid = (36, cap_groups, 1), Block = (256, 1, 1): 32 rows/CTA (= 1 exact q8_1 block of F=1152), 8 lanes/row.
__global__ void __launch_bounds__(256, 4) nvfp4_soa_gu_swiglu_hip_kernel(
        const unsigned long long* __restrict__ grp_ptr,
        const int32_t* __restrict__ grp_start,
        const int32_t* __restrict__ n_groups,
        const int32_t* __restrict__ ent_tok,
        const Q81* __restrict__ x_q8_1,
        float cg,
        float cu,
        int8_t* __restrict__ hq,
        float* __restrict__ hd) {
    __shared__ __align__(16) float s_gate[8][32];         // 1024 B total LDS

    const int ng = *n_groups;
    const int blk_f = (int) blockIdx.x;                   // 0..35
    bool s_gate_dirty = false;

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const uint64_t blob_raw = static_cast<uint64_t>(grp_ptr[g]);
        if (blob_raw == 0ull) continue;
        const uint32_t blob_lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(blob_raw));
        const uint32_t blob_hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(blob_raw >> 32));
        const uint64_t blob = (static_cast<uint64_t>(blob_hi) << 32) | blob_lo;
        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];
        const int cnt = e1 - e0;
        if (cnt <= 0) continue;

        if (cnt == 1) {
            const gptr_u8 xp[1] = {uniform_gptr(x_q8_1 + (size_t) ent_tok[e0] * kEBlk32)};
            gu_swiglu_step_nc<1>(blob, xp, e0, 1, blk_f, cg, cu, s_gate, s_gate_dirty, hq, hd);
        } else if (cnt == 2) {
            const gptr_u8 xp[2] = {
                uniform_gptr(x_q8_1 + (size_t) ent_tok[e0 + 0] * kEBlk32),
                uniform_gptr(x_q8_1 + (size_t) ent_tok[e0 + 1] * kEBlk32)
            };
            gu_swiglu_step_nc<2>(blob, xp, e0, 2, blk_f, cg, cu, s_gate, s_gate_dirty, hq, hd);
        } else if (cnt == 3) {
            const gptr_u8 xp[3] = {
                uniform_gptr(x_q8_1 + (size_t) ent_tok[e0 + 0] * kEBlk32),
                uniform_gptr(x_q8_1 + (size_t) ent_tok[e0 + 1] * kEBlk32),
                uniform_gptr(x_q8_1 + (size_t) ent_tok[e0 + 2] * kEBlk32)
            };
            gu_swiglu_step_nc<3>(blob, xp, e0, 3, blk_f, cg, cu, s_gate, s_gate_dirty, hq, hd);
        } else if (cnt == 4) {
            const gptr_u8 xp[4] = {
                uniform_gptr(x_q8_1 + (size_t) ent_tok[e0 + 0] * kEBlk32),
                uniform_gptr(x_q8_1 + (size_t) ent_tok[e0 + 1] * kEBlk32),
                uniform_gptr(x_q8_1 + (size_t) ent_tok[e0 + 2] * kEBlk32),
                uniform_gptr(x_q8_1 + (size_t) ent_tok[e0 + 3] * kEBlk32)
            };
            gu_swiglu_step_nc<4>(blob, xp, e0, 4, blk_f, cg, cu, s_gate, s_gate_dirty, hq, hd);
        } else {
            for (int base = e0; base < e1; base += 8) {
                const int n = min(8, e1 - base);
                const gptr_u8 xp[8] = {
                    uniform_gptr(x_q8_1 + (size_t) ent_tok[base + 0] * kEBlk32),
                    uniform_gptr(x_q8_1 + (size_t) ent_tok[base + min(1, n - 1)] * kEBlk32),
                    uniform_gptr(x_q8_1 + (size_t) ent_tok[base + min(2, n - 1)] * kEBlk32),
                    uniform_gptr(x_q8_1 + (size_t) ent_tok[base + min(3, n - 1)] * kEBlk32),
                    uniform_gptr(x_q8_1 + (size_t) ent_tok[base + min(4, n - 1)] * kEBlk32),
                    uniform_gptr(x_q8_1 + (size_t) ent_tok[base + min(5, n - 1)] * kEBlk32),
                    uniform_gptr(x_q8_1 + (size_t) ent_tok[base + min(6, n - 1)] * kEBlk32),
                    uniform_gptr(x_q8_1 + (size_t) ent_tok[base + min(7, n - 1)] * kEBlk32)
                };
                gu_swiglu_step_nc<8>(blob, xp, base, n, blk_f, cg, cu, s_gate, s_gate_dirty, hq, hd);
            }
        }
    }
}

// ---- 6. Block=256 SoA NVFP4 DN Decode Kernel (32 rows/CTA + coalesced float4 store via 1024 B LDS) -------------

template <int NC, bool WAVE_STORE>
__device__ __forceinline__ void dn_b256_step_nc(
        gptr_u8 s_qs_base,
        u32x2_a8 d64, uint32_t d_last, float sc,
        const gptr_u8 (&hqp)[NC], const gptr_u8 (&hdp)[NC],
        const int32_t* __restrict__ ent_dst, int base, int n_valid,
        int cta_row0,
        float (&s_out)[8][32], bool& s_out_dirty, float* __restrict__ out) {
    float acc[NC];
    {
        const int tid_in = static_cast<int>(threadIdx.x);
        const int local_row_in = tid_in >> 3;             // 0..31
        const int sl_in = tid_in & 7;                     // 0..7
        const int row_lane0 = (tid_in & 31) & ~7;
        const uint32_t voff_qs0 = static_cast<uint32_t>(local_row_in * (kF / 2) + sl_in * 16);
        dn_kloop_nc<NC>(s_qs_base, voff_qs0, d64, d_last, hqp, hdp, row_lane0, sl_in, acc);
    }
    __builtin_amdgcn_sched_barrier(0);
    if (s_out_dirty) {
        lds_barrier();
        s_out_dirty = false;
    }
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int local_row = tid >> 3;                   // 0..31
        const int sl = tid & 7;                           // 0..7
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = sub8_sum(acc[c]) * sc;
            if (sl == 0 && c < n_valid) {
                s_out[c][local_row] = v;
            }
        }
    }
    lds_barrier();
    if constexpr (WAVE_STORE) {
        const int tid = static_cast<int>(threadIdx.x);
        const int wave = tid >> 5;                        // 0..7 (wave-uniform on gfx1201)
        const int lane = tid & 31;                        // 0..31
        if (wave < n_valid && lane < 8) {
            const f32x4_t v = *reinterpret_cast<const f32x4_t*>(&s_out[wave][lane * 4]);
            store_f32x4_saddr(uniform_gptr_mut(out + (size_t) ent_dst[base + wave] * kE + cta_row0),
                              static_cast<uint32_t>(lane * 16), v);
        }
    } else {
        const int tid = static_cast<int>(threadIdx.x);
        if (tid < 8) {
            const uint32_t off = static_cast<uint32_t>(tid * 16);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < n_valid) {
                    const f32x4_t v = *reinterpret_cast<const f32x4_t*>(&s_out[c][tid * 4]);
                    store_f32x4_saddr(uniform_gptr_mut(out + (size_t) ent_dst[base + c] * kE + cta_row0), off, v);
                }
            }
        }
    }
    s_out_dirty = true;
}

// Grid = (72, cap_groups, 1), Block = (256, 1, 1) -> 32 rows/CTA, 8 lanes/row, 1024 B LDS coalesced float4 store.
template <bool WAVE_STORE>
__global__ void __launch_bounds__(256, 4) nvfp4_soa_dn_b256_hip_kernel(
        const unsigned long long* __restrict__ grp_ptr,
        const int32_t* __restrict__ grp_start,
        const int32_t* __restrict__ n_groups,
        const int32_t* __restrict__ ent_dst,
        const int8_t* __restrict__ hq,
        const float* __restrict__ hd,
        float* __restrict__ out) {
    __shared__ __align__(16) float s_out[8][32];          // 1024 B

    const int ng = *n_groups;
    const int cta_row0 = (int) blockIdx.x * 32;
    const size_t cta_qs_off = kNvfp4DownOff + (size_t) cta_row0 * (size_t) (kF / 2);
    const size_t cta_d_off = kNvfp4DownOff + kNvfp4QsBytes + (size_t) cta_row0 * (size_t) (kF / 16);
    bool s_out_dirty = false;

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const uint64_t blob_raw = static_cast<uint64_t>(grp_ptr[g]);
        if (blob_raw == 0ull) continue;
        const uint32_t blob_lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(blob_raw));
        const uint32_t blob_hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(blob_raw >> 32));
        const uint64_t blob = (static_cast<uint64_t>(blob_hi) << 32) | blob_lo;
        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];
        const int cnt = e1 - e0;
        if (cnt <= 0) continue;

        const gptr_u8 s_tail = uniform_gptr(blob + kNvfp4TailOff + 8u);
        const float sc = (*reinterpret_cast<const float __attribute__((address_space(1)))*>(s_tail)) * 0.5f;
        u32x2_a8 d64;
        uint32_t d_last;
        {
            const gptr_u8 s_d_base = uniform_gptr(blob + cta_d_off);
            const int tid_d = static_cast<int>(threadIdx.x);
            const int local_row_d = tid_d >> 3;           // 0..31
            const int sl_d = tid_d & 7;                   // 0..7
            uint32_t vd64 = static_cast<uint32_t>(local_row_d * (kF / 16) + sl_d * 8);
            uint32_t vdlast = static_cast<uint32_t>(local_row_d * (kF / 16) + 64 + (sl_d & 3) * 2);
            asm("" : "+v"(vd64), "+v"(vdlast));
            d64 = load_u2_saddr(s_d_base, vd64, 0u);
            d_last = static_cast<uint32_t>(load_u16_saddr(s_d_base, vdlast, 0u));
        }
        const gptr_u8 s_qs_base = uniform_gptr(blob + cta_qs_off);

        if (cnt == 1) {
            const gptr_u8 hqp[1] = {uniform_gptr(hq + (size_t) e0 * kF)};
            const gptr_u8 hdp[1] = {uniform_gptr(hd + (size_t) e0 * kFBlk32)};
            dn_b256_step_nc<1, WAVE_STORE>(s_qs_base, d64, d_last, sc,
                                           hqp, hdp, ent_dst, e0, 1, cta_row0,
                                           s_out, s_out_dirty, out);
        } else if (cnt == 2) {
            const gptr_u8 hqp[2] = {
                uniform_gptr(hq + (size_t) (e0 + 0) * kF),
                uniform_gptr(hq + (size_t) (e0 + 1) * kF)
            };
            const gptr_u8 hdp[2] = {
                uniform_gptr(hd + (size_t) (e0 + 0) * kFBlk32),
                uniform_gptr(hd + (size_t) (e0 + 1) * kFBlk32)
            };
            dn_b256_step_nc<2, WAVE_STORE>(s_qs_base, d64, d_last, sc,
                                           hqp, hdp, ent_dst, e0, 2, cta_row0,
                                           s_out, s_out_dirty, out);
        } else if (cnt == 3) {
            const gptr_u8 hqp[3] = {
                uniform_gptr(hq + (size_t) (e0 + 0) * kF),
                uniform_gptr(hq + (size_t) (e0 + 1) * kF),
                uniform_gptr(hq + (size_t) (e0 + 2) * kF)
            };
            const gptr_u8 hdp[3] = {
                uniform_gptr(hd + (size_t) (e0 + 0) * kFBlk32),
                uniform_gptr(hd + (size_t) (e0 + 1) * kFBlk32),
                uniform_gptr(hd + (size_t) (e0 + 2) * kFBlk32)
            };
            dn_b256_step_nc<3, WAVE_STORE>(s_qs_base, d64, d_last, sc,
                                           hqp, hdp, ent_dst, e0, 3, cta_row0,
                                           s_out, s_out_dirty, out);
        } else if (cnt == 4) {
            const gptr_u8 hqp[4] = {
                uniform_gptr(hq + (size_t) (e0 + 0) * kF),
                uniform_gptr(hq + (size_t) (e0 + 1) * kF),
                uniform_gptr(hq + (size_t) (e0 + 2) * kF),
                uniform_gptr(hq + (size_t) (e0 + 3) * kF)
            };
            const gptr_u8 hdp[4] = {
                uniform_gptr(hd + (size_t) (e0 + 0) * kFBlk32),
                uniform_gptr(hd + (size_t) (e0 + 1) * kFBlk32),
                uniform_gptr(hd + (size_t) (e0 + 2) * kFBlk32),
                uniform_gptr(hd + (size_t) (e0 + 3) * kFBlk32)
            };
            dn_b256_step_nc<4, WAVE_STORE>(s_qs_base, d64, d_last, sc,
                                           hqp, hdp, ent_dst, e0, 4, cta_row0,
                                           s_out, s_out_dirty, out);
        } else {
            for (int base = e0; base < e1; base += 8) {
                const int n = min(8, e1 - base);
                const int i1 = base + min(1, n - 1);
                const int i2 = base + min(2, n - 1);
                const int i3 = base + min(3, n - 1);
                const int i4 = base + min(4, n - 1);
                const int i5 = base + min(5, n - 1);
                const int i6 = base + min(6, n - 1);
                const int i7 = base + min(7, n - 1);
                const gptr_u8 hqp[8] = {
                    uniform_gptr(hq + (size_t) base * kF),
                    uniform_gptr(hq + (size_t) i1 * kF),
                    uniform_gptr(hq + (size_t) i2 * kF),
                    uniform_gptr(hq + (size_t) i3 * kF),
                    uniform_gptr(hq + (size_t) i4 * kF),
                    uniform_gptr(hq + (size_t) i5 * kF),
                    uniform_gptr(hq + (size_t) i6 * kF),
                    uniform_gptr(hq + (size_t) i7 * kF)
                };
                const gptr_u8 hdp[8] = {
                    uniform_gptr(hd + (size_t) base * kFBlk32),
                    uniform_gptr(hd + (size_t) i1 * kFBlk32),
                    uniform_gptr(hd + (size_t) i2 * kFBlk32),
                    uniform_gptr(hd + (size_t) i3 * kFBlk32),
                    uniform_gptr(hd + (size_t) i4 * kFBlk32),
                    uniform_gptr(hd + (size_t) i5 * kFBlk32),
                    uniform_gptr(hd + (size_t) i6 * kFBlk32),
                    uniform_gptr(hd + (size_t) i7 * kFBlk32)
                };
                dn_b256_step_nc<8, WAVE_STORE>(s_qs_base, d64, d_last, sc,
                                               hqp, hdp, ent_dst, base, n, cta_row0,
                                               s_out, s_out_dirty, out);
            }
        }
    }
}

int env_fuse_swiglu_mode() {
    if (const char* e = std::getenv("BASALT_NVFP4_FUSE_SWIGLU")) {
        if (e[0] == '0' && e[1] == '\0') return 0;
        if (e[0] == '1' && e[1] == '\0') return 1;
        if (e[0] == '2' && e[1] == '\0') return 2;
        if (e[0] == '3' && e[1] == '\0') return 3;
        if (e[0] != '\0') return 1;
    }
    return 3;
}

bool env_flag_default_on(const char* name) {
    if (const char* e = std::getenv(name)) {
        return !(e[0] == '0' && e[1] == '\0');
    }
    return true;
}

bool env_flag_default_off(const char* name) {
    if (const char* e = std::getenv(name)) {
        return e[0] != '\0' && !(e[0] == '0' && e[1] == '\0');
    }
    return false;
}

}  // namespace

void nvfp4_repack_layer_soa_hip(uint8_t* experts_base, size_t expert_stride, int n_expert,
                                uint8_t* tmp_buf, size_t tmp_bytes, void* stream) {
    if (!experts_base || n_expert <= 0 || expert_stride < kNvfp4BlobBytes || !tmp_buf || tmp_bytes < expert_stride) {
        basalt::log::error("basalt", "nvfp4_repack_layer_soa_hip: invalid args (n=%d stride=%zu tmp=%zu)",
                           n_expert, expert_stride, tmp_bytes);
        std::exit(1);
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int max_batch = std::max(1, std::min(n_expert, static_cast<int>(tmp_bytes / expert_stride)));
    for (int e0 = 0; e0 < n_expert; e0 += max_batch) {
        const int batch = std::min(max_batch, n_expert - e0);
        uint8_t* chunk_ptr = experts_base + (size_t) e0 * expert_stride;
        const dim3 grid(static_cast<unsigned>((3 * kMatBlocks) / 256), static_cast<unsigned>(batch), 1u);
        nvfp4_repack_experts_soa_kernel<<<grid, 256, 0, s>>>(chunk_ptr, tmp_buf, expert_stride);
        ck(cudaGetLastError(), "nvfp4_repack_experts_soa_kernel");
        ck(cudaMemcpyAsync(chunk_ptr, tmp_buf, (size_t) batch * expert_stride, cudaMemcpyDeviceToDevice, s),
           "nvfp4_repack_layer_soa copyback");
    }
}

void q8_0_experts_to_nvfp4_soa_hip(const uint8_t* src_q8, size_t src_stride, size_t src_up_off, size_t src_down_off,
                                  uint8_t* dst_nvfp4_soa, size_t dst_stride, int n_expert, void* stream,
                                  int quant_mode) {
    if (!src_q8 || !dst_nvfp4_soa || n_expert <= 0 || dst_stride < kNvfp4BlobBytes || src_up_off == 0 ||
        src_down_off <= src_up_off || quant_mode < 0 || quant_mode > 2) {
        basalt::log::error("basalt",
                           "q8_0_experts_to_nvfp4_soa_hip: invalid args (n=%d dst_stride=%zu quant_mode=%d)",
                           n_expert, dst_stride, quant_mode);
        std::exit(1);
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const dim3 g_amax(3u, static_cast<unsigned>(n_expert), 1u);
    q8_0_experts_nvfp4_amax_kernel<<<g_amax, 256, 0, s>>>(
        src_q8, src_stride, src_up_off, src_down_off, dst_nvfp4_soa, dst_stride);
    ck(cudaGetLastError(), "q8_0_experts_nvfp4_amax_kernel");
    const dim3 g_quant(static_cast<unsigned>((3 * kMatBlocks) / 256), static_cast<unsigned>(n_expert), 1u);
    switch (quant_mode) {
        case 1:
            q8_0_experts_to_nvfp4_soa_kernel<1><<<g_quant, 256, 0, s>>>(
                src_q8, src_stride, src_up_off, src_down_off, dst_nvfp4_soa, dst_stride);
            break;
        case 2:
            q8_0_experts_to_nvfp4_soa_kernel<2><<<g_quant, 256, 0, s>>>(
                src_q8, src_stride, src_up_off, src_down_off, dst_nvfp4_soa, dst_stride);
            break;
        default:
            q8_0_experts_to_nvfp4_soa_kernel<0><<<g_quant, 256, 0, s>>>(
                src_q8, src_stride, src_up_off, src_down_off, dst_nvfp4_soa, dst_stride);
            break;
    }
    ck(cudaGetLastError(), "q8_0_experts_to_nvfp4_soa_kernel");
}

void q8_0_experts_to_nvfp4_soa_hip(const uint8_t* src_q8, size_t src_stride, size_t src_up_off, size_t src_down_off,
                                  uint8_t* dst_nvfp4_soa, size_t dst_stride, int n_expert, void* stream) {
    q8_0_experts_to_nvfp4_soa_hip(src_q8, src_stride, src_up_off, src_down_off, dst_nvfp4_soa, dst_stride, n_expert,
                                  stream, 0);
}

void mxfp8_experts_to_nvfp4_soa_hip(const uint8_t* src_mxfp8, size_t src_stride, size_t src_up_off,
                                    size_t src_down_off, uint8_t* dst_nvfp4_soa, size_t dst_stride, int n_expert,
                                    void* stream, int quant_mode) {
    if (!src_mxfp8 || !dst_nvfp4_soa || n_expert <= 0 || dst_stride < kNvfp4BlobBytes || src_up_off == 0 ||
        src_down_off <= src_up_off || quant_mode < 0 || quant_mode > 2) {
        basalt::log::error("basalt",
                           "mxfp8_experts_to_nvfp4_soa_hip: invalid args (n=%d dst_stride=%zu quant_mode=%d)",
                           n_expert, dst_stride, quant_mode);
        std::exit(1);
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const dim3 g_amax(3u, static_cast<unsigned>(n_expert), 1u);
    mxfp8_experts_nvfp4_amax_kernel<<<g_amax, 256, 0, s>>>(
        src_mxfp8, src_stride, src_up_off, src_down_off, dst_nvfp4_soa, dst_stride);
    ck(cudaGetLastError(), "mxfp8_experts_nvfp4_amax_kernel");
    const dim3 g_quant(static_cast<unsigned>((3 * kMatBlocks) / 256), static_cast<unsigned>(n_expert), 1u);
    switch (quant_mode) {
        case 1:
            mxfp8_experts_to_nvfp4_soa_kernel<1><<<g_quant, 256, 0, s>>>(
                src_mxfp8, src_stride, src_up_off, src_down_off, dst_nvfp4_soa, dst_stride);
            break;
        case 2:
            mxfp8_experts_to_nvfp4_soa_kernel<2><<<g_quant, 256, 0, s>>>(
                src_mxfp8, src_stride, src_up_off, src_down_off, dst_nvfp4_soa, dst_stride);
            break;
        default:
            mxfp8_experts_to_nvfp4_soa_kernel<0><<<g_quant, 256, 0, s>>>(
                src_mxfp8, src_stride, src_up_off, src_down_off, dst_nvfp4_soa, dst_stride);
            break;
    }
    ck(cudaGetLastError(), "mxfp8_experts_to_nvfp4_soa_kernel");
}

void mxfp8_experts_to_nvfp4_soa_hip(const uint8_t* src_mxfp8, size_t src_stride, size_t src_up_off,
                                    size_t src_down_off, uint8_t* dst_nvfp4_soa, size_t dst_stride, int n_expert,
                                    void* stream) {
    mxfp8_experts_to_nvfp4_soa_hip(src_mxfp8, src_stride, src_up_off, src_down_off, dst_nvfp4_soa, dst_stride, n_expert,
                                    stream, 0);
}

void nvfp4_soa_moe_decode_hip(const unsigned long long* grp_ptr, const int32_t* grp_start,
                              const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                              int cap_groups, int cap_entries, const void* x_q8_1, void* scratch,
                              float* out, float gate_softcap, float up_softcap, void* stream) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    static const int fuse_swiglu_mode = env_fuse_swiglu_mode();
    static const bool dn_b256 = env_flag_default_on("BASALT_NVFP4_DN_B256");
    static const bool dn_b256_wave_store = env_flag_default_on("BASALT_NVFP4_DN_B256_WAVE_STORE");
    static const bool swiglu_b128 = env_flag_default_off("BASALT_NVFP4_SWIGLU_B128");
    const bool use_fused = (fuse_swiglu_mode == 0) ? false
                         : (fuse_swiglu_mode == 2) ? ((cap_entries <= 64) || (cap_groups > 32))
                         : (fuse_swiglu_mode == 3) ? ((cap_entries <= 32) || (cap_groups > 32))
                                                   : true;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const size_t fa = (((size_t) cap_entries * (size_t) kF * sizeof(float)) + 255u) & ~static_cast<size_t>(255u);
    const size_t hqa = (((size_t) cap_entries * (size_t) kF) + 255u) & ~static_cast<size_t>(255u);
    uint8_t* sb = static_cast<uint8_t*>(scratch);
    float* gate = reinterpret_cast<float*>(sb);
    float* up = reinterpret_cast<float*>(sb + fa);
    int8_t* hq = reinterpret_cast<int8_t*>(sb + 2u * fa);
    float* hd = reinterpret_cast<float*>(sb + 2u * fa + hqa);

    if (use_fused) {
        const dim3 g_gu_sw(36u, static_cast<unsigned>(cap_groups), 1u);
        nvfp4_soa_gu_swiglu_hip_kernel<<<g_gu_sw, 256, 0, s>>>(
            grp_ptr, grp_start, n_groups, ent_tok, static_cast<const Q81*>(x_q8_1),
            gate_softcap, up_softcap, hq, hd);
        ck(cudaGetLastError(), "nvfp4_soa_gu_swiglu_hip_kernel");
    } else {
        const dim3 g_gu(144u, static_cast<unsigned>(cap_groups), 1u);
        nvfp4_soa_gu_hip_kernel<<<g_gu, 128, 0, s>>>(
            grp_ptr, grp_start, n_groups, ent_tok, static_cast<const Q81*>(x_q8_1), gate, up);
        ck(cudaGetLastError(), "nvfp4_soa_gu_hip_kernel");

        if (swiglu_b128) {
            const unsigned g_sw = static_cast<unsigned>((cap_entries * 9 + 3) / 4);
            swiglu_softcap_q8_1_soa_b128_kernel<<<g_sw, 128, 0, s>>>(
                gate, up, grp_start, n_groups, gate_softcap, up_softcap, hq, hd);
            ck(cudaGetLastError(), "swiglu_softcap_q8_1_soa_b128_kernel");
        } else {
            const unsigned g_sw = static_cast<unsigned>(cap_entries * 9);
            swiglu_softcap_q8_1_soa_kernel<<<g_sw, 32, 0, s>>>(
                gate, up, grp_start, n_groups, gate_softcap, up_softcap, hq, hd);
            ck(cudaGetLastError(), "swiglu_softcap_q8_1_soa_kernel");
        }
    }

    if (dn_b256) {
        const dim3 g_dn(72u, static_cast<unsigned>(cap_groups), 1u);
        if (dn_b256_wave_store) {
            nvfp4_soa_dn_b256_hip_kernel<true><<<g_dn, 256, 0, s>>>(
                grp_ptr, grp_start, n_groups, ent_dst, hq, hd, out);
            ck(cudaGetLastError(), "nvfp4_soa_dn_b256_hip_kernel<wave_store>");
        } else {
            nvfp4_soa_dn_b256_hip_kernel<false><<<g_dn, 256, 0, s>>>(
                grp_ptr, grp_start, n_groups, ent_dst, hq, hd, out);
            ck(cudaGetLastError(), "nvfp4_soa_dn_b256_hip_kernel<serial_store>");
        }
    } else {
        const dim3 g_dn(144u, static_cast<unsigned>(cap_groups), 1u);
        nvfp4_soa_dn_hip_kernel<<<g_dn, 128, 0, s>>>(
            grp_ptr, grp_start, n_groups, ent_dst, hq, hd, out);
        ck(cudaGetLastError(), "nvfp4_soa_dn_hip_kernel");
    }
}

}  // namespace basalt::models::inkling2

#endif  // defined(BASALT_HIP)
