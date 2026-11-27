// src/models/inkling2/kernels/dflash2.cu - Inkling 2's DFlash 2 block-diffusion drafter kernels
// (include/basalt/models/inkling2/dflash2_kernels.hpp).
#include "basalt/models/inkling2/dflash2_kernels.hpp"

#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#if defined(__HIP_PLATFORM_AMD__)
#include "basalt/kernels/hip_wmma.cuh"
#endif

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::inkling2 {
namespace {

using basalt::kernels::launch_pdl;
using basalt::kernels::pdl_launch_dependents;
using basalt::kernels::pdl_wait;
using basalt::kernels::q8_1_ds;
using basalt::kernels::q8_1_finite;
using basalt::kernels::q8_1_quant;

constexpr int kThreads = 256;
constexpr int kPer = kWidth / kThreads;   // 9
constexpr int kQ8Block = 34;
constexpr int kHeadNb = kWidth / 32;      // 72
constexpr int kQ8Row = kHeadNb * kQ8Block;
constexpr int kTopChunk = 4096;

struct Q81 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36, "ggml's block_q8_1");

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("inkling2 dflash2 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float bf16f(uint16_t u) { return __uint_as_float((uint32_t) u << 16); }
__device__ __forceinline__ uint16_t f2bf16(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }

__device__ __forceinline__ float fast_tanh(float x) {
#if defined(__HIP_PLATFORM_AMD__)
    return tanhf(x);
#else
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#endif
}

__device__ __forceinline__ float softcap_val(float v, float cap) {
    return cap > 0.f ? cap * fast_tanh(v / cap) : v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

__device__ __forceinline__ float block_sum256(float v, float* red) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) red[w] = v;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += red[j];
    __syncthreads();
    return s;
}

// Same 16-warp reduction order as wgemm::norm_pack (512 threads = 16 warps).
__device__ __forceinline__ float block_sum512(float v, float* red) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) s += red[j];
    return s;
}

__device__ __forceinline__ bool better_cand(float a, int ia, float b, int ib) {
    return a > b || (a == b && ia < ib);
}

// Strict total order over candidate slots (breaks identical invalid (-inf, INT_MAX) ties by slot index).
__device__ __forceinline__ bool strict_better(float a, int ia, int ja, float b, int ib, int jb) {
    return a > b || (a == b && (ia < ib || (ia == ib && ja < jb)));
}

// ---- context tap gathering & fc Q8_0 slice split ----------------------------------------------------------------------

// Grid (rows, 36): 256 threads/CTA (36 * 256 == 9216 == 4 * kWidth; 9 CTAs per tap slot).
__global__ void __launch_bounds__(256) pack_tap_bf16_kernel(const float* __restrict__ tap, int64_t tap_stride,
                                                            uint16_t* __restrict__ out) {
    pdl_launch_dependents();
    pdl_wait();
    const int r = (int) blockIdx.x;
    const int by = (int) blockIdx.y;
    const int slot = by / 9;
    const int col = (by - slot * 9) * 256 + (int) threadIdx.x;
    out[(int64_t) r * (kDf2Targets * kWidth) + by * 256 + (int) threadIdx.x] =
        f2bf16(tap[(int64_t) slot * tap_stride + (int64_t) r * kWidth + col]);
}

// Grid (rows, 36): 256 threads = 8 warps, each warp quantizes one 32-float Q8_1 block of [rows][4 * kWidth = 9216].
__global__ void __launch_bounds__(256) pack_tap_q8_1_kernel(const float* __restrict__ tap, int64_t tap_stride,
                                                            Q81* __restrict__ out) {
    pdl_launch_dependents();
    pdl_wait();
    constexpr int kTotalBlocks = (kDf2Targets * kWidth) / 32;   // 288
    const int r = (int) blockIdx.x;
    const int b = (int) blockIdx.y * 8 + (int) (threadIdx.x >> 5);
    if (b >= kTotalBlocks) return;
    const int lane = threadIdx.x & 31;
    const int slot = b / kHeadNb;
    const int sb = b - slot * kHeadNb;
    const float xi = tap[(int64_t) slot * tap_stride + (int64_t) r * kWidth + sb * 32 + lane];
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    Q81& dst = out[(size_t) r * kTotalBlocks + b];
    dst.qs[lane] = q;
    if (lane == 0) dst.ds = q8_1_ds(d, sum);
}

// Splits [kWidth][4 * kWidth] Q8_0 (288 blocks/row) into 4 contiguous [kWidth][kWidth] Q8_0 submatrices (72 blocks/row).
__global__ void __launch_bounds__(256) split_fc_q8_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst) {
    constexpr int kFullRowBlocks = kDf2Targets * kHeadNb;   // 288
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t) kWidth * kFullRowBlocks) return;
    const int row = (int) (idx / kFullRowBlocks);
    const int blk = (int) (idx % kFullRowBlocks);
    const int part = blk / kHeadNb;
    const int pb = blk - part * kHeadNb;
    const uint8_t* s = src + idx * kQ8Block;
    uint8_t* d = dst + (((int64_t) part * kWidth + row) * kHeadNb + pb) * kQ8Block;
#pragma unroll
    for (int i = 0; i < 17; ++i) reinterpret_cast<uint16_t*>(d)[i] = reinterpret_cast<const uint16_t*>(s)[i];
}

// ---- mask row & block inputs ------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(kThreads) make_mask_kernel(const uint16_t* __restrict__ emb, int32_t mask_id,
                                                             const float* __restrict__ norm, float eps,
                                                             float* __restrict__ mask_out) {
    __shared__ float red[8];
    const uint16_t* e = emb + (int64_t) mask_id * kWidth;
    float v[kPer];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        v[i] = bf16f(e[threadIdx.x + i * kThreads]);
        ss += v[i] * v[i];
    }
    const float inv = rsqrtf(block_sum256(ss, red) / (float) kWidth + eps);
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = threadIdx.x + i * kThreads;
        mask_out[c] = v[i] * inv * norm[c];
    }
}

__global__ void __launch_bounds__(kThreads) block_inputs_batch_kernel(const uint16_t* __restrict__ emb,
                                                                      const int32_t* __restrict__ meta,
                                                                      const float* __restrict__ norm, float eps,
                                                                      const float* __restrict__ mask, int block,
                                                                      float* __restrict__ x) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float red[8];
    const int t = (int) blockIdx.x, s = (int) blockIdx.y;
    float* row = x + ((int64_t) s * block + t) * kWidth;
    if (t > 0) {
#pragma unroll
        for (int i = 0; i < kPer; ++i) row[threadIdx.x + i * kThreads] = mask[threadIdx.x + i * kThreads];
        return;
    }
    const int32_t anchor = meta[2 * s];
    const uint16_t* e = emb + (int64_t) anchor * kWidth;
    float v[kPer];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        v[i] = bf16f(e[threadIdx.x + i * kThreads]);
        ss += v[i] * v[i];
    }
    const float inv = rsqrtf(block_sum256(ss, red) / (float) kWidth + eps);
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = threadIdx.x + i * kThreads;
        row[c] = v[i] * inv * norm[c];
    }
}

// ---- dynamic 2-tap group-16 causal convolutions ----------------------------------------------------------------------

__global__ void __launch_bounds__(kThreads) conv2_pack_kernel(const float* __restrict__ z, const float* __restrict__ dyn,
                                                              int64_t ld_dyn, const float* __restrict__ base, int block,
                                                              uint16_t* __restrict__ act_bf16, float* __restrict__ y_opt) {
    pdl_launch_dependents();
    pdl_wait();
    const int r = (int) blockIdx.x;
    const int t = r % block;
    const float* dr = dyn + (int64_t) r * ld_dyn;
    const float* zr = z + (int64_t) r * kWidth;
    const float* zp = zr - kWidth;
    uint16_t* ar = act_bf16 + (int64_t) r * kWidth;
    float* yr = y_opt ? y_opt + (int64_t) r * kWidth : nullptr;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = threadIdx.x + i * kThreads;
        const int g = c / kDf2ConvGroup;
        float acc = (base[c] + dr[g]) * zr[c];
        if (t > 0) acc += (base[kWidth + c] + dr[kDf2ConvGroups + g]) * zp[c];
        ar[c] = f2bf16(acc);
        if (yr) yr[c] = acc;
    }
}

__global__ void __launch_bounds__(kThreads) conv2_add_kernel(const float* __restrict__ z, const float* __restrict__ dyn,
                                                             int64_t ld_dyn, const float* __restrict__ base, int block,
                                                             float* __restrict__ x) {
    pdl_launch_dependents();
    pdl_wait();
    const int r = (int) blockIdx.x;
    const int t = r % block;
    const float* dr = dyn + (int64_t) r * ld_dyn + 2 * kDf2ConvGroups;
    const float* b2 = base + 2 * kWidth;
    const float* zr = z + (int64_t) r * kWidth;
    const float* zp = zr - kWidth;
    float* xr = x + (int64_t) r * kWidth;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = threadIdx.x + i * kThreads;
        const int g = c / kDf2ConvGroup;
        float acc = (b2[c] + dr[g]) * zr[c];
        if (t > 0) acc += (b2[kWidth + c] + dr[kDf2ConvGroups + g]) * zp[c];
        xr[c] += acc;
    }
}

// ---- fused post-conv residual add + RMSNorm + BF16 pack -------------------------------------------------------------

__global__ void __launch_bounds__(512) conv2_add_norm_pack_kernel(const float* __restrict__ z,
                                                                  const float* __restrict__ dyn, int64_t ld_dyn,
                                                                  const float* __restrict__ base, int block,
                                                                  float* __restrict__ x, const float* __restrict__ norm_w,
                                                                  float eps, uint16_t* __restrict__ act_bf16,
                                                                  float* __restrict__ xn_out) {
    __shared__ float red[16];
    pdl_launch_dependents();
    const int tid = threadIdx.x;
    const float* b2 = base + 2 * kWidth;
    float wv[5], b0v[5], b1v[5];
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        const int c = tid + j * 512;
        wv[j] = c < kWidth ? norm_w[c] : 0.f;
        b0v[j] = c < kWidth ? b2[c] : 0.f;
        b1v[j] = c < kWidth ? b2[kWidth + c] : 0.f;
    }
    pdl_wait();
    const int r = (int) blockIdx.x;
    const int t = r % block;
    const float* dr = dyn + (int64_t) r * ld_dyn + 2 * kDf2ConvGroups;
    const float* zr = z + (int64_t) r * kWidth;
    const float* zp = zr - kWidth;
    float* xr = x + (int64_t) r * kWidth;
    float xv[5];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        const int c = tid + j * 512;
        if (c < kWidth) {
            const int g = c / kDf2ConvGroup;
            float acc = (b0v[j] + dr[g]) * zr[c];
            if (t > 0) acc += (b1v[j] + dr[kDf2ConvGroups + g]) * zp[c];
            xv[j] = xr[c] + acc;
            xr[c] = xv[j];
            ss = fmaf(xv[j], xv[j], ss);
        } else {
            xv[j] = 0.f;
        }
    }
    const float inv = rsqrtf(block_sum512(ss, red) / (float) kWidth + eps);
    uint16_t* ar = act_bf16 + (int64_t) r * kWidth;
    float* yr = xn_out ? xn_out + (int64_t) r * kWidth : nullptr;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        const int c = tid + j * 512;
        if (c < kWidth) {
            const float v = xv[j] * inv * wv[j];
            if (yr) yr[c] = v;
            ar[c] = f2bf16(v);
        }
    }
}

__global__ void __launch_bounds__(256) nvfp4p_split_k_kernel(const uint8_t* __restrict__ src, int64_t rows, int64_t K,
                                                             uint8_t* __restrict__ dst_lo,
                                                             uint8_t* __restrict__ dst_hi) {
    const int64_t r = (int64_t) blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t K2 = K / 2;
    const int vec_per_half = (int) (K2 / 32);
    const uint8_t* s_row = src + (size_t) r * (size_t) (K / 2);
    const auto* s_lo = reinterpret_cast<const uint4*>(s_row);
    const auto* s_hi = reinterpret_cast<const uint4*>(s_row + (size_t) (K2 / 2));
    auto* d_lo = reinterpret_cast<uint4*>(dst_lo + (size_t) r * (size_t) (K2 / 2));
    auto* d_hi = reinterpret_cast<uint4*>(dst_hi + (size_t) r * (size_t) (K2 / 2));
    for (int i = tid; i < vec_per_half; i += 256) {
        d_lo[i] = s_lo[i];
        d_hi[i] = s_hi[i];
    }
    if ((r & 127) == 0 && tid < 32) {
        const int rb = (int) (r >> 7);
        const int k64_half = (int) (K2 / 64);
        const int k64_full = k64_half * 2;
        const uint8_t* src_sc = src + basalt::kernels::nvfp4p::scale_offset(rows, K);
        uint8_t* lo_sc = dst_lo + basalt::kernels::nvfp4p::scale_offset(rows, K2);
        uint8_t* hi_sc = dst_hi + basalt::kernels::nvfp4p::scale_offset(rows, K2);
        for (int t = 0; t < k64_half; ++t) {
            reinterpret_cast<uint4*>(lo_sc + ((size_t) rb * k64_half + t) * 512)[tid] =
                reinterpret_cast<const uint4*>(src_sc + ((size_t) rb * k64_full + t) * 512)[tid];
            reinterpret_cast<uint4*>(hi_sc + ((size_t) rb * k64_half + t) * 512)[tid] =
                reinterpret_cast<const uint4*>(src_sc + ((size_t) rb * k64_full + k64_half + t) * 512)[tid];
        }
    }
}

__global__ void __launch_bounds__(kDf2HeadDim) kv_extract_tp2_kernel(const uint16_t* __restrict__ k0,
                                                                     const uint16_t* __restrict__ v0,
                                                                     uint16_t* __restrict__ k_lo,
                                                                     uint16_t* __restrict__ v_lo,
                                                                     uint16_t* __restrict__ k_hi,
                                                                     uint16_t* __restrict__ v_hi, int64_t p0,
                                                                     int64_t cap) {
    const int64_t p = p0 + (int64_t) blockIdx.x;
    const int64_t cell = cap > 0 ? p % cap : p;
    const int h = (int) blockIdx.y;
    const int d = threadIdx.x;
    const int64_t src_off = (cell * kDf2KvHeads + h) * kDf2HeadDim + d;
    const uint16_t kv = k0[src_off];
    const uint16_t vv = v0[src_off];
    constexpr int kHalfKv = kDf2KvHeads / 2;
    if (h < kHalfKv) {
        if (k_lo) {
            const int64_t dst_off = (cell * kHalfKv + h) * kDf2HeadDim + d;
            k_lo[dst_off] = kv;
            v_lo[dst_off] = vv;
        }
    } else if (k_hi) {
        const int64_t dst_off = (cell * kHalfKv + (h - kHalfKv)) * kDf2HeadDim + d;
        k_hi[dst_off] = kv;
        v_hi[dst_off] = vv;
    }
}

__global__ void __launch_bounds__(256) tp2_push_z_kernel(const float* __restrict__ z_loc, float* __restrict__ pz0,
                                                          float* __restrict__ pz1, float* __restrict__ pz2,
                                                          float* __restrict__ pz3, uint32_t* __restrict__ seq_d,
                                                          uint32_t* __restrict__ peer_flag, bool sys_wb) {
    pdl_wait();
    __shared__ uint32_t sh_seq;
    const int r = (int) blockIdx.x;
    const int tid = threadIdx.x;
    if (tid == 0) {
#if defined(__HIP_PLATFORM_AMD__)
        sh_seq = __hip_atomic_load(seq_d + 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
#else
        sh_seq = seq_d[0] + 1u;
#endif
    }
    __syncthreads();
    const uint32_t seq = sh_seq;
    const uint32_t slot = seq & 3u;
    float* dst = slot == 0u ? pz0 : (slot == 1u ? pz1 : (slot == 2u ? pz2 : pz3));
    const auto* s4 = reinterpret_cast<const float4*>(z_loc + (int64_t) r * kWidth);
    auto* d4 = reinterpret_cast<float4*>(dst + (int64_t) r * kWidth);
#pragma unroll
    for (int i = tid; i < kWidth / 4; i += 256) d4[i] = s4[i];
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
    __syncthreads();
    if (tid == 0) {
#if defined(__HIP_PLATFORM_AMD__)
        const uint32_t arrived = __hip_atomic_fetch_add(seq_d + 1, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (arrived == gridDim.x - 1u) {
            __hip_atomic_store(seq_d + 1, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(seq_d + 0, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const uint32_t* tail = reinterpret_cast<const uint32_t*>(dst + (int64_t) gridDim.x * kWidth - 1);
            const uint32_t ack = __hip_atomic_load(tail, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            asm volatile("" : : "r"(ack) : "memory");
            __hip_atomic_store(peer_flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
#else
        if (atomicAdd(seq_d + 1, 1u) == gridDim.x - 1u) {
            seq_d[1] = 0u;
            seq_d[0] = seq;
            __threadfence_system();
            *peer_flag = seq;
        }
#endif
    }
}

__global__ void __launch_bounds__(512) tp2_ar_conv2_add_norm_pack_kernel(
    const float* __restrict__ z_loc, const float* __restrict__ mz0, const float* __restrict__ mz1,
    const float* __restrict__ mz2, const float* __restrict__ mz3, uint32_t* __restrict__ wait_seq_d,
    const uint32_t* __restrict__ my_flag, const float* __restrict__ dyn, int64_t ld_dyn, const float* __restrict__ base,
    int block, float* __restrict__ x, const float* __restrict__ norm_w, float eps, uint16_t* __restrict__ act_bf16,
    float* __restrict__ xn_out) {
    __shared__ float red[16];
    __shared__ uint32_t sh_seq;
    pdl_launch_dependents();
    const int tid = threadIdx.x;
    const float* b2 = base + 2 * kWidth;
    float wv[5], b0v[5], b1v[5];
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        const int c = tid + j * 512;
        wv[j] = c < kWidth ? norm_w[c] : 0.f;
        b0v[j] = c < kWidth ? b2[c] : 0.f;
        b1v[j] = c < kWidth ? b2[kWidth + c] : 0.f;
    }
    pdl_wait();
    if (tid == 0) {
#if defined(__HIP_PLATFORM_AMD__)
        const uint32_t seq = __hip_atomic_load(wait_seq_d + 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        sh_seq = seq;
        while (__hip_atomic_load(my_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
            asm volatile("s_sleep 1" ::: "memory");
#endif
        }
        if (__hip_atomic_fetch_add(wait_seq_d + 1, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
            gridDim.x - 1u) {
            __hip_atomic_store(wait_seq_d + 1, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(wait_seq_d + 0, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
#else
        const uint32_t seq = wait_seq_d[0] + 1u;
        sh_seq = seq;
        while (*reinterpret_cast<const volatile uint32_t*>(my_flag) < seq) {}
        __threadfence();
        if (atomicAdd(wait_seq_d + 1, 1u) == gridDim.x - 1u) {
            wait_seq_d[1] = 0u;
            wait_seq_d[0] = seq;
        }
#endif
    }
    __syncthreads();
    const uint32_t slot = sh_seq & 3u;
    const float* pz = slot == 0u ? mz0 : (slot == 1u ? mz1 : (slot == 2u ? mz2 : mz3));
    const int r = (int) blockIdx.x;
    const int t = r % block;
    const float* dr = dyn + (int64_t) r * ld_dyn + 2 * kDf2ConvGroups;
    const float* zr = z_loc + (int64_t) r * kWidth;
    const float* zp = zr - kWidth;
    const float* pr = pz + (int64_t) r * kWidth;
    const float* pp = pr - kWidth;
    float* xr = x + (int64_t) r * kWidth;
    float xv[5];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        const int c = tid + j * 512;
        if (c < kWidth) {
            const int g = c / kDf2ConvGroup;
            float acc = (b0v[j] + dr[g]) * (zr[c] + pr[c]);
            if (t > 0) acc += (b1v[j] + dr[kDf2ConvGroups + g]) * (zp[c] + pp[c]);
            xv[j] = xr[c] + acc;
            xr[c] = xv[j];
            ss = fmaf(xv[j], xv[j], ss);
        } else {
            xv[j] = 0.f;
        }
    }
    const float inv = rsqrtf(block_sum512(ss, red) / (float) kWidth + eps);
    uint16_t* ar = act_bf16 + (int64_t) r * kWidth;
    float* yr = xn_out ? xn_out + (int64_t) r * kWidth : nullptr;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        const int c = tid + j * 512;
        if (c < kWidth) {
            const float v = xv[j] * inv * wv[j];
            if (yr) yr[c] = v;
            ar[c] = f2bf16(v);
        }
    }
}

__global__ void __launch_bounds__(kThreads) tp2_ar_conv2_add_kernel(
    const float* __restrict__ z_loc, const float* __restrict__ mz0, const float* __restrict__ mz1,
    const float* __restrict__ mz2, const float* __restrict__ mz3, uint32_t* __restrict__ wait_seq_d,
    const uint32_t* __restrict__ my_flag, const float* __restrict__ dyn, int64_t ld_dyn, const float* __restrict__ base,
    int block, float* __restrict__ x) {
    __shared__ uint32_t sh_seq;
    pdl_launch_dependents();
    pdl_wait();
    const int tid = threadIdx.x;
    if (tid == 0) {
#if defined(__HIP_PLATFORM_AMD__)
        const uint32_t seq = __hip_atomic_load(wait_seq_d + 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        sh_seq = seq;
        while (__hip_atomic_load(my_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
            asm volatile("s_sleep 1" ::: "memory");
#endif
        }
        if (__hip_atomic_fetch_add(wait_seq_d + 1, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
            gridDim.x - 1u) {
            __hip_atomic_store(wait_seq_d + 1, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(wait_seq_d + 0, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
#else
        const uint32_t seq = wait_seq_d[0] + 1u;
        sh_seq = seq;
        while (*reinterpret_cast<const volatile uint32_t*>(my_flag) < seq) {}
        __threadfence();
        if (atomicAdd(wait_seq_d + 1, 1u) == gridDim.x - 1u) {
            wait_seq_d[1] = 0u;
            wait_seq_d[0] = seq;
        }
#endif
    }
    __syncthreads();
    const uint32_t slot = sh_seq & 3u;
    const float* pz = slot == 0u ? mz0 : (slot == 1u ? mz1 : (slot == 2u ? mz2 : mz3));
    const int r = (int) blockIdx.x;
    const int t = r % block;
    const float* dr = dyn + (int64_t) r * ld_dyn + 2 * kDf2ConvGroups;
    const float* b2 = base + 2 * kWidth;
    const float* zr = z_loc + (int64_t) r * kWidth;
    const float* zp = zr - kWidth;
    const float* pr = pz + (int64_t) r * kWidth;
    const float* pp = pr - kWidth;
    float* xr = x + (int64_t) r * kWidth;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = tid + i * kThreads;
        const int g = c / kDf2ConvGroup;
        float acc = (b2[c] + dr[g]) * (zr[c] + pr[c]);
        if (t > 0) acc += (b2[kWidth + c] + dr[kDf2ConvGroups + g]) * (zp[c] + pp[c]);
        xr[c] += acc;
    }
}

// ---- block QK RMSNorm + NeoX RoPE + ring KV write (32 Q heads, 8 KV heads, dim 128) ---------------------------------

struct Df2RopeFreq {
    float inv[kDf2HeadDim / 2];
};

Df2RopeFreq make_df2_rope(float rope_base) {
    Df2RopeFreq r{};
    for (int i = 0; i < kDf2HeadDim / 2; ++i)
        r.inv[i] = (float) std::pow((double) rope_base, -2.0 * (double) i / (double) kDf2HeadDim);
    return r;
}

__global__ void __launch_bounds__(kDf2HeadDim) block_qk_prep_batch_kernel(
    const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm, float eps,
    const __grid_constant__ Df2RopeFreq rope, const int32_t* __restrict__ meta, int block, float* __restrict__ q_out,
    const __grid_constant__ DsBatchKv kv, int64_t cap, int n_q, int n_kv) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float red[4];
    __shared__ float y_sh[kDf2HeadDim];
    const int r = (int) blockIdx.x;
    const int s = r / block;
    const int t = r - s * block;
    const int h = (int) blockIdx.y;
    const int d = threadIdx.x;
    const int lane = d & 31, warp = d >> 5;
    const bool is_q = h < n_q;
    const int head = is_q ? h : h - n_q;
    const float xv = is_q ? q[((int64_t) r * n_q + head) * kDf2HeadDim + d]
                          : kb[((int64_t) r * n_kv + head) * kDf2HeadDim + d];
    const float ws = warp_sum(xv * xv);
    if (lane == 0) red[warp] = ws;
    __syncthreads();
    const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.f / (float) kDf2HeadDim) + eps);
    float y = xv * inv * (is_q ? q_norm[d] : k_norm[d]);
    y_sh[d] = y;
    __syncthreads();
    const int pair = d & 63;
    const int32_t p = meta[2 * s + 1] + t;
    float sn = 0.f, cs = 1.f;
    __sincosf((float) p * rope.inv[pair], &sn, &cs);
    const float rot = (d < 64) ? (y_sh[pair] * cs - y_sh[pair + 64] * sn) : (y_sh[pair] * sn + y_sh[pair + 64] * cs);
    if (is_q) {
        q_out[((int64_t) r * n_q + head) * kDf2HeadDim + d] = rot;
        return;
    }
    const int64_t cell = (int64_t) p % cap;
    const int64_t dst_off = (cell * n_kv + head) * kDf2HeadDim + d;
    kv.k[s][dst_off] = __half_as_ushort(__float2half_rn(rot));
    kv.v[s][dst_off] = __half_as_ushort(__float2half_rn(vb[((int64_t) r * n_kv + head) * kDf2HeadDim + d]));
}

__global__ void __launch_bounds__(kDf2HeadDim) kv_commit_tp2_batch_kernel(
    const float* __restrict__ kb, const float* __restrict__ vb, const float* __restrict__ k_norm, float eps,
    const __grid_constant__ Df2RopeFreq rope, const int32_t* __restrict__ pos,
    const __grid_constant__ DsCommitSegs segs, const __grid_constant__ DsCommitSegs segs0,
    const __grid_constant__ DsCommitSegs segs1, int64_t cap) {
    pdl_wait();
    __shared__ float red[4];
    __shared__ float y_sh[kDf2HeadDim];
    const int t = (int) blockIdx.x;
    const int head = (int) blockIdx.y;
    const int d = threadIdx.x;
    const int lane = d & 31, warp = d >> 5;
    const float xv = kb[((int64_t) t * kDf2KvHeads + head) * kDf2HeadDim + d];
    const float ws = warp_sum(xv * xv);
    if (lane == 0) red[warp] = ws;
    __syncthreads();
    const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.f / (float) kDf2HeadDim) + eps);
    const float y = xv * inv * k_norm[d];
    y_sh[d] = y;
    __syncthreads();
    const int pair = d & 63;
    const int32_t p = pos[t];
    float sn = 0.f, cs = 1.f;
    __sincosf((float) p * rope.inv[pair], &sn, &cs);
    const float rot = (d < 64) ? (y_sh[pair] * cs - y_sh[pair + 64] * sn) : (y_sh[pair] * sn + y_sh[pair + 64] * cs);
    const uint16_t kh = __half_as_ushort(__float2half_rn(rot));
    const uint16_t vh = __half_as_ushort(__float2half_rn(vb[((int64_t) t * kDf2KvHeads + head) * kDf2HeadDim + d]));
    const int sk = segs.at_d ? basalt::kernels::seg_of(*segs.at_d, t) : 0;
    const int64_t cell = cap > 0 ? (int64_t) p % cap : (int64_t) p;
    const int64_t at = (cell * kDf2KvHeads + head) * kDf2HeadDim + d;
    segs.k[sk][at] = kh;
    segs.v[sk][at] = vh;
    constexpr int kHalfKv = kDf2KvHeads / 2;
    if (head < kHalfKv) {
        if (segs0.k[sk]) {
            const int64_t at0 = (cell * kHalfKv + head) * kDf2HeadDim + d;
            segs0.k[sk][at0] = kh;
            segs0.v[sk][at0] = vh;
        }
    } else if (segs1.k[sk]) {
        const int64_t at1 = (cell * kHalfKv + (head - kHalfKv)) * kDf2HeadDim + d;
        segs1.k[sk][at1] = kh;
        segs1.v[sk][at1] = vh;
    }
}

// ---- fused conv_a/f GEMM + conv2_pack (HIP gfx1201) -------------------------------------------------------------------
#if defined(__HIP_PLATFORM_AMD__)
template <class T>
__device__ __forceinline__ const T __attribute__((address_space(1)))* df2_gptr(const T* p) {
    return (const T __attribute__((address_space(1)))*) p;
}
template <class T>
__device__ __forceinline__ T __attribute__((address_space(1)))* df2_gptr(T* p) {
    return (T __attribute__((address_space(1)))*) p;
}
__device__ __forceinline__ const uint8_t __attribute__((address_space(1)))*
df2_uniform_gptr(const uint8_t* p) {
    const uint64_t u = reinterpret_cast<uintptr_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane((uint32_t) u);
    const uint32_t hi = __builtin_amdgcn_readfirstlane((uint32_t) (u >> 32));
    return (const uint8_t __attribute__((address_space(1)))*) (((uint64_t) hi << 32) | (uint64_t) lo);
}
__device__ __forceinline__ void df2_lds_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait 0xffff" ::: "memory");
#else
    __syncthreads();
#endif
}
__device__ __forceinline__ _Float16 __attribute__((ext_vector_type(8)))
df2_e2m1x8_f16x8(unsigned w, _Float16 sc_h) {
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
df2_s8x8_f16x8(uint32_t u0, uint32_t u1, _Float16 sc_h) {
    using f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
    f16x8_t out;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[i]     = static_cast<_Float16>(static_cast<int8_t>((u0 >> (8 * i)) & 0xFFu)) * sc_h;
        out[i + 4] = static_cast<_Float16>(static_cast<int8_t>((u1 >> (8 * i)) & 0xFFu)) * sc_h;
    }
    return out;
}
__device__ __forceinline__ _Float16 __attribute__((ext_vector_type(8)))
df2_bf16x8_to_f16x8(uint32_t __attribute__((__vector_size__(16))) raw) {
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

// Grid (9, 6) = 54 CTAs x 128 threads (4 warps):
//   warp 0 = pre0[gt*16..+15], warp 1 = pre1[144+gt*16..+15],
//   warp 2 = post0[288+gt*16..+15], warp 3 = post1[432+gt*16..+15].
//   KS = 6 K-slices of 6 K-blocks (384 values/slice, 36 K-blocks = 2304).
// Last arriving CTA per gt reduces the 6 slices, writes post dyn, and runs conv2_pack for its 256 channels.
template <bool FP4, int NT>
__global__ void __launch_bounds__(128, 4)
conv_gemm_pack_kernel(const uint8_t* __restrict__ w_conv, const float* __restrict__ w_scale,
                      const uint16_t* __restrict__ act_in, const float* __restrict__ xn,
                      const float* __restrict__ base, int block, int T, float* __restrict__ dyn, int64_t ld_dyn,
                      uint16_t* __restrict__ act_bf16, float* __restrict__ partial,
                      int32_t* __restrict__ tickets) {
    using f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
    using f32x8_t = float __attribute__((ext_vector_type(8)));
    using u32x4_v = uint32_t __attribute__((__vector_size__(16)));

    constexpr int kKS = 6;
    constexpr int kChunksPerSlice = 6;   // 6 * 64 = 384 values/slice; 6 * 6 = 36 chunks = 2304
    constexpr int kCols = NT * 8;
    constexpr int kGrps = (NT > 2) ? 2 : 1;

    __shared__ float pre_sh[2][kCols][16];
    __shared__ int sh_last;

    const int gt = __builtin_amdgcn_readfirstlane((int) blockIdx.x);
    const int slice = __builtin_amdgcn_readfirstlane((int) blockIdx.y);
    const int tid = (int) threadIdx.x;
    const int warp = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int l16 = lane & 15, hi = lane >> 4;
    const int row0 = __builtin_amdgcn_readfirstlane(warp * kDf2ConvGroups + gt * 16);
    const int T_i = __builtin_amdgcn_readfirstlane(T);
    const int kb0 = slice * kChunksPerSlice;

    const uint8_t* w_base = w_conv;
    const uint8_t* s_base = FP4 ? (w_conv + 640ll * (kWidth / 2)) : (w_conv + (int64_t) kDf2Dyn * kWidth);
    const int total_kb = kWidth / 64;   // 36
    const int row_bytes = FP4 ? (kWidth / 2) : kWidth;

    const uint32_t w_voff = (uint32_t) l16 * (uint32_t) row_bytes + (uint32_t) hi * (FP4 ? 16u : 32u);
    const uint8_t __attribute__((address_space(1)))* w_sbase =
        df2_uniform_gptr(w_base + (int64_t) row0 * row_bytes + (int64_t) kb0 * (FP4 ? 32 : 64));

    const uint32_t s_voff = FP4 ? ((uint32_t) ((row0 & 16) + l16) * 16u) : ((uint32_t) l16 * 144u);
    const uint8_t __attribute__((address_space(1)))* s_sbase = FP4
        ? df2_uniform_gptr(s_base + (((int64_t) row0 >> 7) * total_kb + kb0) * 512 + ((row0 & 127) >> 5) * 4)
        : df2_uniform_gptr(s_base + (int64_t) row0 * 144 + (int64_t) kb0 * 4);

    u32x4_v w_cur0 = u32x4_v{0u, 0u, 0u, 0u};
    u32x4_v w_cur1 = u32x4_v{0u, 0u, 0u, 0u};
    uint32_t s_cur = 0u;
    w_cur0 = *reinterpret_cast<const u32x4_v __attribute__((address_space(1)))*>(w_sbase + w_voff);
    if constexpr (!FP4) w_cur1 = *reinterpret_cast<const u32x4_v __attribute__((address_space(1)))*>(w_sbase + w_voff + 16);
    s_cur = *reinterpret_cast<const uint32_t __attribute__((address_space(1)))*>(s_sbase + s_voff);

    pdl_wait();

    const uint8_t __attribute__((address_space(1)))* act_sbase =
        df2_uniform_gptr(reinterpret_cast<const uint8_t*>(act_in) + (int64_t) kb0 * 128);
    uint32_t act_voff[kGrps];
#pragma unroll
    for (int cg = 0; cg < kGrps; ++cg) {
        const int a_col = cg * 16 + l16;
        const int t_act = (a_col < T_i) ? a_col : 0;
        act_voff[cg] = (uint32_t) ((int64_t) t_act * kWidth + hi * 8) * 2u;
    }

    f32x8_t wC[kGrps];
#pragma unroll
    for (int cg = 0; cg < kGrps; ++cg) wC[cg] = f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto run_kb = [&](const u32x4_v& w0, const u32x4_v& w1, uint32_t s_in,
                      const u32x4_v (&act_raw)[kGrps][4]) {
        if constexpr (FP4) {
            const uint32_t send0 = hi ? w0[0] : w0[1];
            const uint32_t send1 = hi ? w0[2] : w0[3];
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
                const uint32_t ww = (step == 0) ? (hi ? recv0 : w0[0]) :
                                    (step == 1) ? (hi ? recv1 : w0[2]) :
                                    (step == 2) ? (hi ? w0[1] : recv0) :
                                                  (hi ? w0[3] : recv1);
                const f16x8_t wB = df2_e2m1x8_f16x8(ww, sh[step]);
#pragma unroll
                for (int cg = 0; cg < kGrps; ++cg) {
                    const f16x8_t wA = df2_bf16x8_to_f16x8(act_raw[cg][step]);
                    wC[cg] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wA, wB, wC[cg]);
                }
            }
        } else {
            const uint32_t s0 = hi ? w0[0] : w0[2];
            const uint32_t s1 = hi ? w0[1] : w0[3];
            const uint32_t s2 = hi ? w1[0] : w1[2];
            const uint32_t s3 = hi ? w1[1] : w1[3];
            const uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 16);
            const uint32_t r1 = __shfl_xor_sync(0xffffffffu, s1, 16);
            const uint32_t r2 = __shfl_xor_sync(0xffffffffu, s2, 16);
            const uint32_t r3 = __shfl_xor_sync(0xffffffffu, s3, 16);
            const __half2 sc2 = __builtin_bit_cast(__half2, s_in);
            const _Float16 sh0 = static_cast<_Float16>(__low2float(sc2));
            const _Float16 sh1 = static_cast<_Float16>(__high2float(sc2));
#pragma unroll
            for (int step = 0; step < 4; ++step) {
                const uint32_t u0 = (step == 0) ? (hi ? r0 : w0[0]) :
                                    (step == 1) ? (hi ? r2 : w1[0]) :
                                    (step == 2) ? (hi ? w0[2] : r0) :
                                                  (hi ? w1[2] : r2);
                const uint32_t u1 = (step == 0) ? (hi ? r1 : w0[1]) :
                                    (step == 1) ? (hi ? r3 : w1[1]) :
                                    (step == 2) ? (hi ? w0[3] : r1) :
                                                  (hi ? w1[3] : r3);
                const f16x8_t wB = df2_s8x8_f16x8(u0, u1, step < 2 ? sh0 : sh1);
#pragma unroll
                for (int cg = 0; cg < kGrps; ++cg) {
                    const f16x8_t wA = df2_bf16x8_to_f16x8(act_raw[cg][step]);
                    wC[cg] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wA, wB, wC[cg]);
                }
            }
        }
    };

    auto load_act = [&](const uint8_t __attribute__((address_space(1)))* abase,
                        u32x4_v (&act_raw)[kGrps][4]) {
#pragma unroll
        for (int cg = 0; cg < kGrps; ++cg) {
#pragma unroll
            for (int step = 0; step < 4; ++step) {
                act_raw[cg][step] = *reinterpret_cast<const u32x4_v __attribute__((address_space(1)))*>(
                    abase + act_voff[cg] + (uint32_t) (step * 32));
            }
        }
    };

    for (int k = 0; k + 1 < kChunksPerSlice; ++k) {
        u32x4_v act_raw[kGrps][4];
        load_act(act_sbase, act_raw);
        __builtin_amdgcn_sched_barrier(0);
        w_sbase += (FP4 ? 32 : 64);
        s_sbase += (FP4 ? 512 : 4);
        act_sbase += 128;
        const u32x4_v w_nxt0 = *reinterpret_cast<const u32x4_v __attribute__((address_space(1)))*>(w_sbase + w_voff);
        const u32x4_v w_nxt1 = FP4 ? u32x4_v{0u, 0u, 0u, 0u}
                                   : *reinterpret_cast<const u32x4_v __attribute__((address_space(1)))*>(w_sbase + w_voff + 16);
        const uint32_t s_nxt = *reinterpret_cast<const uint32_t __attribute__((address_space(1)))*>(s_sbase + s_voff);
        __builtin_amdgcn_sched_barrier(0);
        run_kb(w_cur0, w_cur1, s_cur, act_raw);
        __builtin_amdgcn_sched_barrier(0);
        w_cur0 = w_nxt0;
        w_cur1 = w_nxt1;
        s_cur = s_nxt;
    }
    {
        u32x4_v act_raw[kGrps][4];
        load_act(act_sbase, act_raw);
        __builtin_amdgcn_sched_barrier(0);
        run_kb(w_cur0, w_cur1, s_cur, act_raw);
    }

    // Store partial [gt][warp][slice][col][16]
    // Keep hi==1 unpredicated at compile time so LLVM never sinks hi==0 above the final WMMA (Wave32 needs all lanes).
    const int64_t gt_warp_base = ((int64_t) gt * 4 + warp) * (kKS * 32 * 16);
#pragma unroll
    for (int cg = 0; cg < kGrps; ++cg) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int col = cg * 16 + hi * 8 + q;
            if (col < T_i) {
                const int64_t idx = gt_warp_base + ((int64_t) slice * 32 + col) * 16 + l16;
                __hip_atomic_store(df2_gptr(reinterpret_cast<uint32_t*>(partial + idx)),
                                   __float_as_uint(wC[cg][q]), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
    __threadfence();
#endif
    df2_lds_barrier();
    if (tid == 0) {
        sh_last = (__hip_atomic_fetch_add(df2_gptr(tickets + gt), 1, __ATOMIC_ACQ_REL,
                                          __HIP_MEMORY_SCOPE_AGENT) == kKS - 1);
    }
    df2_lds_barrier();
    if (!sh_last) return;
    if (tid == 0) __hip_atomic_store(df2_gptr(tickets + gt), 0, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);

    const float sc = (FP4 && w_scale) ? *df2_gptr(w_scale) : 1.0f;
    for (int col = hi; col < T_i; col += 2) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < kKS; ++s) {
            const int64_t idx = gt_warp_base + ((int64_t) s * 32 + col) * 16 + l16;
            sum += __uint_as_float(__hip_atomic_load(df2_gptr(reinterpret_cast<const uint32_t*>(partial + idx)),
                                                     __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
        }
        const float val = sum * sc;
        if (warp < 2) {
            pre_sh[warp][col][l16] = val;
        } else {
            dyn[(int64_t) col * ld_dyn + (warp * kDf2ConvGroups + gt * 16 + l16)] = val;
        }
    }
    df2_lds_barrier();

    // Fused conv2_pack over the 256 channels of group-tile `gt` (2 passes x 128 threads).
    pdl_launch_dependents();
    const int block_i = __builtin_amdgcn_readfirstlane(block);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int c_loc = p * 128 + tid;
        const int g_loc = c_loc >> 4;
        const int c = gt * 256 + c_loc;
        const float b0 = base[c];
        const float b1 = base[kWidth + c];
        float prev_x = 0.0f;
        int pos_in_blk = 0;
        for (int col = 0; col < T_i; ++col) {
            const float cur_x = xn[(int64_t) col * kWidth + c];
            float acc = (b0 + pre_sh[0][col][g_loc]) * cur_x;
            if (pos_in_blk > 0) acc += (b1 + pre_sh[1][col][g_loc]) * prev_x;
            act_bf16[(int64_t) col * kWidth + c] = f2bf16(acc);
            prev_x = cur_x;
            if (++pos_in_blk == block_i) pos_in_blk = 0;
        }
    }
}
#endif

// ---- fused draft-row RMSNorm + BF16 & Q8_1 packing + optional P2P push/signal -----------------------------------------

__device__ __forceinline__ void df2_p2p_sys_wb_fence(bool sys_wb) {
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

// Grid (count * n_drafts), 512 threads = 16 warps: skips anchor row 0 of each block, norms row (1 + d) in the exact
// 16-warp reduction order of wgemm::norm_pack, writes BF16 act_bf16 (and optional fp32 hd_opt), and quantizes Q8_1 hq.
// When peer_act_unc != nullptr, also pushes coalesced uint4 BF16 rows over P2P and signals peer_flag from the last CTA.
__global__ void __launch_bounds__(512) norm_draft_pack_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                              float eps, int block, int n_drafts,
                                                              uint16_t* __restrict__ act_bf16, Q81* __restrict__ hq,
                                                              float* __restrict__ hd_opt,
                                                              uint16_t* __restrict__ peer_act_unc,
                                                              uint32_t* __restrict__ seq_d,
                                                              uint32_t* __restrict__ done_cnt,
                                                              uint32_t* __restrict__ peer_flag,
                                                              bool sys_wb) {
    pdl_launch_dependents();
    __shared__ float red[16];
    __shared__ float row_sh[kWidth];
    __shared__ uint16_t bf_sh[kWidth];
    const int tid = threadIdx.x;
    float wv[5];
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        const int c = tid + j * 512;
        wv[j] = c < kWidth ? w[c] : 0.f;
    }
    pdl_wait();
    const int out_r = (int) blockIdx.x;
    const int s = out_r / n_drafts;
    const int d = out_r - s * n_drafts;
    const float* xr = x + ((int64_t) s * block + 1 + d) * kWidth;
    float xv[5];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        const int c = tid + j * 512;
        xv[j] = c < kWidth ? xr[c] : 0.f;
        if (c < kWidth) ss = fmaf(xv[j], xv[j], ss);
    }
    const float inv = rsqrtf(block_sum512(ss, red) / (float) kWidth + eps);
    uint16_t* ar = act_bf16 + (int64_t) out_r * kWidth;
    float* hr = hd_opt ? hd_opt + (int64_t) out_r * kWidth : nullptr;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        const int c = tid + j * 512;
        if (c < kWidth) {
            const float v = xv[j] * inv * wv[j];
            const uint16_t bv = f2bf16(v);
            ar[c] = bv;
            row_sh[c] = v;
            if (peer_act_unc) bf_sh[c] = bv;
            if (hr) hr[c] = v;
        }
    }
    __syncthreads();
    if (peer_act_unc && tid < (kWidth / 8)) {
        reinterpret_cast<uint4*>(peer_act_unc + (int64_t) out_r * kWidth)[tid] =
            reinterpret_cast<const uint4*>(bf_sh)[tid];
    }
    if (hq) {
        const int warp = tid >> 5, lane = tid & 31;
        Q81* qr = hq + (int64_t) out_r * kHeadNb;
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            const int b = warp + j * 16;
            if (b < kHeadNb) {
                const float xi = row_sh[b * 32 + lane];
                const float amax = warp_max(fabsf(xi));
                const float sum = warp_sum(xi);
                const float sc = q8_1_finite(amax / 127.0f);
                qr[b].qs[lane] = q8_1_quant(xi, sc, amax);
                if (lane == 0) qr[b].ds = q8_1_ds(sc, sum);
            }
        }
    }
    if (peer_act_unc) {
        df2_p2p_sys_wb_fence(sys_wb);
        __syncthreads();
        if (tid == 0) {
#if defined(__HIP_PLATFORM_AMD__)
            const uint32_t arrived = __hip_atomic_fetch_add(done_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (arrived == gridDim.x - 1) {
                *done_cnt = 0;
                const uint32_t* tail = reinterpret_cast<const uint32_t*>(
                    peer_act_unc + (int64_t) gridDim.x * kWidth - 2);
                const uint32_t ack = __hip_atomic_load(tail, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                asm volatile("" : : "r"(ack) : "memory");
                const uint32_t seq = ++(*seq_d);
                __hip_atomic_store(peer_flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
#else
            (void) seq_d;
            (void) done_cnt;
            (void) peer_flag;
#endif
        }
    }
}

// ---- barrier-minimal exact Q8-rescored Top-16 + full-vocab tail LSE extraction ---------------------------------------

__device__ __forceinline__ int q80_word(const uint8_t* qs, int i32) {
    const auto* x = reinterpret_cast<const uint16_t*>(qs);
    return (int) x[2 * i32] | ((int) x[2 * i32 + 1] << 16);
}

__device__ __forceinline__ float q80_dot(const uint8_t* __restrict__ w, const Q81* x, int nb, int lane) {
    const int k = 2 * (lane & 3);
    float s = 0.f;
    for (int b = lane >> 2; b < nb; b += 8) {
        const uint8_t* blk = w + (size_t) b * kQ8Block;
        const int* xq = reinterpret_cast<const int*>(x[b].qs);
        int sumi = __dp4a(q80_word(blk + 2, k), xq[k], 0);
        sumi = __dp4a(q80_word(blk + 2, k + 1), xq[k + 1], sumi);
        s += __half2float(*reinterpret_cast<const __half*>(blk)) * __low2float(x[b].ds) * (float) sumi;
    }
    return warp_sum(s);
}

__device__ __forceinline__ float q8p_dot(const void* __restrict__ planes, int64_t n_vocab, int64_t v, const Q81* x, int nb,
                                         int lane) {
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

// Stage 1: grid (rows, chunks), 256 threads = 8 warps. Each warp extracts its exact Top-16 via pure warp shuffles (0 CTA
// barriers), then 128 threads rank the 128 warp winners in parallel (1 barrier), while computing chunk softcapped LSE.
__global__ void __launch_bounds__(256) top16_part_kernel(const float* logits, int ld_logits, int n_vocab_slice,
                                                         int vocab_offset, int total_chunks, int chunk_offset,
                                                         float cap, float2* part, float2* part_lse,
                                                         uint32_t* done_cnt) {
    __shared__ float w_val[8 * kDf2TopK];
    __shared__ int w_id[8 * kDf2TopK];
    __shared__ float lse_sh[8];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = (int) blockIdx.x, chunk = (int) blockIdx.y;
    const int c0 = chunk * kTopChunk;
    const float* row = logits + (int64_t) r * ld_logits;
    if (done_cnt && chunk_offset == 0 && chunk == 0 && tid == 0) done_cnt[r] = 0u;

    pdl_wait();
    float vals[16];
    uint32_t alive = 0u;
    float tm = -INFINITY;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int col = c0 + j * 256 + tid;
        if (col < n_vocab_slice) {
            const float v = row[col];
            vals[j] = v;
            alive |= (1u << j);
            if (part_lse) tm = fmaxf(tm, softcap_val(v, cap));
        } else {
            vals[j] = -INFINITY;
        }
    }

    for (int k = 0; k < kDf2TopK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff, bj = -1;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (alive & (1u << j)) {
                const int col = c0 + j * 256 + tid;
                const int gid = vocab_offset + col;
                if (better_cand(vals[j], gid, bv, bi)) {
                    bv = vals[j];
                    bi = gid;
                    bj = j;
                }
            }
        }
        int wl = lane, wj = bj;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            const int ol = __shfl_xor_sync(0xffffffffu, wl, o);
            const int oj = __shfl_xor_sync(0xffffffffu, wj, o);
            if (better_cand(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
                wl = ol;
                wj = oj;
            }
        }
        if (lane == wl && wj >= 0 && wj < 16) alive &= ~(1u << wj);
        if (lane == 0) {
            w_val[warp * kDf2TopK + k] = bv;
            w_id[warp * kDf2TopK + k] = bi;
        }
    }
    if (part_lse) {
        const float wm = warp_max(tm);
        if (lane == 0) lse_sh[warp] = wm;
    }
#if defined(__HIP_PLATFORM_AMD__)
    if (done_cnt && chunk_offset == 0 && chunk == 0 && tid == 0) {
        __hip_atomic_store(done_cnt + r, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
#else
    if (done_cnt && chunk_offset == 0 && chunk == 0 && tid == 0) done_cnt[r] = 0u;
#endif
    __syncthreads();
    pdl_launch_dependents();

    const int global_chunk = chunk_offset + chunk;
    float2* dst = part + ((int64_t) r * total_chunks + global_chunk) * kDf2TopK;
    if (tid < 8 * kDf2TopK) {
        const float mv = w_val[tid];
        const int mi = w_id[tid];
        int rk = 0;
        for (int j = 0; j < 8 * kDf2TopK; ++j)
            if (strict_better(w_val[j], w_id[j], j, mv, mi, tid)) ++rk;
        if (rk < kDf2TopK) dst[rk] = make_float2(mv, __int_as_float(mi));
    }

    if (part_lse) {
        float cm = lse_sh[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) cm = fmaxf(cm, lse_sh[w]);
        float tl = 0.f;
        if (isfinite(cm)) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int col = c0 + j * 256 + tid;
                if (col < n_vocab_slice) tl += __expf(softcap_val(vals[j], cap) - cm);
            }
        }
        const float wl = warp_sum(tl);
        __syncthreads();
        if (lane == 0) lse_sh[warp] = wl;
        __syncthreads();
        if (tid == 0) {
            float sl = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sl += lse_sh[w];
            part_lse[(int64_t) r * total_chunks + global_chunk] = make_float2(cm, sl);
        }
    }
}

// Stage 2: grid (rows, n_splits), 512 threads = 16 warps (when head_q8 != nullptr, splits 64 Q8 rescores across
// gridDim.y cooperative CTAs so solo rows=7 uses up to 56 CUs in parallel instead of 7/64 CUs).
__global__ void __launch_bounds__(512) top16_rescore_kernel(const float2* part, const float2* part_lse, int chunks,
                                                            const void* __restrict__ head_q8, bool head_planes,
                                                            const Q81* hq, int n_vocab, float cap,
                                                            float4* __restrict__ rescore_scr,
                                                            uint32_t* __restrict__ done_cnt,
                                                            int32_t* cand_out, float* tail_lse_out) {
    __shared__ float all_v[64 * kDf2TopK];
    __shared__ int all_id[64 * kDf2TopK];
    __shared__ int cand64_id[kDf2Rescore];
    __shared__ float cand64_v[kDf2Rescore];
    __shared__ float cand64_unary[kDf2Rescore];
    __shared__ float win16_unary[kDf2TopK];
    __shared__ float m_all_sh;
    __shared__ float l_all_sh;
    __shared__ int sh_last;
    __shared__ Q81 xh_sh[kHeadNb];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = (int) blockIdx.x;
    const int by = (int) blockIdx.y, n_splits = (int) gridDim.y;
    const int n_cand = chunks * kDf2TopK;
    const int n_rescore = head_q8 ? kDf2Rescore : kDf2TopK;
    const float2* src = part + (int64_t) r * n_cand;

    if (tid < kDf2Rescore) {
        cand64_id[tid] = 0x7fffffff;
        cand64_v[tid] = -INFINITY;
        cand64_unary[tid] = -INFINITY;
    }

    pdl_wait();
    const auto load_slot = [&](int idx, float& vo, int& io) {
        if (idx < n_cand) {
            const float2 p = src[idx];
            const int id = __float_as_int(p.y);
            if (id >= 0 && id < n_vocab) {
                vo = p.x;
                io = id;
            } else {
                vo = -INFINITY;
                io = 0x7fffffff;
            }
            all_v[idx] = vo;
            all_id[idx] = io;
        } else {
            vo = -INFINITY;
            io = 0x7fffffff;
        }
    };

    const int i0 = tid, i1 = tid + 512;
    float v0, v1;
    int id0, id1;
    load_slot(i0, v0, id0);
    load_slot(i1, v1, id1);

    if (head_q8) {
        const Q81* xh_g = hq + (int64_t) r * kHeadNb;
        for (int k = tid; k < kHeadNb * 9; k += 512)
            reinterpret_cast<int*>(xh_sh)[k] = reinterpret_cast<const int*>(xh_g)[k];
    }

    const bool need_lse = (tail_lse_out && part_lse);
    if (need_lse && n_splits == 1 && warp == 15) {
        const float2* lr = part_lse + (int64_t) r * chunks;
        const int c0 = lane, c1 = lane + 32;
        const float2 p0 = c0 < chunks ? lr[c0] : make_float2(-INFINITY, 0.f);
        const float2 p1 = c1 < chunks ? lr[c1] : make_float2(-INFINITY, 0.f);
        const float m_all = warp_max(fmaxf(p0.x, p1.x));
        float l_loc = 0.f;
        if (isfinite(m_all)) {
            if (c0 < chunks && isfinite(p0.x)) l_loc += p0.y * __expf(p0.x - m_all);
            if (c1 < chunks && isfinite(p1.x)) l_loc += p1.y * __expf(p1.x - m_all);
        }
        const float l_all = warp_sum(l_loc);
        if (lane == 0) {
            m_all_sh = m_all;
            l_all_sh = l_all;
        }
    }
    __syncthreads();

    int rk0 = 0, rk1 = 0;
    for (int j = 0; j < n_cand; ++j) {
        const float vj = all_v[j];
        const int ij = all_id[j];
        if (i0 < n_cand && strict_better(vj, ij, j, v0, id0, i0)) ++rk0;
        if (i1 < n_cand && strict_better(vj, ij, j, v1, id1, i1)) ++rk1;
    }
    if (i0 < n_cand && rk0 < n_rescore) { cand64_id[rk0] = id0; cand64_v[rk0] = v0; cand64_unary[rk0] = v0; }
    if (i1 < n_cand && rk1 < n_rescore) { cand64_id[rk1] = id1; cand64_v[rk1] = v1; cand64_unary[rk1] = v1; }
    __syncthreads();

    int32_t* out = cand_out + (int64_t) r * 2 * kDf2TopK;
    if (!head_q8) {
        pdl_launch_dependents();
        if (tid < kDf2TopK) {
            out[tid] = cand64_id[tid];
            out[kDf2TopK + tid] = __float_as_int(cand64_v[tid]);
        }
        if (tail_lse_out && warp == 0) {
            const float m_all = m_all_sh;
            const float u = (lane < kDf2TopK && cand64_id[lane] < n_vocab) ? cand64_unary[lane] : -INFINITY;
            const float term = (isfinite(u) && isfinite(m_all)) ? __expf(softcap_val(u, cap) - m_all) : 0.f;
            const float s16 = warp_sum(term);
            if (lane == 0) {
                tail_lse_out[2 * r] = m_all;
                tail_lse_out[2 * r + 1] = fmaxf(0.f, l_all_sh - s16);
            }
        }
        return;
    }

    if (n_splits == 1) {
        for (int c = warp; c < kDf2Rescore; c += 16) {
            const int id = cand64_id[c];
            float ex = -INFINITY;
            if (id >= 0 && id < n_vocab) {
                ex = head_planes
                         ? q8p_dot(head_q8, n_vocab, id, xh_sh, kHeadNb, lane)
                         : q80_dot(static_cast<const uint8_t*>(head_q8) + (size_t) id * kQ8Row, xh_sh, kHeadNb, lane);
            }
            if (lane == 0) cand64_v[c] = ex;
        }
        __syncthreads();
    } else {
        const int per = kDf2Rescore / n_splits;
        const int c_begin = by * per;
        const int c_end = c_begin + per;
        float4* scr_r = rescore_scr + (int64_t) r * kDf2Rescore;
        for (int c = c_begin + warp; c < c_end; c += 16) {
            const int id = cand64_id[c];
            float ex = -INFINITY;
            if (id >= 0 && id < n_vocab) {
                ex = head_planes
                         ? q8p_dot(head_q8, n_vocab, id, xh_sh, kHeadNb, lane)
                         : q80_dot(static_cast<const uint8_t*>(head_q8) + (size_t) id * kQ8Row, xh_sh, kHeadNb, lane);
            }
            if (lane == 0) {
#if defined(__HIP_PLATFORM_AMD__)
                auto* dst = reinterpret_cast<uint32_t*>(scr_r + c);
                __hip_atomic_store(dst + 0, static_cast<uint32_t>(id), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(dst + 1, __float_as_uint(ex), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(dst + 2, __float_as_uint(cand64_unary[c]), __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
#else
                scr_r[c] = make_float4(__int_as_float(id), ex, cand64_unary[c], 0.f);
#endif
            }
        }
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
        asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
        __threadfence();
#endif
        __syncthreads();
        if (tid == 0) {
#if defined(__HIP_PLATFORM_AMD__)
            sh_last = (__hip_atomic_fetch_add(done_cnt + r, 1u, __ATOMIC_ACQ_REL,
                                              __HIP_MEMORY_SCOPE_AGENT) == (uint32_t) (n_splits - 1));
#else
            sh_last = (atomicAdd(done_cnt + r, 1u) == (uint32_t) (n_splits - 1));
#endif
        }
        __syncthreads();
        if (!sh_last) return;
        if (tid == 0) {
#if defined(__HIP_PLATFORM_AMD__)
            __hip_atomic_store(done_cnt + r, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
            done_cnt[r] = 0u;
#endif
        }
        if (tid < kDf2Rescore) {
#if defined(__HIP_PLATFORM_AMD__)
            const auto* src_w = reinterpret_cast<const uint32_t*>(scr_r + tid);
            cand64_id[tid] = static_cast<int>(__hip_atomic_load(src_w + 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
            cand64_v[tid] = __uint_as_float(__hip_atomic_load(src_w + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
            cand64_unary[tid] =
                __uint_as_float(__hip_atomic_load(src_w + 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
#else
            const float4 v = scr_r[tid];
            cand64_id[tid] = __float_as_int(v.x);
            cand64_v[tid] = v.y;
            cand64_unary[tid] = v.z;
#endif
        }
        if (need_lse && warp == 15) {
            const float2* lr = part_lse + (int64_t) r * chunks;
            const int c0 = lane, c1 = lane + 32;
            const float2 p0 = c0 < chunks ? lr[c0] : make_float2(-INFINITY, 0.f);
            const float2 p1 = c1 < chunks ? lr[c1] : make_float2(-INFINITY, 0.f);
            const float m_all = warp_max(fmaxf(p0.x, p1.x));
            float l_loc = 0.f;
            if (isfinite(m_all)) {
                if (c0 < chunks && isfinite(p0.x)) l_loc += p0.y * __expf(p0.x - m_all);
                if (c1 < chunks && isfinite(p1.x)) l_loc += p1.y * __expf(p1.x - m_all);
            }
            const float l_all = warp_sum(l_loc);
            if (lane == 0) {
                m_all_sh = m_all;
                l_all_sh = l_all;
            }
        }
        __syncthreads();
    }
    pdl_launch_dependents();

    if (tid < kDf2Rescore) {
        const float mv = cand64_v[tid];
        const int mi = cand64_id[tid] < n_vocab ? cand64_id[tid] : 0x7fffffff;
        int rk = 0;
        for (int j = 0; j < kDf2Rescore; ++j) {
            const int ji = cand64_id[j] < n_vocab ? cand64_id[j] : 0x7fffffff;
            if (strict_better(cand64_v[j], ji, j, mv, mi, tid)) ++rk;
        }
        if (rk < kDf2TopK) {
            out[rk] = mi;
            out[kDf2TopK + rk] = __float_as_int(mv);
            win16_unary[rk] = mi < n_vocab ? cand64_unary[tid] : -INFINITY;
        }
    }
    if (tail_lse_out) {
        __syncthreads();
        if (warp == 0) {
            const float m_all = m_all_sh;
            const float u = lane < kDf2TopK ? win16_unary[lane] : -INFINITY;
            const float term = (isfinite(u) && isfinite(m_all)) ? __expf(softcap_val(u, cap) - m_all) : 0.f;
            const float s16 = warp_sum(term);
            if (lane == 0) {
                tail_lse_out[2 * r] = m_all;
                tail_lse_out[2 * r + 1] = fmaxf(0.f, l_all_sh - s16);
            }
        }
    }
}

// ---- 16-warp 128-bit vectorized bilinear candidate selector with full-vocabulary calibrated confidence ----------------

__global__ void __launch_bounds__(512) select_kernel(const int32_t* meta, int meta_stride, const int32_t* cand,
                                                     const float* tail_lse, const float* g,
                                                     const uint16_t* __restrict__ pred,
                                                     const uint16_t* __restrict__ succ, int n_drafts, float cap,
                                                     int32_t* ids_out, int ids_stride, float* conf_out, int conf_stride) {
    __shared__ __align__(16) float pg[kDf2Rank];
    __shared__ float sc_sh[kDf2TopK];
    __shared__ int32_t prev_s;

    const int s = (int) blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    pdl_wait();

    for (int d = 0; d < n_drafts; ++d) {
        const int r = s * n_drafts + d;
        const int32_t prev = d == 0 ? meta[s * meta_stride] : prev_s;
        if (tid < kDf2Rank)
            pg[tid] = prev >= 0 ? bf16f(__ldg(pred + (int64_t) prev * kDf2Rank + tid)) * g[(int64_t) r * kDf2Rank + tid]
                                : 0.f;
        __syncthreads();

        const int32_t id = cand[r * 2 * kDf2TopK + warp];
        float dot = 0.f;
        if (id >= 0) {
            const uint4 sv = __ldg(reinterpret_cast<const uint4*>(succ + (int64_t) id * kDf2Rank) + lane);
            const float4 p0 = reinterpret_cast<const float4*>(pg)[2 * lane];
            const float4 p1 = reinterpret_cast<const float4*>(pg)[2 * lane + 1];
            dot += p0.x * bf16f((uint16_t) (sv.x & 0xffffu));
            dot += p0.y * bf16f((uint16_t) (sv.x >> 16));
            dot += p0.z * bf16f((uint16_t) (sv.y & 0xffffu));
            dot += p0.w * bf16f((uint16_t) (sv.y >> 16));
            dot += p1.x * bf16f((uint16_t) (sv.z & 0xffffu));
            dot += p1.y * bf16f((uint16_t) (sv.z >> 16));
            dot += p1.z * bf16f((uint16_t) (sv.w & 0xffffu));
            dot += p1.w * bf16f((uint16_t) (sv.w >> 16));
            dot = warp_sum(dot);
        }
        if (lane == 0) sc_sh[warp] = __int_as_float(cand[r * 2 * kDf2TopK + kDf2TopK + warp]) + dot;
        __syncthreads();

        if (warp == 0) {
            float bv = lane < kDf2TopK ? sc_sh[lane] : -INFINITY;
            int32_t bi = lane < kDf2TopK ? cand[r * 2 * kDf2TopK + lane] : 0x7fffffff;
            const float my_sc = bv;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (better_cand(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            const float top = softcap_val(bv, cap);
            float m_ref = top, tail_term = 0.f;
            if (tail_lse) {
                const float m_t = tail_lse[2 * r];
                const float l_t = tail_lse[2 * r + 1];
                if (isfinite(m_t) && l_t > 0.f) {
                    m_ref = fmaxf(top, m_t);
                    tail_term = l_t * __expf(m_t - m_ref);
                }
            }
            const float my_cap = lane < kDf2TopK ? softcap_val(my_sc, cap) : -INFINITY;
            const float z16 = warp_sum(lane < kDf2TopK ? __expf(my_cap - m_ref) : 0.f);
            if (lane == 0) {
                ids_out[s * ids_stride + d] = bi;
                conf_out[s * conf_stride + d] = __expf(top - m_ref) / (z16 + tail_term);
                prev_s = bi;
            }
        }
        if (d + 1 < n_drafts) __syncthreads();
    }
    pdl_launch_dependents();
}

}  // namespace

void dflash2_pack_tap_bf16(const float* tap, int64_t tap_stride, int rows, void* act_bf16, void* stream) {
    if (rows <= 0) return;
    launch_pdl(pack_tap_bf16_kernel, dim3((unsigned) rows, 36u), dim3(256), 0, (cudaStream_t) stream, tap, tap_stride,
               static_cast<uint16_t*>(act_bf16));
    if (!stream) cudaDeviceSynchronize();
    check("pack_tap_bf16");
}

void dflash2_pack_tap_q8_1(const float* tap, int64_t tap_stride, int rows, void* act_q8_1, void* stream) {
    if (rows <= 0) return;
    launch_pdl(pack_tap_q8_1_kernel, dim3((unsigned) rows, 36u), dim3(256), 0, (cudaStream_t) stream, tap, tap_stride,
               static_cast<Q81*>(act_q8_1));
    if (!stream) cudaDeviceSynchronize();
    check("pack_tap_q8_1");
}

void dflash2_split_fc_q8(const void* fc_q8_full, void* fc_q8_parts, void* stream) {
    constexpr int64_t total = (int64_t) kWidth * kDf2Targets * kHeadNb;
    split_fc_q8_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(fc_q8_full), static_cast<uint8_t*>(fc_q8_parts));
    if (!stream) cudaDeviceSynchronize();
    check("split_fc_q8");
}

void dflash2_make_mask(const uint16_t* embedding, int32_t mask_id, const float* embed_norm, float eps, float* mask_out,
                       void* stream) {
    make_mask_kernel<<<1, kThreads, 0, (cudaStream_t) stream>>>(embedding, mask_id, embed_norm, eps, mask_out);
    if (!stream) cudaDeviceSynchronize();
    check("make_mask");
}

void dflash2_block_inputs_batch(const uint16_t* embedding, const int32_t* meta, const float* embed_norm, float eps,
                                const float* mask, int block, int count, float* x, void* stream) {
    if (count <= 0 || block <= 0) return;
    launch_pdl(block_inputs_batch_kernel, dim3((unsigned) block, (unsigned) count), dim3(kThreads), 0, (cudaStream_t) stream,
               embedding, meta, embed_norm, eps, mask, block, x);
    if (!stream) cudaDeviceSynchronize();
    check("block_inputs_batch");
}

void dflash2_conv_gemm_pack(const void* w_conv, const float* w_scale, bool fp4, const void* act_in, const float* xn,
                            const float* base, int block, int count, float* dyn, int64_t ld_dyn, void* act_bf16,
                            float* partial, int32_t* tickets, void* stream) {
    const int rows = count * block;
    if (rows <= 0 || block <= 0) return;
#if defined(__HIP_PLATFORM_AMD__)
    if (block > 32) throw std::runtime_error("inkling2 dflash2 conv_gemm_pack: block exceeds 32");
    const cudaStream_t st = (cudaStream_t) stream;
    const int slots_chunk = std::max(1, 32 / block);
    for (int s0 = 0; s0 < count; s0 += slots_chunk) {
        const int cn = std::min(slots_chunk, count - s0);
        const int sub_t = cn * block;
        const int t0 = s0 * block;
        const auto* a_in = static_cast<const uint16_t*>(act_in) + (int64_t) t0 * kWidth;
        const float* xn_in = xn + (int64_t) t0 * kWidth;
        float* dyn_out = dyn + (int64_t) t0 * ld_dyn;
        auto* a_out = static_cast<uint16_t*>(act_bf16) + (int64_t) t0 * kWidth;
        if (fp4) {
            if (sub_t <= 8)
                launch_pdl(conv_gemm_pack_kernel<true, 1>, dim3(9u, 6u), dim3(128), 0, st,
                           static_cast<const uint8_t*>(w_conv), w_scale, a_in, xn_in, base, block, sub_t, dyn_out,
                           ld_dyn, a_out, partial, tickets);
            else if (sub_t <= 16)
                launch_pdl(conv_gemm_pack_kernel<true, 2>, dim3(9u, 6u), dim3(128), 0, st,
                           static_cast<const uint8_t*>(w_conv), w_scale, a_in, xn_in, base, block, sub_t, dyn_out,
                           ld_dyn, a_out, partial, tickets);
            else
                launch_pdl(conv_gemm_pack_kernel<true, 4>, dim3(9u, 6u), dim3(128), 0, st,
                           static_cast<const uint8_t*>(w_conv), w_scale, a_in, xn_in, base, block, sub_t, dyn_out,
                           ld_dyn, a_out, partial, tickets);
        } else {
            if (sub_t <= 8)
                launch_pdl(conv_gemm_pack_kernel<false, 1>, dim3(9u, 6u), dim3(128), 0, st,
                           static_cast<const uint8_t*>(w_conv), w_scale, a_in, xn_in, base, block, sub_t, dyn_out,
                           ld_dyn, a_out, partial, tickets);
            else if (sub_t <= 16)
                launch_pdl(conv_gemm_pack_kernel<false, 2>, dim3(9u, 6u), dim3(128), 0, st,
                           static_cast<const uint8_t*>(w_conv), w_scale, a_in, xn_in, base, block, sub_t, dyn_out,
                           ld_dyn, a_out, partial, tickets);
            else
                launch_pdl(conv_gemm_pack_kernel<false, 4>, dim3(9u, 6u), dim3(128), 0, st,
                           static_cast<const uint8_t*>(w_conv), w_scale, a_in, xn_in, base, block, sub_t, dyn_out,
                           ld_dyn, a_out, partial, tickets);
        }
    }
    if (!stream) cudaDeviceSynchronize();
    check("conv_gemm_pack");
#else
    (void) w_conv;
    (void) w_scale;
    (void) fp4;
    (void) act_in;
    (void) xn;
    (void) base;
    (void) dyn;
    (void) ld_dyn;
    (void) act_bf16;
    (void) partial;
    (void) tickets;
    (void) stream;
    throw std::runtime_error("inkling2 dflash2 conv_gemm_pack requires HIP");
#endif
}

void dflash2_conv2_pack(const float* z, const float* dyn, int64_t ld_dyn, const float* base, int block, int count,
                        void* act_bf16, float* y_opt, void* stream) {
    const int rows = count * block;
    if (rows <= 0) return;
    launch_pdl(conv2_pack_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, z, dyn, ld_dyn, base, block,
               static_cast<uint16_t*>(act_bf16), y_opt);
    if (!stream) cudaDeviceSynchronize();
    check("conv2_pack");
}

void dflash2_conv2_add(const float* z, const float* dyn, int64_t ld_dyn, const float* base, int block, int count,
                       float* x, void* stream) {
    const int rows = count * block;
    if (rows <= 0) return;
    launch_pdl(conv2_add_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, z, dyn, ld_dyn, base, block, x);
    if (!stream) cudaDeviceSynchronize();
    check("conv2_add");
}

void dflash2_conv2_add_norm_pack(const float* z, const float* dyn, int64_t ld_dyn, const float* base, int block,
                                 int count, float* x, const float* norm_w, float eps, void* act_bf16, float* xn_out,
                                 void* stream) {
    const int rows = count * block;
    if (rows <= 0) return;
    launch_pdl(conv2_add_norm_pack_kernel, dim3((unsigned) rows), dim3(512), 0, (cudaStream_t) stream, z, dyn, ld_dyn,
               base, block, x, norm_w, eps, static_cast<uint16_t*>(act_bf16), xn_out);
    if (!stream) cudaDeviceSynchronize();
    check("conv2_add_norm_pack");
}

void dflash2_block_qk_prep_batch(const float* q, const float* kb, const float* vb, const float* q_norm, const float* k_norm,
                                 float eps, float rope_base, const int32_t* meta, int block, int count, float* q_out,
                                 const DsBatchKv& kv, int64_t cap, void* stream, int n_q, int n_kv) {
    const int rows = count * block;
    if (rows <= 0) return;
    launch_pdl(block_qk_prep_batch_kernel, dim3((unsigned) rows, (unsigned) (n_q + n_kv)), dim3(kDf2HeadDim), 0,
               (cudaStream_t) stream, q, kb, vb, q_norm, k_norm, eps, make_df2_rope(rope_base), meta, block, q_out, kv,
               cap, n_q, n_kv);
    if (!stream) cudaDeviceSynchronize();
    check("block_qk_prep_batch");
}

void dflash2_nvfp4p_split_k(const void* src, int64_t rows, int64_t K, void* dst_lo, void* dst_hi, void* stream) {
    if (rows <= 0 || K <= 0) return;
    if (rows % 128 != 0 || (K / 2) % 64 != 0)
        throw std::runtime_error("inkling2 dflash2 nvfp4p_split_k: unaligned dimensions");
    nvfp4p_split_k_kernel<<<dim3((unsigned) rows), dim3(256), 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(src), rows, K, static_cast<uint8_t*>(dst_lo), static_cast<uint8_t*>(dst_hi));
    if (!stream) cudaDeviceSynchronize();
    check("nvfp4p_split_k");
}

void dflash2_kv_commit_tp2_batch(const float* kb, const float* vb, const float* k_norm, float eps, float rope_base,
                                 const int32_t* pos, int rows, const DsCommitSegs& segs, const DsCommitSegs& segs0,
                                 const DsCommitSegs& segs1, int64_t cap, void* stream) {
    if (rows <= 0) return;
    launch_pdl(kv_commit_tp2_batch_kernel, dim3((unsigned) rows, kDf2KvHeads), dim3(kDf2HeadDim), 0,
               (cudaStream_t) stream, kb, vb, k_norm, eps, make_df2_rope(rope_base), pos, segs, segs0, segs1, cap);
    if (!stream) cudaDeviceSynchronize();
    check("kv_commit_tp2_batch");
}

void dflash2_kv_extract_tp2(const uint16_t* k0, const uint16_t* v0, uint16_t* k_lo, uint16_t* v_lo, uint16_t* k_hi,
                            uint16_t* v_hi, int64_t lo, int64_t hi, int64_t cap, void* stream) {
    if (hi <= lo) return;
    const int64_t span = cap > 0 ? std::min<int64_t>(hi - lo, cap) : (hi - lo);
    const int64_t p0 = hi - span;
    if (span <= 0) return;
    kv_extract_tp2_kernel<<<dim3((unsigned) span, kDf2KvHeads), dim3(kDf2HeadDim), 0, (cudaStream_t) stream>>>(
        k0, v0, k_lo, v_lo, k_hi, v_hi, p0, cap);
    if (!stream) cudaDeviceSynchronize();
    check("kv_extract_tp2");
}

void dflash2_tp2_push_z(const float* z_loc, float* const peer_z_unc[4], int rows, uint32_t* seq_d, uint32_t* peer_flag,
                        bool sys_wb, void* stream) {
    if (rows <= 0) return;
    launch_pdl(tp2_push_z_kernel, dim3((unsigned) rows), dim3(256), 0, (cudaStream_t) stream, z_loc, peer_z_unc[0],
               peer_z_unc[1], peer_z_unc[2], peer_z_unc[3], seq_d, peer_flag, sys_wb);
    if (!stream) cudaDeviceSynchronize();
    check("tp2_push_z");
}

void dflash2_tp2_ar_conv2_add_norm_pack(const float* z_loc, float* const my_z_unc[4], uint32_t* wait_seq_d,
                                        const uint32_t* my_flag, const float* dyn, int64_t ld_dyn, const float* base,
                                        int block, int count, float* x, const float* norm_w, float eps, void* act_bf16,
                                        float* xn_out, void* stream) {
    const int rows = count * block;
    if (rows <= 0) return;
    launch_pdl(tp2_ar_conv2_add_norm_pack_kernel, dim3((unsigned) rows), dim3(512), 0, (cudaStream_t) stream, z_loc,
               my_z_unc[0], my_z_unc[1], my_z_unc[2], my_z_unc[3], wait_seq_d, my_flag, dyn, ld_dyn, base, block, x,
               norm_w, eps, static_cast<uint16_t*>(act_bf16), xn_out);
    if (!stream) cudaDeviceSynchronize();
    check("tp2_ar_conv2_add_norm_pack");
}

void dflash2_tp2_ar_conv2_add(const float* z_loc, float* const my_z_unc[4], uint32_t* wait_seq_d, const uint32_t* my_flag,
                              const float* dyn, int64_t ld_dyn, const float* base, int block, int count, float* x,
                              void* stream) {
    const int rows = count * block;
    if (rows <= 0) return;
    launch_pdl(tp2_ar_conv2_add_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, z_loc,
               my_z_unc[0], my_z_unc[1], my_z_unc[2], my_z_unc[3], wait_seq_d, my_flag, dyn, ld_dyn, base, block, x);
    if (!stream) cudaDeviceSynchronize();
    check("tp2_ar_conv2_add");
}

void dflash2_norm_draft_pack(const float* x, const float* norm_w, float eps, int block, int count, int n_drafts,
                             void* act_bf16, void* hq_q8_1, float* hd_opt, void* stream,
                             void* peer_act_unc, uint32_t* seq_d, uint32_t* done_cnt, uint32_t* peer_flag,
                             bool sys_wb) {
    const int rows = count * n_drafts;
    if (rows <= 0) return;
    launch_pdl(norm_draft_pack_kernel, dim3((unsigned) rows), dim3(512), 0, (cudaStream_t) stream, x, norm_w, eps, block,
               n_drafts, static_cast<uint16_t*>(act_bf16), static_cast<Q81*>(hq_q8_1), hd_opt,
               static_cast<uint16_t*>(peer_act_unc), seq_d, done_cnt, peer_flag, sys_wb);
    if (!stream) cudaDeviceSynchronize();
    check("norm_draft_pack");
}

namespace {
size_t top16_rescore_off(int rows, int chunks) {
    const size_t base = (size_t) rows * chunks * (kDf2TopK + 1) * sizeof(float2);
    return (base + 15) & ~size_t(15);
}
size_t top16_done_off(int rows, int chunks) {
    return top16_rescore_off(rows, chunks) + (size_t) rows * kDf2Rescore * sizeof(float4);
}
}  // namespace

size_t dflash2_top16_scratch_bytes(int max_rows, int n_vocab) {
    const int chunks = (n_vocab + kTopChunk - 1) / kTopChunk;
    return top16_done_off(max_rows, chunks) + (size_t) max_rows * sizeof(uint32_t);
}

void dflash2_top16_part(const float* logits, int rows, int n_vocab_slice, int vocab_offset, int total_chunks,
                        int chunk_offset, float cap, void* scratch, bool want_lse, void* stream, int ld_logits) {
    if (rows <= 0 || n_vocab_slice <= 0) return;
    if (total_chunks > 64) throw std::runtime_error("inkling2 dflash2 top16: vocabulary exceeds 64 * 4096");
    const int ld = ld_logits > 0 ? ld_logits : n_vocab_slice;
    const int chunks = (n_vocab_slice + kTopChunk - 1) / kTopChunk;
    auto* part = static_cast<float2*>(scratch);
    float2* part_lse = want_lse ? part + (size_t) rows * total_chunks * kDf2TopK : nullptr;
    auto* done_cnt = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(scratch) + top16_done_off(rows, total_chunks));
    launch_pdl(top16_part_kernel, dim3((unsigned) rows, (unsigned) chunks), dim3(256), 0, (cudaStream_t) stream, logits,
               ld, n_vocab_slice, vocab_offset, total_chunks, chunk_offset, cap, part, part_lse, done_cnt);
    if (!stream) cudaDeviceSynchronize();
    check("top16_part");
}

void dflash2_top16_rescore(const void* head_q8, bool head_planes, const void* hq, int rows, int n_vocab, float cap,
                           void* scratch, int32_t* cand_out, float* tail_lse_out, void* stream) {
    if (rows <= 0) return;
    const int chunks = (n_vocab + kTopChunk - 1) / kTopChunk;
    if (chunks > 64) throw std::runtime_error("inkling2 dflash2 top16: vocabulary exceeds 64 * 4096");
    auto* part = static_cast<float2*>(scratch);
    const float2* part_lse = tail_lse_out ? part + (size_t) rows * chunks * kDf2TopK : nullptr;
    auto* rescore_scr = reinterpret_cast<float4*>(static_cast<uint8_t*>(scratch) + top16_rescore_off(rows, chunks));
    auto* done_cnt = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(scratch) + top16_done_off(rows, chunks));
    const int n_splits = !head_q8 ? 1 : (rows <= 8 ? 8 : (rows <= 16 ? 4 : 2));
    launch_pdl(top16_rescore_kernel, dim3((unsigned) rows, (unsigned) n_splits), dim3(512), 0, (cudaStream_t) stream,
               part, part_lse, chunks, head_q8, head_planes, static_cast<const Q81*>(hq), n_vocab, cap, rescore_scr,
               done_cnt, cand_out, tail_lse_out);
    if (!stream) cudaDeviceSynchronize();
    check("top16_rescore");
}

void dflash2_top16(const float* logits, const void* head_q8, bool head_planes, const void* hq, int rows, int n_vocab,
                   float cap, void* scratch, int32_t* cand_out, float* tail_lse_out, void* stream, int ld_logits) {
    if (rows <= 0) return;
    const int chunks = (n_vocab + kTopChunk - 1) / kTopChunk;
    dflash2_top16_part(logits, rows, n_vocab, 0, chunks, 0, cap, scratch, tail_lse_out != nullptr, stream, ld_logits);
    dflash2_top16_rescore(head_q8, head_planes, hq, rows, n_vocab, cap, scratch, cand_out, tail_lse_out, stream);
}

void dflash2_select(const int32_t* meta, int meta_stride, const int32_t* cand, const float* tail_lse, const float* g,
                    const uint16_t* pred, const uint16_t* succ, int count, int n_drafts, float cap, int32_t* ids_out,
                    int ids_stride, float* conf_out, int conf_stride, void* stream) {
    if (count <= 0 || n_drafts <= 0) return;
    launch_pdl(select_kernel, dim3((unsigned) count), dim3(512), 0, (cudaStream_t) stream, meta, meta_stride, cand,
               tail_lse, g, pred, succ, n_drafts, cap, ids_out, ids_stride, conf_out, conf_stride);
    if (!stream) cudaDeviceSynchronize();
    check("select");
}

}  // namespace basalt::models::inkling2
