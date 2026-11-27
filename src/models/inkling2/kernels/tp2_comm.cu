// src/models/inkling2/kernels/tp2_comm.cu - Dual-R9700 P2P AllReduce & head logits synchronization kernels.
#include "basalt/models/inkling2/tp2_comm.hpp"

#include "basalt/log.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "glue_common.cuh"
#include "prep.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace basalt::models::inkling2 {
namespace {

struct P2pSlots {
    float* slots[4] = {};
};

__device__ __forceinline__ bool tp2_expert_mine(int32_t eid, float ws, int rank, const uint32_t* owner_mask) {
    if (eid < 0 || ws == 0.f) return false;
    return owner_mask ? (((owner_mask[eid >> 5] >> (eid & 31u)) & 1u) == (uint32_t) rank)
                      : ((eid & 1) == rank);
}

__device__ __forceinline__ void tp2_lds_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait 0xffff" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void tp2_spin_backoff() {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_sleep 1" ::: "memory");
#endif
}

__device__ __forceinline__ void sys_wb_fence(bool sys_wb) {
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

bool tp2_sys_wb_enabled() {
    static const bool v = []() {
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

__global__ __launch_bounds__(256)
void tp2_allreduce_push9_kernel(const float* __restrict__ src,
                                float* __restrict__ dst,
                                P2pSlots peer_slots,
                                P2pSlots my_slots,
                                uint32_t* __restrict__ seq_d,
                                uint32_t* __restrict__ peer_flag_base,
                                uint32_t* __restrict__ my_flag_base,
                                int n_floats,
                                bool skip_ack,
                                bool sys_wb) {
    __shared__ uint32_t sh_s;
    const int b = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        sh_s = ++seq_d[b];
    }
    __syncthreads();
    const uint32_t s = sh_s;
    const int slot = (int) (s & 3u);
    float* __restrict__ pdst = peer_slots.slots[slot];
    const float* __restrict__ msrc = my_slots.slots[slot];

    const int raw_chunk = (n_floats + Tp2Comm::kDecodeArBlocks - 1) / Tp2Comm::kDecodeArBlocks;
    const int chunk = (raw_chunk + 3) & ~3;
    const int lo = min(b * chunk, n_floats);
    const int hi = min(lo + chunk, n_floats);
    const int count = hi - lo;
    const bool aligned = (((uintptr_t) src & 15u) == 0u) && (((uintptr_t) dst & 15u) == 0u);

    if (aligned) {
        const int n4 = count >> 2;
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src + lo);
        float4* __restrict__ p4 = reinterpret_cast<float4*>(pdst + lo);
        for (int i = tid; i < n4; i += blockDim.x) p4[i] = s4[i];
        for (int i = (n4 << 2) + tid; i < count; i += blockDim.x) pdst[lo + i] = src[lo + i];
    } else {
        for (int i = tid; i < count; i += blockDim.x) pdst[lo + i] = src[lo + i];
    }
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
    __syncthreads();
    if (tid == 0) {
        sys_wb_fence(sys_wb);
        if (!skip_ack && count > 0) {
            const uint32_t ack = __hip_atomic_load(
                reinterpret_cast<const uint32_t*>(pdst + hi - 1), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            asm volatile("" : : "r"(ack) : "memory");
        }
        __hip_atomic_store(peer_flag_base + b * 16, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_flag_base + b * 16, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < s) {
            tp2_spin_backoff();
        }
    }
    __syncthreads();

    if (aligned) {
        const int n4 = count >> 2;
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src + lo);
        const float4* __restrict__ m4 = reinterpret_cast<const float4*>(msrc + lo);
        float4* __restrict__ d4 = reinterpret_cast<float4*>(dst + lo);
        for (int i = tid; i < n4; i += blockDim.x) {
            const float4 a = s4[i];
            const float4 v = m4[i];
            d4[i] = make_float4(a.x + v.x, a.y + v.y, a.z + v.z, a.w + v.w);
        }
        for (int i = (n4 << 2) + tid; i < count; i += blockDim.x) dst[lo + i] = src[lo + i] + msrc[lo + i];
    } else {
        for (int i = tid; i < count; i += blockDim.x) dst[lo + i] = src[lo + i] + msrc[lo + i];
    }
}

__global__ __launch_bounds__(256)
void head_softcap_scatter_kernel(const float* __restrict__ src,
                                 float* __restrict__ dst,
                                 int head_rows,
                                 int src_cols,
                                 int dst_col0,
                                 int dst_stride,
                                 float cap) {
    const int r = (int) blockIdx.y;
    const int idx = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= head_rows) return;
    const float* srow = src + (size_t) r * src_cols;
    float* drow = dst + (size_t) r * dst_stride + dst_col0;
    const uintptr_t d_addr = reinterpret_cast<uintptr_t>(drow);
    const bool dst_4b = (d_addr & 3u) == 0u;
    const int pre = dst_4b ? min(src_cols, (int) ((4u - ((d_addr >> 2) & 3u)) & 3u)) : src_cols;
    const int rem = max(0, src_cols - pre);
    const int n4 = dst_4b ? (rem >> 2) : 0;
    const int tail_start = pre + (n4 << 2);
    auto sc = [&](float v, float inv) -> float { return cap > 0.f ? cap * tanhf(v * inv) : v; };
    const float inv = cap > 0.f ? (1.f / cap) : 0.f;

    if (idx < n4) {
        const int c = pre + (idx << 2);
        const float4 v = (((reinterpret_cast<uintptr_t>(srow + c) & 15u) == 0u))
                             ? *reinterpret_cast<const float4*>(srow + c)
                             : make_float4(srow[c], srow[c + 1], srow[c + 2], srow[c + 3]);
        *reinterpret_cast<float4*>(drow + c) = make_float4(sc(v.x, inv), sc(v.y, inv), sc(v.z, inv), sc(v.w, inv));
    }
    if (dst_4b) {
        if (idx < pre) drow[idx] = sc(srow[idx], inv);
        const int tc = tail_start + idx;
        if (tc < src_cols) drow[tc] = sc(srow[tc], inv);
    } else {
        for (int c = idx; c < src_cols; c += (int) (gridDim.x * blockDim.x)) drow[c] = sc(srow[c], inv);
    }
}

__global__ __launch_bounds__(256)
void head_softcap_scatter_f4_kernel(const float* __restrict__ src,
                                    float* __restrict__ dst,
                                    int head_rows,
                                    int src_cols,
                                    int dst_col0,
                                    int dst_stride,
                                    float cap) {
    const int r = (int) blockIdx.y;
    const int i4 = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int n4 = src_cols >> 2;
    if (r >= head_rows || i4 >= n4) return;
    const float4 v = reinterpret_cast<const float4*>(src + (size_t) r * src_cols)[i4];
    float4 out = v;
    if (cap > 0.f) {
        const float inv = 1.f / cap;
        out = make_float4(cap * tanhf(v.x * inv), cap * tanhf(v.y * inv), cap * tanhf(v.z * inv), cap * tanhf(v.w * inv));
    }
    reinterpret_cast<float4*>(dst + (size_t) r * dst_stride + dst_col0)[i4] = out;
}

__global__ __launch_bounds__(64)
void head_signal_kernel(uint32_t* __restrict__ seq_d, uint32_t* __restrict__ head_flag,
                        const float* __restrict__ peer_tail, bool sys_wb) {
    if (threadIdx.x == 0) {
        sys_wb_fence(sys_wb);
        if (peer_tail) {
            const uint32_t ack = __hip_atomic_load(
                reinterpret_cast<const uint32_t*>(peer_tail), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            asm volatile("" : : "r"(ack) : "memory");
        }
        const uint32_t s = ++(*seq_d);
        __hip_atomic_store(head_flag, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ __launch_bounds__(64)
void head_wait_kernel(uint32_t* __restrict__ seq_d, const uint32_t* __restrict__ head_flag) {
    if (threadIdx.x == 0) {
        const uint32_t s = ++(*seq_d);
        while (__hip_atomic_load(head_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < s) {
            tp2_spin_backoff();
        }
    }
}

__global__ __launch_bounds__(256)
void add_f32_kernel(float* __restrict__ a, const float* __restrict__ b, int n) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int n4 = n >> 2;
    if (i < n4 && (((uintptr_t) a & 15u) == 0u) && (((uintptr_t) b & 15u) == 0u)) {
        const float4 va = reinterpret_cast<const float4*>(a)[i];
        const float4 vb = reinterpret_cast<const float4*>(b)[i];
        reinterpret_cast<float4*>(a)[i] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    } else if (i < n && !((((uintptr_t) a & 15u) == 0u) && (((uintptr_t) b & 15u) == 0u))) {
        a[i] += b[i];
    }
    const int tail = (n4 << 2) + i;
    if ((((uintptr_t) a & 15u) == 0u) && (((uintptr_t) b & 15u) == 0u) && tail < n) {
        a[tail] += b[tail];
    }
}

__global__ __launch_bounds__(256)
void f32_to_fp16_clamped_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int n) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int base = i << 2;
    if (base + 4 <= n) {
        const float4 v = *reinterpret_cast<const float4*>(src + base);
        auto c = [](float x) { return static_cast<_Float16>(fminf(fmaxf(x, -65504.f), 65504.f)); };
        using h2 = _Float16 __attribute__((ext_vector_type(2)));
        const uint32_t lo = __builtin_bit_cast(uint32_t, h2{c(v.x), c(v.y)});
        const uint32_t hi = __builtin_bit_cast(uint32_t, h2{c(v.z), c(v.w)});
        *reinterpret_cast<uint2*>(dst + base) = make_uint2(lo, hi);
    } else if (base < n) {
        for (int q = 0; q < 4 && base + q < n; ++q) {
            const float x = fminf(fmaxf(src[base + q], -65504.f), 65504.f);
            dst[base + q] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(x));
        }
    }
}

__global__ __launch_bounds__(256)
void sum_fp16_to_f32_kernel(float* __restrict__ dst, const uint16_t* __restrict__ a16,
                            const uint16_t* __restrict__ b16, int n) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int base = i << 2;
    if (base + 4 <= n) {
        const uint2 a4 = *reinterpret_cast<const uint2*>(a16 + base);
        const uint2 b4 = *reinterpret_cast<const uint2*>(b16 + base);
        using h2 = _Float16 __attribute__((ext_vector_type(2)));
        const h2 ha0 = __builtin_bit_cast(h2, a4.x);
        const h2 ha1 = __builtin_bit_cast(h2, a4.y);
        const h2 hb0 = __builtin_bit_cast(h2, b4.x);
        const h2 hb1 = __builtin_bit_cast(h2, b4.y);
        *reinterpret_cast<float4*>(dst + base) = make_float4(
            static_cast<float>(ha0[0]) + static_cast<float>(hb0[0]),
            static_cast<float>(ha0[1]) + static_cast<float>(hb0[1]),
            static_cast<float>(ha1[0]) + static_cast<float>(hb1[0]),
            static_cast<float>(ha1[1]) + static_cast<float>(hb1[1]));
    } else if (base < n) {
        for (int q = 0; q < 4 && base + q < n; ++q) {
            const _Float16 ha = __builtin_bit_cast(_Float16, a16[base + q]);
            const _Float16 hb = __builtin_bit_cast(_Float16, b16[base + q]);
            dst[base + q] = static_cast<float>(ha) + static_cast<float>(hb);
        }
    }
}

// ---- Wave 3A: Direct P2P Shader Push + Fused PostConv & MoE Combine ----

__device__ __forceinline__ uint16_t f32_to_fp16_clamped(float x) {
    return __builtin_bit_cast(uint16_t, static_cast<_Float16>(fminf(fmaxf(x, -65504.f), 65504.f)));
}

__global__ __launch_bounds__(256)
void tp2_allreduce_push9_fp16_kernel(const float* __restrict__ src,
                                     float* __restrict__ dst,
                                     P2pSlots peer_slots,
                                     P2pSlots my_slots,
                                     uint32_t* __restrict__ seq_d,
                                     uint32_t* __restrict__ peer_flag_base,
                                     uint32_t* __restrict__ my_flag_base,
                                     int n_floats,
                                     bool skip_ack,
                                     bool sys_wb) {
    __shared__ uint32_t sh_s;
    const int b = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        sh_s = ++seq_d[b];
    }
    __syncthreads();
    const uint32_t s = sh_s;
    const int slot = (int) (s & 3u);
    uint16_t* __restrict__ pdst16 = reinterpret_cast<uint16_t*>(peer_slots.slots[slot]);
    const uint16_t* __restrict__ msrc16 = reinterpret_cast<const uint16_t*>(my_slots.slots[slot]);

    const int raw_chunk = (n_floats + Tp2Comm::kDecodeArBlocks - 1) / Tp2Comm::kDecodeArBlocks;
    const int chunk = (raw_chunk + 7) & ~7;
    const int lo = min(b * chunk, n_floats);
    const int hi = min(lo + chunk, n_floats);
    const int count = hi - lo;
    const bool src_aligned = (((uintptr_t) src & 15u) == 0u) && ((lo & 7) == 0);
    const bool both_aligned = src_aligned && (((uintptr_t) dst & 15u) == 0u);

    using h2 = _Float16 __attribute__((ext_vector_type(2)));
    auto pk2 = [](float a, float d) -> uint32_t {
        return __builtin_bit_cast(
            uint32_t, h2{static_cast<_Float16>(fminf(fmaxf(a, -65504.f), 65504.f)),
                         static_cast<_Float16>(fminf(fmaxf(d, -65504.f), 65504.f))});
    };

    if (src_aligned) {
        const int n8 = count >> 3;
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src + lo);
        uint4* __restrict__ p4 = reinterpret_cast<uint4*>(pdst16 + lo);
        for (int i = tid; i < n8; i += blockDim.x) {
            const float4 v0 = s4[2 * i + 0];
            const float4 v1 = s4[2 * i + 1];
            p4[i] = make_uint4(pk2(v0.x, v0.y), pk2(v0.z, v0.w), pk2(v1.x, v1.y), pk2(v1.z, v1.w));
        }
        for (int i = (n8 << 3) + tid; i < count; i += blockDim.x) pdst16[lo + i] = f32_to_fp16_clamped(src[lo + i]);
    } else {
        for (int i = tid; i < count; i += blockDim.x) pdst16[lo + i] = f32_to_fp16_clamped(src[lo + i]);
    }
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
    __syncthreads();
    if (tid == 0) {
        sys_wb_fence(sys_wb);
        if (!skip_ack && count > 0) {
            const uint32_t ack = __hip_atomic_load(
                reinterpret_cast<const uint32_t*>(pdst16 + ((hi - 1) & ~1)), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            asm volatile("" : : "r"(ack) : "memory");
        }
        __hip_atomic_store(peer_flag_base + b * 16, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_flag_base + b * 16, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < s) {
            tp2_spin_backoff();
        }
    }
    __syncthreads();

    auto rnd_f = [](float x) -> float {
        return static_cast<float>(static_cast<_Float16>(fminf(fmaxf(x, -65504.f), 65504.f)));
    };
    if (both_aligned) {
        const int n8 = count >> 3;
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src + lo);
        const uint4* __restrict__ m4 = reinterpret_cast<const uint4*>(msrc16 + lo);
        float4* __restrict__ d4 = reinterpret_cast<float4*>(dst + lo);
        for (int i = tid; i < n8; i += blockDim.x) {
            const float4 a0 = s4[2 * i + 0];
            const float4 a1 = s4[2 * i + 1];
            const uint4 mv = m4[i];
            const h2 h0 = __builtin_bit_cast(h2, mv.x);
            const h2 h1 = __builtin_bit_cast(h2, mv.y);
            const h2 h2v = __builtin_bit_cast(h2, mv.z);
            const h2 h3 = __builtin_bit_cast(h2, mv.w);
            d4[2 * i + 0] = make_float4(rnd_f(a0.x) + static_cast<float>(h0[0]),
                                        rnd_f(a0.y) + static_cast<float>(h0[1]),
                                        rnd_f(a0.z) + static_cast<float>(h1[0]),
                                        rnd_f(a0.w) + static_cast<float>(h1[1]));
            d4[2 * i + 1] = make_float4(rnd_f(a1.x) + static_cast<float>(h2v[0]),
                                        rnd_f(a1.y) + static_cast<float>(h2v[1]),
                                        rnd_f(a1.z) + static_cast<float>(h3[0]),
                                        rnd_f(a1.w) + static_cast<float>(h3[1]));
        }
        for (int i = (n8 << 3) + tid; i < count; i += blockDim.x) {
            dst[lo + i] = rnd_f(src[lo + i]) + static_cast<float>(__builtin_bit_cast(_Float16, msrc16[lo + i]));
        }
    } else {
        for (int i = tid; i < count; i += blockDim.x) {
            dst[lo + i] = rnd_f(src[lo + i]) + static_cast<float>(__builtin_bit_cast(_Float16, msrc16[lo + i]));
        }
    }
}

bool tp2_skip_ack() {
    static const bool v = []() {
        if (const char* e = std::getenv("BASALT_TP2_SKIP_ACK")) {
            return e[0] != '\0' && !(e[0] == '0' && e[1] == '\0');
        }
        return false;
    }();
    return v;
}

template <bool USE_FP16, bool ALIGNED>
__global__ __launch_bounds__(288)
void tp2_allreduce_moe_postconv_vec_kernel(const float* __restrict__ ex_rows,
                                            const float* __restrict__ rw,
                                            const int32_t* __restrict__ ids,
                                            int rows,
                                            int k,
                                            int rank,
                                            P2pSlots peer_slots,
                                            P2pSlots my_slots,
                                            uint32_t* __restrict__ seq_d,
                                            uint32_t* __restrict__ peer_flag_base,
                                            uint32_t* __restrict__ my_flag_base,
                                            const int32_t* __restrict__ pos,
                                            const float* __restrict__ taps,
                                            float* __restrict__ ring,
                                            const float* __restrict__ resid,
                                            float* __restrict__ out,
                                            float* __restrict__ tap,
                                            const uint32_t* __restrict__ owner_mask,
                                            bool skip_ack,
                                            bool sys_wb) {
    static_assert(kWidth == Tp2Comm::kDecodeArBlocks * 288 * 4, "expected kWidth == 2304");
    struct alignas(16) Slot16 {
        uint2 h;
        uint2 pad;
    };
    static constexpr int kVecMaxRows = 8;
    __shared__ uint32_t sh_s;
    __shared__ float sh_rw[kVecMaxRows][16];
    __shared__ uint8_t sh_mine[kVecMaxRows][16];
    __shared__ __align__(16) union {
        float4 v[kVecMaxRows][288];
        Slot16 loc16[kVecMaxRows][288];
    } sh_v;

    const int b = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane_b = b * 288 + tid;
    const int c0 = lane_b * 4;
    if (tid == 0) sh_s = ++seq_d[b];

    const bool cache_routing = (k <= 16 && rows <= kVecMaxRows);
    if (cache_routing && tid < rows * k) {
        const int rr = tid / k, si = tid - rr * k;
        const int32_t eid = ids[tid];
        const float ws = rw[tid];
        const bool mine = tp2_expert_mine(eid, ws, rank, owner_mask);
        sh_mine[rr][si] = mine ? 1u : 0u;
        sh_rw[rr][si] = mine ? ws : 0.f;
    }
    tp2_lds_barrier();
    const uint32_t s = sh_s;
    const int slot = (int) (s & 3u);

    using h2 = _Float16 __attribute__((ext_vector_type(2)));
    auto pk2 = [](float a, float d) -> uint32_t {
        return __builtin_bit_cast(
            uint32_t, h2{static_cast<_Float16>(fminf(fmaxf(a, -65504.f), 65504.f)),
                         static_cast<_Float16>(fminf(fmaxf(d, -65504.f), 65504.f))});
    };

    float* __restrict__ pdst32 = peer_slots.slots[slot];
    uint16_t* __restrict__ pdst16 = reinterpret_cast<uint16_t*>(pdst32);
    for (int r = 0; r < rows; ++r) {
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int si = 0; si < k; ++si) {
            bool mine = false;
            float w = 0.f;
            if (cache_routing) {
                mine = sh_mine[r][si] != 0u;
                w = sh_rw[r][si];
            } else {
                const int32_t eid = ids[r * k + si];
                const float ws = rw[r * k + si];
                mine = tp2_expert_mine(eid, ws, rank, owner_mask);
                if (mine) w = ws;
            }
            if (mine) {
                const float* ex = ex_rows + ((size_t) r * k + si) * kWidth + c0;
                const float4 x = ALIGNED ? *reinterpret_cast<const float4*>(ex)
                                         : make_float4(ex[0], ex[1], ex[2], ex[3]);
                a.x = fmaf(w, x.x, a.x);
                a.y = fmaf(w, x.y, a.y);
                a.z = fmaf(w, x.z, a.z);
                a.w = fmaf(w, x.w, a.w);
            }
        }
        if constexpr (USE_FP16) {
            const uint2 ph = make_uint2(pk2(a.x, a.y), pk2(a.z, a.w));
            sh_v.loc16[r][tid].h = ph;
            reinterpret_cast<uint2*>(pdst16)[(size_t) r * 576 + lane_b] = ph;
        } else {
            sh_v.v[r][tid] = a;
            reinterpret_cast<float4*>(pdst32)[(size_t) r * 576 + lane_b] = a;
        }
    }

#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
    tp2_lds_barrier();
    if (tid == 0) {
        sys_wb_fence(sys_wb);
        if (!skip_ack) {
            if constexpr (USE_FP16) {
                const uint32_t ack = __hip_atomic_load(
                    reinterpret_cast<const uint32_t*>(pdst16 + (size_t) (rows - 1) * kWidth + (b + 1) * 1152 - 2),
                    __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                asm volatile("" : : "r"(ack) : "memory");
            } else {
                const uint32_t ack = __hip_atomic_load(
                    reinterpret_cast<const uint32_t*>(pdst32 + (size_t) (rows - 1) * kWidth + (b + 1) * 1152 - 1),
                    __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                asm volatile("" : : "r"(ack) : "memory");
            }
        }
        __hip_atomic_store(peer_flag_base + b * 16, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }

    // Overlap local HBM loads (taps, ring halo, resid[0]) with PCIe P2P RTT before spinning.
    float4 tp[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const float* tu = taps + (c0 + u) * kConv;
        tp[u] = ALIGNED ? *reinterpret_cast<const float4*>(tu) : make_float4(tu[0], tu[1], tu[2], tu[3]);
    }
    const int p0 = pos[0];
    float4 h_ring[3];
#pragma unroll
    for (int d = 1; d <= 3; ++d) {
        const int p = p0 - d;
        if (p < 0) {
            h_ring[d - 1] = make_float4(0.f, 0.f, 0.f, 0.f);
        } else {
            const float* rp = ring + (size_t) (p % kConvRing) * kWidth + c0;
            h_ring[d - 1] = ALIGNED ? *reinterpret_cast<const float4*>(rp)
                                    : make_float4(rp[0], rp[1], rp[2], rp[3]);
        }
    }
    const float4 resid0 = ALIGNED ? *reinterpret_cast<const float4*>(resid + c0)
                                  : make_float4(resid[c0], resid[c0 + 1], resid[c0 + 2], resid[c0 + 3]);

    if (tid == 0) {
        while (__hip_atomic_load(my_flag_base + b * 16, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < s) {
            tp2_spin_backoff();
        }
    }
    __syncthreads();

    if constexpr (USE_FP16) {
        const uint16_t* __restrict__ msrc16 = reinterpret_cast<const uint16_t*>(my_slots.slots[slot]);
        for (int r = 0; r < rows; ++r) {
            const uint2 lloc = sh_v.loc16[r][tid].h;
            const uint2 pm = reinterpret_cast<const uint2*>(msrc16)[(size_t) r * 576 + lane_b];
            const h2 lx0 = __builtin_bit_cast(h2, lloc.x), lx1 = __builtin_bit_cast(h2, lloc.y);
            const h2 px0 = __builtin_bit_cast(h2, pm.x), px1 = __builtin_bit_cast(h2, pm.y);
            sh_v.v[r][tid] = make_float4(static_cast<float>(lx0[0]) + static_cast<float>(px0[0]),
                                         static_cast<float>(lx0[1]) + static_cast<float>(px0[1]),
                                         static_cast<float>(lx1[0]) + static_cast<float>(px1[0]),
                                         static_cast<float>(lx1[1]) + static_cast<float>(px1[1]));
        }
    } else {
        const float* __restrict__ msrc32 = my_slots.slots[slot];
        for (int r = 0; r < rows; ++r) {
            const float4 l = sh_v.v[r][tid];
            const float4 p = reinterpret_cast<const float4*>(msrc32)[(size_t) r * 576 + lane_b];
            sh_v.v[r][tid] = make_float4(l.x + p.x, l.y + p.y, l.z + p.z, l.w + p.w);
        }
    }

    const float inv_norm = rsqrtf((float) kConv + 1.f);
    for (int r = 0; r < rows; ++r) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int j = 0; j < kConv; ++j) {
            const float4 x = (r - j >= 0) ? sh_v.v[r - j][tid] : h_ring[j - r - 1];
            auto tj = [&](int u) -> float {
                return (j == 0) ? tp[u].w : (j == 1) ? tp[u].z : (j == 2) ? tp[u].y : tp[u].x;
            };
            acc.x = fmaf(tj(0), x.x, acc.x);
            acc.y = fmaf(tj(1), x.y, acc.y);
            acc.z = fmaf(tj(2), x.z, acc.z);
            acc.w = fmaf(tj(3), x.w, acc.w);
        }
        const size_t i = (size_t) r * kWidth + c0;
        const float4 rv = (r == 0) ? resid0
                                   : (ALIGNED ? *reinterpret_cast<const float4*>(resid + i)
                                              : make_float4(resid[i], resid[i + 1], resid[i + 2], resid[i + 3]));
        const float4 cur = sh_v.v[r][tid];
        const float4 y = make_float4(__fmul_rn(acc.x + cur.x, inv_norm) + rv.x,
                                     __fmul_rn(acc.y + cur.y, inv_norm) + rv.y,
                                     __fmul_rn(acc.z + cur.z, inv_norm) + rv.z,
                                     __fmul_rn(acc.w + cur.w, inv_norm) + rv.w);
        if constexpr (ALIGNED) {
            *reinterpret_cast<float4*>(out + i) = y;
            if (tap) *reinterpret_cast<float4*>(tap + i) = y;
        } else {
            out[i + 0] = y.x; out[i + 1] = y.y; out[i + 2] = y.z; out[i + 3] = y.w;
            if (tap) {
                tap[i + 0] = y.x; tap[i + 1] = y.y; tap[i + 2] = y.z; tap[i + 3] = y.w;
            }
        }
    }
    for (int r = 0; r < rows; ++r) {
        float* rp = ring + (size_t) ((p0 + r) % kConvRing) * kWidth + c0;
        const float4 cur = sh_v.v[r][tid];
        if constexpr (ALIGNED) {
            *reinterpret_cast<float4*>(rp) = cur;
        } else {
            rp[0] = cur.x; rp[1] = cur.y; rp[2] = cur.z; rp[3] = cur.w;
        }
    }
}

// Multi-block 1-ack EP2 MoE combine + P2P AllReduce + 4-tap post-conv + resid + ring write for T = 2..8.
// Grid = (rows, 1, 1), Block = (768, 1, 1) (kPer = 3 channels/thread, 100% bitwise deterministic).
// Block r sums row r's owned experts in parallel across `rows` CUs, pushes coalesced FP16/FP32 to both
// `peer_slots[slot]` and `loc_slots[slot]`, drains with 1 single __threadfence_system() + 1 single non-posted
// PCIe ack + 1 single peer_flag_base[0] release on the last arriving block, then stages min(r+1, 4) rows via
// coalesced uint4/float4 into LDS for exact 4-tap post-conv + residual add + ring write.
struct BatchRingDescHip {
    float* ring[kDecodeRows] = {};
    uint32_t row_in_slot[kDecodeRows] = {};
};

template <bool USE_FP16, bool BATCH_RING = false>
__global__ __launch_bounds__(glue_common::kThreads)
void tp2_allreduce_moe_postconv_mrow_kernel(const float* __restrict__ ex_rows,
                                            const float* __restrict__ rw,
                                            const int32_t* __restrict__ ids,
                                            int rows,
                                            int k,
                                            int rank,
                                            P2pSlots peer_slots,
                                            P2pSlots my_slots,
                                            P2pSlots loc_slots,
                                            uint32_t* __restrict__ seq_d,
                                            uint32_t* __restrict__ done_d,
                                            uint32_t* __restrict__ peer_flag_base,
                                            uint32_t* __restrict__ my_flag_base,
                                            const int32_t* __restrict__ pos,
                                            const float* __restrict__ taps,
                                            float* __restrict__ ring,
                                            const float* __restrict__ resid,
                                            float* __restrict__ out,
                                            float* __restrict__ tap,
                                            const uint32_t* __restrict__ owner_mask,
                                            bool skip_ack,
                                            bool sys_wb,
                                            BatchRingDescHip br = {}) {
    using namespace glue_common;
    static_assert(kWidth == 576 * 4 && kWidth == 288 * 8, "expected kWidth == 2304");
    struct F32Only { float f32[kWidth]; };
    struct F16Only { uint16_t f16[kConv][kWidth]; };
    using P2pBufT = typename std::conditional<USE_FP16, F16Only, F32Only>::type;

    __shared__ uint32_t sh_s;
    __shared__ int sh_n_mine;
    __shared__ int sh_mine_slot[16];
    __shared__ float sh_mine_w[16];
    __shared__ __align__(16) P2pBufT sh_p2p;

    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        sh_s = __hip_atomic_load(seq_d, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (k <= 16) {
            int nm = 0;
            for (int si = 0; si < k; ++si) {
                const int32_t eid = ids[r * k + si];
                const float ws = rw[r * k + si];
                if (tp2_expert_mine(eid, ws, rank, owner_mask)) {
                    sh_mine_slot[nm] = si;
                    sh_mine_w[nm] = ws;
                    ++nm;
                }
            }
            sh_n_mine = nm;
        }
    }
    tp2_lds_barrier();

    const uint32_t s = sh_s;
    const int slot = (int) (s & 3u);

    using h2 = _Float16 __attribute__((ext_vector_type(2)));
    auto pk2 = [](float x, float y) -> uint32_t {
        return __builtin_bit_cast(
            uint32_t, h2{static_cast<_Float16>(fminf(fmaxf(x, -65504.f), 65504.f)),
                         static_cast<_Float16>(fminf(fmaxf(y, -65504.f), 65504.f))});
    };

    const bool ex_aligned = (((uintptr_t) ex_rows & 15u) == 0u);
    if (tid < 576) {
        float4 a4 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (k <= 16) {
            const int nm = sh_n_mine;
            for (int m = 0; m < nm; ++m) {
                const int si = sh_mine_slot[m];
                const float w = sh_mine_w[m];
                const float* __restrict__ ex = ex_rows + ((size_t) r * k + si) * kWidth + tid * 4;
                const float4 x = ex_aligned ? *reinterpret_cast<const float4*>(ex)
                                            : make_float4(ex[0], ex[1], ex[2], ex[3]);
                a4.x = fmaf(w, x.x, a4.x);
                a4.y = fmaf(w, x.y, a4.y);
                a4.z = fmaf(w, x.z, a4.z);
                a4.w = fmaf(w, x.w, a4.w);
            }
        } else {
            for (int si = 0; si < k; ++si) {
                const int32_t eid = ids[r * k + si];
                const float w = rw[r * k + si];
                if (tp2_expert_mine(eid, w, rank, owner_mask)) {
                    const float* __restrict__ ex = ex_rows + ((size_t) r * k + si) * kWidth + tid * 4;
                    const float4 x = ex_aligned ? *reinterpret_cast<const float4*>(ex)
                                                : make_float4(ex[0], ex[1], ex[2], ex[3]);
                    a4.x = fmaf(w, x.x, a4.x);
                    a4.y = fmaf(w, x.y, a4.y);
                    a4.z = fmaf(w, x.z, a4.z);
                    a4.w = fmaf(w, x.w, a4.w);
                }
            }
        }
        if constexpr (USE_FP16) {
            const uint2 p2 = make_uint2(pk2(a4.x, a4.y), pk2(a4.z, a4.w));
            reinterpret_cast<uint2*>(sh_p2p.f16[0])[tid] = p2;
            const uint32_t qx = shfl_xor_full(p2.x, 1);
            const uint32_t qy = shfl_xor_full(p2.y, 1);
            if ((tid & 1) == 0) {
                const uint4 p4 = make_uint4(p2.x, p2.y, qx, qy);
                uint16_t* __restrict__ pdst16 =
                    reinterpret_cast<uint16_t*>(peer_slots.slots[slot]) + (size_t) r * kWidth;
                reinterpret_cast<uint4*>(pdst16)[tid >> 1] = p4;
                if (r + 1 < rows) {
                    uint16_t* __restrict__ ldst16 =
                        reinterpret_cast<uint16_t*>(loc_slots.slots[slot]) + (size_t) r * kWidth;
                    reinterpret_cast<uint4*>(ldst16)[tid >> 1] = p4;
                }
            }
        } else {
            reinterpret_cast<float4*>(sh_p2p.f32)[tid] = a4;
            float* __restrict__ pdst32 = peer_slots.slots[slot] + (size_t) r * kWidth;
            reinterpret_cast<float4*>(pdst32)[tid] = a4;
            if (r + 1 < rows) {
                float* __restrict__ ldst32 = loc_slots.slots[slot] + (size_t) r * kWidth;
                reinterpret_cast<float4*>(ldst32)[tid] = a4;
            }
        }
    }
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
    __threadfence();
#endif
    tp2_lds_barrier();
    if (tid == 0) {
        const uint32_t done = __hip_atomic_fetch_add(done_d, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (done == (uint32_t) (rows - 1)) {
            __hip_atomic_store(done_d, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(seq_d, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            sys_wb_fence(sys_wb);
            if (!skip_ack) {
                if constexpr (USE_FP16) {
                    const uint16_t* __restrict__ pdst16_last =
                        reinterpret_cast<const uint16_t*>(peer_slots.slots[slot]) + (size_t) (rows - 1) * kWidth;
                    const uint32_t ack = __hip_atomic_load(
                        reinterpret_cast<const uint32_t*>(pdst16_last + kWidth - 2),
                        __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                    asm volatile("" : : "r"(ack) : "memory");
                } else {
                    const float* __restrict__ pdst_last = peer_slots.slots[slot] + (size_t) (rows - 1) * kWidth;
                    const uint32_t ack = __hip_atomic_load(
                        reinterpret_cast<const uint32_t*>(pdst_last + kWidth - 1),
                        __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                    asm volatile("" : : "r"(ack) : "memory");
                }
            }
            __hip_atomic_store(peer_flag_base, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }

    // Overlap local HBM preloads (taps, ring halo, resid[r]) with PCIe RTT before waiting.
    float tp[kPer][kConv];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const float4 t4 = *reinterpret_cast<const float4*>(taps + (size_t) (tid + j * kThreads) * kConv);
        tp[j][0] = t4.w;
        tp[j][1] = t4.z;
        tp[j][2] = t4.y;
        tp[j][3] = t4.x;
    }
    const int pr = pos[r];
    const int r_loc = BATCH_RING ? (int) br.row_in_slot[r] : r;
    float* const ring_r = BATCH_RING ? br.ring[r] : ring;
    float xin[kPer][kConv];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        if constexpr (USE_FP16) {
            xin[j][0] = static_cast<float>(__builtin_bit_cast(_Float16, sh_p2p.f16[0][tid + j * kThreads]));
        } else {
            xin[j][0] = sh_p2p.f32[tid + j * kThreads];
        }
    }
#pragma unroll
    for (int k = 1; k < kConv; ++k) {
        if (r_loc - k < 0) {
            const int pk = pr - k;
            if (pk >= 0) {
                const float* __restrict__ rp = ring_r + (size_t) (pk % kConvRing) * kWidth;
#pragma unroll
                for (int j = 0; j < kPer; ++j) xin[j][k] = rp[tid + j * kThreads];
            } else {
#pragma unroll
                for (int j = 0; j < kPer; ++j) xin[j][k] = 0.f;
            }
        } else {
#pragma unroll
            for (int j = 0; j < kPer; ++j) xin[j][k] = 0.f;
        }
    }
    float rv[kPer];
    {
        const float* __restrict__ rrow = resid + (size_t) r * kWidth;
#pragma unroll
        for (int j = 0; j < kPer; ++j) rv[j] = rrow[tid + j * kThreads];
    }

    if (tid == 0) {
        while (__hip_atomic_load(seq_d, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < s) {
            tp2_spin_backoff();
        }
        while (__hip_atomic_load(my_flag_base, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < s) {
            tp2_spin_backoff();
        }
    }
    __syncthreads();

    const int n_tap = (r_loc < kConv) ? (r_loc + 1) : kConv;
    const int r_base = r - n_tap + 1;
    if constexpr (USE_FP16) {
        const uint16_t* __restrict__ msrc16 = reinterpret_cast<const uint16_t*>(my_slots.slots[slot]);
        const int total_u4 = n_tap * 288;
        const uint4* __restrict__ src_u4 = reinterpret_cast<const uint4*>(msrc16 + (size_t) r_base * kWidth);
        uint4* __restrict__ dst_u4 = reinterpret_cast<uint4*>(sh_p2p.f16[0]);
        uint4 p0{}, p1{};
        if (tid < total_u4) p0 = src_u4[tid];
        if (tid + kThreads < total_u4) p1 = src_u4[tid + kThreads];
        if (tid < total_u4) dst_u4[tid] = p0;
        if (tid + kThreads < total_u4) dst_u4[tid + kThreads] = p1;
        tp2_lds_barrier();
#pragma unroll
        for (int k = 0; k < kConv; ++k) {
            if (k < n_tap) {
                const uint16_t* prow = sh_p2p.f16[n_tap - 1 - k];
#pragma unroll
                for (int j = 0; j < kPer; ++j) {
                    xin[j][k] += static_cast<float>(__builtin_bit_cast(_Float16, prow[tid + j * kThreads]));
                }
            }
        }
        if (n_tap > 1) {
            tp2_lds_barrier();
            const uint16_t* __restrict__ lsrc16 = reinterpret_cast<const uint16_t*>(loc_slots.slots[slot]);
            const int loc_u4 = (n_tap - 1) * 288;
            const uint4* __restrict__ l_u4 = reinterpret_cast<const uint4*>(lsrc16 + (size_t) r_base * kWidth);
            uint4 l0{}, l1{};
            if (tid < loc_u4) l0 = l_u4[tid];
            if (tid + kThreads < loc_u4) l1 = l_u4[tid + kThreads];
            if (tid < loc_u4) dst_u4[tid] = l0;
            if (tid + kThreads < loc_u4) dst_u4[tid + kThreads] = l1;
            tp2_lds_barrier();
#pragma unroll
            for (int k = 1; k < kConv; ++k) {
                if (k < n_tap) {
                    const uint16_t* lrow = sh_p2p.f16[n_tap - 1 - k];
#pragma unroll
                    for (int j = 0; j < kPer; ++j) {
                        xin[j][k] += static_cast<float>(__builtin_bit_cast(_Float16, lrow[tid + j * kThreads]));
                    }
                }
            }
        }
    } else {
        const float* __restrict__ msrc32 = my_slots.slots[slot];
        const float* __restrict__ lsrc32 = loc_slots.slots[slot];
#pragma unroll
        for (int k = 0; k < kConv; ++k) {
            if (k < n_tap) {
                const float* prow = msrc32 + (size_t) (r - k) * kWidth;
                if (tid < 576) {
                    reinterpret_cast<float4*>(sh_p2p.f32)[tid] = reinterpret_cast<const float4*>(prow)[tid];
                }
                tp2_lds_barrier();
#pragma unroll
                for (int j = 0; j < kPer; ++j) xin[j][k] += sh_p2p.f32[tid + j * kThreads];
                if (k >= 1) {
                    tp2_lds_barrier();
                    const float* lrow = lsrc32 + (size_t) (r - k) * kWidth;
                    if (tid < 576) {
                        reinterpret_cast<float4*>(sh_p2p.f32)[tid] = reinterpret_cast<const float4*>(lrow)[tid];
                    }
                    tp2_lds_barrier();
#pragma unroll
                    for (int j = 0; j < kPer; ++j) xin[j][k] += sh_p2p.f32[tid + j * kThreads];
                }
                if (k + 1 < n_tap) tp2_lds_barrier();
            }
        }
    }

    const float inv_norm = rsqrtf((float) kConv + 1.f);
    const int ring_slot = pr % kConvRing;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int c = tid + j * kThreads;
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < kConv; ++k) acc = fmaf(tp[j][k], xin[j][k], acc);
        const size_t i = (size_t) r * kWidth + c;
        const float y = __fmul_rn(acc + xin[j][0], inv_norm) + rv[j];
        out[i] = y;
        if (tap) tap[i] = y;
        ring_r[(size_t) ring_slot * kWidth + c] = xin[j][0];
    }
}

__device__ __forceinline__ void tp2_mix_rows_lds(const float (&v)[kMaxMix][glue_common::kPer], int n,
                                                 const float (&qv)[glue_common::kPer],
                                                 float (&mixed)[glue_common::kPer], float* red);
__device__ __forceinline__ void tp2_norm_q8_lds(const float (&x)[glue_common::kPer],
                                                const float (&w)[glue_common::kPer], float eps, void* q8,
                                                float* f32, int r, float* red);

// Fused EP2 MoE combine + multi-block 1-ack P2P AllReduce + 4-tap post-conv + resid + ring + tap + next-visit mix_norm.
// Grid = (rows, 1, 1), Block = (768, 1, 1) (kPer = 3, rows = 1..kDecodeRows, n_out = 1..3).
// Keeps `sh_red` (1200 B) separate from `sh_work` so total LDS stays <= 19.3 KiB (3 CTAs/CU) with zero alias barriers.
template <bool USE_FP16, bool SINGLE_ROW, int NOUT>
__global__ __launch_bounds__(glue_common::kThreads)
void tp2_allreduce_moe_postconv_mix_norm_kernel(const float* __restrict__ ex_rows,
                                                const float* __restrict__ rw,
                                                const int32_t* __restrict__ ids,
                                                int rows,
                                                int k,
                                                int rank,
                                                P2pSlots peer_slots,
                                                P2pSlots my_slots,
                                                P2pSlots loc_slots,
                                                uint32_t* __restrict__ seq_d,
                                                uint32_t* __restrict__ done_d,
                                                uint32_t* __restrict__ peer_flag_base,
                                                uint32_t* __restrict__ my_flag_base,
                                                const int32_t* __restrict__ pos,
                                                const float* __restrict__ taps,
                                                float* __restrict__ ring,
                                                const float* __restrict__ resid,
                                                float* __restrict__ out,
                                                float* __restrict__ tap,
                                                MixNorm mn,
                                                const uint32_t* __restrict__ owner_mask,
                                                bool skip_ack,
                                                bool sys_wb) {
    using namespace glue_common;
    static_assert(kWidth == 576 * 4 && kWidth == 288 * 8, "expected kWidth == 2304");
    static_assert(!SINGLE_ROW || !USE_FP16, "SINGLE_ROW uses FP32 lossless P2P push");
    struct F32Work { float f32[kWidth]; };
    struct F16Work { uint16_t f16[kConv][kWidth]; };
    using WorkBufT = typename std::conditional<USE_FP16, F16Work, F32Work>::type;
    static_assert(sizeof(WorkBufT) <= 18432, "P2P LDS staging must stay <= 18 KiB");

    __shared__ uint32_t sh_s;
    __shared__ int sh_n_mine;
    __shared__ int sh_mine_slot[16];
    __shared__ float sh_mine_w[16];
    __shared__ __align__(16) WorkBufT sh_work;
    __shared__ __align__(16) float sh_red[kMaxMix * 2 * (kWarpsB + 1)];

    const int r = SINGLE_ROW ? 0 : (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        sh_s = __hip_atomic_load(seq_d, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (k <= 16) {
            int nm = 0;
            for (int si = 0; si < k; ++si) {
                const int32_t eid = ids[r * k + si];
                const float ws = rw[r * k + si];
                if (tp2_expert_mine(eid, ws, rank, owner_mask)) {
                    sh_mine_slot[nm] = si;
                    sh_mine_w[nm] = ws;
                    ++nm;
                }
            }
            sh_n_mine = nm;
        }
    }
    tp2_lds_barrier();

    const uint32_t s = sh_s;
    const int slot = (int) (s & 3u);

    using h2 = _Float16 __attribute__((ext_vector_type(2)));
    auto pk2 = [](float x, float y) -> uint32_t {
        return __builtin_bit_cast(
            uint32_t, h2{static_cast<_Float16>(fminf(fmaxf(x, -65504.f), 65504.f)),
                         static_cast<_Float16>(fminf(fmaxf(y, -65504.f), 65504.f))});
    };

    const bool ex_aligned = (((uintptr_t) ex_rows & 15u) == 0u);
    if (tid < 576) {
        float4 a4 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (k <= 16) {
            const int nm = sh_n_mine;
            for (int m = 0; m < nm; ++m) {
                const int si = sh_mine_slot[m];
                const float w = sh_mine_w[m];
                const float* __restrict__ ex = ex_rows + ((size_t) r * k + si) * kWidth + tid * 4;
                const float4 x = ex_aligned ? *reinterpret_cast<const float4*>(ex)
                                            : make_float4(ex[0], ex[1], ex[2], ex[3]);
                a4.x = fmaf(w, x.x, a4.x);
                a4.y = fmaf(w, x.y, a4.y);
                a4.z = fmaf(w, x.z, a4.z);
                a4.w = fmaf(w, x.w, a4.w);
            }
        } else {
            for (int si = 0; si < k; ++si) {
                const int32_t eid = ids[r * k + si];
                const float w = rw[r * k + si];
                if (tp2_expert_mine(eid, w, rank, owner_mask)) {
                    const float* __restrict__ ex = ex_rows + ((size_t) r * k + si) * kWidth + tid * 4;
                    const float4 x = ex_aligned ? *reinterpret_cast<const float4*>(ex)
                                                : make_float4(ex[0], ex[1], ex[2], ex[3]);
                    a4.x = fmaf(w, x.x, a4.x);
                    a4.y = fmaf(w, x.y, a4.y);
                    a4.z = fmaf(w, x.z, a4.z);
                    a4.w = fmaf(w, x.w, a4.w);
                }
            }
        }
        if constexpr (USE_FP16) {
            const uint2 p2 = make_uint2(pk2(a4.x, a4.y), pk2(a4.z, a4.w));
            reinterpret_cast<uint2*>(sh_work.f16[0])[tid] = p2;
            const uint32_t qx = shfl_xor_full(p2.x, 1);
            const uint32_t qy = shfl_xor_full(p2.y, 1);
            if ((tid & 1) == 0) {
                const uint4 p4 = make_uint4(p2.x, p2.y, qx, qy);
                uint16_t* __restrict__ pdst16 =
                    reinterpret_cast<uint16_t*>(peer_slots.slots[slot]) + (size_t) r * kWidth;
                reinterpret_cast<uint4*>(pdst16)[tid >> 1] = p4;
                if constexpr (!SINGLE_ROW) {
                    if (r + 1 < rows) {
                        uint16_t* __restrict__ ldst16 =
                            reinterpret_cast<uint16_t*>(loc_slots.slots[slot]) + (size_t) r * kWidth;
                        reinterpret_cast<uint4*>(ldst16)[tid >> 1] = p4;
                    }
                }
            }
        } else {
            reinterpret_cast<float4*>(sh_work.f32)[tid] = a4;
            float* __restrict__ pdst32 = peer_slots.slots[slot] + (size_t) r * kWidth;
            reinterpret_cast<float4*>(pdst32)[tid] = a4;
            if constexpr (!SINGLE_ROW) {
                if (r + 1 < rows) {
                    float* __restrict__ ldst32 = loc_slots.slots[slot] + (size_t) r * kWidth;
                    reinterpret_cast<float4*>(ldst32)[tid] = a4;
                }
            }
        }
    }
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
    __threadfence();
#endif
    tp2_lds_barrier();
    if (tid == 0) {
        if constexpr (SINGLE_ROW) {
            __hip_atomic_store(seq_d, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            sys_wb_fence(sys_wb);
            if (!skip_ack) {
                const float* __restrict__ pdst_last = peer_slots.slots[slot];
                const uint32_t ack = __hip_atomic_load(
                    reinterpret_cast<const uint32_t*>(pdst_last + kWidth - 1),
                    __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                asm volatile("" : : "r"(ack) : "memory");
            }
            __hip_atomic_store(peer_flag_base, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        } else {
            const uint32_t done = __hip_atomic_fetch_add(done_d, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (done == (uint32_t) (rows - 1)) {
                __hip_atomic_store(done_d, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(seq_d, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                sys_wb_fence(sys_wb);
                if (!skip_ack) {
                    if constexpr (USE_FP16) {
                        const uint16_t* __restrict__ pdst16_last =
                            reinterpret_cast<const uint16_t*>(peer_slots.slots[slot]) + (size_t) (rows - 1) * kWidth;
                        const uint32_t ack = __hip_atomic_load(
                            reinterpret_cast<const uint32_t*>(pdst16_last + kWidth - 2),
                            __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                        asm volatile("" : : "r"(ack) : "memory");
                    } else {
                        const float* __restrict__ pdst_last = peer_slots.slots[slot] + (size_t) (rows - 1) * kWidth;
                        const uint32_t ack = __hip_atomic_load(
                            reinterpret_cast<const uint32_t*>(pdst_last + kWidth - 1),
                            __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                        asm volatile("" : : "r"(ack) : "memory");
                    }
                }
                __hip_atomic_store(peer_flag_base, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    }

    // Overlap local HBM preloads (taps, ring halo, resid[r], mn.st, mn.queries[0]) with PCIe RTT spin-wait.
    float tp[kPer][kConv];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const float4 t4 = *reinterpret_cast<const float4*>(taps + (size_t) (tid + j * kThreads) * kConv);
        tp[j][0] = t4.w;
        tp[j][1] = t4.z;
        tp[j][2] = t4.y;
        tp[j][3] = t4.x;
    }
    const int pr = pos[r];
    float xin[kPer][kConv];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        if constexpr (USE_FP16) {
            xin[j][0] = static_cast<float>(__builtin_bit_cast(_Float16, sh_work.f16[0][tid + j * kThreads]));
        } else {
            xin[j][0] = sh_work.f32[tid + j * kThreads];
        }
    }
#pragma unroll
    for (int k_i = 1; k_i < kConv; ++k_i) {
        if (r - k_i < 0) {
            const int pk = pr - k_i;
            if (pk >= 0) {
                const float* __restrict__ rp = ring + (size_t) (pk % kConvRing) * kWidth;
#pragma unroll
                for (int j = 0; j < kPer; ++j) xin[j][k_i] = rp[tid + j * kThreads];
            } else {
#pragma unroll
                for (int j = 0; j < kPer; ++j) xin[j][k_i] = 0.f;
            }
        } else {
#pragma unroll
            for (int j = 0; j < kPer; ++j) xin[j][k_i] = 0.f;
        }
    }
    float rv[kPer];
    {
        const float* __restrict__ rrow = resid + (size_t) r * kWidth;
#pragma unroll
        for (int j = 0; j < kPer; ++j) rv[j] = rrow[tid + j * kThreads];
    }

    const int n = mn.st.n;
    float v[kMaxMix][kPer];
#pragma unroll
    for (int i = 0; i < kMaxMix; ++i) {
        if (i >= n) break;
        const float* const sp = mn.st.s[i];
        if (sp == out || (tap && sp == tap)) continue;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            v[i][j] = sp[(size_t) r * kWidth + tid + j * kThreads];
        }
    }
    float qv0[kPer];
    if (mn.queries) {
        load_row(mn.queries, qv0);
    }

    const int n_tap = SINGLE_ROW ? 1 : ((r < kConv) ? (r + 1) : kConv);
    const int r_base = SINGLE_ROW ? 0 : (r - n_tap + 1);

    // Split local seq_d wait from remote my_flag_base wait: stage loc_slots (n_tap - 1 rows) into sh_work
    // BEFORE spinning on my_flag_base so local LDS staging overlaps with the PCIe RTT!
    if constexpr (!SINGLE_ROW) {
        if (n_tap > 1) {
            if (tid == 0) {
                while (__hip_atomic_load(seq_d, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < s) {
                    tp2_spin_backoff();
                }
            }
            __syncthreads();

            if constexpr (USE_FP16) {
                const uint16_t* __restrict__ lsrc16 = reinterpret_cast<const uint16_t*>(loc_slots.slots[slot]);
                const int loc_u4 = (n_tap - 1) * 288;
                const uint4* __restrict__ l_u4 = reinterpret_cast<const uint4*>(lsrc16 + (size_t) r_base * kWidth);
                uint4* __restrict__ dst_u4 = reinterpret_cast<uint4*>(sh_work.f16[0]);
                uint4 l0{}, l1{};
                if (tid < loc_u4) l0 = l_u4[tid];
                if (tid + kThreads < loc_u4) l1 = l_u4[tid + kThreads];
                if (tid < loc_u4) dst_u4[tid] = l0;
                if (tid + kThreads < loc_u4) dst_u4[tid + kThreads] = l1;
                tp2_lds_barrier();
#pragma unroll
                for (int k_i = 1; k_i < kConv; ++k_i) {
                    if (k_i < n_tap) {
                        const uint16_t* lrow = sh_work.f16[n_tap - 1 - k_i];
#pragma unroll
                        for (int j = 0; j < kPer; ++j) {
                            xin[j][k_i] += static_cast<float>(__builtin_bit_cast(_Float16, lrow[tid + j * kThreads]));
                        }
                    }
                }
            } else {
                const float* __restrict__ lsrc32 = loc_slots.slots[slot];
#pragma unroll
                for (int k_i = 1; k_i < kConv; ++k_i) {
                    if (k_i < n_tap) {
                        const float* lrow = lsrc32 + (size_t) (r - k_i) * kWidth;
                        if (tid < 576) {
                            reinterpret_cast<float4*>(sh_work.f32)[tid] = reinterpret_cast<const float4*>(lrow)[tid];
                        }
                        tp2_lds_barrier();
#pragma unroll
                        for (int j = 0; j < kPer; ++j) xin[j][k_i] += sh_work.f32[tid + j * kThreads];
                        if (k_i + 1 < n_tap) tp2_lds_barrier();
                    }
                }
            }
        }
    }

    if (tid == 0) {
        while (__hip_atomic_load(my_flag_base, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < s) {
            tp2_spin_backoff();
        }
    }
    __syncthreads();

    if constexpr (USE_FP16) {
        const uint16_t* __restrict__ msrc16 = reinterpret_cast<const uint16_t*>(my_slots.slots[slot]);
        const int total_u4 = n_tap * 288;
        const uint4* __restrict__ src_u4 = reinterpret_cast<const uint4*>(msrc16 + (size_t) r_base * kWidth);
        uint4* __restrict__ dst_u4 = reinterpret_cast<uint4*>(sh_work.f16[0]);
        uint4 p0{}, p1{};
        if (tid < total_u4) p0 = src_u4[tid];
        if (tid + kThreads < total_u4) p1 = src_u4[tid + kThreads];
        if (tid < total_u4) dst_u4[tid] = p0;
        if (tid + kThreads < total_u4) dst_u4[tid + kThreads] = p1;
        tp2_lds_barrier();
#pragma unroll
        for (int k_i = 0; k_i < kConv; ++k_i) {
            if (k_i < n_tap) {
                const uint16_t* prow = sh_work.f16[n_tap - 1 - k_i];
#pragma unroll
                for (int j = 0; j < kPer; ++j) {
                    xin[j][k_i] += static_cast<float>(__builtin_bit_cast(_Float16, prow[tid + j * kThreads]));
                }
            }
        }
    } else {
        const float* __restrict__ msrc32 = my_slots.slots[slot];
        if constexpr (SINGLE_ROW) {
            if (tid < 576) {
                reinterpret_cast<float4*>(sh_work.f32)[tid] = reinterpret_cast<const float4*>(msrc32)[tid];
            }
            tp2_lds_barrier();
#pragma unroll
            for (int j = 0; j < kPer; ++j) xin[j][0] += sh_work.f32[tid + j * kThreads];
        } else {
#pragma unroll
            for (int k_i = 0; k_i < kConv; ++k_i) {
                if (k_i < n_tap) {
                    const float* prow = msrc32 + (size_t) (r - k_i) * kWidth;
                    if (tid < 576) {
                        reinterpret_cast<float4*>(sh_work.f32)[tid] = reinterpret_cast<const float4*>(prow)[tid];
                    }
                    tp2_lds_barrier();
#pragma unroll
                    for (int j = 0; j < kPer; ++j) xin[j][k_i] += sh_work.f32[tid + j * kThreads];
                    if (k_i + 1 < n_tap) tp2_lds_barrier();
                }
            }
        }
    }

    const float inv_norm = rsqrtf((float) kConv + 1.f);
    const int ring_slot = pr % kConvRing;
    float y[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int c = tid + j * kThreads;
        float acc = 0.f;
#pragma unroll
        for (int k_i = 0; k_i < kConv; ++k_i) acc = fmaf(tp[j][k_i], xin[j][k_i], acc);
        const size_t i = (size_t) r * kWidth + c;
        y[j] = __fmul_rn(acc + xin[j][0], inv_norm) + rv[j];
        out[i] = y[j];
        if (tap) tap[i] = y[j];
        ring[(size_t) ring_slot * kWidth + c] = xin[j][0];
    }

#pragma unroll
    for (int i = 0; i < kMaxMix; ++i) {
        if (i >= n) break;
        const float* const sp = mn.st.s[i];
        if (sp == out || (tap && sp == tap)) {
#pragma unroll
            for (int j = 0; j < kPer; ++j) v[i][j] = y[j];
        }
    }

#pragma unroll
    for (int q = 0; q < NOUT; ++q) {
        float mixed[kPer];
        if (mn.queries == nullptr) {
#pragma unroll
            for (int i = 0; i < kMaxMix; ++i)
                if (i == n - 1)
#pragma unroll
                    for (int j = 0; j < kPer; ++j) mixed[j] = v[i][j];
        } else {
            float qv_q[kPer];
            if (q == 0) {
#pragma unroll
                for (int j = 0; j < kPer; ++j) qv_q[j] = qv0[j];
            } else {
                load_row(mn.queries + (size_t) q * kWidth, qv_q);
            }
            tp2_mix_rows_lds(v, n, qv_q, mixed, sh_red);
        }
        if (mn.mix_out) {
#pragma unroll
            for (int j = 0; j < kPer; ++j) {
                mn.mix_out[(size_t) q * mn.out_stride + (size_t) r * kWidth + tid + j * kThreads] = mixed[j];
            }
        } else {
            float nw_q[kPer];
            load_row(mn.norm[q], nw_q);
            float* const f32 = mn.norm_out_arr[q] ? mn.norm_out_arr[q] : (q == 0 ? mn.norm_out : nullptr);
            tp2_norm_q8_lds(mixed, nw_q, mn.eps, mn.q8[q], f32, r, sh_red);
        }
        if (q + 1 < NOUT) tp2_lds_barrier();
    }
}

__device__ __forceinline__ float p2p_fmax_warp8(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffull, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffull, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffull, v, 4));
    return v;
}

__device__ __forceinline__ uint32_t p2p_pack_q8x4(const float4 v, float inv_d) {
    auto q1 = [&](float x) -> uint32_t {
        const int q = min(127, max(-127, __float2int_rn(x * inv_d)));
        return static_cast<uint32_t>(static_cast<int8_t>(q)) & 0xFFu;
    };
    return q1(v.x) | (q1(v.y) << 8) | (q1(v.z) << 16) | (q1(v.w) << 24);
}

__global__ void __launch_bounds__(256)
p2p_f32_to_q8_dual_push_kernel(const float* __restrict__ src,
                                int8_t* __restrict__ my_q, uint16_t* __restrict__ my_d,
                                int8_t* __restrict__ peer_q, uint16_t* __restrict__ peer_d,
                                int n_blk) {
    // 8 contiguous threads process 1 Q8_0 block (32 floats, 4 floats/thread -> 128B coalesced / uint4 P2P burst).
    __shared__ __align__(16) uint32_t sh_q[256];
    __shared__ __align__(16) uint16_t sh_d[32];
    const int tid = (int) threadIdx.x;
    const int blk0 = (int) blockIdx.x * 32;
    const int local_blk = tid >> 3;
    const int blk = blk0 + local_blk;
    const int sub = tid & 7;
    if (blk < n_blk) {
        const int elem0 = blk * 32 + sub * 4;
        const float4 v = *reinterpret_cast<const float4*>(src + elem0);
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = p2p_fmax_warp8(amax);
        const float d = amax / 127.0f;
        const float inv_d = (amax > 0.f) ? (127.0f / amax) : 0.f;
        sh_q[tid] = p2p_pack_q8x4(v, inv_d);
        if (sub == 0) sh_d[local_blk] = f32_to_fp16_clamped(d);
    } else {
        sh_q[tid] = 0u;
    }
    __syncthreads();
    const bool full_aligned = (blk0 + 32 <= n_blk) && (((uintptr_t) (my_q + (size_t) blk0 * 32) & 15u) == 0u) &&
                              (((uintptr_t) (peer_q + (size_t) blk0 * 32) & 15u) == 0u);
    if (full_aligned) {
        if (tid < 64) {
            const uint4 q4 = *reinterpret_cast<const uint4*>(&sh_q[tid * 4]);
            *reinterpret_cast<uint4*>(my_q + (size_t) blk0 * 32 + tid * 16) = q4;
            *reinterpret_cast<uint4*>(peer_q + (size_t) blk0 * 32 + tid * 16) = q4;
        }
    } else if (blk < n_blk) {
        const int elem0 = blk * 32 + sub * 4;
        *reinterpret_cast<uint32_t*>(my_q + elem0) = sh_q[tid];
        *reinterpret_cast<uint32_t*>(peer_q + elem0) = sh_q[tid];
    }
    if (blk0 + 32 <= n_blk && (((uintptr_t) (my_d + blk0) & 15u) == 0u) && (((uintptr_t) (peer_d + blk0) & 15u) == 0u)) {
        if (tid < 4) {
            const uint4 pv = *reinterpret_cast<const uint4*>(&sh_d[tid * 8]);
            *reinterpret_cast<uint4*>(my_d + blk0 + tid * 8) = pv;
            *reinterpret_cast<uint4*>(peer_d + blk0 + tid * 8) = pv;
        }
    } else if (blk < n_blk && sub == 0) {
        my_d[blk] = sh_d[local_blk];
        peer_d[blk] = sh_d[local_blk];
    }
}

template <bool GuFp16>
__global__ void __launch_bounds__(192)
p2p_moe_combine_q8_dual_push_kernel(const void* __restrict__ gu,
                                     const float* __restrict__ rw,
                                     const int32_t* __restrict__ ids,
                                     const uint32_t* __restrict__ owner_mask,
                                     int rank, int row_start, int k,
                                     int8_t* __restrict__ my_q, uint16_t* __restrict__ my_d,
                                     int8_t* __restrict__ peer_q, uint16_t* __restrict__ peer_d) {
    // Grid: dim3(3, band_rows), Block: 192 threads (768 channels = 24 Q8 blocks per CTA, 1 row per CTA).
    __shared__ float sh_rw[16];
    __shared__ uint8_t sh_mine[16];
    __shared__ __align__(16) uint32_t sh_q[192];
    __shared__ __align__(16) uint16_t sh_d[24];
    const int tid = (int) threadIdx.x;
    const int r = row_start + (int) blockIdx.y;
    if (tid < k && tid < 16) {
        const int32_t eid = ids[r * k + tid];
        const float ws = rw[r * k + tid];
        const bool mine = tp2_expert_mine(eid, ws, rank, owner_mask);
        sh_mine[tid] = mine ? 1u : 0u;
        sh_rw[tid] = mine ? ws : 0.f;
    }
    __syncthreads();

    const int c0 = (int) blockIdx.x * 768 + tid * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = 0; s < k; ++s) {
        if (sh_mine[s]) {
            const float w = sh_rw[s];
            if constexpr (GuFp16) {
                const uint2 raw = *reinterpret_cast<const uint2*>(
                    reinterpret_cast<const uint16_t*>(gu) + ((size_t) r * k + s) * kWidth + c0);
                using h2 = _Float16 __attribute__((ext_vector_type(2)));
                const h2 h0 = __builtin_bit_cast(h2, raw.x);
                const h2 h1 = __builtin_bit_cast(h2, raw.y);
                acc.x = fmaf(w, static_cast<float>(h0[0]), acc.x);
                acc.y = fmaf(w, static_cast<float>(h0[1]), acc.y);
                acc.z = fmaf(w, static_cast<float>(h1[0]), acc.z);
                acc.w = fmaf(w, static_cast<float>(h1[1]), acc.w);
            } else {
                const float4 ex = *reinterpret_cast<const float4*>(
                    reinterpret_cast<const float*>(gu) + ((size_t) r * k + s) * kWidth + c0);
                acc.x = fmaf(w, ex.x, acc.x);
                acc.y = fmaf(w, ex.y, acc.y);
                acc.z = fmaf(w, ex.z, acc.z);
                acc.w = fmaf(w, ex.w, acc.w);
            }
        }
    }

    float amax = fmaxf(fmaxf(fabsf(acc.x), fabsf(acc.y)), fmaxf(fabsf(acc.z), fabsf(acc.w)));
    amax = p2p_fmax_warp8(amax);
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.f) ? (127.0f / amax) : 0.f;
    sh_q[tid] = p2p_pack_q8x4(acc, inv_d);
    if ((tid & 7) == 0) sh_d[tid >> 3] = f32_to_fp16_clamped(d);
    __syncthreads();
    const size_t row_q0 = (size_t) r * kWidth + (size_t) blockIdx.x * 768;
    if ((((uintptr_t) (my_q + row_q0) & 15u) == 0u) && (((uintptr_t) (peer_q + row_q0) & 15u) == 0u)) {
        if (tid < 48) {
            const uint4 q4 = *reinterpret_cast<const uint4*>(&sh_q[tid * 4]);
            *reinterpret_cast<uint4*>(my_q + row_q0 + tid * 16) = q4;
            *reinterpret_cast<uint4*>(peer_q + row_q0 + tid * 16) = q4;
        }
    } else {
        const size_t q_off = (size_t) r * kWidth + c0;
        *reinterpret_cast<uint32_t*>(my_q + q_off) = sh_q[tid];
        *reinterpret_cast<uint32_t*>(peer_q + q_off) = sh_q[tid];
    }
    const size_t d_row0 = (size_t) r * (kWidth >> 5) + ((size_t) blockIdx.x * 24);
    if ((((uintptr_t) (my_d + d_row0) & 15u) == 0u) && (((uintptr_t) (peer_d + d_row0) & 15u) == 0u)) {
        if (tid < 3) {
            const uint4 pv = *reinterpret_cast<const uint4*>(&sh_d[tid * 8]);
            *reinterpret_cast<uint4*>(my_d + d_row0 + tid * 8) = pv;
            *reinterpret_cast<uint4*>(peer_d + d_row0 + tid * 8) = pv;
        }
    } else if ((tid & 7) == 0) {
        const size_t d_off = d_row0 + (tid >> 3);
        my_d[d_off] = sh_d[tid >> 3];
        peer_d[d_off] = sh_d[tid >> 3];
    }
}

__global__ void __launch_bounds__(256)
p2p_f32_to_fp16_dual_push_kernel(const float* __restrict__ src,
                                  uint16_t* __restrict__ my_16,
                                  uint16_t* __restrict__ peer_16, int n) {
    const int idx8 = (int) ((blockIdx.x * blockDim.x + threadIdx.x) * 8);
    if (idx8 + 8 <= n) {
        const float4 a = *reinterpret_cast<const float4*>(src + idx8);
        const float4 b = *reinterpret_cast<const float4*>(src + idx8 + 4);
        using h2 = _Float16 __attribute__((ext_vector_type(2)));
        auto cvt = [](float x) { return static_cast<_Float16>(fminf(fmaxf(x, -65504.f), 65504.f)); };
        const uint4 p = make_uint4(
            __builtin_bit_cast(uint32_t, h2{cvt(a.x), cvt(a.y)}),
            __builtin_bit_cast(uint32_t, h2{cvt(a.z), cvt(a.w)}),
            __builtin_bit_cast(uint32_t, h2{cvt(b.x), cvt(b.y)}),
            __builtin_bit_cast(uint32_t, h2{cvt(b.z), cvt(b.w)}));
        *reinterpret_cast<uint4*>(my_16 + idx8) = p;
        *reinterpret_cast<uint4*>(peer_16 + idx8) = p;
    } else if (idx8 < n) {
        for (int q = 0; q < 8 && idx8 + q < n; ++q) {
            const float x = fminf(fmaxf(src[idx8 + q], -65504.f), 65504.f);
            const uint16_t h = __builtin_bit_cast(uint16_t, static_cast<_Float16>(x));
            my_16[idx8 + q] = h;
            peer_16[idx8 + q] = h;
        }
    }
}

template <bool GuFp16>
__global__ void __launch_bounds__(192)
p2p_moe_combine_fp16_dual_push_kernel(const void* __restrict__ gu,
                                       const float* __restrict__ rw,
                                       const int32_t* __restrict__ ids,
                                       const uint32_t* __restrict__ owner_mask,
                                       int rank, int rows, int k,
                                       uint16_t* __restrict__ my_16,
                                       uint16_t* __restrict__ peer_16) {
    __shared__ float sh_rw[16];
    __shared__ uint8_t sh_mine[16];
    const int tid = (int) threadIdx.x;
    const int r = (int) blockIdx.y;
    if (tid < k && tid < 16) {
        const int32_t eid = ids[r * k + tid];
        const float ws = rw[r * k + tid];
        const bool mine = tp2_expert_mine(eid, ws, rank, owner_mask);
        sh_mine[tid] = mine ? 1u : 0u;
        sh_rw[tid] = mine ? ws : 0.f;
    }
    __syncthreads();

    const int c0 = (int) blockIdx.x * 768 + tid * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = 0; s < k; ++s) {
        if (sh_mine[s]) {
            const float w = sh_rw[s];
            if constexpr (GuFp16) {
                const uint2 raw = *reinterpret_cast<const uint2*>(
                    reinterpret_cast<const uint16_t*>(gu) + ((size_t) r * k + s) * kWidth + c0);
                using h2 = _Float16 __attribute__((ext_vector_type(2)));
                const h2 h0 = __builtin_bit_cast(h2, raw.x);
                const h2 h1 = __builtin_bit_cast(h2, raw.y);
                acc.x = fmaf(w, static_cast<float>(h0[0]), acc.x);
                acc.y = fmaf(w, static_cast<float>(h0[1]), acc.y);
                acc.z = fmaf(w, static_cast<float>(h1[0]), acc.z);
                acc.w = fmaf(w, static_cast<float>(h1[1]), acc.w);
            } else {
                const float4 ex = *reinterpret_cast<const float4*>(
                    reinterpret_cast<const float*>(gu) + ((size_t) r * k + s) * kWidth + c0);
                acc.x = fmaf(w, ex.x, acc.x);
                acc.y = fmaf(w, ex.y, acc.y);
                acc.z = fmaf(w, ex.z, acc.z);
                acc.w = fmaf(w, ex.w, acc.w);
            }
        }
    }
    using h2 = _Float16 __attribute__((ext_vector_type(2)));
    auto cvt = [](float x) { return static_cast<_Float16>(fminf(fmaxf(x, -65504.f), 65504.f)); };
    const uint2 p = make_uint2(
        __builtin_bit_cast(uint32_t, h2{cvt(acc.x), cvt(acc.y)}),
        __builtin_bit_cast(uint32_t, h2{cvt(acc.z), cvt(acc.w)}));
    const size_t off = (size_t) r * kWidth + c0;
    *reinterpret_cast<uint2*>(my_16 + off) = p;
    *reinterpret_cast<uint2*>(peer_16 + off) = p;
}

__global__ void __launch_bounds__(192)
allreduce_q8_postconv_vec4_kernel(const int8_t* __restrict__ my_q, const uint16_t* __restrict__ my_d,
                                  const int8_t* __restrict__ peer_q, const uint16_t* __restrict__ peer_d,
                                  const int32_t* __restrict__ pos, const float* __restrict__ taps,
                                  const float* __restrict__ ring, const float* __restrict__ add,
                                  int row_start, int row_end, float* __restrict__ out) {
    const int c0 = (int) blockIdx.x * 768 + (int) threadIdx.x * 4;
    const int r0 = row_start + (int) blockIdx.y * 64;
    if (r0 >= row_end) return;
    const int r_end = min(row_end, r0 + 64);
    const int cb = c0 >> 5;
    constexpr int kBlkRow = kWidth >> 5;

    auto unpack_s4 = [](uint32_t u, float s) -> float4 {
        return make_float4(static_cast<float>(static_cast<int8_t>(u & 0xFFu)) * s,
                           static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu)) * s,
                           static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu)) * s,
                           static_cast<float>(static_cast<int8_t>((u >> 24) & 0xFFu)) * s);
    };
    auto val_at4 = [&](int rr) -> float4 {
        const size_t q_off = (size_t) rr * kWidth + c0;
        const size_t d_off = (size_t) rr * kBlkRow + cb;
        const uint32_t mq = *reinterpret_cast<const uint32_t*>(my_q + q_off);
        const uint32_t pq = *reinterpret_cast<const uint32_t*>(peer_q + q_off);
        const float md = static_cast<float>(__builtin_bit_cast(_Float16, my_d[d_off]));
        const float pd = static_cast<float>(__builtin_bit_cast(_Float16, peer_d[d_off]));
        const float4 a = unpack_s4(mq, md);
        const float4 b = unpack_s4(pq, pd);
        return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    };
    const int p0_tile = pos[r0];
    const bool ring_aligned = (((uintptr_t) ring & 15u) == 0u);
    auto halo4 = [&](int d) -> float4 {
        const int rh = r0 - d;
        if (rh >= 0) return val_at4(rh);
        const int p = p0_tile - d;
        if (p < 0) return make_float4(0.f, 0.f, 0.f, 0.f);
        const float* rp = ring + (size_t) (p % kConvRing) * kWidth + c0;
        return ring_aligned ? *reinterpret_cast<const float4*>(rp) : make_float4(rp[0], rp[1], rp[2], rp[3]);
    };

    float4 v1 = halo4(1), v2 = halo4(2), v3 = halo4(3);
    const float4 tp0 = *reinterpret_cast<const float4*>(taps + c0 * kConv);
    const float4 tp1 = *reinterpret_cast<const float4*>(taps + (c0 + 1) * kConv);
    const float4 tp2 = *reinterpret_cast<const float4*>(taps + (c0 + 2) * kConv);
    const float4 tp3 = *reinterpret_cast<const float4*>(taps + (c0 + 3) * kConv);
    const float inv_norm = rsqrtf((float) kConv + 1.f);
    const bool add_aligned = add && (((uintptr_t) add & 15u) == 0u);
    const bool out_aligned = (((uintptr_t) out & 15u) == 0u);

    auto conv_lane = [&](float v0, float l1, float l2, float l3, float4 tp) -> float {
        float acc = fmaf(tp.w, v0, 0.f);
        acc = fmaf(tp.z, l1, acc);
        acc = fmaf(tp.y, l2, acc);
        acc = fmaf(tp.x, l3, acc);
        return (acc + v0) * inv_norm;
    };

    for (int r = r0; r < r_end; ++r) {
        const float4 v0 = val_at4(r);
        float4 c4 = make_float4(conv_lane(v0.x, v1.x, v2.x, v3.x, tp0), conv_lane(v0.y, v1.y, v2.y, v3.y, tp1),
                                conv_lane(v0.z, v1.z, v2.z, v3.z, tp2), conv_lane(v0.w, v1.w, v2.w, v3.w, tp3));
        const size_t i = (size_t) r * kWidth + c0;
        if (add) {
            const float4 av =
                add_aligned ? *reinterpret_cast<const float4*>(add + i) : make_float4(add[i], add[i + 1], add[i + 2], add[i + 3]);
            c4 = make_float4(c4.x + av.x, c4.y + av.y, c4.z + av.z, c4.w + av.w);
        }
        if (out_aligned) {
            *reinterpret_cast<float4*>(out + i) = c4;
        } else {
            out[i + 0] = c4.x;
            out[i + 1] = c4.y;
            out[i + 2] = c4.z;
            out[i + 3] = c4.w;
        }
        v3 = v2;
        v2 = v1;
        v1 = v0;
    }
}

__global__ void __launch_bounds__(256)
ring_store_from_q8_kernel(const int8_t* __restrict__ my_q, const uint16_t* __restrict__ my_d,
                          const int8_t* __restrict__ peer_q, const uint16_t* __restrict__ peer_d,
                          const int32_t* __restrict__ pos, float* __restrict__ ring, int first_row) {
    const int r = first_row + (int) blockIdx.y;
    const int c = (int) blockIdx.x * 256 + (int) threadIdx.x;
    const size_t q_off = (size_t) r * kWidth + c;
    const size_t d_off = (size_t) r * (kWidth >> 5) + (c >> 5);
    const float va = static_cast<float>(my_q[q_off]) * static_cast<float>(__builtin_bit_cast(_Float16, my_d[d_off]));
    const float vb = static_cast<float>(peer_q[q_off]) * static_cast<float>(__builtin_bit_cast(_Float16, peer_d[d_off]));
    ring[(size_t) (pos[r] % kConvRing) * kWidth + c] = va + vb;
}

__global__ void __launch_bounds__(256)
allreduce_fp16_postconv_kernel(const uint16_t* __restrict__ my_16, const uint16_t* __restrict__ peer_16,
                               const int32_t* __restrict__ pos, const float* __restrict__ taps,
                               const float* __restrict__ ring, const float* __restrict__ add,
                               int rows, float* __restrict__ out) {
    const int c = (int) blockIdx.x * 256 + (int) threadIdx.x;
    const int r0 = (int) blockIdx.y * 64;
    const int r_end = min(rows, r0 + 64);

    auto val_at = [&](int rr) -> float {
        const size_t off = (size_t) rr * kWidth + c;
        return static_cast<float>(__builtin_bit_cast(_Float16, my_16[off])) +
               static_cast<float>(__builtin_bit_cast(_Float16, peer_16[off]));
    };
    const int p0_tile = pos[r0];
    auto halo = [&](int d) -> float {
        const int rh = r0 - d;
        if (rh >= 0) return val_at(rh);
        const int p = p0_tile - d;
        return (p < 0) ? 0.f : ring[(size_t) (p % kConvRing) * kWidth + c];
    };

    float v1 = halo(1), v2 = halo(2), v3 = halo(3);
    const float t0 = taps[c * kConv + 3];
    const float t1 = taps[c * kConv + 2];
    const float t2 = taps[c * kConv + 1];
    const float t3 = taps[c * kConv + 0];
    const float inv_norm = rsqrtf((float) kConv + 1.f);

    for (int r = r0; r < r_end; ++r) {
        const float v0 = val_at(r);
        float acc = fmaf(t0, v0, 0.f);
        acc = fmaf(t1, v1, acc);
        acc = fmaf(t2, v2, acc);
        acc = fmaf(t3, v3, acc);
        const float conv = (acc + v0) * inv_norm;
        const size_t i = (size_t) r * kWidth + c;
        out[i] = add ? conv + add[i] : conv;
        v3 = v2;
        v2 = v1;
        v1 = v0;
    }
}

__global__ void __launch_bounds__(256)
ring_store_from_fp16_kernel(const uint16_t* __restrict__ my_16, const uint16_t* __restrict__ peer_16,
                            const int32_t* __restrict__ pos, float* __restrict__ ring, int first_row) {
    const int r = first_row + (int) blockIdx.y;
    const int c = (int) blockIdx.x * 256 + (int) threadIdx.x;
    const size_t off = (size_t) r * kWidth + c;
    ring[(size_t) (pos[r] % kConvRing) * kWidth + c] =
        static_cast<float>(__builtin_bit_cast(_Float16, my_16[off])) +
        static_cast<float>(__builtin_bit_cast(_Float16, peer_16[off]));
}

void ck(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string("inkling2 tp2_comm ") + what + ": " + hipGetErrorString(e));
}

bool fail_err(hipError_t e, const char* what, std::string& err) {
    err = std::string("inkling2 tp2_comm ") + what + ": " + hipGetErrorString(e);
    return false;
}

struct RestoreDev {
    int prev = 0;
    RestoreDev() { (void) hipGetDevice(&prev); }
    ~RestoreDev() { (void) hipSetDevice(prev); }
};

using namespace glue_common;

__device__ __forceinline__ void tp2_q8_store3_packed(const float (&y)[kPer], Q81* row, int w, int lane) {
    static_assert(kPer == 3, "a lane holds one value of each of three blocks");
    const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
    float a[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const float o = __shfl_xor_sync(0xffffffffull, b4 ? y[k] : fabsf(y[k]), 16);
        a[k] = b4 ? fmaxf(fabsf(y[k]), o) : y[k] + o;
    }
    const float g1 = __shfl_xor_sync(0xffffffffull, b3 ? a[0] : a[2], 8), g2 = __shfl_xor_sync(0xffffffffull, a[1], 8);
    const float s0 = b3 ? a[2] : a[0];
    const float t0 = b4 ? fmaxf(s0, g1) : s0 + g1, t1 = b4 ? fmaxf(a[1], g2) : a[1] + g2;
    const float k3 = b3 || !b2 ? t0 : t1, o3 = __shfl_xor_sync(0xffffffffull, b3 || b2 ? t0 : t1, 4);
    float u = b4 ? fmaxf(k3, o3) : k3 + o3;
    const float o4 = __shfl_xor_sync(0xffffffffull, u, 2);
    u = b4 ? fmaxf(u, o4) : u + o4;
    const float o5 = __shfl_xor_sync(0xffffffffull, u, 1);
    u = b4 ? fmaxf(u, o5) : u + o5;
    const float amax[3] = {__shfl_sync(0xffffffffull, u, 16), __shfl_sync(0xffffffffull, u, 20),
                           __shfl_sync(0xffffffffull, u, 24)};
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const float d = bk::q8_1_finite(amax[k] / 127.0f);
        Q81& b = row[w + kWarpsB * k];
        const int8_t q = bk::q8_1_quant(y[k], d, amax[k]);
        const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(q));
        const uint32_t q1 = __shfl_xor_sync(0xffffffffull, qb, 1);
        const uint32_t q2 = __shfl_xor_sync(0xffffffffull, qb, 2);
        const uint32_t q3 = __shfl_xor_sync(0xffffffffull, q1, 2);
        if ((lane & 3) == 0) {
            *reinterpret_cast<uint32_t*>(&b.qs[lane]) = qb | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        if (lane == (k < 2 ? 4 * k : 8)) b.ds = bk::q8_1_ds(d, u);
    }
}

__device__ __forceinline__ void tp2_mix_rows_lds(const float (&v)[kMaxMix][kPer], int n, const float (&qv)[kPer],
                                                 float (&mixed)[kPer], float* red) {
    static_assert(2 * kMaxMix == 12, "a state's two sums, every state's in one warp_totals12");
    float part[2 * kMaxMix];
#pragma unroll
    for (int i = 0; i < 2 * kMaxMix; ++i) part[i] = 0.f;
#pragma unroll
    for (int i = 0; i < kMaxMix; ++i) {
        if (i >= n) break;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const float x = v[i][j];
            part[2 * i] = fmaf(x, x, part[2 * i]);
            part[2 * i + 1] = fmaf(qv[j], x, part[2 * i + 1]);
        }
    }
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float tot = warp_totals12(part, lane);
    if (!(lane & 1) && (!(lane & 4) || !(lane & 2)))
        red[(6 * ((lane >> 4) & 1) + 3 * ((lane >> 3) & 1) + ((lane & 4) ? 2 : (lane >> 1) & 1)) * kWarpsB + w] = tot;
    tp2_lds_barrier();
    float* hand = red + 2 * kMaxMix * kWarpsB;
    if (w == 0) {
        float s = 0.f;
        if (lane < 2 * kMaxMix)
#pragma unroll
            for (int j = 0; j < kWarpsB; ++j) s += red[lane * kWarpsB + j];
        const float inv_l = rsqrtf(s / (float) kWidth + 1e-6f);
        const int i2 = 2 * (lane % kMaxMix);
        const float ii = __shfl_sync(0xffffffffull, inv_l, i2), dot = __shfl_sync(0xffffffffull, s, i2 + 1);
        const bool mine = lane < n;
        const float inv = mine ? ii : 0.f;
        const float sc = mine ? dot * inv * rsqrtf((float) kWidth) : -INFINITY;
        float m = sc;
#pragma unroll
        for (int o = 4; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffull, m, o));
        m = __shfl_sync(0xffffffffull, m, 0);
        const float e = mine ? expf(sc - m) : 0.f;
        float den = 0.f;
#pragma unroll
        for (int i = 0; i < kMaxMix; ++i) den += __shfl_sync(0xffffffffull, e, i);
        if (lane < kMaxMix) {
            hand[lane] = e / den;
            hand[kMaxMix + lane] = inv;
        }
    }
    tp2_lds_barrier();
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < kMaxMix; ++i)
            if (i < n) acc = fmaf(hand[i], v[i][j] * hand[kMaxMix + i], acc);
        mixed[j] = acc;
    }
}

__device__ __forceinline__ void tp2_norm_q8_lds(const float (&x)[kPer], const float (&w)[kPer], float eps, void* q8,
                                                float* f32, int r, float* red) {
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kPer; ++j) ss = fmaf(x[j], x[j], ss);
    ss = warp_sum(ss);
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) red[wp] = ss;
    tp2_lds_barrier();
    const float s = warp_sum((lane < kWarpsB) ? red[lane] : 0.f);
    const float inv = rsqrtf(s / (float) kWidth + eps);
    float y[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        y[j] = x[j] * inv * w[j];
        if (f32) f32[(size_t) r * kWidth + threadIdx.x + j * kThreads] = y[j];
    }
    if (q8) {
        Q81* row = reinterpret_cast<Q81*>(q8) + (size_t) r * (kWidth / 32);
        tp2_q8_store3_packed(y, row, wp, lane);
    }
}

template <bool ALREADY_PUSHED>
__global__ void __launch_bounds__(kThreads)
tp2_allreduce_post_attn_1row_kernel(PostAttn a,
                                    P2pSlots peer_slots,
                                    P2pSlots my_slots,
                                    uint32_t* __restrict__ seq_d,
                                    uint32_t* __restrict__ peer_flag,
                                    uint32_t* __restrict__ my_flag,
                                    bool skip_ack,
                                    bool sys_wb) {
    static_assert(kWidth == 576 * 4, "expected kWidth == 2304");
    __shared__ uint32_t sh_s;
    __shared__ __align__(16) float sh_p2p[kWidth];
    __shared__ float red[kMaxMix * 2 * (kWarpsB + 1)];

    const int tid = (int) threadIdx.x;
    uint32_t s_wait = 0u;
    float o_loc[kPer];
    if constexpr (!ALREADY_PUSHED) {
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const int c = tid + j * kThreads;
            o_loc[j] = a.o[c];
            sh_p2p[c] = o_loc[j];
        }
        if (tid == 0) {
            const uint32_t s = __hip_atomic_load(seq_d, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            __hip_atomic_store(seq_d, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            sh_s = s;
        }
        tp2_lds_barrier();

        const uint32_t s = sh_s;
        s_wait = s;
        const int slot = (int) (s & 3u);
        float* __restrict__ pdst = peer_slots.slots[slot];
        if (tid < 576) {
            reinterpret_cast<float4*>(pdst)[tid] = reinterpret_cast<const float4*>(sh_p2p)[tid];
        }
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
        asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
        tp2_lds_barrier();
        if (tid == 0) {
            sys_wb_fence(sys_wb);
            if (!skip_ack) {
                const uint32_t ack = __hip_atomic_load(
                    reinterpret_cast<const uint32_t*>(pdst + kWidth - 1),
                    __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                asm volatile("" : : "r"(ack) : "memory");
            }
            __hip_atomic_store(peer_flag, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    } else {
        if (tid == 0) {
            s_wait = __hip_atomic_load(seq_d, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            sh_s = s_wait;
        }
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            o_loc[j] = a.o[tid + j * kThreads];
        }
    }

    float taps[kPer][kConv], qv[kPer], nw[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j)
#pragma unroll
        for (int k = 0; k < kConv; ++k) taps[j][k] = a.taps[(tid + j * kThreads) * kConv + (kConv - 1 - k)];
    load_row(a.query, qv);
    if (!a.mix_out) load_row(a.norm, nw);

    const int pr = a.pos[0];
    float v[kMaxMix][kPer];
    const int nb = a.n_blocks + (a.boundary ? 1 : 0), n = nb + 1;
#pragma unroll
    for (int i = 0; i < kMaxMix - 1; ++i) {
        if (i >= nb) break;
        const float* st = i < a.n_blocks ? a.blocks[i] : a.hid;
#pragma unroll
        for (int j = 0; j < kPer; ++j) v[i][j] = st[tid + j * kThreads];
    }
    float xin[kPer][kConv], hres[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int c = tid + j * kThreads;
#pragma unroll
        for (int k = 1; k < kConv; ++k) xin[j][k] = prep::conv_ring(a.ring, kWidth, pr - k, c);
        hres[j] = a.boundary ? 0.f : a.hid[c];
    }

    if (tid == 0) {
        while (__hip_atomic_load(my_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < s_wait) {
            tp2_spin_backoff();
        }
    }
    __syncthreads();

    const int slot = (int) (sh_s & 3u);
    const float* __restrict__ msrc = my_slots.slots[slot];
    if (tid < 576) {
        reinterpret_cast<float4*>(sh_p2p)[tid] = reinterpret_cast<const float4*>(msrc)[tid];
    }
    tp2_lds_barrier();

    const int ring_slot = pr % kConvRing;
    float res[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int c = tid + j * kThreads;
        xin[j][0] = o_loc[j] + sh_p2p[c];
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < kConv; ++k) acc = fmaf(taps[j][k], xin[j][k], acc);
        const float conv = __fmul_rn(acc + xin[j][0], rsqrtf((float) kConv + 1.f));
        res[j] = a.boundary ? conv : conv + hres[j];
        a.resid[c] = res[j];
        a.ring[(size_t) ring_slot * kWidth + c] = xin[j][0];
    }
#pragma unroll
    for (int i = 0; i < kMaxMix; ++i)
        if (i == nb)
#pragma unroll
            for (int j = 0; j < kPer; ++j) v[i][j] = res[j];
    float mixed[kPer];
    tp2_mix_rows_lds(v, n, qv, mixed, red);
    if (a.mix_out) {
#pragma unroll
        for (int j = 0; j < kPer; ++j) a.mix_out[tid + j * kThreads] = mixed[j];
        return;
    }
    tp2_norm_q8_lds(mixed, nw, a.eps, a.q8, a.norm_out, 0, red);
}

template <bool USE_FP16, bool ALREADY_PUSHED, bool BATCH_RING = false>
__global__ void __launch_bounds__(kThreads)
tp2_allreduce_post_attn_mrow_kernel(PostAttn a,
                                    int rows,
                                    P2pSlots peer_slots,
                                    P2pSlots my_slots,
                                    uint32_t* __restrict__ seq_d,
                                    uint32_t* __restrict__ done_d,
                                    uint32_t* __restrict__ peer_flag_base,
                                    uint32_t* __restrict__ my_flag_base,
                                    bool skip_ack,
                                    bool sys_wb,
                                    BatchRingDescHip br = {}) {
    static_assert(kWidth == 576 * 4 && kWidth == 288 * 8, "expected kWidth == 2304");
    struct F32Only { float f32[kWidth]; };
    struct F16Only { uint16_t f16[kConv][kWidth]; };
    using P2pBufT = typename std::conditional<USE_FP16, F16Only, F32Only>::type;
    __shared__ uint32_t sh_s;
    __shared__ __align__(16) P2pBufT sh_p2p;
    __shared__ __align__(16) float sh_red[kMaxMix * 2 * (kWarpsB + 1)];

    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const float* o_row = a.o + (size_t) r * kWidth;
    uint32_t s_wait = 0u;
    float o_loc[kPer];
    using h2 = _Float16 __attribute__((ext_vector_type(2)));
    auto pk2 = [](float x, float y) -> uint32_t {
        return __builtin_bit_cast(
            uint32_t, h2{static_cast<_Float16>(fminf(fmaxf(x, -65504.f), 65504.f)),
                         static_cast<_Float16>(fminf(fmaxf(y, -65504.f), 65504.f))});
    };
    auto rnd_f = [](float x) -> float {
        return static_cast<float>(static_cast<_Float16>(fminf(fmaxf(x, -65504.f), 65504.f)));
    };

    if constexpr (!ALREADY_PUSHED) {
        if (tid == 0) {
            sh_s = __hip_atomic_load(seq_d, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        }
        const bool o_aligned = (((uintptr_t) o_row & 15u) == 0u);
        float4 o4{};
        uint2 p2{};
        uint32_t qx = 0u, qy = 0u;
        if (tid < 576) {
            o4 = o_aligned ? reinterpret_cast<const float4*>(o_row)[tid]
                           : make_float4(o_row[tid * 4], o_row[tid * 4 + 1], o_row[tid * 4 + 2], o_row[tid * 4 + 3]);
            if constexpr (USE_FP16) {
                p2 = make_uint2(pk2(o4.x, o4.y), pk2(o4.z, o4.w));
                reinterpret_cast<uint2*>(sh_p2p.f16[0])[tid] = p2;
                qx = shfl_xor_full(p2.x, 1);
                qy = shfl_xor_full(p2.y, 1);
            } else {
                reinterpret_cast<float4*>(sh_p2p.f32)[tid] = o4;
            }
        }
        tp2_lds_barrier();

        const uint32_t s = sh_s;
        s_wait = s;
        const int slot = (int) (s & 3u);
        if (tid < 576) {
            if constexpr (USE_FP16) {
                if ((tid & 1) == 0) {
                    uint16_t* __restrict__ pdst16 =
                        reinterpret_cast<uint16_t*>(peer_slots.slots[slot]) + (size_t) r * kWidth;
                    reinterpret_cast<uint4*>(pdst16)[tid >> 1] = make_uint4(p2.x, p2.y, qx, qy);
                }
            } else {
                float* __restrict__ pdst = peer_slots.slots[slot] + (size_t) r * kWidth;
                reinterpret_cast<float4*>(pdst)[tid] = o4;
            }
        }
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
        asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
        __threadfence();
#endif
        tp2_lds_barrier();
        if (tid == 0) {
            const uint32_t done = __hip_atomic_fetch_add(done_d, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (done == (uint32_t) (rows - 1)) {
                __hip_atomic_store(done_d, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(seq_d, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                sys_wb_fence(sys_wb);
                if (!skip_ack) {
                    if constexpr (USE_FP16) {
                        const uint16_t* __restrict__ pdst16_last =
                            reinterpret_cast<const uint16_t*>(peer_slots.slots[slot]) + (size_t) (rows - 1) * kWidth;
                        const uint32_t ack = __hip_atomic_load(
                            reinterpret_cast<const uint32_t*>(pdst16_last + kWidth - 2),
                            __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                        asm volatile("" : : "r"(ack) : "memory");
                    } else {
                        const float* __restrict__ pdst_last = peer_slots.slots[slot] + (size_t) (rows - 1) * kWidth;
                        const uint32_t ack = __hip_atomic_load(
                            reinterpret_cast<const uint32_t*>(pdst_last + kWidth - 1),
                            __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                        asm volatile("" : : "r"(ack) : "memory");
                    }
                }
                __hip_atomic_store(peer_flag_base, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    } else {
        if (tid == 0) {
            s_wait = __hip_atomic_load(seq_d, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            sh_s = s_wait;
        }
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            o_loc[j] = o_row[tid + j * kThreads];
        }
    }

    // Overlap local HBM loads (taps, query, norm, blocks, hid, a_ring, and local o[r-k]) during PCIe RTT.
    float taps[kPer][kConv], qv[kPer], nw[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const float4 t4 = *reinterpret_cast<const float4*>(a.taps + (size_t) (tid + j * kThreads) * kConv);
        taps[j][0] = t4.w;
        taps[j][1] = t4.z;
        taps[j][2] = t4.y;
        taps[j][3] = t4.x;
    }
    load_row(a.query, qv);
    if (!a.mix_out) load_row(a.norm, nw);

    const int pr = a.pos[r];
    float v[kMaxMix][kPer];
    const int nb = a.n_blocks + (a.boundary ? 1 : 0), n = nb + 1;
#pragma unroll
    for (int i = 0; i < kMaxMix - 1; ++i) {
        if (i >= nb) break;
        const float* st = (i < a.n_blocks ? a.blocks[i] : a.hid) + (size_t) r * kWidth;
#pragma unroll
        for (int j = 0; j < kPer; ++j) v[i][j] = st[tid + j * kThreads];
    }

    // Hoist uniform tap source pointers so all 9 conv-ring / local-o loads issue pipelined without serial waits.
    const int r_loc = BATCH_RING ? (int) br.row_in_slot[r] : r;
    float* const ring_r = BATCH_RING ? br.ring[r] : a.ring;
    const float* tap_ptr[kConv];
    bool tap_is_o[kConv];
#pragma unroll
    for (int k = 1; k < kConv; ++k) {
        if (r_loc - k >= 0) {
            tap_ptr[k] = a.o + (size_t) (r - k) * kWidth;
            tap_is_o[k] = true;
        } else {
            const int pk = pr - k;
            tap_ptr[k] = (pk >= 0) ? (ring_r + (size_t) (pk % kConvRing) * kWidth) : nullptr;
            tap_is_o[k] = false;
        }
    }
    float raw_tap[kConv][kPer];
#pragma unroll
    for (int k = 1; k < kConv; ++k) {
        const float* pk = tap_ptr[k];
        if (pk) {
#pragma unroll
            for (int j = 0; j < kPer; ++j) raw_tap[k][j] = pk[tid + j * kThreads];
        } else {
#pragma unroll
            for (int j = 0; j < kPer; ++j) raw_tap[k][j] = 0.f;
        }
    }
    float hres[kPer];
    if (!a.boundary) {
        const float* hrow = a.hid + (size_t) r * kWidth;
#pragma unroll
        for (int j = 0; j < kPer; ++j) hres[j] = hrow[tid + j * kThreads];
    } else {
#pragma unroll
        for (int j = 0; j < kPer; ++j) hres[j] = 0.f;
    }
    float xin[kPer][kConv];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        if constexpr (!ALREADY_PUSHED) {
            if constexpr (USE_FP16) {
                xin[j][0] = static_cast<float>(__builtin_bit_cast(_Float16, sh_p2p.f16[0][tid + j * kThreads]));
            } else {
                xin[j][0] = sh_p2p.f32[tid + j * kThreads];
            }
        } else {
            xin[j][0] = USE_FP16 ? rnd_f(o_loc[j]) : o_loc[j];
        }
    }
#pragma unroll
    for (int k = 1; k < kConv; ++k) {
        if (USE_FP16 && tap_is_o[k]) {
#pragma unroll
            for (int j = 0; j < kPer; ++j) xin[j][k] = rnd_f(raw_tap[k][j]);
        } else {
#pragma unroll
            for (int j = 0; j < kPer; ++j) xin[j][k] = raw_tap[k][j];
        }
    }

    // All row blocks wait on the single peer release flag.
    if (tid == 0) {
        while (__hip_atomic_load(my_flag_base, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < s_wait) {
            tp2_spin_backoff();
        }
    }
    __syncthreads();

    const int slot = (int) (sh_s & 3u);
    const int n_tap = (r_loc < kConv) ? (r_loc + 1) : kConv;
    if constexpr (USE_FP16) {
        // Stage up to 4 contiguous uncached peer FP16 rows into LDS via coalesced uint4 (16B/thread) loads.
        const uint16_t* __restrict__ msrc16 = reinterpret_cast<const uint16_t*>(my_slots.slots[slot]);
        const int r_base = r - n_tap + 1;
        const int total_u4 = n_tap * 288;
        const uint4* __restrict__ src_u4 = reinterpret_cast<const uint4*>(msrc16 + (size_t) r_base * kWidth);
        uint4* __restrict__ dst_u4 = reinterpret_cast<uint4*>(sh_p2p.f16[0]);
        uint4 p0{}, p1{};
        if (tid < total_u4) p0 = src_u4[tid];
        if (tid + kThreads < total_u4) p1 = src_u4[tid + kThreads];
        if (tid < total_u4) dst_u4[tid] = p0;
        if (tid + kThreads < total_u4) dst_u4[tid + kThreads] = p1;
        tp2_lds_barrier();
#pragma unroll
        for (int k = 0; k < kConv; ++k) {
            if (k < n_tap) {
                const uint16_t* prow = sh_p2p.f16[n_tap - 1 - k];
#pragma unroll
                for (int j = 0; j < kPer; ++j) {
                    xin[j][k] += static_cast<float>(__builtin_bit_cast(_Float16, prow[tid + j * kThreads]));
                }
            }
        }
    } else {
        const float* __restrict__ msrc32 = my_slots.slots[slot];
#pragma unroll
        for (int k = 0; k < kConv; ++k) {
            if (k < n_tap) {
                const float* prow = msrc32 + (size_t) (r - k) * kWidth;
                if (tid < 576) {
                    reinterpret_cast<float4*>(sh_p2p.f32)[tid] = reinterpret_cast<const float4*>(prow)[tid];
                }
                tp2_lds_barrier();
#pragma unroll
                for (int j = 0; j < kPer; ++j) {
                    xin[j][k] += sh_p2p.f32[tid + j * kThreads];
                }
                if (k + 1 < n_tap) tp2_lds_barrier();
            }
        }
    }

    const int ring_slot = pr % kConvRing;
    float res[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int c = tid + j * kThreads;
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < kConv; ++k) acc = fmaf(taps[j][k], xin[j][k], acc);
        const float conv = __fmul_rn(acc + xin[j][0], rsqrtf((float) kConv + 1.f));
        res[j] = a.boundary ? conv : conv + hres[j];
        a.resid[(size_t) r * kWidth + c] = res[j];
        ring_r[(size_t) ring_slot * kWidth + c] = xin[j][0];
    }
#pragma unroll
    for (int i = 0; i < kMaxMix; ++i)
        if (i == nb)
#pragma unroll
            for (int j = 0; j < kPer; ++j) v[i][j] = res[j];
    float mixed[kPer];
    tp2_mix_rows_lds(v, n, qv, mixed, sh_red);
    if (a.mix_out) {
#pragma unroll
        for (int j = 0; j < kPer; ++j) a.mix_out[(size_t) r * kWidth + tid + j * kThreads] = mixed[j];
        return;
    }
    tp2_norm_q8_lds(mixed, nw, a.eps, a.q8, a.norm_out, r, sh_red);
}

// 64-CTA x 256-thread fused 1-row Attention Output P2P AllReduce + PostAttn + 128-expert Router + EP2 LPT planner.
// CTA 0 executes 1-row P2P AR (ALREADY_PUSHED supported) + post-conv + mix + norm -> SCOPE_AGENT norm_out + Q8_1,
// while CTAs 1..63 preload their 2 router weight rows into VGPRs behind the 10-12 us PCIe RTT spin-wait!
template <bool ALREADY_PUSHED>
__global__ void __launch_bounds__(256, 2)
tp2_allreduce_post_attn_1row_router_kernel(PostAttn a,
                                           RouterFuseArgs rf,
                                           int bias_pct,
                                           P2pSlots peer_slots,
                                           P2pSlots my_slots,
                                           uint32_t* __restrict__ seq_d,
                                           uint32_t* __restrict__ peer_flag,
                                           uint32_t* __restrict__ my_flag,
                                           bool skip_ack,
                                           bool sys_wb) {
    static_assert(kWidth == 576 * 4, "expected kWidth == 2304");
    struct Pa1Shmem {
        uint32_t sh_s;
        float red[kMaxMix * 2 * (8 + 1)];
        float f32[kWidth];
    };
    __shared__ __align__(16) union {
        Pa1Shmem pa;
        RouterStageShmem<1> rtr;
    } sh;

    const int bx = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int e0 = bx * 2;
    float4 w0[3], w1[3];

    if (bx >= 1) {
        router_load_weights_256(rf.gate, e0, tid, w0, w1);
        if (tid == 0) {
            while (__hip_atomic_load(rf.done_cnt + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < 1) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
                asm volatile("s_sleep 1" ::: "memory");
#endif
            }
        }
        tp2_lds_barrier();
    } else {
        uint32_t s_wait = 0u;
        float o_loc[9];
        if constexpr (!ALREADY_PUSHED) {
#pragma unroll
            for (int j = 0; j < 9; ++j) {
                const int c = tid + j * 256;
                o_loc[j] = a.o[c];
                sh.pa.f32[c] = o_loc[j];
            }
            if (tid == 0) {
                const uint32_t s = __hip_atomic_load(seq_d, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) + 1u;
                __hip_atomic_store(seq_d, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                sh.pa.sh_s = s;
            }
            tp2_lds_barrier();
            const uint32_t s = sh.pa.sh_s;
            s_wait = s;
            const int slot = (int) (s & 3u);
            float* __restrict__ pdst = peer_slots.slots[slot];
            for (int i = tid; i < 576; i += 256) {
                reinterpret_cast<float4*>(pdst)[i] = reinterpret_cast<const float4*>(sh.pa.f32)[i];
            }
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
            asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
            tp2_lds_barrier();
            if (tid == 0) {
                sys_wb_fence(sys_wb);
                if (!skip_ack) {
                    const uint32_t ack = __hip_atomic_load(
                        reinterpret_cast<const uint32_t*>(pdst + kWidth - 1),
                        __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                    asm volatile("" : : "r"(ack) : "memory");
                }
                __hip_atomic_store(peer_flag, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        } else {
            if (tid == 0) {
                s_wait = __hip_atomic_load(seq_d, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                sh.pa.sh_s = s_wait;
            }
#pragma unroll
            for (int j = 0; j < 9; ++j) o_loc[j] = a.o[tid + j * 256];
        }

        // Overlap query + blocks[0..nb-1] mix pass-1 reductions with PCIe RTT!
        float qv[9];
#pragma unroll
        for (int j = 0; j < 9; ++j) qv[j] = a.query[tid + j * 256];
        const int nb = a.n_blocks + (a.boundary ? 1 : 0);
        float part[2 * kMaxMix];
#pragma unroll
        for (int i = 0; i < 2 * kMaxMix; ++i) part[i] = 0.f;
        for (int i = 0; i < nb; ++i) {
            const float* st = (i < a.n_blocks) ? a.blocks[i] : a.hid;
#pragma unroll
            for (int j = 0; j < 9; ++j) {
                const float x = st[tid + j * 256];
                part[2 * i] = fmaf(x, x, part[2 * i]);
                part[2 * i + 1] = fmaf(qv[j], x, part[2 * i + 1]);
            }
        }

        if (tid == 0) {
            while (__hip_atomic_load(my_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < s_wait) {
                tp2_spin_backoff();
            }
        }
        __syncthreads();

        const int slot = (int) (sh.pa.sh_s & 3u);
        const float* __restrict__ msrc = my_slots.slots[slot];
        for (int i = tid; i < 576; i += 256) {
            reinterpret_cast<float4*>(sh.pa.f32)[i] = reinterpret_cast<const float4*>(msrc)[i];
        }
        tp2_lds_barrier();

        const int pr = a.pos[0];
        const float* ring_tap[kConv];
#pragma unroll
        for (int k = 1; k < kConv; ++k) {
            const int pk = pr - k;
            ring_tap[k] = (pk >= 0) ? (a.ring + (size_t) (pk % kConvRing) * kWidth) : nullptr;
        }
        const float inv_norm = rsqrtf((float) kConv + 1.f);
        const int ring_slot = pr % kConvRing;
        float res[9];
#pragma clang loop unroll(disable)
        for (int j = 0; j < 9; ++j) {
            const int c = tid + j * 256;
            const float4 tp = *reinterpret_cast<const float4*>(a.taps + (size_t) c * kConv);
            const float x0 = o_loc[j] + sh.pa.f32[c];
            float acc = fmaf(tp.w, x0, 0.f);
            if (ring_tap[1]) acc = fmaf(tp.z, ring_tap[1][c], acc);
            if (ring_tap[2]) acc = fmaf(tp.y, ring_tap[2][c], acc);
            if (ring_tap[3]) acc = fmaf(tp.x, ring_tap[3][c], acc);
            const float conv = __fmul_rn(acc + x0, inv_norm);
            const float rv = a.boundary ? conv : conv + a.hid[c];
            res[j] = rv;
            a.resid[c] = rv;
            a.ring[(size_t) ring_slot * kWidth + c] = x0;
            part[2 * nb] = fmaf(rv, rv, part[2 * nb]);
            part[2 * nb + 1] = fmaf(qv[j], rv, part[2 * nb + 1]);
        }

        post_attn_mix_norm_256_hip(a, 0, nb, tid, res, part, sh.pa.red);
        router_wait_store_and_barrier();
        if (tid == 0) {
            __hip_atomic_fetch_add(rf.done_cnt + 1, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
        router_load_weights_256(rf.gate, 0, tid, w0, w1);
        tp2_lds_barrier();
    }

    router_ep_stage_256_hip<1, true, true>(a.norm_out, w0, w1, rf, 1, bias_pct, e0, tid, sh.rtr);
}

// 64-CTA x 256-thread fused multi-row (T=2..8) Attention Output P2P AllReduce + PostAttn + 128-expert Router + EP2 LPT.
// CTAs 0..rows-1 execute P2P AR (ALREADY_PUSHED supported) + post-conv + mix + norm -> SCOPE_AGENT norm_out + Q8_1,
// while CTAs rows..63 preload their 2 router rows into VGPRs behind the 10-12 us PCIe RTT spin-wait!
template <int RMAX, bool USE_FP16, bool ALREADY_PUSHED, bool BATCH_RING = false>
__global__ void __launch_bounds__(256, 2)
tp2_allreduce_post_attn_mrow_router_kernel(PostAttn a,
                                           RouterFuseArgs rf,
                                           int rows,
                                           int bias_pct,
                                           P2pSlots peer_slots,
                                           P2pSlots my_slots,
                                           uint32_t* __restrict__ seq_d,
                                           uint32_t* __restrict__ done_d,
                                           uint32_t* __restrict__ peer_flag_base,
                                           uint32_t* __restrict__ my_flag_base,
                                           bool skip_ack,
                                           bool sys_wb,
                                           BatchRingDescHip br = {}) {
    static_assert(kWidth == 576 * 4 && kWidth == 288 * 8, "expected kWidth == 2304");
    struct F32Only { float f32[kWidth]; };
    union F16Union {
        float f32[kWidth];
        uint16_t f16[kConv][kWidth];
    };
    using P2pBufT = typename std::conditional<USE_FP16, F16Union, F32Only>::type;
    struct PaMShmem {
        uint32_t sh_s;
        float red[kMaxMix * 2 * (8 + 1)];
        P2pBufT p2p;
    };
    __shared__ __align__(16) union {
        PaMShmem pa;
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
        tp2_lds_barrier();
    } else {
        const int r = bx;
        const float* o_row = a.o + (size_t) r * kWidth;
        uint32_t s_wait = 0u;
        float o_loc[9];
        using h2 = _Float16 __attribute__((ext_vector_type(2)));
        auto pk2 = [](float x, float y) -> uint32_t {
            return __builtin_bit_cast(
                uint32_t, h2{static_cast<_Float16>(fminf(fmaxf(x, -65504.f), 65504.f)),
                             static_cast<_Float16>(fminf(fmaxf(y, -65504.f), 65504.f))});
        };
        auto rnd_f = [](float x) -> float {
            return static_cast<float>(static_cast<_Float16>(fminf(fmaxf(x, -65504.f), 65504.f)));
        };

        if constexpr (!ALREADY_PUSHED) {
#pragma unroll
            for (int j = 0; j < 9; ++j) {
                const int c = tid + j * 256;
                o_loc[j] = o_row[c];
                sh.pa.p2p.f32[c] = o_loc[j];
            }
            if (tid == 0) {
                sh.pa.sh_s = __hip_atomic_load(seq_d, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            }
            tp2_lds_barrier();
            const uint32_t s = sh.pa.sh_s;
            s_wait = s;
            const int slot = (int) (s & 3u);
            if constexpr (USE_FP16) {
                uint16_t* __restrict__ pdst16 =
                    reinterpret_cast<uint16_t*>(peer_slots.slots[slot]) + (size_t) r * kWidth;
                for (int i = tid; i < 288; i += 256) {
                    const float4 v0 = reinterpret_cast<const float4*>(sh.pa.p2p.f32)[2 * i + 0];
                    const float4 v1 = reinterpret_cast<const float4*>(sh.pa.p2p.f32)[2 * i + 1];
                    reinterpret_cast<uint4*>(pdst16)[i] =
                        make_uint4(pk2(v0.x, v0.y), pk2(v0.z, v0.w), pk2(v1.x, v1.y), pk2(v1.z, v1.w));
                }
            } else {
                float* __restrict__ pdst = peer_slots.slots[slot] + (size_t) r * kWidth;
                for (int i = tid; i < 576; i += 256) {
                    reinterpret_cast<float4*>(pdst)[i] = reinterpret_cast<const float4*>(sh.pa.p2p.f32)[i];
                }
            }
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
            asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
            __threadfence();
#endif
            tp2_lds_barrier();
            if (tid == 0) {
                const uint32_t done = __hip_atomic_fetch_add(done_d, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                if (done == (uint32_t) (rows - 1)) {
                    __hip_atomic_store(done_d, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    __hip_atomic_store(seq_d, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    sys_wb_fence(sys_wb);
                    if (!skip_ack) {
                        if constexpr (USE_FP16) {
                            const uint16_t* __restrict__ pdst16_last =
                                reinterpret_cast<const uint16_t*>(peer_slots.slots[slot]) + (size_t) (rows - 1) * kWidth;
                            const uint32_t ack = __hip_atomic_load(
                                reinterpret_cast<const uint32_t*>(pdst16_last + kWidth - 2),
                                __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                            asm volatile("" : : "r"(ack) : "memory");
                        } else {
                            const float* __restrict__ pdst_last = peer_slots.slots[slot] + (size_t) (rows - 1) * kWidth;
                            const uint32_t ack = __hip_atomic_load(
                                reinterpret_cast<const uint32_t*>(pdst_last + kWidth - 1),
                                __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                            asm volatile("" : : "r"(ack) : "memory");
                        }
                    }
                    __hip_atomic_store(peer_flag_base, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
        } else {
            if (tid == 0) {
                s_wait = __hip_atomic_load(seq_d, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                sh.pa.sh_s = s_wait;
            }
#pragma unroll
            for (int j = 0; j < 9; ++j) o_loc[j] = o_row[tid + j * 256];
        }

        // Overlap query + blocks[0..nb-1] mix pass-1 reductions during PCIe RTT!
        float qv[9];
#pragma unroll
        for (int j = 0; j < 9; ++j) qv[j] = a.query[tid + j * 256];
        const int nb = a.n_blocks + (a.boundary ? 1 : 0);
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

        if (tid == 0) {
            while (__hip_atomic_load(my_flag_base, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < s_wait) {
                tp2_spin_backoff();
            }
        }
        __syncthreads();

        const int slot = (int) (sh.pa.sh_s & 3u);
        const int pr = a.pos[r];
        const int r_loc = BATCH_RING ? (int) br.row_in_slot[r] : r;
        float* const ring_r = BATCH_RING ? br.ring[r] : a.ring;
        const int n_tap = (r_loc < kConv) ? (r_loc + 1) : kConv;
        const int r_base = r - n_tap + 1;
        const float inv_norm = rsqrtf((float) kConv + 1.f);
        const int ring_slot = pr % kConvRing;
        const float* const hrow = a.boundary ? nullptr : (a.hid + (size_t) r * kWidth);
        float res[9];

        if constexpr (USE_FP16) {
            const uint16_t* __restrict__ msrc16 = reinterpret_cast<const uint16_t*>(my_slots.slots[slot]);
            const int total_u4 = n_tap * 288;
            const uint4* __restrict__ src_u4 = reinterpret_cast<const uint4*>(msrc16 + (size_t) r_base * kWidth);
            uint4* __restrict__ dst_u4 = reinterpret_cast<uint4*>(sh.pa.p2p.f16[0]);
            for (int i = tid; i < total_u4; i += 256) dst_u4[i] = src_u4[i];
            tp2_lds_barrier();

            const float* tap_ptr[kConv];
#pragma unroll
            for (int k = 1; k < kConv; ++k) {
                if (r_loc - k >= 0) {
                    tap_ptr[k] = a.o + (size_t) (r - k) * kWidth;
                } else {
                    const int pk = pr - k;
                    tap_ptr[k] = (pk >= 0) ? (ring_r + (size_t) (pk % kConvRing) * kWidth) : nullptr;
                }
            }
#pragma clang loop unroll(disable)
            for (int j = 0; j < 9; ++j) {
                const int c = tid + j * 256;
                const float4 tp = *reinterpret_cast<const float4*>(a.taps + (size_t) c * kConv);
                const float x0 =
                    rnd_f(o_loc[j]) + static_cast<float>(__builtin_bit_cast(_Float16, sh.pa.p2p.f16[n_tap - 1][c]));
                float acc = fmaf(tp.w, x0, 0.f);
#pragma unroll
                for (int k = 1; k < kConv; ++k) {
                    float xk = tap_ptr[k] ? tap_ptr[k][c] : 0.f;
                    if (k < n_tap) {
                        xk = rnd_f(xk) +
                             static_cast<float>(__builtin_bit_cast(_Float16, sh.pa.p2p.f16[n_tap - 1 - k][c]));
                    }
                    const float tk = (k == 1) ? tp.z : (k == 2) ? tp.y : tp.x;
                    acc = fmaf(tk, xk, acc);
                }
                const float conv = __fmul_rn(acc + x0, inv_norm);
                const float rv = a.boundary ? conv : conv + hrow[c];
                res[j] = rv;
                a.resid[(size_t) r * kWidth + c] = rv;
                ring_r[(size_t) ring_slot * kWidth + c] = x0;
                part[2 * nb] = fmaf(rv, rv, part[2 * nb]);
                part[2 * nb + 1] = fmaf(qv[j], rv, part[2 * nb + 1]);
            }
        } else {
            const float* __restrict__ msrc32 = my_slots.slots[slot];
            float acc[9];
#pragma unroll
            for (int j = 0; j < 9; ++j) acc[j] = 0.f;
#pragma unroll
            for (int k = 0; k < kConv; ++k) {
                if (k < n_tap) {
                    const float* prow = msrc32 + (size_t) (r - k) * kWidth;
                    for (int i = tid; i < 576; i += 256) {
                        reinterpret_cast<float4*>(sh.pa.p2p.f32)[i] = reinterpret_cast<const float4*>(prow)[i];
                    }
                    tp2_lds_barrier();
                    const float* lsrc = (k == 0) ? nullptr : (a.o + (size_t) (r - k) * kWidth);
#pragma unroll
                    for (int j = 0; j < 9; ++j) {
                        const int c = tid + j * 256;
                        const float xk = ((k == 0) ? o_loc[j] : lsrc[c]) + sh.pa.p2p.f32[c];
                        if (k == 0) o_loc[j] = xk;
                        acc[j] = fmaf(a.taps[(size_t) c * kConv + (kConv - 1 - k)], xk, acc[j]);
                    }
                    if (k + 1 < n_tap) tp2_lds_barrier();
                } else {
                    const int pk = pr - k;
                    if (pk >= 0) {
                        const float* rp = ring_r + (size_t) (pk % kConvRing) * kWidth;
#pragma unroll
                        for (int j = 0; j < 9; ++j) {
                            const int c = tid + j * 256;
                            acc[j] = fmaf(a.taps[(size_t) c * kConv + (kConv - 1 - k)], rp[c], acc[j]);
                        }
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 9; ++j) {
                const int c = tid + j * 256;
                const float x0 = o_loc[j];
                const float conv = __fmul_rn(acc[j] + x0, inv_norm);
                const float rv = a.boundary ? conv : conv + hrow[c];
                res[j] = rv;
                a.resid[(size_t) r * kWidth + c] = rv;
                ring_r[(size_t) ring_slot * kWidth + c] = x0;
                part[2 * nb] = fmaf(rv, rv, part[2 * nb]);
                part[2 * nb + 1] = fmaf(qv[j], rv, part[2 * nb + 1]);
            }
        }

        post_attn_mix_norm_256_hip(a, r, nb, tid, res, part, sh.pa.red);
        router_wait_store_and_barrier();
        if (tid == 0) {
            __hip_atomic_fetch_add(rf.done_cnt + 1, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
        router_load_weights_256(rf.gate, e0, tid, w0, w1);
        if (rows > 1) {
            if (tid == 0) {
                while (__hip_atomic_load(rf.done_cnt + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < rows) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
                    asm volatile("s_sleep 1" ::: "memory");
#endif
                }
            }
        }
        tp2_lds_barrier();
    }

    router_ep_stage_256_hip<RMAX, true, true>(a.norm_out, w0, w1, rf, rows, bias_pct, e0, tid, sh.rtr);
}

template <int TAG, typename KernelFn>
int64_t hip_tp2_pa_router_resident_cached(KernelFn fn) {
    static int64_t res_by_dev[16] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return 0;
    if (res_by_dev[dev] == 0) {
        int mps = 0, max_blks = 0;
        if (hipDeviceGetAttribute(&mps, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && mps > 0 &&
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, fn, 256, 0) == hipSuccess && max_blks > 0) {
            res_by_dev[dev] = (int64_t) max_blks * (int64_t) mps;
        } else {
            res_by_dev[dev] = -1;
        }
    }
    return res_by_dev[dev];
}

template <bool BATCH_RING>
void launch_post_attn_mrow_impl(const PostAttn& pa, const BatchRingDescHip& br, int rows, hipStream_t st, void* stream,
                                P2pSlots ps, P2pSlots ms, uint32_t* seq_d, uint32_t* done_d,
                                uint32_t* peer_flag_base, uint32_t* my_flag_base, bool decode_fp16,
                                bool already_pushed, const RouterFuseArgs* router) {
    const bool sys_wb = tp2_sys_wb_enabled();
    const bool skip_ack = tp2_skip_ack();
    const bool want_router = (router != nullptr) && !pa.mix_out && pa.norm_out && router->gate && router->done_cnt &&
                             router->k > 0 && router->k <= 16;
    RouterFuseArgs rf{};
    if (want_router) {
        rf = *router;
        resolve_router_moe_params(rf);
        const int bpct = (rf.bias_pct >= 50 && rf.bias_pct <= 200) ? rf.bias_pct : ep2_bias_pct();
        auto try_launch = [&](auto rmax_tag, auto fp16_tag, auto ap_tag) -> bool {
            constexpr int kR = decltype(rmax_tag)::value;
            constexpr bool kF16 = decltype(fp16_tag)::value;
            constexpr bool kAP = decltype(ap_tag)::value;
            constexpr int kTag = (kR << 3) | ((int) kF16 << 2) | ((int) kAP << 1) | (int) BATCH_RING;
            auto fn = tp2_allreduce_post_attn_mrow_router_kernel<kR, kF16, kAP, BATCH_RING>;
            if (hip_tp2_pa_router_resident_cached<kTag>(fn) < 64) return false;
            hipLaunchKernelGGL(fn, dim3(64), dim3(256), 0, st, pa, rf, rows, bpct, ps, ms, seq_d, done_d,
                               peer_flag_base, my_flag_base, skip_ack, sys_wb, br);
            ck(hipGetLastError(), BATCH_RING ? "tp2_allreduce_post_attn_batch_router"
                                             : "tp2_allreduce_post_attn_mrow_router");
            return true;
        };
        auto dispatch_ap = [&](auto rmax_tag, auto fp16_tag) -> bool {
            if (already_pushed) return try_launch(rmax_tag, fp16_tag, std::true_type{});
            return try_launch(rmax_tag, fp16_tag, std::false_type{});
        };
        auto dispatch_fp16 = [&](auto rmax_tag) -> bool {
            if (decode_fp16) return dispatch_ap(rmax_tag, std::true_type{});
            return dispatch_ap(rmax_tag, std::false_type{});
        };
        const bool launched =
            (rows <= 4) ? dispatch_fp16(std::integral_constant<int, 4>{})
                        : (rows <= 8) ? dispatch_fp16(std::integral_constant<int, 8>{})
                                      : dispatch_fp16(std::integral_constant<int, kDecodeRows>{});
        if (launched) return;
    }
    auto launch_no_router = [&](auto fp16_tag, auto ap_tag) {
        constexpr bool kF16 = decltype(fp16_tag)::value;
        constexpr bool kAP = decltype(ap_tag)::value;
        hipLaunchKernelGGL((tp2_allreduce_post_attn_mrow_kernel<kF16, kAP, BATCH_RING>), dim3((unsigned) rows),
                           dim3(kThreads), 0, st, pa, rows, ps, ms, seq_d, done_d, peer_flag_base, my_flag_base,
                           skip_ack, sys_wb, br);
    };
    if (decode_fp16) {
        if (already_pushed) launch_no_router(std::true_type{}, std::true_type{});
        else launch_no_router(std::true_type{}, std::false_type{});
    } else {
        if (already_pushed) launch_no_router(std::false_type{}, std::true_type{});
        else launch_no_router(std::false_type{}, std::false_type{});
    }
    ck(hipGetLastError(), BATCH_RING ? "tp2_allreduce_post_attn_batch" : "tp2_allreduce_post_attn_mrow");
    if (want_router) {
        router_moe_plan_ep2_balanced(pa.norm_out, rf.gate, rf.bias, rows, rf.k, 128,
                                     rf.weight_scale, rf.blobs, rf.rank, rf.logits, rf.ids,
                                     rf.rw, rf.ptr, rf.start, rf.n_groups, rf.dst,
                                     rf.tok, rf.owner_mask, rf.done_cnt, stream, rf.tally,
                                     rf.rec_blobs, rf.rec_n, rf.moe_tail_tau,
                                     rf.moe_tail_rank, rf.moe_singleton_tau);
    }
}

}  // namespace

void* tp2_alloc_uncached(size_t bytes) {
    void* p = nullptr;
    if (hipExtMallocWithFlags(&p, bytes ? bytes : 16, hipDeviceMallocUncached) != hipSuccess) return nullptr;
    return p;
}

void tp2_free_dev(void* p) {
    if (p) (void) hipFree(p);
}

Tp2Comm::~Tp2Comm() { close(); }

bool Tp2Comm::init(int dev0, int dev1, int max_decode_floats, int max_prefill_floats, std::string& err) {
    close();
    RestoreDev restore;
    dev[0] = dev0;
    dev[1] = dev1;

    int c01 = 0, c10 = 0;
    if (hipDeviceCanAccessPeer(&c01, dev0, dev1) != hipSuccess || hipDeviceCanAccessPeer(&c10, dev1, dev0) != hipSuccess || !c01 || !c10) {
        err = "dual-GPU TP2 requires bidirectional peer access";
        close();
        return false;
    }
    for (int r = 0; r < 2; ++r) {
        if (hipSetDevice(dev[r]) != hipSuccess) return fail_err(hipGetLastError(), "setDevice", err);
        const hipError_t e = hipDeviceEnablePeerAccess(dev[1 - r], 0);
        if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) {
            close();
            return fail_err(e, "enablePeerAccess", err);
        }
        (void) hipGetLastError();
    }

    const size_t dec_bytes = (size_t) max_decode_floats * sizeof(float);
    const size_t flag_bytes = (size_t) kTp2Blocks * 16 * sizeof(uint32_t);
    const size_t pa1_bytes = std::max<size_t>((size_t) kDecodeRows * kWidth * sizeof(float), dec_bytes);
    const size_t pa1_flag_bytes = (size_t) kDecodeRows * 16 * sizeof(uint32_t);
    const size_t pf32_bytes = (size_t) max_prefill_floats * sizeof(float);
    const size_t pf16_bytes = (size_t) max_prefill_floats * sizeof(uint16_t);
    const size_t pq8_n = (size_t) ((max_prefill_floats + 31) / 32) * 32;
    const size_t pd8_bytes = (pq8_n / 32) * sizeof(uint16_t);

    for (int r = 0; r < 2; ++r) {
        if (hipSetDevice(dev[r]) != hipSuccess) {
            const hipError_t e = hipGetLastError();
            close();
            return fail_err(e, "setDevice", err);
        }
        for (int s = 0; s < 4; ++s) {
            if (hipExtMallocWithFlags(reinterpret_cast<void**>(&peer_in[r][s]), dec_bytes, hipDeviceMallocUncached) != hipSuccess ||
                hipMemset(peer_in[r][s], 0, dec_bytes) != hipSuccess ||
                hipExtMallocWithFlags(reinterpret_cast<void**>(&pa1_in[r][s]), pa1_bytes, hipDeviceMallocUncached) != hipSuccess ||
                hipMemset(pa1_in[r][s], 0, pa1_bytes) != hipSuccess ||
                hipExtMallocWithFlags(reinterpret_cast<void**>(&moe_in[r][s]), pa1_bytes, hipDeviceMallocUncached) != hipSuccess ||
                hipMemset(moe_in[r][s], 0, pa1_bytes) != hipSuccess ||
                hipExtMallocWithFlags(reinterpret_cast<void**>(&moe_loc[r][s]), pa1_bytes, hipDeviceMallocUncached) != hipSuccess ||
                hipMemset(moe_loc[r][s], 0, pa1_bytes) != hipSuccess) {
                const hipError_t e = hipGetLastError();
                close();
                return fail_err(e, "uncached peer_in", err);
            }
        }
        if (hipExtMallocWithFlags(reinterpret_cast<void**>(&flag[r]), flag_bytes, hipDeviceMallocUncached) != hipSuccess ||
            hipMemset(flag[r], 0, flag_bytes) != hipSuccess ||
            hipExtMallocWithFlags(reinterpret_cast<void**>(&pa1_flag[r]), pa1_flag_bytes, hipDeviceMallocUncached) != hipSuccess ||
            hipMemset(pa1_flag[r], 0, pa1_flag_bytes) != hipSuccess ||
            hipExtMallocWithFlags(reinterpret_cast<void**>(&moe_flag[r]), 64, hipDeviceMallocUncached) != hipSuccess ||
            hipMemset(moe_flag[r], 0, 64) != hipSuccess) {
            const hipError_t e = hipGetLastError();
            close();
            return fail_err(e, "uncached flag", err);
        }
        if (r == 0) {
            if (hipExtMallocWithFlags(reinterpret_cast<void**>(&head_flag), 64, hipDeviceMallocUncached) != hipSuccess ||
                hipMemset(head_flag, 0, 64) != hipSuccess) {
                const hipError_t e = hipGetLastError();
                close();
                return fail_err(e, "uncached head_flag", err);
            }
        }
        if (hipMalloc(&seq_d[r], kTp2Blocks * sizeof(uint32_t)) != hipSuccess ||
            hipMalloc(&pa1_seq_d[r], 16) != hipSuccess || hipMalloc(&moe_seq_d[r], 16) != hipSuccess ||
            hipMalloc(&head_seq_d[r], 4) != hipSuccess ||
            hipMemset(seq_d[r], 0, kTp2Blocks * sizeof(uint32_t)) != hipSuccess ||
            hipMemset(pa1_seq_d[r], 0, 16) != hipSuccess || hipMemset(moe_seq_d[r], 0, 16) != hipSuccess ||
            hipMemset(head_seq_d[r], 0, 4) != hipSuccess) {
            const hipError_t e = hipGetLastError();
            close();
            return fail_err(e, "seq counters", err);
        }
        hipStream_t pst = nullptr;
        if (hipStreamCreateWithFlags(&pst, hipStreamNonBlocking) != hipSuccess) {
            const hipError_t e = hipGetLastError();
            close();
            return fail_err(e, "p2p_stream", err);
        }
        p2p_stream[r] = pst;
        for (int slot = 0; slot < 2; ++slot) {
            if (hipMalloc(&prefill_recv[r][slot], pf32_bytes) != hipSuccess ||
                hipMalloc(&prefill_s16[r][slot], pf16_bytes) != hipSuccess ||
                hipMalloc(&prefill_r16[r][slot], pf16_bytes) != hipSuccess ||
                hipMalloc(&prefill_sq8[r][slot], pq8_n) != hipSuccess ||
                hipMalloc(&prefill_rq8[r][slot], pq8_n) != hipSuccess ||
                hipMalloc(&prefill_sd8[r][slot], pd8_bytes) != hipSuccess ||
                hipMalloc(&prefill_rd8[r][slot], pd8_bytes) != hipSuccess) {
                const hipError_t e = hipGetLastError();
                close();
                return fail_err(e, "prefill scratch", err);
            }
            hipEvent_t ev = nullptr;
            if (hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess) {
                const hipError_t e = hipGetLastError();
                close();
                return fail_err(e, "ev_done", err);
            }
            ev_done[r][slot] = ev;
            hipEvent_t evc = nullptr;
            if (hipEventCreateWithFlags(&evc, hipEventDisableTiming) != hipSuccess) {
                const hipError_t e = hipGetLastError();
                close();
                return fail_err(e, "ev_copy", err);
            }
            ev_copy[r][slot] = evc;
            hipEvent_t evr = nullptr;
            if (hipEventCreateWithFlags(&evr, hipEventDisableTiming) != hipSuccess) {
                const hipError_t e = hipGetLastError();
                close();
                return fail_err(e, "ev_ready", err);
            }
            ev_ready[r][slot] = evr;
            for (int b = 0; b < kP2pBands; ++b) {
                hipEvent_t evb = nullptr;
                if (hipEventCreateWithFlags(&evb, hipEventDisableTiming) != hipSuccess) {
                    const hipError_t e = hipGetLastError();
                    close();
                    return fail_err(e, "ev_band", err);
                }
                ev_band[r][slot][b] = evb;
            }
        }
        if (hipDeviceSynchronize() != hipSuccess) {
            const hipError_t e = hipGetLastError();
            close();
            return fail_err(e, "sync", err);
        }
    }
    prefill_seq = 0;
    ev_done_armed[0] = ev_done_armed[1] = false;
    if (const char* e = std::getenv("BASALT_TP2_DECODE_FP16")) {
        decode_fp16 = !(e[0] == '0' && e[1] == '\0');
    } else {
        decode_fp16 = true;
    }
    if (const char* e = std::getenv("BASALT_TP2_MOE_MROW")) {
        moe_mrow = !(e[0] == '0' && e[1] == '\0');
    } else {
        moe_mrow = true;
    }
    if (const char* e = std::getenv("BASALT_TP2_PREFILL_PIPE")) {
        prefill_pipe = !(e[0] == '0' && e[1] == '\0');
    } else {
        prefill_pipe = false;
    }
    ok = true;
    return true;
}

void Tp2Comm::close() {
    RestoreDev restore;
    for (int r = 0; r < 2; ++r) {
        if (dev[r] >= 0 && hipSetDevice(dev[r]) == hipSuccess) {
            for (int s = 0; s < 4; ++s) {
                if (peer_in[r][s]) (void) hipFree(peer_in[r][s]);
                peer_in[r][s] = nullptr;
                if (pa1_in[r][s]) (void) hipFree(pa1_in[r][s]);
                pa1_in[r][s] = nullptr;
                if (moe_in[r][s]) (void) hipFree(moe_in[r][s]);
                moe_in[r][s] = nullptr;
                if (moe_loc[r][s]) (void) hipFree(moe_loc[r][s]);
                moe_loc[r][s] = nullptr;
            }
            if (flag[r]) (void) hipFree(flag[r]);
            if (pa1_flag[r]) (void) hipFree(pa1_flag[r]);
            pa1_flag[r] = nullptr;
            if (moe_flag[r]) (void) hipFree(moe_flag[r]);
            moe_flag[r] = nullptr;
            if (r == 0 && head_flag) (void) hipFree(head_flag);
            if (seq_d[r]) (void) hipFree(seq_d[r]);
            if (pa1_seq_d[r]) (void) hipFree(pa1_seq_d[r]);
            if (moe_seq_d[r]) (void) hipFree(moe_seq_d[r]);
            if (head_seq_d[r]) (void) hipFree(head_seq_d[r]);
            seq_d[r] = pa1_seq_d[r] = moe_seq_d[r] = head_seq_d[r] = nullptr;
            if (p2p_stream[r]) (void) hipStreamDestroy(static_cast<hipStream_t>(p2p_stream[r]));
            p2p_stream[r] = nullptr;
            for (int slot = 0; slot < 2; ++slot) {
                if (prefill_recv[r][slot]) (void) hipFree(prefill_recv[r][slot]);
                if (prefill_s16[r][slot]) (void) hipFree(prefill_s16[r][slot]);
                if (prefill_r16[r][slot]) (void) hipFree(prefill_r16[r][slot]);
                if (prefill_sq8[r][slot]) (void) hipFree(prefill_sq8[r][slot]);
                if (prefill_rq8[r][slot]) (void) hipFree(prefill_rq8[r][slot]);
                if (prefill_sd8[r][slot]) (void) hipFree(prefill_sd8[r][slot]);
                if (prefill_rd8[r][slot]) (void) hipFree(prefill_rd8[r][slot]);
                prefill_recv[r][slot] = nullptr;
                prefill_s16[r][slot] = prefill_r16[r][slot] = nullptr;
                prefill_sq8[r][slot] = prefill_rq8[r][slot] = nullptr;
                prefill_sd8[r][slot] = prefill_rd8[r][slot] = nullptr;
                if (ev_done[r][slot]) (void) hipEventDestroy(static_cast<hipEvent_t>(ev_done[r][slot]));
                ev_done[r][slot] = nullptr;
                if (ev_copy[r][slot]) (void) hipEventDestroy(static_cast<hipEvent_t>(ev_copy[r][slot]));
                ev_copy[r][slot] = nullptr;
                if (ev_ready[r][slot]) (void) hipEventDestroy(static_cast<hipEvent_t>(ev_ready[r][slot]));
                ev_ready[r][slot] = nullptr;
                for (int b = 0; b < kP2pBands; ++b) {
                    if (ev_band[r][slot][b]) (void) hipEventDestroy(static_cast<hipEvent_t>(ev_band[r][slot][b]));
                    ev_band[r][slot][b] = nullptr;
                }
            }
        }
        dev[r] = -1;
    }
    flag[0] = flag[1] = head_flag = nullptr;
    ev_done_armed[0] = ev_done_armed[1] = false;
    prefill_seq = 0;
    ok = false;
}

void Tp2Comm::allreduce_decode(int rank, const float* src, float* dst, int n_floats, void* stream) {
    if (n_floats <= 0) return;
    P2pSlots ps, ms;
    const int peer = 1 - rank;
    for (int s = 0; s < 4; ++s) {
        ps.slots[s] = peer_in[peer][s];
        ms.slots[s] = peer_in[rank][s];
    }
    const bool sys_wb = tp2_sys_wb_enabled();
    const bool skip_ack = tp2_skip_ack();
    if (decode_fp16 && n_floats > kWidth) {
        hipLaunchKernelGGL(tp2_allreduce_push9_fp16_kernel, dim3(kDecodeArBlocks), dim3(256), 0,
                           static_cast<hipStream_t>(stream), src, dst, ps, ms, seq_d[rank], flag[peer], flag[rank],
                           n_floats, skip_ack, sys_wb);
        ck(hipGetLastError(), "tp2_allreduce_push9_fp16");
    } else {
        hipLaunchKernelGGL(tp2_allreduce_push9_kernel, dim3(kDecodeArBlocks), dim3(256), 0,
                           static_cast<hipStream_t>(stream), src, dst, ps, ms, seq_d[rank], flag[peer], flag[rank],
                           n_floats, skip_ack, sys_wb);
        ck(hipGetLastError(), "tp2_allreduce_push9");
    }
}

Tp2Comm::DirectPushTargets Tp2Comm::direct_push_targets(int rank, int rows) const {
    DirectPushTargets t;
    const int peer = 1 - rank;
    const int r = rows > 0 ? rows : 1;
    const bool use_fp16 = decode_fp16 && r > 1;
    for (int s = 0; s < 4; ++s) {
        t.peer_pa1_in[s] = pa1_in[peer][s];
        if (pa1_in[peer][s]) {
            if (use_fp16) {
                t.peer_tail[s] = reinterpret_cast<const uint32_t*>(
                    reinterpret_cast<const uint16_t*>(pa1_in[peer][s]) + (size_t) r * kWidth - 2);
            } else {
                t.peer_tail[s] = reinterpret_cast<const uint32_t*>(pa1_in[peer][s] + (size_t) r * kWidth - 1);
            }
        }
    }
    t.pa1_seq_d = pa1_seq_d[rank];
    t.pa1_done_d = pa1_seq_d[rank] ? (pa1_seq_d[rank] + 1) : nullptr;
    t.peer_pa1_flag = pa1_flag[peer];
    t.decode_fp16 = decode_fp16;
    return t;
}

void Tp2Comm::allreduce_post_attn_1row(int rank, const PostAttn& pa, void* stream, bool already_pushed,
                                       const RouterFuseArgs* router) {
    if (pa.n_blocks + (pa.boundary ? 1 : 0) + 1 > kMaxMix)
        throw std::runtime_error("inkling2 tp2_comm allreduce_post_attn_1row: blocks");
    P2pSlots ps, ms;
    const int peer = 1 - rank;
    for (int s = 0; s < 4; ++s) {
        ps.slots[s] = pa1_in[peer][s];
        ms.slots[s] = pa1_in[rank][s];
    }
    hipStream_t st = static_cast<hipStream_t>(stream);
    const bool sys_wb = tp2_sys_wb_enabled();
    const bool skip_ack = tp2_skip_ack();
    const bool want_router = (router != nullptr) && !pa.mix_out && pa.norm_out && router->gate && router->done_cnt &&
                             router->k > 0 && router->k <= 16;
    RouterFuseArgs rf{};
    if (want_router) {
        rf = *router;
        resolve_router_moe_params(rf);
        const int64_t resident =
            already_pushed ? hip_tp2_pa_router_resident_cached<1001>(tp2_allreduce_post_attn_1row_router_kernel<true>)
                           : hip_tp2_pa_router_resident_cached<1000>(tp2_allreduce_post_attn_1row_router_kernel<false>);
        if (resident >= 64) {
            const int bpct =
                (rf.bias_pct >= 50 && rf.bias_pct <= 200) ? rf.bias_pct : ep2_bias_pct();
            if (already_pushed) {
                hipLaunchKernelGGL((tp2_allreduce_post_attn_1row_router_kernel<true>), dim3(64), dim3(256), 0, st, pa,
                                   rf, bpct, ps, ms, pa1_seq_d[rank], pa1_flag[peer], pa1_flag[rank], skip_ack, sys_wb);
            } else {
                hipLaunchKernelGGL((tp2_allreduce_post_attn_1row_router_kernel<false>), dim3(64), dim3(256), 0, st, pa,
                                   rf, bpct, ps, ms, pa1_seq_d[rank], pa1_flag[peer], pa1_flag[rank], skip_ack, sys_wb);
            }
            ck(hipGetLastError(), "tp2_allreduce_post_attn_1row_router");
            return;
        }
    }
    if (already_pushed) {
        hipLaunchKernelGGL((tp2_allreduce_post_attn_1row_kernel<true>), dim3(1), dim3(kThreads), 0, st, pa, ps, ms,
                           pa1_seq_d[rank], pa1_flag[peer], pa1_flag[rank], skip_ack, sys_wb);
    } else {
        hipLaunchKernelGGL((tp2_allreduce_post_attn_1row_kernel<false>), dim3(1), dim3(kThreads), 0, st, pa, ps, ms,
                           pa1_seq_d[rank], pa1_flag[peer], pa1_flag[rank], skip_ack, sys_wb);
    }
    ck(hipGetLastError(), "tp2_allreduce_post_attn_1row");
    if (want_router) {
        router_moe_plan_ep2_balanced(pa.norm_out, rf.gate, rf.bias, 1, rf.k, 128, rf.weight_scale,
                                     rf.blobs, rf.rank, rf.logits, rf.ids, rf.rw, rf.ptr,
                                     rf.start, rf.n_groups, rf.dst, rf.tok, rf.owner_mask,
                                     rf.done_cnt, stream, rf.tally, rf.rec_blobs, rf.rec_n,
                                     rf.moe_tail_tau, rf.moe_tail_rank, rf.moe_singleton_tau);
    }
}

void Tp2Comm::allreduce_post_attn_mrow(int rank, const PostAttn& pa, int rows, void* stream, bool already_pushed,
                                       const RouterFuseArgs* router) {
    if (rows <= 0) return;
    if (rows == 1) {
        allreduce_post_attn_1row(rank, pa, stream, already_pushed, router);
        return;
    }
    if (rows > kDecodeRows)
        throw std::runtime_error("inkling2 tp2_comm allreduce_post_attn_mrow: rows > kDecodeRows");
    if (pa.n_blocks + (pa.boundary ? 1 : 0) + 1 > kMaxMix)
        throw std::runtime_error("inkling2 tp2_comm allreduce_post_attn_mrow: blocks");
    P2pSlots ps, ms;
    const int peer = 1 - rank;
    for (int s = 0; s < 4; ++s) {
        ps.slots[s] = pa1_in[peer][s];
        ms.slots[s] = pa1_in[rank][s];
    }
    const BatchRingDescHip unused_br{};
    launch_post_attn_mrow_impl<false>(pa, unused_br, rows, static_cast<hipStream_t>(stream), stream, ps, ms,
                                      pa1_seq_d[rank], pa1_seq_d[rank] + 1, pa1_flag[peer], pa1_flag[rank],
                                      decode_fp16, already_pushed, router);
}

void Tp2Comm::allreduce_post_attn_batch(int rank, const PostAttn& pa, const BatchRingDesc& br, int rows, void* stream,
                                        bool already_pushed, const RouterFuseArgs* router) {
    if (rows <= 0) return;
    if (rows == 1) {
        PostAttn pa1 = pa;
        pa1.ring = br.ring[0];
        allreduce_post_attn_1row(rank, pa1, stream, already_pushed, router);
        return;
    }
    if (rows > kDecodeRows)
        throw std::runtime_error("inkling2 tp2_comm allreduce_post_attn_batch: rows > kDecodeRows");
    if (pa.n_blocks + (pa.boundary ? 1 : 0) + 1 > kMaxMix)
        throw std::runtime_error("inkling2 tp2_comm allreduce_post_attn_batch: blocks");
    BatchRingDescHip br_hip{};
    for (int r = 0; r < rows; ++r) {
        br_hip.ring[r] = br.ring[r];
        br_hip.row_in_slot[r] = (uint32_t) br.row_in_slot[r];
    }
    P2pSlots ps, ms;
    const int peer = 1 - rank;
    for (int s = 0; s < 4; ++s) {
        ps.slots[s] = pa1_in[peer][s];
        ms.slots[s] = pa1_in[rank][s];
    }
    launch_post_attn_mrow_impl<true>(pa, br_hip, rows, static_cast<hipStream_t>(stream), stream, ps, ms,
                                     pa1_seq_d[rank], pa1_seq_d[rank] + 1, pa1_flag[peer], pa1_flag[rank],
                                     decode_fp16, already_pushed, router);
}

void Tp2Comm::allreduce_moe_postconv_decode(int rank, const float* ex_rows, const float* rw, const int32_t* ids,
                                            int rows, int k, const int32_t* pos, const float* taps, float* ring,
                                            const float* resid, float* out, float* tap, void* stream,
                                            const uint32_t* owner_mask) {
    if (rows <= 0) return;
    if (rows > kDecodeRows)
        throw std::runtime_error("inkling2 tp2_comm allreduce_moe_postconv_decode: rows > kDecodeRows");
    const int peer = 1 - rank;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const bool skip_ack = tp2_skip_ack();
    const bool sys_wb = tp2_sys_wb_enabled();
    if ((rows > 1 && moe_mrow) || rows > 8) {
        P2pSlots ps, ms, ls;
        for (int s = 0; s < 4; ++s) {
            ps.slots[s] = moe_in[peer][s];
            ms.slots[s] = moe_in[rank][s];
            ls.slots[s] = moe_loc[rank][s];
        }
        if (decode_fp16) {
            hipLaunchKernelGGL((tp2_allreduce_moe_postconv_mrow_kernel<true>), dim3((unsigned) rows), dim3(kThreads), 0,
                               st, ex_rows, rw, ids, rows, k, rank, ps, ms, ls, moe_seq_d[rank], moe_seq_d[rank] + 1,
                               moe_flag[peer], moe_flag[rank], pos, taps, ring, resid, out, tap, owner_mask, skip_ack,
                               sys_wb);
        } else {
            hipLaunchKernelGGL((tp2_allreduce_moe_postconv_mrow_kernel<false>), dim3((unsigned) rows), dim3(kThreads), 0,
                               st, ex_rows, rw, ids, rows, k, rank, ps, ms, ls, moe_seq_d[rank], moe_seq_d[rank] + 1,
                               moe_flag[peer], moe_flag[rank], pos, taps, ring, resid, out, tap, owner_mask, skip_ack,
                               sys_wb);
        }
        ck(hipGetLastError(), "tp2_allreduce_moe_postconv_mrow");
        return;
    }
    P2pSlots ps, ms;
    for (int s = 0; s < 4; ++s) {
        ps.slots[s] = peer_in[peer][s];
        ms.slots[s] = peer_in[rank][s];
    }
    const bool aligned =
        (kWidth % 4 == 0) &&
        ((((uintptr_t) ex_rows | (uintptr_t) taps | (uintptr_t) ring | (uintptr_t) resid | (uintptr_t) out | (uintptr_t) tap) & 15u) == 0u);
    const bool use_fp16 = decode_fp16 && rows > 1;
    if (use_fp16) {
        if (aligned) {
            hipLaunchKernelGGL((tp2_allreduce_moe_postconv_vec_kernel<true, true>), dim3(kDecodeArBlocks), dim3(288), 0, st,
                               ex_rows, rw, ids, rows, k, rank, ps, ms, seq_d[rank], flag[peer], flag[rank], pos, taps,
                               ring, resid, out, tap, owner_mask, skip_ack, sys_wb);
        } else {
            hipLaunchKernelGGL((tp2_allreduce_moe_postconv_vec_kernel<true, false>), dim3(kDecodeArBlocks), dim3(288), 0, st,
                               ex_rows, rw, ids, rows, k, rank, ps, ms, seq_d[rank], flag[peer], flag[rank], pos, taps,
                               ring, resid, out, tap, owner_mask, skip_ack, sys_wb);
        }
    } else {
        if (aligned) {
            hipLaunchKernelGGL((tp2_allreduce_moe_postconv_vec_kernel<false, true>), dim3(kDecodeArBlocks), dim3(288), 0, st,
                               ex_rows, rw, ids, rows, k, rank, ps, ms, seq_d[rank], flag[peer], flag[rank], pos, taps,
                               ring, resid, out, tap, owner_mask, skip_ack, sys_wb);
        } else {
            hipLaunchKernelGGL((tp2_allreduce_moe_postconv_vec_kernel<false, false>), dim3(kDecodeArBlocks), dim3(288), 0, st,
                               ex_rows, rw, ids, rows, k, rank, ps, ms, seq_d[rank], flag[peer], flag[rank], pos, taps,
                               ring, resid, out, tap, owner_mask, skip_ack, sys_wb);
        }
    }
    ck(hipGetLastError(), "tp2_allreduce_moe_postconv");
}

void Tp2Comm::allreduce_moe_postconv_batch(int rank, const float* ex_rows, const float* rw, const int32_t* ids,
                                           const BatchRingDesc& br, int rows, int k, const int32_t* pos,
                                           const float* taps, const float* resid, float* out, float* tap, void* stream,
                                           const uint32_t* owner_mask) {
    if (rows <= 0) return;
    if (rows == 1) {
        allreduce_moe_postconv_decode(rank, ex_rows, rw, ids, 1, k, pos, taps, br.ring[0], resid, out, tap, stream,
                                      owner_mask);
        return;
    }
    if (rows > kDecodeRows)
        throw std::runtime_error("inkling2 tp2_comm allreduce_moe_postconv_batch: rows > kDecodeRows");
    BatchRingDescHip br_hip{};
    for (int r = 0; r < rows; ++r) {
        br_hip.ring[r] = br.ring[r];
        br_hip.row_in_slot[r] = (uint32_t) br.row_in_slot[r];
    }
    const int peer = 1 - rank;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const bool skip_ack = tp2_skip_ack();
    const bool sys_wb = tp2_sys_wb_enabled();
    P2pSlots ps, ms, ls;
    for (int s = 0; s < 4; ++s) {
        ps.slots[s] = moe_in[peer][s];
        ms.slots[s] = moe_in[rank][s];
        ls.slots[s] = moe_loc[rank][s];
    }
    if (decode_fp16) {
        hipLaunchKernelGGL((tp2_allreduce_moe_postconv_mrow_kernel<true, true>), dim3((unsigned) rows), dim3(kThreads),
                           0, st, ex_rows, rw, ids, rows, k, rank, ps, ms, ls, moe_seq_d[rank],
                           moe_seq_d[rank] + 1, moe_flag[peer], moe_flag[rank], pos, taps, nullptr, resid, out, tap,
                           owner_mask, skip_ack, sys_wb, br_hip);
    } else {
        hipLaunchKernelGGL((tp2_allreduce_moe_postconv_mrow_kernel<false, true>), dim3((unsigned) rows), dim3(kThreads),
                           0, st, ex_rows, rw, ids, rows, k, rank, ps, ms, ls, moe_seq_d[rank],
                           moe_seq_d[rank] + 1, moe_flag[peer], moe_flag[rank], pos, taps, nullptr, resid, out, tap,
                           owner_mask, skip_ack, sys_wb, br_hip);
    }
    ck(hipGetLastError(), "tp2_allreduce_moe_postconv_batch");
}

void Tp2Comm::allreduce_moe_postconv_mix_norm_decode(int rank, const float* ex_rows, const float* rw, const int32_t* ids,
                                                     int rows, int k, const int32_t* pos, const float* taps, float* ring,
                                                     const float* resid, float* out, float* tap, const MixNorm& mn,
                                                     int n_out, void* stream, const uint32_t* owner_mask) {
    if (rows <= 0) return;
    if (rows > kDecodeRows)
        throw std::runtime_error("inkling2 tp2_comm allreduce_moe_postconv_mix_norm_decode: rows > kDecodeRows");
    if (mn.st.n < 1 || mn.st.n > kMaxMix || n_out < 1 || n_out > 3)
        throw std::runtime_error("inkling2 tp2_comm allreduce_moe_postconv_mix_norm_decode: states or outputs");
    const int peer = 1 - rank;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const bool skip_ack = tp2_skip_ack();
    const bool sys_wb = tp2_sys_wb_enabled();
    P2pSlots ps, ms, ls;
    for (int s = 0; s < 4; ++s) {
        ps.slots[s] = moe_in[peer][s];
        ms.slots[s] = moe_in[rank][s];
        ls.slots[s] = moe_loc[rank][s];
    }
    auto dispatch_nout = [&](auto fp16_tag, auto single_tag) {
        constexpr bool kFp16 = decltype(fp16_tag)::value;
        constexpr bool kSingle = decltype(single_tag)::value;
        switch (n_out) {
            case 1:
                hipLaunchKernelGGL((tp2_allreduce_moe_postconv_mix_norm_kernel<kFp16, kSingle, 1>),
                                   dim3((unsigned) rows), dim3(kThreads), 0, st, ex_rows, rw, ids, rows, k, rank, ps,
                                   ms, ls, moe_seq_d[rank], moe_seq_d[rank] + 1, moe_flag[peer], moe_flag[rank], pos,
                                   taps, ring, resid, out, tap, mn, owner_mask, skip_ack, sys_wb);
                break;
            case 2:
                hipLaunchKernelGGL((tp2_allreduce_moe_postconv_mix_norm_kernel<kFp16, kSingle, 2>),
                                   dim3((unsigned) rows), dim3(kThreads), 0, st, ex_rows, rw, ids, rows, k, rank, ps,
                                   ms, ls, moe_seq_d[rank], moe_seq_d[rank] + 1, moe_flag[peer], moe_flag[rank], pos,
                                   taps, ring, resid, out, tap, mn, owner_mask, skip_ack, sys_wb);
                break;
            case 3:
                hipLaunchKernelGGL((tp2_allreduce_moe_postconv_mix_norm_kernel<kFp16, kSingle, 3>),
                                   dim3((unsigned) rows), dim3(kThreads), 0, st, ex_rows, rw, ids, rows, k, rank, ps,
                                   ms, ls, moe_seq_d[rank], moe_seq_d[rank] + 1, moe_flag[peer], moe_flag[rank], pos,
                                   taps, ring, resid, out, tap, mn, owner_mask, skip_ack, sys_wb);
                break;
        }
    };
    if (rows == 1) {
        dispatch_nout(std::false_type{}, std::true_type{});
    } else if (decode_fp16) {
        dispatch_nout(std::true_type{}, std::false_type{});
    } else {
        dispatch_nout(std::false_type{}, std::false_type{});
    }
    ck(hipGetLastError(), "tp2_allreduce_moe_postconv_mix_norm");
}

void Tp2Comm::head_store_rank0(const float* logits0_compact, float* gpu0_logits, int head_rows, int v0, int n_vocab,
                               float softcap_val, void* stream0) {
    if (head_rows <= 0 || v0 <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream0);
    if ((v0 & 3) == 0 && (n_vocab & 3) == 0) {
        const int n4 = v0 >> 2;
        hipLaunchKernelGGL(head_softcap_scatter_f4_kernel, dim3((unsigned) ((n4 + 255) / 256), (unsigned) head_rows),
                           dim3(256), 0, s, logits0_compact, gpu0_logits, head_rows, v0, 0, n_vocab, softcap_val);
    } else {
        const int n_th = std::max(std::min(v0, 4), (v0 + 3) >> 2);
        hipLaunchKernelGGL(head_softcap_scatter_kernel, dim3((unsigned) ((n_th + 255) / 256), (unsigned) head_rows),
                           dim3(256), 0, s, logits0_compact, gpu0_logits, head_rows, v0, 0, n_vocab, softcap_val);
    }
    ck(hipGetLastError(), "head_store_rank0");
}

void Tp2Comm::head_push_rank1(const float* logits1_compact, float* gpu0_logits, int head_rows, int v0, int v1, int n_vocab,
                              float softcap_val, void* stream1) {
    if (head_rows <= 0 || v1 <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream1);
    if ((v0 & 3) == 0 && (v1 & 3) == 0 && (n_vocab & 3) == 0) {
        const int n4 = v1 >> 2;
        hipLaunchKernelGGL(head_softcap_scatter_f4_kernel, dim3((unsigned) ((n4 + 255) / 256), (unsigned) head_rows),
                           dim3(256), 0, s, logits1_compact, gpu0_logits, head_rows, v1, v0, n_vocab, softcap_val);
    } else {
        const int n_th = std::max(std::min(v1, 4), (v1 + 3) >> 2);
        hipLaunchKernelGGL(head_softcap_scatter_kernel, dim3((unsigned) ((n_th + 255) / 256), (unsigned) head_rows),
                           dim3(256), 0, s, logits1_compact, gpu0_logits, head_rows, v1, v0, n_vocab, softcap_val);
    }
    ck(hipGetLastError(), "head_push_rank1/scatter");
    const float* tail = gpu0_logits + (size_t) (head_rows - 1) * n_vocab + v0 + v1 - 1;
    hipLaunchKernelGGL(head_signal_kernel, dim3(1), dim3(64), 0, s, head_seq_d[1], head_flag, tail, tp2_sys_wb_enabled());
    ck(hipGetLastError(), "head_push_rank1/signal");
}

void Tp2Comm::head_signal_rank1(const float* gpu0_logits, int head_rows, int v0, int v1, int n_vocab, void* stream1) {
    if (head_rows <= 0 || v1 <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream1);
    const float* tail = gpu0_logits + (size_t) (head_rows - 1) * n_vocab + v0 + v1 - 1;
    hipLaunchKernelGGL(head_signal_kernel, dim3(1), dim3(64), 0, s, head_seq_d[1], head_flag, tail, tp2_sys_wb_enabled());
    ck(hipGetLastError(), "head_signal_rank1");
}

void Tp2Comm::head_wait_rank0(void* stream0) {
    hipLaunchKernelGGL(head_wait_kernel, dim3(1), dim3(64), 0, static_cast<hipStream_t>(stream0), head_seq_d[0], head_flag);
    ck(hipGetLastError(), "head_wait_rank0");
}

void Tp2Comm::allreduce_prefill(float* buf0, float* buf1, int n_floats, void* s0, void* s1, bool use_fp16) {
    if (n_floats <= 0) return;
    RestoreDev restore;
    hipStream_t st0 = static_cast<hipStream_t>(s0);
    hipStream_t st1 = static_cast<hipStream_t>(s1);
    const int slot = (int) (prefill_seq++ & 1u);
    hipEvent_t c0 = static_cast<hipEvent_t>(ev_copy[0][slot]);
    hipEvent_t c1 = static_cast<hipEvent_t>(ev_copy[1][slot]);

    if (!use_fp16) {
        const size_t bytes = (size_t) n_floats * sizeof(float);
        ck(hipSetDevice(dev[0]), "set0");
        if (ev_done_armed[slot]) ck(hipStreamWaitEvent(st0, static_cast<hipEvent_t>(ev_done[1][slot]), 0), "wait_done1");
        ck(hipMemcpyPeerAsync(prefill_recv[1][slot], dev[1], buf0, dev[0], bytes, st0), "p2p 0->1");
        ck(hipEventRecord(c0, st0), "rec c0");

        ck(hipSetDevice(dev[1]), "set1");
        if (ev_done_armed[slot]) ck(hipStreamWaitEvent(st1, static_cast<hipEvent_t>(ev_done[0][slot]), 0), "wait_done0");
        ck(hipMemcpyPeerAsync(prefill_recv[0][slot], dev[0], buf1, dev[1], bytes, st1), "p2p 1->0");
        ck(hipEventRecord(c1, st1), "rec c1");

        const int blks = ((n_floats >> 2) + 255) / 256;
        const int blocks_scalar = (n_floats + 255) / 256;
        const int g0 = (((uintptr_t) buf0 & 15u) == 0u && ((uintptr_t) prefill_recv[0][slot] & 15u) == 0u)
                           ? std::max(blks, 1)
                           : blocks_scalar;
        const int g1 = (((uintptr_t) buf1 & 15u) == 0u && ((uintptr_t) prefill_recv[1][slot] & 15u) == 0u)
                           ? std::max(blks, 1)
                           : blocks_scalar;

        ck(hipSetDevice(dev[0]), "set0 add");
        ck(hipStreamWaitEvent(st0, c1, 0), "wait c1");
        hipLaunchKernelGGL(add_f32_kernel, dim3((unsigned) g0), dim3(256), 0, st0, buf0, prefill_recv[0][slot], n_floats);
        ck(hipGetLastError(), "add_f32 0");
        ck(hipEventRecord(static_cast<hipEvent_t>(ev_done[0][slot]), st0), "rec done0");

        ck(hipSetDevice(dev[1]), "set1 add");
        ck(hipStreamWaitEvent(st1, c0, 0), "wait c0");
        hipLaunchKernelGGL(add_f32_kernel, dim3((unsigned) g1), dim3(256), 0, st1, buf1, prefill_recv[1][slot], n_floats);
        ck(hipGetLastError(), "add_f32 1");
        ck(hipEventRecord(static_cast<hipEvent_t>(ev_done[1][slot]), st1), "rec done1");
    } else {
        const size_t bytes16 = (size_t) n_floats * sizeof(uint16_t);
        const int blks16 = ((n_floats + 3) / 4 + 255) / 256;

        ck(hipSetDevice(dev[0]), "set0 fp16");
        if (ev_done_armed[slot]) ck(hipStreamWaitEvent(st0, static_cast<hipEvent_t>(ev_done[1][slot]), 0), "wait_done1");
        hipLaunchKernelGGL(f32_to_fp16_clamped_kernel, dim3((unsigned) blks16), dim3(256), 0, st0, buf0, prefill_s16[0][slot], n_floats);
        ck(hipGetLastError(), "f32_to_fp16 0");
        ck(hipMemcpyPeerAsync(prefill_r16[1][slot], dev[1], prefill_s16[0][slot], dev[0], bytes16, st0), "p2p16 0->1");
        ck(hipEventRecord(c0, st0), "rec c0");

        ck(hipSetDevice(dev[1]), "set1 fp16");
        if (ev_done_armed[slot]) ck(hipStreamWaitEvent(st1, static_cast<hipEvent_t>(ev_done[0][slot]), 0), "wait_done0");
        hipLaunchKernelGGL(f32_to_fp16_clamped_kernel, dim3((unsigned) blks16), dim3(256), 0, st1, buf1, prefill_s16[1][slot], n_floats);
        ck(hipGetLastError(), "f32_to_fp16 1");
        ck(hipMemcpyPeerAsync(prefill_r16[0][slot], dev[0], prefill_s16[1][slot], dev[1], bytes16, st1), "p2p16 1->0");
        ck(hipEventRecord(c1, st1), "rec c1");

        ck(hipSetDevice(dev[0]), "set0 sum16");
        ck(hipStreamWaitEvent(st0, c1, 0), "wait c1");
        hipLaunchKernelGGL(sum_fp16_to_f32_kernel, dim3((unsigned) blks16), dim3(256), 0, st0,
                           buf0, prefill_s16[0][slot], prefill_r16[0][slot], n_floats);
        ck(hipGetLastError(), "sum_fp16_to_f32 0");
        ck(hipEventRecord(static_cast<hipEvent_t>(ev_done[0][slot]), st0), "rec done0");

        ck(hipSetDevice(dev[1]), "set1 sum16");
        ck(hipStreamWaitEvent(st1, c0, 0), "wait c0");
        hipLaunchKernelGGL(sum_fp16_to_f32_kernel, dim3((unsigned) blks16), dim3(256), 0, st1,
                           buf1, prefill_s16[1][slot], prefill_r16[1][slot], n_floats);
        ck(hipGetLastError(), "sum_fp16_to_f32 1");
        ck(hipEventRecord(static_cast<hipEvent_t>(ev_done[1][slot]), st1), "rec done1");
    }
    ev_done_armed[slot] = true;
}

void Tp2Comm::allreduce_prefill_postconv(const float* buf0, const float* buf1, const int32_t* pos0, const int32_t* pos1,
                                         const float* taps0, const float* taps1, float* ring0, float* ring1,
                                         const float* add0, const float* add1, int rows, float* out0, float* out1,
                                         void* s0, void* s1, PrefillArMode mode) {
    if (rows <= 0) return;
    RestoreDev restore;
    hipStream_t st0 = static_cast<hipStream_t>(s0);
    hipStream_t st1 = static_cast<hipStream_t>(s1);
    const int n_floats = rows * kWidth;
    const int slot = (int) (prefill_seq++ & 1u);
    hipEvent_t c0 = static_cast<hipEvent_t>(ev_copy[0][slot]);
    hipEvent_t c1 = static_cast<hipEvent_t>(ev_copy[1][slot]);

    if (mode == PrefillArMode::Q8) {
        constexpr int kBlkRow = kWidth >> 5;
        const int n_keep = std::min(rows, kConvRing);
        const dim3 ring_grid((unsigned) (kWidth / 256), (unsigned) n_keep);
        if (prefill_pipe && rows >= 256) {
            const int step = std::max(64, ((rows + kP2pBands - 1) / kP2pBands + 63) & ~63);
            int r_beg[kP2pBands], r_end[kP2pBands], nb = 0;
            for (int r0 = 0; r0 < rows && nb < kP2pBands; r0 += step) {
                r_beg[nb] = r0;
                r_end[nb] = std::min(rows, r0 + step);
                ++nb;
            }
            if (r_end[nb - 1] < rows) r_end[nb - 1] = rows;

            auto launch_push_bands = [&](int rank, const float* src, hipStream_t st, hipStream_t pst) {
                const int peer = 1 - rank;
                hipEvent_t er = static_cast<hipEvent_t>(ev_ready[rank][slot]);
                ck(hipEventRecord(er, st), "rec ready");
                ck(hipStreamWaitEvent(pst, er, 0), "wait ready");
                if (ev_done_armed[slot]) {
                    ck(hipStreamWaitEvent(pst, static_cast<hipEvent_t>(ev_done[peer][slot]), 0), "wait_done_peer");
                }
                for (int b = 0; b < nb; ++b) {
                    const int br = r_end[b] - r_beg[b];
                    const int band_blk = (br * kWidth) >> 5;
                    const unsigned push_blks = (unsigned) ((band_blk + 31) / 32);
                    const size_t q_off = (size_t) r_beg[b] * kWidth;
                    const size_t d_off = (size_t) r_beg[b] * kBlkRow;
                    hipLaunchKernelGGL(p2p_f32_to_q8_dual_push_kernel, dim3(push_blks), dim3(256), 0, pst,
                                       src + q_off, prefill_sq8[rank][slot] + q_off, prefill_sd8[rank][slot] + d_off,
                                       prefill_rq8[peer][slot] + q_off, prefill_rd8[peer][slot] + d_off, band_blk);
                    ck(hipEventRecord(static_cast<hipEvent_t>(ev_band[rank][slot][b]), pst), "rec band");
                }
            };
            auto launch_pc_bands = [&](int rank, const int32_t* pos, const float* taps, float* ring, const float* add,
                                       float* out, hipStream_t st) {
                const int peer = 1 - rank;
                for (int b = 0; b < nb; ++b) {
                    const int br = r_end[b] - r_beg[b];
                    const dim3 pc_grid(3u, (unsigned) ((br + 63) / 64));
                    ck(hipStreamWaitEvent(st, static_cast<hipEvent_t>(ev_band[rank][slot][b]), 0), "wait band self");
                    ck(hipStreamWaitEvent(st, static_cast<hipEvent_t>(ev_band[peer][slot][b]), 0), "wait band peer");
                    hipLaunchKernelGGL(allreduce_q8_postconv_vec4_kernel, pc_grid, dim3(192), 0, st,
                                       prefill_sq8[rank][slot], prefill_sd8[rank][slot],
                                       prefill_rq8[rank][slot], prefill_rd8[rank][slot],
                                       pos, taps, ring, add, r_beg[b], r_end[b], out);
                }
                hipLaunchKernelGGL(ring_store_from_q8_kernel, ring_grid, dim3(256), 0, st,
                                   prefill_sq8[rank][slot], prefill_sd8[rank][slot],
                                   prefill_rq8[rank][slot], prefill_rd8[rank][slot],
                                   pos, ring, rows - n_keep);
                ck(hipGetLastError(), "q8_postconv_pipe");
                ck(hipEventRecord(static_cast<hipEvent_t>(ev_done[rank][slot]), st), "rec done");
            };

            ck(hipSetDevice(dev[0]), "set0 q8 pipe");
            launch_push_bands(0, buf0, st0, static_cast<hipStream_t>(p2p_stream[0]));
            ck(hipSetDevice(dev[1]), "set1 q8 pipe");
            launch_push_bands(1, buf1, st1, static_cast<hipStream_t>(p2p_stream[1]));
            ck(hipSetDevice(dev[0]), "set0 pc_q8 pipe");
            launch_pc_bands(0, pos0, taps0, ring0, add0, out0, st0);
            ck(hipSetDevice(dev[1]), "set1 pc_q8 pipe");
            launch_pc_bands(1, pos1, taps1, ring1, add1, out1, st1);
        } else {
            const int n_blk = n_floats >> 5;
            const unsigned push_blks = (unsigned) ((n_blk + 31) / 32);
            const dim3 pc_grid(3u, (unsigned) ((rows + 63) / 64));

            ck(hipSetDevice(dev[0]), "set0 q8");
            if (ev_done_armed[slot]) ck(hipStreamWaitEvent(st0, static_cast<hipEvent_t>(ev_done[1][slot]), 0), "wait_done1");
            hipLaunchKernelGGL(p2p_f32_to_q8_dual_push_kernel, dim3(push_blks), dim3(256), 0, st0,
                               buf0, prefill_sq8[0][slot], prefill_sd8[0][slot], prefill_rq8[1][slot], prefill_rd8[1][slot], n_blk);
            ck(hipGetLastError(), "p2p_f32_to_q8_dual 0");
            ck(hipEventRecord(c0, st0), "rec c0");

            ck(hipSetDevice(dev[1]), "set1 q8");
            if (ev_done_armed[slot]) ck(hipStreamWaitEvent(st1, static_cast<hipEvent_t>(ev_done[0][slot]), 0), "wait_done0");
            hipLaunchKernelGGL(p2p_f32_to_q8_dual_push_kernel, dim3(push_blks), dim3(256), 0, st1,
                               buf1, prefill_sq8[1][slot], prefill_sd8[1][slot], prefill_rq8[0][slot], prefill_rd8[0][slot], n_blk);
            ck(hipGetLastError(), "p2p_f32_to_q8_dual 1");
            ck(hipEventRecord(c1, st1), "rec c1");

            ck(hipSetDevice(dev[0]), "set0 pc_q8");
            ck(hipStreamWaitEvent(st0, c1, 0), "wait c1");
            hipLaunchKernelGGL(allreduce_q8_postconv_vec4_kernel, pc_grid, dim3(192), 0, st0,
                               prefill_sq8[0][slot], prefill_sd8[0][slot], prefill_rq8[0][slot], prefill_rd8[0][slot],
                               pos0, taps0, ring0, add0, 0, rows, out0);
            hipLaunchKernelGGL(ring_store_from_q8_kernel, ring_grid, dim3(256), 0, st0,
                               prefill_sq8[0][slot], prefill_sd8[0][slot], prefill_rq8[0][slot], prefill_rd8[0][slot],
                               pos0, ring0, rows - n_keep);
            ck(hipGetLastError(), "q8_postconv 0");
            ck(hipEventRecord(static_cast<hipEvent_t>(ev_done[0][slot]), st0), "rec done0");

            ck(hipSetDevice(dev[1]), "set1 pc_q8");
            ck(hipStreamWaitEvent(st1, c0, 0), "wait c0");
            hipLaunchKernelGGL(allreduce_q8_postconv_vec4_kernel, pc_grid, dim3(192), 0, st1,
                               prefill_sq8[1][slot], prefill_sd8[1][slot], prefill_rq8[1][slot], prefill_rd8[1][slot],
                               pos1, taps1, ring1, add1, 0, rows, out1);
            hipLaunchKernelGGL(ring_store_from_q8_kernel, ring_grid, dim3(256), 0, st1,
                               prefill_sq8[1][slot], prefill_sd8[1][slot], prefill_rq8[1][slot], prefill_rd8[1][slot],
                               pos1, ring1, rows - n_keep);
            ck(hipGetLastError(), "q8_postconv 1");
            ck(hipEventRecord(static_cast<hipEvent_t>(ev_done[1][slot]), st1), "rec done1");
        }
    } else {
        const unsigned push_blks = (unsigned) (((n_floats + 7) / 8 + 255) / 256);
        const dim3 pc_grid((unsigned) (kWidth / 256), (unsigned) ((rows + 63) / 64));
        const int n_keep = std::min(rows, kConvRing);
        const dim3 ring_grid((unsigned) (kWidth / 256), (unsigned) n_keep);

        ck(hipSetDevice(dev[0]), "set0 fp16_d");
        if (ev_done_armed[slot]) ck(hipStreamWaitEvent(st0, static_cast<hipEvent_t>(ev_done[1][slot]), 0), "wait_done1");
        hipLaunchKernelGGL(p2p_f32_to_fp16_dual_push_kernel, dim3(push_blks), dim3(256), 0, st0,
                           buf0, prefill_s16[0][slot], prefill_r16[1][slot], n_floats);
        ck(hipGetLastError(), "p2p_f32_to_fp16_dual 0");
        ck(hipEventRecord(c0, st0), "rec c0");

        ck(hipSetDevice(dev[1]), "set1 fp16_d");
        if (ev_done_armed[slot]) ck(hipStreamWaitEvent(st1, static_cast<hipEvent_t>(ev_done[0][slot]), 0), "wait_done0");
        hipLaunchKernelGGL(p2p_f32_to_fp16_dual_push_kernel, dim3(push_blks), dim3(256), 0, st1,
                           buf1, prefill_s16[1][slot], prefill_r16[0][slot], n_floats);
        ck(hipGetLastError(), "p2p_f32_to_fp16_dual 1");
        ck(hipEventRecord(c1, st1), "rec c1");

        ck(hipSetDevice(dev[0]), "set0 pc_fp16");
        ck(hipStreamWaitEvent(st0, c1, 0), "wait c1");
        hipLaunchKernelGGL(allreduce_fp16_postconv_kernel, pc_grid, dim3(256), 0, st0,
                           prefill_s16[0][slot], prefill_r16[0][slot], pos0, taps0, ring0, add0, rows, out0);
        hipLaunchKernelGGL(ring_store_from_fp16_kernel, ring_grid, dim3(256), 0, st0,
                           prefill_s16[0][slot], prefill_r16[0][slot], pos0, ring0, rows - n_keep);
        ck(hipGetLastError(), "fp16_postconv 0");
        ck(hipEventRecord(static_cast<hipEvent_t>(ev_done[0][slot]), st0), "rec done0");

        ck(hipSetDevice(dev[1]), "set1 pc_fp16");
        ck(hipStreamWaitEvent(st1, c0, 0), "wait c0");
        hipLaunchKernelGGL(allreduce_fp16_postconv_kernel, pc_grid, dim3(256), 0, st1,
                           prefill_s16[1][slot], prefill_r16[1][slot], pos1, taps1, ring1, add1, rows, out1);
        hipLaunchKernelGGL(ring_store_from_fp16_kernel, ring_grid, dim3(256), 0, st1,
                           prefill_s16[1][slot], prefill_r16[1][slot], pos1, ring1, rows - n_keep);
        ck(hipGetLastError(), "fp16_postconv 1");
        ck(hipEventRecord(static_cast<hipEvent_t>(ev_done[1][slot]), st1), "rec done1");
    }
    ev_done_armed[slot] = true;
}

void Tp2Comm::allreduce_prefill_moe_postconv(const float* gu0, const float* gu1, const float* rw0, const float* rw1,
                                             const int32_t* ids0, const int32_t* ids1, const uint32_t* owner0,
                                             const uint32_t* owner1, int rows, int k, const int32_t* pos0, const int32_t* pos1,
                                             const float* taps0, const float* taps1, float* ring0, float* ring1,
                                             const float* add0, const float* add1, float* out0, float* out1,
                                             void* s0, void* s1, PrefillArMode mode, bool gu_fp16) {
    if (rows <= 0) return;
    RestoreDev restore;
    hipStream_t st0 = static_cast<hipStream_t>(s0);
    hipStream_t st1 = static_cast<hipStream_t>(s1);
    const int slot = (int) (prefill_seq++ & 1u);
    hipEvent_t c0 = static_cast<hipEvent_t>(ev_copy[0][slot]);
    hipEvent_t c1 = static_cast<hipEvent_t>(ev_copy[1][slot]);
    const dim3 comb_grid(3u, (unsigned) rows);
    const dim3 pc_grid((unsigned) (kWidth / 256), (unsigned) ((rows + 63) / 64));
    const int n_keep = std::min(rows, kConvRing);
    const dim3 ring_grid((unsigned) (kWidth / 256), (unsigned) n_keep);

    if (mode == PrefillArMode::Q8) {
        if (prefill_pipe && rows >= 256) {
            const int step = std::max(64, ((rows + kP2pBands - 1) / kP2pBands + 63) & ~63);
            int r_beg[kP2pBands], r_end[kP2pBands], nb = 0;
            for (int r0 = 0; r0 < rows && nb < kP2pBands; r0 += step) {
                r_beg[nb] = r0;
                r_end[nb] = std::min(rows, r0 + step);
                ++nb;
            }
            if (r_end[nb - 1] < rows) r_end[nb - 1] = rows;

            auto launch_push_bands = [&](int rank, const void* gu, const float* rw, const int32_t* ids,
                                         const uint32_t* owner, hipStream_t st, hipStream_t pst) {
                const int peer = 1 - rank;
                hipEvent_t er = static_cast<hipEvent_t>(ev_ready[rank][slot]);
                ck(hipEventRecord(er, st), "rec moe ready");
                ck(hipStreamWaitEvent(pst, er, 0), "wait moe ready");
                if (ev_done_armed[slot]) {
                    ck(hipStreamWaitEvent(pst, static_cast<hipEvent_t>(ev_done[peer][slot]), 0), "wait_done_peer");
                }
                for (int b = 0; b < nb; ++b) {
                    const int br = r_end[b] - r_beg[b];
                    const dim3 band_comb_grid(3u, (unsigned) br);
                    if (gu_fp16) {
                        hipLaunchKernelGGL(p2p_moe_combine_q8_dual_push_kernel<true>, band_comb_grid, dim3(192), 0, pst,
                                           gu, rw, ids, owner, rank, r_beg[b], k, prefill_sq8[rank][slot],
                                           prefill_sd8[rank][slot], prefill_rq8[peer][slot], prefill_rd8[peer][slot]);
                    } else {
                        hipLaunchKernelGGL(p2p_moe_combine_q8_dual_push_kernel<false>, band_comb_grid, dim3(192), 0, pst,
                                           gu, rw, ids, owner, rank, r_beg[b], k, prefill_sq8[rank][slot],
                                           prefill_sd8[rank][slot], prefill_rq8[peer][slot], prefill_rd8[peer][slot]);
                    }
                    ck(hipEventRecord(static_cast<hipEvent_t>(ev_band[rank][slot][b]), pst), "rec moe band");
                }
            };
            auto launch_pc_bands = [&](int rank, const int32_t* pos, const float* taps, float* ring, const float* add,
                                       float* out, hipStream_t st) {
                const int peer = 1 - rank;
                for (int b = 0; b < nb; ++b) {
                    const int br = r_end[b] - r_beg[b];
                    const dim3 band_pc_grid(3u, (unsigned) ((br + 63) / 64));
                    ck(hipStreamWaitEvent(st, static_cast<hipEvent_t>(ev_band[rank][slot][b]), 0), "wait band self");
                    ck(hipStreamWaitEvent(st, static_cast<hipEvent_t>(ev_band[peer][slot][b]), 0), "wait band peer");
                    hipLaunchKernelGGL(allreduce_q8_postconv_vec4_kernel, band_pc_grid, dim3(192), 0, st,
                                       prefill_sq8[rank][slot], prefill_sd8[rank][slot],
                                       prefill_rq8[rank][slot], prefill_rd8[rank][slot],
                                       pos, taps, ring, add, r_beg[b], r_end[b], out);
                }
                hipLaunchKernelGGL(ring_store_from_q8_kernel, ring_grid, dim3(256), 0, st,
                                   prefill_sq8[rank][slot], prefill_sd8[rank][slot],
                                   prefill_rq8[rank][slot], prefill_rd8[rank][slot],
                                   pos, ring, rows - n_keep);
                ck(hipGetLastError(), "moe_q8_postconv_pipe");
                ck(hipEventRecord(static_cast<hipEvent_t>(ev_done[rank][slot]), st), "rec moe done");
            };

            ck(hipSetDevice(dev[0]), "set0 moe_q8 pipe");
            launch_push_bands(0, static_cast<const void*>(gu0), rw0, ids0, owner0, st0,
                              static_cast<hipStream_t>(p2p_stream[0]));
            ck(hipSetDevice(dev[1]), "set1 moe_q8 pipe");
            launch_push_bands(1, static_cast<const void*>(gu1), rw1, ids1, owner1, st1,
                              static_cast<hipStream_t>(p2p_stream[1]));
            ck(hipSetDevice(dev[0]), "set0 moe_pc_q8 pipe");
            launch_pc_bands(0, pos0, taps0, ring0, add0, out0, st0);
            ck(hipSetDevice(dev[1]), "set1 moe_pc_q8 pipe");
            launch_pc_bands(1, pos1, taps1, ring1, add1, out1, st1);
        } else {
            const dim3 vec_pc_grid(3u, (unsigned) ((rows + 63) / 64));
            ck(hipSetDevice(dev[0]), "set0 moe_q8");
            if (ev_done_armed[slot]) ck(hipStreamWaitEvent(st0, static_cast<hipEvent_t>(ev_done[1][slot]), 0), "wait_done1");
            if (gu_fp16) {
                hipLaunchKernelGGL(p2p_moe_combine_q8_dual_push_kernel<true>, comb_grid, dim3(192), 0, st0,
                                   static_cast<const void*>(gu0), rw0, ids0, owner0, 0, 0, k,
                                   prefill_sq8[0][slot], prefill_sd8[0][slot], prefill_rq8[1][slot], prefill_rd8[1][slot]);
            } else {
                hipLaunchKernelGGL(p2p_moe_combine_q8_dual_push_kernel<false>, comb_grid, dim3(192), 0, st0,
                                   static_cast<const void*>(gu0), rw0, ids0, owner0, 0, 0, k,
                                   prefill_sq8[0][slot], prefill_sd8[0][slot], prefill_rq8[1][slot], prefill_rd8[1][slot]);
            }
            ck(hipGetLastError(), "p2p_moe_combine_q8 0");
            ck(hipEventRecord(c0, st0), "rec c0");

            ck(hipSetDevice(dev[1]), "set1 moe_q8");
            if (ev_done_armed[slot]) ck(hipStreamWaitEvent(st1, static_cast<hipEvent_t>(ev_done[0][slot]), 0), "wait_done0");
            if (gu_fp16) {
                hipLaunchKernelGGL(p2p_moe_combine_q8_dual_push_kernel<true>, comb_grid, dim3(192), 0, st1,
                                   static_cast<const void*>(gu1), rw1, ids1, owner1, 1, 0, k,
                                   prefill_sq8[1][slot], prefill_sd8[1][slot], prefill_rq8[0][slot], prefill_rd8[0][slot]);
            } else {
                hipLaunchKernelGGL(p2p_moe_combine_q8_dual_push_kernel<false>, comb_grid, dim3(192), 0, st1,
                                   static_cast<const void*>(gu1), rw1, ids1, owner1, 1, 0, k,
                                   prefill_sq8[1][slot], prefill_sd8[1][slot], prefill_rq8[0][slot], prefill_rd8[0][slot]);
            }
            ck(hipGetLastError(), "p2p_moe_combine_q8 1");
            ck(hipEventRecord(c1, st1), "rec c1");

            ck(hipSetDevice(dev[0]), "set0 moe_pc_q8");
            ck(hipStreamWaitEvent(st0, c1, 0), "wait c1");
            hipLaunchKernelGGL(allreduce_q8_postconv_vec4_kernel, vec_pc_grid, dim3(192), 0, st0,
                               prefill_sq8[0][slot], prefill_sd8[0][slot], prefill_rq8[0][slot], prefill_rd8[0][slot],
                               pos0, taps0, ring0, add0, 0, rows, out0);
            hipLaunchKernelGGL(ring_store_from_q8_kernel, ring_grid, dim3(256), 0, st0,
                               prefill_sq8[0][slot], prefill_sd8[0][slot], prefill_rq8[0][slot], prefill_rd8[0][slot],
                               pos0, ring0, rows - n_keep);
            ck(hipGetLastError(), "moe_q8_postconv 0");
            ck(hipEventRecord(static_cast<hipEvent_t>(ev_done[0][slot]), st0), "rec done0");

            ck(hipSetDevice(dev[1]), "set1 moe_pc_q8");
            ck(hipStreamWaitEvent(st1, c0, 0), "wait c0");
            hipLaunchKernelGGL(allreduce_q8_postconv_vec4_kernel, vec_pc_grid, dim3(192), 0, st1,
                               prefill_sq8[1][slot], prefill_sd8[1][slot], prefill_rq8[1][slot], prefill_rd8[1][slot],
                               pos1, taps1, ring1, add1, 0, rows, out1);
            hipLaunchKernelGGL(ring_store_from_q8_kernel, ring_grid, dim3(256), 0, st1,
                               prefill_sq8[1][slot], prefill_sd8[1][slot], prefill_rq8[1][slot], prefill_rd8[1][slot],
                               pos1, ring1, rows - n_keep);
            ck(hipGetLastError(), "moe_q8_postconv 1");
            ck(hipEventRecord(static_cast<hipEvent_t>(ev_done[1][slot]), st1), "rec done1");
        }
    } else {
        ck(hipSetDevice(dev[0]), "set0 moe_fp16");
        if (ev_done_armed[slot]) ck(hipStreamWaitEvent(st0, static_cast<hipEvent_t>(ev_done[1][slot]), 0), "wait_done1");
        if (gu_fp16) {
            hipLaunchKernelGGL(p2p_moe_combine_fp16_dual_push_kernel<true>, comb_grid, dim3(192), 0, st0,
                               static_cast<const void*>(gu0), rw0, ids0, owner0, 0, rows, k,
                               prefill_s16[0][slot], prefill_r16[1][slot]);
        } else {
            hipLaunchKernelGGL(p2p_moe_combine_fp16_dual_push_kernel<false>, comb_grid, dim3(192), 0, st0,
                               static_cast<const void*>(gu0), rw0, ids0, owner0, 0, rows, k,
                               prefill_s16[0][slot], prefill_r16[1][slot]);
        }
        ck(hipGetLastError(), "p2p_moe_combine_fp16 0");
        ck(hipEventRecord(c0, st0), "rec c0");

        ck(hipSetDevice(dev[1]), "set1 moe_fp16");
        if (ev_done_armed[slot]) ck(hipStreamWaitEvent(st1, static_cast<hipEvent_t>(ev_done[0][slot]), 0), "wait_done0");
        if (gu_fp16) {
            hipLaunchKernelGGL(p2p_moe_combine_fp16_dual_push_kernel<true>, comb_grid, dim3(192), 0, st1,
                               static_cast<const void*>(gu1), rw1, ids1, owner1, 1, rows, k,
                               prefill_s16[1][slot], prefill_r16[0][slot]);
        } else {
            hipLaunchKernelGGL(p2p_moe_combine_fp16_dual_push_kernel<false>, comb_grid, dim3(192), 0, st1,
                               static_cast<const void*>(gu1), rw1, ids1, owner1, 1, rows, k,
                               prefill_s16[1][slot], prefill_r16[0][slot]);
        }
        ck(hipGetLastError(), "p2p_moe_combine_fp16 1");
        ck(hipEventRecord(c1, st1), "rec c1");

        ck(hipSetDevice(dev[0]), "set0 moe_pc_fp16");
        ck(hipStreamWaitEvent(st0, c1, 0), "wait c1");
        hipLaunchKernelGGL(allreduce_fp16_postconv_kernel, pc_grid, dim3(256), 0, st0,
                           prefill_s16[0][slot], prefill_r16[0][slot], pos0, taps0, ring0, add0, rows, out0);
        hipLaunchKernelGGL(ring_store_from_fp16_kernel, ring_grid, dim3(256), 0, st0,
                           prefill_s16[0][slot], prefill_r16[0][slot], pos0, ring0, rows - n_keep);
        ck(hipGetLastError(), "moe_fp16_postconv 0");
        ck(hipEventRecord(static_cast<hipEvent_t>(ev_done[0][slot]), st0), "rec done0");

        ck(hipSetDevice(dev[1]), "set1 moe_pc_fp16");
        ck(hipStreamWaitEvent(st1, c0, 0), "wait c0");
        hipLaunchKernelGGL(allreduce_fp16_postconv_kernel, pc_grid, dim3(256), 0, st1,
                           prefill_s16[1][slot], prefill_r16[1][slot], pos1, taps1, ring1, add1, rows, out1);
        hipLaunchKernelGGL(ring_store_from_fp16_kernel, ring_grid, dim3(256), 0, st1,
                           prefill_s16[1][slot], prefill_r16[1][slot], pos1, ring1, rows - n_keep);
        ck(hipGetLastError(), "moe_fp16_postconv 1");
        ck(hipEventRecord(static_cast<hipEvent_t>(ev_done[1][slot]), st1), "rec done1");
    }
    ev_done_armed[slot] = true;
}

}  // namespace basalt::models::inkling2
