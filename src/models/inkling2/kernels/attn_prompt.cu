// src/models/inkling2/kernels/attn_prompt.cu - Inkling 2's prompt attention: a chunk's rows against every key before them,
// flash style on the tensor cores, with each query's relative bias over the last kExtent positions and its sink.
//
// A block takes kPos positions of the chunk and one key/value head. Its rows are the group's three query heads over those
// positions, head-major: warp w owns query head w / kWarpsPerHead of the group at 16 consecutive positions. Keys stream through shared
// memory in tiles of kKeys. S = Q K^T runs on fp16 tensor cores with fp32 accumulation. The relative bias of a warp's rows
// against a tile is one more product, R (the rows' relative states) times the band of the bias table the tile's distances
// span, moved through shared memory into the scores' layout. The softmax is online in fp32 (base 2), O += P V runs on fp16
// tensor cores with fp32 accumulation, and the sink joins the denominator at the end. A key at or after the chunk's first
// position comes from the chunk's own buffer (a full layer's cache, a sliding-window layer's stage), an earlier one from
// the cache (a window ring or the full cache).
#include "basalt/models/inkling2/prompt_kernels.hpp"
#if defined(__HIP_PLATFORM_AMD__)
#include "basalt/kernels/hip_wmma.cuh"
#endif

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::inkling2 {
namespace {

#if defined(__HIP_PLATFORM_AMD__)
constexpr int kPos = 64;                  // positions a block (384 threads, 1 CTA/CU = 12 waves/CU = 6 waves/SIMD)
constexpr int kWarpsPerHead = kPos / 16;  // 16 positions a warp (4 warps/head)
constexpr int kWarps = 3 * kWarpsPerHead; // 12 warps
constexpr int kThreads = kWarps * 32;     // 384 threads
constexpr int kKeys = 32;                 // keys a tile
constexpr int kBand = 96;                 // band rows: kPos + kKeys - 1 = 95 -> 96
constexpr int kBandLd = kRel + 8;         // 24 halves
constexpr int kGCols = 48;                // 16 + kKeys - 1 = 47 -> 48
constexpr int kGLd = 52;                  // 52 halves per warp row; 16*52*2 = 1664 B (16B aligned, >= p_sm 1280 B)
constexpr float kLog2e = 1.4426950408889634f;
static_assert(kBand >= kPos + kKeys - 1 && kGCols >= 16 + kKeys - 1 && kGCols % 8 == 0 && kGLd >= kGCols, "band sizes");

struct KvTile {
    __half k[kKeys][kHeadDim];
    __half v_t[kHeadDim][kKeys];
};
struct Smem {
    KvTile t[2];
    __half band[2][kBand][kBandLd];
    __half gx[kWarps][16][kGLd];
};
static_assert(sizeof(__half) * 16 * (kKeys + 8) <= sizeof(__half) * 16 * kGLd, "p_sm fits inside each warp gx slice");
static_assert((sizeof(__half) * 16 * kGLd) % 16 == 0, "per-warp gx slice stays 16-byte aligned");
static_assert(sizeof(Smem) <= 65536, "Smem fits in 64 KiB CU LDS");
#else
constexpr int kPos = 64;                  // positions a block
constexpr int kWarpsPerHead = kPos / 16;  // 16 positions a warp
constexpr int kWarps = 3 * kWarpsPerHead;
constexpr int kThreads = kWarps * 32;
constexpr int kKeys = 32;                 // keys a tile
constexpr int kLd = kHeadDim + 8;         // padded fp16 row of a key tile (halves): ldmatrix without bank conflicts
constexpr int kBand = 96;                 // band rows: the distances a tile spans for the block (kPos + kKeys - 1)
constexpr int kBandLd = kRel + 8;         // padded band row (halves)
constexpr int kGCols = 48;                // distances a warp's rows span against a tile (16 + kKeys - 1), whole n-tiles
constexpr int kGLd = 55;                  // padded row of the exchanged bias (floats): two-way bank conflicts at most
constexpr float kLog2e = 1.4426950408889634f;
static_assert(kBand >= kPos + kKeys - 1 && kGCols >= 16 + kKeys - 1 && kGCols % 8 == 0 && kGLd >= kGCols, "band sizes");

struct KvTile {
    __half k[kKeys][kLd];
    __half v[kKeys][kLd];
};
// A tile beyond the bias's reach needs neither the band nor the exchange, so the next such tile streams into the
// exchange's room while the block works on the current one.
struct Smem {
    KvTile t0;
    __half band[kBand][kBandLd];
    union {
        struct {
            KvTile t1;
            __half p_sm[kWarps][16][kKeys + 8];
        } f;
        float gx[kWarps][16][kGLd];
    } u;
};
static_assert(sizeof(KvTile) + sizeof(__half) * kWarps * 16 * (kKeys + 8) <= sizeof(float) * kWarps * 16 * kGLd,
              "the second tile and softmax P fit in the exchange");
#endif

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("inkling2 ") + what + ": " + cudaGetErrorString(e));
}

#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ void lds_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait 0xffff" ::: "memory");
#else
    __syncthreads();
#endif
}
__device__ __forceinline__ float fast_exp2f(float x) {
    float r;
    asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}
__device__ __forceinline__ float f32_dpp_xor1(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1, 0xF, 0xF, true));
}
__device__ __forceinline__ float f32_dpp_xor2(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E, 0xF, 0xF, true));
}
__device__ __forceinline__ float f32_swz_xor4(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x101F));
}
__device__ __forceinline__ float f32_swz_xor8(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x201F));
}
__device__ __forceinline__ void half16_max_x8(float (&v)[8]) {
#pragma unroll
    for (int b = 0; b < 8; b += 4) {
#pragma unroll
        for (int i = 0; i < 4; ++i) v[b + i] = fmaxf(v[b + i], f32_dpp_xor1(v[b + i]));
#pragma unroll
        for (int i = 0; i < 4; ++i) v[b + i] = fmaxf(v[b + i], f32_dpp_xor2(v[b + i]));
        float t[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) t[i] = f32_swz_xor4(v[b + i]);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[b + i] = fmaxf(v[b + i], t[i]);
#pragma unroll
        for (int i = 0; i < 4; ++i) t[i] = f32_swz_xor8(v[b + i]);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[b + i] = fmaxf(v[b + i], t[i]);
    }
}
__device__ __forceinline__ float half16_sum(float v) {
    v += f32_dpp_xor1(v);
    v += f32_dpp_xor2(v);
    v += f32_swz_xor4(v);
    v += f32_swz_xor8(v);
    return v;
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
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
#endif
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
// Two E4M3 codes as an fp16 pair (exact on CUDA; hardware v_cvt_pk_f32_fp8 + pack_h2 on gfx1201).
#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ uint32_t e4m3x2_to_h2_lo(uint32_t w) {
    const auto f2 = __builtin_amdgcn_cvt_pk_f32_fp8(w, false);
    return pack_h2(f2[0], f2[1]);
}
__device__ __forceinline__ uint32_t e4m3x2_to_h2_hi(uint32_t w) {
    const auto f2 = __builtin_amdgcn_cvt_pk_f32_fp8(w, true);
    return pack_h2(f2[0], f2[1]);
}
#else
__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint16_t u) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) u, __NV_E4M3);
    return (uint32_t) h.x | ((uint32_t) h.y << 16);
}
#endif

// One tile of keys and values into shared memory: key k0 + j at row j, zero outside [lo, hi].  fp16 tiles are requested
// (cp.async on CUDA, synchronous copy + transpose on HIP), E4M3 tiles converted and stored before the return.
#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ int swz_k(int j, int col8) {
    return (col8 ^ (j & 7)) << 3;
}

__device__ __forceinline__ int swz_vt(int d, int j) {
    return ((j & ~7) ^ ((((d >> 1) ^ (d >> 3)) & 3) << 3)) | (j & 7);
}

__device__ __forceinline__ void store_vt_fp16(KvTile& sm, int d0, int j0, uint32_t (&p)[4]) {
    *reinterpret_cast<uint2*>(&sm.v_t[d0 + 0][swz_vt(d0 + 0, j0)]) =
        make_uint2((p[0] & 0xFFFFu) | (p[1] << 16), (p[2] & 0xFFFFu) | (p[3] << 16));
    *reinterpret_cast<uint2*>(&sm.v_t[d0 + 1][swz_vt(d0 + 1, j0)]) =
        make_uint2((p[0] >> 16) | (p[1] & 0xFFFF0000u), (p[2] >> 16) | (p[3] & 0xFFFF0000u));
}

__device__ __forceinline__ void transpose_store_v_fp16(KvTile& sm, int c, int lane, const uint4& u) {
    const int k_in4 = lane >> 3, c_in8 = lane & 7;
    const int col = ((c & 1) << 6) + (c_in8 << 3);
    uint32_t p[4] = {u.x, u.y, u.z, u.w};
    {
        const bool odd = (k_in4 & 1) != 0;
        const uint32_t s0 = odd ? p[0] : p[1];
        const uint32_t s1 = odd ? p[2] : p[3];
        const uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 8);
        const uint32_t r1 = __shfl_xor_sync(0xffffffffu, s1, 8);
        if (odd) { p[0] = r0; p[2] = r1; } else { p[1] = r0; p[3] = r1; }
    }
    {
        const bool hi2 = (k_in4 & 2) != 0;
        const uint32_t t0 = hi2 ? p[0] : p[2];
        const uint32_t t1 = hi2 ? p[1] : p[3];
        const uint32_t q0 = __shfl_xor_sync(0xffffffffu, t0, 16);
        const uint32_t q1 = __shfl_xor_sync(0xffffffffu, t1, 16);
        if (hi2) { p[0] = q0; p[1] = q1; } else { p[2] = q0; p[3] = q1; }
    }
    const int j0 = (c >> 1) << 2;
    const int d0 = col + (k_in4 << 1);
    store_vt_fp16(sm, d0, j0, p);
}

__device__ __forceinline__ void store_k_fp8(KvTile& sm, int j, int col8, const uint4& u) {
    *reinterpret_cast<uint4*>(&sm.k[j][swz_k(j, col8)]) = make_uint4(
        e4m3x2_to_h2_lo(u.x), e4m3x2_to_h2_hi(u.x),
        e4m3x2_to_h2_lo(u.y), e4m3x2_to_h2_hi(u.y));
    *reinterpret_cast<uint4*>(&sm.k[j][swz_k(j, col8 + 1)]) = make_uint4(
        e4m3x2_to_h2_lo(u.z), e4m3x2_to_h2_hi(u.z),
        e4m3x2_to_h2_lo(u.w), e4m3x2_to_h2_hi(u.w));
}

__device__ __forceinline__ void transpose_store_v_fp8(KvTile& sm, int c, int lane, const uint4& u) {
    const int k_in4 = lane >> 3;
    const int col = (lane & 7) << 4;
    const uint32_t wv[4] = {u.x, u.y, u.z, u.w};
    uint2 a4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) a4[i] = make_uint2(e4m3x2_to_h2_lo(wv[i]), e4m3x2_to_h2_hi(wv[i]));
    {
        const bool odd = (k_in4 & 1) != 0;
        const uint2 s0 = odd ? a4[0] : a4[1];
        const uint2 s1 = odd ? a4[2] : a4[3];
        const uint2 r0 = make_uint2(__shfl_xor_sync(0xffffffffu, s0.x, 8), __shfl_xor_sync(0xffffffffu, s0.y, 8));
        const uint2 r1 = make_uint2(__shfl_xor_sync(0xffffffffu, s1.x, 8), __shfl_xor_sync(0xffffffffu, s1.y, 8));
        if (odd) { a4[0] = r0; a4[2] = r1; } else { a4[1] = r0; a4[3] = r1; }
    }
    {
        const bool hi2 = (k_in4 & 2) != 0;
        const uint2 t0 = hi2 ? a4[0] : a4[2];
        const uint2 t1 = hi2 ? a4[1] : a4[3];
        const uint2 q0 = make_uint2(__shfl_xor_sync(0xffffffffu, t0.x, 16), __shfl_xor_sync(0xffffffffu, t0.y, 16));
        const uint2 q1 = make_uint2(__shfl_xor_sync(0xffffffffu, t1.x, 16), __shfl_xor_sync(0xffffffffu, t1.y, 16));
        if (hi2) { a4[0] = q0; a4[1] = q1; } else { a4[2] = q0; a4[3] = q1; }
    }
    const int d0 = col + (k_in4 << 2);
    const int j0 = c << 2;
    *reinterpret_cast<uint2*>(&sm.v_t[d0 + 0][swz_vt(d0 + 0, j0)]) =
        make_uint2((a4[0].x & 0xFFFFu) | (a4[1].x << 16), (a4[2].x & 0xFFFFu) | (a4[3].x << 16));
    *reinterpret_cast<uint2*>(&sm.v_t[d0 + 1][swz_vt(d0 + 1, j0)]) =
        make_uint2((a4[0].x >> 16) | (a4[1].x & 0xFFFF0000u), (a4[2].x >> 16) | (a4[3].x & 0xFFFF0000u));
    *reinterpret_cast<uint2*>(&sm.v_t[d0 + 2][swz_vt(d0 + 2, j0)]) =
        make_uint2((a4[0].y & 0xFFFFu) | (a4[1].y << 16), (a4[2].y & 0xFFFFu) | (a4[3].y << 16));
    *reinterpret_cast<uint2*>(&sm.v_t[d0 + 3][swz_vt(d0 + 3, j0)]) =
        make_uint2((a4[0].y >> 16) | (a4[1].y & 0xFFFF0000u), (a4[2].y >> 16) | (a4[3].y & 0xFFFF0000u));
}

template <bool FP8>
__device__ __forceinline__ void prefetch_k_fast(const void* k_ca, int kvh_loc, int kvh_stride, int64_t k0,
                                                int w, int lane, uint4& ku0, uint4& ku1) {
    const size_t row_stride = (size_t) kvh_stride * kHeadDim;
    if constexpr (!FP8) {
        const __half* const base = static_cast<const __half*>(k_ca) + ((size_t) k0 * kvh_stride + kvh_loc) * kHeadDim;
        const int j0 = (w << 1) + (lane >> 4), col = (lane & 15) << 3;
        ku0 = *reinterpret_cast<const uint4*>(base + (size_t) j0 * row_stride + col);
        if (w < 4) {
            const int j1 = ((w + 12) << 1) + (lane >> 4);
            ku1 = *reinterpret_cast<const uint4*>(base + (size_t) j1 * row_stride + col);
        }
    } else {
        if (w < 8) {
            const uint8_t* const base = static_cast<const uint8_t*>(k_ca) + ((size_t) k0 * kvh_stride + kvh_loc) * kHeadDim;
            const int j0 = (w << 2) + (lane >> 3), col = (lane & 7) << 4;
            ku0 = *reinterpret_cast<const uint4*>(base + (size_t) j0 * row_stride + col);
        }
    }
}

template <bool FP8>
__device__ __forceinline__ void store_k_fast(KvTile& sm, int w, int lane, const uint4& ku0, const uint4& ku1) {
    if constexpr (!FP8) {
        const int j0 = (w << 1) + (lane >> 4), col = (lane & 15) << 3;
        *reinterpret_cast<uint4*>(&sm.k[j0][swz_k(j0, col >> 3)]) = ku0;
        if (w < 4) {
            const int j1 = ((w + 12) << 1) + (lane >> 4);
            *reinterpret_cast<uint4*>(&sm.k[j1][swz_k(j1, col >> 3)]) = ku1;
        }
    } else {
        if (w < 8) {
            const int j0 = (w << 2) + (lane >> 3), col8 = (lane & 7) << 1;
            store_k_fp8(sm, j0, col8, ku0);
        }
    }
}

template <bool FP8>
__device__ __forceinline__ void prefetch_v_fast(const void* v_ca, int kvh_loc, int kvh_stride, int64_t k0,
                                                int w, int lane, uint4& vu0, uint4& vu1) {
    const size_t row_stride = (size_t) kvh_stride * kHeadDim;
    if constexpr (!FP8) {
        const __half* const base = static_cast<const __half*>(v_ca) + ((size_t) k0 * kvh_stride + kvh_loc) * kHeadDim;
        const int k_in4 = lane >> 3, c_in8 = lane & 7;
        const int j0 = ((w >> 1) << 2) + k_in4, col0 = ((w & 1) << 6) + (c_in8 << 3);
        vu0 = *reinterpret_cast<const uint4*>(base + (size_t) j0 * row_stride + col0);
        if (w >= 8) {
            const int c1 = w + 4;
            const int j1 = ((c1 >> 1) << 2) + k_in4, col1 = ((c1 & 1) << 6) + (c_in8 << 3);
            vu1 = *reinterpret_cast<const uint4*>(base + (size_t) j1 * row_stride + col1);
        }
    } else {
        if (w >= 4) {
            const uint8_t* const base = static_cast<const uint8_t*>(v_ca) + ((size_t) k0 * kvh_stride + kvh_loc) * kHeadDim;
            const int c = w - 4;
            const int j0 = (c << 2) + (lane >> 3), col = (lane & 7) << 4;
            vu0 = *reinterpret_cast<const uint4*>(base + (size_t) j0 * row_stride + col);
        }
    }
}

template <bool FP8>
__device__ __forceinline__ void store_v_fast(KvTile& sm, int w, int lane, const uint4& vu0, const uint4& vu1) {
    if constexpr (!FP8) {
        transpose_store_v_fp16(sm, w, lane, vu0);
        if (w >= 8) transpose_store_v_fp16(sm, w + 4, lane, vu1);
    } else {
        if (w >= 4) transpose_store_v_fp8(sm, w - 4, lane, vu0);
    }
}

template <bool FP8>
__device__ __forceinline__ void load_tile(const void* k_ca, const void* v_ca, const void* k_ch, const void* v_ch,
                                          int kvh_loc, int kvh_stride, int64_t pos0, int64_t cap_ca, int64_t cap_ch,
                                          KvTile& sm, int64_t k0, int64_t lo, int64_t hi, int w, int lane) {
    auto cell_of = [](int64_t key, int64_t cap) -> size_t {
        const uint32_t cap32 = (uint32_t) cap;
        const uint32_t k32 = (uint32_t) key;
        if (k32 < cap32) return (size_t) k32;
        return ((cap32 & (cap32 - 1u)) == 0u) ? (size_t) (k32 & (cap32 - 1u)) : (size_t) (k32 % cap32);
    };
    const int64_t tile_hi = k0 + kKeys - 1;
    const bool all_in = (k0 >= lo && tile_hi <= hi);
    const bool all_fresh = all_in && (k0 >= pos0);
    const bool all_cache = all_in && (tile_hi < pos0);
    const bool use_fast = all_fresh || all_cache;
    const size_t row_stride = (size_t) kvh_stride * kHeadDim;
    const int64_t fast_cap = all_fresh ? cap_ch : cap_ca;
    const size_t fast_cell0 = use_fast ? cell_of(k0, fast_cap) : 0;
    const bool fast_contig = use_fast && (fast_cell0 + (size_t) kKeys <= (size_t) fast_cap);

    if constexpr (!FP8) {
        const __half* const fk_base = all_fresh ? static_cast<const __half*>(k_ch) : static_cast<const __half*>(k_ca);
        const __half* const fv_base = all_fresh ? static_cast<const __half*>(v_ch) : static_cast<const __half*>(v_ca);
        const __half* const fast_k = fk_base + (fast_cell0 * kvh_stride + kvh_loc) * kHeadDim;
        const __half* const fast_v = fv_base + (fast_cell0 * kvh_stride + kvh_loc) * kHeadDim;

        auto load_k_chunk = [&](int c) {
            const int j = (c << 1) + (lane >> 4);
            const int col = (lane & 15) << 3;
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            if (fast_contig) {
                u = *reinterpret_cast<const uint4*>(fast_k + (size_t) j * row_stride + col);
            } else {
                const int64_t key = k0 + j;
                if (key >= lo && key <= hi) {
                    const bool fresh = key >= pos0;
                    const int64_t cap = fresh ? cap_ch : cap_ca;
                    const __half* base = static_cast<const __half*>(fresh ? k_ch : k_ca);
                    u = *reinterpret_cast<const uint4*>(base + (cell_of(key, cap) * kvh_stride + kvh_loc) * kHeadDim + col);
                }
            }
            *reinterpret_cast<uint4*>(&sm.k[j][swz_k(j, col >> 3)]) = u;
        };
        load_k_chunk(w);
        if (w < 4) load_k_chunk(w + 12);

        auto load_v_chunk = [&](int c) {
            const int k_in4 = lane >> 3, c_in8 = lane & 7;
            const int j = ((c >> 1) << 2) + k_in4;
            const int col = ((c & 1) << 6) + (c_in8 << 3);
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            if (fast_contig) {
                u = *reinterpret_cast<const uint4*>(fast_v + (size_t) j * row_stride + col);
            } else {
                const int64_t key = k0 + j;
                if (key >= lo && key <= hi) {
                    const bool fresh = key >= pos0;
                    const int64_t cap = fresh ? cap_ch : cap_ca;
                    const __half* base = static_cast<const __half*>(fresh ? v_ch : v_ca);
                    u = *reinterpret_cast<const uint4*>(base + (cell_of(key, cap) * kvh_stride + kvh_loc) * kHeadDim + col);
                }
            }
            transpose_store_v_fp16(sm, c, lane, u);
        };
        load_v_chunk(w);
        if (w >= 8) load_v_chunk(w + 4);
    } else {
        const uint8_t* const fk_base = all_fresh ? static_cast<const uint8_t*>(k_ch) : static_cast<const uint8_t*>(k_ca);
        const uint8_t* const fv_base = all_fresh ? static_cast<const uint8_t*>(v_ch) : static_cast<const uint8_t*>(v_ca);
        const uint8_t* const fast_k = fk_base + (fast_cell0 * kvh_stride + kvh_loc) * kHeadDim;
        const uint8_t* const fast_v = fv_base + (fast_cell0 * kvh_stride + kvh_loc) * kHeadDim;

        if (w < 8) {
            const int j = (w << 2) + (lane >> 3), col = (lane & 7) << 4;
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            if (fast_contig) {
                u = *reinterpret_cast<const uint4*>(fast_k + (size_t) j * row_stride + col);
            } else {
                const int64_t key = k0 + j;
                if (key >= lo && key <= hi) {
                    const bool fresh = key >= pos0;
                    const int64_t cap = fresh ? cap_ch : cap_ca;
                    const uint8_t* base = static_cast<const uint8_t*>(fresh ? k_ch : k_ca);
                    u = *reinterpret_cast<const uint4*>(base + (cell_of(key, cap) * kvh_stride + kvh_loc) * kHeadDim + col);
                }
            }
            store_k_fp8(sm, j, col >> 3, u);
        }

        if (w >= 4) {
            const int c = w - 4;
            const int j = (c << 2) + (lane >> 3), col = (lane & 7) << 4;
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            if (fast_contig) {
                u = *reinterpret_cast<const uint4*>(fast_v + (size_t) j * row_stride + col);
            } else {
                const int64_t key = k0 + j;
                if (key >= lo && key <= hi) {
                    const bool fresh = key >= pos0;
                    const int64_t cap = fresh ? cap_ch : cap_ca;
                    const uint8_t* base = static_cast<const uint8_t*>(fresh ? v_ch : v_ca);
                    u = *reinterpret_cast<const uint4*>(base + (cell_of(key, cap) * kvh_stride + kvh_loc) * kHeadDim + col);
                }
            }
            transpose_store_v_fp8(sm, c, lane, u);
        }
    }
}
#else
template <bool FP8>
__device__ __forceinline__ void load_tile(const AttnPromptArgs& a, KvTile& sm, int kvh, int64_t k0, int64_t lo, int64_t hi, int tid) {
    if constexpr (!FP8) {
        constexpr int kPieces = kKeys * kHeadDim / 8;   // 16-byte pieces of one tile
        for (int c = tid; c < 2 * kPieces; c += kThreads) {
            const bool isv = c >= kPieces;
            const int rem = isv ? c - kPieces : c;
            const int j = rem / (kHeadDim / 8), col = (rem % (kHeadDim / 8)) * 8;
            const int64_t key = k0 + j;
            const bool ok = key >= lo && key <= hi;
            const bool fresh = key >= a.pos0;
            const int64_t cap = fresh ? a.chunk_cap : a.cap;
            const __half* base = static_cast<const __half*>(fresh ? (isv ? a.v_chunk : a.k_chunk) : (isv ? a.v_cache : a.k_cache));
            const __half* src = base + ((size_t) (ok ? key % cap : 0) * a.kv_heads + kvh) * kHeadDim + col;
            cp16(isv ? &sm.v[j][col] : &sm.k[j][col], src, ok);
        }
    } else {
        constexpr int kPieces = kKeys * kHeadDim / 16;  // 16 codes a piece
        for (int c = tid; c < 2 * kPieces; c += kThreads) {
            const bool isv = c >= kPieces;
            const int rem = isv ? c - kPieces : c;
            const int j = rem / (kHeadDim / 16), col = (rem % (kHeadDim / 16)) * 16;
            const int64_t key = k0 + j;
            const bool ok = key >= lo && key <= hi;
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            if (ok) {
                const bool fresh = key >= a.pos0;
                const int64_t cap = fresh ? a.chunk_cap : a.cap;
                const uint8_t* base = static_cast<const uint8_t*>(fresh ? (isv ? a.v_chunk : a.k_chunk) : (isv ? a.v_cache : a.k_cache));
                u = *reinterpret_cast<const uint4*>(base + ((size_t) (key % cap) * a.kv_heads + kvh) * kHeadDim + col);
            }
            const uint32_t w[4] = {u.x, u.y, u.z, u.w};
            uint32_t h[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                h[2 * i] = e4m3x2_to_h2((uint16_t) (w[i] & 0xFFFFu));
                h[2 * i + 1] = e4m3x2_to_h2((uint16_t) (w[i] >> 16));
            }
            __half* dst = isv ? &sm.v[j][col] : &sm.k[j][col];
            *reinterpret_cast<uint4*>(dst) = make_uint4(h[0], h[1], h[2], h[3]);
            *reinterpret_cast<uint4*>(dst + 8) = make_uint4(h[4], h[5], h[6], h[7]);
        }
    }
}
#endif

template <bool FP8>
#if defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(kThreads, 6) attn_prompt_kernel(const AttnPromptArgs a, const int rows, float* __restrict__ out) {
#else
__global__ void __launch_bounds__(kThreads, 1) attn_prompt_kernel(const AttnPromptArgs a, const int rows, float* __restrict__ out) {
#endif
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
    const int kvh = blockIdx.y;
    const int nh = a.kv_heads * 3;
    const int i0 = (int) (gridDim.x - 1 - blockIdx.x) * kPos;   // the block's first row: the blocks with the most keys first
    const int64_t q0 = a.pos0 + i0;
    const int64_t hi = a.pos0 + min(rows, i0 + kPos) - 1;        // the block's last position: its last key
    const int64_t lo = a.window > 0 ? max((int64_t) 0, q0 - a.window + 1) : 0;   // its first key

#if defined(__HIP_PLATFORM_AMD__)
    using basalt::kernels::hip_wmma::f16x8_t;
    using basalt::kernels::hip_wmma::f32x8_t;
    const int tid = threadIdx.x, lane = tid & 31, w = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int head = kvh * 3 + w / kWarpsPerHead;
    const int jw = (w % kWarpsPerHead) * 16;                     // the warp's first position in the block
    const int64_t pw = q0 + jw;
    const int l16 = lane & 15, hi_l = lane >> 4;
    const int q_row = i0 + jw + l16;
    const int q_safe = q_row < rows ? q_row : 0;

    f16x8_t qf[kHeadDim / 16];
    {
        const float* qp = a.q + ((size_t) q_safe * nh + head) * kHeadDim + hi_l * 8;
#pragma unroll
        for (int kk = 0; kk < kHeadDim / 16; ++kk) {
            const float4 q0v = *reinterpret_cast<const float4*>(qp + 16 * kk);
            const float4 q1v = *reinterpret_cast<const float4*>(qp + 16 * kk + 4);
            const uint4 qh = make_uint4(pack_h2(q0v.x, q0v.y), pack_h2(q0v.z, q0v.w),
                                        pack_h2(q1v.x, q1v.y), pack_h2(q1v.z, q1v.w));
            qf[kk] = __builtin_bit_cast(f16x8_t, qh);
        }
    }

    f32x8_t o[kHeadDim / 16];
#pragma unroll
    for (int nd = 0; nd < kHeadDim / 16; ++nd) o[nd] = f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m[8], l[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        m[e] = -INFINITY;
        l[e] = 0.f;
    }
    const float scale2 = a.scale * kLog2e;
    __half (*gx)[kGLd] = sm.gx[w];
    const auto far = [&](int64_t k0) { return q0 - k0 - (kKeys - 1) >= kExtent; };
    const bool split_kv = (a.k_cache_hi != nullptr);
    const int kvh_stride = split_kv ? (a.kv_heads >> 1) : a.kv_heads;
    const bool hi_kv = split_kv && (kvh >= kvh_stride);
    const int kvh_loc = hi_kv ? (kvh - kvh_stride) : kvh;
    const void* const k_ca = hi_kv ? a.k_cache_hi : a.k_cache;
    const void* const v_ca = hi_kv ? a.v_cache_hi : a.v_cache;
    const void* const k_ch = hi_kv ? a.k_chunk_hi : a.k_chunk;
    const void* const v_ch = hi_kv ? a.v_chunk_hi : a.v_chunk;
    const int64_t first_k0 = (lo / kKeys) * kKeys;
    const bool unified_kv = (k_ch == k_ca && v_ch == v_ca && a.chunk_cap == a.cap);
    const int64_t far_limit = (a.window == 0)
        ? min(min(q0 - (int64_t) kExtent + 1, unified_kv ? (hi + 1) : a.pos0), a.cap)
        : (int64_t) 0;
    const int64_t far_end = (far_limit > first_k0)
        ? (((far_limit - first_k0) / kKeys) * kKeys + first_k0)
        : first_k0;

    int cur = 0;
    if (far_end > first_k0) {
        uint4 ku0, ku1, vu0, vu1;
        prefetch_k_fast<FP8>(k_ca, kvh_loc, kvh_stride, first_k0, w, lane, ku0, ku1);
        prefetch_v_fast<FP8>(v_ca, kvh_loc, kvh_stride, first_k0, w, lane, vu0, vu1);
        store_k_fast<FP8>(sm.t[0], w, lane, ku0, ku1);
        store_v_fast<FP8>(sm.t[0], w, lane, vu0, vu1);
        lds_barrier();

#pragma unroll 1
        for (int64_t k0 = first_k0; k0 < far_end; k0 += kKeys, cur ^= 1) {
            const bool has_next = __builtin_amdgcn_readfirstlane((int) ((k0 + kKeys) < far_end)) != 0;
            const int64_t next_k0 = k0 + kKeys;
            KvTile& kt = sm.t[cur];
            KvTile& kn = sm.t[cur ^ 1];

            uint4 ku0_n, ku1_n;
            if (has_next) prefetch_k_fast<FP8>(k_ca, kvh_loc, kvh_stride, next_k0, w, lane, ku0_n, ku1_n);
            __builtin_amdgcn_sched_barrier(0);

            f32x8_t s[2] = {
                f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
                f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
            };
#pragma unroll
            for (int kk = 0; kk < kHeadDim / 16; ++kk) {
                const int k_col = swz_k(l16, (kk & 3) * 2 + hi_l) + ((kk & 4) << 4);
#pragma unroll
                for (int kt_i = 0; kt_i < 2; ++kt_i) {
                    const int k_row = kt_i * 16 + l16;
                    const f16x8_t kf = __builtin_bit_cast(
                        f16x8_t, *reinterpret_cast<const uint4*>(&kt.k[k_row][k_col]));
                    s[kt_i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qf[kk], kf, s[kt_i]);
                }
                if ((kk & 1) == 1) asm volatile("" : "+v"(s[0]), "+v"(s[1]) :: "memory");
            }
#pragma unroll
            for (int kt_i = 0; kt_i < 2; ++kt_i) {
#pragma unroll
                for (int e = 0; e < 8; ++e) s[kt_i][e] *= scale2;
            }
            if (has_next) store_k_fast<FP8>(kn, w, lane, ku0_n, ku1_n);
            asm volatile("" : "+v"(s[0]), "+v"(s[1]) :: "memory");

            __half (*p_sm)[kKeys + 8] = reinterpret_cast<__half (*)[kKeys + 8]>(gx);
            float mx[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) mx[e] = fmaxf(m[e], fmaxf(s[0][e], s[1][e]));
            half16_max_x8(mx);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float ce = (mx[e] == m[e]) ? 1.f : fast_exp2f(m[e] - mx[e]);
                m[e] = mx[e];
                const float p0 = fast_exp2f(s[0][e] - mx[e]);
                const float p1 = fast_exp2f(s[1][e] - mx[e]);
                l[e] = l[e] * ce + (p0 + p1);
                const int p_swz = hi_l << 4;
                p_sm[hi_l * 8 + e][l16 ^ p_swz] = __float2half_rn(p0);
                p_sm[hi_l * 8 + e][(16 + l16) ^ p_swz] = __float2half_rn(p1);
                if (ce != 1.f) {
#pragma unroll
                    for (int nd = 0; nd < kHeadDim / 16; ++nd) o[nd][e] *= ce;
                }
            }
            __syncwarp();
            asm volatile("" ::: "memory");

            uint4 vu0_n, vu1_n;
            if (has_next) prefetch_v_fast<FP8>(v_ca, kvh_loc, kvh_stride, next_k0, w, lane, vu0_n, vu1_n);
            __builtin_amdgcn_sched_barrier(0);

            const int p_rswz = (l16 & 8) << 1;
            {
                const f16x8_t pf0 = __builtin_bit_cast(f16x8_t, *reinterpret_cast<const uint4*>(&p_sm[l16][(hi_l * 8) ^ p_rswz]));
#pragma unroll
                for (int nd = 0; nd < 4; ++nd) {
                    const int vd = nd * 16 + l16;
                    const f16x8_t vf0 = __builtin_bit_cast(f16x8_t, *reinterpret_cast<const uint4*>(&kt.v_t[vd][swz_vt(vd, hi_l * 8)]));
                    o[nd] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pf0, vf0, o[nd]);
                }
                asm volatile("" : "+v"(o[0]), "+v"(o[1]), "+v"(o[2]), "+v"(o[3]) :: "memory");
#pragma unroll
                for (int nd = 4; nd < kHeadDim / 16; ++nd) {
                    const int vd = nd * 16 + l16;
                    const f16x8_t vf0 = __builtin_bit_cast(f16x8_t, *reinterpret_cast<const uint4*>(&kt.v_t[vd][swz_vt(vd, hi_l * 8)]));
                    o[nd] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pf0, vf0, o[nd]);
                }
                asm volatile("" : "+v"(o[4]), "+v"(o[5]), "+v"(o[6]), "+v"(o[7]) :: "memory");
            }
            {
                const f16x8_t pf1 = __builtin_bit_cast(f16x8_t, *reinterpret_cast<const uint4*>(&p_sm[l16][(16 + hi_l * 8) ^ p_rswz]));
#pragma unroll
                for (int nd = 0; nd < 4; ++nd) {
                    const int vd = nd * 16 + l16;
                    const f16x8_t vf1 = __builtin_bit_cast(f16x8_t, *reinterpret_cast<const uint4*>(&kt.v_t[vd][swz_vt(vd, 16 + hi_l * 8)]));
                    o[nd] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pf1, vf1, o[nd]);
                }
                asm volatile("" : "+v"(o[0]), "+v"(o[1]), "+v"(o[2]), "+v"(o[3]) :: "memory");
#pragma unroll
                for (int nd = 4; nd < kHeadDim / 16; ++nd) {
                    const int vd = nd * 16 + l16;
                    const f16x8_t vf1 = __builtin_bit_cast(f16x8_t, *reinterpret_cast<const uint4*>(&kt.v_t[vd][swz_vt(vd, 16 + hi_l * 8)]));
                    o[nd] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pf1, vf1, o[nd]);
                }
                asm volatile("" : "+v"(o[0]), "+v"(o[1]), "+v"(o[2]), "+v"(o[3]), "+v"(o[4]), "+v"(o[5]), "+v"(o[6]), "+v"(o[7]) :: "memory");
            }

            if (has_next) {
                store_v_fast<FP8>(kn, w, lane, vu0_n, vu1_n);
                lds_barrier();
            }
        }
        lds_barrier();
    }

    f16x8_t rf;
    {
        const float* rp = a.r + ((size_t) q_safe * nh + head) * kRel + hi_l * 8;
        const float4 r0v = *reinterpret_cast<const float4*>(rp);
        const float4 r1v = *reinterpret_cast<const float4*>(rp + 4);
        const uint4 rh = make_uint4(pack_h2(r0v.x, r0v.y), pack_h2(r0v.z, r0v.w),
                                    pack_h2(r1v.x, r1v.y), pack_h2(r1v.z, r1v.w));
        rf = __builtin_bit_cast(f16x8_t, rh);
    }

    static_assert(kThreads == 4 * kBand && kRel == 16, "division-free rel_table loader geometry");
    const int band_t0 = tid / kBand;
    const int band_b = tid - band_t0 * kBand;
    auto load_band = [&](int slot, int64_t kt0) {
        const int64_t d = q0 - kt0 - (kKeys - 1) + band_b;
        if (d >= 0 && d < kExtent) {
            const float* rt = a.rel_table + (size_t) band_t0 * kExtent + d;
            const float v0 = rt[0];
            const float v1 = rt[(size_t) 4 * kExtent];
            const float v2 = rt[(size_t) 8 * kExtent];
            const float v3 = rt[(size_t) 12 * kExtent];
            sm.band[slot][band_b][band_t0 + 0] = __float2half_rn(v0);
            sm.band[slot][band_b][band_t0 + 4] = __float2half_rn(v1);
            sm.band[slot][band_b][band_t0 + 8] = __float2half_rn(v2);
            sm.band[slot][band_b][band_t0 + 12] = __float2half_rn(v3);
        } else {
            const __half z = __float2half_rn(0.f);
            sm.band[slot][band_b][band_t0 + 0] = z;
            sm.band[slot][band_b][band_t0 + 4] = z;
            sm.band[slot][band_b][band_t0 + 8] = z;
            sm.band[slot][band_b][band_t0 + 12] = z;
        }
    };
    auto cell_of_near = [](int64_t key, int64_t cap) -> size_t {
        const uint32_t cap32 = (uint32_t) cap;
        const uint32_t k32 = (uint32_t) key;
        if (k32 < cap32) return (size_t) k32;
        return ((cap32 & (cap32 - 1u)) == 0u) ? (size_t) (k32 & (cap32 - 1u)) : (size_t) (k32 % cap32);
    };
    auto check_fast_near = [&](int64_t kt0, size_t& out_cell0, bool& out_fresh) -> bool {
        const int64_t tile_hi = kt0 + kKeys - 1;
        const bool all_in = (kt0 >= lo && tile_hi <= hi);
        const bool all_fresh = all_in && (kt0 >= a.pos0);
        const bool all_cache = all_in && (tile_hi < a.pos0);
        const bool use_fast = all_fresh || all_cache;
        const int64_t fast_cap = all_fresh ? a.chunk_cap : a.cap;
        const size_t c0 = use_fast ? cell_of_near(kt0, fast_cap) : (size_t) 0;
        const bool ok = __builtin_amdgcn_readfirstlane((int) (use_fast && (c0 + (size_t) kKeys <= (size_t) fast_cap))) != 0;
        out_cell0 = c0;
        out_fresh = __builtin_amdgcn_readfirstlane((int) all_fresh) != 0;
        return ok;
    };

    if (far_end <= hi) {
        load_tile<FP8>(k_ca, v_ca, k_ch, v_ch, kvh_loc, kvh_stride, a.pos0, a.cap, a.chunk_cap, sm.t[cur], far_end, lo, hi,
                       w, lane);
        if (!far(far_end)) load_band(cur, far_end);
        lds_barrier();

#pragma unroll 1
        for (int64_t k0 = far_end; k0 <= hi; k0 += kKeys, cur ^= 1) {
            const bool has_next = __builtin_amdgcn_readfirstlane((int) ((k0 + kKeys) <= hi)) != 0;
            const int64_t next_k0 = k0 + kKeys;
            size_t next_cell0 = 0;
            bool next_fresh = false;
            const bool next_fast = __builtin_amdgcn_readfirstlane((int) (has_next ? check_fast_near(next_k0, next_cell0, next_fresh) : false)) != 0;
            const bool next_near = __builtin_amdgcn_readfirstlane((int) (has_next && !far(next_k0))) != 0;
            const int64_t p_first = pw, p_last = pw + 15;
            const bool active_warp = __builtin_amdgcn_readfirstlane((int) !(k0 > p_last || (a.window > 0 && k0 + kKeys - 1 <= p_first - a.window))) != 0;

            KvTile& kt = sm.t[cur];
            KvTile& kn = sm.t[cur ^ 1];

            uint4 ku0_n = make_uint4(0u, 0u, 0u, 0u), ku1_n = make_uint4(0u, 0u, 0u, 0u);
            if (next_fast) {
                prefetch_k_fast<FP8>(next_fresh ? k_ch : k_ca, kvh_loc, kvh_stride, (int64_t) next_cell0, w, lane,
                                     ku0_n, ku1_n);
                __builtin_amdgcn_sched_barrier(0);
            }

            f32x8_t s[2] = {
                f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
                f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
            };
            if (active_warp) {
#pragma unroll
                for (int kk = 0; kk < kHeadDim / 16; ++kk) {
                    const int k_col = swz_k(l16, (kk & 3) * 2 + hi_l) + ((kk & 4) << 4);
#pragma unroll
                    for (int kt_i = 0; kt_i < 2; ++kt_i) {
                        const int k_row = kt_i * 16 + l16;
                        const f16x8_t kf = __builtin_bit_cast(
                            f16x8_t, *reinterpret_cast<const uint4*>(&kt.k[k_row][k_col]));
                        s[kt_i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qf[kk], kf, s[kt_i]);
                    }
                    if ((kk & 1) == 1) asm volatile("" : "+v"(s[0]), "+v"(s[1]) :: "memory");
                }
            }

            if (next_fast) store_k_fast<FP8>(kn, w, lane, ku0_n, ku1_n);
            if (active_warp) asm volatile("" : "+v"(s[0]), "+v"(s[1]) :: "memory");

            __half (*p_sm)[kKeys + 8] = reinterpret_cast<__half (*)[kKeys + 8]>(gx);
            if (active_warp) {
                if (p_first - (k0 + kKeys - 1) < kExtent) {
                    const f32x8_t zero8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int nt = 0; nt < kGCols / 16; ++nt) {
                        const f16x8_t bf = __builtin_bit_cast(f16x8_t, *reinterpret_cast<const uint4*>(&sm.band[cur][jw + nt * 16 + l16][hi_l * 8]));
                        const f32x8_t ga = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(rf, bf, zero8);
#pragma unroll
                        for (int e = 0; e < 8; ++e) gx[hi_l * 8 + e][nt * 16 + l16] = __float2half_rn(ga[e]);
                    }
                    __syncwarp();
#pragma unroll
                    for (int kt_i = 0; kt_i < 2; ++kt_i) {
                        const int kk = kt_i * 16 + l16;
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int j = hi_l * 8 + e;
                            s[kt_i][e] = fmaf(s[kt_i][e], scale2, __half2float(gx[j][j - kk + kKeys - 1]) * kLog2e);
                        }
                    }
                    __syncwarp();
                } else {
#pragma unroll
                    for (int kt_i = 0; kt_i < 2; ++kt_i) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) s[kt_i][e] *= scale2;
                    }
                }

                const bool whole = k0 + kKeys - 1 <= p_first && (a.window <= 0 || k0 > p_last - a.window);
                if (!whole) {
                    const int64_t k0_rel = k0 - pw;
                    const int64_t k0_win = k0_rel + (int64_t) a.window;
                    const int lane_off = l16 - hi_l * 8;
#pragma unroll
                    for (int kt_i = 0; kt_i < 2; ++kt_i) {
                        const int64_t dk = k0_rel + (kt_i * 16 + lane_off);
                        const int64_t dw = k0_win + (kt_i * 16 + lane_off);
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            if (dk > e || (a.window > 0 && dw <= e)) s[kt_i][e] = -INFINITY;
                        }
                    }
                }

                float mx[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) mx[e] = fmaxf(m[e], fmaxf(s[0][e], s[1][e]));
                half16_max_x8(mx);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float ce = (mx[e] == -INFINITY || mx[e] == m[e]) ? 1.f : fast_exp2f(m[e] - mx[e]);
                    m[e] = mx[e];
                    const float p0 = s[0][e] == -INFINITY ? 0.f : fast_exp2f(s[0][e] - mx[e]);
                    const float p1 = s[1][e] == -INFINITY ? 0.f : fast_exp2f(s[1][e] - mx[e]);
                    l[e] = l[e] * ce + (p0 + p1);
                    const int p_swz = hi_l << 4;
                    p_sm[hi_l * 8 + e][l16 ^ p_swz] = __float2half_rn(p0);
                    p_sm[hi_l * 8 + e][(16 + l16) ^ p_swz] = __float2half_rn(p1);
                    if (ce != 1.f) {
#pragma unroll
                        for (int nd = 0; nd < kHeadDim / 16; ++nd) o[nd][e] *= ce;
                    }
                }
                __syncwarp();
                asm volatile("" ::: "memory");
            }

            uint4 vu0_n = make_uint4(0u, 0u, 0u, 0u), vu1_n = make_uint4(0u, 0u, 0u, 0u);
            if (next_fast) {
                prefetch_v_fast<FP8>(next_fresh ? v_ch : v_ca, kvh_loc, kvh_stride, (int64_t) next_cell0, w, lane,
                                     vu0_n, vu1_n);
                __builtin_amdgcn_sched_barrier(0);
            }

            if (active_warp) {
                const int p_rswz = (l16 & 8) << 1;
                {
                    const f16x8_t pf0 = __builtin_bit_cast(f16x8_t, *reinterpret_cast<const uint4*>(&p_sm[l16][(hi_l * 8) ^ p_rswz]));
#pragma unroll
                    for (int nd = 0; nd < 4; ++nd) {
                        const int vd = nd * 16 + l16;
                        const f16x8_t vf0 = __builtin_bit_cast(f16x8_t, *reinterpret_cast<const uint4*>(&kt.v_t[vd][swz_vt(vd, hi_l * 8)]));
                        o[nd] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pf0, vf0, o[nd]);
                    }
                    asm volatile("" : "+v"(o[0]), "+v"(o[1]), "+v"(o[2]), "+v"(o[3]) :: "memory");
#pragma unroll
                    for (int nd = 4; nd < kHeadDim / 16; ++nd) {
                        const int vd = nd * 16 + l16;
                        const f16x8_t vf0 = __builtin_bit_cast(f16x8_t, *reinterpret_cast<const uint4*>(&kt.v_t[vd][swz_vt(vd, hi_l * 8)]));
                        o[nd] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pf0, vf0, o[nd]);
                    }
                    asm volatile("" : "+v"(o[4]), "+v"(o[5]), "+v"(o[6]), "+v"(o[7]) :: "memory");
                }
                {
                    const f16x8_t pf1 = __builtin_bit_cast(f16x8_t, *reinterpret_cast<const uint4*>(&p_sm[l16][(16 + hi_l * 8) ^ p_rswz]));
#pragma unroll
                    for (int nd = 0; nd < 4; ++nd) {
                        const int vd = nd * 16 + l16;
                        const f16x8_t vf1 = __builtin_bit_cast(f16x8_t, *reinterpret_cast<const uint4*>(&kt.v_t[vd][swz_vt(vd, 16 + hi_l * 8)]));
                        o[nd] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pf1, vf1, o[nd]);
                    }
                    asm volatile("" : "+v"(o[0]), "+v"(o[1]), "+v"(o[2]), "+v"(o[3]) :: "memory");
#pragma unroll
                    for (int nd = 4; nd < kHeadDim / 16; ++nd) {
                        const int vd = nd * 16 + l16;
                        const f16x8_t vf1 = __builtin_bit_cast(f16x8_t, *reinterpret_cast<const uint4*>(&kt.v_t[vd][swz_vt(vd, 16 + hi_l * 8)]));
                        o[nd] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pf1, vf1, o[nd]);
                    }
                    asm volatile("" : "+v"(o[0]), "+v"(o[1]), "+v"(o[2]), "+v"(o[3]), "+v"(o[4]), "+v"(o[5]), "+v"(o[6]), "+v"(o[7]) :: "memory");
                }
            }

            if (has_next) {
                if (next_fast) {
                    store_v_fast<FP8>(kn, w, lane, vu0_n, vu1_n);
                } else {
                    load_tile<FP8>(k_ca, v_ca, k_ch, v_ch, kvh_loc, kvh_stride, a.pos0, a.cap, a.chunk_cap, kn,
                                   next_k0, lo, hi, w, lane);
                }
                if (next_near) load_band(cur ^ 1, next_k0);
                lds_barrier();
            }
        }
    }

#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int row = i0 + jw + hi_l * 8 + e;
        const bool valid = row < rows;
        const float le = half16_sum(l[e]);
        const float se = valid ? a.sink[(size_t) row * nh + head] * kLog2e : 0.f;
        const float mx = fmaxf(m[e], se);
        const float fe = exp2f(m[e] - mx);
        const float inv = fe / (le * fe + exp2f(se - mx));
        if (valid) {
            float* dst_row = out + ((size_t) row * nh + head) * kHeadDim + l16;
#pragma unroll
            for (int nd = 0; nd < kHeadDim / 16; ++nd) dst_row[nd * 16] = o[nd][e] * inv;
        }
    }
#else
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int head = kvh * 3 + w / kWarpsPerHead;
    const int jw = (w % kWarpsPerHead) * 16;                     // the warp's first position in the block
    const int64_t pw = q0 + jw;
    const int g = lane >> 2, tq = lane & 3;
    const int ia = i0 + jw + g, ib = ia + 8;                     // the thread's two rows
    const bool va = ia < rows, vb = ib < rows;

    // the rows' queries and relative states as fp16 fragments (rows past the chunk read row 0 and are never stored)
    uint32_t qf[kHeadDim / 16][4], rf[4];
    {
        const float* qa = a.q + ((size_t) (va ? ia : 0) * nh + head) * kHeadDim + 2 * tq;
        const float* qb = a.q + ((size_t) (vb ? ib : 0) * nh + head) * kHeadDim + 2 * tq;
#pragma unroll
        for (int kk = 0; kk < kHeadDim / 16; ++kk) {
            const float2 x0 = *reinterpret_cast<const float2*>(qa + 16 * kk);
            const float2 x1 = *reinterpret_cast<const float2*>(qb + 16 * kk);
            const float2 x2 = *reinterpret_cast<const float2*>(qa + 16 * kk + 8);
            const float2 x3 = *reinterpret_cast<const float2*>(qb + 16 * kk + 8);
            qf[kk][0] = pack_h2(x0.x, x0.y);
            qf[kk][1] = pack_h2(x1.x, x1.y);
            qf[kk][2] = pack_h2(x2.x, x2.y);
            qf[kk][3] = pack_h2(x3.x, x3.y);
        }
        const float* ra = a.r + ((size_t) (va ? ia : 0) * nh + head) * kRel + 2 * tq;
        const float* rb = a.r + ((size_t) (vb ? ib : 0) * nh + head) * kRel + 2 * tq;
        rf[0] = pack_h2(ra[0], ra[1]);
        rf[1] = pack_h2(rb[0], rb[1]);
        rf[2] = pack_h2(ra[8], ra[9]);
        rf[3] = pack_h2(rb[8], rb[9]);
    }

    float o[kHeadDim / 8][4];
#pragma unroll
    for (int n = 0; n < kHeadDim / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m_a = -INFINITY, m_b = -INFINITY, l_a = 0.f, l_b = 0.f;
    const float scale2 = a.scale * kLog2e;
    float (*gx)[kGLd] = sm.u.gx[w];

    // a tile is far when no distance of the block's rows to its keys reaches below kExtent: no bias, no band, no exchange
    const auto far = [&](int64_t k0) { return q0 - k0 - (kKeys - 1) >= kExtent; };
    int cur = 0;          // the room the current tile is in (1: the exchange's)
    bool ready = false;   // the current tile was requested during the tile before
    for (int64_t k0 = lo / kKeys * kKeys; k0 <= hi; k0 += kKeys) {
        __syncthreads();   // every warp is done with the previous tile
        if (!ready) {
            cur = 0;
            load_tile<FP8>(a, sm.t0, kvh, k0, lo, hi, tid);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }
        // a far tile followed by a far tile: the next one is requested into the other room before this one is used
        const bool next = !FP8 && far(k0) && k0 + kKeys <= hi && far(k0 + kKeys);
        if (next) {
            load_tile<FP8>(a, cur ? sm.t0 : sm.u.t1, kvh, k0 + kKeys, lo, hi, tid);
            asm volatile("cp.async.commit_group;\ncp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        const KvTile& kt = cur ? sm.u.t1 : sm.t0;
        ready = next;
        if (next) cur ^= 1;
        // the bias band: row b holds the table's column d = q0 - k0 - (kKeys - 1) + b, zero outside [0, kExtent)
        if (!far(k0))
            for (int idx = tid; idx < kBand * kRel; idx += kThreads) {
                const int t = idx / kBand, b = idx % kBand;
                const int64_t d = q0 - k0 - (kKeys - 1) + b;
                sm.band[b][t] = __float2half_rn(d >= 0 && d < kExtent ? a.rel_table[(size_t) t * kExtent + d] : 0.f);
            }
        __syncthreads();

        // a warp none of whose rows sees a key of the tile skips it; one whose rows see every key needs no mask
        const int64_t p_first = pw, p_last = pw + 15;
        if (k0 > p_last || (a.window > 0 && k0 + kKeys - 1 <= p_first - a.window)) continue;
        const bool whole = k0 + kKeys - 1 <= p_first && (a.window <= 0 || k0 > p_last - a.window);

        // S = Q K^T
        float s[kKeys / 8][4];
#pragma unroll
        for (int n = 0; n < kKeys / 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < kHeadDim / 16; ++kk) {
#pragma unroll
            for (int n = 0; n < kKeys / 8; n += 2) {
                unsigned b0, b1, b2, b3;
                ldsm_x4(b0, b1, b2, b3, &kt.k[n * 8 + (lane & 7) + ((lane >> 4) << 3)][kk * 16 + ((lane >> 3) & 1) * 8]);
                mma16816(s[n], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], b0, b1);
                mma16816(s[n + 1], qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], b2, b3);
            }
        }
        // the scores in base 2 with the bias: G[j][c] = r_j . table[:, pw - k0 - (kKeys - 1) + c] for the warp's rows j,
        // and key k0 + kk of row j sits at c = j - kk + kKeys - 1
        if (p_first - (k0 + kKeys - 1) < kExtent) {
            float ga[kGCols / 8][4];
#pragma unroll
            for (int nt = 0; nt < kGCols / 8; ++nt) {
                ga[nt][0] = ga[nt][1] = ga[nt][2] = ga[nt][3] = 0.f;
                unsigned b0, b1;
                ldsm_x2(b0, b1, &sm.band[jw + nt * 8 + (lane & 7)][((lane >> 3) & 1) * 8]);
                mma16816(ga[nt], rf[0], rf[1], rf[2], rf[3], b0, b1);
            }
#pragma unroll
            for (int nt = 0; nt < kGCols / 8; ++nt) {
                gx[g][nt * 8 + 2 * tq] = ga[nt][0];
                gx[g][nt * 8 + 2 * tq + 1] = ga[nt][1];
                gx[g + 8][nt * 8 + 2 * tq] = ga[nt][2];
                gx[g + 8][nt * 8 + 2 * tq + 1] = ga[nt][3];
            }
            __syncwarp();
#pragma unroll
            for (int n = 0; n < kKeys / 8; ++n)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int j = g + (e >> 1) * 8, kk = n * 8 + 2 * tq + (e & 1);
                    s[n][e] = fmaf(s[n][e], scale2, gx[j][j - kk + kKeys - 1] * kLog2e);
                }
            __syncwarp();
        } else {
#pragma unroll
            for (int n = 0; n < kKeys / 8; ++n)
#pragma unroll
                for (int e = 0; e < 4; ++e) s[n][e] *= scale2;
        }
        if (!whole) {
#pragma unroll
            for (int n = 0; n < kKeys / 8; ++n)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int64_t key = k0 + n * 8 + 2 * tq + (e & 1), p = pw + g + (e >> 1) * 8;
                    if (key > p || (a.window > 0 && key <= p - a.window)) s[n][e] = -INFINITY;
                }
        }
        // the online softmax: rows a (s[n][0..1]) and b (s[n][2..3])
        float mx_a = m_a, mx_b = m_b;
#pragma unroll
        for (int n = 0; n < kKeys / 8; ++n) {
            mx_a = fmaxf(mx_a, fmaxf(s[n][0], s[n][1]));
            mx_b = fmaxf(mx_b, fmaxf(s[n][2], s[n][3]));
        }
        mx_a = quad_max(mx_a);
        mx_b = quad_max(mx_b);
        const float ca = mx_a == -INFINITY ? 1.f : exp2f(m_a - mx_a), cb = mx_b == -INFINITY ? 1.f : exp2f(m_b - mx_b);
        m_a = mx_a;
        m_b = mx_b;
        float ps_a = 0.f, ps_b = 0.f;
#pragma unroll
        for (int n = 0; n < kKeys / 8; ++n) {
            s[n][0] = s[n][0] == -INFINITY ? 0.f : exp2f(s[n][0] - m_a);
            s[n][1] = s[n][1] == -INFINITY ? 0.f : exp2f(s[n][1] - m_a);
            s[n][2] = s[n][2] == -INFINITY ? 0.f : exp2f(s[n][2] - m_b);
            s[n][3] = s[n][3] == -INFINITY ? 0.f : exp2f(s[n][3] - m_b);
            ps_a += s[n][0] + s[n][1];
            ps_b += s[n][2] + s[n][3];
        }
        l_a = l_a * ca + ps_a;
        l_b = l_b * cb + ps_b;
#pragma unroll
        for (int n = 0; n < kHeadDim / 8; ++n) {
            o[n][0] *= ca;
            o[n][1] *= ca;
            o[n][2] *= cb;
            o[n][3] *= cb;
        }
        // O += P V
        unsigned pf[kKeys / 16][4];
#pragma unroll
        for (int j = 0; j < kKeys / 16; ++j) {
            pf[j][0] = pack_h2(s[2 * j][0], s[2 * j][1]);
            pf[j][1] = pack_h2(s[2 * j][2], s[2 * j][3]);
            pf[j][2] = pack_h2(s[2 * j + 1][0], s[2 * j + 1][1]);
            pf[j][3] = pack_h2(s[2 * j + 1][2], s[2 * j + 1][3]);
        }
#pragma unroll
        for (int n = 0; n < kHeadDim / 8; n += 2)
#pragma unroll
            for (int j = 0; j < kKeys / 16; ++j) {
                unsigned b0, b1, b2, b3;
                ldsm_x4_t(b0, b1, b2, b3, &kt.v[j * 16 + (lane & 15)][n * 8 + (lane >> 4) * 8]);
                mma16816(o[n], pf[j][0], pf[j][1], pf[j][2], pf[j][3], b0, b1);
                mma16816(o[n + 1], pf[j][0], pf[j][1], pf[j][2], pf[j][3], b2, b3);
            }
    }

    // the sink beside the keys, then the rows out
    l_a = quad_sum(l_a);
    l_b = quad_sum(l_b);
    const float sa = va ? a.sink[(size_t) ia * nh + head] * kLog2e : 0.f;
    const float sb = vb ? a.sink[(size_t) ib * nh + head] * kLog2e : 0.f;
    const float ma = fmaxf(m_a, sa), mb = fmaxf(m_b, sb);
    const float fa = exp2f(m_a - ma), fb = exp2f(m_b - mb);
    const float inv_a = fa / (l_a * fa + exp2f(sa - ma)), inv_b = fb / (l_b * fb + exp2f(sb - mb));
#pragma unroll
    for (int n = 0; n < kHeadDim / 8; ++n) {
        const int col = n * 8 + 2 * tq;
        if (va) *reinterpret_cast<float2*>(out + ((size_t) ia * nh + head) * kHeadDim + col) = make_float2(o[n][0] * inv_a, o[n][1] * inv_a);
        if (vb) *reinterpret_cast<float2*>(out + ((size_t) ib * nh + head) * kHeadDim + col) = make_float2(o[n][2] * inv_b, o[n][3] * inv_b);
    }
#endif
}

}  // namespace

void attention_prompt(const AttnPromptArgs& a, int rows, float* out, void* stream) {
    if (rows <= 0) return;
    const dim3 grid((unsigned) ((rows + kPos - 1) / kPos), (unsigned) a.kv_heads);
    cudaStream_t s = (cudaStream_t) stream;
    static bool sized[8] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 8 && !sized[dev]) {
        cudaFuncSetAttribute(attn_prompt_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem));
        cudaFuncSetAttribute(attn_prompt_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem));
        sized[dev] = true;
    }
    if (a.fp8) attn_prompt_kernel<true><<<grid, kThreads, sizeof(Smem), s>>>(a, rows, out);
    else attn_prompt_kernel<false><<<grid, kThreads, sizeof(Smem), s>>>(a, rows, out);
    check("attention_prompt");
}

}  // namespace basalt::models::inkling2
