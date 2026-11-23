// src/models/inkling2/kernels/tp2_comm.cu - Dual-R9700 P2P AllReduce & head logits synchronization kernels.
#include "basalt/models/inkling2/tp2_comm.hpp"

#include "basalt/log.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace basalt::models::inkling2 {
namespace {

struct P2pSlots {
    float* slots[4] = {};
};

__global__ __launch_bounds__(512)
void tp2_allreduce_push_kernel(const float* __restrict__ src,
                               float* __restrict__ dst,
                               P2pSlots peer_slots,
                               P2pSlots my_slots,
                               uint32_t* __restrict__ seq_d,
                               uint32_t* __restrict__ peer_flag,
                               uint32_t* __restrict__ my_flag,
                               int n_floats) {
    __shared__ uint32_t sh_s;
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        sh_s = ++(*seq_d);
    }
    __syncthreads();
    const uint32_t s = sh_s;
    const int slot = (int) (s & 3u);
    float* __restrict__ pdst = peer_slots.slots[slot];
    const float* __restrict__ msrc = my_slots.slots[slot];

    const int n4 = n_floats >> 2;
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src);
    float4* __restrict__ p4 = reinterpret_cast<float4*>(pdst);
    for (int i = tid; i < n4; i += blockDim.x) {
        p4[i] = s4[i];
    }
    for (int i = (n4 << 2) + tid; i < n_floats; i += blockDim.x) {
        pdst[i] = src[i];
    }
    __syncthreads();
    __threadfence_system();
    if (tid == 0) {
        __hip_atomic_store(peer_flag, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < s) {}
    }
    __syncthreads();

    const float4* __restrict__ m4 = reinterpret_cast<const float4*>(msrc);
    float4* __restrict__ d4 = reinterpret_cast<float4*>(dst);
    for (int i = tid; i < n4; i += blockDim.x) {
        const float4 a = s4[i];
        const float4 b = m4[i];
        d4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    for (int i = (n4 << 2) + tid; i < n_floats; i += blockDim.x) {
        dst[i] = src[i] + msrc[i];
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
    if (cap > 0.f) {
        const float inv = 1.f / cap;
        const int n4 = src_cols >> 2;
        if (idx < n4 && (src_cols & 3) == 0 && (dst_col0 & 3) == 0 && (dst_stride & 3) == 0 && (((uintptr_t) src & 15u) == 0u) &&
            (((uintptr_t) dst & 15u) == 0u)) {
            const float4 v = reinterpret_cast<const float4*>(src + (size_t) r * src_cols)[idx];
            reinterpret_cast<float4*>(dst + (size_t) r * dst_stride + dst_col0)[idx] =
                make_float4(cap * tanhf(v.x * inv), cap * tanhf(v.y * inv), cap * tanhf(v.z * inv), cap * tanhf(v.w * inv));
            return;
        }
        const int tail = (n4 << 2) + idx;
        if ((src_cols & 3) == 0 && (dst_col0 & 3) == 0 && (dst_stride & 3) == 0 && (((uintptr_t) src & 15u) == 0u) &&
            (((uintptr_t) dst & 15u) == 0u)) {
            if (tail < src_cols) dst[(size_t) r * dst_stride + dst_col0 + tail] = cap * tanhf(src[(size_t) r * src_cols + tail] * inv);
        } else if (idx < src_cols) {
            dst[(size_t) r * dst_stride + dst_col0 + idx] = cap * tanhf(src[(size_t) r * src_cols + idx] * inv);
        }
    } else if (idx < src_cols) {
        dst[(size_t) r * dst_stride + dst_col0 + idx] = src[(size_t) r * src_cols + idx];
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
void head_signal_kernel(uint32_t* __restrict__ seq_d, uint32_t* __restrict__ head_flag) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        const uint32_t s = ++(*seq_d);
        __hip_atomic_store(head_flag, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ __launch_bounds__(64)
void head_wait_kernel(uint32_t* __restrict__ seq_d, const uint32_t* __restrict__ head_flag) {
    if (threadIdx.x == 0) {
        const uint32_t s = ++(*seq_d);
        while (__hip_atomic_load(head_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < s) {}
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
void add_f32_fp16_kernel(float* __restrict__ a, const uint16_t* __restrict__ b, int n) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int base = i << 2;
    if (base + 4 <= n) {
        const uint2 b4 = *reinterpret_cast<const uint2*>(b + base);
        using h2 = _Float16 __attribute__((ext_vector_type(2)));
        const h2 h0 = __builtin_bit_cast(h2, b4.x);
        const h2 h1 = __builtin_bit_cast(h2, b4.y);
        float4 va = *reinterpret_cast<const float4*>(a + base);
        va.x += static_cast<float>(h0[0]);
        va.y += static_cast<float>(h0[1]);
        va.z += static_cast<float>(h1[0]);
        va.w += static_cast<float>(h1[1]);
        *reinterpret_cast<float4*>(a + base) = va;
    } else if (base < n) {
        for (int q = 0; q < 4 && base + q < n; ++q) {
            const _Float16 h = __builtin_bit_cast(_Float16, b[base + q]);
            a[base + q] += static_cast<float>(h);
        }
    }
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

    if (hipHostMalloc(reinterpret_cast<void**>(&flag_host), 256, hipHostMallocCoherent | hipHostMallocMapped) != hipSuccess) {
        const hipError_t e = hipGetLastError();
        close();
        return fail_err(e, "hipHostMalloc(flags)", err);
    }
    std::memset(flag_host, 0, 256);
    flag[0] = &flag_host[0];
    flag[1] = &flag_host[16];
    head_flag = &flag_host[32];

    const size_t dec_bytes = (size_t) max_decode_floats * sizeof(float);
    const size_t pf32_bytes = (size_t) max_prefill_floats * sizeof(float);
    const size_t pf16_bytes = (size_t) max_prefill_floats * sizeof(uint16_t);

    for (int r = 0; r < 2; ++r) {
        if (hipSetDevice(dev[r]) != hipSuccess) {
            const hipError_t e = hipGetLastError();
            close();
            return fail_err(e, "setDevice", err);
        }
        for (int s = 0; s < 4; ++s) {
            if (hipExtMallocWithFlags(reinterpret_cast<void**>(&peer_in[r][s]), dec_bytes, hipDeviceMallocUncached) != hipSuccess) {
                const hipError_t e = hipGetLastError();
                close();
                return fail_err(e, "uncached peer_in", err);
            }
        }
        if (hipMalloc(&seq_d[r], 4) != hipSuccess || hipMalloc(&head_seq_d[r], 4) != hipSuccess ||
            hipMemset(seq_d[r], 0, 4) != hipSuccess || hipMemset(head_seq_d[r], 0, 4) != hipSuccess) {
            const hipError_t e = hipGetLastError();
            close();
            return fail_err(e, "seq counters", err);
        }
        for (int slot = 0; slot < 2; ++slot) {
            if (hipMalloc(&prefill_recv[r][slot], pf32_bytes) != hipSuccess ||
                hipMalloc(&prefill_s16[r][slot], pf16_bytes) != hipSuccess ||
                hipMalloc(&prefill_r16[r][slot], pf16_bytes) != hipSuccess) {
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
        }
        if (hipDeviceSynchronize() != hipSuccess) {
            const hipError_t e = hipGetLastError();
            close();
            return fail_err(e, "sync", err);
        }
    }
    prefill_seq = 0;
    ev_done_armed[0] = ev_done_armed[1] = false;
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
            }
            if (seq_d[r]) (void) hipFree(seq_d[r]);
            if (head_seq_d[r]) (void) hipFree(head_seq_d[r]);
            seq_d[r] = head_seq_d[r] = nullptr;
            for (int slot = 0; slot < 2; ++slot) {
                if (prefill_recv[r][slot]) (void) hipFree(prefill_recv[r][slot]);
                if (prefill_s16[r][slot]) (void) hipFree(prefill_s16[r][slot]);
                if (prefill_r16[r][slot]) (void) hipFree(prefill_r16[r][slot]);
                prefill_recv[r][slot] = nullptr;
                prefill_s16[r][slot] = prefill_r16[r][slot] = nullptr;
                if (ev_done[r][slot]) (void) hipEventDestroy(static_cast<hipEvent_t>(ev_done[r][slot]));
                ev_done[r][slot] = nullptr;
                if (ev_copy[r][slot]) (void) hipEventDestroy(static_cast<hipEvent_t>(ev_copy[r][slot]));
                ev_copy[r][slot] = nullptr;
            }
        }
        dev[r] = -1;
    }
    if (flag_host) (void) hipHostFree(flag_host);
    flag_host = nullptr;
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
    hipLaunchKernelGGL(tp2_allreduce_push_kernel, dim3(1), dim3(512), 0, static_cast<hipStream_t>(stream),
                       src, dst, ps, ms, seq_d[rank], flag[peer], flag[rank], n_floats);
    ck(hipGetLastError(), "tp2_allreduce_push");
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
        hipLaunchKernelGGL(head_softcap_scatter_kernel, dim3((unsigned) ((v0 + 255) / 256), (unsigned) head_rows),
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
        hipLaunchKernelGGL(head_softcap_scatter_kernel, dim3((unsigned) ((v1 + 255) / 256), (unsigned) head_rows),
                           dim3(256), 0, s, logits1_compact, gpu0_logits, head_rows, v1, v0, n_vocab, softcap_val);
    }
    ck(hipGetLastError(), "head_push_rank1/scatter");
    hipLaunchKernelGGL(head_signal_kernel, dim3(1), dim3(64), 0, s, head_seq_d[1], head_flag);
    ck(hipGetLastError(), "head_push_rank1/signal");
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

        ck(hipSetDevice(dev[0]), "set0 add16");
        ck(hipStreamWaitEvent(st0, c1, 0), "wait c1");
        hipLaunchKernelGGL(add_f32_fp16_kernel, dim3((unsigned) blks16), dim3(256), 0, st0, buf0, prefill_r16[0][slot], n_floats);
        ck(hipGetLastError(), "add_f32_fp16 0");
        ck(hipEventRecord(static_cast<hipEvent_t>(ev_done[0][slot]), st0), "rec done0");

        ck(hipSetDevice(dev[1]), "set1 add16");
        ck(hipStreamWaitEvent(st1, c0, 0), "wait c0");
        hipLaunchKernelGGL(add_f32_fp16_kernel, dim3((unsigned) blks16), dim3(256), 0, st1, buf1, prefill_r16[1][slot], n_floats);
        ck(hipGetLastError(), "add_f32_fp16 1");
        ck(hipEventRecord(static_cast<hipEvent_t>(ev_done[1][slot]), st1), "rec done1");
    }
    ev_done_armed[slot] = true;
}

}  // namespace basalt::models::inkling2
