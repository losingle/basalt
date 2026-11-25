// src/models/inkling2/tp2_kv_transfer_test.cpp - Dual-GPU TP2 & 1-GPU KV save/restore bit-exact regression test.
// Verifies bit-exact equivalence between the double-buffered pinned + multi-threaded fast transfer path and the
// legacy/reference cell-interleaved layout across fp16 (elem=2) and fp8 (elem=1) formats and edge cell counts
// (1, 77, 4097, 32769), including unaligned ConversationBuffer segment boundaries. Exit 77 if < 2 GPUs or !BASALT_HIP.
#include "basalt/core/conversation_buffer.hpp"
#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace basalt::models::inkling2 {

struct KvXferStaging;
KvXferStaging* kv_xfer_staging_create();
void kv_xfer_staging_destroy(KvXferStaging* st);

bool kv_xfer_save_tp2_fast(
    KvXferStaging* st, int dev0, int dev1, void* stream0, void* stream1,
    const void* const* d0_ptrs, const void* const* d1_ptrs,
    core::ConversationBuffer* const* dst_bufs, size_t n_bufs,
    int64_t positions, size_t half_cell_bytes);

bool kv_xfer_restore_tp2_fast(
    KvXferStaging* st, int dev0, int dev1, void* stream0, void* stream1,
    void* const* d0_ptrs, void* const* d1_ptrs,
    const core::ConversationBuffer* const* src_bufs, size_t n_bufs,
    int64_t positions, size_t half_cell_bytes);

bool kv_xfer_save_tp2_legacy(
    int dev0, int dev1,
    const void* const* d0_ptrs, const void* const* d1_ptrs,
    core::ConversationBuffer* const* dst_bufs, size_t n_bufs,
    int64_t positions, size_t half_cell_bytes);

bool kv_xfer_restore_tp2_legacy(
    int dev0, int dev1,
    void* const* d0_ptrs, void* const* d1_ptrs,
    const core::ConversationBuffer* const* src_bufs, size_t n_bufs,
    int64_t positions, size_t half_cell_bytes);

bool kv_xfer_save_1gpu_fast(
    KvXferStaging* st, int dev0, void* stream0,
    const void* const* d0_ptrs,
    core::ConversationBuffer* const* dst_bufs, size_t n_bufs,
    int64_t positions, size_t cell_bytes);

bool kv_xfer_restore_1gpu_fast(
    KvXferStaging* st, int dev0, void* stream0,
    void* const* d0_ptrs,
    const core::ConversationBuffer* const* src_bufs, size_t n_bufs,
    int64_t positions, size_t cell_bytes);

}  // namespace basalt::models::inkling2

using namespace basalt::models::inkling2;
using basalt::core::ConversationBuffer;

namespace {

#define CHECK_CUDA(call)                                                               \
    do {                                                                               \
        const cudaError_t _e = (call);                                                 \
        if (_e != cudaSuccess) {                                                       \
            std::fprintf(stderr, "tp2_kv_transfer_test CUDA/HIP error %s:%d: %s\n",    \
                         __FILE__, __LINE__, cudaGetErrorString(_e));                  \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

int failures = 0;

void check_cond(const char* what, bool ok) {
    std::printf("%-56s %s\n", what, ok ? "ok" : "FAIL");
    failures += !ok;
}

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

std::vector<uint8_t> make_bytes(size_t n, uint64_t seed) {
    std::vector<uint8_t> out(n);
    uint64_t s = seed;
    size_t i = 0;
    while (i + 8 <= n) {
        const uint64_t v = splitmix64(s);
        std::memcpy(out.data() + i, &v, 8);
        i += 8;
    }
    if (i < n) {
        const uint64_t v = splitmix64(s);
        std::memcpy(out.data() + i, &v, n - i);
    }
    return out;
}

ConversationBuffer make_ref_interleaved(const std::vector<uint8_t>& h0, const std::vector<uint8_t>& h1,
                                        int64_t positions, size_t half_cell) {
    const size_t full_cell = half_cell * 2;
    ConversationBuffer buf;
    buf.resize_for_overwrite((size_t) positions * full_cell);
    buf.visit(0, buf.size(), [&](uint8_t* p, size_t n, size_t at) {
        for (size_t off = 0; off < n;) {
            const size_t gp = at + off;
            const size_t cell = gp / full_cell, in_cell = gp % full_cell;
            const bool hi = in_cell >= half_cell;
            const size_t src_off = cell * half_cell + (hi ? in_cell - half_cell : in_cell);
            const size_t take = std::min(n - off, (hi ? full_cell : half_cell) - in_cell);
            std::memcpy(p + off, (hi ? h1.data() : h0.data()) + src_off, take);
            off += take;
        }
        return true;
    });
    return buf;
}

struct DevBuf {
    int dev = 0;
    void* ptr = nullptr;
    size_t bytes = 0;
    DevBuf(int d, size_t n) : dev(d), bytes(n) {
        CHECK_CUDA(cudaSetDevice(dev));
        CHECK_CUDA(cudaMalloc(&ptr, std::max<size_t>(n, 16)));
    }
    ~DevBuf() {
        if (ptr) {
            (void) cudaSetDevice(dev);
            (void) cudaFree(ptr);
        }
    }
    DevBuf(DevBuf&& o) noexcept
        : dev(o.dev), ptr(std::exchange(o.ptr, nullptr)), bytes(std::exchange(o.bytes, 0)) {}
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this == &o) return *this;
        if (ptr) {
            (void) cudaSetDevice(dev);
            (void) cudaFree(ptr);
        }
        dev = o.dev;
        ptr = std::exchange(o.ptr, nullptr);
        bytes = std::exchange(o.bytes, 0);
        return *this;
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

#if defined(BASALT_HIP)

void test_tp2_case(KvXferStaging* st, cudaStream_t s0, cudaStream_t s1,
                   size_t elem, int64_t positions, bool unaligned_segments) {
    const size_t half_cell = (size_t) (kKvHeads / 2) * kHeadDim * elem;
    const size_t full_cell = half_cell * 2;
    const size_t half_run = (size_t) positions * half_cell;
    const size_t full_run = (size_t) positions * full_cell;
    constexpr size_t kBufs = 4;   // 2 layers x (K, V) to exercise cross-buffer pipelining

    std::vector<std::vector<uint8_t>> src_h0(kBufs), src_h1(kBufs);
    std::vector<DevBuf> src_d0, src_d1, fast_d0, fast_d1, leg_d0, leg_d1;
    src_d0.reserve(kBufs); src_d1.reserve(kBufs);
    fast_d0.reserve(kBufs); fast_d1.reserve(kBufs);
    leg_d0.reserve(kBufs); leg_d1.reserve(kBufs);

    for (size_t b = 0; b < kBufs; ++b) {
        src_h0[b] = make_bytes(half_run, 1000ull + (uint64_t) positions * 17 + b * 2 + elem);
        src_h1[b] = make_bytes(half_run, 2000ull + (uint64_t) positions * 31 + b * 2 + elem);
        src_d0.emplace_back(0, half_run);
        src_d1.emplace_back(1, half_run);
        fast_d0.emplace_back(0, half_run);
        fast_d1.emplace_back(1, half_run);
        leg_d0.emplace_back(0, half_run);
        leg_d1.emplace_back(1, half_run);
        CHECK_CUDA(cudaSetDevice(0));
        CHECK_CUDA(cudaMemcpy(src_d0[b].ptr, src_h0[b].data(), half_run, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(fast_d0[b].ptr, 0xA5, std::max<size_t>(half_run, 16)));
        CHECK_CUDA(cudaMemset(leg_d0[b].ptr, 0x5A, std::max<size_t>(half_run, 16)));
        CHECK_CUDA(cudaSetDevice(1));
        CHECK_CUDA(cudaMemcpy(src_d1[b].ptr, src_h1[b].data(), half_run, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(fast_d1[b].ptr, 0xA5, std::max<size_t>(half_run, 16)));
        CHECK_CUDA(cudaMemset(leg_d1[b].ptr, 0x5A, std::max<size_t>(half_run, 16)));
    }
    CHECK_CUDA(cudaSetDevice(0));

    std::vector<ConversationBuffer> fast_bufs(kBufs), leg_bufs(kBufs), ref_bufs(kBufs);
    for (size_t b = 0; b < kBufs; ++b) {
        if (unaligned_segments) {
            // Force a non-cell-aligned initial segment boundary (e.g. 113 bytes) to exercise partial-cell callbacks.
            fast_bufs[b].resize_for_overwrite(113);
            leg_bufs[b].resize_for_overwrite(113);
        }
        fast_bufs[b].resize_for_overwrite(full_run);
        leg_bufs[b].resize_for_overwrite(full_run);
        ref_bufs[b] = make_ref_interleaved(src_h0[b], src_h1[b], positions, half_cell);
    }

    const void* src_p0[kBufs] = {};
    const void* src_p1[kBufs] = {};
    ConversationBuffer* fast_bp[kBufs] = {};
    ConversationBuffer* leg_bp[kBufs] = {};
    const ConversationBuffer* fast_cbp[kBufs] = {};
    const ConversationBuffer* leg_cbp[kBufs] = {};
    void* dst_fast_p0[kBufs] = {};
    void* dst_fast_p1[kBufs] = {};
    void* dst_leg_p0[kBufs] = {};
    void* dst_leg_p1[kBufs] = {};
    for (size_t b = 0; b < kBufs; ++b) {
        src_p0[b] = src_d0[b].ptr;
        src_p1[b] = src_d1[b].ptr;
        fast_bp[b] = &fast_bufs[b];
        leg_bp[b] = &leg_bufs[b];
        fast_cbp[b] = &fast_bufs[b];
        leg_cbp[b] = &leg_bufs[b];
        dst_fast_p0[b] = fast_d0[b].ptr;
        dst_fast_p1[b] = fast_d1[b].ptr;
        dst_leg_p0[b] = leg_d0[b].ptr;
        dst_leg_p1[b] = leg_d1[b].ptr;
    }

    const bool save_fast_ok = kv_xfer_save_tp2_fast(st, 0, 1, s0, s1, src_p0, src_p1, fast_bp, kBufs, positions, half_cell);
    const bool save_leg_ok = kv_xfer_save_tp2_legacy(0, 1, src_p0, src_p1, leg_bp, kBufs, positions, half_cell);
    bool save_eq = save_fast_ok && save_leg_ok;
    for (size_t b = 0; b < kBufs && save_eq; ++b) {
        save_eq = (fast_bufs[b] == leg_bufs[b]) && (fast_bufs[b] == ref_bufs[b]);
    }
    char label[96];
    std::snprintf(label, sizeof label, "tp2 save %s pos=%lld%s",
                  elem == 1 ? "fp8 " : "fp16", (long long) positions,
                  unaligned_segments ? " (unaligned)" : "");
    check_cond(label, save_eq);

    const bool rest_fast_ok = kv_xfer_restore_tp2_fast(st, 0, 1, s0, s1, dst_fast_p0, dst_fast_p1, fast_cbp, kBufs, positions, half_cell);
    const bool rest_leg_ok = kv_xfer_restore_tp2_legacy(0, 1, dst_leg_p0, dst_leg_p1, leg_cbp, kBufs, positions, half_cell);
    bool rest_eq = rest_fast_ok && rest_leg_ok;
    std::vector<uint8_t> got_f0(half_run), got_f1(half_run), got_l0(half_run), got_l1(half_run);
    for (size_t b = 0; b < kBufs && rest_eq; ++b) {
        CHECK_CUDA(cudaSetDevice(0));
        CHECK_CUDA(cudaMemcpy(got_f0.data(), fast_d0[b].ptr, half_run, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_l0.data(), leg_d0[b].ptr, half_run, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaSetDevice(1));
        CHECK_CUDA(cudaMemcpy(got_f1.data(), fast_d1[b].ptr, half_run, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_l1.data(), leg_d1[b].ptr, half_run, cudaMemcpyDeviceToHost));
        rest_eq = (got_f0 == src_h0[b]) && (got_f1 == src_h1[b]) &&
                  (got_l0 == src_h0[b]) && (got_l1 == src_h1[b]);
    }
    CHECK_CUDA(cudaSetDevice(0));
    std::snprintf(label, sizeof label, "tp2 restore %s pos=%lld%s",
                  elem == 1 ? "fp8 " : "fp16", (long long) positions,
                  unaligned_segments ? " (unaligned)" : "");
    check_cond(label, rest_eq);
}

void test_1gpu_case(KvXferStaging* st, cudaStream_t s0, size_t elem, int64_t positions) {
    const size_t cell_bytes = (size_t) kKvHeads * kHeadDim * elem;
    const size_t run = (size_t) positions * cell_bytes;
    constexpr size_t kBufs = 2;

    std::vector<std::vector<uint8_t>> src_h(kBufs);
    std::vector<DevBuf> src_d, dst_d;
    src_d.reserve(kBufs);
    dst_d.reserve(kBufs);
    for (size_t b = 0; b < kBufs; ++b) {
        src_h[b] = make_bytes(run, 5000ull + (uint64_t) positions * 29 + b + elem);
        src_d.emplace_back(0, run);
        dst_d.emplace_back(0, run);
        CHECK_CUDA(cudaSetDevice(0));
        CHECK_CUDA(cudaMemcpy(src_d[b].ptr, src_h[b].data(), run, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(dst_d[b].ptr, 0x3C, std::max<size_t>(run, 16)));
    }

    std::vector<ConversationBuffer> fast_bufs(kBufs), ref_bufs(kBufs);
    const void* src_p[kBufs] = {};
    void* dst_p[kBufs] = {};
    ConversationBuffer* fast_bp[kBufs] = {};
    const ConversationBuffer* fast_cbp[kBufs] = {};
    for (size_t b = 0; b < kBufs; ++b) {
        fast_bufs[b].resize_for_overwrite(run);
        ref_bufs[b].resize_for_overwrite(run);
        ref_bufs[b].visit(0, run, [&](uint8_t* p, size_t n, size_t at) {
            std::memcpy(p, src_h[b].data() + at, n);
            return true;
        });
        src_p[b] = src_d[b].ptr;
        dst_p[b] = dst_d[b].ptr;
        fast_bp[b] = &fast_bufs[b];
        fast_cbp[b] = &fast_bufs[b];
    }

    const bool save_ok = kv_xfer_save_1gpu_fast(st, 0, s0, src_p, fast_bp, kBufs, positions, cell_bytes);
    bool save_eq = save_ok;
    for (size_t b = 0; b < kBufs && save_eq; ++b) save_eq = (fast_bufs[b] == ref_bufs[b]);
    char label[96];
    std::snprintf(label, sizeof label, "1gpu save %s pos=%lld", elem == 1 ? "fp8 " : "fp16", (long long) positions);
    check_cond(label, save_eq);

    const bool rest_ok = kv_xfer_restore_1gpu_fast(st, 0, s0, dst_p, fast_cbp, kBufs, positions, cell_bytes);
    bool rest_eq = rest_ok;
    std::vector<uint8_t> got(run);
    for (size_t b = 0; b < kBufs && rest_eq; ++b) {
        CHECK_CUDA(cudaSetDevice(0));
        CHECK_CUDA(cudaMemcpy(got.data(), dst_d[b].ptr, run, cudaMemcpyDeviceToHost));
        rest_eq = (got == src_h[b]);
    }
    std::snprintf(label, sizeof label, "1gpu restore %s pos=%lld", elem == 1 ? "fp8 " : "fp16", (long long) positions);
    check_cond(label, rest_eq);
}

#endif  // defined(BASALT_HIP)

}  // namespace

int main() {
#if !defined(BASALT_HIP)
    std::printf("skip: BASALT_HIP is not enabled\n");
    return 77;
#else
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 2) {
        std::printf("skip: need >= 2 HIP GPUs (found %d)\n", n_dev);
        return 77;
    }

    cudaStream_t s0 = nullptr, s1 = nullptr;
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CHECK_CUDA(cudaSetDevice(1));
    CHECK_CUDA(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));

    KvXferStaging* st_tp2 = kv_xfer_staging_create();
    KvXferStaging* st_1gpu = kv_xfer_staging_create();

    constexpr int64_t kEdgePositions[] = {1, 77, 4097, 32769};
    for (size_t elem : {size_t(2), size_t(1)}) {
        for (int64_t pos : kEdgePositions) {
            test_tp2_case(st_tp2, s0, s1, elem, pos, false);
        }
        test_tp2_case(st_tp2, s0, s1, elem, 4097, true);
        for (int64_t pos : kEdgePositions) {
            test_1gpu_case(st_1gpu, s0, elem, pos);
        }
    }

    kv_xfer_staging_destroy(st_tp2);
    kv_xfer_staging_destroy(st_1gpu);

    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaStreamDestroy(s0));
    CHECK_CUDA(cudaSetDevice(1));
    CHECK_CUDA(cudaStreamDestroy(s1));

    std::printf("inkling2_tp2_kv_transfer_test: %d failures\n", failures);
    return failures ? 1 : 0;
#endif
}
