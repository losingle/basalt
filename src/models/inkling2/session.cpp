// src/models/inkling2/session.cpp - one conversation of Inkling 2: its caches (a window ring per sliding-window visit, a
// position per cell for the full-attention visits, the short convolutions' rings) and the forward of a decode window,
// replayed from a CUDA graph per window shape.
//
// A token visits 48 layer applications: the prelude (layers 0..5), the loop's core (6..17) three times, the coda
// (18..23). Each visit has its own caches. A layer's inputs are block-attention mixes of the finished blocks and the
// partial sum; in the loop's later passes they also take a message read from the previous pass through gated controllers.
// A row's result does not depend on the other rows of its call: the products take 8 rows at most per launch with the
// single-row reduction order, the attention and the glue run a block per row (or row and head), the experts per (row,
// slot) entry. Nothing in a window's forward after its inputs are staged depends on the host: the positions and tokens
// are read on the card, and the attention's launch bound (a power of two of keys) only sizes its grid.
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/elastic_array.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/core/kv_pool.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#if defined(BASALT_HIP)
#include "basalt/models/inkling2/fp8_decode_hip.hpp"
#include "basalt/models/inkling2/nvfp4_decode_hip.hpp"
#include "basalt/models/inkling2/q8_soa_decode_hip.hpp"
#include "basalt/models/inkling2/tp2_comm.hpp"
#endif
#include "basalt/platform/compiler.hpp"
#include "basalt/program/expert_spill.hpp"
#include "models/inkling2/caches.hpp"
#include "models/inkling2/dflash2.hpp"
#include "models/inkling2/dspark.hpp"   // DSPARK HOOK
#include "models/inkling2/expert_map.hpp"
#include "models/inkling2/model.hpp"
#include "models/inkling2/prompt.hpp"
#include "models/inkling2/walk.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

namespace basalt::models::inkling2 {

#if defined(BASALT_HIP)
namespace {
template <class Args>
void set_router_gate_bf16(Args& rf, const uint16_t* bf16) {
    if constexpr (requires { rf.gate_bf16 = bf16; }) {
        rf.gate_bf16 = bf16;
    } else {
        (void) rf;
        (void) bf16;
    }
}

template <class Bf16Ptr>
void launch_router_moe_plan_ep2_balanced(
    const float* x, const float* gate, const float* bias, int rows, int k, int n_expert, float weight_scale,
    const unsigned long long* blobs, int rank, float* logits, int32_t* ids, float* rw, unsigned long long* ptr,
    int32_t* start, int32_t* n_groups, int32_t* dst, int32_t* tok, uint32_t* owner_mask, int32_t* done_cnt,
    void* stream, uint32_t* tally, unsigned long long* rec_blobs, int32_t* rec_n, float moe_tail_tau,
    int moe_tail_rank, float moe_singleton_tau, Bf16Ptr gate_bf16) {
    if constexpr (requires {
                      router_moe_plan_ep2_balanced(x, gate, bias, rows, k, n_expert, weight_scale, blobs, rank,
                                                   logits, ids, rw, ptr, start, n_groups, dst, tok, owner_mask,
                                                   done_cnt, stream, tally, rec_blobs, rec_n, moe_tail_tau,
                                                   moe_tail_rank, moe_singleton_tau, gate_bf16);
                  }) {
        router_moe_plan_ep2_balanced(x, gate, bias, rows, k, n_expert, weight_scale, blobs, rank, logits, ids, rw,
                                     ptr, start, n_groups, dst, tok, owner_mask, done_cnt, stream, tally,
                                     rec_blobs, rec_n, moe_tail_tau, moe_tail_rank, moe_singleton_tau, gate_bf16);
    } else {
        (void) gate_bf16;
        router_moe_plan_ep2_balanced(x, gate, bias, rows, k, n_expert, weight_scale, blobs, rank, logits, ids, rw,
                                     ptr, start, n_groups, dst, tok, owner_mask, done_cnt, stream, tally,
                                     rec_blobs, rec_n, moe_tail_tau, moe_tail_rank, moe_singleton_tau);
    }
}
}  // namespace
#endif

/// Prompt execution buffers (PromptRunner, shared drafter tap, TP2 prefill comm) shared across slots.
struct SharedPromptState {
    std::mutex mu;
    int dev0 = 0;
    std::unique_ptr<PromptRunner> prompt;
    float* tap = nullptr;
    int tap_rows = 0;
#if defined(BASALT_HIP)
    Tp2Comm comm;
    bool comm_init = false;
#endif
    bool prepared = false;

    ~SharedPromptState() {
        if (tap) {
            int prev = 0;
            (void) cudaGetDevice(&prev);
            (void) cudaSetDevice(dev0);
            (void) cudaFree(tap);
            (void) cudaSetDevice(prev);
            tap = nullptr;
        }
        prompt.reset();
#if defined(BASALT_HIP)
        if (comm_init) {
            comm.close();
            comm_init = false;
        }
#endif
    }
};

/// Reusable double-buffered pinned host staging for fast 1-GPU and TP2 KV cell save/restore.
struct KvXferStaging {
    static constexpr size_t kHalfChunkBytes = 16ull << 20;   // 16 MiB per buffer per GPU (64 MiB total on TP2)
    void* host[2][2] = {};
    cudaEvent_t ev[2][2] = {};
    bool tp2 = false;
    int dev0 = 0;
    int dev1 = -1;
    bool ready = false;
    bool alloc_failed = false;

    ~KvXferStaging() { release(); }

    void release() {
        for (int s = 0; s < 2; ++s) {
            if (host[s][0]) { (void) cudaFreeHost(host[s][0]); host[s][0] = nullptr; }
            if (host[s][1]) { (void) cudaFreeHost(host[s][1]); host[s][1] = nullptr; }
            if (ev[s][0]) { (void) cudaSetDevice(dev0); (void) cudaEventDestroy(ev[s][0]); ev[s][0] = nullptr; }
            if (ev[s][1] && dev1 >= 0) { (void) cudaSetDevice(dev1); (void) cudaEventDestroy(ev[s][1]); ev[s][1] = nullptr; }
        }
        if (dev1 >= 0) (void) cudaSetDevice(dev0);
        ready = false;
    }

    bool ensure(bool want_tp2, int d0, int d1) {
        if (alloc_failed) return false;
        if (ready && tp2 == want_tp2 && dev0 == d0 && (!want_tp2 || dev1 == d1)) return true;
        release();
        tp2 = want_tp2;
        dev0 = d0;
        dev1 = want_tp2 ? d1 : -1;
        for (int s = 0; s < 2; ++s) {
            (void) cudaSetDevice(dev0);
            if (cudaHostAlloc(&host[s][0], kHalfChunkBytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev[s][0], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                release();
                alloc_failed = true;
                return false;
            }
            if (tp2) {
                (void) cudaSetDevice(dev1);
                if (cudaHostAlloc(&host[s][1], kHalfChunkBytes, cudaHostAllocPortable) != cudaSuccess ||
                    cudaEventCreateWithFlags(&ev[s][1], cudaEventDisableTiming) != cudaSuccess) {
                    (void) cudaGetLastError();
                    release();
                    alloc_failed = true;
                    return false;
                }
            }
        }
        (void) cudaSetDevice(dev0);
        ready = true;
        return true;
    }
};

KvXferStaging* kv_xfer_staging_create() { return new KvXferStaging(); }
void kv_xfer_staging_destroy(KvXferStaging* st) { delete st; }

namespace {

class KvWorkerTeam {
public:
    explicit KvWorkerTeam(size_t total_bytes) {
        if (total_bytes < (256ull << 10)) return;
        const unsigned hw = std::thread::hardware_concurrency();
        const int total = std::clamp<int>(hw ? (int) (hw / 2) : 4, 4, 8);
        n_threads_ = total;
        threads_.reserve((size_t) (total - 1));
        for (int t = 1; t < total; ++t) {
            threads_.emplace_back([this, t] { loop(t); });
        }
    }
    ~KvWorkerTeam() {
        if (threads_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_.notify_all();
        for (auto& th : threads_) th.join();
    }
    KvWorkerTeam(const KvWorkerTeam&) = delete;
    KvWorkerTeam& operator=(const KvWorkerTeam&) = delete;

    template <class Fn>
    void run(Fn&& fn) {
        if (threads_.empty()) {
            fn(0, 1);
            return;
        }
        std::function<void(int, int)> task = std::forward<Fn>(fn);
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &task;
            done_ = 0;
            ++epoch_;
        }
        cv_.notify_all();
        task(0, n_threads_);
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&] { return done_ == (int) threads_.size(); });
        fn_ = nullptr;
    }

private:
    void loop(int tid) {
        uint64_t seen = 0;
        for (;;) {
            std::function<void(int, int)>* f = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return epoch_ != seen; });
                seen = epoch_;
                if (stop_) return;
                f = fn_;
            }
            (*f)(tid, n_threads_);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (++done_ == (int) threads_.size()) done_cv_.notify_one();
            }
        }
    }

    int n_threads_ = 1;
    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::function<void(int, int)>* fn_ = nullptr;
    uint64_t epoch_ = 0;
    int done_ = 0;
    bool stop_ = false;
};

template <bool ToBuf>
void tp2_copy_slice(
    std::conditional_t<ToBuf, uint8_t*, const uint8_t*> buf_ptr,
    size_t n, size_t at, size_t chunk_base_byte,
    std::conditional_t<ToBuf, const uint8_t*, uint8_t*> h0,
    std::conditional_t<ToBuf, const uint8_t*, uint8_t*> h1,
    size_t half_cell) {
    const size_t full_cell = half_cell * 2;
    size_t off = 0;
    if (at % full_cell == 0) {
        const size_t first_cell = (at - chunk_base_byte) / full_cell;
        const size_t whole = n / full_cell;
        auto* p0 = h0 + first_cell * half_cell;
        auto* p1 = h1 + first_cell * half_cell;
        auto* buf = buf_ptr;
        auto step = [&](auto hc_val) {
            constexpr size_t hc = decltype(hc_val)::value;
            const size_t stride = hc ? hc : half_cell;
            const size_t fstride = stride * 2;
            for (size_t c = 0; c < whole; ++c) {
                if constexpr (ToBuf) {
                    std::memcpy(buf, p0, stride);
                    std::memcpy(buf + stride, p1, stride);
                } else {
                    std::memcpy(p0, buf, stride);
                    std::memcpy(p1, buf + stride, stride);
                }
                buf += fstride;
                p0 += stride;
                p1 += stride;
            }
        };
        if (half_cell == 1024) step(std::integral_constant<size_t, 1024>{});
        else if (half_cell == 512) step(std::integral_constant<size_t, 512>{});
        else step(std::integral_constant<size_t, 0>{});
        off = whole * full_cell;
    }
    while (off < n) {
        const size_t gp = at + off - chunk_base_byte;
        const size_t cell = gp / full_cell, in_cell = gp % full_cell;
        const bool hi = in_cell >= half_cell;
        const size_t h_off = cell * half_cell + (hi ? in_cell - half_cell : in_cell);
        const size_t take = std::min(n - off, (hi ? full_cell : half_cell) - in_cell);
        if constexpr (ToBuf) {
            std::memcpy(buf_ptr + off, (hi ? h1 : h0) + h_off, take);
        } else {
            std::memcpy((hi ? h1 : h0) + h_off, buf_ptr + off, take);
        }
        off += take;
    }
}

struct KvChunkDesc {
    size_t buf_idx = 0;
    size_t c0 = 0;
    size_t n_cells = 0;
};

std::vector<KvChunkDesc> make_kv_chunks(size_t n_bufs, size_t total_cells, size_t chunk_cells) {
    std::vector<KvChunkDesc> chunks;
    const size_t per_buf = (total_cells + chunk_cells - 1) / chunk_cells;
    chunks.reserve(n_bufs * per_buf);
    for (size_t b = 0; b < n_bufs; ++b) {
        for (size_t c0 = 0; c0 < total_cells; c0 += chunk_cells) {
            chunks.push_back({b, c0, std::min(chunk_cells, total_cells - c0)});
        }
    }
    return chunks;
}

}  // namespace

/// Pipelined dual-GPU KV save: simultaneous D2H async copies overlapped with multi-threaded cell interleaving.
bool kv_xfer_save_tp2_fast(
    KvXferStaging* st, int dev0, int dev1, void* stream0_v, void* stream1_v,
    const void* const* d0_ptrs, const void* const* d1_ptrs,
    core::ConversationBuffer* const* dst_bufs, size_t n_bufs,
    int64_t positions, size_t half_cell_bytes) {
    if (positions < 0 || half_cell_bytes == 0 || half_cell_bytes > KvXferStaging::kHalfChunkBytes) return false;
    if (positions == 0 || n_bufs == 0) return true;
    if (!st || !st->ensure(true, dev0, dev1)) return false;

    const cudaStream_t s0 = static_cast<cudaStream_t>(stream0_v);
    const cudaStream_t s1 = static_cast<cudaStream_t>(stream1_v);
    auto sync_both = [&]() {
        (void) cudaSetDevice(dev0);
        (void) cudaStreamSynchronize(s0);
        (void) cudaSetDevice(dev1);
        (void) cudaStreamSynchronize(s1);
        (void) cudaSetDevice(dev0);
    };

    const size_t chunk_cells = std::max<size_t>(1, KvXferStaging::kHalfChunkBytes / half_cell_bytes);
    const size_t full_cell = half_cell_bytes * 2;
    const size_t total_cells = (size_t) positions;
    const std::vector<KvChunkDesc> chunks = make_kv_chunks(n_bufs, total_cells, chunk_cells);
    KvWorkerTeam team(n_bufs * total_cells * full_cell);

    auto pack_chunk = [&](const KvChunkDesc& ch, int slot) -> bool {
        const uint8_t* h0 = static_cast<const uint8_t*>(st->host[slot][0]);
        const uint8_t* h1 = static_cast<const uint8_t*>(st->host[slot][1]);
        core::ConversationBuffer* dst = dst_bufs[ch.buf_idx];
        std::atomic<bool> ok{true};
        team.run([&](int tid, int n_threads) {
            const size_t cell_lo = (size_t) tid * ch.n_cells / (size_t) n_threads;
            const size_t cell_hi = (size_t) (tid + 1) * ch.n_cells / (size_t) n_threads;
            if (cell_lo >= cell_hi) return;
            const size_t byte_lo = (ch.c0 + cell_lo) * full_cell;
            const size_t byte_n = (cell_hi - cell_lo) * full_cell;
            const size_t chunk_base_byte = ch.c0 * full_cell;
            if (!dst->visit(byte_lo, byte_n, [&](uint8_t* p, size_t n, size_t at) {
                    tp2_copy_slice<true>(p, n, at, chunk_base_byte, h0, h1, half_cell_bytes);
                    return true;
                })) {
                ok.store(false, std::memory_order_relaxed);
            }
        });
        return ok.load(std::memory_order_relaxed);
    };

    for (size_t i = 0; i < chunks.size(); ++i) {
        const KvChunkDesc& ch = chunks[i];
        const int slot = (int) (i & 1);
        const size_t half_bytes = ch.n_cells * half_cell_bytes;
        const size_t src_off = ch.c0 * half_cell_bytes;

        (void) cudaSetDevice(dev0);
        if (cudaMemcpyAsync(st->host[slot][0], static_cast<const uint8_t*>(d0_ptrs[ch.buf_idx]) + src_off,
                            half_bytes, cudaMemcpyDeviceToHost, s0) != cudaSuccess ||
            cudaEventRecord(st->ev[slot][0], s0) != cudaSuccess) {
            sync_both();
            return false;
        }
        (void) cudaSetDevice(dev1);
        if (cudaMemcpyAsync(st->host[slot][1], static_cast<const uint8_t*>(d1_ptrs[ch.buf_idx]) + src_off,
                            half_bytes, cudaMemcpyDeviceToHost, s1) != cudaSuccess ||
            cudaEventRecord(st->ev[slot][1], s1) != cudaSuccess) {
            sync_both();
            return false;
        }
        (void) cudaSetDevice(dev0);

        if (i > 0) {
            const int prev_slot = (int) ((i - 1) & 1);
            if (cudaEventSynchronize(st->ev[prev_slot][0]) != cudaSuccess) { sync_both(); return false; }
            (void) cudaSetDevice(dev1);
            const cudaError_t e1 = cudaEventSynchronize(st->ev[prev_slot][1]);
            (void) cudaSetDevice(dev0);
            if (e1 != cudaSuccess || !pack_chunk(chunks[i - 1], prev_slot)) { sync_both(); return false; }
        }
    }

    const int last_slot = (int) ((chunks.size() - 1) & 1);
    if (cudaEventSynchronize(st->ev[last_slot][0]) != cudaSuccess) { sync_both(); return false; }
    (void) cudaSetDevice(dev1);
    const cudaError_t e1 = cudaEventSynchronize(st->ev[last_slot][1]);
    (void) cudaSetDevice(dev0);
    if (e1 != cudaSuccess) return false;
    return pack_chunk(chunks.back(), last_slot);
}

/// Pipelined dual-GPU KV restore: multi-threaded de-interleaving overlapped with simultaneous H2D async copies.
bool kv_xfer_restore_tp2_fast(
    KvXferStaging* st, int dev0, int dev1, void* stream0_v, void* stream1_v,
    void* const* d0_ptrs, void* const* d1_ptrs,
    const core::ConversationBuffer* const* src_bufs, size_t n_bufs,
    int64_t positions, size_t half_cell_bytes) {
    if (positions < 0 || half_cell_bytes == 0 || half_cell_bytes > KvXferStaging::kHalfChunkBytes) return false;
    if (positions == 0 || n_bufs == 0) return true;
    if (!st || !st->ensure(true, dev0, dev1)) return false;

    const cudaStream_t s0 = static_cast<cudaStream_t>(stream0_v);
    const cudaStream_t s1 = static_cast<cudaStream_t>(stream1_v);
    auto sync_both = [&]() -> bool {
        (void) cudaSetDevice(dev0);
        const cudaError_t e0 = cudaStreamSynchronize(s0);
        (void) cudaSetDevice(dev1);
        const cudaError_t e1 = cudaStreamSynchronize(s1);
        (void) cudaSetDevice(dev0);
        return e0 == cudaSuccess && e1 == cudaSuccess;
    };

    const size_t chunk_cells = std::max<size_t>(1, KvXferStaging::kHalfChunkBytes / half_cell_bytes);
    const size_t full_cell = half_cell_bytes * 2;
    const size_t total_cells = (size_t) positions;
    const std::vector<KvChunkDesc> chunks = make_kv_chunks(n_bufs, total_cells, chunk_cells);
    KvWorkerTeam team(n_bufs * total_cells * full_cell);

    auto unpack_chunk = [&](const KvChunkDesc& ch, int slot) -> bool {
        uint8_t* h0 = static_cast<uint8_t*>(st->host[slot][0]);
        uint8_t* h1 = static_cast<uint8_t*>(st->host[slot][1]);
        const core::ConversationBuffer* src = src_bufs[ch.buf_idx];
        std::atomic<bool> ok{true};
        team.run([&](int tid, int n_threads) {
            const size_t cell_lo = (size_t) tid * ch.n_cells / (size_t) n_threads;
            const size_t cell_hi = (size_t) (tid + 1) * ch.n_cells / (size_t) n_threads;
            if (cell_lo >= cell_hi) return;
            const size_t byte_lo = (ch.c0 + cell_lo) * full_cell;
            const size_t byte_n = (cell_hi - cell_lo) * full_cell;
            const size_t chunk_base_byte = ch.c0 * full_cell;
            if (!src->visit(byte_lo, byte_n, [&](const uint8_t* p, size_t n, size_t at) {
                    tp2_copy_slice<false>(p, n, at, chunk_base_byte, h0, h1, half_cell_bytes);
                    return true;
                })) {
                ok.store(false, std::memory_order_relaxed);
            }
        });
        return ok.load(std::memory_order_relaxed);
    };

    for (size_t i = 0; i < chunks.size(); ++i) {
        const KvChunkDesc& ch = chunks[i];
        const int slot = (int) (i & 1);
        if (i >= 2) {
            (void) cudaSetDevice(dev0);
            if (cudaEventSynchronize(st->ev[slot][0]) != cudaSuccess) { (void) sync_both(); return false; }
            (void) cudaSetDevice(dev1);
            const cudaError_t e1 = cudaEventSynchronize(st->ev[slot][1]);
            (void) cudaSetDevice(dev0);
            if (e1 != cudaSuccess) { (void) sync_both(); return false; }
        }
        if (!unpack_chunk(ch, slot)) { (void) sync_both(); return false; }

        const size_t half_bytes = ch.n_cells * half_cell_bytes;
        const size_t dst_off = ch.c0 * half_cell_bytes;
        (void) cudaSetDevice(dev0);
        if (cudaMemcpyAsync(static_cast<uint8_t*>(d0_ptrs[ch.buf_idx]) + dst_off, st->host[slot][0],
                            half_bytes, cudaMemcpyHostToDevice, s0) != cudaSuccess ||
            cudaEventRecord(st->ev[slot][0], s0) != cudaSuccess) {
            (void) sync_both();
            return false;
        }
        (void) cudaSetDevice(dev1);
        if (cudaMemcpyAsync(static_cast<uint8_t*>(d1_ptrs[ch.buf_idx]) + dst_off, st->host[slot][1],
                            half_bytes, cudaMemcpyHostToDevice, s1) != cudaSuccess ||
            cudaEventRecord(st->ev[slot][1], s1) != cudaSuccess) {
            (void) sync_both();
            return false;
        }
        (void) cudaSetDevice(dev0);
    }

    return sync_both();
}

/// Legacy serial dual-GPU KV save for A/B comparison (`BASALT_TP2_FAST_KV_XFER=0`) and bit-exact tests.
bool kv_xfer_save_tp2_legacy(
    int dev0, int dev1,
    const void* const* d0_ptrs, const void* const* d1_ptrs,
    core::ConversationBuffer* const* dst_bufs, size_t n_bufs,
    int64_t positions, size_t half_cell_bytes) {
    if (positions < 0 || half_cell_bytes == 0) return false;
    if (positions == 0 || n_bufs == 0) return true;
    const size_t full_cell = half_cell_bytes * 2;
    const size_t half_run = (size_t) positions * half_cell_bytes;
    std::vector<uint8_t> h0(half_run), h1(half_run);
    for (size_t b = 0; b < n_bufs; ++b) {
        (void) cudaSetDevice(dev0);
        if (cudaMemcpy(h0.data(), d0_ptrs[b], half_run, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        (void) cudaSetDevice(dev1);
        const cudaError_t e = cudaMemcpy(h1.data(), d1_ptrs[b], half_run, cudaMemcpyDeviceToHost);
        (void) cudaSetDevice(dev0);
        if (e != cudaSuccess) return false;
        const bool ok = dst_bufs[b]->visit(0, dst_bufs[b]->size(), [&](uint8_t* p, size_t n, size_t at) {
            for (size_t off = 0; off < n;) {
                const size_t gp = at + off;
                const size_t cell = gp / full_cell, in_cell = gp % full_cell;
                const bool hi = in_cell >= half_cell_bytes;
                const size_t src_off = cell * half_cell_bytes + (hi ? in_cell - half_cell_bytes : in_cell);
                const size_t take = std::min(n - off, (hi ? full_cell : half_cell_bytes) - in_cell);
                std::memcpy(p + off, (hi ? h1.data() : h0.data()) + src_off, take);
                off += take;
            }
            return true;
        });
        if (!ok) return false;
    }
    return true;
}

/// Legacy serial dual-GPU KV restore for A/B comparison (`BASALT_TP2_FAST_KV_XFER=0`) and bit-exact tests.
bool kv_xfer_restore_tp2_legacy(
    int dev0, int dev1,
    void* const* d0_ptrs, void* const* d1_ptrs,
    const core::ConversationBuffer* const* src_bufs, size_t n_bufs,
    int64_t positions, size_t half_cell_bytes) {
    if (positions < 0 || half_cell_bytes == 0) return false;
    if (positions == 0 || n_bufs == 0) return true;
    const size_t full_cell = half_cell_bytes * 2;
    const size_t half_run = (size_t) positions * half_cell_bytes;
    const size_t run = (size_t) positions * full_cell;
    std::vector<uint8_t> h0(half_run), h1(half_run);
    for (size_t b = 0; b < n_bufs; ++b) {
        const bool ok = src_bufs[b]->visit(0, run, [&](const uint8_t* p, size_t n, size_t at) {
            for (size_t off = 0; off < n;) {
                const size_t gp = at + off;
                const size_t cell = gp / full_cell, in_cell = gp % full_cell;
                const bool hi = in_cell >= half_cell_bytes;
                const size_t dst_off = cell * half_cell_bytes + (hi ? in_cell - half_cell_bytes : in_cell);
                const size_t take = std::min(n - off, (hi ? full_cell : half_cell_bytes) - in_cell);
                std::memcpy((hi ? h1.data() : h0.data()) + dst_off, p + off, take);
                off += take;
            }
            return true;
        });
        (void) cudaSetDevice(dev0);
        if (!ok || cudaMemcpy(d0_ptrs[b], h0.data(), half_run, cudaMemcpyHostToDevice) != cudaSuccess) return false;
        (void) cudaSetDevice(dev1);
        const cudaError_t e = cudaMemcpy(d1_ptrs[b], h1.data(), half_run, cudaMemcpyHostToDevice);
        (void) cudaSetDevice(dev0);
        if (e != cudaSuccess) return false;
    }
    return true;
}

/// Pipelined single-GPU KV save using double-buffered pinned host staging.
bool kv_xfer_save_1gpu_fast(
    KvXferStaging* st, int dev0, void* stream0_v,
    const void* const* d0_ptrs,
    core::ConversationBuffer* const* dst_bufs, size_t n_bufs,
    int64_t positions, size_t cell_bytes) {
    if (positions < 0 || cell_bytes == 0 || cell_bytes > KvXferStaging::kHalfChunkBytes) return false;
    if (positions == 0 || n_bufs == 0) return true;
    if (!st || !st->ensure(false, dev0, -1)) return false;

    const cudaStream_t s0 = static_cast<cudaStream_t>(stream0_v);
    (void) cudaSetDevice(dev0);
    const size_t chunk_cells = std::max<size_t>(1, KvXferStaging::kHalfChunkBytes / cell_bytes);
    const size_t total_cells = (size_t) positions;
    const std::vector<KvChunkDesc> chunks = make_kv_chunks(n_bufs, total_cells, chunk_cells);
    KvWorkerTeam team(n_bufs * total_cells * cell_bytes);

    auto copy_chunk = [&](const KvChunkDesc& ch, int slot) -> bool {
        const uint8_t* h = static_cast<const uint8_t*>(st->host[slot][0]);
        core::ConversationBuffer* dst = dst_bufs[ch.buf_idx];
        std::atomic<bool> ok{true};
        team.run([&](int tid, int n_threads) {
            const size_t cell_lo = (size_t) tid * ch.n_cells / (size_t) n_threads;
            const size_t cell_hi = (size_t) (tid + 1) * ch.n_cells / (size_t) n_threads;
            if (cell_lo >= cell_hi) return;
            const size_t byte_lo = (ch.c0 + cell_lo) * cell_bytes;
            const size_t byte_n = (cell_hi - cell_lo) * cell_bytes;
            const size_t chunk_base_byte = ch.c0 * cell_bytes;
            if (!dst->visit(byte_lo, byte_n, [&](uint8_t* p, size_t n, size_t at) {
                    std::memcpy(p, h + (at - chunk_base_byte), n);
                    return true;
                })) {
                ok.store(false, std::memory_order_relaxed);
            }
        });
        return ok.load(std::memory_order_relaxed);
    };

    for (size_t i = 0; i < chunks.size(); ++i) {
        const KvChunkDesc& ch = chunks[i];
        const int slot = (int) (i & 1);
        const size_t bytes = ch.n_cells * cell_bytes;
        const size_t src_off = ch.c0 * cell_bytes;
        if (cudaMemcpyAsync(st->host[slot][0], static_cast<const uint8_t*>(d0_ptrs[ch.buf_idx]) + src_off,
                            bytes, cudaMemcpyDeviceToHost, s0) != cudaSuccess ||
            cudaEventRecord(st->ev[slot][0], s0) != cudaSuccess) {
            (void) cudaStreamSynchronize(s0);
            return false;
        }
        if (i > 0) {
            const int prev_slot = (int) ((i - 1) & 1);
            if (cudaEventSynchronize(st->ev[prev_slot][0]) != cudaSuccess ||
                !copy_chunk(chunks[i - 1], prev_slot)) {
                (void) cudaStreamSynchronize(s0);
                return false;
            }
        }
    }

    const int last_slot = (int) ((chunks.size() - 1) & 1);
    if (cudaEventSynchronize(st->ev[last_slot][0]) != cudaSuccess) return false;
    return copy_chunk(chunks.back(), last_slot);
}

/// Pipelined single-GPU KV restore using double-buffered pinned host staging.
bool kv_xfer_restore_1gpu_fast(
    KvXferStaging* st, int dev0, void* stream0_v,
    void* const* d0_ptrs,
    const core::ConversationBuffer* const* src_bufs, size_t n_bufs,
    int64_t positions, size_t cell_bytes) {
    if (positions < 0 || cell_bytes == 0 || cell_bytes > KvXferStaging::kHalfChunkBytes) return false;
    if (positions == 0 || n_bufs == 0) return true;
    if (!st || !st->ensure(false, dev0, -1)) return false;

    const cudaStream_t s0 = static_cast<cudaStream_t>(stream0_v);
    (void) cudaSetDevice(dev0);
    const size_t chunk_cells = std::max<size_t>(1, KvXferStaging::kHalfChunkBytes / cell_bytes);
    const size_t total_cells = (size_t) positions;
    const std::vector<KvChunkDesc> chunks = make_kv_chunks(n_bufs, total_cells, chunk_cells);
    KvWorkerTeam team(n_bufs * total_cells * cell_bytes);

    auto copy_chunk = [&](const KvChunkDesc& ch, int slot) -> bool {
        uint8_t* h = static_cast<uint8_t*>(st->host[slot][0]);
        const core::ConversationBuffer* src = src_bufs[ch.buf_idx];
        std::atomic<bool> ok{true};
        team.run([&](int tid, int n_threads) {
            const size_t cell_lo = (size_t) tid * ch.n_cells / (size_t) n_threads;
            const size_t cell_hi = (size_t) (tid + 1) * ch.n_cells / (size_t) n_threads;
            if (cell_lo >= cell_hi) return;
            const size_t byte_lo = (ch.c0 + cell_lo) * cell_bytes;
            const size_t byte_n = (cell_hi - cell_lo) * cell_bytes;
            const size_t chunk_base_byte = ch.c0 * cell_bytes;
            if (!src->visit(byte_lo, byte_n, [&](const uint8_t* p, size_t n, size_t at) {
                    std::memcpy(h + (at - chunk_base_byte), p, n);
                    return true;
                })) {
                ok.store(false, std::memory_order_relaxed);
            }
        });
        return ok.load(std::memory_order_relaxed);
    };

    for (size_t i = 0; i < chunks.size(); ++i) {
        const KvChunkDesc& ch = chunks[i];
        const int slot = (int) (i & 1);
        if (i >= 2 && cudaEventSynchronize(st->ev[slot][0]) != cudaSuccess) {
            (void) cudaStreamSynchronize(s0);
            return false;
        }
        if (!copy_chunk(ch, slot)) {
            (void) cudaStreamSynchronize(s0);
            return false;
        }
        const size_t bytes = ch.n_cells * cell_bytes;
        const size_t dst_off = ch.c0 * cell_bytes;
        if (cudaMemcpyAsync(static_cast<uint8_t*>(d0_ptrs[ch.buf_idx]) + dst_off, st->host[slot][0],
                            bytes, cudaMemcpyHostToDevice, s0) != cudaSuccess ||
            cudaEventRecord(st->ev[slot][0], s0) != cudaSuccess) {
            (void) cudaStreamSynchronize(s0);
            return false;
        }
    }

    return cudaStreamSynchronize(s0) == cudaSuccess;
}

namespace {

namespace bk = basalt::kernels;

constexpr int kMaxRows = kDecodeRows;    // rows of one forward call (a decode window, a step of a prompt)
constexpr int kTypeBF16 = 30;
constexpr int kOutRows = 3072;           // the attention output's width (heads x head width)
constexpr int kStage = 64;               // windows whose tokens and positions are in flight from the pinned ring at once

inline size_t q8_1_scratch_bytes(int n_in, int rows) {
    return (size_t) ((rows + 7) / 8) * bk::native_q8_1_bytes(n_in, 8);
}

inline void q8_0_mmvq_chunked(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (ncols <= 8) {
        bk::native_q8_0_mmvq(w, x, y, n_in, n_out, ncols, stream);
        return;
    }
    const size_t x_row = (size_t) (n_in / 32) * 36;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int cn = std::min(8, ncols - c0);
        bk::native_q8_0_mmvq(w, static_cast<const uint8_t*>(x) + (size_t) c0 * x_row,
                             y + (size_t) c0 * (size_t) n_out, n_in, n_out, cn, stream);
    }
}

inline void q8_0_mmvq_segments_chunked(const void* w, const bk::Q80Segments& sg, int n_in, int ncols, void* stream) {
    if (ncols <= 8) {
        bk::native_q8_0_mmvq_segments(w, sg, n_in, ncols, stream);
        return;
    }
    const size_t x_row = (size_t) (n_in / 32) * 36;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int cn = std::min(8, ncols - c0);
        bk::Q80Segments sub = sg;
        for (int s = 0; s < sg.n; ++s) {
            sub.x[s] = static_cast<const uint8_t*>(sg.x[s]) + (size_t) c0 * x_row;
            sub.y[s] = sg.y[s] + (size_t) c0 * (size_t) sg.n_out[s];
        }
        bk::native_q8_0_mmvq_segments(w, sub, n_in, cn, stream);
    }
}

inline void q8_0_mmvq_softcap_scatter_chunked(const void* w, const void* x, float* dst, int n_in, int n_out,
                                              int ncols, float softcap, int dst_stride, int dst_off, void* stream) {
    if (ncols <= 8) {
        bk::native_q8_0_mmvq_softcap_scatter(w, x, dst, n_in, n_out, ncols, softcap, dst_stride, dst_off, stream);
        return;
    }
    const size_t x_row = (size_t) (n_in / 32) * 36;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int cn = std::min(8, ncols - c0);
        bk::native_q8_0_mmvq_softcap_scatter(w, static_cast<const uint8_t*>(x) + (size_t) c0 * x_row,
                                             dst + (size_t) c0 * (size_t) dst_stride, n_in, n_out, cn, softcap,
                                             dst_stride, dst_off, stream);
    }
}

#if defined(BASALT_HIP)
struct ParPeerLaunch {
    struct Task {
        enum class Kind { Captured, RawExec } kind = Kind::RawExec;
        const core::CapturedGraph* cg = nullptr;
        cudaGraphExec_t raw = nullptr;
        cudaStream_t stream = nullptr;
    };
    static constexpr int64_t kSpinNs = 500000;   // 500 us hybrid spin before condvar sleep
    int dev = -1;
    std::thread thr;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::atomic<bool> stop_flag{false};
    std::atomic<bool> busy_flag{false};
    std::atomic<bool> worker_sleeping{false};
    std::atomic<bool> caller_sleeping{false};
    bool ok = true;
    std::string err;
    Task task;

    ~ParPeerLaunch() { shutdown(); }

    void start(int peer_dev) {
        shutdown();
        dev = peer_dev;
        if (dev < 0) return;
        stop_flag.store(false, std::memory_order_relaxed);
        busy_flag.store(false, std::memory_order_relaxed);
        worker_sleeping.store(false, std::memory_order_relaxed);
        caller_sleeping.store(false, std::memory_order_relaxed);
        ok = true;
        err.clear();
        thr = std::thread([this]() {
            cudaSetDevice(dev);
            for (;;) {
                if (!busy_flag.load(std::memory_order_acquire) && !stop_flag.load(std::memory_order_acquire)) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int iter = 0; !busy_flag.load(std::memory_order_acquire) && !stop_flag.load(std::memory_order_acquire); ++iter) {
                        basalt::platform::cpu_relax();
                        if ((iter & 63) == 63) {
                            const auto dt = std::chrono::steady_clock::now() - t0;
                            if (std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count() >= kSpinNs) break;
                        }
                    }
                }
                if (!busy_flag.load(std::memory_order_acquire) && !stop_flag.load(std::memory_order_acquire)) {
                    std::unique_lock<std::mutex> lk(mu);
                    worker_sleeping.store(true, std::memory_order_seq_cst);
                    cv_work.wait(lk, [&] {
                        return busy_flag.load(std::memory_order_seq_cst) || stop_flag.load(std::memory_order_seq_cst);
                    });
                    worker_sleeping.store(false, std::memory_order_relaxed);
                }
                if (stop_flag.load(std::memory_order_acquire) && !busy_flag.load(std::memory_order_acquire)) break;
                const Task t = task;
                bool rok = true;
                std::string rerr;
                if (t.kind == Task::Kind::Captured) {
                    rok = t.cg->launch(t.stream, rerr);
                } else {
                    const cudaError_t e = cudaGraphLaunch(t.raw, t.stream);
                    if (e != cudaSuccess) {
                        rok = false;
                        rerr = std::string("cudaGraphLaunch(peer): ") + cudaGetErrorString(e);
                    }
                }
                ok = rok;
                if (!rok) err = std::move(rerr);
                busy_flag.store(false, std::memory_order_seq_cst);
                if (caller_sleeping.load(std::memory_order_seq_cst)) {
                    std::lock_guard<std::mutex> lk(mu);
                    cv_done.notify_all();
                }
            }
        });
    }

    void shutdown() {
        if (!thr.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop_flag.store(true, std::memory_order_seq_cst);
            cv_work.notify_all();
        }
        thr.join();
    }

    bool wait_idle() {
        if (busy_flag.load(std::memory_order_acquire)) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int iter = 0; busy_flag.load(std::memory_order_acquire); ++iter) {
                basalt::platform::cpu_relax();
                if ((iter & 63) == 63) {
                    const auto dt = std::chrono::steady_clock::now() - t0;
                    if (std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count() >= kSpinNs) break;
                }
            }
        }
        if (busy_flag.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lk(mu);
            caller_sleeping.store(true, std::memory_order_seq_cst);
            cv_done.wait(lk, [&] { return !busy_flag.load(std::memory_order_seq_cst); });
            caller_sleeping.store(false, std::memory_order_relaxed);
        }
        return true;
    }
    bool submit_captured(const core::CapturedGraph& cg, cudaStream_t st, std::string& prev_err) {
        wait_idle();
        if (!ok) {
            prev_err = std::move(err);
            ok = true;
            err.clear();
            return false;
        }
        task = {Task::Kind::Captured, &cg, nullptr, st};
        busy_flag.store(true, std::memory_order_seq_cst);
        if (worker_sleeping.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(mu);
            cv_work.notify_one();
        }
        return true;
    }

    bool submit_raw(cudaGraphExec_t exec, cudaStream_t st) {
        wait_idle();
        if (!ok) {
            ok = true;
            err.clear();
            return false;
        }
        task = {Task::Kind::RawExec, nullptr, exec, st};
        busy_flag.store(true, std::memory_order_seq_cst);
        if (worker_sleeping.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(mu);
            cv_work.notify_one();
        }
        return true;
    }

    bool wait(std::string& out_err) {
        wait_idle();
        if (!ok) {
            out_err = std::move(err);
            ok = true;
            err.clear();
            return false;
        }
        return true;
    }
};
#endif

class Session final : public model::ModelSession {
public:
    explicit Session(InklingModel& m) : m_(m), g_(m.geo()), dev0_(m.device()) {}
    ~Session() override {
        cudaSetDevice(dev0_);
        if (stream_) cudaStreamSynchronize(stream_);
#if defined(BASALT_HIP)
        if (tp2_) {
            std::string par_err;
            (void) par_launch_.wait(par_err);
            par_launch_.shutdown();
        }
        if (tp2_ && peer_.stream) {
            cudaSetDevice(dev1_);
            cudaStreamSynchronize(peer_.stream);
            cudaSetDevice(dev0_);
        }
#endif
        graphs_.clear();
        batch_graphs_.clear();
#if defined(BASALT_HIP)
        if (tp2_) {
            cudaSetDevice(dev1_);
            peer_.graphs.clear();
            peer_.batch_graphs.clear();
            if (draft_ev1_) cudaEventDestroy(draft_ev1_);
            draft_ev1_ = nullptr;
            cudaSetDevice(dev0_);
            if (!use_shared_comm_) local_comm_.close();
            if (logits_) {
                tp2_free_dev(logits_);
                logits_ = nullptr;
            }
            cudaSetDevice(dev1_);
            for (void* p : peer_.bufs) cudaFree(p);
            for (cudaEvent_t e : peer_.stage_ev)
                if (e) cudaEventDestroy(e);
            if (peer_.stream) cudaStreamDestroy(peer_.stream);
            cudaSetDevice(dev0_);
        }
#endif
        if (m_.spill().any() && ex_tally_) {   // how decode's lookups fell between the card and RAM
            std::vector<uint32_t> t((size_t) expert_pairs());
            if (cudaMemcpy(t.data(), ex_tally_, t.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess) {
                const CardShare sh = card_share(
                    t, g_.n_expert, [&](int l, int e) { return m_.on_card(l, e); },
#if defined(BASALT_HIP)
                    [&](int, int e) { return m_.tp2() && m_.tp2_expert_owner(e) == 1; }
#else
                    [](int, int) { return false; }
#endif
                );
                const uint64_t all = sh.all, card = sh.card;
                basalt::log::info("basalt inkling2", "experts: %llu decode lookups, %.2f%% on the card, %llu read from RAM",
                                  (unsigned long long) all, all ? 100.0 * (double) card / (double) all : 100.0,
                                  (unsigned long long) (all - card));
            }
        }
        if (df2_batch_) {
            cudaSetDevice(dev0_);
            df2_batch_.reset();
        }
        for (void* p : bufs_) cudaFree(p);
        if (kv_staging_) {
            kv_xfer_staging_destroy(kv_staging_);
            kv_staging_ = nullptr;
        }
        for (void* p : pinned_) cudaFreeHost(p);
        for (cudaEvent_t e : stage_ev_)
            if (e) cudaEventDestroy(e);
        if (draft_ev0_) cudaEventDestroy(draft_ev0_);
        for (cudaEvent_t e : {ra_ev_, ra_join_, gs_ev_, pf_ev_, pf_join_})
            if (e) cudaEventDestroy(e);
        if (ra_st_) cudaStreamDestroy(ra_st_);
        if (pf_st_) cudaStreamDestroy(pf_st_);
        if (stream_) cudaStreamDestroy(stream_);
    }

    bool init(std::string& err) {
        cudaSetDevice(dev0_);
        auto env_bool = [](const char* name, bool def) {
            if (const char* e = std::getenv(name)) return !(e[0] == '0' && e[1] == '\0');
            return def;
        };
        opt_tp2_fast_kv_xfer_ = env_bool("BASALT_TP2_FAST_KV_XFER", true);
        opt_batch_graphs_ = env_bool("BASALT_BATCH_GRAPHS", true);
        if (const char* e = std::getenv("BASALT_BATCH_ROWS")) {
            char* end = nullptr;
            const long v = std::strtol(e, &end, 10);
            if (end != e && v >= 1) opt_batch_rows_ = (int) std::min<long>(v, kMaxRows);
        }
#if defined(BASALT_HIP)
        tp2_ = m_.tp2();
        dev1_ = m_.peer_device();
        opt_tp2_par_launch_ = env_bool("BASALT_TP2_PAR_LAUNCH", false);
        if (const char* e = std::getenv("BASALT_DECODE_FP8_DENSE")) {
            char* end = nullptr;
            const long v = std::strtol(e, &end, 10);
            if (end != e && v >= 0 && v <= 3) opt_fp8_dense_ = (int) v;
        } else {
            opt_fp8_dense_ = 0;
        }
        opt_fp8_qkv_prep_ = env_bool("BASALT_DECODE_FP8_QKV_PREP", true);
        opt_soa_dense_ = env_bool("BASALT_DECODE_SOA_DENSE", true);
        if (const char* e = std::getenv("BASALT_DECODE_SOA_DENSE_MAX_T")) {
            char* end = nullptr;
            const long v = std::strtol(e, &end, 10);
            if (end != e && v >= 0) opt_soa_dense_max_t_ = (int) std::min<long>(v, kDecodeRows);
        } else {
            opt_soa_dense_max_t_ = 4;
        }
        opt_soa_qkv_prep_ = env_bool("BASALT_DECODE_QKV_PREP", true);
        opt_out_direct_push_ = env_bool("BASALT_DECODE_OUT_DIRECT_PUSH", false);
        opt_fp8_moe_ = env_bool("BASALT_DECODE_FP8_MOE", true);
        opt_fuse_router_ = env_bool("BASALT_FUSE_ROUTER", true);
        opt_fuse_post_attn_router_ = env_bool("BASALT_FUSE_POST_ATTN_ROUTER", false);
        opt_tp2_head_fuse_scatter_ = env_bool("BASALT_TP2_HEAD_FUSE_SCATTER", true);
        opt_soa_head_ = env_bool("BASALT_DECODE_SOA_HEAD", true);
        opt_tp2_fuse_moe_mix_ = env_bool("BASALT_TP2_FUSE_MOE_MIX", true);
        opt_two_stage_head_ = env_bool("BASALT_TWO_STAGE_HEAD", true);
        opt_flash_screen_head_ = env_bool("BASALT_FLASH_SCREEN_HEAD", false);
        if (const char* e = std::getenv("BASALT_FLASH_SCREEN_MARGIN")) {
            char* end = nullptr;
            const float v = std::strtof(e, &end);
            if (end != e && v >= 0.0f) opt_flash_screen_margin_ = v;
        }
        if (const char* e = std::getenv("BASALT_FLASH_MOE_TAIL_TAU")) {
            char* end = nullptr;
            const float v = std::strtof(e, &end);
            if (end != e && v >= 0.0f && v <= 1.0f) opt_flash_moe_tail_tau_ = v;
        }
        if (const char* e = std::getenv("BASALT_FLASH_MOE_TAIL_RANK")) {
            char* end = nullptr;
            const long v = std::strtol(e, &end, 10);
            if (end != e && v >= 1 && v <= 8) opt_flash_moe_tail_rank_ = (int) v;
        }
        if (const char* e = std::getenv("BASALT_FLASH_MOE_SINGLETON_TAU")) {
            char* end = nullptr;
            const float v = std::strtof(e, &end);
            if (end != e && v >= 0.0f && v <= 1.0f) opt_flash_moe_singleton_tau_ = v;
        }
#endif
        if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&ra_st_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&pf_st_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ra_ev_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ra_join_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&gs_ev_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&pf_ev_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&pf_join_, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create a stream";
            return false;
        }
        if (!walk(g_, walk_, err)) return false;
        attention_decode_init_device();
        bool ok = true;
        auto f = [&](int64_t n) { return (float*) alloc((size_t) n * 4, ok); };
        const int64_t E = g_.n_embd, R = kMaxRows;
        const size_t elem = m_.cache_fp8() ? 1 : 2;
        const int64_t ctx = m_.context();
        const int kvh = kv_heads();
        const int nh = heads();
        const int out_w = out_cols();
        const int proj_w = tp2() ? kProj / 2 : kProj;
        int max_slot = 0;
        for (const Visit& v : g_.visits) max_slot = std::max(max_slot, v.slot);
        vc_.assign((size_t) max_slot + 1, VisitCache{});
        for (const Visit& v : g_.visits) {
            VisitCache& c = vc_[(size_t) v.slot];
            c.ring = g_.swa[(size_t) v.layer];
            c.cap = c.ring ? (int64_t) g_.window + kMaxRows : ctx;
            const size_t bytes = (size_t) kvh * (size_t) c.cap * kHeadDim * elem;
            if (!c.ring) {   // the range of the whole context reserved, backed from the card's KV pool as the conversation grows
                for (int j = 0; j < 2; ++j) {
                    auto a = std::make_unique<core::ElasticArray>();
                    if (ok && !a->open(bytes, err, 1)) ok = false;
                    (j ? c.v : c.k) = a->data();
                    elastic_.push_back(std::move(a));
                    elastic_card_.push_back(0);
                }
            } else {
                c.k = alloc(bytes, ok);
                c.v = alloc(bytes, ok);
            }
            c.k_ring = f((int64_t) kConvRing * kvh * kHeadDim);
            c.v_ring = f((int64_t) kConvRing * kvh * kHeadDim);
            c.a_ring = f((int64_t) kConvRing * E);
            c.m_ring = f((int64_t) kConvRing * E);
        }
        // the row buffers of one call, by their roles in the walk
        for (float*& b : role_) b = f(R * E);
        emb_ = f(R * E);
        mix_ = f(3 * R * E);
        msg_ = f((int64_t) (g_.loop_end - g_.loop_start) * kStreams * R * E);
        ctrl_scr_ = f((int64_t) ctrl_scratch_floats(g_.gate_rank));
        nrm_ = f(R * E);
        y_ = f(R * proj_w);
        q_ = f(R * nh * kHeadDim); r_ = f(R * nh * kRel); sink_ = f(R * nh);
        o_ = f(R * E); resid_ = f(R * E); fin_ = f(R * E);
        att_scr_ = alloc(attention_decode_scratch(kMaxRows, std::max<int64_t>(ctx, g_.window), kvh), ok);
        for (void*& x : xq_) x = alloc(q8_1_scratch_bytes((int) E, kMaxRows), ok);
        xo_ = alloc(q8_1_scratch_bytes(out_w, kMaxRows), ok);
#if defined(BASALT_HIP)
        xo_f32_ = f(R * out_w);
        for (float*& p : nrm_qkv_) p = f(R * E);
        const size_t prep_scr_bytes = std::max(fp8_qkv_prep_scratch_bytes(), q8_soa_qkv_prep_scratch_bytes());
        prep_scr_ = alloc(prep_scr_bytes, ok);
#endif
        rlog_ = f(R * g_.n_expert); rw_ = f(R * g_.n_used); ids_ = (int32_t*) alloc((size_t) R * g_.n_used * 4, ok);
        const int64_t pairs = R * g_.n_used;
        ex_ptr_ = (unsigned long long*) alloc((size_t) pairs * 8, ok);
        ex_start_ = (int32_t*) alloc((size_t) (pairs + 2) * 4, ok);
        ex_ng_ = (int32_t*) alloc(16, ok);
        ex_dst_ = (int32_t*) alloc((size_t) pairs * 4, ok);
        ex_tok_ = (int32_t*) alloc((size_t) pairs * 4, ok);
        size_t ex_scr_bytes = bk::native_expert_scratch_bytes(pairs, g_.n_ff_exp);
#if defined(BASALT_HIP)
        ex_scr_bytes = std::max(ex_scr_bytes, nvfp4_soa_moe_decode_scratch_bytes((int) pairs));
        ex_scr_bytes = std::max(ex_scr_bytes, fp8_moe_coda_decode_scratch_bytes((int) pairs));
#endif
        ex_scr_ = alloc(ex_scr_bytes, ok);
        ex_rows_ = f(pairs * E);
#if defined(BASALT_HIP)
        ex_done_ = (int32_t*) alloc(16, ok);
        if (tp2_) {
            ex_owner_ = (uint32_t*) alloc(64, ok);
        }
#endif
        ex_tally_ = (uint32_t*) alloc((size_t) expert_pairs() * 4, ok);
        rec_blobs_ = (unsigned long long*) alloc((size_t) g_.visits.size() * kAheadExperts * 8, ok);
        rec_n_ = (int32_t*) alloc((size_t) g_.visits.size() * 4, ok);
        nrm1_ = f((int64_t) g_.visits.size() * kGuessRows * E);
        gs_ids_ = (int32_t*) alloc((size_t) g_.visits.size() * kGuessExperts * 4, ok);
        gs_log_ = f((int64_t) kGuessRows * g_.n_expert);
        gs_w_ = f(kGuessExperts);
        pf_sink_ = (uint32_t*) alloc(4, ok);
#if defined(BASALT_HIP)
        if (tp2_) {
            moe_part_ = f(R * E);
            logits_p0_ = f(R * m_.head_v0());
            if (ok) {
                logits_ = static_cast<float*>(tp2_alloc_uncached((size_t) R * (size_t) g_.n_vocab * 4));
                if (!logits_) ok = false;
            }
        } else {
            logits_ = f(R * (int64_t) g_.n_vocab);
        }
        {
            const int n_out0 = tp2_ ? (int) m_.head_v0() : g_.n_vocab;
            size_t hs0 = 0;
            if (m_.head_q8_p() != nullptr) hs0 = std::max(hs0, q8_soa_head_two_stage_scratch_bytes(n_out0, (int) E, kMaxRows));
            if (m_.head_2bit() != nullptr) hs0 = std::max(hs0, q8_soa_head_screen_scratch_bytes(n_out0, (int) E, kMaxRows));
            if (hs0 > 0) head_scr_ = alloc(hs0, ok);
            head_xq_ = alloc(q8_1_scratch_bytes((int) E, kMaxRows), ok);
        }
#else
        logits_ = f(R * (int64_t) g_.n_vocab);
#endif
        lp_ = f((int64_t) bk::row_logprobs_scratch_floats(kMaxRows, g_.n_vocab) + R * (bk::kLogprobStride + 1));
        pick_ = (int32_t*) alloc(4 * 128, ok);
        d_qprob_ = f(R);
        io_d_ = (int32_t*) alloc((size_t) 2 * R * 4, ok);   // a window's tokens, then its positions
        tok_d_ = io_d_;
        pos_d_ = io_d_ + R;
        if (ok && cudaMallocHost((void**) &io_h_, (size_t) kStage * 2 * R * 4) != cudaSuccess) ok = false;
        else if (ok) pinned_.push_back(io_h_);
        for (cudaEvent_t& e : stage_ev_)
            if (ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (ok && cudaEventCreateWithFlags(&draft_ev0_, cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (!ok) {
            err = "out of device memory for the session";
            return false;
        }
        for (const VisitCache& c : vc_) {
            cudaMemsetAsync(c.k_ring, 0, (size_t) kConvRing * kvh * kHeadDim * 4, stream_);
            cudaMemsetAsync(c.v_ring, 0, (size_t) kConvRing * kvh * kHeadDim * 4, stream_);
            cudaMemsetAsync(c.a_ring, 0, (size_t) kConvRing * E * 4, stream_);
            cudaMemsetAsync(c.m_ring, 0, (size_t) kConvRing * E * 4, stream_);
        }
        if (ok) cudaMemsetAsync(ex_tally_, 0, (size_t) expert_pairs() * 4, stream_);
        if (ok) cudaMemsetAsync(rec_n_, 0, (size_t) g_.visits.size() * 4, stream_);
#if defined(BASALT_HIP)
        if (ok && ex_done_) cudaMemsetAsync(ex_done_, 0, 16, stream_);
        if (ok && prep_scr_) cudaMemsetAsync(prep_scr_, 0, prep_scr_bytes, stream_);
        uint32_t static_owner_mask[16] = {};
        const bool upload_static_owner = tp2_ && !m_.tp2_replicated_experts();
        if (upload_static_owner) {
            for (int e = 0; e < g_.n_expert && e < 512; ++e) {
                if (m_.tp2_expert_owner(e) == 1) static_owner_mask[e >> 5] |= (1u << (e & 31));
            }
            if (ok && ex_owner_) cudaMemcpyAsync(ex_owner_, static_owner_mask, sizeof(static_owner_mask), cudaMemcpyHostToDevice, stream_);
        }
#endif
        cudaStreamSynchronize(stream_);
#if defined(BASALT_HIP)
        if (tp2_) {
            cudaSetDevice(dev1_);
            if (cudaStreamCreateWithFlags(&peer_.stream, cudaStreamNonBlocking) != cudaSuccess) {
                cudaSetDevice(dev0_);
                err = "cannot create peer stream";
                return false;
            }
            attention_decode_init_device();
            auto palloc = [&](size_t bytes) -> void* {
                void* p = nullptr;
                if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
                    ok = false;
                    return nullptr;
                }
                peer_.bufs.push_back(p);
                return p;
            };
            auto pf = [&](int64_t n) { return static_cast<float*>(palloc((size_t) n * 4)); };
            peer_.vc.assign((size_t) max_slot + 1, VisitCache{});
            for (const Visit& v : g_.visits) {
                VisitCache& c = peer_.vc[(size_t) v.slot];
                c.ring = g_.swa[(size_t) v.layer];
                c.cap = c.ring ? (int64_t) g_.window + kMaxRows : ctx;
                const size_t bytes = (size_t) kvh * (size_t) c.cap * kHeadDim * elem;
                if (!c.ring) {
                    for (int j = 0; j < 2; ++j) {
                        auto a = std::make_unique<core::ElasticArray>();
                        if (ok && !a->open(bytes, err, 1)) ok = false;
                        (j ? c.v : c.k) = a->data();
                        elastic_.push_back(std::move(a));
                        elastic_card_.push_back(1);
                    }
                } else {
                    c.k = palloc(bytes);
                    c.v = palloc(bytes);
                }
                c.k_ring = pf((int64_t) kConvRing * kvh * kHeadDim);
                c.v_ring = pf((int64_t) kConvRing * kvh * kHeadDim);
                c.a_ring = pf((int64_t) kConvRing * E);
                c.m_ring = pf((int64_t) kConvRing * E);
            }
            for (float*& b : peer_.role) b = pf(R * E);
            peer_.emb = pf(R * E);
            peer_.mix = pf(3 * R * E);
            peer_.msg = pf((int64_t) (g_.loop_end - g_.loop_start) * kStreams * R * E);
            peer_.ctrl_scr = pf((int64_t) ctrl_scratch_floats(g_.gate_rank));
            peer_.nrm = pf(R * E);
            peer_.y = pf(R * proj_w);
            peer_.q = pf(R * nh * kHeadDim);
            peer_.r = pf(R * nh * kRel);
            peer_.sink = pf(R * nh);
            peer_.o = pf(R * E);
            peer_.resid = pf(R * E);
            peer_.fin = pf(R * E);
            peer_.att_scr = palloc(attention_decode_scratch(kMaxRows, std::max<int64_t>(ctx, g_.window), kvh));
            for (void*& x : peer_.xq) x = palloc(q8_1_scratch_bytes((int) E, kMaxRows));
            peer_.xo = palloc(q8_1_scratch_bytes(out_w, kMaxRows));
            peer_.xo_f32 = pf(R * out_w);
            for (float*& p : peer_.nrm_qkv) p = pf(R * E);
            peer_.prep_scr = palloc(prep_scr_bytes);
            peer_.rlog = pf(R * g_.n_expert);
            peer_.rw = pf(R * g_.n_used);
            peer_.ids = static_cast<int32_t*>(palloc((size_t) R * g_.n_used * 4));
            peer_.ex_ptr = static_cast<unsigned long long*>(palloc((size_t) pairs * 8));
            peer_.ex_start = static_cast<int32_t*>(palloc((size_t) (pairs + 2) * 4));
            peer_.ex_ng = static_cast<int32_t*>(palloc(16));
            peer_.ex_dst = static_cast<int32_t*>(palloc((size_t) pairs * 4));
            peer_.ex_tok = static_cast<int32_t*>(palloc((size_t) pairs * 4));
            peer_.ex_scr = palloc(ex_scr_bytes);
            peer_.ex_rows = pf(pairs * E);
            peer_.ex_owner = static_cast<uint32_t*>(palloc(64));
            peer_.ex_done = static_cast<int32_t*>(palloc(16));
            peer_.moe_part = pf(R * E);
            peer_.logits_p1 = pf(R * m_.head_v1());
            size_t hs1 = 0;
            if (m_.head_peer_q8_p() != nullptr)
                hs1 = std::max(hs1, q8_soa_head_two_stage_scratch_bytes((int) m_.head_v1(), (int) E, kMaxRows));
            if (m_.head_peer_2bit() != nullptr)
                hs1 = std::max(hs1, q8_soa_head_screen_scratch_bytes((int) m_.head_v1(), (int) E, kMaxRows));
            if (hs1 > 0) peer_.head_scr = palloc(hs1);
            peer_.head_xq = palloc(q8_1_scratch_bytes((int) E, kMaxRows));
            peer_.ex_tally = static_cast<uint32_t*>(palloc((size_t) expert_pairs() * 4));
            peer_.rec_blobs = static_cast<unsigned long long*>(palloc((size_t) g_.visits.size() * kAheadExperts * 8));
            peer_.rec_n = static_cast<int32_t*>(palloc((size_t) g_.visits.size() * 4));
            peer_.io_d = static_cast<int32_t*>(palloc((size_t) 2 * R * 4));
            peer_.tok_d = peer_.io_d;
            peer_.pos_d = peer_.io_d + R;
            for (cudaEvent_t& e : peer_.stage_ev)
                if (ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) ok = false;
            if (ok && cudaEventCreateWithFlags(&draft_ev1_, cudaEventDisableTiming) != cudaSuccess) ok = false;
            if (!ok) {
                cudaSetDevice(dev0_);
                err = "out of peer device memory for the session";
                return false;
            }
            for (const VisitCache& c : peer_.vc) {
                cudaMemsetAsync(c.k_ring, 0, (size_t) kConvRing * kvh * kHeadDim * 4, peer_.stream);
                cudaMemsetAsync(c.v_ring, 0, (size_t) kConvRing * kvh * kHeadDim * 4, peer_.stream);
                cudaMemsetAsync(c.a_ring, 0, (size_t) kConvRing * E * 4, peer_.stream);
                cudaMemsetAsync(c.m_ring, 0, (size_t) kConvRing * E * 4, peer_.stream);
            }
            cudaMemsetAsync(peer_.ex_tally, 0, (size_t) expert_pairs() * 4, peer_.stream);
            cudaMemsetAsync(peer_.rec_n, 0, (size_t) g_.visits.size() * 4, peer_.stream);
            cudaMemsetAsync(peer_.ex_done, 0, 16, peer_.stream);
            cudaMemsetAsync(peer_.prep_scr, 0, prep_scr_bytes, peer_.stream);
            if (upload_static_owner && peer_.ex_owner)
                cudaMemcpyAsync(peer_.ex_owner, static_owner_mask, sizeof(static_owner_mask), cudaMemcpyHostToDevice, peer_.stream);
            cudaStreamSynchronize(peer_.stream);
            cudaSetDevice(dev0_);
        }
#endif
#if defined(BASALT_HIP)
        std::shared_ptr<SharedPromptState>& shared_slot = m_.shared_prompt_slot();
        const bool create_shared = !shared_slot;
        if (create_shared) {
            auto sp = std::make_shared<SharedPromptState>();
            sp->dev0 = dev0_;
            shared_slot = sp;
        }
        shared_ = shared_slot;
        auto rollback_shared = [&]() {
            if (create_shared) {
                shared_.reset();
                shared_slot.reset();
            }
        };
        if (tp2_) {
            if (create_shared) {
                if (!shared_->comm.init(dev0_, dev1_, (int) (R * E), kPromptChunk * (int) E, err)) {
                    rollback_shared();
                    return false;
                }
                shared_->comm_init = true;
                use_shared_comm_ = true;
            } else {
                if (!local_comm_.init(dev0_, dev1_, (int) (R * E), 0, err)) return false;
                use_shared_comm_ = false;
            }
        }
        const int tap_rows_init = (create_shared && m_.dspark() && !m_.dspark()->df2) ? 512 : kMaxRows;
        if (!dspark_.init(m_.dspark(), g_, m_.context(), tap_rows_init, nullptr, m_.flags().diag_dump, m_.cache_int8(),
                          err, dev0_, tp2_ ? dev1_ : -1, tp2_ ? peer_.stream : nullptr, m_.cache_fp8())) {   // DSPARK HOOK
            rollback_shared();
            return false;
        }
        own_tap_ = dspark_.tap_base();
        own_tap_rows_ = dspark_.tap_rows();
        if (tp2_ && opt_tp2_par_launch_) {
            par_launch_.start(dev1_);
            dspark_.set_peer_launcher(&Session::dspark_peer_launch_cb, this);
        }
        if (create_shared) {
            if (m_.dspark() != nullptr) {
                cudaSetDevice(dev0_);
                const size_t tap_bytes = 4ull * (size_t) kPromptChunk * (size_t) E * sizeof(float);
                if (cudaMalloc(&shared_->tap, tap_bytes) != cudaSuccess) {
                    (void) cudaGetLastError();
                    rollback_shared();
                    err = "out of device memory for shared prompt drafter tap";
                    return false;
                }
                cudaMemset(shared_->tap, 0, tap_bytes);
                shared_->tap_rows = kPromptChunk;
            }
            shared_->prompt = make_prompt(m_, vc_, dspark_, stream_, err, tp2_ ? &shared_->comm : nullptr,
                                          tp2_ ? peer_.stream : nullptr, tp2_ ? &peer_.vc : nullptr);   // PROMPT HOOK
            if (!shared_->prompt && !err.empty()) {
                rollback_shared();
                return false;
            }
        }
        count_backed();
        if (!ensure_positions(m_.flags().kv_pool ? 1 : m_.context(), err)) {
            rollback_shared();
            return false;
        }
        return true;
#else
        std::shared_ptr<SharedPromptState>& shared_slot = m_.shared_prompt_slot();
        const bool create_shared = !shared_slot;
        if (create_shared) {
            auto sp = std::make_shared<SharedPromptState>();
            sp->dev0 = dev0_;
            shared_slot = sp;
        }
        shared_ = shared_slot;
        auto rollback_shared = [&]() {
            if (create_shared) {
                shared_.reset();
                shared_slot.reset();
            }
        };
        const int tap_rows_init = (create_shared && m_.dspark() && !m_.dspark()->df2) ? 512 : kMaxRows;
        if (!dspark_.init(m_.dspark(), g_, m_.context(), tap_rows_init, nullptr, m_.flags().diag_dump, m_.cache_int8(),
                          err, dev0_, -1, nullptr, m_.cache_fp8())) {   // DSPARK HOOK
            rollback_shared();
            return false;
        }
        own_tap_ = dspark_.tap_base();
        own_tap_rows_ = dspark_.tap_rows();
        if (create_shared) {
            if (m_.dspark() != nullptr) {
                const size_t tap_bytes = 4ull * (size_t) kPromptChunk * (size_t) E * sizeof(float);
                if (cudaMalloc(&shared_->tap, tap_bytes) != cudaSuccess) {
                    (void) cudaGetLastError();
                    rollback_shared();
                    err = "out of device memory for shared prompt drafter tap";
                    return false;
                }
                cudaMemset(shared_->tap, 0, tap_bytes);
                shared_->tap_rows = kPromptChunk;
            }
            shared_->prompt = make_prompt(m_, vc_, dspark_, stream_, err);   // PROMPT HOOK
            if (!shared_->prompt && !err.empty()) {
                rollback_shared();
                return false;
            }
        }
        count_backed();
        if (!ensure_positions(m_.flags().kv_pool ? 1 : m_.context(), err)) {
            rollback_shared();
            return false;
        }
        return true;
#endif
    }

    model::Result prepare() override {
#if defined(BASALT_HIP)
        if (tp2_) {
            std::string err;
            if (!dspark_.attach_peer(dev0_, dev1_, peer_.stream, err))
                return {model::Status::Error, "inkling2: " + err};
            peer_dspark_attached_ = dspark_.on() && !dspark_.is_dflash2();
        }
#endif
        if (shared_ && shared_->prompt) {
            std::lock_guard<std::mutex> lk(shared_->mu);
            if (!shared_->prepared) {
#if defined(BASALT_HIP)
                shared_->prompt->rebind(vc_, dspark_, stream_, tp2_ ? &shared_->comm : nullptr,
                                        tp2_ ? peer_.stream : nullptr, tp2_ ? &peer_.vc : nullptr);
#else
                shared_->prompt->rebind(vc_, dspark_, stream_);
#endif
                shared_->prompt->prepare();
                shared_->prepared = true;
            }
        }
        return {};
    }

    static int request_head_top_k(const model::DecodeRequest& r, bool bias_on) {
        if (r.logits != nullptr || bias_on) return 0;
        if (r.sampling == nullptr) return 1;
        if (r.sampling->penalty_last_n > 0 &&
            (r.sampling->penalty_repeat != 1.0f || r.sampling->penalty_freq != 0.0f ||
             r.sampling->penalty_present != 0.0f))
            return 0;
        if (r.sampling->greedy || r.sampling->temperature <= 0.0f) return 1;
        return r.sampling->top_k;
    }

    int resolve_head_mode(int head, int head_top_k) const {
#if defined(BASALT_HIP)
        if (head <= 0 || g_.logit_softcap <= 0.0f || !opt_soa_head_ || m_.head_q8_soa() == nullptr) return 0;
        if (opt_flash_screen_head_ && m_.head_2bit() != nullptr && head_scr_ != nullptr &&
            (!tp2_ || (m_.head_peer_2bit() != nullptr && m_.head_peer_q8_soa() != nullptr &&
                       peer_.head_scr != nullptr))) {
            return 2;
        }
        if (opt_two_stage_head_ && head_top_k >= 1 && head_top_k <= 64 && m_.head_q8_p() != nullptr &&
            head_scr_ != nullptr &&
            (!tp2_ || (m_.head_peer_q8_p() != nullptr && m_.head_peer_q8_soa() != nullptr &&
                       peer_.head_scr != nullptr))) {
            return 1;
        }
#else
        (void) head;
        (void) head_top_k;
#endif
        return 0;
    }

    model::Result decode_window(const model::DecodeRequest& r) override {
        if (r.n_tokens < 1) return {model::Status::Error, "inkling2: an empty window"};
        if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "inkling2: the window runs past the context"};
        std::string err;
        if (!ensure_positions(r.pos + r.n_tokens, err)) return {model::Status::Refused, "inkling2: " + err};
        hist_.resize((size_t) r.pos);
        const int head_top_k = request_head_top_k(r, bias_on_);
        bool synced0 = false;
        for (int t0 = 0; t0 < r.n_tokens; t0 += kMaxRows) {
            const int n = std::min(kMaxRows, r.n_tokens - t0);
            const bool last = t0 + n == r.n_tokens;
            const bool want = r.row_tokens || (last && (r.next_token || r.logits));
            const int head = !want ? 0 : r.row_tokens ? n : 1;
            const int mode = resolve_head_mode(head, head_top_k);
            if (!forward(r.tokens + t0, nullptr, n, r.pos + t0, head, mode, head_top_k, err))
                return {model::Status::Error, "inkling2: " + err};
            lookups_ += (int64_t) n * g_.n_used * (int64_t) g_.visits.size();
            for (int i = 0; i < n; ++i) hist_.push_back(r.tokens[t0 + i]);
            head_rows_ = head;
            head_pruned_ = (mode != 0 && head > 0);
            head_mode_last_ = mode;
            batch_logits_ = nullptr;
            if (!want) {
                synced0 = false;
                continue;
            }
            if (!pick(r, t0, head, err)) return {model::Status::Error, "inkling2: " + err};
            synced0 = true;
            if (r.row_tokens)
                for (int i = 0; i < n; ++i) r.row_tokens[t0 + i] = picks_[(size_t) i];
            if (last && r.next_token) *r.next_token = picks_[(size_t) head - 1];
            if (last && r.logits) {
                cudaMemcpyAsync(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost, stream_);
                synced0 = false;
            }
        }
        const cudaError_t e0 = synced0 ? cudaSuccess : cudaStreamSynchronize(stream_);
        cudaError_t e1 = cudaSuccess;
#if defined(BASALT_HIP)
        if (tp2_ && !(synced0 && head_rows_ > 0)) {
            cudaSetDevice(dev1_);
            e1 = cudaStreamSynchronize(peer_.stream);
            cudaSetDevice(dev0_);
        }
#endif
        if (e0 != cudaSuccess || e1 != cudaSuccess) return {model::Status::Error, "inkling2: the window failed"};
        return {};
    }

    int batch_rows() const override { return opt_batch_rows_; }

    model::Result draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos,
                              const int* n, int count) override {
        for (int i = 0; i < count; ++i) {
            if (peers[i] == nullptr) return {model::Status::Error, "inkling2: null session in draft_batch"};
            const auto* s = static_cast<const Session*>(peers[i]);
            if (&s->m_ != &m_) return {model::Status::Error, "inkling2: foreign session in draft_batch"};
        }
        if (count <= 0) return {};
#if defined(BASALT_HIP)
        if (count >= 2 && dspark_.is_dflash2()) {
            cudaSetDevice(dev0_);
            for (int i = 1; i < count; ++i) {
                auto* s = static_cast<Session*>(peers[i]);
                if (tp2_ && s->opt_tp2_par_launch_) {
                    std::string pe;
                    if (!s->par_launch_.wait(pe)) return {model::Status::Error, "inkling2: " + pe};
                }
                cudaEventRecord(s->draft_ev0_, s->stream_);
                cudaStreamWaitEvent(stream_, s->draft_ev0_, 0);
            }
            if (!df2_batch_) {
                auto b = std::make_unique<Dflash2Batch>();
                std::string be;
                if (!b->init(dspark_.dflash2_hook()->weights(), kMaxRows, kMaxRows, dspark_.tap_rows(), dspark_.tap_base(), be))
                    return {model::Status::Error, "inkling2: " + be};
                df2_batch_ = std::move(b);
            }
            std::vector<Dflash2Hook*> hooks((size_t) count);
            for (int i = 0; i < count; ++i) hooks[(size_t) i] = static_cast<Session*>(peers[i])->dspark_.dflash2_hook();
            return df2_batch_->draft(hooks.data(), anchors, pos, n, count, stream_);
        }
#endif
        for (int i = 0; i < count; ++i) {
            auto* cur = static_cast<Session*>(peers[i]);
#if defined(BASALT_HIP)
            if (tp2_ && i > 0) {
                auto* prev = static_cast<Session*>(peers[i - 1]);
                std::string pe;
                if (!prev->par_launch_.wait(pe)) return {model::Status::Error, "inkling2: " + pe};
                cudaSetDevice(dev0_);
                cudaEventRecord(prev->draft_ev0_, prev->stream_);
                cudaStreamWaitEvent(cur->stream_, prev->draft_ev0_, 0);
                cudaSetDevice(dev1_);
                cudaEventRecord(prev->draft_ev1_, prev->peer_.stream);
                cudaStreamWaitEvent(cur->peer_.stream, prev->draft_ev1_, 0);
                cudaSetDevice(dev0_);
            }
#endif
            if (model::Result r = cur->draft_begin(anchors[i], pos[i], n[i]); !r.ok()) return r;
        }
        return {};
    }

    model::Result decode_batch(model::ModelSession* const* peers, const model::DecodeRequest* reqs, int n) override {
        if (n <= 0) return {};
        if (n == 1) {
            if (peers[0] == nullptr) return {model::Status::Error, "inkling2: null session in decode_batch"};
            return peers[0]->decode_window(reqs[0]);
        }
        if (n > kMaxRows) return {model::Status::Refused, "inkling2: batch exceeds max rows"};
        Session* ss[kMaxRows] = {};
        int t_of[kMaxRows] = {};
        int off_of[kMaxRows] = {};
        int64_t fk_of[kMaxRows] = {};
        int total = 0;
        bool want_any = false;
        for (int i = 0; i < n; ++i) {
            if (peers[i] == nullptr) return {model::Status::Error, "inkling2: null session in decode_batch"};
            auto* s = static_cast<Session*>(peers[i]);
            if (&s->m_ != &m_) return {model::Status::Error, "inkling2: foreign session in decode_batch"};
            const model::DecodeRequest& r = reqs[i];
            if (r.n_tokens < 1) return {model::Status::Error, "inkling2: empty request in decode_batch"};
            if (r.pos < 0 || r.pos + r.n_tokens > m_.context())
                return {model::Status::Refused, "inkling2: the window runs past the context"};
            ss[i] = s;
            t_of[i] = r.n_tokens;
            off_of[i] = total;
            total += r.n_tokens;
            int64_t fk =
#if defined(BASALT_HIP)
                512;
#else
                1024;
#endif
            while (fk < r.pos + r.n_tokens) fk <<= 1;
            fk_of[i] = std::min<int64_t>(fk, m_.context());
            if (r.row_tokens || r.next_token || r.logits) want_any = true;
        }
        if (total > batch_rows()) return {model::Status::Refused, "inkling2: batch exceeds batch_rows"};
        std::string err;
        for (int i = 0; i < n; ++i) {
            if (!ss[i]->ensure_positions(reqs[i].pos + t_of[i], err))
                return {model::Status::Refused, "inkling2: " + err};
            ss[i]->hist_.resize((size_t) reqs[i].pos);
        }
        // Ensure every participating slot's streams are idle before ss[0] reads/writes their vc_ / dspark_.
        cudaSetDevice(dev0_);
        for (int i = 0; i < n; ++i) {
            if (cudaStreamQuery(ss[i]->stream_) == cudaErrorNotReady) (void) cudaStreamSynchronize(ss[i]->stream_);
        }
#if defined(BASALT_HIP)
        if (tp2_) {
            cudaSetDevice(dev1_);
            for (int i = 0; i < n; ++i) {
                if (cudaStreamQuery(ss[i]->peer_.stream) == cudaErrorNotReady)
                    (void) cudaStreamSynchronize(ss[i]->peer_.stream);
            }
            cudaSetDevice(dev0_);
        }
#endif
        (void) cudaGetLastError();
        int head_top_k = 1;
        for (int i = 0; i < n; ++i) {
            const int tk = request_head_top_k(reqs[i], ss[i]->bias_on_);
            if (tk <= 0 || tk > 64) {
                head_top_k = 0;
                break;
            }
            head_top_k = std::max(head_top_k, tk);
        }
        const int head_total = want_any ? total : 0;
        const int head_mode = ss[0]->resolve_head_mode(head_total, head_top_k);
        if (!ss[0]->forward_batch(ss, reqs, t_of, off_of, fk_of, n, total, head_total, head_mode, head_top_k, err))
            return {model::Status::Error, "inkling2: " + err};
        const int64_t per_row_lookups = (int64_t) g_.n_used * (int64_t) g_.visits.size();
        for (int i = 0; i < n; ++i) {
            ss[i]->lookups_ += (int64_t) t_of[i] * per_row_lookups;
            for (int t = 0; t < t_of[i]; ++t) ss[i]->hist_.push_back(reqs[i].tokens[t]);
            ss[i]->dspark_.note(reqs[i].pos, t_of[i]);
        }
        int head_of[kMaxRows] = {};
        if (head_total > 0) {
            cudaSetDevice(dev0_);
            const size_t q8_row = (size_t) g_.n_embd / 32 * 36;
            for (int i = n - 1; i >= 0; --i) {
                const model::DecodeRequest& r = reqs[i];
                const bool want_i = r.row_tokens || r.next_token || r.logits;
                const int head_i = !want_i ? 0 : r.row_tokens ? t_of[i] : 1;
                head_of[i] = head_i;
                ss[i]->head_rows_ = head_i;
                ss[i]->head_pruned_ = (head_mode != 0 && head_i > 0);
                ss[i]->head_mode_last_ = head_mode;
                if (head_i <= 0) {
                    ss[i]->batch_logits_ = nullptr;
                    continue;
                }
                const int src_row0 = off_of[i] + t_of[i] - head_i;
                ss[i]->batch_logits_ = ss[0]->logits_ + (size_t) src_row0 * g_.n_vocab;
#if defined(BASALT_HIP)
                if (head_mode != 0 && !(i == 0 && src_row0 == 0)) {
                    cudaMemcpyAsync(ss[i]->head_xq_,
                                    static_cast<const uint8_t*>(ss[0]->head_xq_) + (size_t) src_row0 * q8_row,
                                    (size_t) head_i * q8_row, cudaMemcpyDeviceToDevice, ss[0]->stream_);
                    if (tp2_) {
                        cudaSetDevice(dev1_);
                        cudaMemcpyAsync(ss[i]->peer_.head_xq,
                                        static_cast<const uint8_t*>(ss[0]->peer_.head_xq) + (size_t) src_row0 * q8_row,
                                        (size_t) head_i * q8_row, cudaMemcpyDeviceToDevice, ss[0]->peer_.stream);
                        cudaSetDevice(dev0_);
                    }
                } else if (head_mode != 0 && i == 0 && src_row0 == 0) {
                    // head_xq_ already holds rows 0..total-1 on dev0_ (and peer_.head_xq on dev1_)
                }
#else
                (void) q8_row;
#endif
            }
            for (int i = 0; i < n; ++i) {
                const int head_i = head_of[i];
                if (head_i <= 0) continue;
                const int hist_row0 = reqs[i].row_tokens ? 0 : (t_of[i] - head_i);
                if (!ss[i]->pick(reqs[i], hist_row0, head_i, err, ss[0]->stream_, false))
                    return {model::Status::Error, "inkling2: " + err};
                if (reqs[i].logits) {
                    if (cudaMemcpyAsync(reqs[i].logits, ss[i]->active_logits() + (size_t) (head_i - 1) * g_.n_vocab,
                                        (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost,
                                        ss[0]->stream_) != cudaSuccess) {
                        return {model::Status::Error, "inkling2: reading batch logits failed"};
                    }
                }
            }
        } else {
            for (int i = 0; i < n; ++i) {
                ss[i]->head_rows_ = 0;
                ss[i]->head_pruned_ = false;
                ss[i]->head_mode_last_ = 0;
                ss[i]->batch_logits_ = nullptr;
            }
        }
        const cudaError_t e0 = cudaStreamSynchronize(ss[0]->stream_);
        cudaError_t e1 = cudaSuccess;
#if defined(BASALT_HIP)
        if (tp2_) {
            cudaSetDevice(dev1_);
            e1 = cudaStreamSynchronize(ss[0]->peer_.stream);
            cudaSetDevice(dev0_);
        }
#endif
        if (e0 != cudaSuccess || e1 != cudaSuccess)
            return {model::Status::Error, "inkling2: the batch window failed"};
        for (int i = 0; i < n; ++i) {
            const int head_i = head_of[i];
            if (head_i <= 0) continue;
            if (reqs[i].row_tokens) {
                for (int t = 0; t < t_of[i]; ++t) reqs[i].row_tokens[t] = ss[i]->picks_[(size_t) t];
            }
            if (reqs[i].next_token) *reqs[i].next_token = ss[i]->picks_[(size_t) head_i - 1];
        }
        return {};
    }

    model::Result prefill_chunk(const model::PrefillRequest& r) override {
        if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "inkling2: the prompt runs past the context"};
        if (r.pos == 0) restart_positions(r.n_tokens);
        if (model::Result kr = kv_back(r.pos + r.n_tokens); !kr.ok()) return kr;
        hist_.resize((size_t) r.pos);
        if (shared_ && shared_->prompt && r.n_tokens > 16) {   // PROMPT HOOK
            std::lock_guard<std::mutex> lk(shared_->mu);
            struct TapGuard {
                DsparkHook& ds;
                float* tap;
                int rows;
                ~TapGuard() { ds.use_tap(tap, rows); }
            } tap_guard{dspark_, own_tap_, own_tap_rows_};
            if (shared_->tap) dspark_.use_tap(shared_->tap, shared_->tap_rows);
#if defined(BASALT_HIP)
            shared_->prompt->rebind(vc_, dspark_, stream_, tp2_ ? &shared_->comm : nullptr,
                                    tp2_ ? peer_.stream : nullptr, tp2_ ? &peer_.vc : nullptr);
#else
            shared_->prompt->rebind(vc_, dspark_, stream_);
#endif
            return shared_->prompt->read(r, hist_);
        }
        std::string err;
        for (int t0 = 0; t0 < r.n_tokens; t0 += kMaxRows) {
            if (r.stop && r.stop()) break;
            const int n = std::min(kMaxRows, r.n_tokens - t0);
            if (!forward(r.tokens + t0, nullptr, n, r.pos + t0, 0, 0, 0, err)) return {model::Status::Error, "inkling2: " + err};
            for (int i = 0; i < n; ++i) hist_.push_back(r.tokens[t0 + i]);
            if (r.progress && ((t0 / kMaxRows) % 64 == 63 || t0 + n == r.n_tokens)) {
                cudaStreamSynchronize(stream_);
#if defined(BASALT_HIP)
                if (tp2_) {
                    cudaSetDevice(dev1_);
                    cudaStreamSynchronize(peer_.stream);
                    cudaSetDevice(dev0_);
                }
#endif
                r.progress(t0 + n);
            }
        }
        const cudaError_t e0 = cudaStreamSynchronize(stream_);
        cudaError_t e1 = cudaSuccess;
#if defined(BASALT_HIP)
        if (tp2_) {
            cudaSetDevice(dev1_);
            e1 = cudaStreamSynchronize(peer_.stream);
            cudaSetDevice(dev0_);
        }
#endif
        if (e0 != cudaSuccess || e1 != cudaSuccess) return {model::Status::Error, "inkling2: the prompt failed"};
        return {};
    }

    // ---- [vision] images (vision.hpp, vision_encoder.hpp): a picture's rows stand in for its pad tokens' embeddings, taken
    // as they are (no embedding norm); the history holds the pad token at their positions.
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) override {
        ImageEncoder& enc = m_.encoder();
        if (!enc.staged()) return {model::Status::NotImplemented, "inkling2: started without --vision"};
        std::string err;
        if (!enc.encode(data, bytes, rows, n_rows, grid, err)) return {model::Status::Error, "inkling2: " + err};
        if (n_rows <= 0 || rows.size() != (size_t) n_rows * (size_t) g_.n_embd)
            return {model::Status::Error, "inkling2: the projector's rows are not the model's width"};
        return {};
    }
    void images_done() override { m_.encoder().release(); }
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid) override {
        if (pos + n_rows > m_.context()) return {model::Status::Refused, "inkling2: the picture runs past the context"};
        if (model::Result kr = kv_back(pos + n_rows); !kr.ok()) return kr;
        hist_.resize((size_t) pos);
        if (shared_ && shared_->prompt && n_rows > 16) {
            std::lock_guard<std::mutex> lk(shared_->mu);
            struct TapGuard {
                DsparkHook& ds;
                float* tap;
                int rows;
                ~TapGuard() { ds.use_tap(tap, rows); }
            } tap_guard{dspark_, own_tap_, own_tap_rows_};
            if (shared_->tap) dspark_.use_tap(shared_->tap, shared_->tap_rows);
#if defined(BASALT_HIP)
            shared_->prompt->rebind(vc_, dspark_, stream_, tp2_ ? &shared_->comm : nullptr,
                                    tp2_ ? peer_.stream : nullptr, tp2_ ? &peer_.vc : nullptr);
#else
            shared_->prompt->rebind(vc_, dspark_, stream_);
#endif
            return shared_->prompt->read_rows(rows, n_rows, pos, g_.image_token, hist_);
        }
        std::string err;
        for (int at = 0; at < n_rows; at += kMaxRows) {
            const int n = std::min(kMaxRows, n_rows - at);
            if (!forward(nullptr, rows + (size_t) at * g_.n_embd, n, pos + at, 0, 0, 0, err)) return {model::Status::Error, "inkling2: " + err};
            for (int i = 0; i < n; ++i) hist_.push_back(g_.image_token);
        }
        const cudaError_t e0 = cudaStreamSynchronize(stream_);
        cudaError_t e1 = cudaSuccess;
#if defined(BASALT_HIP)
        if (tp2_) {
            cudaSetDevice(dev1_);
            e1 = cudaStreamSynchronize(peer_.stream);
            cudaSetDevice(dev0_);
        }
#endif
        if (e0 != cudaSuccess || e1 != cudaSuccess) return {model::Status::Error, "inkling2: the image rows failed"};
        return {};
    }

    model::Result set_logit_bias(const float* bias) override {
        bias_on_ = bias != nullptr;
        if (!bias_on_) return {};
        std::string e;
        if (!device_bias(d_bias_, bias, e)) return {model::Status::Error, "inkling2: " + e};
        return {};
    }

    bool recompute_full_head_if_pruned(std::string& err) {
        if (!head_pruned_ || head_rows_ <= 0) return true;
#if defined(BASALT_HIP)
        const int E = g_.n_embd;
        if (tp2_) {
            cudaSetDevice(dev0_);
            if (opt_tp2_head_fuse_scatter_) {
                if (opt_soa_head_ && m_.head_q8_soa() != nullptr) {
                    q8_soa_head_scatter_decode_hip(m_.head_q8_soa(), head_xq_, logits_, E, (int) m_.head_v0(),
                                                   head_rows_, g_.logit_softcap, g_.n_vocab, 0, stream_);
                } else {
                    q8_0_mmvq_softcap_scatter_chunked(m_.head(), head_xq_, logits_, E, (int) m_.head_v0(),
                                                      head_rows_, g_.logit_softcap, g_.n_vocab, 0, stream_);
                }
            } else {
                q8_0_mmvq_chunked(m_.head(), head_xq_, logits_p0_, E, (int) m_.head_v0(), head_rows_, stream_);
                comm().head_store_rank0(logits_p0_, logits_, head_rows_, (int) m_.head_v0(), g_.n_vocab, g_.logit_softcap,
                                       stream_);
            }
            cudaSetDevice(dev1_);
            if (opt_tp2_head_fuse_scatter_) {
                if (opt_soa_head_ && m_.head_peer_q8_soa() != nullptr) {
                    q8_soa_head_scatter_decode_hip(m_.head_peer_q8_soa(), peer_.head_xq, logits_, E, (int) m_.head_v1(),
                                                   head_rows_, g_.logit_softcap, g_.n_vocab, (int) m_.head_v0(),
                                                   peer_.stream);
                } else {
                    q8_0_mmvq_softcap_scatter_chunked(m_.head_peer(), peer_.head_xq, logits_, E,
                                                      (int) m_.head_v1(), head_rows_, g_.logit_softcap, g_.n_vocab,
                                                      (int) m_.head_v0(), peer_.stream);
                }
                comm().head_signal_rank1(logits_, head_rows_, (int) m_.head_v0(), (int) m_.head_v1(), g_.n_vocab,
                                        peer_.stream);
            } else {
                q8_0_mmvq_chunked(m_.head_peer(), peer_.head_xq, peer_.logits_p1, E, (int) m_.head_v1(), head_rows_,
                                  peer_.stream);
                comm().head_push_rank1(peer_.logits_p1, logits_, head_rows_, (int) m_.head_v0(), (int) m_.head_v1(),
                                      g_.n_vocab, g_.logit_softcap, peer_.stream);
            }
            cudaSetDevice(dev0_);
            comm().head_wait_rank0(stream_);
        } else {
            if (opt_soa_head_ && m_.head_q8_soa() != nullptr) {
                q8_soa_head_scatter_decode_hip(m_.head_q8_soa(), head_xq_, logits_, E, g_.n_vocab, head_rows_,
                                               g_.logit_softcap, g_.n_vocab, 0, stream_);
            } else {
                q8_0_mmvq_softcap_scatter_chunked(m_.head(), head_xq_, logits_, E, g_.n_vocab, head_rows_,
                                                  g_.logit_softcap, g_.n_vocab, 0, stream_);
            }
        }
        if (!check(err)) return false;
        const cudaError_t se0 = cudaStreamSynchronize(stream_);
        cudaError_t se1 = cudaSuccess;
        if (tp2_) {
            cudaSetDevice(dev1_);
            se1 = cudaStreamSynchronize(peer_.stream);
            cudaSetDevice(dev0_);
        }
        if (se0 != cudaSuccess || se1 != cudaSuccess) {
            err = "recomputing full head logits failed";
            return false;
        }
#else
        (void) err;
#endif
        head_pruned_ = false;
        head_mode_last_ = 0;
        batch_logits_ = nullptr;
        return true;
    }

    // a draw of one row again, with the tokens the mask bans
    model::Result resample_row(int row, const float* bias, int32_t& token) override {
        std::string e;
        if (row < 0 || row >= head_rows_) return {model::Status::Error, "inkling2: the row is not in the last window"};
        if (!recompute_full_head_if_pruned(e)) return {model::Status::Error, "inkling2: " + e};
        if (!device_bias(d_mask_, bias, e)) return {model::Status::Error, "inkling2: " + e};
        bk::SamplerParams sp = sampling_;
        sp.logit_bias = d_mask_;
        sp.counter += (uint64_t) row;
        bk::sample_tokens(active_logits() + (size_t) row * g_.n_vocab, 1, g_.n_vocab,
                          history_len_ > 0 ? d_hist_ + (size_t) row * history_len_ : nullptr, history_len_, sp, pick_ + 32, stream_);
        int32_t t = 0;
        if (cudaMemcpyAsync(&t, pick_ + 32, 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess || cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "inkling2: the masked draw failed"};
        token = t;
        return {};
    }

    model::Result draft_probs(const int32_t* query_tokens, int n, float* out_probs) override {
        if (n <= 0) return {};
        if (query_tokens == nullptr || out_probs == nullptr)
            return {model::Status::Error, "inkling2: invalid draft_probs buffer"};
        if (n > head_rows_) return {model::Status::Error, "inkling2: no logits for draft_probs"};
        if (sampling_.greedy || sampling_.temperature <= 0.0f) {
            for (int i = 0; i < n; ++i)
                out_probs[i] = (i < (int) picks_.size() && picks_[(size_t) i] == query_tokens[i]) ? 1.0f : 0.0f;
            return {};
        }
        if (head_pruned_ && (head_mode_last_ == 2 || sampling_.top_k <= 0 || sampling_.top_k > 64)) {
            std::string e;
            if (!recompute_full_head_if_pruned(e)) return {model::Status::Error, "inkling2: " + e};
        }
        int32_t* d_query = pick_ + 48;
        int32_t* d_dummy = pick_ + 64;
        if (cudaMemcpyAsync(d_query, query_tokens, (size_t) n * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return {model::Status::Error, "inkling2: uploading draft_probs tokens failed"};
        bk::sample_tokens_probe(active_logits(), n, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sampling_,
                                d_dummy, d_query, n, d_qprob_, stream_);
        if (cudaMemcpyAsync(out_probs, d_qprob_, (size_t) n * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "inkling2: reading draft_probs failed"};
        return {};
    }

    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
        if (row0 < 0 || n < 1 || row0 + n > head_rows_) return {model::Status::Error, "inkling2: the session keeps the last window's logits only"};
        if (std::string e; !recompute_full_head_if_pruned(e)) return {model::Status::Error, "inkling2: " + e};
        float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
        int32_t* d_pick = pick_ + 16;
        cudaMemcpyAsync(d_pick, picks, (size_t) n * 4, cudaMemcpyHostToDevice, stream_);
        bk::row_logprobs(active_logits() + (size_t) row0 * g_.n_vocab, n, g_.n_vocab, d_pick, top, d_out, lp_, stream_);
        if (cudaMemcpyAsync(out, d_out, (size_t) n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "inkling2: the log probabilities failed"};
        return {};
    }

    model::Result copy_logits(int row, float* out) override {
        if (row < 0 || row >= head_rows_) return {model::Status::Error, "inkling2: no logits for that row"};
        if (std::string e; !recompute_full_head_if_pruned(e)) return {model::Status::Error, "inkling2: " + e};
        if (cudaMemcpy(out, active_logits() + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "inkling2: copying the logits failed"};
        return {};
    }

    model::Result set_history(const int32_t* tokens, int64_t n) override {
        hist_.assign(tokens, tokens + n);
        return {};
    }

    // DSPARK HOOK: the drafter's windows (the anchor and up to seven drafts) and blocks
    int max_window() const override { return dspark_.on() ? std::clamp(m_.flags().spec, 1, kMaxRows) : 1; }
    bool copy_drafts() const override { return max_window() > 1; }   // prompt lookup: any window's rows verify alike
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override { return dspark_.draft_begin(anchor, pos, n, stream_); }
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override {
#if defined(BASALT_HIP)
        if (tp2_ && opt_tp2_par_launch_) {
            std::string e;
            if (!par_launch_.wait(e)) return {model::Status::Error, "inkling2: " + e};
        }
#endif
        model::Result r = dspark_.draft_end(ids, conf, max_n, n, need, stream_);
#if defined(BASALT_HIP)
        if (tp2_ && dspark_.on()) {
            cudaSetDevice(dev1_);
            const cudaError_t pe = cudaStreamSynchronize(peer_.stream);
            cudaSetDevice(dev0_);
            if (pe != cudaSuccess && r.ok()) {
                return {model::Status::Error, std::string("inkling2: the drafter peer stream failed: ") + cudaGetErrorString(pe)};
            }
        }
#endif
        return r;
    }

    // ---- conversations: the full-attention visits' cells by position (save_cells / restore_cells), the window rings and
    // the convolutions' rings by checkpoint (running_state). A window ring holds window + kMaxRows positions and a
    // convolution ring kConvRing, so a checkpoint at `pos` is intact while the session has not run more than kMaxRows
    // rows past it.
    bool tp2() const {
#if defined(BASALT_HIP)
        return tp2_;
#else
        return false;
#endif
    }
    int kv_heads() const { return tp2() ? kKvHeads / 2 : kKvHeads; }
    int heads() const { return kv_heads() * 3; }
    int out_cols() const { return heads() * kHeadDim; }
    size_t elem() const { return m_.cache_fp8() ? 1 : 2; }
    uint64_t cell_bytes() const { return (uint64_t) kv_heads() * kHeadDim * elem(); }

    bool caches_usable() const {
        if (!dspark_.usable()) return false;
        for (const auto& a : elastic_)
            if (!a->usable()) return false;
        return true;
    }

    void count_backed() {
        backed_ = m_.context();
        for (const auto& a : elastic_) backed_ = std::min(backed_, (int64_t) (a->backed() / cell_bytes()));
        if (dspark_.on()) {
            const int64_t margin = dspark_.is_dflash2() ? 0 : (int64_t) kDsBlock;
            backed_ = std::min(backed_, std::max<int64_t>(0, dspark_.backed_cells() - margin));
        }
    }

    // The KV pool: before a run reaches `positions`, the full visits' caches and the drafter's full layers back them
    // from their card's pool in steps of one VMM allocation granule. On dual-GPU TP2, GPU 0 and GPU 1 grow and trim
    // in lockstep under explicit cudaSetDevice with full rollback on failure.
    static constexpr uint64_t kElasticKeep = 512ull << 20;   // free bytes a grow leaves (the driver, the graphs)
    int64_t kv_step() const { return std::max<int64_t>(1, (int64_t) (core::vmm::granularity() / cell_bytes())); }
    int64_t kv_floor() const { return std::min<int64_t>(kv_step(), m_.context()); }

    uint64_t dspark_card_bytes(int card, uint64_t total) const {
        if (total == 0) return 0;
        if (peer_dspark_attached_) return card == 0 ? (total + 1) / 2 : total / 2;
        return card == 0 ? total : 0;
    }

    uint64_t backing_on(int card) const {
        uint64_t n = dspark_card_bytes(card, dspark_.backing_bytes());   // DSPARK HOOK
        for (size_t i = 0; i < elastic_.size(); ++i)
            if (elastic_card_[i] == card) n += elastic_[i]->backed();
        return n;
    }
    uint64_t backing_bytes() const {
        uint64_t n = 0;
        for (int c = 0; c < m_.cards(); ++c) n += backing_on(c);
        return n;
    }
    uint64_t grow_on(int card, int64_t positions, int64_t dpos) const {
        uint64_t n = dspark_card_bytes(card, dspark_.grow_bytes(positions, dpos));   // DSPARK HOOK
        for (size_t i = 0; i < elastic_.size(); ++i)
            if (elastic_card_[i] == card) n += elastic_[i]->growth(cell_bytes() * (uint64_t) positions);
        return n;
    }
    uint64_t grow_bytes(int64_t positions, int64_t dpos) const {
        uint64_t n = 0;
        for (int c = 0; c < m_.cards(); ++c) n += grow_on(c, positions, dpos);
        return n;
    }

    bool ensure_positions(int64_t positions, std::string& err) {
        if (positions <= backed_) return true;
        if (elastic_.empty()) {
            backed_ = m_.context();
            return true;
        }
        const int64_t step = kv_step();
        const int64_t target = std::min<int64_t>(m_.context(), (positions + step - 1) / step * step);
        const uint64_t bytes = cell_bytes() * (uint64_t) target;
        uint64_t taken[2] = {}, base[2] = {};
        for (int c = 0; c < m_.cards(); ++c) {
            base[c] = backing_on(c);
            taken[c] = grow_on(c, target, positions);
            if (!m_.kv_pool(c).take(taken[c])) {
                for (int k = 0; k < c; ++k) m_.kv_pool(k).give(taken[k]);
                err = "the KV pool has no room for " + std::to_string(target) + " positions in this slot (" +
                      std::to_string(m_.kv_pool(c).free() >> 20) + " MiB free, " +
                      std::to_string(taken[c] >> 20) + " MiB needed)";
                return false;
            }
        }
        struct Settle {
            Session& s;
            const uint64_t* taken;
            const uint64_t* base;
            ~Settle() {
                for (int c = 0; c < s.m_.cards(); ++c) {
                    const uint64_t now = s.backing_on(c);
                    const uint64_t got = now > base[c] ? (now - base[c]) : 0;
                    if (got < taken[c]) s.m_.kv_pool(c).give(taken[c] - got);
                }
            }
        } settle{*this, taken, base};

        if (m_.elastic()) {
            const uint64_t grow = grow_bytes(target, positions) + (64ull << 20);
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            if (free_b < grow + kElasticKeep) {
                const uint64_t freed = m_.demote(grow + kElasticKeep - free_b, stream_);
                basalt::log::info("basalt inkling2",
                                  "elastic spill: the caches grow to %lld positions; %.2f GiB of expert copies go back to RAM "
                                  "(%lld stay on the card)",
                                  (long long) target, (double) freed / (double) (1ull << 30), (long long) m_.promoted());
            }
        }
        std::vector<uint64_t> prev_backed(elastic_.size());
        for (size_t i = 0; i < elastic_.size(); ++i) prev_backed[i] = elastic_[i]->backed();
        auto rollback_elastic = [&](size_t count) {
            for (size_t j = 0; j < count; ++j) {
                cudaSetDevice(m_.card_device(elastic_card_[j]));
                elastic_[j]->trim(prev_backed[j]);
            }
            cudaSetDevice(dev0_);
        };
        for (size_t i = 0; i < elastic_.size(); ++i) {
            cudaSetDevice(m_.card_device(elastic_card_[i]));
            if (!elastic_[i]->ensure(bytes, 0, err)) {
                rollback_elastic(i);
                err = "the caches cannot grow to " + std::to_string(target) + " positions: " + err;
                return false;
            }
        }
        cudaSetDevice(dev0_);
        if (!dspark_.ensure(target, positions, err)) {   // DSPARK HOOK
            rollback_elastic(elastic_.size());
            err = "the caches cannot grow to " + std::to_string(target) + " positions: " + err;
            return false;
        }
        count_backed();
        if (positions <= backed_) return true;
        err = "the caches do not back the requested positions";
        return false;
    }

    bool trim_to(int64_t keep) {
        if (!m_.flags().kv_pool) return caches_usable();   // --kv-pool off: a slot keeps its whole context
        uint64_t base[2] = {backing_on(0), m_.cards() > 1 ? backing_on(1) : 0};
        const int64_t backed_keep = std::max(keep, kv_floor());
        for (size_t i = 0; i < elastic_.size(); ++i) {
            cudaSetDevice(m_.card_device(elastic_card_[i]));
            elastic_[i]->trim(cell_bytes() * (uint64_t) backed_keep);
        }
        cudaSetDevice(dev0_);
        dspark_.trim(keep);
        for (int c = 0; c < m_.cards(); ++c) {
            const uint64_t now = backing_on(c);
            if (now < base[c]) m_.kv_pool(c).give(base[c] - now);
        }
        count_backed();
        if ((int64_t) hist_.size() > keep) hist_.resize((size_t) keep);
        return caches_usable();
    }

    // A conversation starts over (a prompt at position 0): the caches give back the cells past what it needs (never below
    // the base), and the RAM experts come back to the card while it has room.
    void restart_positions(int64_t positions) {
        if (elastic_.empty()) return;
        const int64_t keep = std::max<int64_t>(kv_floor(), (positions + kv_step() - 1) / kv_step() * kv_step());
        if (keep < backed_) {
            cudaSetDevice(dev0_);
            cudaStreamSynchronize(stream_);
#if defined(BASALT_HIP)
            if (tp2_) {
                cudaSetDevice(dev1_);
                cudaStreamSynchronize(peer_.stream);
                cudaSetDevice(dev0_);
            }
#endif
            trim_to(keep);
        }
        if (m_.promoted() < m_.spill().spilled) {
            cudaStreamSynchronize(stream_);
            m_.promote(kElasticKeep + (uint64_t) elastic_.size() * cell_bytes() * (uint64_t) std::max<int64_t>(0, keep - backed_));
        }
    }
    size_t kv_bytes_of(const VisitCache& c) const { return (size_t) kv_heads() * (size_t) c.cap * kHeadDim * elem(); }
    size_t conv_ring_bytes() const { return (size_t) kConvRing * (2 * (size_t) kv_heads() * kHeadDim + 2 * (size_t) g_.n_embd) * 4; }

    size_t running_bytes() const override {
        size_t n = 0;
        for (const VisitCache& c : vc_) n += (c.ring ? 2 * kv_bytes_of(c) : 0) + conv_ring_bytes();
#if defined(BASALT_HIP)
        if (tp2_)
            for (const VisitCache& c : peer_.vc) n += (c.ring ? 2 * kv_bytes_of(c) : 0) + conv_ring_bytes();
#endif
        return n + dspark_.running_bytes();   // DSPARK HOOK
    }

    model::Result running_state(int64_t pos, bool save, core::RunningState& st) override {
        if (save && (int64_t) hist_.size() - pos > kMaxRows)
            return {model::Status::Error, "inkling2: the rings have moved on more than " + std::to_string(kMaxRows) + " positions past the checkpoint"};
        if (save && pos > (int64_t) hist_.size()) return {model::Status::Error, "inkling2: a checkpoint past the session's position"};
        st.head.clear();
        st.regions.clear();
        st.peer_regions.clear();
        const size_t kv_ring = (size_t) kConvRing * (size_t) kv_heads() * kHeadDim * 4, e_ring = (size_t) kConvRing * g_.n_embd * 4;
        for (VisitCache& c : vc_) {
            if (c.ring) {
                st.regions.push_back({c.k, kv_bytes_of(c)});
                st.regions.push_back({c.v, kv_bytes_of(c)});
            }
            st.regions.push_back({c.k_ring, kv_ring});
            st.regions.push_back({c.v_ring, kv_ring});
            st.regions.push_back({c.a_ring, e_ring});
            st.regions.push_back({c.m_ring, e_ring});
        }
#if defined(BASALT_HIP)
        if (tp2_) {
            for (VisitCache& c : peer_.vc) {
                if (c.ring) {
                    st.peer_regions.push_back({c.k, kv_bytes_of(c)});
                    st.peer_regions.push_back({c.v, kv_bytes_of(c)});
                }
                st.peer_regions.push_back({c.k_ring, kv_ring});
                st.peer_regions.push_back({c.v_ring, kv_ring});
                st.peer_regions.push_back({c.a_ring, e_ring});
                st.peer_regions.push_back({c.m_ring, e_ring});
            }
            st.peer_stream = peer_.stream;
            st.peer_device = dev1_;
        }
#endif
        dspark_.running_state(pos, save, st);   // DSPARK HOOK
        st.stream = stream_;
        return {};
    }

    model::Result running_restored(int64_t pos, const uint8_t* head) override {
        if (!dspark_.running_restored(pos, head))
            return {model::Status::Error, "inkling2: restoring the drafter's state failed"};
        if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
        return {};
    }

    int cell_format() const { return m_.cache_fp8() ? 1 : 3; }   // 3: fp16 rows, 1: unit-scale E4M3

    size_t cells_bytes(int64_t positions) const override {
        size_t n = 0;
        for (const VisitCache& c : vc_)
            if (!c.ring) n += 2 * (size_t) positions * kKvHeads * kHeadDim * elem();
        return n + dspark_.cells_bytes(positions);   // DSPARK HOOK
    }

    // A full-attention visit's cache is cell-major ([cell][head][dim]): its first `positions` cells are one run.
    bool ensure_kv_staging() {
        if (!kv_staging_) kv_staging_ = kv_xfer_staging_create();
#if defined(BASALT_HIP)
        return kv_staging_->ensure(tp2_, dev0_, tp2_ ? dev1_ : -1);
#else
        return kv_staging_->ensure(false, dev0_, -1);
#endif
    }

    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override {
        if (positions < 0) return {model::Status::Error, "inkling2: negative positions"};
        if (positions > m_.context()) return {model::Status::Error, "inkling2: positions past the context"};
        cudaStreamSynchronize(stream_);
#if defined(BASALT_HIP)
        if (tp2_) {
            cudaSetDevice(dev1_);
            cudaStreamSynchronize(peer_.stream);
            cudaSetDevice(dev0_);
        }
#endif
        kv.clear();
        const size_t full_cell = (size_t) kKvHeads * kHeadDim * elem();
        const size_t run = (size_t) positions * full_cell;
        size_t n_full = 0;
        for (const VisitCache& c : vc_) n_full += !c.ring;
        kv.reserve(n_full + 2);

        std::vector<const void*> d0_ptrs, d1_ptrs;
        std::vector<core::ConversationBuffer*> dst_bufs;
        d0_ptrs.reserve(n_full * 2);
        dst_bufs.reserve(n_full * 2);
#if defined(BASALT_HIP)
        if (tp2_) d1_ptrs.reserve(n_full * 2);
#endif
        for (size_t vi = 0; vi < vc_.size(); ++vi) {
            const VisitCache& c0 = vc_[vi];
            if (c0.ring) continue;
            core::ConversationKv k;
            k.format = cell_format();
            k.page_size = 1;
            k.cells = positions;
            k.heads = kKvHeads;
            k.head_dim = kHeadDim;
            k.k.resize_for_overwrite(run);
            k.v.resize_for_overwrite(run);
            kv.push_back(std::move(k));
            core::ConversationKv& out_k = kv.back();
            d0_ptrs.push_back(c0.k);
            d0_ptrs.push_back(c0.v);
#if defined(BASALT_HIP)
            if (tp2_) {
                d1_ptrs.push_back(peer_.vc[vi].k);
                d1_ptrs.push_back(peer_.vc[vi].v);
            }
#endif
            dst_bufs.push_back(&out_k.k);
            dst_bufs.push_back(&out_k.v);
        }

        bool ok = true;
#if defined(BASALT_HIP)
        if (tp2_) {
            const size_t half_cell = (size_t) (kKvHeads / 2) * kHeadDim * elem();
            if (opt_tp2_fast_kv_xfer_ && ensure_kv_staging()) {
                ok = kv_xfer_save_tp2_fast(kv_staging_, dev0_, dev1_, stream_, peer_.stream,
                                           d0_ptrs.data(), d1_ptrs.data(), dst_bufs.data(), dst_bufs.size(),
                                           positions, half_cell);
            } else {
                ok = kv_xfer_save_tp2_legacy(dev0_, dev1_, d0_ptrs.data(), d1_ptrs.data(), dst_bufs.data(),
                                             dst_bufs.size(), positions, half_cell);
            }
        } else
#endif
        if (opt_tp2_fast_kv_xfer_ && ensure_kv_staging()) {
            ok = kv_xfer_save_1gpu_fast(kv_staging_, dev0_, stream_, d0_ptrs.data(), dst_bufs.data(),
                                        dst_bufs.size(), positions, full_cell);
        } else {
            for (size_t b = 0; b < dst_bufs.size() && ok; ++b) {
                const void* dev = d0_ptrs[b];
                ok = dst_bufs[b]->visit(0, dst_bufs[b]->size(), [&](uint8_t* p, size_t n, size_t at) {
                    return cudaMemcpy(p, (const uint8_t*) dev + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
                });
            }
        }
        if (!ok) return {model::Status::Error, "inkling2: reading a cache back failed"};
        if (!dspark_.save_cells(kv, positions, stream_))
            return {model::Status::Error, "inkling2: reading the drafter's cache back failed"};   // DSPARK HOOK
        return {};
    }

    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override {
        if (positions < 0) return {model::Status::Error, "inkling2: negative positions"};
        if (positions > m_.context()) return {model::Status::Error, "inkling2: positions past the context"};
        if (std::string e; !ensure_positions(positions, e)) return {model::Status::Refused, "inkling2: " + e};
        cudaStreamSynchronize(stream_);
#if defined(BASALT_HIP)
        if (tp2_) {
            cudaSetDevice(dev1_);
            cudaStreamSynchronize(peer_.stream);
            cudaSetDevice(dev0_);
        }
#endif
        const size_t full_cell = (size_t) kKvHeads * kHeadDim * elem();
        const size_t run = (size_t) positions * full_cell;
        size_t i = 0;
        std::vector<void*> d0_ptrs, d1_ptrs;
        std::vector<const core::ConversationBuffer*> src_bufs;
        for (size_t vi = 0; vi < vc_.size(); ++vi) {
            VisitCache& c0 = vc_[vi];
            if (c0.ring) continue;
            if (i >= kv.size() || kv[i].format != cell_format() || kv[i].cells != positions || kv[i].heads != kKvHeads ||
                kv[i].k.size() < run || kv[i].v.size() < run)
                return {model::Status::Error, "inkling2: a parked conversation has other caches"};
            d0_ptrs.push_back(c0.k);
            d0_ptrs.push_back(c0.v);
#if defined(BASALT_HIP)
            if (tp2_) {
                d1_ptrs.push_back(peer_.vc[vi].k);
                d1_ptrs.push_back(peer_.vc[vi].v);
            }
#endif
            src_bufs.push_back(&kv[i].k);
            src_bufs.push_back(&kv[i].v);
            ++i;
        }

        bool ok = true;
#if defined(BASALT_HIP)
        if (tp2_) {
            const size_t half_cell = (size_t) (kKvHeads / 2) * kHeadDim * elem();
            if (opt_tp2_fast_kv_xfer_ && ensure_kv_staging()) {
                ok = kv_xfer_restore_tp2_fast(kv_staging_, dev0_, dev1_, stream_, peer_.stream,
                                              d0_ptrs.data(), d1_ptrs.data(), src_bufs.data(), src_bufs.size(),
                                              positions, half_cell);
            } else {
                ok = kv_xfer_restore_tp2_legacy(dev0_, dev1_, d0_ptrs.data(), d1_ptrs.data(), src_bufs.data(),
                                                src_bufs.size(), positions, half_cell);
            }
        } else
#endif
        if (opt_tp2_fast_kv_xfer_ && ensure_kv_staging()) {
            ok = kv_xfer_restore_1gpu_fast(kv_staging_, dev0_, stream_, d0_ptrs.data(), src_bufs.data(),
                                           src_bufs.size(), positions, full_cell);
        } else {
            for (size_t b = 0; b < src_bufs.size() && ok; ++b) {
                void* dev = d0_ptrs[b];
                ok = src_bufs[b]->visit(0, run, [&](const uint8_t* p, size_t n, size_t at) {
                    return cudaMemcpy((uint8_t*) dev + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
                });
            }
        }
        if (!ok) return {model::Status::Error, "inkling2: writing a cache back failed"};
        if (dspark_.on() && !dspark_.restore_cells(kv, i, positions, stream_))   // DSPARK HOOK
            return {model::Status::Error, "inkling2: a parked conversation has no drafter cells"};
        return {};
    }

    int64_t kv_bytes() const override {
        int64_t n = (int64_t) backing_bytes();
        for (const VisitCache& c : vc_)
            if (c.ring) n += 2 * (int64_t) kv_bytes_of(c);
#if defined(BASALT_HIP)
        if (tp2_)
            for (const VisitCache& c : peer_.vc)
                if (c.ring) n += 2 * (int64_t) kv_bytes_of(c);
#endif
        return n;
    }

    // ---- the KV pool (model/adapter.hpp)
    model::Result kv_back(int64_t positions) override {
        if (positions > m_.context()) return {model::Status::Refused, "inkling2: positions past the context"};
        if (std::string e; !ensure_positions(positions, e)) return {model::Status::Refused, "inkling2: " + e};
        return {};
    }
    void kv_trim(int64_t positions) override {
        if (positions < backed_) {
            const int64_t step = kv_step();
            trim_to(std::max<int64_t>(kv_floor(), (positions + step - 1) / step * step));
        }
    }
    std::string kv_pool_line() const override {
        char line[256];
        const core::KvPool& p0 = m_.kv_pool(0);
#if defined(BASALT_HIP)
        if (tp2_) {
            const core::KvPool& p1 = m_.kv_pool(1);
            std::snprintf(line, sizeof line,
                          "KV pool gpu0 %.0f/%.0f MiB free, gpu1 %.0f/%.0f MiB free; slot backs %lld pos (%.0f MiB)",
                          (double) p0.free() / 1048576.0, (double) p0.budget() / 1048576.0,
                          (double) p1.free() / 1048576.0, (double) p1.budget() / 1048576.0,
                          (long long) backed_, (double) backing_bytes() / 1048576.0);
            return line;
        }
#endif
        std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %lld positions (%.0f MiB)",
                      (double) p0.free() / 1048576.0, (double) p0.budget() / 1048576.0, (long long) backed_,
                      (double) backing_bytes() / 1048576.0);
        return line;
    }

    // ---- the console's experts: a lookup is a hit when its expert is on a GPU (the main card or the peer). With every
    // expert resident that is each window's rows times the experts a row takes at each of its visits; with a spill the
    // card's running counts say which experts the lookups went to, and those whose experts are in RAM are no hits
    ExpertCounts expert_counts() const override {
        if (!m_.spill().any() || !ex_tally_) return {lookups_, lookups_, 0, 0};
        std::vector<uint32_t> t((size_t) expert_pairs());
        if (cudaMemcpyAsync(t.data(), ex_tally_, t.size() * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return {lookups_, lookups_, 0, 0};
        const CardShare sh = card_share(
            t, g_.n_expert, [&](int l, int e) { return m_.on_card(l, e); },
#if defined(BASALT_HIP)
            [&](int, int e) { return m_.tp2() && m_.tp2_expert_owner(e) == 1; }
#else
            [](int, int) { return false; }
#endif
        );
        return {(int64_t) sh.card, (int64_t) sh.all, 0, 0};
    }
    std::vector<CardExperts> experts_by_card() const override {
#if defined(BASALT_HIP)
        if (tp2_) {
            const int n0 = m_.tp2_replicated_experts() ? g_.n_expert : m_.tp2_n0_experts();
            const int n1 = m_.tp2_replicated_experts() ? g_.n_expert : m_.tp2_n1_experts();
            const int64_t total0 = (int64_t) g_.n_layers * n0;
            const int64_t total1 = (int64_t) g_.n_layers * n1;
            uint64_t b0 = 0, b1 = 0;
            for (int l = 0; l < g_.n_layers; ++l) {
                b0 += (uint64_t) n0 * m_.layer(l).expert_stride;
                b1 += (uint64_t) n1 * m_.peer_layer(l).expert_stride;
            }
            return {{m_.device(), total0, b0}, {m_.peer_device(), total1, b1}};
        }
#endif
        uint64_t bytes = 0;
        for (int l = 0; l < g_.n_layers; ++l) bytes += (uint64_t) (g_.n_expert - m_.layer(l).n_spill) * m_.layer(l).expert_stride;
        return {{m_.device(), expert_pairs() - m_.spill().spilled, bytes}};
    }
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        if (!ex_tally_) return false;
        const size_t n = (size_t) expert_pairs();
        tally_h_.resize(n);
#if defined(BASALT_HIP)
        if (tp2_ && cudaSetDevice(dev0_) != cudaSuccess) return false;
#endif
        if (cudaMemcpyAsync(tally_h_.data(), ex_tally_, n * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return false;
#if defined(BASALT_HIP)
        if (tp2_ && peer_.ex_tally) {
            peer_tally_h_.resize(n);
            const bool peer_ok =
                cudaSetDevice(dev1_) == cudaSuccess &&
                cudaMemcpyAsync(peer_tally_h_.data(), peer_.ex_tally, n * 4, cudaMemcpyDeviceToHost, peer_.stream) ==
                    cudaSuccess &&
                cudaStreamSynchronize(peer_.stream) == cudaSuccess;
            const bool restore_ok = (cudaSetDevice(dev0_) == cudaSuccess);
            if (!peer_ok || !restore_ok) return false;
            for (size_t i = 0; i < n; ++i) tally_h_[i] += peer_tally_h_[i];
        }
#endif
        map_.take(tally_h_, total, homes, routed);
        return true;
    }
    std::string info_words() const override {
        const std::string n = std::to_string(expert_pairs() - m_.spill().spilled);
        uint64_t ram = 0;
        for (int l = 0; l < g_.n_layers; ++l) ram += (uint64_t) m_.layer(l).n_spill * m_.layer(l).expert_stride;
        return "expert_slots=" + n + " expert_slots_primary=" + n + " ram_experts_mib=" + std::to_string(ram >> 20) +
               (m_.cache_fp8() ? " kv=fp8 " : " kv=fp16 ") + (tp2() ? "tp2=1 " : "") + program::spill_words({0, expert_pairs(), 0});
    }

private:
    int64_t expert_pairs() const { return (int64_t) g_.n_layers * g_.n_expert; }

    void* alloc(size_t bytes, bool& ok) {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        bufs_.push_back(p);
        return p;
    }

    // Layer `l` (visit `v`) over `rows` rows: `hid` its input, `blocks` the finished blocks before it, `msgs` (or null)
    // the previous pass's messages [kStreams][rows][E]; `full_keys` bounds a full-attention visit's keys. Writes its
    // output to `out` (not `hid`), and to `tap` too when set.
    void run_layer(const Visit& v, const float* hid, const float* const* blocks, int n_blocks, const float* msgs, int rows,
                   int64_t full_keys, float* out, float* tap, bool skip_in_mix = false,
                   const MixNorm* next_mn = nullptr, int next_n_out = 0) {
        const int l = v.layer;
        const LayerWeights& w = m_.layer(l);
        const bool full = !g_.swa[(size_t) l];
        const int E = g_.n_embd;
        const size_t RE = (size_t) rows * E;
        VisitCache& c = vc_[(size_t) v.slot];
        const float* norms[3] = {full ? w.q_norm : w.attn_norm, full ? w.k_norm : w.attn_norm, full ? w.v_norm : w.attn_norm};
        const int n_in = full ? 3 : 1;   // the attention's distinct inputs before the controllers
#if defined(BASALT_HIP)
        const bool can_fp8_geom = (E == kWidth && rows >= 1 && rows <= kDecodeRows);
        const bool can_soa_geom = can_fp8_geom && rows <= opt_soa_dense_max_t_;
        const bool use_fp8_qkv = can_fp8_geom && opt_fp8_qkv() && w.proj_fp8 && w.proj_fp8_scale;
        const bool use_soa_qkv = can_soa_geom && !use_fp8_qkv && opt_soa_dense_ && w.proj_q8_soa != nullptr;
        const bool use_fp8_out = can_fp8_geom && opt_fp8_out() && w.out_fp8 && w.out_fp8_scale;
        const bool use_soa_out = can_soa_geom && !use_fp8_out && opt_soa_dense_ && w.out_q8_soa != nullptr;
        const bool use_fp8_moe = can_fp8_geom && opt_fp8_moe_ && g_.n_ff_exp == 1152 && w.experts_fp8 && w.blob_table_fp8;
        const bool fuse_qkv_prep = (use_fp8_qkv && opt_fp8_qkv_prep_ && prep_scr_ != nullptr) ||
                                   (use_soa_qkv && opt_soa_qkv_prep_ && prep_scr_ != nullptr);
#else
        const bool use_fp8_qkv = false, use_soa_qkv = false, use_fp8_out = false, use_soa_out = false,
                   use_fp8_moe = false, fuse_qkv_prep = false;
        (void) use_soa_qkv;
        (void) use_soa_out;
        (void) fuse_qkv_prep;
        (void) skip_in_mix;
        (void) next_mn;
        (void) next_n_out;
#endif
        // the attention's inputs: the mixes (layer 0's input as it is), normed into q8_1; in the loop's later passes each
        // first takes its message through its controller
        MixNorm mn;
        for (int i = 0; i < n_blocks; ++i) mn.st.s[mn.st.n++] = blocks[i];
        mn.st.s[mn.st.n++] = hid;
        mn.queries = w.attn_query;
        mn.eps = g_.rms_eps;
#if !defined(BASALT_HIP)
        mn.kv_pos = pos_d_;   // the attention's older cells into L2 while this mix and the projections run
        mn.kv_k = c.k;
        mn.kv_v = c.v;
        mn.kv_cap = c.cap;
        mn.kv_window = c.ring ? g_.window : 0;
        mn.kv_cell = (int) cell_bytes();
        mn.ring_k = c.k_ring;
        mn.ring_v = c.v_ring;
        mn.ring_a = c.a_ring;
#endif
        if (!msgs) {
            if (!skip_in_mix) {
                for (int j = 0; j < n_in; ++j) {
                    mn.norm[j] = norms[j];
                    mn.q8[j] = use_fp8_qkv ? nullptr : xq_[j];
#if defined(BASALT_HIP)
                    if (use_fp8_qkv) mn.norm_out_arr[j] = nrm_qkv_[j];
#endif
                }
                mix_norm(mn, n_in, rows, stream_);
            }
        } else {
            mn.mix_out = mix_;
            mn.out_stride = (int64_t) RE;
            mix_norm(mn, n_in, rows, stream_);
            CtrlArgs ca;
            for (int s = 0; s < 3; ++s) {
                ca.dest[s] = mix_ + (full ? s : 0) * RE;
                ca.msg[s] = msgs + s * RE;
                ca.down[s] = w.ctrl_down[s];
                ca.up[s] = w.ctrl_gf[s];
                ca.norm[s] = norms[s];
                ca.q8[s] = use_fp8_qkv ? nullptr : xq_[s];
#if defined(BASALT_HIP)
                if (use_fp8_qkv) ca.norm_out_arr[s] = nrm_qkv_[s];
#endif
            }
            ca.scratch = ctrl_scr_;
            ca.rank = g_.gate_rank;
            ca.eps = g_.rms_eps;
            ca.fuse_mix = false;
            controllers(ca, 3, rows, stream_);
        }
        // the projections: one product over every row of the fused matrix when the three inputs are one
        AttnPrep ap;
        float* yk = (!full && !msgs) ? (y_ + kProjQ) : (y_ + (size_t) rows * kProjQ);
        float* yv = (!full && !msgs) ? (y_ + kProjQ + kProjKV) : (yk + (size_t) rows * kProjKV);
        ap.yq = y_;
        ap.yk = yk;
        ap.yv = yv;
        ap.ldq = (!full && !msgs) ? kProj : kProjQ;
        ap.ldk = ap.ldv = (!full && !msgs) ? kProj : kProjKV;
        ap.pos = pos_d_;
        ap.full = full;
        ap.k_conv = w.k_conv;
        ap.v_conv = w.v_conv;
        ap.q_scale = w.q_clip;
        ap.r_scale = w.r_clip;
        ap.qk_clip = g_.qk_clip;
        ap.rel_clip = g_.rel_clip;
        ap.eps = g_.rms_eps;
        ap.log_floor = g_.log_floor;
        ap.log_alpha = g_.log_alpha;
        ap.k_ring = c.k_ring;
        ap.v_ring = c.v_ring;
        ap.k_cache = c.k;
        ap.v_cache = c.v;
        ap.cap = c.cap;
        ap.fp8 = m_.cache_fp8();
        ap.q = q_;
        ap.r = r_;
        ap.sink = sink_;
#if defined(BASALT_HIP)
        if (use_fp8_qkv) {
            const bool seg_inputs = full || (msgs != nullptr);
            fp8_qkv_prep_decode_hip(w.proj_fp8, w.proj_fp8_scale,
                                    nrm_qkv_[0], seg_inputs ? nrm_qkv_[1] : nrm_qkv_[0],
                                    seg_inputs ? nrm_qkv_[2] : nrm_qkv_[0],
                                    seg_inputs, ap, rows, fuse_qkv_prep, prep_scr_, stream_);
        } else if (use_soa_qkv) {
            const bool seg_inputs = full || (msgs != nullptr);
            q8_soa_qkv_prep_decode_hip(w.proj_q8_soa,
                                       xq_[0], seg_inputs ? xq_[1] : xq_[0], seg_inputs ? xq_[2] : xq_[0],
                                       seg_inputs, ap, rows, fuse_qkv_prep, prep_scr_, stream_);
        } else
#endif
        if (!full && !msgs) {
            q8_0_mmvq_chunked(w.proj, xq_[0], y_, E, kProj, rows, stream_);
        } else {
            // the three products in one launch, each row range with its own input (the same bits as three calls)
            bk::Q80Segments sg;
            sg.n = 3;
            sg.row0[0] = 0, sg.row0[1] = kRowK, sg.row0[2] = kRowV;
            sg.n_out[0] = kProjQ, sg.n_out[1] = sg.n_out[2] = kProjKV;
            sg.x[0] = xq_[0], sg.x[1] = xq_[1], sg.x[2] = xq_[2];
            sg.y[0] = y_, sg.y[1] = yk, sg.y[2] = yv;
            q8_0_mmvq_segments_chunked(w.proj, sg, E, rows, stream_);
        }
        // a window of up to kGuessRows rows: the experts guessed for this visit beside the visit before's router (each row's
        // kGuessExperts / rows best) into L2 on the other side stream, while the attention and the glue before the experts
        // run (it starts once the projections are done)
        const int vi = (int) (&v - g_.visits.data());
#if defined(BASALT_HIP)
        const bool guess = false;
#else
        const bool guess = rows <= kGuessRows;
        if (guess && vi > 0) {
            const bk::NativeExpertLayout Lx = bk::native_expert_layout(w.gu_type, w.d_type, E, g_.n_ff_exp);
            cudaEventRecord(pf_ev_, stream_);
            cudaStreamWaitEvent(pf_st_, pf_ev_, 0);
            cudaStreamWaitEvent(pf_st_, gs_ev_, 0);
            expert_prefetch(gs_ids_ + (size_t) vi * kGuessExperts, kGuessExperts / rows * rows, w.blob_table, (uint64_t) Lx.down_off & ~(uint64_t) 15,
                            pf_sink_, pf_st_);
            pf_on_ = true;
        }
#endif
        // the attention, gated by its row's gate projection and rounded for the output projection
        AttnArgs aa;
        aa.q = q_;
        aa.r = r_;
        aa.sink = sink_;
        aa.rel_table = w.rel_table;
        aa.pos = pos_d_;
        aa.k_cache = c.k;
        aa.v_cache = c.v;
        aa.cap = c.cap;
        aa.fp8 = m_.cache_fp8();
        aa.window = c.ring ? g_.window : 0;
        aa.scale = 1.0f / std::sqrt((float) kHeadDim);
        aa.gate = ap.yq + kOffGate;
        aa.gate_ld = ap.ldq;
        aa.q8 = use_fp8_out ? nullptr : xo_;
#if defined(BASALT_HIP)
        const int64_t max_keys = c.ring ? std::min<int64_t>((int64_t) g_.window, full_keys) : full_keys;
#else
        const int64_t max_keys = c.ring ? (int64_t) g_.window : full_keys;
#endif
#if defined(BASALT_HIP)
        if (fuse_qkv_prep) {
            attention_decode(aa, rows, max_keys, att_scr_, use_fp8_out ? xo_f32_ : nullptr, stream_);
        } else if (use_fp8_out) {
            decode_prepare(ap, rows, stream_);
            attention_decode(aa, rows, max_keys, att_scr_, xo_f32_, stream_);
        } else {
            attention_window(ap, aa, rows, max_keys, att_scr_, stream_);
        }
        if (use_fp8_out) {
            Fp8OutDirectPush no_push;
            fp8_out_decode_hip(w.out_fp8, w.out_fp8_scale, xo_f32_, o_, kOutRows, rows, no_push, stream_);
        } else if (use_soa_out) {
            Q8SoaOutDirectPush no_push;
            q8_soa_out_decode_hip(w.out_q8_soa, xo_, o_, kOutRows, rows, no_push, stream_);
        } else {
            q8_0_mmvq_chunked(w.out, xo_, o_, kOutRows, E, rows, stream_);
        }
#else
        attention_window(ap, aa, rows, max_keys, att_scr_, stream_);
        q8_0_mmvq_chunked(w.out, xo_, o_, kOutRows, E, rows, stream_);
#endif
#if !defined(BASALT_HIP)
        // a wider window: the experts this visit took in the window before into L2 on the side stream, while the glue
        // before the experts runs (it starts once the output projection is done)
        if (!guess) {
            const bk::NativeExpertLayout Lx = bk::native_expert_layout(w.gu_type, w.d_type, E, g_.n_ff_exp);
            cudaEventRecord(ra_ev_, stream_);
            cudaStreamWaitEvent(ra_st_, ra_ev_, 0);
            expert_read_ahead(rec_blobs_ + (size_t) vi * kAheadExperts, rec_n_ + vi, (uint64_t) Lx.down_off & ~(uint64_t) 15, ra_st_);
            ra_on_ = true;
        }
#endif
        // the attention's convolution and the residual (a block's first layer starts a new sum), then the MLP's input
        PostAttn pa;
        pa.o = o_;
        pa.pos = pos_d_;
        pa.taps = w.attn_post_conv;
        pa.ring = c.a_ring;
        pa.hid = hid;
        pa.boundary = g_.boundary(l);
        pa.resid = resid_;
        for (int i = 0; i < n_blocks; ++i) pa.blocks[pa.n_blocks++] = blocks[i];
        pa.query = w.ffn_query;
        pa.norm = w.ffn_norm;
        pa.eps = g_.rms_eps;
        pa.q8 = use_fp8_moe ? nullptr : xq_[0];
        float* nrm = guess ? nrm1_ + (size_t) vi * kGuessRows * E : nrm_;   // a visit's own rows: the next visit's guess reads them later
        pa.norm_out = nrm;
        if (msgs) pa.mix_out = mix_;
#if defined(BASALT_HIP)
        const unsigned long long* btab = use_fp8_moe ? w.blob_table_fp8 : w.blob_table;
        const bool router_geom_ok = (E == 2304 && g_.n_expert == 128 && g_.n_used <= 16 &&
                                     rows >= 1 && rows <= kDecodeRows && ex_done_ != nullptr);
        const bool fuse_ctrl_router = opt_fuse_router_ && router_geom_ok && (msgs != nullptr);
        const bool fuse_pa_router = opt_fuse_post_attn_router_ && router_geom_ok && (msgs == nullptr);
        const bool fused_router = fuse_ctrl_router || fuse_pa_router;
        RouterFuseArgs rf;
        if (fused_router) {
            rf.gate = w.router;
            rf.bias = w.router_bias;
            rf.k = g_.n_used;
            rf.weight_scale = g_.expert_scale;
            rf.blobs = btab;
            rf.rank = -1;
            rf.logits = rlog_;
            rf.ids = ids_;
            rf.rw = rw_;
            rf.ptr = ex_ptr_;
            rf.start = ex_start_;
            rf.n_groups = ex_ng_;
            rf.dst = ex_dst_;
            rf.tok = ex_tok_;
            rf.owner_mask = nullptr;
            rf.done_cnt = ex_done_;
            rf.tally = ex_tally_ + (size_t) l * g_.n_expert;
            rf.rec_blobs = nullptr;
            rf.rec_n = nullptr;
            rf.bias_pct = 100;
            rf.moe_tail_tau = opt_flash_moe_tail_tau_;
            rf.moe_tail_rank = opt_flash_moe_tail_rank_;
            rf.moe_singleton_tau = opt_flash_moe_singleton_tau_;
            set_router_gate_bf16(rf, w.router_bf16);
        }
        if (fuse_pa_router) {
            post_attn_router_hip(pa, rf, rows, stream_);
        } else {
            post_attn(pa, rows, stream_);
        }
#else
        post_attn(pa, rows, stream_);
#endif
        if (msgs) {
            CtrlArgs ca;
            ca.dest[0] = mix_;
            ca.msg[0] = msgs + 3 * RE;
            ca.down[0] = w.ctrl_down[3];
            ca.up[0] = w.ctrl_gf[3];
            ca.norm[0] = w.ffn_norm;
            ca.q8[0] = use_fp8_moe ? nullptr : xq_[0];
            ca.norm_out = nrm;
            ca.scratch = ctrl_scr_;
            ca.rank = g_.gate_rank;
            ca.eps = g_.rms_eps;
#if defined(BASALT_HIP)
            if (fuse_ctrl_router) {
                ca.router = rf;
                ca.fuse_router = true;
            }
#endif
            controllers(ca, 1, rows, stream_);
        }
        // the experts
        bk::RouterArgs ra;
        ra.n_expert = g_.n_expert;
        ra.n_embd = E;
        ra.k = g_.n_used;
        ra.weight_scale = g_.expert_scale;
        ra.gate = bk::RouterGate::Sigmoid;
#if !defined(BASALT_HIP)
        const bool guess_next = guess && vi + 1 < (int) g_.visits.size();
        if (guess_next) cudaEventRecord(ra_ev_, stream_);   // the MLP input is in
        bk::router(nrm, w.router, w.router_bias, rows, ra, rlog_, ids_, rw_, stream_);
        if (guess_next) {   // the next visit's experts: its router on this visit's MLP input, beside this visit's router
            const LayerWeights& nw = m_.layer(g_.visits[(size_t) vi + 1].layer);
            bk::RouterArgs ga = ra;
            ga.k = kGuessExperts / rows;
            cudaStreamWaitEvent(ra_st_, ra_ev_, 0);
            bk::router(nrm, nw.router, nw.router_bias, rows, ga, gs_log_, gs_ids_ + (size_t) (vi + 1) * kGuessExperts, gs_w_, ra_st_);
            cudaEventRecord(gs_ev_, ra_st_);
            ra_on_ = true;
        }
        moe_plan(ids_, rows, g_.n_used, g_.n_expert, w.blob_table, ex_ptr_, ex_start_, ex_ng_, ex_dst_, ex_tok_, stream_,
                 ex_tally_ + (size_t) l * g_.n_expert, rec_blobs_ + (size_t) vi * kAheadExperts, rec_n_ + vi);
        bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, g_.n_ff_exp);
        L.gate_softcap = g_.gate_softcap;
        L.up_softcap = g_.up_softcap;
        const int pairs = rows * g_.n_used;
        bk::native_expert_grouped(L, ex_ptr_, ex_start_, ex_ng_, ex_dst_, ex_tok_, std::min(pairs, g_.n_expert), pairs, xq_[0], ex_scr_,
                                  ex_rows_, stream_);
#else
        if (!fused_router) {
            if (E == 2304 && g_.n_expert == 128 && g_.n_used <= 16 && rows >= 1 && rows <= kDecodeRows && ex_done_) {
                launch_router_moe_plan_ep2_balanced(nrm, w.router, w.router_bias, rows, g_.n_used, g_.n_expert,
                                                    g_.expert_scale, btab, /*rank=*/-1, rlog_, ids_, rw_, ex_ptr_,
                                                    ex_start_, ex_ng_, ex_dst_, ex_tok_, /*owner_mask=*/nullptr,
                                                    ex_done_, stream_, ex_tally_ + (size_t) l * g_.n_expert, nullptr,
                                                    nullptr, opt_flash_moe_tail_tau_, opt_flash_moe_tail_rank_,
                                                    opt_flash_moe_singleton_tau_, w.router_bf16);
            } else {
                bk::router(nrm, w.router, w.router_bias, rows, ra, rlog_, ids_, rw_, stream_);
                moe_plan(ids_, rows, g_.n_used, g_.n_expert, btab, ex_ptr_, ex_start_, ex_ng_, ex_dst_, ex_tok_,
                         stream_, ex_tally_ + (size_t) l * g_.n_expert, rec_blobs_ + (size_t) vi * kAheadExperts,
                         rec_n_ + vi);
            }
        }
        const int pairs = rows * g_.n_used;
        const int grid_groups = std::min(pairs, g_.n_expert);
        if (use_fp8_moe) {
            fp8_moe_coda_decode_hip(ex_ptr_, ex_start_, ex_ng_, ex_dst_, ex_tok_, grid_groups, pairs,
                                    nrm, ex_scr_, ex_rows_, g_.gate_softcap, g_.up_softcap, stream_);
        } else if (w.nvfp4_soa_) {
            nvfp4_soa_moe_decode_hip(ex_ptr_, ex_start_, ex_ng_, ex_dst_, ex_tok_, grid_groups, pairs,
                                     xq_[0], ex_scr_, ex_rows_, g_.gate_softcap, g_.up_softcap, stream_);
        } else {
            bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, g_.n_ff_exp);
            L.gate_softcap = g_.gate_softcap;
            L.up_softcap = g_.up_softcap;
            bk::native_expert_grouped(L, ex_ptr_, ex_start_, ex_ng_, ex_dst_, ex_tok_, grid_groups, pairs, xq_[0], ex_scr_,
                                      ex_rows_, stream_);
        }
#endif
        MoeFinish mf;
        mf.rows = ex_rows_;
        mf.w = rw_;
        mf.k = g_.n_used;
        mf.pos = pos_d_;
        mf.taps = w.ffn_post_conv;
        mf.ring = c.m_ring;
        mf.resid = resid_;
        mf.out = out;
        mf.tap = tap;
#if defined(BASALT_HIP)
        if (next_mn != nullptr && next_n_out >= 1 && next_n_out <= 3) {
            moe_finish_mix_norm_hip(mf, *next_mn, next_n_out, rows, stream_);
        } else {
            moe_finish(mf, rows, stream_);
        }
#else
        moe_finish(mf, rows, stream_);
#endif
    }

    float* buf(Buf b) const { return role_[(int) b]; }

    // The forward of `rows` rows at positions pos0.. (tokens, or host embedding rows when `emb` is set, which must stay
    // as they are until the window's sync); then the head over the last `head` rows (0: none).
    bool forward(const int32_t* tokens, const float* emb, int rows, int64_t pos0, int head, int head_mode,
                 int head_top_k, std::string& err) {
        const int E = g_.n_embd;
        const size_t RE = (size_t) rows * E;
        // the tokens and positions through a ring of pinned slots: a slot is written again once its copy has run
        const int slot = (int) (stage_n_++ % kStage);
        cudaSetDevice(dev0_);
        cudaEventSynchronize(stage_ev_[slot]);
#if defined(BASALT_HIP)
        if (tp2_) {
            cudaSetDevice(dev1_);
            cudaEventSynchronize(peer_.stage_ev[slot]);
            cudaSetDevice(dev0_);
        }
#endif
        int32_t* io = io_h_ + (size_t) slot * 2 * kMaxRows;
        for (int i = 0; i < rows; ++i) {
            io[i] = tokens ? tokens[i] : 0;
            io[kMaxRows + i] = (int32_t) (pos0 + i);
        }
        cudaMemcpyAsync(io_d_, io, (size_t) 2 * kMaxRows * 4, cudaMemcpyHostToDevice, stream_);
        cudaEventRecord(stage_ev_[slot], stream_);
        const bool embed_in_graph = (emb == nullptr);
        if (emb) {
            cudaMemcpyAsync(buf(Buf::X0), emb, RE * 4, cudaMemcpyHostToDevice, stream_);
        }
#if defined(BASALT_HIP)
        if (tp2_) {
            cudaSetDevice(dev1_);
            cudaMemcpyAsync(peer_.io_d, io, (size_t) 2 * kMaxRows * 4, cudaMemcpyHostToDevice, peer_.stream);
            cudaEventRecord(peer_.stage_ev[slot], peer_.stream);
            if (emb) {
                cudaMemcpyAsync(peer_.role[(int) Buf::X0], emb, RE * 4, cudaMemcpyHostToDevice, peer_.stream);
            }
            cudaSetDevice(dev0_);
        }
#endif
        // the full-attention visits' launch bound: the window's keys rounded up to a power of two, clamped to context
#if defined(BASALT_HIP)
        int64_t full_keys = 512;
#else
        int64_t full_keys = 1024;
#endif
        while (full_keys < pos0 + rows) full_keys <<= 1;
        full_keys = std::min<int64_t>(full_keys, m_.context());
        if (!layers(rows, head, full_keys, embed_in_graph, head_mode, head_top_k, err) || !check(err)) return false;
        dspark_.note(pos0, rows);   // DSPARK HOOK: the host's record of the rows the drafter took
        return true;
    }

    struct BatchCtx {
        int rank = -1;   // -1: 1-GPU; 0/1: TP2 rank
        int dev = 0;
        cudaStream_t stream = nullptr;
        std::vector<VisitCache>* const* slot_vc = nullptr;
        float* const* role = nullptr;
        float *mix = nullptr, *msg = nullptr, *ctrl_scr = nullptr, *nrm = nullptr;
        float *y = nullptr, *q = nullptr, *r = nullptr, *sink = nullptr, *o = nullptr, *resid = nullptr, *fin = nullptr;
        void* att_scr = nullptr;
        void* const* xq = nullptr;
        void* xo = nullptr;
        float* xo_f32 = nullptr;
        float* const* nrm_qkv = nullptr;
        void* prep_scr = nullptr;
        float *rlog = nullptr, *rw = nullptr;
        int32_t* ids = nullptr;
        unsigned long long* ex_ptr = nullptr;
        int32_t *ex_start = nullptr, *ex_ng = nullptr, *ex_dst = nullptr, *ex_tok = nullptr;
        void* ex_scr = nullptr;
        float* ex_rows = nullptr;
        uint32_t* ex_owner = nullptr;
        int32_t* ex_done = nullptr;
        float* moe_part = nullptr;
        uint32_t* ex_tally = nullptr;
        int32_t* pos_d = nullptr;
    };

    bool batch_phase_a(const BatchCtx& bc, const Visit& v, const float* hid, const float* const* blocks, int n_blocks,
                       const float* msgs, int n, const int* t_of, const int* off_of, const int64_t* fk_of, int total) {
        const int l = v.layer;
#if defined(BASALT_HIP)
        const LayerWeights& w = (bc.rank == 1) ? m_.peer_layer(l) : m_.layer(l);
#else
        const LayerWeights& w = m_.layer(l);
#endif
        const bool full = !g_.swa[(size_t) l];
        const int E = g_.n_embd;
        const size_t RE = (size_t) total * E;
        const bool is_tp2 = bc.rank >= 0;
        const int kv_h = is_tp2 ? (kKvHeads / 2) : kKvHeads;
        const int nh = kv_h * 3;
        const int out_w = nh * kHeadDim;
        const int proj_q = is_tp2 ? (kProjQ / 2) : kProjQ;
        const int proj_kv = is_tp2 ? (kProjKV / 2) : kProjKV;
        const int row_k = is_tp2 ? (kRowK / 2) : kRowK;
        const int row_v = is_tp2 ? (kRowV / 2) : kRowV;
        const int proj_w = is_tp2 ? (kProj / 2) : kProj;
        const int off_gate = nh * (kHeadDim + kRel);
        const float* norms[3] = {full ? w.q_norm : w.attn_norm, full ? w.k_norm : w.attn_norm, full ? w.v_norm : w.attn_norm};
        const int n_in = full ? 3 : 1;
#if defined(BASALT_HIP)
        const bool can_fp8_geom = (E == kWidth && total >= 1 && total <= kDecodeRows);
        const bool can_soa_geom = can_fp8_geom && total <= opt_soa_dense_max_t_;
        const bool use_fp8_qkv = can_fp8_geom && opt_fp8_qkv() && w.proj_fp8 && w.proj_fp8_scale;
        const bool use_soa_qkv = can_soa_geom && !use_fp8_qkv && opt_soa_dense_ && w.proj_q8_soa != nullptr;
        const bool use_fp8_out = can_fp8_geom && opt_fp8_out() && w.out_fp8 && w.out_fp8_scale;
        const bool use_soa_out = can_soa_geom && !use_fp8_out && opt_soa_dense_ && w.out_q8_soa != nullptr;
#else
        const bool use_fp8_qkv = false, use_soa_qkv = false, use_fp8_out = false, use_soa_out = false;
        (void) use_soa_qkv;
        (void) use_soa_out;
#endif
        MixNorm mn;
        for (int i = 0; i < n_blocks; ++i) mn.st.s[mn.st.n++] = blocks[i];
        mn.st.s[mn.st.n++] = hid;
        mn.queries = w.attn_query;
        mn.eps = g_.rms_eps;
        if (!msgs) {
            for (int j = 0; j < n_in; ++j) {
                mn.norm[j] = norms[j];
                mn.q8[j] = use_fp8_qkv ? nullptr : bc.xq[j];
#if defined(BASALT_HIP)
                if (use_fp8_qkv) mn.norm_out_arr[j] = bc.nrm_qkv[j];
#endif
            }
            mix_norm(mn, n_in, total, bc.stream);
        } else {
            mn.mix_out = bc.mix;
            mn.out_stride = (int64_t) RE;
            mix_norm(mn, n_in, total, bc.stream);
            CtrlArgs ca;
            for (int s = 0; s < 3; ++s) {
                ca.dest[s] = bc.mix + (full ? s : 0) * RE;
                ca.msg[s] = msgs + s * RE;
                ca.down[s] = w.ctrl_down[s];
                ca.up[s] = w.ctrl_gf[s];
                ca.norm[s] = norms[s];
                ca.q8[s] = use_fp8_qkv ? nullptr : bc.xq[s];
#if defined(BASALT_HIP)
                if (use_fp8_qkv) ca.norm_out_arr[s] = bc.nrm_qkv[s];
#endif
            }
            ca.scratch = bc.ctrl_scr;
            ca.rank = g_.gate_rank;
            ca.eps = g_.rms_eps;
            ca.fuse_mix = false;
            controllers(ca, 3, total, bc.stream);
        }

        AttnPrep ap;
        float* yk = (!full && !msgs) ? (bc.y + proj_q) : (bc.y + (size_t) total * proj_q);
        float* yv = (!full && !msgs) ? (bc.y + proj_q + proj_kv) : (yk + (size_t) total * proj_kv);
        ap.yq = bc.y;
        ap.yk = yk;
        ap.yv = yv;
        ap.ldq = (!full && !msgs) ? proj_w : proj_q;
        ap.ldk = ap.ldv = (!full && !msgs) ? proj_w : proj_kv;
        ap.pos = bc.pos_d;
        ap.full = full;
        ap.k_conv = w.k_conv;
        ap.v_conv = w.v_conv;
        ap.q_scale = w.q_clip;
        ap.r_scale = w.r_clip;
        ap.qk_clip = g_.qk_clip;
        ap.rel_clip = g_.rel_clip;
        ap.eps = g_.rms_eps;
        ap.log_floor = g_.log_floor;
        ap.log_alpha = g_.log_alpha;
        ap.fp8 = m_.cache_fp8();
        ap.kv_heads = kv_h;

#if defined(BASALT_HIP)
        if (use_fp8_qkv) {
            const bool seg_inputs = full || (msgs != nullptr);
            fp8_qkv_prep_decode_hip(w.proj_fp8, w.proj_fp8_scale,
                                    bc.nrm_qkv[0], seg_inputs ? bc.nrm_qkv[1] : bc.nrm_qkv[0],
                                    seg_inputs ? bc.nrm_qkv[2] : bc.nrm_qkv[0],
                                    seg_inputs, ap, total, /*fuse_prep=*/false, bc.prep_scr, bc.stream);
        } else if (use_soa_qkv) {
            const bool seg_inputs = full || (msgs != nullptr);
            q8_soa_qkv_prep_decode_hip(w.proj_q8_soa,
                                       bc.xq[0], seg_inputs ? bc.xq[1] : bc.xq[0], seg_inputs ? bc.xq[2] : bc.xq[0],
                                       seg_inputs, ap, total, /*fuse_prep=*/false, bc.prep_scr, bc.stream);
        } else
#endif
        if (!full && !msgs) {
            q8_0_mmvq_chunked(w.proj, bc.xq[0], bc.y, E, proj_w, total, bc.stream);
        } else {
            bk::Q80Segments sg;
            sg.n = 3;
            sg.row0[0] = 0, sg.row0[1] = row_k, sg.row0[2] = row_v;
            sg.n_out[0] = proj_q, sg.n_out[1] = sg.n_out[2] = proj_kv;
            sg.x[0] = bc.xq[0], sg.x[1] = bc.xq[1], sg.x[2] = bc.xq[2];
            sg.y[0] = bc.y, sg.y[1] = yk, sg.y[2] = yv;
            q8_0_mmvq_segments_chunked(w.proj, sg, E, total, bc.stream);
        }

#if defined(BASALT_HIP)
        const bool use_direct_push = is_tp2 && (use_fp8_out || use_soa_out) && opt_out_direct_push_ &&
                                     (total <= kDecodeRows);
        if (n >= 1 && total <= kDecodeRows) {
            BatchAttnPrep bp;
            bp.base = ap;
            bp.base.q = bc.q;
            bp.base.r = bc.r;
            bp.base.sink = bc.sink;

            BatchAttnArgs ba;
            ba.base.q = bc.q;
            ba.base.r = bc.r;
            ba.base.sink = bc.sink;
            ba.base.rel_table = w.rel_table;
            ba.base.pos = bc.pos_d;
            ba.base.fp8 = m_.cache_fp8();
            ba.base.window = g_.swa[(size_t) l] ? g_.window : 0;
            ba.base.scale = 1.0f / std::sqrt((float) kHeadDim);
            ba.base.gate = ap.yq + off_gate;
            ba.base.gate_ld = ap.ldq;
            ba.base.q8 = use_fp8_out ? nullptr : bc.xo;
            ba.base.kv_heads = kv_h;
            ba.n_slots = n;

            for (int i = 0; i < n; ++i) {
                const int off = off_of[i];
                const int Ti = t_of[i];
                const VisitCache& ci = (*bc.slot_vc[i])[(size_t) v.slot];
                if (i == 0) ba.base.window = ci.ring ? g_.window : 0;
                bp.k_ring[i] = ci.k_ring;
                bp.v_ring[i] = ci.v_ring;
                bp.k_cache[i] = ci.k;
                bp.v_cache[i] = ci.v;
                bp.cap[i] = ci.cap;
                bp.slot_off[i] = (uint8_t) off;
                for (int t = 0; t < Ti; ++t) {
                    bp.slot_of[off + t] = (uint8_t) i;
                    bp.row_in_slot[off + t] = (uint8_t) t;
                }

                ba.k_cache[i] = ci.k;
                ba.v_cache[i] = ci.v;
                ba.cap[i] = ci.cap;
                ba.max_keys[i] = ci.ring ? std::min<int64_t>((int64_t) g_.window, fk_of[i]) : fk_of[i];
                ba.slot_off[i] = (uint8_t) off;
                ba.slot_rows[i] = (uint8_t) Ti;
            }
            decode_prepare_batch(bp, total, bc.stream);
            attention_decode_batch(ba, total, bc.att_scr, use_fp8_out ? bc.xo_f32 : nullptr, bc.stream);
        } else
#endif
        {
            const size_t q8_xo_stride = (size_t) out_w / 32 * 36;
            for (int i = 0; i < n; ++i) {
                const int off = off_of[i];
                const int Ti = t_of[i];
                const VisitCache& ci = (*bc.slot_vc[i])[(size_t) v.slot];
                AttnPrep api = ap;
                api.yq = ap.yq + (size_t) off * ap.ldq;
                api.yk = ap.yk + (size_t) off * ap.ldk;
                api.yv = ap.yv + (size_t) off * ap.ldv;
                api.pos = bc.pos_d + off;
                api.k_ring = ci.k_ring;
                api.v_ring = ci.v_ring;
                api.k_cache = ci.k;
                api.v_cache = ci.v;
                api.cap = ci.cap;
                api.q = bc.q + (size_t) off * (nh * kHeadDim);
                api.r = bc.r + (size_t) off * (nh * kRel);
                api.sink = bc.sink + (size_t) off * nh;

                AttnArgs aai;
                aai.q = api.q;
                aai.r = api.r;
                aai.sink = api.sink;
                aai.rel_table = w.rel_table;
                aai.pos = api.pos;
                aai.k_cache = ci.k;
                aai.v_cache = ci.v;
                aai.cap = ci.cap;
                aai.fp8 = m_.cache_fp8();
                aai.window = ci.ring ? g_.window : 0;
                aai.scale = 1.0f / std::sqrt((float) kHeadDim);
                aai.gate = api.yq + off_gate;
                aai.gate_ld = api.ldq;
                aai.q8 = use_fp8_out ? nullptr : (static_cast<uint8_t*>(bc.xo) + (size_t) off * q8_xo_stride);
                aai.kv_heads = kv_h;
#if defined(BASALT_HIP)
                const int64_t max_keys = ci.ring ? std::min<int64_t>((int64_t) g_.window, fk_of[i]) : fk_of[i];
#else
                const int64_t max_keys = ci.ring ? (int64_t) g_.window : fk_of[i];
#endif
                if (use_fp8_out) {
                    decode_prepare(api, Ti, bc.stream);
                    attention_decode(aai, Ti, max_keys, bc.att_scr, bc.xo_f32 + (size_t) off * out_w, bc.stream);
                } else {
                    attention_window(api, aai, Ti, max_keys, bc.att_scr, bc.stream);
                }
            }
        }

#if defined(BASALT_HIP)
        if (use_fp8_out) {
            Fp8OutDirectPush push;
            if (use_direct_push) {
                const Tp2Comm::DirectPushTargets dt = comm().direct_push_targets(bc.rank, total);
                push.enabled = true;
                for (int s = 0; s < 4; ++s) push.peer_slots[s] = dt.peer_pa1_in[s];
                push.seq_d = dt.pa1_seq_d;
                push.done_d = dt.pa1_done_d;
                push.peer_flag = dt.peer_pa1_flag;
                push.use_fp16 = dt.decode_fp16;
            }
            fp8_out_decode_hip(w.out_fp8, w.out_fp8_scale, bc.xo_f32, bc.o, out_w, total, push, bc.stream);
        } else if (use_soa_out) {
            Q8SoaOutDirectPush push;
            if (use_direct_push) {
                const Tp2Comm::DirectPushTargets dt = comm().direct_push_targets(bc.rank, total);
                push.enabled = true;
                for (int s = 0; s < 4; ++s) {
                    push.peer_pa1_in[s] = dt.peer_pa1_in[s];
                    push.peer_tail[s] = dt.peer_tail[s];
                }
                push.pa1_seq_d = dt.pa1_seq_d;
                push.pa1_done_d = dt.pa1_done_d;
                push.peer_pa1_flag = dt.peer_pa1_flag;
                push.decode_fp16 = dt.decode_fp16;
            }
            q8_soa_out_decode_hip(w.out_q8_soa, bc.xo, bc.o, out_w, total, push, bc.stream);
        } else {
            q8_0_mmvq_chunked(w.out, bc.xo, bc.o, out_w, E, total, bc.stream);
        }
        if (is_tp2 && total > kDecodeRows) comm().allreduce_decode(bc.rank, bc.o, bc.o, total * E, bc.stream);
        return use_direct_push;
#else
        q8_0_mmvq_chunked(w.out, bc.xo, bc.o, out_w, E, total, bc.stream);
        return false;
#endif
    }

    void batch_phase_b(const BatchCtx& bc, const Visit& v, const float* hid, const float* const* blocks, int n_blocks,
                       const float* msgs, int n, const int* t_of, const int* off_of, int total,
                       bool out_already_pushed) {
        const int l = v.layer;
#if defined(BASALT_HIP)
        const LayerWeights& w = (bc.rank == 1) ? m_.peer_layer(l) : m_.layer(l);
#else
        const LayerWeights& w = m_.layer(l);
#endif
        const int E = g_.n_embd;
        const size_t RE = (size_t) total * E;
        const bool is_tp2 = bc.rank >= 0;
#if defined(BASALT_HIP)
        const bool use_fp8_moe = (E == kWidth && g_.n_ff_exp == 1152 && total >= 1 && total <= kDecodeRows) &&
                                 opt_fp8_moe_ && w.experts_fp8 && w.blob_table_fp8;
        const bool rep_ep2 = is_tp2 && m_.tp2_replicated_experts();
        const unsigned long long* btab = use_fp8_moe ? w.blob_table_fp8 : w.blob_table;
#else
        const bool use_fp8_moe = false;
        (void) out_already_pushed;
#endif
        uint32_t* tally_ptr = bc.ex_tally ? (bc.ex_tally + (size_t) l * g_.n_expert) : nullptr;
        bool fuse_ctrl_router = false;
        bool fuse_pa_router = false;
#if defined(BASALT_HIP)
        const bool router_geom_ok = (E == 2304 && g_.n_expert == 128 && g_.n_used <= 16 &&
                                     total >= 1 && total <= kDecodeRows && bc.ex_done != nullptr);
        fuse_ctrl_router = opt_fuse_router_ && router_geom_ok && (msgs != nullptr) && (!is_tp2 || rep_ep2);
        fuse_pa_router = is_tp2 && (total <= kDecodeRows) && opt_fuse_router_ && router_geom_ok &&
                         (msgs == nullptr) && rep_ep2;
        RouterFuseArgs rf;
        if (fuse_ctrl_router || fuse_pa_router) {
            rf.gate = w.router;
            rf.bias = w.router_bias;
            rf.k = g_.n_used;
            rf.weight_scale = g_.expert_scale;
            rf.blobs = btab;
            rf.rank = is_tp2 ? bc.rank : -1;
            rf.logits = bc.rlog;
            rf.ids = bc.ids;
            rf.rw = bc.rw;
            rf.ptr = bc.ex_ptr;
            rf.start = bc.ex_start;
            rf.n_groups = bc.ex_ng;
            rf.dst = bc.ex_dst;
            rf.tok = bc.ex_tok;
            rf.owner_mask = is_tp2 ? bc.ex_owner : nullptr;
            rf.done_cnt = bc.ex_done;
            rf.tally = tally_ptr;
            rf.rec_blobs = nullptr;
            rf.rec_n = nullptr;
            rf.bias_pct = is_tp2 ? 0 : 100;
            rf.moe_tail_tau = opt_flash_moe_tail_tau_;
            rf.moe_tail_rank = opt_flash_moe_tail_rank_;
            rf.moe_singleton_tau = opt_flash_moe_singleton_tau_;
            set_router_gate_bf16(rf, w.router_bf16);
        }
        if (is_tp2 && total <= kDecodeRows) {
            BatchRingDesc br;
            for (int i = 0; i < n; ++i) {
                const int off = off_of[i];
                const int Ti = t_of[i];
                const VisitCache& ci = (*bc.slot_vc[i])[(size_t) v.slot];
                for (int t = 0; t < Ti; ++t) {
                    br.ring[off + t] = ci.a_ring;
                    br.row_in_slot[off + t] = (uint8_t) t;
                }
            }
            PostAttn pa;
            pa.o = bc.o;
            pa.pos = bc.pos_d;
            pa.taps = w.attn_post_conv;
            pa.ring = br.ring[0];
            pa.hid = hid;
            pa.boundary = g_.boundary(l);
            pa.resid = bc.resid;
            for (int b = 0; b < n_blocks; ++b) pa.blocks[pa.n_blocks++] = blocks[b];
            pa.query = w.ffn_query;
            pa.norm = w.ffn_norm;
            pa.eps = g_.rms_eps;
            pa.q8 = use_fp8_moe ? nullptr : bc.xq[0];
            pa.norm_out = bc.nrm;
            if (msgs) pa.mix_out = bc.mix;
            comm().allreduce_post_attn_batch(bc.rank, pa, br, total, bc.stream, out_already_pushed,
                                            fuse_pa_router ? &rf : nullptr);
        } else
#endif
        {
            const size_t q8_E_stride = (size_t) E / 32 * 36;
            for (int i = 0; i < n; ++i) {
                const int off = off_of[i];
                const int Ti = t_of[i];
                const VisitCache& ci = (*bc.slot_vc[i])[(size_t) v.slot];
                PostAttn pa;
                pa.o = bc.o + (size_t) off * E;
                pa.pos = bc.pos_d + off;
                pa.taps = w.attn_post_conv;
                pa.ring = ci.a_ring;
                pa.hid = hid + (size_t) off * E;
                pa.boundary = g_.boundary(l);
                pa.resid = bc.resid + (size_t) off * E;
                for (int b = 0; b < n_blocks; ++b) pa.blocks[pa.n_blocks++] = blocks[b] + (size_t) off * E;
                pa.query = w.ffn_query;
                pa.norm = w.ffn_norm;
                pa.eps = g_.rms_eps;
                pa.q8 = use_fp8_moe ? nullptr : (static_cast<uint8_t*>(bc.xq[0]) + (size_t) off * q8_E_stride);
                pa.norm_out = bc.nrm + (size_t) off * E;
                if (msgs) pa.mix_out = bc.mix + (size_t) off * E;
                post_attn(pa, Ti, bc.stream);
            }
        }
        if (msgs) {
            CtrlArgs ca;
            ca.dest[0] = bc.mix;
            ca.msg[0] = msgs + 3 * RE;
            ca.down[0] = w.ctrl_down[3];
            ca.up[0] = w.ctrl_gf[3];
            ca.norm[0] = w.ffn_norm;
            ca.q8[0] = use_fp8_moe ? nullptr : bc.xq[0];
            ca.norm_out = bc.nrm;
            ca.scratch = bc.ctrl_scr;
            ca.rank = g_.gate_rank;
            ca.eps = g_.rms_eps;
#if defined(BASALT_HIP)
            if (fuse_ctrl_router) {
                ca.router = rf;
                ca.fuse_router = true;
            }
#endif
            controllers(ca, 1, total, bc.stream);
        }
#if defined(BASALT_HIP)
        if (!fuse_ctrl_router && !fuse_pa_router) {
            if (router_geom_ok && (!is_tp2 || rep_ep2)) {
                launch_router_moe_plan_ep2_balanced(bc.nrm, w.router, w.router_bias, total, g_.n_used, g_.n_expert,
                                                    g_.expert_scale, btab, is_tp2 ? bc.rank : -1, bc.rlog, bc.ids,
                                                    bc.rw, bc.ex_ptr, bc.ex_start, bc.ex_ng, bc.ex_dst, bc.ex_tok,
                                                    is_tp2 ? bc.ex_owner : nullptr, bc.ex_done, bc.stream, tally_ptr,
                                                    nullptr, nullptr, opt_flash_moe_tail_tau_, opt_flash_moe_tail_rank_,
                                                    opt_flash_moe_singleton_tau_, w.router_bf16);
            } else {
                bk::RouterArgs ra;
                ra.n_expert = g_.n_expert;
                ra.n_embd = E;
                ra.k = g_.n_used;
                ra.weight_scale = g_.expert_scale;
                ra.gate = bk::RouterGate::Sigmoid;
                bk::router(bc.nrm, w.router, w.router_bias, total, ra, bc.rlog, bc.ids, bc.rw, bc.stream);
                if (rep_ep2) {
                    moe_plan_ep2_balanced(bc.ids, total, g_.n_used, g_.n_expert, btab, bc.rank, bc.ex_ptr, bc.ex_start,
                                          bc.ex_ng, bc.ex_dst, bc.ex_tok, bc.ex_owner, bc.stream, tally_ptr, nullptr,
                                          nullptr);
                } else {
                    moe_plan(bc.ids, total, g_.n_used, g_.n_expert, btab, bc.ex_ptr, bc.ex_start, bc.ex_ng, bc.ex_dst,
                             bc.ex_tok, bc.stream, tally_ptr, nullptr, nullptr);
                }
            }
        }
        const int pairs = total * g_.n_used;
        const int n_local_ex = (!is_tp2 || rep_ep2) ? g_.n_expert
                                                    : (bc.rank ? m_.tp2_n1_experts() : m_.tp2_n0_experts());
        const int grid_groups = std::min(pairs, n_local_ex);
        if (use_fp8_moe) {
            fp8_moe_coda_decode_hip(bc.ex_ptr, bc.ex_start, bc.ex_ng, bc.ex_dst, bc.ex_tok, grid_groups, pairs,
                                    bc.nrm, bc.ex_scr, bc.ex_rows, g_.gate_softcap, g_.up_softcap, bc.stream);
        } else if (w.nvfp4_soa_) {
            nvfp4_soa_moe_decode_hip(bc.ex_ptr, bc.ex_start, bc.ex_ng, bc.ex_dst, bc.ex_tok, grid_groups, pairs,
                                     bc.xq[0], bc.ex_scr, bc.ex_rows, g_.gate_softcap, g_.up_softcap, bc.stream);
        } else {
            bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, g_.n_ff_exp);
            L.gate_softcap = g_.gate_softcap;
            L.up_softcap = g_.up_softcap;
            bk::native_expert_grouped(L, bc.ex_ptr, bc.ex_start, bc.ex_ng, bc.ex_dst, bc.ex_tok, grid_groups, pairs,
                                      bc.xq[0], bc.ex_scr, bc.ex_rows, bc.stream);
        }
#else
        bk::RouterArgs ra;
        ra.n_expert = g_.n_expert;
        ra.n_embd = E;
        ra.k = g_.n_used;
        ra.weight_scale = g_.expert_scale;
        ra.gate = bk::RouterGate::Sigmoid;
        bk::router(bc.nrm, w.router, w.router_bias, total, ra, bc.rlog, bc.ids, bc.rw, bc.stream);
        moe_plan(bc.ids, total, g_.n_used, g_.n_expert, w.blob_table, bc.ex_ptr, bc.ex_start, bc.ex_ng, bc.ex_dst,
                 bc.ex_tok, bc.stream, tally_ptr, nullptr, nullptr);
        bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, g_.n_ff_exp);
        L.gate_softcap = g_.gate_softcap;
        L.up_softcap = g_.up_softcap;
        const int pairs = total * g_.n_used;
        bk::native_expert_grouped(L, bc.ex_ptr, bc.ex_start, bc.ex_ng, bc.ex_dst, bc.ex_tok,
                                  std::min(pairs, g_.n_expert), pairs, bc.xq[0], bc.ex_scr, bc.ex_rows, bc.stream);
#endif
    }

    void batch_phase_c(const BatchCtx& bc, const Visit& v, float* out, float* tap, int n, const int* t_of,
                       const int* off_of, int total) {
        const int l = v.layer;
        const int E = g_.n_embd;
#if defined(BASALT_HIP)
        const LayerWeights& w = (bc.rank == 1) ? m_.peer_layer(l) : m_.layer(l);
        if (bc.rank >= 0) {
            const uint32_t* owner_mask =
                (m_.tp2_replicated_experts() || m_.tp2_asym_experts()) ? bc.ex_owner : nullptr;
            if (total <= kDecodeRows) {
                BatchRingDesc br;
                for (int i = 0; i < n; ++i) {
                    const int off = off_of[i];
                    const int Ti = t_of[i];
                    const VisitCache& ci = (*bc.slot_vc[i])[(size_t) v.slot];
                    for (int t = 0; t < Ti; ++t) {
                        br.ring[off + t] = ci.m_ring;
                        br.row_in_slot[off + t] = (uint8_t) t;
                    }
                }
                comm().allreduce_moe_postconv_batch(bc.rank, bc.ex_rows, bc.rw, bc.ids, br, total, g_.n_used,
                                                   bc.pos_d, w.ffn_post_conv, bc.resid, out,
                                                   (bc.rank == 0) ? tap : nullptr, bc.stream, owner_mask);
                return;
            }
            moe_combine_ep2(bc.ex_rows, bc.rw, bc.ids, total, g_.n_used, bc.rank, bc.moe_part, bc.stream, owner_mask);
            comm().allreduce_decode(bc.rank, bc.moe_part, bc.moe_part, total * E, bc.stream);
            for (int i = 0; i < n; ++i) {
                const int off = off_of[i];
                const VisitCache& ci = (*bc.slot_vc[i])[(size_t) v.slot];
                float* tap_i = (bc.rank == 0 && tap) ? (tap + (size_t) off * E) : nullptr;
                moe_post_conv_decode(bc.moe_part + (size_t) off * E, bc.pos_d + off, w.ffn_post_conv, ci.m_ring,
                                     bc.resid + (size_t) off * E, t_of[i], out + (size_t) off * E, tap_i,
                                     bc.stream);
            }
            return;
        }
#else
        const LayerWeights& w = m_.layer(l);
        (void) total;
#endif
        for (int i = 0; i < n; ++i) {
            const int off = off_of[i];
            const VisitCache& ci = (*bc.slot_vc[i])[(size_t) v.slot];
            MoeFinish mf;
            mf.rows = bc.ex_rows + (size_t) off * g_.n_used * E;
            mf.w = bc.rw + (size_t) off * g_.n_used;
            mf.k = g_.n_used;
            mf.pos = bc.pos_d + off;
            mf.taps = w.ffn_post_conv;
            mf.ring = ci.m_ring;
            mf.resid = bc.resid + (size_t) off * E;
            mf.out = out + (size_t) off * E;
            mf.tap = tap ? (tap + (size_t) off * E) : nullptr;
            moe_finish(mf, t_of[i], bc.stream);
        }
    }

    bool forward_batch(Session* const* ss, const model::DecodeRequest* reqs, const int* t_of, const int* off_of,
                       const int64_t* fk_of, int n, int total, int head, int head_mode, int head_top_k,
                       std::string& err) {
        const int E = g_.n_embd;
        const size_t RE = (size_t) total * E;
        const int slot = (int) (stage_n_++ % kStage);
        cudaSetDevice(dev0_);
        cudaEventSynchronize(stage_ev_[slot]);
#if defined(BASALT_HIP)
        if (tp2_) {
            cudaSetDevice(dev1_);
            cudaEventSynchronize(peer_.stage_ev[slot]);
            cudaSetDevice(dev0_);
        }
#endif
        int32_t* io = io_h_ + (size_t) slot * 2 * kMaxRows;
        for (int i = 0; i < n; ++i) {
            const int off = off_of[i];
            const int Ti = t_of[i];
            for (int t = 0; t < Ti; ++t) {
                io[off + t] = reqs[i].tokens[t];
                io[kMaxRows + off + t] = (int32_t) (reqs[i].pos + t);
            }
        }
        cudaMemcpyAsync(io_d_, io, (size_t) 2 * kMaxRows * 4, cudaMemcpyHostToDevice, stream_);
        cudaEventRecord(stage_ev_[slot], stream_);
#if defined(BASALT_HIP)
        if (tp2_) {
            cudaSetDevice(dev1_);
            cudaMemcpyAsync(peer_.io_d, io, (size_t) 2 * kMaxRows * 4, cudaMemcpyHostToDevice, peer_.stream);
            cudaEventRecord(peer_.stage_ev[slot], peer_.stream);
            cudaSetDevice(dev0_);
        }
#endif
        std::vector<VisitCache>* vc0[kMaxRows];
        for (int i = 0; i < n; ++i) vc0[i] = &ss[i]->vc_;
        BatchCtx b0;
        b0.dev = dev0_;
        b0.stream = stream_;
        b0.slot_vc = vc0;
        b0.role = role_;
        b0.mix = mix_;
        b0.msg = msg_;
        b0.ctrl_scr = ctrl_scr_;
        b0.nrm = nrm_;
        b0.y = y_;
        b0.q = q_;
        b0.r = r_;
        b0.sink = sink_;
        b0.o = o_;
        b0.resid = resid_;
        b0.fin = fin_;
        b0.att_scr = att_scr_;
        b0.xq = xq_;
        b0.xo = xo_;
        b0.rlog = rlog_;
        b0.rw = rw_;
        b0.ids = ids_;
        b0.ex_ptr = ex_ptr_;
        b0.ex_start = ex_start_;
        b0.ex_ng = ex_ng_;
        b0.ex_dst = ex_dst_;
        b0.ex_tok = ex_tok_;
        b0.ex_scr = ex_scr_;
        b0.ex_rows = ex_rows_;
        b0.ex_tally = ex_tally_;
        b0.pos_d = pos_d_;
#if defined(BASALT_HIP)
        b0.xo_f32 = xo_f32_;
        b0.nrm_qkv = nrm_qkv_;
        b0.prep_scr = prep_scr_;
        b0.ex_owner = ex_owner_;
        b0.ex_done = ex_done_;
        b0.moe_part = moe_part_;
        auto run_tp2_rank = [&](int rank, const BatchCtx& bc) {
            bk::PdlScope pdl(true);
            if (rank == 0) {
                bk::iq_embed_rows(kTypeBF16, m_.embedding(), (size_t) E * 2, tok_d_, total, E, emb_, stream_);
                bk::rms_norm_rows(emb_, m_.embed_norm(), total, E, g_.rms_eps, buf(Buf::X0), stream_);
            } else {
                bk::iq_embed_rows(kTypeBF16, m_.embedding_peer(), (size_t) E * 2, peer_.tok_d, total, E, peer_.emb,
                                  peer_.stream);
                bk::rms_norm_rows(peer_.emb, m_.embed_norm_peer(), total, E, g_.rms_eps, peer_.role[(int) Buf::X0],
                                  peer_.stream);
            }
            const float* blocks[kMaxMix];
            bool tapped_in = false;
            const bool tapped = dspark_.on();
            for (size_t si = 0; si < walk_.steps.size(); ++si) {
                const Step& s = walk_.steps[si];
                const Visit& v = g_.visits[(size_t) s.visit];
                const float* msgs = nullptr;
                if (s.msgs) {
                    if (v.layer == g_.loop_start) tp2_step_msgs(rank_ctx(rank), s, total);
                    const size_t moff = (size_t) (v.layer - g_.loop_start) * kStreams * RE;
                    msgs = bc.msg + moff;
                }
                for (int i = 0; i < s.n_blocks; ++i) blocks[i] = bc.role[(int) s.blocks[i]];
                float* tap = nullptr;
                if (rank == 0) {
                    if (int k = dspark_.slot_of_visit(s.visit); k >= 0 && !tapped_in)
                        cudaMemcpyAsync(dspark_.tap(k), buf(s.hid), RE * 4, cudaMemcpyDeviceToDevice, stream_);
                    if (si + 1 < walk_.steps.size()) {
                        const Step& nx = walk_.steps[si + 1];
                        if (int k = dspark_.slot_of_visit(nx.visit); k >= 0 && nx.hid == s.out) tap = dspark_.tap(k);
                    }
                    tapped_in = tap != nullptr;
                }
                const bool pushed = batch_phase_a(bc, v, bc.role[(int) s.hid], blocks, s.n_blocks, msgs, n, t_of,
                                                  off_of, fk_of, total);
                batch_phase_b(bc, v, bc.role[(int) s.hid], blocks, s.n_blocks, msgs, n, t_of, off_of, total, pushed);
                batch_phase_c(bc, v, bc.role[(int) s.out], tap, n, t_of, off_of, total);
            }
            if (rank == 0) {
                if (head > 0 || tapped) {
                    tp2_final_head_rank0_pre(total, head, tapped, /*skip_head_mix=*/false, /*commit_dspark=*/false,
                                             head_mode, head_top_k);
                    if (tapped) {
                        for (int i = 0; i < n; ++i) {
                            const float* taps[kDsTargets];
                            for (int k = 0; k < kDsTargets; ++k) taps[k] = dspark_.tap(k) + (size_t) off_of[i] * E;
                            ss[i]->dspark_.commit_from(taps, pos_d_ + off_of[i], t_of[i], stream_);
                        }
                    }
                    if (head > 0) comm().head_wait_rank0(stream_);
                }
            } else if (head > 0) {
                tp2_final_head_rank1(total, head, /*skip_head_mix=*/false, head_mode, head_top_k);
            }
        };
#endif
        auto run_1gpu = [&]() {
            bk::PdlScope pdl(true);
            bk::iq_embed_rows(kTypeBF16, m_.embedding(), (size_t) E * 2, tok_d_, total, E, emb_, stream_);
            bk::rms_norm_rows(emb_, m_.embed_norm(), total, E, g_.rms_eps, buf(Buf::X0), stream_);
            const float* blocks[kMaxMix];
            bool tapped_in = false;
            const bool tapped = dspark_.on();
            for (size_t si = 0; si < walk_.steps.size(); ++si) {
                const Step& s = walk_.steps[si];
                const Visit& v = g_.visits[(size_t) s.visit];
                const float* msgs = nullptr;
                if (s.msgs) {
                    if (v.layer == g_.loop_start) {
                        const int core = g_.loop_end - g_.loop_start;
                        MixNorm mm;
                        mm.st.s[mm.st.n++] = buf(s.bank[0]);
                        mm.st.s[mm.st.n++] = buf(s.bank[1]);
                        mm.queries = m_.msg_queries();
                        mm.mix_out = msg_;
                        mm.out_stride = (int64_t) RE;
                        mix_norm(mm, core * kStreams, total, stream_);
                    }
                    msgs = msg_ + (size_t) (v.layer - g_.loop_start) * kStreams * RE;
                }
                for (int i = 0; i < s.n_blocks; ++i) blocks[i] = buf(s.blocks[i]);
                if (int k = dspark_.slot_of_visit(s.visit); k >= 0 && !tapped_in)
                    cudaMemcpyAsync(dspark_.tap(k), buf(s.hid), RE * 4, cudaMemcpyDeviceToDevice, stream_);
                float* tap = nullptr;
                if (si + 1 < walk_.steps.size()) {
                    const Step& nx = walk_.steps[si + 1];
                    if (int k = dspark_.slot_of_visit(nx.visit); k >= 0 && nx.hid == s.out) tap = dspark_.tap(k);
                }
                tapped_in = tap != nullptr;
                batch_phase_a(b0, v, buf(s.hid), blocks, s.n_blocks, msgs, n, t_of, off_of, fk_of, total);
                batch_phase_b(b0, v, buf(s.hid), blocks, s.n_blocks, msgs, n, t_of, off_of, total, false);
                batch_phase_c(b0, v, buf(s.out), tap, n, t_of, off_of, total);
            }
            if (head > 0 || tapped) {
                MixNorm hn;
                for (int i = 0; i < walk_.n_blocks; ++i) hn.st.s[hn.st.n++] = buf(walk_.blocks[i]);
                hn.st.s[hn.st.n++] = buf(walk_.final_hid);
                hn.queries = m_.output_query();
                hn.norm[0] = m_.output_norm();
                hn.q8[0] = xq_[0];
                hn.norm_out = tapped ? dspark_.tap(kDsTargets - 1) : fin_;
                hn.eps = g_.rms_eps;
                mix_norm(hn, 1, total, stream_);
                if (tapped) {
                    for (int i = 0; i < n; ++i) {
                        const float* taps[kDsTargets];
                        for (int k = 0; k < kDsTargets; ++k) taps[k] = dspark_.tap(k) + (size_t) off_of[i] * E;
                        ss[i]->dspark_.commit_from(taps, pos_d_ + off_of[i], t_of[i], stream_);
                    }
                }
                if (head > 0) {
#if defined(BASALT_HIP)
                    const size_t q8_row = (size_t) E / 32 * 36;
                    if (head_mode != 0 && head_xq_ != nullptr) {
                        cudaMemcpyAsync(head_xq_, xq_[0], (size_t) head * q8_row, cudaMemcpyDeviceToDevice, stream_);
                    }
                    if (g_.logit_softcap > 0.f) {
                        if (head_mode == 2 && m_.head_2bit() != nullptr && m_.head_q8_soa() != nullptr &&
                            head_scr_ != nullptr) {
                            q8_soa_head_screen_decode_hip(m_.head_2bit(), m_.head_q8_soa(), xq_[0], logits_, E,
                                                          g_.n_vocab, head, head_top_k, opt_flash_screen_margin_,
                                                          g_.logit_softcap, g_.n_vocab, 0, head_scr_, stream_);
                        } else if (head_mode == 1 && m_.head_q8_p() != nullptr && m_.head_q8_soa() != nullptr &&
                                   head_scr_ != nullptr) {
                            q8_soa_head_two_stage_decode_hip(m_.head_q8_p(), m_.head_q8_soa(), xq_[0], logits_, E,
                                                             g_.n_vocab, head, head_top_k, g_.logit_softcap,
                                                             g_.n_vocab, 0, head_scr_, stream_);
                        } else if (opt_soa_head_ && head <= opt_soa_dense_max_t_ && m_.head_q8_soa() != nullptr) {
                            q8_soa_head_scatter_decode_hip(m_.head_q8_soa(), xq_[0], logits_, E, g_.n_vocab, head,
                                                           g_.logit_softcap, g_.n_vocab, 0, stream_);
                        } else {
                            q8_0_mmvq_softcap_scatter_chunked(m_.head(), xq_[0], logits_, E, g_.n_vocab, head,
                                                              g_.logit_softcap, g_.n_vocab, 0, stream_);
                        }
                    } else {
                        q8_0_mmvq_chunked(m_.head(), xq_[0], logits_, E, g_.n_vocab, head, stream_);
                        softcap(logits_, head, g_.n_vocab, g_.n_vocab, g_.logit_softcap, stream_);
                    }
#else
                    q8_0_mmvq_chunked(m_.head(), xq_[0], logits_, E, g_.n_vocab, head, stream_);
                    softcap(logits_, head, g_.n_vocab, g_.n_vocab, g_.logit_softcap, stream_);
#endif
                }
            }
        };

        BatchGraphKey bkey;
        bkey.n = n;
        bkey.want_head = (head > 0);
        bkey.head_mode = head_mode;
        bkey.head_top_k = (head_mode == 0) ? 0 : std::clamp(head_top_k, 1, 64);
        bkey.tapped = dspark_.on();
        for (int i = 0; i < n; ++i) {
            bkey.sess[(size_t) i] = reinterpret_cast<uintptr_t>(ss[i]);
            bkey.t[(size_t) i] = static_cast<uint8_t>(t_of[i]);
            bkey.fk[(size_t) i] = fk_of[i];
        }

#if defined(BASALT_HIP)
        if (tp2_) {
            b0.rank = 0;
            b0.ex_tally = ex_tally_;
            std::vector<VisitCache>* vc1[kMaxRows];
            for (int i = 0; i < n; ++i) vc1[i] = &ss[i]->peer_.vc;
            BatchCtx b1{1, dev1_, peer_.stream, vc1, peer_.role, peer_.mix, peer_.msg, peer_.ctrl_scr, peer_.nrm,
                        peer_.y, peer_.q, peer_.r, peer_.sink, peer_.o, peer_.resid, peer_.fin, peer_.att_scr,
                        peer_.xq, peer_.xo, peer_.xo_f32, peer_.nrm_qkv, peer_.prep_scr, peer_.rlog, peer_.rw,
                        peer_.ids, peer_.ex_ptr, peer_.ex_start, peer_.ex_ng, peer_.ex_dst, peer_.ex_tok,
                        peer_.ex_scr, peer_.ex_rows, peer_.ex_owner, peer_.ex_done, peer_.moe_part,
                        peer_.ex_tally, peer_.pos_d};

            auto run_tp2_lockstep = [&]() {
                bk::PdlScope pdl(true);
                cudaSetDevice(dev0_);
                bk::iq_embed_rows(kTypeBF16, m_.embedding(), (size_t) E * 2, tok_d_, total, E, emb_, stream_);
                bk::rms_norm_rows(emb_, m_.embed_norm(), total, E, g_.rms_eps, buf(Buf::X0), stream_);
                cudaSetDevice(dev1_);
                bk::iq_embed_rows(kTypeBF16, m_.embedding_peer(), (size_t) E * 2, peer_.tok_d, total, E, peer_.emb,
                                  peer_.stream);
                bk::rms_norm_rows(peer_.emb, m_.embed_norm_peer(), total, E, g_.rms_eps, peer_.role[(int) Buf::X0],
                                  peer_.stream);
                cudaSetDevice(dev0_);

                const float *blocks0[kMaxMix], *blocks1[kMaxMix];
                bool tapped_in = false;
                const bool tapped = dspark_.on();
                for (size_t si = 0; si < walk_.steps.size(); ++si) {
                    const Step& s = walk_.steps[si];
                    const Visit& v = g_.visits[(size_t) s.visit];
                    const float *msgs0 = nullptr, *msgs1 = nullptr;
                    if (s.msgs) {
                        if (v.layer == g_.loop_start) {
                            cudaSetDevice(dev0_);
                            tp2_step_msgs(rank_ctx(0), s, total);
                            cudaSetDevice(dev1_);
                            tp2_step_msgs(rank_ctx(1), s, total);
                        }
                        const size_t moff = (size_t) (v.layer - g_.loop_start) * kStreams * RE;
                        msgs0 = b0.msg + moff;
                        msgs1 = b1.msg + moff;
                    }
                    for (int i = 0; i < s.n_blocks; ++i) {
                        blocks0[i] = b0.role[(int) s.blocks[i]];
                        blocks1[i] = b1.role[(int) s.blocks[i]];
                    }
                    cudaSetDevice(dev0_);
                    if (int k = dspark_.slot_of_visit(s.visit); k >= 0 && !tapped_in)
                        cudaMemcpyAsync(dspark_.tap(k), buf(s.hid), RE * 4, cudaMemcpyDeviceToDevice, stream_);
                    float* tap = nullptr;
                    if (si + 1 < walk_.steps.size()) {
                        const Step& nx = walk_.steps[si + 1];
                        if (int k = dspark_.slot_of_visit(nx.visit); k >= 0 && nx.hid == s.out) tap = dspark_.tap(k);
                    }
                    tapped_in = tap != nullptr;

                    const bool pushed0 = batch_phase_a(b0, v, b0.role[(int) s.hid], blocks0, s.n_blocks, msgs0, n,
                                                       t_of, off_of, fk_of, total);
                    cudaSetDevice(dev1_);
                    const bool pushed1 = batch_phase_a(b1, v, b1.role[(int) s.hid], blocks1, s.n_blocks, msgs1, n,
                                                       t_of, off_of, fk_of, total);

                    cudaSetDevice(dev0_);
                    batch_phase_b(b0, v, b0.role[(int) s.hid], blocks0, s.n_blocks, msgs0, n, t_of, off_of, total,
                                  pushed0);
                    cudaSetDevice(dev1_);
                    batch_phase_b(b1, v, b1.role[(int) s.hid], blocks1, s.n_blocks, msgs1, n, t_of, off_of, total,
                                  pushed1);

                    cudaSetDevice(dev0_);
                    batch_phase_c(b0, v, b0.role[(int) s.out], tap, n, t_of, off_of, total);
                    cudaSetDevice(dev1_);
                    batch_phase_c(b1, v, b1.role[(int) s.out], nullptr, n, t_of, off_of, total);
                }
                cudaSetDevice(dev0_);
                if (head > 0 || tapped) {
                    tp2_final_head_rank0_pre(total, head, tapped, /*skip_head_mix=*/false, /*commit_dspark=*/false,
                                             head_mode, head_top_k);
                    if (tapped) {
                        for (int i = 0; i < n; ++i) {
                            const float* taps[kDsTargets];
                            for (int k = 0; k < kDsTargets; ++k) taps[k] = dspark_.tap(k) + (size_t) off_of[i] * E;
                            ss[i]->dspark_.commit_from(taps, pos_d_ + off_of[i], t_of[i], stream_);
                        }
                    }
                    if (head > 0) {
                        cudaSetDevice(dev1_);
                        tp2_final_head_rank1(total, head, /*skip_head_mix=*/false, head_mode, head_top_k);
                        cudaSetDevice(dev0_);
                        comm().head_wait_rank0(stream_);
                    }
                }
            };

            auto launch_tp2_graphs = [&](const core::CapturedGraph& cg0, const core::CapturedGraph& cg1) -> bool {
                if (opt_tp2_par_launch_) {
                    if (!par_launch_.submit_captured(cg1, peer_.stream, err)) return false;
                    const bool ok0 = cg0.launch(stream_, err);
                    std::string err1;
                    const bool ok1 = par_launch_.wait(err1);
                    if (!ok0) return false;
                    if (!ok1) {
                        err = std::move(err1);
                        return false;
                    }
                    return check(err);
                }
                if (!cg0.launch(stream_, err)) return false;
                cudaSetDevice(dev1_);
                const bool ok1 = cg1.launch(peer_.stream, err);
                cudaSetDevice(dev0_);
                return ok1 && check(err);
            };

            if (!opt_batch_graphs_ || batch_seen_.insert(bkey).second) {
                run_tp2_lockstep();
                return check(err);
            }
            auto it = batch_graphs_.find(bkey);
            if (it != batch_graphs_.end()) {
                batch_graph_lru_[bkey] = ++batch_graph_tick_;
                return launch_tp2_graphs(it->second, peer_.batch_graphs.at(bkey));
            }
            if (batch_graphs_.size() >= kMaxBatchGraphs) {
                auto victim_it = batch_graph_lru_.begin();
                for (auto cur_it = batch_graph_lru_.begin(); cur_it != batch_graph_lru_.end(); ++cur_it) {
                    if (cur_it->second < victim_it->second) victim_it = cur_it;
                }
                if (victim_it != batch_graph_lru_.end()) {
                    const BatchGraphKey vkey = victim_it->first;
                    (void) cudaStreamSynchronize(stream_);
                    cudaSetDevice(dev1_);
                    (void) cudaStreamSynchronize(peer_.stream);
                    cudaSetDevice(dev0_);
                    batch_graphs_.erase(vkey);
                    cudaSetDevice(dev1_);
                    peer_.batch_graphs.erase(vkey);
                    cudaSetDevice(dev0_);
                    batch_graph_lru_.erase(victim_it);
                }
            }
            core::CapturedGraph g0, g1;
            std::string cap_err;
            cudaSetDevice(dev0_);
            bool cap_ok = g0.begin(stream_, cap_err);
            if (cap_ok) {
                run_tp2_rank(0, b0);
                cap_ok = g0.end(stream_, cap_err);
            }
            if (cap_ok) {
                cudaSetDevice(dev1_);
                cap_ok = g1.begin(peer_.stream, cap_err);
                if (cap_ok) {
                    run_tp2_rank(1, b1);
                    cap_ok = g1.end(peer_.stream, cap_err);
                }
                cudaSetDevice(dev0_);
            }
            if (!cap_ok) {
                (void) cudaGetLastError();
                opt_batch_graphs_ = false;
                basalt::log::warn("basalt inkling2", "batch graph capture failed (%s); falling back to direct batch",
                                  cap_err.c_str());
                run_tp2_lockstep();
                return check(err);
            }
            auto& cg0 = batch_graphs_.emplace(bkey, std::move(g0)).first->second;
            cudaSetDevice(dev1_);
            auto& cg1 = peer_.batch_graphs.emplace(bkey, std::move(g1)).first->second;
            cudaSetDevice(dev0_);
            batch_graph_lru_[bkey] = ++batch_graph_tick_;
            return launch_tp2_graphs(cg0, cg1);
        }
#endif
        if (!opt_batch_graphs_ || batch_seen_.insert(bkey).second) {
            run_1gpu();
            return check(err);
        }
        auto it = batch_graphs_.find(bkey);
        if (it != batch_graphs_.end()) {
            batch_graph_lru_[bkey] = ++batch_graph_tick_;
            return it->second.launch(stream_, err) && check(err);
        }
        if (batch_graphs_.size() >= kMaxBatchGraphs) {
            auto victim_it = batch_graph_lru_.begin();
            for (auto cur_it = batch_graph_lru_.begin(); cur_it != batch_graph_lru_.end(); ++cur_it) {
                if (cur_it->second < victim_it->second) victim_it = cur_it;
            }
            if (victim_it != batch_graph_lru_.end()) {
                (void) cudaStreamSynchronize(stream_);
                batch_graphs_.erase(victim_it->first);
                batch_graph_lru_.erase(victim_it);
            }
        }
        core::CapturedGraph g;
        std::string cap_err;
        if (g.begin(stream_, cap_err)) {
            run_1gpu();
            if (g.end(stream_, cap_err)) {
                auto& cg = batch_graphs_.emplace(bkey, std::move(g)).first->second;
                batch_graph_lru_[bkey] = ++batch_graph_tick_;
                return cg.launch(stream_, err) && check(err);
            }
        }
        (void) cudaGetLastError();
        opt_batch_graphs_ = false;
        basalt::log::warn("basalt inkling2", "batch graph capture failed (%s); falling back to direct batch",
                          cap_err.c_str());
        run_1gpu();
        return check(err);
    }

    // The layers and the head of a window of `rows` rows: replayed from its shape's graph, captured on the shape's second
    // window (its first runs direct, outside a capture).
    bool layers(int rows, int head, int64_t full_keys, bool embed_in_graph, int head_mode, int head_top_k,
                std::string& err) {
        const int key_topk = (head_mode == 0) ? 0 : std::clamp(head_top_k, 1, 64);
        const uint64_t key = ((uint64_t) full_keys << 26) | ((uint64_t) key_topk << 19) |
                             ((uint64_t) head_mode << 17) | ((uint64_t) (embed_in_graph ? 1 : 0) << 16) |
                             ((uint64_t) head << 8) | (uint64_t) rows;
#if defined(BASALT_HIP)
        if (tp2_) {
            auto it = graphs_.find(key);
            if (it != graphs_.end()) {
                const auto& cg1 = peer_.graphs.at(key);
                if (opt_tp2_par_launch_) {
                    if (!par_launch_.submit_captured(cg1, peer_.stream, err)) return false;
                    const bool ok0 = it->second.launch(stream_, err);
                    std::string err1;
                    const bool ok1 = par_launch_.wait(err1);
                    if (!ok0) return false;
                    if (!ok1) {
                        err = std::move(err1);
                        return false;
                    }
                    return true;
                }
                if (!it->second.launch(stream_, err)) return false;
                cudaSetDevice(dev1_);
                const bool ok = cg1.launch(peer_.stream, err);
                cudaSetDevice(dev0_);
                return ok;
            }
            if (direct_.insert(key).second) {
                visits_and_head_tp2_lockstep(rows, head, full_keys, embed_in_graph, head_mode, head_top_k);
                return true;
            }
            core::CapturedGraph g0, g1;
            cudaSetDevice(dev0_);
            if (!g0.begin(stream_, err)) return false;
            visits_and_head_tp2_rank(0, rows, head, full_keys, embed_in_graph, head_mode, head_top_k);
            if (!g0.end(stream_, err)) return false;
            cudaSetDevice(dev1_);
            if (!g1.begin(peer_.stream, err)) {
                cudaSetDevice(dev0_);
                return false;
            }
            visits_and_head_tp2_rank(1, rows, head, full_keys, embed_in_graph, head_mode, head_top_k);
            if (!g1.end(peer_.stream, err)) {
                cudaSetDevice(dev0_);
                return false;
            }
            cudaSetDevice(dev0_);
            auto& cg0 = graphs_.emplace(key, std::move(g0)).first->second;
            cudaSetDevice(dev1_);
            auto& cg1 = peer_.graphs.emplace(key, std::move(g1)).first->second;
            cudaSetDevice(dev0_);
            if (opt_tp2_par_launch_) {
                if (!par_launch_.submit_captured(cg1, peer_.stream, err)) return false;
                const bool ok0 = cg0.launch(stream_, err);
                std::string err1;
                const bool ok1 = par_launch_.wait(err1);
                if (!ok0) return false;
                if (!ok1) {
                    err = std::move(err1);
                    return false;
                }
                return true;
            }
            if (!cg0.launch(stream_, err)) return false;
            cudaSetDevice(dev1_);
            const bool ok = cg1.launch(peer_.stream, err);
            cudaSetDevice(dev0_);
            return ok;
        }
#endif
        auto it = graphs_.find(key);
        if (it != graphs_.end()) return it->second.launch(stream_, err);
        if (direct_.insert(key).second) {
            body(rows, head, full_keys, embed_in_graph, head_mode, head_top_k);
            return true;
        }
        core::CapturedGraph g;
        if (!g.begin(stream_, err)) return false;
        body(rows, head, full_keys, embed_in_graph, head_mode, head_top_k);
        if (!g.end(stream_, err)) return false;
        return graphs_.emplace(key, std::move(g)).first->second.launch(stream_, err);
    }

#if defined(BASALT_HIP)
    struct RankCtx {
        int rank = 0;
        int dev = 0;
        cudaStream_t stream = nullptr;
        std::vector<VisitCache>* vc = nullptr;
        float* const* role = nullptr;
        float *mix = nullptr, *msg = nullptr, *ctrl_scr = nullptr, *nrm = nullptr;
        float *y = nullptr, *q = nullptr, *r = nullptr, *sink = nullptr, *o = nullptr, *resid = nullptr, *fin = nullptr;
        void* att_scr = nullptr;
        void* const* xq = nullptr;
        void* xo = nullptr;
        float* xo_f32 = nullptr;
        float* const* nrm_qkv = nullptr;
        void* prep_scr = nullptr;
        float *rlog = nullptr, *rw = nullptr;
        int32_t* ids = nullptr;
        unsigned long long* ex_ptr = nullptr;
        int32_t *ex_start = nullptr, *ex_ng = nullptr, *ex_dst = nullptr, *ex_tok = nullptr;
        void* ex_scr = nullptr;
        float* ex_rows = nullptr;
        uint32_t* ex_owner = nullptr;
        int32_t* ex_done = nullptr;
        float* moe_part = nullptr;
        uint32_t* ex_tally = nullptr;
        unsigned long long* rec_blobs = nullptr;
        int32_t* rec_n = nullptr;
        int32_t* pos_d = nullptr;
    };

    RankCtx rank_ctx(int rank) {
        if (rank == 0) {
            return RankCtx{0, dev0_, stream_, &vc_, role_, mix_, msg_, ctrl_scr_, nrm_, y_, q_, r_, sink_, o_, resid_, fin_,
                           att_scr_, xq_, xo_, xo_f32_, nrm_qkv_, prep_scr_, rlog_, rw_, ids_, ex_ptr_, ex_start_, ex_ng_,
                           ex_dst_, ex_tok_, ex_scr_, ex_rows_, ex_owner_, ex_done_, moe_part_, ex_tally_, rec_blobs_,
                           rec_n_, pos_d_};
        }
        return RankCtx{1, dev1_, peer_.stream, &peer_.vc, peer_.role, peer_.mix, peer_.msg, peer_.ctrl_scr, peer_.nrm, peer_.y,
                       peer_.q, peer_.r, peer_.sink, peer_.o, peer_.resid, peer_.fin, peer_.att_scr, peer_.xq, peer_.xo,
                       peer_.xo_f32, peer_.nrm_qkv, peer_.prep_scr, peer_.rlog, peer_.rw, peer_.ids, peer_.ex_ptr,
                       peer_.ex_start, peer_.ex_ng, peer_.ex_dst, peer_.ex_tok, peer_.ex_scr, peer_.ex_rows, peer_.ex_owner,
                       peer_.ex_done, peer_.moe_part, peer_.ex_tally, peer_.rec_blobs, peer_.rec_n, peer_.pos_d};
    }

    bool tp2_phase_a(const RankCtx& rc, const Visit& v, const float* hid, const float* const* blocks, int n_blocks,
                     const float* msgs, int rows, int64_t full_keys, bool skip_in_mix = false) {
        const int l = v.layer;
        const LayerWeights& w = rc.rank ? m_.peer_layer(l) : m_.layer(l);
        const bool full = !g_.swa[(size_t) l];
        const int E = g_.n_embd;
        const size_t RE = (size_t) rows * E;
        const VisitCache& c = (*rc.vc)[(size_t) v.slot];
        constexpr int kKvH = kKvHeads / 2, kNH = kHeads / 2, kOutH = kOutRows / 2;
        constexpr int kProjQ_h = kProjQ / 2, kProjKV_h = kProjKV / 2, kRowK_h = kRowK / 2, kRowV_h = kRowV / 2, kProj_h = kProj / 2;
        constexpr int kOffGate_h = kNH * (kHeadDim + kRel);
        const float* norms[3] = {full ? w.q_norm : w.attn_norm, full ? w.k_norm : w.attn_norm, full ? w.v_norm : w.attn_norm};
        const int n_in = full ? 3 : 1;
        const bool can_fp8_geom = (E == kWidth && rows >= 1 && rows <= kDecodeRows);
        const bool can_soa_geom = can_fp8_geom && rows <= opt_soa_dense_max_t_;
        const bool use_fp8_qkv = can_fp8_geom && opt_fp8_qkv() && w.proj_fp8 && w.proj_fp8_scale;
        const bool use_soa_qkv = can_soa_geom && !use_fp8_qkv && opt_soa_dense_ && w.proj_q8_soa != nullptr;
        const bool use_fp8_out = can_fp8_geom && opt_fp8_out() && w.out_fp8 && w.out_fp8_scale;
        const bool use_soa_out = can_soa_geom && !use_fp8_out && opt_soa_dense_ && w.out_q8_soa != nullptr;
        const bool fuse_qkv_prep = (use_fp8_qkv && opt_fp8_qkv_prep_ && rc.prep_scr != nullptr) ||
                                   (use_soa_qkv && opt_soa_qkv_prep_ && rc.prep_scr != nullptr);
        const bool use_direct_push = (use_fp8_out || use_soa_out) && opt_out_direct_push_;

        MixNorm mn;
        for (int i = 0; i < n_blocks; ++i) mn.st.s[mn.st.n++] = blocks[i];
        mn.st.s[mn.st.n++] = hid;
        mn.queries = w.attn_query;
        mn.eps = g_.rms_eps;
        if (!msgs) {
            if (!skip_in_mix) {
                for (int j = 0; j < n_in; ++j) {
                    mn.norm[j] = norms[j];
                    mn.q8[j] = use_fp8_qkv ? nullptr : rc.xq[j];
                    if (use_fp8_qkv) mn.norm_out_arr[j] = rc.nrm_qkv[j];
                }
                mix_norm(mn, n_in, rows, rc.stream);
            }
        } else {
            if (!skip_in_mix) {
                mn.mix_out = rc.mix;
                mn.out_stride = (int64_t) RE;
                mix_norm(mn, n_in, rows, rc.stream);
            }
            CtrlArgs ca;
            for (int s = 0; s < 3; ++s) {
                ca.dest[s] = rc.mix + (full ? s : 0) * RE;
                ca.msg[s] = msgs + s * RE;
                ca.down[s] = w.ctrl_down[s];
                ca.up[s] = w.ctrl_gf[s];
                ca.norm[s] = norms[s];
                ca.q8[s] = use_fp8_qkv ? nullptr : rc.xq[s];
                if (use_fp8_qkv) ca.norm_out_arr[s] = rc.nrm_qkv[s];
            }
            ca.scratch = rc.ctrl_scr;
            ca.rank = g_.gate_rank;
            ca.eps = g_.rms_eps;
            ca.fuse_mix = false;
            controllers(ca, 3, rows, rc.stream);
        }

        AttnPrep ap;
        float* yk = (!full && !msgs) ? (rc.y + kProjQ_h) : (rc.y + (size_t) rows * kProjQ_h);
        float* yv = (!full && !msgs) ? (rc.y + kProjQ_h + kProjKV_h) : (yk + (size_t) rows * kProjKV_h);
        ap.yq = rc.y;
        ap.yk = yk;
        ap.yv = yv;
        ap.ldq = (!full && !msgs) ? kProj_h : kProjQ_h;
        ap.ldk = ap.ldv = (!full && !msgs) ? kProj_h : kProjKV_h;
        ap.pos = rc.pos_d;
        ap.full = full;
        ap.k_conv = w.k_conv;
        ap.v_conv = w.v_conv;
        ap.q_scale = w.q_clip;
        ap.r_scale = w.r_clip;
        ap.qk_clip = g_.qk_clip;
        ap.rel_clip = g_.rel_clip;
        ap.eps = g_.rms_eps;
        ap.log_floor = g_.log_floor;
        ap.log_alpha = g_.log_alpha;
        ap.k_ring = c.k_ring;
        ap.v_ring = c.v_ring;
        ap.k_cache = c.k;
        ap.v_cache = c.v;
        ap.cap = c.cap;
        ap.fp8 = m_.cache_fp8();
        ap.q = rc.q;
        ap.r = rc.r;
        ap.sink = rc.sink;
        ap.kv_heads = kKvH;

        if (use_fp8_qkv) {
            const bool seg_inputs = full || (msgs != nullptr);
            fp8_qkv_prep_decode_hip(w.proj_fp8, w.proj_fp8_scale,
                                    rc.nrm_qkv[0], seg_inputs ? rc.nrm_qkv[1] : rc.nrm_qkv[0],
                                    seg_inputs ? rc.nrm_qkv[2] : rc.nrm_qkv[0],
                                    seg_inputs, ap, rows, fuse_qkv_prep, rc.prep_scr, rc.stream);
        } else if (use_soa_qkv) {
            const bool seg_inputs = full || (msgs != nullptr);
            q8_soa_qkv_prep_decode_hip(w.proj_q8_soa,
                                       rc.xq[0], seg_inputs ? rc.xq[1] : rc.xq[0], seg_inputs ? rc.xq[2] : rc.xq[0],
                                       seg_inputs, ap, rows, fuse_qkv_prep, rc.prep_scr, rc.stream);
        } else if (!full && !msgs) {
            q8_0_mmvq_chunked(w.proj, rc.xq[0], rc.y, E, kProj_h, rows, rc.stream);
        } else {
            bk::Q80Segments sg;
            sg.n = 3;
            sg.row0[0] = 0, sg.row0[1] = kRowK_h, sg.row0[2] = kRowV_h;
            sg.n_out[0] = kProjQ_h, sg.n_out[1] = sg.n_out[2] = kProjKV_h;
            sg.x[0] = rc.xq[0], sg.x[1] = rc.xq[1], sg.x[2] = rc.xq[2];
            sg.y[0] = rc.y, sg.y[1] = yk, sg.y[2] = yv;
            q8_0_mmvq_segments_chunked(w.proj, sg, E, rows, rc.stream);
        }

        AttnArgs aa;
        aa.q = rc.q;
        aa.r = rc.r;
        aa.sink = rc.sink;
        aa.rel_table = w.rel_table;
        aa.pos = rc.pos_d;
        aa.k_cache = c.k;
        aa.v_cache = c.v;
        aa.cap = c.cap;
        aa.fp8 = m_.cache_fp8();
        aa.window = c.ring ? g_.window : 0;
        aa.scale = 1.0f / std::sqrt((float) kHeadDim);
        aa.gate = ap.yq + kOffGate_h;
        aa.gate_ld = ap.ldq;
        aa.q8 = use_fp8_out ? nullptr : rc.xo;
        aa.kv_heads = kKvH;
#if defined(BASALT_HIP)
        const int64_t max_keys = c.ring ? std::min<int64_t>((int64_t) g_.window, full_keys) : full_keys;
#else
        const int64_t max_keys = c.ring ? (int64_t) g_.window : full_keys;
#endif
        if (fuse_qkv_prep) {
            attention_decode(aa, rows, max_keys, rc.att_scr, use_fp8_out ? rc.xo_f32 : nullptr, rc.stream);
        } else if (use_fp8_out) {
            decode_prepare(ap, rows, rc.stream);
            attention_decode(aa, rows, max_keys, rc.att_scr, rc.xo_f32, rc.stream);
        } else {
            attention_window(ap, aa, rows, max_keys, rc.att_scr, rc.stream);
        }
        if (use_fp8_out) {
            Fp8OutDirectPush push;
            if (use_direct_push) {
                const Tp2Comm::DirectPushTargets dt = comm().direct_push_targets(rc.rank, rows);
                push.enabled = true;
                for (int s = 0; s < 4; ++s) push.peer_slots[s] = dt.peer_pa1_in[s];
                push.seq_d = dt.pa1_seq_d;
                push.done_d = dt.pa1_done_d;
                push.peer_flag = dt.peer_pa1_flag;
                push.use_fp16 = dt.decode_fp16;
            }
            fp8_out_decode_hip(w.out_fp8, w.out_fp8_scale, rc.xo_f32, rc.o, kOutH, rows, push, rc.stream);
        } else if (use_soa_out) {
            Q8SoaOutDirectPush push;
            if (use_direct_push) {
                const Tp2Comm::DirectPushTargets dt = comm().direct_push_targets(rc.rank, rows);
                push.enabled = true;
                for (int s = 0; s < 4; ++s) {
                    push.peer_pa1_in[s] = dt.peer_pa1_in[s];
                    push.peer_tail[s] = dt.peer_tail[s];
                }
                push.pa1_seq_d = dt.pa1_seq_d;
                push.pa1_done_d = dt.pa1_done_d;
                push.peer_pa1_flag = dt.peer_pa1_flag;
                push.decode_fp16 = dt.decode_fp16;
            }
            q8_soa_out_decode_hip(w.out_q8_soa, rc.xo, rc.o, kOutH, rows, push, rc.stream);
        } else {
            q8_0_mmvq_chunked(w.out, rc.xo, rc.o, kOutH, E, rows, rc.stream);
        }
        if (rows > kDecodeRows) comm().allreduce_decode(rc.rank, rc.o, rc.o, rows * E, rc.stream);
        return use_direct_push;
    }

    void tp2_phase_b(const RankCtx& rc, const Visit& v, const float* hid, const float* const* blocks, int n_blocks,
                     const float* msgs, int rows, bool out_already_pushed) {
        const int l = v.layer;
        const LayerWeights& w = rc.rank ? m_.peer_layer(l) : m_.layer(l);
        const int E = g_.n_embd;
        const size_t RE = (size_t) rows * E;
        const VisitCache& c = (*rc.vc)[(size_t) v.slot];
        const bool use_fp8_moe = (E == kWidth && g_.n_ff_exp == 1152 && rows >= 1 && rows <= kDecodeRows) &&
                                 opt_fp8_moe_ && w.experts_fp8 && w.blob_table_fp8;

        const bool rep_ep2 = m_.tp2_replicated_experts();
        const unsigned long long* btab = use_fp8_moe ? w.blob_table_fp8 : w.blob_table;
        uint32_t* tally_ptr = rc.ex_tally ? (rc.ex_tally + (size_t) l * g_.n_expert) : nullptr;
        const bool router_geom_ok = rep_ep2 && E == 2304 && g_.n_expert == 128 &&
                                    g_.n_used <= 16 && rows >= 1 && rows <= kDecodeRows && rc.ex_done != nullptr;
        const bool fuse_ctrl_router = opt_fuse_router_ && router_geom_ok && (msgs != nullptr);
        const bool fuse_pa_router = opt_fuse_post_attn_router_ && router_geom_ok && (msgs == nullptr);
        const bool fused_router = fuse_ctrl_router || fuse_pa_router;
        RouterFuseArgs rf;
        if (fused_router) {
            rf.gate = w.router;
            rf.bias = w.router_bias;
            rf.k = g_.n_used;
            rf.weight_scale = g_.expert_scale;
            rf.blobs = btab;
            rf.rank = rc.rank;
            rf.logits = rc.rlog;
            rf.ids = rc.ids;
            rf.rw = rc.rw;
            rf.ptr = rc.ex_ptr;
            rf.start = rc.ex_start;
            rf.n_groups = rc.ex_ng;
            rf.dst = rc.ex_dst;
            rf.tok = rc.ex_tok;
            rf.owner_mask = rc.ex_owner;
            rf.done_cnt = rc.ex_done;
            rf.tally = tally_ptr;
            rf.rec_blobs = nullptr;
            rf.rec_n = nullptr;
            rf.bias_pct = 0;
            rf.moe_tail_tau = opt_flash_moe_tail_tau_;
            rf.moe_tail_rank = opt_flash_moe_tail_rank_;
            rf.moe_singleton_tau = opt_flash_moe_singleton_tau_;
            set_router_gate_bf16(rf, w.router_bf16);
        }

        PostAttn pa;
        pa.o = rc.o;
        pa.pos = rc.pos_d;
        pa.taps = w.attn_post_conv;
        pa.ring = c.a_ring;
        pa.hid = hid;
        pa.boundary = g_.boundary(l);
        pa.resid = rc.resid;
        for (int i = 0; i < n_blocks; ++i) pa.blocks[pa.n_blocks++] = blocks[i];
        pa.query = w.ffn_query;
        pa.norm = w.ffn_norm;
        pa.eps = g_.rms_eps;
        pa.q8 = use_fp8_moe ? nullptr : rc.xq[0];
        pa.norm_out = rc.nrm;
        if (msgs) pa.mix_out = rc.mix;
        const RouterFuseArgs* pa_rf = fuse_pa_router ? &rf : nullptr;
        if (rows == 1) comm().allreduce_post_attn_1row(rc.rank, pa, rc.stream, out_already_pushed, pa_rf);
        else if (rows <= kDecodeRows) comm().allreduce_post_attn_mrow(rc.rank, pa, rows, rc.stream, out_already_pushed, pa_rf);
        else post_attn(pa, rows, rc.stream);
        if (msgs) {
            CtrlArgs ca;
            ca.dest[0] = rc.mix;
            ca.msg[0] = msgs + 3 * RE;
            ca.down[0] = w.ctrl_down[3];
            ca.up[0] = w.ctrl_gf[3];
            ca.norm[0] = w.ffn_norm;
            ca.q8[0] = use_fp8_moe ? nullptr : rc.xq[0];
            ca.norm_out = rc.nrm;
            ca.scratch = rc.ctrl_scr;
            ca.rank = g_.gate_rank;
            ca.eps = g_.rms_eps;
            if (fuse_ctrl_router) {
                ca.router = rf;
                ca.fuse_router = true;
            }
            controllers(ca, 1, rows, rc.stream);
        }

        if (!fused_router) {
            if (rep_ep2 && E == 2304 && g_.n_expert == 128 && g_.n_used <= 16 && rows >= 1 && rows <= kDecodeRows) {
                launch_router_moe_plan_ep2_balanced(rc.nrm, w.router, w.router_bias, rows, g_.n_used, g_.n_expert,
                                                    g_.expert_scale, btab, rc.rank, rc.rlog, rc.ids, rc.rw, rc.ex_ptr,
                                                    rc.ex_start, rc.ex_ng, rc.ex_dst, rc.ex_tok, rc.ex_owner,
                                                    rc.ex_done, rc.stream, tally_ptr, nullptr, nullptr,
                                                    opt_flash_moe_tail_tau_, opt_flash_moe_tail_rank_,
                                                    opt_flash_moe_singleton_tau_, w.router_bf16);
            } else {
                bk::RouterArgs ra;
                ra.n_expert = g_.n_expert;
                ra.n_embd = E;
                ra.k = g_.n_used;
                ra.weight_scale = g_.expert_scale;
                ra.gate = bk::RouterGate::Sigmoid;
                bk::router(rc.nrm, w.router, w.router_bias, rows, ra, rc.rlog, rc.ids, rc.rw, rc.stream);
                if (rep_ep2) {
                    moe_plan_ep2_balanced(rc.ids, rows, g_.n_used, g_.n_expert, btab, rc.rank, rc.ex_ptr, rc.ex_start,
                                          rc.ex_ng, rc.ex_dst, rc.ex_tok, rc.ex_owner, rc.stream, tally_ptr, nullptr,
                                          nullptr);
                } else {
                    moe_plan(rc.ids, rows, g_.n_used, g_.n_expert, btab, rc.ex_ptr, rc.ex_start, rc.ex_ng, rc.ex_dst,
                             rc.ex_tok, rc.stream, tally_ptr, nullptr, nullptr);
                }
            }
        }
        const int pairs = rows * g_.n_used;
        const int n_local_ex = rep_ep2 ? g_.n_expert : (rc.rank ? m_.tp2_n1_experts() : m_.tp2_n0_experts());
        const int grid_groups = std::min(pairs, n_local_ex);
        if (use_fp8_moe) {
            fp8_moe_coda_decode_hip(rc.ex_ptr, rc.ex_start, rc.ex_ng, rc.ex_dst, rc.ex_tok,
                                    grid_groups, pairs, rc.nrm, rc.ex_scr, rc.ex_rows,
                                    g_.gate_softcap, g_.up_softcap, rc.stream);
        } else if (w.nvfp4_soa_) {
            nvfp4_soa_moe_decode_hip(rc.ex_ptr, rc.ex_start, rc.ex_ng, rc.ex_dst, rc.ex_tok,
                                     grid_groups, pairs, rc.xq[0], rc.ex_scr, rc.ex_rows,
                                     g_.gate_softcap, g_.up_softcap, rc.stream);
        } else {
            bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, g_.n_ff_exp);
            L.gate_softcap = g_.gate_softcap;
            L.up_softcap = g_.up_softcap;
            bk::native_expert_grouped(L, rc.ex_ptr, rc.ex_start, rc.ex_ng, rc.ex_dst, rc.ex_tok,
                                      grid_groups, pairs, rc.xq[0], rc.ex_scr, rc.ex_rows, rc.stream);
        }
    }

    bool prepare_tp2_next_mn(const RankCtx& rc, size_t si, int rows, int head, bool tapped_rank,
                             MixNorm& next_mn, int& next_n_out, bool& fused_final_head) const {
        next_mn = MixNorm{};
        next_n_out = 0;
        if (!opt_tp2_fuse_moe_mix_ || g_.n_embd != kWidth || rows < 1 || rows > kDecodeRows) return false;
        const size_t RE = (size_t) rows * (size_t) g_.n_embd;
        if (si + 1 < walk_.steps.size()) {
            const Step& nx = walk_.steps[si + 1];
            const Visit& nv = g_.visits[(size_t) nx.visit];
            const int nl = nv.layer;
            const LayerWeights& nw = rc.rank ? m_.peer_layer(nl) : m_.layer(nl);
            const bool n_full = !g_.swa[(size_t) nl];
            const int n_out = n_full ? 3 : 1;
            const float* n_norms[3] = {n_full ? nw.q_norm : nw.attn_norm,
                                       n_full ? nw.k_norm : nw.attn_norm,
                                       n_full ? nw.v_norm : nw.attn_norm};
            for (int i = 0; i < nx.n_blocks; ++i) next_mn.st.s[next_mn.st.n++] = rc.role[(int) nx.blocks[i]];
            next_mn.st.s[next_mn.st.n++] = rc.role[(int) nx.hid];
            next_mn.queries = nw.attn_query;
            next_mn.eps = g_.rms_eps;
            if (!nx.msgs) {
                const bool n_fp8_qkv = opt_fp8_qkv() && nw.proj_fp8 && nw.proj_fp8_scale;
                for (int j = 0; j < n_out; ++j) {
                    next_mn.norm[j] = n_norms[j];
                    next_mn.q8[j] = n_fp8_qkv ? nullptr : rc.xq[j];
                    if (n_fp8_qkv) next_mn.norm_out_arr[j] = rc.nrm_qkv[j];
                }
            } else {
                next_mn.mix_out = rc.mix;
                next_mn.out_stride = (int64_t) RE;
            }
            next_n_out = n_out;
            return true;
        }
        if (tp2_should_fuse_final_head(head)) {
            for (int i = 0; i < walk_.n_blocks; ++i) next_mn.st.s[next_mn.st.n++] = rc.role[(int) walk_.blocks[i]];
            next_mn.st.s[next_mn.st.n++] = rc.role[(int) walk_.final_hid];
            next_mn.queries = rc.rank ? m_.output_query_peer() : m_.output_query();
            next_mn.norm[0] = rc.rank ? m_.output_norm_peer() : m_.output_norm();
            next_mn.q8[0] = rc.xq[0];
            next_mn.norm_out = tapped_rank ? dspark_.tap(kDsTargets - 1) : rc.fin;
            next_mn.eps = g_.rms_eps;
            next_n_out = 1;
            fused_final_head = true;
        }
        return false;
    }

    void tp2_phase_c(const RankCtx& rc, const Visit& v, float* out, float* tap, int rows,
                     const MixNorm* next_mn = nullptr, int next_n_out = 0) {
        const LayerWeights& w = rc.rank ? m_.peer_layer(v.layer) : m_.layer(v.layer);
        const VisitCache& c = (*rc.vc)[(size_t) v.slot];
        const uint32_t* owner_mask = (m_.tp2_replicated_experts() || m_.tp2_asym_experts()) ? rc.ex_owner : nullptr;
        if (next_mn != nullptr && next_n_out >= 1 && next_n_out <= 3) {
            comm().allreduce_moe_postconv_mix_norm_decode(
                rc.rank, rc.ex_rows, rc.rw, rc.ids, rows, g_.n_used, rc.pos_d, w.ffn_post_conv, c.m_ring, rc.resid,
                out, tap, *next_mn, next_n_out, rc.stream, owner_mask);
        } else {
            comm().allreduce_moe_postconv_decode(rc.rank, rc.ex_rows, rc.rw, rc.ids, rows, g_.n_used, rc.pos_d,
                                                w.ffn_post_conv, c.m_ring, rc.resid, out, tap, rc.stream,
                                                owner_mask);
        }
    }

    void tp2_final_head_rank0_pre(int rows, int head, bool tapped, bool skip_head_mix = false,
                                  bool commit_dspark = true, int head_mode = 0, int head_top_k = 0) {
        const int E = g_.n_embd;
        const int first = (tapped || skip_head_mix) ? 0 : rows - head, n_fin = rows - first;
        if (!skip_head_mix) {
            MixNorm hn;
            for (int i = 0; i < walk_.n_blocks; ++i) hn.st.s[hn.st.n++] = buf(walk_.blocks[i]) + (size_t) first * E;
            hn.st.s[hn.st.n++] = buf(walk_.final_hid) + (size_t) first * E;
            hn.queries = m_.output_query();
            hn.norm[0] = m_.output_norm();
            hn.q8[0] = xq_[0];
            hn.norm_out = tapped ? dspark_.tap(kDsTargets - 1) : fin_;
            hn.eps = g_.rms_eps;
            mix_norm(hn, 1, n_fin, stream_);
        }
        if (head > 0) {
            const size_t q8_row = (size_t) E / 32 * 36;
            const uint8_t* x_head = (const uint8_t*) xq_[0] + (size_t) (rows - head - first) * q8_row;
            if (head_mode != 0 && head_xq_ != nullptr) {
                cudaMemcpyAsync(head_xq_, x_head, (size_t) head * q8_row, cudaMemcpyDeviceToDevice, stream_);
            }
            if (head_mode == 2 && m_.head_2bit() != nullptr && m_.head_q8_soa() != nullptr && head_scr_ != nullptr) {
                q8_soa_head_screen_decode_hip(m_.head_2bit(), m_.head_q8_soa(), x_head, logits_, E,
                                              (int) m_.head_v0(), head, head_top_k, opt_flash_screen_margin_,
                                              g_.logit_softcap, g_.n_vocab, 0, head_scr_, stream_);
            } else if (head_mode == 1 && m_.head_q8_p() != nullptr && m_.head_q8_soa() != nullptr &&
                       head_scr_ != nullptr) {
                q8_soa_head_two_stage_decode_hip(m_.head_q8_p(), m_.head_q8_soa(), x_head, logits_, E,
                                                 (int) m_.head_v0(), head, head_top_k, g_.logit_softcap, g_.n_vocab,
                                                 0, head_scr_, stream_);
            } else if (opt_tp2_head_fuse_scatter_) {
                if (opt_soa_head_ && head <= opt_soa_dense_max_t_ && m_.head_q8_soa() != nullptr) {
                    q8_soa_head_scatter_decode_hip(
                        m_.head_q8_soa(), x_head, logits_, E, (int) m_.head_v0(), head, g_.logit_softcap, g_.n_vocab,
                        0, stream_);
                } else {
                    q8_0_mmvq_softcap_scatter_chunked(
                        m_.head(), x_head, logits_, E, (int) m_.head_v0(), head, g_.logit_softcap, g_.n_vocab, 0,
                        stream_);
                }
            } else {
                q8_0_mmvq_chunked(m_.head(), x_head, logits_p0_, E, (int) m_.head_v0(), head, stream_);
                comm().head_store_rank0(logits_p0_, logits_, head, (int) m_.head_v0(), g_.n_vocab, g_.logit_softcap,
                                       stream_);
            }
        }
        if (tapped && commit_dspark) dspark_.commit(pos_d_, rows, stream_);
    }

    void tp2_final_head_rank1(int rows, int head, bool skip_head_mix = false, int head_mode = 0, int head_top_k = 0) {
        if (head <= 0) return;
        const int E = g_.n_embd;
        const int first = rows - head;
        if (!skip_head_mix) {
            MixNorm hn;
            for (int i = 0; i < walk_.n_blocks; ++i) hn.st.s[hn.st.n++] = peer_.role[(int) walk_.blocks[i]] + (size_t) first * E;
            hn.st.s[hn.st.n++] = peer_.role[(int) walk_.final_hid] + (size_t) first * E;
            hn.queries = m_.output_query_peer();
            hn.norm[0] = m_.output_norm_peer();
            hn.q8[0] = peer_.xq[0];
            hn.norm_out = peer_.fin;
            hn.eps = g_.rms_eps;
            mix_norm(hn, 1, head, peer_.stream);
        }
        const size_t q8_row = (size_t) E / 32 * 36;
        const uint8_t* x_head = (const uint8_t*) peer_.xq[0] + (size_t) (skip_head_mix ? first : 0) * q8_row;
        if (head_mode != 0 && peer_.head_xq != nullptr) {
            cudaMemcpyAsync(peer_.head_xq, x_head, (size_t) head * q8_row, cudaMemcpyDeviceToDevice, peer_.stream);
        }
        if (head_mode == 2 && m_.head_peer_2bit() != nullptr && m_.head_peer_q8_soa() != nullptr &&
            peer_.head_scr != nullptr) {
            q8_soa_head_screen_decode_hip(m_.head_peer_2bit(), m_.head_peer_q8_soa(), x_head, logits_, E,
                                          (int) m_.head_v1(), head, head_top_k, opt_flash_screen_margin_,
                                          g_.logit_softcap, g_.n_vocab, (int) m_.head_v0(), peer_.head_scr,
                                          peer_.stream);
            comm().head_signal_rank1(logits_, head, (int) m_.head_v0(), (int) m_.head_v1(), g_.n_vocab, peer_.stream);
        } else if (head_mode == 1 && m_.head_peer_q8_p() != nullptr && m_.head_peer_q8_soa() != nullptr &&
                   peer_.head_scr != nullptr) {
            q8_soa_head_two_stage_decode_hip(m_.head_peer_q8_p(), m_.head_peer_q8_soa(), x_head, logits_, E,
                                             (int) m_.head_v1(), head, head_top_k, g_.logit_softcap, g_.n_vocab,
                                             (int) m_.head_v0(), peer_.head_scr, peer_.stream);
            comm().head_signal_rank1(logits_, head, (int) m_.head_v0(), (int) m_.head_v1(), g_.n_vocab, peer_.stream);
        } else if (opt_tp2_head_fuse_scatter_) {
            if (opt_soa_head_ && head <= opt_soa_dense_max_t_ && m_.head_peer_q8_soa() != nullptr) {
                q8_soa_head_scatter_decode_hip(
                    m_.head_peer_q8_soa(), x_head, logits_, E, (int) m_.head_v1(), head, g_.logit_softcap, g_.n_vocab,
                    (int) m_.head_v0(), peer_.stream);
            } else {
                q8_0_mmvq_softcap_scatter_chunked(
                    m_.head_peer(), x_head, logits_, E, (int) m_.head_v1(), head, g_.logit_softcap, g_.n_vocab,
                    (int) m_.head_v0(), peer_.stream);
            }
            comm().head_signal_rank1(logits_, head, (int) m_.head_v0(), (int) m_.head_v1(), g_.n_vocab, peer_.stream);
        } else {
            q8_0_mmvq_chunked(m_.head_peer(), x_head, peer_.logits_p1, E, (int) m_.head_v1(), head, peer_.stream);
            comm().head_push_rank1(peer_.logits_p1, logits_, head, (int) m_.head_v0(), (int) m_.head_v1(), g_.n_vocab,
                                  g_.logit_softcap, peer_.stream);
        }
    }

    void tp2_step_msgs(const RankCtx& rc, const Step& s, int rows) {
        const size_t RE = (size_t) rows * (size_t) g_.n_embd;
        const int core = g_.loop_end - g_.loop_start;
        MixNorm mm;
        mm.st.s[mm.st.n++] = rc.role[(int) s.bank[0]];
        mm.st.s[mm.st.n++] = rc.role[(int) s.bank[1]];
        mm.queries = rc.rank ? m_.msg_queries_peer() : m_.msg_queries();
        mm.mix_out = rc.msg;
        mm.out_stride = (int64_t) RE;
        mix_norm(mm, core * kStreams, rows, rc.stream);
    }

    void visits_and_head_tp2_lockstep(int rows, int head, int64_t full_keys, bool embed_in_graph, int head_mode,
                                      int head_top_k) {
        bk::PdlScope pdl(true);
        const RankCtx r0 = rank_ctx(0), r1 = rank_ctx(1);
        const int E = g_.n_embd;
        const size_t RE = (size_t) rows * E;
        if (embed_in_graph) {
            cudaSetDevice(dev0_);
            bk::iq_embed_rows(kTypeBF16, m_.embedding(), (size_t) E * 2, tok_d_, rows, E, emb_, stream_);
            bk::rms_norm_rows(emb_, m_.embed_norm(), rows, E, g_.rms_eps, buf(Buf::X0), stream_);
            cudaSetDevice(dev1_);
            bk::iq_embed_rows(kTypeBF16, m_.embedding_peer(), (size_t) E * 2, peer_.tok_d, rows, E, peer_.emb, peer_.stream);
            bk::rms_norm_rows(peer_.emb, m_.embed_norm_peer(), rows, E, g_.rms_eps, peer_.role[(int) Buf::X0], peer_.stream);
            cudaSetDevice(dev0_);
        }
        const float *blocks0[kMaxMix], *blocks1[kMaxMix];
        bool tapped_in = false;
        const bool tapped = dspark_.on();
        bool skip_in_mix0 = false, skip_in_mix1 = false;
        bool fused_final_head0 = false, fused_final_head1 = false;
        for (size_t si = 0; si < walk_.steps.size(); ++si) {
            const Step& s = walk_.steps[si];
            const Visit& v = g_.visits[(size_t) s.visit];
            const float *msgs0 = nullptr, *msgs1 = nullptr;
            if (s.msgs) {
                if (v.layer == g_.loop_start) {
                    cudaSetDevice(dev0_);
                    tp2_step_msgs(r0, s, rows);
                    cudaSetDevice(dev1_);
                    tp2_step_msgs(r1, s, rows);
                }
                const size_t off = (size_t) (v.layer - g_.loop_start) * kStreams * RE;
                msgs0 = r0.msg + off;
                msgs1 = r1.msg + off;
            }
            for (int i = 0; i < s.n_blocks; ++i) {
                blocks0[i] = r0.role[(int) s.blocks[i]];
                blocks1[i] = r1.role[(int) s.blocks[i]];
            }
            cudaSetDevice(dev0_);
            if (int k = dspark_.slot_of_visit(s.visit); k >= 0 && !tapped_in)
                cudaMemcpyAsync(dspark_.tap(k), buf(s.hid), RE * 4, cudaMemcpyDeviceToDevice, stream_);
            float* tap = nullptr;
            if (si + 1 < walk_.steps.size()) {
                const Step& nx = walk_.steps[si + 1];
                if (int k = dspark_.slot_of_visit(nx.visit); k >= 0 && nx.hid == s.out) tap = dspark_.tap(k);
            }
            tapped_in = tap != nullptr;

            MixNorm next_mn0, next_mn1;
            int next_n_out0 = 0, next_n_out1 = 0;
            const bool skip_next0 =
                prepare_tp2_next_mn(r0, si, rows, head, tapped, next_mn0, next_n_out0, fused_final_head0);
            const bool skip_next1 =
                prepare_tp2_next_mn(r1, si, rows, head, false, next_mn1, next_n_out1, fused_final_head1);

            const bool pushed0 =
                tp2_phase_a(r0, v, r0.role[(int) s.hid], blocks0, s.n_blocks, msgs0, rows, full_keys, skip_in_mix0);
            cudaSetDevice(dev1_);
            const bool pushed1 =
                tp2_phase_a(r1, v, r1.role[(int) s.hid], blocks1, s.n_blocks, msgs1, rows, full_keys, skip_in_mix1);

            cudaSetDevice(dev0_);
            tp2_phase_b(r0, v, r0.role[(int) s.hid], blocks0, s.n_blocks, msgs0, rows, pushed0);
            cudaSetDevice(dev1_);
            tp2_phase_b(r1, v, r1.role[(int) s.hid], blocks1, s.n_blocks, msgs1, rows, pushed1);

            cudaSetDevice(dev0_);
            tp2_phase_c(r0, v, r0.role[(int) s.out], tap, rows, next_n_out0 ? &next_mn0 : nullptr, next_n_out0);
            cudaSetDevice(dev1_);
            tp2_phase_c(r1, v, r1.role[(int) s.out], nullptr, rows, next_n_out1 ? &next_mn1 : nullptr, next_n_out1);

            skip_in_mix0 = skip_next0;
            skip_in_mix1 = skip_next1;
        }
        if (head <= 0 && !tapped) {
            cudaSetDevice(dev0_);
            return;
        }
        cudaSetDevice(dev0_);
        tp2_final_head_rank0_pre(rows, head, tapped, fused_final_head0, /*commit_dspark=*/true, head_mode, head_top_k);
        if (head > 0) {
            cudaSetDevice(dev1_);
            tp2_final_head_rank1(rows, head, fused_final_head1, head_mode, head_top_k);
            cudaSetDevice(dev0_);
            comm().head_wait_rank0(stream_);
        }
        cudaSetDevice(dev0_);
    }

    void visits_and_head_tp2_rank(int rank, int rows, int head, int64_t full_keys, bool embed_in_graph, int head_mode,
                                  int head_top_k) {
        bk::PdlScope pdl(true);
        const RankCtx rc = rank_ctx(rank);
        const int E = g_.n_embd;
        const size_t RE = (size_t) rows * E;
        if (embed_in_graph) {
            if (rank == 0) {
                bk::iq_embed_rows(kTypeBF16, m_.embedding(), (size_t) E * 2, tok_d_, rows, E, emb_, stream_);
                bk::rms_norm_rows(emb_, m_.embed_norm(), rows, E, g_.rms_eps, buf(Buf::X0), stream_);
            } else {
                bk::iq_embed_rows(kTypeBF16, m_.embedding_peer(), (size_t) E * 2, peer_.tok_d, rows, E, peer_.emb, peer_.stream);
                bk::rms_norm_rows(peer_.emb, m_.embed_norm_peer(), rows, E, g_.rms_eps, peer_.role[(int) Buf::X0], peer_.stream);
            }
        }
        const float* blocks[kMaxMix];
        bool tapped_in = false;
        const bool tapped = (rank == 0) && dspark_.on();
        bool skip_in_mix = false;
        bool fused_final_head = false;
        for (size_t si = 0; si < walk_.steps.size(); ++si) {
            const Step& s = walk_.steps[si];
            const Visit& v = g_.visits[(size_t) s.visit];
            const float* msgs = nullptr;
            if (s.msgs) {
                if (v.layer == g_.loop_start) tp2_step_msgs(rc, s, rows);
                msgs = rc.msg + (size_t) (v.layer - g_.loop_start) * kStreams * RE;
            }
            for (int i = 0; i < s.n_blocks; ++i) blocks[i] = rc.role[(int) s.blocks[i]];
            float* tap = nullptr;
            if (rank == 0) {
                if (int k = dspark_.slot_of_visit(s.visit); k >= 0 && !tapped_in)
                    cudaMemcpyAsync(dspark_.tap(k), buf(s.hid), RE * 4, cudaMemcpyDeviceToDevice, stream_);
                if (si + 1 < walk_.steps.size()) {
                    const Step& nx = walk_.steps[si + 1];
                    if (int k = dspark_.slot_of_visit(nx.visit); k >= 0 && nx.hid == s.out) tap = dspark_.tap(k);
                }
                tapped_in = tap != nullptr;
            }
            MixNorm next_mn;
            int next_n_out = 0;
            const bool skip_next = prepare_tp2_next_mn(rc, si, rows, head, tapped, next_mn, next_n_out, fused_final_head);
            const bool pushed = tp2_phase_a(rc, v, rc.role[(int) s.hid], blocks, s.n_blocks, msgs, rows, full_keys, skip_in_mix);
            tp2_phase_b(rc, v, rc.role[(int) s.hid], blocks, s.n_blocks, msgs, rows, pushed);
            tp2_phase_c(rc, v, rc.role[(int) s.out], tap, rows, next_n_out ? &next_mn : nullptr, next_n_out);
            skip_in_mix = skip_next;
        }
        if (rank == 0) {
            if (head <= 0 && !tapped) return;
            tp2_final_head_rank0_pre(rows, head, tapped, fused_final_head, /*commit_dspark=*/true, head_mode,
                                     head_top_k);
            if (head > 0) comm().head_wait_rank0(stream_);
        } else {
            tp2_final_head_rank1(rows, head, fused_final_head, head_mode, head_top_k);
        }
    }
#endif

    // Launches only: the visits, then the head. Each kernel may start while the one before it finishes (it waits for it
    // before reading what it wrote), so a product streams its first weights during the glue before it.
    void body(int rows, int head, int64_t full_keys, bool embed_in_graph, int head_mode, int head_top_k) {
        ra_on_ = pf_on_ = false;
        visits_and_head(rows, head, full_keys, embed_in_graph, head_mode, head_top_k);
        if (ra_on_) {   // the side streams join the window's
            cudaEventRecord(ra_join_, ra_st_);
            cudaStreamWaitEvent(stream_, ra_join_, 0);
        }
        if (pf_on_) {
            cudaEventRecord(pf_join_, pf_st_);
            cudaStreamWaitEvent(stream_, pf_join_, 0);
        }
    }

    void visits_and_head(int rows, int head, int64_t full_keys, bool embed_in_graph, int head_mode, int head_top_k) {
        bk::PdlScope pdl(true);
        const int E = g_.n_embd;
        const size_t RE = (size_t) rows * E;
        if (embed_in_graph) {
            bk::iq_embed_rows(kTypeBF16, m_.embedding(), (size_t) E * 2, tok_d_, rows, E, emb_, stream_);
            bk::rms_norm_rows(emb_, m_.embed_norm(), rows, E, g_.rms_eps, buf(Buf::X0), stream_);
        }
        const float* blocks[kMaxMix];
        bool tapped_in = false;   // the visit's input rows were written to its drafter tap by the visit before
        bool skip_in_mix = false;
        bool fused_final_head = false;
        const bool tapped = dspark_.on();   // DSPARK HOOK: the drafter reads every row's final normed state
        for (size_t si = 0; si < walk_.steps.size(); ++si) {
            const Step& s = walk_.steps[si];
            const Visit& v = g_.visits[(size_t) s.visit];
            const float* msgs = nullptr;
            if (s.msgs) {
                const int core = g_.loop_end - g_.loop_start;
                if (v.layer == g_.loop_start) {   // a pass's messages, every core layer's four streams, from its bank
                    MixNorm mm;
                    mm.st.s[mm.st.n++] = buf(s.bank[0]);
                    mm.st.s[mm.st.n++] = buf(s.bank[1]);
                    mm.queries = m_.msg_queries();
                    mm.mix_out = msg_;
                    mm.out_stride = (int64_t) RE;
                    mix_norm(mm, core * kStreams, rows, stream_);
                }
                msgs = msg_ + (size_t) (v.layer - g_.loop_start) * kStreams * RE;
            }
            for (int i = 0; i < s.n_blocks; ++i) blocks[i] = buf(s.blocks[i]);
            if (int k = dspark_.slot_of_visit(s.visit); k >= 0 && !tapped_in)   // DSPARK HOOK: the visit's input rows
                cudaMemcpyAsync(dspark_.tap(k), buf(s.hid), RE * 4, cudaMemcpyDeviceToDevice, stream_);
            // the next visit's tap, when its input is this visit's output, is written by this visit's last kernel
            float* tap = nullptr;
            if (si + 1 < walk_.steps.size()) {
                const Step& nx = walk_.steps[si + 1];
                if (int k = dspark_.slot_of_visit(nx.visit); k >= 0 && nx.hid == s.out) tap = dspark_.tap(k);
            }
            tapped_in = tap != nullptr;
            MixNorm next_mn;
            const MixNorm* next_mn_ptr = nullptr;
            int next_n_out = 0;
            bool skip_next_in_mix = false;
#if defined(BASALT_HIP)
            if (E == kWidth && rows >= 1 && rows <= kDecodeRows) {
                if (si + 1 < walk_.steps.size()) {
                    const Step& nx = walk_.steps[si + 1];
                    if (!nx.msgs) {
                        const Visit& nv = g_.visits[(size_t) nx.visit];
                        const int nl = nv.layer;
                        const LayerWeights& nw = m_.layer(nl);
                        const bool n_full = !g_.swa[(size_t) nl];
                        const int n_out = n_full ? 3 : 1;
                        const bool n_fp8_qkv = opt_fp8_qkv() && nw.proj_fp8 && nw.proj_fp8_scale;
                        const float* n_norms[3] = {n_full ? nw.q_norm : nw.attn_norm,
                                                   n_full ? nw.k_norm : nw.attn_norm,
                                                   n_full ? nw.v_norm : nw.attn_norm};
                        for (int i = 0; i < nx.n_blocks; ++i) next_mn.st.s[next_mn.st.n++] = buf(nx.blocks[i]);
                        next_mn.st.s[next_mn.st.n++] = buf(nx.hid);
                        next_mn.queries = nw.attn_query;
                        next_mn.eps = g_.rms_eps;
                        for (int j = 0; j < n_out; ++j) {
                            next_mn.norm[j] = n_norms[j];
                            next_mn.q8[j] = n_fp8_qkv ? nullptr : xq_[j];
                            if (n_fp8_qkv) next_mn.norm_out_arr[j] = nrm_qkv_[j];
                        }
                        next_mn_ptr = &next_mn;
                        next_n_out = n_out;
                        skip_next_in_mix = true;
                    }
                } else if ((head > 0 || tapped) && (tapped || head == rows)) {
                    for (int i = 0; i < walk_.n_blocks; ++i) next_mn.st.s[next_mn.st.n++] = buf(walk_.blocks[i]);
                    next_mn.st.s[next_mn.st.n++] = buf(walk_.final_hid);
                    next_mn.queries = m_.output_query();
                    next_mn.norm[0] = m_.output_norm();
                    next_mn.q8[0] = xq_[0];
                    next_mn.norm_out = tapped ? dspark_.tap(kDsTargets - 1) : fin_;
                    next_mn.eps = g_.rms_eps;
                    next_mn_ptr = &next_mn;
                    next_n_out = 1;
                    fused_final_head = true;
                }
            }
#endif
            run_layer(v, buf(s.hid), blocks, s.n_blocks, msgs, rows, full_keys, buf(s.out), tap,
                      skip_in_mix, next_mn_ptr, next_n_out);
            skip_in_mix = skip_next_in_mix;
        }
        if (head <= 0 && !tapped) return;
        // the final normed state over the last `head` rows (every row for the drafter), then the head over the last `head`
        const int first = tapped ? 0 : rows - head, n_fin = rows - first;
        if (!fused_final_head) {
            MixNorm hn;
            for (int i = 0; i < walk_.n_blocks; ++i) hn.st.s[hn.st.n++] = buf(walk_.blocks[i]) + (size_t) first * E;
            hn.st.s[hn.st.n++] = buf(walk_.final_hid) + (size_t) first * E;
            hn.queries = m_.output_query();
            hn.norm[0] = m_.output_norm();
            hn.q8[0] = xq_[0];
            hn.norm_out = tapped ? dspark_.tap(kDsTargets - 1) : fin_;
            hn.eps = g_.rms_eps;
            mix_norm(hn, 1, n_fin, stream_);
        }
        if (tapped) dspark_.commit(pos_d_, rows, stream_);   // DSPARK HOOK: the rows' context for the drafter
        if (head <= 0) return;
        const size_t q8_row = (size_t) E / 32 * 36;   // the head's rows' q8_1 blocks follow the rows before them
#if defined(BASALT_HIP)
        if (g_.logit_softcap > 0.f) {
            const uint8_t* x_head = (const uint8_t*) xq_[0] + (size_t) (rows - head - first) * q8_row;
            if (head_mode != 0 && head_xq_ != nullptr) {
                cudaMemcpyAsync(head_xq_, x_head, (size_t) head * q8_row, cudaMemcpyDeviceToDevice, stream_);
            }
            if (head_mode == 2 && m_.head_2bit() != nullptr && m_.head_q8_soa() != nullptr && head_scr_ != nullptr) {
                q8_soa_head_screen_decode_hip(m_.head_2bit(), m_.head_q8_soa(), x_head, logits_, E, g_.n_vocab, head,
                                              head_top_k, opt_flash_screen_margin_, g_.logit_softcap, g_.n_vocab, 0,
                                              head_scr_, stream_);
            } else if (head_mode == 1 && m_.head_q8_p() != nullptr && m_.head_q8_soa() != nullptr &&
                       head_scr_ != nullptr) {
                q8_soa_head_two_stage_decode_hip(m_.head_q8_p(), m_.head_q8_soa(), x_head, logits_, E, g_.n_vocab,
                                                 head, head_top_k, g_.logit_softcap, g_.n_vocab, 0, head_scr_,
                                                 stream_);
            } else if (opt_soa_head_ && head <= opt_soa_dense_max_t_ && m_.head_q8_soa() != nullptr) {
                q8_soa_head_scatter_decode_hip(
                    m_.head_q8_soa(), x_head, logits_, E, g_.n_vocab, head, g_.logit_softcap, g_.n_vocab, 0, stream_);
            } else {
                q8_0_mmvq_softcap_scatter_chunked(
                    m_.head(), x_head, logits_, E, g_.n_vocab, head, g_.logit_softcap, g_.n_vocab, 0, stream_);
            }
        } else {
            q8_0_mmvq_chunked(m_.head(), (const uint8_t*) xq_[0] + (size_t) (rows - head - first) * q8_row, logits_, E, g_.n_vocab, head,
                              stream_);
            softcap(logits_, head, g_.n_vocab, g_.n_vocab, g_.logit_softcap, stream_);
        }
#else
        (void) head_mode;
        (void) head_top_k;
        q8_0_mmvq_chunked(m_.head(), (const uint8_t*) xq_[0] + (size_t) (rows - head - first) * q8_row, logits_, E, g_.n_vocab, head,
                          stream_);
        softcap(logits_, head, g_.n_vocab, g_.n_vocab, g_.logit_softcap, stream_);
#endif
    }

    bool check(std::string& err) {
        const cudaError_t e0 = cudaGetLastError();
        cudaError_t e1 = cudaSuccess;
#if defined(BASALT_HIP)
        if (tp2_) {
            cudaSetDevice(dev1_);
            e1 = cudaGetLastError();
            cudaSetDevice(dev0_);
        }
#endif
        const cudaError_t e = e0 != cudaSuccess ? e0 : e1;
        if (e != cudaSuccess) {
            err = std::string("CUDA: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }

    bool device_bias(float*& dev, const float* host, std::string& err) {
        const size_t bytes = (size_t) g_.n_vocab * sizeof(float);
        if (dev == nullptr) {
            bool ok = true;
            dev = (float*) alloc(bytes, ok);
            if (!ok) {
                cudaGetLastError();
                err = "out of device memory for a logit bias";
                return false;
            }
        }
        if (cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "the logit bias upload failed";
            return false;
        }
        return true;
    }

    bool pick(const model::DecodeRequest& r, int t0, int rows, std::string& err,
              cudaStream_t custom_stream = nullptr, bool sync = true) {
        cudaStream_t st = custom_stream ? custom_stream : stream_;
        bk::SamplerParams sp;
        if (r.sampling) sp = *r.sampling;
        else sp.greedy = true;
        if (!r.sampling) sp.temperature = 0.f;
        sp.counter += (uint64_t) t0;
        sp.logit_bias = bias_on_ ? d_bias_ : nullptr;
        history_len_ = r.history != nullptr ? r.history_len : 0;
        if (history_len_ > 0) {   // the penalties' history of each row of the window
            const size_t n = (size_t) kMaxRows * history_len_;
            if (d_hist_len_ < n) {
                bool ok = true;
                d_hist_ = (int32_t*) alloc(n * 4, ok);
                if (!ok) {
                    cudaGetLastError();
                    err = "out of device memory for the sampling history";
                    return false;
                }
                d_hist_len_ = n;
            }
            cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice, st);
        }
        sampling_ = sp;
        bk::sample_tokens(active_logits(), rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st);
        picks_.assign((size_t) rows, 0);
        if (cudaMemcpyAsync(picks_.data(), pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            (sync && cudaStreamSynchronize(st) != cudaSuccess)) {
            err = "the pick failed";
            return false;
        }
        return true;
    }

    InklingModel& m_;
    const Geometry& g_;
    int dev0_ = 0;
    struct BatchGraphKey {
        int n = 0;
        bool want_head = false;
        int head_mode = 0;
        int head_top_k = 0;
        bool tapped = false;
        std::array<uintptr_t, kMaxRows> sess{};
        std::array<uint8_t, kMaxRows> t{};
        std::array<int64_t, kMaxRows> fk{};
        bool operator<(const BatchGraphKey& o) const {
            return std::tie(n, want_head, head_mode, head_top_k, tapped, sess, t, fk) <
                   std::tie(o.n, o.want_head, o.head_mode, o.head_top_k, o.tapped, o.sess, o.t, o.fk);
        }
    };
    static constexpr size_t kMaxBatchGraphs = 128;
#if defined(BASALT_HIP)
    static bool dspark_peer_launch_cb(void* ctx, int peer_dev, void* peer_stream, void* graph_exec) {
        auto* self = static_cast<Session*>(ctx);
        if (!self || peer_dev != self->dev1_ || !self->opt_tp2_par_launch_) return false;
        return self->par_launch_.submit_raw(static_cast<cudaGraphExec_t>(graph_exec),
                                            static_cast<cudaStream_t>(peer_stream));
    }
    bool opt_fp8_qkv() const { return opt_fp8_dense_ == 1 || opt_fp8_dense_ == 2; }
    bool opt_fp8_out() const { return opt_fp8_dense_ == 1 || opt_fp8_dense_ == 3; }

    struct PeerState {
        cudaStream_t stream = nullptr;
        std::vector<void*> bufs;
        std::vector<VisitCache> vc;
        std::map<uint64_t, core::CapturedGraph> graphs;
        std::map<BatchGraphKey, core::CapturedGraph> batch_graphs;
        float* role[kBufs] = {};
        float* emb = nullptr;
        float *mix = nullptr, *msg = nullptr, *ctrl_scr = nullptr, *nrm = nullptr;
        float *y = nullptr, *q = nullptr, *r = nullptr, *sink = nullptr, *o = nullptr, *resid = nullptr, *fin = nullptr;
        void* att_scr = nullptr;
        void* xq[3] = {};
        void* xo = nullptr;
        float* xo_f32 = nullptr;
        float* nrm_qkv[3] = {};
        void* prep_scr = nullptr;
        float *rlog = nullptr, *rw = nullptr;
        int32_t* ids = nullptr;
        unsigned long long* ex_ptr = nullptr;
        int32_t *ex_start = nullptr, *ex_ng = nullptr, *ex_dst = nullptr, *ex_tok = nullptr;
        void* ex_scr = nullptr;
        float* ex_rows = nullptr;
        uint32_t* ex_owner = nullptr;
        int32_t* ex_done = nullptr;
        float* moe_part = nullptr;
        float* logits_p1 = nullptr;
        void* head_scr = nullptr;
        void* head_xq = nullptr;
        uint32_t* ex_tally = nullptr;
        unsigned long long* rec_blobs = nullptr;
        int32_t* rec_n = nullptr;
        int32_t *io_d = nullptr, *tok_d = nullptr, *pos_d = nullptr;
        cudaEvent_t stage_ev[kStage] = {};
    };
    bool tp2_ = false;
    int dev1_ = -1;
    int opt_fp8_dense_ = 0;
    bool opt_fp8_qkv_prep_ = true;
    bool opt_soa_dense_ = true;
    int opt_soa_dense_max_t_ = 4;
    bool opt_soa_qkv_prep_ = true;
    bool opt_out_direct_push_ = false;
    bool opt_fp8_moe_ = true;
    bool opt_fuse_router_ = true;
    bool opt_fuse_post_attn_router_ = false;
    bool opt_tp2_head_fuse_scatter_ = true;
    bool opt_soa_head_ = true;
    bool opt_tp2_fuse_moe_mix_ = true;
    bool opt_tp2_par_launch_ = false;
    bool opt_two_stage_head_ = true;
    bool opt_flash_screen_head_ = false;
    float opt_flash_screen_margin_ = 4.0f;
    float opt_flash_moe_tail_tau_ = 0.0f;
    int opt_flash_moe_tail_rank_ = 5;
    float opt_flash_moe_singleton_tau_ = 0.0f;
    void* head_scr_ = nullptr;
    void* head_xq_ = nullptr;
    ParPeerLaunch par_launch_;
    Tp2Comm local_comm_;
    bool use_shared_comm_ = false;
    Tp2Comm& comm() { return use_shared_comm_ ? shared_->comm : local_comm_; }
    PeerState peer_;
    cudaEvent_t draft_ev1_ = nullptr;
    float* xo_f32_ = nullptr;
    float* nrm_qkv_[3] = {};
    void* prep_scr_ = nullptr;
    float* moe_part_ = nullptr;
    float* logits_p0_ = nullptr;
    uint32_t* ex_owner_ = nullptr;
    int32_t* ex_done_ = nullptr;
#endif
    cudaStream_t stream_ = nullptr;
    cudaEvent_t draft_ev0_ = nullptr;
    std::vector<void*> bufs_, pinned_;
    KvXferStaging* kv_staging_ = nullptr;
    bool opt_tp2_fast_kv_xfer_ = true;
    bool opt_batch_graphs_ = true;
    int opt_batch_rows_ = kMaxRows;
    float* d_qprob_ = nullptr;
    std::vector<VisitCache> vc_;
    std::shared_ptr<SharedPromptState> shared_;
    float* own_tap_ = nullptr;
    int own_tap_rows_ = 0;
    DsparkHook dspark_;                      // DSPARK HOOK
    bool peer_dspark_attached_ = false;
    std::unique_ptr<Dflash2Batch> df2_batch_;
    Walk walk_;
    std::map<uint64_t, core::CapturedGraph> graphs_;   // by window shape: rows, head rows, the full visits' launch bound
    std::set<uint64_t> direct_;                        // the shapes whose first window has run
    std::map<BatchGraphKey, core::CapturedGraph> batch_graphs_;
    std::map<BatchGraphKey, uint64_t> batch_graph_lru_;
    uint64_t batch_graph_tick_ = 0;
    std::set<BatchGraphKey> batch_seen_;
    float* role_[kBufs] = {};
    float* emb_ = nullptr;
    float *mix_ = nullptr, *msg_ = nullptr, *ctrl_scr_ = nullptr, *nrm_ = nullptr, *y_ = nullptr;
    float *q_ = nullptr, *r_ = nullptr, *sink_ = nullptr, *o_ = nullptr, *resid_ = nullptr, *fin_ = nullptr;
    void* att_scr_ = nullptr;
    void* xq_[3] = {};                       // the products' q8_1 inputs of the hidden width
    void* xo_ = nullptr;                     // the output projection's
    float *rlog_ = nullptr, *rw_ = nullptr;
    int32_t* ids_ = nullptr;
    unsigned long long* ex_ptr_ = nullptr;
    int32_t *ex_start_ = nullptr, *ex_ng_ = nullptr, *ex_dst_ = nullptr, *ex_tok_ = nullptr;
    void* ex_scr_ = nullptr;
    float *ex_rows_ = nullptr, *logits_ = nullptr;
    uint32_t* ex_tally_ = nullptr;           // [layer][expert] the card's running count of each expert's lookups
    unsigned long long* rec_blobs_ = nullptr;   // [visit][kAheadExperts] the experts each visit took in the last window
    int32_t* rec_n_ = nullptr;                  // [visit] how many
    cudaStream_t ra_st_ = nullptr;              // the side stream (the read-ahead, the guesses), its fork and join events
    cudaEvent_t ra_ev_ = nullptr, ra_join_ = nullptr, gs_ev_ = nullptr;   // gs_ev_: a guess is in
    bool ra_on_ = false;
    static constexpr int kGuessExperts = 8;     // the experts a window's guess requests a visit (rows x kGuessExperts / rows)
    static constexpr int kGuessRows = 2;        // the widest window guessed (wider ones keep the read-ahead)
    float* nrm1_ = nullptr;                     // [visit][kGuessRows][E] a guessed window's MLP inputs, a visit each
    int32_t* gs_ids_ = nullptr;                 // [visit][kGuessExperts] the guessed experts
    float *gs_log_ = nullptr, *gs_w_ = nullptr; // the guess's router scratch
    uint32_t* pf_sink_ = nullptr;               // the prefetch's keep-alive word
    cudaStream_t pf_st_ = nullptr;              // the guesses' prefetch stream, its fork and join events
    cudaEvent_t pf_ev_ = nullptr, pf_join_ = nullptr;
    bool pf_on_ = false;
    std::vector<uint32_t> tally_h_;
#if defined(BASALT_HIP)
    std::vector<uint32_t> peer_tally_h_;
#endif
    ResidentExpertMap map_;
    int64_t lookups_ = 0;                    // decode's routed lookups so far
    // the full visits' caches, each on its visit's card (elastic_card_), back their first backed_ cells from the card's KV pool
    std::vector<std::unique_ptr<core::ElasticArray>> elastic_;
    std::vector<int> elastic_card_;
    int64_t backed_ = 0;
    int32_t *pick_ = nullptr, *io_d_ = nullptr, *tok_d_ = nullptr, *pos_d_ = nullptr, *io_h_ = nullptr;
    cudaEvent_t stage_ev_[kStage] = {};
    uint64_t stage_n_ = 0;
    std::vector<int32_t> picks_;
    std::vector<int32_t> hist_;
    float *d_bias_ = nullptr, *d_mask_ = nullptr, *lp_ = nullptr;
    bool bias_on_ = false;
    int32_t* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0;
    bk::SamplerParams sampling_;
    float* active_logits() const { return batch_logits_ ? batch_logits_ : logits_; }

    int head_rows_ = 0;
    bool head_pruned_ = false;
    int head_mode_last_ = 0;
    float* batch_logits_ = nullptr;
};

}  // namespace

std::unique_ptr<model::ModelSession> make_session(InklingModel& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::inkling2
