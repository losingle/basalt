// include/basalt/models/inkling2/tp2_comm.hpp - Dual-R9700 P2P AllReduce & head logits synchronization primitives.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::models::inkling2 {

/// Reusable dual-GPU communicator for Inkling 2 TP2 + EP2 over PCIe P2P (`gfx1201`).
/// Small decode payloads use `hipDeviceMallocUncached` ping-pong receive buffers and `hipHostMallocCoherent` atomic
/// flags so both direct execution and `hipGraph` capture/replay remain 100% coherent without L2 staleness.
struct Tp2Comm {
    int dev[2] = {-1, -1};
    float* peer_in[2][4] = {};        ///< [rank][slot] uncached P2P receive buffers
    uint32_t* flag_host = nullptr;    ///< coherent pinned host flags (cacheline separated)
    uint32_t* flag[2] = {};           ///< AllReduce barrier flags for rank 0 and rank 1
    uint32_t* head_flag = nullptr;    ///< independent coherent flag for rank 1 -> rank 0 logits push
    uint32_t* seq_d[2] = {};          ///< per-GPU monotonic barrier counter
    uint32_t* head_seq_d[2] = {};     ///< per-GPU monotonic head sync counter

    float* prefill_recv[2][2] = {};      ///< [rank][ping-pong slot] FP32 prefill P2P receive buffers
    uint16_t* prefill_s16[2][2] = {};    ///< [rank][slot] FP16 send staging
    uint16_t* prefill_r16[2][2] = {};    ///< [rank][slot] FP16 receive staging
    void* ev_copy[2][2] = {};            ///< [rank][slot] P2P copy completion event per GPU
    void* ev_done[2][2] = {};            ///< [rank][slot] buffer-consume completion event
    bool ev_done_armed[2] = {false, false};
    uint64_t prefill_seq = 0;
    bool ok = false;

    Tp2Comm() = default;
    Tp2Comm(const Tp2Comm&) = delete;
    Tp2Comm& operator=(const Tp2Comm&) = delete;
    ~Tp2Comm();

    bool init(int dev0, int dev1, int max_decode_floats, int max_prefill_floats, std::string& err);
    void close();

    /// Decode P2P AllReduce (`src == dst` safe; 100% hipGraph-capturable). Caller's active device must be `dev[rank]`.
    void allreduce_decode(int rank, const float* src, float* dst, int n_floats, void* stream);

    /// Rank 0 softcap + scatter of its compact logits `[head_rows][v0]` into `gpu0_logits[head_rows][n_vocab]`.
    void head_store_rank0(const float* logits0_compact, float* gpu0_logits, int head_rows, int v0, int n_vocab,
                          float softcap_val, void* stream0);

    /// Rank 1 softcap + P2P push of `[head_rows][v1]` into `gpu0_logits[r * n_vocab + v0 ..]` + coherent signal.
    void head_push_rank1(const float* logits1_compact, float* gpu0_logits, int head_rows, int v0, int v1, int n_vocab,
                         float softcap_val, void* stream1);

    /// Rank 0 spin-wait on `head_flag` (`hipGraph`-capturable).
    void head_wait_rank0(void* stream0);

    /// Symmetric prefill AllReduce across `buf0` (`dev[0]`, `s0`) and `buf1` (`dev[1]`, `s1`).
    void allreduce_prefill(float* buf0, float* buf1, int n_floats, void* s0, void* s1, bool use_fp16);
};

/// Allocates `hipDeviceMallocUncached` device memory on the current HIP device (returns nullptr on failure).
void* tp2_alloc_uncached(size_t bytes);
/// Frees device memory allocated via `tp2_alloc_uncached` or `cudaMalloc`.
void tp2_free_dev(void* p);

}  // namespace basalt::models::inkling2
