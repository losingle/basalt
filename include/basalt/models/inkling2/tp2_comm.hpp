// include/basalt/models/inkling2/tp2_comm.hpp - Dual-R9700 P2P AllReduce & head logits synchronization primitives.
#pragma once

#include "basalt/models/inkling2/kernels.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::models::inkling2 {

struct MixNorm;
struct PostAttn;
struct RouterFuseArgs;

/// Per-row ring buffer and slot-local row index for multi-slot batched post-conv AllReduce kernels.
struct BatchRingDesc {
    float* ring[kDecodeRows] = {};
    uint8_t row_in_slot[kDecodeRows] = {};
};

/// Reusable dual-GPU communicator for Inkling 2 TP2 + EP2 over PCIe P2P (`gfx1201`).
/// Decode transfers and barrier flags use `hipDeviceMallocUncached` device-local VRAM with a non-posted P2P read-back
/// fence before release flag stores so both direct execution and `hipGraph` capture/replay are race-free across
/// separate PCIe Root Ports.
struct Tp2Comm {
    static constexpr int kTp2Blocks = 9;
    static constexpr int kDecodeArBlocks = 2;
    static constexpr int kP2pBands = 4;

    int dev[2] = {-1, -1};
    float* peer_in[2][4] = {};        ///< [rank][slot] device-local uncached P2P receive buffers
    uint32_t* flag[2] = {};           ///< [rank] device-local uncached AllReduce barrier flags (`kTp2Blocks * 16` words)
    float* pa1_in[2][4] = {};         ///< [rank][slot] device-local uncached P2P buffers for fused PostAttn AR (1..kDecodeRows)
    uint32_t* pa1_flag[2] = {};       ///< [rank] device-local uncached barrier flags for fused PostAttn AR (`kDecodeRows * 16` words)
    float* moe_in[2][4] = {};         ///< [rank][slot] device-local uncached P2P buffers for multi-block MoE postconv AR (`T=2..8`)
    float* moe_loc[2][4] = {};        ///< [rank][slot] device-local uncached local row staging for multi-block MoE postconv AR (`T=2..8`)
    uint32_t* moe_flag[2] = {};       ///< [rank] device-local uncached 1-ack barrier flag for multi-block MoE postconv AR
    uint32_t* head_flag = nullptr;    ///< `dev[0]` device-local uncached flag for rank 1 -> rank 0 logits push
    uint32_t* seq_d[2] = {};          ///< per-GPU per-block monotonic barrier counters `[kTp2Blocks]`
    uint32_t* pa1_seq_d[2] = {};      ///< per-GPU `[seq, done_cnt]` counters for fused PostAttn AR
    uint32_t* moe_seq_d[2] = {};      ///< per-GPU `[seq, done_cnt]` counters for multi-block MoE postconv AR
    uint32_t* head_seq_d[2] = {};     ///< per-GPU monotonic head sync counter

    float* prefill_recv[2][2] = {};      ///< [rank][ping-pong slot] FP32 prefill P2P receive buffers
    uint16_t* prefill_s16[2][2] = {};    ///< [rank][slot] FP16 send/local staging
    uint16_t* prefill_r16[2][2] = {};    ///< [rank][slot] FP16 receive staging
    int8_t* prefill_sq8[2][2] = {};      ///< [rank][slot] Q8 SoA local codes
    int8_t* prefill_rq8[2][2] = {};      ///< [rank][slot] Q8 SoA received codes
    uint16_t* prefill_sd8[2][2] = {};    ///< [rank][slot] Q8 SoA local FP16 scales
    uint16_t* prefill_rd8[2][2] = {};    ///< [rank][slot] Q8 SoA received FP16 scales
    void* ev_copy[2][2] = {};            ///< [rank][slot] P2P copy completion event per GPU
    void* ev_done[2][2] = {};            ///< [rank][slot] buffer-consume completion event
    void* p2p_stream[2] = {};            ///< [rank] non-blocking P2P push stream
    void* ev_ready[2][2] = {};           ///< [rank][slot] compute stream ready -> p2p_stream
    void* ev_band[2][2][kP2pBands] = {}; ///< [rank][slot][band] band push completion event
    bool ev_done_armed[2] = {false, false};
    uint64_t prefill_seq = 0;
    bool ok = false;
    bool decode_fp16 = true;
    bool moe_mrow = true;
    bool prefill_pipe = false;

    enum class PrefillArMode { Fp32, Fp16, Q8 };

    Tp2Comm() = default;
    Tp2Comm(const Tp2Comm&) = delete;
    Tp2Comm& operator=(const Tp2Comm&) = delete;
    ~Tp2Comm();

    bool init(int dev0, int dev1, int max_decode_floats, int max_prefill_floats, std::string& err);
    void close();

    struct DirectPushTargets {
        float* peer_pa1_in[4] = {};        ///< peer's 4 uncached P2P receive slots (`pa1_in[1 - rank][0..3]`)
        const uint32_t* peer_tail[4] = {}; ///< non-posted P2P read-back ack addresses for each slot (for `rows`)
        uint32_t* pa1_seq_d = nullptr;     ///< local sequence counter (`pa1_seq_d[rank]`)
        uint32_t* pa1_done_d = nullptr;    ///< local CTA arrive counter (`pa1_seq_d[rank] + 1`)
        uint32_t* peer_pa1_flag = nullptr; ///< peer release flag (`pa1_flag[1 - rank]`)
        bool decode_fp16 = true;           ///< true when multi-row (`rows > 1`) P2P payload uses FP16
    };

    /// Returns `#6B` direct-push P2P targets for `fp8_out_decode_hip` on `rank` and `rows` (1..kDecodeRows).
    DirectPushTargets direct_push_targets(int rank, int rows = 1) const;

    /// Decode P2P AllReduce (`src == dst` safe; 100% hipGraph-capturable). Caller's active device must be `dev[rank]`.
    void allreduce_decode(int rank, const float* src, float* dst, int n_floats, void* stream);

    /// Fused 1-row Attention Output P2P AllReduce + 4-tap post-conv + resid + ring + mix_norm (`hipGraph`-capturable).
    /// When `router` is non-null (and `pa.mix_out == nullptr`), fuses 64-CTA 128-expert router + EP2 LPT planner.
    void allreduce_post_attn_1row(int rank, const PostAttn& pa, void* stream, bool already_pushed = false,
                                  const RouterFuseArgs* router = nullptr);

    /// Fused multi-row (1..kDecodeRows) Attention Output P2P AllReduce + 4-tap post-conv + resid + ring + mix_norm (`hipGraph`-capturable).
    /// When `router` is non-null (and `pa.mix_out == nullptr`), fuses 64-CTA 128-expert router + EP2 LPT planner.
    void allreduce_post_attn_mrow(int rank, const PostAttn& pa, int rows, void* stream, bool already_pushed = false,
                                  const RouterFuseArgs* router = nullptr);

    /// Fused multi-slot (1..kDecodeRows) Attention Output P2P AllReduce + 4-tap post-conv (with per-row ring/slot
    /// boundaries via `BatchRingDesc`) + resid + ring + mix_norm (`hipGraph`-capturable).
    void allreduce_post_attn_batch(int rank, const PostAttn& pa, const BatchRingDesc& br, int rows, void* stream,
                                   bool already_pushed = false, const RouterFuseArgs* router = nullptr);

    /// Fused EP2 combine + 2-block decode P2P AllReduce + 4-tap FFN post-conv + resid + ring + optional tap (`hipGraph`-capturable).
    void allreduce_moe_postconv_decode(int rank, const float* ex_rows, const float* rw, const int32_t* ids,
                                       int rows, int k, const int32_t* pos, const float* taps, float* ring,
                                       const float* resid, float* out, float* tap, void* stream,
                                       const uint32_t* owner_mask = nullptr);

    /// Fused EP2 combine + multi-slot P2P AllReduce + 4-tap FFN post-conv (with per-row ring/slot boundaries via
    /// `BatchRingDesc`) + resid + ring + optional tap (`hipGraph`-capturable).
    void allreduce_moe_postconv_batch(int rank, const float* ex_rows, const float* rw, const int32_t* ids,
                                      const BatchRingDesc& br, int rows, int k, const int32_t* pos, const float* taps,
                                      const float* resid, float* out, float* tap, void* stream,
                                      const uint32_t* owner_mask = nullptr);

    /// Fused EP2 combine + multi-block 1-ack decode P2P AllReduce + 4-tap FFN post-conv + resid + ring + tap +
    /// next-visit `mix_norm` (`rows == 1..kDecodeRows`, `n_out == 1..3`, `hipGraph`-capturable).
    void allreduce_moe_postconv_mix_norm_decode(int rank, const float* ex_rows, const float* rw, const int32_t* ids,
                                                int rows, int k, const int32_t* pos, const float* taps, float* ring,
                                                const float* resid, float* out, float* tap, const MixNorm& mn,
                                                int n_out, void* stream, const uint32_t* owner_mask = nullptr);

    /// Rank 0 softcap + scatter of its compact logits `[head_rows][v0]` into `gpu0_logits[head_rows][n_vocab]`.
    void head_store_rank0(const float* logits0_compact, float* gpu0_logits, int head_rows, int v0, int n_vocab,
                          float softcap_val, void* stream0);

    /// Rank 1 softcap + P2P push of `[head_rows][v1]` into `gpu0_logits[r * n_vocab + v0 ..]` + coherent signal.
    void head_push_rank1(const float* logits1_compact, float* gpu0_logits, int head_rows, int v0, int v1, int n_vocab,
                         float softcap_val, void* stream1);

    /// Rank 1 coherent P2P flush + signal on `head_flag` after direct-scattered head logits writes (`hipGraph`-capturable).
    void head_signal_rank1(const float* gpu0_logits, int head_rows, int v0, int v1, int n_vocab, void* stream1);

    /// Rank 0 spin-wait on `head_flag` (`hipGraph`-capturable).
    void head_wait_rank0(void* stream0);

    /// Symmetric prefill AllReduce across `buf0` (`dev[0]`, `s0`) and `buf1` (`dev[1]`, `s1`).
    void allreduce_prefill(float* buf0, float* buf1, int n_floats, void* s0, void* s1, bool use_fp16);

    /// Symmetric prefill P2P AllReduce fused with 4-tap post_conv, residual add, and race-free ring store.
    void allreduce_prefill_postconv(const float* buf0, const float* buf1, const int32_t* pos0, const int32_t* pos1,
                                    const float* taps0, const float* taps1, float* ring0, float* ring1,
                                    const float* add0, const float* add1, int rows, float* out0, float* out1,
                                    void* s0, void* s1, PrefillArMode mode);

    /// Fused EP2 combine + symmetric prefill P2P AllReduce + 4-tap FFN post_conv + residual add + race-free ring store.
    void allreduce_prefill_moe_postconv(const float* gu0, const float* gu1, const float* rw0, const float* rw1,
                                        const int32_t* ids0, const int32_t* ids1, const uint32_t* owner0,
                                        const uint32_t* owner1, int rows, int k, const int32_t* pos0, const int32_t* pos1,
                                        const float* taps0, const float* taps1, float* ring0, float* ring1,
                                        const float* add0, const float* add1, float* out0, float* out1,
                                        void* s0, void* s1, PrefillArMode mode, bool gu_fp16 = false);
};

/// Returns true when the final-head MixNorm may be fused into the last MoE post-conv step.
/// Fusion depends solely on `head > 0`, never on `tapped_rank`, to preserve TP2 rank symmetry.
inline bool tp2_should_fuse_final_head(int head) { return head > 0; }

/// Allocates `hipDeviceMallocUncached` device memory on the current HIP device (returns nullptr on failure).
void* tp2_alloc_uncached(size_t bytes);
/// Frees device memory allocated via `tp2_alloc_uncached` or `cudaMalloc`.
void tp2_free_dev(void* p);

}  // namespace basalt::models::inkling2
