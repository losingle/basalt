// src/models/inkling2/dspark.hpp - Inkling 2's DSpark drafter (the checkpoint's mtp.safetensors, the pack's dspark.*
// tensors): three dense layers over a block of the anchor and seven mask rows, reading context keys and values made from
// the target's features, then a recurrent Markov head over the target's head. The inference reference is vLLM's
// inkling2 DSpark draft (vllm/models/inkling2/nvidia/dspark.py); llama.cpp's DSpark graph for Inkling 2 agrees.
//
// What the target leaves (the tap): for every position it runs, the inputs of its visits 5, 23 and 41 (in walk order: layer
// 5, the loop's layer 11 in pass 1, its layer 17 in pass 2) and its final normed state. Every row of every forward goes in
// (commit), accepted or not: a block overwrites the cells of the positions it covers, so a rejected row's are never read.
//
//   context   mix_l = rms(sum_k softmax(fuse[l])_k f_k) * dflare_norm[l] for draft layer l, and the Markov head's
//             f = rms(sum_k softmax(fuse[3])_k f_k) * markov.dflare_norm. Position p's keys and values in layer l:
//             k = rope(rms_head(k_ctx mix_l) * k_ctx_norm, p), v = v_ctx mix_l, into the layer's cache at cell p.
//   block     anchor `a` (the target's pick, not yet run) at position p, rows p .. p + 7: x0 = rms(embed(a)) * embed_norm
//             (the target's normed embedding), x1..7 = mask_embed. Each layer: y = attn_norm(x); q, k, v of y, q and k
//             normed per head (q_norm, k_norm) and rotated at their rows' positions (NeoX, theta 1e6); the block's keys and
//             values go to the cache at cells p .. p + 7; every row attends the layer's context ([p - window, p) in a
//             sliding-window layer, [0, p) in the full one) and all eight block rows, scale 1/sqrt(128); x += o_proj;
//             x += down(silu(gate(z)) * up(z)), z = post_attention_norm(x). h = norm(x).
//   head      draft i (from block row i + 1) in turn: c_i = rnn_b + W_h h_{i+1} + W_f f (f of the row at p - 1);
//             raw = c_i + W_sp [state ; w1[prev]] (state 0 and prev = a before draft 0); gate = sigmoid(raw[0:256]),
//             state = gate * state + (1 - gate) * tanh(raw[256:512]), latent = tanh(raw[512:768]);
//             logits = softcap30(head(h_{i+1}) + fold latent + fold_b), fold = head x hidden_out and fold_b = head x
//             hidden_out's bias made once at load; the draft is the first argmax and its chance the softmax probability.
//             The argmax is screened by 2-bit copies of the head and the fold (dspark_head_pick): the head term of all
//             the drafts in one pass over its copy, the fold term per draft, the rows near the best rescored exactly.
//
// Numerics: the projections are the pack's BF16 rounded to Q8_0 as they load; the block's (q, k, v, o, gate, up, down) are
// then rounded on to NVFP4 planes and run on the window gemm over bf16 rows (fused: q, k and v one call, gate and up one
// with SwiGLU, o and down adding into the residual), the context's k and v stay Q8_0 over q8_1 rows; the head is the
// target's own Q8_0 head, the recurrence's small products stay BF16 with fp32 activations, and the rest is fp32. The
// reference rounds to bf16 at every step; a draft only changes the speed (the target verifies every row).
#pragma once

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/elastic_array.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/inkling2/dspark_kernels.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/program/options.hpp"
#include "models/inkling2/pack.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::inkling2 {

class Dflash2Weights;
class Dflash2Hook;
class Dflash2Batch;

constexpr int kDsMaxLayers = 4;

struct DsparkLayer {
    void *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;            ///< NVFP4 planes (Q8_0 until finish())
    void *gate = nullptr, *up = nullptr, *down = nullptr;                        ///< NVFP4 planes (Q8_0 until finish())
    float* fp4_scale = nullptr;                                                  ///< the planes' FP32 scales [7]: q k v o gate up down
    void *kv_ctx = nullptr, *k_ctx = nullptr, *v_ctx = nullptr;                  ///< Q8_0 (k_ctx and v_ctx contiguous in kv_ctx)
    float *attn_norm = nullptr, *post_norm = nullptr, *dflare_norm = nullptr;    ///< [width]
    float *q_norm = nullptr, *k_norm = nullptr, *k_ctx_norm = nullptr;           ///< [head width]
    bool local = false;
};

struct alignas(16) DsMeta {
    int32_t anchor = 0;
    int32_t pos = 0;
    int32_t stop_flag = 0;
    int32_t made = 0;
    float cutoff[kDsDrafts] = {};
};

struct alignas(16) DsPeerTop64 {
    float2 cand[64];   ///< up to 64 (score, global_row_as_float) candidates from GPU 1
    float2 part;       ///< (M_1, E_1) collapsed partition sum of GPU 1's tiles
    int32_t cnt;       ///< valid candidate count in cand[0..cnt)
    int32_t pad;
};

#if defined(BASALT_HIP)
struct alignas(16) DsHeadActRow {
    int32_t xi[kWidth / 4];           ///< 72 x 8 int32 q8_1 codes (16-byte aligned per group)
    float xdxs[(kWidth / 32) * 2];    ///< 72 x {xdd, xs} pairs (8-byte aligned per group)
};
struct alignas(16) DsFoldAct {
    int32_t xi[kDsRank / 4];          ///< 8 x 8 int32 q8_1 codes (16-byte aligned per group)
    float xdxs[(kDsRank / 32) * 2];   ///< 8 x {xdd, xs} pairs (8-byte aligned per group)
};
#endif

/// The drafter's weights on the main card, and what it shares with the target.
class DsparkWeights {
public:
    DsparkWeights();
    ~DsparkWeights();
    /// After the start's reads have landed: the recurrence's projection split, the head folds made from the target's
    /// Q8_0 head (`head`, n_vocab rows), and the target's embedding (BF16 rows, device-readable) and embedding norm noted.
    model::Result finish(const void* head, const uint16_t* embedding, const float* embed_norm, void* stream,
                         float target_eps = 1e-6f);
    const void* head_screen() const { return head_sc; }
#if defined(BASALT_HIP)
    model::Result init_peer(int dev0, int dev1);
    bool peer_ready() const { return peer_dev_ >= 0 && head_sc_peer_ != nullptr && fold_sc_peer_ != nullptr; }
    int peer_dev() const { return peer_dev_; }
    int tiles0() const { return tiles0_; }
    int tiles1() const { return tiles1_; }
    const void* head_sc_peer() const { return head_sc_peer_; }
    const void* fold_sc_peer() const { return fold_sc_peer_; }
    const float* fold_bp_peer() const { return fold_bp_peer_; }
#endif
    uint64_t bytes() const;
    DsHead head_args() const;
    std::unique_ptr<Dflash2Weights> df2;

    DsparkGeometry geo;
    int n_vocab = 0;
    float logit_softcap = 30.f;
    std::vector<DsparkLayer> layer;
    float *norm = nullptr, *mask = nullptr, *markov_norm = nullptr, *rnn_b = nullptr, *out_b = nullptr;
    float* alpha = nullptr;              ///< softmax(fuse_weight) [kDsMixes][kDsTargets]
    uint16_t* w1 = nullptr;              ///< BF16 [n_vocab][rank], mapped host memory (a step reads one row)
    uint16_t* rnn_w = nullptr;           ///< BF16 [3 rank][2 rank + 2 width], as loaded; freed by finish()
    uint16_t *w_sp = nullptr, *w_h = nullptr, *w_f = nullptr;   ///< its columns, split by finish()
    uint16_t* out_w = nullptr;           ///< BF16 [width][rank]
    void* fold = nullptr;                ///< Q8_0 [n_vocab][rank]
    float* fold_b = nullptr;             ///< [n_vocab]
    float* fold_bp = nullptr;            ///< fold_b in the screen's row order
    void *head_sc = nullptr, *fold_sc = nullptr;   ///< the head's and the fold's 2-bit copies (the draft head's screen)
    const void* head = nullptr;          ///< the target's Q8_0 head [n_vocab][width]
    const uint16_t* embedding = nullptr; ///< the target's BF16 embedding rows
    const float* embed_norm = nullptr;

private:
    friend model::Result dspark_plan(const Pack&, core::LoadPlan&, int, int, std::unique_ptr<DsparkWeights>&);
    void* dev(size_t bytes, bool& ok);
    void* mapped(size_t bytes, bool& ok);   ///< mapped host memory; the device's pointer to it
    std::vector<void*> allocs_, pinned_;
#if defined(BASALT_HIP)
    int peer_dev_ = -1;
    int tiles0_ = 0, tiles1_ = 0;
    void* head_sc_peer_ = nullptr;
    void* fold_sc_peer_ = nullptr;
    float* fold_bp_peer_ = nullptr;
    std::vector<void*> peer_allocs_;
#endif
    uint64_t bytes_ = 0;
    bool finished_ = false;
};

/// The pack's drafter queued onto `reads` (file `file`, device `device`): `out` stays null when the pack has none. An error
/// when it has one this engine does not run.
model::Result dspark_plan(const Pack& pack, core::LoadPlan& reads, int file, int device, std::unique_ptr<DsparkWeights>& out);

/// The device bytes a session's drafter holds of its own (its rings and its steps' scratch; 0 without a drafter), the shared
/// tap and its full layers' caches aside.
uint64_t dspark_session_bytes(const Pack& pack);
/// The KV pool bytes the drafter's full layers of one session take at `positions` positions, each cache's allocation
/// granules of `gran` bytes counted whole (0 for a drafter without per-position cells); `int8`: its full layers' int8 caches.
uint64_t dspark_pool_bytes(const Pack& pack, int64_t positions, uint64_t gran, bool int8, int card = 0,
                           bool tp2 = false, bool fp8 = false);
/// The tap of `tap_rows` rows: the target's features of a call's rows, which every session's commit reads (one shared).
uint64_t dspark_tap_bytes(int tap_rows);

class DsparkBatch;

/// What a session holds of the drafter: the tap the target fills, the drafter's caches and scratch, and the calls the session
/// forwards. Without a drafter every call does nothing and draft_begin says the model has none.
class DsparkHook {
public:
    DsparkHook();
    ~DsparkHook();
    /// `w` null: no drafter. `context` the session's positions; `tap_rows` the most rows one forward fills the tap with.
    /// `dump` (--diag-dump's directory, may be empty): every committed run's features and the first blocks' outputs (their
    /// final rows, every draft's logits, the drafts) go to dspark.bin there in order, to replay against a reference.
    /// `tap`: the shared tap of `tap_rows` rows (dspark_tap_bytes). The full layers' caches reserve the context and back
    /// nothing at start, growing with the target's (ensure).
    /// `int8`: the full layers' K and V by the int8 cache's quantization rule (with --kv int8), in the drafter's own dense layout; the rings stay fp16.
    bool init(const DsparkWeights* w, const Geometry& g, int64_t context, int tap_rows, float* tap, const std::string& dump,
              bool int8, std::string& err, int dev0 = 0, int peer_dev = -1, void* peer_stream = nullptr,
              bool target_kv_fp8 = false);
#if defined(BASALT_HIP)
    bool attach_peer(int dev0, int peer_dev, void* peer_stream, std::string& err);
    using PeerLaunchFn = bool (*)(void* ctx, int peer_dev, void* peer_stream, void* graph_exec);
    void set_peer_launcher(PeerLaunchFn fn, void* ctx);
#endif
    bool on() const { return w_ != nullptr || df2_ != nullptr; }
    bool is_dflash2() const { return df2_ != nullptr; }
    Dflash2Hook* dflash2_hook() { return df2_.get(); }
    /// The tap slot visit `visit` fills with its input rows, or -1.
    int slot_of_visit(int visit) const;
    /// Slot k's rows (fp32, kWidth each, contiguous): slots 0..2 the visits' inputs, slot 3 the final normed state.
    float* tap(int slot) const { return tap_ + (size_t) slot * tap_rows_ * kWidth; }
    float* tap_base() const { return tap_; }
    int tap_rows() const { return tap_rows_; }
    void use_tap(float* tap, int rows);
    struct PromptScratch {
        float* mix = nullptr;         ///< [3][rows][kWidth]
        float* kb = nullptr;          ///< [rows][kKvHeads * kHeadDim]
        float* vb = nullptr;          ///< [rows][kKvHeads * kHeadDim]
        void* xq = nullptr;           ///< MMQ q8_1 rows for [rows][kWidth]
        int32_t* pos3 = nullptr;      ///< [rows][3]
        const int32_t* bounds = nullptr;  ///< {0, rows}
        const int32_t* ident = nullptr;   ///< 0..rows-1
    };
    /// Enqueues the context keys and values of the forward's `rows` rows (positions pos_d[0..rows), contiguous, on the
    /// device) from the tap. Only fixed addresses: a captured forward may hold it.
    void commit(const int32_t* pos_d, int rows, void* stream, int row0 = 0);
    /// Batched commit for DFlash 2 prompt chunks: projects through MMQ using caller scratch, skipping rows evicted from the ring.
    void commit_prompt(const int32_t* pos_d, int rows, basalt::prefill::mmq::Context& mmq, const PromptScratch& s, void* stream,
                       int64_t pos0 = 0, int64_t prompt_end = 0);
    /// Enqueues the context keys and values of `rows` rows from external per-target tap pointers `taps[kDsTargets]`
    /// (each pointing to `rows * kWidth` contiguous fp32 values on dev0). Used by batched decode (`decode_batch`).
    void commit_from(const float* const* taps, const int32_t* pos_d, int rows, void* stream);
#if defined(BASALT_HIP)
    /// Prompt prefill commit with tap offset (`tap_row_off`), optional sliding-window tail skipping before
    /// `prompt_end - (window + kDsBlock)`, and optional external tap pointers (defaults to `tap_` when `ext_taps` is null).
    void commit_prompt(const int32_t* pos_d, int64_t pos0, int rows, int tap_row_off, int64_t prompt_end, void* stream,
                       const float* const* ext_taps = nullptr);
#endif
    /// The host's record of the same rows (outside a captured forward).
    void note(int64_t pos0, int rows);
    model::Result draft_begin(int32_t anchor, int64_t pos, int n, void* stream);
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const model::ModelSession::DraftNeed& need, void* stream);
    /// Conversations: the sliding-window layers' rings are running state, the full layers' cells go with the target's.
    size_t running_bytes() const;
    void running_regions(core::RunningState& st) const;
    void running_state(int64_t pos, bool save, core::RunningState& st) const;
    bool running_restored(int64_t pos, const uint8_t* head);
    size_t cells_bytes(int64_t positions) const;
    /// The pooled caches (DSpark's full layers for `target` positions, the session's grow step; DFlash 2's rings for
    /// `positions`, the positions themselves): the device bytes ensure maps, backing their cells and a block past them;
    /// trim gives back what lies past them.
    uint64_t grow_bytes(int64_t target, int64_t positions) const;
    bool ensure(int64_t target, int64_t positions, std::string& err);
    void trim(int64_t positions);
    int64_t backed_cells() const;
    bool usable() const;
    /// The last ensure failed only because the device lacked the memory.
    bool out_of_memory() const;
    uint64_t backing_bytes() const;
    bool save_cells(std::vector<core::ConversationKv>& kv, int64_t positions, void* stream) const;
    /// Restores from kv[at..]; `at` moves past what it read. False when kv holds no drafter cells of that shape.
    bool restore_cells(const std::vector<core::ConversationKv>& kv, size_t& at, int64_t positions, void* stream);

private:
    friend class DsparkBatch;
    struct Cache {
        void *k = nullptr, *v = nullptr;         ///< [cap][kv_heads][head width], fp16 or E4M3 fp8, position p at cell p % cap
        uint16_t *ks = nullptr, *vs = nullptr;   ///< [cap][kv_heads] fp16 scales when fp8, else nullptr
        basalt::kernels::KvInt8 q8;            ///< or the int8 cache (`q8.k` set; `k`, `v` null)
        int64_t cap = 0;
        int kv_heads = kKvHeads;
        bool ring = false;
        bool fp8 = false;
    };
    static constexpr int kAttBuckets = 6;   ///< power-of-2 split buckets: 1, 2, 4, 8, 16, 32
    void* dev(size_t bytes, bool& ok);
    void destroy_graphs();
    void commit_taps(const DsTapPtrs& taps, const int32_t* pos_d, int rows, void* stream);
    /// Segment i of a kernel's caches (DsCommitSegs, DsBatchKv): `c`'s fp16 K and V, or its int8 codes and scales.
    static void put_cache(const Cache& c, int i, uint16_t** k, uint16_t** v, uint16_t** ks, uint16_t** vs);
    void count_backed();                    ///< backed_cells_ from the elastic caches
    void stage(int k, int n, void* stream);
    void run_full(int n, int bucket, void* stream);
    bool run_full_graph(int n, int bucket, void* stream);
    model::Result run_block_once(int32_t anchor, int64_t pos, int n, bool use_es, void* stream);
#if defined(BASALT_HIP)
    bool peer_ready() const { return peer_dev_ >= 0 && peer_stream_ != nullptr && w_ != nullptr && w_->peer_ready() && !dump_; }
    bool use_peer_for(int n) const;
    void stage_head_peer(int n, void* peer_stream);
    void stage_peer_full(int n, int bucket, void* peer_stream);
#endif
    const DsparkWeights* w_ = nullptr;
    std::unique_ptr<Dflash2Hook> df2_;
    std::vector<void*> allocs_, pinned_;
    std::vector<Cache> cache_;
    std::vector<std::unique_ptr<core::ElasticArray>> full_;   ///< the full layers' K and V (int8: codes and scales; fp8: codes and scales)
    std::vector<uint64_t> full_cell_;       ///< the bytes a cell takes in each of full_'s arrays
#if defined(BASALT_HIP)
    std::vector<std::unique_ptr<core::ElasticArray>> peer_full_;   ///< GPU 1's half of the full layer (TP2)
    std::vector<uint64_t> peer_full_cell_;
#endif
    bool int8_ = false;
    int64_t backed_cells_ = 0;              ///< cells every full layer's cache backs
    std::vector<int> slot_;                 ///< by visit
    int tap_rows_ = 0;
    int64_t context_ = 0;
    float* tap_ = nullptr;
    // commit
    float* mix_ = nullptr;                  ///< [3][8][width]
    float* fr_ = nullptr;                   ///< the Markov head's context by position: [kFrRing][width]
    int32_t* pos3_ = nullptr;               ///< [8][3]
    float *kb_ = nullptr, *vb_ = nullptr;   ///< [8][1024]
    void* act_ = nullptr;                   ///< q8_1 rows
#if defined(BASALT_HIP)
    int commit_batch_ = 8;
    uint16_t* act_fp16_ = nullptr;
#endif
    // block
    float *x_ = nullptr, *q_ = nullptr, *qr_ = nullptr, *attn_ = nullptr, *h_ = nullptr, *att_scr_ = nullptr;
    int32_t* att_tickets_ = nullptr;        ///< inlined last-split merge tickets for gqa_window_attn_dev
    void *act_a_ = nullptr, *act_h_ = nullptr;   ///< the window gemm's bf16 rows: a product's input, SwiGLU's output
    basalt::kernels::wgemm::Workspace ws_;
    int32_t* pos3b_ = nullptr;
    int64_t att_cells_ = 0;
    // head
    float *approx_ = nullptr, *ctx_h_ = nullptr, *ctx_f_ = nullptr, *state_ = nullptr, *latent_ = nullptr;
    void *hq_ = nullptr, *lat_q_ = nullptr, *head_scr_ = nullptr;   ///< q8_1 draft rows and latents [kDsDrafts], cached GPU 0 scratch
    int32_t *prev_ = nullptr, *ids_d_ = nullptr;
    uint16_t* w1_row_ = nullptr;            ///< the previous draft's row of the Markov head's w1 (host memory), on the card
    float* conf_d_ = nullptr;
    int32_t* ids_h_ = nullptr;
    int32_t* made_h_ = nullptr;             ///< pinned host copy of meta_d_->made (early-stop count)
    // single captured graph per (drafts, attention-split bucket)
    DsMeta *meta_h_ = nullptr, *meta_d_ = nullptr;   ///< {anchor, pos, stop_flag, made, cutoff[]}
    float cutoff_h_[kDsDrafts] = {};        ///< live policy-probed early-stop thresholds (0 = off)
    bool has_need_ = false;
    float* frc_ = nullptr;                  ///< the Markov head's context of the block (block inputs copy it)
    cudaGraphExec_t g_full_[kDsBlock][kAttBuckets] = {};
    bool g_seen_[kDsBlock][kAttBuckets] = {};
#if defined(BASALT_HIP)
    int dev0_ = 0, peer_dev_ = -1;
    int cu0_ = 0, cu1_ = 0;
    void* peer_stream_ = nullptr;
    float* norm_ss_ = nullptr;              ///< fused wgemm norm_pack partial sum-of-squares [256 * 8]
    int32_t* norm_done_ = nullptr;          ///< fused wgemm norm_pack last-tile arrival counter
    void* hq_act_ = nullptr;                ///< pre-unpacked DsHeadActRow[kDsDrafts] on GPU 0 (~20 KiB)
    void* lat_act_ = nullptr;               ///< pre-unpacked DsFoldAct[kDsDrafts] on GPU 0 (2240 B)
    uint32_t* pick_bar_ = nullptr;          ///< {state, done} 8-CTA fused head_final+markov handshake (16 B)
    DsPeerTop64* cta_summary_ = nullptr;    ///< 64-CTA fold summaries on GPU 0 (~34 KiB)
    uint32_t* persist_bar_ = nullptr;       ///< {arrived, gen} for persistent 64-CTA loop on GPU 0
    float* approx_peer_ = nullptr;
    void* head_scr_peer_ = nullptr;         ///< cached GPU 1 scratch for GPU 1's tiles1
    void* hq_peer_ = nullptr;               ///< uncached GPU 1 DsHeadActRow[kDsDrafts] (~20 KiB)
    void* lat_q_peer_ = nullptr;            ///< uncached GPU 1 slots [kDsDrafts] x 288 B
    void* hq_peer_cached_ = nullptr;        ///< cached GPU 1 staging copy of hq_peer_ (~20 KiB)
    void* lat_q_peer_cached_ = nullptr;     ///< cached GPU 1 staging copy of lat_q_peer_ (~2 KiB)
    uint32_t* lat_cached_seq_ = nullptr;    ///< cached GPU 1 sequence marker for lat_q_peer_cached_
    DsPeerTop64* cta_summary_peer_ = nullptr;   ///< 64-CTA fold summaries on GPU 1 (~34 KiB)
    uint32_t* persist_bar_peer_ = nullptr;      ///< {arrived, gen, stop} for persistent 64-CTA loop on GPU 1
    DsPeerTop64* peer_top64_ = nullptr;     ///< uncached GPU 0 slots [kDsDrafts] x 528 B
    uint32_t *flag_0to1_ = nullptr, *flag_1to0_ = nullptr;
    uint32_t *seq_0_sig_ = nullptr, *seq_0_wait_ = nullptr;
    uint32_t *seq_1_sig_ = nullptr, *seq_1_wait_ = nullptr;
    int32_t *ticket_0to1_ = nullptr, *ticket_1_ = nullptr;
    bool tp2_attn_ = false;
    Cache peer_full_cache_;
    void *peer_stage_k_ = nullptr, *peer_stage_v_ = nullptr;
    uint16_t *peer_stage_ks_ = nullptr, *peer_stage_vs_ = nullptr;
    float *q_lo_ = nullptr, *attn_lo_ = nullptr, *attn_hi_recv_ = nullptr;
    float *peer_qr_ = nullptr, *peer_attn_ = nullptr, *peer_att_scr_ = nullptr;
    int32_t* peer_pos_d_ = nullptr;
    uint32_t *attn_flag_0to1_ = nullptr, *attn_flag_1to0_ = nullptr;
    uint32_t *attn_seq_0_sig_ = nullptr, *attn_seq_0_wait_ = nullptr;
    uint32_t *attn_seq_1_sig_ = nullptr, *attn_seq_1_wait_ = nullptr;
    cudaGraphExec_t g_peer_[kDsBlock][kAttBuckets] = {};
    PeerLaunchFn peer_launcher_ = nullptr;
    void* peer_launcher_ctx_ = nullptr;
    std::vector<void*> peer_allocs_, uncached_allocs_, uncached_peer_allocs_;
#endif
    bool kv_fp8_ = false;
    int full_kv_heads_dev0_ = kKvHeads;
    bool graphs_ = true;
    float* conf_h_ = nullptr;
    // the host's record: positions [lo_, hi_) have their context in the caches; a block is in flight
    int64_t lo_ = 0, hi_ = 0;
    int pending_ = 0;
    int chain_want_ = 0;
    DsparkBatch* batch_owner_ = nullptr;
    int batch_slot_ = -1;
    // --diag-dump
    std::FILE* dump_ = nullptr;
    int dumped_ = 0;
    float* dump_logits_ = nullptr;          ///< [kDsDrafts][n_vocab]: each draft's exact logits (dspark_head_exact)
    int64_t dump_drafts_ = 0, dump_differ_ = 0;   ///< drafts dumped, and those whose pick is not the exact head's
    int64_t block_pos_ = 0;
    int32_t block_anchor_ = 0;
};

/// Shared multi-session DSpark scratch for batched commit_batch (inside target decode_batch) and draft_batch.
class DsparkBatch {
public:
    DsparkBatch();
    ~DsparkBatch();
    bool init(const DsparkWeights* w, int max_sessions, int max_rows, int tap_rows, float* tap, int64_t context, std::string& err);
    bool on() const { return w_ != nullptr || df2_ != nullptr; }
    void commit(DsparkHook* const* hooks, int n_seg, const basalt::kernels::WindowSegs* at_d, const int32_t* pos_d, int rows,
                void* stream);
    model::Result draft(DsparkHook* const* hooks, const int32_t* anchors, const int64_t* pos, const int* n, int count,
                        void* stream);
    model::Result take(int slot, int pending, int32_t* ids, float* conf, int max_n, int& n);

private:
    void* dev(size_t bytes, bool& ok);
    const DsparkWeights* w_ = nullptr;
    std::unique_ptr<Dflash2Batch> df2_;
    std::vector<void*> allocs_, pinned_;
    // the head's draft rows a pass holds: every slot at kBatchDrafts drafts, or kMaxDraftSessions at a whole block's
    static constexpr int kBatchDrafts = 4;
    int max_sessions_ = 0, max_dr_rows_ = 0, max_rows_ = 0, tap_rows_ = 0;
    int64_t att_cells_ = 0;
    float* tap_ = nullptr;
    // commit_batch scratch [max_rows]
    float *c_mix_ = nullptr, *c_kb_ = nullptr, *c_vb_ = nullptr;
    void* c_act_ = nullptr;
    // block chunk scratch: kChunkSlots * kDsBlock rows, whole blocks of 8 slots or shorter blocks of more
    static constexpr int kChunkSlots = 8;
    static constexpr int kMaxDraftSessions = 16;
    float *x_ = nullptr, *h_ = nullptr, *q_ = nullptr, *kb_ = nullptr, *vb_ = nullptr, *qr_ = nullptr, *attn_ = nullptr;
    float* att_scr_ = nullptr;
    void *act_a_ = nullptr, *act_h_ = nullptr;
    basalt::kernels::wgemm::Workspace ws_;
    // head batch scratch [max_sessions]
    float *hd_ = nullptr, *approx_ = nullptr, *ctx_h_ = nullptr, *ctx_f_ = nullptr, *state_ = nullptr, *latent_ = nullptr;
    float *frc_ = nullptr, *conf_d_ = nullptr, *conf_h_ = nullptr;
    void *hq_ = nullptr, *head_cols_ = nullptr, *lat_cols_ = nullptr, *lat_q_ = nullptr, *head_scr_ = nullptr;
    size_t head_scr_stride_ = 0;
    int32_t *prev_ = nullptr, *ids_d_ = nullptr, *ids_h_ = nullptr, *meta_d_ = nullptr, *meta_h_ = nullptr;
    uint16_t* w1_row_ = nullptr;
    void* sync_stream_ = nullptr;
    bool synced_ = true;
};
/// The flags an Inkling 2 start takes for speculative decoding: --spec N, --draft-log FILE. False when `a` is neither.
bool dspark_parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o);
/// With a drafter in the pack (o.model's) --spec defaults to the whole block (8), else 0; a --spec of 2 or more without one
/// is dropped with a warning.
void dspark_finish_flags(program::CommonOptions& o);

}  // namespace basalt::models::inkling2
