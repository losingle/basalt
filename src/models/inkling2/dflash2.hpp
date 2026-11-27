// src/models/inkling2/dflash2.hpp - Inkling 2's embedded DFlash 2 block-diffusion drafter (`dflash2.*` tensors,
// `inkling2.dflash2.*` metadata), replacing `dspark.*` in packs built with `checkpoint_inkling2.py --dflash2 <dir>`.
//
// Target taps: identical to DSpark (visits 5, 23, 41 inputs and the final normed state at visit 48).
//   context   h_ctx = rms_norm(fc([f_0 | f_1 | f_2 | f_3]), hidden_norm); per layer l in 0..4:
//             k = rope(rms_head(wk h_ctx) * k_norm, p, theta = 1e4), v = wv h_ctx into ring cell p % cap (window 2048).
//   block     anchor `a` at p, rows p .. p + 7: x_0 = rms_norm(embed(a)) * embed_norm, x_{1..7} = rms_norm(embed(mask)) *
//             embed_norm. Each of the 5 non-causal sliding-window layers wraps attention and SwiGLU MLP in 2-tap group-16
//             dynamic causal convolutions (pre-conv on normed input, post-conv fused with the next sublayer's RMSNorm).
//   head      draft rows 1..n normed with `norm`: NVFP4 draft head scores all n_vocab columns on Tensor Cores, the top-64
//             candidates per row are rescored with exact Q8 target head dots to yield exact Top-16 raw logits + full-vocab
//             softcapped tail LSE, and the 16-warp rank-256 bilinear candidate selector walks steps 1..n.
#pragma once

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/elastic_array.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/inkling2/dflash2_kernels.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "models/inkling2/dspark.hpp"
#include "models/inkling2/pack.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::inkling2 {

struct Dflash2Layer {
    void *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;          ///< NVFP4 planes (commit & block wgemm)
    void *gate = nullptr, *up = nullptr, *down = nullptr;                      ///< NVFP4 planes (block wgemm)
    void *wo_tp2 = nullptr, *down_tp2 = nullptr;                               ///< K-split NVFP4 planes for DEV0 TP2 layers
    float* fp4_scale = nullptr;                                                ///< [9]: q, k, v, o, gate, up, down, conv_a, conv_f
    void *wk_q8 = nullptr, *wv_q8 = nullptr;                                   ///< Q8_0 (prompt MMQ)
    void *conv_a = nullptr, *conv_f = nullptr;                                 ///< NVFP4 or Q8 planes [576][2304]
    float *base_a = nullptr, *base_f = nullptr;                                ///< F32 [2][2][2304]
    float *attn_norm = nullptr, *post_norm = nullptr;                          ///< F32 [2304]
    float *q_norm = nullptr, *k_norm = nullptr;                                ///< F32 [128]
};

class Dflash2Weights {
public:
    ~Dflash2Weights();
    model::Result finish(const void* head, const uint16_t* embedding, const float* embed_norm, float target_eps, void* stream);
#if defined(BASALT_HIP)
    model::Result init_peer(int dev0, int dev1);
    bool peer_ready() const { return peer_dev_ >= 0 && peer_head_fp4_ != nullptr && peer_head_fp4_scale_ != nullptr; }
    bool tp2_layers_ready() const { return peer_ready() && tp2_layers_ && peer_layer_.size() == (size_t) geo.n_layers; }
#endif
    uint64_t bytes() const { return bytes_; }

    Dflash2Geometry geo;
    int n_vocab = 0;
    float target_eps = 1e-6f;
    std::vector<Dflash2Layer> layer;
    void* fc_q8 = nullptr;               ///< 4 contiguous [2304][2304] Q8_0 slices after finish() (prompt MMQ)
    void* fc_p = nullptr;                ///< [2304][9216] Q8 planes (Tensor Core wgemm decode/batch commit)
    float *hidden_norm = nullptr, *norm = nullptr, *mask = nullptr;
    uint16_t *sel_h = nullptr, *pred = nullptr, *succ = nullptr;
    void* head_fp4 = nullptr;            ///< NVFP4 planes [head_fp4_rows][2304] (padded to 128-row tiles, zero past n_vocab)
    float* head_fp4_scale = nullptr;
    int head_fp4_rows = 0;               ///< n_vocab rounded up to whole 128-row tiles
    bool conv_fp4 = false;               ///< true when conv_a/conv_f are converted to NVFP4 planes
    const void* head = nullptr;          ///< target's Q8 head (exact rescoring of top candidates)
    const uint16_t* embedding = nullptr; ///< target's BF16 embedding rows (mapped host memory)
    const float* embed_norm = nullptr;   ///< target's F32 embedding RMSNorm weights

    struct SharedScratch {
        int64_t att_cells = 0;
        void* tap_bf16 = nullptr;        ///< BF16 [wgemm::kRows][9216]
        float *c_raw = nullptr, *kb = nullptr, *vb = nullptr;
        int32_t* ring_bounds = nullptr;  ///< {0, ring_cells}
        float *x = nullptr, *xn = nullptr, *z = nullptr, *dyn = nullptr;
        float *q = nullptr, *qr = nullptr, *attn = nullptr, *att_scr = nullptr;
        void *act_a = nullptr, *act_conv = nullptr, *act_q = nullptr, *act_h = nullptr;
        basalt::kernels::wgemm::Workspace ws;
        float *logits = nullptr, *g = nullptr, *tail_lse = nullptr;
        void *hq = nullptr, *top_scr = nullptr;
        int32_t* cand = nullptr;
    };
    const SharedScratch* ensure_shared_scratch(std::string& err) const;

private:
    mutable SharedScratch shared_scr_;
#if defined(BASALT_HIP)
    struct PeerScratch {
        void* act_unc = nullptr;
        void* act_cached = nullptr;
        float* logits = nullptr;
        basalt::kernels::wgemm::Workspace ws;
        int64_t att_cells = 0;
        float *x = nullptr, *xn = nullptr, *z = nullptr, *dyn = nullptr;
        float *q = nullptr, *kb = nullptr, *vb = nullptr, *qr = nullptr, *att_scr = nullptr;
        void *act_a = nullptr, *act_conv = nullptr, *act_q = nullptr, *act_h = nullptr;
    };
    int peer_dev_ = -1;
    int head_split_ = 0;
    int head_chunks0_ = 0;
    int head_total_chunks_ = 0;
    int head_vocab1_ = 0;
    int head_fp4_rows1_ = 0;
    void* peer_head_fp4_ = nullptr;
    float* peer_head_fp4_scale_ = nullptr;
    bool tp2_layers_ = false;
    std::vector<Dflash2Layer> peer_layer_;
    const uint16_t* peer_embedding_ = nullptr;
    float *peer_mask_ = nullptr, *peer_embed_norm_ = nullptr, *peer_norm_ = nullptr;
    mutable PeerScratch peer_scr_;
    std::vector<void*> unc_allocs_;
    std::vector<void*> peer_allocs_;
    std::vector<void*> peer_unc_allocs_;
#endif
    friend class Dflash2Hook;
    friend class Dflash2Batch;
    friend model::Result dflash2_plan(const Pack&, core::LoadPlan&, int, int, std::unique_ptr<Dflash2Weights>&);
    void* dev(size_t bytes, bool& ok);
    std::vector<void*> allocs_;
    uint64_t bytes_ = 0;
    bool finished_ = false;
};

model::Result dflash2_plan(const Pack& pack, core::LoadPlan& reads, int file, int device, std::unique_ptr<Dflash2Weights>& out);
uint64_t dflash2_session_bytes(const Pack& pack);
/// The KV pool bytes one session's rings back for `positions` positions (granules of `gran`).
uint64_t dflash2_pool_bytes(const Pack& pack, int64_t positions, uint64_t gran);

class Dflash2Batch;

class Dflash2Hook {
public:
    ~Dflash2Hook();
    bool init(const Dflash2Weights* w, const Geometry& g, int64_t context, int tap_rows, float* tap, std::string& err);
#if defined(BASALT_HIP)
    bool attach_peer(int dev0, int peer_dev, void* peer_stream, std::string& err);
    void set_peer_launcher(DsparkHook::PeerLaunchFn fn, void* ctx) {
        peer_launcher_ = fn;
        peer_launcher_ctx_ = ctx;
    }
    bool peer_ready() const {
        return dev0_ >= 0 && peer_dev_ >= 0 && peer_stream_ != nullptr && w_ != nullptr && w_->peer_ready();
    }
    bool tp2_layers_ready() const { return peer_ready() && tp2_layers_ && w_->tp2_layers_ready(); }
#endif
    bool on() const { return w_ != nullptr; }
    const Dflash2Weights* weights() const { return w_; }
    int slot_of_visit(int visit) const;
    float* tap(int slot) const { return tap_ + (size_t) slot * tap_rows_ * kWidth; }
    float* tap_base() const { return tap_; }
    int tap_rows() const { return tap_rows_; }
    void use_tap(float* tap, int rows) {
        tap_ = tap;
        tap_rows_ = rows;
    }
    void commit(const int32_t* pos_d, int rows, void* stream, int row0 = 0);
    void commit_prompt(const int32_t* pos_d, int rows, basalt::prefill::mmq::Context& mmq,
                       const DsparkHook::PromptScratch& s, void* stream, int64_t pos0 = 0, int64_t prompt_end = 0);
    void commit_prompt_window(const int32_t* pos_d, int64_t pos0, int rows, int row0, int64_t prompt_end, void* stream);
    int64_t ring_capacity() const { return w_ ? cache_[0].cap : 0; }
    void note(int64_t pos0, int rows);
    model::Result draft_begin(int32_t anchor, int64_t pos, int n, void* stream);
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, void* stream);

    static constexpr size_t kRunHeadBytes = 2 * sizeof(int64_t);
    size_t running_bytes() const;
    void running_state(int64_t pos, bool save, core::RunningState& st) const;
    bool running_restored(int64_t pos, const uint8_t* head);
    bool save_cells(int64_t positions, void* stream) const;
    bool restore_cells(size_t kv_size, size_t at, int64_t positions, void* stream);
    /// The positions the rings back: all of them once the rings are whole, else the cells backed (from cell 0).
    int64_t backed_cells() const { return cells_ >= ring_ ? context_ + kDf2Block : cells_; }
    /// The rings back the cells of `positions` positions and a block past them from the KV pool, a granule at a time;
    /// trim gives back what lies past them (one granule each stays).
    uint64_t grow_bytes(int64_t positions) const;
    bool ensure(int64_t positions, std::string& err);
    void trim(int64_t positions);
    uint64_t backing_bytes() const;
    bool out_of_memory() const;
    bool usable() const;

private:
    friend class Dflash2Batch;
    struct Cache {
        uint16_t *k = nullptr, *v = nullptr;
        int64_t cap = 0;
    };
    void* dev(size_t bytes, bool& ok);
    void stage(int k, int n, void* stream, bool use_peer = false, bool use_tp2 = false);
#if defined(BASALT_HIP)
    void stage_peer_head(int n, void* peer_stream);
    void stage_peer_tp2(int n, void* peer_stream, bool block_win = false, int64_t pos = 0, int64_t win = 0);
    void sync_peer_kv(void* stream);
#endif
    bool stage_graph(int k, int n, void* stream);
    bool full_graph(int n, void* stream);

    const Dflash2Weights* w_ = nullptr;
    std::vector<void*> allocs_, pinned_;
    std::vector<Cache> cache_;
    std::vector<std::unique_ptr<basalt::core::ElasticArray>> rings_;   // each layer's keys, then its values
    int64_t ring_ = 0, cells_ = 0;   // a ring's cells; the cells every ring backs
    int64_t ring_cells_for(int64_t positions) const { return std::min<int64_t>(ring_, positions + kDf2Block); }
    void count_cells();
    std::vector<int> slot_;
    int tap_rows_ = 0;
    int64_t context_ = 0;
    float* tap_ = nullptr;

    int32_t *meta_h_ = nullptr, *meta_d_ = nullptr;
    int32_t *ids_h_ = nullptr, *ids_d_ = nullptr;
    float *conf_h_ = nullptr, *conf_d_ = nullptr;
    cudaGraphExec_t g_stage_[kDf2MaxLayers] = {};
    cudaGraphExec_t g_head_[kDf2Block] = {};
    cudaGraphExec_t g_full_[kDf2Block] = {};
#if defined(BASALT_HIP)
    int dev0_ = 0, peer_dev_ = -1;
    void* peer_stream_ = nullptr;
    DsparkHook::PeerLaunchFn peer_launcher_ = nullptr;
    void* peer_launcher_ctx_ = nullptr;
    uint32_t *flag_0to1_ = nullptr, *flag_1to0_ = nullptr;
    uint32_t *seq_0_sig_ = nullptr, *seq_0_wait_ = nullptr;
    uint32_t *seq_1_sig_ = nullptr, *seq_1_wait_ = nullptr;
    bool tp2_layers_ = false;
    bool peer_kv_dirty_ = false;
    std::vector<Cache> dev0_tp2_cache_, peer_cache_;
    int32_t* peer_meta_d_ = nullptr;
    void* kv_evt_ = nullptr;
    float* ar_z_unc_0_[4] = {};
    float* ar_z_unc_1_[4] = {};
    uint32_t *ar_flag_0to1_ = nullptr, *ar_flag_1to0_ = nullptr;
    uint32_t *ar_seq_0_sig_ = nullptr, *ar_seq_0_wait_ = nullptr;
    uint32_t *ar_seq_1_sig_ = nullptr, *ar_seq_1_wait_ = nullptr;
    cudaGraphExec_t g_peer_head_[kDf2Block] = {};
    cudaGraphExec_t g_peer_full_[kDf2Block] = {};
    std::vector<void*> unc_allocs_, peer_allocs_, peer_unc_allocs_;
#endif
    bool graphs_ = true;

    int64_t lo_ = 0, hi_ = 0;
    int pending_ = 0;
    Dflash2Batch* batch_owner_ = nullptr;
    int batch_slot_ = -1;
};

class Dflash2Batch {
public:
    static constexpr int kChunkSlots = 8;
    static constexpr int kHeadDrafts = 4;
    static constexpr int kMaxHeadRows = basalt::kernels::kWindowSegsMax * kHeadDrafts;
    ~Dflash2Batch();
    bool init(const Dflash2Weights* w, int max_sessions, int max_rows, int tap_rows, float* tap, std::string& err);
    bool on() const { return w_ != nullptr; }
    void commit(Dflash2Hook* const* hooks, int n_seg, const basalt::kernels::WindowSegs* at_d, const int32_t* pos_d,
                int rows, void* stream);
    model::Result draft(Dflash2Hook* const* hooks, const int32_t* anchors, const int64_t* pos, const int* n, int count,
                        void* stream);
    model::Result take(int slot, int pending, int32_t* ids, float* conf, int max_n, int& n);

private:
    void* dev(size_t bytes, bool& ok);
    const Dflash2Weights* w_ = nullptr;
    std::vector<void*> allocs_, pinned_;
    int max_sessions_ = 0, max_rows_ = 0, tap_rows_ = 0;
    int64_t att_cells_ = 0;
    float* tap_ = nullptr;

    // commit_batch scratch
    void *c_tap_bf16_ = nullptr, *c_act_ = nullptr;
    float *c_raw_ = nullptr, *c_kb_ = nullptr, *c_vb_ = nullptr;

    // block scratch for every slot's whole block (up to 64 slots); head takes up to kHeadDrafts rows/slot/pass
    static constexpr size_t kMaxBatchGraphs = 64;
    struct BatchGraphKey {
        int B = 0, n_max = 0;
        bool use_peer = false;
        std::array<uintptr_t, basalt::kernels::kWindowSegsMax> hooks{};
        bool operator<(const BatchGraphKey& o) const {
            return std::tie(B, n_max, use_peer, hooks) < std::tie(o.B, o.n_max, o.use_peer, o.hooks);
        }
    };
    void stage_pass(int B, int n_max, Dflash2Hook* const* act, const int64_t* act_pos, Dflash2Hook* peer_hk,
                    bool use_peer, bool for_graph, void* stream);
#if defined(BASALT_HIP)
    void stage_peer_head(int d_rows, Dflash2Hook* peer_hk, void* peer_stream);
#endif
    bool pass_graph(int B, int n_max, Dflash2Hook* const* act, const int64_t* act_pos, Dflash2Hook* peer_hk,
                    bool use_peer, void* stream);

    float *x_ = nullptr, *xn_ = nullptr, *z_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *kb_ = nullptr, *vb_ = nullptr;
    float *qr_ = nullptr, *attn_ = nullptr, *att_scr_ = nullptr;
    void *act_a_ = nullptr, *act_conv_ = nullptr, *act_q_ = nullptr, *act_h_ = nullptr;
#if !defined(BASALT_HIP)
    void* a4_ = nullptr;                            // a draft pass's rows as FP4 activation planes
    float *gs4_ = nullptr, *amax4_ = nullptr;       // their token scales; the SwiGLU rows' largest values
#endif
    basalt::kernels::wgemm::Workspace ws_;
    float *logits_ = nullptr, *g_ = nullptr, *tail_lse_ = nullptr;
#if !defined(BASALT_HIP)
    float *hd_ = nullptr, *head_gs_ = nullptr;   // the head's normed draft rows and their FP4 token scales
    void* head_act_ = nullptr;
#endif
    void *hq_ = nullptr, *top_scr_ = nullptr;
    int32_t *cand_ = nullptr, *meta_d_ = nullptr, *meta_h_ = nullptr;
    int32_t *ids_d_ = nullptr, *ids_h_ = nullptr;
    float *conf_d_ = nullptr, *conf_h_ = nullptr;
    void* sync_stream_ = nullptr;
    bool synced_ = true;
    bool graphs_ = true;
    std::map<BatchGraphKey, cudaGraphExec_t> g_batch_;
    std::vector<BatchGraphKey> g_batch_order_;
#if defined(BASALT_HIP)
    std::vector<void*> unc_allocs_;
    cudaGraphExec_t g_peer_head_[kMaxHeadRows + 1] = {};
    int peer_dev_sync_ = -1;
    int dev0_sync_ = 0;
    void* peer_stream_sync_ = nullptr;
#endif
};

}  // namespace basalt::models::inkling2
