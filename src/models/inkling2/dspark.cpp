// src/models/inkling2/dspark.cpp - Inkling 2's DSpark drafter (see dspark.hpp). The block reuses the shared kernels (RMS
// norms, Q8_0 MMVQ over q8_1 rows, attn_qk_prepare for the rotary heads and the cache writes, gqa_window_attn with the
// block's shared window, the fused SwiGLU quantize, BF16 MMVF); the mixes, the block's inputs, the recurrence, the pick and
// the folds are in kernels/dspark.cu.
//
// The forward follows vLLM's Inkling 2 DSpark draft (vllm/models/inkling2/nvidia/dspark.py, Apache-2.0, Copyright
// contributors to the vLLM project).
#include "models/inkling2/dspark.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/models/inkling2/dspark_kernels.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#if defined(BASALT_HIP)
#include "basalt/models/inkling2/tp2_comm.hpp"
#include "basalt/prefill/q8_0_hip.hpp"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace basalt::kernels {
void gqa_window_attn_dev(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int n_head, int n_kv, int head_dim,
                         const int32_t* pos_dev, int T, int64_t window, int64_t cap, float* scratch, int64_t scratch_cells,
                         int splits_override, int32_t* tickets, float* out, void* stream, bool block = false);
#if defined(BASALT_HIP)
namespace wgemm {
void pack_f16(const float* x, int64_t ld_x, int64_t K, int T, void* act, void* stream);
void norm_pack_f16(const float* x, const float* w, float eps, int64_t K, int T, void* act, float* xn, void* stream);
void gemm_f16_act(const Call& c, const void* act, int T, const Workspace& ws, void* stream);
void gemm_f32_act(const Call& c, const float* act, int T, const Workspace& ws, void* stream);
void gemm_f16_act_norm(const Call& c, const void* act, int T, const Workspace& ws,
                       const float* norm_w, float norm_eps, void* norm_act_out,
                       float* norm_ss, int32_t* norm_done, void* stream);
void gemm_f32_act_norm(const Call& c, const float* act, int T, const Workspace& ws,
                       const float* norm_w, float norm_eps, void* norm_act_out,
                       float* norm_ss, int32_t* norm_done, void* stream);
}  // namespace wgemm
#endif
}  // namespace basalt::kernels

namespace basalt::models::inkling2 {

void dspark_markov_step_quant(const float* ctx_h, const float* ctx_f, const float* bias, const uint16_t* w_sp,
                              const uint16_t* w1_row, const float* state_in, float* state_out, float* latent,
                              void* lat_q, void* peer_lat_q, int32_t* ticket_0to1, uint32_t* seq_0_sig,
                              uint32_t* flag_0to1, const int32_t* stop_flag, void* stream);
void dspark_head_pick_es(const DsHead& h, const void* hq, const void* latq, const float* approx, int i, int n_drafts,
                         void* scratch, int32_t* prev, int32_t* ids, float* conf, const uint16_t* w1,
                         uint16_t* w1_row, int32_t* stop_flag, int32_t* made, const float* cutoff, void* stream);
#if defined(BASALT_HIP)
void dspark_block_inputs_norm_f16(const uint16_t* embedding, const int32_t* meta, const float* embed_norm, float eps,
                                  const float* mask, int block, float* x, int32_t* pos3, int32_t* prev, float* state,
                                  const float* fr, int fr_cap, float* fr_out, const uint16_t* w1, uint16_t* w1_row,
                                  const float* attn_norm0, void* act_a_f16, void* stream);
void dspark_final_norm_quant_hq(const float* x, const float* norm_w, float eps, int rows, float* h, void* hq,
                                void* hq_act, void* hq_act_peer, int32_t* ticket_0to1, uint32_t* seq_0_sig,
                                uint32_t* flag_0to1, void* stream);
void dspark_markov_ctx_fused(const float* hd, const float* frc, const uint16_t* w_h, const uint16_t* w_f,
                             float* ctx_h, float* ctx_f, int n_rows, void* stream);
void dspark_markov_step_quant_hip(const float* ctx_h, const float* ctx_f, const float* bias, const uint16_t* w_sp,
                                  const uint16_t* w1_row, const float* state_in, float* state_out, float* latent,
                                  void* lat_q, void* lat_act, void* peer_lat_act, int32_t* ticket_0to1,
                                  uint32_t* seq_0_sig, uint32_t* flag_0to1, const int32_t* stop_flag, void* stream);
void dspark_head_step_reduce_hip(const void* fold_sc, int64_t layout_n_rows, const float* fold_bp_shard,
                                 const void* lat_act, const float* approx_shard, float cap, int64_t n_vocab,
                                 int tile_offset, int n_local_tiles, void* head_soa_dst, const int32_t* stop_flag,
                                 int& out_grid_g, void* stream);
void dspark_head_step_peer_reduce_hip(const void* fold_sc, int64_t layout_n_rows, const float* fold_bp_shard,
                                      const void* lat_act_peer, void* lat_act_cached, uint32_t* lat_cached_seq,
                                      const float* approx_shard, float cap, int64_t n_vocab, int tile_offset,
                                      int n_local_tiles, void* head_soa_local, void* peer_top64_dst,
                                      int32_t* ticket_1, uint32_t* seq_1_wait, const uint32_t* flag_0to1,
                                      uint32_t* seq_1_sig, uint32_t* flag_1to0, void* stream);
void dspark_head_final_reduce_hip(const DsHead& h, const void* hq, const void* latq, int i, int n_drafts,
                                  int grid_g, const void* head_soa, const void* peer_top64, uint32_t* seq_0_wait,
                                  const uint32_t* flag_1to0, int32_t* prev, int32_t* ids, float* conf,
                                  const uint16_t* w1, uint16_t* w1_row, int32_t* stop_flag, int32_t* made,
                                  const float* cutoff, bool fuse_next_markov, const float* next_ctx_h,
                                  const float* ctx_f, const float* rnn_b, const uint16_t* w_sp,
                                  const float* next_state_in, float* next_state_out, float* latent, void* next_lat_q,
                                  void* next_lat_act, void* next_peer_lat_act, int32_t* ticket_0to1,
                                  uint32_t* seq_0_sig, uint32_t* flag_0to1, uint32_t* pick_bar, void* stream);
void dspark_quantize_unpack_hq(const float* hd, int rows, void* hq, void* hq_act, void* hq_act_peer,
                               int32_t* ticket_0to1, uint32_t* seq_0_sig, uint32_t* flag_0to1, void* stream);
void dspark_head_base_prepacked(const void* head_sc, int64_t layout_n_rows, const void* hq_act, int rows,
                                int n_local_tiles, float* approx, void* stream);
void dspark_draft_loop_fused(const DsHead& h, const float* ctx_h, const float* ctx_f, const float* rnn_b,
                             const uint16_t* w_sp, const uint16_t* w1, uint16_t* w1_row, float* state, float* latent,
                             const void* hq, void* lat_q, void* peer_lat_q, const float* approx, int n_drafts,
                             int tiles0, void* cta_summary, uint32_t* persist_bar, const void* peer_top64,
                             int32_t* ticket_0to1, uint32_t* seq_0_sig, uint32_t* flag_0to1, uint32_t* seq_0_wait,
                             const uint32_t* flag_1to0, int32_t* prev, int32_t* ids, float* conf,
                             int32_t* stop_flag, int32_t* made, const float* cutoff, int grid_ctas, void* stream);
void dspark_draft_loop_peer_fused(const void* fold_sc, int64_t layout_n_rows, const float* fold_bp_shard,
                                  const void* latq_peer, void* latq_cached, const float* approx_shard, float cap,
                                  int64_t n_vocab, int n_drafts, int tile_offset, int n_local_tiles,
                                  void* cta_summary_peer, uint32_t* persist_bar_peer, void* peer_top64_dst,
                                  uint32_t* seq_1_wait, const uint32_t* flag_0to1, uint32_t* seq_1_sig,
                                  uint32_t* flag_1to0, int grid_ctas, void* stream);
void dspark_p2p_wait_copy(uint32_t* seq_d, const uint32_t* my_flag, const void* src_uncached, void* dst_cached,
                          size_t bytes, void* stream);
void dspark_head_step_shard_es(const void* fold_sc, int64_t layout_n_rows, const float* fold_bp_shard,
                               const void* latq, const float* approx_shard, float cap, int64_t n_vocab,
                               int tile_offset, int n_local_tiles, void* head_scr_dst,
                               const int32_t* stop_flag, void* stream);
void dspark_head_step_peer_fused(const void* fold_sc, int64_t layout_n_rows, const float* fold_bp_shard,
                                 const void* latq_peer, void* latq_cached, uint32_t* lat_cached_seq,
                                 const float* approx_shard, float cap, int64_t n_vocab,
                                 int tile_offset, int n_local_tiles, void* head_scr_local, void* peer_top64_dst,
                                 int32_t* ticket_1, uint32_t* seq_1_wait, const uint32_t* flag_0to1,
                                 uint32_t* seq_1_sig, uint32_t* flag_1to0, void* stream);
void dspark_head_final_peer_fused(const DsHead& h, const void* hq, const void* latq, int i, int n_drafts,
                                  int tiles0, const void* scratch0, const void* peer_top64,
                                  uint32_t* seq_0_wait, const uint32_t* flag_1to0, int32_t* prev,
                                  int32_t* ids, float* conf, const uint16_t* w1, uint16_t* w1_row,
                                  int32_t* stop_flag, int32_t* made, const float* cutoff, void* stream);
#endif

namespace {

#if defined(BASALT_HIP)
int peer_step_min_n() {
    static const int v = [] {
        const char* e = std::getenv("BASALT_DSPARK_PEER_STEP_MIN_N");
        return e ? std::max(0, std::atoi(e)) : 1;
    }();
    return v;
}

bool dspark_persist_enabled() {
    static const bool v = [] {
        const char* e = std::getenv("BASALT_DSPARK_PERSIST");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    return v;
}

bool dspark_fuse_markov_enabled() {
    static const bool v = [] {
        const char* e = std::getenv("BASALT_DSPARK_FUSE_MARKOV");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return v;
}

bool dspark_fuse_step_final_enabled() {
    static const bool v = [] {
        const char* e = std::getenv("BASALT_DSPARK_FUSE_STEP_FINAL");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return v;
}

int query_cu_count(int dev) {
    int mp = 0;
    if (dev < 0 || cudaDeviceGetAttribute(&mp, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || mp <= 0)
        return 0;
    // On RDNA3/4 (e.g. gfx1201 R9700), ROCm reports WGP count (32) rather than CU count (64), while each WGP
    // hosts >= 2 co-resident 512-thread CTAs (7 KiB LDS, <=109 VGPR -> 8 waves/SIMD <= 1536 VGPRs).
    int max_t = 0, max_sh = 0;
    const bool t_ok = hipDeviceGetAttribute(&max_t, hipDeviceAttributeMaxThreadsPerMultiProcessor, dev) == hipSuccess;
    const bool s_ok = cudaDeviceGetAttribute(&max_sh, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) == cudaSuccess;
    const int per_mp = (t_ok && s_ok && max_t >= 1024 && max_sh >= 16384) ? 2 : 1;
    return mp * per_mp;
}
#endif

bool early_stop_enabled() {
    static const bool v = [] {
        const char* e = std::getenv("BASALT_DSPARK_EARLY_STOP");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return v;
}

bool dspark_graphs_enabled() {
    static const bool v = [] {
        const char* e = std::getenv("BASALT_DSPARK_NO_GRAPHS");
        return !(e && e[0] != '\0' && e[0] != '0');
    }();
    return v;
}

bool dspark_long_splits_enabled() {
    static const bool v = [] {
        const char* e = std::getenv("BASALT_DSPARK_LONG_SPLITS");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    return v;
}

bool tp2_fast_kv_xfer_enabled() {
    static const bool v = [] {
        const char* e = std::getenv("BASALT_TP2_FAST_KV_XFER");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return v;
}

// Map chunk count (32 cells/chunk) onto split buckets within kAttBuckets (6):
// - BASALT_DSPARK_LONG_SPLITS=0 (default): {1, 2, 4, 8, 16}.
// - BASALT_DSPARK_LONG_SPLITS=1 (opt-in): {1, 4, 8, 16, 32, 64} -> 256 CTAs (>1024 chunks) / 512 CTAs (>4096 chunks).
int att_splits_bucket(int64_t chunks) {
    if (chunks <= 1) return 0;     // gx = 1 (direct register output, no merge kernel)
    if (dspark_long_splits_enabled()) {
        if (chunks <= 4) return 1;     // gx = 4
        if (chunks <= 16) return 2;    // gx = 8  (<= 512 cells, 1 full wave)
        if (chunks <= 1024) return 3;  // gx = 16 (<= 32K cells, 2 full waves; preserves 4K)
        if (chunks <= 4096) return 4;  // gx = 32 (<= 128K cells, 4 full waves)
        return 5;                      // gx = 64 (> 128K cells, 8 full waves)
    }
    if (chunks <= 2) return 1;     // gx = 2
    if (chunks <= 4) return 2;     // gx = 4
    if (chunks <= 16) return 3;    // gx = 8  (<= 512 cells, 1 full wave)
    return 4;                      // gx = 16 (> 512 cells, 2 full waves)
}

int bucket_gx(int bucket) {
    if (dspark_long_splits_enabled()) {
        static constexpr int kLongGx[6] = {1, 4, 8, 16, 32, 64};
        return (bucket >= 0 && bucket < 6) ? kLongGx[bucket] : 16;
    }
    return 1 << bucket;
}

constexpr size_t kDsparkKvXferChunkBytes = 16ull << 20;   // 16 MiB matching ConversationBuffer::segment_bytes

struct DsparkKvStaging {
    uint8_t* buf[2] = {nullptr, nullptr};
    cudaEvent_t ev[2] = {nullptr, nullptr};
    int dev = -1;
    bool ready = false;
    bool failed = false;
};

std::mutex& dspark_kv_staging_mu() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<const DsparkHook*, DsparkKvStaging>& dspark_kv_staging_map() {
    static std::unordered_map<const DsparkHook*, DsparkKvStaging> m;
    return m;
}

void dspark_kv_staging_free(const DsparkHook* key) {
    DsparkKvStaging st;
    {
        std::lock_guard<std::mutex> lock(dspark_kv_staging_mu());
        auto it = dspark_kv_staging_map().find(key);
        if (it == dspark_kv_staging_map().end()) return;
        st = it->second;
        dspark_kv_staging_map().erase(it);
    }
    int prev = 0;
    const bool sw = st.dev >= 0 && cudaGetDevice(&prev) == cudaSuccess && prev != st.dev;
    if (sw) (void) cudaSetDevice(st.dev);
    for (int i = 0; i < 2; ++i) {
        if (st.ev[i]) (void) cudaEventDestroy(st.ev[i]);
        if (st.buf[i]) (void) cudaFreeHost(st.buf[i]);
    }
    if (sw) (void) cudaSetDevice(prev);
}

bool dspark_kv_staging_acquire(const DsparkHook* key, int dev, DsparkKvStaging& out) {
    std::lock_guard<std::mutex> lock(dspark_kv_staging_mu());
    DsparkKvStaging& st = dspark_kv_staging_map()[key];
    if (st.ready) {
        out = st;
        return true;
    }
    if (st.failed) return false;
    st.dev = dev;
    int prev = 0;
    const bool sw = dev >= 0 && cudaGetDevice(&prev) == cudaSuccess && prev != dev;
    if (sw) (void) cudaSetDevice(dev);
    bool ok = true;
    for (int i = 0; i < 2 && ok; ++i) {
        if (cudaHostAlloc(reinterpret_cast<void**>(&st.buf[i]), kDsparkKvXferChunkBytes, cudaHostAllocDefault) != cudaSuccess ||
            cudaEventCreateWithFlags(&st.ev[i], cudaEventDisableTiming) != cudaSuccess) {
            ok = false;
        }
    }
    if (!ok) {
        for (int i = 0; i < 2; ++i) {
            if (st.ev[i]) { (void) cudaEventDestroy(st.ev[i]); st.ev[i] = nullptr; }
            if (st.buf[i]) { (void) cudaFreeHost(st.buf[i]); st.buf[i] = nullptr; }
        }
        (void) cudaGetLastError();
        st.failed = true;
        if (sw) (void) cudaSetDevice(prev);
        return false;
    }
    if (sw) (void) cudaSetDevice(prev);
    st.ready = true;
    out = st;
    return true;
}

namespace bk = basalt::kernels;

constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kE = kWidth;
constexpr int kQ = kHeads * kHeadDim;      // 3072
constexpr int kKV = kKvHeads * kHeadDim;   // 1024
constexpr int kFrRing = 16;                // positions whose Markov context the ring keeps
constexpr int kSlice = 8;                  // rows of one commit step (MMVQ's widest)
#if defined(BASALT_HIP)
constexpr int kCommitBatchMax = 512;
#endif
constexpr int kRingExtra = 64;             // a sliding-window layer's ring: its window, a block and a window's rows past it
constexpr int kDumpBlocks = 24;            // blocks --diag-dump writes
constexpr int kFp4Mats = 7;                // a layer's block products in NVFP4 planes: q, k, v, o, gate, up, down

uint64_t q8_bytes(uint64_t rows, uint64_t n_in) { return rows * (n_in / 32) * 34; }

int64_t ring_cells(const DsparkGeometry& d) { return (int64_t) d.window + kRingExtra; }
int64_t full_cells(int64_t context) { return context + kDsBlock; }

bk::RopeSpec rope_of(const DsparkGeometry& d) {
    bk::RopeSpec r;
    r.rot = kHeadDim;
    r.theta = d.rope_base;
    r.scaling.freq_base = d.rope_base;
    return r;
}

// The window gemm's split-K scratch for the block's products: q + k + v, o, gate + up, down
void ws_need(const DsparkGeometry& d, size_t& partial, size_t& tickets) {
    namespace wg = bk::wgemm;
    partial = tickets = 0;
    const auto need = [&](int64_t K, std::initializer_list<int64_t> rows, wg::Epilogue epi) {
        wg::Call c;
        c.fmt = wg::Format::Nvfp4;
        c.K = K;
        c.epi = epi;
        c.n = 0;
        for (int64_t r : rows) c.m[c.n++].rows = r;
        size_t p = 0, t = 0;
        wg::workspace_need(c, p, t);
        partial = std::max(partial, p);
        tickets = std::max(tickets, t);
    };
    need(kE, {kQ, kKV, kKV}, wg::Epilogue::Store);
    need(kQ, {kE}, wg::Epilogue::Add);
    need(kE, {d.n_ff, d.n_ff}, wg::Epilogue::SwiGLU);
    need(d.n_ff, {kE}, wg::Epilogue::Add);
}

uint64_t dspark_ws_bytes(const DsparkGeometry& d) {
    size_t p = 0, t = 0;
    ws_need(d, p, t);
    return (uint64_t) (std::max<size_t>(p, 1) + std::max<size_t>(t, 1)) * 4;
}

}  // namespace

// ---- weights --------------------------------------------------------------------------------------------------------------

DsparkWeights::~DsparkWeights() {
#if defined(BASALT_HIP)
    if (peer_dev_ >= 0 && !peer_allocs_.empty()) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(peer_dev_);
        for (void* p : peer_allocs_) cudaFree(p);
        cudaSetDevice(prev);
    }
#endif
    for (void* p : allocs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

void* DsparkWeights::mapped(size_t bytes, bool& ok) {
    void* h = nullptr;
    void* d = nullptr;
    if (!ok || cudaHostAlloc(&h, std::max<size_t>(bytes, 16), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    pinned_.push_back(h);
    if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    return d;
}

void* DsparkWeights::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    allocs_.push_back(p);
    bytes_ += bytes;
    return p;
}

model::Result dspark_plan(const Pack& pack, core::LoadPlan& reads, int file, int device, std::unique_ptr<DsparkWeights>& out) {
    out.reset();
    const DsparkGeometry& d = pack.dspark;
    if (!d.present) return {};
    const Geometry& g = pack.geo;
    auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "inkling2: the drafter: " + e}; };
    // the layout the kernels are built for
    if (d.n_layers != kDsMixes - 1 || d.block != kDsBlock || d.n_head != kHeads || d.n_head_kv != kKvHeads ||
        d.head_dim != kHeadDim || d.markov_rank != kDsRank || d.n_ff <= 0 || d.n_ff % 256 || d.window <= 0 ||
        (int) d.swa.size() != d.n_layers || (int) d.targets.size() != kDsTargets || g.n_embd != kE)
        return fail("a DSpark layout this engine does not run (3 layers of 24 query and 8 key/value heads of 128, a block of 8, "
                    "a rank-256 Markov head, 4 target features)");
    for (int k = 0; k + 1 < kDsTargets; ++k)
        if (d.targets[(size_t) k] < 0 || d.targets[(size_t) k] >= (int) g.visits.size() ||
            (k > 0 && d.targets[(size_t) k] <= d.targets[(size_t) k - 1]))
            return fail("its target visits are not in order within the target's visits");
    if (d.targets.back() != (int) g.visits.size()) return fail("its last target is not the target's final normed state");

    auto w = std::make_unique<DsparkWeights>();
    w->geo = d;
    w->n_vocab = g.n_vocab;
    w->logit_softcap = g.logit_softcap;
    bool ok = true;
    std::string err;
    // a tensor of the pack to the card: its type and size checked, read as it is or rounded as it loads
    auto load = [&](const std::string& name, int type, uint64_t values, core::Conv conv, uint64_t dst_bytes, bool host = false) -> void* {
        if (!ok) return nullptr;
        const TensorRef* t = pack.find(name);
        const uint64_t want = values * (type == kTypeF32 ? 4 : 2);
        if (!t || t->type != type || t->bytes != want) {
            err = name + (t ? " has another type or size" : " is missing");
            ok = false;
            return nullptr;
        }
        void* p = host ? w->mapped(dst_bytes, ok) : w->dev(dst_bytes, ok);
        if (!ok) {
            err = std::string("out of ") + (host ? "pinned host" : "device") + " memory for " + name;
            return nullptr;
        }
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        if (host) it.host = (uint8_t*) w->pinned_.back();
        else it.dev = p;
        it.device = device;
        it.conv = conv;
        reads.add(it);
        return p;
    };
    auto f32 = [&](const std::string& name, uint64_t n) { return (float*) load(name, kTypeF32, n, core::Conv::Copy, n * 4); };
    auto bf16 = [&](const std::string& name, uint64_t n) { return (uint16_t*) load(name, kTypeBF16, n, core::Conv::Copy, n * 2); };
    auto q8 = [&](const std::string& name, uint64_t rows, uint64_t n_in) {
        return load(name, kTypeBF16, rows * n_in, core::Conv::Bf16ToQ8_0, q8_bytes(rows, n_in));
    };
    auto q8_into = [&](const std::string& name, uint64_t rows, uint64_t n_in, void* dst) {
        if (!ok) return;
        const TensorRef* t = pack.find(name);
        const uint64_t want = rows * n_in * 2;
        if (!t || t->type != kTypeBF16 || t->bytes != want) {
            err = name + (t ? " has another type or size" : " is missing");
            ok = false;
            return;
        }
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        it.dev = dst;
        it.device = device;
        it.conv = core::Conv::Bf16ToQ8_0;
        reads.add(it);
    };
    w->layer.assign((size_t) d.n_layers, DsparkLayer{});
    for (int l = 0; l < d.n_layers; ++l) {
        DsparkLayer& L = w->layer[(size_t) l];
        const std::string b = "dspark.blk." + std::to_string(l) + ".";
        L.local = d.swa[(size_t) l];
        L.wq = q8(b + "attn_q.weight", kQ, kE);
        L.wk = q8(b + "attn_k.weight", kKV, kE);
        L.wv = q8(b + "attn_v.weight", kKV, kE);
        L.wo = q8(b + "attn_output.weight", kE, kQ);
        const size_t kv_half = (size_t) q8_bytes(kKV, kE);
        L.kv_ctx = w->dev(2 * kv_half, ok);
        L.k_ctx = L.kv_ctx;
        L.v_ctx = L.kv_ctx ? static_cast<uint8_t*>(L.kv_ctx) + kv_half : nullptr;
        q8_into(b + "attn_k_ctx.weight", kKV, kE, L.k_ctx);
        q8_into(b + "attn_v_ctx.weight", kKV, kE, L.v_ctx);
        L.gate = q8(b + "ffn_gate.weight", (uint64_t) d.n_ff, kE);
        L.up = q8(b + "ffn_up.weight", (uint64_t) d.n_ff, kE);
        L.down = q8(b + "ffn_down.weight", kE, (uint64_t) d.n_ff);
        L.attn_norm = f32(b + "attn_norm.weight", kE);
        L.post_norm = f32(b + "post_attention_norm.weight", kE);
        L.dflare_norm = f32(b + "dflare_norm.weight", kE);
        L.q_norm = f32(b + "attn_q_norm.weight", kHeadDim);
        L.k_norm = f32(b + "attn_k_norm.weight", kHeadDim);
        L.k_ctx_norm = f32(b + "attn_k_ctx_norm.weight", kHeadDim);
        L.fp4_scale = (float*) w->dev(kFp4Mats * 4, ok);
    }
    w->alpha = f32("dspark.fuse_weight", kDsMixes * kDsTargets);   // the raw weights; finish() softmaxes them in place
    w->mask = f32("dspark.mask_embed", kE);
    w->norm = f32("dspark.norm.weight", kE);
    w->markov_norm = f32("dspark.markov.dflare_norm.weight", kE);
    bool w1_host = true;
    {   // the Markov head's token rows: in device VRAM on HIP when ample VRAM is free, else mapped host memory
        const uint64_t n = (uint64_t) g.n_vocab * kDsRank;
#if defined(BASALT_HIP)
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        size_t free_b = 0, total_b = 0;
        if (cudaSetDevice(device) == cudaSuccess && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
            free_b > (20ull << 30)) {
            w1_host = false;
        }
        cudaSetDevice(prev_dev);
#endif
        w->w1 = (uint16_t*) load("dspark.markov.w1.weight", kTypeBF16, n, core::Conv::Copy, n * 2, w1_host);
    }
    w->rnn_w = bf16("dspark.markov.rnn.weight", (uint64_t) kDsRnn * (2 * kDsRank + 2 * kE));
    w->rnn_b = f32("dspark.markov.rnn.bias", kDsRnn);
    w->out_w = bf16("dspark.markov.out.weight", (uint64_t) kE * kDsRank);
    w->out_b = f32("dspark.markov.out.bias", kE);
    if (!ok) return fail(err);
    w->w_sp = (uint16_t*) w->dev((size_t) kDsRnn * 2 * kDsRank * 2, ok);
    w->w_h = (uint16_t*) w->dev((size_t) kDsRnn * kE * 2, ok);
    w->w_f = (uint16_t*) w->dev((size_t) kDsRnn * kE * 2, ok);
    w->fold = w->dev(q8_bytes((uint64_t) g.n_vocab, kDsRank), ok);
    w->fold_b = (float*) w->dev((size_t) g.n_vocab * 4, ok);
    w->fold_bp = (float*) w->dev((size_t) dspark_screen_rows(g.n_vocab) * 4, ok);
    w->head_sc = w->dev(dspark_screen_bytes(kE, g.n_vocab), ok);
    w->fold_sc = w->dev(dspark_screen_bytes(kDsRank, g.n_vocab), ok);
    if (!ok) return fail("out of device memory");
    basalt::log::info("basalt inkling2", "drafter: DSpark, %d layers reading target visits %d, %d, %d, %.2f GiB on the GPU (NVFP4 block products, Q8_0 context projections, the screen's copies), "
                      "%.0f MB of token rows in %s memory",
                      d.n_layers, d.targets[0], d.targets[1], d.targets[2], (double) w->bytes() / (double) (1ull << 30),
                      (double) g.n_vocab * kDsRank * 2 / 1e6, w1_host ? "host" : "GPU");
    out = std::move(w);
    return {};
}

model::Result DsparkWeights::finish(const void* head_q8, const uint16_t* emb, const float* en, void* stream) {
    head = head_q8;
    embedding = emb;
    embed_norm = en;
    if (finished_) return {};
    const cudaStream_t s = (cudaStream_t) stream;
    float raw[kDsMixes * kDsTargets], al[kDsMixes * kDsTargets];
    if (cudaMemcpy(raw, alpha, sizeof(raw), cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "inkling2: the drafter's fuse weights cannot be read"};
    for (int j = 0; j < kDsMixes; ++j) {   // softmax over the targets, in double
        double m = raw[j * kDsTargets], z = 0;
        for (int k = 1; k < kDsTargets; ++k) m = std::max(m, (double) raw[j * kDsTargets + k]);
        for (int k = 0; k < kDsTargets; ++k) z += std::exp((double) raw[j * kDsTargets + k] - m);
        for (int k = 0; k < kDsTargets; ++k) al[j * kDsTargets + k] = (float) (std::exp((double) raw[j * kDsTargets + k] - m) / z);
    }
    cudaMemcpyAsync(alpha, al, sizeof(al), cudaMemcpyHostToDevice, s);
    try {
        dspark_split_rnn(rnn_w, w_sp, w_h, w_f, s);
        dspark_fold(head, n_vocab, out_w, out_b, fold, fold_b, s);
        dspark_screen_pack(head, kE, n_vocab, head_sc, s);
        dspark_screen_pack(fold, kDsRank, n_vocab, fold_sc, s);
        dspark_screen_order(fold_b, n_vocab, fold_bp, s);
        // the block's products rounded from their Q8_0 to NVFP4 planes in place (the planes are shorter), through a copy of
        // each: the drafts' precision only, every draft is verified exactly; about half the bytes a block reads
        const uint64_t ff = (uint64_t) geo.n_ff;
        void* tmp = nullptr;
        if (cudaMalloc(&tmp, q8_bytes(ff, kE)) != cudaSuccess) throw std::runtime_error("out of device memory rounding its products");
        for (DsparkLayer& L : layer) {
            const struct { void* w; uint64_t rows, K; } m[kFp4Mats] = {
                {L.wq, kQ, kE}, {L.wk, kKV, kE}, {L.wv, kKV, kE}, {L.wo, kE, kQ}, {L.gate, ff, kE}, {L.up, ff, kE}, {L.down, kE, ff}};
            for (int i = 0; i < kFp4Mats; ++i) {
                cudaMemcpyAsync(tmp, m[i].w, q8_bytes(m[i].rows, m[i].K), cudaMemcpyDeviceToDevice, s);
                bk::nvfp4p::from_q8(tmp, (int64_t) m[i].rows, (int64_t) m[i].K, m[i].w, L.fp4_scale + i, s);
            }
        }
        const cudaError_t e = cudaStreamSynchronize(s);
        cudaFree(tmp);
        if (e != cudaSuccess) throw std::runtime_error("rounding its products failed");
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("inkling2: the drafter: ") + e.what()};
    }
    if (cudaStreamSynchronize(s) != cudaSuccess) return {model::Status::Error, "inkling2: the drafter's folds failed"};
    // the projection as loaded is no longer read: its split columns are
    allocs_.erase(std::find(allocs_.begin(), allocs_.end(), (void*) rnn_w));
    cudaFree(rnn_w);
    bytes_ -= (uint64_t) kDsRnn * (2 * kDsRank + 2 * kE) * 2;
    rnn_w = nullptr;
    finished_ = true;
    return {};
}

#if defined(BASALT_HIP)
model::Result DsparkWeights::init_peer(int dev0, int dev1) {
    if (!finished_ || peer_ready() || dev1 < 0 || dev1 == dev0) return {};
    const int n_tiles = (int) ((n_vocab + 31) / 32);
    if (n_tiles < 2) return {};
    int prev = 0;
    cudaGetDevice(&prev);
    int c01 = 0, c10 = 0;
    if (cudaDeviceCanAccessPeer(&c01, dev0, dev1) != cudaSuccess || cudaDeviceCanAccessPeer(&c10, dev1, dev0) != cudaSuccess ||
        !c01 || !c10) {
        (void) cudaGetLastError();
        return {};
    }
    if (cudaSetDevice(dev0) == cudaSuccess) {
        (void) cudaDeviceEnablePeerAccess(dev1, 0);
        (void) cudaGetLastError();
    }
    if (cudaSetDevice(dev1) == cudaSuccess) {
        (void) cudaDeviceEnablePeerAccess(dev0, 0);
        (void) cudaGetLastError();
    }
    const int t0 = n_tiles / 2, t1 = n_tiles - t0;
    const size_t hs_bytes = dspark_screen_bytes(kE, (int64_t) t1 * 32);
    const size_t fs_bytes = dspark_screen_bytes(kDsRank, (int64_t) t1 * 32);
    const size_t fbp_bytes = (size_t) t1 * 32 * sizeof(float);

    void *hs_p = nullptr, *fs_p = nullptr;
    float* fbp_p = nullptr;
    if (cudaSetDevice(dev1) != cudaSuccess || cudaMalloc(&hs_p, hs_bytes) != cudaSuccess ||
        cudaMalloc(&fs_p, fs_bytes) != cudaSuccess || cudaMalloc(&fbp_p, fbp_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        if (hs_p) cudaFree(hs_p);
        if (fs_p) cudaFree(fs_p);
        if (fbp_p) cudaFree(fbp_p);
        cudaSetDevice(prev);
        return {model::Status::Error, "inkling2: out of peer device memory for DSpark screen"};
    }

    size_t wq_off = 0, wq_b = 0, sc_src = 0, sc_dst = 0, sc_b = 0;
    dspark_screen_split_offsets(kE, n_vocab, t0, t1, wq_off, wq_b, sc_src, sc_dst, sc_b);
    bool copy_ok =
        cudaMemcpyPeerAsync((char*) hs_p, dev1, (const char*) head_sc + wq_off, dev0, wq_b, nullptr) == cudaSuccess &&
        cudaMemcpyPeerAsync((char*) hs_p + sc_dst, dev1, (const char*) head_sc + sc_src, dev0, sc_b, nullptr) == cudaSuccess;

    dspark_screen_split_offsets(kDsRank, n_vocab, t0, t1, wq_off, wq_b, sc_src, sc_dst, sc_b);
    copy_ok = copy_ok &&
              cudaMemcpyPeerAsync((char*) fs_p, dev1, (const char*) fold_sc + wq_off, dev0, wq_b, nullptr) == cudaSuccess &&
              cudaMemcpyPeerAsync((char*) fs_p + sc_dst, dev1, (const char*) fold_sc + sc_src, dev0, sc_b, nullptr) == cudaSuccess &&
              cudaMemcpyPeerAsync(fbp_p, dev1, fold_bp + (size_t) t0 * 32, dev0, fbp_bytes, nullptr) == cudaSuccess &&
              cudaDeviceSynchronize() == cudaSuccess;
    cudaSetDevice(prev);
    if (!copy_ok) {
        cudaSetDevice(dev1);
        cudaFree(hs_p);
        cudaFree(fs_p);
        cudaFree(fbp_p);
        cudaSetDevice(prev);
        return {model::Status::Error, "inkling2: copying DSpark peer screen failed"};
    }
    peer_dev_ = dev1;
    tiles0_ = t0;
    tiles1_ = t1;
    head_sc_peer_ = hs_p;
    fold_sc_peer_ = fs_p;
    fold_bp_peer_ = fbp_p;
    peer_allocs_.push_back(hs_p);
    peer_allocs_.push_back(fs_p);
    peer_allocs_.push_back(fbp_p);
    return {};
}
#endif

DsHead DsparkWeights::head_args() const {
    DsHead h;
    h.head = head;
    h.fold = fold;
    h.fold_b = fold_b;
    h.fold_bp = fold_bp;
    h.head_sc = head_sc;
    h.fold_sc = fold_sc;
    h.n_vocab = n_vocab;
    h.cap = logit_softcap;
    return h;
}

uint64_t dspark_session_bytes(const Pack& pack, int64_t context, int tap_rows) {
    const DsparkGeometry& d = pack.dspark;
    if (!d.present) return 0;
    const uint64_t E = kE, V = (uint64_t) pack.geo.n_vocab, ff = (uint64_t) d.n_ff, R = kDsBlock;
    uint64_t n = 4ull * (uint64_t) tap_rows * E * 4;                              // the tap
#if defined(BASALT_HIP)
    const uint64_t cb = (uint64_t) std::min(std::max(tap_rows, kSlice), kCommitBatchMax);
    n += 3 * cb * E * 4 + kFrRing * E * 4 + 2 * cb * kKV * 4 + cb * 3 * 4 + 64 + cb * E * 2;
#else
    n += 3 * kSlice * E * 4 + kFrRing * E * 4 + 2 * kSlice * kKV * 4 + 64;        // a commit step's rows
#endif
    n += bk::native_q8_1_bytes(kE, kSlice);
    for (int l = 0; l < d.n_layers; ++l)                                           // the caches, fp16 K and V
        n += 2ull * (uint64_t) (d.swa[(size_t) l] ? ring_cells(d) : full_cells(context)) * kKV * 2;
    n += (2 * R * E + 3 * R * kQ) * 4;                                             // the block's rows
    n += 2 * bk::wgemm::act_bytes((int64_t) std::max<uint64_t>(ff, kQ)) + dspark_ws_bytes(d) + 1024;   // the window gemm's
    n += bk::gqa_decode_scratch_floats(std::max(ring_cells(d), full_cells(context)), kDsBlock, kHeads, kHeadDim) * 4;
    n += ((uint64_t) kDsDrafts * dspark_screen_rows((int64_t) V) + (uint64_t) kDsDrafts * kDsRnn + kDsRnn + 3 * kDsRank) * 4;   // the head's
    n += bk::native_q8_1_bytes(kE, kDsDrafts) + bk::native_q8_1_bytes(kDsRank, kDsDrafts) + dspark_head_scratch_bytes((int64_t) V) + 1024;
    return n;
}

// ---- the session's hook ---------------------------------------------------------------------------------------------------

void DsparkHook::destroy_graphs() {
#if defined(BASALT_HIP)
    if (peer_dev_ >= 0) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(peer_dev_);
        if (peer_stream_) cudaStreamSynchronize((cudaStream_t) peer_stream_);
        for (cudaGraphExec_t& g : g_head_peer_) {
            if (g) { cudaGraphExecDestroy(g); g = nullptr; }
        }
        cudaSetDevice(prev);
    }
#endif
    for (int i = 0; i < kDsBlock; ++i)
        for (int b = 0; b < kAttBuckets; ++b) {
            if (g_full_[i][b]) { cudaGraphExecDestroy(g_full_[i][b]); g_full_[i][b] = nullptr; }
            g_seen_[i][b] = false;
        }
}

DsparkHook::~DsparkHook() {
    destroy_graphs();
    dspark_kv_staging_free(this);
#if defined(BASALT_HIP)
    if (peer_dev_ >= 0) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(peer_dev_);
        for (void* p : uncached_peer_allocs_) tp2_free_dev(p);
        for (void* p : peer_allocs_) cudaFree(p);
        cudaSetDevice(prev);
    }
    for (void* p : uncached_allocs_) tp2_free_dev(p);
#endif
    if (dump_) {
        basalt::log::info("basalt inkling2", "--diag-dump: %lld drafts, %lld screened picks differ from the exact head's",
                          (long long) dump_drafts_, (long long) dump_differ_);
        std::fclose(dump_);
    }
    for (void* p : allocs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

void* DsparkHook::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    cudaMemset(p, 0, std::max<size_t>(bytes, 16));
    allocs_.push_back(p);
    return p;
}

bool DsparkHook::init(const DsparkWeights* w, const Geometry& g, int64_t context, int tap_rows, const std::string& dump,
                      std::string& err, int dev0, int peer_dev, void* peer_stream) {
    if (!w) return true;
    const DsparkGeometry& d = w->geo;
    const size_t E = kE, V = (size_t) w->n_vocab, ff = (size_t) d.n_ff, R = kDsBlock;
    bool ok = true;
    auto f = [&](size_t n) { return (float*) dev(n * 4, ok); };
    tap_rows_ = std::max(tap_rows, kSlice);
    context_ = context;
    slot_.assign(g.visits.size(), -1);
    for (int k = 0; k + 1 < kDsTargets; ++k) slot_[(size_t) d.targets[(size_t) k]] = k;
    tap_ = f(4 * (size_t) tap_rows_ * E);
#if defined(BASALT_HIP)
    commit_batch_ = std::min(tap_rows_, kCommitBatchMax);
    mix_ = f(3 * (size_t) commit_batch_ * E);
    fr_ = f(kFrRing * E);
    pos3_ = (int32_t*) dev((size_t) commit_batch_ * 3 * 4, ok);
    kb_ = f((size_t) commit_batch_ * kKV);
    vb_ = f((size_t) commit_batch_ * kKV);
    act_ = dev(bk::native_q8_1_bytes(kE, kSlice), ok);
    act_fp16_ = (uint16_t*) dev((size_t) commit_batch_ * E * 2, ok);
#else
    mix_ = f(3 * kSlice * E);
    fr_ = f(kFrRing * E);
    pos3_ = (int32_t*) dev(kSlice * 3 * 4, ok);
    kb_ = f(kSlice * kKV);
    vb_ = f(kSlice * kKV);
    act_ = dev(bk::native_q8_1_bytes(kE, kSlice), ok);
#endif
    cache_.assign((size_t) d.n_layers, Cache{});
    for (int l = 0; l < d.n_layers; ++l) {
        Cache& c = cache_[(size_t) l];
        c.ring = d.swa[(size_t) l];
        c.cap = c.ring ? ring_cells(d) : full_cells(context);
        c.k = (uint16_t*) dev((size_t) c.cap * kKV * 2, ok);
        c.v = (uint16_t*) dev((size_t) c.cap * kKV * 2, ok);
    }
    x_ = f(R * E);
    h_ = f(R * E);
    q_ = f(R * kQ);
    qr_ = f(R * kQ);
    attn_ = f(R * kQ);
    act_a_ = dev(bk::wgemm::act_bytes(kQ), ok);
    act_h_ = dev(bk::wgemm::act_bytes((int64_t) ff), ok);
    {
        size_t pf = 0, tk = 0;
        ws_need(d, pf, tk);
        ws_.partial = f(std::max<size_t>(pf, 1));
        ws_.tickets = (int32_t*) dev(std::max<size_t>(tk, 1) * 4, ok);   // zeroed by dev()
        ws_.partial_floats = pf;
        ws_.tickets_n = tk;
    }
    pos3b_ = (int32_t*) dev(R * 3 * 4, ok);
    att_cells_ = std::max(ring_cells(d), full_cells(context));
    att_scr_ = f(bk::gqa_decode_scratch_floats(att_cells_, kDsBlock, kHeads, kHeadDim));
    att_tickets_ = (int32_t*) dev(32 * 4, ok);
    approx_ = f((size_t) kDsDrafts * dspark_screen_rows((int64_t) V));
    hq_ = dev(bk::native_q8_1_bytes(kE, kDsDrafts), ok);
    ctx_h_ = f((size_t) kDsDrafts * kDsRnn);
    ctx_f_ = f(kDsRnn);
    state_ = f(2 * kDsRank);
    latent_ = f(kDsRank);
    lat_q_ = dev(bk::native_q8_1_bytes(kDsRank, kDsDrafts), ok);
    // Always keep head_scr_ in normal cached GPU 0 VRAM (never uncached!); >= 72 KiB fits 128-CTA SoA summaries too.
    head_scr_ = dev(std::max(dspark_head_scratch_bytes((int64_t) V), (size_t) 73728), ok);
#if defined(BASALT_HIP)
    dev0_ = dev0;
    cu0_ = query_cu_count(dev0_);
    norm_ss_ = f(256 * 8);
    norm_done_ = (int32_t*) dev(16, ok);
    hq_act_ = dev((size_t) kDsDrafts * sizeof(DsHeadActRow), ok);
    lat_act_ = dev((size_t) kDsDrafts * sizeof(DsFoldAct), ok);
    pick_bar_ = (uint32_t*) dev(4 * sizeof(uint32_t), ok);
    cta_summary_ = (DsPeerTop64*) dev(64 * sizeof(DsPeerTop64), ok);
    persist_bar_ = (uint32_t*) dev(4 * sizeof(uint32_t), ok);
#else
    (void) dev0;
    (void) peer_dev;
    (void) peer_stream;
#endif
    prev_ = (int32_t*) dev(4, ok);
    w1_row_ = (uint16_t*) dev(kDsRank * 2, ok);
    ids_d_ = (int32_t*) dev(kDsBlock * 4, ok);
    conf_d_ = f(kDsBlock);
    frc_ = f(E);
    meta_d_ = (DsMeta*) dev(sizeof(DsMeta), ok);
    if (ok && cudaMallocHost((void**) &meta_h_, sizeof(DsMeta)) != cudaSuccess) ok = false;
    if (meta_h_) {
        std::memset(meta_h_, 0, sizeof(DsMeta));
        pinned_.push_back(meta_h_);
    }
    if (ok && (cudaMallocHost((void**) &ids_h_, kDsBlock * 4) != cudaSuccess ||
               cudaMallocHost((void**) &conf_h_, kDsBlock * 4) != cudaSuccess ||
               cudaMallocHost((void**) &made_h_, sizeof(int32_t)) != cudaSuccess))
        ok = false;
    if (ids_h_) pinned_.push_back(ids_h_);
    if (conf_h_) pinned_.push_back(conf_h_);
    if (made_h_) {
        *made_h_ = 0;
        pinned_.push_back(made_h_);
    }
    if (!dump.empty()) {
        dump_logits_ = f((size_t) kDsDrafts * V);
        const std::string path = dump + "/dspark.bin";
        dump_ = std::fopen(path.c_str(), "wb");
        if (!dump_) basalt::log::warn("basalt inkling2", "--diag-dump: cannot write %s", path.c_str());
    }
    if (!ok) {
        err = "out of device memory for the drafter";
        return false;
    }
    w_ = w;
#if defined(BASALT_HIP)
    if (!attach_peer(dev0, peer_dev, peer_stream, err)) return false;
#endif
    return true;
}

#if defined(BASALT_HIP)
bool DsparkHook::attach_peer(int dev0, int peer_dev, void* peer_stream, std::string& err) {
    if (!w_ || !w_->peer_ready() || dump_ || peer_dev < 0 || !peer_stream || peer_ready()) return true;
    dev0_ = dev0;
    destroy_graphs();
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(dev0_);

    bool ok = true;
    std::vector<void*> new_dev0, new_unc0, new_dev1, new_unc1;
    auto alloc0 = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) { ok = false; return nullptr; }
        cudaMemset(p, 0, std::max<size_t>(bytes, 16));
        new_dev0.push_back(p);
        return p;
    };
    auto unc0 = [&](size_t bytes) -> void* {
        void* p = ok ? tp2_alloc_uncached(std::max<size_t>(bytes, 16)) : nullptr;
        if (!p) { ok = false; return nullptr; }
        cudaMemset(p, 0, std::max<size_t>(bytes, 16));
        new_unc0.push_back(p);
        return p;
    };

    DsPeerTop64* p_top64 = (DsPeerTop64*) unc0((size_t) kDsDrafts * sizeof(DsPeerTop64));
    uint32_t* f_1to0 = (uint32_t*) unc0(64);
    uint32_t* s0_sig = (uint32_t*) alloc0(16);
    uint32_t* s0_wait = (uint32_t*) alloc0(16);
    int32_t* t_0to1 = (int32_t*) alloc0(16);

    cudaSetDevice(peer_dev);
    auto alloc1 = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) { ok = false; return nullptr; }
        cudaMemset(p, 0, std::max<size_t>(bytes, 16));
        new_dev1.push_back(p);
        return p;
    };
    auto unc1 = [&](size_t bytes) -> void* {
        void* p = ok ? tp2_alloc_uncached(std::max<size_t>(bytes, 16)) : nullptr;
        if (!p) { ok = false; return nullptr; }
        cudaMemset(p, 0, std::max<size_t>(bytes, 16));
        new_unc1.push_back(p);
        return p;
    };

    float* ap_p = (float*) alloc1((size_t) kDsDrafts * (size_t) w_->tiles1() * 32 * sizeof(float));
    void* hscr_p = alloc1(std::max(dspark_head_scratch_bytes((int64_t) w_->tiles1() * 32), (size_t) 73728));
    const size_t hq_peer_bytes = std::max(bk::native_q8_1_bytes(kE, kDsDrafts), (size_t) kDsDrafts * sizeof(DsHeadActRow));
    const size_t lq_peer_bytes = std::max(bk::native_q8_1_bytes(kDsRank, kDsDrafts), (size_t) kDsDrafts * sizeof(DsFoldAct));
    void* hq_p = unc1(hq_peer_bytes);
    void* lq_p = unc1(lq_peer_bytes);
    void* hq_pc = alloc1(hq_peer_bytes);
    void* lq_pc = alloc1(lq_peer_bytes);
    uint32_t* lq_cseq = (uint32_t*) alloc1(16);
    DsPeerTop64* csum_p = (DsPeerTop64*) alloc1(64 * sizeof(DsPeerTop64));
    uint32_t* pbar_p = (uint32_t*) alloc1(16);
    uint32_t* f_0to1 = (uint32_t*) unc1(64);
    uint32_t* s1_sig = (uint32_t*) alloc1(16);
    uint32_t* s1_wait = (uint32_t*) alloc1(16);
    int32_t* t_1 = (int32_t*) alloc1(16);

    if (!ok) {
        for (void* p : new_unc1) tp2_free_dev(p);
        for (void* p : new_dev1) cudaFree(p);
        cudaSetDevice(dev0_);
        for (void* p : new_unc0) tp2_free_dev(p);
        for (void* p : new_dev0) cudaFree(p);
        cudaSetDevice(prev);
        err = "out of device memory for DSpark peer head";
        return false;
    }
    cudaSetDevice(prev);

    for (void* p : new_dev0) allocs_.push_back(p);
    for (void* p : new_unc0) uncached_allocs_.push_back(p);
    for (void* p : new_dev1) peer_allocs_.push_back(p);
    for (void* p : new_unc1) uncached_peer_allocs_.push_back(p);

    peer_top64_ = p_top64;
    flag_1to0_ = f_1to0;
    seq_0_sig_ = s0_sig;
    seq_0_wait_ = s0_wait;
    ticket_0to1_ = t_0to1;
    approx_peer_ = ap_p;
    head_scr_peer_ = hscr_p;
    hq_peer_ = hq_p;
    lat_q_peer_ = lq_p;
    hq_peer_cached_ = hq_pc;
    lat_q_peer_cached_ = lq_pc;
    lat_cached_seq_ = lq_cseq;
    cta_summary_peer_ = csum_p;
    persist_bar_peer_ = pbar_p;
    flag_0to1_ = f_0to1;
    seq_1_sig_ = s1_sig;
    seq_1_wait_ = s1_wait;
    ticket_1_ = t_1;
    peer_dev_ = peer_dev;
    cu1_ = query_cu_count(peer_dev_);
    peer_stream_ = peer_stream;
    return true;
}

bool DsparkHook::use_peer_for(int n) const {
    return peer_ready() && n >= peer_step_min_n();
}
#endif

int DsparkHook::slot_of_visit(int visit) const {
    return w_ && visit >= 0 && visit < (int) slot_.size() ? slot_[(size_t) visit] : -1;
}

void DsparkHook::commit(const int32_t* pos_d, int rows, void* stream) {
    if (!w_ || rows <= 0) return;
    const DsparkGeometry& d = w_->geo;
    DsMixArgs ma;
    ma.alpha = w_->alpha;
    for (int l = 0; l < d.n_layers; ++l) ma.norm[l] = w_->layer[(size_t) l].dflare_norm;
    ma.norm[kDsMixes - 1] = w_->markov_norm;
    ma.eps = d.rms_eps;
    const bk::RopeSpec rope = rope_of(d);
    for (int r0 = 0; r0 < rows; r0 += kSlice) {
        const int n = std::min(kSlice, rows - r0);
        dspark_mix(tap_ + (size_t) r0 * kE, (int64_t) tap_rows_ * kE, n, ma, mix_, (int64_t) kSlice * kE, pos_d + r0, fr_, kFrRing,
                   pos3_, stream);
        for (int l = 0; l < d.n_layers; ++l) {
            const DsparkLayer& L = w_->layer[(size_t) l];
            const Cache& c = cache_[(size_t) l];
            bk::native_quantize_q8_1(mix_ + (size_t) l * kSlice * kE, act_, kE, n, stream);
            bk::Q80Segments seg;
            seg.n = 2;
            seg.row0[0] = 0;
            seg.n_out[0] = kKV;
            seg.x[0] = act_;
            seg.y[0] = kb_;
            seg.row0[1] = kKV;
            seg.n_out[1] = kKV;
            seg.x[1] = act_;
            seg.y[1] = vb_;
            bk::native_q8_0_mmvq_segments(L.kv_ctx, seg, kE, n, stream);
            bk::attn_qk_prepare(nullptr, kb_, vb_, nullptr, L.k_ctx_norm, d.rms_eps, rope, pos3_, n, 0, kKvHeads, nullptr, c.k, c.v,
                                0, stream, kHeadDim, false, c.cap, pos_d + r0);
        }
    }
}

#if defined(BASALT_HIP)
void DsparkHook::commit_prompt(const int32_t* pos_d, int64_t pos0, int rows, int tap_row_off, int64_t prompt_end,
                               void* stream, const float* const* ext_taps) {
    if (!w_ || rows <= 0) return;
    if ((rows <= kSlice && tap_row_off == 0) || commit_batch_ <= kSlice) {
        // Fallback when commit_batch_ is tiny (should not occur on prompt path where tap_rows >= kPromptChunk).
        commit(pos_d, rows, stream);
        return;
    }
    const DsparkGeometry& d = w_->geo;
    DsMixArgs ma;
    ma.alpha = w_->alpha;
    for (int l = 0; l < d.n_layers; ++l) ma.norm[l] = w_->layer[(size_t) l].dflare_norm;
    ma.norm[kDsMixes - 1] = w_->markov_norm;
    ma.eps = d.rms_eps;
    const bk::RopeSpec rope = rope_of(d);
    const char* q8_env = std::getenv("BASALT_Q8_PREFILL_I8");
    const bool use_i8 = (q8_env && q8_env[0] == '1' && q8_env[1] == '\0');
    const int64_t swa_keep_from = (!dump_ && prompt_end > 0) ? (prompt_end - (int64_t) (d.window + kDsBlock)) : -1;
    (void) ext_taps;
    for (int r0 = 0; r0 < rows; r0 += commit_batch_) {
        const int n = std::min(commit_batch_, rows - r0);
        const int64_t batch_end = pos0 + r0 + n;
        dspark_mix(tap_ + (size_t) (tap_row_off + r0) * kE, (int64_t) tap_rows_ * kE, n, ma, mix_,
                   (int64_t) commit_batch_ * kE, pos_d + r0, fr_, kFrRing, pos3_, stream);
        for (int l = 0; l < d.n_layers; ++l) {
            const DsparkLayer& L = w_->layer[(size_t) l];
            const Cache& c = cache_[(size_t) l];
            if (c.ring && swa_keep_from > 0 && batch_end <= swa_keep_from) continue;
            if (use_i8) {
                int8_t* aq = reinterpret_cast<int8_t*>(act_fp16_);
                uint16_t* ad = reinterpret_cast<uint16_t*>(
                    reinterpret_cast<uint8_t*>(aq) + (((size_t) n * kE + 15u) & ~static_cast<size_t>(15u)));
                basalt::prefill::q8hip::f32_to_q8_soa(mix_ + (size_t) l * commit_batch_ * kE, aq, ad, n, kE, stream);
                basalt::prefill::q8hip::gemm_q8(aq, ad, (const uint8_t*) L.k_ctx, kb_, n, kKV, kE, stream);
                basalt::prefill::q8hip::gemm_q8(aq, ad, (const uint8_t*) L.v_ctx, vb_, n, kKV, kE, stream);
            } else {
                basalt::prefill::q8hip::f32_to_fp16(mix_ + (size_t) l * commit_batch_ * kE, act_fp16_, (int64_t) n * kE, stream);
                basalt::prefill::q8hip::gemm(act_fp16_, (const uint8_t*) L.k_ctx, kb_, n, kKV, kE, stream);
                basalt::prefill::q8hip::gemm(act_fp16_, (const uint8_t*) L.v_ctx, vb_, n, kKV, kE, stream);
            }
            bk::attn_qk_prepare(nullptr, kb_, vb_, nullptr, L.k_ctx_norm, d.rms_eps, rope, pos3_, n, 0, kKvHeads,
                                nullptr, c.k, c.v, 0, stream, kHeadDim, false, c.cap, pos_d + r0);
        }
    }
}
#endif

void DsparkHook::note(int64_t pos0, int rows) {
    if (!w_ || rows <= 0) return;
    if (pos0 > hi_ || pos0 + rows < lo_) lo_ = pos0;   // a gap or a jump back: the record starts again at this run
    else lo_ = std::min(lo_, pos0);
    hi_ = pos0 + rows;
    if (dump_) {   // 'C', pos0, rows, then each row's four features
        std::vector<float> h((size_t) kDsTargets * rows * kE), row((size_t) kDsTargets * kE);
        cudaDeviceSynchronize();
        for (int k = 0; k < kDsTargets; ++k)
            cudaMemcpy(h.data() + (size_t) k * rows * kE, tap(k), (size_t) rows * kE * 4, cudaMemcpyDeviceToHost);
        const int32_t n = rows;
        std::fputc('C', dump_);
        std::fwrite(&pos0, 8, 1, dump_);
        std::fwrite(&n, 4, 1, dump_);
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < kDsTargets; ++k) std::memcpy(&row[(size_t) k * kE], &h[((size_t) k * rows + r) * kE], kE * 4);
            std::fwrite(row.data(), 4, row.size(), dump_);
        }
    }
}

// The block's stage k (0 .. layers): the post-attention half of layer k - 1 (k > 0), then the pre-attention half of layer k
// (k < layers) or the final norm and the head's `n` drafts (k = layers). Everything a stage reads of the block's anchor and
// position is on the device (meta_d_), so a stage is captured once and replayed.
void DsparkHook::stage(int k, int n, void* stream) {
    bk::PdlScope pdl(true);   // each kernel may start while the one before it finishes: a product stages its first weights
    const DsparkWeights& w = *w_;
    const DsparkGeometry& d = w.geo;
    if (k == 0) {
#if defined(BASALT_HIP)
        if (!dump_) {
            dspark_block_inputs_norm_f16(w.embedding, &meta_d_->anchor, w.embed_norm, d.rms_eps, w.mask, kDsBlock, x_,
                                         pos3b_, prev_, state_, fr_, kFrRing, frc_, w.w1, w1_row_,
                                         w.layer[0].attn_norm, act_a_, stream);
        } else {
            dspark_block_inputs(w.embedding, &meta_d_->anchor, w.embed_norm, d.rms_eps, w.mask, kDsBlock, x_, pos3b_,
                                prev_, state_, fr_, kFrRing, frc_, w.w1, w1_row_, stream);
        }
#else
        dspark_block_inputs(w.embedding, &meta_d_->anchor, w.embed_norm, d.rms_eps, w.mask, kDsBlock, x_, pos3b_, prev_, state_, fr_,
                            kFrRing, frc_, w.w1, w1_row_, stream);
#endif
    }
    namespace wg = bk::wgemm;
    const auto mat = [](const void* p, int64_t rows, const float* scale, float* y, int64_t ld_y) {
        return wg::Matrix{(const uint8_t*) p, rows, scale, y, ld_y};
    };
    if (k > 0) {   // x += o attn; x += down(silu(gate z) * up z), z = post_norm(x)
        const DsparkLayer& L = w.layer[(size_t) k - 1];
        const float* sc = L.fp4_scale;
        wg::Call o;
        o.fmt = wg::Format::Nvfp4;
        o.K = kQ;
        o.epi = wg::Epilogue::Add;
        o.m[0] = mat(L.wo, kE, sc + 3, x_, kE);
#if defined(BASALT_HIP)
        // Wave B6 R2: SADDR Split-K=1 O GEMM reads L2-hot FP32 attn_ directly + parallel 8-CTA norm_pack_f16!
        wg::gemm_f32_act(o, attn_, kDsBlock, ws_, stream);
        wg::norm_pack_f16(x_, L.post_norm, d.rms_eps, kE, kDsBlock, act_a_, nullptr, stream);
#else
        wg::pack(attn_, kQ, kQ, kDsBlock, act_a_, stream);
        wg::gemm(o, act_a_, kDsBlock, ws_, stream);
        wg::norm_pack(x_, L.post_norm, d.rms_eps, kE, kDsBlock, act_a_, nullptr, stream);
#endif
        wg::Call gu;
        gu.fmt = wg::Format::Nvfp4;
        gu.K = kE;
        gu.n = 2;
        gu.epi = wg::Epilogue::SwiGLU;
        gu.m[0] = mat(L.gate, d.n_ff, sc + 4, nullptr, d.n_ff);
        gu.m[1] = mat(L.up, d.n_ff, sc + 5, nullptr, d.n_ff);
        gu.act_out = act_h_;
#if defined(BASALT_HIP)
        wg::gemm_f16_act(gu, act_a_, kDsBlock, ws_, stream);
#else
        wg::gemm(gu, act_a_, kDsBlock, ws_, stream);
#endif
        wg::Call dn;
        dn.fmt = wg::Format::Nvfp4;
        dn.K = d.n_ff;
        dn.epi = wg::Epilogue::Add;
        dn.m[0] = mat(L.down, kE, sc + 6, x_, kE);
#if defined(BASALT_HIP)
        // Wave B6 R2: SADDR Split-K=1 DN GEMM (zero partial/atomic overhead!).
        wg::gemm_f16_act(dn, act_h_, kDsBlock, ws_, stream);
#else
        wg::gemm(dn, act_h_, kDsBlock, ws_, stream);
#endif
    }
    if (k < d.n_layers) {
        const DsparkLayer& L = w.layer[(size_t) k];
        const Cache& c = cache_[(size_t) k];
        const float* sc = L.fp4_scale;
#if defined(BASALT_HIP)
        // Layer 0 (!dump_) already fused attn_norm -> act_a_ inside dspark_block_inputs_norm_f16!
        if (dump_ || k > 0) wg::norm_pack_f16(x_, L.attn_norm, d.rms_eps, kE, kDsBlock, act_a_, nullptr, stream);
#else
        wg::norm_pack(x_, L.attn_norm, d.rms_eps, kE, kDsBlock, act_a_, nullptr, stream);
#endif
        wg::Call qkv;
        qkv.fmt = wg::Format::Nvfp4;
        qkv.K = kE;
        qkv.n = 3;
        qkv.m[0] = mat(L.wq, kQ, sc + 0, q_, kQ);
        qkv.m[1] = mat(L.wk, kKV, sc + 1, kb_, kKV);
        qkv.m[2] = mat(L.wv, kKV, sc + 2, vb_, kKV);
#if defined(BASALT_HIP)
        wg::gemm_f16_act(qkv, act_a_, kDsBlock, ws_, stream);
#else
        wg::gemm(qkv, act_a_, kDsBlock, ws_, stream);
#endif
        bk::attn_qk_prepare(q_, kb_, vb_, L.q_norm, L.k_norm, d.rms_eps, rope_of(d), pos3b_, kDsBlock, kHeads, kKvHeads, qr_, c.k, c.v,
                            0, stream, kHeadDim, false, c.cap, &meta_d_->pos);
        return;
    }
    // the head: the screen's head term of the draft rows (block rows 1..n), the recurrence's hidden and context terms
    const float* hd = h_ + kE;
    const DsHead head = w.head_args();
    const size_t lq_stride = bk::native_q8_1_bytes(kDsRank, 1);
#if defined(BASALT_HIP)
    if (!dump_) {
        const bool use_peer = use_peer_for(n);
        const int local_tiles = use_peer ? w.tiles0() : (int) ((w.n_vocab + 31) / 32);
        const int g0 = std::min(64, cu0_);
        const int g1 = use_peer ? std::min(64, cu1_) : g0;
        const bool use_persist = dspark_persist_enabled() && g0 >= 8 && g1 >= 8 &&
                                 ((local_tiles + g0 - 1) / g0) <= 128 &&
                                 (!use_peer || ((w.tiles1() + g1 - 1) / g1) <= 128);
        // Wave B6: fused final RMS norm + Q8_1 quant + pre-unpack DsHeadActRow + uint4 PCIe dual-push (kills rms_norm_rows!).
        dspark_final_norm_quant_hq(x_, w.norm, d.rms_eps, n, h_, hq_, hq_act_,
                                   use_peer ? hq_peer_ : nullptr,
                                   use_peer ? ticket_0to1_ : nullptr,
                                   use_peer ? seq_0_sig_ : nullptr,
                                   use_peer ? flag_0to1_ : nullptr, stream);
        dspark_head_base_prepacked(w.head_sc, w.n_vocab, hq_act_, n, local_tiles, approx_, stream);
        // Wave B6: fused w_h + w_f BF16 GEMV (256 CTAs x 64t, 3 rows/warp, uint4, 0 LDS/bar, kills 1 launch + ~40 us!).
        dspark_markov_ctx_fused(hd, frc_, w.w_h, w.w_f, ctx_h_, ctx_f_, n, stream);
        if (use_persist) {
            dspark_draft_loop_fused(head, ctx_h_, ctx_f_, w.rnn_b, w.w_sp, w.w1, w1_row_, state_, latent_,
                                    hq_, lat_q_, use_peer ? lat_q_peer_ : nullptr, approx_, n, local_tiles,
                                    cta_summary_, persist_bar_, use_peer ? peer_top64_ : nullptr,
                                    use_peer ? ticket_0to1_ : nullptr, use_peer ? seq_0_sig_ : nullptr,
                                    use_peer ? flag_0to1_ : nullptr, use_peer ? seq_0_wait_ : nullptr,
                                    use_peer ? flag_1to0_ : nullptr, prev_, ids_d_, conf_d_, &meta_d_->stop_flag,
                                    &meta_d_->made, meta_d_->cutoff, g0, stream);
        } else if (local_tiles <= 16384 && (!use_peer || w.tiles1() <= 16384)) {
            // Wave B6 default (PERSIST=0): 128-CTA SoA local top-64 reduction on DEV0 (& DEV1), scalar-cache
            // DsFoldActPod, unrolled q80_dot exact_logit, and 8-CTA fused head_final + markov_step_quant(i+1)!
            const bool fuse_mk = dspark_fuse_markov_enabled() && cu0_ >= 8;
            const bool try_fuse_step_final = dspark_fuse_step_final_enabled();
            auto* lat_act_base = static_cast<DsFoldAct*>(lat_act_);
            auto* peer_lat_act_base = use_peer ? static_cast<DsFoldAct*>(lat_q_peer_) : nullptr;
            for (int i = 0; i < n; ++i) {
                void* lq = static_cast<char*>(lat_q_) + (size_t) i * lq_stride;
                DsFoldAct* la = lat_act_base + i;
                DsFoldAct* la_p = use_peer ? (peer_lat_act_base + i) : nullptr;
                if (i == 0 || !fuse_mk) {
                    dspark_markov_step_quant_hip(ctx_h_ + (size_t) i * kDsRnn, ctx_f_, w.rnn_b, w.w_sp, w1_row_,
                                                 state_ + (i & 1) * kDsRank, state_ + ((i + 1) & 1) * kDsRank, latent_,
                                                 lq, la, la_p, use_peer ? ticket_0to1_ : nullptr,
                                                 use_peer ? seq_0_sig_ : nullptr, use_peer ? flag_0to1_ : nullptr,
                                                 &meta_d_->stop_flag, stream);
                }
                const bool do_fuse_next = fuse_mk && (i + 1 < n);
                const int ni = i + 1;
                const bool did_fuse = try_fuse_step_final && dspark_head_step_final_reduce_hip(
                    w.fold_sc, w.n_vocab, w.fold_bp, la,
                    approx_ + (size_t) i * local_tiles * 32, 0, local_tiles, head_scr_,
                    head, hq_, lq, i, n,
                    use_peer ? (peer_top64_ + i) : nullptr,
                    use_peer ? seq_0_wait_ : nullptr,
                    use_peer ? flag_1to0_ : nullptr,
                    prev_, ids_d_, conf_d_, w.w1, w1_row_, &meta_d_->stop_flag,
                    &meta_d_->made, meta_d_->cutoff,
                    do_fuse_next,
                    do_fuse_next ? (ctx_h_ + (size_t) ni * kDsRnn) : nullptr,
                    ctx_f_, w.rnn_b, w.w_sp,
                    do_fuse_next ? (state_ + (ni & 1) * kDsRank) : nullptr,
                    do_fuse_next ? (state_ + ((ni + 1) & 1) * kDsRank) : nullptr,
                    latent_,
                    do_fuse_next ? (static_cast<char*>(lat_q_) + (size_t) ni * lq_stride) : nullptr,
                    do_fuse_next ? (lat_act_base + ni) : nullptr,
                    (do_fuse_next && use_peer) ? (peer_lat_act_base + ni) : nullptr,
                    use_peer ? ticket_0to1_ : nullptr,
                    use_peer ? seq_0_sig_ : nullptr,
                    use_peer ? flag_0to1_ : nullptr,
                    pick_bar_, stream);
                if (!did_fuse) {
                    int grid_g = 0;
                    dspark_head_step_reduce_hip(w.fold_sc, w.n_vocab, w.fold_bp, la,
                                                approx_ + (size_t) i * local_tiles * 32, head.cap, head.n_vocab, 0,
                                                local_tiles, head_scr_, &meta_d_->stop_flag, grid_g, stream);
                    dspark_head_final_reduce_hip(head, hq_, lq, i, n, grid_g, head_scr_,
                                                 use_peer ? (peer_top64_ + i) : nullptr,
                                                 use_peer ? seq_0_wait_ : nullptr,
                                                 use_peer ? flag_1to0_ : nullptr,
                                                 prev_, ids_d_, conf_d_, w.w1, w1_row_, &meta_d_->stop_flag,
                                                 &meta_d_->made, meta_d_->cutoff,
                                                 do_fuse_next,
                                                 do_fuse_next ? (ctx_h_ + (size_t) ni * kDsRnn) : nullptr,
                                                 ctx_f_, w.rnn_b, w.w_sp,
                                                 do_fuse_next ? (state_ + (ni & 1) * kDsRank) : nullptr,
                                                 do_fuse_next ? (state_ + ((ni + 1) & 1) * kDsRank) : nullptr,
                                                 latent_,
                                                 do_fuse_next ? (static_cast<char*>(lat_q_) + (size_t) ni * lq_stride) : nullptr,
                                                 do_fuse_next ? (lat_act_base + ni) : nullptr,
                                                 (do_fuse_next && use_peer) ? (peer_lat_act_base + ni) : nullptr,
                                                 use_peer ? ticket_0to1_ : nullptr,
                                                 use_peer ? seq_0_sig_ : nullptr,
                                                 use_peer ? flag_0to1_ : nullptr,
                                                 pick_bar_, stream);
                }
            }
        } else if (use_peer) {
            for (int i = 0; i < n; ++i) {
                void* lq = static_cast<char*>(lat_q_) + (size_t) i * lq_stride;
                void* lq_p = static_cast<char*>(lat_q_peer_) + (size_t) i * lq_stride;
                dspark_markov_step_quant(ctx_h_ + (size_t) i * kDsRnn, ctx_f_, w.rnn_b, w.w_sp, w1_row_,
                                         state_ + (i & 1) * kDsRank, state_ + ((i + 1) & 1) * kDsRank, latent_,
                                         lq, lq_p, ticket_0to1_, seq_0_sig_, flag_0to1_, &meta_d_->stop_flag, stream);
                dspark_head_step_shard_es(w.fold_sc, w.n_vocab, w.fold_bp, lq, approx_ + (size_t) i * local_tiles * 32,
                                          head.cap, head.n_vocab, 0, local_tiles, head_scr_, &meta_d_->stop_flag, stream);
                dspark_head_final_peer_fused(head, hq_, lq, i, n, local_tiles, head_scr_, peer_top64_ + i, seq_0_wait_,
                                             flag_1to0_, prev_, ids_d_, conf_d_, w.w1, w1_row_, &meta_d_->stop_flag,
                                             &meta_d_->made, meta_d_->cutoff, stream);
            }
        } else {
            for (int i = 0; i < n; ++i) {
                void* lq = static_cast<char*>(lat_q_) + (size_t) i * lq_stride;
                dspark_markov_step_quant(ctx_h_ + (size_t) i * kDsRnn, ctx_f_, w.rnn_b, w.w_sp, w1_row_,
                                         state_ + (i & 1) * kDsRank, state_ + ((i + 1) & 1) * kDsRank, latent_,
                                         lq, nullptr, nullptr, nullptr, nullptr, &meta_d_->stop_flag, stream);
                dspark_head_pick_es(head, hq_, lq, approx_, i, n, head_scr_, prev_, ids_d_, conf_d_, w.w1, w1_row_,
                                    &meta_d_->stop_flag, &meta_d_->made, meta_d_->cutoff, stream);
            }
        }
        cudaMemcpyAsync(ids_h_, ids_d_, (size_t) n * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
        cudaMemcpyAsync(conf_h_, conf_d_, (size_t) n * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
        cudaMemcpyAsync(made_h_, &meta_d_->made, sizeof(int32_t), cudaMemcpyDeviceToHost, (cudaStream_t) stream);
        return;
    }
#endif
    bk::rms_norm_rows(x_, w.norm, kDsBlock, kE, d.rms_eps, h_, stream);
    bk::native_quantize_q8_1(hd, hq_, kE, n, stream);
    dspark_head_base(head, hq_, n, approx_, stream);
    bk::bf16_gemv_fp32_mmvf_multi(hd, kE, w.w_h, ctx_h_, kDsRnn, kE, kDsRnn, n, stream);
    bk::bf16_gemv_fp32_mmvf_multi(frc_, kE, w.w_f, ctx_f_, kDsRnn, kE, kDsRnn, 1, stream);
    for (int i = 0; i < n; ++i) {
        void* lq = static_cast<char*>(lat_q_) + (size_t) i * lq_stride;
        if (dump_ && dumped_ < kDumpBlocks) {
            dspark_markov_step(ctx_h_ + (size_t) i * kDsRnn, ctx_f_, w.rnn_b, w.w_sp, w1_row_, state_ + (i & 1) * kDsRank,
                               state_ + ((i + 1) & 1) * kDsRank, latent_, stream);
            bk::native_quantize_q8_1(latent_, lq, kDsRank, 1, stream);
            dspark_head_exact(head, hq_, lq, i, dump_logits_ + (size_t) i * w.n_vocab, stream);
            dspark_head_pick(head, hq_, lq, approx_, i, head_scr_, prev_, ids_d_, conf_d_, w.w1, w1_row_, stream);
        } else {
            dspark_markov_step_quant(ctx_h_ + (size_t) i * kDsRnn, ctx_f_, w.rnn_b, w.w_sp, w1_row_,
                                     state_ + (i & 1) * kDsRank, state_ + ((i + 1) & 1) * kDsRank, latent_,
                                     lq, nullptr, nullptr, nullptr, nullptr, &meta_d_->stop_flag, stream);
            dspark_head_pick_es(head, hq_, lq, approx_, i, n, head_scr_, prev_, ids_d_, conf_d_, w.w1, w1_row_,
                                &meta_d_->stop_flag, &meta_d_->made, meta_d_->cutoff, stream);
        }
    }
    cudaMemcpyAsync(ids_h_, ids_d_, (size_t) n * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
    cudaMemcpyAsync(conf_h_, conf_d_, (size_t) n * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
    if (!dump_) cudaMemcpyAsync(made_h_, &meta_d_->made, sizeof(int32_t), cudaMemcpyDeviceToHost, (cudaStream_t) stream);
}

#if defined(BASALT_HIP)
void DsparkHook::stage_head_peer(int n, void* peer_stream) {
    const DsparkWeights& w = *w_;
    const int tiles0 = w.tiles0(), tiles1 = w.tiles1();
    const int64_t layout_rows = (int64_t) tiles1 * 32;
    const size_t lq_stride = bk::native_q8_1_bytes(kDsRank, 1);
    const int g0 = std::min(64, cu0_);
    const int g1 = std::min(64, cu1_);
    const bool use_persist = dspark_persist_enabled() && g0 >= 8 && g1 >= 8 &&
                             ((tiles0 + g0 - 1) / g0) <= 128 && ((tiles1 + g1 - 1) / g1) <= 128;
    dspark_p2p_wait_copy(seq_1_wait_, flag_0to1_, hq_peer_, hq_peer_cached_, (size_t) n * sizeof(DsHeadActRow), peer_stream);
    dspark_head_base_prepacked(w.head_sc_peer(), layout_rows, hq_peer_cached_, n, tiles1, approx_peer_, peer_stream);
    if (use_persist) {
        dspark_draft_loop_peer_fused(w.fold_sc_peer(), layout_rows, w.fold_bp_peer(), lat_q_peer_, lat_q_peer_cached_,
                                     approx_peer_, w.logit_softcap, w.n_vocab, n, tiles0, tiles1,
                                     cta_summary_peer_, persist_bar_peer_, peer_top64_,
                                     seq_1_wait_, flag_0to1_, seq_1_sig_, flag_1to0_, g1, peer_stream);
    } else if (tiles0 <= 16384 && tiles1 <= 16384) {
        auto* peer_la_base = static_cast<DsFoldAct*>(lat_q_peer_);
        auto* cached_la_base = static_cast<DsFoldAct*>(lat_q_peer_cached_);
        for (int i = 0; i < n; ++i) {
            dspark_head_step_peer_reduce_hip(w.fold_sc_peer(), layout_rows, w.fold_bp_peer(), peer_la_base + i,
                                             cached_la_base + i, lat_cached_seq_,
                                             approx_peer_ + (size_t) i * tiles1 * 32, w.logit_softcap, w.n_vocab,
                                             tiles0, tiles1, head_scr_peer_, peer_top64_ + i, ticket_1_, seq_1_wait_,
                                             flag_0to1_, seq_1_sig_, flag_1to0_, peer_stream);
        }
    } else {
        for (int i = 0; i < n; ++i) {
            void* lq_p = static_cast<char*>(lat_q_peer_) + (size_t) i * lq_stride;
            void* lq_pc = static_cast<char*>(lat_q_peer_cached_) + (size_t) i * lq_stride;
            dspark_head_step_peer_fused(w.fold_sc_peer(), layout_rows, w.fold_bp_peer(), lq_p, lq_pc, lat_cached_seq_,
                                        approx_peer_ + (size_t) i * tiles1 * 32, w.logit_softcap, w.n_vocab, tiles0, tiles1,
                                        head_scr_peer_, peer_top64_ + i, ticket_1_, seq_1_wait_, flag_0to1_, seq_1_sig_,
                                        flag_1to0_, peer_stream);
        }
    }
}
#endif

// Run the entire block (all 4 stages + all 3 device-pos GQA layers) in one stream so it captures into 1 graph.
void DsparkHook::run_full(int n, int bucket, void* stream) {
    const DsparkGeometry& d = w_->geo;
    const int full_gx = bucket_gx(bucket);
    const int64_t swa_chunks = (ring_cells(d) + 31) / 32 + 1;
    const int swa_max_gx = bucket_gx(att_splits_bucket(swa_chunks));
    for (int k = 0; k <= d.n_layers; ++k) {
        if (k > 0) {
            const Cache& c = cache_[(size_t) k - 1];
            const int64_t window = c.ring ? (int64_t) d.window + 1 : 0;
            const int64_t scr_cells = c.ring ? ring_cells(d) : att_cells_;
            const int gx = c.ring ? std::min(full_gx, swa_max_gx) : full_gx;
            bk::gqa_window_attn_dev(qr_, c.k, c.v, kHeads, kKvHeads, kHeadDim, &meta_d_->pos, kDsBlock, window, c.cap,
                                    att_scr_, scr_cells, gx, nullptr, attn_, stream, true);
        }
        stage(k, n, stream);
    }
}

bool DsparkHook::run_full_graph(int n, int bucket, void* stream) {
    // First call of each (n, bucket) runs direct outside capture so wgemm kernel_table() (cudaFuncSetAttribute /
    // occupancy query) and HIP code objects initialize cleanly before stream capture, matching session.cpp.
    if (!g_seen_[n][bucket]) {
        g_seen_[n][bucket] = true;
#if defined(BASALT_HIP)
        if (use_peer_for(n)) {
            cudaSetDevice(peer_dev_);
            stage_head_peer(n, peer_stream_);
            cudaSetDevice(dev0_);
        }
#endif
        run_full(n, bucket, stream);
        return true;
    }

    cudaGraphExec_t& g = g_full_[n][bucket];
    const cudaStream_t st = (cudaStream_t) stream;
    auto abort_if_capturing = [](cudaStream_t s) {
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(s, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone) {
            cudaGraph_t dummy = nullptr;
            (void) cudaStreamEndCapture(s, &dummy);
            if (dummy) cudaGraphDestroy(dummy);
        }
        (void) cudaGetLastError();
    };
    if (!g) {
        cudaGraph_t graph = nullptr;
        const cudaError_t be = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
        if (be != cudaSuccess) {
            abort_if_capturing(st);
            basalt::log::warn("basalt inkling2", "drafter: full-block graph begin failed (%s); running without graphs",
                              cudaGetErrorString(be));
            return false;
        }
        try {
            run_full(n, bucket, stream);
        } catch (...) {
            abort_if_capturing(st);
            throw;
        }
        const cudaError_t ce = cudaStreamEndCapture(st, &graph);
        const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&g, graph, 0) : ce;
        if (graph) cudaGraphDestroy(graph);
        if (ci != cudaSuccess) {
            abort_if_capturing(st);
            g = nullptr;
            basalt::log::warn("basalt inkling2", "drafter: full-block graph capture failed (%s); running without graphs",
                              cudaGetErrorString(ci));
            return false;
        }
    }
#if defined(BASALT_HIP)
    const bool use_peer = use_peer_for(n);
    if (use_peer && !g_head_peer_[n]) {
        cudaSetDevice(peer_dev_);
        cudaGraph_t pg = nullptr;
        const cudaStream_t pst = (cudaStream_t) peer_stream_;
        cudaError_t pci = cudaStreamBeginCapture(pst, cudaStreamCaptureModeThreadLocal);
        if (pci == cudaSuccess) {
            try {
                stage_head_peer(n, peer_stream_);
            } catch (...) {
                abort_if_capturing(pst);
                cudaSetDevice(dev0_);
                throw;
            }
            const cudaError_t pce = cudaStreamEndCapture(pst, &pg);
            pci = pce == cudaSuccess ? cudaGraphInstantiateWithFlags(&g_head_peer_[n], pg, 0) : pce;
            if (pg) cudaGraphDestroy(pg);
        }
        if (pci != cudaSuccess) abort_if_capturing(pst);
        cudaSetDevice(dev0_);
        if (pci != cudaSuccess) {
            (void) cudaGetLastError();
            g_head_peer_[n] = nullptr;
            basalt::log::warn("basalt inkling2", "drafter: peer graph failed (%s); running without graphs",
                              cudaGetErrorString(pci));
            return false;
        }
    }
#endif
    const cudaError_t le0 = cudaGraphLaunch(g, st);
    if (le0 != cudaSuccess) {
        (void) cudaGetLastError();
        basalt::log::warn("basalt inkling2", "drafter: full-block graph launch failed (%s); running without graphs",
                          cudaGetErrorString(le0));
        return false;
    }
#if defined(BASALT_HIP)
    if (use_peer) {
        cudaSetDevice(peer_dev_);
        const cudaError_t le1 = cudaGraphLaunch(g_head_peer_[n], (cudaStream_t) peer_stream_);
        cudaSetDevice(dev0_);
        if (le1 != cudaSuccess) {
            (void) cudaGetLastError();
            basalt::log::warn("basalt inkling2", "drafter: peer graph launch failed (%s); running without graphs",
                              cudaGetErrorString(le1));
            return false;
        }
    }
#endif
    return true;
}

model::Result DsparkHook::draft_begin(int32_t anchor, int64_t pos, int n, void* stream) {
    if (!w_) return {model::Status::NotImplemented, "inkling2: the pack has no drafter"};
    pending_ = 0;
    n = std::min(n, kDsDrafts);
    // the Markov head's context is the row before the anchor's: kept for the last kFrRing positions run
    if (n < 1 || pos < 1 || pos - 1 >= hi_ || pos - 1 < std::max(lo_, hi_ - kFrRing) || pos + kDsBlock > full_cells(context_))
        return {};
    meta_h_->anchor = anchor;
    meta_h_->pos = (int32_t) pos;
    meta_h_->stop_flag = 0;
    meta_h_->made = 0;
    const bool es_on = has_need_ && !dump_ && early_stop_enabled();
    for (int i = 0; i < kDsDrafts; ++i) meta_h_->cutoff[i] = es_on ? cutoff_h_[i] : 0.0f;
    cudaMemcpyAsync(meta_d_, meta_h_, sizeof(DsMeta), cudaMemcpyHostToDevice, (cudaStream_t) stream);
    if (dump_ || !stream || !dspark_graphs_enabled()) graphs_ = false;
    const int64_t full_chunks = (pos + kDsBlock + 31) / 32;
    const int bucket = att_splits_bucket(full_chunks);
    try {
        if (!graphs_ || !run_full_graph(n, bucket, stream)) {
            graphs_ = false;
#if defined(BASALT_HIP)
            if (use_peer_for(n)) {
                cudaSetDevice(peer_dev_);
                stage_head_peer(n, peer_stream_);
                cudaSetDevice(dev0_);
            }
#endif
            run_full(n, bucket, stream);
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("inkling2: the drafter: ") + e.what()};
    }
    pending_ = n;
    block_pos_ = pos;
    block_anchor_ = anchor;
    return {};
}

model::Result DsparkHook::draft_end(int32_t* ids, float* conf, int max_n, int& n, const model::ModelSession::DraftNeed& need,
                                    void* stream) {
    n = 0;
    if (!w_) return {model::Status::NotImplemented, "inkling2: the pack has no drafter"};
    if (pending_ == 0) return {};
    // No redundant cudaStreamSynchronize(peer_stream_): GPU 0's final head_final_peer_fused already waited on GPU 1's flag_1to0_.
    if (cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess)
        return {model::Status::Error, std::string("inkling2: the drafter: ") + cudaGetErrorString(cudaGetLastError())};
    const int got = (!dump_ && made_h_ && *made_h_ > 0) ? std::min(*made_h_, pending_) : pending_;
    n = std::min(got, max_n);
    for (int i = 0; i < n; ++i) {
        ids[i] = ids_h_[i];
        conf[i] = conf_h_[i];
    }
    // Probe live DraftNeed policy to calibrate next block's GPU early-stop thresholds (never active on --diag-dump or empty need).
    if (!dump_ && need && early_stop_enabled()) {
        has_need_ = true;
        const int probe_max = std::min(std::max(max_n, 1), kDsDrafts);
        float c_probe[kDsDrafts];
        for (int i = 0; i < kDsDrafts; ++i) cutoff_h_[i] = 0.0f;
        for (int i = 0; i + 1 < probe_max; ++i) {
            for (int k = 0; k < probe_max; ++k) c_probe[k] = 1.0f;
            c_probe[i] = 0.0f;
            if (need(c_probe, i + 1, probe_max)) {
                cutoff_h_[i] = 0.0f;
                continue;
            }
            c_probe[i] = 1.0f;
            if (!need(c_probe, i + 1, probe_max)) {
                cutoff_h_[i] = 1.01f;   // even p=1.0 cannot make verifying draft i+1 worthwhile
                continue;
            }
            float lo = 0.0f, hi = 1.0f;
            for (int it = 0; it < 8; ++it) {
                const float mid = 0.5f * (lo + hi);
                c_probe[i] = mid;
                if (need(c_probe, i + 1, probe_max)) hi = mid;
                else lo = mid;
            }
            // Strictly conservative 2% margin below the policy flip threshold so early-stop never drops a verifiable draft.
            cutoff_h_[i] = std::max(0.0f, lo - 0.02f);
        }
    } else if (!need) {
        has_need_ = false;
        for (int i = 0; i < kDsDrafts; ++i) cutoff_h_[i] = 0.0f;
    }
    if (dump_ && dumped_ < kDumpBlocks) {   // 'B', pos, anchor, drafts, the block's final rows, each draft's logits, the drafts and chances
        const size_t V = (size_t) w_->n_vocab;
        const int32_t m = pending_;
        std::vector<float> hf((size_t) kDsBlock * kE), base((size_t) m * V);
        cudaMemcpy(hf.data(), h_, hf.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(base.data(), dump_logits_, base.size() * 4, cudaMemcpyDeviceToHost);
        for (int i = 0; i < m; ++i) {   // the screened pick against the exact head's first argmax
            const float* l = base.data() + (size_t) i * V;
            const size_t best = (size_t) (std::max_element(l, l + V) - l);
            ++dump_drafts_;
            if ((int32_t) best == ids_h_[i]) continue;
            ++dump_differ_;
            double z = 0;
            for (size_t v = 0; v < V; ++v) z += std::exp((double) l[v] - l[best]);
            basalt::log::info("basalt inkling2", "--diag-dump: block at %lld draft %d: screened %d (logit %.4f), exact %zu (logit %.4f, p %.3f)",
                              (long long) block_pos_, i, ids_h_[i], l[ids_h_[i]], best, l[best], 1.0 / z);
        }
        std::fputc('B', dump_);
        std::fwrite(&block_pos_, 8, 1, dump_);
        std::fwrite(&block_anchor_, 4, 1, dump_);
        std::fwrite(&m, 4, 1, dump_);
        std::fwrite(hf.data(), 4, hf.size(), dump_);
        std::fwrite(base.data(), 4, base.size(), dump_);
        std::fwrite(ids_h_, 4, (size_t) m, dump_);
        std::fwrite(conf_h_, 4, (size_t) m, dump_);
        std::fflush(dump_);
        ++dumped_;
    }
    pending_ = 0;
    return {};
}

size_t DsparkHook::running_bytes() const {
    size_t n = 0;
    for (const Cache& c : cache_)
        if (c.ring) n += 2 * (size_t) c.cap * kKV * 2;
    return n;
}

void DsparkHook::running_regions(core::RunningState& st) const {
    for (const Cache& c : cache_) {
        if (!c.ring) continue;
        st.regions.push_back({c.k, (size_t) c.cap * kKV * 2});
        st.regions.push_back({c.v, (size_t) c.cap * kKV * 2});
    }
}

size_t DsparkHook::cells_bytes(int64_t positions) const {
    size_t n = 0;
    for (const Cache& c : cache_)
        if (!c.ring) n += 2 * (size_t) positions * kKV * 2;
    return n;
}

bool DsparkHook::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions, void* stream) const {
    const cudaStream_t cu_st = (cudaStream_t) stream;
    (void) cudaStreamSynchronize(cu_st);
    const size_t total_bytes = (size_t) positions * kKV * 2;
    DsparkKvStaging st;
    const int dev =
#if defined(BASALT_HIP)
        dev0_;
#else
        -1;
#endif
    const bool use_fast = total_bytes > 0 && tp2_fast_kv_xfer_enabled() && dspark_kv_staging_acquire(this, dev, st);
    for (const Cache& c : cache_) {
        if (c.ring) continue;
        core::ConversationKv k;
        k.format = 3;   // fp16 rows, cell-major: [cell][kv head][head width]
        k.page_size = 1;
        k.cells = positions;
        k.heads = kKvHeads;
        k.head_dim = kHeadDim;
        k.k.resize_for_overwrite(total_bytes);
        k.v.resize_for_overwrite(total_bytes);
        const auto down_legacy = [&](const uint16_t* dev_ptr, core::ConversationBuffer& to) {
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                return cudaMemcpy(p, (const uint8_t*) dev_ptr + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            });
        };
        const auto down_fast = [&](const uint16_t* dev_ptr, core::ConversationBuffer& to) {
            const size_t n_chunks = (total_bytes + kDsparkKvXferChunkBytes - 1) / kDsparkKvXferChunkBytes;
            const size_t len0 = std::min(kDsparkKvXferChunkBytes, total_bytes);
            if (cudaMemcpyAsync(st.buf[0], (const uint8_t*) dev_ptr, len0, cudaMemcpyDeviceToHost, cu_st) != cudaSuccess ||
                cudaEventRecord(st.ev[0], cu_st) != cudaSuccess)
                return false;
            for (size_t ci = 1; ci <= n_chunks; ++ci) {
                if (ci < n_chunks) {
                    const size_t off_n = ci * kDsparkKvXferChunkBytes;
                    const size_t len_n = std::min(kDsparkKvXferChunkBytes, total_bytes - off_n);
                    if (cudaMemcpyAsync(st.buf[ci & 1], (const uint8_t*) dev_ptr + off_n, len_n,
                                        cudaMemcpyDeviceToHost, cu_st) != cudaSuccess ||
                        cudaEventRecord(st.ev[ci & 1], cu_st) != cudaSuccess)
                        return false;
                }
                const size_t prev = ci - 1;
                if (cudaEventSynchronize(st.ev[prev & 1]) != cudaSuccess) return false;
                const size_t off_p = prev * kDsparkKvXferChunkBytes;
                const size_t len_p = std::min(kDsparkKvXferChunkBytes, total_bytes - off_p);
                uint8_t* src = st.buf[prev & 1];
                if (!to.visit(off_p, len_p, [&](uint8_t* p, size_t n, size_t at) {
                        std::memcpy(p, src + (at - off_p), n);
                        return true;
                    }))
                    return false;
            }
            return true;
        };
        const bool ok_k = use_fast ? down_fast(c.k, k.k) : down_legacy(c.k, k.k);
        const bool ok_v = ok_k && (use_fast ? down_fast(c.v, k.v) : down_legacy(c.v, k.v));
        if (!ok_v) return false;
        kv.push_back(std::move(k));
    }
    return true;
}

bool DsparkHook::restore_cells(const std::vector<core::ConversationKv>& kv, size_t& at, int64_t positions, void* stream) {
    const cudaStream_t cu_st = (cudaStream_t) stream;
    (void) cudaStreamSynchronize(cu_st);
    const size_t total_bytes = (size_t) positions * kKV * 2;
    DsparkKvStaging st;
    const int dev =
#if defined(BASALT_HIP)
        dev0_;
#else
        -1;
#endif
    const bool use_fast = total_bytes > 0 && tp2_fast_kv_xfer_enabled() && dspark_kv_staging_acquire(this, dev, st);
    for (const Cache& c : cache_) {
        if (c.ring) continue;
        if (at >= kv.size()) return false;
        const core::ConversationKv& k = kv[at];
        if (k.format != 3 || k.cells != positions || k.heads != kKvHeads || k.head_dim != kHeadDim ||
            k.k.size() != total_bytes || k.v.size() != total_bytes || positions > c.cap)
            return false;
        const auto up_legacy = [&](uint16_t* dev_ptr, const core::ConversationBuffer& from) {
            return from.visit(0, from.size(), [&](const uint8_t* p, size_t n, size_t off) {
                return cudaMemcpy((uint8_t*) dev_ptr + off, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
            });
        };
        const auto up_fast = [&](uint16_t* dev_ptr, const core::ConversationBuffer& from) {
            const size_t n_chunks = (total_bytes + kDsparkKvXferChunkBytes - 1) / kDsparkKvXferChunkBytes;
            for (size_t ci = 0; ci < n_chunks; ++ci) {
                if (ci >= 2 && cudaEventSynchronize(st.ev[ci & 1]) != cudaSuccess) return false;
                const size_t off = ci * kDsparkKvXferChunkBytes;
                const size_t len = std::min(kDsparkKvXferChunkBytes, total_bytes - off);
                uint8_t* dst = st.buf[ci & 1];
                if (!from.visit(off, len, [&](const uint8_t* p, size_t n, size_t at_off) {
                        std::memcpy(dst + (at_off - off), p, n);
                        return true;
                    }))
                    return false;
                if (cudaMemcpyAsync((uint8_t*) dev_ptr + off, dst, len, cudaMemcpyHostToDevice, cu_st) != cudaSuccess ||
                    cudaEventRecord(st.ev[ci & 1], cu_st) != cudaSuccess)
                    return false;
            }
            return true;
        };
        const bool ok_k = use_fast ? up_fast(c.k, k.k) : up_legacy(c.k, k.k);
        const bool ok_v = ok_k && (use_fast ? up_fast(c.v, k.v) : up_legacy(c.v, k.v));
        if (!ok_v) return false;
        ++at;
    }
    if (use_fast && cudaStreamSynchronize(cu_st) != cudaSuccess) return false;
    return true;
}

// ---- flags ----------------------------------------------------------------------------------------------------------------

bool dspark_parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o) {
    if (a == "--spec") {
        o.spec = std::atoi(args.next("--spec"));
        o.spec_given = true;
    } else if (a == "--draft-log") {
        core::diagnostics().draft_log = args.next("--draft-log");
    } else {
        return false;
    }
    return true;
}

void dspark_finish_flags(program::CommonOptions& o) {
    core::ModelFile file;
    std::string err;
    const core::Json* kv = !o.model.empty() && file.open(o.model, err) && file.load_meta(err) ? file.meta().get("gguf_kv") : nullptr;
    const bool present = kv != nullptr && kv->get("inkling2.dspark.block_count") != nullptr;
    // the pack's drafter offers a whole block (the window policy takes the rows that pay) unless --spec caps it
    if (!o.spec_given) o.spec = present ? kDsBlock : 0;
    if (o.spec >= 2 && !present) {
        basalt::log::warn("basalt inkling2", "--spec %d off: the pack has no drafter", o.spec);
        o.spec = 0;
    }
}

}  // namespace basalt::models::inkling2
