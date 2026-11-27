// src/models/inkling2/dspark.cpp - Inkling 2's DSpark drafter (see dspark.hpp). The block reuses the shared kernels (RMS
// norms, Q8_0 MMVQ over q8_1 rows, attn_qk_prepare for the rotary heads and the cache writes, gqa_window_attn with the
// block's shared window, the fused SwiGLU quantize, BF16 MMVF); the mixes, the block's inputs, the recurrence, the pick and
// the folds are in kernels/dspark.cu.
//
// The forward follows vLLM's Inkling 2 DSpark draft (vllm/models/inkling2/nvidia/dspark.py, Apache-2.0, Copyright
// contributors to the vLLM project).
#include "models/inkling2/dspark.hpp"
#include "models/inkling2/dflash2.hpp"

#include "basalt/core/device_copy.hpp"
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
        // Default off: avoids non-cooperative software grid barrier + process-global g_ds_step_final_sync deadlock hazard.
        const char* e = std::getenv("BASALT_DSPARK_FUSE_STEP_FINAL");
        return e && e[0] == '1' && e[1] == '\0';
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

bool dspark_kv_fp8_enabled(bool target_kv_fp8, int64_t context) {
    if (const char* e = std::getenv("BASALT_DSPARK_KV_FP8")) {
        if (e[0] == '0' && e[1] == '\0') return false;
        if (e[0] == '1' && e[1] == '\0') return true;
    }
    return target_kv_fp8 || context >= 65536;
}

bool dspark_tp2_attn_enabled(int64_t context) {
    if (const char* e = std::getenv("BASALT_DSPARK_TP2_ATTN")) {
        if (e[0] == '0' && e[1] == '\0') return false;
        if (e[0] == '1' && e[1] == '\0') return true;
    }
    return context >= 32768;
}

float dspark_chain_conf_threshold() {
    static const float v = [] {
        if (const char* e = std::getenv("BASALT_DSPARK_CHAIN_CONF")) {
            char* end = nullptr;
            const float val = std::strtof(e, &end);
            if (end != e && std::isfinite(val) && val > 0.0f) return val;
        }
        return 0.0f;
    }();
    return v;
}

// Map chunk count (32 cells/chunk) onto split buckets within kAttBuckets (6):
// - BASALT_DSPARK_LONG_SPLITS=0 (default): {1, 2, 4, 8, 16} on 1-GPU (8 KV heads -> up to 128 CTAs),
//   and {1, 2, 4, 8, 16, 32} on TP2 4+4 (4 KV heads/card -> 128 CTAs/card at >32K tokens).
// - BASALT_DSPARK_LONG_SPLITS=1 (opt-in): {1, 4, 8, 16, 32, 64}.
int att_splits_bucket(int64_t chunks, bool tp2_split = false) {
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
    if (tp2_split && chunks > 1024) return 5;  // gx = 32 (> 32K cells on 4 KV heads -> 128 CTAs/card)
    return 4;                      // gx = 16 (> 512 cells, 2 full waves)
}

int bucket_gx(int bucket, bool tp2_split = false) {
    if (dspark_long_splits_enabled()) {
        static constexpr int kLongGx[6] = {1, 4, 8, 16, 32, 64};
        return (bucket >= 0 && bucket < 6) ? kLongGx[bucket] : 16;
    }
    (void) tp2_split;
    return 1 << bucket;
}

constexpr size_t kDsparkKvXferChunkBytes = 16ull << 20;   // 16 MiB matching ConversationBuffer::segment_bytes

struct DsparkKvStaging {
    uint8_t* buf[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    cudaEvent_t ev[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    int dev0 = -1;
    int dev1 = -1;
    bool has_peer = false;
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
    const bool has_prev = (cudaGetDevice(&prev) == cudaSuccess);
    if (st.dev0 >= 0) (void) cudaSetDevice(st.dev0);
    for (int i = 0; i < 2; ++i) {
        if (st.ev[i][0]) (void) cudaEventDestroy(st.ev[i][0]);
        if (st.buf[i][0]) (void) cudaFreeHost(st.buf[i][0]);
    }
    if (st.has_peer && st.dev1 >= 0) {
        (void) cudaSetDevice(st.dev1);
        for (int i = 0; i < 2; ++i) {
            if (st.ev[i][1]) (void) cudaEventDestroy(st.ev[i][1]);
            if (st.buf[i][1]) (void) cudaFreeHost(st.buf[i][1]);
        }
    }
    if (has_prev) (void) cudaSetDevice(prev);
}

bool dspark_kv_staging_acquire(const DsparkHook* key, int dev0, int dev1, DsparkKvStaging& out) {
    std::lock_guard<std::mutex> lock(dspark_kv_staging_mu());
    DsparkKvStaging& st = dspark_kv_staging_map()[key];
    const bool want_peer = (dev1 >= 0 && dev1 != dev0);
    if (st.ready && (!want_peer || st.has_peer)) {
        out = st;
        return true;
    }
    if (st.failed) return false;
    int prev = 0;
    const bool has_prev = (cudaGetDevice(&prev) == cudaSuccess);
    if (!st.ready) {
        st.dev0 = dev0;
        if (dev0 >= 0) (void) cudaSetDevice(dev0);
        bool ok = true;
        for (int i = 0; i < 2 && ok; ++i) {
            if (cudaHostAlloc(reinterpret_cast<void**>(&st.buf[i][0]), kDsparkKvXferChunkBytes, cudaHostAllocDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&st.ev[i][0], cudaEventDisableTiming) != cudaSuccess) {
                ok = false;
            }
        }
        if (!ok) {
            for (int i = 0; i < 2; ++i) {
                if (st.ev[i][0]) { (void) cudaEventDestroy(st.ev[i][0]); st.ev[i][0] = nullptr; }
                if (st.buf[i][0]) { (void) cudaFreeHost(st.buf[i][0]); st.buf[i][0] = nullptr; }
            }
            (void) cudaGetLastError();
            st.failed = true;
            if (has_prev) (void) cudaSetDevice(prev);
            return false;
        }
        st.ready = true;
    }
    if (want_peer && !st.has_peer) {
        st.dev1 = dev1;
        (void) cudaSetDevice(dev1);
        bool ok = true;
        for (int i = 0; i < 2 && ok; ++i) {
            if (cudaHostAlloc(reinterpret_cast<void**>(&st.buf[i][1]), kDsparkKvXferChunkBytes, cudaHostAllocDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&st.ev[i][1], cudaEventDisableTiming) != cudaSuccess) {
                ok = false;
            }
        }
        if (!ok) {
            for (int i = 0; i < 2; ++i) {
                if (st.ev[i][1]) { (void) cudaEventDestroy(st.ev[i][1]); st.ev[i][1] = nullptr; }
                if (st.buf[i][1]) { (void) cudaFreeHost(st.buf[i][1]); st.buf[i][1] = nullptr; }
            }
            (void) cudaGetLastError();
            if (has_prev) (void) cudaSetDevice(prev);
            return false;
        }
        st.has_peer = true;
    }
    if (has_prev) (void) cudaSetDevice(prev);
    out = st;
    return true;
}

namespace bk = basalt::kernels;

constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kE = kWidth;
constexpr int kQ = kHeads * kHeadDim;      // 3072
constexpr int kKV = kKvHeads * kHeadDim;   // 1024
constexpr uint64_t kKvScaleBytes = (uint64_t) kKvHeads * (kHeadDim / 64) * 2;   // a cell's int8 scales, K or V
constexpr int kFrRing = 32;                // positions whose Markov context the ring keeps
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
// a full layer's cell, K and V: fp16, or the int8 codes and their scales
uint64_t full_cell_bytes(bool int8) { return int8 ? 2 * ((uint64_t) kKV + kKvScaleBytes) : 2ull * kKV * 2; }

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

DsparkWeights::DsparkWeights() = default;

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

uint64_t DsparkWeights::bytes() const { return df2 ? df2->bytes() : bytes_; }

model::Result dspark_plan(const Pack& pack, core::LoadPlan& reads, int file, int device, std::unique_ptr<DsparkWeights>& out) {
    out.reset();
    if (pack.dflash2.present) {
        std::unique_ptr<Dflash2Weights> df2;
        if (model::Result r = dflash2_plan(pack, reads, file, device, df2); !r.ok()) return r;
        out = std::make_unique<DsparkWeights>();
        out->df2 = std::move(df2);
        return {};
    }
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

model::Result DsparkWeights::finish(const void* head_q8, const uint16_t* emb, const float* en, void* stream,
                                    float target_eps) {
    if (df2) return df2->finish(head_q8, emb, en, target_eps, stream);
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
    if (df2) return df2->init_peer(dev0, dev1);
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
#if !defined(BASALT_HIP)
    h.head_planes = true;
#endif
    return h;
}

uint64_t dspark_tap_bytes(int tap_rows) { return 4ull * (uint64_t) std::max(tap_rows, kSlice) * kE * 4; }

uint64_t dspark_session_bytes(const Pack& pack) {
    if (pack.dflash2.present) return dflash2_session_bytes(pack);
    const DsparkGeometry& d = pack.dspark;
    if (!d.present) return 0;
    const uint64_t E = kE, V = (uint64_t) pack.geo.n_vocab, ff = (uint64_t) d.n_ff, R = kDsBlock;
    uint64_t n = 0;
#if defined(BASALT_HIP)
    const uint64_t cb = kCommitBatchMax;
    n += 3 * cb * E * 4 + kFrRing * E * 4 + 2 * cb * kKV * 4 + cb * 3 * 4 + 64 + cb * E * 2;
#else
    n += 3 * kSlice * E * 4 + kFrRing * E * 4 + 2 * kSlice * kKV * 4 + 64;        // a commit step's rows
#endif
    n += bk::native_q8_1_bytes(kE, kSlice);
    for (int l = 0; l < d.n_layers; ++l)
        if (d.swa[(size_t) l]) n += 2ull * (uint64_t) ring_cells(d) * kKV * 2;
    n += (2 * R * E + 3 * R * kQ) * 4;                                             // the block's rows
    n += 2 * bk::wgemm::act_bytes((int64_t) std::max<uint64_t>(ff, kQ)) + dspark_ws_bytes(d) + 1024;   // the window gemm's
    n += ((uint64_t) kDsDrafts * dspark_screen_rows((int64_t) V) + (uint64_t) kDsDrafts * kDsRnn + kDsRnn + 3 * kDsRank) * 4;   // the head's
    n += bk::native_q8_1_bytes(kE, kDsDrafts) + bk::native_q8_1_bytes(kDsRank, kDsDrafts) + dspark_head_scratch_bytes((int64_t) V) + 1024;
    return n;
}

uint64_t dspark_pool_bytes(const Pack& pack, int64_t positions, uint64_t gran, bool int8, int card, bool tp2, bool fp8) {
    if (pack.dflash2.present) return dflash2_pool_bytes(pack, positions, gran);
    const DsparkGeometry& d = pack.dspark;
    if (!d.present) return 0;
    if (card == 1 && !tp2) return 0;
    const bool use_fp8 = !int8 && dspark_kv_fp8_enabled(fp8, positions);
    const int kvh = tp2 ? (kKvHeads / 2) : kKvHeads;
    const uint64_t cells = (uint64_t) full_cells(positions);
    const auto whole = [&](uint64_t b) { return (b + gran - 1) / gran * gran; };
    uint64_t layer = 0;
    if (use_fp8) {
        layer = 2 * whole(cells * (uint64_t) kvh * kHeadDim);
    } else if (int8) {
        const uint64_t sc_b = (uint64_t) kvh * (kHeadDim / 64) * 2;
        layer = 2 * (whole(cells * (uint64_t) kvh * kHeadDim) + whole(cells * sc_b));
    } else {
        layer = 2 * whole(cells * (uint64_t) kvh * kHeadDim * 2);
    }
    uint64_t n = 0;
    for (int l = 0; l < d.n_layers; ++l)
        if (!d.swa[(size_t) l]) n += layer;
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
        for (int i = 0; i < kDsBlock; ++i)
            for (int b = 0; b < kAttBuckets; ++b)
                if (g_peer_[i][b]) { cudaGraphExecDestroy(g_peer_[i][b]); g_peer_[i][b] = nullptr; }
        cudaSetDevice(prev);
    }
#endif
    for (int i = 0; i < kDsBlock; ++i)
        for (int b = 0; b < kAttBuckets; ++b) {
            if (g_full_[i][b]) { cudaGraphExecDestroy(g_full_[i][b]); g_full_[i][b] = nullptr; }
            g_seen_[i][b] = false;
        }
}

DsparkHook::DsparkHook() = default;

DsparkHook::~DsparkHook() {
    destroy_graphs();
    dspark_kv_staging_free(this);
#if defined(BASALT_HIP)
    if (peer_dev_ >= 0) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(peer_dev_);
        peer_full_.clear();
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

bool DsparkHook::init(const DsparkWeights* w, const Geometry& g, int64_t context, int tap_rows, float* tap, const std::string& dump,
                      bool int8, std::string& err, int dev0, int peer_dev, void* peer_stream, bool target_kv_fp8) {
    if (!w) return true;
    const size_t E = kE;
    bool ok = true;
    auto f = [&](size_t n) { return (float*) dev(n * 4, ok); };
    tap_rows_ = std::max(tap_rows, kSlice);
    context_ = context;
    if (w->df2) {
        tap_ = tap ? tap : f(4 * (size_t) tap_rows_ * E);
        if (!ok) {
            err = "out of device memory for the drafter";
            return false;
        }
        w_ = w;
        df2_ = std::make_unique<Dflash2Hook>();
        if (!df2_->init(w->df2.get(), g, context, tap_rows_, tap_, err)) return false;
#if defined(BASALT_HIP)
        if (peer_dev >= 0 && peer_dev != dev0 && peer_stream != nullptr && !df2_->attach_peer(dev0, peer_dev, peer_stream, err))
            return false;
#endif
        return true;
    }
    const DsparkGeometry& d = w->geo;
    const size_t V = (size_t) w->n_vocab, ff = (size_t) d.n_ff, R = kDsBlock;
    int8_ = int8;
    kv_fp8_ = !int8_ && dspark_kv_fp8_enabled(target_kv_fp8, context);
#if defined(BASALT_HIP)
    // init_peer() runs in Model::prepare() AFTER Session::init(), so do not gate on w->peer_ready() here;
    // attach_peer() verifies peer_ready() (or falls back to full 8 KV heads on dev0 if peer is unavailable).
    const bool want_tp2_attn = (!int8_ && peer_dev >= 0 && peer_dev != dev0 && peer_stream != nullptr &&
                                dump.empty() && dspark_tp2_attn_enabled(context));
    full_kv_heads_dev0_ = want_tp2_attn ? (kKvHeads / 2) : kKvHeads;
#else
    full_kv_heads_dev0_ = kKvHeads;
#endif
    slot_.assign(g.visits.size(), -1);
    for (int k = 0; k + 1 < kDsTargets; ++k) slot_[(size_t) d.targets[(size_t) k]] = k;
    tap_ = tap ? tap : f(4 * (size_t) tap_rows_ * E);
#if defined(BASALT_HIP)
    commit_batch_ = std::min(tap_rows_, kCommitBatchMax);
    mix_ = f(3 * (size_t) commit_batch_ * E);
    fr_ = f(kFrRing * E);
    pos3_ = (int32_t*) dev((size_t) commit_batch_ * 3 * 4, ok);
    kb_ = f((size_t) commit_batch_ * kKV);
    vb_ = f((size_t) commit_batch_ * kKV);
    act_ = dev(bk::native_q8_1_bytes(kE, kSlice), ok);
    act_fp16_ = (uint16_t*) dev((size_t) commit_batch_ * E * 2, ok);
    if (want_tp2_attn) {
        const size_t st_elem_b = kv_fp8_ ? 1 : 2;
        const size_t st_bytes = (size_t) commit_batch_ * (kKvHeads / 2) * kHeadDim * st_elem_b;
        peer_stage_k_ = dev(st_bytes, ok);
        peer_stage_v_ = dev(st_bytes, ok);
        if (kv_fp8_) {
            const size_t sc_bytes = (size_t) commit_batch_ * (kKvHeads / 2) * sizeof(uint16_t);
            peer_stage_ks_ = (uint16_t*) dev(sc_bytes, ok);
            peer_stage_vs_ = (uint16_t*) dev(sc_bytes, ok);
        }
    }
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
        c.kv_heads = c.ring ? kKvHeads : full_kv_heads_dev0_;
        c.fp8 = !c.ring && kv_fp8_;
        const bool q8 = int8_ && !c.ring;
        if (c.ring) {
            const size_t bytes = (size_t) c.cap * (size_t) c.kv_heads * kHeadDim * 2;
            c.k = dev(bytes, ok);
            c.v = dev(bytes, ok);
            continue;
        }
        const uint64_t kv_cell = (uint64_t) c.kv_heads * kHeadDim * (c.fp8 || q8 ? 1ull : 2ull);
        const uint64_t cell[4] = {kv_cell, kv_cell, kKvScaleBytes, kKvScaleBytes};
        void* buf[4] = {};
        for (int j = 0; j < (q8 ? 4 : 2); ++j) {
            auto a = std::make_unique<core::ElasticArray>();
            if (ok && !a->open((uint64_t) c.cap * cell[j], err, 1)) ok = false;
            buf[j] = a->data();
            full_.push_back(std::move(a));
            full_cell_.push_back(cell[j]);
        }
        if (q8) {
            c.q8.k = (int8_t*) buf[0];
            c.q8.v = (int8_t*) buf[1];
            c.q8.ks = (uint16_t*) buf[2];
            c.q8.vs = (uint16_t*) buf[3];
        } else {
            c.k = buf[0];
            c.v = buf[1];
            if (c.fp8) {
                c.ks = (uint16_t*) dev((size_t) c.cap * (size_t) c.kv_heads * 2, ok);
                c.vs = (uint16_t*) dev((size_t) c.cap * (size_t) c.kv_heads * 2, ok);
            }
        }
    }
    count_backed();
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
    if (ok && (cudaMallocHost((void**) &ids_h_, kDsBlock * 2 * 4) != cudaSuccess ||
               cudaMallocHost((void**) &conf_h_, kDsBlock * 2 * 4) != cudaSuccess ||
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
    if (df2_) return df2_->attach_peer(dev0, peer_dev, peer_stream, err);
    if (!w_ || dump_ || peer_dev < 0 || !peer_stream || peer_ready()) return true;
    dev0_ = dev0;
    destroy_graphs();
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(dev0_);

    auto realloc_dev0_full_kv = [&](int target_heads) -> bool {
        if (full_kv_heads_dev0_ == target_heads) return true;
        if (lo_ != 0 || hi_ != 0 || backed_cells_ != 0 || int8_) return false;
        auto free_old = [&](void* p) {
            if (!p) return;
            auto it = std::find(allocs_.begin(), allocs_.end(), p);
            if (it != allocs_.end()) allocs_.erase(it);
            (void) cudaFree(p);
        };
        full_.clear();
        full_cell_.clear();
        for (Cache& c : cache_) {
            if (c.ring) continue;
            c.k = nullptr;
            c.v = nullptr;
            free_old(c.ks); c.ks = nullptr;
            free_old(c.vs); c.vs = nullptr;
            bool rok = true;
            const uint64_t elem_b = c.fp8 ? 1ull : 2ull;
            const uint64_t cell_b = (uint64_t) target_heads * kHeadDim * elem_b;
            c.kv_heads = target_heads;
            void* buf[2] = {};
            for (int j = 0; j < 2; ++j) {
                auto a = std::make_unique<core::ElasticArray>();
                if (rok && !a->open((uint64_t) c.cap * cell_b, err, 1)) rok = false;
                buf[j] = a->data();
                full_.push_back(std::move(a));
                full_cell_.push_back(cell_b);
            }
            c.k = buf[0];
            c.v = buf[1];
            if (c.fp8) {
                c.ks = (uint16_t*) dev((size_t) c.cap * (size_t) target_heads * 2, rok);
                c.vs = (uint16_t*) dev((size_t) c.cap * (size_t) target_heads * 2, rok);
            }
            if (!rok) return false;
        }
        full_kv_heads_dev0_ = target_heads;
        count_backed();
        return true;
    };

    if (!w_->peer_ready()) {
        if (!realloc_dev0_full_kv(kKvHeads)) {
            cudaSetDevice(prev);
            err = "out of device memory restoring DSpark full KV heads";
            return false;
        }
        cudaSetDevice(prev);
        return true;
    }

    bool ok = true;
    std::vector<void*> new_dev0, new_unc0, new_dev1, new_unc1;
    std::vector<std::unique_ptr<core::ElasticArray>> new_pfull;
    std::vector<uint64_t> new_pfull_cell;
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

    bool want_tp2_attn = !int8_ && (peer_dev != dev0_) && dspark_tp2_attn_enabled(context_);
    if (want_tp2_attn && full_kv_heads_dev0_ != kKvHeads / 2) {
        if (!realloc_dev0_full_kv(kKvHeads / 2)) want_tp2_attn = false;
    } else if (!want_tp2_attn && full_kv_heads_dev0_ != kKvHeads) {
        if (!realloc_dev0_full_kv(kKvHeads)) ok = false;
    }
    float *q_lo = nullptr, *attn_lo = nullptr, *attn_hi_recv = nullptr;
    uint32_t *af_1to0 = nullptr, *as0_sig = nullptr, *as0_wait = nullptr;
    if (want_tp2_attn) {
        const size_t half_q_bytes = (size_t) kDsBlock * (kHeads / 2) * kHeadDim * sizeof(float);
        q_lo = (float*) alloc0(half_q_bytes);
        attn_lo = (float*) alloc0(half_q_bytes);
        attn_hi_recv = (float*) unc0(half_q_bytes);
        af_1to0 = (uint32_t*) unc0(64);
        as0_sig = (uint32_t*) alloc0(16);
        as0_wait = (uint32_t*) alloc0(16);
    }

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

    Cache p_full{};
    float *p_qr = nullptr, *p_attn = nullptr, *p_att_scr = nullptr;
    int32_t* p_pos = nullptr;
    uint32_t *af_0to1 = nullptr, *as1_sig = nullptr, *as1_wait = nullptr;
    if (want_tp2_attn) {
        const int64_t p_cap = full_cells(context_);
        const int p_kvh = kKvHeads / 2;
        const size_t p_elem = kv_fp8_ ? 1 : 2;
        const uint64_t p_cell = (uint64_t) p_kvh * kHeadDim * p_elem;
        p_full.cap = p_cap;
        p_full.kv_heads = p_kvh;
        p_full.ring = false;
        p_full.fp8 = kv_fp8_;
        void* pbuf[2] = {};
        for (int j = 0; j < 2; ++j) {
            auto a = std::make_unique<core::ElasticArray>();
            if (ok && !a->open((uint64_t) p_cap * p_cell, err, 1)) ok = false;
            pbuf[j] = a->data();
            new_pfull.push_back(std::move(a));
            new_pfull_cell.push_back(p_cell);
        }
        p_full.k = pbuf[0];
        p_full.v = pbuf[1];
        if (kv_fp8_) {
            p_full.ks = (uint16_t*) alloc1((size_t) p_cap * (size_t) p_kvh * 2);
            p_full.vs = (uint16_t*) alloc1((size_t) p_cap * (size_t) p_kvh * 2);
        }
        const size_t half_q_bytes = (size_t) kDsBlock * (kHeads / 2) * kHeadDim * sizeof(float);
        p_qr = (float*) unc1(half_q_bytes);
        p_pos = (int32_t*) unc1(16);
        p_attn = (float*) alloc1(half_q_bytes);
        p_att_scr = (float*) alloc1(bk::gqa_decode_scratch_floats(att_cells_, kDsBlock, kHeads / 2, kHeadDim) * sizeof(float));
        af_0to1 = (uint32_t*) unc1(64);
        as1_sig = (uint32_t*) alloc1(16);
        as1_wait = (uint32_t*) alloc1(16);
    }

    if (!ok) {
        new_pfull.clear();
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
    for (auto& a : new_pfull) peer_full_.push_back(std::move(a));
    for (uint64_t cb : new_pfull_cell) peer_full_cell_.push_back(cb);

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
    if (want_tp2_attn) {
        tp2_attn_ = true;
        peer_full_cache_ = p_full;
        q_lo_ = q_lo;
        attn_lo_ = attn_lo;
        attn_hi_recv_ = attn_hi_recv;
        peer_qr_ = p_qr;
        peer_pos_d_ = p_pos;
        peer_attn_ = p_attn;
        peer_att_scr_ = p_att_scr;
        attn_flag_0to1_ = af_0to1;
        attn_flag_1to0_ = af_1to0;
        attn_seq_0_sig_ = as0_sig;
        attn_seq_0_wait_ = as0_wait;
        attn_seq_1_sig_ = as1_sig;
        attn_seq_1_wait_ = as1_wait;
    }
    peer_dev_ = peer_dev;
    cu1_ = query_cu_count(peer_dev_);
    peer_stream_ = peer_stream;
    count_backed();
    return true;
}

void DsparkHook::set_peer_launcher(PeerLaunchFn fn, void* ctx) {
    peer_launcher_ = fn;
    peer_launcher_ctx_ = ctx;
    if (df2_) df2_->set_peer_launcher(fn, ctx);
}

bool DsparkHook::use_peer_for(int n) const {
    return peer_ready() && n >= peer_step_min_n();
}
#endif

int DsparkHook::slot_of_visit(int visit) const {
    if (df2_) return df2_->slot_of_visit(visit);
    return w_ && visit >= 0 && visit < (int) slot_.size() ? slot_[(size_t) visit] : -1;
}

void DsparkHook::commit_taps(const DsTapPtrs& taps, const int32_t* pos_d, int rows, void* stream) {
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
        DsTapPtrs sub;
        for (int k = 0; k < kDsTargets; ++k) sub.p[k] = taps.p[k] + (size_t) r0 * kE;
        dspark_mix_ptrs(sub, n, ma, mix_, (int64_t) kSlice * kE, pos_d + r0, fr_, kFrRing, pos3_, stream);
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
            if (!c.ring && (c.fp8 ||
#if defined(BASALT_HIP)
                            tp2_attn_
#else
                            false
#endif
                            )) {
                DsQkPrepArgs qa;
                qa.k = kb_;
                qa.v = vb_;
                qa.k_norm = L.k_ctx_norm;
                qa.eps = d.rms_eps;
                qa.rope_base = d.rope_base;
                qa.pos = pos3_;
                qa.T = n;
                qa.n_head = 0;
                qa.n_kv = kKvHeads;
                qa.k_cache0 = c.k;
                qa.v_cache0 = c.v;
                qa.k_scale0 = c.ks;
                qa.v_scale0 = c.vs;
                qa.kv_heads0 = c.kv_heads;
#if defined(BASALT_HIP)
                if (tp2_attn_) {
                    qa.k_cache1 = peer_full_cache_.k;
                    qa.v_cache1 = peer_full_cache_.v;
                    qa.k_scale1 = peer_full_cache_.ks;
                    qa.v_scale1 = peer_full_cache_.vs;
                }
#endif
                qa.cap = c.cap;
                qa.cell0_dev = pos_d + r0;
                qa.fp8 = c.fp8;
                dspark_qk_prepare(qa, stream);
            } else {
                bk::attn_qk_prepare(nullptr, kb_, vb_, nullptr, L.k_ctx_norm, d.rms_eps, rope, pos3_, n, 0, kKvHeads,
                                    nullptr, static_cast<uint16_t*>(c.k), static_cast<uint16_t*>(c.v), 0, stream,
                                    kHeadDim, false, c.cap, pos_d + r0, c.q8);
            }
        }
    }
}

void DsparkHook::put_cache(const Cache& c, int i, uint16_t** k, uint16_t** v, uint16_t** ks, uint16_t** vs) {
    k[i] = c.q8.k ? (uint16_t*) c.q8.k : static_cast<uint16_t*>(c.k);
    v[i] = c.q8.k ? (uint16_t*) c.q8.v : static_cast<uint16_t*>(c.v);
    ks[i] = c.q8.ks;
    vs[i] = c.q8.vs;
}

void DsparkHook::use_tap(float* tap, int rows) {
    tap_ = tap;
    tap_rows_ = rows;
    if (df2_) df2_->use_tap(tap, rows);
}

void DsparkHook::commit(const int32_t* pos_d, int rows, void* stream, int row0) {
    if (df2_) {
        df2_->commit(pos_d, rows, stream, row0);
        return;
    }
    if (!w_ || rows <= 0) return;
    DsTapPtrs taps;
    for (int k = 0; k < kDsTargets; ++k) taps.p[k] = tap(k) + (size_t) row0 * kE;
    commit_taps(taps, pos_d, rows, stream);
}

void DsparkHook::commit_prompt(const int32_t* pos_d, int rows, basalt::prefill::mmq::Context& mmq, const PromptScratch& s,
                               void* stream, int64_t pos0, int64_t prompt_end) {
    if (df2_) {
        df2_->commit_prompt(pos_d, rows, mmq, s, stream, pos0, prompt_end);
        return;
    }
    (void) pos_d;
    (void) rows;
    (void) mmq;
    (void) s;
    (void) stream;
    (void) pos0;
    (void) prompt_end;
}

void DsparkHook::commit_from(const float* const* taps, const int32_t* pos_d, int rows, void* stream) {
    if (!w_ || rows <= 0 || !taps) return;
    if (df2_) {
        for (int k = 0; k < kDsTargets; ++k) {
            if (taps[k] != tap(k))
                cudaMemcpyAsync(tap(k), taps[k], (size_t) rows * kE * 4, cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
        }
        df2_->commit(pos_d, rows, stream, 0);
        return;
    }
    DsTapPtrs tp;
    for (int k = 0; k < kDsTargets; ++k) tp.p[k] = taps[k];
    commit_taps(tp, pos_d, rows, stream);
}

#if defined(BASALT_HIP)
void DsparkHook::commit_prompt(const int32_t* pos_d, int64_t pos0, int rows, int tap_row_off, int64_t prompt_end,
                               void* stream, const float* const* ext_taps) {
    if (df2_) {
        (void) ext_taps;
        df2_->commit_prompt_window(pos_d, pos0, rows, tap_row_off, prompt_end, stream);
        return;
    }
    if (!w_ || rows <= 0) return;
    if (commit_batch_ <= kSlice || (!tp2_attn_ && rows <= kSlice && tap_row_off == 0)) {
        if (ext_taps) commit_from(ext_taps, pos_d, rows, stream);
        else commit(pos_d, rows, stream);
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
    for (int r0 = 0; r0 < rows; r0 += commit_batch_) {
        const int n = std::min(commit_batch_, rows - r0);
        const int64_t batch_end = pos0 + r0 + n;
        if (ext_taps) {
            DsTapPtrs sub;
            for (int k = 0; k < kDsTargets; ++k) sub.p[k] = ext_taps[k] + (size_t) (tap_row_off + r0) * kE;
            dspark_mix_ptrs(sub, n, ma, mix_, (int64_t) commit_batch_ * kE, pos_d + r0, fr_, kFrRing, pos3_, stream);
        } else {
            dspark_mix(tap_ + (size_t) (tap_row_off + r0) * kE, (int64_t) tap_rows_ * kE, n, ma, mix_,
                       (int64_t) commit_batch_ * kE, pos_d + r0, fr_, kFrRing, pos3_, stream);
        }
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
            if (!c.ring && (c.fp8 || tp2_attn_)) {
                const bool use_peer_stage =
                    tp2_attn_ && peer_stage_k_ != nullptr && peer_stage_v_ != nullptr &&
                    (!c.fp8 || (peer_stage_ks_ != nullptr && peer_stage_vs_ != nullptr));
                DsQkPrepArgs qa;
                qa.k = kb_;
                qa.v = vb_;
                qa.k_norm = L.k_ctx_norm;
                qa.eps = d.rms_eps;
                qa.rope_base = d.rope_base;
                qa.pos = pos3_;
                qa.T = n;
                qa.n_head = 0;
                qa.n_kv = kKvHeads;
                qa.k_cache0 = c.k;
                qa.v_cache0 = c.v;
                qa.k_scale0 = c.ks;
                qa.v_scale0 = c.vs;
                qa.kv_heads0 = c.kv_heads;
                if (tp2_attn_) {
                    qa.k_cache1 = use_peer_stage ? peer_stage_k_ : peer_full_cache_.k;
                    qa.v_cache1 = use_peer_stage ? peer_stage_v_ : peer_full_cache_.v;
                    qa.k_scale1 = use_peer_stage ? peer_stage_ks_ : peer_full_cache_.ks;
                    qa.v_scale1 = use_peer_stage ? peer_stage_vs_ : peer_full_cache_.vs;
                    qa.peer_local_stage = use_peer_stage;
                }
                qa.cap = c.cap;
                qa.cell0_dev = pos_d + r0;
                qa.fp8 = c.fp8;
                dspark_qk_prepare(qa, stream);
                if (use_peer_stage) {
                    const int64_t batch_pos0 = pos0 + r0;
                    const int64_t start_cell = (c.cap > 0) ? (batch_pos0 % c.cap) : batch_pos0;
                    const int64_t first = (c.cap > 0) ? std::min<int64_t>(n, c.cap - start_cell) : n;
                    const int64_t second = n - first;
                    const int local_nkv = kKvHeads / 2;
                    const size_t row_bytes = (size_t) local_nkv * kHeadDim * (c.fp8 ? 1 : 2);
                    const cudaStream_t st = (cudaStream_t) stream;
                    cudaMemcpyPeerAsync(static_cast<uint8_t*>(peer_full_cache_.k) + (size_t) start_cell * row_bytes,
                                        peer_dev_, peer_stage_k_, dev0_, (size_t) first * row_bytes, st);
                    cudaMemcpyPeerAsync(static_cast<uint8_t*>(peer_full_cache_.v) + (size_t) start_cell * row_bytes,
                                        peer_dev_, peer_stage_v_, dev0_, (size_t) first * row_bytes, st);
                    if (second > 0) {
                        cudaMemcpyPeerAsync(peer_full_cache_.k, peer_dev_,
                                            static_cast<const uint8_t*>(peer_stage_k_) + (size_t) first * row_bytes,
                                            dev0_, (size_t) second * row_bytes, st);
                        cudaMemcpyPeerAsync(peer_full_cache_.v, peer_dev_,
                                            static_cast<const uint8_t*>(peer_stage_v_) + (size_t) first * row_bytes,
                                            dev0_, (size_t) second * row_bytes, st);
                    }
                    if (c.fp8) {
                        for (int h = 0; h < local_nkv; ++h) {
                            const size_t src_base = (size_t) h * (size_t) n;
                            const size_t dst_base = (size_t) h * (size_t) peer_full_cache_.cap;
                            cudaMemcpyPeerAsync(peer_full_cache_.ks + dst_base + (size_t) start_cell, peer_dev_,
                                                peer_stage_ks_ + src_base, dev0_, (size_t) first * sizeof(uint16_t), st);
                            cudaMemcpyPeerAsync(peer_full_cache_.vs + dst_base + (size_t) start_cell, peer_dev_,
                                                peer_stage_vs_ + src_base, dev0_, (size_t) first * sizeof(uint16_t), st);
                            if (second > 0) {
                                cudaMemcpyPeerAsync(peer_full_cache_.ks + dst_base, peer_dev_,
                                                    peer_stage_ks_ + src_base + (size_t) first, dev0_,
                                                    (size_t) second * sizeof(uint16_t), st);
                                cudaMemcpyPeerAsync(peer_full_cache_.vs + dst_base, peer_dev_,
                                                    peer_stage_vs_ + src_base + (size_t) first, dev0_,
                                                    (size_t) second * sizeof(uint16_t), st);
                            }
                        }
                    }
                }
            } else {
                bk::attn_qk_prepare(nullptr, kb_, vb_, nullptr, L.k_ctx_norm, d.rms_eps, rope, pos3_, n, 0, kKvHeads,
                                    nullptr, static_cast<uint16_t*>(c.k), static_cast<uint16_t*>(c.v), 0, stream,
                                    kHeadDim, false, c.cap, pos_d + r0, c.q8);
            }
        }
    }
}
#endif

void DsparkHook::note(int64_t pos0, int rows) {
    if (df2_) {
        df2_->note(pos0, rows);
        return;
    }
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
        if (!c.ring && (c.fp8 ||
#if defined(BASALT_HIP)
                        tp2_attn_
#else
                        false
#endif
                        )) {
            DsQkPrepArgs qa;
            qa.q = q_;
            qa.k = kb_;
            qa.v = vb_;
            qa.q_norm = L.q_norm;
            qa.k_norm = L.k_norm;
            qa.eps = d.rms_eps;
            qa.rope_base = d.rope_base;
            qa.pos = pos3b_;
            qa.T = kDsBlock;
            qa.n_head = kHeads;
            qa.n_kv = kKvHeads;
            qa.q_out = qr_;
            qa.k_cache0 = c.k;
            qa.v_cache0 = c.v;
            qa.k_scale0 = c.ks;
            qa.v_scale0 = c.vs;
            qa.kv_heads0 = c.kv_heads;
#if defined(BASALT_HIP)
            if (tp2_attn_) {
                qa.k_cache1 = peer_full_cache_.k;
                qa.v_cache1 = peer_full_cache_.v;
                qa.k_scale1 = peer_full_cache_.ks;
                qa.v_scale1 = peer_full_cache_.vs;
            }
#endif
            qa.cap = c.cap;
            qa.cell0_dev = &meta_d_->pos;
            qa.fp8 = c.fp8;
            dspark_qk_prepare(qa, stream);
        } else {
            bk::attn_qk_prepare(q_, kb_, vb_, L.q_norm, L.k_norm, d.rms_eps, rope_of(d), pos3b_, kDsBlock, kHeads, kKvHeads, qr_,
                                static_cast<uint16_t*>(c.k), static_cast<uint16_t*>(c.v), 0, stream, kHeadDim, false, c.cap,
                                &meta_d_->pos, c.q8);
        }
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

void DsparkHook::stage_peer_full(int n, int bucket, void* peer_stream) {
    if (tp2_attn_) {
        const int full_gx = bucket_gx(bucket, true);
        dspark_p2p_wait(attn_seq_1_wait_, attn_flag_0to1_, peer_stream);
        bk::gqa_window_attn_dev(peer_qr_, static_cast<const uint16_t*>(peer_full_cache_.k),
                                static_cast<const uint16_t*>(peer_full_cache_.v), kHeads / 2, kKvHeads / 2, kHeadDim,
                                peer_pos_d_, kDsBlock, 0, peer_full_cache_.cap, peer_att_scr_, att_cells_, full_gx,
                                nullptr, peer_attn_, peer_stream, true, peer_full_cache_.ks, peer_full_cache_.vs);
        dspark_p2p_push_signal(peer_attn_, attn_hi_recv_,
                               (size_t) kDsBlock * (kHeads / 2) * kHeadDim * sizeof(float), attn_seq_1_sig_,
                               attn_flag_1to0_, peer_stream);
    }
    if (use_peer_for(n)) {
        stage_head_peer(n, peer_stream);
    }
}
#endif

// Run the entire block (all 4 stages + all 3 device-pos GQA layers) in one stream so it captures into 1 graph.
void DsparkHook::run_full(int n, int bucket, void* stream) {
    const DsparkGeometry& d = w_->geo;
#if defined(BASALT_HIP)
    const int full_gx = bucket_gx(bucket, tp2_attn_);
#else
    const int full_gx = bucket_gx(bucket, false);
#endif
    const int64_t swa_chunks = (ring_cells(d) + 31) / 32 + 1;
    const int swa_max_gx = bucket_gx(att_splits_bucket(swa_chunks, false), false);
    for (int k = 0; k <= d.n_layers; ++k) {
        if (k > 0) {
            const Cache& c = cache_[(size_t) k - 1];
            const int64_t window = c.ring ? (int64_t) d.window + 1 : 0;
            const int64_t scr_cells = c.ring ? ring_cells(d) : att_cells_;
            const int gx = c.ring ? std::min(full_gx, swa_max_gx) : full_gx;
#if defined(BASALT_HIP)
            if (!c.ring && tp2_attn_) {
                dspark_tp2_attn_prep_push(qr_, &meta_d_->pos, kDsBlock, q_lo_, peer_qr_, peer_pos_d_,
                                          attn_seq_0_sig_, attn_flag_0to1_, stream);
                bk::gqa_window_attn_dev(q_lo_, static_cast<const uint16_t*>(c.k), static_cast<const uint16_t*>(c.v),
                                        kHeads / 2, kKvHeads / 2, kHeadDim, &meta_d_->pos, kDsBlock, window, c.cap,
                                        att_scr_, scr_cells, gx, nullptr, attn_lo_, stream, true, c.ks, c.vs);
                dspark_tp2_attn_wait_gather(attn_seq_0_wait_, attn_flag_1to0_, attn_lo_, attn_hi_recv_, attn_,
                                            kDsBlock, stream);
            } else {
                bk::gqa_window_attn_dev(qr_, static_cast<const uint16_t*>(c.k), static_cast<const uint16_t*>(c.v),
                                        kHeads, kKvHeads, kHeadDim, &meta_d_->pos, kDsBlock, window, c.cap,
                                        att_scr_, scr_cells, gx, nullptr, attn_, stream, true, c.ks, c.vs);
            }
#else
            bk::gqa_window_attn_dev(qr_, static_cast<const uint16_t*>(c.k), static_cast<const uint16_t*>(c.v),
                                    kHeads, kKvHeads, kHeadDim, &meta_d_->pos, kDsBlock, window, c.cap,
                                    att_scr_, scr_cells, gx, nullptr, attn_, stream, true, c.ks, c.vs);
#endif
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
        if (tp2_attn_ || use_peer_for(n)) {
            cudaSetDevice(peer_dev_);
            stage_peer_full(n, bucket, peer_stream_);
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
    const bool need_peer = tp2_attn_ || use_peer_for(n);
    const int pb = tp2_attn_ ? bucket : 0;
    if (need_peer && !g_peer_[n][pb]) {
        cudaSetDevice(peer_dev_);
        cudaGraph_t pg = nullptr;
        const cudaStream_t pst = (cudaStream_t) peer_stream_;
        cudaError_t pci = cudaStreamBeginCapture(pst, cudaStreamCaptureModeThreadLocal);
        if (pci == cudaSuccess) {
            try {
                stage_peer_full(n, bucket, peer_stream_);
            } catch (...) {
                abort_if_capturing(pst);
                cudaSetDevice(dev0_);
                throw;
            }
            const cudaError_t pce = cudaStreamEndCapture(pst, &pg);
            pci = pce == cudaSuccess ? cudaGraphInstantiateWithFlags(&g_peer_[n][pb], pg, 0) : pce;
            if (pg) cudaGraphDestroy(pg);
        }
        if (pci != cudaSuccess) abort_if_capturing(pst);
        cudaSetDevice(dev0_);
        if (pci != cudaSuccess) {
            (void) cudaGetLastError();
            g_peer_[n][pb] = nullptr;
            basalt::log::warn("basalt inkling2", "drafter: peer graph failed (%s); running without graphs",
                              cudaGetErrorString(pci));
            return false;
        }
    }
    bool peer_launched_async = false;
    if (need_peer && peer_launcher_) {
        peer_launched_async = peer_launcher_(peer_launcher_ctx_, peer_dev_, peer_stream_, g_peer_[n][pb]);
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
    if (need_peer && !peer_launched_async) {
        cudaSetDevice(peer_dev_);
        const cudaError_t le1 = cudaGraphLaunch(g_peer_[n][pb], (cudaStream_t) peer_stream_);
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

model::Result DsparkHook::run_block_once(int32_t anchor, int64_t pos, int n, bool use_es, void* stream) {
    meta_h_->anchor = anchor;
    meta_h_->pos = (int32_t) pos;
    meta_h_->stop_flag = 0;
    meta_h_->made = 0;
    const bool es_on = use_es && has_need_ && !dump_ && early_stop_enabled();
    for (int i = 0; i < kDsDrafts; ++i) meta_h_->cutoff[i] = es_on ? cutoff_h_[i] : 0.0f;
    cudaMemcpyAsync(meta_d_, meta_h_, sizeof(DsMeta), cudaMemcpyHostToDevice, (cudaStream_t) stream);
    if (dump_ || !stream || !dspark_graphs_enabled()) graphs_ = false;
    const int64_t full_chunks = (pos + kDsBlock + 31) / 32;
#if defined(BASALT_HIP)
    const int bucket = att_splits_bucket(full_chunks, tp2_attn_);
#else
    const int bucket = att_splits_bucket(full_chunks, false);
#endif
    try {
        if (!graphs_ || !run_full_graph(n, bucket, stream)) {
            graphs_ = false;
#if defined(BASALT_HIP)
            if (tp2_attn_ || use_peer_for(n)) {
                cudaSetDevice(peer_dev_);
                stage_peer_full(n, bucket, peer_stream_);
                cudaSetDevice(dev0_);
            }
#endif
            run_full(n, bucket, stream);
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("inkling2: the drafter: ") + e.what()};
    }
    return {};
}

model::Result DsparkHook::draft_begin(int32_t anchor, int64_t pos, int n, void* stream) {
    if (df2_) return df2_->draft_begin(anchor, pos, n, stream);
    if (!w_) return {model::Status::NotImplemented, "inkling2: the pack has no drafter"};
    pending_ = 0;
    chain_want_ = 0;
    batch_owner_ = nullptr;
    batch_slot_ = -1;
    const float chain_thr = dspark_chain_conf_threshold();
    const int want_total = (chain_thr > 0.0f && !dump_ && n > kDsDrafts)
        ? std::min(n, 2 * kDsDrafts)
        : std::min(n, kDsDrafts);
    const int n1 = std::min(want_total, kDsDrafts);
    // the Markov head's context is the row before the anchor's: kept for the last kFrRing positions run
    if (n1 < 1 || pos < 1 || pos - 1 >= hi_ || pos - 1 < std::max(lo_, hi_ - kFrRing) || pos + kDsBlock > backed_cells_)
        return {};
    if (int8_) {
        const DsparkGeometry& d = w_->geo;
        meta_h_->anchor = anchor;
        meta_h_->pos = (int32_t) pos;
        meta_h_->stop_flag = 0;
        meta_h_->made = 0;
        for (int i = 0; i < kDsDrafts; ++i) meta_h_->cutoff[i] = 0.0f;
        cudaMemcpyAsync(meta_d_, meta_h_, sizeof(DsMeta), cudaMemcpyHostToDevice, (cudaStream_t) stream);
        graphs_ = false;
        try {
            for (int k = 0; k <= d.n_layers; ++k) {
                if (k > 0) {
                    const Cache& c = cache_[(size_t) k - 1];
                    const int64_t window = c.ring ? (int64_t) d.window + 1 : pos + kDsBlock;
                    const int64_t cells = pos + kDsBlock - std::max<int64_t>(0, pos - window + 1) + 64;
                    bk::gqa_window_attn(qr_, static_cast<const uint16_t*>(c.k), static_cast<const uint16_t*>(c.v), kHeads,
                                        kKvHeads, kHeadDim, pos, kDsBlock, pos + kDsBlock, window, c.cap, att_scr_,
                                        std::min(att_cells_, cells), attn_, stream, true, c.q8);
                }
                stage(k, n1, stream);
            }
        } catch (const std::exception& e) {
            return {model::Status::Error, std::string("inkling2: the drafter: ") + e.what()};
        }
        pending_ = n1;
        chain_want_ = 0;
    } else {
        model::Result r = run_block_once(anchor, pos, n1, true, stream);
        if (!r.ok()) return r;
        pending_ = n1;
        chain_want_ = want_total - n1;
    }
    block_pos_ = pos;
    block_anchor_ = anchor;
    return {};
}

model::Result DsparkHook::draft_end(int32_t* ids, float* conf, int max_n, int& n, const model::ModelSession::DraftNeed& need,
                                    void* stream) {
    if (df2_) return df2_->draft_end(ids, conf, max_n, n, stream);
    n = 0;
    if (!w_) return {model::Status::NotImplemented, "inkling2: the pack has no drafter"};
    if (pending_ == 0) return {};
    if (batch_owner_) {
        model::Result r = batch_owner_->take(batch_slot_, pending_, ids, conf, max_n, n);
        pending_ = 0;
        chain_want_ = 0;
        batch_owner_ = nullptr;
        batch_slot_ = -1;
        return r;
    }
    // No redundant cudaStreamSynchronize(peer_stream_): GPU 0's final head_final_peer_fused already waited on GPU 1's flag_1to0_.
    if (cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess) {
        pending_ = 0;
        chain_want_ = 0;
        return {model::Status::Error, std::string("inkling2: the drafter: ") + cudaGetErrorString(cudaGetLastError())};
    }
    const int got1 = (!dump_ && made_h_ && *made_h_ > 0) ? std::min(*made_h_, pending_) : pending_;
    const float chain_thr = dspark_chain_conf_threshold();
    const int n2_want = std::min(chain_want_, std::max(0, max_n - got1));
    if (chain_thr > 0.0f && !dump_ && n2_want > 0 && got1 == kDsDrafts && conf_h_[kDsDrafts - 1] >= chain_thr &&
        block_pos_ + kDsDrafts + kDsBlock <= backed_cells_) {
        int32_t ids1[kDsDrafts];
        float conf1[kDsDrafts];
        for (int i = 0; i < got1; ++i) {
            ids1[i] = ids_h_[i];
            conf1[i] = conf_h_[i];
        }
        const int64_t pos2 = block_pos_ + kDsDrafts;
        const int32_t anchor2 = ids1[kDsDrafts - 1];
        cudaMemcpyAsync(fr_ + (size_t) ((pos2 - 1) % kFrRing) * kE, frc_, kE * 4, cudaMemcpyDeviceToDevice,
                        (cudaStream_t) stream);
        model::Result r2 = run_block_once(anchor2, pos2, n2_want, false, stream);
        if (!r2.ok()) {
            pending_ = 0;
            chain_want_ = 0;
            return r2;
        }
        if (cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess) {
            pending_ = 0;
            chain_want_ = 0;
            return {model::Status::Error, std::string("inkling2: the drafter: ") + cudaGetErrorString(cudaGetLastError())};
        }
        const int got2 = (made_h_ && *made_h_ > 0) ? std::min(*made_h_, n2_want) : n2_want;
        n = std::min(got1 + got2, max_n);
        for (int i = 0; i < got1 && i < n; ++i) {
            ids[i] = ids1[i];
            conf[i] = conf1[i];
        }
        for (int i = 0; i < got2 && got1 + i < n; ++i) {
            ids[got1 + i] = ids_h_[i];
            conf[got1 + i] = conf_h_[i];
        }
    } else {
        n = std::min(got1, max_n);
        for (int i = 0; i < n; ++i) {
            ids[i] = ids_h_[i];
            conf[i] = conf_h_[i];
        }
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
    chain_want_ = 0;
    return {};
}

size_t DsparkHook::running_bytes() const {
    if (df2_) return df2_->running_bytes();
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

void DsparkHook::running_state(int64_t pos, bool save, core::RunningState& st) const {
    if (df2_) {
        df2_->running_state(pos, save, st);
        return;
    }
    (void) pos;
    (void) save;
    running_regions(st);
}

bool DsparkHook::running_restored(int64_t pos, const uint8_t* head) {
    if (df2_) return df2_->running_restored(pos, head);
    (void) pos;
    (void) head;
    return true;
}

size_t DsparkHook::cells_bytes(int64_t positions) const {
    if (df2_) return 0;
    size_t n = 0;
    for (const Cache& c : cache_) {
        if (c.ring) continue;
        if (c.fp8) n += 2 * ((size_t) positions * kKV + (size_t) positions * kKvHeads * 2);
        else n += (size_t) positions * full_cell_bytes(int8_);
    }
    return n;
}

namespace {

template <bool ToBuf>
void ds_tp2_copy_slice(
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
        else if (half_cell == 8) step(std::integral_constant<size_t, 8>{});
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

bool ds_save_tp2_fast(const DsparkKvStaging& st, int dev0, int dev1, cudaStream_t s0, cudaStream_t s1,
                      const void* d0, const void* d1, core::ConversationBuffer& dst, int64_t positions,
                      size_t half_cell) {
    if (positions <= 0) return true;
    const size_t chunk_cells = std::max<size_t>(1, kDsparkKvXferChunkBytes / half_cell);
    const size_t full_cell = half_cell * 2;
    const size_t total_cells = (size_t) positions;
    const size_t n_chunks = (total_cells + chunk_cells - 1) / chunk_cells;
    for (size_t ci = 0; ci < n_chunks; ++ci) {
        const int slot = (int) (ci & 1);
        const size_t c0 = ci * chunk_cells;
        const size_t n_cells = std::min(chunk_cells, total_cells - c0);
        const size_t half_bytes = n_cells * half_cell;
        const size_t src_off = c0 * half_cell;
        (void) cudaSetDevice(dev0);
        if (cudaMemcpyAsync(st.buf[slot][0], static_cast<const uint8_t*>(d0) + src_off, half_bytes,
                            cudaMemcpyDeviceToHost, s0) != cudaSuccess ||
            cudaEventRecord(st.ev[slot][0], s0) != cudaSuccess) {
            (void) cudaStreamSynchronize(s0);
            return false;
        }
        (void) cudaSetDevice(dev1);
        if (cudaMemcpyAsync(st.buf[slot][1], static_cast<const uint8_t*>(d1) + src_off, half_bytes,
                            cudaMemcpyDeviceToHost, s1) != cudaSuccess ||
            cudaEventRecord(st.ev[slot][1], s1) != cudaSuccess) {
            (void) cudaStreamSynchronize(s1);
            (void) cudaSetDevice(dev0);
            return false;
        }
        (void) cudaSetDevice(dev0);
        if (ci > 0) {
            const int ps = (int) ((ci - 1) & 1);
            const size_t pc0 = (ci - 1) * chunk_cells;
            const size_t pn = std::min(chunk_cells, total_cells - pc0);
            if (cudaEventSynchronize(st.ev[ps][0]) != cudaSuccess) return false;
            (void) cudaSetDevice(dev1);
            const cudaError_t e1 = cudaEventSynchronize(st.ev[ps][1]);
            (void) cudaSetDevice(dev0);
            if (e1 != cudaSuccess) return false;
            const uint8_t* h0 = st.buf[ps][0];
            const uint8_t* h1 = st.buf[ps][1];
            const size_t base_b = pc0 * full_cell;
            if (!dst.visit(base_b, pn * full_cell, [&](uint8_t* p, size_t n, size_t at) {
                    ds_tp2_copy_slice<true>(p, n, at, base_b, h0, h1, half_cell);
                    return true;
                }))
                return false;
        }
    }
    const int ls = (int) ((n_chunks - 1) & 1);
    const size_t lc0 = (n_chunks - 1) * chunk_cells;
    const size_t ln = total_cells - lc0;
    if (cudaEventSynchronize(st.ev[ls][0]) != cudaSuccess) return false;
    (void) cudaSetDevice(dev1);
    const cudaError_t e1 = cudaEventSynchronize(st.ev[ls][1]);
    (void) cudaSetDevice(dev0);
    if (e1 != cudaSuccess) return false;
    const uint8_t* h0 = st.buf[ls][0];
    const uint8_t* h1 = st.buf[ls][1];
    const size_t base_b = lc0 * full_cell;
    return dst.visit(base_b, ln * full_cell, [&](uint8_t* p, size_t n, size_t at) {
        ds_tp2_copy_slice<true>(p, n, at, base_b, h0, h1, half_cell);
        return true;
    });
}

bool ds_restore_tp2_fast(const DsparkKvStaging& st, int dev0, int dev1, cudaStream_t s0, cudaStream_t s1,
                         void* d0, void* d1, const core::ConversationBuffer& src, int64_t positions,
                         size_t half_cell) {
    if (positions <= 0) return true;
    const size_t chunk_cells = std::max<size_t>(1, kDsparkKvXferChunkBytes / half_cell);
    const size_t full_cell = half_cell * 2;
    const size_t total_cells = (size_t) positions;
    const size_t n_chunks = (total_cells + chunk_cells - 1) / chunk_cells;
    for (size_t ci = 0; ci < n_chunks; ++ci) {
        const int slot = (int) (ci & 1);
        if (ci >= 2) {
            (void) cudaSetDevice(dev0);
            if (cudaEventSynchronize(st.ev[slot][0]) != cudaSuccess) return false;
            (void) cudaSetDevice(dev1);
            const cudaError_t e1 = cudaEventSynchronize(st.ev[slot][1]);
            (void) cudaSetDevice(dev0);
            if (e1 != cudaSuccess) return false;
        }
        const size_t c0 = ci * chunk_cells;
        const size_t n_cells = std::min(chunk_cells, total_cells - c0);
        const size_t base_b = c0 * full_cell;
        uint8_t* h0 = st.buf[slot][0];
        uint8_t* h1 = st.buf[slot][1];
        if (!src.visit(base_b, n_cells * full_cell, [&](const uint8_t* p, size_t n, size_t at) {
                ds_tp2_copy_slice<false>(p, n, at, base_b, h0, h1, half_cell);
                return true;
            }))
            return false;
        const size_t half_bytes = n_cells * half_cell;
        const size_t dst_off = c0 * half_cell;
        (void) cudaSetDevice(dev0);
        if (cudaMemcpyAsync(static_cast<uint8_t*>(d0) + dst_off, h0, half_bytes, cudaMemcpyHostToDevice, s0) != cudaSuccess ||
            cudaEventRecord(st.ev[slot][0], s0) != cudaSuccess)
            return false;
        (void) cudaSetDevice(dev1);
        if (cudaMemcpyAsync(static_cast<uint8_t*>(d1) + dst_off, h1, half_bytes, cudaMemcpyHostToDevice, s1) != cudaSuccess ||
            cudaEventRecord(st.ev[slot][1], s1) != cudaSuccess) {
            (void) cudaSetDevice(dev0);
            return false;
        }
        (void) cudaSetDevice(dev0);
    }
    (void) cudaSetDevice(dev0);
    const cudaError_t e0 = cudaStreamSynchronize(s0);
    (void) cudaSetDevice(dev1);
    const cudaError_t e1 = cudaStreamSynchronize(s1);
    (void) cudaSetDevice(dev0);
    return e0 == cudaSuccess && e1 == cudaSuccess;
}

bool ds_save_tp2_legacy(int dev0, int dev1, const void* d0, const void* d1, core::ConversationBuffer& dst,
                        int64_t positions, size_t half_cell) {
    if (positions <= 0) return true;
    const size_t full_cell = half_cell * 2;
    const size_t half_run = (size_t) positions * half_cell;
    std::vector<uint8_t> h0(half_run), h1(half_run);
    (void) cudaSetDevice(dev0);
    if (cudaMemcpy(h0.data(), d0, half_run, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    (void) cudaSetDevice(dev1);
    const cudaError_t e = cudaMemcpy(h1.data(), d1, half_run, cudaMemcpyDeviceToHost);
    (void) cudaSetDevice(dev0);
    if (e != cudaSuccess) return false;
    return dst.visit(0, (size_t) positions * full_cell, [&](uint8_t* p, size_t n, size_t at) {
        ds_tp2_copy_slice<true>(p, n, at, 0, h0.data(), h1.data(), half_cell);
        return true;
    });
}

bool ds_restore_tp2_legacy(int dev0, int dev1, void* d0, void* d1, const core::ConversationBuffer& src,
                           int64_t positions, size_t half_cell) {
    if (positions <= 0) return true;
    const size_t full_cell = half_cell * 2;
    const size_t half_run = (size_t) positions * half_cell;
    std::vector<uint8_t> h0(half_run), h1(half_run);
    if (!src.visit(0, (size_t) positions * full_cell, [&](const uint8_t* p, size_t n, size_t at) {
            ds_tp2_copy_slice<false>(p, n, at, 0, h0.data(), h1.data(), half_cell);
            return true;
        }))
        return false;
    (void) cudaSetDevice(dev0);
    if (cudaMemcpy(d0, h0.data(), half_run, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    (void) cudaSetDevice(dev1);
    const cudaError_t e = cudaMemcpy(d1, h1.data(), half_run, cudaMemcpyHostToDevice);
    (void) cudaSetDevice(dev0);
    return e == cudaSuccess;
}

bool ds_save_scales(int dev0, int dev1, cudaStream_t s0, cudaStream_t s1,
                    const uint16_t* d0_sc, const uint16_t* d1_sc,
                    int64_t cap0, int64_t cap1, int local_nkv,
                    core::ConversationBuffer& dst, int64_t positions) {
    if (positions <= 0) return true;
    const bool tp2 = (dev1 >= 0 && d1_sc != nullptr);
    const int total_nkv = tp2 ? local_nkv * 2 : local_nkv;
    std::vector<uint16_t> h0((size_t) local_nkv * (size_t) positions);
    std::vector<uint16_t> h1;
    (void) cudaSetDevice(dev0);
    for (int h = 0; h < local_nkv; ++h) {
        if (cudaMemcpyAsync(h0.data() + (size_t) h * (size_t) positions,
                            d0_sc + (size_t) h * (size_t) cap0,
                            (size_t) positions * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, s0) != cudaSuccess) {
            (void) cudaStreamSynchronize(s0);
            return false;
        }
    }
    if (tp2) {
        h1.resize((size_t) local_nkv * (size_t) positions);
        (void) cudaSetDevice(dev1);
        for (int h = 0; h < local_nkv; ++h) {
            if (cudaMemcpyAsync(h1.data() + (size_t) h * (size_t) positions,
                                d1_sc + (size_t) h * (size_t) cap1,
                                (size_t) positions * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, s1) != cudaSuccess) {
                (void) cudaStreamSynchronize(s1);
                (void) cudaSetDevice(dev0);
                return false;
            }
        }
        const cudaError_t e1 = cudaStreamSynchronize(s1);
        (void) cudaSetDevice(dev0);
        if (e1 != cudaSuccess) {
            (void) cudaStreamSynchronize(s0);
            return false;
        }
    }
    if (cudaStreamSynchronize(s0) != cudaSuccess) return false;
    return dst.visit(0, (size_t) positions * (size_t) total_nkv * sizeof(uint16_t),
                     [&](uint8_t* p, size_t n, size_t at) {
        if ((at & 1u) == 0 && (n & 1u) == 0) {
            auto* out16 = reinterpret_cast<uint16_t*>(p);
            const size_t elem0 = at >> 1;
            const size_t cnt = n >> 1;
            for (size_t i = 0; i < cnt; ++i) {
                const size_t idx = elem0 + i;
                const size_t pos = idx / (size_t) total_nkv;
                const int head = (int) (idx - pos * (size_t) total_nkv);
                out16[i] = (tp2 && head >= local_nkv)
                    ? h1[(size_t) (head - local_nkv) * (size_t) positions + pos]
                    : h0[(size_t) head * (size_t) positions + pos];
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                const size_t gbyte = at + i;
                const size_t idx = gbyte >> 1;
                const size_t pos = idx / (size_t) total_nkv;
                const int head = (int) (idx - pos * (size_t) total_nkv);
                const uint16_t val = (tp2 && head >= local_nkv)
                    ? h1[(size_t) (head - local_nkv) * (size_t) positions + pos]
                    : h0[(size_t) head * (size_t) positions + pos];
                p[i] = static_cast<uint8_t>((val >> ((gbyte & 1u) * 8u)) & 0xffu);
            }
        }
        return true;
    });
}

bool ds_restore_scales(int dev0, int dev1, cudaStream_t s0, cudaStream_t s1,
                       uint16_t* d0_sc, uint16_t* d1_sc,
                       int64_t cap0, int64_t cap1, int local_nkv,
                       const core::ConversationBuffer& src, int64_t positions) {
    if (positions <= 0) return true;
    const bool tp2 = (dev1 >= 0 && d1_sc != nullptr);
    const int total_nkv = tp2 ? local_nkv * 2 : local_nkv;
    std::vector<uint16_t> h0((size_t) local_nkv * (size_t) positions, 0);
    std::vector<uint16_t> h1;
    if (tp2) h1.assign((size_t) local_nkv * (size_t) positions, 0);
    if (!src.visit(0, (size_t) positions * (size_t) total_nkv * sizeof(uint16_t),
                   [&](const uint8_t* p, size_t n, size_t at) {
            if ((at & 1u) == 0 && (n & 1u) == 0) {
                const auto* in16 = reinterpret_cast<const uint16_t*>(p);
                const size_t elem0 = at >> 1;
                const size_t cnt = n >> 1;
                for (size_t i = 0; i < cnt; ++i) {
                    const size_t idx = elem0 + i;
                    const size_t pos = idx / (size_t) total_nkv;
                    const int head = (int) (idx - pos * (size_t) total_nkv);
                    if (tp2 && head >= local_nkv) h1[(size_t) (head - local_nkv) * (size_t) positions + pos] = in16[i];
                    else h0[(size_t) head * (size_t) positions + pos] = in16[i];
                }
            } else {
                for (size_t i = 0; i < n; ++i) {
                    const size_t gbyte = at + i;
                    const size_t idx = gbyte >> 1;
                    const size_t pos = idx / (size_t) total_nkv;
                    const int head = (int) (idx - pos * (size_t) total_nkv);
                    const uint16_t part = static_cast<uint16_t>(p[i]) << ((gbyte & 1u) * 8u);
                    if (tp2 && head >= local_nkv) h1[(size_t) (head - local_nkv) * (size_t) positions + pos] |= part;
                    else h0[(size_t) head * (size_t) positions + pos] |= part;
                }
            }
            return true;
        }))
        return false;
    (void) cudaSetDevice(dev0);
    for (int h = 0; h < local_nkv; ++h) {
        if (cudaMemcpyAsync(d0_sc + (size_t) h * (size_t) cap0,
                            h0.data() + (size_t) h * (size_t) positions,
                            (size_t) positions * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, s0) != cudaSuccess) {
            (void) cudaStreamSynchronize(s0);
            return false;
        }
    }
    if (tp2) {
        (void) cudaSetDevice(dev1);
        for (int h = 0; h < local_nkv; ++h) {
            if (cudaMemcpyAsync(d1_sc + (size_t) h * (size_t) cap1,
                                h1.data() + (size_t) h * (size_t) positions,
                                (size_t) positions * sizeof(uint16_t),
                                cudaMemcpyHostToDevice, s1) != cudaSuccess) {
                (void) cudaStreamSynchronize(s1);
                (void) cudaSetDevice(dev0);
                return false;
            }
        }
        const cudaError_t e1 = cudaStreamSynchronize(s1);
        (void) cudaSetDevice(dev0);
        if (e1 != cudaSuccess) {
            (void) cudaStreamSynchronize(s0);
            return false;
        }
    }
    return cudaStreamSynchronize(s0) == cudaSuccess;
}

}  // namespace

int64_t DsparkHook::backed_cells() const { return df2_ ? df2_->backed_cells() : backed_cells_; }

void DsparkHook::count_backed() {
    backed_cells_ = full_cells(context_);
    for (size_t i = 0; i < full_.size(); ++i)
        backed_cells_ = std::min<int64_t>(backed_cells_, (int64_t) (full_[i]->backed() / full_cell_[i]));
#if defined(BASALT_HIP)
    for (size_t i = 0; i < peer_full_.size(); ++i)
        backed_cells_ = std::min<int64_t>(backed_cells_, (int64_t) (peer_full_[i]->backed() / peer_full_cell_[i]));
#endif
}

uint64_t DsparkHook::grow_bytes(int64_t target, int64_t positions) const {
    if (df2_) return df2_->grow_bytes(positions);
    positions = target;
    uint64_t n = 0;
    const uint64_t cells = (uint64_t) std::min(full_cells(context_), full_cells(positions));
    for (size_t i = 0; i < full_.size(); ++i) n += full_[i]->growth(cells * full_cell_[i]);
#if defined(BASALT_HIP)
    for (size_t i = 0; i < peer_full_.size(); ++i) n += peer_full_[i]->growth(cells * peer_full_cell_[i]);
#endif
    return n;
}

bool DsparkHook::ensure(int64_t target, int64_t positions, std::string& err) {
    if (df2_) return df2_->ensure(positions, err);
    positions = target;
    if (full_.empty() || full_cells(positions) <= backed_cells_) return true;
    const uint64_t cells = (uint64_t) std::min(full_cells(context_), full_cells(positions));
    for (size_t i = 0; i < full_.size(); ++i) {
        if (!full_[i]->ensure(cells * full_cell_[i], 0, err)) {
            err = "the drafter's caches cannot grow to " + std::to_string(positions) + " positions: " + err;
            return false;
        }
    }
#if defined(BASALT_HIP)
    if (!peer_full_.empty() && peer_dev_ >= 0) {
        int prev = 0;
        (void) cudaGetDevice(&prev);
        (void) cudaSetDevice(peer_dev_);
        for (size_t i = 0; i < peer_full_.size(); ++i) {
            if (!peer_full_[i]->ensure(cells * peer_full_cell_[i], 0, err)) {
                (void) cudaSetDevice(prev);
                err = "the drafter's peer caches cannot grow to " + std::to_string(positions) + " positions: " + err;
                return false;
            }
        }
        (void) cudaSetDevice(prev);
    }
#endif
    count_backed();
    return true;
}

bool DsparkHook::usable() const {
    if (df2_ && !df2_->usable()) return false;
    for (const auto& a : full_)
        if (!a->usable()) return false;
#if defined(BASALT_HIP)
    for (const auto& a : peer_full_)
        if (!a->usable()) return false;
#endif
    return true;
}

bool DsparkHook::out_of_memory() const {
    if (df2_ && df2_->out_of_memory()) return true;
    for (const auto& a : full_)
        if (a->out_of_memory()) return true;
#if defined(BASALT_HIP)
    for (const auto& a : peer_full_)
        if (a->out_of_memory()) return true;
#endif
    return false;
}

uint64_t DsparkHook::backing_bytes() const {
    uint64_t n = df2_ ? df2_->backing_bytes() : 0;
    for (const auto& a : full_) n += a->backed();
#if defined(BASALT_HIP)
    for (const auto& a : peer_full_) n += a->backed();
#endif
    return n;
}

void DsparkHook::trim(int64_t positions) {
    if (df2_) {
        df2_->trim(positions);
        return;
    }
    const uint64_t cells = positions > 0 ? (uint64_t) full_cells(positions) : 0;   // none once the conversation left
    for (size_t i = 0; i < full_.size(); ++i) full_[i]->trim(cells * full_cell_[i]);
#if defined(BASALT_HIP)
    if (!peer_full_.empty() && peer_dev_ >= 0) {
        int prev = 0;
        (void) cudaGetDevice(&prev);
        (void) cudaSetDevice(peer_dev_);
        for (size_t i = 0; i < peer_full_.size(); ++i) peer_full_[i]->trim(cells * peer_full_cell_[i]);
        (void) cudaSetDevice(prev);
    }
#endif
    count_backed();
}

bool DsparkHook::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions, void* stream) const {
    if (df2_) return df2_->save_cells(positions, stream);
    if (!w_) return true;
    if (positions < 0 || positions > backed_cells_) return false;
    const cudaStream_t cu_st = (cudaStream_t) stream;
    (void) cudaStreamSynchronize(cu_st);
#if defined(BASALT_HIP)
    const bool tp2_split = tp2_attn_;
    const int dev0 = dev0_, dev1 = tp2_split ? peer_dev_ : -1;
    const cudaStream_t peer_st = tp2_split ? (cudaStream_t) peer_stream_ : nullptr;
    if (tp2_split) {
        (void) cudaSetDevice(dev1);
        (void) cudaStreamSynchronize(peer_st);
        (void) cudaSetDevice(dev0);
    }
#else
    constexpr bool tp2_split = false;
    constexpr int dev0 = -1, dev1 = -1;
    const cudaStream_t peer_st = nullptr;
#endif
    DsparkKvStaging st;
    const bool use_fast = positions > 0 && tp2_fast_kv_xfer_enabled() && dspark_kv_staging_acquire(this, dev0, dev1, st);
    for (const Cache& c : cache_) {
        if (c.ring) continue;
        const size_t elem_b = (c.q8.k || c.fp8) ? 1 : 2;
        const size_t kv_bytes = (size_t) positions * kKV * elem_b;
        const size_t sc_bytes = c.q8.k ? (size_t) positions * kKvScaleBytes : (c.fp8 ? (size_t) positions * kKvHeads * 2 : 0);
        core::ConversationKv k;
        // cell-major rows [cell][kv head][head width]: int8 codes (2), fp16 (3), or E4M3 fp8 rows + scales (4)
        k.format = c.q8.k ? 2 : (c.fp8 ? 4 : 3);
        k.page_size = 1;
        k.cells = positions;
        k.heads = kKvHeads;
        k.head_dim = kHeadDim;
        k.k.resize_for_overwrite(kv_bytes);
        k.v.resize_for_overwrite(kv_bytes);
        if (sc_bytes > 0) {
            k.k_scale.resize_for_overwrite(sc_bytes);
            k.v_scale.resize_for_overwrite(sc_bytes);
        }
        if (positions == 0) {
            kv.push_back(std::move(k));
            continue;
        }
        const auto down_legacy = [&](const void* dev_ptr, core::ConversationBuffer& to) {
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                return basalt::core::device_copy(p, static_cast<const uint8_t*>(dev_ptr) + at, n,
                                                 cudaMemcpyDeviceToHost) == cudaSuccess;
            });
        };
        const auto down_fast = [&](const void* dev_ptr, core::ConversationBuffer& to, size_t total_bytes) {
            const size_t n_chunks = (total_bytes + kDsparkKvXferChunkBytes - 1) / kDsparkKvXferChunkBytes;
            const size_t len0 = std::min(kDsparkKvXferChunkBytes, total_bytes);
            if (cudaMemcpyAsync(st.buf[0][0], static_cast<const uint8_t*>(dev_ptr), len0, cudaMemcpyDeviceToHost, cu_st) !=
                    cudaSuccess ||
                cudaEventRecord(st.ev[0][0], cu_st) != cudaSuccess)
                return false;
            for (size_t ci = 1; ci <= n_chunks; ++ci) {
                if (ci < n_chunks) {
                    const size_t off_n = ci * kDsparkKvXferChunkBytes;
                    const size_t len_n = std::min(kDsparkKvXferChunkBytes, total_bytes - off_n);
                    if (cudaMemcpyAsync(st.buf[ci & 1][0], static_cast<const uint8_t*>(dev_ptr) + off_n, len_n,
                                        cudaMemcpyDeviceToHost, cu_st) != cudaSuccess ||
                        cudaEventRecord(st.ev[ci & 1][0], cu_st) != cudaSuccess)
                        return false;
                }
                const size_t prev = ci - 1;
                if (cudaEventSynchronize(st.ev[prev & 1][0]) != cudaSuccess) return false;
                const size_t off_p = prev * kDsparkKvXferChunkBytes;
                const size_t len_p = std::min(kDsparkKvXferChunkBytes, total_bytes - off_p);
                uint8_t* src = st.buf[prev & 1][0];
                if (!to.visit(off_p, len_p, [&](uint8_t* p, size_t n, size_t at) {
                        std::memcpy(p, src + (at - off_p), n);
                        return true;
                    }))
                    return false;
            }
            return true;
        };
        bool ok = true;
        if (c.q8.k) {
            ok = use_fast ? down_fast(c.q8.k, k.k, kv_bytes) : down_legacy(c.q8.k, k.k);
            ok = ok && (use_fast ? down_fast(c.q8.v, k.v, kv_bytes) : down_legacy(c.q8.v, k.v));
            ok = ok && down_legacy(c.q8.ks, k.k_scale);
            ok = ok && down_legacy(c.q8.vs, k.v_scale);
        } else if (tp2_split) {
            const size_t half_kv = (size_t) (kKvHeads / 2) * kHeadDim * elem_b;
#if defined(BASALT_HIP)
            ok = use_fast ? ds_save_tp2_fast(st, dev0, dev1, cu_st, peer_st, c.k, peer_full_cache_.k, k.k, positions, half_kv)
                          : ds_save_tp2_legacy(dev0, dev1, c.k, peer_full_cache_.k, k.k, positions, half_kv);
            ok = ok && (use_fast ? ds_save_tp2_fast(st, dev0, dev1, cu_st, peer_st, c.v, peer_full_cache_.v, k.v, positions, half_kv)
                                 : ds_save_tp2_legacy(dev0, dev1, c.v, peer_full_cache_.v, k.v, positions, half_kv));
            if (c.fp8) {
                ok = ok && ds_save_scales(dev0, dev1, cu_st, peer_st, c.ks, peer_full_cache_.ks,
                                          c.cap, peer_full_cache_.cap, c.kv_heads, k.k_scale, positions);
                ok = ok && ds_save_scales(dev0, dev1, cu_st, peer_st, c.vs, peer_full_cache_.vs,
                                          c.cap, peer_full_cache_.cap, c.kv_heads, k.v_scale, positions);
            }
#else
            (void) half_kv; (void) peer_st;
#endif
        } else {
            ok = use_fast ? down_fast(c.k, k.k, kv_bytes) : down_legacy(c.k, k.k);
            ok = ok && (use_fast ? down_fast(c.v, k.v, kv_bytes) : down_legacy(c.v, k.v));
            if (c.fp8) {
                ok = ok && ds_save_scales(dev0, -1, cu_st, nullptr, c.ks, nullptr,
                                          c.cap, 0, c.kv_heads, k.k_scale, positions);
                ok = ok && ds_save_scales(dev0, -1, cu_st, nullptr, c.vs, nullptr,
                                          c.cap, 0, c.kv_heads, k.v_scale, positions);
            }
        }
        if (!ok) return false;
        kv.push_back(std::move(k));
    }
    return true;
}

bool DsparkHook::restore_cells(const std::vector<core::ConversationKv>& kv, size_t& at, int64_t positions, void* stream) {
    if (df2_) return df2_->restore_cells(kv.size(), at, positions, stream);
    if (!w_) return at == kv.size();
    if (positions < 0 || positions > backed_cells_) return false;
    const cudaStream_t cu_st = (cudaStream_t) stream;
    (void) cudaStreamSynchronize(cu_st);
#if defined(BASALT_HIP)
    const bool tp2_split = tp2_attn_;
    const int dev0 = dev0_, dev1 = tp2_split ? peer_dev_ : -1;
    const cudaStream_t peer_st = tp2_split ? (cudaStream_t) peer_stream_ : nullptr;
    if (tp2_split) {
        (void) cudaSetDevice(dev1);
        (void) cudaStreamSynchronize(peer_st);
        (void) cudaSetDevice(dev0);
    }
#else
    constexpr bool tp2_split = false;
    constexpr int dev0 = -1, dev1 = -1;
    const cudaStream_t peer_st = nullptr;
#endif
    DsparkKvStaging st;
    const bool use_fast = positions > 0 && tp2_fast_kv_xfer_enabled() && dspark_kv_staging_acquire(this, dev0, dev1, st);
    for (const Cache& c : cache_) {
        if (c.ring) continue;
        if (at >= kv.size()) return false;
        const size_t elem_b = (c.q8.k || c.fp8) ? 1 : 2;
        const size_t kv_bytes = (size_t) positions * kKV * elem_b;
        const size_t sc_bytes = c.q8.k ? (size_t) positions * kKvScaleBytes : (c.fp8 ? (size_t) positions * kKvHeads * 2 : 0);
        const int want_fmt = c.q8.k ? 2 : (c.fp8 ? 4 : 3);
        const core::ConversationKv& k = kv[at];
        if (k.format != want_fmt || k.cells != positions || k.heads != kKvHeads || k.head_dim != kHeadDim ||
            k.k.size() != kv_bytes || k.v.size() != kv_bytes || k.k_scale.size() != sc_bytes ||
            k.v_scale.size() != sc_bytes || positions > c.cap)
            return false;
        if (positions == 0) {
            ++at;
            continue;
        }
        const auto up_legacy = [&](void* dev_ptr, const core::ConversationBuffer& from) {
            return from.visit(0, from.size(), [&](const uint8_t* p, size_t n, size_t off) {
                return basalt::core::device_copy(static_cast<uint8_t*>(dev_ptr) + off, p, n,
                                                 cudaMemcpyHostToDevice) == cudaSuccess;
            });
        };
        const auto up_fast = [&](void* dev_ptr, const core::ConversationBuffer& from, size_t total_bytes) {
            const size_t n_chunks = (total_bytes + kDsparkKvXferChunkBytes - 1) / kDsparkKvXferChunkBytes;
            for (size_t ci = 0; ci < n_chunks; ++ci) {
                if (ci >= 2 && cudaEventSynchronize(st.ev[ci & 1][0]) != cudaSuccess) {
                    (void) cudaStreamSynchronize(cu_st);
                    return false;
                }
                const size_t off = ci * kDsparkKvXferChunkBytes;
                const size_t len = std::min(kDsparkKvXferChunkBytes, total_bytes - off);
                uint8_t* dst = st.buf[ci & 1][0];
                if (!from.visit(off, len, [&](const uint8_t* p, size_t n, size_t at_off) {
                        std::memcpy(dst + (at_off - off), p, n);
                        return true;
                    })) {
                    (void) cudaStreamSynchronize(cu_st);
                    return false;
                }
                if (cudaMemcpyAsync(static_cast<uint8_t*>(dev_ptr) + off, dst, len, cudaMemcpyHostToDevice, cu_st) != cudaSuccess ||
                    cudaEventRecord(st.ev[ci & 1][0], cu_st) != cudaSuccess) {
                    (void) cudaStreamSynchronize(cu_st);
                    return false;
                }
            }
            return cudaStreamSynchronize(cu_st) == cudaSuccess;
        };
        bool ok = true;
        if (c.q8.k) {
            ok = use_fast ? up_fast(c.q8.k, k.k, kv_bytes) : up_legacy(c.q8.k, k.k);
            ok = ok && (use_fast ? up_fast(c.q8.v, k.v, kv_bytes) : up_legacy(c.q8.v, k.v));
            ok = ok && up_legacy(c.q8.ks, k.k_scale);
            ok = ok && up_legacy(c.q8.vs, k.v_scale);
        } else if (tp2_split) {
            const size_t half_kv = (size_t) (kKvHeads / 2) * kHeadDim * elem_b;
#if defined(BASALT_HIP)
            ok = use_fast ? ds_restore_tp2_fast(st, dev0, dev1, cu_st, peer_st, c.k, peer_full_cache_.k, k.k, positions, half_kv)
                          : ds_restore_tp2_legacy(dev0, dev1, c.k, peer_full_cache_.k, k.k, positions, half_kv);
            ok = ok && (use_fast ? ds_restore_tp2_fast(st, dev0, dev1, cu_st, peer_st, c.v, peer_full_cache_.v, k.v, positions, half_kv)
                                 : ds_restore_tp2_legacy(dev0, dev1, c.v, peer_full_cache_.v, k.v, positions, half_kv));
            if (c.fp8) {
                ok = ok && ds_restore_scales(dev0, dev1, cu_st, peer_st, c.ks, peer_full_cache_.ks,
                                             c.cap, peer_full_cache_.cap, c.kv_heads, k.k_scale, positions);
                ok = ok && ds_restore_scales(dev0, dev1, cu_st, peer_st, c.vs, peer_full_cache_.vs,
                                             c.cap, peer_full_cache_.cap, c.kv_heads, k.v_scale, positions);
            }
#else
            (void) half_kv; (void) peer_st;
#endif
        } else {
            ok = use_fast ? up_fast(c.k, k.k, kv_bytes) : up_legacy(c.k, k.k);
            ok = ok && (use_fast ? up_fast(c.v, k.v, kv_bytes) : up_legacy(c.v, k.v));
            if (c.fp8) {
                ok = ok && ds_restore_scales(dev0, -1, cu_st, nullptr, c.ks, nullptr,
                                             c.cap, 0, c.kv_heads, k.k_scale, positions);
                ok = ok && ds_restore_scales(dev0, -1, cu_st, nullptr, c.vs, nullptr,
                                             c.cap, 0, c.kv_heads, k.v_scale, positions);
            }
        }
        if (!ok) return false;
        ++at;
    }
    if (!tp2_split && use_fast && cudaStreamSynchronize(cu_st) != cudaSuccess) return false;
    return true;
}

// ---- multi-session batched DSpark commit & draft --------------------------------------------------------------------------

DsparkBatch::DsparkBatch() = default;

DsparkBatch::~DsparkBatch() {
    for (void* p : allocs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

void* DsparkBatch::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    cudaMemset(p, 0, std::max<size_t>(bytes, 16));
    allocs_.push_back(p);
    return p;
}

bool DsparkBatch::init(const DsparkWeights* w, int max_sessions, int max_rows, int tap_rows, float* tap, int64_t context,
                       std::string& err) {
    if (!w || max_sessions <= 1) return true;
    if (w->df2) {
        df2_ = std::make_unique<Dflash2Batch>();
        return df2_->init(w->df2.get(), max_sessions, max_rows, tap_rows, tap, err);
    }
    const DsparkGeometry& d = w->geo;
    const size_t E = kE, V = (size_t) w->n_vocab, ff = (size_t) d.n_ff;
    const int S = std::min(max_sessions, kMaxDraftSessions);
    const int S_all = std::max(S, std::min(max_sessions, (int) bk::kWindowSegsMax));
    const int max_dr_rows = std::max(S * kDsDrafts, S_all * kBatchDrafts);
    const int CR = 64;
    bool ok = true;
    auto f = [&](size_t n) { return (float*) dev(n * 4, ok); };
    max_sessions_ = S;
    max_dr_rows_ = max_dr_rows;
    max_rows_ = max_rows;
    tap_rows_ = std::max(tap_rows, kSlice);
    tap_ = tap;
    // commit_batch scratch
    c_mix_ = f((size_t) 3 * max_rows * E);
    c_kb_ = f((size_t) max_rows * kKV);
    c_vb_ = f((size_t) max_rows * kKV);
    c_act_ = dev(bk::native_q8_1_bytes(kE, max_rows), ok);
    // block chunk scratch
    x_ = f((size_t) CR * E);
    h_ = f((size_t) CR * E);
    q_ = f((size_t) CR * kQ);
    kb_ = f((size_t) CR * kKV);
    vb_ = f((size_t) CR * kKV);
    qr_ = f((size_t) CR * kQ);
    attn_ = f((size_t) CR * kQ);
    act_a_ = dev(bk::wgemm::act_bytes(kQ), ok);
    act_h_ = dev(bk::wgemm::act_bytes((int64_t) ff), ok);
    {
        size_t pf = 0, tk = 0;
        ws_need(d, pf, tk);
        ws_.partial = f(std::max<size_t>(pf, 1));
        ws_.tickets = (int32_t*) dev(std::max<size_t>(tk, 1) * 4, ok);
        ws_.partial_floats = pf;
        ws_.tickets_n = tk;
    }
    att_cells_ = std::max(ring_cells(d), full_cells(context));
    att_scr_ = f(bk::gqa_decode_scratch_floats(att_cells_, CR, kHeads, kHeadDim));
    // head batch scratch: per-draft-row buffers hold max_dr_rows rows (a pass of draft()); per-slot state holds S_all slots
    hd_ = f((size_t) max_dr_rows * E);
    hq_ = dev(bk::native_q8_1_bytes(kE, max_dr_rows), ok);
    head_cols_ = dev(dspark_head_base_cols_bytes(max_dr_rows), ok);
    approx_ = f((size_t) max_dr_rows * dspark_screen_rows((int64_t) V));
    ctx_h_ = f((size_t) max_dr_rows * kDsRnn);
    ctx_f_ = f((size_t) S_all * kDsRnn);
    state_ = f((size_t) S_all * 2 * kDsRank);
    latent_ = f((size_t) S_all * kDsRank);
    lat_q_ = dev(bk::native_q8_1_bytes(kDsRank, max_dr_rows), ok);
    head_scr_stride_ = (dspark_head_scratch_bytes((int64_t) V) + 255) & ~(size_t) 255;
    head_scr_ = dev((size_t) S_all * head_scr_stride_, ok);
    lat_cols_ = dev(dspark_head_step_cols_bytes(S_all), ok);
    prev_ = (int32_t*) dev((size_t) S_all * 4, ok);
    w1_row_ = (uint16_t*) dev((size_t) S_all * kDsRank * 2, ok);
    frc_ = f((size_t) S_all * E);
    ids_d_ = (int32_t*) dev((size_t) S_all * kDsBlock * 4, ok);
    conf_d_ = f((size_t) S_all * kDsBlock);
    meta_d_ = (int32_t*) dev((size_t) S_all * 2 * 4, ok);
    if (ok && cudaMallocHost((void**) &meta_h_, (size_t) S_all * 2 * 4) != cudaSuccess) ok = false;
    if (meta_h_) pinned_.push_back(meta_h_);
    if (ok && cudaMallocHost((void**) &ids_h_, (size_t) S_all * kDsBlock * 4) != cudaSuccess) ok = false;
    if (ids_h_) pinned_.push_back(ids_h_);
    if (ok && cudaMallocHost((void**) &conf_h_, (size_t) S_all * kDsBlock * 4) != cudaSuccess) ok = false;
    if (conf_h_) pinned_.push_back(conf_h_);
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the batched drafter";
        return false;
    }
    w_ = w;
    return true;
}

void DsparkBatch::commit(DsparkHook* const* hooks, int n_seg, const bk::WindowSegs* at_d, const int32_t* pos_d, int rows,
                         void* stream) {
    if (df2_) {
        if (rows <= 0 || n_seg <= 0) return;
        Dflash2Hook* dh[bk::kWindowSegsMax] = {};
        for (int i = 0; i < n_seg; ++i) dh[i] = hooks[i]->df2_.get();
        df2_->commit(dh, n_seg, at_d, pos_d, rows, stream);
        return;
    }
    if (!w_ || rows <= 0 || n_seg <= 0) return;
    const DsparkGeometry& d = w_->geo;
    DsMixArgs ma;
    ma.alpha = w_->alpha;
    for (int l = 0; l < d.n_layers; ++l) ma.norm[l] = w_->layer[(size_t) l].dflare_norm;
    ma.norm[kDsMixes - 1] = w_->markov_norm;
    ma.eps = d.rms_eps;
    DsCommitSegs segs;
    segs.at_d = at_d;
    for (int i = 0; i < n_seg; ++i) segs.fr[i] = hooks[i]->fr_;
    dspark_mix_batch(tap_, (int64_t) tap_rows_ * kE, rows, ma, c_mix_, (int64_t) rows * kE, pos_d, segs, kFrRing, stream);
    for (int l = 0; l < d.n_layers; ++l) {
        const DsparkLayer& L = w_->layer[(size_t) l];
        const int64_t cap = hooks[0]->cache_[(size_t) l].cap;
        for (int i = 0; i < n_seg; ++i) DsparkHook::put_cache(hooks[i]->cache_[(size_t) l], i, segs.k, segs.v, segs.ks, segs.vs);
        bk::native_quantize_q8_1(c_mix_ + (size_t) l * rows * kE, c_act_, kE, rows, stream);
        bk::Q80Segments qseg;
        qseg.n = 2;
        qseg.row0[0] = 0;
        qseg.n_out[0] = kKV;
        qseg.x[0] = c_act_;
        qseg.y[0] = c_kb_;
        qseg.row0[1] = kKV;
        qseg.n_out[1] = kKV;
        qseg.x[1] = c_act_;
        qseg.y[1] = c_vb_;
        bk::native_q8_0_mmvq_segments(L.kv_ctx, qseg, kE, rows, stream);
        dspark_kv_commit_batch(c_kb_, c_vb_, L.k_ctx_norm, d.rms_eps, d.rope_base, pos_d, rows, segs, cap, stream);
    }
}

model::Result DsparkBatch::draft(DsparkHook* const* hooks, const int32_t* anchors, const int64_t* pos, const int* n,
                                 int count, void* stream) {
    if (df2_) {
        if (count <= 0) return {};
        if (count > (int) bk::kWindowSegsMax) {
            for (int i = 0; i < count; ++i)
                if (model::Result r = hooks[i]->draft_begin(anchors[i], pos[i], n[i], stream); !r.ok()) return r;
            return {};
        }
        Dflash2Hook* dh[bk::kWindowSegsMax] = {};
        for (int i = 0; i < count; ++i) dh[i] = hooks[i]->df2_.get();
        return df2_->draft(dh, anchors, pos, n, count, stream);
    }
    if (!w_) return {model::Status::NotImplemented, "inkling2: the pack has no drafter"};
    if (count <= 0) return {};
    if (count > (int) bk::kWindowSegsMax) {
        for (int i = 0; i < count; ++i)
            if (model::Result r = hooks[i]->draft_begin(anchors[i], pos[i], n[i], stream); !r.ok()) return r;
        return {};
    }
    DsparkHook* act[bk::kWindowSegsMax] = {};
    int act_n[bk::kWindowSegsMax] = {};
    int64_t act_pos[bk::kWindowSegsMax] = {};
    int B = 0, n_max = 0;
    for (int i = 0; i < count; ++i) {
        DsparkHook& hk = *hooks[i];
        hk.pending_ = 0;
        hk.batch_owner_ = nullptr;
        hk.batch_slot_ = -1;
        const int ni = std::min(n[i], kDsDrafts);
        const int64_t pi = pos[i];
        if (ni < 1 || pi < 1 || pi - 1 >= hk.hi_ || pi - 1 < std::max(hk.lo_, hk.hi_ - kFrRing) ||
            pi + kDsBlock > hk.backed_cells_)
            continue;
        const bool need_single = hk.dump_ || hk.kv_fp8_
#if defined(BASALT_HIP)
                                 || hk.tp2_attn_
#endif
            ;
        if (need_single) {
            for (int j = 0; j < count; ++j)
                if (model::Result r = hooks[j]->draft_begin(anchors[j], pos[j], n[j], stream); !r.ok()) return r;
            return {};
        }
        meta_h_[2 * B] = anchors[i];
        meta_h_[2 * B + 1] = (int32_t) pi;
        act[B] = &hk;
        act_n[B] = ni;
        act_pos[B] = pi;
        n_max = std::max(n_max, ni);
        ++B;
    }
    if (B == 0) return {};
    if (B == 1) return act[0]->draft_begin(meta_h_[0], act_pos[0], act_n[0], stream);
    const DsparkWeights& w = *w_;
    const DsparkGeometry& d = w.geo;
    const cudaStream_t st = (cudaStream_t) stream;
    cudaMemcpyAsync(meta_d_, meta_h_, (size_t) B * 2 * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    namespace wg = bk::wgemm;
    const auto mat = [](const void* p, int64_t rows, const float* scale, float* y, int64_t ld_y) {
        return wg::Matrix{(const uint8_t*) p, rows, scale, y, ld_y};
    };
    try {
        bk::PdlScope pdl(true);
        const int step_B = (B * n_max <= max_dr_rows_) ? B : max_sessions_;
        for (int b0 = 0; b0 < B; b0 += step_B) {
            const int cb = std::min(step_B, B - b0);
            int sub_nmax = 1;
            for (int i = 0; i < cb; ++i) sub_nmax = std::max(sub_nmax, act_n[b0 + i]);
            // a block of the anchor and as many masks as drafts are wanted: its attention sees only these rows (the drafts
            // then differ from a whole block's), and a chunk holds as many blocks as its rows take
            const int blk = sub_nmax + 1;
            const int chunk_slots = std::min(cb, kChunkSlots * kDsBlock / blk);
            for (int s0 = 0; s0 < cb; s0 += chunk_slots) {
                const int cn = std::min(chunk_slots, cb - s0);
                const int R = cn * blk;
                DsBatchFr frs;
                for (int c = 0; c < cn; ++c) frs.fr[c] = act[b0 + s0 + c]->fr_;
                dspark_block_inputs_batch(w.embedding, meta_d_ + 2 * (b0 + s0), w.embed_norm, d.rms_eps, w.mask, blk, cn, x_,
                                          prev_ + (b0 + s0), state_ + (size_t) (b0 + s0) * 2 * kDsRank, frs, kFrRing,
                                          frc_ + (size_t) (b0 + s0) * kE, w.w1, w1_row_ + (size_t) (b0 + s0) * kDsRank, st);
                for (int l = 0; l < d.n_layers; ++l) {
                    const DsparkLayer& L = w.layer[(size_t) l];
                    const float* sc = L.fp4_scale;
                    wg::norm_pack(x_, L.attn_norm, d.rms_eps, kE, R, act_a_, nullptr, st);
                    wg::Call qkv;
                    qkv.fmt = wg::Format::Nvfp4;
                    qkv.K = kE;
                    qkv.n = 3;
                    qkv.m[0] = mat(L.wq, kQ, sc + 0, q_, kQ);
                    qkv.m[1] = mat(L.wk, kKV, sc + 1, kb_, kKV);
                    qkv.m[2] = mat(L.wv, kKV, sc + 2, vb_, kKV);
                    wg::gemm(qkv, act_a_, R, ws_, st);
                    DsBatchKv kv;
                    bk::GqaWindowSeg gsegs[bk::kWindowSegsMax] = {};
                    int64_t max_cells = 0;
                    const int64_t cap = act[b0 + s0]->cache_[(size_t) l].cap;
                    const bool ring = act[b0 + s0]->cache_[(size_t) l].ring;
                    for (int c = 0; c < cn; ++c) {
                        const DsparkHook::Cache& cc = act[b0 + s0 + c]->cache_[(size_t) l];
                        DsparkHook::put_cache(cc, c, kv.k, kv.v, kv.ks, kv.vs);
                        const int64_t p0 = act_pos[b0 + s0 + c];
                        const int64_t win = ring ? (int64_t) d.window + 1 : p0 + blk;
                        const int64_t cells = p0 + blk - std::max<int64_t>(0, p0 - win + 1) + 64;
                        max_cells = std::max(max_cells, std::min(att_cells_, cells));
                        gsegs[c] = {static_cast<const uint16_t*>(cc.k), static_cast<const uint16_t*>(cc.v), p0, blk,
                                    p0 + blk, win, cc.cap, true, nullptr, cc.q8};
                    }
                    dspark_block_qk_prep_batch(q_, kb_, vb_, L.q_norm, L.k_norm, d.rms_eps, d.rope_base, meta_d_ + 2 * (b0 + s0),
                                               blk, cn, qr_, kv, cap, st);
                    bk::gqa_window_attn_segs(qr_, kHeads, kKvHeads, kHeadDim, gsegs, cn, att_scr_, max_cells, attn_, st);
                    wg::pack(attn_, kQ, kQ, R, act_a_, st);
                    wg::Call o;
                    o.fmt = wg::Format::Nvfp4;
                    o.K = kQ;
                    o.epi = wg::Epilogue::Add;
                    o.m[0] = mat(L.wo, kE, sc + 3, x_, kE);
                    wg::gemm(o, act_a_, R, ws_, st);
                    wg::norm_pack(x_, L.post_norm, d.rms_eps, kE, R, act_a_, nullptr, st);
                    wg::Call gu;
                    gu.fmt = wg::Format::Nvfp4;
                    gu.K = kE;
                    gu.n = 2;
                    gu.epi = wg::Epilogue::SwiGLU;
                    gu.m[0] = mat(L.gate, d.n_ff, sc + 4, nullptr, d.n_ff);
                    gu.m[1] = mat(L.up, d.n_ff, sc + 5, nullptr, d.n_ff);
                    gu.act_out = act_h_;
                    wg::gemm(gu, act_a_, R, ws_, st);
                    wg::Call dn;
                    dn.fmt = wg::Format::Nvfp4;
                    dn.K = d.n_ff;
                    dn.epi = wg::Epilogue::Add;
                    dn.m[0] = mat(L.down, kE, sc + 6, x_, kE);
                    wg::gemm(dn, act_h_, R, ws_, st);
                }
                bk::rms_norm_rows(x_, w.norm, R, kE, d.rms_eps, h_, st);
                dspark_pack_draft_rows(h_, blk, cn, s0, sub_nmax, hd_, st);
            }
            const DsHead head = w.head_args();
            const size_t lq_row_b = bk::native_q8_1_bytes(kDsRank, 1);
            bk::native_quantize_q8_1(hd_, hq_, kE, cb * sub_nmax, st);
            dspark_head_base_batch(head, hq_, cb, sub_nmax, head_cols_, approx_, st);
            bk::bf16_gemv_fp32_mmvf_cols(hd_, w.w_h, ctx_h_, kE, kDsRnn, cb * sub_nmax, st);
            bk::bf16_gemv_fp32_mmvf_cols(frc_ + (size_t) b0 * kE, w.w_f, ctx_f_ + (size_t) b0 * kDsRnn, kE, kDsRnn, cb, st);
            for (int i = 0; i < sub_nmax; ++i) {
                dspark_markov_step_batch(ctx_h_, ctx_f_ + (size_t) b0 * kDsRnn, w.rnn_b, w.w_sp,
                                         w1_row_ + (size_t) b0 * kDsRank, state_ + (size_t) b0 * 2 * kDsRank,
                                         i, sub_nmax, cb, latent_ + (size_t) b0 * kDsRank, st);
                void* lq_step = static_cast<char*>(lat_q_) + (size_t) i * cb * lq_row_b;
                bk::native_quantize_q8_1(latent_ + (size_t) b0 * kDsRank, lq_step, kDsRank, cb, st);
                dspark_head_pick_batch(head, hq_, lq_step, approx_, i, sub_nmax, cb, lat_cols_, head_scr_, head_scr_stride_, prev_ + b0,
                                       ids_d_ + (size_t) b0 * kDsBlock, conf_d_ + (size_t) b0 * kDsBlock, w.w1,
                                       w1_row_ + (size_t) b0 * kDsRank, st);
            }
        }
        cudaMemcpyAsync(ids_h_, ids_d_, (size_t) B * kDsBlock * 4, cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(conf_h_, conf_d_, (size_t) B * kDsBlock * 4, cudaMemcpyDeviceToHost, st);
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("inkling2: the drafter: ") + e.what()};
    }
    sync_stream_ = stream;
    synced_ = false;
    for (int b = 0; b < B; ++b) {
        act[b]->pending_ = act_n[b];
        act[b]->batch_owner_ = this;
        act[b]->batch_slot_ = b;
    }
    return {};
}

model::Result DsparkBatch::take(int slot, int pending, int32_t* ids, float* conf, int max_n, int& n) {
    if (df2_) return df2_->take(slot, pending, ids, conf, max_n, n);
    n = 0;
    if (!synced_) {
        if (cudaStreamSynchronize((cudaStream_t) sync_stream_) != cudaSuccess)
            return {model::Status::Error, std::string("inkling2: the drafter: ") + cudaGetErrorString(cudaGetLastError())};
        synced_ = true;
    }
    n = std::min(pending, max_n);
    const int32_t* si = ids_h_ + (size_t) slot * kDsBlock;
    const float* sc = conf_h_ + (size_t) slot * kDsBlock;
    for (int i = 0; i < n; ++i) {
        ids[i] = si[i];
        conf[i] = sc[i];
    }
    return {};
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
    const bool present = kv != nullptr &&
                         (kv->get("inkling2.dspark.block_count") != nullptr || kv->get("inkling2.dflash2.block_count") != nullptr);
    // the pack's drafter offers a whole block (the window policy takes the rows that pay) unless --spec caps it
    if (!o.spec_given) o.spec = present ? kDsBlock : 0;
    if (o.spec >= 2 && !present) {
        basalt::log::warn("basalt inkling2", "--spec %d off: the pack has no drafter", o.spec);
        o.spec = 0;
    }
}

}  // namespace basalt::models::inkling2
